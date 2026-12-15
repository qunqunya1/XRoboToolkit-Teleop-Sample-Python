"""X2 Workbench session options, recording adapter and saved data workflows."""
import base64
import binascii
from contextlib import nullcontext
import json
import math
import os
from pathlib import Path
import re
import runpy
import shutil
import sys
import tempfile
import threading
import time
import uuid

from teleop_balance import (ARM_NAMES, POSE_CANCEL, POSE_LINE_LIMIT, POSE_PREFIX, POSE_SELECT_PREFIX, SPLIT, STAND,
                            SIDES, WALK_FRAME_AGE, WALK_REQUEST_PREFIX, ArmPoseRestore, PicoButton,
                            balance_node_name, decode_arm_pose, setup_balance_feedback, walking_source_name)

LOG_ROOT = Path("/workspace/logs/workbench-teleop")
ENTRY = Path("scripts/hardware/teleop_x2_upper_body_hardware.py")
ARM_TOPIC = "/aima/hal/joint/arm/command"
HEAD_TOPIC = "/aima/hal/joint/head/command"
HAND_TOPIC = "/aima/hal/joint/hand/command"
TOPICS = dict(head_front="/aima/hal/sensor/rgbd_head_front/rgb_image/compressed",
              left_wrist="/left/rgb/image_compressed", right_wrist="/right/rgb/image_compressed")
PICO_WARN_SECONDS = 1.5
PICO_STOP_SECONDS = 5.0
PICO_CONNECT_SECONDS = 90.0
PICO_POSE_BUTTON = "Y"
CLAW_TARGET_RATE = 4.
HEAD_DEPTH = "/aima/hal/sensor/rgbd_head_front/depth_image"
WORKER_INITIALIZED = "X2_TELEOP_WORKER_INITIALIZED"
RECORD_ACTIONS = frozenset(("record-start", "record-save", "record-discard"))
WALK_PHASE_LABELS = {
    "arms": "双臂遥操 · 按左手柄 X 切换走路",
    "to-walk": "双臂已暂停 · 正在切换稳定站立",
    "stopping": "正在停步 · 等待底座停稳",
    "to-arms": "已停稳 · 正在切回上肢分控",
    "aligning": "请松开双手握把 · 双臂将从实测姿态重新对齐",
}
SESSION_NAME = re.compile(r"[0-9]{8}-[0-9]{6}-[0-9a-f]{8}")
CLIP_NAME = re.compile(r"teleop_log_[0-9]{8}_[0-9]{6}_[0-9]{1,8}\.pkl")
DATASET_NAME = re.compile(r"dataset-[0-9]{8}-[0-9]{6}-[0-9a-f]{8}")
CONVERTER = "scripts/misc/convert_x2_hardware_log_to_lerobot_v3.py"
DEFAULTS = dict(scale=1.2, control_hz=30, max_step=1.0, ruckig=False, logging=True, log_hz=30,
                camera="all", depth=False, jpg=85, compress=True, decode=False, diagnostics=False, mode="hal",
                max_velocity=1.2, max_acceleration=4.0, max_jerk=40.0, walking=False)
RANGES = {"scale": (0.25, 1.2), "control_hz": (15, 50), "max_step": (0.01, 1.0),
          "log_hz": (5, 30), "jpg": (40, 100), "max_velocity": (.1, 1.2),
          "max_acceleration": (.2, 4.0), "max_jerk": (1., 40.)}


def decode_options(payload):
    try:
        if len(payload) > 2048:
            raise ValueError
        fields = json.loads(base64.b64decode(payload, validate=True))
    except (ValueError, UnicodeError, binascii.Error) as error:
        raise ValueError("遥操参数格式无效。") from error
    # The desktop sends a distinct option so an older robot backend rejects the
    # request before taking control instead of silently using split-mode walking.
    if isinstance(fields, dict) and "walking_switch" in fields:
        fields["walking"] = fields.pop("walking_switch")
    if not isinstance(fields, dict) or fields.keys() - DEFAULTS.keys():
        raise ValueError("遥操参数包含未知选项。")
    options = DEFAULTS | fields
    for key, value in options.items():
        default = DEFAULTS[key]
        if key == "camera":
            if value not in ("off", "head", "all"):
                raise ValueError("相机模式无效。")
        elif key == "mode":
            if value not in ("hal", "balance"):
                raise ValueError("遥操控制模式无效。")
        elif isinstance(default, bool):
            if type(value) is not bool:
                raise ValueError("遥操开关类型无效：" + key)
        else:
            low, high = RANGES[key]
            types = (int,) if type(default) is int else (float, int)
            if type(value) not in types or not low <= value <= high:
                raise ValueError("遥操参数超出范围：" + key)
    if options["walking"] and options["mode"] != "balance":
        raise ValueError("Pico 摇杆走路需要原厂平衡遥操。")
    if options["camera"] == "off" and options["depth"]:
        raise ValueError("关闭相机采集时无法记录深度。")
    return options


def controller_options(options, log_dir):
    camera = options["camera"]
    names = tuple(TOPICS) if camera == "all" else ("head_front",) if camera == "head" else ()
    return dict(scale_factor=options["scale"], control_rate_hz=options["control_hz"],
                max_arm_joint_step_rad=options["max_step"], enable_ruckig_smoothing=options["ruckig"],
                enable_log_data=options["logging"], log_freq=options["log_hz"],
                arm_ruckig_max_velocity=options["max_velocity"],
                arm_ruckig_max_acceleration=options["max_acceleration"], arm_ruckig_max_jerk=options["max_jerk"],
                log_dir=str(log_dir), validate_log_before_save=True,
                decode_images_on_log_validate=options["decode"],
                enable_camera=bool(names), camera_enable_depth=options["depth"],
                camera_color_topics=",".join(f"{name}={TOPICS[name]}" for name in names),
                camera_depth_topics=f"head_front={HEAD_DEPTH}" if options["depth"] else "",
                camera_jpg_quality=options["jpg"], camera_enable_compression=options["compress"],
                debug_print_targets=options["diagnostics"],
                show_camera_window=False, enable_head_tracking=False,
                arm_command_topic=ARM_TOPIC, head_command_topic=HEAD_TOPIC, hand_command_topic=HAND_TOPIC)


def protocol(kind, **fields):
    sys.stdout.write("X2_TELEOP_" + kind + " " + json.dumps(fields, ensure_ascii=False, allow_nan=False) + "\n")
    sys.stdout.flush()


def pico_horizontal_heading(pose, xr_to_robot):
    """Return the headset's horizontal forward direction in robot base axes."""
    if pose is None or len(pose) != 7:
        return None
    quaternion = tuple(pose[3:])
    if not all(math.isfinite(value) for value in quaternion):
        return None
    length = math.hypot(*quaternion)
    if length < 1e-6:
        return None
    vector = [component / length for component in quaternion[:3]]
    # Conjugating the headset rotation by the upstream XR-to-robot basis
    # rotates the quaternion vector part into the robot axes.
    x, y, z = (sum(basis * component for basis, component in zip(row, vector)) for row in xr_to_robot)
    w = quaternion[3] / length
    forward_x = 1. - 2. * (y * y + z * z)
    forward_y = 2. * (x * y + w * z)
    projection = math.hypot(forward_x, forward_y)
    if projection < .05:
        # When looking nearly vertical, use the perpendicular to headset left.
        forward_x = 1. - 2. * (x * x + z * z)
        forward_y = 2. * (w * z - x * y)
        projection = math.hypot(forward_x, forward_y)
    return forward_x / projection, forward_y / projection


class Recorder:
    """Handle Pico edges and desktop actions on the upstream data-logging thread."""
    def __init__(self, controller, fd, pose_lock=None):
        self.controller = controller
        self.fd = fd
        self.pose_lock = pose_lock if pose_lock is not None else nullcontext()
        self.saving = False
        self.pending = b""
        self.previous_b = False
        self.previous_discard = False
        self.last_report = 0
        self.started_at = 0
        os.set_blocking(fd, False)

    def report(self, state, **fields):
        protocol("RECORD", state=state, samples=len(self.controller.data_logger.log_data),
                 elapsed_s=round(time.monotonic() - self.started_at, 1) if self.started_at else None, **fields)

    def commands(self):
        try:
            self.pending += os.read(self.fd, 256)
        except BlockingIOError:
            pass
        lines = self.pending.split(b"\n")
        self.pending = lines.pop()
        if len(self.pending) > 64:
            self.pending = b""
        return [line.decode("ascii", errors="ignore") for line in lines]

    def step(self):
        ctrl = self.controller
        b = ctrl.xr_client.get_button_state_by_name("B")
        discard = ctrl.xr_client.get_button_state_by_name("right_axis_click")
        actions = self.commands()
        if discard and not self.previous_discard:
            actions.append("record-discard")
        elif b and not self.previous_b:
            actions.append("record-save" if ctrl._is_logging else "record-start")
        self.previous_b, self.previous_discard = b, discard

        # Coalesce simultaneous buttons into one decision for this sample.
        if "record-discard" in actions and ctrl._is_logging:
            ctrl._is_logging = False
            ctrl.data_logger.reset()
            self.report("discarded")
        elif "record-save" in actions and ctrl._is_logging:
            with self.pose_lock:
                self.saving = True
                ctrl._is_logging = False
            self.report("saving")
            try:
                ctrl.data_logger.log_file = None
                ctrl.data_logger.save()
                saved = ctrl.data_logger.log_file
                if saved:
                    self.report("saved", file=Path(saved).name)
                else:
                    self.report("rejected", message="原始日志未通过保存或健康校验。")
            except Exception as error:
                self.report("rejected", message=str(error)[:350])
            finally:
                ctrl.data_logger.reset()
                with self.pose_lock:
                    self.saving = False
        elif "record-start" in actions and not ctrl._is_logging:
            with self.pose_lock:
                if getattr(ctrl, "_balance_pose", None) is not None:
                    return
                ctrl.data_logger.reset()
                ctrl._is_logging = True
                self.started_at = self.last_report = time.monotonic()
            self.report("recording")
        if ctrl._is_logging and time.monotonic() - self.last_report >= 0.5:
            self.report("recording")
            self.last_report = time.monotonic()


def run_controller(options, log_dir, fd, permit_fd):
    entry = runpy.run_path(str(ENTRY), run_name="x2_workbench_xr_entry")["main"]
    original = entry.__globals__["X2Ros2TeleopController"]
    balance = options["mode"] == "balance"
    walking = options["walking"]
    controller = None

    class WorkbenchController(original):
        _workbench_xr_stamp = None
        _workbench_xr_last = None
        _workbench_tracking_paused = True
        _workbench_feedback_paused = False
        _workbench_feedback_gap_since = None
        _workbench_started_at = None
        _workbench_telemetry_at = 0.0
        _workbench_last_ready = None
        _balance_hold_claws = None
        _balance_clutches = None
        _balance_output_fd = None
        _balance_output_allowed = False
        _balance_pose = None
        _balance_pose_pending = b""
        _walk_phase = "arms"
        _walk_reported_phase = None

        def __init__(self, *args, **kwargs):
            nonlocal controller
            self._pico_arm_headings = {}
            if balance:
                controller = self
                self._pose_lock = threading.Lock()
                self._balance_pose_hold = {}
                self._balance_pose_handoff = None
                self._balance_pose_anchored = False
                self._balance_published_pose = None
                self._balance_claw_targets = None
                self._pico_pose_button = PicoButton()
                self._pico_pose_payload = None
                if walking:
                    self._pico_walk_button = PicoButton(hold_seconds=0.)
                    self._return_after_stand = False
                    self._stopping_since = self._stationary_since = None
            super().__init__(*args, **kwargs)
            if balance and getattr(self, "arm_smoother", None) is not None:
                smooth_targets = self.arm_smoother.smooth_targets

                def smooth_balance_targets(current_positions, current_velocities, target_positions):
                    sample = self._recent_balance_pose(time.monotonic()) if self._balance_pose_anchored else None
                    # Keep the trajectory generator in command space after a preset.
                    # Feedback remains measured everywhere outside this generator.
                    origin = sample[1] if sample is not None else current_positions
                    return smooth_targets(origin, current_velocities, target_positions)

                self.arm_smoother.smooth_targets = smooth_balance_targets

        def _process_xr_pose(self, xr_pose, src_name):
            if src_name in ("left_arm", "right_arm") and self.ref_controller_xyz[src_name] is None:
                try:
                    headset = self.xr_client.get_pose_by_name("headset")
                    heading = pico_horizontal_heading(headset, self.R_headset_world)
                except (AttributeError, RuntimeError, TypeError, ValueError):
                    heading = None
                self._pico_arm_headings[src_name] = heading
                if heading is None:
                    print("头显朝向不可用，本次握把沿用固定方向。", flush=True)

            position, rotation = super()._process_xr_pose(xr_pose, src_name)
            heading = self._pico_arm_headings.get(src_name)
            if heading is not None:
                cos_yaw, sin_yaw = heading
                # The upstream rotation delta is a robot-world angle-axis vector.
                # Rotate both outgoing deltas back by the yaw captured on grip-on.
                for delta in (position, rotation):
                    x, y = delta[:2]
                    delta[0], delta[1] = cos_yaw * x + sin_yaw * y, -sin_yaw * x + cos_yaw * y
            if balance and self._balance_pose_hold and any(abs(value) > 1e-6 for value in (*position, *rotation)):
                # A neutral grip frame only establishes the hand reference. Keep
                # the exact held angles until this side supplies a motion delta.
                for joint in getattr(self, src_name + "_hardware_joint_names", ()):
                    self._balance_pose_hold.pop(joint, None)
            return position, rotation

        def _shutdown_robot(self):
            if not balance:
                super()._shutdown_robot()

        def close_balance(self):
            # The upstream command thread calls _shutdown_robot before the IK
            # thread has joined. Balance shuts down on the main thread instead.
            try:
                if getattr(self, "_executor", None) is not None:
                    try:
                        if walking and self.arm_interface is not None:
                            self.arm_interface.walking.update(time.monotonic(), self.arm_interface.mc.current(),
                                                              None, permitted=False)
                    finally:
                        super()._shutdown_robot()
            finally:
                try:
                    xr_client = getattr(self, "xr_client", None)
                    if xr_client is not None:
                        xr_client.close()
                finally:
                    if self._balance_output_fd is not None:
                        os.close(self._balance_output_fd)
                        self._balance_output_fd = None

        def _allow_balance_output(self):
            if not self._balance_output_allowed and self._balance_output_fd is not None:
                try:
                    permission = os.read(self._balance_output_fd, 1)
                except BlockingIOError:
                    return False
                self._balance_output_allowed = permission == b"2"
                if not self._balance_output_allowed:
                    self._stop_event.set()
            return self._balance_output_allowed

        def _balance_measured_pose(self, now):
            arm = self.arm_interface
            if (not self._balance_output_allowed or not arm.mc.standing_in(SPLIT)
                    or self._walk_phase != "arms"
                    or self._workbench_xr_last is None or now - self._workbench_xr_last > PICO_WARN_SECONDS
                    or not self._arm_feedback_fresh()):
                return None
            positions = arm.get_joint_positions()
            if all(name in positions and math.isfinite(positions[name]) for name in ARM_NAMES):
                return {name: positions[name] for name in ARM_NAMES}
            return None

        def _recent_balance_pose(self, now):
            sample = self._balance_published_pose
            if sample is not None and now - sample[0] <= max(.15, 3 * self.dt):
                return sample
            return None

        def _publish_balance_command(self, hands, now):
            arm = self.arm_interface
            if not arm.publish_upper_body(hands):
                return False
            measured = self._balance_measured_pose(now)
            if measured is not None:
                target = {name: arm.pending[name] for name in ARM_NAMES}
                self._balance_published_pose = (now, target, measured)
            return True

        def _clear_balance_pose_hold(self):
            self._balance_pose_hold.clear()
            self._balance_pose_handoff = None
            self._balance_pose_anchored = False

        def _balance_held_targets(self, now):
            move = self._balance_pose_handoff
            if move is None:
                return self._balance_pose_hold
            targets = move.advance(now)
            if move.elapsed >= move.duration:
                self._balance_pose_handoff = None
            return {name: targets[name] for name in self._balance_pose_hold}

        def _finish_balance_pose(self, state, message, *, hold=None, now=None):
            self._clear_balance_pose_hold()
            if hold is not None:
                self._balance_pose_hold = dict(hold)
                self._balance_pose_anchored = state == "reached"
                if self._balance_pose_anchored and getattr(self, "arm_smoother", None) is not None:
                    self.arm_smoother._reset_state_from_measurement(hold, dict.fromkeys(hold, 0.))
                self._balance_hold_hands = self._balance_pose.hands
                previous = self._balance_pose_last_command
                if previous != hold:
                    # Release the remaining tracking error without a position-target jump.
                    self._balance_pose_handoff = ArmPoseRestore(
                        previous, hold, self._balance_hold_hands, now, self.dt,
                        min(.20, options["max_velocity"]), min(.60, options["max_acceleration"]))
            self._workbench_tracking_paused = True
            with self._pose_lock:
                self._balance_pose = None
            protocol("POSE", state=state, message=message)

        def _start_balance_pose(self, payload, now):
            if walking and not self.arm_interface.walking.stationary(now):
                protocol("POSE", state="rejected", message="请先停稳，再恢复双臂起点。")
                return
            current = self._balance_measured_pose(now)
            hands = self.arm_interface.current_claws()
            if current is None or hands is None or super()._check_software_estop():
                protocol("POSE", state="rejected", message="原厂分控、Pico 或关节反馈未就绪。")
                return
            try:
                target, measured_goal = decode_arm_pose(payload)
            except ValueError as error:
                protocol("POSE", state="rejected", message=str(error))
                return
            sample = self._recent_balance_pose(now)
            origin = sample[1] if sample is not None else current
            move = ArmPoseRestore(origin, target, hands, now, self.dt,
                                  options["max_velocity"], options["max_acceleration"], measured_goal=measured_goal)
            with self._pose_lock:
                recorder = getattr(self, "_workbench_recorder", None)
                if self._is_logging or (recorder is not None and recorder.saving):
                    protocol("POSE", state="rejected", message="请先结束当前采集，再恢复双臂。")
                    return
                self._clear_balance_pose_hold()
                self._balance_pose = move
                self._balance_pose_last_command = origin
            protocol("POSE", state="moving", message="正在恢复双臂，夹爪保持当前开度。")

        def _read_balance_actions(self, now):
            if not self._allow_balance_output():
                return
            try:
                block = os.read(self._balance_output_fd, 4096)
            except BlockingIOError:
                return
            if not block:
                self._stop_event.set()
                return
            lines = (self._balance_pose_pending + block).split(b"\n")
            self._balance_pose_pending = lines.pop()
            if len(self._balance_pose_pending) > POSE_LINE_LIMIT:
                self._balance_pose_pending = b""
            for raw in lines:
                action = raw.decode("ascii", errors="replace")
                if walking and action == "walk-permit" and self._walk_phase == "to-walk":
                    self._walk_phase = "walking"
                    if self._return_after_stand:
                        self._begin_walk_stop(now)
                elif walking and action == "arms-permit" and self._walk_phase == "to-arms":
                    self._walk_phase = "aligning"
                    self._alignment_xr_stamp = self._workbench_xr_stamp
                    self._alignment_arm_seq = self.arm_interface.get_state_seq()
                elif action == POSE_CANCEL:
                    self._pico_pose_button = PicoButton()
                    if self._balance_pose is not None:
                        self._finish_balance_pose("canceled", "已取消恢复，双臂从当前姿态重新接管。",
                                                  hold=self._balance_measured_pose(now), now=now)
                    else:
                        protocol("POSE", state="canceled", message="没有正在进行的姿态恢复。")
                elif len(action) <= POSE_LINE_LIMIT:
                    if action.startswith(POSE_SELECT_PREFIX):
                        self._select_pico_pose(action[len(POSE_SELECT_PREFIX):])
                    elif action.startswith(POSE_PREFIX) and self._balance_pose is None:
                        self._pico_pose_button = PicoButton()
                        self._start_balance_pose(action[len(POSE_PREFIX):], now)

        def _select_pico_pose(self, selection):
            token, _, payload = selection.partition(" ")
            if not token.isascii() or not token.isdecimal() or len(token) > 10:
                return
            self._pico_pose_button = PicoButton()
            self._pico_pose_payload = None
            if payload != "-":
                try:
                    decode_arm_pose(payload)
                    self._pico_pose_payload = payload
                except ValueError:
                    pass
            protocol("POSE_SELECTION", token=token, ready=self._pico_pose_payload is not None)

        def _read_pico_pose_button(self, now):
            stamp = self._workbench_xr_stamp
            if (not self._balance_output_allowed or not stamp or stamp == self._pico_pose_button.stamp
                    or self._workbench_xr_last is None or now - self._workbench_xr_last > .25):
                return
            try:
                pressed = self.xr_client.get_button_state_by_name(PICO_POSE_BUTTON)
            except (AttributeError, RuntimeError, ValueError):
                self._pico_pose_button = PicoButton()
                return
            if not self._pico_pose_button.update(pressed, stamp, now):
                return
            if self._balance_pose is not None:
                self._finish_balance_pose("canceled", f"Pico {PICO_POSE_BUTTON} 已取消恢复，双臂从当前姿态重新接管。",
                                          hold=self._balance_measured_pose(now), now=now)
            elif self._pico_pose_payload is not None:
                self._start_balance_pose(self._pico_pose_payload, now)
            else:
                protocol("POSE", state="rejected", message="请先在工作台选择一组双臂起点。")

        def _step_balance_pose(self, now):
            if super()._check_software_estop() or self._stop_event.is_set():
                self._finish_balance_pose("canceled", "遥操停止，已取消双臂恢复。")
                return
            arm = self.arm_interface
            measured = self._balance_measured_pose(now)
            if measured is None or arm.current_claws() is None:
                self._balance_published_pose = None
                self._finish_balance_pose("canceled", "分控或反馈中断，已取消双臂恢复。")
                return
            if walking and not arm.walking.stationary(now):
                self._finish_balance_pose("canceled", "底座未保持静止，已取消双臂恢复。")
                return
            move = self._balance_pose
            targets, phase = move.step(now, measured)
            if phase == "timeout":
                self._finish_balance_pose("rejected", "双臂未在规定时间内到位，正在平滑切回保持。",
                                          hold=measured, now=now)
                return
            arm.pending = targets
            if not self._publish_balance_command(move.hands, now):
                self._finish_balance_pose("canceled", "上肢指令接收端离线，已取消恢复。")
                return
            self._balance_pose_last_command = targets
            if phase == "reached":
                self._finish_balance_pose("reached", "双臂实测已到位，可以开始采集。", hold=targets, now=now)

        def _robot_setup(self):
            if not balance:
                super()._robot_setup()
            elif not self._ros2_setup_complete:
                setup_balance_feedback(self, sys.modules[original.__module__], balance_node_name(log_dir),
                                       walking_source_name(log_dir) if walking else None)

        def _update_robot_state(self):
            super()._update_robot_state()
            if not balance:
                return
            sample = self._recent_balance_pose(time.monotonic())
            if sample is None:
                return
            targets = sample[1]
            # Anchor FK to the published target for a held arm and on a fresh grip.
            seed = targets if self._balance_pose_anchored else {
                name: targets[name] for side in SIDES
                if self.ref_ee_xyz[side + "_arm"] is None
                for name in getattr(self, side + "_arm_hardware_joint_names")
            }
            for name, offset in self.arm_joint_offsets.items():
                joint = self.model_to_hardware_joint_map[name]
                if joint in seed:
                    self.placo_robot.state.q[offset] = seed[joint]

        def _handle_activation_edges(self):
            super()._handle_activation_edges()
            if balance and self._prev_arm_targets is None:
                sample = self._recent_balance_pose(time.monotonic())
                if sample is not None:
                    self._prev_arm_targets = sample[1].copy()

        def _apply_inactive_arm_zero_targets(self, targets):
            if not balance:
                return super()._apply_inactive_arm_zero_targets(targets)
            held = self._prev_arm_targets or self.arm_interface.get_joint_positions()
            inactive = {
                joint: held[joint] for side in SIDES
                if not self._arm_is_active_or_pending(side + "_arm")
                for joint in getattr(self, side + "_arm_hardware_joint_names")
            }
            if self._balance_pose_handoff is None:
                inactive.update(self._balance_pose_hold)
            return targets | inactive

        def _apply_inactive_arm_return_step_limit(self, targets, reference_targets):
            limited = super()._apply_inactive_arm_return_step_limit(targets, reference_targets)
            if not balance or not self._balance_pose_hold:
                return limited
            return limited | self._balance_held_targets(time.monotonic())

        def _build_hand_targets(self):
            if not balance or self._balance_hold_claws is None:
                return super()._build_hand_targets()
            requested = super()._build_hand_targets()
            targets = {}
            previous = self._balance_claw_targets or self._balance_hold_claws
            step = CLAW_TARGET_RATE * self.dt
            for side in SIDES:
                name = side + "_hand"
                trigger = self.gripper_trigger_value.get(side + "_arm") or 0.0
                if trigger <= 0.05:
                    self._balance_clutches[side] = True
                if self._balance_clutches[side] and trigger > 0.05:
                    self._balance_hand_used[side] = True
                desired = requested[name] if self._balance_hand_used[side] else self._balance_hold_claws[name]
                targets[name] = previous[name] + max(-step, min(step, desired - previous[name]))
            self._balance_claw_targets = targets
            return targets

        def _activate_software_estop(self):
            if not balance:
                super()._activate_software_estop()
                return
            self._software_estop_triggered = True
            self._software_estop_pressed_since = None
            print("手柄停止已触发，结束原厂上肢指令并交回运控。", flush=True)
            self._stop_event.set()

        def _begin_walk_stop(self, now):
            self._walk_phase = "stopping"
            self._stopping_since = now
            self._stationary_since = None

        def _read_pico_walk_button(self, now):
            stamp = self._workbench_xr_stamp
            if (not self._balance_output_allowed or not stamp or stamp == self._pico_walk_button.stamp
                    or self._workbench_xr_last is None or now - self._workbench_xr_last > WALK_FRAME_AGE):
                return
            try:
                pressed = self.xr_client.get_button_state_by_name("X")
            except (AttributeError, RuntimeError, ValueError):
                self._pico_walk_button = PicoButton(hold_seconds=0.)
                return
            if not self._pico_walk_button.update(pressed, stamp, now):
                return
            if self._walk_phase == "arms":
                if not self._arm_feedback_fresh() or not self.arm_interface.mc.standing_in(SPLIT):
                    return
                self._walk_phase = "to-walk"
                self._return_after_stand = False
                self._clear_balance_pose_hold()
                self._balance_published_pose = None
                self._workbench_tracking_paused = True
                self.arm_interface.pending = None
                if self._balance_pose is not None:
                    self._finish_balance_pose("canceled", "已切换走路，取消双臂起点恢复。")
                sys.stdout.write(WALK_REQUEST_PREFIX + "enter\n")
                sys.stdout.flush()
            elif self._walk_phase == "to-walk":
                self._return_after_stand = True
            elif self._walk_phase == "walking":
                self._begin_walk_stop(now)

        def _update_walk(self, now):
            arm = self.arm_interface
            axes = None
            ready = (self._balance_output_allowed and self._walk_phase == "walking"
                     and not self._stop_event.is_set() and self._arm_feedback_fresh()
                     and self._workbench_xr_last is not None and now - self._workbench_xr_last <= WALK_FRAME_AGE)
            if ready and not super()._check_software_estop():
                try:
                    lx, ly = self.xr_client.get_joystick_state("left")
                    rx, _ = self.xr_client.get_joystick_state("right")
                    axes = (ly, lx, rx)
                except (RuntimeError, ValueError, TypeError):
                    pass
            arm.walking.update(now, arm.mc.current(), axes, permitted=ready,
                               restoring=self._balance_pose is not None, stopping=self._walk_phase == "stopping")
            if self._walk_phase != "stopping" or self._stop_event.is_set():
                return
            sample_time = arm.walking.stationary_sample(now) if arm.mc.standing_in(STAND) else None
            if sample_time is not None:
                if self._stationary_since is None:
                    self._stationary_since = sample_time
                if sample_time - self._stationary_since >= .35:
                    self._walk_phase = "to-arms"
                    sys.stdout.write(WALK_REQUEST_PREFIX + "exit\n")
                    sys.stdout.flush()
                    return
            else:
                self._stationary_since = None
            if now - self._stopping_since >= 8.:
                print("未确认底座停稳与稳定站立，未开放双臂遥操。", flush=True)
                self._stop_event.set()

        def _send_command(self):
            if not balance:
                super()._send_command()
                return
            with self._control_state_lock:
                now = time.monotonic()
                self._read_balance_actions(now)
                if walking and not self._stop_event.is_set() and not super()._check_software_estop():
                    self._read_pico_walk_button(now)
                if walking:
                    self._update_walk(now)
                    if self._walk_phase != "arms":
                        return
                if not self._stop_event.is_set():
                    self._read_pico_pose_button(now)
                if self._balance_pose is not None:
                    self._step_balance_pose(now)
                    return
                if self._workbench_tracking_paused and self._balance_pose_hold:
                    if self._balance_measured_pose(now) is not None and not super()._check_software_estop():
                        self.arm_interface.pending = dict(self._balance_held_targets(now))
                        self._publish_balance_command(self._balance_hold_hands, now)
                    return
            arm = self.arm_interface
            arm.pending = None
            if self._stop_event.is_set():
                return
            if self._workbench_tracking_paused or not arm.mc.standing_in(SPLIT):
                self._balance_published_pose = None
                self._check_software_estop()
                return
            if arm.current_claws() is None:
                print("原厂分控夹爪反馈失效，停止上肢指令。", flush=True)
                self._stop_event.set()
                return
            super()._send_command()
            with self._control_state_lock:
                if not self._stop_event.is_set() and not self._workbench_tracking_paused and self._arm_feedback_fresh():
                    self._publish_balance_command(self._prev_hand_targets, time.monotonic())

        def _initialize_camera(self):
            if balance and options["camera"] != "off":
                time.sleep(0.5)  # Space ROS node discovery while factory standing is active.
            super()._initialize_camera()
            # Upstream starts the command threads only after this hook returns.
            sys.stdout.write("\n" + WORKER_INITIALIZED + "\n")
            sys.stdout.flush()
            try:
                if os.read(permit_fd, 1) != b"1":
                    raise RuntimeError("遥操控制线程未收到机载交接确认。")
            finally:
                if not balance:
                    os.close(permit_fd)
            if balance:
                os.set_blocking(permit_fd, False)
                self._balance_output_fd = permit_fd
            self._workbench_started_at = time.monotonic()

        def _arm_feedback_fresh(self):
            age = time.time() - self.arm_interface.timestamp
            return 0 <= age <= self.fresh_state_timeout_s

        def _report_telemetry(self, now, age, ready):
            if (now - self._workbench_telemetry_at < .6 and ready == self._workbench_last_ready
                    and self._walk_phase == self._walk_reported_phase):
                return
            self._workbench_telemetry_at = now
            self._workbench_last_ready = ready
            self._walk_reported_phase = self._walk_phase
            inputs = None
            if ready:
                values = [self.xr_client.get_key_value_by_name(key)
                          for key in ("left_grip", "right_grip", "left_trigger", "right_trigger")]
                inputs = [max(0., min(1., n)) if math.isfinite(n) else 0. for n in values]
            mode = options["camera"]
            sources = {key: self.arm_interface.count_publishers(topic) for key, topic in TOPICS.items()
                       if mode == "all" or (mode == "head" and key == "head_front")}
            if options["depth"]:
                sources["head_depth"] = self.arm_interface.count_publishers(HEAD_DEPTH)
            warning = None
            if self._workbench_feedback_paused:
                warning = "双臂 ROS 反馈短暂中断"
            elif age is not None and age > PICO_WARN_SECONDS:
                warning = "Pico 跟踪短暂中断"
            pose = self._balance_measured_pose(now) if balance and ready else None
            published = self._recent_balance_pose(now) if pose is not None else None
            walk = None
            if walking:
                walk = self.arm_interface.walking.telemetry(now)
                walk["phase"] = self._walk_phase
                walk["status"] = WALK_PHASE_LABELS.get(self._walk_phase, walk["status"])
            protocol("TELEMETRY", fresh=ready, age_ms=round(age * 1000) if age is not None else None,
                     warning=warning, inputs=inputs, cameras=sources, arm_pose=list(pose.values()) if pose else None,
                     arm_pose_target=list(published[1].values()) if published else None,
                     arm_pose_measured=list(published[2].values()) if published else None,
                     walking=walk)

        def _update_ik(self):
            # The upstream IK loop holds _control_state_lock here. Re-anchor on
            # recovery so motion while tracking was lost cannot become a jump.
            stamp = self.xr_client.get_timestamp_ns()
            now = time.monotonic()
            if self._workbench_started_at is None:
                self._workbench_started_at = now
            if stamp > 0 and stamp != self._workbench_xr_stamp:
                if self._workbench_xr_stamp is not None:
                    self._workbench_xr_last = now
                self._workbench_xr_stamp = stamp
            age = None if self._workbench_xr_last is None else now - self._workbench_xr_last
            arm_fresh = self._arm_feedback_fresh()
            if arm_fresh:
                self._workbench_feedback_gap_since = None
            elif self._workbench_feedback_gap_since is None:
                self._workbench_feedback_gap_since = now
            self._workbench_feedback_paused = not arm_fresh
            ready = arm_fresh and age is not None and age <= PICO_WARN_SECONDS
            if not ready:
                if balance:
                    self._clear_balance_pose_hold()
                    self._balance_published_pose = None
                self._workbench_tracking_paused = True
                self._software_estop_pressed_since = None
                self._report_telemetry(now, age, False)
                if age is None and now - self._workbench_started_at > PICO_CONNECT_SECONDS:
                    print("未收到持续更新的 Pico 跟踪。", flush=True)
                    self._stop_event.set()
                elif age is not None and age > PICO_STOP_SECONDS:
                    print("Pico 跟踪持续中断超过 5 秒，已请求安全停止。", flush=True)
                    self._stop_event.set()
                elif not arm_fresh and now - self._workbench_feedback_gap_since > PICO_STOP_SECONDS:
                    print("双臂 ROS 反馈持续中断，已请求安全停止。", flush=True)
                    self._stop_event.set()
                return
            if balance and (not self._allow_balance_output() or not self.arm_interface.mc.standing_in(SPLIT)):
                self._clear_balance_pose_hold()
                self._balance_published_pose = None
                self._workbench_tracking_paused = True
                self._report_telemetry(now, age, True)
                return
            aligning = walking and self._walk_phase == "aligning"
            if walking and self._walk_phase != "arms":
                self._workbench_tracking_paused = True
                if not (aligning and stamp != self._alignment_xr_stamp and age <= WALK_FRAME_AGE
                        and self.arm_interface.get_state_seq() != self._alignment_arm_seq
                        and self.arm_interface.walking.stationary(now)
                        and not any(self._is_control_active(config) for config in self.manipulator_config.values())):
                    self._report_telemetry(now, age, True)
                    return
            if balance and self._balance_pose is not None:
                self._report_telemetry(now, age, True)
                return
            if self._workbench_tracking_paused:
                if balance:
                    sample = self._recent_balance_pose(now)
                    self._prev_arm_targets = sample[1].copy() if sample is not None else None
                    self._balance_hold_claws = self.arm_interface.current_claws()
                    if self._balance_hold_claws is None:
                        self._stop_event.set()
                        return
                    self._balance_hold_claws = dict(self._balance_hold_claws)
                    self._balance_claw_targets = self._balance_hold_claws.copy()
                    self._balance_clutches = dict.fromkeys(SIDES, False)
                    self._balance_hand_used = dict.fromkeys(SIDES, False)
                for name in self.manipulator_config:
                    self.active[name] = False
                    if aligning:
                        self._activation_true_counts[name] = self._activation_false_counts[name] = 0
                    self.ref_ee_xyz[name] = self.ref_ee_quat[name] = None
                    self.ref_controller_xyz[name] = self.ref_controller_quat[name] = None
                    self.filtered_controller_xyz[name] = self.filtered_controller_quat[name] = None
            if aligning and self.arm_smoother is not None:
                self.arm_smoother._reset_state_from_measurement(self.arm_interface.get_joint_positions(),
                                                               self.arm_interface.get_joint_velocities())
            super()._update_ik()
            if aligning:
                self._walk_phase = "arms"
            self._workbench_tracking_paused = False
            self._report_telemetry(now, age, True)

        def _check_software_estop(self):
            # The command loop calls this with _control_state_lock held. Skip
            # publishing while paused without changing the upstream e-stop latch.
            if balance and super()._check_software_estop():
                return True
            paused = self._workbench_tracking_paused or not self._arm_feedback_fresh()
            return paused or (not balance and super()._check_software_estop())

        def _log_data(self):
            if walking and self._walk_phase != "arms":
                return
            super()._log_data()
            # The upstream health checker requires a stable image key even in joint-only captures.
            if options["camera"] == "off" and self.data_logger.log_data:
                self.data_logger.log_data[-1].setdefault("image", {})

        def _check_logging_button(self):
            if not hasattr(self, "_workbench_recorder"):
                self._workbench_recorder = Recorder(self, fd, self._pose_lock if balance else None)
            self._workbench_recorder.step()

    entry.__globals__["X2Ros2TeleopController"] = WorkbenchController
    try:
        entry(**controller_options(options, log_dir))
    finally:
        if controller is not None:
            controller.close_balance()


def session_dir(root, session):
    if not isinstance(session, str) or not SESSION_NAME.fullmatch(session):
        raise ValueError("采集会话标识无效。")
    folder = root / session
    if folder.is_symlink() or not folder.is_dir():
        raise ValueError("找不到这个采集会话。")
    return folder


def clip_path(root, session, clip):
    if not isinstance(clip, str) or not CLIP_NAME.fullmatch(clip):
        raise ValueError("采集记录标识无效。")
    path = session_dir(root, session) / clip
    if path.is_symlink() or not path.is_file():
        raise ValueError("找不到这段已保存的采集记录。")
    return path


def delete_clip(root, path):
    if os.unlink not in os.supports_dir_fd:
        path.unlink()
        return
    # Relative directory descriptors prevent replacement symlinks from escaping
    # the owned log tree even between validation and unlink on the robot.
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    root_fd = os.open(root, flags)
    try:
        session_fd = os.open(path.parent.name, flags, dir_fd=root_fd)
        try:
            os.unlink(path.name, dir_fd=session_fd)
        finally:
            os.close(session_fd)
    finally:
        os.close(root_fd)


def session_clips(folder):
    return sorted(path for path in folder.iterdir()
                  if CLIP_NAME.fullmatch(path.name) and not path.is_symlink() and path.is_file())


def list_clips(root):
    if not root.is_dir():
        return
    shown = 0
    for folder in sorted(root.iterdir(), reverse=True):
        if not SESSION_NAME.fullmatch(folder.name) or folder.is_symlink() or not folder.is_dir():
            continue
        clips = session_clips(folder)
        if not clips:
            continue
        protocol("SESSION", name=folder.name, clips=len(clips))
        for path in list(reversed(clips))[:100 - shown]:
            export = export_path(path)
            protocol("CLIP", session=folder.name, file=path.name, size=path.stat().st_size,
                     exported=(export / "meta/info.json").is_file() and not export.is_symlink())
            shown += 1


def export_path(path):
    return path.with_name(path.stem + "_lerobot")


def list_datasets(root):
    for folder in sorted(root.iterdir(), reverse=True):
        if not DATASET_NAME.fullmatch(folder.name) or folder.is_symlink() or not folder.is_dir():
            continue
        try:
            metadata = json.loads((folder / "meta/workbench_export.json").read_text(encoding="utf-8"))
            if (folder / "meta/info.json").is_file():
                protocol("DATASET", name=folder.name, episodes=int(metadata["episodes"]), task=metadata["task"])
        except (OSError, ValueError, TypeError, KeyError):
            continue


def batch_export(root, encoded):
    if len(encoded) > 12000:
        raise ValueError("批量采集记录选择过长。")
    try:
        request = json.loads(base64.b64decode(encoded, validate=True))
        if not isinstance(request, dict) or request.keys() - {"task", "session", "clips"}:
            raise ValueError
        task = request.get("task", "")
        if not isinstance(task, str) or len(task) > 100 or any(ord(ch) < 32 for ch in task):
            raise ValueError
        task = task.strip()
    except (ValueError, UnicodeError, binascii.Error) as error:
        raise ValueError("批量导出参数或任务描述无效。") from error

    if "session" in request and "clips" not in request:
        paths = session_clips(session_dir(root, request["session"]))
    elif "clips" in request and "session" not in request:
        selection = request["clips"]
        if not isinstance(selection, list) or not 1 <= len(selection) <= 100:
            raise ValueError("请选择需要合并的采集段。")
        paths = set()
        for token in selection:
            parts = token.split("/") if isinstance(token, str) else []
            if len(parts) != 2:
                raise ValueError("采集记录标识无效。")
            paths.add(clip_path(root, *parts))
        paths = sorted(paths)
    else:
        raise ValueError("请选择一个会话或若干采集段。")
    if not paths:
        raise ValueError("该会话没有已保存的采集段。")

    name = "dataset-" + time.strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:8]
    output = root / name
    with tempfile.TemporaryDirectory(prefix=".export-", dir=root) as temporary:
        candidate = Path(temporary) / "lerobot"
        options = ["--output-dir", candidate, "--repo-id", name]
        if task:
            options.append("--task=" + task)
        invoke_script(CONVERTER, *paths, *options)
        meta = candidate / "meta"
        info = json.loads((meta / "info.json").read_text(encoding="utf-8"))
        if not isinstance(info, dict) or info.get("total_episodes") != len(paths):
            raise RuntimeError("导出结果与选择的采集段数不一致。")
        (meta / "workbench_export.json").write_text(json.dumps(
            dict(episodes=len(paths), task=task, source_clips=[p.relative_to(root).as_posix() for p in paths]),
            ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        candidate.rename(output)
    protocol("DATASET", name=name, episodes=len(paths), task=task)


def invoke_script(path, *args):
    old = sys.argv
    try:
        sys.argv = [path, *map(str, args)]
        runpy.run_path(path, run_name="__main__")
    finally:
        sys.argv = old


def tool_functions(path, *arguments):
    functions = runpy.run_path(path, run_name="x2_workbench_data_tool")
    old = sys.argv
    try:
        sys.argv = [path, *map(str, arguments)]
        return functions, functions["parse_args"]()
    finally:
        sys.argv = old


def data_action(action, *selection, root=LOG_ROOT):
    if root.is_symlink():
        raise ValueError("采集根目录不能是符号链接。")
    if action == "list" and not selection:
        usage = shutil.disk_usage(root if root.is_dir() else root.parent)
        protocol("DISK", free=usage.free, total=usage.total)
        list_clips(root)
        if root.is_dir():
            list_datasets(root)
        return
    if action == "batch" and len(selection) == 1:
        batch_export(root, selection[0])
        return
    if action not in ("inspect", "preflight", "export", "delete") or len(selection) != 2:
        raise ValueError("采集操作无效。")
    path = clip_path(root, *selection)
    if action == "delete":
        delete_clip(root, path)
        protocol("DELETED", session=selection[0], file=selection[1])
        return
    if action == "inspect":
        tools, args = tool_functions("scripts/misc/check_teleop_log_health.py", path, "--decode-images")
        report = tools["check_log"](path, args)
        tools["print_report"](report, args.max_issues)
        protocol("QUALITY", session=selection[0], file=selection[1], frames=report.entry_count,
                 hz=report.mean_hz, duration=report.duration_s, cameras=report.cameras, errors=report.error_count,
                 warnings=report.warning_count)
        if report.error_count:
            raise SystemExit(1)
        return
    if action == "preflight":
        tools, args = tool_functions("scripts/hardware/replay_x2_collected_data_on_hardware.py", path)
        trajectory = tools["load_raw_logs"]([path], args)
        tools["dry_run_summary"](trajectory, args)
        print("仅计算轨迹摘要。")
        return
    output = export_path(path)
    if output.exists() or output.is_symlink():
        raise ValueError("该段已有导出目录。")
    with tempfile.TemporaryDirectory(prefix=".export-", dir=path.parent) as temporary:
        candidate = Path(temporary) / "lerobot"
        invoke_script(CONVERTER, path, "--output-dir", candidate)
        if not (candidate / "meta/info.json").is_file():
            raise RuntimeError("导出工具未生成 LeRobot 元数据。")
        candidate.rename(output)
    protocol("EXPORT", session=selection[0], file=selection[1])
