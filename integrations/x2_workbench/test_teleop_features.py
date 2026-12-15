import base64
from collections import deque
from contextlib import redirect_stdout
import io
import json
import math
from pathlib import Path
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import teleop_features as features
from teleop_balance import BalanceWalking, LOCOMOTION, SPLIT, STAND, WALK_REQUEST_PREFIX, WALK_ZERO, WalkingIntent

X2_XR_TO_ROBOT = ((0., 0., -1.), (-1., 0., 0.), (0., 1., 0.))


def payload(**values):
    return base64.b64encode(json.dumps(values).encode()).decode()


class SessionOptionsTests(unittest.TestCase):
    def test_defaults_and_explicit_options_preserve_command_topics(self):
        options = features.decode_options(payload(camera="head", depth=True, max_step=.04, ruckig=True, max_velocity=.6))
        applied = features.controller_options(options, Path("/demo/run"))
        self.assertEqual(applied["arm_command_topic"], "/aima/hal/joint/arm/command")
        self.assertEqual(applied["camera_color_topics"], "head_front=" + features.TOPICS["head_front"])
        self.assertEqual(applied["camera_depth_topics"], "head_front=" + features.HEAD_DEPTH)
        self.assertTrue(applied["validate_log_before_save"])
        self.assertFalse(applied["decode_images_on_log_validate"])
        self.assertTrue(features.controller_options(features.decode_options(payload(decode=True)), Path("."))[
            "decode_images_on_log_validate"])
        self.assertTrue(applied["enable_ruckig_smoothing"])
        self.assertEqual(applied["arm_ruckig_max_velocity"], .6)
        self.assertFalse(applied["enable_head_tracking"])

    def test_walking_is_opt_in_for_balance_and_never_enabled_for_hal(self):
        self.assertFalse(features.decode_options(payload(mode="balance"))["walking"])
        self.assertTrue(features.decode_options(payload(mode="balance", walking=True))["walking"])
        self.assertTrue(features.decode_options(payload(mode="balance", walking_switch=True))["walking"])
        with self.assertRaisesRegex(ValueError, "需要原厂平衡"):
            features.decode_options(payload(walking=True))

    def test_pico_heading_uses_x2_axes_and_handles_vertical_and_invalid_tracking(self):
        for degrees, expected in ((0., (1., 0.)), (90., (0., 1.)),
                                  (-90., (0., -1.)), (180., (-1., 0.))):
            with self.subTest(degrees=degrees):
                half_angle = math.radians(degrees) / 2
                pose = [0., 0., 0., 0., math.sin(half_angle), 0., math.cos(half_angle)]
                heading = features.pico_horizontal_heading(pose, X2_XR_TO_ROBOT)
                for observed, component in zip(heading, expected):
                    self.assertAlmostEqual(observed, component)
        # Looking vertically with a 90-degree heading still has a horizontal left axis.
        self.assertEqual(features.pico_horizontal_heading([0., 0., 0., -.5, .5, .5, .5],
                                                          X2_XR_TO_ROBOT), (0., 1.))
        for invalid in (None, [0.] * 7, [0.] * 6 + [math.nan]):
            self.assertIsNone(features.pico_horizontal_heading(invalid, X2_XR_TO_ROBOT))

    def test_each_arm_realigns_on_regrip_and_keeps_its_heading_during_the_hold(self):
        neutral = [0., 0., 0., 0., 0., 0., 1.]
        quarter_turn = [0., 0., 0., 0., math.sqrt(.5), 0., math.sqrt(.5)]
        head = SimpleNamespace(pose=neutral, reads=0)
        hand_origin = ((1., 2., 3.), (.3, .2, .4))

        def read_pose(name):
            self.assertEqual(name, "headset")
            head.reads += 1
            return head.pose

        class Base:
            R_headset_world = X2_XR_TO_ROBOT

            def __init__(self):
                self.ref_controller_xyz = dict.fromkeys(("left_arm", "right_arm"))
                self.xr_client = SimpleNamespace(get_pose_by_name=read_pose, close=lambda: None)

            def _process_xr_pose(self, hand, arm_name):
                if self.ref_controller_xyz[arm_name] is None:
                    self.ref_controller_xyz[arm_name] = hand
                return tuple([value - old for value, old in zip(group, reference)]
                             for group, reference in zip(hand, self.ref_controller_xyz[arm_name]))

        def entry(**options):
            ctrl = X2Ros2TeleopController()

            def targets(arm, hand):
                return tuple(tuple(round(x, 7) for x in row) for row in ctrl._process_xr_pose(hand, arm))

            zeros = ((0., 0., 0.), (0., 0., 0.))
            head.pose, head.reads = neutral, 0
            self.assertEqual(targets("left_arm", hand_origin), zeros)
            head.pose = quarter_turn
            hand_forward_old = ((1.1, 2., 3.), (.5, .2, .4))
            self.assertEqual(targets("left_arm", hand_forward_old), ((.1, 0., 0.), (.2, 0., 0.)))
            self.assertEqual(head.reads, 1)

            self.assertEqual(targets("right_arm", hand_origin), zeros)
            hand_forward_new = ((1., 2.1, 3.03), (.3, .4, .4))
            self.assertEqual(targets("right_arm", hand_forward_new), ((.1, 0., .03), (.2, 0., 0.)))
            self.assertEqual(targets("left_arm", hand_forward_new), ((0., .1, .03), (0., .2, 0.)))

            # The upstream release clears this reference before the new grip.
            ctrl.ref_controller_xyz["left_arm"] = None
            self.assertEqual(targets("left_arm", hand_origin), zeros)
            self.assertEqual(targets("left_arm", hand_forward_new), ((.1, 0., .03), (.2, 0., 0.)))
            self.assertEqual(head.reads, 3)
            head.pose = [0.] * 7
            ctrl.ref_controller_xyz["left_arm"] = None
            self.assertEqual(targets("left_arm", hand_origin), zeros)
            self.assertEqual(targets("left_arm", hand_forward_old), ((.1, 0., 0.), (.2, 0., 0.)))

        for mode in ("hal", "balance"):
            with (self.subTest(mode=mode), patch.dict(entry.__globals__, X2Ros2TeleopController=Base),
                  patch.object(features.runpy, "run_path", return_value={"main": entry}), redirect_stdout(io.StringIO())):
                features.run_controller(features.decode_options(payload(mode=mode)), Path("."), 12, 13)

    def test_invalid_range_and_command_override(self):
        for values in (dict(arm_command_topic="/override"), dict(control_hz=1),
                       dict(scale=True), dict(depth=True, camera="off"), dict(compress="false"),
                       dict(max_acceleration=4.1)):
            with self.subTest(**values), self.assertRaises(ValueError):
                features.decode_options(payload(**values))

    def test_joint_only_logging_keeps_schema(self):
        class Base:
            def __init__(self):
                self.data_logger = SimpleNamespace(log_data=[])

            def _log_data(self):
                self.data_logger.log_data.append({"arm_state": {"joint": 0.}})

        def entry(**options):
            controller = X2Ros2TeleopController()
            controller._log_data()
            original.append(controller.data_logger.log_data[0])

        original = []
        options = features.decode_options(payload(camera="off"))
        with patch.dict(entry.__globals__, X2Ros2TeleopController=Base), patch.object(
            features.runpy, "run_path", return_value={"main": entry}
        ):
            features.run_controller(options, Path("."), 12, 13)
        self.assertEqual(original[0]["image"], {})


    def test_balance_closes_ros_before_xr_even_when_startup_is_interrupted(self):
        for interrupt in (False, True):
            with self.subTest(interrupt=interrupt):
                events = []

                class Base:
                    def __init__(self):
                        self.xr_client = SimpleNamespace(close=lambda: events.append("XR closed"))
                        self._executor = object()
                        if interrupt:
                            raise KeyboardInterrupt()

                    def _shutdown_robot(self):
                        events.append("ROS closed")

                def entry(**options):
                    controller = X2Ros2TeleopController()
                    controller._shutdown_robot()
                    events.append("upstream threads joined")

                options = features.decode_options(payload(mode="balance", camera="off"))
                with patch.dict(entry.__globals__, X2Ros2TeleopController=Base), patch.object(
                    features.runpy, "run_path", return_value={"main": entry}
                ):
                    if interrupt:
                        with self.assertRaises(KeyboardInterrupt):
                            features.run_controller(options, Path("."), 12, 13)
                    else:
                        features.run_controller(options, Path("."), 12, 13)
                expected = [] if interrupt else ["upstream threads joined"]
                self.assertEqual(events, expected + ["ROS closed", "XR closed"])

    def test_balance_pose_waits_for_output_permit_and_aborts_on_mode_loss(self):
        now = 10.
        incoming = deque()
        packets, events = [], []
        active = False
        pressed = None
        angles = [.25] * 14
        shoulder = "left_shoulder_roll_joint"
        angles[features.ARM_NAMES.index(shoulder)] = -.085
        target = base64.b64encode(json.dumps(angles).encode())
        line = b"pose-restore " + target + b"\n"
        hands = {"left_hand": .7, "right_hand": .4}

        def read(fd, count):
            self.assertEqual(fd, 13)
            if not incoming:
                raise BlockingIOError
            item = incoming.popleft()
            if len(item) > count:
                incoming.appendleft(item[count:])
            return item[:count]

        class Arm:
            timestamp = 50.
            mc = SimpleNamespace(standing_in=lambda mode: active)
            pending = None

            def get_joint_positions(self):
                return dict.fromkeys(features.ARM_NAMES, 0.)

            def current_claws(self):
                return hands

            def publish_upper_body(self, openings):
                packets.append((self.pending.copy(), openings))
                return True

        class Base:
            def __init__(self):
                self._control_state_lock = threading.Lock()
                self._stop_event = threading.Event()
                self._is_logging = False
                self.xr_client = SimpleNamespace(get_button_state_by_name=lambda name: name == pressed,
                                                  close=lambda: None)
                self._workbench_xr_last = now
                self._balance_output_fd = 13
                self.fresh_state_timeout_s = .2
                self.dt = .02
                self.arm_interface = Arm()

            def _check_software_estop(self):
                return False

        def entry(**options):
            nonlocal now, active, pressed
            controller = X2Ros2TeleopController()
            controller._send_command()
            self.assertEqual(packets, [])
            active = True
            controller._is_logging = True
            incoming.append(b"2" + line)
            controller._send_command()
            self.assertEqual(events[-1][1]["state"], "rejected")
            self.assertEqual(packets, [])
            controller._is_logging = False
            incoming.append(line)
            controller._send_command()
            self.assertEqual(events[-1][1]["state"], "moving")
            for _ in range(10):
                now += .02
                controller._send_command()
            self.assertTrue(all(openings == hands for _, openings in packets))
            self.assertLess(packets[-1][0][shoulder], 0.)
            self.assertTrue(all(value > 0. for name, value in packets[-1][0].items() if name != shoulder))
            count = len(packets)
            active = False
            controller._send_command()
            self.assertEqual(events[-1][1]["state"], "canceled")
            self.assertIsNone(controller._balance_pose)
            self.assertEqual(len(packets), count)
            active = True
            incoming.append(line)
            controller._send_command()
            self.assertEqual(events[-1][1]["state"], "moving")
            count = len(packets)
            incoming.append(b"pose-cancel\n")
            controller._send_command()
            self.assertEqual(events[-1][1]["state"], "canceled")
            self.assertEqual(len(packets), count + 1)
            self.assertEqual(packets[-1][0], dict.fromkeys(features.ARM_NAMES, 0.))

            def send_frames(held, count):
                nonlocal now, pressed
                pressed = held
                for _ in range(count):
                    now += .05
                    controller._workbench_xr_stamp = round(now * 1000)
                    controller._workbench_xr_last = now
                    controller._send_command()

            incoming.append(b"pose-select 9 " + target + b"\n")
            controller._send_command()
            self.assertEqual(events[-1], ("POSE_SELECTION", {"token": "9", "ready": True}))
            send_frames("Y", 12)
            self.assertIsNone(controller._balance_pose)
            send_frames(None, 1)
            send_frames("A", 14)
            self.assertIsNone(controller._balance_pose)
            send_frames(None, 1)
            send_frames("Y", 14)
            self.assertEqual(events[-1][1]["state"], "moving")
            send_frames("Y", 6)
            self.assertEqual(events[-1][1]["state"], "moving")
            send_frames(None, 1)
            send_frames("Y", 13)
            self.assertEqual(events[-1][1]["state"], "canceled")
            incoming.append(b"pose-select 10 -\n")
            controller._send_command()
            self.assertEqual(events[-1], ("POSE_SELECTION", {"token": "10", "ready": False}))
            send_frames(None, 1)
            send_frames("Y", 13)
            self.assertEqual(events[-1][1]["state"], "rejected")

        options = features.decode_options(payload(mode="balance", camera="off"))
        with (patch.dict(entry.__globals__, X2Ros2TeleopController=Base),
              patch.object(features.runpy, "run_path", return_value={"main": entry}),
              patch.object(features.os, "read", side_effect=read), patch.object(features.os, "close"),
              patch.object(features.time, "monotonic", side_effect=lambda: now),
              patch.object(features.time, "time", return_value=50.),
              patch.object(features, "protocol", side_effect=lambda kind, **fields: events.append((kind, fields)))):
            features.run_controller(options, Path("."), 12, 13)

    def test_pose_hold_is_independent_of_claw_motion_and_softens_a_timeout(self):
        now = 10.
        sent = []
        target = dict.fromkeys(features.ARM_NAMES, .16)
        measured = dict.fromkeys(features.ARM_NAMES, .08)
        claws = {"left_hand": 1., "right_hand": 1.}

        class Arm:
            timestamp = 20.
            pending = None
            mc = SimpleNamespace(standing_in=lambda mode: mode == SPLIT)

            def get_joint_positions(self):
                return measured.copy()

            def current_claws(self):
                return claws.copy()

            def publish_upper_body(self, hands):
                sent.append((self.pending.copy(), hands.copy()))
                return True

        class Base:
            def __init__(self):
                self._control_state_lock = threading.Lock()
                self._stop_event = threading.Event()
                self.arm_interface = Arm()
                self.active = {"left_arm": False, "right_arm": False}
                self.gripper_trigger_value = dict.fromkeys(self.active, 0.)
                self.left_arm_hardware_joint_names = features.ARM_NAMES[:7]
                self.right_arm_hardware_joint_names = features.ARM_NAMES[7:]
                self.arm_joint_offsets = {name: i for i, name in enumerate(features.ARM_NAMES)}
                self.model_to_hardware_joint_map = {name: name for name in features.ARM_NAMES}
                self.placo_robot = SimpleNamespace(state=SimpleNamespace(q=[]))
                self.ref_ee_xyz = dict.fromkeys(self.active)
                self.ref_controller_xyz = dict.fromkeys(self.active, "gripped")
                self.arm_smoother = SimpleNamespace(
                    smooth_targets=lambda positions, velocities, goals: (positions, velocities),
                    _reset_state_from_measurement=lambda positions, velocities: None)
                self._workbench_xr_last = now
                self._balance_output_fd = 13
                self._balance_output_allowed = True
                self.fresh_state_timeout_s = .2
                self.dt = .02

            def _check_software_estop(self):
                return False

            def _build_hand_targets(self):
                return {side + "_hand": 1. - self.gripper_trigger_value[side + "_arm"]
                        for side in features.SIDES}

            def _apply_inactive_arm_return_step_limit(self, targets, reference):
                return targets.copy()

            def _update_robot_state(self):
                self.placo_robot.state.q = list(measured.values())

            def _process_xr_pose(self, delta, name):
                return delta, [0., 0., 0.]

        def entry(**settings):
            nonlocal now
            ctrl = X2Ros2TeleopController()
            ctrl._balance_pose = SimpleNamespace(hands=claws.copy(), step=lambda *_: (target, "reached"))
            ctrl._step_balance_pose(now)
            ctrl._send_command()
            self.assertEqual(sent[-1], (target, claws))
            self.assertEqual(ctrl._recent_balance_pose(now), (now, target, measured))
            ctrl._update_robot_state()
            self.assertEqual(ctrl.placo_robot.state.q, list(target.values()))
            self.assertEqual(ctrl.arm_smoother.smooth_targets(measured, {}, measured)[0], target)
            ctrl._balance_hold_claws = claws.copy()
            ctrl._balance_clutches = dict.fromkeys(features.SIDES, True)
            ctrl._balance_hand_used = dict.fromkeys(features.SIDES, False)
            ctrl.gripper_trigger_value["right_arm"] = 1.
            self.assertAlmostEqual(ctrl._build_hand_targets()["right_hand"], .92)
            self.assertEqual(ctrl._apply_inactive_arm_return_step_limit(measured, measured), target)
            for _ in range(20):
                hand_targets = ctrl._build_hand_targets()
            self.assertEqual(hand_targets["right_hand"], 0.)
            ongoing = ctrl._apply_inactive_arm_return_step_limit(measured, measured)
            self.assertEqual(ongoing, target)
            ctrl.active["left_arm"] = True
            ctrl._process_xr_pose([0., 0., 0.], "left_arm")
            self.assertEqual(ctrl._apply_inactive_arm_return_step_limit(measured, measured), target)
            ctrl._process_xr_pose([.01, 0., 0.], "left_arm")
            resumed = ctrl._apply_inactive_arm_return_step_limit(measured, measured)
            self.assertEqual(list(resumed.values()), [.08] * 7 + [.16] * 7)
            self.assertEqual(ctrl.arm_smoother.smooth_targets(measured, {}, measured)[0], target)

            ctrl.active["left_arm"] = False
            ctrl._balance_pose = SimpleNamespace(hands=claws.copy(), step=lambda *_: (None, "timeout"))
            ctrl._balance_pose_last_command = target
            ctrl._step_balance_pose(now)
            self.assertEqual(ctrl.arm_smoother.smooth_targets(measured, {}, target)[0], measured)
            ctrl._send_command()
            self.assertEqual(sent[-1], (target, claws))
            for _ in range(60):
                now += .02
                ctrl._workbench_xr_last = now
                ctrl._send_command()
            self.assertEqual(sent[-1], (measured, claws))
            changes = [abs(current[0][features.ARM_NAMES[0]] - previous[0][features.ARM_NAMES[0]])
                       for previous, current in zip(sent, sent[1:])]
            self.assertLessEqual(max(changes), .20 * ctrl.dt + 1e-9)

        options = features.decode_options(payload(mode="balance", camera="off"))
        with (patch.dict(entry.__globals__, X2Ros2TeleopController=Base),
              patch.object(features.runpy, "run_path", return_value={"main": entry}),
              patch.object(features.os, "read", side_effect=BlockingIOError),
              patch.object(features.os, "close"),
              patch.object(features.time, "monotonic", side_effect=lambda: now),
              patch.object(features.time, "time", return_value=20.), patch.object(features, "protocol")):
            features.run_controller(options, Path("."), 12, 13)

    def test_pico_walk_toggle_stops_then_realigns_without_restarting_controller(self):
        now = 10.
        incoming = deque([b"2"])
        velocity, arm_targets = [], []
        stdout = io.StringIO()
        xr = SimpleNamespace(pressed=False, stick=(0., 0.), grip=False, frame=0)
        pose = dict.fromkeys(features.ARM_NAMES, .1)
        cap = SimpleNamespace(min_value=-.5, max_value=.5)
        mode = SimpleNamespace(action_info=SimpleNamespace(action_desc=SPLIT, status=SimpleNamespace(value=100)),
                               body_status=SimpleNamespace(value=1), input_source=SimpleNamespace(name="test_walk"),
                               speed_status=SimpleNamespace(forward_bounds=cap, lateral_bounds=cap, angular_bounds=cap))

        def read(fd, size):
            if not incoming:
                raise BlockingIOError
            return incoming.popleft()

        class Velocity:
            def __init__(self):
                self.header = SimpleNamespace(stamp=None)

        class Arm:
            pending = None
            timestamp = 50.
            mc = SimpleNamespace(current=lambda: mode,
                                 standing_in=lambda target: mode.action_info.action_desc == target
                                 and mode.action_info.status.value == 100)

            def __init__(self):
                self.walking = BalanceWalking.__new__(BalanceWalking)
                self.walking.name = mode.input_source.name
                self.walking.node = SimpleNamespace(get_clock=lambda: SimpleNamespace(
                    now=lambda: SimpleNamespace(to_msg=lambda: now)))
                self.walking.message_type = Velocity
                self.walking.publisher = SimpleNamespace(publish=velocity.append, get_subscription_count=lambda: 2)
                self.walking.intent = WalkingIntent()
                self.walking.other_until = 0.
                self.walking.odom = None
                self.walking.status = ""

            def get_state_seq(self):
                return xr.frame

            def get_joint_positions(self):
                return pose.copy()

            def current_claws(self):
                return {"left_hand": .4, "right_hand": .4}

            def publish_upper_body(self, hands):
                arm_targets.append(self.pending.copy())
                return True

        class Base:
            def __init__(self):
                self._control_state_lock = threading.Lock()
                self._stop_event = threading.Event()
                self.arm_interface = Arm()
                self.arm_smoother = None
                self.fresh_state_timeout_s = .2
                self.dt = .02
                self.xr_client = SimpleNamespace(get_timestamp_ns=lambda: xr.frame,
                    get_button_state_by_name=lambda name: name == "X" and xr.pressed,
                    get_joystick_state=lambda side: xr.stick if side == "left" else (0., 0.),
                    get_key_value_by_name=lambda key: float(xr.grip), close=lambda: None)
                self._balance_output_fd = 13
                self._prev_arm_targets = None
                self._prev_hand_targets = {}
                self.manipulator_config = {"left_arm": {}, "right_arm": {}}
                self.active = dict.fromkeys(self.manipulator_config, False)
                for key in ("ref_ee_xyz", "ref_ee_quat", "ref_controller_xyz", "ref_controller_quat",
                            "filtered_controller_xyz", "filtered_controller_quat",
                            "_activation_true_counts", "_activation_false_counts"):
                    setattr(self, key, dict.fromkeys(self.manipulator_config, "old"))

            def _send_command(self):
                if not self._check_software_estop():
                    self.arm_interface.pending = self.ref_controller_xyz["left_arm"].copy()

            def _check_software_estop(self):
                return False

            def _is_control_active(self, config):
                return xr.grip

            def _update_ik(self):
                if self.ref_controller_xyz["left_arm"] is None:
                    self.ref_controller_xyz["left_arm"] = self.arm_interface.get_joint_positions()

        def entry(**settings):
            ctrl = X2Ros2TeleopController()

            def step(*, speed=None, seconds=.05):
                nonlocal now
                now += seconds
                xr.frame += 1
                if speed is not None:
                    ctrl.arm_interface.walking.odom = (now, speed, 0.)
                ctrl._update_ik()
                ctrl._send_command()

            step()
            step()
            self.assertEqual(arm_targets[-1], pose)
            xr.pressed, xr.stick = True, (0., .8)
            step()
            arms_before_walk = len(arm_targets)
            step()
            self.assertEqual(len(velocity), 0)
            self.assertEqual(stdout.getvalue().splitlines(), [WALK_REQUEST_PREFIX + "enter"])
            mode.action_info.action_desc = STAND
            incoming.append(b"walk-permit\n")
            step()
            self.assertEqual(len(velocity), 0, "held stick must return to neutral after switching")
            xr.pressed, xr.stick = False, (0., 0.)
            step()
            xr.stick = (0., .7)
            step()
            self.assertGreater(velocity[-1].forward_velocity, 0)
            mode.action_info.action_desc, mode.action_info.status.value = LOCOMOTION, 200
            step()
            self.assertGreater(velocity[-1].forward_velocity, 0)
            self.assertEqual(len(arm_targets), arms_before_walk)

            xr.pressed = True
            step(speed=.25)
            self.assertEqual(velocity[-1].forward_velocity, 0)
            for _ in range(8):
                step(speed=0.)
            self.assertEqual(stdout.getvalue().splitlines(), [WALK_REQUEST_PREFIX + "enter"])
            mode.action_info.action_desc, mode.action_info.status.value = STAND, 100
            step(speed=.15)
            step(speed=0.)
            for _ in range(8):
                step()
            self.assertEqual(stdout.getvalue().splitlines(), [WALK_REQUEST_PREFIX + "enter"])
            for _ in range(10):
                step(speed=0.)
            self.assertEqual(stdout.getvalue().splitlines(),
                             [WALK_REQUEST_PREFIX + "enter", WALK_REQUEST_PREFIX + "exit"])
            self.assertEqual(len(arm_targets), arms_before_walk)

            pose.update(dict.fromkeys(features.ARM_NAMES, .4))
            xr.pressed, xr.grip = False, True
            mode.action_info.action_desc = SPLIT
            incoming.append(b"arms-permit\n")
            step()
            step()
            self.assertEqual(len(arm_targets), arms_before_walk, "held grips may not reuse old references")
            xr.grip = False
            step()
            self.assertEqual(arm_targets[-1], pose)
            xr.grip = True
            step()
            self.assertEqual(arm_targets[-1], pose)
            self.assertEqual(ctrl._walk_phase, "arms")

        options = features.decode_options(payload(mode="balance", walking_switch=True, camera="off"))
        with (patch.dict(entry.__globals__, X2Ros2TeleopController=Base),
              patch.object(features.runpy, "run_path", return_value={"main": entry}),
              patch.object(features.os, "read", side_effect=read), patch.object(features.os, "close"),
              patch.object(features.time, "monotonic", side_effect=lambda: now),
              patch.object(features.time, "time", return_value=50.), patch.object(features, "protocol"),
              redirect_stdout(stdout)):
            features.run_controller(options, Path("."), 12, 13)

    def test_worker_pauses_for_pico_and_ros_feedback_and_resumes_from_fresh_state(self):
        events, telemetry = [], []
        stamps = iter([11, 12, 12, 13, 14, 15, 16])
        stop_event = SimpleNamespace(set=lambda: events.append("stop"))

        class Base:
            def __init__(self):
                self.xr_client = SimpleNamespace(get_timestamp_ns=lambda: next(stamps),
                                                get_key_value_by_name=lambda _: .5)
                self.arm_interface = SimpleNamespace(timestamp=50.)
                self.fresh_state_timeout_s = .2
                self.manipulator_config = {"left_arm": {}}
                self.active = {"left_arm": True}
                for key in ("ref_ee_xyz", "ref_ee_quat", "ref_controller_xyz", "ref_controller_quat",
                            "filtered_controller_xyz", "filtered_controller_quat"):
                    setattr(self, key, {"left_arm": "prior"})
                self._software_estop_pressed_since = 10.
                self._stop_event = stop_event

            def _update_ik(self):
                events.append(self.ref_controller_xyz["left_arm"])
                self.ref_controller_xyz["left_arm"] = "latest"

            def _check_software_estop(self):
                return False

        def entry(**options):
            controller = X2Ros2TeleopController()
            controller._update_ik()
            self.assertTrue(controller._check_software_estop())  # One cached sample is insufficient.
            controller._update_ik()
            self.assertFalse(controller._check_software_estop())
            controller._update_ik()
            self.assertTrue(controller._check_software_estop())
            self.assertIsNone(controller._software_estop_pressed_since)
            controller._update_ik()
            self.assertFalse(controller._check_software_estop())
            controller.arm_interface.timestamp = 49.
            controller._update_ik()
            self.assertTrue(controller._check_software_estop())
            controller.arm_interface.timestamp = 50.
            controller._update_ik()
            self.assertFalse(controller._check_software_estop())
            controller.arm_interface.timestamp = 49.
            controller._update_ik()
            self.assertTrue(controller._check_software_estop())

        with (patch.dict(entry.__globals__, X2Ros2TeleopController=Base),
              patch.object(features.runpy, "run_path", return_value={"main": entry}),
              patch.object(features.time, "time", return_value=50.),
              patch.object(features.time, "monotonic", side_effect=(10, 10.1, 11.8, 12, 12.1, 12.2, 12.3)),
              patch.object(features, "protocol", side_effect=lambda kind, **row: telemetry.append(row))):
            features.run_controller(features.DEFAULTS | {"camera": "off"}, Path("."), 12, 13)
        self.assertEqual(events, [None, None, None])
        self.assertIn("Pico 跟踪短暂中断", [row["warning"] for row in telemetry])
        self.assertIn("双臂 ROS 反馈短暂中断", [row["warning"] for row in telemetry])

    def test_bootstrap_announces_initialization_then_waits_for_permit(self):
        events = []

        class Base:
            def _initialize_camera(self):
                events.append("camera initialized")

        def entry(**options):
            X2Ros2TeleopController()._initialize_camera()
            events.append("controller threads can start")

        def read(fd, count):
            self.assertEqual((fd, count), (13, 1))
            self.assertEqual(events, ["camera initialized"])
            events.append("permit")
            return b"1"

        with (patch.dict(entry.__globals__, X2Ros2TeleopController=Base),
              patch.object(features.runpy, "run_path", return_value={"main": entry}),
              patch.object(features.os, "read", side_effect=read),
              patch.object(features.os, "close") as close):
            features.run_controller(features.DEFAULTS, Path("."), 12, 13)
        self.assertEqual(events, ["camera initialized", "permit", "controller threads can start"])
        close.assert_called_once_with(13)


class RecordingTests(unittest.TestCase):
    def test_app_and_pico_commands_share_recording_state(self):
        pressed = {}
        logger = SimpleNamespace(log_data=[], log_file=None)
        logger.reset = lambda: logger.log_data.clear()
        logger.save = lambda: setattr(logger, "log_file", "teleop_log_20261202_122000_1.pkl")
        xr = SimpleNamespace(get_button_state_by_name=lambda key: pressed.get(key, False))
        controller = SimpleNamespace(data_logger=logger, xr_client=xr, _is_logging=False)
        events = []
        with (patch.object(features.os, "set_blocking", create=True), patch.object(features, "protocol",
             lambda tag, **fields: events.append(fields))):
            recorder = features.Recorder(controller, 9)
            recorder.commands = lambda: ["record-start"]
            recorder.step()
            self.assertTrue(controller._is_logging)
            logger.log_data.extend([{}, {}])
            recorder.commands = lambda: []
            pressed["B"] = True
            recorder.step()
            recorder.step()
            self.assertFalse(controller._is_logging)
            self.assertEqual([e["state"] for e in events], ["recording", "saving", "saved"])
            self.assertEqual(events[-1]["samples"], 2)
            self.assertTrue(events[-1]["file"].endswith(".pkl"))
            pressed["B"] = False
            recorder.commands = lambda: ["record-start"]
            recorder.step()
            recorder.commands = lambda: ["record-save"]
            pressed["right_axis_click"] = True
            recorder.step()
            self.assertEqual(events[-1]["state"], "discarded")
            self.assertFalse(controller._is_logging)



class DatasetTests(unittest.TestCase):
    def test_scoped_catalog_and_atomic_export(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root / "20261202-120000-aabbccdd"
            folder.mkdir()
            clip = folder / "teleop_log_20261202_120000_1.pkl"
            clip.write_bytes(b"fixture")
            (folder / ".teleop_log_test.tmp.pkl").write_bytes(b"temporary")
            events = []
            with patch.object(features, "protocol", lambda kind, **row: events.append((kind, row))):
                features.list_clips(root)
                self.assertEqual([row for kind, row in events if kind == "SESSION"],
                                 [{"name": folder.name, "clips": 1}])
                clip_rows = [row for kind, row in events if kind == "CLIP"]
                self.assertEqual([row["file"] for row in clip_rows], [clip.name])
                self.assertFalse(clip_rows[0]["exported"])
                with self.assertRaises(ValueError):
                    features.clip_path(root, "../", clip.name)

                def convert(script, source, option, destination):
                    self.assertEqual(option, "--output-dir")
                    self.assertEqual(source, clip)
                    output = destination / "meta" / "info.json"
                    output.parent.mkdir(parents=True)
                    output.write_text("{}", encoding="utf-8")

                with patch.object(features, "invoke_script", side_effect=convert):
                    features.data_action("export", folder.name, clip.name, root=root)
                    self.assertEqual(events[-1][0], "EXPORT")
                    with self.assertRaises(ValueError):
                        features.data_action("export", folder.name, clip.name, root=root)

    def test_complete_session_catalog_survives_recent_clip_display_limit(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            newest = root / "20261202-130000-aabbccdd"
            older = root / "20261202-120000-aabbccdd"
            newest.mkdir()
            older.mkdir()
            for i in range(103):
                (newest / f"teleop_log_20261202_130000_{i}.pkl").touch()
            (older / "teleop_log_20261202_120000_1.pkl").touch()
            with patch.object(features, "protocol") as marker:
                features.list_clips(root)
            self.assertEqual(sum(item.args[0] == "CLIP" for item in marker.call_args_list), 100)
            self.assertEqual([item.kwargs for item in marker.call_args_list if item.args[0] == "SESSION"],
                             [{"name": newest.name, "clips": 103}, {"name": older.name, "clips": 1}])

    def test_batch_export_supports_whole_session_or_selected_records(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            one = root / "20261202-120000-aabbccdd"
            two = root / "20261202-120001-aabbccdd"
            for folder in (one, two):
                folder.mkdir()
            first, second, third = (one / "teleop_log_20261202_120000_1.pkl",
                                    one / "teleop_log_20261202_120001_2.pkl",
                                    two / "teleop_log_20261202_120002_3.pkl")
            for path in (first, second, third, one / "other.pkl"):
                path.touch()
            events, runs = [], []
            def convert(script, *args):
                paths = list(args[:args.index("--output-dir")])
                dest = args[args.index("--output-dir") + 1] / "meta"
                dest.mkdir(parents=True)
                (dest / "info.json").write_text(json.dumps({"total_episodes": len(paths)}), encoding="utf8")
                runs.append((paths, args))

            with (patch.object(features, "invoke_script", side_effect=convert),
                  patch.object(features, "protocol", side_effect=lambda tag, **row: events.append((tag, row)))):
                features.data_action("batch", payload(session=one.name, task="DT6_connector_insert"), root=root)
                dataset = root / events[-1][1]["name"]
                self.assertTrue((dataset / "meta/info.json").is_file())
                self.assertEqual(runs[0][0], [first, second])
                self.assertIn("--task=DT6_connector_insert", runs[0][1])
                features.data_action("batch", payload(clips=[third.relative_to(root).as_posix(),
                                                             first.relative_to(root).as_posix(),
                                                             first.relative_to(root).as_posix()]), root=root)
                self.assertEqual(runs[1][0], [first, third])
                self.assertFalse(any(str(arg).startswith("--task=") for arg in runs[1][1]))
                with self.assertRaises(ValueError):
                    features.data_action("batch", payload(clips=["../" + first.name]), root=root)
                with self.assertRaises(ValueError):
                    features.data_action("batch", payload(session=one.name, task="bad\nline"), root=root)
                events.clear()
                features.data_action("list", root=root)
            disk = next(row for tag, row in events if tag == "DISK")
            self.assertGreaterEqual(disk["total"], disk["free"])
            self.assertGreater(disk["total"], 0)
            self.assertEqual([row["episodes"] for tag, row in events if tag == "DATASET"], [2, 2])

    def test_delete_only_removes_the_whitelisted_pkl(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root / "20261202-120000-aabbccdd"
            folder.mkdir()
            clip = folder / "teleop_log_20261202_120000_1.pkl"
            clip.touch()
            exported = features.export_path(clip)
            exported.mkdir()
            invalid = folder / "other.pkl"
            invalid.touch()
            with patch.object(features, "protocol") as marker:
                with self.assertRaises(ValueError):
                    features.data_action("delete", folder.name, invalid.name, root=root)
                features.data_action("delete", folder.name, clip.name, root=root)
                marker.assert_called_once_with("DELETED", session=folder.name, file=clip.name)
            self.assertTrue(exported.is_dir())
            self.assertTrue(invalid.is_file())
            self.assertFalse(clip.exists())

    def test_trajectory_preflight_never_calls_replay_main(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root / "20261202-120000-aabbccdd"
            folder.mkdir()
            clip = folder / "teleop_log_20261202_120000_1.pkl"
            clip.touch()
            with patch.object(features.runpy, "run_path", return_value={
                "parse_args": lambda: object(), "load_raw_logs": lambda paths, args: "trajectory",
                "dry_run_summary": lambda trajectory, args: self.assertEqual(trajectory, "trajectory"),
            }) as load:
                features.data_action("preflight", folder.name, clip.name, root=root)
            self.assertNotEqual(load.call_args.kwargs["run_name"], "__main__")


if __name__ == "__main__":
    unittest.main()
