"""AimDK upper-body output for the X2 workbench's native balance session."""
import base64
import json
import math
import threading
import time


COMMAND_TOPIC = "/mc/upper_body_command"
COMMAND_TYPE = "aimdk_msgs/msg/UpperBodyCommandArray"
WALK_TOPIC = "/aima/mc/locomotion/velocity"
WALK_TYPE = "aimdk_msgs/msg/McLocomotionVelocity"
WALK_INPUT_SERVICE = "/aimdk_5Fmsgs/srv/SetMcInputSource"
WALK_FRAME_AGE = .15
WALK_ZERO = (0., 0., 0.)
WALK_REQUEST_PREFIX = "X2_TELEOP_WALK_REQUEST "
STATUS_TOPIC = "/aima/mc/common/state"
ACTION_SERVICE = "/aimdk_5Fmsgs/srv/SetMcAction"
NODE_NAME = "x2_workbench_mc_teleop"
SOURCE = "xlq.workbench.upper_body"
PASSIVE = "PASSIVE_DEFAULT"
JOINT_STAND = "JOINT_DEFAULT"
STAND = "STAND_DEFAULT"
SPLIT = "UPPERBODY_REMOTE_SPLIT"
LOCOMOTION = "LOCOMOTION_DEFAULT"
WALK_MODES = (STAND, LOCOMOTION)
STAND_PREDECESSOR = {JOINT_STAND: PASSIVE, STAND: JOINT_STAND}
STAND_LABEL = {JOINT_STAND: "站姿预备", STAND: "稳定站立"}
ARM_NAMES = tuple(
    f"{side}_{joint}_joint"
    for side in ("left", "right")
    for joint in ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow",
                  "wrist_yaw", "wrist_pitch", "wrist_roll")
)
SIDES = ("left", "right")
STATUS_MAX_AGE_S = 0.5
POSE_PREFIX = "pose-restore "
POSE_SELECT_PREFIX = "pose-select "
POSE_CANCEL = "pose-cancel"
POSE_LINE_LIMIT = 1152


def is_pose_action(action):
    return action == POSE_CANCEL or (
        action.startswith((POSE_PREFIX, POSE_SELECT_PREFIX)) and len(action) <= POSE_LINE_LIMIT)


class PicoButton:
    """Trigger once per hold, using changing Pico frames and a prior release."""
    def __init__(self, hold_seconds=0.5):
        self.hold_seconds = hold_seconds
        self.stamp = None
        self.last = None
        self.armed = False
        self.started = None

    def update(self, pressed, stamp, now):
        if not stamp or stamp == self.stamp:
            return False
        self.stamp = stamp
        if self.last is None or now - self.last > .25:
            self.armed = False
            self.started = None
        self.last = now
        if not pressed:
            self.armed = True
            self.started = None
        elif self.armed:
            if self.started is None:
                self.started = now
            if now - self.started >= self.hold_seconds:
                self.armed = False
                self.started = None
                return True
        return False


def arm_pose_angles(angles):
    if (isinstance(angles, list) and len(angles) == len(ARM_NAMES)
            and all(type(value) in (int, float) and math.isfinite(value) for value in angles)):
        return dict(zip(ARM_NAMES, angles))
    raise ValueError("恢复姿态必须包含双臂 14 个有效关节角。")


def decode_arm_pose(payload):
    try:
        pose = json.loads(base64.b64decode(payload, validate=True))
        if isinstance(pose, dict):
            return arm_pose_angles(pose.get("target")), arm_pose_angles(pose.get("measured"))
        return arm_pose_angles(pose), None
    except (ValueError, OverflowError):
        pass
    raise ValueError("恢复姿态必须包含双臂 14 个有效关节角。")


class ArmPoseRestore:
    """Interpolate from measured joint state and wait for measured arrival."""
    def __init__(self, current, target, hands, now, period, max_velocity, max_acceleration, *, measured_goal=None):
        self.origin = current
        self.target = target
        self.measured_goal = target if measured_goal is None else measured_goal
        self.delta = {name: target[name] - current[name] for name in ARM_NAMES}
        self.hands = hands
        self.period = period
        self.last = now
        self.elapsed = 0.0
        self.settle_started = self.arrived = None
        distance = max(map(abs, self.delta.values()))
        # Halving the quintic blend time doubles velocity and quadruples acceleration.
        velocity = min(.70, max_velocity)
        acceleration = min(3.2, max_acceleration)
        self.duration = max(.30, 1.875 * distance / velocity,
                            math.sqrt((10 / math.sqrt(3)) * distance / acceleration))

    def advance(self, now):
        self.elapsed += min(max(now - self.last, 0.0), self.period)
        self.last = now
        progress = min(self.elapsed / self.duration, 1.0)
        if progress >= 1.0:
            return self.target
        blend = progress ** 3 * (10 + progress * (-15 + 6 * progress))
        return {name: self.origin[name] + blend * self.delta[name] for name in ARM_NAMES}

    def step(self, now, measured):
        targets = self.advance(now)
        if self.elapsed < self.duration:
            return targets, None
        if self.settle_started is None:
            self.settle_started = now
        error = max(abs(measured[name] - self.measured_goal[name]) for name in ARM_NAMES)
        if error <= .035:
            if self.arrived is None:
                self.arrived = now
            if now - self.arrived >= .15:
                return self.target, "reached"
        else:
            self.arrived = None
        if now - self.settle_started > 3:
            return None, "timeout"
        return self.target, None


def balance_node_name(log_dir):
    return f"{NODE_NAME}_{log_dir.name.replace('-', '_')}"


def describe_publishers(endpoints):
    return "，".join(
        f"{endpoint.node_namespace.rstrip('/')}/{endpoint.node_name} (GUID {bytes(endpoint.endpoint_gid).hex()})"
        for endpoint in endpoints
    )


def stream_qos():
    from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy

    # Volatile also accepts the official transient-local status publisher,
    # while requiring fresh MC state rather than a cached state on discovery.
    return QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT,
                      durability=DurabilityPolicy.VOLATILE)


def make_command(message_type, stamp, targets, hands):
    arm = [float(targets[name]) for name in ARM_NAMES]
    openings = [float(hands[side + "_hand"]) for side in SIDES]
    if not all(math.isfinite(value) for value in arm) or not all(0 <= value <= 1 for value in openings):
        raise ValueError("运控双臂或夹爪目标无效。")
    msg = message_type()
    msg.header.stamp = stamp
    msg.source = SOURCE
    msg.hand_sub_mode = message_type.HAND_CLAW_OPEN_CLOSE
    msg.arm_pos = arm
    msg.head_pos = [0.0, 0.0]  # The SDK ignores head targets in split mode.
    msg.hand_pos = openings
    return msg


def claw_feedback(message):
    positions = {}
    for side in SIDES:
        kind = getattr(message, side + "_hand_type").value
        joints = getattr(message, side + "_hands")
        if kind != 2 or len(joints) != 1 or joints[0].faultcode:
            return None
        position = float(joints[0].position)
        if not 0 <= position <= 1:
            return None
        positions[side + "_hand"] = position
    return positions


class McFeedback:
    def __init__(self, node):
        from aimdk_msgs.msg import McCommonState

        self.last = None
        self.subscription = node.create_subscription(McCommonState, STATUS_TOPIC, self.receive, stream_qos())

    def receive(self, message):
        self.last = time.monotonic(), message

    def current(self, *, after=None):
        sample = self.last
        if sample is None or (after is not None and sample[0] < after):
            return None
        return sample[1] if time.monotonic() - sample[0] <= STATUS_MAX_AGE_S else None

    def standing_in(self, mode):
        message = self.current()
        return (message is not None and message.action_info.action_desc == mode
                and message.action_info.status.value in (0, 100) and message.body_status.value == 1)


def walking_state(state):
    # STAND and LOCOMOTION briefly report TRANSITION during normal gait changes.
    return (state is not None and state.body_status.value == 1
            and state.action_info.action_desc in WALK_MODES
            and state.action_info.status.value in (0, 100, 200))


class ModeRejected(RuntimeError):
    pass


class BalanceMode:
    """Observe and release an operator-requested factory mode within the session lock."""
    def __init__(self, node, ros):
        from aimdk_msgs.srv import SetMcAction

        self.node = node
        self.ros = ros
        self.feedback = McFeedback(node)
        self.service_type = SetMcAction
        self.client = node.create_client(SetMcAction, ACTION_SERVICE)
        self.requested = False

    def sample(self):
        self.ros.spin_once(self.node, timeout_sec=0)

    def standing_ready(self, *, after=None):
        self.sample()
        state = self.feedback.current(after=after)
        if state is None:
            return False
        mode = state.action_info.action_desc or "未知"
        posture = state.body_status.value
        action_status = state.action_info.status.value
        if mode != STAND or posture != 1 or action_status not in (0, 100):
            raise RuntimeError(f"原厂运控未处于稳定站立（模式 {mode}，动作状态 {action_status}，姿态 {posture}）。")
        return True

    def ready(self):
        if not self.standing_ready():
            return False
        endpoints = self.node.get_publishers_info_by_topic(COMMAND_TOPIC)
        if endpoints:
            raise RuntimeError(f"启动前原厂上肢指令话题已有发布器：{describe_publishers(endpoints)}")
        return self.client.service_is_ready()

    def stand_request_ready(self, target):
        self.sample()
        state = self.feedback.current()
        if state is None:
            return False
        mode = state.action_info.action_desc
        previous = STAND_PREDECESSOR[target]
        if state.body_status.value != 1:
            raise RuntimeError("原厂姿态回读未确认直立，未请求站立模式切换。")
        if mode not in (previous, target):
            if target == STAND and mode == PASSIVE:
                raise RuntimeError("当前为零力矩模式。请先点击「进入站姿预备」。")
            raise RuntimeError(f"原厂当前模式为 {mode or '未知'}，无法请求{STAND_LABEL[target]}。")
        return self.feedback.standing_in(target) or (
            self.feedback.standing_in(previous) and self.client.service_is_ready())

    def receiver_online(self):
        return any(endpoint.topic_type == COMMAND_TYPE
                   for endpoint in self.node.get_subscriptions_info_by_topic(COMMAND_TOPIC))

    def matches(self, mode):
        self.sample()
        return self.feedback.standing_in(mode)

    def walking(self):
        self.sample()
        return walking_state(self.feedback.current())

    def change(self, mode):
        if not self.client.service_is_ready():
            raise ModeRejected("原厂运动模式服务不可用。")
        request = self.service_type.Request()
        request.header.stamp = self.node.get_clock().now().to_msg()
        request.source = SOURCE
        request.command.action_desc = mode
        future = self.client.call_async(request)
        self.ros.spin_until_future_complete(self.node, future, timeout_sec=1.5)
        if not future.done():
            raise RuntimeError(f"未收到原厂模式 {mode} 的服务应答，请核对模式回读。")
        result = future.result().response
        if result.header.code != 0 or result.status.value != 1:
            raise ModeRejected(f"原厂拒绝切换至 {mode}（{result.header.code}）：{result.message}")

    def enter(self, wait_for, check):
        started = time.monotonic()
        wait_for(lambda: self.standing_ready(after=started), 2,
                 "原厂稳定站立回读超时，未请求上肢分控。", check)
        self.requested = True
        try:
            self.change(SPLIT)
        except ModeRejected:
            self.requested = False
            raise

    def leave(self, wait_for, *, walking=False):
        if not self.requested:
            return
        wait_for(lambda: self.matches(STAND) or self.feedback.standing_in(SPLIT), 8 if walking else 3,
                 "原厂站立模式无法核实，请在原厂侧确认接管状态。")
        if self.feedback.standing_in(SPLIT):
            self.change(STAND)
            wait_for(lambda: self.matches(STAND), 4, "原厂稳定站立回读未确认。")


def walking_source_name(log_dir):
    return "sdk_xlq_walk_" + log_dir.name.rsplit("-", 1)[-1]


class WalkingInputSource:
    """Registers only the current workbench session's low-priority walking source."""
    def __init__(self, node, ros, name):
        from aimdk_msgs.msg import McInputAction
        from aimdk_msgs.srv import SetMcInputSource

        self.node, self.ros, self.name = node, ros, name
        self.actions = McInputAction
        self.service_type = SetMcInputSource
        self.client = node.create_client(SetMcInputSource, WALK_INPUT_SERVICE)
        self.attempted = False

    def change(self, action):
        request = self.service_type.Request()
        request.request.header.stamp = self.node.get_clock().now().to_msg()
        request.action.value = action
        request.input_source.name = self.name
        request.input_source.priority = 20
        request.input_source.timeout = 350
        future = self.client.call_async(request)
        self.ros.spin_until_future_complete(self.node, future, timeout_sec=1.2)
        if not future.done() or future.result() is None:
            raise RuntimeError("原厂走跑输入源服务未应答。")
        code = future.result().response.header.code
        if code != 0:
            raise RuntimeError(f"原厂走跑输入源操作失败（{code}）。")

    def register(self):
        if not self.client.service_is_ready():
            raise RuntimeError("原厂走跑输入源服务未就绪。")
        self.attempted = True
        self.change(self.actions.INPUTACTION_ADD)

    def close(self):
        if self.attempted:
            self.change(self.actions.INPUTACTION_DELETE)
            self.attempted = False


def stick_axis(value, scale):
    if not math.isfinite(value):
        raise ValueError("摇杆值无效")
    magnitude = max(0., min(1., abs(value)) - .12) / .88
    return math.copysign(magnitude * scale, value)


class WalkingIntent:
    """Gates and slews velocity targets while allowing immediate zero on release."""
    def __init__(self):
        self.armed = False
        self.velocity = WALK_ZERO
        self.last_update = None

    def update(self, now, axes, limits, *, can_drive, foreign):
        dt = 0. if self.last_update is None else min(.08, max(0., now - self.last_update))
        self.last_update = now
        previous = self.velocity
        self.velocity = WALK_ZERO
        if foreign or not can_drive:
            self.armed = False
            return WALK_ZERO if previous != WALK_ZERO and not foreign else None
        forward, lateral, yaw = axes
        requested = (stick_axis(forward, .35), stick_axis(-lateral, .80), stick_axis(-yaw, .80))
        if requested == WALK_ZERO:
            self.armed = True
            return WALK_ZERO if previous != WALK_ZERO else None
        if not self.armed:
            return None
        desired = tuple(max(lo, min(hi, value)) for value, (lo, hi) in zip(requested, limits))
        self.velocity = tuple(
            max(lo, min(hi, old + max(-rate*dt, min(rate*dt, target-old))))
            for old, target, rate, (lo, hi) in zip(previous, desired, (.7, .7, 1.), limits))
        return self.velocity if self.velocity != WALK_ZERO or previous != WALK_ZERO else None


class BalanceWalking:
    def __init__(self, node, name):
        from aimdk_msgs.msg import McLocomotionVelocity
        from nav_msgs.msg import Odometry

        self.node, self.name = node, name
        self.message_type = McLocomotionVelocity
        self.publisher = node.create_publisher(McLocomotionVelocity, WALK_TOPIC, stream_qos())
        self.velocity_subscription = node.create_subscription(
            McLocomotionVelocity, WALK_TOPIC, self.observe_velocity, stream_qos())
        self.odom_subscription = node.create_subscription(
            Odometry, "/aima/mc/leg_odometry", self.observe_odometry, stream_qos())
        self.intent = WalkingIntent()
        self.other_until = 0.
        self.odom = None
        self.status = "等待行走许可"

    def observe_velocity(self, message):
        if message.source != self.name and any(abs(value) > .002 for value in (
                message.forward_velocity, message.lateral_velocity, message.angular_velocity)):
            self.other_until = time.monotonic() + 1.

    def observe_odometry(self, message):
        twist = message.twist.twist
        linear = math.hypot(twist.linear.x, twist.linear.y)
        yaw = abs(twist.angular.z)
        self.odom = (time.monotonic(), linear, yaw) if math.isfinite(linear + yaw) else None

    def stationary(self, now):
        return self.stationary_sample(now) is not None

    def stationary_sample(self, now):
        sample = self.odom
        if (self.intent.velocity == WALK_ZERO and sample is not None and now - sample[0] <= .4
                and sample[1] <= .04 and sample[2] <= .08 and now >= self.other_until):
            return sample[0]
        return None

    def update(self, now, state, axes, *, permitted, restoring=False, stopping=False):
        foreign = now < self.other_until
        bounds = state.speed_status if walking_state(state) else None
        limits = tuple((item.min_value, item.max_value) for item in
                       (bounds.forward_bounds, bounds.lateral_bounds, bounds.angular_bounds)) if bounds else ()
        limits_ok = len(limits) == 3 and all(math.isfinite(lo) and math.isfinite(hi) and lo <= 0 <= hi
                                             for lo, hi in limits) and any(lo < hi for lo, hi in limits)
        can_drive = (permitted and not restoring and limits_ok and axes is not None
                     and all(math.isfinite(axis) for axis in axes) and self.publisher.get_subscription_count() > 1)
        target = self.intent.update(now, axes, limits, can_drive=can_drive, foreign=foreign)
        if stopping and not foreign and bounds is not None and state.input_source.name == self.name:
            target = WALK_ZERO
        if target is not None:
            selected = state.input_source.name if state is not None else self.name
            # The vendor accepts zeros from every source. Never stop another controller's stream.
            if not foreign and (target != WALK_ZERO or selected in ("", self.name)):
                msg = self.message_type()
                msg.header.stamp = self.node.get_clock().now().to_msg()
                msg.source = self.name
                msg.forward_velocity, msg.lateral_velocity, msg.angular_velocity = target
                self.publisher.publish(msg)
        if foreign:
            self.status = "其他输入源正在行走"
        elif restoring:
            self.status = "恢复双臂中"
        elif not can_drive:
            self.status = "行走已暂停"
        elif not self.intent.armed:
            self.status = "请将摇杆回中"
        elif self.intent.velocity != WALK_ZERO:
            self.status = "已请求移动" if state.input_source.name == self.name else "等待原厂仲裁"
        else:
            self.status = "摇杆走路已就绪"

    def telemetry(self, now):
        sample = self.odom
        return dict(status=self.status, target=list(self.intent.velocity),
                    base_speed=sample[1] if sample is not None and now - sample[0] <= .4 else None)


def setup_balance_feedback(controller, upstream, node_name, walk_source=None):
    """Reuse the repository's state cache without creating HAL command publishers."""
    from aimdk_msgs.msg import HandStateArray, UpperBodyCommandArray
    from rclpy.signals import SignalHandlerOptions

    class ArmInterface(upstream.Ros2JointGroupInterface):
        def __init__(self):
            super().__init__(node_name=node_name, state_topic=controller.arm_state_topic,
                             command_topic=None, joint_names=controller.arm_hardware_joint_names)
            self.pending = None
            self.claws = None
            self.mc = McFeedback(self)
            self.publisher = self.create_publisher(UpperBodyCommandArray, COMMAND_TOPIC, stream_qos())
            self.walking = BalanceWalking(self, walk_source) if walk_source is not None else None
            self.hand_subscription = self.create_subscription(
                HandStateArray, "/aima/hal/joint/hand/state", self.receive_claws, stream_qos())

        def create_publisher(self, msg_type, topic, *args, **kwargs):
            # The upstream state-cache constructor unconditionally requests its HAL publisher.
            if msg_type is upstream.JointCommandArray and topic is None:
                return None
            return super().create_publisher(msg_type, topic, *args, **kwargs)

        def _state_callback(self, message):
            observed = {entry.name for entry in self._iter_joint_entries(message)
                        if math.isfinite(entry.position) and math.isfinite(entry.velocity)}
            if not set(ARM_NAMES).issubset(observed):
                self.timestamp = -1.0
                return
            super()._state_callback(message)

        def receive_claws(self, message):
            values = claw_feedback(message)
            self.claws = (time.monotonic(), values) if values is not None else None

        def current_claws(self):
            sample = self.claws
            return sample[1] if sample is not None and time.monotonic() - sample[0] <= STATUS_MAX_AGE_S else None

        def publish_command(self, joint_targets, command_specs, joint_velocities=None):
            self.pending = dict(joint_targets)

        def publish_upper_body(self, hands):
            if (self.pending is not None and self.mc.standing_in(SPLIT)
                    and self.publisher.get_subscription_count()):
                self.publisher.publish(make_command(UpperBodyCommandArray, self.get_clock().now().to_msg(),
                                                    self.pending, hands))
                return True
            return False

    if set(controller.arm_hardware_joint_names) != set(ARM_NAMES) or controller.enable_head_state_feedback:
        raise RuntimeError("原厂分控要求 X2 双臂关节映射，并保持头部反馈通道关闭。")
    if not upstream.rclpy.ok():
        upstream.rclpy.init(args=None, signal_handler_options=SignalHandlerOptions.NO)
    controller._executor = upstream.MultiThreadedExecutor()
    controller.arm_interface = ArmInterface()
    controller.head_interface = None
    controller.hand_interface = None
    controller._executor.add_node(controller.arm_interface)
    controller._spin_thread = threading.Thread(target=controller._executor.spin, name="x2_ros2_spin", daemon=True)
    controller._spin_thread.start()
    if not controller.arm_interface.wait_for_state(controller.initial_state_timeout_s):
        raise RuntimeError("原厂分控未收到完整双臂关节反馈。")
    end = time.monotonic() + controller.initial_state_timeout_s
    while controller.arm_interface.current_claws() is None:
        if time.monotonic() >= end:
            raise RuntimeError("原厂分控需要两侧 OmniPicker 的有效开度反馈。")
        time.sleep(0.05)
    controller._arm_last_state_seq = controller.arm_interface.get_state_seq()
    controller._ros2_setup_complete = True
