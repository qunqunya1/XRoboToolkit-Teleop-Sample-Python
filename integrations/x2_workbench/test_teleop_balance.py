import base64
import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace as Obj
import unittest
from unittest.mock import Mock, patch

from teleop_balance import (ARM_NAMES, COMMAND_TOPIC, JOINT_STAND, LOCOMOTION, PASSIVE, SOURCE, SPLIT, STAND,
                            ArmPoseRestore, BalanceMode, BalanceWalking, McFeedback, PicoButton, WALK_ZERO, WalkingIntent,
                            balance_node_name, claw_feedback, decode_arm_pose,
                            make_command, setup_balance_feedback)
from teleop_features import decode_options
from teleop_runtime import wait_for


class UpperBodyMessage:
    HAND_CLAW_OPEN_CLOSE = 1

    def __init__(self):
        self.header = Obj(stamp=None)


class BalanceTests(unittest.TestCase):
    def test_option_is_explicit_and_defaults_to_hal(self):
        encode = lambda fields: base64.b64encode(json.dumps(fields).encode()).decode()
        self.assertEqual(decode_options(encode({}))["mode"], "hal")
        self.assertEqual(decode_options(encode({"mode": "balance"}))["mode"], "balance")
        with self.assertRaisesRegex(ValueError, "模式无效"):
            decode_options(encode({"mode": "other"}))

    def test_walking_requires_neutral_and_obeys_speed_bounds_and_slew(self):
        intent = WalkingIntent()
        limits = ((-.2,.18),(-.5,.25),(-.2,.3))
        axes = (1.,-.8,-.9)
        self.assertIsNone(intent.update(1., axes, limits, can_drive=True, foreign=False))
        self.assertIsNone(intent.update(1.1, WALK_ZERO, limits, can_drive=True, foreign=False))
        value = intent.update(1.15, axes, limits, can_drive=True, foreign=False)
        self.assertTrue(all(item > 0 for item in value))
        self.assertAlmostEqual(value[0], .035)
        for i in range(20):
            value = intent.update(1.2+.05*i, axes, limits, can_drive=True, foreign=False)
        self.assertEqual(value,(.18,.25,.3))
        self.assertEqual(intent.update(2.21, WALK_ZERO, limits, can_drive=True, foreign=False), WALK_ZERO)
        self.assertIsNotNone(intent.update(2.26, axes, limits, can_drive=True, foreign=False))
        self.assertEqual(intent.update(2.3, None, (), can_drive=False, foreign=False), WALK_ZERO)
        self.assertIsNone(intent.update(2.35, axes, limits, can_drive=True, foreign=False))

    def test_full_stick_targets_for_all_six_directions(self):
        limits = ((-1., .8), (-1., 1.), (-1., 1.))
        for axes, expected in (
            ((1., 0., 0.), (.35, 0., 0.)), ((-1., 0., 0.), (-.35, 0., 0.)),
            ((0., -1., 0.), (0., .80, 0.)), ((0., 1., 0.), (0., -.80, 0.)),
            ((0., 0., -1.), (0., 0., .80)), ((0., 0., 1.), (0., 0., -.80)),
        ):
            with self.subTest(axes=axes):
                intent = WalkingIntent()
                intent.update(0., WALK_ZERO, limits, can_drive=True, foreign=False)
                for frame in range(1, 81):
                    intent.update(frame * .02, axes, limits, can_drive=True, foreign=False)
                self.assertEqual(intent.velocity, expected)

    def test_walker_publishes_same_source_zero_and_yields_to_vendor_controller(self):
        saved = []
        walker = BalanceWalking.__new__(BalanceWalking)
        walker.name = "sdk_xlq_walk_test"
        walker.node = Obj(get_clock=lambda: Obj(now=lambda: Obj(to_msg=lambda: "test_stamp")))
        walker.message_type = UpperBodyMessage
        walker.publisher = Obj(publish=saved.append, get_subscription_count=lambda: 2)
        walker.intent = WalkingIntent()
        walker.other_until = 0.
        walker.odom = None
        cap = Obj(min_value=-.5, max_value=.5)
        state = Obj(action_info=Obj(action_desc=STAND, status=Obj(value=100)), body_status=Obj(value=1),
                    input_source=Obj(name=walker.name),
                    speed_status=Obj(forward_bounds=cap, lateral_bounds=cap, angular_bounds=cap))
        walker.update(2., state, WALK_ZERO, permitted=True)
        state.action_info.status.value = 200
        walker.update(2.04, state, (1.,0.,0.), permitted=True)
        self.assertGreater(saved[-1].forward_velocity, 0)
        self.assertEqual(saved[-1].source, walker.name)
        state.action_info.action_desc = LOCOMOTION
        walker.update(2.08, state, (1.,0.,0.), permitted=True)
        self.assertGreater(saved[-1].forward_velocity, 0)
        state.action_info.action_desc = SPLIT
        walker.update(2.12, state, (1.,0.,0.), permitted=True)
        self.assertEqual(saved[-1].forward_velocity, 0)
        state.action_info.action_desc = STAND
        walker.update(2.2, None, None, permitted=False)
        self.assertEqual(saved[-1].forward_velocity, 0)
        walker.update(2.25, state, WALK_ZERO, permitted=True)
        walker.update(2.3, state, (1.,0.,0.), permitted=True)
        with patch("teleop_balance.time.monotonic", return_value=2.31):
            walker.observe_velocity(Obj(source="rc", forward_velocity=.2, lateral_velocity=0., angular_velocity=0.))
        before = len(saved)
        walker.update(2.35, state, (1.,0.,0.), permitted=True)
        walker.update(3.4, state, (1.,0.,0.), permitted=True)
        self.assertEqual(len(saved), before)

    def test_pico_button_requires_release_and_new_frames_for_each_hold(self):
        button = PicoButton()
        for i in range(1, 15):
            self.assertFalse(button.update(True, i, i * .05))
        self.assertFalse(button.update(False, 15, .75))
        for i in range(16, 26):
            self.assertFalse(button.update(True, i, i * .05))
        self.assertTrue(button.update(True, 26, 1.3))
        for i in range(27, 39):
            self.assertFalse(button.update(True, i, i * .05))
        self.assertFalse(button.update(False, 39, 1.95))
        self.assertFalse(button.update(True, 40, 2.))
        self.assertFalse(button.update(True, 40, 2.55))
        for i in range(52, 66):
            self.assertFalse(button.update(True, i, i * .05))
        self.assertFalse(button.update(False, 66, 3.3))
        for i in range(67, 77):
            self.assertFalse(button.update(True, i, i * .05))
        self.assertTrue(button.update(True, 77, 3.85))

    def test_pose_restore_respects_motion_rate_and_measured_arrival(self):
        current = dict.fromkeys(ARM_NAMES, 0.0)
        target = dict.fromkeys(ARM_NAMES, .25)
        self.assertEqual(decode_arm_pose(base64.b64encode(json.dumps(list(target.values())).encode())), (target, None))
        for invalid in ([0.0] * 13, [False] * 14, [math.nan] * 14):
            with self.assertRaises(ValueError):
                decode_arm_pose(base64.b64encode(json.dumps(invalid).encode()))
        move = ArmPoseRestore(current, target, {}, 0., .02, 1.2, 4.)
        self.assertLess(move.duration, .70)
        last = last_velocity = 0.
        for i in range(1, 140):
            points, phase = move.step(i * .02, current)
            position = points[ARM_NAMES[0]]
            self.assertGreaterEqual(position, last)
            velocity = (position - last) / .02
            self.assertLessEqual(velocity, .70 + 1e-8)
            self.assertLessEqual(abs(velocity - last_velocity) / .02, 3.2 + 1e-8)
            self.assertIsNone(phase)
            last = position
            last_velocity = velocity
        self.assertAlmostEqual(last, .25)
        for i in range(140, 153):
            _, phase = move.step(i * .02, target)
        self.assertEqual(phase, "reached")

        stalled = ArmPoseRestore(current, target, {}, 0., .02, 1.2, 4.)
        for i in range(301):
            points, phase = stalled.step(i * .02, current)
        self.assertEqual((points, phase), (None, "timeout"))

    def test_command_preset_uses_saved_feedback_to_verify_arrival(self):
        encoded = base64.b64encode(json.dumps({"target": [.25] * 14, "measured": [.17] * 14}).encode())
        target, measured = decode_arm_pose(encoded)
        current = dict.fromkeys(ARM_NAMES, 0.)
        restore = ArmPoseRestore(current, target, {}, 0., .02, 1.2, 4., measured_goal=measured)
        for frame in range(1, 55):
            points, phase = restore.step(frame * .02, measured)
        self.assertEqual((points, phase), (target, "reached"))
        with self.assertRaises(ValueError):
            decode_arm_pose(base64.b64encode(json.dumps({"target": [.25] * 14, "measured": [0.] * 13}).encode()))

    def test_default_pose_restore_halves_the_trajectory_time_with_user_limits_preserved(self):
        current = dict.fromkeys(ARM_NAMES, 0.)
        for distance in (.005, .08, .25, 1.):
            with self.subTest(distance=distance):
                target = dict.fromkeys(ARM_NAMES, distance)
                prior_duration = max(.6, 1.875 * distance / .35,
                                     math.sqrt((10 / math.sqrt(3)) * distance / .8))
                move = ArmPoseRestore(current, target, {}, 0., .02, 1.2, 4.)
                self.assertAlmostEqual(move.duration, prior_duration / 2)
        limited = ArmPoseRestore(current, dict.fromkeys(ARM_NAMES, .25), {}, 0., .02, .3, .8)
        self.assertGreaterEqual(limited.duration, 1.875 * .25 / .3)
        self.assertGreaterEqual(limited.duration, math.sqrt((10 / math.sqrt(3)) * .25 / .8))

    def test_old_saved_shoulder_angles_reach_the_native_command_unchanged(self):
        current = dict.fromkeys(ARM_NAMES, 0.)
        hands = {"left_hand": .4, "right_hand": .5}
        for degrees in (-4.521, -4.872):
            with self.subTest(degrees=degrees):
                angles = [0.] * 14
                index = ARM_NAMES.index("left_shoulder_roll_joint")
                angles[index] = math.radians(degrees)
                encoded = base64.b64encode(json.dumps(angles).encode())
                target, measured = decode_arm_pose(encoded)
                self.assertIsNone(measured)
                restore = ArmPoseRestore(current, target, hands, 0., .02, 1.2, 4.)
                for frame in range(1, 121):
                    points, phase = restore.step(frame * .02, target)
                message = make_command(UpperBodyMessage, None, points, hands)
                self.assertEqual(message.arm_pos, angles)
                self.assertEqual(phase, "reached")

    def test_message_reorders_dict_and_uses_official_non_hal_fields(self):
        stamp = Obj(sec=2, nanosec=6)
        reversed_positions = dict(reversed(list(zip(ARM_NAMES, range(14)))))
        msg = make_command(UpperBodyMessage, stamp, reversed_positions, {"right_hand": 0.25, "left_hand": 0.75})
        self.assertEqual(msg.arm_pos, list(range(14)))
        self.assertEqual(msg.hand_pos, [0.75, 0.25])
        self.assertEqual(msg.head_pos, [0, 0])
        self.assertEqual(msg.hand_sub_mode, 1)
        self.assertEqual(msg.source, SOURCE)
        self.assertEqual(msg.header.stamp, stamp)
        reversed_positions[ARM_NAMES[0]] = math.nan
        with self.assertRaises(ValueError):
            make_command(UpperBodyMessage, stamp, reversed_positions, {"left_hand": 0.5, "right_hand": 0.5})

    def test_claw_handover_requires_actual_normalized_feedback(self):
        msg = Obj(left_hand_type=Obj(value=2), right_hand_type=Obj(value=2),
                  left_hands=[Obj(position=0.72, faultcode=0)], right_hands=[Obj(position=0.39, faultcode=0)])
        self.assertEqual(claw_feedback(msg), {"left_hand": 0.72, "right_hand": 0.39})
        msg.left_hands[0].faultcode = 1
        self.assertIsNone(claw_feedback(msg))
        msg.left_hands[0].faultcode = 0
        msg.right_hand_type.value = 1
        self.assertIsNone(claw_feedback(msg))

    def test_worker_keeps_feedback_but_creates_only_upper_body_command_publisher(self):
        created = []
        packets = []
        node_names = []
        listeners = {}
        fake_hal = object()

        class Group:
            def __init__(self, node_name, state_topic, command_topic, joint_names):
                self.timestamp = -1
                node_names.append(node_name)
                self.create_publisher(fake_hal, command_topic, None)

            def create_publisher(self, msg_type, topic, qos):
                created.append((msg_type, topic))
                return Obj(publish=packets.append, get_subscription_count=lambda: 1)

            def create_subscription(self, msg_type, topic, callback, qos):
                listeners[topic] = callback
                if msg_type is hand_state:
                    callback(Obj(left_hand_type=Obj(value=2), right_hand_type=Obj(value=2),
                                 left_hands=[Obj(position=0.8, faultcode=0)], right_hands=[Obj(position=0.7, faultcode=0)]))

            def wait_for_state(self, timeout): return True
            def get_state_seq(self): return 4
            def get_clock(self): return Obj(now=lambda: Obj(to_msg=lambda: "stamp"))

        hand_state = object()
        module = Obj(Ros2JointGroupInterface=Group, JointCommandArray=fake_hal,
                     rclpy=Obj(ok=lambda: False, init=Mock()),
                     MultiThreadedExecutor=lambda: Obj(add_node=lambda node: None, spin=lambda: None))
        controller = Obj(arm_state_topic="/aima/hal/joint/arm/state", arm_hardware_joint_names=ARM_NAMES,
                         enable_head_state_feedback=False, initial_state_timeout_s=0.2)
        msgs = Obj(HandStateArray=hand_state, McCommonState=object(), UpperBodyCommandArray=UpperBodyMessage)
        handler_options = Obj(NO=object())
        with patch.dict(sys.modules, {"aimdk_msgs.msg": msgs, "rclpy.signals": Obj(SignalHandlerOptions=handler_options)}), patch(
            "teleop_balance.stream_qos", return_value=None
        ):
            name = balance_node_name(Path("20261210-162452-4b34ebc3"))
            setup_balance_feedback(controller, module, name)
        self.assertEqual(node_names, ["x2_workbench_mc_teleop_20261210_162452_4b34ebc3"])
        module.rclpy.init.assert_called_once_with(args=None, signal_handler_options=handler_options.NO)
        self.assertEqual(created, [(UpperBodyMessage, COMMAND_TOPIC)])
        arm = controller.arm_interface
        arm.publish_command(dict.fromkeys(ARM_NAMES, 0.25), {})
        arm.publish_upper_body(arm.current_claws())
        self.assertEqual(packets, [])
        listeners["/aima/mc/common/state"](Obj(
            action_info=Obj(action_desc=SPLIT, status=Obj(value=100)), body_status=Obj(value=1)))
        arm.publish_upper_body(arm.current_claws())
        self.assertEqual(packets[0].arm_pos, [0.25] * 14)

    def test_stand_request_requires_upright_and_an_available_service_unless_already_standing(self):
        factory = BalanceMode.__new__(BalanceMode)
        factory.ros = Obj(spin_once=lambda *args, **kwargs: None)
        factory.node = object()
        factory.client = Obj(service_is_ready=lambda: False)
        monitor = McFeedback.__new__(McFeedback)
        monitor.last = None
        factory.feedback = monitor
        self.assertFalse(factory.stand_request_ready(STAND))
        msg = Obj(action_info=Obj(action_desc=JOINT_STAND, status=Obj(value=100)), body_status=Obj(value=2))
        monitor.receive(msg)
        with self.assertRaisesRegex(RuntimeError, "未确认直立"):
            factory.stand_request_ready(STAND)
        msg.body_status.value = 1
        self.assertFalse(factory.stand_request_ready(STAND))
        factory.client.service_is_ready = lambda: True
        self.assertTrue(factory.stand_request_ready(STAND))
        msg.action_info.status.value = 200
        self.assertFalse(factory.stand_request_ready(STAND))
        msg.action_info = Obj(action_desc=STAND, status=Obj(value=100))
        factory.client.service_is_ready = lambda: False
        self.assertTrue(factory.stand_request_ready(STAND))
        with self.assertRaisesRegex(RuntimeError, "无法请求站姿预备"):
            factory.stand_request_ready(JOINT_STAND)
        msg.action_info.action_desc = PASSIVE
        factory.client.service_is_ready = lambda: True
        self.assertTrue(factory.stand_request_ready(JOINT_STAND))
        msg.body_status.value = 0
        with self.assertRaisesRegex(RuntimeError, "未确认直立"):
            factory.stand_request_ready(JOINT_STAND)
        msg.body_status.value = 1
        with self.assertRaisesRegex(RuntimeError, "先点击「进入站姿预备」"):
            factory.stand_request_ready(STAND)

    def test_handoff_requires_a_new_standing_frame_after_xr_start(self):
        for incoming in (STAND, JOINT_STAND, None):
            with self.subTest(incoming=incoming):
                factory = BalanceMode.__new__(BalanceMode)
                factory.requested = False
                factory.change = Mock()
                factory.feedback = McFeedback.__new__(McFeedback)
                clock = Obj(now=15.)

                def state(mode):
                    return Obj(action_info=Obj(action_desc=mode, status=Obj(value=100)), body_status=Obj(value=1))

                def spin():
                    if incoming is not None and clock.now >= 15.3:
                        factory.feedback.receive(state(incoming))

                def advance(delay):
                    clock.now += delay

                factory.sample = spin
                check = Mock()
                with patch("teleop_balance.time.monotonic", side_effect=lambda: clock.now), patch(
                    "teleop_runtime.time.sleep", side_effect=advance
                ):
                    factory.feedback.last = (14.9, state(STAND))
                    if incoming == STAND:
                        factory.enter(wait_for, check)
                        factory.change.assert_called_once_with(SPLIT)
                        self.assertTrue(factory.requested)
                    else:
                        message = JOINT_STAND if incoming else "回读超时"
                        with self.assertRaisesRegex(RuntimeError, message):
                            factory.enter(wait_for, check)
                        factory.change.assert_not_called()
                        self.assertFalse(factory.requested)
                    self.assertGreaterEqual(check.call_count, 3)

    def test_fresh_mode_and_standing_are_required(self):
        # Initialize only the status storage. This test has no ROS runtime.
        monitor = McFeedback.__new__(McFeedback)
        monitor.last = None
        self.assertFalse(monitor.standing_in(STAND))
        msg = Obj(action_info=Obj(action_desc=STAND, status=Obj(value=100)), body_status=Obj(value=1))
        monitor.receive(msg)
        self.assertTrue(monitor.standing_in(STAND))
        self.assertFalse(monitor.standing_in(SPLIT))
        msg.action_info.action_desc = SPLIT
        msg.body_status.value = 2
        self.assertFalse(monitor.standing_in(SPLIT))
        msg.body_status.value = 1
        msg.action_info.status.value = 200
        self.assertFalse(monitor.standing_in(SPLIT))
        msg.action_info.status.value = 100
        monitor.last = (monitor.last[0] - 1, msg)
        self.assertFalse(monitor.standing_in(SPLIT))


if __name__ == "__main__":
    unittest.main()
