import contextlib
import io
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import teleop_runtime as teleop


class Scenario:
    """A loopback-only control model. No SDK, SSH, processes, or robot access."""
    def __init__(self, *, enabled=True, foreign=False, pc_error=False, exit_cause="stop",
                 failed_release=False, restart_panel=False):
        self.events = []
        self.enabled = enabled
        self.foreign = foreign
        self.pc_error = pc_error
        self.exit_cause = exit_cause
        self.failed_release = failed_release
        self.restart_panel = restart_panel
        self.received = True
        self.running = False
        self.worker = None
        self.ready = self
        self.lock_open = True
        self.active = False
        self.flushed = 0
        self.permitted = False

    def state(self):
        if self.restart_panel and self.running:
            raise RuntimeError("机载实例已更换")
        return dict(connection="live", control_state="idle" if self.enabled else "released",
                    control_owner=None, emergency_stop=dict(latched=False),
                    publisher_control=dict(enabled=self.enabled,
                                           groups=["arm"] if self.enabled or self.failed_release else [],
                                           release_error="故障" if self.failed_release and not self.enabled else None))

    def change(self, enabled):
        if enabled:
            assert not self.running and not self.lock_open and not self.foreign
        else:
            assert self.lock_open and not self.running
        self.events.append("enable" if enabled else "disable")
        self.enabled = enabled

    def check(self):
        if self.active and self.exit_cause in ("stop", "disconnect"):
            raise teleop.StopRequested(self.exit_cause)

    def start_pc(self):
        if self.pc_error:
            raise RuntimeError("XR port is occupied")
        self.events.append("pc")

    def flush_record_actions(self):
        self.flushed += 1

    def start_graph(self):
        self.events.append("graph")

    def endpoints_match(self, running):
        return not self.foreign and running == self.running

    def start_worker(self, fd, log_dir):
        assert fd == 397 and self.lock_open and not self.enabled and not self.foreign
        self.events.append("start")
        self.running = True
        self.worker = self

    def poll(self):
        return self.returncode

    @property
    def returncode(self):
        return None if self.running else 0

    def is_set(self):
        self.active = True
        return True

    def send_signal(self, signal):
        assert self.lock_open and not self.enabled
        self.events.append("stop")
        self.running = False

    def wait(self, timeout):
        assert not self.running

    def fileno(self):
        return 397

    def close(self):
        self.lock_open = False


class RuntimeTests(unittest.TestCase):
    def run_session(self, session, *, reset=False, balance=False, mc_available=True, mc_receiver=True):
        clock = SimpleNamespace(value=0.0)
        def tick(delay):
            clock.value += delay

        phases = []
        lock = SimpleNamespace(fileno=session.fileno, close=session.close)
        runtime = SimpleNamespace(
            **{name: getattr(session, name) for name in
               ("start_pc", "start_graph", "endpoints_match", "flush_record_actions")},
            check_pc=lambda: None, tracking=session,
            options={"walking": False}, walking_active=False,
            ready=SimpleNamespace(is_set=lambda: True), initialized=SimpleNamespace(is_set=lambda: True),
            allow_worker_start=lambda: setattr(session, "permitted", True),
            worker=None, walking_source=None, prepare_walking=lambda *_: None,
            close=lambda: session.events.append("cleanup"),
        )
        def start(fd, log_dir):
            session.start_worker(fd, log_dir)
            runtime.worker = session
        runtime.start_worker = start

        def start_reset(fd):
            start(fd, None)
            session.events[-1] = "xr-reset"
            polls = 0

            def poll():
                nonlocal polls
                polls += 1
                if polls >= 3:
                    session.running = False
                return session.returncode

            session.poll = poll

        runtime.start_reset_worker = start_reset
        if balance:
            runtime.tracking = SimpleNamespace(is_set=lambda: True)
            runtime.balance = SimpleNamespace(ready=lambda: mc_available, sample=lambda: None,
                                              receiver_online=lambda: mc_receiver,
                                              matches=lambda mode: True, requested=False)

            def enter(wait_for, check):
                check()
                assert session.running and session.permitted and not session.enabled and session.lock_open
                runtime.balance.requested = True
                session.events.append("split")

            def leave(wait_for, *, walking=False):
                assert not session.running and not session.enabled and session.lock_open
                session.events.append("stand")

            def grant(permit):
                assert permit == b"2" and session.events[-1] == "split"
                session.events.append("output-permit")
                session.active = True

            runtime.balance.enter = enter
            runtime.balance.leave = leave
            runtime.finish_worker_permits = grant

        with (patch.object(teleop.time, "monotonic", lambda: clock.value),
              patch.object(teleop.time, "sleep", tick),
              patch.object(teleop, "status", lambda phase, message: phases.append(phase)),
              patch.object(teleop, "RESET_ENTRY", SimpleNamespace(is_file=lambda: True)),
              contextlib.redirect_stdout(io.StringIO())):
            result = teleop.supervise(session, runtime, session, lock, Path("."), reset=reset, balance=balance)
        return result, phases

    def test_balance_grants_output_after_split_and_returns_before_release(self):
        session = Scenario()
        result, _ = self.run_session(session, balance=True)
        self.assertEqual(result, 0)
        self.assertEqual(session.events, ["graph", "pc", "disable", "start", "split", "output-permit",
                                         "stop", "stand", "cleanup"])
        self.assertFalse(session.enabled)

    def test_balance_requires_online_mc_before_releasing_panel(self):
        session = Scenario()
        result, phases = self.run_session(session, balance=True, mc_available=False)
        self.assertEqual(result, 1)
        self.assertEqual(phases[-1], "failed")
        self.assertEqual(session.events, ["graph", "cleanup"])
        self.assertTrue(session.enabled)

    def test_balance_no_command_permit_without_mc_receiver(self):
        session = Scenario()
        result, _ = self.run_session(session, balance=True, mc_receiver=False)
        self.assertEqual(result, 1)
        self.assertEqual(session.events, ["graph", "pc", "disable", "start", "split", "stop", "stand", "cleanup"])

    def test_walking_mode_handoff_waits_for_readback_without_restarting_session(self):
        runtime = teleop.Runtime(None, options={"walking": True})
        runtime.permit_fd = 12
        worker, pc = runtime.worker, runtime.pc = object(), object()
        modes = SimpleNamespace(actual=teleop.SPLIT, requested=None, samples=0)
        events = []

        def change(mode):
            modes.requested = mode
            modes.samples = 0
            events.append(("request", mode))

        def matches(mode):
            if modes.requested == mode:
                modes.samples += 1
                if modes.samples == 2:
                    modes.actual = mode
                    events.append(("confirmed", mode))
            return modes.actual == mode

        runtime.balance = SimpleNamespace(matches=matches, change=change, receiver_online=lambda: True)
        runtime.walking_graph_ready = lambda: True
        def permit(fd, payload):
            self.assertEqual(fd, 12)
            events.append(("permit", payload))

        with (patch.object(teleop.os, "write", side_effect=permit),
              patch.object(teleop.time, "sleep"), contextlib.redirect_stdout(io.StringIO())):
            runtime.walking_requests.append("enter")
            runtime.process_walking_request(lambda: True)
            self.assertTrue(runtime.walking_active)
            runtime.walking_requests.append("exit")
            runtime.process_walking_request(lambda: True)
            self.assertFalse(runtime.walking_active)
        self.assertEqual(events, [("request", teleop.STAND), ("confirmed", teleop.STAND), ("permit", b"walk-permit\n"),
                                  ("request", teleop.SPLIT), ("confirmed", teleop.SPLIT), ("permit", b"arms-permit\n")])
        self.assertIs(runtime.worker, worker)
        self.assertIs(runtime.pc, pc)

    def test_walking_handoff_does_not_grant_output_when_publisher_interlock_fails(self):
        runtime = teleop.Runtime(None, options={"walking": True})
        runtime.walking_requests.append("enter")
        runtime.balance = SimpleNamespace(matches=lambda mode: True, receiver_online=lambda: True)
        runtime.walking_graph_ready = lambda: False
        with patch.object(teleop.os, "write") as permit:
            with self.assertRaisesRegex(RuntimeError, "发布或接收端失效"):
                runtime.process_walking_request(lambda: True)
        permit.assert_not_called()

    def run_stand(self, session, *, target=teleop.STAND, initial_mode=None,
                  already_standing=False, confirm_switch=True, upright=True):
        mode = initial_mode or (target if already_standing else teleop.STAND_PREDECESSOR[target])
        phases = []
        clock = SimpleNamespace(value=0.0)

        def ready(requested):
            if not upright or mode not in (requested, teleop.STAND_PREDECESSOR[requested]):
                raise RuntimeError("前置姿态或模式不允许")
            return True

        def change(requested):
            nonlocal mode
            assert requested == target and session.lock_open and not session.enabled
            session.events.append("request-stand")
            if confirm_switch:
                mode = requested

        def start_graph(*, factory=False):
            assert factory
            session.events.append("graph")

        runtime = SimpleNamespace(
            start_graph=start_graph, endpoints_match=session.endpoints_match,
            balance=SimpleNamespace(stand_request_ready=ready, matches=lambda target: target == mode,
                                    change=change),
            close=lambda: session.events.append("cleanup"),
        )
        with (patch.object(teleop.time, "monotonic", lambda: clock.value),
              patch.object(teleop.time, "sleep", lambda delay: setattr(clock, "value", clock.value + delay)),
              patch.object(teleop, "status", lambda phase, message: phases.append((phase, message)))):
            result = teleop.request_stand_mode(session, runtime, session, target)
        return result, phases

    def test_stand_releases_and_requires_confirmed_factory_mode(self):
        session = Scenario()
        code, phases = self.run_stand(session)
        self.assertEqual(code, 0)
        self.assertEqual([phase for phase, _ in phases], ["preflight", "handoff", "standing", "stopped"])
        self.assertEqual(session.events, ["graph", "disable", "request-stand", "cleanup"])
        self.assertFalse(session.enabled)

    def test_prepare_stand_confirms_joint_mode_without_auto_chaining(self):
        session = Scenario()
        result, phases = self.run_stand(session, target=teleop.JOINT_STAND)
        self.assertEqual(result, 0)
        self.assertEqual(phases[-1], ("stopped", "已确认原厂站姿预备。"))
        self.assertEqual(session.events, ["graph", "disable", "request-stand", "cleanup"])
        self.assertFalse(session.enabled)

    def test_stable_cannot_skip_prepare_and_prepare_cannot_downgrade_stable(self):
        for target, initial in ((teleop.STAND, teleop.STAND_PREDECESSOR[teleop.JOINT_STAND]),
                                (teleop.JOINT_STAND, teleop.STAND)):
            with self.subTest(target=target, initial=initial):
                session = Scenario()
                result, phases = self.run_stand(session, target=target, initial_mode=initial)
                self.assertEqual(result, 1)
                self.assertEqual(phases[-1][0], "failed")
                self.assertEqual(session.events, ["graph", "cleanup"])
                self.assertTrue(session.enabled)

    def test_stand_uses_factory_feedback_when_dashboard_joint_feed_is_stale(self):
        session = Scenario()
        original = session.state
        session.state = lambda: {**original(), "connection": "stale", "feedback_age_ms": None}
        result, phases = self.run_stand(session)
        self.assertEqual(result, 0)
        self.assertEqual(phases[-1][0], "stopped")
        self.assertEqual(session.events, ["graph", "disable", "request-stand", "cleanup"])

    def test_stand_already_stable_does_not_change_publishers_or_request_motion(self):
        session = Scenario()
        self.assertEqual(self.run_stand(session, already_standing=True)[0], 0)
        self.assertEqual(session.events, ["graph", "cleanup"])
        self.assertTrue(session.enabled)

    def test_stand_declines_bad_posture_and_external_publishers(self):
        for session, upright in ((Scenario(), False), (Scenario(foreign=True), True)):
            with self.subTest(upright=upright):
                code, phases = self.run_stand(session, upright=upright)
                self.assertEqual(code, 1)
                self.assertEqual(phases[-1][0], "failed")
                self.assertNotIn("request-stand", session.events)

    def test_service_ack_without_state_readback_is_not_success(self):
        session = Scenario()
        code, phases = self.run_stand(session, confirm_switch=False)
        self.assertEqual(code, 1)
        self.assertEqual(session.events, ["graph", "disable", "request-stand", "cleanup"])
        self.assertIn("未收到稳定站立确认", phases[-1][1])

    def test_xr_reset_reuses_handoff_and_restores_without_pico(self):
        session = Scenario()
        result, phases = self.run_session(session, reset=True)
        self.assertEqual(result, 0)
        self.assertEqual(phases, ["preflight", "handoff", "resetting", "stopping", "stopped"])
        self.assertEqual(session.events, ["graph", "disable", "xr-reset", "enable", "cleanup"])

    def test_xr_reset_aborts_before_launch_if_other_publisher_present(self):
        session = Scenario(foreign=True)
        self.assertEqual(self.run_session(session, reset=True)[0], 1)
        self.assertEqual(session.events, ["graph", "disable", "cleanup"])

    def test_xr_reset_launch_uses_original_script_and_keeps_lock_fd(self):
        device = teleop.Runtime(None)
        with patch.object(device, "launch", return_value=object()) as launch:
            device.start_reset_worker(34)
        args = launch.call_args.args[0]
        self.assertEqual(args[2].as_posix(), "scripts/hardware/reset_x2_upper_body_zero.py")
        self.assertEqual(args[3:], ["--arm-command-topic", "/aima/hal/joint/arm/command"])
        self.assertEqual(launch.call_args.kwargs["pass_fds"], (34,))

    def test_ordered_handoff_and_stop(self):
        session = Scenario()
        result, phases = self.run_session(session)
        self.assertEqual(result, 0)
        self.assertEqual(phases, ["preflight", "handoff", "starting", "waiting-pico", "running", "stopping", "stopped"])
        self.assertEqual(session.events, ["pc", "graph", "disable", "start", "stop", "enable", "cleanup"])
        self.assertTrue(session.enabled)

    def test_preexisting_disabled_panel_stays_released(self):
        session = Scenario(enabled=False)
        self.assertEqual(self.run_session(session)[0], 0)
        self.assertEqual(session.events, ["pc", "graph", "start", "stop", "cleanup"])
        self.assertFalse(session.enabled)

    def test_port_conflict_never_releases_panel(self):
        session = Scenario(pc_error=True)
        self.assertEqual(self.run_session(session)[0], 1)
        self.assertEqual(session.events, ["cleanup"])
        self.assertTrue(session.enabled)

    def test_external_publisher_or_failed_release_never_launches(self):
        for args in (dict(foreign=True), dict(failed_release=True)):
            with self.subTest(**args):
                session = Scenario(**args)
                self.assertEqual(self.run_session(session)[0], 1)
                self.assertEqual(session.events, ["pc", "graph", "disable", "cleanup"])
                self.assertFalse(session.enabled)

    def test_ssh_loss_stops_before_restoring(self):
        session = Scenario(exit_cause="disconnect")
        self.assertEqual(self.run_session(session)[0], 0)
        self.assertEqual(session.events[-3:], ["stop", "enable", "cleanup"])

    def test_matching_same_container_pc_is_reused_without_start_or_stop(self):
        sockets = "LISTEN 127.0.0.1:60061 *:* pid=402,fd=4\nLISTEN *:63901 *:* pid=402,fd=6"
        runtime = teleop.Runtime(None)
        with (patch.object(teleop.Path, "is_file", return_value=True),
              patch.object(runtime, "pc_sockets", return_value=sockets),
              patch.object(teleop, "is_owned_pc", side_effect=lambda pid: pid == 402),
              patch.object(runtime, "launch") as launch,
              patch.object(teleop, "stop_worker") as stop):
            runtime.start_pc()
            runtime.check_pc()
            runtime.close()
            launch.assert_not_called()
            stop.assert_called_once_with(None)
        self.assertIsNone(teleop.pc_listener_pid(sockets.replace("pid=402,fd=6", "pid=403,fd=6")))
        self.assertIsNone(teleop.pc_listener_pid(sockets.splitlines()[0]))

    def test_observer_feedback_does_not_block_owned_teleop(self):
        session = Scenario()
        orig = session.state
        session.state = lambda: {**orig(), "connection": "stale", "feedback_age_ms": 300.}
        self.assertEqual(self.run_session(session)[0], 0)
        self.assertTrue(session.permitted)
        self.assertEqual(session.events[-3:], ["stop", "enable", "cleanup"])

    def test_release_error_still_stops_during_initialization(self):
        session = Scenario()
        orig = session.state
        def state():
            current = orig()
            if session.running:
                current["publisher_control"]["release_error"] = "test"
            return current
        session.state = state
        self.assertEqual(self.run_session(session)[0], 1)
        self.assertFalse(session.permitted)

    def test_stale_panel_still_blocks_the_native_reset_script(self):
        session = Scenario()
        orig = session.state
        session.state = lambda: {**orig(), "connection": "stale", "feedback_age_ms": 300.}
        self.assertEqual(self.run_session(session, reset=True)[0], 1)
        self.assertEqual(session.events, ["cleanup"])
        self.assertTrue(session.enabled)

    def test_hard_handoff_blocks_report_cause_and_preserve_panel(self):
        for fields, message in (
            (dict(emergency_stop=dict(latched=True)), "急停"),
            (dict(control_owner="tester"), "控制租约"),
            (dict(control_state="fault", fault="反馈故障"), "反馈故障"),
        ):
            with self.subTest(fields=fields):
                session = Scenario()
                original = session.state
                session.state = lambda: {**original(), **fields}
                with self.assertRaisesRegex(RuntimeError, message):
                    teleop.check_panel(session.state())
                self.assertEqual(self.run_session(session)[0], 1)
                self.assertEqual(session.events, ["cleanup"])
                self.assertTrue(session.enabled)

    def test_planning_limit_readback_does_not_add_handoff_gate(self):
        session = Scenario()
        original = session.state
        session.state = lambda: {**original(), "joint_limit_violations": [
            dict(name="left_shoulder_roll_joint", position_rad=-.124, lower_rad=-.061, upper_rad=2.993),
        ]}
        self.assertEqual(self.run_session(session)[0], 0)
        self.assertIn("start", session.events)

    def test_panel_instance_change_never_starts_or_restores_without_current_state(self):
        session = Scenario(restart_panel=True)
        # The instance stays changed after the simulated worker has stopped.
        base_state = session.state
        def state():
            if "start" in session.events:
                raise RuntimeError("机载实例已更换")
            return base_state()
        session.state = state
        self.assertEqual(self.run_session(session)[0], 1)
        self.assertEqual(session.events[-2:], ["stop", "cleanup"])
        self.assertFalse(session.enabled)

    def test_balance_graph_waits_for_dds_name_without_allowing_unattributed_publishers(self):
        runtime = teleop.Runtime(None)
        runtime.balance = object()
        runtime.balance_node = teleop.balance_node_name(Path("20261210-162452-4b34ebc3"))
        endpoint = SimpleNamespace(node_name="_NODE_NAME_UNKNOWN_", node_namespace="_NODE_NAMESPACE_UNKNOWN_",
                                   topic_type=teleop.COMMAND_TYPE, endpoint_gid=[0x42, 0x11])
        graph = [endpoint]
        runtime.node = SimpleNamespace(
            get_publishers_info_by_topic=lambda topic: graph if topic == teleop.COMMAND_TOPIC else [],
        )
        with contextlib.redirect_stdout(io.StringIO()) as logs:
            self.assertFalse(runtime.endpoints_match(True))
            self.assertFalse(runtime.endpoints_match(True))
            self.assertEqual(logs.getvalue().count("等待 ROS 识别"), 1)
            self.assertIn("GUID 4211", logs.getvalue())
            self.assertFalse(runtime.endpoints_match(False))
            endpoint.node_name = runtime.balance_node
            endpoint.node_namespace = "/"
            self.assertTrue(runtime.endpoints_match(True))
            self.assertFalse(runtime.endpoints_match(False))
            graph.clear()
            self.assertTrue(runtime.endpoints_match(False))

    def test_balance_exit_checks_own_walking_writer_with_unknown_metadata(self):
        runtime = teleop.Runtime(None, options={"walking": True})
        runtime.balance = object()
        runtime.balance_node = "this_session"
        runtime.walking_gid = b"x"
        graph = [SimpleNamespace(node_name="rc", node_namespace="/", endpoint_gid=b"y"),
                 SimpleNamespace(node_name="_NODE_NAME_UNKNOWN_", node_namespace="_NODE_NAMESPACE_UNKNOWN_",
                                 endpoint_gid=b"x")]
        runtime.node = SimpleNamespace(
            get_publishers_info_by_topic=lambda topic: graph if topic == teleop.WALK_TOPIC else [],
        )
        self.assertFalse(runtime.endpoints_match(False))
        graph.pop()
        self.assertTrue(runtime.endpoints_match(False))

    def test_balance_graph_rejects_previous_sessions_and_duplicate_writers(self):
        runtime = teleop.Runtime(None)
        runtime.balance = object()
        runtime.balance_node = teleop.balance_node_name(Path("20261210-162452-4b34ebc3"))
        old_name = teleop.balance_node_name(Path("20261210-162111-b7c5a578"))
        endpoint = SimpleNamespace(node_name=old_name, node_namespace="/",
                                   topic_type=teleop.COMMAND_TYPE, endpoint_gid=[0x93])
        graph = [endpoint]
        runtime.node = SimpleNamespace(
            get_publishers_info_by_topic=lambda topic: graph if topic == teleop.COMMAND_TOPIC else [],
        )
        with self.assertRaisesRegex(RuntimeError, f"{old_name}.*GUID 93"):
            runtime.endpoints_match(True)
        endpoint.node_name = runtime.balance_node
        graph.append(SimpleNamespace(node_name=runtime.balance_node, node_namespace="/",
                                     topic_type=teleop.COMMAND_TYPE, endpoint_gid=[0x94]))
        with self.assertRaisesRegex(RuntimeError, "GUID 93.*GUID 94"):
            runtime.endpoints_match(True)

    def test_active_graph_checks_later_groups_even_when_first_missing(self):
        runtime = teleop.Runtime(None)
        runtime.node = SimpleNamespace(
            get_publishers_info_by_topic=lambda topic: [SimpleNamespace(node_name="other", node_namespace="/")]
            if topic == teleop.HAND_TOPIC else [],
        )
        self.assertFalse(runtime.endpoints_match(False))
        with self.assertRaisesRegex(RuntimeError, "hand/command"):
            runtime.endpoints_match(True)


if __name__ == "__main__":
    unittest.main()
