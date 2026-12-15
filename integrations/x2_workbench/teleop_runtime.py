"""Run the existing X2 teleop entry as a supervised SSH session inside x2-xlq-dev."""
import ctypes
import json
from collections import deque
import os
from pathlib import Path
import re
import select
import signal
import subprocess
import sys
import threading
import time
import urllib.request

from teleop_features import (ARM_TOPIC, HEAD_TOPIC, HAND_TOPIC, DEFAULTS, ENTRY, LOG_ROOT,
                             PICO_CONNECT_SECONDS, RECORD_ACTIONS, WORKER_INITIALIZED,
                             data_action, decode_options, run_controller)

from teleop_balance import (BalanceMode, COMMAND_TOPIC, COMMAND_TYPE, JOINT_STAND, POSE_LINE_LIMIT, POSE_SELECT_PREFIX,
                            SPLIT, STAND, STAND_LABEL, STAND_PREDECESSOR, STATUS_TOPIC,
                            WALK_REQUEST_PREFIX, WALK_TOPIC, WALK_TYPE, WalkingInputSource, balance_node_name, describe_publishers,
                            is_pose_action, walking_source_name)

PANEL_URL = "http://127.0.0.1:8765"
TOPICS = {
    ARM_TOPIC: "x2_arm_ros2_interface",
    HEAD_TOPIC: "x2_head_ros2_interface",
    HAND_TOPIC: "x2_hand_ros2_interface",
}
RESET_ENTRY = Path("scripts/hardware/reset_x2_upper_body_zero.py")
RESET_TOPICS = {
    ARM_TOPIC: "x2_arm_zero_reset_interface",
    HEAD_TOPIC: "x2_head_zero_reset_interface",
    HAND_TOPIC: None,
    "/aima/hal/joint/leg/command": "x2_leg_zero_reset_interface",
    "/aima/hal/joint/waist/command": "x2_waist_zero_reset_interface",
}
LOCK_PATH = LOG_ROOT.parent / "workbench-teleop.lock"
SERVICE = "/workspace/container/x2-teleop-pc-service.sh"
PC_BINARY = Path("/home/dev/.local/share/xrobotoolkit-pc-service/v1.0.0/extracted/opt/apps/"
                 "roboticsservice/RoboticsServiceProcess")
PC_SOCKET_QUERY = ("ss", "-H", "-ltnp", "( sport = :60061 or sport = :63901 )")


class StopRequested(Exception):
    pass


def emit(message):
    sys.stdout.write(message + "\n")
    sys.stdout.flush()


def status(phase, message):
    emit("X2_TELEOP_STATUS " + json.dumps(dict(phase=phase, message=message[:750]), ensure_ascii=False))


class Panel:
    def __init__(self, instance):
        self.instance = instance
        self.client = "teleop-" + os.urandom(12).hex()
        self.http = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def request(self, path, fields=None, token=None):
        headers = {} if fields is None else {
            "Content-Type": "application/json", "Origin": PANEL_URL, "X-Panel-Token": token,
        }
        body = None if fields is None else json.dumps(fields).encode()
        request = urllib.request.Request(PANEL_URL + path, data=body, headers=headers)
        try:
            with self.http.open(request, timeout=1.5) as response:
                return json.load(response)
        except urllib.error.HTTPError as error:
            body = json.load(error)
            raise RuntimeError(body.get("error", str(error))) from error

    def state(self):
        value = self.request("/api/state")
        publishing = value.get("publisher_control", {})
        if (value.get("instance_id") != self.instance or value.get("backend") != "robot"
                or not publishing.get("available") or not publishing.get("teleop_interlock")):
            raise RuntimeError("机载面板已更换，或当前版本尚未启用遥操互锁。")
        return value

    def change(self, enabled):
        token = self.request("/api/session")["token"]
        self.state()
        self.request("/api/command", dict(
            op="publisher_control", client_id=self.client, enabled=enabled, confirmed=not enabled,
        ), token)


def released(state):
    value = state["publisher_control"]
    return value.get("enabled") is False and value.get("groups") == [] and not value.get("release_error")


class DesktopInput:
    def __init__(self):
        self.deadline = time.monotonic() + 12
        self.pending = b""
        self.received = False
        self.actions = deque(maxlen=8)
        self.pose_enabled = False
        self.stop = False

    def check(self):
        if self.stop:
            raise StopRequested("已请求停止。")
        while select.select([0], [], [], 0)[0]:
            block = os.read(0, 4096)
            if not block:
                raise StopRequested("工作台 SSH 已断开。")
            self.pending += block
            while b"\n" in self.pending:
                message, self.pending = self.pending.split(b"\n", 1)
                command = message.rstrip(b"\r").decode("ascii", errors="replace")
                if command == "stop":
                    raise StopRequested("已请求停止。")
                if command == "ping":
                    self.received = True
                    self.deadline = time.monotonic() + 8
                if command in RECORD_ACTIONS or (self.pose_enabled and is_pose_action(command)):
                    self.actions.append(command)
            if len(self.pending) > (POSE_LINE_LIMIT if self.pose_enabled else 64):
                raise StopRequested("工作台心跳格式异常。")
        if time.monotonic() >= self.deadline:
            raise StopRequested("工作台心跳超时。")


def wait_for(test, seconds, error, check=lambda: None):
    until = time.monotonic() + seconds
    while True:
        check()
        if test():
            return
        if time.monotonic() >= until:
            raise RuntimeError(error)
        time.sleep(0.15)


def exec_worker(parent, args):
    libc = ctypes.CDLL(None, use_errno=True)
    # Linux parent-death signal prevents a worker surviving an ungraceful supervisor exit.
    if libc.prctl(1, signal.SIGKILL, 0, 0, 0) != 0 or os.getppid() != parent:
        raise RuntimeError("无法建立遥操子进程的退出保护。")
    os.execvp(args[0], args)


def start_worker(args, **kwargs):
    command = [sys.executable, __file__, "--exec-worker", str(os.getpid()), *map(str, args)]
    return subprocess.Popen(command, stdin=subprocess.DEVNULL, start_new_session=True, **kwargs)


def stop_worker(process, first_signal=signal.SIGTERM):
    if process is None or process.poll() is not None:
        return
    try:
        process.send_signal(first_signal)
        process.wait(timeout=3)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait(timeout=3)
    except ProcessLookupError:
        process.wait(timeout=3)


def pc_listener_pid(sockets):
    by_port = {}
    for port in (60061, 63901):
        lines = [line for line in sockets.splitlines() if f":{port} " in line]
        if len(lines) != 1:
            return None
        pids = re.findall(r"pid=([0-9]+),", lines[0])
        if len(pids) != 1:
            return None
        by_port[port] = int(pids[0])
    return by_port[60061] if by_port[60061] == by_port[63901] else None


def is_owned_pc(pid):
    if pid is None:
        return False
    try:
        return (Path(f"/proc/{pid}/exe").resolve(strict=True) == PC_BINARY.resolve(strict=True)
                and os.readlink(f"/proc/{pid}/ns/pid") == os.readlink("/proc/self/ns/pid"))
    except OSError:
        return False


class Runtime:
    def __init__(self, host_input, options=None, configured=None):
        self.host_input = host_input
        self.options = DEFAULTS if options is None else options
        self.configured = configured
        self.record_fd = self.permit_fd = None
        self.initialized = threading.Event()
        self.ready = threading.Event()
        self.tracking = threading.Event()
        self.pc = self.worker = None
        self.reused_pc_pid = None
        self.log_threads = []
        self.node = None
        self.balance = None
        self.balance_node = None
        self.balance_graph_wait = None
        self.walking_source = None
        self.walking_gid = None
        self.walking_requests = deque()
        self.walking_active = False
        self.topics = TOPICS
        self.ros = None

    @staticmethod
    def pc_sockets():
        return subprocess.check_output(PC_SOCKET_QUERY, text=True, timeout=2)

    def start_pc(self):
        if not ENTRY.is_file() or not Path(SERVICE).is_file():
            raise RuntimeError("专属环境缺少遥操入口或 ARM64 PC Service。")
        sockets = self.pc_sockets()
        if sockets.strip():
            pid = pc_listener_pid(sockets)
            if not is_owned_pc(pid):
                raise RuntimeError("XR 端口 60061 或 63901 已被其他服务占用。")
            self.reused_pc_pid = pid
            emit("已复用本容器中手动启动的 PC Service。")
            return

        self.pc = self.launch([SERVICE])

        def owns_ports():
            self.check_pc()
            return pc_listener_pid(self.pc_sockets()) == self.pc.pid

        wait_for(owns_ports, 10, "无法确认两个 XR 端口均由本次服务监听。", self.host_input.check)

    def check_pc(self):
        if self.pc is not None and self.pc.poll() is None:
            return
        if is_owned_pc(self.reused_pc_pid):
            return
        raise RuntimeError("PC Service 已退出或失去连接。")

    def start_graph(self, *, factory=False):
        import rclpy
        from rclpy.signals import SignalHandlerOptions

        self.ros = rclpy
        rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
        self.node = rclpy.create_node("xlq_workbench_teleop_monitor")
        if factory or self.options["mode"] == "balance":
            self.balance = BalanceMode(self.node, rclpy)

    def balance_endpoint_matches(self, running):
        endpoints = self.node.get_publishers_info_by_topic(COMMAND_TOPIC)
        if not endpoints:
            self.balance_graph_wait = None
            return not running
        if not running:
            message = f"等待原厂上肢指令发布器退出 ROS 图：{describe_publishers(endpoints)}"
        else:
            endpoint = endpoints[0]
            if len(endpoints) != 1 or endpoint.topic_type != COMMAND_TYPE:
                raise RuntimeError(f"检测到其他 ROS 发布器：{COMMAND_TOPIC} · {describe_publishers(endpoints)}")
            if endpoint.node_name == self.balance_node and endpoint.node_namespace == "/":
                self.balance_graph_wait = None
                return True
            # Fast DDS discovers the writer before ROS node metadata arrives.
            # Wait for attribution without granting either worker permit.
            if (endpoint.node_name, endpoint.node_namespace) != ("_NODE_NAME_UNKNOWN_", "_NODE_NAMESPACE_UNKNOWN_"):
                raise RuntimeError(f"检测到其他 ROS 发布器：{COMMAND_TOPIC} · {describe_publishers(endpoints)}")
            message = f"等待 ROS 识别原厂上肢指令发布器：{describe_publishers(endpoints)}"
        if message != self.balance_graph_wait:
            self.balance_graph_wait = message
            emit(message)
        return False

    def endpoints_match(self, running):
        if self.balance is not None:
            factory_nodes = {(endpoint.node_namespace, endpoint.node_name) for endpoint in
                             self.node.get_publishers_info_by_topic(STATUS_TOPIC)}
            for topic in (*TOPICS, "/aima/hal/joint/waist/command", "/aima/hal/joint/leg/command"):
                if any((endpoint.node_namespace, endpoint.node_name) not in factory_nodes for endpoint in
                       self.node.get_publishers_info_by_topic(topic)):
                    raise RuntimeError("原厂分控检测到其他底层关节发布器：" + topic)
            matched = self.balance_endpoint_matches(running)
            if not running and self.options["walking"] and self.balance_node is not None:
                endpoints = self.node.get_publishers_info_by_topic(WALK_TOPIC)
                matched = matched and not any(
                    (endpoint.node_namespace, endpoint.node_name) == ("/", self.balance_node)
                    or bytes(endpoint.endpoint_gid) == self.walking_gid for endpoint in endpoints)
            return matched
        matched = True
        for topic, node_name in self.topics.items():
            endpoints = self.node.get_publishers_info_by_topic(topic)
            if running and (len(endpoints) > 1 or any(
                endpoint.node_name != node_name or endpoint.node_namespace != "/" for endpoint in endpoints
            )):
                raise RuntimeError("检测到其他 ROS 发布器：" + topic)
            matched = matched and bool(endpoints) == (running and node_name is not None)
        return matched

    def prepare_walking(self, log_dir, check):
        if not self.options["walking"]:
            return
        self.walking_source = WalkingInputSource(self.node, self.ros, walking_source_name(log_dir))

        wait_for(lambda: self.walking_graph_ready() and self.walking_source.client.service_is_ready(),
                 5, "未确认原厂走跑发布端和输入源服务。", check)
        self.walking_source.register()
        check()
        if not self.balance.matches(SPLIT):
            raise RuntimeError("注册走跑输入源后未确认原厂分控，未开放输出。")
        emit("Pico 左手柄 X 已绑定 · 单击切换走路，再点一次停稳并恢复双臂。")

    def walking_graph_ready(self):
        own = [endpoint for endpoint in self.node.get_publishers_info_by_topic(WALK_TOPIC)
               if endpoint.node_name == self.balance_node and endpoint.node_namespace == "/"]
        if len(own) != 1 or own[0].topic_type != WALK_TYPE:
            return False
        gid = bytes(own[0].endpoint_gid)
        if self.walking_gid is not None and self.walking_gid != gid:
            return False
        self.walking_gid = gid
        factory = {(endpoint.node_namespace, endpoint.node_name) for endpoint in
                   self.node.get_publishers_info_by_topic(STATUS_TOPIC)}
        return any(endpoint.topic_type == WALK_TYPE and
                   (endpoint.node_namespace, endpoint.node_name) in factory for endpoint in
                   self.node.get_subscriptions_info_by_topic(WALK_TOPIC))

    def process_walking_request(self, worker_running):
        if not self.walking_requests:
            return
        entering = self.walking_requests.popleft() == "enter"
        if entering == self.walking_active:
            raise RuntimeError("Pico 模式切换请求与当前会话不同步。")
        before, target = (SPLIT, STAND) if entering else (STAND, SPLIT)

        def check_handoff():
            if not worker_running() or not self.balance.receiver_online() or not self.walking_graph_ready():
                raise RuntimeError("模式切换中 ROS 发布或接收端失效。")

        check_handoff()
        if not self.balance.matches(before):
            raise RuntimeError("原厂模式回读已变化，未继续切换。")
        emit("双臂已暂停，正在切换到原厂稳定站立。" if entering else "已停稳，正在切回原厂上肢分控。")
        self.balance.change(target)
        wait_for(lambda: self.balance.matches(target), 5, "未收到目标运控模式回读。", check_handoff)
        self.walking_active = entering
        os.write(self.permit_fd, b"walk-permit\n" if entering else b"arms-permit\n")
        emit("已进入摇杆走路模式。请回中后再推动摇杆。" if entering else "已确认上肢分控。请松开握把，双臂从实测姿态重新接管。")

    def launch(self, args, pass_fds=(), watch_ready=False):
        process = start_worker(args, pass_fds=pass_fds, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                               text=True, encoding="utf-8", errors="replace", bufsize=1)

        def read_log():
            with process.stdout:
                for line in process.stdout:
                    if watch_ready and self.options["walking"] and line.startswith(WALK_REQUEST_PREFIX):
                        request = line[len(WALK_REQUEST_PREFIX):].strip()
                        if request in ("enter", "exit"):
                            self.walking_requests.append(request)
                        continue
                    if watch_ready and line.strip() == WORKER_INITIALIZED:
                        self.initialized.set()
                        continue
                    if watch_ready and line.strip() == "Teleoperation running. Press Ctrl+C to exit.":
                        self.ready.set()
                    if watch_ready and line.startswith("X2_TELEOP_TELEMETRY "):
                        try:
                            if json.loads(line.split(" ", 1)[1]).get("fresh"):
                                self.tracking.set()
                        except (ValueError, AttributeError):
                            pass
                    emit(line.rstrip())

        reader = threading.Thread(target=read_log, daemon=True)
        self.log_threads.append(reader)
        reader.start()
        return process

    def start_worker(self, lock_fd, log_dir):
        if self.balance is not None:
            self.balance_node = balance_node_name(log_dir)
        read_fd, self.record_fd = os.pipe()
        permit_read, self.permit_fd = os.pipe()
        os.set_blocking(self.record_fd, False)
        try:
            self.worker = self.launch([
                sys.executable, "-u", __file__, "--controller-worker", self.configured, log_dir, read_fd, permit_read,
            ], pass_fds=(lock_fd, read_fd, permit_read), watch_ready=True)
        finally:
            os.close(read_fd)
            os.close(permit_read)

    def allow_worker_start(self):
        if self.balance is None:
            self.finish_worker_permits(b"1")
        else:
            os.write(self.permit_fd, b"1")

    def finish_worker_permits(self, final_permit):
        if final_permit == b"2":
            # The balance worker reads this byte first, then receives pose actions on the same pipe.
            os.set_blocking(self.permit_fd, False)
            os.write(self.permit_fd, final_permit)
            self.host_input.pose_enabled = True
            return
        try:
            os.write(self.permit_fd, final_permit)
        finally:
            os.close(self.permit_fd)
            self.permit_fd = None

    def start_reset_worker(self, lock_fd):
        self.worker = self.launch([
            sys.executable, "-u", RESET_ENTRY, "--arm-command-topic", ARM_TOPIC,
        ], pass_fds=(lock_fd,))

    def flush_record_actions(self):
        while self.host_input.actions:
            action = self.host_input.actions.popleft()
            if is_pose_action(action):
                if self.balance is not None and self.permit_fd is not None:
                    try:
                        os.write(self.permit_fd, (action + "\n").encode("ascii"))
                    except (BrokenPipeError, BlockingIOError, UnicodeEncodeError):
                        if action.startswith(POSE_SELECT_PREFIX):
                            token = action[len(POSE_SELECT_PREFIX):].partition(" ")[0]
                            emit("X2_TELEOP_POSE_SELECTION " + json.dumps(dict(token=token, ready=False)))
                            raise RuntimeError("Pico 起点同步失败，停止遥操以清除旧绑定。")
                        else:
                            emit("X2_TELEOP_POSE " + json.dumps(
                                dict(state="rejected", message="姿态指令未送达遥操进程。"), ensure_ascii=False))
                continue
            if self.record_fd is None or not self.options["logging"]:
                continue
            try:
                os.write(self.record_fd, (action + "\n").encode("ascii"))
            except (BrokenPipeError, BlockingIOError):
                emit("采集指令未送达数据线程。")

    def close(self):
        try:
            stop_worker(self.pc)
        finally:
            for reader in self.log_threads:
                reader.join(timeout=1)
            if self.record_fd is not None:
                os.close(self.record_fd)
            if self.permit_fd is not None:
                os.close(self.permit_fd)
            if self.node is not None:
                self.node.destroy_node()
            if self.ros is not None and self.ros.ok():
                self.ros.shutdown()


class PanelFeedbackUnavailable(RuntimeError):
    pass


def check_panel(state, *, require_feedback=True):
    if state.get("emergency_stop", {}).get("latched"):
        raise RuntimeError("机载面板急停已锁定，无法交接。")
    if state.get("control_owner") is not None:
        raise RuntimeError("机载面板仍持有控制租约，无法交接。")
    control = state.get("control_state")
    if control not in ("idle", "holding", "released"):
        detail = state.get("fault") or state.get("arm_blocked") or control or "未知"
        raise RuntimeError(f"机载面板控制状态为 {control or '未知'}，无法交接：{detail}")
    connection = state.get("connection")
    if require_feedback and connection != "live":
        raise PanelFeedbackUnavailable(feedback_error(state))

def feedback_error(state):
    age = state.get("feedback_stream_age_ms", state.get("feedback_age_ms"))
    value = f"，关节消息年龄 {age:.0f} ms" if isinstance(age, (int, float)) else ""
    return f"机载关节反馈未就绪（{state.get('connection') or '未知'}{value}）。"


def check_release_readback(state):
    if state.get("emergency_stop", {}).get("latched"):
        raise RuntimeError("机载面板急停已锁定。")
    publish = state["publisher_control"]
    if not released(state):
        raise RuntimeError(f"机载发布权交接状态异常：enabled={publish.get('enabled')}, "
                           f"groups={publish.get('groups')}, error={publish.get('release_error')}。")


def wait_panel_ready(panel, check, seconds=4.0):
    until = time.monotonic() + seconds
    waiting = False
    while True:
        check()
        state = panel.state()
        try:
            check_panel(state)
        except PanelFeedbackUnavailable as error:
            if time.monotonic() >= until:
                raise PanelFeedbackUnavailable(str(error) + " 等待新反馈超时。") from error
            if not waiting:
                emit(str(error) + " 正在等待新反馈。")
                waiting = True
            time.sleep(.15)
        else:
            return state


def supervise(panel, runtime, host_input, lock, log_dir, *, reset=False, balance=False):
    previous_enabled = False
    release_requested = False
    can_restore = False
    failure = None
    completed_reset = False

    def check_inputs():
        host_input.check()
        if not reset:
            runtime.check_pc()

    try:
        status("preflight", "已通过 SSH 登录，正在检查专属机载面板。")
        wait_for(lambda: host_input.received, 10, "工作台未确认 SSH 就绪。", host_input.check)
        if reset:
            wait_panel_ready(panel, host_input.check)
            if not RESET_ENTRY.is_file():
                raise RuntimeError("专属遥操仓库缺少原生回零脚本。")
            runtime.topics = RESET_TOPICS
        else:
            check_panel(panel.state(), require_feedback=False)
            if balance:
                runtime.start_graph()
                wait_for(runtime.balance.ready, 6,
                         "未收到原厂运控状态或模式服务未就绪。请确认原厂运控已运行。",
                         host_input.check)
            runtime.start_pc()
        if not balance:
            runtime.start_graph()
        if reset:
            state = wait_panel_ready(panel, check_inputs)
        else:
            state = panel.state()
            check_panel(state, require_feedback=False)
        previous_enabled = state["publisher_control"]["enabled"] is True
        status("handoff", "正在确认面板已释放关节发布权。")
        if not released(state):
            release_requested = True
            panel.change(False)
        wait_for(lambda: released(panel.state()) and runtime.endpoints_match(False),
                 12, "发布器释放未完成，或 ROS 图上仍有其他控制源。", check_inputs)

        if reset:
            # The original reset script begins publishing without a worker permit.
            clear_since = time.monotonic()

            def graph_clear():
                nonlocal clear_since
                if not runtime.endpoints_match(False):
                    clear_since = time.monotonic()
                return time.monotonic() - clear_since >= 1.5

            wait_for(graph_clear, 6, "有其他 ROS 指令发布器。", check_inputs)
            state = wait_panel_ready(panel, check_inputs)
            check_release_readback(state)
            if not runtime.endpoints_match(False):
                raise RuntimeError("ROS 指令发布图发生变化。")

        def check_worker_inputs():
            check_inputs()
            if balance:
                runtime.balance.sample()
            state = panel.state()
            check_release_readback(state)
            if reset and state.get("connection") != "live":
                raise RuntimeError(feedback_error(state))

        if reset:
            status("resetting", "正在执行 XRoboToolkit 原生回零脚本。")
            runtime.start_reset_worker(lock.fileno())

            def reset_finished():
                if runtime.worker.poll() is not None:
                    return True
                runtime.endpoints_match(True)
                return False

            wait_for(reset_finished, 55, "XRoboToolkit 回零脚本执行超时。", check_worker_inputs)
            if runtime.worker.returncode:
                raise RuntimeError("XRoboToolkit 回零脚本异常退出，退出码 " + str(runtime.worker.returncode))
            completed_reset = True
        else:
            status("starting", "已交接发布权，正在启动遥操控制器。")
            runtime.start_worker(lock.fileno(), log_dir)

            def worker_can_start():
                check_worker_inputs()
                if runtime.worker.poll() is not None:
                    raise RuntimeError("遥操初始化进程已退出，退出码 " + str(runtime.worker.returncode))
                return runtime.endpoints_match(True) and runtime.initialized.is_set()

            wait_for(worker_can_start, 75, "遥操控制器初始化未就绪。")
            runtime.allow_worker_start()

            def worker_running():
                check_worker_inputs()
                if runtime.worker.poll() is not None:
                    raise RuntimeError("遥操进程已退出，退出码 " + str(runtime.worker.returncode))
                return runtime.endpoints_match(True) and runtime.ready.is_set()

            wait_for(worker_running, 8, "遥操控制线程未报告就绪。")
            status("waiting-pico", "遥操程序已启动，等待 Pico 跟踪和双臂反馈。")
            wait_for(lambda: worker_running() and runtime.tracking.is_set(), PICO_CONNECT_SECONDS + 5,
                     "未收到可用的 Pico 跟踪或双臂反馈。")
            if balance:
                status("handoff", "Pico 跟踪在线，正在复核原厂稳定站立。")

                def check_balance_handoff():
                    check_worker_inputs()
                    if not runtime.endpoints_match(True):
                        raise RuntimeError("原厂上肢指令发布器未就绪。")
                    if runtime.worker.poll() is not None:
                        raise RuntimeError("遥操进程已退出，未请求上肢分控。")

                runtime.balance.enter(wait_for, check_balance_handoff)
                wait_for(lambda: runtime.balance.matches(SPLIT) and runtime.balance.receiver_online(), 5,
                         "未确认原厂上肢分控或上肢指令接收端。", check_worker_inputs)
                if not runtime.endpoints_match(True):
                    raise RuntimeError("上肢分控发布图变化，未开放输出。")
                runtime.prepare_walking(log_dir, check_balance_handoff)
                runtime.finish_worker_permits(b"2")
            status("running", "原厂运控负责平衡，Pico 已接管双臂和夹爪。" if balance else
                   "Pico 跟踪在线，遥操已接管双臂和夹爪。")
            while True:
                if balance:
                    if runtime.options["walking"]:
                        runtime.process_walking_request(worker_running)
                    expected_mode = (runtime.balance.walking() and runtime.walking_graph_ready()
                                     if runtime.walking_active else runtime.balance.matches(SPLIT))
                    if not expected_mode or not runtime.balance.receiver_online():
                        raise RuntimeError("原厂运控状态或指令接收端失效，已停止遥操。")
                if not worker_running():
                    raise RuntimeError("遥操发布器已脱离 ROS 图。")
                runtime.flush_record_actions()
                time.sleep(0.2)
    except StopRequested as error:
        emit(str(error))
    except Exception as error:
        failure = str(error)
        emit(failure)
    finally:
        status("stopping", "正在核对回零脚本的 ROS 发布器。" if reset else "正在停止遥操并核对 ROS 发布器。")
        try:
            stop_worker(runtime.worker, signal.SIGINT)
            if runtime.worker is not None:
                wait_for(lambda: runtime.endpoints_match(False), 8, "ROS 指令发布器仍在图上。")
            if balance and runtime.balance is not None:
                if runtime.balance.requested:
                    runtime.balance.leave(wait_for, walking=runtime.options["walking"])
                    emit("已确认原厂稳定站立，上肢控制已交回。")
                if release_requested:
                    emit("保留面板底层发布关闭，避免与原厂运控争抢。")
            if previous_enabled and release_requested and not balance:
                wait_for(lambda: released(panel.state()) and runtime.endpoints_match(False), 8,
                         "面板释放状态或 ROS 发布图未确认。")
                can_restore = True
        except Exception as error:
            context = "原厂分控退出核对失败：" if balance else "面板发布权限未获确认："
            failure = (failure + " " if failure else "") + context + str(error)
        finally:
            try:
                if runtime.walking_source is not None:
                    runtime.walking_source.close()
            except Exception as error:
                failure = (failure + " " if failure else "") + "走跑输入源退出核对失败：" + str(error)
            # Close rather than LOCK_UN: if a worker could not be reaped its inherited
            # descriptor still keeps the interlock held until that worker really exits.
            lock.close()
        if can_restore:
            try:
                panel.change(True)
                wait_for(lambda: panel.state()["publisher_control"]["enabled"] is True,
                         5, "未收到面板发布权限恢复回读。")
                emit("面板发布权限已恢复，需要从当前姿态重新接管。")
            except Exception as error:
                failure = (failure + " " if failure else "") + str(error)
        try:
            runtime.close()
        except Exception as error:
            failure = (failure + " " if failure else "") + str(error)

    completion = "XRoboToolkit 回零脚本已执行结束。" if completed_reset else "已停止。"
    if can_restore and not failure:
        completion += " 面板发布权限已恢复，可从当前姿态接管。"
    elif release_requested or runtime.worker is not None:
        completion += " 请查看面板发布状态。"
    status("failed" if failure else "stopped", failure or completion)
    return int(failure is not None)


def request_stand_mode(panel, runtime, host_input, target):
    label = STAND_LABEL[target]
    try:
        status("preflight", "正在读取原厂运控姿态和机载面板状态。")
        wait_for(lambda: host_input.received, 10, "工作台未确认 SSH 就绪。", host_input.check)
        check_panel(panel.state(), require_feedback=False)
        runtime.start_graph(factory=True)
        factory = runtime.balance
        wait_for(lambda: factory.stand_request_ready(target), 6,
                 "未收到原厂运控状态，或模式切换服务未就绪。", host_input.check)
        if factory.matches(target):
            status("stopped", f"已确认原厂{label}。")
            return 0

        state = panel.state()
        check_panel(state, require_feedback=False)
        if not released(state):
            status("handoff", "正在释放工作台的底层关节发布。")
            panel.change(False)

        def ready_to_request():
            return released(panel.state()) and runtime.endpoints_match(False)

        wait_for(ready_to_request, 10, "未确认工作台发布已释放，或发现其他关节控制源。",
                 host_input.check)
        host_input.check()
        state = panel.state()
        check_panel(state, require_feedback=False)
        check_release_readback(state)
        if not factory.matches(target):
            if not factory.matches(STAND_PREDECESSOR[target]):
                raise RuntimeError(f"原厂姿态或前置模式已变化，未请求{label}。")
            if not runtime.endpoints_match(False):
                raise RuntimeError("关节指令发布图已变化，未请求切换。")
            status("standing", f"正在请求原厂{label}并核对回读。")
            host_input.check()
            factory.change(target)
            wait_for(lambda: factory.matches(target), 5,
                     f"未收到{label}确认，请核对原厂运控状态。", host_input.check)
        status("stopped", f"已确认原厂{label}。")
        return 0
    except Exception as error:
        status("failed", str(error))
        return 1
    finally:
        runtime.close()


def main(instance, settings, *, reset=False, stand_target=None):
    import fcntl

    options = decode_options(settings)
    host_input = DesktopInput()
    for sig in (signal.SIGTERM, signal.SIGHUP, signal.SIGINT):
        signal.signal(sig, lambda *_: setattr(host_input, "stop", True))
    lock = LOCK_PATH.open("a+b")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        lock.close()
        raise RuntimeError("已有工作台遥操会话。")
    log_root = LOCK_PATH.parent / "workbench-teleop"
    log_dir = log_root / (time.strftime("%Y%m%d-%H%M%S") + "-" + os.urandom(4).hex())
    log_dir.mkdir(parents=True)
    operation = ({"operation": "stand-mode", "target": stand_target} if stand_target is not None
                 else {"operation": "xr-reset"} if reset else options)
    (log_dir / "session.json").write_text(json.dumps(operation, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    # Retain the runtime log on the robot while keeping stdout live in the App.
    logfile = (log_dir / "runtime.log").open("a", encoding="utf-8", buffering=1)
    terminal_fd = sys.stdout.fileno()
    os.set_blocking(terminal_fd, False)
    log_lock = threading.Lock()

    def write_log(message):
        line = message + "\n"
        with log_lock:
            try:
                logfile.write(line)
            except OSError:
                host_input.stop = True
            try:
                payload = line.encode("utf-8", errors="replace")
                if len(payload) > 4000:
                    payload = payload[:3996].decode("utf-8", errors="ignore").encode("utf-8") + b"...\n"
                os.write(terminal_fd, payload)
            except BlockingIOError:
                # A stalled SSH channel cannot hold up the watchdog or cleanup.
                pass
            except BrokenPipeError:
                host_input.stop = True

    global emit
    previous_emit, emit = emit, write_log
    emit(f"机载日志目录 {log_dir}")
    try:
        panel = Panel(instance)
        runtime = Runtime(host_input, options, settings)
        if stand_target is not None:
            return request_stand_mode(panel, runtime, host_input, stand_target)
        return supervise(panel, runtime, host_input, lock, log_dir,
                         reset=reset, balance=not reset and options["mode"] == "balance")
    finally:
        if stand_target is not None:
            lock.close()
        emit = previous_emit
        logfile.close()
        os.set_blocking(terminal_fd, True)


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] == "--exec-worker":
        exec_worker(int(sys.argv[2]), sys.argv[3:])
    elif len(sys.argv) == 6 and sys.argv[1] == "--controller-worker":
        try:
            run_controller(decode_options(sys.argv[2]), Path(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]))
        except KeyboardInterrupt:
            sys.exit(130)
    elif len(sys.argv) == 3 and sys.argv[1] in ("--reset", "--stand", "--prepare-stand") and re.fullmatch(r"[A-Za-z0-9._-]{1,80}", sys.argv[2]):
        try:
            stand_target = {"--prepare-stand": JOINT_STAND, "--stand": STAND}.get(sys.argv[1])
            sys.exit(main(sys.argv[2], "e30=", reset=sys.argv[1] == "--reset", stand_target=stand_target))
        except Exception as error:
            status("failed", str(error))
            sys.exit(1)
    elif len(sys.argv) >= 3 and sys.argv[1] == "--dataset":
        import fcntl

        try:
            with LOCK_PATH.open("a+b") as data_lock:
                mode = fcntl.LOCK_EX if sys.argv[2] in ("delete", "export", "batch") else fcntl.LOCK_SH
                fcntl.flock(data_lock, mode | fcntl.LOCK_NB)
                data_action(*sys.argv[2:])
        except BlockingIOError:
            sys.exit("遥操或其他采集任务正在运行，请稍后重试。")
        except (OSError, RuntimeError, ValueError) as error:
            sys.exit(str(error))
    elif len(sys.argv) in (2, 3) and re.fullmatch(r"[A-Za-z0-9._-]{1,80}", sys.argv[1]):
        try:
            sys.exit(main(sys.argv[1], sys.argv[2] if len(sys.argv) == 3 else "e30="))
        except Exception as error:
            status("failed", str(error))
            sys.exit(1)
    else:
        sys.exit("Invalid dashboard instance")
