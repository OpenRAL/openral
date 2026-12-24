"""An interrupted ``openral jog start`` leaves no jog session open that nobody holds.

From its request on the kernel may have opened a session whose id the operator never saw, so the
command stops the robot again before it ends. Signals come in pairs in practice: the terminal and
a wrapper both pass Ctrl+C on, or SIGTERM follows SIGINT. The real command in its own process,
over the real topics, once against the real C++ kernel.
"""

from __future__ import annotations

import os
import shutil
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest

from tests.integration._ros_pkg import ros_pkg_available

pytestmark = pytest.mark.skipif(
    not os.getenv("OPENRAL_TEST_ROS_LIVE"),
    reason="live rclpy graph — set OPENRAL_TEST_ROS_LIVE=1 and source install/setup.bash first.",
)

#: A per-PID test domain (50–99 is reserved for tests, `RESERVED_DOMAINS`).
_DOMAIN = 50 + os.getpid() % 50
_SIGNALS = (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)


class _Graph:
    """What the test hears and offers, on a ROS context of its own."""

    def __init__(self) -> None:
        import rclpy
        from openral_msgs.msg import OperatorAction, SafetyStatus
        from rclpy.executors import MultiThreadedExecutor
        from rclpy.qos import DurabilityPolicy, QoSProfile
        from std_msgs.msg import Empty

        self.stops: list[float] = []
        self.statuses: list[tuple[bool, int]] = []
        self.announced = threading.Event()
        self.asked = threading.Event()
        self.over = threading.Event()
        self.on_stop: Callable[[], None] = lambda: None
        self.on_announced: Callable[[], None] = lambda: None
        self.context = rclpy.Context()
        self.context.init(domain_id=_DOMAIN)
        self.node: Any = rclpy.create_node("jog_interrupt_test", context=self.context)
        self.kernel_name: Any = None
        durable = QoSProfile(depth=10, durability=DurabilityPolicy.TRANSIENT_LOCAL)

        def stopped(_msg: Empty) -> None:
            self.stops.append(time.monotonic())
            self.on_stop()

        def announced(_msg: OperatorAction) -> None:
            self.on_announced()
            self.announced.set()

        self.node.create_subscription(Empty, "/openral/estop", stopped, 100)
        self.node.create_subscription(OperatorAction, "/openral/operator_action", announced, 10)
        self.node.create_subscription(
            SafetyStatus,
            "/openral/safety_status",
            lambda m: self.statuses.append((m.latched, m.stop_epoch)),
            durable,
        )
        self.executor = MultiThreadedExecutor(num_threads=4, context=self.context)
        self.executor.add_node(self.node)
        threading.Thread(target=self.executor.spin, daemon=True).start()

    def stand_in_for_a_kernel_that_never_answers_the_start(self, *, confirms: bool) -> None:
        """It has the request, says nothing to it, and reports a stop only if it ``confirms``."""
        import rclpy
        from openral_msgs.msg import SafetyStatus
        from openral_msgs.srv import JogSession
        from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
        from rclpy.qos import DurabilityPolicy, QoSProfile

        self.kernel_name = rclpy.create_node("openral_safety_kernel", context=self.context)
        status = self.kernel_name.create_publisher(
            SafetyStatus,
            "/openral/safety_status",
            QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL),
        )

        def report() -> None:
            status.publish(SafetyStatus(latched=bool(self.stops), stop_epoch=100 + len(self.stops)))

        def never(_request: object, response: object) -> object:
            self.asked.set()
            self.over.wait(60)
            return response

        self.kernel_name.create_service(
            JogSession, "/openral/jog_start", never, callback_group=MutuallyExclusiveCallbackGroup()
        )
        report()
        if confirms:
            self.on_stop = report
        self.executor.add_node(self.kernel_name)

    def call(self, service_type: Any, name: str, request: Any) -> Any:
        client = self.node.create_client(service_type, name)
        assert client.wait_for_service(20.0), name
        future = client.call_async(request)
        assert _until(future.done, 10.0), name
        return future.result()

    def close(self) -> None:
        self.over.set()
        self.executor.shutdown()
        self.node.destroy_node()
        if self.kernel_name is not None:
            self.kernel_name.destroy_node()
        self.context.try_shutdown()


@pytest.fixture
def graph() -> Iterator[_Graph]:
    pytest.importorskip("rclpy")
    pytest.importorskip("openral_msgs.msg")
    made = _Graph()
    yield made
    made.close()


def _until(ready: Callable[[], object], seconds: float) -> bool:
    end = time.monotonic() + seconds
    while not ready() and time.monotonic() < end:
        time.sleep(0.01)
    return bool(ready())


def _env() -> dict[str, str]:
    return {**os.environ, "ROS_DOMAIN_ID": str(_DOMAIN)}


def _jog_start(wait_s: float) -> subprocess.Popen[str]:
    return subprocess.Popen(
        [
            sys.executable, "-c", "from openral_cli.main import app; app()",
            "jog", "start", "--wait-s", str(wait_s),
        ],
        env=_env(), stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True,
    )  # fmt: skip


def _end(process: subprocess.Popen[Any]) -> None:
    process.kill()  # SIGKILL also ends a process that is stopped
    process.wait()


@pytest.mark.parametrize("second", _SIGNALS, ids=lambda s: s.name)
@pytest.mark.parametrize("first", _SIGNALS, ids=lambda s: s.name)
def test_two_signals_a_millisecond_apart_do_not_lose_the_stop(
    graph: _Graph, first: signal.Signals, second: signal.Signals
) -> None:
    """The second one came while the command was on its way to the stop: 6 of 11 runs lost it."""
    graph.stand_in_for_a_kernel_that_never_answers_the_start(confirms=True)
    lost = []
    for gap_s in (0.0003, 0.0007, 0.001, 0.002):
        graph.asked.clear()
        graph.over.clear()
        graph.stops.clear()
        command = _jog_start(20.0)
        try:
            assert graph.asked.wait(30), "the start reached the kernel"
            command.send_signal(first)
            time.sleep(gap_s)
            command.send_signal(second)
            _, said = command.communicate(timeout=15)
            assert command.returncode != 0
            if not graph.stops or "the robot stays stopped" not in said:
                lost.append((gap_s, len(graph.stops), command.returncode, said))
        finally:
            _end(command)
            graph.over.set()
    assert not lost


def test_a_long_wait_does_not_lengthen_the_time_without_ctrl_c(graph: _Graph) -> None:
    """``--wait-s 60`` and nobody confirms: Ctrl+C is ignored for 5 s, not for 60, and the
    command says at once why."""
    graph.stand_in_for_a_kernel_that_never_answers_the_start(confirms=False)
    command = _jog_start(60.0)
    try:
        assert graph.asked.wait(30), "the start reached the kernel"
        interrupted_at = time.monotonic()
        command.send_signal(signal.SIGINT)
        assert command.stderr is not None
        line = command.stderr.readline()
        while line and "stopping the robot again" not in line:
            line = command.stderr.readline()
        assert line, "it says at once that it is stopping the robot"
        assert time.monotonic() - interrupted_at < 2.0
        time.sleep(1.0)
        command.send_signal(signal.SIGINT)
        _, said = command.communicate(timeout=15)
        assert 4.0 < time.monotonic() - interrupted_at < 9.0
        assert "NOT confirmed, press the independent E-STOP" in said
        assert command.returncode != 0
    finally:
        _end(command)


def test_a_closed_terminal_does_not_shorten_the_stop(graph: _Graph) -> None:
    """A dropped SSH session sends SIGHUP and takes the terminal away: what the command prints
    then fails, and the stop must go on."""
    graph.stand_in_for_a_kernel_that_never_answers_the_start(confirms=False)
    command = _jog_start(3.0)
    try:
        assert graph.asked.wait(30), "the start reached the kernel"
        assert command.stderr is not None
        command.stderr.close()
        command.send_signal(signal.SIGHUP)
        command.wait(15)
        assert graph.stops[-1] - graph.stops[0] > 2.0
    finally:
        _end(command)


def test_the_real_kernel_is_latched_after_an_interrupted_start(graph: _Graph) -> None:
    """The kernel is held up while the request is on its way, and the operator gives up. It then
    gets the request and the stops: it must end latched, with no session open."""
    from lifecycle_msgs.srv import ChangeState
    from openral_msgs.srv import JogSession
    from std_msgs.msg import Empty

    kernel = subprocess.Popen(
        _kernel_command(), env=_env(), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
    )
    command = None
    try:
        for transition in (1, 3):
            request = ChangeState.Request()
            request.transition.id = transition
            answer = graph.call(ChangeState, "/openral_safety_kernel/change_state", request)
            assert answer.success
        stop = graph.node.create_publisher(Empty, "/openral/estop", 10)
        deadline = time.monotonic() + 20.0
        while not (graph.statuses and graph.statuses[-1][0]):  # as a real source: until latched
            assert time.monotonic() < deadline, "latched"
            stop.publish(Empty())
            time.sleep(0.2)
        time.sleep(1.0)  # past the reset cooldown: a start is granted now
        graph.stops.clear()

        graph.on_announced = lambda: kernel.send_signal(signal.SIGSTOP)  # just before the request
        command = _jog_start(20.0)
        assert graph.announced.wait(30)
        time.sleep(1.5)  # the request is out
        command.send_signal(signal.SIGINT)
        time.sleep(0.001)
        command.send_signal(signal.SIGTERM)
        assert _until(lambda: graph.stops, 10.0), "the stop went out"
        kernel.send_signal(signal.SIGCONT)
        _, said = command.communicate(timeout=15)
        assert "the kernel reports the stop: the robot stays stopped" in said
        assert "stopping the robot again" in said

        time.sleep(1.5)  # a further 1 Hz status, and past the cooldown
        assert graph.statuses[-1][0], "latched"
        # A session still open would refuse this one.
        mine = graph.call(JogSession, "/openral/jog_start", JogSession.Request())
        assert mine.success, mine.message
    finally:
        if command is not None:
            _end(command)
        _end(kernel)
        assert kernel.stdout is not None
        print(kernel.stdout.read())  # shows whether it took the request before a stop


def _kernel_command() -> list[str]:
    ros2 = shutil.which("ros2")
    if ros2 is None or not ros_pkg_available("openral_safety_kernel"):
        pytest.skip("needs a sourced ROS 2 with a built openral_safety_kernel")
    prefix = subprocess.run(
        [ros2, "pkg", "prefix", "openral_safety_kernel"], capture_output=True, text=True, check=True
    ).stdout.strip()
    parameters = {
        "n_dof": "1",
        "joint_position_min": "[-1.0]",
        "joint_position_max": "[1.0]",
        "joint_velocity_max": "[1.0]",
        "joint_torque_max": "[1.0]",
        "workspace_box_min_xyz": "[-1.0,-1.0,-1.0]",
        "workspace_box_max_xyz": "[1.0,1.0,1.0]",
        "collision_joint_names": "[joint_1]",
        "jog_enabled": "true",
        "jog_control_period_s": "0.02",
    }
    return [
        str(Path(prefix) / "lib/openral_safety_kernel/safety_kernel_node"),
        "--ros-args",
        *(arg for name, value in parameters.items() for arg in ("-p", f"{name}:={value}")),
    ]
