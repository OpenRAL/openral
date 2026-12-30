"""An interrupted ``openral jog start`` leaves no jog session open that nobody holds.

From its request on the kernel may have opened a session whose id the operator never saw, so the
command stops the robot again before it ends. Signals come in pairs in practice: the terminal and
a wrapper both pass Ctrl+C on, or SIGTERM follows SIGINT. The real command in its own process,
over the real topics, against the real C++ kernel. That kernel is held up (SIGSTOP) while the
request is on its way: it answers late, or not at all.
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
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pytest

from tests.integration._ros_pkg import ros_pkg_available
from tests.sim.safety._kernel_subprocess import isolated_domain_id

pytestmark = pytest.mark.skipif(
    not os.getenv("OPENRAL_TEST_ROS_LIVE"),
    reason="live rclpy graph — set OPENRAL_TEST_ROS_LIVE=1 and source install/setup.bash first.",
)

#: A per-PID test domain (50–99 is reserved for tests, `RESERVED_DOMAINS`).
_DOMAIN = isolated_domain_id()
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

    def _hold_start_requests(self, node: Any) -> None:
        """``node`` offers the start's service: ``asked`` is set when it has a request, and the
        answer waits until the test is ``over``."""
        from openral_msgs.srv import JogSession
        from rclpy.callback_groups import MutuallyExclusiveCallbackGroup

        def never(_request: object, response: object) -> object:
            self.asked.set()
            self.over.wait(60)
            return response

        node.create_service(
            JogSession, "/openral/jog_start", never, callback_group=MutuallyExclusiveCallbackGroup()
        )

    @contextmanager
    def seeing_start_requests(self) -> Iterator[None]:
        """Next to the real kernel: a request goes to every node that offers the service, so
        ``asked`` tells that it is out, whether the kernel is held up or not."""
        import rclpy
        from rclpy.executors import SingleThreadedExecutor

        node = rclpy.create_node("jog_start_witness", context=self.context)
        self.asked.clear()
        self.over.clear()
        self._hold_start_requests(node)
        executor = SingleThreadedExecutor(context=self.context)
        executor.add_node(node)
        spinning = threading.Thread(target=executor.spin, daemon=True)
        spinning.start()
        try:
            yield
        finally:
            self.over.set()
            executor.shutdown()
            spinning.join()
            node.destroy_node()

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
        env=_env(), stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    )  # fmt: skip


#: For a command that hangs. How long it may take is asserted where a test is about that.
_ENDS_S = 60.0
#: The witness of a request may miss it. Fast DDS drops a peer that is silent for 20 s and may not
#: find it again, so the kernel is not held until the command gives up.
_HELD_UNASKED_S = 5.0


def _end(process: subprocess.Popen[Any]) -> None:
    process.kill()  # SIGKILL also ends a process that is stopped
    process.wait()


class _Kernel:
    """The real kernel, configured and active."""

    def __init__(self, graph: _Graph, log: Path) -> None:
        self._graph = graph
        self._log = log
        self._asked = False
        with log.open("w") as out:
            self.process = subprocess.Popen(
                _kernel_command(), env=_env(), stdout=out, stderr=subprocess.STDOUT
            )

    def activate(self) -> None:
        from lifecycle_msgs.srv import ChangeState

        for transition in (1, 3):
            request = ChangeState.Request()
            request.transition.id = transition
            change = self._graph.call(ChangeState, "/openral_safety_kernel/change_state", request)
            assert change.success

    def end(self) -> None:
        """It says goodbye. After SIGKILL, Cyclone lists it for 10 s more for every context of this
        process, and the next test would ask the dead kernel to configure."""
        self.goes_on()
        self.process.send_signal(signal.SIGINT)
        try:
            self.process.wait(10.0)
        except subprocess.TimeoutExpired:
            _end(self.process)
            raise

    def sessions_opened(self) -> int:
        return self._log.read_text().count("safety.jog_started")

    def goes_on(self) -> None:
        self.process.send_signal(signal.SIGCONT)

    def latch(self) -> None:
        """As a real source does: until the kernel reports it. The last repeat has arrived."""
        from rclpy.duration import Duration
        from std_msgs.msg import Empty

        graph = self._graph
        stop = graph.node.create_publisher(Empty, "/openral/estop", 10)
        heard = len(graph.statuses)

        def latched() -> bool:
            stop.publish(Empty())
            time.sleep(0.2)
            return any(status[0] for status in graph.statuses[heard:])

        assert _until(latched, 20.0), "latched"
        assert stop.wait_for_all_acked(Duration(seconds=10))
        graph.node.destroy_publisher(stop)

    @contextmanager
    def held_up_by_a_start(self, wait_s: float) -> Iterator[subprocess.Popen[str]]:
        """A ``jog start`` whose request is out while the kernel is stopped, until it ``goes_on``.

        See ``no_round`` for when that did not come about.
        """
        graph = self._graph
        self.latch()
        time.sleep(1.0)  # the reset cooldown (0.5 s): a start is granted now
        graph.stops.clear()
        with graph.seeing_start_requests():
            held = threading.Event()

            def hold() -> None:  # just before the request
                self.process.send_signal(signal.SIGSTOP)
                held.set()

            graph.on_announced = hold
            command = _jog_start(wait_s)
            guard = threading.Timer(_ENDS_S + wait_s, command.kill)
            guard.start()
            try:
                while not held.is_set() and command.poll() is None:
                    time.sleep(0.01)
                self._asked = graph.asked.wait(_HELD_UNASKED_S)
                yield command
            finally:
                guard.cancel()
                graph.on_announced = lambda: None
                self.goes_on()
                _end(command)

    def no_round(self, printed: str) -> bool:
        """The kernel answered before it was held, so the operator has the session and no stop is
        due (the next round's ends it); or nobody saw the request."""
        return "OPENRAL_JOG_SESSION=" in printed or not self._asked


@pytest.fixture
def kernel(graph: _Graph, tmp_path: Path) -> Iterator[_Kernel]:
    log = tmp_path / "kernel.log"
    made = _Kernel(graph, log)
    try:
        made.activate()
        yield made
    finally:
        made.end()
        print(log.read_text())


#: More than enough: in nearly every round the kernel is held before it can answer.
_ROUNDS = 10


@pytest.mark.parametrize("second", _SIGNALS, ids=lambda s: s.name)
@pytest.mark.parametrize("first", _SIGNALS, ids=lambda s: s.name)
def test_two_signals_a_millisecond_apart_do_not_lose_the_stop(
    graph: _Graph, kernel: _Kernel, first: signal.Signals, second: signal.Signals
) -> None:
    """The second one came while the command was on its way to the stop: 6 of 11 runs lost it."""

    def interrupted(gap_s: float) -> tuple[int, bool, str]:
        for _ in range(_ROUNDS):
            with kernel.held_up_by_a_start(20.0) as command:
                command.send_signal(first)
                time.sleep(gap_s)
                command.send_signal(second)
                _until(lambda: graph.stops or command.poll() is not None, _ENDS_S)
                stopped = bool(graph.stops)  # before the kernel goes on
                kernel.goes_on()
                printed, said = command.communicate(timeout=_ENDS_S)
            if not kernel.no_round(printed):
                return command.returncode, stopped, said
        raise AssertionError(f"no start in {_ROUNDS} reached the kernel while it was held")

    lost = []
    for gap_s in (0.0003, 0.0007, 0.001, 0.002):
        code, stopped, said = interrupted(gap_s)
        assert code != 0
        if not stopped or "the robot stays stopped" not in said:
            lost.append((gap_s, stopped, code, said))
    assert not lost


@pytest.mark.wall_clock  # how soon it speaks and ends: the quiet lane, after the shards
def test_a_long_wait_does_not_lengthen_the_time_without_ctrl_c(kernel: _Kernel) -> None:
    """``--wait-s 60`` and nobody confirms: Ctrl+C is ignored for 5 s, not for 60, and the
    command says at once why. After that it ends the command at once, although Cyclone waits 5 s
    more for a kernel that hangs."""
    for _ in range(_ROUNDS):
        with kernel.held_up_by_a_start(60.0) as command:
            interrupted_at = time.monotonic()
            command.send_signal(signal.SIGINT)
            assert command.stderr is not None
            line = command.stderr.readline()
            while line and "stopping the robot again" not in line:
                line = command.stderr.readline()
            spoke_after = time.monotonic() - interrupted_at
            time.sleep(1.0)
            command.send_signal(signal.SIGINT)
            said = command.stderr.readline()
            told_after = time.monotonic() - interrupted_at
            time.sleep(0.5)
            command.send_signal(signal.SIGINT)
            printed, _ = command.communicate(timeout=_ENDS_S)
            ended_after = time.monotonic() - interrupted_at
        if kernel.no_round(printed):
            continue
        assert line, "it says at once that it is stopping the robot"
        assert spoke_after < 2.0
        assert 4.0 < told_after < 7.0
        assert ended_after - told_after < 2.0
        assert "NOT confirmed, press the independent E-STOP" in said
        assert command.returncode != 0
        return
    raise AssertionError(f"no start in {_ROUNDS} reached the kernel while it was held")


def test_a_closed_terminal_does_not_shorten_the_stop(graph: _Graph, kernel: _Kernel) -> None:
    """A dropped SSH session sends SIGHUP and takes the terminal away: what the command prints
    then fails, and the stop must go on."""
    for _ in range(_ROUNDS):
        with kernel.held_up_by_a_start(3.0) as command:
            assert command.stderr is not None and command.stdout is not None
            command.stderr.close()
            command.send_signal(signal.SIGHUP)
            command.wait(_ENDS_S)
            if kernel.no_round(command.stdout.read()):
                continue
            assert graph.stops[-1] - graph.stops[0] > 2.0
            return
    raise AssertionError(f"no start in {_ROUNDS} reached the kernel while it was held")


def test_the_real_kernel_is_latched_after_an_interrupted_start(
    graph: _Graph, kernel: _Kernel
) -> None:
    """The kernel is held up while the request is on its way, and the operator gives up. It then
    gets the request and the stops: it must end latched, with no session open.

    Who comes first is not in the test's hands: the kernel may answer before it is held, and then
    the operator has the session and no stop is due; or it takes the stop before the request, and
    opens nothing. Every round must end stopped, and the test goes on until one was the round it
    is about: a session that the kernel opened and the operator never saw.
    """
    assert any(_interrupted_start_opened_a_session(graph, kernel) for _ in range(_ROUNDS)), (
        "the kernel never opened a session for an interrupted start"
    )


def _interrupted_start_opened_a_session(graph: _Graph, kernel: _Kernel) -> bool:
    """One interrupted start against the real kernel, which must end latched.

    Returns:
        Whether the kernel had opened a session for it.
    """
    from openral_msgs.srv import JogSession

    opened_before = kernel.sessions_opened()
    with kernel.held_up_by_a_start(20.0) as command:
        command.send_signal(signal.SIGINT)
        time.sleep(0.001)
        command.send_signal(signal.SIGTERM)
        _until(lambda: graph.stops or command.poll() is not None, _ENDS_S)
        stopped = bool(graph.stops)  # before the kernel goes on
        kernel.goes_on()
        printed, said = command.communicate(timeout=_ENDS_S)
    if kernel.no_round(printed):
        print("not the round this is about:", printed, said)
        return False  # the next round's stop ends that session
    assert stopped, "the stop went out"
    assert "the kernel reports the stop: the robot stays stopped" in said
    assert "stopping the robot again" in said

    heard = len(graph.statuses)
    assert _until(lambda: len(graph.statuses) >= heard + 2, 10.0)  # its 1 Hz status
    assert graph.statuses[-1][0], "latched"
    opened = kernel.sessions_opened() > opened_before
    # A session still open would refuse this for a minute. The cooldown refuses it for 0.5 s.
    until = time.monotonic() + 15.0
    while not (mine := graph.call(JogSession, "/openral/jog_start", JogSession.Request())).success:
        assert time.monotonic() < until, mine.message
        time.sleep(0.2)
    return opened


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
