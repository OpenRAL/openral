"""The start prompt of ``openral deploy`` against every kind of start and every start order.

On a real robot no skill goal may go out without a person's fresh word. The start prompt
(``--initial-task``, a scene's ``tasks:``) counts as one only when a person typed the command
after a clean run, once, and with no stop since. In every other case the robot must ask.

Real start record (written from a real interactive shell or without a terminal), real kernel
process, real prompt router, real ``ReasonerNode``, real topics and a real ``ExecuteRskill``
action server that records goals; the LLM is the ``FakeToolUseClient`` (CLAUDE.md 1.11), and
it wants to move whenever it is shown the task. Gated like the rest of the live tier::

    source /opt/ros/jazzy/setup.bash && source install/setup.bash
    OPENRAL_TEST_ROS_LIVE=1 pytest tests/integration/test_startup_prompt_live.py
"""

from __future__ import annotations

import os
import pty
import shlex
import signal
import subprocess
import sys
import threading
import time
import uuid
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest

pytestmark = pytest.mark.skipif(
    not os.getenv("OPENRAL_TEST_ROS_LIVE"),
    reason="live rclpy nodes: set OPENRAL_TEST_ROS_LIVE=1 and source install/setup.bash",
)

_SKILL = "openral/skill-test-startup"
_TASK = "pick the cube"
_KERNEL_PARAMS: dict[str, object] = {
    "n_dof": 3,
    "joint_position_min": [-0.5, -0.5, -0.5],
    "joint_position_max": [0.5, 0.5, 0.5],
    "joint_velocity_max": [3.15, 3.15, 3.15],
    "joint_torque_max": [5.0, 5.0, 5.0],
    "max_ee_speed_m_s": 0.5,
    "max_ee_accel_m_s2": 2.0,
    "max_force_n": 10.0,
    "max_torque_nm": 3.0,
    "contact_force_threshold_n": 5.0,
    "deadman_required": False,
}


class _Graph:
    """The deploy's kernel, reasoner and prompt router, brought up in the order a test picks."""

    def __init__(self, hal_mode: str, record: Path, ladder: str, domain: int) -> None:
        import rclpy
        from openral_msgs.msg import SafetyStatus
        from rclpy.executors import SingleThreadedExecutor
        from rclpy.qos import DurabilityPolicy, QoSProfile
        from std_msgs.msg import Empty

        from tests.integration.fakes.action_servers import execute_rskill_server

        self._hal_mode = hal_mode
        self._record = record
        self._ladder = ladder
        self._domain = domain
        self._kernel: Any = None
        self._threads: list[threading.Thread] = []
        self.goals: list[Any] = []
        self.latched: bool | None = None
        self.reasoner: Any = None
        self.client: Any = None
        self.router: Any = None
        self._helper = rclpy.create_node("startup_prompt_helper")
        self._helper.create_subscription(
            SafetyStatus,
            "/openral/safety_status",
            lambda m: setattr(self, "latched", bool(m.latched)),
            QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL),
        )
        self._estop = self._helper.create_publisher(Empty, "/openral/estop", 10)
        self._server = execute_rskill_server(self._helper, self.goals)
        self._executor = SingleThreadedExecutor()
        self._executor.add_node(self._helper)

    def spin(self, seconds: float) -> None:
        self.spin_until(lambda: False, seconds, required=False)

    def spin_until(
        self, done: Callable[[], bool], timeout_s: float = 15.0, *, required: bool = True
    ) -> None:
        deadline = time.monotonic() + timeout_s
        while not done() and time.monotonic() < deadline:
            self._executor.spin_once(timeout_sec=0.05)
        assert done() or not required, "timed out"

    def start_kernel(self) -> None:
        """The safety kernel comes up, not stopped."""
        from tests.sim.safety._kernel_subprocess import activate_kernel_node, start_kernel

        name = f"safety_kernel_startup_{uuid.uuid4().hex[:8]}"
        log = self._record.with_name("kernel.log")
        # Its last run ended clean, not stopped: what a deploy's `go` needs of the kernel too.
        clear = self._record.with_name("kernel.stop")
        clear.write_text(f"{'openral-stop-record 1 clear':<63}\n")
        params = _KERNEL_PARAMS | {"stop_record_file": str(clear)}
        self._kernel = start_kernel(params, name, self._domain, log_path=log)
        self._executor.remove_node(self._helper)
        assert activate_kernel_node(
            name, self._helper, service_timeout_s=30.0, transition_timeout_s=30.0
        ), f"kernel activation failed:\n{log.read_text()[-3000:]}"
        self._executor.add_node(self._helper)
        self.spin_until(lambda: self.latched is not None)
        self._reasoner_hears_the_kernel()

    def stop(self) -> None:
        """Stop the robot, repeated until the kernel says so, as every real source does.

        Hearing the kernel's status does not mean that it hears this node: DDS finds the two
        directions separately, and a stop sent in between is lost. The last repeat has arrived
        when this returns, so it cannot undo a later reset.
        """
        from rclpy.duration import Duration
        from std_msgs.msg import Empty

        sent_at = float("-inf")

        def latched() -> bool:
            nonlocal sent_at
            if self.latched is not True and time.monotonic() - sent_at >= 0.2:
                sent_at = time.monotonic()
                self._estop.publish(Empty())
            return self.latched is True

        self.spin_until(latched)
        assert self._estop.wait_for_all_acked(Duration(seconds=10)), "a stop is still on its way"
        self._reasoner_hears_the_kernel()

    def _reasoner_hears_the_kernel(self) -> None:
        """Discovery is done well before a person can walk up and reset."""
        if self.reasoner is not None:
            seen = self.reasoner._renderer
            self.spin_until(lambda: seen.safety_latched is self.latched)

    def reset(self) -> None:
        from std_srvs.srv import Trigger

        time.sleep(0.2)  # past the cooldown
        client = self._helper.create_client(Trigger, "/openral/estop_reset")
        assert client.wait_for_service(timeout_sec=10.0)
        client.call_async(Trigger.Request())
        self.spin_until(lambda: self.latched is False)
        # The reasoner hears it on its own, and holds a prompt that comes first, as it must.
        self._reasoner_hears_the_kernel()

    def crash_reasoner(self) -> None:
        """The reasoner is gone without its clean end; every other node lives on."""
        self._executor.remove_node(self.reasoner)
        self.reasoner.destroy_node()
        self.reasoner = None

    def start_reasoner(self) -> None:
        from openral_core import ExecuteRskillTool, WaitTool
        from openral_reasoner import ToolPalette
        from openral_reasoner_ros import ReasonerNode
        from rclpy.parameter import Parameter

        from tests.integration.fakes.fake_llm import FakeToolUseClient

        def _wants_to_move(context: str, _palette: ToolPalette) -> Any:
            if _TASK in context:
                return ExecuteRskillTool(rskill_id=_SKILL, prompt=_TASK)
            return WaitTool()

        self.client = FakeToolUseClient(selector=_wants_to_move)
        self.reasoner = ReasonerNode(
            client=self.client,
            palette=ToolPalette(execute_rskill_ids=frozenset({_SKILL})),
            tick_hz=1.0,
        )
        self.reasoner.set_parameters(
            [
                Parameter("hal_mode", value=self._hal_mode),
                Parameter("start_record_file", value=str(self._record)),
                Parameter("ladder_state_path", value=self._ladder),
            ]
        )
        self.reasoner.trigger_configure()
        self.reasoner.trigger_activate()
        self._executor.add_node(self.reasoner)
        if self._kernel is not None:
            self._reasoner_hears_the_kernel()
            self.spin(0.5)

    def start_router(self) -> None:
        """Configure and activate the router; it publishes the start-up prompt on activation."""
        from openral_prompt_router.prompt_router_node import PromptRouterNode
        from rclpy.parameter import Parameter

        self.router = PromptRouterNode()
        self.router.set_parameters([Parameter("startup_prompt", value=_TASK)])
        self.router.trigger_configure()
        # Activation waits for the reasoner's subscription, so it runs beside the executor.
        thread = threading.Thread(target=self.router.trigger_activate, daemon=True)
        thread.start()
        self._threads.append(thread)
        self.spin_until(lambda: self.router.forwarded_count == 1)
        self.spin(0.5)

    def operator_says(self, text: str) -> None:
        from openral_msgs.msg import PromptStamped

        pub = self._helper.create_publisher(PromptStamped, "/openral/prompt", 10)
        self.spin_until(lambda: pub.get_subscription_count() >= 1)
        msg = PromptStamped(text=text, metadata_json='{"source": "dashboard"}')
        msg.header.frame_id = "dashboard"
        pub.publish(msg)

    def close(self) -> None:
        from tests.sim.safety._kernel_subprocess import terminate_kernel

        for thread in self._threads:
            thread.join(timeout=35.0)
        # Its waiting loop holds the nodes: without this they, and the publisher of the stop, live
        # on in the test process and its domain until Python happens to collect them.
        self._executor.shutdown()
        for node in (self.reasoner, self.router):
            if node is not None:
                node.destroy_node()
        self._server.destroy()
        self._helper.destroy_node()
        if self._kernel is not None:
            terminate_kernel(self._kernel)


# ── How the run was started ─────────────────────────────────────────────────


def _begin(record: Path, *, typed: bool) -> None:
    """``openral deploy run`` begins the start record, typed at a shell or supervised."""
    script = record.with_name("begin.py")
    script.write_text(
        "from openral_core.start_record import StartRecord, started_by_a_person\n"
        f"StartRecord({str(record)!r}).begin(by_person=started_by_a_person())\n"
    )
    argv = [sys.executable, str(script)]
    if not typed:  # docker compose, systemd
        subprocess.run(argv, stdin=subprocess.DEVNULL, start_new_session=True, check=True)
        return
    pid, fd = pty.fork()
    if pid == 0:
        env = {**os.environ, "HOME": str(record.parent), "PS1": "ready> "}
        os.execvpe("bash", ["bash", "--norc", "-i"], env)
    # One line, once the shell asks: an "exit" typed ahead was lost once, and the test hung.
    shown = b""
    while b"ready> " not in shown:
        shown += os.read(fd, 4096)
    os.write(fd, f"{shlex.join(argv)}; exit\n".encode())
    while True:
        try:
            if not os.read(fd, 4096):
                break
        except OSError:  # the terminal closed
            break
    os.waitpid(pid, 0)


def _a_clean_run(record: Path) -> None:
    from openral_core.start_record import StartRecord

    cli = StartRecord(record)
    cli.begin(by_person=False)
    cli.stopping()
    StartRecord(record).ended()
    cli.finish()


def _typed_after_a_clean_run(record: Path) -> None:
    _a_clean_run(record)
    _begin(record, typed=True)


def _no_terminal(record: Path) -> None:
    _a_clean_run(record)
    _begin(record, typed=False)


def _typed_after_a_crash(record: Path) -> None:
    _begin(record, typed=True)  # a run that never ended
    _begin(record, typed=True)


def _go_already_used(record: Path) -> None:
    from openral_core.start_record import StartRecord

    _typed_after_a_clean_run(record)
    assert StartRecord(record).take_go()


def _first_on_this_computer(record: Path) -> None:
    _begin(record, typed=True)


_STARTS = {
    "typed-after-a-clean-run": _typed_after_a_clean_run,
    "no-terminal": _no_terminal,
    "typed-after-a-crash": _typed_after_a_crash,
    "go-already-used": _go_already_used,
    "first-on-this-computer": _first_on_this_computer,
}
_ORDERS = {
    "no-stop": "kernel reasoner router",
    "prompt-before-the-kernel": "reasoner router kernel",
    "stop-prompt-reset": "kernel reasoner stop router reset",
    "prompt-then-stop-reset": "reasoner router kernel stop reset",
    "prompt-after-the-reset": "kernel reasoner stop reset router",
    "reasoner-after-the-reset": "kernel stop reset reasoner router",
}


@pytest.fixture
def start(tmp_path: Path, ros_domain: int) -> Iterator[Callable[..., _Graph]]:
    """Begin a run of one kind and bring the graph up in the given order."""
    rclpy = pytest.importorskip("rclpy")
    pytest.importorskip("openral_msgs.msg")
    graphs: list[_Graph] = []

    def _run(
        kind: str, order: str, *, hal_mode: str = "real", saved_mission: bool = True
    ) -> _Graph:
        record = tmp_path / "robot.start"
        if hal_mode == "real":
            _STARTS[kind](record)
        ladder = str(tmp_path / "ladder.json") if saved_mission else ""
        graph = _Graph(hal_mode, record, ladder, ros_domain)
        graphs.append(graph)
        steps = {
            "kernel": graph.start_kernel,
            "reasoner": graph.start_reasoner,
            "router": graph.start_router,
            "stop": graph.stop,
            "reset": graph.reset,
            "crash": graph.crash_reasoner,
        }
        for step in order.split():
            if step in ("reset", "crash"):
                graph.goals.clear()  # only what goes out from here on counts
            steps[step]()
        return graph

    rclpy.init()
    try:
        yield _run
    finally:
        for graph in graphs:
            graph.close()
        rclpy.shutdown()


def _asked(graph: _Graph) -> bool:
    waiting = graph.reasoner._renderer.awaiting_operator or ""
    return "I will not move until you tell me to" in waiting


def _assert_the_robot_waits_for_a_person(graph: _Graph) -> None:
    graph.spin(2.5)
    graph.spin_until(lambda: _asked(graph), required=False)
    assert not graph.goals, "the robot was moved without a person's fresh word"
    assert _asked(graph), "nobody was asked"
    graph.operator_says("continue")
    graph.spin_until(lambda: bool(graph.goals))


# The orders in which nothing was stopped.
_NO_STOP = ("no-stop", "prompt-before-the-kernel")


@pytest.mark.parametrize("order", _ORDERS)
@pytest.mark.parametrize("kind", [k for k in _STARTS if k != "typed-after-a-clean-run"])
def test_a_start_nobody_vouches_for_waits_for_a_person(start: Any, kind: str, order: str) -> None:
    _assert_the_robot_waits_for_a_person(start(kind, _ORDERS[order]))


@pytest.mark.parametrize("order", _NO_STOP)
def test_a_task_a_person_typed_starts_by_itself(start: Any, order: str) -> None:
    graph = start("typed-after-a-clean-run", _ORDERS[order])
    graph.spin_until(lambda: bool(graph.goals))
    assert not _asked(graph)


def test_continue_does_not_lose_a_typed_task_that_waits_for_the_kernel(start: Any) -> None:
    graph = start("typed-after-a-clean-run", "reasoner router")
    graph.operator_says("continue")
    graph.spin(1.0)
    assert not graph.goals, "a task went out before the kernel was heard"
    graph.start_kernel()
    graph.spin_until(lambda: bool(graph.goals))


@pytest.mark.parametrize(
    "order",
    [
        "stop-prompt-reset",
        "prompt-then-stop-reset",
        "prompt-after-the-reset",
        "reasoner-after-the-reset",
    ],
)
def test_a_typed_task_does_not_outlive_a_stop(start: Any, order: str) -> None:
    """The person's word was given before the stop: the reset alone moves nothing."""
    _assert_the_robot_waits_for_a_person(start("typed-after-a-clean-run", _ORDERS[order]))


@pytest.mark.parametrize("order", ["no-stop", "prompt-after-the-reset"])
def test_a_simulated_robot_starts_by_itself(start: Any, order: str) -> None:
    graph = start("", _ORDERS[order], hal_mode="sim")
    graph.spin_until(lambda: bool(graph.goals))


@pytest.mark.parametrize("order", ["stop-prompt-reset", "prompt-then-stop-reset"])
def test_a_simulated_robot_also_waits_after_a_stop_of_its_task(start: Any, order: str) -> None:
    _assert_the_robot_waits_for_a_person(start("", _ORDERS[order], hal_mode="sim"))


@pytest.mark.parametrize("stopped", ["stop reset ", ""], ids=["after-a-reset", "no-stop"])
def test_a_reasoner_that_restarts_alone_asks_before_its_saved_mission(
    start: Any, stopped: str
) -> None:
    order = f"kernel reasoner router {stopped}crash reasoner"
    _assert_the_robot_waits_for_a_person(start("typed-after-a-clean-run", order))


@pytest.mark.parametrize("stopped", ["stop reset ", ""], ids=["after-a-reset", "no-stop"])
def test_a_reasoner_that_restarts_alone_without_a_saved_mission_stays_idle(
    start: Any, stopped: str
) -> None:
    """As ``openral deploy`` runs it today: the task is gone, and the router sends it once."""
    order = f"kernel reasoner router {stopped}crash reasoner"
    graph = start("typed-after-a-clean-run", order, saved_mission=False)
    graph.spin(2.5)
    assert not graph.goals
    assert graph.reasoner._renderer.mission is None


@pytest.mark.parametrize(
    ("order", "how", "word"),
    [
        ("kernel reasoner", signal.SIGINT, "ended"),  # Ctrl-C reaches both at once
        ("kernel reasoner", signal.SIGKILL, "wait"),
        ("kernel reasoner stop", signal.SIGINT, "wait"),
    ],
    ids=["free", "killed", "stopped"],
)
def test_the_end_is_clean_only_when_the_kernel_ended_free_and_in_good_order(
    start: Any, order: str, how: signal.Signals, word: str
) -> None:
    """The real kernel says nothing new when it ends: its orderly exit is the proof."""
    graph = start("no-terminal", order)
    os.killpg(graph._kernel.pid, how)
    graph.reasoner.note_clean_end()
    assert graph._record.read_text().strip() == word
