"""Live ROS coverage for ``openral estop reset`` and the runner's latched-goal warning.

The 2026-10-04 twin pass reset an e-stop with ``ros2 service call /openral/estop_reset``:
the kernel cleared, the rSkill runner stayed latched (only ``/openral/estop_cleared``
clears it), and every later goal was rejected with nothing in the log. This proves, on a
real DDS graph with the real ``SafetyPassthroughNode`` (which serves the same
``/openral/estop_reset`` contract as the C++ kernel) and the real ``RskillRunnerNode``:

1. ``openral estop reset`` run as a real subprocess, inside the kernel's cooldown, is
   refused (exit 1) and broadcasts nothing — the runner stays latched;
2. a latched runner rejects a goal sent through a real action client AND says why at
   WARNING, naming the recovery command;
3. after the cooldown the same command clears the kernel AND the runner;
4. when the answer never comes, it goes by the kernel's next statuses and never claims more,
   also with the real kernel held up, or killed and started again, before it saw the reset.

Gated on ``OPENRAL_TEST_ROS_LIVE=1``, listed in ``scripts/ros_live_tests.sh``.
"""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

import pytest

_LIVE_ROS = bool(os.getenv("OPENRAL_TEST_ROS_LIVE"))
pytestmark = pytest.mark.skipif(
    not _LIVE_ROS,
    reason="live rclpy graph — set OPENRAL_TEST_ROS_LIVE=1 and source install/setup.bash first.",
)

# Long enough that the first CLI call lands inside it, short enough to wait out. The CLI
# spends ~1 s starting and up to 2 s announcing the reset on /openral/operator_action (#478)
# before it calls the service, so 3 s let the "refused" call land after the cooldown on CI.
_COOLDOWN_S = 10.0


def _wait_until(predicate: Any, *, timeout_s: float = 10.0) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.02)
    return bool(predicate())


#: ``openral estop reset`` that holds the kernel (process group ``{pid}``) just before it sends the
#: reset: right after it has said why the kernel is stopped.
_HOLDS_THE_KERNEL = """
import os, signal, typer
echo = typer.echo
def hold(message=None, *args, **kwargs):
    if "the kernel was stopped by" in str(message) and not kwargs.get("err"):
        os.killpg({pid}, signal.SIGSTOP)  # first: the test may kill the kernel at this message
    echo(message, *args, **kwargs)
typer.echo = hold
from openral_cli.main import app
app()
"""


def _openral_estop_reset(
    *, service_timeout_s: float = 15.0, discovery_wait_s: float = 10.0
) -> subprocess.CompletedProcess[str]:
    """Run the real CLI in its own process (its own rclpy context and DDS participant)."""
    return subprocess.run(
        [
            sys.executable,
            "-c",
            "from openral_cli.main import app; app()",
            "estop",
            "reset",
            "--service-timeout-s",
            str(service_timeout_s),
            "--discovery-wait-s",
            str(discovery_wait_s),
        ],
        capture_output=True,
        text=True,
        timeout=90,
        env=os.environ.copy(),
        check=False,
    )


def test_estop_reset_cli_clears_kernel_then_runner_and_rejection_is_loud(
    capfd: pytest.CaptureFixture[str],
) -> None:
    rclpy = pytest.importorskip("rclpy")
    pytest.importorskip("std_srvs.srv")
    pytest.importorskip("openral_msgs.action")
    from openral_msgs.action import ExecuteRskill
    from openral_rskill_ros.compose import compose_so100_runtime
    from openral_safety.supervisor_node import SafetyPassthroughNode
    from rclpy.action import ActionClient
    from rclpy.action.server import GoalResponse
    from rclpy.executors import MultiThreadedExecutor
    from rclpy.lifecycle import TransitionCallbackReturn
    from std_msgs.msg import Empty

    rclpy.init()
    runtime = compose_so100_runtime()
    runner = runtime.skill_runner_node
    runner.set_parameters([rclpy.parameter.Parameter("joint_state_staleness_limit_s", value=0.5)])
    safety = SafetyPassthroughNode(node_name="openral_estop_reset_cli_kernel")
    safety.set_parameters(
        [
            rclpy.parameter.Parameter("n_dof", value=6),
            rclpy.parameter.Parameter("estop_reset_cooldown_s", value=_COOLDOWN_S),
        ]
    )
    helper = rclpy.create_node("openral_estop_reset_cli_helper")
    estop_pub = helper.create_publisher(Empty, "/openral/estop", 10)
    action_client = ActionClient(helper, ExecuteRskill, "/openral/execute_rskill")
    executor = MultiThreadedExecutor(num_threads=4)
    for node in (safety, runner, helper):
        executor.add_node(node)
    stop = threading.Event()

    def _spin() -> None:
        while not stop.is_set():
            executor.spin_once(timeout_sec=0.05)

    spinner = threading.Thread(target=_spin, daemon=True)
    spinner.start()
    try:
        for node in (safety, runner):
            assert node.trigger_configure() == TransitionCallbackReturn.SUCCESS
            assert node.trigger_activate() == TransitionCallbackReturn.SUCCESS

        assert _wait_until(
            lambda: (
                (estop_pub.publish(Empty()) or True)
                and safety._estopped is True
                and runner._estop_latched is True
            )
        ), "the e-stop never latched both the kernel and the runner"
        latched_at = time.monotonic()

        # 1. Inside the cooldown the kernel refuses; nothing is broadcast. First, and with
        # the CLI's waits bounded (~1 s start + 2 s announce + 2 s service wait + 2 s call),
        # so the call cannot drift past the cooldown.
        refused = _openral_estop_reset(service_timeout_s=2.0, discovery_wait_s=2.0)
        assert refused.returncode == 1, (
            f"{refused.stdout}{refused.stderr}(answered "
            f"{time.monotonic() - latched_at:.2f} s after the latch; cooldown {_COOLDOWN_S} s)"
        )
        # The kernel's reason, not the subprocess's exit time: the CLI may finish shutting
        # down after the cooldown although the kernel refused inside it.
        assert "REFUSED" in refused.stderr and "cooldown not elapsed" in refused.stderr, (
            refused.stderr
        )
        # Why it is stopped comes before the reset, and again with the answer.
        why = "the kernel was stopped by drop_external_estop: "
        assert why in refused.stdout and why in refused.stderr, refused.stdout + refused.stderr
        assert safety._estopped is True
        time.sleep(0.5)  # anything the CLI might have broadcast would have landed by now
        assert runner._estop_latched is True, "a refused kernel reset must not clear the runner"

        # 2. A real goal is rejected, and the reason reaches the log at WARNING.
        assert action_client.wait_for_server(timeout_sec=10.0)
        future = action_client.send_goal_async(ExecuteRskill.Goal())
        assert _wait_until(future.done), "the runner never answered the goal"
        assert future.result().accepted is False
        logged: list[str] = []

        def rejection_logged() -> bool:
            logged.append(capfd.readouterr().err)
            return "rskill_runner.goal_rejected: e-stop latched" in "".join(logged)

        assert _wait_until(rejection_logged, timeout_s=5.0), (
            "a latched rejection must log a WARNING naming the latch"
        )
        line = next(ln for ln in "".join(logged).splitlines() if "e-stop latched" in ln)
        assert "WARN" in line and "openral estop reset" in line, line

        # 3. After the cooldown: kernel first, then the runner via /openral/estop_cleared.
        time.sleep(max(0.0, _COOLDOWN_S - (time.monotonic() - latched_at)) + 0.2)
        cleared = _openral_estop_reset()
        assert cleared.returncode == 0, cleared.stdout + cleared.stderr
        assert cleared.stdout.count(why) == 2, cleared.stdout
        assert safety._estopped is False
        assert _wait_until(lambda: runner._estop_latched is False), (
            "openral estop reset must un-latch the runner, not only the kernel"
        )
        assert runner._goal_cb(None) == GoalResponse.ACCEPT
    finally:
        stop.set()
        spinner.join(timeout=5.0)
        with __import__("contextlib").suppress(Exception):
            for node in (runner, safety):
                node.trigger_deactivate()
                node.trigger_cleanup()
        executor.shutdown()
        action_client.destroy()
        helper.destroy_node()
        runner.destroy_node()
        runtime.world_state_node.destroy_node()
        safety.destroy_node()
        rclpy.try_shutdown()


@pytest.mark.parametrize(
    ("grants", "answers_after_s", "code", "says"),
    [
        ("at-once", 3.5, 0, "the reset took effect, the robot can move"),
        ("after-a-status", 3.5, 0, "the reset took effect, the robot can move"),
        ("never", 3.5, 3, "it is still stopped"),
        ("at-once", 9.0, 3, "Treat the robot as released and free to move"),
        ("jogged", 3.5, 3, "Treat the robot as released and free to move"),
    ],
    ids=["released", "held-up", "still-stopped", "unknown", "somebody-else-jogs"],
)
def test_a_reset_without_an_answer_goes_by_the_kernels_next_statuses(
    grants: str, answers_after_s: float, code: int, says: str
) -> None:
    """The command waits 2 s here. A granted reset whose answer is lost has released the robot."""
    rclpy = pytest.importorskip("rclpy")
    from openral_safety.supervisor_node import SafetyPassthroughNode
    from rclpy.executors import SingleThreadedExecutor
    from std_msgs.msg import Empty

    class _AnswersLate(SafetyPassthroughNode):  # type: ignore[misc]  # reason: rclpy base is Any
        """The real node, held up between its decision and its answer."""

        def _on_estop_reset(self, request: object, response: Any) -> Any:
            if grants == "at-once":
                super()._on_estop_reset(request, response)
            time.sleep(answers_after_s)
            if grants == "after-a-status":
                self._publish_safety_status_now()  # the one that was due, before the reset
                time.sleep(0.2)
                super()._on_estop_reset(request, response)
            if grants == "jogged":  # what the kernel says while a jog session is open
                self._set_safety_status(
                    latched=False,
                    drop_reason=self._status_msg_cls.DROP_JOG_ACTIVE,
                    detail="operator jog active: only /openral/jog_step moves the robot",
                    rskill_id="",
                    trace_id="",
                )
            return response

    rclpy.init()
    safety = _AnswersLate(node_name="openral_estop_reset_late_kernel")
    safety.set_parameters([rclpy.parameter.Parameter("estop_reset_cooldown_s", value=0.2)])
    helper = rclpy.create_node("openral_estop_reset_late_helper")
    press = helper.create_publisher(Empty, "/openral/estop", 10)
    executor = SingleThreadedExecutor()
    for node in (safety, helper):
        executor.add_node(node)
    stop = threading.Event()

    def _spin() -> None:
        while not stop.is_set():
            executor.spin_once(timeout_sec=0.05)

    spinner = threading.Thread(target=_spin, daemon=True)
    try:
        assert safety.trigger_configure() and safety.trigger_activate()
        spinner.start()
        assert _wait_until(lambda: press.publish(Empty()) or safety._estopped)
        time.sleep(0.5)
        done = _openral_estop_reset(service_timeout_s=2.0, discovery_wait_s=2.0)
        assert done.returncode == code, done.stdout + done.stderr
        assert says in done.stdout + done.stderr
        assert "Nothing cleared" not in done.stderr
        assert safety._estopped is (grants in ("never", "jogged"))
    finally:
        stop.set()
        spinner.join(timeout=12.0)
        executor.shutdown()
        safety.trigger_deactivate()
        safety.trigger_cleanup()
        for node in (safety, helper):
            node.destroy_node()
        rclpy.try_shutdown()


def test_the_operator_is_announced_right_before_the_reset() -> None:
    """The recorder names an operator for 2 s only; asking why the robot stopped took them all.

    Here no kernel says why, the slowest case.
    """
    rclpy = pytest.importorskip("rclpy")
    from openral_msgs.msg import OperatorAction
    from rclpy.executors import SingleThreadedExecutor
    from std_srvs.srv import Trigger

    announced: list[float] = []
    asked: list[float] = []

    def reset(_request: object, response: Any) -> Any:
        asked.append(time.monotonic())
        response.success = True
        return response

    rclpy.init()
    kernel = rclpy.create_node("openral_estop_reset_silent_kernel")
    kernel.create_subscription(
        OperatorAction,
        "/openral/operator_action",
        lambda _msg: announced.append(time.monotonic()),
        10,
    )
    kernel.create_service(Trigger, "/openral/estop_reset", reset)
    executor = SingleThreadedExecutor()
    executor.add_node(kernel)
    spinner = threading.Thread(target=executor.spin, daemon=True)
    spinner.start()
    try:
        done = _openral_estop_reset()
        assert done.returncode == 0, done.stdout + done.stderr
        assert len(announced) == len(asked) == 1
        assert abs(asked[0] - announced[0]) < 1.0  # two topics: either may arrive first
    finally:
        executor.shutdown()
        spinner.join(timeout=5.0)
        kernel.destroy_node()
        rclpy.try_shutdown()


def test_a_stop_during_the_announcement_is_the_one_the_operator_reads() -> None:
    """With no recorder there the announcement takes 2 s; the reset releases that stop as well."""
    rclpy = pytest.importorskip("rclpy")
    from openral_msgs.msg import SafetyStatus
    from rclpy.executors import SingleThreadedExecutor
    from rclpy.qos import DurabilityPolicy, QoSProfile
    from std_srvs.srv import Trigger

    def reset(_request: object, response: Any) -> Any:
        response.success = True
        return response

    rclpy.init()
    kernel = rclpy.create_node("openral_estop_reset_restopped_kernel")
    status = kernel.create_publisher(
        SafetyStatus,
        "/openral/safety_status",
        QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL),
    )

    def stopped(epoch: int, detail: str) -> None:
        status.publish(SafetyStatus(latched=True, stop_epoch=epoch, detail=detail))

    def stop_again() -> None:
        if kernel.count_publishers("/openral/operator_action"):
            stopped(2, "the newer stop")
            again.cancel()

    kernel.create_service(Trigger, "/openral/estop_reset", reset)
    stopped(1, "the older stop")
    again = kernel.create_timer(0.05, stop_again)
    executor = SingleThreadedExecutor()
    executor.add_node(kernel)
    spinner = threading.Thread(target=executor.spin, daemon=True)
    spinner.start()
    try:
        done = _openral_estop_reset()
        assert done.returncode == 0, done.stdout + done.stderr
        assert again.is_canceled()
        assert "the newer stop" in done.stdout and "the older stop" not in done.stdout, done.stdout
    finally:
        executor.shutdown()
        spinner.join(timeout=5.0)
        kernel.destroy_node()
        rclpy.try_shutdown()


def test_a_start_that_waits_is_named_although_it_is_found_after_the_kernel() -> None:
    """Discovery finds one node before another, and the node that waits can be seconds later."""
    rclpy = pytest.importorskip("rclpy")
    from openral_core.stop_epoch import START_GATE_NODE
    from openral_msgs.msg import OperatorAction, SafetyStatus
    from rclpy.executors import SingleThreadedExecutor
    from rclpy.qos import DurabilityPolicy, QoSProfile
    from std_srvs.srv import Trigger

    def reset(_request: object, response: Any) -> Any:
        response.success = True
        return response

    rclpy.init()
    kernel = rclpy.create_node("openral_estop_reset_early_kernel")
    status = kernel.create_publisher(
        SafetyStatus,
        "/openral/safety_status",
        QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL),
    )
    status.publish(SafetyStatus(latched=True, stop_epoch=1, detail="latched at start: x"))
    # A recorder, so the announcement does not wait for one.
    kernel.create_subscription(OperatorAction, "/openral/operator_action", lambda _msg: None, 10)
    kernel.create_service(Trigger, "/openral/estop_reset", reset)
    executor = SingleThreadedExecutor()
    executor.add_node(kernel)
    spinner = threading.Thread(target=executor.spin, daemon=True)
    spinner.start()
    gate: list[Any] = []
    topic = "/openral/safety_status"

    def appear() -> None:
        if _wait_until(lambda: kernel.count_subscribers(topic) > 0, timeout_s=60.0):
            time.sleep(1.5)
            gate.append(rclpy.create_node(START_GATE_NODE))

    late = threading.Thread(target=appear, daemon=True)
    late.start()
    try:
        done = _openral_estop_reset()
        assert done.returncode == 0, done.stdout + done.stderr
        assert "driver was held back for this reset: it starts now" in done.stdout, done.stdout
    finally:
        late.join(timeout=65.0)
        executor.shutdown()
        spinner.join(timeout=5.0)
        for node in (kernel, *gate):
            node.destroy_node()
        rclpy.try_shutdown()


def test_a_stop_pressed_while_it_looks_for_the_start_is_not_released() -> None:
    """The kernel counts it but keeps its old reason, so the operator could not read about it."""
    rclpy = pytest.importorskip("rclpy")
    from openral_msgs.msg import OperatorAction, SafetyStatus
    from rclpy.executors import SingleThreadedExecutor
    from rclpy.qos import DurabilityPolicy, QoSProfile
    from std_srvs.srv import Trigger

    resets: list[object] = []

    def reset(request: object, response: Any) -> Any:
        resets.append(request)
        response.success = True
        return response

    rclpy.init()
    kernel = rclpy.create_node("openral_estop_reset_pressed_kernel")
    status = kernel.create_publisher(
        SafetyStatus,
        "/openral/safety_status",
        QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL),
    )

    def stopped(epoch: int) -> None:
        status.publish(SafetyStatus(latched=True, stop_epoch=epoch, detail="latched at start: x"))

    since: list[float] = []

    def press() -> None:
        if status.get_subscription_count():
            since.append(time.monotonic())
            if since[-1] - since[0] > 1.5:
                stopped(2)
                pressed.cancel()

    kernel.create_subscription(OperatorAction, "/openral/operator_action", lambda _msg: None, 10)
    kernel.create_service(Trigger, "/openral/estop_reset", reset)
    stopped(1)
    pressed = kernel.create_timer(0.05, press)
    executor = SingleThreadedExecutor()
    executor.add_node(kernel)
    spinner = threading.Thread(target=executor.spin, daemon=True)
    spinner.start()
    try:
        done = _openral_estop_reset()
        assert pressed.is_canceled()
        assert done.returncode == 1, done.stdout + done.stderr
        assert "Nothing was reset" in done.stderr, done.stderr
        assert not resets
    finally:
        executor.shutdown()
        spinner.join(timeout=5.0)
        kernel.destroy_node()
        rclpy.try_shutdown()


@pytest.mark.parametrize("restarted", [False, True], ids=["held-up", "restarted"])
def test_a_kernel_that_has_not_seen_the_reset_yet_is_not_taken_at_its_first_word(
    restarted: bool, tmp_path: Path
) -> None:
    """The real kernel, held up as the reset goes out, for longer than the command waits for it.

    Then it goes on: it first sends the status that was due, "stopped", and handles the reset
    after that. Or it was killed: a new one starts unstopped and never hears of the reset.
    """
    rclpy = pytest.importorskip("rclpy")
    from openral_msgs.msg import SafetyStatus
    from rclpy.qos import DurabilityPolicy, QoSProfile
    from std_msgs.msg import Empty

    from tests.sim.safety._kernel_subprocess import (
        activate_kernel_node,
        start_kernel,
        terminate_kernel,
    )

    limits: dict[str, object] = {
        "n_dof": 1,
        "joint_position_min": [-1.0],
        "joint_position_max": [1.0],
        "joint_velocity_max": [1.0],
        "joint_torque_max": [1.0],
    }

    def started(name: str) -> Any:
        log = tmp_path / f"{name}.log"
        kernel = start_kernel(limits, name, int(os.environ["ROS_DOMAIN_ID"]), log_path=log)
        kernels.append(kernel)
        assert activate_kernel_node(
            name, helper, service_timeout_s=30.0, transition_timeout_s=30.0
        ), log.read_text()[-3000:]
        return kernel

    def spin_until(predicate: Any, timeout_s: float = 10.0) -> bool:
        deadline = time.monotonic() + timeout_s
        while not predicate() and time.monotonic() < deadline:
            rclpy.spin_once(helper, timeout_sec=0.05)
        return bool(predicate())

    kernels: list[Any] = []
    said: list[Any] = []
    os.environ.setdefault("ROS_DOMAIN_ID", "0")
    rclpy.init()
    helper = rclpy.create_node("openral_estop_reset_held_helper")
    helper.create_subscription(
        SafetyStatus,
        "/openral/safety_status",
        said.append,
        QoSProfile(depth=10, durability=DurabilityPolicy.TRANSIENT_LOCAL),
    )
    press = helper.create_publisher(Empty, "/openral/estop", 10)
    command = None
    try:
        kernel = started("estop_reset_held_kernel")
        assert spin_until(lambda: press.publish(Empty()) or (said and said[-1].latched))
        spin_until(lambda: False, 0.5)  # past its cooldown
        command = subprocess.Popen(
            [
                *(sys.executable, "-c", _HOLDS_THE_KERNEL.format(pid=kernel.pid), "estop", "reset"),
                *("--service-timeout-s", "5", "--discovery-wait-s", "2"),
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        assert command.stdout is not None
        before = next((ln for ln in command.stdout if "the kernel was stopped by" in ln), "")
        assert before, "the command ended before it sent the reset"
        sent = time.monotonic()
        if restarted:
            os.killpg(kernel.pid, signal.SIGKILL)
            kernel.wait(timeout=10.0)
            started("estop_reset_new_kernel")
        else:
            spin_until(lambda: False, 6.0 - (time.monotonic() - sent))
            assert command.poll() is None
            os.killpg(kernel.pid, signal.SIGCONT)
        assert spin_until(lambda: command.poll() is not None, 20.0)
        rest = command.stdout.read()
        spin_until(lambda: False, 1.5)  # a reset it still had to handle would be done by now
        if restarted:
            assert not said[-1].latched, "the new kernel is stopped: nothing to tell apart"
            assert command.returncode == 3, rest
            assert "unknown" in rest and "free to move" in rest, rest
        elif said[-1].latched:  # held up for so long, Fast DDS now and then drops the request
            assert command.returncode == 3 and "it is still stopped" in rest, rest
        else:
            assert command.returncode == 0, rest
            assert "the reset took effect, the robot can move" in rest, rest
    finally:
        if command is not None and command.poll() is None:
            command.kill()
        for started_kernel in kernels:
            if started_kernel.poll() is None:
                os.killpg(started_kernel.pid, signal.SIGCONT)
            terminate_kernel(started_kernel)
        helper.destroy_node()
        rclpy.try_shutdown()
