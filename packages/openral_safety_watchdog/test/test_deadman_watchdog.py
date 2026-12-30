"""Real-rclpy tests for the deadman_watchdog_node.

Spins up the actual lifecycle node plus real publishers of
``/openral/safe_action``, the runner's action-status topic and
``/openral/safety_status``; asserts when the watchdog fires and — just as
importantly — that every guard which can *suppress* a fire is bounded and
recoverable. No mocks (CLAUDE.md §1.11).

Gated on ``rclpy`` + ``openral_msgs`` being importable; without them the test
skips with a typed reason.
"""

from __future__ import annotations

import gc
import json
import os
import signal
import time
from typing import Any

import pytest

rclpy = pytest.importorskip("rclpy")
pytest.importorskip("openral_msgs")

from action_msgs.msg import GoalStatus, GoalStatusArray
from openral_core import CONTROL_MODE_TO_UINT8, ControlMode, TimeoutEvidence
from openral_msgs.msg import ActionChunk, FailureTrigger, SafetyStatus
from openral_safety_watchdog.deadman_watchdog_node import (
    DeadmanWatchdogNode,
    _live_goal_statuses,
)
from rclpy.executors import SingleThreadedExecutor
from rclpy.lifecycle import TransitionCallbackReturn
from rclpy.qos import (
    QoSDurabilityPolicy,
    QoSProfile,
    QoSReliabilityPolicy,
    qos_profile_action_status_default,
)
from std_msgs.msg import Empty

# The execution-window topic deploy_e2e.launch.py gates the deadman on — the
# runner's own ExecuteRskill action status, not an advisory task string.
_ARM_STATUS_TOPIC = "/openral/execute_rskill/_action/status"
_SAFETY_STATUS_TOPIC = "/openral/safety_status"


@pytest.fixture
def ros_context() -> Any:
    """Spin up rclpy for the test; tear down after."""
    rclpy.init()
    try:
        yield
    finally:
        rclpy.shutdown()
        gc.collect()  # frees the DDS nodes now: up to 4 s, else in the middle of a later test


def _spin_until(executor: Any, predicate: Any, *, timeout_s: float = 3.0) -> bool:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        executor.spin_once(timeout_sec=0.02)
        if predicate():
            return True
    return bool(predicate())


def _chunk() -> ActionChunk:
    """A 3-DoF single-step chunk — the shape the supervisor republishes."""
    chunk = ActionChunk()
    chunk.control_mode = 0
    chunk.horizon = 1
    chunk.n_dof = 3
    chunk.flat = [0.0, 0.0, 0.0]
    return chunk


def _status(*statuses: int, ids: tuple[int, ...] | None = None) -> GoalStatusArray:
    """A GoalStatusArray carrying one entry per given status value.

    Each entry gets a distinct goal id (``ids`` overrides, else 1..n), because
    the gate keys re-basing on a NEW live goal id appearing.
    """
    array = GoalStatusArray()
    entries = []
    for index, value in enumerate(statuses):
        entry = GoalStatus()
        entry.status = value
        goal_id = (ids[index] if ids else index + 1).to_bytes(16, "big")
        entry.goal_info.goal_id.uuid = list(goal_id)
        entries.append(entry)
    array.status_list = entries
    return array


def _safety_status(
    helper: Any, *, latched: bool, age_s: float = 0.0, epoch: int = 0
) -> SafetyStatus:
    """A SafetyStatus reporting the kernel's latch state, stamped ``age_s`` ago."""
    from rclpy.duration import Duration

    msg = SafetyStatus()
    msg.latched = latched
    msg.drop_reason = SafetyStatus.DROP_NONE
    msg.detail = "test"
    msg.header.stamp = (helper.get_clock().now() - Duration(seconds=age_s)).to_msg()
    msg.stop_epoch = epoch
    return msg


def _gated_node(node_name: str, *, first_chunk_deadline_s: float = 5.0) -> Any:
    """A watchdog gated on the action-status topic, with test-tight budgets."""
    from rclpy.parameter import Parameter

    node = DeadmanWatchdogNode(node_name=node_name)
    node.set_parameters(
        [
            Parameter("arm_status_topic", Parameter.Type.STRING, _ARM_STATUS_TOPIC),
            Parameter("safe_action_deadline_s", Parameter.Type.DOUBLE, 0.1),
            Parameter("check_period_s", Parameter.Type.DOUBLE, 0.02),
            Parameter("first_chunk_deadline_s", Parameter.Type.DOUBLE, first_chunk_deadline_s),
        ]
    )
    return node


def _timeout_failures(received: list[FailureTrigger]) -> list[FailureTrigger]:
    """Only this watchdog's own kind — the failure bus is shared."""
    return [ft for ft in received if ft.kind == FailureTrigger.KIND_TIMEOUT]


class _Harness:
    """Node + helper publishers/subscribers on one executor."""

    def __init__(self, node: Any, name: str) -> None:
        """Wire the helper's publishers and collectors around ``node``."""
        self.node = node
        self.helper = rclpy.create_node(f"{name}_helper")
        self.estop: list[Empty] = []
        self.failures: list[FailureTrigger] = []
        self.helper.create_subscription(Empty, "/openral/estop", self.estop.append, 10)
        self.helper.create_subscription(
            FailureTrigger, "/openral/failure/safety", self.failures.append, 50
        )
        self.arm_pub = self.helper.create_publisher(
            GoalStatusArray, _ARM_STATUS_TOPIC, qos_profile_action_status_default
        )
        self.chunk_pub = self.helper.create_publisher(ActionChunk, "/openral/safe_action", 10)
        self.status_pub = self.helper.create_publisher(
            SafetyStatus,
            _SAFETY_STATUS_TOPIC,
            QoSProfile(
                reliability=QoSReliabilityPolicy.RELIABLE,
                durability=QoSDurabilityPolicy.TRANSIENT_LOCAL,
                depth=1,
            ),
        )
        self.executor = SingleThreadedExecutor()
        self.executor.add_node(node)
        self.executor.add_node(self.helper)

    def activate(self) -> None:
        """Drive the node to ACTIVE."""
        assert self.node.trigger_configure() == TransitionCallbackReturn.SUCCESS
        assert self.node.trigger_activate() == TransitionCallbackReturn.SUCCESS

    def foreign_stop_source(self) -> Any:
        """Another node's publisher on /openral/estop, once the watchdog listens to it."""
        pub = self.helper.create_publisher(Empty, "/openral/estop", 10)
        # The helper's own subscription is the first, the watchdog's the second.
        assert _spin_until(self.executor, lambda: pub.get_subscription_count() >= 2)
        return pub

    def stream(self, seconds: float) -> None:
        """Publish chunks at ~50 Hz for ``seconds``."""
        deadline = time.time() + seconds
        while time.time() < deadline:
            self.chunk_pub.publish(_chunk())
            self.executor.spin_once(timeout_sec=0.02)

    def idle(self, seconds: float) -> None:
        """Spin without publishing anything."""
        deadline = time.time() + seconds
        while time.time() < deadline:
            self.executor.spin_once(timeout_sec=0.02)

    def kernel_latches(self, epoch: int = 0) -> None:
        """The kernel reports its latch, and the watchdog has read it: the topic keeps one
        message, so a "cleared" right behind would replace it on a busy machine."""
        self.status_pub.publish(_safety_status(self.helper, latched=True, epoch=epoch))
        assert _spin_until(self.executor, lambda: self.node._kernel_latched_seen, timeout_s=10.0)

    def kernel_releases(self, epoch: int) -> None:
        """A person has reset the robot."""
        self.status_pub.publish(_safety_status(self.helper, latched=False, epoch=epoch))

    def close(self) -> None:
        """Tear down both nodes."""
        self.executor.remove_node(self.node)
        self.executor.remove_node(self.helper)
        self.node.destroy_node()
        self.helper.destroy_node()


def test_deadman_fires_when_safe_action_stops(ros_context: None) -> None:
    """Free-running: no /openral/safe_action within deadline → estop."""
    from rclpy.parameter import Parameter

    node = DeadmanWatchdogNode(node_name="deadman_free_running")
    node.set_parameters(
        [
            Parameter("safe_action_deadline_s", Parameter.Type.DOUBLE, 0.1),
            Parameter("check_period_s", Parameter.Type.DOUBLE, 0.02),
        ]
    )
    harness = _Harness(node, "deadman_free_running")
    try:
        harness.activate()
        assert _spin_until(harness.executor, lambda: len(harness.estop) >= 1)
        assert _spin_until(harness.executor, lambda: bool(_timeout_failures(harness.failures)))
        trigger = _timeout_failures(harness.failures)[0]
        assert trigger.severity == FailureTrigger.SEVERITY_ABORT
        evidence = json.loads(trigger.evidence_json)
        assert evidence["kind"] == "timeout"
        assert evidence["operation"] == "safe_action"
    finally:
        harness.close()


def test_gated_watchdog_is_quiet_before_any_goal_is_live(ros_context: None) -> None:
    """An idle deploy publishes no safe_action and must NOT be braked.

    This is the regression that kept the watchdog out of the deploy graph: with
    the gate removed, this fires an E-stop within 100 ms of activation.
    """
    harness = _Harness(_gated_node("deadman_gate_idle"), "deadman_gate_idle")
    try:
        harness.activate()
        harness.idle(0.5)  # five deadlines' worth of silence, nothing executing
        assert _timeout_failures(harness.failures) == []
        assert harness.estop == []
    finally:
        harness.close()


@pytest.mark.wall_clock
def test_gated_watchdog_fires_when_the_chunk_stream_dies_mid_goal(ros_context: None) -> None:
    """Goal live + chunks started + chunks stop → estop + TimeoutEvidence."""
    harness = _Harness(_gated_node("deadman_gate_fires"), "deadman_gate_fires")
    try:
        harness.activate()
        harness.arm_pub.publish(_status(GoalStatus.STATUS_EXECUTING))
        harness.stream(0.3)
        assert _timeout_failures(harness.failures) == [], "fired while chunks were flowing"

        # Producer dies: no more chunks, and no terminal status either.
        assert _spin_until(harness.executor, lambda: len(harness.estop) >= 1)
        assert _spin_until(harness.executor, lambda: bool(_timeout_failures(harness.failures)))
        trigger = _timeout_failures(harness.failures)[0]
        evidence = json.loads(trigger.evidence_json)
        assert evidence["operation"] == "safe_action"
        assert evidence["elapsed_s"] > evidence["deadline_s"]
    finally:
        harness.close()


@pytest.mark.wall_clock
def test_navigation_twists_do_not_stand_in_for_the_runner(ros_context: None) -> None:
    """The relay's base chunks kept the deadline fresh after the runner had died mid-goal.

    Before a skill's first chunk they also ended its load budget.
    """
    twist = ActionChunk(horizon=1, n_dof=6, flat=[0.0] * 6)
    # What ``twist_to_action_relay_node`` sends: no skill, no session.
    twist.control_mode = CONTROL_MODE_TO_UINT8[ControlMode.BODY_TWIST]
    harness = _Harness(_gated_node("deadman_gate_relay"), "deadman_gate_relay")

    def navigate(seconds: float) -> None:
        end = time.time() + seconds
        while time.time() < end and not harness.estop:
            harness.chunk_pub.publish(twist)
            harness.executor.spin_once(timeout_sec=0.02)

    try:
        harness.activate()
        harness.arm_pub.publish(_status(GoalStatus.STATUS_EXECUTING))
        navigate(0.2)
        harness.idle(0.4)  # four stream deadlines, and the policy still loads
        assert harness.estop == [], "a navigation twist ended the first-chunk budget"
        harness.stream(0.3)
        navigate(2.0)  # the runner is dead, the navigation is not
        assert harness.estop, "navigation twists hid the dead runner"
    finally:
        harness.close()


@pytest.mark.wall_clock
@pytest.mark.parametrize(
    "terminal",
    [GoalStatus.STATUS_SUCCEEDED, GoalStatus.STATUS_ABORTED, GoalStatus.STATUS_CANCELED],
)
def test_gated_watchdog_is_quiet_after_the_goal_reaches_a_terminal_status(
    ros_context: None, terminal: int
) -> None:
    """A goal that ends stops the chunks AND closes the window."""
    name = f"deadman_gate_done_{terminal}"
    harness = _Harness(_gated_node(name), name)
    try:
        harness.activate()
        harness.arm_pub.publish(_status(GoalStatus.STATUS_EXECUTING))
        harness.stream(0.2)
        harness.arm_pub.publish(_status(terminal))
        harness.idle(0.5)
        assert _timeout_failures(harness.failures) == []
        assert harness.estop == []
    finally:
        harness.close()


def test_a_goal_that_never_produces_a_first_chunk_is_bounded(ros_context: None) -> None:
    """The arm→first-chunk wait must be bounded, not infinite.

    A runner that accepts a goal then dies before emitting a chunk leaves the
    window open with no chunk ever seen and no terminal status. Unbounded, the
    watchdog would wait forever — the actuation path is dead and nothing brakes.
    """
    node = _gated_node("deadman_first_chunk", first_chunk_deadline_s=0.3)
    harness = _Harness(node, "deadman_first_chunk")
    try:
        harness.activate()
        harness.arm_pub.publish(_status(GoalStatus.STATUS_ACCEPTED))
        # Never publish a chunk. Well inside the budget: still quiet.
        harness.idle(0.15)
        assert harness.estop == [], "fired before the first-chunk budget elapsed"
        # Past the budget: must brake.
        assert _spin_until(harness.executor, lambda: len(harness.estop) >= 1, timeout_s=3.0), (
            "a goal that never produced a chunk was never braked"
        )
        assert _spin_until(harness.executor, lambda: bool(_timeout_failures(harness.failures)))
        trigger = _timeout_failures(harness.failures)[0]
        evidence = json.loads(trigger.evidence_json)
        assert evidence["operation"] == "first_chunk"
        assert evidence["elapsed_s"] > evidence["deadline_s"]
    finally:
        harness.close()


def test_a_goal_already_live_at_activate_is_watched(ros_context: None) -> None:
    """The goal started while the node was inactive: its latched status is not sent again."""
    harness = _Harness(
        _gated_node("deadman_gate_late", first_chunk_deadline_s=0.4), "deadman_gate_late"
    )
    try:
        assert harness.node.trigger_configure() == TransitionCallbackReturn.SUCCESS
        harness.arm_pub.publish(_status(GoalStatus.STATUS_EXECUTING))
        assert _spin_until(harness.executor, lambda: bool(harness.node._live_goal_ids))
        assert harness.node.trigger_activate() == TransitionCallbackReturn.SUCCESS

        assert _spin_until(harness.executor, lambda: bool(_timeout_failures(harness.failures)))
        evidence = json.loads(_timeout_failures(harness.failures)[0].evidence_json)
        assert evidence["operation"] == "first_chunk"
        assert evidence["elapsed_s"] > 0.4, "the goal got less than a whole window"
    finally:
        harness.close()


def test_a_goal_that_ended_before_activate_is_not_watched(ros_context: None) -> None:
    """Neither a goal that ended while inactive nor one from before a cleanup opens a window."""
    harness = _Harness(
        _gated_node("deadman_gate_ended", first_chunk_deadline_s=0.2), "deadman_gate_ended"
    )
    try:
        assert harness.node.trigger_configure() == TransitionCallbackReturn.SUCCESS
        harness.arm_pub.publish(_status(GoalStatus.STATUS_EXECUTING))
        assert _spin_until(harness.executor, lambda: bool(harness.node._live_goal_ids))
        assert harness.node.trigger_cleanup() == TransitionCallbackReturn.SUCCESS
        harness.arm_pub.publish(_status(GoalStatus.STATUS_SUCCEEDED))
        harness.activate()
        harness.idle(0.6)
        assert harness.estop == []
    finally:
        harness.close()


@pytest.mark.wall_clock
def test_a_slow_policy_load_inside_the_budget_is_not_braked(ros_context: None) -> None:
    """A cold VLA load between goal accept and first chunk must not fire."""
    node = _gated_node("deadman_slow_load", first_chunk_deadline_s=5.0)
    harness = _Harness(node, "deadman_slow_load")
    try:
        harness.activate()
        harness.arm_pub.publish(_status(GoalStatus.STATUS_ACCEPTED))
        harness.idle(0.6)  # six safe_action deadlines of loading
        assert harness.estop == [], "braked a policy that was still loading"
        harness.stream(0.2)  # chunks finally start
        assert _timeout_failures(harness.failures) == []
    finally:
        harness.close()


@pytest.mark.wall_clock
def test_external_estop_suppresses_double_publish(ros_context: None) -> None:
    """An estop from another source latches this node rather than storming."""
    harness = _Harness(_gated_node("deadman_no_storm"), "deadman_no_storm")
    try:
        harness.activate()
        foreign = harness.foreign_stop_source()
        harness.arm_pub.publish(_status(GoalStatus.STATUS_EXECUTING))
        harness.stream(0.15)
        foreign.publish(Empty())
        harness.idle(0.5)  # chunks have stopped, but someone else already braked
        assert _timeout_failures(harness.failures) == [], (
            "the watchdog published behind an estop that had already fired"
        )
    finally:
        harness.close()


@pytest.mark.wall_clock
def test_the_latch_is_released_when_safety_status_reports_recovery(ros_context: None) -> None:
    """After an estop + reset, the watchdog must arm again.

    Without this the node is a one-shot: the first estop of a deploy — from any
    source, including the dashboard stop button — silences it for the life of
    the process, and the graph then has exactly the hole this node exists to
    close, undetectably.
    """
    harness = _Harness(_gated_node("deadman_rearm"), "deadman_rearm")
    try:
        harness.activate()
        foreign = harness.foreign_stop_source()

        # Somebody else brakes; the watchdog latches behind them.
        foreign.publish(Empty())
        harness.idle(0.2)
        assert _timeout_failures(harness.failures) == []

        # Operator resets: the kernel republishes SafetyStatus(latched=False).
        harness.kernel_latches()
        harness.status_pub.publish(_safety_status(harness.helper, latched=False))
        harness.idle(0.2)

        # A fresh goal whose chunk stream then dies must fire again.
        harness.arm_pub.publish(_status(GoalStatus.STATUS_EXECUTING))
        harness.stream(0.15)
        assert _spin_until(harness.executor, lambda: bool(_timeout_failures(harness.failures))), (
            "the watchdog never re-armed after recovery — it is one-shot per activation"
        )
    finally:
        harness.close()


@pytest.mark.wall_clock
def test_a_still_latched_safety_status_does_not_release_the_latch(ros_context: None) -> None:
    """Only a cleared SafetyStatus re-arms; a latched one must not."""
    harness = _Harness(_gated_node("deadman_rearm_denied"), "deadman_rearm_denied")
    try:
        harness.activate()
        foreign = harness.foreign_stop_source()
        foreign.publish(Empty())
        harness.idle(0.2)

        harness.kernel_latches()

        harness.arm_pub.publish(_status(GoalStatus.STATUS_EXECUTING))
        harness.stream(0.15)
        harness.idle(0.4)
        assert _timeout_failures(harness.failures) == [], (
            "the watchdog re-armed while the safety layer was still latched"
        )
    finally:
        harness.close()


def test_a_goal_counts_as_watched_until_the_kernel_reports_the_stop(ros_context: None) -> None:
    """What ``main`` asks when a signal ends the node: does a goal go on unwatched?"""
    harness = _Harness(_gated_node("deadman_leaves"), "deadman_leaves")
    watched = harness.node.watches_a_running_goal
    try:
        harness.activate()
        assert not watched()  # no goal
        harness.arm_pub.publish(_status(GoalStatus.STATUS_EXECUTING))
        assert _spin_until(harness.executor, watched)
        # A stop that the kernel may not have is no reason to leave.
        harness.foreign_stop_source().publish(Empty())
        assert _spin_until(harness.executor, lambda: harness.node._triggered)
        assert watched()
        harness.status_pub.publish(_safety_status(harness.helper, latched=True))
        assert _spin_until(harness.executor, lambda: not watched())
        # Reset with the goal still live.
        harness.status_pub.publish(_safety_status(harness.helper, latched=False))
        assert _spin_until(harness.executor, watched)
        harness.arm_pub.publish(_status(GoalStatus.STATUS_SUCCEEDED))
        assert _spin_until(harness.executor, lambda: not watched())
    finally:
        harness.close()


@pytest.mark.parametrize("leave", [("deactivate",), ("shutdown",), ("deactivate", "cleanup")])
def test_a_transition_during_a_goal_stops_the_robot_until_the_kernel_confirms(
    ros_context: None, leave: tuple[str, ...]
) -> None:
    harness = _Harness(_gated_node("deadman_disarmed"), "deadman_disarmed")
    try:
        harness.activate()
        harness.status_pub.publish(_safety_status(harness.helper, latched=False, epoch=100))
        assert _spin_until(harness.executor, lambda: harness.node._stop._status.received > 0)
        harness.arm_pub.publish(_status(GoalStatus.STATUS_EXECUTING))
        assert _spin_until(harness.executor, harness.node.watches_a_running_goal)
        for transition in leave:
            done = getattr(harness.node, f"trigger_{transition}")()
            assert done == TransitionCallbackReturn.SUCCESS
        assert not harness.node.watches_a_running_goal()
        # Repeated: nobody has confirmed it, whatever was released meanwhile.
        assert _spin_until(harness.executor, lambda: len(harness.estop) >= 3)
        assert harness.node._stop is not None and harness.node._stop.pending  # for finish_stop
        harness.status_pub.publish(_safety_status(harness.helper, latched=True, epoch=101))
        assert _spin_until(harness.executor, lambda: not harness.node._stop.pending)
        sent = len(harness.estop)
        harness.idle(0.6)
        assert len(harness.estop) == sent
    finally:
        harness.close()


@pytest.mark.parametrize("leave", ["deactivate", "shutdown"])
@pytest.mark.parametrize("goal", ["none", "ended", "stopped"])
def test_a_transition_with_no_goal_to_watch_sends_no_stop(
    ros_context: None, goal: str, leave: str
) -> None:
    harness = _Harness(_gated_node("deadman_quiet"), "deadman_quiet")
    watched = harness.node.watches_a_running_goal
    try:
        harness.activate()
        if goal != "none":
            harness.arm_pub.publish(_status(GoalStatus.STATUS_EXECUTING))
            assert _spin_until(harness.executor, watched)
        if goal == "ended":
            harness.arm_pub.publish(_status(GoalStatus.STATUS_SUCCEEDED))
            assert _spin_until(harness.executor, lambda: not watched())
        if goal == "stopped":
            harness.foreign_stop_source().publish(Empty())
            assert _spin_until(harness.executor, lambda: harness.node._triggered)
            harness.status_pub.publish(_safety_status(harness.helper, latched=True))
            assert _spin_until(harness.executor, lambda: not watched())
        heard = len(harness.estop)
        assert getattr(harness.node, f"trigger_{leave}")() == TransitionCallbackReturn.SUCCESS
        harness.idle(0.5)
        assert len(harness.estop) == heard
    finally:
        harness.close()


def test_the_live_goal_status_set_matches_the_real_message_constants() -> None:
    """The gate's "still running" set must track action_msgs, not a copy.

    Hardcoding the numbers would let an upstream renumbering silently widen the
    gate (braking a finished goal) or narrow it (never braking a live one).
    """
    live = _live_goal_statuses(GoalStatus)
    assert live == {
        GoalStatus.STATUS_ACCEPTED,
        GoalStatus.STATUS_EXECUTING,
        GoalStatus.STATUS_CANCELING,
    }
    for terminal in (
        GoalStatus.STATUS_SUCCEEDED,
        GoalStatus.STATUS_ABORTED,
        GoalStatus.STATUS_CANCELED,
        GoalStatus.STATUS_UNKNOWN,
    ):
        assert terminal not in live


@pytest.mark.wall_clock
def test_a_liveness_refresh_cannot_release_the_latch_before_the_kernel_confirms_it(
    ros_context: None,
) -> None:
    """The kernel republishes its CURRENT status at 1 Hz; a bare False is not a reset.

    Level-triggering on ``latched=False`` released the latch whenever a
    liveness refresh landed between this node's estop reaching the wire and
    the kernel's own estop callback running — one duplicate estop and one
    duplicate FailureTrigger per race, and a re-armed watchdog beside a kernel
    that was in fact latched. This publishes the refresh the production
    publisher actually emits, continuously, and asserts exactly one brake.
    """
    harness = _Harness(_gated_node("deadman_liveness_race"), "deadman_liveness_race")
    try:
        harness.activate()
        harness.arm_pub.publish(_status(GoalStatus.STATUS_EXECUTING))
        harness.stream(0.15)

        # Producer dies. Meanwhile the "kernel" keeps refreshing latched=False
        # at 1 Hz, exactly as if its estop callback had not run yet.
        deadline = time.time() + 2.5
        next_refresh = 0.0
        while time.time() < deadline:
            if time.time() >= next_refresh:
                harness.status_pub.publish(_safety_status(harness.helper, latched=False, epoch=100))
                next_refresh = time.time() + 0.2  # faster than 1 Hz, to be adversarial
            harness.executor.spin_once(timeout_sec=0.02)

        timeouts = _timeout_failures(harness.failures)
        assert len(timeouts) == 1, (
            f"expected exactly one brake, got {len(timeouts)} — a liveness refresh "
            "released the latch and the watchdog re-fired"
        )
        # One stop, but the kernel has not confirmed it: it is repeated (``StopRepeater``).
        assert len(harness.estop) > 1

        # Now the kernel confirms the latch, then the operator clears it: release.
        harness.kernel_latches(epoch=101)
        harness.status_pub.publish(_safety_status(harness.helper, latched=False, epoch=101))
        harness.idle(0.1)
        harness.arm_pub.publish(_status(GoalStatus.STATUS_EXECUTING, ids=(7,)))
        harness.stream(0.15)
        rearmed = _spin_until(
            harness.executor, lambda: len(_timeout_failures(harness.failures)) == 2
        )
        assert rearmed, "after a genuine latched→cleared transition the watchdog did not re-arm"
    finally:
        harness.close()


@pytest.mark.parametrize(
    ("epoch_before", "repeated", "fires_within_s"),
    [(6, False, 1.7), (7, False, 4.0), (None, False, 4.0), (None, True, None)],
)
def test_a_deadman_that_missed_a_stop_and_its_reset_watches_the_next_goal(
    ros_context: None, epoch_before: int | None, repeated: bool, fires_within_s: float | None
) -> None:
    """It hears the stop, but the status that said "latched" was replaced before it could read
    it (depth 1). It then waited for that status for ever, and no later goal was watched.

    A higher stop count than before proves a stop and its reset. Without one (it read the new
    status first, or never one before) it waits until no stop message has come for 2 s. While
    the stop is still repeated, the kernel has not taken it yet: then it goes on waiting."""
    node = _gated_node("deadman_missed_latch", first_chunk_deadline_s=0.5)
    harness = _Harness(node, "deadman_missed_latch")
    try:
        harness.activate()
        foreign = harness.foreign_stop_source()
        if epoch_before is not None:
            status = _safety_status(harness.helper, latched=False, epoch=epoch_before)
            harness.status_pub.publish(status)
            harness.idle(0.2)
        foreign.publish(Empty())
        harness.idle(0.2)
        harness.arm_pub.publish(_status(GoalStatus.STATUS_EXECUTING))
        until = time.monotonic() + (fires_within_s or 4.0)
        while time.monotonic() < until and not _timeout_failures(harness.failures):
            if repeated:
                foreign.publish(Empty())
            harness.status_pub.publish(_safety_status(harness.helper, latched=False, epoch=7))
            harness.idle(0.2)
        assert bool(_timeout_failures(harness.failures)) is (fires_within_s is not None)
    finally:
        harness.close()


@pytest.mark.wall_clock
def test_a_stale_safety_status_is_unknown_and_cannot_release_the_latch(ros_context: None) -> None:
    """HZ-0096-1: a sample older than the liveness window is not evidence of anything."""
    harness = _Harness(_gated_node("deadman_stale_status"), "deadman_stale_status")
    try:
        harness.activate()
        foreign = harness.foreign_stop_source()
        foreign.publish(Empty())
        harness.idle(0.2)

        # A latched→cleared transition, but both samples are 10 s old.
        harness.status_pub.publish(_safety_status(harness.helper, latched=True, age_s=10.0))
        harness.idle(0.1)
        harness.status_pub.publish(_safety_status(harness.helper, latched=False, age_s=10.0))
        harness.idle(0.2)

        harness.arm_pub.publish(_status(GoalStatus.STATUS_EXECUTING))
        harness.stream(0.15)
        harness.idle(0.4)
        assert _timeout_failures(harness.failures) == [], "a stale SafetyStatus released the latch"
    finally:
        harness.close()


@pytest.mark.wall_clock
def test_a_second_goal_gets_its_own_first_chunk_budget_when_the_gap_is_coalesced(
    ros_context: None,
) -> None:
    """[A:done] → [A:done, B:live] with no empty gap in between must re-base.

    The action-status QoS is KEEP_LAST depth 1, so the no-live-goal sample
    between two back-to-back goals can be replaced in the writer's history
    before delivery. Keyed on the closed→open edge alone, the deadman saw
    live→live, kept ``_chunk_seen_in_window`` from A, and judged B's cold
    policy load against ``safe_action_deadline_s`` instead of
    ``first_chunk_deadline_s`` — a false brake.
    """
    node = _gated_node("deadman_coalesced_goals", first_chunk_deadline_s=5.0)
    harness = _Harness(node, "deadman_coalesced_goals")
    try:
        harness.activate()
        harness.arm_pub.publish(_status(GoalStatus.STATUS_EXECUTING, ids=(1,)))
        harness.stream(0.2)  # goal A produced chunks

        # Coalesced: A's terminal status and B's live status in ONE sample.
        harness.arm_pub.publish(
            _status(GoalStatus.STATUS_SUCCEEDED, GoalStatus.STATUS_EXECUTING, ids=(1, 2))
        )
        # B is cold-loading: no chunks for 6 safe_action deadlines.
        harness.idle(0.6)
        assert _timeout_failures(harness.failures) == [], (
            "goal B was braked on the safe_action deadline instead of getting its own "
            "first-chunk budget"
        )
    finally:
        harness.close()


def _result_only_node(
    name: str, *, first_chunk_s: float = 0.5, grace_s: float = 0.2, max_s: float = 60.0
) -> Any:
    from rclpy.parameter import Parameter

    node = _gated_node(name, first_chunk_deadline_s=first_chunk_s)
    node.set_parameters(
        [
            Parameter("result_only_grace_s", Parameter.Type.DOUBLE, grace_s),
            Parameter("result_only_max_s", Parameter.Type.DOUBLE, max_s),
        ]
    )
    return node


_NAV2 = "OpenRAL/rskill-nav2-mobile_base-navigate_to_pose"


class _ResultOnlyHarness(_Harness):
    """``_Harness`` plus a ``ResultOnlyGoal`` publisher, matched before any goal is live."""

    def __init__(self, node: Any, name: str) -> None:
        from openral_msgs.msg import ResultOnlyGoal

        super().__init__(node, name)
        self.activate()
        self.result_only_pub = self.helper.create_publisher(
            ResultOnlyGoal,
            "/openral/result_only_goal",
            QoSProfile(
                reliability=QoSReliabilityPolicy.RELIABLE,
                durability=QoSDurabilityPolicy.TRANSIENT_LOCAL,
                depth=1,
            ),
        )
        assert _spin_until(self.executor, lambda: self.result_only_pub.get_subscription_count() > 0)

    def announce(
        self,
        goal: int,
        bound_s: float,
        *,
        started_s_ago: float = 0.0,
        step: bool = False,
        rskill_id: str = _NAV2,
    ) -> Any:
        """Publish the runner's ``ResultOnlyGoal`` for goal id ``goal`` (as ``_status`` ids)."""
        from openral_msgs.msg import ResultOnlyGoal

        msg = ResultOnlyGoal()
        msg.goal_uuid = list(goal.to_bytes(16, "big"))
        start_ns = time.time_ns() - int(started_s_ago * 1e9)
        msg.wall_start.sec, msg.wall_start.nanosec = divmod(start_ns, 1_000_000_000)
        msg.rskill_id = rskill_id
        msg.wall_bound_s = bound_s
        msg.ends_at_next_chunk = step
        self.result_only_pub.publish(msg)
        # Delivered before the goal goes live, so no test races discovery.
        self.idle(0.1)
        return msg

    def repeat(self, msg: Any, seconds: float) -> None:
        """The runner waits for the wrapped goal: it repeats the announcement."""
        until = time.monotonic() + seconds
        while time.monotonic() < until:
            self.result_only_pub.publish(msg)
            self.idle(0.1)


def test_a_result_only_goal_is_bounded_by_its_announced_bound_not_the_first_chunk(
    ros_context: None,
) -> None:
    """A Nav2-style goal publishes no chunks; it is braked at bound + grace, not at 0.5 s.

    Before ADR-0127 Decision 5 every such goal longer than ``first_chunk_deadline_s``
    (120 s in deploy) was e-stopped. Still bounded: a runner that dies mid-goal never
    closes the window, and the announced bound fires. The FailureTrigger names the skill.
    """
    node = _result_only_node("deadman_result_only")
    harness = _ResultOnlyHarness(node, "deadman_result_only")
    try:
        harness.announce(1, bound_s=1.2)  # window 1.2 + 0.2 s
        harness.arm_pub.publish(_status(GoalStatus.STATUS_EXECUTING))
        harness.idle(0.9)  # nearly twice the first-chunk window
        assert harness.estop == [], "braked a result-only goal at its first-chunk window"
        assert _spin_until(harness.executor, lambda: len(harness.estop) >= 1, timeout_s=3.0), (
            "a result-only goal past its announced bound was never braked"
        )
        assert _spin_until(harness.executor, lambda: bool(_timeout_failures(harness.failures)))
        trigger = _timeout_failures(harness.failures)[0]
        assert json.loads(trigger.evidence_json)["operation"] == "result_only_goal"
        assert trigger.rskill_id == _NAV2
    finally:
        harness.close()


def _answers(harness: _ResultOnlyHarness) -> list[int]:
    """The goals (as ``_status`` ids) for which the deadman tells the runner that it watches."""
    from action_msgs.msg import GoalInfo

    heard: list[int] = []
    topic = "/openral/result_only_goal_watched"
    sub = harness.helper.create_subscription(
        GoalInfo, topic, lambda m: heard.append(int.from_bytes(bytes(m.goal_id.uuid), "big")), 10
    )
    assert _spin_until(harness.executor, lambda: sub.get_publisher_count() > 0)
    harness.idle(0.3)  # matched on the deadman's side too
    return heard


@pytest.mark.parametrize("after", ["a start", "a stop", "its reset", "an unconfirmed cancel"])
def test_the_deadman_answers_only_while_it_can_stop_the_robot(
    ros_context: None, after: str
) -> None:
    """The runner starts a goal on its answer. Behind a stop whose reset it has not heard it sends
    no other. The runner asks every 0.2 s and gives up after 2 s: a healthy start is no refusal."""
    harness = _ResultOnlyHarness(_result_only_node("deadman_answers"), "deadman_answers")
    try:
        answers = _answers(harness)
        if after != "a start":
            harness.foreign_stop_source().publish(Empty())
            assert _spin_until(harness.executor, lambda: harness.node._triggered)
        if after == "its reset":
            harness.kernel_latches(epoch=1)
            harness.kernel_releases(epoch=1)
        if after == "an unconfirmed cancel":
            msg = harness.announce(1, bound_s=60.0)
            assert answers == []
            msg.cancel_unconfirmed = True
        else:
            msg = harness.announce(1, bound_s=60.0)
        until = time.monotonic() + 1.8
        while not answers and time.monotonic() < until:
            harness.result_only_pub.publish(msg)
            harness.idle(0.2)
        assert set(answers) == (set() if after == "a stop" else {1})
    finally:
        harness.close()


def test_a_goal_without_a_bound_is_answered_once_its_status_is_there(ros_context: None) -> None:
    """Its budget is off: only the first-chunk window of its goal status watches it."""
    harness = _ResultOnlyHarness(
        _result_only_node("deadman_no_bound", first_chunk_s=5.0), "deadman_no_bound"
    )
    try:
        answers = _answers(harness)
        msg = harness.announce(1, bound_s=0.0)
        harness.repeat(msg, 0.5)
        assert answers == []
        harness.arm_pub.publish(_status(GoalStatus.STATUS_EXECUTING))
        assert _spin_until(harness.executor, lambda: harness.node._window_open)
        harness.repeat(msg, 0.2)
        assert set(answers) == {1}
    finally:
        harness.close()


@pytest.fixture
def silence_s(monkeypatch: pytest.MonkeyPatch) -> float:
    """A shorter limit than the real 5 s, which the live test uses."""
    from openral_safety_watchdog import deadman_watchdog_node

    monkeypatch.setattr(deadman_watchdog_node, "RESULT_ONLY_SILENCE_S", 1.0)
    return 1.0


def test_a_result_only_goal_is_stopped_when_its_runner_falls_silent(
    ros_context: None, silence_s: float
) -> None:
    """Nav2 drives on without the runner that would cancel it; the bound is minutes away."""
    node = _result_only_node("deadman_runner_silent")
    harness = _ResultOnlyHarness(node, "deadman_runner_silent")
    try:
        msg = harness.announce(1, bound_s=50.0)
        harness.arm_pub.publish(_status(GoalStatus.STATUS_EXECUTING))
        harness.repeat(msg, 2.0 * silence_s)
        assert harness.estop == [], "stopped a goal whose runner waits for it"
        silent = time.monotonic()
        assert _spin_until(harness.executor, lambda: len(harness.estop) >= 1, timeout_s=5.0)
        assert time.monotonic() - silent > silence_s - 0.2
        assert _spin_until(harness.executor, lambda: bool(_timeout_failures(harness.failures)))
        trigger = _timeout_failures(harness.failures)[0]
        assert json.loads(trigger.evidence_json)["operation"] == "result_only_runner_silent"
        assert trigger.rskill_id == _NAV2
    finally:
        harness.close()


@pytest.mark.parametrize("announced", [True, False], ids=["announced", "budget-off"])
def test_a_goal_whose_cancel_is_unconfirmed_is_stopped_again_after_every_reset(
    ros_context: None, announced: bool
) -> None:
    """Nav2 may still drive. The runner's goal has ended, so no window is open any more; the hold
    ends only when the runner reports the end, and that releases no stop."""
    node = _result_only_node("deadman_cancel_unconfirmed")
    harness = _ResultOnlyHarness(node, "deadman_cancel_unconfirmed")

    def stopped() -> bool:
        return len(harness.estop) > 0

    try:
        msg = harness.announce(1, bound_s=50.0 if announced else 0.0)
        harness.arm_pub.publish(_status(GoalStatus.STATUS_EXECUTING))
        harness.repeat(msg, 0.3)
        msg.cancel_unconfirmed = True
        harness.result_only_pub.publish(msg)
        assert _spin_until(harness.executor, stopped, timeout_s=2.0), "the robot was not stopped"
        assert _spin_until(harness.executor, lambda: bool(_timeout_failures(harness.failures)))
        trigger = _timeout_failures(harness.failures)[0]
        assert json.loads(trigger.evidence_json)["operation"] == "cancel_unconfirmed"
        assert json.loads(trigger.evidence_json)["deadline_s"] > 0.0
        assert trigger.rskill_id == _NAV2
        harness.arm_pub.publish(_status(GoalStatus.STATUS_ABORTED))
        for epoch in (1, 3):
            harness.kernel_latches(epoch=epoch)
            harness.estop.clear()
            harness.kernel_releases(epoch=epoch)  # a person resets the robot
            assert _spin_until(harness.executor, stopped, timeout_s=2.0), "a reset freed Nav2"
        msg.cancel_unconfirmed = False
        harness.result_only_pub.publish(msg)
        harness.idle(0.3)
        assert node._triggered, "the end of the goal released the stop"
        harness.kernel_latches(epoch=5)
        harness.estop.clear()
        harness.kernel_releases(epoch=5)
        harness.idle(0.5)
        assert not harness.estop, "stopped again although the goal had ended"
    finally:
        harness.close()


def test_the_confirmed_end_of_a_cancel_heard_twice_opens_no_watch(ros_context: None) -> None:
    """The runner says it again to a deadman that connects late; no status lists the goal."""
    node = _result_only_node("deadman_confirmed_twice")
    harness = _ResultOnlyHarness(node, "deadman_confirmed_twice")
    try:
        msg = harness.announce(1, bound_s=50.0)
        msg.cancel_unconfirmed = True
        harness.result_only_pub.publish(msg)
        assert _spin_until(harness.executor, lambda: bool(harness.estop), timeout_s=2.0)
        msg.cancel_unconfirmed = False
        for _ in range(3):
            harness.result_only_pub.publish(msg)
            harness.idle(0.2)
        assert not node._live_goal_ids
        # From before the end: the two topics arrive in any order.
        harness.arm_pub.publish(_status(GoalStatus.STATUS_CANCELING))
        harness.idle(0.2)
        assert not node._live_goal_ids
        # Any other goal is watched whenever a status lists it as running, ended before or not.
        for status in (GoalStatus.STATUS_ABORTED, GoalStatus.STATUS_EXECUTING):
            harness.arm_pub.publish(_status(status, ids=(2,)))
            harness.idle(0.2)
        assert node._live_goal_ids == {(2).to_bytes(16, "big")}
    finally:
        harness.close()


def test_a_deadman_that_ends_with_an_unconfirmed_cancel_open_stops_the_robot(
    ros_context: None,
) -> None:
    """Between a reset and the next stop nobody else would hold Nav2 back."""
    node = _result_only_node("deadman_ends_cancel_open")
    harness = _ResultOnlyHarness(node, "deadman_ends_cancel_open")
    try:
        assert not node.watches_a_running_goal()
        msg = harness.announce(1, bound_s=50.0)
        msg.cancel_unconfirmed = True
        harness.result_only_pub.publish(msg)
        assert _spin_until(harness.executor, lambda: len(harness.estop) > 0)
        assert node.watches_a_running_goal(), "not confirmed by the kernel yet"
        harness.kernel_latches(epoch=1)
        assert not node.watches_a_running_goal(), "the robot is stopped"
        harness.kernel_releases(epoch=1)
        assert _spin_until(harness.executor, node.watches_a_running_goal)
    finally:
        harness.close()


def test_another_goals_repeats_do_not_stand_for_a_silent_one(
    ros_context: None, silence_s: float
) -> None:
    """Goal 1 drives and falls silent; only goal 2 is repeated."""
    node = _result_only_node("deadman_other_goal")
    harness = _ResultOnlyHarness(node, "deadman_other_goal")
    try:
        first, second = harness.announce(1, bound_s=50.0), harness.announce(2, bound_s=50.0)
        both = (GoalStatus.STATUS_EXECUTING, GoalStatus.STATUS_ACCEPTED)
        harness.arm_pub.publish(_status(*both, ids=(1, 2)))
        harness.repeat(first, 0.3)
        harness.repeat(second, 0.6 * silence_s)
        assert harness.estop == []
        harness.repeat(second, 1.4 * silence_s)
        assert harness.estop, "goal 2's repeats kept a goal alive for which nobody waits"
        trigger = _timeout_failures(harness.failures)[0]
        assert json.loads(trigger.evidence_json)["operation"] == "result_only_runner_silent"
    finally:
        harness.close()


@pytest.mark.parametrize("ended", [False, True])
def test_a_restarted_runners_new_goal_does_not_hide_the_old_one(
    ros_context: None, silence_s: float, ended: bool
) -> None:
    """The new action server lists only its own goal 2; Nav2 still drives goal 1. A server that
    ended goal 1 itself goes on listing it, as ended."""
    node = _result_only_node("deadman_new_runner")
    harness = _ResultOnlyHarness(node, "deadman_new_runner")
    try:
        first, second = harness.announce(1, bound_s=50.0), harness.announce(2, bound_s=50.0)
        harness.arm_pub.publish(_status(GoalStatus.STATUS_EXECUTING))
        harness.repeat(first, 0.3)
        if ended:
            both = (GoalStatus.STATUS_CANCELED, GoalStatus.STATUS_EXECUTING)
            harness.arm_pub.publish(_status(*both, ids=(1, 2)))
            harness.idle(0.3)  # and lists it for minutes, before only goal 2 is left
        harness.arm_pub.publish(_status(GoalStatus.STATUS_EXECUTING, ids=(2,)))
        harness.repeat(second, 2.0 * silence_s)
        operations = [json.loads(f.evidence_json)["operation"] for f in harness.failures]
        assert operations == ([] if ended else ["result_only_runner_silent"])
        assert bool(harness.estop) is not ended
    finally:
        harness.close()


def test_the_stop_for_a_silent_runner_names_its_goal(ros_context: None, silence_s: float) -> None:
    """Not the goal whose own deadline comes first."""
    node = _result_only_node("deadman_names_silent")
    harness = _ResultOnlyHarness(node, "deadman_names_silent")
    try:
        silent = harness.announce(1, bound_s=50.0)
        other = harness.announce(2, bound_s=20.0, rskill_id="OpenRAL/rskill-fibonacci-count-ros")
        harness.arm_pub.publish(_status(*[GoalStatus.STATUS_EXECUTING] * 2, ids=(1, 2)))
        harness.repeat(other, 1.5 * silence_s)
        (trigger,) = _timeout_failures(harness.failures)
        assert json.loads(trigger.evidence_json)["operation"] == "result_only_runner_silent"
        assert trigger.rskill_id == silent.rskill_id
    finally:
        harness.close()


def test_a_runner_silent_since_its_first_announcement_is_stopped(
    ros_context: None, silence_s: float, capfd: pytest.CaptureFixture[str]
) -> None:
    """It died before its first repeat, or is from before the repeats: the log names both."""
    node = _result_only_node("deadman_no_repeats")
    harness = _ResultOnlyHarness(node, "deadman_no_repeats")
    try:
        harness.announce(1, bound_s=50.0)
        harness.arm_pub.publish(_status(GoalStatus.STATUS_EXECUTING))
        live = time.monotonic()
        assert _spin_until(harness.executor, lambda: len(harness.estop) >= 1, timeout_s=5.0)
        assert silence_s - 0.2 < time.monotonic() - live < silence_s + 1.0
        assert _spin_until(harness.executor, lambda: bool(_timeout_failures(harness.failures)))
        evidence = json.loads(_timeout_failures(harness.failures)[0].evidence_json)
        assert evidence["operation"] == "result_only_runner_silent"
        assert "older than this deadman" in capfd.readouterr().err
    finally:
        harness.close()


@pytest.mark.parametrize("repeats", [False, True], ids=["then_silent", "then_repeated"])
def test_an_announced_goal_is_watched_before_its_status_arrives(
    ros_context: None, silence_s: float, repeats: bool
) -> None:
    """The status topic connects on its own, and a runner can die or hang before it has."""
    node = _result_only_node("deadman_no_status")
    harness = _ResultOnlyHarness(node, "deadman_no_status")
    try:
        msg = harness.announce(1, bound_s=50.0)
        assert node.watches_a_running_goal()
        if repeats:
            harness.repeat(msg, 2.0 * silence_s)
        else:
            harness.idle(1.5 * silence_s)
        assert bool(harness.estop) is not repeats
    finally:
        harness.close()


@pytest.mark.parametrize("bound_s", [50.0, 1500.0])
@pytest.mark.parametrize("status_first", [True, False])
def test_the_announcement_of_a_goal_long_over_opens_nothing(
    ros_context: None, silence_s: float, status_first: bool, bound_s: float
) -> None:
    """A deadman that starts beside an idle runner gets its last announcement (transient local),
    and a status that no longer lists that goal, in either order."""
    node = _result_only_node("deadman_old_goal", max_s=1800.0)
    harness = _ResultOnlyHarness(node, "deadman_old_goal")
    try:
        if status_first:
            harness.arm_pub.publish(_status())
            harness.idle(0.2)
        harness.announce(1, bound_s=bound_s, started_s_ago=1000.0)
        if not status_first:
            harness.arm_pub.publish(_status())
            harness.idle(0.2)
        assert not node.watches_a_running_goal()
        harness.idle(1.5 * silence_s)
        assert harness.estop == []
    finally:
        harness.close()


def test_a_goal_whose_runner_was_replaced_before_its_status_came_is_stopped(
    ros_context: None, silence_s: float
) -> None:
    """The new runner's server never knew goal 1, and its own goal 2 is waited for."""
    node = _result_only_node("deadman_replaced_early")
    harness = _ResultOnlyHarness(node, "deadman_replaced_early")
    try:
        harness.announce(1, bound_s=50.0)
        harness.arm_pub.publish(_status())
        second = harness.announce(2, bound_s=50.0)
        harness.arm_pub.publish(_status(GoalStatus.STATUS_EXECUTING, ids=(2,)))
        harness.repeat(second, 1.5 * silence_s)
        operations = [json.loads(f.evidence_json)["operation"] for f in harness.failures]
        assert operations == ["result_only_runner_silent"]
    finally:
        harness.close()


def test_a_status_from_before_the_goal_does_not_lose_its_announcement(
    ros_context: None, silence_s: float
) -> None:
    node = _result_only_node("deadman_status_late")
    harness = _ResultOnlyHarness(node, "deadman_status_late")
    try:
        harness.announce(2, bound_s=50.0)
        harness.arm_pub.publish(_status(GoalStatus.STATUS_SUCCEEDED, ids=(1,)))
        harness.idle(0.2)
        both = (GoalStatus.STATUS_SUCCEEDED, GoalStatus.STATUS_EXECUTING)
        harness.arm_pub.publish(_status(*both, ids=(1, 2)))
        harness.idle(1.5 * silence_s)
        operations = [json.loads(f.evidence_json)["operation"] for f in harness.failures]
        assert operations == ["result_only_runner_silent"]
    finally:
        harness.close()


def test_a_late_first_repeat_inside_the_limit_is_no_silence(
    ros_context: None, silence_s: float
) -> None:
    node = _result_only_node("deadman_late_first")
    harness = _ResultOnlyHarness(node, "deadman_late_first")
    try:
        msg = harness.announce(1, bound_s=50.0)
        harness.arm_pub.publish(_status(GoalStatus.STATUS_EXECUTING))
        harness.idle(0.6 * silence_s)
        harness.repeat(msg, 2.0 * silence_s)
        assert harness.estop == []
    finally:
        harness.close()


@pytest.mark.parametrize("step", [False, True], ids=["ended_before_a_repeat", "a_planning_step"])
def test_an_announcement_without_a_repeat_that_needs_no_stop(
    ros_context: None, silence_s: float, step: bool
) -> None:
    """A goal that ends at once, and a planning step: nothing repeats that one, by design."""
    node = _result_only_node("deadman_no_repeat_due")
    harness = _ResultOnlyHarness(node, "deadman_no_repeat_due")
    try:
        harness.arm_pub.publish(_status(GoalStatus.STATUS_EXECUTING))
        harness.announce(1, bound_s=50.0, step=step)
        harness.idle(0.4 * silence_s)
        if not step:
            harness.arm_pub.publish(_status(GoalStatus.STATUS_SUCCEEDED))
        harness.idle(2.0 * silence_s)
        assert harness.estop == []
    finally:
        harness.close()


def test_a_repeat_after_the_goals_end_opens_nothing(ros_context: None, silence_s: float) -> None:
    node = _result_only_node("deadman_late_repeat")
    harness = _ResultOnlyHarness(node, "deadman_late_repeat")
    try:
        msg = harness.announce(1, bound_s=50.0)
        harness.arm_pub.publish(_status(GoalStatus.STATUS_EXECUTING))
        harness.repeat(msg, 0.3)
        harness.arm_pub.publish(_status(GoalStatus.STATUS_SUCCEEDED))
        harness.idle(0.2)
        harness.repeat(msg, 0.3)
        assert not node.watches_a_running_goal()
        harness.idle(2.0 * silence_s)
        assert harness.estop == []
    finally:
        harness.close()


def test_a_status_from_before_the_goal_that_arrives_after_its_start_hides_nothing(
    ros_context: None, silence_s: float
) -> None:
    """CodeRabbit on #926: when it arrived says nothing about when it was sent."""
    node = _result_only_node("deadman_status_overtaken")
    harness = _ResultOnlyHarness(node, "deadman_status_overtaken")
    try:
        harness.arm_pub.publish(_status(GoalStatus.STATUS_SUCCEEDED, ids=(7,)))
        harness.idle(0.2)
        msg = harness.announce(1, bound_s=50.0, started_s_ago=2.0)
        assert node.watches_a_running_goal()
        harness.repeat(msg, 1.5 * silence_s)
        assert harness.estop == []
        harness.idle(1.5 * silence_s)
        operations = [json.loads(f.evidence_json)["operation"] for f in harness.failures]
        assert operations == ["result_only_runner_silent"]
    finally:
        harness.close()


def test_a_goal_that_looks_long_over_is_watched_from_its_first_repeat_until_it_ends(
    ros_context: None, silence_s: float
) -> None:
    """Only a runner that still waits for the goal repeats it. The kept sample of one that is over
    can come twice too, on a reconnect, but not within the limit."""
    node = _result_only_node("deadman_old_but_repeated", max_s=1800.0)
    harness = _ResultOnlyHarness(node, "deadman_old_but_repeated")
    try:
        harness.arm_pub.publish(_status())
        harness.idle(0.2)
        msg = harness.announce(1, bound_s=1500.0, started_s_ago=1000.0)
        harness.idle(1.2 * silence_s)
        harness.repeat(msg, 0.05)
        assert not node.watches_a_running_goal(), "the kept sample, sent again"
        harness.repeat(msg, 0.3)
        assert node.watches_a_running_goal()
        harness.arm_pub.publish(_status(GoalStatus.STATUS_SUCCEEDED))
        harness.idle(0.2)
        harness.repeat(msg, 0.3)
        assert not node.watches_a_running_goal(), "a late repeat of an ended goal"
        harness.idle(1.5 * silence_s)
        assert harness.estop == []
    finally:
        harness.close()


def test_a_goal_once_listed_as_ended_is_not_watched_for_a_late_announcement(
    ros_context: None, silence_s: float
) -> None:
    """Also when that is the first this node hears of it, and a newer status no longer lists it."""
    node = _result_only_node("deadman_ended_unseen")
    harness = _ResultOnlyHarness(node, "deadman_ended_unseen")
    try:
        harness.arm_pub.publish(_status(GoalStatus.STATUS_ABORTED))
        harness.idle(0.2)
        harness.arm_pub.publish(_status())  # a new runner's
        harness.idle(0.2)
        msg = harness.announce(1, bound_s=50.0, started_s_ago=1.0)
        harness.repeat(msg, 0.3)
        assert not node.watches_a_running_goal()
        harness.idle(1.5 * silence_s)
        assert harness.estop == []
    finally:
        harness.close()


def test_the_deadmans_own_pause_is_not_the_runners_silence(
    ros_context: None, silence_s: float
) -> None:
    """A frozen deadman finds the repeats of that time in its queue, after its overdue timer."""
    node = _result_only_node("deadman_own_pause")
    harness = _ResultOnlyHarness(node, "deadman_own_pause")
    try:
        msg = harness.announce(1, bound_s=50.0)
        harness.arm_pub.publish(_status(GoalStatus.STATUS_EXECUTING))
        harness.repeat(msg, 0.3)
        time.sleep(3.0 * silence_s)
        harness.repeat(msg, 0.3)
        assert harness.estop == []
    finally:
        harness.close()


def test_an_ignored_announcement_stays_ignored_when_repeated(ros_context: None) -> None:
    """It names a start in the future: its goal keeps the first-chunk window, also once that
    moment has come."""
    node = _result_only_node("deadman_ignored_repeat", first_chunk_s=0.8)
    harness = _ResultOnlyHarness(node, "deadman_ignored_repeat")
    try:
        msg = harness.announce(1, bound_s=50.0, started_s_ago=-0.4)
        harness.arm_pub.publish(_status(GoalStatus.STATUS_EXECUTING))
        harness.repeat(msg, 1.5)
        assert _spin_until(harness.executor, lambda: bool(_timeout_failures(harness.failures)))
        evidence = json.loads(_timeout_failures(harness.failures)[0].evidence_json)
        assert evidence["operation"] == "first_chunk"
    finally:
        harness.close()


@pytest.mark.wall_clock
def test_a_chunk_before_the_drive_does_not_shrink_a_result_only_window(
    ros_context: None,
) -> None:
    """A starting-pose move publishes chunks first; the drive then publishes none.

    The announced window still governs, not the 0.1 s safe_action deadline.
    """
    node = _result_only_node("deadman_result_only_chunk")
    harness = _ResultOnlyHarness(node, "deadman_result_only_chunk")
    try:
        harness.announce(1, bound_s=1.5)
        harness.arm_pub.publish(_status(GoalStatus.STATUS_EXECUTING))
        harness.stream(0.2)  # the starting-pose move
        harness.idle(0.6)  # six safe_action deadlines of driving, no chunks
        assert harness.estop == [], "a stray chunk put a result-only goal on the chunk deadline"
    finally:
        harness.close()


@pytest.mark.wall_clock
def test_a_planning_step_is_bounded_by_its_plan_then_the_stream_deadline_applies_again(
    ros_context: None,
) -> None:
    """openral-pro#109: the runner's MoveIt plan publishes nothing until it returns; past the
    8 s stream deadline on a loaded host the deadman e-stopped a healthy runner. Announced
    with ``ends_at_next_chunk``, the plan is bounded by its own deadline, and the goal's
    next chunk puts it back on the stream deadline."""
    node = _result_only_node("deadman_plan_step", grace_s=0.2)
    harness = _ResultOnlyHarness(node, "deadman_plan_step")
    try:
        harness.arm_pub.publish(_status(GoalStatus.STATUS_EXECUTING))
        harness.stream(0.3)  # the policy's chunks
        harness.announce(1, bound_s=1.5, step=True)  # the goal-end move home plans
        harness.idle(0.6)  # six stream deadlines of planning
        assert harness.estop == [], "braked a runner waiting on its MoveIt plan"
        harness.stream(0.2)  # the replay streams: the plan's window is over
        assert _spin_until(harness.executor, lambda: len(harness.estop) >= 1, timeout_s=1.0), (
            "a stream that stopped after the plan was not braked at the stream deadline"
        )
    finally:
        harness.close()


@pytest.mark.wall_clock
def test_a_chunk_already_in_flight_does_not_end_a_planning_step(ros_context: None) -> None:
    """Review of #798: the replay's last chunk reaches the deadman through the kernel, after
    the runner's own announcement; it must not end the step window it was sent before."""
    node = _result_only_node("deadman_plan_inflight", grace_s=0.2)
    harness = _ResultOnlyHarness(node, "deadman_plan_inflight")
    try:
        harness.arm_pub.publish(_status(GoalStatus.STATUS_EXECUTING))
        harness.stream(0.3)
        harness.announce(1, bound_s=1.5, step=True)
        harness.stream(0.05)  # the chunk that was already on its way
        harness.idle(0.6)  # planning
        assert harness.estop == [], "an in-flight chunk ended the planning step's window"
    finally:
        harness.close()


@pytest.mark.wall_clock
def test_a_planning_step_that_never_returns_is_still_braked(ros_context: None) -> None:
    """A plan that hangs (or a runner that dies in it) is braked at its bound plus grace."""
    node = _result_only_node("deadman_plan_hang", grace_s=0.2)
    harness = _ResultOnlyHarness(node, "deadman_plan_hang")
    try:
        harness.arm_pub.publish(_status(GoalStatus.STATUS_EXECUTING))
        harness.stream(0.3)
        harness.announce(1, bound_s=0.5, step=True)
        assert _spin_until(harness.executor, lambda: len(harness.estop) >= 1, timeout_s=3.0)
        assert _spin_until(harness.executor, lambda: bool(_timeout_failures(harness.failures)))
        trigger = _timeout_failures(harness.failures)[0]
        assert json.loads(trigger.evidence_json)["operation"] == "result_only_goal"
    finally:
        harness.close()


def test_a_goal_queued_behind_a_result_only_goal_gets_its_own_first_chunk_window(
    ros_context: None,
) -> None:
    """Goal 2 waits while goal 1 (Nav2) drives; its window starts when goal 1 ends."""
    node = _result_only_node("deadman_result_only_queue", first_chunk_s=0.5)
    harness = _ResultOnlyHarness(node, "deadman_result_only_queue")
    try:
        harness.announce(1, bound_s=5.0)
        harness.arm_pub.publish(
            _status(GoalStatus.STATUS_EXECUTING, GoalStatus.STATUS_ACCEPTED, ids=(1, 2))
        )
        harness.idle(0.8)  # goal 2 queued past its first-chunk window
        assert harness.estop == []
        harness.arm_pub.publish(
            _status(GoalStatus.STATUS_SUCCEEDED, GoalStatus.STATUS_EXECUTING, ids=(1, 2))
        )
        harness.idle(0.3)
        assert harness.estop == [], "the queued goal was braked the moment goal 1 ended"
        assert _spin_until(harness.executor, lambda: len(harness.estop) >= 1, timeout_s=3.0)
        assert _spin_until(harness.executor, lambda: bool(_timeout_failures(harness.failures)))
        evidence = json.loads(_timeout_failures(harness.failures)[0].evidence_json)
        assert evidence["operation"] == "first_chunk"
    finally:
        harness.close()


def test_a_replayed_announcement_does_not_restart_the_window(ros_context: None) -> None:
    """A watchdog that (re)joins late counts from the goal's own start, not from receipt."""
    node = _result_only_node("deadman_result_only_replay")
    harness = _ResultOnlyHarness(node, "deadman_result_only_replay")
    try:
        harness.announce(1, bound_s=1.0, started_s_ago=5.0)  # long past bound + grace
        harness.arm_pub.publish(_status(GoalStatus.STATUS_EXECUTING))
        assert _spin_until(harness.executor, lambda: len(harness.estop) >= 1, timeout_s=0.4), (
            "a late-joining watchdog started a fresh window for a goal already past its bound"
        )
    finally:
        harness.close()


def test_an_announcement_for_another_goal_relaxes_nothing(ros_context: None) -> None:
    """Only the goal the runner named gets the result-only window."""
    node = _result_only_node("deadman_result_only_other")
    harness = _ResultOnlyHarness(node, "deadman_result_only_other")
    try:
        harness.announce(1, bound_s=30.0)  # goal 1, not the live goal 2
        harness.arm_pub.publish(_status(GoalStatus.STATUS_EXECUTING, ids=(2,)))
        assert _spin_until(harness.executor, lambda: len(harness.estop) >= 1, timeout_s=2.0), (
            "the first-chunk window did not apply to the un-announced goal"
        )
        assert _spin_until(harness.executor, lambda: bool(_timeout_failures(harness.failures)))
        evidence = json.loads(_timeout_failures(harness.failures)[0].evidence_json)
        assert evidence["operation"] == "first_chunk"
    finally:
        harness.close()


@pytest.mark.wall_clock
@pytest.mark.parametrize("bound_s", [100.0, 0.0, float("nan")], ids=["capped", "zero", "nan"])
def test_a_result_only_window_is_capped_and_a_bad_bound_is_ignored(
    ros_context: None, bound_s: float
) -> None:
    """``result_only_max_s`` caps an announced bound; a zero/NaN bound keeps first-chunk."""
    import math

    node = _result_only_node("deadman_result_only_cap", first_chunk_s=0.5, max_s=1.2)
    harness = _ResultOnlyHarness(node, "deadman_result_only_cap")
    try:
        harness.announce(1, bound_s=bound_s)
        start = time.monotonic()
        harness.arm_pub.publish(_status(GoalStatus.STATUS_EXECUTING))
        assert _spin_until(harness.executor, lambda: len(harness.estop) >= 1, timeout_s=3.0)
        elapsed = time.monotonic() - start
        assert _spin_until(harness.executor, lambda: bool(_timeout_failures(harness.failures)))
        evidence = json.loads(_timeout_failures(harness.failures)[0].evidence_json)
        if bound_s > 0.0 and math.isfinite(bound_s):
            assert evidence["operation"] == "result_only_goal"
            assert 0.8 < elapsed < 2.5, f"cap not applied: fired after {elapsed:.2f} s"
        else:
            assert evidence["operation"] == "first_chunk"
    finally:
        harness.close()


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("result_only_grace_s", float("inf")),
        ("result_only_max_s", float("nan")),
        ("result_only_max_s", 0.0),
    ],
)
def test_a_bad_result_only_parameter_fails_configure(
    ros_context: None, name: str, value: float
) -> None:
    """A NaN cap or an infinite grace would disable the bound or crash the node."""
    from rclpy.parameter import Parameter

    node = _result_only_node("deadman_result_only_bad_param")
    node.set_parameters([Parameter(name, Parameter.Type.DOUBLE, value)])
    try:
        assert node.trigger_configure() == TransitionCallbackReturn.FAILURE
    finally:
        node.destroy_node()


# ── The policy's own first chunk after the runner's in-goal home move (openral-pro#109) ──
#
# The runner moves the arms home with MoveIt inside the goal, before the policy starts: those
# chunks were the goal's first, so the policy's own load and first inference was judged by the
# 0.2 s / 8 s stream deadline, not the first-chunk budget (v5B: e-stop at 8.1 s, nothing
# touching). The runner now says so with feedback state "warming"; the watchdog reopens the
# first-chunk window once per goal on it.

_ARM_FEEDBACK_TOPIC = "/openral/execute_rskill/_action/feedback"


def _warming(goal: int = 1, state: str = "warming") -> Any:
    from openral_msgs.action import ExecuteRskill

    msg = ExecuteRskill.Impl.FeedbackMessage()
    msg.goal_id.uuid = list(goal.to_bytes(16, "big"))
    msg.feedback.state = state
    return msg


def _feedback_pub(harness: _Harness) -> Any:
    from openral_msgs.action import ExecuteRskill

    pub = harness.helper.create_publisher(
        ExecuteRskill.Impl.FeedbackMessage,
        _ARM_FEEDBACK_TOPIC,
        QoSProfile(depth=10, reliability=QoSReliabilityPolicy.BEST_EFFORT),
    )
    return pub


@pytest.mark.wall_clock
def test_a_warming_policy_after_the_home_move_gets_the_first_chunk_budget(
    ros_context: None,
) -> None:
    harness = _Harness(_gated_node("deadman_warming", first_chunk_deadline_s=5.0), "dm_warm")
    feedback = _feedback_pub(harness)
    try:
        harness.activate()
        assert _spin_until(harness.executor, lambda: feedback.get_subscription_count() > 0)
        harness.arm_pub.publish(_status(GoalStatus.STATUS_EXECUTING))
        harness.stream(0.3)  # the home move's chunks
        feedback.publish(_warming())
        harness.idle(0.6)  # six stream deadlines of policy warm-up
        assert harness.estop == [], "braked a policy warming up after the home move"
        harness.stream(0.2)  # the policy's first chunks
        assert _timeout_failures(harness.failures) == []
        # Its stream deadline applies again once it streams.
        assert _spin_until(harness.executor, lambda: len(harness.estop) >= 1)
    finally:
        harness.close()


@pytest.mark.wall_clock
def test_warming_reopens_the_window_once_per_goal_and_only_for_a_live_goal(
    ros_context: None,
) -> None:
    harness = _Harness(_gated_node("deadman_warm_once", first_chunk_deadline_s=5.0), "dm_once")
    feedback = _feedback_pub(harness)
    try:
        harness.activate()
        assert _spin_until(harness.executor, lambda: feedback.get_subscription_count() > 0)
        harness.arm_pub.publish(_status(GoalStatus.STATUS_EXECUTING))
        harness.stream(0.3)
        feedback.publish(_warming(goal=7))  # another goal: relaxes nothing
        harness.idle(0.05)
        assert _spin_until(harness.executor, lambda: len(harness.estop) >= 1)
    finally:
        harness.close()
    harness = _Harness(_gated_node("deadman_warm_twice", first_chunk_deadline_s=5.0), "dm_twice")
    feedback = _feedback_pub(harness)
    try:
        harness.activate()
        assert _spin_until(harness.executor, lambda: feedback.get_subscription_count() > 0)
        harness.arm_pub.publish(_status(GoalStatus.STATUS_EXECUTING))
        harness.stream(0.3)
        feedback.publish(_warming())
        harness.idle(0.6)  # the reopened window: no stream deadline, past the in-flight band
        assert harness.estop == [], "the first warming did not reopen the window"
        harness.stream(0.2)  # the policy's first chunks
        feedback.publish(_warming())  # a second warming in the same goal: not again
        harness.idle(0.05)
        assert _spin_until(harness.executor, lambda: len(harness.estop) >= 1)
    finally:
        harness.close()


def _step_wall_clock(monkeypatch: pytest.MonkeyPatch, seconds: float) -> None:
    """Move the host's wall clock as an NTP correction or a manual set would."""
    real_ns = time.time_ns
    monkeypatch.setattr(time, "time_ns", lambda: real_ns() + int(seconds * 1e9))


@pytest.mark.wall_clock
def test_a_backward_clock_step_does_not_blind_the_deadman(
    ros_context: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The stream dies as the host clock is set back an hour: the brake is still on time."""
    harness = _Harness(_gated_node("deadman_clock_back"), "deadman_clock_back")
    try:
        harness.activate()
        harness.arm_pub.publish(_status(GoalStatus.STATUS_EXECUTING))
        assert _spin_until(harness.executor, lambda: harness.node._window_open)
        for _ in range(100):
            if harness.node._chunk_seen_in_window:
                break
            harness.stream(0.02)
        assert harness.node._chunk_seen_in_window
        assert harness.estop == []
        _step_wall_clock(monkeypatch, -3600.0)
        assert _spin_until(harness.executor, lambda: len(harness.estop) >= 1)
    finally:
        harness.close()


def test_a_backward_clock_step_does_not_extend_an_announced_window(
    ros_context: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    harness = _ResultOnlyHarness(
        _result_only_node("deadman_clock_result_only"), "deadman_clock_result_only"
    )
    try:
        harness.announce(1, 0.3)
        harness.arm_pub.publish(_status(GoalStatus.STATUS_EXECUTING, ids=(1,)))
        assert _spin_until(harness.executor, lambda: harness.node._window_open)
        _step_wall_clock(monkeypatch, -3600.0)
        assert _spin_until(harness.executor, lambda: len(harness.estop) >= 1)
    finally:
        harness.close()


def test_a_forward_clock_step_is_not_a_lost_stream(
    ros_context: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    harness = _Harness(
        _gated_node("deadman_clock_forward", first_chunk_deadline_s=30.0), "deadman_clock_forward"
    )
    try:
        harness.activate()
        harness.arm_pub.publish(_status(GoalStatus.STATUS_EXECUTING))
        assert _spin_until(harness.executor, lambda: harness.node._window_open)
        _step_wall_clock(monkeypatch, 3600.0)
        harness.idle(0.3)
        assert harness.estop == []
    finally:
        harness.close()


def _with_stop_sources(node: Any, names: str) -> Any:
    from rclpy.parameter import Parameter

    node.set_parameters([Parameter("stop_sources", Parameter.Type.STRING, names)])
    return node


def _source_gone_evidence(harness: _Harness) -> TimeoutEvidence:
    """As the recorder and the reasoner read it: the schema must take it."""
    assert _spin_until(harness.executor, lambda: bool(_timeout_failures(harness.failures)))
    evidence = TimeoutEvidence.model_validate_json(
        _timeout_failures(harness.failures)[0].evidence_json
    )
    assert evidence.operation == "stop_source_gone"
    return evidence


def test_a_stop_source_that_dies_stops_the_robot_and_again_after_a_reset(
    ros_context: None,
) -> None:
    """A press on it would do nothing, also while no goal runs."""
    node = _with_stop_sources(_gated_node("deadman_source_dies"), "a_pendant, never_started")
    harness = _Harness(node, "deadman_source_dies")
    pendant = rclpy.create_node("a_pendant")
    pendant.create_publisher(Empty, "/openral/estop", 10)
    try:
        harness.activate()
        harness.status_pub.publish(_safety_status(harness.helper, latched=False))
        harness.idle(3.5)
        assert harness.estop == [], "a source that is there, or never was, stops nothing"

        pendant.destroy_node()
        assert _spin_until(harness.executor, lambda: bool(harness.estop), timeout_s=10.0)
        assert _source_gone_evidence(harness).elapsed_s > 2.0

        harness.kernel_latches(epoch=1)
        harness.idle(0.5)  # repeats sent before the kernel's answer
        harness.estop.clear()
        harness.idle(1.5)
        assert harness.estop == [], "one stop until the reset"
        harness.status_pub.publish(_safety_status(harness.helper, latched=False, epoch=1))
        assert _spin_until(harness.executor, lambda: bool(harness.estop), timeout_s=10.0)
    finally:
        harness.close()


def test_a_stop_source_that_died_is_still_known_after_a_new_start_of_the_deadman(
    ros_context: None,
) -> None:
    node = _with_stop_sources(_gated_node("deadman_starts_again"), "a_pendant, never_started")
    harness = _Harness(node, "deadman_starts_again")
    pendant = rclpy.create_node("a_pendant")
    pendant.create_publisher(Empty, "/openral/estop", 10)
    try:
        harness.activate()
        harness.idle(2.5)  # it is seen
        node.trigger_deactivate()
        node.trigger_cleanup()
        pendant.destroy_node()
        harness.idle(1.0)
        assert harness.estop == []
        harness.activate()
        assert _spin_until(harness.executor, lambda: bool(harness.estop), timeout_s=10.0)
        _source_gone_evidence(harness)
    finally:
        harness.close()


def test_a_pause_of_the_deadman_is_not_the_time_a_stop_source_is_gone(ros_context: None) -> None:
    """After the pause the source is rediscovered: one look misses it, then it is there again."""
    node = _with_stop_sources(_gated_node("deadman_paused"), "a_slow_pendant")
    harness = _Harness(node, "deadman_paused")
    pendant = rclpy.create_node("a_slow_pendant")
    publisher = pendant.create_publisher(Empty, "/openral/estop", 10)
    try:
        harness.activate()
        harness.idle(2.5)
        pendant.destroy_publisher(publisher)
        time.sleep(3.0)  # nothing of the deadman runs
        harness.idle(1.2)
        pendant.create_publisher(Empty, "/openral/estop", 10)
        harness.idle(3.5)
        assert harness.estop == []
    finally:
        pendant.destroy_node()
        harness.close()


@pytest.mark.parametrize("dies", ["the chunk stream", "a stop source"])
def test_a_ros_clock_that_stands_still_does_not_hold_the_deadman_up(
    ros_context: None, dies: str
) -> None:
    """As a computer clock that time sync sets back: no ROS timer fires until it has caught up."""
    from rclpy.parameter import Parameter

    node = _with_stop_sources(_gated_node("deadman_no_clock"), "a_lost_pendant")
    node.set_parameters([Parameter("use_sim_time", Parameter.Type.BOOL, True)])  # and no /clock
    harness = _Harness(node, "deadman_no_clock")
    pendant = rclpy.create_node("a_lost_pendant")
    pendant.create_publisher(Empty, "/openral/estop", 10)
    try:
        harness.activate()
        if dies == "a stop source":
            harness.idle(2.5)
            assert harness.estop == []
            pendant.destroy_node()
        else:
            harness.arm_pub.publish(_status(GoalStatus.STATUS_EXECUTING))
            assert _spin_until(harness.executor, lambda: node._window_open)
            harness.stream(0.02)
        assert _spin_until(harness.executor, lambda: bool(harness.estop), timeout_s=10.0)
    finally:
        pendant.destroy_node()
        harness.close()


def test_a_dead_stop_source_does_not_hide_an_unconfirmed_cancel(ros_context: None) -> None:
    """The stop names the goal that may still drive; the source's own stop follows the reset."""
    node = _with_stop_sources(_result_only_node("deadman_both"), "a_dead_pendant")
    harness = _ResultOnlyHarness(node, "deadman_both")

    def operations() -> list[str]:
        return [
            json.loads(t.evidence_json)["operation"] for t in _timeout_failures(harness.failures)
        ]

    try:
        msg = harness.announce(1, bound_s=50.0)
        msg.cancel_unconfirmed = True
        node._on_result_only_goal(msg)  # both between two checks
        node.note_source_ended()
        assert _spin_until(harness.executor, lambda: bool(operations()))
        assert operations() == ["cancel_unconfirmed"]
        msg.cancel_unconfirmed = False
        node._on_result_only_goal(msg)
        harness.kernel_latches(epoch=1)
        harness.kernel_releases(epoch=1)
        assert _spin_until(harness.executor, lambda: len(operations()) > 1)
        assert operations()[1:] == ["stop_source_gone"]
    finally:
        harness.close()


def test_the_launchs_word_that_a_stop_source_died_stops_the_robot_at_once(
    ros_context: None,
) -> None:
    """A real SIGUSR1; the dead source is still on the graph, as with DDS for 10 to 20 s."""
    node = _with_stop_sources(_gated_node("deadman_source_word"), "a_dead_pendant")
    harness = _Harness(node, "deadman_source_word")
    dead = rclpy.create_node("a_dead_pendant")
    dead.create_publisher(Empty, "/openral/estop", 10)
    before = signal.signal(signal.SIGUSR1, node.note_source_ended)
    try:
        harness.activate()
        harness.status_pub.publish(_safety_status(harness.helper, latched=False))
        harness.idle(1.0)
        assert harness.estop == []

        os.kill(os.getpid(), signal.SIGUSR1)
        assert _spin_until(harness.executor, lambda: bool(harness.estop), timeout_s=1.0)
        assert _source_gone_evidence(harness).elapsed_s == 0.0

        harness.kernel_latches(epoch=1)
        harness.idle(0.5)  # repeats sent before the kernel's answer
        harness.estop.clear()
        harness.status_pub.publish(_safety_status(harness.helper, latched=False, epoch=1))
        assert _spin_until(harness.executor, lambda: bool(harness.estop)), "a reset frees it"
    finally:
        signal.signal(signal.SIGUSR1, before)
        dead.destroy_node()
        harness.close()


def test_a_silent_kernel_is_reported_again_and_again_and_stops_nothing(
    ros_context: None, monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str]
) -> None:
    from openral_safety_watchdog import deadman_watchdog_node as deadman

    monkeypatch.setattr(deadman, "SAFETY_STATUS_LIVENESS_S", 1.0)
    monkeypatch.setattr(deadman, "KERNEL_SILENT_REPORT_S", 1.0)
    harness = _Harness(_gated_node("deadman_kernel_silent"), "deadman_kernel_silent")
    try:
        harness.activate()
        harness.idle(2.5)
        assert "safety.kernel_silent" not in capfd.readouterr().err, "it may still be starting"
        monkeypatch.setattr(deadman, "_KERNEL_STARTS_S", 1.0)
        harness.idle(2.0)
        assert "safety.kernel_silent" in capfd.readouterr().err, "never heard, long after it"

        harness.status_pub.publish(_safety_status(harness.helper, latched=False))
        harness.idle(5.0)
        said = capfd.readouterr().err
        assert said.count("safety.kernel_silent") >= 2, said
        assert "restart the deploy" in said
        assert harness.estop == []
    finally:
        harness.close()
