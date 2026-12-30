#!/usr/bin/env python3
"""ROS 2 reasoner + supervisor graph spec §5 bullet 4 — deadman_watchdog_node.

Fires ``/openral/estop`` (plus a structured ``FailureTrigger``) when the
``/openral/safe_action`` stream dies while a skill goal is executing. Runs in
its own process, so a crash in the in-band ``openral_safety`` node or the C++
kernel still produces a brake event.

``/openral/safe_action`` is bursty — the runner publishes chunks only while an
``ExecuteRskill`` goal runs — so a free-running deadline would fire on every
idle boot. The node therefore gates on an **execution window** taken from the
runner's own action-status topic (``arm_status_topic``). Three properties make
that the right source, and an advisory "current task" string the wrong one:

* A dead runner cannot close the window. It closes only on a terminal goal
  status, and a process that is gone publishes nothing — so silence inside an
  open window stays evidence of a dead actuation path.
* One writer. The action server owns its own status topic, so no second node
  can close the window on the runner's behalf.
* ``TRANSIENT_LOCAL``, so a watchdog that joins mid-goal inherits the current
  status instead of waiting for the next transition.

Every guard that can *suppress* a fire is bounded: a window that never produces
a first chunk fires at ``first_chunk_deadline_s``, and the post-estop latch is
released when ``/openral/safety_status`` reports recovery.

A goal that publishes no chunks at all, a wrapped result-only rSkill such as Nav2's
``navigate_to_pose``, is announced by the runner on ``/openral/result_only_goal``
(``openral_msgs/ResultOnlyGoal``) with the runner's own wall bound on it. While such a
goal is live, the window is that bound plus ``result_only_grace_s`` (the runner's
goal-accept wait and the cancel of the wrapped goal), counted from the goal's announced
``wall_start`` and never longer than ``result_only_max_s`` (ADR-0127 Decision 5), whether
or not a chunk was seen (a starting-pose move publishes some first). Before, every such
goal longer than ``first_chunk_deadline_s`` was braked. The runner repeats the announcement
while it waits for the wrapped goal; when it dies or hangs, the window fires
``RESULT_ONLY_SILENCE_S`` after the last one it sent, the first announcement included, and at
that bound whatever the runner says. A goal queued behind it gets a fresh first-chunk window
when the result-only goal ends (the runner executes one goal at a time).

It also watches its neighbours (``_look_around``), because the launch cannot send a stop. A stop
source of ``stop_sources`` (a declared pendant, the human forwarder) that was there and is gone
stops the robot, and again after each reset until the deploy is restarted; the launch's SIGUSR1
says so at once when it sees such a process exit (``note_source_ended``). A silent safety kernel
is said at ERROR every ``KERNEL_SILENT_REPORT_S``; no command passes without it.

A signal that ends this node while a goal runs (Ctrl+C, SIGTERM, a closed terminal) sends the
stop as well, and so does a deactivate or shutdown transition: nobody would watch the goal any
more (``watches_a_running_goal``).
"""

from __future__ import annotations

import json
import os
import signal
import sys
import time
from dataclasses import dataclass
from functools import partial
from typing import Any, Final

import rclpy
from openral_core import CONTROL_MODE_TO_UINT8, ControlMode
from openral_core.ros_log_dir import writable_ros_log_dir
from openral_core.ros_signals import hangup_as_terminate, let_callbacks_finish, spin_until_signal
from openral_core.stop_epoch import ENDED_GOAL_LISTED_S
from openral_core.unread_output import never_block_on_output
from rclpy.clock import Clock, ClockType
from rclpy.executors import ExternalShutdownException
from rclpy.lifecycle import LifecycleNode, LifecycleState, TransitionCallbackReturn

from openral_safety_watchdog._param_guard import install_parameter_guard
from openral_safety_watchdog.graph_binding import join_robot_graph
from openral_safety_watchdog.stop_repeater import LastPress, StopRepeater, finish_stop
from openral_safety_watchdog.transition_guard import refuse_unavailable_transitions

__all__ = [
    "DEFAULT_CHECK_PERIOD_S",
    "DEFAULT_FIRST_CHUNK_DEADLINE_S",
    "DEFAULT_RESULT_ONLY_GRACE_S",
    "DEFAULT_RESULT_ONLY_MAX_S",
    "DEFAULT_RESULT_ONLY_TOPIC",
    "DEFAULT_SAFETY_STATUS_TOPIC",
    "DEFAULT_SAFE_ACTION_DEADLINE_S",
    "KERNEL_SILENT_REPORT_S",
    "RESULT_ONLY_SILENCE_S",
    "SAFETY_STATUS_LIVENESS_S",
    "DeadmanWatchdogNode",
    "main",
]

DEFAULT_SAFE_ACTION_DEADLINE_S = 0.2
"""Default deadline (seconds) for a /openral/safe_action to arrive."""

DEFAULT_CHECK_PERIOD_S = 0.05
"""Deadline-check timer period. 50 ms is responsive at a 30 Hz chunk rate."""

DEFAULT_FIRST_CHUNK_DEADLINE_S = 60.0
"""Bound on goal-accepted -> first chunk. Covers a cold VLA load; without a
bound, a runner that dies between accepting a goal and emitting its first
chunk holds the window open forever and is never braked."""

DEFAULT_RESULT_ONLY_TOPIC = "/openral/result_only_goal"
"""Runner -> watchdog: a goal that publishes no chunks and its wall bound (ADR-0127 D5)."""

GOAL_WATCHED_TOPIC = "/openral/result_only_goal_watched"
"""Watchdog -> runner: it watches that goal, and can stop the robot for it."""

DEFAULT_RESULT_ONLY_GRACE_S = 30.0
"""Added to a result-only goal's announced bound: the runner's goal-accept wait (up to 15 s,
not stoppable) and its cancel + confirm of the wrapped goal (up to two 5 s waits) can run
past its budget, plus margin."""

DEFAULT_RESULT_ONLY_MAX_S = 1800.0
"""Hard ceiling on a result-only goal's window, whatever bound the runner announces."""

RESULT_ONLY_SILENCE_S = 5.0
"""A result-only goal is stopped when its runner, which repeats the announcement every 0.5 s while
it waits for the wrapped goal, has been silent this long: it died or hangs, and Nav2 drives on. The
first announcement starts the count, so a runner that never repeats is stopped too."""

KERNEL_SILENT_REPORT_S = 5.0
"""How often a silent safety kernel is reported."""

_KERNEL_STARTS_S = 150.0
"""A safety kernel not heard at all this long after this node was armed is reported as silent.
The launch gives it 120 s for each transition."""

_LOOK_AROUND_S = 1.0
_SOURCE_GONE_S = 2.0
"""A stop source missing from ``/openral/estop`` this long is gone, not just being rediscovered.
DDS itself drops a killed process only when its lease ends (Cyclone 10 s, Fast DDS 20 s)."""

_RUNNER_GONE = (
    ": the runner that would cancel this goal died or hangs, and Nav2 may still drive to it. A "
    "reset does not hold: restart the whole deploy, not only the runner."
)
_NEVER_REPEATED = (
    " The deadman heard only the first announcement of the goal, no repeat: the runner died or "
    "hung at once, or it is older than this deadman and does not repeat. Both must be of one "
    "release."
)

_CANCEL_UNCONFIRMED = (
    ": the server of this goal refused its cancel or has not confirmed that it ended, and may "
    "still drive the robot. A reset does not hold until it has: stop the goal at its own server, "
    "or restart the whole deploy. If the platform drives its own base, this stop does not reach "
    "the base: use the platform's own stop."
)

_OWN_GAP_S = 0.5
"""What one deadline check adds to that silence at most: when this node was itself frozen, the
repeats of that time are still in its queue, and the time was not the runner's."""

_ENDED_MAX_REMEMBERED = 1024
"""Ended goals remembered, the newest. One forgotten could only be stopped for a late repeat."""

_RESULT_ONLY_MAX_TRACKED = 16
#: A chunk received this soon after a "warming" reopen or a planning-step announcement was
#: in flight before it: chunks reach the deadman one hop later (through the kernel) than the
#: runner's own messages, so such a chunk neither ends the step window nor counts as the
#: reopened window's first chunk. The next one does; the window's own bound still applies.
_IN_FLIGHT_CHUNK_S = 0.5
"""Announcements kept at once; older ones (goals never seen live) are dropped first."""

_BODY_TWIST: Final[int] = CONTROL_MODE_TO_UINT8[ControlMode.BODY_TWIST]


@dataclass
class _Announced:
    """A result-only goal's last announcement, and how its runner has repeated it."""

    msg: Any
    silent_s: float | None
    """Seconds since the runner last sent it; ``None`` for a planning step, which has no repeats."""
    repeated: bool = False
    listed: bool = False
    """Whether the action server has listed the goal as running."""
    heard_ns: int = 0
    """When this node last received it, on the monotonic clock."""


DEFAULT_SAFETY_STATUS_TOPIC = "/openral/safety_status"
"""Latched SafetyStatus (ADR-0096) — the recovery signal that releases the
latch this node sets when it observes an estop."""

SAFETY_STATUS_LIVENESS_S = 3.0
"""HZ-0096-1: a SafetyStatus whose ``header.stamp`` is older than this is
UNKNOWN, not safe, and cannot release the latch. Same window the runner
applies (``rskill_runner_node._SAFETY_STATUS_LIVENESS_S``)."""

_MISSED_LATCH_S = 2.0
"""A kernel that still says "not latched" this long after the last ``/openral/estop`` this node
heard was reset while this node could not listen. A stop the kernel has not taken yet is repeated
every 0.2 s, and at 1 Hz a status that says "latched" would have come."""

# Names of the action_msgs/GoalStatus constants meaning "this goal is still
# live". Resolved to values off the generated message class at configure time
# (_live_goal_statuses) rather than hardcoded, so a renumbering upstream cannot
# silently widen or narrow the gate on a safety path.
_LIVE_GOAL_STATUS_NAMES = ("STATUS_ACCEPTED", "STATUS_EXECUTING", "STATUS_CANCELING")


def _live_goal_statuses(status_cls: Any) -> frozenset[int]:
    """The GoalStatus values that mean a goal is still running.

    Args:
        status_cls: The generated ``action_msgs.msg.GoalStatus`` class.

    Returns:
        The numeric values of ACCEPTED / EXECUTING / CANCELING.

    Example:
        >>> class _S:
        ...     STATUS_ACCEPTED = 1
        ...     STATUS_EXECUTING = 2
        ...     STATUS_CANCELING = 3
        >>> sorted(_live_goal_statuses(_S))
        [1, 2, 3]
    """
    return frozenset(getattr(status_cls, name) for name in _LIVE_GOAL_STATUS_NAMES)


class DeadmanWatchdogNode(LifecycleNode):  # type: ignore[misc]  # reason: rclpy untyped
    """Lifecycle node monitoring ``/openral/safe_action`` for liveness.

    Parameters:
        ``safe_action_deadline_s``: Maximum age (seconds) of the newest
            ``/openral/safe_action`` inside an open window before estop fires.
        ``check_period_s``: Internal timer period.
        ``arm_status_topic``: ``action_msgs/GoalStatusArray`` topic carrying the
            runner's goal status. Empty (the default) is **free-running**:
            armed by ``on_activate``, any silence past the deadline fires.
            Non-empty evaluates the deadline only while a goal is live.
        ``first_chunk_deadline_s``: Maximum time an open window may go without
            producing one ``/openral/safe_action`` before estop fires. Gated
            mode only.
        ``result_only_topic``: ``openral_msgs/ResultOnlyGoal`` announcements of goals
            that publish no chunks (gated mode only; empty disables, so every goal keeps
            the first-chunk window).
        ``result_only_grace_s``: Added to an announced bound (default 30 s).
        ``result_only_max_s``: Ceiling on a result-only window (default 1800 s).
        ``safety_status_topic``: Latched ``openral_msgs/SafetyStatus``. The
            post-estop latch is released on the **transition** ``latched=True``
            → ``latched=False`` observed after this node latched — i.e. the
            kernel confirmed the stop and then the operator's reset cleared it.
            A bare ``latched=False`` (the kernel's 1 Hz liveness refresh, or a
            durable sample from before the stop) does not release it, and a
            sample older than ``SAFETY_STATUS_LIVENESS_S`` is ignored as
            unknown. Empty disables re-arming, leaving the node one-shot per
            activation.
        ``stop_sources``: Comma-separated names of the nodes that must stay able to stop the
            robot. One that published on ``/openral/estop`` and is gone fires.

    Every parameter is fixed from the first ``on_configure`` on, including
    after a failed configure or a cleanup (the C++ kernel's guard, issue
    #546); declaring a new parameter still passes. Change one by relaunching.

    Example:
        >>> rclpy.init()
        >>> node = DeadmanWatchdogNode(node_name="deadman_doctest")
        >>> node.get_parameter("arm_status_topic").get_parameter_value().string_value
        ''
        >>> node.destroy_node()
        >>> rclpy.shutdown()
    """

    def __init__(  # noqa: PLR0915  # reason: a flat list of parameters and fields
        self, node_name: str = "openral_deadman_watchdog"
    ) -> None:
        """Declare parameters; resources open at on_configure."""
        super().__init__(node_name)
        # An id-only change_state the current state lacks (a repeated activate) is refused,
        # not raised out of the executor (rclpy would kill this E-stop source).
        refuse_unavailable_transitions(self)
        self.declare_parameter("safe_action_deadline_s", DEFAULT_SAFE_ACTION_DEADLINE_S)
        self.declare_parameter("check_period_s", DEFAULT_CHECK_PERIOD_S)
        self.declare_parameter("arm_status_topic", "")
        self.declare_parameter("first_chunk_deadline_s", DEFAULT_FIRST_CHUNK_DEADLINE_S)
        self.declare_parameter("safety_status_topic", DEFAULT_SAFETY_STATUS_TOPIC)
        self.declare_parameter("result_only_topic", DEFAULT_RESULT_ONLY_TOPIC)
        self.declare_parameter("result_only_grace_s", DEFAULT_RESULT_ONLY_GRACE_S)
        self.declare_parameter("result_only_max_s", DEFAULT_RESULT_ONLY_MAX_S)
        self.declare_parameter("stop_sources", "")
        # Fixed from the first configure on (issue #546, as the kernel): the
        # deadlines are read every tick, so a peer's `ros2 param set` would
        # otherwise widen them on a running node.
        self._params_locked = False
        install_parameter_guard(self, lambda: self._params_locked)

        self._safe_sub: Any = None
        self._feedback_sub: Any = None
        # Monotonic time of the last warming reopen or step announcement (``_IN_FLIGHT_CHUNK_S``).
        self._opened_by_runner_ns = 0
        self._stop: StopRepeater | None = None
        self._failure_pub: Any = None
        self._estop_sub: Any = None
        self._arm_sub: Any = None
        self._status_sub: Any = None
        self._result_only_sub: Any = None
        self._goal_watched_pub: Any = None
        self._timer: Any = None
        self._look_timer: Any = None
        self._stop_sources: tuple[str, ...] = ()
        self._source_ended = False  # the launch saw one exit; true until this process ends
        # Stop source -> the first look that missed it (monotonic), None while it is there; only
        # those seen at least once.
        self._source_missed_ns: dict[str, int | None] = {}
        self._status_heard_ns: int | None = None  # monotonic, of any status
        self._silence_said_ns = 0
        # goal uuid -> (rskill_id, start ns, deadline ns), monotonic, of result-only goals.
        self._result_only: dict[bytes, tuple[str, int, int]] = {}
        self._repeats: dict[bytes, _Announced] = {}  # by goal uuid
        self._status_wall_ns = 0  # wall time of the last goal status, 0: none yet
        # Listed as ended, oldest first. True: its unconfirmed cancel was confirmed.
        self._ended_goal_ids: dict[bytes, bool] = {}
        self._checked_ns = 0  # monotonic time of the last deadline check
        # Announced windows that end at the goal's next chunk (``ends_at_next_chunk``).
        self._result_only_step: set[bytes] = set()
        # goal uuid -> (rskill_id, start ns, monotonic; bound s) of goals whose server may drive on
        # after a cancel. They outlive the runner's goal, and the runner.
        self._cancel_unconfirmed: dict[bytes, tuple[str, int, float]] = {}
        self._result_only_grace_s = DEFAULT_RESULT_ONLY_GRACE_S
        self._result_only_max_s = DEFAULT_RESULT_ONLY_MAX_S

        self._last_safe_ns: int = 0
        self._window_opened_ns: int = 0
        self._armed: bool = False
        self._armed_ns = 0
        self._triggered: bool = False
        self._window_open: bool = False
        self._chunk_seen_in_window: bool = False
        self._live_statuses: frozenset[int] = frozenset()
        # Goal ids currently live. A NEW id appearing re-bases the window even
        # when the array never showed a no-live-goal gap between two goals:
        # the status QoS is KEEP_LAST depth 1, so [A:done] -> [A:done, B:live]
        # can coalesce and the deadman sees live -> live.
        self._live_goal_ids: frozenset[bytes] = frozenset()
        # Goals whose window a "warming" feedback already reopened: once per goal, so the
        # reopen stays bounded by one more first-chunk budget.
        self._warmed_goal_ids: set[bytes] = set()
        # Set once the safety layer has confirmed OUR latch (latched=True seen
        # while triggered). Only then does a latched=False mean "reset".
        self._kernel_latched_seen: bool = False
        self._stop_heard_ns: int = 0
        # The kernel's stop count: the last one heard, and that from before the stop.
        self._stop_epoch: int | None = None
        self._epoch_before_stop: int | None = None

    # -- Lifecycle -----------------------------------------------------------

    def on_configure(self, state: LifecycleState) -> TransitionCallbackReturn:
        """Open subscriptions / publishers; fixes the parameters from here on."""
        del state
        self._params_locked = True
        from openral_msgs.msg import ActionChunk, FailureTrigger
        from rclpy.qos import QoSDurabilityPolicy, QoSProfile, QoSReliabilityPolicy
        from std_msgs.msg import Empty

        from openral_safety_watchdog._qos import estop_qos, failure_qos

        chunk_qos = QoSProfile(
            reliability=QoSReliabilityPolicy.RELIABLE,
            durability=QoSDurabilityPolicy.VOLATILE,
            depth=1,
        )

        self._safe_sub = self.create_subscription(
            ActionChunk, "/openral/safe_action", self._on_safe_action, chunk_qos
        )
        estop = estop_qos()
        self._stop = self._stop or StopRepeater(
            self,
            status_topic=self.get_parameter("safety_status_topic")
            .get_parameter_value()
            .string_value
            or DEFAULT_SAFETY_STATUS_TOPIC,
        )
        self._failure_pub = self.create_publisher(
            FailureTrigger, "/openral/failure/safety", failure_qos()
        )
        # Latch behind an estop from any source so this node never storms the
        # topic behind the kernel. Released by _on_safety_status.
        self._estop_sub = self.create_subscription(
            Empty, "/openral/estop", self._on_external_estop, estop
        )

        arm_status_topic = self.get_parameter("arm_status_topic").get_parameter_value().string_value
        if arm_status_topic:
            from action_msgs.msg import GoalStatus, GoalStatusArray
            from rclpy.qos import qos_profile_action_status_default

            self._live_statuses = _live_goal_statuses(GoalStatus)

            # The action server's own QoS (RELIABLE, TRANSIENT_LOCAL, depth 1).
            # Matching it is what lets a late-joining watchdog inherit the
            # current goal status instead of waiting for the next transition.
            self._arm_sub = self.create_subscription(
                GoalStatusArray,
                arm_status_topic,
                self._on_arm_status,
                qos_profile_action_status_default,
            )
            self.get_logger().info(
                f"safety.deadman_window_gated arm_status_topic={arm_status_topic!r}"
            )
            # The runner's feedback on the same action: state "warming" after its in-goal
            # arms-home move says the policy's own first chunk is still to come
            # (openral-pro#109). Sibling of the status topic, by the action naming rule.
            if arm_status_topic.endswith("/_action/status"):
                from openral_msgs.action import ExecuteRskill

                self._feedback_sub = self.create_subscription(
                    ExecuteRskill.Impl.FeedbackMessage,
                    arm_status_topic.removesuffix("/status") + "/feedback",
                    self._on_arm_feedback,
                    # Action feedback is BEST_EFFORT (CLAUDE.md §2); a lost "warming" only
                    # leaves the stream deadline in force, the conservative side.
                    QoSProfile(depth=10, reliability=QoSReliabilityPolicy.BEST_EFFORT),
                )
            result_only_topic = (
                self.get_parameter("result_only_topic").get_parameter_value().string_value
            )
            if result_only_topic:
                import math

                from action_msgs.msg import GoalInfo
                from openral_msgs.msg import ResultOnlyGoal

                grace_s = (
                    self.get_parameter("result_only_grace_s").get_parameter_value().double_value
                )
                max_s = self.get_parameter("result_only_max_s").get_parameter_value().double_value
                for name, value in (("result_only_grace_s", grace_s), ("result_only_max_s", max_s)):
                    if not math.isfinite(value) or value <= 0.0:
                        self.get_logger().error(
                            f"safety.deadman_bad_param {name}={value!r}: must be finite and > 0"
                        )
                        return TransitionCallbackReturn.FAILURE
                self._result_only_grace_s, self._result_only_max_s = grace_s, max_s

                self._goal_watched_pub = self.create_publisher(
                    GoalInfo,
                    GOAL_WATCHED_TOPIC,
                    QoSProfile(reliability=QoSReliabilityPolicy.RELIABLE, depth=10),
                )
                self._result_only_sub = self.create_subscription(
                    ResultOnlyGoal,
                    result_only_topic,
                    self._on_result_only_goal,
                    QoSProfile(
                        reliability=QoSReliabilityPolicy.RELIABLE,
                        durability=QoSDurabilityPolicy.TRANSIENT_LOCAL,
                        depth=1,
                    ),
                )

        status_topic = self.get_parameter("safety_status_topic").get_parameter_value().string_value
        if status_topic:
            from openral_msgs.msg import SafetyStatus

            status_qos = QoSProfile(
                reliability=QoSReliabilityPolicy.RELIABLE,
                durability=QoSDurabilityPolicy.TRANSIENT_LOCAL,
                depth=1,
            )
            self._status_sub = self.create_subscription(
                SafetyStatus, status_topic, self._on_safety_status, status_qos
            )

        period = self.get_parameter("check_period_s").get_parameter_value().double_value
        # Steady: a computer clock that is set back, or a paused /clock, must not hold a stop up.
        steady = Clock(clock_type=ClockType.STEADY_TIME)
        self._timer = self.create_timer(period, self._check_deadline, clock=steady)
        names = self.get_parameter("stop_sources").get_parameter_value().string_value
        self._stop_sources = tuple(name.strip() for name in names.split(",") if name.strip())
        self._look_timer = self.create_timer(_LOOK_AROUND_S, self._look_around, clock=steady)
        return TransitionCallbackReturn.SUCCESS

    def on_activate(self, state: LifecycleState) -> TransitionCallbackReturn:
        """Arm the deadline check."""
        del state
        now = time.monotonic_ns()
        self._last_safe_ns = now
        self._window_opened_ns = now
        self._armed = True
        self._armed_ns = time.monotonic_ns()
        self._triggered = False
        # Free-running: open from activation. Gated: open only while a goal is live. One
        # can be already: its latched status was delivered while this node was inactive
        # and is not sent again, so the goal gets a first-chunk window from now.
        self._window_open = self._arm_sub is None or bool(self._live_goal_ids)
        self._chunk_seen_in_window = False
        return TransitionCallbackReturn.SUCCESS

    def on_deactivate(self, state: LifecycleState) -> TransitionCallbackReturn:
        """Disarm — deadline checks become no-ops until next activate; a running goal is stopped."""
        del state
        self._disarm()
        return TransitionCallbackReturn.SUCCESS

    def on_cleanup(self, state: LifecycleState) -> TransitionCallbackReturn:
        """Release all resources; the parameters stay fixed.

        Shutdown comes here from the active state too, so a running goal is stopped. A stop the
        kernel has not confirmed keeps its ``StopRepeater``, which goes on without waiting here.
        """
        del state
        self._disarm()
        self._window_open = False
        self._params_locked = True
        if self._timer is not None:
            self._timer.cancel()
            self._timer = None
        if self._look_timer is not None:
            self._look_timer.cancel()
            self._look_timer = None
        # A source seen once stays known: one that is gone stops the robot after a new start too.
        self._source_missed_ns = dict.fromkeys(self._source_missed_ns)
        self._status_heard_ns = None
        self._result_only.clear()
        self._repeats.clear()
        self._result_only_step.clear()
        self._cancel_unconfirmed.clear()
        self._status_wall_ns = 0
        self._ended_goal_ids.clear()
        self._live_goal_ids = frozenset()
        self._warmed_goal_ids.clear()
        for attr in (
            "_safe_sub",
            "_estop_sub",
            "_arm_sub",
            "_status_sub",
            "_result_only_sub",
            "_feedback_sub",
        ):
            sub = getattr(self, attr)
            if sub is not None:
                self.destroy_subscription(sub)
                setattr(self, attr, None)
        if self._stop is not None:
            self._stop = self._stop.after_cleanup()
        for attr in ("_failure_pub", "_goal_watched_pub"):
            if getattr(self, attr) is not None:
                self.destroy_publisher(getattr(self, attr))
                setattr(self, attr, None)
        return TransitionCallbackReturn.SUCCESS

    def on_shutdown(self, state: LifecycleState) -> TransitionCallbackReturn:
        """Force cleanup."""
        return self.on_cleanup(state)

    def watches_a_running_goal(self) -> bool:
        """Whether a goal would go on unwatched if this node ended now.

        True inside an open window (free-running: while active) and while a cancel is
        unconfirmed, unless the kernel has reported the stop behind which this node is latched:
        the robot is stopped then.
        """
        stopped = self._triggered and self._kernel_latched_seen
        open_ = self._window_open or bool(self._cancel_unconfirmed)
        return self._armed and open_ and not stopped

    def last_look(self) -> LastPress | None:
        """For ``finish_stop``: a stop when the process ends during a goal."""
        if not self.watches_a_running_goal():
            return None
        why = (
            "safety.deadman_ended_during_goal: nobody watches the running goal any more; "
            "stopping the robot"
        )
        return LastPress(why, partial(self._evidence_of_the_end, "deadman_ended_during_goal"))

    def _evidence_of_the_end(self, operation: str) -> Any:
        """No deadline was missed: it names the watch that ended and the last chunk's age."""
        age_s = (time.monotonic_ns() - self._last_safe_ns) / 1e9
        deadline = self.get_parameter("safe_action_deadline_s").get_parameter_value()
        return self._evidence(age_s, deadline.double_value, operation)

    def _disarm(self) -> None:
        """Stop watching. A goal that still runs is stopped, repeated until the kernel confirms."""
        if self.watches_a_running_goal():
            assert self._stop is not None and self._failure_pub is not None  # armed: configured
            why = (
                "safety.deadman_disarmed_during_goal: a transition ended the watch over the "
                "running goal; stopping the robot"
            )
            evidence = partial(self._evidence_of_the_end, "deadman_disarmed_during_goal")
            self._stop.stop(LastPress(why, evidence), self._failure_pub)
            self.get_logger().error(why)
        self._armed = False

    # -- Callbacks -----------------------------------------------------------

    def _on_safe_action(self, msg: Any) -> None:
        """Reset the deadline timer on every safe_action of the runner.

        The twist relay's base chunks pass through the kernel too, and go on while the runner
        is dead: a navigation twist that no skill and no runner signed does not count.

        A window announced for one planning step (``ends_at_next_chunk``) ends here: the
        goal streams again, so its stream deadline applies again.
        """
        if msg.control_mode == _BODY_TWIST and not msg.rskill_id and not msg.runner_session_id:
            return
        now = time.monotonic_ns()
        self._last_safe_ns = now
        if now - self._opened_by_runner_ns < int(_IN_FLIGHT_CHUNK_S * 1e9):
            return  # sent before the runner's reopen or announcement: it ends neither
        self._chunk_seen_in_window = True
        for goal in self._result_only_step:
            self._result_only.pop(goal, None)
            self._repeats.pop(goal, None)
        self._result_only_step.clear()

    def _on_arm_feedback(self, msg: Any) -> None:
        """Reopen the first-chunk window once per live goal on feedback state "warming".

        The runner moves the arms home inside the goal before the policy starts; those
        chunks are the window's first, so the policy's own load and first inference was
        judged by the stream deadline (v5B: an e-stop 8.1 s in, nothing touching). Bounded:
        only for a goal that is live and has streamed, at most once per goal, and the
        reopened window is the same ``first_chunk_deadline_s``.
        """
        if msg.feedback.state != "warming":
            return
        goal = bytes(msg.goal_id.uuid)
        if goal not in self._live_goal_ids or goal in self._warmed_goal_ids:
            return
        if not self._chunk_seen_in_window:
            return  # still inside its first-chunk window: nothing to reopen
        self._warmed_goal_ids.add(goal)
        now = time.monotonic_ns()
        self._opened_by_runner_ns = now
        self._last_safe_ns = now
        self._window_opened_ns = now
        self._chunk_seen_in_window = False
        self.get_logger().info("safety.deadman_window_reopened reason=warming")

    def _on_arm_status(self, msg: Any) -> None:
        """Open/close the execution window from the runner's goal status.

        ACCEPTED / EXECUTING / CANCELING mean the actuation path is supposed to
        be producing chunks; every other status is terminal. The window is
        re-based whenever a goal id that was not live before becomes live, so a
        second goal always gets its own first-chunk budget.
        """
        self._status_wall_ns = time.time_ns()
        live_ids = frozenset(
            bytes(entry.goal_info.goal_id.uuid)
            for entry in msg.status_list
            if entry.status in self._live_statuses
        )
        for goal in live_ids & self._repeats.keys():
            self._repeats[goal].listed = True
        # The runner lists an ended goal as ended, for `ENDED_GOAL_LISTED_S`. A running or a younger
        # one that is missing had its runner replaced: nobody waits for it, and Nav2 may still
        # drive to it. So it stays watched, and its silence counts on.
        old_ns = time.monotonic_ns() - int(ENDED_GOAL_LISTED_S * 1e9)
        listed = {bytes(entry.goal_info.goal_id.uuid) for entry in msg.status_list}
        for goal in listed - live_ids:
            # To the end: the newest are kept.
            self._ended_goal_ids[goal] = self._ended_goal_ids.pop(goal, False)
        while len(self._ended_goal_ids) > _ENDED_MAX_REMEMBERED:
            self._ended_goal_ids.pop(next(iter(self._ended_goal_ids)))
        live_ids |= {
            goal
            for goal in self._live_goal_ids - listed
            if goal in self._repeats
            and self._repeats[goal].silent_s is not None
            and (self._repeats[goal].listed or self._result_only[goal][1] > old_ns)
        }
        # After a confirmed cancel, a status that lists the goal as running is an older one.
        self._watch(frozenset(g for g in live_ids if not self._ended_goal_ids.get(g)))

    def _watch(self, live_ids: frozenset[bytes]) -> None:
        """Take ``live_ids`` as the running goals, and open or close the window for them."""
        result_only_ended = False
        for ended in self._live_goal_ids - live_ids:
            result_only_ended |= self._result_only.pop(ended, None) is not None
            self._repeats.pop(ended, None)
            self._result_only_step.discard(ended)
        if live_ids - self._live_goal_ids or (result_only_ended and live_ids):
            # A new goal, or a goal queued behind a result-only goal that just ended
            # (the runner runs one at a time): it gets its own first-chunk window now.
            now = time.monotonic_ns()
            self._last_safe_ns = now
            self._window_opened_ns = now
            self._chunk_seen_in_window = False
        elif not live_ids:
            self._chunk_seen_in_window = False
        self._live_goal_ids = live_ids
        self._warmed_goal_ids &= live_ids
        self._window_open = bool(live_ids)

    def _on_result_only_goal(self, msg: Any) -> None:
        """Watch the goal, and tell the runner so: it starts none that nobody watches.

        Only while active, and not behind a stop whose reset it has not heard: until then it
        sends no other. A goal that is not running for this node gets no answer yet, nor does one
        whose bound or start is unusable. One without a bound (its budget is off) has its
        first-chunk window. An unconfirmed cancel is always held.
        """
        self._take_result_only_goal(msg)
        goal = bytes(msg.goal_uuid)
        bounded = goal in self._result_only or msg.wall_bound_s <= 0.0
        watched = bounded and goal in self._live_goal_ids and not self._triggered
        if self._armed and (watched or goal in self._cancel_unconfirmed):
            self._say_watched(goal)

    def _say_watched(self, goal: bytes) -> None:
        from action_msgs.msg import GoalInfo

        answer = GoalInfo(stamp=self.get_clock().now().to_msg())
        answer.goal_id.uuid = list(goal)
        self._goal_watched_pub.publish(answer)

    def _take_result_only_goal(self, msg: Any) -> None:
        """Record a goal that publishes no chunks, with its deadline.

        The deadline is the goal's announced ``wall_start`` plus its wall bound plus
        ``result_only_grace_s``, capped at ``result_only_max_s`` (a capped bound is logged
        as a warning). A non-positive or non-finite bound, or a start in the future, is
        ignored, so that goal keeps the first-chunk window. The same message again is the
        runner's sign that it still waits for the wrapped goal: it changes no deadline.

        With ``cancel_unconfirmed`` the goal's server may drive on: the robot is stopped, and
        again after every reset, until the same goal comes without it.

        The goal counts as running at once, unless a status has listed it as ended: the two topics
        connect separately, a status from before the goal can arrive after its start, and a runner
        can die in between. The status then says when it ended. The first announcement of a goal
        past its deadline, or older than an ended one is listed, can be of one long over: that one
        counts from its first repeat, which only a runner that still waits for it sends.
        """
        import math

        goal = bytes(msg.goal_uuid)
        if self._note_unconfirmed_cancel(goal, msg):
            return
        if not any(goal) and not msg.rskill_id:  # a runner that was cleaned up has none
            return
        now = time.monotonic_ns()
        if goal in self._repeats and self._repeats[goal].msg == msg:
            announced = self._repeats[goal]
            announced.silent_s = 0.0
            announced.repeated = True
            # Longer after the one before it, it can be the kept sample, sent again on a reconnect.
            waits = now - announced.heard_ns <= int(RESULT_ONLY_SILENCE_S * 1e9)
            announced.heard_ns = now
            if waits:
                self._watch_announced(goal)
            return
        before = self._repeats.get(goal)
        listed = before.listed if before is not None else goal in self._live_goal_ids
        while len(self._repeats) >= _RESULT_ONLY_MAX_TRACKED:
            oldest = next(iter(self._repeats))
            self._result_only_step.discard(oldest)
            self._result_only.pop(oldest, None)
            self._repeats.pop(oldest)
        silent_s = None if msg.ends_at_next_chunk else 0.0
        self._repeats[goal] = _Announced(msg, silent_s, listed=listed, heard_ns=now)
        bound_s = float(msg.wall_bound_s)
        start_ns = int(msg.wall_start.sec) * 1_000_000_000 + int(msg.wall_start.nanosec)
        # The runner's wall start, moved once to this node's monotonic clock.
        age_ns = time.time_ns() - start_ns
        if not math.isfinite(bound_s) or bound_s <= 0.0 or age_ns < 0:
            self.get_logger().warning(
                f"safety.deadman_result_only_ignored rskill={msg.rskill_id!r} "
                f"bound={bound_s!r} wall_start_ns={start_ns}"
            )
            return
        grace_s, max_s = self._result_only_grace_s, self._result_only_max_s
        window_s = min(bound_s + grace_s, max_s)
        if bound_s + grace_s > max_s:
            self.get_logger().warning(
                f"safety.deadman_result_only_capped rskill={msg.rskill_id!r}: the runner's "
                f"bound {bound_s:.1f} s + grace {grace_s:.1f} s exceeds result_only_max_s; "
                f"braking at {max_s:.1f} s"
            )
        started_ns = time.monotonic_ns() - age_ns
        self._result_only[goal] = (
            str(msg.rskill_id),
            started_ns,
            started_ns + int(window_s * 1e9),
        )
        if msg.ends_at_next_chunk:
            self._result_only_step.add(goal)
            self._opened_by_runner_ns = time.monotonic_ns()
        else:
            self._result_only_step.discard(goal)
        self.get_logger().info(
            f"safety.deadman_result_only rskill={msg.rskill_id!r} window_s={window_s:.1f} "
            f"(bound {bound_s:.1f} + grace {grace_s:.1f}, max {max_s:.1f})"
            + (" until its next chunk" if msg.ends_at_next_chunk else "")
        )
        over = time.monotonic_ns() > self._result_only[goal][2]
        # A runner lists a younger goal that has ended, so one that no status lists has not.
        young = age_ns < int(ENDED_GOAL_LISTED_S * 1e9)
        if not over and (young or start_ns > self._status_wall_ns):
            self._watch_announced(goal)

    def _watch_announced(self, goal: bytes) -> None:
        """Watch an announced goal that no status lists yet, unless one has listed it as ended."""
        if (
            goal in self._result_only
            and goal not in self._result_only_step
            and goal not in self._live_goal_ids
            and goal not in self._ended_goal_ids
        ):
            self._watch(self._live_goal_ids | {goal})

    def _note_unconfirmed_cancel(self, goal: bytes, msg: Any) -> bool:
        """Hold a goal whose cancel is unconfirmed, or let it go; ``True`` if ``msg`` did."""
        if not msg.cancel_unconfirmed:
            ended = self._cancel_unconfirmed.pop(goal, None)
            if ended is not None:
                self.get_logger().info(
                    f"safety.deadman_cancel_confirmed rskill={msg.rskill_id!r}: the goal has "
                    "ended; the next reset holds"
                )
                # A runner that was cleaned up sends no status that says so. Its own goal was
                # stopped, and moves nothing after that.
                self._ended_goal_ids[goal] = True  # nor does a late repeat of it open anything
                self._watch(self._live_goal_ids - {goal})
            return ended is not None
        if goal not in self._cancel_unconfirmed:
            start_ns = int(msg.wall_start.sec) * 1_000_000_000 + int(msg.wall_start.nanosec)
            started_ns = time.monotonic_ns() - max(0, time.time_ns() - start_ns)
            bound_s = self._result_only_max_s
            if msg.wall_bound_s > 0.0:
                bound_s = min(float(msg.wall_bound_s), bound_s)
            self._cancel_unconfirmed[goal] = (str(msg.rskill_id), started_ns, bound_s)
        if goal in self._repeats:  # the runner still waits for it
            self._repeats[goal].silent_s = 0.0
            self._repeats[goal].repeated = True
            self._repeats[goal].heard_ns = time.monotonic_ns()
        return True

    def _most_silent(self, goals: list[bytes], now: int) -> tuple[bytes, float]:
        """The goal whose runner has not repeated its announcement for the longest, and that time.

        ``(b"", 0.0)`` when none of them is repeated.
        """
        passed_s = min((now - self._checked_ns) / 1e9, _OWN_GAP_S)
        most, longest = b"", 0.0
        for goal in goals:
            announced = self._repeats[goal]
            if announced.silent_s is not None:
                announced.silent_s += passed_s
                if announced.silent_s > longest:
                    most, longest = goal, announced.silent_s
        return most, longest

    def _latch(self) -> None:
        """Enter the post-estop latch; a fresh cycle needs a fresh kernel confirmation."""
        self._stop_heard_ns = time.monotonic_ns()
        if not self._triggered:
            self._triggered = True
            self._kernel_latched_seen = False
            self._epoch_before_stop = self._stop_epoch

    def _on_external_estop(self, _msg: object) -> None:
        """Latch behind an estop from any source, to avoid double publishes."""
        self._latch()

    def _on_safety_status(self, msg: Any) -> None:
        """Release the latch on the kernel's own latched -> cleared transition.

        Level-triggering on ``latched=False`` alone is wrong: the kernel
        republishes its *current* status at 1 Hz as a liveness refresh, so a
        ``False`` sample can arrive between this node's estop reaching the wire
        and the kernel's own estop callback running, and would release the
        latch before the stop was even registered — one duplicate estop and one
        duplicate FailureTrigger per race. Requiring an observed ``True`` first
        means a release is always the operator's reset, never a refresh.

        A node that was frozen or not connected through the whole stop never gets that ``True``
        (depth 1), and would watch no goal again. A ``False`` with a higher ``stop_epoch`` than
        before the stop proves that the kernel was stopped and reset, or is a new one. Where
        there is none to compare, a ``False`` is enough ``_MISSED_LATCH_S`` after the last stop
        message. Neither counts while this node's own stop is unconfirmed.

        Per HZ-0096-1 a sample older than ``SAFETY_STATUS_LIVENESS_S`` is
        UNKNOWN and is ignored — it can neither confirm nor release.
        """
        from rclpy.time import Time

        self._status_heard_ns = time.monotonic_ns()
        age_s = (self.get_clock().now() - Time.from_msg(msg.header.stamp)).nanoseconds / 1e9
        if age_s > SAFETY_STATUS_LIVENESS_S:
            return
        self._stop_epoch = int(msg.stop_epoch)
        if not self._triggered:
            return
        if msg.latched:
            self._kernel_latched_seen = True
            return
        now = time.monotonic_ns()
        if not self._kernel_latched_seen:
            unconfirmed = self._stop is not None and self._stop.pending
            before = self._epoch_before_stop
            proven = before is not None and self._stop_epoch > before
            quiet = now - self._stop_heard_ns >= int(_MISSED_LATCH_S * 1e9)
            if unconfirmed or not (proven or quiet):
                return
            self.get_logger().warning(
                "safety.deadman_missed_a_stop: the kernel was stopped and reset without this "
                "node hearing it"
            )
        self._triggered = False
        self._kernel_latched_seen = False
        self._last_safe_ns = now
        self._window_opened_ns = now
        self.get_logger().info("safety.deadman_rearmed after /openral/safety_status recovery")

    def note_source_ended(self, *_: object) -> None:
        """SIGUSR1 handler: the launch saw the process of a stop source exit.

        The next deadline check stops the robot. Without it the stop waits until DDS drops the
        dead process (``_look_around``), which stays the net for a source on another computer.
        """
        self._source_ended = True

    def _stop_for_lost_source(self, name: str, gone_s: float = 0.0) -> None:
        self._fire_estop(
            gone_s,
            _SOURCE_GONE_S,
            "stop_source_gone",
            hint=f": the stop source {name!r} died, so a press on it would do nothing. It is "
            "stopped again after a reset; restart the deploy",
        )

    def _look_around(self) -> None:
        """Timer callback: stop when a stop source is gone, report a silent kernel."""
        if not self._armed:
            return
        there = {info.node_name for info in self.get_publishers_info_by_topic("/openral/estop")}
        now = time.monotonic_ns()
        for name in self._stop_sources:
            if name in there:
                self._source_missed_ns[name] = None
            elif name in self._source_missed_ns:
                # From the first look that misses it: a pause of this node itself is not its.
                missed_ns = self._source_missed_ns[name] or now
                self._source_missed_ns[name] = missed_ns
                gone_s = (now - missed_ns) / 1e9
                if gone_s > _SOURCE_GONE_S and not self._triggered:
                    self._stop_for_lost_source(name, gone_s)
        heard, limit_s = self._status_heard_ns, SAFETY_STATUS_LIVENESS_S
        if heard is None:  # it may still be starting, or this node listens to none
            if self._status_sub is None:
                return
            heard, limit_s = self._armed_ns, _KERNEL_STARTS_S
        if now - heard <= int(limit_s * 1e9):
            return
        if now - self._silence_said_ns >= int(KERNEL_SILENT_REPORT_S * 1e9):
            self._silence_said_ns = now
            self.get_logger().error(
                f"safety.kernel_silent silent_s={(now - heard) / 1e9:.0f}: the safety kernel is "
                "gone or hangs. No command passes any more, and nothing restarts it by itself: "
                "restart the deploy"
            )

    def _check_deadline(self) -> None:
        """Timer callback: fire estop if the chunk stream is overdue."""
        now = time.monotonic_ns()
        live = [g for g in self._live_goal_ids if g in self._result_only]
        silent, silent_s = self._most_silent(live, now)
        self._checked_ns = now
        if not self._armed or self._triggered:
            return
        if self._cancel_unconfirmed:
            goal, (rskill_id, start_ns, bound_s) = next(iter(self._cancel_unconfirmed.items()))
            # Not a deadline: how long the goal has run, and the bound it had.
            self._fire_estop(
                (now - start_ns) / 1e9,
                bound_s,
                "cancel_unconfirmed",
                rskill_id=rskill_id,
                hint=_CANCEL_UNCONFIRMED,
            )
            # Should the goal have ended without this node hearing it, the runner says so again.
            self._say_watched(goal)
            return
        if self._source_ended:
            self._stop_for_lost_source(" or ".join(self._stop_sources))
            return
        if not self._window_open:
            return
        if live:
            # A live goal announced as publishing no chunks is bounded by its own
            # announced deadline instead, chunk or no chunk (a starting-pose move
            # publishes some first), and by the silence of a runner that died or hangs.
            rskill_id, start_ns, deadline_ns = min(
                (self._result_only[g] for g in live), key=lambda entry: entry[2]
            )
            if silent_s > RESULT_ONLY_SILENCE_S:
                self._fire_estop(
                    silent_s,
                    RESULT_ONLY_SILENCE_S,
                    "result_only_runner_silent",
                    rskill_id=self._result_only[silent][0],
                    hint=_RUNNER_GONE + ("" if self._repeats[silent].repeated else _NEVER_REPEATED),
                )
            elif now > deadline_ns:
                self._fire_estop(
                    (now - start_ns) / 1e9,
                    (deadline_ns - start_ns) / 1e9,
                    "result_only_goal",
                    rskill_id=rskill_id,
                )
            listed = any(self._repeats[g].listed for g in live)
            if self._triggered or listed or len(live) == len(self._live_goal_ids):
                return
            # No status lists it, and another goal runs: that one's own deadlines apply too.
        if self._arm_sub is not None and not self._chunk_seen_in_window:
            # Bounded: a goal that never produces a first chunk is a dead
            # actuation path once its load budget is spent.
            budget_s: float = (
                self.get_parameter("first_chunk_deadline_s").get_parameter_value().double_value
            )
            age_s = (now - self._window_opened_ns) / 1e9
            if age_s > budget_s:
                self._fire_estop(age_s, budget_s, "first_chunk")
            return
        deadline_s: float = (
            self.get_parameter("safe_action_deadline_s").get_parameter_value().double_value
        )
        age_s = (now - self._last_safe_ns) / 1e9
        if age_s > deadline_s:
            self._fire_estop(age_s, deadline_s, "safe_action")

    def _evidence(
        self, age_s: float, deadline_s: float, operation: str, rskill_id: str = ""
    ) -> Any:
        """The ``FailureTrigger(KIND_TIMEOUT)`` for a stop of this watchdog."""
        from openral_msgs.msg import FailureTrigger

        trigger = FailureTrigger()
        trigger.header.stamp = self.get_clock().now().to_msg()
        trigger.kind = FailureTrigger.KIND_TIMEOUT
        trigger.severity = FailureTrigger.SEVERITY_ABORT
        # Matches openral_core.TimeoutEvidence.
        trigger.evidence_json = json.dumps(
            {
                "kind": "timeout",
                "operation": operation,
                "deadline_s": float(deadline_s),
                "elapsed_s": float(age_s),
            }
        )
        trigger.rskill_id = rskill_id
        trigger.trace_id = ""
        return trigger

    def _fire_estop(
        self,
        age_s: float,
        deadline_s: float,
        operation: str,
        *,
        rskill_id: str = "",
        hint: str = "",
    ) -> None:
        """Stop, repeated until the kernel confirms it, + one FailureTrigger; latch until reset."""
        self._latch()
        assert self._stop is not None and self._failure_pub is not None
        why = f"safety.deadman_fired operation={operation} while ending"
        evidence = partial(self._evidence, age_s, deadline_s, operation, rskill_id)
        self._stop.stop(LastPress(why, evidence), self._failure_pub)
        self.get_logger().error(
            f"safety.deadman_fired operation={operation} "
            f"age_s={age_s:.3f} deadline_s={deadline_s:.3f}{hint}"
        )


def main(args: list[str] | None = None) -> int:
    """Entry point for ``ros2 run openral_safety_watchdog deadman_watchdog_node``."""
    os.environ.update(writable_ros_log_dir())  # a full disk must not keep a stop source away
    never_block_on_output()  # nor may a log line that nobody reads hold up its stop
    hangup_as_terminate()  # a closed terminal: finish the stop, as after SIGTERM
    join_robot_graph()
    # A signal must not cut off the callback that sends a stop, nor a second one the finisher.
    with let_callbacks_finish() as rclpy_handles_signals:
        rclpy.init(args=args)
        rclpy_handles_signals()
        try:
            node = DeadmanWatchdogNode()
            signal.signal(signal.SIGUSR1, node.note_source_ended)
            try:
                spin_until_signal(node)
            except (KeyboardInterrupt, ExternalShutdownException):
                pass  # context already shut down by the SIGINT handler
            finally:
                # The kernel may not have the last stop yet; a running goal gets one now.
                finish_stop(node._stop, args, last_look=node.last_look)
                node.destroy_node()
        finally:
            rclpy.try_shutdown()  # idempotent — no-op if already shut down
    return 0


if __name__ == "__main__":
    sys.exit(main())
