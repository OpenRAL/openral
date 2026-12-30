"""HAL adapter that publishes ``ActionChunk`` on ROS.

`ROSPublishingHAL` satisfies ``openral_hal.protocol.HAL`` but **does
not drive motors directly**:

* ``send_action`` serialises the ``openral_core.Action`` into
  ``openral_msgs/ActionChunk`` and publishes on
  ``/openral/candidate_action`` with RELIABLE / VOLATILE / KL=1 QoS.
* ``read_state`` returns the latest ``JointState`` cached from a
  ``/joint_states`` subscription on a host ``rclpy.lifecycle.LifecycleNode``.
* ``connect`` / ``disconnect`` open / close that publisher + subscription
  on the host node — the adapter holds no rclpy node of its own (composing
  into the host's executor keeps QoS / lifecycle / shutdown in one place
  per CLAUDE.md §3).

The runner calls ``hal.send_action(action)`` as on any HAL, but the sink is a
ROS topic, behind which sits the safety kernel → ``<robot>_hal_node``.

``trace_id`` is sourced from the active OTel context; ``rskill_id`` /
``rskill_revision`` are set per goal by ``rskill_runner_node`` (an
injected getter avoids tight-coupling).
"""

from __future__ import annotations

import itertools
import threading
import time
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any

import structlog
from openral_core.exceptions import (
    ROSConfigError,
    ROSEStopRequested,
    ROSPerceptionStale,
    ROSRuntimeError,
)
from openral_core.schemas import Action, ControlMode, JointState, RobotDescription
from openral_observability import propagation

from openral_runner.held_joints import HeldJoints

if TYPE_CHECKING:
    from rclpy.lifecycle import LifecycleNode

__all__ = ["ROSPublishingHAL"]

log = structlog.get_logger(__name__)

# How often the action-applied wait re-reads ``safety_abort_getter`` while
# blocked. The wait is also woken by every ``/openral/action_applied``
# message, but a latched safety stop produces silence — nothing to wake on —
# so the poll is what bounds how long a safety abort stays invisible.
_SAFETY_ABORT_POLL_S = 0.05


def _row_major_flatten(rows: list[list[float]] | None) -> list[float]:
    """Flatten a (H, N) action chunk into a row-major flat array.

    Returns an empty list when ``rows`` is ``None`` (the action carries no
    target in this control mode); callers gate on the per-control-mode
    field selection.
    """
    if not rows:
        return []
    return list(itertools.chain.from_iterable(rows))


def _flatten_rows(rows: list[list[float]] | None, horizon: int) -> tuple[list[float], int, int]:
    """Flatten ``list[list[float]]`` rows + return ``(flat, n_dof, horizon)``.

    Slot-dispatch helper for ROSPublishingHAL._action_to_chunk dispatch on
    joint-mode payloads. Raises ``ROSConfigError`` when the
    payload is empty (a joint action with no target is a programming
    error — the slot dispatcher / legacy path always populates it).
    """
    if not rows:
        raise ROSConfigError(
            "ROSPublishingHAL: joint-mode Action has empty payload (rows is None or [])"
        )
    flat = _row_major_flatten(rows)
    n_dof = len(rows[0]) if rows[0] else 0
    return flat, n_dof, int(horizon or len(rows))


def _flatten_tuple_rows(
    rows: Sequence[tuple[float, ...]] | None, horizon: int, *, expected_n: int
) -> tuple[list[float], int, int]:
    """Flatten a sequence of fixed-width float tuples.

    Slot-dispatch helper for cartesian / twist Action payloads. The slot
    dispatcher upstream guarantees each row has exactly ``expected_n``
    components; this check is a runtime guard against future drift.
    """
    if not rows:
        raise ROSConfigError(
            "ROSPublishingHAL: cartesian/twist Action has empty payload (rows is None or [])"
        )
    bad = [(i, len(r)) for i, r in enumerate(rows) if len(r) != expected_n]
    if bad:
        raise ROSConfigError(
            f"ROSPublishingHAL: cartesian/twist rows must have width {expected_n}; "
            f"got rows with widths {bad!r}"
        )
    flat: list[float] = []
    for row in rows:
        flat.extend(float(v) for v in row)
    return flat, expected_n, int(horizon or len(rows))


# Wire-format encoding for `ActionChunk.control_mode` is owned by
# `openral_core.CONTROL_MODE_TO_UINT8` — single source of truth shared
# with the panda_mobile lifecycle node's `_on_safe_action` decoder.
from openral_core import CONTROL_MODE_TO_UINT8 as _CONTROL_MODE_TO_UINT8  # noqa: E402


class ROSPublishingHAL:
    """HAL adapter that publishes ``ActionChunk`` and caches ``/joint_states``.

    Implements the structural ``openral_hal.protocol.HAL`` Protocol
    without inheriting from it (the Protocol is ``runtime_checkable`` —
    any class with the right shape passes).

    Args:
        node: The host ``rclpy.lifecycle.LifecycleNode`` that owns the
            adapter's publisher / subscription. ``connect`` /
            ``disconnect`` are no-ops outside this node's lifecycle.
        description: The ``RobotDescription`` for the robot this
            adapter represents. Surfaced via the ``HAL.description``
            attribute, used for span attributes
            and per-joint limit lookups.
        skill_id_getter: Zero-arg callable returning the in-flight
            skill id (filled into ``ActionChunk.rskill_id``). The
            ``rskill_runner_node`` swaps this per goal.
        skill_revision_getter: Zero-arg callable returning the
            in-flight skill revision (filled into
            ``ActionChunk.rskill_revision``).
        joint_state_topic: Topic to subscribe for cached
            ``read_state()``. Defaults to ``/joint_states``.
        candidate_action_topic: Topic to publish ``ActionChunk`` on.
            Defaults to ``/openral/candidate_action``.
        safety_abort_getter: Zero-arg callable returning a short reason
            string when the **owning node** already knows a safety stop is
            latched, or ``None`` when it is not. The adapter opens no
            safety subscription of its own — the owning node injects the
            fact it already holds (``rskill_runner_node`` passes the newest
            latched ``/openral/safety_status`` — ``drop_reason`` + ``detail``,
            so the reason names the actual fault — OR-ed with its
            ``/openral/estop`` latch), the same injection pattern as
            ``skill_id_getter``. Without it, a latched safety stop is
            indistinguishable from a dead HAL: both stop
            ``/openral/action_applied``, and the adapter reports only the
            apply-timeout (CLAUDE.md §1.4). Must be non-blocking — it is
            called while the adapter's applied-condition lock is held.
        drop_reason_getter: Called with the monotonic time the tick's first slot was
            published and the tick's index; returns the NON-latching kernel drop
            (``/openral/safety_status`` ``DROP_*``, e.g. ``voxel_stale``, ``place_advisory``)
            of that tick as ``(reason, exception type)``, or ``None``. A dropped chunk is
            never applied, and a tick missing one of its slots is never acknowledged, so the
            apply-wait ends at the
            drop instead of running out its timeout (Spark ``bkB_on_rs_08``, 2026-11-02: an
            advisory place refusal stalled the goal 8 s). It raises that type
            (``ROSPerceptionStale`` for a stale kernel input) with the reason appended, so the
            goal's ``failure_kind`` and ``failure_reason`` name the typed cause. A ``None``
            type is a refusal the goal outlives (``payload_world``): the tick is skipped, the
            arm keeps its last accepted command and the skill's next tick is sent. Non-blocking.
        action_applied_timeout_s: Maximum time to wait for the HAL's
            application acknowledgement for an active tick.
        joint_state_staleness_limit_s: Maximum age of the last received
            ``/joint_states`` frame. Defaults to 0.5 seconds.
        hold_unnamed_joints: The robot's HAL maps a joint row by position and cannot hold a
            joint the row leaves unnamed (``HALBase.needs_whole_joint_rows``): complete a
            partial row here, before the kernel (``HeldJoints``). Off, the row is published
            as it is and the HAL holds the joints, or refuses.
    """

    description: RobotDescription

    def __init__(
        self,
        *,
        node: LifecycleNode,
        description: RobotDescription,
        skill_id_getter: Callable[[], str] = lambda: "",
        skill_revision_getter: Callable[[], str] = lambda: "",
        tick_index_getter: Callable[[], int] = lambda: 0,
        runner_session_id: int = 0,
        joint_state_topic: str = "/joint_states",
        candidate_action_topic: str = "/openral/candidate_action",
        action_applied_topic: str = "/openral/action_applied",
        safety_abort_getter: Callable[[], str | None] = lambda: None,
        drop_reason_getter: Callable[[float, int], tuple[str, type[Exception] | None] | None] = (
            lambda _since, _tick: None
        ),
        action_applied_timeout_s: float = 5.0,
        joint_state_staleness_limit_s: float = 0.5,
        hold_unnamed_joints: bool = False,
    ) -> None:
        """Store references; opens no ROS resources until ``connect``."""
        self._node = node
        self.description = description
        self._skill_id_getter = skill_id_getter
        self._skill_revision_getter = skill_revision_getter
        # Stamps every emitted ActionChunk with the current 1-based
        # inference-tick index so a recorder can group a tick's slot chunks.
        self._tick_index_getter = tick_index_getter
        # Stamped on every chunk so a HAL can tell this runner process's ticks
        # from a restarted one's (0 = unknown, the session-less tick-only heuristic).
        if not 0 <= runner_session_id < 2**64:
            raise ROSConfigError("ROSPublishingHAL: runner_session_id must fit in uint64")
        self._runner_session_id = runner_session_id
        self._joint_state_topic = joint_state_topic
        self._candidate_action_topic = candidate_action_topic
        self._action_applied_topic = action_applied_topic
        self._safety_abort_getter = safety_abort_getter
        self._drop_reason_getter = drop_reason_getter
        if action_applied_timeout_s <= 0.0:
            raise ROSConfigError("ROSPublishingHAL: action_applied_timeout_s must be positive")
        if joint_state_staleness_limit_s <= 0.0:
            raise ROSConfigError("ROSPublishingHAL: joint_state_staleness_limit_s must be positive")
        self._action_applied_timeout_s = action_applied_timeout_s
        self._joint_state_staleness_limit_s = joint_state_staleness_limit_s
        self._publisher: Any = None
        self._subscription: Any = None
        self._applied_subscription: Any = None
        self._applied_condition = threading.Condition()
        self._last_applied_tick: int = 0
        self._refused_run: tuple[float, int] | None = None
        self._published_group_tick: int | None = None
        self._published_group_count: int = 0
        self._tick_published_at: float = 0.0  # monotonic, the current tick's first slot
        # Cached JointState; populated on every /joint_states callback.
        # ``read_state`` rejects a missing or stale frame (matches the HAL
        # Protocol's connect-then-read and freshness contract).
        self._last_state: JointState | None = None
        self._last_state_received_s: float = 0.0
        self._connected: bool = False
        self._held = HeldJoints(description) if hold_unnamed_joints else None
        # The tick being sent, for ``HeldJoints.applied``.
        self._sent_actions: list[Action] = []
        self._sent_epoch = 0

    # ── HAL Protocol ─────────────────────────────────────────────────────────

    def connect(self) -> None:
        """Open the publisher on candidate_action + subscriber on joint_states."""
        if self._connected:
            return
        self._last_state = None
        self._last_state_received_s = 0.0
        from openral_msgs.msg import ActionChunk  # type: ignore[import-not-found,unused-ignore]
        from rclpy.event_handler import SubscriptionEventCallbacks
        from rclpy.qos import QoSDurabilityPolicy, QoSProfile, QoSReliabilityPolicy
        from sensor_msgs.msg import JointState as RosJointState
        from std_msgs.msg import UInt64

        # The slot dispatcher publishes N chunks per policy
        # tick (arm CARTESIAN_DELTA + gripper GRIPPER_POSITION, etc.).
        # KEEP_LAST=1 + back-to-back publishes => the kernel's subscriber
        # buffer holds only the most recent and silently drops the
        # earlier per-tick chunks. A four-slot mobile-manipulator tick plus
        # predictive collision work can backlog beyond depth=10; depth=50
        # holds 12 complete ticks while remaining bounded.
        chunk_qos = QoSProfile(
            reliability=QoSReliabilityPolicy.RELIABLE,
            durability=QoSDurabilityPolicy.VOLATILE,
            depth=50,
        )
        state_qos = QoSProfile(
            reliability=QoSReliabilityPolicy.RELIABLE,
            durability=QoSDurabilityPolicy.VOLATILE,
            depth=5,
        )
        try:
            self._publisher = self._node.create_publisher(
                ActionChunk, self._candidate_action_topic, chunk_qos
            )
            self._subscription = self._node.create_subscription(
                RosJointState,
                self._joint_state_topic,
                self._on_joint_state,
                state_qos,
            )
            self._applied_subscription = self._node.create_subscription(
                UInt64,
                self._action_applied_topic,
                self._on_action_applied,
                chunk_qos,
                # The HAL opens this publisher on activate: a change means it went away or
                # came back, and may have dropped the commands this runner remembers.
                event_callbacks=(
                    None
                    if self._held is None
                    else SubscriptionEventCallbacks(
                        matched=lambda _info: self.forget_commands("the HAL joined or left")
                    )
                ),
            )
        except Exception as exc:  # reason: surface as typed error
            raise ROSConfigError(f"ROSPublishingHAL.connect failed: {exc!r}") from exc
        self._connected = True
        log.info(
            "ros_publishing_hal.connected",
            candidate_action_topic=self._candidate_action_topic,
            joint_state_topic=self._joint_state_topic,
        )

    def disconnect(self) -> None:
        """Close the publisher + subscription. Idempotent."""
        if not self._connected:
            return
        if self._subscription is not None:
            self._node.destroy_subscription(self._subscription)
            self._subscription = None
        if self._applied_subscription is not None:
            self._node.destroy_subscription(self._applied_subscription)
            self._applied_subscription = None
        if self._publisher is not None:
            self._node.destroy_publisher(self._publisher)
            self._publisher = None
        self._last_state = None
        self._last_state_received_s = 0.0
        self._connected = False
        self.forget_commands("disconnect")

    def read_state(self) -> JointState:
        """Return the latest cached ``JointState`` from ``/joint_states``."""
        if not self._connected:
            raise ROSRuntimeError("ROSPublishingHAL.read_state called before connect")
        if self._last_state is None:
            raise ROSRuntimeError(
                f"no /joint_states message received yet on {self._joint_state_topic!r}"
            )
        age_s = time.monotonic() - self._last_state_received_s
        if age_s > self._joint_state_staleness_limit_s:
            raise ROSPerceptionStale(
                f"Joint state is {age_s:.3f} s old "
                f"(limit {self._joint_state_staleness_limit_s:g} s)."
            )
        return self._last_state

    def send_action(self, action: Action) -> None:
        """Publish ``ActionChunk`` on ``/openral/candidate_action``.

        Does NOT touch motors — the ``safety_node`` (F5) republishes the
        chunk on ``/openral/safe_action``, which the per-robot HAL
        lifecycle node consumes and forwards to the underlying
        controller.

        With ``hold_unnamed_joints`` a partial joint row is completed first
        (``HeldJoints.complete``), so the kernel judges the row the motors get. A row that
        cannot be completed raises and nothing is published.
        """
        if not self._connected:
            raise ROSRuntimeError("ROSPublishingHAL.send_action called before connect")
        if self._held is not None:
            if self._published_group_tick is None:  # the tick's first (or only) slot
                self._sent_actions = []
                self._sent_epoch = self._held.epoch
            action = self._held.complete(action, self.read_state)
            self._sent_actions.append(action)
        chunk = self._action_to_chunk(action)
        if self._published_group_tick is None:  # the tick's first (or only) slot
            self._tick_published_at = time.monotonic()
        self._publisher.publish(chunk)
        chunk_message: Any = chunk
        applied = self._wait_for_group_applied(action, tick_index=int(chunk_message.tick_index))
        if applied and self._held is not None:
            self._held.applied(self._sent_actions, self._sent_epoch)

    def begin_goal(self) -> None:
        """Reset goal-local partial-group and refusal state."""
        self._refused_run = None
        self._published_group_tick = None
        self._published_group_count = 0
        if self._held is not None:
            self._held.begin_goal()

    def forget_commands(self, reason: str) -> None:
        """The robot may no longer hold what was last commanded (a stop, its release, a jog)."""
        if self._held is not None:
            self._held.forget(reason)

    def _wait_for_group_applied(  # noqa: PLR0912  # reason: one linear wait, each branch a distinct outcome
        self, action: Action, *, tick_index: int | None = None
    ) -> bool:
        """Apply backpressure after publishing every complete action tick.

        Returns:
            Whether the HAL acknowledged the tick this action completes. ``False`` when there
            is no acknowledgement to wait for (no goal, or more slots to come) and when the
            kernel refused the tick but the goal goes on.

        Raises:
            ROSEStopRequested: When ``safety_abort_getter`` reports a
                latched safety stop while this wait is blocked. A latched
                kernel drops the chunk instead of republishing it on
                ``/openral/safe_action``, so ``/openral/action_applied``
                simply goes silent — waiting out the full timeout and
                reporting it as one would bury the safety stop behind a
                generic apply-timeout (CLAUDE.md §1.4).
            ROSPerceptionStale: As soon as the kernel reports it dropped the tick for a stale
                input (``drop_reason_getter``).
            ROSRuntimeError: As soon as the kernel reports any other non-latching drop of
                the tick, or when it is still unapplied at the deadline with no safety stop
                latched and no drop reported.
        """
        group_size = int(action.tick_group_size)
        tick = int(action.tick_index if tick_index is None else tick_index)
        if tick <= 0:
            if group_size > 1:
                raise ROSConfigError(
                    "ROSPublishingHAL: grouped action requires a positive tick_index"
                )
            return False  # no active goal, therefore no tick id to correlate with an ack
        if group_size > 1:
            if self._published_group_tick is None:
                self._published_group_tick = tick
            elif self._published_group_tick != tick:
                raise ROSRuntimeError(
                    "ROSPublishingHAL: started tick "
                    f"{tick} before publishing all {group_size} slots for "
                    f"tick {self._published_group_tick}"
                )
            self._published_group_count += 1
            if self._published_group_count < group_size:
                return False
            if self._published_group_count > group_size:
                raise ROSRuntimeError(
                    f"ROSPublishingHAL: tick {tick} published more than {group_size} slots"
                )
            self._published_group_tick = None
            self._published_group_count = 0
        tick_label = "action group tick" if group_size > 1 else "action tick"
        published_at = self._tick_published_at
        deadline = time.monotonic() + self._action_applied_timeout_s
        with self._applied_condition:
            while self._last_applied_tick < tick:
                safety_reason = self._safety_abort_getter()
                if safety_reason:
                    log.error(
                        "ros_publishing_hal.safety_abort",
                        tick=tick,
                        reason=safety_reason,
                        action_applied_topic=self._action_applied_topic,
                    )
                    raise ROSEStopRequested(
                        f"ROSPublishingHAL: safety stop latched ({safety_reason}) while "
                        f"waiting for {tick_label} {tick} to be applied"
                    )
                dropped = self._drop_reason_getter(published_at, tick)
                if dropped is not None:
                    reason, exc_type = dropped
                    if exc_type is None:
                        log.warning("ros_publishing_hal.tick_refused", tick=tick, reason=reason)
                        if group_size > 1:
                            since = self._refused_run[0] if self._refused_run else published_at
                            self._refused_run = (since, tick)
                        return False
                    raise exc_type(
                        f"ROSPublishingHAL: {tick_label} {tick} was not applied "
                        f"(kernel dropped it: {reason})"
                    )
                remaining = deadline - time.monotonic()
                if remaining <= 0.0:
                    if self._held is not None:  # it may have been applied, its ack lost
                        self._held.applied(self._sent_actions, self._sent_epoch, confirmed=False)
                    raise ROSRuntimeError(
                        f"ROSPublishingHAL: {tick_label} {tick} was not applied within "
                        f"{self._action_applied_timeout_s:g} s: the HAL refused it (its log "
                        "says why) or is not running"
                    )
                self._applied_condition.wait(timeout=min(remaining, _SAFETY_ABORT_POLL_S))
        self._refused_run = None
        return True

    @property
    def refused_run(self) -> tuple[float, int] | None:
        """The slot groups refused in a row up to now: (monotonic start, newest tick).

        ``None`` once a tick is applied, at a goal's start, and for ungrouped actions. Only a
        group can lose one slot and have the rest forwarded: the HAL then waits for the lost
        slot, and a simulated one steps neither the group nor its idle hold.
        """
        return self._refused_run

    def _on_action_applied(self, msg: Any) -> None:  # noqa: ANN401  # reason: ROS message untyped
        tick = int(msg.data)
        with self._applied_condition:
            self._last_applied_tick = max(self._last_applied_tick, tick)
            self._applied_condition.notify_all()

    def estop(self) -> None:
        """Trigger an emergency stop.

        Per CLAUDE.md §5, this raises ``ROSEStopRequested`` so the
        safety supervisor boundary can record + brake. The owning
        lifecycle node also publishes ``std_msgs/Empty`` on
        ``/openral/estop`` (see ``rskill_runner_node.estop``) — defense
        in depth.
        """
        raise ROSEStopRequested("ROSPublishingHAL.estop()")

    # ── Internals ───────────────────────────────────────────────────────────

    def _on_joint_state(self, msg: object) -> None:
        """Cache the latest ``sensor_msgs/JointState`` as a Pydantic snapshot."""
        # Use ``getattr`` to stay decoupled from the rosidl class shape
        # (which carries no py.typed marker).
        name = list(getattr(msg, "name", []) or [])
        position = list(getattr(msg, "position", []) or [])
        velocity = list(getattr(msg, "velocity", []) or [])
        effort = list(getattr(msg, "effort", []) or [])
        state = JointState(
            name=name,
            position=position,
            velocity=velocity,
            effort=effort,
            stamp_ns=time.time_ns(),
        )
        self._last_state_received_s = time.monotonic()
        self._last_state = state

    def _action_to_chunk(self, action: Action) -> object:
        """Serialise the typed ``Action`` into ``openral_msgs/ActionChunk``.

        The wire format is mode-agnostic (``flat`` +
        ``n_dof`` + ``control_mode``); this dispatcher chooses the
        per-mode source field on the Pydantic ``Action`` and
        flattens it into the ActionChunk's ``flat`` array. The HAL
        decodes the flat array per its ``control_mode`` (the
        panda_mobile HAL already does this for JOINT_POSITION +
        BODY_TWIST, CARTESIAN_DELTA, and GRIPPER_POSITION).

        ``n_dof`` carries the per-row width — for cartesian / twist
        modes that's 6, for gripper modes it's 1, for joint modes
        it's the joint count.
        """
        from openral_msgs.msg import ActionChunk

        flat, n_dof, horizon = self._flatten_action_payload(action)

        chunk = ActionChunk()
        # rosidl-generated message classes carry no py.typed marker, so
        # the per-field assignments are duck-typed.
        chunk.control_mode = _CONTROL_MODE_TO_UINT8[action.control_mode]
        chunk.horizon = int(horizon)
        chunk.flat = flat
        chunk.n_dof = int(n_dof) & 0xFF
        chunk.ee_name = action.ee_name or ""
        chunk.frame_id = action.frame_id or ""
        chunk.cartesian_delta_scale = list(action.cartesian_delta_scale or ())
        chunk.confidence = float(action.confidence)
        chunk.rskill_id = self._skill_id_getter()
        chunk.rskill_revision = self._skill_revision_getter()
        chunk.tick_index = int(self._tick_index_getter()) & 0xFFFFFFFF
        chunk.tick_group_size = int(action.tick_group_size) & 0xFFFF
        chunk.runner_session_id = self._runner_session_id
        # ADR-0102 — empty list = "whole-vector action in description.joints
        # order", the pre-0102 meaning that every single-slot skill still has.
        chunk.joint_names = list(action.joint_names or ())
        # trace_id is the join key. Source it from the
        # active OTel span context via the existing W3C helper so the
        # field stays in lock-step with the OTel parent.
        chunk.trace_id = propagation.current_traceparent() or ""
        return chunk

    @staticmethod
    def _flatten_action_payload(  # noqa: PLR0911  # reason: one early return per control-mode payload shape
        action: Action,
    ) -> tuple[list[float], int, int]:
        """Dispatch on ``control_mode`` to extract (flat, n_dof, horizon).

        Centralises the per-mode shape rules so the test
        surface lives next to the serialiser. Raises
        ``ROSConfigError`` for modes without a defined
        serialisation (today: ``CARTESIAN_POSE`` carries a
        ``Pose6D`` not a flat tuple — encode separately when the
        first consumer needs it; ``FOOT_PLACEMENT`` /
        ``DEX_HAND_JOINT`` deferred to humanoid work).
        """
        mode = action.control_mode
        # ── Joint modes (matrix [H, N]) ────────────────────────────
        if mode in (ControlMode.JOINT_POSITION, ControlMode.JOINT_TRAJECTORY):
            return _flatten_rows(action.joint_targets, action.horizon)
        if mode is ControlMode.JOINT_VELOCITY:
            return _flatten_rows(action.joint_velocities, action.horizon)
        if mode is ControlMode.JOINT_TORQUE:
            return _flatten_rows(action.joint_torques, action.horizon)
        # ── Cartesian delta / twist (list of 6-tuples) ─────────────
        if mode is ControlMode.CARTESIAN_DELTA:
            return _flatten_tuple_rows(action.cartesian_delta, action.horizon, expected_n=6)
        if mode is ControlMode.CARTESIAN_TWIST:
            return _flatten_tuple_rows(action.cartesian_twist, action.horizon, expected_n=6)
        # ── Body twist (list of 6-tuples) ──────────────────────────
        if mode is ControlMode.BODY_TWIST:
            return _flatten_tuple_rows(action.body_twist, action.horizon, expected_n=6)
        # ── Gripper (flat list of 1-D commands per horizon step) ───
        if mode in (ControlMode.GRIPPER_BINARY, ControlMode.GRIPPER_POSITION):
            gripper = list(action.gripper or [])
            if not gripper:
                raise ROSConfigError(
                    f"ROSPublishingHAL: {mode.value} action has empty gripper payload"
                )
            horizon = action.horizon or len(gripper)
            return [float(v) for v in gripper], 1, int(horizon)
        # ── Sim-only composite mux flag, 1-D per step ──
        if mode is ControlMode.COMPOSITE_MODE:
            composite = list(action.composite_mode or [])
            if not composite:
                raise ROSConfigError(
                    "ROSPublishingHAL: composite_mode action has empty composite_mode payload"
                )
            horizon = action.horizon or len(composite)
            return [float(v) for v in composite], 1, int(horizon)
        # ── Modes deliberately unsupported on the F1 wire ──────────
        raise ROSConfigError(
            f"ROSPublishingHAL does not serialise {action.control_mode!r} actions yet. "
            "Supported: joint_position, joint_velocity, joint_torque, joint_trajectory, "
            "cartesian_delta, cartesian_twist, body_twist, gripper_binary, "
            "gripper_position, composite_mode. cartesian_pose / foot_placement / "
            "dex_hand_joint are tracked but not yet wired to the typed wire format."
        )
