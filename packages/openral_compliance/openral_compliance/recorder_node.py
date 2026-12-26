#!/usr/bin/env python3
"""Compliance recorder lifecycle node (issue #467).

Turns what the graph already publishes into ``openral_core.ComplianceRecord``s:

* every ``FailureTrigger`` on ``/openral/failure/<source>`` → ``FailureRecord``
  (evidence decoded; an undecodable ``evidence_json`` keeps the record, without evidence);
* each ``/openral/safety_status`` transition into ``latched`` → ``SafetyStopRecord``,
  linked (``parent_record_id``) to the safety failure that explains it. The cause must
  match the latch's ``drop_reason`` and have been sent (``header.stamp``) near the latch and
  since the reset before it, so a late trigger explains its own stop and never a newer one.
  It may arrive before or after the latch: the kernel publishes its trigger first, but the
  e-stop forwarder, pendant and deadman publish ``/openral/estop`` before theirs, a source
  that is ending up to about 5 s (``ESTOP_EXPLAIN_WINDOW_S``), and two topics have no
  order. Another computer's clock is corrected for (``failure_bus.SendTimes``);
* each latch clearing → ``InterventionRecord(estop_reset)`` (#468). The recorder sees every
  reset, whatever path made it; an ``OperatorAction`` on ``/openral/operator_action`` up to
  ``STOP_EXPLAIN_WINDOW_S`` either side says who (channel + pseudonymous actor). A reset
  nobody announced is recorded as ``channel="unknown"``, ``legitimate=None``: MR Annex III
  §1.1.9 asks for evidence of illegitimate interventions too;
* an announced ``param_set`` → ``InterventionRecord(param_set)``; an announced operator
  E-STOP, prompt or skill run (the dashboard's actions, ADR-0129) →
  ``InterventionRecord(override)``, ``diff_ref`` naming the action;
* activate / deactivate (and process shutdown) → ``SessionRecord`` start / end, plus a
  ``SoftwareInventoryRecord`` at every activate.

Only an ACTIVE node records. Records go to the on-robot log (#469) and out as OTLP log
records (``ComplianceEmitter``). The recorder is not on the actuation path; the one thing it
publishes is a stop: when a record cannot be written to the log it publishes
``/openral/estop``, until the kernel confirms it (``StopRepeater``), and a
``FailureTrigger(KIND_CONTROLLER, SEVERITY_ABORT)`` — a machine that
cannot keep its safety evidence does not move (#468, hazard-log entry). It warns while the
log's filesystem is under ``DISK_WARN_FREE_FRACTION`` free.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import sys
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, TypeVar

import rclpy
from openral_core import (
    SITE_ID_ENV,
    Actor,
    ComplianceRecord,
    ControllerEvidence,
    FailureEvidence,
    FailureRecord,
    InterventionRecord,
    SafetyStopRecord,
    SessionRecord,
    SoftwareInventoryRecord,
)
from openral_core.ros_log_dir import writable_ros_log_dir
from openral_core.ros_signals import (
    hangup_as_terminate,
    let_callbacks_finish,
    spin_until_signal,
)
from openral_core.stop_epoch import restarted_between
from openral_msgs.msg import FailureTrigger, OperatorAction, SafetyStatus
from openral_observability import configure_observability
from openral_observability.compliance import ComplianceEmitter, software_inventory
from openral_observability.compliance_log import ComplianceLog
from openral_observability.failure_bus import CLOCK_SLACK_NS, FailureSource, SendTimes, topic_for
from openral_safety_watchdog.stop_repeater import LastPress, StopRepeater, finish_stop
from pydantic import TypeAdapter, ValidationError
from rclpy.clock import Clock, ClockType
from rclpy.executors import ExternalShutdownException
from rclpy.lifecycle import LifecycleNode, LifecycleState, TransitionCallbackReturn

__all__ = [
    "DISK_WARN_FREE_FRACTION",
    "ESTOP_EXPLAIN_WINDOW_S",
    "OPERATOR_ACTION_TOPIC",
    "STOP_EXPLAIN_WINDOW_S",
    "ComplianceRecorderNode",
    "explains",
    "main",
]

_EVIDENCE: TypeAdapter[FailureEvidence] = TypeAdapter(FailureEvidence)
_R = TypeVar("_R", bound=ComplianceRecord)

OPERATOR_ACTION_TOPIC = "/openral/operator_action"
"""Where channels announce who is acting (``openral_msgs/OperatorAction``)."""

DISK_CHECK_PERIOD_S = 30.0
DISK_WARN_FREE_FRACTION = 0.2
"""Below this much free space under the log, the recorder warns (it stops when writes fail)."""

_STATUS_TOPIC = "/openral/safety_status"
_STATUS_DEPTH = 50
"""Every other reader wants only the newest status. The record needs each stop and reset, also those
that came while the recorder waited for the disk."""
_MAX_CLOCK_WARNINGS = 16

_HEX = re.compile(r"[0-9a-f]{64}")

STOP_EXPLAIN_WINDOW_S = 2.0
"""How far apart a latch and the kernel's own failure that explains it may be, either way."""

ESTOP_EXPLAIN_WINDOW_S = 5.0
"""How long after an external stop's latch the trigger of its source may arrive."""

_ESTOP_SENT_BEFORE_S = 10.0
"""How long before that latch it may have been sent: DDS can take seconds to connect the two."""

# The kernel's fail-closed input drops publish KIND_PERCEPTION (#454).
_PERCEPTION_DROPS = frozenset(
    {
        SafetyStatus.DROP_VOXEL_UNAVAILABLE,
        SafetyStatus.DROP_STATE_UNAVAILABLE,
        SafetyStatus.DROP_ATTACHED_UNAVAILABLE,
    }
)


def explains(drop_reason: int, failure_kind: int) -> bool:
    """Whether a safety failure of ``failure_kind`` can be the cause of this latch.

    Example:
        >>> explains(SafetyStatus.KIND_COLLISION, FailureTrigger.KIND_COLLISION)
        True
        >>> explains(SafetyStatus.KIND_COLLISION, FailureTrigger.KIND_HUMAN)
        False
    """
    if drop_reason == SafetyStatus.DROP_EXTERNAL_ESTOP:
        return bool(failure_kind in (FailureTrigger.KIND_HUMAN, FailureTrigger.KIND_TIMEOUT))
    if drop_reason in _PERCEPTION_DROPS:
        return bool(failure_kind == FailureTrigger.KIND_PERCEPTION)
    return bool(
        drop_reason < SafetyStatus.DROP_ENVELOPE_UNCONFIGURED and failure_kind == drop_reason
    )


def _trigger_source(drop_reason: int, cause: FailureRecord | None) -> str:
    """Who stopped the machine: the kernel, unless the cause names a person or the deadman."""
    kind = cause.failure_kind if cause is not None else drop_reason
    if kind == FailureTrigger.KIND_HUMAN:
        return "human"
    if kind == FailureTrigger.KIND_TIMEOUT and drop_reason == SafetyStatus.DROP_EXTERNAL_ESTOP:
        return "deadman"
    return "kernel"


_CHANNELS = frozenset({"local", "remote", "ota", "dashboard", "pendant", "chatops", "cli"})
# Announced operator commands recorded as `override` interventions (ADR-0129 §6).
_OVERRIDE_ACTIONS = frozenset(
    {
        OperatorAction.ACTION_ESTOP,
        OperatorAction.ACTION_PROMPT,
        OperatorAction.ACTION_SKILL_EXECUTE,
        OperatorAction.ACTION_JOG,  # #847: every jog step moves the robot by hand
    }
)


def _channel(label: str) -> str:
    """``InterventionRecord.channel`` for an announced channel label; other labels are remote."""
    return label if label in _CHANNELS else "remote"


def _actor(msg: Any) -> Actor:  # reason: rclpy message
    """The ``Actor`` an ``OperatorAction`` names; a malformed id is dropped, never stored."""
    actor_id = msg.actor_id if len(msg.actor_id) == 64 and _HEX.fullmatch(msg.actor_id) else None
    return Actor(channel_label=msg.channel_label or "unlabelled", actor_id=actor_id)


def _legitimacy(actor: Actor) -> bool | None:
    """``True`` only for an identified operator; an anonymous claim proves nothing (``None``).

    Identified means a pseudonymous id under the deployer's key, which only a channel holding
    that key can produce. Authentication proper (logins) is #36.
    """
    return True if actor.actor_id is not None else None


@dataclass
class _Stop:
    """A latch that waits for its cause. Times are ROS nanoseconds on the kernel's clock."""

    status: Any  # reason: rclpy message
    ts_ns: int  # wall clock, for the record
    latched_ns: int
    since_ns: int  # the reset before it: whatever was sent earlier belongs to an earlier stop
    until_ns: int | None = None  # the reset after it
    timer: Any = None

    @property
    def external(self) -> bool:
        return bool(self.status.drop_reason == SafetyStatus.DROP_EXTERNAL_ESTOP)

    def explained_by(self, failure_kind: int, sent_ns: int) -> bool:
        """Whether a safety failure sent at ``sent_ns`` is the cause of this stop."""
        before_s = _ESTOP_SENT_BEFORE_S if self.external else STOP_EXPLAIN_WINDOW_S
        return (
            explains(self.status.drop_reason, failure_kind)
            and self.since_ns <= sent_ns
            and (self.until_ns is None or sent_ns < self.until_ns)
            and -before_s * 1e9 <= sent_ns - self.latched_ns <= STOP_EXPLAIN_WINDOW_S * 1e9
        )


class ComplianceRecorderNode(LifecycleNode):  # type: ignore[misc]  # reason: rclpy untyped
    """Records failures, safety stops and sessions as compliance records.

    Parameters:
        ``run_mode``: ``"sim"`` or ``"hardware"`` for the ``SessionRecord`` (default ``"sim"``).
    """

    def __init__(self, node_name: str = "openral_compliance_recorder") -> None:
        """Declare parameters; opens no resources until on_configure."""
        super().__init__(node_name)
        from openral_observability import refuse_unavailable_transitions

        # A change_state the current state lacks (a repeated deactivate) is refused,
        # not raised out of the executor (rclpy kills the node on an unknown id).
        refuse_unavailable_transitions(self)
        self.declare_parameter("run_mode", "sim")
        # Real hardware: a recorder that stops recording (deactivated while the graph runs)
        # stops the machine too, the same way a failed log write does.
        self.declare_parameter("stop_when_inactive", False)
        self._emitter: ComplianceEmitter | None = None
        self._log: ComplianceLog | None = None
        self._subs: list[Any] = []
        self._stop: StopRepeater | None = None
        self._failure_pub: Any = None
        self._disk_timer: Any = None
        self._active = False
        self._reset_state()

    def _reset_state(self) -> None:
        # ``None`` until the first status sample: the TRANSIENT_LOCAL topic replays the
        # current latch on every (re)configure, and that latch may already be recorded.
        self._latched: bool | None = None
        self._stop_epoch = 0  # the kernel's newest stop count (0: none heard yet)
        self._drop_reason = int(SafetyStatus.DROP_NONE)  # and its newest reason
        self._recent: deque[tuple[int, FailureRecord]] = deque(maxlen=32)  # (sent_ns, record)
        self._waiting: list[_Stop] = []  # stops whose cause has not arrived, oldest first
        self._last_reset_ns = 0
        self._send_times: SendTimes | None = None
        self._clock_warned: set[tuple[str, str]] = set()  # (topic, who)
        self._session_start_ns: int | None = None
        self._actions: deque[tuple[float, Any]] = deque(maxlen=32)
        # (ts_ns, timer, whether it is certain: else recorded only if somebody announces it)
        self._pending_reset: tuple[int, Any, bool] | None = None
        self._log_failure_stopped = False
        self._write_failed = False
        self._disk_low = False

    def on_configure(self, state: LifecycleState) -> TransitionCallbackReturn:
        """Open the failure-bus and safety-status subscriptions."""
        del state
        from rclpy.qos import QoSDurabilityPolicy, QoSProfile, QoSReliabilityPolicy

        try:
            self._log = ComplianceLog.from_env(writer="recorder")
        except OSError as exc:
            # A recorder that cannot open its log must not come up looking healthy: refuse
            # to configure (on real hardware the launch then ends the graph).
            self.get_logger().error(f"compliance.log_unavailable: {exc}")
            return TransitionCallbackReturn.FAILURE
        self._emitter = ComplianceEmitter(log=self._log, on_log_error=self._on_log_error)
        bus_qos = QoSProfile(
            reliability=QoSReliabilityPolicy.RELIABLE,
            durability=QoSDurabilityPolicy.VOLATILE,
            depth=50,
        )
        status_qos = QoSProfile(
            reliability=QoSReliabilityPolicy.RELIABLE,
            durability=QoSDurabilityPolicy.TRANSIENT_LOCAL,
            depth=_STATUS_DEPTH,
        )
        for source in FailureSource:
            self._subs.append(
                self.create_subscription(
                    FailureTrigger,
                    topic_for(source),
                    lambda msg, info, *, s=source.value: self._on_failure(s, msg, info),
                    bus_qos,
                )
            )
        self._subs.append(
            self.create_subscription(
                SafetyStatus,
                _STATUS_TOPIC,
                self._on_safety_status,
                status_qos,
            )
        )
        estop_qos = QoSProfile(
            reliability=QoSReliabilityPolicy.RELIABLE,
            durability=QoSDurabilityPolicy.VOLATILE,
            depth=10,
        )
        self._subs.append(
            self.create_subscription(
                OperatorAction, OPERATOR_ACTION_TOPIC, self._on_operator_action, estop_qos
            )
        )
        # The one thing the recorder publishes: a stop when it cannot keep the evidence.
        self._stop = self._stop or StopRepeater(self)
        self._send_times = SendTimes(self)
        self._failure_pub = self.create_publisher(
            FailureTrigger, topic_for(FailureSource.SAFETY), bus_qos
        )
        if self._log is not None:
            self._disk_timer = self.create_timer(DISK_CHECK_PERIOD_S, self._check_disk)
        return TransitionCallbackReturn.SUCCESS

    def on_activate(self, state: LifecycleState) -> TransitionCallbackReturn:
        """Open the session and start recording."""
        del state
        self._active = True
        self._session_start_ns = time.time_ns()
        self._emit_session(end_ts_ns=None)
        # What is installed, at every start (MR Annex III §1.1.9): a changed digest between two
        # sessions is the evidence of a software intervention.
        self._record(SoftwareInventoryRecord, components=software_inventory())
        return TransitionCallbackReturn.SUCCESS

    def on_deactivate(self, state: LifecycleState) -> TransitionCallbackReturn:
        """Stop recording and close the session; with ``stop_when_inactive``, stop the machine."""
        del state
        self.close_session()
        if self.get_parameter("stop_when_inactive").get_parameter_value().bool_value:
            self._log_failure_stopped = False
            self._stop_for_lost_evidence("the compliance recorder was deactivated", "inactive")
        return TransitionCallbackReturn.SUCCESS

    def on_cleanup(self, state: LifecycleState) -> TransitionCallbackReturn:
        """Release the subscriptions and forget the latch state."""
        del state
        self.close_session()
        for sub in self._subs:
            self.destroy_subscription(sub)
        self._subs = []
        if self._stop is not None:
            self._stop = self._stop.after_cleanup()
        if self._send_times is not None:
            self._send_times.close()
            self._send_times = None
        if self._failure_pub is not None:
            self.destroy_publisher(self._failure_pub)
            self._failure_pub = None
        if self._disk_timer is not None:
            self.destroy_timer(self._disk_timer)
            self._disk_timer = None
        self._emitter = None
        self._log = None
        self._reset_state()
        return TransitionCallbackReturn.SUCCESS

    def on_shutdown(self, state: LifecycleState) -> TransitionCallbackReturn:
        """Close an open session, then clean up."""
        return self.on_cleanup(state)

    def close_session(self) -> None:
        """Record a stop still waiting for its cause, then the session's end; stop recording.

        Idempotent. ``main`` calls it on SIGINT, where rclpy destroys the node without
        running the shutdown transition.
        """
        for stop in list(self._waiting):
            self._emit_stop(stop, cause=None)
        if self._pending_reset is not None:
            self._emit_reset(action=None)
        if self._active and self._session_start_ns is not None and self._emitter is not None:
            self._emit_session(end_ts_ns=time.time_ns())
        self._active = False
        self._session_start_ns = None

    def _record(self, kind: type[_R], **fields: object) -> _R | None:
        """Emit one record; a record that cannot be built or logged never ends the node.

        An out-of-range ``kind`` / ``severity`` is a producer bug: recording it as some other
        value would be false evidence, and raising out of a callback would end ``rclpy.spin``
        and every later record. A record that went out over OTLP but not into the on-robot log
        is still returned, so it can explain a stop; ``_on_log_error`` stops the machine.
        """
        assert self._emitter is not None
        self._write_failed = False
        try:
            record = self._emitter.emit(kind, **fields)
        except ValidationError as exc:
            self.get_logger().error(
                f"compliance.record_invalid {kind.__name__}: {exc.error_count()} error(s) "
                f"in {sorted(fields)}"
            )
            return None
        if not self._write_failed:
            self._log_failure_stopped = False  # the log writes again
        return record

    def _on_log_error(self, record: ComplianceRecord, error: OSError) -> None:
        """A record went out over OTLP but not into the on-robot log: stop the machine."""
        self._write_failed = True
        self.get_logger().error(
            f"compliance.log_write_failed {record.kind} {record.record_id}: {error}"
        )
        self._stop_for_lost_evidence(str(error))

    def _stop_for_lost_evidence(self, detail: str, state: str = "log_write_failed") -> None:
        """Latch the machine: one that cannot keep its safety evidence does not move.

        Sends ``/openral/estop`` (every latch holder — kernel, HALs, runner — subscribes)
        until the kernel confirms it, and a ``FailureTrigger(KIND_CONTROLLER, SEVERITY_ABORT)``
        saying why. Once per failure episode: the recorder hears its own trigger, fails to log
        that too, and must not loop. A reset while the log still fails is itself unloggable, so
        it latches again.
        """
        if self._log_failure_stopped or self._stop is None or self._failure_pub is None:
            return
        self._log_failure_stopped = True

        def evidence() -> FailureTrigger:
            trigger = FailureTrigger()
            trigger.header.stamp = self.get_clock().now().to_msg()
            trigger.kind = FailureTrigger.KIND_CONTROLLER
            trigger.severity = FailureTrigger.SEVERITY_ABORT
            trigger.evidence_json = ControllerEvidence(
                controller_name=self.get_name(), state=state, detail=detail[:200]
            ).model_dump_json()
            return trigger

        why = f"compliance.estop_published ({state}): {detail[:200]}"
        try:
            self._stop.stop(LastPress(why, evidence), self._failure_pub)
        finally:  # a signal can have closed ROS under us: then ``finish_stop`` sends both
            self.get_logger().error(why)

    def _check_disk(self) -> None:
        """Warn while the log's filesystem is below ``DISK_WARN_FREE_FRACTION`` free."""
        if self._log is None:
            return
        try:
            usage = shutil.disk_usage(self._log.root)
        except OSError as exc:
            # The log's filesystem is gone (unmounted, removed): the evidence cannot be kept,
            # so stop with that cause rather than let the exception end the node.
            self.get_logger().error(f"compliance.log_unavailable: {exc}")
            self._stop_for_lost_evidence(str(exc), "log_unavailable")
            return
        low = usage.free / usage.total < DISK_WARN_FREE_FRACTION
        if low and not self._disk_low:
            self.get_logger().warning(
                f"compliance.disk_low: {usage.free / 2**30:.1f} GiB free under "
                f"{self._log.root}; the machine stops when the log can no longer be written"
            )
        self._disk_low = low

    def _on_operator_action(self, msg: Any) -> None:  # reason: rclpy message
        """An announced operator action: who did the next reset, or a parameter change."""
        if not self._active:
            return
        if msg.action == OperatorAction.ACTION_PARAM_SET:
            self._record(
                InterventionRecord,
                intervention_kind="param_set",
                actor=(actor := _actor(msg)),
                channel=_channel(msg.channel_label),
                legitimate=_legitimacy(actor),
                diff_ref=msg.detail or None,
            )
            return
        if msg.action in _OVERRIDE_ACTIONS:  # an operator stop, prompt or skill run
            self._record(
                InterventionRecord,
                intervention_kind="override",
                actor=(actor := _actor(msg)),
                channel=_channel(msg.channel_label),
                legitimate=_legitimacy(actor),
                diff_ref=f"{msg.action}:{msg.detail}" if msg.detail else msg.action,
            )
            return
        if msg.action != OperatorAction.ACTION_ESTOP_RESET:
            return
        if self._pending_reset is not None:  # the latch cleared first; this says who
            self._emit_reset(action=msg)
        else:
            self._actions.append((time.monotonic(), msg))

    def _after(self, seconds: float, then: Callable[[], None]) -> Any:  # reason: rclpy timer
        """A timer on the steady clock: a wall or sim clock that stops must not hold a record."""
        return self.create_timer(seconds, then, clock=Clock(clock_type=ClockType.STEADY_TIME))

    def _on_latch_cleared(self, *, certain: bool = True) -> None:
        """A latch cleared: a reset happened. Attribute it, or wait briefly for who did it.

        One that is not ``certain`` is recorded only when somebody announced it. Re-arms the
        lost-evidence stop: a reset whose record cannot be written either (the log still fails)
        stops the machine again.
        """
        self._log_failure_stopped = False
        now = time.monotonic()
        action = next(
            (a for seen, a in reversed(self._actions) if now - seen <= STOP_EXPLAIN_WINDOW_S),
            None,
        )
        if self._pending_reset is not None:
            self._emit_reset(action=None)
        timer = None
        if action is None:
            timer = self._after(STOP_EXPLAIN_WINDOW_S, lambda: self._emit_reset(action=None))
        self._pending_reset = (time.time_ns(), timer, certain)
        if action is not None:
            self._actions.clear()
            self._emit_reset(action=action)

    def _emit_reset(self, *, action: Any) -> None:  # reason: rclpy message or None
        """Record the waiting reset; unannounced means unattributed, legitimacy unknown."""
        if self._pending_reset is None:
            return
        ts_ns, timer, certain = self._pending_reset
        self._pending_reset = None
        if timer is not None:
            timer.cancel()
            self.destroy_timer(timer)
        if action is None and not certain:
            return
        actor = _actor(action) if action is not None else Actor(channel_label="unattributed")
        self._record(
            InterventionRecord,
            ts_ns=ts_ns,
            intervention_kind="estop_reset",
            actor=actor,
            channel=_channel(action.channel_label) if action is not None else "unknown",
            legitimate=_legitimacy(actor),
        )

    def _emit_session(self, *, end_ts_ns: int | None) -> None:
        assert self._emitter is not None and self._session_start_ns is not None
        run_mode = self.get_parameter("run_mode").get_parameter_value().string_value
        self._record(
            SessionRecord,
            start_ts_ns=self._session_start_ns,
            end_ts_ns=end_ts_ns,
            run_mode="hardware" if run_mode == "hardware" else "sim",
            site_id=os.environ.get(SITE_ID_ENV) or None,
        )

    def _on_failure(
        self,
        source: str,
        msg: Any,  # reason: rclpy message
        info: dict[str, Any],
    ) -> None:
        """One ``FailureTrigger`` → one ``FailureRecord``; it may explain a waiting latch."""
        if not self._active or self._emitter is None:
            return
        evidence = None
        if msg.evidence_json:
            try:
                evidence = _EVIDENCE.validate_json(msg.evidence_json)
            except ValidationError as exc:
                # Keep the failure; an unreadable evidence payload must not lose the event.
                self.get_logger().warning(
                    f"compliance.evidence_undecodable source={source} kind={msg.kind}: "
                    f"{exc.error_count()} error(s)"
                )
        record = self._record(
            FailureRecord,
            source=source,
            failure_kind=msg.kind,
            severity=msg.severity,
            evidence=evidence,
            rskill_id=msg.rskill_id or None,
            trace_id=msg.trace_id,
        )
        if record is None or source != FailureSource.SAFETY.value:
            return
        sent_ns = self._sent_at(msg, topic_for(FailureSource.SAFETY), info)
        self._recent.append((sent_ns, record))
        for stop in self._waiting:
            if stop.explained_by(record.failure_kind, sent_ns):
                self._emit_stop(stop, cause=record)
                return

    def _sent_at(self, msg: Any, topic: str, info: dict[str, Any]) -> int:  # reason: rclpy
        """When ``msg`` was sent, on this node's clock."""
        assert self._send_times is not None
        sent_ns, ahead_ns = self._send_times.of(msg, info)
        if abs(ahead_ns) > CLOCK_SLACK_NS:
            self._warn_clock(msg, topic, ahead_ns)
        return sent_ns

    def _warn_clock(self, msg: Any, topic: str, ahead_ns: int) -> None:  # reason: rclpy message
        """Say once per sender whose clock differs, and by how much."""
        said = getattr(msg, "evidence_json", "")[:160]
        try:
            who = json.loads(said).get("actor") or said
        except (ValueError, AttributeError):  # cut short, or no evidence
            who = said
        if (topic, who) in self._clock_warned or len(self._clock_warned) >= _MAX_CLOCK_WARNINGS:
            return
        self._clock_warned.add((topic, who))
        nodes = sorted({e.node_name for e in self.get_publishers_info_by_topic(topic)})
        name = f"{topic} ({who or type(msg).__name__})"
        seconds = f"{abs(ahead_ns) / 1e9:.1f} s"
        if ahead_ns > 0:
            what, otherwise = f"{name} comes from a clock {seconds} ahead of this one", ""
        else:
            what = f"{name} came {seconds} late, or from a clock that far behind this one"
            otherwise = (
                " If not, the network was slow, and the record may link this report to the wrong "
                "stop"
            )
        self.get_logger().warning(
            f"compliance.clock_differs: {what}. Sent by one of: "
            f"{', '.join(nodes) or 'nodes that have ended'}. If that node runs on another "
            f"computer, turn on time synchronisation (NTP) there.{otherwise}"
        )

    def _on_safety_status(
        self,
        msg: Any,  # reason: rclpy message
        info: dict[str, Any],
    ) -> None:
        """A transition into ``latched`` is a safety stop; the latch clearing is not.

        A stop count that rose with no latch seen is one too: the stop and its reset both
        happened while this node heard nothing. So is a latch with a higher count and another
        reason than the one before: a kernel keeps its reason until it is reset.
        """
        was_latched, self._latched = self._latched, bool(msg.latched)
        known, self._stop_epoch = self._stop_epoch, int(msg.stop_epoch)
        reason, self._drop_reason = self._drop_reason, int(msg.drop_reason)
        if was_latched is None:
            if msg.latched:
                self.get_logger().info(
                    "compliance.latch_inherited: already latched at configure; not re-recorded"
                )
            return
        missed = not was_latched and 0 < known < msg.stop_epoch
        if not msg.latched and (was_latched or missed):
            self._last_reset_ns = self._sent_at(msg, _STATUS_TOPIC, info)
            for waiting in self._waiting:
                if waiting.until_ns is None:
                    waiting.until_ns = self._last_reset_ns
            if self._active and missed:
                self._on_missed_stop(known, msg)
            elif self._active:
                self._on_latch_cleared()
            return
        if not msg.latched or not self._active:
            return
        if was_latched:
            counted_on = 0 < known < msg.stop_epoch
            if not counted_on or reason == msg.drop_reason:
                return
            if restarted_between(known, int(msg.stop_epoch)):
                return
            self._on_latch_cleared()
        latched_ns = self._sent_at(msg, _STATUS_TOPIC, info)
        # A reset after the latch: the clock was set back meanwhile, and says nothing.
        since_ns = self._last_reset_ns if self._last_reset_ns <= latched_ns else 0
        stop = _Stop(msg, time.time_ns(), latched_ns, since_ns)
        causes = [(ns, r) for ns, r in self._recent if stop.explained_by(r.failure_kind, ns)]
        if causes:
            self._emit_stop(stop, cause=max(causes, key=lambda c: c[0])[1])
            return
        self._waiting.append(stop)
        wait_s = ESTOP_EXPLAIN_WINDOW_S if stop.external else STOP_EXPLAIN_WINDOW_S
        stop.timer = self._after(wait_s, lambda: self._emit_stop(stop, cause=None))

    def _on_missed_stop(self, known: int, msg: Any) -> None:  # reason: rclpy message
        """Record a stop that only the kernel's count shows, and its reset if a person said so.

        A restarted kernel counts on from its clock: that is no latched stop, though there may
        have been one before it. An unannounced reset is not made up.
        """
        restarted = restarted_between(known, int(msg.stop_epoch))
        happened = (
            "the safety kernel restarted or was configured anew, and whether it was stopped "
            "before that is not known"
            if restarted
            else "the machine was stopped and reset while the recorder was cut off"
        )
        detail = (
            f"the kernel's stop count rose from {known} to {msg.stop_epoch} and no stop was heard: "
            f"{happened}; recorded when noticed"
        )
        self.get_logger().warning(f"compliance.missed_a_stop: {detail}")
        # Its own stop may be the one that was reset: if this record fails too, stop again.
        self._log_failure_stopped = False
        self._record(
            SafetyStopRecord,
            trigger_source="kernel",
            detail=detail,
            latched=not restarted,
            rskill_id=msg.rskill_id or None,
        )
        self._on_latch_cleared(certain=False)

    def _emit_stop(self, stop: _Stop, *, cause: FailureRecord | None) -> None:
        """Record a latch, with its cause if one was found."""
        if stop.timer is not None:
            stop.timer.cancel()
            self.destroy_timer(stop.timer)
            stop.timer = None
        if stop in self._waiting:
            self._waiting.remove(stop)
        if self._emitter is None:
            return
        msg = stop.status
        self._record(
            SafetyStopRecord,
            ts_ns=stop.ts_ns,
            trigger_source=_trigger_source(msg.drop_reason, cause),
            drop_reason=msg.drop_reason,
            detail=msg.detail,
            evidence=cause.evidence if cause is not None else None,
            latched=True,
            rskill_id=msg.rskill_id or None,
            trace_id=msg.trace_id,
            parent_record_id=cause.record_id if cause is not None else None,
        )


def main(args: list[str] | None = None) -> int:
    """Entry point for ``ros2 run openral_compliance recorder_node.py``."""
    configure_observability(service_name="openral.compliance")
    os.environ.update(writable_ros_log_dir())  # a full disk must not keep a stop source away
    hangup_as_terminate()  # a closed terminal: finish the stop, as after SIGTERM
    # A signal must not cut off the callback that sends a stop, nor a second one the finisher.
    with let_callbacks_finish() as rclpy_handles_signals:
        rclpy.init(args=args)
        rclpy_handles_signals()
        try:
            node = ComplianceRecorderNode()
            try:
                spin_until_signal(node)
            except (KeyboardInterrupt, ExternalShutdownException):
                pass  # context already shut down by the SIGINT handler
            finally:
                try:
                    # First: a broken disk may hold up what follows. No last look: nobody presses
                    # this source, it stops by itself, in a callback that has run to its end (but
                    # for a write that hung for 10 s until a second signal cut it off).
                    finish_stop(node._stop, args)
                finally:
                    # A signal has closed ROS: a disk that fails only at the records below can stop
                    # nothing any more, and must not claim to. The recorder is ending with the
                    # robot, and the next start stops it while the disk takes no record. After a
                    # crash ROS is open, and the stop still goes out: repeated, because one copy
                    # right before the end was lost on Fast DDS.
                    if not rclpy.ok():
                        node._stop = None
                    # rclpy destroys a lifecycle node without its shutdown transition, so the
                    # session's end (and a stop still waiting for its cause) is recorded here.
                    node.close_session()
                    finish_stop(node._stop, args)
                    node.destroy_node()
        finally:
            rclpy.try_shutdown()  # idempotent — no-op if already shut down
    return 0


if __name__ == "__main__":
    sys.exit(main())
