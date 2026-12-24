"""Live ROS 2 subscriber for the latched `/openral/safety_status` (ADR-0096).

Everything else on the Safety surface is inferred from OTel `safety.check`
spans (`violation` sets the e-stop latch, `info` clears it), which only works
while chunks are flowing — a latched kernel stops publishing safe actions, so
the stream dries up and a dashboard opened mid-mission sees nothing.

ADR-0096 adds a typed, latched answer: `openral_msgs/SafetyStatus` on
`/openral/safety_status`, published RELIABLE + TRANSIENT_LOCAL + KEEP_LAST=1
by both the C++ safety kernel and `SafetyPassthroughNode`. TRANSIENT_LOCAL is
load-bearing: a dashboard opened mid-mission receives the current value on
connect without having witnessed the transition.

The dashboard's first rclpy subscriber (`estop_publisher.py` is its first
publisher); same shape — one node, created at launch, spun on a daemon
thread, inert when rclpy / `openral_msgs` is unavailable. Read-only: no
publisher, no service client, no authority over the robot.

The same node also watches the ROS graph for the reasoner (``REASONER_NODE``): a
reasoner that crashes or is killed emits no lifecycle span, so its leaving the graph
is the only sign the console gets that a prompt would go nowhere
(``TelemetryStore.record_node_left``). A SIGKILLed node leaves once its DDS
participant lease expires (20 s measured on Fast-DDS), a clean exit at once.
"""

from __future__ import annotations

import functools
import threading
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import structlog
from openral_core import ROSSafetyViolation

from openral_observability.failure_bus import FailureSource, drop_reason_label, topic_for
from openral_observability.rclpy_spin import spin_executor_until_shutdown

if TYPE_CHECKING:
    from openral_observability.dashboard.store import TelemetryStore

__all__ = [
    "DIAGNOSTICS_TOPIC",
    "REASONER_NODE",
    "SAFETY_FAILURE_TOPIC",
    "SAFETY_STATUS_TOPIC",
    "SafetyStatusSubscriber",
    "drop_reason_label",
]

_logger = structlog.get_logger(__name__)

SAFETY_STATUS_TOPIC = "/openral/safety_status"
# The safety kernel's typed stops (``FailureTrigger``); the console's trace shows each.
SAFETY_FAILURE_TOPIC = topic_for(FailureSource.SAFETY)
# The HAL lifecycle node's 1 Hz heartbeat carries its own e-stop latch (``estopped``):
# a kernel release does not release a HAL that needs a restart, or whose re-arm failed.
DIAGNOSTICS_TOPIC = "/diagnostics"
# Every stop, whoever raised it (the kernel publishes its own latch here too): the store's
# stop generation follows it, not only the status topic's latch edges (#877 review).
ESTOP_TOPIC = "/openral/estop"
# The reasoner's node name (``ReasonerNode``); the console disables prompting once it leaves.
REASONER_NODE = "openral_reasoner"
_GRAPH_POLL_S = 1.0


def _guarded(
    callback: Callable[[SafetyStatusSubscriber, Any], None],
) -> Callable[[SafetyStatusSubscriber, Any], None]:
    """Log, never raise, an exception from a subscription callback.

    The three callbacks share one executor thread, and an exception escaping any of
    them ends its spin: every later status, heartbeat and stop would be lost with
    nothing to say so. ``ROSSafetyViolation`` is never swallowed (CLAUDE.md §5).
    """

    @functools.wraps(callback)
    def wrapper(self: SafetyStatusSubscriber, msg: Any) -> None:  # reason: ROS msg untyped
        try:
            callback(self, msg)
        except ROSSafetyViolation:
            raise
        except Exception as exc:  # reason: see docstring; logged with the message, not lost
            _logger.warning(
                "dashboard.safety_callback_failed",
                callback=callback.__name__,
                error=repr(exc),
                message=repr(msg)[:300],
            )

    return wrapper


class SafetyStatusSubscriber:
    """Feeds the store from the latched `/openral/safety_status` topic."""

    def __init__(self, store: TelemetryStore) -> None:
        """Create the node + subscription now (at launch) so DDS discovers early.

        Args:
            store: The dashboard's telemetry store; every received status is
                written to it via ``TelemetryStore.set_safety_status``.
        """
        self._store = store
        self._node: Any = None
        self._subscription: Any = None
        self._diagnostics: Any = None
        self._failures: Any = None  # reason: rclpy Subscription; rclpy is imported lazily
        self._stops: Any = None  # reason: rclpy Subscription; rclpy is imported lazily
        self._executor: Any = None
        self._thread: threading.Thread | None = None
        self._owns_rclpy = False
        self._reasoner_seen = False  # only a node seen once can be said to have left
        try:
            self._start()
        except ImportError:  # reason: no ROS here; server.py reports the inert subscriber
            self.close()
        except Exception as exc:  # reason: a ROS hiccup must never break the dashboard
            # Loud, not silent: an inert subscriber means no safety state and no stop rows.
            _logger.warning("dashboard.safety_subscriber_start_failed", error=repr(exc))
            self.close()

    def _start(self) -> None:
        import rclpy
        from openral_msgs.msg import FailureTrigger, SafetyStatus
        from rclpy.executors import SingleThreadedExecutor
        from rclpy.node import Node
        from rclpy.qos import QoSDurabilityPolicy, QoSProfile, QoSReliabilityPolicy

        if not rclpy.ok():
            rclpy.init()
            self._owns_rclpy = True
        self._node = Node("openral_dashboard_safety_status")
        # Must MATCH the publishers' profile. A VOLATILE subscriber would
        # never match a TRANSIENT_LOCAL publisher at all — the card would sit
        # empty forever with no error anywhere to explain it.
        # Depth > 1 (a late joiner still gets the publisher's one kept sample): every
        # latch transition is seen, not only the newest sample after a busy spin, so a
        # released -> latched pair never reads as one long latch and the store's stop
        # generation advances (a release awaited across that stop is refused, #877 review).
        qos = QoSProfile(
            reliability=QoSReliabilityPolicy.RELIABLE,
            durability=QoSDurabilityPolicy.TRANSIENT_LOCAL,
            depth=50,
        )
        self._subscription = self._node.create_subscription(
            SafetyStatus, SAFETY_STATUS_TOPIC, self._on_status, qos
        )
        # The kernel's publisher profile (RELIABLE, VOLATILE); depth absorbs a burst.
        self._failures = self._node.create_subscription(
            FailureTrigger,
            SAFETY_FAILURE_TOPIC,
            self._on_failure,
            QoSProfile(reliability=QoSReliabilityPolicy.RELIABLE, depth=50),
        )
        from std_msgs.msg import Empty

        # The kernel's e-stop profile (RELIABLE, VOLATILE, KEEP_LAST 10).
        self._stops = self._node.create_subscription(
            Empty,
            ESTOP_TOPIC,
            lambda _msg: self._store.note_stop(),
            QoSProfile(reliability=QoSReliabilityPolicy.RELIABLE, depth=10),
        )
        try:
            from diagnostic_msgs.msg import DiagnosticArray

            # The heartbeat's own profile (depth 10, RELIABLE, VOLATILE).
            self._diagnostics = self._node.create_subscription(
                DiagnosticArray, DIAGNOSTICS_TOPIC, self._on_diagnostics, 10
            )
        except ImportError:  # reason: no diagnostic_msgs: the kernel's latch alone, as before
            self._diagnostics = None
        self._node.create_timer(_GRAPH_POLL_S, self._watch_reasoner)
        self._executor = SingleThreadedExecutor()
        self._executor.add_node(self._node)
        self._thread = threading.Thread(
            target=spin_executor_until_shutdown,
            args=(self._executor,),
            name="openral_dashboard_safety_status_spin",
            daemon=True,
        )
        self._thread.start()
        self._store.safety_status_feed = True

    @property
    def available(self) -> bool:
        """True when the subscription is live (rclpy + `openral_msgs` present)."""
        return self._subscription is not None

    @_guarded
    def _on_status(self, msg: Any) -> None:  # reason: ROS message is untyped
        """Write one received status into the store (runs on the spin thread)."""
        stamp = msg.header.stamp
        self._store.set_safety_status(
            latched=bool(msg.latched),
            drop_reason=int(msg.drop_reason),
            drop_reason_label=drop_reason_label(int(msg.drop_reason), type(msg)),
            detail=str(msg.detail),
            rskill_id=str(msg.rskill_id),
            trace_id=str(msg.trace_id),
            stamp_unix=float(stamp.sec) + float(stamp.nanosec) * 1e-9,
            stop_epoch=int(getattr(msg, "stop_epoch", 0)),
        )

    @_guarded
    def _on_failure(self, msg: Any) -> None:  # reason: ROS message is untyped
        """Write one kernel ``FailureTrigger`` into the store (runs on the spin thread).

        Logs each new stop; a repeat the store folds into the previous row is not
        logged again (a stale input repeats one per dropped chunk).
        """
        stamp = msg.header.stamp
        cls = type(msg)
        kind = drop_reason_label(int(msg.kind), cls, ("KIND_",))
        new = self._store.record_safety_failure(
            kind_label=kind,
            severity_label=drop_reason_label(int(msg.severity), cls, ("SEVERITY_",)),
            evidence_json=str(msg.evidence_json),
            rskill_id=str(msg.rskill_id),
            trace_id=str(msg.trace_id),
            stamp_unix=float(stamp.sec) + float(stamp.nanosec) * 1e-9,
        )
        if new:
            _logger.warning(
                "dashboard.safety_failure",
                kind=kind,
                rskill_id=str(msg.rskill_id),
                evidence=str(msg.evidence_json)[:200],
            )

    @_guarded
    def _on_diagnostics(self, msg: Any) -> None:  # reason: ROS message is untyped
        """Record each HAL heartbeat's ``estopped`` (runs on the spin thread)."""
        for status in msg.status:
            values = {kv.key: kv.value for kv in status.values}
            if "estopped" in values:
                self._store.set_hal_estop(str(status.name), values["estopped"] == "true")

    def _watch_reasoner(self) -> None:
        """Record the reasoner leaving the graph (runs on the spin thread, 1 Hz)."""
        try:
            present = REASONER_NODE in self._node.get_node_names()
        except Exception as exc:  # reason: a graph-query hiccup must not kill the spin thread
            _logger.warning("dashboard.graph_query_failed", error=repr(exc))
            return
        if self._reasoner_seen and not present:
            _logger.warning("dashboard.reasoner_left_graph", node=REASONER_NODE)
            self._store.record_node_left(REASONER_NODE)
        self._reasoner_seen = present

    def close(self) -> None:
        """Tear down the node + executor; shut down rclpy only if we started it."""
        import contextlib

        self._store.safety_status_feed = False
        if self._executor is not None:
            with contextlib.suppress(Exception):
                self._executor.shutdown()
        if self._node is not None:
            with contextlib.suppress(Exception):
                self._node.destroy_node()
        if self._owns_rclpy:
            with contextlib.suppress(Exception):
                import rclpy

                if rclpy.ok():
                    rclpy.shutdown()
        self._node = None
        self._subscription = None
        self._executor = None
