"""In-memory aggregator for the live dashboard.

``TelemetryStore`` is the single shared object the OTLP/HTTP
receiver writes into and the SSE / JSON endpoints read from. It is
thread-safe (an asyncio task feeds it from request handlers; the SSE
generator subscribes from another task) and bounded — every internal
container has a fixed cap so a long-running session cannot grow
unboundedly.

The store keeps a *latest-wins* view of the three signals the dashboard
foregrounds — ``rskill.execute`` / ``rskill.chunk_inference`` /
``safety.check`` — plus a small ring of events (e-stop, safety
violation, deadline missed, sensor stale, ...) and per-instrument
rolling samples for metrics.

Wire format: callers feed in already-decoded
``opentelemetry.proto.trace.v1.trace_pb2.ResourceSpans`` /
``opentelemetry.proto.metrics.v1.metrics_pb2.ResourceMetrics``
messages. The receiver in ``openral_observability.dashboard.receivers``
does the protobuf decode; the store never parses protobuf itself.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import json
import math
import re
import statistics
import sys
import threading
import time
from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Any

import structlog
from openral_core import CollisionEvidence, FailureEvidence, RobotManifest
from openral_core.stop_epoch import KernelStatus
from opentelemetry.proto.common.v1.common_pb2 import AnyValue, KeyValue
from opentelemetry.proto.logs.v1.logs_pb2 import LogRecord, ResourceLogs
from opentelemetry.proto.metrics.v1.metrics_pb2 import Metric, ResourceMetrics
from opentelemetry.proto.trace.v1.trace_pb2 import ResourceSpans, Span
from pydantic import TypeAdapter, ValidationError

from openral_observability import semconv

__all__ = ["TelemetryEvent", "TelemetryStore"]

_logger = structlog.get_logger(__name__)

_EVENT_RING_SIZE = 200
# A SEPARATE, protected ring for error/fatal events. The main ring is a single
# FIFO shared with high-rate streams (world_state ~30 Hz, read_state WARN
# floods), so it fully cycles in ~5-7 s and evicts rare-but-critical events
# (skill_failure, estop, safety.violation) before an operator can see them —
# enabling the "Error" filter then shows nothing because the event is already
# gone from the ring. Errors ALSO land here so they survive the flood; the
# snapshot merges both lanes.
_ERROR_EVENT_RING_SIZE = 64
# A THIRD ring, same size, for headline `info` rows (deploy.bringup,
# rskill.execute, reasoner.tick …). These need to outlive the main ring's flood
# for the same reason errors do, but they must not share the error lane's
# budget: mirroring all non-debug traffic into the 64 error slots let routine
# info evict the safety events that lane exists to preserve. `world.scene_objects`
# alone runs at ~0.10/s (measured live), so the shared lane fully cycled in ~11
# minutes of an otherwise idle scene and a minute-one `safety.violation` was
# gone by minute twelve — the exact "counter goes up, no trace" failure the
# protected lane was added to prevent. Two rings, one budget each, so neither
# class can starve the other.
_HEADLINE_EVENT_RING_SIZE = 64
_ERROR_SEVERITIES = ("error", "fatal")
_METRIC_SAMPLE_RING_SIZE = 600  # ~5 min at one sample per 500 ms
# Distinct (name, labels) series kept; the least recently updated is evicted.
# Labels are sender-chosen, so without a cap the map — and the snapshot built
# on every ingest — grows without bound.
_METRIC_SERIES_MAX = 512
_SUBSCRIBER_QUEUE_SIZE = 256
# OTLP Status.code values per opentelemetry-proto: 0=UNSET, 1=OK, 2=ERROR.
_STATUS_ERROR = 2

# Spans that earn an `info` row in the Event Log; everything else lands in
# the `debug` band. Allow-list by design: a deny-list must name every noisy
# 30 Hz emitter (`world_state.snapshot`, `rskill.tick`, `safety.check` —
# three separate emitters incl. the C++ kernel — `rskill.chunk_inference`,
# ...) and silently regresses when one is missed — at ~120 info rows/s the
# 200-slot ring cycles in under two seconds. An allow-list is quiet by
# default; a span must be deliberately promoted.
#
# An ERROR-status span still escalates to `error` regardless of this set,
# and every span is still indexed in full for `openral replay` — this
# changes the event-log band only.
_HEADLINE_SPANS = frozenset(
    {
        semconv.SPAN_CLI_COMMAND,  # one per CLI invocation
        semconv.SPAN_DEPLOY_BRINGUP,  # one per lifecycle transition
        # NOTE: `rskill.execute` is deliberately NOT here. The name is
        # emitted at two very different rates by two different sites —
        # `rskill_runner_node` opens one per dispatched goal, but
        # `rSkillBase.step()` opens one per *tick*. Promoting it put 60
        # rows into a 20 s live deploy-sim window (measured), reproducing
        # the exact flood this allow-list exists to prevent. It can only
        # become a headline once the per-step emitter is renamed; until
        # then the goal-level line is not worth the per-tick stream.
        semconv.SPAN_RSKILL_CONFIGURE,  # skill lifecycle
        semconv.SPAN_RSKILL_ACTIVATE,  # skill lifecycle
        semconv.SPAN_REASONER_TICK,  # one per LLM round-trip
        semconv.SPAN_WORLD_SCENE_OBJECTS,  # ~0.2 Hz spatial-memory graph
        semconv.SPAN_SIM_RUN,  # one per sim run (held open)
    }
)

# Span-name prefixes that are also headline-worthy. `detect.probe.*` is a
# handful of one-shot rows per `openral detect`, not a stream.
_HEADLINE_SPAN_PREFIXES = ("detect.probe.",)

# OTLP SeverityNumber bands (opentelemetry-proto logs/v1): four numbers per
# level — TRACE 1-4, DEBUG 5-8, INFO 9-12, WARN 13-16, ERROR 17-20, FATAL
# 21-24. The dashboard event log collapses each band to its level name so a
# structlog→OTel DEBUG record renders as a `debug` row (issue #318). DEBUG
# shares the `>= 1` floor in _log_level (DEBUG 5-8 + the TRACE band both
# surface as `debug`), so it needs no dedicated threshold constant here.
_SEVERITY_FATAL_MIN = 21
_SEVERITY_ERROR_MIN = 17
_SEVERITY_WARN_MIN = 13
_SEVERITY_INFO_MIN = 9

# Query-time bag↔OTel join. Cap memory: keep at most
# _TRACE_INDEX_MAX_TRACES distinct trace_ids and _TRACE_INDEX_MAX_SPANS
# spans per trace. Old traces evict in arrival order.
_TRACE_INDEX_MAX_TRACES = 64
_TRACE_INDEX_MAX_SPANS = 2048


_ANY_VALUE_DECODERS: dict[str, Any] = {
    "string_value": lambda av: av.string_value,
    "bool_value": lambda av: av.bool_value,
    "int_value": lambda av: av.int_value,
    # JSON has no token for inf/NaN: one such attribute held in the snapshot 500s
    # /api/state (Starlette serializes with allow_nan=False) until it is evicted.
    "double_value": lambda av: av.double_value if math.isfinite(av.double_value) else None,
    "bytes_value": lambda av: base64.b64encode(av.bytes_value).decode(),  # OTLP/JSON's encoding
}


def _is_headline_span(name: str) -> bool:
    """True when ``name`` earns an ``info`` row in the Event Log.

    See ``_HEADLINE_SPANS`` for why this is an allow-list rather than a
    list of known-noisy spans.
    """
    return name in _HEADLINE_SPANS or name.startswith(_HEADLINE_SPAN_PREFIXES)


def _attr_value(av: AnyValue) -> Any:
    """Decode an OTLP ``AnyValue`` into a plain Python value.

    The proto uses a oneof; we surface whichever field is set, falling
    back to ``None`` so the renderer never has to special-case missing
    attributes. ``array_value`` and ``kvlist_value`` recurse.
    """
    which = av.WhichOneof("value")
    if which is None:
        return None
    decoder = _ANY_VALUE_DECODERS.get(which)
    if decoder is not None:
        return decoder(av)
    if which == "array_value":
        return [_attr_value(v) for v in av.array_value.values]
    if which == "kvlist_value":
        return {kv.key: _attr_value(kv.value) for kv in av.kvlist_value.values}
    return None


def _attrs_to_dict(attrs: list[KeyValue]) -> dict[str, Any]:
    """Flatten a repeated ``KeyValue`` into a plain dict."""
    return {kv.key: _attr_value(kv.value) for kv in attrs}


# Generic contractual threshold carried as metric data-point attributes
# (``semconv.METRIC_THRESHOLD_MS`` + optional ``METRIC_THRESHOLD_DIR``). Popped
# off the label set before keying the series so they never fragment the series or
# show up as a label suffix.
_METRIC_THRESHOLD_KEY = "openral.metric.threshold_ms"
_METRIC_THRESHOLD_DIR_KEY = "openral.metric.threshold_dir"


def _pop_threshold(labels: dict[str, Any]) -> tuple[float | None, str | None]:
    """Remove and return ``(threshold_ms, direction)`` from a label dict.

    ``direction`` is ``"lower"`` only when explicitly set; any other value (or
    absence) yields ``None``, which the dashboard treats as the ``"upper"``
    default (breach when the value rises above the threshold).
    """
    raw = labels.pop(_METRIC_THRESHOLD_KEY, None)
    direction = labels.pop(_METRIC_THRESHOLD_DIR_KEY, None)
    if raw is None:
        return None, None
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return None, None
    if not math.isfinite(value):  # for the reason in ``_ANY_VALUE_DECODERS``
        return None, None
    return value, ("lower" if direction == "lower" else "upper")


_MIN_POLYGON_FLOATS = 6  # 3 points x 2 coordinates -- fewer than this is not a polygon


def _reshape_xy_pairs(flat: object) -> list[list[float]] | None:
    """Reshape a flat ``[x0, y0, x1, y1, ...]`` attr into ``[[x0, y0], ...]``.

    Returns ``None`` when the attribute is absent or not an even-length list
    of >= 6 values (a malformed payload should fall back to the circle, not
    draw garbage).
    """
    if not isinstance(flat, list) or len(flat) < _MIN_POLYGON_FLOATS or len(flat) % 2 != 0:
        return None
    # A non-finite coordinate decodes to None (`_attr_value`): malformed, not a crash.
    if not all(isinstance(v, (int, float)) for v in flat):
        return None
    return [[float(flat[i]), float(flat[i + 1])] for i in range(0, len(flat), 2)]


def _finite_json(raw: str) -> Any:  # reason: whatever JSON the producer sent
    """``json.loads`` with non-finite numbers as ``None``, as ``_ANY_VALUE_DECODERS`` does.

    Producers write a NaN pose as the bare word ``NaN``, and ``1e999`` reads as infinity.
    """

    def finite(text: str) -> float | None:
        return value if math.isfinite(value := float(text)) else None

    return json.loads(raw, parse_float=finite, parse_constant=lambda _: None)


def _parse_object_list(raw: object) -> list[dict[str, object]]:
    """Decode the ``world.scene_objects.list`` JSON attr into a list of dicts.

    Returns ``[]`` for an absent or malformed payload — a bad map must show as
    "no objects", never crash the receiver.
    """
    if not isinstance(raw, str) or not raw:
        return []
    try:
        parsed = _finite_json(raw)
    except (ValueError, TypeError):
        return []
    if not isinstance(parsed, list):
        return []
    return [obj for obj in parsed if isinstance(obj, dict)]


def _ns_to_ms(ns: int) -> float:
    return ns / 1_000_000.0


_UNIT_IDENTITY_KEYS = (semconv.UNIT_SERIAL, semconv.ORG_ID, semconv.SITE_ID)
"""Resource attributes carried onto each dashboard log event (issue #467)."""


#: #847: a jog-step verdict carrying its sender's step id in ``SafetyStatus.detail``
#: (``TelemetryStore.jog_verdict``).
_JOG_VERDICT = re.compile(
    r"jog step \d+ id=(?P<id>[A-Za-z0-9_-]+) (?P<outcome>admitted|refused): (?P<text>.*)", re.S
)
#: How many jog verdicts the store keeps (a step waits seconds for its own).
_JOG_VERDICTS_KEPT = 64


@dataclass(frozen=True)
class TelemetryEvent:
    """One event surfaced on the dashboard event log.

    Events come from three places: explicit OTel span events (e.g.
    ``openral.event.safety_violation``, ``openral.event.estop_requested``),
    a synthesised entry per ingested span (``rskill.execute``,
    ``safety.check``, ...), and real log lines bridged from structlog over
    OTLP (``ingest_logs`` — issue #318) so the operator can see the most
    recent activity in chronological order.

    Attributes:
        ts_unix: Wall-clock seconds.
        kind: Short event kind (``rskill.execute``, ``safety.violation``,
            or the logger/scope name for a bridged log line).
        title: One-line human label rendered in the UI.
        attrs: Decoded attribute dict; rendered as key/value pairs.
        severity: ``info`` (default), ``debug``, ``warn``, ``error``, or
            ``fatal``.
    """

    ts_unix: float
    kind: str
    title: str
    attrs: dict[str, Any]
    severity: str = "info"

    def to_json(self) -> dict[str, Any]:
        """Return a plain-dict view suitable for JSON serialization."""
        return {
            "ts_unix": self.ts_unix,
            "kind": self.kind,
            "title": self.title,
            "attrs": self.attrs,
            "severity": self.severity,
        }


@dataclass
class _IndexedSpan:
    """One span retained by trace_id for the F7 query-time correlator.

    The dashboard store keeps a bounded per-trace index so ``openral replay``
    can join a rosbag2 against the canonical span log without writing a
    separate trace store. Slimmed to what the timeline view needs:
    name, timestamps, attributes, status, and the parent/span ids so a
    consumer can rebuild the local tree.
    """

    name: str
    trace_id: str
    span_id: str
    parent_span_id: str
    start_ns: int
    end_ns: int
    attrs: dict[str, Any]
    status_code: int
    status_message: str
    events: list[dict[str, Any]]

    def to_json(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "trace_id": self.trace_id,
            "span_id": self.span_id,
            "parent_span_id": self.parent_span_id,
            "start_unix_ns": self.start_ns,
            "end_unix_ns": self.end_ns,
            "duration_ms": _ns_to_ms(self.end_ns - self.start_ns),
            "attrs": self.attrs,
            "status_code": self.status_code,
            "status_message": self.status_message,
            "events": self.events,
        }


@dataclass
class _SpanCard:
    """Latest-wins record for one of the headline span families."""

    name: str
    ts_unix: float
    duration_ms: float
    attrs: dict[str, Any]
    status_code: int = 0  # OTLP StatusCode (UNSET=0, OK=1, ERROR=2)
    status_message: str = ""

    def to_json(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "ts_unix": self.ts_unix,
            "duration_ms": self.duration_ms,
            "attrs": self.attrs,
            "status_code": self.status_code,
            "status_message": self.status_message,
        }


@dataclass
class _MetricSeries:
    """Rolling samples for one metric instrument, keyed by metric name + labels.

    For histograms we keep the per-export bucket sums and counts as
    plain samples (treated as average per export interval); for
    counters we store the cumulative value; for gauges the latest
    value. Percentiles are computed on read from the sample ring.
    """

    name: str
    kind: str  # "histogram" | "sum" | "gauge"
    unit: str
    samples: deque[tuple[float, float]] = field(
        default_factory=lambda: deque(maxlen=_METRIC_SAMPLE_RING_SIZE)
    )
    cumulative: float = 0.0  # last observed cumulative value for sums
    labels: dict[str, Any] = field(default_factory=dict)
    threshold: float | None = None  # contractual budget/deadline (ms), if known
    threshold_dir: str | None = None  # "upper" | "lower"; absent ⇒ upper

    def to_json(self) -> dict[str, Any]:
        values = [v for _, v in self.samples]
        out: dict[str, Any] = {
            "name": self.name,
            "kind": self.kind,
            "unit": self.unit,
            "labels": self.labels,
            "latest": values[-1] if values else None,
            "cumulative": self.cumulative,
            "samples": list(self.samples),
        }
        if self.threshold is not None:
            out["threshold"] = self.threshold
            if self.threshold_dir is not None:
                out["threshold_dir"] = self.threshold_dir
        if self.kind == "histogram" and values:
            sorted_vals = sorted(values)
            out["p50"] = statistics.median(sorted_vals)
            out["p95"] = _percentile(sorted_vals, 0.95)
            out["p99"] = _percentile(sorted_vals, 0.99)
        return out


def _percentile(sorted_vals: list[float], q: float) -> float:
    """Linear-interpolated percentile on a pre-sorted list."""
    if not sorted_vals:
        return 0.0
    pos = (len(sorted_vals) - 1) * q
    lo = int(pos)
    hi = min(lo + 1, len(sorted_vals) - 1)
    frac = pos - lo
    return sorted_vals[lo] * (1 - frac) + sorted_vals[hi] * frac


class TelemetryStore:
    """Bounded, thread-safe aggregator over OTLP signals.

    The store is the read-side of the dashboard. Two writers feed it
    (``ingest_spans`` and ``ingest_metrics``); two readers consume it
    (``snapshot`` for the JSON endpoint, ``subscribe`` for the SSE
    stream). All public methods are safe to call from any thread.
    """

    def __init__(self) -> None:
        """Initialise an empty store with no subscribers."""
        self._lock = threading.Lock()
        # Bumped by every ``set_estopped(True)`` and every kernel latch edge
        # (``set_safety_status``): a release awaited across a newer stop must not clear it
        # (``clear_estopped_if``, and the HAL release in ``app``).
        self._estop_generation = 0
        # When the newest stop was recorded (wall clock, as span times are): a clean
        # ``safety.check`` that began before it says nothing about the latch since.
        self._last_stop_unix = 0.0
        # Whether a live ``SafetyStatusSubscriber`` feeds ``set_safety_status``.
        self.safety_status_feed = False
        self._kernel_status = KernelStatus(0, False, 0)
        # When the newest stop was heard (monotonic), and when the first kernel status after
        # it that is late enough: ``_kernel_count``.
        self._stop_heard_at = -math.inf
        self._settled_at: float | None = None
        # #847: the safety kernel's recent jog verdicts by the sender's step id (``jog_verdict``),
        # the oldest dropped past ``_JOG_VERDICTS_KEPT``.
        self._jog_verdicts: dict[str, tuple[bool, str]] = {}
        # All distinct service.name values seen this run. A deploy graph has
        # many nodes (openral.runtime, openral.hal.<robot>, openral.reasoner,
        # …), each its own OTLP resource; the Identity card's "service" must
        # not flicker as spans interleave, so we pick a stable primary from
        # this set (see _primary_service) instead of last-write-wins.
        self._services: set[str] = set()
        self._run_id: str = ""
        self._run_mode: str = ""
        self._git_sha: str = ""
        self._last_ingest_ts: float = 0.0
        self._cards: dict[str, _SpanCard] = {}
        self._events: deque[TelemetryEvent] = deque(maxlen=_EVENT_RING_SIZE)
        # Protected lane: error/fatal events, immune to the high-rate flood that
        # cycles the main ring in seconds (see _ERROR_EVENT_RING_SIZE).
        self._error_events: deque[TelemetryEvent] = deque(maxlen=_ERROR_EVENT_RING_SIZE)
        # Headline lane: `info`/`warn` rows worth keeping, on their own budget so
        # they cannot evict the error lane (see _HEADLINE_EVENT_RING_SIZE).
        self._headline_events: deque[TelemetryEvent] = deque(maxlen=_HEADLINE_EVENT_RING_SIZE)
        self._counters: dict[str, int] = defaultdict(int)
        # The current run of safety stops: its (kind, severity, rskill_id), the
        # ``collision_kind`` values it has a row for, and when (monotonic) it last repeated.
        # A stale input makes the kernel publish one stop per dropped chunk (tens per
        # second), which ``record_safety_failure`` folds into one row. A ``collision_kind``
        # the run has no row for yet opens one (a peer stop after a world stop, #793); one
        # it has folds, so a contact flipping between ``world`` and ``peer`` every chunk
        # still adds at most one row per kind.
        self._safety_failure_run: tuple[tuple[str, str, str], frozenset[str], float] | None = None
        # The latest stop of each kind label, repeats included: (wall clock, its own detail).
        # A latch takes the detail of a stop of its own kind seen near it.
        self._last_stop_by_kind: dict[str, tuple[float, dict[str, Any] | None]] = {}
        # When (wall clock) the stop behind ``latch_detail`` arrived: a stop of the latch's
        # kind that lands closer to the latch's start replaces it.
        self._latch_stop_unix: float | None = None
        self._metrics: dict[str, _MetricSeries] = {}
        # Topical state buckets — one per "topic" the dashboard renders
        # as a dedicated card. Latched/static keys (run mode, robot
        # model, skill id, kernel) live in ``_identity``; everything
        # high-frequency lives under ``_topics`` keyed by topic name.
        # Bounded per-trace span index (bag↔OTel replay). Ordered dict so
        # eviction is FIFO on first-seen trace_id; each value is a deque
        # capped by _TRACE_INDEX_MAX_SPANS.
        self._spans_by_trace: dict[str, deque[_IndexedSpan]] = {}
        self._trace_last_seen: dict[str, float] = {}
        self._identity: dict[str, Any] = {}
        self._topics: dict[str, dict[str, Any]] = {
            "robot_state": {},
            "commands": {},
            "world_state": {},
            # ``cameras`` — per-camera modality + age + thumbnail, from OTel
            # ``sensors.read_latest`` spans. ``overlays`` — per-camera detector
            # boxes / segmenter masks, fed by ``PerceptionOverlaySubscriber``
            # (live rclpy, not OTel) and keyed by the SAME camera name, which is
            # what lets the frontend draw one on top of the other.
            "perception": {},
            "inference": {},
            # ``estopped`` tracks the kernel's e-stop latch so the UI shows an
            # E-STOP control while running and Reset e-stop while latched.
            "safety": {"checks": {}, "estopped": False},  # check_name -> {..., severity, ts}
            # ADR-0096 — the latched /openral/safety_status, fed by
            # ``SafetyStatusSubscriber`` (live rclpy, not OTel). Empty until a
            # status arrives, which is also what a dashboard with no ROS
            # workspace sourced shows forever; the card renders "waiting", never
            # a fabricated "clear".
            "safety_status": {},
            # The last safety-kernel ``FailureTrigger`` from /openral/failure/safety
            # (``record_safety_failure``): the console's trace shows it as an error
            # row. Empty until a kernel stops something.
            "safety_failure": {},
            "system": {},  # populated by metrics ingest (gpu/cpu/ram)
            # Live 2D SLAM occupancy map from slam_toolbox (and any
            # future Reasoner-managed mapping service). Populated by
            # ``slam.occupancy_grid`` spans emitted by
            # ``openral_runner.slam_bridge.SlamMapBridge``.
            "slam": {},
            # Robot-perspective octomap pointcloud render.
            # Populated by ``world.pointcloud`` spans emitted by
            # ``openral_runner.world_cloud_bridge.WorldCloudBridge``.
            "pointcloud": {},
            # Durable spatial-memory scene-object graph (table card + map
            # overlay). Populated by ``world.scene_objects`` spans emitted by
            # ``openral_world_state.emit_scene_objects_span`` (the Reasoner's
            # preloaded map today; the World-State node post-producer).
            "scene_objects": {},
            # Last Reasoner tick (one entry per
            # `reasoner.tick` span emitted by `ReasonerCore.tick`).
            # The dashboard "Reasoner" card reads this to show the
            # latest tool decision; the Event Log carries the full
            # history.
            "reasoner": {},
            # Last lifecycle transition per node, from `deploy.bringup` spans
            # (`log_lifecycle_errors`): {node: {transition, result, ts_unix}}. The
            # prompt bar reads the reasoner's entry to say why prompting cannot work.
            "lifecycle": {},
            "trace": {},  # latest_trace_id
        }
        # The latest robot manifest (ADR-0129 Interface A), from its OTLP log record.
        # ``_manifest_rev`` rides on every snapshot so the UI knows to refetch it.
        self._manifest: RobotManifest | None = None
        self._manifest_rev = 0
        self._subscribers: list[asyncio.Queue[dict[str, Any]]] = []
        # We notify subscribers via the loop that created them. The
        # receiver may run in a worker thread (uvicorn worker pool);
        # the subscription endpoint captures its loop on `subscribe`.
        self._sub_loops: dict[int, asyncio.AbstractEventLoop] = {}

    # ── Receiver-facing API ────────────────────────────────────────────

    def ingest_spans(self, payload: list[ResourceSpans]) -> int:
        """Decode + record a batch of ``ResourceSpans``.

        Returns the number of spans recorded — useful for receiver
        observability.
        """
        recorded = 0
        snapshot_payload: dict[str, Any] | None = None
        with self._lock:
            for resource_spans in payload:
                resource_attrs = _attrs_to_dict(list(resource_spans.resource.attributes))
                service = str(resource_attrs.get("service.name", ""))
                if service:
                    self._services.add(service)
                run_id = str(resource_attrs.get("openral.run.id", ""))
                if run_id:
                    self._run_id = run_id
                run_mode = str(resource_attrs.get("openral.run.mode", ""))
                if run_mode:
                    self._run_mode = run_mode
                git_sha = str(resource_attrs.get("openral.run.git_sha", ""))
                if git_sha:
                    self._git_sha = git_sha
                for scope_spans in resource_spans.scope_spans:
                    for span in scope_spans.spans:
                        self._record_span(span)
                        recorded += 1
            if recorded:
                self._last_ingest_ts = time.time()
                snapshot_payload = self._snapshot_locked()
        if snapshot_payload is not None:
            self._publish(snapshot_payload)
        return recorded

    def ingest_metrics(self, payload: list[ResourceMetrics]) -> int:
        """Decode + record a batch of ``ResourceMetrics``."""
        recorded = 0
        snapshot_payload: dict[str, Any] | None = None
        with self._lock:
            for resource_metrics in payload:
                resource_attrs = _attrs_to_dict(list(resource_metrics.resource.attributes))
                service = str(resource_attrs.get("service.name", ""))
                if service:
                    self._services.add(service)
                for scope_metrics in resource_metrics.scope_metrics:
                    for metric in scope_metrics.metrics:
                        self._record_metric(metric)
                        recorded += 1
            if recorded:
                self._last_ingest_ts = time.time()
                snapshot_payload = self._snapshot_locked()
        if snapshot_payload is not None:
            self._publish(snapshot_payload)
        return recorded

    def ingest_logs(self, payload: list[ResourceLogs], *, trust_manifest: bool = True) -> int:
        """Decode + record a batch of ``ResourceLogs`` as event-log rows.

        Each OTLP ``LogRecord`` becomes one ``TelemetryEvent``: the
        body is the title, the instrumentation scope (logger) name is the
        kind, the record attributes are the attrs, and ``severity_number``
        maps to ``debug``/``info``/``warn``/``error``/``fatal`` via
        ``_log_level``. This is the structlog→OTel bridge
        (``openral_observability.logging``) surfacing on the UI — every
        level incl. DEBUG ships to the dashboard's ``/v1/logs`` endpoint,
        which calls this (issue #318). Records land in the same bounded
        event ring as spans/span-events; the UI defaults the Debug chip
        off so high-rate DEBUG (e.g. world_state ~30 Hz) stays opt-in and
        does not crowd the 60-event view.

        A robot-manifest record is applied only with ``trust_manifest`` (loopback
        ingest): the manifest decides which actions exist, so another host on the LAN
        must not be able to rewrite it (ADR-0129).

        Returns the number of log records recorded.
        """
        recorded = 0
        snapshot_payload: dict[str, Any] | None = None
        with self._lock:
            for resource_logs in payload:
                resource_attrs = _attrs_to_dict(list(resource_logs.resource.attributes))
                service = str(resource_attrs.get("service.name", ""))
                if service:
                    self._services.add(service)
                # Compliance records name their machine only on the resource (#467).
                identity = {
                    k: resource_attrs[k] for k in _UNIT_IDENTITY_KEYS if k in resource_attrs
                }
                for scope_logs in resource_logs.scope_logs:
                    scope_name = scope_logs.scope.name or "log"
                    for record in scope_logs.log_records:
                        if record.event_name == semconv.EVENT_ROBOT_MANIFEST:
                            if trust_manifest:
                                self._set_manifest(record)
                            else:
                                _logger.warning("dashboard.manifest_refused", reason="not loopback")
                        else:
                            self._record_log(record, scope_name, identity)
                        recorded += 1
            if recorded:
                self._last_ingest_ts = time.time()
                snapshot_payload = self._snapshot_locked()
        if snapshot_payload is not None:
            self._publish(snapshot_payload)
        return recorded

    # ── Reader-facing API ──────────────────────────────────────────────

    def snapshot(self) -> dict[str, Any]:
        """Return a plain-dict snapshot of the current state."""
        with self._lock:
            return self._snapshot_locked()

    def manifest(self) -> RobotManifest | None:
        """The latest robot manifest, or ``None`` until the runtime has sent one."""
        with self._lock:
            return self._manifest

    def set_manifest(self, manifest: RobotManifest) -> None:
        """Serve ``manifest`` (the launch's ``--manifest`` file) until a fresher record arrives."""
        with self._lock:
            self._manifest = manifest
            self._manifest_rev += 1
            payload = self._snapshot_locked()
        self._publish(payload)

    def set_skill_result(self, result: dict[str, Any]) -> None:
        """Record the latest dashboard skill action: running, then its outcome (#662).

        ``result`` is ``{goal_id, skill_id, state, success, failure_reason, trace_id,
        ts_unix}`` with ``state`` ``running`` or ``finished``; it lands in
        ``topics.skill_result`` and in ``/api/mission``, so the caller that got the
        ``goal_id`` back can read how that goal ended. Pushed to subscribers at once.
        """
        with self._lock:
            self._topics["skill_result"] = dict(result)
            payload = self._snapshot_locked()
        self._publish(payload)

    def set_estopped(self, value: bool) -> None:
        """Force the e-stop latch flag from an authoritative operator action.

        The autonomous ``safety.check`` path (violation → True, ok → False) only
        updates while command chunks flow through the kernel. An operator e-stop
        ABORTS the in-flight skill, so chunk flow stops and the kernel emits no
        further ``safety.check`` spans — the flag would never flip and the UI's
        Reset control would never appear. The dashboard issues the e-stop itself,
        so it authoritatively knows the latch state and sets it here directly
        (kernel self-trips still ride the safety.check path). Push the new state
        to SSE subscribers immediately so the button updates without waiting for
        the next telemetry tick.
        """
        with self._lock:
            self._topics["safety"]["estopped"] = bool(value)
            if value:
                self._count_stop()
                self._forget_kernel_count()
            payload = self._snapshot_locked()
        self._publish(payload)

    def jog_verdict(self, step_id: str) -> tuple[bool, str] | None:
        """The safety kernel's verdict on the jog step sent as ``step_id``: ``(admitted, text)``.

        #847. The kernel publishes every verdict on ``/openral/safety_status`` as
        ``jog step <n> id=<step_id> admitted|refused: ...``, echoing the step's
        ``JogStep.step_id``; ``None`` until that step's verdict arrives.
        """
        with self._lock:
            return self._jog_verdicts.get(step_id)

    @property
    def kernel_status(self) -> KernelStatus:
        """The newest ``/openral/safety_status`` (``received`` 0: none yet).

        Lock-free, so reading it never holds back an E-STOP: the tuple is replaced whole.
        """
        return self._kernel_status

    def publish(self) -> None:
        """Push the current state to the subscribers."""
        with self._lock:
            if not self._subscribers:
                return
            payload = self._snapshot_locked()
        self._publish(payload)

    def note_stop(self, *, publish: bool = True) -> None:
        """Record a stop seen on ``/openral/estop``: a release awaited across it is refused.

        #877 review. The kernel's latched status is depth-1 TRANSIENT_LOCAL, so a quick
        released -> latched pair can reach the store as one long latch and no latch edge
        is seen. Every stop (an E-STOP from any node, the kernel's own latch) is
        published on ``/openral/estop``, and the kernel's 1 Hz status republish is not, so
        a pending release is never refused by a repeat.

        The kernel's stop count is unknown from here on, for a few seconds (``_kernel_count``).

        Args:
            publish: Push the new state to the subscribers. ``False`` for a caller that has a
                stop to send first; it calls ``publish()`` after.
        """
        with self._lock:
            self._count_stop()
            self._forget_kernel_count()
        if publish:
            self.publish()

    def _forget_kernel_count(self) -> None:
        """A stop that a status on its way may not count: no count for now (lock held)."""
        self._stop_heard_at, self._settled_at = time.monotonic(), None
        status = self._topics.get("safety_status")
        if status:
            status["stop_epoch"] = None

    def _kernel_count(self, stop_epoch: int) -> int | None:
        """The kernel's stop count, once it surely has every stop heard here (lock held).

        That takes two statuses, both ``_STATUS_BEHIND_STOP_S`` or more after the newest stop.
        DDS does not order ``/openral/estop`` and the status, so an earlier one may be from before
        the stop. The first can come from a kernel that was held up and has the stop still in its
        queue, or be the durable last one of a kernel that hangs. One ``_KERNEL_HANDLED_S`` later
        is from a kernel that went on. By their arrival: a stop also stops a simulation's clock,
        which stamps them.
        """
        now = time.monotonic()
        if now - self._stop_heard_at < _STATUS_BEHIND_STOP_S:
            return None
        if self._settled_at is None:
            self._settled_at = now
        return stop_epoch if now - self._settled_at >= _KERNEL_HANDLED_S else None

    def _count_stop(self) -> None:
        """One more stop, now (lock held)."""
        self._estop_generation += 1
        self._last_stop_unix = time.time()

    @property
    def estop_generation(self) -> int:
        """How many stops were recorded: presses, ``/openral/estop`` and kernel latch edges.

        Read before awaiting a release, which must not clear a newer one.
        """
        with self._lock:
            return self._estop_generation

    def clear_estopped_if(self, generation: int) -> bool:
        """Clear the latch flag unless a stop was set after ``generation`` was read.

        A reset or jog start awaits the kernel; an E-STOP pressed meanwhile must stay
        shown. Returns whether the flag was cleared.

        Example:
            >>> store = TelemetryStore()
            >>> g = store.estop_generation
            >>> store.set_estopped(True)
            >>> store.clear_estopped_if(g)
            False
        """
        with self._lock:
            if self._estop_generation != generation:
                return False
            self._topics["safety"]["estopped"] = False
            payload = self._snapshot_locked()
        self._publish(payload)
        return True

    def set_hal_estop(self, name: str, estopped: bool) -> None:
        """Record one HAL's own e-stop latch from its ``/diagnostics`` heartbeat.

        The kernel's ``safety_status`` says whether the kernel is latched; a HAL keeps
        its own latch, released only by its ``reset_estop`` (or a restart). The UI
        treats the robot as stopped while either is latched.
        """
        with self._lock:
            self._topics.setdefault("hal_estop", {})[name] = {
                "estopped": bool(estopped),
                "ts_unix": time.time(),
            }
            payload = self._snapshot_locked()
        self._publish(payload)

    def record_node_left(self, node: str) -> None:
        """Record that a lifecycle node left the ROS graph without a stopping transition.

        ``topics.lifecycle`` is otherwise filled only from ``deploy.bringup`` spans, and a
        node that crashes, is killed or exits on SIGINT emits none: its last entry would
        stay ``on_activate SUCCESS`` and the console would keep prompting a node that is
        gone. Written as ``{"transition": "left_graph", "result": "GONE"}``; a restarted
        node's own transitions are newer and replace it.
        """
        with self._lock:
            self._topics["lifecycle"][node] = {
                "transition": "left_graph",
                "result": "GONE",
                "ts_unix": time.time(),
            }
            payload = self._snapshot_locked()
        self._publish(payload)

    def set_safety_status(
        self,
        *,
        latched: bool,
        drop_reason: int,
        drop_reason_label: str,
        detail: str,
        rskill_id: str,
        trace_id: str,
        stamp_unix: float,
        stop_epoch: int = 0,
    ) -> None:
        """Record one `openral_msgs/SafetyStatus` from the latched topic.

        ADR-0096. Called from ``SafetyStatusSubscriber``'s rclpy spin thread,
        so the whole mutation happens under the store lock and the SSE fan-out
        happens outside it (``_publish`` hops to each subscriber's loop via
        ``call_soon_threadsafe``), same as every ingest path.

        This is the only *authoritative* safety state the dashboard has: the
        `safety.check` span path infers a latch from chunk flow, which stops
        the moment a kernel latches. Both are kept — the ledger for per-check
        history, this for "what is true right now".

        Args:
            latched: Whether a fault is latched (recovery needs an explicit
                ``/openral/estop_reset``).
            drop_reason: The raw ``drop_reason`` enum value from the wire.
            drop_reason_label: Its name (see
                ``safety_status_subscriber.drop_reason_label``).
            detail: The publisher's free-text elaboration.
            rskill_id: The skill in flight at the transition, if any.
            trace_id: W3C traceparent for correlation, if any.
            stamp_unix: ``header.stamp`` as Unix seconds. Load-bearing, not
                decorative: the publishers re-stamp at 1 Hz, so the UI shows
                the age and an operator can tell a live latch from a dead
                publisher's leftover durable value (hazard-log HZ-0096-1).
            stop_epoch: The kernel's count of the stops it received (ADR-0140);
                0 from a publisher without the field.
        """
        now = time.time()
        with self._lock:
            self._kernel_status = KernelStatus(
                self._kernel_status.received + 1, bool(latched), int(stop_epoch), int(drop_reason)
            )
            prev = self._topics.get("safety_status") or {}
            was_latched = prev.get("latched") is True
            if not latched:
                since, stop = None, None
                self._latch_stop_unix = None
            elif was_latched:
                since, stop = prev.get("latched_since_unix"), prev.get("latch_detail")
            else:
                since = now
                stop, self._latch_stop_unix = self._failure_detail_near(now, str(drop_reason_label))
            self._topics["safety_status"] = {
                "latched": bool(latched),
                "drop_reason": int(drop_reason),
                "drop_reason_label": str(drop_reason_label),
                "detail": str(detail),
                "rskill_id": str(rskill_id),
                "trace_id": str(trace_id),
                "stamp_unix": float(stamp_unix),
                "stop_epoch": self._kernel_count(int(stop_epoch)),
                # When the dashboard received it, on the same clock the rest of
                # the snapshot uses — the publisher's stamp can be sim-time.
                "ts_unix": now,
                # When this latch began (dashboard clock), and the stop that caused it
                # (``_stop_detail`` of the kernel's FailureTrigger within
                # ``_LATCH_EVIDENCE_WINDOW_S`` of it); both ``None`` while not latched.
                "latched_since_unix": since,
                "latch_detail": stop,
            }
            # The kernel's latch drives the UI's e-stop flag: a latch sets it, and a
            # release made anywhere (another screen, `ros2 service call
            # /openral/estop_reset`) clears it, but only as a latched -> released
            # transition. A publisher that never latches (one that does not follow
            # /openral/estop) cannot clear an operator E-STOP the dashboard recorded.
            verdict = _JOG_VERDICT.match(str(detail))
            if verdict is not None:
                self._jog_verdicts[verdict["id"]] = (
                    verdict["outcome"] == "admitted",
                    verdict["text"],
                )
                while len(self._jog_verdicts) > _JOG_VERDICTS_KEPT:
                    del self._jog_verdicts[next(iter(self._jog_verdicts))]
            if latched:
                self._topics["safety"]["estopped"] = True
                if not was_latched:  # a new stop: a release awaited across it must not clear it
                    self._count_stop()
            elif was_latched:
                self._topics["safety"]["estopped"] = False
            payload = self._snapshot_locked()
        self._publish(payload)

    def _backfill_latch_detail(
        self, detail: dict[str, Any] | None, kind_label: str, stop_unix: float
    ) -> bool:
        """Give the latch this stop's detail if it is the latch's cause (lock held).

        The kernel publishes the trigger and the latch on two topics: either may land first.
        A stop is the cause when its kind is the latch's reason (``SafetyStatus.KIND_*`` and
        ``FailureTrigger.KIND_*`` share their numbers, so their labels match), it lands
        within the latch window, and no stop already taken landed closer to the latch's
        start. So a stream of other stops (a stale input refused every chunk) is never a
        collision latch's cause, and an operator E-STOP takes none. Returns whether the
        latch took it.
        """
        status = self._topics["safety_status"]
        since = status.get("latched_since_unix")
        if (
            detail is None
            or status.get("latched") is not True
            or since is None
            or status.get("drop_reason_label") != kind_label
            or not _within_latch_window(stop_unix, since)
        ):
            return False
        held = self._latch_stop_unix
        if (
            status.get("latch_detail") is not None
            and held is not None
            and abs(held - since) <= abs(stop_unix - since)
        ):
            return False
        status["latch_detail"] = dict(detail)
        self._latch_stop_unix = stop_unix
        return True

    def _failure_detail_near(
        self, now: float, kind_label: str
    ) -> tuple[dict[str, Any] | None, float | None]:
        """The latest ``kind_label`` stop's detail and arrival, if within the window (lock held)."""
        last = self._last_stop_by_kind.get(kind_label)
        if last is None:
            return None, None
        ts, detail = last
        if detail is None or not _within_latch_window(ts, now):
            return None, None
        return dict(detail), ts

    def set_world_pose(self, x: float, y: float, yaw: float) -> None:
        """Record where this robot's map sits in its scene's shared ``world`` (openral-pro#99).

        Set once at start for a robot of a scene with several robots (``openral deploy fleet``):
        its map starts at its ``base_pose``. Lands in ``topics.world_pose`` and in
        ``/api/mission`` as ``world_pose``; a one-robot deploy never sets it.

        Example:
            >>> store = TelemetryStore()
            >>> store.set_world_pose(0.0, 2.0, -1.5708)
            >>> store.snapshot()["topics"]["world_pose"]
            {'x': 0.0, 'y': 2.0, 'yaw': -1.5708, 'frame': 'world'}
        """
        with self._lock:
            self._topics["world_pose"] = {
                "x": float(x),
                "y": float(y),
                "yaw": float(yaw),
                "frame": "world",
            }
            payload = self._snapshot_locked()
        self._publish(payload)

    def record_safety_failure(
        self,
        *,
        kind_label: str,
        severity_label: str,
        evidence_json: str,
        rskill_id: str,
        trace_id: str,
        stamp_unix: float,
    ) -> bool:
        """Record one safety-kernel ``FailureTrigger`` for the console's trace.

        Called from ``SafetyStatusSubscriber``'s spin thread for every message on
        ``/openral/failure/safety``. The one-line ``text`` is built here, not in the
        console, so its wording changes with the dashboard rather than a console release.
        Each new stop is also an event-log row (the ``safety_failure`` slot keeps only
        the latest). A stop with the previous one's kind, severity and skill, within
        ``_SAFETY_FAILURE_COALESCE_S`` of the run's last stop, and with a ``collision_kind``
        the run already has a row for, only bumps the latest row's ``repeats``: no new row,
        no event, and no fan-out unless it becomes a latch's cause (``latch_detail``, with
        its own detail). A ``collision_kind`` the run has no row for yet (a peer stop after
        a world stop, #793) opens a new row. Whether the kernel is latched is the
        ``safety_status`` slot's to say; a stop's severity does not tell (a place-advisory
        refusal is ``SEVERITY_ABORT`` and never latches).

        Args:
            kind_label: The ``kind`` constant's name (e.g. ``"kind_collision"``).
            severity_label: The ``severity`` constant's name (e.g. ``"severity_fail"``).
            evidence_json: The serialized ``openral_core.FailureEvidence``.
            rskill_id: The skill the kernel stopped, if known.
            trace_id: W3C traceparent for correlation, if any.
            stamp_unix: ``header.stamp`` as Unix seconds.

        Returns:
            ``True`` for a new row, ``False`` when it was folded into the previous one.
        """
        now = time.time()
        # The coalescing window runs on a monotonic clock: a wall-clock step back
        # must not stretch it. ``now`` stays the display stamp.
        mono = time.monotonic()
        detail = _stop_detail(evidence_json)
        collision_kind = str((detail or {}).get("collision_kind") or "")
        key = (kind_label, severity_label, rskill_id)
        repeat_payload: dict[str, Any] | None = None
        with self._lock:
            run = self._safety_failure_run
            run_kinds: frozenset[str] = frozenset()
            if run is not None and run[0] == key and mono - run[2] < _SAFETY_FAILURE_COALESCE_S:
                run_kinds = run[1]
            # A peer stop after a world stop (same kind, severity, skill) is a new row (#793).
            repeat = collision_kind in run_kinds
            self._last_stop_by_kind[kind_label] = (now, detail)
            if repeat:
                prev = self._topics["safety_failure"]
                self._safety_failure_run = (key, run_kinds, mono)
                self._topics["safety_failure"] = {**prev, "repeats": prev["repeats"] + 1}
                # A latch landing more than the window after the row's first stop still
                # takes this repeat's own detail, which is near it: fan that out only.
                if self._backfill_latch_detail(detail, kind_label, now):
                    repeat_payload = self._snapshot_locked()
        if repeat:
            if repeat_payload is not None:
                self._publish(repeat_payload)
            return False
        try:
            text = _safety_failure_text(kind_label, evidence_json, rskill_id)
        except Exception as exc:  # reason: a text bug must not drop the stop; the row stays
            _logger.warning("dashboard.safety_failure_text_failed", error=repr(exc))
            text = f"{kind_label.removeprefix('kind_')} safety stop (text failed: {exc!r})"
        kind = kind_label.removeprefix("kind_")
        severity = severity_label.removeprefix("severity_")
        entry = {
            "kind": kind,
            "severity": severity,
            "detail": detail,
            "rskill_id": rskill_id,
            "trace_id": trace_id,
            "stamp_unix": float(stamp_unix),
            "text": text,
            "repeats": 0,
            # Same clock as the reasoner ticks the console interleaves this with.
            "ts_unix": now,
        }
        with self._lock:
            # Set with the row it describes, so a concurrent repeat never sees a
            # marker without its row.
            self._safety_failure_run = (key, run_kinds | {collision_kind}, mono)
            self._topics["safety_failure"] = entry
            self._backfill_latch_detail(detail, kind_label, now)
            self._append_event(
                TelemetryEvent(
                    ts_unix=now,
                    kind=_SAFETY_FAILURE_EVENT,
                    title=f"safety stop · {text}",
                    attrs={
                        "kind": kind,
                        "severity": severity,
                        "rskill_id": rskill_id,
                        "trace_id": trace_id,
                    },
                    severity="error" if severity in ("fail", "abort") else "warn",
                )
            )
            payload = self._snapshot_locked()
        self._publish(payload)
        return True

    def set_perception_detections(
        self,
        *,
        camera: str,
        detections: list[dict[str, Any]],
        model_id: str,
        frame_width: int,
        frame_height: int,
        stamp_unix: float,
        flip_180: bool = False,
    ) -> None:
        """Record one `kind: detector` result as a camera overlay.

        Fed by ``PerceptionOverlaySubscriber`` from the live
        ``/openral/perception/objects`` topic, whose payload is an
        ``openral_core.ObjectsMetadata`` JSON document. Lands under
        ``topics["perception"]["overlays"][camera]["detections"]``, beside the
        ``cameras`` bucket the same card already renders, so the frontend draws
        boxes over the matching MJPEG tile with no second fetch.

        ``camera`` is a ``SensorSpec`` *name* (the wire's ``sensor_id``), which
        is the same namespace as ``openral.sensors.source`` — that shared key is
        what binds an overlay to a camera tile.

        Args:
            camera: The camera the boxes belong to (``ObjectsMetadata.sensor_id``).
            detections: One dict per box, each carrying ``label``,
                ``confidence``, ``bbox_xyxy``, ``det_id`` and ``contour``
                (``[[x, y], ...]`` in the same pixel frame as ``bbox_xyxy``, or
                ``None`` for a box-only detector).
            model_id: The producing detector rSkill, shown on the tile so an
                operator can tell *which* skill drew this.
            frame_width: Source-frame width the boxes are expressed in. The
                displayed thumbnail is an aspect-preserving shrink of it, so the
                renderer scales by ratio rather than assuming a size.
            frame_height: Source-frame height, same role.
            stamp_unix: The SOURCE image stamp (copied through the detector from
                the frame it ran on), as Unix seconds — this is what makes a
                stale overlay detectable instead of a lie.
            flip_180: Whether the dashboard's display copy of this camera is
                rotated 180° (the ``OPENRAL_DASHBOARD_FLIP_180`` convention).
                Detectors consume the RAW topic, so when the tile is flipped the
                renderer must rotate the boxes to match or they land mirrored.
        """
        with self._lock:
            overlays = self._topics["perception"].setdefault("overlays", {})
            entry = overlays.setdefault(str(camera), {})
            entry["detections"] = {
                "boxes": [dict(d) for d in detections],
                "model_id": str(model_id),
                "frame_width": int(frame_width),
                "frame_height": int(frame_height),
                "stamp_unix": float(stamp_unix),
                "flip_180": bool(flip_180),
                "ts_unix": time.time(),
            }
            payload = self._snapshot_locked()
        self._publish(payload)

    def set_perception_masks(
        self,
        *,
        camera: str,
        masks: list[dict[str, Any]],
        rskill_id: str,
        stamp_unix: float,
        flip_180: bool = False,
    ) -> None:
        """Record one `kind: segmenter` result as a camera overlay.

        The segmenter contract is ``openral_msgs/srv/SegmentInView``: **plural**
        ``sensor_msgs/Image`` mono8 masks at the source frame's own resolution,
        ordered area-ascending, with a parallel ``mask_scores_advisory``. Each
        entry here is one decoded mask — ``png_b64`` (an LA PNG whose alpha *is*
        the mask, ready to tint), ``width``, ``height`` and the advisory score.

        The scores are carried for display only and are deliberately never used
        to rank or filter: the segmenter's own IoU estimate has been measured
        scoring a whole-tablecloth mask at 0.977, so the service documents them
        as advisory and this store keeps them that way. The masks arrive in the
        producer's area-ascending order and are rendered in it.

        Args:
            camera: The camera id the masks belong to (the service's ``camera``
                response field — a ``SensorSpec`` name, not a tf frame).
            masks: One dict per mask: ``png_b64``, ``width``, ``height``, and
                ``score_advisory`` (``None`` when the producer sent none).
            rskill_id: The producing segmenter rSkill, shown on the tile.
            stamp_unix: The attach instant the masks describe, as Unix seconds.
            flip_180: As for ``set_perception_detections``.
        """
        with self._lock:
            overlays = self._topics["perception"].setdefault("overlays", {})
            entry = overlays.setdefault(str(camera), {})
            entry["masks"] = {
                "masks": [dict(m) for m in masks],
                "rskill_id": str(rskill_id),
                "stamp_unix": float(stamp_unix),
                "flip_180": bool(flip_180),
                "ts_unix": time.time(),
            }
            payload = self._snapshot_locked()
        self._publish(payload)

    def subscribe(self) -> asyncio.Queue[dict[str, Any]]:
        """Register an asyncio queue that receives every state update.

        The caller (the SSE endpoint) awaits ``queue.get()`` in a loop
        and must call ``unsubscribe`` when the client disconnects.
        Bounded at ``_SUBSCRIBER_QUEUE_SIZE``; if a slow client
        causes the queue to fill the oldest delta is dropped so the
        producer never blocks.
        """
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=_SUBSCRIBER_QUEUE_SIZE)
        with self._lock:
            self._subscribers.append(queue)
            self._sub_loops[id(queue)] = loop
        return queue

    def unsubscribe(self, queue: asyncio.Queue[dict[str, Any]]) -> None:
        """Drop a subscriber's queue. Safe to call twice or with an unknown queue."""
        with self._lock:
            with contextlib.suppress(ValueError):
                self._subscribers.remove(queue)
            self._sub_loops.pop(id(queue), None)

    # ── Internal helpers ───────────────────────────────────────────────

    def _record_span(self, span: Span) -> None:
        attrs = _attrs_to_dict(list(span.attributes))
        duration_ms = _ns_to_ms(span.end_time_unix_nano - span.start_time_unix_nano)
        ts_unix = span.end_time_unix_nano / 1_000_000_000.0
        card = _SpanCard(
            name=span.name,
            ts_unix=ts_unix,
            duration_ms=duration_ms,
            attrs=attrs,
            status_code=int(span.status.code),
            status_message=span.status.message or "",
        )
        # Headline cards: latest-wins by family.
        family = _classify_span(span.name)
        if family is not None:
            self._cards[family] = card

        # Latch identity-style attrs (slow-changing config/identity values)
        # so the dashboard's Identity card shows them whatever span they
        # rode in on.
        for key in _IDENTITY_KEYS:
            if key in attrs:
                self._identity[key] = attrs[key]

        # Topical routing — by span name, populate per-topic state buckets
        # with the dynamic fields the dashboard's cards will render.
        self._update_topics(span.name, attrs, ts_unix, duration_ms)

        # Trace anchor: always remember the most-recent trace_id so the
        # dashboard can deep-link to Jaeger.
        trace_id_hex = span.trace_id.hex() if span.trace_id else ""
        if trace_id_hex:
            self._topics["trace"]["latest_trace_id"] = trace_id_hex
            self._topics["trace"]["latest_ts_unix"] = ts_unix
            # Index full spans by trace_id for `openral replay` (bag↔OTel replay).
            self._index_span(span, trace_id_hex, ts_unix, attrs)

        # Always append a one-line event so the operator sees the most recent
        # activity. Severity escalates on ERROR status; otherwise only the
        # headline spans get `info` and everything else lands in the
        # `debug` band, filterable and out of the way (see _HEADLINE_SPANS).
        if span.status.code == _STATUS_ERROR:
            severity = "error"
        elif _is_headline_span(span.name):
            severity = "info"
        else:
            severity = "debug"
        title = _summarise_span(span.name, attrs, duration_ms)
        if span.name == semconv.SPAN_REASONER_TICK and (detail := _reasoner_detail(attrs)):
            # The reasoner slot is latest-wins; the event row keeps every tick's why.
            title = f"{title} · {detail}"
        self._append_event(
            TelemetryEvent(
                ts_unix=ts_unix,
                kind=span.name,
                title=title,
                attrs=attrs,
                severity=severity,
            )
        )

        # Span events (e.g. estop_requested, safety_violation) get their
        # own event log entries with elevated severity. The title folds in the
        # event's salient attributes (e.g. WHY a skill failed) so the operator
        # reads the reason, not just the bare event name.
        for event in span.events:
            event_attrs = _attrs_to_dict(list(event.attributes))
            severity = _event_severity(event.name)
            # A skill_failure that lands WHILE the kernel is e-stop-latched is a
            # consequence of the stop — the in-flight goal is aborted and the
            # reasoner's retries are rejected because the kernel drops everything
            # until reset. That is the safety system working, not an independent
            # fault, so it reads as a warning rather than a red error. Genuine
            # failures (timeout / vram_insufficient / reward_plateau, which occur
            # when not latched) still surface as errors.
            if (
                severity == "error"
                and event.name == "openral.event.skill_failure"
                and self._topics["safety"].get("estopped")
            ):
                severity = "warn"
            self._append_event(
                TelemetryEvent(
                    ts_unix=event.time_unix_nano / 1_000_000_000.0,
                    kind=event.name,
                    title=_summarise_event(event.name, event_attrs),
                    attrs=event_attrs,
                    severity=severity,
                )
            )
            if event.name in _COUNTED_EVENTS:
                self._counters[event.name] += 1

    def _append_event(self, ev: TelemetryEvent) -> None:
        """Append to the main ring, and mirror non-debug events into a protected lane.

        Two protected lanes, sized independently so neither starves the
        other: the error lane (``_ERROR_EVENT_RING_SIZE`` — errors,
        e-stops, safety violations, skill failures) and the headline lane
        (``_HEADLINE_EVENT_RING_SIZE`` — routine info), on top of the
        main ring the high-rate debug stream cycles in seconds. Measured on
        a live `deploy sim`: the main ring held 201 rows, 193 of them
        `hal.read_state` (~7 s of history at 30 Hz); `world.scene_objects`
        alone at ~0.10/s cycles a single shared 64-slot lane in ~11 minutes
        of an idle scene, which is why routine info and safety events each
        need their own ring rather than sharing one.
        """
        self._events.append(ev)
        if ev.severity in _ERROR_SEVERITIES or ev.kind in _PROTECTED_EVENT_KINDS:
            self._error_events.append(ev)
        elif ev.severity != "debug":
            self._headline_events.append(ev)

    def _record_log(
        self, record: LogRecord, scope_name: str, identity: dict[str, Any] | None = None
    ) -> None:
        """Append one bridged OTLP ``LogRecord`` to the event ring (issue #318).

        ``identity`` (the resource's unit / org / site) is folded into the attrs, so a
        compliance record on the UI still names the machine it came from.
        """
        attrs = {**(identity or {}), **_attrs_to_dict(list(record.attributes))}
        ts_ns = record.time_unix_nano or record.observed_time_unix_nano
        ts_unix = ts_ns / 1_000_000_000.0 if ts_ns else time.time()
        body = _attr_value(record.body)
        title = str(body) if body is not None else scope_name
        self._append_event(
            TelemetryEvent(
                ts_unix=ts_unix,
                kind=scope_name,
                title=title,
                attrs=attrs,
                severity=_log_level(int(record.severity_number), record.severity_text),
            )
        )

    def _set_manifest(self, record: LogRecord) -> None:
        """Cache a robot-manifest log record's body; a malformed one keeps the last good one."""
        try:
            manifest = RobotManifest.model_validate_json(str(_attr_value(record.body)))
        except ValueError as exc:
            _logger.warning("dashboard.manifest_invalid", error=str(exc))
            return
        self._manifest = manifest
        self._manifest_rev += 1

    def _index_span(
        self, span: Span, trace_id_hex: str, ts_unix: float, attrs: dict[str, Any]
    ) -> None:
        """Append a span to the per-trace index, evicting the oldest trace at cap."""
        events_json: list[dict[str, Any]] = [
            {
                "name": e.name,
                "time_unix_ns": int(e.time_unix_nano),
                "attrs": _attrs_to_dict(list(e.attributes)),
            }
            for e in span.events
        ]
        indexed = _IndexedSpan(
            name=span.name,
            trace_id=trace_id_hex,
            span_id=span.span_id.hex() if span.span_id else "",
            parent_span_id=span.parent_span_id.hex() if span.parent_span_id else "",
            start_ns=int(span.start_time_unix_nano),
            end_ns=int(span.end_time_unix_nano),
            attrs=attrs,
            status_code=int(span.status.code),
            status_message=span.status.message or "",
            events=events_json,
        )
        bucket = self._spans_by_trace.get(trace_id_hex)
        if bucket is None:
            if len(self._spans_by_trace) >= _TRACE_INDEX_MAX_TRACES:
                oldest = next(iter(self._spans_by_trace))
                self._spans_by_trace.pop(oldest, None)
                self._trace_last_seen.pop(oldest, None)
            bucket = deque(maxlen=_TRACE_INDEX_MAX_SPANS)
            self._spans_by_trace[trace_id_hex] = bucket
        bucket.append(indexed)
        self._trace_last_seen[trace_id_hex] = ts_unix

    # ── F7 trace-query API ────────────────────────────────────────────

    def list_traces(self) -> list[dict[str, Any]]:
        """Return one record per indexed trace_id, most-recent first.

        Each entry is ``{trace_id, span_count, last_seen_unix}`` — the
        dashboard exposes this on ``/api/traces`` so ``openral replay`` can
        pick the right trace when the user does not pass ``--trace``.
        """
        with self._lock:
            items: list[tuple[str, deque[_IndexedSpan], float]] = [
                (tid, self._spans_by_trace[tid], self._trace_last_seen.get(tid, 0.0))
                for tid in self._spans_by_trace
            ]
        items.sort(key=lambda x: x[2], reverse=True)
        return [
            {"trace_id": tid, "span_count": len(bucket), "last_seen_unix": ts}
            for tid, bucket, ts in items
        ]

    def lookup_trace(self, trace_id: str) -> list[dict[str, Any]] | None:
        """Return every indexed span for ``trace_id`` in chronological order, or ``None``."""
        with self._lock:
            bucket = self._spans_by_trace.get(trace_id)
            if bucket is None:
                return None
            spans = sorted((s.to_json() for s in bucket), key=lambda s: s["start_unix_ns"])
        return spans

    def _update_topics(  # noqa: PLR0912, PLR0915  # reason: linear span-name dispatch; each arm sets a different topic slot. Splitting into per-span methods (as already done for slam.occupancy_grid / reasoner.tick) hurts the read-this-and-see-every-routed-family ergonomic that the operator-facing dashboard handlers benefit from.
        self, span_name: str, attrs: dict[str, Any], ts_unix: float, duration_ms: float
    ) -> None:
        """Route span attributes into per-topic dynamic-state buckets."""
        if span_name == "hal.read_state":
            names = attrs.get("openral.hal.joint.names")
            positions = attrs.get("openral.hal.joint.positions")
            # Only update when the span carries real joint data. Error-path spans
            # (where read_state() raised and record_joint_state never ran) close
            # without joint attributes; an unconditional update would overwrite
            # previously good names/positions with None, blanking the joint card.
            if names is not None and positions is not None:
                self._topics["robot_state"].update(
                    {
                        "ts_unix": ts_unix,
                        "duration_ms": duration_ms,
                        "names": names,
                        "positions": positions,
                        "velocities": attrs.get("openral.hal.joint.velocities"),
                        "efforts": attrs.get("openral.hal.joint.efforts"),
                        "limits_lo": attrs.get("openral.hal.joint.position_limits_lo"),
                        "limits_hi": attrs.get("openral.hal.joint.position_limits_hi"),
                        "stamp_ns": attrs.get("openral.hal.joint.stamp_ns"),
                    }
                )
        elif span_name == "hal.send_action":
            self._topics["commands"].update(
                {
                    "ts_unix": ts_unix,
                    "duration_ms": duration_ms,
                    "next_row": attrs.get("openral.hal.action.next"),
                    "dim": attrs.get("openral.hal.action.dim"),
                    "horizon": attrs.get("openral.hal.action.horizon"),
                    "applied": attrs.get("openral.hal.action.applied"),
                    "control_mode": attrs.get("openral.hal.control_mode"),
                    "gripper_position": attrs.get("openral.hal.gripper.position"),
                    "gripper_force_n": attrs.get("openral.hal.gripper.force_n"),
                }
            )
        elif span_name == "world_state.snapshot":
            # ee poses come in as `openral.hal.ee.pose.<name>` keys, flatten.
            ee_poses: dict[str, list[float]] = {}
            ee_prefix = "openral.hal.ee.pose."
            for k, v in attrs.items():
                if k.startswith(ee_prefix):
                    ee_poses[k[len(ee_prefix) :]] = list(v) if v is not None else []
            diag_keys = attrs.get("openral.world_state.diagnostics_keys") or []
            diag_vals = attrs.get("openral.world_state.diagnostics_values") or []
            diagnostics = dict(zip(diag_keys, diag_vals, strict=False))
            self._topics["world_state"].update(
                {
                    "ts_unix": ts_unix,
                    "components_stale": attrs.get("openral.world_state.components_stale"),
                    "has_latched_error": attrs.get("openral.world_state.has_latched_error"),
                    "battery_pct": attrs.get("openral.world_state.battery_pct"),
                    "ee_poses": ee_poses,
                    "diagnostics": diagnostics,
                }
            )
            # ee poses are also useful on the robot_state card.
            self._topics["robot_state"]["ee_poses"] = ee_poses
        elif span_name == "sensors.read_latest":
            source = str(attrs.get("openral.sensors.source", "unknown"))
            per_camera = self._topics["perception"].setdefault("cameras", {})
            entry: dict[str, Any] = {
                "ts_unix": ts_unix,
                "modality": attrs.get("openral.sensors.modality"),
                "encoding": attrs.get("openral.sensors.encoding"),
                "width": attrs.get("openral.sensors.width"),
                "height": attrs.get("openral.sensors.height"),
                "channels": attrs.get("openral.sensors.channels"),
                "age_ms": attrs.get("openral.sensors.age_ms"),
            }
            existing = per_camera.get(source, {})
            thumb = attrs.get("openral.sensors.thumbnail_jpeg_b64")
            if thumb:
                # Persist the thumb until a newer one arrives so the
                # card doesn't flicker between high-rate frames without
                # one and the low-rate frames that carry one.
                entry["thumbnail_jpeg_b64"] = thumb
            elif "thumbnail_jpeg_b64" in existing:
                entry["thumbnail_jpeg_b64"] = existing["thumbnail_jpeg_b64"]
            # Effective read rate as an EMA over inter-span intervals. The
            # tile's `age_ms` is frame age sampled at an arbitrary phase
            # against a free-running camera, so it sawtooths 0→period — a
            # smoothed rate is the steady number an operator actually wants.
            prev_ts = existing.get("ts_unix")
            if isinstance(prev_ts, (int, float)):
                dt = ts_unix - float(prev_ts)
                if dt > 0:
                    inst = 1.0 / dt
                    prev_fps = existing.get("fps")
                    entry["fps"] = (
                        0.8 * float(prev_fps) + 0.2 * inst
                        if isinstance(prev_fps, (int, float))
                        else inst
                    )
            per_camera[source] = entry
        elif span_name == "slam.occupancy_grid":
            # Live 2D SLAM occupancy map from slam_toolbox.
            # Bridge emits one span per /map message (1 Hz throttled
            # in `openral_runner.slam_bridge.SlamMapBridge`).
            self._topics["slam"].update(
                {
                    "ts_unix": ts_unix,
                    "frame_id": attrs.get("openral.slam.frame_id"),
                    "width": attrs.get("openral.slam.width"),
                    "height": attrs.get("openral.slam.height"),
                    "resolution_m": attrs.get("openral.slam.resolution_m"),
                    "origin_x": attrs.get("openral.slam.origin_x"),
                    "origin_y": attrs.get("openral.slam.origin_y"),
                    "png_b64": attrs.get("openral.slam.png_b64"),
                    "source_node": attrs.get("openral.slam.source_node"),
                    "robot_x": attrs.get("openral.slam.robot_x"),
                    "robot_y": attrs.get("openral.slam.robot_y"),
                    "robot_yaw": attrs.get("openral.slam.robot_yaw"),
                    "base_frame": attrs.get("openral.slam.base_frame"),
                    "footprint_radius_m": attrs.get("openral.slam.footprint_radius_m"),
                    "footprint_polygon": _reshape_xy_pairs(
                        attrs.get("openral.slam.footprint_polygon_xy")
                    ),
                }
            )
        elif span_name == "world.pointcloud":
            # Robot-frame octomap pointcloud render (one span per
            # accepted cloud, throttled in
            # ``openral_runner.world_cloud_bridge.WorldCloudBridge``).
            self._topics["pointcloud"].update(
                {
                    "ts_unix": ts_unix,
                    "frame_id": attrs.get("openral.world_cloud.frame_id"),
                    "n_points": attrs.get("openral.world_cloud.n_points"),
                    "png_b64": attrs.get("openral.world_cloud.png_b64"),
                    "source_node": attrs.get("openral.world_cloud.source_node"),
                    "range_max_m": attrs.get("openral.world_cloud.range_max_m"),
                }
            )
        elif span_name == "world.scene_objects":
            # Durable spatial-memory scene-object graph. One span per emit
            # (0.2 Hz from the Reasoner's preloaded map today). ``objects`` is a
            # decoded list of {id,label,x,y,z,frame_id,confidence,
            # last_seen_ns,observation_count,is_container,in_latest_batch}
            # dicts (passed through unchanged; ``in_latest_batch`` = seen in the
            # newest detection batch the world state ingested).
            object_list = attrs.get("openral.world_state.scene_objects.list")
            self._topics["scene_objects"].update(
                {
                    "ts_unix": ts_unix,
                    "count": attrs.get("openral.world_state.scene_objects.count"),
                    "frame_id": attrs.get("openral.world_state.scene_objects.frame_id"),
                    "source_node": attrs.get("openral.world_state.scene_objects.source_node"),
                    "objects": _parse_object_list(object_list),
                }
            )
        elif span_name == "rskill.chunk_inference":
            self._topics["inference"].update(
                {
                    "ts_unix": ts_unix,
                    "duration_ms": duration_ms,
                    "kind": attrs.get("inference.kind"),
                    "chunk_index": attrs.get("inference.chunk_index"),
                    "chunk_size": attrs.get("inference.chunk_size"),
                    "engine": attrs.get("inference.engine"),
                    "device": attrs.get("inference.device"),
                }
            )
        elif span_name == "safety.check":
            check_name = attrs.get("safety.check_name") or "(unknown)"
            severity = attrs.get("safety.severity", "info")
            ledger: dict[str, dict[str, Any]] = self._topics["safety"].setdefault("checks", {})
            ledger[str(check_name)] = {
                "ts_unix": ts_unix,
                "severity": severity,
                "kernel": attrs.get("safety.kernel"),
                "duration_ms": duration_ms,
            }
            self._topics["safety"]["latest_ts_unix"] = ts_unix
            # E-stop latch for the UI's E-STOP / Reset control. The kernel
            # drops every chunk while latched, reports a clean pass once
            # clear again, so this self-corrects after a reset without an
            # rclpy node. A clamp ("warning") is not a latch — flag untouched.
            #
            # Clean-pass value is "info" (never "ok" — no emitter sends it):
            # the C++ kernel sends `info` on a pass (lifecycle_kernel.cpp:721),
            # `warn` while latched (:461), `violation` on a drop (:583, :748);
            # the Python passthrough supervisor matches it. A pass from a real
            # kernel proves not-latched (`fault_latch_` gates it, returning
            # `estop_latched` early). A "null" kernel is excluded: older OpenRAL
            # versions emitted it from a check that always passed, so it is no
            # evidence of a clear.
            # Spans arrive in batches, seconds late: a pass whose check began before the
            # newest stop never clears it.
            began_unix = ts_unix - duration_ms / 1000.0
            if severity == "violation":
                self._topics["safety"]["estopped"] = True
                self._last_stop_unix = max(self._last_stop_unix, min(began_unix, time.time()))
            elif (
                severity == "info"
                and attrs.get(semconv.SAFETY_KERNEL) != semconv.SAFETY_KERNEL_NULL
                and began_unix >= self._last_stop_unix
            ):
                self._topics["safety"]["estopped"] = False
            if severity == "violation":
                # A violation must SURVIVE and STAND OUT: the generic per-span
                # event is severity "info" (the kernel span's status is OK —
                # dropping the action IS the kernel working) and the 30 Hz
                # hal.read_state stream evicts it from the 200-slot ring
                # within seconds (observed live: SO-101 self-collision e-stop
                # with zero dashboard trace). Two fixes: (a) a persistent
                # ``last_violation`` slot the next violation overwrites (the
                # per-check ledger row is reset by the next OK check), and
                # (b) a dedicated error-severity ``safety.violation`` event
                # + counter so the Event Log shows a red row while it lasts.
                violation = {
                    "ts_unix": ts_unix,
                    "check_name": check_name,
                    "drop_reason": attrs.get("safety.drop_reason"),
                    "violation_value": attrs.get("safety.violation_value"),
                    "collision_mode": attrs.get("safety.collision_mode"),
                    "rskill_id": attrs.get("rskill.id"),
                    "kernel": attrs.get("safety.kernel"),
                }
                self._topics["safety"]["last_violation"] = violation
                reason = violation["drop_reason"] or "envelope"
                value = violation["violation_value"]
                value_s = f" value={value:.4g}" if isinstance(value, (int, float)) else ""
                self._append_event(
                    TelemetryEvent(
                        ts_unix=ts_unix,
                        kind="safety.violation",
                        title=(
                            f"safety.violation · {check_name} · reason={reason}{value_s}"
                            f" · rskill={violation['rskill_id'] or '(unknown)'}"
                        ),
                        attrs=attrs,
                        severity="error",
                    )
                )
                # Reuse the counted-event key the dashboard's Safety counter
                # already reads (`cnt-safety` ← openral.event.safety_violation)
                # so the tally lights up without a UI change.
                self._counters["openral.event.safety_violation"] += 1
        elif span_name == "reasoner.tick":
            self._record_reasoner_tick(attrs, ts_unix, duration_ms)
        elif span_name == semconv.SPAN_DEPLOY_BRINGUP:
            node = attrs.get(semconv.BRINGUP_NODE)
            prev = self._topics["lifecycle"].get(node) if isinstance(node, str) else None
            # Newest by span time: a late-delivered older SUCCESS never hides a newer FAILURE.
            if isinstance(node, str) and (prev is None or ts_unix >= prev["ts_unix"]):
                self._topics["lifecycle"][node] = {
                    "transition": attrs.get(semconv.BRINGUP_TRANSITION),
                    "result": attrs.get(semconv.BRINGUP_RESULT),
                    "ts_unix": ts_unix,
                }

    def _record_reasoner_tick(
        self, attrs: dict[str, Any], ts_unix: float, duration_ms: float
    ) -> None:
        """Stash the latest ``reasoner.tick`` attributes for the dashboard card.

        ``openral_reasoner.ReasonerCore.tick`` emits one
        of these spans per orchestrator pass via
        ``openral_observability.reasoner_span``. The dashboard's
        Reasoner card reads the slot this writes (the Event Log carries
        the full history; this is the "headline latest" surface so the
        operator can see what the LLM just picked).
        """
        mission_raw = attrs.get("reasoner.mission_json")
        mission: Any = None
        if isinstance(mission_raw, str):
            try:
                mission = _finite_json(mission_raw)
            except json.JSONDecodeError:
                mission = None
        self._topics["reasoner"].update(
            {
                "ts_unix": ts_unix,
                "duration_ms": duration_ms,
                "tick_idx": attrs.get("reasoner.tick.idx"),
                "tool": attrs.get("reasoner.tool"),
                "rskill_id": attrs.get("reasoner.rskill_id"),
                "model": attrs.get("reasoner.model"),
                "force": attrs.get("reasoner.force"),
                "suppressed_reason": attrs.get("reasoner.suppressed_reason"),
                "error_kind": attrs.get("reasoner.error_kind"),
                "mission": mission,
                "tier": attrs.get(semconv.REASONER_TIER),
                "llm_s": attrs.get(semconv.REASONER_LLM_S),
                "inflight_skill": attrs.get(semconv.REASONER_INFLIGHT_SKILL),
                "inflight_state": attrs.get(semconv.REASONER_INFLIGHT_STATE),
                "message": attrs.get(semconv.REASONER_MESSAGE),
                "awaiting_operator": attrs.get(semconv.REASONER_AWAITING_OPERATOR),
                "operator_question": attrs.get(semconv.REASONER_OPERATOR_QUESTION),
                "detail": _reasoner_detail(attrs),
            }
        )

    def _record_metric(self, metric: Metric) -> None:
        which = metric.WhichOneof("data")
        if which is None:
            return
        unit = metric.unit or ""
        name = metric.name
        ts_unix = time.time()
        points: list[tuple[Any, float]] = []
        if which == "histogram":
            points = [
                (p, p.sum / p.count if p.count else 0.0) for p in metric.histogram.data_points
            ]
        elif which in ("sum", "gauge"):
            points = [
                (p, p.as_double if p.HasField("as_double") else float(p.as_int))
                for p in getattr(metric, which).data_points
            ]
        for point, value in points:
            if not math.isfinite(value):  # for the reason in ``_ANY_VALUE_DECODERS``
                continue
            labels = _attrs_to_dict(list(point.attributes))
            threshold, tdir = _pop_threshold(labels)
            series = self._series(name, which, unit, labels)
            if threshold is not None:
                series.threshold = threshold
                series.threshold_dir = tdir
            if which == "sum":
                series.cumulative = value
            series.samples.append((ts_unix, value))
            self._mirror_system_metric(name, labels, value, ts_unix)
        # exponential_histogram + summary are not emitted by OpenRAL today.

    def _mirror_system_metric(
        self, name: str, labels: dict[str, Any], value: float, ts_unix: float
    ) -> None:
        """Surface ``openral.system.*`` gauges on the System topic card."""
        if not name.startswith("openral.system."):
            return
        sys_bucket: dict[str, Any] = self._topics["system"]
        gpu_idx = labels.get("openral.system.gpu.index")
        if gpu_idx is not None:
            gpus: dict[int, dict[str, Any]] = sys_bucket.setdefault("gpus", {})
            entry = gpus.setdefault(int(gpu_idx), {})
            entry["name"] = labels.get("openral.system.gpu.name", entry.get("name", ""))
            entry["ts_unix"] = ts_unix
            if name.endswith(".memory_used_mb"):
                entry["memory_used_mb"] = value
            elif name.endswith(".memory_total_mb"):
                entry["memory_total_mb"] = value
            elif name.endswith(".utilization_pct"):
                entry["util_pct"] = value
        else:
            sys_bucket["ts_unix"] = ts_unix
            if name.endswith(".cpu.utilization_pct"):
                sys_bucket["cpu_util_pct"] = value
            elif name.endswith(".ram.used_mb"):
                sys_bucket["ram_used_mb"] = value
            elif name.endswith(".ram.total_mb"):
                sys_bucket["ram_total_mb"] = value

    def _series(self, name: str, kind: str, unit: str, labels: dict[str, Any]) -> _MetricSeries:
        key = f"{name}|" + ",".join(f"{k}={labels[k]}" for k in sorted(labels))
        series = self._metrics.pop(key, None)  # re-insert last: dict order is LRU order
        if series is None:
            series = _MetricSeries(name=name, kind=kind, unit=unit, labels=labels)
            if len(self._metrics) >= _METRIC_SERIES_MAX:
                self._metrics.pop(next(iter(self._metrics)))
        self._metrics[key] = series
        return series

    def _primary_service(self) -> str:
        """Pick a stable representative ``service.name`` for the Identity card.

        A deploy graph reports several services; last-write-wins made the card
        flicker. Prefer the composite ``openral.runtime`` (owns skill
        execution), then any non-HAL node, then the lexicographically-first —
        all deterministic, so the field stops flipping mid-run.
        """
        if not self._services:
            return ""
        if "openral.runtime" in self._services:
            return "openral.runtime"
        non_hal = sorted(s for s in self._services if not s.startswith("openral.hal."))
        if non_hal:
            return non_hal[0]
        return sorted(self._services)[0]

    def _merged_events(self) -> list[TelemetryEvent]:
        """Main ring + both protected lanes, deduped, most-recent first.

        Events evicted from the fast-cycling main ring survive in
        ``_error_events`` (errors, e-stops, safety violations, skill failures)
        or ``_headline_events`` (the `info` rows an operator reads), so the log
        always carries the last ``_ERROR_EVENT_RING_SIZE`` of the former and
        ``_HEADLINE_EVENT_RING_SIZE`` of the latter no matter how hard the debug
        stream floods the main ring. The lanes are separate so routine `info`
        cannot evict a safety event. Dedup is by object identity (the same event
        object is appended to the main ring and at most one lane).
        """
        seen: set[int] = set()
        merged: list[TelemetryEvent] = []
        for ev in (*self._events, *self._error_events, *self._headline_events):
            if id(ev) in seen:
                continue
            seen.add(id(ev))
            merged.append(ev)
        merged.sort(key=lambda e: e.ts_unix, reverse=True)
        return merged

    def _snapshot_locked(self) -> dict[str, Any]:
        return {
            "service_name": self._primary_service(),
            "services": sorted(self._services),
            "run_id": self._run_id,
            "run_mode": self._run_mode,
            "git_sha": self._git_sha,
            "last_ingest_ts": self._last_ingest_ts,
            "now_unix": time.time(),
            "identity": dict(self._identity),
            "topics": _deep_copy_topics(self._topics),
            "cards": {k: v.to_json() for k, v in self._cards.items()},
            "events": [e.to_json() for e in self._merged_events()],
            "counters": dict(self._counters),
            "metrics": [s.to_json() for s in self._metrics.values()],
            "manifest_rev": self._manifest_rev,
        }

    def _publish(self, payload: dict[str, Any]) -> None:
        # Copy under lock; the lock is already released in callers.
        with self._lock:
            subs = list(self._subscribers)
            loops = dict(self._sub_loops)
        for q in subs:
            loop = loops.get(id(q))
            if loop is None:
                continue
            loop.call_soon_threadsafe(_offer, q, payload)


def _offer(queue: asyncio.Queue[dict[str, Any]], payload: dict[str, Any]) -> None:
    """Best-effort enqueue: drop the oldest item if full so the producer never blocks."""
    if queue.full():
        with contextlib.suppress(asyncio.QueueEmpty):
            queue.get_nowait()
    with contextlib.suppress(asyncio.QueueFull):
        queue.put_nowait(payload)


def _deep_copy_topics(topics: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Shallow-deep copy: one level per topic so the JSON snapshot is a fresh tree."""
    out: dict[str, dict[str, Any]] = {}
    for topic, bucket in topics.items():
        # Use json round-trip to detach from store internals; bucket values
        # are plain dicts/lists/strings/numbers/floats so this is cheap.
        out[topic] = {k: _copy_nested(v) for k, v in bucket.items()}
    return out


def _copy_nested(v: Any) -> Any:
    if isinstance(v, dict):
        return {k: _copy_nested(x) for k, x in v.items()}
    if isinstance(v, list):
        return [_copy_nested(x) for x in v]
    return v


# ── Classification helpers ────────────────────────────────────────────────

# Attribute keys that describe latched / configuration state ("who is
# this run?"). They get hoisted into the dashboard's Identity card
# regardless of which span carries them.
_IDENTITY_KEYS: frozenset[str] = frozenset(
    {
        "openral.run.git_sha",
        "openral.hal.adapter",
        "openral.hal.robot.model",
        "openral.hal.control_mode",
        # Wire-level rows-per-ActionChunk message; NOT the policy chunk
        # length — every shipped adapter emits single-step Actions, so this
        # is structurally 1 on the ROS deploy path. Kept latched for
        # completeness but no longer rendered (the Identity strip shows
        # `inference.chunk_size` instead).
        "openral.hal.action.horizon",
        # rSkill identity ships under both the short `rskill.*` prefix
        # (semconv.RSKILL_ID / RSKILL_ROLE, emitted by every rskill span)
        # and the namespaced `openral.rskill.*` form (future emitters);
        # latch both so whichever a span carries wins.
        "openral.rskill.id",
        "openral.rskill.revision",
        "openral.rskill.role",
        "openral.rskill.action_horizon",
        "rskill.id",
        "rskill.role",
        # Safety kernel label rides on `safety.check` spans as
        # `safety.kernel` (semconv.SAFETY_KERNEL); the C++ kernel emits
        # "cpp", the Python passthrough node "passthrough".
        "safety.kernel",
        "inference.engine",
        "inference.device",
        # Actions the robot consumes per VLA inference (manifest
        # n_action_steps) — identity-stable per skill; rides on the runner's
        # per-tick inference span. This is the number the Identity strip's
        # "chunk size" pair renders.
        "inference.chunk_size",
    }
)

_HEADLINE_FAMILIES: dict[str, str] = {
    "rskill.execute": "rskill_execute",
    "rskill.tick": "rskill_tick",
    "rskill.activate": "rskill_activate",
    "rskill.configure": "rskill_configure",
    "rskill.chunk_inference": "inference",
    "safety.check": "safety",
    # Reward monitor assessment (query or critic tick); the rSkill
    # card renders the latest progress/success as a colour-banded bar.
    "reward.score": "reward_score",
    "hal.send_action": "hal_send_action",
    "hal.read_state": "hal_read_state",
    "sensors.read_latest": "sensors_read",
    "world_state.snapshot": "world_state",
    "slam.occupancy_grid": "slam_map",
    "reasoner.tick": "reasoner_tick",
    "sim.run": "sim_run",
    "sim.step": "sim_step",
    "cli.command": "cli_command",
}

_COUNTED_EVENTS = frozenset(
    {
        "openral.event.estop_requested",
        "openral.event.safety_violation",
        "openral.event.deadline_missed",
        "openral.event.sensor_stale",
        "openral.event.action_dropped",
        # Reasoner-published skill failures (vram_insufficient,
        # reward_plateau, unavailable, timeout, aborted). Tallied so the
        # dashboard's "skill failures" counter makes a failing run obvious.
        "openral.event.skill_failure",
    }
)

_ERROR_EVENTS = frozenset(
    {
        "openral.event.estop_requested",
        "openral.event.safety_violation",
        "openral.event.error_latched",
        "openral.event.skill_failure",
    }
)

_WARN_EVENTS = frozenset(
    {
        "openral.event.deadline_missed",
        "openral.event.sensor_stale",
        "openral.event.staleness_latched",
        "openral.event.action_dropped",
    }
)

# Event kinds that must ALWAYS survive the high-rate main-ring flood, even when
# their severity is only "warn". A skill_failure carries the reason the operator
# needs (aborted / rejected / timeout …); when it lands while e-stop-latched it
# is downgraded to a warning, but it must still leave a durable trace — a warn
# that gets evicted in seconds is the "counter goes up, no trace" bug. So these
# are mirrored into the protected lane regardless of severity.
# Event-log kind of a safety-kernel stop (``record_safety_failure``).
_SAFETY_FAILURE_EVENT = "safety.failure"
# A repeat of the last stop within this many seconds of its previous repeat folds into it.
_SAFETY_FAILURE_COALESCE_S = 5.0
# A latch and the kernel FailureTrigger that caused it arrive on two topics; a trigger this
# close (s, dashboard clock) to the latch's start, either side, is its stop detail.
_LATCH_EVIDENCE_WINDOW_S = 2.0

# How long after a stop a kernel status from before it may still reach the dashboard.
_STATUS_BEHIND_STOP_S = 2.0
# A kernel that was held up has handled what waited this long after its first status; statuses come
# one a second (``openral_core.stop_epoch.UnansweredReset``).
_KERNEL_HANDLED_S = 0.5


def _within_latch_window(stop_unix: float, latch_unix: float) -> bool:
    """Whether a kernel stop at ``stop_unix`` is the cause of a latch at ``latch_unix``.

    Either may come first (two topics); they belong together within
    ``_LATCH_EVIDENCE_WINDOW_S`` on the dashboard clock.

    Example:
        >>> _within_latch_window(100.0, 101.5), _within_latch_window(103.0, 100.0)
        (True, False)
    """
    return abs(stop_unix - latch_unix) <= _LATCH_EVIDENCE_WINDOW_S


_PROTECTED_EVENT_KINDS = frozenset(
    {
        "openral.event.skill_failure",
        _SAFETY_FAILURE_EVENT,
    }
)


def _classify_span(name: str) -> str | None:
    return _HEADLINE_FAMILIES.get(name)


def _event_severity(name: str) -> str:
    if name in _ERROR_EVENTS:
        return "error"
    if name in _WARN_EVENTS:
        return "warn"
    return "info"


def _summarise_event(name: str, attrs: dict[str, Any]) -> str:
    """One-line label for a span event, surfacing the 'why' an operator needs.

    Span events carry their reason as attributes, not in the name: a
    ``skill_failure`` event names only ``openral.event.skill_failure`` while its
    concrete state (``timeout`` / ``vram_insufficient`` / ``reward_plateau`` /
    ``aborted`` …) and the offending rSkill ride on
    ``openral.event.skill_failure.state`` / ``reasoner.rskill_id``. Without
    folding those into the title the dashboard event log + traces section show
    only the bare event name, so the operator can't see why the skill failed.
    Mirrors ``_summarise_span`` for spans.
    """
    short = name.rsplit(".", 1)[-1]  # openral.event.skill_failure -> skill_failure
    parts: list[str] = [short]
    state = attrs.get("openral.event.skill_failure.state")
    if state:
        parts.append(str(state))
    label = " · ".join(parts)
    rskill = attrs.get("reasoner.rskill_id")
    if rskill:
        label += f" ({rskill})"
    return label


# Fallback when an OTLP LogRecord carries no severity_number (0): map the
# free-text level. structlog/stdlib always sets the number, so this is
# defensive — but a malformed exporter must still bucket cleanly.
_TEXT_LEVEL_ALIASES: dict[str, str] = {
    "debug": "debug",
    "info": "info",
    "warn": "warn",
    "warning": "warn",
    "error": "error",
    "critical": "fatal",
    "fatal": "fatal",
}


def _log_level(severity_number: int, severity_text: str) -> str:
    """Map an OTLP ``SeverityNumber`` to the dashboard's event-log level.

    The UI renders five levels -- ``debug`` / ``info`` / ``warn`` /
    ``error`` / ``fatal``. OTLP severity numbers arrive in bands of four
    per level (DEBUG=5-8, INFO=9-12, ...); we collapse each band to its
    level name. TRACE (1-4) floors to ``debug`` (the lowest level the UI
    surfaces). An unset number (0) falls back to ``severity_text`` when it
    names a known level, else ``info``.
    """
    if severity_number >= _SEVERITY_FATAL_MIN:
        return "fatal"
    if severity_number >= _SEVERITY_ERROR_MIN:
        return "error"
    if severity_number >= _SEVERITY_WARN_MIN:
        return "warn"
    if severity_number >= _SEVERITY_INFO_MIN:
        return "info"
    if severity_number >= 1:  # DEBUG band (>=5) + TRACE (1-4) floor to debug.
        return "debug"
    return _TEXT_LEVEL_ALIASES.get(severity_text.strip().lower(), "info")


# LLM latency under this many seconds prints in ms: ``.1f`` would show "0.0s".
_DETAIL_MS_BELOW_S = 0.1

# The tick span's ``reasoner.tier`` in words: a bare "B" means nothing on a trace row.
_TIER_WORDS = {
    "A": "safety event",
    "B": "replan event",
    "C": "critic event",
    "D": "operator event",
    "heartbeat": "heartbeat",
}


def _reasoner_detail(attrs: dict[str, Any]) -> str | None:
    """One line saying why a tick did what it did, for the console's trace row.

    ``"<skill> <running|dispatching> · <tier> · <llm latency> · <suppressed/error> —
    <rationale>"``, each part only when present; ``None`` when there is nothing to say.
    A suppressed tick (``palette_empty``, ``retry_cap``) and an errored tick say so, so a
    retry-capped call's rationale never reads as the call that ran. Built here, not in
    the console, so its wording changes with the dashboard rather than with a console
    release. The rationale is the span's (already capped at
    ``semconv.REASONER_RATIONALE_MAX``, and present only where it may leave the host).
    """
    parts: list[str] = []
    if inflight := str(attrs.get(semconv.REASONER_INFLIGHT_SKILL) or "").rstrip("/"):
        state = attrs.get(semconv.REASONER_INFLIGHT_STATE) or "running"
        parts.append(f"{inflight.rsplit('/', 1)[-1]} {state}")
    if tier := attrs.get(semconv.REASONER_TIER):
        parts.append(_TIER_WORDS.get(str(tier), str(tier)))
    llm_s = attrs.get(semconv.REASONER_LLM_S)
    if isinstance(llm_s, int | float) and llm_s > 0:
        parts.append(f"{llm_s:.1f}s" if llm_s >= _DETAIL_MS_BELOW_S else f"{llm_s * 1000:.0f}ms")
    if suppressed := attrs.get(semconv.REASONER_SUPPRESSED_REASON):
        parts.append(f"suppressed: {suppressed}")
    if error_kind := attrs.get(semconv.REASONER_ERROR_KIND):
        parts.append(f"error: {error_kind}")
    line = " · ".join(parts)
    if rationale := " ".join(str(attrs.get(semconv.REASONER_RATIONALE) or "").split()):
        line = f"{line} — {rationale}" if line else rationale
    return line or None


_FAILURE_EVIDENCE: TypeAdapter[FailureEvidence] = TypeAdapter(FailureEvidence)
# The kernel's NaN-distance sentinel (collision.cpp): geometry it could not evaluate.
_DISTANCE_NOT_EVALUATED = -sys.float_info.max


def _signed(value: float, positive: str, negative: str) -> str:
    return f"{abs(value):.2f} m {positive if value >= 0 else negative}"


def _collision_text(ev: CollisionEvidence) -> list[str]:
    """``<link> hit <other> · <depth> mm deep · cell … · allowances …`` for one stop."""
    parts = [f"{ev.collision_kind} collision: {ev.link_a} hit {ev.link_b_or_object}"]
    if ev.min_distance_m == _DISTANCE_NOT_EVALUATED:
        parts.append("distance not evaluated")
    elif ev.min_distance_m < 0 and ev.depth_is_box_bound:
        # The bounding box over-states penetration (collision.hpp), so this is at most.
        parts.append(f"≤ {-ev.min_distance_m * 1000:.1f} mm deep (box bound)")
    elif ev.min_distance_m < 0:
        parts.append(f"{-ev.min_distance_m * 1000:.1f} mm deep")
    else:
        parts.append(f"{ev.min_distance_m * 1000:.1f} mm clearance")
    if ev.world_cell_center_m is not None:
        x, y, z = ev.world_cell_center_m
        parts.append(
            f"cell {_signed(x, 'forward', 'back')}, {_signed(y, 'left', 'right')}, "
            f"{_signed(z, 'up', 'down')} of the robot base"
        )

    def flag(name: str, on: bool | None, extra: str = "") -> str:
        return f"{name} {'?' if on is None else 'on' if on else 'off'}{extra}"

    source = f" ({ev.grasp_exemption_source})" if ev.grasp_exemption_source else ""
    parts.append(
        "allowances: "
        + ", ".join(
            (
                flag(
                    "place",
                    ev.place_allowance_active,
                    f" ({ev.place_target})" if ev.place_target else "",
                ),
                flag("grasp", ev.grasp_exemption_active, source),
                # The declaration, whoever applies it: the in-tree rule
                # (``workspace_contact_active``) reads false under an exemption provider.
                flag(
                    "workspace",
                    ev.workspace_contact_active
                    if ev.workspace_declaration_live is None
                    else ev.workspace_declaration_live,
                ),
            )
        )
    )
    return parts


def _stop_detail(evidence_json: str) -> dict[str, Any] | None:
    """``{kind, collision_kind, link, other, depth_m}`` of one kernel stop (``latch_detail``).

    This is ``/api/mission``'s ``latch_detail``. A collision names the robot link (or the
    ``attached:<id>`` carried object), what it touched, and its ``collision_kind``
    (``"self"``, ``"world"`` or ``"peer"``, so a peer stop reads apart from a world stop);
    ``depth_m`` is how far into it (``0.0`` when the pair still had clearance, ``None`` when
    no distance was evaluated). Another kind names the joint or end effector it reports, if
    any, with an empty ``other``, a ``None`` ``collision_kind`` and no depth. ``None`` when
    the evidence does not decode.

    Example:
        >>> ev = (
        ...     '{"kind": "collision", "collision_kind": "peer", "link_a": "attached:trk:2", '
        ...     '"link_b_or_object": "peer_voxel_17", "horizon_step": -1, '
        ...     '"min_distance_m": -0.0145}'
        ... )
        >>> d = _stop_detail(ev)
        >>> d["kind"], d["collision_kind"], d["link"], d["other"], d["depth_m"]
        ('collision', 'peer', 'attached:trk:2', 'peer_voxel_17', 0.0145)
        >>> _stop_detail('{"kind": "force", "joint_or_ee": "j2", "measured_n": 9, "limit_n": 5}')
        {'kind': 'force', 'collision_kind': None, 'link': 'j2', 'other': '', 'depth_m': None}
        >>> _stop_detail("not json") is None
        True
    """
    try:
        ev = _FAILURE_EVIDENCE.validate_json(evidence_json)
    except ValidationError:
        return None
    if isinstance(ev, CollisionEvidence):
        d = ev.min_distance_m
        return {
            "kind": "collision",
            "collision_kind": ev.collision_kind,
            "link": ev.link_a,
            "other": ev.link_b_or_object,
            "depth_m": None if d == _DISTANCE_NOT_EVALUATED else max(0.0, -d),
        }
    link = getattr(ev, "joint_or_ee", None) or getattr(ev, "ee_name", None) or ""
    return {
        "kind": str(ev.kind),
        "collision_kind": None,
        "link": str(link),
        "other": "",
        "depth_m": None,
    }


def _safety_failure_text(kind_label: str, evidence_json: str, rskill_id: str) -> str:
    """One line saying what the safety kernel stopped and why, for the trace row.

    Decodes ``evidence_json`` with the core ``FailureEvidence`` union; a payload that
    does not decode is shown raw (truncated) rather than dropped.
    """
    parts: list[str] = []
    try:
        ev = _FAILURE_EVIDENCE.validate_json(evidence_json) if evidence_json else None
    except ValidationError:
        ev = None
        parts.append(f"{kind_label.removeprefix('kind_')}: evidence={evidence_json[:120]!r}")
    if isinstance(ev, CollisionEvidence):
        parts.extend(_collision_text(ev))
    elif ev is not None:
        fields = {k: v for k, v in ev.model_dump(exclude_none=True).items() if k != "kind"}
        parts.append(f"{ev.kind}: " + ", ".join(f"{k}={v}" for k, v in fields.items() if v != []))
    elif not parts:
        parts.append(kind_label.removeprefix("kind_"))
    if rskill_id:
        parts.append(f"stopped {rskill_id.rsplit('/', 1)[-1]}")
    return " · ".join(parts)


def _summarise_span(name: str, attrs: dict[str, Any], duration_ms: float) -> str:
    """Build a one-line label for the event log."""
    parts: list[str] = [name]
    for key in (
        "rskill.id",
        "openral.skill.id",
        "openral.hal.adapter",
        "openral.sensors.modality",
        "safety.check_name",
        "openral.tick.idx",
        "inference.chunk_index",
        # A scene-objects row without the count reads as a bare name; with
        # it, a surviving (change-gated) row says what changed size-wise.
        semconv.WORLD_SCENE_OBJECTS_COUNT,
        # Without these a bringup row reads "deploy.bringup · 6203.4ms" and
        # does not say WHICH node held the graph up — the one question the
        # span exists to answer. With them the Event Log row is the whole
        # answer, which is why there is no separate bringup panel.
        semconv.BRINGUP_NODE,
        semconv.BRINGUP_TRANSITION,
    ):
        if key in attrs:
            parts.append(f"{key.rsplit('.', 1)[-1]}={attrs[key]}")
    parts.append(f"{duration_ms:.1f}ms")
    return " · ".join(parts)
