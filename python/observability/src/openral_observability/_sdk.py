"""SDK initialisation for tracing, metrics, and logging.

``configure_observability`` is idempotent: calling it twice with the same
arguments is a no-op.  Calling it with no endpoint (the default when the
``OTEL_EXPORTER_OTLP_ENDPOINT`` env var is unset) leaves the no-op default
``TracerProvider`` /
``MeterProvider`` in place — span and metric
helpers still work, they just emit nothing.

This is required behaviour: CI runs without an OTLP collector and must
not fail. Making observability a hard dependency of
the actuation path" as an anti-pattern; the no-op fallback enforces that.

``shutdown_observability`` flushes traces, metrics and logs and closes their
exporters. An ``atexit`` handler, registered on the first successful
configuration, does so for whatever is left, so even short-lived scripts that forget to call it
explicitly will still drain the BatchSpanProcessor /
PeriodicExportingMetricReader / BatchLogRecordProcessor before the
process exits. Callers are encouraged to invoke it explicitly in a
``finally`` block to get a deterministic shutdown ordering and a
non-zero exit code on flush failures.
"""

from __future__ import annotations

import atexit
import contextlib
import logging
import os
import sys
import threading
import time
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from typing import Any, Final, Literal, get_args
from urllib.parse import urlsplit
from weakref import WeakValueDictionary

import structlog
from openral_core.exceptions import ROSConfigError
from opentelemetry import metrics, trace
from opentelemetry._logs import set_logger_provider
from opentelemetry.context import Context
from opentelemetry.sdk._logs import LoggerProvider
from opentelemetry.sdk._logs.export import BatchLogRecordProcessor
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.metrics.export import PeriodicExportingMetricReader
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import ReadableSpan, Span, TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor, SpanExporter, SpanExportResult
from opentelemetry.sdk.trace.sampling import (
    ALWAYS_ON,
    ParentBased,
    Sampler,
    TraceIdRatioBased,
)

from openral_observability import semconv
from openral_observability.otlp import (
    build_exporter,
    credential_variables,
    otlp_protocol,
    without_password,
)

__all__ = [
    "configure_observability",
    "configure_worker_observability",
    "shutdown_observability",
]

_LOG = logging.getLogger(__name__)

_Signal = Literal["traces", "metrics", "logs"]
_SIGNALS: Final[tuple[_Signal, ...]] = get_args(_Signal)

_ENV_ENDPOINT = "OTEL_EXPORTER_OTLP_ENDPOINT"
_ENV_METRIC_INTERVAL_MS = "OPENRAL_OTEL_METRIC_INTERVAL_MS"
_DEFAULT_METRIC_INTERVAL_MS = 5_000
_ENV_SAMPLE_RATIO = "OPENRAL_OTEL_SAMPLE_RATIO"
_ENV_SPAN_SCHEDULE_DELAY_MS = "OPENRAL_OTEL_SPAN_SCHEDULE_DELAY_MS"
_DEFAULT_SPAN_SCHEDULE_DELAY_MS = 30

#: The exit gives a signal up when its collector has accepted nothing for this long:
_SLOW_S: Final = 10.0  # the exporters' default for one batch with all its retries
#: A ROS node has less: ``ros2 launch`` sends SIGTERM after 5 s.
_SLOW_NODE_S: Final = 3.5  # a request is under way
_GONE_NODE_S: Final = 1.5  # it refuses, and so does every retry
_SLOWEST_S: Final = 60.0  # OTEL_EXPORTER_OTLP_TIMEOUT counts up to here; some set milliseconds
_SHARED_S: Final = 10.0  # for the queues of an exporter that goes on, and that may keep filling
_RETRY_S: Final = 0.5  # between two attempts at exit
_HEAD_START_S: Final = 0.1  # of one signal before the next
_FOREVER_MS: Final = 24 * 3600 * 1000
_LAST_WORDS_S: Final = 0.3  # for the threads of a signal that was given up


def _protocol() -> Literal["grpc", "http/protobuf"]:
    """``otlp_protocol``, but gRPC with a warning when the variable names something else.

    A robot node must start even with a telemetry typo in its environment.
    """
    try:
        return otlp_protocol()
    except ROSConfigError as exc:
        structlog.get_logger(__name__).warning(
            "observability.unsupported_protocol", error=str(exc), used="grpc"
        )
        return "grpc"


def _load_exporters(
    protocol: Literal["grpc", "http/protobuf"] | None = None,
) -> tuple[type, type, type]:
    """Return the (span, metric, log) OTLP exporter classes.

    Picks gRPC by default and switches to HTTP when
    ``OTEL_EXPORTER_OTLP_PROTOCOL=http/protobuf`` is set (``_protocol``). The HTTP
    transport is what the in-tree `openral dashboard` speaks; without
    honouring the protocol env var, a user following the documented
    `OTEL_EXPORTER_OTLP_PROTOCOL=http/protobuf` recipe sees a stream
    of `StatusCode.UNAVAILABLE` exporter errors and no spans landing
    in the dashboard.

    Imports are deferred so the gRPC dep doesn't need to be importable
    when HTTP is selected and vice versa.
    """
    if (protocol or _protocol()) == "http/protobuf":
        from opentelemetry.exporter.otlp.proto.http._log_exporter import (
            OTLPLogExporter as _HttpLog,
        )
        from opentelemetry.exporter.otlp.proto.http.metric_exporter import (
            OTLPMetricExporter as _HttpMetric,
        )
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import (
            OTLPSpanExporter as _HttpSpan,
        )

        return _HttpSpan, _HttpMetric, _HttpLog

    from opentelemetry.exporter.otlp.proto.grpc._log_exporter import (
        OTLPLogExporter as _GrpcLog,
    )
    from opentelemetry.exporter.otlp.proto.grpc.metric_exporter import (
        OTLPMetricExporter as _GrpcMetric,
    )
    from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import (
        OTLPSpanExporter as _GrpcSpan,
    )

    return _GrpcSpan, _GrpcMetric, _GrpcLog


_lock = threading.Lock()
_service_name: str | None = None
_endpoint: str | None = None
_tracer_provider: TracerProvider | None = None
_meter_provider: MeterProvider | None = None
_logger_provider: LoggerProvider | None = None
_atexit_registered = False


class _Retries(threading.Event):
    """The shutdown event of one OTLP exporter, on which it also sleeps between two attempts.

    So the exit can wake it for a fresh attempt, and tell a collector that refuses from one
    that is slow.
    """

    def __init__(self) -> None:
        super().__init__()
        self.ending = threading.Event()
        self._refused = False
        self._accepted_at = 0.0
        self._refused_at: float | None = None  # first, since the last batch that was accepted
        self.lost = False
        self._waited = False
        self._exporter: Any = None  # reason: see `watch`
        self._timeout_s = 0.0

    def watch(self, exporter: Any) -> Any:  # reason: six exporter types without a common base
        """Take the place of ``exporter``'s own event, and note what is accepted."""
        # On the exporter itself, or on its HTTP client since OTel 1.45; the name varies too.
        for holder in (exporter, getattr(exporter, "_client", None)):
            self._timeout_s = float(getattr(holder, "_timeout", None) or self._timeout_s)
            for name, value in dict(getattr(holder, "__dict__", {})).items():
                if type(value) is threading.Event:
                    setattr(holder, name, self)
        self._exporter = exporter
        export = exporter.export

        def noting(*args: Any, **kwargs: Any) -> Any:  # reason: passed through
            accepted = False
            try:
                while True:
                    self._waited = False
                    result = export(*args, **kwargs)
                    accepted = result.name == "SUCCESS"
                    # The exporter stops where its next sleep would outlast its timeout. At
                    # exit no sleep is that long: go on until the exit gives up. It did not
                    # sleep at all where trying again is of no use.
                    if accepted or not self._waited or not self.ending.is_set():
                        return result
                    if self.wait(_RETRY_S):  # limited: an earlier call's shutdown clears `ending`
                        return result
            finally:  # OTel 1.39 raises
                self._refused = False
                if accepted:
                    self._accepted_at, self._refused_at = time.monotonic(), None
                elif self.ending.is_set():
                    self.lost = True

        exporter.export = noting
        return exporter

    def wait(self, timeout: float | None = None) -> bool:
        """The exporter's sleep after a failed attempt."""
        self._refused = self._waited = True
        if self._refused_at is None:
            self._refused_at = time.monotonic()
        if self.ending.is_set():
            if self.given_up:
                return True
            super().wait(_RETRY_S)
        else:
            self.ending.wait(timeout)
        if self.ending.is_set() and not self.is_set():
            self._reconnect()
        self._refused = False
        return self.is_set()

    def _reconnect(self) -> None:
        """Give gRPC a new channel: the old one refuses by itself for seconds to minutes.

        It must share nothing with the old one. OpenTelemetry (not 1.39) does so once, at its
        own first retry.
        """
        exporter = self._exporter
        if hasattr(exporter, "_initialize_channel_and_stub"):
            exporter._channel.close()
            exporter._channel_options += (("grpc.use_local_subchannel_pool", 1),)
            exporter._initialize_channel_and_stub()

    def set(self) -> None:
        super().set()
        self.ending.set()

    def end(self) -> None:
        """The exit begins: retry now, and soon after every refusal."""
        self.begin()
        self.lost = False
        self.ending.set()

    def begin(self) -> None:
        """Count the time without an accepted batch from now."""
        self._refused, self._refused_at, self._accepted_at = False, None, time.monotonic()

    @property
    def given_up(self) -> bool:
        """Whether the exit has waited long enough for this collector."""
        now, refused_at = time.monotonic(), self._refused_at
        waited_s = now - self._accepted_at
        if "--ros-args" not in sys.argv:
            return waited_s > max(_SLOW_S, min(self._timeout_s, _SLOWEST_S))
        gone = self._refused and refused_at is not None and now - refused_at > _GONE_NODE_S
        return gone or waited_s > _SLOW_NODE_S


@dataclass
class _Flushed:
    """An earlier call's part and its retries, which go on after this shutdown."""

    part: Any  # reason: as in `_Pipeline`
    retries: Any  # reason: `_Retries`; the earliest call's part is never a `_Flushed`
    lost: bool = False  # not at an end that the part survives
    began_at: float = 0.0

    def end(self) -> None:
        self.began_at = time.monotonic()
        if not self.retries.ending.is_set():
            self.retries.begin()
            self.retries.ending.set()  # wakes an exporter that sleeps until its next attempt
            self.retries.ending.clear()

    @property
    def given_up(self) -> bool:
        too_long = time.monotonic() - self.began_at > _SHARED_S
        return too_long or bool(self.retries.given_up)

    def shutdown(self) -> None:
        if not self.retries.ending.is_set():  # else its own shutdown flushes it
            self.part.force_flush()


class _SpanProcessor(BatchSpanProcessor):
    """Without the spans that began before their collector was added.

    What they hold (camera images, a model's words) was allowed for the collectors of that time.
    """

    def __init__(self, exporter: SpanExporter, schedule_delay_millis: float) -> None:
        super().__init__(exporter, schedule_delay_millis=schedule_delay_millis)
        self._open = WeakValueDictionary[int, Span]()  # by id; a clock can be set back

    def on_start(self, span: Span, parent_context: Context | None = None) -> None:
        self._open[span.get_span_context().span_id] = span

    def on_end(self, span: ReadableSpan) -> None:
        if span.context is not None and self._open.pop(span.context.span_id, None) is not None:
            super().on_end(span)


@dataclass(frozen=True)
class _Pipeline:
    """What one ``configure_observability`` call added for its collector."""

    service_name: str
    endpoint: str
    protocol: str
    #: By signal: the processor or reader, and its exporter's retries.
    parts: Mapping[str, tuple[Any, _Retries | _Flushed]]  # reason: no common base

    def is_at(self, endpoint: str, protocol: str) -> bool:
        """Whether this is the same collector; ``localhost`` and ``127.0.0.1`` are one."""
        return self.protocol == protocol and _place(self.endpoint) == _place(endpoint)


_pipelines: list[_Pipeline] = []  # not shut down yet
_closing: list[_Pipeline] = []  # a shutdown is under way: they still export
_latest: _Pipeline | None = None  # what `shutdown_observability` ends; once
_first_place: tuple[str | int | None, ...] | None = None


def configure_observability(
    *,
    service_name: str = "openral",
    endpoint: str | None = None,
    sample_ratio: float | None = None,
) -> bool:
    """Initialise OTel TracerProvider, MeterProvider, and LoggerProvider.

    Args:
        service_name: ``service.name`` resource attribute.
        endpoint: OTLP/gRPC endpoint (e.g. ``http://localhost:4317``).
            If ``None``, falls back to the ``OTEL_EXPORTER_OTLP_ENDPOINT``
            env var.  If still unset, the function returns ``False`` and
            leaves the default no-op providers in place.
        sample_ratio: Optional head-based sampling ratio for child spans
            without an explicit parent decision. ``None`` (the default)
            and ``1.0`` both mean ``ALWAYS_ON`` — every span exported.
            Values in ``(0, 1)`` install
            ``ParentBased(TraceIdRatioBased(ratio))``: spans inherit a
            parent's decision when one is in scope (so a cli.command
            sampled IN keeps its whole tick subtree), and untraced root
            spans are sampled at the given rate. Recommended for
            ``openral.run.mode == "hardware"`` to keep
            100 Hz over 24 h runs under the OTLP/gRPC headroom. Also
            reads ``OPENRAL_OTEL_SAMPLE_RATIO`` as a fallback.

    OpenTelemetry keeps the first global providers for good. So a later call adds its collector
    to them (``--dashboard`` beside a collector of one's own), with the first call's
    ``service_name`` and ``sample_ratio``. ``OTEL_EXPORTER_OTLP_HEADERS`` can hold a token: a
    call with another ``endpoint`` than the environment's or the first call's does not use it.
    ``shutdown_observability`` ends the latest call's.

    Returns:
        ``True`` if exporters were installed; ``False`` if no endpoint was
        resolved (no-op mode), or if an exporter cannot be made (logged).
    """
    global _service_name, _endpoint, _latest, _atexit_registered

    resolved = endpoint if endpoint is not None else os.environ.get(_ENV_ENDPOINT)
    with _lock:
        if resolved is None:
            if not _pipelines:  # else an earlier call's go on exporting
                _service_name = service_name
                _endpoint = None
            # No exporters, but the log floor still applies (see
            # ``apply_structlog_level_floor``): the stock structlog config
            # prints every DEBUG event, and a deploy runtime emits hundreds
            # per second. Re-applied on every no-endpoint call, not only the
            # first, so a changed ``OPENRAL_LOG_LEVEL`` takes effect instead
            # of the previous filtering wrapper staying installed.
            from openral_observability.logging import apply_structlog_level_floor

            apply_structlog_level_floor()
            return False
        protocol = _protocol()
        new = (service_name, resolved, protocol)
        if _latest and (_latest.service_name, _latest.endpoint, _latest.protocol) == new:
            return True

        served = next((p for p in _pipelines if p.is_at(resolved, protocol)), None)
        parts: dict[str, tuple[Any, _Retries | _Flushed]]  # reason: as in `_Pipeline`
        if served is not None:  # it has everything; the later call's shutdown only flushes
            flushed = {name: _Flushed(*part) for name, part in served.parts.items()}
            parts = {name: (part, part) for name, part in flushed.items()}
        else:
            retries = {name: _Retries() for name in _SIGNALS}
            built = _build_exporters(resolved, protocol, retries)
            if built is None:
                if not _pipelines:  # else an earlier call's go on exporting
                    _service_name = service_name
                    _endpoint = None
                from openral_observability.logging import apply_structlog_level_floor

                apply_structlog_level_floor()
                return False
            span_exporter, metric_exporter, log_exporter = built
        tracer_provider, meter_provider, logger_provider = _providers(service_name, sample_ratio)
        if served is None:
            span_processor = _SpanProcessor(
                _FailureCountingSpanExporter(span_exporter),
                schedule_delay_millis=_resolve_span_schedule_delay_ms(),
            )
            reader = PeriodicExportingMetricReader(
                metric_exporter, export_interval_millis=_resolve_metric_interval_ms()
            )
            log_processor = BatchLogRecordProcessor(log_exporter)
            tracer_provider.add_span_processor(span_processor)
            _add_reader(meter_provider, reader)
            logger_provider.add_log_record_processor(log_processor)
            parts = {
                name: (part, retries[name])
                for name, part in zip(
                    _SIGNALS, (span_processor, reader, log_processor), strict=True
                )
            }
        _latest = _Pipeline(service_name, resolved, protocol, parts)
        _pipelines.append(_latest)
        _service_name = service_name
        _endpoint = resolved

        # Install the structlog→OTel log bridge once both providers exist.
        # Imported lazily to avoid a circular dep at module import time.
        from openral_observability.logging import install_structlog_bridge

        install_structlog_bridge(logger_provider)

        # Start the host sampler so the dashboard's System health card sees
        # CPU / RAM / GPU. No-op when neither psutil nor pynvml is importable.
        from openral_observability.system_metrics import (
            start_system_metrics_collector,
        )

        start_system_metrics_collector()

        if not _atexit_registered:
            atexit.register(_shutdown_all)
            _atexit_registered = True
        return True


def _build_exporters(
    endpoint: str, protocol: Literal["grpc", "http/protobuf"], retries: Mapping[_Signal, _Retries]
) -> list[Any] | None:  # reason: three exporter types without a common base
    """The span, metric and log exporter for ``endpoint``, or ``None``, logged."""
    global _first_place

    # Also when it cannot be set up: the token is not for the next collector then.
    _first_place = _first_place or _place(endpoint)
    types = _load_exporters(protocol)
    named = os.environ.get(_ENV_ENDPOINT)
    headers_for = _place(named) if named else _first_place
    built: list[Any] = []
    try:
        with _env_headers(_place(endpoint) == headers_for):
            for name, cls in zip(_SIGNALS, types, strict=True):
                built.append(retries[name].watch(build_exporter(cls, endpoint, name, protocol)))
    except Exception as exc:  # reason: a credential provider may raise anything
        # A robot node starts without its telemetry then.
        # Only our own message is shown: another one may hold the endpoint's password.
        reason = str(exc) if isinstance(exc, ROSConfigError) else type(exc).__name__
        _LOG.error(
            "observability.exporter_failed: nothing is sent to this collector: %s. "
            "Check the OTEL_EXPORTER_OTLP_* and *_CREDENTIAL_PROVIDER variables",
            reason,
        )
        for exporter in built:
            exporter.shutdown()
        return None
    return built


def _providers(
    service_name: str, sample_ratio: float | None
) -> tuple[TracerProvider, MeterProvider, LoggerProvider]:
    """OpenTelemetry's global providers, installed for the first collector."""
    global _tracer_provider, _meter_provider, _logger_provider

    if _tracer_provider is None or _meter_provider is None or _logger_provider is None:
        resource = Resource.create({"service.name": service_name})
        # Not the providers' own exit handlers: they wait up to 30 s each for a dead
        # collector.
        _tracer_provider = TracerProvider(
            resource=resource, sampler=_resolve_sampler(sample_ratio), shutdown_on_exit=False
        )
        trace.set_tracer_provider(_tracer_provider)
        _meter_provider = MeterProvider(resource=resource, shutdown_on_exit=False)
        metrics.set_meter_provider(_meter_provider)
        _logger_provider = LoggerProvider(resource=resource, shutdown_on_exit=False)
        set_logger_provider(_logger_provider)
    return _tracer_provider, _meter_provider, _logger_provider


@contextlib.contextmanager
def _env_headers(wanted: bool) -> Iterator[None]:
    """Hide the exporters' header and credential variables from a constructor unless ``wanted``.

    An argument does not replace them in every OpenTelemetry version.
    """
    held = {} if wanted else {name: os.environ.pop(name) for name in credential_variables()}
    try:
        yield
    finally:
        os.environ.update(held)


def _add_reader(provider: Any, reader: Any) -> None:  # reason: the SDK's private parts
    """``MeterProvider.add_metric_reader``, which older OpenTelemetry versions do not have."""
    # No version puts it on the list that the provider's own `force_flush` goes through.
    for owner, name in ((provider, "_metric_readers"), (provider._sdk_config, "metric_readers")):
        if hasattr(owner, name):
            setattr(owner, name, (*getattr(owner, name), reader))
    if hasattr(provider, "add_metric_reader"):
        provider.add_metric_reader(reader)
        return
    from opentelemetry.sdk.metrics._internal.metric_reader_storage import MetricReaderStorage

    consumer = provider._measurement_consumer
    storage = MetricReaderStorage(
        provider._sdk_config,
        reader._instrument_class_temporality,
        reader._instrument_class_aggregation,
    )
    # Replaced, not changed: another thread may be going through it.
    consumer._reader_storages = {**consumer._reader_storages, reader: storage}
    reader._set_collect_callback(consumer.collect)


def _drop_reader(provider: Any, reader: Any) -> None:  # reason: the SDK's private parts
    """Undo ``_add_reader`` for a reader that has sent its last: it would go on counting."""
    for owner, name in ((provider, "_metric_readers"), (provider._sdk_config, "metric_readers")):
        if hasattr(owner, name):
            setattr(owner, name, tuple(r for r in getattr(owner, name) if r is not reader))
    consumer = provider._measurement_consumer
    consumer._reader_storages = {
        r: storage for r, storage in consumer._reader_storages.items() if r is not reader
    }


def configure_worker_observability(
    service_name: str,
    *,
    endpoint: str | None = None,
    sample_ratio: float | None = None,
) -> bool:
    """Bootstrap observability in a spawned worker so it joins the parent trace.

    The cross-process counterpart of ``configure_observability`` for a
    subprocess (the dispatcher, the future fleet supervisor). It does two
    things in order:

    1. Calls ``configure_observability`` so the worker gets its own OTLP
       pipeline and the structlog→OTel log bridge (logs and spans both
       ship to the collector with the worker's ``service.name``).
    2. Calls
       ``openral_observability.propagation.attach_traceparent_from_env``
       so the worker's root OTel context is the parent process's span —
       every span the worker opens, and every log line it stamps,
       carries the parent's ``trace_id``.

    The parent must propagate its active context into the child's
    environment: spawn the worker with ``env={**os.environ,
    **traceparent_env()}`` (see
    ``openral_observability.propagation.traceparent_env``); otherwise
    step 2 is a no-op and the worker starts a fresh, uncorrelated trace.

    Args:
        service_name: ``service.name`` resource attribute for the worker —
            give it a distinct value (e.g. ``"openral-dispatcher"``) so its
            spans are filterable from the parent's.
        endpoint: OTLP endpoint, forwarded to
            ``configure_observability``. ``None`` falls back to the
            ``OTEL_EXPORTER_OTLP_ENDPOINT`` env var (inherited from the
            parent), then to no-op mode.
        sample_ratio: Optional head-based sampling ratio, forwarded to
            ``configure_observability``. ``ParentBased`` sampling means
            the worker inherits the parent's sampling decision when the
            attached context carries one.

    Returns:
        Whatever ``configure_observability`` returns — ``True`` if
        exporters were installed, ``False`` for the no-op path. (The
        context attach in step 2 happens regardless, so trace correlation
        works even before an endpoint is configured.)

    Example:
        >>> from openral_observability import configure_worker_observability
        >>> # In a worker entrypoint, after the parent spawned us with
        >>> # env={**os.environ, **traceparent_env()}:
        >>> _ = configure_worker_observability("openral-dispatcher")
    """
    installed = configure_observability(
        service_name=service_name,
        endpoint=endpoint,
        sample_ratio=sample_ratio,
    )
    # Imported lazily to match the module's no-import-at-top-for-cycles style.
    from openral_observability.propagation import attach_traceparent_from_env

    attach_traceparent_from_env()
    return installed


class _FailureCountingSpanExporter(SpanExporter):
    """Wrap a span exporter and count the batches it fails to deliver.

    A collector that is silently dropping batches looks identical to a
    healthy one: the SDK swallows the failure, the dashboard just shows
    fewer spans, and there is no signal anywhere saying why. That is the
    exact failure ``openral.observability.export_failures`` exists to
    expose, and nothing was feeding it.

    Traces only, deliberately:

    * **Metrics** would be self-referential — the counter is itself
      exported by the reader whose failures it counts, so a total collector
      outage produces a count that can never be delivered.
    * **Logs** ride the same OTLP endpoint as traces, so a transport
      failure already shows up on the trace signal; a second counter would
      double-report one fault.

    Delegates every other method to the wrapped exporter, so it is
    transparent to ``BatchSpanProcessor`` (shutdown / force_flush).
    """

    def __init__(self, wrapped: SpanExporter) -> None:
        self._wrapped = wrapped

    @property
    def wrapped(self) -> SpanExporter:
        """The underlying exporter. Introspection unwraps one level here."""
        return self._wrapped

    def export(self, spans: Any) -> SpanExportResult:
        """Export, counting a non-SUCCESS result. Never raises on the count."""
        result = self._wrapped.export(spans)
        if result is not SpanExportResult.SUCCESS:
            with contextlib.suppress(Exception):
                from openral_observability import metrics as ral_metrics

                ral_metrics.get_observability_export_failures().add(
                    1, {semconv.LABEL_SIGNAL_KIND: "trace"}
                )
        return result

    def shutdown(self) -> None:
        self._wrapped.shutdown()

    def force_flush(self, timeout_millis: int = 30_000) -> bool:
        return bool(self._wrapped.force_flush(timeout_millis))


def _resolve_sampler(sample_ratio: float | None) -> Sampler:
    """Resolve the sampler from explicit arg + env, defaulting to ALWAYS_ON.

    Resolution order: explicit ``sample_ratio`` arg → ``OPENRAL_OTEL_SAMPLE_RATIO``
    env var → ``None`` (always-on). ``1.0`` is treated as always-on so
    common configurations don't pay the ``ParentBased`` indirection. Values
    outside ``(0, 1]`` fall back to always-on with a quiet WARN-equivalent
    so a typo doesn't accidentally drop every span.
    """
    if sample_ratio is None:
        raw = os.environ.get(_ENV_SAMPLE_RATIO)
        if raw is None:
            return ALWAYS_ON
        try:
            sample_ratio = float(raw)
        except ValueError:
            return ALWAYS_ON
    if sample_ratio >= 1.0 or sample_ratio <= 0.0:
        return ALWAYS_ON
    return ParentBased(root=TraceIdRatioBased(sample_ratio))


def _resolve_metric_interval_ms() -> int:
    raw = os.environ.get(_ENV_METRIC_INTERVAL_MS)
    if raw is None:
        return _DEFAULT_METRIC_INTERVAL_MS
    try:
        parsed = int(raw)
    except ValueError:
        return _DEFAULT_METRIC_INTERVAL_MS
    return parsed if parsed > 0 else _DEFAULT_METRIC_INTERVAL_MS


def _resolve_span_schedule_delay_ms() -> int:
    """Resolve the BatchSpanProcessor flush interval in milliseconds.

    Defaults to ``_DEFAULT_SPAN_SCHEDULE_DELAY_MS`` (30 ms, ~33 Hz) so a
    local dashboard refreshes at ~25 Hz instead of the OTel default 5 s
    batching. The flush rate is set ~1.3x the thumbnail rate (not equal to it):
    the dashboard keeps only the latest frame per batch, so a flush period equal
    to the emit period aliases and drops ~15% of frames; the headroom captures
    every frame.
    Production/cloud deployments that prefer coarser batching (less export
    traffic) raise ``OPENRAL_OTEL_SPAN_SCHEDULE_DELAY_MS``. Invalid /
    non-positive values fall back to the default (mirrors
    ``_resolve_metric_interval_ms``).
    """
    raw = os.environ.get(_ENV_SPAN_SCHEDULE_DELAY_MS)
    if raw is None:
        return _DEFAULT_SPAN_SCHEDULE_DELAY_MS
    try:
        parsed = int(raw)
    except ValueError:
        return _DEFAULT_SPAN_SCHEDULE_DELAY_MS
    return parsed if parsed > 0 else _DEFAULT_SPAN_SCHEDULE_DELAY_MS


def shutdown_observability() -> None:
    """Flush and shut down what the latest ``configure_observability`` call installed.

    Idempotent and safe to call when no exporter was installed (e.g. when
    ``OTEL_EXPORTER_OTLP_ENDPOINT`` was unset). Drains the
    BatchSpanProcessor, PeriodicExportingMetricReader, and
    BatchLogRecordProcessor queues so spans / metrics / logs reach the
    collector before the process exits. An earlier call's collector goes on, and ends at exit.

    The exporters' own retries held an exit for about 20 s, and ``ros2 launch`` kills after 10.
    (It sends SIGTERM, which ends most nodes, after 5.) So a signal (traces, metrics or logs)
    is given up, with a warning, once its collector has accepted nothing for ``_SLOW_S``. In a
    ROS node that is ``_SLOW_NODE_S``, or ``_GONE_NODE_S`` while the collector refuses. One that
    goes on accepting gets everything, however long it takes. Ctrl+C meanwhile is raised at the
    end, a second one at once. At exit on Python 3.12.0 and 3.12.1,
    which start no thread there, the signals go one after the other, and a collector that hangs
    holds each for the exporter's own 10 s.
    """
    global _latest

    with _lock:
        ended = [_latest] if _latest else []
        _latest = None
        _close(ended)
    _shut_down(ended)


def _shutdown_all() -> None:
    """The exit handler: everything not shut down yet."""
    others = [("traces", _tracer_provider), ("logs", _logger_provider)]
    # The providers themselves come last: somebody else may have added a processor to them.
    parts = {name: (provider, _Retries()) for name, provider in others if provider is not None}
    with _lock:
        ended = [*_pipelines, _Pipeline("", "", "", parts)]
        _close(ended)
    _shut_down(ended)


def _close(pipelines: list[_Pipeline]) -> None:
    """With the lock held: from here on nothing new is set up on these."""
    global _service_name, _endpoint

    _pipelines[:] = [p for p in _pipelines if p not in pipelines]
    _closing.extend(pipelines)
    if _pipelines:
        _service_name, _endpoint = _pipelines[-1].service_name, _pipelines[-1].endpoint
        return
    from openral_observability.system_metrics import stop_system_metrics_collector

    stop_system_metrics_collector(timeout_s=0.0)  # no wait: the image consent needs the lock


def _shut_down(pipelines: list[_Pipeline]) -> None:
    try:
        _flush_through_interrupts(pipelines)
    finally:
        with _lock:
            _closing[:] = [p for p in _closing if p not in pipelines]


def _flush_through_interrupts(pipelines: list[_Pipeline]) -> None:
    began = threading.Event()
    flushed = threading.Event()  # an interrupted `Thread.join` takes the thread for ended
    interrupted = False

    def flush() -> None:
        began.set()
        try:
            _flush(pipelines)
        finally:
            flushed.set()

    # Daemons: the process may end while an exporter still retries.
    try:
        threading.Thread(target=flush, name="otel-flush", daemon=True).start()
    except RuntimeError:  # Python 3.12.0 and 3.12.1 start no thread at exit
        _flush(pipelines, threaded=False)
        return
    except KeyboardInterrupt:  # `start` waits for the thread, and that wait was interrupted
        if not began.wait(1.0):
            raise
        interrupted = True
    while not flushed.is_set():
        try:
            flushed.wait()
        except KeyboardInterrupt:
            if interrupted:  # somebody insists: a slow collector can take long
                raise
            interrupted = True  # a deploy's Ctrl+C comes twice, from the terminal and the launch
    if interrupted:
        raise KeyboardInterrupt


def _flush(pipelines: list[_Pipeline], *, threaded: bool = True) -> None:
    running = []
    # Traces first: the metrics count what of them was refused at once.
    for signal in _SIGNALS:
        for pipeline in pipelines:
            if signal not in pipeline.parts:
                continue
            part, retries = pipeline.parts[signal]
            retries.end()
            thread = threading.Thread(
                target=_shut_down_part,
                args=(part, signal, pipeline.endpoint, threaded),
                daemon=True,
            )
            running.append((thread, retries, signal, pipeline.endpoint))
            if not threaded:
                thread.run()  # here and now
                continue
            thread.start()
            thread.join(_HEAD_START_S)  # one that hangs does not keep the next from being sent
    while any(thread.is_alive() and not retries.given_up for thread, retries, *_ in running):
        time.sleep(0.02)
    # A thread that writes to stderr while the interpreter ends can abort the process.
    quiet_at = time.monotonic() + _LAST_WORDS_S
    for thread, *_ in running:
        if threaded:
            thread.join(max(0.0, quiet_at - time.monotonic()))
    for thread, retries, signal, endpoint in running:
        if thread.is_alive() or retries.lost:
            _stderr().warning(
                "observability.flush_abandoned",
                signal=signal,
                collector=without_password(endpoint),
                detail="the collector did not take it; the last telemetry is lost",
            )


def _stderr() -> Any:  # reason: structlog's own type for a wrapped logger
    """Not ``structlog.get_logger``: that prints to stdout, after a command's JSON."""
    return structlog.wrap_logger(
        structlog.PrintLogger(sys.stderr),
        processors=[
            structlog.processors.add_log_level,
            structlog.processors.TimeStamper(fmt="iso"),
            # Not Rich's traceback: it prints local variables, and a URL can hold a password.
            structlog.dev.ConsoleRenderer(
                colors=False, exception_formatter=structlog.dev.plain_traceback
            ),
        ],
        wrapper_class=structlog.BoundLogger,
    )


def _shut_down_part(
    part: Any,  # reason: see `_Pipeline`
    signal: str,
    endpoint: str,
    threaded: bool,
) -> None:
    try:
        # OpenTelemetry's own limit is 30 s, and then the rest is dropped. `_flush` decides when.
        batches = getattr(part, "_batch_processor", None)
        if batches is not None and threaded:
            batches.shutdown(timeout_millis=_FOREVER_MS)
        if isinstance(part, PeriodicExportingMetricReader) and threaded:
            part.shutdown(timeout_millis=_FOREVER_MS)
        else:
            part.shutdown()
        if isinstance(part, PeriodicExportingMetricReader):
            with _lock:
                if _meter_provider is not None:
                    _drop_reader(_meter_provider, part)
    except Exception:  # reason: said here, and the others still hold telemetry
        _stderr().error(
            "observability.shutdown_failed",
            signal=signal,
            collector=without_password(endpoint),
            exc_info=True,
        )


def endpoints() -> set[str]:
    """Every collector this process exports to now."""
    with _lock:
        return {p.endpoint for p in (*_pipelines, *_closing) if p.endpoint} | (
            {_endpoint} if _endpoint else set()
        )


def _place(endpoint: str) -> tuple[str | int | None, ...]:
    """What tells two collectors apart: ``localhost`` and ``127.0.0.1`` are one.

    ``http`` and ``https`` are two: a token meant for https must not go over http.
    """
    try:
        url = urlsplit(endpoint if "//" in endpoint else f"http://{endpoint}")
        host = "localhost" if url.hostname in ("127.0.0.1", "::1") else url.hostname
    except ValueError:  # no URL at all: `build_exporter` refuses it
        return (endpoint,)
    port: str | int | None
    try:
        port = url.port or {"http": 80, "https": 443}.get(url.scheme)
    except ValueError:  # no number, as in gRPC's ``ipv4:1.2.3.4:4317``
        port = url.netloc
    return url.scheme, host, port, url.path.rstrip("/")
