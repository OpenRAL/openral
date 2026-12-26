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

``shutdown_observability`` flushes all three providers and shuts them
down. It is registered via ``atexit`` on first successful
configuration so even short-lived scripts that forget to call it
explicitly will still drain the BatchSpanProcessor /
PeriodicExportingMetricReader / BatchLogRecordProcessor before the
process exits. Callers are encouraged to invoke it explicitly in a
``finally`` block to get a deterministic shutdown ordering and a
non-zero exit code on flush failures.
"""

from __future__ import annotations

import atexit
import contextlib
import os
import threading
import time
from dataclasses import dataclass
from typing import Any, Final, Literal
from urllib.parse import urlsplit

import structlog
from openral_core.exceptions import ROSConfigError
from opentelemetry import metrics, trace
from opentelemetry._logs import set_logger_provider
from opentelemetry.sdk._logs import LoggerProvider
from opentelemetry.sdk._logs.export import BatchLogRecordProcessor
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.metrics.export import PeriodicExportingMetricReader
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor, SpanExporter, SpanExportResult
from opentelemetry.sdk.trace.sampling import (
    ALWAYS_ON,
    ParentBased,
    Sampler,
    TraceIdRatioBased,
)

from openral_observability import semconv
from openral_observability.otlp import exporter_kwargs, is_loopback_url, otlp_protocol

__all__ = [
    "configure_observability",
    "configure_worker_observability",
    "shutdown_observability",
]

_ENV_ENDPOINT = "OTEL_EXPORTER_OTLP_ENDPOINT"
_ENV_METRIC_INTERVAL_MS = "OPENRAL_OTEL_METRIC_INTERVAL_MS"
_DEFAULT_METRIC_INTERVAL_MS = 5_000
_ENV_SAMPLE_RATIO = "OPENRAL_OTEL_SAMPLE_RATIO"
_ENV_SPAN_SCHEDULE_DELAY_MS = "OPENRAL_OTEL_SPAN_SCHEDULE_DELAY_MS"
_DEFAULT_SPAN_SCHEDULE_DELAY_MS = 30

#: The exit gives a signal up when its collector has accepted nothing for this long:
_GONE_S: Final = 1.5  # it refuses, and so does every retry
_SLOW_S: Final = 3.5  # a request is under way; ``ros2 launch`` sends SIGTERM after 5 s
_RETRY_S: Final = 0.5  # between two attempts at exit
_HEAD_START_S: Final = 0.1  # of one signal before the next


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
        self.lost = False
        self._waited = False

    def watch(self, exporter: Any) -> Any:  # reason: six exporter types without a common base
        """Take the place of ``exporter``'s own event, and note what is accepted."""
        # On the exporter itself, or on its HTTP client since OTel 1.45; the name varies too.
        for holder in (exporter, getattr(exporter, "_client", None)):
            for name, value in dict(getattr(holder, "__dict__", {})).items():
                if type(value) is threading.Event:
                    setattr(holder, name, self)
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
                    if accepted or not self._waited or not self.ending.is_set() or self.wait():
                        return result
            finally:  # OTel 1.39 raises
                self._refused = False
                if accepted:
                    self._accepted_at = time.monotonic()
                elif self.ending.is_set():
                    self.lost = True

        exporter.export = noting
        return exporter

    def wait(self, timeout: float | None = None) -> bool:
        """The exporter's sleep after a failed attempt."""
        self._refused = self._waited = True
        if self.ending.is_set():
            if self.given_up:
                return True
            super().wait(_RETRY_S)
        else:
            self.ending.wait(timeout)
        self._refused = False
        return self.is_set()

    def set(self) -> None:
        super().set()
        self.ending.set()

    def end(self) -> None:
        """The exit begins: retry now, and soon after every refusal."""
        self._refused, self._accepted_at = False, time.monotonic()
        self.ending.set()

    @property
    def given_up(self) -> bool:
        """Whether the exit has waited long enough for this collector."""
        limit_s = _GONE_S if self._refused else _SLOW_S
        return time.monotonic() - self._accepted_at > limit_s


@dataclass(frozen=True)
class _Pipeline:
    """The providers of one ``configure_observability`` call, each with its exporter's retries."""

    service_name: str
    endpoint: str
    traces: tuple[TracerProvider, _Retries]
    metrics: tuple[MeterProvider, _Retries]
    logs: tuple[LoggerProvider, _Retries]
    protocol: str
    reader: PeriodicExportingMetricReader

    def is_at(self, endpoint: str, protocol: str) -> bool:
        """Whether this is the same collector; ``localhost`` and ``127.0.0.1`` are one."""
        return self.protocol == protocol and _place(self.endpoint) == _place(endpoint)


def _share_metrics(first: _Pipeline, later: _Pipeline) -> None:
    """Have ``later``'s reader send what ``first``'s collects.

    A meter provider takes no reader after its construction, and hands each value out once.
    """
    # reason: the SDK annotates this callback with arguments it does not pass
    source: Any = first.reader
    follower: Any = later.reader
    collect = source._collect
    latest: list[Any] = []  # reason: the SDK's own MetricsData
    fresh = threading.Event()

    def tee(reader: Any, **kwargs: Any) -> Any:  # reason: the SDK's own callback
        batch = collect(reader, **kwargs)
        latest[:] = [batch]
        fresh.set()
        return batch

    def follow(_reader: Any, **_kwargs: Any) -> Any:  # reason: as above
        first_retries = first.metrics[1]
        if later.metrics[1].ending.is_set() and not first_retries.is_set():
            fresh.clear()
            if not first_retries.ending.is_set():  # else its own last collection is under way
                threading.Thread(target=source.collect, daemon=True).start()
            fresh.wait(1.0)
        return latest.pop() if latest else None

    source._set_collect_callback(tee)
    follower._set_collect_callback(follow)


_pipelines: list[_Pipeline] = []  # not shut down yet
_first: _Pipeline | None = None  # its providers stay OTel's global ones, also when shut down


def _add(
    pipeline: _Pipeline, span_processor: BatchSpanProcessor, log_processor: BatchLogRecordProcessor
) -> None:
    global _first
    if _first is None:
        _first = pipeline
    elif not any(p.is_at(pipeline.endpoint, pipeline.protocol) for p in _pipelines):
        # The workload reports to the global providers: they send it here too.
        _first.traces[0].add_span_processor(span_processor)
        _share_metrics(_first, pipeline)
        _first.logs[0].add_log_record_processor(log_processor)
    _pipelines.append(pipeline)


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

    A later call with another endpoint adds that collector to the first (``--dashboard`` beside a
    collector of one's own); ``shutdown_observability`` ends the latest one.

    Returns:
        ``True`` if exporters were installed; ``False`` if no endpoint was
        resolved (no-op mode).
    """
    global \
        _service_name, \
        _endpoint, \
        _tracer_provider, \
        _meter_provider, \
        _logger_provider, \
        _atexit_registered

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
        if any((p.service_name, p.endpoint, p.protocol) == new for p in _pipelines):
            return True

        resource = Resource.create({"service.name": service_name})

        span_exporter_cls, metric_exporter_cls, log_exporter_cls = _load_exporters(protocol)
        insecure = {"insecure": True} if protocol == "grpc" else {}
        retries = (_Retries(), _Retries(), _Retries())
        span_exporter = retries[0].watch(
            span_exporter_cls(**exporter_kwargs(resolved, "traces", protocol), **insecure)
        )
        metric_exporter = retries[1].watch(
            metric_exporter_cls(**exporter_kwargs(resolved, "metrics", protocol), **insecure)
        )
        log_exporter = retries[2].watch(
            log_exporter_cls(**exporter_kwargs(resolved, "logs", protocol), **insecure)
        )

        sampler = _resolve_sampler(sample_ratio)
        # Not the providers' own exit handlers: they wait up to 30 s each for a dead collector.
        tracer_provider = TracerProvider(resource=resource, sampler=sampler, shutdown_on_exit=False)
        span_processor = BatchSpanProcessor(
            _FailureCountingSpanExporter(span_exporter),
            schedule_delay_millis=_resolve_span_schedule_delay_ms(),
        )
        tracer_provider.add_span_processor(span_processor)
        trace.set_tracer_provider(tracer_provider)

        reader = PeriodicExportingMetricReader(
            metric_exporter, export_interval_millis=_resolve_metric_interval_ms()
        )
        meter_provider = MeterProvider(
            resource=resource, shutdown_on_exit=False, metric_readers=[reader]
        )
        metrics.set_meter_provider(meter_provider)

        logger_provider = LoggerProvider(resource=resource, shutdown_on_exit=False)
        log_processor = BatchLogRecordProcessor(log_exporter)
        logger_provider.add_log_record_processor(log_processor)
        set_logger_provider(logger_provider)

        _service_name = service_name
        _endpoint = resolved
        _tracer_provider = tracer_provider
        _meter_provider = meter_provider
        _logger_provider = logger_provider
        pipeline = _Pipeline(
            service_name,
            resolved,
            traces=(tracer_provider, retries[0]),
            metrics=(meter_provider, retries[1]),
            logs=(logger_provider, retries[2]),
            protocol=protocol,
            reader=reader,
        )
        _add(pipeline, span_processor, log_processor)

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
    collector before the process exits. An earlier call's providers go on: OpenTelemetry
    keeps the first ones as the global ones. All that are left are shut down at exit.

    The exporters' own retries held an exit for about 20 s, and ``ros2 launch`` kills after 10.
    (It sends SIGTERM, which ends most nodes, after 5.) So a signal (traces, metrics or logs)
    is given up, with a warning, once its collector has accepted nothing for ``_GONE_S`` while
    it refuses, or for ``_SLOW_S`` while a request is under way. One that goes on accepting
    gets everything. Ctrl+C meanwhile is raised at the end.
    """
    _shut_down(_pipelines[-1:])


def _shutdown_all() -> None:
    """The exit handler: everything not shut down yet."""
    _shut_down(_pipelines[:])


def _shut_down(pipelines: list[_Pipeline]) -> None:
    global _service_name, _endpoint, _tracer_provider, _meter_provider, _logger_provider

    try:
        _flush_through_interrupts(pipelines)
    finally:  # not before: until then `endpoints` must name them
        with _lock:
            _pipelines[:] = [p for p in _pipelines if p not in pipelines]
            if _pipelines:
                _service_name, _endpoint = _pipelines[-1].service_name, _pipelines[-1].endpoint
            _tracer_provider = None
            _meter_provider = None
            _logger_provider = None


def _flush_through_interrupts(pipelines: list[_Pipeline]) -> None:
    flushed = threading.Event()  # an interrupted `Thread.join` takes the thread for ended

    def flush() -> None:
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
    interrupted = False
    while not flushed.is_set():
        try:
            flushed.wait()
        except KeyboardInterrupt:  # a second Ctrl+C: the wait is short, the telemetry is not
            interrupted = True
    if interrupted:
        raise KeyboardInterrupt


def _flush(pipelines: list[_Pipeline], *, threaded: bool = True) -> None:
    # Stop the host sampler before draining the meter so the final tick
    # lands in the export batch instead of being dropped on shutdown.
    from openral_observability.system_metrics import stop_system_metrics_collector

    if len(pipelines) == len(_pipelines):  # else it goes on for the earlier ones
        stop_system_metrics_collector()

    running = []
    # Traces first: the metrics count what of them was refused at once.
    for signal in ("traces", "metrics", "logs"):
        for pipeline in pipelines:
            getattr(pipeline, signal)[1].end()
        # Latest first: the first one's providers also hold the processors of the later ones,
        # and would wait for them on the first one's time.
        for pipeline in reversed(pipelines):
            provider, retries = getattr(pipeline, signal)
            thread = threading.Thread(
                target=_shut_down_provider, args=(provider, signal, pipeline.endpoint), daemon=True
            )
            running.append((thread, retries, signal, pipeline.endpoint))
            if not threaded:
                thread.run()  # here and now
                continue
            thread.start()
            thread.join(_HEAD_START_S)  # one that hangs does not keep the next from being sent
    while any(thread.is_alive() and not retries.given_up for thread, retries, *_ in running):
        time.sleep(0.02)
    for thread, retries, signal, endpoint in running:
        if thread.is_alive() or retries.lost:
            structlog.get_logger(__name__).warning(
                "observability.flush_abandoned",
                signal=signal,
                collector=_host(endpoint),
                detail="the collector did not take it; the last telemetry is lost",
            )


def _shut_down_provider(
    provider: TracerProvider | MeterProvider | LoggerProvider, signal: str, endpoint: str
) -> None:
    try:
        provider.shutdown()
    except Exception:  # reason: said here, and the others still hold telemetry
        structlog.get_logger(__name__).error(
            "observability.shutdown_failed",
            signal=signal,
            collector=_host(endpoint),
            exc_info=True,
        )


def endpoints() -> set[str]:
    """Every collector this process exports to now."""
    with _lock:
        return {p.endpoint for p in _pipelines} | ({_endpoint} if _endpoint else set())


def _place(endpoint: str) -> tuple[str | None, str, str]:
    """What tells two collectors apart: ``localhost`` and ``127.0.0.1`` are one."""
    url = urlsplit(endpoint if "//" in endpoint else f"//{endpoint}")
    host = "loopback" if is_loopback_url(endpoint) else url.hostname
    return host, url.netloc.rpartition(":")[2], url.path.rstrip("/")


def _host(endpoint: str) -> str | None:
    """The host alone: a URL can hold a password."""
    return urlsplit(endpoint if "//" in endpoint else f"//{endpoint}").hostname
