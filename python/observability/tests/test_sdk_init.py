"""configure_observability honours the env var and is a no-op without it."""

from __future__ import annotations

import dataclasses
import os
from collections.abc import Iterator

import pytest
from openral_observability import (
    _sdk,
    configure_observability,
    shutdown_observability,
)


@pytest.fixture(autouse=True)
def _reset_sdk_state() -> Iterator[None]:
    """Wipe module-level provider state so each test starts from a no-op SDK."""
    _sdk._service_name = None
    _sdk._endpoint = None
    _sdk._tracer_provider = None
    _sdk._meter_provider = None
    _sdk._logger_provider = None
    yield
    shutdown_observability()
    _sdk._service_name = None
    _sdk._endpoint = None
    _sdk._tracer_provider = None
    _sdk._meter_provider = None
    _sdk._logger_provider = None


def test_no_op_when_env_unset(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OTEL_EXPORTER_OTLP_ENDPOINT", raising=False)
    assert configure_observability(service_name="test-no-op") is False


def test_idempotent_no_op(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OTEL_EXPORTER_OTLP_ENDPOINT", raising=False)
    assert configure_observability(service_name="test-idem") is False
    assert configure_observability(service_name="test-idem") is False


def test_endpoint_arg_overrides_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_ENDPOINT", "http://from-env:4317")
    # Explicit None falls back to env; explicit "" does not override.
    # We do not actually export here; we just assert the return value
    # signals "exporter installed" when an endpoint is resolved.
    assert configure_observability(service_name="test-env", endpoint=None) is True


def test_a_call_without_an_endpoint_does_not_lift_the_consent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The first call's providers still export to the public host."""
    from openral_observability.compliance import free_text_may_leave_host, images_may_leave_host

    for name in ("OTEL_EXPORTER_OTLP_ENDPOINT", "OPENRAL_TELEMETRY_IMAGE_CONSENT"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.delenv("OPENRAL_TELEMETRY_TEXT_CONSENT", raising=False)
    # On this machine, where nothing listens: only the name is public.
    assert configure_observability(service_name="test-a", endpoint="http://127.0.0.1:9") is True
    public = dataclasses.replace(_sdk._pipelines.pop(), endpoint="https://otlp.example.com")
    monkeypatch.setattr(_sdk, "_pipelines", [public])
    monkeypatch.setattr(_sdk, "_endpoint", public.endpoint)

    assert configure_observability(service_name="test-later") is False
    assert not images_may_leave_host()
    assert not free_text_may_leave_host()

    # Nor does a second collector on this machine.
    monkeypatch.setattr(_sdk, "_endpoint", "http://127.0.0.1:4318")
    assert not images_may_leave_host()


def test_a_later_collector_sees_no_credentials_of_the_first(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    names = (
        "OTEL_EXPORTER_OTLP_HEADERS",
        "OTEL_EXPORTER_OTLP_TRACES_HEADERS",
        "OTEL_PYTHON_EXPORTER_OTLP_HTTP_CREDENTIAL_PROVIDER",
    )
    for name in names:
        monkeypatch.setenv(name, "x")
    with _sdk._env_headers(wanted=False):
        assert not [name for name in names if name in os.environ]
    assert [os.environ[name] for name in names] == ["x"] * len(names)


def test_a_timeout_in_milliseconds_does_not_hold_the_exit_for_hours(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The OTLP specification has milliseconds, OpenTelemetry's Python exporters read seconds."""
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_TIMEOUT", "10000")
    assert configure_observability(service_name="test-ms", endpoint="http://127.0.0.1:9")
    retries = _sdk._pipelines[-1].parts["traces"][1]
    assert isinstance(retries, _sdk._Retries)
    retries.begin()
    retries._accepted_at -= 59.0
    assert not retries.given_up
    retries._accepted_at -= 2.0
    assert retries.given_up


def test_a_token_for_https_is_not_for_http() -> None:
    https, http = "https://otlp.example.com:4317", "http://otlp.example.com:4317"
    assert _sdk._place(https) != _sdk._place(http)
    assert _sdk._place(http) == _sdk._place("otlp.example.com:4317")  # gRPC's usual form
    assert _sdk._place("https://h") == _sdk._place("https://h:443/")
    assert _sdk._place("http://localhost") == _sdk._place("http://127.0.0.1")
    # Two programs can listen on one port of these two.
    assert _sdk._place("http://127.0.0.1") != _sdk._place("http://127.0.0.2")
    assert _sdk._place("ipv4:8.8.8.8:4317") != _sdk._place("ipv4:8.8.4.4:4317")


def test_shutdown_is_safe_when_unconfigured() -> None:
    """shutdown_observability() must be a no-op if no exporter was installed."""
    shutdown_observability()
    shutdown_observability()  # idempotent


def test_shutdown_ends_every_exporter(monkeypatch: pytest.MonkeyPatch) -> None:
    """After shutdown nothing is left to end, and shutdown() ran."""
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_ENDPOINT", "http://localhost:4317")
    assert configure_observability(service_name="test-shutdown") is True

    (pipeline,) = _sdk._pipelines

    shutdown_observability()

    assert _sdk._pipelines == []
    for _, retries in pipeline.parts.values():  # the exporters are closed
        assert isinstance(retries, _sdk._Retries)
        assert retries.is_set()
    # Calling shutdown again is harmless.
    shutdown_observability()


def test_a_closed_collector_counts_no_more(unused_tcp_port: int) -> None:
    """Each set-up left its reader behind, which went on adding up every later measurement."""
    provider = None
    for _ in range(3):
        configure_observability(
            service_name="test-cycle", endpoint=f"http://127.0.0.1:{unused_tcp_port}"
        )
        provider = _sdk._meter_provider
        assert provider is not None
        ((reader, _),) = [p.parts["metrics"] for p in _sdk._pipelines]
        assert list(provider._measurement_consumer._reader_storages) == [reader]
        shutdown_observability()

    assert provider is not None
    assert not provider._measurement_consumer._reader_storages
    assert not provider._sdk_config.metric_readers


def test_configure_starts_system_metrics_collector(monkeypatch: pytest.MonkeyPatch) -> None:
    """configure_observability must boot the host sampler so the dashboard's
    System health card receives CPU / RAM / GPU gauges. Without this wiring
    the card shows "no system metrics yet" — the bug behind this test.
    """
    pytest.importorskip("psutil")  # collector no-ops without psutil/pynvml.
    from openral_observability import system_metrics

    monkeypatch.setenv("OTEL_EXPORTER_OTLP_ENDPOINT", "http://localhost:4317")
    assert system_metrics._thread is None, "collector should start out idle"

    assert configure_observability(service_name="test-system-metrics") is True
    try:
        thread = system_metrics._thread
        assert thread is not None, "collector thread was never started"
        assert thread.is_alive(), "collector thread exited immediately"
    finally:
        shutdown_observability()

    assert system_metrics._thread is None, "shutdown must stop the collector"


def test_no_op_configure_does_not_start_collector(monkeypatch: pytest.MonkeyPatch) -> None:
    """When no endpoint is resolved, configure_observability is a no-op and
    must not spin up the sampler — otherwise a script with no OTel endpoint
    would still pay for a background psutil/pynvml loop.
    """
    from openral_observability import system_metrics

    monkeypatch.delenv("OTEL_EXPORTER_OTLP_ENDPOINT", raising=False)
    assert system_metrics._thread is None

    assert configure_observability(service_name="test-noop") is False
    assert system_metrics._thread is None


# ── Sampler resolution ──────────────────────────────────────────────────────


def test_resolve_sampler_default_always_on(monkeypatch: pytest.MonkeyPatch) -> None:
    """No arg, no env var → ALWAYS_ON."""
    from opentelemetry.sdk.trace.sampling import ALWAYS_ON

    monkeypatch.delenv("OPENRAL_OTEL_SAMPLE_RATIO", raising=False)
    assert _sdk._resolve_sampler(None) is ALWAYS_ON


def test_resolve_sampler_ratio_one_is_always_on(monkeypatch: pytest.MonkeyPatch) -> None:
    """``sample_ratio=1.0`` skips the ParentBased indirection for the common case."""
    from opentelemetry.sdk.trace.sampling import ALWAYS_ON

    monkeypatch.delenv("OPENRAL_OTEL_SAMPLE_RATIO", raising=False)
    assert _sdk._resolve_sampler(1.0) is ALWAYS_ON


def test_resolve_sampler_ratio_zero_falls_back_to_always_on(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A typo of ``0.0`` would drop every span — fall back to ALWAYS_ON instead."""
    from opentelemetry.sdk.trace.sampling import ALWAYS_ON

    monkeypatch.delenv("OPENRAL_OTEL_SAMPLE_RATIO", raising=False)
    assert _sdk._resolve_sampler(0.0) is ALWAYS_ON


def test_resolve_sampler_fractional_returns_parent_based(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``sample_ratio=0.1`` returns ``ParentBased(TraceIdRatioBased(0.1))``."""
    from opentelemetry.sdk.trace.sampling import ParentBased

    monkeypatch.delenv("OPENRAL_OTEL_SAMPLE_RATIO", raising=False)
    sampler = _sdk._resolve_sampler(0.1)
    assert isinstance(sampler, ParentBased)
    # ``ParentBased.get_description()`` carries the ratio in its
    # ``TraceIdRatioBased{0.100000}`` root rendering.
    assert "0.1" in sampler.get_description()  # type: ignore[no-untyped-call]  # reason: unannotated upstream


def test_resolve_sampler_reads_env_var(monkeypatch: pytest.MonkeyPatch) -> None:
    """When the arg is None, the env var drives the choice."""
    from opentelemetry.sdk.trace.sampling import ParentBased

    monkeypatch.setenv("OPENRAL_OTEL_SAMPLE_RATIO", "0.25")
    sampler = _sdk._resolve_sampler(None)
    assert isinstance(sampler, ParentBased)
    assert "0.25" in sampler.get_description()  # type: ignore[no-untyped-call]  # reason: unannotated upstream


def test_resolve_sampler_malformed_env_var_is_always_on(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A garbage value in the env var must not silently drop spans."""
    from opentelemetry.sdk.trace.sampling import ALWAYS_ON

    monkeypatch.setenv("OPENRAL_OTEL_SAMPLE_RATIO", "not-a-float")
    assert _sdk._resolve_sampler(None) is ALWAYS_ON


# ── Exporter selection (gRPC vs HTTP) ──────────────────────────────────────


def test_load_exporters_defaults_to_grpc(monkeypatch: pytest.MonkeyPatch) -> None:
    """When ``OTEL_EXPORTER_OTLP_PROTOCOL`` is unset, gRPC exporters are used."""
    from opentelemetry.exporter.otlp.proto.grpc._log_exporter import (
        OTLPLogExporter as GrpcLog,
    )
    from opentelemetry.exporter.otlp.proto.grpc.metric_exporter import (
        OTLPMetricExporter as GrpcMetric,
    )
    from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import (
        OTLPSpanExporter as GrpcSpan,
    )

    monkeypatch.delenv("OTEL_EXPORTER_OTLP_PROTOCOL", raising=False)
    span_cls, metric_cls, log_cls = _sdk._load_exporters()
    assert span_cls is GrpcSpan
    assert metric_cls is GrpcMetric
    assert log_cls is GrpcLog


def test_load_exporters_http_protobuf_picks_http(monkeypatch: pytest.MonkeyPatch) -> None:
    """``OTEL_EXPORTER_OTLP_PROTOCOL=http/protobuf`` selects the HTTP exporters.

    Required for `openral dashboard` — the dashboard speaks OTLP/HTTP, so a sim
    run that doesn't honour the protocol env var fails with
    ``StatusCode.UNAVAILABLE`` and no spans land in the UI.
    """
    from opentelemetry.exporter.otlp.proto.http._log_exporter import (
        OTLPLogExporter as HttpLog,
    )
    from opentelemetry.exporter.otlp.proto.http.metric_exporter import (
        OTLPMetricExporter as HttpMetric,
    )
    from opentelemetry.exporter.otlp.proto.http.trace_exporter import (
        OTLPSpanExporter as HttpSpan,
    )

    monkeypatch.setenv("OTEL_EXPORTER_OTLP_PROTOCOL", "http/protobuf")
    span_cls, metric_cls, log_cls = _sdk._load_exporters()
    assert span_cls is HttpSpan
    assert metric_cls is HttpMetric
    assert log_cls is HttpLog


def test_configure_http_protobuf_installs_http_span_processor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """End-to-end: configure with http/protobuf, verify HTTP span exporter wired."""
    from opentelemetry.exporter.otlp.proto.http.trace_exporter import (
        OTLPSpanExporter as HttpSpan,
    )

    monkeypatch.setenv("OTEL_EXPORTER_OTLP_ENDPOINT", "http://localhost:18765")
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_PROTOCOL", "http/protobuf")
    assert configure_observability(service_name="test-http") is True

    tracer_provider = _sdk._tracer_provider
    assert tracer_provider is not None
    # Walk the span processor chain to find the OTLP BatchSpanProcessor.
    found_http = False
    for proc in tracer_provider._active_span_processor._span_processors:
        exporter = getattr(proc, "span_exporter", None)
        # The OTLP exporter is wrapped by _FailureCountingSpanExporter so
        # dropped batches feed openral.observability.export_failures; unwrap
        # one level. The assertion below is unchanged — it still checks that
        # the HTTP transport is the one actually installed.
        exporter = getattr(exporter, "wrapped", exporter)
        if isinstance(exporter, HttpSpan):
            found_http = True
            break
    assert found_http, "expected an HTTP OTLPSpanExporter on the tracer provider"


def test_span_schedule_delay_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPENRAL_OTEL_SPAN_SCHEDULE_DELAY_MS", raising=False)
    assert _sdk._resolve_span_schedule_delay_ms() == 30


def test_span_schedule_delay_valid_override(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENRAL_OTEL_SPAN_SCHEDULE_DELAY_MS", "1000")
    assert _sdk._resolve_span_schedule_delay_ms() == 1000


def test_span_schedule_delay_invalid_falls_back(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENRAL_OTEL_SPAN_SCHEDULE_DELAY_MS", "not-a-number")
    assert _sdk._resolve_span_schedule_delay_ms() == 30


def test_span_schedule_delay_non_positive_falls_back(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENRAL_OTEL_SPAN_SCHEDULE_DELAY_MS", "0")
    assert _sdk._resolve_span_schedule_delay_ms() == 30
