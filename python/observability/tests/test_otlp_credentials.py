"""A collector's token goes to that collector, and never in clear text to others.

Real exporters and real servers on loopback. ``dns:///127.0.0.1`` and ``http://0x7f000001``
reach them too, but nothing in the name proves it: OpenRAL takes both for somebody else's.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

import grpc  # type: ignore[import-untyped,unused-ignore]  # reason: grpcio ships no types
import pytest
from openral_core.exceptions import ROSConfigError
from openral_observability import _sdk, otlp
from openral_observability.compliance import images_may_leave_host
from openral_observability.dashboard import attach
from openral_observability.dashboard.attach import spawn_dashboard
from openral_observability.dashboard.server import _spawn_child
from openral_observability.otlp import (
    clear_text_to_others,
    credential_variables,
    is_insecure,
    log_exporter,
    without_password,
)
from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import OTLPSpanExporter
from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import (
    ExportTraceServiceRequest,
    ExportTraceServiceResponse,
)
from opentelemetry.proto.collector.trace.v1.trace_service_pb2_grpc import (
    TraceServiceServicer,
    add_TraceServiceServicer_to_server,
)
from opentelemetry.sdk._logs.export import LogRecordExporter
from opentelemetry.util import _importlib_metadata

_TOKEN = "Bearer s3cret"


@pytest.fixture(autouse=True)
def with_a_token(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    otlp._warn_of_withheld.cache_clear()
    otlp._warn_of_tls.cache_clear()
    monkeypatch.setattr(sys, "argv", ["node", "--ros-args"])  # it waits 1.5 s for a dead one
    _as_in_a_new_process()
    for name in list(os.environ):
        if "_OTLP_" in name:
            monkeypatch.delenv(name)
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_HEADERS", "authorization=Bearer%20s3cret")
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_TRACES_HEADERS", "authorization=Bearer%20s3cret")
    yield
    _sdk.shutdown_observability()


def _as_in_a_new_process() -> None:
    """A later collector of one process is added to the first one's providers."""
    _sdk._service_name = _sdk._endpoint = _sdk._first_place = None
    _sdk._tracer_provider = _sdk._meter_provider = _sdk._logger_provider = None


@contextmanager
def _grpc_collector() -> Iterator[tuple[int, list[str | None]]]:
    tokens: list[str | None] = []

    class Traces(TraceServiceServicer):
        def Export(  # noqa: N802  # reason: the service's own name
            self, request: ExportTraceServiceRequest, context: grpc.ServicerContext
        ) -> ExportTraceServiceResponse:
            tokens.append(dict(context.invocation_metadata()).get("authorization"))
            return ExportTraceServiceResponse()

    server = grpc.server(ThreadPoolExecutor(2))
    add_TraceServiceServicer_to_server(Traces(), server)  # type: ignore[no-untyped-call]  # reason: generated code
    port = server.add_insecure_port("127.0.0.1:0")
    server.start()
    try:
        yield port, tokens
    finally:
        server.stop(None).wait()


@contextmanager
def _http_collector(redirect: str = "") -> Iterator[tuple[int, list[str | None]]]:
    tokens: list[str | None] = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            self.rfile.read(int(self.headers["Content-Length"]))
            if urlsplit(self.path).path.endswith(
                "/v1/traces"
            ):  # a proxy is asked for the whole URL
                tokens.append(self.headers["Authorization"])
            self.send_response(307 if redirect else 200)
            if redirect:
                self.send_header("Location", redirect)
            self.send_header("Content-Length", "0")
            self.end_headers()

        def log_message(self, format: str, *args: object) -> None:
            return None

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever)
    thread.start()
    try:
        yield server.server_port, tokens
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


@pytest.fixture
def behind_a_proxy(monkeypatch: pytest.MonkeyPatch) -> None:
    """Nobody listens there, so what goes to it does not arrive."""
    for name in ("no_proxy", "NO_PROXY", "no_grpc_proxy"):
        monkeypatch.delenv(name, raising=False)
    for name in ("http_proxy", "https_proxy", "all_proxy", "grpc_proxy"):
        monkeypatch.setenv(name, "http://127.0.0.1:9")
        monkeypatch.setenv(name.upper(), "http://127.0.0.1:9")


def _send_a_span(endpoint: str) -> None:
    _as_in_a_new_process()
    assert _sdk.configure_observability(service_name="test-token", endpoint=endpoint)
    provider = _sdk._tracer_provider  # the global one may be another test's
    assert provider is not None
    provider.get_tracer(__name__).start_span("a-span").end()
    assert provider.force_flush()
    _sdk.shutdown_observability()  # while its collector is still there


def _close(exporter: LogRecordExporter) -> None:
    exporter.shutdown()  # type: ignore[no-untyped-call]  # reason: OTel leaves it unannotated


def test_grpc_in_clear_text_to_others_has_no_token(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_INSECURE", "true")
    with _grpc_collector() as (port, tokens):
        _send_a_span(f"dns:///127.0.0.1:{port}")
    assert tokens == [None]
    assert caplog.text.count("telemetry.headers_withheld") == 1
    assert os.environ["OTEL_EXPORTER_OTLP_HEADERS"]  # hidden from the exporters only


def test_grpc_on_ones_own_network_keeps_the_token(caplog: pytest.LogCaptureFixture) -> None:
    with _grpc_collector() as (port, tokens):
        _send_a_span(f"127.0.0.1:{port}")
    assert tokens == [_TOKEN]
    assert "headers_withheld" not in caplog.text


@pytest.mark.parametrize(("host", "token"), [("0x7f000001", None), ("127.0.0.1", _TOKEN)])
def test_http_in_clear_text_to_others_has_no_token(
    monkeypatch: pytest.MonkeyPatch, host: str, token: str | None
) -> None:
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_PROTOCOL", "http/protobuf")
    with _http_collector() as (port, tokens):
        _send_a_span(f"http://{host}:{port}")
    assert tokens == [token]


@pytest.mark.parametrize(("host", "token"), [("0x7f000001", None), ("127.0.0.1", "Basic cjpw")])
def test_a_password_in_the_url_is_not_sent_in_clear_text_to_others(
    monkeypatch: pytest.MonkeyPatch, host: str, token: str | None, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_PROTOCOL", "http/protobuf")
    for name in credential_variables():
        monkeypatch.delenv(name)
    with _http_collector() as (port, tokens):
        _send_a_span(f"http://r:p@{host}:{port}")
    assert tokens == [token]
    assert "r:p@" not in caplog.text


@pytest.mark.parametrize(("host", "token"), [("0x7f000001", None), ("127.0.0.1", "Basic cjpw")])
def test_a_password_from_netrc_is_not_sent_in_clear_text_to_others(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, host: str, token: str | None
) -> None:
    """``requests`` adds it to a request without being asked."""
    netrc = tmp_path / "netrc"
    netrc.write_text(f"machine {host} login r password p\n")
    netrc.chmod(0o600)
    monkeypatch.setenv("NETRC", str(netrc))
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_PROTOCOL", "http/protobuf")
    for name in credential_variables():
        monkeypatch.delenv(name)
    with _http_collector() as (port, tokens):
        _send_a_span(f"http://{host}:{port}")
        if token is None:
            with pytest.raises(ROSConfigError, match="netrc"):
                log_exporter(f"http://{host}:{port}")
        else:
            _close(log_exporter(f"http://{host}:{port}"))
    assert tokens == [token]


@pytest.mark.usefixtures("behind_a_proxy")
def test_a_collector_on_ones_own_network_is_reached_without_the_proxy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """0.0.0.0 is on the own network and is not loopback."""
    with _grpc_collector() as (port, tokens):
        _send_a_span(f"0.0.0.0:{port}")
    assert tokens == [_TOKEN]
    _sdk.shutdown_observability()
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_PROTOCOL", "http/protobuf")
    with _http_collector() as (port, tokens):
        _send_a_span(f"http://0.0.0.0:{port}")
    assert tokens == [_TOKEN]


def test_a_redirect_is_not_followed_and_fails_the_export(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_PROTOCOL", "http/protobuf")
    with (
        _http_collector() as (elsewhere, reached),
        _http_collector(f"http://127.0.0.1:{elsewhere}/v1/traces?key=s3cret") as (port, tokens),
    ):
        _send_a_span(f"http://127.0.0.1:{port}")
    assert (tokens, reached) == ([_TOKEN], [])
    assert f"redirected to http://127.0.0.1:{elsewhere}/v1/traces (HTTP 307" in caplog.text
    assert "s3cret" not in caplog.text


def test_grpc_drops_the_user_of_the_address_and_says_so(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with _grpc_collector() as (port, tokens):
        _send_a_span(f"robot:hidden-pw@127.0.0.1:{port}")
    assert tokens == [_TOKEN]
    assert caplog.text.count("telemetry.user_ignored") == 1
    assert not _sdk.configure_observability(
        service_name="test-user", endpoint="robot:hidden/pw@127.0.0.1:4317"
    )
    assert "observability.exporter_failed" in caplog.text
    assert "hidden" not in caplog.text


@pytest.mark.parametrize(
    ("endpoint", "used"),
    [
        ("unixbot:pw@otelcol:4317", "otelcol:4317"),
        ("unix://user:pw@otelcol:4317", "unix://otelcol:4317"),
        ("unix:///run/a@b.sock", "unix:///run/a@b.sock"),
        ("unix:run/a@b.sock", "unix:run/a@b.sock"),
        ("unix-abstract:a@b", "unix-abstract:a@b"),
    ],
)
def test_only_a_unix_socket_keeps_what_is_before_an_at(endpoint: str, used: str) -> None:
    assert otlp._address(endpoint, "grpc") == used


@pytest.fixture
def provider(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    """A credential provider: an entry point of an installed package. The file of its code."""
    info = tmp_path / "otlp_provider_fixture-1.dist-info"
    info.mkdir()
    (info / "METADATA").write_text("Name: otlp-provider-fixture\nVersion: 1\n")
    (info / "entry_points.txt").write_text(
        "[opentelemetry_otlp_credential_provider]\nmine = otlp_provider_fixture:session\n"
    )
    monkeypatch.syspath_prepend(tmp_path)
    monkeypatch.delitem(sys.modules, "otlp_provider_fixture", raising=False)
    getattr(_importlib_metadata._original_entry_points_cached, "cache_clear", lambda: None)()
    monkeypatch.setenv("OTEL_PYTHON_EXPORTER_OTLP_HTTP_CREDENTIAL_PROVIDER", "mine")
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_PROTOCOL", "http/protobuf")
    return tmp_path / "otlp_provider_fixture.py"


@pytest.mark.parametrize(
    "hooks", ["{'response': []}", "{'response': lambda resp, **_: resp}", "{}"]
)
def test_the_session_of_a_credential_provider_is_kept(provider: Path, hooks: str) -> None:
    provider.write_text(
        "import requests\n"
        "def session():\n"
        "    made = requests.Session()\n"
        "    made.auth = ('r', 'p')\n"
        "    made.proxies = {'http': 'http://127.0.0.1:9'}\n"  # not for one's own network
        f"    made.hooks = {hooks}\n"
        "    return made\n"
    )
    with _http_collector() as (port, tokens):
        _send_a_span(f"http://127.0.0.1:{port}")
    assert tokens == ["Basic cjpw"]


def test_a_credential_provider_renews_its_token_in_its_own_way(provider: Path) -> None:
    """With the same session, through a redirect and the proxy."""
    with (
        _http_collector() as (proxy, renewed),
        _http_collector("http://0.0.0.0:9/v1/traces") as (moved, asked),
        _http_collector() as (port, tokens),
    ):
        provider.write_text(
            "import os, requests\n"
            "class Renewing(requests.Session):\n"
            "    def request(self, method, url, **more):\n"
            f"        if url.startswith('http://127.0.0.1:{port}/'):\n"
            f"            os.environ['http_proxy'] = 'http://127.0.0.1:{proxy}'\n"
            f"            os.environ['no_proxy'] = '127.0.0.1'\n"
            f"            self.post('http://127.0.0.1:{moved}/v1/traces', b'').raise_for_status()\n"
            "        return super().request(method, url, **more)\n"
            "session = Renewing\n"
        )
        with pytest.MonkeyPatch.context() as patch:
            for name in ("http_proxy", "no_proxy"):
                patch.setenv(name, "")
            _send_a_span(f"http://127.0.0.1:{port}")
    assert tokens == [_TOKEN]
    assert (len(asked), len(renewed)) == (1, 1)


def test_an_address_that_http_cannot_use_is_named_without_its_password(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_PROTOCOL", "http/protobuf")
    with pytest.raises(ROSConfigError, match="is not an http") as refused:
        log_exporter("robot:hidden-pw@otlp.example:4318")
    assert str(refused.value).startswith("'otlp.example:4318'")


@pytest.mark.parametrize(
    "endpoint",
    [
        "robot:hidden-pw@127.0.0.1:4318",
        "http://robot:hidden/pw@127.0.0.1:4318",
        "http://robot:hidden-pw@127.0.0.1:port",
        "http://robot:hidden-pw@[broken:4318",
    ],
)
def test_an_address_that_http_cannot_use_sends_nothing_and_shows_no_password(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, endpoint: str
) -> None:
    """Not for a node, and not for ``ship``, which exits 2."""
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_PROTOCOL", "http/protobuf")
    assert not _sdk.configure_observability(service_name="test-address", endpoint=endpoint)
    assert caplog.text.count("observability.exporter_failed") == 1
    with pytest.raises(ROSConfigError) as refused:
        log_exporter(endpoint)
    assert "hidden" not in caplog.text + str(refused.value)


@pytest.mark.parametrize("protocol", ["grpc", "http/protobuf"])
def test_a_token_for_another_collector_of_a_signal_is_not_sent(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, protocol: str
) -> None:
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_PROTOCOL", protocol)
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT", "https://otlp.example.com/v1/traces")
    with _grpc_collector() if protocol == "grpc" else _http_collector() as (port, tokens):
        here = f"http://127.0.0.1:{port}"
        _send_a_span(here)
        _sdk.shutdown_observability()
        same = here if protocol == "grpc" else f"HTTP://127.0.0.1:{port}/v1/traces"
        monkeypatch.setenv("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT", same)
        monkeypatch.setattr(_sdk, "_endpoint", None)
        _send_a_span(here)
    assert tokens == [None, _TOKEN]
    assert caplog.text.count("telemetry.headers_withheld") == 1
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_LOGS_ENDPOINT", "https://otlp.example.com/v1/logs")
    with pytest.raises(ROSConfigError, match="OTEL_EXPORTER_OTLP_LOGS_ENDPOINT"):
        log_exporter("http://127.0.0.1:4318")


@pytest.mark.parametrize("protocol", ["grpc", "http/protobuf"])
def test_the_compliance_log_is_not_shipped_with_a_token_in_clear_text(
    monkeypatch: pytest.MonkeyPatch, protocol: str
) -> None:
    """Nor without it: a record that a collector took under another tenant is not sent again."""
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_PROTOCOL", protocol)
    with pytest.raises(ROSConfigError, match="clear text"):
        log_exporter("http://otlp.example.com:4318")
    _close(log_exporter("https://otlp.example.com:4318"))
    _close(log_exporter("http://otelcol:4318"))
    for name in credential_variables():
        monkeypatch.setenv(name, "")
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_TRACES_HEADERS", "x-scope-orgid=traces-only")
    _close(log_exporter("http://otlp.example.com:4318"))


@pytest.mark.parametrize(
    ("endpoint", "asked", "insecure"),
    [
        ("otelcol:4317", None, False),
        ("otelcol:4317", "1", True),
        ("http://otelcol:4317", None, True),
        ("http://otelcol:4317", "false", False),
    ],
)
def test_the_compliance_log_goes_with_tls_unless_told_otherwise(
    monkeypatch: pytest.MonkeyPatch, endpoint: str, asked: str | None, insecure: bool
) -> None:
    if asked is not None:
        monkeypatch.setenv("OTEL_EXPORTER_OTLP_INSECURE", asked)
    exporter = log_exporter(endpoint)
    assert exporter._insecure is insecure  # type: ignore[attr-defined]  # reason: OTel's own
    _close(exporter)


def test_a_node_starts_without_the_provider_that_the_environment_names(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """The exporters look for it only with TLS."""
    monkeypatch.setenv("OTEL_PYTHON_EXPORTER_OTLP_GRPC_TRACES_CREDENTIAL_PROVIDER", "missing")
    monkeypatch.setenv("OTEL_PYTHON_EXPORTER_OTLP_GRPC_CREDENTIAL_PROVIDER", "missing")
    monkeypatch.setattr(_sdk, "_tracer_provider", None)
    assert not _sdk.configure_observability(
        service_name="test-provider", endpoint="otlp.example.com:4317"
    )
    assert _sdk._tracer_provider is None
    assert "observability.exporter_failed" in caplog.text


def test_a_node_starts_whatever_an_exporter_raises(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """OpenTelemetry's own error for this is a bare ``Exception``."""
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_COMPRESSION", "no-such-compression")
    assert not _sdk.configure_observability(service_name="test-any", endpoint="127.0.0.1:4317")
    assert "observability.exporter_failed" in caplog.text


def test_an_exporter_error_does_not_show_the_password(caplog: pytest.LogCaptureFixture) -> None:
    """The error of ``urlsplit`` for a full-width colon holds the whole address."""
    endpoint = "https://robot:s3cret@otlp.example.com\uff1a4317"
    assert not _sdk.configure_observability(service_name="test-shown", endpoint=endpoint)
    assert "observability.exporter_failed" in caplog.text
    assert "ValueError" in caplog.text
    assert "s3cret" not in caplog.text


def test_a_failed_second_collector_leaves_the_first_one_in_force(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The first still gets the telemetry, so its address decides about images."""
    monkeypatch.delenv("OPENRAL_TELEMETRY_IMAGE_CONSENT", raising=False)
    first = "https://0x7f000001:1"  # not certainly local, and nobody listens
    assert _sdk.configure_observability(service_name="test-first", endpoint=first)
    provider = _sdk._tracer_provider
    closed: list[OTLPSpanExporter] = []
    shutdown = OTLPSpanExporter.shutdown

    def noted(exporter: OTLPSpanExporter) -> None:
        closed.append(exporter)
        shutdown(exporter)

    monkeypatch.setattr(OTLPSpanExporter, "shutdown", noted)
    # The span exporter can be made, the metric exporter cannot.
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_METRICS_COMPRESSION", "no-such-compression")
    assert not _sdk.configure_observability(
        service_name="test-second", endpoint="https://0x7f000001:2"
    )
    assert _sdk._tracer_provider is provider
    assert not images_may_leave_host()
    assert [exporter._endpoint for exporter in closed] == ["0x7f000001:2"]
    assert _sdk.configure_observability(service_name="test-first", endpoint=first)
    assert _sdk._tracer_provider is provider


def test_a_first_collector_that_fails_does_not_leave_its_token_to_the_next(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_METRICS_COMPRESSION", "no-such-compression")
    assert not _sdk.configure_observability(endpoint="http://127.0.0.1:1")
    monkeypatch.delenv("OTEL_EXPORTER_OTLP_METRICS_COMPRESSION")

    def headers(endpoint: str) -> str:
        assert _sdk.configure_observability(endpoint=endpoint)
        retries = _sdk._pipelines[-1].parts["traces"][1]
        assert isinstance(retries, _sdk._Retries)
        sent = str(retries._exporter._headers)
        _sdk.shutdown_observability()
        return sent

    assert "s3cret" not in headers("http://127.0.0.1:2")
    assert "s3cret" in headers("http://127.0.0.1:1")


@pytest.mark.parametrize(
    ("protocol", "provider", "refused"),
    [
        ("grpc", "OTEL_PYTHON_EXPORTER_OTLP_GRPC_CREDENTIAL_PROVIDER", False),
        ("grpc", "OTEL_PYTHON_EXPORTER_OTLP_HTTP_CREDENTIAL_PROVIDER", False),
        ("http/protobuf", "OTEL_PYTHON_EXPORTER_OTLP_GRPC_LOGS_CREDENTIAL_PROVIDER", False),
        ("http/protobuf", "OTEL_PYTHON_EXPORTER_OTLP_HTTP_TRACES_CREDENTIAL_PROVIDER", False),
        ("http/protobuf", "OTEL_PYTHON_EXPORTER_OTLP_HTTP_LOGS_CREDENTIAL_PROVIDER", True),
        ("http/protobuf", "OTEL_PYTHON_EXPORTER_OTLP_HTTP_CREDENTIAL_PROVIDER", True),
    ],
)
def test_only_a_provider_that_the_exporter_asks_counts_as_a_token(
    monkeypatch: pytest.MonkeyPatch, protocol: str, provider: str, refused: bool
) -> None:
    for name in credential_variables():
        monkeypatch.delenv(name)
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_PROTOCOL", protocol)
    monkeypatch.setenv(provider, "somebody")
    if refused:
        with pytest.raises(ROSConfigError, match="clear text"):
            log_exporter("http://otlp.example.com:4318")
    else:
        _close(log_exporter("http://otlp.example.com:4318"))


@pytest.mark.parametrize(
    "endpoint",
    [
        "http://robot:s3/cret@otlp.example:4318",
        "http://robot:/s3cret@otlp.example:4318",
        "http://robot:12/s3cret@otlp.example:4318",  # 12 could be a port
        "http://robot:s3?cret@otlp.example:4318",
        "http://robot:s3#cret@otlp.example:4318",
        "http://robot:s3@x/cret@otlp.example:4318",
        "robot:s3/cret@otlp.example:4317",
        "http://robot:s3/cret@otlp.example/?to=a@b",
        "http://robot:s3/cret?a=b@otlp.example",
        "http://robot:12?s3=cret@otlp.example:4318",  # 12 could be a port
        "https://otlp.example/v1?to=ops@example.com",  # no password, but it looks the same
    ],
)
def test_an_endpoint_whose_password_cannot_be_told_apart_is_hidden(endpoint: str) -> None:
    assert without_password(endpoint) == otlp._HIDDEN


@pytest.mark.parametrize(
    ("endpoint", "shown"),
    [
        ("http://robot:s3@cret@otlp.example:4318/v1", "http://otlp.example:4318"),
        ("robot:s3cret@otlp.example:4317", "otlp.example:4317"),
        ("https://otlp.example:4318?api_key=s3cret", "https://otlp.example:4318"),
        ("dns:///otlp.example:4317?key=s3cret", "dns:///otlp.example:4317"),
        *(
            (same, same)
            for same in (
                "http://[fd00::1]:4318",
                "otelcol:4317",
                "dns:///otlp.example:4317",
                "http://[broken:4318",
                "",
            )
        ),
    ],
)
def test_an_endpoint_without_its_password(endpoint: str, shown: str) -> None:
    assert without_password(endpoint) == shown


@pytest.mark.parametrize(
    ("endpoint", "clear"),
    [
        ("HTTPS://otlp.example.com:4318", False),
        ("http://otel.localhost:4318", False),
        ("http://otelcol:4318", False),
        ("http://otlp.example.com:4318", True),
        ("http://[broken:4318", True),
        ("", True),
    ],
)
def test_who_may_read_what_goes_over_http(endpoint: str, clear: bool) -> None:
    """The deploy launch asks the same for the safety kernel's exporter."""
    assert clear_text_to_others(endpoint, "traces", "http/protobuf") is clear


@pytest.mark.parametrize(
    ("endpoint", "asked", "insecure"),
    [
        ("https://otelcol:4317", "true", False),
        ("http://otelcol:4317", None, True),
        ("otelcol:4317", None, True),
        ("otelcol:4317", "", True),  # empty is unset
        ("otelcol:4317", "false", False),
        ("http://otelcol:4317", "false", False),
        ("http://otlp.example.com:4317", None, True),
        ("otlp.example.com:4317", None, False),
        ("dns:///otlp.example.com:4317", None, False),
        ("otlp.example.com:4317", "True", True),
        ("http://otelcol:4317", "1", True),
        ("grpc://10.0.0.5:4317", None, True),  # the exporters drop such a scheme
        ("grpc://otlp.example.com:4317", None, False),
        ("otel.localhost:4317", None, True),
        ("http://otelcol:4317", "maybe", True),  # as if it were not set
    ],
)
def test_who_decides_about_tls(
    monkeypatch: pytest.MonkeyPatch, endpoint: str, asked: str | None, insecure: bool
) -> None:
    if asked is not None:
        monkeypatch.setenv("OTEL_EXPORTER_OTLP_INSECURE", asked)
    assert is_insecure(endpoint, "traces") is insecure
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_LOGS_INSECURE", "true")
    assert is_insecure(endpoint, "traces") is insecure  # another signal's
    assert is_insecure(endpoint, "logs") is not endpoint.startswith("https")


def test_a_public_collector_without_a_scheme_is_reached_with_tls(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A plain server cannot read it, so nothing arrives there."""
    with _grpc_collector() as (port, tokens):
        assert _sdk.configure_observability(
            service_name="test-tls", endpoint=f"dns:///127.0.0.1:{port}"
        )
        assert _sdk._tracer_provider is not None
        _sdk._tracer_provider.get_tracer(__name__).start_span("a-span").end()
        _sdk._tracer_provider.force_flush(1_000)
    assert tokens == []
    assert caplog.text.count("telemetry.tls_assumed") == 1


def test_a_child_of_the_dashboard_gets_no_token(tmp_path: Path) -> None:
    out = tmp_path / "env.json"
    script = f"import json, os; json.dump(dict(os.environ), open({str(out)!r}, 'w'))"
    given = {**os.environ, "OTEL_EXPORTER_OTLP_TRACES_HEADERS": "authorization=only-in-the-mapping"}
    child = _spawn_child([sys.executable, "-c", script], host="0.0.0.0", port=4318, env=given)
    assert child.wait(timeout=30) == 0
    env = json.loads(out.read_text())
    assert env["OTEL_EXPORTER_OTLP_ENDPOINT"] == "http://127.0.0.1:4318"
    assert [name for name in env if name.endswith("_HEADERS")] == []


def test_an_interrupted_dashboard_gives_the_token_back(
    monkeypatch: pytest.MonkeyPatch, unused_tcp_port: int
) -> None:
    """The next command in the same ``openral`` session needs it."""
    pytest.importorskip("uvicorn")
    end = attach._shutdown_child

    def interrupted(child: subprocess.Popen[bytes]) -> None:
        end(child)
        raise KeyboardInterrupt

    monkeypatch.setattr(attach, "_shutdown_child", interrupted)
    before = dict(os.environ)
    with (
        pytest.raises(KeyboardInterrupt),
        spawn_dashboard(port=unused_tcp_port, ready_timeout_s=60.0),
    ):
        pass
    assert dict(os.environ) == before


def test_an_attached_dashboard_gets_no_token(unused_tcp_port: int) -> None:
    pytest.importorskip("uvicorn")
    before = dict(os.environ)
    assert len(credential_variables()) == 2
    with spawn_dashboard(port=unused_tcp_port, ready_timeout_s=60.0) as url:
        assert url is not None
        assert credential_variables() == []
    assert dict(os.environ) == before
