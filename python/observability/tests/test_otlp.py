"""``openral_observability.otlp``: one reading of the protocol, and no proxy on loopback.

The proxy is a port nobody listens on, so a request that goes to it fails. ``ship``'s tests
(``tests/unit/test_compliance_log.py``) cover what counts as accepted.
"""

from __future__ import annotations

import threading
import urllib.error
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest
from openral_core.exceptions import ROSConfigError
from openral_observability import _sdk
from openral_observability.dashboard.attach import spawn_dashboard
from openral_observability.otlp import is_loopback_url, open_url, otlp_protocol
from openral_observability.replay.trace_query import DashboardTraceClient
from structlog.testing import capture_logs

_PROTOCOL = "OTEL_EXPORTER_OTLP_PROTOCOL"
_DEAD_PROXY = "http://127.0.0.1:9"


@pytest.fixture
def behind_a_proxy(monkeypatch: pytest.MonkeyPatch) -> None:
    """A company proxy in the environment, and nobody excepted loopback from it."""
    for name in ("no_proxy", "NO_PROXY", "all_proxy", "ALL_PROXY"):
        monkeypatch.delenv(name, raising=False)
    for name in ("http_proxy", "HTTP_PROXY", "https_proxy", "HTTPS_PROXY", "grpc_proxy"):
        monkeypatch.setenv(name, _DEAD_PROXY)


@pytest.fixture
def server() -> Iterator[tuple[str, list[str]]]:
    """A real HTTP server on loopback; the paths it was asked for."""
    seen: list[str] = []

    class _Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            self._answer(b'{"traces": [{"trace_id": "ab"}]}')

        def do_POST(self) -> None:
            self.rfile.read(int(self.headers["Content-Length"]))
            self._answer(b"")

        def _answer(self, body: bytes) -> None:
            seen.append(self.path)
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: object) -> None:
            return None

    httpd = HTTPServer(("127.0.0.1", 0), _Handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{httpd.server_port}", seen
    finally:
        httpd.shutdown()
        httpd.server_close()
        thread.join()


@pytest.mark.usefixtures("behind_a_proxy")
def test_the_trace_query_goes_straight_to_loopback(server: tuple[str, list[str]]) -> None:
    assert DashboardTraceClient(base_url=server[0]).list_traces() == [{"trace_id": "ab"}]


@pytest.mark.usefixtures("behind_a_proxy")
def test_a_request_to_another_host_still_uses_the_proxy() -> None:
    with pytest.raises(OSError, match="refused"):  # by the proxy; it was never looked up
        open_url("http://collector.invalid/", timeout=2.0)


def test_a_redirect_of_a_plain_request_is_not_followed() -> None:
    """The proxy was chosen for the first address."""
    asked: list[str] = []

    class _Moved(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            asked.append(self.path)
            self.send_response(302)
            self.send_header("Location", "/elsewhere")
            self.send_header("Content-Length", "0")
            self.end_headers()

        def log_message(self, format: str, *args: object) -> None:
            return None

    with HTTPServer(("127.0.0.1", 0), _Moved) as httpd:
        thread = threading.Thread(target=httpd.serve_forever)
        thread.start()
        try:
            with pytest.raises(urllib.error.HTTPError, match="302"):
                open_url(f"http://127.0.0.1:{httpd.server_port}/here", timeout=5.0)
        finally:
            httpd.shutdown()
            thread.join()
    assert asked == ["/here"]


@pytest.mark.usefixtures("behind_a_proxy")
def test_an_attached_dashboard_is_found_behind_a_proxy(unused_tcp_port: int) -> None:
    """The child is healthy; asking the proxy about it is not."""
    pytest.importorskip("uvicorn")
    with spawn_dashboard(port=unused_tcp_port, ready_timeout_s=60.0) as url:
        assert url == f"http://127.0.0.1:{unused_tcp_port}/"


@pytest.mark.usefixtures("behind_a_proxy")
def test_the_http_exporters_go_straight_to_loopback(
    server: tuple[str, list[str]], monkeypatch: pytest.MonkeyPatch
) -> None:
    url, seen = server
    monkeypatch.setenv(_PROTOCOL, "http/protobuf")
    assert _sdk.configure_observability(service_name="test-otlp-proxy", endpoint=url)
    provider = _sdk._tracer_provider  # the global one may be another test's
    assert provider is not None
    with provider.get_tracer(__name__).start_as_current_span("a-span"):
        pass
    _sdk.shutdown_observability()
    assert "/v1/traces" in seen


@pytest.mark.parametrize(
    ("value", "protocol"),
    [
        ("", "grpc"),
        ("GRPC", "grpc"),
        ("http/protobuf", "http/protobuf"),
        (" HTTP/Protobuf ", "http/protobuf"),
        ("http", "http/protobuf"),
    ],
)
def test_the_protocol_is_read_in_one_way(
    monkeypatch: pytest.MonkeyPatch, value: str, protocol: str
) -> None:
    monkeypatch.setenv(_PROTOCOL, value)
    assert otlp_protocol() == protocol
    transport = protocol.partition("/")[0]
    assert all(f".proto.{transport}." in e.__module__ for e in _sdk._load_exporters())


def test_an_unsupported_protocol_is_refused_and_a_node_still_starts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(_PROTOCOL, "http/json")
    with pytest.raises(ROSConfigError, match="http/json"):
        otlp_protocol()
    with capture_logs() as logs:
        exporters = _sdk._load_exporters()
    assert ".proto.grpc." in exporters[0].__module__
    assert [e["event"] for e in logs] == ["observability.unsupported_protocol"]


@pytest.mark.parametrize(
    ("url", "loopback"),
    [
        ("http://localhost:4318", True),
        ("http://127.0.0.1:4318/v1/logs", True),
        ("http://127.8.0.1", True),
        ("http://[::1]:4318", True),
        ("localhost:4317", True),
        ("http://10.0.0.4:4318", False),
        ("https://localhost.example.com", False),
        ("https://otlp.example/?u=http://localhost", False),
        ("", False),
    ],
)
def test_loopback_is_the_host_and_nothing_else(url: str, loopback: bool) -> None:
    assert is_loopback_url(url) is loopback
