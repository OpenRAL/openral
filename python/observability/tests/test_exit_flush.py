"""How long a real process takes to end, and what arrives, when its collector is gone or slow.

After Ctrl+C on a deploy the dashboard ends first, so every node flushes to nobody: the
exporters' own retries held each exit for about 20 s, and ``ros2 launch`` killed the HAL.
"""

from __future__ import annotations

import os
import subprocess
import sys
import threading
import time
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import ExportTraceServiceRequest

_SPANS = 1500  # three batches

_NODE = """
import sys, time
import structlog
from openral_observability import configure_observability
from opentelemetry import metrics, trace
configure_observability(service_name="exit-flush", endpoint=sys.argv[1])
metrics.get_meter("m").create_counter("c").add(1)
for i in range(int(sys.argv[2])):
    trace.get_tracer("t").start_span(f"span {i}").end()
structlog.get_logger("x").warning("last.log")
print(time.time(), flush=True)
"""


#: A part of the tracer provider whose own shutdown fails.
_FAILS_AT_EXIT = """
from opentelemetry.sdk.trace import SpanProcessor
class Fails(SpanProcessor):
    def shutdown(self):
        raise RuntimeError("fails at exit")
trace.get_tracer_provider().add_span_processor(Fails())
"""


def _run(
    endpoint: str, protocol: str = "http/protobuf", spans: int = _SPANS, then: str = ""
) -> tuple[float, str]:
    """Seconds from the end of a node's work to its exit, and what it said."""
    done = subprocess.run(
        [sys.executable, "-c", _NODE + then, endpoint, str(spans)],
        env={**os.environ, "OTEL_EXPORTER_OTLP_PROTOCOL": protocol},
        capture_output=True, text=True, timeout=120, check=False,
    )  # fmt: skip
    ended = time.time()
    assert done.returncode == 0, done.stderr
    stamp = next(line for line in done.stdout.splitlines() if line.replace(".", "").isdigit())
    return ended - float(stamp), done.stdout + done.stderr


class _Collector(ThreadingHTTPServer):
    """A real HTTP collector on loopback that takes ``answers_after_s`` for each batch."""

    daemon_threads = True

    def __init__(self, answers_after_s: float) -> None:
        super().__init__(("127.0.0.1", 0), _Handler)
        self.answers_after_s = answers_after_s
        self.released = threading.Event()
        self.batches: list[tuple[str, bytes]] = []


class _Handler(BaseHTTPRequestHandler):
    server: _Collector

    def do_POST(self) -> None:
        body = self.rfile.read(int(self.headers["Content-Length"]))
        self.server.released.wait(self.server.answers_after_s)
        self.server.batches.append((self.path, body))
        self.send_response(200)
        self.send_header("Content-Length", "0")
        self.end_headers()

    def log_message(self, format: str, *args: object) -> None:
        return None


@pytest.fixture
def collector(request: pytest.FixtureRequest) -> Iterator[_Collector]:
    server = _Collector(request.param)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server
    finally:
        server.released.set()
        server.shutdown()
        server.server_close()
        thread.join()


@pytest.mark.parametrize("protocol", ["http/protobuf", "grpc"])
def test_a_node_whose_collector_is_gone_ends_soon(protocol: str, unused_tcp_port: int) -> None:
    after_s, said = _run(f"http://127.0.0.1:{unused_tcp_port}", protocol)
    assert "observability.flush_abandoned" in said
    assert after_s < 4.0, said  # 1.5 s, and the interpreter's own exit on a loaded machine


@pytest.mark.parametrize("collector", [60.0], indirect=True)
def test_a_node_whose_collector_hangs_ends_soon(collector: _Collector) -> None:
    after_s, said = _run(f"http://127.0.0.1:{collector.server_port}")
    assert "observability.flush_abandoned" in said
    assert after_s < 4.0, said


@pytest.mark.parametrize("collector", [0.6], indirect=True)
def test_a_slow_collector_gets_everything(collector: _Collector) -> None:
    """Longer in all than the limit, but it goes on accepting."""
    after_s, said = _run(f"http://127.0.0.1:{collector.server_port}")
    assert "observability.flush_abandoned" not in said
    assert after_s > 1.5
    names = {
        span.name
        for path, body in collector.batches
        if path == "/v1/traces"
        for resource in ExportTraceServiceRequest.FromString(body).resource_spans
        for scope in resource.scope_spans
        for span in scope.spans
    }
    assert names == {f"span {i}" for i in range(_SPANS)}
    assert any(p == "/v1/metrics" for p, _ in collector.batches)
    assert any(p == "/v1/logs" and b"last.log" in b for p, b in collector.batches)


@pytest.mark.parametrize("collector", [0.0], indirect=True)
def test_a_provider_that_fails_at_exit_costs_the_others_nothing(collector: _Collector) -> None:
    _, said = _run(f"http://127.0.0.1:{collector.server_port}", then=_FAILS_AT_EXIT)
    assert {path for path, _ in collector.batches} == {"/v1/traces", "/v1/metrics", "/v1/logs"}
    assert any(p == "/v1/logs" and b"last.log" in b for p, b in collector.batches)
    assert "observability.shutdown_failed" in said, said
    assert "fails at exit" in said, said
