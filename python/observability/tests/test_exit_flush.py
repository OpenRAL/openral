"""How long a real process takes to end, and what arrives, when its collector is gone or slow.

After Ctrl+C on a deploy the dashboard ends first, so every node flushes to nobody: the
exporters' own retries held each exit for about 20 s, and ``ros2 launch`` killed the HAL.
What a collector would still take must arrive all the same.
"""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import threading
import time
from collections import Counter
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import grpc  # type: ignore[import-untyped,unused-ignore]  # reason: grpcio ships no types
import pytest
from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import OTLPSpanExporter
from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import (
    ExportTraceServiceRequest,
    ExportTraceServiceResponse,
)
from opentelemetry.proto.collector.trace.v1.trace_service_pb2_grpc import (
    TraceServiceServicer,
    add_TraceServiceServicer_to_server,
)

_SPANS = 1500  # three batches

_NODE = """
import sys, time
import structlog
from openral_observability import configure_observability, shutdown_observability
from opentelemetry import metrics, trace
configure_observability(service_name="exit-flush", endpoint=sys.argv[1])
metrics.get_meter("m").create_counter("c").add(1)
for i in range(int(sys.argv[2])):
    trace.get_tracer("t").start_span(f"span {i}").end()
structlog.get_logger("x").warning("last.log")
# One write: ``print`` writes its newline apart, and an exporter's stderr line fell between them.
sys.stdout.write(f"{time.time()}\\n")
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
    endpoint: str,
    protocol: str = "http/protobuf",
    spans: int = _SPANS,
    then: str = "",
    interrupt_after_s: float | None = None,
    interrupts: int = 1,
    args: Sequence[str] = (),
    **env: str,
) -> tuple[float, str]:
    """Seconds from the end of a node's work to its exit, and what it said."""
    node = subprocess.Popen(
        [sys.executable, "-uc", _NODE + then, endpoint, str(spans), *args],
        env={**os.environ, "OTEL_EXPORTER_OTLP_PROTOCOL": protocol, **env},
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
    )  # fmt: skip
    try:
        assert node.stdout is not None
        said, stamp = "", ""
        while not stamp.replace(".", "").strip().isdigit():
            stamp = node.stdout.readline()
            assert stamp, said
            said += stamp
        if interrupt_after_s is not None:
            for _ in range(interrupts):
                time.sleep(interrupt_after_s)
                node.send_signal(signal.SIGINT)
        said += node.communicate(timeout=120)[0]
        ended = time.time()
    finally:
        node.kill()
        node.wait()
    assert node.returncode == 0, said
    return ended - float(stamp), said


class _Collector(ThreadingHTTPServer):
    """A real HTTP collector on loopback."""

    daemon_threads = True

    def __init__(self, answers_after_s: float, refuses: Callable[[str], bool]) -> None:
        super().__init__(("127.0.0.1", 0), _Handler)
        self.answers_after_s, self.refuses = answers_after_s, refuses
        self.refuses_slowly = False
        self.released = threading.Event()
        self.batches: list[tuple[str, bytes]] = []
        self.tokens: set[str | None] = set()

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.server_port}"

    @property
    def signals(self) -> set[str]:
        return {path.removeprefix("/v1/") for path, _ in self.batches}

    @property
    def spans(self) -> Counter[str]:
        return Counter(
            span.name
            for path, body in self.batches
            if path == "/v1/traces"
            for resource in ExportTraceServiceRequest.FromString(body).resource_spans
            for scope in resource.scope_spans
            for span in scope.spans
        )


class _Handler(BaseHTTPRequestHandler):
    server: _Collector

    def do_POST(self) -> None:
        self.server.tokens.add(self.headers["Authorization"])
        body = self.rfile.read(int(self.headers["Content-Length"]))
        refused = self.server.refuses(self.path)
        if not refused or self.server.refuses_slowly:
            self.server.released.wait(self.server.answers_after_s)
        try:
            self.send_response(503 if refused else 200)
            self.send_header("Content-Length", "0")
            self.end_headers()
        except OSError:
            return  # the node did not wait for the answer
        if not refused:
            self.server.batches.append((self.path, body))

    def log_message(self, format: str, *args: object) -> None:
        return None


@contextmanager
def _collector(
    answers_after_s: float = 0.0, refuses: Callable[[str], bool] = lambda _path: False
) -> Iterator[_Collector]:
    server = _Collector(answers_after_s, refuses)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server
    finally:
        server.released.set()
        server.shutdown()
        server.server_close()
        thread.join()


_ALL = {"traces", "metrics", "logs"}


@pytest.mark.parametrize("protocol", ["http/protobuf", "grpc"])
def test_a_node_whose_collector_is_gone_ends_soon(protocol: str, unused_tcp_port: int) -> None:
    after_s, said = _run(f"http://127.0.0.1:{unused_tcp_port}", protocol, args=["--ros-args"])
    assert said.count("observability.flush_abandoned") == len(_ALL), said
    assert after_s < 4.0, said  # 1.7 s, and the interpreter's own exit on a loaded machine


def test_a_node_whose_collector_hangs_ends_before_the_launch_kills_it() -> None:
    with _collector(answers_after_s=60.0) as collector:
        after_s, said = _run(collector.url, args=["--ros-args"])
    assert "observability.flush_abandoned" in said
    assert after_s < 5.0, said  # 3.7 s, as above; after 5 s the launch sends SIGTERM


@pytest.mark.parametrize("answers_after_s", [0.6, 2.5])
def test_a_slow_collector_gets_everything(answers_after_s: float) -> None:
    """However long it takes in all, as long as it goes on accepting."""
    with _collector(answers_after_s) as collector:
        _, said = _run(collector.url)
    assert "observability.flush_abandoned" not in said
    assert collector.spans == {f"span {i}": 1 for i in range(_SPANS)}
    assert collector.signals == _ALL
    assert any(p == "/v1/logs" and b"last.log" in b for p, b in collector.batches)


@pytest.mark.parametrize(("answers_after_s", "timeout_s"), [(5.0, "10"), (12.0, "20")])
def test_a_command_waits_as_long_as_the_exporter_for_one_request(
    answers_after_s: float, timeout_s: str
) -> None:
    """Only ``ros2 launch`` kills."""
    with _collector(answers_after_s) as collector:
        _, said = _run(collector.url, spans=5, OTEL_EXPORTER_OTLP_TIMEOUT=timeout_s)
    assert collector.spans == {f"span {i}": 1 for i in range(5)}, said
    assert "observability.flush_abandoned" not in said


def test_the_flush_of_a_collector_in_use_ends_while_spans_keep_coming() -> None:
    then = """
import os, threading
def work():
    while True:
        trace.get_tracer("t").start_span("more").end()
        time.sleep(0.005)
threading.Thread(target=work, daemon=True).start()
configure_observability(service_name="x", endpoint=sys.argv[1].replace("localhost", "127.0.0.1"))
began = time.monotonic()
shutdown_observability()
print(f"took {time.monotonic() - began < 13.0}", flush=True)
os._exit(0)
"""
    with _collector(answers_after_s=0.05) as collector:
        _, said = _run(f"http://localhost:{collector.server_port}", spans=5, then=then)
    assert "took True" in said, said


def test_an_interrupt_while_the_flush_starts_does_not_cut_it() -> None:
    then = """
import threading
start = threading.Thread.start
def interrupted(self):
    start(self)
    if self.name == "otel-flush":
        raise KeyboardInterrupt
threading.Thread.start = interrupted
"""
    with _collector(answers_after_s=0.6) as collector:
        _, said = _run(collector.url, spans=5, then=then)
    assert collector.signals == _ALL, said
    assert "KeyboardInterrupt" in said, said


def test_a_provider_that_fails_at_exit_costs_the_others_nothing() -> None:
    with _collector() as collector:
        _, said = _run(collector.url, then=_FAILS_AT_EXIT)
    assert collector.signals == _ALL
    assert any(p == "/v1/logs" and b"last.log" in b for p, b in collector.batches)
    assert "observability.shutdown_failed" in said, said
    assert "fails at exit" in said, said


def test_a_failure_at_exit_does_not_print_the_password() -> None:
    """Rich, which the CLI installs, prints the local variables of every frame."""
    pytest.importorskip("rich")
    then = """
from openral_observability import _sdk
part, _ = _sdk._pipelines[0].parts["traces"]
def fails():
    raise RuntimeError("fails at exit")
part.shutdown = fails
"""
    with _collector() as collector:
        _, said = _run(collector.url.replace("//", "//robot:s3cret-token@"), spans=5, then=then)
    assert "fails at exit" in said, said
    assert "s3cret" not in said, said


def test_a_signal_that_is_refused_costs_the_others_nothing() -> None:
    """A collector whose trace pipeline is full. The metrics waited behind the traces."""
    with _collector(refuses=lambda path: path == "/v1/traces") as collector:
        after_s, said = _run(collector.url, args=["--ros-args"])
    assert collector.signals == {"metrics", "logs"}
    assert said.count("observability.flush_abandoned") == 1, said
    assert after_s < 4.0, said


def test_a_second_interrupt_does_not_cut_the_flush() -> None:
    """A deploy's Ctrl+C reaches a node twice: from the terminal and from the launch."""
    with _collector(answers_after_s=1.5) as collector:
        _, said = _run(collector.url, interrupt_after_s=0.7)
    assert collector.signals == _ALL, said
    assert collector.spans == {f"span {i}": 1 for i in range(_SPANS)}
    assert "KeyboardInterrupt" in said, said  # not swallowed


def test_a_collector_that_refuses_slowly_is_tried_again() -> None:
    seen = Counter[str]()

    def once(path: str) -> bool:
        seen[path] += 1
        return seen[path] == 1

    with _collector(answers_after_s=1.7, refuses=once) as collector:
        collector.refuses_slowly = True
        _, said = _run(collector.url, spans=5)
    assert collector.spans == {f"span {i}": 1 for i in range(5)}, said


def test_a_flush_of_more_than_30_s_loses_nothing() -> None:
    """The processors dropped the rest then, and nobody said so."""
    then = """
time.sleep(0.5)
for i in range(5, 2005): trace.get_tracer("t").start_span(f"span {i}").end()
"""
    with _collector(answers_after_s=8.0) as collector:
        _, said = _run(collector.url, spans=5, then=then)
    assert collector.spans == {f"span {i}": 1 for i in range(2005)}, said


def test_metrics_that_take_more_than_30_s_arrive() -> None:
    """An interval's own export was under way, and the last collection waited behind it."""
    then = """
time.sleep(1.0)
metrics.get_meter("m").create_counter("last.count").add(1)
"""
    with _collector(answers_after_s=19.0) as collector:
        after_s, said = _run(
            collector.url,
            spans=5,
            then=then,
            OTEL_EXPORTER_OTLP_TIMEOUT="25",
            OPENRAL_OTEL_METRIC_INTERVAL_MS="500",
        )
    assert any(b"last.count" in body for _, body in collector.batches), said
    assert after_s > 33.0, said  # the node read the answer: 18 s and 19 s


def test_the_global_meter_provider_can_be_flushed() -> None:
    then = "metrics.get_meter_provider().force_flush(); import os; os._exit(0)"
    with _collector() as collector:
        _run(collector.url, spans=5, then=then)
    assert "metrics" in collector.signals


def test_a_third_interrupt_ends_the_flush() -> None:
    with _collector(answers_after_s=2.5) as collector:
        after_s, said = _run(collector.url, interrupt_after_s=0.7, interrupts=2)
    assert "KeyboardInterrupt" in said, said
    assert after_s < 4.0, said  # 7.5 s for all three batches


def test_a_collector_can_be_set_up_again_while_its_shutdown_is_under_way() -> None:
    then = """
import threading
closing = threading.Thread(target=shutdown_observability)
closing.start()
time.sleep(0.3)
configure_observability(service_name="exit-flush", endpoint=sys.argv[1])
closing.join()
trace.get_tracer("t").start_span("after").end()
"""
    with _collector(answers_after_s=0.6) as collector:
        _, said = _run(collector.url, spans=5, then=then)
    assert collector.spans == {**{f"span {i}": 1 for i in range(5)}, "after": 1}, said


def test_a_collector_that_is_back_before_the_exit_gets_everything() -> None:
    """The exporter sleeps longer between two attempts than the exit waits."""
    first: list[float] = []

    def down(_path: str) -> bool:
        first.append(time.monotonic())
        return first[-1] - first[0] < 3.8

    # Attempts after 0, 0.8 to 1.2 and 2.4 to 3.6 s; the next one only after 5.6 s or more.
    with _collector(refuses=down) as collector:
        _, said = _run(collector.url, spans=5, then="time.sleep(4.0)\n")
    assert collector.signals == _ALL, said
    assert collector.spans == {f"span {i}": 1 for i in range(5)}
    assert "observability.flush_abandoned" not in said


def test_a_collector_that_is_back_just_after_the_exit_began_gets_everything() -> None:
    """The exporter had made its last attempt: its next sleep would outlast its 10 s."""
    first: list[float] = []

    def down(_path: str) -> bool:
        first.append(time.monotonic())
        return first[-1] - first[0] < 4.9

    with _collector(refuses=down) as collector:
        _, said = _run(collector.url, spans=5, then="time.sleep(4.0)\n")
    assert collector.spans == {f"span {i}": 1 for i in range(5)}, said


def test_a_command_tries_again_for_as_long_as_the_exporter() -> None:
    """Nothing kills a command: a collector that restarts at its end still gets everything."""
    first: list[float] = []

    def down(_path: str) -> bool:
        first.append(time.monotonic())
        return first[-1] - first[0] < 5.0

    with _collector(refuses=down) as collector:
        _, said = _run(collector.url)
    assert collector.spans == {f"span {i}": 1 for i in range(_SPANS)}, said
    assert collector.signals == _ALL
    assert "observability.flush_abandoned" not in said


def test_a_grpc_collector_that_is_back_just_after_the_exit_began_gets_everything(
    tmp_path: Path, unused_tcp_port: int
) -> None:
    """gRPC refuses by itself for up to minutes after a failed connection."""
    if not hasattr(OTLPSpanExporter, "_initialize_channel_and_stub"):
        pytest.skip("this OpenTelemetry version (1.39) cannot give an exporter a new channel")
    ends, got = tmp_path / "ends", Counter[str]()

    class Traces(TraceServiceServicer):
        def Export(  # noqa: N802  # reason: the service's own name
            self, request: ExportTraceServiceRequest, context: grpc.ServicerContext
        ) -> ExportTraceServiceResponse:
            got.update(
                span.name
                for resource in request.resource_spans
                for scope in resource.scope_spans
                for span in scope.spans
            )
            return ExportTraceServiceResponse()

    server = grpc.server(ThreadPoolExecutor(2))
    # reason: generated gRPC code has no types
    add_TraceServiceServicer_to_server(Traces(), server)  # type: ignore[no-untyped-call]

    def start_late() -> None:
        while not ends.exists():
            time.sleep(0.02)
        time.sleep(0.2)
        server.add_insecure_port(f"127.0.0.1:{unused_tcp_port}")
        server.start()

    threading.Thread(target=start_late, daemon=True).start()
    then = f"time.sleep(4.0)\nopen({str(ends)!r}, 'w').close()\n"
    try:
        _, said = _run(f"http://127.0.0.1:{unused_tcp_port}", "grpc", spans=5, then=then)
    finally:
        server.stop(None)
    assert got == {f"span {i}": 1 for i in range(5)}, said


def test_an_explicit_shutdown_ends_only_the_latest_providers() -> None:
    """``--dashboard`` beside a collector of one's own: ``cli.command`` ends after it."""
    then = """
root = trace.get_tracer("t").start_span("cli.command")
configure_observability(service_name="exit-flush", endpoint={!r})
shutdown_observability()
root.end()
"""
    with _collector() as collector, _collector() as dashboard:
        _run(collector.url, spans=5, then=then.format(dashboard.url))
    assert collector.spans["cli.command"] == 1


def test_a_dashboard_beside_another_collector_gets_the_workload_too() -> None:
    """OTel keeps the first global providers: an attached dashboard stayed empty."""
    then = """
root = trace.get_tracer("t").start_span("allowed for the first one")
configure_observability(service_name="exit-flush", endpoint={!r})
root.end()
trace.get_tracer("t").start_span("work", start_time=1).end()  # the clock was set back
structlog.get_logger("x").warning("work.log")
metrics.get_meter("m").create_counter("last.count").add(1)
shutdown_observability()  # long before the first metric interval ends
shutdown_observability()  # the workload's own; it is not the first collector's
trace.get_tracer("t").start_span("later").end()
"""
    with _collector() as collector, _collector() as dashboard:
        _, said = _run(
            collector.url,
            spans=5,
            then=then.format(dashboard.url),
            OTEL_EXPORTER_OTLP_HEADERS="authorization=Bearer%20s3cret",
        )
    before = {f"span {i}": 1 for i in range(5)}
    before["allowed for the first one"] = 1
    assert collector.spans == {**before, "work": 1, "later": 1}, said
    assert dashboard.spans == {"work": 1}
    assert dashboard.signals == _ALL
    assert (collector.tokens, dashboard.tokens) == ({"Bearer s3cret"}, {None})
    assert any(b"work.log" in body for _, body in dashboard.batches)
    for each in (collector, dashboard):
        assert any(p == "/v1/metrics" and b"last.count" in body for p, body in each.batches)
    assert "already shutdown" not in said, said


def test_two_collectors_at_exit_are_each_given_their_own_time() -> None:
    """The first one's time also had to do for the second one's queue."""
    then = """
configure_observability(service_name="exit-flush", endpoint={!r})
for i in range(1500): trace.get_tracer("t").start_span(f"both {{i}}").end()
metrics.get_meter("m").create_counter("both.count").add(1)
"""
    with _collector() as quick, _collector(answers_after_s=2.0) as slow:
        _, said = _run(quick.url, spans=5, then=then.format(slow.url))
    both = {f"both {i}": 1 for i in range(1500)}
    assert slow.spans == both, said
    assert quick.signals == _ALL
    assert slow.signals == {"traces", "metrics"}  # no log since it was added
    assert quick.spans == {**{f"span {i}": 1 for i in range(5)}, **both}
    assert "observability.flush_abandoned" not in said


def test_one_collector_under_two_names_gets_nothing_twice() -> None:
    """A dashboard that runs already, and is then attached as 127.0.0.1."""
    then = """
again = sys.argv[1].replace("localhost", "127.0.0.1")
configure_observability(service_name="exit-flush", endpoint=again)
trace.get_tracer("t").start_span("work").end()
metrics.get_meter("m").create_counter("work.count").add(1)
shutdown_observability()
import os; os._exit(0)  # the dashboard ends here: what comes later is lost
"""
    with _collector() as collector:
        _run(f"http://localhost:{collector.server_port}/", spans=5, then=then)
    assert collector.spans == {**{f"span {i}": 1 for i in range(5)}, "work": 1}
    assert sum(b"work.count" in body for _, body in collector.batches) == 1


def test_a_slow_dashboard_under_two_names_gets_everything() -> None:
    then = """
configure_observability(service_name="x", endpoint=sys.argv[1].replace("localhost", "127.0.0.1"))
shutdown_observability()
import os; os._exit(0)
"""
    with _collector(answers_after_s=2.0) as collector:
        _, said = _run(f"http://localhost:{collector.server_port}", then=then)
    assert collector.spans == {f"span {i}": 1 for i in range(_SPANS)}
    assert "observability.flush_abandoned" not in said


def test_a_dashboard_that_is_up_at_last_gets_what_waits_for_it() -> None:
    """Its place was in the environment, so the exporters sleep between two attempts."""
    then = """
time.sleep(3.9)
configure_observability(service_name="x", endpoint=sys.argv[1].replace("localhost", "127.0.0.1"))
shutdown_observability()
import os; os._exit(0)
"""
    first: list[float] = []

    def down(_path: str) -> bool:
        first.append(time.monotonic())
        return first[-1] - first[0] < 3.8

    with _collector(refuses=down) as collector:
        _, said = _run(f"http://localhost:{collector.server_port}", spans=5, then=then)
    assert collector.spans == {f"span {i}": 1 for i in range(5)}, said


def test_what_the_exit_says_does_not_go_to_stdout(unused_tcp_port: int) -> None:
    """A command's JSON is there."""
    done = subprocess.run(
        [sys.executable, "-c", _NODE, f"http://127.0.0.1:{unused_tcp_port}", "5"],
        env={**os.environ, "OTEL_EXPORTER_OTLP_PROTOCOL": "http/protobuf"},
        capture_output=True, text=True, timeout=60, check=True,
    )  # fmt: skip
    assert "observability.flush_abandoned" in done.stderr
    assert "observability" not in done.stdout


def test_the_environments_token_goes_with_the_environments_endpoint() -> None:
    then = """
configure_observability(service_name="exit-flush")
trace.get_tracer("t").start_span("work").end()
shutdown_observability()
import os
configure_observability(service_name="x", endpoint=os.environ["OTEL_EXPORTER_OTLP_ENDPOINT"])
trace.get_tracer("t").start_span("named").end()
"""
    with _collector() as local, _collector() as hosted:
        _run(
            local.url,
            then=then,
            OTEL_EXPORTER_OTLP_ENDPOINT=hosted.url,
            OTEL_EXPORTER_OTLP_HEADERS="authorization=Bearer%20s3cret",
        )
    assert hosted.spans == {"work": 1, "named": 1}
    assert (local.tokens, hosted.tokens) == ({None}, {"Bearer s3cret"})


def test_an_ended_collector_is_named_until_nothing_goes_there(unused_tcp_port: int) -> None:
    """``endpoints`` decides on camera images. The first one also keeps its host metrics."""
    then = """
from openral_observability import _sdk, system_metrics
configure_observability(service_name="exit-flush", endpoint={!r})
part, _ = _sdk._pipelines[-1].parts["traces"]
end = part._batch_processor.shutdown
def says():
    sys.stdout.write(f"while ending: {{sorted(_sdk.endpoints())}}\\n")
    end()
part._batch_processor.shutdown = lambda timeout_millis: says()
shutdown_observability()
print("after:", sorted(_sdk.endpoints()), "sampler:", system_metrics._thread is not None)
"""
    other = f"http://127.0.0.1:{unused_tcp_port}"
    with _collector() as collector:
        _, said = _run(collector.url, spans=5, then=then.format(other))
    assert f"while ending: {sorted([collector.url, other])}" in said, said
    assert f"after: {[collector.url]} sampler: True" in said, said


def test_the_same_port_with_another_protocol_is_another_collector() -> None:
    """The dashboard speaks HTTP; the environment named its port, and gRPC by default."""
    then = """
import os
os.environ["OTEL_EXPORTER_OTLP_PROTOCOL"] = "http/protobuf"
configure_observability(service_name="exit-flush", endpoint=sys.argv[1])
trace.get_tracer("t").start_span("work").end()
"""
    with _collector() as dashboard:
        _run(dashboard.url, "grpc", spans=5, then=then)
    assert dashboard.spans == {"work": 1}


def test_telemetry_can_be_set_up_again_after_an_explicit_shutdown() -> None:
    """Two ``--dashboard`` commands in one ``openral`` session: the second one's stayed empty."""
    then = """
shutdown_observability()
configure_observability(service_name="exit-flush", endpoint=sys.argv[1])
trace.get_tracer("t").start_span("second").end()
structlog.get_logger("x").warning("second.log")
metrics.get_meter("m").create_counter("second.count").add(1)
"""
    with _collector() as collector:
        _run(collector.url, spans=5, then=then)
    assert collector.spans == {**{f"span {i}": 1 for i in range(5)}, "second": 1}
    assert sum(b"second.log" in body for _, body in collector.batches) == 1
    assert sum(b"second.count" in body for _, body in collector.batches) == 1


def test_a_python_that_starts_no_thread_at_exit_still_sends_everything() -> None:
    """Python 3.12.0 and 3.12.1 do that; here the node's own ``Thread`` says what they say."""
    then = """
import threading
def start(self):
    raise RuntimeError("can't create new thread at interpreter shutdown")
threading.Thread.start = start
"""
    with _collector() as collector:
        _, said = _run(collector.url, then=then)
    assert collector.signals == _ALL, said
    assert collector.spans == {f"span {i}": 1 for i in range(_SPANS)}


@pytest.mark.parametrize("protocol", ["http/protobuf", "grpc"])
def test_a_password_in_the_collector_url_is_not_logged(protocol: str, unused_tcp_port: int) -> None:
    _, said = _run(f"http://robot:s3@cret-token@127.0.0.1:{unused_tcp_port}", protocol)
    assert "observability.flush_abandoned" in said
    assert "cret-token" not in said, said
