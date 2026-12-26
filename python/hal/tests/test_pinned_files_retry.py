"""``fetch_pinned_file`` against a real HTTP server on 127.0.0.1 that fails on purpose.

raw.githubusercontent.com answers ``503 Backend.max_conn reached`` now and then: such an
answer is tried again and logged, one that will not change is not.
"""

from __future__ import annotations

import datetime
import email.utils
import hashlib
import http.server
import signal
import socket
import threading
import time
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from openral_core.exceptions import ROSConfigError
from openral_hal import _pinned_files
from openral_hal._pinned_files import fetch_pinned_file, is_download_failure
from structlog.testing import capture_logs

_BODY = b"solid mesh\n" * 2000
_SHA = hashlib.sha256(_BODY).hexdigest()

Answer = Callable[[http.server.BaseHTTPRequestHandler], None]


def _status(code: int, reason: str = "", **headers: str) -> Answer:
    def answer(handler: http.server.BaseHTTPRequestHandler) -> None:
        handler.send_response(code, reason or None)
        for name, value in headers.items():
            handler.send_header(name.replace("_", "-"), value)
        handler.send_header("Content-Length", "0")
        handler.end_headers()

    return answer


def _file(handler: http.server.BaseHTTPRequestHandler) -> None:
    handler.send_response(200)
    handler.send_header("Content-Length", str(len(_BODY)))
    handler.end_headers()
    handler.wfile.write(_BODY)


def _cut(handler: http.server.BaseHTTPRequestHandler) -> None:
    """Announce the whole file, send half of it and close."""
    handler.send_response(200)
    handler.send_header("Content-Length", str(len(_BODY)))
    handler.end_headers()
    handler.wfile.write(_BODY[: len(_BODY) // 2])


def _cut_chunked(handler: http.server.BaseHTTPRequestHandler) -> None:
    """Close in the middle of a chunked body, which has no length to compare with."""
    handler.protocol_version = "HTTP/1.1"
    handler.send_response(200)
    handler.send_header("Transfer-Encoding", "chunked")
    handler.end_headers()
    handler.wfile.write(b"100\r\n" + _BODY[:0x80])


def _hang_up(handler: http.server.BaseHTTPRequestHandler) -> None:
    """Close without an answer."""


def _slowly(handler: http.server.BaseHTTPRequestHandler) -> None:
    """The whole file in ten pieces, 0.1 s apart."""
    handler.send_response(200)
    handler.send_header("Content-Length", str(len(_BODY)))
    handler.end_headers()
    piece = len(_BODY) // 10
    for start in range(0, len(_BODY), piece):
        handler.wfile.write(_BODY[start : start + piece])
        time.sleep(0.1)


class _Origin:
    """Gives one answer per request, the last one for all that follow."""

    def __init__(self, *answers: Answer) -> None:
        self.requests = 0
        origin = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                answer = answers[min(origin.requests, len(answers) - 1)]
                origin.requests += 1
                answer(self)
                self.close_connection = True

            def log_message(self, *_: object) -> None:
                pass

        self._server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self._server.server_address[1]}/mesh.stl"
        threading.Thread(target=self._server.serve_forever, daemon=True).start()

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()


@pytest.fixture
def serve(monkeypatch: pytest.MonkeyPatch) -> Iterator[Callable[..., _Origin]]:
    monkeypatch.setattr(_pinned_files, "_FIRST_PAUSE_S", 0.01)
    monkeypatch.setenv("no_proxy", "127.0.0.1")
    origins: list[_Origin] = []

    def start(*answers: Answer) -> _Origin:
        origins.append(_Origin(*answers))
        return origins[-1]

    yield start
    for origin in origins:
        origin.close()


_BUSY = _status(503, "Backend.max_conn reached")


def test_a_busy_host_is_asked_again_and_every_retry_is_logged(
    tmp_path: Path, serve: Callable[..., _Origin]
) -> None:
    origin = serve(_BUSY, _BUSY, _file)
    dest = tmp_path / "mesh.stl"
    with capture_logs() as logs:
        fetch_pinned_file(origin.url, _SHA, dest, what="H2 mesh")
    assert dest.read_bytes() == _BODY
    assert [p.name for p in tmp_path.iterdir()] == ["mesh.stl"]
    assert origin.requests == 3
    assert [(e["event"], e["log_level"], e["failed_attempt"]) for e in logs] == [
        ("pinned_files.download_retry", "warning", 1),
        ("pinned_files.download_retry", "warning", 2),
    ]
    for entry in logs:
        assert (entry["file"], entry["url"]) == ("H2 mesh", origin.url)
        assert "Backend.max_conn reached" in entry["reason"]
        assert entry["max_attempts"] == 4
    assert 0 < logs[0]["pause_s"] < logs[1]["pause_s"]


def test_a_host_that_stays_busy_is_a_download_failure_after_four_attempts(
    tmp_path: Path, serve: Callable[..., _Origin]
) -> None:
    origin = serve(_BUSY)
    with pytest.raises(ROSConfigError, match=r"H2 mesh after 4 attempts: .*max_conn") as caught:
        fetch_pinned_file(origin.url, _SHA, tmp_path / "mesh.stl", what="H2 mesh")
    assert origin.requests == 4
    assert is_download_failure(caught.value)
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("code", [401, 403, 404])
def test_an_answer_that_will_not_change_is_final(
    tmp_path: Path, serve: Callable[..., _Origin], code: int
) -> None:
    origin = serve(_status(code), _file)
    with (
        capture_logs() as logs,
        pytest.raises(ROSConfigError, match=rf"after 1 attempt: HTTP Error {code}"),
    ):
        fetch_pinned_file(origin.url, _SHA, tmp_path / "mesh.stl", what="H2 mesh")
    assert origin.requests == 1
    assert logs == []


@pytest.mark.parametrize(
    "answer",
    [_cut, _cut_chunked, _hang_up, *(_status(code) for code in (429, 500, 502, 504))],
    ids=["cut", "cut_chunked", "hang_up", "429", "500", "502", "504"],
)
def test_other_transient_failures_are_tried_again(
    tmp_path: Path, serve: Callable[..., _Origin], answer: Answer
) -> None:
    origin = serve(answer, _file)
    dest = tmp_path / "mesh.stl"
    fetch_pinned_file(origin.url, _SHA, dest, what="H2 mesh")
    assert dest.read_bytes() == _BODY
    assert origin.requests == 2


def test_a_connection_that_is_always_cut_is_no_integrity_failure(
    tmp_path: Path, serve: Callable[..., _Origin]
) -> None:
    """Half a file has the wrong digest too, but nobody tampered with it."""
    origin = serve(_cut)
    with pytest.raises(ROSConfigError, match=r"after 4 attempts: connection cut after") as caught:
        fetch_pinned_file(origin.url, _SHA, tmp_path / "mesh.stl", what="H2 mesh")
    assert is_download_failure(caught.value)


def test_a_wrong_digest_is_not_downloaded_again(
    tmp_path: Path, serve: Callable[..., _Origin]
) -> None:
    origin = serve(_file)
    with pytest.raises(ROSConfigError, match="failed SHA-256 verification") as caught:
        fetch_pinned_file(origin.url, "0" * 64, tmp_path / "mesh.stl", what="H2 mesh")
    assert origin.requests == 1
    assert not is_download_failure(caught.value)
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("before", [_hang_up, _cut], ids=["no_answer", "half_the_file"])
def test_a_server_that_goes_silent_is_asked_again(
    tmp_path: Path, serve: Callable[..., _Origin], monkeypatch: pytest.MonkeyPatch, before: Answer
) -> None:
    monkeypatch.setattr(_pinned_files, "_SOCKET_TIMEOUT_S", 0.5)
    release = threading.Event()

    def silent(handler: http.server.BaseHTTPRequestHandler) -> None:
        before(handler)
        release.wait(30)

    origin = serve(silent, _file)
    dest = tmp_path / "mesh.stl"
    try:
        with capture_logs() as logs:
            fetch_pinned_file(origin.url, _SHA, dest, what="H2 mesh")
    finally:
        release.set()
    assert dest.read_bytes() == _BODY
    assert ["timed out" in entry["reason"] for entry in logs] == [True]


def test_a_connection_that_is_never_made_is_final(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Behind a firewall that drops packets, four attempts would wait four times in full."""
    monkeypatch.setattr(_pinned_files, "_SOCKET_TIMEOUT_S", 0.5)
    monkeypatch.setenv("no_proxy", "127.0.0.1")
    waiting: list[socket.socket] = []
    with socket.create_server(("127.0.0.1", 0), backlog=0) as full:
        # Linux drops the SYN of a client that finds the queue of a listener full.
        try:
            while len(waiting) < 16:
                waiting.append(socket.create_connection(full.getsockname(), timeout=0.5))
            pytest.fail("the listener took 16 clients, its queue is not limited")
        except TimeoutError:
            pass
        url = f"http://127.0.0.1:{full.getsockname()[1]}/mesh.stl"
        with (
            capture_logs() as logs,
            pytest.raises(ROSConfigError, match=r"after 1 attempt: .*timed out") as caught,
        ):
            fetch_pinned_file(url, _SHA, tmp_path / "mesh.stl", what="H2 mesh")
    for client in waiting:
        client.close()
    assert logs == []
    assert is_download_failure(caught.value)


def test_a_slow_download_may_take_its_time(
    tmp_path: Path, serve: Callable[..., _Origin], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Only a transfer that stands still ends: this one takes twice the timeout."""
    monkeypatch.setattr(_pinned_files, "_SOCKET_TIMEOUT_S", 0.5)
    origin = serve(_slowly)
    dest = tmp_path / "mesh.stl"
    fetch_pinned_file(origin.url, _SHA, dest, what="H2 mesh")
    assert dest.read_bytes() == _BODY
    assert origin.requests == 1


def test_an_interrupted_download_leaves_no_temporary_file(
    tmp_path: Path, serve: Callable[..., _Origin]
) -> None:
    """Ctrl+C half way through the file."""
    release = threading.Event()

    def half_then_ctrl_c(handler: http.server.BaseHTTPRequestHandler) -> None:
        _cut(handler)
        while not any(p.stat().st_size for p in tmp_path.iterdir()):
            time.sleep(0.01)
        signal.pthread_kill(threading.main_thread().ident or 0, signal.SIGINT)
        release.wait(30)

    before = signal.signal(signal.SIGINT, signal.default_int_handler)  # CI's "&" ignores it
    try:
        with pytest.raises(KeyboardInterrupt):
            fetch_pinned_file(
                serve(half_then_ctrl_c).url, _SHA, tmp_path / "mesh.stl", what="H2 mesh"
            )
    finally:
        release.set()
        signal.signal(signal.SIGINT, before)
    assert list(tmp_path.iterdir()) == []


def test_two_fetches_of_one_file_do_not_share_a_temporary_file(
    tmp_path: Path, serve: Callable[..., _Origin]
) -> None:
    """Two threads, or two containers with equal pids on one cache: the second fetch starts and
    ends while the first is half way."""
    half_way, second_done = threading.Event(), threading.Event()

    def in_two_halves(handler: http.server.BaseHTTPRequestHandler) -> None:
        _cut(handler)
        half_way.set()
        second_done.wait(30)
        handler.wfile.write(_BODY[len(_BODY) // 2 :])

    origin = serve(in_two_halves, _file)
    dest = tmp_path / "mesh.stl"

    def fetch() -> None:
        fetch_pinned_file(origin.url, _SHA, dest, what="H2 mesh")

    with ThreadPoolExecutor(1) as pool:
        first = pool.submit(fetch)
        try:
            assert half_way.wait(30)
            # Until the first half is on disk, a shared file would not be noticed.
            while not any(p.stat().st_size for p in tmp_path.iterdir()):
                time.sleep(0.01)
            fetch()
        finally:
            second_done.set()
        first.result(timeout=30)
    assert dest.read_bytes() == _BODY
    assert [p.name for p in tmp_path.iterdir()] == ["mesh.stl"]


def _http_date(seconds_from_now: float) -> str:
    at = datetime.datetime.now(datetime.UTC) + datetime.timedelta(seconds=seconds_from_now)
    return email.utils.format_datetime(at, usegmt=True)


@pytest.mark.parametrize("retry_after", ["3600", _http_date(3600)], ids=["seconds", "date"])
def test_retry_after_is_honoured_up_to_the_cap(
    tmp_path: Path,
    serve: Callable[..., _Origin],
    monkeypatch: pytest.MonkeyPatch,
    retry_after: str,
) -> None:
    monkeypatch.setattr(_pinned_files, "_MAX_RETRY_AFTER_S", 0.3)
    origin = serve(_status(429, Retry_After=retry_after), _file)
    with capture_logs() as logs:
        fetch_pinned_file(origin.url, _SHA, tmp_path / "mesh.stl", what="H2 mesh")
    assert [entry["pause_s"] for entry in logs] == [0.3]


@pytest.mark.parametrize(
    "retry_after",
    ["0", "soon", _http_date(-60), f"Thu, 24 Dec {'9' * 20} 10:00:00 GMT"],
    ids=["zero", "no_date", "past_date", "huge_year"],
)
def test_a_retry_after_without_use_keeps_the_own_pause(
    tmp_path: Path, serve: Callable[..., _Origin], retry_after: str
) -> None:
    origin = serve(_status(503, Retry_After=retry_after), _file)
    with capture_logs() as logs:
        fetch_pinned_file(origin.url, _SHA, tmp_path / "mesh.stl", what="H2 mesh")
    assert [0.01 <= entry["pause_s"] <= 0.02 for entry in logs] == [True]
