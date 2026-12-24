"""A Hugging Face Hub with one repo, on loopback: the file list, HEAD, GET and range GET."""

from __future__ import annotations

import hashlib
import json
import threading
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import unquote, urlparse


@dataclass
class FakeHub:
    """``url`` to point the client at, and the repo files it has asked for."""

    url: str
    listing_status: int = 200  # an error status makes only the file list fail
    gated: bool = False  # every file answers 401, as a gated repo does without a login
    asked: list[str] = field(default_factory=list)


@contextmanager
def fake_hub(repo: str, sha: str, files: Mapping[str, bytes]) -> Iterator[FakeHub]:
    """Serve ``files`` as ``repo`` at commit ``sha`` on a free loopback port."""

    class _Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def _send(self, status: int, body: bytes, **headers: str) -> None:
            self.send_response(status)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("X-Repo-Commit", sha)
            for name, value in headers.items():
                self.send_header(name.replace("_", "-"), value)
            self.end_headers()
            if self.command == "GET":
                self.wfile.write(body)

        def _serve(self) -> None:
            path = unquote(urlparse(self.path).path)
            if path.startswith(f"/api/models/{repo}/tree/"):
                if hub.listing_status != HTTPStatus.OK:
                    self._send(hub.listing_status, b"")
                    return
                listing = [
                    {"type": "file", "path": name, "size": len(data), "oid": "a" * 40}
                    for name, data in files.items()
                ]
                self._send(200, json.dumps(listing).encode())
                return
            name = path.removeprefix(f"/{repo}/resolve/").partition("/")[2]
            hub.asked.append(name)
            if hub.gated:
                self._send(401, b"", X_Error_Code="GatedRepo")
                return
            if name not in files:
                self._send(404, b"", X_Error_Code="EntryNotFound")
                return
            body, status = files[name], 200
            wanted = self.headers.get("Range")
            if wanted and self.command == "GET":
                first, last = wanted.removeprefix("bytes=").split("-")
                body, status = body[int(first) : int(last) + 1], 206
            self._send(status, body, ETag=f'"{hashlib.sha1(name.encode()).hexdigest()}"')

        do_GET = do_HEAD = _serve  # noqa: N815  # reason: http.server's method names

        def log_message(self, format: str, *args: object) -> None:
            """Keep the test output clean."""

    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    hub = FakeHub(f"http://127.0.0.1:{server.server_port}")
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield hub
    finally:
        server.shutdown()
        server.server_close()
        thread.join()
