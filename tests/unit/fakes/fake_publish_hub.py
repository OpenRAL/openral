"""The write side of a Hugging Face Hub, on loopback: create a repo, gate it, commit to it."""

from __future__ import annotations

import base64
import hashlib
import json
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import urlparse


@dataclass
class PublishHub:
    """The one repo's state, and what the client did to it."""

    private: bool = True
    gated: str | bool = False
    files: dict[str, bytes] = field(default_factory=dict)
    gating_ignored: bool = False  # answer 200 to the settings call and change nothing
    refused_file: str = ""  # a commit that has this file answers 403
    kind: str = "models"  # or "datasets"
    url: str = ""
    asked: list[str] = field(default_factory=list)  # "<METHOD> <last path part>", in order
    created: dict[str, Any] = field(default_factory=dict)
    commits: list[dict[str, bytes]] = field(default_factory=list)
    failing: bool = False  # the Hub answers 503 when asked for a file
    head: str = "0" * 40
    # By someone else, once: when the client's commit arrives, so all it read is older.
    pushed_before_a_commit: dict[str, bytes] = field(default_factory=dict)


@contextmanager
def fake_publish_hub(repo: str, hub: PublishHub) -> Iterator[PublishHub]:
    """Serve ``hub`` as ``repo`` on a free loopback port."""

    class _Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def _send(self, body: object, status: int = 200, error: str = "") -> None:
            content = json.dumps(body).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            if error:
                self.send_header("X-Error-Code", error)
            self.send_header("Content-Length", str(len(content)))
            self.end_headers()
            self.wfile.write(content)

        def _send_file(self, content: bytes | None) -> None:
            self.send_response(200 if content is not None else 404)
            self.send_header("X-Repo-Commit", hub.head)
            if content is None:
                self.send_header("X-Error-Code", "EntryNotFound")
            else:
                self.send_header("ETag", f'"{hashlib.sha1(content).hexdigest()}"')
            self.send_header("Content-Length", str(len(content or b"")))
            self.end_headers()
            if self.command == "GET":
                self.wfile.write(content or b"")

        def _body(self) -> bytes:
            if self.headers.get("Transfer-Encoding") != "chunked":
                return self.rfile.read(int(self.headers.get("Content-Length", 0)))
            parts = []
            while size := int(self.rfile.readline(), 16):
                parts.append(self.rfile.read(size))
                self.rfile.readline()
            self.rfile.readline()
            return b"".join(parts)

        def _serve(self) -> None:
            path, body = urlparse(self.path).path, self._body()
            model = f"/api/{hub.kind}/{repo}"
            tail = path.removeprefix(model).strip("/").partition("/")[0] or "info"
            hub.asked.append(f"{self.command} {tail if path.startswith(model) else path}")
            if path == "/api/repos/create":
                hub.created = json.loads(body)
                self._send({"url": f"{hub.url}/{repo}"})
            elif path == "/api/validate-yaml":
                self._send({"errors": [], "warnings": []})
            elif tail == "info":
                siblings = [{"rfilename": name} for name in hub.files]
                self._send(
                    {
                        "id": repo,
                        "sha": hub.head,
                        "private": hub.private,
                        "gated": hub.gated,
                        "siblings": siblings,
                    }
                )
            elif tail == "settings":
                if not hub.gating_ignored:
                    hub.gated = json.loads(body)["gated"]
                self._send({})
            elif tail == "preupload":
                files = [
                    {"path": f["path"], "uploadMode": "regular", "shouldIgnore": False}
                    for f in json.loads(body)["files"]
                ]
                self._send({"files": files})
            elif tail == "commit":
                lines = [json.loads(line) for line in body.splitlines() if line]
                commit = {
                    line["value"]["path"]: base64.b64decode(line["value"]["content"])
                    for line in lines
                    if line["key"] == "file"
                }
                if hub.pushed_before_a_commit:
                    hub.files.update(hub.pushed_before_a_commit)
                    hub.pushed_before_a_commit, hub.head = {}, "1" * 40
                parent = next(x["value"] for x in lines if x["key"] == "header").get("parentCommit")
                if parent not in (None, hub.head):
                    self._send({"error": "the repo has a newer commit"}, 412)
                    return
                if hub.refused_file in commit:
                    self._send({"error": f"{hub.refused_file} is refused"}, 403)
                    return
                hub.commits.append(commit)
                hub.files.update(commit)
                url = f"{hub.url}/{repo}/commit/{hub.head}"
                self._send({"commitOid": hub.head, "commitUrl": url})
            elif path.startswith(f"/{repo}/resolve/"):
                if hub.failing:
                    self._send({}, 503)
                    return
                self._send_file(hub.files.get(path.partition("/resolve/")[2].partition("/")[2]))
            else:
                self._send({"error": "not found"}, 404, "RepoNotFound")

        do_GET = do_HEAD = do_POST = do_PUT = _serve  # noqa: N815  # reason: http.server's method names

        def log_message(self, format: str, *args: object) -> None:
            """Keep the test output clean."""

    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    hub.url = f"http://127.0.0.1:{server.server_port}"
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield hub
    finally:
        server.shutdown()
        server.server_close()
        thread.join()
