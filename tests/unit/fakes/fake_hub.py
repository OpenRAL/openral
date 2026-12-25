"""A Hugging Face Hub with one repo, on loopback: its commits, the file list and the files.

``main`` can move to a second commit in the middle of a test, as it does on the real Hub.
"""

from __future__ import annotations

import hashlib
import json
import threading
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlparse

import pytest
from huggingface_hub import close_session


@dataclass
class FakeHub:
    """``url`` to point the client at, and the repo files it has asked for."""

    url: str
    listing_status: int = 200  # an error status makes only the file list fail
    gated: bool = False  # every file answers 401, as a gated repo does without a login
    asked: list[str] = field(default_factory=list)
    main: str = ""  # the commit ``main`` names, and every other name that is no commit
    commits: dict[str, Mapping[str, bytes]] = field(default_factory=dict)
    served: list[tuple[str, str]] = field(default_factory=list)  # (repo, commit) of each answer
    opened: list[tuple[str, str]] = field(default_factory=list)  # (commit, file) of each file
    moves_to: str = ""  # ``main`` moves to this commit once the file list has been read


@contextmanager
def fake_hub(repo: str, sha: str, files: Mapping[str, bytes]) -> Iterator[FakeHub]:
    """Serve ``files`` as ``repo`` at commit ``sha`` on a free loopback port."""

    class _Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def _at(self, revision: str) -> tuple[Mapping[str, bytes], str]:
            """The files of a commit, or of the one ``main`` names now."""
            commit = revision if revision in hub.commits else hub.main
            hub.served.append((repo, commit))
            return hub.commits[commit], commit

        def _send(self, status: int, body: bytes, **headers: str) -> None:
            self.send_response(status)
            self.send_header("Content-Length", str(len(body)))
            for name, value in headers.items():
                self.send_header(name.replace("_", "-"), value)
            self.end_headers()
            if self.command == "GET":
                self.wfile.write(body)

        def _serve(self) -> None:
            path = unquote(urlparse(self.path).path)
            if not f"{path}/".startswith((f"/api/models/{repo}/", f"/{repo}/")):
                other = path.removeprefix("/api/models").split("/")[1:3]
                hub.served.append(("/".join(other), ""))
                self._send(404, b"", X_Error_Code="RepoNotFound")
            elif not path.startswith("/api/"):
                self._serve_file(*path.partition("/resolve/")[2].split("/", 1))
            elif hub.listing_status != HTTPStatus.OK:
                self._send(hub.listing_status, b"")
            elif "/tree/" in path:
                files, _ = self._at(path.partition("/tree/")[2])
                listing = [
                    {"type": "file", "path": name, "size": len(data), "oid": "a" * 40}
                    for name, data in files.items()
                ]
                self._send(200, json.dumps(listing).encode())
                hub.main = hub.moves_to or hub.main
            else:
                revision = path.partition("/revision/")[2]
                commit = revision if revision in hub.commits else hub.main
                self._send(200, json.dumps({"id": repo, "sha": commit}).encode())

        def _serve_file(self, revision: str, name: str) -> None:
            files, commit = self._at(revision)
            hub.asked.append(name)
            hub.opened.append((commit, name))
            if hub.gated:
                self._send(401, b"", X_Error_Code="GatedRepo")
                return
            if name not in files:
                self._send(404, b"", X_Error_Code="EntryNotFound", X_Repo_Commit=commit)
                return
            body, status = files[name], 200
            wanted = self.headers.get("Range")
            if wanted and self.command == "GET":
                first, last = wanted.removeprefix("bytes=").split("-")
                body, status = body[int(first) : int(last) + 1], 206
            etag = hashlib.sha1(name.encode() + files[name]).hexdigest()
            self._send(status, body, ETag=f'"{etag}"', X_Repo_Commit=commit)

        do_GET = do_HEAD = _serve  # noqa: N815  # reason: http.server's method names

        def log_message(self, format: str, *args: object) -> None:
            """Keep the test output clean."""

    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    hub = FakeHub(f"http://127.0.0.1:{server.server_port}", main=sha, commits={sha: files})
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield hub
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


def use_hub(url: str, cache: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Point the real Hub client at ``url`` and at the cache folder ``cache``."""
    monkeypatch.setattr("huggingface_hub.constants.HF_HUB_CACHE", str(cache))
    monkeypatch.setattr("huggingface_hub.constants.HF_HUB_OFFLINE", False)
    for name in ("NO_PROXY", "no_proxy"):
        monkeypatch.setenv(name, "127.0.0.1")
    monkeypatch.setattr("huggingface_hub.constants.ENDPOINT", url)
    monkeypatch.setattr(
        "huggingface_hub.constants.HUGGINGFACE_CO_URL_TEMPLATE",
        url + "/{repo_id}/resolve/{revision}/{filename}",
    )
    close_session()
