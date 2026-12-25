"""An HTTP proxy that refuses every request with 403, as a locked-down site's proxy does."""

from __future__ import annotations

import threading
from collections.abc import Iterator
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


class _Refuse(BaseHTTPRequestHandler):
    def _refuse(self) -> None:
        self.send_error(403, "Forbidden")

    do_CONNECT = do_GET = do_HEAD = _refuse  # noqa: N815  # reason: http.server's method names

    def log_message(self, format: str, *args: object) -> None:
        """Keep the test output clean."""


@contextmanager
def refusing_proxy() -> Iterator[str]:
    """Serve on a free loopback port; yields the proxy URL."""
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Refuse)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join()
