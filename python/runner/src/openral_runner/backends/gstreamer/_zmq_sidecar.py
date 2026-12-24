"""Shared ZMQ REQ/REP transport for gstreamer sidecar-client backends.

``LocateAnythingDetector``, ``OpenVisionBananaDetector`` and ``QwenSceneVlm`` are ZMQ REQ/REP
clients for an auto-spawned sidecar process. This mixin holds what they share: connect, RPC
with the check of who replied, ping. ``_spawn_and_wait``, ``_ensure_ready`` and ``close``
genuinely differ per backend (different CLI args, error messages, ports) and
stay on each class; forcing them together would just parameterize the
difference back in.
"""

from __future__ import annotations

from typing import Any

from openral_core.sidecar_identity import require_sidecar_identity


class ZmqSidecarMixin:
    """REQ/REP transport for a ZMQ sidecar: connect, RPC, ping.

    A host class must set ``_host``, ``_port``, ``_request_timeout_ms``,
    ``_zmq``, ``_ctx`` and ``_identity`` before calling ``_connect``, and provide ``_sock``
    (starting at ``None``).
    """

    _host: str
    _port: int
    _request_timeout_ms: int
    _zmq: Any
    _ctx: Any
    _sock: Any
    #: The sidecar's name for messages, and what it has to have loaded (ADR-0139).
    _identity: tuple[str, dict[str, str]]
    #: The last reply on this connection came from that sidecar.
    _checked = False

    def _disconnect(self) -> None:
        """Forget a sidecar that may not be used, so the next call starts from the beginning."""
        self._checked = False
        if self._sock is not None:
            self._sock.close(linger=0)
        self._sock = None

    def _connect(self) -> None:
        self._disconnect()
        sock = self._ctx.socket(self._zmq.REQ)
        sock.setsockopt(self._zmq.LINGER, 0)
        sock.setsockopt(self._zmq.SNDTIMEO, 5000)
        sock.connect(f"tcp://{self._host}:{self._port}")
        self._sock = sock

    def _rpc(self, req: dict[str, object], *, recv_timeout_ms: int | None = None) -> dict[str, Any]:
        """Send one request and return the decoded reply of the expected sidecar.

        Every reply says what its sidecar loaded; one from another sidecar is refused. While
        the last reply did not pass that check, a ping goes first, so that a stranger gets no
        frame. That ping waits as long as a request does: a sidecar that was slow may still be
        busy. A timeout recreates the (strict REQ/REP) socket, so a missed reply can't wedge
        it; any other failure drops the connection.
        """
        import msgpack  # type: ignore[import-not-found,import-untyped,unused-ignore]  # noqa: PLC0415 — lazy: only needed when the sidecar is used

        if not self._checked and req["op"] != "ping":
            self._rpc({"op": "ping"}, recv_timeout_ms=recv_timeout_ms)
        assert self._sock is not None
        self._checked = False
        timeout_ms = self._request_timeout_ms if recv_timeout_ms is None else recv_timeout_ms
        try:
            self._sock.setsockopt(self._zmq.RCVTIMEO, timeout_ms)
            self._sock.send(msgpack.packb(req, use_bin_type=True))
            reply: dict[str, Any] = msgpack.unpackb(self._sock.recv(), raw=False)
            what, expected = self._identity
            require_sidecar_identity(
                reply, expected, what=what, endpoint=f"tcp://{self._host}:{self._port}"
            )
        except self._zmq.error.Again:
            self._connect()  # REQ can't recover from a missed reply; reset it
            raise
        except BaseException:
            self._disconnect()
            raise
        self._checked = True
        return reply

    def _try_ping(self, *, recv_timeout_ms: int = 1000) -> bool:
        try:
            reply = self._rpc({"op": "ping"}, recv_timeout_ms=recv_timeout_ms)
        except self._zmq.error.Again:
            return False
        return bool(reply.get("ok"))
