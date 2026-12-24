"""Shared out-of-process sidecar transport — ZMQ REQ/REP + msgpack ndarray codec.

Some policies/scenes can't run in the openral py3.12 venv (Isaac Sim ships
per-interpreter wheels; RLDX-1 pins py3.10 + an incompatible torch stack), so
they run in their own venv as a long-lived process and are driven over a ZMQ
``REQ`` ↔ ``REP`` socket framed by msgpack. This module is the **canonical
openral-side transport** for that pattern: a numpy-aware msgpack codec plus a
``SidecarClient`` that owns the socket, optionally auto-spawns the child
process, and answers typed errors.

New sidecar integrations (the Isaac Sim scene backend,
``openral_sim.backends.isaac_sim``) consume this directly. The RLDX-1 policy
adapter (``openral_sim.policies.rldx``) predates it and keeps its own copy —
its wire codec is locked to the upstream server's ``__ndarray_class__`` sentinel
and its real path (a Qwen3-VL sidecar) cannot be exercised in CI — so migrating
it is deferred; this module is the shape it should move toward. It already
shares this module's ``open_req_socket`` for REQ-socket setup, the one piece
of its own ``_init_socket`` that was byte-identical to ``SidecarClient``'s.

Exception contract (CLAUDE.md §5):
    * connect-time failures (no sidecar, spawn never binds) → ``ROSConfigError``;
    * a sidecar-side endpoint fault or a malformed reply at call time →
      ``ROSRuntimeError`` (a runtime fault, not a misconfiguration).
"""

from __future__ import annotations

import atexit
import contextlib
import io
import ipaddress
import os
import signal
import socket
import subprocess
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import structlog
from numpy.typing import NDArray
from openral_core.exceptions import ROSConfigError, ROSRuntimeError

from openral_sim._sidecar_common import read_sidecar_identity, sidecar_env
from openral_sim.rollout import StepResult

if TYPE_CHECKING:
    from openral_core import SceneSpec, TaskSpec

    from openral_sim.rollout import Observation

_log = structlog.get_logger(__name__)

_NDARRAY_SENTINEL = "__ndarray__"

#: Environment marker of a sidecar spawned to outlive its client (``SidecarClient.keep_alive``).
KEPT_ALIVE_ENV = "OPENRAL_SIDECAR_KEPT_ALIVE"

# Sidecars spawn detached (own session) so a terminal Ctrl-C during the slow
# boot can't kill them. The cost is that a HARD-killed ``openral`` (SIGTERM
# from ``timeout`` / an orchestrator, or a crash before the backend's
# ``close()`` runs) leaks the sidecar — it keeps holding GPU memory and its
# port. We reap any sidecar WE spawned when the owning process exits: ``atexit``
# covers clean exits, ``sys.exit``, Ctrl-C (KeyboardInterrupt unwinds to exit)
# and uncaught exceptions; a chained, main-thread-only SIGTERM handler covers
# ``timeout``-style kills. SIGINT is left alone so we don't fight rclpy's
# Ctrl-C shutdown in ``openral deploy sim``. Reaping only ever touches children
# THIS process spawned (an adopted, hand-launched sidecar is never in here).
_spawned_children: list[subprocess.Popen[bytes]] = []
# Non-empty once the process-exit reaper has been installed (a set, not a bool,
# so the install guard needs no `global` statement).
_exit_reaper_installed: set[str] = set()


def _is_loopback(host: str) -> bool:
    """True when ``host`` names this machine's loopback interface."""
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def _reap_spawned_children() -> None:
    """SIGTERM the process group of every still-running sidecar we spawned."""
    for child in list(_spawned_children):
        if child.poll() is None:
            with contextlib.suppress(ProcessLookupError, PermissionError, OSError):
                os.killpg(os.getpgid(child.pid), signal.SIGTERM)
    _spawned_children.clear()


def _install_exit_reaper() -> None:
    """Install the atexit + SIGTERM reaper once per process (idempotent)."""
    if _exit_reaper_installed:
        return
    _exit_reaper_installed.add("installed")
    atexit.register(_reap_spawned_children)
    # signal.signal only works on the main thread; in a worker thread (e.g. a
    # ROS executor callback) fall back to atexit-only rather than raising.
    if threading.current_thread() is not threading.main_thread():
        return
    with contextlib.suppress(ValueError):
        _previous_sigterm = signal.getsignal(signal.SIGTERM)

        def _on_sigterm(signum: int, frame: Any) -> None:
            _reap_spawned_children()
            if callable(_previous_sigterm):
                _previous_sigterm(signum, frame)
            else:
                # Restore default disposition and re-raise so exit status is right.
                signal.signal(signum, signal.SIG_DFL)
                os.kill(os.getpid(), signum)

        signal.signal(signal.SIGTERM, _on_sigterm)


def _register_spawned_child(child: subprocess.Popen[bytes]) -> None:
    _spawned_children.append(child)
    _install_exit_reaper()


def _deregister_spawned_child(child: subprocess.Popen[bytes]) -> None:
    with contextlib.suppress(ValueError):
        _spawned_children.remove(child)


def encode_ndarray(obj: Any) -> Any:
    """Msgpack ``default`` hook: serialize ndarrays via ``np.save``.

    Keeps the wire msgpack-only (no msgpack-numpy dependency). The sidecar
    process must use the same sentinel shape on its send path.
    """
    if isinstance(obj, np.ndarray):
        buf = io.BytesIO()
        np.save(buf, obj, allow_pickle=False)
        return {_NDARRAY_SENTINEL: True, "npy": buf.getvalue()}
    return obj


def decode_ndarray(obj: dict[str, Any]) -> Any:
    """Msgpack ``object_hook``: reverse ``encode_ndarray``.

    A sentinel dict missing the ``npy`` payload (corrupt / drifted frame) is
    returned unchanged rather than raising a bare ``KeyError`` mid-unpack.
    """
    if _NDARRAY_SENTINEL in obj and "npy" in obj:
        return np.load(io.BytesIO(obj["npy"]), allow_pickle=False)
    return obj


def require_key(reply: dict[str, Any], key: str, *, name: str) -> Any:
    """Return ``reply[key]`` or raise a typed ``ROSRuntimeError`` if absent.

    Guards against a well-formed-but-incomplete sidecar reply (protocol drift)
    surfacing as a bare ``KeyError`` instead of the typed-exception hierarchy.
    """
    if key not in reply:
        raise ROSRuntimeError(f"{name} sidecar reply missing required key {key!r}")
    return reply[key]


def coerce_sim_time_ns(value: object) -> int | None:
    """Coerce an optional wire ``sim_time_ns`` (int / float / None) to ``int | None``.

    Anything non-numeric (or an omitted, older-protocol field) degrades to
    ``None`` so a HAL backed by this sidecar simply publishes no ``/clock``
    rather than crashing.
    """
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return int(value)
    return None


def open_req_socket(ctx: Any, timeout_ms: int, host: str, port: int, *, old: Any = None) -> Any:
    """Create (or recreate) a ZMQ REQ socket connected to ``host:port``.

    A ZMQ REQ socket whose ``recv`` timed out is stuck in EFSM (strict
    send→recv pairing); every later ``send`` then raises until reopened.
    ``old``, when given, is closed first (idempotent) so callers can recreate
    on failure without wedging. Shared by ``SidecarClient._init_socket`` and
    the GR00T-family sidecar adapter's own ``_init_socket``
    (``openral_sim.policies.rldx``) — the bodies were byte-identical.
    """
    import zmq  # type: ignore[import-not-found,import-untyped,unused-ignore]  # reason: opt-in sidecar group

    if old is not None:
        with contextlib.suppress(Exception):
            old.close(linger=0)
    sock = ctx.socket(zmq.REQ)
    sock.setsockopt(zmq.LINGER, 0)
    sock.setsockopt(zmq.RCVTIMEO, timeout_ms)
    sock.setsockopt(zmq.SNDTIMEO, timeout_ms)
    sock.connect(f"tcp://{host}:{port}")
    return sock


@dataclass
class SidecarClient:
    """Owns a ZMQ REQ socket + an optional child sidecar process.

    One client per sidecar. Pings an existing sidecar at ``host:port`` first;
    when none answers and ``auto_spawn`` is set, ``Popen``-s ``launch_argv`` in
    its own session and polls until it binds.

    Attributes:
        name: Short label used in log events and error messages (e.g. "isaac").
        host / port: ZMQ endpoint.
        timeout_ms: REQ send/recv timeout (one slow GPU step must not read as a
            dead sidecar — keep generous).
        boot_timeout_s: How long ``connect`` waits for an auto-spawned child
            to answer its first ping.
        launch_argv: Full command to spawn the sidecar (interpreter + script +
            args). Only used when ``auto_spawn`` and no sidecar is already up.
        auto_spawn: Spawn the child when the initial ping fails.
    """

    name: str
    host: str
    port: int
    timeout_ms: int
    boot_timeout_s: float
    launch_argv: list[str]
    auto_spawn: bool
    # When set, an EXISTING sidecar found on host:port must report a matching
    # identity in its ``ping`` reply (every key here equals the ping value) — else
    # it serves a different scene and adopting it would yield silently-wrong data
    # (e.g. two Isaac scenes that collided on one port). Keys absent from the ping
    # reply are skipped (back-compat with sidecars that don't report identity).
    expected_identity: dict[str, Any] | None = None
    # When set, a spawned child writes its stdout/stderr to this file (appended)
    # instead of inheriting ours: a sidecar meant to outlive this process (`detach`)
    # must not hold our stdout open, or a pipeline reading it (`| tee`, CI) never ends.
    log_path: Path | None = None
    #: The sidecar is meant to outlive this client (``detach``); marks its environment so a
    #: launch guard that reaps a dead deploy's descendants (``openral_cli._launch_guard``)
    #: leaves it for the next run to adopt.
    keep_alive: bool = False
    #: This client's robot in a sidecar serving several (openral-pro#99), sent as every
    #: request's ``robot`` field; ``""`` (every sidecar before #99) sends none.
    robot: str = ""
    _ctx: Any = None
    _socket: Any = None
    _child: subprocess.Popen[bytes] | None = field(default=None)
    _timed_out: bool = False

    def connect(self) -> None:
        """Ping an existing sidecar, else spawn one and wait for it to bind."""
        import zmq  # type: ignore[import-not-found,import-untyped,unused-ignore]  # reason: opt-in sidecar group

        self._ctx = zmq.Context.instance()
        self._init_socket()
        self._timed_out = False
        endpoint = f"tcp://{self.host}:{self.port}"
        existing = self._ping_reply()
        if existing is not None:
            mismatched = self._identity_mismatch(existing)
            if not mismatched:
                _log.info(
                    "sidecar_connected", sidecar=self.name, endpoint=endpoint, mode="existing"
                )
                return
            if not self.auto_spawn or not _is_loopback(self.host):
                # Can't restart a sidecar we were told not to spawn — surface
                # the explicit "stop it / use a distinct port" error. Nor one on
                # another host: the reap below signals a LOCAL pid recorded for
                # this port, which says nothing about a remote endpoint.
                self._assert_identity(existing, endpoint)
            # auto_spawn: a reused sidecar is serving a DIFFERENT scene (a stale
            # one left bound to this port by a prior run). Reuse only ever helps
            # within one scene, so reap the stale sidecar and spawn a fresh one
            # rather than failing. Falls through to the _spawn() below.
            _log.info(
                "sidecar_restart_scene_mismatch",
                sidecar=self.name,
                endpoint=endpoint,
                mismatch={k: got for k, (got, _want) in mismatched.items()},
            )
            self._reap_stale_sidecar(endpoint)
        if not self.auto_spawn:
            raise ROSConfigError(
                f"{self.name} sidecar at {endpoint} did not answer ping and auto_spawn "
                f"is disabled. Boot it manually:\n  {' '.join(self.launch_argv)}"
            )
        self._spawn()
        if not self._wait_for_boot():
            # Distinguish a crash-at-boot (child exited non-zero) from a genuine
            # timeout (child still running but never answered ping). Capture the
            # exit code BEFORE _terminate_child() clears self._child.
            child = self._child
            rc = child.poll() if child is not None else None
            self._terminate_child()
            err = self._boot_failure_error(endpoint, rc)
            if self.log_path is not None:  # "the sidecar stdout above" is in this file
                raise ROSConfigError(f"{err} Sidecar output: {self.log_path}") from err
            raise err
        _log.info("sidecar_connected", sidecar=self.name, endpoint=endpoint, mode="auto-spawned")

    def _boot_failure_error(self, endpoint: str, returncode: int | None) -> ROSConfigError:
        """Build the right boot-failure error: crash-at-boot vs stall vs slow boot.

        ``returncode`` is the child's exit code (``None`` if it was still
        running == it never answered, a non-zero int if it crashed during boot).
        A crash is NOT a slow bootstrap, so reporting "did not answer ping
        within {timeout}s" is misleading — surface the exit code and the
        common causes instead (e.g. evaluating a pretrain base like RLDX-1-PT
        directly: its processor has no modality config for the requested
        embodiment, so ``get_modality_configs()[<tag>]`` KeyErrors at boot).

        A live-but-silent child is likewise not necessarily slow: it may have
        finished its own startup and then stalled (the Isaac case of issue #89 —
        Kit logged ``app ready`` at 12 s, then sat there for the remaining
        1188 s). "Raise the boot timeout" is only the right advice when the
        child's log shows it still making progress, so the message says which
        of the two it is rather than asserting the slow-bootstrap reading.
        ``_is_port_busy`` splits the stall further: a bound-but-mute port means
        the sidecar reached its serve loop and the fault is on the wire.
        """
        if returncode is not None and returncode != 0:
            return ROSConfigError(
                f"{self.name} sidecar process exited with code {returncode} during boot on "
                f"{endpoint} — it crashed, it did not time out. The reason is in the sidecar "
                "stdout above; common ones are a failed dependency-floor check (it names the "
                "offending versions), a checkpoint whose processor has no modality config for "
                "the requested embodiment (e.g. running a pretrain base such as RLDX-1-PT "
                "directly instead of a task finetune), missing/incompatible weights, or CUDA OOM."
            )
        if self._is_port_busy():
            return ROSConfigError(
                f"{self.name} sidecar bound {endpoint} but never answered ping within "
                f"{self.boot_timeout_s:.0f}s. It reached its serve loop, so this is not a "
                "slow bootstrap and raising the boot timeout will not help — the fault is "
                "between the client and the serve loop (a wedged request, or another "
                "process holding the port)."
            )
        return ROSConfigError(
            f"{self.name} sidecar spawned but never bound {endpoint} within "
            f"{self.boot_timeout_s:.0f}s; it was still running when we gave up. Read the "
            "sidecar stdout above: if it is still logging progress, raise the boot timeout "
            "(backend_options['boot_timeout_s']). If it went quiet after reporting its own "
            "startup as complete, it stalled — raising the timeout only lengthens the wait. "
            "Look for errors it logged before falling silent (a failed extension or plugin "
            "load, a mismatched CUDA/driver library, a missing display for a renderer)."
        )

    def call(self, endpoint: str, data: dict[str, Any] | None = None) -> dict[str, Any]:
        """One REQ/REP round trip; raise on a sidecar-side or transport fault.

        After a timeout another sidecar may hold the port, so the next call first pings and
        compares the identity again. That ping waits as long as any request: the sidecar may
        still be busy with the one that timed out, which it carries out all the same.
        """
        import msgpack  # type: ignore[import-not-found,import-untyped,unused-ignore]  # reason: opt-in sidecar group
        import zmq  # type: ignore[import-not-found,import-untyped,unused-ignore]  # reason: opt-in sidecar group

        if self._timed_out and endpoint not in {"ping", "close"}:
            self._assert_identity(self.call("ping"), f"tcp://{self.host}:{self.port}")
            self._timed_out = False
        payload = {**(data or {}), "robot": self.robot} if self.robot else (data or {})
        msg = {"endpoint": endpoint, "data": payload}
        self._socket.send(msgpack.packb(msg, default=encode_ndarray, use_bin_type=True))
        try:
            raw = self._socket.recv()
        except zmq.Again:
            # A REQ socket whose recv timed out refuses every later send (EFSM):
            # reopen it so one slow call does not wedge the rest of the session. The late
            # reply goes to the closed socket and is dropped, never read as the next answer.
            self._init_socket()
            self._timed_out = self._timed_out or endpoint != "ping"
            raise
        reply = msgpack.unpackb(raw, object_hook=decode_ndarray, raw=False)
        # A sidecar-side endpoint exception (GPU fault, IK error, …) is a RUNTIME
        # fault, not a config error — type it so callers can tell it apart from
        # the connect-time ROSConfigError paths (CLAUDE.md §5).
        if isinstance(reply, dict) and "error" in reply:
            raise ROSRuntimeError(f"{self.name} sidecar error on {endpoint!r}: {reply['error']!r}")
        if not isinstance(reply, dict):
            raise ROSRuntimeError(
                f"{self.name} sidecar returned a non-dict reply for {endpoint!r} "
                f"(got {type(reply).__name__})."
            )
        return reply

    def require(self, reply: dict[str, Any], key: str) -> Any:
        """``require_key`` bound to this client's ``name`` for error text."""
        return require_key(reply, key, name=self.name)

    def close(self) -> None:
        """Idempotent teardown: socket first (so child exit can't race a recv)."""
        if self._socket is not None:
            with contextlib.suppress(Exception):
                self._socket.close()
            self._socket = None
        self._terminate_child()

    def detach(self) -> int | None:
        """Close the socket but leave the sidecar running for a later client to adopt.

        The child we spawned (if any) leaves the process-exit reaper, so it outlives
        this process. Returns its pid (``None`` when we adopted it or spawned none).
        A later ``connect`` to the same port adopts it when its ping identity matches;
        a ``close`` (or the sidecar ``close`` endpoint) ends it.
        """
        if self._socket is not None:
            with contextlib.suppress(Exception):
                self._socket.close()
            self._socket = None
        child, self._child = self._child, None
        if child is None:
            return None
        _deregister_spawned_child(child)
        return child.pid

    # ── internals ────────────────────────────────────────────────────────────

    def _init_socket(self) -> None:
        """Create (or recreate) the REQ socket — recreate clears the EFSM lock.

        A ZMQ REQ socket whose ``recv`` timed out is stuck in EFSM (strict
        send→recv pairing); every later ``send`` then raises until reopened.
        ``_try_ping`` recreates on failure so boot polling does not wedge.
        """
        self._socket = open_req_socket(
            self._ctx, self.timeout_ms, self.host, self.port, old=self._socket
        )

    def _try_ping(self) -> bool:
        """One ping gated behind a cheap TCP probe (REQ is lazy on tcp://)."""
        return self._ping_reply() is not None

    def _ping_reply(self) -> dict[str, Any] | None:
        """Ping behind a cheap TCP probe; return the reply, or None if none answered.

        The reply carries the sidecar's identity, which ``_assert_identity``
        checks before an existing sidecar is adopted.
        """
        if not self._is_port_busy():
            return None
        try:
            return self.call("ping")
        except Exception:
            self._init_socket()
            return None

    def _identity_mismatch(self, reply: dict[str, Any]) -> dict[str, tuple[Any, Any]]:
        """Return ``{key: (got, expected)}`` for each contradicted identity key.

        Empty dict means the existing sidecar matches (safe to adopt). Keys the
        sidecar does not report are skipped (back-compat with sidecars that
        predate identity reporting).
        """
        if not self.expected_identity:
            return {}
        return {
            k: (reply[k], v)
            for k, v in self.expected_identity.items()
            if k in reply and reply[k] != v
        }

    def _assert_identity(self, reply: dict[str, Any], endpoint: str) -> None:
        """Reject an existing sidecar whose ping identity contradicts the request.

        Adopting a sidecar serving a different scene would yield silently-wrong
        data on the same port. Used on the ``auto_spawn=False`` path (where we
        must not restart it); the ``auto_spawn`` path reaps + respawns instead.
        """
        mismatched = self._identity_mismatch(reply)
        if mismatched:
            detail = ", ".join(
                f"{k}: got {got!r}, expected {want!r}" for k, (got, want) in mismatched.items()
            )
            raise ROSConfigError(
                f"{self.name} sidecar at {endpoint} is already serving a different "
                f"scene ({detail}). A stale sidecar is bound to this port — stop it "
                f"(it runs in its own session) or run this scene on a distinct port "
                f"via backend_options['port']."
            )

    def _reap_stale_sidecar(self, endpoint: str) -> None:
        """SIGTERM→SIGKILL a stale sidecar bound to our port, then wait it out.

        The sidecar runs in its own session (PID == PGID), so we signal the
        whole process group — that takes down any grandchildren (e.g. the Isaac
        Kit subprocess) too. The PID is read from the on-disk identity record
        ``write_sidecar_identity`` left for this port. Raises
        ``ROSConfigError`` if the port can't be freed (so the caller never
        silently adopts the wrong-scene sidecar via the post-reap ping).
        """
        identity = read_sidecar_identity(self.port)
        pid_raw = identity.get("pid") if identity else None
        pid = int(pid_raw) if pid_raw is not None else None
        for sig in (signal.SIGTERM, signal.SIGKILL):
            if pid is not None:
                with contextlib.suppress(ProcessLookupError, PermissionError, OSError):
                    os.killpg(os.getpgid(pid), sig)
            deadline = time.monotonic() + (10.0 if sig == signal.SIGTERM else 5.0)
            while time.monotonic() < deadline:
                if not self._is_port_busy():
                    _log.info("sidecar_reaped_stale", sidecar=self.name, pid=pid, port=self.port)
                    return
                time.sleep(0.5)
        raise ROSConfigError(
            f"{self.name} sidecar on {endpoint} serves a different scene and could not "
            f"be reaped automatically (pid={pid}). Stop it manually or run this scene "
            f"on a distinct port via backend_options['port']."
        )

    def _spawn(self) -> None:
        """Fork the launcher in its own session so Ctrl-C to openral spares boot."""
        if self._is_port_busy():
            _log.info("sidecar_spawn_skipped_port_busy", sidecar=self.name, port=self.port)
            return
        _log.info("sidecar_spawning", sidecar=self.name, argv=self.launch_argv, port=self.port)
        # Strip PYTHONPATH (+ VIRTUAL_ENV) from the child env: the sidecar runs a
        # DIFFERENT-interpreter venv (the Isaac py3.11 / RLDX py3.10 one) and is
        # self-contained, but our parent may carry a PYTHONPATH pointing at this
        # py3.12 venv's site-packages (e.g. `openral deploy sim` injects it). That
        # would shadow the sidecar venv's own numpy with an ABI-incompatible build
        # → "No module named 'numpy._core._multiarray_umath'" at sidecar boot.
        # Allowlisted (``sidecar_env``): the launcher runs third-party installs and
        # remote code, so operator credentials (reasoner API keys) never reach it.
        child_env = {
            k: v
            for k, v in sidecar_env(os.environ).items()
            if k not in ("PYTHONPATH", "VIRTUAL_ENV")
        }
        if self.keep_alive:
            child_env[KEPT_ALIVE_ENV] = "1"
        out: Any = None
        if self.log_path is not None:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            out = self.log_path.open("ab")
            _log.info("sidecar_output_to_file", sidecar=self.name, path=str(self.log_path))
        try:
            self._child = subprocess.Popen(
                self.launch_argv,
                stdout=out,
                stderr=subprocess.STDOUT if out is not None else None,
                stdin=subprocess.DEVNULL,
                start_new_session=True,
                env=child_env,
            )
        finally:
            if out is not None:
                out.close()  # the child holds its own copy of the descriptor
        # Reap this detached child if the owning process exits without calling
        # close() (crash / SIGTERM) — otherwise it leaks GPU memory + the port.
        _register_spawned_child(self._child)

    def _wait_for_boot(self) -> bool:
        """Poll ``ping`` until success, child death, or timeout."""
        deadline = time.monotonic() + self.boot_timeout_s
        while time.monotonic() < deadline:
            if self._child is not None and self._child.poll() is not None:
                _log.error(
                    "sidecar_died_during_boot", sidecar=self.name, returncode=self._child.returncode
                )
                return False
            if self._try_ping():
                return True
            time.sleep(2.0)
        return False

    def _is_port_busy(self) -> bool:
        """Cheap TCP probe — True if something is listening on the port."""
        with contextlib.suppress(OSError), socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.settimeout(0.2)
            s.connect((self.host, self.port))
            return True
        return False

    def _terminate_child(self) -> None:
        """Best-effort SIGTERM → SIGKILL of any child we own."""
        child = self._child
        if child is None or child.poll() is not None:
            if child is not None:
                _deregister_spawned_child(child)
            self._child = None
            return
        _log.info("sidecar_terminating", sidecar=self.name, pid=child.pid)
        with contextlib.suppress(Exception):
            child.terminate()
            try:
                child.wait(timeout=15.0)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait(timeout=5.0)
        _deregister_spawned_child(child)
        self._child = None


@dataclass
class SidecarSimRollout:
    """Shared ``SimRollout`` base for out-of-process sidecar scene backends.

    ``openral_sim.backends.isaac_sim._IsaacSimSidecar`` and
    ``openral_sim.backends.robotwin._RoboTwinSimSidecar`` were the same
    dataclass with byte-identical ``reset`` / ``step`` / ``sim_time_ns`` /
    ``render`` / ``close`` bodies — they differ only in ``_wrap_obs`` (per-
    backend camera naming and which extra observation fields the sidecar
    reply carries) and in the ``action_dim`` docstring. This base owns the
    common fields and the identical wire calls; subclasses implement
    ``_wrap_obs`` and keep their own ``action_dim`` (its docstring carries
    backend-specific facts, e.g. the concrete action width).
    """

    scene: SceneSpec
    task: TaskSpec
    _client: SidecarClient
    _last_image: NDArray[np.uint8] | None = None
    _action_dim: int | None = None
    _last_sim_time_ns: int | None = None
    # Sim seconds per ``step`` from ping (nominal initially) and, where reported,
    # reset metadata (actual for Isaac); ``None`` when not carried.
    _sim_dt_per_tick_s: float | None = None

    def reset(self, seed: int | None = None) -> Observation:
        """Reset the sidecar env and return its first wrapped observation."""
        reply = self._client.call("reset", {"seed": seed})
        self._after_reset_reply(reply)
        self._last_sim_time_ns = coerce_sim_time_ns(reply.get("sim_time_ns"))
        return self._wrap_obs(self._client.require(reply, "observation"))

    def step(self, action: NDArray[np.float32]) -> StepResult:
        """Apply one action over the wire and return the wrapped transition."""
        action_np = np.asarray(action, dtype=np.float32).reshape(-1)
        reply = self._client.call("step", {"action": action_np, **self._step_options()})
        # Cache the sidecar's elapsed sim time so the
        # deploy-sim HAL can publish /clock. Optional in the wire protocol
        # (older sidecars omit it) → stays None, /clock off.
        self._last_sim_time_ns = coerce_sim_time_ns(reply.get("sim_time_ns"))
        return StepResult(
            observation=self._wrap_obs(self._client.require(reply, "observation")),
            reward=float(self._client.require(reply, "reward")),
            terminated=bool(self._client.require(reply, "terminated")),
            truncated=bool(self._client.require(reply, "truncated")),
            info=dict(reply.get("info", {})),
        )

    def sim_time_ns(self) -> int | None:
        """Elapsed simulation time in ns from the last sidecar reply, or ``None``.

        The value the deploy-sim HAL reads (through
        ``SimAttachedHAL.sim_time_ns``, which adds the cross-reset offset) to
        publish ``/clock``. ``None`` when the sidecar does not report sim time
        (older protocol), so the graph stays on wall-clock.
        """
        return self._last_sim_time_ns

    def render(self) -> NDArray[np.uint8] | None:
        """Return the last cached RGB frame, or ``None`` before the first step."""
        return None if self._last_image is None else self._last_image.copy()

    def close(self) -> None:
        """Idempotent teardown: best-effort sidecar-side close, then the client."""
        with contextlib.suppress(Exception):
            self._client.call("close")
        self._client.close()

    def _step_options(self) -> dict[str, Any]:
        """Extra ``step`` request fields beside the action. Default: none."""
        return {}

    def _after_reset_reply(self, reply: dict[str, Any]) -> None:
        """Update backend-specific reset metadata before the HAL validates it."""

    def _wrap_obs(self, raw: dict[str, Any]) -> Observation:
        """Unwrap the sidecar's raw ``observation`` dict — backend-specific."""
        raise NotImplementedError
