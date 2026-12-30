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
    * connect-time failures (no sidecar, spawn never binds) and, at any time, a reply from
      another sidecar than the expected one → ``ROSConfigError``;
    * a sidecar-side endpoint fault, a malformed reply at call time or a ``reset`` that is not
      answered in time → ``ROSRuntimeError`` (a runtime fault, not a misconfiguration).
"""

from __future__ import annotations

import atexit
import contextlib
import io
import math
import os
import secrets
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
from openral_core.exceptions import ROSConfigError, ROSError, ROSRuntimeError
from openral_core.sidecar_identity import SIDECAR_INSTANCE_ENV, require_sidecar_identity
from openral_core.unread_output import blocking_output

from openral_sim._sidecar_common import sidecar_env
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


def _reap_spawned_children() -> None:
    """End every sidecar we spawned and still own, with what its launcher started.

    It does not wait: whoever ends this process kills it if it takes long, and the rest of its
    shutdown comes after this. A shell of its own sends SIGKILL to what is left later.
    """
    groups = [group for child in _spawned_children if (group := _owned_group(child)) is not None]
    _spawned_children.clear()
    _tell_to_end([group for group in groups if _group_runs(group)])


def _tell_to_end(groups: list[int]) -> None:
    """SIGTERM to each process group, and SIGKILL later from a shell that outlives us.

    The shell starts first and names the groups in its arguments: ``being_ended`` finds them
    there, so that no other run adopts a sidecar that has only seconds left.
    """
    if not groups:
        return
    wait_s = str(max(1, math.ceil(_TERM_WAIT_S)))
    with contextlib.suppress(OSError):
        subprocess.Popen(
            ["/bin/sh", "-c", _KILL_LATER, _KILLER, wait_s, *map(str, groups)],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
    for group in groups:
        with contextlib.suppress(OSError):
            os.killpg(group, signal.SIGTERM)


def being_ended(port: int) -> bool:
    """Whether a run on this machine is ending the sidecar that listens on ``port``."""
    from openral_sim._sidecar_common import listening_socket, socket_owners

    server = listening_socket(port)
    if server is None:
        return False
    ending: set[int] = set()
    for cmdline in Path("/proc").glob("[0-9]*/cmdline"):
        with contextlib.suppress(OSError):  # it ended meanwhile
            words = cmdline.read_bytes().decode(errors="replace").split("\0")
            if words[3:4] == [_KILLER]:
                ending.update(int(word) for word in words[5:] if word)
    if not ending:
        return False
    for owner in socket_owners(server):
        with contextlib.suppress(OSError):
            if os.getpgid(owner) in ending:
                return True
    return False


def wait_while_ended(host: str, port: int, *, name: str) -> None:
    """Wait until a sidecar that another run is ending has left ``port``.

    One that ignores SIGTERM still answers for up to 15 s. A run that adopted it lost it in the
    middle of its work. The shell that sends SIGKILL is gone before the kernel has closed the
    killed process's socket, so the wait lasts until that very socket no longer listens.

    Raises:
        ROSConfigError: It is still there, although it was sent SIGKILL.
    """
    from openral_sim._sidecar_common import listening_socket

    if host not in ("127.0.0.1", "localhost"):
        return
    old = listening_socket(port)
    if old is None or not being_ended(port):
        return
    _log.info("sidecar_waiting_for_the_old_one_to_end", sidecar=name, port=port)
    deadline = time.monotonic() + _TERM_WAIT_S + 10.0
    while listening_socket(port) == old or being_ended(port):
        if time.monotonic() > deadline:
            raise ROSConfigError(
                f"the {name} sidecar on port {port} was told to end by the run that started it, "
                "and has not. `ss -ltnp` names its process."
            )
        time.sleep(0.2)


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


#: How long a launcher and its children have to end on SIGTERM before SIGKILL.
_TERM_WAIT_S = 15.0

#: The name (``$0``) of the shell that runs ``_KILL_LATER``.
_KILLER = "openral-sidecar-killer"

#: ``sh -c`` script: SIGKILL to the groups that still exist after ``$1`` seconds.
_KILL_LATER = """
wait_s=$1; shift
while [ "$wait_s" -gt 0 ]; do
    left=
    for group; do kill -s 0 -- "-$group" 2>/dev/null && left="$left $group"; done
    set -- $left
    [ $# -gt 0 ] || exit 0
    sleep 1
    wait_s=$((wait_s - 1))
done
for group; do kill -s KILL -- "-$group"; done
"""


def _group_runs(pgid: int) -> bool:
    """Whether a process of the group still runs; one that ended and awaits its parent does not."""
    if not Path("/proc/self/stat").exists():  # not Linux
        try:
            os.killpg(pgid, 0)
        except OSError:
            return False
        return True
    for stat in Path("/proc").glob("[0-9]*/stat"):
        with contextlib.suppress(OSError):  # it ended meanwhile
            state, _ppid, group = stat.read_text(errors="replace").rsplit(")", 1)[1].split()[:3]
            if int(group) == pgid and state not in "ZX":
                return True
    return False


def _owned_group(child: subprocess.Popen[bytes]) -> int | None:
    """The id of ``child``'s process group, or ``None`` once the number may be another's."""
    if child.poll() is not None:
        try:
            os.kill(child.pid, 0)
        except ProcessLookupError:
            pass  # free, or still the id of a group that goes on without its launcher
        except PermissionError:
            return None
        else:
            return None  # its group is empty, and another process got the number
    return child.pid


def end_process_group(*children: subprocess.Popen[bytes]) -> None:
    """End each child and what it started: SIGTERM, then SIGKILL for whatever is left.

    Each was started with ``start_new_session=True``, so its pid is its group's id. A launcher
    builds the sidecar's environment in children of its own (``git``, ``uv``), which would go
    on without it. They are ended also if the launcher itself has gone already. All groups
    share one wait of 15 s.
    """
    groups = [group for child in children if (group := _owned_group(child)) is not None]
    for wait_s in (_TERM_WAIT_S, 5.0):
        groups = [group for group in groups if _group_runs(group)]
        if wait_s == _TERM_WAIT_S:
            _tell_to_end(groups)
        else:
            for group in groups:
                with contextlib.suppress(OSError):
                    os.killpg(group, signal.SIGKILL)
        deadline = time.monotonic() + wait_s
        while time.monotonic() < deadline and any(_group_runs(group) for group in groups):
            for child in children:
                child.poll()
            time.sleep(0.05)
    for child in children:
        with contextlib.suppress(subprocess.TimeoutExpired):
            child.wait(timeout=5.0)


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
    # What the sidecar has to have loaded. Every reply names it under ``identity``
    # (``require_sidecar_identity``): another run's sidecar on this port would yield
    # silently-wrong data, or another checkpoint's actions. One that does not say, because it
    # is older than this client, is refused like one that loaded something else.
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
    #: How to pick another port for this sidecar, for the message that refuses another one.
    hint: str = ""
    _ctx: Any = None
    _socket: Any = None
    _child: subprocess.Popen[bytes] | None = field(default=None)
    #: The last reply on this connection came from the expected sidecar.
    _checked: bool = False
    #: The sidecar process this client works with, from its first answer (``identity``); sent
    #: with every request, so that no other process carries one out.
    _instance: str | None = None
    #: The ``_instance`` when ``connect`` returned: the one started or adopted there.
    _connected: str | None = None
    #: The ``_instance`` of the sidecar this client started.
    _child_instance: str | None = None

    def connect(self) -> None:
        """Ping an existing sidecar, else spawn one and wait for it to bind."""
        import zmq  # type: ignore[import-not-found,import-untyped,unused-ignore]  # reason: opt-in sidecar group

        self._ctx = zmq.Context.instance()
        self._instance = None
        self._init_socket()
        endpoint = f"tcp://{self.host}:{self.port}"
        wait_while_ended(self.host, self.port, name=self.name)
        # Another run's sidecar on this port raises here. It may be in the middle of that
        # run's work, so it is never ended: only a child of this client is.
        if self._try_ping():
            self._connected = self._instance
            _log.info("sidecar_connected", sidecar=self.name, endpoint=endpoint, mode="existing")
            return
        if not self.auto_spawn:
            raise ROSConfigError(
                f"{self.name} sidecar at {endpoint} did not answer ping and auto_spawn "
                f"is disabled. Boot it manually:\n  {' '.join(self.launch_argv)}"
            )
        self._spawn()
        try:
            booted = self._wait_for_boot()
        except ROSConfigError:  # another sidecar took the port first
            self._terminate_child()
            raise
        if not booted:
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
        self._connected = self._instance
        mode = "auto-spawned" if self._is_own_child() else "existing"  # another was faster
        _log.info("sidecar_connected", sidecar=self.name, endpoint=endpoint, mode=mode)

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

        Every reply says what its sidecar loaded, and one from another sidecar raises
        ``ROSConfigError``: its actions or observations are never returned. Every request says
        which process it is for, and a sidecar that took over the port refuses it before it
        does anything, one that loaded the same included. Only a ``reset`` that such a one
        carried out goes on with it, if it loaded what was asked for; until then it stays
        refused, so an episode never goes on with a process that did not begin it.

        While the last reply did not pass the check (a timeout, an unreadable reply), a ping
        goes first, so that a stranger is not even sent the request. That ping waits as long as
        any request: the sidecar may still be busy with one that timed out, which it carries
        out all the same.

        A ``reset`` that is not answered in time, or not readably, raises ``ROSRuntimeError``;
        any other request the transport's own error, such as ``zmq.Again``.
        """
        if endpoint == "reset":
            import zmq  # type: ignore[import-not-found,import-untyped,unused-ignore]  # reason: opt-in sidecar group

            before, self._instance = self._instance, None
            try:
                self._ask("ping")
                return self._ask(endpoint, data)
            except BaseException as exc:
                self._instance = before
                if isinstance(exc, zmq.Again):  # "Resource temporarily unavailable"
                    raise ROSRuntimeError(
                        f"{self.name} sidecar on {self.host}:{self.port} did not answer 'reset' "
                        f"within {self.timeout_ms / 1000:g} s: the episode is not started. It is "
                        "gone, or busy with another request."
                    ) from exc
                if isinstance(exc, Exception) and not isinstance(exc, ROSError):
                    raise ROSRuntimeError(
                        f"{self.name} sidecar on {self.host}:{self.port} did not answer 'reset' "
                        f"({type(exc).__name__}: {exc}): the episode is not started."
                    ) from exc
                raise
        if not self._checked and endpoint != "ping":
            self._ask("ping")
        return self._ask(endpoint, data)

    def _ask(self, endpoint: str, data: dict[str, Any] | None = None) -> dict[str, Any]:
        """Send one request to ``_instance`` and check who replied; see ``call``."""
        import msgpack  # type: ignore[import-not-found,import-untyped,unused-ignore]  # reason: opt-in sidecar group
        import zmq  # type: ignore[import-not-found,import-untyped,unused-ignore]  # reason: opt-in sidecar group

        self._checked = False
        payload = {**(data or {}), "robot": self.robot} if self.robot else (data or {})
        msg = {"endpoint": endpoint, "data": payload, "instance": self._instance}
        self._socket.send(msgpack.packb(msg, default=encode_ndarray, use_bin_type=True))
        try:
            raw = self._socket.recv()
        except zmq.Again:
            # A REQ socket whose recv timed out refuses every later send (EFSM):
            # reopen it so one slow call does not wedge the rest of the session. The late
            # reply goes to the closed socket and is dropped, never read as the next answer.
            self._init_socket()
            raise
        reply = msgpack.unpackb(raw, object_hook=decode_ndarray, raw=False)
        self._instance = require_sidecar_identity(
            reply,
            self.expected_identity or {},
            what=self.name,
            endpoint=f"tcp://{self.host}:{self.port}",
            instance=self._instance,
            child=self._child_instance,
            hint=self.hint,
        )
        self._checked = True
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

    def shutdown(self, *, adopted: bool = False) -> None:
        """End the sidecar if this client started it, then ``close``.

        An adopted one belongs to another run, or to the operator who started it. That may be
        so although this client started one too: another took the port first, or later.
        ``adopted`` ends the one that ``connect`` adopted as well, which an earlier run kept
        open for this one; never one that took the port since.
        """
        met_at_connect = self._instance is not None and self._instance == self._connected
        if self._is_own_child() or (adopted and met_at_connect):
            with contextlib.suppress(Exception):
                self.call("close")
        self.close()

    def detach(self) -> int | None:
        """Close the socket but leave the sidecar running for a later client to adopt.

        The child we spawned (if any) leaves the process-exit reaper, so it outlives
        this process. Returns its pid (``None`` when we adopted it or spawned none).
        A later ``connect`` to the same port adopts it when its identity matches;
        a ``close`` (or the sidecar ``close`` endpoint) ends it.
        """
        if self._socket is not None:
            with contextlib.suppress(Exception):
                self._socket.close()
            self._socket = None
        if self._instance not in (None, self._child_instance):
            self._terminate_child()  # it never got the port: of no use to anyone
        child, self._child = self._child, None
        if child is None:
            return None
        _deregister_spawned_child(child)
        return child.pid

    # ── internals ────────────────────────────────────────────────────────────

    def _is_own_child(self) -> bool:
        """Whether the sidecar this client works with is the one it started."""
        return self._child is not None and self._instance == self._child_instance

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
        """One ping gated behind a cheap TCP probe (REQ is lazy on tcp://).

        Raises:
            ROSConfigError: Another sidecar answered.
        """
        if not self._is_port_busy():
            return False
        try:
            self.call("ping")
        except ROSConfigError:
            raise
        except Exception:
            self._init_socket()
            return False
        return True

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
        self._child_instance = child_env[SIDECAR_INSTANCE_ENV] = secrets.token_hex(16)
        if self.keep_alive:
            child_env[KEPT_ALIVE_ENV] = "1"
        out: Any = None
        if self.log_path is not None:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            out = self.log_path.open("ab")
            _log.info("sidecar_output_to_file", sidecar=self.name, path=str(self.log_path))
        try:
            with blocking_output() as ours:
                self._child = subprocess.Popen(
                    self.launch_argv,
                    stdout=ours.get("stdout") if out is None else out,
                    stderr=ours.get("stderr") if out is None else subprocess.STDOUT,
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
        """End the child we own and what it started; no-op without one."""
        child = self._child
        if child is None:
            return
        _log.info("sidecar_terminating", sidecar=self.name, pid=child.pid)
        end_process_group(child)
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
        """Idempotent teardown: end the sidecar if this run started it, then the client."""
        self._client.shutdown()

    def _step_options(self) -> dict[str, Any]:
        """Extra ``step`` request fields beside the action. Default: none."""
        return {}

    def _after_reset_reply(self, reply: dict[str, Any]) -> None:
        """Update backend-specific reset metadata before the HAL validates it."""

    def _wrap_obs(self, raw: dict[str, Any]) -> Observation:
        """Unwrap the sidecar's raw ``observation`` dict — backend-specific."""
        raise NotImplementedError
