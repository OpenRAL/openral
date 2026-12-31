"""FastAPI app for the robot dashboard (ADR-0129).

One ASGI app, served by up to two listeners (``remote_auth``):

* ``/`` — the robot UI (``ui_assets``), or the built-in ``static/fallback.html``
  (status + E-STOP) when no UI is installed. ``/viz/`` — the pinned Lichtblick 3D
  view (``viz_assets``).
* ``GET /api/config``, ``/api/manifest``, ``/api/state``, ``/api/stream[?images=0]``
  (SSE), ``/api/camera/{source}/snapshot.jpg``, ``/api/traces``,
  ``/api/spans/{trace_id}`` — reads.
* ``POST /api/actions/{id}`` — the manifest's actions: ``estop``, ``estop_reset``,
  ``prompt``, ``skill:<rskill id>``. Role, LAN and remote-control rules are applied
  here, every action is announced on ``/openral/operator_action`` for the compliance
  recorder, and the safety kernel still disposes all motion.
* ``POST /api/viz/ticket``, ``WS /ws`` — the 3D view's
  ticketed proxy to ``foxglove_bridge`` on loopback.
* ``POST /api/transcribe`` — operator speech to text, on the host.
* ``/v1/traces``, ``/v1/metrics``, ``/v1/logs`` — the OTLP/HTTP receiver, on the local
  listener only: loopback, plus LAN hosts with ``$OPENRAL_DASHBOARD_LAN_INGEST=1``.
"""

from __future__ import annotations

import ast
import asyncio
import base64
import binascii
import contextlib
import hashlib
import http
import importlib
import io
import ipaddress
import itertools
import json
import math
import mimetypes
import os
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import uuid
import zlib
from collections.abc import AsyncIterator, Awaitable, Callable, Iterator, Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any
from urllib.parse import urlsplit

import httpx
import jsonschema
import structlog
from fastapi import FastAPI, HTTPException, Request, Response, WebSocket
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, StreamingResponse
from google.protobuf.message import DecodeError
from openral_core import (
    ACTOR_KEY_ENV,
    REMOTE_CONTROL_ENV,
    WRITE_CONTROLS_ENV,
    ManifestAction,
    RobotEnrolment,
    RobotManifest,
    enrolment_path,
    pseudonymous_actor_id,
    robot_secret_path,
)
from openral_core.exceptions import ROSConfigError
from openral_core.robot_ui import CORRELATION_ID_PATTERN
from openral_core.ros_log_dir import writable_ros_log_dir
from openral_core.ros_security import (
    missing_keys_hint,
    ros_security_enabled,
    running_robot_security,
)
from openral_core.stop_epoch import KernelStatus, StopAcknowledgement, UnansweredReset
from opentelemetry.proto.collector.logs.v1.logs_service_pb2 import (
    ExportLogsServiceRequest,
    ExportLogsServiceResponse,
)
from opentelemetry.proto.collector.metrics.v1.metrics_service_pb2 import (
    ExportMetricsServiceRequest,
    ExportMetricsServiceResponse,
)
from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import (
    ExportTraceServiceRequest,
    ExportTraceServiceResponse,
)

from openral_observability.dashboard.bridge_relay import BridgeRelay
from openral_observability.dashboard.estop_publisher import (
    KERNEL_NODE,
    hal_nodes,
    stop_receivers,
)
from openral_observability.dashboard.remote_auth import (
    ROLE_RANK,
    Principal,
    TokenVerifier,
    VizTickets,
    allowed_origins,
    bearer,
    is_remote,
    load_enrolment,
)
from openral_observability.dashboard.store import TelemetryStore
from openral_observability.dashboard.ui_assets import ui_dir

if TYPE_CHECKING:
    from websockets.asyncio.client import ClientConnection

__all__ = ["LAN_INGEST_ENV", "create_app"]

_logger = structlog.get_logger(__name__)

_STATIC_DIR = Path(__file__).parent / "static"


def _write_controls_enabled() -> bool:
    """Whether skills may run from the dashboard (``$OPENRAL_DASHBOARD_WRITE_CONTROLS=1``)."""
    return os.environ.get(WRITE_CONTROLS_ENV, "") == "1"


_REMOTE_CONTROL_OFF = (
    "remote control is off: turn on Remote control in Settings on openral.com, or set "
    f"{REMOTE_CONTROL_ENV}=1 on the robot (an OFF wins); it applies at the "
    "next start, not live"
)
_WRITE_CONTROLS_OFF = (
    "write controls are off: turn on Skill controls in Settings on openral.com, or set "
    f"{WRITE_CONTROLS_ENV}=1 on the robot (an OFF wins); it applies at the "
    "next deploy start, not live"
)
# Both stay under the console's 200-character cut.


def _remote_control_enabled() -> bool:
    """Whether reset, prompt and skills may run over the tunnel (default off; E-STOP always)."""
    return os.environ.get(REMOTE_CONTROL_ENV, "") == "1"


LAN_INGEST_ENV = "OPENRAL_DASHBOARD_LAN_INGEST"
"""Opt-in for OTLP ingest on ``/v1/*`` from LAN hosts; loopback always may (ADR-0017)."""


def _lan_ingest_enabled() -> bool:
    """Whether other hosts may export OTLP here (``$OPENRAL_DASHBOARD_LAN_INGEST=1``)."""
    return os.environ.get(LAN_INGEST_ENV, "") == "1"


# Request-body budget, raw AND gzip-decoded (OTLP batches carry camera
# thumbnails, so this is generous; it exists to stop a gzip bomb, not to tune).
_MAX_BODY_BYTES = 64 * 1024 * 1024

_SAFE_METHODS = frozenset({"GET", "HEAD", "OPTIONS"})
# The only writes a LAN client (non-loopback, local listener) may make: E-STOP, a ticket
# to watch the 3D view, and — only with $OPENRAL_DASHBOARD_LAN_INGEST=1 — OTLP ingest on
# /v1/* (a robot computer exporting to a dashboard on the LAN, ADR-0017): off by default,
# so a LAN host cannot fill the event log or fake safety telemetry. The UI and the other
# actions are read-only from the LAN (ADR-0129 §3); the remote listener refuses /v1/*.
_LAN_WRITES = frozenset({"/api/actions/estop", "/api/viz/ticket"})
_DEFAULT_BRIDGE_URL = "ws://127.0.0.1:8765"
_WS_POLICY_VIOLATION = 1008
_WS_UNAVAILABLE = 1011

# E-STOP never waits for a manifest: it is resolvable before the runtime has sent one.
_ESTOP = ManifestAction(id="estop", kind="estop", label="E-STOP", min_role="viewer", remote=True)
# Speech to text runs under the prompt action's rules (operator; remote control on).
_TRANSCRIBE = ManifestAction(
    id="transcribe", kind="prompt", label="Transcribe", min_role="operator", remote=False
)


# Headers Cloudflare's edge adds to every request it forwards. The tunnel targets the
# remote listener only; one of them on the local listener means a tunnel (or another
# proxy) was pointed at it, and such a request must never be the local operator.
_TUNNEL_HEADERS = ("cf-ray", "cf-connecting-ip", "cf-warp-tag-id", "cf-ipcountry", "cf-visitor")


def _via_tunnel(headers: Mapping[str, str]) -> bool:
    """Whether a local-listener request carries Cloudflare-forwarded headers."""
    return any(h in headers for h in _TUNNEL_HEADERS) or (
        "cloudflare" in headers.get("cdn-loop", "").lower()
    )


def _is_loopback(host: str) -> bool:
    """Whether ``host`` (a client address) is this machine."""
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


# DNS rebinding: a page on evil.example rebound to 127.0.0.1 is same-origin with itself
# (its Origin matches its Host), so a loopback client is the local operator only when
# Host names this machine (``app.state.local_hosts``; ``run_dashboard`` adds the bind address).
_LOCAL_HOSTS = frozenset({"localhost", "127.0.0.1", "::1", socket.gethostname().lower()})


def _local_host(host_header: str, allowed: set[str]) -> bool:
    """Whether a ``Host`` header names this machine (any port)."""
    host = urlsplit(f"//{host_header}").hostname or ""
    return host in allowed or host.endswith(".localhost")


def _cross_origin(request: Request) -> bool:
    """True when a browser marked ``request`` as coming from another origin.

    Browsers send ``Origin`` on every cross-origin POST (form or fetch, CORS or
    not), so an ``Origin`` whose host:port differs from ``Host`` is a page on
    another site driving the operator's browser (CSRF). No ``Origin`` means a
    non-browser client (curl, ``openral``, an OTLP exporter) and is allowed;
    ``Origin: null`` (sandboxed iframe, file://) is refused. Local listener only:
    the remote listener checks ``Origin`` against its allowlist instead.
    """
    origin = request.headers.get("origin")
    if origin is None:
        return False
    return urlsplit(origin).netloc.lower() != request.headers.get("host", "").lower()


# Background tasks (skill-result drains, post-E-STOP announcements) are kept
# here so the event loop does not GC them before they finish. Each task removes
# itself from this set in its own done-callback.
_BACKGROUND_TASKS: set[asyncio.Task[None]] = set()


def _in_background(coro: Awaitable[None]) -> None:
    task: asyncio.Task[None] = asyncio.ensure_future(coro)
    _BACKGROUND_TASKS.add(task)
    task.add_done_callback(_BACKGROUND_TASKS.discard)


# Runs a command that the kernel ends with this dashboard. A wrapper, not a ``preexec_fn``: that
# may deadlock beside rclpy's threads. ``prctl`` is Linux only; elsewhere the command just runs.
_TIED_EXEC = """
import ctypes, os, signal, sys
try:
    ctypes.CDLL(None).prctl(1, signal.SIGKILL)  # PR_SET_PDEATHSIG; exec keeps it
except (AttributeError, OSError):
    pass
if os.getppid() != int(sys.argv[1]):
    sys.exit(1)  # the dashboard went before the call above
os.execv(sys.argv[2], sys.argv[2:])
"""


async def _spawn_tied(*argv: str, stdout: int, stderr: int) -> asyncio.subprocess.Process:
    """Start a ``ros2`` / ``openral`` command that must not act once the dashboard is gone.

    A reset, jog, prompt, skill goal or announcement may wait for its receiver. Left behind by
    a dashboard that stopped, crashed or was killed, it would act whenever one appears: release
    or move a robot nobody is watching. So it dies with the dashboard, by SIGKILL, which also
    never cancels a skill goal that was accepted already: that one belongs to the runner.
    An E-STOP is the exception, see ``_spawn_estop_pub``.
    """
    return await asyncio.create_subprocess_exec(
        sys.executable, "-I", "-S", "-c", _TIED_EXEC, str(os.getpid()), *argv,
        stdout=stdout, stderr=stderr,
    )  # fmt: skip


# Regex to extract the goal ID from `ros2 action send_goal` stdout.
_GOAL_ACCEPTED_RE = re.compile(r"Goal accepted with ID:\s*(\S+)")
_GOAL_REJECTED_PHRASE = "Goal was rejected"

# Default acceptance timeout in seconds (overridden by env).
_DEFAULT_SKILL_ACCEPT_TIMEOUT_S = 12.0

# Lichtblick's web build (served at /viz/) loads ES modules and WebAssembly:
# browsers reject an ESM import served as text/plain, and streaming wasm
# compilation wants application/wasm.
mimetypes.add_type("text/javascript", ".mjs")
mimetypes.add_type("application/wasm", ".wasm")


async def _read_goal_decision(
    stdout: asyncio.StreamReader,
) -> tuple[str | None, bool, list[str]]:
    """Read stdout lines until ``Goal accepted with ID`` or ``Goal was rejected``.

    Returns ``(goal_id, rejected, captured_lines)`` where exactly one of
    ``goal_id`` (non-None) or ``rejected=True`` is set on a decision line.
    If EOF arrives before either marker, both are falsy and ``captured_lines``
    holds the full output.
    """
    captured: list[str] = []
    goal_id: str | None = None
    rejected = False
    async for raw in stdout:
        line = raw.decode("utf-8", errors="replace").rstrip()
        captured.append(line)
        m = _GOAL_ACCEPTED_RE.search(line)
        if m:
            goal_id = m.group(1)
            return goal_id, rejected, captured
        if _GOAL_REJECTED_PHRASE in line:
            rejected = True
            return goal_id, rejected, captured
    return goal_id, rejected, captured


async def _drain_skill_goal_stdout(
    stdout: asyncio.StreamReader,
    proc: asyncio.subprocess.Process,
    captured_lines: list[str],
    goal_id: str,
    skill_id: str,
    *,
    store: TelemetryStore | None = None,
) -> None:
    """Drain remaining ``stdout`` after goal acceptance and audit-log the outcome.

    With ``store``, the outcome also becomes ``topics.skill_result`` for this
    ``goal_id`` (``TelemetryStore.set_skill_result``, #662); a drain that fails
    records the goal as finished with no success, so a caller is never left waiting.

    Runs as a background ``asyncio.Task`` — must catch all exceptions and log
    them (never crash the event loop). Started by ``_skill_execute_response``
    after the action server accepts the goal, so the eventual outcome is
    still audit-logged.
    """
    remaining: list[str] = list(captured_lines)
    try:
        async for raw in stdout:
            remaining.append(raw.decode("utf-8", errors="replace").rstrip())
        await proc.wait()
        fields = _goal_result_fields(remaining)
        success = fields.get("success") == "True"
        failure_reason = fields.get("failure_reason") or None
        trace_id = fields.get("trace_id") or None
        _logger.warning(
            "dashboard_skill_result",
            goal_id=goal_id,
            skill_id=skill_id,
            success=success,
            trace_id=trace_id,
            failure_reason=failure_reason,
        )
        if store is not None:
            store.set_skill_result(
                _skill_result(
                    goal_id,
                    skill_id,
                    "finished",
                    success=success,
                    failure_reason=failure_reason,
                    trace_id=trace_id,
                )
            )
    except Exception as exc:  # background task must log, never crash
        _logger.warning(
            "dashboard_skill_drain_error",
            goal_id=goal_id,
            skill_id=skill_id,
            error=str(exc),
        )
        if store is not None:
            store.set_skill_result(
                _skill_result(
                    goal_id, skill_id, "finished", success=False, failure_reason=f"drain: {exc}"
                )
            )


_RESULT_FIELD_RE = re.compile(r"^\s*(success|failure_reason|trace_id)\s*[:=]\s*(.*?)\s*$")


def _goal_result_fields(lines: list[str]) -> dict[str, str]:
    """``success`` / ``failure_reason`` / ``trace_id`` from ``ros2 action send_goal`` output.

    Each is a field at the start of its own line (``success: True``, or ``success=True``),
    the last one wins, and a string loses the quotes ``ros2 action`` prints. A field's
    name inside another field's text (a failure reason quoting "success: True") is text.

    Example:
        >>> out = [
        ...     "Result:",
        ...     "    success: False",
        ...     "    failure_reason: 'precondition: expected success: True from gripper'",
        ... ]
        >>> f = _goal_result_fields(out)
        >>> f["success"], f["failure_reason"]
        ('False', 'precondition: expected success: True from gripper')
        >>> _goal_result_fields(["success=True"])["success"]
        'True'
    """
    out: dict[str, str] = {}
    for line in lines:
        m = _RESULT_FIELD_RE.match(line)
        if m:
            out[m.group(1)] = m.group(2).strip("'\"")
    return out


def _skill_result(
    goal_id: str,
    skill_id: str,
    state: str,
    *,
    success: bool | None = None,
    failure_reason: str | None = None,
    trace_id: str | None = None,
) -> dict[str, Any]:
    """One ``topics.skill_result`` record (``TelemetryStore.set_skill_result``)."""
    return {
        "goal_id": goal_id,
        "skill_id": skill_id,
        "state": state,
        "success": success,
        "failure_reason": failure_reason,
        "trace_id": trace_id,
        "ts_unix": time.time(),
    }


# ── Operator voice prompt (POST /api/transcribe) ──────────────────────────────
# The robot UI's mic POSTs captured operator speech here (ADR-0129 §2, openral#519).
# We transcribe it with a local CPU Whisper model (faster-whisper / CTranslate2) and
# hand the text back for the prompt action. The audio never leaves the robot's host;
# from openral.com it reaches it through the tunnel, so remote clips get a tighter
# budget. faster-whisper ships with the dashboard extra so this works out of the box;
# the endpoint still degrades to a 503 (rather than crashing the dashboard) on the
# off chance the dependency is ever stripped.
_STT_MAX_BYTES = 25 * 1024 * 1024  # body cap, read no further — a 30 s 16 kHz mono WAV is ~1 MB.
# Through the tunnel: 30 s of the console's Opus is ~120 KB; 30 s of 48 kHz 16-bit mono
# WAV (2.9 MB) fits, stereo or float32 WAV of that length does not.
_STT_REMOTE_MAX_BYTES = 4 * 1024 * 1024
# Decoded budget: a compressed clip under _STT_MAX_BYTES can still expand to
# hours of PCM, so decoding stops at this many seconds instead of buffering it.
_STT_MAX_SECONDS = 120
# Over the tunnel (remote listener): the console stops recording at 15 s, so this
# leaves headroom for the container and refuses anything a hand-made upload stretches.
_STT_REMOTE_MAX_SECONDS = 30
_STT_SAMPLE_RATE = 16_000  # Whisper's input rate.
_STT_MODEL_CACHE: dict[str, Any] = {}  # name → WhisperModel; loaded once, reused.


class _STTUnavailableError(RuntimeError):
    """Raised when faster-whisper is not importable in this environment."""


class _STTAudioTooLongError(ValueError):
    """Raised when the decoded clip exceeds the request's ``max_seconds`` budget."""


def _skip_invalid_frames(frames: Iterator[Any]) -> Iterator[Any]:
    """Yield decoded frames, skipping corrupt ones as ``faster_whisper.decode_audio`` does."""
    import av

    while True:
        try:
            yield next(frames)
        except StopIteration:
            return
        except av.error.InvalidDataError:
            continue


def _decode_audio_bounded(audio: bytes, max_seconds: int) -> Any:
    """Decode ``audio`` to 16 kHz mono float32, stopping at ``max_seconds``.

    Mirrors ``faster_whisper.decode_audio`` (PyAV + s16 resample) but counts
    samples as frames arrive, so a highly compressed upload cannot make the
    decoder buffer its full expansion.

    Raises:
        _STTAudioTooLongError: the decoded clip exceeds the duration budget.
    """
    import av  # faster-whisper's own decoder dependency
    import numpy as np

    max_samples = max_seconds * _STT_SAMPLE_RATE
    resampler = av.audio.resampler.AudioResampler(
        format="s16", layout="mono", rate=_STT_SAMPLE_RATE
    )
    chunks: list[Any] = []
    n = 0
    with av.open(io.BytesIO(audio), mode="r", metadata_errors="ignore") as container:
        # Trailing None flushes the resampler.
        for frame in itertools.chain(_skip_invalid_frames(container.decode(audio=0)), [None]):
            for out in resampler.resample(frame):
                pcm = out.to_ndarray().reshape(-1)
                n += pcm.size
                if n > max_samples:
                    raise _STTAudioTooLongError
                chunks.append(pcm)
    if not chunks:
        return np.zeros(0, dtype=np.float32)
    return np.concatenate(chunks).astype(np.float32) / 32768.0


def _transcribe_sync(audio: bytes, max_seconds: int) -> tuple[str, str]:
    """Load (once, cached) the local Whisper model and transcribe ``audio``.

    Blocking CPU work — call via ``asyncio.to_thread``, never on the event
    loop. Returns ``(text, model_name)``. The model, device and compute type
    are env-selectable (``OPENRAL_STT_MODEL`` / ``_DEVICE`` / ``_COMPUTE``),
    defaulting to ``base.en`` on CPU with int8 quantization so it runs on any
    operator host. ``audio`` may be any container PyAV can decode (WAV, WebM/
    Opus, …); ``_decode_audio_bounded`` decodes and resamples it to 16 kHz mono,
    stopping at ``max_seconds`` before the model is loaded.

    Raises:
        _STTUnavailableError: faster-whisper is not importable (it ships with the
            dashboard extra, so this only fires if the dependency was stripped).
        _STTAudioTooLongError: the decoded clip exceeds ``max_seconds``.
    """
    try:
        # ships with the dashboard extra — untyped when present, ImportError if stripped.
        import faster_whisper  # type: ignore[import-not-found,import-untyped,unused-ignore]
    except ImportError as exc:  # ModuleNotFoundError + a shadowed/None sys.modules entry
        raise _STTUnavailableError from exc
    pcm = _decode_audio_bounded(audio, max_seconds)  # before the model load: refuse cheaply
    name = os.environ.get("OPENRAL_STT_MODEL", "base.en")
    model = _STT_MODEL_CACHE.get(name)
    if model is None:
        device = os.environ.get("OPENRAL_STT_DEVICE", "cpu")
        compute = os.environ.get("OPENRAL_STT_COMPUTE", "int8")
        _logger.info("stt.model_load", model=name, device=device, compute_type=compute)
        model = faster_whisper.WhisperModel(name, device=device, compute_type=compute)
        _STT_MODEL_CACHE[name] = model
    segments, _info = model.transcribe(pcm, beam_size=1)
    return " ".join(seg.text.strip() for seg in segments).strip(), name


async def _transcribe_response(audio: bytes, *, remote: bool) -> JSONResponse:
    """Transcribe captured operator speech to text (see module note above).

    ``remote``: the request came through the tunnel, so the clip gets
    ``_STT_REMOTE_MAX_SECONDS`` instead of ``_STT_MAX_SECONDS``.
    """
    max_seconds = _STT_REMOTE_MAX_SECONDS if remote else _STT_MAX_SECONDS
    if not audio:
        return _error(400, "empty audio body")
    try:
        text, model_name = await asyncio.to_thread(_transcribe_sync, audio, max_seconds)
    except _STTUnavailableError:
        return _error(503, "speech-to-text unavailable — faster-whisper is not importable")
    except _STTAudioTooLongError:
        return _error(413, f"audio too long (> {max_seconds} s decoded)")
    except Exception as exc:  # decode/runtime errors surface as 422 — logged, never swallowed
        _logger.warning("stt.transcribe_failed", error=str(exc))
        return _error(422, f"transcription failed: {exc}")
    return JSONResponse({"status": "ok", "text": text, "model": model_name})


async def _prompt_response(
    text: str,
    correlation_id: str | None = None,
    *,
    new_goal: bool = False,
    publisher: Any = None,
) -> JSONResponse:
    """Publish an operator prompt via ``openral prompt``.

    The reply carries ``correlation_id``: the caller's, or one made here. The mission
    this prompt starts has the same id in ``topics.reasoner.mission``; a prompt the
    reasoner takes as a reply to a mission in progress starts none (send ``new_goal``).

    Shells out so the wire shape (PromptStamped on
    ``/openral/prompt_in/dashboard``, fanned out by ``prompt_router_node`` at
    priority 100) matches the CLI exactly. The console script is ``openral``,
    the single entry point.
    """
    correlation_id = correlation_id or uuid.uuid4().hex
    # The dashboard's persistent publisher, matched since launch (openral#679): a shell-out
    # per prompt races discovery and sometimes lost a prompt it reported sent.
    if publisher is not None and getattr(publisher, "prompts", False):
        metadata: dict[str, object] = {"source_dashboard": True, "correlation_id": correlation_id}
        if new_goal:
            metadata["new_goal"] = True
        matched = publisher.prompt(text, json.dumps(metadata, sort_keys=True))
        if matched == 0:
            return _error(503, "no prompt router on the robot's graph: the reasoner isn't running")
        if matched is not None:
            return JSONResponse({"ok": True, "correlation_id": correlation_id, "matched": matched})
    openral = shutil.which("openral")
    if openral is None:
        return _error(503, "`openral` not on PATH; source the workspace install first")
    proc = await _spawn_tied(
        openral,
        "prompt",
        "--topic",
        "/openral/prompt_in/dashboard",
        f"--correlation-id={correlation_id}",
        *(["--new-goal"] if new_goal else []),
        "--",  # the operator's text is never an option, even when it starts with "-"
        text,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    try:
        stdout_b, stderr_b = await asyncio.wait_for(proc.communicate(), timeout=10.0)
    except TimeoutError:
        proc.kill()
        await proc.wait()
        return _error(504, "openral prompt timed out after 10 s")
    stdout = stdout_b.decode("utf-8", errors="replace").strip()
    stderr = stderr_b.decode("utf-8", errors="replace").strip()
    if proc.returncode != 0:
        return JSONResponse(
            {
                "ok": False,
                "error": "openral prompt failed",
                "returncode": proc.returncode,
                "stderr": stderr,
            },
            status_code=502,
        )
    return JSONResponse(
        {"ok": True, "correlation_id": correlation_id, "stdout": stdout, "stderr": stderr}
    )


def _released_since(store: Any, generation: int | None) -> bool:
    """Whether no stop was recorded since ``generation`` was read (``None``: unguarded)."""
    return generation is None or store is None or store.estop_generation == generation


def _stopped_by(store: Any) -> str:
    """Why the kernel is stopped, as it last said; ``""`` when it is not or never said."""
    status = store.snapshot()["topics"].get("safety_status") or {}
    if not status.get("latched"):
        return ""
    return f"{status['drop_reason_label']}: {status['detail']}"


#: The kernel's answer to a reset that found nothing latched (``lifecycle_kernel.cpp``).
_NOTHING_TO_RESET = "no estop to reset"
#: How long the dashboard waits for the kernel's answer to a reset, and how often it then looks
#: for the kernel's next status.
_RESET_ANSWER_S = 15.0
_RESET_STATUS_LOOK_S = 0.05
_NO_ANSWER_STOPPED = (
    "the kernel did not answer the reset and reports that it is still stopped: try again"
)
_NO_ANSWER_UNKNOWN = (
    "no answer to the reset, and the kernel's status does not tell if it worked. Treat the robot "
    "as free to move until the status keeps saying stopped; press E-STOP to be sure"
)


async def _released_without_an_answer(asked: KernelStatus, store: Any) -> bool | None:
    """What the reset did, by the statuses the kernel sends from here on (``UnansweredReset``)."""
    if store is None:
        return None
    reset = UnansweredReset(asked, store.kernel_status)
    for _ in range(int(reset.WAIT_S / _RESET_STATUS_LOOK_S)):
        await asyncio.sleep(_RESET_STATUS_LOOK_S)
        released = reset.by(store.kernel_status, time.monotonic())
        if released is not None:
            return released
    return None


_TRIGGER_MESSAGE = re.compile(r"""message=('(?:[^'\\]|\\.)*'|"(?:[^"\\]|\\.)*")""")


def _reset_refusal(stdout: str) -> str:
    """Why the kernel refused a reset, in its own words (``ros2 service call`` prints the repr)."""
    match = _TRIGGER_MESSAGE.search(stdout.rpartition("response:")[2])
    why = str(ast.literal_eval(match.group(1))) if match else ""
    return "the kernel refused the reset" + (f": {why}" if why else "")


async def _estop_reset_response(
    estop: Any = None, store: Any = None, generation: int | None = None, stopped_by: str = ""
) -> JSONResponse:
    """Clear a latched safety e-stop via the kernel's ``/openral/estop_reset``.

    The C++ safety kernel latches on a violation and drops every candidate chunk
    until this ``std_srvs/Trigger`` service is called — so after an e-stop NO
    prompt does anything until the latch is cleared. The reset itself is a
    ``ros2 service call`` (a service is request/response, so no discovery race).
    The kernel enforces a post-estop cooldown; an early call returns
    ``success=false`` (HTTP 409, ``error`` carries the kernel's own reason: a cooldown passes,
    a kernel whose launch is gone needs a new deploy). On success the kernel itself
    releases the HAL and runner on ``/openral/estop_cleared``, naming the newest stop it
    covers (ADR-0140). Re-prompt once this succeeds. With ``generation`` (read from
    ``store.estop_generation`` before the call), a stop recorded while the call was awaited
    stops the kernel again and answers 409. The answer carries ``stopped_by``, the
    stop as the kernel's last status before the reset named it; ``""`` when the kernel answers
    that nothing was stopped, such as to a second reset right behind the first.

    The answer can be lost although the kernel released the stop. Without one the kernel's next
    statuses decide (``UnansweredReset``): released answers as an accepted reset, still stopped
    or unknown is a 504 that says which.
    """
    ros2 = shutil.which("ros2")
    if ros2 is None:
        return _error(503, "`ros2` not on PATH; source the workspace install first")
    asked = KernelStatus(0, False, 0) if store is None else store.kernel_status
    proc = await _spawn_tied(
        ros2,
        "service",
        "call",
        "/openral/estop_reset",
        "std_srvs/srv/Trigger",
        "{}",
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    try:
        stdout_b, stderr_b = await asyncio.wait_for(proc.communicate(), _RESET_ANSWER_S)
    except TimeoutError:
        proc.kill()
        await proc.wait()
        released = await _released_without_an_answer(asked, store)
        if not released:
            return _error(504, _NO_ANSWER_UNKNOWN if released is None else _NO_ANSWER_STOPPED)
        stdout_b, stderr_b = b"success=True: no answer, but the kernel reports the release", b""
        returncode: int | None = 0
    else:
        returncode = proc.returncode
    stdout = stdout_b.decode("utf-8", errors="replace").strip()
    stderr = stderr_b.decode("utf-8", errors="replace").strip()
    if returncode != 0:
        return JSONResponse(
            {
                "ok": False,
                "error": "ros2 service call /openral/estop_reset failed",
                "returncode": returncode,
                "stderr": stderr,
            },
            status_code=502,
        )
    # Trigger response renders as `success=True/False, message='…'`.
    accepted = "success=True" in stdout
    if accepted and not _released_since(store, generation):
        return _stale_release_response(stdout, await _relatch(estop, store))
    return JSONResponse(
        {
            "ok": accepted,
            "accepted": accepted,
            "stopped_by": "" if _NOTHING_TO_RESET in stdout else stopped_by,
            "stdout": stdout,
            **({} if accepted else {"error": _reset_refusal(stdout)}),
        },
        status_code=200 if accepted else 409,
    )


def _jog_owner(principal: Principal, client_ip: str) -> str:
    """Who holds a jog session: the token's user remotely, the client address locally."""
    return principal.sub or client_ip


_RELATCH_UNCONFIRMED = " — stopping the robot again was NOT confirmed: press the independent E-STOP"


async def _relatch(estop: Any = None, store: Any = None) -> str:
    """Stop again: a release the kernel accepted was not carried through (#847 review).

    A newer stop may have reached the kernel first, so the release cleared it there; or the
    HAL and runner were never released. The kernel must latch again, not only the HAL and
    runner stay latched. Returns ``""`` when the stop was sent, else a note for the error
    that the operator must stop the robot themselves (#877 review).
    """
    resp = await _send_estop(estop, store=store)
    return "" if resp.status_code == http.HTTPStatus.OK else _RELATCH_UNCONFIRMED


def _stale_release_response(stdout: str, relatch_note: str = "") -> JSONResponse:
    """409 for a release the kernel accepted after a newer stop was recorded (#847 review)."""
    return JSONResponse(
        {
            "ok": False,
            "accepted": False,
            "stdout": stdout,
            "error": "a newer stop was recorded while the release was pending: not released"
            + relatch_note,
        },
        status_code=409,
    )


_JOG_SESSION_ID = re.compile(r"session_id='([0-9a-f]*)'")


async def _jog_service_response(  # noqa: PLR0911  # reason: one return per outcome
    service: str,
    estop: Any = None,
    store: Any = None,
    generation: int | None = None,
    session_id: str = "",
) -> tuple[JSONResponse, str]:
    """Call the kernel's ``/openral/jog_start`` or ``/openral/jog_stop`` (#847).

    ``openral_msgs/JogSession`` on the dashboard's persistent node (``estop``) once it has
    discovered the kernel's service, else through ``ros2 service call`` like the reset (a
    fresh node per call, 5-10 s of discovery on a busy graph). Opening a
    session clears the kernel's latch, so the HAL and runner are un-latched the way a reset
    does (``/openral/estop_cleared``); the kernel then drops every chunk but a jog step until
    the session ends. A refusal (nothing latched, the cooldown, a session already open, a
    foreign ``session_id`` on stop) is HTTP 409 with the kernel's message, and so is a start
    accepted after a newer stop (``generation``, as the reset). A start that may have opened
    a session nobody will hold (accepted after a newer stop, unanswered, or without an id)
    stops the robot again (#847 review). Returns the response and, for an accepted start, the
    new session's id (kept server-side, never sent to the browser). The caller records the
    session, then un-latches the HAL and runner.
    """
    answer: tuple[bool, str, str] | None = None
    if estop is not None and hasattr(estop, "jog_session"):
        try:
            answer = await asyncio.to_thread(estop.jog_session, service, session_id, 15.0)
        except TimeoutError:
            note = await _relatch(estop, store) if service == "/openral/jog_start" else ""
            return _error(
                504, f"{service} timed out after 15 s — is the jog enabled on the kernel?{note}"
            ), ""
    if answer is not None:
        # The dashboard's persistent node made the call (no discovery wait).
        accepted, message, answered_id = answer
        new_id = answered_id if accepted else ""
        stdout = f"response: success={accepted}, message={message!r}"
    else:
        ros2 = shutil.which("ros2")
        if ros2 is None:
            return _error(503, "`ros2` not on PATH; source the workspace install first"), ""
        proc = await _spawn_tied(
            ros2,
            "service",
            "call",
            service,
            "openral_msgs/srv/JogSession",
            json.dumps({"session_id": session_id}),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        try:
            stdout_b, stderr_b = await asyncio.wait_for(proc.communicate(), timeout=15.0)
        except TimeoutError:
            proc.kill()
            await proc.wait()
            note = await _relatch(estop, store) if service == "/openral/jog_start" else ""
            return _error(
                504, f"{service} timed out after 15 s — is the jog enabled on the kernel?{note}"
            ), ""
        stdout = stdout_b.decode("utf-8", errors="replace").strip()
        if proc.returncode != 0:
            return _error(
                502, f"ros2 service call {service} failed: {stderr_b.decode().strip()}"
            ), ""
        accepted = "success=True" in stdout
        # `ros2 service call` echoes the request (session_id='' on a start) before the response.
        match = _JOG_SESSION_ID.search(stdout.rpartition("response:")[2])
        new_id = match.group(1) if accepted and match else ""
        stdout = _JOG_SESSION_ID.sub("session_id='<held by the dashboard>'", stdout)
    if accepted and service == "/openral/jog_start" and not new_id:
        note = await _relatch(estop, store)
        return _error(502, f"{service} returned no session id: {stdout!r}{note}"), ""
    if accepted and service == "/openral/jog_start" and not _released_since(store, generation):
        return _stale_release_response(stdout, await _relatch(estop, store)), ""
    return JSONResponse(
        {
            "ok": accepted,
            "accepted": accepted,
            "stdout": stdout,
            **({} if accepted else {"error": f"the kernel refused {service}"}),
        },
        status_code=200 if accepted else 409,
    ), new_id


#: #847: how long a jog step waits for the safety kernel's verdict on ``/openral/safety_status``.
_JOG_VERDICT_WAIT_S = 3.0


async def _jog_step_response(  # noqa: PLR0911  # reason: one return per outcome
    session_id: str, joint: str, delta: float, estop: Any = None, store: Any = None
) -> JSONResponse:
    """Send one jog step to the safety kernel's ``/openral/jog_step`` and return its verdict.

    #847. The step carries a fresh ``step_id``; the kernel runs every open check and echoes
    the id in the step's verdict on ``/openral/safety_status`` (``TelemetryStore.jog_verdict``).
    With ``store``: 200 when admitted, 409 with the kernel's reason when refused, 504 when no
    verdict comes (a step the kernel ignores, as one with another session's id, has none).
    Matching by id, a verdict is this step's own, across concurrent steps and kernel restarts.
    Without ``store``, ``accepted`` only means delivered. Sent on the dashboard's persistent
    node (``estop``) when it carries jog steps, else by a ``ros2 topic pub`` shell-out.
    """
    step_id = uuid.uuid4().hex
    sent = estop.jog_step(session_id, joint, delta, step_id) if estop is not None else None
    if sent == 0:
        return _error(503, "no safety kernel subscribes to /openral/jog_step — is the jog enabled?")
    if sent is None:
        ros2 = shutil.which("ros2")
        if ros2 is None:
            return _error(503, "`ros2` not on PATH; source the workspace install first")
        payload = json.dumps(
            {"session_id": session_id, "joint": joint, "delta": delta, "step_id": step_id}
        )
        proc = await _spawn_tied(
            ros2,
            "topic",
            "pub",
            "--once",
            "--wait-matching-subscriptions",
            "1",
            "/openral/jog_step",
            "openral_msgs/msg/JogStep",
            payload,
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.PIPE,
        )
        try:
            _, stderr_b = await asyncio.wait_for(proc.communicate(), timeout=10.0)
        except TimeoutError:
            proc.kill()
            await proc.wait()
            return _error(504, "jog step not delivered in 10 s — is the jog enabled on the kernel?")
        if proc.returncode != 0:
            msg = stderr_b.decode().strip()
            return _error(502, f"ros2 topic pub /openral/jog_step failed: {msg}")
    if store is None:
        return JSONResponse({"ok": True, "accepted": True})
    deadline = time.monotonic() + _JOG_VERDICT_WAIT_S
    while time.monotonic() < deadline:
        verdict = store.jog_verdict(step_id)
        if verdict is not None:
            admitted, text = verdict
            if not admitted:
                return _error(409, f"jog step refused: {text}")
            return JSONResponse({"ok": True, "admitted": True, "detail": text})
        await asyncio.sleep(0.05)
    return _error(
        504,
        f"no verdict from the safety kernel in {_JOG_VERDICT_WAIT_S:g} s (is the session "
        "still open?)",
    )


#: ``ros2`` graph queries look for themselves. The ROS daemon answers from its own view, which
#: was seen to list dead nodes and miss a kernel that had just started.
_NO_DAEMON = ("--no-daemon", "--spin-time", "2")

#: How long each ``ros2`` look for an E-STOP's receivers listens, the last one for every later
#: look. Fast DDS announces a new program for about half a second and then every 3 s: a 2 s look
#: missed a running kernel 8 times in 36, one longer than that period never did.
_ESTOP_LOOKS_S = (2, 5, 2)

#: How long an E-STOP is repeated for the safety kernel before it answers "not confirmed".
#: A kernel that was latched already answers with its 1 Hz status, so well over a second.
_ESTOP_CONFIRM_S = 2.5
#: An E-STOP no kernel is known to have heard is sent until the dashboard's own stop node is this
#: old, also after the answer: Fast DDS took up to 3.2 s to show a new node a running kernel. Two
#: of its 3 s announcements, and some.
_ESTOP_NEW_NODE_S = 8.0
_ESTOP_CONFIRM_POLL_S = 0.1
_ESTOP_ACK_LOOKS = 10
#: The same for the ``ros2`` shell-out, whose publisher and graph query each start cold.
_ESTOP_SHELL_CONFIRM_S = 10.0
#: How long the shell-out goes on publishing once the kernel is listed: its publisher may match
#: the kernel a moment after the graph query names it.
_ESTOP_SHELL_REPEAT_S = 1.0
#: How long the shell-out's publisher waits for a first subscriber, longer than any press waits
#: for it: only one left behind by a dashboard that is gone gets there.
_ESTOP_LEFTOVER_WAIT_S = 20.0


def _estop_missing(receivers: list[str], robot_hal: str | None) -> list[str]:
    """The nodes that must have received an E-STOP and are not among its ``receivers``.

    Always the safety kernel. A HAL alone does not confirm a stop: it latches on a stop the
    kernel never counted, so the kernel stays unlatched and no later release covers that HAL
    (``openral_core.stop_epoch``). And ``robot_hal``, the named robot's HAL, when the dashboard
    was started for one (``--robot``): robot ids share ROS domains, so a kernel alone may be
    another robot's.
    """
    return [name for name in (KERNEL_NODE, robot_hal) if name and name not in receivers]


def _estop_unconfirmed(
    receivers: list[str], missing: list[str], robot_hal: str | None = None
) -> JSONResponse:
    """503: the stop was published, but ``missing`` is not known to have heard it.

    Nothing missing: the kernel is subscribed, but its status never showed the stop.

    Never "failed": discovery may be slow and the stop may still land. What to do comes first:
    the console cuts an error at 200 characters. The log says in full that a robot under SROS2
    may be out of sight: that text can name keystore paths, and other hosts may press E-STOP.
    """
    domain = os.environ.get("ROS_DOMAIN_ID", "").strip() or "0"
    reason = f"Received by: {', '.join(receivers) or 'none'}."
    hint = ""
    with contextlib.suppress(Exception):  # reason: the answer must go out, e.g. on a full disk
        if missing and not ros_security_enabled(os.environ):
            hint = missing_keys_hint(os.environ, robot_hal=robot_hal).strip()
            try:
                found = bool(running_robot_security(domain, robot_hal=robot_hal))
            except ROSConfigError:
                found = True
            if found:
                reason = "It runs under SROS2: see the dashboard's log."
        _logger.error(
            "dashboard.estop_unconfirmed",
            domain=domain,
            receivers=receivers,
            missing=missing,
            hint=hint,
        )
    return JSONResponse(
        {
            "ok": False,
            "accepted": False,
            "receivers": receivers,
            "missing": missing,
            "acknowledged": False,
            "error": "E-STOP NOT CONFIRMED: assume the robot moves, use its hardware E-stop. "
            + (
                f"Not on ROS_DOMAIN_ID={domain}: {', '.join(missing)}. {reason}"
                if missing
                else f"{KERNEL_NODE} is on ROS_DOMAIN_ID={domain} but did not report the stop."
            ),
        },
        status_code=503,
    )


class _EstopAck:
    """Whether the safety kernel acknowledged one E-STOP, on ``/openral/safety_status``.

    Made before the first copy is published; the rule is ``StopAcknowledgement``.
    """

    def __init__(self, store: TelemetryStore | None) -> None:
        self._store = store if store is not None and store.safety_status_feed else None
        self._ack = None if self._store is None else StopAcknowledgement(self._store.kernel_status)

    @property
    def expected(self) -> bool:
        """False when nothing here listens to the kernel: then being subscribed must do."""
        return self._store is not None

    def received(self) -> bool:
        """True once a status newer than the press shows a stop the kernel counted."""
        if self._store is None or self._ack is None:
            return False
        return self._ack.by(self._store.kernel_status)

    def over(self) -> bool:
        """``received``, or a status shows it counted and released since: a repeat undoes that."""
        if self._store is None or self._ack is None:
            return False
        status = self._store.kernel_status  # once: `by` must see a restart before `by_release`
        if self._ack.by(status):
            return True
        return not status.latched and self._ack.by_release(status.stop_epoch, "estop_reset")


def _estop_confirmed(receivers: list[str], ack: _EstopAck) -> JSONResponse:
    """200: the kernel acknowledged the stop, or received it and nothing here hears its answer."""
    return JSONResponse(
        {
            "ok": True,
            "accepted": True,
            "receivers": receivers,
            "acknowledged": ack.expected,
            "detail": "the safety kernel reports the robot stopped"
            if ack.expected
            else "E-STOP sent and received by the safety kernel; received, not acknowledged: "
            "this dashboard has no safety status feed to show the kernel's answer",
        }
    )


async def _send_estop(  # noqa: PLR0912  # reason: one stop, sent and then waited for
    estop: Any = None, robot_hal: str | None = None, store: TelemetryStore | None = None
) -> JSONResponse:
    """Publish ``/openral/estop`` and answer 200 only when the safety kernel acknowledged it.

    The acknowledgement is the kernel's own status (``_EstopAck``). Without a status feed,
    the kernel being subscribed is all there is to know: 200 with ``acknowledged`` false. With
    ``robot_hal`` the named robot's HAL must be there too (``_estop_missing``). The stop
    goes out either way: it is never withheld from a graph that may be another robot's.

    The publish comes first and is never held back by the check. The topic is VOLATILE and a
    receiver may be discovered late, so the stop is published again until it is confirmed (it
    is a latch: repeats are harmless). Not within ``_ESTOP_CONFIRM_S``:
    ``_estop_unconfirmed``, which names who did receive it; ``_repeat_while_new`` goes on sending.
    A publisher that is missing or raises falls back to the shell-out.
    """
    ack = _EstopAck(store)  # a lock-free read
    sent = False
    failed: str | None = None
    if estop is not None and estop.available:
        try:
            sent = estop.trigger()
        except Exception as exc:  # reason: rclpy raises untyped RCLErrors; a stop has a fallback
            failed = str(exc)
    if not sent:
        try:
            return await _estop_trigger_response(robot_hal, ack)
        finally:  # after the stop, never before
            if failed is not None:
                with contextlib.suppress(Exception):  # a full disk under stdout
                    _logger.error("dashboard.estop_publish_failed", error=failed)
    deadline = time.monotonic() + _ESTOP_CONFIRM_S
    try:
        while True:
            acked = ack.received()
            receivers = estop.stop_receivers()
            if acked:  # it received it, whether or not discovery names it yet
                receivers = sorted({*receivers, KERNEL_NODE})
            missing = _estop_missing(receivers, robot_hal)
            if not missing and acked:
                return _estop_confirmed(receivers, ack)
            estop.trigger()
            if not missing and not ack.expected:
                return _estop_confirmed(receivers, ack)
            if time.monotonic() >= deadline:
                break
            # Repeat at 10 Hz, but look for the acknowledgement more often.
            for _ in range(_ESTOP_ACK_LOOKS):
                await asyncio.sleep(_ESTOP_CONFIRM_POLL_S / _ESTOP_ACK_LOOKS)
                if not acked and ack.received():
                    break
    except Exception as exc:  # reason: as above; the first publish went out
        with contextlib.suppress(Exception):
            _logger.error("dashboard.estop_confirm_failed", error=str(exc))
        return await _estop_trigger_response(robot_hal, ack)
    if not acked and (ack.expected or KERNEL_NODE in missing):
        _in_background(_repeat_while_new(estop, ack))
    return _estop_unconfirmed(receivers, missing, robot_hal)


async def _repeat_while_new(estop: Any, ack: _EstopAck) -> None:
    """Go on sending an unconfirmed E-STOP until the kernel has it or can be known to be absent.

    The operator has their "not confirmed" by now: they never wait for this. Ends with the
    kernel's acknowledgement or its release (without a feed: once it is subscribed), so a reset
    holds.
    """
    try:
        while time.monotonic() < estop.started_at + _ESTOP_NEW_NODE_S and not ack.over():
            subscribed = KERNEL_NODE in estop.stop_receivers()
            estop.trigger()
            if subscribed and not ack.expected:
                return
            await asyncio.sleep(_ESTOP_CONFIRM_POLL_S)
    except Exception as exc:  # reason: rclpy raises untyped RCLErrors; the answer is out
        _logger.error("dashboard.estop_repeat_failed", error=str(exc))


async def _estop_receivers_from_cli(
    ros2: str, listen_s: int, enough: Callable[[], bool]
) -> list[str]:
    """The kernel / HAL nodes ``ros2 topic info --verbose`` lists on ``/openral/estop``.

    One query, of ``listen_s`` and about a second: the caller asks again until the kernel is there.
    Ends early, and empty, when ``enough()``: nothing it could still find would matter.
    """
    proc = await asyncio.create_subprocess_exec(
        ros2,
        "topic",
        "info",
        "--verbose",
        "--no-daemon",
        "--spin-time",
        str(listen_s),
        "/openral/estop",
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.DEVNULL,
        env={**os.environ, **writable_ros_log_dir()},
    )
    answer = asyncio.ensure_future(proc.communicate())
    deadline = time.monotonic() + listen_s + 3.0
    try:
        while not answer.done():
            if enough() or time.monotonic() >= deadline:
                return []
            await asyncio.wait({answer}, timeout=_ESTOP_CONFIRM_POLL_S)
        stdout_b, _ = answer.result()
    finally:
        if proc.returncode is None:
            with contextlib.suppress(ProcessLookupError):
                proc.kill()
        answer.cancel()
    # Publishers are listed first, and the kernel and HAL publish the topic too.
    _, _, subscribers = stdout_b.decode("utf-8", errors="replace").partition("Subscription count:")
    return stop_receivers(re.findall(r"^Node name: (\S+)", subscribers, re.MULTILINE))


def _spawn_estop_pub(ros2: str, output: int) -> subprocess.Popen[bytes]:
    """Start ``ros2 topic pub`` on ``/openral/estop``, 10 Hz, both its phases bounded.

    A stop still on its way is the one shell-out that outlives the dashboard: the operator
    pressed it, and a stop that arrives late is safe while one that is lost is not. So it gets
    its own session (Ctrl+C in the dashboard's terminal does not reach it) and writes to
    ``output`` (``_estop_pub_log``): a pipe breaks with the dashboard, and ros2cli prints before
    each publish, so it would end with the stop unsent. Nor is it an asyncio child, which the event
    loop kills as it goes. It ends by itself: ``_ESTOP_LEFTOVER_WAIT_S`` for a first
    subscriber, then 200 copies in 20 s. A robot started later is not stopped by an old press.
    """
    return subprocess.Popen(
        [
            ros2,
            "topic",
            "pub",
            # CRITICAL: a fresh publisher must WAIT for a subscriber to be discovered before
            # publishing, or the e-stop message is silently lost to the discovery race and the
            # robot never stops (observed live). Any subscriber satisfies -w 1, so the first
            # copy leaves as early as it can reach anything; the repeats are for later ones.
            "-w",
            "1",
            "--max-wait-time-secs",
            str(_ESTOP_LEFTOVER_WAIT_S),
            "--times",
            "200",
            "--rate",
            "10",
            "/openral/estop",
            "std_msgs/msg/Empty",
            "{}",
        ],
        stdin=subprocess.DEVNULL,
        stdout=output,
        stderr=subprocess.STDOUT,
        start_new_session=True,
        # Its "publishing #1" is read live; and rcl refuses to start without a log folder.
        env={**os.environ, **writable_ros_log_dir(), "PYTHONUNBUFFERED": "1"},
    )


#: More than the publisher ever prints (``--times 200``).
_ESTOP_PUB_LOG_BYTES = 65536


def _estop_pub_log() -> int:
    """Where an E-STOP publisher writes: memory, else nowhere, never a disk.

    ros2cli prints before each publish, so one line a full disk refuses is a stop not sent.
    The space is taken here for the same reason. Written nowhere, its publishing is not proven
    (``_estop_pub_started``).
    """
    log = -1
    try:
        if hasattr(os, "memfd_create"):  # not in every build of Python on Linux
            log = os.memfd_create("openral-estop-pub")
        else:
            with tempfile.TemporaryFile(dir="/dev/shm") as file:  # reason: memory
                log = os.dup(file.fileno())
        if os.pwrite(log, bytes(_ESTOP_PUB_LOG_BYTES), 0) == _ESTOP_PUB_LOG_BYTES:
            return log
    except OSError:
        pass  # no memory for it either
    if log >= 0:
        os.close(log)
    return os.open(os.devnull, os.O_RDWR)


def _estop_pub_output(output: int) -> str:
    # Not read(): the publisher shares the file's offset.
    try:
        written = os.pread(output, _ESTOP_PUB_LOG_BYTES, 0).strip(b"\0")
        return written.decode("utf-8", errors="replace")
    except OSError:
        return ""


async def _estop_pub_started(pub: subprocess.Popen[bytes], output: int, timeout_s: float) -> bool:
    """Wait until ``pub`` published its first copy (or ended); ``False`` when it has not."""
    deadline = time.monotonic() + timeout_s
    while "publishing #" not in _estop_pub_output(output) and pub.poll() is None:
        if time.monotonic() >= deadline:
            return False
        await asyncio.sleep(0.02)
    return True


async def _estop_trigger_response(  # noqa: PLR0912  # reason: one branch per outcome
    robot_hal: str | None = None, ack: _EstopAck | None = None
) -> JSONResponse:
    """Trigger a graph-wide safety e-stop by publishing to ``/openral/estop``.

    The C++ safety kernel AND every HAL subscribe to this ``std_msgs/Empty``
    topic and latch immediately, dropping every in-flight and future chunk
    until ``/openral/estop_reset``. No rclpy node here, so it shells out to
    ``ros2 topic pub``, which goes on publishing (a latch: repeats are harmless) until
    ``ros2 topic info`` lists the safety kernel (and ``robot_hal``) among the subscribers and
    for ``_ESTOP_SHELL_REPEAT_S`` after that; with a status feed (``ack``), until the kernel
    acknowledged the stop. Only then the answer is 200; otherwise, after
    ``_ESTOP_SHELL_CONFIRM_S``, it is ``_estop_unconfirmed``.
    """
    ack = ack or _EstopAck(None)
    ros2 = shutil.which("ros2")
    if ros2 is None:
        return _error(
            503,
            "E-STOP NOT SENT: `ros2` not on PATH; source the workspace install first. "
            "Use the robot's hardware E-stop.",
        )
    deadline = time.monotonic() + _ESTOP_SHELL_CONFIRM_S
    output = -1
    try:
        output = _estop_pub_log()
        pub = _spawn_estop_pub(ros2, output)
    except OSError as exc:  # no process or file handle left on this computer
        if output >= 0:
            os.close(output)
        return _error(503, f"E-STOP NOT SENT: use the robot's hardware E-stop. {exc}")
    receivers: list[str] = []
    looks = iter(_ESTOP_LOOKS_S)
    starting_s = 0.0  # what `ros2` itself takes for a look
    going_away = False

    def settled() -> bool:  # stopped, failed or out of time: say so now, not after the look
        if pub.poll() or time.monotonic() >= deadline:
            return True
        return ack.received() and not _estop_missing([KERNEL_NODE, *receivers], robot_hal)

    try:
        while True:
            # One short look can miss a node an earlier one found: all of this press count.
            listen_s = next(looks, _ESTOP_LOOKS_S[-1])
            # A long look that ends after the deadline finds nothing: a slow computer looks shorter.
            listen_s = max(2, min(listen_s, int(deadline - time.monotonic() - starting_s)))
            looked = time.monotonic()
            receivers = sorted(
                {*receivers, *await _estop_receivers_from_cli(ros2, listen_s, settled)}
            )
            starting_s = max(0.0, time.monotonic() - looked - listen_s)
            acked = ack.received()
            if acked:
                receivers = sorted({*receivers, KERNEL_NODE})
            missing = _estop_missing(receivers, robot_hal)
            if acked and not missing:
                return _estop_confirmed(receivers, ack)
            if pub.poll() == 0:  # published them all: go on until the kernel is known
                pub = _spawn_estop_pub(ros2, output)
            started = not missing and await _estop_pub_started(
                pub, output, max(1.0, deadline - time.monotonic())
            )
            if started and not ack.expected:
                await asyncio.sleep(0 if pub.poll() == 0 else _ESTOP_SHELL_REPEAT_S)
                if not pub.poll():
                    return _estop_confirmed(receivers, ack)
            if pub.poll():
                return JSONResponse(
                    {
                        "ok": False,
                        "error": "E-STOP NOT CONFIRMED: ros2 topic pub /openral/estop failed. "
                        "Use the robot's hardware E-stop.",
                        "returncode": pub.returncode,
                        "stderr": _estop_pub_output(output).strip(),
                    },
                    status_code=502,
                )
            if time.monotonic() >= deadline:
                # Listed, yet our publisher matched nothing: the kernel did not hear it.
                if not missing and not started:
                    missing = [KERNEL_NODE]
                return _estop_unconfirmed(receivers, missing, robot_hal)
            await asyncio.sleep(0.2)
    except asyncio.CancelledError:  # the dashboard is shutting down: the stop goes on without it
        going_away = True
        raise
    finally:
        if pub.poll() is None and not going_away:
            pub.terminate()
            await asyncio.to_thread(pub.wait)
        os.close(output)


#: How long a reset, prompt, jog or skill waits for the named robot's HAL to be discovered.
_ROBOT_SEEN_WAIT_S = 1.0


async def _hal_nodes_from_cli() -> list[str]:
    """The robot HALs ``ros2 node list`` finds; empty without ``ros2`` or an answer in 5 s."""
    ros2 = shutil.which("ros2")
    if ros2 is None:
        return []
    proc = await asyncio.create_subprocess_exec(
        ros2,
        "node",
        "list",
        *_NO_DAEMON,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.DEVNULL,
    )
    try:
        stdout_b, _ = await asyncio.wait_for(proc.communicate(), timeout=5.0)
    except TimeoutError:
        proc.kill()
        await proc.wait()
        return []
    names = stdout_b.decode("utf-8", errors="replace").split()
    return hal_nodes(name.rpartition("/")[2] for name in names)


async def _robot_absent(estop: Any, robot_hal: str | None) -> JSONResponse | None:
    """503 while the named robot's HAL is not on this graph, else ``None``.

    ``openral dashboard --robot ID`` derives a ROS domain from the id, and ids share domains
    (``openarm`` and ``makermods_metal`` both give 43), so the graph may be another robot's.
    Asked at every action, not at start: the dashboard often starts before the robot, and
    another deploy may take the domain later. ``robot_hal`` ``None`` (no ``--robot``): the
    operator chose the graph, nothing is checked.
    """
    if robot_hal is None:
        return None
    deadline = time.monotonic() + _ROBOT_SEEN_WAIT_S
    while True:
        if estop is not None and estop.available:
            seen = estop.hal_nodes()
        else:
            seen = await _hal_nodes_from_cli()
        if robot_hal in seen:
            return None
        if time.monotonic() >= deadline:
            break
        await asyncio.sleep(0.1)
    domain = os.environ.get("ROS_DOMAIN_ID", "").strip() or "0"
    _logger.warning("dashboard.robot_not_on_graph", robot_hal=robot_hal, domain=domain, seen=seen)
    return _error(
        503,
        f"Nothing sent: {robot_hal} is not on ROS_DOMAIN_ID={domain}. "
        f"HAL there: {', '.join(seen) or 'none'}. Start that robot's deploy, or fix --robot.",
    )


async def _skill_execute_response(
    skill_id: str, goal_params_json: str, actor: str, store: TelemetryStore | None = None
) -> JSONResponse:
    """Dispatch an ExecuteRskill action goal (guarded write-control; safety kernel disposes).

    Async accept-then-track: the endpoint returns as soon as the action server
    **accepts** the goal (HTTP 202) rather than blocking on full completion.

    - Returns **HTTP 202** with ``{"status":"accepted","goal_id":"<id>",...}``
      the moment ``Goal accepted with ID: <id>`` appears on stdout.
    - Returns **HTTP 409** if ``Goal was rejected`` appears before acceptance.
    - Returns **HTTP 504** if the action server does not accept within
      ``OPENRAL_DASHBOARD_SKILL_ACCEPT_TIMEOUT_S`` seconds (default 12).
    - Returns **HTTP 502** if the subprocess exits before printing any
      acceptance line.
    - Returns **HTTP 503** if ``ros2`` is not on PATH.

    On 202 a background ``asyncio.Task`` drains the remaining stdout, awaits
    process exit, and audit-logs the eventual outcome.

    Every call is audit-logged at WARNING level before the subprocess is
    spawned; ``actor`` is the token ``sub`` or the client IP. ``goal_params_json``
    is never logged.
    """
    ros2 = shutil.which("ros2")
    if ros2 is None:
        return _error(503, "`ros2` not on PATH; source the workspace install first")

    accept_timeout = float(
        os.environ.get(
            "OPENRAL_DASHBOARD_SKILL_ACCEPT_TIMEOUT_S", str(_DEFAULT_SKILL_ACCEPT_TIMEOUT_S)
        )
    )

    goal = json.dumps(
        {
            "rskill_id": skill_id,
            "revision": "",
            "prompt": "",
            "prompt_metadata_json": "",
            "goal_params_json": goal_params_json,
            "deadline_s": 0.0,
        }
    )
    _logger.warning(
        "dashboard_write_attempt",
        operation="skill_execute",
        outcome="sent",
        skill_id=skill_id,
        actor=actor,
    )

    proc = await _spawn_tied(
        ros2,
        "action",
        "send_goal",
        "/openral/execute_rskill",
        "openral_msgs/action/ExecuteRskill",
        goal,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.STDOUT,
    )
    # Capture stdout narrowed to StreamReader — PIPE was requested so it is always set.
    if proc.stdout is None:  # pragma: no branch
        raise RuntimeError("stdout is None despite asyncio.subprocess.PIPE request")
    stdout = proc.stdout

    # ── Phase 1: read lines until accepted / rejected / timeout / EOF ─────────
    try:
        goal_id, rejected, captured_lines = await asyncio.wait_for(
            _read_goal_decision(stdout), timeout=accept_timeout
        )
    except TimeoutError:
        proc.kill()
        await proc.wait()
        return _error(
            504,
            f"action server did not accept the goal within {accept_timeout:.0f} s "
            "(OPENRAL_DASHBOARD_SKILL_ACCEPT_TIMEOUT_S)",
        )

    # ── Phase 2a: goal rejected ───────────────────────────────────────────────
    if rejected:
        await proc.wait()
        _logger.warning(
            "dashboard_write_attempt",
            operation="skill_execute",
            outcome="rejected",
            skill_id=skill_id,
            actor=actor,
        )
        return _error(409, "action server rejected the goal")

    # ── Phase 2b: proc exited before any accepted/rejected line ──────────────
    if goal_id is None:
        # EOF without matching either marker — subprocess crashed or exited early.
        await proc.wait()
        out = "\n".join(captured_lines)
        return JSONResponse(
            {
                "ok": False,
                "error": "ros2 action send_goal exited before goal was accepted",
                "output": out,
            },
            status_code=502,
        )

    # ── Phase 3: goal accepted — log it, schedule background drain ───────────
    # Rebind to str so mypy knows it's not None inside the inner closure below.
    accepted_goal_id: str = goal_id
    _logger.warning(
        "dashboard_write_attempt",
        operation="skill_execute",
        outcome="accepted",
        skill_id=skill_id,
        goal_id=accepted_goal_id,
        actor=actor,
    )

    if store is not None:
        store.set_skill_result(_skill_result(accepted_goal_id, skill_id, "running"))
    _in_background(
        _drain_skill_goal_stdout(
            stdout, proc, captured_lines, accepted_goal_id, skill_id, store=store
        )
    )

    return JSONResponse(
        {
            "ok": True,
            "goal_id": accepted_goal_id,
            "detail": "skill dispatched; track progress via dashboard telemetry",
        },
        status_code=202,
    )


async def _read_body(request: Request, limit: int | None = None) -> bytes:
    """Read the request body, decompressing gzip if the encoding header says so.

    The OTel HTTP exporter compresses by default when ``--insecure`` is
    set; we honour both gzip and identity. Anything else is read as-is.
    Both the raw and the decoded size are capped at ``limit`` (default
    ``_MAX_BODY_BYTES``) while reading, so neither a huge upload nor a gzip bomb is
    buffered whole; a ``Content-Length`` over it is refused before reading at all.

    Raises:
        HTTPException: 413 when the raw or decoded body exceeds the budget,
            400 when the gzip stream is corrupt.
    """
    limit = _MAX_BODY_BYTES if limit is None else limit
    too_large = HTTPException(status_code=413, detail=f"request body exceeds {limit} bytes")
    declared = request.headers.get("content-length", "")
    if declared.isdecimal() and int(declared) > limit:
        raise too_large
    body = bytearray()
    async for chunk in request.stream():
        body += chunk
        if len(body) > limit:
            raise too_large
    if request.headers.get("content-encoding", "").lower() != "gzip":
        return bytes(body)
    out = bytearray()
    data = bytes(body)
    try:
        while data:  # gzip allows concatenated members
            d = zlib.decompressobj(wbits=31)
            out += d.decompress(data, limit + 1 - len(out))
            if len(out) > limit or d.unconsumed_tail:
                raise too_large
            if not d.eof:
                raise HTTPException(status_code=400, detail="truncated gzip body")
            data = d.unused_data
    except zlib.error as exc:
        raise HTTPException(status_code=400, detail=f"gzip decode failed: {exc}") from exc
    return bytes(out)


def _protobuf_response(message: Any) -> Response:
    return Response(
        content=message.SerializeToString(),
        media_type="application/x-protobuf",
        status_code=200,
    )


def _bad_request(detail: str) -> Response:
    return _error(400, detail)


def _camera_thumb(store: TelemetryStore, source: str) -> str | None:
    """Return the latest base64 JPEG thumbnail for ``source``, or ``None``."""
    cameras = store.snapshot().get("topics", {}).get("perception", {}).get("cameras", {})
    entry = cameras.get(source)
    if not isinstance(entry, dict):
        return None
    thumb = entry.get("thumbnail_jpeg_b64")
    return thumb if isinstance(thumb, str) and thumb else None


async def _announce_operator_action(
    action: str, principal: Principal, client_ip: str, detail: str = "", estop: Any = None
) -> None:
    """Announce a dashboard action on ``/openral/operator_action`` (issue #468), best effort.

    The compliance recorder records the effect either way (a reset is the latch
    clearing); this says it came through the dashboard and from whom. The identity is
    the openral.com user (the token's ``sub``, its ``jti`` in ``detail``) on the remote
    listener, else the client IP; either way only its HMAC under ``$OPENRAL_ACTOR_KEY``
    is sent, never the identity in clear. The channel is ``remote`` for the tunnel. With
    ``estop`` (the dashboard's persistent node, ``EstopPublisher``) it is published at once;
    otherwise by a ``ros2 topic pub`` shell-out that waits up to 3 s for a recorder.
    """
    key = os.environ.get(ACTOR_KEY_ENV, "")
    identity = principal.sub or client_ip
    actor_id = pseudonymous_actor_id(identity, key) if key and identity else ""
    if principal.jti:
        detail = f"{detail} jti={principal.jti}".strip()
    channel = "remote" if principal.mode == "remote" else "dashboard"
    if estop is not None and estop.operator_action(action, channel, actor_id, detail):
        return
    ros2 = shutil.which("ros2")
    if ros2 is None:
        return
    payload = json.dumps(
        {"action": action, "channel_label": channel, "actor_id": actor_id, "detail": detail}
    )
    proc = await _spawn_tied(
        ros2,
        "topic",
        "pub",
        "--once",
        "--wait-matching-subscriptions",
        "1",
        "/openral/operator_action",
        "openral_msgs/msg/OperatorAction",
        payload,
        stdout=asyncio.subprocess.DEVNULL,
        stderr=asyncio.subprocess.DEVNULL,
    )
    try:
        await asyncio.wait_for(proc.wait(), timeout=3.0)
    except TimeoutError:  # no recorder up: the action still happens, unattributed
        proc.kill()
        await proc.wait()


def _error(status: int, message: str, headers: dict[str, str] | None = None) -> JSONResponse:
    return JSONResponse({"ok": False, "error": message}, status_code=status, headers=headers)


def _served_manifest(
    manifest: RobotManifest, principal: Principal, *, ros_off: bool = False
) -> dict[str, Any]:
    """The manifest as this dashboard enforces it right now.

    The emitter read the write-controls / remote-control flags from its own env; this
    dashboard's flags are the ones that decide, so skills drop out with write controls
    off, ``remote`` follows the remote-control flag, and a LAN client sees only E-STOP. So
    does everyone on a dashboard without ROS (``ros_off``), whose E-STOP says that it is off.
    """
    remote_control = _remote_control_enabled()
    actions = [
        a.model_copy(update={"remote": a.kind == "estop" or remote_control})
        for a in manifest.actions
        if (a.kind != "skill" or _write_controls_enabled())
        and ((principal.mode != "lan" and not ros_off) or a.kind == "estop")
    ]
    served = manifest.model_copy(update={"actions": actions})
    return served.model_dump(mode="json", by_alias=True)


_CONSOLE_TIMEOUT_S = 10.0


def _robot_link() -> tuple[RobotEnrolment, str, str] | None:
    """The enrolment, openral.com's origin and this robot's credential; ``None`` unlinked.

    Read as ``openral_cli.robot.apply_account_settings`` reads them: the enrolment's
    ``iss`` origin, and ``openral_core.robot_secret_path()`` (``openral robot link``).
    """
    try:
        enrolment = load_enrolment(enrolment_path())
        secret = robot_secret_path().read_text(encoding="utf-8").strip()
    except (OSError, ValueError):
        return None
    if enrolment is None or not secret:
        return None
    return enrolment, "{0.scheme}://{0.netloc}".format(urlsplit(enrolment.iss)), secret


def _robot_settings_refusal(method: str, principal: Principal) -> str | None:
    """Why ``principal`` may not relay ``method`` to openral.com's robot settings, or ``None``.

    The LAN's writes are refused by ``_gate`` already (read-only but E-STOP). Over the
    tunnel only a read, with remote control on: a write there would change the robot's
    settings with the robot's credential, past openral.com's own check of the person
    (the person changes them on openral.com itself).
    """
    if principal.mode != "remote":
        return None
    if not _remote_control_enabled():
        return _REMOTE_CONTROL_OFF
    if method != "GET":
        return "change this robot's settings on openral.com"
    return None


def _console_client(app: FastAPI) -> httpx.AsyncClient:
    """One client per app, so the relay reuses its connection to openral.com.

    Never a redirect (httpx's default, stated): it would carry the credential to another
    host. ponytail: lives as long as the process (no shutdown hook closes it).
    """
    client: httpx.AsyncClient | None = getattr(app.state, "console_client", None)
    if client is None:
        client = httpx.AsyncClient(timeout=_CONSOLE_TIMEOUT_S, follow_redirects=False)
        app.state.console_client = client
    return client


async def _relay_robot_settings(request: Request, principal: Principal, body: bytes) -> Response:
    """``body`` to ``<site>/api/robot/console``; openral.com's answer as it is.

    Except: openral.com refusing the robot's credential (401) is 409, never a 401 the
    console would take for its own expired token; and ``canWrite`` is false for anyone
    who may not write here.
    """
    method = request.method
    link = await asyncio.to_thread(_robot_link)
    if link is None:
        return JSONResponse({"error": "this robot isn't linked to openral.com"}, status_code=409)
    enrolment, site, secret = link
    verifier: TokenVerifier | None = request.app.state.verifier
    admitted = verifier.enrolment if verifier is not None else None
    if admitted is not None and (admitted.robot, admitted.iss) != (enrolment.robot, enrolment.iss):
        # Linked again since this dashboard started: its gate still admits callers for the
        # old link, so the new link's credential must not answer them.
        return JSONResponse(
            {"error": "this robot was linked again: restart its dashboard"}, status_code=409
        )
    headers = {
        "Authorization": f"Bearer {secret}",
        # Cloudflare refuses a client's default User-Agent (error 1010).
        "User-Agent": "openral-robot",
    }
    if body:
        headers["Content-Type"] = "application/json"
    try:
        answer = await _console_client(request.app).request(
            method, f"{site}/api/robot/console", content=body, headers=headers
        )
    except httpx.HTTPError as exc:
        _logger.warning("dashboard.robot_settings_unreachable", site=site, error=str(exc))
        return JSONResponse({"error": f"{site} can't be reached"}, status_code=502)
    if method != "GET":
        # Audited without the value.
        name = json.loads(body).get("name") if body.startswith(b"{") else None
        _logger.info(
            "dashboard.robot_settings_relayed",
            method=method,
            name=name if isinstance(name, str) else None,
            status=answer.status_code,
            mode=principal.mode,
            role=principal.role,
        )
    return _console_answer(site, answer, principal)


def _console_answer(site: str, answer: httpx.Response, principal: Principal) -> Response:
    """openral.com's ``answer`` for the console, as it is but for the exceptions above."""
    if answer.is_redirect:
        return JSONResponse({"error": f"{site} answered with a redirect"}, status_code=502)
    if answer.status_code == http.HTTPStatus.UNAUTHORIZED:
        return JSONResponse(
            {"error": f"{site} refused this robot's credential; link it again"}, status_code=409
        )
    if not answer.content:
        return Response(status_code=answer.status_code)
    try:
        payload = answer.json()
    except ValueError:
        return JSONResponse(
            {"error": f"{site} answered {answer.status_code} without JSON"}, status_code=502
        )
    if isinstance(payload, dict) and "canWrite" in payload:
        operator = principal.mode == "local" and ROLE_RANK[principal.role] >= ROLE_RANK["operator"]
        payload["canWrite"] = bool(payload["canWrite"]) and operator
    return JSONResponse(payload, status_code=answer.status_code)


def _action_refusal(action: ManifestAction, principal: Principal) -> str | None:
    """Why ``principal`` may not run ``action`` (ADR-0129 §6), or ``None``."""
    if action.kind == "estop":
        return None  # every role, every listener: a stop is never refused
    if principal.mode == "lan":
        return "a LAN client may only press E-STOP"
    # The manifest may raise an action's role, never lower it under operator: only a stop
    # is a viewer's (a manifest is runtime data, and a viewer must not drive the robot).
    needed = max(action.min_role, "operator", key=ROLE_RANK.__getitem__)
    if ROLE_RANK[principal.role] < ROLE_RANK[needed]:
        return f"role {principal.role!r} may not run {action.id!r} (needs {needed})"
    if principal.mode == "remote" and not _remote_control_enabled():
        return _REMOTE_CONTROL_OFF
    if action.kind == "skill" and not _write_controls_enabled():
        return _WRITE_CONTROLS_OFF
    return None


async def _run_jog_start(app_state: Any, principal: Principal, client_ip: str) -> JSONResponse:
    """Open a jog session (#847); the kernel releases the HAL and runner, or stop again."""
    # Opening a session clears the latch: the recorder files it as a reset by this actor.
    generation = app_state.store.estop_generation
    await _announce_operator_action(
        "estop_reset", principal, client_ip, "jog_start", getattr(app_state, "estop", None)
    )
    resp, session_id = await _jog_service_response(
        "/openral/jog_start", app_state.estop, app_state.store, generation
    )
    if resp.status_code != http.HTTPStatus.OK:
        return resp
    # The kernel released the HAL and runner itself (ADR-0140). A stop recorded while the
    # start was awaited stops it again (which ends its session), as a reset does.
    if not _released_since(app_state.store, generation):
        note = await _relatch(app_state.estop, app_state.store)
        stdout = str(json.loads(bytes(resp.body)).get("stdout", ""))
        return _stale_release_response(stdout, note)
    app_state.jog_session = (session_id, _jog_owner(principal, client_ip))
    app_state.store.clear_estopped_if(generation)
    return resp


async def _run_jog_action(
    app_state: Any, kind: str, args: dict[str, Any], principal: Principal, client_ip: str
) -> JSONResponse:
    """Open, step or end an operator jog session (#847); only its opener steps or ends it."""
    if kind == "jog_start":
        return await _run_jog_start(app_state, principal, client_ip)
    held: tuple[str, str] | None = getattr(app_state, "jog_session", None)
    if held is None or held[1] != _jog_owner(principal, client_ip):
        return _error(
            409,
            "the jog session is not yours: only the operator who started it steps it or "
            "presses Done (an E-STOP ends it, whoever holds it)",
        )
    if kind == "jog_stop":
        await _announce_operator_action(
            "jog", principal, client_ip, "stop", getattr(app_state, "estop", None)
        )
        resp, _ = await _jog_service_response(
            "/openral/jog_stop", getattr(app_state, "estop", None), session_id=held[0]
        )
        # Only the session this Done ended: a late answer never clears a newer one's holder.
        if resp.status_code == http.HTTPStatus.OK and app_state.jog_session == held:
            app_state.jog_session = None
        return resp
    joint, raw = args.get("joint"), args.get("delta")
    # Checked here too: a manifest action may carry no ``args_schema``.
    delta = math.nan
    if isinstance(raw, int | float) and not isinstance(raw, bool):
        with contextlib.suppress(OverflowError):  # a huge int has no float
            delta = float(raw)
    if not isinstance(joint, str) or not joint or not math.isfinite(delta):
        return _error(400, "invalid args: 'joint' must be a name and 'delta' a finite number")
    estop = getattr(app_state, "estop", None)
    await _announce_operator_action("jog", principal, client_ip, f"{joint} {delta}", estop)
    return await _jog_step_response(held[0], joint, delta, estop, getattr(app_state, "store", None))


async def _run_action(  # noqa: PLR0911, PLR0912  # reason: one branch per action kind / failure
    request: Request, action: ManifestAction
) -> JSONResponse:
    """Dispatch an authorised action; E-STOP first, before anything that could fail."""
    app_state = request.app.state
    principal: Principal = request.state.principal
    client_ip = request.client.host if request.client else ""
    if app_state.ros_off is not None:  # not a stop, so never counted or shown as one
        what = (
            "E-STOP NOT AVAILABLE on this dashboard, nothing sent: use the robot's hardware E-stop."
            if action.kind == "estop"
            else "Nothing sent: this dashboard shows telemetry only."
        )
        return _error(503, f"{what} {app_state.ros_off}")
    if action.kind == "estop":
        # Counted before it is sent: a release awaited across this press is refused.
        app_state.store.note_stop()
        resp = await _send_estop(app_state.estop, app_state.robot_hal, app_state.store)
        if resp.status_code == http.HTTPStatus.OK:
            # The kernel latched (or at least received it, without a status feed); it stops
            # emitting the safety.check spans that would otherwise flip the flag. A stop
            # the kernel is not known to have heard is never shown as one.
            app_state.store.set_estopped(True)
        # Announced after the stop, never before: attribution must not delay it.
        _in_background(_announce_operator_action("estop", principal, client_ip))
        return resp
    try:
        body = await request.json()
    except json.JSONDecodeError as exc:
        return _error(400, f"invalid json: {exc}")
    args = body.get("args", {}) if isinstance(body, dict) else None
    if not isinstance(args, dict):
        return _error(400, 'body must be {"args": {...}}')
    if action.args_schema is not None:
        try:
            jsonschema.validate(args, action.args_schema)
        except jsonschema.ValidationError as exc:
            return _error(400, f"invalid args: {exc.message}")
    absent = await _robot_absent(app_state.estop, app_state.robot_hal)
    if absent is not None:
        return absent
    if action.kind == "estop_reset":
        generation = app_state.store.estop_generation
        stopped_by = _stopped_by(app_state.store)  # before the reset clears it
        await _announce_operator_action("estop_reset", principal, client_ip)
        resp = await _estop_reset_response(app_state.estop, app_state.store, generation, stopped_by)
        # Clear the latch flag only when the kernel accepted the reset (a cooldown
        # rejection, 409, leaves the robot latched) and no E-STOP came in meanwhile.
        if resp.status_code == http.HTTPStatus.OK:
            app_state.store.clear_estopped_if(generation)
        return resp
    if action.kind in ("jog_start", "jog_stop", "jog"):
        return await _run_jog_action(app_state, action.kind, args, principal, client_ip)
    if action.kind == "prompt":
        text = args.get("text")
        if not isinstance(text, str) or not text.strip():
            return _error(400, "invalid args: 'text' must be a non-empty string")
        await _announce_operator_action("prompt", principal, client_ip)
        correlation_id = args.get("correlation_id")
        # Checked here too: a manifest action may carry no ``args_schema``.
        if correlation_id is not None and not (
            isinstance(correlation_id, str) and re.fullmatch(CORRELATION_ID_PATTERN, correlation_id)
        ):
            return _error(400, "invalid args: 'correlation_id' is not a well-formed id")
        return await _prompt_response(
            text, correlation_id, new_goal=args.get("new_goal") is True, publisher=app_state.estop
        )
    rskill_id = action.id.removeprefix("skill:")
    await _announce_operator_action("skill_execute", principal, client_ip, rskill_id)
    actor = principal.sub or client_ip
    return await _skill_execute_response(
        rskill_id, json.dumps(args) if args else "", actor, app_state.store
    )


def mission_view(snapshot: dict[str, Any]) -> dict[str, Any]:
    """What a program following this robot needs from ``snapshot``, in a few hundred bytes.

    ``GET /api/mission`` and ``/api/mission/stream`` (#659): the mission (its goal, the
    correlation id of the prompt that started it, each task's status), the reasoner's last
    tick, whether it waits on its operator, whether the robot is stopped and by what stop
    (``latch_detail``), and, for a robot of a scene with several robots, where its map sits
    in the scene's ``world`` (``world_pose``). ``/api/state``
    carries the same facts among camera thumbnails, events and metrics.

    Example:
        >>> v = mission_view({"topics": {"safety_status": {"latched": True}}})
        >>> v["mission"], v["stopped"], v["latched"], v["estopped"], v["latch_detail"]
        (None, True, True, False, None)
        >>> "world_pose" in v
        False
    """
    topics = snapshot.get("topics") or {}
    reasoner = topics.get("reasoner") or {}
    raw = reasoner.get("mission")
    mission: dict[str, Any] | None = None
    if isinstance(raw, dict):
        tasks = [
            {k: t.get(k) for k in ("id", "text", "status", "attempts", "failures", "verdict")}
            for t in raw.get("tasks") or []
            if isinstance(t, dict)
        ]
        mission = {
            "goal": raw.get("goal"),
            "correlation_id": raw.get("correlation_id"),
            "tasks": tasks,
            # Every task done or abandoned (``MissionState.is_complete``).
            "finished": bool(tasks) and all(t["status"] in ("done", "abandoned") for t in tasks),
        }
    status = topics.get("safety_status") or {}
    estopped = bool((topics.get("safety") or {}).get("estopped")) or any(
        isinstance(v, dict) and v.get("estopped") for v in (topics.get("hal_estop") or {}).values()
    )
    latched = status.get("latched") is True
    view: dict[str, Any] = {
        "mission": mission,
        "reasoner": {
            k: reasoner.get(k)
            for k in ("ts_unix", "tick_idx", "tool", "rskill_id", "error_kind", "message")
        },
        # The robot said something to its operator and waits for a reply (#660). ``None``:
        # its openral predates the flag, or no tick yet. ``question``: what it said, when
        # free text may leave the host.
        # The last skill run from the dashboard, by its ``goal_id`` (#662).
        "skill_result": topics.get("skill_result"),
        "awaiting_operator": reasoner.get("awaiting_operator"),
        "question": reasoner.get("operator_question"),
        "stopped": estopped or latched,  # nothing moves until a person resets it
        "estopped": estopped,
        "latched": latched,
        "latch_reason": status.get("drop_reason_label") if latched else None,
        # What the latching stop hit (``store._stop_detail``): ``{kind, collision_kind,
        # link, other, depth_m}``, so a person can judge a reset. ``None`` while not latched,
        # or when no kernel stop came with the latch (an operator E-STOP).
        "latch_detail": status.get("latch_detail") if latched else None,
    }
    # A robot of a scene with several robots (openral-pro#99): where its map sits in the
    # scene's shared ``world``, ``{x, y, yaw, frame: "world"}``. Absent for one robot.
    world_pose = topics.get("world_pose")
    if world_pose:
        view["world_pose"] = world_pose
    return view


def _without_images(snapshot: dict[str, Any]) -> dict[str, Any]:
    """``snapshot`` minus the camera thumbnails (``?images=0``; cameras are polled as JPEGs).

    Copies the touched levels: the same snapshot object goes to every subscriber.
    """
    topics = snapshot.get("topics", {})
    cameras = topics.get("perception", {}).get("cameras")
    if not cameras:
        return snapshot
    stripped = {
        n: {k: v for k, v in c.items() if k != "thumbnail_jpeg_b64"} for n, c in cameras.items()
    }
    perception = {**topics["perception"], "cameras": stripped}
    return {**snapshot, "topics": {**topics, "perception": perception}}


# The robot UI and the fallback page: their own scripts only, styles may be inline (React
# sets element styles), images from blob: snapshots, the API and the /ws bridge on this
# origin only ('self' covers ws:/wss: to the same host, CSP Level 3); the page draws the
# 3D scene itself from /ws; /viz/ is Lichtblick, opened in its own tab; framed only here
# and by openral.com.
_UI_CSP = (
    "default-src 'self'; script-src 'self'{inline}; style-src 'self' 'unsafe-inline'; "
    "img-src 'self' data: blob:; connect-src 'self'; frame-src 'self'; "
    "font-src 'self'; object-src 'none'; base-uri 'self'; "
    "frame-ancestors 'self' https://www.openral.com https://dev.openral.com"
)
# Lichtblick: WebAssembly ('wasm-unsafe-eval'), eval ('unsafe-eval': v1.30 refuses to start
# without `new Function` — canRenderApp.ts — and protobufjs decodes by generated code), blob:
# workers, and the one inline script of its index.html, allowed by hash; framed by the UI.
# connect-src is this origin only: a crafted ``?ds.url=wss://elsewhere`` link cannot point
# the viewer at a foreign bridge (or fetch a foreign file), only at this robot's /ws.
_VIZ_CSP = (
    "default-src 'self'; script-src 'self' 'wasm-unsafe-eval' 'unsafe-eval'{inline}; "
    "worker-src 'self' blob:; style-src 'self' 'unsafe-inline'; font-src 'self' data:; "
    "img-src 'self' data: blob:; connect-src 'self'; object-src 'none'; "
    "base-uri 'self'; form-action 'none'; frame-ancestors 'self'"
)
_INLINE_SCRIPT = re.compile(r"<script(?![^>]*\bsrc=)[^>]*>([\s\S]*?)</script>")


# Lichtblick's index.html default-layout slot (its Docker entrypoint fills the same one).
_LAYOUT_PLACEHOLDER = "/*LICHTBLICK_SUITE_DEFAULT_LAYOUT_PLACEHOLDER*/"


def _csp(policy: str, html: str = "") -> str:
    """``policy`` with ``html``'s inline scripts allowed by sha256."""
    inline = "".join(
        f" 'sha256-{base64.b64encode(hashlib.sha256(m.encode()).digest()).decode()}'"
        for m in _INLINE_SCRIPT.findall(html)
    )
    return policy.format(inline=inline)


def _with_csp(target: Path, policy: str) -> FileResponse:
    """Serve ``target`` under ``policy``, allowing an HTML file's own inline scripts by hash.

    HTML is ``no-cache`` (revalidated by ETag on every load): it names the hashed asset
    bundles, so a cached copy kept serving the previous UI after an update.
    """
    is_html = target.suffix == ".html"
    html = target.read_text(encoding="utf-8") if is_html else ""
    headers = {"Content-Security-Policy": _csp(policy, html)}
    if is_html:
        headers["Cache-Control"] = "no-cache"
    return FileResponse(target, headers=headers)


def _robot_layout(manifest: RobotManifest | None) -> dict[str, Any] | None:
    """This robot's Lichtblick layout (its cameras, its base frame), or ``None`` without one.

    Built by the generator the deploy launch uses for Foxglove Studio, a colcon package
    importable once the workspace overlay is sourced.
    """
    if manifest is None:
        return None
    try:
        layout_mod = importlib.import_module("openral_foxglove_bringup.layout")
    except ImportError:
        _logger.warning("dashboard.viz_layout_unavailable", reason="source the workspace overlay")
        return None
    cameras = [p.source for p in manifest.panels if p.type == "camera" and p.source]
    layout: dict[str, Any] = layout_mod.build_layout(cameras, follow_frame=manifest.base_frame)
    return layout


def _viz_index(root: Path, manifest: RobotManifest | None) -> Response:
    """Lichtblick's index.html with this robot's layout in its default-layout slot.

    The layout rides in the page, not a ``layoutUrl``: one request, and the CSP's hash
    covers the inline script as served. ``<`` is escaped so no string can end the script.
    """
    html = (root / "index.html").read_text(encoding="utf-8")
    layout = _robot_layout(manifest)
    if layout is not None:
        html = html.replace(_LAYOUT_PLACEHOLDER, json.dumps(layout).replace("<", "\\u003c"), 1)
    return HTMLResponse(
        html,
        headers={"Content-Security-Policy": _csp(_VIZ_CSP, html), "Cache-Control": "no-store"},
    )


def _file_in(root: Path, rel: str, policy: str) -> Response:
    """``root/rel`` under CSP ``policy``, refusing anything outside ``root``."""
    base = root.resolve()
    try:
        target = (base / (rel or "index.html")).resolve()
        found = target.is_relative_to(base) and target.is_file()
    except (OSError, ValueError):  # a name the filesystem cannot hold: too long, a null byte
        found = False
    return _with_csp(target, policy) if found else _error(404, "not found")


async def _gate(request: Request, call_next: Callable[[Request], Awaitable[Response]]) -> Response:
    """Who is asking, and may they: runs before every HTTP route (WebSockets check in ``/ws``)."""
    if is_remote(request.scope):
        return await _gate_remote(request, call_next)
    client = request.client.host if request.client else ""
    forwarded = _via_tunnel(request.headers)
    if forwarded:
        _logger.warning("dashboard.tunnel_headers_on_local_listener", path=request.url.path)
        # A stop is never refused: it goes through as a LAN viewer's would.
        if request.url.path != "/api/actions/estop":
            return _error(403, "a forwarded request on the local listener (tunnel misrouted?)")
    loopback = not forwarded and _is_loopback(client)
    if loopback and not _local_host(request.headers.get("host", ""), request.app.state.local_hosts):
        _logger.warning("dashboard.host_refused", host=request.headers.get("host"))
        return _error(403, "unexpected Host header (DNS rebinding?)")
    request.state.principal = (
        Principal(mode="local", role="operator")
        if loopback
        else Principal(mode="lan", role="viewer")
    )
    if request.method not in _SAFE_METHODS:
        # CSRF: a page on another site driving a local operator's browser. ponytail:
        # Origin check only — a DNS-rebinding page is same-origin by construction.
        # A forwarded stop from the console (its Origin is an openral.com origin, its
        # Host the rewritten local one) is still a stop: never refused for that.
        console_stop = forwarded and request.headers.get("origin") in allowed_origins()
        refusal = (
            "cross-origin request refused"
            if _cross_origin(request) and not console_stop
            else None
            if loopback
            or request.url.path in _LAN_WRITES
            or (request.url.path.startswith("/v1/") and _lan_ingest_enabled())
            else f"OTLP ingest from the LAN is off (set {LAN_INGEST_ENV}=1)"
            if request.url.path.startswith("/v1/")
            else "read-only from the LAN: only E-STOP"
        )
        if refusal is not None:
            _logger.warning(
                "dashboard_write_attempt",
                operation=request.url.path,
                outcome="denied",
                reason=refusal,
                origin=request.headers.get("origin"),
                operator_ip=client,
            )
            return _error(403, refusal)
    return await call_next(request)


async def _gate_remote(
    request: Request, call_next: Callable[[Request], Awaitable[Response]]
) -> Response:
    """The tunnel listener: CORS allowlist, OPTIONS before auth, ``/v1`` refused, Bearer JWT."""
    origin = request.headers.get("origin")
    cors = (
        {"Access-Control-Allow-Origin": origin, "Vary": "Origin"}
        if origin is not None and origin in allowed_origins()
        else {}
    )
    if origin is not None and not cors:
        return _error(403, "origin not allowed")
    if request.method == "OPTIONS":
        return Response(
            status_code=204,
            headers={
                **cors,
                "Access-Control-Allow-Methods": "GET, POST",
                "Access-Control-Allow-Headers": "Authorization, Content-Type",
                "Access-Control-Max-Age": "600",
            },
        )
    path = request.url.path
    if path == "/v1" or path.startswith("/v1/"):
        return _error(404, "not found", cors)
    verifier: TokenVerifier | None = request.app.state.verifier
    token = bearer(request.headers.get("authorization"))
    if verifier is None:
        result: Principal | str = "this robot is not enrolled"
    elif token is None:
        result = "Authorization: Bearer <token> required"
    else:
        result = await verifier.verify(token)
    # One write per token (a stop is never refused): a replayed token cannot prompt,
    # reset, run a skill or mint a 3D ticket twice. 401 makes the console mint afresh.
    if (
        not isinstance(result, str)
        and verifier is not None
        and request.method not in _SAFE_METHODS
        and path != "/api/actions/estop"
        and not verifier.spend(result)
    ):
        result = "token already used for a write"
    if isinstance(result, str):
        _logger.warning("dashboard.remote_auth_refused", path=path, reason=result)
        return _error(401, result, {**cors, "WWW-Authenticate": 'Bearer error="invalid_token"'})
    request.state.principal = result
    return _with_headers(await call_next(request), cors)


def _with_headers(resp: Response, headers: dict[str, str]) -> Response:
    resp.headers.update(headers)
    return resp


async def _relay_to_browser(
    upstream: ClientConnection, websocket: WebSocket, relay: BridgeRelay
) -> None:
    """Read the bridge into ``relay`` and send what it releases while the browser keeps up.

    While a send is in flight the reader keeps going, so newer snapshot frames replace
    older unsent ones. Ordered frames are bounded: when the relay is ``full()`` the reader
    waits for the browser, which hands the backpressure back to ``foxglove_bridge``.
    """
    ready = asyncio.Event()
    sent = asyncio.Event()

    async def read_bridge() -> None:
        async for message in upstream:
            relay.from_bridge(message)
            ready.set()
            while relay.full():
                sent.clear()
                await sent.wait()

    reader = asyncio.create_task(read_bridge())
    try:
        while True:
            waiter = asyncio.create_task(ready.wait())
            try:
                await asyncio.wait({reader, waiter}, return_when=asyncio.FIRST_COMPLETED)
            finally:
                waiter.cancel()
                await asyncio.gather(waiter, return_exceptions=True)
            ready.clear()
            for frame in relay.drain():
                if isinstance(frame, bytes):
                    await websocket.send_bytes(frame)
                else:
                    await websocket.send_text(frame)
            relay.sent()  # the bound covers a batch until it is actually out
            sent.set()
            if reader.done() and not relay.pending():
                reader.result()  # re-raise a bridge error
                return
    finally:
        reader.cancel()
        await asyncio.gather(reader, return_exceptions=True)
        if relay.dropped:
            # Explicit, not silent: how many stale snapshot frames this viewer never got.
            _logger.info("dashboard.bridge_relay_coalesced", dropped=relay.dropped)


async def _proxy_bridge(websocket: WebSocket, url: str, expires_at: float | None) -> None:
    """Pump frames between the browser and ``foxglove_bridge`` until a side or the ticket ends."""
    import websockets
    from websockets.typing import Subprotocol

    offered = [Subprotocol(p) for p in websocket.scope.get("subprotocols", [])]
    try:
        upstream = await websockets.connect(
            # proxy=None: the bridge is on this robot, so HTTPS_PROXY must not apply to it.
            url,
            subprotocols=offered or None,
            ping_interval=30,
            max_size=None,
            proxy=None,
        )
    except (OSError, websockets.InvalidHandshake, TimeoutError) as exc:
        _logger.warning("dashboard.bridge_unavailable", url=url, error=str(exc))
        await websocket.accept()
        await websocket.close(code=_WS_UNAVAILABLE, reason="foxglove_bridge is not running")
        return

    # Latest-wins for snapshot topics: a slow browser link (the tunnel) gets the
    # newest image / cloud / map instead of a growing backlog (bridge_relay).
    relay = BridgeRelay()

    async def downstream() -> None:
        await _relay_to_browser(upstream, websocket, relay)

    async def upstream_pump() -> None:
        while True:
            message = await websocket.receive()
            if message["type"] == "websocket.disconnect":
                return
            data = message.get("bytes") if message.get("bytes") is not None else message.get("text")
            if data is not None:
                relay.from_browser(data)
                await upstream.send(data)

    async with upstream:
        await websocket.accept(subprotocol=upstream.subprotocol)
        tasks = {asyncio.create_task(downstream()), asyncio.create_task(upstream_pump())}
        timeout = None if expires_at is None else max(0.0, expires_at - time.time())
        done, pending = await asyncio.wait(
            tasks, timeout=timeout, return_when=asyncio.FIRST_COMPLETED
        )
        for task in pending:
            task.cancel()
        # Await the cancelled pump so it never outlives the socket (or the event loop).
        await asyncio.gather(*pending, return_exceptions=True)
        expired = not done
        with contextlib.suppress(RuntimeError, OSError):
            await websocket.close(
                code=_WS_POLICY_VIOLATION if expired else 1000,
                reason="viz ticket expired" if expired else "",
            )


def create_app(  # noqa: PLR0915  # reason: flat FastAPI route-registration table; each endpoint is one statement
    store: TelemetryStore | None = None,
    *,
    verifier: TokenVerifier | None = None,
    bridge_url: str = _DEFAULT_BRIDGE_URL,
) -> FastAPI:
    """Build the FastAPI app bound to ``store`` (a fresh one if ``None``).

    The returned app is a normal ASGI application; mount it under any server
    (uvicorn, hypercorn, ...) or test transport. Wrap it in
    ``remote_auth.remote_listener`` for the tunnel listener, which then needs
    ``verifier`` (built from the robot's enrolment) to admit anyone.

    Args:
        store: The telemetry store (``app.state.store``).
        verifier: Checks openral.com tokens on the remote listener; ``None`` refuses all.
        bridge_url: ``foxglove_bridge``'s WebSocket, which ``/ws`` proxies.
    """
    store = store if store is not None else TelemetryStore()
    app = FastAPI(title="OpenRAL Dashboard", docs_url=None, redoc_url=None)
    app.state.store = store
    app.state.verifier = verifier
    app.state.viz_tickets = VizTickets()
    app.state.local_hosts = set(_LOCAL_HOSTS)
    app.state.bridge_url = bridge_url
    # The robot UI (ui_assets); run_dashboard refreshes it after fetching the pin.
    app.state.ui_dir = ui_dir()
    app.state.viz_dir = None
    app.state.viz_lock = asyncio.Lock()
    app.state.stt_lock = asyncio.Lock()
    # #847: the open jog session's (kernel id, owner), held server-side; None when none.
    app.state.jog_session = None
    # Set by run_dashboard when mDNS discovery is wired; None in tests / when
    # the 'mdns' extra is absent. The /api/robots endpoint tolerates both.
    app.state.discovery = None
    # Persistent e-stop publisher (set by run_dashboard). None here so tests /
    # standalone use fall back to the shell-out path.
    app.state.estop = None
    # The HAL node of the robot this dashboard was started for (``--robot``), set by
    # run_dashboard; None: whatever robot is on the graph.
    app.state.robot_hal = None
    # Why this dashboard is on no ROS graph (set by run_dashboard); None: it is on one. No
    # action, E-STOP included, may then fall back to a shell-out, which would join one.
    app.state.ros_off = None
    # Latched /openral/safety_status subscriber (set by run_dashboard, ADR-0096).
    # None without ROS; the Safety Status panel then renders "waiting" rather
    # than claiming the robot is clear.
    app.state.safety_status = None
    # /openral/perception/objects overlay subscriber (set by run_dashboard).
    # None without ROS; the camera tiles then simply carry no overlays.
    app.state.perception_overlay = None

    app.middleware("http")(_gate)

    @app.post(
        "/v1/traces",
        response_class=Response,
        responses={200: {"content": {"application/x-protobuf": {}}}},
    )
    async def post_traces(request: Request) -> Response:  # pyright: ignore[reportUnusedFunction]
        body = await _read_body(request)
        try:
            req = ExportTraceServiceRequest.FromString(body)
        except DecodeError as exc:
            return _bad_request(f"trace decode failed: {exc}")
        request.app.state.store.ingest_spans(list(req.resource_spans))
        return _protobuf_response(ExportTraceServiceResponse())

    @app.post(
        "/v1/metrics",
        response_class=Response,
        responses={200: {"content": {"application/x-protobuf": {}}}},
    )
    async def post_metrics(request: Request) -> Response:  # pyright: ignore[reportUnusedFunction]
        body = await _read_body(request)
        try:
            req = ExportMetricsServiceRequest.FromString(body)
        except DecodeError as exc:
            return _bad_request(f"metric decode failed: {exc}")
        request.app.state.store.ingest_metrics(list(req.resource_metrics))
        return _protobuf_response(ExportMetricsServiceResponse())

    @app.post(
        "/v1/logs",
        response_class=Response,
        responses={200: {"content": {"application/x-protobuf": {}}}},
    )
    async def post_logs(request: Request) -> Response:  # pyright: ignore[reportUnusedFunction]
        # issue #318 — the structlog→OTel bridge feeds the event log; the robot
        # manifest (ADR-0129) arrives here too, as an `openral.robot.manifest` record.
        body = await _read_body(request)
        try:
            req = ExportLogsServiceRequest.FromString(body)
        except DecodeError as exc:
            return _bad_request(f"log decode failed: {exc}")
        client = request.client.host if request.client else ""
        request.app.state.store.ingest_logs(
            list(req.resource_logs), trust_manifest=_is_loopback(client)
        )
        return _protobuf_response(ExportLogsServiceResponse())

    @app.get("/api/traces")
    async def get_traces(request: Request) -> JSONResponse:  # pyright: ignore[reportUnusedFunction]
        # Indexed trace_ids so `openral replay` can pick a trace when `--trace` is
        # omitted. Bounded; see _TRACE_INDEX_MAX_TRACES in store.py.
        return JSONResponse({"traces": request.app.state.store.list_traces()})

    @app.get("/api/spans/{trace_id}")
    async def get_spans(  # pyright: ignore[reportUnusedFunction]
        trace_id: str, request: Request
    ) -> JSONResponse:
        # 404 when the trace has not been ingested (or was evicted from the index).
        spans = request.app.state.store.lookup_trace(trace_id)
        if spans is None:
            return JSONResponse({"error": "trace not indexed"}, status_code=404)
        return JSONResponse({"trace_id": trace_id, "spans": spans})

    @app.get("/api/state")
    async def get_state(request: Request) -> JSONResponse:  # pyright: ignore[reportUnusedFunction]
        return JSONResponse(request.app.state.store.snapshot())

    @app.get("/api/mission")
    async def get_mission(request: Request) -> JSONResponse:  # pyright: ignore[reportUnusedFunction]
        # ``ts_unix``: this reply's time, so a poller can tell a live robot from a cached page.
        view = mission_view(request.app.state.store.snapshot())
        return JSONResponse({**view, "ts_unix": time.time()})

    @app.get("/api/mission/stream")
    async def get_mission_stream(request: Request) -> StreamingResponse:  # pyright: ignore[reportUnusedFunction]
        return StreamingResponse(
            _sse_stream(request, view=mission_view),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @app.get("/api/stream")
    async def get_stream(  # pyright: ignore[reportUnusedFunction]
        request: Request, images: bool = True
    ) -> StreamingResponse:
        return StreamingResponse(
            _sse_stream(request, images=images),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @app.get("/api/camera/{source}/snapshot.jpg")
    async def get_camera_snapshot(  # pyright: ignore[reportUnusedFunction]
        source: str, request: Request
    ) -> Response:
        # The latest frame of one camera as a JPEG. Polled, never streamed: video
        # over a free Cloudflare Tunnel hostname is against its terms (ADR-0129 §3).
        thumb = _camera_thumb(request.app.state.store, source)
        if thumb is None:
            return _error(404, f"no frame from camera {source!r}")
        try:
            jpeg = base64.b64decode(thumb, validate=True)
        except binascii.Error:
            _logger.warning("dashboard.snapshot_decode_failed", source=source)
            return _error(404, f"no decodable frame from camera {source!r}")
        return Response(jpeg, media_type="image/jpeg", headers={"Cache-Control": "no-store"})

    @app.get("/api/robots")
    async def get_robots(request: Request) -> JSONResponse:  # pyright: ignore[reportUnusedFunction]
        # issue #75b — mDNS-discovered OpenRAL services on the LAN. Read-only.
        discovery = getattr(request.app.state, "discovery", None)
        if discovery is None:
            return JSONResponse({"enabled": False, "robots": []})
        return JSONResponse(
            {
                "enabled": discovery.enabled,
                "robots": [r.model_dump() for r in discovery.robots()],
            }
        )

    # /api/settings: the path the console pinned in ROBOT_UI still calls; drop it once the
    # pin moves to a console that calls /api/robot-settings.
    @app.api_route("/api/robot-settings", methods=["GET", "PUT", "PATCH"])
    @app.api_route("/api/settings", methods=["GET", "PUT", "PATCH"])
    async def robot_settings(request: Request) -> Response:  # pyright: ignore[reportUnusedFunction]
        # One source of truth: openral.com's Robot settings, relayed with this robot's own
        # credential (the console's header gear shows what openral.com's page shows).
        principal: Principal = request.state.principal
        refusal = _robot_settings_refusal(request.method, principal)
        if refusal is not None:
            _logger.warning(
                "dashboard.robot_settings_refused",
                method=request.method,
                reason=refusal,
                mode=principal.mode,
                role=principal.role,
            )
            return _error(403, refusal)
        body = b""
        if request.method != "GET":
            body = await request.body()
            try:
                json.loads(body)
            except ValueError:
                return _error(400, "expected a JSON body")
        return await _relay_robot_settings(request, principal, body)

    @app.get("/api/config")
    async def get_config(request: Request) -> JSONResponse:  # pyright: ignore[reportUnusedFunction]
        # Who the caller is and what this robot allows (ADR-0129 Interface A).
        principal: Principal = request.state.principal
        verifier_: TokenVerifier | None = request.app.state.verifier
        manifest: RobotManifest | None = request.app.state.store.manifest()
        robot_id = (
            verifier_.enrolment.robot
            if verifier_ is not None
            else manifest.robot_id
            if manifest is not None
            else None
        )
        return JSONResponse(
            {
                "mode": principal.mode,
                "role": principal.role,
                "robot_id": robot_id,
                # The owning org's slug from the robot's enrolment ("" for a free or
                # unlinked robot): the console's left pane names whose robot this is.
                "org": verifier_.enrolment.org if verifier_ is not None else "",
                "write_controls": _write_controls_enabled(),
                "remote_control": _remote_control_enabled(),
                # Why E-STOP and every other action is unavailable here; null: they work.
                "ros_off": request.app.state.ros_off,
                "jaeger_ui_url": os.environ.get("OPENRAL_JAEGER_UI_URL", "").rstrip("/"),
            }
        )

    @app.get("/api/manifest")
    async def get_manifest(request: Request) -> JSONResponse:  # pyright: ignore[reportUnusedFunction]
        manifest: RobotManifest | None = request.app.state.store.manifest()
        if manifest is None:
            return _error(404, "the runtime has not sent a robot manifest yet")
        off = request.app.state.ros_off is not None
        return JSONResponse(_served_manifest(manifest, request.state.principal, ros_off=off))

    @app.post("/api/actions/{action_id:path}")
    async def post_action(  # pyright: ignore[reportUnusedFunction]
        action_id: str, request: Request
    ) -> JSONResponse:
        principal: Principal = request.state.principal
        manifest: RobotManifest | None = request.app.state.store.manifest()
        action = (
            _ESTOP
            if action_id == "estop"
            else next((a for a in manifest.actions if a.id == action_id), None)
            if manifest is not None
            else None
        )
        if action is None:
            return _error(404, f"no action {action_id!r} on this robot")
        refusal = _action_refusal(action, principal)
        if refusal is not None:
            _logger.warning(
                "dashboard_write_attempt",
                operation=action_id,
                outcome="denied",
                reason=refusal,
                mode=principal.mode,
                role=principal.role,
            )
            return _error(403, refusal)
        return await _run_action(request, action)

    @app.post("/api/transcribe")
    async def post_transcribe(request: Request) -> JSONResponse:  # pyright: ignore[reportUnusedFunction]
        # Operator speech to text on the host (local Whisper); the audio never leaves it.
        # A step towards a prompt, so a prompt's rules: Whisper is not for viewers to run.
        refusal = _action_refusal(_TRANSCRIBE, request.state.principal)
        if refusal is not None:
            return _error(403, refusal)
        # One clip at a time: Whisper on the host's CPU is slow, and a queue of uploads
        # (now reachable through the tunnel) would pile up threads and memory behind it.
        # Checked before reading so a refused upload is never buffered, and again after.
        lock: asyncio.Lock = request.app.state.stt_lock
        busy = "speech-to-text is busy with another clip; try again"
        if lock.locked():
            return _error(503, busy)
        remote = is_remote(request.scope)
        try:  # capped while reading, not at the OTLP receiver's 64 MiB
            audio = await _read_body(request, _STT_REMOTE_MAX_BYTES if remote else _STT_MAX_BYTES)
        except HTTPException as exc:
            return _error(exc.status_code, str(exc.detail))
        if lock.locked():
            return _error(503, busy)
        async with lock:
            return await _transcribe_response(audio, remote=remote)

    @app.post("/api/viz/ticket")
    async def post_viz_ticket(request: Request) -> JSONResponse:  # pyright: ignore[reportUnusedFunction]
        tickets: VizTickets = request.app.state.viz_tickets
        ticket = tickets.issue(request.state.principal)
        expires_at = tickets.expires_at(ticket, remote=is_remote(request.scope))
        if expires_at is None:
            # A token inside its exp leeway would mint a ticket already dead: re-mint first.
            return _error(
                401,
                "the token has expired; mint a new one",
                {"WWW-Authenticate": 'Bearer error="invalid_token"'},
            )
        return JSONResponse({"ticket": ticket, "expires_in": int(expires_at - time.time())})

    @app.websocket("/ws")
    async def ws_proxy(  # pyright: ignore[reportUnusedFunction]
        websocket: WebSocket, ticket: str | None = None
    ) -> None:
        # The 3D view's link to foxglove_bridge (loopback, read-only). The remote
        # listener and LAN clients need a viz ticket; loopback may omit it.
        remote = is_remote(websocket.scope)
        if not remote and _via_tunnel(websocket.headers):
            await websocket.close(code=_WS_POLICY_VIOLATION)
            return
        origin = websocket.headers.get("origin")
        if origin is not None and (
            origin not in allowed_origins()
            if remote
            else urlsplit(origin).netloc.lower() != websocket.headers.get("host", "").lower()
        ):
            await websocket.close(code=_WS_POLICY_VIOLATION)
            return
        tickets: VizTickets = websocket.app.state.viz_tickets
        expires_at = tickets.expires_at(ticket, remote=remote)
        client = websocket.client.host if websocket.client else ""
        if expires_at is None and (
            remote
            or not _is_loopback(client)
            or not _local_host(websocket.headers.get("host", ""), websocket.app.state.local_hosts)
        ):
            await websocket.close(code=_WS_POLICY_VIOLATION)
            return
        await _proxy_bridge(websocket, websocket.app.state.bridge_url, expires_at)

    @app.get("/healthz")
    async def healthz() -> dict[str, str]:  # pyright: ignore[reportUnusedFunction]
        return {"status": "ok"}

    @app.get("/viz/{path:path}")
    async def get_viz(path: str, request: Request) -> Response:  # pyright: ignore[reportUnusedFunction]
        # Lichtblick, fetched on first use (viz_assets); 503 when offline.
        state = request.app.state
        async with state.viz_lock:
            if state.viz_dir is None:
                from openral_observability.dashboard.viz_assets import ensure_viz_assets

                state.viz_dir = await asyncio.to_thread(ensure_viz_assets)
        if state.viz_dir is None:
            return _error(503, "the 3D view could not be downloaded (offline?)")
        # Files are read off the event loop: it also serves E-STOP.
        if path in ("", "index.html"):
            return await asyncio.to_thread(_viz_index, state.viz_dir, state.store.manifest())
        return await asyncio.to_thread(_file_in, state.viz_dir, path, _VIZ_CSP)

    @app.get("/{path:path}")
    async def get_ui(path: str, request: Request) -> Response:  # pyright: ignore[reportUnusedFunction]
        # The robot UI; the built-in status + E-STOP page when none is installed.
        root: Path | None = request.app.state.ui_dir
        if root is None:
            if path in ("", "index.html"):
                return await asyncio.to_thread(_with_csp, _STATIC_DIR / "fallback.html", _UI_CSP)
            return _error(404, "not found")
        return await asyncio.to_thread(_file_in, root, path, _UI_CSP)

    return app


# An SSE stream sends something at least this often, so proxies keep it open.
_SSE_KEEPALIVE_S = 15.0


async def _sse_stream(
    request: Request,
    *,
    images: bool = True,
    view: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
) -> AsyncIterator[bytes]:
    """Server-Sent Events generator for ``/api/stream`` and ``/api/mission/stream``.

    Emits an initial snapshot so a fresh client sees the current state without
    waiting for the next ingest, then every delta from the store's subscription
    queue, with a ``: keepalive`` comment every 15 s. ``images=False`` drops the
    camera thumbnails. With ``view`` (``mission_view``) each frame is that view of
    the snapshot, sent only when it differs from the last one sent. On the remote
    listener the stream ends at the token's ``exp``: the client reconnects with a
    fresh token.
    """
    store: TelemetryStore = request.app.state.store
    deadline: float | None = request.state.principal.exp
    last: bytes | None = None

    def frame(payload: dict[str, Any]) -> bytes:
        nonlocal last
        if view is None:
            return _sse_frame(payload if images else _without_images(payload))
        data = _sse_frame(view(payload))
        if data == last:
            return b""  # unchanged: nothing to send
        last = data
        return data

    queue = store.subscribe()
    try:
        yield frame(store.snapshot())
        # Something every ``_SSE_KEEPALIVE_S``, counted from the last bytes sent: with a ``view``, a
        # robot busy with unchanged telemetry sends no frames, and an idle stream gets cut.
        sent_at = time.monotonic()
        while True:
            if await request.is_disconnected():
                return
            wait_s = max(0.0, _SSE_KEEPALIVE_S - (time.monotonic() - sent_at))
            if deadline is not None:
                if deadline - time.time() <= 0:
                    return
                wait_s = min(wait_s, deadline - time.time())
            try:
                payload = await asyncio.wait_for(queue.get(), timeout=wait_s)
            except TimeoutError:
                if deadline is not None and deadline - time.time() <= 0:
                    return
                yield b": keepalive\n\n"
                sent_at = time.monotonic()
                continue
            if data := frame(payload):
                yield data
                sent_at = time.monotonic()
            elif time.monotonic() - sent_at >= _SSE_KEEPALIVE_S:
                yield b": keepalive\n\n"
                sent_at = time.monotonic()
    finally:
        store.unsubscribe(queue)


def _sse_frame(payload: dict[str, Any]) -> bytes:
    body = json.dumps(payload, default=str)
    return f"data: {body}\n\n".encode()
