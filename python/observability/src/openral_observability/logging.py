"""structlog ↔ OpenTelemetry log bridge.

Wires structlog so that:

1. Every log record carries the active span's ``trace_id`` / ``span_id`` so
   logs and traces correlate in Jaeger.
2. The record is forwarded to a stdlib logger attached to an OTel
   ``LoggerProvider`` via ``LoggingHandler`` — logs ship as OTLP log
   records to the same collector as the spans.
3. Records below the ``OPENRAL_LOG_LEVEL`` floor (default ``INFO``, see
   ``resolve_log_level``) are dropped by the stdlib level check before
   render/export.

The bridge is global and idempotent (``install_structlog_bridge``), so
a spawned worker gets it unchanged after running ``configure_observability``
(or ``configure_worker_observability``). Multiprocess workers (the
dispatcher, the future fleet supervisor) correlate logs/spans to the parent
trace via ``openral_observability.propagation.traceparent_env`` (parent
env) and ``configure_worker_observability`` /
``openral_observability.propagation.attach_traceparent_from_env``
(worker attach); ``trace_context_processor`` then stamps the parent's
``trace_id`` / ``span_id`` on every worker log line.
"""

from __future__ import annotations

import contextlib
import io
import logging
import os
import stat
import sys
from collections.abc import MutableMapping
from typing import Any

import structlog
from opentelemetry import trace
from opentelemetry.sdk._logs import LoggerProvider, LoggingHandler

__all__ = [
    "apply_structlog_level_floor",
    "install_structlog_bridge",
    "never_block_on_output",
    "resolve_log_level",
    "trace_context_processor",
]

_BRIDGE_LOGGER_NAME = "openral.otel_bridge"
_INSTALLED = False

_LOG_LEVEL_ENV = "OPENRAL_LOG_LEVEL"
# INFO, not DEBUG: every record clearing this floor is JSON-rendered and
# OTLP-exported; below it, the stdlib check short-circuits first. ~73 DEBUG
# call sites fire per control tick (`world_state.*.updated` x7, `skill.step`,
# `safety.null_check`) — a DEBUG floor at 30 Hz costs serialisation + export
# on the same GIL the camera readers and the VLA weight load contend for
# (this stretched a 23 s import to 8+ min on the SO-101 bench).
# Set OPENRAL_LOG_LEVEL=DEBUG to restore them. Dashboard span rows are
# banded separately in `dashboard.store._is_headline_span`, so the Event
# Log's DEBUG chip still shows the per-tick span stream at the default floor.
_DEFAULT_LEVEL = logging.INFO


def trace_context_processor(
    _logger: object, _method_name: str, event_dict: MutableMapping[str, Any]
) -> MutableMapping[str, Any]:
    """Stamp the active OTel ``trace_id`` and ``span_id`` on a log event.

    structlog processor.  Used both for terminal output and for the OTel
    bridge so even the rendered text shows the trace correlation.
    """
    span = trace.get_current_span()
    ctx = span.get_span_context()
    if ctx.is_valid:
        event_dict["trace_id"] = format(ctx.trace_id, "032x")
        event_dict["span_id"] = format(ctx.span_id, "016x")
    return event_dict


def resolve_log_level() -> int:
    """Resolve the OpenRAL log floor from ``OPENRAL_LOG_LEVEL``.

    Accepts a level name (``DEBUG`` / ``info`` / ``WARNING`` / …) or an
    integer. Anything unparseable falls back to ``_DEFAULT_LEVEL``
    rather than raising — a typo in an env var must not take down a
    deploy, and a too-quiet logger is easier to notice than a crash at
    bring-up.

    Example:
        >>> import logging, os
        >>> os.environ["OPENRAL_LOG_LEVEL"] = "DEBUG"
        >>> resolve_log_level() == logging.DEBUG
        True
        >>> del os.environ["OPENRAL_LOG_LEVEL"]
        >>> resolve_log_level() == logging.INFO
        True
    """
    raw = os.environ.get(_LOG_LEVEL_ENV)
    if raw is None:
        return _DEFAULT_LEVEL
    raw = raw.strip()
    if raw.isdigit():
        return int(raw)
    resolved = logging.getLevelNamesMapping().get(raw.upper())
    return resolved if resolved is not None else _DEFAULT_LEVEL


class _LossyPrintLogger(structlog.PrintLogger):
    """``structlog``'s stock logger, except that a line it cannot write is lost, not raised.

    With stdout on a full disk ``print`` raises, and whatever logs before it acts (an E-STOP's
    fallback, a safety callback) would then not act. The stdlib handlers behave like this too.
    """

    def msg(self, message: str) -> None:
        """Print ``message`` if that is possible."""
        with contextlib.suppress(OSError):
            super().msg(message)

    log = debug = info = warn = warning = msg
    fatal = failure = err = error = critical = exception = msg


class _LossyOutput(io.FileIO):
    """A descriptor whose writes neither raise nor block: what does not fit is lost."""

    def write(self, data: Any, /) -> int:  # reason: any buffer, as FileIO takes
        """Write ``data`` if that is possible; always reports it as written."""
        written = None
        with contextlib.suppress(OSError):
            written = super().write(data)
        return len(data) if written is None else written


def never_block_on_output() -> None:
    """Lose what this process prints rather than wait for somebody to read it.

    For a process that can stop motors. Its output is normally a pipe that ``ros2 launch``
    reads. A launch that hangs (Ctrl+S in its terminal, a stalled ssh session) stops reading,
    and after 64 KB every log line of every kind blocks, also the one just before the stop.

    Pipes and terminals get a non-blocking descriptor of their own, so nobody who shares them
    is affected, except a child process started later. A regular file never blocks and stays as
    it is. ``print``, ``logging``, structlog and ROS's console log then drop a line that does
    not fit; what goes to ``/rosout``, OTLP and the ROS log files is not affected. A terminal
    of another user (``sudo -u``) cannot be opened again and still blocks. A socket (a service
    that ``systemd`` starts) cannot either: it stops blocking for everybody who shares it, and
    they can lose lines too. A motor that does not stop would be worse.

    Example:
        >>> never_block_on_output()  # doctest: +SKIP
    """
    for fd, name in ((1, "stdout"), (2, "stderr")):
        try:
            mode = os.fstat(fd).st_mode
        except OSError:  # closed
            continue
        if not (stat.S_ISFIFO(mode) or stat.S_ISCHR(mode) or stat.S_ISSOCK(mode)):
            continue
        try:  # Linux: opens the same pipe or terminal again
            own = os.open(f"/proc/self/fd/{fd}", os.O_WRONLY | os.O_NONBLOCK | os.O_NOCTTY)
            os.dup2(own, fd)
            os.close(own)
        except OSError:  # a socket, a pipe without a reader, another system
            if not stat.S_ISCHR(mode):  # a terminal is shared with the shell
                os.set_blocking(fd, False)
        stream = getattr(sys, name)
        if stream is not None and not os.get_blocking(fd):  # not before: it could block here
            with contextlib.suppress(OSError, ValueError):
                stream.flush()
        lossy = io.BufferedWriter(_LossyOutput(fd, "w", closefd=False))
        text = io.TextIOWrapper(lossy, "utf-8", "backslashreplace", line_buffering=True)
        setattr(sys, name, text)


def apply_structlog_level_floor() -> None:
    """Make structlog drop events below ``OPENRAL_LOG_LEVEL`` with no OTel bridge.

    ``configure_observability`` installs the full stdlib bridge only when an
    OTLP endpoint resolves. Without one, structlog's stock config rendered
    and printed every DEBUG event — and a deploy runtime emits one per
    joint state (750 Hz on a ros2_control arm) and per camera frame, which
    cost the process ~10 % of its GIL on an AGX Orin. Same floor as the
    bridge (``resolve_log_level``), applied to the stock renderer.

    Example:
        >>> import os, structlog
        >>> os.environ["OPENRAL_LOG_LEVEL"] = "INFO"
        >>> apply_structlog_level_floor()
        >>> structlog.get_logger("openral.doctest").debug("dropped")  # prints nothing
        >>> del os.environ["OPENRAL_LOG_LEVEL"]
    """
    # ``cache_logger_on_first_use=False``: a logger bound before this call
    # (an import-time proxy that already emitted) re-binds on its next use
    # and picks the floor up; a cached one would keep the stock wrapper.
    structlog.configure(
        wrapper_class=structlog.make_filtering_bound_logger(resolve_log_level()),
        cache_logger_on_first_use=False,
    )
    # A bridge installed earlier stays: its processors speak only to its own loggers.
    if structlog.get_config()["logger_factory"] is not _bridge_child:
        structlog.configure(logger_factory=lambda *_args: _LossyPrintLogger())


def _bridge_child(*args: Any) -> logging.Logger:
    """Logger factory for structlog: ``<bridge>.<name>``, propagating to the bridge logger."""
    name = str(args[0]) if args and args[0] else "structlog"
    child = logging.getLogger(f"{_BRIDGE_LOGGER_NAME}.{name}")
    child.propagate = True  # a foreign logger class (ROS ``launch``) may have unset it
    return child


def install_structlog_bridge(logger_provider: LoggerProvider) -> None:
    """Attach an OTel ``LoggingHandler`` to a stdlib logger.

    Routes structlog through that logger so events ship as OTLP log
    records.  Idempotent.
    """
    global _INSTALLED
    if _INSTALLED:
        return

    level = resolve_log_level()

    bridge_logger = logging.getLogger(_BRIDGE_LOGGER_NAME)
    bridge_logger.setLevel(level)
    # Avoid double-emission via the root logger.
    bridge_logger.propagate = False
    bridge_logger.addHandler(LoggingHandler(level=level, logger_provider=logger_provider))

    structlog.configure(
        processors=[
            structlog.contextvars.merge_contextvars,
            structlog.processors.add_log_level,
            structlog.processors.TimeStamper(fmt="iso"),
            trace_context_processor,
            structlog.processors.StackInfoRenderer(),
            structlog.processors.format_exc_info,
            structlog.stdlib.ProcessorFormatter.wrap_for_formatter,
        ],
        # Every structlog logger is a child of the bridge logger, whatever its name: a
        # module logger such as ``openral_world_state.object_tracker.tracker`` is not
        # under ``openral`` and fell through to the root logger (WARNING, lastResort
        # only), so its INFO / DEBUG events were neither printed nor exported (#418 r4).
        logger_factory=_bridge_child,
        wrapper_class=structlog.stdlib.BoundLogger,
        cache_logger_on_first_use=True,
    )
    # Route structlog records through our bridge logger, which has the
    # OTel handler attached.  We use a ProcessorFormatter so the final
    # message is a JSON line, which the OTel handler captures verbatim.
    formatter = structlog.stdlib.ProcessorFormatter(
        processor=structlog.processors.JSONRenderer(),
    )
    for h in bridge_logger.handlers:
        h.setFormatter(formatter)
    # The process's console (the deploy log) keeps showing what clears the floor, as
    # the no-endpoint path (``apply_structlog_level_floor``) does.
    console = logging.StreamHandler(sys.stdout)
    console.setLevel(level)
    console.setFormatter(
        structlog.stdlib.ProcessorFormatter(processor=structlog.dev.ConsoleRenderer(colors=False))
    )
    bridge_logger.addHandler(console)

    # Make `structlog.get_logger(name)` resolve to the bridge logger by
    # routing the root stdlib logger's `openral*` namespace there too.
    root_bot = logging.getLogger("openral")
    root_bot.setLevel(level)
    if not any(isinstance(h, LoggingHandler) for h in root_bot.handlers):
        root_bot.addHandler(LoggingHandler(level=level, logger_provider=logger_provider))

    _INSTALLED = True
