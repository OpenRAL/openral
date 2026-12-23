"""The on-robot compliance log: append-only, hash-chained JSONL (issue #469).

Every ``ComplianceRecord`` the robot emits is also written here, so the machine keeps its own
evidence with no network: EU Machinery Regulation 2023/1230 Annex III §1.2.1(f) wants the
intervention / safety-software trace kept for five years, producible on a competent
authority's reasoned request. Layout::

    <root>/<writer>/<retention_class>/<YYYY-MM-DD>.jsonl       one line per record
    <root>/<writer>/<retention_class>/<YYYY-MM-DD>.quarantine  a torn tail found at open
    <root>/<writer>/<retention_class>/pruned                   retention has deleted segments
    <root>/<writer>/<retention_class>/head                     hash of the newest line
    <root>/<writer>/<retention_class>/lost_tail                heads the segments no longer hold
    <root>/hold                                                present → nothing is deleted

One ``<writer>`` per process that records (``recorder``, ``runtime``), so two processes never
fork one chain. Each line is ``{"prev_hash": <sha256 of the previous line>, "record": {...}}``;
the chain runs across days within a writer's class, so deleting, editing or reordering a line
breaks it (``verify``). Nothing follows the newest line, so ``head`` keeps its hash: without
it, dropping the newest lines would leave a chain that looks whole. No key is involved: someone
who can write to the directory can rewrite the log and ``head`` together. Only a copy kept
elsewhere (``ship``, or ``heads`` noted down) shows that.
The first line chains to ``GENESIS``. Stdlib only.

Example:
    >>> import tempfile
    >>> from openral_core import SessionRecord
    >>> log = ComplianceLog(tempfile.mkdtemp(), writer="recorder")
    >>> log.append(
    ...     SessionRecord(
    ...         record_id="0" * 32,
    ...         seq=0,
    ...         ts_ns=0,
    ...         clock_source="ntp",
    ...         start_ts_ns=0,
    ...         run_mode="sim",
    ...     )
    ... )
    >>> verify(log.root)
    []
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import logging
import os
import re
import tarfile
import threading
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path
from typing import Any

from openral_core import (
    RETENTION_FLOOR_DAYS,
    ComplianceRecord,
    InterventionRecord,
    RetentionClass,
)
from opentelemetry.sdk._logs.export import LogRecordExporter
from pydantic import TypeAdapter, ValidationError

__all__ = [
    "COMPLIANCE_DIR_ENV",
    "GENESIS",
    "ComplianceLog",
    "default_compliance_dir",
    "delete",
    "export",
    "heads",
    "hold",
    "prunable",
    "records",
    "refuse_partial_success",
    "ship",
    "unshipped",
    "verify",
]

_LOG = logging.getLogger(__name__)

COMPLIANCE_DIR_ENV = "OPENRAL_COMPLIANCE_DIR"
"""Where the log lives; setting it turns the log on (a hardware deploy always sets it)."""

GENESIS = "0" * 64
"""``prev_hash`` of the first line of a writer's class."""

RAW_TELEMETRY_DAYS = 90
"""``telemetry_raw`` has no floor; it is kept this long by default."""

_FSYNC_CLASSES = frozenset(
    {
        RetentionClass.MR_SAFETY_DECISION_1Y,
        RetentionClass.MR_TRACE_5Y,
        RetentionClass.INCIDENT_10Y,
    }
)
"""Classes whose every record is fsync'd: a power cut must not lose a stop or a reset."""

_WRITER = re.compile(r"^[a-z][a-z0-9_-]{0,31}$")
_ADAPTER: TypeAdapter[ComplianceRecord] = TypeAdapter(ComplianceRecord)


def default_compliance_dir() -> Path:
    """``$OPENRAL_COMPLIANCE_DIR``, else ``$XDG_STATE_HOME/openral/compliance``.

    Example:
        >>> default_compliance_dir().name
        'compliance'
    """
    if env := os.environ.get(COMPLIANCE_DIR_ENV):
        return Path(env)
    state = os.environ.get("XDG_STATE_HOME") or str(Path.home() / ".local" / "state")
    return Path(state) / "openral" / "compliance"


_CLOCK_JUMP_DAYS = 366
"""A record this much later than the class's newest day means a wrong clock, not a quiet robot."""


def _line_hash(line: bytes) -> str:
    return hashlib.sha256(line).hexdigest()


def _segments(class_dir: Path) -> list[Path]:
    return sorted(class_dir.glob("*.jsonl"))


def _record(line: bytes) -> ComplianceRecord | None:
    """The record of one line; ``None`` when it is not a compliance record line."""
    try:
        return _ADAPTER.validate_python(json.loads(line)["record"])
    except (ValueError, KeyError, TypeError):  # ValidationError is a ValueError
        return None


def _read_head(class_dir: Path) -> str | None:
    """The recorded head hash; ``None`` for a log from before ``head`` (or a torn ``head``)."""
    try:
        text = (class_dir / "head").read_text("ascii").strip()
    except (OSError, UnicodeDecodeError):
        return None
    return text if re.fullmatch(r"[0-9a-f]{64}", text) else None


def _holds_line(class_dir: Path, head: str) -> bool:
    """Whether a line with this hash is in the class's segments (newest looked at first)."""
    return any(
        _line_hash(line) == head
        for seg in reversed(_segments(class_dir))
        for line in reversed(seg.read_bytes().splitlines())
    )


def _tail_is_gone(class_dir: Path) -> str | None:
    """The recorded head when the segments no longer hold that line, else ``None``."""
    head = _read_head(class_dir)
    if head is None or (not _segments(class_dir) and (class_dir / "pruned").exists()):
        return None  # retention may delete every segment of a class
    return None if _holds_line(class_dir, head) else head


def _class_dirs(root: Path) -> Iterator[tuple[RetentionClass, Path]]:
    """Every ``(class, <root>/<writer>/<class>)`` that exists."""
    for writer in sorted(p for p in root.iterdir() if p.is_dir()):
        for cls in RetentionClass:
            if (writer / cls.value).is_dir():
                yield cls, writer / cls.value


class ComplianceLog:
    """One process's writer into the compliance log at ``root``.

    Thread-safe. A line is written with one ``os.write`` on an ``O_APPEND`` descriptor and,
    for safety-relevant classes, fsync'd before ``append`` returns.

    Args:
        root: The log directory; created if missing.
        writer: This process's subdirectory (``recorder``, ``runtime``…).

    Raises:
        ValueError: ``writer`` is not a short lowercase name.
    """

    def __init__(self, root: str | Path, *, writer: str) -> None:
        """Open the writer, quarantining a torn tail a crash left behind."""
        if not _WRITER.match(writer):
            raise ValueError(f"compliance log writer must match {_WRITER.pattern}: {writer!r}")
        self.root = Path(root)
        self._dir = self.root / writer
        self._dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._heads = {cls: self._recover(self._dir / cls.value) for cls in RetentionClass}
        self._clock_warned = False
        # The newest segment day per class: a record never goes to an older segment, even
        # when its own timestamp is older (written after midnight, a clock step back), or
        # its ``prev_hash`` would point forward and ``verify`` would see a broken chain.
        self._newest_day = {
            cls: max((p.stem for p in _segments(self._dir / cls.value)), default="")
            for cls in RetentionClass
        }

    @classmethod
    def from_env(cls, *, writer: str) -> ComplianceLog | None:
        """The log at ``$OPENRAL_COMPLIANCE_DIR``, or ``None`` when it is unset."""
        env = os.environ.get(COMPLIANCE_DIR_ENV)
        return cls(env, writer=writer) if env else None

    @staticmethod
    def _recover(class_dir: Path) -> str:
        """Head hash of a class; a torn last line moves to ``<segment>.quarantine``.

        New lines move ``head`` on, so a tail found missing here is noted in ``lost_tail``.
        """
        if (gone := _tail_is_gone(class_dir)) is not None:
            _LOG.error("compliance_log.tail_missing dir=%s head=%s", class_dir, gone)
            with (class_dir / "lost_tail").open("a", encoding="ascii") as f:
                f.write(gone + "\n")
            (class_dir / "head").unlink()
        segments = _segments(class_dir)
        for i, seg in enumerate(reversed(segments)):
            data = seg.read_bytes()
            if i == 0 and data and not data.endswith(b"\n"):
                keep, _, torn = data.rpartition(b"\n")
                keep = keep + b"\n" if keep else b""
                quarantine = seg.with_suffix(".quarantine")
                with quarantine.open("ab") as f:  # an earlier torn tail of that day stays
                    f.write((b"\n" if f.tell() else b"") + torn)
                # Truncate in place: rewriting the file would put every durable line at risk
                # of a second power cut during recovery.
                os.truncate(seg, len(keep))
                data = keep
            lines = data.splitlines()
            if lines:
                return _line_hash(lines[-1])
        return GENESIS

    def append(self, record: ComplianceRecord) -> None:
        """Write one record to its class's segment for the record's UTC day.

        The day is the record's, or the class's newest segment day if that is later. A write
        is all or nothing: a short write (a full disk) is truncated back off the segment, so
        the chain never holds a partial line.

        Raises:
            OSError: The write failed (disk full, read-only filesystem). The log never
                swallows it; the caller decides whether that stops the machine (#468).
        """
        cls = record.retention_class
        own_day = dt.datetime.fromtimestamp(record.ts_ns / 1e9, tz=dt.UTC).date().isoformat()
        with self._lock:
            day = max(own_day, self._newest_day[cls])
            self._warn_on_clock_jump(own_day, self._newest_day[cls], day)
            line = json.dumps(
                {"prev_hash": self._heads[cls], "record": json.loads(record.model_dump_json())},
                separators=(",", ":"),
                sort_keys=True,
            ).encode()
            path = self._dir / cls.value / f"{day}.jsonl"
            path.parent.mkdir(parents=True, exist_ok=True)
            fd = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o640)
            try:
                start = os.fstat(fd).st_size
                data = memoryview(line + b"\n")
                try:
                    while data:
                        data = data[os.write(fd, data) :]
                except OSError:
                    os.ftruncate(fd, start)
                    raise
                self._heads[cls] = _line_hash(line)  # the line is in the file
                self._newest_day[cls] = day
                if cls in _FSYNC_CLASSES:
                    os.fsync(fd)
            finally:
                os.close(fd)
            self._write_head(path.parent, self._heads[cls])

    @staticmethod
    def _write_head(class_dir: Path, head: str) -> None:
        """Note the newest line's hash. After the line: a stale ``head`` is still in the chain.

        Never raises: the record itself is already in the log, so the evidence is kept.
        """
        try:
            fd = os.open(class_dir / "head", os.O_WRONLY | os.O_CREAT, 0o640)
            try:
                os.pwrite(fd, f"{head}\n".encode(), 0)  # always 65 bytes, overwritten in place
            finally:
                os.close(fd)
        except OSError as exc:
            _LOG.warning("compliance_log.head_write_failed dir=%s error=%s", class_dir, exc)

    def _warn_on_clock_jump(self, own_day: str, newest: str, day: str) -> None:
        """Say once that the host clock looks wrong: the segment's day is then wrong too."""
        if self._clock_warned or not newest:
            return
        apart = (dt.date.fromisoformat(own_day) - dt.date.fromisoformat(newest)).days
        if apart > _CLOCK_JUMP_DAYS or apart < -1:
            self._clock_warned = True
            _LOG.warning(
                "compliance_log.clock_jump record_day=%s newest_segment=%s written_to=%s: "
                "check the host clock (NTP)",
                own_day,
                newest,
                day,
            )


def records(root: str | Path, cls: RetentionClass) -> Iterator[ComplianceRecord]:
    """Every record of a class, all writers, in file order (oldest segment first per writer).

    A line that is not a record is skipped with a warning; ``verify`` reports it.
    """
    for c, class_dir in _class_dirs(Path(root)):
        if c is cls:
            for seg in _segments(class_dir):
                for n, line in enumerate(seg.read_bytes().splitlines(), 1):
                    if (record := _record(line)) is None:
                        _LOG.warning("compliance_log.not_a_record line=%s:%d", seg, n)
                    else:
                        yield record


def heads(root: str | Path) -> dict[str, tuple[int, str]]:
    """``{"<writer>/<class>": (lines, hash of the newest line)}`` for every chain.

    Noted down somewhere else, these show later that a log was cut short or rewritten, which
    ``verify`` alone cannot: it has only the robot's own files.

    Example:
        >>> import tempfile
        >>> heads(tempfile.mkdtemp())
        {}
    """
    root = Path(root)
    out: dict[str, tuple[int, str]] = {}
    for _, class_dir in _class_dirs(root):
        lines = [line for seg in _segments(class_dir) for line in seg.read_bytes().splitlines()]
        if lines:
            out[str(class_dir.relative_to(root))] = (len(lines), _line_hash(lines[-1]))
    return out


def verify(root: str | Path, *, partial: bool = False) -> list[str]:
    """Walk every chain; one message per problem, empty when the log is intact.

    Reports a broken ``prev_hash`` link (an edited, deleted or reordered line), a line that
    is not a compliance record, a quarantined torn tail, newest lines that ``head`` or
    ``ship.state`` knew and the segments no longer hold, a ``pruned`` marker no
    ``retention_delete`` record accounts for, and — unless retention has pruned something,
    which removes records by design — a ``seq`` gap within a ``stream_id``.

    ``partial``: the log is an ``export`` of some classes or days, so each class's first
    line need not chain to ``GENESIS`` and other classes' records of a stream are absent;
    links inside it are still checked, ``seq`` gaps are not.

    Example:
        >>> import tempfile
        >>> verify(tempfile.mkdtemp())
        []
    """
    root = Path(root)
    problems: list[str] = []
    seqs: dict[str, set[int]] = {}
    pruned = False
    for _, class_dir in _class_dirs(root):
        pruned |= (class_dir / "pruned").exists()
        prev = None if partial or (class_dir / "pruned").exists() else GENESIS
        for seg in _segments(class_dir):
            if seg.with_suffix(".quarantine").exists():
                problems.append(f"{seg}: a torn tail was quarantined at open")
            for n, line in enumerate(seg.read_bytes().splitlines(), 1):
                where = f"{seg}:{n}"
                try:
                    entry = json.loads(line)
                    record = _ADAPTER.validate_python(entry["record"])
                    link = entry["prev_hash"]
                except (ValueError, KeyError, TypeError, ValidationError):
                    problems.append(f"{where}: not a compliance record line")
                    prev = _line_hash(line)
                    continue
                if prev is not None and link != prev:
                    problems.append(f"{where}: chain broken (prev_hash does not match)")
                prev = _line_hash(line)
                if record.stream_id is not None:
                    seqs.setdefault(record.stream_id, set()).add(record.seq)
    if not pruned and not partial:
        for stream, seen in seqs.items():
            missing = sorted(set(range(min(seen), max(seen) + 1)) - seen)
            if min(seen) != 0:
                missing = [*range(min(seen)), *missing]
            if missing:
                problems.append(f"stream {stream[:8]}: seq {missing[:5]} missing")
    if not partial:
        problems += _missing_tails(root) + _unrecorded_pruning(root)
    return problems


def _missing_tails(root: Path) -> list[str]:
    """Newest lines that were written, or shipped, and are not in the segments any more."""
    problems = []
    for _, class_dir in _class_dirs(root):
        gone = _tail_is_gone(class_dir)
        noted = class_dir / "lost_tail"
        found = noted.read_text("ascii").split() if noted.exists() else []
        for head in [*found, *([gone] if gone else [])]:
            problems.append(
                f"{class_dir}: the newest line(s), up to {head[:16]}, are missing (deleted, or "
                "lost in a power cut)"
            )
    state = _ship_state(root)
    for key, count in state.get("lost", {}).items():
        problems.append(f"{root / key}: {count} shipped line(s) are missing")
    for key, count in _shipped(state).items():
        seg = root / key
        if not seg.exists():
            if not (seg.parent / "pruned").exists():
                problems.append(f"{seg}: shipped before, now missing")
        elif (n := len(seg.read_bytes().splitlines())) < count:
            problems.append(f"{seg}: {count} line(s) were shipped, {n} are left")
    return problems


def _unrecorded_pruning(root: Path) -> list[str]:
    """``pruned`` markers with no ``retention_delete`` record behind them."""
    marked = [d for _, d in _class_dirs(root) if (d / "pruned").exists()]
    trace = RetentionClass.MR_TRACE_5Y
    if not marked or any(d.name == trace.value for d in marked):
        return []  # the deletion records themselves may have passed retention
    recorded = {
        str(Path(r.diff_ref).parent)
        for r in records(root, trace)
        if isinstance(r, InterventionRecord)
        and r.intervention_kind == "retention_delete"
        and r.diff_ref
    }
    return [
        f"{d}: marked as pruned, but no retention_delete record names it"
        for d in marked
        if str(d.relative_to(root)) not in recorded
    ]


def hold(root: str | Path, *, on: bool) -> None:
    """Put the whole log on legal hold (nothing is deleted) or release it (AI Act Art. 73(6))."""
    marker = Path(root) / "hold"
    if on:
        marker.parent.mkdir(parents=True, exist_ok=True)
        marker.touch()
    else:
        marker.unlink(missing_ok=True)


def prunable(
    root: str | Path, today: dt.date, keep_days: dict[RetentionClass, int] | None = None
) -> list[Path]:
    """Segments past their class's retention; none while the log is on hold.

    ``keep_days`` may extend a class's floor (``RETENTION_FLOOR_DAYS``), never shorten it. A
    segment is kept until its whole day, and the day it was last written, are older than the
    retention: a host that booted with a wrong clock dates fresh records years back. Only a
    class's oldest segments go, never one from the middle of the chain.
    """
    root = Path(root)
    if (root / "hold").exists():
        return []
    out: list[Path] = []
    for cls, class_dir in _class_dirs(root):
        days = max(RETENTION_FLOOR_DAYS[cls] or RAW_TELEMETRY_DAYS, (keep_days or {}).get(cls, 0))
        for seg in _segments(class_dir):
            written = dt.datetime.fromtimestamp(seg.stat().st_mtime, tz=dt.UTC).date()
            if max(dt.date.fromisoformat(seg.stem), written) + dt.timedelta(days=days) >= today:
                break
            out.append(seg)
    return out


def delete(segments: list[Path]) -> None:
    """Delete segments ``prunable`` returned, marking their classes as pruned for ``verify``.

    Callers record the deletion as an ``InterventionRecord(intervention_kind=
    "retention_delete")`` (``openral compliance prune`` does).
    """
    for seg in segments:
        (seg.parent / "pruned").touch()
        seg.unlink()
        seg.with_suffix(".quarantine").unlink(missing_ok=True)


def export(
    root: str | Path, out: str | Path, *, classes: list[RetentionClass], since: dt.date | None
) -> int:
    """Write the chosen classes' segments (from ``since``) to a ``.tar.gz`` for an authority.

    Whole segments go in, so the recipient can re-run ``verify`` on the bundle — with
    ``partial=True`` unless it holds every class from the first day. Returns the number of
    segments written.
    """
    root = Path(root)
    n = 0
    with tarfile.open(out, "w:gz") as tar:
        for cls, class_dir in _class_dirs(root):
            if cls not in classes:
                continue
            for seg in _segments(class_dir):
                if since is None or dt.date.fromisoformat(seg.stem) >= since:
                    tar.add(seg, arcname=str(seg.relative_to(root)))
                    n += 1
    return n


def _ship_state(root: Path) -> dict[str, Any]:
    path = root / "ship.state"
    state: dict[str, Any] = json.loads(path.read_text()) if path.exists() else {}
    return state


def _save_ship_state(root: Path, state: dict[str, Any]) -> None:
    state["skipped"] = {key: lines for key, lines in state["skipped"].items() if lines}
    if not state["skipped"]:
        del state["skipped"]
    tmp = root / "ship.tmp"
    tmp.write_text(json.dumps(state, sort_keys=True))
    tmp.replace(root / "ship.state")


def _shipped(state: dict[str, Any]) -> dict[str, int]:
    """The per-segment line counts of ``ship.state``, without ``skipped`` and ``lost``."""
    return {key: count for key, count in state.items() if isinstance(count, int)}


def unshipped(root: str | Path, segments: list[Path]) -> list[Path]:
    """The ``segments`` that still hold records ``ship`` has not delivered.

    Empty when nothing was ever shipped from this log: it is then kept on this machine only.
    Lines ``ship`` could not read do not count; it has passed them already.

    Example:
        >>> import tempfile
        >>> unshipped(tempfile.mkdtemp(), [])
        []
    """
    root = Path(root)
    if not (root / "ship.state").exists():
        return []
    done = _shipped(_ship_state(root))
    return [
        seg
        for seg in segments
        if done.get(str(seg.relative_to(root)), 0) < seg.read_bytes().count(b"\n")
    ]


def ship(
    root: str | Path,
    exporter: LogRecordExporter,
    *,
    resource_attributes: dict[str, str],
    on_problem: Callable[[str], None] | None = None,
) -> int:
    """Send every not-yet-shipped record to ``exporter``; return how many went.

    Resumes from ``<root>/ship.state`` (lines already accepted, per segment) and advances it
    only after the collector accepted each record, so an outage costs nothing: the next run
    picks up where this one stopped. The receiving side dedupes on ``record_id``, so a crash
    between "accepted" and "state saved" re-sends at most one record. Raises nothing for an
    unreachable collector; it returns what it managed to send.

    A line that is not a record this version can read never holds back the ones after it: it
    is skipped, kept under ``skipped`` in ``ship.state``, tried again on every run (a newer
    release may read it) and named to ``on_problem`` each time, as is a segment with fewer
    lines than were shipped. ``refuse_partial_success`` makes an HTTP collector's rejected
    records count as refused.
    """
    from opentelemetry.sdk._logs import LoggerProvider, ReadableLogRecord
    from opentelemetry.sdk._logs.export import LogRecordExportResult, SimpleLogRecordProcessor
    from opentelemetry.sdk.resources import Resource

    from openral_observability.compliance import send_record

    root = Path(root)
    state = _ship_state(root)
    skipped: dict[str, list[int]] = state.setdefault("skipped", {})
    results: list[LogRecordExportResult] = []

    def problem(text: str) -> None:
        _LOG.warning("compliance_log.ship %s", text)
        if on_problem is not None:
            on_problem(text)

    class _Checked(LogRecordExporter):  # one export per record, result kept
        def export(self, batch: Sequence[ReadableLogRecord]) -> LogRecordExportResult:
            result = exporter.export(batch)
            results.append(result)
            return result

        # Abstract since a later OTel SDK (1.45.3 has it, 1.41.1 does not).
        def force_flush(self, timeout_millis: int = 30_000) -> bool:
            return True  # nothing is buffered here

        def shutdown(self) -> None:
            exporter.shutdown()  # type: ignore[no-untyped-call]  # reason: OTel SDK leaves it unannotated

    provider = LoggerProvider(resource=Resource.create(resource_attributes))
    provider.add_log_record_processor(SimpleLogRecordProcessor(_Checked()))
    logger = provider.get_logger("openral.compliance")
    sent = 0
    try:
        for _, class_dir in _class_dirs(root):
            for seg in _segments(class_dir):
                key = str(seg.relative_to(root))
                # Up to the last newline: the rest is a line being written now, or a torn tail.
                lines = seg.read_bytes().rpartition(b"\n")[0].splitlines()
                done = state.get(key, 0)
                if done > len(lines):
                    problem(f"{seg}: {done} line(s) were shipped, {len(lines)} are left")
                    # Go on from what is left, or the next records would count as shipped.
                    lost = state.setdefault("lost", {})
                    lost[key] = lost.get(key, 0) + done - len(lines)
                    done = state[key] = len(lines)
                retry = [n for n in skipped.get(key, []) if n < len(lines)]
                for n in [*retry, *range(done, len(lines))]:
                    record = _record(lines[n])
                    if record is None:
                        problem(f"{seg}:{n + 1}: not a compliance record line, not shipped")
                        if n >= done:
                            skipped.setdefault(key, []).append(n)
                            state[key] = n + 1
                        continue
                    results.clear()
                    send_record(logger, record)
                    # An exporter that raised leaves no result (the processor swallows it).
                    if results != [LogRecordExportResult.SUCCESS]:
                        return sent
                    if n >= done:
                        state[key] = n + 1
                    else:
                        skipped[key].remove(n)
                    sent += 1
    finally:
        _save_ship_state(root, state)
        provider.shutdown()
    return sent


def refuse_partial_success(exporter: Any, on_problem: Callable[[str], None]) -> None:
    """Make an OTLP/HTTP log exporter fail when the collector rejected records.

    A collector may answer 200 with ``partial_success.rejected_log_records`` (a record of a
    schema it does not know yet). The OpenTelemetry exporter reads only the status, so
    ``ship`` would count the record as delivered. This turns such an answer into a 422, which
    is not retried, and passes the collector's reason to ``on_problem``. A collector that
    answers 422 itself, with the same body, is read the same way. Nothing to do for a gRPC
    exporter: it drops the answer before anyone can read it.
    """
    # OTel 1.41 keeps the requests session on the exporter, 1.45 inside its transport.
    transport = getattr(getattr(exporter, "_client", None), "_transport", exporter)
    session = getattr(transport, "_session", None)
    if session is None:
        if ".http" in type(exporter).__module__:
            _LOG.warning("compliance_log.ship cannot read this OTel version's answers")
        return

    def check(resp: Any, *_: Any, **__: Any) -> None:
        from google.protobuf import json_format
        from google.protobuf.message import DecodeError
        from opentelemetry.proto.collector.logs.v1.logs_service_pb2 import (
            ExportLogsServiceResponse,
        )

        answer = ExportLogsServiceResponse()
        try:
            if "json" in resp.headers.get("content-type", ""):
                json_format.Parse(resp.content, answer, ignore_unknown_fields=True)
            else:
                answer.ParseFromString(resp.content)
        except (DecodeError, json_format.ParseError):
            return  # not an OTLP answer: the status alone decides, as before
        if answer.partial_success.rejected_log_records > 0:
            why = answer.partial_success.error_message or "no reason given"
            on_problem(f"the collector rejected a record: {why}")
            resp.status_code = 422
            resp.reason = f"rejected: {why}"

    session.hooks["response"].append(check)
