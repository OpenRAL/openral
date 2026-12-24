"""The on-robot compliance log: append-only, hash-chained JSONL (issue #469).

Every ``ComplianceRecord`` the robot emits is also written here, so the machine keeps its own
evidence with no network: EU Machinery Regulation 2023/1230 Annex III §1.2.1(f) wants the
intervention / safety-software trace kept for five years, producible on a competent
authority's reasoned request. Layout::

    <root>/<writer>/<retention_class>/<YYYY-MM-DD>.jsonl       one line per record
    <root>/<writer>/<retention_class>/<YYYY-MM-DD>.quarantine  a torn tail found at open
    <root>/<writer>/<retention_class>/pruned                   retention has deleted segments
    <root>/<writer>/<retention_class>/head                     hash and day of the newest line
    <root>/<writer>/<retention_class>/lost_tail                heads the segments no longer hold
    <root>/ship.state                                          what the collector has
    <root>/hold                                                present → nothing is deleted

One ``<writer>`` per process that records (``recorder``, ``runtime``), so two processes never
fork one chain. Each line is ``{"prev_hash": <sha256 of the previous line>, "record": {...}}``;
the chain runs across days within a writer's class, so deleting, editing or reordering a line
breaks it (``verify``). Nothing follows the newest line, so ``head`` keeps its hash: without
it, dropping the newest lines would leave a chain that looks whole. No key is involved: someone
who can write to the directory can rewrite the log and ``head`` together. Only a copy kept
elsewhere (``ship``, or ``heads`` noted down) shows that.
The first line chains to ``GENESIS``.

What the writer, ``ship``, ``prunable`` / ``delete`` and ``verify`` hold in any order of events
(a torn write, a lost tail, a reboot, a wrong clock, a collector that is gone or refuses):

1. A record the collector has not accepted never counts as shipped, so ``prune`` never deletes
   it on a robot that ships its log. ``ship.state`` therefore keeps the hash of the last shipped
   line, not only a count: that line in its place proves, through ``prev_hash``, that the lines
   before it are the ones that were sent. In any doubt the segment is sent again (the receiver
   dedupes on ``record_id``). The one exception is a line no release can read: it is reported
   on every run and does not hold the others back. A record the collector refuses does not hold
   the newer ones back either, but it stays noted as not shipped, and ``prune`` keeps it.
2. Writing a record fails only when the disk does: not over a stray file, not over the clock.
3. Pruning removes the oldest segments of a chain and nothing else, never its newest line, and
   only when more than the host's word says they are past retention (see ``prunable``).
4. ``verify`` reports nothing after such a prune, and a damaged state file is one more problem in
   its list, never a crash.
5. Only a ``retention_delete`` record explains a segment that is gone: the ``pruned`` marker says
   that retention ran, not what it deleted. The record names the segment (``diff_ref``) and the
   hash of its last line (``before_digest``), which the first line still there must chain to.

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

import contextlib
import datetime as dt
import hashlib
import json
import os
import re
import tarfile
import threading
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from itertools import pairwise, zip_longest
from pathlib import Path
from typing import Annotated

import structlog
from openral_core import (
    RETENTION_FLOOR_DAYS,
    ComplianceRecord,
    InterventionRecord,
    RetentionClass,
)
from opentelemetry.sdk._logs import ReadableLogRecord
from opentelemetry.sdk._logs.export import LogRecordExporter, LogRecordExportResult
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    NonNegativeInt,
    StringConstraints,
    TypeAdapter,
    ValidationError,
)

from openral_observability.otlp import Answer, watch_answers

__all__ = [
    "COMPLIANCE_DIR_ENV",
    "GENESIS",
    "ComplianceLog",
    "default_compliance_dir",
    "delete",
    "export",
    "heads",
    "hold",
    "last_line_hash",
    "prunable",
    "records",
    "ship",
    "silent",
    "undelivered",
    "unshipped",
    "verify",
]

_LOG = structlog.get_logger(__name__)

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


_PRUNE_WRITER = "cli"
"""The writer whose trace holds the ``retention_delete`` records (``openral compliance prune``)."""

_CLOCK_JUMP_DAYS = 366
"""A gap in the log longer than this may be a wrong clock as well as a robot that was off."""

_SHIP_SAVE_EVERY = 100
"""``ship`` saves its state after the first record and then after this many, sent or refused: a
killed run re-sends at most so many."""

_MAX_REFUSALS = 10
"""How many refusals ``ship`` takes to find a record the collector accepts, or for the records an
earlier run noted as refused, before it stops trying."""


_Line = tuple[str, int, ComplianceRecord]
"""Segment (its key in ``ship.state``), index and record of one line."""


def _line_hash(line: bytes) -> str:
    return hashlib.sha256(line).hexdigest()


def _is_day(stem: str) -> bool:
    try:
        return dt.date.fromisoformat(stem).isoformat() == stem  # no other ISO spelling
    except ValueError:
        return False


def _segments(class_dir: Path) -> list[Path]:
    """The class's segments, oldest first; another ``*.jsonl`` someone left there is not one."""
    return sorted(p for p in class_dir.glob("*.jsonl") if _is_day(p.stem) and p.is_file())


def _lines(seg: Path, *, torn: bool = False) -> list[bytes]:
    """The lines of a segment; ``torn`` adds what follows the last newline.

    That rest is a write in progress or a torn tail, never a line of the chain.
    """
    *lines, rest = seg.read_bytes().split(b"\n")
    return [*lines, rest] if torn and rest else lines


def _record(line: bytes) -> ComplianceRecord | None:
    """The record of one line; ``None`` when it is not a compliance record line."""
    try:
        return _ADAPTER.validate_python(json.loads(line)["record"])
    except (ValueError, KeyError, TypeError):  # ValidationError is a ValueError
        return None


def _record_day(record: ComplianceRecord) -> dt.date:
    return dt.datetime.fromtimestamp(record.ts_ns / 1e9, tz=dt.UTC).date()


def last_line_hash(segment: str | Path) -> str | None:
    """Hash of a segment's last line, ``None`` when it has none.

    The ``before_digest`` of the ``retention_delete`` record for it: the next segment's first
    line carries the same hash as its ``prev_hash``, so ``verify`` sees that nothing else is gone.

    Example:
        >>> import tempfile
        >>> with tempfile.NamedTemporaryFile() as empty:
        ...     last_line_hash(empty.name) is None
        True
    """
    lines = _lines(Path(segment))
    return _line_hash(lines[-1]) if lines else None


def _read_head(class_dir: Path) -> tuple[str, str] | None:
    """``(hash, segment day)`` of the newest line; the day is empty in an older ``head``.

    ``None`` for a log from before ``head`` (or a torn ``head``).
    """
    try:
        text = (class_dir / "head").read_text("ascii")
    except (OSError, UnicodeDecodeError):
        return None
    noted = re.match(r"([0-9a-f]{64})(?: ([0-9-]{10}))?\n", text)
    return (noted[1], noted[2] or "") if noted else None


def _holds_line(class_dir: Path, head: str) -> bool:
    """Whether a line with this hash is in the class's segments (newest looked at first)."""
    return any(
        _line_hash(line) == head
        for seg in reversed(_segments(class_dir))
        for line in reversed(_lines(seg))
    )


def _tail_is_gone(class_dir: Path) -> str | None:
    """The recorded head when the segments no longer hold that line, else ``None``."""
    noted = _read_head(class_dir)
    if noted is None or _holds_line(class_dir, noted[0]):
        return None
    head, day = noted
    if not (class_dir / "pruned").exists() or any(_lines(seg) for seg in _segments(class_dir)):
        return head
    # An earlier release's retention could delete every line of a class.
    emptied = not day or _Deletions.read(class_dir.parent.parent).explain(class_dir, day)
    return None if emptied else head


def _write_head(class_dir: Path, head: str, day: str) -> None:
    """Note the newest line's hash. After the line: a stale ``head`` is still in the chain.

    Never raises: the record itself is already in the log, so the evidence is kept.
    """
    try:
        fd = os.open(class_dir / "head", os.O_WRONLY | os.O_CREAT, 0o640)
        try:
            os.pwrite(fd, f"{head} {day}\n".encode(), 0)  # always 76 bytes, overwritten in place
        finally:
            os.close(fd)
    except OSError as exc:
        _LOG.warning("compliance_log.head_write_failed", dir=str(class_dir), error=str(exc))


def _lost_tails(class_dir: Path) -> list[tuple[str, str]]:
    """``(head, day)`` of every loss noted in ``lost_tail``, still inside its retention.

    ``day`` is the newest segment when the loss was found. Once retention has deleted that
    segment, the lost lines would be gone by now too. A note without a day never passes.
    """
    try:
        text = (class_dir / "lost_tail").read_text("ascii", errors="replace")
    except FileNotFoundError:
        return []
    notes = [(head, day) for head, _, day in (n.partition(" ") for n in text.split("\n") if n)]
    if not (class_dir / "pruned").exists():
        return notes
    oldest = next((seg.stem for seg in _segments(class_dir)), "")
    return [(head, day) for head, day in notes if not (_is_day(day) and day < oldest)]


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
        self._clock_warned: set[RetentionClass] = set()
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

        A power cut can leave the newest segment without a complete line, and the ones before
        it too: the newest line is then in the first segment, going back, that has one.
        New lines move ``head`` on, so a tail found missing here is noted in ``lost_tail``.
        """
        segments = _segments(class_dir)
        if (gone := _tail_is_gone(class_dir)) is not None:
            _LOG.error("compliance_log.tail_missing", dir=str(class_dir), head=gone)
            day = segments[-1].stem if segments else ""
            with (class_dir / "lost_tail").open("a", encoding="ascii") as f:
                f.write(f"{gone} {day}".rstrip() + "\n")
                f.flush()
                os.fsync(f.fileno())  # before ``head``, the only other trace of the loss, goes
            (class_dir / "head").unlink()
        for seg in reversed(segments):
            data = seg.read_bytes()
            if data and not data.endswith(b"\n"):
                keep, _, torn = data.rpartition(b"\n")
                keep = keep + b"\n" if keep else b""
                quarantine = seg.with_suffix(".quarantine")
                with quarantine.open("ab") as f:  # an earlier torn tail of that day stays
                    f.write((b"\n" if f.tell() else b"") + torn)
                # Truncate in place: rewriting the file would put every durable line at risk
                # of a second power cut during recovery.
                os.truncate(seg, len(keep))
                data = keep
            if data:
                newest = _line_hash(data.split(b"\n")[-2])
                if _read_head(class_dir) == (newest, ""):  # an earlier release's, without the day
                    _write_head(class_dir, newest, seg.stem)
                return newest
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
        own_day = _record_day(record).isoformat()
        with self._lock:
            day = max(own_day, self._newest_day[cls])
            self._warn_on_clock_jump(cls, own_day, day)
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
            _write_head(path.parent, self._heads[cls], day)

    def _warn_on_clock_jump(self, cls: RetentionClass, own_day: str, day: str) -> None:
        """Say once per class that the host clock looks wrong: the segment's day is then too.

        Measured from the newest day of all classes: a robot may go years without a stop.
        """
        newest = max(self._newest_day.values())
        if cls in self._clock_warned or not newest:
            return
        apart = (dt.date.fromisoformat(own_day) - dt.date.fromisoformat(newest)).days
        if apart > _CLOCK_JUMP_DAYS or apart < -1:
            self._clock_warned.add(cls)
            _LOG.warning(
                "compliance_log.clock_jump",
                retention_class=cls.value,
                record_day=own_day,
                newest_segment=newest,
                written_to=day,
                hint="check the host clock (NTP)",
            )


def records(root: str | Path, cls: RetentionClass) -> Iterator[ComplianceRecord]:
    """Every record of a class, all writers, in file order (oldest segment first per writer).

    A line that is not a record is skipped with a warning; ``verify`` reports it.
    """
    for c, class_dir in _class_dirs(Path(root)):
        if c is cls:
            for seg in _segments(class_dir):
                for n, line in enumerate(_lines(seg), 1):
                    if (record := _record(line)) is None:
                        _LOG.warning("compliance_log.not_a_record", segment=str(seg), line=n)
                    else:
                        yield record


@dataclass(frozen=True)
class _Deletions:
    """What the ``retention_delete`` records say was deleted.

    Attributes:
        segments: Per ``<writer>/<class>``: the day of each deleted segment, and the hash of its
            last line (``None``: an earlier release recorded it, or it had no line).
        since: Retention has deleted the ``cli`` writer's trace records of the days before this
            one, and with them maybe the record of a deletion. Empty when it deleted none.
    """

    segments: dict[str, dict[str, str | None]]
    since: str

    @classmethod
    def read(cls, root: Path) -> _Deletions:
        trace = RetentionClass.MR_TRACE_5Y
        segments: dict[str, dict[str, str | None]] = {}
        for r in records(root, trace):
            if (
                isinstance(r, InterventionRecord)
                and r.intervention_kind == "retention_delete"
                and r.diff_ref
            ):
                gone = Path(r.diff_ref)
                segments.setdefault(str(gone.parent), {})[gone.stem] = r.before_digest
        recorder = root / _PRUNE_WRITER / trace.value
        if not (recorder / "pruned").exists():
            return cls(segments, "")
        return cls(segments, next((seg.stem for seg in _segments(recorder)), "9999-12-31"))

    def of(self, class_dir: Path) -> dict[str, str | None]:
        """The recorded deletions of one class directory."""
        return self.segments.get(f"{class_dir.parent.name}/{class_dir.name}", {})

    def explain(self, class_dir: Path, day: str) -> bool:
        """Whether retention deleted the segment of ``day``, as far as the records still tell."""
        if day in self.of(class_dir):
            return True
        classes = {cls.value for cls in RetentionClass}
        if not self.since or class_dir.name not in classes or not _is_day(day):
            return False  # nothing we could have deleted
        # Its deletion was recorded once it was past the floor, so a record from before
        # ``since`` can only be about a segment that much older.
        floor = _keep_days(RetentionClass(class_dir.name), None)
        since, segment = dt.date.fromisoformat(self.since), dt.date.fromisoformat(day)
        return (since - segment).days > floor

    def unexplained(self, class_dir: Path, first_link: str) -> bool:
        """Whether more is gone before the first line left, whose ``prev_hash`` this is.

        Not known (so ``False``) when the newest deletion was recorded without a hash.
        """
        gone = self.of(class_dir)
        if first_link == GENESIS or not gone or gone[max(gone)] is None:
            return False
        return first_link not in gone.values()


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
        count, newest = 0, b""
        for seg in _segments(class_dir):
            if lines := _lines(seg):
                count, newest = count + len(lines), lines[-1]
        if count:
            out[str(class_dir.relative_to(root))] = (count, _line_hash(newest))
    return out


def verify(root: str | Path, *, partial: bool = False) -> list[str]:
    """Walk every chain; one message per problem, empty when the log is intact.

    Reports a broken ``prev_hash`` link (an edited, deleted or reordered line), a line that
    is not a compliance record, a quarantined torn tail, newest lines that ``head`` or
    ``ship.state`` knew and the segments no longer hold, a ``ship.state`` that cannot be read,
    a segment that is gone without a ``retention_delete`` record, records in a ``*.jsonl`` file
    whose name is not a day (0.4.0 could write them there), a folder or dead link of that name,
    and — unless retention has
    pruned something, which removes records by design — a ``seq`` gap within a ``stream_id``.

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
    deletions = _Deletions.read(root)
    for _, class_dir in _class_dirs(root):
        class_pruned = (class_dir / "pruned").exists()
        pruned |= class_pruned
        first = class_pruned and not partial  # the next line is the first one retention left
        prev = None if partial or class_pruned else GENESIS
        for seg in _segments(class_dir):
            if seg.with_suffix(".quarantine").exists():
                problems.append(f"{seg}: a torn tail was quarantined at open")
            for n, line in enumerate(_lines(seg, torn=True), 1):
                where = f"{seg}:{n}"
                try:
                    entry = json.loads(line)
                    record = _ADAPTER.validate_python(entry["record"])
                    link = entry["prev_hash"]
                except (ValueError, KeyError, TypeError, ValidationError):
                    problems.append(f"{where}: not a compliance record line")
                    prev, first = _line_hash(line), False
                    continue
                if first and deletions.unexplained(class_dir, link):
                    problems.append(
                        f"{class_dir}: segment(s) before {seg.name} are missing, and no "
                        "retention_delete record names them"
                    )
                first = False
                if prev is not None and link != prev:
                    problems.append(f"{where}: chain broken (prev_hash does not match)")
                prev = _line_hash(line)
                if record.stream_id is not None:
                    seqs.setdefault(record.stream_id, set()).add(record.seq)
    if not pruned and not partial:
        problems += _seq_gaps(seqs)
    if not partial:
        problems += _missing_tails(root, deletions) + _unrecorded_pruning(root, deletions)
        problems += _misplaced(root)
    return problems


def _seq_gaps(seqs: dict[str, set[int]]) -> list[str]:
    """One message per stream whose ``seq`` does not run from 0 without a hole."""
    problems = []
    for stream, seen in seqs.items():
        gap: list[int] = []
        expected = 0
        for seq in sorted(seen):
            gap += range(expected, min(seq, expected + 5))  # a damaged seq can be huge
            expected = seq + 1
        if gap:
            problems.append(f"stream {stream[:8]}: seq {gap[:5]} missing")
    return problems


def _missing_tails(root: Path, deletions: _Deletions) -> list[str]:
    """Newest lines that were written, or shipped, and are not in the segments any more."""
    problems = []
    for _, class_dir in _class_dirs(root):
        noted = [head for head, _ in _lost_tails(class_dir)]
        if (gone := _tail_is_gone(class_dir)) is not None:
            noted.append(gone)
        problems += [
            f"{class_dir}: the newest line(s), up to {head[:16]}, are missing (deleted, or "
            "lost in a power cut)"
            for head in noted
        ]
    state = _ship_state(root)
    if state is None:
        problems.append(
            f"{root / 'ship.state'}: cannot be read, so what was shipped is not known "
            "(the next `ship` sends every record again and rewrites it)"
        )
        return problems
    for key in state.segments():
        seg = root / key
        if not seg.is_file():
            if not deletions.explain(seg.parent, seg.stem):
                problems.append(f"{seg}: shipped before, now missing")
            continue
        if noticed := state.lost.get(key):
            problems.append(f"{seg}: {noticed} shipped line(s) are missing")
        if gone_now := state.missing(key, _lines(seg)):
            problems.append(
                f"{seg}: {state.count(key)} line(s) were shipped, {gone_now} or more of them "
                "are missing"
            )
    return problems


def _misplaced(root: Path) -> list[str]:
    """What is named ``*.jsonl`` and is no segment, except a file with no records of its own.

    0.4.0 took any ``*.jsonl`` for a segment, and wrote its records to the one sorted last.
    """
    problems = []
    for _, class_dir in _class_dirs(root):
        for other in sorted({*class_dir.glob("*.jsonl")} - {*_segments(class_dir)}):
            if not other.is_file():
                problems.append(f"{other}: not a file (a folder, or a link to nothing)")
                continue
            held = {line for seg in _segments(class_dir) for line in _lines(seg)}
            if found := sum(
                _record(line) is not None and line not in held for line in _lines(other)
            ):
                problems.append(
                    f"{other}: {found} record(s) in a file whose name is not a day, so they are "
                    "not checked, shipped, exported or pruned"
                )
    return problems


def _unrecorded_pruning(root: Path, deletions: _Deletions) -> list[str]:
    """``pruned`` markers with no ``retention_delete`` record behind them."""
    marked = [d for _, d in _class_dirs(root) if (d / "pruned").exists()]
    if deletions.since:
        return []  # the deletion records themselves may have passed retention
    return [
        f"{d}: marked as pruned, but no retention_delete record names it"
        for d in marked
        if not deletions.of(d)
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

    ``keep_days`` may extend a class's floor (``RETENTION_FLOOR_DAYS``), never shorten it.

    A segment's own day proves little: a host that boots with a wrong clock (no RTC, before
    NTP) dates fresh records years back, and stamps the file's mtime from the same clock. Its
    records are older than the segment that follows, though, so a segment's retention starts at
    the day of the next one. That day may come from the wrong clock too, so where the
    class's days, up to ``today``, leap by more than ``_CLOCK_JUMP_DAYS``, everything before the
    leap counts from the day after it. A robot that was really silent for so long keeps those
    segments longer than it must. In a class whose newest record is that old, the leap is up to
    ``today`` itself: nothing of it goes until it gets a new record (``silent`` names it).

    A segment dated after ``today`` comes from a clock that was ahead, and every later record of
    its class is in it. It counts from the first of its records dated between the segments
    before it and ``today`` (after the last leap between those), or from ``today``, so it never
    holds the older ones back.

    The segment with the class's newest line always stays, and only the oldest segments go,
    never one from the middle of the chain.
    """
    root = Path(root)
    if (root / "hold").exists():
        return []
    return [
        seg
        for cls, class_dir in _class_dirs(root)
        for seg in _past_retention(class_dir, today, _keep_days(cls, keep_days))[0]
    ]


def silent(
    root: str | Path, today: dt.date, keep_days: dict[RetentionClass, int] | None = None
) -> dict[Path, dt.date]:
    """Class directories ``prunable`` leaves alone only because they are silent, and since when.

    Their newest record is more than ``_CLOCK_JUMP_DAYS`` old, so a wrong clock and a robot that
    had nothing to record look the same. Nothing of them goes until a new record is written.

    Example:
        >>> import tempfile
        >>> silent(tempfile.mkdtemp(), dt.date(2026, 1, 1))
        {}
    """
    root = Path(root)
    if (root / "hold").exists():
        return {}
    found = (
        (class_dir, _past_retention(class_dir, today, _keep_days(cls, keep_days))[1])
        for cls, class_dir in _class_dirs(root)
    )
    return {class_dir: since for class_dir, since in found if since is not None}


def _keep_days(cls: RetentionClass, keep_days: dict[RetentionClass, int] | None) -> int:
    return max(RETENTION_FLOOR_DAYS[cls] or RAW_TELEMETRY_DAYS, (keep_days or {}).get(cls, 0))


def _past_retention(
    class_dir: Path, today: dt.date, days: int
) -> tuple[list[Path], dt.date | None]:
    """The segments ``prunable`` returns for one class, and the day ``silent`` gives for it."""
    segments = _segments(class_dir)
    newest = next((seg for seg in reversed(segments) if _lines(seg)), None)
    if newest is None:
        return [], None

    def go(ends: list[dt.date]) -> list[Path]:
        out: list[Path] = []
        for seg, end in zip(segments, ends, strict=True):
            written = dt.datetime.fromtimestamp(seg.stat().st_mtime, tz=dt.UTC).date()
            last = max(end, written) if written <= today else end  # a clock ahead says nothing
            if seg == newest or (today - last).days <= days:
                break
            out.append(seg)
        return out

    started, newest_record = _days(segments, today)
    if (today - newest_record).days <= _CLOCK_JUMP_DAYS:
        return go(_ends(started)), None
    return [], newest_record if go(_ends(started)) else None


def _days(segments: list[Path], today: dt.date) -> tuple[list[dt.date], dt.date]:
    """The day each segment was started, and the day of the newest record.

    The records after the one with the wrong date went into the same segment, so in a segment
    dated after ``today`` the first record with a possible date tells when it was started, or
    the one after the last leap between such dates.
    Without one it is no younger than the next segment.
    """
    named = [dt.date.fromisoformat(seg.stem) for seg in segments]
    past = [day for day in named if day <= today]
    oldest = max(past, default=dt.date.min)
    ahead: list[dt.date] = []
    after = newest = None
    for seg in reversed(segments[len(past) :]):
        dates = [_record_day(record) for line in _lines(seg) if (record := _record(line))]
        possible = [day for day in dates if oldest <= day <= today]
        if possible:
            # Its first date may be from a clock behind: then it counts from the last leap.
            leaps = [b for a, b in pairwise(possible) if (b - a).days > _CLOCK_JUMP_DAYS]
            after, newest = [possible[0], *leaps][-1], newest or possible[-1]
        ahead.append(after or today)
    return [*past, *reversed(ahead)], newest or max(past, default=today)


def _ends(started: list[dt.date]) -> list[dt.date]:
    """When each segment was surely finished: the day of the next, or after the last leap."""
    ends: list[dt.date] = []
    after, leap = started[-1], None
    for day in reversed(started):
        if leap is None and (after - day).days > _CLOCK_JUMP_DAYS:
            leap = after
        ends.append(leap or after)
        after = day
    return ends[::-1]


def delete(segments: list[Path]) -> None:
    """Delete segments ``prunable`` returned, marking their classes as pruned for ``verify``.

    Callers record each deletion first, in the log of the writer ``cli``, as an
    ``InterventionRecord(intervention_kind="retention_delete")`` with the segment's path under
    the root as ``diff_ref`` and its ``last_line_hash`` as ``before_digest`` (``openral
    compliance prune`` does). ``verify`` reports a segment that is gone without one. Records no
    collector has are deleted too, with a ``compliance_log.undelivered_deleted`` warning that
    counts them.
    """
    for root in dict.fromkeys(seg.parents[2] for seg in segments):
        if lost := undelivered(root, [seg for seg in segments if seg.parents[2] == root]):
            _LOG.warning("compliance_log.undelivered_deleted", root=str(root), records=lost)
    for class_dir in dict.fromkeys(seg.parent for seg in segments):
        # A power cut can leave ``head`` on an older line; it must not go with that line.
        if (noted := _read_head(class_dir)) is None:
            continue
        doomed = [seg for seg in segments if seg.parent == class_dir]
        kept = [seg for seg in _segments(class_dir) if seg not in segments]
        newest = next(((seg, h) for seg in reversed(kept) if (h := last_line_hash(seg))), None)
        if newest and noted[0] in (_line_hash(ln) for seg in doomed for ln in _lines(seg)):
            _write_head(class_dir, newest[1], newest[0].stem)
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


class _ShipState(BaseModel):
    """``<root>/ship.state``: what the collector has, by segment (its path under the root).

    Top-level keys are segments, each with the number of its first lines that are done: the
    collector accepted them, or ``ship`` went past them (``skipped``, ``refused``).

    Attributes:
        last: Hash of the last done line of each segment. Written once a collector has accepted
            a record. 0.4.0 kept only the counts, which prove nothing: those segments are sent
            once more.
        skipped: Indexes of done lines that could not be read; tried again on every run.
        refused: ``(segment, index)`` of the done lines the collector refused while it took
            others. Not shipped: a few are tried again on every run, the first of the list first.
        lost: How many shipped lines each segment has been found to miss.
    """

    model_config = ConfigDict(extra="allow", strict=True)
    __pydantic_extra__: dict[str, NonNegativeInt] = Field(init=False)

    last: dict[str, Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")]] | None = None
    skipped: dict[str, list[NonNegativeInt]] = {}
    refused: list[tuple[str, NonNegativeInt]] = []
    lost: dict[str, NonNegativeInt] = {}

    @property
    def ships(self) -> bool:
        """Whether a collector has ever accepted a record of this log."""
        return self.last is not None or any(
            count > len(self.skipped.get(key, [])) for key, count in self.__pydantic_extra__.items()
        )

    def segments(self) -> list[str]:
        """Every segment the state knows."""
        return sorted(k for k in {*self.__pydantic_extra__, *self.lost} if _is_day(Path(k).stem))

    def count(self, key: str) -> int:
        """How many lines of the segment were done when the state was saved."""
        return self.__pydantic_extra__.get(key, 0)

    def done(self, key: str, lines: list[bytes]) -> int:
        """How many of the segment's ``lines`` are done; 0 when that is not certain.

        A power cut can take shipped lines, and new records can take their place before
        ``ship`` runs again, so a count alone proves nothing. The last done line in its place
        does: its hash covers, through ``prev_hash``, every line before it.
        """
        count = self.count(key)
        if not 0 < count <= len(lines):
            return 0
        return count if _line_hash(lines[count - 1]) == (self.last or {}).get(key) else 0

    def missing(self, key: str, lines: list[bytes]) -> int:
        """At least how many shipped lines ``lines`` no longer holds."""
        count, last = self.count(key), (self.last or {}).get(key)
        if count <= len(lines) and (
            last is None
            or not count
            or _line_hash(lines[count - 1]) == last
            or any(_line_hash(line) == last for line in lines)
        ):
            return 0
        return max(count - len(lines), 1)

    def pass_line(self, key: str, n: int, line: bytes) -> None:
        """Line ``n`` (from 0), the first one not done or a ``skipped`` one, is done now."""
        if n < self.count(key):
            self.skipped[key].remove(n)
            return
        self.__pydantic_extra__[key] = n + 1
        if self.last is None:
            self.last = {}
        self.last[key] = _line_hash(line)

    def forget(self, key: str) -> None:
        """Start the segment again from its first line."""
        self.__pydantic_extra__.pop(key, None)
        (self.last or {}).pop(key, None)
        self.skipped.pop(key, None)
        self.refused = [line for line in self.refused if line[0] != key]


def _ship_state(root: Path) -> _ShipState | None:
    """The saved state, empty when nothing was shipped yet; ``None`` when it cannot be read."""
    try:
        return _ShipState.model_validate_json((root / "ship.state").read_bytes())
    except FileNotFoundError:
        return _ShipState()
    except (OSError, ValidationError):
        return None


def _forget_deleted(root: Path, state: _ShipState) -> None:
    """Drop the segments retention deleted; one that is gone without a record stays known."""
    gone = [seg for key in state.segments() if not (seg := root / key).is_file()]
    if not gone:
        return
    deletions = _Deletions.read(root)
    for seg in gone:
        if deletions.explain(seg.parent, seg.stem):
            key = str(seg.relative_to(root))
            state.forget(key)
            state.lost.pop(key, None)


def _save_ship_state(root: Path, state: _ShipState) -> None:
    """Replace ``ship.state`` whole: after a power cut there is the old one or the new one."""
    state.last = state.last or {}  # even empty, it says that this log is shipped
    state.skipped = {key: lines for key, lines in state.skipped.items() if lines}
    tmp = root / f"ship.{os.getpid()}.tmp"  # two overlapping runs never write into one file
    try:
        with tmp.open("w") as f:
            f.write(state.model_dump_json(exclude_defaults=True))
            f.flush()
            os.fsync(f.fileno())
        tmp.replace(root / "ship.state")
    finally:
        tmp.unlink(missing_ok=True)


def unshipped(root: str | Path, segments: list[Path]) -> list[Path]:
    """The ``segments`` to keep because ``ship`` has not delivered all their records.

    Later segments of the same chain are kept with them, so a prune never leaves a hole. Empty
    when no collector ever accepted a record of this log: it is then kept on this machine only.
    All of them when ``ship.state`` cannot be read. Lines ``ship`` could not read do not count;
    it has passed them already.

    Example:
        >>> import tempfile
        >>> unshipped(tempfile.mkdtemp(), [])
        []
    """
    root = Path(root)
    state = _ship_state(root)
    if state is None:
        return list(segments)
    if not state.ships:
        return []
    kept: list[Path] = []
    refused = {key for key, _ in state.refused}
    for seg in sorted(segments):
        key, lines = str(seg.relative_to(root)), _lines(seg)
        if (
            any(k.parent == seg.parent for k in kept)
            or key in refused
            or state.done(key, lines) < len(lines)
        ):
            kept.append(seg)
    return kept


def undelivered(root: str | Path, segments: list[Path]) -> int:
    """How many lines of ``segments`` no collector is known to have: this log is their only copy.

    Unlike ``unshipped``, also for a log no collector ever accepted a record of, and with the
    lines ``ship`` could not read.

    Example:
        >>> import tempfile
        >>> undelivered(tempfile.mkdtemp(), [])
        0
    """
    root = Path(root)
    state = _ship_state(root) or _ShipState()
    missed = 0
    for seg in segments:
        key, lines = str(seg.relative_to(root)), _lines(seg)
        done = state.done(key, lines)
        passed = state.skipped.get(key, []) + [n for name, n in state.refused if name == key]
        missed += len(lines) - done + sum(n < done for n in passed)
    return missed


def ship(
    root: str | Path,
    exporter: LogRecordExporter,
    *,
    resource_attributes: dict[str, str],
    on_problem: Callable[[str], None] | None = None,
) -> int:
    """Send every not-yet-shipped record to ``exporter``; return how many went.

    Resumes from ``<root>/ship.state`` and advances it only after the collector accepted each
    record (``otlp.watch_answers`` decides, for an OTLP exporter), so an outage costs nothing:
    the next run picks up where this one stopped. The state is saved every
    ``_SHIP_SAVE_EVERY`` records, so a killed run re-sends at most that many; the receiving side
    dedupes on ``record_id``.

    Raises nothing for an unreachable collector; it returns what it managed to send. Everything
    else is a problem, told to ``on_problem`` (logged without one):

    * A record the collector refused, with its segment, line and ``record_id``. It is not
      shipped. If the collector then takes another one (the newest ones are tried), the refusal
      was about that record alone: it is noted in ``ship.state`` and the rest goes on.
      Later runs try such records again, after the new ones and without naming them (one line
      for all if the collector takes nothing in that run). If it takes none (an expired token, a
      wrong path), the run stops there and the next one starts there.
    * A line that is not a record this version can read. It never holds back the ones after it:
      it is skipped, tried again and named on every run (a newer release may read it).
    * Shipped lines that are gone from a segment. Told once, by the run that finds it (``verify``
      goes on reporting it); what the segment holds now is sent again from its first line.
    * A ``ship.state`` that cannot be read: every record is sent again.

    A ``ship.state`` of 0.4.0 has counts without hashes: every record is sent once more, which is
    logged and no problem.
    """
    root = Path(root)

    def problem(text: str) -> None:
        if on_problem is not None:
            on_problem(text)
        else:
            _LOG.warning("compliance_log.ship", problem=text)

    sent = 0
    saved = _ship_state(root)
    if saved is None:
        problem(f"{root / 'ship.state'}: cannot be read; every record is sent again")
    state = saved or _ShipState()
    _forget_deleted(root, state)
    ships = state.ships  # until then nothing is saved: a log nobody took is not a shipped log
    refused_before = len(state.refused)
    took: _Line | None = None  # the last record it accepted
    ahead: _Line | None = None  # the newer one that went before its turn
    in_a_row = passed = 0  # refusals; records done
    sender = _Sender(exporter, resource_attributes)
    try:
        for key, n, line, record in _to_send(root, state, problem):
            why = None if ahead and ahead[:2] == (key, n) else sender.refusal(record)
            if why == "":
                return sent
            if why:
                problem(f"{root / key}:{n + 1}: record {record.record_id} not shipped: {why}")
                in_a_row += 1
                first = took is None
                took = _takes(root, state, sender, took, in_a_row, but=(key, n))
                if took is None:
                    return sent
                ahead = took if first else ahead
                state.refused.append((key, n))  # first: an interrupted run must not lose it
            else:
                took, in_a_row = (key, n, record), 0
                sent += 1
            state.pass_line(key, n, line)
            ships = True
            if passed % _SHIP_SAVE_EVERY == 0:
                with contextlib.suppress(OSError):  # a full disk: the last save raises
                    _save_ship_state(root, state)
            passed += 1
        retried, why = _retry_refused(root, state, sender, refused_before)
        sent += retried
        if why and not sent:
            problem(f"{len(state.refused)} record(s) refused before are still not shipped: {why}")
    finally:
        if ships:
            _save_ship_state(root, state)
        sender.close()
    return sent


def _to_send(
    root: Path, state: _ShipState, problem: Callable[[str], None]
) -> Iterator[tuple[str, int, bytes, ComplianceRecord]]:
    """Segment, index, line and record of all that is not done, oldest first in each chain.

    An unreadable line is named and passed here.
    """
    for seg in [seg for _, class_dir in _class_dirs(root) for seg in _segments(class_dir)]:
        key = str(seg.relative_to(root))
        lines = _lines(seg)
        done = _resume(state, key, seg, lines, problem)
        again = [n for n in state.skipped.get(key, []) if n < done]
        for n in [*again, *range(done, len(lines))]:
            if (record := _record(lines[n])) is not None:
                yield key, n, lines[n], record
                continue
            problem(f"{seg}:{n + 1}: not a compliance record line, not shipped")
            if n >= done:
                state.skipped.setdefault(key, []).append(n)
                state.pass_line(key, n, lines[n])


def _resume(
    state: _ShipState, key: str, seg: Path, lines: list[bytes], problem: Callable[[str], None]
) -> int:
    """The first line of ``seg`` to send, with ``state`` made to agree."""
    if gone := state.missing(key, lines):
        problem(
            f"{seg}: {state.count(key)} line(s) were shipped, {gone} or more of them are missing; "
            "the rest is sent again"
        )
        state.lost[key] = state.lost.get(key, 0) + gone
    done = state.done(key, lines)
    if not done:
        if state.count(key) and key not in (state.last or {}):
            _LOG.info(
                "compliance_log.ship_state_without_hashes", segment=str(seg), again=len(lines)
            )
        state.forget(key)
    return done


def _takes(
    root: Path,
    state: _ShipState,
    sender: _Sender,
    took: _Line | None,
    in_a_row: int,
    *,
    but: tuple[str, int],
) -> _Line | None:
    """A record the collector takes although it refused ``but``; ``None`` if it refuses all.

    After more refusals in a row (a token can expire), it is asked once more to take the last one
    it ``took``: at the second, the fourth, the eighth, ... so a long row costs few requests.
    """
    if took is None:
        return _send_newest(root, state, sender, but=but)
    if in_a_row > 1 and in_a_row.bit_count() == 1 and sender.refusal(took[2]) is not None:
        return None
    return took


def _send_newest(
    root: Path, state: _ShipState, sender: _Sender, *, but: tuple[str, int]
) -> _Line | None:
    """Send the newest records of the chains until the collector takes one; return which.

    ``but`` was just refused: does the collector refuse that record, or everything? The newest one
    of every chain is tried, then older ones, until ``_MAX_REFUSALS`` were refused too.
    """
    refusals = 0
    for row in zip_longest(*(_undone(root, d, state) for _, d in _class_dirs(root))):
        for key, n, record in filter(None, row):
            if (key, n) == but:
                continue
            if (why := sender.refusal(record)) is None:
                return key, n, record
            if not why:
                return None  # nobody is there any more
            refusals += 1
        if refusals >= _MAX_REFUSALS:
            break
    return None


def _undone(root: Path, class_dir: Path, state: _ShipState) -> Iterator[_Line]:
    """Segment, index and record of the lines of one chain that are not done, newest first."""
    for seg in reversed(_segments(class_dir)):
        key, lines = str(seg.relative_to(root)), _lines(seg)
        for n in reversed(range(state.done(key, lines), len(lines))):
            if (record := _record(lines[n])) is not None:
                yield key, n, record


def _retry_refused(
    root: Path, state: _ShipState, sender: _Sender, count: int
) -> tuple[int, str | None]:
    """Try the first ``count`` refused records again, up to ``_MAX_REFUSALS`` refusals.

    Returns how many went, and the last refusal (``""``: nobody was there).
    """
    sent = refusals = 0
    why: str | None = None
    key, lines = "", list[bytes]()
    for _ in range(min(count, len(state.refused))):
        line = state.refused[0]  # stays in the list until the collector has it
        if line[0] != key:
            key = line[0]
            lines = _lines(root / key) if (root / key).is_file() else []
        record = _record(lines[line[1]]) if line[1] < len(lines) else None
        if record is not None and (why := sender.refusal(record)) is None:
            del state.refused[0]
            sent += 1
            if sent % _SHIP_SAVE_EVERY == 0:
                with contextlib.suppress(OSError):  # a full disk: the last save in ship raises
                    _save_ship_state(root, state)
            continue
        state.refused = [*state.refused[1:], line]  # the others get their turn on the next run
        refusals += 1
        if refusals == _MAX_REFUSALS or why == "":
            break
    if state.refused:
        _LOG.info("compliance_log.refused_records", records=len(state.refused))
    return sent, why


class _Sender:
    """Sends one record at a time and says what became of it."""

    def __init__(self, exporter: LogRecordExporter, resource_attributes: dict[str, str]) -> None:
        from opentelemetry.sdk._logs import LoggerProvider
        from opentelemetry.sdk._logs.export import SimpleLogRecordProcessor
        from opentelemetry.sdk.resources import Resource

        self._results = _Results(exporter)
        self._answers: list[Answer] = []
        self._is_otlp = watch_answers(exporter, self._answers.append)
        self._provider = LoggerProvider(resource=Resource.create(resource_attributes))
        self._provider.add_log_record_processor(SimpleLogRecordProcessor(self._results))
        self._logger = self._provider.get_logger("openral.compliance")

    def refusal(self, record: ComplianceRecord) -> str | None:
        """Send ``record``: ``None`` if accepted, else why not (``""``: nobody was there)."""
        from openral_observability.compliance import send_record

        self._results.last = None
        self._answers.clear()
        send_record(self._logger, record)
        success = self._results.last is LogRecordExportResult.SUCCESS
        if not self._is_otlp:
            return None if success else ""
        if not self._answers:
            return "this OpenTelemetry version hides the collector's answer" if success else ""
        answer = self._answers[-1]
        if success and answer.accepted:
            return None
        return "" if answer.try_later else answer.why or "the export failed"

    def close(self) -> None:
        self._provider.shutdown()


class _Results(LogRecordExporter):
    """Passes each batch to ``exporter`` and keeps the result, which the processor drops."""

    def __init__(self, exporter: LogRecordExporter) -> None:
        self._exporter = exporter
        self.last: LogRecordExportResult | None = None  # None: it raised (the processor swallows)

    def export(self, batch: Sequence[ReadableLogRecord]) -> LogRecordExportResult:
        self.last = self._exporter.export(batch)
        return self.last

    # Abstract since a later OTel SDK (1.45.3 has it, 1.41.1 does not).
    def force_flush(self, timeout_millis: int = 30_000) -> bool:
        return True  # nothing is buffered here

    def shutdown(self) -> None:
        self._exporter.shutdown()  # type: ignore[no-untyped-call]  # reason: OTel SDK leaves it unannotated
