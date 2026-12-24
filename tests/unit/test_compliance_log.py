"""The on-robot compliance log (issue #469): chain, tamper evidence, retention, ship, CLI.

Run with:
    uv run pytest tests/unit/test_compliance_log.py -v
"""

from __future__ import annotations

import contextlib
import datetime as dt
import hashlib
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import tarfile
import time
from pathlib import Path
from types import FrameType
from typing import Any

import grpc  # type: ignore[import-untyped,unused-ignore]  # reason: grpcio ships no types
import pytest
import requests  # type: ignore[import-untyped,unused-ignore]  # reason: typed since 2.34 only
from google.rpc import status_pb2  # type: ignore[import-untyped,unused-ignore]  # reason: untyped
from openral_cli.main import app
from openral_core import (
    Actor,
    InterventionRecord,
    RetentionClass,
    ROSRuntimeError,
    SafetyStopRecord,
    SessionRecord,
    SoftwareInventoryRecord,
)
from openral_observability import compliance_log
from openral_observability.compliance import ComplianceEmitter, software_inventory
from openral_observability.compliance_log import (
    ComplianceLog,
    delete,
    export,
    heads,
    hold,
    prunable,
    records,
    ship,
    silent,
    undelivered,
    unshipped,
    verify,
)
from openral_observability.otlp import Answer, watch_answers
from opentelemetry.exporter.otlp.proto.http._log_exporter import OTLPLogExporter
from opentelemetry.sdk._logs import LoggerProvider
from opentelemetry.sdk._logs.export import (
    InMemoryLogRecordExporter,
    SimpleLogRecordProcessor,
)
from structlog.testing import capture_logs
from typer.testing import CliRunner

from tests.unit.fakes.fake_otlp_exporter import (
    AnsweringPlane,
    FlakyCollector,
    GrpcPlane,
    PickyCollector,
    RejectingPlane,
    UnreachableCollector,
)

_DAY = 86_400 * 10**9


def _emitter(
    root: Path, writer: str = "recorder"
) -> tuple[ComplianceEmitter, InMemoryLogRecordExporter]:
    exporter = InMemoryLogRecordExporter()  # type: ignore[no-untyped-call]  # reason: OTel SDK leaves __init__ unannotated
    provider = LoggerProvider()
    provider.add_log_record_processor(SimpleLogRecordProcessor(exporter))
    log = ComplianceLog(root, writer=writer)
    return ComplianceEmitter(clock_source="ntp", logger_provider=provider, log=log), exporter


def _fill(root: Path) -> ComplianceEmitter:
    """A session, two stops over two days, a reset: three classes, one stream."""
    emitter, _ = _emitter(root)
    t0 = 1_761_700_000 * 10**9
    emitter.emit(SessionRecord, ts_ns=t0, start_ts_ns=t0, run_mode="hardware")
    emitter.emit(SafetyStopRecord, ts_ns=t0 + 1, trigger_source="kernel", latched=True)
    emitter.emit(SafetyStopRecord, ts_ns=t0 + _DAY, trigger_source="human", latched=True)
    emitter.emit(
        InterventionRecord,
        ts_ns=t0 + _DAY + 1,
        intervention_kind="estop_reset",
        actor=Actor(channel_label="pendant"),
        channel="pendant",
        legitimate=None,
    )
    return emitter


def _segment(root: Path, cls: RetentionClass) -> Path:
    return sorted((root / "recorder" / cls.value).glob("*.jsonl"))[0]


def test_an_intact_log_verifies_and_reads_back(tmp_path: Path) -> None:
    _fill(tmp_path)
    assert verify(tmp_path) == []
    stops = list(records(tmp_path, RetentionClass.MR_SAFETY_DECISION_1Y))
    assert [s.trigger_source for s in stops] == ["kernel", "human"]  # type: ignore[union-attr]
    assert len(list((tmp_path / "recorder" / "mr_safety_decision_1y").glob("*.jsonl"))) == 2


def test_an_edited_line_breaks_the_chain(tmp_path: Path) -> None:
    _fill(tmp_path)
    seg = _segment(tmp_path, RetentionClass.MR_SAFETY_DECISION_1Y)
    seg.write_bytes(seg.read_bytes().replace(b'"kernel"', b'"human"'))
    problems = verify(tmp_path)
    assert any("chain broken" in p for p in problems), problems


def test_a_deleted_line_shows_as_a_broken_chain_and_a_seq_gap(tmp_path: Path) -> None:
    _fill(tmp_path)
    seg = _segment(tmp_path, RetentionClass.MR_SAFETY_DECISION_1Y)
    seg.write_bytes(b"")  # the first day's stop is gone
    problems = verify(tmp_path)
    assert any("chain broken" in p for p in problems), problems
    assert any("seq [1] missing" in p for p in problems), problems


def test_a_torn_tail_is_quarantined_and_the_chain_continues(tmp_path: Path) -> None:
    _fill(tmp_path)
    seg = sorted((tmp_path / "recorder" / "mr_trace_5y").glob("*.jsonl"))[-1]
    with seg.open("ab") as f:
        f.write(b'{"prev_hash": "abc", "rec')  # power cut mid-write
    emitter, _ = _emitter(tmp_path)  # reopen
    emitter.emit(
        InterventionRecord,
        ts_ns=1_761_700_000 * 10**9 + _DAY + 2,
        intervention_kind="config_change",
        actor=Actor(channel_label="dashboard"),
        channel="dashboard",
        legitimate=True,
    )
    assert seg.with_suffix(".quarantine").read_bytes() == b'{"prev_hash": "abc", "rec'
    problems = verify(tmp_path)
    assert [p for p in problems if "chain broken" in p] == []
    assert any("quarantined" in p for p in problems)


def test_two_writers_keep_separate_chains(tmp_path: Path) -> None:
    _fill(tmp_path)
    runtime, _ = _emitter(tmp_path, writer="runtime")
    runtime.emit(SafetyStopRecord, trigger_source="supervisor", latched=False)
    assert verify(tmp_path) == []
    with pytest.raises(ValueError, match="writer"):
        ComplianceLog(tmp_path, writer="../escape")


def test_retention_keeps_floors_and_holds(tmp_path: Path) -> None:
    emitter = _fill(tmp_path)
    t1 = (
        1_761_700_000 * 10**9 + _DAY
    )  # the class's newest line stays, so the first day needs a next
    emitter.emit(SessionRecord, ts_ns=t1, start_ts_ns=t1, run_mode="hardware")
    for seg in tmp_path.rglob("*.jsonl"):  # last written on its own day, as on a robot
        day = dt.datetime.fromisoformat(f"{seg.stem}T23:00:00+00:00").timestamp()
        os.utime(seg, (day, day))
    first_day = dt.date.fromisoformat(_segment(tmp_path, RetentionClass.AI_LOG_6M).stem)
    assert prunable(tmp_path, first_day + dt.timedelta(days=185)) == []
    after_6m = prunable(tmp_path, first_day + dt.timedelta(days=186))
    assert {p.parent.name for p in after_6m} == {"ai_log_6m"}
    extended = prunable(
        tmp_path, first_day + dt.timedelta(days=186), {RetentionClass.AI_LOG_6M: 400}
    )
    assert extended == []
    shortened = prunable(
        tmp_path, first_day + dt.timedelta(days=186), {RetentionClass.MR_TRACE_5Y: 1}
    )
    assert {p.parent.name for p in shortened} == {"ai_log_6m"}  # a floor never shrinks
    hold(tmp_path, on=True)
    assert prunable(tmp_path, first_day + dt.timedelta(days=4000)) == []
    hold(tmp_path, on=False)
    cli, _ = _emitter(tmp_path, writer="cli")
    cli.emit(  # as `openral compliance prune` does, before it deletes
        InterventionRecord,
        intervention_kind="retention_delete",
        actor=Actor(channel_label="openral compliance prune"),
        channel="system",
        legitimate=True,
        diff_ref=str(after_6m[0].relative_to(tmp_path)),
    )
    delete(after_6m)
    assert verify(tmp_path) == []  # pruning removes records by design; no gap reported
    ComplianceLog(tmp_path, writer="recorder")
    assert verify(tmp_path) == []


def test_an_exported_bundle_verifies_on_its_own(tmp_path: Path) -> None:
    _fill(tmp_path / "log")
    out = tmp_path / "bundle.tar.gz"
    n = export(tmp_path / "log", out, classes=[RetentionClass.MR_TRACE_5Y], since=None)
    assert n == 1
    with tarfile.open(out) as tar:
        tar.extractall(tmp_path / "authority", filter="data")
    assert verify(tmp_path / "authority", partial=True) == []
    assert verify(tmp_path / "authority") != []  # other classes of the stream are absent


def test_ship_resumes_after_an_outage_and_never_resends(tmp_path: Path) -> None:
    _fill(tmp_path)
    attrs = {"openral.unit.serial": "SO101-0042"}
    first = FlakyCollector(ok=2)
    assert ship(tmp_path, first, resource_attributes=attrs) == 2
    second = FlakyCollector(ok=100)
    assert ship(tmp_path, second, resource_attributes=attrs) == 2
    assert ship(tmp_path, FlakyCollector(ok=100), resource_attributes=attrs) == 0
    ids = {json.loads(b)["record_id"] for b in first.got + second.got}
    assert len(ids) == 4


def test_a_failed_log_write_raises_after_the_record_went_out(tmp_path: Path) -> None:
    emitter, exporter = _emitter(tmp_path)
    os.chmod(tmp_path / "recorder", 0o500)
    try:
        if os.access(tmp_path / "recorder", os.W_OK):
            pytest.skip("running as root: a read-only directory is still writable")
        with pytest.raises(ROSRuntimeError, match="compliance log write failed"):
            emitter.emit(SafetyStopRecord, trigger_source="kernel", latched=True)
    finally:
        os.chmod(tmp_path / "recorder", 0o700)
    assert len(exporter.get_finished_logs()) == 1  # still sent over OTLP


def test_inventory_names_the_installed_openral_software() -> None:
    names = {c.name for c in software_inventory()}
    assert "openral-observability" in names
    assert SoftwareInventoryRecord(
        record_id="0" * 32, seq=0, ts_ns=0, clock_source="ntp", components=software_inventory()
    )


def test_cli_verify_hold_export(tmp_path: Path) -> None:
    _fill(tmp_path)
    runner = CliRunner()
    root = ["--root", str(tmp_path)]
    assert runner.invoke(app, ["compliance", "verify", *root]).exit_code == 0
    assert runner.invoke(app, ["compliance", "hold", "true", *root]).exit_code == 0
    assert (tmp_path / "hold").exists()
    out = tmp_path / "b.tar.gz"
    result = runner.invoke(app, ["compliance", "export", "--out", str(out), *root])
    assert result.exit_code == 0 and out.exists()
    _segment(tmp_path, RetentionClass.MR_SAFETY_DECISION_1Y).write_bytes(b"")
    assert runner.invoke(app, ["compliance", "verify", *root]).exit_code == 1


def test_an_earlier_timestamp_never_goes_to_an_older_segment(tmp_path: Path) -> None:
    """Written after midnight with a stamp from before (or a clock step back): still intact."""
    emitter, _ = _emitter(tmp_path)
    t0 = 1_761_700_000 * 10**9
    emitter.emit(SafetyStopRecord, ts_ns=t0 + _DAY, trigger_source="kernel", latched=True)
    emitter.emit(SafetyStopRecord, ts_ns=t0, trigger_source="human", latched=True)
    assert verify(tmp_path) == []
    assert len(list((tmp_path / "recorder" / "mr_safety_decision_1y").glob("*.jsonl"))) == 1


def test_a_short_write_leaves_no_partial_line(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """ENOSPC half-way through a line: the fragment is truncated off, the chain stays whole."""
    emitter, _ = _emitter(tmp_path)
    emitter.emit(SafetyStopRecord, trigger_source="kernel", latched=True)
    real_write = os.write

    def half_then_full(fd: int, data: bytes) -> int:
        real_write(fd, bytes(data[: len(data) // 2]))
        raise OSError(28, "No space left on device")

    monkeypatch.setattr("os.write", half_then_full)
    with pytest.raises(ROSRuntimeError):
        emitter.emit(SafetyStopRecord, trigger_source="human", latched=True)
    monkeypatch.setattr("os.write", real_write)
    emitter.emit(SafetyStopRecord, trigger_source="deadman", latched=True)
    problems = verify(tmp_path)
    assert [p for p in problems if "chain" in p or "not a compliance" in p] == []
    assert problems == [p for p in problems if "seq [1] missing" in p]  # the lost one shows


def test_ship_to_an_unreachable_collector_sends_nothing_and_raises_nothing(
    tmp_path: Path,
) -> None:
    _fill(tmp_path)
    attrs = {"openral.unit.serial": "SO101-0042"}
    assert ship(tmp_path, UnreachableCollector(), resource_attributes=attrs) == 0
    assert ship(tmp_path, FlakyCollector(ok=100), resource_attributes=attrs) == 4


def test_on_log_error_keeps_the_record(tmp_path: Path) -> None:
    """With a callback, a failed local write is reported and the record still returned."""
    exporter = InMemoryLogRecordExporter()  # type: ignore[no-untyped-call]  # reason: OTel SDK leaves __init__ unannotated
    provider = LoggerProvider()
    provider.add_log_record_processor(SimpleLogRecordProcessor(exporter))
    errors: list[str] = []
    emitter = ComplianceEmitter(
        logger_provider=provider,
        log=ComplianceLog(tmp_path, writer="recorder"),
        on_log_error=lambda record, error: errors.append(record.kind),
    )
    os.chmod(tmp_path / "recorder", 0o500)
    try:
        if os.access(tmp_path / "recorder", os.W_OK):
            pytest.skip("running as root: a read-only directory is still writable")
        record = emitter.emit(SafetyStopRecord, trigger_source="kernel", latched=True)
    finally:
        os.chmod(tmp_path / "recorder", 0o700)
    assert record.trigger_source == "kernel" and errors == ["safety_stop"]


def test_an_unreadable_safety_binary_is_listed_without_a_digest(tmp_path: Path) -> None:
    from openral_observability.compliance import _digest

    binary = tmp_path / "safety_kernel_node"
    binary.write_bytes(b"\x7fELF")
    binary.chmod(0o000)
    try:
        if os.access(binary, os.R_OK):
            pytest.skip("running as root: an unreadable file is still readable")
        assert _digest(binary) is None
    finally:
        binary.chmod(0o600)


def _drop_last_line(seg: Path) -> None:
    seg.write_bytes(b"".join(seg.read_bytes().splitlines(keepends=True)[:-1]))


def _stop(emitter: ComplianceEmitter) -> None:
    emitter.emit(SafetyStopRecord, trigger_source="kernel", latched=True)


def test_dropping_the_newest_lines_is_seen_even_after_the_log_goes_on(tmp_path: Path) -> None:
    emitter, _ = _emitter(tmp_path)
    for _ in range(3):
        _stop(emitter)
    seg = _segment(tmp_path, RetentionClass.MR_SAFETY_DECISION_1Y)
    chain = "recorder/mr_safety_decision_1y"
    assert verify(tmp_path) == []
    assert heads(tmp_path)[chain][0] == 3
    _drop_last_line(seg)
    assert any("newest line(s)" in p for p in verify(tmp_path))
    reopened, _ = _emitter(tmp_path)  # the next start writes on from the shortened log
    _stop(reopened)
    assert any("newest line(s)" in p for p in verify(tmp_path)), "the finding outlives new records"


def test_a_log_from_before_the_head_file_still_verifies(tmp_path: Path) -> None:
    _fill(tmp_path)
    for head in tmp_path.rglob("head"):
        head.unlink()
    assert verify(tmp_path) == []
    emitter, _ = _emitter(tmp_path)
    _stop(emitter)
    assert verify(tmp_path) == []


def test_a_tail_missing_since_it_was_shipped_is_seen(tmp_path: Path) -> None:
    _fill(tmp_path)
    attrs = {"openral.unit.serial": "SO101-0042"}
    ship(tmp_path, FlakyCollector(ok=100), resource_attributes=attrs)
    seg = _segment(tmp_path, RetentionClass.AI_LOG_6M)
    _drop_last_line(seg)
    (seg.parent / "head").unlink()  # whoever dropped it dropped this too
    assert any("were shipped" in p for p in verify(tmp_path))
    problems: list[str] = []
    late = FlakyCollector(ok=100)
    emitter, _ = _emitter(tmp_path)
    ship(tmp_path, late, resource_attributes=attrs, on_problem=problems.append)
    assert any("were shipped" in p for p in problems)
    t0 = 1_761_700_000 * 10**9
    emitter.emit(SessionRecord, ts_ns=t0, start_ts_ns=t0, run_mode="hardware")
    assert ship(tmp_path, late, resource_attributes=attrs) == 1, "a new record is not skipped"
    assert any("shipped line(s) are missing" in p for p in verify(tmp_path))


def test_a_pruned_marker_needs_a_recorded_deletion(tmp_path: Path) -> None:
    _fill(tmp_path)
    segs = sorted((tmp_path / "recorder" / "mr_safety_decision_1y").glob("*.jsonl"))
    segs[0].unlink()
    (segs[0].parent / "pruned").touch()
    assert any("retention_delete" in p for p in verify(tmp_path))


def test_a_second_torn_tail_keeps_the_first(tmp_path: Path) -> None:
    _fill(tmp_path)
    seg = _segment(tmp_path, RetentionClass.MR_TRACE_5Y)
    for torn in (b'{"prev_hash": "1', b'{"prev_hash": "2'):
        with seg.open("ab") as f:
            f.write(torn)
        ComplianceLog(tmp_path, writer="recorder")
    kept = seg.with_suffix(".quarantine").read_bytes().splitlines()
    assert kept == [b'{"prev_hash": "1', b'{"prev_hash": "2']


def test_one_unreadable_line_never_blocks_the_rest_and_is_always_reported(tmp_path: Path) -> None:
    _fill(tmp_path)
    seg = _segment(tmp_path, RetentionClass.AI_LOG_6M)
    good = seg.read_bytes()
    seg.write_bytes(b"not a record\n" + good)
    attrs = {"openral.unit.serial": "SO101-0042"}
    collector = FlakyCollector(ok=100)
    for sent in (4, 0):
        problems: list[str] = []
        got = ship(tmp_path, collector, resource_attributes=attrs, on_problem=problems.append)
        assert got == sent
        assert len(problems) == 1 and f"{seg}:1" in problems[0]
    # A line a later release can read is sent then, once.
    seg.write_bytes(good + good)
    problems = []
    assert ship(tmp_path, collector, resource_attributes=attrs, on_problem=problems.append) == 1
    assert problems == []
    assert ship(tmp_path, collector, resource_attributes=attrs) == 0
    assert len(list(records(tmp_path, RetentionClass.AI_LOG_6M))) == 2


def _days_ago(days: float) -> int:
    return time.time_ns() - int(days * _DAY)


def _aged(root: Path) -> list[Path]:
    """Sessions and stops 450, 449, 400, 180 and 0 days old; the files of the first two days.

    Each file's mtime is its own day, as the kernel stamps it.
    """
    emitter, _ = _emitter(root)
    for age in (450, 449, 400, 180, 0):
        ts = _days_ago(age)
        emitter.emit(SessionRecord, ts_ns=ts, start_ts_ns=ts, run_mode="hardware")
        emitter.emit(SafetyStopRecord, ts_ns=ts, trigger_source="kernel", latched=True)
    segments = sorted(root.rglob("*.jsonl"))
    for seg in segments:
        day = dt.datetime.fromisoformat(f"{seg.stem}T12:00:00+00:00").timestamp()
        os.utime(seg, (day, day))
    cutoff = (dt.datetime.now(tz=dt.UTC) - dt.timedelta(days=400)).date().isoformat()
    return [seg for seg in segments if seg.stem < cutoff]


def test_prune_keeps_what_the_collector_never_got(tmp_path: Path) -> None:
    """A collector that refuses one record holds back every later one, safety stops included."""
    attrs = {"openral.unit.serial": "SO101-0042"}
    doomed = _aged(tmp_path)
    assert prunable(tmp_path, dt.datetime.now(tz=dt.UTC).date()) == doomed
    assert unshipped(tmp_path, doomed) == [], "a log that is never shipped is pruned by age alone"
    prune = ["compliance", "prune", "--root", str(tmp_path)]

    assert ship(tmp_path, FlakyCollector(ok=1), resource_attributes=attrs) == 1
    assert len(doomed) == 4
    held = unshipped(tmp_path, doomed)
    assert held and len(held) < len(doomed)
    result = CliRunner().invoke(app, prune)
    assert result.exit_code == 0, result.output
    assert result.output.count("not shipped") == len(held), result.output
    assert [seg for seg in doomed if seg.exists()] == held

    result = CliRunner().invoke(app, [*prune, "--include-unshipped"])
    assert result.exit_code == 0, result.output
    assert not any(seg.exists() for seg in doomed)


_STOPS = RetentionClass.MR_SAFETY_DECISION_1Y


def _stop_at(emitter: ComplianceEmitter, root: Path, ts_ns: int) -> Path:
    """One stop, in a file whose mtime comes from the same clock; returns that file."""
    emitter.emit(SafetyStopRecord, ts_ns=ts_ns, trigger_source="kernel", latched=True)
    seg = sorted((root / "recorder" / _STOPS.value).glob("*.jsonl"))[-1]
    os.utime(seg, (ts_ns / 1e9, ts_ns / 1e9))
    return seg


def test_a_wrong_clock_never_makes_fresh_records_prunable(tmp_path: Path) -> None:
    """No RTC: the robot boots in 1970, records stops for days, then NTP sets the clock."""
    emitter, _ = _emitter(tmp_path)
    first = _stop_at(emitter, tmp_path, 5 * 10**9)
    assert first.stem == "1970-01-01"
    second = _stop_at(emitter, tmp_path, 2 * _DAY)
    today = dt.datetime.now(tz=dt.UTC).date()
    assert prunable(tmp_path, today) == [], "the clock was set, nothing recorded since"
    with capture_logs() as logs:
        _stop_at(emitter, tmp_path, time.time_ns())
        _stop_at(emitter, tmp_path, time.time_ns())
    assert [e["record_day"] for e in logs if e["event"] == "compliance_log.clock_jump"] == [
        today.isoformat()
    ], "said once, with fields"
    assert prunable(tmp_path, today) == []
    assert prunable(tmp_path, today + dt.timedelta(days=366)) == []
    later = time.time_ns() + 300 * _DAY
    newest = _stop_at(emitter, tmp_path, later)
    a_year_on = prunable(tmp_path, today + dt.timedelta(days=367))
    assert a_year_on == [first, second], "their retention counts from the day the clock was right"
    assert newest not in prunable(tmp_path, today + dt.timedelta(days=5000)), (
        "the newest line stays"
    )


def test_a_long_quiet_class_is_no_clock_jump(tmp_path: Path) -> None:
    """No stop for 470 days, a session yesterday: the clock is fine, and a real jump still tells."""
    emitter, _ = _emitter(tmp_path)
    _stop_at(emitter, tmp_path, _days_ago(470))
    for age in (300, 1):
        ts = _days_ago(age)
        emitter.emit(SessionRecord, ts_ns=ts, start_ts_ns=ts, run_mode="hardware")
    with capture_logs() as logs:
        _stop_at(emitter, tmp_path, time.time_ns())
    assert logs == []
    with capture_logs() as logs:
        _stop_at(emitter, tmp_path, time.time_ns() + 4000 * _DAY)
    assert [e["event"] for e in logs] == ["compliance_log.clock_jump"]


@pytest.mark.parametrize("name", ["filtered.jsonl", "2026-13-01.jsonl", "9999-copy.jsonl"])
def test_a_stray_file_never_stops_a_record(tmp_path: Path, name: str) -> None:
    emitter, _ = _emitter(tmp_path)
    _stop(emitter)
    stray = tmp_path / "recorder" / _STOPS.value / name
    stray.write_bytes(b"an engineer's copy\n")
    reopened, _ = _emitter(tmp_path)
    _stop(reopened)
    assert len(list(records(tmp_path, _STOPS))) == 2
    assert verify(tmp_path) == []
    assert prunable(tmp_path, dt.date(2100, 1, 1)) == []


@pytest.mark.parametrize("name", ["backup.jsonl", "2020-01-01.jsonl", "2099-01-01.jsonl"])
@pytest.mark.parametrize("link", [False, True])
def test_a_folder_or_a_dead_link_is_named_and_stops_nothing(
    tmp_path: Path, name: str, link: bool
) -> None:
    emitter, _ = _emitter(tmp_path)
    _stop(emitter)
    other = tmp_path / "recorder" / _STOPS.value / name
    if link:
        other.symlink_to(tmp_path / "gone.jsonl")
    else:
        other.mkdir()
    _stop(_emitter(tmp_path)[0])
    root = ["--root", str(tmp_path)]
    result = CliRunner().invoke(app, ["compliance", "verify", *root])
    said = "".join(result.output.split())
    assert result.exit_code == 1 and f"{name}:notafile" in said, result.output
    assert len(verify(tmp_path)) == 1
    assert _ship(tmp_path, FlakyCollector(ok=100)) == (2, [])
    assert CliRunner().invoke(app, ["compliance", "prune", *root]).exit_code == 0
    assert prunable(tmp_path, dt.date(2100, 1, 1)) == []


def _behind_a_proxy(monkeypatch: pytest.MonkeyPatch) -> None:
    """A dead proxy and no exception for loopback: a collector there needs neither."""
    for name in ("no_proxy", "NO_PROXY"):
        monkeypatch.delenv(name, raising=False)
    for name in ("http_proxy", "HTTP_PROXY"):
        monkeypatch.setenv(name, "http://127.0.0.1:9")


@pytest.mark.parametrize("status", [200, 422])
@pytest.mark.parametrize("content_type", ["application/x-protobuf", "application/json"])
def test_a_record_the_collector_rejects_is_not_shipped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, content_type: str, status: int
) -> None:
    """HTTP 200 or 422 with `partial_success.rejected_log_records`, over a real socket."""
    _behind_a_proxy(monkeypatch)
    _fill(tmp_path)
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_PROTOCOL", "http/protobuf")
    cli = ["compliance", "ship", "--root", str(tmp_path), "--serial", "SO101-0042", "--endpoint"]
    with RejectingPlane(content_type, "unknown schema_version [9.9]", status).serving() as plane:
        result = CliRunner().invoke(app, [*cli, plane.url])
        assert result.exit_code == 1, result.output
        assert "shipped 0" in result.output
        assert "unknown schema_version [9.9]" in " ".join(result.output.split())
        assert plane.requests == 4, "each record once"
        plane.reason = ""  # the plane is upgraded
        result = CliRunner().invoke(app, [*cli, plane.url])
    assert result.exit_code == 0, result.output
    assert "shipped 4" in result.output


def _ship(root: Path, collector: FlakyCollector | PickyCollector) -> tuple[int, list[str]]:
    problems: list[str] = []
    attrs = {"openral.unit.serial": "SO101-0042"}
    return ship(root, collector, resource_attributes=attrs, on_problem=problems.append), problems


def _got(*collectors: FlakyCollector | PickyCollector) -> set[str]:
    return {json.loads(body)["record_id"] for c in collectors for body in c.got}


def _ids(root: Path) -> set[str]:
    return {r.record_id for r in records(root, _STOPS)}


def _cut(seg: Path, lines: int) -> None:
    seg.write_bytes(b"".join(seg.read_bytes().splitlines(keepends=True)[:lines]))


def test_an_unreadable_line_index_never_outlives_the_line(tmp_path: Path) -> None:
    """5 lines and an unreadable 6th shipped, cut to 3, 5 more: lines 4 and 5 must still go."""
    emitter, _ = _emitter(tmp_path)
    for _ in range(5):
        _stop(emitter)
    seg = _segment(tmp_path, _STOPS)
    with seg.open("ab") as f:
        f.write(b"not a record\n")
    first, gone = FlakyCollector(ok=100), FlakyCollector(ok=1)
    assert _ship(tmp_path, first)[0] == 5
    _cut(seg, 3)
    emitter, _ = _emitter(tmp_path)
    _, problems = _ship(tmp_path, FlakyCollector(ok=0))
    assert any("were shipped" in p for p in problems)
    for _ in range(5):
        _stop(emitter)
    _ship(tmp_path, gone)
    last = FlakyCollector(ok=100)
    _ship(tmp_path, last)
    assert _ids(tmp_path) <= _got(first, gone, last)


@pytest.mark.parametrize("old_state", [False, True])
def test_new_lines_in_the_place_of_lost_ones_are_shipped(tmp_path: Path, old_state: bool) -> None:
    """Shipped 5, a power cut takes 2, the robot writes 4 before the next ship."""
    emitter, _ = _emitter(tmp_path)
    for _ in range(5):
        _stop(emitter)
    first = FlakyCollector(ok=100)
    _ship(tmp_path, first)
    seg = _segment(tmp_path, _STOPS)
    if old_state:  # as an earlier release wrote it: line counts and nothing else
        state = json.dumps({str(seg.relative_to(tmp_path)): 5})
        (tmp_path / "ship.state").write_text(state)
    _cut(seg, 3)
    emitter, _ = _emitter(tmp_path)
    for _ in range(4):
        _stop(emitter)
    assert unshipped(tmp_path, [seg]) == [seg]
    assert any("missing" in p for p in verify(tmp_path))
    last = FlakyCollector(ok=100)
    _, problems = _ship(tmp_path, last)
    assert _ids(tmp_path) <= _got(first, last)
    assert old_state or any("were shipped" in p for p in problems)
    assert unshipped(tmp_path, [seg]) == []


def _only_counts(root: Path) -> None:
    """``ship.state`` as 0.4.0 wrote it: line counts and nothing else."""
    state = json.loads((root / "ship.state").read_text())
    counts = {key: n for key, n in state.items() if isinstance(n, int)}
    (root / "ship.state").write_text(json.dumps(counts))


def test_a_ship_state_of_line_counts_sends_all_once_more(tmp_path: Path) -> None:
    _fill(tmp_path)
    _ship(tmp_path, FlakyCollector(ok=100))
    _only_counts(tmp_path)
    segments = sorted(tmp_path.rglob("*.jsonl"))
    assert verify(tmp_path) == []
    assert unshipped(tmp_path, segments) == segments
    first, late = FlakyCollector(ok=2), FlakyCollector(ok=100)
    assert _ship(tmp_path, first) == (2, []), "no problem to report"
    assert _ship(tmp_path, late) == (2, []), "each once"
    assert unshipped(tmp_path, segments) == []
    assert _ship(tmp_path, late) == (0, [])


def _week(record: dict[str, Any]) -> bool:  # reason: any record
    """Whether a collector that takes a week of records, as Loki does, refuses this one."""
    return bool(record["ts_ns"] < _days_ago(7))


@pytest.mark.parametrize("old_state", [False, True])
def test_records_too_old_for_the_collector_do_not_block_the_new_ones(
    tmp_path: Path, old_state: bool
) -> None:
    emitter, _ = _emitter(tmp_path)
    for age in range(20, 0, -1):
        _stop_at(emitter, tmp_path, _days_ago(age))
    if old_state:
        _ship(tmp_path, FlakyCollector(ok=100))
        _only_counts(tmp_path)
    segments = sorted(tmp_path.rglob("*.jsonl"))
    _stop(emitter)
    collector = PickyCollector(_week)
    sent, problems = _ship(tmp_path, collector)
    assert sent == 7 and len(_got(collector)) == 7
    assert len(problems) == 14 and all("timestamp too old" in p for p in problems)
    for _ in range(3):
        _stop(emitter)
        collector = PickyCollector(_week)
        assert _ship(tmp_path, collector) == (1, []), "each refused record is named once"
        assert (
            json.loads(collector.got[0])["record_id"]
            == list(records(tmp_path, _STOPS))[-1].record_id
        )
        assert len(collector.asked) <= 11, "and not all of them are sent again"
    assert unshipped(tmp_path, segments) == segments, "nobody is known to have the first ones"
    assert undelivered(tmp_path, segments) == 14
    late = FlakyCollector(ok=100)
    assert _ship(tmp_path, late)[0] == 14, "another collector takes them"
    assert unshipped(tmp_path, segments) == [] and _ship(tmp_path, late) == (0, [])


@pytest.mark.parametrize("bad", [{0}, {1, 2}, {0, 4}, {4}])
def test_a_record_refused_for_good_does_not_block_the_newer_ones(
    tmp_path: Path, bad: set[int]
) -> None:
    emitter, _ = _emitter(tmp_path)
    ids = [
        emitter.emit(SafetyStopRecord, trigger_source="kernel", latched=True).record_id
        for _ in range(5)
    ]
    refused = {ids[n] for n in bad}
    collector = PickyCollector(lambda record: record["record_id"] in refused)
    problems: list[str] = []
    for _ in range(2):
        problems += _ship(tmp_path, collector)[1]
        assert set(ids) - refused <= _got(collector)
        emitter.emit(SafetyStopRecord, trigger_source="human", latched=True)
    assert _got(collector) == set(ids) - refused | {list(records(tmp_path, _STOPS))[5].record_id}
    twice = len(collector.got) - len(_got(collector))
    assert twice <= (bad == {1, 2}), "only to tell two refusals in a row from an expired token"
    assert all(any(i in p for p in problems) for i in refused)
    refused.clear()  # the collector is updated
    _ship(tmp_path, collector)
    assert _got(collector) == _ids(tmp_path)


def test_an_interrupted_ship_loses_no_refused_record(tmp_path: Path) -> None:
    """Ctrl-C at every request of a run, while it passes, retries or sends records."""
    for at in range(1, 16):
        root = tmp_path / str(at)
        emitter, _ = _emitter(root)
        ids = [
            emitter.emit(SafetyStopRecord, trigger_source="kernel", latched=True).record_id
            for _ in range(8)
        ]
        got: set[str] = set()
        for bad in ({0, 1, 2}, {0, 3, 5}, {8}):
            asked: list[str] = []

            def refuses(
                record: dict[str, Any],  # reason: any record
                bad: set[int] = bad,
                asked: list[str] = asked,
            ) -> bool:
                asked.append(record["record_id"])
                if len(asked) == at:  # noqa: B023  # reason: called before the next round
                    raise KeyboardInterrupt
                return ids.index(record["record_id"]) in bad  # noqa: B023  # reason: as above

            collector = PickyCollector(refuses)
            with contextlib.suppress(KeyboardInterrupt):
                _ship(root, collector)
            got |= _got(collector)
            segments = sorted(root.rglob("*.jsonl"))
            assert undelivered(root, segments) >= len(set(ids) - got)
            assert bool(set(ids) - got) <= bool(unshipped(root, segments)) or not got
        last = FlakyCollector(ok=100)
        _ship(root, last)
        assert got | _got(last) == set(ids)


def test_a_ctrl_c_between_two_steps_of_the_retry_loses_no_record(tmp_path: Path) -> None:
    """Not only at a request: before every bytecode of ``_retry_refused`` in turn."""
    code = compliance_log._retry_refused.__code__
    base = tmp_path / "base"
    emitter, _ = _emitter(base)
    for _ in range(3):
        _stop(emitter)
    first = next(records(base, _STOPS)).record_id
    collector = PickyCollector(lambda record: record["record_id"] == first)
    _ship(base, collector)
    _stop(emitter)
    steps, stopped = 0, True
    while stopped:
        root = tmp_path / str(steps)
        shutil.copytree(base, root)
        left, stopped = steps, False

        def interrupt(frame: FrameType, event: str, _: object) -> Any:  # reason: a trace function
            nonlocal left, stopped
            if frame.f_code is not code:
                return None
            frame.f_trace_opcodes = True
            if event == "opcode":
                left -= 1
                if left < 0 and not stopped:
                    stopped = True
                    raise KeyboardInterrupt
            return interrupt

        sys._getframe().f_trace_opcodes = True  # Python 3.12 looks here, when tracing starts
        sys.settrace(interrupt)
        try:
            with contextlib.suppress(KeyboardInterrupt):
                _ship(root, collector)
        finally:
            sys.settrace(None)
        assert undelivered(root, sorted(root.rglob("*.jsonl"))) >= 1, f"at step {steps}"
        steps += 1
    assert steps > 20


def test_a_full_disk_stops_no_record(tmp_path: Path) -> None:
    """The state can't be saved: the records still go, and the run ends with the error."""
    emitter = _fill(tmp_path)
    for _ in range(10):
        _stop(emitter)
    state = tmp_path / "ship.state"

    def blocks_the_state(_: dict[str, Any]) -> bool:  # reason: any record
        (state / "in the way").mkdir(parents=True, exist_ok=True)
        return False

    collector = PickyCollector(blocks_the_state)
    with pytest.raises(OSError):
        _ship(tmp_path, collector)
    assert len(_got(collector)) == 14


def test_a_run_killed_among_refused_records_keeps_what_it_did(tmp_path: Path) -> None:
    emitter, _ = _emitter(tmp_path)
    ids = [
        emitter.emit(SafetyStopRecord, trigger_source="kernel", latched=True).record_id
        for _ in range(160)
    ]
    state = tmp_path / "ship.state"
    seen: list[int] = []

    def refuses(record: dict[str, Any]) -> bool:  # reason: any record
        seen.append(len(json.loads(state.read_text())["refused"]) if state.exists() else 0)
        return record["record_id"] in ids[:150]

    _ship(tmp_path, PickyCollector(refuses))
    assert seen[3] >= 1, "saved after the first acceptance"
    assert max(seen[:-15]) >= 101, "and every hundred lines, refused or not"


def test_a_token_that_expires_during_a_run_makes_no_record_refused(tmp_path: Path) -> None:
    emitter, _ = _emitter(tmp_path)
    ids = [
        emitter.emit(SafetyStopRecord, trigger_source="kernel", latched=True).record_id
        for _ in range(50)
    ]
    expired = PickyCollector(lambda r: r["record_id"] == ids[0] or len(expired.asked) > 8)
    _, problems = _ship(tmp_path, expired)
    assert len(expired.asked) <= 11 and len(problems) <= 3
    refused = json.loads((tmp_path / "ship.state").read_text())["refused"]
    assert len(refused) <= 2, "the one that is, and at most one more"


def test_a_collector_that_takes_only_recent_records_is_no_expired_token(tmp_path: Path) -> None:
    """It refuses what is much older than its newest record: also the first one it took."""
    emitter, _ = _emitter(tmp_path)
    for _ in range(12):
        _stop(emitter)
    ids = [r.record_id for r in records(tmp_path, _STOPS)]
    newest = -1

    def too_old(record: dict[str, Any]) -> bool:  # reason: any record
        nonlocal newest
        n = ids.index(record["record_id"])
        if n in (4, 5) or n < newest - 1:
            return True
        newest = max(newest, n)
        return False

    collector = PickyCollector(too_old)
    _ship(tmp_path, collector)
    assert _got(collector) == set(ids) - {ids[4], ids[5]}


def test_an_expired_token_is_reported_with_only_refused_records_left(tmp_path: Path) -> None:
    emitter, _ = _emitter(tmp_path)
    for _ in range(3):
        _stop(emitter)
    first = PickyCollector(lambda _: len(first.asked) == 1)
    assert _ship(tmp_path, first)[0] == 2
    sent, problems = _ship(tmp_path, PickyCollector(lambda _: True))
    assert sent == 0 and len(problems) == 1 and "HTTP 400" in problems[0]
    assert _ship(tmp_path, FlakyCollector(ok=0)) == (0, []), "an outage is no problem"
    assert _ship(tmp_path, FlakyCollector(ok=9)) == (1, [])


def test_a_collector_that_refuses_everything_is_not_sent_everything(tmp_path: Path) -> None:
    emitter = _fill(tmp_path)
    for _ in range(50):
        _stop(emitter)
    collector = PickyCollector(lambda _: True)
    sent, problems = _ship(tmp_path, collector)
    assert sent == 0 and len(problems) == 1
    assert len(collector.asked) <= 13, "the first record, and about ten of the newest"
    assert not (tmp_path / "ship.state").exists()


def test_lines_0_4_0_wrote_over_lost_ones_are_shipped(tmp_path: Path) -> None:
    """It shipped 5, lost 2 and wrote 4 more, and kept no ``head`` that would tell."""
    emitter, _ = _emitter(tmp_path)
    for _ in range(5):
        _stop(emitter)
    first, last = FlakyCollector(ok=100), FlakyCollector(ok=100)
    _ship(tmp_path, first)
    _only_counts(tmp_path)
    seg = _segment(tmp_path, _STOPS)
    _cut(seg, 3)
    (seg.parent / "head").unlink()
    emitter, _ = _emitter(tmp_path)
    for _ in range(4):
        _stop(emitter)
    (seg.parent / "head").unlink()
    assert unshipped(tmp_path, [seg]) == [seg]
    _ship(tmp_path, last)
    assert _ids(tmp_path) <= _got(first, last)


@pytest.mark.parametrize("text", [b"", b'{"recorder/ai_log', b"[]", b'{"a": "b"}', b"\x00" * 64])
def test_a_damaged_ship_state_stops_nothing(tmp_path: Path, text: bytes) -> None:
    doomed = _aged(tmp_path)
    assert _ship(tmp_path, FlakyCollector(ok=100))[0] == 10
    (tmp_path / "ship.state").write_bytes(text)
    root = ["--root", str(tmp_path)]
    result = CliRunner().invoke(app, ["compliance", "verify", *root])
    assert result.exit_code == 1 and isinstance(result.exception, SystemExit), result.output
    assert "ship.state" in result.output
    result = CliRunner().invoke(app, ["compliance", "prune", *root])
    assert result.exit_code == 0, result.output
    assert all(seg.exists() for seg in doomed), "what was delivered is not known"
    sent, problems = _ship(tmp_path, FlakyCollector(ok=0))
    assert sent == 0 and any("ship.state" in p for p in problems)
    assert unshipped(tmp_path, doomed) == doomed, "still not known"
    assert _ship(tmp_path, FlakyCollector(ok=100))[0] == 10
    assert verify(tmp_path) == []


def test_a_failed_ship_is_no_proof_that_the_log_is_shipped(tmp_path: Path) -> None:
    doomed = _aged(tmp_path)
    assert _ship(tmp_path, FlakyCollector(ok=0)) == (0, [])
    assert not (tmp_path / "ship.state").exists()
    assert unshipped(tmp_path, doomed) == []
    (tmp_path / "ship.state").write_text("{}")  # as an earlier release left it
    assert unshipped(tmp_path, doomed) == []


def test_a_held_segment_holds_the_later_ones_of_its_chain(tmp_path: Path) -> None:
    doomed = [seg for seg in _aged(tmp_path) if seg.parent.name == _STOPS.value]
    assert _ship(tmp_path, FlakyCollector(ok=100))[0] == 10
    with doomed[0].open("ab") as f:
        f.write(b"\n")
    assert unshipped(tmp_path, doomed) == doomed
    _, problems = _ship(tmp_path, FlakyCollector(ok=100))
    assert any(f"{doomed[0]}:2: not a compliance record" in p for p in problems)
    assert unshipped(tmp_path, doomed) == [], "ship has passed the blank line"


def test_pruning_the_older_segment_of_a_torn_one_is_no_loss(tmp_path: Path) -> None:
    """The newer segment's only line was torn: it is empty, and `head` is in the older one."""
    emitter, _ = _emitter(tmp_path)
    old = _stop_at(emitter, tmp_path, _days_ago(500))
    torn = old.with_name(f"{dt.datetime.now(tz=dt.UTC).date() - dt.timedelta(days=490)}.jsonl")
    torn.write_bytes(b'{"prev_hash": "abc", "rec')
    ComplianceLog(tmp_path, writer="recorder")
    assert torn.read_bytes() == b""
    torn.with_suffix(".quarantine").unlink()
    assert verify(tmp_path) == []
    assert prunable(tmp_path, dt.datetime.now(tz=dt.UTC).date()) == [], "it has the newest line"
    cli, _ = _emitter(tmp_path, writer="cli")
    _record_deletion(cli, tmp_path, old)
    delete([old])  # as an earlier release did
    assert verify(tmp_path) == []
    ComplianceLog(tmp_path, writer="recorder")
    assert verify(tmp_path) == []


@pytest.mark.parametrize(
    "key", ["recorder/mr_trace_7y/2020-01-01.jsonl", "2020-01-01.jsonl", "a/b/c/2020-01-01.jsonl"]
)
def test_a_segment_of_an_unknown_class_is_named_after_a_prune(tmp_path: Path, key: str) -> None:
    """A newer release shipped it; retention has deleted ``cli`` trace records since."""
    _fill(tmp_path)
    _ship(tmp_path, FlakyCollector(ok=100))
    state = json.loads((tmp_path / "ship.state").read_text())
    (tmp_path / "ship.state").write_text(json.dumps({**state, key: 1}))
    _emitter(tmp_path, writer="cli")
    trace = tmp_path / "cli" / RetentionClass.MR_TRACE_5Y.value
    trace.mkdir(exist_ok=True)
    (trace / "pruned").touch()
    for _ in range(2):
        assert [p for p in verify(tmp_path) if "now missing" in p] == [
            f"{tmp_path / key}: shipped before, now missing"
        ]
        assert _ship(tmp_path, FlakyCollector(ok=100)) == (0, [])


def test_a_head_with_an_impossible_day_stops_nothing(tmp_path: Path) -> None:
    for writer, cls in (("recorder", _STOPS), ("cli", RetentionClass.MR_TRACE_5Y)):
        (tmp_path / writer / cls.value).mkdir(parents=True)
        (tmp_path / writer / cls.value / "pruned").touch()
    (tmp_path / "recorder" / _STOPS.value / "head").write_text("a" * 64 + " 2026-02-30\n")
    assert any("newest line(s)" in p for p in verify(tmp_path))
    _stop(_emitter(tmp_path)[0])
    assert len(_ids(tmp_path)) == 1


def _record_deletion(cli: ComplianceEmitter, root: Path, seg: Path) -> None:
    cli.emit(  # as `openral compliance prune` does
        InterventionRecord,
        intervention_kind="retention_delete",
        actor=Actor(channel_label="openral compliance prune"),
        channel="system",
        legitimate=True,
        diff_ref=str(seg.relative_to(root)),
    )


def test_a_stale_head_does_not_go_with_a_pruned_segment(tmp_path: Path) -> None:
    """A power cut kept the fsync'd line and lost the `head` written after it."""
    emitter, _ = _emitter(tmp_path)
    old = _stop_at(emitter, tmp_path, _days_ago(450))
    head = (old.parent / "head").read_bytes()
    _stop_at(emitter, tmp_path, _days_ago(440))
    (old.parent / "head").write_bytes(head)
    _stop_at(_emitter(tmp_path)[0], tmp_path, _days_ago(200))
    (old.parent / "head").write_bytes(head)
    assert old in prunable(tmp_path, dt.datetime.now(tz=dt.UTC).date())
    result = CliRunner().invoke(app, ["compliance", "prune", "--root", str(tmp_path)])
    assert result.exit_code == 0 and not old.exists(), result.output
    assert verify(tmp_path) == []


def test_a_loss_is_forgotten_with_the_segment_it_was_in(tmp_path: Path) -> None:
    emitter, _ = _emitter(tmp_path)
    old = _stop_at(emitter, tmp_path, _days_ago(450))
    for _ in range(2):
        _stop_at(emitter, tmp_path, _days_ago(450))
    with old.open("ab") as f:
        f.write(b"not a record\n")
    _ship(tmp_path, FlakyCollector(ok=100))
    _cut(old, 1)
    os.utime(old, (_days_ago(450) / 1e9,) * 2)
    emitter, _ = _emitter(tmp_path)
    for age in (440, 200, 0):
        _stop_at(emitter, tmp_path, _days_ago(age))
    _, problems = _ship(tmp_path, FlakyCollector(ok=100))
    assert any("were shipped" in p for p in problems)
    _, problems = _ship(tmp_path, FlakyCollector(ok=100))
    assert problems == [], "ship tells once"
    found = verify(tmp_path)
    assert any("newest line(s)" in p for p in found), "verify goes on telling"
    assert any("shipped line(s) are missing" in p for p in found)
    result = CliRunner().invoke(app, ["compliance", "prune", "--root", str(tmp_path)])
    assert result.exit_code == 0 and not old.exists(), result.output
    assert verify(tmp_path) == []
    _ship(tmp_path, FlakyCollector(ok=100))
    assert old.name not in (tmp_path / "ship.state").read_text()


def test_a_damaged_lost_tail_note_is_one_more_problem(tmp_path: Path) -> None:
    emitter, _ = _emitter(tmp_path)
    _stop(emitter)
    (tmp_path / "recorder" / _STOPS.value / "lost_tail").write_bytes(b"\xff\x00\n")
    assert len(verify(tmp_path)) == 1


def test_a_damaged_seq_does_not_hang_verify(tmp_path: Path) -> None:
    emitter, _ = _emitter(tmp_path)
    _stop(emitter)
    seg = _segment(tmp_path, _STOPS)
    seg.write_bytes(seg.read_bytes().replace(b'"seq":0', b'"seq":9000000000000000000'))
    assert any("seq [0, 1, 2, 3, 4] missing" in p for p in verify(tmp_path))


def test_a_killed_ship_resends_a_hundred_records_at_most(tmp_path: Path) -> None:
    emitter, _ = _emitter(tmp_path)
    for _ in range(250):
        _stop(emitter)
    # A real process, killed by its collector after the 230th record.
    script = tmp_path / "ship.py"
    script.write_text(
        "import os, signal, sys\n"
        "from openral_observability.compliance_log import ship\n"
        "from fake_otlp_exporter import FlakyCollector\n"
        "class Killer(FlakyCollector):\n"
        "    def export(self, batch):\n"
        "        if len(self.got) == 230:\n"
        "            os.kill(os.getpid(), signal.SIGKILL)\n"
        "        return super().export(batch)\n"
        "ship(sys.argv[1], Killer(ok=1000), resource_attributes={})\n"
    )
    # By its folder: a dependency may install a ``tests`` package of its own.
    fakes = str(Path(__file__).parent / "fakes")
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([fakes, *sys.path])}
    done = subprocess.run([sys.executable, str(script), str(tmp_path)], env=env, check=False)
    assert done.returncode == -signal.SIGKILL
    late = FlakyCollector(ok=1000)
    assert _ship(tmp_path, late)[0] == 49


def _ship_cli(root: Path, url: str) -> tuple[int, str]:
    cli = ["compliance", "ship", "--root", str(root), "--serial", "SO101-0042", "--endpoint", url]
    result = CliRunner().invoke(app, cli)
    assert result.exception is None or isinstance(result.exception, SystemExit), result.output
    return result.exit_code, " ".join(result.output.split())


_HTML = {"Content-Type": "text/html"}
_JSON = {"Content-Type": "application/json"}
_PROTO = {"Content-Type": "application/x-protobuf"}


@pytest.mark.parametrize(
    ("status", "headers", "body", "says"),
    [
        (400, {}, b"", "HTTP 400"),
        (401, {}, b"", "HTTP 401"),
        (403, _JSON, b'{"error": "expired"}', "HTTP 403 Forbidden: expired"),
        (404, _HTML, b"<html>no</html>", "HTTP 404 Not Found"),
        (413, _JSON, b'{"detail": "body over 9 bytes"}', ": body over 9 bytes"),
        (422, _JSON, b'{"detail": [{"loc": ["body"]}]}', 'Entity: [{"loc": ["body"]}]'),
        (400, {"Content-Type": "text/plain"}, b"no\x1b[31m such\n org", ": no [31m such org"),
        (400, _PROTO, status_pb2.Status(message="bad unit").SerializeToString(), ": bad unit"),
        (400, _PROTO, b"\xff\xff", "HTTP 400"),
        (300, {"Location": "/login?token=orl_1"}, b"", "redirected to /login (HTTP 300"),
        (500, {}, b"", "HTTP 500"),
        (200, _HTML, b"<html>log in</html>", "not from an OTLP collector"),
        (200, _JSON, b'{"login": "required"}', "not from an OTLP collector"),
        (200, _JSON, b"[1]", "not from an OTLP collector"),
        (302, {"Location": "/login"}, b"", "redirected"),
        (304, {}, b"", "redirected"),
    ],
)
def test_any_answer_but_acceptance_is_reported(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    status: int,
    headers: dict[str, str],
    body: bytes,
    says: str,
) -> None:
    _fill(tmp_path)
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_PROTOCOL", "http/protobuf")
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_TIMEOUT", "1")
    with AnsweringPlane(status, headers, body).serving() as plane:
        code, output = _ship_cli(tmp_path, plane.url)
    assert code == 1, output
    assert "shipped 0" in output and says in output
    first = next(records(tmp_path, RetentionClass.AI_LOG_6M))
    assert first.record_id in output, "the operator is told which record blocks the rest"


@pytest.mark.parametrize(
    ("status", "headers", "body", "sent"),
    [
        (200, {}, b"", 4),
        (200, _JSON, b"{}", 4),
        (200, _JSON, b'{"partialSuccess": {}}', 4),
        (429, {}, b"", 0),
        (503, {}, b"", 0),
    ],
)
def test_acceptance_and_a_busy_collector_are_no_problem(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    status: int,
    headers: dict[str, str],
    body: bytes,
    sent: int,
) -> None:
    _fill(tmp_path)
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_PROTOCOL", "http/protobuf")
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_TIMEOUT", "1")
    with AnsweringPlane(status, headers, body).serving() as plane:
        code, output = _ship_cli(tmp_path, plane.url)
    assert code == 0 and f"shipped {sent} " in output, output


@pytest.mark.parametrize("protocol", ["grpc", "http/protobuf"])
def test_a_collector_nobody_runs_is_no_problem(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, protocol: str
) -> None:
    _fill(tmp_path)
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_PROTOCOL", protocol)
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_TIMEOUT", "1")
    with socket.socket() as taken:  # bound, not listening: the port refuses
        taken.bind(("127.0.0.1", 0))
        code, output = _ship_cli(tmp_path, f"http://127.0.0.1:{taken.getsockname()[1]}")
    assert code == 0 and "shipped 0 " in output, output


def test_a_record_rejected_over_grpc_is_not_shipped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _fill(tmp_path)
    monkeypatch.delenv("OTEL_EXPORTER_OTLP_PROTOCOL", raising=False)
    _behind_a_proxy(monkeypatch)
    with GrpcPlane("unknown schema_version [9.9]", busy=1).serving() as plane:
        code, output = _ship_cli(tmp_path, plane.url)
        assert code == 1 and "shipped 0 " in output, output
        assert "unknown schema_version [9.9]" in output
        plane.reason = ""
        code, output = _ship_cli(tmp_path, plane.url)
    assert code == 0 and "shipped 4 " in output and plane.got == 4, output


@pytest.mark.parametrize(
    "code", [grpc.StatusCode.UNAUTHENTICATED, grpc.StatusCode.RESOURCE_EXHAUSTED]
)
def test_a_grpc_refusal_is_reported(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, code: grpc.StatusCode
) -> None:
    _fill(tmp_path)
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_PROTOCOL", "grpc")
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_TIMEOUT", "1")
    with GrpcPlane(code=code).serving() as plane:
        exit_code, output = _ship_cli(tmp_path, plane.url)
    assert exit_code == 1 and f"gRPC {code.name}: no" in output, output


@pytest.mark.parametrize("transport", ["http/protobuf", "grpc"])
def test_a_refusal_never_shows_a_token(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, transport: str
) -> None:
    _fill(tmp_path)
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_PROTOCOL", transport)
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_TIMEOUT", "1")
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_HEADERS", "authorization=Bearer%20orl_s3cret")
    other = "eyJhbGciOi.J9" * 4
    text = f"token orl_s3cret unknown, nor Bearer abc123, nor {other} " + "x" * 5000
    plane: AnsweringPlane | GrpcPlane
    if transport == "grpc":
        plane = GrpcPlane(code=grpc.StatusCode.UNAUTHENTICATED, says=text)
    else:
        plane = AnsweringPlane(401, _JSON, json.dumps({"detail": text}).encode())
    with plane.serving():
        exit_code, output = _ship_cli(tmp_path, plane.url)
    assert exit_code == 1 and "token *** unknown, nor *** nor *** x" in output, output
    assert "s3cret" not in output and "abc123" not in output and other not in output
    assert len(output) < 600


_BASIC = "Basic%20cm9ib3Q3Omh1bnRlcjIy"  # robot7:hunter22
_LOGS_SERVICE = "unknown service opentelemetry.proto.collector.logs.v1.LogsService"
_HOST = "http://otel-collector-1.observability.svc.cluster.local:4318/v1/logs"


@pytest.mark.parametrize(
    ("sent", "status", "headers", "body", "says"),
    [
        ("Bearer%20orl_s3cret", 404, _JSON, {"message": _LOGS_SERVICE}, f": {_LOGS_SERVICE}"),
        ("Bearer%20orl_s3cret", 300, {"Location": _HOST}, None, f"redirected to {_HOST} (HTTP"),
        ("Bearer%20orl_s3cret", 401, _JSON, {"detail": "no Bearer token"}, ": no Bearer token"),
        ("Bearer%20a.b1.cd.ef", 401, _JSON, {"detail": "a.b1.cd.ef is old"}, ": *** is old"),
        ("ApiKey%20robot:hunterpass", 401, _JSON, {"detail": "no hunterpass"}, ": no ***"),
        ("Token%20token=hunterpass", 401, _JSON, {"detail": "no hunterpass"}, ": no ***"),
        (
            "a,cookie=sid%3Dhunterpass%3B%20a%3Db",
            401,
            _JSON,
            {"detail": "no hunterpass"},
            ": no ***",
        ),
        ("a,x-api-key=site%3Bhunterpass", 401, _JSON, {"detail": "no hunterpass"}, ": no ***"),
        ("a,x-key=site%3D7%26t%3Dhunterpass", 401, _JSON, {"detail": "no hunterpass"}, ": no ***"),
        (f"a,x-auth={_BASIC}", 401, _JSON, {"detail": "no hunter22"}, ": no ***"),
        ("Basic%20aHVudGVycGFzczo=", 401, _JSON, {"detail": "no hunterpass"}, ": no ***"),
        (
            "Bearer%20hunterpass",
            401,
            _JSON,
            {"detail": "Bearer token hunterpass"},
            "Bearer token ***",
        ),
        (_BASIC, 401, _JSON, {"detail": "robot7, not hunter22"}, ": robot7, not ***"),
        (_BASIC, 401, _JSON, {"detail": "no robot7:hunter22 here"}, ": no *** here"),
        (
            _BASIC,
            300,
            {"Location": "https://bob:hunter2@login.example/x?t=1"},
            None,
            "to https://***@login.example/x",
        ),
        (_BASIC, 401, _JSON, {"error": {"type": "auth", "reason": "none sent"}}, '"none sent"'),
        (_BASIC, 403, _JSON, {"errors": ["wrong site"]}, ': {"errors": ["wrong site"]}'),
        (_BASIC, 403, _JSON, {"text": "Invalid", "code": 4}, ': {"text": "Invalid", "code": 4}'),
        (_BASIC, 403, _JSON, {}, "HTTP 403 Forbidden"),
        pytest.param(_BASIC, 400, _JSON, b"[" * 200_000, "HTTP 400 Bad Request: [[", id="deep"),
    ],
)
def test_a_refusal_shows_what_is_useful_and_no_secret(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    sent: str,
    status: int,
    headers: dict[str, str],
    body: dict[str, Any] | bytes | None,  # reason: any JSON
    says: str,
) -> None:
    _fill(tmp_path)
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_PROTOCOL", "http/protobuf")
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_HEADERS", f"authorization={sent}")
    answer = body if isinstance(body, bytes) else json.dumps(body).encode() if body else b"{}"
    with AnsweringPlane(status, headers, answer).serving() as plane:
        exit_code, output = _ship_cli(tmp_path, plane.url)
    assert exit_code == 1 and says in output, output
    assert "hunter" not in output and "orl_s3cret" not in output


def test_the_reason_phrase_shows_no_token() -> None:
    answers: list[Answer] = []
    with requests.Session() as session:
        exporter = OTLPLogExporter(endpoint=_HOST, session=session)
        assert watch_answers(exporter, answers.append)
        answer = requests.Response()
        answer.status_code, answer.reason = 401, "token orl_s3cret unknown"
        answer._content = b""
        headers = {"Authorization": "Bearer orl_s3cret"}
        answer.request = requests.Request("POST", _HOST, headers=headers).prepare()
        for hook in session.hooks["response"]:
            hook(answer)
    assert [a.why for a in answers] == ["HTTP 401 token *** unknown"]


def test_ship_and_the_exporter_read_the_protocol_alike(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _fill(tmp_path)
    with RejectingPlane("application/x-protobuf", "").serving() as plane:
        monkeypatch.setenv("OTEL_EXPORTER_OTLP_PROTOCOL", "http/json")
        code, output = _ship_cli(tmp_path, plane.url)
        assert code == 2 and "http/json" in output, output
        monkeypatch.setenv("OTEL_EXPORTER_OTLP_PROTOCOL", " HTTP/protobuf")
        assert _ship_cli(tmp_path, "127.0.0.1:4318")[0] == 2, "no URL"
        code, output = _ship_cli(tmp_path, plane.url)
    assert code == 0 and "shipped 4 " in output, output
    assert set(plane.paths) == {"/v1/logs"}


def test_the_cli_prints_a_bracketed_path_whole(tmp_path: Path) -> None:
    root = tmp_path / "[robot]"
    _fill(root)
    _segment(root, RetentionClass.AI_LOG_6M).write_bytes(b"no\n")
    result = CliRunner().invoke(app, ["compliance", "verify", "--root", str(root)])
    assert result.exit_code == 1
    assert "[robot]/recorder" in "".join(result.output.split())


def _pruned_once(root: Path) -> list[Path]:
    """A log after one ordinary `prune`; the stop segments it left, oldest first."""
    _aged(root)
    _emitter(root, writer="cli")  # as any later command
    result = CliRunner().invoke(app, ["compliance", "prune", "--root", str(root)])
    assert result.exit_code == 0 and "delete recorder/mr_safety_decision_1y" in result.output
    assert verify(root) == []
    left = sorted((root / "recorder" / _STOPS.value).glob("*.jsonl"))
    assert len(left) >= 2
    return left


def _without_digests(root: Path) -> None:
    """The deletion records as an earlier release wrote them (one record: no chain to mend)."""
    for seg in (root / "cli").rglob("*.jsonl"):
        entries = [json.loads(line) for line in seg.read_bytes().splitlines()]
        lines: list[bytes] = []
        for entry in entries:
            entry["record"]["before_digest"] = None
            if lines:
                entry["prev_hash"] = hashlib.sha256(lines[-1]).hexdigest()
            lines.append(json.dumps(entry, separators=(",", ":"), sort_keys=True).encode())
        seg.write_bytes(b"\n".join(lines) + b"\n")
        (seg.parent / "head").write_text(hashlib.sha256(lines[-1]).hexdigest() + "\n")


@pytest.mark.parametrize("which", ["oldest", "all"])
def test_after_a_prune_other_missing_segments_are_seen(tmp_path: Path, which: str) -> None:
    left = _pruned_once(tmp_path)
    for seg in left[:1] if which == "oldest" else left:
        seg.unlink()
    result = CliRunner().invoke(app, ["compliance", "verify", "--root", str(tmp_path)])
    assert result.exit_code == 1 and "missing" in result.output, result.output
    emitter, _ = _emitter(tmp_path)  # a restart, and the robot goes on
    _stop(emitter)
    assert any(_STOPS.value in p and "missing" in p for p in verify(tmp_path))


def test_a_missing_shipped_segment_is_named_after_an_older_prune(tmp_path: Path) -> None:
    """Deletions an earlier release recorded, without a hash: the shipped segments tell."""
    left = _pruned_once(tmp_path)
    _without_digests(tmp_path)
    _ship(tmp_path, FlakyCollector(ok=100))
    assert verify(tmp_path) == []
    left[0].unlink()
    for _ in range(2):
        assert [p for p in verify(tmp_path) if str(left[0]) in p and "now missing" in p]
        _ship(tmp_path, FlakyCollector(ok=100))  # does not forget it


def test_an_older_head_learns_its_day_at_the_next_start(tmp_path: Path) -> None:
    left = _pruned_once(tmp_path)
    _without_digests(tmp_path)
    head = left[0].parent / "head"
    head.write_text(head.read_text().split()[0] + "\n")  # as an earlier release wrote it
    assert verify(tmp_path) == []
    _emitter(tmp_path)
    assert head.read_text().split()[1] == left[-1].stem
    assert verify(tmp_path) == []
    for seg in left:
        seg.unlink()
    assert any("newest line(s)" in p for p in verify(tmp_path))


def test_a_class_an_older_release_emptied_is_no_loss(tmp_path: Path) -> None:
    emitter, _ = _emitter(tmp_path)
    old = _stop_at(emitter, tmp_path, _days_ago(500))
    _record_deletion(_emitter(tmp_path, writer="cli")[0], tmp_path, old)
    delete([old])
    assert verify(tmp_path) == []
    _stop(_emitter(tmp_path)[0])
    assert verify(tmp_path) == []


@pytest.mark.parametrize("whole", [0, 2])
def test_an_empty_newest_segment_behind_a_torn_one_starts(tmp_path: Path, whole: int) -> None:
    """A power cut left an empty file for the new day and a torn line in the day before."""
    emitter, _ = _emitter(tmp_path)
    for _ in range(whole + 1):
        _stop(emitter)
    seg = _segment(tmp_path, _STOPS)
    lines = seg.read_bytes().splitlines(keepends=True)
    torn = lines[whole][:-20]
    seg.write_bytes(b"".join(lines[:whole]) + torn)
    tomorrow = dt.date.fromisoformat(seg.stem) + dt.timedelta(days=1)
    seg.with_name(f"{tomorrow}.jsonl").write_bytes(b"")
    emitter, _ = _emitter(tmp_path)
    assert seg.read_bytes() == b"".join(lines[:whole])
    assert seg.with_suffix(".quarantine").read_bytes() == torn
    _stop(emitter)
    problems = verify(tmp_path)
    assert not [p for p in problems if "chain broken" in p or "not a compliance" in p], problems
    assert len(_ids(tmp_path)) == whole + 1


def _monthly(root: Path, today: dt.date, months: int, *, last: int = 0) -> ComplianceEmitter:
    """One stop every 30 days, the newest ``last`` days before ``today``."""
    emitter, _ = _emitter(root)
    for n in reversed(range(months)):
        _stop_on(emitter, root, today - dt.timedelta(days=30 * n + last))
    return emitter


def _stop_on(emitter: ComplianceEmitter, root: Path, day: dt.date) -> Path:
    noon = dt.datetime.combine(day, dt.time(12), dt.UTC).timestamp()
    return _stop_at(emitter, root, int(noon) * 10**9)


def test_one_record_from_a_clock_ahead_does_not_stop_pruning(tmp_path: Path) -> None:
    today = dt.date(2026, 6, 1)
    emitter = _monthly(tmp_path, today, 25)
    before = prunable(tmp_path, today)
    assert len(before) == 11
    ahead = _stop_on(emitter, tmp_path, dt.date(2099, 1, 1))
    assert prunable(tmp_path, today) == before
    for n in range(1, 60):  # the clock is right again; the records go on in the same file
        assert _stop_on(emitter, tmp_path, today + dt.timedelta(days=30 * n)) == ahead
    segments = sorted(ahead.parent.glob("*.jsonl"))
    for years in (1, 3, 4):
        day = today + dt.timedelta(days=365 * years)
        gone = prunable(tmp_path, day)
        kept_until = [dt.date.fromisoformat(seg.stem) for seg in segments[1:-1]]
        kept_until.append(today + dt.timedelta(days=30))  # the first record of the right clock
        assert gone == [
            seg for seg, end in zip(segments, kept_until, strict=False) if (day - end).days > 366
        ]
        assert silent(tmp_path, day) == {}
    delete(gone)
    assert [seg.name for seg in segments if seg.exists()] == [ahead.name]


def test_two_files_from_a_clock_ahead(tmp_path: Path) -> None:
    today = dt.date(2026, 6, 1)
    emitter = _monthly(tmp_path, today, 3)
    one = _stop_on(emitter, tmp_path, dt.date(2099, 1, 1))
    _stop_on(emitter, tmp_path, dt.date(2099, 1, 2))
    _stop_on(emitter, tmp_path, today + dt.timedelta(days=5))
    _stop_on(emitter, tmp_path, today + dt.timedelta(days=300))
    assert one not in prunable(tmp_path, today + dt.timedelta(days=371))
    assert one in prunable(tmp_path, today + dt.timedelta(days=372)), "older than the next record"


@pytest.mark.parametrize("again_stale", [False, True])
def test_a_clock_behind_and_ahead_before_it_is_right(tmp_path: Path, again_stale: bool) -> None:
    """The clock starts in 2024, jumps to 2099, is back in 2024 and is set a week later."""
    emitter, _ = _emitter(tmp_path)
    first = _stop_on(emitter, tmp_path, dt.date(2024, 1, 1))
    right = dt.date(2031, 3, 9)
    days = [dt.date(2099, 1, 1), dt.date(2024, 1, 2), right]
    if again_stale:
        days += [dt.date(2024, 1, 3), right + dt.timedelta(days=1)]
    for day in days:
        _stop_on(emitter, tmp_path, day)
    last = days[-1]
    assert prunable(tmp_path, last + dt.timedelta(days=1)) == [], "written days ago"
    _stop_on(emitter, tmp_path, last + dt.timedelta(days=300))
    assert prunable(tmp_path, last + dt.timedelta(days=366)) == []
    assert prunable(tmp_path, last + dt.timedelta(days=367)) == [first]


def test_a_silent_class_keeps_all_and_prune_says_so(tmp_path: Path) -> None:
    today = dt.datetime.now(tz=dt.UTC).date()
    emitter = _monthly(tmp_path, today, 20, last=400)
    stops = tmp_path / "recorder" / _STOPS.value
    assert prunable(tmp_path, today) == []
    assert silent(tmp_path, today) == {stops: today - dt.timedelta(days=400)}
    result = CliRunner().invoke(app, ["compliance", "prune", "--root", str(tmp_path)])
    said = " ".join(result.output.split())
    assert result.exit_code == 0 and "until it gets a new record" in said, result.output
    assert f"recorder/{_STOPS.value}" in said and str(today - dt.timedelta(days=400)) in said
    assert silent(tmp_path, today - dt.timedelta(days=100)) == {}
    _stop(emitter)
    assert silent(tmp_path, today) == {}


def test_prune_warns_about_records_no_collector_has(tmp_path: Path) -> None:
    doomed = _aged(tmp_path)
    lines = sum(len(seg.read_bytes().splitlines()) for seg in doomed)
    _ship(tmp_path, FlakyCollector(ok=0))
    assert undelivered(tmp_path, doomed) == lines
    root = ["--root", str(tmp_path)]
    dry = CliRunner().invoke(app, ["compliance", "prune", "--dry-run", *root])
    with capture_logs() as logs:
        result = CliRunner().invoke(app, ["compliance", "prune", *root])
    for output in (dry.output, result.output):
        assert f"no collector is known to have {lines} of these" in " ".join(output.split())
    assert result.exit_code == 0 and not any(seg.exists() for seg in doomed), result.output
    warned = [e for e in logs if e["event"] == "compliance_log.undelivered_deleted"]
    assert [e["records"] for e in warned] == [lines]


def test_prune_does_not_warn_about_delivered_records(tmp_path: Path) -> None:
    doomed = _aged(tmp_path)
    _ship(tmp_path, FlakyCollector(ok=100))
    assert undelivered(tmp_path, doomed) == 0
    result = CliRunner().invoke(app, ["compliance", "prune", "--root", str(tmp_path)])
    assert "delete recorder" in result.output and "warning" not in result.output


def test_prune_counts_the_lines_ship_could_not_read(tmp_path: Path) -> None:
    doomed = _aged(tmp_path)
    with doomed[0].open("ab") as f:
        f.write(b"from a newer release\n")
    noon = dt.datetime.fromisoformat(f"{doomed[0].stem}T12:00:00+00:00").timestamp()
    os.utime(doomed[0], (noon, noon))
    _ship(tmp_path, FlakyCollector(ok=100))
    assert undelivered(tmp_path, doomed) == 1
    result = CliRunner().invoke(app, ["compliance", "prune", "--root", str(tmp_path)])
    assert "no collector is known to have 1 of these" in " ".join(result.output.split())
    assert not any(seg.exists() for seg in doomed), result.output


def test_prune_claims_no_more_than_a_damaged_ship_state_tells(tmp_path: Path) -> None:
    doomed = _aged(tmp_path)
    _ship(tmp_path, FlakyCollector(ok=100))
    (tmp_path / "ship.state").write_bytes(b"{")
    prune = ["compliance", "prune", "--dry-run", "--include-unshipped", "--root", str(tmp_path)]
    said = " ".join(CliRunner().invoke(app, prune).output.split())
    assert f"no collector is known to have {len(doomed)} of these" in said, said
    assert "never reached" not in said


def test_records_0_4_0_wrote_to_a_file_without_a_day_are_named(tmp_path: Path) -> None:
    """A stray ``notes.jsonl`` was the newest segment to 0.4.0, so it wrote there."""
    emitter, _ = _emitter(tmp_path)
    for _ in range(3):
        _stop(emitter)
    seg = _segment(tmp_path, _STOPS)
    lines = seg.read_bytes().splitlines(keepends=True)
    copy = seg.with_name(f"{seg.stem}-copy.jsonl")
    copy.write_bytes(lines[0])
    assert verify(tmp_path) == [], "a copy of records that are in the log is no problem"
    other = seg.with_name("notes.jsonl")
    other.write_bytes(b"a note\n" + b"".join(lines[1:]))
    _cut(seg, 1)
    (seg.parent / "head").unlink()
    assert any(str(other) in p and "2 record(s)" in p for p in verify(tmp_path))


@pytest.mark.parametrize("pruned", ["recorder", "cli"])
def test_a_missing_segment_whose_deletion_would_still_be_recorded(
    tmp_path: Path, pruned: str
) -> None:
    """Retention took old trace records: the recorder's, or `cli`'s from before this deletion."""
    seg = _pruned_once(tmp_path)[0]
    _without_digests(tmp_path)
    _ship(tmp_path, FlakyCollector(ok=100))
    trace = tmp_path / pruned / RetentionClass.MR_TRACE_5Y.value
    trace.mkdir(parents=True, exist_ok=True)
    (trace / "pruned").touch()
    if pruned == "recorder":
        _emitter(tmp_path)[0].emit(
            InterventionRecord,
            intervention_kind="estop_reset",
            actor=Actor(channel_label="pendant"),
            channel="pendant",
            legitimate=None,
        )
    else:  # its oldest trace is from the day after the segment, too early to delete it
        (old,) = trace.glob("*.jsonl")
        day = dt.date.fromisoformat(seg.stem) + dt.timedelta(days=1)
        old.rename(old.with_name(f"{day}.jsonl"))
    seg.unlink()
    assert any(str(seg) in p and "now missing" in p for p in verify(tmp_path))
