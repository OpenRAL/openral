"""The on-robot compliance log (issue #469): chain, tamper evidence, retention, ship, CLI.

Run with:
    uv run pytest tests/unit/test_compliance_log.py -v
"""

from __future__ import annotations

import datetime as dt
import json
import os
import socket
import tarfile
from pathlib import Path

import grpc  # type: ignore[import-untyped,unused-ignore]  # reason: grpcio ships no types
import pytest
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
    unshipped,
    verify,
)
from opentelemetry.sdk._logs import LoggerProvider
from opentelemetry.sdk._logs.export import (
    InMemoryLogRecordExporter,
    SimpleLogRecordProcessor,
)
from typer.testing import CliRunner

from tests.unit.fakes.fake_otlp_exporter import (
    AnsweringPlane,
    FlakyCollector,
    GrpcPlane,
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
    _fill(tmp_path)
    for seg in tmp_path.rglob("*.jsonl"):  # last written on its own day, as on a robot
        day = dt.datetime.fromisoformat(f"{seg.stem}T23:00:00+00:00").timestamp()
        os.utime(seg, (day, day))
    first_day = dt.date.fromisoformat(_segment(tmp_path, RetentionClass.AI_LOG_6M).stem)
    assert prunable(tmp_path, first_day + dt.timedelta(days=184)) == []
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
    ComplianceLog(tmp_path, writer="recorder")  # an empty, pruned class is no missing tail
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


def _aged(root: Path) -> None:
    """A log whose files were last written long ago, so only the day in their name counts."""
    _fill(root)
    for seg in root.rglob("*.jsonl"):
        os.utime(seg, (1_420_000_000, 1_420_000_000))


def test_prune_keeps_what_the_collector_never_got(tmp_path: Path) -> None:
    """A collector that refuses one record holds back every later one, safety stops included."""
    attrs = {"openral.unit.serial": "SO101-0042"}
    _aged(tmp_path)
    doomed = prunable(tmp_path, dt.datetime.now(tz=dt.UTC).date())
    assert len(doomed) > 1
    assert unshipped(tmp_path, doomed) == [], "a log that is never shipped is pruned by age alone"
    prune = ["compliance", "prune", "--root", str(tmp_path)]

    assert ship(tmp_path, FlakyCollector(ok=1), resource_attributes=attrs) == 1
    held = unshipped(tmp_path, doomed)
    assert held and len(held) < len(doomed)
    result = CliRunner().invoke(app, prune)
    assert result.exit_code == 0, result.output
    assert result.output.count("not shipped") == len(held), result.output
    assert [seg for seg in doomed if seg.exists()] == held

    result = CliRunner().invoke(app, [*prune, "--include-unshipped"])
    assert result.exit_code == 0, result.output
    assert not any(seg.exists() for seg in doomed)


def test_a_wrong_clock_never_makes_fresh_records_prunable(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """No RTC: the robot boots in 1970, records a stop, then NTP sets the clock."""
    emitter, _ = _emitter(tmp_path)
    emitter.emit(SafetyStopRecord, ts_ns=5 * 10**9, trigger_source="kernel", latched=True)
    assert _segment(tmp_path, RetentionClass.MR_SAFETY_DECISION_1Y).stem == "1970-01-01"
    today = dt.datetime.now(tz=dt.UTC).date()
    assert prunable(tmp_path, today) == []
    assert prunable(tmp_path, today + dt.timedelta(days=365)) == []
    assert len(prunable(tmp_path, today + dt.timedelta(days=368))) == 1
    _stop(emitter)
    _stop(emitter)
    assert sum("clock_jump" in r.message for r in caplog.records) == 1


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
        assert plane.requests == 1, "a rejection is not retried"
        plane.reason = ""  # the plane is upgraded
        result = CliRunner().invoke(app, [*cli, plane.url])
    assert result.exit_code == 0, result.output
    assert "shipped 4" in result.output


def _ship_cli(root: Path, url: str) -> tuple[int, str]:
    cli = ["compliance", "ship", "--root", str(root), "--serial", "SO101-0042", "--endpoint", url]
    result = CliRunner().invoke(app, cli)
    assert result.exception is None or isinstance(result.exception, SystemExit), result.output
    return result.exit_code, " ".join(result.output.split())


_HTML = {"Content-Type": "text/html"}
_JSON = {"Content-Type": "application/json"}


@pytest.mark.parametrize(
    ("status", "headers", "body", "says"),
    [
        (400, {}, b"", "HTTP 400"),
        (401, {}, b"", "HTTP 401"),
        (403, _JSON, b'{"error": "expired"}', "HTTP 403"),
        (404, _HTML, b"<html>no</html>", "HTTP 404"),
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
