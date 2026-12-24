"""The compliance log's promises in any order of events (openral_observability.compliance_log).

A robot that writes, tears a line, loses its newest lines, reboots, runs on a wrong clock, ships
to a collector that comes and goes or refuses some records for good, is interrupted, prunes and
verifies, in the orders hypothesis finds. The log, ``ship``, ``prunable`` / ``unshipped`` /
``delete`` and ``verify`` are the real ones; only the collector is a fake (``FlakyCollector`` and
``PickyCollector``, a network boundary).
"""

from __future__ import annotations

import contextlib
import datetime as dt
import json
import os
import shutil
import tempfile
from pathlib import Path
from typing import Any

from hypothesis import HealthCheck, settings
from hypothesis import strategies as st
from hypothesis.stateful import RuleBasedStateMachine, initialize, invariant, precondition, rule
from openral_core import (
    RETENTION_FLOOR_DAYS,
    Actor,
    InterventionRecord,
    RetentionClass,
    SafetyStopRecord,
    SessionRecord,
)
from openral_observability.compliance import ComplianceEmitter
from openral_observability.compliance_log import (
    ComplianceLog,
    delete,
    last_line_hash,
    prunable,
    ship,
    unshipped,
    verify,
)

from tests.unit.fakes.fake_otlp_exporter import FlakyCollector, PickyCollector

_EPOCH = dt.date(1970, 1, 1)
_START = dt.date(2026, 1, 1)
_FAR = dt.timedelta(days=70 * 365)
_CLASSES = (RetentionClass.AI_LOG_6M, RetentionClass.MR_SAFETY_DECISION_1Y)


class Robot(RuleBasedStateMachine):
    """``day`` is the true time, in days since ``_START``; the robot sees only its clock."""

    def __init__(self) -> None:
        super().__init__()
        self.root = Path(tempfile.mkdtemp(prefix="compliance-"))
        self.day = 0
        self.born: dict[str, int] = {}  # record_id: the true day it was written
        self.accepted: set[str] = set()  # by a collector
        self.refused: set[str] = set()  # at least once: these go after the new ones
        self.damaged = False  # lines were torn or lost, or ship.state broken
        self.state_broken = False

    def teardown(self) -> None:
        """Whatever happened, the next run that finds a collector delivers all that is left."""
        self._ship(FlakyCollector(ok=10**6))
        assert self._on_disk() <= self.accepted
        shutil.rmtree(self.root)

    # ── the robot ───────────────────────────────────────────────────────────

    @initialize(clock=st.sampled_from(["right", "epoch"]))
    def boot(self, clock: str) -> None:
        """A start; ``epoch``: no RTC and no NTP yet, so the clock starts in 1970 again."""
        self.clock = clock
        self.booted = self.day
        self.emitter = ComplianceEmitter(log=ComplianceLog(self.root, writer="recorder"))

    def _today(self) -> dt.date:
        if self.clock == "epoch":
            return _EPOCH + dt.timedelta(days=self.day - self.booted)
        return (
            _START + dt.timedelta(days=self.day) + (_FAR if self.clock == "far" else dt.timedelta())
        )

    def _segments(self, cls: RetentionClass) -> list[Path]:
        return sorted((self.root / "recorder" / cls.value).glob("*.jsonl"))

    def _ids(self, seg: Path) -> list[str]:
        lines = seg.read_bytes().split(b"\n")[:-1]
        return [json.loads(line)["record"]["record_id"] for line in lines]

    def _on_disk(self) -> set[str]:
        return {i for cls in _CLASSES for seg in self._segments(cls) for i in self._ids(seg)}

    @rule(cls=st.sampled_from(_CLASSES), n=st.integers(1, 4))
    def record(self, cls: RetentionClass, n: int) -> None:
        now = dt.datetime.combine(self._today(), dt.time(12), dt.UTC).timestamp()
        for _ in range(n):
            ts_ns = int(now) * 10**9
            made = (
                self.emitter.emit(SessionRecord, ts_ns=ts_ns, start_ts_ns=ts_ns, run_mode="sim")
                if cls is RetentionClass.AI_LOG_6M
                else self.emitter.emit(
                    SafetyStopRecord, ts_ns=ts_ns, trigger_source="kernel", latched=True
                )
            )
            self.born[made.record_id] = self.day
        os.utime(self._segments(cls)[-1], (now, now))  # the kernel stamps from the same clock

    @rule(days=st.sampled_from([1, 2, 30, 200, 400]))
    def wait(self, days: int) -> None:
        self.day += days

    @rule(clock=st.sampled_from(["right", "far"]))
    def set_clock(self, clock: str) -> None:
        self.clock = clock

    @rule(clock=st.sampled_from(["right", "epoch"]))
    def reboot(self, clock: str) -> None:
        self.boot(clock)

    @rule(cls=st.sampled_from(_CLASSES), clock=st.sampled_from(["right", "epoch"]))
    def power_cut_mid_write(self, cls: RetentionClass, clock: str) -> None:
        if segments := self._segments(cls):
            with segments[-1].open("ab") as f:
                f.write(b'{"prev_hash": "abc", "rec')
            self.damaged = True
        self.boot(clock)

    @rule(cls=st.sampled_from(_CLASSES), cut=st.integers(1, 2000), gap=st.integers(0, 2))
    def power_cut_after_new_days(self, cls: RetentionClass, cut: int, gap: int) -> None:
        """The files of the last days are there, but not what was written to them."""
        if segments := self._segments(cls):
            data = segments[-1].read_bytes()
            segments[-1].write_bytes(data[: max(len(data) - cut, 0)])
            day = dt.date.fromisoformat(segments[-1].stem)
            for n in range(1, gap + 1):
                segments[-1].with_name(f"{day + dt.timedelta(days=n)}.jsonl").touch()
            self.damaged = True
        self.boot("right")

    @rule(cls=st.sampled_from(_CLASSES), n=st.integers(1, 4), clock=st.sampled_from(["right"]))
    def power_cut_loses_lines(self, cls: RetentionClass, n: int, clock: str) -> None:
        if segments := self._segments(cls):
            lines = segments[-1].read_bytes().splitlines(keepends=True)
            segments[-1].write_bytes(b"".join(lines[:-n]))
            self.damaged = True
        self.boot(clock)

    # ── the network and the operator ────────────────────────────────────────

    def _ship(self, collector: FlakyCollector | PickyCollector) -> None:
        with contextlib.suppress(KeyboardInterrupt):
            ship(self.root, collector, resource_attributes={}, on_problem=lambda _: None)
        self.accepted |= {json.loads(body)["record_id"] for body in collector.got}
        self.state_broken &= not collector.got

    @rule(ok=st.sampled_from([0, 1, 3, 100]))
    def ship_some(self, ok: int) -> None:
        self._ship(FlakyCollector(ok=ok))

    @rule(
        third=st.sampled_from([0, 1, 2]),
        week=st.booleans(),
        end=st.sampled_from(["", "", "interrupted", "expired"]),
        after=st.integers(0, 12),
    )
    def ship_to_a_picky_collector(self, third: int, week: bool, end: str, after: int) -> None:
        """It refuses every third record, or those older than a week, for good.

        ``after`` that many requests Ctrl-C stops the run, or the token expires.
        """
        born = list(self.born)  # not the ``cli`` writer's
        bad = {i for i in born if week and self.day - self.born[i] > 7}
        bad |= set() if week else set(born[third::3])

        def refuses(record: dict[str, Any]) -> bool:  # reason: any record
            if end and len(collector.asked) > after:
                if end == "interrupted":
                    raise KeyboardInterrupt
                return True
            return record["record_id"] in bad

        collector = PickyCollector(refuses)
        blocked = len(bad & self._on_disk() - self.accepted)
        self._ship(collector)
        if not end:
            left = self._on_disk() - bad - self.accepted - self.refused
            assert blocked > 10 or not left, "one refused blocks others"
        self.refused |= set(collector.asked) - self.accepted

    @precondition(lambda self: self.accepted)
    @rule(text=st.sampled_from([b"", b"{", b"[]", b'{"recorder/ai_log_6m/2026-01-01.jsonl": -1}']))
    def ship_state_breaks(self, text: bytes) -> None:
        (self.root / "ship.state").write_bytes(text)
        self.damaged = self.state_broken = True

    @rule()
    def ran_0_4_0(self) -> None:
        """The state then had only counts, and there was no ``head`` or ``lost_tail``."""
        path = self.root / "ship.state"
        if path.exists() and not self.state_broken:
            state = json.loads(path.read_text())
            if counts := {k: n for k, n in state.items() if isinstance(n, int)}:
                path.write_text(json.dumps(counts))
        for cls in _CLASSES:
            for name in ("head", "lost_tail"):
                (self.root / "recorder" / cls.value / name).unlink(missing_ok=True)

    @rule()
    def prune(self) -> None:
        """As ``openral compliance prune``."""
        doomed = prunable(self.root, self._today())
        kept = unshipped(self.root, doomed)
        doomed = [seg for seg in doomed if seg not in kept]
        assert not (self.state_broken and doomed)
        before = {cls: self._segments(cls) for cls in _CLASSES}
        cli = ComplianceEmitter(log=ComplianceLog(self.root, writer="cli"))
        for seg in doomed:
            floor = RETENTION_FLOOR_DAYS[RetentionClass(seg.parent.name)]
            assert floor is not None
            for record_id in self._ids(seg):
                assert self.day - self.born[record_id] >= floor, "a record inside its retention"
                assert not self.accepted or record_id in self.accepted, "nobody has this record"
            cli.emit(
                InterventionRecord,
                intervention_kind="retention_delete",
                actor=Actor(channel_label="openral compliance prune"),
                channel="system",
                legitimate=True,
                before_digest=last_line_hash(seg),
                diff_ref=str(seg.relative_to(self.root)),
            )
        delete(doomed)
        for cls, segments in before.items():
            left = self._segments(cls)
            assert left == segments[len(segments) - len(left) :], "only the oldest go"

    @invariant()
    def nothing_undelivered_counts_as_shipped(self) -> None:
        if not self.accepted:
            return
        for cls in _CLASSES:
            for seg in self._segments(cls):
                if unshipped(self.root, [seg]) == []:
                    assert set(self._ids(seg)) <= self.accepted

    @invariant()
    def verify_reports_damage_and_only_damage(self) -> None:
        problems = verify(self.root)
        assert self.damaged or problems == []
        assert not self.state_broken or any("ship.state" in p for p in problems)


Robot.TestCase.settings = settings(
    max_examples=80,
    stateful_step_count=25,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow],
)
test_the_log_keeps_its_promises_in_any_order = Robot.TestCase
