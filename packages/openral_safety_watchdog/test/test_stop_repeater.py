"""``StopRepeater`` on a real lifecycle node, against real kernel messages on real DDS.

The real kernel is in ``tests/integration/test_estop_repeats_until_confirmed_live.py``; here the
messages it sends arrive in the orders that are hard to provoke with it.
"""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterator

import pytest

rclpy = pytest.importorskip("rclpy")
pytest.importorskip("openral_msgs")

from openral_msgs.msg import EstopCleared, FailureTrigger, SafetyStatus
from openral_safety_watchdog import stop_repeater
from openral_safety_watchdog._qos import estop_qos, failure_qos, status_qos
from openral_safety_watchdog.stop_repeater import (
    KERNEL_SILENT_S,
    REPEAT_PERIOD_S,
    LastPress,
    StopRepeater,
    _EvidenceReport,
    finish_stop,
)
from rclpy.executors import SingleThreadedExecutor
from std_msgs.msg import Empty


class _Rig:
    """A source node and a kernel's side of the topics, on separate executors."""

    def __init__(self) -> None:
        self.source = rclpy.create_node("stop_repeater_source")
        self.kernel = rclpy.create_node("stop_repeater_kernel_side")
        self.stops: list[float] = []
        self.kernel.create_subscription(
            Empty, "/openral/estop", lambda _: self.stops.append(time.monotonic()), estop_qos()
        )
        self._status = self.kernel.create_publisher(
            SafetyStatus, "/openral/safety_status", status_qos()
        )
        self._cleared = self.kernel.create_publisher(
            EstopCleared, "/openral/estop_cleared", estop_qos()
        )
        self.repeater = StopRepeater(self.source)
        self._executors = []
        for node in (self.source, self.kernel):
            executor = SingleThreadedExecutor()
            executor.add_node(node)
            self._executors.append(executor)
        assert self.spin(
            lambda: (
                self.kernel.count_publishers("/openral/estop") >= 1
                and self._status.get_subscription_count() >= 1
                and self._cleared.get_subscription_count() >= 1
                and self.repeater._publisher.get_subscription_count() >= 1
            ),
            10.0,
        )

    def spin(self, ready: Callable[[], bool], seconds: float, *, source: bool = True) -> bool:
        end = time.monotonic() + seconds
        while not ready() and time.monotonic() < end:
            for executor in self._executors[0 if source else 1 :]:
                executor.spin_once(timeout_sec=0.005)
        return ready()

    def status(self, *, latched: bool, epoch: int) -> None:
        self._status.publish(SafetyStatus(latched=latched, stop_epoch=epoch))

    def cleared(self, epoch: int, reason: str = "estop_reset") -> None:
        self._cleared.publish(EstopCleared(stop_epoch=epoch, reason=reason))

    def known(self, epoch: int, *, latched: bool = False) -> None:
        """The kernel reports ``epoch`` and the source hears it."""
        self.status(latched=latched, epoch=epoch)
        assert self.spin(lambda: self.repeater._status.stop_epoch == epoch, 5.0)


@pytest.fixture
def rig() -> Iterator[_Rig]:
    rclpy.init()
    try:
        rig = _Rig()
        yield rig
        rig.repeater.close()
        rig.source.destroy_node()
        rig.kernel.destroy_node()
    finally:
        rclpy.shutdown()


def test_it_repeats_until_a_latched_status_with_a_newer_epoch(rig: _Rig) -> None:
    rig.known(100, latched=True)  # latched by an older stop: not a confirmation of this one
    rig.repeater.stop()
    assert rig.spin(lambda: len(rig.stops) >= 3, 3.0)
    rig.status(latched=True, epoch=100)  # its 1 Hz repeat
    rig.spin(lambda: False, 0.5)
    assert rig.repeater.pending
    rig.status(latched=True, epoch=101)
    assert rig.spin(lambda: not rig.repeater.pending, 3.0)
    sent = len(rig.stops)
    rig.spin(lambda: False, 5 * REPEAT_PERIOD_S)
    assert len(rig.stops) == sent


def test_a_source_that_hears_no_kernel_says_so_before_it_is_needed(
    rig: _Rig, capfd: pytest.CaptureFixture[str]
) -> None:
    """It may run on another ROS graph than the robot: it must not look armed."""

    def said(text: str) -> bool:
        heard.append("".join(capfd.readouterr()))
        return text in "".join(heard)

    heard: list[str] = []
    rig.known(100)
    assert not rig.spin(lambda: said("safety.no_kernel_heard"), 0.8 * KERNEL_SILENT_S)
    assert rig.spin(lambda: said("safety.no_kernel_heard"), KERNEL_SILENT_S)
    assert said("OPENRAL_ALLOW_NETWORK_ROS: 1 for a robot you opened to the network")
    assert "openral deploy env" in "".join(heard)
    rig.status(latched=False, epoch=100)
    assert rig.spin(lambda: said("safety.kernel_heard"), 3.0)
    assert not rig.stops  # it says so; it stops nothing


def test_a_restarted_kernel_has_not_counted_the_stop(rig: _Rig) -> None:
    rig.known(100)
    rig.repeater.stop()
    rig.status(latched=False, epoch=5_000_000)  # seeded from a later wall clock, not latched
    rig.cleared(5_000_000, "not_latched")
    sent = len(rig.stops)
    assert rig.spin(lambda: len(rig.stops) >= sent + 3, 3.0)
    assert rig.repeater.pending


def test_it_knows_when_the_kernel_released_the_robot_since_the_stop(rig: _Rig) -> None:
    repeater = rig.repeater
    rig.known(100)
    repeater.stop()
    rig.status(latched=False, epoch=100)  # sent before the kernel heard the stop
    rig.spin(lambda: False, 0.3)
    assert not repeater.released
    rig.known(101, latched=True)
    assert not repeater.released
    rig.status(latched=False, epoch=101)
    assert rig.spin(lambda: repeater.released, 5.0)

    repeater.stop()  # the next one counts anew; its release is heard on the other topic only
    assert not repeater.released
    rig.cleared(102)
    assert rig.spin(lambda: repeater.released, 5.0)


def test_a_restarted_kernel_that_is_latched_has_not_counted_the_stop_either(rig: _Rig) -> None:
    """It came up latched by its stop record: once that is reset, only this stop holds."""
    rig.known(100)
    rig.repeater.stop()
    rig.status(latched=True, epoch=5_000_000)
    sent = len(rig.stops)
    assert rig.spin(lambda: len(rig.stops) >= sent + 3, 3.0)
    assert rig.repeater.pending
    rig.status(latched=True, epoch=5_000_001)
    assert rig.spin(lambda: not rig.repeater.pending, 3.0)


def test_a_source_that_was_held_up_does_not_undo_a_reset(rig: _Rig) -> None:
    """The latch and the reset both happened while the node did not run: no repeat on waking."""
    rig.known(100)
    rig.repeater.stop()
    assert rig.spin(lambda: len(rig.stops) == 1, 3.0, source=False)
    rig.status(latched=True, epoch=101)
    rig.cleared(101)
    rig.status(latched=False, epoch=101)  # KEEP_LAST=1: the latched one is gone
    rig.spin(lambda: False, 1.0, source=False)
    rig.spin(lambda: False, 5 * REPEAT_PERIOD_S)
    assert not rig.repeater.pending
    assert len(rig.stops) == 1


def test_a_node_that_is_always_late_still_repeats(rig: _Rig) -> None:
    rig.known(100)
    rig.repeater.stop()
    for _ in range(4):
        time.sleep(4 * REPEAT_PERIOD_S)
        rig.spin(lambda: False, 0.02)
    rig.spin(lambda: False, 0.05, source=False)
    assert len(rig.stops) >= 3


def test_a_press_whose_evidence_cannot_be_built_still_stops_the_robot(rig: _Rig) -> None:
    """Who pressed matters less than the stop: it is asked for after the stop went out."""

    def evidence() -> object:
        raise RuntimeError("no such parameter")

    finish_stop(rig.repeater, last_look=lambda: LastPress("pressed while ending", evidence))
    assert rig.spin(lambda: len(rig.stops) > 1, 5.0), "the stop went out, and was repeated"


def test_a_repeat_of_a_reported_press_goes_out_while_ending_without_a_report(
    rig: _Rig, capfd: pytest.CaptureFixture[str]
) -> None:
    reports: list[FailureTrigger] = []
    rig.kernel.create_subscription(
        FailureTrigger, "/openral/failure/safety", reports.append, failure_qos()
    )
    finish_stop(rig.repeater, last_look=lambda: LastPress("pressed while ending", None))
    assert rig.spin(lambda: len(rig.stops) > 1, 5.0), "the stop went out, and was repeated"
    rig.spin(lambda: False, 0.5)
    assert reports == []
    assert "stop_evidence_lost" not in capfd.readouterr().err


_READER = """
import rclpy
from openral_msgs.msg import FailureTrigger
from openral_safety_watchdog._qos import failure_qos
rclpy.init(); node = rclpy.create_node("evidence_reader")
node.create_subscription(FailureTrigger, "/openral/failure/safety",
    lambda m: print("HEARD " + m.evidence_json, flush=True), failure_qos())
rclpy.spin(node)
"""


def _first_line(reader: subprocess.Popen[str], seconds: float) -> str:
    """What it says next, or what it had said when the time is up and it is killed."""
    assert reader.stdout is not None
    guard = threading.Timer(seconds, reader.kill)
    guard.start()
    try:
        return reader.stdout.readline()
    finally:
        guard.cancel()


@pytest.mark.parametrize("comes_back", [True, False])
def test_evidence_is_not_done_until_its_reader_has_it(
    rig: _Rig, comes_back: bool, capfd: pytest.CaptureFixture[str]
) -> None:
    """A reader that is held up for a moment: DDS's own wait for it ends with ``False``."""
    press = LastPress("pressed", lambda: FailureTrigger(evidence_json="who"))
    report = _EvidenceReport(rig.source, press, {})
    reader = subprocess.Popen(
        [sys.executable, "-c", _READER], stdout=subprocess.PIPE, text=True, env=dict(os.environ)
    )
    try:
        found = report._publisher.get_subscription_count
        assert rig.spin(lambda: found() == 1, 20.0)
        reader.send_signal(signal.SIGSTOP)
        # Its other threads run on until its main thread gets the CPU: up to 0.6 s, measured.
        assert os.WIFSTOPPED(os.waitpid(reader.pid, os.WUNTRACED)[1])
        for _ in range(20):  # twice as long as it waits for further readers
            assert not report.delivered(), f"nobody can have it yet\n{capfd.readouterr().err}"
            rig.spin(lambda: False, 0.05)
        if comes_back:
            reader.send_signal(signal.SIGCONT)
            assert rig.spin(report.delivered, 10.0)
        report.close()
        assert ("safety.stop_evidence_lost" in capfd.readouterr().err) != comes_back
        said = _first_line(reader, 20.0) if comes_back else ""
        rig.spin(lambda: False, 0.5)  # for one that should not come
    finally:
        reader.kill()
    said += reader.communicate()[0]
    assert said.count("HEARD who") == comes_back  # once, not again


def test_a_reader_found_at_the_last_moment_still_gets_the_evidence(rig: _Rig) -> None:
    """Fast DDS found one after up to 3.5 s of the 4 s (measured, loaded machine)."""
    report = _EvidenceReport(rig.source, LastPress("pressed", FailureTrigger), {})
    assert not report.delivered(), "nobody is there"
    heard: list[FailureTrigger] = []
    rig.kernel.create_subscription(
        FailureTrigger, "/openral/failure/safety", heard.append, failure_qos()
    )
    assert rig.spin(lambda: report._publisher.get_subscription_count() == 1, 20.0)
    report.close()
    assert rig.spin(lambda: len(heard) == 1, 5.0)


def test_a_reader_that_is_listed_but_never_connected_is_named(
    rig: _Rig, capfd: pytest.CaptureFixture[str]
) -> None:
    """It asks for another QoS, so DDS gives it nothing. It does not hold up the others either."""
    heard = _listen(rig)
    deaf = rclpy.create_node("deaf_reader")
    latched = status_qos()  # what a volatile publisher does not offer
    deaf.create_subscription(FailureTrigger, "/openral/failure/safety", lambda _: None, latched)
    there = rig.source.count_subscribers
    assert rig.spin(lambda: there("/openral/failure/safety") == 2, 20.0)
    report = _EvidenceReport(rig.source, LastPress("pressed", FailureTrigger), {})
    assert rig.spin(report.delivered, 10.0), "it waited for one that never comes"
    report.close()
    assert rig.spin(lambda: len(heard) == 1, 5.0)
    deaf.destroy_node()
    names = f"/deaf_reader, /{rig.kernel.get_name()}"
    said = capfd.readouterr().err
    assert f"evidence_lost error=1 of its readers not connected: among {names}" in said


def _listen(rig: _Rig) -> list[FailureTrigger]:
    """A reader on a node of its own; it is there when this returns."""
    heard: list[FailureTrigger] = []
    before = rig.source.count_subscribers("/openral/failure/safety")
    rig.kernel.create_subscription(
        FailureTrigger, "/openral/failure/safety", heard.append, failure_qos()
    )
    there = rig.source.count_subscribers
    assert rig.spin(lambda: there("/openral/failure/safety") > before, 20.0)
    return heard


@pytest.mark.wall_clock
def test_the_evidence_waits_for_a_reader_that_the_ended_node_knew(
    rig: _Rig, capfd: pytest.CaptureFixture[str]
) -> None:
    """Told apart by endpoint, not by number: a reader left over does not stand in for it."""
    _listen(rig)  # a leftover, there from the start
    press = LastPress("pressed", FailureTrigger)
    report = _EvidenceReport(rig.source, press, {b"dead": "/recorder"})
    assert not rig.spin(report.delivered, 2.0), "nothing is latched yet that it could explain"
    started = time.monotonic()
    assert rig.spin(lambda: report.delivered(confirmed=True), 10.0)
    waited = time.monotonic() - started
    # The recorder gives a latch 2 s to be explained: a dead reader must not use them up.
    assert 1.4 < waited < 2.0, waited
    report.close()
    said = capfd.readouterr().err
    assert "safety.stop_evidence_lost error=sent before it was found by /recorder" in said


def test_a_reader_that_comes_after_the_evidence_is_named(
    rig: _Rig, capfd: pytest.CaptureFixture[str]
) -> None:
    heard = _listen(rig)
    report = _EvidenceReport(rig.source, LastPress("pressed", FailureTrigger), {})
    assert rig.spin(report.delivered, 10.0)
    late = _listen(rig)
    report.close()
    rig.spin(lambda: False, 0.5)
    assert (len(heard), len(late)) == (1, 0), "one press is reported once"
    assert "error=sent before it was found by /" in capfd.readouterr().err


def test_a_source_notes_who_reads_the_evidence_while_no_stop_is_pending(rig: _Rig) -> None:
    _listen(rig)
    there = [f"/{rig.kernel.get_name()}"]
    assert rig.spin(lambda: list(rig.repeater._evidence_readers.values()) == there, 5.0)


@pytest.mark.parametrize("budget_s", [None, 1.0], ids=["slow-to-connect", "budget-used-up"])
def test_a_kernel_that_is_slow_to_connect_still_gets_the_stop_of_an_ended_source(
    rig: _Rig,
    budget_s: float | None,
    monkeypatch: pytest.MonkeyPatch,
    capfd: pytest.CaptureFixture[str],
) -> None:
    """On a loaded host the finisher took up to 4.12 s to reach the kernel. When what came before
    it (a last look that hung) has used up the shared budget, it keeps its own few seconds."""
    if budget_s is not None:
        monkeypatch.setattr(stop_repeater, "FINISH_BY_S", budget_s)
    connects_after_s = 5.0 if budget_s is None else 2.5
    context = rclpy.Context()
    context.init()
    kernel = rclpy.create_node("slow_kernel", context=context)
    executor = SingleThreadedExecutor(context=context)
    executor.add_node(kernel)
    stops: list[float] = []

    def run() -> None:
        time.sleep(connects_after_s)
        status = kernel.create_publisher(SafetyStatus, "/openral/safety_status", status_qos())

        def on_stop(_: Empty) -> None:
            stops.append(time.monotonic())  # the real kernel counts every repeat too
            status.publish(SafetyStatus(latched=True, stop_epoch=100 + len(stops)))

        kernel.create_subscription(Empty, "/openral/estop", on_stop, estop_qos())
        while thread_runs.is_set():
            executor.spin_once(timeout_sec=0.05)

    thread_runs = threading.Event()
    thread_runs.set()
    thread = threading.Thread(target=run)
    thread.start()
    try:
        finish_stop(rig.repeater, last_look=lambda: LastPress("pressed while ending", lambda: None))
        assert stops, "the kernel never got the stop"
        assert "safety.stop_abandoned" not in capfd.readouterr().err
    finally:
        thread_runs.clear()
        thread.join()
        kernel.destroy_node()
        context.shutdown()
