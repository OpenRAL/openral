"""StopEpochGate against every arrival order of a stop, the kernel's status and its release.

ADR-0140 (#881 review): DDS orders neither /openral/estop nor /openral/estop_cleared against
/openral/safety_status, so each case is one interleaving a HAL or runner can see. Epochs are
the kernel's (wall-clock seeded); nothing is read back from the gate under test.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest
from openral_core.stop_epoch import (
    KernelStatus,
    StopAcknowledgement,
    StopEpochGate,
    UnansweredReset,
)

BASE = 1_765_000_000_000_000  # a kernel's wall-clock microsecond seed


def _gate() -> StopEpochGate:
    gate = StopEpochGate()
    assert not gate.note_status(latched=False, stop_epoch=BASE)  # the running kernel
    return gate


@pytest.mark.parametrize(
    ("events", "honoured"),
    [
        # Stop 1, the kernel's latch, then its reset: status and release in either order.
        (["stop", ("status", True, 1), ("status", False, 1), ("release", 1)], True),
        (["stop", ("status", True, 1), ("release", 1), ("status", False, 1)], True),
        (["stop", ("release", 1)], True),
        # A late release granted before a newer stop that reached this node.
        (["stop", ("release", 1), "stop", ("release", 1)], False),
        # #881 review: stop 2 overtakes the kernel's older unlatched status and its release.
        (["stop", ("status", True, 1), "stop", ("status", False, 1), ("release", 1)], False),
        (["stop", "stop", ("status", False, 1), ("release", 2)], True),
        # A stop that reached the kernel only: its latched status holds this node.
        ([("status", True, 1), ("release", 0)], False),
        ([("status", True, 1), ("release", 1)], True),
        # Two copies of one press: two counts on both sides.
        (["stop", "stop", ("release", 1)], False),
        (["stop", "stop", ("release", 2)], True),
    ],
)
def test_a_release_is_honoured_only_when_it_covers_every_stop_received(
    events: list[object], honoured: bool
) -> None:
    gate = _gate()
    last = None
    for event in events:
        if event == "stop":
            gate.note_stop()
        elif isinstance(event, tuple) and event[0] == "status":
            gate.note_status(latched=bool(event[1]), stop_epoch=BASE + int(event[2]))
        elif isinstance(event, tuple):
            last = gate.accept_release(BASE + int(event[1]))
    assert last is honoured


_AT = BASE * 1000  # ns: when the kernel latched because its launch is gone
_COPY = _AT + 1_000_000  # the kernel sends its own /openral/estop within 18 ms (measured)


@pytest.mark.parametrize(
    ("events", "counted", "stops"),
    [
        (["status", _COPY], [False], 1),
        (["status", _COPY, "status"], [False], 1),  # its 1 Hz repeat
        (["status", _AT - 200_000], [False], 1),  # a repeat took the place of the first status
        # The copy is lost: a press is a press.
        (["status", _AT + 300_000_000], [True], 2),
        (["status", _AT - 300_000_000], [True], 2),
        (["status", 0], [True], 2),  # nothing says when it was sent
        # A press between the status and the copy: one is taken for the copy, never both.
        (["status", _AT + 500_000, _COPY], [False, True], 2),
        (["status", _AT - 300_000_000, _COPY], [True, False], 2),  # sent before, came between
        # The copy first: counted, so the status has none left to expect.
        ([_COPY, "status"], [True], 1),
        ([_COPY, "status", _COPY + 1], [True, True], 2),
        # Two presses.
        (["status", _COPY, _AT + 300_000_000, _AT + 900_000_000], [False, True, True], 3),
    ],
)
def test_only_the_kernels_own_copy_of_a_launch_gone_stop_does_not_count(
    events: list[object], counted: list[bool], stops: int
) -> None:
    """Reported back as one more stop it would raise the count, and an arm that is being lowered
    for it would fall. In doubt it counts: a swallowed press would be worse."""
    gate = _gate()
    got = []
    for event in events:
        if event == "status":
            gate.note_status(latched=True, stop_epoch=BASE + 1, launch_gone_at_ns=_AT)
        else:
            assert isinstance(event, int)
            got.append(gate.note_stop(sent_ns=event))
    assert got == counted
    assert gate.floor == BASE + stops


def test_the_copy_of_any_other_latch_counts() -> None:
    """Every other stop reason: the kernel's own copy counts as it always did."""
    gate = _gate()
    gate.note_status(latched=True, stop_epoch=BASE + 1)
    assert gate.note_stop(sent_ns=_COPY)
    assert gate.unheard_floor(latched=True) == BASE + 2


def test_a_release_forgets_the_copy() -> None:
    gate = _gate()
    gate.note_status(latched=True, stop_epoch=BASE + 1, launch_gone_at_ns=_AT)
    assert gate.accept_release(BASE + 1)
    assert gate.note_stop(sent_ns=_COPY)


def test_a_newer_latched_status_latches_and_a_republished_old_one_does_not() -> None:
    gate = _gate()
    assert gate.note_status(latched=True, stop_epoch=BASE + 1)
    assert gate.accept_release(BASE + 1)
    assert not gate.note_status(latched=True, stop_epoch=BASE + 1)  # its 1 Hz republish
    assert gate.note_status(latched=True, stop_epoch=BASE + 2)


def test_a_stop_the_kernel_never_counted_is_reported_until_it_counts_it() -> None:
    gate = _gate()
    gate.note_stop()  # the kernel was held up: it never counts this one
    gate.note_stop()  # E-STOP: the kernel counts it as BASE + 1
    gate.note_status(latched=True, stop_epoch=BASE + 1)
    assert not gate.accept_release(BASE + 1)
    assert gate.unheard_floor(latched=True) == BASE + 2
    gate.note_status(latched=True, stop_epoch=BASE + 2)  # the kernel took the report
    assert gate.unheard_floor(latched=True) is None
    assert gate.accept_release(BASE + 2)


def test_a_stop_received_before_any_kernel_is_reported_to_the_first_one() -> None:
    gate = StopEpochGate()
    gate.note_stop()
    gate.note_status(latched=False, stop_epoch=BASE)  # the kernel started after the stop
    assert gate.unheard_floor(latched=True) == BASE + 1
    assert not gate.accept_release(BASE)


def test_only_a_latched_node_reports() -> None:
    gate = _gate()
    assert gate.unheard_floor(latched=True) is None, "the kernel knows this much"
    gate.note_status(latched=False, stop_epoch=5)  # restarted with an earlier clock
    assert gate.unheard_floor(latched=False) is None
    gate.note_stop()
    assert gate.unheard_floor(latched=True) == BASE + 1


def test_a_stop_counts_past_a_latched_status_that_ran_ahead_of_it() -> None:
    """The kernel counted copies this node never got; the next stop is not among them."""
    gate = _gate()
    gate.note_stop()
    gate.note_status(latched=True, stop_epoch=BASE + 20)
    gate.note_stop()  # a new stop, while the release of the first is on its way
    assert not gate.accept_release(BASE + 20)


def test_a_stop_counts_past_a_kernel_restarted_while_another_was_held() -> None:
    gate = _gate()
    gate.note_stop()
    gate.note_status(latched=False, stop_epoch=BASE + 5000)  # restarted: it holds no stop
    gate.note_stop()  # the new kernel missed this one
    assert gate.unheard_floor(latched=True) == BASE + 5001
    assert not gate.accept_release(BASE + 5000)
    assert gate.accept_release(BASE + 5001)


def test_a_kernel_restarted_with_an_earlier_clock_still_acknowledges_a_stop() -> None:
    ack = StopAcknowledgement(KernelStatus(4, False, BASE))
    assert not ack.by(KernelStatus(5, True, 100)), "may predate the stop"
    assert not ack.by(KernelStatus(6, True, 100))
    assert ack.by(KernelStatus(7, True, 101))
    ack = StopAcknowledgement(KernelStatus(4, False, BASE))
    ack.by(KernelStatus(5, False, 100))
    assert ack.by_release(101, "estop_reset")


def test_a_count_that_moved_on_while_nothing_was_held_is_a_stop_the_node_missed() -> None:
    gate = _gate()
    assert not gate.missed_stop(BASE), "the 1 Hz republish"
    assert gate.missed_stop(BASE + 3), "stopped and reset between two statuses"
    gate.note_status(latched=False, stop_epoch=BASE + 3)
    assert not gate.missed_stop(BASE + 3), "told once"
    gate.note_stop()
    assert gate.accept_release(BASE + 4)
    assert not gate.missed_stop(BASE + 4), "this stop was heard"
    assert not StopEpochGate().missed_stop(BASE), "the first count is only the baseline"
    assert not gate.missed_stop(0), "a publisher without the field"


def test_a_status_overtaken_by_the_release_does_not_make_it_a_missed_stop() -> None:
    """CodeRabbit on #926: it was sent before the stop, which this node heard and saw released."""
    gate = _gate()
    gate.note_stop()
    assert gate.accept_release(BASE + 1)
    gate.note_status(latched=False, stop_epoch=BASE)
    assert not gate.missed_stop(BASE + 1), "released already"
    assert gate.missed_stop(BASE + 2), "the next one was missed"
    gate.note_status(latched=False, stop_epoch=BASE + 1)
    assert gate.missed_stop(BASE + 2)


@pytest.mark.parametrize("restarted_at", [BASE - 1, BASE - 5_000_000, 100])
def test_a_stop_of_a_kernel_restarted_with_a_lower_count_is_still_missed(restarted_at: int) -> None:
    gate = _gate()
    gate.note_stop()
    assert gate.accept_release(BASE + 1)
    gate.note_status(latched=False, stop_epoch=restarted_at)
    assert gate.missed_stop(restarted_at + 1)


def test_a_count_that_stays_below_the_release_is_another_kernels() -> None:
    """The first such status may have been overtaken; a second one is not told apart."""
    gate = _gate()
    gate.note_stop()
    assert gate.accept_release(BASE + 1)
    gate.note_status(latched=False, stop_epoch=BASE)
    gate.note_status(latched=False, stop_epoch=BASE)
    assert gate.missed_stop(BASE + 1)


def test_a_restarted_kernel_that_is_latched_from_its_start_has_not_counted_the_stop() -> None:
    """Its count is seconds ahead, and nobody told it of the stop: that must go on."""
    seed = BASE + 3_000_000
    ack = StopAcknowledgement(KernelStatus(4, False, BASE + 2))
    assert not ack.by(KernelStatus(5, True, seed))
    assert not ack.by(KernelStatus(6, True, seed)), "its 1 Hz repeat"
    assert ack.by(KernelStatus(7, True, seed + 1))
    ack = StopAcknowledgement(KernelStatus(4, False, BASE + 2))
    assert ack.by_release(seed + 1, "estop_reset"), "a person released it: no new stop after that"
    ack = StopAcknowledgement(KernelStatus(4, False, BASE))
    assert ack.by(KernelStatus(5, True, BASE + 5000)), "many stops, the same kernel"


def test_a_status_without_the_field_changes_nothing() -> None:
    gate = _gate()
    gate.note_stop()
    assert not gate.note_status(latched=True, stop_epoch=0)
    assert gate.floor == BASE + 1


def test_only_a_newer_latched_status_with_a_higher_count_acknowledges_a_stop() -> None:
    ack = StopAcknowledgement(KernelStatus(4, True, 100))  # latched before the stop
    assert not ack.by(KernelStatus(4, True, 100)), "nothing new was received"
    assert not ack.by(KernelStatus(5, True, 100)), "its 1 Hz repeat: this stop is not counted"
    assert not ack.by(KernelStatus(6, False, 101)), "released since"
    assert ack.by(KernelStatus(7, True, 101))


def test_the_first_status_ever_acknowledges_nothing() -> None:
    """The topic is TRANSIENT_LOCAL: the first sample may be older than the stop."""
    ack = StopAcknowledgement(KernelStatus(0, False, 0))
    assert not ack.by(KernelStatus(1, True, 100))
    assert not ack.by(KernelStatus(2, True, 100))
    assert ack.by(KernelStatus(3, True, 101))


@pytest.mark.parametrize(
    ("statuses", "released"),
    [
        ([], None),  # nothing since the time ran out: the kernel may be dead
        ([(0.9, False, 101)], True),
        ([(0.1, True, 101)], None),  # held up: this one can be from before the reset
        ([(0.1, True, 101), (0.2, False, 101)], True),
        ([(0.1, True, 101), (0.2, True, 101)], None),  # right behind it: no better
        ([(0.1, True, 101), (0.2, True, 101), (1.1, True, 101)], False),
        ([(0.1, True, 102), (1.1, True, 102)], False),  # released, and stopped again
        ([(0.9, False, 100)], None),  # another kernel, with an older clock
        ([(0.9, False, 101 + 1_000_000), (1.9, False, 101 + 1_000_000)], None),  # restarted
        ([(0.9, True, 101 + 1_000_000), (1.9, True, 101 + 1_000_000)], None),
    ],
)
def test_what_a_reset_without_an_answer_did(
    statuses: list[tuple[float, bool, int]], released: bool | None
) -> None:
    timed_out = KernelStatus(9, True, 101)
    reset = UnansweredReset(KernelStatus(4, True, 101), timed_out)
    told = [reset.by(timed_out, 0.0)]
    for received, (at_s, latched, stop_epoch) in enumerate(statuses, start=10):
        told.append(reset.by(KernelStatus(received, latched, stop_epoch), at_s))
    assert told[-1] is released
    assert not any(answer is not None for answer in told[:-1])


def test_a_kernel_that_was_not_stopped_does_not_say_that_a_reset_worked() -> None:
    """A second reset, for a HAL that missed the first release: its release may never go out."""
    asked = KernelStatus(4, False, 101)
    reset = UnansweredReset(asked, asked)
    assert reset.by(KernelStatus(5, False, 101), 0.9) is None
    assert reset.by(KernelStatus(6, False, 101), 1.9) is None


@pytest.mark.parametrize("name", ["DROP_JOG_ACTIVE", "DROP_JOG_REFUSED"])
def test_an_open_jog_session_does_not_say_that_a_reset_worked(name: str) -> None:
    """The kernel is unstopped then because somebody else started to jog, for that jog only."""
    idl = Path(__file__).resolve().parents[3] / "packages/msgs/msg/SafetyStatus.msg"
    found = re.search(rf"^uint8 {name}\s*=\s*(\d+)$", idl.read_text(encoding="utf-8"), re.M)
    assert found is not None
    asked = KernelStatus(4, True, 101)
    reset = UnansweredReset(asked, asked)
    assert reset.by(KernelStatus(5, False, 101, int(found[1])), 0.9) is None
    assert reset.by(KernelStatus(6, False, 101, int(found[1])), 1.9) is None
    assert reset.by(KernelStatus(7, False, 101), 2.9) is True  # the session is over
