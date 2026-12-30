"""An SO-100/SO-101 arm sinks instead of falling when its HAL dies, and torque goes off for sure.

The real torque watcher and the real lowering process, on a serial device that answers the Feetech
protocol (``FakeFeetechSerial``). The bound is the watcher's: the lowering process may hang, be
stopped or die, and nothing here depends on it.
"""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path

import pytest
from openral_hal import feetech_lowering, feetech_torque_watcher
from openral_hal.feetech_torque_watcher import (
    LOWER_LIMIT_S,
    FeetechTorqueWatcher,
    release_port,
    take_port,
)

from tests.unit.fakes.fake_feetech_serial import (
    TORQUE_ENABLE_ADDR,
    TORQUE_LIMIT_ADDR,
    FakeFeetechSerial,
)

pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="pty + pidfd are Linux-only")

_IDS = (1, 2, 3, 4, 5, 6)
_ARM = _IDS[:-1]
_GRIPPER = 6
_GOAL_ADDR = 42
_PRESENT_ADDR = 56
_AT_ONCE_S = 1.0  # a cut takes some milliseconds; the rest is for a busy machine
_BOUND_S = LOWER_LIMIT_S + _AT_ONCE_S

# A stand-in HAL process that arms the watcher as SO100FollowerHAL does, then says what stdin says.
_HAL = """
import importlib.util, sys
import structlog
structlog.configure(logger_factory=structlog.PrintLoggerFactory(file=sys.stderr))
spec = importlib.util.spec_from_file_location("watcher", sys.argv[1])
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
w = mod.FeetechTorqueWatcher.spawn(sys.argv[2], [1, 2, 3, 4, 5, 6], 1000000, lower_ids=range(1, 6))
print(w.proc.pid, flush=True)
for word in sys.stdin:
    if word.strip() == "look_rarely":
        mod._EXIT_POLL_S = 5.0
    else:
        getattr(w, word.strip())()
    print("said", flush=True)
"""


@pytest.fixture
def bus() -> Iterator[FakeFeetechSerial]:
    fake = FakeFeetechSerial(servo_ids=_IDS)
    for sid in _IDS:
        fake.set_word(sid, _PRESENT_ADDR, 2000 + sid)
    yield fake
    fake.close()


@contextmanager
def _armed(bus: FakeFeetechSerial) -> Iterator[tuple[subprocess.Popen[bytes], int, int]]:
    """A HAL process, its watcher's pid and the pid of the lowering process."""
    hal = subprocess.Popen(  # reason: fixed argv
        [sys.executable, "-c", _HAL, feetech_torque_watcher.__file__, bus.path],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
    )
    lowerer = None
    try:
        assert hal.stdout is not None
        watcher = int(hal.stdout.readline())
        lowerer = int(Path(f"/proc/{watcher}/task/{watcher}/children").read_text())
        yield hal, watcher, lowerer
    finally:
        hal.kill()
        hal.wait()
        if lowerer is not None:
            assert _until(lambda: not _runs(lowerer), 2), "the lowering process is left over"
            # It opens the port by its path, which the next test's bus may get.
            assert _until(lambda: not _runs(watcher), 15), "the watcher is left over"


def _say(hal: subprocess.Popen[bytes], word: str) -> None:
    assert hal.stdin is not None and hal.stdout is not None
    hal.stdin.write(f"{word}\n".encode())
    hal.stdin.flush()
    assert hal.stdout.readline() == b"said\n"


def _runs(pid: int) -> bool:
    try:
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0] != "Z"
    except (FileNotFoundError, ProcessLookupError):
        return False


def _until(reached: Callable[[], bool], timeout_s: float) -> bool:
    deadline = time.monotonic() + timeout_s
    while not reached():
        if time.monotonic() > deadline:
            return False
        time.sleep(0.005)
    return True


def _on(bus: FakeFeetechSerial) -> int:
    return sum(bus.torque(sid) for sid in bus.servo_ids)


def _limits(bus: FakeFeetechSerial) -> list[int]:
    return [bus.word(sid, TORQUE_LIMIT_ADDR) for sid in _ARM]


def _lowering(bus: FakeFeetechSerial) -> bool:
    return _until(lambda: max(_limits(bus)) <= 350, 2)


def test_a_killed_hal_lets_the_arm_sink_and_then_cuts(bus: FakeFeetechSerial) -> None:
    seen: list[list[int]] = []
    with _armed(bus) as (hal, watcher, _):
        hal.kill()
        died = time.monotonic()
        while _on(bus) == 6 and time.monotonic() - died < _BOUND_S:
            assert bus.word(_GRIPPER, TORQUE_LIMIT_ADDR) == 1000, "the gripper lets go early"
            seen.append(_limits(bus))
            time.sleep(0.01)
        assert _until(lambda: _on(bus) == 0, 0.5)
        took = time.monotonic() - died
        assert _until(lambda: not _runs(watcher), 2)
    assert 4.0 < took < _BOUND_S
    first = next(i for i, limits in enumerate(seen) if max(limits) <= 350)
    assert first * 0.01 < 1.0
    for joint in zip(*seen, strict=True):
        assert list(joint) == sorted(joint, reverse=True), "a limit went up"
        steps = [a - b for a, b in zip(joint[first:], joint[first + 1 :], strict=False)]
        assert max(steps) < 60, "that is a drop, not a ramp"
        assert joint[-1] < 60
    assert [bus.word(sid, _GOAL_ADDR) for sid in _ARM] == [2000 + sid for sid in _ARM]
    assert _limits(bus) == [1000] * 5  # for the next deploy


def test_late_answers_do_not_end_the_lowering(bus: FakeFeetechSerial) -> None:
    with _armed(bus) as (hal, _, _):
        bus.late_every = 26  # the first one answers a write whose value is then read back
        died = time.monotonic()
        hal.kill()
        assert _until(lambda: _on(bus) == 0, _BOUND_S)
        assert time.monotonic() - died > feetech_lowering.RAMP_S, "cut early"
        assert _until(lambda: _limits(bus) == [1000] * 5, 1), "the old limits are not back"


def test_a_limit_that_was_low_is_never_raised(bus: FakeFeetechSerial) -> None:
    bus.set_word(2, TORQUE_LIMIT_ADDR, 120)
    top = 0
    with _armed(bus) as (hal, _, _pid):
        hal.kill()
        while _on(bus) == 6:
            top = max(top, bus.word(2, TORQUE_LIMIT_ADDR))
            time.sleep(0.005)
    assert _until(lambda: _on(bus) == 0, 0.5)
    assert top == 120
    assert _until(lambda: _limits(bus) == [1000, 120, 1000, 1000, 1000], 1)


def test_a_servo_without_torque_stays_without(bus: FakeFeetechSerial) -> None:
    bus.registers[3][TORQUE_ENABLE_ADDR] = 0
    with _armed(bus) as (hal, watcher, _):
        hal.kill()
        while _runs(watcher):
            assert bus.torque(3) == 0
            time.sleep(0.005)
    assert _on(bus) == 0
    assert (3, _GOAL_ADDR) not in {(sid, addr) for sid, addr, _ in bus.writes}


@pytest.mark.parametrize("when", ["before", "halfway"])
def test_a_stopped_lowering_process_does_not_hold_up_the_cut(
    bus: FakeFeetechSerial, when: str
) -> None:
    """SIGSTOP: it neither goes on nor ends, as a hung one. Only the watcher's timer is left."""
    with _armed(bus) as (hal, _, lowerer):
        if when == "before":
            os.kill(lowerer, signal.SIGSTOP)
        hal.kill()
        died = time.monotonic()
        if when == "halfway":
            assert _until(lambda: max(_limits(bus)) < 200, 4)
            os.kill(lowerer, signal.SIGSTOP)
        assert _until(lambda: _on(bus) == 0, _BOUND_S)
        assert time.monotonic() - died > LOWER_LIMIT_S - 0.5
        assert _until(lambda: not _runs(lowerer), 1), "it could go on after the cut"


def test_a_lowering_process_that_dies_means_a_cut_at_once(bus: FakeFeetechSerial) -> None:
    with _armed(bus) as (hal, _, lowerer):
        hal.kill()
        assert _lowering(bus)
        os.kill(lowerer, signal.SIGKILL)
        assert _until(lambda: _on(bus) == 0, _AT_ONCE_S)


def test_a_lowering_process_that_died_before_means_a_cut_at_once(bus: FakeFeetechSerial) -> None:
    with _armed(bus) as (hal, _, lowerer):
        os.kill(lowerer, signal.SIGKILL)
        hal.kill()
        assert _until(lambda: _on(bus) == 0, _AT_ONCE_S)


def test_without_its_watcher_the_lowering_process_still_cuts(bus: FakeFeetechSerial) -> None:
    with _armed(bus) as (hal, watcher, _):
        hal.kill()
        assert _lowering(bus)
        os.kill(watcher, signal.SIGKILL)
        assert _until(lambda: _on(bus) == 0, _BOUND_S)


def test_a_limit_that_does_not_take_means_a_cut_at_once(bus: FakeFeetechSerial) -> None:
    bus.stuck = frozenset({TORQUE_LIMIT_ADDR})
    with _armed(bus) as (hal, _, _pid):
        hal.kill()
        assert _until(lambda: _on(bus) == 0, _AT_ONCE_S)


@pytest.mark.parametrize("when", ["before", "halfway"])
def test_a_bus_that_goes_silent_is_cut_when_it_answers_again(
    bus: FakeFeetechSerial, when: str
) -> None:
    """The lowering is over by then; the watcher goes on trying to cut."""
    with _armed(bus) as (hal, watcher, lowerer):
        bus.silent = when == "before"
        hal.kill()
        if when == "halfway":
            assert _lowering(bus)
            time.sleep(1)
            bus.silent = True
        assert _until(lambda: not _runs(lowerer), _BOUND_S)
        time.sleep(2.0)
        assert _on(bus) == 6 and _runs(watcher)
        bus.silent = False
        assert _until(lambda: _on(bus) == 0, _AT_ONCE_S)
        assert _until(lambda: not _runs(watcher), 2)


def test_a_hal_that_hangs_after_asking_for_the_lowering_does_not_leave_the_arm_on(
    bus: FakeFeetechSerial,
) -> None:
    """The servos are silent meanwhile. The HAL would have looked after the watcher now and then."""
    with _armed(bus) as (hal, _, lowerer):
        bus.silent = True
        _say(hal, "lower")
        os.kill(hal.pid, signal.SIGSTOP)
        assert _until(lambda: not _runs(lowerer), _BOUND_S)
        time.sleep(3.0)
        hal.kill()
        hal.wait()
        bus.silent = False
        assert _until(lambda: _on(bus) == 0, _AT_ONCE_S)


def test_a_hal_that_dies_just_after_its_watcher_left_does_not_leave_the_arm_on(
    bus: FakeFeetechSerial,
) -> None:
    """The HAL asked for a cut, which was not proven, and has not seen the answer yet."""
    with _armed(bus) as (hal, watcher, _):
        bus.silent = True
        _say(hal, "look_rarely")
        assert hal.stdin is not None
        hal.stdin.write(b"cut\n")
        hal.stdin.flush()
        assert _until(lambda: not _runs(watcher), 4)
        hal.kill()
        hal.wait()
        bus.silent = False
        assert _until(lambda: _on(bus) == 0, _AT_ONCE_S)


def test_a_hal_asks_for_the_lowering_and_a_later_stop_cuts_at_once(bus: FakeFeetechSerial) -> None:
    watcher = FeetechTorqueWatcher.spawn(bus.path, _IDS, 1_000_000, lower_ids=_ARM)
    watcher.lower()
    assert _lowering(bus)
    time.sleep(0.5)
    assert _on(bus) == 6 and watcher.alive
    pressed = time.monotonic()
    assert watcher.stop(clean=False) == 0  # this process is the HAL: it was not killed
    assert time.monotonic() - pressed < _AT_ONCE_S
    assert _on(bus) == 0


@pytest.mark.parametrize("lowers", [False, True])
def test_a_hung_watcher_is_replaced_by_the_hal(bus: FakeFeetechSerial, lowers: bool) -> None:
    """And neither it nor its lowering process, stopped halfway, writes when it could go on."""
    watcher = FeetechTorqueWatcher.spawn(bus.path, _IDS, 1_000_000, lower_ids=_ARM)
    lowerer = int(Path(f"/proc/{watcher.proc.pid}/task/{watcher.proc.pid}/children").read_text())
    if lowers:
        watcher.lower()
        assert _lowering(bus)
    for pid in (lowerer, watcher.proc.pid):
        os.kill(pid, signal.SIGSTOP)
    pressed = time.monotonic()
    assert watcher.cut(timeout_s=0.5)
    assert time.monotonic() - pressed < _AT_ONCE_S
    assert _on(bus) == 0 and not watcher.alive
    assert _until(lambda: not _runs(lowerer), 1)
    writes = len(bus.writes)
    time.sleep(0.3)
    assert len(bus.writes) == writes


def test_the_hal_may_die_while_the_arm_is_lowered(bus: FakeFeetechSerial) -> None:
    """One death, one lowering: it neither starts again nor is cut short."""
    with _armed(bus) as (hal, _, _pid):
        _say(hal, "lower")
        asked = time.monotonic()
        assert _until(lambda: max(_limits(bus)) < 200, 4)
        hal.kill()
        while _on(bus) == 6:
            assert max(_limits(bus)) < 200
            time.sleep(0.005)
        assert 4.0 < time.monotonic() - asked < _BOUND_S


def test_after_a_pressed_stop_a_dead_hal_is_no_reason_to_wait(bus: FakeFeetechSerial) -> None:
    """The HAL took the stop, hung in the bus and was killed."""
    with _armed(bus) as (hal, _, _pid):
        _say(hal, "no_lowering")
        hal.kill()
        assert _until(lambda: _on(bus) == 0, _AT_ONCE_S)
    assert TORQUE_LIMIT_ADDR not in {addr for _, addr, _ in bus.writes}


def test_a_clean_stop_ends_the_lowering_process_too(bus: FakeFeetechSerial) -> None:
    watcher = FeetechTorqueWatcher.spawn(bus.path, _IDS, 1_000_000, lower_ids=_ARM)
    pid = watcher.proc.pid
    lowerer = int(Path(f"/proc/{pid}/task/{pid}/children").read_text())
    assert watcher.stop(clean=True) == 0
    assert _until(lambda: not _runs(lowerer), 1)
    assert bus.writes == []


def test_nobody_gets_the_port_while_the_arm_is_lowered(bus: FakeFeetechSerial) -> None:
    release_port(take_port(bus.path))
    watcher = FeetechTorqueWatcher.spawn(bus.path, _IDS, 1_000_000, lower_ids=_ARM)
    watcher.lower()
    assert _lowering(bus)
    with pytest.raises(BlockingIOError):
        take_port(bus.path)
    watcher.stop(clean=False)
    release_port(take_port(bus.path))


@pytest.mark.parametrize("start", [0, 60, 350, 1000])
def test_the_ramp_only_goes_down(start: int) -> None:
    ramp = [feetech_lowering.ramp_limit(start, t / 100) for t in range(500)]
    assert ramp == sorted(ramp, reverse=True)
    assert ramp[0] == min(start, 350) and ramp[-1] == 0


def test_the_ramp_and_the_cut_fit_into_the_watchers_limit() -> None:
    assert feetech_lowering.RAMP_S + 0.5 < LOWER_LIMIT_S
    assert feetech_lowering._LIFE_S <= LOWER_LIMIT_S
