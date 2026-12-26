"""Out-of-process Feetech torque watcher (issue #545, hazard-log Entry 081).

The watcher is a real separate process talking to a serial device; the only
double is the device itself (``FakeFeetechSerial``, a pty that answers the
Feetech protocol). The HAL process it guards is a real child that gets a real
SIGKILL.
"""

from __future__ import annotations

import contextlib
import os
import select
import signal
import subprocess
import sys
import termios
import time
from collections.abc import Iterator
from pathlib import Path

import pytest
from openral_hal import feetech_torque_watcher
from openral_hal.feetech_torque_watcher import FeetechTorqueWatcher
from openral_hal.so100_follower import SO100FollowerHAL
from openral_hal.so100_sim import SO100DigitalTwin, SO100DigitalTwinConfig

from tests.unit.fakes.fake_feetech_serial import TORQUE_ENABLE_ADDR, FakeFeetechSerial

pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="pty + pidfd are Linux-only")

_IDS = (1, 2, 3, 4, 5, 6)
_BAUD = 1_000_000
# Generous CI bound; the measured figure is in the HAL README.
_CUT_BOUND_S = 2.0

# A stand-in HAL process: arms the watcher exactly as SO100FollowerHAL.connect
# does, reports the watcher pid, then idles until killed. The module is loaded
# by path so the child skips the multi-second ``openral_hal`` package import.
_HAL_CHILD = """
import importlib.util, sys, time
import structlog
structlog.configure(logger_factory=structlog.PrintLoggerFactory(file=sys.stderr))
spec = importlib.util.spec_from_file_location("watcher", sys.argv[1])
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
w = mod.FeetechTorqueWatcher.spawn(sys.argv[2], [int(i) for i in sys.argv[3].split(",")], 1000000)
print(w.proc.pid, flush=True)
time.sleep(60)
"""


@pytest.fixture
def bus() -> Iterator[FakeFeetechSerial]:
    fake = FakeFeetechSerial(servo_ids=_IDS, initial_torque=1)
    yield fake
    fake.close()


def _is_running(pid: int) -> bool:
    """False once ``pid`` is gone or a zombie awaiting its (re)parent's reap."""
    try:
        with open(f"/proc/{pid}/stat") as f:
            return f.read().rsplit(")", 1)[1].split()[0] != "Z"
    except (FileNotFoundError, ProcessLookupError):  # reason: reaped mid-read
        return False


def _exits_within(pid: int, timeout_s: float = 2.0) -> bool:
    """Whether ``pid`` exits in time: a process closes its stderr a moment before it is gone."""
    deadline = time.monotonic() + timeout_s
    while _is_running(pid):
        if time.monotonic() > deadline:
            return False
        time.sleep(0.01)
    return True


def _read_until_eof(stream: object, timeout_s: float) -> bytes:
    fd = stream.fileno()  # type: ignore[attr-defined]  # reason: any pipe file
    out = b""
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        ready, _, _ = select.select([fd], [], [], deadline - time.monotonic())
        if not ready:
            break
        chunk = os.read(fd, 4096)
        if not chunk:
            return out
        out += chunk
    raise AssertionError(f"watcher still running after {timeout_s} s; output so far: {out!r}")


def test_sigkill_of_the_hal_process_cuts_torque_on_every_servo(bus: FakeFeetechSerial) -> None:
    hal = subprocess.Popen(  # reason: fixed argv
        [
            sys.executable,
            "-c",
            _HAL_CHILD,
            feetech_torque_watcher.__file__,
            bus.path,
            ",".join(map(str, _IDS)),
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    try:
        assert hal.stdout is not None and hal.stderr is not None
        watcher_pid = int(hal.stdout.readline())
        assert all(bus.torque(i) == 1 for i in _IDS)
        t0 = time.monotonic()
        hal.send_signal(signal.SIGKILL)
        # The watcher inherited the child's stderr: EOF there == watcher exited.
        log = _read_until_eof(hal.stderr, _CUT_BOUND_S)
        elapsed = time.monotonic() - t0
    finally:
        hal.kill()
        hal.wait()
    assert [bus.torque(i) for i in _IDS] == [0] * len(_IDS), log
    assert b"hal.torque_watcher.torque_off" in log and b"parent_died" in log, log
    assert elapsed < _CUT_BOUND_S
    assert _exits_within(watcher_pid)
    # Only Torque_Enable=0 ever reached the bus.
    assert {(addr, value) for _, addr, value in bus.writes} == {(TORQUE_ENABLE_ADDR, 0)}


def _full_pipe() -> tuple[int, int]:
    """A pipe whose reader never reads and that takes no further byte: a write blocks."""
    reader, writer = os.pipe()
    os.set_blocking(writer, False)
    with contextlib.suppress(BlockingIOError):
        while True:
            os.write(writer, b"x" * 4096)
    with contextlib.suppress(BlockingIOError):
        while True:
            os.write(writer, b"x")
    os.set_blocking(writer, True)
    return reader, writer


@pytest.mark.parametrize("stderr", ["reader gone", "pipe full", "closed"])
@pytest.mark.parametrize("ends", ["killed", "drops the pipe"])
def test_torque_is_cut_when_nobody_reads_the_log(
    bus: FakeFeetechSerial, ends: str, stderr: str
) -> None:
    """The log goes to ``ros2 launch``, which may be gone or hang when the HAL dies."""
    reader, writer = _full_pipe() if stderr == "pipe full" else os.pipe()
    if stderr == "reader gone":
        os.close(reader)
    code = _HAL_CHILD if ends == "killed" else _HAL_HOLDING_PORT
    # The stand-in HAL must not fall over its own log line: it logs to a file instead.
    code = code.replace("file=sys.stderr", "file=open(os.devnull, 'w')")
    hal = subprocess.Popen(  # reason: fixed argv
        [
            *("sh", "-c", 'exec "$@" 2>&-' if stderr == "closed" else 'exec "$@"', "sh"),
            *(sys.executable, "-c", "import os\n" + code),
            *(feetech_torque_watcher.__file__, bus.path, ",".join(map(str, _IDS)), "shared"),
        ],
        stdout=subprocess.PIPE,
        stderr=writer,
    )
    os.close(writer)
    try:
        assert hal.stdout is not None
        watcher_pid = int(hal.stdout.readline())
        if ends == "killed":
            hal.send_signal(signal.SIGKILL)
        assert hal.wait(timeout=5) == -signal.SIGKILL
        assert _exits_within(watcher_pid, _CUT_BOUND_S), "the watcher hangs"
    finally:
        hal.kill()
        hal.wait()
        if stderr != "reader gone":
            os.close(reader)
    assert [bus.torque(i) for i in _IDS] == [0] * len(_IDS)
    # No log text reached the servos either.
    assert {(addr, value) for _, addr, value in bus.writes} == {(TORQUE_ENABLE_ADDR, 0)}
    assert bus.text_on_the_bus() == b""


@pytest.mark.parametrize("text", [b"log\n", b"\xff", b"\xff\xff", b"log\xff"])
def test_the_fake_bus_reports_text_after_the_last_packet(
    bus: FakeFeetechSerial, text: bytes
) -> None:
    """The watcher logs after the cut, so stray log text would come last."""
    assert set(feetech_torque_watcher.cut_torque(bus.path, _IDS, _BAUD).values()) == {"torque_off"}
    assert bus.text_on_the_bus() == b""
    with open(bus.path, "wb", buffering=0) as port:
        port.write(text)
    assert bus.text_on_the_bus() == text


@pytest.mark.parametrize("signum", [signal.SIGTERM, signal.SIGQUIT, signal.SIGINT, signal.SIGHUP])
def test_a_signal_does_not_disarm_the_watcher(
    bus: FakeFeetechSerial, signum: signal.Signals
) -> None:
    """A service manager sends SIGTERM to the HAL and to the watcher."""
    watcher = FeetechTorqueWatcher.spawn(bus.path, _IDS, _BAUD)
    watcher.proc.send_signal(signum)
    time.sleep(0.2)
    assert watcher.alive
    assert watcher.stop(clean=False) == 0
    assert [bus.torque(i) for i in _IDS] == [0] * len(_IDS)


def test_a_closed_fake_bus_takes_no_packet_from_the_next_one() -> None:
    """The next bus gets the same descriptor numbers."""
    for _ in range(50):
        bus = FakeFeetechSerial(servo_ids=_IDS)
        try:
            assert bus.text_on_the_bus() == b""  # the responder is awake when `close` comes
        finally:
            bus.close()
        assert not bus._thread.is_alive()


def test_clean_stop_exits_without_touching_the_bus(bus: FakeFeetechSerial) -> None:
    watcher = FeetechTorqueWatcher.spawn(bus.path, _IDS, _BAUD)
    assert watcher.stop(clean=True) == 0
    assert watcher.proc.poll() == 0
    assert bus.writes == []
    assert all(bus.torque(i) == 1 for i in _IDS)


def test_an_unproven_stop_asks_for_a_cut_and_leaves_the_hal_alive(bus: FakeFeetechSerial) -> None:
    """This process is the HAL: it stays up to report the stop, so reaching the assert proves it."""
    watcher = FeetechTorqueWatcher.spawn(bus.path, _IDS, _BAUD)
    assert watcher.stop(clean=False) == 0
    assert [bus.torque(i) for i in _IDS] == [0] * len(_IDS)


# A stand-in HAL that holds the port the way lerobot>=0.7's rustypot bus does
# (TIOCEXCL: any other open fails with EBUSY), arms the watcher, then drops the
# watcher pipe WITHOUT the stop byte and keeps running.
_HAL_HOLDING_PORT = """
import fcntl, importlib.util, os, sys, termios, time
import structlog
structlog.configure(logger_factory=structlog.PrintLoggerFactory(file=sys.stderr))
fd = os.open(sys.argv[2], os.O_RDWR | os.O_NOCTTY)
if sys.argv[4] == "exclusive":
    fcntl.ioctl(fd, termios.TIOCEXCL)
spec = importlib.util.spec_from_file_location("watcher", sys.argv[1])
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
w = mod.FeetechTorqueWatcher.spawn(sys.argv[2], [int(i) for i in sys.argv[3].split(",")], 1000000)
print(w.proc.pid, flush=True)
w.proc.stdin.close()
time.sleep(60)
"""


@pytest.mark.parametrize("hold", ["exclusive", "shared"])
def test_a_live_hal_that_drops_the_pipe_is_killed_and_torque_is_cut(
    bus: FakeFeetechSerial, hold: str
) -> None:
    """``shared`` is what a watcher with CAP_SYS_ADMIN sees: the exclusive open does not stop it.

    The port opens, so the old watcher cut torque and left a live HAL that could command the
    servos again.
    """
    hal = subprocess.Popen(  # reason: fixed argv
        [
            sys.executable,
            "-c",
            _HAL_HOLDING_PORT,
            feetech_torque_watcher.__file__,
            bus.path,
            ",".join(map(str, _IDS)),
            hold,
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    try:
        assert hal.stdout is not None and hal.stderr is not None
        watcher_pid = int(hal.stdout.readline())
        # The watcher must kill the HAL to get the port; the moment it dies, do
        # what the kernel does for a real tty on its last close.
        returncode = hal.wait(timeout=5)
        bus.release_exclusive()
        log = _read_until_eof(hal.stderr, _CUT_BOUND_S + 2.0)
    finally:
        hal.kill()
        hal.wait()
    assert returncode == -signal.SIGKILL, log
    assert b"hal.torque_watcher.killing_hal" in log and b"pipe_closed" in log, log
    assert [bus.torque(i) for i in _IDS] == [0] * len(_IDS), log
    assert _exits_within(watcher_pid)
    assert {(addr, value) for _, addr, value in bus.writes} == {(TORQUE_ENABLE_ADDR, 0)}


def test_a_dark_servo_makes_the_watcher_exit_nonzero(bus: FakeFeetechSerial) -> None:
    watcher = FeetechTorqueWatcher.spawn(bus.path, (*_IDS, 7), _BAUD)
    assert watcher.stop(clean=False) == 1
    # Every answering servo is still cut despite the dark one.
    assert [bus.torque(i) for i in _IDS] == [0] * len(_IDS)


#: The watcher, on a device that goes away right after servo 1 is off and read back: waiting for
#: the bytes to leave then fails with EIO, which is no ``OSError`` (seen on a closed pty).
_WATCHER_LOSES_THE_DEVICE = """
import runpy, termios
drain, left = termios.tcdrain, [1, 2]
def tcdrain(fd):
    if not left:
        raise termios.error(5, "Input/output error")
    left.pop(); drain(fd)
termios.tcdrain = tcdrain
runpy.run_path({watcher!r}, run_name="__main__")
"""


@pytest.mark.parametrize("stderr", ["read", "pipe full"])
def test_a_device_that_goes_away_during_the_cut_is_in_the_log(
    bus: FakeFeetechSerial, tmp_path: Path, stderr: str
) -> None:
    """Every line about the incident was lost, and with nobody reading stderr the traceback
    kept the watcher there for ever."""
    script = tmp_path / "watcher.py"
    script.write_text(_WATCHER_LOSES_THE_DEVICE.format(watcher=feetech_torque_watcher.__file__))
    reader, writer = _full_pipe() if stderr == "pipe full" else os.pipe()
    code = _HAL_CHILD.replace("file=sys.stderr", "file=open('/dev/null', 'w')")
    code = code.replace("w = mod.", f"mod.__file__ = {str(script)!r}\nw = mod.")
    hal = subprocess.Popen(  # reason: fixed argv
        [
            *(sys.executable, "-c", code),
            *(feetech_torque_watcher.__file__, bus.path, ",".join(map(str, _IDS))),
        ],
        stdout=subprocess.PIPE,
        stderr=writer,
    )
    os.close(writer)
    watcher_pid = 0
    try:
        assert hal.stdout is not None
        watcher_pid = int(hal.stdout.readline())
        hal.kill()
        hal.wait()
        with os.fdopen(reader, "rb") as pipe:
            log = _read_until_eof(pipe, _CUT_BOUND_S) if stderr == "read" else b""
            assert _exits_within(watcher_pid, _CUT_BOUND_S), "the watcher hangs"
    finally:
        hal.kill()
        hal.wait()
        if watcher_pid and _is_running(watcher_pid):
            os.kill(watcher_pid, signal.SIGKILL)
    assert bus.torque(1) == 0
    if stderr == "read":
        assert b"hal.torque_watcher.triggered" in log and b"parent_died" in log, log
        assert b"hal.torque_watcher.torque_off_unproven" in log, log
        assert b"'1': 'torque_off'" in log and b"'6': \"torque_unknown: error(5" in log, log


def test_one_failed_flush_does_not_end_the_cut(
    bus: FakeFeetechSerial, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The SDK still has the port marked as busy then, and refuses every later packet."""
    drain, errors = termios.tcdrain, [termios.error(5, "Input/output error")]

    def fails_once(fd: int) -> None:
        if errors:
            raise errors.pop()
        drain(fd)

    monkeypatch.setattr(termios, "tcdrain", fails_once)
    states = feetech_torque_watcher.cut_torque(bus.path, _IDS, _BAUD)
    assert states == dict.fromkeys(_IDS, "torque_off")
    assert [bus.torque(i) for i in _IDS] == [0] * len(_IDS)


def test_a_port_that_another_process_reads_is_reported_after_the_cut(
    bus: FakeFeetechSerial, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The retry can succeed. A HAL that asked for the cut and still holds the port was then left
    alive with it, could command the servos again, and nothing said so."""
    drain, errors = termios.tcdrain, [OSError("multiple access on port?")]

    def fails_once(fd: int) -> None:
        if errors:
            raise errors.pop()
        drain(fd)

    monkeypatch.setattr(termios, "tcdrain", fails_once)
    with pytest.raises(OSError, match="multiple access on port"):
        feetech_torque_watcher.cut_torque(bus.path, _IDS, _BAUD)
    assert [bus.torque(i) for i in _IDS] == [0] * len(_IDS)


def test_cut_torque_refuses_a_missing_port() -> None:
    with pytest.raises(OSError, match="cannot open"):
        feetech_torque_watcher.cut_torque("/dev/openral-no-such-port", _IDS, _BAUD)


def test_hal_disconnect_retires_its_watcher_cleanly(bus: FakeFeetechSerial) -> None:
    hal = SO100FollowerHAL(robot=SO100DigitalTwin(SO100DigitalTwinConfig()))
    hal.connect()
    # The twin has no serial bus, so attach a real watcher as connect() does on hardware.
    watcher = FeetechTorqueWatcher.spawn(bus.path, _IDS, _BAUD)
    hal._torque_watcher = watcher
    hal.disconnect()
    assert hal._torque_watcher is None
    assert watcher.proc.poll() == 0  # exited, reaped: no watcher left running
    assert bus.writes == []


def test_a_dead_watcher_estops_the_hal_before_the_next_write(bus: FakeFeetechSerial) -> None:
    from openral_core.exceptions import ROSEStopRequested
    from openral_core.schemas import Action, ControlMode

    hal = SO100FollowerHAL(robot=SO100DigitalTwin(SO100DigitalTwinConfig()))
    hal.connect()
    watcher = FeetechTorqueWatcher.spawn(bus.path, _IDS, _BAUD)
    hal._torque_watcher = watcher
    action = Action(control_mode=ControlMode.JOINT_POSITION, joint_targets=[[0.0] * 6])
    hal.send_action(action)  # watcher alive: the write goes through
    watcher.proc.kill()
    watcher.proc.wait()
    with pytest.raises(ROSEStopRequested):
        hal.send_action(action)
    assert not hal._connected
    assert hal._torque_watcher is None
