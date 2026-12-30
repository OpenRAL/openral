"""Out-of-process Feetech torque watcher (issue #545, hazard-log Entry 081).

The watcher is a real separate process talking to a serial device; the only
double is the device itself (``FakeFeetechSerial``, a pty that answers the
Feetech protocol). The HAL process it guards is a real child that gets a real
SIGKILL.
"""

from __future__ import annotations

import contextlib
import os
import re
import select
import shutil
import signal
import subprocess
import sys
import termios
import threading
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


def test_a_hal_whose_driver_keeps_the_port_when_it_asks_for_the_cut_is_killed(
    bus: FakeFeetechSerial,
) -> None:
    """Its driver's lock would keep every cut away for as long as it lives."""
    code = _HAL_CHILD.replace(
        "time.sleep(60)",
        "import fcntl, os\nfd = os.open(sys.argv[2], os.O_RDWR | os.O_NOCTTY)\n"
        "fcntl.flock(fd, fcntl.LOCK_EX)\nw.cut()\ntime.sleep(60)",
    )
    hal = subprocess.Popen(  # reason: fixed argv
        [
            *(sys.executable, "-c", code),
            *(feetech_torque_watcher.__file__, bus.path, ",".join(map(str, _IDS))),
        ],
        stdout=subprocess.PIPE,
    )
    try:
        assert hal.wait(timeout=10) == -signal.SIGKILL
        assert _off_within(bus, _CUT_BOUND_S)
    finally:
        hal.kill()
        hal.wait()


def test_a_dark_servo_makes_the_watcher_exit_nonzero(bus: FakeFeetechSerial) -> None:
    watcher = FeetechTorqueWatcher.spawn(bus.path, (*_IDS, 7), _BAUD)
    assert watcher.stop(clean=False) == 1
    # Every answering servo is still cut despite the dark one.
    assert [bus.torque(i) for i in _IDS] == [0] * len(_IDS)


#: The watcher, on a device that fails for 3 s right after servo 1 is off and read back, with an
#: error that is no ``OSError`` (EIO from a closed pty).
_WATCHER_LOSES_THE_DEVICE = """
import runpy, serial, termios, time
write, left, ends = serial.Serial.write, [1, 2], []
def fails(self, data):
    if left:
        left.pop()
    else:
        ends[:] = ends or [time.monotonic() + 3.0]
        if time.monotonic() < ends[0]:
            raise termios.error(5, "Input/output error")
    return write(self, data)
serial.Serial.write = fails
runpy.run_path({watcher!r}, run_name="__main__")
"""


@pytest.mark.parametrize("stderr", ["read", "pipe full"])
def test_a_device_that_fails_during_the_cut_is_in_the_log_and_the_cut_goes_on(
    bus: FakeFeetechSerial, tmp_path: Path, stderr: str
) -> None:
    """Every line about the incident was lost, the other servos stayed on, and with nobody reading
    stderr the traceback kept the watcher there for ever."""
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
            log = _read_until_eof(pipe, 3.0 + _CUT_BOUND_S) if stderr == "read" else b""
            assert _exits_within(watcher_pid, 3.0 + _CUT_BOUND_S), "the watcher hangs"
    finally:
        hal.kill()
        hal.wait()
        if watcher_pid and _is_running(watcher_pid):
            os.kill(watcher_pid, signal.SIGKILL)
    assert [bus.torque(i) for i in _IDS] == [0] * len(_IDS)
    if stderr == "read":
        assert b"hal.torque_watcher.triggered" in log and b"parent_died" in log, log
        assert b"hal.torque_watcher.torque_off_unproven" in log, log
        assert b"tries_on=True" in log and b"port failed" in log, log
        assert b"hal.torque_watcher.torque_off " in log.replace(b"\x1b[0m", b""), log


@pytest.mark.parametrize(
    "error",
    [termios.error(5, "Input/output error"), OSError("multiple access on port?")],
    ids=["a failed flush", "another process reads the port"],
)
def test_one_port_error_does_not_leave_a_servo_on(
    bus: FakeFeetechSerial, monkeypatch: pytest.MonkeyPatch, error: Exception
) -> None:
    """The first servo it hits is tried again, on a port that was opened anew."""
    from scservo_sdk import PortHandler

    write, errors = PortHandler.writePort, [error]

    def fails_once(self: object, packet: bytes) -> object:
        if errors:
            raise errors.pop()
        return write(self, packet)

    monkeypatch.setattr(PortHandler, "writePort", fails_once)
    states = feetech_torque_watcher.cut_torque(bus.path, _IDS, _BAUD)
    assert states == dict.fromkeys(_IDS, "torque_off")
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


@contextlib.contextmanager
def _dead_hal(bus_path: str) -> Iterator[None]:
    """A HAL that armed a watcher and was killed; afterwards the watcher is ended too."""
    hal = subprocess.Popen(  # reason: fixed argv
        [sys.executable, "-c", _HAL_CHILD, feetech_torque_watcher.__file__, bus_path,
         ",".join(map(str, _IDS))],
        stdout=subprocess.PIPE,
    )  # fmt: skip
    assert hal.stdout is not None
    watcher_pid = int(hal.stdout.readline())
    hal.kill()
    hal.wait()
    try:
        yield
    finally:
        if _is_running(watcher_pid):
            os.kill(watcher_pid, signal.SIGKILL)


def _off_within(bus: FakeFeetechSerial, timeout_s: float) -> bool:
    deadline = time.monotonic() + timeout_s
    while any(bus.torque(i) for i in _IDS):
        if time.monotonic() > deadline:
            return False
        time.sleep(0.01)
    return True


def test_torque_is_cut_when_a_stuck_port_recovers_late(bus: FakeFeetechSerial) -> None:
    """The HAL is dead: nobody else would ever cut it."""
    bus.get_stuck()
    with _dead_hal(bus.path):
        assert not _off_within(bus, 12.0)
        bus.recover()
        assert _off_within(bus, _CUT_BOUND_S)


def test_a_late_cut_never_hits_an_arm_that_a_new_hal_has_powered(bus: FakeFeetechSerial) -> None:
    """The old watcher waits while the new HAL starts, and goes once that one must have its own."""
    lock = feetech_torque_watcher.take_port(bus.path)  # a new HAL: powers the arm from here on
    with _dead_hal(bus.path):
        time.sleep(1.0)
        assert bus.writes == []
        feetech_torque_watcher.release_port(lock)  # it died before it had a watcher
        assert _off_within(bus, _CUT_BOUND_S)
    for sid in _IDS:
        bus.registers[sid][TORQUE_ENABLE_ADDR] = 1
    bus.writes.clear()
    lock = feetech_torque_watcher.take_port(bus.path)
    with _dead_hal(bus.path):
        time.sleep(feetech_torque_watcher._TAKEN_OVER_S + 1.0)
        feetech_torque_watcher.release_port(lock)
        time.sleep(0.5)
    assert bus.writes == []


def test_a_new_hal_does_not_start_while_an_old_watcher_still_cuts(
    bus: FakeFeetechSerial,
) -> None:
    from openral_core.exceptions import ROSRuntimeError

    hal = SO100FollowerHAL(port=bus.path)
    old_cut = feetech_torque_watcher._locked_port(bus.path, _BAUD)
    with old_cut, pytest.raises(ROSRuntimeError, match="not free"):
        hal._lock_port()
    hal._lock_port()
    with pytest.raises(OSError, match="cannot open"):
        feetech_torque_watcher.cut_torque(bus.path, _IDS, _BAUD)
    assert bus.writes == []
    # It gives the port back before anybody has to cut.
    hal._torque_watcher = FeetechTorqueWatcher.spawn(bus.path, _IDS, _BAUD)
    hal._stop_torque_watcher(clean=False)
    assert _off_within(bus, 0.0)


def test_a_hal_that_gives_up_leaves_somebody_who_cuts_later(bus: FakeFeetechSerial) -> None:
    watcher = FeetechTorqueWatcher.spawn(bus.path, _IDS, _BAUD)
    bus.get_stuck()
    asked = time.monotonic()
    assert not watcher.cut(timeout_s=0.5)
    assert time.monotonic() - asked < 4.0, "it must report the stop, not hang in the port"
    assert not watcher.alive
    bus.recover()
    assert _off_within(bus, _CUT_BOUND_S)


# A HAL that could not prove a cut (servo 7 is dark) and connects again, with lerobot's exclusive
# open, as `cleanup` + `configure` do.
_HAL_CONNECTING_AGAIN = """
import fcntl, importlib.util, os, sys, termios, time
import structlog
structlog.configure(logger_factory=structlog.PrintLoggerFactory(file=sys.stderr))
spec = importlib.util.spec_from_file_location("watcher", sys.argv[1])
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
w = mod.FeetechTorqueWatcher.spawn(sys.argv[2], [1, 2, 3, 4, 5, 6, 7], 1000000)
assert not w.cut()
while True:
    try:
        lock = mod.take_port(sys.argv[2])
        break
    except BlockingIOError:
        time.sleep(0.001)
mod.let_driver_in(lock)
fcntl.ioctl(os.open(sys.argv[2], os.O_RDWR | os.O_NOCTTY), termios.TIOCEXCL)
print("connected", flush=True)
time.sleep(60)
"""


def _users_of(port: str) -> list[int]:
    """The running watcher processes that were started for ``port``."""
    found = []
    for entry in Path("/proc").glob("[0-9]*"):
        with contextlib.suppress(OSError):
            if f"--port={port}\0".encode() in (entry / "cmdline").read_bytes():
                found.append(int(entry.name))
    return [pid for pid in found if _is_running(pid)]


def test_the_process_that_goes_on_trying_never_kills_a_hal_that_connects_again(
    bus: FakeFeetechSerial,
) -> None:
    """A process that may ignore the exclusive open (root) never sees the port as busy."""
    as_a_user: list[str] = []
    caps = re.search(r"^CapEff:\s*(\w+)", Path("/proc/self/status").read_text(), re.MULTILINE)
    if caps is not None and int(caps[1], 16) & 1 << 21:  # CAP_SYS_ADMIN
        if shutil.which("setpriv") is None:
            pytest.skip("needs setpriv to give up CAP_SYS_ADMIN")
        as_a_user = ["setpriv", "--bounding-set=-sys_admin", "--inh-caps=-sys_admin"]
    hal = subprocess.Popen(  # reason: fixed argv
        [*as_a_user, sys.executable, "-c", _HAL_CONNECTING_AGAIN,
         feetech_torque_watcher.__file__, bus.path],
        stdout=subprocess.PIPE,
    )  # fmt: skip
    try:
        assert hal.stdout is not None
        assert hal.stdout.readline() == b"connected\n"
        assert _users_of(bus.path), "nobody goes on trying"
        writes = len(bus.writes)
        with pytest.raises(subprocess.TimeoutExpired):
            hal.wait(timeout=3)
        assert len(bus.writes) == writes, "the old process wrote to the new HAL's arm"
    finally:
        hal.kill()
        hal.wait()
        bus.release_exclusive()
        for pid in _users_of(bus.path):
            os.kill(pid, signal.SIGKILL)


def test_a_port_that_fails_halfway_does_not_keep_the_other_servos_on(tmp_path: Path) -> None:
    """A USB adapter that drops off the bus and comes back under its name, as udev links it."""
    before = FakeFeetechSerial(servo_ids=_IDS, torque_off_delay_s=0.1)
    after = FakeFeetechSerial(servo_ids=_IDS)
    port = tmp_path / "arm"
    port.symlink_to(before.path)
    watcher = FeetechTorqueWatcher.spawn(str(port), _IDS, _BAUD)

    def drop() -> None:
        give_up = time.monotonic() + 5.0
        while before.torque(2) and time.monotonic() < give_up:
            time.sleep(0.001)
        port.unlink()
        before.close()
        time.sleep(0.5)
        port.symlink_to(after.path)

    dropper = threading.Thread(target=drop)
    dropper.start()
    try:
        # Whether the watcher itself still proves it depends on where in a packet the port dropped.
        watcher.cut()
        assert _off_within(after, _CUT_BOUND_S)
    finally:
        dropper.join()
        before.close()
        after.close()
