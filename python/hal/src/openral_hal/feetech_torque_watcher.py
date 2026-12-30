"""Out-of-process torque-off watcher for a Feetech (SO-100/SO-101) servo bus.

A SIGKILL or OOM kill of the HAL process skips every Python ``finally`` and
``atexit``, so the torque-off writes in ``SO100FollowerHAL.disconnect`` /
``estop`` never run and the STS3215 servos keep holding torque (issue #545,
hazard-log Entry 081; CLAUDE.md §3: no path where a Python crash leaves motors
energized). The servos have no communication watchdog of their own (see the
HAL README), so the cut has to come from another process.

``FeetechTorqueWatcher.spawn`` starts this file as a separate, lean Python
process (stdlib + ``scservo_sdk`` + ``structlog``; never the 5 s
``openral_hal`` import) in its own session, so a terminal Ctrl-C or a
process-group kill aimed at the HAL does not take it down too. It waits on
two signals:

- the HAL's PID dying (``pidfd`` on Linux; a 0.1 s ``getppid()`` poll
  elsewhere), and
- its stdin pipe from the HAL. The byte ``q`` is a clean stop (the HAL has
  already cut torque itself): the watcher exits **without** touching the bus.
  The byte ``c`` asks for a cut (the HAL could not prove torque off, closed its
  bus and stays up to report the stop). EOF without either byte means the HAL
  dropped the pipe without saying so: the watcher kills it, then cuts torque
  (fail closed).

**An arm without brakes falls when torque goes off**, so with ``lower_ids`` a HAL that dies, or
says ``l`` (it was told to end, and closed its bus), is not cut at once. A third process
(``feetech_lowering``, started when this one arms) holds the pose and takes the torque limit
away. This process runs none of that code: it waits, at most ``LOWER_LIMIT_S`` and once, then
kills that process and cuts as described below. It cuts at once when that process ends or cannot
start, and when the HAL says anything more. ``n`` from the HAL means that a stop was pressed:
from then on every end is an immediate cut.

On death it opens the serial port (the kernel closed the dead HAL's fd), writes
``Torque_Enable=0`` to every servo id and reads each back, logs the per-servo
result and exits ``0`` only when every servo reads back torque off.

lerobot>=0.7's rustypot bus opens the port exclusively (``TIOCEXCL``), so while
the HAL holds it the watcher cannot open it, unless it runs with CAP_SYS_ADMIN
(root on the host, a privileged container), which ignores the exclusive open. A
live HAL that dropped the pipe is therefore SIGKILLed (logged) before the cut
whether or not the port would open: left alive with the port, it could command
the servos again after the cut. A HAL that asked for the cut (every
``stop(clean=False)`` call site) is killed only if it still holds the port. When the watcher
does not report success, a HAL that lives kills it and cuts torque itself (``cut``). The retry
budget is explicit (``_TORQUE_RETRIES`` tries per servo and pass) and logged (CLAUDE.md §1.4).

**A cut that is not proven is tried again**: for as long as the port is there and takes no bytes,
and for ``_SILENT_LIMIT_S`` when the port is gone or the servos say nothing. Whoever writes torque
holds a lock on the port (``take_port``), and a HAL holds it from before it switches torque on. So
a late cut never hits an arm that a new deploy has powered, and a new deploy does not start while
an old cut goes on. A HAL that lives and could not prove the cut leaves a ``--cut-only`` process
that goes on trying. That one never kills: the HAL had let go of the port before it started.
The watcher itself never writes anything but ``Torque_Enable=0``.

Nobody may be reading the log by then: its stderr is the HAL's, usually a pipe to a
``ros2 launch`` that is gone or hangs. So it cuts first and logs after, for at most
``_REPORT_LIMIT_S``, and a log line that cannot be written is lost.

Known ceiling: a SIGKILL of the whole cgroup (a ``systemd stop`` that timed out, a
container stop) takes the watcher down with the HAL. That path is the hardware
E-stop's, not this watcher's.

Example:
    >>> from openral_hal.feetech_torque_watcher import FeetechTorqueWatcher
    >>> FeetechTorqueWatcher.__name__
    'FeetechTorqueWatcher'
"""

from __future__ import annotations

import argparse
import contextlib
import errno
import fcntl
import os
import select
import signal
import struct
import subprocess
import sys
import termios
import threading
import time
from collections.abc import Iterator, Sequence
from typing import Any

import structlog

__all__ = [
    "LOWER_LIMIT_S",
    "FeetechTorqueWatcher",
    "cut_torque",
    "let_driver_in",
    "main",
    "release_port",
    "take_port",
]

log = structlog.get_logger(__name__)

# Feetech STS/SCS ``Torque_Enable`` register (same address on STS and SCS
# tables in lerobot's ``feetech/tables.py``) and the protocol-0 packet handler
# the STS3215 speaks.
_TORQUE_ENABLE_ADDR = 40
_TORQUE_OFF = 0
_PROTOCOL_VERSION = 0
# lerobot's own ``MotorsBus.disconnect`` uses 5 retries for its torque-off
# writes; the watcher matches it per servo.
_TORQUE_RETRIES = 5
# The port may still be closing when the death signal fires; try a few opens.
_OPEN_RETRIES = 10
_OPEN_RETRY_S = 0.02
_PARENT_POLL_S = 0.1
# Only delays the cut when the HAL dropped the pipe while still alive.
_EOF_NAME_S = 0.2
# How long the escalation waits for the SIGKILLed HAL to die and release the port.
_KILL_WAIT_S = 2.0
_EXIT_POLL_S = 0.005
# How long the watcher tries to write its log lines, after the cut.
_REPORT_LIMIT_S = 0.5
# How long one write may wait for the port.
_WRITE_LIMIT_S = 0.2
_PORT_FAILED = "torque_unknown: port failed"
# A cut that is not proven is tried again without a limit while the port takes no bytes. With a
# port that is gone, or servos that say nothing (their power is off), for this long: somebody
# may have plugged in another arm by then.
_SILENT_LIMIT_S = 60.0
# Another process that had the port for this long powers the arm itself, with a watcher of its
# own: `spawn` waits 10 s for that one at most.
_TAKEN_OVER_S = 15.0
# A cut that takes longer than this says so in the log, and goes on.
_TELL_AFTER_S = 2.0
#: The cut starts this long after the trigger, however the lowering goes.
LOWER_LIMIT_S = 5.0
# How long a killed lowering process may take to be gone, and its port with it.
_LOWERER_GONE_S = 0.5
_F_OFD_SETLK = 37  # Linux; not every Python build has the constant
_STOP_BYTE = b"q"
_CUT_BYTE = b"c"
_LOWER_BYTE = b"l"
_NO_LOWERING_BYTE = b"n"
_TRIGGERS = {_STOP_BYTE: "clean_stop", _LOWER_BYTE: "lowering_requested"}
_ARMED_LINE = b"armed\n"


def take_port(port: str) -> int:
    """Claim ``port`` for the one process that may write torque; returns a descriptor to keep.

    A HAL holds it from before it switches torque on, a cut while it writes. So nobody cuts an
    arm late that a new HAL has powered.

    Two locks: an open-file one (``F_OFD_SETLK``) for the claim itself, and ``flock``, which the
    lowering and the servo drivers of lerobot take. A HAL gives the second one up for its own
    driver (``let_driver_in``).

    Raises:
        BlockingIOError: Another process has claimed the port or has a driver on it.
        OSError: The port cannot be opened (``EBUSY``: another process has it for itself).
    """
    fd = os.open(port, os.O_RDWR | os.O_NOCTTY | os.O_NONBLOCK)
    try:
        if sys.platform == "linux":
            # struct flock: a write lock on the whole file.
            claim = struct.pack("hhqqixxxx", fcntl.F_WRLCK, os.SEEK_SET, 0, 0, 0)
            fcntl.fcntl(fd, _F_OFD_SETLK, claim)
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as exc:
        if exc.errno not in (errno.EACCES, errno.EAGAIN):
            return fd  # no locks on this system's ports: as good as it gets
        os.close(fd)
        raise BlockingIOError(errno.EAGAIN, "another process holds the port") from exc
    return fd


def let_driver_in(fd: int) -> None:
    """Let this process's own servo driver open the port that ``take_port`` claimed."""
    fcntl.flock(fd, fcntl.LOCK_UN)


def release_port(fd: int) -> None:
    """Give back ``take_port``'s lock, and the port itself to whoever wants to open it."""
    with contextlib.suppress(OSError):
        # rustypot's exclusive flag would stay: this descriptor kept the port open.
        fcntl.ioctl(fd, termios.TIOCNXCL)
    with contextlib.suppress(OSError, termios.error):
        termios.tcflush(fd, termios.TCOFLUSH)  # else closing a stuck port could wait 30 s
    os.close(fd)


@contextlib.contextmanager
def _locked_port(port: str, baudrate: int) -> Iterator[Any]:
    """``scservo_sdk``'s handler on ``port``, locked. No call on it waits without a limit."""
    from scservo_sdk import PortHandler  # noqa: PLC0415

    lock = take_port(port)
    try:
        handler = PortHandler(port)
        handler.setBaudRate(baudrate)  # opens it
        serial = handler.ser
        serial.write_timeout = _WRITE_LIMIT_S

        def wait_until_sent() -> None:
            """The library's ``tcdrain`` has no time limit."""
            give_up = time.monotonic() + _WRITE_LIMIT_S
            while serial.out_waiting:
                if time.monotonic() > give_up:
                    raise OSError(errno.EIO, "the port sends nothing")
                time.sleep(0.001)

        handler.clearPort = wait_until_sent
        try:
            yield handler
        finally:
            with contextlib.suppress(OSError, termios.error):
                if serial.out_waiting:  # else closing it could wait 30 s for them
                    serial.reset_output_buffer()
            with contextlib.suppress(OSError, termios.error):
                handler.closePort()
    except termios.error as exc:  # not an OSError
        raise OSError(errno.EIO, f"{port}: {exc}") from exc
    finally:
        os.close(lock)


def _cut_servo(handler: Any, sid: int) -> str:  # noqa: ANN401  # reason: scservo_sdk is untyped
    from scservo_sdk import PacketHandler  # noqa: PLC0415

    packets = PacketHandler(_PROTOCOL_VERSION)
    state = "torque_unknown: no status packet"
    for _ in range(_TORQUE_RETRIES):
        try:
            comm, err = packets.write1ByteTxRx(handler, sid, _TORQUE_ENABLE_ADDR, _TORQUE_OFF)
            if comm != 0:
                state = f"torque_unknown: write comm={comm} err={err}"
                continue
            value, comm, err = packets.read1ByteTxRx(handler, sid, _TORQUE_ENABLE_ADDR)
        except IndexError:  # scservo_sdk: a write's late answer in place of the value
            state = "torque_unknown: an answer without a value"
            continue
        if comm != 0:
            state = f"torque_unknown: read comm={comm} err={err}"
            continue
        state = "torque_off" if value == _TORQUE_OFF else "torque_on"
        if state == "torque_off":
            break
    return state


def cut_torque(
    port: str, servo_ids: Sequence[int], baudrate: int, *, open_retries: int = _OPEN_RETRIES
) -> dict[int, str]:
    """Write ``Torque_Enable=0`` to every servo on ``port`` and read it back.

    Every servo is attempted even if an earlier one fails, also when the port itself does: it is
    opened again for the next one, and the first servo it failed on gets a second try. Holds the
    port's lock (``take_port``). Returns
    ``{servo_id: "torque_off" | "torque_on" | "torque_unknown: <why>"}``.

    Raises:
        OSError: If the port cannot be opened and locked after ``open_retries`` tries.
    """
    result: dict[int, str] = {}
    todo = list(servo_ids)
    has_second_try = True
    while todo:
        for attempt in range(1, open_retries + 1):
            try:
                with _locked_port(port, baudrate) as handler:
                    while todo:
                        sid = todo.pop(0)
                        try:
                            result[sid] = _cut_servo(handler, sid)
                        except (OSError, termios.error) as exc:
                            result[sid] = f"{_PORT_FAILED}: {exc}"
                            if has_second_try:
                                has_second_try = False
                                todo.append(sid)
                            break
                break
            except OSError as exc:
                if attempt < open_retries:
                    time.sleep(_OPEN_RETRY_S)
                    continue
                if not result:
                    raise OSError(exc.errno or errno.EIO, f"cannot open {port!r}: {exc}") from exc
                result |= dict.fromkeys(todo, f"{_PORT_FAILED}: {exc}")
                return result
    return result


def _reparented_within(parent_pid: int, timeout_s: float) -> bool:
    """Whether the HAL dies within ``timeout_s`` (its children are reparented at once)."""
    deadline = time.monotonic() + timeout_s
    while os.getppid() == parent_pid and time.monotonic() < deadline:
        time.sleep(_OPEN_RETRY_S)
    return os.getppid() != parent_pid


def _wait_for_trigger(parent_pid: int) -> tuple[str, bool]:
    """Block until the HAL dies, drops the pipe, or sends a byte that ends the wait.

    Returns:
        What happened, and whether the arm may be lowered for it instead of cut at once.
    """
    may_lower = True
    stdin = sys.stdin.buffer.fileno()
    pidfd: int | None = None
    with contextlib.suppress(AttributeError, OSError):
        pidfd = os.pidfd_open(parent_pid)
    # A parent that died before the pidfd opened is already reparented.
    if os.getppid() != parent_pid:
        return "parent_died", _drained_without_stop(stdin)
    watched = [stdin] if pidfd is None else [stdin, pidfd]
    while True:
        ready, _, _ = select.select(watched, [], [], None if pidfd is not None else _PARENT_POLL_S)
        if pidfd is not None and pidfd in ready:
            return "parent_died", may_lower and _drained_without_stop(stdin)
        if stdin in ready:
            data = os.read(stdin, 1)
            if data == _NO_LOWERING_BYTE:
                may_lower = False
                continue
            if data:
                trigger = _TRIGGERS.get(data, "cut_requested")
                return trigger, may_lower and data == _LOWER_BYTE
            if not data:
                # The kernel closes a dying HAL's pipe end a moment before it is gone:
                # give the death that moment, so only a live HAL is named (and killed).
                if pidfd is not None:
                    died = bool(select.select([pidfd], [], [], _EOF_NAME_S)[0])
                else:  # e.g. a conda Python, built without pidfd_open
                    died = _reparented_within(parent_pid, _EOF_NAME_S)
                return ("parent_died", may_lower) if died else ("pipe_closed", False)
        if pidfd is None and os.getppid() != parent_pid:
            return "parent_died", may_lower and _drained_without_stop(stdin)


def _drained_without_stop(stdin: int) -> bool:
    """Whether the dead HAL left no word of a stop or a cut in the pipe."""
    os.set_blocking(stdin, False)
    said = b""
    with contextlib.suppress(BlockingIOError):
        while data := os.read(stdin, 64):
            said += data
    return not said.strip(_LOWER_BYTE)


def _start_lowerer(args: argparse.Namespace) -> subprocess.Popen[bytes] | None:
    """The process that will lower the arm, waiting for its byte; ``None`` without one."""
    if not args.lower_ids:
        return None
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "feetech_lowering.py")
    with contextlib.suppress(OSError):
        return subprocess.Popen(  # reason: fixed argv, no shell
            [
                *(sys.executable, "-P", path, f"--port={args.port}"),
                *(f"--baudrate={args.baudrate}", f"--ids={args.ids}"),
                f"--lower-ids={args.lower_ids}",
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,  # nobody may be reading it
        )
    return None


def _lower(lowerer: subprocess.Popen[bytes] | None, hal_says: int) -> str:
    """Let ``lowerer`` lower the arm; returns why that ended. It is gone then.

    Waits only for the kernel: for the end of the process, a word of the HAL, the time limit.
    """
    if lowerer is None:
        return "no lowering process"
    assert lowerer.stdin is not None and lowerer.stdout is not None
    ends_at = time.monotonic() + LOWER_LIMIT_S
    done = lowerer.stdout.fileno()
    watched = [done, hal_says]
    try:
        os.write(lowerer.stdin.fileno(), _LOWER_BYTE)
        while (left := ends_at - time.monotonic()) > 0:
            ready, _, _ = select.select(watched, [], [], left)
            if hal_says in ready:
                with contextlib.suppress(BlockingIOError):
                    if os.read(hal_says, 1):
                        return "the HAL asked for the cut"
                    watched.remove(hal_says)  # the HAL is gone: nothing more to hear
            if done in ready:
                return "finished"
        return "time limit"
    except OSError as exc:
        return str(exc)
    finally:
        _end_lowerer(lowerer)


def _end_lowerer(lowerer: subprocess.Popen[bytes] | None) -> None:
    """Kill the lowering process if it still runs. SIGKILL also ends a stopped one."""
    if lowerer is not None:
        lowerer.kill()
        with contextlib.suppress(subprocess.TimeoutExpired):
            lowerer.wait(_LOWERER_GONE_S)


def _kill_parent(parent_pid: int, reason: str, said: list[dict[str, object]]) -> bool:
    """SIGKILL a HAL that must not keep the servo port; True once it is gone.

    ``reason`` is added to ``said``, to be logged after the cut: the HAL dropped the pipe,
    or it asked for a cut and the port would not open because it still holds it.
    """
    if os.getppid() != parent_pid:  # already dead and reparented: the port is free
        return True
    said.append(
        {"event": "hal.torque_watcher.killing_hal", "parent_pid": parent_pid, "reason": reason}
    )
    with contextlib.suppress(ProcessLookupError):
        os.kill(parent_pid, signal.SIGKILL)
    return _reparented_within(parent_pid, _KILL_WAIT_S)


def _has_driver_on(port: str, pid: int) -> bool:
    """Whether process ``pid`` holds the ``flock`` that lerobot's servo driver takes on ``port``."""
    with contextlib.suppress(OSError):
        inode = str(os.stat(port).st_ino)
        with open("/proc/locks") as locks:  # "1: FLOCK ADVISORY WRITE <pid> <dev>:<inode> 0 EOF"
            for line in locks:
                kind, *_, holder, file, _start, _end = line.split()[1:]
                if (kind, holder, file.rpartition(":")[2]) == ("FLOCK", str(pid), inode):
                    return True
    return False


def _report(said: Sequence[dict[str, object]]) -> None:
    """Log ``said`` if that is possible, for at most ``_REPORT_LIMIT_S``.

    A thread, because a write to a full pipe that nobody reads never returns.
    """

    def write() -> None:
        with contextlib.suppress(OSError, ValueError):
            for line in said:
                log.critical(**line)

    writer = threading.Thread(target=write, daemon=True)
    writer.start()
    writer.join(_REPORT_LIMIT_S)


def main(argv: Sequence[str] | None = None) -> int:
    """Watcher process entry point (spawned by ``FeetechTorqueWatcher.spawn``)."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--port", required=True)
    parser.add_argument("--baudrate", type=int, required=True)
    parser.add_argument("--ids", required=True, help="comma-separated servo ids")
    parser.add_argument("--parent-pid", type=int, required=True)
    parser.add_argument("--lower-ids", default="", help="servos to lower before the cut")
    parser.add_argument("--cut-only", action="store_true", help="wait for nothing, cut now")
    args = parser.parse_args(argv)
    # Descriptors 1 and 2 stay taken for good, or the servo port could get one of them and
    # then receive log text.
    devnull = os.open(os.devnull, os.O_WRONLY)
    if sys.stderr is None:  # the HAL's stderr is closed
        os.dup2(devnull, 2)
    # Own process: route its log lines to the HAL's inherited stderr (stdout
    # carries only the armed handshake and is closed after it).
    log_file = sys.stderr or open(devnull, "w", closefd=False)  # noqa: SIM115  # reason: stays open
    structlog.configure(logger_factory=structlog.PrintLoggerFactory(file=log_file))
    ids = [int(i) for i in args.ids.split(",")]
    # Only the HAL decides when the watcher goes: a stray signal must not disarm it (it
    # already runs in its own session), nor the SIGTERM a service manager sends to both.
    for sig in (signal.SIGINT, signal.SIGHUP, signal.SIGTERM, signal.SIGQUIT):
        signal.signal(sig, signal.SIG_IGN)
    import scservo_sdk  # noqa: F401, PLC0415  # reason: pay the import before arming

    trigger, may_lower = "cut_requested", False
    lowerer = None
    if not args.cut_only:
        lowerer = _start_lowerer(args)
        stdout = sys.stdout.buffer.fileno()
        os.write(stdout, _ARMED_LINE)
        os.dup2(devnull, stdout)
        trigger, may_lower = _wait_for_trigger(args.parent_pid)
    lowered: dict[str, object] = {}
    if may_lower and args.lower_ids:
        t0 = time.monotonic()
        lowered["lowering"] = _lower(lowerer, sys.stdin.buffer.fileno())
        lowered["lowering_exit_code"] = None if lowerer is None else lowerer.returncode
        lowered["lowering_s"] = round(time.monotonic() - t0, 2)
    else:
        _end_lowerer(lowerer)
    if trigger == "clean_stop":
        _report(
            [
                {
                    "event": "hal.torque_watcher.clean_exit",
                    "port": args.port,
                    "parent_pid": args.parent_pid,
                }
            ]
        )
        return 0
    # Nothing is logged before the first tries: the write could fail or never return.
    said: list[dict[str, object]] = [
        {
            "event": "hal.torque_watcher.triggered",
            "trigger": trigger,
            "port": args.port,
            "servo_ids": ids,
            "parent_pid": args.parent_pid,
            **lowered,
        }
    ]
    try:
        code = _cut(args, ids, trigger, said)
    except Exception as exc:  # reason: a traceback could wait for ever, and `said` would be lost
        said.append({"event": "hal.torque_watcher.failed", "port": args.port, "error": repr(exc)})
        code = 2
    _report(said)
    return code


def _cut(
    args: argparse.Namespace, ids: Sequence[int], trigger: str, said: list[dict[str, object]]
) -> int:
    """Cut torque after ``trigger`` until it is proven off or another HAL has the arm.

    Returns the exit code and leaves in ``said`` what is still to be logged.
    """
    t0 = time.monotonic()
    port, parent_pid = args.port, args.parent_pid
    if trigger == "pipe_closed":
        # Before the cut, so nothing it still writes lands after it. The cut is tried
        # even if the kill was not confirmed in time.
        _kill_parent(parent_pid, "dropped the pipe without a stop byte", said)
    # Only `cut` waits for an answer. After `lower` the HAL looks now and then: if it hung or
    # died before it looked, nobody would be left.
    answers_a_hal = trigger == "cut_requested" and not args.cut_only
    give_up = t0 + _SILENT_LIMIT_S
    busy_since: float | None = None
    is_told = False
    while True:
        states: dict[int, str] = {}
        outcome: dict[str, object] = {"port": port}
        is_busy = is_stuck = False
        try:
            states = cut_torque(port, ids, args.baudrate, open_retries=1)
            is_stuck = any(state.startswith(_PORT_FAILED) for state in states.values())
            outcome |= {"event": "hal.torque_watcher.torque_off_unproven"}
            outcome |= {"states": {str(sid): state for sid, state in states.items()}}
        except OSError as exc:
            outcome |= {"event": "hal.torque_watcher.port_unavailable", "error": str(exc)}
            is_busy = exc.errno in (errno.EBUSY, errno.EAGAIN)
            # A cut-only process starts once the HAL has let go of the port. If the HAL has it
            # again, it connected again.
            holds_port = exc.errno == errno.EBUSY or (
                answers_a_hal and is_busy and _has_driver_on(port, parent_pid)
            )
            if holds_port and os.getppid() == parent_pid and not args.cut_only:
                _kill_parent(parent_pid, str(exc), said)  # it still holds the port
        now = time.monotonic()
        outcome["elapsed_ms"] = round((now - t0) * 1000.0, 1)
        if states and all(state == "torque_off" for state in states.values()):
            said.append(outcome | {"event": "hal.torque_watcher.torque_off"})
            return 0
        if is_stuck:
            give_up = now + _SILENT_LIMIT_S
        busy_since = (busy_since or now) if is_busy else None
        is_over = now > give_up if busy_since is None else now - busy_since > _TAKEN_OVER_S
        # A HAL that waits for the answer gets it; it has torque cut again (`cut`).
        is_asked = answers_a_hal and states and not is_stuck and os.getppid() == parent_pid
        if is_over or is_asked:
            said.append(outcome)
            return 1 if states else 2
        if not is_told and now - t0 > _TELL_AFTER_S:
            _report([*said, outcome | {"tries_on": True}])
            said.clear()
            is_told = True
        time.sleep(_OPEN_RETRY_S)


def _command(port: str, servo_ids: Sequence[int], baudrate: int) -> list[str]:
    return [
        sys.executable,
        "-P",  # no script dir on sys.path: openral_hal's modules never shadow
        os.path.abspath(__file__),
        f"--port={port}",
        f"--baudrate={baudrate}",
        "--ids=" + ",".join(str(i) for i in servo_ids),
        f"--parent-pid={os.getpid()}",
    ]


class FeetechTorqueWatcher:
    """Handle on a running watcher process; see the module docstring.

    Args:
        proc: The spawned watcher (use ``spawn``), the leader of a process group of its own.
        port: Its serial port.
        servo_ids: The servos it cuts.
        baudrate: The bus speed.
    """

    def __init__(
        self, proc: subprocess.Popen[bytes], port: str, servo_ids: Sequence[int], baudrate: int
    ) -> None:
        """Wrap an already-armed watcher process."""
        self.proc = proc
        self._port, self._servo_ids, self._baudrate = port, tuple(servo_ids), baudrate

    @classmethod
    def spawn(
        cls,
        port: str,
        servo_ids: Sequence[int],
        baudrate: int,
        *,
        lower_ids: Sequence[int] = (),
        armed_timeout_s: float = 10.0,
    ) -> FeetechTorqueWatcher:
        """Start the watcher for this process and wait until it is armed.

        ``lower_ids``: the servos that carry the arm's weight. With them the arm is lowered for
        up to ``LOWER_LIMIT_S`` before the cut when this process dies or calls ``lower``.

        Raises:
            RuntimeError: If the watcher exits or does not report armed within
                ``armed_timeout_s`` (the caller must then refuse to energise).
        """
        cmd = _command(port, servo_ids, baudrate)
        cmd.append("--lower-ids=" + ",".join(str(i) for i in lower_ids))
        proc = subprocess.Popen(  # reason: fixed argv, no shell
            cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, start_new_session=True
        )
        assert proc.stdout is not None
        ready, _, _ = select.select([proc.stdout], [], [], armed_timeout_s)
        line = proc.stdout.readline() if ready else b""
        proc.stdout.close()
        if line != _ARMED_LINE:
            proc.kill()
            proc.wait()
            raise RuntimeError(
                f"Feetech torque watcher for {port!r} did not arm within {armed_timeout_s} s "
                f"(exit code {proc.returncode})"
            )
        log.info("hal.torque_watcher.armed", port=port, servo_ids=list(servo_ids), pid=proc.pid)
        return cls(proc, port, servo_ids, baudrate)

    @property
    def alive(self) -> bool:
        """``True`` while the watcher process has not exited. Does not wait.

        Leaves a dead one unreaped: its process group stays ours until ``stop`` ends it.
        """
        if self.proc.returncode is not None:
            return False
        try:
            return os.waitid(os.P_PID, self.proc.pid, os.WEXITED | os.WNOHANG | os.WNOWAIT) is None
        except ChildProcessError:
            return False

    def _say(self, byte: bytes) -> None:
        assert self.proc.stdin is not None
        with contextlib.suppress(BrokenPipeError, ValueError):
            self.proc.stdin.write(byte)
            self.proc.stdin.flush()

    def no_lowering(self) -> None:
        """A stop was pressed: however this process ends now, cut at once. Does not wait."""
        self._say(_NO_LOWERING_BYTE)

    def lower(self) -> None:
        """Lower the arm, then cut. Release the port first. Does not wait.

        ``stop(clean=False)`` cuts at once also while the arm is being lowered; ``alive`` turns
        false when torque is off, or could not be cut.
        """
        self._say(_LOWER_BYTE)

    def stop(self, *, clean: bool, timeout_s: float = 5.0) -> int | None:
        """Stop the watcher; returns its exit code (``None`` if it had to be killed).

        Args:
            clean: ``True`` once the caller has proven torque off itself: the
                watcher exits without touching the bus. ``False`` asks the
                watcher for its own torque-off pass (fail closed). Release the
                port first: a caller that still holds it is killed for it.
            timeout_s: How long to wait for the watcher to exit.
        """
        code = self._end(clean=clean, timeout_s=timeout_s)
        if code is None:
            log.error("hal.torque_watcher.stop_timeout", pid=self.proc.pid, clean=clean)
        log.info("hal.torque_watcher.stopped", pid=self.proc.pid, clean=clean, exit_code=code)
        return code

    def _end(self, *, clean: bool, timeout_s: float) -> int | None:
        """``stop`` without its log lines. No process of the watcher runs afterwards."""
        assert self.proc.stdin is not None
        with contextlib.suppress(BrokenPipeError, ValueError):
            self.proc.stdin.write(_STOP_BYTE if clean else _CUT_BYTE)
            self.proc.stdin.flush()
            self.proc.stdin.close()
        deadline = time.monotonic() + timeout_s
        while (hangs := self.alive) and time.monotonic() < deadline:
            time.sleep(_EXIT_POLL_S)
        # The lowering process too, if the watcher left one behind. Not reaped yet, so the
        # process group cannot be somebody else's.
        if self.proc.returncode is None:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(self.proc.pid, signal.SIGKILL)
        with contextlib.suppress(subprocess.TimeoutExpired):  # killed inside a stuck driver
            self.proc.wait(_KILL_WAIT_S)
        return None if hangs else self.proc.returncode

    def cut(self, *, timeout_s: float = 5.0) -> bool:
        """Have torque cut now: by the watcher, or by this process when the watcher fails.

        Release the port first (``release_port``). A watcher that hangs is killed before this
        process touches the bus, and its lowering process with it, so none of them writes when it
        wakes up. A process of its own goes on trying meanwhile, and after this returned ``False``
        or this process ended.

        Args:
            timeout_s: How long the watcher gets for its cut.

        Returns:
            Whether every servo read back torque off.
        """
        # Nothing is logged before the cut: the write could never return.
        self._say(_CUT_BYTE)
        has_left = not self.alive
        code = self._end(clean=False, timeout_s=timeout_s) if has_left else None
        cutter: subprocess.Popen[bytes] | None = None
        if code != 0:
            # Before the watcher leaves: this process could die in between.
            with contextlib.suppress(OSError):
                cutter = subprocess.Popen(  # reason: fixed argv, no shell
                    [*_command(self._port, self._servo_ids, self._baudrate), "--cut-only"],
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL,
                    start_new_session=True,
                )
        if not has_left:
            code = self._end(clean=False, timeout_s=timeout_s)
        if code == 0:
            if cutter is not None:
                cutter.kill()
                cutter.wait()
            log.info("hal.torque_watcher.stopped", pid=self.proc.pid, clean=False, exit_code=code)
            return True
        states: dict[int, str] = {}
        error = ""
        try:
            # The killed lowering process holds the lock until it is really gone.
            retries = int(_LOWERER_GONE_S / _OPEN_RETRY_S)
            states = cut_torque(self._port, self._servo_ids, self._baudrate, open_retries=retries)
        except OSError as exc:
            error = str(exc)
        off = not error and all(state == "torque_off" for state in states.values())
        # It may have had the port at that moment, and has proven the cut by now.
        off = off or (cutter is not None and cutter.poll() == 0)
        if cutter is not None and off:
            cutter.kill()
            cutter.wait()
        log.critical(
            "hal.torque_watcher.failed",
            port=self._port,
            watcher_exit_code=code,
            cut_by="this process",
            torque_off=off,
            states={str(sid): state for sid, state in states.items()},
            error=error,
            still_trying_pid=None if off or cutter is None else cutter.pid,
        )
        return off


if __name__ == "__main__":
    # Not ``sys.exit``: flushing a stderr that nobody reads could wait for ever.
    os._exit(main())
