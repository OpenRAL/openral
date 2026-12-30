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

On death it opens the serial port (the kernel closed the dead HAL's fd), writes
``Torque_Enable=0`` to every servo id and reads each back, logs the per-servo
result and exits ``0`` only when every servo reads back torque off.

lerobot>=0.7's rustypot bus opens the port exclusively (``TIOCEXCL``), so while
the HAL holds it the watcher cannot open it, unless it runs with CAP_SYS_ADMIN
(root on the host, a privileged container), which ignores the exclusive open. A
live HAL that dropped the pipe is therefore SIGKILLed (logged) before the cut
whether or not the port would open: left alive with the port, it could command
the servos again after the cut. A HAL that asked for the cut (every
``stop(clean=False)`` call site) is killed only if it still holds the port. The retry
budget is explicit (``_OPEN_RETRIES`` port opens, ``_TORQUE_RETRIES`` tries per
servo) and logged (CLAUDE.md §1.4). The watcher never writes anything but
``Torque_Enable=0``.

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
import os
import select
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Sequence

import structlog

__all__ = ["FeetechTorqueWatcher", "cut_torque", "main"]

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
# How long the watcher tries to write its log lines, after the cut.
_REPORT_LIMIT_S = 0.5
_STOP_BYTE = b"q"
_CUT_BYTE = b"c"
_ARMED_LINE = b"armed\n"


def cut_torque(
    port: str, servo_ids: Sequence[int], baudrate: int, *, open_retries: int = _OPEN_RETRIES
) -> dict[int, str]:
    """Write ``Torque_Enable=0`` to every servo on ``port`` and read it back.

    Every servo is attempted even if an earlier one fails, also when the port itself raises.
    Returns ``{servo_id: "torque_off" | "torque_on" | "torque_unknown: <why>"}``.

    Raises:
        OSError: If the port cannot be opened after ``open_retries`` tries, or raised one during
            the cut, after every servo was attempted: another process may hold it, also when
            every servo reads back torque off. A port that is gone (``termios.error``) is only
            named in the servos' states.
    """
    import termios  # noqa: PLC0415  # reason: POSIX only

    from scservo_sdk import PacketHandler, PortHandler  # noqa: PLC0415

    handler = PortHandler(port)
    last: Exception | None = None
    for _ in range(open_retries):
        try:
            if handler.setBaudRate(baudrate):  # opens the port at this rate
                break
        except Exception as exc:  # reason: pyserial raises SerialException/OSError
            last = exc
        time.sleep(_OPEN_RETRY_S)
    else:
        raise OSError(f"cannot open {port!r} after {open_retries} tries: {last}")
    packets = PacketHandler(_PROTOCOL_VERSION)
    result: dict[int, str] = {}
    port_error: OSError | None = None
    try:
        for sid in servo_ids:
            state = "torque_unknown: no status packet"
            for _ in range(_TORQUE_RETRIES):
                try:
                    comm, err = packets.write1ByteTxRx(
                        handler, sid, _TORQUE_ENABLE_ADDR, _TORQUE_OFF
                    )
                    if comm != 0:
                        state = f"torque_unknown: write comm={comm} err={err}"
                        continue
                    value, comm, err = packets.read1ByteTxRx(handler, sid, _TORQUE_ENABLE_ADDR)
                # ``termios.error``, from a device that is gone, is no ``OSError``.
                except (OSError, termios.error) as exc:
                    port_error = exc if isinstance(exc, OSError) else port_error
                    handler.is_using = False  # else every later packet is refused as "busy"
                    state = f"torque_unknown: {exc!r}"
                    continue
                if comm != 0:
                    state = f"torque_unknown: read comm={comm} err={err}"
                    continue
                state = "torque_off" if value == _TORQUE_OFF else "torque_on"
                if state == "torque_off":
                    break
            result[sid] = state
    finally:
        handler.closePort()
    if port_error is not None:
        raise OSError(f"{port!r} failed during the cut: {port_error!r}; servos: {result}")
    return result


def _reparented_within(parent_pid: int, timeout_s: float) -> bool:
    """Whether the HAL dies within ``timeout_s`` (its children are reparented at once)."""
    deadline = time.monotonic() + timeout_s
    while os.getppid() == parent_pid and time.monotonic() < deadline:
        time.sleep(_OPEN_RETRY_S)
    return os.getppid() != parent_pid


def _wait_for_trigger(parent_pid: int) -> str:
    """Block until the HAL dies, drops the pipe, or sends the clean-stop or cut byte."""
    stdin = sys.stdin.buffer.fileno()
    pidfd: int | None = None
    with contextlib.suppress(AttributeError, OSError):
        pidfd = os.pidfd_open(parent_pid)
    # A parent that died before the pidfd opened is already reparented.
    if os.getppid() != parent_pid:
        return "parent_died"
    watched = [stdin] if pidfd is None else [stdin, pidfd]
    while True:
        ready, _, _ = select.select(watched, [], [], None if pidfd is not None else _PARENT_POLL_S)
        if pidfd is not None and pidfd in ready:
            return "parent_died"
        if stdin in ready:
            data = os.read(stdin, 1)
            if data == _STOP_BYTE:
                return "clean_stop"
            if data == _CUT_BYTE:
                return "cut_requested"
            if not data:
                # The kernel closes a dying HAL's pipe end a moment before it is gone:
                # give the death that moment, so only a live HAL is named (and killed).
                if pidfd is not None:
                    died = bool(select.select([pidfd], [], [], _EOF_NAME_S)[0])
                else:  # e.g. a conda Python, built without pidfd_open
                    died = _reparented_within(parent_pid, _EOF_NAME_S)
                return "parent_died" if died else "pipe_closed"
        if pidfd is None and os.getppid() != parent_pid:
            return "parent_died"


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

    stdout = sys.stdout.buffer.fileno()
    os.write(stdout, _ARMED_LINE)
    os.dup2(devnull, stdout)
    trigger = _wait_for_trigger(args.parent_pid)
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
    # Nothing is logged before the cut: the write could fail or never return.
    said: list[dict[str, object]] = [
        {
            "event": "hal.torque_watcher.triggered",
            "trigger": trigger,
            "port": args.port,
            "servo_ids": ids,
            "parent_pid": args.parent_pid,
        }
    ]
    try:
        code = _cut(args.port, ids, args.baudrate, args.parent_pid, trigger, said)
    except Exception as exc:  # reason: a traceback could wait for ever, and `said` would be lost
        said.append({"event": "hal.torque_watcher.failed", "port": args.port, "error": repr(exc)})
        code = 2
    _report(said)
    return code


def _cut(
    port: str,
    ids: Sequence[int],
    baudrate: int,
    parent_pid: int,
    trigger: str,
    said: list[dict[str, object]],
) -> int:
    """Cut torque after ``trigger``; returns the exit code and adds the outcome to ``said``."""
    t0 = time.monotonic()
    # The kernel frees the tty on the dead HAL's last close; a USB-ACM teardown can lag
    # the death, so the open after a kill gets the whole wait budget.
    after_kill = int(_KILL_WAIT_S / _OPEN_RETRY_S)
    unavailable = "hal.torque_watcher.port_unavailable"
    try:
        if trigger == "pipe_closed":
            # Before the cut, so nothing it still writes lands after it. The cut is tried
            # even if the kill was not confirmed in time.
            _kill_parent(parent_pid, "dropped the pipe without a stop byte", said)
            states = cut_torque(port, ids, baudrate, open_retries=after_kill)
        else:
            states = cut_torque(port, ids, baudrate)
    except OSError as exc:
        if trigger != "cut_requested" or not _kill_parent(parent_pid, str(exc), said):
            said.append({"event": unavailable, "port": port, "error": str(exc)})
            return 2
        try:
            states = cut_torque(port, ids, baudrate, open_retries=after_kill)
        except OSError as exc2:
            said.append({"event": unavailable, "port": port, "error": str(exc2)})
            return 2
    ok = all(s == "torque_off" for s in states.values())
    said.append(
        {
            "event": "hal.torque_watcher." + ("torque_off" if ok else "torque_off_unproven"),
            "port": port,
            "states": {str(k): v for k, v in states.items()},
            "elapsed_ms": round((time.monotonic() - t0) * 1000.0, 1),
        }
    )
    return 0 if ok else 1


class FeetechTorqueWatcher:
    """Handle on a running watcher process; see the module docstring.

    Args:
        proc: The spawned watcher (use ``spawn``).
    """

    def __init__(self, proc: subprocess.Popen[bytes]) -> None:
        """Wrap an already-armed watcher process."""
        self.proc = proc

    @classmethod
    def spawn(
        cls,
        port: str,
        servo_ids: Sequence[int],
        baudrate: int,
        *,
        armed_timeout_s: float = 10.0,
    ) -> FeetechTorqueWatcher:
        """Start the watcher for this process and wait until it is armed.

        Raises:
            RuntimeError: If the watcher exits or does not report armed within
                ``armed_timeout_s`` (the caller must then refuse to energise).
        """
        cmd = [
            sys.executable,
            "-P",  # no script dir on sys.path: openral_hal's modules never shadow
            os.path.abspath(__file__),
            f"--port={port}",
            f"--baudrate={baudrate}",
            "--ids=" + ",".join(str(i) for i in servo_ids),
            f"--parent-pid={os.getpid()}",
        ]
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
        return cls(proc)

    @property
    def alive(self) -> bool:
        """``True`` while the watcher process has not exited (a non-blocking ``poll``)."""
        return self.proc.poll() is None

    def stop(self, *, clean: bool, timeout_s: float = 5.0) -> int | None:
        """Stop the watcher; returns its exit code (``None`` if it had to be killed).

        Args:
            clean: ``True`` once the caller has proven torque off itself: the
                watcher exits without touching the bus. ``False`` asks the
                watcher for its own torque-off pass (fail closed). Release the
                port first: a caller that still holds it is killed for it.
            timeout_s: How long to wait for the watcher to exit.
        """
        assert self.proc.stdin is not None
        with contextlib.suppress(BrokenPipeError, ValueError):
            self.proc.stdin.write(_STOP_BYTE if clean else _CUT_BYTE)
            self.proc.stdin.flush()
            self.proc.stdin.close()
        try:
            code: int | None = self.proc.wait(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            log.error("hal.torque_watcher.stop_timeout", pid=self.proc.pid, clean=clean)
            self.proc.kill()
            self.proc.wait()
            code = None
        log.info("hal.torque_watcher.stopped", pid=self.proc.pid, clean=clean, exit_code=code)
        return code


if __name__ == "__main__":
    # Not ``sys.exit``: flushing a stderr that nobody reads could wait for ever.
    os._exit(main())
