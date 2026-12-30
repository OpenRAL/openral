"""Let a Feetech (SO-100/SO-101) arm sink instead of fall, in a process that may fail.

An SO-100/SO-101 has no brakes: ``Torque_Enable=0`` drops a raised arm. This process holds the
present pose and takes the torque limit away over ``RAMP_S``, so the arm slips down slowly, and
then switches torque off. It commands no motion: the only goal it ever writes is where the joint
already is.

It is **not** what makes the stop certain. ``feetech_torque_watcher`` starts it when it arms,
tells it when to begin, kills it after its own time limit at the latest and then cuts torque
itself, with none of the code here. Any doubt ends this process at once, and with it the
lowering: a servo that does not answer, a limit that does not read back.

It only ever lowers: no servo's ``Torque_Limit`` is written above the value read at the start, no
servo that is off is switched on, and it runs once. The gripper keeps its torque until the end, so
that it does not drop what it holds. Once torque reads back off it puts the old limit back,
which a new ``SO100FollowerHAL.connect`` checks and repairs in any case.

It holds a ``flock`` on the port meanwhile, so that ``connect()`` refuses an arm that is still
being lowered (``feetech_torque_watcher.take_port``).

Example:
    >>> ramp_limit(1000, 0.0), ramp_limit(1000, RAMP_S / 2), ramp_limit(200, 0.0)
    (350, 175, 200)
    >>> ramp_limit(1000, RAMP_S)
    0
"""

from __future__ import annotations

import argparse
import contextlib
import fcntl
import os
import signal
import sys
import time
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from typing import Any

__all__ = ["RAMP_S", "START_LIMIT", "ServoError", "lower", "ramp_limit"]

#: From the start limit to nothing. The watcher's own limit is 5 s, for all of it.
RAMP_S = 4.4
#: ``Torque_Limit`` the ramp starts at, of 1000 = stall torque. An SO-101 needs 7 to 31 % to hold
#: itself up (MuJoCo model), so it starts to slip soon after.
START_LIMIT = 350
#: This process ends itself then, should nobody else.
_LIFE_S = 5.0
_STEP_S = 0.05
_TRIES = 3
_OPEN_RETRIES = 10
_OPEN_RETRY_S = 0.02

# STS3215 registers, as in lerobot's and rustypot's tables.
_TORQUE_ENABLE = 40
_GOAL_POSITION = 42
_TORQUE_LIMIT = 48
_PRESENT_POSITION = 56


class ServoError(Exception):
    """A servo did not answer, or a register does not hold what was written."""


def ramp_limit(start: int, elapsed_s: float, ramp_s: float = RAMP_S) -> int:
    """``Torque_Limit`` at ``elapsed_s`` for a servo whose limit was ``start``: never above it."""
    left = max(0.0, 1.0 - elapsed_s / ramp_s)
    return min(start, int(START_LIMIT * left))


@contextmanager
def _open_port(port: str, baudrate: int) -> Iterator[Any]:
    from scservo_sdk import PortHandler  # noqa: PLC0415

    handler = PortHandler(port)
    last: Exception | None = None
    for _ in range(_OPEN_RETRIES):  # the dead HAL's end may still be closing
        try:
            if handler.setBaudRate(baudrate):
                break
        except Exception as exc:  # reason: pyserial raises SerialException/OSError
            last = exc
        time.sleep(_OPEN_RETRY_S)
    else:
        raise OSError(f"cannot open {port!r}: {last}")
    try:
        fcntl.flock(handler.ser.fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        fcntl.lockf(handler.ser.fd, fcntl.LOCK_EX | fcntl.LOCK_NB)  # a new HAL's (`take_port`)
        yield handler
    finally:
        handler.closePort()


class _Servos:
    """Register access that answers or raises ``ServoError``."""

    def __init__(self, handler: Any) -> None:  # noqa: ANN401  # reason: scservo_sdk is untyped
        from scservo_sdk import PacketHandler  # noqa: PLC0415

        self._port = handler
        self._packets = PacketHandler(0)

    def _try(self, what: str, call: Callable[[], tuple[int, int]]) -> int:
        why = ""
        for _ in range(_TRIES):
            # An answer that came too late for its own try would be taken for this one's.
            self._port.ser.reset_input_buffer()
            try:
                value, comm = call()
            except IndexError:  # scservo_sdk: a write's late answer in place of the value
                why = "an answer without a value"
                continue
            if comm == 0:
                return value
            why = f"comm={comm}"
        raise ServoError(f"{what}: {why}")

    def read(self, sid: int, addr: int) -> int:
        size = 1 if addr == _TORQUE_ENABLE else 2
        read = self._packets.read1ByteTxRx if size == 1 else self._packets.read2ByteTxRx
        return self._try(f"servo {sid} read {addr}", lambda: read(self._port, sid, addr)[:2])

    def write(self, sid: int, addr: int, value: int) -> None:
        """Write until it reads back."""
        one = addr == _TORQUE_ENABLE
        write = self._packets.write1ByteTxRx if one else self._packets.write2ByteTxRx
        held = -1
        for _ in range(_TRIES):
            self._try(
                f"servo {sid} write {addr}", lambda: (0, write(self._port, sid, addr, value)[0])
            )
            held = self.read(sid, addr)
            if held == value:
                return
        raise ServoError(f"servo {sid}: register {addr} reads back {held}, not {value}")


def lower(
    port: str,
    servo_ids: Sequence[int],
    lower_ids: Sequence[int],
    baudrate: int,
    *,
    ramp_s: float = RAMP_S,
) -> None:
    """Hold ``lower_ids`` where they are, ramp their torque limit to 0, switch all torque off.

    Raises:
        OSError: The port does not open, or another lowering holds it.
        ServoError: A servo does not answer or does not keep a value; torque may be on.
    """
    with _open_port(port, baudrate) as handler:
        servos = _Servos(handler)
        started: dict[int, int] = {}
        for sid in lower_ids:
            if servos.read(sid, _TORQUE_ENABLE) == 0:
                continue  # limp already: it stays so
            started[sid] = servos.read(sid, _TORQUE_LIMIT)
            servos.write(sid, _GOAL_POSITION, servos.read(sid, _PRESENT_POSITION))
        t0 = time.monotonic()
        limits = dict(started)
        while started and any(limits.values()):
            step_at = time.monotonic()
            for sid, start in started.items():
                limit = min(limits[sid], ramp_limit(start, time.monotonic() - t0, ramp_s))
                if limit != limits[sid]:
                    servos.write(sid, _TORQUE_LIMIT, limit)
                    limits[sid] = limit
            time.sleep(max(0.0, _STEP_S - (time.monotonic() - step_at)))
        for sid in servo_ids:
            servos.write(sid, _TORQUE_ENABLE, 0)
        for sid, start in started.items():
            servos.write(sid, _TORQUE_LIMIT, start)


def main(argv: Sequence[str] | None = None) -> int:
    """Process entry point (``feetech_torque_watcher``): waits for one byte, then lowers once.

    Returns 0 when torque read back off everywhere, 0 also when the watcher left without asking.
    It logs nothing: the watcher says how it ended.
    """
    parser = argparse.ArgumentParser(description="Lower a Feetech arm.")
    parser.add_argument("--port", required=True)
    parser.add_argument("--baudrate", type=int, required=True)
    parser.add_argument("--ids", required=True)
    parser.add_argument("--lower-ids", required=True)
    args = parser.parse_args(argv)
    for sig in (signal.SIGINT, signal.SIGHUP, signal.SIGTERM, signal.SIGQUIT):
        signal.signal(sig, signal.SIG_IGN)  # the watcher ends it, with SIGKILL
    with contextlib.suppress(ImportError):
        import scservo_sdk  # noqa: F401, PLC0415  # reason: pay the import before it is needed

    if not os.read(sys.stdin.fileno(), 1):
        return 0
    signal.signal(signal.SIGALRM, signal.SIG_DFL)
    signal.setitimer(signal.ITIMER_REAL, _LIFE_S)
    ids, lower_ids = ([int(i) for i in v.split(",")] for v in (args.ids, args.lower_ids))
    try:
        lower(args.port, ids, lower_ids, args.baudrate)
    except OSError:
        return 2
    except ServoError:
        return 3
    return 0


if __name__ == "__main__":
    os._exit(main())
