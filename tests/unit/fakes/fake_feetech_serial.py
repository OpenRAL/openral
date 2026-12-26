"""Serial-device fake of a Feetech STS servo bus on a pseudo-terminal.

CLAUDE.md §1.11 boundary double for the out-of-process torque watcher
(``openral_hal.feetech_torque_watcher``): that watcher opens a serial *device
path* in another process, so the double has to sit at the device boundary,
not at lerobot's Python bus object (``fake_feetech_bus.py``). A thread answers
Feetech protocol-0 ``PING``, ``READ``, ``WRITE``, ``SYNC READ`` and ``SYNC WRITE`` packets
on the master side of a pty, keeps real per-servo register bytes, and records every write.
"""

from __future__ import annotations

import os
import pty
import select
import threading
import time
import tty
from dataclasses import dataclass, field

_INST_PING = 0x01
_INST_READ = 0x02
_INST_WRITE = 0x03
_INST_SYNC_READ = 0x82
_INST_SYNC_WRITE = 0x83
TORQUE_ENABLE_ADDR = 40
_NO_SERVO = 0xFD  # the id of the packet that `text_on_the_bus` sends


def _checksum(body: bytes) -> int:
    return (~sum(body)) & 0xFF


@dataclass
class FakeFeetechSerial:
    """A pty that answers like a chain of STS3215 servos.

    Args:
        servo_ids: Ids that answer. Any other id stays silent (dark servo).
        initial_torque: ``Torque_Enable`` value every servo starts with.
        torque_off_delay_s: How long a servo takes to answer a torque-off write.
    """

    servo_ids: tuple[int, ...] = (1, 2, 3, 4, 5, 6)
    initial_torque: int = 1
    torque_off_delay_s: float = 0.0
    writes: list[tuple[int, int, int]] = field(default_factory=list)
    registers: dict[int, bytearray] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Open the pty and start the responder thread."""
        for sid in self.servo_ids:
            regs = bytearray(256)
            regs[TORQUE_ENABLE_ADDR] = self.initial_torque
            self.registers[sid] = regs
        self._master, self._slave = pty.openpty()
        tty.setraw(self._slave)  # no echo / line discipline before pyserial opens it
        self.path = os.ttyname(self._slave)
        self._lock = threading.Lock()
        self._stray = b""  # what arrived outside a packet
        self._read_all = threading.Event()
        self._wake, self._stop = os.pipe()
        self._thread = threading.Thread(target=self._serve, daemon=True)
        self._thread.start()

    def torque(self, sid: int) -> int:
        """Current ``Torque_Enable`` byte of servo ``sid``."""
        with self._lock:
            return self.registers[sid][TORQUE_ENABLE_ADDR]

    def text_on_the_bus(self) -> bytes:
        """What reached the bus outside a packet, such as log text, also after the last packet.

        Sends a packet to a servo that does not exist and waits until it was read:
        everything written before it has then been read as well.
        """
        body = bytes([_NO_SERVO, 2, 1])
        self._read_all.clear()
        os.write(self._slave, b"\xff\xff" + body + bytes([_checksum(body)]))
        assert self._read_all.wait(5.0), "the fake bus stopped reading"
        return self._stray

    def release_exclusive(self) -> None:
        """Clear a ``TIOCEXCL`` another process set on the device (``TIOCNXCL``).

        A real tty drops its exclusive flag when its last holder closes it (the
        kernel frees the tty); this pty never fully closes while the double holds
        its own slave end, so a test stands in for that release here.
        """
        import fcntl
        import termios

        fcntl.ioctl(self._slave, termios.TIOCNXCL)

    def close(self) -> None:
        """Stop the responder thread, then close the pty.

        In this order: the next bus can get the same descriptor numbers, and a thread
        that still reads them would take its packets.
        """
        if self._stop < 0:  # already closed
            return
        os.close(self._stop)
        self._stop = -1
        self._thread.join(5.0)
        assert not self._thread.is_alive(), "the fake bus does not stop"
        for fd in (self._slave, self._master, self._wake):
            os.close(fd)

    def _serve(self) -> None:
        buf = bytearray()
        while True:
            ready, _, _ = select.select([self._master, self._wake], [], [])
            if self._wake in ready:  # `close` was called
                return
            buf += os.read(self._master, 256)
            while True:
                start = buf.find(b"\xff\xff")
                # No servo has id 0xFF: a third 0xFF means that the first one is stray.
                while start >= 0 and buf[start + 2 : start + 3] == b"\xff":
                    start += 1
                if start < 0 or len(buf) < start + 4:
                    break
                length = buf[start + 3]
                end = start + 4 + length
                if len(buf) < end:
                    break
                self._stray += bytes(buf[:start])
                packet = bytes(buf[start:end])
                del buf[:end]
                reply = self._handle(packet)
                if reply:
                    os.write(self._master, reply)

    def _handle(self, packet: bytes) -> bytes:
        sid, inst, params = packet[2], packet[4], packet[5:-1]
        if sid == _NO_SERVO:
            self._read_all.set()
        if inst == _INST_SYNC_READ:  # broadcast: each named servo answers in turn
            return b"".join(self._reply(target, _INST_READ, params[:2]) for target in params[2:])
        if inst == _INST_SYNC_WRITE:  # broadcast: nobody answers
            addr, size = params[0], params[1] + 1
            for at in range(2, len(params), size):
                self._reply(params[at], _INST_WRITE, bytes([addr]) + params[at + 1 : at + size])
            return b""
        return self._reply(sid, inst, params)

    def _reply(self, sid: int, inst: int, params: bytes) -> bytes:
        if sid not in self.servo_ids:
            return b""
        data = b""
        if inst == _INST_WRITE and params[:2] == bytes([TORQUE_ENABLE_ADDR, 0]):
            time.sleep(self.torque_off_delay_s)
        with self._lock:
            regs = self.registers[sid]
            if inst == _INST_WRITE:
                addr = params[0]
                regs[addr : addr + len(params) - 1] = params[1:]
                self.writes.append((sid, addr, params[1]))
            elif inst == _INST_READ:
                addr, n = params[0], params[1]
                data = bytes(regs[addr : addr + n])
            elif inst != _INST_PING:
                return b""
        body = bytes([sid, len(data) + 2, 0]) + data
        return b"\xff\xff" + body + bytes([_checksum(body)])
