# SPDX-License-Identifier: Apache-2.0
"""An SO-100/SO-101 arm sinks when its deploy ends, and an e-stop still cuts torque at once.

The real HAL node, its real torque watcher and lowering process, with the harness of
``test_hal_exit_live.py``. ``tests/unit/test_feetech_lowering.py`` covers a lowering that fails.
"""

from __future__ import annotations

import contextlib
import os
import signal
import subprocess
import time
from collections.abc import Callable
from pathlib import Path

import pytest

rclpy = pytest.importorskip("rclpy")
pytest.importorskip("lerobot")
pytest.importorskip("rustypot")
from openral_msgs.msg import SafetyStatus  # noqa: E402  # reason: needs ROS
from rclpy.qos import QoSDurabilityPolicy, QoSProfile, QoSReliabilityPolicy  # noqa: E402
from std_msgs.msg import Empty  # noqa: E402

from tests.integration.test_hal_exit_live import (  # noqa: E402
    _energised,
    _energised_hal,
    _estop,
    _on_port,
    _until,
)
from tests.unit.fakes.fake_feetech_serial import (  # noqa: E402
    TORQUE_LIMIT_ADDR,
    FakeFeetechSerial,
)

_BOUND_S = 6.0  # the watcher's 5 s, and a busy machine
_AT_ONCE_S = 1.0
_WATCHER_HANGS_S = 7.0  # the HAL gives the watcher 5.5 s and 0.5 s more, then cuts itself
_EXIT_S = 15.0  # torque is off by then; a busy machine needs seconds to end the process
_LATCHED = QoSProfile(
    reliability=QoSReliabilityPolicy.RELIABLE,
    durability=QoSDurabilityPolicy.TRANSIENT_LOCAL,
    depth=1,
)


def _arm_limit(bus: FakeFeetechSerial) -> int:
    return max(bus.word(sid, TORQUE_LIMIT_ADDR) for sid in bus.servo_ids[:-1])


def _sinks(bus: FakeFeetechSerial, since: float) -> None:
    """Torque stays on while the limit goes down, and is off within the bound."""
    assert _until(lambda: _arm_limit(bus) <= 350, 2), "the arm is not being lowered"
    assert _energised(bus) == 6
    assert _until(lambda: _energised(bus) == 0, _BOUND_S)
    assert 4.0 < time.monotonic() - since < _BOUND_S
    assert _until(lambda: _arm_limit(bus) == 1000, 1), "the next deploy finds no limit"


@pytest.mark.parametrize("signum", [signal.SIGINT, signal.SIGTERM, signal.SIGHUP])
def test_the_arm_sinks_on_a_signal(tmp_path: Path, signum: signal.Signals) -> None:
    with _energised_hal(tmp_path, how="lower") as (bus, hal, log):
        asked = time.monotonic()
        hal.send_signal(signum)
        time.sleep(1.5)
        hal.send_signal(signal.SIGINT)  # impatient; or the launch, which repeats it
        _sinks(bus, asked)
        assert _until(lambda: hal.poll() is not None, _EXIT_S), log.read_text()
        assert hal.returncode == 0, log.read_text()
    said = log.read_text()
    assert "hal.lowering.ended" in said and "torque_off=True" in said, said


def test_the_arm_sinks_when_the_hal_is_killed(tmp_path: Path) -> None:
    with _energised_hal(tmp_path, how="lower") as (bus, hal, _):
        hal.kill()
        died = time.monotonic()
        hal.wait()
        bus.release_exclusive()  # the kernel's part on a real tty
        _sinks(bus, died)


def test_a_press_during_the_lowering_cuts_at_once(tmp_path: Path) -> None:
    with _energised_hal(tmp_path, how="lower") as (bus, hal, log):
        hal.send_signal(signal.SIGINT)
        assert _until(lambda: _arm_limit(bus) <= 350, 2), log.read_text()
        assert _energised(bus) == 6
        _estop()
        assert _until(lambda: _energised(bus) == 0, _AT_ONCE_S), log.read_text()
        assert _until(lambda: hal.poll() is not None, _EXIT_S), log.read_text()
        assert hal.returncode == 0, log.read_text()


def _watcher(bus: FakeFeetechSerial) -> int:
    """The torque watcher; the lowering process is started without a parent pid."""
    (pid,) = (p for p in _on_port(bus.path) if b"--parent-pid" in _args(p))
    return pid


def _args(pid: int) -> bytes:
    with contextlib.suppress(OSError):
        return Path(f"/proc/{pid}/cmdline").read_bytes()
    return b""


def _nobody_else_writes(bus: FakeFeetechSerial) -> None:
    assert _until(lambda: not _on_port(bus.path), 1), "a process of the watcher is left"
    writes = len(bus.writes)
    time.sleep(0.5)
    assert len(bus.writes) == writes


@pytest.mark.parametrize("hangs", ["the watcher", "the watcher and the lowering"])
def test_a_hung_watcher_does_not_keep_the_arm_powered(tmp_path: Path, hangs: str) -> None:
    with _energised_hal(tmp_path, how="lower") as (bus, hal, log):
        if hangs == "the watcher":
            os.kill(_watcher(bus), signal.SIGSTOP)
        asked = time.monotonic()
        hal.send_signal(signal.SIGINT)
        if hangs != "the watcher":
            assert _until(lambda: _arm_limit(bus) <= 350, 2), log.read_text()
            for pid in _on_port(bus.path):
                os.kill(pid, signal.SIGSTOP)
        assert _until(lambda: _energised(bus) == 0, _WATCHER_HANGS_S), log.read_text()
        assert time.monotonic() - asked < _WATCHER_HANGS_S
        assert _until(lambda: hal.poll() is not None, _EXIT_S), log.read_text()
        assert hal.returncode == 0, log.read_text()
        _nobody_else_writes(bus)
    assert "hal.torque_watcher.failed" in log.read_text()


def test_a_press_cuts_at_once_also_when_the_watcher_hangs(tmp_path: Path) -> None:
    with _energised_hal(tmp_path, how="lower") as (bus, hal, log):
        os.kill(_watcher(bus), signal.SIGSTOP)
        hal.send_signal(signal.SIGINT)
        assert _until(lambda: "hal.lowering.started" in log.read_text(), 2), log.read_text()
        _estop()
        assert _until(lambda: _energised(bus) == 0, _AT_ONCE_S), log.read_text()
        assert _until(lambda: hal.poll() is not None, _EXIT_S), log.read_text()
        _nobody_else_writes(bus)


def test_the_hal_cuts_when_the_watcher_dies_while_the_arm_sinks(tmp_path: Path) -> None:
    with _energised_hal(tmp_path, how="lower") as (bus, hal, log):
        hal.send_signal(signal.SIGINT)
        assert _until(lambda: _arm_limit(bus) <= 350, 2), log.read_text()
        os.kill(_watcher(bus), signal.SIGKILL)
        assert _until(lambda: _energised(bus) == 0, _AT_ONCE_S), log.read_text()
        assert _until(lambda: hal.poll() is not None, _EXIT_S), log.read_text()
        _nobody_else_writes(bus)


def test_a_press_cuts_at_once_also_when_the_hal_dies_of_it(tmp_path: Path) -> None:
    """The stop hangs in the driver and the HAL is killed for it: that is no gentle end."""
    with _energised_hal(tmp_path, how="hang estop") as (bus, hal, log):
        _estop()
        assert _until(lambda: "estop hangs" in log.read_text(), 3), log.read_text()
        assert _energised(bus) == 6
        hal.kill()
        hal.wait()
        bus.release_exclusive()  # the kernel's part on a real tty
        assert _until(lambda: _energised(bus) == 0, _AT_ONCE_S), log.read_text()


class _Kernel:
    """Publishes what the safety kernel does when it latches: its status, then the e-stop."""

    def __init__(self) -> None:
        self._node = rclpy.create_node("test_soft_lower_kernel")
        self._pub = self._node.create_publisher(SafetyStatus, "/openral/safety_status", _LATCHED)
        self._estop = self._node.create_publisher(Empty, "/openral/estop", 10)
        pubs = (self._pub, self._estop)
        assert _until(lambda: all(pub.get_subscription_count() > 0 for pub in pubs), 10)
        self.status(100, latched=False)
        time.sleep(0.5)

    def status(self, epoch: int, *, reason: int = 0, latched: bool = True) -> None:
        msg = SafetyStatus(stop_epoch=epoch, drop_reason=reason, latched=latched)
        msg.header.stamp = self._node.get_clock().now().to_msg()
        self._pub.publish(msg)

    def estop(self) -> None:
        self._estop.publish(Empty())

    def close(self) -> None:
        self._node.destroy_node()


def _latched_for_the_launch(
    tmp_path: Path,
    then: Callable[[_Kernel, FakeFeetechSerial, subprocess.Popen[bytes], float], None],
    *,
    copy: bool = True,
) -> None:
    with _energised_hal(tmp_path, how="lower") as (bus, hal, log):
        kernel = _Kernel()
        try:
            latched = time.monotonic()
            kernel.status(101, reason=SafetyStatus.DROP_OUTPUT_GONE)
            if copy:
                kernel.estop()
            assert _until(lambda: _arm_limit(bus) <= 350, 2), log.read_text()
            kernel.status(101, reason=SafetyStatus.DROP_OUTPUT_GONE)  # its 1 Hz repeat
            time.sleep(0.5)
            assert _energised(bus) == 6, log.read_text()
            then(kernel, bus, hal, latched)
        finally:
            kernel.close()


def test_the_arm_sinks_when_the_launch_is_gone(tmp_path: Path) -> None:
    def then(_k: _Kernel, bus: FakeFeetechSerial, hal: subprocess.Popen[bytes], t: float) -> None:
        _sinks(bus, t)
        time.sleep(4)  # longer than an exit takes
        assert hal.poll() is None, "it stays up, stopped, as after an e-stop"

    _latched_for_the_launch(tmp_path, then)


def test_a_hung_watcher_does_not_keep_the_arm_powered_when_the_launch_is_gone(
    tmp_path: Path,
) -> None:
    """No signal ever comes here: the HAL's own clock has to end it."""
    with _energised_hal(tmp_path, how="lower") as (bus, hal, log):
        kernel = _Kernel()
        try:
            os.kill(_watcher(bus), signal.SIGSTOP)
            kernel.status(101, reason=SafetyStatus.DROP_OUTPUT_GONE)
            assert _until(lambda: _energised(bus) == 0, _WATCHER_HANGS_S), log.read_text()
            # The HAL checks for itself what the process that goes on trying has cut.
            assert _until(lambda: "hal.lowering.ended" in log.read_text(), 3), log.read_text()
            _nobody_else_writes(bus)
            assert hal.poll() is None and "Traceback" not in log.read_text(), log.read_text()
        finally:
            kernel.close()


def test_the_arm_sinks_also_when_the_hal_reads_both_messages_together(tmp_path: Path) -> None:
    """The HAL waits for a servo while the kernel sends them."""
    with _energised_hal(tmp_path, how="lower") as (bus, _hal, log):
        kernel = _Kernel()
        try:
            bus.silent = True  # each read of the joints takes 0.15 s now
            time.sleep(0.2)
            kernel.status(101, reason=SafetyStatus.DROP_OUTPUT_GONE)
            kernel.estop()
            time.sleep(0.05)
            bus.silent = False
            went_on = time.monotonic()
            _sinks(bus, went_on)
            assert "lowering cut short" not in log.read_text()
        finally:
            kernel.close()


@pytest.mark.parametrize(
    "second",
    [
        "a press",
        "a press, the kernel's own copy was lost",
        "a press taken for the lost copy, counted by the kernel",
        "the kernel's newer latch",
    ],
)
def test_a_second_stop_after_the_launch_is_gone_cuts_at_once(tmp_path: Path, second: str) -> None:
    def then(k: _Kernel, bus: FakeFeetechSerial, _h: subprocess.Popen[bytes], _t: float) -> None:
        if "counted" in second:
            k.status(102, reason=SafetyStatus.DROP_OUTPUT_GONE)
        elif second.startswith("a press"):
            _estop()
        else:
            k.status(102, reason=SafetyStatus.KIND_WORKSPACE)
        assert _until(lambda: _energised(bus) == 0, _AT_ONCE_S)

    _latched_for_the_launch(tmp_path, then, copy="was lost" not in second)


@pytest.mark.parametrize("reason", [SafetyStatus.DROP_EXTERNAL_ESTOP, SafetyStatus.KIND_WORKSPACE])
def test_a_latch_of_the_kernel_during_the_lowering_cuts_at_once(
    tmp_path: Path, reason: int
) -> None:
    """Its status alone is enough: the e-stop message may be lost."""
    with _energised_hal(tmp_path, how="lower") as (bus, hal, log):
        kernel = _Kernel()
        try:
            hal.send_signal(signal.SIGINT)
            assert _until(lambda: _arm_limit(bus) <= 350, 2), log.read_text()
            assert _energised(bus) == 6
            kernel.status(101, reason=reason)
            assert _until(lambda: _energised(bus) == 0, _AT_ONCE_S), log.read_text()
        finally:
            kernel.close()


@pytest.mark.parametrize("reason", [SafetyStatus.DROP_EXTERNAL_ESTOP, SafetyStatus.KIND_WORKSPACE])
def test_every_other_latch_of_the_kernel_cuts_at_once(tmp_path: Path, reason: int) -> None:
    with _energised_hal(tmp_path, how="lower") as (bus, _hal, log):
        kernel = _Kernel()
        try:
            kernel.status(101, reason=reason)
            assert _until(lambda: _energised(bus) == 0, _AT_ONCE_S), log.read_text()
            assert _arm_limit(bus) == 1000, "it was lowered"
        finally:
            kernel.close()


def test_the_end_after_a_press_does_not_lower(tmp_path: Path) -> None:
    with _energised_hal(tmp_path, how="lower") as (bus, hal, log):
        _estop()
        assert _until(lambda: _energised(bus) == 0, _AT_ONCE_S), log.read_text()
        hal.send_signal(signal.SIGINT)
        assert _until(lambda: hal.poll() is not None, _EXIT_S), log.read_text()
        assert _energised(bus) == 0 and _arm_limit(bus) == 1000, log.read_text()


def test_the_launchs_end_after_a_press_does_not_lower(tmp_path: Path) -> None:
    """Both topics at once, the e-stop first: nobody can say whose it was."""
    with _energised_hal(tmp_path, how="lower") as (bus, _hal, log):
        kernel = _Kernel()
        try:
            _estop()
            assert _until(lambda: _energised(bus) == 0, _AT_ONCE_S), log.read_text()
            kernel.status(101, reason=SafetyStatus.DROP_OUTPUT_GONE)
            time.sleep(0.5)
            assert _energised(bus) == 0 and _arm_limit(bus) == 1000
        finally:
            kernel.close()
