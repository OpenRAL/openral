# SPDX-License-Identifier: Apache-2.0
"""A signal ends the HAL process: its disconnect finishes, or the torque watcher takes over.

The real HAL node ``main``, the real ``SO100FollowerHAL`` with lerobot's bus driver, and its real
torque watcher, in a process of its own that gets real signals. The double is the serial device
(``FakeFeetechSerial``, a pty that answers the Feetech protocol).
"""

from __future__ import annotations

import contextlib
import json
import os
import signal
import struct
import subprocess
import sys
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path

import pytest

rclpy = pytest.importorskip("rclpy")
pytest.importorskip("lerobot")
pytest.importorskip("rustypot")
from lifecycle_msgs.msg import Transition  # noqa: E402  # reason: needs ROS
from lifecycle_msgs.srv import ChangeState  # noqa: E402
from rclpy.duration import Duration  # noqa: E402
from std_msgs.msg import Empty  # noqa: E402

from tests.unit.fakes.fake_feetech_serial import FakeFeetechSerial  # noqa: E402

pytestmark = [
    pytest.mark.skipif(sys.platform != "linux", reason="pty + pidfd are Linux-only"),
    # These tests publish an e-stop. It must not reach a robot that runs on this network.
    pytest.mark.usefixtures("ros_domain"),
]

_JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")
_NODE = "openral_hal_exit_test"
_LAUNCH_SIGKILL_S = 10.0  # after Ctrl-C; its SIGTERM at 5 s finds the HAL disconnected

_HAL = """
import ctypes, sys, time
port, calibration, how = sys.argv.pop(1), sys.argv.pop(1), sys.argv.pop(1)
from openral_hal.lifecycle import make_lifecycle_main
from openral_hal.so100_follower import SO100FollowerHAL

class Cuts(SO100FollowerHAL):
    # For the tests of the disconnect itself. The lowering: test_so100_soft_lower_live.py.
    def start_lowering(self):
        return False

class Hung(Cuts):
    def connect(self):
        super().connect()
        # A driver call that never returns and holds the interpreter meanwhile.
        self._robot.disconnect = lambda: ctypes.PyDLL(None).sleep(600)

class HungRunning(Cuts):
    def read_state(self):
        # A driver call that never returns, also not for a signal: a lock taken twice.
        print("hangs", flush=True)
        lock = ctypes.create_string_buffer(256)
        for _ in range(2):
            ctypes.CDLL(None).pthread_mutex_lock(lock)

class HungEstop(SO100FollowerHAL):
    def _cut_torque(self, robot):
        print("estop hangs", flush=True)
        time.sleep(600)

class SlowDisconnect(Cuts):
    def disconnect(self):
        print("disconnecting", flush=True)
        time.sleep(2)
        super().disconnect()

class SlowConnect(Cuts):
    def _preflight_servo_ping(self, robot):
        print("connecting", flush=True)
        time.sleep(600)

if how == "late":
    from openral_core import ros_signals
    hold = ros_signals.stop_through_signals
    late = iter([True])
    def held_late(stop):
        if next(late, False):
            print("late interrupt", flush=True)
            raise KeyboardInterrupt
        hold(stop)
    ros_signals.stop_through_signals = held_late

hal = {"hang": Hung, "hang running": HungRunning, "slow connect": SlowConnect}
hal["slow disconnect"] = SlowDisconnect
hal["hang estop"] = HungEstop
hal["lower"] = SO100FollowerHAL
hal = hal.get(how, Cuts)
make_lifecycle_main(
    "openral_hal_exit_test",
    lambda: hal(port=port, id="exit_test", calibration_dir=calibration),
)()
"""


@contextmanager
def _energised_hal(
    tmp_path: Path,
    *,
    torque_off_delay_s: float = 0.0,
    how: str = "-",
    ignored: str = "",
    unread: int | None = None,
) -> Iterator[tuple[FakeFeetechSerial, subprocess.Popen[bytes], Path]]:
    bus = FakeFeetechSerial(initial_torque=0)
    calibration = {}
    for sid, name in enumerate(_JOINTS, start=1):
        registers = bus.registers[sid]
        registers[3:5] = struct.pack("<H", 777)  # Model_Number: STS3215
        registers[9:13] = struct.pack("<HH", 0, 4095)  # Min / Max_Position_Limit
        registers[56:58] = struct.pack("<H", 2048)  # Present_Position
        calibration[name] = {
            "id": sid, "drive_mode": 0, "homing_offset": 0, "range_min": 0, "range_max": 4095,
        }  # fmt: skip
    (tmp_path / "exit_test.json").write_text(json.dumps(calibration))
    log = tmp_path / "hal.log"
    env = {k: v for k, v in os.environ.items() if not k.startswith("OTEL_")}
    with log.open("wb") as file:
        out = file if unread is None else unread
        hal = subprocess.Popen(  # reason: fixed argv
            # What a script's `ros2 launch ... &` or `nohup` leaves to the processes it starts.
            ["sh", "-c", f'trap "" {ignored}; exec "$@"' if ignored else 'exec "$@"', "sh",
             sys.executable, "-c", _HAL, bus.path, str(tmp_path), how],
            stdout=out, stderr=out, env=env,
        )  # fmt: skip
    rclpy.init()
    driver = rclpy.create_node("test_hal_exit_driver")
    try:
        change = driver.create_client(ChangeState, f"/{_NODE}/change_state")
        assert change.wait_for_service(120), log.read_text()
        for transition in (Transition.TRANSITION_CONFIGURE, Transition.TRANSITION_ACTIVATE):
            if how == "slow connect":
                change.call_async(ChangeState.Request(transition=Transition(id=transition)))
                assert _until(lambda: "connecting" in log.read_text(), 60), log.read_text()
                break
            request = ChangeState.Request()
            request.transition.id = transition
            done = change.call_async(request)
            rclpy.spin_until_future_complete(driver, done, timeout_sec=60)
            assert done.done() and done.result().success, log.read_text()
        assert _energised(bus) == 6, log.read_text()
        bus.torque_off_delay_s = torque_off_delay_s
        time.sleep(0.5)  # some telemetry to deliver
        yield bus, hal, log
    finally:
        if hal.poll() is None:
            hal.kill()
        hal.wait()
        driver.destroy_node()
        rclpy.try_shutdown()
        # The torque watcher opens the port by its path. It must be done before the path is free,
        # or it cuts the torque of the next test, whose port gets the same one.
        with contextlib.suppress(OSError):  # released already
            bus.release_exclusive()
        try:
            assert _until(lambda: not _on_port(bus.path), 15), "a torque watcher is left"
        finally:
            bus.close()


def _on_port(port: str) -> list[int]:
    """The processes started for this serial port.

    ``/proc`` also shows those of a container. It has a ``/dev/pts`` of its own, in which the same
    name is another port.
    """
    ours = os.stat("/dev/pts")
    found = []
    for args in Path("/proc").glob("[0-9]*/cmdline"):
        with contextlib.suppress(OSError):  # ended meanwhile, or another user's
            named = f"--port={port}".encode() in args.read_bytes().split(b"\0")
            if named and os.path.samestat(os.stat(args.parent / "root/dev/pts"), ours):
                found.append(int(args.parent.name))
    return found


def _energised(bus: FakeFeetechSerial) -> int:
    return sum(bus.torque(sid) for sid in bus.servo_ids)


def _until(reached: Callable[[], bool], timeout_s: float) -> bool:
    deadline = time.monotonic() + timeout_s
    while not reached():
        if time.monotonic() > deadline:
            return False
        time.sleep(0.005)
    return True


@pytest.mark.parametrize(
    ("first", "during"),
    [
        (
            signal.SIGINT,
            signal.SIGINT,
        ),  # a deploy without a terminal: from the CLI, then the launch
        (signal.SIGTERM, signal.SIGINT),  # a service manager's stop
        (signal.SIGINT, signal.SIGTERM),
    ],
)
def test_a_second_signal_does_not_cut_the_disconnect(
    tmp_path: Path, first: signal.Signals, during: signal.Signals
) -> None:
    with _energised_hal(tmp_path, torque_off_delay_s=0.04) as (bus, hal, log):
        asked = time.monotonic()
        hal.send_signal(first)
        assert _until(lambda: _energised(bus) < 6, 5), log.read_text()
        assert _energised(bus) > 0, "the bus is too fast for this test"
        hal.send_signal(during)
        assert _until(lambda: _energised(bus) == 0, 3), log.read_text()
        assert _until(lambda: hal.poll() is not None, 10), log.read_text()
        assert time.monotonic() - asked < _LAUNCH_SIGKILL_S, log.read_text()
        assert hal.returncode == 0, log.read_text()
    said = log.read_text()
    assert "hal.disconnect" in said, said
    assert "torque_watcher.triggered" not in said, "the HAL itself cut torque, not the watcher"


@pytest.mark.parametrize(
    ("first", "during"),
    [
        (signal.SIGINT, signal.SIGINT),
        (signal.SIGTERM, signal.SIGINT),
        (signal.SIGINT, signal.SIGTERM),
        (signal.SIGINT, signal.SIGHUP),
    ],
)
def test_a_signal_later_than_the_burst_does_not_cut_a_slow_disconnect(
    tmp_path: Path, first: signal.Signals, during: signal.Signals
) -> None:
    """``one_interrupt_per_burst`` ignores it for 1 s; from then on it must be held."""
    with _energised_hal(tmp_path, how="slow disconnect") as (bus, hal, log):
        hal.send_signal(first)
        assert _until(lambda: "disconnecting" in log.read_text(), 1), log.read_text()
        time.sleep(1.2)
        assert _energised(bus) == 6, "the disconnect is too fast for this test"
        hal.send_signal(during)
        assert _until(lambda: hal.poll() is not None, 10), log.read_text()
        assert hal.returncode == 0, log.read_text()
        assert _energised(bus) == 0, log.read_text()
    assert "torque_watcher.triggered" not in log.read_text(), log.read_text()


@pytest.mark.parametrize("signum", [signal.SIGINT, signal.SIGTERM])
def test_a_hal_started_with_the_signal_ignored_still_ends_on_it(
    tmp_path: Path, signum: signal.Signals
) -> None:
    """A script that runs ``ros2 launch ... &`` starts every node with SIGINT ignored."""
    with _energised_hal(tmp_path, ignored=signum.name[3:]) as (bus, hal, log):
        hal.send_signal(signum)
        assert _until(lambda: _energised(bus) == 0, 3), "the signal is ignored: torque stays on"
        assert _until(lambda: hal.poll() is not None, 10), log.read_text()
        assert hal.returncode == 0, log.read_text()
    assert "torque_watcher.triggered" not in log.read_text(), log.read_text()


def test_nohup_keeps_its_meaning(tmp_path: Path) -> None:
    with _energised_hal(tmp_path, ignored="HUP") as (bus, hal, log):
        hal.send_signal(signal.SIGHUP)
        time.sleep(2)
        assert hal.poll() is None, log.read_text()
        assert _energised(bus) == 6, log.read_text()


def test_an_interrupt_raised_as_the_spin_returns_does_not_skip_the_disconnect(
    tmp_path: Path,
) -> None:
    """rclpy closes the context on a signal, which may end the spin before Python's own handler
    raises. The interrupt then lands in the teardown, just before signals are held."""
    with _energised_hal(tmp_path, how="late") as (bus, hal, log):
        hal.send_signal(signal.SIGTERM)
        assert _until(lambda: hal.poll() is not None, 10), log.read_text()
        assert hal.returncode == 0, log.read_text()
        assert _energised(bus) == 0, log.read_text()
    said = log.read_text()
    assert "late interrupt" in said, said
    assert "torque_watcher.triggered" not in said, said


@pytest.mark.parametrize("gap_s", [0.0, 0.001, 0.003])
def test_a_second_signal_within_milliseconds_does_not_skip_the_disconnect(
    tmp_path: Path, gap_s: float
) -> None:
    with _energised_hal(tmp_path, torque_off_delay_s=0.02) as (bus, hal, log):
        hal.send_signal(signal.SIGINT)
        time.sleep(gap_s)
        hal.send_signal(signal.SIGINT)
        assert _until(lambda: hal.poll() is not None, 10), log.read_text()
        assert hal.returncode == 0, log.read_text()
        assert _energised(bus) == 0, log.read_text()
    assert "torque_watcher.triggered" not in log.read_text(), log.read_text()


def test_a_hung_bus_is_left_to_the_torque_watcher(tmp_path: Path) -> None:
    with _energised_hal(tmp_path, how="hang") as (bus, hal, log):
        hal.send_signal(signal.SIGINT)
        assert _until(lambda: hal.poll() is not None, 10), log.read_text()
        assert hal.returncode == -signal.SIGALRM, log.read_text()
        bus.release_exclusive()  # the kernel's part on a real tty
        assert _until(lambda: _energised(bus) == 0, 6), log.read_text()  # lowered first
        assert _until(lambda: "torque_watcher.torque_off" in log.read_text(), 5), log.read_text()


@pytest.mark.parametrize("signum", [signal.SIGINT, signal.SIGTERM, signal.SIGHUP])
def test_a_driver_call_that_hangs_before_the_signal_does_not_keep_the_hal(
    tmp_path: Path, signum: signal.Signals
) -> None:
    with _energised_hal(tmp_path, how="hang running") as (bus, hal, log):
        assert _until(lambda: "hangs" in log.read_text(), 5), log.read_text()
        hal.send_signal(signum)
        assert _until(lambda: hal.poll() is not None, 8), log.read_text()
        assert hal.returncode == -signal.SIGALRM, log.read_text()
        bus.release_exclusive()  # the kernel's part on a real tty
        assert _until(lambda: _energised(bus) == 0, 6), log.read_text()  # lowered first


def test_an_interrupted_connect_is_disconnected(tmp_path: Path) -> None:
    with _energised_hal(tmp_path, how="slow connect") as (bus, hal, log):
        hal.send_signal(signal.SIGTERM)
        assert _until(lambda: "hal.disconnect " in log.read_text(), 3), log.read_text()
        assert _energised(bus) == 0, log.read_text()
        assert _until(lambda: hal.poll() is not None, 10), log.read_text()
        assert hal.returncode == 0, log.read_text()
    assert "torque_watcher.triggered" not in log.read_text(), log.read_text()


def _estop() -> None:
    node = rclpy.create_node("test_hal_exit_estop")
    pub = node.create_publisher(Empty, "/openral/estop", 10)
    assert _until(lambda: pub.get_subscription_count() > 0, 10)
    pub.publish(Empty())
    pub.wait_for_all_acked(Duration(seconds=2))
    node.destroy_node()


def test_a_signal_during_the_estop_still_cuts_torque_and_says_so(tmp_path: Path) -> None:
    with _energised_hal(tmp_path, torque_off_delay_s=0.04) as (bus, hal, log):
        _estop()
        assert _until(lambda: _energised(bus) < 6, 5), log.read_text()
        hal.send_signal(signal.SIGTERM)
        # It is carried out again, to its proven end, before the HAL lets go of the bus.
        assert _until(lambda: "hardware estop completed" in log.read_text(), 4), log.read_text()
        assert _energised(bus) == 0, log.read_text()
        assert _until(lambda: hal.poll() is not None, 10), log.read_text()
    said = log.read_text()
    assert "hardware estop NOT acknowledged downstream: a signal" in said, said
    assert "torque_watcher.triggered" not in said, said


@pytest.mark.parametrize("reader", ["hangs", "gone"])
@pytest.mark.parametrize("stop", ["estop", "SIGTERM"])
def test_torque_is_cut_when_nobody_reads_the_output(tmp_path: Path, stop: str, reader: str) -> None:
    """The output goes to ``ros2 launch``, which hangs with its terminal (Ctrl+S) or is gone."""
    read, write = os.pipe()
    try:
        with _energised_hal(tmp_path, unread=write) as (bus, hal, _):
            if reader == "gone":
                os.close(read)
            else:
                os.set_blocking(write, False)
                for size in (4096, 1):
                    with contextlib.suppress(BlockingIOError):
                        while True:
                            os.write(write, b"x" * size)
                os.set_blocking(write, True)
            if stop == "estop":
                _estop()
            else:
                hal.send_signal(signal.SIGTERM)
            assert _until(lambda: _energised(bus) == 0, 3)
            if stop == "estop":
                time.sleep(0.5)
                assert hal.poll() is None, "the HAL stays up after an e-stop"
            else:
                assert _until(lambda: hal.poll() is not None, 10)
                assert hal.returncode == 0
    finally:
        os.close(write)
        if reader != "gone":
            os.close(read)
