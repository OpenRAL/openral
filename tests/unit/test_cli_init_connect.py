"""Unit tests for ``openral connect``: it reads an SO-100/101 and never writes to its servos.

The real HAL and lerobot bus run against ``FakeFeetechSerial``, a pseudo-terminal that
answers like the servo chain and records every register write (CLAUDE.md §1.11).
"""

from __future__ import annotations

import math
from collections.abc import Iterator

import pytest
from openral_cli.main import app
from typer.testing import CliRunner

from tests.unit.fakes.fake_feetech_serial import FakeFeetechSerial

pytest.importorskip("lerobot")
pytest.importorskip("rustypot")

runner = CliRunner()

# STS3215 registers (address), all two bytes, little endian.
_MODEL, _MIN_LIMIT, _MAX_LIMIT, _PRESENT = 3, 9, 11, 56
_STS3215_MODEL = 777


@pytest.fixture(params=[0, 1], ids=["limp", "holding"])
def arm(request: pytest.FixtureRequest) -> Iterator[FakeFeetechSerial]:
    """Six servos at mid-travel, the shoulder pan a quarter turn on."""
    bus = FakeFeetechSerial(initial_torque=request.param)
    for sid, regs in bus.registers.items():
        present = 2048 + 1024 if sid == 1 else 2048
        for addr, value in (
            (_MODEL, _STS3215_MODEL),
            (_MIN_LIMIT, 0),
            (_MAX_LIMIT, 4095),
            (_PRESENT, present),
        ):
            regs[addr : addr + 2] = value.to_bytes(2, "little")
    yield bus
    bus.close()


def test_connect_unsupported_robot_exits_1() -> None:
    result = runner.invoke(app, ["connect", "--robot", "non_existent_robot"])
    assert result.exit_code == 1
    assert "Unknown robot" in result.output


@pytest.mark.parametrize("robot", ["so100", "so101"])
def test_connect_reads_the_joints_and_writes_nothing(arm: FakeFeetechSerial, robot: str) -> None:
    torque = [arm.torque(sid) for sid in arm.servo_ids]
    result = runner.invoke(app, ["connect", "--robot", robot, "--port", arm.path])
    assert arm.writes == []
    assert [arm.torque(sid) for sid in arm.servo_ids] == torque
    assert result.exit_code == 0, result.output
    text = " ".join(result.output.split())
    pan = float(text.split("shoulder_pan=")[1].split()[0])
    assert pan == pytest.approx(math.pi / 2, abs=0.01)
    assert "gripper=0.500" in text


def test_a_silent_servo_fails_and_still_writes_nothing() -> None:
    bus = FakeFeetechSerial(servo_ids=(1, 2, 3, 4, 5))
    try:
        for regs in bus.registers.values():
            regs[_MODEL : _MODEL + 2] = _STS3215_MODEL.to_bytes(2, "little")
        result = runner.invoke(app, ["connect", "--robot", "so100", "--port", bus.path])
        assert result.exit_code == 1
        assert "Runtime error" in result.output
        assert "Missing motor IDs" in result.output
        assert bus.writes == []
    finally:
        bus.close()


def test_a_missing_port_is_a_configuration_error() -> None:
    result = runner.invoke(app, ["connect", "--robot", "so100", "--port", "/dev/openral-no-arm"])
    assert result.exit_code == 1
    assert "Configuration error" in result.output
