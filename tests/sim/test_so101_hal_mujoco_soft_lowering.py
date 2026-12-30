"""How an SO-101 comes down when its HAL dies: the real watcher and lowering process on MuJoCo.

The servos' registers (``FakeFeetechSerial``) drive the SO-101 model in real time: the goal is the
position target, ``Torque_Limit`` the share of the stall torque, ``Torque_Enable`` switches it
off, and the encoder reads the joint. The model has the servo's torque, friction and damping; it
does not prove how fast a real servo takes a new limit.
"""

from __future__ import annotations

import math
import threading
import time
from dataclasses import dataclass, field

import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco")
try:
    from robot_descriptions import so_arm101_mj_description
except Exception as exc:  # reason: it fetches the model on first import
    pytest.skip(f"so_arm101_mj_description unavailable: {exc}", allow_module_level=True)
from openral_hal.feetech_torque_watcher import FeetechTorqueWatcher  # noqa: E402

from tests.unit.fakes.fake_feetech_serial import (  # noqa: E402
    TORQUE_LIMIT_ADDR,
    FakeFeetechSerial,
)

pytestmark = pytest.mark.sim

_IDS = (1, 2, 3, 4, 5, 6)
_GOAL_ADDR = 42
_PRESENT_ADDR = 56
_TICKS_PER_RAD = 4096 / (2 * math.pi)

#: Joint angles that the arm holds up, shoulder_pan to gripper.
_POSES = {
    "stretched out": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    "upright": [0.0, -0.8, 0.3, 0.5, 0.0, 0.0],
    "horizontal": [0.0, 1.2, -1.2, 0.0, 0.0, 0.0],
}


@dataclass
class _Arm:
    """The model, stepped in real time from the servo registers, by a thread of its own."""

    bus: FakeFeetechSerial
    pose: list[float]
    #: (seconds, any torque on, height of the tip, speed of the tip)
    track: list[tuple[float, bool, float, float]] = field(default_factory=list)

    def __post_init__(self) -> None:
        self._model = mujoco.MjModel.from_xml_path(so_arm101_mj_description.MJCF_PATH)
        self._data = mujoco.MjData(self._model)
        self._stall = self._model.actuator_forcerange[:, 1].copy()
        self._data.qpos[:6] = self.pose
        for sid, angle in zip(_IDS, self.pose, strict=True):
            self.bus.set_word(sid, _GOAL_ADDR, self._ticks(angle))
        self._step(0.5)
        self.track.clear()
        self._done = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    @staticmethod
    def _ticks(angle: float) -> int:
        return round(2048 + angle * _TICKS_PER_RAD)

    def _step(self, seconds: float) -> None:
        on = np.array([self.bus.torque(sid) for sid in _IDS])
        limit = np.array([self.bus.word(sid, TORQUE_LIMIT_ADDR) for sid in _IDS]) / 1000
        goal = np.array([self.bus.word(sid, _GOAL_ADDR) for sid in _IDS])
        force = self._stall * limit * on
        self._model.actuator_forcerange[:, 0] = -force
        self._model.actuator_forcerange[:, 1] = force
        self._data.ctrl[:] = (goal - 2048) / _TICKS_PER_RAD
        dt = self._model.opt.timestep
        for _ in range(round(seconds / dt)):
            before = self._data.xpos[-1].copy()
            mujoco.mj_step(self._model, self._data)
            speed = float(np.linalg.norm(self._data.xpos[-1] - before) / dt)
            self.track.append((self._data.time, bool(on.any()), float(before[2]), speed))
        for sid, angle in zip(_IDS, self._data.qpos[:6], strict=True):
            self.bus.set_word(sid, _PRESENT_ADDR, self._ticks(float(angle)))

    def _run(self) -> None:
        behind = time.monotonic()
        while not self._done.is_set():
            self._step(0.01)
            behind += 0.01
            time.sleep(max(0.0, behind - time.monotonic()))

    def stop(self) -> None:
        self._done.set()
        self._thread.join()


def _comes_down(pose: str, *, lower: bool) -> tuple[float, float, float]:
    """Peak tip speed with torque on, peak after the cut, and the height left at the cut."""
    bus = FakeFeetechSerial(servo_ids=_IDS)
    arm = _Arm(bus, _POSES[pose])
    try:
        watcher = FeetechTorqueWatcher.spawn(bus.path, _IDS, 1_000_000, lower_ids=_IDS[:-1])
        arm.track.clear()
        if lower:
            watcher.lower()
            assert watcher.proc.wait(timeout=8) == 0
        else:
            assert watcher.stop(clean=False) == 0
        time.sleep(1.5)
    finally:
        arm.stop()
        bus.close()
    peak_held = max((speed for _, on, _, speed in arm.track if on), default=0.0)
    limp = [(height, speed) for _, on, height, speed in arm.track if not on]
    return peak_held, max(speed for _, speed in limp), limp[0][0] - limp[-1][0]


@pytest.mark.parametrize("pose", list(_POSES))
def test_the_arm_comes_down_slower_than_it_falls(pose: str) -> None:
    _, falling, height = _comes_down(pose, lower=False)
    sinking, after, left = _comes_down(pose, lower=True)
    print(
        f"{pose}: cut {falling:.2f} m/s from {height:.2f} m; "
        f"lowered {sinking:.2f} m/s, then {after:.2f} m/s from {left:.2f} m"
    )
    assert sinking < 0.35
    assert max(sinking, after) <= falling + 0.05
    assert left <= height + 0.01
