"""Every ``RobotDescription`` written in ``openral_hal`` agrees with the robot's manifest.

A HAL built without ``description=`` uses the in-code one and its limits.
``SO100_DESCRIPTION`` allowed +/-pi where the arm's manifest allows +/-1.75 rad.
"""

from __future__ import annotations

import importlib
import math
import pkgutil
from pathlib import Path

import openral_hal
import pytest
from openral_core import RobotDescription

_ROBOTS = Path(__file__).resolve().parents[2] / "robots"
_JOINT_FIELDS = ("name", "joint_type", "position_limits", "velocity_limit", "effort_limit")
#: Caps (of a joint, of the safety envelope) an in-code description may set below its manifest.
_LOWER_IN_CODE = {
    "SO100_DESCRIPTION": (
        ("velocity_limit", "effort_limit"),
        ("max_ee_speed_m_s", "max_joint_speed_factor"),
    )
}


def _in_code() -> dict[str, RobotDescription]:
    found: dict[str, RobotDescription] = {}
    for info in pkgutil.iter_modules(openral_hal.__path__):
        module = importlib.import_module(f"openral_hal.{info.name}")
        for name, value in vars(module).items():
            if isinstance(value, RobotDescription):
                found.setdefault(name, value)
    return found


_IN_CODE = _in_code()


@pytest.fixture(scope="module")
def manifests() -> dict[str, RobotDescription]:
    loaded = [RobotDescription.from_yaml(str(p)) for p in _ROBOTS.glob("*/robot.yaml")]
    return {d.name: d for d in loaded}


def test_the_scan_finds_the_descriptions() -> None:
    assert {"SO100_DESCRIPTION", "FRANKA_PANDA_DESCRIPTION", "UR5e_DESCRIPTION"} <= set(_IN_CODE)


@pytest.mark.parametrize("name", sorted(_IN_CODE))
def test_in_code_description_equals_manifest(
    name: str, manifests: dict[str, RobotDescription]
) -> None:
    in_code = _IN_CODE[name]
    manifest = manifests[in_code.name]
    assert in_code.base_frame == manifest.base_frame
    joint_caps, safety_caps = _LOWER_IN_CODE.get(name, ((), ()))
    assert (
        in_code.safety.model_copy(
            update={cap: getattr(manifest.safety, cap) for cap in safety_caps}
        )
        == manifest.safety
    )
    for cap in safety_caps:
        assert getattr(in_code.safety, cap) <= getattr(manifest.safety, cap)
    fields = [f for f in _JOINT_FIELDS if f not in joint_caps]
    assert [[getattr(j, f) for f in fields] for j in in_code.joints] == [
        [getattr(j, f) for f in fields] for j in manifest.joints
    ]
    for ours, theirs in zip(in_code.joints, manifest.joints, strict=True):
        assert all(getattr(ours, cap) <= getattr(theirs, cap) for cap in joint_caps)


def test_so100_speed_and_effort_limits_were_not_raised_to_the_manifests() -> None:
    """The manifest's speeds are schema defaults, not measurements, so the lower ones stay."""
    arm = _IN_CODE["SO100_DESCRIPTION"]
    assert max(j.velocity_limit or 0.0 for j in arm.joints) <= math.pi
    assert max(j.effort_limit or 0.0 for j in arm.joints) <= 1.5
    assert arm.safety.max_ee_speed_m_s == 0.3
    assert arm.safety.max_joint_speed_factor == 0.5
