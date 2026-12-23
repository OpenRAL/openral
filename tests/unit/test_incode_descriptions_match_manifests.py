"""Every ``RobotDescription`` written in ``openral_hal`` agrees with the robot's manifest.

A HAL built without ``description=`` uses the in-code one, and ``reset_to_pose`` checks its
limits. ``SO100_DESCRIPTION`` allowed +/-pi where the arm's manifest allows +/-1.75 rad.
"""

from __future__ import annotations

import importlib
import pkgutil
from pathlib import Path

import openral_hal
import pytest
from openral_core import RobotDescription

_ROBOTS = Path(__file__).resolve().parents[2] / "robots"
_JOINT_FIELDS = ("name", "joint_type", "position_limits", "velocity_limit", "effort_limit")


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
    assert in_code.safety == manifest.safety
    assert [[getattr(j, f) for f in _JOINT_FIELDS] for j in in_code.joints] == [
        [getattr(j, f) for f in _JOINT_FIELDS] for j in manifest.joints
    ]
