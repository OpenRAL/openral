"""``sim run`` refuses a unit-converting rSkill on a scene that does not convert.

``sim run`` applies no ``PolicyIOCodec``; only scenes registered with
``converts_policy_units=True`` own the degrees / gripper-scale / joint-order
conversion. Real manifest + real robot description, no doubles.
"""

from __future__ import annotations

import pathlib

import pytest
from openral_core import RobotDescription
from openral_core.exceptions import ROSConfigError
from openral_rskill._policy_io import PolicyIOCodec
from openral_rskill.loader import load_rskill_manifest
from openral_sim.registry import SCENES
from openral_sim.sim_runner import _check_policy_units_owned

_REPO = pathlib.Path(__file__).resolve().parents[2]
_MANIFEST = load_rskill_manifest(str(_REPO / "rskills" / "rskill-smolvla-so101-eraser_place"))
_ROBOT = RobotDescription.from_yaml(str(_REPO / "robots" / "so101_follower" / "robot.yaml"))


def test_degrees_checkpoint_codec_is_not_identity() -> None:
    assert not PolicyIOCodec.from_manifest(_MANIFEST, _ROBOT).is_identity
    assert PolicyIOCodec().is_identity


def test_non_converting_scene_raises() -> None:
    assert not SCENES.meta("libero_spatial").get("converts_policy_units")
    with pytest.raises(ROSConfigError, match=r"joint_units_are_degrees=True.*gripper_scale=100"):
        _check_policy_units_owned(_MANIFEST, _ROBOT, "libero_spatial")


@pytest.mark.parametrize("scene_id", ["so101_box", "tabletop_push", "openarm_tabletop_pnp"])
def test_converting_scene_passes_when_units_match(scene_id: str) -> None:
    assert SCENES.meta(scene_id).get("converts_policy_units") is True
    _check_policy_units_owned(_MANIFEST, _ROBOT, scene_id, {"joint_units": "degrees"})


@pytest.mark.parametrize("scene_id", ["so101_box", "tabletop_push", "openarm_tabletop_pnp"])
def test_converting_scene_left_in_radians_raises_for_a_degrees_checkpoint(scene_id: str) -> None:
    with pytest.raises(ROSConfigError, match="joint_units='radians'"):
        _check_policy_units_owned(_MANIFEST, _ROBOT, scene_id, {})


def test_radians_checkpoint_on_a_degrees_scene_raises() -> None:
    with pytest.raises(ROSConfigError, match="emits radians"):
        _check_policy_units_owned(
            _MANIFEST.model_copy(update={"action_contract": None}),
            _ROBOT,
            "so101_box",
            {"joint_units": "degrees"},
        )


def _slotted_env(scene_id: str) -> object:
    from openral_core import SimEnvironment

    return SimEnvironment.model_validate(
        {
            "robot_id": "panda_mobile",
            "scene": {"id": scene_id},
            "task": {"id": "t", "scene_id": scene_id, "instruction": "x", "max_steps": 1},
            "vla": {"id": "xr1", "weights_uri": str(_REPO / "rskills" / "xr1-robocasa365")},
        }
    )


def test_slotted_contract_is_refused_on_a_robot_unit_io_scene() -> None:
    from openral_sim.sim_runner import _check_rskill_compatibility

    assert load_rskill_manifest(str(_REPO / "rskills" / "xr1-robocasa365")).action_contract.slots
    assert SCENES.meta("isaac_sim").get("robot_unit_io") is True
    with pytest.raises(ROSConfigError, match="openral deploy sim"):
        _check_rskill_compatibility(_slotted_env("isaac_sim"))


def test_slotted_contract_passes_the_slots_check_on_a_native_action_scene() -> None:
    from openral_sim.sim_runner import _check_rskill_compatibility

    assert SCENES.meta("robocasa_kitchen").get("robot_unit_io") is not True
    try:
        _check_rskill_compatibility(_slotted_env("robocasa_kitchen"))
    except Exception as exc:  # reason: only the slots guard is under test
        assert "action_contract.slots" not in str(exc)
