"""``RobotDescription.home_pose`` and the reasoner's ``start_from_home``, on a real manifest."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import pytest
import yaml
from openral_core.schemas import ExecuteRskillTool, RobotDescription
from pydantic import ValidationError

_REPO = Path(__file__).resolve().parents[2]
_AMR = _REPO / "robots" / "openamrobot_v2" / "robot.yaml"


def _raw() -> dict[str, Any]:
    return dict(yaml.safe_load(_AMR.read_text()))


def test_the_amr_declares_a_home_pose_of_arm_and_lift_joints_only() -> None:
    desc = RobotDescription.from_yaml(str(_AMR))
    assert desc.home_pose is not None
    roles = {j.name: j.role for j in desc.joints}
    assert {roles[n] for n in desc.home_pose} <= {"arm", "torso", "unknown"}
    assert not set(desc.home_pose) & set(desc.base_joints or ())


@pytest.mark.parametrize(
    ("home", "match"),
    [
        ({"base_x": 0.0}, "base joint"),
        ({"no_such_joint": 0.0}, "not a joint"),
        ({"lift_joint": 1.0}, "outside its position_limits"),
        ({"lift_joint": float("nan")}, "finite"),
        ({}, "at least one joint"),
        ({"left_gripper": 0.5}, "non-gripper joint"),  # nothing a move home plans
    ],
)
def test_a_home_pose_that_drives_names_nothing_or_leaves_its_range_is_refused(
    home: dict[str, float], match: str
) -> None:
    raw = copy.deepcopy(_raw())
    raw["home_pose"] = home
    with pytest.raises(ValidationError, match=match):
        RobotDescription.model_validate(raw)


def test_a_robot_without_a_home_pose_still_loads() -> None:
    widowx = RobotDescription.from_yaml(str(_REPO / "robots" / "widowx" / "robot.yaml"))
    assert widowx.home_pose is None


def test_the_reasoner_can_ask_a_skill_to_start_from_home() -> None:
    assert ExecuteRskillTool(rskill_id="OpenRAL/x").start_from_home is False
    call = ExecuteRskillTool(rskill_id="OpenRAL/x", start_from_home=True)
    assert call.start_from_home is True
    assert (
        "home pose"
        in ExecuteRskillTool.model_json_schema()["properties"]["start_from_home"]["description"]
    )


def test_the_action_goal_carries_start_from_home() -> None:
    action = (_REPO / "packages" / "msgs" / "action" / "ExecuteRskill.action").read_text()
    goal = action.split("---")[0]
    assert "\nbool start_from_home\n" in goal
