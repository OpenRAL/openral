"""``RobotDescription`` arm poses and the reasoner's ``start_from_home``, on a real manifest."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml
from openral_core.schemas import ExecuteRskillTool, RobotDescription
from pydantic import ValidationError

_REPO = Path(__file__).resolve().parents[2]
_AMR = _REPO / "robots" / "openamrobot_v2" / "robot.yaml"


def _raw() -> dict[str, Any]:
    return dict(yaml.safe_load(_AMR.read_text()))


def test_the_amr_declares_an_arms_down_pose_of_arm_and_lift_joints_only() -> None:
    desc = RobotDescription.from_yaml(str(_AMR))
    assert desc.arms_down_pose is not None
    roles = {j.name: j.role for j in desc.joints}
    assert {roles[n] for n in desc.arms_down_pose} <= {"arm", "torso", "unknown"}
    assert not set(desc.arms_down_pose) & set(desc.base_joints or ())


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
def test_an_arms_down_pose_that_drives_names_nothing_or_leaves_its_range_is_refused(
    home: dict[str, float], match: str
) -> None:
    raw = copy.deepcopy(_raw())
    raw["arms_down_pose"] = home
    with pytest.raises(ValidationError, match=match):
        RobotDescription.model_validate(raw)


def test_a_robot_without_an_arms_down_pose_still_loads() -> None:
    widowx = RobotDescription.from_yaml(str(_REPO / "robots" / "widowx" / "robot.yaml"))
    assert widowx.arms_down_pose is None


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


def test_arms_home_pose_is_validated_and_apart_from_arms_down() -> None:
    """The trained home is a second pose: same rules, hands well away from arms down."""
    from openral_core.kinematics import hand_positions

    desc = RobotDescription.from_yaml(str(_AMR))
    assert desc.arms_home_pose and desc.arms_down_pose
    down = {j.name: 0.0 for j in desc.joints} | desc.arms_down_pose
    at_down = hand_positions(desc, down)
    at_home = hand_positions(desc, down | desc.arms_home_pose)
    assert len(at_down) == 2  # one mount per hand
    assert all(float(np.linalg.norm(at_home[k] - at_down[k])) > 0.05 for k in at_down)
    with pytest.raises(ValidationError, match="arms_home_pose names 'nope'"):
        RobotDescription.model_validate(_raw() | {"arms_home_pose": {"nope": 0.0}})


def test_a_turned_wrist_is_not_home() -> None:
    """Openarm's joints 6 and 7 share link7's origin: only the fingers show the turn."""
    from openral_core.kinematics import hand_positions

    d = RobotDescription.from_yaml(str(_REPO / "robots" / "openarm" / "robot.yaml"))
    zero = {j.name: 0.0 for j in d.joints}
    turned = {**zero, "left_joint7": 1.0}
    gap = np.linalg.norm(
        hand_positions(d, zero)["openarm_left_link7"]
        - hand_positions(d, turned)["openarm_left_link7"]
    )
    assert gap > 0.05


def test_the_retired_home_pose_key_is_refused_not_dropped() -> None:
    from openral_core.exceptions import ROSConfigError

    raw = _raw()
    raw["home_pose"] = raw.pop("arms_down_pose")
    with pytest.raises((ROSConfigError, ValidationError), match="arms_down_pose"):
        RobotDescription.model_validate(raw)


def test_a_robot_without_a_gripper_is_judged_at_its_chain_tips() -> None:
    from openral_core.kinematics import hand_positions

    d = RobotDescription.from_yaml(str(_REPO / "robots" / "ur5e" / "robot.yaml"))
    assert not [j for j in d.joints if j.role == "gripper"]
    zero = {j.name: 0.0 for j in d.joints}
    tips = hand_positions(d, zero)
    assert tips, "no hand and no tip: arms_at_home could never pass"
    moved = hand_positions(d, {**zero, d.joints[1].name: 0.5})
    assert max(np.linalg.norm(moved[k] - tips[k]) for k in tips) > 0.05


def test_an_open_jaw_is_not_a_moved_hand() -> None:
    """A prismatic finger's origin slides with the jaw: it must not count as the hand moving."""
    from openral_core.kinematics import hand_positions

    for robot in ("franka_panda", "aloha_bimanual", "sawyer"):
        d = RobotDescription.from_yaml(str(_REPO / "robots" / robot / "robot.yaml"))
        closed = {j.name: 0.0 for j in d.joints}
        opened = {
            **closed,
            **{
                j.name: j.position_limits[1]
                for j in d.joints
                if j.role == "gripper" and j.position_limits is not None
            },
        }
        a, b = hand_positions(d, closed), hand_positions(d, opened)
        assert max(float(np.linalg.norm(a[k] - b[k])) for k in a) < 1e-9, robot


def test_a_link_cycle_is_refused_not_walked_forever() -> None:
    """Two links naming each other as parents: the walk to the root raises, it does not hang."""
    from openral_core.exceptions import ROSConfigError
    from openral_core.kinematics import hand_positions

    d = RobotDescription.from_yaml(str(_REPO / "robots" / "franka_panda" / "robot.yaml"))
    first = d.joints[0]
    loop = first.model_copy(
        update={"name": "loop", "parent_link": first.child_link, "child_link": first.parent_link}
    )
    cyclic = d.model_copy(update={"fixed_attachments": [*d.fixed_attachments, loop]})
    with pytest.raises(ROSConfigError, match="link cycle"):
        hand_positions(cyclic, {j.name: 0.0 for j in d.joints})
