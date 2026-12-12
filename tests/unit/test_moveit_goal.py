"""The one MoveIt rSkill's goal, lowered per robot from its own manifest."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from openral_core.exceptions import ROSConfigError
from openral_core.schemas import RobotDescription
from openral_rskill.moveit_goal import lower_moveit_goal

_ROBOTS = Path(__file__).resolve().parents[2] / "robots"


def _robot(name: str) -> RobotDescription:
    return RobotDescription.from_yaml(str(_ROBOTS / name / "robot.yaml"))


def test_home_plans_the_declared_arms_down_pose_in_the_home_group() -> None:
    amr = _robot("openamrobot_v2")
    builder, goal = lower_moveit_goal({"target": "named_pose", "named_pose": "home"}, amr)
    assert builder == "joint" and goal["request"]["group_name"] == "openral_home"
    assert dict(zip(goal["joint"]["joint_names"], goal["joint"]["positions"], strict=True)) == {
        k: v for k, v in (amr.arms_down_pose or {}).items() if "gripper" not in k
    }


def test_an_end_effector_pose_plans_its_arm_to_its_tip_link() -> None:
    builder, goal = lower_moveit_goal(
        {"target": "pose", "arm": "left_gripper", "pose": {"position": [0.5, 0.2, 0.9]}},
        _robot("openamrobot_v2"),
    )
    assert builder == "pose" and goal["request"]["group_name"] == "left_gripper"
    assert goal["pose"]["link_name"] == "openarm_left_ee_base_link"
    assert goal["pose"]["orientation"] == [0.0, 0.0, 0.0, 1.0]  # rpy (0, 0, 0)
    # A one-arm robot needs no `arm`.
    _, panda = lower_moveit_goal(
        {
            "target": "pose",
            "pose": {"position": [0.4, 0.0, 0.4], "orientation_rpy": [3.14159, 0, 0]},
        },
        _robot("franka_panda"),
    )
    assert panda["request"]["group_name"] == "panda_hand"


def test_a_camera_looks_at_a_point_or_along_a_direction() -> None:
    r1 = _robot("r1pro")
    builder, goal = lower_moveit_goal(
        {"target": "look_at", "camera": "head", "look_at": {"direction": [1, 0, -0.5]}}, r1
    )
    assert builder == "look_at" and goal["request"]["group_name"] == "head"
    assert goal["look_at"] == {
        "camera": "head",
        "frame_id": r1.base_frame,
        "direction": [1.0, 0.0, -0.5],
    }


@pytest.mark.parametrize(
    ("goal", "match"),
    [
        ({"target": "fly"}, "'target' must be one of"),
        ({"target": "named_pose", "named_pose": "dance"}, "unknown"),
        ({"target": "pose", "pose": {"position": [0, 0, 0]}}, "name one as 'arm'"),
        ({"target": "pose", "arm": "tail", "pose": {"position": [0, 0, 0]}}, "is not one of"),
        ({"target": "look_at", "camera": "nose", "look_at": {"direction": [1, 0, 0]}}, "camera"),
        ({"target": "joints", "joints": {"wing": 1.0}}, "has no joints"),
        ([], "must be a JSON object"),  # goal_params_json "[]"
    ],
)
def test_a_goal_the_robot_cannot_mean_is_refused(goal: Any, match: str) -> None:
    with pytest.raises(ROSConfigError, match=match):
        lower_moveit_goal(goal, _robot("openamrobot_v2"))


def test_a_joint_goal_without_an_arm_plans_in_the_all_joints_group() -> None:
    amr = _robot("openamrobot_v2")
    # Both arms of a robot with a home pose: the home group covers them.
    _, goal = lower_moveit_goal(
        {"target": "joints", "joints": {"left_joint4": 1.2, "right_joint4": 1.2}}, amr
    )
    assert goal["request"]["group_name"] == "openral_home"
    # Both arms of one without (a policy's starting pose): every planned joint's group.
    _, goal = lower_moveit_goal(
        {"target": "joints", "joints": {"left_joint1": 0.2, "right_joint1": -0.2}},
        _robot("rizon_dual"),
    )
    assert goal["request"]["group_name"] == "openral_all"
    with pytest.raises(ROSConfigError, match="base or gripper joints"):
        lower_moveit_goal({"target": "joints", "joints": {"base_yaw": 0.1}}, amr)


def test_the_runners_moveit_skill_ids_resolve_by_name_in_tree() -> None:
    """The runner resolves skill ids by manifest name under its search paths, never as a
    path (relative to whatever directory it runs in): its move-home default must be a
    name the in-tree index finds (q5090 h13: a path default was looked up on the Hub)."""
    import re as _re

    from openral_rskill.loader import manifest_paths_by_name

    runner = (
        _ROBOTS.parent / "packages/openral_rskill_ros/openral_rskill_ros/rskill_runner_node.py"
    ).read_text(encoding="utf-8")
    match = _re.search(r'declare_parameter\("home_skill_id", "([^"]+)"\)', runner)
    assert match is not None
    index = manifest_paths_by_name([_ROBOTS.parent / "rskills"])
    assert match.group(1) in index, f"{match.group(1)!r} is not an in-tree manifest name"
    assert index[match.group(1)].parent.name == "rskill-moveit"


def test_allow_hand_contacts_lets_only_the_hand_touch_the_carrier() -> None:
    from openral_core import sim_scene_description

    tote = {
        "prim": "Tote",
        "link": "lift_carriage_link",
        "collision": [
            {
                "shape": {"shape": "box", "half_extents_m": [0.12, 0.18, 0.005]},
                "origin_xyz_rpy": [0.37, 0.0, -0.42, 0.0, 0.0, 0.0],
            }
        ],
    }
    amr = sim_scene_description(_robot("openamrobot_v2"), {"link_attachments": [tote]})
    home = {"target": "named_pose", "named_pose": "home"}
    _, plain = lower_moveit_goal(home, amr)
    assert "planning_scene_diff" not in plain.get("planning_options", {})
    _, goal = lower_moveit_goal({**home, "allow_hand_contacts": True}, amr)
    acm = goal["planning_options"]["planning_scene_diff"]["allowed_collision_matrix"]
    names = acm["entry_names"]

    def allowed(a: str, b: str) -> bool:
        return bool(acm["entry_values"][names.index(a)]["enabled"][names.index(b)])

    # The hand links (the kernel's relaxable mask) may touch the carrier; no arm link may.
    assert allowed("Tote", "openarm_left_ee_link1") and allowed("openarm_left_ee_link1", "Tote")
    assert allowed("Tote", "openarm_left_ee_base_link")
    assert "openarm_left_link5" not in names or not allowed("Tote", "openarm_left_link5")
    assert allowed("Tote", "lift_carriage_link")  # rigid
    # The clearance is waived, never the collision: the hand is checked against the tote's
    # exact shapes (v21B: with the pair simply allowed, the plan went through the tote wall
    # and the kernel's brake held the arm).
    assert not allowed("Tote_exact", "openarm_left_ee_link1")
    assert allowed("Tote_exact", "lift_carriage_link") and allowed("Tote_exact", "Tote")
    assert acm["default_entry_names"] == ["Tote_exact"] and acm["default_entry_values"] == [True]
    # The rest of the model's matrix is kept: MoveIt replaces the whole matrix with a diff's.
    for a, b in amr.allowed_collision_pairs:
        assert a == b or allowed(a, b)
    # Review of #792: the caller's own scene diff (its world objects) is kept; a caller's
    # matrix cannot be merged with this one and is refused, never dropped.
    world = {"collision_objects": [{"id": "bin"}]}
    _, kept = lower_moveit_goal(
        {
            **home,
            "allow_hand_contacts": True,
            "planning_options": {"planning_scene_diff": {"is_diff": True, "world": world}},
        },
        amr,
    )
    assert kept["planning_options"]["planning_scene_diff"]["world"] == world
    with pytest.raises(ROSConfigError, match="allowed collision"):
        lower_moveit_goal(
            {
                **home,
                "allow_hand_contacts": True,
                "planning_options": {"planning_scene_diff": {"allowed_collision_matrix": {}}},
            },
            amr,
        )


def test_hand_contact_diff_keeps_twin_defaults_and_rigid_hand_mounts() -> None:
    """Review of #792: every carrier's twin keeps its SRDF default with no hand links, and a
    carrier the scene mounts on a hand (an allowed pair) is never checked on the twin."""
    from types import SimpleNamespace

    from openral_rskill.moveit_goal import hand_contact_scene_diff

    carrier = [SimpleNamespace(name="Tote_carrier_joint", child_link="Tote")]
    bare: Any = SimpleNamespace(
        fixed_attachments=carrier, allowed_collision_pairs=[], hand_links=lambda: ()
    )
    acm = hand_contact_scene_diff(bare)["allowed_collision_matrix"]
    assert acm["default_entry_names"] == ["Tote_exact"] and acm["default_entry_values"] == [True]
    mounted: Any = SimpleNamespace(
        fixed_attachments=carrier,
        allowed_collision_pairs=[("Tote", "finger")],
        hand_links=lambda: ("finger", "wrist"),
    )
    acm = hand_contact_scene_diff(mounted)["allowed_collision_matrix"]
    names = acm["entry_names"]

    def allowed(a: str, b: str) -> bool:
        return bool(acm["entry_values"][names.index(a)]["enabled"][names.index(b)])

    assert allowed("Tote_exact", "finger")  # rigid mount: stays exempt
    assert not allowed("Tote_exact", "wrist")  # a free hand link: checked on the exact shapes
