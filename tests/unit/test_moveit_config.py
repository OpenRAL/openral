"""MoveIt's robot model generated from a manifest agrees with the safety kernel's (OpenAMRobot)."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

import pytest
from openral_core.exceptions import ROSConfigError
from openral_core.moveit_config import (
    MOVEIT_HOME_GROUP,
    home_group_joints,
    moveit_joint_limits,
    moveit_srdf,
    moveit_urdf,
)
from openral_core.schemas import RobotDescription

_ROBOT = Path(__file__).resolve().parents[2] / "robots" / "openamrobot_v2"


@pytest.fixture(scope="module")
def amr() -> tuple[RobotDescription, str]:
    desc = RobotDescription.from_yaml(str(_ROBOT / "robot.yaml"))
    return desc, (_ROBOT / "openamrobot_v2.urdf").read_text(encoding="utf-8")


def test_moveit_speaks_manifest_joint_names_with_the_kernels_shapes(
    amr: tuple[RobotDescription, str], tmp_path: Path
) -> None:
    desc, urdf = amr
    out = ET.fromstring(moveit_urdf(desc, urdf, tmp_path))
    movable = {j.get("name") for j in out.iter("joint") if j.get("type") != "fixed"}
    # Every manifest joint the URDF carries, by its manifest name (the base is not a URDF DOF).
    assert {j.name for j in desc.joints} - set(desc.base_joints or ()) <= movable
    assert "openarm_left_joint1" not in movable
    assert {m.get("joint") for m in out.iter("mimic")} == {"left_gripper", "right_gripper"}
    # Only the kernel's geometry collides; its tight-hull boxes are their hulls.
    assert not list(out.iter("visual"))
    assert sum(1 for _ in out.iter("collision")) >= len(desc.collision_geometry)
    meshes = [m.get("filename", "") for m in out.iter("mesh")]
    hulls = [
        g for g in desc.collision_geometry if g.tight_geometry and g.tight_geometry.hull_vertices_m
    ]
    assert len(meshes) == len(hulls) > 0
    assert all(Path(m.removeprefix("file://")).is_file() for m in meshes)


def test_the_home_group_and_self_exemptions_are_the_manifests(
    amr: tuple[RobotDescription, str],
) -> None:
    desc, urdf = amr
    srdf = ET.fromstring(moveit_srdf(desc, urdf))
    group = srdf.find("group")
    assert group is not None and group.get("name") == MOVEIT_HOME_GROUP
    assert [j.get("name") for j in group.iter("joint")] == home_group_joints(desc)
    assert "left_gripper" not in home_group_joints(desc)
    pairs = {(d.get("link1"), d.get("link2")) for d in srdf.iter("disable_collisions")}
    assert pairs == {tuple(p) for p in desc.allowed_collision_pairs}
    limits = moveit_joint_limits(desc)
    assert set(limits) <= set(home_group_joints(desc))
    assert all(v["max_acceleration"] > 0 for v in limits.values())


def test_without_a_home_pose_the_arms_and_cameras_still_plan(
    amr: tuple[RobotDescription, str],
) -> None:
    desc, urdf = amr
    srdf = ET.fromstring(moveit_srdf(desc.model_copy(update={"home_pose": None}), urdf))
    names = [g.get("name") for g in srdf.findall("group")]
    assert MOVEIT_HOME_GROUP not in names
    assert {"left_gripper", "right_gripper"} <= set(names)


def test_a_robot_with_nothing_to_plan_is_refused(amr: tuple[RobotDescription, str]) -> None:
    desc, urdf = amr
    bare = desc.model_copy(update={"home_pose": None, "end_effectors": [], "sensors": []})
    with pytest.raises(ROSConfigError, match="nothing for MoveIt to plan"):
        moveit_srdf(bare, urdf)
