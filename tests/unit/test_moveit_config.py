"""MoveIt's robot model generated from a manifest agrees with the safety kernel's (OpenAMRobot)."""

from __future__ import annotations

import re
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
    # MoveIt plans inside the kernel's position limits, not the vendor URDF's.
    for j in desc.joints:
        el = out.find(f"joint[@name='{j.name}']/limit")
        if el is not None and j.position_limits is not None and j.role != "gripper":
            assert (float(el.get("lower", "nan")), float(el.get("upper", "nan"))) == pytest.approx(
                j.position_limits
            )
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
    assert set(home_group_joints(desc)) <= set(limits)
    assert not set(desc.base_joints or ()) & set(limits)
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


# ── Every shipped robot ──────────────────────────────────────────────────────

_ROBOTS = Path(__file__).resolve().parents[2] / "robots"

#: Robots with no MoveIt model, and the evidence: the substring their generation fails with.
#: A robot that starts generating (or fails differently) fails its test until it moves out.
EXPECTED_NO_MODEL: dict[str, str] = {
    # No assets.urdf: nothing to build a kinematic model from.
    "aloha_bimanual": "no URDF",
    "anvil_openarm_v2": "no URDF",
    "google_robot": "no URDF",
    "pusht_2d": "no URDF",
    "sawyer": "no URDF",
    "widowx": "no URDF",
    # The end effector declares no parent_link, no manifest joint is named after it and
    # the gripper's fingers are vendor `fixed` joints, not manifest joints.
    "galaxea_a1": "declare its end_effectors[].parent_link",
    # The manifest's joints and links are robosuite MJCF names (`waist_yaw`, parent
    # `world`); the Wiki-GRx URDF names them `waist_yaw_joint` under `base_link`.
    "gr1": "manifest joint 'waist_yaw' matches no URDF joint",
    # No home_pose, no end_effectors, no camera: no group to plan.
    "h1": "nothing for MoveIt to plan",
    "h2": "nothing for MoveIt to plan",
}


def _all_robots() -> list[str]:
    return sorted(d.name for d in _ROBOTS.iterdir() if (d / "robot.yaml").is_file())


def _generate(name: str, mesh_dir: Path) -> tuple[RobotDescription, str, str]:
    """``(desc, urdf, srdf)`` for robot ``name``; ``ROSConfigError("no URDF")`` without one."""
    from openral_core.assets import AssetRefError, resolve_asset

    desc = RobotDescription.from_yaml(str(_ROBOTS / name / "robot.yaml"))
    if desc.assets is None or desc.assets.urdf is None:
        raise ROSConfigError(f"{name}: no URDF in the manifest")
    try:
        path = resolve_asset(desc.assets.urdf.ref, "urdf", manifest_dir=_ROBOTS / name)
    except (AssetRefError, OSError) as exc:  # a fetched description not cached offline
        pytest.skip(f"{name}: URDF {desc.assets.urdf.ref!r} not resolvable here: {exc}")
    assert path is not None
    urdf = moveit_urdf(desc, path.read_text(encoding="utf-8"), mesh_dir)
    return desc, urdf, moveit_srdf(desc, urdf)


def test_the_expected_no_model_list_names_real_robots() -> None:
    assert set(EXPECTED_NO_MODEL) <= set(_all_robots())


@pytest.mark.parametrize("name", [r for r in _all_robots() if r not in EXPECTED_NO_MODEL])
def test_every_robot_gets_a_moveit_model_its_groups_can_plan(name: str, tmp_path: Path) -> None:
    from openral_core.urdf_joints import parse_urdf_joints

    _desc, urdf, srdf = _generate(name, tmp_path)
    links = {el.attrib["name"] for el in ET.fromstring(urdf).findall("link")}
    joints = parse_urdf_joints(urdf)
    movable = {n for n, j in joints.items() if j.joint_type not in ("fixed", "floating")}
    by_child = {j.child: j for j in joints.values()}
    groups = ET.fromstring(srdf).findall("group")
    assert groups
    for group in groups:
        for j in group.iter("joint"):
            assert j.get("name") in joints, (group.get("name"), j.get("name"))
        for chain in group.iter("chain"):
            base, tip = chain.get("base_link"), chain.get("tip_link")
            assert base in links and tip in links, (group.get("name"), base, tip)
            walked, link = [], tip
            while link != base:
                assert link in by_child, f"{group.get('name')}: {tip} is not below {base}"
                walked.append(by_child[link].name)
                link = by_child[link].parent
            assert set(walked) & movable, f"{group.get('name')}: no movable joint {base}->{tip}"
    for pair in ET.fromstring(srdf).iter("disable_collisions"):
        assert {pair.get("link1"), pair.get("link2")} <= links, pair.attrib


@pytest.mark.parametrize("name", sorted(EXPECTED_NO_MODEL))
def test_robots_without_a_model_fail_for_the_listed_reason(name: str, tmp_path: Path) -> None:
    with pytest.raises(ROSConfigError, match=re.escape(EXPECTED_NO_MODEL[name])):
        _generate(name, tmp_path)
