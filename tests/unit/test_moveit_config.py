"""MoveIt's robot model generated from a manifest agrees with the safety kernel's (OpenAMRobot)."""

from __future__ import annotations

import math
import re
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import pytest
from openral_core.exceptions import ROSConfigError
from openral_core.moveit_config import (
    MOVEIT_HOME_GROUP,
    home_group_joints,
    moveit_joint_limits,
    moveit_source_urdf,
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


def test_an_unbounded_manifest_joint_stays_continuous(
    amr: tuple[RobotDescription, str], tmp_path: Path
) -> None:
    desc, urdf = amr
    arm = next(
        j for j in desc.joints if j.role not in ("base", "gripper", "torso") and j.position_limits
    )
    joints = [
        j.model_copy(update={"position_limits": (float("-inf"), float("inf"))})
        if j.name == arm.name
        else j
        for j in desc.joints
    ]
    out = ET.fromstring(moveit_urdf(desc.model_copy(update={"joints": joints}), urdf, tmp_path))
    el = out.find(f"joint[@name='{arm.name}']")
    assert el is not None
    assert el.get("type") == "continuous"
    limit = el.find("limit")
    assert limit is None or not {"lower", "upper"} & set(limit.attrib)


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


def test_without_a_arms_down_pose_the_arms_and_cameras_still_plan(
    amr: tuple[RobotDescription, str],
) -> None:
    desc, urdf = amr
    srdf = ET.fromstring(moveit_srdf(desc.model_copy(update={"arms_down_pose": None}), urdf))
    names = [g.get("name") for g in srdf.findall("group")]
    assert MOVEIT_HOME_GROUP not in names
    assert {"left_gripper", "right_gripper"} <= set(names)


def test_a_robot_with_nothing_to_plan_is_refused(amr: tuple[RobotDescription, str]) -> None:
    desc, urdf = amr
    bare = desc.model_copy(update={"arms_down_pose": None, "end_effectors": [], "sensors": []})
    with pytest.raises(ROSConfigError, match="nothing for MoveIt to plan"):
        moveit_srdf(bare, urdf)


# ── Every shipped robot ──────────────────────────────────────────────────────

_ROBOTS = Path(__file__).resolve().parents[2] / "robots"

#: Robots with no MoveIt model, and the evidence: the substring their generation fails with.
#: A robot that starts generating (or fails differently) fails its test until it moves out.
EXPECTED_NO_MODEL: dict[str, str] = {
    # 2-D pseudo-robot, not a manipulator: no URDF or MJCF, no kinematic tree.
    "pusht_2d": "no URDF or MJCF",
    # Fourier GR-1: discontinued, so not modelled. Its manifest uses robosuite names its
    # Wiki-GRx URDF does not have.
    "gr1": "matches no URDF joint",
}


def _all_robots() -> list[str]:
    return sorted(d.name for d in _ROBOTS.iterdir() if (d / "robot.yaml").is_file())


def _generate(name: str, mesh_dir: Path) -> tuple[RobotDescription, str, str]:
    """``(desc, urdf, srdf)`` for robot ``name`` (``moveit_source_urdf``: URDF, else MJCF)."""
    from openral_core.assets import AssetRefError

    desc = RobotDescription.from_yaml(str(_ROBOTS / name / "robot.yaml"))
    try:
        source = moveit_source_urdf(desc, _ROBOTS / name)
    except (AssetRefError, OSError) as exc:  # a fetched description not cached offline
        pytest.skip(f"{name}: description not resolvable here: {exc}")
    urdf = moveit_urdf(desc, source, mesh_dir)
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


def _attr(el: ET.Element, child: str, key: str, default: str) -> str:
    """``el``'s ``<child key=...>``, else ``default``."""
    node = el.find(child)
    return default if node is None else str(node.get(key, default))


def _fk(urdf_text: str, tip: str, q: dict[str, float]) -> Any:
    """Forward kinematics of ``tip`` from a URDF's joint origins and axes (revolute only)."""
    import numpy as np
    from openral_core.moveit_config import _axis_rotation, _rpy_matrix

    joints = [j for j in ET.fromstring(urdf_text).iter("joint") if j.find("child") is not None]
    by_child = {_attr(j, "child", "link", ""): j for j in joints}
    chain = []
    link = tip
    while link in by_child:
        chain.append(by_child[link])
        link = _attr(by_child[link], "parent", "link", "")
    t = np.eye(4)
    for j in reversed(chain):
        step = np.eye(4)
        step[:3, :3] = _rpy_matrix(*(float(v) for v in _attr(j, "origin", "rpy", "0 0 0").split()))
        step[:3, 3] = [float(v) for v in _attr(j, "origin", "xyz", "0 0 0").split()]
        t = t @ step
        name = str(j.get("name", ""))
        if j.get("type") in ("revolute", "continuous") and name in q:
            axis = [float(v) for v in _attr(j, "axis", "xyz", "1 0 0").split()]
            rot = np.eye(4)
            rot[:3, :3] = _axis_rotation(axis, q[name])
            t = t @ rot
    return t


def test_a_calibration_offset_folds_into_the_model_exactly() -> None:
    """so101's bench_laptop unit reads wrist_roll a quarter turn from the URDF's zero
    (urdf = value + pi/2): the model plans reported values with the URDF's kinematics."""
    import numpy as np
    from openral_core.assets import resolve_asset
    from openral_core.schemas import unit_gripper_curves

    yaml_path = str(_ROBOTS / "so101_follower" / "robot.yaml")
    desc = unit_gripper_curves(RobotDescription.from_yaml(yaml_path), yaml_path, "bench_laptop")
    assert desc.assets.urdf is not None
    urdf_path = resolve_asset(desc.assets.urdf.ref, "urdf", manifest_dir=_ROBOTS / "so101_follower")
    assert urdf_path is not None
    vendor = urdf_path.read_text(encoding="utf-8")
    model = moveit_urdf(desc, vendor)
    roll = next(j for j in desc.joints if j.name == "wrist_roll")
    assert roll.urdf_curve is not None
    vendor_roll = next(  # the vendor's name for the joint that moves wrist_roll's link
        str(j.get("name"))
        for j in ET.fromstring(vendor).iter("joint")
        if _attr(j, "child", "link", "") == roll.child_link
    )
    tip = "gripper"
    assert roll.position_limits is not None
    for value in (-1.0, 0.0, 0.7, *roll.position_limits):  # the limits too: no clamp region
        reported = {"wrist_roll": value}
        calibrated = {vendor_roll: value + math.pi / 2}
        np.testing.assert_allclose(
            _fk(model, tip, reported),
            _fk(vendor, tip, calibrated),
            atol=1e-7,  # exact up to the URDF's 9-digit numbers
        )


def test_a_calibration_curve_short_of_the_joint_limits_is_refused() -> None:
    """urdf_value clamps outside the curve and a folded offset cannot: with curve
    (0, 0)-(1, 1) and limits [-1, 2], a target of 2 would plan to URDF 2, not urdf_value's 1."""
    from types import SimpleNamespace

    from openral_core.moveit_config import _curve_offset

    short = SimpleNamespace(
        name="j", role="arm", urdf_curve=((0.0, 0.0), (1.0, 1.0)), position_limits=(-1.0, 2.0)
    )
    with pytest.raises(ROSConfigError, match="not its position_limits"):
        _curve_offset(short)  # type: ignore[arg-type]
    covering = SimpleNamespace(**{**vars(short), "urdf_curve": ((-1.0, -1.0), (2.0, 2.0))})
    assert _curve_offset(covering) == (1, 0.0)  # type: ignore[arg-type]


def test_a_gripper_reported_as_a_fraction_poses_its_urdf_jaw_in_radians() -> None:
    """DROID's Robotiq reports finger_joint as an open fraction (0.0 closed = 0.7854 rad):
    MoveIt reads the fraction on an input joint the URDF finger_joint mimics."""
    from openral_core.assets import resolve_asset

    root = _ROBOTS / "droid_franka_robotiq"
    desc = RobotDescription.from_yaml(str(root / "robot.yaml"))
    assert desc.assets.urdf is not None
    urdf_path = resolve_asset(desc.assets.urdf.ref, "urdf", manifest_dir=root)
    assert urdf_path is not None
    model = ET.fromstring(moveit_urdf(desc, urdf_path.read_text(encoding="utf-8")))
    joints = {str(j.get("name")): j for j in model.iter("joint")}
    finger = joints["finger_joint__urdf"].find("mimic")
    assert finger is not None
    assert finger.get("joint") == "finger_joint"
    assert float(finger.get("offset", "0")) == pytest.approx(0.7853982)
    assert float(finger.get("multiplier", "1")) == pytest.approx(-0.7853982)
    # Every other mimic follows the input joint, not the renamed URDF joint.
    assert not [j for j in model.iter("mimic") if j.get("joint") == "finger_joint__urdf"]


def _mimic_of(model: ET.Element, joint: str) -> tuple[str, float, float]:
    el = next(j for j in model.iter("joint") if j.get("name") == joint)
    mimic = el.find("mimic")
    assert mimic is not None, joint
    return (
        str(mimic.get("joint")),
        float(mimic.get("multiplier", "1")),
        float(mimic.get("offset", "0")),
    )


def test_a_driven_gripper_the_urdf_couples_as_a_follower_leads_both_fingers() -> None:
    """MakerMods Metal reports its gripper through joint8, which the URDF couples to joint7
    (`mimic joint7 x -1`). Undriven joint7 was frozen and the opening moved no finger: at a
    reported 0.5 the kernel has the fingers at +0.025 / -0.025 m, and so must MoveIt."""
    from openral_core.moveit_config import moveit_source_urdf

    root = _ROBOTS / "makermods_metal"
    desc = RobotDescription.from_yaml(str(root / "robot.yaml"))
    model = ET.fromstring(moveit_urdf(desc, moveit_source_urdf(desc, root)))
    for finger, expected in (("gripper__urdf", 0.025), ("joint7", -0.025)):
        leader, mult, off = _mimic_of(model, finger)
        assert leader == "gripper"
        assert mult * 0.5 + off == pytest.approx(expected)


def test_the_followers_of_a_calibrated_joint_read_its_calibrated_value() -> None:
    """A joint whose urdf_curve is an offset (urdf = v + 0.5) folds it into its origin; its
    1:1 URDF follower must still read the calibrated 0.5 at a reported 0, not 0."""
    from types import SimpleNamespace

    from openral_core.schemas import CapsuleShape, LinkCollisionGeometry

    urdf = """<robot name="r"><link name="base"/><link name="a"/><link name="b"/>
      <joint name="j" type="revolute"><parent link="base"/><child link="a"/>
        <axis xyz="0 0 1"/><limit lower="-3" upper="3" velocity="1" effort="1"/></joint>
      <joint name="f" type="revolute"><parent link="base"/><child link="b"/>
        <axis xyz="0 0 1"/><limit lower="-3" upper="3" velocity="1" effort="1"/>
        <mimic joint="j" multiplier="1"/></joint></robot>"""
    j = SimpleNamespace(
        name="j",
        role="arm",
        parent_link="base",
        child_link="a",
        sim_joint_name=None,
        position_limits=(-1.0, 1.0),
        urdf_curve=((-1.0, -0.5), (1.0, 1.5)),
        velocity_limit=1.0,
        effort_limit=1.0,
    )
    desc = SimpleNamespace(
        name="r",
        base_joints=None,
        joints=[j],
        mimic_joints=[],
        collision_geometry=[
            LinkCollisionGeometry(link_name="a", shape=CapsuleShape(radius_m=0.01, length_m=0.1))
        ],
    )
    model = ET.fromstring(moveit_urdf(desc, urdf))  # type: ignore[arg-type]
    leader, mult, off = _mimic_of(model, "f")
    assert leader == "j"
    assert mult * 0.0 + off == pytest.approx(0.5)
