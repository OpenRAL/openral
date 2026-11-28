"""MoveIt's robot model for any OpenRAL robot, generated from its manifest.

``move_group`` plans the arms' moves the stack does not hand to a learned policy (the
move home). It must agree with the safety kernel, which checks every waypoint it plans,
so its model is built from the same facts the kernel uses, not from a hand-kept MoveIt
package per robot:

- the robot's URDF for the kinematic tree, with every joint renamed to its manifest name
  (``match_urdf_joint``), so MoveIt reads ``/joint_states`` and plans in the names the
  HAL and the runner use;
- the kernel's own ``collision_geometry`` as the only collision shapes, and
  ``allowed_collision_pairs`` as the only self-collision exemptions;
- one planning group, ``openral_home``: the joints ``home_pose`` names, grippers excluded.

No files: the launch passes both strings as ``robot_description`` and
``robot_description_semantic``.
"""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from openral_core.exceptions import ROSConfigError
from openral_core.urdf_joints import match_urdf_joint, parse_urdf_joints

if TYPE_CHECKING:
    from openral_core.schemas import LinkCollisionGeometry, RobotDescription

#: The planning group a move home plans in.
MOVEIT_HOME_GROUP = "openral_home"

# URDF elements MoveIt does not need, whose joint references the renaming would leave
# dangling (transmissions, ros2_control, Gazebo plugins), and the visual meshes, which
# move_group never loads and whose package:// paths need not resolve here.
_DROPPED_TAGS = ("transmission", "ros2_control", "gazebo")


def home_group_joints(desc: RobotDescription) -> list[str]:
    """The joints a move home plans: those ``home_pose`` names, grippers excluded.

    In manifest order. Empty when the robot declares no home pose.
    """
    home = desc.home_pose or {}
    return [j.name for j in desc.joints if j.name in home and j.role != "gripper"]


#: Seconds a planned joint takes to reach its velocity limit. MoveIt's time parameterization
#: needs an acceleration limit and manifests carry none (``JointSpec.velocity_limit`` only).
#: *Calibration point*, not robot data: the kernel bounds every replayed waypoint anyway.
ACCEL_RAMP_S = 0.5


def moveit_joint_limits(desc: RobotDescription) -> dict[str, dict[str, float | bool]]:
    """``robot_description_planning.joint_limits`` for the home group's joints.

    Velocity from ``JointSpec.velocity_limit``; acceleration that velocity over
    ``ACCEL_RAMP_S``. A joint with no velocity limit gets none (MoveIt then uses the URDF's).

    Example:
        >>> from types import SimpleNamespace as NS
        >>> desc = NS(home_pose={"j1": 0.0}, joints=[NS(name="j1", role="arm", velocity_limit=2.0)])
        >>> moveit_joint_limits(desc)["j1"]["max_acceleration"]
        4.0
    """
    group = set(home_group_joints(desc))
    limits: dict[str, dict[str, float | bool]] = {}
    for j in desc.joints:
        if j.name in group and j.velocity_limit:
            v = float(j.velocity_limit)
            limits[j.name] = {
                "has_velocity_limits": True,
                "max_velocity": v,
                "has_acceleration_limits": True,
                "max_acceleration": v / ACCEL_RAMP_S,
            }
    return limits


def _num(v: float) -> str:
    return f"{v:.9g}"


def _rpy_matrix(roll: float, pitch: float, yaw: float) -> list[list[float]]:
    """URDF's fixed-axis rpy: ``Rz(yaw) @ Ry(pitch) @ Rx(roll)``."""
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    return [
        [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
        [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
        [-sp, cp * sr, cp * cr],
    ]


def _collision(link: ET.Element, xyz: tuple[float, ...], rpy: tuple[float, ...]) -> ET.Element:
    col = ET.SubElement(link, "collision")
    ET.SubElement(col, "origin", xyz=" ".join(map(_num, xyz)), rpy=" ".join(map(_num, rpy)))
    return ET.SubElement(col, "geometry")


def _write_hull_stl(vertices: tuple[tuple[float, float, float], ...], path: Path) -> None:
    """Write ``conv(vertices)`` as an ASCII STL (qhull's facets; MoveIt needs a mesh file)."""
    # Lazy: only a robot with tight hulls needs scipy (the safety lowering uses it too).
    from scipy.spatial import ConvexHull  # noqa: PLC0415

    points = np.asarray(vertices, dtype=np.float64)
    lines = ["solid hull"]
    for tri in ConvexHull(points).simplices:
        lines.append("facet normal 0 0 0\nouter loop")
        lines.extend(f"vertex {_num(p[0])} {_num(p[1])} {_num(p[2])}" for p in points[tri])
        lines.append("endloop\nendfacet")
    lines.append("endsolid hull")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _add_primitive(
    link: ET.Element, g: LinkCollisionGeometry, mesh_dir: Path | None, index: int
) -> None:
    """Append ``g`` to ``link`` as URDF collisions; a capsule is a cylinder and two spheres.

    A box with ``tight_geometry`` hull vertices is that convex hull (a mesh in ``mesh_dir``),
    as the kernel resolves it; without ``mesh_dir`` it stays the box.
    """
    x, y, z, roll, pitch, yaw = g.origin_xyz_rpy
    shape = g.shape
    hull = g.tight_geometry.hull_vertices_m if g.tight_geometry is not None else ()
    if shape.shape == "box" and hull and mesh_dir is not None:
        path = mesh_dir / f"{g.link_name}_{index}.stl"
        _write_hull_stl(hull, path)
        geometry = _collision(link, (x, y, z), (roll, pitch, yaw))
        ET.SubElement(geometry, "mesh", filename=path.resolve().as_uri())
    elif shape.shape == "sphere":
        ET.SubElement(_collision(link, (x, y, z), (0, 0, 0)), "sphere", radius=_num(shape.radius_m))
    elif shape.shape == "box":
        size = " ".join(_num(2.0 * h) for h in shape.half_extents_m)
        ET.SubElement(_collision(link, (x, y, z), (roll, pitch, yaw)), "box", size=size)
    else:  # capsule: its central segment runs along the primitive's local +Z
        r, length = shape.radius_m, shape.length_m
        if length > 0.0:
            ET.SubElement(
                _collision(link, (x, y, z), (roll, pitch, yaw)),
                "cylinder",
                radius=_num(r),
                length=_num(length),
            )
        rot = _rpy_matrix(roll, pitch, yaw)
        for end in (-0.5 * length, 0.5 * length):
            centre = (x + rot[0][2] * end, y + rot[1][2] * end, z + rot[2][2] * end)
            ET.SubElement(_collision(link, centre, (0, 0, 0)), "sphere", radius=_num(r))


def moveit_urdf(desc: RobotDescription, urdf_text: str, mesh_dir: Path | None = None) -> str:
    """The robot's URDF as MoveIt's ``robot_description``: manifest joint names, kernel shapes.

    Every manifest joint the URDF carries (the planar base joints are not URDF joints) is
    renamed to its manifest name, mimic references included. Every link's collision is
    replaced by its ``collision_geometry`` primitives; a link with none has no collision.
    Visuals and transmission / ros2_control / Gazebo blocks are dropped. With ``mesh_dir``,
    a box carrying ``tight_geometry`` hull vertices becomes that hull, written there as an
    STL: the kernel checks those boxes by their hulls, and their boxes overlap at the joints.

    Raises:
        ROSConfigError: A manifest joint matches no URDF joint, or a ``collision_geometry``
            link is not a URDF link.

    Example:
        >>> from types import SimpleNamespace as NS
        >>> from openral_core.schemas import CapsuleShape, LinkCollisionGeometry
        >>> urdf = '''<robot name="r"><link name="base"/><link name="l1"><visual/></link>
        ...   <joint name="vendor_j1" type="revolute"><parent link="base"/><child link="l1"/>
        ...     <limit lower="-1" upper="1" velocity="1" effort="1"/></joint></robot>'''
        >>> j1 = NS(name="j1", role="arm", parent_link="base", child_link="l1", sim_joint_name=None)
        >>> capsule = CapsuleShape(radius_m=0.05, length_m=0.2)
        >>> desc = NS(
        ...     name="r",
        ...     base_joints=None,
        ...     joints=[j1],
        ...     collision_geometry=[LinkCollisionGeometry(link_name="l1", shape=capsule)],
        ... )
        >>> out = ET.fromstring(moveit_urdf(desc, urdf))
        >>> [j.get("name") for j in out.iter("joint")]
        ['j1']
        >>> [g[0].tag for g in out.iter("geometry")]
        ['cylinder', 'sphere', 'sphere']
    """
    root = ET.fromstring(urdf_text)
    urdf = parse_urdf_joints(urdf_text)
    base = set(desc.base_joints or ())
    claimed: set[str] = set()
    renamed: dict[str, str] = {}
    for j in desc.joints:
        if j.name in base or j.role == "base":
            continue
        u = match_urdf_joint(j, urdf, claimed)
        claimed.add(u)
        renamed[u] = j.name
    for tag in _DROPPED_TAGS:
        for el in list(root.findall(tag)):
            root.remove(el)
    for el in root.iter("joint"):
        if "name" in el.attrib and el.find("parent") is not None:
            el.set("name", renamed.get(el.attrib["name"], el.attrib["name"]))
        mimic = el.find("mimic")
        if mimic is not None:
            mimic.set("joint", renamed.get(mimic.attrib["joint"], mimic.attrib["joint"]))
    links = {el.attrib["name"]: el for el in root.findall("link")}
    for link in links.values():
        for el in list(link):
            if el.tag in ("collision", "visual"):
                link.remove(el)
    for index, g in enumerate(desc.collision_geometry):
        target = links.get(g.link_name)
        if target is None:
            raise ROSConfigError(
                f"collision_geometry link {g.link_name!r} of {desc.name!r} is not a URDF link"
            )
        _add_primitive(target, g, mesh_dir, index)
    return ET.tostring(root, encoding="unicode")


def _urdf_root(urdf_text: str) -> str:
    """The URDF's root link: the one link that is no joint's child."""
    root = ET.fromstring(urdf_text)
    children = {c.attrib["link"] for c in root.iter("child")}
    roots = [el.attrib["name"] for el in root.findall("link") if el.attrib["name"] not in children]
    if len(roots) != 1:
        raise ROSConfigError(f"URDF has {len(roots)} root links {roots}; MoveIt needs one")
    return roots[0]


def _chain_movable(urdf_text: str, tip: str) -> list[str]:
    """Movable URDF joints from the root down to ``tip``, root first (``[]`` if not a link)."""
    joints = parse_urdf_joints(urdf_text)
    by_child = {j.child: j for j in joints.values()}
    chain: list[str] = []
    link = tip
    while link in by_child:
        j = by_child[link]
        if j.joint_type not in ("fixed", "floating") and j.mimic is None:
            chain.append(j.name)
        link = j.parent
    return chain[::-1]


def end_effector_tip_link(desc: RobotDescription, ee_name: str) -> str:
    """The link an end effector's arm chain ends at (MoveIt plans its pose goals for it).

    In order: its declared ``parent_link``; the parent link of the joint named after it
    (a gripper joint); the parent link of the robot's only gripper joint; else the end
    effector's own name as a link (``tool0``, ``flange``). The MoveIt model generator
    checks the result is a URDF link; the runner resolves it the same way, with no URDF.

    Example:
        >>> from types import SimpleNamespace as NS
        >>> desc = NS(name="r", end_effectors=[NS(name="tool0", parent_link=None)], joints=[])
        >>> end_effector_tip_link(desc, "tool0")
        'tool0'
    """
    ee = next((e for e in desc.end_effectors if e.name == ee_name), None)
    if ee is not None and ee.parent_link:
        return str(ee.parent_link)
    named = next((j for j in desc.joints if j.name == ee_name), None)
    if named is not None:
        return str(named.parent_link)
    grippers = [j for j in desc.joints if j.role == "gripper"]
    if len(grippers) == 1:
        return str(grippers[0].parent_link)
    return ee_name


def _sensor_mount_link(sensor: object, links: set[str]) -> str | None:
    frame = getattr(sensor, "parent_frame", None) or getattr(sensor, "frame_id", None)
    return str(frame) if frame in links else None


def moveit_groups(desc: RobotDescription, urdf_text: str) -> dict[str, tuple[str, str]]:
    """Every chain group MoveIt plans in: ``{name: (base_link, tip_link)}``.

    One per end effector (named after it), from the URDF root to its tip link
    (``end_effector_tip_link``), and one per camera a joint chain moves (named after the
    sensor), to its mount link, for look-at goals. A chain with no movable joint (a fixed
    camera) is no group. ``openral_home`` is a joint group, not listed here.
    """
    root = _urdf_root(urdf_text)
    links = {el.attrib["name"] for el in ET.fromstring(urdf_text).findall("link")}
    groups: dict[str, tuple[str, str]] = {}
    for ee in desc.end_effectors:
        tip = end_effector_tip_link(desc, ee.name)
        if tip not in links:
            raise ROSConfigError(
                f"end effector {ee.name!r} of {desc.name!r} resolves to {tip!r}, which is no "
                "URDF link; declare its end_effectors[].parent_link"
            )
        if _chain_movable(urdf_text, tip):
            groups[ee.name] = (root, tip)
    for sensor in desc.sensors:
        mount = _sensor_mount_link(sensor, links)
        if mount is not None and sensor.name not in groups and _chain_movable(urdf_text, mount):
            groups[sensor.name] = (root, mount)
    return groups


#: Movable joints a chain needs to reach an arbitrary 6-D pose.
_FULL_POSE_DOF = 6


def moveit_kinematics(desc: RobotDescription, urdf_text: str) -> dict[str, dict[str, object]]:
    """``robot_description_kinematics``: KDL for every chain group.

    A chain of fewer than six movable joints solves position only (a 5-DoF arm cannot
    reach an arbitrary orientation).
    """
    out: dict[str, dict[str, object]] = {}
    for name, (_base, tip) in moveit_groups(desc, urdf_text).items():
        out[name] = {
            "kinematics_solver": "kdl_kinematics_plugin/KDLKinematicsPlugin",
            "kinematics_solver_timeout": 0.05,
            "position_only_ik": len(_chain_movable(urdf_text, tip)) < _FULL_POSE_DOF,
        }
    return out


def moveit_srdf(desc: RobotDescription, urdf_text: str) -> str:
    """MoveIt's ``robot_description_semantic``: the planning groups and the kernel's exemptions.

    ``openral_home`` (``home_group_joints``) when the robot declares a home pose, one chain
    group per end effector and moving camera (``moveit_groups``), and a ``home`` named state
    for each group the home pose fully covers. ``disable_collisions`` is exactly the
    manifest's ``allowed_collision_pairs`` (the kernel's self-collision matrix). No virtual
    joint: the URDF root is MoveIt's model frame, as it is the voxel grid's base frame.

    Raises:
        ROSConfigError: The robot has nothing to plan (no home pose, no arm, no moving camera).

    Example:
        >>> from types import SimpleNamespace as NS
        >>> desc = NS(
        ...     name="r",
        ...     home_pose={"j1": 0.0, "jaw": 0.5},
        ...     joints=[NS(name="j1", role="arm"), NS(name="jaw", role="gripper")],
        ...     end_effectors=[],
        ...     sensors=[],
        ...     allowed_collision_pairs=[("base", "l1")],
        ... )
        >>> urdf = '<robot name="r"><link name="base"/></robot>'
        >>> srdf = ET.fromstring(moveit_srdf(desc, urdf))
        >>> [j.get("name") for j in srdf.find("group").iter("joint")]
        ['j1']
        >>> srdf.find("disable_collisions").attrib["link2"]
        'l1'
    """
    home_joints = home_group_joints(desc)
    chains = moveit_groups(desc, urdf_text)
    if not home_joints and not chains:
        raise ROSConfigError(
            f"robot {desc.name!r} has nothing for MoveIt to plan: no home_pose, no arm, "
            "no moving camera"
        )
    robot = ET.Element("robot", name=ET.fromstring(urdf_text).attrib.get("name", desc.name))
    if home_joints:
        group = ET.SubElement(robot, "group", name=MOVEIT_HOME_GROUP)
        for name in home_joints:
            ET.SubElement(group, "joint", name=name)
    for name, (base, tip) in chains.items():
        ET.SubElement(
            ET.SubElement(robot, "group", name=name), "chain", base_link=base, tip_link=tip
        )
    for a, b in desc.allowed_collision_pairs:
        ET.SubElement(robot, "disable_collisions", link1=a, link2=b, reason="openral")
    return ET.tostring(robot, encoding="unicode")
