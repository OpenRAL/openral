"""MoveIt's robot model for any OpenRAL robot, generated from its manifest.

``move_group`` plans the arms' moves the stack does not hand to a learned policy (the
move home). It must agree with the safety kernel, which checks every waypoint it plans,
so its model is built from the same facts the kernel uses, not from a hand-kept MoveIt
package per robot:

- the robot's URDF for the kinematic tree (an MJCF-only robot's MJCF tree, converted:
  ``moveit_source_urdf``), with every joint renamed to its manifest name
  (``match_urdf_joint``), so MoveIt reads ``/joint_states`` and plans in the names the
  HAL and the runner use;
- the kernel's own ``collision_geometry`` as the only collision shapes, and
  ``allowed_collision_pairs`` as the only self-collision exemptions;
- one planning group, ``openral_home``: the joints ``arms_down_pose`` names, grippers excluded.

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
from openral_core.schemas import CARRIER_JOINT_SUFFIX
from openral_core.urdf_joints import UrdfJoint, match_urdf_joint, parse_urdf_joints

if TYPE_CHECKING:
    from openral_core.schemas import JointSpec, LinkCollisionGeometry, RobotDescription

#: The planning group a move home plans in.
MOVEIT_HOME_GROUP = "openral_home"
#: The planning group of every joint MoveIt may move: a joint goal over several arms (the
#: approach to a policy's starting pose) plans in it.
MOVEIT_ALL_GROUP = "openral_all"

# URDF elements MoveIt does not need, whose joint references the renaming would leave
# dangling (transmissions, ros2_control, Gazebo plugins), and the visual meshes, which
# move_group never loads and whose package:// paths need not resolve here.
_DROPPED_TAGS = ("transmission", "ros2_control", "gazebo")


def all_group_joints(desc: RobotDescription) -> list[str]:
    """Every joint MoveIt may move: all but the planar base's and the grippers, in order.

    Example:
        >>> from types import SimpleNamespace as NS
        >>> desc = NS(
        ...     base_joints=["x"],
        ...     joints=[
        ...         NS(name="x", role="base"),
        ...         NS(name="j1", role="arm"),
        ...         NS(name="jaw", role="gripper"),
        ...     ],
        ... )
        >>> all_group_joints(desc)
        ['j1']
    """
    base = set(desc.base_joints or ())
    return [j.name for j in desc.joints if j.name not in base and j.role not in ("base", "gripper")]


#: OMPL's collision-check step along a path, as a fraction of the state space's extent.
#: MoveIt's 0.005 let a finger pass through the r1pro's torso between checked states (a
#: torso joint swings a whole arm); 0.0005 checks every waypoint gap finely enough, at about
#: 10x the planning time. *Calibration point.*
PATH_CHECK_FRACTION = 0.0005


def moveit_ompl_groups(desc: RobotDescription, urdf_text: str) -> dict[str, dict[str, float]]:
    """Per-group OMPL settings (``ompl.<group>.*``) for every planning group."""
    names = [*moveit_groups(desc, urdf_text)]
    names += [MOVEIT_ALL_GROUP] if all_group_joints(desc) else []
    names += [MOVEIT_HOME_GROUP] if home_group_joints(desc) else []
    return {n: {"longest_valid_segment_fraction": PATH_CHECK_FRACTION} for n in names}


def home_group_joints(desc: RobotDescription) -> list[str]:
    """The joints a move home plans: those ``arms_down_pose`` names, grippers excluded.

    In manifest order. Empty when the robot declares no home pose.
    """
    home = desc.arms_down_pose or {}
    return [j.name for j in desc.joints if j.name in home and j.role != "gripper"]


#: Seconds a planned joint takes to reach its velocity limit. MoveIt's time parameterization
#: needs an acceleration limit and manifests carry none (``JointSpec.velocity_limit`` only).
#: *Calibration point*, not robot data: the kernel bounds every replayed waypoint anyway.
ACCEL_RAMP_S = 0.5


def moveit_joint_limits(desc: RobotDescription) -> dict[str, dict[str, float | bool]]:
    """``robot_description_planning.joint_limits`` for every joint MoveIt may plan.

    Every manifest joint the URDF carries (the chain groups plan joints outside the home
    group). Velocity from ``JointSpec.velocity_limit``; acceleration that velocity over
    ``ACCEL_RAMP_S``. A joint with no velocity limit gets none (MoveIt then uses the URDF's).

    Example:
        >>> from types import SimpleNamespace as NS
        >>> desc = NS(base_joints=None, joints=[NS(name="j1", role="arm", velocity_limit=2.0)])
        >>> moveit_joint_limits(desc)["j1"]["max_acceleration"]
        4.0
    """
    limits: dict[str, dict[str, float | bool]] = {}
    for j in _urdf_driven(desc):
        if j.velocity_limit:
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


def _urdf_driven(desc: RobotDescription) -> list[JointSpec]:
    """The manifest joints a URDF carries: all but the planar base's."""
    base = set(desc.base_joints or ())
    return [j for j in desc.joints if j.name not in base and j.role != "base"]


def _matched_joints(desc: RobotDescription, urdf: dict[str, UrdfJoint]) -> dict[str, str]:
    """``{urdf_joint: manifest_joint}`` for every manifest joint the URDF carries.

    A gripper joint the model lacks (an MJCF of the bare arm) is left out: MoveIt plans
    no gripper. Any other unmatched joint is an error.
    """
    matched: dict[str, str] = {}
    for j in _urdf_driven(desc):
        try:
            matched[match_urdf_joint(j, urdf, set(matched))] = j.name
        except ROSConfigError:
            if j.role != "gripper":
                raise
    return matched


def manifest_link_aliases(desc: RobotDescription, urdf_text: str) -> dict[str, str]:
    """``{manifest_link: urdf_link}`` for the manifest's links the URDF names differently.

    A manifest derived from the MJCF can name a link the URDF does not have
    (``openarm_left_link0`` for ``openarm_left_base_link``). The joints matched to URDF
    joints (``match_urdf_joint``; ``mimic_joints`` by name or ``sim_joint_name``) say which
    URDF link it is: the matched joint's parent (child) for the manifest joint's parent
    (child). Only links the URDF lacks, and only when every matched joint agrees. The link's
    frame is taken to be the URDF link's: the manifest declares no frame of its own for it.

    Example:
        >>> from types import SimpleNamespace as NS
        >>> urdf = '''<robot name="r"><link name="base"/><link name="l1"/>
        ...   <joint name="j1" type="revolute"><parent link="base"/><child link="l1"/>
        ...     <limit lower="-1" upper="1"/></joint></robot>'''
        >>> j1 = NS(name="j1", role="arm", parent_link="mjcf_base", child_link="l1")
        >>> manifest_link_aliases(NS(base_joints=None, joints=[j1], mimic_joints=[]), urdf)
        {'mjcf_base': 'base'}
    """
    urdf = parse_urdf_joints(urdf_text)
    links = {el.attrib["name"] for el in ET.fromstring(urdf_text).findall("link")}
    by_manifest = {m: urdf[u] for u, m in _matched_joints(desc, urdf).items()}
    pairs = [
        (j.parent_link, j.child_link, by_manifest[j.name])
        for j in _urdf_driven(desc)
        if j.name in by_manifest
    ]
    for m in desc.mimic_joints or ():
        u = urdf.get(m.name) or urdf.get(m.sim_joint_name or "")
        if u is not None:
            pairs.append((m.parent_link, m.child_link, u))
    found: dict[str, set[str]] = {}
    for parent, child, u in pairs:
        for name, target in ((parent, u.parent), (child, u.child)):
            if name and name not in links:
                found.setdefault(str(name), set()).add(target)
    return {name: next(iter(t)) for name, t in found.items() if len(t) == 1}


def moveit_source_urdf(desc: RobotDescription, manifest_dir: Path | None = None) -> str:
    """The URDF text MoveIt's model is built from: ``assets.urdf``, else ``assets.mjcf``'s tree.

    A robot that ships only an MJCF gets its kinematic tree converted
    (``openral_core.mjcf_urdf.mjcf_to_urdf``), MJCF names kept.

    Raises:
        ROSConfigError: The manifest has neither, or its URDF is runtime-only
            (``ros2://robot_description``).
        AssetRefError: The reference does not resolve (``AssetFetchError`` offline).
    """
    from openral_core.assets import resolve_asset  # noqa: PLC0415  # reason: fetchers stay lazy

    if desc.assets.urdf is not None:
        path = resolve_asset(desc.assets.urdf.ref, "urdf", manifest_dir=manifest_dir)
        if path is None:
            raise ROSConfigError(f"robot {desc.name!r} has a runtime-only URDF")
        return path.read_text(encoding="utf-8")
    mjcf = desc.assets.mjcf and resolve_asset(desc.assets.mjcf, "mjcf", manifest_dir=manifest_dir)
    if mjcf:
        from openral_core.mjcf_urdf import mjcf_to_urdf  # noqa: PLC0415  # reason: mujoco is lazy

        return mjcf_to_urdf(mjcf)
    raise ROSConfigError(f"robot {desc.name!r} has no URDF or MJCF to build MoveIt's model from")


def _set_position_limits(el: ET.Element, spec: JointSpec | None) -> None:
    """Bound URDF joint ``el`` by its manifest ``position_limits``, as the kernel bounds it.

    A vendor URDF's limits can be placeholders (``±10`` rad) or absent (``continuous``);
    MoveIt must not plan where the kernel refuses. A gripper's limits are skipped: they may
    be a normalised jaw fraction, not the joint's unit.
    """
    if spec is None or spec.position_limits is None or spec.role == "gripper":
        return
    if el.get("type") == "continuous":
        el.set("type", "revolute")
    limit = el.find("limit")
    if limit is None:
        limit = ET.SubElement(el, "limit", effort=_num(spec.effort_limit or 0.0))
        limit.set("velocity", _num(spec.velocity_limit or 0.0))
    lower, upper = spec.position_limits
    limit.set("lower", _num(lower))
    limit.set("upper", _num(upper))


#: How far a calibration curve's slope may be from +-1 and still fold into the URDF.
_UNIT_SLOPE_TOL = 1e-6


def _curve_offset(spec: JointSpec) -> tuple[float, float] | None:
    """A non-gripper joint's ``urdf_curve`` as ``(slope, offset)``: ``urdf = slope * v + offset``.

    ``None`` without a curve. Only a slope of +-1 (a calibration offset, maybe reversed)
    folds into the URDF exactly (``_fold_curve``); anything else is refused: MoveIt would
    plan the joint in the reported unit with the URDF's kinematics.

    Example:
        >>> from types import SimpleNamespace as NS
        >>> _curve_offset(NS(name="roll", role="arm", urdf_curve=((-2.0, -0.43), (2.0, 3.57))))
        (1, 1.57)
    """
    curve = getattr(spec, "urdf_curve", None)
    if not curve or spec.role == "gripper":
        return None
    (x0, y0), (x1, y1) = curve[0], curve[-1]
    slope = (y1 - y0) / (x1 - x0)
    offset = y0 - slope * x0
    linear = all(abs(y - (slope * x + offset)) <= _UNIT_SLOPE_TOL for x, y in curve)
    if not linear or abs(abs(slope) - 1.0) > _UNIT_SLOPE_TOL:
        raise ROSConfigError(
            f"joint {spec.name!r}: urdf_curve is not an offset (slope {slope:g}); MoveIt "
            "cannot plan a non-gripper joint through a non-linear calibration"
        )
    limits = getattr(spec, "position_limits", None)
    xs = [x for x, _ in curve]
    if limits is not None and not min(xs) <= limits[0] <= limits[1] <= max(xs):
        # urdf_value clamps outside the curve; the folded offset does not.
        raise ROSConfigError(
            f"joint {spec.name!r}: urdf_curve covers [{min(xs):g}, {max(xs):g}], not its "
            f"position_limits {tuple(limits)}; MoveIt's folded offset would disagree with "
            "urdf_value where the curve clamps"
        )
    return round(slope), round(offset, 12)


def _axis_rotation(axis: list[float], angle: float) -> list[list[float]]:
    x, y, z = axis
    c, s, t = math.cos(angle), math.sin(angle), 1.0 - math.cos(angle)
    return [
        [t * x * x + c, t * x * y - s * z, t * x * z + s * y],
        [t * x * y + s * z, t * y * y + c, t * y * z - s * x],
        [t * x * z - s * y, t * y * z + s * x, t * z * z + c],
    ]


def _fold_curve(el: ET.Element, spec: JointSpec | None) -> tuple[float, float] | None:
    """Fold a joint's calibration offset into its URDF origin, so MoveIt plans reported values.

    ``urdf = slope * v + offset`` with ``slope`` +-1: a revolute joint turns by
    ``Rot(axis, offset)`` after its origin (rotations about one axis commute), a prismatic
    one shifts by ``offset`` along its axis; a slope of -1 also reverses the axis.
    """
    folded = None if spec is None else _curve_offset(spec)
    if folded is None:
        return None
    slope, offset = folded
    origin = el.find("origin")
    if origin is None:
        origin = ET.SubElement(el, "origin", xyz="0 0 0", rpy="0 0 0")
    xyz = [float(v) for v in origin.get("xyz", "0 0 0").split()]
    rpy = [float(v) for v in origin.get("rpy", "0 0 0").split()]
    axis_el = el.find("axis")
    axis = [
        float(v) for v in (axis_el.get("xyz", "1 0 0") if axis_el is not None else "1 0 0").split()
    ]
    rot = np.asarray(_rpy_matrix(*rpy))
    if el.get("type") == "prismatic":
        xyz = list(np.asarray(xyz) + rot @ (np.asarray(axis) * offset))
    else:
        rot = rot @ np.asarray(_axis_rotation(axis, offset))
        rpy = [
            math.atan2(rot[2, 1], rot[2, 2]),
            math.atan2(-rot[2, 0], math.hypot(rot[2, 1], rot[2, 2])),
            math.atan2(rot[1, 0], rot[0, 0]),
        ]
    origin.set("xyz", " ".join(_num(float(v)) for v in xyz))
    origin.set("rpy", " ".join(_num(float(v)) for v in rpy))
    if slope < 0:
        if axis_el is None:
            axis_el = ET.SubElement(el, "axis")
        axis_el.set("xyz", " ".join(_num(-v) for v in axis))
    return folded


def _drop_infinite_bounds(el: ET.Element) -> None:
    """Drop a ``±inf`` joint bound, which urdfdom cannot parse; a revolute becomes continuous.

    Example:
        >>> el = ET.fromstring('<joint type="continuous"><limit lower="-inf" upper="inf"/></joint>')
        >>> _drop_infinite_bounds(el)
        >>> el.find("limit").attrib
        {}
    """
    limit = el.find("limit")
    if limit is None:
        return
    for bound in ("lower", "upper"):
        if bound in limit.attrib and not math.isfinite(float(limit.attrib[bound])):
            del limit.attrib[bound]
            if el.get("type") == "revolute":
                el.set("type", "continuous")


def moveit_urdf(desc: RobotDescription, urdf_text: str, mesh_dir: Path | None = None) -> str:
    """The robot's URDF as MoveIt's ``robot_description``: manifest joint names, kernel shapes.

    Every manifest joint the URDF carries (the planar base joints are not URDF joints) is
    renamed to its manifest name, mimic references included, and bounded by its manifest
    ``position_limits`` (``_set_position_limits``). Every link's collision is replaced by its
    ``collision_geometry`` primitives (a link the URDF names differently by its
    ``manifest_link_aliases`` name); a link with none has no collision.
    A ``±inf`` bound urdfdom cannot parse, the URDF's or the manifest's, is dropped
    (``_drop_infinite_bounds``).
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
        >>> j1.position_limits = (-0.5, 0.5)
        >>> capsule = CapsuleShape(radius_m=0.05, length_m=0.2)
        >>> desc = NS(
        ...     name="r",
        ...     base_joints=None,
        ...     joints=[j1],
        ...     mimic_joints=[],
        ...     collision_geometry=[LinkCollisionGeometry(link_name="l1", shape=capsule)],
        ... )
        >>> out = ET.fromstring(moveit_urdf(desc, urdf))
        >>> [j.get("name") for j in out.iter("joint")]
        ['j1']
        >>> out.find("joint/limit").get("upper")
        '0.5'
        >>> [g[0].tag for g in out.iter("geometry")]
        ['cylinder', 'sphere', 'sphere']
    """
    root = _manifest_named(desc, urdf_text)
    specs = {j.name: j for j in desc.joints}
    _reroot_driven_mimics(root, set(specs))
    _freeze_undriven(root, set(specs))
    for el in list(root.iter("joint")):
        if "name" in el.attrib and el.find("parent") is not None:
            _set_position_limits(el, specs.get(el.attrib["name"]))
            folded = _fold_curve(el, specs.get(el.attrib["name"]))
            if folded is not None:  # its URDF followers read the calibrated value too
                _compose_followers(root, el.attrib["name"], *folded)
            _gripper_input(root, el, specs.get(el.attrib["name"]))
        # After the manifest's bounds: an unbounded manifest joint stays continuous.
        _drop_infinite_bounds(el)
    links = {el.attrib["name"]: el for el in root.findall("link")}
    for link in links.values():
        for el in list(link):
            if el.tag in ("collision", "visual"):
                link.remove(el)
    for index, g in enumerate(moveit_collision_geometry(desc)):
        target = links.get(model_link(desc, urdf_text, g.link_name))
        if target is None:
            raise ROSConfigError(
                f"collision_geometry link {g.link_name!r} of {desc.name!r} is not a URDF link"
            )
        _add_primitive(target, g, mesh_dir, index)
    # A carrier's exact (kernel) shapes too, on a twin link nothing is checked against
    # (``moveit_srdf``) until a goal asks for ``allow_hand_contacts``.
    for carrier in sorted(_carrier_links(desc)):
        twin = ET.SubElement(root, "link", name=carrier + MOVEIT_EXACT_SUFFIX)
        joint = ET.SubElement(
            root, "joint", name=f"{carrier}{MOVEIT_EXACT_SUFFIX}_joint", type="fixed"
        )
        ET.SubElement(joint, "parent", link=model_link(desc, urdf_text, carrier))
        ET.SubElement(joint, "child", link=carrier + MOVEIT_EXACT_SUFFIX)
        for index, g in enumerate(g for g in desc.collision_geometry if g.link_name == carrier):
            _add_primitive(
                twin, g.model_copy(update={"link_name": twin.attrib["name"]}), mesh_dir, index
            )
    return ET.tostring(root, encoding="unicode")


def _manifest_named(desc: RobotDescription, urdf_text: str) -> ET.Element:
    """The URDF tree in the manifest's names: joints (``match_urdf_joint``) and links.

    A link the manifest names differently (``manifest_link_aliases``: an MJCF-derived
    manifest, or vendor-prefixed MJCF bodies) takes the manifest's name, so MoveIt, the
    runner's goals and the kernel's geometry name every link alike. A link whose manifest
    name another URDF link already has keeps its own. Transmission / ros2_control / Gazebo
    blocks, whose joint references the renaming would leave dangling, are dropped.
    Idempotent: a tree already in manifest names is returned unchanged.
    """
    root = ET.fromstring(urdf_text)
    renamed = _matched_joints(desc, parse_urdf_joints(urdf_text))
    link_names = _link_renames(desc, urdf_text)
    for tag in _DROPPED_TAGS:
        for el in list(root.findall(tag)):
            root.remove(el)
    for el in root.findall("link"):
        el.set("name", link_names.get(el.attrib["name"], el.attrib["name"]))
    for el in root.iter("joint"):
        if "name" in el.attrib and el.find("parent") is not None:
            el.set("name", renamed.get(el.attrib["name"], el.attrib["name"]))
        for ref in ("parent", "child"):
            node = el.find(ref)
            if node is not None and "link" in node.attrib:
                node.set("link", link_names.get(node.attrib["link"], node.attrib["link"]))
        mimic = el.find("mimic")
        if mimic is not None:
            mimic.set("joint", renamed.get(mimic.attrib["joint"], mimic.attrib["joint"]))
    _add_fixed_attachments(desc, root)
    return root


def _compose_followers(
    root: ET.Element, leader: str, slope: float, offset: float, to: str | None = None
) -> None:
    """Re-express every mimic of ``leader`` on a joint ``v`` with ``leader = slope * v + offset``.

    A follower ``f = m * leader + o`` then reads ``f = (m * slope) * v + (m * offset + o)``,
    following ``to`` (default: ``leader`` itself, now reading ``v``).
    """
    for mimic in root.iter("mimic"):
        if mimic.get("joint") == leader:
            mimic.set("joint", to or leader)
            mult = float(mimic.get("multiplier", "1"))
            mimic.set("multiplier", _num(mult * slope))
            mimic.set("offset", _num(mult * offset + float(mimic.get("offset", "0"))))


def _reroot_driven_mimics(root: ET.Element, driven: set[str]) -> None:
    """Make a driven joint the URDF mimics the leader of its coupling, not a follower.

    MakerMods Metal reports its gripper through ``joint8``, which the URDF couples to
    ``joint7`` (``<mimic joint="joint7" multiplier="-1"/>``). Undriven ``joint7`` would be
    frozen and the reported opening would move neither finger. The driven joint drops its
    mimic; its old leader ``L`` becomes its follower (``L = (d - o) / m``), and every other
    follower of ``L`` is composed onto it. A coupling with a zero multiplier is left alone.

    Example:
        >>> root = ET.fromstring(
        ...     '<robot><joint name="j7" type="prismatic"/>'
        ...     '<joint name="j8" type="prismatic"><mimic joint="j7" multiplier="-1"/></joint>'
        ...     "</robot>"
        ... )
        >>> _reroot_driven_mimics(root, {"j8"})
        >>> [
        ...     (j.get("name"), j.find("mimic").attrib if j.find("mimic") is not None else None)
        ...     for j in root.iter("joint")
        ... ]  # doctest: +NORMALIZE_WHITESPACE
        [('j7', {'joint': 'j8', 'multiplier': '-1', 'offset': '0'}), ('j8', None)]
    """
    joints = {el.get("name"): el for el in root.iter("joint")}
    for name in sorted(driven):
        el = joints.get(name)
        mimic = None if el is None else el.find("mimic")
        if el is None or mimic is None:
            continue
        leader = mimic.get("joint", "")
        mult = float(mimic.get("multiplier", "1"))
        off = float(mimic.get("offset", "0"))
        if leader in driven or leader not in joints or mult == 0.0:
            continue
        el.remove(mimic)
        # Followers of the old leader follow the driven joint: L = (d - off) / mult.
        _compose_followers(root, leader, 1.0 / mult, -off / mult, to=name)
        ET.SubElement(
            joints[leader],
            "mimic",
            joint=name,
            multiplier=_num(1.0 / mult),
            offset=_num(-off / mult),
        )


def _gripper_input(root: ET.Element, el: ET.Element, spec: JointSpec | None) -> None:
    """Make a gripper reported in its own units (``urdf_curve``) drive its URDF joint.

    MoveIt never plans a gripper but poses its links from ``/joint_states`` for collision
    checks; a Robotiq ``finger_joint`` reported as an open fraction (``0.0`` closed) read as
    radians draws the jaw open. The manifest name becomes an input joint (on a link with no
    geometry) in the reported unit, and the URDF joint (``<name>__urdf``) mimics it:
    ``urdf = slope * v + offset``. Mimics of the URDF joint are re-pointed at the input with
    the factors composed (MoveIt follows one mimic level only).

    Example:
        >>> from types import SimpleNamespace as NS
        >>> root = ET.fromstring(
        ...     '<robot><link name="hand"/><link name="f"/><link name="g"/>'
        ...     '<joint name="jaw" type="revolute"><parent link="hand"/><child link="f"/></joint>'
        ...     '<joint name="jaw2" type="revolute"><parent link="hand"/><child link="g"/>'
        ...     '<mimic joint="jaw" multiplier="-1"/></joint></robot>'
        ... )
        >>> jaw = NS(
        ...     name="jaw",
        ...     role="gripper",
        ...     urdf_curve=((0.0, 0.8), (1.0, 0.0)),
        ...     position_limits=(0.0, 1.0),
        ...     velocity_limit=2.0,
        ... )
        >>> _gripper_input(root, root.find("joint"), jaw)
        >>> [
        ...     (j.get("name"), (j.find("mimic").attrib if j.find("mimic") is not None else None))
        ...     for j in root.iter("joint")
        ... ]  # doctest: +NORMALIZE_WHITESPACE
        [('jaw__urdf', {'joint': 'jaw', 'multiplier': '-0.8', 'offset': '0.8'}),
         ('jaw2', {'joint': 'jaw', 'multiplier': '0.8', 'offset': '-0.8'}),
         ('jaw', None)]
    """
    curve = getattr(spec, "urdf_curve", None)
    if spec is None or not curve or spec.role != "gripper":
        return
    if el.get("type") not in ("revolute", "prismatic", "continuous"):
        return
    # ponytail: the chord of a multi-point (non-linear) unit curve; the jaw's collision pose
    # between its points is approximate there. Exact for every manifest's two-point curve.
    (x0, y0), (x1, y1) = curve[0], curve[-1]
    slope = (y1 - y0) / (x1 - x0)
    offset = y0 - slope * x0
    name = el.attrib["name"]
    _compose_followers(root, name, slope, offset)
    el.set("name", f"{name}__urdf")
    ET.SubElement(el, "mimic", joint=name, multiplier=_num(slope), offset=_num(offset))
    parent = el.find("parent")
    assert parent is not None
    ET.SubElement(root, "link", name=f"{name}__input")
    kind = "prismatic" if el.get("type") == "prismatic" else "revolute"
    joint = ET.SubElement(root, "joint", name=name, type=kind)
    ET.SubElement(joint, "parent", link=parent.get("link", ""))
    ET.SubElement(joint, "child", link=f"{name}__input")
    lower, upper = spec.position_limits or (min(x0, x1), max(x0, x1))
    ET.SubElement(
        joint,
        "limit",
        lower=_num(lower),
        upper=_num(upper),
        effort="0",
        velocity=_num(spec.velocity_limit or 1.0),
    )


def _freeze_undriven(root: ET.Element, driven: set[str]) -> None:
    """Fix every movable URDF joint no manifest joint drives and no mimic follows.

    Wheels and passive casters: nothing publishes their state on ``/joint_states`` and
    MoveIt never plans them, but ``move_group`` refuses to plan until it knows every
    movable joint ("the complete state of the robot is not yet known"; q5090 aisle h14).

    Example:
        >>> root = ET.fromstring('''<robot><joint name="j1" type="revolute"/>
        ...   <joint name="wheel" type="continuous"><axis xyz="0 1 0"/></joint></robot>''')
        >>> _freeze_undriven(root, {"j1"})
        >>> [(j.get("name"), j.get("type")) for j in root.iter("joint")]
        [('j1', 'revolute'), ('wheel', 'fixed')]
    """
    for el in root.iter("joint"):
        if el.get("type") in ("fixed", None) or el.get("name") in driven:
            continue
        if el.find("mimic") is not None:
            continue
        el.set("type", "fixed")
        for tag in ("axis", "limit", "dynamics", "safety_controller"):
            for child in el.findall(tag):
                el.remove(child)


def _add_fixed_attachments(desc: RobotDescription, root: ET.Element) -> None:
    """Each ``fixed_attachments`` link the URDF lacks, as a fixed joint to its parent.

    A rigid mount the manifest declares beyond the URDF (a carrier a scene rides on the
    robot, a bracket): the kernel already poses its ``collision_geometry`` there, so MoveIt's
    model carries the same link. One whose parent is not in the model is skipped.

    Example:
        >>> from types import SimpleNamespace as NS
        >>> desc = NS(
        ...     fixed_attachments=[
        ...         NS(
        ...             name="tote_mount",
        ...             parent_link="base",
        ...             child_link="Tote",
        ...             origin_xyz=(0.1, 0.0, 0.3),
        ...             origin_rpy=(0.0, 0.0, 0.0),
        ...         )
        ...     ]
        ... )
        >>> root = ET.fromstring('<robot name="r"><link name="base"/></robot>')
        >>> _add_fixed_attachments(desc, root)
        >>> [el.get("name") for el in root.findall("link")], root.find("joint").get("type")
        (['base', 'Tote'], 'fixed')
    """
    links = {el.attrib["name"] for el in root.findall("link")}
    for a in getattr(desc, "fixed_attachments", ()):
        if a.child_link in links or a.parent_link not in links:
            continue
        ET.SubElement(root, "link", name=a.child_link)
        joint = ET.SubElement(root, "joint", name=a.name, type="fixed")
        ET.SubElement(joint, "parent", link=a.parent_link)
        ET.SubElement(joint, "child", link=a.child_link)
        ET.SubElement(
            joint,
            "origin",
            xyz=" ".join(_num(v) for v in a.origin_xyz),
            rpy=" ".join(_num(v) for v in a.origin_rpy),
        )
        links.add(a.child_link)


def _manifest_link_names(desc: RobotDescription) -> set[str]:
    """Every link name the manifest itself uses."""
    names = {j.parent_link for j in desc.joints} | {j.child_link for j in desc.joints}
    names |= {g.link_name for g in getattr(desc, "collision_geometry", ())}
    names |= {link for pair in getattr(desc, "allowed_collision_pairs", ()) for link in pair}
    return {str(n) for n in names if n}


def _link_renames(desc: RobotDescription, urdf_text: str) -> dict[str, str]:
    """``{urdf_link: manifest_link}``: the URDF links that take their manifest name.

    Only a link the manifest does not also name under its URDF name (a manifest may use
    both: the MJCF body and its alias); that one keeps its URDF name and the alias is
    resolved where it is looked up (``model_link``).
    """
    present = {el.attrib["name"] for el in ET.fromstring(urdf_text).findall("link")}
    used = _manifest_link_names(desc)
    renames: dict[str, str] = {}
    for manifest, urdf in manifest_link_aliases(desc, urdf_text).items():
        if manifest not in present and urdf not in used and urdf not in renames:
            renames[urdf] = manifest
    return renames


def model_link(desc: RobotDescription, urdf_text: str, link: str) -> str:
    """The name the generated model gives the manifest's ``link`` (usually ``link`` itself)."""
    renames = _link_renames(desc, urdf_text)
    if link in renames.values() or link not in manifest_link_aliases(desc, urdf_text):
        return link
    urdf = manifest_link_aliases(desc, urdf_text)[link]
    return renames.get(urdf, urdf)


def _named_text(desc: RobotDescription, urdf_text: str) -> str:
    return ET.tostring(_manifest_named(desc, urdf_text), encoding="unicode")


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


def _sensor_mount_link(frame: str, links: set[str]) -> str | None:
    """The link a camera hangs from (its ``parent_frame``, else its own frame), if a link."""
    return frame if frame in links else None


def moveit_groups(desc: RobotDescription, urdf_text: str) -> dict[str, tuple[str, str]]:
    """Every chain group MoveIt plans in: ``{name: (base_link, tip_link)}``.

    One per end effector (named after it), from the URDF root to its tip link
    (``end_effector_tip_link``), and one per camera a joint chain moves (named after the
    sensor), to its mount link, for look-at goals. A chain with no movable joint (a fixed
    camera) is no group. ``openral_home`` is a joint group, not listed here.
    """
    source = urdf_text
    urdf_text = _named_text(desc, urdf_text)  # links and joints in the manifest's names
    root = _urdf_root(urdf_text)
    links = {el.attrib["name"] for el in ET.fromstring(urdf_text).findall("link")}
    groups: dict[str, tuple[str, str]] = {}
    for ee in desc.end_effectors:
        tip = model_link(desc, source, end_effector_tip_link(desc, ee.name))
        if tip not in links:
            raise ROSConfigError(
                f"end effector {ee.name!r} of {desc.name!r} resolves to {tip!r}, which is no "
                "URDF link; declare its end_effectors[].parent_link"
            )
        if _chain_movable(urdf_text, tip):
            groups[ee.name] = (root, tip)
    for sensor in desc.sensors:
        frame = getattr(sensor, "parent_frame", None) or getattr(sensor, "frame_id", None)
        mount = _sensor_mount_link(model_link(desc, source, str(frame)), links)
        if mount is not None and sensor.name not in groups and _chain_movable(urdf_text, mount):
            groups[sensor.name] = (root, mount)
    return groups


#: Movable joints a chain needs to reach an arbitrary 6-D pose.
_FULL_POSE_DOF = 6


#: pick_ik for a camera's chain under six joints. A look-at needs the aim (orientation)
#: within its tolerance and the camera roughly where it is; KDL cannot solve orientation on
#: such a chain at all. Thresholds are the look-at adapter's tolerances (0.02 m, 0.15 rad).
_PICK_IK_LOOK = {
    "kinematics_solver": "pick_ik/PickIkPlugin",
    "kinematics_solver_timeout": 0.1,
    "mode": "global",
    "position_scale": 1.0,
    "rotation_scale": 1.0,
    "position_threshold": 0.02,
    "orientation_threshold": 0.15,
    "stop_optimization_on_valid_solution": True,
}


def moveit_kinematics(
    desc: RobotDescription, urdf_text: str, *, pick_ik: bool = False
) -> dict[str, dict[str, object]]:
    """``robot_description_kinematics``: an IK solver for every chain group.

    KDL for a chain of six or more joints. Under six joints KDL solves position only: right
    for an arm (its pose goals are positions), wrong for a camera, whose look-at is an aim.
    A camera's short chain gets pick_ik (``_PICK_IK_LOOK``) when ``pick_ik``
    (ros-${ROS_DISTRO}-pick-ik is installed), else KDL position-only.
    """
    cameras = {s.name for s in desc.sensors}
    out: dict[str, dict[str, object]] = {}
    groups = moveit_groups(desc, urdf_text)
    urdf_text = _named_text(desc, urdf_text)
    for name, (_base, tip) in groups.items():
        short = len(_chain_movable(urdf_text, tip)) < _FULL_POSE_DOF
        if short and pick_ik and name in cameras:
            out[name] = dict(_PICK_IK_LOOK)
            continue
        out[name] = {
            "kinematics_solver": "kdl_kinematics_plugin/KDLKinematicsPlugin",
            "kinematics_solver_timeout": 0.05,
            "position_only_ik": short,
        }
    return out


#: Clearance every MoveIt plan keeps from an obstacle: MoveIt's own padding against the
#: world's voxels (``moveit_planning_params``), and the shapes of what the robot carries
#: (a scene carrier: world that rides the robot, which that padding does not reach) grown
#: by it. The kernel checks the exact shapes. It covers the arm's tracking error: a plan
#: skimmed a tote rim by ~1 mm and the arm, ~1 cm behind its command, hooked a finger on it
#: (aisle v14B).
MOVEIT_CLEARANCE_M = 0.025

#: Suffix of a scene carrier's twin link in MoveIt's model: the carrier's exact (kernel)
#: shapes. Checked against nothing by default; a goal's ``allow_hand_contacts`` checks the
#: hand against it instead of the grown carrier, so that plan may start inside the clearance
#: but never goes through the carrier.
MOVEIT_EXACT_SUFFIX = "_exact"


def _carrier_links(desc: RobotDescription) -> set[str]:
    """The scene carriers ``sim_scene_description`` made links of ``desc``."""
    return {
        f.child_link
        for f in getattr(desc, "fixed_attachments", ())
        if f.name.endswith(CARRIER_JOINT_SUFFIX)
    }


def _inflated(g: LinkCollisionGeometry, by: float) -> LinkCollisionGeometry:
    """``g`` grown by ``by`` on every side (a box's hull is dropped for its grown box)."""
    shape = g.shape
    update: dict[str, object] = (
        {"half_extents_m": tuple(h + by for h in shape.half_extents_m)}
        if shape.shape == "box"
        else {"radius_m": shape.radius_m + by}
    )
    return g.model_copy(update={"shape": shape.model_copy(update=update), "tight_geometry": None})


def moveit_collision_geometry(desc: RobotDescription) -> list[LinkCollisionGeometry]:
    """MoveIt's collision shapes: the kernel's, a scene carrier's grown by the clearance.

    ``moveit_urdf`` builds the model from them and ``moveit_scene_node`` drops the voxels
    inside them, so a grown carrier never starts a plan in collision with its own map cells.
    """
    carriers = _carrier_links(desc)
    return [
        _inflated(g, MOVEIT_CLEARANCE_M) if g.link_name in carriers else g
        for g in desc.collision_geometry
    ]


def moveit_planning_params(desc: RobotDescription) -> dict[str, object]:
    """``robot_description_planning``: the joint limits and the clearance from the world.

    ``default_robot_padding`` is MoveIt's padding of every robot link against world objects
    (the kernel's voxels), ``MOVEIT_CLEARANCE_M``.

    Example:
        >>> from types import SimpleNamespace as NS
        >>> desc = NS(joints=[], base_joints=None, mimic_joints=[])
        >>> moveit_planning_params(desc)["default_robot_padding"]
        0.025
    """
    return {
        "joint_limits": moveit_joint_limits(desc),
        "default_robot_padding": MOVEIT_CLEARANCE_M,
    }


def moveit_hand_contact_pairs(desc: RobotDescription) -> list[tuple[str, str]]:
    """The link pairs only a contact phase tolerates: each scene carrier with each hand link.

    Never in ``allowed_collision_pairs`` (``sim_scene_description`` allows a carrier only
    against the links rigid with it), so a plan keeps the hand clear of what the robot
    carries. The kernel's exemption provider may tolerate them while a task is live and the
    hand is slow; a plan that starts inside the clearance of such a pair (a skill stopped
    mid-pick) has the hand checked against the carrier's exact shapes for these pairs (the
    MoveIt goal's ``allow_hand_contacts``).

    Example:
        >>> from types import SimpleNamespace as NS
        >>> desc = NS(
        ...     fixed_attachments=[NS(name="Tote_carrier_joint", child_link="Tote")],
        ...     hand_links=lambda: ("finger", "wrist"),
        ... )
        >>> moveit_hand_contact_pairs(desc)
        [('Tote', 'finger'), ('Tote', 'wrist')]
    """
    carriers = sorted(_carrier_links(desc))
    return [(c, h) for c in carriers for h in desc.hand_links()] if carriers else []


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
        ...     arms_down_pose={"j1": 0.0, "jaw": 0.5},
        ...     joints=[
        ...         NS(name="j1", role="arm", parent_link="base", child_link="l1"),
        ...         NS(name="jaw", role="gripper", parent_link="l1", child_link="l2"),
        ...     ],
        ...     base_joints=None,
        ...     mimic_joints=[],
        ...     end_effectors=[],
        ...     sensors=[],
        ...     allowed_collision_pairs=[("base", "l1")],
        ... )
        >>> urdf = '''<robot name="r"><link name="base"/><link name="l1"/><link name="l2"/>
        ...   <joint name="j1" type="revolute"><parent link="base"/><child link="l1"/></joint>
        ...   <joint name="jaw" type="revolute"><parent link="l1"/><child link="l2"/></joint>
        ... </robot>'''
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
            f"robot {desc.name!r} has nothing for MoveIt to plan: no arms_down_pose, no arm, "
            "no moving camera"
        )
    robot = ET.Element("robot", name=ET.fromstring(urdf_text).attrib.get("name", desc.name))
    for group_name, joints in (
        (MOVEIT_HOME_GROUP, home_joints),
        (MOVEIT_ALL_GROUP, all_group_joints(desc)),
    ):
        if joints:
            group = ET.SubElement(robot, "group", name=group_name)
            for name in joints:
                ET.SubElement(group, "joint", name=name)
    for name, (base, tip) in chains.items():
        ET.SubElement(
            ET.SubElement(robot, "group", name=name), "chain", base_link=base, tip_link=tip
        )
    for carrier in sorted(_carrier_links(desc)):
        ET.SubElement(robot, "disable_default_collisions", link=carrier + MOVEIT_EXACT_SUFFIX)
    for pair in desc.allowed_collision_pairs:
        a, b = (model_link(desc, urdf_text, link) for link in pair)
        if a != b:
            ET.SubElement(robot, "disable_collisions", link1=a, link2=b, reason="openral")
    return ET.tostring(robot, encoding="unicode")
