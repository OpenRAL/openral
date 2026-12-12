"""URDF joints, and which one each manifest joint drives.

A robot manifest names its joints for the stack (``left_joint1``); the URDF it ships may
name them for the vendor (``openarm_left_joint1``). Anything that speaks URDF (Isaac's
importer, MoveIt) needs the mapping, and it must come from the URDF's own structure, not
from name heuristics.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from openral_core.exceptions import ROSConfigError

if TYPE_CHECKING:
    from openral_core.schemas import JointSpec


@dataclass(frozen=True)
class UrdfJoint:
    """One ``<joint>`` of a URDF."""

    name: str
    joint_type: str
    parent: str
    child: str
    lower: float | None
    upper: float | None
    mimic: tuple[str, float, float] | None  # (leader, multiplier, offset)


def parse_urdf_joints(source: Path | str) -> dict[str, UrdfJoint]:
    """``{name: UrdfJoint}`` for every joint of a URDF file (``Path``) or XML text (``str``).

    Example:
        >>> urdf = '''<robot name="r"><link name="a"/><link name="b"/>
        ...   <joint name="j" type="revolute"><parent link="a"/><child link="b"/>
        ...     <limit lower="-1" upper="1"/></joint></robot>'''
        >>> parse_urdf_joints(urdf)["j"].child
        'b'
    """
    root = ET.parse(source).getroot() if isinstance(source, Path) else ET.fromstring(source)
    joints: dict[str, UrdfJoint] = {}
    for el in root.iter("joint"):
        parent, child = el.find("parent"), el.find("child")
        if parent is None or child is None:
            continue  # a <transmission>'s <joint> reference, not a joint
        limit, mimic = el.find("limit"), el.find("mimic")
        joints[el.attrib["name"]] = UrdfJoint(
            name=el.attrib["name"],
            joint_type=el.attrib.get("type", "fixed"),
            parent=parent.attrib["link"],
            child=child.attrib["link"],
            lower=None
            if limit is None or "lower" not in limit.attrib
            else float(limit.attrib["lower"]),
            upper=None
            if limit is None or "upper" not in limit.attrib
            else float(limit.attrib["upper"]),
            mimic=None
            if mimic is None
            else (
                mimic.attrib["joint"],
                float(mimic.attrib.get("multiplier", 1.0)),
                float(mimic.attrib.get("offset", 0.0)),
            ),
        )
    return joints


def urdf_subtree_links(urdf: dict[str, UrdfJoint], root: str) -> set[str]:
    """Every link below ``root`` in the URDF kinematic tree."""
    children: dict[str, list[str]] = {}
    for j in urdf.values():
        children.setdefault(j.parent, []).append(j.child)
    out: set[str] = set()
    stack = [root]
    while stack:
        for c in children.get(stack.pop(), []):
            if c not in out:
                out.add(c)
                stack.append(c)
    return out


def match_urdf_joint(j: JointSpec, urdf: dict[str, UrdfJoint], claimed: set[str]) -> str:
    """The URDF joint a manifest joint (``JointSpec``) drives, by the URDF's own structure.

    In order: the manifest name itself; the URDF joint with the same
    ``(parent_link, child_link)``; ``sim_joint_name`` (when it is a URDF joint —
    it usually names the MuJoCo joint, so it is not trusted first); else the one
    unclaimed, movable, non-mimic URDF joint below the manifest ``parent_link``
    (a gripper whose manifest child is a logical link, e.g. ``panda_finger_pair``).

    Raises:
        ROSConfigError: no match, or an ambiguous subtree.
    """
    if j.name in urdf:
        return str(j.name)
    for u in urdf.values():
        if (u.parent, u.child) == (j.parent_link, j.child_link):
            return u.name
    if j.sim_joint_name and j.sim_joint_name in urdf:
        return str(j.sim_joint_name)
    below = urdf_subtree_links(urdf, str(j.parent_link))
    candidates = [
        u.name
        for u in urdf.values()
        if u.child in below
        and u.joint_type != "fixed"
        and u.mimic is None
        and u.name not in claimed
    ]
    if len(candidates) == 1:
        return candidates[0]
    raise ROSConfigError(
        f"manifest joint {j.name!r} matches no URDF joint (by name, "
        f"({j.parent_link!r}, {j.child_link!r}), or sim_joint_name {j.sim_joint_name!r}); "
        f"movable URDF joints below {j.parent_link!r}: {candidates or 'none'}."
    )
