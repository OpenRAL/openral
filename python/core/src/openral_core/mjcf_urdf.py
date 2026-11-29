"""An MJCF's kinematic tree as a URDF, for a robot that ships no URDF.

MoveIt reads a URDF. A robot whose manifest names only an MJCF (``assets.mjcf``) still
has its whole kinematic tree there; ``mjcf_to_urdf`` writes that tree out, with the
MJCF's own body and joint names, for ``openral_core.moveit_config``:

- every body is a link (the world body is the root link, ``world``);
- a body's hinge / slide joint is a revolute (``continuous`` when unlimited) /
  prismatic joint, its origin the body's ``pos`` / ``quat`` relative to its parent,
  its axis the joint's axis in the body frame, its limits the joint's ``range``;
- a body with no joint hangs from its parent by a ``fixed`` joint, and so does a
  body with a free joint: the floating base is the identity root, as in the safety
  kernel's MJCF lowering (a rigid base transform moves every link alike);
- a joint anchored off the body origin (``jnt_pos``), or the second and later joints
  of one body, get an intermediate link ``<body>__<joint>`` so the URDF moves exactly as
  MuJoCo does (each joint turns about its anchor, in the frame the previous ones left);
- a joint ``<equality>`` that is linear in its leader (``polycoef`` past the second
  term zero) is a ``<mimic>``.

Only kinematics: no inertia, no visual or collision geometry (the MoveIt model's
collisions are the kernel's own shapes). An unlimited slide joint gets no position
bounds (the URDF default ``[0, 0]``): every manifest joint is re-bounded from the
manifest. A ball joint has no URDF form and is refused.

``mujoco`` is imported lazily: only a robot with no URDF needs it.
"""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from openral_core.exceptions import ROSConfigError

__all__ = ["mjcf_to_urdf"]

# mjtJoint / mjtEq codes.
_FREE, _BALL, _SLIDE, _HINGE = 0, 1, 2, 3
_EQ_JOINT = 2
#: |cos(pitch)| under which an rpy is at gimbal lock.
_GIMBAL_EPS = 1e-9


def _num(v: float) -> str:
    return f"{v:.9g}"


def _rpy(rot: NDArray[np.float64]) -> tuple[float, float, float]:
    """URDF fixed-axis rpy of a rotation matrix (``Rz(yaw) @ Ry(pitch) @ Rx(roll)``)."""
    pitch = math.asin(max(-1.0, min(1.0, -float(rot[2, 0]))))
    if abs(math.cos(pitch)) > _GIMBAL_EPS:
        return math.atan2(rot[2, 1], rot[2, 2]), pitch, math.atan2(rot[1, 0], rot[0, 0])
    return math.atan2(-rot[1, 2], rot[1, 1]), pitch, 0.0  # gimbal lock: yaw folded into roll


def _transform(pos: NDArray[np.float64], quat_wxyz: NDArray[np.float64]) -> NDArray[np.float64]:
    w, x, y, z = (float(v) for v in quat_wxyz / np.linalg.norm(quat_wxyz))
    t = np.eye(4)
    t[:3, :3] = [
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ]
    t[:3, 3] = pos
    return t


def _translation(v: NDArray[np.float64]) -> NDArray[np.float64]:
    t = np.eye(4)
    t[:3, 3] = v
    return t


def _joint(
    robot: ET.Element, name: str, kind: str, parent: str, child: str, origin: NDArray[np.float64]
) -> ET.Element:
    el = ET.SubElement(robot, "joint", name=name, type=kind)
    ET.SubElement(el, "parent", link=parent)
    ET.SubElement(el, "child", link=child)
    xyz = " ".join(_num(v) for v in origin[:3, 3])
    ET.SubElement(el, "origin", xyz=xyz, rpy=" ".join(_num(v) for v in _rpy(origin[:3, :3])))
    return el


def mjcf_to_urdf(path: Path) -> str:
    """The kinematic tree of the MJCF at ``path`` as URDF text (see the module docstring).

    Raises:
        ROSConfigError: ``mujoco`` is not installed, the MJCF does not compile, or a body
            has a ball joint.

    Example:
        >>> import tempfile
        >>> mjcf = '''<mujoco><worldbody><body name="base"><body name="l1" pos="0 0 0.1">
        ...   <joint name="j1" axis="0 0 1" range="-1 1"/>
        ...   <body name="l2" pos="0 0 0.2"><joint name="j2" pos="0 0 0.05" axis="0 1 0"/>
        ...   <geom size="0.01"/></body><geom size="0.01"/></body><geom size="0.01"/></body>
        ... </worldbody></mujoco>'''
        >>> with tempfile.NamedTemporaryFile("w", suffix=".xml") as f:
        ...     _ = f.write(mjcf)
        ...     f.flush()
        ...     urdf = ET.fromstring(mjcf_to_urdf(Path(f.name)))
        >>> [(j.get("name"), j.get("type")) for j in urdf.iter("joint")]
        [('base__fixed', 'fixed'), ('j1', 'revolute'), ('j2', 'continuous'), ('l2__fixed', 'fixed')]
        >>> urdf.find("joint[@name='j2']/origin").get("xyz")
        '0 0 0.25'
    """
    try:
        import mujoco  # noqa: PLC0415  # reason: optional sim dep, only MJCF-only robots
    except ImportError as exc:
        raise ROSConfigError(f"converting {path} to a URDF needs `mujoco`: {exc}") from exc
    try:
        m = mujoco.MjModel.from_xml_path(str(path))
    except ValueError as exc:
        raise ROSConfigError(f"{path} does not compile: {exc}") from exc

    def body_name(b: int) -> str:
        return m.body(b).name or ("world" if b == 0 else f"body_{b}")

    def joint_name(j: int) -> str:
        return m.joint(j).name or f"joint_{j}"

    robot = ET.Element("robot", name=path.stem)
    ET.SubElement(robot, "link", name=body_name(0))
    for b in range(1, m.nbody):
        name, parent = body_name(b), body_name(int(m.body_parentid[b]))
        ET.SubElement(robot, "link", name=name)
        origin = _transform(m.body_pos[b], m.body_quat[b])
        adr, num = int(m.body_jntadr[b]), int(m.body_jntnum[b])
        joints = [j for j in range(adr, adr + num) if int(m.jnt_type[j]) != _FREE]
        if any(int(m.jnt_type[j]) == _BALL for j in joints):
            raise ROSConfigError(
                f"{path}: body {name!r} has a ball joint, which a URDF cannot hold"
            )
        anchor: NDArray[np.float64] = np.zeros(3)
        for k, j in enumerate(joints):
            # Joint k turns about its anchor in the frame joints < k left; the link after it
            # sits at that anchor, so the next origin steps from this anchor to the next.
            origin = origin @ _translation(m.jnt_pos[j] - anchor)
            anchor = np.array(m.jnt_pos[j], dtype=np.float64)
            axis = np.asarray(m.jnt_axis[j], dtype=np.float64)
            ref = float(m.qpos0[m.jnt_qposadr[j]])  # MuJoCo measures q from qpos0
            if int(m.jnt_type[j]) == _HINGE:
                origin = origin @ _transform(np.zeros(3), _axis_angle_quat(axis, -ref))
                kind = "revolute" if m.jnt_limited[j] else "continuous"
            else:
                origin = origin @ _translation(-ref * axis)
                kind = "prismatic"
            last = k == len(joints) - 1 and not anchor.any()
            child = name if last else f"{name}__{joint_name(j)}"
            el = _joint(robot, joint_name(j), kind, parent, child, origin)
            ET.SubElement(el, "axis", xyz=" ".join(_num(v) for v in axis))
            limit = ET.SubElement(el, "limit", effort="0", velocity="0")
            if m.jnt_limited[j]:
                limit.set("lower", _num(m.jnt_range[j][0]))
                limit.set("upper", _num(m.jnt_range[j][1]))
            if not last:
                ET.SubElement(robot, "link", name=child)
            parent, origin = child, np.eye(4)
        if parent != name:  # no joint, or the last one anchored off the body origin
            _joint(robot, f"{name}__fixed", "fixed", parent, name, origin @ _translation(-anchor))
    _add_mimics(m, robot, joint_name)
    return ET.tostring(robot, encoding="unicode")


def _axis_angle_quat(axis: NDArray[np.float64], angle: float) -> NDArray[np.float64]:
    half = 0.5 * angle
    return np.array([math.cos(half), *(math.sin(half) * axis / np.linalg.norm(axis))])


def _add_mimics(
    m: Any,  # noqa: ANN401  # reason: mujoco.MjModel ships no stubs
    robot: ET.Element,
    joint_name: Callable[[int], str],
) -> None:
    """A ``<mimic>`` for every active joint equality linear in its leader."""
    joints = {el.get("name"): el for el in robot.iter("joint")}
    for e in range(int(m.neq)):
        if int(m.eq_type[e]) != _EQ_JOINT or not m.eq_active0[e]:
            continue
        follower, leader = int(m.eq_obj1id[e]), int(m.eq_obj2id[e])
        coef = [float(c) for c in m.eq_data[e][:5]]
        el = joints.get(joint_name(follower))
        if leader < 0 or el is None or any(coef[2:]):
            continue
        # MuJoCo: y - y0 = c0 + c1 (x - x0), with y0, x0 the joints' qpos0.
        y0 = float(m.qpos0[m.jnt_qposadr[follower]])
        x0 = float(m.qpos0[m.jnt_qposadr[leader]])
        offset = _num(y0 + coef[0] - coef[1] * x0)
        ET.SubElement(
            el, "mimic", joint=joint_name(leader), multiplier=_num(coef[1]), offset=offset
        )
