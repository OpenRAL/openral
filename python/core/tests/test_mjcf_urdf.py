"""``mjcf_to_urdf``: the URDF moves every body exactly as MuJoCo does."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest
from numpy.typing import NDArray
from openral_core.exceptions import ROSConfigError
from openral_core.kinematics import transform_from_xyz_rpy
from openral_core.mjcf_urdf import mjcf_to_urdf

mujoco = pytest.importorskip("mujoco")

# Rotated bodies, a hinge anchored off its body origin, a body with a hinge then a slide,
# a joint with a nonzero ref (qpos0), a free-jointed root and a linear joint equality.
_MJCF = """<mujoco><compiler angle="radian"/><worldbody>
  <body name="base" pos="0.1 0 0.2"><freejoint/><geom size="0.05"/>
    <body name="l1" pos="0 0 0.1" euler="0.3 -0.2 0.5">
      <joint name="j1" axis="0 0 1" range="-2 2"/><geom size="0.02"/>
      <body name="l2" pos="0.2 0 0" quat="0.9 0.1 0.3 0.2">
        <joint name="j2" pos="0 0.05 0.1" axis="0 1 0" ref="0.4"/>
        <joint name="j3" type="slide" pos="0.02 0 0" axis="1 0 0" range="-0.1 0.1"/>
        <geom size="0.02"/>
        <body name="tip" pos="0 0 0.15"><geom size="0.01"/></body>
        <body name="finger" pos="0 0.1 0"><joint name="f" axis="1 0 0" range="0 1"/>
          <geom size="0.01"/></body>
      </body>
    </body>
  </body></worldbody>
  <equality><joint joint1="f" joint2="j1" polycoef="0.1 -0.5 0 0 0"/></equality>
</mujoco>"""


def _motion(joint: ET.Element, q: float) -> NDArray[np.float64]:
    axis = np.array([float(v) for v in joint.find("axis").get("xyz").split()])  # type: ignore[union-attr]
    axis /= np.linalg.norm(axis)
    t = np.eye(4)
    if joint.get("type") == "prismatic":
        t[:3, 3] = q * axis
    else:
        k = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
        t[:3, :3] = np.eye(3) + np.sin(q) * k + (1 - np.cos(q)) * (k @ k)
    return t


def _urdf_fk(urdf: str, q: dict[str, float]) -> dict[str, NDArray[np.float64]]:
    """World pose of every link (the URDF's joints come parents first)."""
    root = ET.fromstring(urdf)
    poses = {"world": np.eye(4)}
    for j in root.iter("joint"):
        o = j.find("origin")
        assert o is not None
        origin = transform_from_xyz_rpy(
            [float(v) for v in o.get("xyz", "0 0 0").split()],
            [float(v) for v in o.get("rpy", "0 0 0").split()],
        )
        mimic = j.find("mimic")
        if mimic is not None:
            value = float(mimic.get("multiplier", 1)) * q[mimic.get("joint", "")]
            value += float(mimic.get("offset", 0))
        else:
            value = q.get(j.get("name", ""), 0.0)
        motion = np.eye(4) if j.get("type") == "fixed" else _motion(j, value)
        parent, child = j.find("parent"), j.find("child")
        assert parent is not None and child is not None
        poses[child.get("link", "")] = poses[parent.get("link", "")] @ origin @ motion
    return poses


def test_every_body_is_where_mujoco_puts_it(tmp_path: Path) -> None:
    path = tmp_path / "robot.xml"
    path.write_text(_MJCF)
    urdf = mjcf_to_urdf(path)
    m = mujoco.MjModel.from_xml_path(str(path))
    d = mujoco.MjData(m)
    rng = np.random.default_rng(0)
    joints = {"j1": "revolute", "j2": "continuous", "j3": "prismatic", "f": "revolute"}
    by_name = {j.get("name"): j for j in ET.fromstring(urdf).iter("joint")}
    assert {n: by_name[n].get("type") for n in joints} == joints
    assert by_name["f"].find("mimic") is not None
    for _ in range(5):
        q = {n: float(rng.uniform(-0.1, 0.1) if n == "j3" else rng.uniform(-1, 1)) for n in joints}
        q["f"] = 0.1 - 0.5 * q["j1"]  # the equality, as the solver would hold it
        for n, v in q.items():
            d.qpos[m.jnt_qposadr[m.joint(n).id]] = v
        d.qpos[:7] = m.qpos0[:7]  # the free root where it spawns: the URDF's fixed base
        mujoco.mj_kinematics(m, d)
        poses = _urdf_fk(urdf, q)
        for b in range(1, m.nbody):
            pose = poses[m.body(b).name]
            assert np.allclose(pose[:3, 3], d.xpos[b], atol=1e-6)
            assert np.allclose(pose[:3, :3], d.xmat[b].reshape(3, 3), atol=1e-6)


def test_a_ball_joint_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "ball.xml"
    path.write_text(
        '<mujoco><worldbody><body name="b"><joint name="s" type="ball"/><geom size="0.1"/>'
        "</body></worldbody></mujoco>"
    )
    with pytest.raises(ROSConfigError, match="ball joint"):
        mjcf_to_urdf(path)
