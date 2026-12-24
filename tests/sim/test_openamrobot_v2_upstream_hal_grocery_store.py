"""``grocery_store`` on the OpenAMRobot 2.0 twin: a scripted grasp succeeds, idling does not.

The scripted grasp is upstream's expert path (embodied-ai ``gym/expert.py`` and
``config/expert.yaml``: via pose, pre-grasp 8 cm back, straight approach, close, raise
5 cm) with a damped least-squares IK on the twin's ``openarm_left_grasp_frame``.
"""

from __future__ import annotations

import math
import os
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import pytest
from openral_core import SimEnvironment, SimScene, VLASpec

if TYPE_CHECKING:
    from numpy.typing import NDArray
    from openral_sim.backends.grocery_store import _GroceryStoreRollout

os.environ.setdefault("MUJOCO_GL", "egl")
pytest.importorskip("mujoco")
from tests.sim.conftest import mujoco_renderer_probe_error

_RENDERER_ERROR = mujoco_renderer_probe_error()
pytestmark = pytest.mark.skipif(
    _RENDERER_ERROR is not None, reason=f"MuJoCo off-screen renderer: {_RENDERER_ERROR}"
)

_ROOT = Path(__file__).resolve().parents[2]
_TRAIN_00000 = [0.767293659, 0.082374406, 0.895, 0.992787895, 0.0, 0.0, -0.119884092]
_LEFT_ARM = slice(4, 11)  # left_joint1..7 in the manifest row
_LEFT_GRIPPER = 11
_OPEN, _CLOSED = 0.6, 0.0  # upstream expert.yaml open_rad / closed_rad
_MAX_FINGER_PENETRATION_M = 0.006


def _rollout(**opts: Any) -> _GroceryStoreRollout:
    from openral_sim import SCENES

    path = _ROOT / "scenes/sim/openamrobot_v2_upstream_grocery_store.yaml"
    sc = SimScene.from_yaml(str(path))
    scene = sc.scene.model_copy(
        update={
            "backend_options": {**(sc.scene.backend_options or {}), **opts},
            "cameras": ["head_camera"],
            "observation_width": 64,
            "observation_height": 48,
        }
    )
    env = SimEnvironment(
        robot_id="openamrobot_v2_upstream",
        scene=scene,
        task=sc.task,
        vla=VLASpec(id="zero", weights_uri="zero", device="cpu"),
        seed=0,
    )
    return cast("_GroceryStoreRollout", SCENES.get("grocery_store")(env))


def _ik(r: _GroceryStoreRollout, pos: NDArray[Any], yaw: float, q0: NDArray[Any]) -> NDArray[Any]:
    """Left-arm joints putting the grasp frame at ``pos`` facing ``yaw`` (x ahead, z up)."""
    import mujoco

    model, data = r.mujoco_handles()
    ik = mujoco.MjData(model)
    ik.qpos[:] = data.qpos
    names = [f"openarm_left_joint{i}" for i in range(1, 8)]
    qadr = [int(model.joint(n).qposadr[0]) for n in names]
    vadr = [int(model.joint(n).dofadr[0]) for n in names]
    lo = np.array([model.joint(n).range[0] for n in names]) + 1e-3
    hi = np.array([model.joint(n).range[1] for n in names]) - 1e-3
    frame = model.body("openarm_left_grasp_frame").id
    c, s = math.cos(yaw), math.sin(yaw)
    target = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    jp, jr = np.zeros((3, model.nv)), np.zeros((3, model.nv))
    ik.qpos[qadr] = q0
    for _ in range(300):
        mujoco.mj_kinematics(model, ik)
        mujoco.mj_comPos(model, ik)
        rot = ik.xmat[frame].reshape(3, 3)
        err = np.concatenate(
            [pos - ik.xpos[frame], 0.5 * sum(np.cross(rot[:, k], target[:, k]) for k in range(3))]
        )
        if np.linalg.norm(err[:3]) < 5e-4 and np.linalg.norm(err[3:]) < 5e-3:
            return np.asarray(ik.qpos[qadr]).copy()
        mujoco.mj_jacBody(model, ik, jp, jr, frame)
        jac = np.vstack([jp[:, vadr], jr[:, vadr]])
        ik.qpos[qadr] = np.clip(
            ik.qpos[qadr] + jac.T @ np.linalg.solve(jac @ jac.T + 1e-4 * np.eye(6), err), lo, hi
        )
    pytest.fail(f"IK did not reach {pos} at yaw {yaw:.3f}")


def _smooth(points: list[NDArray[Any]], steps: int) -> NDArray[Any]:
    pts = np.array(points)
    along = (1 - np.cos(np.pi * np.arange(1, steps + 1) / steps)) / 2 * (len(pts) - 1)
    return np.stack([np.interp(along, np.arange(len(pts)), col) for col in pts.T], axis=1)


def _finger_penetration(r: _GroceryStoreRollout) -> float:
    model, data = r.mujoco_handles()
    product = model.body("target_product").id
    fingers = {model.body(f"openarm_left_ee_link{k}").id for k in (1, 2)}
    deepest = 0.0
    for c in data.contact[: data.ncon]:
        bodies = {int(model.geom_bodyid[c.geom1]), int(model.geom_bodyid[c.geom2])}
        if product in bodies and bodies & fingers:
            deepest = max(deepest, -float(c.dist))
    return deepest


def test_scripted_grasp_lifts_and_holds_the_product() -> None:
    r = _rollout(product_pose=_TRAIN_00000)
    try:
        obs = r.reset(seed=0)
        assert obs["state"].shape == (20,)
        assert obs["images"]["head_camera"].shape == (48, 64, 3)
        model, data = r.mujoco_handles()
        pose = data.xpos[model.body("target_product").id].copy()
        w, z = _TRAIN_00000[3], _TRAIN_00000[6]
        yaw = math.atan2(2 * w * z, 1 - 2 * z * z)
        ahead, up = np.array([math.cos(yaw), math.sin(yaw), 0.0]), np.array([0.0, 0.0, 1.0])
        grasp = pose + 0.035 * up  # expert.yaml grasp_above_centre_m
        bent = np.array([-0.5, 0.0, 0.0, 1.6, 0.0, -0.5, 0.0])  # expert.py IK_START
        via = _ik(r, np.array([0.59, 0.16, 0.93]), 0.0, bent)
        approach, q = [], via
        for f in np.linspace(0.0, 1.0, 21):
            q = _ik(r, grasp - (1 - f) * 0.08 * ahead, yaw, q)
            approach.append(q)
        lift = []
        for f in np.linspace(0.0, 1.0, 21):
            q = _ik(r, grasp + f * 0.05 * up, yaw, q)
            lift.append(q)
        home = obs["state"][_LEFT_ARM].astype(np.float64)
        # expert.yaml phase_s (via 3.0, pregrasp 1.5, approach 1.5, close 1.0, raise 2.7) at 30 Hz.
        plan = [
            (_smooth([home, via], 90), _OPEN),
            (_smooth([via, approach[0]], 45), _OPEN),
            (_smooth(approach, 45), _OPEN),
            (_smooth([approach[-1]], 30), _CLOSED),
            (_smooth(lift, 81), _CLOSED),
            (_smooth([lift[-1]], 60), _CLOSED),
        ]
        row = obs["state"].astype(np.float64)
        deepest, result, held_ticks = 0.0, None, 0
        for joints, grip in plan:
            for target in joints:
                row[_LEFT_ARM], row[_LEFT_GRIPPER] = target, grip
                result = r.step(row.astype(np.float32))
                deepest = max(deepest, _finger_penetration(r))
                held_ticks = held_ticks + 1 if result.info["held_s"] > 0 else 0
                if result.terminated:
                    break
            if result is not None and result.terminated:
                break
        assert result is not None
        assert result.info["is_success"], result.info
        assert result.terminated and r.task_success()
        assert result.info["lift_m"] >= 0.03
        # The stiff product contacts keep the fingers out of it (26 mm at MuJoCo's defaults).
        assert deepest < _MAX_FINGER_PENETRATION_M, deepest
        assert held_ticks == 30  # hold_s 1.0 at 30 Hz: not on a first touch
        # An idle tick holds the last targets: the hold goes on in sim time.
        held = r._held_s
        for _ in range(5):
            assert r.idle_step(0.1)
        assert r._held_s == pytest.approx(held + 0.5, abs=1e-3)
        assert r.task_success()
        # A hold first seen on a short idle tick is credited what physics advanced, no more.
        r._held_since, r._held_s = None, 0.0
        assert r.idle_step()  # one physics step
        assert r._held_s == pytest.approx(float(model.opt.timestep), abs=1e-9)
        assert not r.task_success()
        # A longer idle tick is judged every control period, not once at its end.
        r._held_since, r._held_s = None, 0.0
        assert r.idle_step(0.1)
        assert r._held_s == pytest.approx(0.1, abs=2e-3)
        # The product is lost between commands: the hold is over, and does not come back.
        joint = int(model.jnt_qposadr[model.body("target_product").jntadr[0]])
        data.qpos[joint + 2] += 0.5
        assert r.idle_step(0.01)
        assert not r.task_success()
        assert r._held_s == 0.0
    finally:
        r.close()


def test_an_idle_deployment_shows_the_moving_scene() -> None:
    """``SimAttachedHAL`` serves the current frame after an idle tick, not the last command's."""
    from openral_hal.sim_attached import SimAttachedHAL

    above = [*_TRAIN_00000[:2], 1.15, *_TRAIN_00000[3:]]
    r = _rollout(product_pose=above, settle_s=0.0)
    hal = SimAttachedHAL(r, r._twin.description)
    try:
        hal.connect()
        falling = hal.read_images()["head_camera"].copy()
        assert hal.idle_step(0.2)
        shown = hal.read_images()["head_camera"].copy()
        assert not np.array_equal(shown, falling)
        np.testing.assert_array_equal(shown, r._observation()["images"]["head_camera"])
        assert hal.read_images()["head_camera"] is hal.read_images()["head_camera"]  # one render
    finally:
        hal.disconnect()
        r.close()
    assert r.read_images() == {}


def test_a_product_nobody_holds_is_no_success_however_short_the_hold() -> None:
    r = _rollout(product_pose=_TRAIN_00000, hold_s=1e-6)
    try:
        row = r.reset(seed=0)["state"].astype(np.float32)
        assert not r.task_success()
        assert not r.step(row).terminated
    finally:
        r.close()


def test_idle_arms_never_succeed() -> None:
    r = _rollout(product_pose=_TRAIN_00000)
    try:
        row = r.reset(seed=0)["state"].astype(np.float32)
        for _ in range(45):
            result = r.step(row)
            assert not result.info["is_success"]
            assert not result.terminated
        assert abs(result.info["lift_m"]) < 0.002  # resting in the tote
    finally:
        r.close()


@pytest.mark.parametrize("y", [0.1615, -0.1615])
def test_a_product_rests_in_each_robot_tote(y: float) -> None:
    """Dropped into a robot tote, the product settles on its floor (top 0.42 m), not through it."""
    r = _rollout(product_pose=[0.165, y, 0.55, 1.0, 0.0, 0.0, 0.0])
    try:
        row = r.reset(seed=0)["state"].astype(np.float32)
        for _ in range(60):
            r.step(row)
        m, d = r._twin.model, r._twin.data
        assert m is not None and d is not None
        z = float(d.xpos[m.body("target_product").id][2])
        assert z == pytest.approx(0.42 + 0.07, abs=0.002)  # half the 0.14 m product up
    finally:
        r.close()


def test_the_arms_start_in_the_roadmap_home_clear_of_the_totes() -> None:
    """The twin starts in the manifest's arms_down_pose, every arm geom clear of the totes.

    Conservative: each arm geom's bounding sphere against each tote box (robot geoms
    raise no contacts with each other, and mj_geomDistance misjudges mesh-box pairs).
    """
    r = _rollout(product_pose=_TRAIN_00000)
    try:
        state = r.reset(seed=0)["state"]
        description = r._twin.description
        assert description.arms_down_pose is not None
        names = [j.name for j in description.joints]
        for joint, value in description.arms_down_pose.items():
            assert state[names.index(joint)] == pytest.approx(value, abs=0.02), joint
        m, d = r._twin.model, r._twin.data
        assert m is not None and d is not None
        body = [m.body(m.geom_bodyid[g]).name for g in range(m.ngeom)]
        boxes = [g for g in range(m.ngeom) if body[g] in ("left_tote_link", "right_tote_link")]
        arms = [g for g in range(m.ngeom) if body[g].startswith("openarm_")]
        gap = min(
            float(
                np.linalg.norm(
                    np.maximum(
                        np.abs(d.geom_xmat[t].reshape(3, 3).T @ (d.geom_xpos[g] - d.geom_xpos[t]))
                        - m.geom_size[t],
                        0.0,
                    )
                )
                - m.geom_rbound[g]
            )
            for g in arms
            for t in boxes
        )
        assert gap > 0.05
    finally:
        r.close()


def test_base_targets_are_ignored() -> None:
    """The base slots of a row are unactuated: a target off the measured base is no error."""
    r = _rollout(product_pose=_TRAIN_00000)
    try:
        row = r.reset(seed=0)["state"].astype(np.float32)
        row[:3] += np.float32(0.1)  # the twin itself refuses a base target 0.05 off
        result = r.step(row)
        assert not result.info["is_success"]
    finally:
        r.close()


@pytest.mark.parametrize(
    "pose",
    [
        [10**400, 0, 0.9, 1, 0, 0, 0],  # too large for a float
        [0.77, 0.08, 0.9, 1e155, 0, 0, 0],  # MuJoCo squares it: inf, then a zero quaternion
    ],
)
def test_a_pose_mujoco_cannot_hold_is_a_config_error(pose: list[float]) -> None:
    from openral_core.exceptions import ROSConfigError
    from openral_hal._openamrobot_v2_assets import compose_openamrobot_v2_grocery_store_mjcf

    with pytest.raises(ROSConfigError, match="product_pose"):
        compose_openamrobot_v2_grocery_store_mjcf(product_pose=pose)


def test_start_pose_is_seeded_and_inside_upstreams_region() -> None:
    r = _rollout()
    try:
        model, data = r.mujoco_handles()
        product = model.body("target_product").id
        starts = []
        for seed in (3, 3, 4):
            r.reset(seed=seed)
            starts.append(data.xpos[product].copy())
        np.testing.assert_allclose(starts[0], starts[1])
        assert not np.allclose(starts[0], starts[2])
        for x, y, _ in starts:
            assert 0.75 - 0.005 - 0.005 <= x <= 0.75 + 0.03 + 0.005  # settle drift
            assert 0.16 - 0.11 - 0.005 <= y <= 0.16 + 0.01 + 0.005
    finally:
        r.close()
