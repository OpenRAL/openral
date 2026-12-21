"""Robot-agnostic, URDF-driven Isaac Sim scene for the sidecar.

Runs under the Isaac Sim py3.11 venv only; imported by ``isaac_sidecar.py`` AFTER
``SimulationApp`` is live (every import here needs a running Kit app).

The only sidecar scene: it honours the forwarded ``--robot`` — it imports the manifest robot's URDF (``isaacsim.asset.importer.urdf``)
and wires joints/sensors/control from a plain-JSON "isaac robot spec" the
openral-side backend marshals across the venv boundary (the sidecar cannot
import ``openral_core``).

Control is by ABSOLUTE targets, the same meaning ``SimAttachedHAL`` sends: one
slot per non-base manifest joint in manifest order (arm in rad, grippers in their
end effector's ``command_convention``, mapped onto the URDF finger by
``manifest_to_urdf_gripper``;
NaN = hold), then the base twist (vx, vy, wz) for a planar base: integrated and
teleported (a kinematic base), or, for a differential base whose URDF declares a Gazebo
``DiffDrive``, ramped into speeds of those wheels on a floating articulation. The openral
side packs typed actions into it by name
(``openral_sim.backends.isaac_sim.pack_isaac_action``).

The world around the robot is either the built-in bring-up stage (ground plane,
plus a few obstacle boxes when the robot has a lidar) or an **environment USD**
(``environment_usd``, from the deploy scene's ``scene.assets_uri``) referenced
under ``/World/environment`` — a warehouse, an office, any stage that carries
its own floor collider and lights. The robot is placed at ``spawn_pose``
(x, y, z, yaw — from the deploy scene's ``base_pose``); a mobile base's
odometry is relative to that spawn, as on a real robot.

Robot-spec contract (built by ``openral_sim.backends.isaac_sim._build_robot_spec``)::

    {
      "robot_id": str,
      "urdf_path": str,                  # resolved absolute path to the URDF file
      "fix_base": bool,                  # pin the root (True for a fixed arm)
      "ros_package_paths": [{"name", "path"}],      # package:// roots for the meshes
      "joints": [{"name", "role", "joint_type", "urdf_name"}],  # manifest order
      "grippers": [{"name", "leader", "closed", "open", "manifest_closed",
                    "manifest_open", "command_closed", "command_open",
                    "followers": [{"dof", "multiplier", "offset"}]}],
      "base_joints": [str] | null,       # [forward, side, yaw] for a planar base
      "base_kinematics": str | null,
      "action": {"dim": int, "control_mode": "joint_position", "has_base": bool},
      "sensors": [{"name", "modality", "vla_feature_key", "frame_id",
                   "parent_frame", "intrinsics": {...}, "range_min_m",
                   "range_max_m", "n_channels"}],
      "camera_mounts": {sensor_name: {"link", "xyz", "quat_wxyz", "look_at", "axes"}},
                                       # optional; openral_sim...isaac_sim.IsaacCameraMount
      "initial_joint_positions": {manifest_joint: value},  # optional start pose
      "stage_objects": [{"name", "prim"}],  # rigid bodies inside the environment USD
      "link_attachments": [{"prim", "link", "carries", "collision_center"}],
                                       # environment prims a robot link carries; with
                                       # collision_center (its all-box collision's centre,
                                       # link frame) a prim whose bounds centre is over
                                       # _ATTACHMENT_POSE_TOLERANCE_M from it is refused
      "strip_xform_colliders": bool,     # drop CollisionAPI from Xform prims of the stage
      "dome_light": {"intensity", "color"} | null,  # for a stage that ships no lights
      "joint_effort_limits": {joint_regex: Nm},  # drive maxForce caps, fullmatch on joint name
      "gravity_compensation": {joint_regex: k},  # gravity feed-forward scale, fullmatch
      "physx_scene": {"friction_correlation_distance", "bounce_threshold"} | null,
      "collision_approximation": {link_regex: token},  # PhysX mesh approximation per link
      "link_box_colliders": {link: {"xyz", "half_extents"}},  # replace a link's colliders
      "rtx_settings": {carb_path: value},  # raw render settings, applied last
      "footprint_polygon": [[x, y]] | null,  # base footprint (base_frame), robot overlap check
    }

Several robots share one stage (``IsaacManifestScene.build_all``, openral-pro#99): one scene
object per robot, the first owning the world (its spec's environment, lights, physics and
render settings, and the objects all share). A named robot sits at ``/World/robots/<name>``;
the one robot of a single-robot scene keeps its ``/<robot_id>`` prim.
"""

from __future__ import annotations

import math
import time
from collections import deque
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from _isaac_scene_base import (
    IsaacSceneBase,
    add_overview_camera,
    finish_overview_camera,
    physics_dt_for,
)
from numpy.typing import NDArray

# Joint drive gains applied when the Isaac >= 6 URDF importer converts the robot
# (URDFs carry no drive gains; without them the arm sags under gravity within a
# few steps). Revolute: Nm/rad, Nm*s/rad; prismatic: N/m, N*s/m.
# ponytail: one gain for every joint; per-joint gains from the manifest if a
# heavy arm sags or a light one rings.
_DRIVE_STIFFNESS = 1000.0
_DRIVE_DAMPING = 100.0


def drive_gain_overrides(
    joint_drive_gains: dict[str, list[float]] | None,
) -> tuple[dict[str, float], dict[str, float]]:
    """The importer's per-joint ``(stiffness, damping)`` pattern dicts.

    ``joint_drive_gains`` is the spec's URDF joint-name regex -> ``[kp, kd]``
    (``IsaacSimOptions.joint_drive_gains``). The importer applies patterns in
    order, later matches winning, so a catch-all default goes first and every
    joint no pattern names keeps the stiff default.

    Example:
        >>> s, d = drive_gain_overrides({"joint[12]$": [70.0, 2.75]})
        >>> s
        {'.*': 1000.0, 'joint[12]$': 70.0}
        >>> d
        {'.*': 100.0, 'joint[12]$': 2.75}
    """
    gains = joint_drive_gains or {}
    stiffness = {".*": _DRIVE_STIFFNESS, **{p: float(kp) for p, (kp, _kd) in gains.items()}}
    damping = {".*": _DRIVE_DAMPING, **{p: float(kd) for p, (_kp, kd) in gains.items()}}
    return stiffness, damping


def gravity_feed_forward_dofs(
    scales: dict[str, float] | None, dof_names: list[str]
) -> list[tuple[int, float]]:
    """``(DOF index, k)`` for every DOF a ``gravity_compensation`` pattern fullmatches.

    Patterns apply in order, later matches winning, like ``joint_drive_gains``. A
    pattern that matches no DOF is refused: a manifest joint name (``left_joint4``)
    written where the URDF name (``openarm_left_joint4``) belongs would otherwise switch
    the feed-forward off without a word.

    Example:
        >>> gravity_feed_forward_dofs(
        ...     {"arm_j.*": 1.0, "arm_j2": 0.0}, ["base_x", "arm_j1", "arm_j2"]
        ... )
        [(1, 1.0), (2, 0.0)]
    """
    import re

    scales = scales or {}
    unmatched = [p for p in scales if not any(re.fullmatch(p, n) for n in dof_names)]
    if unmatched:
        raise RuntimeError(
            f"gravity_compensation patterns {unmatched} match no DOF of the imported robot "
            f"(URDF joint names: {dof_names})"
        )
    pairs: list[tuple[int, float]] = []
    for i, name in enumerate(dof_names):
        k = None
        for pattern, value in scales.items():
            if re.fullmatch(pattern, name):
                k = float(value)
        if k is not None:
            pairs.append((i, k))
    return pairs


# Largest hold correction (rad) `_after_warmup` accepts on a held DOF. Healthy OpenAMRobot
# scenes measured at most 0.0825 rad over about 600 spawns; issue #833's robot, its tote
# embedded in its own lift column, needed 0.4675 rad on `openarm_left_joint1` (and turned
# its free wheels 1.9 rad, which the check skips).
_MAX_HOLD_CORRECTION_RAD = 0.25


def check_reset_hold(
    robot: str,
    correction: Sequence[float],
    dof_names: Sequence[str],
    not_held: Collection[str] = (),
) -> None:
    """Refuse a robot whose drives needed more than ``_MAX_HOLD_CORRECTION_RAD`` to hold.

    ``correction`` is ``|hold target - reset pose|`` per DOF after ``_after_warmup``.
    Gravity alone moves it by hundredths of a radian; a link shoved by a collider
    (an attached prim overlapping the robot) needs far more, and the arm then
    vibrates through the whole episode with nothing pointing at the cause.
    ``not_held`` names the DOFs no position drive holds to the target (velocity-driven
    wheels, mimic followers re-aimed at the measured leader): their entry is no
    correction and is skipped. A prismatic DOF's entry is in metres.

    Example:
        >>> check_reset_hold("amr", [0.0, 0.08, 3.0], ["lift", "joint1", "wheel"], {"wheel"})
    """
    held = [i for i, n in enumerate(dof_names) if n not in not_held]
    if not held:
        return
    worst = max(held, key=lambda i: correction[i])
    if correction[worst] > _MAX_HOLD_CORRECTION_RAD:
        raise RuntimeError(
            f"robot {robot!r} cannot hold its reset pose: joint {dof_names[worst]!r} needed "
            f"a {correction[worst]:.4f} hold correction (bound {_MAX_HOLD_CORRECTION_RAD}; "
            "rad, or m for a prismatic joint). It is probably jammed against something at "
            "spawn, e.g. an attached prim such as a tote overlapping the robot, or its reset "
            "pose is outside a joint limit."
        )


# Coulomb friction of the robot's finger colliders. The URDF importer authors no physics
# material, so the fingers get PhysX's default (~0.5) and a lifted object slips out of a
# closed, stalled jaw (Isaac i58/i59: jaw squeezing at its 7 Nm effort cap, can sliding).
# Rubber-pad order of magnitude; combined with the object's material by max, so a default
# 0.5 prop is gripped at this value.
_FINGER_FRICTION = 1.0
# Every camera's clipping range (m). Isaac's default near plane is 1 stage unit,
# 1 m here: it blanked every surface closer than a metre, in RGB and in depth (an
# all-inf depth image, so no cloud at all at tabletop range).
_CAM_NEAR_M = 0.01
_CAM_FAR_M = 100.0
# Self-occlusion handling for the lidar fan, mirroring the MuJoCo sibling
# (`openral_sim.backends.robocasa._LASER_MAX_SELF_SKIPS` / `_LASER_SELF_SKIP_EPS_M`).
# A beam may terminate on the robot's own body (chassis / wheels / arm column);
# we re-cast past each such hit. This caps how many self-layers one beam steps
# through before giving up and reading `range_max_m`. 8 covers chassis + arm
# links with margin.
_SCAN_MAX_SELF_SKIPS = 8
# Nudge (m) added past a self-hit before re-casting, so the next ray does not
# re-detect the surface it just exited.
_SCAN_SELF_SKIP_EPS_M = 1e-3


def map_dof_to_manifest(
    values: NDArray[np.float32],
    *,
    dof_index: dict[str, int],
    manifest_joints: list[dict[str, Any]],
    grippers: list[dict[str, Any]],
    base_values: list[float] | None = None,
    base_joints: list[str] | None = None,
    rates: bool = False,
) -> NDArray[np.float32]:
    """Map an Isaac articulation DOF vector to the full manifest joint order.

    Per manifest joint: a base joint reads ``base_values`` (not a URDF DOF); an
    arm joint reads its URDF DOF (``urdf_name``); a gripper reads its leader
    finger DOF, mapped linearly from the URDF ``closed``/``open`` targets onto
    the manifest's own range (a normalised ``[0, 1]`` Panda width, the OpenArm
    jaw angle) so ``/joint_states`` stays inside the manifest limits; anything
    unresolved is ``0.0``. ``rates=True`` maps velocities (scale only, no offset).

    Returns:
        Vector in ``manifest_joints`` order, for ``SimAttachedHAL.read_state``
        to index against ``description.joints``.
    """
    v = np.asarray(values, dtype=np.float32).reshape(-1)
    base_idx = {name: i for i, name in enumerate(base_joints or [])}
    by_gripper = {str(g["name"]): g for g in grippers}
    bv = base_values or []
    out: list[float] = []
    for j in manifest_joints:
        name = str(j.get("name", ""))
        if name in base_idx and base_idx[name] < len(bv):
            out.append(float(bv[base_idx[name]]))
            continue
        idx = dof_index.get(str(j.get("urdf_name")))
        if idx is None or idx >= v.shape[0]:
            out.append(0.0)
            continue
        g = by_gripper.get(name)
        if g is None:
            out.append(float(v[idx]))
            continue
        if g.get("curve"):
            m_pts, u_pts = _curve_by_urdf(g["curve"])
            u = float(v[idx])
            if rates:
                du = 1e-4  # local slope dm/du at the current finger position
                q = float(np.asarray(values, dtype=np.float32).reshape(-1)[idx])
                slope = (np.interp(q + du, u_pts, m_pts) - np.interp(q - du, u_pts, m_pts)) / (
                    2 * du
                )
                out.append(u * float(slope))
            else:
                out.append(float(np.interp(u, u_pts, m_pts)))
            continue
        span = float(g["open"]) - float(g["closed"])
        scale = (float(g["manifest_open"]) - float(g["manifest_closed"])) / span if span else 0.0
        if rates:
            out.append(float(v[idx]) * scale)
        else:
            out.append(float(g["manifest_closed"]) + (float(v[idx]) - float(g["closed"])) * scale)
    return np.asarray(out, dtype=np.float32)


def _yaw_quat(yaw: float) -> NDArray[np.float64]:
    """``(w, x, y, z)`` quaternion of a rotation by ``yaw`` about world z."""
    return np.array([np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)])


def _rpy_quat(roll: float, pitch: float, yaw: float) -> NDArray[np.float64]:
    """``(w, x, y, z)`` of fixed-axis roll about x, then pitch about y, then yaw about z.

    The URDF ``rpy`` convention, ``R = Rz(yaw)·Ry(pitch)·Rx(roll)``.

    Example:
        >>> import numpy as np
        >>> np.allclose(_rpy_quat(0.0, 0.0, 0.3), _yaw_quat(0.3))
        True
        >>> np.round(_rpy_quat(np.pi / 2, 0.0, 0.0), 4).tolist()
        [0.7071, 0.7071, 0.0, 0.0]
    """
    cr, sr = np.cos(roll / 2), np.sin(roll / 2)
    cp, sp = np.cos(pitch / 2), np.sin(pitch / 2)
    cy, sy = np.cos(yaw / 2), np.sin(yaw / 2)
    return np.array(
        [
            cr * cp * cy + sr * sp * sy,
            sr * cp * cy - cr * sp * sy,
            cr * sp * cy + sr * cp * sy,
            cr * cp * sy - sr * sp * cy,
        ]
    )


def _quat_mul(a: NDArray[np.float64], b: NDArray[np.float64]) -> NDArray[np.float64]:
    """Hamilton product ``a ⊗ b`` of ``(w, x, y, z)`` quaternions.

    Example:
        >>> import numpy as np
        >>> np.allclose(_quat_mul(_yaw_quat(0.2), _yaw_quat(0.3)), _yaw_quat(0.5))
        True
    """
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return np.array(
        [
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ]
    )


def _quat_rotate(q: NDArray[np.float64], v: NDArray[np.float64]) -> NDArray[np.float64]:
    """Rotate ``v`` by the ``(w, x, y, z)`` quaternion ``q`` (``q ⊗ v ⊗ q*``).

    Example:
        >>> import numpy as np
        >>> np.round(_quat_rotate(_yaw_quat(np.pi / 2), np.array([1.0, 0.0, 0.0])), 6).tolist()
        [0.0, 1.0, 0.0]
    """
    conj = np.array([q[0], -q[1], -q[2], -q[3]])
    return _quat_mul(_quat_mul(q, np.array([0.0, *v])), conj)[1:]


def object_up_axis(roll: float, pitch: float) -> NDArray[np.float64]:
    """The object-frame axis pointing up (world +z) at a declared roll/pitch.

    "Upright" in ``placement_grade`` means this axis still points up, so an asset
    authored lying down and stood up by its declared roll is upright standing.

    Example:
        >>> import numpy as np
        >>> np.round(object_up_axis(0.0, 0.0), 6).tolist()
        [0.0, 0.0, 1.0]
        >>> np.round(object_up_axis(np.pi / 2, 0.0), 6).tolist()
        [0.0, 1.0, 0.0]
    """
    q = _rpy_quat(roll, pitch, 0.0)
    return _quat_rotate(np.array([q[0], -q[1], -q[2], -q[3]]), np.array([0.0, 0.0, 1.0]))


def _in_box(p: NDArray[np.float64], box: dict[str, Any]) -> bool:
    """Whether ``p`` (world) lies in ``box``: world ``min``/``max``, or local ones under a
    ``world_from_box`` pose (``placement_boxes_at``)."""
    if "world_from_box" in box:
        pose = np.asarray(box["world_from_box"], dtype=np.float64)
        p = pose[:3, :3].T @ (np.asarray(p, dtype=np.float64) - pose[:3, 3])
    return all(lo <= v <= hi for v, lo, hi in zip(p, box["min"], box["max"], strict=True))


def region_frame_quat(
    q_now: Sequence[float] | NDArray[np.float64],
    q_nominal: Sequence[float] | NDArray[np.float64],
    declared_yaw: float,
) -> NDArray[np.float64]:
    """The ``(w, x, y, z)`` frame a ``relative_to`` region turns with: ``q_now ⊗ q_nominal⁻¹ ⊗
    yaw(declared_yaw)``.

    ``q_nominal`` is the reference body's orientation at its declared pose (asset-internal
    rotations and a declared roll/pitch included), so at that pose the region sits at the
    declared yaw about world z and then follows every turn and tilt of the object since.
    A stage object declares no yaw (0): its region starts on the world axes.

    Example:
        >>> lying = _rpy_quat(np.pi / 2, 0.0, 0.3)  # authored lying down, declared yaw 0.3
        >>> np.round(region_frame_quat(lying, lying, 0.3), 6).tolist() == np.round(
        ...     _yaw_quat(0.3), 6
        ... ).tolist()
        True
        >>> turned = _quat_mul(_yaw_quat(0.5), lying)  # then turned 0.5 rad about world z
        >>> round(_quat_angle(region_frame_quat(turned, lying, 0.3), _yaw_quat(0.8)), 6)
        0.0
    """
    qn = np.asarray(q_nominal, dtype=np.float64)
    qn = np.array([qn[0], -qn[1], -qn[2], -qn[3]]) / float(np.dot(qn, qn))
    return _quat_mul(_quat_mul(np.asarray(q_now, dtype=np.float64), qn), _yaw_quat(declared_yaw))


def placement_boxes_at(
    placement: dict[str, Any],
    positions: Mapping[str, Sequence[float]],
    orientations: Mapping[str, Sequence[float] | NDArray[np.float64]] | None = None,
) -> dict[str, Any]:
    """``placement`` with each ``relative_to`` box posed at its reference object now.

    A box carrying ``relative_to`` (``IsaacPlacementRegion.relative_to``) is authored in
    that object's frame; ``positions`` maps object names to their world centres now and
    ``orientations`` (when given, for every reference) to the ``(w, x, y, z)`` orientation
    of the box frame (``region_frame_quat``). With orientations a box keeps its local
    ``min``/``max`` and gains ``world_from_box`` (4x4 rows), so a turned holder turns its
    box; without them it is translated (world axes). World boxes pass through. Pure.

    Example:
        >>> on_plate = {"min": [-0.1, -0.1, -0.07], "max": [0.1, 0.1, 0.07], "relative_to": "plate"}
        >>> placement_boxes_at({"target": on_plate}, {"plate": [2.0, 1.0, 0.9]})["target"]["max"]
        [2.1, 1.1, 0.97]
        >>> slot = {"min": [-0.1, -0.01, 0.0], "max": [0.1, 0.01, 0.1], "relative_to": "rack"}
        >>> turned = placement_boxes_at(
        ...     {"target": slot}, {"rack": [0.0, 0.0, 0.0]}, {"rack": _yaw_quat(np.pi / 2)}
        ... )["target"]
        >>> (
        ...     _in_box(np.array([0.0, 0.05, 0.05]), turned),
        ...     _in_box(np.array([0.05, 0.0, 0.05]), turned),
        ... )
        (True, False)
    """

    def at(box: dict[str, Any]) -> dict[str, Any]:
        ref = box.get("relative_to")
        if not ref:
            return box
        c = [float(v) for v in positions[ref]]
        if orientations is not None:
            return {
                "min": list(box["min"]),
                "max": list(box["max"]),
                "world_from_box": pose_matrix(c, orientations[ref]).tolist(),
            }
        return {
            "min": [round(o + lo, 12) for o, lo in zip(c, box["min"], strict=True)],
            "max": [round(o + hi, 12) for o, hi in zip(c, box["max"], strict=True)],
        }

    posed = {
        **placement,
        "target": at(placement["target"]),
        "adjacent": [at(b) for b in placement.get("adjacent", [])],
    }
    if "also_targets" in placement:
        posed["also_targets"] = [at(b) for b in placement["also_targets"]]
    return posed


def _quat_angle(a: NDArray[np.float64], b: NDArray[np.float64]) -> float:
    """Rotation angle (rad) between two ``(w, x, y, z)`` unit quaternions.

    Example:
        >>> import numpy as np
        >>> round(_quat_angle(_yaw_quat(0.0), _yaw_quat(0.3)), 6)
        0.3
    """
    dot = abs(float(np.dot(a, b))) / (float(np.linalg.norm(a)) * float(np.linalg.norm(b)))
    return 2.0 * float(np.arccos(np.clip(dot, -1.0, 1.0)))


def grade_scores(grades: Iterable[Mapping[str, Any]]) -> dict[str, float]:
    """Grade name -> score for a rubric (``IsaacPlacementSuccess.grades``), plus ``fail`` 0.

    Example:
        >>> grade_scores([{"name": "in", "score": 1.0, "region": "target"}])
        {'in': 1.0, 'fail': 0.0}
    """
    return {str(g["name"]): float(g["score"]) for g in grades} | {"fail": 0.0}


def placement_grade(
    position: NDArray[np.float64],
    quat_wxyz: NDArray[np.float64],
    up_axis: NDArray[np.float64],
    placement: dict[str, Any],
    upright_tol_deg: float,
    grades: Sequence[Mapping[str, Any]],
) -> str:
    """Grade one resting object against a placement by the scene's rubric.

    ``placement`` is one entry of the spec's ``placements``: ``target`` (or any of its
    ``also_targets``) and ``adjacent`` boxes (``{"min": xyz, "max": xyz}``, world frame, or box-frame ones under
    a ``world_from_box`` pose: ``placement_boxes_at``). ``grades`` is the
    rubric (``IsaacPlacementSuccess.grades``: ``name``, ``score``, ``region`` =
    ``target`` / ``adjacent``, ``requires_upright``), tried in order; the object is
    upright when ``up_axis`` (``object_up_axis``) is within ``upright_tol_deg`` of
    world up. Returns the first matching grade's name, else ``fail``. Pure.

    Example:
        >>> import numpy as np
        >>> slot = {
        ...     "target": {"min": [0, 0, 0], "max": [1, 1, 1]},
        ...     "adjacent": [{"min": [0, 1, 0], "max": [1, 2, 1]}],
        ... }
        >>> rubric = [
        ...     {"name": "complete", "score": 1.0, "region": "target", "requires_upright": True},
        ...     {"name": "partial", "score": 0.5, "region": "target", "requires_upright": False},
        ...     {"name": "semi", "score": 0.25, "region": "adjacent", "requires_upright": False},
        ... ]
        >>> up, level = np.array([0.0, 0.0, 1.0]), np.array([1.0, 0.0, 0.0, 0.0])
        >>> placement_grade(np.array([0.5, 0.5, 0.5]), level, up, slot, 20.0, rubric)
        'complete'
        >>> placement_grade(np.array([0.5, 1.5, 0.5]), level, up, slot, 20.0, rubric)
        'semi'
        >>> aisle = {**slot, "also_targets": [{"min": [5, 0, 0], "max": [6, 1, 1]}]}
        >>> placement_grade(np.array([5.5, 0.5, 0.5]), level, up, aisle, 20.0, rubric)
        'complete'
        >>> on_side = _rpy_quat(np.pi / 2, 0.0, 0.0)
        >>> placement_grade(np.array([0.5, 0.5, 0.5]), on_side, up, slot, 20.0, rubric)
        'partial'
        >>> placement_grade(np.array([0.5, 0.5, 0.5]), on_side, up, slot, 20.0, rubric[:1])
        'fail'
    """
    up = _quat_rotate(
        np.asarray(quat_wxyz, dtype=np.float64), np.asarray(up_axis, dtype=np.float64)
    )
    tilt = float(np.degrees(np.arccos(np.clip(up[2] / np.linalg.norm(up), -1.0, 1.0))))
    upright = tilt <= upright_tol_deg
    pos = np.asarray(position, dtype=np.float64)
    inside = {
        "target": any(
            _in_box(pos, b) for b in (placement["target"], *placement.get("also_targets", ()))
        ),
        "adjacent": any(_in_box(pos, b) for b in placement.get("adjacent", ())),
    }
    for grade in grades:
        if inside[str(grade["region"])] and (upright or not grade.get("requires_upright")):
            return str(grade["name"])
    return "fail"


def episode_grade(
    grades: Sequence[str], scores: Mapping[str, float], some_placed: Mapping[str, Any] | None
) -> str:
    """The episode's grade: the worst placement's, or ``some_placed``'s name once at least one
    but not every placement rests at the success grade (``IsaacPlacementSuccess.some_placed``)
    and the worst would score lower.

    Example:
        >>> scores = {"complete": 1.0, "fail": 0.0, "partial": 0.5}
        >>> some = {"name": "partial", "score": 0.5}
        >>> episode_grade(["complete", "fail", "fail"], scores, some)
        'partial'
        >>> episode_grade(["complete", "complete"], scores, some)
        'complete'
        >>> (
        ...     episode_grade(["fail", "fail"], scores, some),
        ...     episode_grade(["complete", "fail"], scores, None),
        ... )
        ('fail', 'fail')
    """
    worst = worst_grade(grades, scores)
    success = max(scores, key=scores.__getitem__) if scores else "fail"
    if some_placed is None or worst == success or success not in grades:
        return worst
    if scores[worst] < float(some_placed["score"]):
        return str(some_placed["name"])
    return worst


def placement_candidates(
    placement: Mapping[str, Any], peer_carried: Collection[str], scoring_at_start: Collection[str]
) -> list[str]:
    """The objects ``placement`` grades the best of, for one robot.

    Without ``any_of``: its ``object``, exactly as ever. With ``any_of``: the pool
    (``object`` and ``any_of``) less the objects a peer robot's link attachments carry (that
    robot's own copies) and those already scoring when the goal started
    (``scoring_objects``: an earlier goal's). Empty: nothing is left for the goal to place.

    Example:
        >>> slot = {"object": "carton", "any_of": ["carton_b", "carton_2"]}
        >>> placement_candidates(slot, {"carton_b"}, {"carton"})
        ['carton_2']
        >>> placement_candidates(slot, {"carton_b"}, {"carton", "carton_2"})
        []
        >>> placement_candidates({"object": "carton"}, {"carton"}, {"carton"})
        ['carton']
    """
    names = [str(placement["object"]), *map(str, placement.get("any_of", ()))]
    if len(names) == 1:
        return names
    return [n for n in names if n not in peer_carried and n not in scoring_at_start]


def scoring_objects(
    placement: dict[str, Any],
    poses: Mapping[str, tuple[Any, Any]],
    up_axes: Mapping[str, NDArray[np.float64]],
    upright_tol_deg: float,
    grades: Sequence[Mapping[str, Any]],
) -> set[str]:
    """The objects of ``poses`` (name -> ``(position, quat_wxyz)``) that ``placement_grade``
    scores other than ``fail`` against ``placement`` (a target or an adjacent region) now.

    Example:
        >>> import numpy as np
        >>> slot = {
        ...     "target": {"min": [0, 0, 0], "max": [1, 1, 1]},
        ...     "adjacent": [{"min": [0, 1, 0], "max": [1, 2, 1]}],
        ... }
        >>> rubric = [{"name": "semi", "score": 0.25, "region": "adjacent"}]
        >>> level, up = np.array([1.0, 0.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0])
        >>> poses = {"a": ([0.5, 1.5, 0.5], level), "b": ([5.0, 5.0, 0.0], level)}
        >>> scoring_objects(slot, poses, {"a": up, "b": up}, 20.0, rubric)
        {'a'}
    """
    return {
        name
        for name, (pos, quat) in poses.items()
        if placement_grade(
            np.asarray(pos, dtype=np.float64),
            np.asarray(quat, dtype=np.float64),
            up_axes[name],
            placement,
            upright_tol_deg,
            grades,
        )
        != "fail"
    }


def worst_grade(grades: Iterable[str], scores: Mapping[str, float]) -> str:
    """The lowest-scoring grade under ``scores`` (``grade_scores``); ``fail`` for none.

    Example:
        >>> scores = {"complete": 1.0, "semi": 0.25, "fail": 0.0}
        >>> worst_grade(["complete", "semi"], scores), worst_grade([], scores)
        ('semi', 'fail')
    """
    return min(grades, key=scores.__getitem__, default="fail")


def settled(
    window: Sequence[tuple[float, NDArray[np.float64], NDArray[np.float64]]],
    settle_s: float,
    rest_speed_m_s: float,
    rest_turn_rad_s: float = math.inf,
) -> bool:
    """Whether an object's poses ``(t, position, quat_wxyz)`` over the last ``settle_s`` rest.

    At rest: the window spans ``settle_s`` and every pose in it stays within
    ``rest_speed_m_s * settle_s`` of the window's first one and within
    ``rest_turn_rad_s * settle_s`` of its orientation -- the speed bound averaged over the
    window, not per step. A steady drift or spin is judged as a per-step bound would judge
    it; a resting body's contact jitter is not (Spark 2026-11-02: a carton in its slot
    jittered 0.5 mm per 30 Hz tick, 16 mm/s apparent, yet stayed within 0.7 mm over every
    second, and a per-step timer never reached 1 s).

    Example:
        >>> q = np.array([1.0, 0.0, 0.0, 0.0])
        >>> still = [(i / 30, np.array([0.0007 * (i % 2), 0.0, 0.0]), q) for i in range(31)]
        >>> moving = [(i / 30, np.array([0.001 * i, 0.0, 0.0]), q) for i in range(31)]
        >>> settled(still, 1.0, 0.02), settled(moving, 1.0, 0.02), settled(still[:30], 1.0, 0.02)
        (True, False, False)
    """
    if not window or window[-1][0] - window[0][0] + 1e-9 < settle_s:
        return False
    _, p0, q0 = window[0]
    reach_m, turn_rad = rest_speed_m_s * settle_s, rest_turn_rad_s * settle_s
    return all(
        float(np.linalg.norm(p - p0)) <= reach_m and _quat_angle(q, q0) <= turn_rad
        for _, p, q in window
    )


def placement_reward(
    grade: str, last_step: bool, scores: Mapping[str, float], success_grade: str
) -> tuple[float, bool]:
    """``(reward, terminated)`` for an episode's current grade.

    The ``success_grade`` (the rubric's first level) ends the episode with its score;
    on the last step any other grade scores its credit under ``scores``; every other
    step scores 0.

    Example:
        >>> scores = {"complete": 1.0, "partial": 0.5, "semi": 0.25, "fail": 0.0}
        >>> placement_reward("complete", False, scores, "complete")
        (1.0, True)
        >>> (
        ...     placement_reward("semi", True, scores, "complete"),
        ...     placement_reward("partial", False, scores, "complete"),
        ... )
        ((0.25, False), (0.0, False))
    """
    if grade == success_grade:
        return scores[grade], True
    return (scores[grade] if last_step else 0.0), False


def _footprint(prim: Any, obj: dict[str, Any]) -> tuple[float, float, float, float]:
    """``(cx, cy, hx, hy)`` of a scene object's USD bounds after its roll/pitch, in its yawed frame."""
    from pxr import Usd, UsdGeom

    box = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"])
    rng_ = box.ComputeUntransformedBound(prim).ComputeAlignedRange()
    lo, hi = np.array(rng_.GetMin()), np.array(rng_.GetMax())
    corners = np.array(
        [
            [(lo, hi)[i][0], (lo, hi)[j][1], (lo, hi)[k][2]]
            for i in (0, 1)
            for j in (0, 1)
            for k in (0, 1)
        ]
    )
    cr, sr = np.cos(float(obj.get("roll", 0.0))), np.sin(float(obj.get("roll", 0.0)))
    cp, sp = np.cos(float(obj.get("pitch", 0.0))), np.sin(float(obj.get("pitch", 0.0)))
    rot = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]]) @ np.array(
        [[1, 0, 0], [0, cr, -sr], [0, sr, cr]]
    )
    xy = (corners @ rot.T)[:, :2]
    (x0, y0), (x1, y1) = xy.min(0), xy.max(0)
    return float((x0 + x1) / 2), float((y0 + y1) / 2), float((x1 - x0) / 2), float((y1 - y0) / 2)


def _rect_corners(
    x: float, y: float, yaw: float, rect: tuple[float, float, float, float]
) -> NDArray[np.float64]:
    """World ``(4, 2)`` corners of a footprint ``(cx, cy, hx, hy)`` (object frame) at ``x, y, yaw``."""
    cx, cy, hx, hy = rect
    local = np.array(
        [[cx + sx * hx, cy + sy * hy] for sx, sy in ((1, 1), (-1, 1), (-1, -1), (1, -1))]
    )
    c, s = np.cos(yaw), np.sin(yaw)
    return local @ np.array([[c, s], [-s, c]]) + (x, y)


def _rects_overlap(a: NDArray[np.float64], b: NDArray[np.float64], margin: float) -> bool:
    """Separating-axis test of two polygons ``(n, 2)``; ``margin`` (m) counts as contact.

    Exact for convex polygons. A concave one is tested as its convex hull (its projections
    are the hull's, and an axis from a notch edge separates only truly disjoint shapes), so
    a shape in its notch counts as an overlap: over-reported, never missed.
    """
    for quad in (a, b):
        for i in range(len(quad)):
            edge = quad[(i + 1) % len(quad)] - quad[i]
            axis = np.array([-edge[1], edge[0]]) / np.hypot(*edge)
            pa, pb = a @ axis, b @ axis
            if pa.max() + margin <= pb.min() or pb.max() + margin <= pa.min():
                return False
    return True


def overlapping_footprints(footprints: Mapping[str, NDArray[np.float64]]) -> list[list[str]]:
    """The pairs of robots whose world-frame base footprints (``(n, 2)``) overlap.

    A concave ``footprint_polygon`` is checked as its convex hull (``_rects_overlap``).

    Example:
        >>> square = np.array([[0.5, 0.5], [-0.5, 0.5], [-0.5, -0.5], [0.5, -0.5]])
        >>> overlapping_footprints({"b": square + (0.9, 0.0), "a": square, "c": square + (3, 0)})
        [['a', 'b']]
    """
    names = sorted(footprints)
    return [
        [a, b]
        for i, a in enumerate(names)
        for b in names[i + 1 :]
        if _rects_overlap(footprints[a], footprints[b], 0.0)
    ]


def sample_object_poses(
    objects: list[dict[str, Any]],
    footprints: list[tuple[float, float, float, float]],
    rng: np.random.Generator,
    *,
    margin_m: float = 0.002,
) -> list[tuple[float, float, float, str]]:
    """Per-reset ``(x, y, yaw, status)`` of each scene object, in order.

    ``objects`` are the sidecar's object dicts; one with a ``pose_noise`` block
    (``IsaacObjectPoseNoise``) draws truncated-normal offsets around its declared
    ``xyz``/``yaw`` (plus one ``yaw_offsets_deg`` entry, picked uniformly) until its
    ``footprints`` rectangle (object frame, ``(cx, cy, hx, hy)``) clears every object placed before it and stays inside
    ``keep_inside_xy`` by ``margin_m``. ``status``: ``"declared"`` (no noise),
    ``"sampled"``, or ``"declared_fallback"`` (``max_tries`` draws all rejected).
    Deterministic for a given ``rng`` state.

    Example:
        >>> import numpy as np
        >>> objs = [
        ...     {
        ...         "xyz": [0, 0, 0],
        ...         "yaw": 0.0,
        ...         "pose_noise": {
        ...             "xy_sigma_m": [0.01, 0.01],
        ...             "yaw_sigma_deg": 5.0,
        ...             "clip_sigma": 2.0,
        ...             "keep_inside_xy": None,
        ...             "max_tries": 10,
        ...         },
        ...     }
        ... ]
        >>> x, y, yaw, status = sample_object_poses(
        ...     objs, [(0, 0, 0.02, 0.02)], np.random.default_rng(0)
        ... )[0]
        >>> status, bool(abs(x) <= 0.02 and abs(y) <= 0.02 and abs(yaw) <= np.radians(10))
        ('sampled', True)
    """
    placed: list[NDArray[np.float64]] = []
    out: list[tuple[float, float, float, str]] = []
    for obj, rect in zip(objects, footprints, strict=True):
        x0, y0, yaw0 = float(obj["xyz"][0]), float(obj["xyz"][1]), float(obj.get("yaw", 0.0))
        noise = obj.get("pose_noise")
        pose = (x0, y0, yaw0, "declared")
        if noise:
            sigma = np.array(
                [*noise["xy_sigma_m"], np.radians(noise["yaw_sigma_deg"])], dtype=np.float64
            )
            clip, box = float(noise["clip_sigma"]), noise.get("keep_inside_xy")
            pose = (x0, y0, yaw0, "declared_fallback")
            for _ in range(int(noise["max_tries"])):
                z = rng.standard_normal(3)
                while np.any(np.abs(z) > clip):  # truncate by redrawing, never by clamping
                    bad = np.abs(z) > clip
                    z[bad] = rng.standard_normal(int(bad.sum()))
                x, y, yaw = np.array([x0, y0, yaw0]) + z * sigma
                offsets = noise.get("yaw_offsets_deg") or (0.0,)
                # One offset draws nothing, so existing seeds keep their layouts.
                pick = int(rng.integers(len(offsets))) if len(offsets) > 1 else 0
                yaw += np.radians(float(offsets[pick]))
                quad = _rect_corners(x, y, yaw, rect)
                if box is not None and (
                    np.any(quad < np.add(box[0], margin_m))
                    or np.any(quad > np.subtract(box[1], margin_m))
                ):
                    continue
                if any(_rects_overlap(quad, q, margin_m) for q in placed):
                    continue
                pose = (float(x), float(y), float(yaw), "sampled")
                break
        placed.append(_rect_corners(pose[0], pose[1], pose[2], rect))
        out.append(pose)
    return out


def oriented_box(
    frame_from_local: NDArray[np.float64],
    local_min: Sequence[float],
    local_max: Sequence[float],
) -> dict[str, list[float] | list[list[float]]]:
    """The oriented box a local axis-aligned range spans, expressed in another frame.

    ``frame_from_local`` is a 4x4 column-vector transform that may carry scale (a USD
    bound's matrix composed into the target frame); the box keeps the local axes,
    with the scale folded into its half-extents and removed from its rotation.

    Returns:
        ``{"center_m": [x, y, z], "rotation": 3x3 rows, "half_extents_m": [hx, hy, hz]}``.

    Example:
        >>> m = np.diag([2.0, 1.0, 1.0, 1.0])  # scale x by 2
        >>> m[:3, 3] = (1.0, 0.0, 0.5)
        >>> box = oriented_box(m, (-0.5, -0.5, -0.5), (0.5, 0.5, 0.5))
        >>> box["center_m"], box["half_extents_m"]
        ([1.0, 0.0, 0.5], [1.0, 0.5, 0.5])
    """
    lo = np.asarray(local_min, dtype=np.float64)
    hi = np.asarray(local_max, dtype=np.float64)
    linear = frame_from_local[:3, :3]
    scale = np.linalg.norm(linear, axis=0)
    scale[scale == 0.0] = 1.0
    center = linear @ ((lo + hi) / 2.0) + frame_from_local[:3, 3]
    return {
        "center_m": [round(float(v), 6) for v in center],
        "rotation": [[round(float(v), 9) for v in row] for row in linear / scale],
        "half_extents_m": [round(float(v), 6) for v in (hi - lo) / 2.0 * scale],
    }


def _base_box(
    base_from_world: NDArray[np.float64], box: dict[str, Any]
) -> dict[str, list[float] | list[list[float]]]:
    """A graded region (``placement_boxes_at``) as an ``oriented_box`` in the base frame.

    Example:
        >>> box = {"min": [-1, -1, 0], "max": [1, 1, 1], "world_from_box": np.eye(4).tolist()}
        >>> _base_box(np.eye(4), box)["center_m"]
        [0.0, 0.0, 0.5]
    """
    world_from_box = np.asarray(box.get("world_from_box", np.eye(4)), dtype=np.float64)
    return oriented_box(base_from_world @ world_from_box, box["min"], box["max"])


def pose_matrix(position: Any, quat_wxyz: Any) -> NDArray[np.float64]:
    """4x4 rigid transform from a position and a ``(w, x, y, z)`` quaternion (normalised).

    Example:
        >>> import numpy as np
        >>> np.round(pose_matrix((1.0, 2.0, 3.0), _yaw_quat(np.pi / 2)), 6).tolist()[0]
        [0.0, -1.0, 0.0, 1.0]
    """
    w, x, y, z = np.asarray(quat_wxyz, dtype=np.float64) / np.linalg.norm(quat_wxyz)
    out = np.eye(4)
    out[:3, :3] = [
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ]
    out[:3, 3] = np.asarray(position, dtype=np.float64)
    return out


def matrix_quat_wxyz(m: NDArray[np.float64]) -> NDArray[np.float64]:
    """The ``(w, x, y, z)`` unit quaternion of a 4x4 pose's rotation (Shepperd's method).

    Example:
        >>> import numpy as np
        >>> np.round(matrix_quat_wxyz(pose_matrix((0, 0, 0), _yaw_quat(np.pi / 2))), 6).tolist()
        [0.707107, 0.0, 0.0, 0.707107]
    """
    r = np.asarray(m, dtype=np.float64)[:3, :3]
    trace = float(np.trace(r))
    if trace > 0.0:
        s = 2.0 * np.sqrt(trace + 1.0)
        q = [0.25 * s, (r[2, 1] - r[1, 2]) / s, (r[0, 2] - r[2, 0]) / s, (r[1, 0] - r[0, 1]) / s]
    else:
        i = int(np.argmax(np.diag(r)))
        j, k = (i + 1) % 3, (i + 2) % 3
        s = 2.0 * np.sqrt(1.0 + r[i, i] - r[j, j] - r[k, k])
        v = [0.0, 0.0, 0.0]
        v[i] = 0.25 * s
        v[j] = (r[j, i] + r[i, j]) / s
        v[k] = (r[k, i] + r[i, k]) / s
        q = [(r[k, j] - r[j, k]) / s, *v]
    out = np.asarray(q, dtype=np.float64)
    return out / np.linalg.norm(out)


def prim_own_bounds(
    prim: Any,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:  # reason: pxr.Usd.Prim
    """``(min, max)`` of ``prim``'s geometry in its OWN frame (its transform not applied).

    The frame ``_capture_carried`` tests a carried object in. USD's ``ComputeLocalBound``
    is in the PARENT's frame: for a tote 0.9 m from its parent's origin it gave a box
    around x = 0.7..1.0 m while the cartons inside sit near x = 0 in the tote's frame,
    so nothing was ever carried (q5090, 2026-11-16).
    """
    from pxr import Usd, UsdGeom

    box = (
        UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"])
        .ComputeUntransformedBound(prim)
        .ComputeAlignedRange()
    )
    return (
        np.asarray(box.GetMin(), dtype=np.float64),
        np.asarray(box.GetMax(), dtype=np.float64),
    )


def attachment_local_pose(
    parent_from_world: NDArray[np.float64],
    world_from_link: NDArray[np.float64],
    link_from_prim: NDArray[np.float64],
) -> NDArray[np.float64]:
    """The local transform that holds a link attachment at its offset from its link.

    The prim's world pose is ``world_from_link @ link_from_prim``; its parent's inverse
    world pose turns that into the local transform its xform op takes.

    Example:
        >>> import numpy as np
        >>> lift = np.eye(4)  # the link, driven 2 m along x
        >>> lift[:3, 3] = (2.0, 0.0, 1.0)
        >>> tote = np.eye(4)  # authored 0.3 m ahead of it and 0.5 m below
        >>> tote[:3, 3] = (0.3, 0.0, -0.5)
        >>> attachment_local_pose(np.eye(4), lift, tote)[:3, 3].tolist()
        [2.3, 0.0, 0.5]
    """
    return np.asarray(parent_from_world @ world_from_link @ link_from_prim, dtype=np.float64)


# How far a link attachment's bounds centre may sit from its declared collision boxes' (#834).
# Measured in Isaac 6.1 (2026-12-12): the stock aisle totes sit 0.003 m off (one- and two-robot
# scenes, five prims); the #834 scene's misplaced tote sits 0.423 m off.
_ATTACHMENT_POSE_TOLERANCE_M = 0.05


def attachment_pose_offset_m(
    link_from_prim: NDArray[np.float64],
    local_bounds: tuple[NDArray[np.float64], NDArray[np.float64]],
    collision_center: Sequence[float] | None,
) -> float | None:
    """Distance from a link attachment's authored place to where its ``collision`` says it sits.

    Both are centres of axis-aligned boxes in the link frame: the prim's own-frame
    ``local_bounds`` moved by ``link_from_prim``, and ``collision_center``, its declared
    collision boxes' (``openral_core.collision_boxes_aabb``, sent by ``_environment_spec``).
    ``None`` with no centre (no collision, or not all boxes) or no geometry bounds (an empty
    prim's ``GfRange3d`` is inverted, min +FLT_MAX and max -FLT_MAX).

    Example:
        >>> import numpy as np
        >>> tote = np.eye(4)
        >>> tote[:3, 3] = (0.3, 0.0, -0.4)
        >>> bounds = (np.full(3, -0.1), np.full(3, 0.1))
        >>> round(attachment_pose_offset_m(tote, bounds, [0.3, 0.0, -0.4]), 6)
        0.0
        >>> attachment_pose_offset_m(tote, bounds, None) is None
        True
    """
    lo, hi = (np.asarray(b, dtype=np.float64) for b in local_bounds)
    if collision_center is None or not np.all(np.isfinite(np.r_[lo, hi])) or np.any(lo > hi):
        return None
    m = np.asarray(link_from_prim, dtype=np.float64)
    corners = np.array(np.meshgrid(*zip(lo, hi, strict=True))).reshape(3, -1)
    moved = m[:3, :3] @ corners + m[:3, 3:4]
    centre = (moved.min(axis=1) + moved.max(axis=1)) / 2.0
    return float(np.linalg.norm(centre - np.asarray(collision_center, dtype=np.float64)))


def attachment_pose_refused(offset_m: float | None) -> bool:
    """Whether ``attachment_pose_offset_m``'s answer refuses the prim: NaN refuses too.

    Example:
        >>> attachment_pose_refused(None), attachment_pose_refused(0.01)
        (False, False)
        >>> attachment_pose_refused(0.4), attachment_pose_refused(float("nan"))
        (True, True)
    """
    return offset_m is not None and not offset_m <= _ATTACHMENT_POSE_TOLERANCE_M


@dataclass
class LinkAttachment:
    """One ``link_attachments`` prim and what keeps it on its link (``_add_link_attachments``)."""

    prim: str
    link: str
    xform_op: Any  # pxr UsdGeom.XformOp; the sidecar's pxr is untyped
    parent_from_world: NDArray[np.float64]
    link_from_prim: NDArray[np.float64]
    root_from_link: NDArray[np.float64]
    # ``root_from_link`` as built (the reset pose): a reset restores it before re-posing,
    # since ``_follow_links`` keeps the last episode's (a raised lift's) until physics steps.
    reset_root_from_link: NDArray[np.float64] | None = None
    last_local: NDArray[np.float64] | None = None
    warned: bool = False
    carries: tuple[str, ...] = ()
    # Prim-local axis-aligned bounds (min, max): a carried object is captured only inside.
    local_bounds: tuple[NDArray[np.float64], NDArray[np.float64]] | None = None
    # Carried objects held rigidly now: name -> pose in the attachment prim's frame.
    held: dict[str, NDArray[np.float64]] = field(default_factory=dict)


def manifest_to_urdf_gripper(gripper: dict[str, Any], value: float) -> float:
    """A gripper slot's jaw position (manifest ``position_limits`` units) → its URDF target.

    Linear between the gripper's closed/open slot ends (``command_closed`` /
    ``command_open``: the manifest ends, ``_gripper_spec``) and its URDF closed/open
    targets, clamped to that travel — e.g. panda_mobile's jaw 0.0 → closed (0.0 m),
    1.0 → open (0.04 m); OpenArm's raw right jaw -0.785 → the URDF finger's -0.785. A
    command in the end effector's convention was converted before the slot (#864).

    Example:
        >>> g = {"closed": 0.0, "open": 0.04, "command_closed": 0.0, "command_open": 1.0}
        >>> manifest_to_urdf_gripper(g, 0.0), round(manifest_to_urdf_gripper(g, 1.0), 3)
        (0.0, 0.04)
    """
    span = float(gripper["command_open"]) - float(gripper["command_closed"])
    frac = (float(value) - float(gripper["command_closed"])) / span if span else 0.0
    frac = min(max(frac, 0.0), 1.0)
    if gripper.get("curve"):
        # Calibration curve (IsaacSimOptions.gripper_joint_curve): command -> manifest value
        # -> URDF finger target, piecewise linear.
        m_closed, m_open = float(gripper["manifest_closed"]), float(gripper["manifest_open"])
        m = m_closed + frac * (m_open - m_closed)
        pts = sorted(gripper["curve"])
        return float(np.interp(m, [p[0] for p in pts], [p[1] for p in pts]))
    closed, opened = float(gripper["closed"]), float(gripper["open"])
    return closed + frac * (opened - closed)


def _curve_by_urdf(curve: list[list[float]]) -> tuple[list[float], list[float]]:
    """A gripper calibration curve as ``(manifest values, URDF values)`` sorted by URDF value.

    Example:
        >>> _curve_by_urdf([[0.0, 0.0], [-0.28, -0.69], [-0.785, -0.785]])
        ([-0.785, -0.28, 0.0], [-0.785, -0.69, 0.0])
    """
    pts = sorted(curve, key=lambda p: p[1])
    return [float(p[0]) for p in pts], [float(p[1]) for p in pts]


@dataclass(frozen=True)
class FingerFrictionResult:
    """What :func:`apply_finger_friction` actually did, so the caller can log it honestly.

    Attributes:
        bound: Prim paths the pad material was bound to (finger links + instanced roots).
        missing_joints: Requested joint names that resolved to no USD joint with a ``body1``
            link (renamed or dropped by the importer) — their finger keeps PhysX's default.
        displaced: Descendant prims under a finger link that already carried their own
            ``physics``-purpose material binding; the pad overrides it.
        combine_max: ``True`` when the ``max`` friction combine was authored; ``False`` when
            the PhysX schema is unavailable and PhysX falls back to average combine.
    """

    bound: list[str]
    missing_joints: list[str]
    displaced: list[str]
    combine_max: bool


def recolor_robot_materials(
    stage: Any, robot_prim: str, colors: dict[str, list[float]]
) -> dict[str, list[float]]:
    """Set the diffuse colour of the robot's visual materials whose name matches a pattern.

    Upstream meshes carry their own materials (OpenArm's `.dae` "matte_black" is diffuse
    0.247, which renders mid-grey; the real plastic is near-black), so the colour has to be
    set after the URDF import. Only materials bound under ``robot_prim`` are touched; each
    ``fnmatch`` pattern is tested against the material prim's name, first match wins.
    Handles ``UsdPreviewSurface`` (``diffuseColor``) and OmniPBR MDL
    (``diffuse_color_constant``) shaders. Returns ``{material path: colour}``.
    """
    import fnmatch

    from pxr import Gf, Usd, UsdShade
    from scene_glb import diffuse_attrs

    def match(name: str) -> list[float] | None:
        return next((c for pat, c in colors.items() if fnmatch.fnmatch(name, pat)), None)

    root = stage.GetPrimAtPath(robot_prim)
    # The importer instances the visuals, so the bound materials are instance proxies,
    # which cannot be edited: walk the proxies, then de-instance only the instances that
    # hold a matching material; the rest (e.g. the collision geometry the finger pad binds)
    # stay instanced.
    paths = set()
    for prim in Usd.PrimRange(root, Usd.TraverseInstanceProxies()):
        mat, _rel = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()
        if mat and match(mat.GetPrim().GetName()) is not None:
            paths.add(mat.GetPath())
    for path in paths:
        _deinstance_to(stage, path)
    changed: dict[str, list[float]] = {}
    for path in sorted(paths, key=str):
        mat = UsdShade.Material(stage.GetPrimAtPath(path))
        rgb = match(mat.GetPrim().GetName())
        if rgb is None:
            continue
        # The interface input and every shader input, a connected one through its
        # source: setting a connected input's own value would be silently ignored.
        attrs = diffuse_attrs(mat, create=True)
        for attr in attrs:
            attr.Set(Gf.Vec3f(*rgb))
        if attrs:
            changed[str(path)] = list(rgb)
    return changed


def couple_finger_targets(
    target: NDArray[np.float32],
    q: NDArray[np.float32],
    grippers: list[dict[str, Any]],
    dof_index: dict[str, int],
    margin: float,
    qd: NDArray[np.float32] | None = None,
    stall_speed: float = 0.2,
) -> NDArray[np.float32]:
    """Limit each finger's closing target to ``margin`` past its partner's mirrored position.

    Emulates a jaw whose fingers share one motor (OpenArm): when either finger meets the
    object, the other can close at most ``margin`` further, so the pair stops together
    and an off-centre object is pushed to the middle instead of being pinned by one
    finger against the other. Opening is never limited. Positions are compared in leader
    units: a follower ``f = multiplier * leader + offset`` mirrors to
    ``(f - offset) / multiplier``. Returns a copy; ``target`` is untouched.

    With joint velocities ``qd``, a partner still closing faster than ``stall_speed``
    (rad/s, leader units) does not hold the other back, so two free fingers close at their
    drives' own speed instead of ``margin`` per step; only a partner stalled on the object
    holds the other at ``margin``.

    Example:
        >>> g = [
        ...     {
        ...         "leader": "f1",
        ...         "closed": 0.0,
        ...         "open": 0.785,
        ...         "followers": [{"dof": "f2", "multiplier": -1.0, "offset": 0.0}],
        ...     }
        ... ]
        >>> idx = {"f1": 0, "f2": 1}
        >>> cmd = np.array([0.0, 0.0], dtype=np.float32)  # close both
        >>> q = np.array([0.69, -0.04], dtype=np.float32)  # f1 stalled, f2 nearly shut
        >>> [round(float(v), 2) for v in couple_finger_targets(cmd, q, g, idx, 0.1)]
        [0.0, -0.59]
    """
    out = np.array(target, dtype=np.float32, copy=True)
    for g in grippers:
        lead = dof_index.get(str(g["leader"]))
        if lead is None:
            continue
        closed, opened = float(g["closed"]), float(g["open"])
        span = opened - closed
        if not span:
            continue

        def openness(x: float, span: float = span, closed: float = closed) -> float:
            return (x - closed) / span  # 0 = closed, 1 = open (leader units)

        def from_openness(o: float, span: float = span, closed: float = closed) -> float:
            return closed + o * span

        fingers = [(lead, 1.0, 0.0)] + [
            (dof_index[str(f["dof"])], float(f["multiplier"]), float(f["offset"]))
            for f in g.get("followers", [])
            if str(f["dof"]) in dof_index and float(f["multiplier"])
        ]
        if len(fingers) < 2:
            continue
        pos = [openness((float(q[i]) - off) / mul) for i, mul, off in fingers]
        if qd is not None:
            # Closing lowers openness; a partner still closing freely constrains nothing.
            pos = [
                -np.inf if float(qd[i]) / mul / span < -stall_speed / abs(span) else p
                for p, (i, mul, off) in zip(pos, fingers, strict=True)
            ]
        for k, (i, mul, off) in enumerate(fingers):
            partner = max(p for j, p in enumerate(pos) if j != k)
            want = openness((float(out[i]) - off) / mul)
            limit = partner - margin / abs(span)
            if want < limit:  # closing past the partner: hold at the margin
                out[i] = from_openness(limit) * mul + off
    return out


def apply_finger_friction(
    stage: Any,
    robot_prim: str,
    finger_joints: Iterable[str],
    friction: float = _FINGER_FRICTION,
) -> FingerFrictionResult:
    """Bind a high-friction physics material to the links the robot's finger joints drive.

    The URDF importer authors no physics material, so every collider gets PhysX's default
    friction and a gripped prop slips out when lifted. The finger links are found through
    the gripper joints (``grippers[].leader`` and ``followers[].dof`` in the robot spec),
    not by name: the OpenArm's finger colliders are ``openarm_*_ee_link1/2``, its
    ``finger_*`` prims are visuals. One shared material (static = dynamic = ``friction``,
    no restitution, ``max`` friction combine when the PhysX schema is available so a
    low-friction prop does not average the pad down) is bound for the ``physics`` purpose
    on each finger link and on every instanced root under it (the importer instances its
    collision geometry, and an instance proxy cannot take a binding).

    The binding is ``strongerThanDescendants``: the pad wins over any physics material
    already authored on a finger collider, so the friction the caller logs is the friction
    PhysX uses (``weakerThanDescendants`` would let a descendant's material silently win
    while the prim is still reported as bound). Descendants whose own binding is thereby
    replaced are returned in ``displaced`` for the caller to surface.

    Args:
        stage: The USD stage (``pxr.Usd.Stage``).
        robot_prim: The robot's root prim path.
        finger_joints: URDF names of the gripper joints (leaders and mimic followers).
        friction: Static and dynamic friction coefficient, ``> 0``.

    Returns:
        A :class:`FingerFrictionResult`. A partial match (``missing_joints`` non-empty)
        grips asymmetrically; no match at all leaves ``bound`` empty and creates no material.

    Raises:
        ValueError: On a non-positive or non-finite ``friction``.
    """
    import math

    if not (math.isfinite(friction) and friction > 0.0):
        raise ValueError(f"apply_finger_friction: friction {friction!r} must be finite and > 0")
    from pxr import Usd, UsdPhysics, UsdShade

    names = set(finger_joints)
    root = stage.GetPrimAtPath(robot_prim)
    links: set[str] = set()
    found: set[str] = set()
    for p in Usd.PrimRange(root):
        if p.GetName() in names and p.IsA(UsdPhysics.Joint):
            targets = UsdPhysics.Joint(p).GetBody1Rel().GetTargets()
            if targets:
                found.add(p.GetName())
                links.update(str(t) for t in targets)
    missing = sorted(names - found)
    pads: list[Any] = []
    displaced: list[str] = []
    for link in sorted(links):
        link_prim = stage.GetPrimAtPath(link)
        # Each robot's finger colliders are its own, not instance proxies of a prototype:
        # with two robots of one model in the world, the second robot's left fingers
        # shared the first robot's collider prototypes and touched nothing (openral-pro#99,
        # q5090 2026-11-21: zero contacts over a 60 s restock, the policy closing through
        # the carton; built first, the same robot gripped it).
        _deinstance(link_prim)
        pads.append(link_prim)
        pads.extend(p for p in Usd.PrimRange(link_prim) if p.IsInstance())
        displaced.extend(
            str(p.GetPath())
            for p in Usd.PrimRange(link_prim, Usd.TraverseInstanceProxies())
            if UsdShade.MaterialBindingAPI(p).GetDirectBinding("physics").GetMaterialPath()
        )
    if not pads:
        return FingerFrictionResult([], missing, [], combine_max=False)
    material = UsdShade.Material.Define(stage, "/World/Physics_Materials/finger_pad")
    physics = UsdPhysics.MaterialAPI.Apply(material.GetPrim())
    physics.CreateStaticFrictionAttr(friction)
    physics.CreateDynamicFrictionAttr(friction)
    physics.CreateRestitutionAttr(0.0)
    try:
        from pxr import PhysxSchema
    except ImportError:
        combine_max = False  # reported, not hidden: PhysX averages the pad with the prop
    else:
        PhysxSchema.PhysxMaterialAPI.Apply(material.GetPrim()).CreateFrictionCombineModeAttr("max")
        combine_max = True
    for pad in pads:
        UsdShade.MaterialBindingAPI.Apply(pad).Bind(
            material, UsdShade.Tokens.strongerThanDescendants, "physics"
        )
    return FingerFrictionResult(
        [str(p.GetPath()) for p in pads], missing, sorted(displaced), combine_max
    )


def mimic_follower_targets(
    target: NDArray[np.float32],
    q: NDArray[np.float32],
    grippers: list[dict[str, Any]],
    dof_index: dict[str, int],
) -> NDArray[np.float32]:
    """``target`` with every mimic follower re-aimed at the URDF mimic of its MEASURED leader.

    ``q`` is the measured DOF vector; a follower ``f`` gets ``multiplier * q[leader] +
    offset`` (``gripper_followers_track: "measured"``, the scene's ``_before_substep``).
    Every other DOF keeps its ``target``. Returns a copy.

    Example:
        >>> g = [{"leader": "a", "followers": [{"dof": "b", "multiplier": -1.0, "offset": 0.1}]}]
        >>> t = mimic_follower_targets(
        ...     np.array([0.5, 0.0, 9.0], np.float32),
        ...     np.array([0.2, 0.3, 1.0], np.float32),
        ...     g,
        ...     {"a": 0, "b": 1, "c": 2},
        ... )
        >>> [round(float(v), 3) for v in t]
        [0.5, -0.1, 9.0]
    """
    out = np.array(target, dtype=np.float32, copy=True)
    for g in grippers:
        lead = float(q[dof_index[g["leader"]]])
        for f in g["followers"]:
            out[dof_index[f["dof"]]] = float(f["multiplier"]) * lead + float(f["offset"])
    return out


def follower_velocity_caps(
    grippers: list[dict[str, Any]], caps: dict[str, float | None]
) -> dict[str, float]:
    """The raised velocity cap per mimic follower: ``|multiplier| x`` its leader's cap.

    ``caps`` holds each joint's imported cap (``None`` = none authored). Only followers whose
    cap is missing or below that are returned; a leader without a cap raises nothing
    (the scene's ``_match_follower_velocity_limits``).

    Example:
        >>> g = [
        ...     {
        ...         "leader": "f",
        ...         "followers": [
        ...             {"dof": "r", "multiplier": 1.0, "offset": 0.0},
        ...             {"dof": "d", "multiplier": -1.0, "offset": 0.0},
        ...             {"dof": "x", "multiplier": 0.5, "offset": 0.0},
        ...         ],
        ...     }
        ... ]
        >>> follower_velocity_caps(g, {"f": 286.5, "r": 28.6, "d": None, "x": 500.0})
        {'r': 286.5, 'd': 286.5}
    """
    out: dict[str, float] = {}
    for g in grippers:
        lead = caps.get(str(g["leader"]))
        if lead is None:
            continue
        for f in g["followers"]:
            name = str(f["dof"])
            want = abs(float(f["multiplier"])) * float(lead)
            have = caps.get(name)
            if have is None or have < want:
                out[name] = want
    return out


#: The velocity cap a joint whose URDF leaves the velocity unset gets (no cap in practice).
_UNSET_VELOCITY_CAP = 1.0e6


def urdf_unset_velocity_joints(urdf_text: str) -> set[str]:
    """Movable URDF joints whose velocity limit is unset: no ``<limit>``, no ``velocity``, or 0.

    The SolidWorks exporter writes ``velocity="0"`` for "unset" (the Metal's fingers);
    these are the only joints ``_uncap_zero_velocity_limits`` may lift.

    Example:
        >>> urdf = (
        ...     '<robot name="r">'
        ...     '<joint name="a" type="revolute"><limit velocity="0" effort="1"/></joint>'
        ...     '<joint name="b" type="prismatic"><limit velocity="2.0" effort="1"/></joint>'
        ...     '<joint name="c" type="continuous"/>'
        ...     '<joint name="d" type="fixed"/>'
        ...     '<transmission name="t"><joint name="b"/></transmission></robot>'
        ... )
        >>> sorted(urdf_unset_velocity_joints(urdf))
        ['a', 'c']
    """
    import xml.etree.ElementTree as ET

    out = set()
    for joint in ET.fromstring(urdf_text).findall("joint"):  # not <transmission><joint>
        if joint.attrib.get("type") in ("fixed", "floating", "planar"):
            continue
        limit = joint.find("limit")
        if limit is None or float(limit.attrib.get("velocity", "0") or 0.0) == 0.0:
            out.add(str(joint.attrib.get("name")))
    return out


# Wheel velocity-drive damping, N*m*s/rad: a tuning value (the twin's servo), not motor data.
_WHEEL_DAMPING = 1000.0
# Wheel hold at a zero twist, 1/s: the speed target per radian off the held angle. With
# the damping above that is a 2e4 N*m/rad hold, as a motor controller's zero-speed loop.
_WHEEL_HOLD_GAIN = 20.0
# A parked base's brake. Tire-on-floor traction (rubber on concrete, a calibration point,
# not robot data): the root's velocity change per substep is capped at mu * g * dt, so the
# arms' reaction never moves the base but a push harder than its grip (a peer robot) does.
_BRAKE_TRACTION = 0.8
_GRAVITY = 9.81
# The base latches once it moves slower than this (m/s, rad/s): a coasting base is braked by
# its wheels, never stopped dead.
_REST_SPEED = 0.01


def urdf_diff_drive(urdf_text: str) -> dict[str, Any] | None:
    """The URDF's own Gazebo ``DiffDrive`` declaration: its wheels, track, radius and ramp.

    Upstream robots declare their differential drive as a ``gz-sim-diff-drive-system``
    plugin in a ``<gazebo>`` block; the scene drives a ``base_kinematics: differential``
    base through those wheels when the URDF declares one. ``None`` without one.

    Example:
        >>> urdf = (
        ...     '<robot name="r"><gazebo><plugin name="gz::sim::systems::DiffDrive">'
        ...     "<left_joint>l</left_joint><right_joint>r</right_joint>"
        ...     "<wheel_separation>0.4</wheel_separation><wheel_radius>0.098</wheel_radius>"
        ...     "<max_linear_acceleration>0.5</max_linear_acceleration>"
        ...     "<max_angular_acceleration>1.0</max_angular_acceleration>"
        ...     "</plugin></gazebo></robot>"
        ... )
        >>> urdf_diff_drive(urdf)
        {'left': 'l', 'right': 'r', 'separation': 0.4, 'radius': 0.098, 'accel': (0.5, 1.0)}
        >>> urdf_diff_drive('<robot name="r"/>') is None
        True
    """
    import xml.etree.ElementTree as ET

    for plugin in ET.fromstring(urdf_text).iter("plugin"):
        if not str(plugin.attrib.get("name", "")).endswith("DiffDrive"):
            continue

        def num(tag: str, plugin: Any = plugin) -> float:
            text = plugin.findtext(tag)
            if text is None:
                raise ValueError(f"DiffDrive plugin has no <{tag}>")
            return float(text)

        return {
            "left": str(plugin.findtext("left_joint")),
            "right": str(plugin.findtext("right_joint")),
            "separation": num("wheel_separation"),
            "radius": num("wheel_radius"),
            "accel": (num("max_linear_acceleration"), num("max_angular_acceleration")),
        }
    return None


def urdf_caster_links(urdf_text: str, wheels: Iterable[str]) -> list[str]:
    """Links carrying a sphere collider on a fixed joint: the casters of a wheeled base.

    A swivel caster resists no direction; PhysX has no caster, so the scene gives these
    a frictionless material. ``wheels`` (the drive wheels' joint names) are excluded.

    Example:
        >>> urdf = (
        ...     '<robot name="r"><link name="b"/>'
        ...     '<link name="c"><collision><geometry><sphere radius="0.02"/></geometry>'
        ...     "</collision></link>"
        ...     '<link name="w"><collision><geometry><cylinder radius="0.1" length="0.05"/>'
        ...     "</geometry></collision></link>"
        ...     '<joint name="jc" type="fixed"><parent link="b"/><child link="c"/></joint>'
        ...     '<joint name="jw" type="continuous"><parent link="b"/><child link="w"/></joint>'
        ...     "</robot>"
        ... )
        >>> urdf_caster_links(urdf, ["jw"])
        ['c']
    """
    import xml.etree.ElementTree as ET

    root = ET.fromstring(urdf_text)
    spheres = {
        str(link.attrib.get("name"))
        for link in root.findall("link")
        if link.find("collision/geometry/sphere") is not None
    }
    skip = set(wheels)
    out = []
    for joint in root.findall("joint"):
        child = joint.find("child")
        if child is None or joint.attrib.get("name") in skip:
            continue
        name = str(child.attrib.get("link"))
        if joint.attrib.get("type") == "fixed" and name in spheres:
            out.append(name)
    return sorted(out)


def wheel_odometry_step(
    pose: Sequence[float], d_left: float, d_right: float, radius: float, separation: float
) -> list[float]:
    """Advance a planar odometry ``(x, y, yaw)`` by two wheel-angle increments (rad).

    The midpoint-heading arc of a differential drive, as ``diff_drive_controller`` does.

    Example:
        >>> wheel_odometry_step([0.0, 0.0, 0.0], 1.0, 1.0, 0.1, 0.4)
        [0.1, 0.0, 0.0]
        >>> [round(v, 4) for v in wheel_odometry_step([0.0, 0.0, 0.0], -1.0, 1.0, 0.1, 0.4)]
        [0.0, 0.0, 0.5]
    """
    ds_l, ds_r = d_left * radius, d_right * radius
    ds, dyaw = (ds_l + ds_r) / 2.0, (ds_r - ds_l) / separation
    x, y, yaw = (float(v) for v in pose)
    mid = yaw + dyaw / 2.0
    return [x + ds * math.cos(mid), y + ds * math.sin(mid), yaw + dyaw]


def wheel_body_twist(
    left: float, right: float, radius: float, separation: float
) -> tuple[float, float]:
    """The body ``(vx, wz)`` two drive-wheel speeds (rad/s) make: what the wheels measure.

    The inverse of the drive's ``(vx -/+ wz * h) / r`` wheel speeds.

    Example:
        >>> wheel_body_twist(1.0, 1.0, 0.1, 0.4)
        (0.1, 0.0)
        >>> wheel_body_twist(-1.0, 1.0, 0.1, 0.4)
        (0.0, 0.5)
    """
    return radius * (left + right) / 2.0, radius * (right - left) / separation


def kinematic_base_step(
    pose: Sequence[float], vx: float, vy: float, wz: float, dt: float
) -> list[float]:
    """Advance a planar odom pose ``(x, y, yaw)`` by a body twist for ``dt``: one Euler step.

    The kinematic base's integration (``_integrate_base``): the body-frame ``(vx, vy)``
    turned into the odom frame at the step's starting heading.

    Example:
        >>> kinematic_base_step([0.0, 0.0, 0.0], 0.2, 0.0, 0.1, 0.5)
        [0.1, 0.0, 0.05]
    """
    x, y, yaw = (float(v) for v in pose)
    c, s = math.cos(yaw), math.sin(yaw)
    return [x + (vx * c - vy * s) * dt, y + (vx * s + vy * c) * dt, yaw + wz * dt]


def planar_body_twist(
    before: Sequence[float], after: Sequence[float], dt: float
) -> tuple[float, float, float]:
    """The body-frame ``(vx, vy, wz)`` that moved a planar pose ``before`` → ``after`` in ``dt``.

    The inverse of the kinematic base's Euler step (``_integrate_base``): the odom-frame
    displacement turned into the frame of ``before``'s heading, the yaw change wrapped.
    What the kinematic base's last step applied, read back: its root is teleported, so there
    is no physics to lag, slip or coast, and this is the command as executed (a still step
    reads zero whatever was commanded before it), not a measurement of physical motion. A
    yaw change of pi or more in one step wraps (no real command turns that fast).

    Example:
        >>> [round(v, 6) for v in planar_body_twist([0.0, 0.0, 0.0], [0.1, 0.0, 0.05], 0.5)]
        [0.2, 0.0, 0.1]
        >>> [round(v, 6) for v in planar_body_twist([1.0, 1.0, 1.5], [1.0, 1.0, 1.5], 0.1)]
        [0.0, 0.0, 0.0]
    """
    x0, y0, yaw0 = (float(v) for v in before)
    x1, y1, yaw1 = (float(v) for v in after)
    c, s = math.cos(yaw0), math.sin(yaw0)
    dx, dy = x1 - x0, y1 - y0
    return (c * dx + s * dy) / dt, (-s * dx + c * dy) / dt, _wrapped_delta(yaw1, yaw0) / dt


def _wrapped_delta(new: float, old: float) -> float:
    """``new - old`` wrapped to ``[-pi, pi)``: a PhysX revolute joint reads its angle wrapped."""
    return (new - old + math.pi) % (2.0 * math.pi) - math.pi


def wheel_hold_speeds(
    angles: Sequence[float], hold: Sequence[float], gain: float = _WHEEL_HOLD_GAIN
) -> list[float]:
    """Wheel speed targets (rad/s) that pull each wheel back to its held angle.

    A velocity drive with damping only lets a stopped wheel creep under any steady
    torque (an arm swinging on the base); this adds the stiffness. Angles read wrapped.

        >>> [round(v, 6) for v in wheel_hold_speeds([0.1, -0.2], [0.0, 0.0], gain=10.0)]
        [-1.0, 2.0]
        >>> [round(v, 6) for v in wheel_hold_speeds([-3.1], [3.1], gain=1.0)]
        [-0.083185]
    """
    return [-gain * _wrapped_delta(q, h) for q, h in zip(angles, hold, strict=True)]


def brake_velocity(now: Sequence[float], servo: Sequence[float], max_change: float) -> list[float]:
    """The velocity a friction-limited brake leaves: ``now`` moved towards ``servo``.

    The change is capped at ``max_change`` in norm (``mu * g * dt`` for a planar velocity):
    the brake holds against any push weaker than the tires' grip and slides past it.

        >>> brake_velocity([0.0, 0.0], [0.03, -0.04], max_change=1.0)
        [0.03, -0.04]
        >>> [round(v, 6) for v in brake_velocity([1.0, 0.0], [0.0, 0.0], max_change=0.1)]
        [0.9, 0.0]
    """
    dv = [s - n for n, s in zip(now, servo, strict=True)]
    norm = math.sqrt(sum(d * d for d in dv))
    scale = 1.0 if norm <= max_change else max_change / norm
    return [n + d * scale for n, d in zip(now, dv, strict=True)]


def _toward(value: float, target: float, step: float) -> float:
    """``value`` moved towards ``target`` by at most ``step``."""
    return value + max(-step, min(step, target - value))


def bind_frictionless(stage: Any, robot_prim: str, link_names: Iterable[str]) -> list[str]:
    """Bind a zero-friction physics material (``min`` combine) to the named links' colliders.

    Returns the bound prim paths. Like ``apply_finger_friction``: de-instanced first, and
    bound ``strongerThanDescendants`` for the ``physics`` purpose.
    """
    from pxr import Usd, UsdPhysics, UsdShade

    names = set(link_names)
    links = [p for p in Usd.PrimRange(stage.GetPrimAtPath(robot_prim)) if p.GetName() in names]
    if not links:
        return []
    material = UsdShade.Material.Define(stage, "/World/Physics_Materials/caster")
    physics = UsdPhysics.MaterialAPI.Apply(material.GetPrim())
    physics.CreateStaticFrictionAttr(0.0)
    physics.CreateDynamicFrictionAttr(0.0)
    physics.CreateRestitutionAttr(0.0)
    from pxr import PhysxSchema

    # ``min``: the caster's zero wins over the floor's friction (PhysX averages by default).
    PhysxSchema.PhysxMaterialAPI.Apply(material.GetPrim()).CreateFrictionCombineModeAttr("min")
    bound = []
    for link in links:
        _deinstance(link)
        for prim in [link, *(p for p in Usd.PrimRange(link) if p.IsInstance())]:
            UsdShade.MaterialBindingAPI.Apply(prim).Bind(
                material, UsdShade.Tokens.strongerThanDescendants, "physics"
            )
            bound.append(str(prim.GetPath()))
    return bound


def _deinstance_to(stage: Any, path: Any) -> None:
    """Make the prim at ``path`` and new children of it editable: de-instance it and each
    instance above it, outermost first.

    An instance proxy (a prim inside an instanced subtree) cannot be edited, and an instance's
    children are proxies; nested instances surface once their parent is de-instanced, hence
    the loop.
    """
    prim = stage.GetPrimAtPath(path)
    while prim.IsInstanceProxy():
        anc = prim.GetParent()
        while not anc.IsInstance():
            anc = anc.GetParent()
        anc.SetInstanceable(False)
        prim = stage.GetPrimAtPath(path)
    if prim.IsInstance():
        prim.SetInstanceable(False)


def _deinstance(root: Any) -> None:
    """Make every instance under ``root`` editable (instance proxies cannot be edited).

    ``root`` is a ``pxr.Usd.Prim``; nested instances surface once their parent is
    de-instanced, hence the loop.
    """
    from pxr import Usd

    while instances := [p for p in Usd.PrimRange(root) if p.IsInstance()]:
        for inst in instances:
            inst.SetInstanceable(False)


def strip_urdf_mimics(urdf_text: str, source_dir: str) -> str:
    """A URDF without ``<mimic>`` tags, its relative mesh paths made absolute.

    Isaac 6's converter turns ``<mimic>`` into a Newton mimic constraint that
    destabilises PhysX articulations — OpenArm's mirrored (x -1) jaw drags its
    wrist into spinning even with gravity off. The scene drives every mimic
    follower itself (``grippers[].followers``), so the engine never needs the
    constraint. The copy lives elsewhere, hence the absolute mesh paths
    (``package://`` and absolute refs are left alone).

    A massless root link that branches (the Metal station's ``station_base``: two arms
    on fixed mounts) gets a 1 g inertial: the converter drops a root without one and
    imports each branch as an articulation of its own, so the second arm's joints are
    not DOFs of the robot. A single-child root is left as authored.

    Example:
        >>> text = (
        ...     '<robot name="r"><joint name="b" type="revolute">'
        ...     '<mimic joint="a" multiplier="-1"/></joint>'
        ...     '<link name="l"><visual><geometry><mesh filename="m/x.stl"/>'
        ...     "</geometry></visual></link></robot>"
        ... )
        >>> out = strip_urdf_mimics(text, "/robots/r")
        >>> "mimic" in out, 'filename="/robots/r/m/x.stl"' in out
        (False, True)
        >>> joints = "".join(
        ...     f'<joint name="{c}" type="fixed"><parent link="b"/><child link="{c}"/></joint>'
        ...     for c in "lr"
        ... )
        >>> two = (
        ...     f'<robot name="s"><link name="b"/><link name="l"/><link name="r"/>{joints}</robot>'
        ... )
        >>> "<inertial>" in strip_urdf_mimics(two, "/")
        True
    """
    import os
    import xml.etree.ElementTree as ET

    root = ET.fromstring(urdf_text)
    for joint in root.iter("joint"):
        for mimic in joint.findall("mimic"):
            joint.remove(mimic)
    parents = [
        p.attrib.get("link") for j in root.iter("joint") if (p := j.find("parent")) is not None
    ]
    children = {
        c.attrib.get("link") for j in root.iter("joint") if (c := j.find("child")) is not None
    }
    for link in root.iter("link"):
        name = link.attrib.get("name")
        if name not in children and parents.count(name) > 1 and link.find("inertial") is None:
            inertial = ET.SubElement(link, "inertial")
            ET.SubElement(inertial, "mass", value="0.001")
            ET.SubElement(
                inertial, "inertia", ixx="1e-7", ixy="0", ixz="0", iyy="1e-7", iyz="0", izz="1e-7"
            )
    for mesh in root.iter("mesh"):
        ref = mesh.attrib.get("filename", "")
        if ref and not ref.startswith(("package://", "file://", "/")):
            mesh.attrib["filename"] = os.path.normpath(os.path.join(source_dir, ref))
    return ET.tostring(root, encoding="unicode")


def compose_planar(
    spawn: tuple[float, float, float, float], odom: list[float]
) -> tuple[float, float, float, float]:
    """World ``(x, y, z, yaw)`` of the base: the spawn pose composed with the odom pose.

    ``spawn`` is the world placement ``(x, y, z, yaw)``; ``odom`` the planar
    ``(x, y, yaw)`` the kinematic base has integrated since that spawn (the
    odometry frame starts at the spawn, like a real base's wheel odometry).

    Example:
        >>> import math
        >>> x, y, z, yaw = compose_planar((1.0, 2.0, 0.5, math.pi / 2), [1.0, 0.0, 0.0])
        >>> round(x, 6), round(y, 6), z, round(yaw, 6)
        (1.0, 3.0, 0.5, 1.570796)
    """
    sx, sy, sz, syaw = spawn
    ox, oy, oyaw = (float(v) for v in odom)
    c, s = float(np.cos(syaw)), float(np.sin(syaw))
    return (sx + c * ox - s * oy, sy + s * ox + c * oy, sz, syaw + oyaw)


def mount_matrix(xyz_rpy: list[float] | None) -> NDArray[np.float64]:
    """4x4 pose of a manifest ``static_transform_xyz_rpy`` (ROS fixed-axis rpy); identity for None.

    Example:
        >>> mount_matrix([0.33, 0.0, 0.1, 0.0, 0.0, 0.0])[:3, 3].tolist()
        [0.33, 0.0, 0.1]
    """
    out = np.eye(4)
    if not xyz_rpy:
        return out
    x, y, z, roll, pitch, yaw = (float(v) for v in xyz_rpy)
    cr, sr, cp, sp, cy, sy = (
        np.cos(roll),
        np.sin(roll),
        np.cos(pitch),
        np.sin(pitch),
        np.cos(yaw),
        np.sin(yaw),
    )
    rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]])
    ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]])
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]])
    out[:3, :3] = rz @ ry @ rx
    out[:3, 3] = (x, y, z)
    return out


def lidar_world_pose(
    base: tuple[float, float, float, float], root_to_lidar: NDArray[np.float64]
) -> tuple[float, float, float, float]:
    """World ``(x, y, z, yaw)`` of a planar lidar fan: the base pose composed with its mount.

    ``base`` is the robot root's world ``(x, y, z, yaw)`` (``compose_planar``);
    ``root_to_lidar`` the 4x4 lidar frame in the root frame (its link's import pose
    times the manifest mount). The fan is cast from here and published in the lidar
    frame, so a mount ahead of the base or turned on it (OpenAMRobot: 0.33 m ahead, yaw
    pi) is what the scan's frame_id says. Cast from the base instead, OpenAMRobot's scan
    came out mirrored front to back, and SLAM mapped forward driving as reverse.

    Example:
        >>> import math
        >>> m = mount_matrix([0.33, 0.0, 0.2, 0.0, 0.0, math.pi])
        >>> x, y, z, yaw = lidar_world_pose((1.0, 2.0, 0.0, math.pi / 2), m)
        >>> round(x, 6), round(y, 6), round(z, 6), round(yaw, 6)
        (1.0, 2.33, 0.2, 4.712389)
    """
    bx, by, bz, byaw = base
    c, s = float(np.cos(byaw)), float(np.sin(byaw))
    ox, oy, oz = (float(v) for v in root_to_lidar[:3, 3])
    yaw = float(np.arctan2(root_to_lidar[1, 0], root_to_lidar[0, 0]))
    return (bx + c * ox - s * oy, by + s * ox + c * oy, bz + oz, byaw + yaw)


def look_at_matrix(eye: NDArray[np.float64], target: NDArray[np.float64]) -> NDArray[np.float64]:
    """Rotation whose columns are a camera's x (forward), y (left), z (up) axes aimed at ``target``.

    Isaac's ``world`` camera-axes convention (x forward, z up). Looking straight
    down or up keeps y on the frame's +y.

    Example:
        >>> look_at_matrix(np.zeros(3), np.array([0.0, 0.0, -1.0]))[:, 0].tolist()
        [0.0, 0.0, -1.0]
    """
    fwd = np.asarray(target, dtype=np.float64) - np.asarray(eye, dtype=np.float64)
    fwd /= np.linalg.norm(fwd)
    left = np.cross([0.0, 0.0, 1.0], fwd)
    left = np.array([0.0, 1.0, 0.0]) if np.linalg.norm(left) < 1e-9 else left / np.linalg.norm(left)
    return np.column_stack([fwd, left, np.cross(fwd, left)])


def camera_resolution(meta: dict[str, Any], obs_width: int, obs_height: int) -> tuple[int, int]:
    """A planned camera's render ``(width, height)``: its manifest intrinsics' raster.

    A policy camera renders at the raster its checkpoint was trained on, so its aspect
    survives the policy's resize. A depth camera renders at its sensor spec's raster too:
    its consumers (octomap, the object tracker's detector and segmenter) see what the real
    sensor sees, never a raster set by the policy's ``observation_width`` (#418: the OpenArm
    head_zed was capped to 512x288 and a carton shrank to ~31 px). A camera with no
    intrinsics takes the scene's ``observation_width``/``height``.

    Example:
        >>> camera_resolution(
        ...     {"modality": "rgb", "intrinsics": {"width": 672, "height": 376}}, 512, 384
        ... )
        (672, 376)
        >>> camera_resolution(
        ...     {"modality": "depth", "intrinsics": {"width": 1920, "height": 1080}}, 512, 384
        ... )
        (1920, 1080)
        >>> camera_resolution({"modality": "rgb"}, 512, 384)
        (512, 384)
    """
    k = meta.get("intrinsics") or {}
    w, h = int(k.get("width") or 0), int(k.get("height") or 0)
    if w <= 0 or h <= 0:
        return obs_width, obs_height
    return w, h


def camera_hfov_deg(meta: dict[str, Any]) -> float | None:
    """A planned camera's horizontal FOV: its mount's ``hfov_deg``, else the manifest intrinsics.

    ``None`` when neither is given (Isaac's default lens stays).

    Example:
        >>> camera_hfov_deg({"intrinsics": {"width": 640, "fx": 320.0}})
        90.0
        >>> camera_hfov_deg(
        ...     {"mount": {"hfov_deg": 70.0}, "intrinsics": {"width": 640, "fx": 320.0}}
        ... )
        70.0
    """
    mount = meta.get("mount") or {}
    if mount.get("hfov_deg"):
        return float(mount["hfov_deg"])
    k = meta.get("intrinsics") or {}
    if k.get("width") and k.get("fx"):
        return float(np.degrees(2.0 * np.arctan(float(k["width"]) / (2.0 * float(k["fx"])))))
    return None


def radial_fold_radius(coeffs: list[float]) -> float:
    """The largest distorted normalised radius a Brown/rational radial model reaches.

    ``r_d = r * (1 + k1 r^2 + k2 r^4 + k3 r^6) / (1 + k4 r^2 + k5 r^4 + k6 r^6)`` must
    increase with the undistorted radius ``r`` for a pixel to have a ray. Beyond its
    first turning point (or a pole) a distorted pixel has no preimage, so a renderer that
    inverts the model per output pixel draws garbage there. Tangential terms are ignored.
    Pure.

    Example:
        >>> round(radial_fold_radius([-0.358038981, 0.187982349, 0, 0, -0.056267709]), 3)
        0.858
        >>> radial_fold_radius([0.0] * 5) > 3.9
        True
    """
    k1, k2, _p1, _p2, k3, k4, k5, k6 = (list(coeffs) + [0.0] * 8)[:8]
    r = np.linspace(0.0, 4.0, 40001)[1:]
    r2 = r * r
    den = 1.0 + k4 * r2 + k5 * r2**2 + k6 * r2**3
    with np.errstate(divide="ignore", invalid="ignore"):
        rd = r * (1.0 + k1 * r2 + k2 * r2**2 + k3 * r2**3) / den
    bad = np.flatnonzero(~np.isfinite(rd[1:]) | (den[1:] <= 0) | (np.diff(rd) <= 0))
    rd = rd[: bad[0] + 1] if bad.size else rd
    return float(np.max(rd))


def check_radial_reaches_corners(name: str, k: dict[str, Any], coeffs: list[float]) -> None:
    """Refuse an RGB lens model that folds before the image corners.

    Isaac renders a distorted camera by inverting its model for every output pixel, so a
    calibration whose radial curve turns over inside the frame renders swirls at the
    edges (the Oct-2 ZED-M fit folds at 0.858 while its corners sit at 0.995). Extend it
    with ``rational_polynomial`` terms that stay monotonic instead. Pure.

    Example:
        >>> k = {"width": 672, "height": 376, "fx": 388.5, "fy": 388.5, "cx": 336.7, "cy": 190.1}
        >>> check_radial_reaches_corners("top", k, [-0.103, -0.002, 0.0, 0.0, 0.043])
        >>> check_radial_reaches_corners("top", k, [-0.358, 0.188, 0.0, 0.0, -0.0563])
        Traceback (most recent call last):
        ...
        ValueError: top: radial model folds at normalised radius 0.858, inside the image (corners at 0.995); extend it with rational_polynomial k4-k6
    """
    corner = max(
        float(np.hypot((u - k["cx"]) / k["fx"], (v - k["cy"]) / k["fy"]))
        for u in (0.0, float(k["width"]))
        for v in (0.0, float(k["height"]))
    )
    fold = radial_fold_radius(coeffs)
    if fold < corner:
        raise ValueError(
            f"{name}: radial model folds at normalised radius {fold:.3f}, inside the image "
            f"(corners at {corner:.3f}); extend it with rational_polynomial k4-k6"
        )


def blur_rgb(image: NDArray[np.uint8], sigma_px: float) -> NDArray[np.uint8]:
    """Separable Gaussian blur of an HWC uint8 frame; ``sigma_px <= 0`` returns it unchanged.

    RTX renders are sharper than a real low-cost camera after compression; a sub-pixel
    sigma matches their measured sharpness (scene option ``image_blur_sigma_px``). Pure.

    Example:
        >>> img = np.zeros((9, 9, 3), dtype=np.uint8)
        >>> img[4, 4] = 255
        >>> out = blur_rgb(img, 1.0)
        >>> int(out[4, 4, 0]) < 255 and int(out[4, 3, 0]) > 0
        True
        >>> blur_rgb(img, 0.0) is img
        True
    """
    if sigma_px <= 0:
        return image
    import cv2

    # Same normalised Gaussian (radius ceil(3 sigma), reflect-101 border) as a hand-rolled
    # separable convolution, but ~10x faster: this runs on every camera, every sim step.
    radius = max(1, int(np.ceil(3.0 * sigma_px)))
    out = cv2.GaussianBlur(
        image.astype(np.float32),
        (2 * radius + 1, 2 * radius + 1),
        sigmaX=sigma_px,
        sigmaY=sigma_px,
        borderType=cv2.BORDER_REFLECT_101,
    )  # float, not cv2's fixed-point uint8 path: same DN as the reference convolution
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


# RTX tonemap op 6 (what exposure_ev selects) is the Narkowicz ACES fit followed by the
# sRGB encode: re-exposing a frame through its inverse matches a re-render at another
# exposure_ev to ~1 DN, where a display-space gain misses by ~11 DN.
_ACES_GRID: NDArray[np.float64] = np.linspace(0.0, 20.0, 200001, dtype=np.float64)


def _aces(x: NDArray[np.float64]) -> NDArray[np.float64]:
    return np.clip(x * (2.51 * x + 0.03) / (x * (2.43 * x + 0.59) + 0.14), 0.0, 1.0)


def _srgb_decode(v: NDArray[np.float64]) -> NDArray[np.float64]:
    return np.where(v <= 0.04045, v / 12.92, ((v + 0.055) / 1.055) ** 2.4)


def _srgb_encode(v: NDArray[np.float64]) -> NDArray[np.float64]:
    v = np.clip(v, 0.0, 1.0)
    return np.where(v <= 0.0031308, v * 12.92, 1.055 * v ** (1 / 2.4) - 0.055)


_ACES_Y = _aces(_ACES_GRID)
# uint8 display value -> scene-linear radiance under the op-6 tonemap.
_SCENE_FROM_DN = np.interp(
    np.clip(_srgb_decode(np.arange(256) / 255.0), 0.0, _ACES_Y[-1]), _ACES_Y, _ACES_GRID
)


def relight_rgb(
    image: NDArray[np.uint8], gain_rgb: tuple[float, float, float]
) -> NDArray[np.uint8]:
    """Re-expose an op-6-tonemapped RGB frame by scene-linear per-channel gains. Pure.

    Example:
        >>> img = np.full((2, 2, 3), 100, dtype=np.uint8)
        >>> int(relight_rgb(img, (2.0, 2.0, 2.0))[0, 0, 0]) > 100
        True
        >>> bool((relight_rgb(img, (1.0, 1.0, 1.0)) == img).all())
        True
    """
    # Each output DN depends only on its own channel's input DN: one 256-entry table per
    # channel, applied with cv2.LUT (exact; ~20x faster than the per-pixel float path).
    import cv2

    lut = np.stack([_relight_lut(float(g)) for g in gain_rgb], axis=-1)  # (256, 3)
    out: NDArray[np.uint8] = np.asarray(
        cv2.LUT(np.ascontiguousarray(image), lut.reshape(1, 256, 3)), dtype=np.uint8
    )
    return out


def _relight_lut(gain: float) -> NDArray[np.uint8]:
    """256-entry DN -> DN table of ``relight_rgb`` for one channel's scene-linear gain."""
    scene = _SCENE_FROM_DN * gain
    return np.clip(np.rint(_srgb_encode(_aces(scene)) * 255.0), 0, 255).astype(np.uint8)


def apply_color_lut(image: NDArray[np.uint8], lut_rgb: Any) -> NDArray[np.uint8]:
    """Map an RGB frame through a per-channel 8-bit tone curve (``color_lut_rgb``).

    Example:
        >>> img = np.full((2, 2, 3), 10, dtype=np.uint8)
        >>> ident = [list(range(256))] * 3
        >>> bool((apply_color_lut(img, ident) == img).all())
        True
        >>> int(apply_color_lut(img, [[255 - v for v in range(256)]] * 3)[0, 0, 0])
        245
    """
    import cv2

    lut = np.asarray(lut_rgb, dtype=np.uint8).T.reshape(256, 1, 3)
    return np.asarray(cv2.LUT(image, lut), dtype=np.uint8)


def auto_exposure_gain(
    image: NDArray[np.uint8], target: float, wb_rgb: tuple[float, float, float]
) -> float:
    """Scene-linear gain putting the frame's mean BT.601 luma at ``target`` (metered 1:8). Pure.

    Example:
        >>> img = np.full((16, 16, 3), 60, dtype=np.uint8)
        >>> g = auto_exposure_gain(img, 120.0, (1.0, 1.0, 1.0))
        >>> abs(float(relight_rgb(img, (g, g, g)).mean()) - 120.0) < 1.5
        True
    """
    small = image[::8, ::8]
    lo, hi = 1 / 16, 16.0
    for _ in range(24):
        g = (lo * hi) ** 0.5
        y = relight_rgb(small, (g * wb_rgb[0], g * wb_rgb[1], g * wb_rgb[2])).astype(np.float64)
        if float((y @ np.array([0.299, 0.587, 0.114])).mean()) < target:
            lo = g
        else:
            hi = g
    return (lo * hi) ** 0.5


def _configure_rgb_projection(cam: Any, meta: dict[str, Any]) -> None:
    """Apply calibrated RGB K/D through Isaac's native OmniLensDistortion schema.

    Explicit mount FOVs keep their existing ideal pinhole model. Depth retains its
    existing pinhole path: its pointcloud API does not support distorted deprojection.
    """
    k = meta.get("intrinsics")
    if meta["modality"] != "rgb" or not k or (meta.get("mount") or {}).get("hfov_deg"):
        return
    width, height = cam.get_resolution()
    sx, sy = width / k["width"], height / k["height"]
    params = {"fx": k["fx"] * sx, "fy": k["fy"] * sy, "cx": k["cx"] * sx, "cy": k["cy"] * sy}
    model = k.get("distortion_model", "none")
    coeffs = list(k.get("distortion_coeffs") or [])
    if model == "equidistant":
        if len(coeffs) != 4:
            raise ValueError(f"{meta['name']}: equidistant requires four coefficients")
        cam.set_opencv_fisheye_properties(**params, fisheye=coeffs)
        readback = cam.get_opencv_fisheye_properties()
    elif model in ("none", "plumb_bob", "rational_polynomial"):
        if model == "none" and any(coeffs):
            raise ValueError(f"{meta['name']}: distortion_model none has nonzero coefficients")
        counts = {"none": (0,), "plumb_bob": (0, 5), "rational_polynomial": (8,)}[model]
        if len(coeffs) not in counts:
            raise ValueError(
                f"{meta['name']}: {model} requires {' or '.join(map(str, counts))} coefficients"
            )
        check_radial_reaches_corners(meta["name"], k, coeffs)
        # Isaac's OpenCV pinhole takes [k1 k2 p1 p2 k3 k4 k5 k6 s1 s2 s3 s4]: the rational
        # terms are positions 6-8, the thin-prism ones stay zero.
        coeffs += [0.0] * (12 - len(coeffs))
        cam.set_opencv_pinhole_properties(**params, pinhole=coeffs)
        readback = cam.get_opencv_pinhole_properties()
    else:
        raise ValueError(f"{meta['name']}: unsupported distortion model {model!r}")
    expected = [params[key] for key in ("cx", "cy", "fx", "fy")]
    if not np.allclose(readback[:4], expected) or not np.allclose(readback[4], coeffs):
        raise RuntimeError(f"{meta['name']}: camera calibration readback differs from request")
    print(
        f"[isaac_manifest_scene] {meta['name']} {width}x{height} K={params} "
        f"D={coeffs} model={model} (native lens schema readback OK)",
        flush=True,
    )


def _configure_rendering(spec: dict[str, Any]) -> None:
    """Opt-in process settings required by solid clear-plastic environment assets."""
    import carb

    settings = carb.settings.get_settings()
    values: dict[str, bool | int | float] = {}
    if spec.get("translucent_materials"):
        values.update(
            {
                "/rtx/material/enableRefraction": True,
                "/rtx/material/translucencyAsOpacity": False,
                "/rtx/sceneDb/translucencyAsOpacity": False,
                "/rtx/translucency/enabled": True,
                "/rtx/translucency/sampleRoughness": True,
                "/rtx/translucency/reflectAtAllBounce": True,
                "/rtx/translucency/maxRefractionBounces": 8,
                # Isaac 6 defaults to Real-Time 2.0; legacy translucency limits alone
                # do not change its three-bounce budget for a thick transparent shell.
                "/rtx/rtpt/maxBounces": 8,
                "/rtx/rtpt/maxSpecularAndTransmissionBounces": 12,
                "/rtx/pathtracing/maxBounces": 8,
                "/rtx/pathtracing/maxSpecularAndTransmissionBounces": 12,
                "/rtx/indirectDiffuse/enabled": True,
                "/rtx/indirectDiffuse/maxBounces": 4,
                "/rtx/indirectDiffuse/scalingFactor": 1.0,
                # Low-resolution policy cameras need the quality DLSS profile.
                "/rtx/post/dlss/execMode": 2,
            }
        )
    ev = spec.get("exposure_ev")
    if ev is not None:
        values.update(
            {
                "/rtx/post/histogram/enabled": False,
                "/rtx/post/tonemap/op": 6,
                "/rtx/post/tonemap/colorMode": 0,
                "/rtx/post/tonemap/enableSrgbToGamma": True,
                "/rtx/post/tonemap/filmIso": 100.0,
                "/rtx/post/tonemap/exposureTime": 0.02,
                "/rtx/post/tonemap/fNumber": 5.0 * 2.0 ** (-float(ev) / 2.0),
                "/rtx/post/tonemap/responsivity": 1.1026709,
            }
        )
    # Raw carb settings last: an explicit scene value wins over the presets above.
    values.update(spec.get("rtx_settings") or {})
    for name, value in values.items():
        settings.set(name, value)
    if values:
        print(
            f"[isaac_manifest_scene] rendering settings: "
            f"{ {name: settings.get(name) for name in values} }",
            flush=True,
        )


def resolve_beam_range(
    raycast_closest: Any,
    *,
    robot_prim: str,
    origin_xy: tuple[float, float],
    angle_rad: float,
    z: float,
    range_min_m: float,
    range_max_m: float,
    raycast_all: Any = None,
) -> float:
    """One lidar beam's range, with the robot's own body skipped by IDENTITY.

    With ``raycast_all(start, dir, span, report_fn)`` (PhysX's every-hit query; the
    sidecar passes it) the beam is the nearest hit that is not the robot. That is the
    only correct form when the sensor sits INSIDE one of the robot's colliders, as
    OpenAMRobot's lidar does (inside the chassis collision box): PhysX reports a ray
    starting inside a shape as a hit at distance 0, so the walk below, stepping
    ``_SCAN_SELF_SKIP_EPS_M`` per self hit, never left the box and read ``range_max_m``
    for almost every beam (66 of 360 beams returned in warehouse_multiple_shelves,
    none in full_warehouse, and the SLAM map stayed empty).

    Pure: ``raycast_closest(start, dir, span)`` is a PhysX scene-query callable,
    so the walk is testable without a Kit app. Returns Isaac's hit dict
    (``hit``/``distance``/``rigidBody``) or a falsy value.

    The beam starts at ``range_min_m`` (the sensor's own minimum) and walks
    outward; a hit whose ``rigidBody`` prim is under ``robot_prim`` (the
    imported articulation's root prim) is the robot itself, so the beam
    re-casts from just past it — same resolution as
    ``openral_sim.backends.robocasa.synthesize_laser_scan_2d`` (which compares
    ``model.body_rootid`` instead of a prim path). #194: ``range_min_m`` was
    lowered from chassis-sized (panda_mobile: 0.55 m vs 0.43 m circumscribed
    radius) to the sensor minimum, so self-hits must be skipped by identity
    rather than assumed clear.

    Returns ``range_max_m`` for a miss, an out-of-range hit, or a beam still on
    the robot after ``_SCAN_MAX_SELF_SKIPS`` layers.

    Example:
        >>> def cast(start, _dir, span):  # a wall 3 m out, nothing else
        ...     d = 3.0 - start[0]
        ...     return (
        ...         {"hit": True, "distance": d, "rigidBody": "/wall"} if 0 <= d <= span else None
        ...     )
        >>> round(
        ...     resolve_beam_range(
        ...         cast,
        ...         robot_prim="/panda",
        ...         origin_xy=(0.0, 0.0),
        ...         angle_rad=0.0,
        ...         z=0.3,
        ...         range_min_m=0.05,
        ...         range_max_m=12.0,
        ...     ),
        ...     3,
        ... )
        3.0
    """
    cx, cy = float(np.cos(angle_rad)), float(np.sin(angle_rad))
    ox, oy = float(origin_xy[0]), float(origin_xy[1])
    travelled = float(range_min_m)
    own_prefix = robot_prim.rstrip("/") + "/"
    if raycast_all is not None:
        span = float(range_max_m) - travelled
        nearest = [span]

        def report(hit: Any) -> bool:  # reason: PhysX SceneQueryHits
            body = str(getattr(hit, "rigid_body", "") or getattr(hit, "collision", ""))
            if not (body == robot_prim or body.startswith(own_prefix)):
                nearest[0] = min(nearest[0], float(hit.distance))
            return True  # keep reporting every hit along the ray

        if span > 0.0:
            raycast_all(
                (ox + travelled * cx, oy + travelled * cy, float(z)), (cx, cy, 0.0), span, report
            )
        return min(travelled + nearest[0], float(range_max_m))
    for _ in range(_SCAN_MAX_SELF_SKIPS):
        span = float(range_max_m) - travelled
        if span <= 0.0:
            break
        hit = raycast_closest(
            (ox + travelled * cx, oy + travelled * cy, float(z)), (cx, cy, 0.0), span
        )
        if not (isinstance(hit, dict) and hit.get("hit")):
            break  # nothing out there
        distance = float(hit.get("distance", span))
        body = str(hit.get("rigidBody", ""))
        if body == robot_prim or body.startswith(own_prefix):
            travelled += distance + _SCAN_SELF_SKIP_EPS_M
            continue
        return min(travelled + distance, float(range_max_m))
    return float(range_max_m)


#: What a PhysX contact list does and does not say; sent with every ``contacts`` reply.
CONTACTS_CAVEAT = (
    "PhysX contact report for the LAST physics step only (contact buffers live one step). "
    "A pair is reported once its shapes come within the sum of their contactOffsets, so a "
    "listed pair with min_separation_m > 0 is a near miss inside that band, not a touch; "
    "separation is measured to the restOffset-inflated shapes. An empty list means no robot "
    "collider was within contactOffset of a non-robot collider -- NOT that nothing is close: "
    "PhysX's Python API offers no shape-to-shape distance query, so there is no "
    "nearest-pair probe beyond the contactOffset band. Colliders PhysX filters (collision "
    "groups, filtered pairs) or that carry no CollisionAPI are never reported, nor is a "
    "fixed-base root link against static geometry (observed: a Panda's panda_link0 on the "
    "ground plane reports nothing). Offsets of null are unauthored: PhysX derives them "
    "from the geometry."
)


def aggregate_robot_contacts(
    points: Iterable[Mapping[str, Any]], robot_prim: str
) -> tuple[list[dict[str, Any]], int]:
    """Fold per-point PhysX contacts into one record per (robot collider, other collider).

    Each point is ``{"actor0", "actor1", "collider0", "collider1", "separation",
    "impulse": (x, y, z), "position": (x, y, z)}`` (paths as strings, metres, N*s).
    A point whose two colliders are both under ``robot_prim`` (self-contact) or
    neither is (world-world) is not a robot-vs-world contact and is dropped; self
    contacts are counted. Records are oriented robot side first and sorted by
    ``min_separation_m`` (negative = penetration), deepest first.

    Returns:
        ``(pairs, self_contact_points)``.

    Example:
        >>> pts = [
        ...     {
        ...         "actor0": "/World/box",
        ...         "actor1": "/panda/link3",
        ...         "collider0": "/World/box",
        ...         "collider1": "/panda/link3/collisions",
        ...         "separation": -0.004,
        ...         "impulse": (0.0, 0.0, 0.3),
        ...         "position": (0.1, 0.0, 0.5),
        ...     },
        ...     {
        ...         "actor0": "/panda/link3",
        ...         "actor1": "/World/box",
        ...         "collider0": "/panda/link3/collisions",
        ...         "collider1": "/World/box",
        ...         "separation": 0.001,
        ...         "impulse": (0.0, 0.4, 0.0),
        ...         "position": (0.1, 0.1, 0.5),
        ...     },
        ... ]
        >>> pairs, n_self = aggregate_robot_contacts(pts, "/panda")
        >>> [
        ...     (p["link"], p["other_prim"], p["min_separation_m"], p["contact_points"])
        ...     for p in pairs
        ... ]
        [('link3', '/World/box', -0.004, 2)]
        >>> round(pairs[0]["impulse_ns"], 3), n_self
        (0.7, 0)
    """
    root = robot_prim.rstrip("/")

    def on_robot(path: str) -> bool:
        return path == root or path.startswith(root + "/")

    pairs: dict[tuple[str, str], dict[str, Any]] = {}
    self_points = 0
    for p in points:
        c0, c1 = str(p["collider0"]), str(p["collider1"])
        r0, r1 = on_robot(c0), on_robot(c1)
        if r0 and r1:
            self_points += 1
            continue
        if not (r0 or r1):
            continue
        robot_actor, robot_col, other_actor, other_col = (
            (str(p["actor0"]), c0, str(p["actor1"]), c1)
            if r0
            else (str(p["actor1"]), c1, str(p["actor0"]), c0)
        )
        sep = float(p["separation"])
        rec = pairs.setdefault(
            (robot_col, other_col),
            {
                "link": robot_actor.rsplit("/", 1)[-1],
                "robot_collider": robot_col,
                "other_prim": other_col,
                "other_body": other_actor,
                "min_separation_m": sep,
                "contact_points": 0,
                "impulse_ns": 0.0,
                "deepest_point_xyz": [float(v) for v in p["position"]],
            },
        )
        rec["contact_points"] += 1
        rec["impulse_ns"] += float(np.linalg.norm(np.asarray(p["impulse"], dtype=np.float64)))
        if sep < rec["min_separation_m"]:
            rec["min_separation_m"] = sep
            rec["deepest_point_xyz"] = [float(v) for v in p["position"]]
    return sorted(pairs.values(), key=lambda r: r["min_separation_m"]), self_points


class IsaacManifestScene(IsaacSceneBase):
    """A URDF-imported, manifest-driven Isaac Sim scene."""

    warmup_steps = 4
    # physics_substeps stays None: derived in build() from the world's physics
    # dt and the manifest's action_spec.control_freq_hz (one step = one tick).

    def __init__(
        self,
        *,
        robot_spec: dict[str, Any],
        environment_usd: str | None = None,
        spawn_pose: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0),
        objects: list[dict[str, Any]] | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self._spec = robot_spec
        # Auto-exposure state per camera: (scene-linear gain, sim time ns of that frame).
        self._ae_state: dict[str, tuple[float, int | None]] = {}
        self._environment_usd = environment_usd
        self._spawn = spawn_pose  # world x, y, z, yaw
        # Actuated manifest joints (the planar base is handled separately in M3;
        # it has no URDF DOF). Order is the manifest order.
        self._manifest_joints: list[dict[str, Any]] = list(robot_spec.get("joints", []))
        self._arm_names = [
            str(j["urdf_name"]) for j in self._manifest_joints if j.get("role") == "arm"
        ]
        # One entry per manifest gripper: URDF leader DOF, open/closed targets,
        # mimic followers (see openral_sim.backends.isaac_sim._gripper_spec).
        self._grippers: list[dict[str, Any]] = list(robot_spec.get("grippers") or [])
        self._base_joints: list[str] = list(robot_spec.get("base_joints") or [])
        action = robot_spec.get("action", {}) or {}
        self._has_base = bool(action.get("has_base", False))
        # The robot's control rate (action_spec.control_freq_hz): one env.step is
        # one control period, for the physics substeps and the base integration
        # alike. _build_robot_spec refuses a manifest without it.
        control_freq_hz = action.get("control_freq_hz")
        if control_freq_hz is None or float(control_freq_hz) <= 0.0:
            raise ValueError(
                "robot spec action.control_freq_hz missing or <= 0: the manifest must declare "
                "action_spec.control_freq_hz (the sidecar derives its physics substeps from it)."
            )
        self._control_freq_hz = float(control_freq_hz)
        # Action layout (openral_sim.backends.isaac_sim.IsaacActionLayout): one
        # ABSOLUTE target per non-base manifest joint in manifest order (arm in
        # rad, gripper in its end effector's command_convention; NaN = hold), then the
        # base twist.
        by_gripper = {str(g["name"]): g for g in self._grippers}
        self._slot_plan: list[tuple[str, Any]] = [
            ("gripper", by_gripper[str(j["name"])])
            if j.get("role") == "gripper"
            else ("arm", str(j["urdf_name"]))
            for j in self._manifest_joints
            if j.get("role") in ("arm", "gripper")
        ]
        self.action_dim = len(self._slot_plan) + (3 if self._has_base else 0)
        # The scene's start pose, as one action (NaN = the URDF's own zero pose): each
        # reset teleports the joints there and holds it.
        initial: dict[str, float] = dict(robot_spec.get("initial_joint_positions") or {})
        self._initial_slots = np.array(
            [
                float(initial.get(str(j["name"]), np.nan))
                for j in self._manifest_joints
                if j.get("role") in ("arm", "gripper")
            ],
            dtype=np.float32,
        )
        self._objects: list[dict[str, Any]] = list(objects or [])
        # False for a second robot in another robot's world (``build_all``): the owner
        # places, jitters and registers the shared objects.
        self._owns_world = True
        # Per object: footprint (cx, cy, hx, hy) in its yawed frame, and the default
        # (position, wxyz) its prim was registered with -- the pose_noise anchor.
        self._object_footprints: dict[str, tuple[float, float, float, float]] = {}
        self._object_nominal: dict[str, tuple[NDArray[np.float64], NDArray[np.float64]]] = {}
        self._object_prims: dict[str, Any] = {}
        # Graded placement success, resolved host-side
        # (openral_sim.backends.isaac_sim._placement_success_robot_spec): `sim run` gets
        # its prompt's rubric (None = no task reward); deploy sim gets none active and
        # one per prompt, which `set_task` switches between and never terminates on.
        self._placement_by_prompt: dict[str, dict[str, Any]] | None = robot_spec.get(
            "placement_success_by_prompt"
        )
        # Per placed object, its poses over the last settle_s (`settled`), on the grading clock.
        self._rest_window: dict[
            str, deque[tuple[float, NDArray[np.float64], NDArray[np.float64]]]
        ] = {}
        self._grade_clock_s = 0.0
        # The rubric the scene boots with: every reset returns to it (a deploy sim goal's
        # `set_task` rubric must not outlive the episode on a kept-alive sidecar).
        self._boot_placement_success: dict[str, Any] | None = robot_spec.get("placement_success")
        self._activate_placement_success(self._boot_placement_success)

        # Kinematic planar base: the arm imports fix_base=True (pinned) and the
        # whole articulation root is teleported each step from an integrated
        # (x, y, yaw) pose driven by the action's last 3 base-twist channels
        # (vx, vy, wyaw, base frame) — no PhysX base joints. Integrated by one
        # control period per env.step (one step = one /cmd_vel command), the
        # same interval the physics substeps span.
        self._base_pose = [0.0, 0.0, 0.0]  # odom x, y, yaw (relative to the spawn)
        # Body (vx, vy, wz) its last step applied to the kinematic base (planar_body_twist).
        self._kinematic_twist = (0.0, 0.0, 0.0)
        # A differential base whose URDF declares its drive (upstream's Gazebo DiffDrive)
        # rolls on those wheels instead: a floating articulation, the twist ramped by the
        # plugin's acceleration limits into wheel speeds, odometry from the wheel angles.
        drive = None
        urdf_path = str(robot_spec.get("urdf_path") or "")
        if self._has_base and robot_spec.get("base_kinematics") == "differential" and urdf_path:
            with open(urdf_path, encoding="utf-8") as f:
                urdf_text = f.read()
            drive = urdf_diff_drive(urdf_text)
            if drive is not None:
                drive["casters"] = urdf_caster_links(urdf_text, (drive["left"], drive["right"]))
        self._diff_drive: dict[str, Any] | None = drive
        self._fix_base = bool(robot_spec.get("fix_base", True)) and drive is None
        self._wheel_idx: list[int] = []
        self._non_wheel_idx: NDArray[np.int64] = np.zeros(0, dtype=np.int64)
        self._wheel_angles: tuple[float, float] | None = None
        self._wheel_twist = (0.0, 0.0)  # (vx, wz) on the wheels, ramped towards the command
        # Wheel angles held while the base is parked (zero twist, at rest), else None, and
        # the planar root pose (world x, y, yaw) its brake holds.
        self._wheel_hold: tuple[float, float] | None = None
        self._root_hold: tuple[float, float, float] | None = None
        self._mount_z = float(robot_spec.get("mount_z", 0.0))
        # base_frame link pose in the root frame, resolved at build (see _depth_clouds).
        self._root_to_base: NDArray[np.float64] = np.eye(4)
        self._base_dt = 1.0 / self._control_freq_hz

        self._robot: Any = None
        self._robot_prim = ""
        # Robot rigid bodies (contact-reported) and their last two world positions.
        self._robot_body_paths: list[str] = []
        self._body_positions: dict[str, NDArray[np.float64]] = {}
        self._prev_body_positions: dict[str, NDArray[np.float64]] = {}
        # The world's sim time (ns) at each of those two samples (``_body_speed``).
        self._body_time_ns: int | None = None
        self._prev_body_time_ns: int | None = None
        # (prim path, 4x4 pose in the root frame at import) of the root rigid body.
        self._root_body: tuple[str, NDArray[np.float64]] = ("", np.eye(4))
        # Isaac >= 6: the importer pins the base with a fixed joint whose body0 is
        # not a rigid body — its localPos0/localRot0 are a WORLD-frame anchor, so
        # placing (or kinematically driving) the robot moves that anchor rather
        # than fighting it. None on the < 6 command importer.
        self._anchor_joint: Any = None
        # Environment prims a robot link carries (link_attachments), built in build().
        self._attachments: list[LinkAttachment] = []
        # True right after _place_robot posed them for a new root: the next follow is skipped.
        self._attachments_follow_root = False
        # Scene object -> its stage-transform (USD) handle, made on first carry
        # (``_carried_xform``): isaacsim.core.prims.SingleXFormPrim.
        self._carried_xforms: dict[str, Any] = {}
        self._ArticulationAction: Any = None
        self._euler_to_quat: Any = None
        # One Isaac Camera per manifest RGB/depth sensor, base-relative so they
        # ride the kinematic base. `_cam_meta` is the ordered plan; `_cameras`
        # holds the live Camera objects keyed by sensor name (built in `build`).
        self._cam_meta: list[dict[str, Any]] = self._plan_cameras()
        self._cameras: dict[str, Any] = {}
        # 2-D lidar: a PhysX raycast fan produces real /scan ranges against the
        # scene's obstacles (built in `build` when the manifest declares a lidar_2d
        # sensor). It is cast from `_root_to_lidar` (the lidar frame in the robot
        # root frame, read at build); `_scan_z` is the beam height above the floor
        # the robot stands on, used only when the lidar declares no parent_frame.
        self._lidar: dict[str, Any] | None = next(
            (s for s in robot_spec.get("sensors", []) if s.get("modality") == "lidar_2d"), None
        )
        self._scan_query: Any = None
        self._scan_z = 0.30
        self._root_to_lidar: NDArray[np.float64] | None = None
        # DOF mapping, resolved post-reset once dof_names is populated.
        self._dof_index: dict[str, int] = {}
        # Gravity feed-forward: DOF indices, their k, the gravity-force column offset
        # (6 on a floating base, whose root wrench leads the vector) and effort caps.
        self._gravity_idx: NDArray[np.int64] = np.zeros(0, dtype=np.int64)
        self._gravity_k: NDArray[np.float32] = np.zeros(0, dtype=np.float32)
        self._gravity_col_offset = 0
        self._gravity_cap: NDArray[np.float32] = np.zeros(0, dtype=np.float32)
        # `set_gravity_compensation`: the feed-forward is on unless a skill switched it off.
        self._gravity_on = True
        self._arm_dof_idx: list[int] = []
        # Commanded joint targets (full DOF vector). A NaN action slot keeps its
        # entry here, so holding never re-targets wherever gravity has dragged
        # the arm. Re-seeded from the articulation at every reset.
        self._target: NDArray[np.float32] | None = None

    def _plan_cameras(self) -> list[dict[str, Any]]:
        """Plan one base-relative camera per manifest RGB/depth sensor.

        Each entry: ``{name, key, modality, offset_pos (base frame xyz), offset_euler
        (deg)}``. RGB sensors are keyed by their ``vla_feature_key`` suffix
        (``camera1``…) so ``SimSensorBridge`` finds them; depth sensors are keyed by
        the sensor ``name`` (the bridge's depth obs key). Offsets give each camera a
        distinct, workspace-facing viewpoint (the manifest carries no Isaac-frame
        extrinsics) — robot-mounted, so they translate/rotate with the base.
        """
        # base frame: x forward, y left, z up. (pos, euler_deg=[roll,pitch,yaw]).
        rgb_offsets = [
            ((1.5, 0.0, 1.0), (0.0, 35.0, 180.0)),  # front, look back + down
            ((1.3, -0.7, 1.1), (0.0, 38.0, 205.0)),  # front-right
            ((0.5, 0.0, 1.7), (0.0, 75.0, 180.0)),  # top-down over the workspace
        ]
        # Depth faces FORWARD (+x) and down — obstacle/ground sensing ahead of the
        # base, where a mobile manipulator drives (yaw 0, unlike the back-facing
        # manipulation agentviews above).
        depth_offset = ((0.30, 0.0, 0.75), (0.0, 20.0, 0.0))
        plan: list[dict[str, Any]] = []
        mounts: dict[str, Any] = self._spec.get("camera_mounts") or {}
        rgb_i = 0
        for s in self._spec.get("sensors", []):
            modality = s.get("modality")
            if modality == "rgb":
                pos, euler = rgb_offsets[min(rgb_i, len(rgb_offsets) - 1)]
                rgb_i += 1
                key = (
                    str(s["vla_feature_key"]).rsplit(".", 1)[-1]
                    if s.get("vla_feature_key")
                    else s.get("name", "camera1")  # sensor name (canonical form)
                )
                plan.append(
                    {
                        "name": s["name"],
                        "key": key,
                        "modality": "rgb",
                        "offset_pos": pos,
                        "offset_euler": euler,
                        "mount": mounts.get(s["name"]),
                        "intrinsics": s.get("intrinsics"),
                    }
                )
            elif modality == "depth":
                pos, euler = depth_offset
                plan.append(
                    {
                        "name": s["name"],
                        "key": s["name"],
                        "modality": "depth",
                        "offset_pos": pos,
                        "offset_euler": euler,
                        "range_max_m": s.get("range_max_m"),
                        "mount": mounts.get(s["name"]),
                        "intrinsics": s.get("intrinsics"),
                    }
                )
        return plan

    # ── build ────────────────────────────────────────────────────────────────

    def _create_world(self) -> None:
        """The World, its physics scene, the environment (or a ground plane) and the lights."""
        from isaacsim.core.api import World

        # NOTE: no device="cuda:0" — forcing GPU PhysX hangs the first warmup for
        # minutes on an 8 GB laptop GPU (per the PoC notes). Default device
        # renders the same scene in ~15 s.
        # One env.step = one control period: physics at the smallest multiple of the
        # manifest control rate >= 60 Hz. rendering_dt must equal physics_dt: a
        # rendered world.step() runs app.update(), which advances rendering_dt.
        dt = physics_dt_for(self._control_freq_hz)
        self._world = World(stage_units_in_meters=1.0, physics_dt=dt, rendering_dt=dt)
        self._apply_physx_scene()
        if self._environment_usd:
            self._add_environment(self._environment_usd)
        else:
            self._world.scene.add_default_ground_plane()
        self._add_dome_light()

    def build(self) -> None:
        """Import the manifest robot's URDF and stand up cameras + the world."""
        self.build_all([self])

    @staticmethod
    def build_all(scenes: Sequence[IsaacManifestScene]) -> None:
        """Stand up one world holding the robot of every scene in ``scenes`` (openral-pro#99).

        The first scene owns the world: its spec's physics, environment, lights and render
        settings, and the scene objects every robot shares (the others are handed the same
        object registries, ``_share_world``). Each robot keeps its own prim, articulation,
        cameras, odometry, action layout and link attachments. With one scene the build is
        the one-robot build, step for step.

        Raises:
            ValueError: duplicate or missing robot names, or robots whose control periods
                differ (one world step is one control period of every robot).
        """
        # ponytail: the world-level spec keys (physx_scene, dome_light, strip_xform_colliders,
        # stage_objects, rtx_settings) are read from the first robot's spec only; the others'
        # are ignored. Move them to a scene-level argument if two robot specs ever disagree.
        owner = scenes[0]
        peers: dict[str, IsaacSceneBase] = {s.name: s for s in scenes}
        if len(peers) != len(scenes) or (len(scenes) > 1 and "" in peers):
            raise ValueError(
                f"each robot of a scene of several needs its own name, got {[s.name for s in scenes]}"
            )
        # Isaac >= 6 converts the URDF to a USD file first — its importer opens
        # its own stage, so this must run before World() owns a fresh one.
        usds = [s._convert_urdf() for s in scenes]
        if usds[0] is not None:
            from isaacsim.core.utils.stage import create_new_stage

            create_new_stage()
        owner._create_world()
        for s, usd in zip(scenes, usds, strict=True):
            s._peers = peers
            if s is not owner:
                s._share_world(owner)
            s._add_robot(usd)
        # On the bare bring-up stage a lidar robot gets a few static obstacles so
        # /scan, slam, and Nav2 have real geometry to map + avoid (a bare ground
        # plane returns no hits). An environment USD brings its own geometry.
        if any(s._lidar is not None for s in scenes) and not owner._environment_usd:
            owner._add_obstacles()
        owner._add_objects()
        owner._add_stage_objects()
        for s in scenes:
            s._add_robot_rig()
        add_overview_camera()
        owner._world.reset()
        # Opening/importing a stage can restore renderer defaults. Apply the
        # requested settings after those operations and before the first image.
        _configure_rendering(owner._spec)
        for s in scenes:
            s._finish_robot()
        finish_overview_camera()
        ticks = {s.name: s.sim_dt_per_tick_s for s in scenes}
        if len(set(ticks.values())) > 1:
            raise ValueError(f"robots sharing a world must step at one control period: {ticks}")

    def _share_world(self, owner: IsaacManifestScene) -> None:
        """Make this robot's scene a second robot in ``owner``'s world: one World, one set of objects."""
        self._world = owner._world
        self._owns_world = False
        self._objects = owner._objects
        self._object_prims = owner._object_prims
        self._object_footprints = owner._object_footprints
        self._object_nominal = owner._object_nominal
        self._carried_xforms = owner._carried_xforms

    def _robots(self) -> list[IsaacManifestScene]:
        """Every robot sharing this world (``_peers``), this one included."""
        return [p for p in self._peers.values() if isinstance(p, IsaacManifestScene)]

    def _add_robot(self, robot_usd: str | None) -> None:
        """Import this robot into the world and register its articulation."""
        import isaacsim.core.utils.numpy.rotations as rot_utils
        import omni.kit.commands
        from isaacsim.core.api.robots import Robot
        from isaacsim.core.utils.types import ArticulationAction

        self._ArticulationAction = ArticulationAction
        self._euler_to_quat = rot_utils.euler_angles_to_quats

        if self._diff_drive is not None:
            import carb

            # PhysX's exact cylinder barely contacts a box floor: the drive wheels carried no
            # weight, the frictionless casters did, and the wheels spun in place while odometry
            # ran on (q5090, AMR aisle). Approximated as convex hulls they grip. Global setting.
            carb.settings.get_settings().set("/physics/collisionApproximateCylinders", True)

        prim_path = (
            self._reference_robot(robot_usd)
            if robot_usd is not None
            else self._import_urdf(omni.kit.commands)
        )
        self._robot_prim = prim_path
        # The root rigid body and its pose in the root frame, read NOW — at the import
        # pose. Once the robot is placed, PhysX writes the body's world pose back while
        # the pinned root Xform stays at the origin, so the same read later returns the
        # spawn offset (and a camera mounted through it lands back at the origin).
        root_body = self._root_rigid_body_prim()
        if root_body:
            self._root_body = (root_body, self._relative_to_root(root_body))
        # Pose of the manifest base_frame link in the robot root's frame, read at the
        # import pose for the same reason: depth clouds are published in base_frame,
        # which need not be the URDF root (OpenArm's openarm_base sits 0.698 m above
        # it). Read after placement, a base_frame that IS a URDF link (SO-101 `base`)
        # returned the spawn pose, so _world_from_base applied the spawn twice.
        self._root_to_base = self._link_offset(self._spec.get("base_frame"))
        # The lidar frame in the root frame, read at the import pose for the same reason,
        # when the lidar rides a link of the imported robot (OpenAMRobot's lidar_link). A
        # parent_frame that is no URDF link keeps the base-frame fan at `_scan_z`:
        # panda_mobile's Isaac model is the arm alone with its root on the floor, so its
        # manifest mount (base_link - 0.40 m, for RoboCasa's 0.70 m platform) would cast
        # the fan 0.40 m under the floor.
        lidar = self._lidar or {}
        if lidar.get("parent_frame"):
            try:
                path: str | None = self._link_prim_path(lidar["parent_frame"])
            except ValueError:
                path = None
            if path is not None:
                mount = mount_matrix(lidar.get("static_transform_xyz_rpy"))
                self._root_to_lidar = np.matmul(self._relative_to_root(path), mount)
        if self._lidar is not None:
            if self._root_to_lidar is not None:
                where = (
                    f"mount on {lidar['parent_frame']!r}: root-frame xyz "
                    f"{np.round(self._root_to_lidar[:3, 3], 3).tolist()}"
                )
            else:
                where = f"base frame, {self._scan_z:.2f} m above the spawn z"
            print(f"[isaac_manifest_scene] lidar fan: {where}", flush=True)
        from isaacsim.core.utils.stage import get_current_stage

        # World.reset() initializes physics before the post-reset teleport.
        # Seed the imported joints too, so its first contact pass uses the
        # requested pose rather than the URDF zero pose among the scene props.
        from pxr import PhysxSchema, Usd, UsdPhysics

        initial_dofs: dict[str, float] = {}
        for (kind, ref), value in zip(self._slot_plan, self._initial_slots, strict=True):
            if np.isnan(value):
                continue
            if kind == "arm":
                initial_dofs[ref] = float(value)
            else:
                lead = manifest_to_urdf_gripper(ref, float(value))
                initial_dofs[ref["leader"]] = lead
                for follower in ref["followers"]:
                    initial_dofs[follower["dof"]] = float(follower["multiplier"]) * lead + float(
                        follower["offset"]
                    )
        for prim in Usd.PrimRange(get_current_stage().GetPrimAtPath(prim_path)):
            if prim.GetName() not in initial_dofs:
                continue
            angular = prim.IsA(UsdPhysics.RevoluteJoint)
            axis = UsdPhysics.Tokens.angular if angular else UsdPhysics.Tokens.linear
            value = initial_dofs[prim.GetName()]
            PhysxSchema.JointStateAPI.Apply(prim, axis).CreatePositionAttr(
                float(np.degrees(value)) if angular else value
            )

        finger_joints = [
            name
            for g in self._spec.get("grippers") or []
            for name in (g["leader"], *(f["dof"] for f in g["followers"]))
        ]
        colors = self._spec.get("robot_material_colors") or {}
        if colors:
            changed = recolor_robot_materials(get_current_stage(), prim_path, colors)
            print(
                f"[isaac_manifest_scene] robot material colours {colors}: "
                f"{len(changed)} material(s) recoloured {sorted(changed)}"
                + ("" if changed else " — WARNING: no robot material matched"),
                flush=True,
            )
        if self._diff_drive is not None:
            casters = bind_frictionless(get_current_stage(), prim_path, self._diff_drive["casters"])
            print(
                f"[isaac_manifest_scene] wheel-driven base: {self._diff_drive['left']} / "
                f"{self._diff_drive['right']} (track {self._diff_drive['separation']} m, radius "
                f"{self._diff_drive['radius']} m, ramp {self._diff_drive['accel']}); "
                f"frictionless casters on {len(casters)} prim(s)",
                flush=True,
            )
        result = apply_finger_friction(get_current_stage(), prim_path, finger_joints)
        print(
            f"[isaac_manifest_scene] finger friction {_FINGER_FRICTION} bound on "
            f"{len(result.bound)} prim(s) for joints {finger_joints}, combine="
            + (
                "max"
                if result.combine_max
                else "n/a (no pad)"
                if not result.bound
                else "average (PhysxSchema unavailable)"
            ),
            flush=True,
        )
        if not result.bound:
            print(
                "[isaac_manifest_scene] WARNING: NO finger link found, the fingers keep "
                "PhysX's default friction",
                flush=True,
            )
        elif result.missing_joints:
            print(
                f"[isaac_manifest_scene] WARNING: finger joints {result.missing_joints} not "
                "found, those fingers keep PhysX's default friction (asymmetric grip)",
                flush=True,
            )
        if result.bound and not result.combine_max:
            print(
                "[isaac_manifest_scene] WARNING: PhysxSchema unavailable, friction combine is "
                "average (a low-friction prop drags the pad below its nominal value)",
                flush=True,
            )
        if result.displaced:
            print(
                "[isaac_manifest_scene] WARNING: finger colliders already carried a physics "
                f"material, replaced by the pad: {result.displaced}",
                flush=True,
            )
        wx, wy, wz, wyaw = self._world_pose()
        self._set_anchor(wx, wy, wz, wyaw)
        self._robot = self._world.scene.add(
            Robot(
                prim_path=prim_path,
                name=f"robot_{self.name}" if self.name else "robot",
                position=np.array([wx, wy, wz]),
                orientation=_yaw_quat(wyaw),
            )
        )

    def _add_robot_rig(self) -> None:
        """This robot's link attachments, cameras and contact reports (before the world resets)."""
        from isaacsim.core.utils.stage import get_current_stage
        from isaacsim.sensors.camera import Camera

        self._add_link_attachments()

        # One Camera per planned sensor. A bare deploy scene with no RGB sensor
        # still gets a default camera1 so the obs always carries a frame.
        if not any(m["modality"] == "rgb" for m in self._cam_meta):
            self._cam_meta.insert(
                0,
                {
                    "name": "camera1",
                    "key": "camera1",
                    "modality": "rgb",
                    "offset_pos": (1.5, 0.0, 1.0),
                    "offset_euler": (0.0, 35.0, 180.0),
                },
            )
        for meta in self._cam_meta:
            # A camera on no link sits under /World, named for its robot in a scene of several.
            parent = self._mount_parent(meta["mount"])[0] if meta.get("mount") else "/World"
            # A link inside an instanced subtree (r1pro's converted USD: zed_link) is an
            # instance proxy, which cannot parent the camera prim.
            _deinstance_to(get_current_stage(), parent)
            stem = f"cam_{self.name}_" if self.name and not meta.get("mount") else "cam_"
            cam = Camera(
                prim_path=f"{parent}/{stem}{meta['name']}",
                resolution=camera_resolution(meta, self.obs_width, self.obs_height),
            )
            self._cameras[meta["name"]] = cam

        self._enable_contact_reports()

    def _finish_robot(self) -> None:
        """Once the world has reset: cameras, placement, DOF map, time base and lidar."""
        for meta in self._cam_meta:
            cam = self._cameras[meta["name"]]
            cam.initialize()
            # The camera refreshes its frame time (``_frame_time_ns``) only once 1 /
            # get_frequency() of sim time has passed (Kit's run-loop rate, 60 Hz by
            # default). One frame per control tick at or above that rate would leave
            # frames with a stale time beside fresh pixels (issue #361).
            gate_hz = float(cam.get_frequency())
            if 0.0 < gate_hz <= self._control_freq_hz:
                print(
                    f"[IsaacManifestScene] WARNING camera {meta['name']!r}: frame times "
                    f"refresh at most at {gate_hz:.4g} Hz, but the robot steps at "
                    f"{self._control_freq_hz:.4g} Hz; some image_time_ns will be stale.",
                    flush=True,
                )
            cam.set_clipping_range(_CAM_NEAR_M, _CAM_FAR_M)
            hfov = camera_hfov_deg(meta)
            if hfov is not None:
                aperture = 2.0 * cam.get_focal_length() * float(np.tan(np.radians(hfov) / 2.0))
                cam.set_horizontal_aperture(aperture)
                width, height = camera_resolution(meta, self.obs_width, self.obs_height)
                cam.set_vertical_aperture(aperture * height / width)
            _configure_rgb_projection(cam, meta)
            if meta.get("mount"):
                self._mount_camera(cam, meta["mount"])
            if meta["modality"] == "depth":
                # distance_to_image_plane → the depth array we deproject to a cloud.
                cam.add_distance_to_image_plane_to_frame()
        self._place_robot()
        self._resolve_dof_mapping()
        self._fix_time_base()
        self._after_world_reset()
        if self._lidar is not None:
            from omni.physx import get_physx_scene_query_interface

            self._scan_query = get_physx_scene_query_interface()

    def _fix_time_base(self) -> None:
        """Resolve substeps from the built World's nominal configured dt.

        Read after the stage is complete, so an environment USD that carries its own
        physics scene cannot change the configured dt behind the resolved time base. Refuses a
        rendering dt that differs from the physics dt (the rendered substep would then
        advance a different interval). The kinematic base integrates the resolved tick.
        """
        physics_dt = float(self._world.get_physics_dt())
        rendering_dt = float(self._world.get_rendering_dt())
        if not math.isclose(rendering_dt, physics_dt, rel_tol=1e-6):
            raise ValueError(
                f"Isaac World runs physics at {physics_dt:.6f} s but renders every "
                f"{rendering_dt:.6f} s; a rendered step would not advance one physics step."
            )
        self.resolve_time_base(physics_dt, self._control_freq_hz)
        tick = self.sim_dt_per_tick_s
        assert tick is not None  # reason: set by resolve_time_base
        self._base_dt = tick

    def _add_environment(self, usd: str) -> None:
        """Reference an environment USD under ``/World/environment``.

        ``usd`` is a local path, an ``http(s)://`` / ``omniverse://`` URL, or
        ``isaac:<path>`` — a path under the installed Isaac Sim's own asset root
        (``get_assets_root_path()``, e.g.
        ``isaac:Isaac/Environments/Simple_Warehouse/warehouse.usd``), so the
        asset version always matches the sidecar's Isaac release. Isaac's own
        assets are licensed for use inside Isaac Sim, which is exactly where they
        are loaded here — never converted or vendored.

        The environment replaces the default ground plane: it must carry its own
        floor collider (Isaac's environments do).
        """
        from isaacsim.core.utils.stage import add_reference_to_stage

        usd = self._resolve_usd(usd)
        print(f"[isaac_manifest_scene] environment: {usd}", flush=True)
        add_reference_to_stage(usd_path=usd, prim_path="/World/environment")
        if self._spec.get("strip_xform_colliders"):
            from isaacsim.core.utils.stage import get_current_stage
            from pxr import Usd, UsdPhysics

            stage = get_current_stage()
            stripped = [
                p
                for p in Usd.PrimRange(stage.GetPrimAtPath("/World/environment"))
                if p.GetTypeName() == "Xform" and p.HasAPI(UsdPhysics.CollisionAPI)
            ]
            for p in stripped:
                p.RemoveAPI(UsdPhysics.CollisionAPI)
            print(
                f"[isaac_manifest_scene] strip_xform_colliders: removed CollisionAPI from "
                f"{len(stripped)} Xform prim(s) of the environment",
                flush=True,
            )

    def _add_dome_light(self) -> None:
        """Add the spec's ``dome_light`` (for a stage that ships no lights), if any."""
        light = self._spec.get("dome_light")
        if not light:
            return
        from isaacsim.core.utils.stage import get_current_stage
        from pxr import Gf, UsdLux

        dome = UsdLux.DomeLight.Define(get_current_stage(), "/World/dome_light")
        dome.CreateIntensityAttr(float(light["intensity"]))
        dome.CreateColorAttr(Gf.Vec3f(*(float(c) for c in light["color"])))
        print(f"[isaac_manifest_scene] dome light {light}", flush=True)

    def _add_stage_objects(self) -> None:
        """Register the environment's own rigid bodies (``stage_objects``) as scene objects.

        Each ``{"name", "prim"}`` names a prim below the environment's default prim;
        registered with the World, so ``world.reset()`` returns it to its authored pose.

        Raises:
            RuntimeError: the prim is missing or carries no rigid body.
        """
        objs = list(self._spec.get("stage_objects") or [])
        if not objs:
            return
        from isaacsim.core.prims import SingleRigidPrim
        from isaacsim.core.utils.stage import get_current_stage
        from pxr import UsdPhysics

        stage = get_current_stage()
        for obj in objs:
            path = f"/World/environment/{obj['prim']}"
            prim = stage.GetPrimAtPath(path)
            if not prim.IsValid() or not prim.HasAPI(UsdPhysics.RigidBodyAPI):
                raise RuntimeError(
                    f"stage object {obj['name']!r}: {path} "
                    + ("carries no rigid body" if prim.IsValid() else "is not in the stage")
                )
            name = str(obj["name"])
            self._object_prims[name] = self._world.scene.add(
                SingleRigidPrim(prim_path=path, name=name)
            )
            pos = self._object_prims[name].get_world_pose()[0]
            print(
                f"[isaac_manifest_scene] stage object {name} = {path} at "
                f"{[round(float(v), 4) for v in pos]}",
                flush=True,
            )

    def _add_link_attachments(self) -> None:
        """Make each ``link_attachments`` prim a kinematic body that rides its robot link.

        The prim keeps the pose it is authored at relative to the link with the robot at
        its spawn and the joints at the import pose. Kinematic, so PhysX gives it the
        velocity of each move and what rests on it is carried by friction.

        Raises:
            RuntimeError: the prim is missing, is an instance proxy (it cannot be authored
                on), the link is not in the imported robot, or the prim's bounds centre is
                over ``_ATTACHMENT_POSE_TOLERANCE_M`` from its declared ``collision`` boxes'
                (``attachment_pose_offset_m``; #834: a spawn moved without its tote put the
                tote inside the lift and PhysX threw the robot out of the scene).
        """
        from isaacsim.core.utils.stage import get_current_stage
        from pxr import UsdGeom, UsdPhysics

        stage = get_current_stage()
        cache = UsdGeom.XformCache()
        wx, wy, wz, wyaw = self._world_pose()
        world_from_root = pose_matrix((wx, wy, wz), _yaw_quat(wyaw))
        for att in self._spec.get("link_attachments") or []:
            path = f"/World/environment/{att['prim']}"
            prim = stage.GetPrimAtPath(path)
            if not prim.IsValid():
                raise RuntimeError(f"link attachment {path} is not in the stage")
            if prim.IsInstanceProxy():
                raise RuntimeError(
                    f"link attachment {path} is inside an instanceable prim: make that prim "
                    "non-instanceable in the environment USD so the attachment can be authored"
                )
            link = str(att["link"])
            try:
                link_path = self._link_prim_path(link)
            except ValueError:
                raise RuntimeError(
                    f"link attachment {path}: link {link!r} is not in the imported robot"
                ) from None
            # The link's own world pose, not root-relative: Isaac >= 6 places the links at
            # the spawn while the root Xform stays at the import origin.
            world_from_link = np.asarray(
                cache.GetLocalToWorldTransform(stage.GetPrimAtPath(link_path)), dtype=np.float64
            ).T
            world_from_prim = np.asarray(cache.GetLocalToWorldTransform(prim), dtype=np.float64).T
            parent = np.asarray(
                cache.GetLocalToWorldTransform(prim.GetParent()), dtype=np.float64
            ).T
            UsdPhysics.RigidBodyAPI.Apply(prim).CreateKinematicEnabledAttr(True)
            lo, hi = prim_own_bounds(prim)
            link_from_prim = np.asarray(
                np.linalg.inv(world_from_link) @ world_from_prim, dtype=np.float64
            )
            offset = attachment_pose_offset_m(link_from_prim, (lo, hi), att.get("collision_center"))
            if attachment_pose_refused(offset):
                raise RuntimeError(
                    f"link attachment {path} sits {offset:.3f} m from where its collision "
                    f"boxes put it on {link!r} (tolerance {_ATTACHMENT_POSE_TOLERANCE_M} m): "
                    "the robot's spawn (base_pose) was likely moved without moving this prim, "
                    "or the prim without the robot; move both together or regenerate the scene"
                )
            xform = UsdGeom.Xformable(prim)
            xform.ClearXformOpOrder()
            self._attachments.append(
                LinkAttachment(
                    prim=path,
                    link=link,
                    xform_op=xform.AddTransformOp(opSuffix="attachment"),
                    parent_from_world=np.asarray(np.linalg.inv(parent), dtype=np.float64),
                    link_from_prim=link_from_prim,
                    root_from_link=np.asarray(
                        np.linalg.inv(world_from_root) @ world_from_link, dtype=np.float64
                    ),
                    carries=tuple(att.get("carries") or ()),
                    local_bounds=(lo, hi),
                )
            )
            print(
                f"[isaac_manifest_scene] {path} rides {link} (kinematic), at "
                f"{np.round(world_from_prim[:3, 3], 4).tolist()}"
                + ("" if offset is None else f", {offset:.3f} m from its collision boxes"),
                flush=True,
            )
        for att in self._attachments:
            att.reset_root_from_link = att.root_from_link.copy()
            self._set_attachment(att, world_from_root @ att.root_from_link)

    def _set_attachment(self, att: LinkAttachment, world_from_link: NDArray[np.float64]) -> None:
        """Pose ``att`` on its link at ``world_from_link``; skip an unchanged pose."""
        from pxr import Gf

        local = attachment_local_pose(att.parent_from_world, world_from_link, att.link_from_prim)
        if att.last_local is not None and np.allclose(local, att.last_local, atol=1e-9):
            return
        att.xform_op.Set(Gf.Matrix4d(local.T.tolist()))
        att.last_local = local
        if att.held:
            world_from_prim = world_from_link @ att.link_from_prim
            for name, prim_from_object in att.held.items():
                world = world_from_prim @ prim_from_object
                position, orientation = world[:3, 3], matrix_quat_wxyz(world)
                self._object_prims[name].set_world_pose(position=position, orientation=orientation)
                # The physics-view write above moves the body in PhysX only; RTX renders the
                # stage's transform, which a kinematic body never writes back, so a carried
                # carton stayed drawn where it was captured while PhysX moved it (q5090,
                # 2026-11-16: PhysX read back the commanded pose for the whole drive). Write
                # the stage transform too, as the tote's own xform op does.
                # ponytail: one USD write per substep per carried object; batch them in an
                # Sdf.ChangeBlock if many cartons ride at once.
                self._carried_xform(name).set_world_pose(position=position, orientation=orientation)

    def _carried_xform(self, name: str) -> Any:  # reason: isaacsim.core.prims.SingleXFormPrim
        """A stage-transform (USD) handle on scene object ``name``, created on first use."""
        if name not in self._carried_xforms:
            from isaacsim.core.prims import SingleXFormPrim

            self._carried_xforms[name] = SingleXFormPrim(self._object_prims[name].prim_path)
        return self._carried_xforms[name]

    def _object_world(self, name: str) -> NDArray[np.float64]:
        """World pose of scene object ``name`` as PhysX holds it."""
        return pose_matrix(*self._object_prims[name].get_world_pose())

    def _set_kinematic(self, name: str, kinematic: bool) -> None:
        """Make scene object ``name`` kinematic (carried) or dynamic again (released)."""
        from isaacsim.core.utils.stage import get_current_stage
        from pxr import UsdPhysics

        prim = get_current_stage().GetPrimAtPath(self._object_prims[name].prim_path)
        UsdPhysics.RigidBodyAPI(prim).GetKinematicEnabledAttr().Set(kinematic)

    def _capture_carried(self) -> None:
        """Hold each ``carries`` object that lies inside its attachment, rigidly, where it is.

        Run at reset and whenever the base is commanded to drive: a carton resting in the
        tote then rides it exactly instead of sliding with every acceleration. An object
        outside the attachment's bounds (already placed on a shelf) is left free.
        """
        for att in self._attachments:
            if not att.carries or att.local_bounds is None or att.last_local is None:
                continue
            world_from_prim = np.linalg.inv(att.parent_from_world) @ att.last_local
            prim_from_world = np.linalg.inv(world_from_prim)
            lo, hi = att.local_bounds
            captured = False
            for name in att.carries:
                if name in att.held:
                    continue
                prim_from_object = prim_from_world @ self._object_world(name)
                if not np.all((lo <= prim_from_object[:3, 3]) & (prim_from_object[:3, 3] <= hi)):
                    continue
                self._set_kinematic(name, True)
                att.held[name] = prim_from_object
                captured = True
            if captured:
                print(
                    f"[isaac_manifest_scene] {att.prim} carries {sorted(att.held)} rigidly",
                    flush=True,
                )

    def _release_carried(self) -> None:
        """Release every carried object: dynamic again, at rest where it was held."""
        for att in self._attachments:
            if not att.held:
                continue
            for name in att.held:
                self._set_kinematic(name, False)
                self._object_prims[name].set_linear_velocity(np.zeros(3))
                self._object_prims[name].set_angular_velocity(np.zeros(3))
            print(
                f"[isaac_manifest_scene] {att.prim} releases {sorted(att.held)}: the arms move",
                flush=True,
            )
            att.held.clear()

    def _follow_links(self) -> None:
        """Re-pose each attachment on its link where PhysX holds it (a lift moves it).

        Runs before every physics substep. Skipped once right after a base move: the
        link readback still shows the pre-teleport pose until physics steps, and
        ``_place_robot`` has already posed the attachments for the new root.
        """
        if not self._attachments:
            return
        if self._attachments_follow_root:
            self._attachments_follow_root = False
            return
        wx, wy, wz, wyaw = self._world_pose()
        root_from_world = np.linalg.inv(pose_matrix((wx, wy, wz), _yaw_quat(wyaw)))
        links = self._physx_link_worlds([a.link for a in self._attachments])
        for att in self._attachments:
            world_from_link = links.get(att.link)
            if world_from_link is None:
                if not att.warned:
                    print(
                        f"[isaac_manifest_scene] WARNING: {att.link} is no articulation body; "
                        f"{att.prim} follows the base only, not that link's joints",
                        flush=True,
                    )
                    att.warned = True
                continue
            # Relative to the commanded root, the frame _place_robot composes it with.
            att.root_from_link = np.asarray(root_from_world @ world_from_link, dtype=np.float64)
            self._set_attachment(att, world_from_link)

    def _physx_link_worlds(self, links: list[str]) -> dict[str, NDArray[np.float64]]:
        """World pose of each named link as PhysX holds it (one tensor fetch); absent ones left out."""
        art = getattr(self._robot, "_articulation_view", None)
        view = getattr(art, "_physics_view", None)
        names = [str(b) for b in (getattr(art, "body_names", None) or [])]
        if view is None or not names:
            return {}
        tf = np.asarray(view.get_link_transforms(), dtype=np.float64).reshape(len(names), 7)
        out: dict[str, NDArray[np.float64]] = {}
        for link in links:
            if link in names:
                p = tf[names.index(link)]  # x y z qx qy qz qw (PhysX tensor order)
                out[link] = pose_matrix(p[:3], (p[6], p[3], p[4], p[5]))
        return out

    @staticmethod
    def _resolve_usd(usd: str) -> str:
        """Expand an ``isaac:<path>`` ref against the installed Isaac asset root."""
        if not usd.startswith("isaac:"):
            return usd
        try:
            from isaacsim.storage.native import get_assets_root_path
        except ImportError:  # Isaac Sim < 5.0
            from isaacsim.core.utils.nucleus import get_assets_root_path
        root = get_assets_root_path()
        if not root:
            raise RuntimeError(
                f"{usd!r}: Isaac Sim reports no asset root (get_assets_root_path() is "
                "empty) — offline host without a local asset pack? Use a local path or "
                "URL instead."
            )
        return f"{str(root).rstrip('/')}/{usd[len('isaac:') :].lstrip('/')}"

    def _add_objects(self) -> None:
        """Place the scene's extra USD objects; dynamic ones are graspable rigid bodies.

        Each object is ``{"usd", "name", "xyz", "roll", "pitch", "yaw", "dynamic"}`` (validated
        openral-side). A dynamic object without physics gets a rigid body on its
        root and convex-hull colliders on its meshes; one that already carries a
        rigid body (Isaac's ``Axis_Aligned_Physics`` YCB props) is used as is.
        Registered with the World scene, so ``world.reset()`` puts every object
        back at its declared pose.
        """
        if not self._objects:
            return
        from isaacsim.core.prims import SingleRigidPrim, SingleXFormPrim
        from isaacsim.core.utils.stage import add_reference_to_stage, get_current_stage
        from pxr import Usd, UsdGeom, UsdPhysics

        stage = get_current_stage()
        for obj in self._objects:
            path = f"/World/objects/{obj['name']}"
            add_reference_to_stage(usd_path=self._resolve_usd(str(obj["usd"])), prim_path=path)
            quat = _rpy_quat(
                float(obj.get("roll", 0.0)),
                float(obj.get("pitch", 0.0)),
                float(obj.get("yaw", 0.0)),
            )
            pos = np.asarray(obj["xyz"], dtype=np.float64)
            name = str(obj["name"])
            prim: Any
            if not obj.get("dynamic", True):
                prim = SingleXFormPrim(prim_path=path, name=name, position=pos, orientation=quat)
            else:
                subtree = list(Usd.PrimRange(stage.GetPrimAtPath(path)))
                body = next((p for p in subtree if p.HasAPI(UsdPhysics.RigidBodyAPI)), None)
                if body is None:
                    UsdPhysics.RigidBodyAPI.Apply(subtree[0])
                if not any(p.HasAPI(UsdPhysics.CollisionAPI) for p in subtree):
                    for mesh in (p for p in subtree if p.IsA(UsdGeom.Mesh)):
                        UsdPhysics.CollisionAPI.Apply(mesh)
                        UsdPhysics.MeshCollisionAPI.Apply(mesh).CreateApproximationAttr(
                            "convexHull"
                        )
                if body is not None and body != subtree[0]:
                    # The rigid body is a child prim: place the referencing root
                    # and let the body ride it.
                    SingleXFormPrim(prim_path=path, position=pos, orientation=quat)
                    prim = SingleRigidPrim(prim_path=str(body.GetPath()), name=name)
                else:
                    prim = SingleRigidPrim(
                        prim_path=path, name=name, position=pos, orientation=quat
                    )
            self._object_prims[name] = self._world.scene.add(prim)
            self._object_footprints[name] = _footprint(stage.GetPrimAtPath(path), obj)
            print(f"[isaac_manifest_scene] object {obj['name']} at {pos.tolist()}", flush=True)

    def _add_obstacles(self) -> None:
        """Add a few static boxes around the robot for lidar/slam/Nav2 to see."""
        from isaacsim.core.api.objects import FixedCuboid

        # (center xyz, half-ish scale) — a partial enclosure + scattered boxes.
        boxes = [
            ((3.0, 0.0, 0.5), (0.3, 4.0, 1.0)),  # wall ahead
            ((-3.0, 0.0, 0.5), (0.3, 4.0, 1.0)),  # wall behind
            ((1.6, 1.8, 0.5), (0.6, 0.6, 1.0)),  # box front-left
            ((-1.5, -2.0, 0.5), (0.8, 0.8, 1.0)),  # box back-right
        ]
        for i, (pos, scale) in enumerate(boxes):
            self._world.scene.add(
                FixedCuboid(
                    prim_path=f"/World/obstacle_{i}",
                    name=f"obstacle_{i}",
                    position=np.array(pos),
                    scale=np.array(scale),
                    color=np.array([0.4, 0.4, 0.45]),
                )
            )

    def _scan_ranges(self) -> NDArray[np.float32] | None:
        """A 2-D LaserScan range fan via PhysX raycasts from the lidar's mount.

        ``n_channels`` beams over ``[-π, π]`` (bridge convention) in the lidar
        frame the scan is published in (``lidar_world_pose``), or in the base
        frame at ``_scan_z`` for a lidar with no parent_frame; each ray starts at
        ``range_min_m``. Self-hits (the robot's own body) are skipped by
        identity per beam — see ``resolve_beam_range`` for the resolution
        and the #194 rationale. ``None`` when the manifest declares no lidar.
        """
        if self._scan_query is None or self._lidar is None:
            return None
        n = int(self._lidar.get("n_channels") or 360)
        rmin = float(self._lidar.get("range_min_m") or 0.0)
        rmax = float(self._lidar.get("range_max_m") or 12.0)
        base = self._planar_world()
        if self._root_to_lidar is not None:
            bx, by, z, byaw = lidar_world_pose(base, self._root_to_lidar)
        else:
            bx, by, bz, byaw = base
            z = bz + float(self._scan_z)
        out = np.empty(n, dtype=np.float32)
        step = 2.0 * np.pi / n
        for i in range(n):
            ang = -np.pi + i * step + byaw  # base beam angle, rotated to world
            out[i] = resolve_beam_range(
                self._scan_query.raycast_closest,
                robot_prim=self._robot_prim,
                origin_xy=(bx, by),
                angle_rad=ang,
                z=z,
                range_min_m=rmin,
                range_max_m=rmax,
                raycast_all=getattr(self._scan_query, "raycast_all", None),
            )
        return out

    def _link_prim_path(self, link: str | None) -> str:
        """The imported robot's prim for URDF ``link`` (``None`` / ``""``: the robot root)."""
        if not link:
            return self._robot_prim
        from isaacsim.core.utils.stage import get_current_stage
        from pxr import Usd

        root = get_current_stage().GetPrimAtPath(self._robot_prim)
        for prim in Usd.PrimRange(root):
            if prim.GetName() == link:
                return str(prim.GetPath())
        raise ValueError(f"camera mount / base_frame link {link!r} is not in the imported robot")

    def _link_offset(self, link: str | None) -> NDArray[np.float64]:
        """4x4 pose of ``link`` in the robot root frame (identity for the root or no link)."""
        if not link:
            return np.eye(4)
        try:
            path = self._link_prim_path(link)
        except ValueError:
            if link != self._spec.get("base_frame"):
                raise
            # base_frame is no URDF link (OpenArm's openarm_base): the manifest's
            # base_to_root transform, marshalled openral-side.
            return np.asarray(self._spec.get("root_to_base", np.eye(4)), dtype=np.float64)
        return self._relative_to_root(path)

    def _mount_parent(self, mount: dict[str, Any]) -> tuple[str, NDArray[np.float64]]:
        """``(parent prim, parent-from-link pose)`` for a camera mount.

        The mount's own link, or for a ``base_frame`` that is no URDF link the
        robot root plus the base offset.
        """
        link = mount.get("link")
        try:
            return self._link_prim_path(link), np.eye(4)
        except ValueError:
            if link != self._spec.get("base_frame"):
                raise
            # Not the robot root prim: Isaac >= 6 places a pinned robot by its world
            # anchor, so the root Xform stays at the import origin while PhysX moves
            # the links — a camera parented to the root renders (and reports its pose)
            # from the origin, not from the robot (2026-10-04: the OpenArm head camera
            # looked at the warehouse floor 5 m from the robot). The first rigid body
            # under the root is fixed to it and is moved with it; its offset from the
            # root is the import-time one (``self._root_body``).
            body, root_from_body = self._root_body
            if not body:
                raise ValueError(
                    f"no rigid body under {self._robot_prim!r} to mount {link!r} on"
                ) from None
            return body, np.linalg.inv(root_from_body) @ self._link_offset(link)

    def _root_rigid_body_prim(self) -> str:
        """The first rigid body under the robot root (a fixed-base robot's root link), or ``""``."""
        from isaacsim.core.utils.stage import get_current_stage
        from pxr import Usd, UsdPhysics

        root = get_current_stage().GetPrimAtPath(self._robot_prim)
        for prim in Usd.PrimRange(root):
            if prim.HasAPI(UsdPhysics.RigidBodyAPI):
                return str(prim.GetPath())
        return ""

    def _relative_to_root(self, prim_path: str) -> NDArray[np.float64]:
        """4x4 pose of ``prim_path`` in the robot root frame (the import pose, as USD holds it)."""
        from isaacsim.core.utils.stage import get_current_stage
        from pxr import UsdGeom

        stage = get_current_stage()
        rel, _reset = UsdGeom.XformCache().ComputeRelativeTransform(
            stage.GetPrimAtPath(prim_path), stage.GetPrimAtPath(self._robot_prim)
        )
        return np.asarray(rel, dtype=np.float64).T  # Gf is row-vector: transpose to column

    def _mount_camera(self, cam: Any, mount: dict[str, Any]) -> None:
        """Set a link-mounted camera's local pose from its scene mount."""
        from isaacsim.core.utils.numpy.rotations import (
            quats_to_rot_matrices,
            rot_matrices_to_quats,
        )

        xyz = np.asarray(mount["xyz"], dtype=np.float64)
        if mount.get("look_at") is not None:
            rot = look_at_matrix(xyz, np.asarray(mount["look_at"], dtype=np.float64))
        else:
            rot = quats_to_rot_matrices(np.asarray(mount["quat_wxyz"], dtype=np.float64)[None])[0]
        _parent, offset = self._mount_parent(mount)
        cam.set_local_pose(
            translation=offset[:3, :3] @ xyz + offset[:3, 3],
            orientation=rot_matrices_to_quats((offset[:3, :3] @ rot)[None])[0],
            camera_axes=mount.get("axes", "world"),
        )

    def _update_camera_poses(self) -> None:
        """Place every camera at its base-relative offset for the current base pose.

        The cameras are robot-mounted: as the kinematic base translates/rotates the
        viewpoints follow. base frame is planar (x, y, yaw), so the offset position
        rotates by yaw about z and the camera's euler yaw adds the base yaw.
        """
        bx, by, bz, byaw = self._planar_world()
        cos_y, sin_y = float(np.cos(byaw)), float(np.sin(byaw))
        byaw_deg = float(np.degrees(byaw))
        for meta in self._cam_meta:
            if meta.get("mount"):
                continue  # rides its link
            ox, oy, oz = meta["offset_pos"]
            wx = bx + cos_y * ox - sin_y * oy
            wy = by + sin_y * ox + cos_y * oy
            roll, pitch, yaw = meta["offset_euler"]
            quat = self._euler_to_quat(np.array([roll, pitch, yaw + byaw_deg]), degrees=True)
            self._cameras[meta["name"]].set_world_pose(np.array([wx, wy, bz + oz]), quat)

    def _convert_urdf(self) -> str | None:
        """Isaac >= 6: convert the URDF to a USD file; ``None`` on older Isaac.

        The 6.x importer (``URDFImporter``, built on ``urdf-usd-converter``)
        replaced the ``URDFParseAndImportFile`` command. It resolves
        ``package://`` meshes from the spec's ``ros_package_paths`` and authors
        position drives with explicit gains (``drive_gain_overrides``). It converts
        a mimic-free copy (``strip_urdf_mimics``).
        """
        try:
            from isaacsim.asset.importer.urdf import URDFImporter, URDFImporterConfig
        except ImportError:
            return None
        import os
        import tempfile

        source = str(self._spec["urdf_path"])
        work = tempfile.mkdtemp(prefix="openral_isaac_urdf_")
        urdf = os.path.join(work, os.path.basename(source))
        with open(source, encoding="utf-8") as src, open(urdf, "w", encoding="utf-8") as dst:
            dst.write(strip_urdf_mimics(src.read(), os.path.dirname(source)))
        stiffness, damping = drive_gain_overrides(self._spec.get("joint_drive_gains"))
        config = URDFImporterConfig(
            urdf_path=urdf,
            usd_path=os.path.join(work, "usd"),
            # Keep the kinematic tree faithful to the manifest: DOFs map by URDF
            # joint name.
            merge_fixed_joints=False,
            fix_base=self._fix_base,
            joint_target_type="position",
            override_joint_stiffness=stiffness,
            override_joint_damping=damping,
            ros_package_paths=list(self._spec.get("ros_package_paths") or []),
        )
        return str(URDFImporter(config).import_urdf())

    def _reference_robot(self, robot_usd: str) -> str:
        """Reference a converted robot USD into the stage; return its prim path.

        The converter's asset keeps its physics behind a ``Physics`` variant set
        (``none`` / ``physics`` / ``physx`` / ``mujoco``) with no default — PhysX
        is selected, else the robot has no articulation.
        """
        import re

        from isaacsim.core.utils.stage import add_reference_to_stage, get_current_stage
        from pxr import PhysxSchema, Sdf, Usd, UsdPhysics

        stage = get_current_stage()
        if self.name:
            # A scene of several robots: each under /World/robots/<name>. One robot keeps
            # its root-level prim, so an existing scene's paths do not change.
            from pxr import UsdGeom

            UsdGeom.Xform.Define(stage, "/World/robots")
            prim_path = f"/World/robots/{self.name}"
        else:
            prim_path = "/" + re.sub(r"\W", "_", str(self._spec.get("robot_id", "robot")))
        add_reference_to_stage(usd_path=robot_usd, prim_path=prim_path)
        variants = stage.GetPrimAtPath(prim_path).GetVariantSets()
        if "Physics" in variants.GetNames():
            variants.GetVariantSet("Physics").SetVariantSelection("physx")
        self._anchor_joint = next(
            (
                UsdPhysics.FixedJoint(p)
                for p in Usd.PrimRange(stage.GetPrimAtPath(prim_path))
                if p.IsA(UsdPhysics.FixedJoint)
                and [str(t) for t in UsdPhysics.FixedJoint(p).GetBody0Rel().GetTargets()]
                in ([], [prim_path])
            ),
            None,
        )
        if self._anchor_joint is not None and not self._fix_base:
            # A wheel-driven base floats: no world joint may pin its root.
            self._anchor_joint.GetPrim().CreateAttribute(
                "physics:jointEnabled", Sdf.ValueTypeNames.Bool
            ).Set(False)
            self._anchor_joint = None
        if self._anchor_joint is not None and self._fix_base:
            # The converter puts the root API on a body, creating a floating
            # articulation restrained by a solver joint. Mark the world joint
            # instead so PhysX creates a genuinely fixed-base articulation.
            # The importer's self-collision choice (allow_self_collision, False by
            # default) lives on that root as newton:selfCollisionEnabled. Carry it
            # over: a new root without it gets PhysX's default, self-collision ON,
            # and the robot's own links then hold its joints off target (OpenArm
            # left_joint1 0.265 rad for 0.3; panda wrists 0.2 rad off a zero pose).
            self_collide = False
            for prim in Usd.PrimRange(stage.GetPrimAtPath(prim_path)):
                if prim.HasAPI(UsdPhysics.ArticulationRootAPI):
                    flag = prim.GetAttribute("newton:selfCollisionEnabled")
                    if flag and flag.HasAuthoredValue():
                        self_collide = bool(flag.Get())
                    prim.RemoveAPI(UsdPhysics.ArticulationRootAPI)
            self._anchor_joint.GetBody0Rel().ClearTargets(True)
            root = self._anchor_joint.GetPrim()
            UsdPhysics.ArticulationRootAPI.Apply(root)
            PhysxSchema.PhysxArticulationAPI.Apply(root).CreateEnabledSelfCollisionsAttr(
                self_collide
            )
            print(
                f"[isaac_manifest_scene] fixed-base articulation rooted at {root.GetPath()}, "
                f"self-collision {'on' if self_collide else 'off'} (as imported)",
                flush=True,
            )
        self._cap_joint_efforts(stage, prim_path)
        self._uncap_zero_velocity_limits(stage, prim_path)
        self._match_follower_velocity_limits(stage, prim_path)
        self._set_collision_approximation(stage, prim_path)
        self._set_link_box_colliders(stage, prim_path)
        return prim_path

    def _uncap_zero_velocity_limits(self, stage: Any, prim_path: str) -> None:
        """Lift a joint velocity cap of 0 where the URDF left the velocity unset.

        The converter writes a missing or ``velocity="0"`` URDF limit (the SolidWorks
        exporter's "unset", on the Metal's fingers) as ``newton:velocityLimit = 0``, and
        PhysX then crawls the joint at ~0.6 mm/s (q5090 gripper probe, 2026-11-07: 1.7 of
        105 stroke in 45 ticks). Only a joint the source URDF really leaves unset
        (``urdf_unset_velocity_joints``) gets ``_UNSET_VELOCITY_CAP`` (no cap in practice);
        the drive's ``maxForce`` still bounds it. A 0 cap on any other joint (the URDF sets a
        velocity, or the prim name does not match the URDF's) is a ``RuntimeError``: left
        alone it would freeze the joint. Every change is logged.
        """
        from pxr import Sdf, Usd, UsdPhysics

        with open(str(self._spec["urdf_path"]), encoding="utf-8") as f:
            unset = urdf_unset_velocity_joints(f.read())
        for prim in Usd.PrimRange(stage.GetPrimAtPath(prim_path)):
            if not prim.IsA(UsdPhysics.Joint):
                continue
            attr = prim.GetAttribute("newton:velocityLimit")
            if not (attr and attr.HasAuthoredValue() and attr.Get() == 0.0):
                continue
            if prim.GetName() not in unset:
                # A 0 cap freezes the joint (~0.6 mm/s); refuse rather than run a robot
                # whose joint silently cannot move.
                raise RuntimeError(
                    f"joint {prim.GetName()}: the converter wrote velocity cap 0 but the URDF "
                    f"sets a velocity (URDF joints with it unset: {sorted(unset)})"
                )
            for name in ("physxJoint:maxJointVelocity", "newton:velocityLimit"):
                prim.CreateAttribute(name, Sdf.ValueTypeNames.Float).Set(_UNSET_VELOCITY_CAP)
            print(
                f"[isaac_manifest_scene] joint {prim.GetName()} velocity cap 0 (unset in the "
                f"URDF) -> {_UNSET_VELOCITY_CAP}",
                flush=True,
            )

    def _apply_physx_scene(self) -> None:
        """Author the spec's ``physx_scene`` contact settings on the World's physics scene."""
        settings = self._spec.get("physx_scene") or {}
        if not any(v is not None for v in settings.values()):
            return
        from isaacsim.core.utils.stage import get_current_stage
        from pxr import PhysxSchema, UsdPhysics

        scene = next((p for p in get_current_stage().Traverse() if p.IsA(UsdPhysics.Scene)), None)
        if scene is None:
            raise RuntimeError("physx_scene is set but the World has no UsdPhysics.Scene prim")
        api = PhysxSchema.PhysxSceneAPI.Apply(scene)
        if settings.get("friction_correlation_distance") is not None:
            api.CreateFrictionCorrelationDistanceAttr(
                float(settings["friction_correlation_distance"])
            )
        if settings.get("bounce_threshold") is not None:
            api.CreateBounceThresholdAttr(float(settings["bounce_threshold"]))
        print(f"[isaac_manifest_scene] physx scene {scene.GetPath()}: {settings}", flush=True)

    def _set_collision_approximation(self, stage: Any, prim_path: str) -> None:
        """Set each matching link's collider approximation (``collision_approximation``).

        The converter's colliders are instanceable, so a matching link's subtree is
        de-instanced first (instance proxies cannot be edited).
        """
        import re

        from pxr import Usd, UsdPhysics

        patterns = self._spec.get("collision_approximation") or {}
        if not patterns:
            return
        links = [
            p
            for p in Usd.PrimRange(stage.GetPrimAtPath(prim_path))
            if p.HasAPI(UsdPhysics.RigidBodyAPI)
            and any(re.fullmatch(pat, p.GetName()) for pat in patterns)
        ]
        for link in links:
            token = next(v for pat, v in patterns.items() if re.fullmatch(pat, link.GetName()))
            _deinstance(link)
            n = 0
            for prim in Usd.PrimRange(link):
                if prim.HasAPI(UsdPhysics.CollisionAPI) and prim.GetTypeName() == "Mesh":
                    UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr().Set(token)
                    n += 1
            print(
                f"[isaac_manifest_scene] link {link.GetName()}: {n} collider(s) -> {token}",
                flush=True,
            )

    def _set_link_box_colliders(self, stage: Any, prim_path: str) -> None:
        """Replace each named link's colliders with one box (``link_box_colliders``).

        The link's own collision prims are disabled (their visuals stay; a child link nested
        under it in the converted stage keeps its colliders), and an invisible
        ``guide`` cube at the link-frame ``xyz`` with the given half extents takes their
        place. The converter's colliders are instanceable, so the link is de-instanced first.
        """
        from pxr import Gf, Usd, UsdGeom, UsdPhysics

        boxes = self._spec.get("link_box_colliders") or {}
        if not boxes:
            return
        links = {
            p.GetName(): p
            for p in Usd.PrimRange(stage.GetPrimAtPath(prim_path))
            if p.HasAPI(UsdPhysics.RigidBodyAPI)
        }
        missing = sorted(set(boxes) - set(links))
        if missing:
            raise RuntimeError(f"link_box_colliders names no robot link: {missing}")
        for name, box in boxes.items():
            link = links[name]
            _deinstance(link)
            n = 0
            it = iter(Usd.PrimRange(link))
            for prim in it:
                if prim != link and prim.HasAPI(UsdPhysics.RigidBodyAPI):
                    it.PruneChildren()  # a nested child link keeps its own colliders
                    continue
                if prim.HasAPI(UsdPhysics.CollisionAPI):
                    UsdPhysics.CollisionAPI(prim).CreateCollisionEnabledAttr().Set(False)
                    n += 1
            cube = UsdGeom.Cube.Define(stage, link.GetPath().AppendChild("openral_box_collider"))
            cube.CreateSizeAttr().Set(2.0)
            cube.CreatePurposeAttr().Set(UsdGeom.Tokens.guide)
            xf = UsdGeom.Xformable(cube.GetPrim())
            xf.AddTranslateOp().Set(Gf.Vec3d(*box["xyz"]))
            xf.AddScaleOp().Set(Gf.Vec3f(*box["half_extents"]))
            UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
            print(
                f"[isaac_manifest_scene] link {name}: {n} collider(s) off -> box at "
                f"{box['xyz']} half {box['half_extents']}",
                flush=True,
            )

    def _cap_joint_efforts(self, stage: Any, prim_path: str) -> None:
        """Cap each matching joint's drive force (``joint_effort_limits``, N*m angular).

        LeIsaac's SO-101 tasks grip with the jaw limited to the object's mass / 0.15;
        at the URDF's full effort the jaw squeezes a light sphere out of its grasp.
        """
        import re

        from pxr import UsdPhysics

        limits = self._spec.get("joint_effort_limits") or {}
        if not limits:
            return
        from pxr import Usd

        for prim in Usd.PrimRange(stage.GetPrimAtPath(prim_path)):
            if not prim.IsA(UsdPhysics.Joint):
                continue
            cap = next(
                (float(v) for pat, v in limits.items() if re.fullmatch(pat, prim.GetName())),
                None,
            )
            if cap is None:
                continue
            kind = "angular" if prim.IsA(UsdPhysics.RevoluteJoint) else "linear"
            UsdPhysics.DriveAPI.Apply(prim, kind).CreateMaxForceAttr(cap)
            print(
                f"[isaac_manifest_scene] joint {prim.GetName()} drive maxForce capped at {cap}",
                flush=True,
            )

    def _match_follower_velocity_limits(self, stage: Any, prim_path: str) -> None:
        """Let each mimic follower move as fast as its leader drives it: |multiplier| x lead.

        A follower of a linkage the URDF tree cuts open (the Robotiq's knuckles and
        phalanges) is moved by its leader; its own URDF ``velocity`` (0.5 rad/s on the
        ros-industrial 2F-85, against the leader's 5.0) is no limit of the real jaw. Imported
        as the joint's velocity cap, it held the followers to ~2 deg per 15 Hz tick while the
        leader closed in two ticks (Spark R21 / gripper probe, 2026-10-21: 39 deg off).
        Only ever raises a follower's cap; a leader without a URDF velocity changes nothing.
        Only with ``gripper_followers_track: "measured"``: the two belong together.
        """
        from pxr import Sdf, Usd, UsdPhysics

        # Part of the measured-leader linkage (`gripper_followers_track: "measured"`): a scene
        # without it keeps the imported caps, the linkage the policy was evaluated on.
        if not self._grippers or self._spec.get("gripper_followers_track", "target") != "measured":
            return
        joints = {
            p.GetName(): p
            for p in Usd.PrimRange(stage.GetPrimAtPath(prim_path))
            if p.IsA(UsdPhysics.Joint)
        }
        attrs = ("physxJoint:maxJointVelocity", "newton:velocityLimit")

        def cap(prim: Any) -> float | None:
            for name in attrs:
                a = prim.GetAttribute(name)
                if a and a.HasAuthoredValue() and a.Get() is not None:
                    return float(a.Get())
            return None

        names = {
            str(n)
            for g in self._grippers
            for n in (g["leader"], *(f["dof"] for f in g["followers"]))
        }
        caps = {n: cap(joints[n]) if n in joints else None for n in names}
        for name, want in follower_velocity_caps(self._grippers, caps).items():
            if name not in joints:
                continue
            for attr in attrs:
                joints[name].CreateAttribute(attr, Sdf.ValueTypeNames.Float).Set(want)
            print(
                f"[isaac_manifest_scene] mimic follower {name} velocity cap {caps[name]} -> {want}",
                flush=True,
            )

    def _set_anchor(self, x: float, y: float, z: float, yaw: float) -> None:
        """Move the world-frame base anchor (Isaac >= 6) to a world pose."""
        if self._anchor_joint is None:
            return
        from pxr import Gf

        self._anchor_joint.GetLocalPos0Attr().Set(Gf.Vec3f(x, y, z))
        self._anchor_joint.GetLocalRot0Attr().Set(
            Gf.Quatf(float(np.cos(yaw / 2)), 0.0, 0.0, float(np.sin(yaw / 2)))
        )

    def _import_urdf(self, commands: Any) -> str:
        """Isaac < 6: run the command-based URDF importer; return the prim path."""
        if self.name:
            # ponytail: the < 6 importer picks the prim path itself; several robots need
            # Isaac >= 6 (`_reference_robot`). Pass a prim path to the command if ever needed.
            raise RuntimeError("a scene of several robots needs Isaac Sim >= 6 (URDFImporter)")
        urdf_path = str(self._spec["urdf_path"])
        _status, import_config = commands.execute("URDFCreateImportConfig")
        # Keep the kinematic tree faithful to the manifest: do NOT merge fixed
        # joints (we map DOFs by URDF joint name), import as position-drive.
        import_config.merge_fixed_joints = False
        import_config.fix_base = self._fix_base
        import_config.make_default_prim = False
        # World() already owns the PhysX scene + ground plane.
        import_config.create_physics_scene = False
        import_config.import_inertia_tensor = True
        import_config.distance_scale = 1.0
        result = commands.execute(
            "URDFParseAndImportFile",
            urdf_path=urdf_path,
            import_config=import_config,
        )
        # The command returns (success, prim_path); tolerate either a 2-tuple or a
        # bare path across Isaac point releases.
        prim_path = result[1] if isinstance(result, (tuple, list)) and len(result) > 1 else result
        if not prim_path:
            raise RuntimeError(f"URDF import returned no prim path for {urdf_path!r}")
        return str(prim_path)

    def _resolve_dof_mapping(self) -> None:
        """Index the imported articulation's DOFs by name (post-reset)."""
        dof_names = [str(n) for n in (self._robot.dof_names or [])]
        self._dof_index = {n: i for i, n in enumerate(dof_names)}
        missing = [n for n in self._arm_names if n not in self._dof_index]
        missing += [
            name
            for g in self._grippers
            for name in [g["leader"], *(f["dof"] for f in g["followers"])]
            if name not in self._dof_index
        ]
        if missing:
            raise RuntimeError(f"URDF joints {missing} are not DOFs of the imported robot.")
        self._arm_dof_idx = [self._dof_index[n] for n in self._arm_names]
        pairs = gravity_feed_forward_dofs(self._spec.get("gravity_compensation"), dof_names)
        self._gravity_idx = np.array([i for i, _ in pairs], dtype=np.int64)
        self._gravity_k = np.array([k for _, k in pairs], dtype=np.float32)
        if pairs:
            art = self._robot._articulation_view
            # A floating base's gravity forces lead with its 6 root components: the vector
            # is wider than the DOFs by exactly those.
            width = np.asarray(art._physics_view.get_gravity_compensation_forces()).shape[-1]
            self._gravity_col_offset = int(width) - len(dof_names)
            # The drive's effort cap (URDF effort / joint_effort_limits) bounds the
            # feed-forward too, as a real motor's torque limit bounds its controller's.
            caps = np.asarray(art.get_max_efforts(), dtype=np.float32).reshape(-1)
            self._gravity_cap = caps[self._gravity_idx]
            print(
                f"[isaac_manifest_scene] gravity feed-forward on {len(pairs)} joint(s), "
                f"{'floating' if self._gravity_col_offset else 'fixed'} base",
                flush=True,
            )
        if self._diff_drive is not None:
            wheels = [str(self._diff_drive["left"]), str(self._diff_drive["right"])]
            absent = [w for w in wheels if w not in self._dof_index]
            if absent:
                raise RuntimeError(f"DiffDrive wheel joints {absent} are not DOFs of the robot.")
            self._wheel_idx = [self._dof_index[w] for w in wheels]
            self._non_wheel_idx = np.array(
                [i for i in range(len(dof_names)) if i not in self._wheel_idx], dtype=np.int64
            )
            # Velocity drive on the wheels: no stiffness (a position target on a continuous
            # joint wraps past PhysX's +/-2 pi drive range), a stiff damping that tracks the
            # speed and, at a zero speed, brakes.
            controller = self._robot.get_articulation_controller()
            kps, kds = (np.asarray(g, dtype=np.float32).copy() for g in controller.get_gains())
            kps[self._wheel_idx] = 0.0
            kds[self._wheel_idx] = _WHEEL_DAMPING
            controller.set_gains(kps=kps, kds=kds)
            self._wheel_angles = None

    # ── IsaacSceneBase template methods ──────────────────────────────────────

    def _write_slots(self, target: NDArray[np.float32], action: NDArray[np.float32]) -> None:
        """Write an action's joint slots into the DOF ``target`` vector (NaN slots hold)."""
        for k, (kind, ref) in enumerate(self._slot_plan):
            value = float(action[k]) if k < action.shape[0] else float("nan")
            if np.isnan(value):
                continue  # HOLD — 0.0 is a legal target, so only NaN means "untouched"
            if kind == "arm":
                target[self._dof_index[ref]] = value
                continue
            lead = manifest_to_urdf_gripper(ref, value)
            target[self._dof_index[ref["leader"]]] = lead
            # Mimic followers (the second finger) — the URDF <mimic> relation.
            for f in ref["followers"]:
                target[self._dof_index[f["dof"]]] = float(f["multiplier"]) * lead + float(
                    f["offset"]
                )

    def _apply_action(self, action: NDArray[np.float32]) -> None:
        """Set absolute joint targets (NaN slots hold) and advance the base twist."""
        if self._target is None:
            self._target = np.asarray(self._robot.get_joint_positions(), dtype=np.float32)
        target = self._target
        if self._attachments:
            # The arms commanded (the starting-pose ramp, the policy): carried objects go
            # free. Only a base twist commanded: they are held again for the drive.
            base_i = len(self._slot_plan)
            if bool(np.any(~np.isnan(action[:base_i]))):
                self._release_carried()
            elif self._has_base and action.shape[0] >= base_i + 3:
                twist = np.nan_to_num(action[base_i : base_i + 3])
                if bool(np.any(np.abs(twist) > 0.0)):
                    self._capture_carried()
        self._write_slots(target, action)
        margin = self._spec.get("gripper_finger_coupling_rad")
        if margin:
            # One motor for both fingers (the real jaw's gearing): no finger closes more than
            # `margin` past the other's mirrored position. The commanded target stays in
            # self._target; only this step's drive targets are limited.
            target = couple_finger_targets(
                target,
                np.asarray(self._robot.get_joint_positions(), dtype=np.float32),
                self._grippers,
                self._dof_index,
                float(margin),
                qd=np.asarray(self._robot.get_joint_velocities(), dtype=np.float32),
            )
        self._drive_joint_positions(target)
        if self._has_base:
            base_i = len(self._slot_plan)
            if action.shape[0] >= base_i + 3:
                vx, vy, wz = (float(action[base_i + i]) for i in range(3))
                vx, vy, wz = (0.0 if np.isnan(v) else v for v in (vx, vy, wz))
                if self._diff_drive is not None:
                    self._drive_wheels(vx, wz)  # vy: refused upstream on a differential base
                else:
                    self._integrate_base(vx, vy, wz)
            else:
                self._kinematic_twist = (0.0, 0.0, 0.0)  # no base slots: nothing was applied

    def _before_render(self) -> None:
        # Reset warmup steps physics through this hook only.
        super()._before_render()
        self._follow_links()
        if self._diff_drive is not None:
            # A wheel-driven base moved under PhysX since _drive_wheels posed the cameras
            # (and between commands it keeps moving): pose them where it is now.
            self._update_camera_poses()

    def _compensate_gravity(self) -> None:
        """Add the motors' gravity feed-forward: ``k`` x the gravity torque at the pose.

        A real MIT/PD arm controller adds ``k * tau_gravity(q)`` to its PD torque, so the
        joint lands on its command instead of resting gravity torque / kp below it. PhysX
        computes the same generalized gravity forces from the imported URDF; set as joint
        efforts before every physics step (``_before_substep``), they sum with the position
        drive just as the controller's feed-forward sums with its PD term. Each joint's
        feed-forward is clipped to its drive's effort cap.
        """
        if not self._gravity_idx.size or not self._gravity_on:
            return
        view = getattr(getattr(self._robot, "_articulation_view", None), "_physics_view", None)
        forces = None if view is None else view.get_gravity_compensation_forces()
        if forces is None:  # the physics view is invalid (stage reloading): no feed-forward
            return
        row = np.asarray(forces, dtype=np.float32).reshape(-1)  # one robot: one row
        tau = self._gravity_k * row[self._gravity_idx + self._gravity_col_offset]
        # ponytail: clips the feed-forward alone; drive + feed-forward together can still
        # reach twice the cap. Clamp the sum if a task ever saturates a joint.
        tau = np.clip(tau, -self._gravity_cap, self._gravity_cap)
        self._robot.set_joint_efforts(tau, joint_indices=self._gravity_idx)

    def set_gravity_compensation(self, enabled: bool) -> dict[str, Any]:
        """Switch the ``gravity_compensation`` feed-forward on or off while the scene runs.

        The sidecar ``set_gravity_compensation`` endpoint: the rSkill runner switches it off
        for a skill whose policy was trained on a twin without it (its manifest's
        ``gravity_compensation: false``) and on again when that goal ends. Off, the
        feed-forward efforts are zeroed at once, so the arm rests gravity torque / kp below
        its command as in training. A no-op without configured joints (``joints: 0``).
        """
        self._gravity_on = bool(enabled)
        if not self._gravity_on and self._gravity_idx.size:
            self._robot.set_joint_efforts(
                np.zeros(self._gravity_idx.size, dtype=np.float32), joint_indices=self._gravity_idx
            )
        return {"enabled": self._gravity_on, "joints": int(self._gravity_idx.size)}

    def _before_substep(self) -> None:
        """With ``gripper_followers_track: "measured"``, re-target every mimic follower.

        The Robotiq's followers are a closed four-bar linkage the URDF tree omits: on the
        real jaw they turn with the leader as one body. Driven toward the URDF ``<mimic>``
        of the COMMANDED leader (the default, ``"target"``), they lag a moving leader by
        10-25 deg and keep closing when contact stalls it (up to 36 deg off; Spark R21,
        ``link_poses``), while the self-filter and the kernel pose them from the measured
        leader. ``"measured"`` drives them toward the mimic of the MEASURED leader before
        each physics substep, so the linkage moves as one body under contact too.
        """
        self._compensate_gravity()
        self._follow_links()
        self._hold_wheels()
        if self._spec.get("gripper_followers_track", "target") != "measured" or not self._grippers:
            return
        if self._target is None:
            return
        q = np.asarray(self._robot.get_joint_positions(), dtype=np.float32)
        target = mimic_follower_targets(self._target, q, self._grippers, self._dof_index)
        self._drive_joint_positions(target)

    def _drive_joint_positions(self, target: NDArray[np.float32]) -> None:
        """Position-drive every DOF to ``target``; a wheel-driven base's wheels are left out.

        The wheels run on velocity targets (``_drive_wheels``); a position target on a
        continuous wheel would wrap past PhysX's [-2 pi, 2 pi] drive range.
        """
        controller = self._robot.get_articulation_controller()
        if not self._wheel_idx:
            controller.apply_action(self._ArticulationAction(joint_positions=target))
            return
        idx = self._non_wheel_idx
        controller.apply_action(
            self._ArticulationAction(joint_positions=np.asarray(target)[idx], joint_indices=idx)
        )

    def _set_wheel_speeds(self, left: float, right: float) -> None:
        self._robot.get_articulation_controller().apply_action(
            self._ArticulationAction(
                joint_velocities=np.array([left, right], dtype=np.float32),
                joint_indices=np.asarray(self._wheel_idx, dtype=np.int64),
            )
        )

    def _update_wheel_odometry(self) -> None:
        """Advance ``_base_pose`` (the odometry) by the wheels' turn since the last read."""
        if not self._wheel_idx:
            return
        q = np.asarray(self._robot.get_joint_positions(), dtype=np.float64)
        left, right = float(q[self._wheel_idx[0]]), float(q[self._wheel_idx[1]])
        # Parked: the brake holds the root, so a wheel turning against its hold is slip,
        # not travel. Odometry stays put (the reference follows the wheels).
        if self._wheel_angles is not None and self._wheel_hold is None:
            drive = self._diff_drive
            assert drive is not None
            self._base_pose = wheel_odometry_step(
                self._base_pose,
                _wrapped_delta(left, self._wheel_angles[0]),
                _wrapped_delta(right, self._wheel_angles[1]),
                float(drive["radius"]),
                float(drive["separation"]),
            )
        self._wheel_angles = (left, right)

    def _drive_wheels(self, vx: float, wz: float) -> None:
        """One control period of a differential base: ramp ``(vx, wz)``, set the wheel speeds.

        The ramp is the URDF DiffDrive's acceleration limits (as the robot's own drive
        controller ramps); a NaN / zero twist ramps to a stop, an e-stop stops at once
        (``hold_present_pose``).
        """
        drive = self._diff_drive
        assert drive is not None
        self._update_wheel_odometry()
        a_lin, a_ang = drive["accel"]
        v, w = self._wheel_twist
        v = _toward(v, vx, float(a_lin) * self._base_dt)
        w = _toward(w, wz, float(a_ang) * self._base_dt)
        self._wheel_twist = (v, w)
        if v == 0.0 and w == 0.0:
            # Stopped: once the base is at rest, park it (wheels held, brake on), as a real
            # base's zero-speed loop and brake do, so the arms' reaction cannot move it.
            # Until then the wheels brake it at a zero speed. Once latched, the hold runs
            # once per physics substep (``_before_substep``), not again here.
            if self._wheel_hold is None and self._base_at_rest():
                self._latch_base()
            if self._wheel_hold is None:
                self._set_wheel_speeds(0.0, 0.0)
        else:
            self._wheel_hold = self._root_hold = None
            half, radius = float(drive["separation"]) / 2.0, float(drive["radius"])
            self._set_wheel_speeds((v - w * half) / radius, (v + w * half) / radius)
        self._update_camera_poses()

    def _read_wheel_angles(self) -> tuple[float, float]:
        q = np.asarray(self._robot.get_joint_positions(), dtype=np.float64)
        return float(q[self._wheel_idx[0]]), float(q[self._wheel_idx[1]])

    def _base_at_rest(self) -> bool:
        lin = np.asarray(self._robot.get_linear_velocity(), dtype=np.float64)
        ang = np.asarray(self._robot.get_angular_velocity(), dtype=np.float64)
        return bool(np.hypot(lin[0], lin[1]) < _REST_SPEED and abs(ang[2]) < _REST_SPEED)

    def _latch_base(self) -> None:
        self._wheel_hold = self._read_wheel_angles()
        x, y, _z, yaw = self._planar_world()
        self._root_hold = (x, y, yaw)

    def _hold_wheels(self) -> None:
        """Hold a parked base where it stopped (every physics substep).

        The wheels are pulled back to their held angles, and a friction-limited brake
        (``brake_velocity``) servoes the root back to its held pose: the twin's wheels carry
        too little of the weight (frictionless casters) to keep the base from sliding, so
        locked wheels alone let an arm's reaction turn it (3 rad in 10 s on the aisle AMR,
        wheels within 5 mrad). The brake changes the root's velocity by at most
        ``mu * g * dt`` per substep (yaw: that over the half track), so anything pushing
        harder than the tires' grip still moves the base. Velocity-level, so stable at any
        substep.
        """
        if self._wheel_hold is None:
            return
        left, right = wheel_hold_speeds(self._read_wheel_angles(), self._wheel_hold)
        self._set_wheel_speeds(left, right)
        if self._root_hold is None or self._diff_drive is None:
            return
        x, y, _z, yaw = self._planar_world()
        hx, hy, hyaw = self._root_hold
        k = _WHEEL_HOLD_GAIN
        max_dv = _BRAKE_TRACTION * _GRAVITY * float(self._physics_dt_s or self._base_dt)
        lin = [float(v) for v in np.asarray(self._robot.get_linear_velocity()).reshape(-1)]
        ang = [float(v) for v in np.asarray(self._robot.get_angular_velocity()).reshape(-1)]
        vx, vy = brake_velocity(lin[:2], [-k * (x - hx), -k * (y - hy)], max_dv)
        half_track = float(self._diff_drive["separation"]) / 2.0
        (wz,) = brake_velocity([ang[2]], [-k * _wrapped_delta(yaw, hyaw)], max_dv / half_track)
        self._robot.set_linear_velocity(np.array([vx, vy, lin[2]]))
        self._robot.set_angular_velocity(np.array([ang[0], ang[1], wz]))

    def hold_present_pose(self) -> None:
        """Hold every slot joint where it is and stop a wheel-driven base at once (an e-stop).

        ``SimAttachedHAL.stop_stale_motion`` calls it at the e-stop latch and its clear, so
        a target still in flight is not reached after the clear. ``_arm_dof_idx`` is every
        non-gripper slot joint (``IsaacActionLayout`` gives a lift or torso the ``arm``
        role), so a lift mid-travel stops too. Gripper DOFs keep their targets (a held
        object stays held).
        """
        if self._robot is None or self._target is None:
            return
        q = np.asarray(self._robot.get_joint_positions(), dtype=np.float32)
        self._target[self._arm_dof_idx] = q[self._arm_dof_idx]
        self._drive_joint_positions(self._target)
        if self._wheel_idx:
            # The wheels brake the base to a stop; the next zero-twist step parks it once it
            # is at rest (never a dead stop from speed). A parked base is re-parked where it
            # is now: pushed off its old park, it must not be driven back to it after the stop.
            self._wheel_twist = (0.0, 0.0)
            if self._wheel_hold is not None:
                self._latch_base()
            self._set_wheel_speeds(0.0, 0.0)

    def _planar_world(self) -> tuple[float, float, float, float]:
        """World ``(x, y, z, yaw)`` of the base without the mount height.

        A kinematic base is where its odometry put it (spawn ∘ odom); a wheel-driven one
        is wherever PhysX holds its root.
        """
        if self._diff_drive is not None and self._robot is not None:
            pos, quat = self._robot.get_world_pose()
            w, x, y, z = (float(v) for v in quat)
            yaw = math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
            return float(pos[0]), float(pos[1]), float(pos[2]) - self._mount_z, yaw
        return compose_planar(self._spawn, self._base_pose)

    def _integrate_base(self, vx: float, vy: float, wyaw: float) -> None:
        """Advance the kinematic base by a base-frame twist and teleport the root.

        ``(vx, vy)`` are body-frame linear velocities (m/s), ``wyaw`` the yaw rate
        (rad/s). Integrated to an odom ``(x, y, yaw)`` and applied (composed with
        the spawn) as the articulation's root world pose — the arm rides along,
        giving real base motion + a ``base_pose`` for ``/odom`` without PhysX
        base joints.
        """
        before = self._base_pose
        self._base_pose = kinematic_base_step(before, vx, vy, wyaw, self._base_dt)
        self._kinematic_twist = planar_body_twist(before, self._base_pose, self._base_dt)
        self._place_robot()

    def _world_pose(self) -> tuple[float, float, float, float]:
        """World ``(x, y, z, yaw)`` of the robot root (``_planar_world``), plus the mount height."""
        wx, wy, wz, wyaw = self._planar_world()
        return wx, wy, wz + self._mount_z, wyaw

    def _place_robot(self) -> None:
        """Move the pinned root to spawn ∘ odom; the mounted cameras follow.

        Moves the base anchor and teleports the root together, so the pinning
        joint is satisfied at the new pose instead of yanking the robot back.
        """
        # Spawn ∘ odom, not the measured pose: a wheel-driven base is only placed at reset.
        wx, wy, wz, wyaw = compose_planar(self._spawn, self._base_pose)
        wz += self._mount_z
        self._set_anchor(wx, wy, wz, wyaw)
        self._robot.set_world_pose(np.array([wx, wy, wz]), _yaw_quat(wyaw))
        self._update_camera_poses()
        world_from_root = pose_matrix((wx, wy, wz), _yaw_quat(wyaw))
        for att in self._attachments:
            self._set_attachment(att, world_from_root @ att.root_from_link)
        self._attachments_follow_root = bool(self._attachments)

    def _on_reset(self, rng: np.random.Generator) -> None:
        # Odometry restarts at the spawn each episode.
        self._base_pose = [0.0, 0.0, 0.0]
        self._kinematic_twist = (0.0, 0.0, 0.0)
        self._wheel_angles = None
        self._wheel_twist = (0.0, 0.0)
        self._wheel_hold = self._root_hold = None
        self._activate_placement_success(self._boot_placement_success)
        # world.reset() returns every object, dynamic, to its declared pose.
        self._release_carried()
        # A reset teleports the robot: no finite-difference link speed across it.
        self._body_positions = {}
        self._prev_body_positions = {}
        self._body_time_ns = self._prev_body_time_ns = None
        self._jitter_objects(rng)

    def _jitter_objects(self, rng: np.random.Generator) -> None:
        """Redraw every ``pose_noise`` object's default pose; ``world.reset()`` then applies it."""
        if not any(o.get("pose_noise") for o in self._objects) or not self._owns_world:
            return
        foot = [self._object_footprints[str(o["name"])] for o in self._objects]
        for obj, (x, y, yaw, status) in zip(
            self._objects, sample_object_poses(self._objects, foot, rng), strict=True
        ):
            if not obj.get("pose_noise"):
                continue
            name = str(obj["name"])
            prim = self._object_prims[name]
            if name not in self._object_nominal:
                st = prim.get_default_state()
                self._object_nominal[name] = (
                    np.asarray(st.position, dtype=np.float64),
                    np.asarray(st.orientation, dtype=np.float64),
                )
            p0, q0 = self._object_nominal[name]
            # Planar move of the declared root pose, applied to the registered prim
            # (the root, or a rigid child that rides it).
            x0, y0, yaw0 = float(obj["xyz"][0]), float(obj["xyz"][1]), float(obj.get("yaw", 0.0))
            d = yaw - yaw0
            c, s_ = np.cos(d), np.sin(d)
            rx, ry = p0[0] - x0, p0[1] - y0
            pos = np.array([x + c * rx - s_ * ry, y + s_ * rx + c * ry, p0[2]])
            prim.set_default_state(position=pos, orientation=_quat_mul(_yaw_quat(d), q0))
            print(
                f"[isaac_manifest_scene] object {name} {status}: x={x:.4f} y={y:.4f} "
                f"yaw={np.degrees(yaw):.1f}deg (declared {x0:.4f} {y0:.4f} {np.degrees(yaw0):.1f}deg)",
                flush=True,
            )

    def _after_world_reset(self) -> None:
        # The cameras are not in world.scene, so world.reset() does not reset them.
        # Without it a camera's frame-rate gate sees sim time jump back and stops
        # updating its frame time (get_current_frame) until the old episode's time
        # is caught up, while get_rgba() keeps serving new frames (issue #361).
        # post_reset() also restores the pose the camera was constructed at: re-mount
        # the link-mounted ones; _place_robot below re-places the free ones.
        for meta in self._cam_meta:
            cam = self._cameras[meta["name"]]
            cam.post_reset()
            if meta.get("mount"):
                self._mount_camera(cam, meta["mount"])
        # The links are back at their reset pose too, but PhysX reads the old one back until
        # physics steps: re-pose each attachment from its reset link pose, so the capture
        # below checks the restored cartons against where the tote really is.
        for att in self._attachments:
            if att.reset_root_from_link is not None:
                att.root_from_link = att.reset_root_from_link.copy()
        # world.reset() puts the pinned root back at its import pose (the
        # origin); move it to the spawn before the warmup steps settle physics.
        self._place_robot()
        # Carried objects start held in their attachment (a tote's cartons ride the drive).
        self._capture_carried()
        # Hold the reset pose until the first command arrives: the URDF's zero pose, with
        # the scene's initial_joint_positions teleported in (no motion to get there).
        self._target = np.asarray(self._robot.get_joint_positions(), dtype=np.float32)
        if not np.all(np.isnan(self._initial_slots)):
            self._write_slots(self._target, self._initial_slots)
            self._robot.set_joint_positions(self._target)
            self._robot.set_joint_velocities(np.zeros_like(self._target))
            self._robot.set_joints_default_state(
                positions=self._target.copy(), velocities=np.zeros_like(self._target)
            )
        self._drive_joint_positions(self._target)

    # Hold-correction passes after the warmup and physics steps per pass: the softest
    # real OpenArm joint (kp 10, kd 0.7) settles within ~0.5 s.
    _HOLD_PASSES = 3
    _HOLD_SETTLE_STEPS = 30

    def _after_warmup(self) -> None:
        """Raise the hold target until the drives hold the reset pose under gravity.

        A position drive rests gravity torque / stiffness below its target. With real
        motor gains (``joint_drive_gains``) and no ``gravity_compensation`` the teleported
        start pose would sag by centimetres, and the policy would open on an arm lower than
        the real robot's measured start state. Iterating ``target += pose - measured``
        converges on the command that holds it; stiff drives or a gravity feed-forward make
        it (nearly) a no-op.
        """
        if self._target is None:
            return
        pose = self._target.copy()
        for _ in range(self._HOLD_PASSES):
            err = pose - np.asarray(self._robot.get_joint_positions(), dtype=np.float32)
            err[np.isnan(err)] = 0.0
            if float(np.abs(err).max()) < 1e-4:
                break
            self._target += err
            self._drive_joint_positions(self._target)
            for _ in range(self._HOLD_SETTLE_STEPS):
                for robot in self._robots():  # the world steps for every robot sharing it
                    robot._compensate_gravity()
                self._world.step(render=False)
        correction = np.abs(self._target - pose)
        print(
            "[isaac_manifest_scene] hold target raised by up to "
            f"{float(correction.max()):.4f} rad to hold the reset pose "
            "under gravity",
            flush=True,
        )
        names = [str(n) for n in (self._robot.dof_names or [])]
        not_held = {names[i] for i in self._wheel_idx}
        if self._spec.get("gripper_followers_track", "target") == "measured":
            not_held |= {str(f["dof"]) for g in self._grippers for f in g["followers"]}
        check_reset_hold(
            self.name or str(self._spec.get("robot_id", "robot")),
            correction.tolist(),
            names,
            not_held,
        )

    def _measured_base_twist(self) -> NDArray[np.float32]:
        """``/odom``'s twist ``(vx, 0, 0, 0, 0, wz)`` as the wheels measure it (encoders).

        The base still turning after a zero command shows as motion, not as the command.
        Parked (``_wheel_hold``), it is zero, as the odometry is: a wheel against its hold
        is slip.
        """
        assert self._diff_drive is not None
        vx = wz = 0.0
        if self._wheel_hold is None:
            qd = np.asarray(self._robot.get_joint_velocities(), dtype=np.float64)
            vx, wz = wheel_body_twist(
                float(qd[self._wheel_idx[0]]),
                float(qd[self._wheel_idx[1]]),
                float(self._diff_drive["radius"]),
                float(self._diff_drive["separation"]),
            )
        return np.asarray([vx, 0.0, 0.0, 0.0, 0.0, wz], dtype=np.float32)

    def _observe(self, *, with_frames: bool = True) -> dict[str, Any]:
        if self._has_base:
            # A wheel-driven base: odometry up to this step, before the joint state reads it.
            self._update_wheel_odometry()
        obs = super()._observe(with_frames=with_frames)
        if self._has_base:
            obs["base_pose"] = np.asarray(self._base_pose, dtype=np.float32)  # [x, y, yaw]
            if self._wheel_idx and self._diff_drive is not None:
                obs["base_twist"] = self._measured_base_twist()
            elif self._diff_drive is None:
                # The kinematic base: the twist its last step applied (the root is teleported,
                # so the command as executed, not a physical measurement), not the HAL's
                # latched command (openral#849), which outlives a step that did not apply it.
                vx, vy, wz = self._kinematic_twist
                obs["base_twist"] = np.asarray([vx, vy, 0.0, 0.0, 0.0, wz], dtype=np.float32)
            if self._wheel_angles is not None and self._diff_drive is not None:
                # Not manifest joints, but robot_state_publisher needs them on /tf.
                obs["urdf_extra_joint_positions"] = {
                    str(self._diff_drive["left"]): float(self._wheel_angles[0]),
                    str(self._diff_drive["right"]): float(self._wheel_angles[1]),
                }
        if with_frames:
            # The HAL derives each depth camera's cloud from these frames
            # (SimAttachedHAL.read_depth_clouds): no point cloud crosses the wire.
            t_depth = time.perf_counter()
            frames = self._depth_frames()
            self.depth_frames_ms = (time.perf_counter() - t_depth) * 1e3
            if frames:
                obs["depth_frames"] = frames
        scan = self._scan_ranges()
        if scan is not None:
            obs["scan"] = scan
        return obs

    def _images(self) -> dict[str, NDArray[np.uint8]]:
        out: dict[str, NDArray[np.uint8]] = {}
        posts = self._spec.get("camera_image_post") or {}
        now = self.sim_time_ns()
        for meta in self._cam_meta:
            if meta["modality"] != "rgb":
                continue
            post = posts.get(meta["name"], {})
            sigma = post.get("blur_sigma_px")
            if sigma is None:
                sigma = self._spec.get("image_blur_sigma_px") or 0
            # The blur is in manifest pixels: a camera rendered smaller blurs proportionally.
            scale = float((self._spec.get("camera_render_scale") or {}).get(meta["name"], 1.0))
            frame = blur_rgb(self._grab(self._cameras[meta["name"]]), float(sigma) * scale)
            wb = tuple(post.get("white_balance_rgb") or (1.0, 1.0, 1.0))
            target = post.get("auto_exposure_target")
            gain = 1.0
            if target is not None:
                want = auto_exposure_gain(frame, float(target), wb)
                prev = self._ae_state.get(meta["name"])
                if prev is None or now is None or now <= prev[1]:  # first frame / reset
                    gain = want
                else:
                    dt_s = (now - prev[1]) * 1e-9
                    alpha = 1.0 - float(np.exp(-dt_s / post["auto_exposure_tau_s"]))
                    gain = prev[0] * (want / prev[0]) ** alpha  # first-order, in log exposure
                self._ae_state[meta["name"]] = (gain, now)
            if gain != 1.0 or wb != (1.0, 1.0, 1.0):
                frame = relight_rgb(frame, (gain * wb[0], gain * wb[1], gain * wb[2]))
            if post.get("color_lut_rgb") is not None:
                frame = apply_color_lut(frame, post["color_lut_rgb"])
            out[meta["key"]] = frame
        return out

    def _image_times(self) -> dict[str, int]:
        """Sim time each camera's frame shows, by obs key (a depth camera's key is its name).

        Covers the RGB images and ``depth_frames``: both are read from the same
        delivered frame of their camera.
        """
        out: dict[str, int] = {}
        for meta in self._cam_meta:
            t = self._frame_time_ns(self._cameras[meta["name"]], meta["name"])
            if t is not None:
                out[meta["key"]] = t
        return out

    def _world_from_base(self) -> NDArray[np.float64]:
        """4x4 pose of the manifest ``base_frame`` in the world, where PhysX holds the robot.

        From the articulation root's measured pose, not the commanded spawn: the two
        differ when PhysX does not honour the spawn (a spawn below the ground plane
        stays at ground level), and a cloud expressed against the commanded pose then
        disagrees with the robot's own links by that offset — the self-filter misses
        the arm, the kernel stops it against its own surface.
        """
        pos, quat_wxyz = self._robot.get_world_pose()
        return pose_matrix(pos, quat_wxyz) @ self._root_to_base

    def _depth_frames(self) -> dict[str, dict[str, Any]]:
        """Registered colour + metric depth per depth camera — what a real RGB-D driver publishes.

        ``{sensor_name: {"depth", "rgb", "k", "optical_in_base"}}``: the
        ``distance_to_image_plane`` raster (metres, ``0.0`` = no return or past the
        sensor's ``range_max_m``) and the RGB of the SAME Isaac camera in the same
        render, so a mask on one is a mask on the other; ``k`` = ``[fx, fy, cx, cy]``
        from Isaac's own intrinsics matrix; ``optical_in_base`` = the camera's
        REP-103 optical pose (``camera_axes="ros"``) in the manifest ``base_frame``
        as a 4x4. The openral-side ``SimSensorBridge`` publishes these as Image +
        CameraInfo pairs and the optical frame on /tf — the four streams the vision
        attachment leg (segmenter + HAL bridge) consumes. Empty when the manifest
        declares no depth sensor.
        """
        from isaacsim.core.utils.numpy.rotations import quats_to_rot_matrices

        base_from_world = np.linalg.inv(self._world_from_base())
        out: dict[str, dict[str, Any]] = {}
        for meta in self._cam_meta:
            if meta["modality"] != "depth":
                continue
            cam = self._cameras[meta["name"]]
            depth = cam.get_depth()
            if depth is None or np.asarray(depth).size == 0:
                continue
            raster = np.nan_to_num(
                np.asarray(depth, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0
            )
            raster[raster < 0.0] = 0.0
            rmax = float(meta.get("range_max_m") or 0.0)
            if rmax > 0.0:
                raster[raster > rmax] = 0.0
            k = np.asarray(cam.get_intrinsics_matrix(), dtype=np.float64)
            pos, quat_wxyz = cam.get_world_pose(camera_axes="ros")
            world_from_optical = np.eye(4)
            world_from_optical[:3, :3] = quats_to_rot_matrices(
                np.asarray(quat_wxyz, dtype=np.float64)[None]
            )[0]
            world_from_optical[:3, 3] = np.asarray(pos, dtype=np.float64)
            out[meta["name"]] = {
                "depth": raster,
                "rgb": self._grab(cam),
                "k": np.array([k[0, 0], k[1, 1], k[0, 2], k[1, 2]], dtype=np.float64),
                "optical_in_base": base_from_world @ world_from_optical,
            }
        return out

    def _state(self) -> NDArray[np.float32]:
        # No task object in a bare deploy scene — proprioception is the manifest
        # joint vector (what a JOINT_POSITION policy's state head expects).
        joints = self._joint_positions()
        return joints if joints is not None else np.zeros(0, dtype=np.float32)

    def _activate_placement_success(self, spec: dict[str, Any] | None) -> None:
        """Make ``spec`` (one prompt's grading spec, or None) the rubric, from a fresh grade."""
        self._placement_success: dict[str, Any] | None = spec
        self._placement_grade = "fail"
        self._rest_window.clear()
        self._grade_clock_s = 0.0
        self._grades: list[dict[str, Any]] = list((spec or {}).get("grades", []))
        self._some_placed: dict[str, Any] | None = (spec or {}).get("some_placed")
        self._grade_scores = grade_scores(self._grades)
        if self._some_placed is not None:
            self._grade_scores[str(self._some_placed["name"])] = float(self._some_placed["score"])
        # The goal's prompt and the `any_of` objects already scoring when it started
        # (`set_task`): an earlier goal's, which this goal does not place.
        self._task_prompt = ""
        self._scoring_at_start: set[str] = set()
        # A rubric with no goal-start snapshot yet (`sim run`'s, which no `set_task` starts)
        # takes it at its first grading tick, where the episode's objects lie.
        self._snapshot_due = spec is not None
        declared = {str(o["name"]): o for o in self._objects}
        # A stage object (no declared pose) keeps its authored orientation: up is +z.
        self._up_axis = {
            name: object_up_axis(
                float(declared.get(name, {}).get("roll", 0.0)),
                float(declared.get(name, {}).get("pitch", 0.0)),
            )
            for p in (spec or {}).get("placements", [])
            for name in (str(p["object"]), *map(str, p.get("any_of", ())))
        }

    def set_task(self, instruction: str) -> dict[str, Any]:
        """Grade ``instruction``'s placements from now on (deploy sim's dispatched goal).

        Under deploy sim (``placement_success_by_prompt`` in the robot spec) activates
        the prompt's rubric, or none for a prompt it does not grade; a ``sim run``
        scene keeps the rubric it resolved at build. Reply: ``graded``,
        ``grade_scores`` (``{}`` when ungraded) and ``prompts`` (the graded prompts).

        A placement with ``any_of`` grades the objects that were not scoring when the goal
        started (``placement_candidates``). The same prompt dispatched again is a retry and
        keeps that snapshot, so an object the first attempt left half-placed can still
        complete it. A placement left with no object makes the prompt ungraded: the reply
        adds ``ungraded`` (why), and nothing is graded; a retry of it stays ungraded. A ``sim run``
        rubric takes its snapshot at its first grading tick, where the episode's objects lie.
        """
        ungraded = ""
        if self._placement_by_prompt is not None:
            # ponytail: a retry is "the same prompt as the last goal"; two tour stops that send
            # one prompt back to back read as a retry. A goal id would tell them apart.
            retry, kept = instruction == self._task_prompt, self._scoring_at_start
            self._activate_placement_success(self._placement_by_prompt.get(instruction))
            if self._placement_success is not None:
                self._task_prompt = instruction
                self._scoring_at_start = kept if retry else self._scoring_now()
                self._snapshot_due = False
                ps = self._placement_success
                empty = [
                    str(p["object"])
                    for p, names in zip(ps["placements"], self._candidates(), strict=True)
                    if not names
                ]
                if empty:
                    ungraded = (
                        f"no object left to grade for {empty}: each is a peer robot's or was "
                        "already in place when the goal started"
                    )
                    print(
                        f"[isaac_manifest_scene] {instruction!r} ungraded: {ungraded}", flush=True
                    )
                    snapshot = self._scoring_at_start
                    self._activate_placement_success(None)
                    # Still this goal: a retry of it keeps the snapshot and stays ungraded.
                    self._task_prompt, self._scoring_at_start = instruction, snapshot
        reply = {
            "graded": self._placement_success is not None,
            "grade_scores": self._grade_scores if self._placement_success is not None else {},
            "prompts": sorted(self._placement_by_prompt or {}),
            # Whether a grade already means the robot let go (its touch restarts the rest
            # window); without it a held object still in the target grades placed.
            "require_released": bool(
                self._placement_success is not None
                and self._placement_success.get("require_released")
            ),
            # The grade of a task placing several objects while only some are placed
            # (`some_placed`): progress, not an outcome that ends the goal.
            "progress_grade": str(
                ((self._placement_success or {}).get("some_placed") or {}).get("name", "")
            ),
        }
        return {**reply, "ungraded": ungraded} if ungraded else reply

    def _candidates(self) -> list[list[str]]:
        """Per active placement, the objects this robot is graded on (``placement_candidates``)."""
        ps = self._placement_success
        assert ps is not None  # reason: only called with a rubric active
        if not any(p.get("any_of") for p in ps["placements"]):
            return [[str(p["object"])] for p in ps["placements"]]  # no pool: as ever
        peer_carried = {
            name
            for robot in self._robots()
            if robot is not self
            for att in robot._attachments
            for name in att.carries
        }
        return [
            placement_candidates(p, peer_carried, self._scoring_at_start) for p in ps["placements"]
        ]

    def _scoring_now(self) -> set[str]:
        """The ``any_of`` placements' objects that grade other than ``fail`` where they lie now."""
        ps = self._placement_success
        assert ps is not None  # reason: only called with a rubric active
        found: set[str] = set()
        for placement in map(self._placement_now, (p for p in ps["placements"] if p.get("any_of"))):
            names = (str(placement["object"]), *map(str, placement["any_of"]))
            poses = {n: self._object_prims[n].get_world_pose() for n in names}
            found |= scoring_objects(
                placement, poses, self._up_axis, float(ps["upright_tol_deg"]), self._grades
            )
        return found

    def _grade_placements(self) -> str:
        """Advance each placed object's rest window and grade the episode (worst placement)."""
        ps = self._placement_success
        assert ps is not None  # reason: only called when placement_success is set
        if self._snapshot_due:
            self._snapshot_due = False
            self._scoring_at_start = self._scoring_now()
        self._grade_clock_s += float(self.sim_dt_per_tick_s or 0.0)
        now = self._grade_clock_s
        settle_s = float(ps["settle_s"])
        turn_rate = math.radians(float(ps.get("rest_turn_deg_s", math.inf)))
        grades = []
        # Every robot's touch: a peer still holding the object has not released it either.
        held = (
            set().union(*(r._robot_touched_paths() for r in self._robots()))
            if ps.get("require_released")
            else set()
        )

        def grade_one(name: str, placement: dict[str, Any]) -> str:
            pos_raw, quat_raw = self._object_prims[name].get_world_pose()
            pos = np.asarray(pos_raw, dtype=np.float64)
            quat = np.asarray(quat_raw, dtype=np.float64)
            window = self._rest_window.setdefault(name, deque())
            # require_released: an object the robot still touches is not placed, so its window
            # restarts. Without it a gripper holding the object still in the region passes.
            prim_path = str(self._object_prims[name].prim_path)
            if any(p == prim_path or p.startswith(prim_path + "/") for p in held):
                window.clear()
            window.append((now, pos, quat))
            while len(window) > 1 and window[1][0] <= now - settle_s + 1e-9:
                window.popleft()  # keep the newest pose at least settle_s old as the start
            if not settled(window, settle_s, float(ps["rest_speed_m_s"]), turn_rate):
                return "fail"
            return placement_grade(
                pos,
                quat,
                self._up_axis[name],
                placement,
                float(ps["upright_tol_deg"]),
                self._grades,
            )

        # The best of each placement's candidates: whichever the robot placed.
        for placement, names in zip(
            map(self._placement_now, ps["placements"]), self._candidates(), strict=True
        ):
            grades.append(
                max(
                    (grade_one(n, placement) for n in names),
                    key=lambda g: self._grade_scores.get(g, 0.0),
                    default="fail",
                )
            )
        return episode_grade(grades, self._grade_scores, self._some_placed)

    def set_object_position(self, name: str, xyz: list[float]) -> dict[str, Any]:
        """Teleport scene object ``name`` to world ``xyz``, orientation kept, at rest.

        The ``set_object_position`` endpoint, for scripted scenarios; the move takes
        effect on the next physics step.
        """
        if name not in self._object_prims:
            raise KeyError(f"no scene object {name!r}; objects: {sorted(self._object_prims)}")
        prim = self._object_prims[name]
        # A carried object leaves its attachment, whichever robot carries it: else the next
        # base move puts it back in the tote (`_set_attachment` re-poses every held record).
        for att in (a for robot in self._robots() for a in robot._attachments):
            if att.held.pop(name, None) is not None:
                self._set_kinematic(name, False)
        _pos, quat = prim.get_world_pose()
        position = np.asarray(xyz, dtype=np.float64)
        prim.set_world_pose(position=position, orientation=quat)
        if name in self._carried_xforms:
            # Drawn from the stage transform the carry wrote: move that too (`_set_attachment`).
            self._carried_xforms[name].set_world_pose(position=position, orientation=quat)
        if hasattr(prim, "set_linear_velocity"):  # a static prop is an XForm prim
            prim.set_linear_velocity(np.zeros(3))
            prim.set_angular_velocity(np.zeros(3))
        return {"position": [float(v) for v in prim.get_world_pose()[0]]}

    def _robot_touched_paths(self) -> set[str]:
        """Prim paths of every non-robot actor touching a robot body in the last physics step."""
        robot = self._robot_prim.rstrip("/") + "/"
        touched = set()
        for c in self._contact_points():
            a0, a1 = c["actor0"], c["actor1"]
            if a0.startswith(robot) != a1.startswith(robot):
                touched.add(a1 if a0.startswith(robot) else a0)
        return touched

    def _placement_now(self, placement: dict[str, Any]) -> dict[str, Any]:
        """``placement`` with its ``relative_to`` boxes at their reference objects' full poses now."""
        refs = {
            str(b["relative_to"])
            for b in (
                placement["target"],
                *placement.get("also_targets", []),
                *placement.get("adjacent", []),
            )
            if b.get("relative_to")
        }
        poses = {r: self._object_prims[r].get_world_pose() for r in refs}
        declared = {str(o["name"]): float(o.get("yaw", 0.0)) for o in self._objects}
        frames = {
            r: region_frame_quat(p[1], self._nominal_quat(r), declared.get(r, 0.0))
            for r, p in poses.items()
        }
        return placement_boxes_at(placement, {r: p[0] for r, p in poses.items()}, frames)

    def _nominal_quat(self, name: str) -> NDArray[np.float64]:
        """``name``'s registered body orientation at its declared pose (before any jitter)."""
        if name in self._object_nominal:  # pose_noise moved the default state; this is the original
            return self._object_nominal[name][1]
        return np.asarray(
            self._object_prims[name].get_default_state().orientation, dtype=np.float64
        )

    def _reward_terminated(self) -> tuple[float, bool]:
        """Graded placement success (``placement_success``), else no task reward.

        Terminates with reward 1.0 once every placement reaches the rubric's first grade
        (never under deploy sim); otherwise the episode's last step scores its grade,
        every other step 0.
        """
        if self._placement_success is None:
            return 0.0, False  # bring-up scene: no task reward / termination
        self._placement_grade = self._grade_placements()
        reward, terminated = placement_reward(
            self._placement_grade,
            self._step_idx >= self.max_steps,
            self._grade_scores,
            str(self._grades[0]["name"]),
        )
        # Deploy sim has no episodes to end: the grade is only reported (info).
        return reward, terminated and self._placement_by_prompt is None

    def _enable_contact_reports(self) -> None:
        """Report every contact of every robot rigid body (threshold 0), for ``contacts``.

        Applied before physics initializes; diagnostics only, the contacts themselves
        are unchanged.
        """
        from isaacsim.core.utils.stage import get_current_stage
        from pxr import PhysxSchema, Usd, UsdPhysics

        self._robot_body_paths = []
        for prim in Usd.PrimRange(get_current_stage().GetPrimAtPath(self._robot_prim)):
            if prim.HasAPI(UsdPhysics.RigidBodyAPI):
                PhysxSchema.PhysxContactReportAPI.Apply(prim).CreateThresholdAttr().Set(0.0)
                self._robot_body_paths.append(str(prim.GetPath()))
        print(
            f"[isaac_manifest_scene] contact reports on {len(self._robot_body_paths)} robot "
            "rigid bodies",
            flush=True,
        )

    def _sample_body_positions(self) -> None:
        """Record every robot rigid body's world position for this step (finite-difference speed).

        Read through PhysX (``get_rigidbody_transformation``), which serves articulation
        links too; the previous sample is kept, with the world's sim time at each, so
        ``_body_speed`` is the link's mean speed between them: one control period, or more
        when other robots advanced the shared world without this one.
        """
        from omni.physx import get_physx_interface

        physx = get_physx_interface()
        self._prev_body_positions = self._body_positions
        self._prev_body_time_ns, self._body_time_ns = self._body_time_ns, self.sim_time_ns()
        self._body_positions = {
            path: np.asarray(physx.get_rigidbody_transformation(path)["position"], dtype=float)
            for path in self._robot_body_paths
        }

    def _body_speed(self, collider: str) -> float | None:
        """Mean world speed (m/s) since the previous sample of the robot body owning ``collider``.

        The body is the deepest captured robot rigid-body path that prefixes the
        collider path. The interval is the sim time between the two samples, else one
        control period. ``None`` when no robot body owns it, on the first step after a
        reset (no previous sample), or without either interval.
        """
        owner = max(
            (b for b in self._robot_body_paths if collider == b or collider.startswith(b + "/")),
            key=len,
            default=None,
        )
        now, then = self._body_time_ns, self._prev_body_time_ns
        elapsed = (now - then) * 1e-9 if now is not None and then is not None else None
        interval = elapsed if elapsed is not None and elapsed > 0.0 else self.sim_dt_per_tick_s
        if owner is None or not interval or owner not in self._prev_body_positions:
            return None
        delta = self._body_positions[owner] - self._prev_body_positions[owner]
        return float(np.linalg.norm(delta) / interval)

    def static_collider_boxes(self) -> dict[str, Any]:
        """Every fixture collider of the stage in the manifest ``base_frame``: a box or a mesh.

        A fixture collider carries ``UsdPhysics.CollisionAPI`` and is neither under any
        robot nor a moving declared task object (``backend_options.objects``: the camera's
        to see; a ``dynamic: false`` one such as the DROID stand is a fixture). It is
        ``dynamic: true`` when an enabled, non-kinematic rigid body sits on
        itself or an ancestor: a fixture PhysX can move, such as Arena's maple table
        (a resettable dynamic body resting on the floor). ``tools/derive_scene_inputs.py``
        grounds a workspace on it but never declares it as static geometry. A
        triangle-mesh collider (approximation ``none``) is exported as its triangles
        (``kind: mesh``, its surface is its collision geometry);
        any other collider as its USD bound (``kind: box``, ``BBoxCache``, every purpose — a
        superset of the collision geometry, the fail-closed direction). Both are expressed in
        ``base_frame`` through PhysX's measured robot pose (``_world_from_base``).
        The sidecar ``static_colliders`` endpoint; ``tools/derive_scene_inputs.py`` writes
        them into a deploy scene's declared static geometry.
        """
        from isaacsim.core.utils.stage import get_current_stage
        from pxr import Usd, UsdGeom, UsdPhysics

        stage = get_current_stage()
        cache = UsdGeom.BBoxCache(
            Usd.TimeCode.Default(), ["default", "render", "proxy", "guide"], useExtentsHint=False
        )
        base_from_world = np.linalg.inv(self._world_from_base())
        roots = [r._robot_prim.rstrip("/") for r in self._robots()]

        def moves(prim: Any) -> bool:
            while prim and prim.IsValid() and str(prim.GetPath()) != "/":
                if prim.HasAPI(UsdPhysics.RigidBodyAPI):
                    api = UsdPhysics.RigidBodyAPI(prim)
                    enabled = api.GetRigidBodyEnabledAttr().Get()
                    kinematic = api.GetKinematicEnabledAttr().Get()
                    if enabled is not False and not kinematic:
                        return True
                prim = prim.GetParent()
            return False

        objects = [str(p.prim_path).rstrip("/") for p in self._object_prims.values()]
        boxes = []
        for prim in stage.Traverse():
            path = str(prim.GetPath())
            if any(path == root or path.startswith(root + "/") for root in roots):
                continue
            if not prim.HasAPI(UsdPhysics.CollisionAPI):
                continue
            dynamic = moves(prim)
            if dynamic and any(path == o or path.startswith(o + "/") for o in objects):
                continue  # a task object (the banana): the camera's to see
            enabled = UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get()
            approx = (
                UsdPhysics.MeshCollisionAPI(prim).GetApproximationAttr().Get()
                if prim.HasAPI(UsdPhysics.MeshCollisionAPI)
                else None
            )
            entry: dict[str, Any] = {
                "path": path,
                "type": str(prim.GetTypeName()),
                "approximation": None if approx is None else str(approx),
                "collision_enabled": enabled is not False,
                "dynamic": dynamic,
            }
            if prim.IsA(UsdGeom.Mesh) and str(approx or "none") == "none":
                # A triangle-mesh collider: its surface IS the collision geometry (a bound
                # would fill a shelf's open slots). Fan-triangulated, in base_frame.
                mesh = UsdGeom.Mesh(prim)
                points = np.asarray(mesh.GetPointsAttr().Get() or [], dtype=np.float64)
                counts = list(mesh.GetFaceVertexCountsAttr().Get() or [])
                indices = list(mesh.GetFaceVertexIndicesAttr().Get() or [])
                if len(points) == 0:
                    continue
                world_from_local = np.asarray(
                    UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default()),
                    dtype=np.float64,
                ).T  # USD rows
                m = base_from_world @ world_from_local
                verts = points @ m[:3, :3].T + m[:3, 3]
                tris: list[list[int]] = []
                at = 0
                for n in counts:
                    face = indices[at : at + n]
                    tris.extend([face[0], face[i], face[i + 1]] for i in range(1, n - 1))
                    at += n
                entry["kind"] = "mesh"
                entry["vertices_m"] = [[round(float(v), 6) for v in row] for row in verts]
                entry["triangles"] = tris
            else:
                bound = cache.ComputeWorldBound(prim)
                rng = bound.GetRange()
                if rng.IsEmpty():
                    continue
                world_from_local = np.asarray(bound.GetMatrix(), dtype=np.float64).T  # USD rows
                entry["kind"] = "box"
                entry.update(
                    oriented_box(base_from_world @ world_from_local, rng.GetMin(), rng.GetMax())
                )
            boxes.append(entry)
        return {"frame": "base_frame", "boxes": boxes}

    def _world_footprint(self) -> NDArray[np.float64] | None:
        """This robot's base footprint (spec ``footprint_polygon``) in world xy, or ``None``.

        At the commanded pose (spawn ∘ odom): the base is teleported there every step, so
        for a kinematic base it is where PhysX holds it too.
        """
        poly = self._spec.get("footprint_polygon")
        if not poly:
            return None
        wx, wy, wz, wyaw = self._world_pose()
        world_from_base = pose_matrix((wx, wy, wz), _yaw_quat(wyaw)) @ self._root_to_base
        pts = np.asarray(poly, dtype=np.float64)
        return np.asarray(pts @ world_from_base[:2, :2].T + world_from_base[:2, 3])

    def footprint_overlaps(self) -> list[list[str]]:
        """Pairs of robots of this world whose base footprints overlap now (sim ground truth).

        The bases are teleported, so PhysX never pushes two of them apart: this is the
        only report of one robot driving into another. A robot whose spec has no
        ``footprint_polygon`` is not checked. Never a robot's observation.
        """
        feet = {r.name: f for r in self._robots() if (f := r._world_footprint()) is not None}
        return overlapping_footprints(feet)

    def scene_mesh(self, limit_bytes: int) -> dict[str, Any]:
        """The stage's static part as GLB bytes in the odometry frame, for the console (platform#133).

        ``scene_glb.static_scene_glb`` walks ``/World`` minus every robot sharing the world (each
        is drawn from its own URDF), ``/World/objects/**``, every declared object and every
        robot's ``link_attachments`` prims, in this robot's odometry frame:
        it starts at the spawned ``base_frame`` (``_base_pose`` is the base's pose in it), so
        a fixed arm's export is in ``base_frame``. NVIDIA's asset root (no reachability probe)
        is passed so a stage whose exported prims come from it is refused (licence).
        Returns ``{"glb": bytes, "triangles"}``, or ``{"note": reason}`` (NVIDIA assets,
        nothing static, or a GLB over ``limit_bytes``). The bytes travel in the reply, so the
        sidecar need not share a filesystem with the HAL.
        """
        from isaacsim.core.utils.stage import get_current_stage
        from scene_glb import static_scene_glb

        x, y, yaw = (float(v) for v in self._base_pose)
        odom_from_base = pose_matrix((x, y, 0.0), _yaw_quat(yaw))
        odom_from_world = odom_from_base @ np.linalg.inv(self._world_from_base())
        robots = self._robots()
        skip = [r._robot_prim.rstrip("/") for r in robots] + ["/World/objects"]
        skip += [str(p.prim_path).rstrip("/") for p in self._object_prims.values()]
        skip += [
            f"/World/environment/{a['prim']}"
            for r in robots
            for a in r._spec.get("link_attachments") or []
        ]
        out = static_scene_glb(
            get_current_stage(), odom_from_world, skip, self._nvidia_asset_root(), limit_bytes
        )
        print(f"[isaac_manifest_scene] scene_mesh: {out.get('log')}", flush=True)
        glb = out.get("glb")
        if isinstance(glb, bytes) and len(glb) > limit_bytes:
            mb = f"scene is {len(glb) / 1e6:.1f} MB, over the {limit_bytes / 1e6:.0f} MB limit"
            return {"note": mb, "log": out.get("log")}
        return out

    @staticmethod
    def _nvidia_asset_root() -> str:
        """NVIDIA's configured Isaac asset root, without the reachability probe; "" if unset.

        ``skip_check=True``: the licence guard needs the prefix, not a reachable server, and
        must not turn off when a probe times out.
        """
        try:
            from isaacsim.storage.native import get_assets_root_path
        except ImportError:  # Isaac Sim < 5.0
            from isaacsim.core.utils.nucleus import get_assets_root_path
        try:
            return str(get_assets_root_path(skip_check=True) or "").rstrip("/")
        except RuntimeError:  # the setting is unset: no NVIDIA root on this install
            return ""

    def scene_ground_truth(self) -> dict[str, Any]:
        """The declared objects and the active prompt's destinations as base-frame boxes.

        ``objects``: each declared object's USD bound as it lies now (``BBoxCache``,
        every purpose, a superset of its collider). ``placements``: the active rubric's
        (``set_task``) object, its target region (``target``, the graded box posed in
        its region frame, expressed in ``base_frame``) and the regions the rubric grades as adjacent
        (``adjacent``: where the hand works beside the target). The sidecar ``scene_ground_truth`` endpoint;
        ``tools/derive_scene_inputs.py`` derives a deploy scene's grasp ``search_box`` /
        ``workspace_box`` from it. Sim ground truth: a real cell grounds the same boxes
        from perception (``openral_reasoner.grounding``).
        """
        from isaacsim.core.utils.stage import get_current_stage
        from pxr import Usd, UsdGeom

        stage = get_current_stage()
        cache = UsdGeom.BBoxCache(
            Usd.TimeCode.Default(), ["default", "render", "proxy", "guide"], useExtentsHint=False
        )
        base_from_world = np.asarray(np.linalg.inv(self._world_from_base()), dtype=np.float64)
        objects = {}
        for name, prim in self._object_prims.items():
            usd = stage.GetPrimAtPath(prim.prim_path)
            bound = cache.ComputeUntransformedBound(usd)
            rng = bound.GetRange()
            if rng.IsEmpty():
                continue
            # Pose from PhysX (USD may lag the simulation), scale from USD (static).
            usd_world = np.asarray(
                UsdGeom.Xformable(usd).ComputeLocalToWorldTransform(Usd.TimeCode.Default()),
                dtype=np.float64,
            ).T  # USD rows
            scale = np.eye(4)
            scale[:3, :3] = np.diag(np.linalg.norm(usd_world[:3, :3], axis=0))
            pos, quat_wxyz = prim.get_world_pose()
            world_from_local = (
                pose_matrix(pos, quat_wxyz)
                @ scale
                @ (np.asarray(bound.GetMatrix(), dtype=np.float64).T)
            )
            objects[name] = oriented_box(
                base_from_world @ world_from_local, rng.GetMin(), rng.GetMax()
            )
        ps = self._placement_success
        placements = [
            {
                # This robot's first candidate: its own copy, not a peer robot's (`any_of`).
                "object": names[0] if names else str(p["object"]),
                "candidates": names,
                "target": _base_box(base_from_world, p["target"]),
                "adjacent": [_base_box(base_from_world, a) for a in p.get("adjacent", [])],
            }
            for p, names in zip(
                map(self._placement_now, (ps or {}).get("placements", [])),
                self._candidates() if ps is not None else [],
                strict=True,
            )
        ]
        return {"frame": "base_frame", "objects": objects, "placements": placements}

    def _contact_points(self) -> list[dict[str, Any]]:
        """Every PhysX contact point of the last physics step, as plain dicts.

        The shape ``aggregate_robot_contacts`` folds: ``actor0``/``actor1``/
        ``collider0``/``collider1`` (prim paths), ``separation`` (m, negative =
        penetration), ``impulse`` and ``position`` (``(x, y, z)``). Covers only the
        last physics step: a contact made and broken inside a control step's earlier
        substeps is not reported. Only contacts with an end under the robot prim are
        expanded: every caller reads robot contacts, and expanding the world-world ones
        (objects resting on the table) cost most of a ``frames="none"`` step.
        """
        from omni.physx import get_physx_simulation_interface
        from pxr import PhysicsSchemaTools

        headers, data = get_physx_simulation_interface().get_contact_report()[:2]
        root = self._robot_prim.rstrip("/")
        under = root + "/"

        def path(i: int) -> str:
            return str(PhysicsSchemaTools.intToSdfPath(i))

        def f3(v: Any) -> tuple[float, float, float]:
            return (float(v.x), float(v.y), float(v.z))

        points = []
        for h in headers:
            ends = (path(h.actor0), path(h.actor1), path(h.collider0), path(h.collider1))
            if not any(e == root or e.startswith(under) for e in ends):
                continue
            for d in data[h.contact_data_offset : h.contact_data_offset + h.num_contact_data]:
                points.append(
                    {
                        "actor0": ends[0],
                        "actor1": ends[1],
                        "collider0": ends[2],
                        "collider1": ends[3],
                        "separation": float(d.separation),
                        "impulse": f3(d.impulse),
                        "position": f3(d.position),
                    }
                )
        return points

    def link_poses(self, links: list[str]) -> dict[str, Any]:
        """Sim ground truth for the robot model: every DOF and the named links' base-frame poses.

        The sidecar ``link_poses`` endpoint (issue #418): what the self-filter and the
        kernel pose from ``/joint_states`` through the manifest (mimic followers from
        their leader) is checked against what PhysX actually holds. ``dofs``: each
        articulation DOF's measured position and its last drive target. ``links``: per
        named link, ``{"xyz", "quat_xyzw", "source"}`` in ``base_frame``, from the
        articulation's PhysX link transforms when the view exposes them, else the link
        prim's world pose. A link the stage does not have is left out.
        """
        from isaacsim.core.prims import SingleXFormPrim

        names = [str(n) for n in (self._robot.dof_names or [])]
        q = np.asarray(self._robot.get_joint_positions(), dtype=np.float64)
        target = self._target if self._target is not None else q
        dofs = {
            n: {"position": float(q[i]), "target": float(target[i])} for i, n in enumerate(names)
        }
        base_from_world = np.asarray(np.linalg.inv(self._world_from_base()), dtype=np.float64)
        out: dict[str, Any] = {}
        physx = self._physx_link_worlds(links)
        for link in links:
            if link in physx:
                world = physx[link]
                source = "physx"
            else:
                try:
                    path = self._link_prim_path(link)
                except ValueError:
                    continue
                pos, quat_wxyz = SingleXFormPrim(prim_path=path).get_world_pose()
                world = pose_matrix(pos, quat_wxyz)
                source = "prim"
            m = base_from_world @ world
            w = float(np.sqrt(max(0.0, 1.0 + m[0, 0] + m[1, 1] + m[2, 2]))) / 2.0
            quat = (
                [
                    (m[2, 1] - m[1, 2]) / (4 * w),
                    (m[0, 2] - m[2, 0]) / (4 * w),
                    (m[1, 0] - m[0, 1]) / (4 * w),
                    w,
                ]
                if w > 1e-6
                else [float("nan")] * 4
            )
            out[link] = {"xyz": m[:3, 3].tolist(), "quat_xyzw": quat, "source": source}
        return {"sim_time_ns": self.sim_time_ns(), "dofs": dofs, "links": out}

    def contact_ground_truth(self) -> dict[str, Any]:
        """PhysX robot-vs-world contacts of the last physics step (the sidecar ``contacts``).

        One record per (robot collider, other collider) pair from
        ``aggregate_robot_contacts``, each with both colliders' authored
        contact/rest offsets (``None`` = unauthored, PhysX-derived), plus the
        ``CONTACTS_CAVEAT`` that says what an empty list means. There is no nearest
        distance beyond the contactOffset band (``nearest_robot_world_pairs`` is
        ``None`` with the reason): PhysX's Python API has no shape-to-shape distance.
        """
        from isaacsim.core.utils.stage import get_current_stage
        from pxr import PhysxSchema

        pairs, self_points = aggregate_robot_contacts(self._contact_points(), self._robot_prim)
        stage = get_current_stage()

        def offsets(collider: str) -> dict[str, float | None]:
            api = PhysxSchema.PhysxCollisionAPI(stage.GetPrimAtPath(collider))

            def read(attr: Any) -> float | None:
                v = attr.Get() if attr else None
                return float(v) if v is not None and math.isfinite(float(v)) else None

            return {
                "contact_offset_m": read(api.GetContactOffsetAttr()),
                "rest_offset_m": read(api.GetRestOffsetAttr()),
            }

        for rec in pairs:
            rec["robot_collider_offsets"] = offsets(rec["robot_collider"])
            rec["other_collider_offsets"] = offsets(rec["other_prim"])
        return {
            "sim_time_ns": self.sim_time_ns(),
            "robot_prim": self._robot_prim,
            "robot_world_contacts": pairs,
            "self_contact_points": self_points,
            "nearest_robot_world_pairs": None,
            "nearest_unavailable_reason": (
                "PhysX (omni.physx Python) exposes no shape-to-shape distance query -- only "
                "point-to-prim closest points and sweeps; pairs inside the contactOffset band "
                "appear in robot_world_contacts with min_separation_m > 0"
            ),
            "contacts_caveat": CONTACTS_CAVEAT,
        }

    def _extra_info(self) -> dict[str, Any]:
        """Simulator ground truth in the step ``info`` — never a policy observation.

        ``robot_position``: the articulation root's world ``[x, y, z]`` as PhysX
        holds it (where the robot physically is, vs. the integrated odometry);
        ``object_positions``: ``{name: [x, y, z]}`` per scene object, for
        checking a grasp or a placement; ``object_orientations_wxyz``: their
        orientations (``pose_noise`` draws a new yaw each reset); ``robot_contacts``:
        this step's robot-vs-world PhysX contacts (``{link, other_prim,
        min_separation_m, impulse_ns, link_speed_mps}`` per pair, last physics step
        only; the speed is the robot link body's mean world speed over the last control
        period, ``None`` on the first step after a reset), which
        ``SimRunner`` folds into ``EpisodeResult.contact_stats``.
        """
        info: dict[str, Any] = {
            "robot_position": [float(v) for v in self._robot.get_world_pose()[0]]
        }
        if self._object_prims:
            poses = {name: prim.get_world_pose() for name, prim in self._object_prims.items()}
            info["object_positions"] = {
                name: [float(v) for v in pose[0]] for name, pose in poses.items()
            }
            info["object_orientations_wxyz"] = {
                name: [float(v) for v in pose[1]] for name, pose in poses.items()
            }
        if self._placement_success is not None:
            info["placement_grade"] = self._placement_grade
            info["placement_score"] = float(self._grade_scores.get(self._placement_grade, 0.0))
        self._sample_body_positions()
        pairs, _ = aggregate_robot_contacts(self._contact_points(), self._robot_prim)
        info["robot_contacts"] = [
            {
                "link": p["link"],
                "other_prim": p["other_prim"],
                "min_separation_m": p["min_separation_m"],
                "impulse_ns": p["impulse_ns"],
                "link_speed_mps": self._body_speed(p["robot_collider"]),
            }
            for p in pairs
        ]
        return info

    def _joint_positions(self) -> NDArray[np.float32] | None:
        if self._robot is None:
            return None
        return map_dof_to_manifest(
            np.asarray(self._robot.get_joint_positions(), dtype=np.float32),
            dof_index=self._dof_index,
            manifest_joints=self._manifest_joints,
            grippers=self._grippers,
            # The base joints are the odometry /odom carries (x, y, yaw), as the real robot's
            # PlatformBaseHAL reports its EKF /odom: a parked base pushed against its brake
            # moves the root but not the wheels, unseen by both, as on hardware (issue #790).
            base_values=list(self._base_pose),
            base_joints=self._base_joints,
        )

    def _joint_velocities(self) -> NDArray[np.float32] | None:
        if self._robot is None:
            return None
        # Base joint velocities are left at 0 (the kinematic base tracks pose, not
        # per-axis velocity); arm/gripper come from the articulation.
        return map_dof_to_manifest(
            np.asarray(self._robot.get_joint_velocities(), dtype=np.float32),
            dof_index=self._dof_index,
            manifest_joints=self._manifest_joints,
            grippers=self._grippers,
            base_values=[0.0 for _ in self._base_joints],
            base_joints=self._base_joints,
            rates=True,
        )

    def _joint_efforts(self) -> NDArray[np.float32] | None:
        if self._robot is None:
            return None
        # PhysX's per-DOF joint force (drive + constraint), the analogue of a
        # current-sensing motor. Grippers report their leader finger DOF raw
        # (grippers=[]: a force has no meaning on the normalised manifest range).
        # All or nothing: a kinematic base or an unmapped joint has no measured
        # effort, and a 0.0 there would read as a free joint — send none instead.
        if self._base_joints or any(
            str(j.get("urdf_name")) not in self._dof_index for j in self._manifest_joints
        ):
            return None
        return map_dof_to_manifest(
            np.asarray(self._robot.get_measured_joint_efforts(), dtype=np.float32),
            dof_index=self._dof_index,
            manifest_joints=self._manifest_joints,
            grippers=[],
        )
