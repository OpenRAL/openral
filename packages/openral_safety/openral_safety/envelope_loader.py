"""Envelope loader — Python helper that bridges Pydantic to the C++ kernel.

The C++ safety kernel (``cpp/openral_safety_kernel/``) needs a
robot ceiling + (optional) skill envelope intersection at ``configure()``
time. Re-implementing Pydantic validation in C++ would duplicate the
source-of-truth schema (CLAUDE.md §1.3) and create drift; instead, this
Python helper reads the Pydantic manifests once, validates the
intersection, and converts the result to a ROS-parameter dict that the
kernel reads via ``load_envelope_from_ros_parameters``
(added 2026-05-24).

The legacy flat-YAML envelope-file path the kernel used before this
transport is gone — there is exactly one transport: ROS parameters.

The safety envelope contract enforced here:

* The robot manifest declares the **ceiling**.
* Each rSkill manifest may declare a **tighter envelope**.
* **Loosening beyond the robot ceiling is rejected** (never silently
  honored) — ``compute_intersection`` raises ``ROSConfigError``.
* The deploy launch passes the robot and the deploy scene only. An
  rSkill's envelope is not enforced: nothing calls this at goal acceptance.

CLAUDE.md §1.4 ("Explicit beats implicit"): the loader rejects, never
clamps. A skill that asks for a max force higher than the robot's
ceiling fails to load.
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Collection, Mapping
from typing import cast

from openral_core import (
    GRIPPER_CONVENTION_RANGES,
    BoxShape,
    CapsuleShape,
    ForceObserverSpec,
    JointType,
    LinkCollisionGeometry,
    RobotDescription,
    RSkillManifest,
    SafetyEnvelope,
    SphereShape,
)
from openral_core.exceptions import ROSConfigError
from openral_core.schemas import TightCollisionGeometry

__all__ = [
    "EnvelopeIntersection",
    "collision_params_from_description",
    "compute_intersection",
    "ee_link_index_from_collision_params",
    "kernel_params_from_envelope",
    "merge_deploy_envelope",
    "merge_extra_allowed_pairs",
]


@dataclasses.dataclass(frozen=True)
class EnvelopeIntersection:
    """The numerical product of ``robot.safety ∩ skill.envelope``.

    Every field is a *single* numeric or array value — no nested
    Pydantic models, no Python-only types. This is the bridge surface
    the C++ kernel reads; keep it boring.

    Attributes:
        robot_name: ``RobotDescription.name`` — for diagnostic logs.
        rskill_id: ``RSkillManifest.name`` — for diagnostic logs (or
            ``""`` when no skill is loaded yet).
        rskill_revision: ``RSkillManifest.version`` (or ``""``).
        n_dof: Number of revolute / prismatic joints in the robot.
        joint_position_min: Per-joint lower bound (rad or m).
        joint_position_max: Per-joint upper bound (rad or m).
        joint_velocity_max: Per-joint max |velocity|, already pre-multiplied
            by ``SafetyEnvelope.max_joint_speed_factor``.
        joint_torque_max: Per-joint max |effort| (Nm or N).
        workspace_box_min_xyz: Cartesian workspace AABB lower corner; ``None``
            when both the robot and the skill leave it unset.
        workspace_box_max_xyz: AABB upper corner; symmetric.
        max_ee_speed_m_s: Cartesian end-effector speed cap.
        max_ee_accel_m_s2: Cartesian end-effector acceleration cap.
        max_ee_angular_speed_rad_s: CARTESIAN_TWIST angular-speed cap
            (Euclidean over wx,wy,wz), enforced by the C++ kernel's
            ``kCartesianTwist`` validator case alongside
            ``max_ee_speed_m_s``. ``SafetyEnvelope.max_ee_angular_speed_rad_s``
            is optional (``None`` = "no robot declares this bound");
            resolved to ``math.inf`` here, same as the two
            ``max_base_*_speed`` fields below.
        max_force_n: External force cap (Newtons).
        max_torque_nm: External torque cap (Nm).
        contact_force_threshold_n: Below this, no contact; above, contact.
        max_base_linear_speed_m_s: BODY_TWIST linear-speed cap (Euclidean
            over vx,vy,vz), enforced by the C++ kernel's ``kBodyTwist``
            validator case. ``SafetyEnvelope.max_base_linear_speed_m_s`` is
            optional (``None`` = "no robot declares this bound"); resolved
            to ``math.inf`` here, the same "unbounded" sentinel
            ``kPosInfinity`` is on the C++ side, so this field is always a
            concrete float and the kernel never has to special-case an
            absent bound.
        max_base_angular_speed_rad_s: BODY_TWIST angular-speed cap
            (Euclidean over wx,wy,wz); same optional-to-``inf`` resolution
            as ``max_base_linear_speed_m_s``.
        max_cartesian_step_m: CARTESIAN_DELTA per-step translation-delta
            cap (Euclidean over dx,dy,dz), enforced by the C++ kernel's
            ``kCartesianDelta`` validator case. ``SafetyEnvelope.max_cartesian_step_m``
            is optional (``None`` = "no robot declares this bound");
            resolved to ``math.inf`` here, same as the other optional
            per-mode bounds.
        max_cartesian_step_rad: CARTESIAN_DELTA per-step rotation-delta cap
            (Euclidean over the axis-angle triplet rx,ry,rz); same
            optional-to-``inf`` resolution as ``max_cartesian_step_m``.
        deadman_required: Logical OR of the two manifests.
        gripper_ee_names: Gripper end effectors the kernel bounds
            ``GRIPPER_*`` chunks for, from every actuated
            ``EndEffectorSpec`` that declares a ``command_convention``.
            Empty = no gripper channel; the kernel refuses gripper chunks.
        gripper_command_min: Per-entry lower bound
            (``EndEffectorSpec.resolved_command_range()``), in that end
            effector's convention.
        gripper_command_max: Per-entry upper bound; parallel to the above.
        joint_external_torque_max: Per-joint ceiling (N·m) on the kernel's
            external-torque estimate, in the same joint order as
            ``joint_position_min``; ``0.0`` = that joint is not monitored, and
            an all-zero (or empty) tuple turns the #373 collision tier off.
    """

    robot_name: str
    rskill_id: str
    rskill_revision: str
    n_dof: int
    joint_position_min: tuple[float, ...]
    joint_position_max: tuple[float, ...]
    joint_velocity_max: tuple[float, ...]
    joint_torque_max: tuple[float, ...]
    workspace_box_min_xyz: tuple[float, float, float] | None
    workspace_box_max_xyz: tuple[float, float, float] | None
    max_ee_speed_m_s: float
    max_ee_accel_m_s2: float
    max_ee_angular_speed_rad_s: float
    max_force_n: float
    max_torque_nm: float
    contact_force_threshold_n: float
    max_base_linear_speed_m_s: float
    max_base_angular_speed_rad_s: float
    max_cartesian_step_m: float
    max_cartesian_step_rad: float
    deadman_required: bool
    gripper_ee_names: tuple[str, ...] = ()
    gripper_command_min: tuple[float, ...] = ()
    gripper_command_max: tuple[float, ...] = ()
    joint_external_torque_max: tuple[float, ...] = ()


def _extract_gripper_channels(
    robot: RobotDescription, scene_convention: str | None
) -> tuple[tuple[str, ...], tuple[float, ...], tuple[float, ...]]:
    """(names, mins, maxs) for every actuated end effector with a declared command range.

    A scene convention replaces each gripper end effector's own range with
    that convention's, since the scene's environment, not the robot's HAL,
    consumes the value.
    """
    scene_range: tuple[float, float] | None = None
    if scene_convention is not None:
        if scene_convention not in GRIPPER_CONVENTION_RANGES:
            raise ROSConfigError(
                f"scene gripper_convention {scene_convention!r} has no intrinsic range; "
                f"a scene may only declare one of {sorted(GRIPPER_CONVENTION_RANGES)}."
            )
        scene_range = GRIPPER_CONVENTION_RANGES[scene_convention]
    names: list[str] = []
    mins: list[float] = []
    maxs: list[float] = []
    for ee in robot.end_effectors:
        if not ee.actuated or ee.kind == "tool":
            continue
        bound = scene_range or ee.resolved_command_range()
        if bound is None:
            continue
        names.append(ee.name)
        mins.append(float(bound[0]))
        maxs.append(float(bound[1]))
    return tuple(names), tuple(mins), tuple(maxs)


# Joint kinds that have a meaningful position / velocity / torque limit
# the kernel can enforce. Fixed joints have no DoF; we skip them.
_ACTUATED_JOINT_TYPES: frozenset[str] = frozenset({"revolute", "prismatic", "continuous"})


def _check_box_is_enforceable(
    box_min: tuple[float, float, float] | None, box_max: tuple[float, float, float] | None
) -> None:
    """Raise unless the merged box is absent, or two corners with ``min <= max``.

    The kernel enforces a box only when it has both corners, so a lone one would be a
    declared limit that nothing checks.
    """
    if box_min is None and box_max is None:
        return
    if box_min is None or box_max is None:
        raise ROSConfigError(
            "only one of workspace_box_min_xyz / workspace_box_max_xyz is set; both must be set "
            "together, or the workspace is not checked at all."
        )
    if not all(lo <= hi for lo, hi in zip(box_min, box_max, strict=True)):  # False on NaN too
        raise ROSConfigError(f"workspace box needs min <= max; got {box_min!r}..{box_max!r}.")


def _extract_joint_limits(
    robot: RobotDescription,
    skill_max_joint_speed_factor: float,
) -> tuple[
    tuple[float, ...],
    tuple[float, ...],
    tuple[float, ...],
    tuple[float, ...],
]:
    """Pull per-joint min/max position, max |velocity|, max |torque|.

    Velocity is pre-multiplied by ``skill_max_joint_speed_factor`` so the
    kernel does a single ``|v| > limit`` check per joint without needing
    to know about the factor.

    Joints without explicit limits get sentinel values — ``-inf`` for
    lower bounds, ``+inf`` for upper bounds, and ``+inf`` for velocity /
    torque caps — which the C++ kernel treats as "no enforcement on this
    joint." This matches how URDF/MJCF treats missing ``<limit>`` tags.
    """
    pos_min: list[float] = []
    pos_max: list[float] = []
    vel_max: list[float] = []
    tau_max: list[float] = []
    for j in robot.joints:
        # ``j.joint_type`` is the typed Enum; compare on .value to stay loose.
        if j.joint_type.value not in _ACTUATED_JOINT_TYPES:
            continue
        if j.position_limits is not None:
            pos_min.append(float(j.position_limits[0]))
            pos_max.append(float(j.position_limits[1]))
        else:
            pos_min.append(-math.inf)
            pos_max.append(math.inf)
        v = j.velocity_limit if j.velocity_limit is not None else math.inf
        vel_max.append(float(v) * float(skill_max_joint_speed_factor))
        tau = j.effort_limit if j.effort_limit is not None else math.inf
        tau_max.append(float(tau))
    return (tuple(pos_min), tuple(pos_max), tuple(vel_max), tuple(tau_max))


def _check_box_subset(
    skill_min: tuple[float, float, float] | None,
    skill_max: tuple[float, float, float] | None,
    robot_min: tuple[float, float, float] | None,
    robot_max: tuple[float, float, float] | None,
    *,
    label: str = "rSkill",
) -> None:
    """Raise ROSConfigError if the skill's workspace box loosens the robot's.

    ``robot_*`` is the ceiling; ``skill_*`` is the requested floor. The
    skill must declare a workspace **at most as large** as the robot's
    on every axis (i.e. ``skill_min >= robot_min`` and ``skill_max <=
    robot_max`` componentwise). When the robot leaves the box unset, the
    skill may declare anything (the ceiling is unbounded). Called only when the
    skill names the box, so ``None`` on both corners is an explicit ``null``:
    it would remove the robot's box, and is refused like any other loosening.
    """
    if robot_min is None or robot_max is None:
        # The robot leaves the box unset: anything goes; nothing to compare.
        return
    if skill_min is None and skill_max is None:
        raise ROSConfigError(
            f"{label} envelope sets workspace_box_{{min,max}}_xyz to null, which removes the "
            f"robot ceiling {robot_min!r}..{robot_max!r}; loosening rejected. Omit the fields "
            "to keep the robot's box."
        )
    if skill_min is None or skill_max is None:
        raise ROSConfigError(
            f"{label} envelope declared one of workspace_box_{{min,max}}_xyz "
            "but not the other; both must be set together."
        )
    axes = ("x", "y", "z")
    for i, axis in enumerate(axes):
        if skill_min[i] < robot_min[i] - 1e-9:
            raise ROSConfigError(
                f"{label} workspace_box_min_xyz[{axis}]={skill_min[i]!r} "
                f"loosens the robot ceiling "
                f"workspace_box_min_xyz[{axis}]={robot_min[i]!r}; "
                f"{label} envelope must be contained in the robot box."
            )
        if skill_max[i] > robot_max[i] + 1e-9:
            raise ROSConfigError(
                f"{label} workspace_box_max_xyz[{axis}]={skill_max[i]!r} "
                f"loosens the robot ceiling "
                f"workspace_box_max_xyz[{axis}]={robot_max[i]!r}."
            )


def _check_scalar_not_loosened(
    field: str,
    skill_value: float,
    robot_value: float,
    *,
    label: str = "rSkill",
) -> None:
    """Raise when ``skill_value > robot_value`` on a ``max_*`` field."""
    if skill_value > robot_value + 1e-9:
        raise ROSConfigError(
            f"{label} envelope {field}={skill_value!r} loosens robot ceiling "
            f"{field}={robot_value!r}; {label} envelope must be tighter "
            "or equal to the robot ceiling."
        )


def _resolve_optional_bound(value: float | None) -> float:
    """``None`` (SafetyEnvelope's "no bound declared") -> ``math.inf``.

    The same "unbounded" sentinel the C++ kernel's ``kPosInfinity`` uses, so
    every consumer of a per-control-mode bound (``max_base_linear_speed_m_s``,
    ``max_base_angular_speed_rad_s``, and any future optional bound) works
    with a plain float and never has to special-case ``None``.
    """
    return math.inf if value is None else float(value)


def _validate_envelope_tightens(
    ceiling: SafetyEnvelope,
    candidate: SafetyEnvelope,
    explicit_fields: frozenset[str],
    *,
    label: str,
) -> None:
    if "workspace_box_min_xyz" in explicit_fields or "workspace_box_max_xyz" in explicit_fields:
        _check_box_subset(
            candidate.workspace_box_min_xyz,
            candidate.workspace_box_max_xyz,
            ceiling.workspace_box_min_xyz,
            ceiling.workspace_box_max_xyz,
            label=label,
        )
    for field in (
        "max_ee_speed_m_s",
        "max_ee_accel_m_s2",
        "max_joint_speed_factor",
        "max_force_n",
        "max_torque_nm",
        "contact_force_threshold_n",
    ):
        if field in explicit_fields:
            _check_scalar_not_loosened(
                field, getattr(candidate, field), getattr(ceiling, field), label=label
            )
    # Optional (None-able) per-control-mode bounds: resolved through the same
    # None -> inf sentinel compute_intersection/kernel_params_from_envelope
    # use, so a skill genuinely cannot loosen a robot-declared base-speed
    # ceiling (an unset skill field stays inf, which never loosens anything).
    for field in (
        "max_ee_angular_speed_rad_s",
        "max_base_linear_speed_m_s",
        "max_base_angular_speed_rad_s",
        "max_cartesian_step_m",
        "max_cartesian_step_rad",
    ):
        if field in explicit_fields:
            _check_scalar_not_loosened(
                field,
                _resolve_optional_bound(getattr(candidate, field)),
                _resolve_optional_bound(getattr(ceiling, field)),
                label=label,
            )
    if "max_external_joint_torque_nm" in explicit_fields:
        for joint, value in candidate.max_external_joint_torque_nm.items():
            limit = ceiling.max_external_joint_torque_nm.get(joint)
            if limit is not None and value > limit:
                raise ROSConfigError(
                    f"{label} envelope raises max_external_joint_torque_nm[{joint!r}] to "
                    f"{value!r} above the ceiling {limit!r}; loosening rejected."
                )
    if (
        "deadman_required" in explicit_fields
        and ceiling.deadman_required
        and not candidate.deadman_required
    ):
        raise ROSConfigError(
            f"{label} envelope clears deadman_required while the robot ceiling "
            "requires it; loosening rejected."
        )


def merge_deploy_envelope(
    robot_env: SafetyEnvelope, deploy: SafetyEnvelope | None
) -> SafetyEnvelope:
    """Apply explicit deploy/workcell safety fields to the robot ceiling.

    Only fields explicitly present in the deploy YAML are considered; omitted
    fields keep the robot manifest's tighter values instead of resetting to
    ``SafetyEnvelope`` schema defaults.
    """
    if deploy is None:
        return robot_env
    deploy_set = frozenset(deploy.model_fields_set)
    _validate_envelope_tightens(robot_env, deploy, deploy_set, label="deploy")
    updates = {field: getattr(deploy, field) for field in deploy_set}
    if "max_external_joint_torque_nm" in deploy_set:
        # Per-joint, so a plain replace would DROP the robot's other joints: union instead.
        updates["max_external_joint_torque_nm"] = _union_min(
            robot_env.max_external_joint_torque_nm, deploy.max_external_joint_torque_nm
        )
    return robot_env.model_copy(update=updates)


def _union_min(a: Mapping[str, float], b: Mapping[str, float]) -> dict[str, float]:
    """Per-key ceiling union: every joint either side bounds, at the tighter value."""
    out = dict(a)
    for joint, value in b.items():
        out[joint] = min(value, out.get(joint, value))
    return out


def _intersect_workspace_boxes(
    base_min: tuple[float, float, float] | None,
    base_max: tuple[float, float, float] | None,
    skill_min: tuple[float, float, float] | None,
    skill_max: tuple[float, float, float] | None,
) -> tuple[tuple[float, float, float] | None, tuple[float, float, float] | None]:
    if skill_min is None and skill_max is None:
        return base_min, base_max
    if base_min is None or base_max is None:
        return skill_min, skill_max
    if skill_min is None or skill_max is None:
        raise ROSConfigError(
            "rSkill envelope declared one of workspace_box_{min,max}_xyz "
            "but not the other; both must be set together."
        )
    out_min = (
        max(base_min[0], skill_min[0]),
        max(base_min[1], skill_min[1]),
        max(base_min[2], skill_min[2]),
    )
    out_max = (
        min(base_max[0], skill_max[0]),
        min(base_max[1], skill_max[1]),
        min(base_max[2], skill_max[2]),
    )
    for i, axis in enumerate(("x", "y", "z")):
        if out_min[i] > out_max[i] + 1e-9:
            raise ROSConfigError(
                f"workspace intersection is empty on {axis}: min={out_min[i]!r}, "
                f"max={out_max[i]!r}."
            )
    return out_min, out_max


def compute_intersection(
    robot: RobotDescription,
    skill: RSkillManifest | None,
    *,
    deploy: SafetyEnvelope | None = None,
    gripper_convention: str | None = None,
) -> EnvelopeIntersection:
    """Return the validated intersection of a robot ceiling and a skill envelope.

    When ``skill`` is ``None`` or its ``envelope`` is unset, the
    intersection is simply the robot ceiling (no per-skill tightening).
    Otherwise every scalar ``max_*`` field is intersected with ``min(robot,
    skill)``; the workspace AABB is intersected via the
    ``[max(mins), min(maxes)]`` rule; ``deadman_required`` is the logical
    OR of the two.

    Args:
        robot: The robot manifest (the ceiling).
        skill: Optional rSkill manifest (the optional tighter envelope).
        deploy: Optional deploy-scene workcell envelope; explicit fields must
            tighten the robot ceiling before skill intersection.
        gripper_convention: The gripper encoding a simulated scene's
            environment consumes (``SCENES.meta(id)["gripper_convention"]``).
            When set, every actuated gripper end effector is bounded by that
            convention's range instead of its own ``command_range``.

    Returns:
        An ``EnvelopeIntersection`` ready to be serialized for the
        C++ kernel.

    Raises:
        ROSConfigError: When ``skill.envelope`` loosens the robot ceiling on
            any field (the loader refuses to honor a looser envelope,
            CLAUDE.md §1.1, §1.4), or ``gripper_convention`` is a physical
            convention with no intrinsic range.
    """
    robot_env: SafetyEnvelope = robot.safety
    merged_env = merge_deploy_envelope(robot_env, deploy)
    skill_env: SafetyEnvelope | None = skill.envelope if skill is not None else None

    # ``model_fields_set`` tells us which fields the user *explicitly set*
    # on the skill manifest vs which fields took the SafetyEnvelope schema
    # default. We only validate / apply fields that were explicitly set —
    # a skill that only declares ``max_force_n`` does NOT silently
    # override the robot's tighter ``max_torque_nm`` with the schema
    # default of 10 Nm.
    skill_set: frozenset[str] = (
        frozenset(skill_env.model_fields_set) if skill_env is not None else frozenset()
    )

    # Validate the skill envelope first — if it loosens the robot, fail loudly.
    if skill_env is not None:
        _validate_envelope_tightens(robot_env, skill_env, skill_set, label="rSkill")

    # Intersection: pick the tighter of each scalar, but only consider the
    # skill value when it was explicitly set.
    def _pick_min(field: str) -> float:
        r = getattr(merged_env, field)
        if skill_env is None or field not in skill_set:
            return float(r)
        return float(min(r, getattr(skill_env, field)))

    def _pick_min_optional(field: str) -> float:
        """Like ``_pick_min``, for a ``float | None`` SafetyEnvelope field.

        ``None`` (no bound declared) resolves to ``math.inf`` before the
        min, so "robot declares no bound, skill declares 0.3" still picks
        the skill's tighter 0.3, and "neither declares a bound" correctly
        stays unbounded.
        """
        r = _resolve_optional_bound(getattr(merged_env, field))
        if skill_env is None or field not in skill_set:
            return r
        return min(r, _resolve_optional_bound(getattr(skill_env, field)))

    # Workspace AABB: ``robot/deploy ∩ skill`` axis-by-axis when both corners are
    # explicitly set on the skill; otherwise use the deploy-tightened robot box.
    skill_set_box = (
        "workspace_box_min_xyz" in skill_set
        and "workspace_box_max_xyz" in skill_set
        and skill_env is not None
        and skill_env.workspace_box_min_xyz is not None
        and skill_env.workspace_box_max_xyz is not None
    )
    if skill_set_box:
        ws_min, ws_max = _intersect_workspace_boxes(
            merged_env.workspace_box_min_xyz,
            merged_env.workspace_box_max_xyz,
            skill_env.workspace_box_min_xyz,  # type: ignore[union-attr]  # reason: skill_set_box implies non-None
            skill_env.workspace_box_max_xyz,  # type: ignore[union-attr]  # reason: skill_set_box implies non-None
        )
    else:
        ws_min = merged_env.workspace_box_min_xyz
        ws_max = merged_env.workspace_box_max_xyz

    if skill_env is not None and not skill_set_box:
        # A lone skill corner is dropped by the branch above when the robot has no box.
        _check_box_is_enforceable(skill_env.workspace_box_min_xyz, skill_env.workspace_box_max_xyz)
    _check_box_is_enforceable(ws_min, ws_max)

    # Joint-level limits — pull from JointSpec and pre-multiply velocity.
    factor = _pick_min("max_joint_speed_factor")
    pos_min, pos_max, vel_max, tau_max = _extract_joint_limits(robot, factor)

    # OR with the skill's deadman_required only when explicitly set.
    deadman_required = merged_env.deadman_required or (
        skill_env.deadman_required
        if skill_env is not None and "deadman_required" in skill_set
        else False
    )

    gripper_names, gripper_min, gripper_max = _extract_gripper_channels(robot, gripper_convention)

    ext_torque = dict(merged_env.max_external_joint_torque_nm)
    if skill_env is not None and "max_external_joint_torque_nm" in skill_set:
        ext_torque = _union_min(ext_torque, skill_env.max_external_joint_torque_nm)
    actuated = [j.name for j in robot.joints if j.joint_type.value in _ACTUATED_JOINT_TYPES]
    if unknown := sorted(set(ext_torque) - set(actuated)):
        raise ROSConfigError(
            f"max_external_joint_torque_nm names {unknown}, which are not actuated joints of "
            f"{robot.name!r}."
        )
    if ext_torque and robot.force_observer is None:
        raise ROSConfigError(
            f"max_external_joint_torque_nm is set but {robot.name!r} declares no "
            "force_observer model, so nothing would estimate the torque it bounds."
        )
    ext_torque_max = (
        tuple(float(ext_torque.get(name, 0.0)) for name in actuated) if ext_torque else ()
    )

    return EnvelopeIntersection(
        robot_name=robot.name,
        rskill_id=skill.name if skill is not None else "",
        rskill_revision=skill.version if skill is not None else "",
        n_dof=len(pos_min),
        joint_position_min=pos_min,
        joint_position_max=pos_max,
        joint_velocity_max=vel_max,
        joint_torque_max=tau_max,
        workspace_box_min_xyz=ws_min,
        workspace_box_max_xyz=ws_max,
        max_ee_speed_m_s=_pick_min("max_ee_speed_m_s"),
        max_ee_accel_m_s2=_pick_min("max_ee_accel_m_s2"),
        max_ee_angular_speed_rad_s=_pick_min_optional("max_ee_angular_speed_rad_s"),
        max_force_n=_pick_min("max_force_n"),
        max_torque_nm=_pick_min("max_torque_nm"),
        contact_force_threshold_n=_pick_min("contact_force_threshold_n"),
        max_base_linear_speed_m_s=_pick_min_optional("max_base_linear_speed_m_s"),
        max_base_angular_speed_rad_s=_pick_min_optional("max_base_angular_speed_rad_s"),
        max_cartesian_step_m=_pick_min_optional("max_cartesian_step_m"),
        max_cartesian_step_rad=_pick_min_optional("max_cartesian_step_rad"),
        deadman_required=deadman_required,
        gripper_ee_names=gripper_names,
        gripper_command_min=gripper_min,
        gripper_command_max=gripper_max,
        joint_external_torque_max=ext_torque_max,
    )


def kernel_params_from_envelope(envelope: EnvelopeIntersection) -> dict[str, object]:
    """Translate ``EnvelopeIntersection`` → safety_kernel ROS parameters.

    The C++ safety kernel (``cpp/openral_safety_kernel/``) reads its envelope
    exclusively from per-field ROS parameters (added 2026-05-24). Canonical
    Python → ROS-params converter, used by ``openral deploy sim``'s
    ``deploy_e2e.launch.py`` (feeding ``robots/<id>/robot.yaml``), by
    ``kernel_only`` launches, and by every C++/Python kernel test fixture.

    Workspace-box corners are *omitted* (not empty arrays) when unset —
    launch_ros's parameter validator rejects empty ``double_array``
    parameters, and the kernel already defaults them empty, so omission has
    the same "unbounded Cartesian envelope" semantics.

    Args:
        envelope: Validated envelope intersection (typically from
            ``compute_intersection``).

    Returns:
        A dict mapping each ROS parameter name to a value of the right
        type, ready to plug into a ``LifecycleNode(parameters=[…])``
        list or a ``rclcpp::NodeOptions.parameter_overrides({…})``
        block.

    Raises:
        ValueError: If any limit, scalar or per joint, is NaN — a bug in
            ``compute_intersection`` we want to surface, not propagate.
    """
    if any(
        math.isnan(value)
        for value in (
            envelope.max_ee_speed_m_s,
            envelope.max_ee_accel_m_s2,
            envelope.max_ee_angular_speed_rad_s,
            envelope.max_force_n,
            envelope.max_torque_nm,
            envelope.contact_force_threshold_n,
            envelope.max_base_linear_speed_m_s,
            envelope.max_base_angular_speed_rad_s,
            envelope.max_cartesian_step_m,
            envelope.max_cartesian_step_rad,
            *envelope.joint_position_min,
            *envelope.joint_position_max,
            *envelope.joint_velocity_max,
            *envelope.joint_torque_max,
            *(envelope.workspace_box_min_xyz or ()),
            *(envelope.workspace_box_max_xyz or ()),
        )
    ):
        raise ValueError(f"NaN limit in envelope: {envelope!r}")

    params: dict[str, object] = {
        "n_dof": int(envelope.n_dof),
        "robot_name": envelope.robot_name,
        "rskill_id": envelope.rskill_id,
        "skill_revision": envelope.rskill_revision,
        "joint_position_min": [float(v) for v in envelope.joint_position_min],
        "joint_position_max": [float(v) for v in envelope.joint_position_max],
        "joint_velocity_max": [float(v) for v in envelope.joint_velocity_max],
        "joint_torque_max": [float(v) for v in envelope.joint_torque_max],
        "max_ee_speed_m_s": float(envelope.max_ee_speed_m_s),
        "max_ee_accel_m_s2": float(envelope.max_ee_accel_m_s2),
        "max_ee_angular_speed_rad_s": float(envelope.max_ee_angular_speed_rad_s),
        "max_force_n": float(envelope.max_force_n),
        "max_torque_nm": float(envelope.max_torque_nm),
        "contact_force_threshold_n": float(envelope.contact_force_threshold_n),
        "max_base_linear_speed_m_s": float(envelope.max_base_linear_speed_m_s),
        "max_base_angular_speed_rad_s": float(envelope.max_base_angular_speed_rad_s),
        "max_cartesian_step_m": float(envelope.max_cartesian_step_m),
        "max_cartesian_step_rad": float(envelope.max_cartesian_step_rad),
        "deadman_required": bool(envelope.deadman_required),
    }
    # ros2 cannot type an empty array parameter, and the kernel declares all
    # three defaulted-empty, so a robot with no gripper channel omits them.
    if envelope.gripper_ee_names:
        params["gripper_ee_names"] = list(envelope.gripper_ee_names)
        params["gripper_command_min"] = [float(v) for v in envelope.gripper_command_min]
        params["gripper_command_max"] = [float(v) for v in envelope.gripper_command_max]
    # Omitted when no joint is monitored (ros2 cannot type an empty array; the
    # kernel defaults it empty = tier off).
    if any(v > 0.0 for v in envelope.joint_external_torque_max):
        params["joint_external_torque_max"] = [float(v) for v in envelope.joint_external_torque_max]
    if envelope.workspace_box_min_xyz is not None:
        params["workspace_box_min_xyz"] = [float(v) for v in envelope.workspace_box_min_xyz]
    if envelope.workspace_box_max_xyz is not None:
        params["workspace_box_max_xyz"] = [float(v) for v in envelope.workspace_box_max_xyz]
    return params


_JOINT_KIND_CODE = {
    JointType.REVOLUTE: 1,
    JointType.CONTINUOUS: 1,
    JointType.PRISMATIC: 2,
}
# A ``MimicJoint`` edge: the kernel's ``JointKind::kMimicRevolute`` /
# ``kMimicPrismatic``, posed at ``multiplier * qpos[dof] + offset`` of the
# mimicked joint's column (no qpos column of its own).
_MIMIC_KIND_CODE = {
    JointType.REVOLUTE: 3,
    JointType.CONTINUOUS: 3,
    JointType.PRISMATIC: 4,
}


@dataclasses.dataclass(frozen=True)
class _Edge:
    """One parent→child edge of the collision tree.

    ``dof_index`` is the edge's column in ``RobotDescription.joints`` for a
    movable joint, the **mimicked** joint's column for a ``MimicJoint``, or
    ``-1`` for a rigid ``FixedAttachment`` (which has no commanded column).
    ``joint_type`` is ``JointType.FIXED`` for an attachment, so the existing
    ``_JOINT_KIND_CODE`` lookup already lowers it to the kernel's static kind.
    ``mimic`` is ``(multiplier, offset)`` for a ``MimicJoint`` edge, else
    ``None``.
    """

    parent_link: str
    joint_type: JointType
    dof_index: int
    origin_xyz: tuple[float, float, float]
    origin_rpy: tuple[float, float, float]
    axis_xyz: tuple[float, float, float]
    mimic: tuple[float, float] | None = None


def _ordered_collision_links(
    robot: RobotDescription,
) -> tuple[list[str], dict[str, int], dict[str, _Edge]]:
    """Topologically order the kinematic links (every parent before its children).

    The tree is the union of the robot's **movable** ``joints``, its rigid
    ``fixed_attachments`` and its ``mimic_joints`` (a link posed by another
    joint's value: the OpenArm's follower finger). All are needed: ``joints`` alone is only the
    actuated skeleton, so a robot with any rigid mount (a Franka hand on the
    flange, a bimanual rig's arm pedestals) would otherwise present as a
    *forest* of several disconnected components. A forest has no safe
    interpretation — treating a component's top link as a second base would
    silently place that subtree at the robot's origin, fabricating impossible
    contacts and leaving the subtree's real swept volume unmodelled — so this
    refuses, naming the disconnected roots (CLAUDE.md §1.1, §1.4: the loader
    rejects, never guesses).

    Returns the ordered link names, a name→index map, and a child-link → edge
    map.

    Raises:
        ROSConfigError: When the collision links do not form exactly one
            connected tree — several roots (missing ``fixed_attachments``), or
            a cycle.
    """
    edge_of_child: dict[str, _Edge] = {
        j.child_link: _Edge(
            parent_link=j.parent_link,
            joint_type=j.joint_type,
            dof_index=idx,
            origin_xyz=j.origin_xyz,
            origin_rpy=j.origin_rpy,
            axis_xyz=j.axis_xyz,
        )
        for idx, j in enumerate(robot.joints)
    }
    # ``RobotDescription._validate_fixed_attachments`` already rejects an
    # attachment that re-defines a link a joint defines, so this cannot clobber.
    for att in robot.fixed_attachments:
        edge_of_child[att.child_link] = _Edge(
            parent_link=att.parent_link,
            joint_type=JointType.FIXED,
            dof_index=-1,
            origin_xyz=att.origin_xyz,
            origin_rpy=att.origin_rpy,
            axis_xyz=(0.0, 0.0, 1.0),
        )
    # ``RobotDescription._validate_fixed_attachments`` also checks a mimic
    # child is defined once and its ``mimics`` is a real joint.
    column = {j.name: i for i, j in enumerate(robot.joints)}
    for mim in robot.mimic_joints:
        edge_of_child[mim.child_link] = _Edge(
            parent_link=mim.parent_link,
            joint_type=mim.joint_type,
            dof_index=column[mim.mimics],
            origin_xyz=mim.origin_xyz,
            origin_rpy=mim.origin_rpy,
            axis_xyz=mim.axis_xyz,
            mimic=(float(mim.multiplier), float(mim.offset)),
        )

    children_of: dict[str, list[str]] = {}
    all_links: set[str] = set()
    for child, edge in edge_of_child.items():
        all_links.add(edge.parent_link)
        all_links.add(child)
        children_of.setdefault(edge.parent_link, []).append(child)
    for kids in children_of.values():
        kids.sort()

    roots = sorted(link for link in all_links if link not in edge_of_child)
    if not roots:
        raise ROSConfigError(
            f"robot {robot.name!r}: every collision link has a parent, so the "
            "kinematic chain contains a cycle and no link can be placed relative "
            "to a base."
        )
    if len(roots) != 1:
        detail = ", ".join(f"{r!r} ({len(_component(r, children_of))} links)" for r in roots)
        raise ROSConfigError(
            f"robot {robot.name!r}: collision links form {len(roots)} disconnected "
            f"trees, not one — roots: {detail}. Every link must be placeable "
            "relative to the robot's base, or the safety kernel cannot know where "
            "it sweeps. 'joints' enumerates only movable joints, so declare each "
            "rigid mount in 'fixed_attachments' (name, parent_link, child_link, "
            "origin_xyz, origin_rpy), taking the transform from the robot's real "
            "URDF/MJCF at the zero configuration — never estimate one."
        )

    ordered: list[str] = []
    queue = list(roots)
    while queue:
        link = queue.pop(0)
        ordered.append(link)
        queue.extend(children_of.get(link, []))
    if len(ordered) != len(all_links):
        orphaned = sorted(all_links - set(ordered))
        raise ROSConfigError(
            f"robot {robot.name!r}: collision links {orphaned} are unreachable from "
            f"root {roots[0]!r} — the kinematic chain contains a cycle."
        )
    index = {name: i for i, name in enumerate(ordered)}
    return ordered, index, edge_of_child


def _component(root: str, children_of: dict[str, list[str]]) -> list[str]:
    """Links reachable from ``root`` — used only to size a diagnostic message."""
    seen: list[str] = []
    queue = [root]
    while queue:
        link = queue.pop(0)
        seen.append(link)
        queue.extend(children_of.get(link, []))
    return seen


def _primitives_by_link(
    robot: RobotDescription, index: dict[str, int]
) -> dict[str, list[LinkCollisionGeometry]]:
    """Map each link to its collision primitives, in manifest order, validating references.

    A link may carry several (a capsule chain, a box plus a capsule): the kernel
    skips same-link pairs in ``check_self_collision`` and folds a link pair's
    gap as the minimum over its primitives, so more primitives on a link can
    only add trips, never remove one.
    """
    by_link: dict[str, list[LinkCollisionGeometry]] = {}
    for geom in robot.collision_geometry:
        if geom.link_name not in index:
            msg = f"collision_geometry references unknown link {geom.link_name!r}"
            raise ROSConfigError(msg)
        by_link.setdefault(geom.link_name, []).append(geom)
    return by_link


def collision_params_from_description(  # noqa: PLR0912, PLR0915
    robot: RobotDescription, *, margin_m: float | None = None
) -> dict[str, object]:
    """Flatten a robot's collision geometry into safety_kernel ROS parameters.

    Lowers ``RobotDescription.collision_geometry`` +
    ``RobotDescription.allowed_collision_pairs`` + the kinematic chain
    (``joints``, ``RobotDescription.fixed_attachments`` **and** ``mimic_joints``, with their
    ``origin_xyz``/``origin_rpy``/``axis_xyz``) into the flat parallel arrays
    the C++ kernel's ``load_collision_model`` reads. The manifest stays the
    normative kinematic source; this never parses URDF/MJCF (the offline
    lowering tool populates joint origins + capsules in the manifest first).

    The two lists together must describe exactly **one** connected tree: any
    link the movable ``joints`` don't reach (a rigidly mounted hand, a
    bimanual rig's arm pedestals) belongs in ``fixed_attachments``; a
    manifest that leaves it out is rejected rather than lowered with that
    subtree dumped at the origin. Links are emitted in topological order
    (every parent before its children) so kernel forward kinematics can
    resolve each from its already-computed parent frame; a link's per-row
    joint index is its defining joint's position in ``robot.joints`` (same
    ordering as the envelope joint arrays and ``ActionChunk.flat``).

    A link may carry any number of primitives (a capsule chain, a box plus a
    capsule); each is emitted under the link's index. A boxed link declaring
    ``LinkCollisionGeometry.tight_geometry`` also
    lowers a CSR-packed 26-DOP (and, when it fits the kernel's vertex budget,
    an exact convex hull) into ``collision_box_hull``/``collision_hull_*`` —
    these drive the kernel's staged arm-link-vs-world-voxel narrow phase; box
    arrays are still emitted unchanged since the box remains the broad-phase
    bound. A manifest declaring none lowers exactly as before. A ``MimicJoint``
    edge lowers to joint kind 3 (revolute) / 4 (prismatic) on the mimicked
    joint's ``collision_dof_index`` column, with the relation in the per-link
    ``collision_mimic_multiplier`` / ``collision_mimic_offset`` arrays (emitted
    only when the tree has a mimic edge; identity for every other link), so the
    kernel poses the follower finger at the gripper's commanded value
    (``docs/reference/finger-mimic-geometry.md``).

    Args:
        robot: The robot manifest. No collision geometry → returns
            ``{"self_collision_enabled": False}`` (the kernel runs the scalar
            envelope check only, exactly as before this lowering was added).
        margin_m: Clearance margin in metres; a pair closer than this fires
            (default ``0.0`` = collide on touch).

    Returns:
        A ROS-parameter dict to merge into ``kernel_params_from_envelope``'s
        output.

    Raises:
        ROSConfigError: If the collision links do not form exactly one
            connected tree (missing ``fixed_attachments``, or a cycle), if a
            primitive references an unknown link, or if a joint without a commanded
            column (``joint_type: fixed``) comes before a movable one.
    """
    if not robot.collision_geometry:
        return {"self_collision_enabled": False}

    # `collision_dof_index` counts `robot.joints`; the envelope's columns (`n_dof`) skip a
    # joint that has none. A movable joint after such an entry would be read one column off,
    # or past the end of every row, which the kernel cannot collision-check at all.
    movable = [j.joint_type.value in _ACTUATED_JOINT_TYPES for j in robot.joints]
    if movable != sorted(movable, reverse=True):
        rigid = [j.name for j, m in zip(robot.joints, movable, strict=True) if not m]
        raise ROSConfigError(
            f"{robot.name!r} lists joints {rigid} without a commanded column before a movable "
            "joint, so its collision model would read the wrong columns. Declare a rigid link "
            "under fixed_attachments instead."
        )

    # An explicit margin_m arg overrides; otherwise use the manifest's
    # safety.self_collision_margin_m (default 0.0 = collide on touch).
    if margin_m is None:
        margin_m = float(getattr(robot.safety, "self_collision_margin_m", 0.0) or 0.0)

    ordered, index, edge_of_child = _ordered_collision_links(robot)
    primitives_of = _primitives_by_link(robot, index)

    parent: list[int] = []
    joint_kind: list[int] = []
    dof_index: list[int] = []
    origin_xyzrpy: list[float] = []
    axis: list[float] = []
    mimic_multiplier: list[float] = []
    mimic_offset: list[float] = []

    for name in ordered:
        edge = edge_of_child.get(name)
        if edge is None:
            # The tree's single root (``_ordered_collision_links`` guarantees
            # there is exactly one): the base, at the identity frame.
            parent.append(-1)
            joint_kind.append(0)
            dof_index.append(-1)
            origin_xyzrpy.extend([0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
            axis.extend([0.0, 0.0, 1.0])
            mimic_multiplier.append(1.0)
            mimic_offset.append(0.0)
        else:
            parent.append(index[edge.parent_link])
            codes = _MIMIC_KIND_CODE if edge.mimic is not None else _JOINT_KIND_CODE
            joint_kind.append(codes.get(edge.joint_type, 0))
            dof_index.append(edge.dof_index if edge.joint_type in codes else -1)
            origin_xyzrpy.extend([float(v) for v in (*edge.origin_xyz, *edge.origin_rpy)])
            axis.extend([float(v) for v in edge.axis_xyz])
            mimic_multiplier.append(edge.mimic[0] if edge.mimic is not None else 1.0)
            mimic_offset.append(edge.mimic[1] if edge.mimic is not None else 0.0)

    # Each link's primitive is routed by shape: capsules/spheres to the capsule
    # arrays (sphere = zero-length capsule), boxes to the OBB arrays
    # (issue #84). Both are flat per-primitive lists tagged with the link index.
    capsule_link: list[int] = []
    capsule_radius: list[float] = []
    capsule_half_length: list[float] = []
    capsule_origin_xyzrpy: list[float] = []
    box_link: list[int] = []
    box_half_extents: list[float] = []
    box_origin_xyzrpy: list[float] = []
    # Tight geometry, CSR-packed and parallel to the box arrays. ``box_hull[b]``
    # is the index of box ``b``'s tight representation or ``-1`` for none, so a
    # manifest that declares none lowers byte-for-byte as it did before and the
    # kernel keeps the shipped ``box_box_distance`` narrow phase everywhere.
    box_hull: list[int] = []
    hull_dop_lo: list[float] = []
    hull_dop_hi: list[float] = []
    hull_vertex_first: list[int] = []
    hull_vertex_count: list[int] = []
    hull_vertices: list[float] = []

    def add_hull(tight: TightCollisionGeometry) -> int:
        hull_dop_lo.extend(float(v) for v in tight.dop_lo_m)
        hull_dop_hi.extend(float(v) for v in tight.dop_hi_m)
        hull_vertex_first.append(len(hull_vertices) // 3)
        hull_vertex_count.append(len(tight.hull_vertices_m))
        for vertex in tight.hull_vertices_m:
            hull_vertices.extend(float(c) for c in vertex)
        return len(hull_vertex_count) - 1

    for name in ordered:
        for geom in primitives_of.get(name, []):
            shape = geom.shape
            if isinstance(shape, BoxShape):
                box_link.append(index[name])
                box_half_extents.extend([float(h) for h in shape.half_extents_m])
                box_origin_xyzrpy.extend([float(v) for v in geom.origin_xyz_rpy])
                tight = geom.tight_geometry
                if tight is None:
                    box_hull.append(-1)
                else:
                    box_hull.append(add_hull(tight))
            elif isinstance(shape, CapsuleShape | SphereShape):
                # A sphere is a zero-length capsule; both share `radius_m`.
                half_length = shape.length_m / 2.0 if isinstance(shape, CapsuleShape) else 0.0
                capsule_link.append(index[name])
                capsule_radius.append(float(shape.radius_m))
                capsule_half_length.append(float(half_length))
                capsule_origin_xyzrpy.extend([float(v) for v in geom.origin_xyz_rpy])
            else:
                # Fail closed on a primitive this lowering does not understand.
                # The branch above used to be a bare `else`, so ANY future member of
                # `CollisionShape` was lowered as a zero-length capsule of its
                # `radius_m` — silently, and in the UNSAFE direction: a capsule of
                # radius r is contained in every non-spherical primitive that
                # carries r, so the kernel would have received a strictly SMALLER
                # volume than the manifest declared and missed real contacts inside
                # the difference. Refusing to build the params instead is
                # at-least-as-conservative by construction: no envelope is emitted,
                # so no motion is authorised against a wrong one.
                raise ROSConfigError(
                    f"link {name!r} declares collision primitive {shape.shape!r}, which "
                    f"{__name__} cannot lower. Add it to the capsule/box routing here "
                    "(and to the kernel's distance routines) before using it in a "
                    "manifest — it must never be lowered as an assumed capsule."
                )

    allowed_pairs: list[int] = []
    for a, b in robot.allowed_collision_pairs:
        if a in index and b in index:
            allowed_pairs.extend([index[a], index[b]])

    params: dict[str, object] = {
        "self_collision_enabled": True,
        "self_collision_margin_m": float(margin_m),
        "collision_n_links": len(ordered),
        "collision_parent": parent,
        "collision_joint_kind": joint_kind,
        "collision_dof_index": dof_index,
        "collision_origin_xyzrpy": origin_xyzrpy,
        "collision_axis": axis,
        "collision_link_names": ordered,
    }
    if robot.mimic_joints:
        params["collision_mimic_multiplier"] = mimic_multiplier
        params["collision_mimic_offset"] = mimic_offset
    # Per-primitive arrays (capsules, boxes) and the allowed-pair list are omitted
    # when empty: launch_ros collapses an empty Python list to ``()`` and
    # ensure_argument_type rejects it. An all-box robot (SO-101) has zero
    # capsules; a capsule-only robot has zero boxes; both are valid. The kernel
    # declares its own ``[]`` default for each (same guard as
    # ``collision_base_dofs`` in deploy_e2e.launch.py).
    if capsule_link:
        params["collision_capsule_link"] = capsule_link
        params["collision_capsule_radius"] = capsule_radius
        params["collision_capsule_half_length"] = capsule_half_length
        params["collision_capsule_origin_xyzrpy"] = capsule_origin_xyzrpy
    if box_link:
        params["collision_box_link"] = box_link
        params["collision_box_half_extents"] = box_half_extents
        params["collision_box_origin_xyzrpy"] = box_origin_xyzrpy
    # Only emitted when at least one box actually carries tight geometry, so the
    # kernel's `box_hull.size() == boxes.size()` gate is what switches the staged
    # narrow phase on. `collision_hull_vertices` can legitimately be empty (every
    # declared hull is stage 1 only, which is `panda_link1`'s case), and the
    # empty-list-omission rule above applies to it as it does to the rest.
    if any(h >= 0 for h in box_hull):
        params["collision_box_hull"] = box_hull
        params["collision_hull_dop_lo"] = hull_dop_lo
        params["collision_hull_dop_hi"] = hull_dop_hi
        params["collision_hull_vertex_first"] = hull_vertex_first
        params["collision_hull_vertex_count"] = hull_vertex_count
        if hull_vertices:
            params["collision_hull_vertices"] = hull_vertices
    if allowed_pairs:
        params["collision_allowed_pairs"] = allowed_pairs
    if robot.force_observer is not None:
        params.update(_force_observer_params(robot, robot.force_observer, ordered, edge_of_child))
    return with_joint_curves(params, robot)


def with_joint_curves(params: Mapping[str, object], robot: RobotDescription) -> dict[str, object]:
    """``params`` plus the ``collision_curve_*`` arrays for the robot's ``urdf_curve`` joints.

    Each link whose ``collision_dof_index`` column is a joint with a
    ``JointSpec.urdf_curve`` gets that curve: the kernel and the self-filter pose it at
    ``curve(q)`` (a mimic link at ``multiplier * curve(q) + offset``), the URDF value the
    HAL publishes to /tf and the sim drives (issue #533). Per link:
    ``collision_curve_point_first`` (``-1`` = none) and ``collision_curve_point_count``
    index ``collision_curve_points``, flat ``(value, urdf value)`` pairs sorted by
    value. Any stale curve arrays are dropped first; none are emitted when no joint has a
    curve, so such a robot's params are unchanged. Works on either lowering's params
    (manifest or MJCF): both number columns by ``robot.joints``.

    Example:
        >>> from openral_core import RobotDescription
        >>> d = RobotDescription.from_yaml("robots/droid_franka_robotiq/robot.yaml")
        >>> p = collision_params_from_description(d)
        >>> p["collision_curve_points"][:4]
        [0.0, 0.7853982, 1.0, 0.0]
    """
    out = {k: v for k, v in params.items() if not k.startswith("collision_curve_")}
    curves = [j.urdf_curve for j in robot.joints]
    if not any(curves):
        return out
    dof_index = [int(v) for v in cast("list[int]", params.get("collision_dof_index", []))]
    first: list[int] = []
    count: list[int] = []
    points: list[float] = []
    for dof in dof_index:
        curve = curves[dof] if 0 <= dof < len(curves) else None
        if curve is None:
            first.append(-1)
            count.append(0)
            continue
        first.append(len(points) // 2)
        count.append(len(curve))
        points.extend(float(v) for point in curve for v in point)
    if points:
        out["collision_curve_point_first"] = first
        out["collision_curve_point_count"] = count
        out["collision_curve_points"] = points
    return out


def _force_observer_params(
    robot: RobotDescription,
    spec: ForceObserverSpec,
    ordered: list[str],
    edge_of_child: Mapping[str, _Edge],
) -> dict[str, object]:
    """The #373 observer model as kernel params, parallel to the collision links.

    Link ``i``'s joint terms describe the joint INTO link ``i``; a fixed or mimic
    edge, or a link the model does not list, gets zeros (massless / frictionless).
    """
    inertial = {x.link: x for x in spec.links}
    friction = {x.joint: x for x in spec.joints}
    mass: list[float] = []
    com: list[float] = []
    inertia: list[float] = []
    armature: list[float] = []
    viscous: list[float] = []
    coulomb: list[float] = []
    offset: list[float] = []
    for name in ordered:
        body = inertial.get(name)
        mass.append(float(body.mass_kg) if body else 0.0)
        com.extend(float(v) for v in (body.com_xyz_m if body else (0.0, 0.0, 0.0)))
        inertia.extend(float(v) for v in (body.inertia_kgm2 if body else (0.0,) * 6))
        edge = edge_of_child.get(name)
        joint = (
            friction.get(robot.joints[edge.dof_index].name)
            if edge is not None and edge.mimic is None and edge.dof_index >= 0
            else None
        )
        armature.append(float(joint.armature_kgm2) if joint else 0.0)
        viscous.append(float(joint.viscous_nm_s_per_rad) if joint else 0.0)
        coulomb.append(float(joint.coulomb_nm) if joint else 0.0)
        offset.append(float(joint.offset_nm) if joint else 0.0)
    return {
        "force_observer_enabled": True,
        "force_observer_gain_per_s": float(spec.gain_per_s),
        "force_observer_coulomb_velocity_rad_s": float(spec.coulomb_velocity_rad_s),
        "force_observer_limit_margin_rad": float(spec.limit_margin_rad),
        "force_observer_gravity": [float(v) for v in spec.gravity_xyz_m_s2],
        "force_observer_link_mass": mass,
        "force_observer_link_com": com,
        "force_observer_link_inertia": inertia,
        "force_observer_joint_armature": armature,
        "force_observer_joint_viscous": viscous,
        "force_observer_joint_coulomb": coulomb,
        "force_observer_joint_offset": offset,
    }


def merge_extra_allowed_pairs(
    params: Mapping[str, object], pairs: list[tuple[str, str]]
) -> dict[str, object]:
    """Append deploy-scene allowed collision pairs to kernel collision params."""
    merged = dict(params)
    if not pairs or not bool(merged.get("self_collision_enabled", False)):
        return merged

    raw_names = merged.get("collision_link_names")
    if not isinstance(raw_names, list) or not all(isinstance(name, str) for name in raw_names):
        raise ROSConfigError("collision_link_names missing from self-collision params.")
    names = cast(list[str], raw_names)
    index = {name: i for i, name in enumerate(names)}

    existing_raw = merged.get("collision_allowed_pairs", [])
    if not isinstance(existing_raw, list) or not all(isinstance(i, int) for i in existing_raw):
        raise ROSConfigError("collision_allowed_pairs must be a flat list of integer indices.")
    if len(existing_raw) % 2:
        raise ROSConfigError("collision_allowed_pairs must contain index pairs.")

    allowed_pairs = list(cast(list[int], existing_raw))
    seen: set[tuple[int, int]] = set()
    for i in range(0, len(allowed_pairs), 2):
        lo, hi = sorted((allowed_pairs[i], allowed_pairs[i + 1]))
        seen.add((lo, hi))

    valid = ", ".join(names)
    for a, b in pairs:
        if a == b:
            raise ROSConfigError(f"extra_allowed_collision_pairs cannot pair {a!r} with itself.")
        if a not in index or b not in index:
            raise ROSConfigError(
                f"unknown extra_allowed_collision_pairs link {a!r}<->{b!r}; "
                f"valid collision links: {valid}"
            )
        lo, hi = sorted((index[a], index[b]))
        pair = (lo, hi)
        if pair in seen:
            continue
        seen.add(pair)
        allowed_pairs.extend([pair[0], pair[1]])

    merged["collision_allowed_pairs"] = allowed_pairs
    return merged


def ee_link_index_from_collision_params(
    params: Mapping[str, object], *, skip_links: Collection[str] = ()
) -> int:
    """Pick the predictive-Cartesian end-effector link.

    The C++ kernel reconstructs where a ``CARTESIAN_DELTA`` chunk's EE deltas
    drive the arm using the geometric Jacobian of one *control* link. For a
    serial manipulator that link is the kinematically **deepest** collision
    link (the wrist/tip the Cartesian command moves), so this returns the
    index with the longest parent chain to the root. The choice only sets the
    Jacobian's control point; the predicted configuration is still checked
    against the *whole* arm's capsules, and the kernel's reactive
    measured-config check is the guaranteed floor, so a mis-identified EE
    link can only weaken the *early-warning* margin, never make the kernel
    unsafe.

    Args:
        params: The dict from ``collision_params_from_description`` (or
            ``lower_collision_params``).
        skip_links: Link names (``collision_link_names``) never picked: a sim scene's
            carriers (``collision_carrier_links``, #773). A carrier is a fixed child one
            level below the link it rides, so on an arm's last link it would win the depth
            contest, and the look-ahead would steer a tote instead of the wrist. Skipping
            it leaves the choice among the robot's own links exactly as without a carrier.

    A link with a mimic joint (``_MIMIC_KIND_CODE``) on its chain is never picked:
    the Jacobian has no column for a mimic joint, and the kernel refuses such an
    EE at configure. A gripper's follower finger hangs one level below its leader,
    so without this it would win the depth contest. Nor is a link with a curved
    (``collision_curve_*``, ``JointSpec.urdf_curve``) joint on its chain: the Jacobian
    takes each column at unit gain, and the kernel refuses that EE too.

    Returns:
        The deepest collision-link index whose chain has no mimic or curved joint, or ``-1``
        when there is no collision model (predictive Cartesian stays disabled —
        reactive check only).
    """
    parent = cast("list[int]", params.get("collision_parent") or [])
    kinds = cast("list[int]", params.get("collision_joint_kind") or [])
    curved = cast("list[int]", params.get("collision_curve_point_first") or [])
    mimic_codes = set(_MIMIC_KIND_CODE.values())
    names = cast("list[str]", params.get("collision_link_names") or [])
    skipped = {i for i, name in enumerate(names) if name in skip_links}
    n = len(parent)
    if n == 0:
        return -1
    best_index = -1
    best_depth = -1
    for i in range(n):
        if i in skipped:
            continue
        depth = 0
        p = parent[i]
        guard = 0
        mimic = (i < len(kinds) and kinds[i] in mimic_codes) or (i < len(curved) and curved[i] >= 0)
        while p is not None and p >= 0 and guard <= n:
            depth += 1
            mimic = (
                mimic
                or (p < len(kinds) and kinds[p] in mimic_codes)
                or (p < len(curved) and curved[p] >= 0)
            )
            p = parent[p]
            guard += 1
        if mimic:
            continue
        if depth > best_depth:
            best_depth = depth
            best_index = i
    return best_index
