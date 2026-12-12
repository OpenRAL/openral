"""The reasoner's MoveIt goal, lowered for the robot at hand (``goal_builder: "moveit"``).

One MoveIt rSkill serves every robot (``rskills/rskill-moveit``). The reasoner says WHAT
it wants in the robot's own terms — a named pose, joint targets, a pose for an end
effector, a direction or point for a camera to look at — and this module turns that into
the block one of the existing goal adapters lowers into MoveGroup constraints, with the
planning group taken from the robot's generated MoveIt model
(``openral_core.moveit_config``): ``openral_home`` for the home pose, the end effector's
name for its arm, the camera's name for the chain that moves it.

Goal keys (``goal_params_json``):

- ``target``: ``"named_pose"`` | ``"joints"`` | ``"pose"`` | ``"look_at"``.
- ``named_pose``: ``"home"`` — the manifest's ``arms_down_pose``.
- ``joints``: ``{joint: value}``: in ``arm``'s group when named, else ``openral_home`` when
  all are home-pose joints, else ``openral_all`` (no base or gripper joints).
- ``pose``: ``{"position": [x, y, z], "orientation_rpy": [r, p, y]`` or
  ``"orientation_xyzw": [...]``, ``"frame_id"``, optional ``"tool_frame"``} for ``arm``'s
  tip link (``end_effector_tip_link``).
- ``look_at``: ``{"target_xyz": [x, y, z]}`` or ``{"direction": [dx, dy, dz]}`` (from the
  camera), optional ``"frame_id"``, for ``camera``.
- ``arrival_tolerance_rad`` (the runner's own moves, not a reasoner-facing setting): how far
  each planned revolute joint may settle from the plan's last waypoint and still count as
  arrived (default 0.05, at most ``MAX_ARRIVAL_TOLERANCE_RAD``). A drive that holds a
  steady-state error under load (an Isaac twin's position gains without gravity
  feed-forward) needs more; the runner passes its own ``starting_pose_tolerance``.
- ``allow_hand_contacts``: ``true`` waives the planning clearance between the hand links and
  what the robot carries (a scene carrier, e.g. a tote it rides) for this one plan: the hand
  is checked against the carrier's exact shapes, so a move that starts with the hand in it
  (a skill stopped mid-pick) can plan out, and never through it. Every other pair keeps the
  model's checks.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, Literal

from openral_core.exceptions import ROSConfigError
from openral_core.moveit_config import (
    MOVEIT_ALL_GROUP,
    MOVEIT_EXACT_SUFFIX,
    MOVEIT_HOME_GROUP,
    all_group_joints,
    end_effector_tip_link,
    home_group_joints,
    moveit_hand_contact_pairs,
)
from openral_core.schemas import CARRIER_JOINT_SUFFIX

if TYPE_CHECKING:
    from openral_core.schemas import RobotDescription

Builder = Literal["joint", "pose", "look_at"]
_XYZ = 3


def _xyz(value: object, what: str) -> list[float]:
    if (
        not isinstance(value, (list, tuple))
        or len(value) != _XYZ
        or not all(isinstance(v, (int, float)) and math.isfinite(v) for v in value)
    ):
        raise ROSConfigError(f"MoveIt goal: {what} must be three finite numbers, got {value!r}")
    return [float(v) for v in value]


def _arm(goal: Mapping[str, Any], desc: RobotDescription) -> str:
    """The end effector the goal names, or the robot's only one."""
    names = [e.name for e in desc.end_effectors]
    arm = goal.get("arm")
    if arm is None:
        if len(names) != 1:
            raise ROSConfigError(
                f"MoveIt goal: robot {desc.name!r} has end effectors {names}; name one as 'arm'"
            )
        return names[0]
    if arm not in names:
        raise ROSConfigError(f"MoveIt goal: arm {arm!r} is not one of {desc.name!r}'s {names}")
    return str(arm)


def _quat_from_rpy(roll: float, pitch: float, yaw: float) -> list[float]:
    cr, sr = math.cos(roll / 2), math.sin(roll / 2)
    cp, sp = math.cos(pitch / 2), math.sin(pitch / 2)
    cy, sy = math.cos(yaw / 2), math.sin(yaw / 2)
    return [
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
        cr * cp * cy + sr * sp * sy,
    ]


def _named_pose(goal: Mapping[str, Any], desc: RobotDescription) -> tuple[str, dict[str, Any]]:
    name = goal.get("named_pose")
    if name != "home":
        raise ROSConfigError(f"MoveIt goal: named_pose {name!r} unknown; known: ['home']")
    joints = home_group_joints(desc)
    if not joints:
        raise ROSConfigError(f"MoveIt goal: robot {desc.name!r} declares no arms_down_pose")
    home = desc.arms_down_pose or {}
    return MOVEIT_HOME_GROUP, {
        "joint": {"joint_names": joints, "positions": [float(home[j]) for j in joints]}
    }


def _joints(goal: Mapping[str, Any], desc: RobotDescription) -> tuple[str, dict[str, Any]]:
    targets = goal.get("joints")
    if not isinstance(targets, Mapping) or not targets:
        raise ROSConfigError("MoveIt goal: 'joints' must map joint names to targets")
    unknown = sorted(set(targets) - {j.name for j in desc.joints})
    if unknown:
        raise ROSConfigError(f"MoveIt goal: {desc.name!r} has no joints {unknown}")
    home_joints = set(home_group_joints(desc))
    if "arm" in goal:
        group = _arm(goal, desc)
    elif home_joints and set(targets) <= home_joints:
        group = MOVEIT_HOME_GROUP
    elif set(targets) <= set(all_group_joints(desc)):
        group = MOVEIT_ALL_GROUP
    else:
        fixed = sorted(set(targets) - set(all_group_joints(desc)))
        raise ROSConfigError(
            f"MoveIt goal: joints {fixed} are base or gripper joints, which MoveIt does not plan"
        )
    return group, {
        "joint": {"joint_names": list(targets), "positions": [float(v) for v in targets.values()]}
    }


def _pose(goal: Mapping[str, Any], desc: RobotDescription) -> tuple[str, dict[str, Any]]:
    pose = goal.get("pose")
    if not isinstance(pose, Mapping):
        raise ROSConfigError("MoveIt goal: 'pose' must be an object")
    group = _arm(goal, desc)
    if "orientation_xyzw" in pose:
        orientation = [float(v) for v in pose["orientation_xyzw"]]
    else:
        orientation = _quat_from_rpy(*_xyz(pose.get("orientation_rpy", [0, 0, 0]), "rpy"))
    block: dict[str, Any] = {
        "position": _xyz(pose.get("position"), "pose.position"),
        "orientation": orientation,
        "quaternion_order": "xyzw",
        "link_name": end_effector_tip_link(desc, group),
        "frame_id": str(pose.get("frame_id", desc.base_frame)),
    }
    block.update(
        {
            k: pose[k]
            for k in ("tool_frame", "position_tolerance_m", "orientation_tolerance_rad")
            if k in pose
        }
    )
    return group, {"pose": block}


def _look_at(goal: Mapping[str, Any], desc: RobotDescription) -> tuple[str, dict[str, Any]]:
    camera = goal.get("camera")
    cameras = [s.name for s in desc.sensors]
    if camera not in cameras:
        raise ROSConfigError(
            f"MoveIt goal: look_at needs 'camera', one of {desc.name!r}'s {cameras}"
        )
    look = goal.get("look_at")
    if not isinstance(look, Mapping):
        raise ROSConfigError("MoveIt goal: 'look_at' must be an object")
    block: dict[str, Any] = {
        "camera": camera,
        "frame_id": str(look.get("frame_id", desc.base_frame)),
    }
    if "direction" in look:
        block["direction"] = _xyz(look["direction"], "look_at.direction")
    else:
        block["target_xyz"] = _xyz(look.get("target_xyz"), "look_at.target_xyz")
    return str(camera), {"look_at": block}


def hand_contact_scene_diff(desc: RobotDescription) -> dict[str, Any]:
    """A ``PlanningScene`` diff that waives the planning clearance between hand and carrier.

    The hand links are checked against each scene carrier's exact shapes (its
    ``MOVEIT_EXACT_SUFFIX`` twin) instead of its grown ones: the plan may start inside the
    clearance (a skill stopped mid-pick, the hand in the tote) but never goes through the
    carrier, which the kernel would refuse. MoveIt replaces the scene's whole matrix with a
    diff's, so this carries the model's own pairs (``allowed_collision_pairs``) too, and
    every carrier's twin keeps its SRDF default (allowed against all but the hand links,
    a hand the carrier is declared rigid with included).

    Example:
        >>> from types import SimpleNamespace as NS
        >>> desc = NS(
        ...     fixed_attachments=[NS(name="Tote_carrier_joint", child_link="Tote")],
        ...     allowed_collision_pairs=[("Tote", "lift")],
        ...     hand_links=lambda: ("finger",),
        ... )
        >>> acm = hand_contact_scene_diff(desc)["allowed_collision_matrix"]
        >>> acm["entry_names"], acm["default_entry_names"]
        (['Tote', 'Tote_exact', 'finger', 'lift'], ['Tote_exact'])
        >>> [e["enabled"] for e in acm["entry_values"]][:2]
        [[False, True, True, True], [True, False, False, True]]
    """
    # ponytail: manifest link names; a robot whose manifest aliases a URDF link
    # (model_link) gets that pair checked, i.e. stricter, until the runner passes the URDF.
    contact = moveit_hand_contact_pairs(desc)
    rigid = {frozenset(p) for p in desc.allowed_collision_pairs}
    pairs = [*desc.allowed_collision_pairs, *contact]
    carriers = {
        f.child_link
        for f in getattr(desc, "fixed_attachments", ())
        if f.name.endswith(CARRIER_JOINT_SUFFIX)
    }
    twins = sorted(c + MOVEIT_EXACT_SUFFIX for c in carriers)
    names = sorted({link for pair in pairs for link in pair} | set(twins))
    index = {n: i for i, n in enumerate(names)}
    matrix = [[False] * len(names) for _ in names]
    for a, b in pairs:
        matrix[index[a]][index[b]] = matrix[index[b]][index[a]] = a != b
    # A hand the scene mounts the carrier on (an allowed pair) stays allowed on the twin.
    checked = {(c + MOVEIT_EXACT_SUFFIX, h) for c, h in contact if frozenset((c, h)) not in rigid}
    for twin in twins:  # allowed against everything but the hand links
        for other in names:
            allowed = other != twin and (twin, other) not in checked
            matrix[index[twin]][index[other]] = matrix[index[other]][index[twin]] = allowed
    return {
        "is_diff": True,
        "allowed_collision_matrix": {
            "entry_names": names,
            "entry_values": [{"enabled": row} for row in matrix],
            "default_entry_names": twins,
            "default_entry_values": [True] * len(twins),
        },
    }


_LOWER = {
    "named_pose": ("joint", _named_pose),
    "joints": ("joint", _joints),
    "pose": ("pose", _pose),
    "look_at": ("look_at", _look_at),
}


def lower_moveit_goal(
    goal: Mapping[str, Any], desc: RobotDescription
) -> tuple[Builder, dict[str, Any]]:
    """The adapter and its goal for a reasoner-level MoveIt goal on robot ``desc``.

    Returns:
        ``(builder, goal)``: ``builder`` picks the adapter (``joint`` / ``pose`` /
        ``look_at``); ``goal`` carries its block and ``request.group_name``, merged over
        the manifest's request defaults by the adapter. Keys other than the goal keys
        (``request``, ``planning_options``, ``arrival_tolerance_rad``) pass through;
        ``allow_hand_contacts`` adds ``planning_options.planning_scene_diff``
        (``hand_contact_scene_diff``).

    Raises:
        ROSConfigError: A goal that is not an object, an unknown target, a missing or
            malformed field, an arm or camera the robot does not have, a named pose it does
            not declare.

    Example:
        >>> from types import SimpleNamespace as NS
        >>> desc = NS(
        ...     name="r",
        ...     arms_down_pose={"j1": 0.5, "jaw": 0.0},
        ...     joints=[NS(name="j1", role="arm"), NS(name="jaw", role="gripper")],
        ...     end_effectors=[NS(name="hand", parent_link="link7")],
        ...     sensors=[],
        ...     base_frame="base",
        ... )
        >>> builder, g = lower_moveit_goal({"target": "named_pose", "named_pose": "home"}, desc)
        >>> builder, g["joint"], g["request"]
        ('joint', {'joint_names': ['j1'], 'positions': [0.5]}, {'group_name': 'openral_home'})
        >>> builder, g = lower_moveit_goal(
        ...     {"target": "pose", "pose": {"position": [0.4, 0, 0.3], "frame_id": "base"}}, desc
        ... )
        >>> builder, g["pose"]["link_name"], g["request"]["group_name"]
        ('pose', 'link7', 'hand')
    """
    if not isinstance(goal, Mapping):
        raise ROSConfigError(f"MoveIt goal must be a JSON object, got {type(goal).__name__}")
    target = goal.get("target")
    if target not in _LOWER:
        raise ROSConfigError(f"MoveIt goal: 'target' must be one of {list(_LOWER)}, got {target!r}")
    builder, lower = _LOWER[target]
    group, out = lower(goal, desc)
    if "planning_options" in goal:
        out["planning_options"] = goal["planning_options"]
    if goal.get("allow_hand_contacts") is True:
        options = dict(out.get("planning_options") or {})
        caller = dict(options.get("planning_scene_diff") or {})
        if "allowed_collision_matrix" in caller:
            raise ROSConfigError(
                "MoveIt goal: allow_hand_contacts sets the planning scene's allowed collision "
                "matrix; it cannot combine with a caller's planning_scene_diff matrix"
            )
        # The caller's diff (its world objects) is kept; the matrix is added to it.
        options["planning_scene_diff"] = {**caller, **hand_contact_scene_diff(desc)}
        out["planning_options"] = options
    if "arrival_tolerance_rad" in goal:
        out["arrival_tolerance_rad"] = goal["arrival_tolerance_rad"]
    out["request"] = {**dict(goal.get("request") or {}), "group_name": group}
    return builder, out  # type: ignore[return-value]  # reason: _LOWER's builder strings are Builder literals
