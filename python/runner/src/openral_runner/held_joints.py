"""Complete a partial joint row before the safety kernel checks it.

An ADR-0102 row that names only some joints is zero-padded at the others and trusts the HAL
to hold them. A HAL that maps the row onto its joints by position (every real one but the
Unitree) cannot, so it refuses the row. ``HeldJoints`` fills the unnamed joints with
the last position this runner commanded, upstream of ``/openral/candidate_action``: the
kernel checks the row the motors get, and nothing is added after the check. The base joints
are never filled in: a base takes twists, not positions.
"""

from __future__ import annotations

import math
import threading
from collections.abc import Callable, Sequence

import structlog
from openral_core.exceptions import ROSConfigError, ROSPerceptionStale
from openral_core.schemas import Action, ControlMode, JointSpec, JointState, RobotDescription
from openral_core.schemas import JointType as _JointType

__all__ = ["HeldJoints"]

log = structlog.get_logger(__name__)

_JOINT_ROW_MODES = frozenset(
    {
        ControlMode.JOINT_POSITION,
        ControlMode.JOINT_TRAJECTORY,
        ControlMode.JOINT_VELOCITY,
        ControlMode.JOINT_TORQUE,
    }
)
_GRIPPER_MODES = frozenset({ControlMode.GRIPPER_POSITION, ControlMode.GRIPPER_BINARY})
#: Used where the manifest declares no ``safety.starting_pose_tolerance_*`` (rad, m).
_FALLBACK_TOLERANCE = {False: 0.05, True: 0.0025}


class HeldJoints:
    """The last position command of every joint, and the rows completed from it.

    A held value is, in order: the last ``JOINT_POSITION`` command the HAL acknowledged; the
    fresh measured position when there is none (nothing sent yet, or ``forget`` was called).
    The row is refused when neither can be trusted: a stale or missing measurement, a joint
    last driven in another control mode, or a joint resting outside its limits.

    Until a goal commands a joint, the two are compared: one not where it was commanded was moved
    by something else, so it is held where it is measured. A gripper is exempt, because a jaw
    closed on an object never reaches its command, and holding it where it is measured would
    let go.

    Example:
        >>> from openral_core.schemas import Action, ControlMode, JointState, RobotDescription
        >>> desc = RobotDescription.from_yaml("robots/so101_follower/robot.yaml")
        >>> names = [j.name for j in desc.joints]
        >>> held = HeldJoints(desc)
        >>> row = Action(
        ...     control_mode=ControlMode.JOINT_POSITION,
        ...     joint_targets=[[0.1, 0.1, 0.1, 0.1, 0.1, 0.0]],
        ...     joint_names=names[:-1],
        ... )
        >>> measured = JointState(name=names, position=[0.0] * 5 + [0.4], stamp_ns=1)
        >>> full = held.complete(row, lambda: measured)
        >>> full.joint_targets, full.joint_names
        ([[0.1, 0.1, 0.1, 0.1, 0.1, 0.4]], None)
    """

    def __init__(self, description: RobotDescription) -> None:
        """Start with no command known: the first completed row holds measured positions."""
        self._joints: list[JointSpec] = list(description.joints)
        self._names = [j.name for j in self._joints]
        self._base = frozenset(description.base_joints or ())
        self._grippers = frozenset(j.name for j in self._joints if j.role == "gripper")
        safety = description.safety
        declared = {
            False: safety.starting_pose_tolerance_rad,
            True: safety.starting_pose_tolerance_m,
        }
        self._tolerance = {
            j.name: declared[prismatic] or _FALLBACK_TOLERANCE[prismatic]
            for j in self._joints
            for prismatic in [j.joint_type is _JointType.PRISMATIC]
        }
        # A stop is reported on another executor thread than the one that sends.
        self._lock = threading.Lock()
        self._commanded: dict[str, float] = {}
        self._unknown: set[str] = set()  # last driven in a way that names no one position
        self._recheck: set[str] = set()  # not yet commanded by this goal
        self._epoch = 0

    @property
    def epoch(self) -> int:
        """Changes with every ``forget``; pass the value read before a send to ``applied``."""
        with self._lock:
            return self._epoch

    def forget(self, reason: str) -> None:
        """Drop every remembered command: the robot may have moved, or let go, without it.

        For an e-stop, its release, an operator jog (which only starts from a stop) and a HAL
        that went away.
        """
        with self._lock:
            known = len(self._commanded) + len(self._unknown)
            self._commanded.clear()
            self._unknown.clear()
            self._epoch += 1
        if known:
            log.info("held_joints.forgotten", reason=reason)

    def begin_goal(self) -> None:
        """Compare each remembered command with the measured joint until this goal commands it."""
        with self._lock:
            self._recheck = set(self._names) - self._grippers

    def applied(self, tick: Sequence[Action], epoch: int, *, confirmed: bool = True) -> None:
        """Remember ``tick``, every action of one tick the HAL acknowledged.

        ``confirmed=False``: the acknowledgement never came, so whether the joints took the
        tick is unknown. Ignored if ``epoch`` has passed. A joint no action of the tick
        commands keeps what is known of it.
        """
        commands: dict[str, float | None] = {}  # None: driven, but to no one position
        for action in tick:
            commands.update(self._commands(action, grouped=int(action.tick_group_size) > 1))
        with self._lock:
            if epoch != self._epoch:
                return
            self._recheck -= commands.keys()  # this goal has now commanded these itself
            for name, value in commands.items():
                if value is None or not confirmed:
                    self._commanded.pop(name, None)
                    self._unknown.add(name)
                else:
                    self._commanded[name] = value
                    self._unknown.discard(name)

    def _commands(self, action: Action, *, grouped: bool) -> dict[str, float | None]:
        """The position ``action`` leaves each joint at, by name; ``None`` when unknown."""
        if action.control_mode in _GRIPPER_MODES:
            if grouped and action.ee_name in self._names and action.gripper:
                # A slot group is composed with the gripper value as the joint's position.
                return {action.ee_name: float(action.gripper[-1])}
            named = {n for n in self._grippers if n == action.ee_name}
            return dict.fromkeys(named or self._grippers)
        if action.control_mode is ControlMode.BODY_TWIST:
            return dict.fromkeys(self._base)
        rows = action.joint_targets or []
        if (
            action.control_mode is not ControlMode.JOINT_POSITION
            or not rows
            or any(len(row) != len(self._names) for row in rows)
        ):
            return dict.fromkeys(self._names)
        owned = self._names if action.joint_names is None else action.joint_names
        # HALs differ in which row of a chunk they execute: only a joint every row agrees on
        # has a known command.
        return {
            name: float(rows[-1][i]) if len({float(row[i]) for row in rows}) == 1 else None
            for i, name in enumerate(self._names)
            if name in owned
        }

    def complete(self, action: Action, read_state: Callable[[], JointState]) -> Action:
        """``action`` with every joint commanded; unchanged when it already commands them all.

        On a robot with ``base_joints`` the row stays named and leaves the base out.

        A slot of a larger tick (``tick_group_size`` > 1) and a mode without a joint row pass
        through: the HAL composes or refuses those.

        Raises:
            ROSConfigError: The row cannot be completed safely: wrong width, unknown or
                repeated names, a mode other than ``JOINT_POSITION``, or a held joint with
                no position to hold.
            ROSPerceptionStale: ``read_state`` has no fresh measurement of a held joint.
        """
        named = action.joint_names
        if (
            named is None
            or int(action.tick_group_size) > 1
            or action.control_mode not in _JOINT_ROW_MODES
            or (named and set(named) <= self._base)
        ):
            return action
        owned = set(named)
        if not owned or len(owned) != len(named) or not owned <= set(self._names):
            raise ROSConfigError(
                f"HeldJoints: the row names {list(named)}; expected some of {self._names}, "
                "each once."
            )
        unnamed = [n for n in self._names if n not in owned and n not in self._base]
        if not unnamed:
            return action
        if action.control_mode is not ControlMode.JOINT_POSITION:
            raise ROSConfigError(
                f"HeldJoints: a {action.control_mode.value} row leaves {unnamed} unnamed; only a "
                "joint_position row can hold them. Command every joint."
            )
        rows = action.joint_targets or []
        if not rows or any(len(row) != len(self._names) for row in rows):
            raise ROSConfigError(
                f"HeldJoints: a partial row must still be {len(self._names)} wide, one value "
                "per manifest joint (ADR-0102)."
            )
        state = read_state()
        measured = dict(zip(state.name, state.position, strict=False))
        hold = {n: self._hold_value(n, measured) for n in unnamed}
        return action.model_copy(
            update={
                "joint_targets": [
                    [hold.get(n, float(v)) for n, v in zip(self._names, row, strict=True)]
                    for row in rows
                ],
                "joint_names": (
                    [n for n in self._names if n in owned or n in hold] if self._base else None
                ),
            }
        )

    def _hold_value(self, name: str, measured: dict[str, float]) -> float:
        now = measured.get(name)
        if now is None or not math.isfinite(now):
            raise ROSPerceptionStale(
                f"HeldJoints: no measured position for {name!r}, which the row leaves unnamed."
            )
        tolerance = self._tolerance[name]
        with self._lock:
            commanded = self._commanded.get(name)
            unknown = name in self._unknown
            recheck = name in self._recheck
        if recheck:
            unknown = False
            if commanded is not None and abs(commanded - now) > tolerance:
                log.warning(
                    "held_joints.command_outdated", joint=name, commanded=commanded, measured=now
                )
                commanded = None
        if commanded is not None:
            return commanded
        if unknown:
            raise ROSConfigError(
                f"HeldJoints: {name!r} is not named by the row and its last command was not one "
                "joint position, so there is nothing to hold it at. Command every joint."
            )
        limits = self._joints[self._names.index(name)].position_limits
        held = now if limits is None else min(max(now, limits[0]), limits[1])
        if abs(held - now) > tolerance:
            raise ROSConfigError(
                f"HeldJoints: {name!r} rests at {now:g}, outside its limits {limits!r}; the row "
                "does not name it and holding it there would be refused. Command every joint."
            )
        log.info("held_joints.held_at_measured", joint=name, position=held)
        return held
