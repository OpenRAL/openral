"""HAL stub for the panda_mobile mobile-manipulator.

In-process digital-twin HAL for the ``panda_mobile`` embodiment: a Franka
7-DoF arm mounted on a holonomic three-DoF planar base. The real
robosuite/robocasa-backed sim adapter that drives MuJoCo physics lives in
``openral_sim.backends.robocasa``; this module provides the *HAL
Protocol* surface (``connect``/``disconnect``/``read_state``/
``send_action``/``estop``) so the safety supervisor, ``RskillRunnerNode``,
and dashboard can be exercised without a robosuite/MuJoCo install.

Maintains 11-DoF state: base ``base_x``/``base_y`` (m), ``base_yaw`` (rad)
via ``ControlMode.BODY_TWIST`` (six-float
``joint_targets``; only vx/vy/wz honoured, per the planar-base convention
on ``BODY_TWIST``); arm
``panda_joint1..7`` via ``ControlMode.JOINT_POSITION``
(seven floats); gripper (1 DoF) via
``GRIPPER_POSITION``.

Example:
    >>> from openral_hal.panda_mobile import PandaMobileHAL
    >>> hal = PandaMobileHAL()
    >>> hal.connect()
    >>> state = hal.read_state()
    >>> len(state.position)
    11
"""

from __future__ import annotations

import time
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar

from openral_core import BODY_TWIST_DIM, RobotDescription
from openral_core.exceptions import ROSConfigError
from openral_core.schemas import (
    Action,
    ControlMode,
    JointState,
    gripper_command_to_position,
)

# Not PANDA_MOBILE_*: those need a checkout (``__getattr__``), and ``import *`` must not.
__all__ = ["PandaMobileHAL"]


@cache
def _load_panda_mobile_description() -> RobotDescription:
    """Load the canonical ``robots/panda_mobile/robot.yaml``.

    The manifest is the single source of truth and lives in the repository, not in the
    wheel, so it is read on first use: importing this module must work without a checkout.

    Raises:
        ROSConfigError: The YAML is missing (no checkout) or malformed.
    """
    # python/hal/src/openral_hal/panda_mobile.py → repo root.
    parents = Path(__file__).resolve().parents
    yaml_path = parents[min(4, len(parents) - 1)] / "robots" / "panda_mobile" / "robot.yaml"
    if not yaml_path.is_file():
        raise ROSConfigError(
            f"PandaMobileHAL: canonical robot.yaml missing at {yaml_path}. It ships with the "
            "OpenRAL repository, not with the openral-hal wheel: pass `description=` (your own "
            "manifest), or run from a checkout."
        )
    return RobotDescription.from_yaml(str(yaml_path))


if TYPE_CHECKING:
    PANDA_MOBILE_DESCRIPTION: RobotDescription
    PANDA_MOBILE_BASE_JOINT_NAMES: list[str]
    PANDA_MOBILE_JOINT_NAMES: list[str]
else:  # a type checker that sees it accepts any name from this module

    def __getattr__(name: str) -> object:
        """Build the module's manifest-derived constants on first access.

        ``PANDA_MOBILE_DESCRIPTION`` is ``robots/panda_mobile/robot.yaml``;
        ``PANDA_MOBILE_BASE_JOINT_NAMES`` its ``base_joints`` (forward, side, yaw);
        ``PANDA_MOBILE_JOINT_NAMES`` the 11-DoF order: base (3), arm (7), gripper (1).
        """
        if name not in {
            "PANDA_MOBILE_BASE_JOINT_NAMES",
            "PANDA_MOBILE_DESCRIPTION",
            "PANDA_MOBILE_JOINT_NAMES",
        }:
            raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
        description = _load_panda_mobile_description()
        base = list(description.base_joints or [])
        arm = [j.name for j in description.joints if j.role == "arm"]
        # The digital twin tracks the 1-DoF gripper as the trailing qpos slot.
        gripper = next(j.name for j in description.joints if j.role == "gripper")
        globals().update(
            PANDA_MOBILE_DESCRIPTION=description,
            PANDA_MOBILE_BASE_JOINT_NAMES=base,
            PANDA_MOBILE_JOINT_NAMES=[*base, *arm, gripper],
        )
        return globals()[name]


# `BODY_TWIST` is the canonical 6-vec velocity command (linear xyz +
# angular xyz; width ``openral_core.BODY_TWIST_DIM``). The planar base
# only honours indices 0, 1, 5 (vx, vy, wz); other indices must be zero.

# Tolerance for "must be zero" non-planar twist components.
_PLANAR_TWIST_EPS = 1e-9

# Control periods without a BODY_TWIST after which ``base_twist`` reads zero.
# Each command moves the base by exactly one ``dt_s``; nothing moves it between
# commands, so a stream that stopped means a still base.
_TWIST_STALE_PERIODS = 2.0


class PandaMobileHAL:
    """In-process digital-twin HAL for the panda_mobile embodiment.

    Maintains 10-DoF qpos state in memory. Routing per
    ``Action.control_mode``:

    * ``ControlMode.BODY_TWIST`` — Euler-integrates base pose using
      the planar components of the twist (linear x, linear y,
      angular z). Each ``send_action`` call advances by
      ``dt_s`` seconds (default ``0.05`` — 20 Hz nav control rate).
    * ``ControlMode.JOINT_POSITION`` — sets the seven arm joints
      directly when the action carries seven targets; sets all ten
      slots when ten targets are supplied (base position + arm).

    Args:
        initial_pose: Optional override of the start state. Length
            must be either ``3`` (base only) or ``10`` (base + arm).
            Defaults to all-zero.
        dt_s: Integration timestep for body-twist commands. Defaults
            to 0.05 s (20 Hz). The Nav2 controller's default
            ``cmd_vel`` rate.
    """

    #: No motors behind it. A HAL without this is treated as hardware wherever that is
    #: stricter (``HALLifecycleNodeBase``: no start on an unencrypted networked graph).
    simulated: ClassVar[bool] = True

    def __init__(
        self,
        *,
        initial_pose: list[float] | None = None,
        dt_s: float = 0.05,
        description: RobotDescription | None = None,
    ) -> None:
        """Latch initial 10-DoF state. No I/O until ``connect``.

        ``description`` is the loaded manifest (``build_hal`` threads it, so
        ``panda_mobile_vslam`` reports its own sensors); ``None`` falls back
        to ``robots/panda_mobile/robot.yaml``. The joint layout (base from
        ``base_joints``, arm/gripper from joint ``role``) is read from it.
        """
        # `HALLifecycleNodeBase._publish_joint_state` reads
        # `self._hal.description` for OTel span attributes + per-joint
        # limit population.
        self.description: RobotDescription = description or _load_panda_mobile_description()
        base = list(self.description.base_joints or [])
        arm = [j.name for j in self.description.joints if j.role == "arm"]
        gripper = next(j.name for j in self.description.joints if j.role == "gripper")
        # GRIPPER_POSITION arrives in the end effector's command convention (robosuite's
        # +1 closed / -1 open); the slot is the jaw position read_state publishes.
        self._gripper_position = gripper_command_to_position(self.description, gripper)
        self._n_base, self._n_arm = len(base), len(arm)
        self._joint_names: list[str] = [*base, *arm, gripper]
        if initial_pose is None:
            self._qpos: list[float] = [0.0] * len(self._joint_names)
        elif len(initial_pose) == self._n_base:
            self._qpos = [*initial_pose, *([0.0] * self._n_arm)]
        elif len(initial_pose) == len(self._joint_names):
            self._qpos = list(initial_pose)
        else:
            raise ROSConfigError(
                f"PandaMobileHAL.initial_pose must have length 3 (base only) "
                f"or 10 (base+arm); got {len(initial_pose)}."
            )
        self._dt_s = float(dt_s)
        self._connected: bool = False
        self._estop_latched: bool = False
        # Last commanded base body twist (vx, vy, vz, wx, wy, wz) in the
        # base_link frame — published as the /odom twist by the lifecycle
        # node. The base integrates this exactly, so it is the velocity.
        # Zeroed on any non-BODY_TWIST action, and read as zero once no
        # BODY_TWIST arrived for ``_TWIST_STALE_PERIODS`` control periods.
        self._last_twist_ns: int = 0
        self._last_body_twist: tuple[float, float, float, float, float, float] = (
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
        )

    # ── HAL Protocol surface ────────────────────────────────────────────

    def connect(self) -> None:
        """Idempotent — flips the connected flag."""
        self._connected = True

    def disconnect(self) -> None:
        """Idempotent — clears the connected flag."""
        self._connected = False

    def read_state(self) -> JointState:
        """Return a fresh 10-DoF ``JointState`` snapshot."""
        if not self._connected:
            raise ROSConfigError("PandaMobileHAL.read_state called before connect().")

        return JointState(
            name=list(self._joint_names),
            position=list(self._qpos),
            velocity=[0.0] * len(self._joint_names),
            effort=[],  # in-memory kinematic stub: no effort is measured
            stamp_ns=time.time_ns(),
        )

    def send_action(self, action: Action) -> None:
        """Apply the action to the in-memory state. Branches on control_mode.

        Accepts ``JOINT_POSITION``, ``BODY_TWIST``, ``CARTESIAN_DELTA``,
        ``GRIPPER_POSITION``; each reads its payload from the matching
        ``Action`` field (joint_targets, body_twist, cartesian_delta,
        gripper).

        Raises:
            ROSConfigError: If ``control_mode`` is not one of the four, or
                the mode-specific payload field is missing / mis-shaped.
        """
        if not self._connected:
            raise ROSConfigError("PandaMobileHAL.send_action called before connect().")
        if self._estop_latched:
            # CLAUDE.md §1.1 — don't silently honour actions
            # after an estop; the supervisor reset path must clear the
            # latch explicitly.
            return

        mode = action.control_mode
        # Default: base not velocity-commanded. BODY_TWIST overwrites via
        # _apply_body_twist below; every other mode leaves it zeroed so
        # /odom doesn't report a stale base velocity.
        self._last_body_twist = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        if mode is ControlMode.JOINT_POSITION:
            if not action.joint_targets:
                raise ROSConfigError(
                    "PandaMobileHAL.send_action: empty Action.joint_targets for JOINT_POSITION."
                )
            self._apply_joint_position(list(action.joint_targets[0]))
        elif mode is ControlMode.BODY_TWIST:
            if not action.body_twist:
                raise ROSConfigError(
                    "PandaMobileHAL.send_action: empty Action.body_twist for BODY_TWIST."
                )
            self._apply_body_twist(list(action.body_twist[0]))
        elif mode is ControlMode.CARTESIAN_DELTA:
            # No Jacobian here: real motion lives in the sim-attached path
            # (robosuite OSC). This just tracks the delta for dashboard
            # observability / test verification; qpos is unchanged.
            if not action.cartesian_delta:
                raise ROSConfigError("PandaMobileHAL.send_action: empty Action.cartesian_delta.")
            self._apply_cartesian_delta(list(action.cartesian_delta[0]))
        elif mode is ControlMode.GRIPPER_POSITION:
            if not action.gripper:
                raise ROSConfigError(
                    "PandaMobileHAL.send_action: empty Action.gripper for GRIPPER_POSITION."
                )
            self._apply_gripper_position(self._gripper_position(float(action.gripper[0])))
        else:
            raise ROSConfigError(
                f"PandaMobileHAL.send_action: unsupported control_mode "
                f"{mode!r}; expected JOINT_POSITION / BODY_TWIST / "
                f"CARTESIAN_DELTA / GRIPPER_POSITION."
            )

    def estop(self) -> None:
        """Latch the estop flag. Subsequent ``send_action`` calls no-op.

        The latch can only be cleared by calling ``reset_estop``,
        mirroring the supervisor's recovery contract: estops never
        auto-clear.
        """
        self._estop_latched = True

    # ── Convenience APIs ────────────────────────────────────────────────

    def reset_estop(self) -> None:
        """Clear the estop latch. Caller asserts the cause has been resolved."""
        self._estop_latched = False

    @property
    def estop_latched(self) -> bool:
        """``True`` while the estop latch is set."""
        return self._estop_latched

    @property
    def base_pose(self) -> tuple[float, float, float]:
        """Current base ``(x, y, yaw)`` for tests / odom publishers."""
        return (self._qpos[0], self._qpos[1], self._qpos[2])

    @property
    def base_twist(self) -> tuple[float, float, float, float, float, float]:
        """Last commanded base body twist ``(vx, vy, vz, wx, wy, wz)``.

        In the ``base_link`` frame — published as the ``/odom`` twist.
        Zeroed once a non-BODY_TWIST action is sent, and reads zero once no
        BODY_TWIST arrived for ``_TWIST_STALE_PERIODS`` control periods (the
        base only moves on a command, so a stopped stream is a still base).
        """
        stale_ns = _TWIST_STALE_PERIODS * self._dt_s * 1e9
        if time.monotonic_ns() - self._last_twist_ns > stale_ns:
            return (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        return self._last_body_twist

    # ── Internals ───────────────────────────────────────────────────────

    def _apply_body_twist(self, row: list[float]) -> None:
        """Euler-integrate the planar components of a 6-vec twist.

        The body-frame twist `(vx, vy, wz)` rotates into the world
        frame by the current ``base_yaw`` before integration so the
        operator's "forward" stays the robot's forward as it turns.
        """
        if len(row) != BODY_TWIST_DIM:
            raise ROSConfigError(
                f"PandaMobileHAL: BODY_TWIST action expects {BODY_TWIST_DIM} "
                f"floats per row (vx, vy, vz, wx, wy, wz); got {len(row)}."
            )
        # Indices not actuated by a planar holonomic base.
        if any(abs(row[i]) > _PLANAR_TWIST_EPS for i in (2, 3, 4)):
            raise ROSConfigError(
                "PandaMobileHAL: BODY_TWIST row carries non-zero linear-z / "
                "angular-x / angular-y components; the panda_mobile base is "
                "holonomic planar — only vx, vy, wz are actuated."
            )
        vx_body, vy_body, _vz, _wx, _wy, wz = row
        # Latch the commanded twist for the /odom publisher (base_link frame).
        self._last_body_twist = (vx_body, vy_body, 0.0, 0.0, 0.0, wz)
        self._last_twist_ns = time.monotonic_ns()
        import math  # noqa: PLC0415  # reason: stdlib defer

        yaw = self._qpos[2]
        cy, sy = math.cos(yaw), math.sin(yaw)
        # Rotate body-frame velocity into world frame.
        vx_world = cy * vx_body - sy * vy_body
        vy_world = sy * vx_body + cy * vy_body

        self._qpos[0] += vx_world * self._dt_s
        self._qpos[1] += vy_world * self._dt_s
        self._qpos[2] += wz * self._dt_s
        # Wrap yaw to [-π, π] so long sessions don't accumulate drift.
        self._qpos[2] = (self._qpos[2] + math.pi) % (2.0 * math.pi) - math.pi

    def _apply_joint_position(self, row: list[float]) -> None:
        """Set arm (or arm+base, or arm+base+gripper) joints to absolute targets.

        Accepted widths: 7 (arm-only, ``panda_joint1..7``; base + gripper
        hold); 10 (base + arm, for MoveIt trajectory replay; gripper holds);
        11 (base + arm + gripper — canonical width matching
        ``robots/panda_mobile/robot.yaml``).
        """
        n_arm = self._n_arm
        n_base = self._n_base
        n_all = len(self._joint_names)
        if len(row) == n_arm:
            for i, v in enumerate(row):
                self._qpos[n_base + i] = float(v)
        elif len(row) == n_base + n_arm or len(row) == n_all:
            for i, v in enumerate(row):
                self._qpos[i] = float(v)
        else:
            raise ROSConfigError(
                f"PandaMobileHAL: JOINT_POSITION action expects {n_arm} "
                f"(arm-only), {n_base + n_arm} (base+arm), or {n_all} "
                f"(base+arm+gripper) floats per row; got {len(row)}."
            )

    def _apply_cartesian_delta(self, row: list[float]) -> None:
        """Track the OSC delta for dashboard observability.

        The digital-twin HAL has no Jacobian / kinematic chain to
        translate ``[dx, dy, dz, drx, dry, drz]`` into joint motion
        — real motion lives in the sim-attached path
        (``openral_hal.sim_attached.SimAttachedHAL`` →
        robosuite OSC). Here we just stamp the latest commanded
        delta onto ``self._last_cartesian_delta`` so the lifecycle
        node's diagnostics + the dashboard's command-vs-reality
        overlay can read it; ``_qpos`` is unchanged (motion =
        zero in the digital twin).

        Raises:
            ROSConfigError: if ``row`` is not a 6-vec.
        """
        cartesian_dim = 6
        if len(row) != cartesian_dim:
            raise ROSConfigError(
                f"PandaMobileHAL: CARTESIAN_DELTA expects {cartesian_dim} "
                f"floats per row (dx, dy, dz, drx, dry, drz); got {len(row)}."
            )
        self._last_cartesian_delta: tuple[float, ...] = tuple(float(v) for v in row)

    def _apply_gripper_position(self, width: float) -> None:
        """Set the gripper qpos slot to ``width``, a jaw position (the command, mapped).

        The slot lives at ``len(PANDA_MOBILE_JOINT_NAMES) - 1`` —
        index 10 today (3 base + 7 arm + 1 gripper). Mirror the
        joint's declared ``position_limits`` from
        ``robots/panda_mobile/robot.yaml`` (``[0.0, 1.0]``); the
        safety supervisor's per-mode envelope
        already clamps via ``gripper_min`` / ``gripper_max`` when
        configured, so the HAL trusts its input.
        """
        gripper_idx = len(self._joint_names) - 1
        self._qpos[gripper_idx] = float(width)
