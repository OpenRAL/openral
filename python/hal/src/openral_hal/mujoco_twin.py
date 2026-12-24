"""MujocoTwinRollout — the bare MuJoCo twin's physics behind the sim HAL shell.

The one MuJoCo driver of the twin hierarchy: it loads the robot's MJCF (camera rig
spliced, keyframe, gravity, ctrl seeded from qpos), resolves the time base (one
action is one control period of ``description.control_rate_hz``), composes and
validates the commands it is given, writes arm and gripper targets into ``ctrl``,
drives the base, and owns the ONE stepping loop (``advance``: the per-step hook,
then ``mj_step``) every action and idle slice runs through. It reads the joint state
in the manifest's public units and renders the manifest's RGB cameras on demand.

``MujocoArmHAL`` is a ``SimAttachedHAL`` whose env is one of these, so the twin and
every scene-attached backend share one HAL shell, which drives it through the env
hooks it reads: ``step_action_group`` (every command: a slot group, or one ungrouped
action as a group of one — ``steps_every_command_as_group``), ``idle_step``,
``read_joint_state``, ``read_images``, ``mujoco_handles``, ``sim_time_ns`` and
``sim_dt_per_tick_s``. A robot whose twin behaves differently is a subclass
overriding the per-robot hooks (``_per_step``, ``_apply_targets``, ``_drive_base``,
``_on_load``, ``_on_idle``, ``_compose``), chosen by its HAL subclass; the building
blocks for the humanoids live here (``_GlideTwin``: the ADR-0087 pinned glide base;
``_SoftwarePDTwin``: a position loop over torque actuators; ``_FreeBaseTwin``: a base
pose read off the free joint; ``_S0PolicyTwin``: floor, held velocity command and fall
guard of a free base a sim-only S0 policy balances; ``_PlanarBaseTwin``: a kinematic
wheeled base on MJCF planar joints). The rollout never holds a reference to its HAL.

Only ``mujoco`` is needed (imported lazily, on ``load``): ``openral_sim`` is never
imported here, so a bare twin runs on a host without it.
"""

from __future__ import annotations

import contextlib
import math
import os
import tempfile
import threading
import time
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, ClassVar, NotRequired, Required, TypedDict, Unpack

import numpy as np
import structlog
from numpy.typing import NDArray
from openral_core.exceptions import ROSConfigError, ROSSafetyViolation
from openral_core.schemas import (
    Action,
    ControlMode,
    GripperReadMode,
    GripperWriteMode,
    JointState,
    RobotDescription,
    SensorSpec,
    SimGripperDescription,
)
from openral_core.time_base import TIME_BASE_TOL, physics_steps_per_tick
from pydantic import BaseModel, ConfigDict, Field

from openral_hal._base import (
    require_connected,
    require_control_mode,
    require_supported_control_mode,
    validate_action_dims,
)
from openral_hal._floating_base import (
    BasePin,
    capture_base_pin,
    integrate_planar_twist,
    validate_planar_body_twist,
    write_base_pin,
)
from openral_hal._gl_context import keep_gl_context
from openral_hal._slot_group import compose_slot_group_action

if TYPE_CHECKING:
    import mujoco

__all__ = ["MujocoTwinRollout", "TwinKwargs", "TwinStepResult", "joint_actuator_effort"]

# Upper bound on how much sim time one idle tick may advance, in physics
# steps. Guards the wall-time catch-up in ``idle_step``: if the executor stalls
# (a long render, a GC pause) the next tick must not fast-forward the world by seconds.
_IDLE_STEP_CAP = 200

# The twin's log lines keep the logger they were always emitted under.
log = structlog.get_logger("openral_hal._mujoco_arm")


def joint_actuator_effort(data: Any, dof: int) -> float:  # noqa: ANN401  # reason: mujoco.MjData
    """The sim's ``/joint_states.effort`` for one joint: MuJoCo ``qfrc_actuator`` at its DOF.

    The generalized actuator force on the joint (gear and transmission applied, every
    actuator on the DOF summed), gravity load included — what a current-sensing drive
    reports. The one definition every MuJoCo-backed HAL publishes (#373).
    """
    return float(data.qfrc_actuator[dof])


def _gripper_command_to_raw(gripper: SimGripperDescription, command: float) -> float:
    """Map the public gripper command to the actuator's native range."""
    if gripper.write_mode is GripperWriteMode.PASSTHROUGH:
        return command
    low, high = gripper.ctrl_range
    return low + max(0.0, min(1.0, command)) * (high - low)


class TwinKwargs(TypedDict, total=False):
    """``MujocoTwinRollout``'s keyword arguments: the one typed shape of the twin's wiring.

    ``MujocoArmHAL.__init__`` takes them, ``MujocoArmHAL._sim_kwargs_for`` builds them
    from ``description.sim`` and a robot's rollout subclass forwards them.
    """

    mjcf_path: Required[str]
    joint_qpos_addr: Required[dict[str, int]]
    actuator_index: Required[dict[str, int]]
    joint_qvel_addr: NotRequired[dict[str, int] | None]
    grippers: NotRequired[Sequence[SimGripperDescription]]
    keyframe_index: NotRequired[int | None]
    seed_ctrl_from_qpos: NotRequired[bool]
    settle_steps: NotRequired[int | None]
    gravity_enabled: NotRequired[bool]
    backend: NotRequired[str]
    staleness_limit_s: NotRequired[float]
    body_twist_dt_s: NotRequired[float | None]


class TwinStepResult(BaseModel):
    """One twin transition, as ``SimAttachedHAL`` reads it (frozen).

    ``info["applied_action"]`` is the command the step applied (``step_action_group``):
    the composed full-dof action for a slot group, the action itself otherwise. No
    ``observation``: the twin renders lazily (``read_images``) and reads its state live
    (``read_joint_state``), so nothing is cached per step.
    """

    model_config = ConfigDict(frozen=True)

    info: dict[str, Any] = Field(default_factory=dict)


class MujocoTwinRollout:
    """A robot's own MJCF as a ``SimRollout``: the physics of ``MujocoArmHAL``.

    Args:
        description: Normative ``RobotDescription``; ``description.joints`` is the
            order of every target row and joint-state vector.
        mjcf_path: Filesystem path to the MJCF XML.
        joint_qpos_addr: ``joint_name -> qpos index``.
        actuator_index: ``joint_name -> ctrl column``.
        joint_qvel_addr: ``joint_name -> qvel index``; defaults to ``joint_qpos_addr``.
        grippers: ``SimGripperDescription`` entries, each on a ``description.joints`` joint
            or (``end_effector``) on a manifest end effector with no joint, commanded by
            ``GRIPPER_POSITION`` (``_split_end_effector_grippers``).
        keyframe_index: Keyframe ``load`` resets the data to, when set.
        seed_ctrl_from_qpos: Seed each position actuator's ctrl from its joint's qpos.
        settle_steps: Pinned physics steps per ``step``; ``None`` derives one control
            period at ``load`` (``_resolve_time_base``).
        gravity_enabled: ``False`` zeroes gravity at ``load``.
        backend: The HAL class name its messages and time-base log lines carry.
        staleness_limit_s: Gap (seconds) since the twin last stepped or was read above
            which ``read_joint_state`` logs a one-shot starvation WARNING.
        body_twist_dt_s: Seconds one ``BODY_TWIST`` command integrates a base by.
            ``None`` (default) is the twin's control period (``sim_dt_per_tick_s``, or
            ``settle_steps`` physics steps while wall-paced), resolved at ``load``; an
            explicit value that disagrees with a timing-faithful period is refused
            there. Only a twin with a base reads it.

    Raises:
        ROSConfigError: ``description.joints`` is empty, the robot name is not a file
            name, or ``grippers`` repeats a joint or names one outside the manifest.
    """

    #: The clock id the shell's ``clock_authority`` reports for this env.
    clock_id = "mujoco"
    #: The shell hands every command to ``step_action_group``, an ungrouped action as a
    #: group of one (``SimAttachedHAL``'s explicit route for this env; see ``SimRollout``).
    steps_every_command_as_group: ClassVar[bool] = True

    def __init__(self, description: RobotDescription, **kwargs: Unpack[TwinKwargs]) -> None:
        """Bind the configuration; the MJCF is not loaded until ``load``."""
        mjcf_path = kwargs["mjcf_path"]
        joint_qpos_addr = kwargs["joint_qpos_addr"]
        joint_qvel_addr = kwargs.get("joint_qvel_addr")
        grippers = kwargs.get("grippers", ())
        settle_steps = kwargs.get("settle_steps")
        backend = kwargs.get("backend", "MujocoArmHAL")
        if not description.joints:
            raise ROSConfigError(
                f"RobotDescription '{description.name}' has no joints; cannot initialise {backend}."
            )
        # load() writes ``<name>_camrig_*.xml`` beside the source MJCF; a
        # separator in the name would pick a different directory for that write.
        if os.path.basename(description.name) != description.name or (
            os.altsep and os.altsep in description.name
        ):
            raise ROSConfigError(
                f"RobotDescription name {description.name!r} contains a path separator; "
                f"{backend} uses it as a file name."
            )
        self.description = description
        self.mjcf_path = mjcf_path
        self.joint_qpos_addr = dict(joint_qpos_addr)
        self.joint_qvel_addr = (
            dict(joint_qvel_addr) if joint_qvel_addr is not None else dict(joint_qpos_addr)
        )
        self.actuator_index = dict(kwargs["actuator_index"])
        self.grippers_by_joint: dict[str, SimGripperDescription] = {
            g.joint: g for g in grippers if g.joint is not None
        }
        # Grippers with no manifest joint, by end-effector name: commanded only by
        # GRIPPER_POSITION, read only through ``end_effector_gripper_positions``.
        self.grippers_by_end_effector: dict[str, SimGripperDescription] = {
            g.end_effector: g for g in grippers if g.end_effector is not None
        }
        if len(self.grippers_by_joint) + len(self.grippers_by_end_effector) != len(list(grippers)):
            duplicates = [g.joint or g.end_effector for g in grippers]
            raise ROSConfigError(f"grippers contains duplicate joint names: {duplicates}")
        for ee_name in self.grippers_by_end_effector:
            self._require_open_unit(ee_name)
        joint_name_set = {j.name for j in description.joints}
        for g_joint in self.grippers_by_joint:
            if g_joint not in joint_name_set:
                raise ROSConfigError(
                    f"grippers[].joint={g_joint!r} is not present in "
                    f"description.joints (have: {sorted(joint_name_set)})"
                )
        self.joint_names: list[str] = [j.name for j in description.joints]
        self.keyframe_index = kwargs.get("keyframe_index")
        self.seed_ctrl_from_qpos = kwargs.get("seed_ctrl_from_qpos", False)
        self.settle_steps_pinned = settle_steps
        # Resolved at ``load`` (``_resolve_time_base``); the pinned count or the
        # legacy single step until then.
        self.settle_steps: int = 1 if settle_steps is None else int(settle_steps)
        # Sim seconds one ``step`` advances once held to the control rate;
        # ``None`` while pinned / rate-less (not timing-faithful).
        self.sim_dt_per_tick_s: float | None = None
        # The explicit twist interval, and the one resolved at ``load`` (the period).
        self.body_twist_dt_s_pinned = kwargs.get("body_twist_dt_s")
        self.body_twist_dt_s: float | None = None
        self.gravity_enabled = kwargs.get("gravity_enabled", True)
        self.backend = backend
        # Joints a command may leave uncommanded: they keep their current ctrl
        # target (``compose_slot_group(hold=...)``). Empty = every joint must be
        # commanded. The OpenAMRobot twin lists its base and lift.
        self.hold_if_uncommanded: frozenset[str] = frozenset()
        self.staleness_limit_s = kwargs.get("staleness_limit_s", 0.5)
        # Monotonic time the twin last stepped, loaded, snapped or was read; a read
        # long after it means the HAL's publish loop was starved (``read_joint_state``).
        self.last_state_time: float = 0.0
        # One-shot guard so a sustained executor stall logs a single starvation
        # WARNING instead of one per tick.
        self._starvation_warned = False
        self.model: mujoco.MjModel | None = None
        self.data: mujoco.MjData | None = None
        # Lazily-created offscreen renderers keyed by (height, width): every camera
        # renders at ITS OWN declared intrinsics, not a shared max. A context is
        # current in one thread at a time: ``read_images`` gives it up when it is done.
        self.renderers: dict[tuple[int, int], Any] = {}  # (h, w) -> mujoco.Renderer
        # Serialises a render (the bridge's camera timer) against the renderers'
        # teardown (``close``, from a lifecycle transition on another thread):
        # closing a GL context mid ``render()`` is a use-after-free.
        self.render_lock = threading.RLock()
        self._render_failed: bool = False
        self._mjcf_cameras: set[str] = set()
        self._render_missing_warned: set[str] = set()
        self._camera_fallback_warned: set[str] = set()  # sensor names

    # ── SimRollout face ─────────────────────────────────────────────────────

    @property
    def action_dim(self) -> int:
        """Width of a ``step`` row: one target per ``description.joints`` joint."""
        return len(self.joint_names)

    def load(self) -> None:
        """Load the MJCF into a fresh ``MjData`` and resolve the time base.

        Raises:
            ROSConfigError: ``mujoco`` is not installed, the MJCF cannot be read or
                loaded, or ``keyframe_index`` is out of range.
        """
        try:
            import mujoco as mj  # reason: optional sim-only dep
        except ModuleNotFoundError as exc:
            raise ROSConfigError(
                "mujoco is not installed. Install the sim extras with: "
                "just sync --all-packages --group sim"
            ) from exc

        model = self._load_model(mj)

        if not self.gravity_enabled:
            model.opt.gravity[:] = 0.0
        data = mj.MjData(model)
        if self.keyframe_index is not None:
            if not 0 <= self.keyframe_index < model.nkey:
                raise ROSConfigError(
                    f"keyframe_index={self.keyframe_index} but the MJCF has "
                    f"only {model.nkey} keyframes ({self.mjcf_path})"
                )
            mj.mj_resetDataKeyframe(model, data, self.keyframe_index)
        self._check_gripper_actuators(int(model.nu))
        mj.mj_forward(model, data)
        # Nothing is assigned before the MJCF has loaded: a refused load leaves the
        # rollout closed (no clock, no handles, no renders), and so does a refused
        # time base or robot setup below.
        self.model, self.data = model, data
        try:
            if self.seed_ctrl_from_qpos:
                self._hold_qpos_in_ctrl(self.joint_names)
            self._resolve_time_base()
            self._resolve_twist_interval()
            self._on_load()
        except BaseException:
            self.close()
            raise
        self.last_state_time = time.monotonic()
        log.info(
            "hal.connect",
            robot=self.description.name,
            mjcf=self.mjcf_path,
            n_joints=len(self.joint_names),
        )

    def _load_model(self, mj: Any) -> mujoco.MjModel:  # noqa: ANN401  # reason: the mujoco module
        """The ``MjModel`` ``load`` runs on: the MJCF with the manifest's cameras rigged in.

        Raises:
            ROSConfigError: The MJCF cannot be read or loaded.
        """
        # Generic camera rig: splice the manifest's declared RGB cameras into the
        # MJCF when they are absent (a bare-arm twin ships none). Idempotent: an
        # MJCF that already has them loads from the original path unchanged.
        mjcf_path = self.mjcf_path
        rig_path: str | None = None
        fd = -1
        try:
            from openral_hal._camera_rig import rig_cameras_into_mjcf

            with open(self.mjcf_path) as fh:
                rigged_xml, changed = rig_cameras_into_mjcf(
                    fh.read(), list(self.description.sensors)
                )
            if changed:
                # Next to the source MJCF so its relative meshdir resolves, and a file
                # of this load's own: two twins of one MJCF may rig different cameras.
                fd, rig_path = tempfile.mkstemp(
                    prefix=f"{self.description.name}_camrig_",
                    suffix=".xml",
                    dir=os.path.dirname(self.mjcf_path),
                )
                mjcf_path = rig_path
        except OSError as exc:
            raise ROSConfigError(f"Could not read MJCF '{self.mjcf_path}': {exc}") from exc

        try:
            if rig_path is not None:  # written inside the cleanup scope
                with os.fdopen(fd, "w") as fh:
                    fh.write(rigged_xml)
            return mj.MjModel.from_xml_path(mjcf_path)
        except (OSError, ValueError) as exc:
            raise ROSConfigError(f"Could not load MJCF '{mjcf_path}': {exc}") from exc
        finally:
            if rig_path is not None:
                with contextlib.suppress(OSError):  # reason: a leftover file is harmless
                    os.unlink(rig_path)

    def reset(self, seed: int | None = None) -> dict[str, Any]:
        """Put the twin into its initial state: ``load`` it, or reset a loaded one in place.

        In place (``reset_episode``) keeps the ``MjModel``: the sensor bridge, the
        renderers and the attachment evidence tracker hold it, so only ``MjData`` is
        reset (to the keyframe when set), ``ctrl`` re-seeded and ``_on_load`` re-run, as
        ``load`` does. Deterministic: ``seed`` is unused.

        Raises:
            ROSConfigError: See ``load``.
        """
        del seed
        if self.model is None or self.data is None:
            self.load()
            return {}
        import mujoco as mj  # reason: optional sim-only dep; loaded already

        if self.keyframe_index is not None:
            mj.mj_resetDataKeyframe(self.model, self.data, self.keyframe_index)
        else:
            mj.mj_resetData(self.model, self.data)
        mj.mj_forward(self.model, self.data)
        if self.seed_ctrl_from_qpos:
            self._hold_qpos_in_ctrl(self.joint_names)
        self._on_load()
        self.last_state_time = time.monotonic()
        return {}

    def step(self, action: Sequence[float]) -> TwinStepResult:
        """The plain ``SimRollout`` face: a full-dof target row as one ungrouped command.

        Delegates to ``step_action_group`` (a ``JOINT_POSITION`` action of the row), so
        there is one command path; the shell never calls it.

        Args:
            action: Full-dof targets in ``description.joints`` order, public units.
        """
        return self.step_action_group(
            [
                Action(
                    control_mode=ControlMode.JOINT_POSITION,
                    horizon=1,
                    joint_targets=[[float(v) for v in action]],
                )
            ]
        )

    def step_action_group(self, actions: list[Action]) -> TwinStepResult:
        """Apply one command for one control period: a slot group, or one ungrouped action.

        Directly written gripper slots (``GRIPPER_POSITION`` on an end-effector gripper,
        or a lone one on a joint gripper) are split off first
        (``_split_end_effector_grippers``); ``_compose``
        validates the rest and turns it into a full-dof target row and/or a planar twist;
        the row goes into ``ctrl`` (``_apply_targets``), the twist drives the base
        (``_drive_base``), the gripper slots into their actuators, and ONE ``advance``
        runs the period, so a tick that carries joint and twist slots moves both inside
        the same control period.

        Raises:
            ROSConfigError: An unsupported control mode, a malformed or unplaceable
                command (``_compose``).
        """
        ee_targets, actions = self._split_end_effector_grippers(actions)
        targets: list[float] | None = None
        twist: tuple[float, float, float] | None = None
        if actions or not ee_targets:
            targets, twist, applied = self._compose(actions)
        else:
            applied = ee_targets[0][2]
        assert self.model is not None and self.data is not None
        self._command(targets, twist)
        for gripper, command, _action in ee_targets:  # validated, written after any refusal
            self._write_gripper_ctrl(gripper, command)
        applied = self._record_applied(applied, twist)
        self.advance(self._action_steps(twist))
        return TwinStepResult(info={"applied_action": applied})

    def _record_applied(self, applied: Action, twist: tuple[float, float, float] | None) -> Action:
        """What the command applied, once written; the composed record by default."""
        del twist
        return applied

    def advance(self, steps: int) -> None:
        """The one stepping loop: ``steps`` times the per-step hook, then ``mj_step``.

        Every action and idle slice of the twin hierarchy steps physics here.
        """
        import mujoco as mj  # reason: optional sim-only dep

        model, data = self.model, self.data
        assert model is not None and data is not None
        for _ in range(steps):
            self._per_step()
            mj.mj_step(model, data)
        # A long settle is not a starved publish loop.
        self.last_state_time = time.monotonic()

    def close(self) -> None:
        """Close the renderers and release the model and data. Idempotent."""
        with self.render_lock:
            for renderer in self.renderers.values():
                try:
                    renderer.close()
                except (
                    Exception
                ) as exc:  # reason: a GL teardown failure must not keep the model alive
                    log.warning(
                        "hal.renderer_close_failed", robot=self.description.name, error=str(exc)
                    )
            self.renderers.clear()
            # The failure latch and camera lookups belong to this load's model.
            self._render_failed = False
            self._mjcf_cameras = set()
            self._render_missing_warned = set()
            self._camera_fallback_warned = set()
            self.model = None
            self.data = None

    # ── SimAttachedHAL env hooks ─────────────────────────────────────────────

    def mujoco_handles(self) -> tuple[Any, Any] | None:
        """The live ``(model, data)``, or ``None`` before ``load`` / after ``close``."""
        if self.model is None or self.data is None:
            return None
        return self.model, self.data

    @property
    def physics_dt_s(self) -> float | None:
        """The physics timestep, ``None`` before ``load`` / after ``close``.

        The shell's ``clock_authority`` reports it while the twin is wall-paced (no
        ``sim_dt_per_tick_s``).
        """
        return None if self.model is None else float(self.model.opt.timestep)

    @property
    def time_base_fields(self) -> dict[str, str | float | int]:
        """The shell's ``sim.time_base`` fields: the HAL class (``backend``) and physics.

        Empty until the time base is held to the rate (``sim_dt_per_tick_s``).
        """
        if self.model is None or self.sim_dt_per_tick_s is None:
            return {}
        return {
            "backend": self.backend,
            "physics_dt_s": round(float(self.model.opt.timestep), 9),
            "physics_steps": self.settle_steps,
        }

    def sim_time_ns(self) -> int | None:
        """``MjData.time`` in ns, or ``None`` before ``load`` / after ``close``."""
        if self.data is None:
            return None
        return round(float(self.data.time) * 1_000_000_000)

    def idle_step(self, wall_dt_s: float | None = None) -> bool:
        """Advance a wall-time slice of sim time holding the last command.

        ``ctrl`` already holds the last commanded / seeded pose, so this HOLD slice
        does not move the arm; the per-step hook keeps running (a PD loop tracks its
        last targets, a pinned base stays pinned), after ``_on_idle``. One ``mj_step``
        per idle tick would make sim time crawl at ``timestep * tick_rate`` and starve
        every sim-clock timer; stepping the tick's worth keeps the clocks in step,
        capped at ``_IDLE_STEP_CAP`` steps so a stall cannot fast-forward the world.

        Args:
            wall_dt_s: Wall seconds the tick represents; ``None`` is one step.

        Returns:
            ``True`` if the sim advanced, ``False`` before ``load`` / after ``close``.
        """
        if self.data is None or self.model is None:
            return False
        steps = 1
        if wall_dt_s is not None and wall_dt_s > 0:
            timestep = float(self.model.opt.timestep)
            if timestep > 0:
                steps = max(1, min(_IDLE_STEP_CAP, round(wall_dt_s / timestep)))
        self._on_idle()
        self.advance(steps)
        return True

    def read_joint_state(self) -> JointState:
        """The live joint state in ``description.joints`` order.

        Grippers report their public position (``read_mode``); a PASSTHROUGH
        gripper's qvel is meaningful, a normalised one reports 0. Efforts are
        ``joint_actuator_effort`` at each joint's DOF.

        The read is the live in-process ``MjData`` — always the *current* simulator
        state — so a large gap since the twin last stepped or was read is never bad
        data: it means the HAL's publish loop was starved (a slow camera render
        hogging the single-threaded executor). That is a one-shot WARNING
        (``hal.read_state.starved``), re-armed by a healthy read, never a latched
        ``ROSPerceptionStale`` (which bricked the HAL on one transient stall).
        """
        data = self.data
        assert data is not None
        age = time.monotonic() - self.last_state_time
        if age > self.staleness_limit_s:
            if not self._starvation_warned:
                self._starvation_warned = True
                log.warning(
                    "hal.read_state.starved",
                    robot=self.description.name,
                    age_s=round(age, 3),
                    limit_s=self.staleness_limit_s,
                    note=(
                        "publish loop starved > staleness_limit_s (likely the "
                        "single-threaded executor blocked on rendering); serving "
                        "live MjData and refreshing the clock — not latching stale"
                    ),
                )
        else:
            self._starvation_warned = False
        self.last_state_time = time.monotonic()
        positions: list[float] = []
        velocities: list[float] = []
        efforts: list[float] = []
        for name in self.joint_names:
            gripper = self.grippers_by_joint.get(name)
            if gripper is not None:
                positions.append(self._read_gripper_value(gripper))
                dof = self._dof_of_qpos(gripper.qpos_addrs[0])
                if gripper.read_mode is GripperReadMode.PASSTHROUGH:
                    velocities.append(float(data.qvel[dof]))
                else:
                    velocities.append(0.0)
                efforts.append(joint_actuator_effort(data, dof))
            else:
                qpos_addr = self.joint_qpos_addr[name]
                qvel_addr = self.joint_qvel_addr[name]
                positions.append(float(data.qpos[qpos_addr]))
                velocities.append(float(data.qvel[qvel_addr]))
                efforts.append(joint_actuator_effort(data, qvel_addr))
        return JointState(
            name=list(self.joint_names),
            position=positions,
            velocity=velocities,
            effort=efforts,
            stamp_ns=time.time_ns(),
        )

    def read_images(self) -> dict[str, Any]:
        """Render the manifest's RGB cameras off the live MJCF (issue #191 Phase 3b).

        ``{sensor.name: HxWx3 uint8}``, each from the MJCF camera
        ``sensor.sim_camera_name`` at its own ``intrinsics`` resolution (one
        ``mujoco.Renderer`` per distinct ``(height, width)``). When the MJCF lacks
        ``sim_camera_name`` but has a camera named ``sensor.name`` (a composed scene
        renamed it), that one renders, with a one-shot ``camera_fallback`` warning. A
        camera absent from the MJCF, or a render error, is skipped with a one-shot
        warning, never raising. ``{}`` before ``load``, after ``close``, without RGB
        sensors, or after a renderer failure. Holds ``render_lock`` throughout, so
        a concurrent ``close`` waits for it, and leaves the thread's OpenGL context as it
        was, so any thread may read or ``close`` next.
        """
        with self.render_lock:
            rgb = [s for s in self.description.sensors if s.modality == "rgb"]
            if self.model is None or self._render_failed or not rgb:
                return {}
            with keep_gl_context():  # ``close`` may come from another thread
                return self._read_images_locked(rgb)

    def _read_images_locked(self, rgb: list[SensorSpec]) -> dict[str, Any]:
        if self.model is None or self.data is None:
            return {}
        try:
            import mujoco as mj  # reason: optional sim-only dep
        except ModuleNotFoundError:
            self._render_failed = True
            return {}

        if not self._mjcf_cameras:
            self._mjcf_cameras = {
                mj.mj_id2name(self.model, mj.mjtObj.mjOBJ_CAMERA, i)
                for i in range(int(self.model.ncam))
            }

        frames: dict[str, Any] = {}
        for s in rgb:
            # A composed scene may have renamed the MJCF camera to the sensor's own name
            # (the OpenArm tabletop composer: camera_wrist_left -> wrist_left). This also
            # streams the `name` camera for a typo'd sim_camera_name, so warn once per sensor.
            cam = next(
                (c for c in (s.sim_camera_name, s.name) if c and c in self._mjcf_cameras),
                s.sim_camera_name or s.name,
            )
            fell_back = s.sim_camera_name and cam == s.name != s.sim_camera_name
            if fell_back and s.name not in self._camera_fallback_warned:
                self._camera_fallback_warned.add(s.name)
                log.warning(
                    "hal.read_images.camera_fallback",
                    robot=self.description.name,
                    sensor=s.name,
                    sim_camera_name=s.sim_camera_name,
                    rendering=cam,
                )
            if cam not in self._mjcf_cameras:
                if cam not in self._render_missing_warned:
                    self._render_missing_warned.add(cam)
                    log.warning(
                        "hal.read_images.camera_absent",
                        robot=self.description.name,
                        camera=cam,
                        available=sorted(c for c in self._mjcf_cameras if c),
                    )
                continue
            height = s.intrinsics.height if s.intrinsics is not None else 480
            width = s.intrinsics.width if s.intrinsics is not None else 640
            renderer = self.renderers.get((height, width))
            if renderer is None:
                # The MJCF's offscreen framebuffer (default 640x480) must fit the
                # sensor raster, e.g. the OpenArm ZED's 672x376 — grow it first.
                vis = self.model.vis.global_
                vis.offwidth = max(int(vis.offwidth), width)
                vis.offheight = max(int(vis.offheight), height)
                try:
                    renderer = mj.Renderer(self.model, height=height, width=width)
                except Exception as exc:  # reason: GL/MJCF render setup is non-fatal
                    log.warning(
                        "hal.read_images.renderer_failed",
                        robot=self.description.name,
                        error=str(exc),
                    )
                    self._render_failed = True
                    self.renderers.clear()
                    return {}
                self.renderers[(height, width)] = renderer
            try:
                renderer.update_scene(self.data, camera=cam)
                frames[s.name] = renderer.render()
            except Exception as exc:  # reason: a per-tick render hiccup skips one frame
                log.warning(
                    "hal.read_images.render_failed",
                    robot=self.description.name,
                    camera=cam,
                    error=str(exc),
                )
        return frames

    # ── Twin operations ─────────────────────────────────────────────────────

    def reset_to_pose(self, pose: list[float]) -> None:
        """Snap ``qpos`` to ``pose`` (velocities zeroed) and re-seed ``ctrl`` to hold it.

        Args:
            pose: Positions in ``description.joints`` order; grippers in public units.

        Raises:
            ROSConfigError: ``len(pose)`` is not the joint count, or a gripper has no
                actuator index.
        """
        model, data = self.model, self.data
        assert model is not None and data is not None
        if len(pose) != len(self.joint_names):
            raise ROSConfigError(
                f"reset_to_pose: {len(pose)} entries, expected "
                f"{len(self.joint_names)} (description.joints order).",
            )
        import mujoco as mj  # reason: optional sim-only dep

        # A follower jaw a gripper already snaps (the R1 Pro's finger_joint2, inside its
        # leader's qpos_addrs) is not written again: its own entry would undo the snap.
        gripper_owned = {a for g in self.grippers_by_joint.values() for a in g.qpos_addrs}
        # Ordinary joints first, grippers last: a gripper's snap (and the equality followers
        # it drags) is final, whatever row a follower the mapping does not list carries.
        rows = sorted(
            zip(self.joint_names, pose, strict=True),
            key=lambda row: row[0] in self.grippers_by_joint,
        )
        for name, value in rows:
            qpos_addr = self.joint_qpos_addr.get(name)
            gripper = self.grippers_by_joint.get(name)
            if qpos_addr is None or (gripper is None and qpos_addr in gripper_owned):
                continue
            # Zero qvel too so the snap doesn't carry momentum: every coordinate written.
            if gripper is None:
                data.qpos[qpos_addr] = float(value)
                qvel_addr = self.joint_qvel_addr.get(name)
                if qvel_addr is not None:
                    data.qvel[qvel_addr] = 0.0
            else:
                self._reset_gripper_qpos(gripper, float(value))
                for addr in self._gripper_reset_addrs(gripper):
                    data.qvel[self._dof_of_qpos(addr)] = 0.0
                    # A finger the MJCF couples by a joint equality (the WidowX
                    # right_finger mirrors left_finger) is snapped with it, or the
                    # constraint yanks it across on the next steps.
                    self._snap_equality_followers(addr)
        # Re-seed ctrl so the actuators hold the new pose on the next ``mj_step``:
        # position actuators from qpos, grippers through their write mode.
        self._hold_qpos_in_ctrl([n for n in self.joint_names if n not in self.grippers_by_joint])
        if self.grippers_by_joint:
            self.apply_gripper_targets([float(v) for v in pose])
        # After the last ctrl write, so efforts read right after reflect the new ctrl.
        mj.mj_forward(model, data)
        self.last_state_time = time.monotonic()

    def _snap_equality_followers(self, qpos_addr: int) -> None:
        """Write every joint tied to the joint at ``qpos_addr`` by an active joint equality.

        MuJoCo's joint equality holds ``q1 - q1_0 = c0 + c1 (q2 - q2_0) + ... + c4 (q2 -
        q2_0)^4`` (``q_0`` = ``qpos0``). When ``qpos_addr`` is ``joint2`` its follower
        ``joint1`` is evaluated directly; when it is ``joint1``, ``joint2`` is solved for
        a linear coupling only (``c2..c4 == 0``, ``c1 != 0``) and left alone otherwise.
        The follower's velocity is zeroed like the snapped joint's.
        """
        model, data = self.model, self.data
        assert model is not None and data is not None
        import mujoco as mj  # reason: optional sim-only dep

        for eq in range(int(model.neq)):
            if int(model.eq_type[eq]) != int(mj.mjtEq.mjEQ_JOINT) or not bool(data.eq_active[eq]):
                continue
            j1, j2 = int(model.eq_obj1id[eq]), int(model.eq_obj2id[eq])
            if j2 < 0:
                continue  # joint1 pinned to a constant: nothing follows it
            a1, a2 = int(model.jnt_qposadr[j1]), int(model.jnt_qposadr[j2])
            c = [float(v) for v in model.eq_data[eq][:5]]
            q1_0, q2_0 = float(model.qpos0[a1]), float(model.qpos0[a2])
            if qpos_addr == a2:
                x = float(data.qpos[a2]) - q2_0
                data.qpos[a1] = q1_0 + sum(ck * x**k for k, ck in enumerate(c))
                follower = a1
            elif qpos_addr == a1 and c[1] != 0.0 and not any(c[2:]):
                data.qpos[a2] = q2_0 + (float(data.qpos[a1]) - q1_0 - c[0]) / c[1]
                follower = a2
            else:
                continue
            data.qvel[self._dof_of_qpos(follower)] = 0.0

    def _dof_of_qpos(self, qpos_addr: int) -> int:
        """The DOF (``qvel``) address of the joint whose ``qpos`` starts at ``qpos_addr``.

        Differs from ``qpos_addr`` after a free or ball joint.
        """
        model = self.model
        assert model is not None
        matches = np.flatnonzero(np.asarray(model.jnt_qposadr) == qpos_addr)
        if matches.size == 0:
            raise ROSConfigError(f"{self.backend}: no joint has its qpos at {qpos_addr}.")
        return int(model.jnt_dofadr[int(matches[0])])

    def apply_arm_targets(self, targets: list[float]) -> None:
        """Write each non-gripper joint's target into its position actuator's ``ctrl``."""
        assert self.data is not None
        for name, value in zip(self.joint_names, targets, strict=True):
            if name in self.grippers_by_joint:
                continue
            act_idx = self.actuator_index.get(name)
            if act_idx is None:
                continue
            self.data.ctrl[act_idx] = float(value)

    def apply_gripper_targets(self, targets: list[float]) -> None:
        """Write the per-gripper command to ``ctrl`` (and mirror, if any).

        ``NORMALISED`` write mode clips the input to ``[0, 1]`` and maps it affinely
        to ``gripper.ctrl_range``; ``PASSTHROUGH`` writes it verbatim (MuJoCo's
        actuator ``ctrlrange`` clips at simulation time).

        Raises:
            ROSConfigError: A gripper has no actuator index.
        """
        assert self.data is not None
        for joint_name, gripper in self.grippers_by_joint.items():
            self._write_gripper_ctrl(gripper, float(targets[self.joint_names.index(joint_name)]))

    def _write_gripper_ctrl(self, gripper: SimGripperDescription, command: float) -> None:
        """One gripper's public command into its actuator's ``ctrl`` (and its mirror's).

        Raises:
            ROSConfigError: The gripper has no actuator index.
        """
        assert self.data is not None
        raw = _gripper_command_to_raw(gripper, command)
        name = gripper.joint or gripper.end_effector or ""
        primary_idx = self._gripper_actuator_index(gripper, name)
        if primary_idx is None:
            raise ROSConfigError(
                f"Gripper {name!r} has no actuator index — set "
                "sim.grippers[].actuator_index or include the joint in "
                "sim.actuator_index."
            )
        self.data.ctrl[primary_idx] = raw
        if gripper.mirror_actuator_index is not None:
            self.data.ctrl[gripper.mirror_actuator_index] = -raw

    # ── Commands (per-robot hooks; a subclass overrides what its robot does) ──

    def _compose(
        self, actions: list[Action]
    ) -> tuple[list[float] | None, tuple[float, float, float] | None, Action]:
        """Validate one command; its full-dof target row, its ``(vx, vy, wz)``, what it applied.

        A slot group (or an ungrouped row naming a subset of the joints, a ramp of a
        slot-subset starting pose) is composed by name (``compose_slot_group_action``),
        joints in ``hold_if_uncommanded`` keeping their current ctrl target; at most
        one ``BODY_TWIST`` slot drives the base (``_split_twist``).

        Raises:
            ROSConfigError: See ``_validate``, ``_split_twist``, ``compose_slot_group``.
        """
        if not actions:
            raise ROSConfigError(f"{self.backend}: an empty action group commands nothing.")
        twist, joints = self._split_twist(actions)
        if not joints:
            return None, twist, actions[0]
        command = joints[0]
        if len(actions) > 1 or (
            command.joint_names and set(command.joint_names) != set(self.joint_names)
        ):
            command = compose_slot_group_action(
                joints, self.joint_names, hold=self._held_ctrl_targets()
            )
        self._validate(command)
        assert command.joint_targets is not None
        return list(command.joint_targets[-1]), twist, command

    def _require_open_unit(self, ee_name: str | None) -> None:
        """Refuse an end effector whose ``command_convention`` the twin cannot write.

        The twin writes ``Action.gripper`` as the ``[0, 1]`` opening (``1`` = open);
        a ``normalized_close_symmetric`` command would reverse the gripper and a
        ``width_meters`` one would be read as a fraction. An undeclared convention
        (``None``) or a name that is no end effector keeps that default.

        Raises:
            ROSConfigError: The end effector declares any other convention.
        """
        for ee in self.description.end_effectors:
            if ee.name == ee_name and ee.command_convention not in (None, "normalized_open_unit"):
                raise ROSConfigError(
                    f"{self.description.name}: end effector {ee_name!r} declares "
                    f"command_convention {ee.command_convention!r}; the twin writes only "
                    "'normalized_open_unit'."
                )

    def _gripper_of(self, action: Action, *, lone: bool) -> SimGripperDescription | None:
        """The sim gripper a ``GRIPPER_POSITION`` slot drives; ``None`` leaves it to ``_compose``.

        An end-effector gripper by ``ee_name`` (or the only one). A joint gripper only
        for a lone action: in a slot group ``compose_slot_group`` already places a
        gripper slot by the joint its ``ee_name`` names. A lone action's ``ee_name``
        names its gripper joint (the slot-group rule) or a declared end effector (the
        name the safety kernel bounds it by), which drives the one gripper joint on
        its ``parent_link``; with exactly one joint gripper, any end effector (or none).

        Raises:
            ROSConfigError: The action names no gripper of this twin.
        """
        name = action.ee_name
        if self.grippers_by_end_effector:
            only_ee = len(self.grippers_by_end_effector) == 1 and not self.grippers_by_joint
            if name is None and only_ee:
                name = next(iter(self.grippers_by_end_effector))
            gripper = self.grippers_by_end_effector.get(name or "")
            if gripper is not None:
                return gripper
            # A twin may carry joint grippers too (`sim.grippers` mixes both): a name that is
            # no end-effector gripper is resolved as a joint gripper below, not refused here.
            if not self.grippers_by_joint:
                raise ROSConfigError(
                    f"{self.backend}: GRIPPER_POSITION ee_name={action.ee_name!r} names no "
                    f"end-effector gripper (have: {sorted(self.grippers_by_end_effector)})."
                )
        if not lone:
            return None
        joint = self._gripper_joint_named(name)
        ee_names = {ee.name for ee in self.description.end_effectors}
        if joint is None and len(self.grippers_by_joint) == 1 and name in {None, *ee_names}:
            joint = next(iter(self.grippers_by_joint))
        gripper = self.grippers_by_joint.get(joint or "")
        if gripper is None or gripper.write_mode is not GripperWriteMode.NORMALISED:
            raise ROSConfigError(
                f"{self.backend}: GRIPPER_POSITION ee_name={action.ee_name!r} names no "
                f"normalised gripper joint (have: {sorted(self.grippers_by_joint)})."
            )
        self._require_joint_gripper_open_unit(joint)
        return gripper

    def _gripper_joint_named(self, name: str | None) -> str | None:
        """The joint gripper a slot's ``ee_name`` names: the joint itself, or an end effector's.

        A declared end effector (the name the safety kernel bounds a gripper command by)
        names the one gripper joint hanging from its ``parent_link``.
        """
        if name in self.grippers_by_joint:
            return name
        ee = next((e for e in self.description.end_effectors if e.name == name), None)
        if ee is None or ee.parent_link is None:
            return None
        parents = {j.name: j.parent_link for j in self.description.joints}
        on_link = [j for j in self.grippers_by_joint if parents[j] == ee.parent_link]
        return on_link[0] if len(on_link) == 1 else None

    def _require_joint_gripper_open_unit(self, joint: str | None) -> None:
        """``_require_open_unit`` for the end effector that owns gripper ``joint``.

        Checked on the gripper the command resolved to, so naming it by its joint cannot
        skip a convention its end effector declares.

        A ``PASSTHROUGH`` gripper writes the slot verbatim in joint units, so it also
        carries ``raw_joint_rad`` (the OpenAMR and Anvil OpenArm jaws).

        Raises:
            ROSConfigError: The owning end effector declares another convention.
        """
        parents = {j.name: j.parent_link for j in self.description.joints}
        gripper = self.grippers_by_joint.get(joint or "")
        raw = gripper is not None and gripper.write_mode is GripperWriteMode.PASSTHROUGH
        for ee in self.description.end_effectors:
            owns = ee.name == joint or (
                ee.parent_link is not None and ee.parent_link == parents.get(joint or "")
            )
            if owns and not (raw and ee.command_convention == "raw_joint_rad"):
                self._require_open_unit(ee.name)

    def _split_end_effector_grippers(
        self, actions: list[Action]
    ) -> tuple[list[tuple[SimGripperDescription, float, Action]], list[Action]]:
        """The command's directly written gripper slots and its other slots.

        A ``GRIPPER_POSITION`` slot ``_gripper_of`` resolves drives that gripper with
        ``gripper[0]``, normalised ``[0, 1]`` and refused outside it, as the real HAL of
        such a robot refuses it; every other slot passes through unchanged.

        Raises:
            ROSConfigError: An unsupported mode, an empty or out-of-range ``gripper``,
                or an ``ee_name`` that names no gripper.
        """
        out: list[tuple[SimGripperDescription, float, Action]] = []
        rest: list[Action] = []
        for action in actions:
            gripper = (
                self._gripper_of(action, lone=len(actions) == 1)
                if action.control_mode is ControlMode.GRIPPER_POSITION
                else None
            )
            if gripper is None:
                if action.control_mode is ControlMode.GRIPPER_POSITION:
                    # A slot-group gripper slot: `compose_slot_group` places it by joint name,
                    # so an end-effector name resolves here, the same way a lone slot's does.
                    joint = self._gripper_joint_named(action.ee_name)
                    if joint is not None:
                        self._require_joint_gripper_open_unit(joint)
                        if joint != action.ee_name:
                            rest.append(action.model_copy(update={"ee_name": joint}))
                            continue
                rest.append(action)
                continue
            require_supported_control_mode(self.description, action)
            if not action.gripper:
                raise ROSConfigError(f"{self.backend}: GRIPPER_POSITION needs action.gripper.")
            command = float(action.gripper[0])
            if not math.isfinite(command) or not 0.0 <= command <= 1.0:
                raise ROSConfigError(
                    f"{self.backend}: gripper target {command} is not finite within [0, 1]."
                )
            out.append((gripper, command, action))
        return out, rest

    def end_effector_gripper_positions(self) -> dict[str, float]:
        """Each end-effector gripper's normalised position (``read_mode``); ``{}`` unloaded."""
        if self.data is None:
            return {}
        return {
            name: self._read_gripper_value(g) for name, g in self.grippers_by_end_effector.items()
        }

    def _split_twist(
        self, actions: list[Action]
    ) -> tuple[tuple[float, float, float] | None, list[Action]]:
        """The command's planar twist (at most one ``BODY_TWIST`` slot) and its other slots.

        Raises:
            ROSConfigError: Two twist slots, or a twist ``_validate`` refuses.
        """
        twists = [a for a in actions if a.control_mode is ControlMode.BODY_TWIST]
        if len(twists) > 1:
            raise ROSConfigError(f"{self.backend}: {len(twists)} BODY_TWIST slots in one tick.")
        for slot in twists:
            self._validate(slot)
        joints = [a for a in actions if a.control_mode is not ControlMode.BODY_TWIST]
        return (self._planar_twist(twists[0]) if twists else None), joints

    def _validate(self, action: Action) -> None:
        """Refuse an unsupported mode or a malformed command before anything moves.

        Raises:
            ROSConfigError: A mode outside ``supported_control_modes``, a twist that
                ``_planar_twist`` refuses, a non-``JOINT_POSITION`` joint command, or a
                row that is not one target per manifest joint.
        """
        require_supported_control_mode(self.description, action)
        if action.control_mode is ControlMode.BODY_TWIST:
            self._planar_twist(action)
            return
        require_control_mode(action, ControlMode.JOINT_POSITION, self.backend)
        if not action.joint_targets or not action.joint_targets[0]:
            raise ROSConfigError("action.joint_targets[0] is required.")
        validate_action_dims(action, len(self.joint_names), self.description.name)

    def _planar_twist(self, action: Action) -> tuple[float, float, float]:
        """``(vx, vy, wz)`` of a ``BODY_TWIST`` (``validate_planar_body_twist``).

        A manifest that declares ``base_kinematics: differential`` refuses a lateral vy.
        """
        return validate_planar_body_twist(
            action,
            self.backend,
            differential=self.description.base_kinematics == "differential",
        )

    def _command(
        self, targets: list[float] | None, twist: tuple[float, float, float] | None
    ) -> None:
        """Write one command before its period: the target row, then the base twist.

        A twin without a base refuses the twist before any ``ctrl`` write, so a refused
        mixed group leaves the arm targets unchanged.
        """
        if twist is not None and type(self)._drive_base is MujocoTwinRollout._drive_base:
            self._drive_base(*twist)  # raises: no base
        if targets is not None:
            self._apply_targets(targets)
        if twist is not None:
            self._drive_base(*twist)

    def _apply_targets(self, targets: list[float]) -> None:
        """Write a full-dof row into ``ctrl``: arm joints verbatim, grippers by write mode."""
        self.apply_arm_targets(targets)
        if self.grippers_by_joint:
            self.apply_gripper_targets(targets)

    def _drive_base(self, vx: float, vy: float, wz: float) -> None:
        """Move the base by one twist command; a fixed-base twin has none.

        Raises:
            ROSConfigError: Always, here (a robot whose manifest declares no twist).
        """
        raise ROSConfigError(f"{self.backend}: robot '{self.description.name}' has no base.")

    def _action_steps(self, twist: tuple[float, float, float] | None) -> int:
        """Physics steps one command advances: one control period."""
        del twist
        return self.settle_steps

    def _per_step(self) -> None:
        """Before every ``mj_step`` of ``advance``; position actuators need nothing."""

    def _on_idle(self) -> None:
        """Before an idle slice; nothing to change by default."""

    def _on_load(self) -> None:
        """After the MJCF is loaded and the time base resolved (robot-specific setup)."""

    def hold_present_pose(self) -> None:
        """Every non-gripper joint's actuator targets its current position (no stale goal).

        For ``SimAttachedHAL.stop_stale_motion`` at an e-stop latch and its clear: an
        arm target still in flight would otherwise be reached after the clear. Gripper
        actuators keep their targets (their ctrl is not a joint position, and a held
        object stays held).
        """
        if self.data is None:
            return
        self._hold_qpos_in_ctrl([n for n in self.joint_names if n not in self.grippers_by_joint])

    def _held_ctrl_targets(self) -> dict[str, float]:
        """Current ctrl target of each ``hold_if_uncommanded`` joint."""
        assert self.data is not None
        return {
            name: float(self.data.ctrl[self.actuator_index[name]])
            for name in self.hold_if_uncommanded
            if name in self.actuator_index
        }

    def _require_loaded(self, operation: str) -> tuple[Any, Any]:
        """The live ``(model, data)``.

        Raises:
            ROSRuntimeError: Before ``load`` / after ``close`` (``_base.require_connected``:
                the HAL is not connected).
        """
        model, data = self.model, self.data
        require_connected(model is not None and data is not None, self.backend, operation)
        return model, data

    # ── Internals ───────────────────────────────────────────────────────────

    def _hold_qpos_in_ctrl(self, names: list[str]) -> None:
        """Each named joint's actuator holds its current qpos (``seed_ctrl_from_qpos``, snaps)."""
        assert self.data is not None
        for name in names:
            act_idx = self.actuator_index.get(name)
            qpos_addr = self.joint_qpos_addr.get(name)
            if act_idx is None or qpos_addr is None:
                continue
            self.data.ctrl[act_idx] = float(self.data.qpos[qpos_addr])

    def _resolve_time_base(self) -> None:
        """Make one action one control period of the robot (issue #358).

        With no pinned ``settle_steps`` and a declared
        ``description.control_rate_hz``, derives the physics steps per action via
        ``physics_steps_per_tick`` — shrinking ``opt.timestep`` (never growing it) so
        the period is a whole number of steps — and declares the period as
        ``sim_dt_per_tick_s``, which the shell holds to the rate (``check_time_base``)
        and logs once per connect (``sim.time_base``). A pinned count is honoured and
        logged as an override (``hal.time_base.pinned``); a manifest without a rate
        keeps the legacy single step (``hal.time_base.unresolved``). Neither of those
        is timing-faithful: ``sim_dt_per_tick_s`` stays ``None``.
        """
        assert self.model is not None
        rate = self.description.control_rate_hz
        physics_dt = float(self.model.opt.timestep)
        self.sim_dt_per_tick_s = None
        if self.settle_steps_pinned is not None:
            self.settle_steps = int(self.settle_steps_pinned)
            log.warning(
                "hal.time_base.pinned",
                robot=self.description.name,
                settle_steps=self.settle_steps,
                sim_dt_per_action_s=round(self.settle_steps * physics_dt, 6),
                control_freq_hz=rate,
                hint="pinned settle_steps: wall-paced, not one control period per action",
            )
            return
        if rate is None:
            self.settle_steps = 1
            log.warning(
                "hal.time_base.unresolved",
                robot=self.description.name,
                hint="declare action_spec.control_freq_hz so one action is one control period",
            )
            return
        steps, dt = physics_steps_per_tick(rate, physics_dt)
        if dt != physics_dt:
            self.model.opt.timestep = dt
            log.info(
                "hal.time_base.timestep_shrunk",
                robot=self.description.name,
                mjcf_timestep_s=physics_dt,
                timestep_s=round(dt, 9),
                control_freq_hz=rate,
            )
        self.settle_steps = steps
        self.sim_dt_per_tick_s = steps * dt

    def _resolve_twist_interval(self) -> None:
        """Make one ``BODY_TWIST`` command integrate the twin's own control period.

        The period is ``sim_dt_per_tick_s``, or ``settle_steps`` physics steps while the
        twin is wall-paced: one command advances that much physics, so a base driven by
        any other interval would move at another speed than commanded on the sim clock.
        ``body_twist_dt_s=None`` takes the period; an explicit value is honoured on a
        wall-paced twin only.

        Raises:
            ROSConfigError: An explicit ``body_twist_dt_s`` that is not positive, or that
                differs from a timing-faithful period by more than ``TIME_BASE_TOL``.
        """
        assert self.model is not None
        period = self.sim_dt_per_tick_s or self.settle_steps * float(self.model.opt.timestep)
        pinned = self.body_twist_dt_s_pinned
        if pinned is None:
            self.body_twist_dt_s = period
            return
        if (
            not math.isfinite(pinned)
            or pinned <= 0.0
            or (
                self.sim_dt_per_tick_s is not None and abs(pinned - period) > TIME_BASE_TOL * period
            )
        ):
            raise ROSConfigError(
                f"{self.backend}: body_twist_dt_s={pinned} s but one command advances "
                f"{period:.6f} s of physics (one control period); a twist would drive the "
                "base at another speed than commanded. Leave body_twist_dt_s unset."
            )
        self.body_twist_dt_s = float(pinned)

    def _check_gripper_actuators(self, nu: int) -> None:
        """Refuse a gripper whose actuator (or mirror) is missing or past ``nu``, at load.

        Checked here, not at the write: a mixed command writes the arm row before its
        gripper slots, so a gripper refused there would leave that row in ``ctrl``.

        Raises:
            ROSConfigError: A gripper has no actuator index, or one outside the model.
        """
        for gripper in (*self.grippers_by_joint.values(), *self.grippers_by_end_effector.values()):
            name = gripper.joint or gripper.end_effector or ""
            primary = self._gripper_actuator_index(gripper, name)
            if primary is None:
                raise ROSConfigError(
                    f"Gripper {name!r} has no actuator index — set "
                    "sim.grippers[].actuator_index or include the joint in "
                    "sim.actuator_index."
                )
            for idx in (primary, gripper.mirror_actuator_index):
                if idx is not None and not 0 <= idx < nu:
                    raise ROSConfigError(
                        f"Gripper {name!r} names actuator {idx}, but {self.mjcf_path} has {nu}."
                    )

    def _gripper_actuator_index(
        self, gripper: SimGripperDescription, joint_name: str
    ) -> int | None:
        """``gripper.actuator_index`` when set, else the joint-wide ``actuator_index``."""
        if gripper.actuator_index is not None:
            return gripper.actuator_index
        return self.actuator_index.get(joint_name)

    @staticmethod
    def _gripper_reset_addrs(gripper: SimGripperDescription) -> tuple[int, ...]:
        """The qpos slots ``_reset_gripper_qpos`` writes: the first, or every one summed."""
        if gripper.read_mode in (GripperReadMode.AFFINE_LOW_HIGH, GripperReadMode.PASSTHROUGH):
            return (gripper.qpos_addrs[0],)
        return tuple(gripper.qpos_addrs)

    def _reset_gripper_qpos(self, gripper: SimGripperDescription, value: float) -> None:
        """Write a public gripper value into its native qpos representation."""
        assert self.data is not None
        if gripper.read_mode is GripperReadMode.AFFINE_LOW_HIGH:
            # The inverse of ``_read_gripper_value``'s mapping, whatever the write mode.
            low, high = gripper.ctrl_range
            self.data.qpos[gripper.qpos_addrs[0]] = low + max(0.0, min(1.0, value)) * (high - low)
            return
        if gripper.read_mode is GripperReadMode.PASSTHROUGH:
            self.data.qpos[gripper.qpos_addrs[0]] = value
            return
        addrs = self._gripper_reset_addrs(gripper)
        each = max(0.0, min(1.0, value)) * gripper.qpos_scale / len(addrs)
        for addr in addrs:
            self.data.qpos[addr] = each

    def _read_gripper_value(self, gripper: SimGripperDescription) -> float:
        """The gripper's public position according to ``gripper.read_mode``."""
        assert self.data is not None
        if gripper.read_mode is GripperReadMode.PASSTHROUGH:
            return float(self.data.qpos[gripper.qpos_addrs[0]])
        if gripper.read_mode is GripperReadMode.AFFINE_LOW_HIGH:
            low, high = gripper.ctrl_range
            span = high - low
            if span == 0.0:
                return 0.0
            qpos = float(self.data.qpos[gripper.qpos_addrs[0]])
            return max(0.0, min(1.0, (qpos - low) / span))
        # SUM_OVER_SCALE (default)
        total = sum(float(self.data.qpos[i]) for i in gripper.qpos_addrs)
        if gripper.qpos_scale == 0.0:
            return 0.0
        return max(0.0, min(1.0, total / gripper.qpos_scale))


# ── Building blocks of the humanoid twins (G1, H1, H2) ───────────────────────


class _GlideTwin(MujocoTwinRollout):
    """ADR-0087's upright kinematic glide: the free joint re-pinned before every step.

    The pin ``(x, y, yaw, z0)`` is captured from qpos on first use after a load and
    written into the free joint (roll = pitch = 0, velocity zeroed) before every physics
    step, actions and idle slices alike, so a gravity-on twin stands without an S0
    controller. A ``BODY_TWIST`` slides the pin by one ``body_twist_dt_s`` of
    ``(vx, vy, wz)`` (``integrate_planar_twist``). No balance, no gait.

    A ``reset_to_pose`` keeps the pin: the snap moves no free joint, and recapturing it
    from qpos would read the free joint one physics step after the pin was written —
    lower by that step's fall, so every snap would sink the base.
    """

    _base_pin: BasePin | None = None

    def _on_load(self) -> None:
        super()._on_load()
        self._base_pin = None

    def read_base_pose(self) -> tuple[float, float, float]:
        """The pinned base ``(x, y, yaw)``.

        Raises:
            ROSRuntimeError: Not loaded (the HAL is not connected).
        """
        x, y, yaw, _z0 = self._pin()
        return (x, y, yaw)

    def _drive_base(self, vx: float, vy: float, wz: float) -> None:
        assert self.body_twist_dt_s is not None
        self._base_pin = integrate_planar_twist(self._pin(), vx, vy, wz, self.body_twist_dt_s)

    def _per_step(self) -> None:
        """Write the pin into the free joint, then the next block's hook."""
        assert self.data is not None
        write_base_pin(self.data, self._pin())
        super()._per_step()

    def _pin(self) -> BasePin:
        """The glide pin ``(x, y, yaw, z0)``, captured from qpos on first use."""
        _model, data = self._require_loaded("base_pose")
        if self._base_pin is None:
            self._base_pin = capture_base_pin(data.qpos)
        return self._base_pin


class _FreeBaseTwin(MujocoTwinRollout):
    """A twin whose base pose is the free joint's own (it walks or balances, unpinned)."""

    def read_base_pose(self) -> tuple[float, float, float]:
        """The free base's current ``(x, y, yaw)``.

        Raises:
            ROSRuntimeError: Not loaded (the HAL is not connected).
        """
        _model, data = self._require_loaded("base_pose")
        x, y, yaw, _z = capture_base_pin(data.qpos)
        return (x, y, yaw)


class _S0PolicyTwin(_FreeBaseTwin):
    """A free-base humanoid a sim-only S0 policy balances and walks (G1 GR00T WBC, H2 AGILE).

    The shared parts: a colliding floor (added when the MJCF has no world plane, switched
    on when its only plane is visual), the held ``(vx, vy, wz)`` velocity command
    (``read_base_twist``; an idle slice zeroes it), and the fall guard — a pelvis below
    ``fall_pelvis_height_m`` or a torso tilted past ``fall_tilt_rad`` latches ``fallen``,
    the subclass cuts every torque, and every command raises ``ROSSafetyViolation`` until
    the subclass clears the latch (``reset_to_pose`` / reconnect).
    """

    #: The S0 controller's name, in messages and log fields.
    s0_name: ClassVar[str]
    #: Pelvis height (m, world z) below which the robot counts as fallen.
    fall_pelvis_height_m: ClassVar[float]
    #: Torso tilt from vertical (rad) beyond which the robot counts as fallen.
    fall_tilt_rad: ClassVar[float] = math.radians(45.0)

    fallen: bool = False
    _s0_command: tuple[float, float, float] = (0.0, 0.0, 0.0)
    _torso_body_id: int = -1

    def _load_model(self, mj: Any) -> mujoco.MjModel:  # noqa: ANN401  # reason: the mujoco module
        """The base model, with a floor plane added when it has no world plane at all.

        The camera rig adds a (visual) staging floor whenever the manifest declares a
        camera, so a model without a plane was loaded unrigged and recompiling the MJCF
        from its spec loses nothing. The MJCF on disk is unchanged.

        Raises:
            ROSConfigError: The MJCF cannot be loaded or recompiled.
        """
        model = super()._load_model(mj)
        if self._world_planes(model):
            return model
        try:
            spec = mj.MjSpec.from_file(self.mjcf_path)
            spec.worldbody.add_geom(
                name="s0_floor", type=mj.mjtGeom.mjGEOM_PLANE, size=[0.0, 0.0, 0.05]
            )
            floored: mujoco.MjModel = spec.compile()
        except ValueError as exc:
            raise ROSConfigError(
                f"Could not add a floor to MJCF '{self.mjcf_path}': {exc}"
            ) from exc
        return floored

    def read_base_twist(self) -> tuple[float, float, float, float, float, float]:
        """The held velocity command: joint actions leave it, an idle slice zeroes it."""
        vx, vy, wz = self._s0_command
        return (vx, vy, 0.0, 0.0, 0.0, wz)

    def step_action_group(self, actions: list[Action]) -> TwinStepResult:
        """One command under the S0, refused once fallen (before or during the period).

        Raises:
            ROSSafetyViolation: The fall detector has latched.
        """
        self._raise_if_fallen()
        result = super().step_action_group(actions)
        self._latch_if_fallen()  # the state the last mj_step left, before success
        self._raise_if_fallen()
        return result

    def _on_idle(self) -> None:
        """Idle: zero the velocity command; the S0 policy keeps balancing."""
        self._s0_command = (0.0, 0.0, 0.0)

    @staticmethod
    def _world_planes(model: mujoco.MjModel) -> list[int]:
        import mujoco as mj  # reason: optional sim-only dep

        return [
            g
            for g in range(model.ngeom)
            if model.geom_type[g] == mj.mjtGeom.mjGEOM_PLANE and model.geom_bodyid[g] == 0
        ]

    def _enable_ground_contact(self) -> None:
        """Make the world plane collide (the free base needs a floor to stand on).

        A colliding plane is used as-is; a visual-only one (the camera rig's
        ``camrig_floor``) has its collision bits switched on in the loaded model.
        """
        import mujoco as mj  # reason: optional sim-only dep

        model = self.model
        assert model is not None
        planes = self._world_planes(model)
        if any(model.geom_contype[g] or model.geom_conaffinity[g] for g in planes):
            return
        for g in planes:
            model.geom_contype[g] = 1
            model.geom_conaffinity[g] = 1
        # The broad phase prunes by the per-body OR of its geoms' bits, compiled
        # in; without these the world body still reads "never collides".
        model.body_contype[0] |= 1
        model.body_conaffinity[0] |= 1
        log.info(
            f"hal.{self.description.name}.s0_controller.ground_contact_enabled",
            geoms=[mj.mj_id2name(model, mj.mjtObj.mjOBJ_GEOM, g) for g in planes],
        )

    def _bind_torso(self, body: str = "torso_link") -> None:
        """Find the body whose tilt the fall detector reads.

        Raises:
            ROSConfigError: The MJCF has no such body.
        """
        import mujoco as mj  # reason: optional sim-only dep

        assert self.model is not None
        self._torso_body_id = mj.mj_name2id(self.model, mj.mjtObj.mjOBJ_BODY, body)
        if self._torso_body_id < 0:
            raise ROSConfigError(f"{self.s0_name} MJCF has no {body!r} body for fall detection.")

    def _torso_tilt_rad(self) -> float:
        assert self.data is not None
        r22 = float(self.data.xmat[self._torso_body_id][8])
        return math.acos(max(-1.0, min(1.0, r22)))

    def _detect_fall(self) -> bool:
        assert self.data is not None
        return (
            float(self.data.qpos[2]) < self.fall_pelvis_height_m
            or self._torso_tilt_rad() > self.fall_tilt_rad
        )

    def _latch_if_fallen(self) -> None:
        """Latch a fall the current state shows and cut every torque at once."""
        if self.fallen or not self._detect_fall():
            return
        assert self.data is not None
        self.fallen = True
        self.data.ctrl[:] = 0.0
        log.critical(
            f"hal.{self.description.name}.s0_controller.fall_detected",
            robot=self.description.name,
            s0_controller=self.s0_name,
            pelvis_height_m=round(float(self.data.qpos[2]), 3),
            torso_tilt_deg=round(math.degrees(self._torso_tilt_rad()), 1),
            action="all joint torques cut; reset_to_pose or reconnect to re-arm",
        )

    def _raise_if_fallen(self) -> None:
        if self.fallen:
            raise ROSSafetyViolation(
                f"{self.description.name.upper()} '{self.description.name}' fell under the "
                f"{self.s0_name} S0 controller (pelvis < {self.fall_pelvis_height_m} m or "
                f"torso tilt > {math.degrees(self.fall_tilt_rad):g}°); joint torques are cut. "
                "reset_to_pose or reconnect to re-arm."
            )


class _PlanarBaseTwin(MujocoTwinRollout):
    """A wheeled base the twin places kinematically on MJCF planar joints.

    The MJCF carries ``base_x`` / ``base_y`` slides and a ``base_yaw`` hinge that are
    not manifest joints (the manifest has no ``base_joints``; the base is driven only by
    ``BODY_TWIST``). Their pose is written into qpos, velocity zeroed, before every
    physics step (actions and idle slices alike), so the arms' reaction forces never
    push the base. A ``BODY_TWIST`` slides that pose by one ``body_twist_dt_s`` of
    ``(vx, vy, wz)`` (``integrate_planar_twist``: a holonomic base). ``MujocoArmHAL
    .from_description`` picks it for a fixed-base-addressed manifest that supports
    ``BODY_TWIST`` (the R1 Pro).
    """

    BASE_JOINTS: ClassVar[tuple[str, str, str]] = ("base_x", "base_y", "base_yaw")
    _base_qpos: list[int]
    _base_qvel: list[int]
    _base: tuple[float, float, float]

    def _on_load(self) -> None:
        """Find the three base joints in the MJCF; the pose starts at their qpos.

        Raises:
            ROSConfigError: The MJCF lacks one of ``BASE_JOINTS``.
        """
        import mujoco as mj  # reason: optional sim-only dep

        super()._on_load()
        model, data = self._require_loaded("load")
        ids = [mj.mj_name2id(model, mj.mjtObj.mjOBJ_JOINT, n) for n in self.BASE_JOINTS]
        if min(ids) < 0:
            raise ROSConfigError(
                f"{self.backend}: robot '{self.description.name}' supports BODY_TWIST but "
                f"its MJCF lacks the planar base joints {self.BASE_JOINTS}."
            )
        self._base_qpos = [int(model.jnt_qposadr[i]) for i in ids]
        self._base_qvel = [int(model.jnt_dofadr[i]) for i in ids]
        x, y, yaw = (float(data.qpos[a]) for a in self._base_qpos)
        self._base = (x, y, yaw)

    def read_base_pose(self) -> tuple[float, float, float]:
        """The base ``(x, y, yaw)``.

        Raises:
            ROSRuntimeError: Not loaded (the HAL is not connected).
        """
        self._require_loaded("base_pose")
        return self._base

    def _drive_base(self, vx: float, vy: float, wz: float) -> None:
        assert self.body_twist_dt_s is not None
        x, y, yaw, _ = integrate_planar_twist((*self._base, 0.0), vx, vy, wz, self.body_twist_dt_s)
        self._base = (x, y, yaw)

    def _per_step(self) -> None:
        """Write the base pose into its joints, then the next block's hook."""
        assert self.data is not None
        for qpos, qvel, value in zip(self._base_qpos, self._base_qvel, self._base, strict=True):
            self.data.qpos[qpos] = value
            self.data.qvel[qvel] = 0.0
        super()._per_step()


class _SoftwarePDTwin(MujocoTwinRollout):
    """A position loop in software over an MJCF's torque (``motor``) actuators.

    ``ctrl`` is N·m on such an actuator, so a command's target row never reaches it:
    it becomes the PD target, and every physics step (actions and idle slices alike)
    writes ``tau = kp (target - q) - kd dq``, clamped to the actuator's ``ctrlrange`` —
    the public ``Action.joint_targets`` contract stays "position targets", as on every
    twin, and the split is the real ``unitree_sdk2`` driver's (torque at the bus,
    position + Kp/Kd above it). Index arrays and gains are built once per load.

    Before the first command there is no target and no torque, unless the subclass
    holds its loaded pose (``hold_pose_on_load``). A ``reset_to_pose`` zeroes ``ctrl``
    (the base class re-seeds it from qpos, a position-actuator idiom that would apply
    joint angles as N·m) and makes the snapped pose the target; a reload clears it.
    """

    #: Hold the loaded pose from ``load`` on (``True``), or apply no torque before the
    #: first command (``False``).
    hold_pose_on_load: ClassVar[bool] = False

    def __init__(
        self,
        description: RobotDescription,
        *,
        pd_gains: dict[str, tuple[float, float]],
        **kwargs: Unpack[TwinKwargs],
    ) -> None:
        """Bind the twin; ``pd_gains`` maps a joint to ``(kp, kd)``; ``kwargs`` are the base's."""
        super().__init__(description, **kwargs)
        self._pd_gains = pd_gains
        self._pd_targets: NDArray[np.float64] | None = None

    def _on_load(self) -> None:
        super()._on_load()
        model = self.model
        assert model is not None
        # Grippers keep their own ctrl path (``apply_gripper_targets``): their command is
        # not a joint position, and they need no PD gains (#700 item 10).
        driven = [
            n
            for n in self.joint_names
            if n in self.actuator_index and n not in self.grippers_by_joint
        ]
        self._pd_rows = np.array([self.joint_names.index(n) for n in driven], dtype=np.intp)
        self._pd_act = np.array([self.actuator_index[n] for n in driven], dtype=np.intp)
        self._pd_qpos = np.array([self.joint_qpos_addr[n] for n in driven], dtype=np.intp)
        self._pd_qvel = np.array([self.joint_qvel_addr[n] for n in driven], dtype=np.intp)
        self._pd_kp = np.array([self._pd_gains[n][0] for n in driven], dtype=np.float64)
        self._pd_kd = np.array([self._pd_gains[n][1] for n in driven], dtype=np.float64)
        ctrlrange = np.asarray(model.actuator_ctrlrange, dtype=np.float64)[self._pd_act]
        self._pd_low, self._pd_high = ctrlrange[:, 0], ctrlrange[:, 1]
        self._pd_targets = self._driven_qpos() if self.hold_pose_on_load else None
        if self._pd_targets is None:
            # ``ctrl`` is torque here: a keyframe's or a qpos-seeded value is no hold.
            assert self.data is not None
            self.data.ctrl[self._pd_act] = 0.0

    def reset_to_pose(self, pose: list[float]) -> None:
        """Snap the joints to ``pose``; it becomes the PD target, ``ctrl`` starts at zero."""
        import mujoco as mj  # reason: optional sim-only dep

        super().reset_to_pose(pose)
        assert self.model is not None and self.data is not None
        # Only the torque actuators: the gripper ctrl the base just wrote stays.
        self.data.ctrl[self._pd_act] = 0.0
        mj.mj_forward(self.model, self.data)  # efforts against the zeroed torque
        self._pd_targets = self._driven_qpos()

    def hold_present_pose(self) -> None:
        """The PD target becomes the current pose (``ctrl`` is torque here, never a qpos)."""
        if self.data is None:
            return
        self._pd_targets = self._driven_qpos()

    def _apply_targets(self, targets: list[float]) -> None:
        """Make ``targets`` the PD target (``ctrl`` is torque, written every step).

        A gripper's command goes to its own actuator, as on every twin.
        """
        self._pd_targets = np.asarray(targets, dtype=np.float64)[self._pd_rows]
        if self.grippers_by_joint:
            self.apply_gripper_targets(targets)

    def _per_step(self) -> None:
        """The next block's hook, then the PD torques from the current ``qpos`` / ``qvel``."""
        super()._per_step()
        if self._pd_targets is None:
            return
        data = self.data
        assert data is not None
        tau = (
            self._pd_kp * (self._pd_targets - data.qpos[self._pd_qpos])
            - self._pd_kd * (data.qvel[self._pd_qvel])
        )
        data.ctrl[self._pd_act] = np.clip(tau, self._pd_low, self._pd_high)

    def _driven_qpos(self) -> NDArray[np.float64]:
        assert self.data is not None
        return np.asarray(self.data.qpos[self._pd_qpos], dtype=np.float64).copy()
