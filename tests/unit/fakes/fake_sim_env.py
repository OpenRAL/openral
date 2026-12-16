"""SimRollout-shaped fake for `SimAttachedHAL` unit tests.

CLAUDE.md §1.11 boundary double — the
``openral_sim.rollout.SimRollout`` Protocol is a process boundary
between the HAL layer and the simulator layer, so a narrow fake at
that boundary is allowed.

The fake implements the **subset** of SimRollout that
``openral_hal.sim_attached.SimAttachedHAL`` actually consumes:

* ``reset(seed=...)`` — returns an empty obs dict; records the seed.
* ``step(action)`` — records the action vector; returns a step result
  with an empty observation.
* ``action_dim: int`` — surface for
  ``SimAttachedHAL._probe_env_action_dim``.
* ``mujoco_handles() -> tuple | None`` — pluggable so tests can
  exercise both the "MJCF reachable" and "MJCF unreachable" branches
  of ``SimAttachedHAL.read_state``.
* ``task_success() -> bool | None`` — the optional SimRollout
  task-success extension, driven by ``FakeSimEnv.task_success_value``
  (``None`` models a backend with no success predicate, which is what
  the HAL must treat as "unknown", never as failure).

It structurally satisfies the ``openral_sim.rollout.SimRollout``
Protocol (``scene`` / ``task`` / ``reset`` / ``step`` / ``render`` /
``close``) so it type-checks wherever a ``SimRollout`` is expected;
``render`` returns ``None`` (rendering unavailable) and ``close`` is a
no-op. If a future test or refactor needs a wider surface, extend this
fake — don't reach into the real backends.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np
from openral_core import SceneSpec, TaskSpec
from openral_sim.rollout import StepResult

if TYPE_CHECKING:
    from openral_core.schemas import Action

__all__ = ["FakeSimEnv", "GroupStepFakeSimEnv", "RobosuiteJawFakeSimEnv"]


def _default_scene() -> SceneSpec:
    return SceneSpec(id="tabletop_push", backend="mujoco")


def _default_task() -> TaskSpec:
    return TaskSpec(
        id="tabletop_push/push_to_goal",
        scene_id="tabletop_push",
        instruction="push the red cube onto the green goal marker",
    )


@dataclass
class FakeSimEnv:
    """In-test recorder satisfying the SimRollout subset SimAttachedHAL uses.

    Attributes:
        action_dim: The env's flat action dimensionality.
            ``SimAttachedHAL._probe_env_action_dim`` reads this on
            ``connect``.
        last_action: The action vector from the most recent
            ``step`` call. ``None`` until the first step.
        reset_calls: List of seeds passed to ``reset``. Lets tests
            assert "connect was called with the right seed" without
            poking at private state.
        step_calls: Counter of ``step`` invocations.
        handles: The tuple ``mujoco_handles`` returns. Tests vary
            this to exercise both branches of
            ``SimAttachedHAL.read_state``.
    """

    action_dim: int = 11
    last_action: np.ndarray[Any, np.dtype[np.float32]] | None = None
    reset_calls: list[int | None] = field(default_factory=list)
    step_calls: int = 0
    handles: tuple[Any, Any] | None = None
    step_info: dict[str, object] = field(default_factory=dict)
    step_terminated: bool = False
    step_truncated: bool = False
    # Opt-in: emit a ``raw_proprio`` block (``robot0_base_pos`` +
    # ``robot0_base_quat``) derived from the live base qpos, mirroring
    # what the real RoboCasa backend's observable produces. Lets tests
    # exercise the ``base_pose_6dof`` (``/odom`` source) path — including
    # the BODY_TWIST refresh that keeps it from going stale. Off by
    # default so existing tests see no ``refresh_obs`` effect (and
    # ``step_calls`` stays 0 after a BODY_TWIST).
    emit_proprio: bool = False
    base_joint_names: tuple[str, str, str] | None = None
    base_z: float = 0.7
    # Opt-in fake sim clock for ``sim_time_ns`` tests.
    #   * ``has_sim_clock=True`` → ``sim_time_ns`` returns a per-episode
    #     elapsed-time counter that advances by ``sim_dt_ns`` on every ``step``
    #     and REWINDS to 0 on every ``reset`` (modelling robocasa's MjData.time
    #     reset). This exercises ``SimAttachedHAL``'s cross-reset offset.
    #   * ``has_sim_clock=False`` (default) → the method is still defined but
    #     returns ``None`` (clock-less backend) so the fake doubles as the
    #     "no sim clock" case without a second fake class.
    has_sim_clock: bool = False
    sim_time_from_mujoco: bool = False
    sim_dt_ns: int = 20_000_000  # 20 ms — a typical robosuite control step
    _sim_time_ns: int = 0
    # Optional SimRollout ``task_success`` extension. ``None`` (default)
    # models a backend with NO success predicate — the HAL must then log
    # nothing rather than assert failure. Tests flip this between steps to
    # drive the false→true / true→false transitions the HAL logs.
    task_success_value: bool | None = None
    # When set, ``task_success`` raises instead of returning — models a
    # backend predicate that blows up mid-episode (e.g. geometry against an
    # object the scene did not spawn). The HAL must latch polling off, not
    # take down the actuation path.
    task_success_error: Exception | None = None
    # Counter of ``task_success`` reads, so a test can assert the HAL
    # stops polling after a raise instead of re-raising every step.
    task_success_calls: int = 0
    # The SimRollout Protocol's ``scene`` / ``task`` attributes. Real
    # openral_core schemas (never placeholders) so a consumer that reports
    # them — e.g. the HAL's ``sim.task_success`` lines — is exercised
    # against the shapes the deploy path actually carries. The default is
    # the in-tree ``tabletop_push`` scene, for tests that don't care which.
    scene: SceneSpec = field(default_factory=_default_scene)
    task: TaskSpec = field(default_factory=_default_task)
    # When set, ``reset`` raises it (after recording the seed) — models a scene that
    # refuses a reset, as the Isaac sidecar's reset-hold guard refuses a jammed robot.
    reset_error: Exception | None = None

    def reset(self, seed: int | None = None) -> dict[str, Any]:
        """Reset stub — returns an empty Observation-shaped dict (raises ``reset_error``)."""
        self.reset_calls.append(seed)
        if self.reset_error is not None:
            raise self.reset_error
        # Model the backend rewinding its physics clock to 0 on reset.
        self._sim_time_ns = 0
        obs: dict[str, Any] = {"images": {}, "state": np.zeros(0, dtype=np.float32), "task": ""}
        proprio = self._proprio_from_qpos()
        if proprio is not None:
            obs["raw_proprio"] = proprio
        return obs

    def step(self, action: np.ndarray[Any, np.dtype[np.float32]]) -> StepResult:
        """Step stub — records the action; returns an empty observation."""
        self.last_action = np.asarray(action, dtype=np.float32)
        self.step_calls += 1
        self._sim_time_ns += self.sim_dt_ns
        return StepResult(
            observation={"images": {}, "state": np.zeros(0, dtype=np.float32)},
            reward=0.0,
            terminated=self.step_terminated,
            truncated=self.step_truncated,
            info=dict(self.step_info),
        )

    def render(self) -> np.ndarray[Any, np.dtype[np.uint8]] | None:
        """Rendering is unavailable on the fake (the Protocol's ``None`` case)."""
        return None

    def close(self) -> None:
        """No engine resources to release."""

    def sim_time_ns(self) -> int | None:
        """Per-episode elapsed sim time in ns, or ``None`` when clock-less.

        Models the ``openral_sim.rollout.SimRollout`` contract: monotonic
        within an episode, rewinds on ``reset``. ``None`` when
        ``has_sim_clock`` is ``False`` (the clock-less-backend case).
        """
        if self.has_sim_clock and self.sim_time_from_mujoco and self.handles is not None:
            _model, data = self.handles
            return round(float(data.time) * 1_000_000_000)
        return self._sim_time_ns if self.has_sim_clock else None

    def refresh_obs(self) -> dict[str, Any] | None:
        """Return a fresh Observation with ``raw_proprio`` from live qpos.

        Models the real backend's contract: after a direct base-qpos
        write, ``SimAttachedHAL`` calls ``refresh_obs`` to recompute the
        authoritative pose. Returns ``None`` when proprio emission is
        off (then the HAL keeps its cached obs — the pre-fix behaviour
        that froze ``/odom``). Does NOT call ``step``, so tests that
        assert ``step_calls == 0`` after a BODY_TWIST stay valid.
        """
        proprio = self._proprio_from_qpos()
        if proprio is None:
            return None
        return {"images": {}, "state": np.zeros(0, dtype=np.float32), "raw_proprio": proprio}

    def _proprio_from_qpos(self) -> dict[str, Any] | None:
        """Compute ``robot0_base_pos`` / ``robot0_base_quat`` from base qpos."""
        if not self.emit_proprio or self.handles is None or self.base_joint_names is None:
            return None
        import math

        import mujoco

        model, data = self.handles
        addrs = [
            int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n)])
            for n in self.base_joint_names
        ]
        x, y, yaw = (float(data.qpos[a]) for a in addrs)
        return {
            "robot0_base_pos": np.array([x, y, self.base_z], dtype=np.float64),
            "robot0_base_quat": np.array(
                [0.0, 0.0, math.sin(yaw / 2.0), math.cos(yaw / 2.0)], dtype=np.float64
            ),
        }

    def mujoco_handles(self) -> tuple[Any, Any] | None:
        """Return whatever was configured on the dataclass field."""
        return self.handles

    def task_success(self) -> bool | None:
        """Return the configured task-success verdict (SimRollout extension).

        Side-effect free apart from the read counter, mirroring the real
        adapter's contract: reading the predicate must never step physics
        or latch a terminal.
        """
        self.task_success_calls += 1
        if self.task_success_error is not None:
            raise self.task_success_error
        return self.task_success_value


class GroupStepFakeSimEnv(FakeSimEnv):
    """A ``FakeSimEnv`` whose backend steps a whole slot group at once.

    Implements the optional ``SimRollout.step_action_group`` extension the HAL
    prefers for a group it cannot pack into one env vector (a BODY_TWIST slot):
    one ``step`` of zeros, so the HAL's commit path runs exactly once per group.
    """

    def step_action_group(self, actions: list[Action]) -> StepResult:
        """Step once for the whole group; the slot payloads are not packed."""
        del actions
        return self.step(np.zeros(self.action_dim, dtype=np.float32))


@dataclass
class RobosuiteJawFakeSimEnv(FakeSimEnv):
    """A ``FakeSimEnv`` whose gripper slot drives robosuite's real ``PandaGripper``.

    The jaw is robosuite's own: ``step`` hands the env vector's last slot (the gripper,
    in the packer's robosuite layout) to ``PandaGripper.format_action``, which integrates
    ``current_action`` by ``0.2 * sign(command)`` per step, as the composite controller does
    on RoboCasa / LIBERO. The gripper sits where robosuite keeps it
    (``env.robots[i].gripper[arm]``), and ``reset`` builds a new one, as robosuite's hard
    reset re-loads the model. ``held_gripper_commands`` is the adapters' read
    (``openral_sim.backends._robosuite_jaw``).
    """

    robots: list[Any] = field(default_factory=list)

    def __post_init__(self) -> None:
        """Load robosuite's gripper model (``pytest.importorskip("robosuite")`` first)."""
        self._new_gripper()

    def _new_gripper(self) -> None:
        from types import SimpleNamespace

        from robosuite.models.grippers.panda_gripper import PandaGripper

        self.robots = [SimpleNamespace(gripper={"right": PandaGripper()})]

    def reset(self, seed: int | None = None) -> dict[str, Any]:
        """Reset, re-loading the gripper model like robosuite's hard reset."""
        self._new_gripper()
        return super().reset(seed)

    def step(self, action: np.ndarray[Any, np.dtype[np.float32]]) -> StepResult:
        """Integrate the gripper slot in robosuite's gripper, then record the step."""
        self.robots[0].gripper["right"].format_action(np.asarray(action, dtype=np.float64)[-1:])
        return super().step(action)

    def held_gripper_commands(self) -> list[float] | None:
        """The gripper target robosuite holds, read as the real adapters read it."""
        from openral_sim.backends._robosuite_jaw import held_gripper_commands

        return held_gripper_commands(self)
