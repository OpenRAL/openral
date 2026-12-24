"""``grocery_store``: upstream's grocery-pick-lift task on upstream's OpenAMRobot 2.0.

The world is ``compose_openamrobot_v2_grocery_store_mjcf`` (the grocery store of
openamr-upperbody-sw #169 around ``openamrobot_v2_upstream``, upstream's robot and
cameras) and the robot is the OpenAMRobot 2.0 twin's own rollout
(``openral_hal.openamrobot_v2``), so an action is one target per
``robots/openamrobot_v2_upstream/robot.yaml`` joint (20: the three measured base joints,
the lift, then each arm's seven joints and gripper), applied for one 30 Hz control
period. The base joints are unactuated: their targets are ignored.

The task is upstream's (embodied-ai ``gym/config/tasks/grocery-pick-lift/task.yaml``):
the product starts in the tote at a pose drawn from upstream's start region (or the
pinned ``product_pose``), and an episode succeeds once the product has been held for
``hold_s`` without a break. Held means both fingers of one hand touch it, it touches
nothing outside the robot, and its lowest point is ``lift_height_m`` above where it
started. Upstream's prohibited-collision failures are not judged here.
"""

from __future__ import annotations

import contextlib
import math
import os
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import NDArray
from openral_core.exceptions import ROSConfigError
from pydantic import BaseModel, ConfigDict, Field

from openral_sim.registry import SCENES
from openral_sim.rollout import StepResult, render_named_rgb_mujoco, sim_time_ns_from_mujoco_handles

if TYPE_CHECKING:
    import mujoco
    from openral_core import SceneSpec, SimEnvironment, TaskSpec
    from openral_hal.mujoco_twin import MujocoTwinRollout

    from openral_sim.rollout import Observation

__all__ = ["GroceryStoreOptions", "build_grocery_store_scene"]

_PRODUCT = "target_product"
_FINGERS = {
    "left": ("openarm_left_ee_link1", "openarm_left_ee_link2"),
    "right": ("openarm_right_ee_link1", "openarm_right_ee_link2"),
}
# Upstream's cameras in model order: the Gym renders every one.
_DEFAULT_CAMERAS = ("base_camera", "head_camera", "left_wrist_camera", "right_wrist_camera")
_DEFAULT_MAX_STEPS = 600  # upstream's max_episode_s 20 s at 30 Hz


class GroceryStoreOptions(BaseModel):
    """``scene.backend_options`` of ``grocery_store``; defaults are upstream's.

    Attributes:
        product_pose: ``[x, y, z, qw, qx, qy, qz]`` world start pose of the product
            (an upstream scenario's ``object_pose``); ``None`` draws one per episode
            from the start region below, seeded by the episode seed.
        nominal_position: Start-region centre (upstream's sampler ``nominal_position``).
        x_offset: Uniform x offset range from the centre, m.
        y_offset: Uniform y offset range from the centre, m.
        yaw: Uniform yaw range, rad.
        lift_height_m: How far the product's lowest point must rise, m.
        hold_s: How long it must be held without a break, s.
        settle_s: Physics run at reset before the first observation, s.
    """

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    product_pose: tuple[float, float, float, float, float, float, float] | None = None
    nominal_position: tuple[float, float, float] = (0.75, 0.16, 0.895)
    x_offset: tuple[float, float] = (-0.005, 0.03)
    y_offset: tuple[float, float] = (-0.11, 0.01)
    yaw: tuple[float, float] = (-0.2618, 0.2618)
    lift_height_m: float = Field(default=0.03, gt=0.0)
    hold_s: float = Field(default=1.0, gt=0.0)
    settle_s: float = Field(default=0.4, ge=0.0)


class _GroceryStoreRollout:
    """The twin's rollout plus the task: start pose, held count and success."""

    def __init__(
        self,
        *,
        scene: SceneSpec,
        task: TaskSpec,
        twin: MujocoTwinRollout,
        options: GroceryStoreOptions,
        cameras: tuple[str, ...],
        height: int,
        width: int,
        max_steps: int,
        seed: int,
    ) -> None:
        import mujoco as mj  # reason: optional sim-only dep

        self.scene, self.task, self._twin, self.options = scene, task, twin, options
        self._cameras, self._height, self._width = cameras, height, width
        self._max_steps = max_steps
        self._rng = np.random.default_rng(seed)
        self._renderer: Any = None
        self._images: dict[str, NDArray[np.uint8]] = {}
        self._images_time = -1.0  # sim time (s) they show
        model, _ = self.mujoco_handles()
        body = model.body(_PRODUCT)
        self._product = int(body.id)
        self._product_qpos = int(model.jnt_qposadr[model.body_jntadr[body.id]])
        self._product_qvel = int(model.jnt_dofadr[model.body_jntadr[body.id]])
        self._product_geom = int(mj.mj_name2id(model, mj.mjtObj.mjOBJ_GEOM, f"{_PRODUCT}_geom"))
        self._robot_root = int(model.body_rootid[model.body("base_footprint").id])
        self._fingers = {
            side: frozenset(int(model.body(n).id) for n in names)
            for side, names in _FINGERS.items()
        }
        self._tick_s = twin.sim_dt_per_tick_s or 1.0 / 30.0
        self._settle_steps = round(options.settle_s / float(model.opt.timestep))
        self._start_low = 0.0
        self._held_since: float | None = None  # sim time (s)
        self._held_s = 0.0  # held without a break up to the last tick
        self._judged_at = 0.0  # sim time (s) of the last judgement
        self._steps = 0

    @property
    def action_dim(self) -> int:
        """One target per manifest joint (``robots/openamrobot_v2_upstream/robot.yaml``)."""
        return self._twin.action_dim

    def reset(self, seed: int | None = None) -> Observation:
        """Reset the twin, place the product, let it settle, and observe."""
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        self._twin.reset()
        model, data = self.mujoco_handles()
        q, v = self._product_qpos, self._product_qvel
        data.qpos[q : q + 7] = self._start_pose()
        data.qvel[v : v + 6] = 0.0
        import mujoco as mj  # reason: optional sim-only dep

        mj.mj_forward(model, data)
        self._twin.advance(self._settle_steps)
        data.time = self._judged_at = 0.0
        self._start_low = self._lowest_z()
        self._held_since, self._held_s = None, 0.0
        self._steps = 0
        return self._observation()

    def step(self, action: NDArray[np.float32]) -> StepResult:
        """Apply one target row for one control period, then judge the task."""
        row = np.array(action, dtype=np.float64).reshape(-1)  # a copy: base slots get replaced
        if row.shape != (self.action_dim,) or not np.all(np.isfinite(row)):
            raise ROSConfigError(
                f"grocery_store expects {self.action_dim} finite joint targets "
                f"(robots/openamrobot_v2_upstream/robot.yaml joint order); got shape {row.shape}"
            )
        # The base joints are unactuated and the twin refuses a base target off its
        # measured pose, so the row's base slots are ignored: replaced by the measurement.
        row[:3] = self._twin.read_joint_state().position[:3]
        self._twin.step([float(x) for x in row])
        self._steps += 1
        self._judge_hold()
        success = self.task_success()
        info: dict[str, Any] = {
            "lift_m": self._lowest_z() - self._start_low,
            "held_s": self._held_s,
        }
        if self.task.success_key is not None:
            info[self.task.success_key] = success
        return StepResult(
            observation=self._observation(),
            reward=1.0 if success else 0.0,
            terminated=success,
            truncated=self._steps >= self._max_steps,
            info=info,
        )

    def idle_step(self, wall_dt_s: float | None = None) -> bool:
        """A tick with no command: the twin holds its last targets (``SimAttachedHAL``).

        Without it the idle tick steps a zero row, and zero arm targets drive the hands
        down into the robot's tote floors. The hold goes on, or ends, as in ``step``: it is
        judged every control period, so a break inside a longer tick is not missed.
        """
        from openral_hal.mujoco_twin import _IDLE_STEP_CAP  # reason: lazy heavy import

        if self._twin.model is None:
            return False
        dt = float(self._twin.model.opt.timestep)
        left = max(1, min(_IDLE_STEP_CAP, round((wall_dt_s or 0.0) / dt)))
        period = max(1, round(self._tick_s / dt))
        while left > 0:
            steps = min(period, left)
            self._twin.idle_step(steps * dt)
            self._judge_hold()
            left -= steps
        return True

    def read_images(self) -> dict[str, NDArray[np.uint8]]:
        """The current state's frames (``SimAttachedHAL``); ``{}`` once the twin is closed.

        An idle tick moves the physics but returns no observation, so its frames are
        rendered here, on demand. A state that was already rendered is not again.
        """
        if self._twin.data is None:
            return {}
        if float(self._twin.data.time) != self._images_time:
            self._render_cameras()
        return dict(self._images)

    def task_success(self) -> bool:
        """Live verdict: the product has been held ``hold_s`` up to now."""
        return self._held_since is not None and self._held_s >= self.options.hold_s - 1e-6

    def render(self) -> NDArray[np.uint8] | None:
        first = self._images.get(self._cameras[0])
        return None if first is None else first.copy()

    def close(self) -> None:
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
        self._twin.close()

    def mujoco_handles(self) -> tuple[mujoco.MjModel, mujoco.MjData]:
        """The twin's live model and data (``openral sim run --view``)."""
        model, data = self._twin.model, self._twin.data
        if model is None or data is None:
            raise ROSConfigError("grocery_store: the twin is closed")
        return model, data

    def sim_time_ns(self) -> int | None:
        """Episode sim time in ns; rewinds to 0 at ``reset``."""
        return sim_time_ns_from_mujoco_handles(self.mujoco_handles())

    def _start_pose(self) -> list[float]:
        o = self.options
        if o.product_pose is not None:
            return list(o.product_pose)
        x, y, z = o.nominal_position
        half = float(self._rng.uniform(*o.yaw)) / 2.0
        return [
            x + float(self._rng.uniform(*o.x_offset)),
            y + float(self._rng.uniform(*o.y_offset)),
            z,
            math.cos(half),
            0.0,
            0.0,
            math.sin(half),
        ]

    def _lowest_z(self) -> float:
        """The product box's lowest corner height, m."""
        model, data = self.mujoco_handles()
        g = self._product_geom
        rot = data.geom_xmat[g].reshape(3, 3)
        return float(data.geom_xpos[g][2] - np.abs(rot[2]) @ model.geom_size[g])

    def _judge_hold(self) -> None:
        """Start, continue or end the hold on the state physics has just reached.

        The slice a hold is first seen in counts as held, as upstream counts its held steps,
        but never for more than one control period, nor for more than physics advanced.
        """
        _, data = self.mujoco_handles()
        now, last = float(data.time), self._judged_at
        self._judged_at = now
        if not self._is_held():
            self._held_since, self._held_s = None, 0.0
            return
        if self._held_since is None:
            self._held_since = max(last, now - self._tick_s)
        self._held_s = now - self._held_since

    def _is_held(self) -> bool:
        model, data = self.mujoco_handles()
        touching: set[int] = set()
        for c in data.contact[: data.ncon]:
            b1, b2 = int(model.geom_bodyid[c.geom1]), int(model.geom_bodyid[c.geom2])
            if self._product in (b1, b2):
                touching.add(b2 if b1 == self._product else b1)
        if any(int(model.body_rootid[b]) != self._robot_root for b in touching):
            return False  # resting on the tote / shelf, not carried
        grasped = any(fingers <= touching for fingers in self._fingers.values())
        return grasped and self._lowest_z() - self._start_low >= self.options.lift_height_m

    def _render_cameras(self) -> None:
        model, data = self.mujoco_handles()
        images: dict[str, NDArray[np.uint8]] = {}
        for name in self._cameras:
            self._renderer, images[name] = render_named_rgb_mujoco(
                self._renderer, model, data, name, height=self._height, width=self._width
            )
        self._images, self._images_time = images, float(data.time)

    def _observation(self) -> Observation:
        self._render_cameras()
        state = self._twin.read_joint_state()
        return {
            "images": dict(self._images),
            "state": np.asarray(state.position, dtype=np.float32),
            "task": self.task.instruction,
        }


@SCENES.register(
    "grocery_store",
    fixed_robot="openamrobot_v2_upstream",
    options_model=GroceryStoreOptions,
    sequential_init=True,  # openral_hal._base pulls transformers
    sim_clock=True,
)
def build_grocery_store_scene(env_cfg: SimEnvironment) -> _GroceryStoreRollout:
    """Build the grocery-pick-lift rollout on the OpenAMRobot 2.0 twin.

    Raises:
        ROSConfigError: Bad ``backend_options``, no ``openamrobot_v2_upstream`` manifest, or a
            requested camera the model lacks.
    """
    import mujoco as mj  # reason: optional sim-only dep
    from openral_hal._mujoco_arm import MujocoArmHAL  # reason: lazy heavy import
    from openral_hal._openamrobot_v2_assets import (  # reason: lazy heavy import
        compose_openamrobot_v2_grocery_store_mjcf,
    )
    from openral_hal.openamrobot_v2 import _OpenAMRobotV2Twin  # reason: lazy heavy import

    from openral_sim.factory import make_robot  # reason: import cycle

    options = GroceryStoreOptions.model_validate(env_cfg.scene.backend_options or {})
    description = make_robot(env_cfg)
    if description is None or description.name != "openamrobot_v2_upstream":
        raise ROSConfigError(
            "grocery_store needs the openamrobot_v2_upstream manifest, got "
            f"{None if description is None else description.name!r}"
        )
    xml, meshdir = compose_openamrobot_v2_grocery_store_mjcf(
        product_pose=list(options.product_pose) if options.product_pose else None
    )
    # A file of this build's own, next to meshdir so the twin's relative mesh paths
    # resolve; the loaded model keeps no reference to it.
    fd, path = tempfile.mkstemp(prefix="grocery_store_", suffix=".xml", dir=Path(meshdir).parent)
    try:
        with os.fdopen(fd, "w") as fh:
            fh.write(xml)
        twin = _OpenAMRobotV2Twin(
            description, **MujocoArmHAL._sim_kwargs_for(description, mjcf_path_override=path)
        )
        twin.reset()  # loads
    finally:
        with contextlib.suppress(OSError):  # reason: a leftover file is harmless
            os.unlink(path)
    assert twin.model is not None
    cameras = tuple(env_cfg.scene.cameras or _DEFAULT_CAMERAS)
    have = {mj.mj_id2name(twin.model, mj.mjtObj.mjOBJ_CAMERA, i) for i in range(twin.model.ncam)}
    missing = [c for c in cameras if c not in have]
    if missing:
        twin.close()
        raise ROSConfigError(f"grocery_store: no camera {missing}; the model has {sorted(have)}")
    return _GroceryStoreRollout(
        scene=env_cfg.scene,
        task=env_cfg.task,
        twin=twin,
        options=options,
        cameras=cameras,
        height=int(env_cfg.scene.observation_height or 480),
        width=int(env_cfg.scene.observation_width or 640),
        max_steps=int(env_cfg.task.max_steps or _DEFAULT_MAX_STEPS),
        seed=int(env_cfg.seed or 0),
    )
