"""SimRunner — per-step ``InferenceRunner`` for the simulation runtime.

Sim and hardware share one tick semantic — one inference step per tick.
``DeployRunner`` ticks at e.g. 30 Hz on a real robot; ``SimRunner``
ticks as fast as the env + policy let it, with each tick advancing one
``env.step``. Episodes are a derived view: SimRunner accumulates per-tick
data into a private buffer and emits an ``EpisodeResult`` whenever the
env terminates / truncates or the per-episode step budget is reached.
"""

from __future__ import annotations

import contextlib
import os
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np
import structlog
from numpy.typing import NDArray
from openral_core import (
    DeadlineOverrunPolicy,
    TickResult,
    required_vla_camera_slots,
    sensor_name_to_slot,
)
from openral_core.exceptions import ROSConfigError
from openral_observability import metrics as ral_metrics
from openral_observability import semconv
from openral_runner.base import InferenceRunnerBase
from opentelemetry import trace

from openral_sim.factory import (
    _MOCK_POLICY_IDS,
    check_policy_license,
    make_env,
    make_policy,
    make_robot,
)
from openral_sim.policy import policy_needs_observation_next
from openral_sim.rollout import (
    DEFAULT_SUCCESS_KEY,
    ROBOT_CONTACTS_INFO_KEY,
    EpisodeResult,
    env_action_dim,
    fold_robot_contacts,
)

if TYPE_CHECKING:
    from collections.abc import Mapping

    from openral_core import RobotDescription, RSkillManifest, SimEnvironment
    from openral_dataset import RolloutRecorder
    from openral_rskill._policy_io import PolicyIOCodec

    from openral_sim.policy import PolicyAdapter
    from openral_sim.rollout import Observation, SimRollout


__all__ = ["SimRunner"]


def _tracer() -> trace.Tracer:
    # Per-call resolution — caching at module import binds to whichever
    # TracerProvider was global at import time and silently swallows
    # spans after a provider swap (matches the world-state aggregator
    # fix in the OTel rollout branch).
    return trace.get_tracer("openral_sim.sim_runner")


_log = structlog.get_logger(__name__)
_VIDEO_FRAMES_INFO_KEY = "_openral_video_frames"
# In-memory world-frame cap for record_video (see _EpisodeBuffer.frame_stride):
# 8192 frames ≈ 1.2 GiB at the 224² frames of the longest-episode backend
# (BEHAVIOR). Episodes shorter than the cap — every LIBERO / MetaWorld /
# RoboCasa / RoboTwin protocol — capture every frame exactly as before.
_VIDEO_FRAME_CAP = 8192
# Frames on demand (an env with ``set_frames_next_step``, i.e. Isaac): the video is
# rendered at this rate, the policy's observation only when it infers.
_ON_DEMAND_VIDEO_HZ = 10.0
_IMAGE_NDIM = 3
_GRAYSCALE_CHANNELS = 1
_RGB_CHANNELS = 3
_RGBA_CHANNELS = 4


def _append_adapter_video_frames(
    target: list[NDArray[np.uint8]],
    payload: object,
) -> None:
    """Append adapter-provided intra-step frames to the episode video buffer."""
    if payload is None:
        return
    if not isinstance(payload, list):
        _log.warning(
            "adapter_video_frames_invalid",
            reason="payload_not_list",
            payload_type=type(payload).__name__,
        )
        return
    for frame in payload:
        arr = np.asarray(frame, dtype=np.uint8)
        if arr.ndim != _IMAGE_NDIM or arr.shape[2] not in (
            _GRAYSCALE_CHANNELS,
            _RGB_CHANNELS,
            _RGBA_CHANNELS,
        ):
            _log.warning(
                "adapter_video_frame_invalid",
                shape=tuple(arr.shape),
                dtype=str(arr.dtype),
            )
            continue
        if arr.shape[2] == _GRAYSCALE_CHANNELS:
            arr = np.repeat(arr, _RGB_CHANNELS, axis=2)
        elif arr.shape[2] == _RGBA_CHANNELS:
            arr = arr[:, :, :_RGB_CHANNELS]
        target.append(np.ascontiguousarray(arr, dtype=np.uint8))


def _dump_obs_for_step(
    *,
    tick: int,
    obs: Any,
    raw_policy_action: Any,
    prompt: str,
) -> None:
    """Debug-only side-by-side dump matching rskill_runner_node's pickle.

    Activated by ``OPENRAL_DUMP_OBS_TICK`` (comma-separated tick indices,
    1-based to match the skill_runner log). Output dir from
    ``OPENRAL_DUMP_OBS_PATH`` (defaults to ``/tmp/openral_obs_dump``).
    Writes ``simrun_tick<NN>.pkl`` + per-camera ``simrun_tick<NN>_camera<key>.npy``
    so a ``deploy_sim`` pickle (named ``<rskill>_tickNN.pkl``) and a
    ``sim run`` pickle for the same tick can be diffed directly.

    Same shape as ``_PolicyAdapterSkill._dump_obs_to_disk`` in
    ``packages/openral_rskill_ros/openral_rskill_ros/rskill_runner_node.py``.
    Failures swallowed — never load-bearing.
    """
    raw = os.environ.get("OPENRAL_DUMP_OBS_TICK", "").strip()
    if not raw:
        return
    ticks = {int(t) for t in raw.split(",") if t.strip().isdigit()}
    if tick not in ticks:
        return
    import pickle  # reason: defer; debug-only
    from pathlib import Path

    try:
        root = Path(os.environ.get("OPENRAL_DUMP_OBS_PATH", "/tmp/openral_obs_dump"))
        root.mkdir(parents=True, exist_ok=True)
        stem = f"simrun_tick{tick:04d}"
        images = obs.get("images") if isinstance(obs, dict) else None
        image_shapes: dict[str, tuple[int, ...]] = {}
        if isinstance(images, dict):
            for k, v in images.items():
                arr = np.asarray(v)
                image_shapes[str(k)] = tuple(arr.shape)
                np.save(root / f"{stem}_camera{k}.npy", arr)
        state = obs.get("state") if isinstance(obs, dict) else None
        payload = {
            "tick": tick,
            "source": "sim_run",
            "prompt": prompt,
            "obs_state": np.asarray(state) if state is not None else None,
            "raw_policy_action": np.asarray(raw_policy_action),
            "image_keys": sorted(image_shapes.keys()),
            "image_shapes": image_shapes,
        }
        with (root / f"{stem}.pkl").open("wb") as f:
            pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)
        print(
            f"[sim_runner] obs_dump tick={tick} wrote {root / f'{stem}.pkl'} + "
            f"{len(image_shapes)} camera npy(s)",
            flush=True,
        )
    except Exception as exc:  # reason: debug dump never load-bearing
        print(f"[sim_runner] obs_dump tick={tick} failed: {exc!r}", flush=True)


def _resolve_step_instruction(
    *,
    instruction_override: str | None,
    obs_task: object,
    task_instruction: str,
) -> str:
    """Pick the natural-language instruction handed to the policy each step.

    Three candidate sources, in strict precedence order:

    1. ``instruction_override`` — the user's explicit ``--instruction`` CLI
       flag (``None`` when not passed). Always wins, even over a scene's
       per-episode language (CLAUDE.md §1.4 — explicit beats implicit).
    2. ``obs["task"]`` — the env's per-episode language, when the scene
       adapter populated it with a non-empty ``str``. RoboCasa interpolates
       the *sampled* object name here, so it is genuinely more correct than
       the static YAML for those scenes.
    3. ``task_instruction`` — the static YAML ``task.instruction`` fallback.

    Args:
        instruction_override: Explicit CLI override, or ``None``.
        obs_task: ``obs.get("task")``; only honoured when a non-blank ``str``.
        task_instruction: The static ``TaskSpec.instruction`` fallback.

    Returns:
        The instruction string to prompt the policy with this step.

    Example:
        >>> _resolve_step_instruction(
        ...     instruction_override="pick the orange juice",
        ...     obs_task="pick the milk",
        ...     task_instruction="",
        ... )
        'pick the orange juice'
    """
    if instruction_override is not None and instruction_override.strip():
        return instruction_override
    if isinstance(obs_task, str) and obs_task.strip():
        return obs_task
    return task_instruction


def _policy_scene_cameras(
    scene_cameras: list[str],
    description: RobotDescription | None,
    manifest: RSkillManifest | None,
) -> tuple[list[str], dict[str, str]]:
    """Camera keys the policy is built on, plus the obs rekey (scene name -> slot).

    Mirrors the deploy chain so ``image_preprocessing.aliases`` (slot-keyed)
    means the same thing under ``openral sim run``:

    * every ``scene.cameras`` entry is a robot RGB sensor name -> the policy
      gets their VLA slots (``sensor_name_to_slot``) and each obs is rekeyed;
    * ``scene.cameras`` is empty -> the rSkill's required slots on this robot
      (``required_vla_camera_slots``, what deploy feeds). The env keeps
      emitting its own keys (LIBERO: ``camera1`` / ``camera2``);
    * otherwise (scene names the robot does not declare) -> unchanged.

    Example:
        >>> from openral_core import RobotDescription
        >>> desc = RobotDescription.from_yaml("robots/aloha_agilex/robot.yaml")
        >>> _policy_scene_cameras(["top", "wrist_left"], desc, None)
        (['camera1', 'camera2'], {'top': 'camera1', 'wrist_left': 'camera2'})
    """
    if not scene_cameras:
        if manifest is None or description is None:
            return [], {}
        return list(required_vla_camera_slots(manifest, description)), {}
    name_to_slot = sensor_name_to_slot(description)
    if not all(cam in name_to_slot for cam in scene_cameras):
        return list(scene_cameras), {}
    rekey = {cam: name_to_slot[cam] for cam in scene_cameras if name_to_slot[cam] != cam}
    return [name_to_slot[cam] for cam in scene_cameras], rekey


def _rekey_obs_images(obs: Observation, rekey: dict[str, str]) -> Observation:
    """Return ``obs`` with ``images`` rekeyed scene-name -> VLA slot (renamed keys win)."""
    images = obs.get("images") if rekey and isinstance(obs, dict) else None
    if not isinstance(images, dict):
        return obs
    out = {k: v for k, v in images.items() if k not in rekey}
    out.update({rekey[k]: v for k, v in images.items() if k in rekey})
    return {**obs, "images": out}


def _count_policy_input_cameras(policy: object, env_cfg: SimEnvironment) -> int:
    """Best-effort count of distinct camera streams consumed by the policy."""
    camera_keys = getattr(policy, "_camera_keys", None)
    if isinstance(camera_keys, (list, tuple)) and camera_keys:
        return len(camera_keys)
    cam_keys = env_cfg.vla.extra.get("camera_keys")
    if isinstance(cam_keys, (list, tuple)) and cam_keys:
        return len(cam_keys)
    return 1


@dataclass
class _EpisodeBuffer:
    """Per-episode accumulation buffer used by ``SimRunner``.

    Mirrors the lists ``run_episode`` used to materialise locally, but as
    an instance owned by the runner so it survives between ``_tick_impl``
    calls. Reset on each episode boundary by ``SimRunner._finalize_episode``.
    """

    latencies: list[float] = field(default_factory=list)
    frames: list[NDArray[np.uint8]] = field(default_factory=list)
    # Bounded world-frame capture: when ``frames`` reaches the runner's cap the
    # kept set is halved and the capture stride doubles, so memory stays
    # O(cap) while the video still covers the whole episode (coarser time
    # base). Only very long episodes (BEHAVIOR's multi-ten-thousand-step caps)
    # ever hit this; LIBERO/RoboCasa-length episodes are unaffected.
    frame_stride: int = 1
    frame_tick: int = 0
    # Aligned with ``frames``: the placement grade of the step before each frame.
    frame_grades: list[tuple[str, float] | None] = field(default_factory=list)
    grade: tuple[str, float] | None = None
    final_info: dict[str, Any] = field(default_factory=dict)
    vla_input_frames: list[NDArray[np.uint8]] = field(default_factory=list)
    joint_positions: list[NDArray[np.float32]] = field(default_factory=list)
    actions: list[NDArray[np.float32]] = field(default_factory=list)
    total_reward: float = 0.0
    max_step_reward: float = float("-inf")
    success: bool = False
    steps_done: int = 0
    budget_violations: int = 0
    # (link, other_prim) -> episode contact record (``fold_robot_contacts``).
    contacts: dict[tuple[str, str], dict[str, Any]] = field(default_factory=dict)

    def cap_video_frames(self) -> None:
        """Keep frame grades aligned while bounding all video capture paths."""
        while len(self.frames) >= _VIDEO_FRAME_CAP:
            self.frames = self.frames[1::2]
            self.frame_grades = self.frame_grades[1::2]
            self.frame_stride *= 2

    @property
    def has_data(self) -> bool:
        """True if at least one step has been accumulated."""
        return self.steps_done > 0


class SimRunner(InferenceRunnerBase):
    """One-tick = one-env-step ``InferenceRunner`` for sim rollouts.

    Drives a single (robot × scene × task × VLA) ``SimEnvironment``
    for ``env_cfg.n_episodes`` episodes. Each call to ``tick``
    advances by one tick of one of two flavours:

      * **Reset tick** — emitted at the start of each episode (and once
        more after a terminated / truncated step). Calls ``env.reset``
        and ``policy.reset``, finalises the previous ``EpisodeResult``
        if any, and returns a ``TickResult`` with
        ``action_applied=False`` and ``inference_ms == 0.0``.
      * **Step tick** — runs ``policy.step`` + ``env.step``. Records
        latency, reward, ``terminated`` / ``truncated``, and (when
        ``env_cfg.record_video`` is set) the rendered frame, VLA input
        frame, joint state, and action. When the env signals termination
        the next tick will be a reset tick.

    ``_should_terminate`` returns ``True`` once ``n_episodes``
    EpisodeResults have been emitted, so callers can pass an upper-bound
    ``max_ticks`` (typically ``n_episodes * (max_steps + 1)``) and rely
    on the hook for the real stop condition.

    Args:
        env_cfg: Validated ``openral_core.SimEnvironment``.
        view: Open a passive ``mujoco.viewer`` window during the rollout.
            Only valid for MuJoCo-backed scenes that expose
            ``mujoco_handles()``.
        strict_view: When ``view`` is True and the env adapter does not
            expose ``mujoco_handles()``, raise ``ROSConfigError``
            instead of warning and continuing offscreen.
        deadline_overrun_policy: Forwarded to the base class. Defaults to
            WARN since sim rollouts are not real-time.

    Attributes:
        episode_results: One ``EpisodeResult`` per completed episode,
            populated as ticks complete.
        manifest: The validated rSkill manifest, or ``None`` for mock
            policies that carry no weights.
    """

    episode_results: list[EpisodeResult]
    manifest: RSkillManifest | None

    def __init__(
        self,
        env_cfg: SimEnvironment,
        *,
        view: bool = False,
        strict_view: bool = False,
        instruction_override: str | None = None,
        deadline_overrun_policy: DeadlineOverrunPolicy = DeadlineOverrunPolicy.WARN,
        recorder: RolloutRecorder | None = None,
    ) -> None:
        """Build the runner; defer env / policy construction to ``activate``.

        Args:
            env_cfg: Validated ``openral_core.SimEnvironment``.
            view: Open a passive ``mujoco.viewer`` window during the rollout.
            strict_view: Raise on missing viewer handles instead of warning.
            instruction_override: An explicit ``--instruction`` CLI value that
                must win over a scene's per-episode ``obs["task"]`` language
                (for example, RoboCasa sampled object).
                ``None`` when the user passed nothing — the env/YAML language
                then takes over. See ``_resolve_step_instruction``.
            deadline_overrun_policy: Forwarded to the base class.
            recorder: Optional ``openral_dataset.RolloutRecorder``.
                When set, per-step state / images / action plus episode
                boundaries are fanned out to the recorder's sinks in
                addition to the existing ``_EpisodeBuffer``. The
                buffer drives the in-memory video / json / benchmark
                pipeline; the recorder drives the durable LeRobotDataset
                v3 path. The two are additive — the recorder is never
                a substitute for the buffer.
        """
        # Sim rollouts run as fast as policy + env permit; rate_hz only
        # parameterises the base class' deadline machinery. 1000 Hz keeps
        # the period at 1 ms so a single env.step never naturally
        # over-runs the deadline (deadline policy is WARN by default
        # anyway).
        super().__init__(
            rate_hz=1000.0,
            deadline_overrun_policy=deadline_overrun_policy,
            runner_name=f"sim_runner:{env_cfg.scene.id}:{env_cfg.task.id}",
            save_dir=env_cfg.save_dir,
        )
        self._env_cfg = env_cfg
        self._view = view
        self._strict_view = strict_view
        self._instruction_override = instruction_override
        self._recorder = recorder

        # Lifecycle state. Initialised properly in activate() so the runner
        # can be re-used across runs.
        self.episode_results = []
        self.manifest = None
        self._env: SimRollout | None = None
        self._policy: PolicyAdapter | None = None
        self._obs: Observation = {}
        # Scene camera name -> VLA slot, applied to every obs (see `_policy_scene_cameras`).
        self._image_rekey: dict[str, str] = {}
        # Policy<->robot codec the runner applies itself, on a ``robot_unit_io``
        # scene only (see `_runner_policy_codec`); None = obs/actions pass verbatim.
        self._codec: PolicyIOCodec | None = None
        self._viewer: Any = None
        # True when the scene adapter draws its own window inside env.step /
        # env.reset (e.g. gym_pusht with render_mode="human"). Suppresses
        # the lazy mujoco-viewer-open path in _reset_tick.
        self._intrinsic_viewer: bool = False
        self._frame_dt_s: float | None = None
        self._episode_idx = 0
        self._step_idx = 0
        self._needs_reset = True
        self._buf = _EpisodeBuffer()
        self._budget_ms: float | None = None
        self._run_span_ctx: Any = None
        # Tracks whether the current episode is currently "open" on the
        # recorder. The recorder requires an explicit episode_start before
        # record_frame and episode_end at the boundary; we mirror the
        # _EpisodeBuffer.has_data state here.
        self._recorder_episode_open: bool = False

    # ── Lifecycle ───────────────────────────────────────────────────────────

    def activate(self) -> None:
        """Validate the manifest, build env + policy, and arm the first reset tick.

        ``make_env`` (MuJoCo XML compile / dataset prefetch — ~30–60 s on
        LIBERO / RoboCasa) and ``make_policy`` (PaliGemma 3.4B graph
        allocation + NF4 quantization — ~100–150 s on π0.5) are independent:
        both only read the immutable ``SimEnvironment`` and share no
        mutable state. By default they run concurrently on a 2-worker
        ``ThreadPoolExecutor`` (the GIL is released by MuJoCo C calls and
        the torch / safetensors load path), so the wall-clock for
        ``activate`` collapses to ``max(env_ms, policy_ms)`` instead
        of their sum. See GH-134.

        Set ``OPENRAL_SIM_SEQUENTIAL_INIT=1`` to force the legacy
        sequential path (debugging, profiling, or when interleaved logs
        would obscure a root cause).

        Exceptions from either side propagate verbatim — no silent retry,
        no swallowed traceback. If the policy build raises while the env
        build is still running, the env future is left to finish on the
        worker thread (cancellation of a started future is a no-op in
        Python's executor model) and the env is then closed.
        """
        # Validate before the (expensive) env / policy build so misconfigs
        # fail fast without burning GPU time.
        self.manifest, self._env_cfg = _check_rskill_compatibility(self._env_cfg)
        self._codec = _runner_policy_codec(
            self.manifest, make_robot(self._env_cfg), str(self._env_cfg.scene.id)
        )
        # SAPIEN-backed scenes (simpler-env/ManiSkill3) need `render_mode`
        # ='human' at gym.make() time to build a live viewer instead of an
        # offscreen target; the SCENES factory only sees `env_cfg`, so the
        # flag is published via an env var scoped to the build window.
        # MuJoCo adapters ignore it (viewer opens lazily on first reset).
        prev_view_env = os.environ.get(_VIEW_ENV)
        if self._view:
            os.environ[_VIEW_ENV] = "1"
        # The policy sees VLA slots, like `deploy sim` / `deploy run`; the env
        # keeps rendering under the scene's own camera names and each obs is
        # rekeyed to slots in `_reset_tick` / `_step_tick`.
        policy_cameras, self._image_rekey = _policy_scene_cameras(
            list(self._env_cfg.scene.cameras), make_robot(self._env_cfg), self.manifest
        )
        policy_cfg = self._env_cfg
        if policy_cameras != list(self._env_cfg.scene.cameras):
            _log.info(
                "sim_policy_cameras_slotted",
                scene_cameras=list(self._env_cfg.scene.cameras),
                policy_cameras=policy_cameras,
            )
            policy_cfg = self._env_cfg.model_copy(
                update={"scene": self._env_cfg.scene.model_copy(update={"cameras": policy_cameras})}
            )
        try:
            self._env, self._policy = _build_env_and_policy(self._env_cfg, policy_cfg)
        finally:
            if prev_view_env is None:
                os.environ.pop(_VIEW_ENV, None)
            else:
                os.environ[_VIEW_ENV] = prev_view_env
        self._viewer = None
        self._intrinsic_viewer = False
        self._frame_dt_s = None

        # Scenes whose engine draws its own window (gym_pusht via
        # render_mode="human") expose enable_intrinsic_viewer(); for
        # those the mujoco-viewer path in _reset_tick is bypassed.
        if self._view:
            enable_fn = getattr(self._env, "enable_intrinsic_viewer", None)
            if callable(enable_fn):
                enable_fn()
                self._intrinsic_viewer = True
        self._episode_idx = 0
        self._step_idx = 0
        self._needs_reset = True
        self._buf = _EpisodeBuffer()
        self.episode_results = []
        self._budget_ms = (
            self.manifest.latency_budget.per_chunk_ms if self.manifest is not None else None
        )

        # Held open until deactivate() so child ``rskill.tick`` spans from
        # the base class nest under it.
        self._run_span_ctx = _tracer().start_as_current_span(
            "sim.run",
            attributes={
                "robot.id": self._env_cfg.robot_id,
                "scene.id": self._env_cfg.scene.id,
                "task.id": self._env_cfg.task.id,
                "vla.id": self._env_cfg.vla.id,
                "vla.weights_uri": self._env_cfg.vla.weights_uri,
                "n_episodes": self._env_cfg.n_episodes,
                "seed": self._env_cfg.seed,
            },
        )
        self._run_span_ctx.__enter__()

        super().activate()

    def deactivate(self) -> None:
        """Finalise any trailing episode, close env + policy, idempotently."""
        # Flush partial episode (e.g. when max_ticks cut us short).
        if self._buf.has_data:
            self._finalize_episode()
        # If an episode opened on the recorder never reached
        # _finalize_episode (e.g. activate() succeeded but no ticks ran),
        # close it as a failure before finalising the recorder.
        if self._recorder is not None:
            if self._recorder_episode_open:
                with contextlib.suppress(ValueError, RuntimeError):
                    self._recorder.episode_end(success=False)
                self._recorder_episode_open = False
            try:
                self._recorder.finalize()
            except (ValueError, RuntimeError) as exc:
                _log.warning(
                    "rollout_recorder_finalize_failed",
                    error=str(exc),
                    error_type=type(exc).__name__,
                )
        if self._viewer is not None:
            self._viewer.close()
            self._viewer = None
        if self._policy is not None:
            self._policy.close()
            self._policy = None
        if self._env is not None:
            self._env.close()
            self._env = None
        if self._run_span_ctx is not None:
            self._run_span_ctx.__exit__(None, None, None)
            self._run_span_ctx = None
        super().deactivate()

    # ── Termination hook ────────────────────────────────────────────────────

    def _should_terminate(self) -> bool:
        """Stop once ``n_episodes`` EpisodeResults have been emitted."""
        return len(self.episode_results) >= self._env_cfg.n_episodes

    # ── Episode boundary overrides (sim no-ops) ──────────────────────────────
    #
    # SimRunner derives episode boundaries from the env's terminated /
    # truncated flags inside _reset_tick / _finalize_episode; the
    # RolloutRecorder is already driven there. The explicit
    # episode_start / episode_end API exists for DeployRunner. We
    # override them as no-ops on the sim runner so a higher-level driver
    # (e.g. a BT executor) can call the same method on either runner
    # uniformly without dispatching on type.

    def episode_start(self, task_string: str) -> int:
        """No-op on SimRunner: sim derives episodes from env signals.

        Returns the current ``_episode_idx`` so callers expecting an
        integer don't crash. The recorder is opened by `_reset_tick`,
        not by this method.
        """
        return self._episode_idx

    def episode_end(self, *, success: bool) -> None:
        """No-op on SimRunner: sim closes episodes inside `_finalize_episode`.

        Argument intentionally unused — sim's success flag comes from
        ``step_result.info[task.success_key]``, not from the caller.
        """
        _ = success

    def _on_deadline_overrun(self, result: TickResult) -> None:
        """Sim ticks intentionally ignore the base-class rate budget.

        ``DeployRunner`` ticks at a real-time cadence so deadline
        overruns matter — they mean the robot is starving on stale
        actions. Sim is not real-time: it runs as fast as the policy +
        env allow. The base class still enforces ``rate_hz`` because we
        share the loop, but the WARN logs would fire on every tick
        (env.step alone is well over 1 ms even on a tiny scene). When
        the caller explicitly opts into ``RAISE``, we still raise; for
        the default WARN, we no-op.
        """
        if self.deadline_overrun_policy == DeadlineOverrunPolicy.RAISE:
            super()._on_deadline_overrun(result)

    # ── Hot path ────────────────────────────────────────────────────────────

    def _tick_impl(self, tick_idx: int) -> TickResult:
        """Advance one tick: either reset the env or run policy.step + env.step."""
        assert self._env is not None, "SimRunner._tick_impl called before activate()"
        assert self._policy is not None
        if self._needs_reset:
            return self._reset_tick(tick_idx)
        return self._step_tick(tick_idx)

    # ── Reset tick ──────────────────────────────────────────────────────────

    def _policy_obs(self) -> Observation:
        """The observation the policy sees: ``state`` in policy units under a runner codec."""
        if self._codec is None or not isinstance(self._obs, dict) or "state" not in self._obs:
            return self._obs
        state = np.asarray(self._obs["state"], dtype=np.float32)
        out: Observation = dict(self._obs)
        out["state"] = self._codec.to_policy_state(state).astype(np.float32)
        return out

    def _reset_tick(self, tick_idx: int) -> TickResult:
        """env.reset + policy.reset, plus finalising the prior episode if any."""
        assert self._env is not None
        assert self._policy is not None
        tick_t0 = time.perf_counter()
        stamp_ns = time.time_ns()

        if self._buf.has_data:
            self._finalize_episode()

        seed = self._env_cfg.seed + self._episode_idx
        _seed_global_rngs(seed)
        self._obs = _rekey_obs_images(self._env.reset(seed=seed), self._image_rekey)
        self._policy.reset()
        # Mock policies (zero/random) without an explicit width size to the env,
        # after reset: robosuite only reports `action_dim` once its robots load.
        if getattr(self._policy, "action_dim", 0) is None:
            self._policy.action_dim = env_action_dim(self._env)  # type: ignore[attr-defined]  # reason: mock-only field, checked above
        self._step_idx = 0
        self._needs_reset = False

        # Open a new episode on the recorder so the first
        # _step_tick's record_frame has a target. The recorder is
        # additive — _EpisodeBuffer continues to drive in-memory video /
        # benchmark output as before.
        if self._recorder is not None and not self._recorder_episode_open:
            self._recorder.episode_start(task_string=self._env_cfg.task.instruction)
            self._recorder_episode_open = True

        # Open the MuJoCo viewer once, after the first reset (LIBERO et al.
        # rebuild ``MjModel`` on every reset; binding pre-reset hands you a
        # stale window that doesn't update). Skipped when the scene already
        # drives its own window (gym_pusht render_mode="human").
        if self._viewer is None and self._view and not self._intrinsic_viewer:
            self._viewer, self._frame_dt_s = _open_viewer_and_pacing(
                self._env, self._env_cfg, strict_view=self._strict_view
            )

        tick_ms = (time.perf_counter() - tick_t0) * 1000.0
        return TickResult(
            stamp_ns=stamp_ns,
            tick_idx=tick_idx,
            inference_ms=0.0,
            tick_ms=tick_ms,
            action_applied=False,
            episode_idx=self._episode_idx,
            step_idx=None,
            reward=None,
            terminated=None,
            truncated=None,
        )

    # ── Step tick ───────────────────────────────────────────────────────────

    def _step_tick(self, tick_idx: int) -> TickResult:  # noqa: PLR0915
        """One env step under a policy inference call.

        Long because the step span carries every per-stage timing /
        reward attribute and the frame / vla-input capture lives in the
        same critical section; splitting hurts readability.
        """
        assert self._env is not None
        assert self._policy is not None
        tick_t0 = time.perf_counter()
        stamp_ns = time.time_ns()

        record = self._env_cfg.record_video
        if record:
            # See _EpisodeBuffer.frame_stride: capped, stride-doubling capture
            # so a 39k-step BEHAVIOR episode cannot hold gigabytes of RGB in
            # process memory (finding: video-by-default must stay memory-flat).
            if self._buf.frame_tick % self._buf.frame_stride == 0:
                frame = self._env.render()
                if frame is not None:
                    self._buf.frames.append(frame)
                    self._buf.frame_grades.append(self._buf.grade)
                    self._buf.cap_video_frames()
            self._buf.frame_tick += 1
            state = self._obs.get("state") if isinstance(self._obs, dict) else None
            if state is not None:
                self._buf.joint_positions.append(np.asarray(state, dtype=np.float32).copy())

        with _tracer().start_as_current_span(
            "eval.step", attributes={"step": self._step_idx}
        ) as step_span:
            t0 = time.perf_counter()
            # See ``_resolve_step_instruction`` for precedence.
            obs_task = self._obs.get("task") if isinstance(self._obs, dict) else None
            instruction = _resolve_step_instruction(
                instruction_override=self._instruction_override,
                obs_task=obs_task,
                task_instruction=self._env_cfg.task.instruction,
            )
            action = self._policy.step(self._policy_obs(), instruction)
            # Debug-only obs/action capture — mirror of rskill_runner_node's
            # ``_dump_obs_to_disk`` so a deploy_sim pickle and a sim_run
            # pickle for the same tick can be diffed byte-for-byte.
            # Gated on ``OPENRAL_DUMP_OBS_TICK`` env var so the production
            # path costs nothing.
            _dump_obs_for_step(
                tick=self._step_idx + 1,
                obs=self._obs,
                raw_policy_action=action,
                prompt=instruction,
            )
            if self._codec is not None:
                action = self._codec.clamp(
                    self._codec.to_robot_action(np.asarray(action, dtype=np.float32))
                )
            inference_ms = (time.perf_counter() - t0) * 1000.0
            self._buf.latencies.append(inference_ms)
            step_span.set_attribute("policy_latency_ms", inference_ms)
            if self._budget_ms is not None and inference_ms > self._budget_ms:
                self._buf.budget_violations += 1
                step_span.set_attribute("budget_exceeded", True)

            if record:
                self._buf.actions.append(np.asarray(action, dtype=np.float32).copy())
                vla_frame_fn = getattr(self._policy, "last_input_frame", None)
                vla_frame = vla_frame_fn() if vla_frame_fn is not None else None
                if vla_frame is not None:
                    self._buf.vla_input_frames.append(vla_frame)

            self._request_frames_for_next_step()
            # Child span isolates physics time from policy time so reviewers
            # can answer "is the rollout slow because of inference or because
            # of MuJoCo?" without ad-hoc instrumentation.
            with _tracer().start_as_current_span(semconv.SPAN_PHYSICS_STEP) as physics_span:
                physics_t0 = time.perf_counter()
                step_result = self._env.step(action)
                physics_ms = (time.perf_counter() - physics_t0) * 1000.0
                physics_span.set_attribute("physics.step_ms", physics_ms)
            grade = step_result.info.get("placement_grade")
            if isinstance(grade, str):
                score = step_result.info.get("placement_score")
                self._buf.grade = (grade, float(score) if score is not None else 0.0)
            self._buf.final_info = {
                k: v
                for k, v in step_result.info.items()
                if not k.startswith("_") and isinstance(v, (bool, int, float, str))
            }
            if record:
                _append_adapter_video_frames(
                    self._buf.frames,
                    step_result.info.get(_VIDEO_FRAMES_INFO_KEY),
                )
                pad = len(self._buf.frames) - len(self._buf.frame_grades)
                self._buf.frame_grades.extend([self._buf.grade] * pad)
                self._buf.cap_video_frames()
            self._obs = _rekey_obs_images(step_result.observation, self._image_rekey)
            self._buf.total_reward += step_result.reward
            self._buf.max_step_reward = max(self._buf.max_step_reward, step_result.reward)
            self._step_idx += 1
            self._buf.steps_done = self._step_idx
            step_contacts = step_result.info.get(ROBOT_CONTACTS_INFO_KEY)
            if step_contacts:
                fold_robot_contacts(self._buf.contacts, step_contacts, self._step_idx)
            step_span.set_attribute("reward", step_result.reward)
            step_span.set_attribute("cum_reward", self._buf.total_reward)

            success_key = self._env_cfg.task.success_key or DEFAULT_SUCCESS_KEY
            if (
                success_key in step_result.info
                and bool(step_result.info[success_key])
                and not self._buf.success
            ):
                self._buf.success = True
                step_span.add_event("episode.first_success", attributes={"step": self._step_idx})

            if self._viewer is not None:
                self._viewer.sync()
                if self._frame_dt_s is not None:
                    elapsed = time.perf_counter() - t0
                    remaining = self._frame_dt_s - elapsed
                    if remaining > 0.0:
                        time.sleep(remaining)

            terminated = step_result.terminated
            truncated = step_result.truncated
            if terminated or truncated:
                step_span.set_attribute("terminated", terminated)
                step_span.set_attribute("truncated", truncated)
                self._needs_reset = True
            elif (
                self._env_cfg.task.max_steps is not None
                and self._step_idx >= self._env_cfg.task.max_steps
            ):
                # Step budget hit without env signal: treat as truncation.
                truncated = True
                self._needs_reset = True
            if record and self._needs_reset:
                # Frames are captured before each step, so the ending step's own state
                # (e.g. a scene's grade-coloured target marker) needs one more render.
                frame = self._env.render()
                if frame is not None:
                    self._buf.frames.append(frame)
                    self._buf.frame_grades.append(self._buf.grade)
                    self._buf.cap_video_frames()

            # Fan out per-step state / images / action to the
            # recorder. We render here unconditionally when a recorder
            # is attached — the existing _buf.frames branch above only
            # captures frames when record_video=True. The recorder is
            # the durable path, independent of the in-memory video
            # pipeline.
            if self._recorder is not None and self._recorder_episode_open:
                self._record_to_recorder(action, step_result.reward, terminated, truncated)

        tick_ms = (time.perf_counter() - tick_t0) * 1000.0
        return TickResult(
            stamp_ns=stamp_ns,
            tick_idx=tick_idx,
            inference_ms=inference_ms,
            tick_ms=tick_ms,
            action_applied=True,
            episode_idx=self._episode_idx,
            step_idx=self._step_idx - 1,
            reward=float(step_result.reward),
            terminated=terminated,
            truncated=truncated,
        )

    def _request_frames_for_next_step(self) -> None:
        """Tell an env that renders on demand what the step about to run must render.

        ``"fresh"`` when the policy's next call infers (it reads the images this step
        returns), ``"render"`` on the video's ``_ON_DEMAND_VIDEO_HZ`` cadence, and for
        every step while a recorder or an observation dump wants each frame, else
        ``"none"``. Envs without ``set_frames_next_step`` render every step as before.
        """
        set_frames = getattr(self._env, "set_frames_next_step", None)
        if not callable(set_frames):
            return
        if policy_needs_observation_next(self._policy):
            set_frames("fresh")
            return
        every_frame = self._recorder is not None or bool(os.environ.get("OPENRAL_DUMP_OBS_TICK"))
        if every_frame or (
            self._env_cfg.record_video and self._step_idx % self._video_render_stride() == 0
        ):
            set_frames("render")
            return
        set_frames("none")

    def _video_render_stride(self) -> int:
        """Steps between video renders: the control rate over ``_ON_DEMAND_VIDEO_HZ``."""
        dt = getattr(self._env, "sim_dt_per_tick_s", None)
        if not dt:
            return 1
        return max(1, round(1.0 / (float(dt) * _ON_DEMAND_VIDEO_HZ)))

    # ── Recorder fan-out ──────────────────────────────────────────────────

    def _record_to_recorder(
        self,
        action: NDArray[np.float32],
        reward: float,
        terminated: bool,
        truncated: bool,
    ) -> None:
        """Fan one step's payload out to the attached ``RolloutRecorder``.

        Splits into its own helper to keep ``_step_tick`` readable;
        called only when ``self._recorder is not None``. The state /
        image / action extraction mirrors what _EpisodeBuffer captures
        when ``record_video=True`` — same data, durable destination.
        """
        assert self._recorder is not None
        assert self._env is not None
        # Proprioception. Falls back to a zero vector of the expected
        # shape when the env doesn't expose state in the obs dict —
        # better to land a row of zeros than crash mid-rollout.
        state = self._obs.get("state") if isinstance(self._obs, dict) else None
        if state is None:
            state_shape = self._recorder.expected_state_shape
            state_array = np.zeros(state_shape, dtype=np.float32)
        else:
            state_array = np.asarray(state, dtype=np.float32).copy()

        # Camera frame. Sim envs typically expose ONE rendered viewpoint
        # (env.render()); we fan it out to every camera key the robot
        # declares so the dataset's schema is satisfied. PR3 hardware
        # path will replace this with per-camera streams from ROS topics.
        frame = self._env.render()
        images: dict[str, NDArray[np.uint8]] = {}
        if frame is not None:
            frame_u8 = np.asarray(frame, dtype=np.uint8)
            for cam_key in self._recorder.expected_image_keys():
                images[cam_key] = frame_u8
        try:
            self._recorder.record_frame(
                observation_state=state_array,
                images=images,
                action=np.asarray(action, dtype=np.float32).copy(),
                reward=float(reward),
                terminated=bool(terminated),
                truncated=bool(truncated),
            )
        except (ValueError, RuntimeError) as exc:
            # Recorder errors must NOT kill the rollout — the sim path
            # is the primary deliverable; dataset writes are optional
            # side-effects. Log loudly and continue.
            _log.warning(
                "rollout_recorder_record_frame_failed",
                error=str(exc),
                error_type=type(exc).__name__,
                episode_idx=self._episode_idx,
                step_idx=self._step_idx,
            )

    # ── Episode finalisation ────────────────────────────────────────────────

    def _finalize_episode(self) -> None:
        """Build an ``EpisodeResult`` from the per-step buffer and emit it."""
        env_cfg = self._env_cfg
        latencies = self._buf.latencies
        mean_lat = float(np.mean(latencies)) if latencies else 0.0
        max_lat = float(np.max(latencies)) if latencies else 0.0
        max_step_reward = (
            float(self._buf.max_step_reward) if self._buf.max_step_reward != float("-inf") else 0.0
        )
        num_cams = _count_policy_input_cameras(self._policy, env_cfg)

        out = EpisodeResult(
            success=self._buf.success,
            steps=self._buf.steps_done,
            total_reward=self._buf.total_reward,
            max_step_reward=max_step_reward,
            mean_step_latency_ms=mean_lat,
            max_step_latency_ms=max_lat,
            latency_budget_ms=self._budget_ms,
            budget_violations=self._buf.budget_violations,
            frames=self._buf.frames,
            frame_grades=self._buf.frame_grades,
            final_info=self._buf.final_info,
            vla_input_frames=self._buf.vla_input_frames,
            joint_positions=self._buf.joint_positions,
            actions=self._buf.actions,
            num_input_cameras=num_cams,
            metadata=dict(env_cfg.metadata),
            contact_stats=sorted(
                (
                    {k: v for k, v in r.items() if not k.startswith("_")}
                    for r in self._buf.contacts.values()
                ),
                key=lambda r: r["min_separation_m"],
            ),
        )
        self.episode_results.append(out)
        # ``scene.id`` / ``task.id`` / ``vla.id`` are closed sets per the
        # sim registries (``ROBOTS`` / ``POLICIES`` / ``SCENES``), so they
        # are safe metric labels — no per-prompt cardinality leak.
        episode_attrs = {
            "scene.id": env_cfg.scene.id,
            "task.id": env_cfg.task.id,
            "vla.id": env_cfg.vla.id,
        }
        ral_metrics.get_sim_episode_count().add(1, episode_attrs)
        if out.success:
            ral_metrics.get_sim_episode_success().add(1, episode_attrs)
        _log.info(
            "episode_done",
            scene=env_cfg.scene.id,
            task=env_cfg.task.id,
            vla=env_cfg.vla.id,
            success=out.success,
            steps=out.steps,
            mean_lat_ms=round(out.mean_step_latency_ms, 2),
            budget_violations=out.budget_violations,
        )

        # Close the recorder's view of the episode AFTER the
        # buffer has been drained but BEFORE the index advances, so the
        # recorder's episode_idx aligns with the EpisodeResult that was
        # just appended.
        if self._recorder is not None and self._recorder_episode_open:
            try:
                self._recorder.episode_end(success=out.success)
            except (ValueError, RuntimeError) as exc:
                _log.warning(
                    "rollout_recorder_episode_end_failed",
                    error=str(exc),
                    error_type=type(exc).__name__,
                    episode_idx=self._episode_idx,
                )
            self._recorder_episode_open = False

        self._episode_idx += 1
        self._buf = _EpisodeBuffer()


# ── rSkill / RNG / viewer helpers ────────────────────────────────────────────


_MOCK_PLACEHOLDER_URI = "placeholder"


def _check_policy_units_owned(
    manifest: RSkillManifest,
    robot: RobotDescription,
    scene_id: str,
    backend_options: Mapping[str, object] | None = None,
) -> None:
    """Fail loud when the policy needs a unit/order conversion no one on ``sim run`` does.

    Two scene kinds take a non-identity ``PolicyIOCodec``. A scene whose
    observation ``state`` and action are the robot's own units in manifest joint
    order declares ``SCENES.register(..., robot_unit_io=True)`` (``isaac_sim``):
    ``SimRunner`` then applies the SAME codec the deploy runner does (see
    ``_runner_policy_codec``). A scene that converts itself (degrees, gripper
    scale, joint order) declares ``converts_policy_units=True`` and does it from
    ``scene.backend_options``; it cannot honor a manifest
    ``action_contract.joint_calibration``, so that is refused there. Every
    other scene hands the policy's action to the sim verbatim: a non-identity
    codec there would silently drive degrees as radians, so it is a
    ``ROSConfigError`` — not a conversion.
    A converting scene must also be configured for the checkpoint's units:
    its ``backend_options.joint_units`` (default ``radians``) has to match
    the codec, or degrees would still reach the sim as radians.

    Raises:
        ROSConfigError: the manifest's codec is non-identity and ``scene_id``
            does not declare ``converts_policy_units``, or the scene's
            ``joint_units`` disagrees with the codec.
    """
    from openral_rskill._policy_io import PolicyIOCodec

    from openral_sim.registry import SCENES

    codec = PolicyIOCodec.from_manifest(manifest, robot)
    if SCENES.meta(scene_id).get("robot_unit_io") is True:
        return
    if SCENES.meta(scene_id).get("converts_policy_units") is True:
        if any(c is not None for c in codec.calibration):
            raise ROSConfigError(
                f"rSkill {manifest.name!r} declares action_contract.joint_calibration but "
                f"scene {scene_id!r} converts policy units from its own backend_options and "
                "would ignore it; run it on a robot_unit_io scene (isaac_sim)."
            )
        scene_units = str((backend_options or {}).get("joint_units", "radians")).lower()
        if codec.joint_units_are_degrees == (scene_units == "degrees"):
            return
        raise ROSConfigError(
            f"rSkill {manifest.name!r} emits "
            f"{'degrees' if codec.joint_units_are_degrees else 'radians'} but scene "
            f"{scene_id!r} is configured with backend_options.joint_units={scene_units!r}; "
            "set joint_units to match the checkpoint."
        )
    if codec.is_identity:
        return
    raise ROSConfigError(
        f"rSkill {manifest.name!r} needs a policy<->robot conversion "
        f"(joint_units_are_degrees={codec.joint_units_are_degrees}, "
        f"gripper_scale={codec.gripper_scale}, robot_to_policy={codec.robot_to_policy}) "
        f"but scene {scene_id!r} does not convert policy units "
        "(no SCENES.register(..., converts_policy_units=True)); its actions would reach "
        "the sim unconverted. Use a converting scene (e.g. so101_box with "
        "backend_options.joint_units) or a radians / unit-gripper checkpoint."
    )


def _runner_policy_codec(
    manifest: RSkillManifest | None, robot: RobotDescription | None, scene_id: str
) -> PolicyIOCodec | None:
    """The codec ``SimRunner`` applies itself, or ``None`` (obs/actions verbatim).

    Only a ``robot_unit_io`` scene gets one, and only when it changes something:
    such a scene's ``state`` is the manifest joint vector in robot units and its
    action the absolute manifest targets, exactly what the deploy runner's codec
    reads and writes, so ``sim run`` and ``deploy sim`` convert identically
    (state into policy units, action back to robot units, then ``clamp``).
    """
    from openral_rskill._policy_io import PolicyIOCodec

    from openral_sim.registry import SCENES

    if manifest is None or robot is None or SCENES.meta(scene_id).get("robot_unit_io") is not True:
        return None
    codec = PolicyIOCodec.from_manifest(manifest, robot)
    if codec.is_identity:
        return None
    _log.info(
        "sim_policy_codec_applied",
        skill=manifest.name,
        scene_id=scene_id,
        joint_units_are_degrees=codec.joint_units_are_degrees,
        gripper_scale=codec.gripper_scale,
        robot_to_policy=codec.robot_to_policy,
        calibration=codec.calibration,
    )
    return codec


def _required_render_resolution(
    manifest: RSkillManifest, env_cfg: SimEnvironment
) -> tuple[int, int]:
    """Render (width, height) that satisfies the rSkill's camera minimums.

    A sim scene renders every camera at ``scene.observation_{width,height}``;
    each ``sensors_required`` entry may declare ``min_width`` / ``min_height``.
    When an rSkill needs more than the scene's default (e.g. rldx-mt-droid wants
    >=320 but LIBERO renders 256) we bump the render size to its requirement
    instead of failing the sensor gate. We bump ONLY to what the rSkill asks for
    — never a blanket upscale — because rendering above a checkpoint's training
    resolution is out-of-distribution for policies that resize internally
    (smolvla / pi05; native 512 LIBERO was measured OOD and reverted, PR #83).
    """
    w = int(env_cfg.scene.observation_width)
    h = int(env_cfg.scene.observation_height)
    req_w = max((s.min_width or 0 for s in manifest.sensors_required), default=0)
    req_h = max((s.min_height or 0 for s in manifest.sensors_required), default=0)
    return max(w, req_w), max(h, req_h)


def _with_render_resolution(env_cfg: SimEnvironment, width: int, height: int) -> SimEnvironment:
    """Return ``env_cfg`` with the scene rendered at ``width`` x ``height``."""
    if (width, height) == (
        env_cfg.scene.observation_width,
        env_cfg.scene.observation_height,
    ):
        return env_cfg
    scene = env_cfg.scene.model_copy(
        update={"observation_width": width, "observation_height": height}
    )
    return env_cfg.model_copy(update={"scene": scene})


def _refuse_unhonoured_slots(manifest: RSkillManifest, scene_id: str) -> None:
    """Refuse a slotted action contract on a scene where ``sim run`` would drop the slots.

    On a ``robot_unit_io`` scene ``sim run`` steps the env with one JOINT_POSITION row
    (no slots passed to ``PolicyIOCodec.to_robot_action``), so a slotted contract would
    silently lose its slot semantics (e.g. a close-symmetric gripper would open the jaw).
    Native-action scenes take the raw policy vector in the action space the policy was
    trained on and are unaffected (#871).

    Raises:
        openral_core.exceptions.ROSConfigError: ``manifest.action_contract.slots`` is set
            and ``scene_id`` is registered with ``robot_unit_io=True``.
    """
    from openral_sim.registry import SCENES

    contract = manifest.action_contract
    if contract is None or not contract.slots:
        return
    if SCENES.meta(scene_id).get("robot_unit_io") is True:
        raise ROSConfigError(
            f"rSkill {manifest.name!r} declares action_contract.slots, which 'openral sim run' "
            f"does not honour on robot_unit_io scene {scene_id!r}; "
            "use 'openral deploy sim', which dispatches per slot."
        )


def _check_rskill_compatibility(
    env_cfg: SimEnvironment,
) -> tuple[RSkillManifest | None, SimEnvironment]:
    """Load the rSkill manifest, bump render resolution to its needs, verify compat.

    Strict-by-construction: every sim eval flows through the rSkill manifest
    so the embodiment / sensor / capability contract is exercised on every
    rollout. The render resolution is raised to satisfy the rSkill's camera
    minimums (see ``_required_render_resolution``), and the robot's RGB
    sensor intrinsics are synced to the actual render size before the sensor
    gate — robot.yaml declares a nominal size, but in sim the rendered frame is
    really ``scene.observation_*``.

    Raises:
        openral_core.exceptions.ROSConfigError: ``vla.weights_uri`` carries
            an ``hf://`` scheme (sim runner requires a locally-resolvable
            rSkill), ``robot_id`` is not registered in
            ``openral_sim.ROBOTS``, or the manifest declares
            ``action_contract.slots`` on a ``robot_unit_io`` scene
            (``_refuse_unhonoured_slots``).
        openral_core.exceptions.ROSCapabilityMismatch: The manifest's
            embodiment tags, capability flags, or sensor requirements do
            not intersect the robot's ``RobotDescription``.

    Returns:
        ``(manifest, env_cfg)`` where ``env_cfg`` may carry a bumped render
        resolution. ``manifest`` is ``None`` for built-in mock policies.
    """
    from openral_sim.factory import make_robot

    weights_uri = env_cfg.vla.weights_uri
    if env_cfg.vla.id in _MOCK_POLICY_IDS and weights_uri == _MOCK_PLACEHOLDER_URI:
        _log.info("rskill_compat_skipped_mock", vla_id=env_cfg.vla.id)
        return None, env_cfg

    if weights_uri.startswith("hf://"):
        raise ROSConfigError(
            f"vla.weights_uri {weights_uri!r} carries an 'hf://' scheme; "
            "the sim runner requires a locally-resolvable rSkill — "
            "pass a bare name or path (rskills/<name>) instead."
        )

    from openral_rskill.loader import load_rskill_manifest, rSkill

    manifest = load_rskill_manifest(weights_uri)

    _refuse_unhonoured_slots(manifest, str(env_cfg.scene.id))

    # Raise the render resolution to the rSkill's camera minimums (no-op when
    # the scene already meets them). Done before make_robot + the sensor gate.
    width, height = _required_render_resolution(manifest, env_cfg)
    if (width, height) != (env_cfg.scene.observation_width, env_cfg.scene.observation_height):
        _log.info(
            "sim_render_resolution_bumped",
            skill=manifest.name,
            width=width,
            height=height,
            scene_default=(env_cfg.scene.observation_width, env_cfg.scene.observation_height),
        )
        env_cfg = _with_render_resolution(env_cfg, width, height)

    robot = make_robot(env_cfg)
    if robot is None:
        raise ROSConfigError(
            f"robot_id={env_cfg.robot_id!r} is not registered in openral_sim.ROBOTS; "
            "the sim runner requires a RobotDescription for compatibility validation"
        )

    # Sync RGB sensor intrinsics to the actual render size so the sensor gate
    # sees what the scene really produces (robot.yaml's nominal size is static).
    synced_sensors = []
    for sensor in robot.sensors:
        intr = sensor.intrinsics
        needs_resize = (
            sensor.modality == "rgb"
            and intr is not None
            and (intr.width, intr.height) != (width, height)
        )
        if needs_resize and intr is not None:
            synced_sensors.append(
                sensor.model_copy(
                    update={
                        "intrinsics": intr.model_copy(update={"width": width, "height": height})
                    }
                )
            )
        else:
            synced_sensors.append(sensor)
    robot = robot.model_copy(update={"sensors": synced_sensors})

    from openral_sim.registry import SCENES

    scene_convention = SCENES.meta(str(env_cfg.scene.id)).get("gripper_convention")
    rSkill.check_compatibility(
        manifest,
        robot,
        scene_gripper_convention=str(scene_convention) if scene_convention else None,
    )
    _check_policy_units_owned(manifest, robot, str(env_cfg.scene.id), env_cfg.scene.backend_options)
    _log.info(
        "rskill_compat_ok",
        skill=manifest.name,
        skill_tags=manifest.embodiment_tags,
        sensor_reqs=len(manifest.sensors_required),
        robot_id=robot.name,
        robot_tags=robot.capabilities.embodiment_tags,
        robot_sensors=[s.name for s in robot.sensors],
    )
    return manifest, env_cfg


_SEQUENTIAL_INIT_ENV = "OPENRAL_SIM_SEQUENTIAL_INIT"
# Set to "1" by ``SimRunner.activate`` for the duration of the
# scene build when ``--view`` is on. Read by scene factories whose
# underlying engine builds its live viewer at construct time
# (currently the SAPIEN/ManiSkill3 ``simpler_env`` backend, which
# accepts ``render_mode='human'`` to ``gym.make``). MuJoCo-backed
# adapters open the viewer lazily after ``reset()`` via
# ``_open_viewer_and_pacing`` and so ignore this var.
_VIEW_ENV = "OPENRAL_SIM_VIEW"

# Scenes registered with `sequential_init=True` (see `SCENES.meta`) race the
# lerobot/transformers import chain when `make_env` / `make_policy` run on
# parallel threads. Two race classes:
#
# 1. `openarm_tabletop_pnp` / `tabletop_push` / `robocasa*`: the env factory imports
#    robosuite (directly for openarm_/robocasa, or via
#    `openral_hal._mujoco_arm` -> `openral_hal._base` for tabletop_push's
#    `resolve_asset`), which transitively pulls `transformers` onto the env
#    thread, racing the policy thread's lerobot resolution of the same lazy
#    `transformers` submodule attrs. `so101_box` is unaffected (imports
#    `robot_descriptions` directly, never `_mujoco_arm`). Symptom:
#    `ImportError: cannot import name 'AutoConfig' from 'transformers'`
#    (surfaced as `ROSConfigError("requires torch + lerobot[libero]")`) for
#    the transformers race, or (robocasa/-specific) CPython
#    `_load_unlocked`'s `sys.modules.pop` -> `KeyError:
#    'robosuite.renderers.viewer.mjviewer_renderer'` (non-deterministic —
#    observed on rldx-ft-robocasa but not rldx-ft-rc365 on the same scene).
#
# 2. `maniskill3` / `simpler_env` (SAPIEN-backed): the policy factory's
#    transient `torch.set_default_dtype(bfloat16)` window (smolvla / pi05 /
#    lerobot processor build) leaks into the env thread's SAPIEN
#    `gym.make`, which renders an internal tensor at the active default
#    dtype — bf16 is unsupported there. Symptom: `TypeError: Got
#    unsupported ScalarType BFloat16 ... PickCube-v1` (or any SAPIEN env);
#    seen via `openral benchmark run --suite maniskill3_panda` and
#    `openral sim run --config scenes/simpler_env_widowx_*` with a bf16 policy.
#
# Forced sequential for any scene registered with `sequential_init=True`;
# `OPENRAL_SIM_SEQUENTIAL_INIT=1` remains a manual override for uncatalogued
# combos. Always-sequential would cost LIBERO/MetaWorld their ~5-10s
# parallel-init win, so scenes opt in only as races surface.


def _scene_requires_sequential_init(env_cfg: SimEnvironment) -> bool:
    """Return True when the scene is registered with ``sequential_init=True``."""
    from openral_sim.registry import SCENES

    return SCENES.meta(str(env_cfg.scene.id)).get("sequential_init") is True


def _close_unused(built: SimRollout | PolicyAdapter) -> None:
    """Close the env or policy a failed ``activate`` never hands to the runner."""
    try:
        built.close()
    except Exception as exc:  # reason: the build failure is the one the caller must see
        _log.warning("sim_init_cleanup_failed", error=str(exc), error_type=type(exc).__name__)


def _build_env_and_policy(
    env_cfg: SimEnvironment,
    policy_cfg: SimEnvironment | None = None,
) -> tuple[SimRollout, PolicyAdapter]:
    """Build (env, policy) — concurrently by default, sequentially on opt-out.

    GH-134 parallelisation; see ``tests/unit/test_sim_runner_parallel_init.py``.
    ``make_env``/``make_policy`` share no mutable state (both only read the
    immutable ``SimEnvironment`` model). Exceptions propagate verbatim; if
    both sides raise, the env-build exception wins (awaited first) and the
    policy-build exception is suppressed via ``contextlib.suppress``.

    A refused license stops here, before a scene is built. When one side fails later (the
    8-bit weight check, a missing dependency), the side that was built is closed.

    Args:
        env_cfg: Validated ``openral_core.SimEnvironment``.
        policy_cfg: Config ``make_policy`` sees, when it differs from
            ``env_cfg`` (scene cameras rewritten to VLA slots). Defaults to
            ``env_cfg``.

    Returns:
        ``(env, policy)``, both fully constructed.

    Raises:
        openral_core.exceptions.ROSError: Whatever ``make_env``/``make_policy`` raises.
    """
    check_policy_license(policy_cfg or env_cfg)
    env_opt_in = os.environ.get(_SEQUENTIAL_INIT_ENV, "").strip() == "1"
    scene_forced = _scene_requires_sequential_init(env_cfg)
    sequential = env_opt_in or scene_forced
    t0 = time.perf_counter()
    if sequential:
        if scene_forced and not env_opt_in:
            _log.info(
                "sim_init_force_sequential",
                scene_id=str(env_cfg.scene.id),
                reason="race_prone_scene_prefix",
                opt_out_env=_SEQUENTIAL_INIT_ENV,
            )
        env_t0 = time.perf_counter()
        env = make_env(env_cfg)
        env_ms = (time.perf_counter() - env_t0) * 1000.0
        policy_t0 = time.perf_counter()
        try:
            policy = make_policy(policy_cfg or env_cfg)
        except BaseException:
            _close_unused(env)
            raise
        policy_ms = (time.perf_counter() - policy_t0) * 1000.0
        total_ms = (time.perf_counter() - t0) * 1000.0
        _log.info(
            "sim_init_sequential",
            env_ms=round(env_ms, 1),
            policy_ms=round(policy_ms, 1),
            total_ms=round(total_ms, 1),
            opt_out_env=_SEQUENTIAL_INIT_ENV,
        )
        return env, policy

    # Parallel path. 2 workers is the natural fan-out; we do not size
    # by os.cpu_count() because there are only ever two tasks and a
    # larger pool would only confuse profilers.
    with ThreadPoolExecutor(max_workers=2, thread_name_prefix="openral_sim_init") as pool:
        env_t0 = time.perf_counter()
        policy_t0 = time.perf_counter()
        env_future = pool.submit(make_env, env_cfg)
        policy_future = pool.submit(make_policy, policy_cfg or env_cfg)
        try:
            env = env_future.result()
        except BaseException:
            # Let the policy future finish so its resources are cleaned up
            # on the worker thread; suppress its exception here (the caller
            # gets the env failure, the first one seen) — the worker itself
            # doesn't swallow it, Future.exception() still captures it.
            with contextlib.suppress(BaseException):
                _close_unused(policy_future.result())
            raise
        env_ms = (time.perf_counter() - env_t0) * 1000.0
        try:
            policy = policy_future.result()
        except BaseException:
            _close_unused(env)
            raise
        policy_ms = (time.perf_counter() - policy_t0) * 1000.0

    total_ms = (time.perf_counter() - t0) * 1000.0
    # ``max(env_ms, policy_ms)`` is the wall-clock lower bound; the
    # difference vs ``env_ms + policy_ms`` is the parallelisation win.
    parallel_floor_ms = max(env_ms, policy_ms)
    serial_estimate_ms = env_ms + policy_ms
    saved_ms = serial_estimate_ms - total_ms
    _log.info(
        "sim_init_parallel",
        env_ms=round(env_ms, 1),
        policy_ms=round(policy_ms, 1),
        total_ms=round(total_ms, 1),
        parallel_floor_ms=round(parallel_floor_ms, 1),
        serial_estimate_ms=round(serial_estimate_ms, 1),
        saved_ms=round(saved_ms, 1),
        opt_out_env=_SEQUENTIAL_INIT_ENV,
    )
    return env, policy


def _seed_global_rngs(seed: int) -> None:
    """Seed Python / NumPy / Torch RNGs so stochastic policies reproduce per seed.

    The env's ``reset(seed=...)`` only controls the env's RNG. Stochastic
    policies (Diffusion Policy's iterative denoiser, π0.5's flow-matching
    head, anything calling ``torch.randn`` inside ``select_action``) pull
    from the global torch RNG state instead. Without seeding here, two
    invocations of the same YAML produce different trajectories.

    Torch import is deferred — pure-Python adapters (mock, random) don't
    need torch and shouldn't pay for the import.
    """
    import random as _random

    _random.seed(seed)
    np.random.seed(seed)
    try:
        import torch as _torch
    except ImportError:  # pragma: no cover  # reason: torch is required by every VLA adapter
        return
    _torch.manual_seed(seed)
    if _torch.cuda.is_available():
        _torch.cuda.manual_seed_all(seed)


class _SapienViewerProxy:
    """Adapt a SAPIEN/ManiSkill3 env with ``render_mode='human'`` to the runner's viewer contract.

    The runner only invokes ``sync`` (after each applied step) and
    ``close`` (during teardown). For SAPIEN the live window is owned
    by the env itself — ``sync`` just pumps the next frame via
    ``env.viewer_render()`` (which in turn calls ``self._env.render()``
    on the underlying gym env), and ``close`` is a no-op since the
    rollout's own ``close`` tears down the env and its viewer
    together.
    """

    def __init__(self, env: SimRollout) -> None:
        self._env = env

    def sync(self) -> None:
        viewer_render = getattr(self._env, "viewer_render", None)
        if viewer_render is not None:
            viewer_render()

    def close(self) -> None:
        return None


def _open_viewer_and_pacing(
    env: SimRollout,
    env_cfg: SimEnvironment,
    *,
    strict_view: bool,
) -> tuple[Any, float | None]:
    """Open the per-step live viewer and compute the per-step sleep budget.

    Two duck-typed paths, in priority order:

    * Adapter exposes ``viewer_render(self) -> None`` — the underlying
      engine owns the viewer (SAPIEN / ManiSkill3 ``render_mode='human'``
      etc.). Return a ``_SapienViewerProxy`` that the runner can
      ``.sync()`` after each step.
    * Adapter exposes ``mujoco_handles(self) -> (MjModel, MjData) | None``
      — open a passive ``mujoco.viewer`` and pace from
      ``MjModel.opt.timestep``.

    Returns ``(viewer, frame_dt_s)``. ``viewer`` may be ``None`` when
    neither path is available and ``strict_view`` is False; the runner
    then continues offscreen with a warning.
    """
    viewer_render = getattr(env, "viewer_render", None)
    if callable(viewer_render):
        # Engine-owned viewer (SAPIEN today). We do not synthesise a
        # per-step sleep budget — SAPIEN's ``env.render()`` paces the
        # viewer against the simulator's wall-clock and the runner's
        # tick loop already sleeps via the base class' rate limiter.
        return _SapienViewerProxy(env), None

    handles_fn = getattr(env, "mujoco_handles", None)
    handles = handles_fn() if callable(handles_fn) else None
    if handles is None:
        msg = (
            f"scene {env_cfg.scene.id!r} does not expose MuJoCo handles "
            "or a viewer_render() hook; --view is unsupported for this backend"
        )
        if strict_view:
            raise ROSConfigError(msg)
        _log.warning("viewer_unsupported", scene=env_cfg.scene.id)
        return None, None
    try:
        import mujoco.viewer
    except ImportError as exc:
        if strict_view:
            raise ROSConfigError(
                "mujoco.viewer is unavailable; install mujoco>=3 to use --view"
            ) from exc
        _log.warning("viewer_import_failed", error=str(exc))
        return None, None
    mj_model, mj_data = handles
    # Hide both side panels (left settings / right info) so the window shows
    # only the simulation render; still toggleable at runtime via Tab/Shift+Tab.
    viewer = mujoco.viewer.launch_passive(
        mj_model, mj_data, show_left_ui=False, show_right_ui=False
    )
    _aim_viewer_camera(viewer, env, mj_model, mj_data)
    n_substeps = int(getattr(mj_model.opt, "nsubsteps", 1)) or 1
    frame_dt_s = float(mj_model.opt.timestep) * n_substeps
    return viewer, frame_dt_s


def _aim_viewer_camera(viewer: Any, env: SimRollout, mj_model: Any, mj_data: Any) -> None:
    """Set the viewer's opening camera + geom visibility.

    * Hides robosuite/RoboCasa collision shells (the red kitchen / green robot)
      via ``apply_robosuite_visual_geomgroups`` so textures render; no-op on
      dm_control/gym scenes.
    * Sets the **free** camera's opening pose via ``initial_viewer_camera``
      (eye at the authored overview camera, orbit pivot on the robot base, else
      the base-aligned default). The camera stays ``mjCAMERA_FREE`` so the user
      keeps full mouse control — drag to orbit, scroll to zoom; we only set the
      initial viewpoint.

    Best effort: any failure leaves MuJoCo's default free camera untouched.
    """
    try:
        import mujoco

        # Lazy import: openral_hal.__init__ pulls torch/lerobot, so we pay that
        # cost only at interactive viewer-open (mirrors openarm_robosuite assets).
        from openral_hal.depth_cloud import (
            apply_robosuite_visual_geomgroups,
            initial_viewer_camera,
        )

        lookat, distance, azimuth, elevation = initial_viewer_camera(
            model=mj_model, data=mj_data, description=getattr(env, "description", None)
        )
        with viewer.lock():
            # Hide robosuite/RoboCasa collision shells so textures render (the
            # red kitchen / green robot are collision geoms); no-op elsewhere.
            apply_robosuite_visual_geomgroups(viewer.opt, mj_model)
            cam = viewer.cam
            cam.type = mujoco.mjtCamera.mjCAMERA_FREE
            cam.lookat[:] = lookat
            cam.distance = distance
            cam.azimuth = azimuth
            cam.elevation = elevation
    except Exception as exc:  # reason: camera aiming is cosmetic, never fatal
        _log.warning("viewer_camera_aim_failed", error=str(exc))
