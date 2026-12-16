"""LIBERO scene adapter — wraps ``lerobot.sim.integrations.libero.LiberoEnv``.

Driven by a ``openral_core.SimScene`` config, this adapter is
the canonical entry point for LIBERO physics-backed rollouts (used by
``scenes/benchmark/libero_spatial.yaml`` and other rSkill-backed configs).

LIBERO is opt-in: the underlying ``lerobot[libero]`` group is heavy and only
linux-supported. The factory imports lazily so this module is safe to import
on any platform; the failure surfaces at ``make_env()`` time with an
actionable message.

Task ID convention
------------------
``"<suite>/<task_id>"`` where ``<suite>`` is one of
``libero_spatial``, ``libero_object``, ``libero_goal``, ``libero_10`` and
``<task_id>`` is an integer index inside that suite. The suite name MUST
also be the ``scene.id`` so ``openral_core.SimEnvironment``
cross-field validation passes.
"""

from __future__ import annotations

import importlib.util
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
import structlog
from numpy.typing import NDArray
from openral_core.exceptions import ROSCapabilityMismatch, ROSConfigError

from openral_sim.backends._robosuite_jaw import held_gripper_commands
from openral_sim.policies.act import _load_manifest_for_spec
from openral_sim.registry import SCENES
from openral_sim.rollout import (
    StepResult,
    pin_robosuite_time_base,
    sim_dt_per_tick_from_robosuite_env,
    sim_time_ns_from_mujoco_handles,
)

_log = structlog.get_logger(__name__)

if TYPE_CHECKING:
    import mujoco
    from openral_core import SceneSpec, SimEnvironment, TaskSpec

    from openral_sim.rollout import Observation


_LIBERO_SUITES = ("libero_spatial", "libero_object", "libero_goal", "libero_10")
_DEPLOY_NOOP_TASK = "_hal_deploy_noop"
LIBERO_STATE_DIM = 8
"""Width of the canonical LIBERO state ``eef_pos(3) | axis-angle(3) | gripper_qpos(2)``."""


def require_libero_scene(env_cfg: Any, adapter_name: str) -> None:
    """Refuse a sim scene that is not a LIBERO suite, before a LIBERO-only policy loads.

    The deploy / rSkill-runner path builds its policy from a scene stub that carries
    only ``cameras`` (no ``id``): there is no LIBERO env to check, and the 8-D state
    comes from the manifest's ``libero_eef8d`` state adapter, so a missing id passes.

    Args:
        env_cfg: The policy factory input (``SimEnvironment`` or the runtime stub).
        adapter_name: Policy family, for the message.

    Raises:
        ROSCapabilityMismatch: The scene has an id that is not a LIBERO suite.

    Example:
        >>> from types import SimpleNamespace
        >>> require_libero_scene(SimpleNamespace(scene=SimpleNamespace(id="libero_goal")), "xvla")
    """
    scene_id = getattr(getattr(env_cfg, "scene", None), "id", None)
    if scene_id is not None and scene_id not in _LIBERO_SUITES:
        raise ROSCapabilityMismatch(
            f"{adapter_name} is a LIBERO-only checkpoint: scene {scene_id!r} is not one of "
            f"{_LIBERO_SUITES}."
        )


def libero_canonical_state(observation: Any, adapter_name: str) -> NDArray[np.float32]:
    """The 8-D canonical LIBERO state from ``observation["state"]``, width-checked.

    Args:
        observation: The per-step observation mapping.
        adapter_name: Policy family, for the message.

    Returns:
        The state as a flat float32 vector.

    Raises:
        ROSCapabilityMismatch: No state, or not 8-D.

    Example:
        >>> libero_canonical_state({"state": [0.0] * 8}, "xvla").shape
        (8,)
    """
    raw = observation.get("state")
    if raw is None:
        raise ROSCapabilityMismatch(
            f"{adapter_name} needs the 8-D canonical LIBERO state as observation['state']; "
            "the scene provides none."
        )
    state = np.asarray(raw, dtype=np.float32).reshape(-1)
    if state.shape[0] != LIBERO_STATE_DIM:
        raise ROSCapabilityMismatch(
            f"{adapter_name} is a LIBERO-only checkpoint: it needs the 8-D canonical LIBERO "
            "state eef_pos(3) | axis-angle(3) | gripper_qpos(2) as observation['state']; "
            f"got {state.shape[0]}-D — use a LIBERO scene (e.g. libero_spatial)."
        )
    return state


def _resolve_control_mode(env_cfg: SimEnvironment) -> str:
    """Resolve the LIBERO OSC controller mode for this (scene, policy) pair.

    Precedence (explicit beats implicit, CLAUDE.md §1.4):

    1. ``scene.backend_options["control_mode"]`` — an explicit per-scene pin.
    2. The policy manifest's ``sim_env_control_mode`` — lets an absolute-control
       policy (xVLA) declare it needs ``"absolute"`` so it runs on the canonical
       ``libero_spatial.yaml`` without a duplicate per-policy scene.
    3. ``"relative"`` — LiberoEnv's OSC delta-EE default (SmolVLA / π0.5 / rldx1
       / molmoact2 / GR00T).
    """
    explicit = env_cfg.scene.backend_options.get("control_mode")
    if explicit is not None:
        return str(explicit)
    manifest = _load_manifest_for_spec(env_cfg.vla)
    declared = getattr(manifest, "sim_env_control_mode", None) if manifest is not None else None
    if declared:
        return str(declared)
    return "relative"


def _resolve_control_freq_hz(env_cfg: SimEnvironment) -> float | None:
    """``scene.backend_options["control_freq_hz"]`` as a positive float, or ``None``.

    ``None`` keeps LIBERO's native 20 Hz — the published benchmark protocol
    every ``rskills/*/eval/libero*.json`` number was measured at. A ``deploy
    sim`` scene pins the robot's ``action_spec.control_freq_hz`` here so one
    ``env.step`` is one control period (issue #358).

    Raises:
        ROSConfigError: a value that is not a positive number.
    """
    raw = env_cfg.scene.backend_options.get("control_freq_hz")
    if raw is None:
        return None
    try:
        hz = float(raw)  # type: ignore[arg-type]  # reason: opaque YAML value, validated below
    except (TypeError, ValueError) as exc:
        raise ROSConfigError(
            f"libero: backend_options.control_freq_hz must be a positive number, got {raw!r}"
        ) from exc
    if not hz > 0:
        raise ROSConfigError(
            f"libero: backend_options.control_freq_hz must be a positive number, got {raw!r}"
        )
    return hz


def _parse_task_id(task_id: str, scene_id: str) -> int:
    """Parse ``"<suite>/<int>"`` and validate ``<suite> == scene_id``.

    Args:
        task_id: Composite task identifier from ``TaskSpec.id``.
        scene_id: Expected suite name from ``SceneSpec.id``.

    Returns:
        The integer task index. The taskless deploy id
        ``"<suite>/_hal_deploy_noop"`` maps to task ``0`` — each LIBERO task
        is a distinct scene, so deploy boots the suite's first one.

    Raises:
        ROSConfigError: If the format is wrong or the suite mismatches.
    """
    parts = task_id.split("/", maxsplit=1)
    expected_parts = 2
    if len(parts) != expected_parts:
        raise ROSConfigError(f"libero task id must be '<suite>/<int>', got {task_id!r}")
    suite, idx = parts
    if suite != scene_id:
        raise ROSConfigError(
            f"libero task suite ({suite!r}) does not match scene id ({scene_id!r})"
        )
    if idx == _DEPLOY_NOOP_TASK:
        return 0
    try:
        return int(idx)
    except ValueError as exc:
        raise ROSConfigError(
            f"libero task index {idx!r} is not an integer (task_id={task_id!r})"
        ) from exc


@dataclass
class _LiberoSim:
    """Thin ``SimRollout`` wrapper around ``LiberoEnv``."""

    scene: SceneSpec
    task: TaskSpec
    _env: Any  # LiberoEnv (lazy-imported)
    _last_pixels: dict[str, np.ndarray]  # type: ignore[type-arg]  # reason: heterogeneous numpy dict
    # When True (set by SimAttachedHAL for deploy-sim) the episode runs
    # continuously: lerobot's inline reset-on-terminated is suppressed so a task
    # success / horizon does NOT re-randomise the scene mid-mission (which also
    # re-creates the MjData and orphans the passive viewer). openral sim run keeps
    # the default False (episodic benchmarking resets per episode).
    _continuous: bool = False
    # The robosuite control rate this env is built with (issue #358): re-pinned
    # before every reset, since robosuite re-reads its process-global physics dt
    # at each world rebuild and another scene in the process may have pinned its own.
    _rate_hz: float = 20.0

    def _robosuite_env(self) -> Any:
        """The robosuite task env that actually computes ``done``, or None.

        LIBERO nests it two wrappers deep — ``LiberoEnv._env`` is an
        ``OffScreenRenderEnv`` (which proxies ``.sim`` but does NOT carry
        ``done``/``ignore_done``); its ``.env`` is the real
        ``Libero_*_Manipulation`` robosuite env that latches ``done`` on
        horizon/success and hard-raises on a post-terminal step. Walk
        ``_env``/``env``/``unwrapped`` until we find the object carrying both
        ``ignore_done`` and ``horizon`` (robust to robosuite's cross-release
        re-layering) so ``enable_continuous`` targets the right env.
        """
        seen: set[int] = set()
        stack: list[Any] = [self._env]
        while stack:
            obj = stack.pop()
            if obj is None or id(obj) in seen:
                continue
            seen.add(id(obj))
            if hasattr(obj, "ignore_done") and hasattr(obj, "horizon"):
                return obj
            stack.extend(getattr(obj, child, None) for child in ("_env", "env", "unwrapped"))
        return None

    def enable_continuous(self) -> None:
        """Run the LIBERO episode continuously (deploy-sim).

        lerobot's ``LiberoEnv.step`` calls ``self.reset()`` inline the instant the
        task succeeds or the horizon is reached, re-randomising the whole scene —
        wrong for a multi-task deploy where the reasoner/mission own episode
        boundaries, and it orphans the MuJoCo viewer. Set the robosuite env's
        ``ignore_done`` so a continued (post-terminal) step does not raise, and
        ``step`` then swallows the inline reset. No-op for ``openral sim run``.

        ``LiberoEnv`` builds its underlying ``OffScreenRenderEnv`` *lazily* (on
        first ``reset``/``step``), and ``SimAttachedHAL`` calls this at
        ``__init__`` time — before ``connect()`` does the first reset — so the
        robosuite env usually does not exist yet here. ``reset`` therefore
        re-applies ``ignore_done`` after every reset; the eager attempt below
        only covers an already-built env.
        """
        self._continuous = True
        self._apply_ignore_done(warn_if_missing=False)

    def _apply_ignore_done(self, *, warn_if_missing: bool = True) -> None:
        """Set ``ignore_done`` on the robosuite env so ``done`` never latches.

        Without this, robosuite latches ``done`` at the horizon and the *next*
        step hard-raises "executing action in terminated episode", which the
        deploy-sim HAL recovers from by resetting — re-randomising the scene
        under a running policy (the exact mid-goal reset this suppresses).

        Args:
            warn_if_missing: Warn when the walk finds no robosuite env. The
                post-reset caller keeps the default (there the env MUST exist —
                silence would re-hide the original bug); the eager
                ``enable_continuous`` call passes ``False`` because it always
                runs before the lazily-built env exists and would otherwise
                warn on every normal deploy-sim startup.
        """
        rs = self._robosuite_env()
        if rs is None:
            if warn_if_missing:
                _log.warning(
                    "libero.enable_continuous.no_robosuite_env",
                    hint=(
                        "ignore_done not applied; a post-horizon step will raise "
                        "and reset the scene"
                    ),
                )
            return
        rs.ignore_done = True

    def reset(self, seed: int | None = None) -> Observation:
        # ponytail: covers explicit resets only; lerobot's inline reset-on-terminated
        # inside step() still reads whatever dt is current (continuous mode suppresses it).
        # No robosuite installed means no robosuite env (and no time base) to pin.
        if importlib.util.find_spec("robosuite") is not None:
            pin_robosuite_time_base(self._rate_hz)
        obs, _info = self._env.reset(seed=seed)
        # The reset materialised the lazily-built env (and may have re-created
        # it); in continuous mode ignore_done must land on the live instance.
        if self._continuous:
            self._apply_ignore_done()
        return self._wrap_obs(obs)

    def step(self, action: NDArray[np.float32]) -> StepResult:
        action_np = np.asarray(action, dtype=np.float32)
        if self._continuous:
            # Suppress LiberoEnv.step()'s inline ``self.reset()`` (re-randomises
            # the scene on terminated). robosuite ``ignore_done`` (enable_continuous)
            # keeps the continued step from raising, so the scene simply persists.
            libero_env = self._env
            saved_reset = libero_env.reset
            libero_env.reset = lambda *args, **kwargs: None
            try:
                obs, reward, terminated, truncated, info = libero_env.step(action_np)
            finally:
                libero_env.reset = saved_reset
            terminated = False
            truncated = False
        else:
            obs, reward, terminated, truncated, info = self._env.step(action_np)
        return StepResult(
            observation=self._wrap_obs(obs),
            reward=float(reward),
            terminated=bool(terminated),
            truncated=bool(truncated),
            info=dict(info),
        )

    @property
    def action_dim(self) -> int:
        """Flat action width the env's ``step`` accepts (LIBERO OSC_POSE = 7).

        ``SimAttachedHAL._probe_env_action_dim`` reads this so a
        cartesian rSkill's slot-packed action is sized to the LIBERO action
        space (6-D OSC end-effector delta + gripper) rather than the
        robosuite-mobile-manipulator fallback. Without it, ``openral deploy sim``
        on a standard LIBERO suite scene raised ``ROSConfigError`` at HAL
        ``connect`` and the franka HAL never configured.

        robosuite exposes the per-robot action width on each ``robots`` entry.
        The suite backend's ``self._env`` is lerobot's ``LiberoEnv``, which wraps
        robosuite's ``OffScreenRenderEnv`` on its private ``_env`` attr — so we
        walk the same wrapper chain ``mujoco_handles`` uses to find the env that
        carries ``robots``, robust to robosuite's cross-release re-layering.

        lerobot 0.6.0's ``LiberoEnv`` builds that ``OffScreenRenderEnv`` lazily
        (``_ensure_env`` on first reset/step), so ``self._env._env`` is ``None``
        until the env is materialized. The HAL probes ``action_dim`` at
        ``connect`` *before* the first reset, so trigger materialization here.
        """
        ensure = getattr(self._env, "_ensure_env", None)
        if callable(ensure):
            ensure()
        candidates = (
            getattr(self._env, "_env", None),
            self._env,
            getattr(getattr(self._env, "unwrapped", None), "_env", None),
        )
        robots = next(
            (getattr(c, "robots", None) for c in candidates if getattr(c, "robots", None)),
            None,
        )
        if robots is None:
            raise ROSConfigError(
                "_LiberoSim.action_dim: could not reach robosuite `robots` through "
                "the LiberoEnv wrapper chain to resolve the env action width."
            )
        return int(sum(int(r.action_dim) for r in robots))

    def render(self) -> NDArray[np.uint8] | None:
        agentview = self._last_pixels.get("image")
        if agentview is None:
            return None
        return agentview.copy().astype(np.uint8)

    def close(self) -> None:
        self._env.close()

    def held_gripper_commands(self) -> list[float] | None:
        """The jaw target robosuite's PandaGripper holds (``_robosuite_jaw``, #864).

        ``SimAttachedHAL`` records it as the applied jaw command on every path.
        """
        return held_gripper_commands(self._env)

    def mujoco_handles(self) -> tuple[mujoco.MjModel, mujoco.MjData] | None:
        """Reach through lerobot+robosuite to expose the underlying MuJoCo handles.

        ``self._env`` is lerobot's ``LiberoEnv``, which holds
        robosuite's ``OffScreenRenderEnv`` on its private ``_env`` attr;
        that env exposes ``.sim`` (a ``robosuite.utils.binding_utils.MjSim``)
        whose ``.model._model`` / ``.data._data`` are the raw
        ``mujoco.MjModel`` / ``MjData`` the passive viewer needs.

        Returns ``None`` (and the CLI falls back to offscreen) when any
        link in the chain is missing — robosuite reorganises these paths
        between releases.
        """
        candidates = (
            getattr(self._env, "_env", None),
            self._env,
            getattr(getattr(self._env, "unwrapped", None), "_env", None),
        )
        sim = next((getattr(c, "sim", None) for c in candidates if c is not None), None)
        if sim is None:
            return None
        model = getattr(getattr(sim, "model", None), "_model", None)
        data = getattr(getattr(sim, "data", None), "_data", None)
        if model is None or data is None:
            return None
        return model, data

    def sim_time_ns(self) -> int | None:
        """Elapsed MuJoCo sim time in ns, or None.

        Reads ``MjData.time`` off ``mujoco_handles``. Monotonic within an
        episode; the LIBERO env rewinds the clock on ``reset``.
        """
        return sim_time_ns_from_mujoco_handles(self.mujoco_handles())

    @property
    def sim_dt_per_tick_s(self) -> float | None:
        """Sim seconds one ``step`` advances: what robosuite's step loop integrates.

        ``SimAttachedHAL.connect`` holds this to the robot's control rate
        (issue #358): LIBERO's native 20 Hz under the 30 Hz ``franka_panda``
        runner is refused unless the scene pins ``control_freq_hz``. ``None``
        until lerobot has built its robosuite env (first ``reset``).
        """
        return sim_dt_per_tick_from_robosuite_env(self._env)

    def _wrap_obs(self, obs: dict[str, Any]) -> Observation:
        """Translate LiberoEnv obs into the eval-layer Observation schema."""
        pixels = obs.get("pixels", {})
        self._last_pixels = {k: np.asarray(v) for k, v in pixels.items()}

        # Build 8-D state: eef_pos(3) ‖ quat→axisangle(3) ‖ gripper_qpos(2).
        # Matches the LiberoProcessorStep convention used by lerobot/smolvla_libero.
        robot_state = obs.get("robot_state", {})
        eef = robot_state.get("eef", {})
        eef_pos = eef.get("pos")
        eef_quat = eef.get("quat")
        gripper_qpos = robot_state.get("gripper", {}).get("qpos")

        state_8d: NDArray[np.float32] = np.zeros(8, dtype=np.float32)
        if eef_pos is not None and eef_quat is not None:
            pos = np.asarray(eef_pos, dtype=np.float32)
            axisangle = _quat_to_axisangle(np.asarray(eef_quat, dtype=np.float32))
            gr = (
                np.asarray(gripper_qpos, dtype=np.float32)
                if gripper_qpos is not None
                else np.zeros(2, dtype=np.float32)
            )
            state_8d = np.concatenate([pos, axisangle, gr]).astype(np.float32)

        cam0 = self.scene.cameras[0] if len(self.scene.cameras) > 0 else "camera1"
        cam1 = self.scene.cameras[1] if len(self.scene.cameras) > 1 else "camera2"
        return {
            "images": {
                cam0: self._last_pixels.get("image", np.zeros((256, 256, 3), dtype=np.uint8)),
                cam1: self._last_pixels.get("image2", np.zeros((256, 256, 3), dtype=np.uint8)),
            },
            "state": state_8d,
            "task": getattr(self._env, "task_description", self.task.instruction),
            # Preserve the raw nested LiberoEnv observation for adapters that
            # need fields the canonical `state` drops (eef.mat, joints, qvel).
            "raw": obs,
        }


def _quat_to_axisangle(quat: NDArray[np.float32]) -> NDArray[np.float32]:
    """Convert a (4,) ``[x, y, z, w]`` quaternion to a (3,) axis-angle vector."""
    eps = 1e-10
    w = float(np.clip(quat[3], -1.0, 1.0))
    den = float(np.sqrt(max(0.0, 1.0 - w * w)))
    if den > eps:
        angle = 2.0 * np.arccos(w)
        axis = quat[:3] / den
        out: NDArray[np.float32] = (axis * angle).astype(np.float32)
        return out
    return np.zeros(3, dtype=np.float32)


def _seed_libero_config_if_absent() -> None:
    """Write LIBERO's ``~/.libero/config.yaml`` non-interactively when absent.

    ``libero.libero.__init__`` runs, at MODULE-IMPORT time, a first-run setup
    block that calls ``input("Do you want to specify a custom path ...")``
    whenever its config file does not yet exist. Under pytest's captured stdin
    (and any non-interactive process — a deploy-sim subprocess, a cron CI run)
    that ``input()`` raises ``OSError: reading from stdin while output is
    captured``, crashing the very first ``from lerobot.sim.integrations.libero import
    LiberoEnv`` before ``_ensure_libero_config_matches_active_install``
    below ever gets a chance to run.

    LIBERO only prompts when ``$LIBERO_CONFIG_PATH/config.yaml`` (default
    ``~/.libero/config.yaml``) is missing, and answering anything other than
    ``"y"`` makes it write its own default path dict. So we temporarily stub
    ``builtins.input`` to answer ``"n"`` and import ``libero.libero`` once:
    LIBERO writes the correct defaults for the active install itself (no
    fragile re-derivation of its path layout here), then we restore ``input``.
    Idempotent — a no-op once the config exists, so the real
    ``_ensure_libero_config_matches_active_install`` still owns the
    cross-venv repair on every subsequent build.
    """
    import builtins
    import os

    libero_config_path = os.environ.get("LIBERO_CONFIG_PATH", os.path.expanduser("~/.libero"))
    if os.path.exists(os.path.join(libero_config_path, "config.yaml")):
        return  # already seeded → libero.libero imports without prompting
    os.makedirs(libero_config_path, exist_ok=True)

    real_input = builtins.input
    builtins.input = lambda *args, **kwargs: "n"  # accept LIBERO's default paths
    try:
        import libero.libero  # noqa: F401  # reason: one-time default-config write
    finally:
        builtins.input = real_input


def _ensure_libero_config_matches_active_install() -> None:
    """Repoint LIBERO's global ``~/.libero/config.yaml`` at the ACTIVE install.

    LIBERO caches absolute benchmark / init-state / asset paths in a global
    ``~/.libero/config.yaml`` (or ``$LIBERO_CONFIG_PATH``). That file is
    written once from whichever ``libero`` package first generated it, so when
    a *different* venv imports libero — a sibling git worktree, or a deploy-sim
    launch subprocess whose venv differs from the one that seeded the config —
    ``get_libero_path("init_states")`` keeps resolving to the OTHER venv's path.
    If that path lacks the ``*.pruned_init`` files (e.g. an incomplete install),
    ``LiberoEnv`` construction dies with a ``FileNotFoundError`` deep in
    ``get_task_init_states``.

    Fix: when the configured ``init_states`` path is missing, regenerate the
    config from the *active* package's own location (``get_default_path_dict()``
    defaults to the dir of the imported ``libero.__file__``). Idempotent once the
    config already matches a complete install. This is a repair of a known
    pre-existing cross-venv path bug, not new behaviour.
    """
    import os

    from libero import libero as libero_pkg  # the active install's package

    try:
        init_states = libero_pkg.get_libero_path("init_states")
    except Exception:  # reason: unreadable/absent config → regenerate
        init_states = ""
    if init_states and os.path.isdir(init_states):
        return  # config already valid for this install

    import yaml

    defaults = libero_pkg.get_default_path_dict()
    config_file = libero_pkg.config_file
    os.makedirs(os.path.dirname(config_file), exist_ok=True)
    with open(config_file, "w") as f:
        yaml.safe_dump(defaults, f)
    _log.warning(
        "libero.config_repointed_to_active_install",
        config_file=config_file,
        init_states=defaults["init_states"],
        reason="configured init_states path was missing (stale cross-venv config)",
    )


def _build_libero_scene(env_cfg: SimEnvironment) -> _LiberoSim:
    """Lazily import ``lerobot.sim.integrations.libero`` and build a ``_LiberoSim``."""
    if env_cfg.scene.id not in _LIBERO_SUITES:
        raise ROSConfigError(
            f"libero scene id must be one of {_LIBERO_SUITES}, got {env_cfg.scene.id!r}"
        )

    from openral_sim._deps import ensure_backend_deps

    ensure_backend_deps("libero")

    # Seed ~/.libero/config.yaml BEFORE importing lerobot.sim.integrations.libero, which
    # transitively imports libero.libero whose module-level first-run input()
    # prompt crashes under captured/non-interactive stdin (see the helper).
    _seed_libero_config_if_absent()

    try:
        from lerobot.sim.integrations.libero import LiberoEnv, _get_suite
    except ImportError as exc:  # pragma: no cover - tested via runtime error path
        # ensure_backend_deps re-probes after running its plan so this
        # branch is only reached when the install ran but
        # lerobot.sim.integrations.libero still refuses to import (e.g. partial
        # C-extension compile failure). Keep the typed error so the
        # user has somewhere to look.
        raise ROSConfigError(
            "LIBERO backend installed but lerobot.sim.integrations.libero still refuses "
            "to import. Inspect the auto-install output above and re-run: "
            "CC=/usr/bin/gcc just sync --all-packages --group libero"
        ) from exc

    # Repair a stale cross-venv ~/.libero/config.yaml before any path lookup
    # (deploy-sim launch subprocesses + sibling worktrees seed it to the wrong
    # venv, breaking get_task_init_states with a FileNotFoundError).
    _ensure_libero_config_matches_active_install()

    task_index = _parse_task_id(env_cfg.task.id, env_cfg.scene.id)
    suite = _get_suite(env_cfg.scene.id)
    # ``control_mode`` is policy-dependent: SmolVLA / π0.5 emit deltas
    # (LiberoEnv default ``"relative"``) while xVLA emits absolute targets.
    # Resolved from the scene pin, else the policy manifest's
    # ``sim_env_control_mode``, else the relative default — so xVLA runs on the
    # canonical libero_spatial.yaml without a per-policy scene variant.
    control_mode = _resolve_control_mode(env_cfg)
    control_freq_hz = _resolve_control_freq_hz(env_cfg)
    env = LiberoEnv(
        task_suite=suite,
        task_id=task_index,
        task_suite_name=env_cfg.scene.id,
        obs_type="pixels_agent_pos",
        camera_name="agentview_image,robot0_eye_in_hand_image",
        observation_height=env_cfg.scene.observation_height,
        observation_width=env_cfg.scene.observation_width,
        episode_length=env_cfg.task.max_steps or 100,
        control_mode=control_mode,
    )
    if control_freq_hz is not None:
        # lerobot's LiberoEnv builds its OffScreenRenderEnv lazily with no
        # control rate (robosuite's native 20 Hz). A deploy scene pins the
        # robot's rate so one env.step is one control period (issue #358):
        # build the same env lerobot would (``LiberoEnv._ensure_env``) with
        # ``control_freq`` set, after shrinking robosuite's physics dt to
        # divide the period, and hand it to the wrapper before its first reset.
        from libero.libero.envs import OffScreenRenderEnv  # reason: scoped sim-only dep

        pin_robosuite_time_base(control_freq_hz)
        inner = OffScreenRenderEnv(
            bddl_file_name=env._task_bddl_file,
            camera_heights=env.observation_height,
            camera_widths=env.observation_width,
            control_freq=control_freq_hz,
        )
        inner.reset()
        env._env = inner
        _log.info(
            "libero.time_base.pinned",
            control_freq_hz=control_freq_hz,
            sim_dt_per_tick_s=round(sim_dt_per_tick_from_robosuite_env(inner) or 0.0, 6),
        )
    else:
        # The lazily built env keeps robosuite's native 20 Hz, but reads the
        # process-global physics dt at build time: restore the native one, in case
        # a deploy env earlier in this process shrank it for its own rate.
        pin_robosuite_time_base(20.0)
    return _LiberoSim(
        scene=env_cfg.scene,
        task=env_cfg.task,
        _env=env,
        _last_pixels={},
        _rate_hz=20.0 if control_freq_hz is None else control_freq_hz,
    )


for _suite in _LIBERO_SUITES:
    # LIBERO's MuJoCo physics hard-wire the Franka Panda; the scene rejects
    # any robot_id that disagrees so users get a typed ROSConfigError rather
    # than a silently-swapped robot.
    # robosuite's PandaGripper: -1 opens, +1 closes (format_action takes the sign).
    SCENES.register(
        _suite,
        fixed_robot="franka_panda",
        sim_clock=True,
        gripper_convention="normalized_close_symmetric",
        gripper_sign_only=True,
    )(_build_libero_scene)
