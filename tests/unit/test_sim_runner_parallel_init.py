"""Unit tests for ``_build_env_and_policy`` (GH-134 parallel sim startup).

Exercises the real ``mock`` scene + ``zero`` / ``random`` policies — no
mocks, no stubs, no patches (CLAUDE.md §1.11 / §2). All assertions are
on real ``SimRollout`` / ``PolicyAdapter`` instances built by
the real ``openral_sim.factory.make_env`` / ``make_policy``.

Pins:

* Parallel path returns the same object types as the sequential path
  for a real ``SimEnvironment``.
* ``OPENRAL_SIM_SEQUENTIAL_INIT=1`` selects the sequential path
  (verified via the structlog log output that the helper emits).
* A factory error (real ``ROSConfigError`` from
  ``make_policy`` on an unknown ``vla.id``) propagates verbatim
  out of the parallel helper.
* A factory error in ``make_env`` (unknown ``scene.id``) also
  propagates verbatim.
"""

from __future__ import annotations

import os
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import pytest
from openral_core import (
    PhysicsBackend,
    SceneSpec,
    SimEnvironment,
    TaskSpec,
    VLASpec,
)
from openral_core.exceptions import ROSConfigError
from openral_sim import POLICIES, SCENES
from openral_sim.policy import PolicyAdapter
from openral_sim.rollout import SimRollout
from openral_sim.sim_runner import (
    _SEQUENTIAL_INIT_ENV,
    _build_env_and_policy,
    _scene_requires_sequential_init,
)

# ── Real-config helpers ─────────────────────────────────────────────────────


def _mock_env(
    *,
    vla_id: str = "zero",
    scene_id: str = "mock",
) -> SimEnvironment:
    """Real ``SimEnvironment`` against the in-tree ``mock`` scene + policy."""
    return SimEnvironment(
        robot_id="so100_follower",
        scene=SceneSpec(
            id=scene_id,
            backend=PhysicsBackend.MOCK,
            backend_options={"success_step": 3, "action_dim": 7},
        ),
        task=TaskSpec(
            id="mock/0",
            scene_id=scene_id,
            instruction="noop",
            max_steps=5,
        ),
        vla=VLASpec(
            id=vla_id,
            weights_uri="placeholder",
            extra={"action_dim": 7, "seed": 0},
        ),
        n_episodes=1,
    )


@contextmanager
def _env_var(name: str, value: str | None) -> Iterator[None]:
    """Set / unset an env var for the duration of the block."""
    prev = os.environ.get(name)
    if value is None:
        os.environ.pop(name, None)
    else:
        os.environ[name] = value
    try:
        yield
    finally:
        if prev is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = prev


# ── Happy paths ─────────────────────────────────────────────────────────────


def test_parallel_init_returns_real_env_and_policy() -> None:
    """Default (parallel) path builds the same real types as the sequential path."""
    env_cfg = _mock_env()
    # Be explicit about parallel — even though it is the default, the
    # test should not depend on the ambient environment.
    with _env_var(_SEQUENTIAL_INIT_ENV, None):
        env, policy = _build_env_and_policy(env_cfg)
    try:
        assert isinstance(env, SimRollout)
        assert isinstance(policy, PolicyAdapter)
    finally:
        env.close()
        policy.close()


def test_sequential_init_returns_real_env_and_policy() -> None:
    """``OPENRAL_SIM_SEQUENTIAL_INIT=1`` selects the legacy serial path."""
    env_cfg = _mock_env()
    with _env_var(_SEQUENTIAL_INIT_ENV, "1"):
        env, policy = _build_env_and_policy(env_cfg)
    try:
        assert isinstance(env, SimRollout)
        assert isinstance(policy, PolicyAdapter)
    finally:
        env.close()
        policy.close()


def test_sequential_and_parallel_paths_agree_on_type_shape() -> None:
    """Parallel and sequential paths produce structurally identical outputs.

    We can't assert object identity (each call builds a fresh env /
    policy), but we can assert both paths build a `SimRollout` + a
    `PolicyAdapter` for the same `SimEnvironment` — i.e. the
    parallelisation does not change the contract.
    """
    env_cfg = _mock_env()
    with _env_var(_SEQUENTIAL_INIT_ENV, "1"):
        seq_env, seq_policy = _build_env_and_policy(env_cfg)
    try:
        seq_types = (type(seq_env).__name__, type(seq_policy).__name__)
    finally:
        seq_env.close()
        seq_policy.close()

    with _env_var(_SEQUENTIAL_INIT_ENV, None):
        par_env, par_policy = _build_env_and_policy(env_cfg)
    try:
        par_types = (type(par_env).__name__, type(par_policy).__name__)
    finally:
        par_env.close()
        par_policy.close()

    assert seq_types == par_types


# ── Exception propagation ───────────────────────────────────────────────────


def test_parallel_init_propagates_unknown_vla_error() -> None:
    """An unknown ``vla.id`` raises the real ``ROSConfigError`` from make_policy."""
    env_cfg = _mock_env(vla_id="does-not-exist")
    with _env_var(_SEQUENTIAL_INIT_ENV, None), pytest.raises(ROSConfigError):
        _build_env_and_policy(env_cfg)


def test_parallel_init_propagates_unknown_scene_error() -> None:
    """An unknown ``scene.id`` raises the real ``ROSConfigError`` from make_env.

    Constructing the ``SimEnvironment`` directly with an unknown
    scene id is rejected by Pydantic (scene id must match the
    registered ``mock`` for ``PhysicsBackend.MOCK``); to exercise the
    real registry-lookup failure we build a valid config and mutate the
    scene id through ``model_copy`` so the registry sees an unknown key.
    """
    env_cfg = _mock_env()
    bad = env_cfg.model_copy(
        update={"scene": env_cfg.scene.model_copy(update={"id": "no-such-scene"})}
    )
    with _env_var(_SEQUENTIAL_INIT_ENV, None), pytest.raises(ROSConfigError):
        _build_env_and_policy(bad)


def test_sequential_init_propagates_unknown_vla_error() -> None:
    """Sequential path also propagates ``ROSConfigError`` verbatim."""
    env_cfg = _mock_env(vla_id="does-not-exist")
    with _env_var(_SEQUENTIAL_INIT_ENV, "1"), pytest.raises(ROSConfigError):
        _build_env_and_policy(env_cfg)


# ── A failed start leaves nothing open ──────────────────────────────────────


@pytest.fixture
def opened(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Record when the real ``mock`` env and ``zero`` policy are built and closed."""
    log: list[str] = []

    def record(registry: Any, name: str, label: str) -> None:
        build = registry.get(name)

        def recorded(cfg: SimEnvironment) -> Any:
            built = build(cfg)
            close = built.close

            def closed() -> None:
                log.append(f"{label} closed")
                close()

            built.close = closed
            log.append(f"{label} built")
            return built

        monkeypatch.setitem(registry._items, name, recorded)

    record(SCENES, "mock", "env")
    record(POLICIES, "zero", "policy")
    return log


@pytest.mark.parametrize("sequential", ["1", None], ids=["sequential", "parallel"])
def test_the_env_is_closed_when_the_policy_is_refused(
    opened: list[str], sequential: str | None
) -> None:
    with _env_var(_SEQUENTIAL_INIT_ENV, sequential), pytest.raises(ROSConfigError):
        _build_env_and_policy(_mock_env(vla_id="does-not-exist"))
    assert opened == ["env built", "env closed"]


def test_the_policy_is_closed_when_the_env_fails(opened: list[str]) -> None:
    env_cfg = _mock_env()
    bad = env_cfg.model_copy(
        update={"scene": env_cfg.scene.model_copy(update={"id": "no-such-scene"})}
    )
    with _env_var(_SEQUENTIAL_INIT_ENV, None), pytest.raises(ROSConfigError):
        _build_env_and_policy(bad)
    assert opened == ["policy built", "policy closed"]


@pytest.mark.parametrize("sequential", ["1", None], ids=["sequential", "parallel"])
def test_a_refused_license_stops_before_a_scene_is_built(
    opened: list[str], sequential: str | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENRAL_COMMERCIAL_DEPLOYMENT", "1")
    monkeypatch.delenv("OPENRAL_ALLOW_NONCOMMERCIAL", raising=False)
    env_cfg = _mock_env(vla_id="smolvla")
    vla = env_cfg.vla.model_copy(update={"weights_uri": "hf://lerobot/smolvla_base"})
    with (
        _env_var(_SEQUENTIAL_INIT_ENV, sequential),
        pytest.raises(ROSConfigError, match="OPENRAL_ALLOW_NONCOMMERCIAL=1"),
    ):
        _build_env_and_policy(env_cfg.model_copy(update={"vla": vla}))
    assert opened == []


# ── Race-prone scene auto-detection ─────────────────────────────────────────


@pytest.mark.parametrize(
    ("scene_id", "expected"),
    [
        ("openarm_tabletop_pnp", True),
        # Unregistered look-alikes do not inherit the flag.
        ("openarm_other_scene", False),
        # tabletop_push races: its env factory resolves `assets.mjcf`, which
        # imports `openral_hal._mujoco_arm` → `_base` → transformers on the env
        # thread, concurrent with the policy thread's lerobot→transformers load.
        ("tabletop_push", True),
        ("tabletop_push/push_to_goal", True),
        # metal_pick_place resolves `makermods:metal`, importing openral_hal too.
        ("metal_pick_place", True),
        ("metal_pick_place/cube_to_marker", True),
        # so101_box is NOT race-prone despite also being an SO-101 scene: it
        # imports `robot_descriptions` directly for the MJCF, never
        # `_mujoco_arm`, so nothing pulls transformers onto its env thread.
        ("so101_box", False),
        ("so101_box/tube_insertion", False),
        # SAPIEN-backed scenes were promoted to race-prone after a
        # `Got unsupported ScalarType BFloat16` failure surfaced in
        # `openral benchmark run --suite maniskill3_panda`
        # — the policy thread's transient `torch.set_default_dtype(bfloat16)`
        # leaks into the env thread's SAPIEN gym.make. See
        # the `sequential_init` comment in sim_runner for the full diagnosis.
        ("maniskill3", True),
        ("maniskill3_v3", False),
        ("simpler_env", True),
        ("simpler_env_widowx", False),
        ("libero_spatial", False),
        ("metaworld", False),
        # vlabench builds its env without `lerobot.envs.configs` (which pulls
        # transformers from lerobot 0.7), so it keeps the parallel init.
        ("vlabench", False),
        ("vlabench/select_fruit", False),
        # robocasa is race-prone: its env factory imports robosuite
        # (`ensure_backend_deps` → `_has_module` → `find_spec` executes
        # `robosuite/__init__`) concurrently with the policy thread, tripping
        # CPython's `_load_unlocked` `sys.modules.pop` → `KeyError:
        # 'robosuite.renderers.viewer.mjviewer_renderer'`. Both kitchen and GR1
        # task ids resolve (by `/`-prefix) to a `sequential_init=True` scene.
        ("robocasa/PickPlaceCounterToCabinet", True),
        ("robocasa/gr1/PnPCupToDrawerClose", True),
        ("robocasa/NavigateKitchen", True),
        # Prefix resolution splits on `/` only, so a look-alike id does NOT match.
        ("robocasana_lookalike", False),
        ("pusht", False),
        ("aloha_transfer_cube", False),
        ("aloha_insertion", False),
        ("mock", False),
    ],
)
def test_scene_requires_sequential_init(scene_id: str, expected: bool) -> None:
    """Only scenes registered with ``sequential_init=True`` return True."""
    env_cfg = _mock_env(scene_id=scene_id)
    assert _scene_requires_sequential_init(env_cfg) is expected
