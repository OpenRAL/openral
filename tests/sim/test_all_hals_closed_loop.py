"""Cross-HAL integration test: close the read / snapshot / skill / send loop on every HAL twin.

Each per-HAL ``tests/sim/test_<robot>_hal_mujoco.py`` validates one HAL in isolation. This
suite runs the same loop over every twin:

    connect -> N times: read_state -> aggregator.snapshot -> skill.step -> send_action
    -> disconnect

If a HAL's joint indexing, units or schema doesn't line up with ``WorldStateAggregator`` and
``rSkillBase``, it fails here even when every per-robot test passes. The deploy graph's own
path (runner -> C++ safety kernel -> HAL node) is covered by the ROS integration tests; only
simulated twins are driven directly.

No mocks (CLAUDE.md §1.11): real HAL twins and a real ``WorldStateAggregator``. The skill is
a tiny ``_EchoCurrentPoseSkill`` that returns the current joint state as a 1-step
JOINT_POSITION chunk, a valid command for any embodiment.
"""

from __future__ import annotations

import time
from typing import TYPE_CHECKING

import pytest

# Module-level guards mirror the per-robot HAL sim tests.  We need both
# ``mujoco`` and ``robot_descriptions`` for the menagerie-backed HALs;
# ALOHA additionally needs ``gym_aloha`` — that check stays inside the
# ALOHA fixture so the other six HALs still run.
#
# Use try/except → boolean + `pytestmark.skipif` rather than module-level
# `pytest.skip(allow_module_level=True)`: with `tests/sim/__init__.py`
# making this directory a Package, a Skipped raised at module-import time
# poisons the whole `tests/sim` Package collection ("found no collectors
# for ..." on every sibling). Deferring the decision to `pytestmark`
# keeps this module importable when optional deps fail.
try:
    import mujoco  # noqa: F401
except Exception as exc:  # pragma: no cover - exercised when mujoco missing
    _MUJOCO_ERROR: str | None = str(exc)
else:
    _MUJOCO_ERROR = None

try:
    # Probe one menagerie MJCF to confirm robot_descriptions is on disk
    # and the menagerie repo is cloned.  All four MuJoCo-backed HAL twins
    # (UR / Franka / SO-100 / G1 / H1) use the same loader, so probing
    # one short-circuits collection if the optional dep is missing.
    from robot_descriptions import ur5e_mj_description as _menagerie_probe

    _ = _menagerie_probe.MJCF_PATH  # triggers the lazy clone / cache lookup
    _MENAGERIE_ERROR: str | None = None
except Exception as exc:  # pragma: no cover - cold-cache / no network
    _MENAGERIE_ERROR = str(exc)

from openral_core import Action, ControlMode, ROSConfigError
from openral_core.assets import AssetFetchError
from openral_core.schemas import WorldState
from openral_hal import (
    AlohaMujocoHAL,
    FrankaPandaHAL,
    G1MujocoHAL,
    H1MujocoHAL,
    H2MujocoHAL,
    SO100FollowerHAL,
    SO100MujocoHAL,
    UR5eHAL,
    UR10eHAL,
)
from openral_hal.protocol import HAL
from openral_hal.so100_sim import SO100DigitalTwin, SO100DigitalTwinConfig
from openral_rskill.base import rSkillBase
from openral_world_state.aggregator import WorldStateAggregator

if TYPE_CHECKING:
    from collections.abc import Callable

pytestmark = [
    pytest.mark.sim,
    pytest.mark.skipif(
        _MUJOCO_ERROR is not None,
        reason=f"mujoco unavailable: {_MUJOCO_ERROR}",
    ),
    pytest.mark.skipif(
        _MENAGERIE_ERROR is not None,
        reason=f"robot_descriptions unavailable: {_MENAGERIE_ERROR}",
    ),
]


# ── Trivial skill: echo current pose ─────────────────────────────────────────
# Reads ``world_state.joint_state.position`` and returns it verbatim as a
# 1-step JOINT_POSITION chunk.  This is the smallest skill that's also a
# **valid** skill for every HAL — the units are whatever the HAL's
# ``read_state`` returns (rad for arms, [0, 1] for SO-100 / Franka
# grippers, m for ALOHA fingers, ...).  Echoing the read pose is by
# construction a legal command, so the test signal is "does the wiring work".


class _EchoCurrentPoseSkill(rSkillBase):
    """Read the current joint pose, send it back unchanged.

    Counts ``step()`` invocations so the test can assert the skill ran every tick.
    """

    def __init__(self, n_joints: int, embodiment_tags: list[str]) -> None:
        super().__init__(name="echo_current_pose", embodiment_tags=embodiment_tags)
        self._n_joints = n_joints
        self.step_count = 0

    def _configure_impl(self) -> None: ...
    def _activate_impl(self) -> None: ...
    def _deactivate_impl(self) -> None: ...
    def _shutdown_impl(self) -> None: ...

    def _step_impl(self, world_state: WorldState) -> Action:
        self.step_count += 1
        # The aggregator's snapshot carries the HAL's just-read JointState.
        js = world_state.joint_state
        assert js is not None, "the snapshot must carry the joint state"
        positions = list(js.position)[: self._n_joints]
        # Pad just in case a future refactor changes the description
        # joint count out from under the skill — the test skill should
        # never be the failure cause.
        while len(positions) < self._n_joints:
            positions.append(0.0)
        return Action(
            control_mode=ControlMode.JOINT_POSITION,
            horizon=1,
            joint_targets=[positions],
            confidence=1.0,
            stamp_ns=time.time_ns(),
        )


# ── Per-HAL factories ────────────────────────────────────────────────────────
# Each factory returns a HAL instance with gravity disabled and a small
# ``settle_steps`` budget so the integration test runs fast (the per-robot
# HAL tests already validate closed-loop convergence; this one only needs
# to verify that connect / read / step / send / disconnect form a coherent
# stack with the skill and the aggregator).


def _so100_follower_factory() -> HAL:
    """SO-100 follower over the in-process digital twin (no serial port,
    no MuJoCo).  Validates that lerobot-driven HALs also fit
    the loop — the kinematic twin is a different code path from the
    MuJoCo-backed ``SO100MujocoHAL``."""
    twin = SO100DigitalTwin(SO100DigitalTwinConfig())
    return SO100FollowerHAL(robot=twin)


def _so100_mujoco_factory() -> HAL:
    return SO100MujocoHAL(gravity_enabled=False, settle_steps=10)


def _ur5e_factory() -> HAL:
    return UR5eHAL(gravity_enabled=False, settle_steps=10)


def _ur10e_factory() -> HAL:
    return UR10eHAL(gravity_enabled=False, settle_steps=10)


def _franka_factory() -> HAL:
    return FrankaPandaHAL(gravity_enabled=False, settle_steps=10)


def _aloha_factory() -> HAL:
    try:
        import gym_aloha  # noqa: F401
    except ModuleNotFoundError:
        pytest.skip(
            "gym-aloha not installed; ALOHA twin requires just sync --all-packages --group sim"
        )
    return AlohaMujocoHAL(gravity_enabled=False, settle_steps=10)


def _g1_factory() -> HAL:
    return G1MujocoHAL(gravity_enabled=False, settle_steps=10)


def _h1_factory() -> HAL:
    return H1MujocoHAL(gravity_enabled=False, settle_steps=10)


def _h2_factory() -> HAL:
    try:
        return H2MujocoHAL(gravity_enabled=False, settle_steps=10)
    except ROSConfigError as exc:  # the pinned unitree:h2 assets download on first use
        if isinstance(exc.__cause__, AssetFetchError):
            pytest.skip(f"H2 assets unavailable: {exc}")
        raise


# ``(label, factory, n_joints, embodiment_tag)`` per HAL.  The label is
# the pytest test id; the embodiment tag must match the description's
# tags so a future ``rSkill.check_compatibility`` call upstream of the
# skill passes (today it's not strictly required, but staying in
# contract keeps the test honest).
_HAL_CASES: list[tuple[str, Callable[[], HAL], int, str]] = [
    ("so100_follower", _so100_follower_factory, 6, "so100_follower"),
    ("so100_mujoco", _so100_mujoco_factory, 6, "so100_follower"),
    ("ur5e", _ur5e_factory, 6, "ur5e"),
    ("ur10e", _ur10e_factory, 6, "ur10e"),
    ("franka_panda", _franka_factory, 8, "franka_panda"),
    ("aloha_bimanual", _aloha_factory, 14, "aloha"),
    ("g1", _g1_factory, 29, "g1"),
    ("h1", _h1_factory, 19, "h1"),
    ("h2", _h2_factory, 31, "h2"),
]


# ── The matrix test ──────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "factory, n_joints, embodiment_tag",
    [(f, n, e) for (_, f, n, e) in _HAL_CASES],
    ids=[label for (label, _, _, _) in _HAL_CASES],
)
def test_hal_twin_closes_the_loop(
    factory: Callable[[], HAL],
    n_joints: int,
    embodiment_tag: str,
) -> None:
    """Ten echo ticks run without error, with every manifest joint reported by name."""
    hal = factory()
    aggregator = WorldStateAggregator(hal.description)
    assert len(hal.description.joints) == n_joints, (
        f"Description for {hal.description.name!r} declares "
        f"{len(hal.description.joints)} joints, test expected {n_joints}"
    )
    skill = _EchoCurrentPoseSkill(n_joints=n_joints, embodiment_tags=[embodiment_tag])
    skill.configure()
    skill.activate()
    hal.connect()
    try:
        for _ in range(10):
            state = hal.read_state()
            aggregator.update_joint_state(state)
            action = skill.step(aggregator.snapshot())
            assert isinstance(action, Action)
            hal.send_action(action)
        assert list(state.name) == [j.name for j in hal.description.joints]
        assert len(hal.read_state().position) == n_joints
    finally:
        hal.disconnect()
        skill.deactivate()
        skill.shutdown()
    assert skill.step_count == 10
