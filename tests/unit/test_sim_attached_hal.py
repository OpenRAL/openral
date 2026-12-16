"""Hermetic unit tests for ``openral_hal.sim_attached.SimAttachedHAL``.

CLAUDE.md §1.11 — real schemas + real Protocol exercise. The
``SimRollout`` Protocol boundary is satisfied by the test-only
``tests.unit.fakes.fake_sim_env.FakeSimEnv`` (a narrow recorder,
not a mock — see its docstring for which Protocol slice it
implements). The HAL Protocol is structural; what's under test is:

1. `pack_action_for_env` translates each supported ControlMode + row
   width correctly (and rejects the unsupported combinations cleanly).
2. `SimAttachedHAL` satisfies the HAL Protocol: connect/disconnect/
   read_state/send_action/estop semantics hold against a fake env.
3. `mujoco_handles()` forwards the env's handles when the env exposes
   them, returns None when it doesn't.

The robocasa-attached end-to-end exercise lives in
`tests/integration/test_panda_mobile_hal_lifecycle.py`.
"""

from __future__ import annotations

import json
import logging
import time
from itertools import pairwise
from typing import Any

import numpy as np
import pytest
from openral_core import (
    Action,
    ActionSpec,
    AttachedCollisionObject,
    AttachedCollisionPrimitive,
    AttachmentEvidenceKind,
    BoxShape,
    ClockOrigin,
    ControlMode,
    JointSpec,
    JointType,
    Pose6D,
    RobotCapabilities,
    RobotDescription,
    SafetyEnvelope,
    SceneSpec,
    TaskSpec,
)
from openral_core.exceptions import ROSConfigError, ROSRuntimeError
from openral_hal import sim_attached
from openral_hal.sim_attached import (
    SimAttachedHAL,
    pack_action_for_env,
)

from tests.unit.conftest import _CaptureProcessor
from tests.unit.fakes.fake_sim_env import FakeSimEnv, GroupStepFakeSimEnv

# ── pack_action_for_env ──────────────────────────────────────────────


def _two_dof_description() -> RobotDescription:
    return RobotDescription(
        name="panda_mobile_stub",
        embodiment_kind="mobile_manipulator",
        joints=[
            JointSpec(
                name="base_x",
                joint_type=JointType.PRISMATIC,
                parent_link="world",
                child_link="base_x_link",
                sim_joint_name="mobilebase0_joint_mobile_forward",
            ),
            JointSpec(
                name="base_y",
                joint_type=JointType.PRISMATIC,
                parent_link="base_x_link",
                child_link="base_y_link",
                sim_joint_name="mobilebase0_joint_mobile_side",
            ),
            JointSpec(
                name="base_yaw",
                joint_type=JointType.REVOLUTE,
                parent_link="base_y_link",
                child_link="base_link",
                sim_joint_name="mobilebase0_joint_mobile_yaw",
            ),
            *[
                JointSpec(
                    name=f"panda_joint{i}",
                    joint_type=JointType.REVOLUTE,
                    parent_link=(f"panda_link{i - 1}" if i > 1 else "base_link"),
                    child_link=f"panda_link{i}",
                    sim_joint_name=f"robot0_joint{i}",
                )
                for i in range(1, 8)
            ],
        ],
        capabilities=RobotCapabilities(embodiment_tags=["panda_mobile"]),
        safety=SafetyEnvelope(),
        base_joints=["base_x", "base_y", "base_yaw"],
    )


def test_pack_action_body_twist_maps_planar_components() -> None:
    """BODY_TWIST [vx, vy, vz, wx, wy, wz] → env [vx, vy, wz, 0, 0, ...]."""
    chunk = Action(
        control_mode=ControlMode.BODY_TWIST,
        horizon=1,
        body_twist=[[0.5, -0.25, 0.0, 0.0, 0.0, 0.75]],
    )
    out = pack_action_for_env(chunk, _two_dof_description(), env_action_dim=11)
    assert out.shape == (11,)
    assert out.dtype == np.float32
    assert float(out[0]) == 0.5
    assert float(out[1]) == -0.25
    assert float(out[2]) == 0.75
    # Arm + gripper slots stay zero.
    assert np.all(out[3:] == 0.0)


def test_deploy_sim_ignores_success_and_terminal_without_resetting() -> None:
    env = FakeSimEnv(
        action_dim=11,
        step_info={"is_success": True},
        step_terminated=True,
    )
    hal = SimAttachedHAL(env, _two_dof_description())
    hal.connect()
    for tick in (1, 2):
        hal.send_action(
            Action(
                control_mode=ControlMode.CARTESIAN_DELTA,
                cartesian_delta=[(0.0, 0.0, 0.0, 0.0, 0.0, 0.0)],
                tick_index=tick,
                tick_group_size=2,
            )
        )
        hal.send_action(
            Action(
                control_mode=ControlMode.GRIPPER_POSITION,
                gripper=[-1.0],
                tick_index=tick,
                tick_group_size=2,
            )
        )
    assert env.step_calls == 2
    assert env.reset_calls == [None]
    # The HAL READS the backend's success predicate (for the
    # ``sim.task_success`` signal) but never ACTS on it: no reset, no
    # terminal synthesis, no effect on the step count. ``step_info``'s
    # ``is_success`` is likewise carried, never interpreted.
    assert env.task_success_value is None
    assert hal.task_success() is None


def test_pack_action_joint_position_arm_only_fills_arm_slots() -> None:
    """JOINT_POSITION 7-vec lands at slots [3:10]."""
    arm = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7]
    chunk = Action(
        control_mode=ControlMode.JOINT_POSITION,
        horizon=1,
        joint_targets=[arm],
    )
    out = pack_action_for_env(chunk, _two_dof_description(), env_action_dim=11)
    assert out.shape == (11,)
    # Base slots stay 0.
    assert np.all(out[:3] == 0.0)
    assert list(out[3:10]) == pytest.approx(arm)
    # Gripper stays 0.
    assert float(out[10]) == 0.0


def test_pack_action_joint_position_full_fills_both() -> None:
    """JOINT_POSITION 10-vec drops the first 10 slots verbatim."""
    full = [0.5, 0.5, 0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7]
    chunk = Action(
        control_mode=ControlMode.JOINT_POSITION,
        horizon=1,
        joint_targets=[full],
    )
    out = pack_action_for_env(chunk, _two_dof_description(), env_action_dim=11)
    assert list(out[:10]) == pytest.approx(full)


def test_pack_action_cartesian_delta_packs_arm_slots() -> None:
    """CARTESIAN_DELTA fills slots [3:9] (arm OSC); base + gripper zero."""
    chunk = Action(
        control_mode=ControlMode.CARTESIAN_DELTA,
        horizon=1,
        cartesian_delta=[(0.01, 0.02, 0.03, 0.1, 0.2, 0.3)],
        cartesian_delta_scale=(0.05, 0.05, 0.05, 0.5, 0.5, 0.5),
        ee_name="panda_hand",
        frame_id="panda_link0",
    )
    out = pack_action_for_env(chunk, _two_dof_description(), env_action_dim=11)
    assert out.shape == (11,)
    # Base (0-2) zero, arm OSC (3-8) populated, gripper (10) zero.
    assert list(out[:3]) == [0.0, 0.0, 0.0]
    assert list(out[3:9]) == pytest.approx([0.01, 0.02, 0.03, 0.1, 0.2, 0.3])
    assert out[10] == 0.0


def test_multi_slot_tick_commits_one_atomic_env_step() -> None:
    env = FakeSimEnv(action_dim=11)
    hal = SimAttachedHAL(env, _two_dof_description())
    hal.connect()
    cart = Action(
        control_mode=ControlMode.CARTESIAN_DELTA,
        cartesian_delta=[(0.2, -0.1, 0.3, 0.0, 0.1, -0.2)],
        tick_index=1,
        tick_group_size=2,
    )
    grip = Action(
        control_mode=ControlMode.GRIPPER_POSITION,
        gripper=[-1.0],
        tick_index=1,
        tick_group_size=2,
    )
    hal.send_action(cart)
    assert env.step_calls == 0
    assert hal.last_committed_tick == 0
    hal.send_action(grip)
    assert env.step_calls == 1
    assert hal.last_committed_tick == 1
    assert env.last_action is not None and cart.cartesian_delta is not None
    assert list(env.last_action[3:9]) == pytest.approx(list(cart.cartesian_delta[0]))
    assert env.last_action[-1] == pytest.approx(-1.0)


def test_group_of_an_already_committed_tick_is_refused() -> None:
    """A replayed group of a committed tick must not step the sim again (audit B.md 3).

    The stale-tick guard used to live only in the OpenArm MuJoCo twin; this
    HAL serves the slot-dispatched R1Pro/B1K, RoboCasa365 and InternVLA-N1
    skills, and re-applied a replayed group.
    """
    env = FakeSimEnv(action_dim=11)
    hal = SimAttachedHAL(env, _two_dof_description())
    hal.connect()

    def _tick(tick: int) -> list[Action]:
        return [
            Action(
                control_mode=ControlMode.CARTESIAN_DELTA,
                cartesian_delta=[(0.2, -0.1, 0.3, 0.0, 0.1, -0.2)],
                tick_index=tick,
                tick_group_size=2,
            ),
            Action(
                control_mode=ControlMode.GRIPPER_POSITION,
                gripper=[-1.0],
                tick_index=tick,
                tick_group_size=2,
            ),
        ]

    for slot in _tick(3):
        hal.send_action(slot)
    assert (env.step_calls, hal.last_committed_tick) == (1, 3)
    for stale in (3, 2):  # not 1: above a watermark of 1 that is a restarted runner
        with pytest.raises(ROSRuntimeError, match="stale slot group"):
            hal.send_action(_tick(stale)[0])
    assert (env.step_calls, hal.last_committed_tick) == (1, 3)
    # Nothing was staged by the refusal: the next tick commits normally.
    for slot in _tick(4):
        hal.send_action(slot)
    assert (env.step_calls, hal.last_committed_tick) == (2, 4)


def _slot_tick(tick: int, session: int = 0) -> list[Action]:
    """One two-slot tick (Cartesian arm + gripper), as the runner dispatches it."""
    return [
        Action(
            control_mode=ControlMode.CARTESIAN_DELTA,
            cartesian_delta=[(0.2, -0.1, 0.3, 0.0, 0.1, -0.2)],
            tick_index=tick,
            tick_group_size=2,
            runner_session_id=session,
        ),
        Action(
            control_mode=ControlMode.GRIPPER_POSITION,
            gripper=[-1.0],
            tick_index=tick,
            tick_group_size=2,
            runner_session_id=session,
        ),
    ]


_RUNNER_A = 0xA11CE
_RUNNER_B = 0xB0B


def test_same_session_replay_is_refused_including_tick_one() -> None:
    """With a runner session id tick 1 is not a restart signal: it is a replay."""
    env = FakeSimEnv(action_dim=11)
    hal = SimAttachedHAL(env, _two_dof_description())
    hal.connect()
    for slot in _slot_tick(7, _RUNNER_A):
        hal.send_action(slot)
    for stale in (7, 4, 1):
        with pytest.raises(ROSRuntimeError, match="stale slot group"):
            hal.send_action(_slot_tick(stale, _RUNNER_A)[0])
    assert (env.step_calls, hal.last_committed_tick, hal.last_committed_session) == (
        1,
        7,
        _RUNNER_A,
    )


def test_new_session_adopted_on_commit_old_session_refused_after() -> None:
    """A new runner is adopted only when its group commits; then the old one is dead."""
    env = FakeSimEnv(action_dim=11)
    hal = SimAttachedHAL(env, _two_dof_description())
    hal.connect()
    for slot in _slot_tick(40, _RUNNER_A):
        hal.send_action(slot)
    first, second = _slot_tick(1, _RUNNER_B)
    hal.send_action(first)  # a stray new-session slot: staged, watermark untouched
    assert (hal.last_committed_tick, hal.last_committed_session) == (40, _RUNNER_A)
    hal.send_action(second)
    assert (env.step_calls, hal.last_committed_tick, hal.last_committed_session) == (
        2,
        1,
        _RUNNER_B,
    )
    # A late group of the dead runner numbered ABOVE the new watermark: a
    # tick-only rule would step it; the session rule refuses it.
    for slot in _slot_tick(41, _RUNNER_A):
        with pytest.raises(ROSRuntimeError, match="superseded"):
            hal.send_action(slot)
    assert env.step_calls == 2


def test_a_same_numbered_tick_of_two_sessions_never_merges() -> None:
    """The group in flight is keyed by (session, tick), not the tick alone.

    A new runner's first slot drops the old runner's partial tick (logged, not raised:
    that run is over) and opens its own tick, which commits on its own slots only.
    """
    env = FakeSimEnv(action_dim=11)
    hal = SimAttachedHAL(env, _two_dof_description())
    hal.connect()
    hal.send_action(_slot_tick(3, _RUNNER_A)[0])
    hal.send_action(_slot_tick(3, _RUNNER_B)[1])
    assert env.step_calls == 0
    hal.send_action(_slot_tick(3, _RUNNER_B)[0])
    assert (env.step_calls, hal.last_committed_tick, hal.last_committed_session) == (
        1,
        3,
        _RUNNER_B,
    )


def test_one_lost_slot_costs_one_tick_not_the_rest_of_the_run() -> None:
    """The slot that exposes an incomplete tick opens the next one.

    Regression: it was dropped with the partial tick, so the next tick was one slot short
    forever and every later tick lost its first slot the same way (Isaac deploy sim:
    3558 of 3584 policy ticks dropped, the arm never moved).
    """
    env = FakeSimEnv(action_dim=11)
    hal = SimAttachedHAL(env, _two_dof_description())
    hal.connect()
    hal.send_action(_slot_tick(1, _RUNNER_A)[0])  # tick 1's second slot is lost
    first, second = _slot_tick(2, _RUNNER_A)
    with pytest.raises(ROSRuntimeError, match="incomplete slot group"):
        hal.send_action(first)
    assert env.step_calls == 0  # the partial tick never steps
    hal.send_action(second)
    assert (env.step_calls, hal.last_committed_tick) == (1, 2)
    for slot in _slot_tick(3, _RUNNER_A):
        hal.send_action(slot)
    assert (env.step_calls, hal.last_committed_tick) == (2, 3)


def test_tick_one_after_a_higher_watermark_is_a_restarted_runner_everything_else_is_a_replay() -> (
    None
):
    """The slot-group tick rule (hazard log Entry 036) on ``SimAttachedHAL``.

    At or below the committed watermark is a replay, except tick 1 while the
    watermark is above 1, which is a restarted runner's fresh numbering.
    """
    env = FakeSimEnv(action_dim=11)
    hal = SimAttachedHAL(env, _two_dof_description())
    hal.connect()

    for slot in _slot_tick(7):
        hal.send_action(slot)
    assert (env.step_calls, hal.last_committed_tick) == (1, 7)
    for stale in (7, 5):
        with pytest.raises(ROSRuntimeError, match="stale slot group"):
            hal.send_action(_slot_tick(stale)[0])
    assert (env.step_calls, hal.last_committed_tick) == (1, 7)

    for slot in _slot_tick(1):  # a restarted runner: adopted
        hal.send_action(slot)
    assert (env.step_calls, hal.last_committed_tick) == (2, 1)

    with pytest.raises(ROSRuntimeError, match="stale slot group"):
        hal.send_action(_slot_tick(1)[0])
    assert (env.step_calls, hal.last_committed_tick) == (2, 1)


def test_a_stray_tick_one_slot_does_not_drop_the_watermark() -> None:
    """Adopting a restart is decided per slot but applied on commit.

    One delayed tick-1 slot from the OLD runner must not reset the watermark: the
    old runner's other in-flight ticks would then be re-admitted and stepped.
    """
    env = FakeSimEnv(action_dim=11)
    hal = SimAttachedHAL(env, _two_dof_description())
    hal.connect()
    for slot in _slot_tick(9):
        hal.send_action(slot)
    hal.send_action(_slot_tick(1)[0])  # staged, not committed
    assert hal.last_committed_tick == 9
    with pytest.raises(ROSRuntimeError):
        hal.send_action(_slot_tick(5)[0])
    for slot in _slot_tick(5):
        with pytest.raises(ROSRuntimeError, match="stale slot group"):
            hal.send_action(slot)
    assert (env.step_calls, hal.last_committed_tick) == (1, 9)


def test_estop_keeps_the_watermark_so_a_pre_stop_tick_is_still_refused() -> None:
    env = FakeSimEnv(action_dim=11)
    hal = SimAttachedHAL(env, _two_dof_description())
    hal.connect()
    for tick in (1, 2, 3):
        for slot in _slot_tick(tick):
            hal.send_action(slot)
    hal.estop()
    hal.reset_estop()
    assert hal.last_committed_tick == 3
    with pytest.raises(ROSRuntimeError, match="stale slot group"):
        hal.send_action(_slot_tick(3)[0])
    assert env.step_calls == 3
    # A reconnect (env reset) clears it: numbering restarts.
    hal.disconnect()
    hal.connect()
    assert hal.last_committed_tick == 0


def test_pack_action_gripper_position_packs_last_slot() -> None:
    """GRIPPER_POSITION fills the trailing slot; arm + base zero."""
    chunk = Action(
        control_mode=ControlMode.GRIPPER_POSITION,
        horizon=1,
        gripper=[0.42],
        ee_name="panda_gripper",
    )
    out = pack_action_for_env(chunk, _two_dof_description(), env_action_dim=11)
    assert out.shape == (11,)
    assert out[-1] == pytest.approx(0.42)
    assert all(v == 0.0 for v in out[:-1])


def test_pack_action_rejects_other_modes() -> None:
    """An unsupported mode raises ROSConfigError with the actual mode in the message."""
    chunk = Action(
        control_mode=ControlMode.JOINT_VELOCITY,
        horizon=1,
        joint_targets=[[0.1, 0.2, 0.3]],
    )
    with pytest.raises(ROSConfigError, match="JOINT_VELOCITY"):
        pack_action_for_env(chunk, _two_dof_description(), env_action_dim=11)


def test_pack_action_rejects_wrong_row_width() -> None:
    """Wrong row width for the declared mode is caught at Action construction.

    ``Action.body_twist: list[tuple[float, ..., 6]]`` enforces
    the 6-tuple shape at Pydantic-validation time, so a 3-wide body twist
    is rejected before ever reaching ``pack_action_for_env``. The HAL's
    runtime guard inside ``pack_action_for_env`` survives as defence in
    depth for paths that bypass schema validation.
    """
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        Action(
            control_mode=ControlMode.BODY_TWIST,
            horizon=1,
            body_twist=[[0.1, 0.2, 0.3]],  # 3 instead of 6 — Pydantic rejects
        )


# ── SimAttachedHAL — uses the FakeSimEnv at tests/unit/fakes/ ──────────


def test_sim_attached_hal_connect_resets_env_and_probes_action_dim() -> None:
    """`connect` resets the env at the requested seed and lets the next
    `send_action` route the chunk into the probed action_dim slot count.
    """
    env = FakeSimEnv(action_dim=11)
    hal = SimAttachedHAL(env, _two_dof_description(), env_reset_seed=42)
    hal.connect()
    assert env.reset_calls == [42]
    # Exercise the public contract: a JOINT_POSITION send_action call
    # after connect produces an env-shaped action vector. (BODY_TWIST
    # takes the direct-qpos path and skips env.step — covered
    # separately by ``test_body_twist_advances_mujoco_qpos``.)
    chunk = Action(
        control_mode=ControlMode.JOINT_POSITION,
        horizon=1,
        joint_targets=[[0.0] * 7],
    )
    hal.send_action(chunk)
    assert env.last_action is not None
    assert env.last_action.shape == (11,)


def test_sim_attached_hal_send_action_packs_and_steps_env() -> None:
    """JOINT_POSITION still flows through ``env.step`` (BODY_TWIST does not — see below)."""
    env = FakeSimEnv(action_dim=11)
    hal = SimAttachedHAL(env, _two_dof_description())
    hal.connect()
    chunk = Action(
        control_mode=ControlMode.JOINT_POSITION,
        horizon=1,
        joint_targets=[[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7]],
    )
    hal.send_action(chunk)
    assert env.step_calls == 1
    assert env.last_action is not None
    assert env.last_action.shape == (11,)
    # Arm targets land in slots [3:10].
    assert float(env.last_action[3]) == pytest.approx(0.1, abs=1e-6)
    assert float(env.last_action[9]) == pytest.approx(0.7, abs=1e-6)


def test_sim_attached_hal_notifies_post_step_observer_once_per_env_step() -> None:
    env = FakeSimEnv(action_dim=11)
    hal = SimAttachedHAL(env, _two_dof_description())
    observed_steps: list[int] = []

    def observe() -> None:
        observed_steps.append(env.step_calls)

    hal.add_post_step_observer(observe)
    hal.add_post_step_observer(observe)
    hal.connect()

    hal.send_action(_joint_position_chunk())

    assert observed_steps == [1]


def test_sim_attached_hal_estop_drops_subsequent_sends() -> None:
    """Estop is mode-agnostic — gates JOINT_POSITION env.step + BODY_TWIST qpos write."""
    env = FakeSimEnv(action_dim=11)
    hal = SimAttachedHAL(env, _two_dof_description())
    hal.connect()
    hal.estop()
    chunk = Action(
        control_mode=ControlMode.JOINT_POSITION,
        horizon=1,
        joint_targets=[[0.0] * 7],
    )
    hal.send_action(chunk)
    # Estopped: env.step was NOT called.
    assert env.step_calls == 0
    # Resetting the latch reenables actuation.
    hal.reset_estop()
    hal.send_action(chunk)
    assert env.step_calls == 1


def test_sim_attached_hal_read_state_without_handles_or_positions_refuses() -> None:
    """No MJCF handles and no ``obs["joint_positions"]`` → refuse, never zeros.

    A zero-padded JointState passed the supervisor's per-row width check while
    describing a pose the robot was not in.
    """
    env = FakeSimEnv(handles=None)
    hal = SimAttachedHAL(env, _two_dof_description())
    hal.connect()
    with pytest.raises(ROSRuntimeError, match="no measured joint positions"):
        hal.read_state()


def _gravity_arm_mjcf(*, drop: str | None = None) -> str:
    """Every ``_two_dof_description`` joint as a hinge/slide; a 2 kg link on a geared motor.

    The base joints and the other arm joints are present but unactuated (their effort is a
    real 0.0); ``drop`` leaves one joint out of the MJCF.
    """
    names = [
        "mobilebase0_joint_mobile_forward",
        "mobilebase0_joint_mobile_side",
        "mobilebase0_joint_mobile_yaw",
        *[f"robot0_joint{i}" for i in range(1, 8) if i != 2],
    ]
    spare = "".join(
        f'<body name="b_{n}"><joint name="{n}" type="slide" axis="0 0 1"/>'
        f'<geom type="sphere" size="0.01" mass="0.1"/></body>'
        for n in names
        if n != drop
    )
    return f"""
<mujoco>
  <option gravity="0 0 0"/>
  <worldbody>
    <body name="link">
      <joint name="robot0_joint2" type="hinge" axis="0 1 0"/>
      <geom type="capsule" fromto="0 0 0 0.5 0 0" size="0.02" mass="2"/>
    </body>
    {spare}
  </worldbody>
  <actuator>
    <motor joint="robot0_joint2" gear="3"/>
  </actuator>
</mujoco>
"""


def test_sim_attached_hal_read_state_effort_is_the_actuator_force() -> None:
    """``effort`` is MuJoCo's per-DOF actuator force (gear applied), not zeros (#373).

    Real MuJoCo: a geared motor applies a known torque on ``robot0_joint2``; the
    generalized force it puts on the joint — what a current-sensing drive reports —
    reaches ``effort`` on that row, and unactuated joints read a real 0.0.
    """
    mujoco = pytest.importorskip("mujoco")
    model = mujoco.MjModel.from_xml_string(_gravity_arm_mjcf())
    data = mujoco.MjData(model)
    data.ctrl[0] = 1.5
    mujoco.mj_forward(model, data)
    desc = _two_dof_description()
    hal = SimAttachedHAL(FakeSimEnv(handles=(model, data)), desc)
    hal.connect()
    state = hal.read_state()
    assert len(state.effort) == len(desc.joints)
    j2 = state.name.index("panda_joint2")
    assert state.effort[j2] == pytest.approx(4.5)  # ctrl 1.5 x gear 3
    assert [e for i, e in enumerate(state.effort) if i != j2] == [0.0] * (len(desc.joints) - 1)


def test_sim_attached_hal_effort_is_empty_when_a_joint_is_unmeasured() -> None:
    """A manifest joint missing from the MJCF makes ``effort`` empty, never a zero row."""
    mujoco = pytest.importorskip("mujoco")
    model = mujoco.MjModel.from_xml_string(_gravity_arm_mjcf(drop="robot0_joint5"))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    hal = SimAttachedHAL(FakeSimEnv(handles=(model, data)), _two_dof_description())
    hal.connect()
    state = hal.read_state()
    assert len(state.position) == 10
    assert state.effort == []


def test_sim_attached_hal_read_state_before_connect_raises() -> None:
    env = FakeSimEnv()
    hal = SimAttachedHAL(env, _two_dof_description())
    with pytest.raises(ROSRuntimeError, match="before connect"):
        hal.read_state()


def test_sim_attached_hal_send_action_before_connect_raises() -> None:
    env = FakeSimEnv()
    hal = SimAttachedHAL(env, _two_dof_description())
    chunk = Action(
        control_mode=ControlMode.BODY_TWIST,
        horizon=1,
        body_twist=[[0.0] * 6],
    )
    with pytest.raises(ROSRuntimeError, match="before connect"):
        hal.send_action(chunk)


def test_sim_attached_hal_mujoco_handles_forwards_env_handles() -> None:
    """When the env exposes (model, data), the HAL forwards them verbatim."""
    sentinel_model = object()
    sentinel_data = object()
    env = FakeSimEnv(handles=(sentinel_model, sentinel_data))
    hal = SimAttachedHAL(env, _two_dof_description())
    handles = hal.mujoco_handles()
    assert handles is not None
    assert handles[0] is sentinel_model
    assert handles[1] is sentinel_data


_ATTACHMENT_MJCF = """
<mujoco model="attached_objects">
  <worldbody>
    <body name="payload_a">
      <geom type="box" size="0.1 0.02 0.02"/>
      <body name="payload_a_child">
        <geom type="sphere" size="0.01"/>
      </body>
    </body>
    <body name="payload_b">
      <geom type="sphere" size="0.03"/>
    </body>
  </worldbody>
</mujoco>
"""


def _attached_object(object_id: str, body_name: str) -> AttachedCollisionObject:
    return AttachedCollisionObject(
        object_id=object_id,
        attach_link="panda_link7",
        touch_links=["panda_finger_pair"],
        primitives=[
            AttachedCollisionPrimitive(
                shape=BoxShape(half_extents_m=(0.1, 0.02, 0.02)),
                pose_in_object=Pose6D(
                    xyz=(0.0, 0.0, 0.0),
                    quat_xyzw=(0.0, 0.0, 0.0, 1.0),
                    frame_id=object_id,
                ),
            )
        ],
        pose_in_link=Pose6D(
            xyz=(0.0, 0.0, 0.1),
            quat_xyzw=(0.0, 0.0, 0.0, 1.0),
            frame_id="panda_link7",
        ),
        confidence=1.0,
        evidence_kind=AttachmentEvidenceKind.SIM_CONTACT,
        evidence_ref=f"mujoco_body:{body_name}",
        stamp_ns=1,
    )


def test_multiple_attached_bodies_are_resolved_atomically() -> None:
    """Multipart and multiple payload bodies enter one exact depth mask."""
    mujoco = pytest.importorskip("mujoco")
    model = mujoco.MjModel.from_xml_string(_ATTACHMENT_MJCF)
    data = mujoco.MjData(model)
    hal = SimAttachedHAL(
        FakeSimEnv(handles=(model, data)),
        _two_dof_description(),
    )

    hal.update_attached_objects(
        [
            _attached_object("baguette_seed1", "payload_a"),
            _attached_object("cabinet_handle_tool", "payload_b"),
        ]
    )

    names = {
        mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, body_id)
        for body_id in hal.read_attached_body_ids()
    }
    assert names == {"payload_a", "payload_a_child", "payload_b"}
    assert [obj.object_id for obj in hal.read_attached_objects()] == [
        "baguette_seed1",
        "cabinet_handle_tool",
    ]


def test_invalid_attachment_update_preserves_previous_snapshot() -> None:
    """Unknown sim identity fails before replacing the active payload set."""
    mujoco = pytest.importorskip("mujoco")
    model = mujoco.MjModel.from_xml_string(_ATTACHMENT_MJCF)
    data = mujoco.MjData(model)
    hal = SimAttachedHAL(
        FakeSimEnv(handles=(model, data)),
        _two_dof_description(),
    )
    valid = _attached_object("baguette_seed1", "payload_a")
    hal.update_attached_objects([valid])

    with pytest.raises(ROSConfigError, match="unknown MuJoCo body"):
        hal.update_attached_objects([_attached_object("cabinet_handle_tool", "missing_payload")])

    assert hal.read_attached_objects() == [valid]


# ── BODY_TWIST direct-qpos integrator (issue B fix) ──────────────────────────


_PLANAR_BASE_MJCF = """
<mujoco>
  <worldbody>
    <body name="base">
      <joint name="mobilebase0_joint_mobile_forward" type="slide" axis="1 0 0"/>
      <joint name="mobilebase0_joint_mobile_side"    type="slide" axis="0 1 0"/>
      <joint name="mobilebase0_joint_mobile_yaw"     type="hinge" axis="0 0 1"/>
      <geom type="box" size="0.2 0.2 0.1"/>
    </body>
  </worldbody>
</mujoco>
"""


def _build_planar_base_mjcf() -> tuple[Any, Any]:  # reason: mujoco ships no stubs
    """Construct a real MuJoCo MjModel/MjData from a 3-joint MJCF.

    Mirrors the panda_mobile base layout (forward + side + yaw)
    that ``description.base_joints`` resolves through ``sim_joint_name``.
    Real MuJoCo — no faking — per CLAUDE.md §1.11.
    """
    import mujoco  # reason: optional dep, only needed when this test runs

    model = mujoco.MjModel.from_xml_string(_PLANAR_BASE_MJCF)
    data = mujoco.MjData(model)
    return model, data


def _qpos_addr(model: object, joint_name: str) -> int:
    import mujoco

    jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, joint_name)
    return int(model.jnt_qposadr[jid])  # type: ignore[attr-defined]


def test_body_twist_advances_mujoco_qpos() -> None:
    """BODY_TWIST writes base qpos directly and advances the logical sim timestep."""
    model, data = _build_planar_base_mjcf()
    env = FakeSimEnv(
        action_dim=11,
        handles=(model, data),
        has_sim_clock=True,
        sim_time_from_mujoco=True,
    )
    hal = SimAttachedHAL(env, _two_dof_description(), body_twist_dt_s=0.05)
    hal.connect()

    fwd_addr = _qpos_addr(model, "mobilebase0_joint_mobile_forward")
    side_addr = _qpos_addr(model, "mobilebase0_joint_mobile_side")
    yaw_addr = _qpos_addr(model, "mobilebase0_joint_mobile_yaw")
    assert float(data.qpos[fwd_addr]) == pytest.approx(0.0)

    # Drive forward at 1 m/s for one 0.05 s tick → forward qpos += 0.05.
    chunk = Action(
        control_mode=ControlMode.BODY_TWIST,
        horizon=1,
        body_twist=[[1.0, 0.0, 0.0, 0.0, 0.0, 0.0]],
    )
    hal.send_action(chunk)
    assert float(data.qpos[fwd_addr]) == pytest.approx(0.05, abs=1e-9)
    assert float(data.qpos[side_addr]) == pytest.approx(0.0, abs=1e-9)
    assert float(data.qpos[yaw_addr]) == pytest.approx(0.0, abs=1e-9)
    # Direct-qpos is still one simulation timestep. This is the deploy-sim
    # /clock contract: Nav2 BODY_TWIST streams must not freeze sim time just
    # because the base bypasses env.step.
    assert float(data.time) == pytest.approx(0.05, abs=1e-12)
    assert hal.sim_time_ns() == 50_000_000
    # Crucial: env.step was NOT called — the integrator bypasses the
    # robocasa composite controller (which doesn't honour planar
    # velocities in slots 0-2 on this scene).
    assert env.step_calls == 0


def test_body_twist_negative_x_moves_backward() -> None:
    """User's "move back 1 meter" → 20 ticks at vx=-1.0 advances by -1.0 m."""
    model, data = _build_planar_base_mjcf()
    env = FakeSimEnv(action_dim=11, handles=(model, data))
    hal = SimAttachedHAL(env, _two_dof_description(), body_twist_dt_s=0.05)
    hal.connect()
    fwd_addr = _qpos_addr(model, "mobilebase0_joint_mobile_forward")

    chunk = Action(
        control_mode=ControlMode.BODY_TWIST,
        horizon=1,
        body_twist=[[-1.0, 0.0, 0.0, 0.0, 0.0, 0.0]],
    )
    for _ in range(20):
        hal.send_action(chunk)
    # 20 * (-1.0 * 0.05) = -1.0 m.
    assert float(data.qpos[fwd_addr]) == pytest.approx(-1.0, abs=1e-9)


def test_body_twist_rotates_body_to_world_by_yaw() -> None:
    """Body-frame vx with non-zero yaw lands as a world-frame xy delta."""
    import math

    model, data = _build_planar_base_mjcf()
    env = FakeSimEnv(action_dim=11, handles=(model, data))
    hal = SimAttachedHAL(env, _two_dof_description(), body_twist_dt_s=0.05)
    hal.connect()

    fwd_addr = _qpos_addr(model, "mobilebase0_joint_mobile_forward")
    side_addr = _qpos_addr(model, "mobilebase0_joint_mobile_side")
    yaw_addr = _qpos_addr(model, "mobilebase0_joint_mobile_yaw")

    # Set yaw = +π/2 (robot facing world +y).
    data.qpos[yaw_addr] = math.pi / 2.0

    # Body-frame "forward" (vx=1) should advance world-frame +y.
    chunk = Action(
        control_mode=ControlMode.BODY_TWIST,
        horizon=1,
        body_twist=[[1.0, 0.0, 0.0, 0.0, 0.0, 0.0]],
    )
    hal.send_action(chunk)
    assert float(data.qpos[fwd_addr]) == pytest.approx(0.0, abs=1e-9)
    assert float(data.qpos[side_addr]) == pytest.approx(0.05, abs=1e-9)


def test_body_twist_yaw_wraps_to_pm_pi() -> None:
    """Long sessions don't accumulate yaw drift — wrap to [-π, π]."""
    import math

    model, data = _build_planar_base_mjcf()
    env = FakeSimEnv(action_dim=11, handles=(model, data))
    hal = SimAttachedHAL(env, _two_dof_description(), body_twist_dt_s=0.05)
    hal.connect()
    yaw_addr = _qpos_addr(model, "mobilebase0_joint_mobile_yaw")

    # Pre-set yaw near +π so one wz tick wraps it past.
    data.qpos[yaw_addr] = math.pi - 0.01
    chunk = Action(
        control_mode=ControlMode.BODY_TWIST,
        horizon=1,
        body_twist=[[0.0, 0.0, 0.0, 0.0, 0.0, 1.0]],  # wz = 1 rad/s
    )
    hal.send_action(chunk)
    yaw_after = float(data.qpos[yaw_addr])
    # 0.01 + 0.05 = 0.06 over +π → wrapped to roughly -π + 0.04.
    assert -math.pi <= yaw_after <= math.pi
    assert yaw_after == pytest.approx(-math.pi + 0.04, abs=1e-9)


def test_body_twist_refreshes_base_pose_6dof_for_odom() -> None:
    """Regression: a BODY_TWIST must refresh ``base_pose_6dof`` (the /odom source).

    The bug this guards against: ``_apply_body_twist_to_qpos`` writes the
    base qpos and calls ``refresh_obs``, but the refresh-merge dropped the
    ``raw_proprio`` block — so ``base_pose_6dof`` (which the panda_mobile
    lifecycle node publishes as ``/odom`` + ``odom → base_link``) kept
    returning the connect-time pose. The base physically moved while
    ``/odom`` reported it standing still, breaking Nav2's feedback loop:
    on a "move backwards" command the robot drove in circles, never
    seeing progress toward the goal. With the merge in place, ``/odom``
    tracks the base again.
    """
    model, data = _build_planar_base_mjcf()
    env = FakeSimEnv(
        action_dim=11,
        handles=(model, data),
        emit_proprio=True,
        base_joint_names=(
            "mobilebase0_joint_mobile_forward",
            "mobilebase0_joint_mobile_side",
            "mobilebase0_joint_mobile_yaw",
        ),
        base_z=0.7,
    )
    hal = SimAttachedHAL(env, _two_dof_description(), body_twist_dt_s=0.05)
    hal.connect()

    # Connect-time pose: base at origin, platform height 0.70.
    pose0 = hal.base_pose_6dof()
    assert pose0 is not None
    (x0, y0, z0), _quat0 = pose0
    assert (x0, y0, z0) == pytest.approx((0.0, 0.0, 0.7), abs=1e-9)

    # Back up at 1 m/s for 10 ticks → forward qpos = -0.5 m.
    chunk = Action(
        control_mode=ControlMode.BODY_TWIST,
        horizon=1,
        body_twist=[[-1.0, 0.0, 0.0, 0.0, 0.0, 0.0]],
    )
    for _ in range(10):
        hal.send_action(chunk)

    pose1 = hal.base_pose_6dof()
    assert pose1 is not None
    (x1, y1, z1), _quat1 = pose1
    # The /odom-facing pose tracks the moved base — NOT frozen at 0.0.
    assert x1 == pytest.approx(-0.5, abs=1e-9)
    assert y1 == pytest.approx(0.0, abs=1e-9)
    assert z1 == pytest.approx(0.7, abs=1e-9)


def test_base_twist_latches_command_for_odom() -> None:
    """``base_twist`` (the /odom twist source) tracks the last BODY_TWIST."""
    model, data = _build_planar_base_mjcf()
    env = FakeSimEnv(action_dim=11, handles=(model, data))
    hal = SimAttachedHAL(env, _two_dof_description(), body_twist_dt_s=0.05)
    hal.connect()

    # Idle before any command.
    assert hal.base_twist == (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

    hal.send_action(
        Action(
            control_mode=ControlMode.BODY_TWIST,
            horizon=1,
            body_twist=[[-0.3, 0.1, 0.0, 0.0, 0.0, 0.2]],
        )
    )
    # vz / wx / wy are forced to 0 (planar base); vx, vy, wz pass through.
    assert hal.base_twist == pytest.approx((-0.3, 0.1, 0.0, 0.0, 0.0, 0.2))

    # A non-BODY_TWIST action clears the latch — the base is no longer
    # velocity-commanded, so /odom must not report a stale velocity.
    hal.send_action(
        Action(
            control_mode=ControlMode.CARTESIAN_DELTA,
            horizon=1,
            cartesian_delta=[[0.0, 0.0, 0.0, 0.0, 0.0, 0.0]],
        )
    )
    assert hal.base_twist == (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)


def test_a_measured_base_twist_is_odoms_over_the_command() -> None:
    """#788: a backend that measures its base (``obs["base_twist"]``, the Isaac wheel base)
    reports that, not the latched command, so a base coasting on after a zero command reads
    as moving; a malformed measurement raises rather than falling back to the command."""
    model, data = _build_planar_base_mjcf()
    env = FakeSimEnv(action_dim=11, handles=(model, data))
    hal = SimAttachedHAL(env, _two_dof_description(), body_twist_dt_s=0.05)
    hal.connect()
    hal.send_action(
        Action(
            control_mode=ControlMode.BODY_TWIST,
            horizon=1,
            body_twist=[[0.0, 0.0, 0.0, 0.0, 0.0, 0.0]],
        )
    )
    hal._last_obs = {**(hal._last_obs or {}), "base_twist": [0.1, 0, 0, 0, 0, 0.2]}
    assert hal.base_twist == pytest.approx((0.1, 0.0, 0.0, 0.0, 0.0, 0.2))
    hal.stop_stale_motion()  # drops the command; the measurement still reads the coast
    assert hal.base_twist == pytest.approx((0.1, 0.0, 0.0, 0.0, 0.0, 0.2))
    hal._last_obs["base_twist"] = [0.1, 0.0, 0.2]
    with pytest.raises(ROSRuntimeError, match="expected 6"):
        _ = hal.base_twist


def test_an_estop_drops_the_measured_base_twist_of_a_frozen_scene() -> None:
    """#849: a scene that freezes under the e-stop latch (a sidecar of its own) never steps
    to refresh its last measured twist, so the latch drops it: the frozen base reads still."""
    model, data = _build_planar_base_mjcf()
    env = FakeSimEnv(action_dim=11, handles=(model, data))
    hal = SimAttachedHAL(env, _two_dof_description(), body_twist_dt_s=0.05)
    hal.connect()
    hal._last_obs = {**(hal._last_obs or {}), "base_twist": [0.3, 0, 0, 0, 0, 0.1]}
    assert hal.base_twist == pytest.approx((0.3, 0.0, 0.0, 0.0, 0.0, 0.1))
    hal.estop()
    assert hal.idle_step() is False  # frozen: nothing re-measures the base
    assert hal.base_twist == (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    # A frame refresh or a step in flight that lands after the latch cannot bring it back.
    hal._last_obs = {**(hal._last_obs or {}), "base_twist": [0.3, 0, 0, 0, 0, 0.1]}
    assert hal.base_twist == (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)


def test_the_node_latch_freezes_a_solo_scene_through_step_estop_hold() -> None:
    """#849: the deployed `/openral/estop` path never calls `hal.estop()` (the HAL is not a
    `LifecycleEStopHAL`); the bridge steps `step_estop_hold()` while the node is latched. A
    scene of its own does not step, so its pre-stop measured twist must not outlive the stop."""
    model, data = _build_planar_base_mjcf()
    env = FakeSimEnv(action_dim=11, handles=(model, data))
    hal = SimAttachedHAL(env, _two_dof_description(), body_twist_dt_s=0.05)
    hal.connect()
    hal._last_obs = {**(hal._last_obs or {}), "base_twist": [0.3, 0, 0, 0, 0, 0.1]}
    hal.stop_stale_motion()  # the lifecycle's stop boundary: the measured coast still reads
    assert hal.base_twist == pytest.approx((0.3, 0.0, 0.0, 0.0, 0.0, 0.1))
    assert hal.step_estop_hold() is False  # frozen with the node's latch
    assert hal.base_twist == (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    hal.idle_step()  # the latch cleared: a physics step measures the base again
    assert hal._base_twist_stale is False


class _SharedWorldEnv(FakeSimEnv):
    """A backend whose world other robots keep stepping (ADR-0137): it offers an e-stop hold."""

    def estop_hold_action(self, obs: object) -> np.ndarray[Any, np.dtype[np.float32]]:
        del obs
        return np.zeros(self.action_dim, dtype=np.float32)


def test_an_estop_keeps_the_measured_base_twist_of_a_shared_world() -> None:
    """#849: another robot keeps stepping a shared world, so a base still coasting under this
    robot's latch is still measured moving; `/odom` does not read it as stopped."""
    model, data = _build_planar_base_mjcf()
    env = _SharedWorldEnv(action_dim=11, handles=(model, data))
    hal = SimAttachedHAL(env, _two_dof_description(), body_twist_dt_s=0.05)
    hal.connect()
    hal._last_obs = {**(hal._last_obs or {}), "base_twist": [0.3, 0, 0, 0, 0, 0.1]}
    hal.estop()
    assert hal.base_twist == pytest.approx((0.3, 0.0, 0.0, 0.0, 0.0, 0.1))
    hal.reset_estop()
    assert hal.base_twist == pytest.approx((0.3, 0.0, 0.0, 0.0, 0.0, 0.1))


class _BridgeNode:
    """The rclpy node boundary `SimSensorBridge` touches (timers, logger, the latch flag)."""

    _estopped = False

    def create_timer(self, *args: object, **kwargs: object) -> object:
        del args, kwargs
        return object()

    def get_logger(self) -> Any:  # a no-op logger stand-in
        class _Quiet:
            def __getattr__(self, name: str) -> Any:  # any log level
                return lambda *args, **kwargs: None

        return _Quiet()


def test_the_deployed_estop_path_reads_a_frozen_solo_base_as_still() -> None:
    """#849 through the deployed callbacks: the lifecycle's stop boundary
    (`stop_stale_motion`) then the bridge's own latched idle tick (`_idle_step_tick` with
    the node's `_estopped`), never `hal.estop()`. A scene of its own does not step under
    the latch, so its pre-stop measured twist must not reach `/odom`; clearing the latch
    and stepping measures the base again."""
    from openral_hal.sim_sensor_bridge import SimSensorBridge

    model, data = _build_planar_base_mjcf()
    env = FakeSimEnv(action_dim=11, handles=(model, data))
    description = _two_dof_description()
    hal = SimAttachedHAL(env, description, body_twist_dt_s=0.05)
    hal.connect()
    node = _BridgeNode()
    bridge = SimSensorBridge(node, hal, description, viewer_enabled=False)
    bridge._idle_timer = object()  # what `_setup_idle_stepper` installs (rclpy wall timer)
    hal._last_obs = {**(hal._last_obs or {}), "base_twist": [0.3, 0, 0, 0, 0, 0.1]}

    node._estopped = True
    hal.stop_stale_motion()  # lifecycle `_stop_stale_motion("estop")`
    bridge._idle_step_tick()  # the latched tick: a solo scene does not step
    assert env.step_calls == 0
    assert hal.base_twist == (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

    node._estopped = False
    hal.stop_stale_motion()  # lifecycle `_stop_stale_motion("estop_cleared")`
    bridge._idle_step_tick()
    assert env.step_calls == 1
    assert hal._base_twist_stale is False  # the step measured the base again


def test_idle_step_clears_base_twist_for_odom() -> None:
    """An idle HOLD step stops the base, so ``base_twist`` must read zero after it.

    Previously ``idle_step`` left the latched twist alone, so after a twist skill
    ended /odom kept reporting the last command while the pose stayed constant.
    """
    model, data = _build_planar_base_mjcf()
    env = FakeSimEnv(action_dim=11, handles=(model, data))
    hal = SimAttachedHAL(env, _two_dof_description(), body_twist_dt_s=0.05)
    hal.connect()
    hal.send_action(
        Action(
            control_mode=ControlMode.BODY_TWIST,
            horizon=1,
            body_twist=[[0.3, 0.0, 0.0, 0.0, 0.0, 0.0]],
        )
    )
    assert hal.base_twist == pytest.approx((0.3, 0.0, 0.0, 0.0, 0.0, 0.0))

    pose = hal.base_pose
    assert hal.idle_step() is True
    assert hal.base_pose == pose, "the idle HOLD step does not move the base"
    assert hal.base_twist == (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)


def test_body_twist_rejects_non_planar_components() -> None:
    """Non-zero linear-z / angular-x / angular-y in a 6-vec → ROSConfigError."""
    model, data = _build_planar_base_mjcf()
    env = FakeSimEnv(action_dim=11, handles=(model, data))
    hal = SimAttachedHAL(env, _two_dof_description())
    hal.connect()
    chunk = Action(
        control_mode=ControlMode.BODY_TWIST,
        horizon=1,
        body_twist=[[0.0, 0.0, 0.5, 0.0, 0.0, 0.0]],  # non-zero vz
    )
    with pytest.raises(ROSConfigError, match="holonomic planar"):
        hal.send_action(chunk)


def test_body_twist_without_mujoco_handles_steps_env() -> None:
    """BODY_TWIST on a non-MuJoCo env (handles=None) with base dims is a velocity
    setpoint: it steps nothing itself (the idle stepper keeps running), and every
    idle ``env.step`` integrates it, packed into the FINAL three action slots
    (arm/gripper at the idle HOLD), until the 0.5 s hold lapses."""
    env = FakeSimEnv(action_dim=11, handles=None)
    hal = SimAttachedHAL(env, _two_dof_description())
    hal.connect()
    hal.send_action(
        Action(
            control_mode=ControlMode.BODY_TWIST,
            horizon=1,
            body_twist=[[0.5, -0.2, 0.0, 0.0, 0.0, 0.3]],  # vx, vy, _, _, _, wz
        )
    )
    assert env.step_calls == 0, "a setpoint must not step the env per message"
    assert hal.last_action_ns == 0, "a setpoint must not pause the idle stepper"
    assert hal.idle_step()
    assert env.last_action is not None
    # Base twist in the final 3 slots; arm/gripper slots held at zero.
    assert tuple(round(float(x), 3) for x in env.last_action[-3:]) == (0.5, -0.2, 0.3)
    assert all(float(x) == 0.0 for x in env.last_action[:-3])
    # Latched for the /odom publisher (vx, vy, vz, wx, wy, wz).
    assert hal.base_twist == (0.5, -0.2, 0.0, 0.0, 0.0, 0.3)
    # Every idle step integrates it, not just the first.
    assert hal.idle_step()
    assert env.step_calls == 2
    assert tuple(round(float(x), 3) for x in env.last_action[-3:]) == (0.5, -0.2, 0.3)
    # Once the 0.5 s hold lapses with no new command, the base stops.
    time.sleep(0.55)
    assert hal.idle_step()
    assert all(float(x) == 0.0 for x in env.last_action[-3:])
    assert hal.base_twist == (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)


def test_the_held_base_setpoint_expires_on_sim_time() -> None:
    """With a sim clock the 0.5 s hold is sim time: Nav2 publishes on sim time.

    On wall time a sim below real time let the hold lapse between Nav2's commands, so
    the base stopped and /odom's twist dropped to zero between them.
    """
    env = FakeSimEnv(action_dim=11, handles=None, has_sim_clock=True, sim_dt_ns=100_000_000)
    hal = SimAttachedHAL(env, _two_dof_description())
    hal.connect()
    hal.send_action(
        Action(
            control_mode=ControlMode.BODY_TWIST,
            horizon=1,
            body_twist=[[0.4, 0.0, 0.0, 0.0, 0.0, 0.0]],
        )
    )
    time.sleep(0.55)  # past 0.5 s of wall time, but no sim time has passed
    for _ in range(5):  # 5 steps x 0.1 s of sim time: still inside the hold
        assert hal.idle_step()
        assert env.last_action is not None
        assert float(env.last_action[-3]) == pytest.approx(0.4)
    assert hal.idle_step()  # 0.5 s of sim time after the command: it lapsed
    assert env.last_action is not None
    assert all(float(x) == 0.0 for x in env.last_action[-3:])


def test_body_twist_without_base_dims_raises_runtime_error() -> None:
    """A non-MuJoCo env too small to carry a base twist (``env_action_dim < 3``,
    i.e. the robot declares no planar base) → ROSRuntimeError, never silent."""
    from openral_core.exceptions import ROSRuntimeError

    env = FakeSimEnv(action_dim=2, handles=None)
    hal = SimAttachedHAL(env, _two_dof_description())
    hal.connect()
    chunk = Action(
        control_mode=ControlMode.BODY_TWIST,
        horizon=1,
        body_twist=[[0.5, 0.0, 0.0, 0.0, 0.0, 0.0]],
    )
    with pytest.raises(ROSRuntimeError, match="at least 3 slots"):
        hal.send_action(chunk)


# ── Phase 1 — sim_time_ns accessor + cross-reset offset ──────────────────


def _joint_position_chunk() -> Action:
    """A 7-DoF arm-only JOINT_POSITION chunk the FakeSimEnv steps with."""
    return Action(
        control_mode=ControlMode.JOINT_POSITION,
        horizon=1,
        joint_targets=[[0.0] * 7],
    )


def test_sim_time_ns_none_for_clockless_backend() -> None:
    """A wrapped rollout without a sim clock → SimAttachedHAL.sim_time_ns is None."""
    env = FakeSimEnv(action_dim=11, has_sim_clock=False)
    hal = SimAttachedHAL(env, _two_dof_description())
    hal.connect()
    assert hal.sim_time_ns() is None
    assert hal.clock_authority().origin is ClockOrigin.HOST_WALL
    # Stepping does not conjure a clock.
    hal.send_action(_joint_position_chunk())
    assert hal.sim_time_ns() is None


def test_sim_time_ns_advances_with_steps() -> None:
    """sim_time_ns is monotonic non-decreasing across several env.step calls."""
    env = FakeSimEnv(action_dim=11, has_sim_clock=True, sim_dt_ns=20_000_000)
    hal = SimAttachedHAL(env, _two_dof_description())
    hal.connect()
    samples = [hal.sim_time_ns()]
    for _ in range(5):
        hal.send_action(_joint_position_chunk())
        samples.append(hal.sim_time_ns())
    assert all(s is not None for s in samples)
    # Non-decreasing (the fake adds sim_dt_ns per step) and never backwards.
    for prev, cur in pairwise(samples):
        assert cur >= prev  # type: ignore[operator]  # reason: None ruled out above
    assert samples[-1] == 20_000_000 * 5  # deterministic fake clock
    authority = hal.clock_authority()
    assert authority.origin is ClockOrigin.SIMULATION
    assert authority.publishes_ros_clock is True


def test_sim_time_ns_does_not_rewind_across_lifecycle_reconnect() -> None:
    """The cross-reset offset keeps sim_time_ns monotonic across reconnect.

    The FakeSimEnv rewinds its per-episode clock to 0 on ``reset`` (modelling
    robocasa's ``MjData.time``). A lifecycle reconnect may explicitly reset;
    deploy-sim action/terminal handling never does.
    """
    env = FakeSimEnv(action_dim=11, has_sim_clock=True, sim_dt_ns=20_000_000)
    hal = SimAttachedHAL(env, _two_dof_description())
    hal.connect()
    for _ in range(4):
        hal.send_action(_joint_position_chunk())
    pre_reset = hal.sim_time_ns()
    assert pre_reset == 20_000_000 * 4

    hal.connect()
    hal.send_action(_joint_position_chunk())
    post_reset = hal.sim_time_ns()

    assert post_reset is not None and pre_reset is not None
    # No rewind: offset(=80ms from the finished episode) + 20ms fresh step.
    assert post_reset >= pre_reset
    assert post_reset == 20_000_000 * 4 + 20_000_000


def test_sim_time_ns_monotonic_across_reconnect() -> None:
    """A re-connect (configure→cleanup cycle) folds elapsed time into the offset."""
    env = FakeSimEnv(action_dim=11, has_sim_clock=True, sim_dt_ns=20_000_000)
    hal = SimAttachedHAL(env, _two_dof_description())
    hal.connect()
    for _ in range(3):
        hal.send_action(_joint_position_chunk())
    before_reconnect = hal.sim_time_ns()
    assert before_reconnect == 20_000_000 * 3

    hal.connect()  # idempotent re-reset rewinds the fake clock to 0
    after_reconnect = hal.sim_time_ns()
    assert after_reconnect is not None and before_reconnect is not None
    # The re-connect reset folded the 60ms elapsed into the offset; the fresh
    # episode starts at 0, so the published value is unchanged (no rewind).
    assert after_reconnect >= before_reconnect
    assert after_reconnect == 20_000_000 * 3


# ── Task-success signal (observability only) ─────────────────────────────
#
# `deploy sim` suppresses the backend's own per-step task evaluation, so
# until this signal existed nothing in the deploy stack said whether the
# scene's task (e.g. "cup placed in the sink") had actually been completed
# — a validation run could prove attach/detach but not placement. These
# tests pin the emitted lines' shape and, critically, that reading the
# predicate changes no control flow.


def _success_env(**kwargs: Any) -> FakeSimEnv:
    """A FakeSimEnv carrying a real SceneSpec/TaskSpec + a sim clock.

    Real ``openral_core`` schemas and a real scene id from the shipped
    RoboCasa catalogue; the task id is the synthesised deploy-sim noop
    suffix ``openral_hal.sim_bringup`` builds (CLAUDE.md §1.11 — no
    ``"foo"`` placeholders).
    """
    return FakeSimEnv(
        action_dim=11,
        has_sim_clock=True,
        sim_dt_ns=20_000_000,
        scene=SceneSpec(id="robocasa/PickPlaceCounterToSink", backend="mujoco"),
        task=TaskSpec(
            id="robocasa/PickPlaceCounterToSink/_hal_deploy_noop",
            scene_id="robocasa/PickPlaceCounterToSink",
        ),
        **kwargs,
    )


def test_task_success_accessor_forwards_backend_verdict() -> None:
    """`task_success()` forwards the wrapped rollout's predicate verbatim."""
    env = _success_env()
    hal = SimAttachedHAL(env, _two_dof_description())
    hal.connect()
    assert hal.task_success() is None  # backend reports "no verdict"
    env.task_success_value = False
    assert hal.task_success() is False
    env.task_success_value = True
    assert hal.task_success() is True


def test_task_success_logs_the_false_to_true_transition(cap: _CaptureProcessor) -> None:
    """One `sim.task_success` line at the rising edge, with sim time + ids."""
    env = _success_env(task_success_value=False)
    hal = SimAttachedHAL(env, _two_dof_description())
    hal.connect()
    hal.send_action(_joint_position_chunk())
    assert cap.named("sim.task_success") == []  # still False → silent

    env.task_success_value = True
    hal.send_action(_joint_position_chunk())

    lines = cap.named("sim.task_success")
    assert len(lines) == 1
    line = lines[0]
    assert line["success"] is True
    assert line["previous"] is False
    assert line["first_success"] is True
    assert line["scene_id"] == "robocasa/PickPlaceCounterToSink"
    assert line["task_id"] == "robocasa/PickPlaceCounterToSink/_hal_deploy_noop"
    assert line["sim_time_ns"] == 20_000_000 * 2
    assert line["sim_time_s"] == 0.04
    assert line["step"] == 2


def test_task_success_logs_both_edges_and_marks_only_the_first_success(
    cap: _CaptureProcessor,
) -> None:
    """RoboCasa success is not latched — a task undone must be visible too."""
    env = _success_env(task_success_value=False)
    hal = SimAttachedHAL(env, _two_dof_description())
    hal.connect()
    for value in (True, False, True):
        env.task_success_value = value
        hal.send_action(_joint_position_chunk())

    lines = cap.named("sim.task_success")
    assert [bool(line["success"]) for line in lines] == [True, False, True]
    # `first_success` marks the first rising edge only, so "did it ever
    # complete" stays answerable after a later regression.
    assert [bool(line["first_success"]) for line in lines] == [True, False, False]


def test_task_success_repeated_true_reads_log_once(cap: _CaptureProcessor) -> None:
    """A held-True predicate logs on the edge, not once per 20 Hz step."""
    env = _success_env(task_success_value=False)
    hal = SimAttachedHAL(env, _two_dof_description())
    hal.connect()
    env.task_success_value = True
    for _ in range(10):
        hal.send_action(_joint_position_chunk())
    assert len(cap.named("sim.task_success")) == 1


def test_task_success_already_true_at_connect_is_the_baseline_not_a_transition(
    cap: _CaptureProcessor,
) -> None:
    """A scene that starts satisfied logs no rising edge, but still a final verdict."""
    env = _success_env(task_success_value=True)
    hal = SimAttachedHAL(env, _two_dof_description())
    hal.connect()
    hal.send_action(_joint_position_chunk())
    assert cap.named("sim.task_success") == []
    hal.disconnect()
    final = cap.named("sim.task_success_final")[0]
    assert final["success"] is True
    # It was never OBSERVED to complete — the scene was handed over that
    # way — so the signal does not claim a first-success moment it never saw.
    assert final["ever_succeeded"] is False
    assert final["transitions"] == 0


def test_task_success_final_line_states_the_terminal_verdict(cap: _CaptureProcessor) -> None:
    """`disconnect` closes the session with one terminal success statement."""
    env = _success_env(task_success_value=False)
    hal = SimAttachedHAL(env, _two_dof_description())
    hal.connect()
    env.task_success_value = True
    hal.send_action(_joint_position_chunk())
    env.task_success_value = False
    hal.send_action(_joint_position_chunk())
    hal.disconnect()

    finals = cap.named("sim.task_success_final")
    assert len(finals) == 1
    final = finals[0]
    # Ended NOT successful, but did succeed once — both facts survive.
    assert final["success"] is False
    assert final["ever_succeeded"] is True
    assert final["first_success_sim_time_ns"] == 20_000_000
    assert final["transitions"] == 2
    assert final["steps"] == 2
    assert final["scene_id"] == "robocasa/PickPlaceCounterToSink"

    hal.disconnect()  # idempotent — no second terminal line
    assert len(cap.named("sim.task_success_final")) == 1


def test_task_success_silent_for_a_backend_without_a_predicate(cap: _CaptureProcessor) -> None:
    """No predicate → no lines at all. `None` is never reported as failure."""
    env = _success_env()  # task_success_value stays None
    hal = SimAttachedHAL(env, _two_dof_description())
    hal.connect()
    for _ in range(3):
        hal.send_action(_joint_position_chunk())
    hal.disconnect()
    assert cap.named("sim.task_success") == []
    assert cap.named("sim.task_success_final") == []


def test_task_success_probe_failure_latches_off_without_breaking_actuation(
    cap: _CaptureProcessor,
) -> None:
    """A raising predicate warns once, stops being polled, and steps go on."""
    env = _success_env(task_success_error=RuntimeError("no target object in scene"))
    hal = SimAttachedHAL(env, _two_dof_description())
    hal.connect()  # the connect-time seed read is the one that raises
    calls_after_connect = env.task_success_calls
    for _ in range(3):
        hal.send_action(_joint_position_chunk())

    assert env.step_calls == 3  # actuation unaffected
    assert env.task_success_calls == calls_after_connect  # polling latched off
    warnings = cap.named("sim.task_success_probe_failed")
    assert len(warnings) == 1
    assert warnings[0]["error_type"] == "RuntimeError"
    assert hal.task_success() is None


def test_task_success_reset_reseeds_without_logging_a_regression(cap: _CaptureProcessor) -> None:
    """A reconnect re-seeds the witness; the new episode's False is not a flip."""
    env = _success_env(task_success_value=False)
    hal = SimAttachedHAL(env, _two_dof_description())
    hal.connect()
    env.task_success_value = True
    hal.send_action(_joint_position_chunk())
    assert len(cap.named("sim.task_success")) == 1

    env.task_success_value = False  # the reset re-randomises the scene
    hal.connect()
    assert len(cap.named("sim.task_success")) == 1  # no true→false line
    # …and the fresh episode's own rising edge is once again a first success.
    env.task_success_value = True
    hal.send_action(_joint_position_chunk())
    lines = cap.named("sim.task_success")
    assert len(lines) == 2
    assert lines[-1]["first_success"] is True
    assert lines[-1]["step"] == 1


def test_task_success_logger_reaches_the_openral_otel_bridge_namespace() -> None:
    """The signal's logger is a stdlib DESCENDANT of the bridged ``openral``.

    `openral_observability.logging.install_structlog_bridge` attaches the
    OTel `LoggingHandler` to `logging.getLogger("openral")`, and stdlib
    ancestry is dotted — a record logged under this module's own
    `openral_hal.sim_attached` name would never propagate there, so the
    dashboard's event log would never see the signal. Asserted against real
    stdlib propagation, with a real handler.
    """
    records: list[logging.LogRecord] = []

    class _Collector(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            records.append(record)

    bridged = logging.getLogger("openral")
    handler = _Collector()
    previous_level = bridged.level
    bridged.addHandler(handler)
    bridged.setLevel(logging.INFO)
    try:
        logging.getLogger(sim_attached._TASK_SUCCESS_LOGGER).info("sim.task_success")
    finally:
        bridged.removeHandler(handler)
        bridged.setLevel(previous_level)

    assert [r.getMessage() for r in records] == ["sim.task_success"]


def test_task_success_line_is_mirrored_to_stdout_as_json(
    cap: _CaptureProcessor, capsys: pytest.CaptureFixture[str]
) -> None:
    """The verdict also lands on stdout, where `ros2 launch` captures it.

    The structlog record is exported to the collector but never printed
    (nothing configures a stdout handler in a launched HAL subprocess), so
    the line would be absent from exactly the artifact a validation run
    greps. The mirror is `<event> <json>`, matching the
    `sim.estop_ground_truth_snapshot` line the sibling sensor bridge writes.
    """
    env = _success_env(task_success_value=False)
    hal = SimAttachedHAL(env, _two_dof_description())
    hal.connect()
    env.task_success_value = True
    hal.send_action(_joint_position_chunk())
    hal.disconnect()

    printed = [
        line for line in capsys.readouterr().out.splitlines() if line.startswith("sim.task_success")
    ]
    assert len(printed) == 2
    event, _, blob = printed[0].partition(" ")
    assert event == "sim.task_success"
    payload = json.loads(blob)
    assert payload["success"] is True
    assert payload["first_success"] is True
    assert payload["scene_id"] == "robocasa/PickPlaceCounterToSink"

    final_event, _, final_blob = printed[1].partition(" ")
    assert final_event == "sim.task_success_final"
    assert json.loads(final_blob)["ever_succeeded"] is True


def test_task_success_final_re_reads_the_predicate_at_disconnect(
    cap: _CaptureProcessor,
) -> None:
    """The terminal verdict is a fresh read, not the last polled value.

    The MuJoCo BODY_TWIST path advances the sim by writing base qpos
    directly rather than through `_step_and_cache`, so the predicate can
    move without a poll; the closing statement must reflect the env, not a
    stale cache.
    """
    env = _success_env(task_success_value=False)
    hal = SimAttachedHAL(env, _two_dof_description())
    hal.connect()
    hal.send_action(_joint_position_chunk())
    # Flip WITHOUT stepping — nothing polled this transition.
    env.task_success_value = True
    assert cap.named("sim.task_success") == []

    hal.disconnect()
    final = cap.named("sim.task_success_final")[0]
    assert final["success"] is True


def _panda_mobile_group(jaw: float, *, tick: int) -> list[Action]:
    """One mobile-manipulator tick: a base twist, a padded arm slot and a gripper slot."""
    arm = [f"panda_joint{i}" for i in range(1, 8)]
    common = {"tick_index": tick, "tick_group_size": 3, "runner_session_id": 0xB0B}
    return [
        Action(
            control_mode=ControlMode.BODY_TWIST,
            body_twist=[(0.1, 0.0, 0.0, 0.0, 0.0, 0.05)],
            **common,
        ),
        Action(
            control_mode=ControlMode.JOINT_POSITION,
            joint_targets=[[0.0] * 3 + [0.2] * 7 + [0.0]],
            joint_names=arm,
            **common,
        ),
        Action(
            control_mode=ControlMode.GRIPPER_POSITION,
            gripper=[jaw],
            ee_name="panda_gripper",
            **common,
        ),
    ]


def test_a_mobile_manipulator_group_records_its_jaw_target() -> None:
    """A base-twist group does not compose into one joint command, yet the jaw was told.

    Recording ``None`` there cleared the grasp trigger's command every tick on a mobile
    manipulator twin: the vision leg could never see a stall. The jaw target is recorded
    as a compact row the bridge reads positionally; a group with no readable gripper
    target is still unknown.
    """
    description = RobotDescription.from_yaml("robots/panda_mobile/robot.yaml")
    hal = SimAttachedHAL(GroupStepFakeSimEnv(action_dim=12), description)
    hal.connect()
    for slot in _panda_mobile_group(0.03, tick=1):
        hal.send_action(slot)
    assert hal.last_committed_tick == 1
    applied = hal.last_applied_action
    assert applied is not None
    assert applied.control_mode is ControlMode.JOINT_POSITION
    assert applied.joint_names == ["panda_gripper"]
    assert applied.joint_targets is not None and len(applied.joint_targets) == 1
    # The slot's robosuite command 0.03 is recorded as the jaw position it asks for (#864).
    assert applied.joint_targets[0] == pytest.approx([(1.0 - 0.03) / 2.0])
    assert hal.base_twist[0] == pytest.approx(0.1), "the twist slot still drove the base"

    blind = [a for a in _panda_mobile_group(0.0, tick=2) if a.ee_name is None]
    blind = [a.model_copy(update={"tick_group_size": 2}) for a in blind]
    for slot in blind:
        hal.send_action(slot)
    assert hal.last_committed_tick == 2
    assert hal.last_applied_action is None, "no gripper target: the command is unknown"


def test_overlapping_gripper_targets_are_unknown() -> None:
    """Two slots writing one jaw: which value the jaw got is unknown, so ``None``."""
    description = RobotDescription.from_yaml("robots/panda_mobile/robot.yaml")
    twist, arm, grip = _panda_mobile_group(0.03, tick=1)
    overlap = arm.model_copy(update={"joint_names": [*(arm.joint_names or []), "panda_gripper"]})
    assert sim_attached.gripper_targets_action([twist, overlap, grip], description) is None
    alone = sim_attached.gripper_targets_action([twist, overlap], description)
    assert alone is not None and alone.joint_targets == [[0.0]]


def test_a_too_short_joint_row_naming_a_gripper_is_unknown() -> None:
    """A row too short for a gripper it names is unreadable, not "jaw uncommanded"."""
    description = RobotDescription.from_yaml("robots/panda_mobile/robot.yaml")
    twist, arm, _ = _panda_mobile_group(0.03, tick=1)
    short = arm.model_copy(
        update={
            "joint_names": [*(arm.joint_names or []), "panda_gripper"],
            "joint_targets": [[0.2] * 10],
        }
    )
    assert sim_attached.gripper_targets_action([twist, short], description) is None


_OPENARM = "robots/openarm/robot.yaml"


def _openarm_jaw(ee_name: str | None, value: float) -> Action:
    return Action(control_mode=ControlMode.GRIPPER_POSITION, gripper=[value], ee_name=ee_name)


def test_bimanual_jaw_record_needs_every_gripper() -> None:
    """Both jaws commanded: both recorded. One left out: ``None``, never a partial record.

    A partial record would leave the uncovered jaw's previous command standing in the
    grasp trigger — a phantom ATTACH on the twin. ``None`` clears both.
    """
    description = RobotDescription.from_yaml(_OPENARM)
    twist = Action(control_mode=ControlMode.BODY_TWIST, body_twist=[[0.1] + [0.0] * 5])
    left, right = _openarm_jaw("left_gripper", 0.01), _openarm_jaw("right_gripper", 0.02)
    both = sim_attached.gripper_targets_action([twist, left, right], description)
    assert both is not None
    assert both.joint_names == ["left_gripper", "right_gripper"]
    assert both.joint_targets is not None and len(both.joint_targets) == 1
    assert both.joint_targets[0] == pytest.approx([0.01, 0.02])
    assert sim_attached.gripper_targets_action([twist, left], description) is None


def test_a_nameless_gripper_slot_is_unknown() -> None:
    """A gripper slot with no ``ee_name`` set some jaw to something: ``None``, not skipped."""
    description = RobotDescription.from_yaml(_OPENARM)
    left = _openarm_jaw("left_gripper", 0.01)
    assert (
        sim_attached.gripper_targets_action([left, _openarm_jaw(None, 0.02)], description) is None
    )
    unknown = _openarm_jaw("no_such_gripper", 0.02)
    assert sim_attached.gripper_targets_action([left, unknown], description) is None


def test_reset_episode_resets_the_live_env_with_the_next_seed_each_time() -> None:
    """A multi-episode harness: each `reset_episode` re-resets the SAME env (no rebuild)
    with base seed + episode index, and clears the previous episode's pending ticks."""
    env = FakeSimEnv(action_dim=11)
    hal = SimAttachedHAL(env, _two_dof_description(), env_reset_seed=7)
    hal.connect()
    hal.send_action(
        Action(
            control_mode=ControlMode.GRIPPER_POSITION,
            gripper=[-1.0],
            tick_index=1,
            tick_group_size=2,
        )
    )
    assert hal.reset_episode() == 8
    assert hal.reset_episode() == 9
    assert env.reset_calls == [7, 8, 9]
    assert hal.discard_staged_slots() == 0
    hal.connect()  # a lifecycle re-connect keeps the base seed
    assert env.reset_calls[-1] == 7


def test_release_env_closes_only_a_keep_alive_backend_once() -> None:
    """A scene that opted into `keep_alive` hands its sidecar to the next launch at process
    teardown (the env's `close` detaches it); any other env is left to its owner."""

    class _KeptEnv(FakeSimEnv):
        keep_alive = True
        closes = 0

        def close(self) -> None:
            type(self).closes += 1

    kept = SimAttachedHAL(_KeptEnv(action_dim=11), _two_dof_description())
    kept.connect()
    kept.disconnect()
    assert _KeptEnv.closes == 0  # a cleanup that a configure may follow keeps the env
    kept.release_env()
    kept.release_env()
    assert _KeptEnv.closes == 1

    plain = FakeSimEnv(action_dim=11)
    plain_closes: list[int] = []
    plain.close = lambda: plain_closes.append(1)  # type: ignore[method-assign]  # reason: count calls
    hal = SimAttachedHAL(plain, _two_dof_description())
    hal.connect()
    hal.release_env()
    assert plain_closes == []


def test_a_refused_reset_episode_stops_idle_stepping_until_a_reconnect(
    cap: _CaptureProcessor,
) -> None:
    """A reset the scene refused (the Isaac reset-hold guard, openral#840) leaves a scene
    nobody vouched for: the HAL disconnects as ``disconnect`` does, so the idle timer no
    longer steps it, the session closes with its final verdict, and the heartbeat errs."""
    env = _success_env(task_success_value=False)
    hal = SimAttachedHAL(env, _two_dof_description())
    hal.connect()
    assert hal.health().message == "hal ready"
    assert hal.idle_step(0.05)
    steps = env.step_calls

    env.reset_error = RuntimeError("robot 'a' cannot hold its reset pose")
    with pytest.raises(ROSRuntimeError, match="cannot hold its reset pose"):
        hal.reset_episode()
    assert len(cap.named("sim.task_success_final")) == 1
    assert not hal.idle_step(0.05)
    assert env.step_calls == steps
    with pytest.raises(ROSRuntimeError, match="reset was refused"):
        hal.health()
    resets = list(env.reset_calls)
    with pytest.raises(ROSRuntimeError, match="not connected, the last reset was refused"):
        hal.reset_episode()
    assert env.reset_calls == resets, "a retry reached the refused scene"

    env.reset_error = None  # the scene loads again
    hal.connect()
    assert hal.idle_step(0.05)
    assert hal.health().message == "hal ready"
    assert hal.reset_episode() == 1, "the refused attempt did not use up its seed"


def test_a_typed_reset_refusal_disconnects_and_keeps_its_type() -> None:
    """A typed refusal (a twin's MJCF that does not load) is not rewrapped."""
    env = FakeSimEnv(action_dim=11)
    hal = SimAttachedHAL(env, _two_dof_description())
    hal.connect()
    env.reset_error = ROSConfigError("twin MJCF does not load")
    with pytest.raises(ROSConfigError, match="does not load"):
        hal.reset_episode()
    assert not hal.idle_step(0.05)
    with pytest.raises(ROSRuntimeError, match="ROSConfigError: twin MJCF does not load"):
        hal.health()


def test_reset_episode_without_a_base_seed_counts_from_zero() -> None:
    env = FakeSimEnv(action_dim=11)
    hal = SimAttachedHAL(env, _two_dof_description())
    hal.connect()
    assert [hal.reset_episode(), hal.reset_episode()] == [1, 2]
    assert env.reset_calls == [None, 1, 2]


# ── The shell's send-route, stamp and step-boundary contracts (#683 review) ──


def _arm_row_action(**ticked: int) -> Action:
    return Action(
        control_mode=ControlMode.JOINT_POSITION,
        horizon=1,
        joint_targets=[[0.0] * 7],
        **ticked,
    )


def test_a_groups_only_backend_refuses_an_ungrouped_action() -> None:
    """``step_action_group`` without ``action_group_size`` or the twin's declaration.

    Such a backend takes multi-slot groups only; an ungrouped action is refused before
    anything steps (as at 18d7a011a), and its groups still step.
    """
    env = GroupStepFakeSimEnv(action_dim=12)
    hal = SimAttachedHAL(env, _two_dof_description())
    hal.connect()
    with pytest.raises(ROSConfigError, match="needs a positive group size"):
        hal.send_action(_arm_row_action(tick_index=1))
    assert env.step_calls == 0
    assert hal.last_committed_tick == 0
    assert hal.last_action_ns == 0, "a refused command does not mark the HAL active"


def test_a_refused_or_latched_command_leaves_last_action_ns_alone() -> None:
    """Only an accepted (staged or applied) command pauses the idle stepper (#683)."""
    env = FakeSimEnv(action_dim=11)
    hal = SimAttachedHAL(env, _two_dof_description())
    hal.connect()
    with pytest.raises(ROSConfigError):
        hal.send_action(Action(control_mode=ControlMode.JOINT_VELOCITY, joint_velocities=[[0.0]]))
    assert hal.last_action_ns == 0
    hal.estop()
    hal.send_action(_arm_row_action())
    assert hal.last_action_ns == 0, "a latch-dropped command does not mark the HAL active"
    hal.reset_estop()
    hal.send_action(_arm_row_action())
    assert hal.last_action_ns > 0
    assert env.step_calls == 1


class _RaisingStepEnv(FakeSimEnv):
    """A backend whose ``step`` fails with the configured exception."""

    error: Exception = RuntimeError("engine fault")

    def step(self, action: Any) -> Any:  # reason: the backend's own vector
        raise self.error


@pytest.mark.parametrize(
    ("error", "expected"),
    [
        (ROSConfigError("bad slot"), ROSConfigError),
        (RuntimeError("engine fault"), ROSRuntimeError),
    ],
)
def test_the_step_boundary_keeps_typed_errors_and_types_the_rest(
    error: Exception, expected: type[Exception]
) -> None:
    """One step boundary for every route: a ``ROSError`` keeps its type, anything else
    becomes ``ROSRuntimeError``; nothing is counted as a step (#683)."""
    env = _RaisingStepEnv(action_dim=11)
    env.error = error
    hal = SimAttachedHAL(env, _two_dof_description())
    hal.connect()
    fired: list[int] = []
    hal.add_post_step_observer(lambda: fired.append(1))
    with pytest.raises(expected) as info:
        hal.send_action(_arm_row_action())
    assert type(info.value) is expected
    with pytest.raises(expected):
        hal.idle_step(0.05)
    assert fired == []
    assert hal.last_committed_tick == 0


def test_a_refused_time_base_leaves_a_scene_attached_hal_disconnected() -> None:
    """``connect`` refusing the env's tick leaves the HAL disconnected (#683)."""
    env = FakeSimEnv(action_dim=11)
    env.sim_dt_per_tick_s = 0.5  # type: ignore[attr-defined]  # reason: the backend's declared tick, 2 Hz
    desc = _two_dof_description().model_copy(
        update={"action_spec": ActionSpec(control_freq_hz=30.0)}
    )
    hal = SimAttachedHAL(env, desc)
    with pytest.raises(ROSConfigError):
        hal.connect()
    with pytest.raises(ROSRuntimeError, match="not connected"):
        hal.read_state()
    assert hal.idle_step(0.05) is False


def test_a_backend_time_base_field_named_like_a_checked_one_does_not_break_connect() -> None:
    """openral#700 item 13: the checked values win; no raw TypeError out of connect()."""
    env = FakeSimEnv(action_dim=11)
    env.sim_dt_per_tick_s = 1.0 / 30.0  # type: ignore[attr-defined]  # reason: 30 Hz, as declared
    env.time_base_fields = {"robot": "spoof", "control_freq_hz": 7.0, "physics_dt_s": 0.002}  # type: ignore[attr-defined]  # reason: a backend's extra fields
    desc = _two_dof_description().model_copy(
        update={"action_spec": ActionSpec(control_freq_hz=30.0)}
    )
    hal = SimAttachedHAL(env, desc)
    hal.connect()
    try:
        assert hal.sim_dt_per_tick_s == pytest.approx(1.0 / 30.0)
    finally:
        hal.disconnect()


def test_a_reset_leaves_no_stale_base_twist_on_odom() -> None:
    """openral#700 item 6: /odom reads still after a reset, not the last commanded twist."""
    env = FakeSimEnv(action_dim=11)
    hal = SimAttachedHAL(env, _two_dof_description())
    hal.connect()
    try:
        hal._last_body_twist = (0.3, 0.0, 0.0, 0.0, 0.0, 0.2)  # a base that was driving
        hal.reset_episode()
        assert hal.base_twist == (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    finally:
        hal.disconnect()
