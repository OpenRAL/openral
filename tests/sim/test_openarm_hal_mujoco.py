"""Sim tests for ``openral_hal.OpenArmMujocoHAL`` against real MuJoCo physics.

These tests load the upstream ``enactic/openarm_mujoco`` **v2**
bimanual MJCF (via ``openral_hal._openarm_v2_assets``) and
exercise the full HAL lifecycle — connect → read_state →
send_action → estop / disconnect — against a real ``mj_step``
loop.  No mocks; the closed-loop behaviour comes from MuJoCo's own
native ``<position>`` actuators driving the 16-DoF bimanual rig
with per-joint kp/kv baked into the MJCF.

The point of this suite is the OpenArm "real hardware first day"
contract (CLAUDE.md §1.11): if these tests pass, the 16-DoF
``left arm 7 + left gripper 1 + right arm 7 + right gripper 1``
action layout, the joint indexing (driven finger per side, follower
finger via ``<equality>`` constraint, hidden from the public
surface), and the ``RobotDescription`` round-trip are guaranteed to
match what a future ``OpenArmRealHAL`` (wrapping lerobot's OpenArm
driver) will see when the physical arm arrives.

Gravity is disabled in the closed-loop tests so the joint positions
converge exactly to the commanded pose; the lifecycle / read_state
tests run gravity-on to mirror production.
"""

from __future__ import annotations

import os
import time

import pytest

# Use try/except → boolean + `pytestmark.skipif` rather than module-level
# `pytest.skip(allow_module_level=True)`: with `tests/sim/__init__.py`
# making this directory a Package, a Skipped raised at module-import time
# poisons the whole `tests/sim` Package collection ("found no collectors
# for ..." on every sibling). Most tests need only the physics (the one
# that renders probes the renderer itself), so deferring the decision to
# `pytestmark` keeps this module importable on hosts where MuJoCo's eager
# OSMesa probe or the OpenArm v2 MJCF clone fails.
try:
    import mujoco
except Exception as exc:  # mujoco's eager renderer probe can raise non-ImportError types
    _MUJOCO_ERROR: str | None = str(exc)
else:
    _MUJOCO_ERROR = None

# The v2 MJCF is fetched by ``_openarm_v2_assets.ensure_openarm_v2_mjcf``
# on first use (the ``robot_descriptions`` package still pins to a
# pre-v2 commit).  Skip the suite cleanly on hosts where ``git``
# isn't on the PATH or the clone can't complete (e.g. air-gapped CI).
try:
    from openral_hal._openarm_v2_assets import ensure_openarm_v2_mjcf

    _OPENARM_MJCF: str = ensure_openarm_v2_mjcf()
    if not os.path.isfile(_OPENARM_MJCF):
        raise FileNotFoundError(f"missing MJCF at {_OPENARM_MJCF}")
    _MJCF_ERROR: str | None = None
except Exception as exc:
    _OPENARM_MJCF = ""
    _MJCF_ERROR = str(exc)

from openral_core import (
    Action,
    ControlMode,
    EmbodimentKind,
    JointState,
    JointType,
    ROSRuntimeError,
)
from openral_hal import OPENARM_DESCRIPTION, OpenArmMujocoHAL

from tests.sim.conftest import mujoco_renderer_probe_error

pytestmark = [
    pytest.mark.sim,
    pytest.mark.skipif(
        _MUJOCO_ERROR is not None,
        reason=f"mujoco unavailable: {_MUJOCO_ERROR}",
    ),
    pytest.mark.skipif(
        _MJCF_ERROR is not None,
        reason=f"OpenArm v2 MJCF unavailable: {_MJCF_ERROR}",
    ),
]


_EXPECTED_OPENARM_JOINT_ORDER: list[str] = [
    "left_joint1",
    "left_joint2",
    "left_joint3",
    "left_joint4",
    "left_joint5",
    "left_joint6",
    "left_joint7",
    "left_gripper",
    "right_joint1",
    "right_joint2",
    "right_joint3",
    "right_joint4",
    "right_joint5",
    "right_joint6",
    "right_joint7",
    "right_gripper",
]


# ── Schema-level checks (cheap; do not require connect) ───────────────────────


class TestOpenArmDescription:
    def test_canonical_description_shape(self) -> None:
        desc = OPENARM_DESCRIPTION
        assert desc.name == "openarm_v2"
        assert desc.embodiment_kind == EmbodimentKind.BIMANUAL.value
        # 7 arm + 1 gripper per side = 16
        assert len(desc.joints) == 16

    def test_joint_names_match_expected_layout(self) -> None:
        names = [j.name for j in OPENARM_DESCRIPTION.joints]
        assert names == _EXPECTED_OPENARM_JOINT_ORDER

    def test_all_joints_are_revolute(self) -> None:
        # v2 grippers are hinge joints (unlike v1's prismatic).
        for j in OPENARM_DESCRIPTION.joints:
            assert j.joint_type == JointType.REVOLUTE.value, j.name

    def test_capabilities_advertise_joint_position(self) -> None:
        modes = OPENARM_DESCRIPTION.capabilities.supported_control_modes
        assert ControlMode.JOINT_POSITION.value in modes

    def test_capabilities_bimanual(self) -> None:
        assert OPENARM_DESCRIPTION.capabilities.bimanual is True

    def test_embodiment_tags_include_openarm(self) -> None:
        tags = OPENARM_DESCRIPTION.capabilities.embodiment_tags
        assert "openarm" in tags
        assert "openarm_v2" in tags
        assert "enactic" in tags


# ── MJCF schema invariants (catches upstream drift) ──────────────────────────


class TestUpstreamSchema:
    """Guard against silent ``enactic/openarm_mujoco`` v2 schema drift.

    The ``OpenArmMujocoHAL`` indexing relies on the v2 MJCF's
    18-joint / 16-actuator layout in a fixed order (left arm 7 +
    left fingers 2 + right arm 7 + right fingers 2).  If a future
    upstream upgrade reorders joints or flips an actuator's mode,
    these guards fail before the closed-loop tests do.
    """

    def test_joint_count_and_order(self) -> None:
        model = mujoco.MjModel.from_xml_path(_OPENARM_MJCF)
        # 18 joints — 16 actuated + 2 follower fingers (one per
        # gripper) coupled via an ``<equality>`` constraint.
        assert model.njnt == 18
        names = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, i) for i in range(model.njnt)]
        assert names == [
            "openarm_left_joint1",
            "openarm_left_joint2",
            "openarm_left_joint3",
            "openarm_left_joint4",
            "openarm_left_joint5",
            "openarm_left_joint6",
            "openarm_left_joint7",
            "openarm_left_finger_joint1",  # driven (act[7])
            "openarm_left_finger_joint2",  # follower (no actuator)
            "openarm_right_joint1",
            "openarm_right_joint2",
            "openarm_right_joint3",
            "openarm_right_joint4",
            "openarm_right_joint5",
            "openarm_right_joint6",
            "openarm_right_joint7",
            "openarm_right_finger_joint1",  # driven (act[15])
            "openarm_right_finger_joint2",  # follower (no actuator)
        ]

    def test_actuators_are_position_mode(self) -> None:
        """Every v2 actuator is ``<position>`` mode with symmetric L/R gains.

        v1 had asymmetric LEFT/RIGHT finger gains (gain=1 vs 100)
        that made proportional control on the left side impossible.
        v2 fixed that.  This test fails loudly if upstream
        regresses.
        """
        model = mujoco.MjModel.from_xml_path(_OPENARM_MJCF)
        assert model.nu == 16
        # Standard MuJoCo position actuator compiles to
        # ``gainprm[0] == -biasprm[1]``.
        for i in range(model.nu):
            gain = float(model.actuator_gainprm[i][0])
            bias_p = float(model.actuator_biasprm[i][1])
            assert gain > 1.0, f"act[{i}] gain={gain} suggests torque mode"
            assert bias_p == pytest.approx(-gain, abs=1e-3), (
                f"act[{i}] gainprm={gain}, biasprm[1]={bias_p}; "
                "expected position actuator (gainprm == -biasprm[1])"
            )
        # Left + right finger actuator gains MUST be equal (the v1
        # asymmetric-gain bug fix).
        left_finger_kp = float(model.actuator_gainprm[7][0])
        right_finger_kp = float(model.actuator_gainprm[15][0])
        assert left_finger_kp == pytest.approx(right_finger_kp, abs=1e-3), (
            f"left finger kp={left_finger_kp} vs right kp={right_finger_kp}: "
            "v1 asymmetric-gain bug has regressed?"
        )

    def test_actuator_joint_alignment(self) -> None:
        model = mujoco.MjModel.from_xml_path(_OPENARM_MJCF)
        # Actuator i drives the expected MJCF joint name.
        expected_mjcf_actuator_joints = [
            "openarm_left_joint1",
            "openarm_left_joint2",
            "openarm_left_joint3",
            "openarm_left_joint4",
            "openarm_left_joint5",
            "openarm_left_joint6",
            "openarm_left_joint7",
            "openarm_left_finger_joint1",
            "openarm_right_joint1",
            "openarm_right_joint2",
            "openarm_right_joint3",
            "openarm_right_joint4",
            "openarm_right_joint5",
            "openarm_right_joint6",
            "openarm_right_joint7",
            "openarm_right_finger_joint1",
        ]
        for i in range(model.nu):
            driven_jnt = int(model.actuator_trnid[i, 0])
            jnt_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, driven_jnt)
            assert jnt_name == expected_mjcf_actuator_joints[i], (
                f"act[{i}] drives {jnt_name!r}, expected {expected_mjcf_actuator_joints[i]!r}"
            )


# ── Fixtures ──────────────────────────────────────────────────────────────────


@pytest.fixture()
def hal() -> OpenArmMujocoHAL:
    """Fresh OpenArm v2 HAL with gravity off and enough settle steps
    for the MJCF's native position-actuator PD to converge."""
    return OpenArmMujocoHAL(gravity_enabled=False, settle_steps=2000)


# ── Protocol conformance ──────────────────────────────────────────────────────


# ── OpenArm-specific lifecycle tests ──────────────────────────────────────────
#
# Shared protocol compliance and standard lifecycle tests are consolidated in
# tests/sim/test_hal_protocol_contracts.py (parametrized across all MuJoCo HALs).
# Keep only OpenArm-specific tests here.


# ── read_state ────────────────────────────────────────────────────────────────


class TestReadState:
    def test_returns_jointstate_with_sixteen_joints(self, connected_hal: OpenArmMujocoHAL) -> None:
        state = connected_hal.read_state()
        assert isinstance(state, JointState)
        assert len(state.name) == 16
        assert state.name == [j.name for j in OPENARM_DESCRIPTION.joints]
        assert len(state.position) == 16
        assert len(state.velocity) == 16
        assert state.stamp_ns > 0

    def test_perception_starvation_warns_not_latch_when_old(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A starved servicing gap warns once and returns live state — never latches.

        Deploy-sim regression: ``read_state`` reads live in-process ``MjData``
        (always current), so a gap > ``staleness_limit_s`` is executor
        starvation, not bad data — it must NOT raise a latched
        ``ROSPerceptionStale``, and the next read must self-heal.
        """
        hal = OpenArmMujocoHAL(gravity_enabled=False, settle_steps=1, staleness_limit_s=0.001)
        hal.connect()
        try:
            real_monotonic = time.monotonic
            monkeypatch.setattr(time, "monotonic", lambda: real_monotonic() + 10.0)
            # Must return the live state, not raise.
            state = hal.read_state()
            assert state.position
            # Recoverable: the clock was refreshed, so the next read is fresh.
            assert hal.read_state().position
        finally:
            hal.disconnect()


# ── send_action ───────────────────────────────────────────────────────────────


class TestSendAction:
    def test_slot_group_is_reassembled_and_applied_once_the_last_slot_lands(
        self, connected_hal: OpenArmMujocoHAL
    ) -> None:
        """ADR-0102 on the twin: four slot actions become one 16-DoF step.

        The runner emits the OpenArm's bimanual contract as four typed actions
        per inference tick — two 7-joint JOINT_POSITION slots padded to 16-D
        and carrying ``joint_names``, two GRIPPER_POSITION slots addressed by
        ``ee_name``. Until this landed the twin refused the gripper slots
        (``only supports joint_position``) and the tick never completed
        (lab Orin, 2026-09-22). Nothing may move before the last slot arrives,
        and ``last_committed_tick`` is what the lifecycle node acknowledges.
        """
        joints = connected_hal.description.joints
        names = [j.name for j in joints]
        left, left_grip = names[0:7], names[7]
        right, right_grip = names[8:15], names[15]
        before = list(connected_hal.read_state().position)

        def _inside(name: str, value: float) -> float:
            # The two sides mirror some joint conventions (see the robot README),
            # so a target is only meaningful if it is inside THAT joint's range.
            lims = joints[names.index(name)].position_limits
            if lims is None:
                return value
            lo, hi = float(lims[0]), float(lims[1])
            return min(max(value, lo + 0.05), hi - 0.05)

        def _joint_slot(joint_names: list[str], value: float) -> Action:
            padded = [0.0] * 16
            for name in joint_names:
                padded[names.index(name)] = _inside(name, value)
            return Action(
                control_mode=ControlMode.JOINT_POSITION,
                horizon=1,
                joint_targets=[padded],
                joint_names=joint_names,
                tick_index=1,
                tick_group_size=4,
                stamp_ns=time.time_ns(),
            )

        def _gripper_slot(ee: str, value: float) -> Action:
            return Action(
                control_mode=ControlMode.GRIPPER_POSITION,
                horizon=1,
                gripper=[value],
                ee_name=ee,
                tick_index=1,
                tick_group_size=4,
                stamp_ns=time.time_ns(),
            )

        connected_hal.send_action(_joint_slot(left, 0.1))
        connected_hal.send_action(_gripper_slot(left_grip, 0.4))
        connected_hal.send_action(_joint_slot(right, -0.1))
        assert connected_hal.last_committed_tick == 0
        assert list(connected_hal.read_state().position) == pytest.approx(before, abs=1e-6)

        connected_hal.send_action(_gripper_slot(right_grip, -0.4))
        assert connected_hal.last_committed_tick == 1
        after = connected_hal.read_state().position
        for name in left:
            assert after[names.index(name)] == pytest.approx(_inside(name, 0.1), abs=0.03), name
        for name in right:
            assert after[names.index(name)] == pytest.approx(_inside(name, -0.1), abs=0.03), name
        assert after[names.index(left_grip)] == pytest.approx(0.4, abs=0.05)
        assert after[names.index(right_grip)] == pytest.approx(-0.4, abs=0.05)

    @staticmethod
    def _zero_tick(hal: OpenArmMujocoHAL, tick: int) -> list[Action]:
        """The four slots of one grouped tick, every target at zero."""
        names = [j.name for j in hal.description.joints]
        left, left_grip, right, right_grip = names[0:7], names[7], names[8:15], names[15]

        def _joints(joint_names: list[str]) -> Action:
            return Action(
                control_mode=ControlMode.JOINT_POSITION,
                horizon=1,
                joint_targets=[[0.0] * 16],
                joint_names=joint_names,
                tick_index=tick,
                tick_group_size=4,
                stamp_ns=time.time_ns(),
            )

        def _gripper(ee: str) -> Action:
            return Action(
                control_mode=ControlMode.GRIPPER_POSITION,
                horizon=1,
                gripper=[0.0],
                ee_name=ee,
                tick_index=tick,
                tick_group_size=4,
                stamp_ns=time.time_ns(),
            )

        return [_joints(left), _gripper(left_grip), _joints(right), _gripper(right_grip)]

    def test_a_tick_at_or_below_the_last_committed_one_is_refused(
        self, connected_hal: OpenArmMujocoHAL
    ) -> None:
        """A whole group of an already-committed tick would replay stale targets.

        The stager only guards the tick in flight, and the lifecycle node's
        monotonic acknowledgement would hide the replay; the HAL refuses it
        before staging. A reconnect restarts the numbering.
        """
        for slot in self._zero_tick(connected_hal, 1):
            connected_hal.send_action(slot)
        assert connected_hal.last_committed_tick == 1

        stale = self._zero_tick(connected_hal, 1)[0]
        with pytest.raises(ROSRuntimeError, match="stale slot group"):
            connected_hal.send_action(stale)
        assert connected_hal.last_committed_tick == 1

        # The next tick is unaffected by the refusal.
        connected_hal.send_action(self._zero_tick(connected_hal, 2)[0])
        assert connected_hal.last_committed_tick == 1

        connected_hal.disconnect()
        assert connected_hal.last_committed_tick == 0

    def test_a_slot_is_refused_while_disconnected(self, hal: OpenArmMujocoHAL) -> None:
        """An incomplete group used to return success on a disconnected twin and keep the slot."""
        with pytest.raises(ROSRuntimeError, match="not connected"):
            hal.send_action(self._zero_tick(hal, 1)[0])


# ── estop ─────────────────────────────────────────────────────────────────────
# Standard estop contract is tested in test_hal_protocol_contracts.py (parametrized).
# No OpenArm-specific estop behavior to test.


# ── Closed-loop physics (v2 native PD — exact convergence) ───────────────────


class TestClosedLoopMujoco:
    """Real MuJoCo physics — no mocks.  v2's native ``<position>``
    actuators with per-class kp/kv track step inputs cleanly, so
    every closed-loop test asserts **exact** convergence to the
    commanded pose (unlike the v1 era, which required direction-only
    bounds on the wrist joints because the software PD couldn't
    brake the link inertia inside the actuator's saturated torque
    budget).
    """

    # 0.15 rad is the largest magnitude that fits inside every arm
    # joint's MJCF ctrlrange — ``left_joint2`` is bounded to
    # [-3.32, +0.17] and ``right_joint2`` (mirrored) to [-0.17, +3.32],
    # so the narrowest positive / negative slot can absorb is 0.174 rad.
    # Pick a value comfortably inside both to avoid the actuator-side
    # clamp masking convergence success.
    _OPENARM_SAFE_ARM_TARGET: float = 0.15

    def test_left_arm_per_joint_convergence(self, connected_hal: OpenArmMujocoHAL) -> None:
        for slot in range(7):
            target = [0.0] * 16
            target[slot] = self._OPENARM_SAFE_ARM_TARGET
            connected_hal.send_action(
                Action(
                    control_mode=ControlMode.JOINT_POSITION,
                    horizon=1,
                    joint_targets=[target],
                    stamp_ns=time.time_ns(),
                )
            )
            state = connected_hal.read_state()
            assert state.position[slot] == pytest.approx(self._OPENARM_SAFE_ARM_TARGET, abs=1e-2), (
                f"left-arm slot {slot} ({state.name[slot]!r}) failed to converge: "
                f"read {state.position[slot]!r}"
            )

    def test_right_arm_per_joint_convergence(self, connected_hal: OpenArmMujocoHAL) -> None:
        for slot in range(8, 15):
            target = [0.0] * 16
            target[slot] = self._OPENARM_SAFE_ARM_TARGET
            connected_hal.send_action(
                Action(
                    control_mode=ControlMode.JOINT_POSITION,
                    horizon=1,
                    joint_targets=[target],
                    stamp_ns=time.time_ns(),
                )
            )
            state = connected_hal.read_state()
            assert state.position[slot] == pytest.approx(self._OPENARM_SAFE_ARM_TARGET, abs=1e-2), (
                f"right-arm slot {slot} ({state.name[slot]!r}) failed to converge: "
                f"read {state.position[slot]!r}"
            )

    def test_both_arms_converge_simultaneously(self, connected_hal: OpenArmMujocoHAL) -> None:
        """Multi-joint convergence — v2's per-class PD has enough
        damping for simultaneous-target moves without the saturation
        artifacts that plagued the v1 era."""
        target = [0.0] * 16
        # Modest deltas inside every joint's forcerange budget.
        target[0] = -0.3
        target[1] = -0.2
        target[3] = 0.5  # left_joint4 is positive-only
        target[8] = 0.3
        target[9] = 0.2
        target[11] = 0.5  # right_joint4 is positive-only
        connected_hal.send_action(
            Action(
                control_mode=ControlMode.JOINT_POSITION,
                horizon=1,
                joint_targets=[target],
                stamp_ns=time.time_ns(),
            )
        )
        state = connected_hal.read_state()
        for i in (0, 1, 3, 8, 9, 11):
            assert state.position[i] == pytest.approx(target[i], abs=1e-2), (
                f"slot {i} ({state.name[i]!r}) read {state.position[i]!r}, expected {target[i]!r}"
            )

    def test_left_gripper_opens(self, connected_hal: OpenArmMujocoHAL) -> None:
        # v2 left gripper ctrlrange is [0, 0.7854] rad (closed → open).
        target = [0.0] * 16
        target[7] = 0.5
        connected_hal.send_action(
            Action(
                control_mode=ControlMode.JOINT_POSITION,
                horizon=1,
                joint_targets=[target],
                stamp_ns=time.time_ns(),
            )
        )
        state = connected_hal.read_state()
        assert state.position[7] == pytest.approx(0.5, abs=1e-2)
        # Right gripper stays closed.
        assert state.position[15] == pytest.approx(0.0, abs=1e-2)

    def test_right_gripper_opens(self, connected_hal: OpenArmMujocoHAL) -> None:
        # v2 right gripper ctrlrange is [-0.7854, 0] rad (mirrored).
        target = [0.0] * 16
        target[15] = -0.5
        connected_hal.send_action(
            Action(
                control_mode=ControlMode.JOINT_POSITION,
                horizon=1,
                joint_targets=[target],
                stamp_ns=time.time_ns(),
            )
        )
        state = connected_hal.read_state()
        assert state.position[7] == pytest.approx(0.0, abs=1e-2)
        assert state.position[15] == pytest.approx(-0.5, abs=1e-2)

    def test_follower_finger_tracks_driver(self, connected_hal: OpenArmMujocoHAL) -> None:
        """The v2 MJCF couples ``finger_joint2`` to ``finger_joint1``
        via an ``<equality>`` constraint per side.  Commanding the
        driven finger must move the follower in tandem — a wiring
        regression check that surfaces if a future v2 update drops
        the equality block."""
        target = [0.0] * 16
        target[7] = 0.4  # left gripper
        target[15] = -0.4  # right gripper
        connected_hal.send_action(
            Action(
                control_mode=ControlMode.JOINT_POSITION,
                horizon=1,
                joint_targets=[target],
                stamp_ns=time.time_ns(),
            )
        )
        # Reach into the MJCF state for the follower finger qpos
        # (left_finger_joint2 = qpos[8]; right_finger_joint2 = qpos[17]).
        assert connected_hal._data is not None
        left_driver = float(connected_hal._data.qpos[7])
        left_follower = float(connected_hal._data.qpos[8])
        right_driver = float(connected_hal._data.qpos[16])
        right_follower = float(connected_hal._data.qpos[17])
        assert left_driver == pytest.approx(left_follower, abs=1e-2), (
            f"left finger driver {left_driver!r} vs follower {left_follower!r} — "
            "equality constraint missing?"
        )
        assert right_driver == pytest.approx(right_follower, abs=1e-2), (
            f"right finger driver {right_driver!r} vs follower {right_follower!r} — "
            "equality constraint missing?"
        )

    def test_per_slot_identity_wiring(self, connected_hal: OpenArmMujocoHAL) -> None:
        """Wiring check — every action slot drives exactly its joint.

        Sweeps the 16 slots one at a time with a fresh HAL per
        iteration (no state accumulation) and asserts the commanded
        joint converges to the commanded value while every other
        slot stays at zero.  Alternates signs to catch sign flips,
        L/R swaps, and off-by-one wiring errors.
        """
        # left_joint4 / right_joint4 are positive-only; left gripper is
        # positive-only [0, 0.7854]; right gripper is negative-only
        # [-0.7854, 0].  Pin those four slots to their valid sign;
        # alternate the rest.
        positive_only = {3, 7, 11}
        negative_only = {15}
        for slot in range(16):
            if slot in positive_only:
                expected_sign = 1.0
            elif slot in negative_only:
                expected_sign = -1.0
            else:
                expected_sign = 1.0 if slot % 2 == 0 else -1.0
            magnitude = (
                0.3
                if "gripper" in OPENARM_DESCRIPTION.joints[slot].name
                else self._OPENARM_SAFE_ARM_TARGET
            )
            expected = expected_sign * magnitude
            hal = OpenArmMujocoHAL(gravity_enabled=False, settle_steps=2000)
            hal.connect()
            try:
                target = [0.0] * 16
                target[slot] = expected
                hal.send_action(
                    Action(
                        control_mode=ControlMode.JOINT_POSITION,
                        horizon=1,
                        joint_targets=[target],
                        stamp_ns=time.time_ns(),
                    )
                )
                state = hal.read_state()
                assert state.position[slot] == pytest.approx(expected, abs=1e-2), (
                    f"slot {slot} ({state.name[slot]!r}) read {state.position[slot]!r}, "
                    f"expected {expected!r} — wiring mismatch?"
                )
                # Other slots stay near zero.
                for other in range(16):
                    if other == slot:
                        continue
                    assert abs(state.position[other]) < 2e-2, (
                        f"slot {other} ({state.name[other]!r}) drifted to "
                        f"{state.position[other]} when only slot {slot} was commanded"
                    )
            finally:
                hal.disconnect()


# ── Full lifecycle sequence ───────────────────────────────────────────────────


class TestFullLifecycle:
    def test_connect_read_send_disconnect(self, hal: OpenArmMujocoHAL) -> None:
        hal.connect()
        try:
            state0 = hal.read_state()
            assert len(state0.name) == 16

            target = [0.0] * 16
            target[0] = -0.3  # left_joint1
            target[3] = 0.5  # left_joint4
            target[7] = 0.4  # left gripper open
            target[8] = 0.3  # right_joint1
            target[11] = 0.5  # right_joint4
            target[15] = -0.4  # right gripper open
            hal.send_action(
                Action(
                    control_mode=ControlMode.JOINT_POSITION,
                    horizon=1,
                    joint_targets=[target],
                    stamp_ns=time.time_ns(),
                )
            )
            state1 = hal.read_state()
            for i in (0, 3, 7, 8, 11, 15):
                assert state1.position[i] == pytest.approx(target[i], abs=1e-2), (
                    f"slot {i} ({state1.name[i]!r}) read {state1.position[i]!r}, "
                    f"expected {target[i]!r}"
                )
        finally:
            hal.disconnect()
        with pytest.raises(ROSRuntimeError):
            hal.read_state()


# ── Cameras the twin renders ──────────────────────────────────────────────────


class TestTwinCameras:
    """Every RGB sensor the manifest declares must come out of the twin's MJCF.

    Thor, 2026-10-02: the wrist panels stayed on "Waiting for image messages"
    through a whole twin pass because the manifest named the cameras
    ``wrist_left`` / ``wrist_right`` while the MJCF names them with a
    ``camera_`` prefix, and ``top`` had no twin camera at all.
    """

    def test_every_rgb_sensor_names_a_camera_the_twin_has(
        self, connected_hal: OpenArmMujocoHAL
    ) -> None:
        handles = connected_hal.mujoco_handles()
        assert handles is not None
        model, _ = handles
        for sensor in OPENARM_DESCRIPTION.sensors:
            if sensor.modality != "rgb":
                continue
            cam = sensor.sim_camera_name or sensor.name
            assert mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, cam) >= 0, (
                f"{sensor.name}: MJCF has no camera {cam!r}"
            )

    def test_the_head_camera_is_rigged_at_the_zed_mount(
        self, connected_hal: OpenArmMujocoHAL
    ) -> None:
        """``top`` is spliced in by the camera rig (the upstream MJCF ships none)."""
        handles = connected_hal.mujoco_handles()
        assert handles is not None
        model, _ = handles
        upstream = mujoco.MjModel.from_xml_path(_OPENARM_MJCF)
        assert mujoco.mj_name2id(upstream, mujoco.mjtObj.mjOBJ_CAMERA, "top") < 0
        cam = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "top")
        assert cam >= 0
        # head_zed lives only in the manifest (the code constant mirrors the RGB set).
        from openral_core import RobotDescription

        repo = os.path.join(os.path.dirname(__file__), "..", "..")
        manifest = os.path.join(repo, "robots", "openarm", "robot.yaml")
        sensors = RobotDescription.from_yaml(manifest).sensors
        zed = next(s for s in sensors if s.name == "head_zed")
        assert zed.static_transform_xyz_rpy is not None
        # In MJCF world coordinates (== openarm_base) the rigged camera sits at the mount.
        body = model.cam_bodyid[cam]
        world_pos = model.body_pos[body] + model.cam_pos[cam]
        assert world_pos == pytest.approx(zed.static_transform_xyz_rpy[:3], abs=1e-6)


# ── Depth self-filter bodies resolve once ─────────────────────────────────────


class TestDepthSelfFilterResolvesOnce:
    def test_a_second_resolve_is_a_no_op(self, connected_hal: OpenArmMujocoHAL) -> None:
        """A fixed dual-arm resolves both base bodies to ``None``; that must not read as
        "not resolved yet" (Thor, 2026-10-02: re-resolved on every depth frame). Built
        through the real constructor: the first cut of this fix set the flag only in the
        reset path and the HAL node died on its first frame."""
        rclpy = pytest.importorskip("rclpy")
        from openral_hal.sim_sensor_bridge import SimSensorBridge

        handles = connected_hal.mujoco_handles()
        assert handles is not None
        model, _ = handles
        rclpy.init()
        node = rclpy.create_node("test_depth_self_filter_resolve")
        try:
            bridge = SimSensorBridge(node, connected_hal, OPENARM_DESCRIPTION, viewer_enabled=False)
            assert not bridge._depth_bodies_resolved
            bridge._resolve_depth_base_body(model)
            assert bridge._depth_bodies_resolved
            assert bridge._depth_base_body is None  # the OpenArm case that looped
            resolved = bridge._depth_self_bodies
            assert resolved
            bridge._depth_self_bodies = frozenset({-1})  # sentinel a re-resolve overwrites
            bridge._resolve_depth_base_body(model)
            assert bridge._depth_self_bodies == frozenset({-1})
            bridge._depth_self_bodies = resolved
        finally:
            node.destroy_node()
            rclpy.shutdown()


def test_one_action_is_one_control_period_on_the_twin() -> None:
    """Regression for issue #358: the OpenArm twin advances 1/30 s per action.

    The manifest no longer pins ``settle_steps: 4`` (8 ms per action, the rest
    of the clock wall-paced by the idle stepper); the HAL derives 17 physics
    steps at 1/510 s from ``action_spec.control_freq_hz`` at connect, so 30
    actions advance exactly 1.0 s of sim time and the twin pass of the voxel
    tutorial is timing-equivalent to the real run.
    """
    from openral_core import Action, ControlMode

    hal = OpenArmMujocoHAL(gravity_enabled=False)
    hal.connect()
    try:
        handles = hal.mujoco_handles()
        assert handles is not None
        model, data = handles
        assert hal.sim_dt_per_tick_s == pytest.approx(1 / 30, rel=1e-9)
        assert hal._settle_steps * float(model.opt.timestep) == pytest.approx(1 / 30, rel=1e-9)
        assert hal._step_while_active is False
        hold = Action(
            control_mode=ControlMode.JOINT_POSITION,
            joint_targets=[list(hal.read_state().position)],
        )
        t0 = float(data.time)
        for _ in range(30):
            hal.send_action(hold)
        assert float(data.time) - t0 == pytest.approx(1.0, rel=1e-6)
    finally:
        hal.disconnect()


# ── read_images ───────────────────────────────────────────────────────────────


# Rendering SIGABRTs on a headless host without GL/EGL; probe in a subprocess first.
@pytest.mark.skipif(
    (_RENDERER_ERROR := mujoco_renderer_probe_error()) is not None,
    reason=f"mujoco renderer unavailable: {_RENDERER_ERROR}",
)
def test_wrist_cameras_render_when_the_scene_renamed_them() -> None:
    """The tabletop composer renames ``camera_wrist_*`` to ``wrist_*``; the twin still renders them.

    ``robots/openarm/robot.yaml`` names the upstream ``camera_wrist_*``, so the
    composed ``scenes/deploy/openarm_tabletop.yaml`` scene used to log
    ``camera_absent`` and stream no wrist frames. Built the way the lifecycle
    node's ``_compose_scene_mjcf`` + ``build_hal`` do for a bare-twin scene.
    """
    import tempfile
    from pathlib import Path

    from openral_core import RobotDescription
    from openral_core.code_refs import import_code_ref
    from openral_core.schemas import DeployScene
    from openral_hal import build_hal
    from openral_hal._mujoco_arm import MujocoArmHAL
    from structlog.testing import capture_logs

    root = Path(__file__).resolve().parents[2]
    scene = DeployScene.from_yaml(str(root / "scenes/deploy/openarm_tabletop.yaml"))
    assert scene.composition is not None
    desc = RobotDescription.from_yaml(str(root / "robots/openarm/robot.yaml"))
    composer = import_code_ref(scene.composition.composer, setting="composition.composer")
    xml, meshdir = composer(**scene.composition.params)  # type: ignore[operator]  # reason: import_code_ref returns object; the composer contract is (xml, meshdir)
    assert 'name="wrist_left"' in xml  # the composer still renames
    # Beside meshdir so the MJCF's relative mesh paths resolve.
    if not os.access(meshdir.parent, os.W_OK):
        pytest.skip(f"the OpenArm asset cache {meshdir.parent} is read-only")
    fd, scene_path = tempfile.mkstemp(
        prefix="openarm_composed_scene_", suffix=".xml", dir=meshdir.parent
    )
    with os.fdopen(fd, "w") as fh:
        fh.write(xml)
    try:
        hal = build_hal(desc, mode="sim", transport={"mjcf_path": scene_path})
        assert isinstance(hal, MujocoArmHAL)
        hal.connect()
        try:
            with capture_logs() as logs:
                frames = hal.read_images()
        finally:
            hal.disconnect()
    finally:
        os.unlink(scene_path)
    sensors = {s.name: s for s in desc.sensors}
    for name in ("wrist_left", "wrist_right"):
        intr = sensors[name].intrinsics
        assert intr is not None
        assert frames[name].shape == (intr.height, intr.width, 3)
    fallbacks = {e["sensor"] for e in logs if e["event"] == "hal.read_images.camera_fallback"}
    assert fallbacks == {"wrist_left", "wrist_right"}
