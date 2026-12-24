"""HAL arm commands reach the Isaac manifest scene by name, as absolute targets.

The regression: ``SimAttachedHAL``'s default packer assumes the robosuite slot
order (base first, one gripper in the LAST slot) and per-step deltas, while the
Isaac scene's layout is ``[non-base joints in manifest order, base twist]``. On
a live Isaac 6.1 run an arm JOINT_POSITION drove panda_mobile's base 1 m, a
gripper "open" spun it 1 rad, and every OpenArm slot tick was refused (a
zero-padded 16-wide row vs the packer's 14). The env now packs its own actions
(``pack_action`` / ``idle_action`` hooks, ``pack_isaac_action``).

Two halves, both GPU-free and on the real manifests:

* ``pack_isaac_action`` against ``IsaacActionLayout.from_description``;
* the full deploy path — real warehouse YAML → real loader + factory →
  ``SimAttachedHAL`` → a real sidecar subprocess (the real wire + serve loop,
  Kit stubbed at the process boundary) that records the vector Isaac would get.
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt
import pytest
from openral_core import Action, RobotDescription
from openral_core.exceptions import ROSConfigError
from openral_core.schemas import ControlMode
from openral_sim.backends.isaac_sim import IsaacActionLayout, pack_isaac_action

if TYPE_CHECKING:
    from openral_hal.sim_attached import SimAttachedHAL
    from openral_sim.rollout import SimRollout

_REPO_ROOT = Path(__file__).resolve().parents[2]
_FAKE_SIDECAR = _REPO_ROOT / "tests" / "unit" / "fakes" / "isaac_sidecar_no_kit.py"


def _desc(robot: str) -> RobotDescription:
    return RobotDescription.from_yaml(str(_REPO_ROOT / "robots" / robot / "robot.yaml"))


def _nan_eq(got: npt.ArrayLike, want: list[float]) -> None:
    np.testing.assert_array_equal(np.isnan(got), np.isnan(np.asarray(want)))
    np.testing.assert_allclose(np.nan_to_num(got), np.nan_to_num(np.asarray(want)), atol=1e-6)


NAN = math.nan

# ── pack_isaac_action on the real manifests ───────────────────────────────────


def test_panda_mobile_layout_is_manifest_order_then_twist() -> None:
    layout = IsaacActionLayout.from_description(_desc("panda_mobile"))
    assert layout.slots == (*(f"panda_joint{i}" for i in range(1, 8)), "panda_gripper")
    assert layout.dim == 11


def test_arm_command_fills_arm_slots_and_never_the_base() -> None:
    layout = IsaacActionLayout.from_description(_desc("panda_mobile"))
    arm = [0.0, 0.5, 0.0, -1.0, 0.0, 1.0, 0.0]
    out = pack_isaac_action(
        Action(control_mode=ControlMode.JOINT_POSITION, joint_targets=[arm]), layout, None
    )
    # Absolute targets in the arm slots, gripper untouched (HOLD), base still.
    _nan_eq(out, [*arm, NAN, 0.0, 0.0, 0.0])


def test_gripper_command_fills_the_gripper_slot_and_holds_the_arm() -> None:
    layout = IsaacActionLayout.from_description(_desc("franka_panda"))
    prev = np.array([0.1, 0.2, 0.3, -1.0, 0.0, 1.0, 0.0, NAN], dtype=np.float32)
    # franka's end-effector is panda_hand; its gripper joint is panda_gripper.
    out = pack_isaac_action(
        Action(control_mode=ControlMode.GRIPPER_POSITION, gripper=[1.0], ee_name="panda_hand"),
        layout,
        prev,
    )
    _nan_eq(out, [0.1, 0.2, 0.3, -1.0, 0.0, 1.0, 0.0, 1.0])


def test_twist_holds_every_joint_and_a_joint_command_stops_the_base() -> None:
    layout = IsaacActionLayout.from_description(_desc("panda_mobile"))
    twist = pack_isaac_action(
        Action(control_mode=ControlMode.BODY_TWIST, body_twist=[(0.5, 0.0, 0.0, 0.0, 0.0, 0.2)]),
        layout,
        None,
    )
    _nan_eq(twist, [NAN] * 8 + [0.5, 0.0, 0.2])
    arm = pack_isaac_action(
        Action(control_mode=ControlMode.JOINT_POSITION, joint_targets=[[0.0] * 7]), layout, twist
    )
    assert arm[-3:].tolist() == [0.0, 0.0, 0.0]


def test_openarm_slot_rows_are_placed_by_joint_names() -> None:
    desc = _desc("openarm")
    layout = IsaacActionLayout.from_description(desc)
    names = [j.name for j in desc.joints]
    right = [f"right_joint{i}" for i in range(1, 8)]
    row = [0.0] * len(names)
    for name in right:
        row[names.index(name)] = -0.3
    out = pack_isaac_action(
        Action(control_mode=ControlMode.JOINT_POSITION, joint_targets=[row], joint_names=right),
        layout,
        None,
    )
    want = [NAN] * 16
    for name in right:
        want[layout.slots.index(name)] = -0.3
    _nan_eq(out, want)  # the zero-padded left arm is NOT commanded to 0 rad
    grip = pack_isaac_action(
        Action(control_mode=ControlMode.GRIPPER_POSITION, gripper=[-0.7], ee_name="right_gripper"),
        layout,
        out,
    )
    assert grip[layout.slots.index("right_gripper")] == pytest.approx(-0.7)
    assert np.isnan(grip[layout.slots.index("left_gripper")])


def test_a_multi_hand_gripper_command_drives_its_own_hands_fingers() -> None:
    """R1 Pro's ``left_gripper`` is no joint: it drives the two finger joints on its mount,
    each in its own units (half open: the normalised channel 0.5, the 0.05 m finger 0.025)."""
    desc = _desc("r1pro")
    layout = IsaacActionLayout.from_description(desc)
    left = ("left_gripper_finger_joint1", "left_gripper_finger_joint2")
    assert layout.grippers_for("left_gripper") == left
    out = pack_isaac_action(
        Action(control_mode=ControlMode.GRIPPER_POSITION, gripper=[0.5], ee_name="left_gripper"),
        layout,
        None,
    )
    half = {"left_gripper_finger_joint1": 0.5, "left_gripper_finger_joint2": 0.025}
    for name in layout.slots:
        if name in left:
            assert out[layout.slots.index(name)] == pytest.approx(half[name])
        else:
            assert np.isnan(out[layout.slots.index(name)]), name  # the right hand holds


def test_ambiguous_gripper_and_unsupported_modes_are_refused() -> None:
    layout = IsaacActionLayout.from_description(_desc("openarm"))
    with pytest.raises(ROSConfigError, match="grippers are"):
        pack_isaac_action(
            Action(control_mode=ControlMode.GRIPPER_POSITION, gripper=[0.5]), layout, None
        )
    with pytest.raises(ROSConfigError, match="joint_velocity"):
        pack_isaac_action(
            Action(control_mode=ControlMode.JOINT_VELOCITY, joint_velocities=[[0.0] * 16]),
            layout,
            None,
        )


# ── the deploy path: SimAttachedHAL → real factory → recording sidecar ───────


@pytest.fixture
def recorded(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    pytest.importorskip("zmq", reason="isaacsim group (pyzmq) not installed")
    pytest.importorskip("msgpack", reason="isaacsim group (msgpack) not installed")
    out = tmp_path / "actions.jsonl"
    monkeypatch.setenv("OPENRAL_ISAAC_SIDECAR_PYTHON", sys.executable)
    monkeypatch.setenv("OPENRAL_ISAAC_SIDECAR_SCRIPT", str(_FAKE_SIDECAR))
    monkeypatch.setenv("OPENRAL_TEST_ISAAC_ARGV_OUT", str(tmp_path / "argv.json"))
    monkeypatch.setenv("OPENRAL_TEST_ISAAC_ACTIONS_OUT", str(out))
    # openarm.urdf's package://openarm_description meshes: a sourced workspace
    # wins over the public fetch, so an empty package dir keeps this offline
    # (the stubbed sidecar never reads a mesh).
    (tmp_path / "share" / "openarm_description").mkdir(parents=True)
    monkeypatch.setenv("AMENT_PREFIX_PATH", str(tmp_path))
    return out


def _hal(robot: str, scene: str) -> tuple[SimAttachedHAL, SimRollout]:
    import openral_sim.backends  # noqa: F401 — registers the isaac_sim scene
    from openral_hal.sim_attached import SimAttachedHAL
    from openral_hal.sim_bringup import build_sim_env_from_yaml

    env, seed = build_sim_env_from_yaml(str(_REPO_ROOT / "scenes" / "deploy" / scene))
    hal = SimAttachedHAL(env, _desc(robot), env_reset_seed=seed)
    hal.connect()
    return hal, env


def _rows(path: Path) -> list[list[float]]:
    if not path.exists():  # nothing stepped yet
        return []
    return [
        [NAN if v is None else v for v in json.loads(line)]
        for line in path.read_text().splitlines()
    ]


def test_hal_drives_panda_mobile_arm_gripper_and_base_into_their_own_slots(
    recorded: Path,
) -> None:
    hal, env = _hal("panda_mobile", "isaac_panda_mobile_warehouse.yaml")
    try:
        arm = [0.0, 0.5, 0.0, -1.0, 0.0, 1.0, 0.0]
        hal.send_action(Action(control_mode=ControlMode.JOINT_POSITION, joint_targets=[arm]))
        hal.send_action(Action(control_mode=ControlMode.GRIPPER_POSITION, gripper=[1.0]))
        before = len(_rows(recorded))
        hal.send_action(
            Action(
                control_mode=ControlMode.BODY_TWIST,
                body_twist=[(0.5, 0.0, 0.0, 0.0, 0.0, 0.0)],
            )
        )
        assert len(_rows(recorded)) == before, "a /cmd_vel setpoint steps nothing itself"
        t0 = hal.sim_time_ns()
        assert t0 is not None, "the Isaac sidecar reports its sim clock"
        time.sleep(0.6)  # wall time alone does not expire the hold: it is sim time
        # Step past the 0.5 s setpoint hold (diff_drive cmd_vel_timeout) in sim time.
        while (hal.sim_time_ns() or 0) - t0 < 500_000_000:
            assert hal.idle_step()
        hal.idle_step()
    finally:
        hal.disconnect()
        env.close()  # stops the sidecar — a leaked one is adopted by the next test
    rows = _rows(recorded)
    joint, grip = rows[before - 2 : before]
    _nan_eq(np.asarray(joint), [*arm, NAN, 0.0, 0.0, 0.0])  # base untouched
    # robosuite's close +1 lands as the closed jaw position 0.0 (#864), in the gripper slot.
    _nan_eq(np.asarray(grip), [*arm, 0.0, 0.0, 0.0, 0.0])  # gripper slot, not wz
    # Every idle step inside the hold integrates the held twist (joints HOLD), then
    # the hold expires.
    held, stopped = rows[before:-1], rows[-1]
    assert len(held) >= 2
    for row in held:
        _nan_eq(np.asarray(row), [NAN] * 8 + [0.5, 0.0, 0.0])
    _nan_eq(np.asarray(stopped), [NAN] * 8 + [0.0, 0.0, 0.0])  # idle HOLDs, never 0 rad


def test_a_standalone_close_reaches_every_detector_once_in_jaw_units(recorded: Path) -> None:
    """Review 6373578757 (Major): on the Isaac deploy path (no held-target hook) an ungrouped
    GRIPPER_POSITION is converted and applied (+1 lands as the closed jaw 0.0), so the HAL's
    grasp trigger, fed through a real lifecycle node, and the object tracker's command read
    must each see it once as the jaw it drives, not the raw command or nothing."""
    pytest.importorskip("rclpy")
    import rclpy
    from openral_hal.lifecycle import HALLifecycleNodeBase
    from openral_hal.vision_attachment_bridge import (
        VisionAttachmentBridge,
        VisionAttachmentConfig,
    )
    from openral_world_state.object_tracker.commands import jaw_commands
    from openral_world_state.object_tracker.session import TrackerSession

    robot = _desc("panda_mobile")
    hal, env = _hal("panda_mobile", "isaac_panda_mobile_warehouse.yaml")
    bridge = VisionAttachmentBridge(
        None, robot, config=VisionAttachmentConfig(camera="head"), hal_mode="sim"
    )
    (leg,) = bridge._legs
    session = TrackerSession(robot, cell_m=0.015, grounding_wait_s=5.0, derive_attach=True)

    class _SimNode(HALLifecycleNodeBase):
        def _create_hal(self) -> SimAttachedHAL:
            return hal

    rclpy.init()
    node = _SimNode("openral_hal_isaac_standalone_close_test")
    node._hal = node._create_hal()
    try:
        before = len(_rows(recorded))
        for close, jaw in ((1.0, 0.0), (0.5, 0.25), (-1.0, 1.0)):
            action = Action(
                control_mode=ControlMode.GRIPPER_POSITION, gripper=[close], ee_name="panda_gripper"
            )
            hal.send_action(action)
            node._fold_applied_command(bridge, action)
            assert leg.trigger.last_command == pytest.approx(jaw)
            got = jaw_commands(
                session.binders,
                [j.name for j in robot.joints],
                n_dof=1,
                flat=[close],
                joint_names=[],
                tick_group_size=1,
                ee_name="panda_gripper",
                to_position=session.jaw_to_position,
            )
            assert got == {"panda_gripper": pytest.approx(jaw)}
    finally:
        node.destroy_node()
        rclpy.shutdown()
        hal.disconnect()
        env.close()
    # Isaac drove each command as that jaw position, in the gripper slot.
    assert [row[7] for row in _rows(recorded)[before:]] == pytest.approx([0.0, 0.25, 1.0])


def test_hal_commits_an_openarm_slot_tick_as_one_step(recorded: Path) -> None:
    desc = _desc("openarm")
    names = [j.name for j in desc.joints]
    left = [f"left_joint{i}" for i in range(1, 8)]
    right = [f"right_joint{i}" for i in range(1, 8)]

    def padded(value: float, sel: list[str]) -> list[list[float]]:
        row = [0.0] * len(names)
        for name in sel:
            row[names.index(name)] = value
        return [row]

    def slot(**kw: object) -> Action:
        return Action(tick_index=1, tick_group_size=4, **kw)

    hal, env = _hal("openarm", "isaac_openarm_warehouse.yaml")
    try:
        before = len(_rows(recorded))
        for action in (
            slot(
                control_mode=ControlMode.JOINT_POSITION,
                joint_targets=padded(0.3, left),
                joint_names=left,
            ),
            slot(control_mode=ControlMode.GRIPPER_POSITION, gripper=[0.7], ee_name="left_gripper"),
            slot(
                control_mode=ControlMode.JOINT_POSITION,
                joint_targets=padded(-0.3, right),
                joint_names=right,
            ),
            slot(
                control_mode=ControlMode.GRIPPER_POSITION, gripper=[-0.7], ee_name="right_gripper"
            ),
        ):
            hal.send_action(action)
    finally:
        hal.disconnect()
        env.close()
    rows = _rows(recorded)
    assert len(rows) == before + 1, "a slot tick must commit as exactly one env step"
    # Manifest order: left arm, left gripper, right arm, right gripper.
    _nan_eq(np.asarray(rows[-1]), [0.3] * 7 + [0.7] + [-0.3] * 7 + [-0.7])


def test_an_openarm_tick_drives_openamrobot_v2_and_holds_lift_and_base(recorded: Path) -> None:
    """A 16-D OpenArm rSkill tick on OpenAMRobot 2.0: the arms move by name, the lift
    HOLDs (NaN) and the base stays still, all in one env step."""
    desc = _desc("openamrobot_v2")
    names = [j.name for j in desc.joints]
    left = [f"left_joint{i}" for i in range(1, 8)]
    right = [f"right_joint{i}" for i in range(1, 8)]

    def padded(value: float, sel: list[str]) -> list[list[float]]:
        row = [0.0] * len(names)
        for name in sel:
            row[names.index(name)] = value
        return [row]

    def slot(**kw: object) -> Action:
        return Action(tick_index=1, tick_group_size=4, **kw)

    hal, env = _hal("openamrobot_v2", "isaac_openamrobot_v2_warehouse.yaml")
    try:
        before = len(_rows(recorded))
        for action in (
            slot(
                control_mode=ControlMode.JOINT_POSITION,
                joint_targets=padded(0.3, left),
                joint_names=left,
            ),
            slot(control_mode=ControlMode.GRIPPER_POSITION, gripper=[0.7], ee_name="left_gripper"),
            slot(
                control_mode=ControlMode.JOINT_POSITION,
                joint_targets=padded(-0.3, right),
                joint_names=right,
            ),
            slot(
                control_mode=ControlMode.GRIPPER_POSITION, gripper=[-0.7], ee_name="right_gripper"
            ),
        ):
            hal.send_action(action)
        with pytest.raises(ROSConfigError, match="differential"):
            hal.send_action(
                Action(
                    control_mode=ControlMode.BODY_TWIST,
                    body_twist=[(0.0, 0.2, 0.0, 0.0, 0.0, 0.0)],
                )
            )
    finally:
        hal.disconnect()
        env.close()
    rows = _rows(recorded)
    assert len(rows) == before + 1, "a slot tick must commit as one env step; vy never steps"
    # Layout: lift, left arm, left gripper, right arm, right gripper, then (vx, vy, wz).
    _nan_eq(
        np.asarray(rows[-1]),
        [NAN, *[0.3] * 7, 0.7, *[-0.3] * 7, -0.7, 0.0, 0.0, 0.0],
    )


def test_a_mobile_manipulation_tick_keeps_its_twist(recorded: Path) -> None:
    """Twist + arm + gripper slots of ONE tick commit as one step with the twist
    intact (a later slot must not zero what an earlier one packed)."""
    hal, env = _hal("panda_mobile", "isaac_panda_mobile_warehouse.yaml")
    arm = [0.0, 0.5, 0.0, -1.0, 0.0, 1.0, 0.0]
    try:
        for action in (
            Action(
                control_mode=ControlMode.BODY_TWIST,
                body_twist=[(0.3, 0.0, 0.0, 0.0, 0.0, 0.1)],
                tick_index=1,
                tick_group_size=3,
            ),
            Action(
                control_mode=ControlMode.JOINT_POSITION,
                joint_targets=[arm],
                tick_index=1,
                tick_group_size=3,
            ),
            Action(
                control_mode=ControlMode.GRIPPER_POSITION,
                gripper=[1.0],
                tick_index=1,
                tick_group_size=3,
            ),
        ):
            hal.send_action(action)
        assert hal.base_twist[0] == pytest.approx(0.3)  # latched for /odom
    finally:
        hal.disconnect()
        env.close()
    _nan_eq(np.asarray(_rows(recorded)[-1]), [*arm, 0.0, 0.3, 0.0, 0.1])  # +1: jaw closed


def test_reconnect_drops_pre_reset_targets(recorded: Path) -> None:
    """After connect() re-resets the env, a base twist must not re-send the arm
    targets commanded before the reset."""
    hal, env = _hal("panda_mobile", "isaac_panda_mobile_warehouse.yaml")
    try:
        hal.send_action(Action(control_mode=ControlMode.JOINT_POSITION, joint_targets=[[0.5] * 7]))
        hal.connect()
        hal.send_action(
            Action(
                control_mode=ControlMode.BODY_TWIST,
                body_twist=[(0.2, 0.0, 0.0, 0.0, 0.0, 0.0)],
            )
        )
        hal.idle_step()  # the setpoint is integrated by the next step
    finally:
        hal.disconnect()
        env.close()
    _nan_eq(np.asarray(_rows(recorded)[-1]), [NAN] * 8 + [0.2, 0.0, 0.0])


def test_fixed_joints_take_no_slot_but_pad_named_rows() -> None:
    layout = IsaacActionLayout(joints=("mount", "j1", "grip"), roles=("fixed", "arm", "gripper"))
    assert layout.slots == ("j1", "grip")
    out = pack_isaac_action(
        Action(
            control_mode=ControlMode.JOINT_POSITION,
            joint_targets=[[0.0, 0.7, 0.0]],  # padded to ALL joints, fixed included
            joint_names=["j1"],
        ),
        layout,
        None,
    )
    _nan_eq(out, [0.7, NAN])


def test_keep_alive_leaves_the_sidecar_for_the_next_run_to_adopt(
    recorded: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``keep_alive``: closing leaves the sidecar up, the same launch adopts it.

    Real factory and wire against the sidecar's real serve loop (no-Kit scene); the
    first run without ``keep_alive`` ends it, and its port is free again.
    """
    import socket

    import yaml
    from openral_hal.sim_bringup import build_sim_env_from_yaml

    spawns = tmp_path / "spawns.txt"
    monkeypatch.setenv("OPENRAL_TEST_ISAAC_SPAWNS_OUT", str(spawns))
    src = yaml.safe_load(
        (_REPO_ROOT / "scenes" / "deploy" / "isaac_panda_mobile_warehouse.yaml").read_text()
    )

    def scene(keep: bool) -> str:
        doc = dict(src)
        doc["scene"] = {
            **doc["scene"],
            "backend_options": {**doc["scene"].get("backend_options", {}), "keep_alive": keep},
        }
        path = tmp_path / f"scene_{keep}.yaml"
        path.write_text(yaml.safe_dump(doc))
        return str(path)

    env, _ = build_sim_env_from_yaml(scene(True))
    port = env._client.port  # type: ignore[attr-defined]  # reason: Isaac rollout internals under test
    env.close()  # kept alive
    env, _ = build_sim_env_from_yaml(scene(True))
    env.close()  # adopted, kept alive again
    assert len(spawns.read_text().split()) == 1  # booted once
    env, _ = build_sim_env_from_yaml(scene(False))
    env.close()  # adopted, then ended: the sidecar `close` endpoint stops its loop
    assert len(spawns.read_text().split()) == 1
    deadline = time.monotonic() + 10.0
    while time.monotonic() < deadline:
        with socket.socket() as s:
            if s.connect_ex(("127.0.0.1", port)) != 0:
                break
        time.sleep(0.1)
    else:
        pytest.fail(f"sidecar still bound on {port} after a run without keep_alive")
