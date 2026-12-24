"""A gripper joint's column is a jaw position everywhere; a command is converted once (#864).

The maintainer's decision: a ``JOINT_POSITION`` row's gripper column carries the joint's
position (``position_limits``, what the safety kernel envelopes) on every path. A command in
the end effector's ``command_convention`` (an rSkill's ``GRIPPER_POSITION`` slot) is mapped
with ``gripper_command_to_position`` exactly once, where it becomes a column or a jaw
target: the slot-group composer, the Isaac packer, PandaMobileHAL, the tracker's slot read.
Every consumer of a column (Isaac's gripper map, the grasp trigger, the tracker) reads it
unconverted. For every robot but panda_mobile the map is the identity, so they are unchanged.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import pytest
from openral_core import RobotDescription, gripper_command_to_position
from openral_core.exceptions import ROSConfigError
from openral_core.schemas import GRIPPER_CONVENTION_ENDS, Action, ControlMode

_REPO = Path(__file__).resolve().parents[2]
_PANDAS = ("panda_mobile", "panda_mobile_vslam")


def _robot(name: str = "panda_mobile") -> RobotDescription:
    return RobotDescription.from_yaml(str(_REPO / "robots" / name / "robot.yaml"))


def _row(robot: RobotDescription, jaw: float) -> list[float]:
    row = [0.0] * len(robot.joints)
    row[[j.name for j in robot.joints].index("panda_gripper")] = jaw
    return row


def _grip(value: float) -> Action:
    return Action(
        control_mode=ControlMode.GRIPPER_POSITION, gripper=[value], ee_name="panda_gripper"
    )


@pytest.fixture(scope="module")
def scene_mod() -> object:
    tools = str(_REPO / "tools")
    if tools not in sys.path:
        sys.path.insert(0, tools)
    import isaac_manifest_scene

    return isaac_manifest_scene


def test_every_robot_but_panda_mobile_has_identity_conventions() -> None:
    """Pins the blast radius: the command map and the Isaac command ends are the identity for
    every gripper of every other robot, so this contract leaves them byte-for-byte as they
    were. A robot added with a non-identity convention must be listed here deliberately."""
    # r1pro: its hand's 0.05 m finger beside the normalised [0, 1] channel.
    listed = {*_PANDAS, "r1pro"}
    non_identity = set()
    for path in sorted((_REPO / "robots").glob("*/robot.yaml")):
        robot = RobotDescription.from_yaml(str(path))
        for joint in (j for j in robot.joints if j.role == "gripper"):
            try:
                to_position = gripper_command_to_position(robot, joint.name)
            except ROSConfigError:  # reason: a gripper tied to no end effector; unconverted
                continue
            lo, hi = joint.position_limits or (0.0, 1.0)
            if any(abs(to_position(x) - x) > 0 for x in (lo, (lo + hi) / 2, hi)):
                non_identity.add(robot.name)
            for ee in robot.end_effectors:
                ends = GRIPPER_CONVENTION_ENDS.get(ee.command_convention or "")
                if ends is not None and robot.name not in listed:
                    assert sorted(ends) == sorted((lo, hi)), (robot.name, ee.name)
    assert non_identity == listed


def test_a_fully_open_jaw_row_passes_the_kernel_and_opens_the_isaac_jaw(scene_mod: object) -> None:
    """A JOINT_POSITION row holding the jaw at 1.0 (open) is inside the kernel's joint
    envelope and drives Isaac's finger to its open target, 0.04 m. Before, Isaac read the
    column as a command, so 1.0 CLOSED the jaw and the open command -1 was refused."""
    from openral_safety.envelope_loader import _extract_joint_limits
    from openral_sim.backends.isaac_sim import (
        IsaacActionLayout,
        _build_robot_spec,
        pack_isaac_action,
    )

    robot = _robot()
    lo, hi, _, _ = _extract_joint_limits(robot, 1.0)
    jaw = [j.name for j in robot.joints].index("panda_gripper")
    assert lo[jaw] <= 1.0 <= hi[jaw]
    assert not lo[jaw] <= -1.0 <= hi[jaw]
    layout = IsaacActionLayout.from_description(robot)
    vec = pack_isaac_action(
        Action(control_mode=ControlMode.JOINT_POSITION, joint_targets=[_row(robot, 1.0)]),
        layout,
        None,
    )
    slot = float(vec[layout.slots.index("panda_gripper")])
    assert slot == 1.0
    (gripper,) = _build_robot_spec(robot, "panda_mobile")["grippers"]
    to_urdf = scene_mod.manifest_to_urdf_gripper  # type: ignore[attr-defined]
    assert to_urdf(gripper, slot) == pytest.approx(gripper["open"])
    assert gripper["open"] == pytest.approx(0.04)
    assert to_urdf(gripper, 0.0) == pytest.approx(gripper["closed"])


def test_a_policy_close_reaches_every_consumer_as_a_closed_jaw(scene_mod: object) -> None:
    """robosuite's +1 (close) from a policy's GRIPPER_POSITION slot arrives as 0.0 at the
    Isaac slot, the slot-group record the grasp trigger reads, the composed command, the
    tracker's jaw read and PandaMobileHAL's state."""
    from openral_hal._slot_group import compose_slot_group_action
    from openral_hal.panda_mobile import PandaMobileHAL
    from openral_hal.sim_attached import gripper_targets_action
    from openral_sim.backends.isaac_sim import IsaacActionLayout, pack_isaac_action
    from openral_world_state.object_tracker.commands import jaw_commands

    robot = _robot()
    names = [j.name for j in robot.joints]
    to_position = {"panda_gripper": gripper_command_to_position(robot, "panda_gripper")}
    layout = IsaacActionLayout.from_description(robot)
    assert pack_isaac_action(_grip(1.0), layout, None)[layout.slots.index("panda_gripper")] == 0.0
    arm = Action(
        control_mode=ControlMode.JOINT_POSITION,
        joint_targets=[_row(robot, 0.0)],
        joint_names=[n for n in names if n != "panda_gripper"],
    )
    composed = compose_slot_group_action([arm, _grip(1.0)], names, to_position=to_position)
    assert composed.joint_targets is not None
    assert composed.joint_targets[0][names.index("panda_gripper")] == 0.0
    twist = Action(control_mode=ControlMode.BODY_TWIST, body_twist=[[0.0] * 6])
    record = gripper_targets_action([twist, _grip(1.0)], robot, to_position=to_position)
    assert record is not None and record.joint_targets == [[0.0]]
    slot = jaw_commands(
        {"panda_gripper"},
        names,
        n_dof=1,
        flat=[1.0],
        joint_names=[],
        tick_group_size=3,
        ee_name="panda_gripper",
        to_position=to_position,
    )
    assert slot == {"panda_gripper": 0.0}
    hal = PandaMobileHAL()
    hal.connect()
    hal.send_action(_grip(1.0))
    assert hal.read_state().position[-1] == 0.0


def test_a_column_is_never_converted_a_second_time(scene_mod: object) -> None:
    """A jaw position 0.25 in a JOINT_POSITION row stays 0.25 at the Isaac slot, the
    tracker's row read and the grasp trigger. Read as robosuite's command it would be 0.375."""
    from openral_hal._grasp_trigger import PositionStallConfig, PositionStallTrigger
    from openral_sim.backends.isaac_sim import IsaacActionLayout, pack_isaac_action
    from openral_world_state.object_tracker.commands import jaw_commands

    robot = _robot()
    names = [j.name for j in robot.joints]
    row = Action(control_mode=ControlMode.JOINT_POSITION, joint_targets=[_row(robot, 0.25)])
    layout = IsaacActionLayout.from_description(robot)
    assert pack_isaac_action(row, layout, None)[layout.slots.index("panda_gripper")] == 0.25
    to_position = {"panda_gripper": gripper_command_to_position(robot, "panda_gripper")}
    got = jaw_commands(
        {"panda_gripper"},
        names,
        n_dof=len(names),
        flat=_row(robot, 0.25),
        joint_names=[],
        tick_group_size=1,
        ee_name="",
        to_position=to_position,
    )
    assert got == {"panda_gripper": 0.25}
    trigger = PositionStallTrigger(robot, config=PositionStallConfig.for_rate(30.0))
    trigger.command(0.0)
    assert trigger.closing  # 0.0 is the closed jaw itself, not robosuite's half-open 0.0


def test_libero_reads_its_scene_convention() -> None:
    """LIBERO drives franka_panda (``normalized_open_unit``) with robosuite's
    ``normalized_close_symmetric`` jaw: its +1 is the closed jaw (0.0), not the open 1.0 the
    end effector's own convention would read. (The sign-only ramp is robosuite's own state,
    read from the backend: ``SimAttachedHAL``'s held jaw target.)"""
    pytest.importorskip("openral_sim")
    import openral_sim.backends.libero  # noqa: F401  # registers the LIBERO suites
    from openral_core import jaw_position_maps
    from openral_sim.registry import SCENES

    meta = next(SCENES.meta(s) for s in SCENES.names() if s.startswith("libero"))
    franka = _robot("franka_panda")
    maps = jaw_position_maps(franka, convention=str(meta["gripper_convention"]))
    assert (maps["panda_gripper"](1.0), maps["panda_gripper"](-1.0)) == (0.0, 1.0)
    assert jaw_position_maps(franka)["panda_gripper"](0.3) == 0.3  # identity off-scene


@pytest.mark.parametrize(
    ("scene", "close", "jaw"),
    [
        (None, 1.0, 0.0),  # Isaac / no scene: linear, +1 is the closed jaw
        (None, 0.5, 0.25),  # linear: a part close is a part-closed jaw
    ],
)
def test_the_lifecycle_feeds_the_trigger_one_unit_grouped_or_not(
    scene: str | None, close: float, jaw: float
) -> None:
    """CodeRabbit 4945161328 / 4945218349: the lifecycle node folds a slot group's
    ``last_applied_action`` and an ungrouped action as sent
    (``HALLifecycleNodeBase._fold_applied_command``). Both reach the grasp trigger as a jaw
    position: a group's GRIPPER_POSITION close as the jaw it drives (on RoboCasa's
    sign-only jaw, the backend's held target: ``test_one_close_then_zeros_*``), an ungrouped
    row's column as is. CodeRabbit 4945968641: on a real ``HALLifecycleNodeBase`` subclass
    in a real rclpy context, holding the HAL its ``_create_hal`` returns (what
    ``on_configure`` stores)."""
    pytest.importorskip("rclpy")
    pytest.importorskip("openral_sim")
    from types import SimpleNamespace

    import openral_sim.backends.robocasa  # noqa: F401  # registers the kitchen scenes
    import rclpy
    from openral_hal.lifecycle import HALLifecycleNodeBase
    from openral_hal.sim_attached import SimAttachedHAL
    from openral_hal.vision_attachment_bridge import (
        VisionAttachmentBridge,
        VisionAttachmentConfig,
    )

    from tests.unit.fakes.fake_sim_env import GroupStepFakeSimEnv

    robot = _robot()
    env = GroupStepFakeSimEnv(action_dim=12)
    scene_spec: Any = SimpleNamespace(id=scene)  # only the id is read (`_scene_id`)
    env.scene = scene_spec
    hal = SimAttachedHAL(env, robot)
    hal.connect()
    bridge = VisionAttachmentBridge(
        None, robot, config=VisionAttachmentConfig(camera="head"), hal_mode="sim"
    )
    (leg,) = bridge._legs

    class _SimNode(HALLifecycleNodeBase):
        def _create_hal(self) -> SimAttachedHAL:
            return hal

    rclpy.init()
    node = _SimNode("openral_hal_jaw_contract_test")
    node._hal = node._create_hal()
    try:
        common = {"tick_index": 1, "tick_group_size": 3, "runner_session_id": 0xB0B}
        arm = [f"panda_joint{i}" for i in range(1, 8)]
        group = [
            Action(control_mode=ControlMode.BODY_TWIST, body_twist=[[0.1] + [0.0] * 5], **common),
            Action(
                control_mode=ControlMode.JOINT_POSITION,
                joint_targets=[[0.0] * 3 + [0.2] * 7 + [0.0]],
                joint_names=arm,
                **common,
            ),
            Action(
                control_mode=ControlMode.GRIPPER_POSITION,
                gripper=[close],
                ee_name="panda_gripper",
                **common,
            ),
        ]
        for slot in group:
            hal.send_action(slot)
            node._fold_applied_command(bridge, slot)
        assert leg.trigger.last_command == jaw
        for column in (1.0, 0.0):
            row = Action(
                control_mode=ControlMode.JOINT_POSITION, joint_targets=[_row(robot, column)]
            )
            node._fold_applied_command(bridge, row)
            assert leg.trigger.last_command == column
    finally:
        node.destroy_node()
        rclpy.shutdown()


def _without_gripper_limits(robot: RobotDescription) -> RobotDescription:
    return robot.model_copy(
        update={
            "joints": [
                j.model_copy(update={"position_limits": None}) if j.role == "gripper" else j
                for j in robot.joints
            ]
        }
    )


def test_a_tied_grippers_unit_error_reaches_the_caller() -> None:
    """CodeRabbit 4945968611: only a gripper tied to no end effector (r1pro's hand) is placed
    as sent. A tied normalised gripper with no ``position_limits`` to map onto must refuse,
    not fall back to the identity (+1 would open the panda's jaw)."""
    pytest.importorskip("openral_sim")
    from openral_core import jaw_position_maps
    from openral_sim.backends.isaac_sim import IsaacActionLayout

    bare = _without_gripper_limits(_robot())
    with pytest.raises(ROSConfigError, match="position_limits"):
        IsaacActionLayout.from_description(bare)
    with pytest.raises(ROSConfigError, match="position_limits"):
        jaw_position_maps(bare)
    # r1pro's hand: each finger tied by its mount, mapped onto its own limits.
    r1pro = jaw_position_maps(_robot("r1pro"))
    assert r1pro["left_gripper_finger_joint1"](0.5) == pytest.approx(0.5)
    assert r1pro["left_gripper_finger_joint2"](0.5) == pytest.approx(0.025)
    for path in sorted((_REPO / "robots").glob("*/robot.yaml")):
        jaw_position_maps(RobotDescription.from_yaml(str(path)))  # every shipped robot maps


def _held_hal(scene: str = "robocasa/PickPlaceCounterToSink") -> Any:
    """A SimAttachedHAL over robosuite's real PandaGripper (``RobosuiteJawFakeSimEnv``)."""
    pytest.importorskip("robosuite")
    pytest.importorskip("openral_sim")
    from types import SimpleNamespace

    import openral_sim.backends.robocasa  # noqa: F401  # registers the kitchen scenes
    from openral_hal.sim_attached import SimAttachedHAL

    from tests.unit.fakes.fake_sim_env import RobosuiteJawFakeSimEnv

    env = RobosuiteJawFakeSimEnv(action_dim=12)
    spec: Any = SimpleNamespace(id=scene)
    env.scene = spec
    hal = SimAttachedHAL(env, _robot())
    hal.connect()
    return hal


def _grouped(hal: Any, tick: int, close: float) -> None:
    common = {"tick_index": tick, "tick_group_size": 2, "runner_session_id": 0xB0B}
    arm = [f"panda_joint{i}" for i in range(1, 8)]
    hal.send_action(
        Action(
            control_mode=ControlMode.JOINT_POSITION,
            joint_targets=[[0.2] * 7],  # the robosuite packer's arm-only row
            joint_names=arm,
            **common,
        )
    )
    hal.send_action(
        Action(
            control_mode=ControlMode.GRIPPER_POSITION,
            gripper=[close],
            ee_name="panda_gripper",
            **common,
        )
    )


def _jaw(record: Action | None) -> float:
    assert record is not None
    assert record.joint_targets is not None
    names = record.joint_names or [j.name for j in _robot().joints]  # full-dof row: manifest order
    return dict(zip(names, record.joint_targets[-1], strict=True))["panda_gripper"]


def _ramp(hal: Any) -> tuple[float, Any]:
    """robosuite's per-step jaw ramp (``PandaGripper.speed``: 0.2 in the 1.5 fork RoboCasa
    runs, 0.01 in LIBERO's 1.4) and the command -> jaw map the HAL records with."""
    from openral_core import jaw_position_maps

    return float(hal._env.robots[0].gripper["right"].speed), jaw_position_maps(_robot())[
        "panda_gripper"
    ]


def test_one_close_then_zeros_records_robosuites_partial_target() -> None:
    """CodeRabbit 4946821537: one +1 then zeros leaves robosuite's jaw target one ramp step
    toward closed (``current_action`` = speed), and the HAL records that, not a closed 0.0
    rebuilt from the command history. An empty jaw settled there is no stall: the trigger
    does not ATTACH."""
    from openral_core import JointState
    from openral_hal._grasp_trigger import PositionStallConfig, PositionStallTrigger

    hal = _held_hal()
    speed, to_jaw = _ramp(hal)
    for tick, close in enumerate((1.0, 0.0, 0.0, 0.0), start=1):
        _grouped(hal, tick, close)
    jaw = _jaw(hal.last_applied_action)
    assert jaw == pytest.approx(to_jaw(speed))
    assert jaw > 0.35  # nowhere near the closed jaw a history map recorded
    robot = _robot()
    names = [j.name for j in robot.joints]
    trigger = PositionStallTrigger(robot, config=PositionStallConfig.for_rate(30.0))
    trigger.command(jaw)
    for k in range(60):  # 2 s of an empty jaw resting at its target
        position = [0.0] * len(names)
        position[names.index("panda_gripper")] = jaw
        state = JointState(name=names, position=position, stamp_ns=10**9 + k * 33_333_333)
        assert trigger.update(state) is None


def test_grouped_close_ungrouped_opens_then_a_grouped_zero_follow_the_backend() -> None:
    """CodeRabbit 4946821551: every path records the target robosuite holds. Grouped +1 until
    closed (jaw 0.0); two ungrouped -1 open it two ramp steps (``applied_command`` after
    each); a grouped 0 then holds that, not the 0.0 a grouped-only history had."""
    hal = _held_hal()
    speed, to_jaw = _ramp(hal)
    steps = round(1.0 / speed)
    for tick in range(1, steps + 1):
        _grouped(hal, tick, 1.0)
    assert _jaw(hal.last_applied_action) == pytest.approx(0.0)
    for step in (1, 2):
        opening = Action(
            control_mode=ControlMode.GRIPPER_POSITION,
            gripper=[-1.0],
            ee_name="panda_gripper",
            tick_index=steps + step,
        )
        hal.send_action(opening)
        assert _jaw(hal.applied_command(opening)) == pytest.approx(to_jaw(1.0 - step * speed))
    _grouped(hal, steps + 3, 0.0)
    assert _jaw(hal.last_applied_action) == pytest.approx(to_jaw(1.0 - 2 * speed))


def test_a_whole_row_named_in_the_policys_order_records_the_jaw_in_its_own_column() -> None:
    """The columns are in robot order (ADR-0102) however the slot orders its names."""
    hal = _held_hal()
    speed, to_jaw = _ramp(hal)
    _grouped(hal, 1, 1.0)
    names = [j.name for j in _robot().joints]
    row = Action(
        control_mode=ControlMode.JOINT_POSITION,
        joint_targets=[[0.01 * i for i in range(len(names))]],
        joint_names=names[::-1],
    )
    record = hal.applied_command(row)
    assert record.joint_targets is not None
    applied = dict(zip(names, record.joint_targets[0], strict=True))
    assert applied.pop("panda_gripper") == pytest.approx(to_jaw(speed))
    assert applied == {n: 0.01 * i for i, n in enumerate(names) if n != "panda_gripper"}


def test_the_record_follows_the_backend_across_a_reset() -> None:
    """CodeRabbit 4946821572: robosuite's (hard) reset re-loads the gripper, its target back
    to mid-travel (jaw 0.5). The first record after ``reset_episode`` reads it there, not
    the closed jaw the last episode left."""
    hal = _held_hal()
    speed, _ = _ramp(hal)
    steps = round(1.0 / speed)
    for tick in range(1, steps + 1):
        _grouped(hal, tick, 1.0)
    assert _jaw(hal.last_applied_action) == pytest.approx(0.0)
    hal.reset_episode()
    _grouped(hal, 1, 0.0)
    assert _jaw(hal.last_applied_action) == pytest.approx(0.5)


def test_the_tracker_and_the_hal_agree() -> None:
    """Review summary: one source of truth. On a sign-only scene the tracker's command stream
    (the kernel's ``/openral/safe_action``) cannot see robosuite's integrated target, so it
    derives no ATTACH from commands there: the HAL's trigger, which reads the held target,
    is the one ATTACH source. Elsewhere both convert with ``jaw_position_maps``: the same
    command gives the same jaw."""
    from openral_world_state.object_tracker.session import TrackerSession

    robot = _robot()
    kw: dict[str, Any] = {"cell_m": 0.015, "grounding_wait_s": 5.0, "derive_attach": True}
    sign_only = TrackerSession(robot, gripper_sign_only=True, **kw)
    assert sign_only.jaw_to_position == {}
    linear = TrackerSession(robot, **kw).jaw_to_position
    from openral_hal.sim_attached import SimAttachedHAL

    from tests.unit.fakes.fake_sim_env import GroupStepFakeSimEnv

    hal = SimAttachedHAL(GroupStepFakeSimEnv(action_dim=12), robot)  # no held target: Isaac
    hal.connect()
    common = {"tick_index": 1, "tick_group_size": 2, "runner_session_id": 0xB0B}
    hal.send_action(Action(control_mode=ControlMode.BODY_TWIST, body_twist=[[0.0] * 6], **common))
    hal.send_action(
        Action(
            control_mode=ControlMode.GRIPPER_POSITION,
            gripper=[0.3],
            ee_name="panda_gripper",
            **common,
        )
    )
    assert _jaw(hal.last_applied_action) == pytest.approx(linear["panda_gripper"](0.3))


def test_a_misspelt_scene_convention_is_refused() -> None:
    """CodeRabbit 4946821528: a ``convention`` that is no ``GripperConvention`` is a
    ``ROSConfigError``, not the identity map."""
    from openral_core import jaw_position_maps
    from openral_core.exceptions import ROSConfigError

    with pytest.raises(ROSConfigError, match="normalised_close_symmetric"):
        jaw_position_maps(_robot(), convention="normalised_close_symmetric")


def _lifecycle_node(hal: Any) -> Any:
    """A real ``HALLifecycleNodeBase`` subclass holding ``hal`` (rclpy must be initialised)."""
    from openral_hal.lifecycle import HALLifecycleNodeBase

    class _SimNode(HALLifecycleNodeBase):
        def _create_hal(self) -> Any:  # reason: the HAL under test
            return hal

    node = _SimNode("openral_hal_jaw_contract_record_test")
    node._hal = node._create_hal()
    return node


def _arm_stuck_faults(watch: Any) -> bool:
    """Feed 1 s of an arm resting at 0 rad; whether the watch faults."""
    names = [j.name for j in _robot().joints]
    for k in range(31):
        if watch.observe_state(names, [0.0] * len(names), k / 30.0) is not None:
            return True
    return False


@pytest.mark.parametrize("grouped", [False, True])
def test_a_held_jaw_record_keeps_the_arm_targets(grouped: bool) -> None:
    """CodeRabbit 4947790949: on a held-target backend the record replaces only the gripper
    column(s); every arm column the HAL applied stays. A TrackingWatch fed through the
    lifecycle still faults on an arm that does not follow, ungrouped or a slot group, and the
    jaw column is the target robosuite holds."""
    pytest.importorskip("rclpy")
    import rclpy
    from openral_hal._tracking_watch import TrackingWatch

    hal = _held_hal()
    rclpy.init()
    node = _lifecycle_node(hal)
    try:
        watch = TrackingWatch(_robot(), tolerance_rad=0.05, window_s=0.5)
        arm = [f"panda_joint{i}" for i in range(1, 8)]
        base = ["base_x", "base_y", "base_yaw"]
        if grouped:
            common = {"tick_index": 1, "tick_group_size": 2, "runner_session_id": 0xB0B}
            slots = [
                Action(
                    control_mode=ControlMode.JOINT_POSITION,
                    joint_targets=[[0.0] * 3 + [0.5] * 7],
                    joint_names=base + arm,
                    **common,
                ),
                Action(
                    control_mode=ControlMode.GRIPPER_POSITION,
                    gripper=[1.0],
                    ee_name="panda_gripper",
                    **common,
                ),
            ]
        else:
            slots = [
                Action(
                    control_mode=ControlMode.JOINT_POSITION,
                    joint_targets=[[0.5] * 7],
                    joint_names=arm,
                )
            ]
        for slot in slots:
            hal.send_action(slot)
            node._fold_applied_command(watch, slot)
        record = hal.last_applied_action if grouped else hal.applied_command(slots[0])
        assert record is not None
        assert record.joint_targets is not None
        names = record.joint_names or [j.name for j in _robot().joints]
        row = dict(zip(names, record.joint_targets[-1], strict=True))
        assert all(row[a] == pytest.approx(0.5) for a in arm)
        speed, to_jaw = _ramp(hal)
        held = to_jaw(speed) if grouped else to_jaw(0.0)  # one +1 step, or none
        assert row["panda_gripper"] == pytest.approx(held)
        assert _arm_stuck_faults(watch)
    finally:
        node.destroy_node()
        rclpy.shutdown()


def test_an_unstepped_robosuite_gripper_reads_the_midpoint_command() -> None:
    """CodeRabbit 4947790958: before its first ``format_action`` a PandaGripper's
    ``current_action`` is ``zeros(dof=1)``; ``[1]`` raised IndexError. It is the midpoint
    command 0 (jaw 0.5), and the second value once formatted."""
    pytest.importorskip("robosuite")
    pytest.importorskip("openral_sim")
    from openral_sim.backends._robosuite_jaw import held_gripper_commands

    from tests.unit.fakes.fake_sim_env import RobosuiteJawFakeSimEnv

    env = RobosuiteJawFakeSimEnv(action_dim=12)
    assert held_gripper_commands(env) == [0.0]
    hal = _held_hal()
    assert hal._held_jaw() == {"panda_gripper": pytest.approx(0.5)}
