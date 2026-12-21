"""panda_mobile's sim-measured grasp trigger: it arms, fires on a measured hold, never on nothing.

``robots/panda_mobile/robot.yaml`` declares ``panda_gripper``'s ``closure_calibration`` from
Isaac Sim closes recorded on 2026-12-15 (#861; 30 Hz joint states, sim clock): empty closes
settle at 0.00000-0.00004; closes on a soup can, a mustard bottle and a sugar box stall at
0.484-0.834 commanded closed and 0.308-0.632 short of a 0.2 command, with settled spans of
0.0002-0.0036. Each case replays those measured numbers through the real
``PositionStallTrigger`` on the real manifest (CLAUDE.md §1.11).

The jaw reads a ``[0 closed, 1 open]`` fraction while commands arrive in the end effector's
``normalized_close_symmetric`` (+1 closed, -1 open), so every command here is sent in that
convention, as the HAL hands it over (``gripper_command_to_position``).
"""

from __future__ import annotations

import numpy as np
import pytest
from openral_core import JointState, RobotDescription, gripper_command_to_position
from openral_core.exceptions import ROSConfigError
from openral_hal._grasp_trigger import GraspEvent, PositionStallConfig, PositionStallTrigger
from openral_world_state.object_tracker.session import TrackerSession

_ROBOT = "robots/panda_mobile/robot.yaml"
_TICK_NS = 33_333_333  # 30 Hz, the twin's joint-state rate


@pytest.fixture(scope="module")
def panda() -> RobotDescription:
    return RobotDescription.from_yaml(_ROBOT)


def _replay(
    panda: RobotDescription, command: float, jaw: list[float]
) -> tuple[list[GraspEvent], PositionStallTrigger]:
    trigger = PositionStallTrigger(panda, config=PositionStallConfig.for_rate(30.0))
    # The policy's command is converted once upstream (#864); the trigger reads the position.
    trigger.command(gripper_command_to_position(panda, "panda_gripper")(command))
    names = [j.name for j in panda.joints]
    index = names.index("panda_gripper")
    events: list[GraspEvent] = []
    for k, f in enumerate(jaw):
        position = [0.0] * len(names)
        position[index] = f
        event = trigger.update(
            JointState(name=names, position=position, stamp_ns=10**9 + k * _TICK_NS)
        )
        if event is not None:
            events.append(event)
    return events, trigger


def _settled(centre: float, span: float, n: int = 12) -> list[float]:
    """``n`` samples alternating over ``span`` around ``centre`` (the measured spread)."""
    return [centre + span / 2 * (1 if k % 2 else -1) for k in range(n)]


def test_the_manifest_builds_the_trigger_with_the_measured_calibration(
    panda: RobotDescription,
) -> None:
    """Fails on master: panda_gripper declared no closure_calibration (#861)."""
    trigger = PositionStallTrigger(panda, config=PositionStallConfig.for_rate(30.0))
    assert trigger.joint_name == "panda_gripper"
    assert trigger.thresholds == (0.0, 0.0, 0.15, 0.01, 0.20)


def test_commands_map_from_close_symmetric_into_the_jaw_fraction(
    panda: RobotDescription,
) -> None:
    to_position = gripper_command_to_position(panda, "panda_gripper")
    assert [to_position(c) for c in (1.0, 0.6, 0.0, -1.0)] == pytest.approx([0.0, 0.2, 0.5, 1.0])
    assert to_position(1.5) == 0.0  # clamped to the travel, as the Isaac scene drives it


@pytest.mark.parametrize(
    ("robot", "joint"),
    [
        ("droid_franka_robotiq", "finger_joint"),  # normalized_open_unit on [0, 1]
        ("so101_follower", "gripper"),  # normalized_open_unit on [0, 1]
        ("openarm", "left_gripper"),  # raw_joint_rad
    ],
)
def test_a_command_already_in_joint_units_is_unchanged(robot: str, joint: str) -> None:
    to_position = gripper_command_to_position(
        RobotDescription.from_yaml(f"robots/{robot}/robot.yaml"), joint
    )
    assert [to_position(v) for v in (0.0, 0.2, 0.45, 0.7854)] == pytest.approx(
        [0.0, 0.2, 0.45, 0.7854]
    )


@pytest.mark.parametrize(
    ("command", "jaw_centre", "span"),
    [
        (1.0, 0.484, 0.0036),  # the smallest hold gap commanded closed (sugar box)
        (1.0, 0.834, 0.0004),  # the largest (soup can)
        (0.6, 0.508, 0.0036),  # the smallest hold gap at the band edge (0.308, sugar box)
    ],
)
def test_a_measured_hold_attaches(
    panda: RobotDescription, command: float, jaw_centre: float, span: float
) -> None:
    events, _ = _replay(panda, command, _settled(jaw_centre, span))
    assert events == [GraspEvent.ATTACH]


@pytest.mark.parametrize(
    ("command", "jaw"),
    [
        (1.0, 0.00004),  # an empty close (rest 0.00000-0.00004)
        (0.6, 0.20003),  # a part-closed command the jaw tracks
        (-1.0, 1.0),  # held open
        # Commanded half-open (joint 0.5) and resting there. Read raw (command 0.0 against a
        # 0.5 jaw) this is "closed, stalled 0.5 short": the phantom ATTACH the unit mapping
        # removes.
        (0.0, 0.5),
    ],
)
def test_no_measured_empty_jaw_attaches(
    panda: RobotDescription, command: float, jaw: float
) -> None:
    events, trigger = _replay(panda, command, _settled(jaw, 0.000033))
    assert events == []
    assert not trigger.attached


def _with_gripper(
    description: RobotDescription, joint: str, ee_update: dict[str, object], **cal: float
) -> RobotDescription:
    """``description`` with its gripper end effectors / ``joint``'s calibration changed."""
    joints = [
        j.model_copy(update={"closure_calibration": j.closure_calibration.model_copy(update=cal)})
        if j.name == joint and cal and j.closure_calibration is not None
        else j
        for j in description.joints
    ]
    effectors = [ee.model_copy(update=ee_update) for ee in description.end_effectors]
    return description.model_copy(update={"joints": joints, "end_effectors": effectors})


def test_a_closed_position_off_the_limit_still_maps_open_to_the_far_end(
    panda: RobotDescription,
) -> None:
    """``closed_position`` 1e-10 (the trigger accepts it): -1 must still read open, not closed."""
    nudged = _with_gripper(panda, "panda_gripper", {}, closed_position=1e-10)
    to_position = gripper_command_to_position(nudged, "panda_gripper")
    assert to_position(-1.0) == pytest.approx(1.0)
    events, _ = _replay(nudged, -1.0, _settled(1.0, 0.000033))
    assert events == []


def test_a_width_command_is_refused(panda: RobotDescription) -> None:
    widths = _with_gripper(
        panda, "panda_gripper", {"command_convention": "width_meters", "command_range": (0, 0.08)}
    )
    with pytest.raises(ROSConfigError, match="width_meters"):
        gripper_command_to_position(widths, "panda_gripper")


def test_a_finger_is_driven_by_the_end_effector_on_its_hand() -> None:
    """r1pro's ``left_gripper`` drives both left fingers (mounted on its ``parent_link``),
    each in its own units: the normalised channel as is, the 0.05 m finger scaled."""
    r1pro = RobotDescription.from_yaml("robots/r1pro/robot.yaml")
    assert gripper_command_to_position(r1pro, "left_gripper_finger_joint1")(0.5) == 0.5
    assert gripper_command_to_position(r1pro, "left_gripper_finger_joint2")(0.5) == 0.025


def test_one_gripper_with_conflicting_end_effectors_is_refused() -> None:
    """A single gripper is driven by every declared end effector, so two that disagree on the
    convention are refused, not resolved by whichever is mounted on its hand (CodeRabbit on
    openral#891). franka_panda: its ``panda_hand`` is not named after its gripper joint."""
    panda = RobotDescription.from_yaml("robots/franka_panda/robot.yaml")
    (gripper,) = [j for j in panda.joints if j.role == "gripper"]
    ee = next(e for e in panda.end_effectors if e.command_convention is not None)
    mounted = ee.model_copy(update={"parent_link": gripper.parent_link})  # on the hand
    other = ee.model_copy(
        update={
            "name": f"{ee.name}_2",
            "parent_link": panda.joints[0].parent_link,  # elsewhere
            "command_convention": "normalized_close_symmetric",
        }
    )
    assert ee.command_convention != other.command_convention
    rest = [e for e in panda.end_effectors if e.name != ee.name]
    two = panda.model_copy(update={"end_effectors": [*rest, mounted, other]})
    with pytest.raises(ROSConfigError, match="conflicting"):
        gripper_command_to_position(two, gripper.name)


def test_the_tracker_reads_the_command_in_jaw_units() -> None:
    """The tracker converts a gripper slot's command once (``jaw_commands``) and the session
    reads the jaw position as is (#864).

    panda_mobile's hand has no pad geometry for the tracker, so the real DROID manifest
    (pads modelled) stands in with its end effector switched to panda's convention.
    """
    from openral_world_state.object_tracker.commands import jaw_commands

    droid = RobotDescription.from_yaml("robots/droid_franka_robotiq/robot.yaml")
    flipped = _with_gripper(
        droid, "finger_joint", {"command_convention": "normalized_close_symmetric"}
    )
    session = TrackerSession(
        flipped, cell_m=0.02, grounding_wait_s=3.0, require_hands=True, derive_attach=True
    )
    got = jaw_commands(
        {"finger_joint"},
        [j.name for j in flipped.joints],
        n_dof=1,
        flat=[1.0],
        joint_names=[],
        tick_group_size=2,
        ee_name="finger_joint",
        to_position=session.jaw_to_position,
    )
    assert got == {"finger_joint": 0.0}
    session.on_jaw_command("finger_joint", got["finger_joint"], 0)
    detector = session._stall["finger_joint"]
    assert detector._cmd == 0.0


def test_a_part_close_on_a_sign_only_jaw_arms_on_the_full_close_robosuite_applies(
    panda: RobotDescription,
) -> None:
    """CodeRabbit 4944312242: robosuite's PandaGripper (RoboCasa, LIBERO) takes only the
    command's sign, so +0.5 held drives the jaw fully closed. Converted linearly, +0.5 is a
    0.25 jaw target, outside close_band, and a soup-can hold never attached. The HAL records
    the target the gripper itself holds (#864, ``held_gripper_commands``): after +0.5 long
    enough that is the closed jaw."""
    pytest.importorskip("robosuite")
    from openral_core import jaw_position_maps
    from robosuite.models.grippers.panda_gripper import PandaGripper

    gripper = PandaGripper()
    for _ in range(round(1.0 / gripper.speed)):
        gripper.format_action(np.array([0.5]))
    to_jaw = jaw_position_maps(panda)["panda_gripper"]
    assert to_jaw(float(gripper.current_action[1])) == pytest.approx(0.0)
    assert to_jaw(0.5) == 0.25  # the linear read of the command itself
    hold = _settled(0.484, 0.0036)  # the measured soup-can hold
    trigger = PositionStallTrigger(panda, config=PositionStallConfig.for_rate(30.0))
    names = [j.name for j in panda.joints]
    for target, attaches in ((0.0, True), (to_jaw(0.5), False)):
        trigger = PositionStallTrigger(panda, config=PositionStallConfig.for_rate(30.0))
        trigger.command(target)
        events = []
        for k, f in enumerate(hold):
            position = [0.0] * len(names)
            position[names.index("panda_gripper")] = f
            event = trigger.update(
                JointState(name=names, position=position, stamp_ns=10**9 + k * _TICK_NS)
            )
            if event is not None:
                events.append(event)
        assert (events == [GraspEvent.ATTACH]) is attaches
