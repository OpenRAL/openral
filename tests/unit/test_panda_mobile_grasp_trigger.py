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

import pytest
from openral_core import JointState, RobotDescription, gripper_command_to_position
from openral_hal._grasp_trigger import GraspEvent, PositionStallConfig, PositionStallTrigger

_ROBOT = "robots/panda_mobile/robot.yaml"
_TICK_NS = 33_333_333  # 30 Hz, the twin's joint-state rate


@pytest.fixture(scope="module")
def panda() -> RobotDescription:
    return RobotDescription.from_yaml(_ROBOT)


def _replay(
    panda: RobotDescription, command: float, jaw: list[float]
) -> tuple[list[GraspEvent], PositionStallTrigger]:
    trigger = PositionStallTrigger(panda, config=PositionStallConfig.for_rate(30.0))
    trigger.command(command)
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
