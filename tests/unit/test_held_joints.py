"""A partial joint row is completed from the last command, or refused (``HeldJoints``).

Real SO-101 and UR5e manifests; the measured state is the ``JointState`` the HAL publishes.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pytest
from openral_core import Action, ControlMode, JointState, RobotDescription
from openral_core.exceptions import ROSConfigError, ROSPerceptionStale
from openral_runner import HeldJoints

_ROBOTS = Path(__file__).resolve().parents[2] / "robots"
SO101 = RobotDescription.from_yaml(str(_ROBOTS / "so101_follower" / "robot.yaml"))
NAMES = [j.name for j in SO101.joints]
ARM = NAMES[:-1]
GRIP = NAMES[-1]


def _row(values: list[float], named: list[str] | None = None, **fields: object) -> Action:
    return Action.model_validate(
        {
            "control_mode": ControlMode.JOINT_POSITION,
            "joint_targets": [values],
            "joint_names": named,
            **fields,
        }
    )


def _at(*values: float) -> Callable[[], JointState]:
    return lambda: JointState(name=NAMES, position=list(values), stamp_ns=1)


def _send(held: HeldJoints, action: Action, measured: Callable[[], JointState]) -> Action:
    """Complete ``action`` and have the HAL acknowledge it."""
    epoch = held.epoch
    whole = held.complete(action, measured)
    held.applied([whole], epoch)
    return whole


def _targets(action: Action) -> list[float]:
    assert action.joint_targets is not None and action.joint_names is None
    return action.joint_targets[-1]


def test_a_moveit_plan_keeps_the_grip_the_policy_commanded() -> None:
    """The jaw is stopped by the object at 0.35; holding it there would let go."""
    held = HeldJoints(SO101)
    _send(held, _row([0.2] * 5 + [0.1]), _at(*[0.2] * 5, 0.35))
    held.begin_goal()
    whole = _send(held, _row([0.3] * 5 + [0.0], ARM), _at(*[0.2] * 5, 0.35))
    assert _targets(whole) == [0.3] * 5 + [0.1]


def test_a_gripper_ramp_does_not_let_the_arm_sag_step_by_step() -> None:
    """Every row of the goal repeats the arm's command, not where gravity has it."""
    held = HeldJoints(SO101)
    _send(held, _row([0.2] * 5 + [0.0]), _at(*[0.2] * 5, 0.0))
    held.begin_goal()
    for i in range(1, 4):
        whole = _send(held, _row([0.0] * 5 + [i / 10], [GRIP]), _at(*[0.2 - 0.01 * i] * 5, 0.0))
        assert _targets(whole) == [0.2] * 5 + [i / 10]


def test_nothing_sent_yet_holds_the_first_measurement_for_the_whole_goal() -> None:
    held = HeldJoints(SO101)
    held.begin_goal()
    first = _send(held, _row([0.0] * 5 + [0.5], [GRIP]), _at(*[0.4] * 5, 0.2))
    second = _send(held, _row([0.0] * 5 + [0.6], [GRIP]), _at(*[0.37] * 5, 0.5))
    assert _targets(first)[:5] == _targets(second)[:5] == [0.4] * 5


@pytest.mark.parametrize("known", [False, True], ids=["nothing-sent", "command-known"])
def test_a_stale_or_missing_measurement_refuses(known: bool) -> None:
    held = HeldJoints(SO101)
    if known:
        _send(held, _row([0.2] * 6), _at(*[0.2] * 6))

    def stale() -> JointState:
        raise ROSPerceptionStale("Joint state is 3 s old")

    with pytest.raises(ROSPerceptionStale):
        held.complete(_row([0.3] * 5 + [0.0], ARM), stale)
    without_grip = JointState(name=ARM, position=[0.2] * 5, stamp_ns=1)
    with pytest.raises(ROSPerceptionStale, match=GRIP):
        held.complete(_row([0.3] * 5 + [0.0], ARM), lambda: without_grip)


def test_a_stop_or_jog_forgets_the_command() -> None:
    """After a stop the arm is limp or jogged: its old command is a jump, not a hold."""
    held = HeldJoints(SO101)
    _send(held, _row([0.2] * 5 + [0.1]), _at(*[0.2] * 6))
    held.forget("stop")
    whole = held.complete(_row([0.0] * 5 + [0.5], [GRIP]), _at(*[-0.6] * 5, 0.3))
    assert _targets(whole) == [-0.6] * 5 + [0.5]


def test_a_command_acknowledged_after_a_stop_is_not_remembered() -> None:
    held = HeldJoints(SO101)
    epoch = held.epoch
    held.forget("stop")  # lands between the send and its acknowledgement
    held.applied([_row([0.2] * 6)], epoch)
    whole = held.complete(_row([0.0] * 5 + [0.5], [GRIP]), _at(*[-0.6] * 5, 0.3))
    assert _targets(whole)[:5] == [-0.6] * 5


def test_an_arm_moved_between_goals_is_held_where_it_is() -> None:
    held = HeldJoints(SO101)
    _send(held, _row([0.2] * 6), _at(*[0.2] * 6))
    held.begin_goal()
    whole = held.complete(_row([0.0] * 5 + [0.5], [GRIP]), _at(0.9, *[0.2] * 5))
    assert _targets(whole) == [0.9, 0.2, 0.2, 0.2, 0.2, 0.5]


def test_a_first_tick_that_leaves_the_arm_out_does_not_settle_its_comparison() -> None:
    """The arm was moved by hand; the goal opens the jaw first and holds the arm later."""
    held = HeldJoints(SO101)
    _send(held, _row([0.2] * 6), _at(*[0.2] * 6))
    held.begin_goal()
    grip = Action(control_mode=ControlMode.GRIPPER_POSITION, gripper=[0.9], ee_name=GRIP)
    _send(held, grip, _at(0.9, *[0.2] * 5))
    whole = _send(held, _row([0.0] * 5 + [0.5], [GRIP]), _at(0.9, *[0.2] * 5))
    assert _targets(whole) == [0.9, 0.2, 0.2, 0.2, 0.2, 0.5]
    # That row commanded the arm: from here a lag is a lag, not a hand.
    whole = held.complete(_row([0.0] * 5 + [0.6], [GRIP]), _at(0.7, *[0.2] * 5))
    assert _targets(whole)[0] == 0.9


def test_a_row_the_kernel_refused_does_not_settle_the_comparison() -> None:
    held = HeldJoints(SO101)
    _send(held, _row([0.2] * 6), _at(*[0.2] * 6))
    held.begin_goal()
    for _ in range(2):  # the first is never acknowledged
        whole = held.complete(_row([0.0] * 5 + [0.5], [GRIP]), _at(0.9, *[0.2] * 5))
        assert _targets(whole)[0] == 0.9


def test_a_goal_compares_only_before_its_own_first_command() -> None:
    """A lagging arm mid-goal is not an arm somebody moved."""
    held = HeldJoints(SO101)
    held.begin_goal()
    _send(held, _row([0.2] * 6), _at(*[0.0] * 6))
    whole = held.complete(_row([0.0] * 5 + [0.5], [GRIP]), _at(*[0.0] * 6))
    assert _targets(whole) == [0.2] * 5 + [0.5]


def test_a_lone_gripper_command_leaves_the_arm_known() -> None:
    held = HeldJoints(SO101)
    _send(held, _row([0.2] * 6), _at(*[0.2] * 6))
    grip = Action(control_mode=ControlMode.GRIPPER_POSITION, gripper=[0.9], ee_name="jaw")
    _send(held, grip, _at(*[0.2] * 6))
    whole = held.complete(_row([0.0] * 5 + [0.5], [GRIP]), _at(*[0.17] * 6))
    assert _targets(whole) == [0.2] * 5 + [0.5]
    with pytest.raises(ROSConfigError, match=GRIP):
        held.complete(_row([0.2] * 5 + [0.0], ARM), _at(*[0.2] * 6))


def test_a_command_never_acknowledged_leaves_the_jaw_unknown() -> None:
    """The jaw may or may not have opened: refuse rather than guess."""
    held = HeldJoints(SO101)
    _send(held, _row([0.2] * 5 + [0.1]), _at(*[0.2] * 6))
    held.applied([_row([0.2] * 5 + [0.9])], held.epoch, confirmed=False)
    held.begin_goal()
    with pytest.raises(ROSConfigError, match=GRIP):
        held.complete(_row([0.3] * 5 + [0.0], ARM), _at(*[0.2] * 6))


def test_a_moveit_plan_after_an_openarm_slot_group_keeps_both_grips() -> None:
    """Each slot owns its joints; a gripper slot's value is the joint's position."""
    robot = RobotDescription.from_yaml(str(_ROBOTS / "openarm" / "robot.yaml"))
    names = [j.name for j in robot.joints]
    held = HeldJoints(robot)

    def padded(side: str, value: float) -> list[float]:
        return [value if n.startswith(f"{side}_joint") else 0.0 for n in names]

    tick: list[Action] = [
        Action(
            control_mode=ControlMode.JOINT_POSITION,
            joint_targets=[padded(side, value)],
            joint_names=[n for n in names if n.startswith(f"{side}_joint")],
            tick_group_size=4,
        )
        for side, value in (("right", 0.3), ("left", 0.1))
    ] + [
        Action(
            control_mode=ControlMode.GRIPPER_POSITION,
            gripper=[value],
            ee_name=f"{side}_gripper",
            tick_group_size=4,
        )
        for side, value in (("right", 0.02), ("left", 0.04))
    ]
    held.applied(tick, held.epoch)
    held.begin_goal()
    left = [n for n in names if n.startswith("left_joint")]

    def measured() -> JointState:
        where = {n: 0.3 if n.startswith("right") else 0.1 for n in names}
        return JointState(name=names, position=[where[n] for n in names], stamp_ns=1)

    whole = held.complete(_row(padded("left", 0.2), left[::-1]), measured)
    assert whole.joint_names is None and whole.joint_targets is not None
    got = dict(zip(names, whole.joint_targets[0], strict=True))
    assert {got[n] for n in left} == {0.2}
    assert {got[n] for n in names if n.startswith("right_joint")} == {0.3}
    assert (got["left_gripper"], got["right_gripper"]) == (0.04, 0.02)


def test_a_base_joint_is_never_given_a_position() -> None:
    robot = RobotDescription.from_yaml(str(_ROBOTS / "openamrobot_v2" / "robot.yaml"))
    names = [j.name for j in robot.joints]
    base = set(robot.base_joints or ())
    left = [n for n in names if n.startswith("left_joint")]
    row = _row([0.0] * len(names), left)
    whole = HeldJoints(robot).complete(
        row, lambda: JointState(name=names, position=[0.02] * len(names), stamp_ns=1)
    )
    assert whole.joint_names == [n for n in names if n not in base]
    assert whole.joint_targets is not None
    got = dict(zip(names, whole.joint_targets[0], strict=True))
    assert {got[n] for n in base} == {0.0} and got["lift_joint"] == 0.02


def test_a_mode_change_leaves_no_position_to_hold() -> None:
    held = HeldJoints(SO101)
    _send(held, _row([0.2] * 6), _at(*[0.2] * 6))
    nudge = Action(control_mode=ControlMode.JOINT_VELOCITY, joint_velocities=[[0.1] * 6])
    _send(held, nudge, _at(*[0.2] * 6))
    with pytest.raises(ROSConfigError, match="last command was not one joint position"):
        held.complete(_row([0.0] * 5 + [0.5], [GRIP]), _at(*[0.2] * 6))
    held.begin_goal()  # the arm may be held where it rests, a jaw never may
    assert (
        _targets(held.complete(_row([0.0] * 5 + [0.5], [GRIP]), _at(*[0.2] * 6)))[:5] == [0.2] * 5
    )
    with pytest.raises(ROSConfigError, match=GRIP):
        held.complete(_row([0.2] * 5 + [0.0], ARM), _at(*[0.2] * 6))
    _send(held, _row([0.2] * 6), _at(*[0.2] * 6))  # a whole position row settles it
    assert _targets(held.complete(_row([0.3] * 5 + [0.0], ARM), _at(*[0.2] * 6)))[5] == 0.2


def test_a_chunk_whose_rows_disagree_names_no_one_command() -> None:
    held = HeldJoints(SO101)
    chunk = _row([0.0], None, horizon=2, joint_targets=[[0.2] * 5 + [0.1], [0.2] * 5 + [0.9]])
    _send(held, chunk, _at(*[0.2] * 6))
    with pytest.raises(ROSConfigError, match=GRIP):
        held.complete(_row([0.3] * 5 + [0.0], ARM), _at(*[0.2] * 6))


@pytest.mark.parametrize(
    ("measured", "expected"), [(-0.01, 0.0), (1.02, 1.0), (1.4, None), (float("nan"), None)]
)
def test_a_held_joint_resting_past_its_limit(measured: float, expected: float | None) -> None:
    """Encoder noise past the closed stop holds at the limit; a real excursion is refused."""
    held = HeldJoints(SO101)
    row = _row([0.3] * 5 + [0.0], ARM)
    if expected is None:
        with pytest.raises((ROSConfigError, ROSPerceptionStale), match=GRIP):
            held.complete(row, _at(*[0.2] * 5, measured))
    else:
        assert _targets(held.complete(row, _at(*[0.2] * 5, measured)))[5] == expected


@pytest.mark.parametrize("named", [[*ARM, "nope"], [ARM[0], ARM[0]], []], ids=str)
def test_a_row_that_cannot_be_placed_is_refused(named: list[str]) -> None:
    with pytest.raises(ROSConfigError, match="names"):
        HeldJoints(SO101).complete(_row([0.1] * 6, named), _at(*[0.0] * 6))


def test_only_a_position_row_of_full_width_is_completed() -> None:
    held = HeldJoints(SO101)
    velocity = Action(
        control_mode=ControlMode.JOINT_VELOCITY, joint_velocities=[[0.1] * 6], joint_names=ARM
    )
    with pytest.raises(ROSConfigError, match="only a joint_position row"):
        held.complete(velocity, _at(*[0.0] * 6))
    with pytest.raises(ROSConfigError, match="6 wide"):
        held.complete(_row([0.1] * 5, ARM), _at(*[0.0] * 6))


def test_rows_that_need_nothing_pass_through_without_a_reading() -> None:
    def unread() -> JointState:
        raise AssertionError("a whole row must not wait for a measurement")

    held = HeldJoints(SO101)
    slot = _row([0.1] * 6, ARM, tick_index=1, tick_group_size=2)
    for action in (_row([0.1] * 6), _row([0.1] * 6, NAMES), slot):
        assert held.complete(action, unread) is action
