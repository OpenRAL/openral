"""A real HAL that commands every joint by position refuses a row it cannot place whole.

ADR-0102 rows are always full width: an action that names only some joints carries ``0.0``
at the others and trusts the HAL to hold them. A HAL that maps the row onto its joints by
position would send those zeros to the motors, so it must refuse the row instead. Every
shipped real manifest whose HAL maps by position is built through ``build_hal`` and driven
at its own transport boundary; the refusal must reach the caller before anything is sent.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pytest
from openral_core import Action, ControlMode, RobotDescription, ROSConfigError
from openral_hal.protocol import HAL
from openral_hal.resolver import build_hal
from openral_hal.sim_transport import SimTorqueSeam, SimTransport
from openral_hal.so100_follower import SO100FollowerHAL
from openral_hal.so100_sim import SO100DigitalTwin, SO100DigitalTwinConfig

_REPO_ROOT = Path(__file__).resolve().parents[2]
_ROS2_CONTROL = ("franka_panda", "openarm", "rizon_dual", "sawyer", "ur10e", "ur5e")
_ROBOTS = (*_ROS2_CONTROL, "aloha_bimanual", "so100_follower", "so101_follower")
#: HALs that cannot reassemble an ADR-0102 slot group (OpenArm and Rizon can).
_UNGROUPED = tuple(r for r in _ROBOTS if r not in ("openarm", "rizon_dual"))

#: Constructor inputs a real rig supplies; ``build_hal`` drops what a HAL does not take.
_RIG: dict[str, object] = {"require_can_links": False, "fci_ip": "172.16.0.2"}


class _RecordingTwin(SO100DigitalTwin):
    """The SO-100 digital twin, keeping every command its bus received."""

    def __init__(self) -> None:
        super().__init__(SO100DigitalTwinConfig())
        self.sent: list[dict[str, float]] = []

    def send_action(self, action: dict[str, float]) -> dict[str, float]:
        self.sent.append(dict(action))
        applied: dict[str, float] = super().send_action(action)
        return applied


def _connected(robot: str) -> tuple[HAL, list[str], Callable[[], int]]:
    """The robot's real HAL connected to its transport: (hal, joint names, commands sent)."""
    desc = RobotDescription.from_yaml(str(_REPO_ROOT / "robots" / robot / "robot.yaml"))
    names = [j.name for j in desc.joints]
    if robot in ("so100_follower", "so101_follower"):
        twin = _RecordingTwin()
        so100 = SO100FollowerHAL(robot=twin, description=desc)
        so100.connect()
        return so100, names, lambda: len(twin.sent)
    hal = build_hal(desc, mode="real", transport=_RIG)
    wire_names = getattr(hal, "ros2_control_joint_names", lambda: names)()
    wire = SimTransport(n_joints=len(names), joint_names=wire_names)
    hal.attach_transport(wire.publish, wire.state)  # type: ignore[attr-defined]  # reason: every HAL here takes a transport
    if robot == "aloha_bimanual":
        hal.attach_torque_stop(SimTorqueSeam(arms=["follower_left", "follower_right"]))  # type: ignore[attr-defined]  # reason: AlohaHAL only
    hal.connect()
    return hal, names, lambda: wire.call_count


def _row(names: list[str], commanded: list[str] | None, **fields: object) -> Action:
    """A full-width row at 0.02 for ``commanded`` joints, zero-padded at the rest (ADR-0102)."""
    owned = set(names if commanded is None else commanded)
    return Action(
        control_mode=ControlMode.JOINT_POSITION,
        horizon=1,
        joint_targets=[[0.02 if n in owned else 0.0 for n in names]],
        joint_names=commanded,
        **fields,
    )


@pytest.mark.parametrize("robot", _ROBOTS)
@pytest.mark.parametrize("name_all", [False, True], ids=["unnamed", "all-named"])
def test_a_whole_row_is_still_sent(robot: str, name_all: bool) -> None:
    """The refusal must not catch the row every policy sends."""
    hal, names, sent = _connected(robot)
    hal.send_action(_row(names, list(names) if name_all else None))
    assert sent() > 0


@pytest.mark.parametrize("robot", _ROBOTS)
def test_a_whole_row_named_in_the_policys_order_is_sent(robot: str) -> None:
    """The columns are in robot order (ADR-0102); the names only say who owns them.

    An OpenArm policy that lists its right arm first aborted on every tick.
    """
    hal, names, sent = _connected(robot)
    half = len(names) // 2
    hal.send_action(_row(names, names[half:] + names[:half]))
    assert sent() > 0


@pytest.mark.parametrize("robot", _ROBOTS)
def test_a_row_naming_only_the_last_joint_is_refused(robot: str) -> None:
    """The gripper ramp's shape: it used to drive every arm joint to 0.0."""
    hal, names, sent = _connected(robot)
    with pytest.raises(ROSConfigError, match="unnamed"):
        hal.send_action(_row(names, [names[-1]]))
    assert sent() == 0


@pytest.mark.parametrize("robot", _ROBOTS)
@pytest.mark.parametrize(
    ("rename", "expected"),
    [
        (lambda n: [*n, n[0]], "twice"),
        (lambda n: [*n, "no_such_joint"], "unknown"),
        (lambda _n: [], "unnamed"),
    ],
    ids=["duplicate", "unknown", "empty"],
)
def test_names_that_do_not_match_the_row_are_refused(
    robot: str, rename: Callable[[list[str]], list[str]], expected: str
) -> None:
    """A name list the row cannot be placed by is refused, never read as a whole row."""
    hal, names, sent = _connected(robot)
    with pytest.raises(ROSConfigError, match=expected):
        hal.send_action(_row(names, rename(names)))
    assert sent() == 0


@pytest.mark.parametrize("robot", _UNGROUPED)
def test_one_slot_of_a_group_is_refused_where_no_group_is_staged(robot: str) -> None:
    """Sending one slot of a tick would apply half of a command the kernel checked whole."""
    hal, names, sent = _connected(robot)
    with pytest.raises(ROSConfigError, match="slot group"):
        hal.send_action(_row(names, list(names), tick_index=1, tick_group_size=2))
    assert sent() == 0
