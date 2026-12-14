"""A drive into a peer robot's Nav2 keep-out zone is refused, or ended, with the reason (#768).

The decision is ``openral_rskill_ros.peer_zone_gate``; the runner calls it before a drive and
while Nav2 drives. Checked here on the real OpenAMRobot 2.0 chassis and its real zone radius
(0.898 m, ``deploy_e2e.launch.py::_peer_keepout_zones``): inside, on the edge, outside, a stale
peer, an unknown peer, and the bound on a drive that stops closing on a covered goal. The
reason must reach the reasoner as a planning failure that names the peer.
"""

from __future__ import annotations

import math
import re
from pathlib import Path

import pytest
from openral_core import RobotDescription
from openral_core.exceptions import ROSPlanningError
from openral_rskill_ros.peer_zone_gate import (
    PEER_ZONES_TOPIC,
    PeerZoneFix,
    PeerZoneGate,
    chassis_radii,
    zone_verdicts,
)

_REPO_ROOT = Path(__file__).resolve().parents[3]
_AMR = RobotDescription.from_yaml(str(_REPO_ROOT / "robots/openamrobot_v2/robot.yaml"))
_INSCRIBED, _CIRCUMSCRIBED = chassis_radii(_AMR.footprint_polygon, _AMR.footprint_radius)
_RADIUS = 0.898
_S = 1_000_000_000


class _Rig:
    """A gate on a hand-set clock and base pose; peer ``a`` stands at the scene origin."""

    def __init__(self, *, expected: tuple[str, ...] = ("a",)) -> None:
        self.now_ns = 100 * _S
        self.base = (3.0, 0.0, 0.0)
        self.frames = {"map": (0.0, 0.0, 0.0)}  # map == world here
        self.logged: list[str] = []
        self.gate = PeerZoneGate(
            scene_frame="world",
            inscribed_m=_INSCRIBED,
            circumscribed_m=_CIRCUMSCRIBED,
            max_age_s=1.0,
            blocked_timeout_s=20.0,
            now_ns=lambda: self.now_ns,
            lookup=self._lookup,
            log=self.logged.append,
            expected_peers=expected,
        )

    def _lookup(self, target: str, source: str) -> tuple[float, float, float]:
        assert target == "world"
        if source == "base_footprint":
            return self.base
        return self.frames[source]  # KeyError: an unknown frame, as tf2 raises

    def zones(self, *, x: float = 0.0, age_s: float = 0.1, name: str = "a") -> None:
        stamp = self.now_ns - int(age_s * _S)
        self.gate._zones = [PeerZoneFix(name, x, 0.0, _RADIUS, stamp)]


def test_the_chassis_radii_come_from_the_manifest_outline() -> None:
    assert pytest.approx(0.29) == _INSCRIBED  # the octagon's side edges
    assert pytest.approx(math.hypot(0.415, 0.19)) == _CIRCUMSCRIBED
    assert chassis_radii(None, None) == (0.0, 0.0)


def test_a_goal_inside_a_peers_zone_is_refused_with_the_peer_named() -> None:
    """0.80 m from the peer, the spacing that latched both robots' e-stops in #768."""
    rig = _Rig()
    rig.zones()
    with pytest.raises(ROSPlanningError) as refusal:
        rig.gate.check_goal("map", 0.8, 0.0)
    text = str(refusal.value)
    assert "before Nav2 was asked" in text
    assert "peer robot 'a'" in text and "0.80 m from its base" in text
    assert "zone radius 0.90 m" in text
    assert f"at least {_RADIUS + _CIRCUMSCRIBED:.2f} m from 'a' is accepted" in text
    assert "wait for 'a' to leave" in text


def test_the_edge_and_outside_are_accepted() -> None:
    rig = _Rig()
    rig.zones()
    edge = _RADIUS + _INSCRIBED
    with pytest.raises(ROSPlanningError):
        rig.gate.check_goal("map", edge - 0.01, 0.0)
    for x in (edge, edge + 0.01, 3.0):
        rig.gate.check_goal("map", x, 0.0)  # no heading is ruled out: Nav2 decides
    assert rig.logged == []


def test_a_goal_in_another_frame_is_placed_before_it_is_judged() -> None:
    """A ``map`` 2 m from ``world``, turned a quarter: (0, 1.2) in map is 0.8 m from the peer."""
    rig = _Rig()
    rig.zones()
    rig.frames["map"] = (2.0, 0.0, math.pi / 2)
    with pytest.raises(ROSPlanningError, match=r"0\.80 m from its base"):
        rig.gate.check_goal("map", 0.0, 1.2)
    rig.gate.check_goal("map", 0.0, -1.2)  # the mirror image is 3.2 m away


def test_a_stale_or_unknown_peer_refuses_nothing_and_says_so() -> None:
    rig = _Rig()
    rig.zones(age_s=5.0)
    rig.gate.check_goal("map", 0.8, 0.0)
    assert rig.logged == ["peer keep-out check skipped: peer 'a': its pose is 5.0 s old"]

    rig = _Rig(expected=("a", "c"))
    rig.zones()
    rig.gate.check_goal("map", 3.0, 0.0)
    assert rig.logged == [
        "peer keep-out check skipped: peer 'c': no zone is published for it (its pose is unknown)"
    ]

    rig = _Rig()
    rig.zones()
    rig.gate.check_goal("odom", 0.8, 0.0)  # a frame tf cannot place
    assert len(rig.logged) == 1 and "cannot place the goal's frame 'odom'" in rig.logged[0]

    rig = _Rig()  # zones published in a frame that is not the scene's
    rig.gate.on_zones([_marker("map")])
    rig.gate.check_goal("map", 0.8, 0.0)
    assert any("not the scene frame 'world'" in line for line in rig.logged)


class _Stamp:
    sec, nanosec = 0, 0


class _Marker:
    """The fields of a ``visualization_msgs/Marker`` the gate reads."""

    def __init__(self, frame: str) -> None:
        self.header = type("H", (), {"frame_id": frame, "stamp": _Stamp()})()
        self.ns = "a"
        self.pose = type("P", (), {"position": type("V", (), {"x": 0.0, "y": 0.0})()})()
        self.scale = type("S", (), {"x": 2 * _RADIUS})()


def _marker(frame: str) -> _Marker:
    return _Marker(frame)


def test_markers_become_zones() -> None:
    rig = _Rig()
    rig.gate.on_zones([_marker("world")])
    assert rig.gate._zones == [PeerZoneFix("a", 0.0, 0.0, _RADIUS, 0)]
    with pytest.raises(ROSPlanningError):  # stamp 0: a static peer never goes stale
        rig.gate.check_goal("map", 0.8, 0.0)


def test_a_drive_that_stops_closing_on_a_covered_goal_ends_within_the_bound() -> None:
    """The peer arrives over the goal mid-drive; the base stands; 20 s later the drive ends."""
    rig = _Rig()
    rig.zones(x=10.0)  # far away when the drive is requested
    rig.gate.check_goal("map", 0.8, 0.0)

    def tick(seconds: float, *, peer_x: float) -> None:
        rig.now_ns += int(seconds * _S)
        rig.zones(x=peer_x)
        rig.gate.check_progress("base_footprint")

    tick(1.0, peer_x=10.0)
    rig.base = (2.0, 0.0, 0.0)
    tick(30.0, peer_x=10.0)  # not covered: the bound does not run, however long it stands
    tick(1.0, peer_x=0.0)  # the peer arrives; the base stands 1.2 m short
    tick(19.0, peer_x=0.0)  # inside the bound
    rig.base = (1.9, 0.0, 0.0)  # 10 cm closer: progress, the bound restarts
    tick(1.0, peer_x=0.0)
    rig.base = (1.93, 0.0, 0.0)  # a recovery backs it up: not progress
    tick(19.0, peer_x=0.0)
    with pytest.raises(ROSPlanningError) as ended:
        tick(1.0, peer_x=0.0)
    text = str(ended.value)
    assert "drive ended 1.13 m short, after 20 s without coming closer" in text
    assert "peer robot 'a'" in text and "wait for 'a' to leave" in text

    rig.gate.clear()  # the goal ended: a later wrapped goal is not judged by it
    tick(60.0, peer_x=0.0)


def test_a_goal_the_zone_may_block_by_heading_is_watched_not_refused() -> None:
    """Between the inscribed and circumscribed radius: accepted, then bounded if it stalls."""
    rig = _Rig()
    rig.zones()
    goal_x = _RADIUS + (_INSCRIBED + _CIRCUMSCRIBED) / 2
    rig.gate.check_goal("map", goal_x, 0.0)
    rig.gate.check_progress("base_footprint")
    rig.now_ns += 21 * _S
    rig.zones()
    with pytest.raises(ROSPlanningError, match="without coming closer"):
        rig.gate.check_progress("base_footprint")


def test_a_stale_zone_does_not_end_a_drive() -> None:
    rig = _Rig()
    rig.zones()
    rig.gate.check_goal("map", 1.3, 0.0)
    rig.now_ns += 60 * _S  # the zone is now 60 s old and is never refreshed
    rig.gate.check_progress("base_footprint")
    assert any("its pose is 60.1 s old" in line for line in rig.logged)


def test_zone_verdicts_reports_distance_and_staleness() -> None:
    fresh = PeerZoneFix("a", 0.0, 0.0, 0.9, stamp_ns=10 * _S)
    old = PeerZoneFix("b", 5.0, 0.0, 0.9, stamp_ns=1 * _S)
    ahead = PeerZoneFix("c", 5.0, 0.0, 0.9, stamp_ns=20 * _S)
    blocking, skipped = zone_verdicts(
        (0.8, 0.0), [fresh, old, ahead], reach_m=0.3, now_ns=10 * _S, max_age_ns=_S
    )
    assert [(zone.name, distance) for zone, distance in blocking] == [("a", 0.8)]
    assert len(skipped) == 2 and "'b'" in skipped[0] and "'c'" in skipped[1]


def test_the_reasoner_hears_a_planning_failure_that_names_the_peer() -> None:
    """The runner's result text and kind, as the reasoner renders and reflects on them."""
    from openral_reasoner.context import reflect_on_failure

    rig = _Rig()
    rig.zones()
    with pytest.raises(ROSPlanningError) as refusal:
        rig.gate.check_goal("map", 0.8, 0.0)
    # What `_execute_locked` writes to ExecuteRskill.Result.failure_reason.
    reason = f"{type(refusal.value).__name__}: {refusal.value}"
    assert "peer robot 'a'" in reason
    hint = reflect_on_failure(
        "aborted", reason, timed_out=False, failure_kind="FAILURE_PLANNING_ERROR"
    )
    assert "fix what the reason names" in hint and "choose a different approach" in hint
    # A runner with no typed kind falls back to a substring probe: not read as a time-out.
    assert "timed out" not in reflect_on_failure("aborted", reason)


def test_the_runner_checks_a_nav2_drive_goal_and_no_other_skills() -> None:
    """``RskillRunnerNode._check_drive_goal_against_peers`` on the real manifests.

    The Nav2 rSkill's goal (its default merged with the dispatch's params) is checked; a
    MoveIt goal is not, and it stops the watch on the drive before it.
    """
    pytest.importorskip("rclpy", reason="RskillRunnerNode needs a sourced ROS 2 install")
    from types import SimpleNamespace

    from openral_rskill.loader import parse_rskill_manifest
    from openral_rskill_ros.rskill_runner_node import RskillRunnerNode

    check = RskillRunnerNode._check_drive_goal_against_peers
    nav = parse_rskill_manifest(_REPO_ROOT / "rskills/rskill-nav2-navigate-to-pose/rskill.yaml")
    moveit = parse_rskill_manifest(_REPO_ROOT / "rskills/rskill-moveit/rskill.yaml")
    rig = _Rig()
    rig.zones()
    runner = SimpleNamespace(_peer_zone_gate=rig.gate)

    def params(x: float) -> str:
        return (
            f'{{"pose": {{"header": {{"frame_id": "map"}}, "pose": {{"position": {{"x": {x}}}}}}}}}'
        )

    with pytest.raises(ROSPlanningError, match="peer robot 'a'"):
        check(runner, nav, params(0.8))
    check(runner, nav, params(1.3))  # accepted, and watched
    assert rig.gate._goal is not None
    check(runner, moveit, "")  # an arm goal: not judged, and the drive is no longer watched
    assert rig.gate._goal is None
    check(SimpleNamespace(_peer_zone_gate=None), nav, params(0.8))  # a robot with no base


def test_the_topic_name_matches_the_scan_filters() -> None:
    node = _REPO_ROOT / "packages/openral_nav2_bringup/openral_nav2_bringup"
    source = (node / "payload_scan_filter_node.py").read_text()
    (published,) = re.findall(r'^PEER_ZONES_TOPIC = "([^"]+)"', source, flags=re.MULTILINE)
    assert published == PEER_ZONES_TOPIC
