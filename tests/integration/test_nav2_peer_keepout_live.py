"""Live: Nav2 keeps the base out of a peer robot's arm reach (#768).

Two OpenAMRobots parked 0.80 m apart latched each other's e-stop on the first arm move: the
resting hands hang past the chassis, and nothing told Nav2 about the neighbour's arms. The
scan filter now adds each peer as a circle of its arm reach to the scan Nav2 reads.

Here ``nav2.launch.py`` with the ``openamrobot_v2`` manifest runs the real Nav2 servers
against ``fakes/fake_diff_base.py``, the production ``payload_scan_filter_node`` reads a peer's
pose from the peer's own ROS domain (``fakes/fake_peer_tf.py``), and the zone is the one
``deploy_e2e.launch.py`` derives from the peer's manifest (0.898 m):

- a goal 0.80 m from the peer is not reached, and the base stops outside the zone, also
  after the peer's pose goes stale (the zone stays where the peer was last seen);
- the same goal succeeds once the peer has driven away (the zone clears like any obstacle);
- a base that starts inside a peer's zone can drive out of it;
- the navigation rSkill, gated as the runner gates it (``peer_zone_gate``), refuses a goal
  0.80 m from a peer before Nav2 is asked, and ends a drive whose goal a peer arrives over
  within the stated bound, both with a ``ROSPlanningError`` that names the peer.

Real components (CLAUDE.md §1.11): the repo's launch files, shipped params and manifest, the
installed Nav2 binaries, the production scan filter; the base and the peer are
process-boundary doubles.
"""

from __future__ import annotations

import importlib.util
import json
import math
import os
import re
import shutil
import sys
import time
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from pathlib import Path
from typing import Any

import pytest

from tests.integration.test_nav2_backup_tree_live import _launch, _ros2
from tests.integration.test_nav2_scan_filter_live import (
    _LIVE_ROS,
    _LIVE_ROS_REASON,
    _REPO_ROOT,
    _SCAN_FILTER_NODE,
    _process,
)

pytestmark = pytest.mark.skipif(not _LIVE_ROS, reason=_LIVE_ROS_REASON)

_PKG = _REPO_ROOT / "packages" / "openral_nav2_bringup"
_LAUNCH = _PKG / "launch" / "nav2.launch.py"
_DEPLOY_LAUNCH = _REPO_ROOT / "packages" / "openral_rskill_ros" / "launch" / "deploy_e2e.launch.py"
_PARAMS = _PKG / "config" / "nav2_panda_mobile.yaml"
_AMR = _REPO_ROOT / "robots" / "openamrobot_v2" / "robot.yaml"
_FAKES = Path(__file__).resolve().parent / "fakes"
#: The peer's domain: any but this graph's own.
_PEER_DOMAIN = (int(os.environ.get("ROS_DOMAIN_ID") or 0) + 57) % 100
#: The fake base's scan: walls 3 m out on every bearing, past ``obstacle_max_range`` (2.5 m),
#: so they mark nothing and every beam still clears what it passes through.
_WALL_M = 3.0
#: The OpenAMRobot 2.0's chassis: half-width, and nose from the base origin.
_HALF_WIDTH_M, _NOSE_M = 0.29, 0.415


def _peer_zones() -> tuple[str, float]:
    """The ``peer_zones`` JSON the deploy launch derives for an OpenAMRobot peer, and its radius."""
    for dep in ("launch", "launch_ros", "lifecycle_msgs", "openral_foxglove_bringup"):
        pytest.importorskip(dep, reason=f"{dep} is a module-level import of the launch file")
    from openral_core import ScenePeer

    spec = importlib.util.spec_from_file_location("deploy_e2e_launch_768", _DEPLOY_LAUNCH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["deploy_e2e_launch_768"] = mod
    spec.loader.exec_module(mod)
    zones = mod._peer_keepout_zones(
        [ScenePeer(name="b", robot_id="openamrobot_v2", domain=_PEER_DOMAIN)]
    )
    return zones, float(json.loads(zones)[0]["radius_m"])


def _goal(x: float, y: float, yaw: float, *, timeout_s: float) -> str:
    return _ros2(
        "action",
        "send_goal",
        "/navigate_to_pose",
        "nav2_msgs/action/NavigateToPose",
        f"{{pose: {{header: {{frame_id: map}}, pose: {{position: {{x: {x}, y: {y}}}, "
        f"orientation: {{z: {math.sin(yaw / 2)}, w: {math.cos(yaw / 2)}}}}}}}}}",
        timeout_s=timeout_s,
    )


def _peer(pose_file: Path, log: Path, *, wander_m: float = 0.0) -> Any:
    argv = [sys.executable, str(_FAKES / "fake_peer_tf.py")]
    argv += ["--domain", str(_PEER_DOMAIN), "--pose-file", str(pose_file)]
    argv += ["--wander-m", str(wander_m)]
    return _process(argv, log)


@contextmanager
def _rig(tmp_path: Path, zones: str, peer_xy: tuple[float, float]) -> Iterator[dict[str, Path]]:
    """Nav2, the fake base, the scan filter with ``zones``; the peer is started by the test."""
    ros2 = shutil.which("ros2")
    assert ros2 is not None, "ros2 is not on PATH; source the ROS setup first"
    files = {
        "pose": tmp_path / "pose.json",
        "peer_pose": tmp_path / "peer.json",
        "nav2": tmp_path / "nav2.log",
        "filter": tmp_path / "scan_filter.log",
    }
    files["peer_pose"].write_text(json.dumps({"x": peer_xy[0], "y": peer_xy[1]}))
    launch = [sys.executable, ros2, "launch", str(_LAUNCH), "use_sim_time:=false"]
    # The filter runs from the checkout (below), not from an installed package.
    launch += ["payload_scan_filter:=false", f"params_file:={_PARAMS}", f"robot_yaml:={_AMR}"]
    base = [sys.executable, str(_FAKES / "fake_diff_base.py"), "--pose-file", str(files["pose"])]
    base += ["--scan-range", str(_WALL_M), "--raw-scan-only", "--world-frame", "world"]
    base += ["--amr-lidar"]  # the scan frame Isaac's OpenAMRobot has: 0.33 m ahead, yaw pi
    scan_filter = [sys.executable, str(_SCAN_FILTER_NODE), "--ros-args"]
    # Single-quoted: the `-p` value is YAML, and bare JSON would parse as a list, not a string.
    scan_filter += ["-p", f"robot_yaml:={_AMR}", "-p", f"peer_zones:='{zones}'"]
    with ExitStack() as stack:
        stack.enter_context(_process(base, tmp_path / "base.log"))
        stack.enter_context(_process(scan_filter, files["filter"]))
        stack.enter_context(_launch(launch, files["nav2"]))
        deadline = time.monotonic() + 120.0
        while "active [3]" not in _ros2("lifecycle", "get", "--no-daemon", "/bt_navigator"):
            assert time.monotonic() < deadline, files["nav2"].read_text(errors="replace")[-4000:]
            time.sleep(1.0)
        yield files


def _wait_for(log: Path, text: str, timeout_s: float) -> None:
    deadline = time.monotonic() + timeout_s
    while text not in log.read_text(errors="replace"):
        assert time.monotonic() < deadline, f"never logged {text!r}:\n{log.read_text()[-3000:]}"
        time.sleep(0.5)


def _zone_in_scan(timeout_s: float = 30.0) -> None:
    """Wait until the filtered scan carries a return nearer than the fake base's walls."""
    deadline = time.monotonic() + timeout_s
    while True:
        echo = _ros2("topic", "echo", "--once", "--field", "ranges", "/openral/nav2/scan")
        values = [float(v) for v in re.findall(r"\d+\.\d+", echo)]
        if any(0.1 < v < _WALL_M - 0.2 for v in values):
            return
        assert time.monotonic() < deadline, f"the filtered scan never showed a zone:\n{echo[-500:]}"


def test_a_goal_inside_a_peers_zone_is_not_reached_until_the_peer_leaves(tmp_path: Path) -> None:
    """Peer 2.2 m ahead; goal 0.80 m short of it, the spacing that latched both robots (#768)."""
    zones, radius = _peer_zones()
    peer_x, goal_x = 2.2, 1.4
    assert peer_x - goal_x == pytest.approx(0.8) and radius > 0.8

    with _rig(tmp_path, zones, (peer_x, 0.0)) as files:
        with _peer(files["peer_pose"], tmp_path / "peer.log"):
            _zone_in_scan()
        # The peer is off the air from here on: the goal below runs against a zone whose
        # pose is stale, and it must still be there.
        _wait_for(files["filter"], "keeping its keep-out zone where it was last seen", 20.0)
        # Walked up in steps: a zone that gave way to the base's own approach (its radius
        # recomputed from the live distance) let three short goals park it at the peer.
        for step_x in (0.75, 1.1):
            _goal(step_x, 0.0, 0.0, timeout_s=30.0)
        refused = _goal(goal_x, 0.0, 0.0, timeout_s=60.0)
        blocked = json.loads(files["pose"].read_text())

        # The peer comes back 10 m away: its zone follows it, and the scan clears the old one.
        files["peer_pose"].write_text(json.dumps({"x": peer_x + 10.0, "y": 0.0}))
        with _peer(files["peer_pose"], tmp_path / "peer_moved.log"):
            reached = _goal(goal_x, 0.0, 0.0, timeout_s=120.0)
            arrived = json.loads(files["pose"].read_text())
    nav_log = files["nav2"].read_text(errors="replace")

    assert "SUCCEEDED" not in refused, f"{refused}\n{nav_log[-4000:]}"
    # Its nose stayed out of the zone (one 5 cm costmap cell of slack).
    gap = math.hypot(blocked["x"] - peer_x, blocked["y"]) - _NOSE_M
    assert gap >= radius - 0.05, (gap, radius, blocked)
    assert "SUCCEEDED" in reached, f"{reached}\n{nav_log[-4000:]}"
    assert math.hypot(arrived["x"] - goal_x, arrived["y"]) < 0.05, arrived


def test_a_peer_whose_pose_estimate_wanders_does_not_open_its_zone(tmp_path: Path) -> None:
    """The Isaac failure of #854 (q5090, 2026-12-14): the zone gave way to a peer that never moved.

    Robot a stood still, but its SLAM pose wandered by more than 5 cm as robot b drove up, which
    the filter took for "the peer drove up to this base" and let the zone give way: b's log
    read ``zone held at 0.72 m`` then ``0.00 m``, and b parked 0.85 m from a. Here the peer
    stands 2.2 m ahead and reports a pose swinging 10 cm either side; the base walks up in
    three goals and must still stop outside the zone.
    """
    zones, radius = _peer_zones()
    peer_x, goal_x, wander = 2.2, 1.4, 0.1

    with (
        _rig(tmp_path, zones, (peer_x, 0.0)) as files,
        _peer(files["peer_pose"], tmp_path / "peer.log", wander_m=wander),
    ):
        _zone_in_scan()
        for step_x in (0.75, 1.1):
            _goal(step_x, 0.0, 0.0, timeout_s=30.0)
        refused = _goal(goal_x, 0.0, 0.0, timeout_s=60.0)
        blocked = json.loads(files["pose"].read_text())
    nav_log = files["nav2"].read_text(errors="replace")

    assert "SUCCEEDED" not in refused, f"{refused}\n{nav_log[-4000:]}"
    gap = math.hypot(blocked["x"] - peer_x, blocked["y"]) - _NOSE_M
    # The zone rides the reported pose, so the wall itself swings by `wander`.
    assert gap >= radius - wander - 0.05, (gap, radius, blocked)
    assert "zone held at" not in files["filter"].read_text(errors="replace")


def test_a_base_that_starts_inside_a_peers_zone_can_drive_out(tmp_path: Path) -> None:
    """Robots spawned 0.80 m apart: this one is inside the peer's zone and must not be stuck.

    The zone is held just past the chassis, so Nav2 turns the base round and drives it 1 m
    away, to where the peer's arms no longer reach it.
    """
    zones, radius = _peer_zones()
    peer = (0.0, 0.8)  # beside the base, as two robots at neighbouring shelf stops stand
    goal = (0.0, -1.0, -math.pi / 2)

    with _rig(tmp_path, zones, peer) as files, _peer(files["peer_pose"], tmp_path / "peer.log"):
        _zone_in_scan()
        result = _goal(*goal, timeout_s=120.0)
        arrived = json.loads(files["pose"].read_text())
    nav_log = files["nav2"].read_text(errors="replace")

    assert "this base is inside its keep-out zone" in files["filter"].read_text(errors="replace")
    assert "SUCCEEDED" in result, f"{result}\n{nav_log[-4000:]}"
    assert math.hypot(arrived["x"] - goal[0], arrived["y"] - goal[1]) < 0.05, arrived
    assert math.hypot(arrived["x"] - peer[0], arrived["y"] - peer[1]) - _HALF_WIDTH_M > radius


_NAV_RSKILL = _REPO_ROOT / "rskills" / "rskill-nav2-navigate-to-pose" / "rskill.yaml"
_RUNNER_PKG = _REPO_ROOT / "packages" / "openral_rskill_ros"
#: The runner's `peer_zone_blocked_timeout_s`, shortened so the test is; its default is 20 s.
_BLOCKED_TIMEOUT_S = 8.0


@contextmanager
def _drive_like_the_runner(goal_x: float) -> Iterator[tuple[Any, Any]]:
    """``(gate, drive)``: the real navigation rSkill behind the real gate, wired as the runner.

    The runner (``rskill_runner_node``) checks the goal with ``PeerZoneGate.check_goal`` before
    anything moves and hands ``check_progress`` to the wrapped goal's ``stop_check``; this
    does the same on a plain node, with the zones from the scan filter's latched topic.
    ``drive()`` returns the exception the rSkill's step ended with.
    """
    import threading

    import rclpy
    import rclpy.time
    from openral_core import SHARED_SCENE_FRAME, RobotDescription
    from openral_rskill.loader import parse_rskill_manifest
    from openral_rskill.ros_action_rskill import ROSActionRskill
    from rclpy.executors import SingleThreadedExecutor
    from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
    from tf2_ros import Buffer, TransformListener
    from visualization_msgs.msg import MarkerArray

    if str(_RUNNER_PKG) not in sys.path:
        sys.path.insert(0, str(_RUNNER_PKG))
    from openral_rskill_ros.peer_zone_gate import PEER_ZONES_TOPIC, PeerZoneGate, chassis_radii

    description = RobotDescription.from_yaml(str(_AMR))
    context = rclpy.Context()
    rclpy.init(context=context)
    node = rclpy.create_node("peer_zone_gate_live", context=context)
    buffer = Buffer()
    listener = TransformListener(buffer, node, spin_thread=False)
    executor = SingleThreadedExecutor(context=context)
    executor.add_node(node)
    threading.Thread(target=executor.spin, daemon=True).start()

    def lookup(target: str, source: str) -> tuple[float, float, float]:
        tf = buffer.lookup_transform(target, source, rclpy.time.Time()).transform
        q = tf.rotation
        yaw = math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))
        return float(tf.translation.x), float(tf.translation.y), yaw

    inscribed, circumscribed = chassis_radii(
        description.footprint_polygon, description.footprint_radius
    )
    gate = PeerZoneGate(
        scene_frame=SHARED_SCENE_FRAME,
        inscribed_m=inscribed,
        circumscribed_m=circumscribed,
        max_age_s=1.0,
        blocked_timeout_s=_BLOCKED_TIMEOUT_S,
        now_ns=lambda: int(node.get_clock().now().nanoseconds),
        lookup=lookup,
        log=print,
        expected_peers=["b"],
    )
    latched = QoSProfile(
        depth=1, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL
    )
    node.create_subscription(
        MarkerArray, PEER_ZONES_TOPIC, lambda msg: gate.on_zones(msg.markers), latched
    )
    skill = ROSActionRskill(
        manifest=parse_rskill_manifest(_NAV_RSKILL),
        ros_node=node,
        robot_description=description,
        prompt="drive",
        prompt_metadata_json="",
        goal_params_json=json.dumps(
            {"pose": {"header": {"frame_id": "map"}, "pose": {"position": {"x": goal_x}}}}
        ),
    )

    def stop_check() -> str | None:
        gate.check_progress(description.base_frame)
        return None

    def drive() -> Exception:
        skill.stop_check = stop_check
        skill.configure()
        skill.activate()
        try:
            skill.step(None)  # type: ignore[arg-type]  # reason: result-only reads no state
        except Exception as exc:  # reason: the outcome under test, whatever its type
            return exc
        raise AssertionError("a result-only step ends by raising")

    try:
        yield gate, drive
    finally:
        skill.shutdown()
        executor.shutdown()
        del listener
        node.destroy_node()
        context.try_shutdown()


def _zones_known(gate: Any, timeout_s: float = 30.0) -> None:
    deadline = time.monotonic() + timeout_s
    while not gate._zones:
        assert time.monotonic() < deadline, "no peer zone arrived on the scan filter's topic"
        time.sleep(0.2)


def test_the_navigation_rskill_refuses_a_goal_inside_a_peers_zone_up_front(tmp_path: Path) -> None:
    """Goal 0.80 m from the peer: refused with the peer named, and Nav2 is never asked."""
    from openral_core.exceptions import ROSPlanningError

    zones, _radius = _peer_zones()
    peer_x, goal_x = 2.2, 1.4

    with (
        _rig(tmp_path, zones, (peer_x, 0.0)) as files,
        _peer(files["peer_pose"], tmp_path / "peer.log"),
        _drive_like_the_runner(goal_x) as (gate, _drive),
    ):
        _zones_known(gate)
        with pytest.raises(ROSPlanningError) as refusal:
            gate.check_goal("map", goal_x, 0.0)
        time.sleep(2.0)
        pose = json.loads(files["pose"].read_text())
    text = str(refusal.value)
    assert "before Nav2 was asked" in text and "peer robot 'b'" in text
    assert "0.80 m from its base" in text and "zone radius 0.90 m" in text
    assert "Begin navigating" not in files["nav2"].read_text(errors="replace")
    assert math.hypot(pose["x"], pose["y"]) < 0.01, pose


def test_a_peer_arriving_over_the_goal_ends_the_drive_within_the_bound(tmp_path: Path) -> None:
    """The peer is 10 m away when the drive starts and lands 0.80 m past the goal mid-drive.

    Nav2 alone keeps trying (in Isaac: no result in 600 s). The gate ends the drive once the
    base has come no closer for the bound, the rSkill cancels the Nav2 goal, and the error the
    runner would report names the peer.
    """
    from openral_core.exceptions import ROSPlanningError

    zones, radius = _peer_zones()
    peer_x, goal_x = 2.2, 1.4

    with (
        _rig(tmp_path, zones, (peer_x + 10.0, 0.0)) as files,
        _peer(files["peer_pose"], tmp_path / "peer.log"),
        _drive_like_the_runner(goal_x) as (gate, drive),
    ):
        _zones_known(gate)
        gate.check_goal("map", goal_x, 0.0)  # accepted: the peer is far away
        files["peer_pose"].write_text(json.dumps({"x": peer_x, "y": 0.0}))
        started = time.monotonic()
        outcome = drive()
        elapsed = time.monotonic() - started
        stopped = json.loads(files["pose"].read_text())
        time.sleep(2.0)
        later = json.loads(files["pose"].read_text())
    nav_log = files["nav2"].read_text(errors="replace")

    assert isinstance(outcome, ROSPlanningError), f"{outcome!r}\n{nav_log[-3000:]}"
    text = str(outcome)
    assert f"after {_BLOCKED_TIMEOUT_S:.0f} s without coming closer" in text
    assert "peer robot 'b'" in text and "wait for 'b' to leave" in text
    # Bounded: the drive to the zone's edge (about 0.9 m at 0.26 m/s), then the bound.
    assert elapsed < _BLOCKED_TIMEOUT_S + 25.0, elapsed
    # The Nav2 goal was cancelled, the base stands, outside the zone.
    assert "Begin navigating" in nav_log
    assert math.hypot(later["x"] - stopped["x"], later["y"] - stopped["y"]) < 0.01
    assert math.hypot(stopped["x"] - peer_x, stopped["y"]) - _NOSE_M >= radius - 0.05, stopped
