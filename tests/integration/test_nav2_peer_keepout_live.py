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
- a base that starts inside a peer's zone can drive out of it.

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
