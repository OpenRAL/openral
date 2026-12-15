"""Live: a differential base that coasts off its goal after the stop is not reported arrived (#788).

``nav2.launch.py`` with the ``openamrobot_v2`` manifest (``base_kinematics: differential``) runs
the real Nav2 servers against ``fakes/fake_diff_base.py``, a base that integrates ``/cmd_vel``
under the OpenAMRobot drive's ramps. On its first stop the fake base coasts 3 deg past where the
command went to zero, as a drive running on after a zero command does. ``NavigateToPose`` must
not succeed on that pose: the settle tree re-checks the goal after the base stood still, the
controller turns it back, and the goal succeeds only with the base stopped inside the dock
tolerance. The tolerance is in Nav2's map frame; the fake base's ``map -> odom`` is the identity
(no SLAM), so its pose is the map-frame pose the checks below hold to it.

Real components (CLAUDE.md §1.11): the repo's launch file, shipped params and manifest, and the
installed Nav2 binaries; the base is a process-boundary double.
"""

from __future__ import annotations

import json
import math
import shutil
import sys
import threading
import time
from pathlib import Path
from typing import Any

import pytest

from tests.integration.test_nav2_backup_tree_live import _launch, _ros2
from tests.integration.test_nav2_scan_filter_live import (
    _LIVE_ROS,
    _LIVE_ROS_REASON,
    _REPO_ROOT,
    _process,
)

pytestmark = pytest.mark.skipif(not _LIVE_ROS, reason=_LIVE_ROS_REASON)

_PKG = _REPO_ROOT / "packages" / "openral_nav2_bringup"
_LAUNCH = _PKG / "launch" / "nav2.launch.py"
_PARAMS = _PKG / "config" / "nav2_panda_mobile.yaml"
_AMR = _REPO_ROOT / "robots" / "openamrobot_v2" / "robot.yaml"
_FAKE_BASE = Path(__file__).resolve().parent / "fakes" / "fake_diff_base.py"
_GOAL = (0.6, 0.0, math.radians(60.0))
_COAST_RAD = math.radians(3.0)
_REPLACED_COAST_DEG = 25.0
#: controller_server's log line for each FollowPath goal it takes.
_FOLLOW_STARTED = "Received a goal, begin computing control effort."


def _launch_module() -> object:
    import importlib.util

    spec = importlib.util.spec_from_file_location("nav2_launch_788", _LAUNCH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.parametrize("coast_stops", [1, 3])
def test_a_base_that_coasts_off_the_goal_is_corrected_before_success(
    tmp_path: Path, coast_stops: int
) -> None:
    """The base coasts off at its first ``coast_stops`` stops; it succeeds only once it stays.

    Three stops: it also coasts after the first two corrections, so a fixed number of
    correct-and-check rounds (#826's two) succeeded on a base still turning (#788 rerun).
    """
    mod = _launch_module()
    xy_tol = mod.DIFF_DOCK_XY_TOLERANCE_M  # type: ignore[attr-defined]  # reason: launch module
    yaw_tol = mod.DIFF_DOCK_YAW_TOLERANCE_RAD  # type: ignore[attr-defined]  # reason: launch module
    assert 3 * yaw_tol < _COAST_RAD  # the coast leaves the tolerance by far

    ros2 = shutil.which("ros2")
    assert ros2 is not None, "ros2 is not on PATH; source the ROS setup first"
    pose_file = tmp_path / "pose.json"
    log = tmp_path / "nav2.log"
    launch = [
        sys.executable,
        ros2,
        "launch",
        str(_LAUNCH),
        "use_sim_time:=false",
        "payload_scan_filter:=false",
        f"params_file:={_PARAMS}",
        f"robot_yaml:={_AMR}",
    ]
    base = [
        sys.executable,
        str(_FAKE_BASE),
        "--pose-file",
        str(pose_file),
        "--coast-rad",
        str(_COAST_RAD),
        "--coast-stops",
        str(coast_stops),
    ]
    x, y, yaw = _GOAL
    with _process(base, tmp_path / "base.log"), _launch(launch, log):
        deadline = time.monotonic() + 120.0
        while "active [3]" not in _ros2("lifecycle", "get", "--no-daemon", "/bt_navigator"):
            assert time.monotonic() < deadline, f"bt_navigator never active:\n{log.read_text()}"
            time.sleep(1.0)
        goal = _ros2(
            "action",
            "send_goal",
            "/navigate_to_pose",
            "nav2_msgs/action/NavigateToPose",
            f"{{pose: {{header: {{frame_id: map}}, pose: {{position: {{x: {x}, y: {y}}}, "
            f"orientation: {{z: {math.sin(yaw / 2)}, w: {math.cos(yaw / 2)}}}}}}}}}",
            timeout_s=120.0,
        )
        at_result = json.loads(pose_file.read_text())
        time.sleep(2.0)
        later = json.loads(pose_file.read_text())
    nav_log = log.read_text(errors="replace")

    assert "SUCCEEDED" in goal, f"{goal}\n{nav_log[-4000:]}"
    assert at_result["coasted"], "the fake base never coasted: the test proved nothing"
    # The controller reached the goal once, the coast took the base off it, the settled
    # re-check drove it back: two acceptances, the success only after the second.
    assert nav_log.count("Reached the goal!") >= 2, nav_log[-4000:]
    for pose in (at_result, later):
        assert math.hypot(pose["x"] - x, pose["y"] - y) <= xy_tol + 0.005, pose
        yaw_err = abs(math.atan2(math.sin(pose["yaw"] - yaw), math.cos(pose["yaw"] - yaw)))
        assert yaw_err <= yaw_tol, (math.degrees(yaw_err), pose)
    # Stopped at success: nothing moved after it.
    assert abs(later["yaw"] - at_result["yaw"]) < math.radians(0.1)


def _goal_yaml(x: float, y: float, yaw: float) -> str:
    return (
        f"{{pose: {{header: {{frame_id: map}}, pose: {{position: {{x: {x}, y: {y}}}, "
        f"orientation: {{z: {math.sin(yaw / 2)}, w: {math.cos(yaw / 2)}}}}}}}}}"
    )


def test_a_goal_that_replaces_this_one_during_a_settle_correction_is_driven_to(
    tmp_path: Path,
) -> None:
    """Review of #826: goal B, sent while a settle check is driving the base back onto goal A,
    ends at B, never SUCCEEDED with the base at A.

    The base coasts off at its first two stops, so the first check drives. B is sent the moment
    the controller takes that check's path (its second ``FollowPath``); the check replans to the
    live goal (B) at the navigation's rate while it follows. A check that only planned once
    would finish its path to A, verify there and report B succeeded at A.
    """
    import rclpy
    from action_msgs.msg import GoalStatus
    from nav2_msgs.action import NavigateToPose
    from rclpy.action import ActionClient
    from rclpy.executors import SingleThreadedExecutor

    mod = _launch_module()
    xy_tol = mod.DIFF_DOCK_XY_TOLERANCE_M  # type: ignore[attr-defined]  # reason: launch module
    yaw_tol = mod.DIFF_DOCK_YAW_TOLERANCE_RAD  # type: ignore[attr-defined]  # reason: launch module
    coast_stops = 2  # the navigation's stop and the first check's
    ros2 = shutil.which("ros2")
    assert ros2 is not None, "ros2 is not on PATH; source the ROS setup first"
    pose_file = tmp_path / "pose.json"
    log = tmp_path / "nav2.log"
    launch = [
        sys.executable,
        ros2,
        "launch",
        str(_LAUNCH),
        "use_sim_time:=false",
        "payload_scan_filter:=false",
        f"params_file:={_PARAMS}",
        f"robot_yaml:={_AMR}",
    ]
    # A long coast: the check's correction outlasts one replan period.
    coast = math.radians(_REPLACED_COAST_DEG)
    base = [
        sys.executable,
        str(_FAKE_BASE),
        "--pose-file",
        str(pose_file),
        "--coast-rad",
        str(coast),
        "--coast-stops",
        str(coast_stops),
    ]
    goal_b = (0.3, 0.0, math.radians(-30.0))

    def goal(x: float, y: float, yaw: float) -> NavigateToPose.Goal:
        g = NavigateToPose.Goal()
        g.pose.header.frame_id = "map"
        g.pose.pose.position.x, g.pose.pose.position.y = x, y
        g.pose.pose.orientation.z, g.pose.pose.orientation.w = math.sin(yaw / 2), math.cos(yaw / 2)
        return g

    def wait(future: Any, timeout_s: float) -> Any:
        deadline = time.monotonic() + timeout_s
        while not future.done():
            assert time.monotonic() < deadline, log.read_text(errors="replace")[-4000:]
            time.sleep(0.02)
        return future.result()

    with _process(base, tmp_path / "base.log"), _launch(launch, log):
        deadline = time.monotonic() + 120.0
        while "active [3]" not in _ros2("lifecycle", "get", "--no-daemon", "/bt_navigator"):
            assert time.monotonic() < deadline, f"bt_navigator never active:\n{log.read_text()}"
            time.sleep(1.0)
        ctx = rclpy.Context()
        rclpy.init(context=ctx)
        node = rclpy.create_node("settle_replaced_goal", context=ctx)
        executor = SingleThreadedExecutor(context=ctx)
        executor.add_node(node)
        spin = threading.Thread(target=executor.spin, daemon=True)
        spin.start()
        try:
            client = ActionClient(node, NavigateToPose, "/navigate_to_pose")
            assert client.wait_for_server(timeout_sec=30.0), "no /navigate_to_pose"
            assert wait(client.send_goal_async(goal(*_GOAL)), 10.0).accepted
            deadline = time.monotonic() + 90.0
            while log.read_text(errors="replace").count(_FOLLOW_STARTED) < 2:
                assert time.monotonic() < deadline, log.read_text(errors="replace")[-4000:]
                time.sleep(0.02)
            replaced = wait(client.send_goal_async(goal(*goal_b)), 10.0)
            assert replaced.accepted
            result = wait(replaced.get_result_async(), 120.0)
            at_result = json.loads(pose_file.read_text())
        finally:
            executor.shutdown()
            node.destroy_node()
            ctx.try_shutdown()
    nav_log = log.read_text(errors="replace")

    assert at_result["coasted"], "the fake base never coasted: the test proved nothing"
    assert result.status == GoalStatus.STATUS_SUCCEEDED, f"{result.status}\n{nav_log[-4000:]}"
    x, y, yaw = goal_b
    assert math.hypot(at_result["x"] - x, at_result["y"] - y) <= xy_tol + 0.005, at_result
    yaw_err = abs(math.atan2(math.sin(at_result["yaw"] - yaw), math.cos(at_result["yaw"] - yaw)))
    assert yaw_err <= yaw_tol, (math.degrees(yaw_err), at_result)
