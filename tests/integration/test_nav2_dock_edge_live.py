"""Live: a dock at the edge of the xy tolerance ends, under the tree's 1 Hz replans (#846).

``nav2.launch.py`` with the ``openamrobot_v2`` manifest runs the real Nav2 servers against
``fakes/fake_diff_base.py`` with ``--pivot-offset-m``: ``base_footprint`` sits ahead of the point
the base turns about, so the in-place turn to the goal heading moves the pose Nav2 sees by a
few centimetres, as on the OpenAMRobot. A base that reached the xy tolerance is carried past it
by its own turn; Nav2's stock checkers then drop "position reached" at the next replan, mid-turn,
and hand the base back to MPPI. ``DockGoalChecker`` lets the turn finish, has a turn that ended
outside the tolerance corrected from closer in, accepts the dock only inside the tolerance, and
bounds what is left.

Real components (CLAUDE.md §1.11): the repo's launch file, shipped params, manifest and goal
checker plugin, and the installed Nav2 binaries; the base is a process-boundary double.
"""

from __future__ import annotations

import json
import math
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import pytest

from tests.integration.test_nav2_backup_tree_live import _launch, _ros2
from tests.integration.test_nav2_scan_filter_live import (
    _LIVE_ROS,
    _LIVE_ROS_REASON,
    _process,
)
from tests.integration.test_nav2_settled_dock_live import (
    _AMR,
    _FAKE_BASE,
    _LAUNCH,
    _PARAMS,
    _goal_yaml,
    _launch_module,
)

pytestmark = pytest.mark.skipif(not _LIVE_ROS, reason=_LIVE_ROS_REASON)

_GOAL = (0.6, 0.0, math.radians(90.0))
#: The 90 deg turn at the goal moves base_footprint by sqrt(2) * this, 1.7 cm: a base that
#: stopped just inside the 3 cm tolerance ends 3 to 4.4 cm out, inside the latch's 5 cm limit.
_PIVOT_OFFSET_M = 0.012
#: DockGoalChecker's log line for a turn that ended outside the tolerance.
_TURN_ENDED_OUTSIDE = "the turn ended outside the tolerance"
#: ...and by 8.5 cm with this one: past the latch's release limit, a dock that cannot hold.
_UNDOCKABLE_PIVOT_OFFSET_M = 0.06
#: DockGoalChecker's failure, as controller_server logs it.
_OVER_BUDGET = "dock final approach over budget"


def _dock(
    tmp_path: Path, pivot_offset_m: float, timeout_s: float
) -> tuple[str, str, dict[str, Any], dict[str, Any]]:
    """Send ``_GOAL`` to a live Nav2 over the fake base.

    Returns:
        What ``ros2 action send_goal`` printed within ``timeout_s``, the Nav2 log, and the base
        pose when that returned and 2 s later.
    """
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
        "--pivot-offset-m",
        str(pivot_offset_m),
    ]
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
            _goal_yaml(*_GOAL),
            timeout_s=timeout_s,
        )
        at_result = json.loads(pose_file.read_text())
        time.sleep(2.0)
        later = json.loads(pose_file.read_text())
    return goal, log.read_text(errors="replace"), at_result, later


def test_a_dock_carried_to_the_edge_of_the_tolerance_by_its_own_turn_ends(tmp_path: Path) -> None:
    """The goal succeeds in bounded time, on a stopped base inside the xy tolerance.

    With Nav2's ``StoppedGoalChecker`` this goal has no result in that time: the controller
    never reaches the goal and never fails (run on this test, 2026-12-14).
    """
    mod = _launch_module()
    xy_tol = mod.DIFF_DOCK_XY_TOLERANCE_M  # type: ignore[attr-defined]  # reason: launch module
    margin = mod.DIFF_DOCK_LATCH_RELEASE_MARGIN_M  # type: ignore[attr-defined]  # reason: launch module
    yaw_tol = mod.DIFF_DOCK_YAW_TOLERANCE_RAD  # type: ignore[attr-defined]  # reason: launch module
    budget_s = mod.DIFF_DOCK_FINAL_APPROACH_BUDGET_S  # type: ignore[attr-defined]  # reason: launch module
    # Worst arrival: stopped at the tolerance, straight behind the goal.
    assert math.hypot(xy_tol + _PIVOT_OFFSET_M, _PIVOT_OFFSET_M) < xy_tol + margin

    # The drive is 0.6 m and one turn; the rest is the final approach, inside its budget.
    goal, nav_log, at_result, later = _dock(tmp_path, _PIVOT_OFFSET_M, 30.0 + budget_s)

    x, y, yaw = _GOAL
    assert "SUCCEEDED" in goal, f"{goal}\n{nav_log[-4000:]}"
    assert _OVER_BUDGET not in nav_log, nav_log[-4000:]
    assert "Failed to make progress" not in nav_log, nav_log[-4000:]
    # Whether the first turn ends outside the tolerance depends on how deep the base coasted in
    # (it did in 5 of 6 runs, 2026-12-14): then it is corrected once, never over and over.
    assert nav_log.count(_TURN_ENDED_OUTSIDE) <= 2, nav_log[-4000:]
    # Accepted inside the tolerance itself (the fake base's map frame is its odom frame).
    for pose in (at_result, later):
        assert math.hypot(pose["x"] - x, pose["y"] - y) <= xy_tol + 1e-4, pose
        yaw_err = abs(math.atan2(math.sin(pose["yaw"] - yaw), math.cos(pose["yaw"] - yaw)))
        assert yaw_err <= yaw_tol, (math.degrees(yaw_err), pose)
    assert abs(later["yaw"] - at_result["yaw"]) < math.radians(0.1)


def test_a_dock_that_cannot_hold_fails_its_follow_path_within_the_budget(tmp_path: Path) -> None:
    """The turn carries the base past the latch's limit every time: FollowPath fails, typed.

    The controller server ends that ``FollowPath`` with FAILED_TO_MAKE_PROGRESS and the tree's
    recovery starts, where before the goal only kept turning. It never reports success.
    """
    mod = _launch_module()
    budget_s = mod.DIFF_DOCK_FINAL_APPROACH_BUDGET_S  # type: ignore[attr-defined]  # reason: launch module
    margin = mod.DIFF_DOCK_LATCH_RELEASE_MARGIN_M  # type: ignore[attr-defined]  # reason: launch module
    xy_tol = mod.DIFF_DOCK_XY_TOLERANCE_M  # type: ignore[attr-defined]  # reason: launch module
    assert math.sqrt(2.0) * _UNDOCKABLE_PIVOT_OFFSET_M > 2 * xy_tol + margin

    goal, nav_log, _, _ = _dock(tmp_path, _UNDOCKABLE_PIVOT_OFFSET_M, 30.0 + budget_s + 10.0)

    assert "SUCCEEDED" not in goal, goal
    assert _OVER_BUDGET in nav_log, nav_log[-4000:]
    # The controller server's own abort of that FollowPath, and the recovery it triggers.
    assert "[follow_path] [ActionServer] Aborting handle." in nav_log, nav_log[-4000:]
