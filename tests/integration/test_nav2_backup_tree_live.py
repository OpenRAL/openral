"""Live proof that ``nav2.launch.py`` hands bt_navigator a tree it runs (PR #785).

An empty ``default_nav_to_pose_bt_xml`` is taken as the tree's file name: bt_navigator still
activates, then aborts every ``NavigateToPose`` goal with "Behavior tree threw exception: Empty
Tree" (nav2 1.3.14). So each case here brings up the real launch (upstream ``navigation_launch.py``,
every Nav2 server) on a static ``map -> odom -> base`` TF, sends a real goal, and checks that the
goal runs and that the launch named the tree the base should get:

- no ``robot_yaml``: Nav2's stock tree, by its installed path;
- ``openamrobot_v2``: the backup-recovery tree, sized from its footprint (0.095 m).

The base never moves (static TF), so neither run reaches the goal; that is not what is tested.
Real components (CLAUDE.md §1.11): the repo's launch file and shipped params, the real manifest,
the installed Nav2 binaries.
"""

from __future__ import annotations

import contextlib
import os
import shutil
import signal
import subprocess
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import pytest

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


def _ros2(*args: str, timeout_s: float = 20.0) -> str:
    """One ``ros2`` CLI call's output, up to ``timeout_s`` (what it printed by then)."""
    try:
        result = subprocess.run(
            ["ros2", *args], check=False, capture_output=True, timeout=timeout_s
        )
    except subprocess.TimeoutExpired as exc:
        return ((exc.stdout or b"") + (exc.stderr or b"")).decode(errors="replace")
    return (result.stdout + result.stderr).decode(errors="replace")


@contextmanager
def _launch(argv: list[str], log_path: Path) -> Iterator[None]:
    """``ros2 launch`` in its own process group, stopped with Ctrl-C (SIGINT).

    SIGINT, not the shared ``_process``'s SIGTERM: it is how an operator stops a deploy, and it
    runs the launch's own shutdown (which removes its temp files). SIGKILL to the group after.
    """
    with log_path.open("wb") as log:
        proc = subprocess.Popen(argv, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        group = os.getpgid(proc.pid)
        try:
            yield
        finally:
            with contextlib.suppress(ProcessLookupError):
                os.kill(proc.pid, signal.SIGINT)
            try:
                proc.wait(timeout=60)
            finally:
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(group, signal.SIGKILL)
                proc.wait(timeout=10)


def _run_goal(tmp_path: Path, *launch_args: str) -> tuple[str, str, str]:
    """Bring Nav2 up, send one goal; return (tree parameter, goal output, launch log)."""
    ros2 = shutil.which("ros2")
    assert ros2 is not None, "ros2 is not on PATH; source the ROS setup first"
    tf = [
        [
            "ros2",
            "run",
            "tf2_ros",
            "static_transform_publisher",
            "--frame-id",
            parent,
            "--child-frame-id",
            child,
        ]
        for parent, child in (("map", "odom"), ("odom", "base_link"), ("odom", "base_footprint"))
    ]
    launch = [
        sys.executable,
        ros2,
        "launch",
        str(_LAUNCH),
        "use_sim_time:=false",
        "payload_scan_filter:=false",
        f"params_file:={_PARAMS}",
        *launch_args,
    ]
    log = tmp_path / "nav2.log"
    with (
        _process(tf[0], tmp_path / "tf0.log"),
        _process(tf[1], tmp_path / "tf1.log"),
        _process(tf[2], tmp_path / "tf2.log"),
        _launch(launch, log),
    ):
        deadline = time.monotonic() + 120.0
        while "active [3]" not in _ros2("lifecycle", "get", "--no-daemon", "/bt_navigator"):
            assert time.monotonic() < deadline, f"bt_navigator never active:\n{log.read_text()}"
            time.sleep(1.0)
        # A fresh `--no-daemon` CLI process may not have discovered the node yet.
        tree = ""
        while "String value is" not in tree:
            assert time.monotonic() < deadline, f"no tree parameter: {tree}"
            tree = _ros2(
                "param", "get", "--no-daemon", "/bt_navigator", "default_nav_to_pose_bt_xml"
            )
        goal = _ros2(
            "action",
            "send_goal",
            "/navigate_to_pose",
            "nav2_msgs/action/NavigateToPose",
            "{pose: {header: {frame_id: map}, pose: {position: {x: 0.5}, orientation: {w: 1.0}}}}",
            timeout_s=20.0,
        )
    return tree, goal, log.read_text(errors="replace")


def test_without_robot_yaml_nav2_runs_its_stock_tree(tmp_path: Path) -> None:
    tree, goal, log = _run_goal(tmp_path)
    assert "navigate_to_pose_w_replanning_and_recovery.xml" in tree, tree
    assert "Goal accepted" in goal, goal
    assert "Behavior tree threw" not in log
    assert "Nav2's stock navigate_to_pose tree (no robot_yaml)" in log


def test_a_footprint_polygon_gets_the_sized_backup_tree(tmp_path: Path) -> None:
    tree, goal, log = _run_goal(tmp_path, f"robot_yaml:={_AMR}")
    assert "nav2_backup_recovery_" in tree, tree
    assert "Goal accepted" in goal, goal
    assert "Behavior tree threw" not in log
    assert "backup_dist=0.095 m" in log
    path = tree.split("String value is:")[-1].strip()
    assert path.endswith(".xml"), tree
    assert not Path(path).exists(), "the launch's temp tree outlived its shutdown"
