"""A test run gets a ROS graph of its own, whatever robot the shell points at (root conftest).

``tests/integration/test_a_stop_test_stays_off_the_robot_live.py`` proves the same on DDS.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[2]
_THIS = "tests/unit/test_runs_off_the_robots_graph.py::test_the_environment_of_this_run"
_READ_ONLY_HIL = "tests/hil/test_detect_jetson_live.py"
#: A shell on a lab computer: the robot's domain, the whole network, and one named robot.
_LAB_SHELL = {
    "ROS_DOMAIN_ID": "215",
    "ROS_AUTOMATIC_DISCOVERY_RANGE": "SUBNET",
    "ROS_STATIC_PEERS": "192.0.2.7",
    "ROS_DISCOVERY_SERVER": "192.0.2.7:11811",
    "ROS_LOCALHOST_ONLY": "0",
}


def _pytest(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "pytest", "-p", "no:cacheprovider", *args],
        cwd=_REPO,
        env={**os.environ, **_LAB_SHELL},
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )


def test_the_environment_of_this_run() -> None:
    assert 200 <= int(os.environ["ROS_DOMAIN_ID"]) <= 230
    assert os.environ["ROS_AUTOMATIC_DISCOVERY_RANGE"] == "LOCALHOST"
    for name in ("ROS_STATIC_PEERS", "ROS_DISCOVERY_SERVER", "ROS_LOCALHOST_ONLY"):
        assert name not in os.environ


def test_a_run_from_a_robots_shell_leaves_its_domain() -> None:
    """Also when that domain is one of those that runs use."""
    run = _pytest(_THIS)
    assert run.returncode == 0, run.stdout + run.stderr
    assert "ROS graph: ROS_DOMAIN_ID=" in run.stdout
    assert "ROS_DOMAIN_ID=215," not in run.stdout


def test_two_runs_at_once_never_share_a_domain() -> None:
    """This run is one of the two: it keeps its claim until it ends."""
    run = _pytest(_THIS)
    mine = os.environ["ROS_DOMAIN_ID"]
    assert run.returncode == 0, run.stdout + run.stderr
    assert f"ROS_DOMAIN_ID={mine}," not in run.stdout


def test_the_hardware_tests_keep_the_shells_graph() -> None:
    """A read-only one, so this is safe on a lab host too."""
    run = _pytest("--hil", _READ_ONLY_HIL)
    assert "ROS graph: this shell's own (--hil)" in run.stdout, run.stdout + run.stderr


def test_the_hardware_option_refuses_every_other_test() -> None:
    run = _pytest("--hil", _READ_ONLY_HIL, _THIS)
    assert run.returncode == 4, run.stdout + run.stderr
    assert "takes files in tests/hil only" in run.stderr
    assert " passed" not in run.stdout
