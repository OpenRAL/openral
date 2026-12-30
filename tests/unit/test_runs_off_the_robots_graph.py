"""A test run gets a ROS graph of its own, whatever robot the shell points at (root conftest).

``tests/integration/test_a_stop_test_stays_off_the_robot_live.py`` proves the same on DDS.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

import pytest
from openral_core.ros_graph_scope import RESERVED_DOMAINS, networked_ros_scope

from tests.integration.conftest import domains_to_give
from tests.sim.safety._kernel_subprocess import isolated_domain_id

_REPO = Path(__file__).resolve().parents[2]
_THIS = "tests/unit/test_runs_off_the_robots_graph.py::test_the_environment_of_this_run"
_PICKS = "tests/unit/test_runs_off_the_robots_graph.py::test_no_test_picks_a_domain_of_the_shell"
_READ_ONLY_HIL = "tests/hil/test_detect_jetson_live.py"
#: A shell on a lab computer: the robot's domain, the whole network, and one named robot.
_LAB_SHELL = {
    "ROS_DOMAIN_ID": "215",
    "ROS_AUTOMATIC_DISCOVERY_RANGE": "SUBNET",
    "ROS_STATIC_PEERS": "192.0.2.7",
    "ROS_DISCOVERY_SERVER": "192.0.2.7:11811",
    "ROS_LOCALHOST_ONLY": "0",
    "CYCLONEDDS_URI": "<Discovery><Peers><Peer address='192.0.2.7'/></Peers></Discovery>",
    "FASTRTPS_DEFAULT_PROFILES_FILE": "/etc/robot-peers.xml",
    "FASTDDS_DEFAULT_PROFILES_FILE": "/etc/robot-peers.xml",
    "ZENOH_ROUTER_CONFIG_URI": "/etc/robot-router.json5",
    "RMW_IMPLEMENTATION": "rmw_zenoh_cpp",
    "ROS_SECURITY_ENABLE": "true",
    "ROS_SECURITY_KEYSTORE": "/etc/robot-keystore",
}


def _pytest(*args: str, **shell: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "pytest", "-p", "no:cacheprovider", *args],
        cwd=_REPO,
        env={**os.environ, **_LAB_SHELL, **shell},
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )


def test_the_environment_of_this_run() -> None:
    assert 200 <= int(os.environ["ROS_DOMAIN_ID"]) <= 230
    assert os.environ["ROS_AUTOMATIC_DISCOVERY_RANGE"] == "LOCALHOST"
    assert networked_ros_scope(os.environ) is None
    for name in _LAB_SHELL.keys() - {"ROS_DOMAIN_ID", "ROS_AUTOMATIC_DISCOVERY_RANGE"}:
        # Where there is ROS, the run's own loopback binding is in the two DDS variables.
        assert os.environ.get(name) != _LAB_SHELL[name] or name == "RMW_IMPLEMENTATION"


def test_no_test_picks_a_domain_of_the_shell() -> None:
    """A robot put by hand on a domain that tests use: nor may any robot derive one of those."""
    shell = os.environ["OPENRAL_TEST_SHELL_ROS_DOMAINS"].split()
    picks = {isolated_domain_id(i) for i in range(50)} | {*domains_to_give()}
    assert not picks & {77, *(int(d) for d in shell)}, "77 is the simulator's"
    assert {*range(50, 231)} <= RESERVED_DOMAINS


@pytest.mark.parametrize(
    "robot", [str(50 + os.getpid() % 50), "150", "+150", hex(50 + os.getpid() % 50), "0226", "none"]
)
def test_the_domain_helpers_leave_a_robots_domain(robot: str) -> None:
    run = _pytest(_PICKS, ROS_DOMAIN_ID=robot)
    assert run.returncode == 0, run.stdout + run.stderr


def test_the_cpp_tests_start_ros_on_a_graph_of_their_own() -> None:
    """ctest loads no conftest, so each one has to say it itself, before ``rclcpp::init``."""
    tests = [*_REPO.glob("packages/*/test/*.cpp"), *_REPO.glob("cpp/*/test/*.cpp")]
    shared = [str(f.relative_to(_REPO)) for f in tests if "rclcpp::init(" in f.read_text()]
    assert not shared, f"these run on the shell's ROS graph, maybe a robot's: {shared}"
    assert sum("init_own_graph(" in f.read_text() for f in tests) > 5
    copies = {f.read_text() for f in _REPO.glob("*/*/test/own_graph.hpp")}
    assert len(copies) == 1, "the copies of own_graph.hpp differ"
    listed = re.compile(r'"((?:ROS|CYCLONEDDS|FAST|ZENOH)[A-Z_]+)"')
    pytest_clears = (_REPO / "conftest.py").read_text().split("_SHELL_GRAPH_ENV = (")[1]
    assert set(listed.findall(pytest_clears.split(")")[0])) == {*listed.findall(copies.pop())} - {
        "ROS_AUTOMATIC_DISCOVERY_RANGE"
    }


@pytest.mark.parametrize("robot", ["215", "0xd7"])
def test_a_run_from_a_robots_shell_leaves_its_domain(robot: str) -> None:
    """Also when that domain is one of those that runs use, however the shell spells it."""
    run = _pytest(_THIS, ROS_DOMAIN_ID=robot)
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


@pytest.mark.parametrize("args", [(_THIS,), ("--hil", _READ_ONLY_HIL)])
def test_where_there_is_ros_the_run_is_bound_as_a_robot_is(
    args: tuple[str, ...], tmp_path: Path
) -> None:
    """Also under ``--hil``: a robot is bound, and on Cyclone DDS an unbound test cannot stop it."""
    (tmp_path / "rclpy.py").write_text("")  # what matters is that ROS can be imported
    (tmp_path / "say_binding.py").write_text(
        "import os\ndef pytest_report_header(): return 'URI ' + os.getenv('CYCLONEDDS_URI', '')\n"
    )
    shell = dict.fromkeys(_LAB_SHELL, "")
    path = os.pathsep.join([str(tmp_path), os.environ.get("PYTHONPATH", "")])
    run = _pytest("-p", "say_binding", *args, **shell, PYTHONPATH=path, OPENRAL_TEST_ROS_LIVE="")
    assert "INTERNALERROR" not in run.stdout + run.stderr
    assert re.search(r"^URI .*127\.0\.0\.1", run.stdout, re.MULTILINE), run.stdout + run.stderr


def test_the_hardware_option_takes_a_path_through_a_link(tmp_path: Path) -> None:
    (tmp_path / "repo").symlink_to(_REPO)
    run = _pytest("--hil", "--collect-only", str(tmp_path / "repo" / _READ_ONLY_HIL))
    assert "INTERNALERROR" not in run.stdout + run.stderr
    assert run.returncode in (0, 5), run.stdout + run.stderr


def test_the_hardware_option_refuses_every_other_test() -> None:
    run = _pytest("--hil", _READ_ONLY_HIL, _THIS)
    assert run.returncode == 4, run.stdout + run.stderr
    assert "takes files in tests/hil only" in run.stderr
    assert " passed" not in run.stdout
