# SPDX-License-Identifier: Apache-2.0
"""The safety kernel falls silent while the robot moves: OpenRAL ends the motion itself.

Real kernel, relay and HAL process. The platform (outside OpenRAL) is a second process that
drives on the last twist it got, as a motor board without a timeout of its own does.
"""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import time
from collections.abc import Callable, Iterator
from contextlib import suppress
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(
    os.environ.get("OPENRAL_TEST_ROS_LIVE") != "1",
    reason="live ROS graph: set OPENRAL_TEST_ROS_LIVE=1 and source install/setup.bash",
)
pytest.importorskip("rclpy")
pytest.importorskip("openral_msgs")
pytest.importorskip("nav_msgs.msg")

from ament_index_python.packages import get_packages_with_prefixes  # noqa: E402

from tests.sim.safety._kernel_subprocess import (  # noqa: E402
    start_kernel,
    terminate_kernel,
)

_ROOT = Path(__file__).resolve().parents[2]
_MANIFEST = _ROOT / "robots" / "openamrobot_v2" / "robot.yaml"
_RELAY = _ROOT / "packages/openral_nav2_bringup/openral_nav2_bringup/twist_to_action_relay_node.py"

_HAL = """
import sys
from openral_core import RobotDescription
from openral_hal.lifecycle import make_lifecycle_main
from openral_hal.platform_base import PlatformBaseHAL

manifest = sys.argv[1]
sys.argv = sys.argv[:1]
robot = RobotDescription.from_yaml(manifest)
base = [j for j in robot.joints if j.name in robot.base_joints]
robot = robot.model_copy(update={"joints": base, "end_effectors": []})
make_lifecycle_main(
    "openral_silent_kernel_test",
    lambda: PlatformBaseHAL(
        description=robot, odom_topic="/platform/odom", cmd_vel_topic="/platform/twist"
    ),
)()
"""

# One line per twist: "<monotonic time> <vx>". It also is the platform's navigation at 20 Hz.
_PLATFORM = """
import sys, time
from pathlib import Path
import rclpy
from geometry_msgs.msg import Twist

rclpy.init()
node = rclpy.create_node("platform")
node.create_subscription(
    Twist, "/platform/twist", lambda m: print("twist", time.monotonic(), m.linear.x, flush=True), 10
)
nav = node.create_publisher(Twist, "/platform/nav_twist", 10)

def drive():
    if not Path(sys.argv[1]).exists():
        msg = Twist()
        msg.linear.x = 0.1
        nav.publish(msg)

node.create_timer(0.05, drive)
rclpy.spin(node)
"""


def _until(reached: Callable[[], bool], timeout_s: float) -> bool:
    deadline = time.monotonic() + timeout_s
    while not reached():
        if time.monotonic() > deadline:
            return False
        time.sleep(0.01)
    return True


def _twists(log: Path) -> list[tuple[float, float]]:
    # The log also holds what the middleware warns about, and perhaps half a line at its end.
    lines = [line.split() for line in log.read_text().splitlines(keepends=True) if line[-1] == "\n"]
    return [(float(line[1]), float(line[2])) for line in lines if line[0:1] == ["twist"]]


@pytest.fixture(params=["rmw_cyclonedds_cpp", "rmw_fastrtps_cpp"])
def driving(
    request: pytest.FixtureRequest, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Iterator[tuple[dict[str, subprocess.Popen[bytes]], Path, Path]]:
    """Kernel, relay, HAL and platform, the base moving; yields them, its log and "quiet"."""
    if request.param not in get_packages_with_prefixes():
        pytest.skip(f"{request.param} is not installed")
    monkeypatch.setenv("RMW_IMPLEMENTATION", request.param)
    heard, quiet = tmp_path / "platform.log", tmp_path / "quiet"
    python = sys.executable
    kernel_args = {
        "hal_mode": "sim",  # no stop record: it starts unlatched
        "n_dof": 3,
        "joint_position_min": [-100.0] * 3,
        "joint_position_max": [100.0] * 3,
        "joint_velocity_max": [1.0] * 3,
        "joint_torque_max": [50.0] * 3,
        "max_base_linear_speed_m_s": 0.2,
        "max_base_angular_speed_rad_s": 0.5,
        "deadman_required": False,
    }
    argvs = {
        "platform": [python, "-c", _PLATFORM, str(quiet)],
        "hal": [python, "-c", _HAL, str(_MANIFEST)],
        "relay": [
            python, str(_RELAY), "--ros-args", "-p", f"robot_yaml:={_MANIFEST}",
            "-p", "hal_mode:=real", "-p", "cmd_vel_topic:=/platform/nav_twist",
        ],
    }  # fmt: skip
    name = "openral_silent_kernel"
    kernel = start_kernel(kernel_args, name, log_path=tmp_path / "kernel.log")
    running = {"kernel": kernel}
    try:
        for part, argv in argvs.items():
            with (tmp_path / f"{part}.log").open("wb") as out:
                running[part] = subprocess.Popen(argv, stdout=out, stderr=out)
        _activate("openral_silent_kernel_test")
        _activate(name)
        assert _until(lambda: any(v for _, v in _twists(heard)), 30), "\n".join(
            f"{log.name}: {log.read_text(errors='replace')[-1500:]}"
            for log in tmp_path.glob("*.log")
        )
        time.sleep(1.0)
        yield running, heard, quiet
    finally:
        for part in argvs:
            if part in running:
                running[part].kill()
                running[part].wait()
        with suppress(ProcessLookupError):
            os.killpg(kernel.pid, signal.SIGCONT)
        terminate_kernel(kernel)
        with suppress(ProcessLookupError):  # `ros2 run` can end before the kernel it started
            os.killpg(kernel.pid, signal.SIGKILL)


def _activate(node: str) -> None:
    """As the launch does, in a process of its own: this one has its RMW loaded already."""
    argv = [sys.executable, str(_ROOT / "tools" / "lifecycle_autostart.py"), "--node", f"/{node}"]
    argv += ["--target", "active", "--required"]
    argv += ["--service-timeout-s", "120", "--transition-timeout-s", "60"]
    done = subprocess.run(argv, capture_output=True, text=True, check=False)
    assert done.returncode == 0, done.stdout + done.stderr


@pytest.mark.parametrize("signum", [signal.SIGINT, signal.SIGTERM])
def test_the_base_stops_when_a_signal_ends_the_whole_robot(
    driving: tuple[dict[str, subprocess.Popen[bytes]], Path, Path], signum: signal.Signals
) -> None:
    """Ctrl+C on a deploy: kernel, relay and HAL get it together, while the base moves."""
    running, heard, _ = driving
    os.killpg(running["kernel"].pid, signum)
    for part in ("relay", "hal"):
        running[part].send_signal(signum)
    assert _until(lambda: _twists(heard)[-1][1] == 0, 2), "the base drives on for ever"
    assert _until(lambda: running["hal"].poll() is not None, 10), "the HAL does not end"
    assert _twists(heard)[-1][1] == 0


@pytest.mark.wall_clock  # how soon it stops: the quiet lane, after the shards
@pytest.mark.parametrize("what", ["kernel hangs", "kernel dies", "relay dies", "navigation ends"])
def test_the_base_stops_when_no_checked_twist_comes(
    driving: tuple[dict[str, subprocess.Popen[bytes]], Path, Path], what: str
) -> None:
    running, heard, quiet = driving
    assert not any(v == 0 for _, v in _twists(heard)[1:]), "normal driving was interrupted"
    gone = time.monotonic()
    if what == "kernel hangs":
        os.killpg(running["kernel"].pid, signal.SIGSTOP)
    elif what == "kernel dies":
        os.killpg(running["kernel"].pid, signal.SIGKILL)
    elif what == "relay dies":
        running["relay"].kill()
    else:
        quiet.touch()
    assert _until(lambda: _twists(heard)[-1][1] == 0, 5), "the base drives on for ever"
    stopped = next(t for t, v in _twists(heard) if t > gone and v == 0)
    assert stopped - gone < 1.0
    time.sleep(1.0)
    assert all(v == 0 for t, v in _twists(heard) if t > stopped)
