# SPDX-License-Identifier: Apache-2.0
"""A signal ends the HAL process of a platform base: the platform still gets the zero twist.

The real HAL node ``main`` and the real ``PlatformBaseHAL``, in a process of its own that gets
real signals. The platform (outside OpenRAL) is a second process with a real twist subscriber
that keeps the last twist, as a base without a command timeout does.
"""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path

import pytest

pytest.importorskip("rclpy")
pytest.importorskip("lifecycle_msgs")
pytest.importorskip("nav_msgs")
from ament_index_python.packages import get_packages_with_prefixes  # reason: ROS

pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="POSIX signals to a process")

_MANIFEST = Path(__file__).resolve().parents[2] / "robots" / "openamrobot_v2" / "robot.yaml"
_LAUNCH_SIGKILL_S = 10.0  # after Ctrl-C

_HAL = """
import sys, time
manifest, swallow = sys.argv.pop(1), sys.argv.pop(1) == "swallow"
from openral_core import Action, ControlMode, RobotDescription
from openral_hal.lifecycle import make_lifecycle_main
from openral_hal.platform_base import PlatformBaseHAL

class Driving(PlatformBaseHAL):
    def attach_ros_node(self, node):
        super().attach_ros_node(node)
        if swallow:
            node.create_timer(0.1, self._busy)

    def _busy(self):
        try:
            print("busy", flush=True)
            time.sleep(60)
        except KeyboardInterrupt:
            pass

    def connect(self):
        super().connect()
        while self._pub.get_subscription_count() == 0:
            time.sleep(0.01)
        self.send_action(Action(
            control_mode=ControlMode.BODY_TWIST, horizon=1, body_twist=[(0.2, 0, 0, 0, 0, 0)]
        ))

robot = RobotDescription.from_yaml(manifest)
base = [j for j in robot.joints if j.name in robot.base_joints]
robot = robot.model_copy(update={"joints": base, "end_effectors": []})
make_lifecycle_main(
    "openral_base_exit_test",
    lambda: Driving(description=robot, odom_topic="/exit_odom", cmd_vel_topic="platform/twist"),
)()
"""

_PLATFORM = """
import rclpy
from geometry_msgs.msg import Twist
from lifecycle_msgs.msg import Transition
from lifecycle_msgs.srv import ChangeState

rclpy.init()
node = rclpy.create_node("platform")
node.create_subscription(
    Twist, "/platform/twist", lambda m: print("twist", m.linear.x, flush=True), 10
)
client = node.create_client(ChangeState, "/openral_base_exit_test/change_state")
assert client.wait_for_service(120)
request = ChangeState.Request()
request.transition.id = Transition.TRANSITION_CONFIGURE
done = client.call_async(request)
rclpy.spin_until_future_complete(node, done, timeout_sec=60)
print("configured", done.result().success, flush=True)
rclpy.spin(node)
"""


def _until(reached: Callable[[], bool], timeout_s: float) -> bool:
    deadline = time.monotonic() + timeout_s
    while not reached():
        if time.monotonic() > deadline:
            return False
        time.sleep(0.01)
    return True


@pytest.mark.parametrize("rmw", ["rmw_cyclonedds_cpp", "rmw_fastrtps_cpp"])
@pytest.mark.parametrize("times", [1, 2], ids=["once", "twice"])
@pytest.mark.parametrize("signum", [signal.SIGINT, signal.SIGTERM, signal.SIGHUP])
def test_the_platform_gets_a_zero_twist_when_a_signal_ends_the_hal(
    tmp_path: Path, signum: signal.Signals, times: int, rmw: str, ros_domain: int
) -> None:
    if rmw not in get_packages_with_prefixes():
        pytest.skip(f"{rmw} is not installed")
    _signal_ends_the_hal(tmp_path, [signum] * times, {"RMW_IMPLEMENTATION": rmw})


def test_a_callback_that_swallows_the_interrupt_does_not_keep_the_hal(
    tmp_path: Path, ros_domain: int
) -> None:
    said = _signal_ends_the_hal(tmp_path, [signal.SIGINT], {}, "swallow")
    assert "busy" in said, said


def _signal_ends_the_hal(
    tmp_path: Path, signums: list[signal.Signals], env: dict[str, str], how: str = "-"
) -> str:
    """Drive the base, send ``signums``, and check that its last twist is zero."""
    env = {**os.environ, **env}
    heard, said = tmp_path / "platform.log", tmp_path / "hal.log"
    processes = []
    try:
        for log, argv in ((heard, ["-c", _PLATFORM]), (said, ["-c", _HAL, str(_MANIFEST), how])):
            with log.open("wb") as out:
                processes.append(
                    subprocess.Popen([sys.executable, *argv], stdout=out, stderr=out, env=env)
                )
        hal = processes[1]

        def twists() -> list[str]:
            return [x for x in heard.read_text().splitlines() if x.startswith("twist")]

        assert _until(lambda: "configured True" in heard.read_text(), 120), said.read_text()
        assert _until(lambda: bool(twists()), 5), said.read_text()
        assert twists()[-1] == "twist 0.2"
        if how == "swallow":
            assert _until(lambda: "busy" in said.read_text(), 10), said.read_text()
        asked = time.monotonic()
        for signum in signums:
            hal.send_signal(signum)
            time.sleep(0.1)
        assert _until(lambda: twists()[-1] == "twist 0.0", 2), said.read_text()
        assert _until(lambda: hal.poll() is not None, _LAUNCH_SIGKILL_S), said.read_text()
        assert time.monotonic() - asked < _LAUNCH_SIGKILL_S, said.read_text()
        assert hal.returncode == 0, said.read_text()
        assert twists()[-1] == "twist 0.0", heard.read_text()
        assert len(twists()) > 2, "sent once only"
        assert "stop_not_delivered" not in said.read_text()
        return said.read_text()
    finally:
        for process in processes:
            process.kill()
            process.wait()
