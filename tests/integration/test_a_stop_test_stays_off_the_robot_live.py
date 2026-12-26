"""Running our tests in a robot's shell neither stops nor commands that robot.

A listener stands in for the robot: it is on the domain that the shell exports, and hears the
topics that stop or move an arm. The deadman watchdog's tests then run from that shell, as a
person would start them. Before the root ``conftest.py`` gave every run its own domain, the
listener heard thousands of their arm commands and every stop.

Gated on ``OPENRAL_TEST_ROS_LIVE=1``, listed in ``scripts/ros_live_tests.sh``.
"""

from __future__ import annotations

import os
import subprocess
import sys
import threading
from collections import Counter
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(
    not os.getenv("OPENRAL_TEST_ROS_LIVE"),
    reason="live rclpy graph — set OPENRAL_TEST_ROS_LIVE=1 and source install/setup.bash first.",
)

_REPO = Path(__file__).resolve().parents[2]
#: Publishes arm commands and e-stops for about 30 s.
#: Not the wall_clock ones: a busy runner can miss their limits.
_STOP_TESTS = (
    "packages/openral_safety_watchdog/test/test_deadman_watchdog.py",
    "-m",
    "not wall_clock",
)
#: Prints every message until its stdin closes, so it cannot outlive this test.
_ROBOT = """
import sys, threading, rclpy
from openral_msgs.msg import ActionChunk
from std_msgs.msg import Empty
rclpy.init(); node = rclpy.create_node("robot")
for topic, kind in (("estop", Empty), ("human_estop", Empty), ("estop_cleared", Empty),
                    ("candidate_action", ActionChunk), ("safe_action", ActionChunk),
                    ("test_end", Empty)):
    node.create_subscription(kind, f"/openral/{topic}", lambda _, t=topic: print(t, flush=True), 10)
threading.Thread(target=rclpy.spin, args=(node,), daemon=True).start()
print("up", flush=True); sys.stdin.read()
"""
_PRESS = """
import time, rclpy
from std_msgs.msg import Empty
rclpy.init(); node = rclpy.create_node("operator")
for topic in ("estop", "test_end"):
    button = node.create_publisher(Empty, f"/openral/{topic}", 10)
    end = time.monotonic() + 20
    while button.get_subscription_count() == 0 and time.monotonic() < end: time.sleep(0.05)
    time.sleep(0.5); button.publish(Empty()); assert button.wait_for_all_acked()
node.destroy_node(); rclpy.shutdown()
"""


def test_a_robot_on_the_shells_domain_hears_nothing_of_our_stop_tests(ros_domain: int) -> None:
    pytest.importorskip("openral_msgs.msg")
    shell = {**os.environ, "ROS_DOMAIN_ID": str(ros_domain)}  # the robot's, exported by hand
    robot = subprocess.Popen(
        [sys.executable, "-c", _ROBOT],
        env=shell,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    )
    limit = threading.Timer(330, robot.kill)  # ends the reads below too
    limit.start()
    try:
        assert robot.stdout is not None
        assert robot.stdout.readline() == "up\n"
        tests = subprocess.run(
            [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", *_STOP_TESTS],
            cwd=_REPO,
            env=shell,
            capture_output=True,
            text=True,
            timeout=240,
            check=False,
        )
        assert tests.returncode == 0, tests.stdout + tests.stderr
        # One stop on the robot's own domain, last: it hears that, so it would have heard ours.
        subprocess.run([sys.executable, "-c", _PRESS], env=shell, timeout=60, check=True)
        heard = []
        for line in robot.stdout:
            heard.append(line.strip())
            if heard[-1] == "test_end":
                break
        assert heard == ["estop", "test_end"], f"the robot heard {Counter(heard)}"
    finally:
        limit.cancel()
        robot.kill()
        robot.wait(timeout=10)
