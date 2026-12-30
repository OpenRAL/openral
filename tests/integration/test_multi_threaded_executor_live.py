# SPDX-License-Identifier: Apache-2.0
"""The nodes' multi-threaded executor sleeps between messages on both middlewares.

rclpy's own one busy-loops under Fast DDS while a subscription callback is queued. Real
nodes in two processes: a publisher, and a subscriber whose callbacks take 4 ms of CPU.
"""

from __future__ import annotations

import os
import subprocess
import sys

import pytest

from tests.integration._ros_pkg import ros_pkg_available

pytestmark = pytest.mark.skipif(
    not os.getenv("OPENRAL_TEST_ROS_LIVE"),
    reason="live rclpy nodes — set OPENRAL_TEST_ROS_LIVE=1 in a sourced ROS shell.",
)

_TOPICS, _HZ = 4, 30
_PUBLISHER = f"""
import time, rclpy
from std_msgs.msg import String
rclpy.init(); node = rclpy.create_node("executor_talker")
pubs = [node.create_publisher(String, f"/busy_{{i}}", 1) for i in range({_TOPICS})]
while True:
    for pub in pubs: pub.publish(String(data="x" * 1000))
    time.sleep(1 / {_HZ})
"""
_SUBSCRIBER = f"""
import threading, time, rclpy
from openral_observability.rclpy_spin import multi_threaded_executor
from std_msgs.msg import String
rclpy.init(); node = rclpy.create_node("executor_listener")
heard = []
def work(msg):
    start = time.thread_time()
    while time.thread_time() - start < 0.004: pass
    heard.append(msg)
for i in range({_TOPICS}): node.create_subscription(String, f"/busy_{{i}}", work, 1)
executor = multi_threaded_executor(2); executor.add_node(node)
rounds = []; nodes = executor.get_nodes
def counted():  # the executor reads its nodes once per wait
    rounds.append(1); return nodes()
executor.get_nodes = counted
spinning = threading.Thread(target=executor.spin, daemon=True); spinning.start()
deadline = time.monotonic() + 20
while not heard and time.monotonic() < deadline: time.sleep(0.05)
time.sleep(1)
rounds.clear(); heard.clear(); time.sleep(4)
assert spinning.is_alive(), "the executor stopped"
print("RESULT", len(rounds), len(heard), flush=True)
"""


@pytest.mark.parametrize("rmw", ["rmw_cyclonedds_cpp", "rmw_fastrtps_cpp"])
def test_the_executor_waits_while_a_callback_is_queued(rmw: str) -> None:
    pytest.importorskip("rclpy")
    if rmw != "rmw_cyclonedds_cpp" and not ros_pkg_available(rmw):
        pytest.skip(f"{rmw} is not installed")
    env = {**os.environ, "RMW_IMPLEMENTATION": rmw}
    talker = subprocess.Popen([sys.executable, "-c", _PUBLISHER], env=env)
    try:
        run = subprocess.run(
            [sys.executable, "-c", _SUBSCRIBER],
            env=env, capture_output=True, text=True, timeout=60, check=False,
        )  # fmt: skip
    finally:
        talker.kill()
        talker.wait()
    result = [line.split()[1:] for line in run.stdout.splitlines() if line.startswith("RESULT")]
    assert result, run.stderr
    [[rounds, heard]] = [[int(v) for v in r] for r in result]
    assert heard > 0
    # A few waits per callback (message, wake-up, next); rclpy's own takes about 90.
    assert rounds < 10 * heard, f"{rounds} waits for {heard} callbacks"
