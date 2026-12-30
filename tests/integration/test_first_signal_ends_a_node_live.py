"""A node ends at the first signal, whatever it is doing.

On a signal rclpy wakes a node first and closes its ROS context after that. One that is quick to
wait again finds the context still open, and nothing wakes it any more: 8 of 40 skill runners went
on until a second signal. Here the context closes with nobody woken, which is that case every time.
Real nodes, run by their own ``main`` in a process of their own.
"""

from __future__ import annotations

import os
import subprocess
import sys

import pytest

pytestmark = [
    pytest.mark.skipif(
        not os.getenv("OPENRAL_TEST_ROS_LIVE"),
        reason="live rclpy graph: set OPENRAL_TEST_ROS_LIVE=1 and source install/setup.bash first",
    ),
    pytest.mark.usefixtures("ros_domain"),
]

_RUN = """
import threading, time, rclpy
from {module} import main
def close():
    while not rclpy.ok():
        time.sleep(0.01)
    time.sleep(2.0)  # the node is up and waits
    print("CLOSED", flush=True)
    rclpy.get_default_context().handle.shutdown()
threading.Thread(target=close, daemon=True).start()
code = main()
print("ENDED", flush=True)
raise SystemExit(code)
"""


@pytest.mark.parametrize(
    "module",
    [
        "openral_rskill_ros.rskill_runner_node",
        "openral_prompt_router.prompt_router_node",
    ],
)
def test_a_node_nobody_woke_ends_with_its_context(module: str) -> None:
    pytest.importorskip("rclpy")
    pytest.importorskip("openral_msgs.msg")
    node = subprocess.Popen(
        [sys.executable, "-c", _RUN.format(module=module)],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
    )  # fmt: skip
    try:
        said, _ = node.communicate(timeout=40)
    except subprocess.TimeoutExpired:
        node.kill()
        said, _ = node.communicate()
        pytest.fail(f"it goes on waiting\n{said}")
    assert "CLOSED" in said, said
    assert "ENDED" in said, said
    assert node.returncode == 0, said


def test_a_router_whose_context_closes_as_it_sets_up_its_wait_ends_cleanly() -> None:
    pytest.importorskip("rclpy")
    pytest.importorskip("openral_msgs.msg")
    run = """
import rclpy
from openral_prompt_router.prompt_router_node import main
really_ok, asked = rclpy.ok, 0
def ok(**kwargs):
    global asked
    answer = really_ok(**kwargs)
    asked += 1
    if asked == 3:
        rclpy.get_default_context().handle.shutdown()  # just after it said yes
    return answer
rclpy.ok = ok
code = main()
print("ENDED", asked, flush=True)
raise SystemExit(code)
"""
    node = subprocess.run(
        [sys.executable, "-c", run],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=40, check=False,
    )  # fmt: skip
    assert "ENDED" in node.stdout, node.stdout
    assert node.returncode == 0, node.stdout
