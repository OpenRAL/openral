"""The stop adapter in the forwarder's README, as printed there, against the real nodes.

Its first two messages are lost on the way, as when DDS is still connecting the nodes.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

from tests.integration.test_estop_repeats_until_confirmed_live import (
    _env,
    _kernel_command,
    _skip_without,
)

pytestmark = [
    pytest.mark.skipif(
        not os.getenv("OPENRAL_TEST_ROS_LIVE"),
        reason="live rclpy graph: set OPENRAL_TEST_ROS_LIVE=1 and source install/setup.bash first",
    ),
    pytest.mark.usefixtures("ros_domain"),  # a graph of its own for each test
]

_README = Path(__file__).parents[2] / "packages/openral_human_estop/README.md"

#: Presses twice with a reset in between, and prints what it saw as JSON. ``LOST`` messages of
#: each press do not get from the adapter's topic to the forwarder's.
_DRIVER = """
import json, subprocess, sys, time, rclpy
from lifecycle_msgs.srv import ChangeState
from openral_msgs.msg import FailureTrigger, SafetyStatus
from rclpy.qos import DurabilityPolicy, QoSProfile
from std_msgs.msg import Empty
from std_srvs.srv import Trigger
LOST = 2
adapter, forwarder, kernel = json.loads(sys.argv[1])
rclpy.init(); node = rclpy.create_node("openral_adapter_driver")
statuses, reports, sent, presses = [], [], [], []
durable = QoSProfile(depth=10, durability=DurabilityPolicy.TRANSIENT_LOCAL)
node.create_subscription(SafetyStatus, "/openral/safety_status",
    lambda m: statuses.append((m.latched, m.stop_epoch)), durable)
node.create_subscription(FailureTrigger, "/openral/failure/safety",
    lambda m: reports.append(json.loads(m.evidence_json)["kind"])
    if m.kind == FailureTrigger.KIND_HUMAN else None, 50)
onward = node.create_publisher(Empty, "/openral/human_estop", 10)
def lossy(message):
    sent.append(time.monotonic())
    if len(sent) > LOST: onward.publish(message)
node.create_subscription(Empty, "/adapter/human_estop", lossy, 10)
change = node.create_client(ChangeState, "/openral_safety_kernel/change_state")
reset = node.create_client(Trigger, "/openral/estop_reset")
def until(ready, seconds):
    end = time.monotonic() + seconds
    while not ready() and time.monotonic() < end:
        rclpy.spin_once(node, timeout_sec=0.05)
    return bool(ready())
def call(client, request):
    assert client.wait_for_service(20.0)
    future = client.call_async(request)
    rclpy.spin_until_future_complete(node, future, timeout_sec=10.0)
    return future.result()
children = [subprocess.Popen(c, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            for c in (kernel, forwarder)]
try:
    for transition in (1, 3):
        request = ChangeState.Request(); request.transition.id = transition
        assert call(change, request).success
    assert until(lambda: onward.get_subscription_count() and statuses, 30.0)
    for _ in range(2):
        sent.clear(); reports.clear()
        assert not statuses[-1][0]
        child = subprocess.Popen(adapter, stdout=subprocess.PIPE, text=True); children.append(child)
        ended = until(lambda: child.poll() is not None, 40.0)
        latched = until(lambda: statuses[-1][0], 3.0)
        until(lambda: False, 1.5)  # past the time in which a message still repeats that press
        presses.append({"ended": child.poll() if ended else "no", "latched": latched,
            "said": child.stdout.read().splitlines()[-1:] if ended else [],
            "more_than_the_lost": len(sent) > LOST, "reports": reports[:]})
        assert call(reset, Trigger.Request()).message == "estop cleared"
        assert until(lambda: not statuses[-1][0], 10.0)
finally:
    for child in children:
        child.kill(); child.wait()
sys.stdout.write("ADAPTER_RESULT " + json.dumps(presses) + "\\n"); sys.stdout.flush()
"""

_FORWARDER = """
import openral_human_estop.forwarder_node as source
Node = source.HumanEstopForwarderNode
def make():
    node = Node(); node.trigger_configure(); node.trigger_activate()
    return node
source.HumanEstopForwarderNode = make
raise SystemExit(source.main())
"""


@pytest.mark.parametrize("rmw", ["rmw_cyclonedds_cpp", "rmw_fastrtps_cpp"])
def test_the_adapter_in_the_readme_stops_the_robot_though_two_messages_are_lost(rmw: str) -> None:
    _skip_without(rmw)
    (example,) = re.findall(r"^```python\n(.*?)^```$", _README.read_text(), re.M | re.S)
    lossy = ["--ros-args", "-r", "/openral/human_estop:=/adapter/human_estop"]
    case = json.dumps(
        [[sys.executable, "-c", example, *lossy], [sys.executable, "-c", _FORWARDER],
         _kernel_command()]
    )  # fmt: skip
    done = subprocess.run(
        [sys.executable, "-c", _DRIVER, case],
        env=_env(rmw), capture_output=True, text=True, timeout=180, check=False,
    )  # fmt: skip
    said = [line for line in done.stdout.splitlines() if "ADAPTER_RESULT" in line]
    assert said, done.stdout + done.stderr
    press = {
        "ended": 0,
        "latched": True,
        "said": ["The safety kernel has stopped the robot."],
        "more_than_the_lost": True,
        "reports": ["human"],
    }
    assert json.loads(said[0].partition("ADAPTER_RESULT ")[2]) == [press, press], done.stderr


#: The adapter hears one status before its press, then no more: only the kernel's release.
_RELEASED = """
import json, subprocess, sys, time, rclpy
from openral_msgs.msg import EstopCleared, SafetyStatus
from rclpy.qos import DurabilityPolicy, QoSProfile
from std_msgs.msg import Empty
rclpy.init(); node = rclpy.create_node("openral_adapter_release_driver")
durable = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
status = node.create_publisher(SafetyStatus, "/openral/safety_status", durable)
cleared = node.create_publisher(EstopCleared, "/openral/estop_cleared", 10)
presses = []
node.create_subscription(Empty, "/openral/human_estop", presses.append, 10)
adapter = subprocess.Popen(json.loads(sys.argv[1]), stdout=subprocess.DEVNULL)
def until(ready, seconds):
    end = time.monotonic() + seconds
    while not ready() and time.monotonic() < end:
        rclpy.spin_once(node, timeout_sec=0.05)
    return bool(ready())
try:
    status.publish(SafetyStatus(latched=False, stop_epoch=100))
    assert until(lambda: len(presses) >= 3, 30.0)
    until(cleared.get_subscription_count, 5.0)
    until(lambda: False, 1.0)
    cleared.publish(EstopCleared(stop_epoch=100, reason="estop_reset"))  # from before the press
    old = until(lambda: adapter.poll() is not None, 1.5)
    cleared.publish(EstopCleared(stop_epoch=101, reason="estop_reset"))
    new = until(lambda: adapter.poll() is not None, 5.0)
finally:
    adapter.kill(); adapter.wait()
sys.stdout.write("RELEASE_RESULT " + json.dumps([old, new]) + "\\n"); sys.stdout.flush()
"""


@pytest.mark.parametrize("rmw", ["rmw_cyclonedds_cpp", "rmw_fastrtps_cpp"])
def test_the_adapter_in_the_readme_ends_at_a_reset_whose_stop_it_missed(rmw: str) -> None:
    """One more message would undo the reset."""
    _skip_without(rmw)
    (example,) = re.findall(r"^```python\n(.*?)^```$", _README.read_text(), re.M | re.S)
    done = subprocess.run(
        [sys.executable, "-c", _RELEASED, json.dumps([sys.executable, "-c", example])],
        env=_env(rmw), capture_output=True, text=True, timeout=120, check=False,
    )  # fmt: skip
    assert "RELEASE_RESULT [false, true]" in done.stdout, done.stdout + done.stderr
