"""An E-STOP sent before the safety kernel can hear it still stops the robot (ADR-0140).

The deadman watchdog, the hardware pendant bridge and the human forwarder each stop while no
kernel runs. The real C++ kernel is started seconds later and must latch, without a second
press. A person's reset after that must hold: no old repeat may undo it. Real nodes in their own
processes, on both RMWs.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from tests.integration._ros_pkg import ros_pkg_available

pytestmark = pytest.mark.skipif(
    not os.getenv("OPENRAL_TEST_ROS_LIVE"),
    reason="live rclpy graph — set OPENRAL_TEST_ROS_LIVE=1 and source install/setup.bash first.",
)

#: A per-PID test domain (50–99 is reserved for tests, `RESERVED_DOMAINS`).
_DOMAIN = str(50 + os.getpid() % 50)

#: Each source, stopping as soon as it is active, with nobody there to hear it.
_SOURCES = {
    "deadman watchdog": """
from openral_safety_watchdog.deadman_watchdog_node import DeadmanWatchdogNode as Node
from rclpy.parameter import Parameter
from action_msgs.msg import GoalStatus, GoalStatusArray
rclpy.init(); node = Node()
# As a deploy runs it: a goal is live and its chunks never come. It ends once the watchdog has
# stopped, or the watchdog would rightly stop again after the reset.
node.set_parameters([Parameter("arm_status_topic", value="/goal_status"),
                     Parameter("first_chunk_deadline_s", value=0.2)])
node.trigger_configure(); node.trigger_activate()
goal = node.create_publisher(GoalStatusArray, "/goal_status", node._arm_sub.qos_profile)
ended = []
def announce():
    if node._triggered:
        ended.append(True)
    live = [] if ended else [GoalStatus(status=GoalStatus.STATUS_EXECUTING)]
    goal.publish(GoalStatusArray(status_list=live))
node.create_timer(0.1, announce)
""",
    "hardware pendant": """
from openral_safety_watchdog.hardware_estop_node import HardwareEstopNode as Node
from rclpy.parameter import Parameter
rclpy.init(); node = Node()
node.read_pressed_hook = lambda: True
node.set_parameters([Parameter("device", value="/dev/null")])
node.trigger_configure(); node.trigger_activate()
""",
    "human e-stop forwarder": """
from openral_human_estop.forwarder_node import HumanEstopForwarderNode as Node
from std_msgs.msg import Empty
rclpy.init(); node = Node()
node.trigger_configure(); node.trigger_activate()
button = node.create_publisher(Empty, "/openral/human_estop", 10)
presses = []
def press():
    if not presses and button.get_subscription_count():
        presses.append(button.publish(Empty()))
node.create_timer(0.05, press)
""",
}

#: Drives one case and prints what it saw as JSON.
_DRIVER = """
import json, subprocess, sys, time, rclpy
from lifecycle_msgs.srv import ChangeState
from openral_msgs.msg import SafetyStatus
from rclpy.qos import DurabilityPolicy, QoSProfile
from std_msgs.msg import Empty
from std_srvs.srv import Trigger
source, kernel = json.loads(sys.argv[1])
rclpy.init(); node = rclpy.create_node("openral_estop_repeat_driver")
stops, statuses, seen = [], [], {}
node.create_subscription(Empty, "/openral/estop", lambda m: stops.append(time.monotonic()), 100)
node.create_subscription(SafetyStatus, "/openral/safety_status",
    lambda m: statuses.append((m.latched, m.stop_epoch)),
    QoSProfile(depth=10, durability=DurabilityPolicy.TRANSIENT_LOCAL))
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
children = [subprocess.Popen(source)]
try:
    seen["alone"] = until(lambda: stops, 20.0)
    until(lambda: False, 2.5)
    children.append(subprocess.Popen(kernel, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL))
    for transition in (1, 3):
        request = ChangeState.Request(); request.transition.id = transition
        assert call(change, request).success
    seen["latched"] = until(lambda: statuses and statuses[-1][0], 15.0)
    until(lambda: False, 2.0)  # the kernel counts a stop it already holds with its 1 Hz status
    settled = len(stops)
    until(lambda: False, 1.5)
    seen["ended"] = len(stops) == settled
    seen["reset"] = call(reset, Trigger.Request()).message
    until(lambda: not statuses[-1][0], 3.0)
    epoch = statuses[-1][1]
    until(lambda: False, 3.0)
    seen["still_reset"] = not any(l for l, e in statuses if e > epoch) and not statuses[-1][0]
finally:
    for child in children:
        child.kill(); child.wait()
print("ESTOP_REPEAT_RESULT " + json.dumps(seen), flush=True)
"""


def _kernel_command() -> list[str]:
    ros2 = shutil.which("ros2")
    if ros2 is None or not ros_pkg_available("openral_safety_kernel"):
        pytest.skip("needs a sourced ROS 2 with a built openral_safety_kernel")
    prefix = subprocess.run(
        [ros2, "pkg", "prefix", "openral_safety_kernel"], capture_output=True, text=True, check=True
    ).stdout.strip()
    limits = {
        "n_dof": "1",
        "joint_position_min": "[-1.0]",
        "joint_position_max": "[1.0]",
        "joint_velocity_max": "[1.0]",
        "joint_torque_max": "[1.0]",
        "workspace_box_min_xyz": "[-1.0,-1.0,-1.0]",
        "workspace_box_max_xyz": "[1.0,1.0,1.0]",
    }
    return [
        str(Path(prefix) / "lib/openral_safety_kernel/safety_kernel_node"),
        "--ros-args",
        *(arg for name, value in limits.items() for arg in ("-p", f"{name}:={value}")),
    ]


@pytest.mark.parametrize("rmw", ["rmw_cyclonedds_cpp", "rmw_fastrtps_cpp"])
@pytest.mark.parametrize("source", sorted(_SOURCES))
def test_a_stop_sent_before_the_kernel_runs_latches_it_and_a_reset_holds(
    source: str, rmw: str
) -> None:
    pytest.importorskip("rclpy")
    pytest.importorskip("openral_msgs.msg")
    # Cyclone is OpenRAL's RMW: its lane fails, never skips, when the RMW is missing.
    if rmw != "rmw_cyclonedds_cpp" and not ros_pkg_available(rmw):
        pytest.skip(f"{rmw} is not installed")
    code = "import rclpy\n" + _SOURCES[source] + "rclpy.spin(node)\n"
    env = {k: v for k, v in os.environ.items() if not k.startswith(("ROS_SECURITY_", "ROS_STATIC"))}
    env.update(
        RMW_IMPLEMENTATION=rmw, ROS_DOMAIN_ID=_DOMAIN, ROS_AUTOMATIC_DISCOVERY_RANGE="LOCALHOST"
    )
    case = json.dumps([[sys.executable, "-c", code], _kernel_command()])
    done = subprocess.run(
        [sys.executable, "-c", _DRIVER, case],
        env=env, capture_output=True, text=True, timeout=120, check=False,
    )  # fmt: skip
    said = [line for line in done.stdout.splitlines() if "ESTOP_REPEAT_RESULT" in line]
    assert said, done.stdout + done.stderr
    assert json.loads(said[0].partition("ESTOP_REPEAT_RESULT ")[2]) == {
        "alone": True,
        "latched": True,
        "ended": True,
        "reset": "estop cleared",
        "still_reset": True,
    }, done.stderr
