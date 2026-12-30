"""One reset frees every node after a stop, however many copies of it the kernel missed.

A stop source repeats ``/openral/estop`` until the kernel confirms it. A HAL and a runner count
every copy; a kernel that is held up, not matched yet or not running misses some, and no reset
then ever covered what the HAL held: the robot stayed stopped until the deploy was restarted.
The HAL and the runner now tell the kernel what they hold (``/openral/stop_held``, ADR-0140).

Real C++ kernel, real HAL lifecycle node, real runner, real stop sources in their own process,
on both RMWs.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys

import pytest
from openral_core.dds_loopback import bind_host_only_graph

from tests.integration._ros_pkg import ros_pkg_available

pytestmark = pytest.mark.skipif(
    not os.getenv("OPENRAL_TEST_ROS_LIVE"),
    reason="live rclpy graph — set OPENRAL_TEST_ROS_LIVE=1 and source install/setup.bash first.",
)

#: Both sources stop when the driver closes their stdin, not after a time: on a busy machine
#: Fast DDS took longer than the 2 s that this once allowed for being found.
_REPEATER = """
import rclpy, select, sys, time
from openral_safety_watchdog.stop_repeater import StopRepeater
rclpy.init(); node = rclpy.create_node("stop_source"); source = StopRepeater(node)
while not select.select([sys.stdin], [], [], 0)[0]: rclpy.spin_once(node, timeout_sec=0.05)
source.stop()
end = time.monotonic() + 20.0
while source.pending and time.monotonic() < end: rclpy.spin_once(node, timeout_sec=0.05)
"""
_JOG_RELATCH = """
import rclpy
from openral_cli.estop import _relatch
rclpy.init(); _relatch(rclpy.create_node("openral_cli_jog"), 3.0, "jog")
"""
_ONE_STOP = """
import rclpy, sys, time
from rclpy.duration import Duration
from std_msgs.msg import Empty
rclpy.init(); node = rclpy.create_node("stop_source")
pub = node.create_publisher(Empty, "/openral/estop", 10)
end = time.monotonic() + 60.0
while pub.get_subscription_count() < 2:
    assert time.monotonic() < end, "the HAL and the runner were not found"
    rclpy.spin_once(node, timeout_sec=0.05)
sys.stdin.read()  # until the HAL and the runner have found this node too: before, a stop is lost
pub.publish(Empty()); assert pub.wait_for_all_acked(Duration(seconds=10))
"""
_SOURCES = {"stalled": _REPEATER, "jog": _JOG_RELATCH, "no_kernel": _ONE_STOP}

_DRIVER = """
import json, os, signal, subprocess, sys, time, uuid
from pathlib import Path
import rclpy
from openral_hal.lifecycle import _FactoryHALLifecycleNode
from openral_msgs.msg import SafetyStatus
from openral_rskill_ros.compose import compose_so100_runtime
from rclpy.executors import SingleThreadedExecutor
from rclpy.parameter import Parameter
from rclpy.qos import DurabilityPolicy, QoSProfile
from std_srvs.srv import Trigger
sys.path[:0] = [os.getcwd(), "packages/openral_hal_node/test"]
from test_lifecycle_estop_while_inactive import _StoppableTwin
from tests.integration.test_startup_prompt_live import _KERNEL_PARAMS
from tests.sim.safety._kernel_subprocess import activate_kernel_node, start_kernel, terminate_kernel

case, source, log = sys.argv[1:]
rclpy.init()
domain = int(os.environ["ROS_DOMAIN_ID"])
helper, lifecycle = rclpy.create_node("driver"), rclpy.create_node("driver_lifecycle")
hal = _FactoryHALLifecycleNode("openral_hal_ur5e", _StoppableTwin)
runner = compose_so100_runtime(skill_resolver=lambda **_: None).skill_runner_node
runner.set_parameters([Parameter("joint_state_staleness_limit_s", value=0.5)])
for node in (hal, runner):
    assert node.trigger_configure().name == "SUCCESS" and node.trigger_activate().name == "SUCCESS"
state = {}
helper.create_subscription(SafetyStatus, "/openral/safety_status",
    lambda m: state.update(latched=m.latched, epoch=m.stop_epoch),
    QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
reset = helper.create_client(Trigger, "/openral/estop_reset")
executor = SingleThreadedExecutor()
for node in (helper, hal, runner): executor.add_node(node)

def until(ready, seconds):
    end = time.monotonic() + seconds
    while not ready() and time.monotonic() < end: executor.spin_once(timeout_sec=0.02)
    return bool(ready())
def pause(seconds): until(lambda: False, seconds)
def kernel_up():
    name = "safety_kernel_" + uuid.uuid4().hex[:8]
    proc = start_kernel(_KERNEL_PARAMS, name, domain, estop_reset_cooldown_s=0.5, log_path=log)
    assert activate_kernel_node(name, lifecycle, service_timeout_s=30.0, transition_timeout_s=30.0)
    return proc

seen, kernel = {}, None
try:
    if case != "no_kernel":
        kernel = kernel_up()
        assert until(lambda: "epoch" in state, 15.0)
        pause(1.0)
    listeners = (hal._estop_sub, runner._estop_sub)
    # The HAL publishes stops too, and so does the kernel. Until both are matched, one of them
    # could pass for the source below.
    own = 1 if case == "no_kernel" else 2
    def heard(count): return all(sub.get_publisher_count() == count for sub in listeners)
    assert until(lambda: heard(own), 60.0), [
        f"{who.node_namespace}{who.node_name}"
        for who in helper.get_publishers_info_by_topic("/openral/estop")]
    stop = subprocess.Popen(
        [sys.executable, "-c", source], stdin=subprocess.PIPE, stderr=subprocess.DEVNULL)
    if case == "stalled":  # the source is found, and stops with the kernel held up
        assert until(lambda: heard(own + 1), 60.0)
        pause(0.5)
        os.killpg(kernel.pid, signal.SIGSTOP)
        stop.stdin.close()
        assert until(lambda: hal._estopped and runner._estop_latched, 60.0)
        pause(4.0)
        os.killpg(kernel.pid, signal.SIGCONT)
    if case == "no_kernel":
        assert until(lambda: heard(own + 1), 60.0)
        stop.stdin.close()
        seen["hal_stopped_alone"] = until(lambda: hal._estopped and runner._estop_latched, 40.0)
    until(lambda: stop.poll() is not None, 30.0)
    if case == "no_kernel":
        kernel = kernel_up()
    seen["latched"] = until(
        lambda: state.get("latched") and hal._estopped and runner._estop_latched, 30.0)
    pause(2.0)
    def one_reset():
        future = reset.call_async(Trigger.Request())
        until(future.done, 5.0)
        return future.result().message
    assert reset.wait_for_service(timeout_sec=10.0)
    seen["reset"] = one_reset()
    pause(2.0)  # and no node latches again
    seen["stopped_after"] = [state["latched"], hal._estopped, runner._estop_latched]
finally:
    if kernel is not None: terminate_kernel(kernel)
# One write: under PYTHONUNBUFFERED=1 print() makes two, and a DDS log line gets between them.
sys.stdout.write("STOP_COUNT_RESULT " + json.dumps(seen) + "\\n"); sys.stdout.flush()
os._exit(0)
"""


@pytest.mark.parametrize("rmw", ["rmw_cyclonedds_cpp", "rmw_fastrtps_cpp"])
@pytest.mark.parametrize("case", sorted(_SOURCES))
def test_one_reset_frees_kernel_hal_and_runner(
    case: str, rmw: str, tmp_path: object, ros_domain: int
) -> None:
    pytest.importorskip("rclpy")
    pytest.importorskip("openral_msgs.msg")
    if not ros_pkg_available("openral_safety_kernel"):
        pytest.skip("needs a built openral_safety_kernel")
    if rmw != "rmw_cyclonedds_cpp" and not ros_pkg_available(rmw):
        pytest.skip(f"{rmw} is not installed")
    env = {k: v for k, v in os.environ.items() if not k.startswith(("ROS_SECURITY_", "ROS_STATIC"))}
    env.update(
        RMW_IMPLEMENTATION=rmw,
    )
    bind_host_only_graph(env)  # as a deploy does
    done = subprocess.run(
        [sys.executable, "-c", _DRIVER, case, _SOURCES[case], f"{tmp_path}/kernel.log"],
        env=env, capture_output=True, text=True, timeout=400, check=False,
    )  # fmt: skip
    said = [line for line in done.stdout.splitlines() if "STOP_COUNT_RESULT" in line]
    assert said, done.stdout[-2000:] + done.stderr[-4000:]
    seen = json.loads(said[0].partition("STOP_COUNT_RESULT ")[2])
    assert seen.pop("hal_stopped_alone", True), done.stderr[-4000:]
    assert seen == {
        "latched": True,
        "reset": "estop cleared",
        "stopped_after": [False, False, False],
    }, done.stderr[-4000:]
