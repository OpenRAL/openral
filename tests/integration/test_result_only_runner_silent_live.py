"""A navigation goal whose runner dies or hangs is stopped by the deadman within seconds.

Nav2 moves the base by itself and publishes no chunks, so nothing else notices that the runner,
the only one who would cancel the goal, is gone: the deadman waited for the goal's whole time
budget. The real runner, deadman and C++ kernel, each in a process of its own, on both RMWs; only
the Nav2 server is a stand-in that holds its goal open.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys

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

#: The runner of a deploy, with the in-tree Nav2 skill.
_RUNNER = """
import rclpy
from openral_core import RSkillManifest
from openral_rskill.loader import intree_repo_root
from openral_rskill.ros_action_rskill import ROSActionRskill
from openral_rskill_ros.compose import compose_so100_runtime
from rclpy.executors import MultiThreadedExecutor
from rclpy.parameter import Parameter
from rclpy.qos import DurabilityPolicy, QoSProfile
from std_msgs.msg import Empty
manifest = RSkillManifest.from_yaml(
    str(intree_repo_root() / "rskills/rskill-nav2-navigate-to-pose/rskill.yaml")
).model_copy(update={"embodiment_tags": ["so100_follower"]})
def nav2(*, goal_params_json="", ros_node=None, **_):
    skill = ROSActionRskill(manifest=manifest, ros_node=ros_node, robot_description=None,
        prompt="", prompt_metadata_json="", goal_params_json=goal_params_json)
    skill.configure(); skill.activate()
    return skill
rclpy.init(); runtime = compose_so100_runtime(skill_resolver=nav2)
runtime.skill_runner_node.set_parameters([
    Parameter("joint_state_staleness_limit_s", value=0.5),
    Parameter("base_motion_refusal", value="")])  # as the deploy says: Nav2 may move this base
executor = MultiThreadedExecutor(num_threads=4)
for node in (runtime.world_state_node, runtime.skill_runner_node):
    executor.add_node(node); node.trigger_configure(); node.trigger_activate()
heard = node.create_publisher(Empty, "/kernel_heard_by_runner",
    QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
node.create_timer(0.1, lambda: node._kernel_alive_monotonic is not None and heard.publish(Empty()))
executor.spin()
"""

_DEADMAN = """
import openral_safety_watchdog.deadman_watchdog_node as source
from rclpy.parameter import Parameter
from rclpy.qos import DurabilityPolicy, QoSProfile
from std_msgs.msg import Empty
Node = source.DeadmanWatchdogNode
def make():
    node = Node()
    node.set_parameters([
        Parameter("arm_status_topic", value="/openral/execute_rskill/_action/status")])
    node.trigger_configure(); node.trigger_activate()
    watches = node.create_publisher(Empty, "/deadman_heard_a_repeat",
        QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
    node.create_timer(0.1, lambda: any(silent_s is not None for _, silent_s
        in node._repeats.values()) and watches.publish(Empty()))
    return node
source.DeadmanWatchdogNode = make
raise SystemExit(source.main())
"""

#: Runs one case and prints what it saw as JSON.
_DRIVER = """
import json, os, signal, subprocess, sys, time, traceback, rclpy
from lifecycle_msgs.srv import ChangeState
from openral_msgs.action import ExecuteRskill
from openral_msgs.msg import FailureTrigger, ResultOnlyGoal, SafetyStatus
from rclpy.action import ActionClient
from rclpy.executors import MultiThreadedExecutor
from rclpy.qos import DurabilityPolicy, QoSProfile
from std_msgs.msg import Empty
from tests.integration.fakes.action_servers import held_navigate_to_pose_server
runner_code, deadman_code, kernel, happens = json.loads(sys.argv[1])
rclpy.init(); node = rclpy.create_node("openral_runner_silent_driver")
executor = MultiThreadedExecutor(num_threads=4); executor.add_node(node)
latched, operations, repeats, driving, heard, watched, seen = [], [], [], [], [], [], {}
latest = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
node.create_subscription(SafetyStatus, "/openral/safety_status",
    lambda m: latched.append(m.latched), latest)
node.create_subscription(FailureTrigger, "/openral/failure/safety",
    lambda m: operations.append(json.loads(m.evidence_json).get("operation")), 10)
node.create_subscription(ResultOnlyGoal, "/openral/result_only_goal", repeats.append, latest)
node.create_subscription(Empty, "/kernel_heard_by_runner", heard.append, latest)
node.create_subscription(Empty, "/deadman_heard_a_repeat", watched.append, latest)
nav2 = held_navigate_to_pose_server(node, driving, hold_s=300.0)
client = ActionClient(node, ExecuteRskill, "/openral/execute_rskill")
change = node.create_client(ChangeState, "/openral_safety_kernel/change_state")
def until(ready, seconds):
    end = time.monotonic() + seconds
    while not ready() and time.monotonic() < end:
        executor.spin_once(timeout_sec=0.05)
    return bool(ready())
def answer(future):
    assert until(future.done, 60.0)
    return future.result()
quiet = dict(stdout=subprocess.DEVNULL)
children = [subprocess.Popen(kernel, stderr=subprocess.DEVNULL, **quiet)]
try:
    assert until(change.service_is_ready, 60.0)
    for transition in (1, 3):
        request = ChangeState.Request(); request.transition.id = transition
        assert answer(change.call_async(request)).success
    children += [subprocess.Popen([sys.executable, "-c", code], **quiet)
                 for code in (deadman_code, runner_code)]
    runner = children[-1]
    assert until(client.server_is_ready, 60.0)
    goal = ExecuteRskill.Goal(prompt="drive", deadline_s=200.0,
        rskill_id="OpenRAL/rskill-nav2-mobile_base-navigate_to_pose",
        goal_params_json=json.dumps({"pose": {"pose": {"position": {"x": 2.0}}}}))
    def drive():
        handle = answer(client.send_goal_async(goal))
        assert handle.accepted
        return handle
    # Until the runner has heard a live kernel it refuses.
    assert until(lambda: latched and not latched[-1] and heard, 60.0), (latched, heard)
    handle = drive()
    # A deadman that is not connected to the runner yet cannot notice its end.
    assert until(lambda: driving and len(repeats) >= 4 and watched, 60.0), (
        driving, len(repeats), watched)
    result = handle.get_result_async()
    if happens == "goes on":
        until(lambda: False, 8.0)
    elif happens == "ends, then the runner dies":
        nav2.release()
        seen["succeeded"] = answer(result).result.success
        runner.send_signal(signal.SIGKILL)
        until(lambda: False, 8.0)
    else:
        runner.send_signal({"dies": signal.SIGKILL, "hangs": signal.SIGSTOP}[happens])
        since = time.monotonic()
        until(lambda: latched[-1] and operations, 30.0)
        seen["after_s"] = time.monotonic() - since
    seen["stopped"], seen["operations"] = latched[-1], operations
finally:
    for child in reversed(children):
        child.kill(); child.wait()
    print("RUNNER_SILENT_RESULT " + json.dumps(seen), flush=True)
    failed = sys.exc_info()[0] is not None
    if failed:
        traceback.print_exc()
    sys.stderr.flush(); os._exit(failed)  # its Nav2 server still holds the goal
"""


def _run(happens: str, rmw: str) -> dict[str, object]:
    _skip_without(rmw)
    pytest.importorskip("nav2_msgs")
    case = json.dumps([_RUNNER, _DEADMAN, _kernel_command(), happens])
    done = subprocess.run(
        [sys.executable, "-c", _DRIVER, case],
        env=_env(rmw), capture_output=True, text=True, timeout=280, check=False,
    )  # fmt: skip
    said = [line for line in done.stdout.splitlines() if "RUNNER_SILENT_RESULT" in line]
    assert said and done.returncode == 0, done.stdout + done.stderr
    seen: dict[str, object] = json.loads(said[0].partition("RUNNER_SILENT_RESULT ")[2])
    return seen


@pytest.mark.parametrize("rmw", ["rmw_cyclonedds_cpp", "rmw_fastrtps_cpp"])
@pytest.mark.parametrize("happens", ["dies", "hangs"])
def test_a_navigation_goal_stops_soon_after_its_runner_dies_or_hangs(
    happens: str, rmw: str
) -> None:
    seen = _run(happens, rmw)
    assert (seen["stopped"], seen["operations"]) == (True, ["result_only_runner_silent"]), seen
    # The last repeat can be 0.5 s old; the rest is this machine's load.
    assert 4.0 < float(str(seen["after_s"])) < 10.0, seen


@pytest.mark.parametrize("rmw", ["rmw_cyclonedds_cpp", "rmw_fastrtps_cpp"])
def test_a_navigation_goal_whose_runner_waits_for_it_goes_on(rmw: str) -> None:
    assert _run("goes on", rmw) == {"stopped": False, "operations": []}


@pytest.mark.parametrize("rmw", ["rmw_cyclonedds_cpp", "rmw_fastrtps_cpp"])
def test_a_runner_that_dies_after_its_navigation_goal_stops_nothing(rmw: str) -> None:
    seen = _run("ends, then the runner dies", rmw)
    assert seen == {"succeeded": True, "stopped": False, "operations": []}
