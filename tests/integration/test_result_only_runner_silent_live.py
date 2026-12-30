"""A navigation goal that nobody can end any more is stopped by the deadman within seconds.

Nav2 moves the base by itself and publishes no chunks, so nothing else notices that the runner,
the only one who would cancel the goal, is gone: the deadman waited for the goal's whole time
budget. Nor did anything stop the robot when the runner cancelled the goal and Nav2 refused. The
real runner, deadman and C++ kernel, each in a process of its own, on both RMWs; only the Nav2
server is a stand-in that holds its goal open.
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
    Parameter("base_motion_refusal", value=""),  # as the deploy says: Nav2 may move this base
    Parameter("needs_deadman", value=True)])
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
    # Its report goes only to who is connected: the runner and the test.
    connected = node.create_publisher(Empty, "/deadman_report_has_its_readers",
        QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
    node.create_timer(0.1, lambda: node._failure_pub.get_subscription_count() >= 2
        and connected.publish(Empty()))
    return node
source.DeadmanWatchdogNode = make
raise SystemExit(source.main())
"""

#: The runner's own check, with a deadman that is frozen the moment the runner sees it.
_FROZEN_READER = """
import json, os, signal, subprocess, sys, threading, time, rclpy
from openral_core.exceptions import ROSRuntimeError
from openral_msgs.msg import ResultOnlyGoal
from openral_rskill_ros.compose import compose_so100_runtime
from rclpy.parameter import Parameter
if len(sys.argv) > 1:
    from openral_safety_watchdog.deadman_watchdog_node import DeadmanWatchdogNode
    rclpy.init(); node = DeadmanWatchdogNode()
    node.set_parameters([
        Parameter("arm_status_topic", value="/openral/execute_rskill/_action/status")])
    node.trigger_configure(); node.trigger_activate()
    rclpy.spin(node)
rclpy.init(); runner = compose_so100_runtime(skill_resolver=None).skill_runner_node
runner.set_parameters([
    Parameter("joint_state_staleness_limit_s", value=0.5), Parameter("needs_deadman", value=True)])
runner.trigger_configure()
threading.Thread(target=rclpy.spin, args=(runner,), daemon=True).start()
goal = ResultOnlyGoal(rskill_id="nav", wall_bound_s=60.0)
goal.wall_start = runner.get_clock().now().to_msg()
runner._announce_result_only_goal(goal)
reader = subprocess.Popen([sys.executable, "-c", os.environ["SELF"], "reader"])
def confirmed():
    try:
        runner._require_deadman(goal)
    except ROSRuntimeError:
        return False
    return True
try:
    while not runner._result_only_pub.get_subscription_count():
        assert reader.poll() is None
        time.sleep(0.0002)
    reader.send_signal(signal.SIGSTOP)
    os.waitpid(reader.pid, os.WUNTRACED)  # until all its threads stand still
    frozen = confirmed()
    reader.send_signal(signal.SIGCONT)
    print("FROZEN_RESULT " + json.dumps([frozen, confirmed()]), flush=True)
finally:
    reader.kill(); reader.wait()
os._exit(0)
"""

#: Runs one case and prints what it saw as JSON.
_DRIVER = """
import json, os, signal, subprocess, sys, time, traceback, rclpy
from lifecycle_msgs.srv import ChangeState
from openral_msgs.action import ExecuteRskill
from openral_msgs.msg import FailureTrigger, SafetyStatus
from rclpy.action import ActionClient
from rclpy.executors import MultiThreadedExecutor
from rclpy.qos import DurabilityPolicy, QoSProfile
from std_msgs.msg import Empty
from std_srvs.srv import Trigger
from tests.integration.fakes.action_servers import held_navigate_to_pose_server
runner_code, deadman_code, kernel, happens = json.loads(sys.argv[1])
rclpy.init(); node = rclpy.create_node("openral_runner_silent_driver")
executor = MultiThreadedExecutor(num_threads=4); executor.add_node(node)
latched, operations, driving, heard, connected, seen = [], [], [], [], [], {}
latest = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
node.create_subscription(SafetyStatus, "/openral/safety_status",
    lambda m: latched.append(m.latched), latest)
node.create_subscription(FailureTrigger, "/openral/failure/safety",
    lambda m: operations.append(json.loads(m.evidence_json).get("operation")), 10)
node.create_subscription(Empty, "/kernel_heard_by_runner", heard.append, latest)
node.create_subscription(Empty, "/deadman_report_has_its_readers", connected.append, latest)
nav2 = held_navigate_to_pose_server(
    node, driving, hold_s=300.0, accept_cancel=happens != "refuses the cancel")
reset = node.create_client(Trigger, "/openral/estop_reset")
def reset_robot():
    # The kernel refuses a reset until the stop it confirmed is a moment old.
    assert until(lambda: answer(reset.call_async(Trigger.Request())).success, 20.0)
client = ActionClient(node, ExecuteRskill, "/openral/execute_rskill")
change = node.create_client(ChangeState, "/openral_safety_kernel/change_state")
def until(ready, seconds):  # asks no more once the answer was yes: asking can press or reset
    end = time.monotonic() + seconds
    while not (yes := ready()) and time.monotonic() < end:
        executor.spin_once(timeout_sec=0.05)
    return bool(yes)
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
    # It refuses, too, while the deadman is not connected to it yet and could not notice its end.
    give_up = time.monotonic() + 60.0
    while not driving:
        handle = drive()
        result = handle.get_result_async()
        assert until(lambda: driving or result.done(), 60.0)
        if not driving:
            assert "deadman_absent" in result.result().result.evidence_json, result.result()
            assert time.monotonic() < give_up
    if happens == "goes on":
        until(lambda: False, 8.0)
    elif happens == "ends, then the runner dies":
        nav2.release()
        seen["succeeded"] = answer(result).result.success
        runner.send_signal(signal.SIGKILL)
        until(lambda: False, 8.0)
    elif happens == "refuses the cancel":
        # Here only: the other cases also cover a runner lost before all is connected.
        assert until(lambda: connected, 60.0)
        since = time.monotonic()
        answer(handle.cancel_goal_async())
        until(lambda: latched[-1] and operations, 30.0)
        seen["after_s"] = time.monotonic() - since
        # The runner's goal is over; Nav2's is not.
        seen["ended_as_stopped"] = (answer(result).result.failure_kind
            == ExecuteRskill.Result.FAILURE_SAFETY_ESTOP)
        reset_robot()
        # Released for some ms only, too short to be sure to hear it. A second report says as much:
        # the deadman stops again only after a release.
        seen["stopped_again"] = until(lambda: latched[-1] and len(operations) > 1, 10.0)
        assert "succeeded" not in driving
        nav2.release()
        until(lambda: False, 2.0)
        seen["released_by_the_end"] = not latched[-1]
        reset_robot()
        until(lambda: False, 5.0)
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
def test_a_navigation_goal_that_refuses_its_cancel_keeps_the_robot_stopped(rmw: str) -> None:
    """An operator cancels: no stop was pressed, and Nav2 drives on. Each reset lasts only a moment
    until Nav2 has ended the goal, which itself releases nothing."""
    seen = _run("refuses the cancel", rmw)
    after_s = float(str(seen.pop("after_s")))
    assert seen == {
        "ended_as_stopped": True,
        "stopped_again": True,
        "released_by_the_end": False,
        "stopped": False,  # the reset after the goal's end holds
        "operations": ["cancel_unconfirmed"] * 2,
    }
    assert after_s < 5.0


@pytest.mark.parametrize("rmw", ["rmw_cyclonedds_cpp", "rmw_fastrtps_cpp"])
def test_a_navigation_goal_whose_runner_waits_for_it_goes_on(rmw: str) -> None:
    assert _run("goes on", rmw) == {"stopped": False, "operations": []}


@pytest.mark.parametrize("rmw", ["rmw_cyclonedds_cpp", "rmw_fastrtps_cpp"])
def test_a_runner_that_dies_after_its_navigation_goal_stops_nothing(rmw: str) -> None:
    seen = _run("ends, then the runner dies", rmw)
    assert seen == {"succeeded": True, "stopped": False, "operations": []}


@pytest.mark.parametrize("rmw", ["rmw_cyclonedds_cpp", "rmw_fastrtps_cpp"])
def test_a_deadman_that_hangs_as_the_runner_finds_it_confirms_nothing(rmw: str) -> None:
    _skip_without(rmw)
    ran = subprocess.run(
        [sys.executable, "-c", _FROZEN_READER],
        env={**os.environ, "RMW_IMPLEMENTATION": rmw, "SELF": _FROZEN_READER},
        capture_output=True,
        text=True,
        timeout=90,
        check=False,
    )
    said = [line for line in ran.stdout.splitlines() if line.startswith("FROZEN_RESULT ")]
    assert said, ran.stdout + ran.stderr
    assert json.loads(said[0].partition(" ")[2]) == [False, True], "frozen, then running again"
