"""A deadman that a signal or a transition ends while a goal runs stops the robot first.

Nobody would watch the goal any more. With no goal, after the goal, or with the robot already
stopped, it ends as before and sends nothing. The deadman's own ``main``, the real C++ kernel,
every signal that ends a node started by hand, a second one right behind it, both RMWs.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time

import pytest

from tests.integration._ros_pkg import ros_pkg_available
from tests.integration.test_estop_repeats_until_confirmed_live import (
    _MAIN_ENDED,
    _env,
    _kernel_command,
    _killed_after,
    _read_until,
)

pytestmark = [
    pytest.mark.skipif(
        not os.getenv("OPENRAL_TEST_ROS_LIVE"),
        reason="live rclpy graph: set OPENRAL_TEST_ROS_LIVE=1 and source install/setup.bash first",
    ),
    pytest.mark.usefixtures("ros_domain"),  # a graph of its own for each test
]

#: The deadman as a deploy configures it. It prints what it knows whenever that changes: whether
#: its window is open, whether the kernel reported the stop behind which it is latched, and "c" once
#: the kernel confirmed a stop that the deadman sent itself.
_DEADMAN = """
import openral_safety_watchdog.deadman_watchdog_node as source
from rclpy.parameter import Parameter
Node = source.DeadmanWatchdogNode
def make():
    node = Node()
    node.set_parameters([Parameter("arm_status_topic", value="/goal_status"),
                         Parameter("first_chunk_deadline_s", value=60.0)])
    node.trigger_configure(); node.trigger_activate()
    said = []
    def tell():
        knows = f"KNOWS {node._window_open:d}{node._triggered and node._kernel_latched_seen:d}"
        if node._stop is not None and node._stop._sent and not node._stop.pending:
            knows += "c"
        if said != [knows]:
            said[:] = [knows]
            print(knows, flush=True)
    node.create_timer(0.02, tell)
    return node
source.DeadmanWatchdogNode = make
try:
    code = source.main()
finally:
    print("SOURCE MAIN ENDED", flush=True)
raise SystemExit(code)
"""

#: A goal that runs until this process is killed.
_GOAL = """
import rclpy
from action_msgs.msg import GoalStatus, GoalStatusArray
from rclpy.qos import qos_profile_action_status_default
rclpy.init(); node = rclpy.create_node("openral_goal")
goals = node.create_publisher(GoalStatusArray, "/goal_status", qos_profile_action_status_default)
goals.publish(GoalStatusArray(status_list=[GoalStatus(status=GoalStatus.STATUS_EXECUTING)]))
rclpy.spin(node)
"""

#: Drives one case and prints what it saw as JSON.
_DRIVER = """
import json, subprocess, sys, threading, time, rclpy
from action_msgs.msg import GoalStatus, GoalStatusArray
from lifecycle_msgs.srv import ChangeState
from openral_msgs.msg import FailureTrigger, SafetyStatus
from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_action_status_default
from std_msgs.msg import Empty
from std_srvs.srv import Trigger
deadman_code, kernel, goal, ended_by = json.loads(sys.argv[1])
rclpy.init(); node = rclpy.create_node("openral_deadman_end_driver")
statuses, knows, ended, reported, seen = [], [], [], [], {}
node.create_subscription(FailureTrigger, "/openral/failure/safety",
    lambda m: reported.append((m.kind == m.KIND_TIMEOUT, json.loads(m.evidence_json)["operation"])),
    10)
node.create_subscription(SafetyStatus, "/openral/safety_status",
    lambda m: statuses.append((m.latched, m.stop_epoch)),
    QoSProfile(depth=10, durability=DurabilityPolicy.TRANSIENT_LOCAL))
goals = node.create_publisher(
    GoalStatusArray, "/goal_status", qos_profile_action_status_default)
button = node.create_publisher(Empty, "/openral/estop", 10)
change = node.create_client(ChangeState, "/openral_safety_kernel/change_state")
disarm = node.create_client(ChangeState, "/openral_deadman_watchdog/change_state")
reset = node.create_client(Trigger, "/openral/estop_reset")
def until(ready, seconds):  # asks no more once the answer was yes: asking can press or reset
    end = time.monotonic() + seconds
    while not (yes := ready()) and time.monotonic() < end:
        rclpy.spin_once(node, timeout_sec=0.05)
    return bool(yes)
def call(client, request):
    assert client.wait_for_service(20.0)
    future = client.call_async(request)
    rclpy.spin_until_future_complete(node, future, timeout_sec=20.0)
    return future.result()
def goal_is(status):
    goals.publish(GoalStatusArray(status_list=[GoalStatus(status=status)]))
def knows_that(what):
    assert until(lambda: knows and knows[-1] == what, 30.0), (what, knows)
running = subprocess.Popen(kernel, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
deadman = subprocess.Popen([sys.executable, "-c", deadman_code], stdout=subprocess.PIPE, text=True)
def listen():
    for line in deadman.stdout:
        if line.startswith("KNOWS "):
            knows.append(line.split()[1])
        ended.extend(["SOURCE MAIN ENDED"] if "SOURCE MAIN ENDED" in line else [])
threading.Thread(target=listen, daemon=True).start()
try:
    for transition in (1, 3):
        request = ChangeState.Request(); request.transition.id = transition
        assert call(change, request).success
    knows_that("00")
    if goal != "none":
        goal_is(GoalStatus.STATUS_EXECUTING)
        knows_that("10")
    if goal == "ended":
        goal_is(GoalStatus.STATUS_SUCCEEDED)
        knows_that("00")
    if goal == "stopped":
        def told():
            button.publish(Empty())
            return until(lambda: knows[-1] == "11", 0.3)
        assert until(told, 30.0)
        until(lambda: False, 1.5)
    assert statuses
    seen["stopped_before"], counted = statuses[-1]
    if isinstance(ended_by, str):  # a transition first; the process goes on until its Ctrl+C
        request = ChangeState.Request(); request.transition.label = ended_by
        assert call(disarm, request).success
        until(lambda: goal == "running" and knows[-1].endswith("c"), 5.0)
        seen["confirmed_before_the_signal"] = knows[-1].endswith("c")
        ended_by = 2
    asked = time.monotonic()
    deadman.send_signal(ended_by)
    while not ended and time.monotonic() - asked < 30.0:
        rclpy.spin_once(node, timeout_sec=0.05)
    seen["ended"] = bool(ended)
    heard = len(statuses)
    until(lambda: len(statuses) >= heard + 3, 15.0)
    seen["kernel_counted_a_stop"] = statuses[-1][1] > counted
    seen["stopped"] = statuses[-1][0]
    seen["reported"] = [operation for is_timeout, operation in reported if is_timeout]
    if goal == "running":
        seen["reset"] = call(reset, Trigger.Request()).message
        until(lambda: not statuses[-1][0], 10.0)
        epoch = statuses[-1][1]
        until(lambda: False, 2.0)
        seen["reset_holds"] = not any(l for l, e in statuses if e > epoch) and not statuses[-1][0]
finally:
    for child in (deadman, running):
        child.kill(); child.wait()
print("DEADMAN_END_RESULT " + json.dumps(seen), flush=True)
"""


@pytest.mark.parametrize("rmw", ["rmw_cyclonedds_cpp", "rmw_fastrtps_cpp"])
@pytest.mark.parametrize(
    ("goal", "ended_by"),
    [
        ("running", signal.SIGINT),
        ("running", signal.SIGTERM),
        ("running", signal.SIGHUP),
        ("none", signal.SIGINT),
        ("ended", signal.SIGINT),
        ("stopped", signal.SIGINT),
        ("running", "deactivate"),
        ("running", "shutdown"),
        ("none", "deactivate"),
        ("none", "shutdown"),
    ],
    ids=lambda value: value if isinstance(value, str) else value.name,
)
def test_a_deadman_that_leaves_a_running_goal_stops_the_robot(
    goal: str, ended_by: signal.Signals | str, rmw: str
) -> None:
    pytest.importorskip("rclpy")
    pytest.importorskip("openral_msgs.msg")
    # Cyclone is OpenRAL's RMW: its lane fails, never skips, when the RMW is missing.
    if rmw != "rmw_cyclonedds_cpp" and not ros_pkg_available(rmw):
        pytest.skip(f"{rmw} is not installed")
    case = json.dumps([_DEADMAN, _kernel_command(), goal, ended_by])
    done = subprocess.run(
        [sys.executable, "-c", _DRIVER, case],
        env=_env(rmw), capture_output=True, text=True, timeout=240, check=False,
    )  # fmt: skip
    said = [line for line in done.stdout.splitlines() if "DEADMAN_END_RESULT" in line]
    assert said, done.stdout + done.stderr
    left_alone = goal == "running"
    by_transition = isinstance(ended_by, str)
    how = "disarmed" if by_transition else "ended"
    assert json.loads(said[0].partition("DEADMAN_END_RESULT ")[2]) == {
        "stopped_before": goal == "stopped",
        # Its main. Not the exit code: rclpy may raise out of spin() when its context closes.
        "ended": True,
        **({"confirmed_before_the_signal": left_alone} if by_transition else {}),
        "kernel_counted_a_stop": left_alone,
        "stopped": left_alone or goal == "stopped",
        "reported": [f"deadman_{how}_during_goal"] if left_alone else [],
        **({"reset": "estop cleared", "reset_holds": True} if left_alone else {}),
    }, done.stderr
    # Each line only where that stop really goes out.
    by_signal = left_alone and not by_transition
    assert ("safety.deadman_ended_during_goal" in done.stderr) == by_signal
    assert ("safety.deadman_disarmed_during_goal" in done.stderr) == (left_alone and by_transition)
    # The node that sends the last stop: without a goal to protect it is not even made.
    assert ("openral_stop_finisher" in done.stderr) == by_signal


#: Seconds between the two signals; most stops were lost below 1.5 ms (measured).
_GAPS_S = (0.00025, 0.0005, 0.00075, 0.001, 0.00125, 0.0015, 0.002, 0.003)


@pytest.mark.parametrize("rmw", ["rmw_cyclonedds_cpp", "rmw_fastrtps_cpp"])
@pytest.mark.parametrize("second", [signal.SIGINT, signal.SIGTERM], ids=lambda s: s.name)
def test_a_second_signal_right_behind_the_first_does_not_lose_the_goals_stop(
    second: signal.Signals, rmw: str
) -> None:
    """No kernel runs, so a deadman whose stop goes out says at the end that nobody confirmed it."""
    pytest.importorskip("rclpy")
    pytest.importorskip("openral_msgs.msg")
    if rmw != "rmw_cyclonedds_cpp" and not ros_pkg_available(rmw):
        pytest.skip(f"{rmw} is not installed")
    goal = subprocess.Popen(
        [sys.executable, "-c", _GOAL], env=_env(rmw), stdout=subprocess.DEVNULL, text=True
    )
    # A stop topic of its own for each: a deadman that hears a stop need not send one.
    deadmen = [
        subprocess.Popen(
            [sys.executable, "-c", _DEADMAN, "--ros-args", "-r", f"/openral/estop:=/estop_{i}"],
            env=_env(rmw), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
        )
        for i in range(len(_GAPS_S))
    ]  # fmt: skip
    lost = {}
    with _killed_after([goal, *deadmen], 90.0):
        for child in deadmen:
            said = _read_until(child, "KNOWS 10")
            assert "KNOWS 10" in said, said
        for child, gap_s in zip(deadmen, _GAPS_S, strict=True):
            child.send_signal(signal.SIGINT)
            due = time.perf_counter() + gap_s
            while time.perf_counter() < due:  # sleep() is not this exact
                pass
            child.send_signal(second)
        for child, gap_s in zip(deadmen, _GAPS_S, strict=True):
            rest = _read_until(child, _MAIN_ENDED)
            if "safety.stop_abandoned" not in rest:
                lost[gap_s] = (child.poll(), rest[-3000:])
    assert not lost
