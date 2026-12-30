"""A stop goes out when ROS cannot write a log file and the terminal takes no output.

``rcl`` refuses to initialise without a writable log folder, so on a full or read-only disk a
stop source never started, and ``openral jog start`` ended by Ctrl+C sent no stop. Real nodes
through their own ``main()``, in their own processes, with stdout and stderr on ``/dev/full``.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(
    not os.getenv("OPENRAL_TEST_ROS_LIVE"),
    reason="live rclpy graph — set OPENRAL_TEST_ROS_LIVE=1 and source install/setup.bash first.",
)

_RELATCH = """
import os, sys, rclpy
from openral_cli.estop import _relatch
rclpy.init(); node = rclpy.create_node("openral_cli_jog")
rclpy.shutdown()  # as Ctrl+C does
os.environ["ROS_LOG_DIR"] = sys.argv[1]
_relatch(node, 3.0, "jog")
"""
#: No robot is found on this domain, so it reports "not confirmed" to a full terminal.
_ESTOP = """
import sys
from openral_cli.main import app
app(["estop"])
"""
#: A vendor driver whose device went away: "state unknown", which logs before it stops.
_PENDANT = """
import sys
from openral_safety_watchdog import hardware_estop_node as pendant
def gone(): raise OSError("device gone")
class Pendant(pendant.HardwareEstopNode):
    def __init__(self):
        Base.__init__(self); self.read_pressed_hook = gone
Base, pendant.HardwareEstopNode = pendant.HardwareEstopNode, Pendant
sys.exit(pendant.main())
"""
_MAIN = "import sys; from {module} import main; sys.exit(main())"
_WATCHDOG = "openral_safety_watchdog."
#: name -> (code, node to bring up, its parameters, what makes it stop)
_SOURCES: dict[str, tuple[str, str, dict[str, str], str]] = {
    "jog start, interrupted": (_RELATCH, "", {}, ""),
    "openral estop": (_ESTOP, "", {}, ""),
    "deadman watchdog": (
        _MAIN.format(module=_WATCHDOG + "deadman_watchdog_node"),
        "openral_deadman_watchdog",
        {"arm_status_topic": "/goal_status", "first_chunk_deadline_s": "0.2"},
        "goal",
    ),
    "hardware pendant": (
        _PENDANT,
        "openral_hardware_estop",
        {"device": "/dev/null"},
        "",
    ),
    "human e-stop forwarder": (
        _MAIN.format(module="openral_human_estop.forwarder_node"),
        "openral_human_estop_forwarder",
        {},
        "press",
    ),
}


@pytest.mark.parametrize("source", sorted(_SOURCES))
def test_a_stop_goes_out_without_a_log_folder_or_a_terminal(source: str, tmp_path: Path) -> None:
    rclpy = pytest.importorskip("rclpy")
    from action_msgs.msg import GoalStatus, GoalStatusArray
    from lifecycle_msgs.srv import ChangeState
    from rclpy.qos import DurabilityPolicy, QoSProfile
    from std_msgs.msg import Empty

    code, name, params, trigger = _SOURCES[source]
    (tmp_path / "blocked").touch()
    folder = str(tmp_path / "blocked" / "log")  # below a file: no one, root included, can make it
    env = {**os.environ}
    if code != _RELATCH:  # it blocks the folder itself, once its first node is up
        env["ROS_LOG_DIR"] = folder
    args = [folder]
    if params:
        args = ["--ros-args", *(a for k, v in params.items() for a in ("-p", f"{k}:={v}"))]
    rclpy.init()
    node = rclpy.create_node("stop_without_log_listener")
    stops: list[object] = []
    node.create_subscription(Empty, "/openral/estop", stops.append, 10)
    goal = node.create_publisher(
        GoalStatusArray, "/goal_status",
        QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL),
    )  # fmt: skip
    press = node.create_publisher(Empty, "/openral/human_estop", 10)

    def tick() -> None:
        if trigger == "goal":
            goal.publish(GoalStatusArray(status_list=[GoalStatus(status=2)]))
        elif trigger == "press":
            press.publish(Empty())

    node.create_timer(0.2, tick)
    with open("/dev/full", "w") as full:
        child = subprocess.Popen(
            [sys.executable, "-c", code, *args], env=env, stdout=full, stderr=full
        )
    try:
        if name:
            change = node.create_client(ChangeState, f"/{name}/change_state")
            assert change.wait_for_service(timeout_sec=20.0), f"never started: {child.poll()}"
            for transition in (1, 3):  # configure, activate
                request = ChangeState.Request()
                request.transition.id = transition
                future = change.call_async(request)
                rclpy.spin_until_future_complete(node, future, timeout_sec=10.0)
                assert future.result() is not None and future.result().success
        for _ in range(150):
            if stops:
                break
            rclpy.spin_once(node, timeout_sec=0.1)
        assert stops, f"no stop was sent; the process ended with {child.poll()}"
    finally:
        child.kill()
        child.wait()
        node.destroy_node()
        rclpy.shutdown()
