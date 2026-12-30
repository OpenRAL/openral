# SPDX-License-Identifier: Apache-2.0
"""``ros2 launch`` hangs and nobody reads a node's output: the Python stop sources go on.

A launch whose terminal is frozen (Ctrl+S, a stalled ssh session) stops reading. After 64 KB
every line a node prints would then block it, also the line that follows its stop. Each node
runs its own ``main`` here, with a full pipe that nobody reads for its output.
"""

from __future__ import annotations

import contextlib
import json
import os
import signal
import socket
import subprocess
import sys
import textwrap
import urllib.request
from pathlib import Path

import pytest

from tests.integration.test_estop_repeats_until_confirmed_live import (
    _DRIVER,
    _SOURCES,
    _env,
    _kernel_command,
    _skip_without,
    _source_command,
)

pytestmark = [
    pytest.mark.skipif(
        not os.getenv("OPENRAL_TEST_ROS_LIVE"),
        reason="live rclpy graph: set OPENRAL_TEST_ROS_LIVE=1 and source install/setup.bash first",
    ),
    pytest.mark.usefixtures("ros_domain"),  # a graph of its own for each test
]

_REPO = Path(__file__).resolve().parents[2]

#: Gives its process a full pipe as output. The process holds the reading end itself.
_FULL_OUTPUT = """
import os, sys
read, write = os.pipe()
os.set_blocking(write, False)
for size in (4096, 1):
    try:
        while True:
            os.write(write, b"x" * size)
    except BlockingIOError:
        pass
os.set_blocking(write, True)
os.set_inheritable(read, True)
os.dup2(write, 1); os.dup2(write, 2)
"""


def _unread(command: list[str]) -> list[str]:
    """The command, started with such an output."""
    run = "os.execv(sys.argv[1], sys.argv[1:])"
    return [sys.executable, "-c", _FULL_OUTPUT + run, *command]


@pytest.mark.parametrize(
    ("rmw", "ended_by"),
    [
        ("rmw_cyclonedds_cpp", None),
        ("rmw_fastrtps_cpp", None),
        ("rmw_cyclonedds_cpp", signal.SIGINT),
    ],
    ids=["cyclone", "fastrtps", "ended-by-a-signal"],
)
@pytest.mark.parametrize("source", sorted(_SOURCES))
def test_a_stop_goes_on_until_the_kernel_has_it(
    source: str, rmw: str, ended_by: signal.Signals | None
) -> None:
    """The kernel starts after the stop: only a source that still repeats it latches the kernel."""
    _skip_without(rmw)
    case = json.dumps([_unread(_source_command(source)), _kernel_command(), ended_by, ""])
    done = subprocess.run(
        [sys.executable, "-c", _DRIVER, case],
        env=_env(rmw), capture_output=True, text=True, timeout=120, check=False,
    )  # fmt: skip
    said = [line for line in done.stdout.splitlines() if "ESTOP_REPEAT_RESULT" in line]
    assert said, done.stdout + done.stderr
    assert json.loads(said[0].partition("ESTOP_REPEAT_RESULT ")[2]) == {
        "alone": True,
        "latched": True,
        "ended": True,
        "reset": "estop cleared",
        "still_reset": True,
        **({"source_ended": True} if ended_by else {}),
    }, done.stderr


#: The stop is sent once here, so whoever listens must have been found before. Also before the
#: fault: with no room for files Fast DDS cannot open its shared memory to a new listener.
_WAIT_FOR_LISTENER = """
import time
def wait_for_listener(topic="/openral/estop"):
    def listeners(): return [one.node_name for one in node.get_subscriptions_info_by_topic(topic)]
    def found(pub): return pub.get_subscription_count() >= len(listeners())
    stops = [pub for pub in node.publishers if pub.topic_name == topic]
    while "openral_stop_listener" not in listeners() or not all(map(found, stops)):
        time.sleep(0.05)
    time.sleep(0.5)
"""

#: Faults that a source stops for and also reports.
_FAULTS = {
    "a pendant that cannot be read": (
        "openral_safety_watchdog.hardware_estop_node",
        "HardwareEstopNode",
        """
from rclpy.parameter import Parameter
def unplugged(): raise OSError("unplugged")
node.read_pressed_hook = unplugged
node.set_parameters([Parameter("device", value="/dev/null")])
node.trigger_configure(); node.trigger_activate(); wait_for_listener()
""",
    ),
    "a safety log whose disk is gone": (
        "openral_compliance.recorder_node",
        "ComplianceRecorderNode",
        """
import os, shutil, tempfile
os.environ["OPENRAL_COMPLIANCE_DIR"] = tempfile.mkdtemp()
node.trigger_configure(); node.trigger_activate(); wait_for_listener()
shutil.rmtree(node._log.root)
node.create_timer(0.1, node._check_disk)
""",
    ),
    "a record that cannot be written": (
        "openral_compliance.recorder_node",
        "ComplianceRecorderNode",
        """
import os, resource, tempfile
from openral_msgs.msg import FailureTrigger
from openral_safety_watchdog._qos import failure_qos
os.environ["OPENRAL_COMPLIANCE_DIR"] = tempfile.mkdtemp()
node.trigger_configure(); node.trigger_activate(); wait_for_listener()
resource.setrlimit(resource.RLIMIT_FSIZE, (0, 0))  # as a full disk: no file grows any more
failed = node.create_publisher(FailureTrigger, "/openral/failure/safety", failure_qos())
said = '{"kind": "human", "actor": "a test", "reason": "test"}'
report = FailureTrigger(kind=FailureTrigger.KIND_HUMAN, evidence_json=said)
node.create_timer(0.2, lambda: failed.publish(report))
""",
    ),
}


@pytest.mark.parametrize("fault", sorted(_FAULTS))
def test_the_stop_goes_out_before_the_log_line(fault: str) -> None:
    """Without ``main``, so that a line really blocks: what comes after it never happens."""
    _skip_without("rmw_cyclonedds_cpp")
    import rclpy
    from openral_safety_watchdog._qos import estop_qos
    from std_msgs.msg import Empty

    module, node_class, set_up = _FAULTS[fault]
    code = (
        "import rclpy\n"
        f"from {module} import {node_class} as Node\n"
        "rclpy.init()\n"
        "node = Node()\n"
        f"{_WAIT_FOR_LISTENER}"
        f"{textwrap.dedent(set_up)}"
        f"{_FULL_OUTPUT}"
        "rclpy.spin(node)\n"
    )
    rclpy.init()
    listener = rclpy.create_node("openral_stop_listener")
    stops: list[Empty] = []
    listener.create_subscription(Empty, "/openral/estop", stops.append, estop_qos())
    env = _env(rclpy.get_rmw_implementation_identifier())
    source = subprocess.Popen([sys.executable, "-c", code], env=env)
    try:
        for _ in range(300):
            rclpy.spin_once(listener, timeout_sec=0.1)
            if stops:
                break
    finally:
        source.kill()
        source.wait()
        listener.destroy_node()
        rclpy.try_shutdown()
    assert stops


def _main_of(module: str) -> list[str]:
    """As the installed script does it: nothing is printed before ``main``."""
    return ["-c", f"from {module} import main; raise SystemExit(main())"]


#: The nodes that hear a stop, and end or refuse a goal then; the runner also as a deploy runs it.
_LISTENERS = {
    "skill runner": _main_of("openral_rskill_ros.rskill_runner_node"),
    "skill runner of a deploy": [str(_REPO / "packages/openral_rskill_ros/scripts/runtime_node")],
    "reasoner": _main_of("openral_reasoner_ros.reasoner_node"),
}


@pytest.mark.parametrize("which", sorted(_LISTENERS))
def test_a_node_that_hears_stops_goes_on_after_a_log_line(which: str) -> None:
    """Configuring logs a line in each of them. After it they still answer."""
    _skip_without("rmw_cyclonedds_cpp")
    import rclpy
    from lifecycle_msgs.srv import ChangeState, GetState

    deploy = which == "skill runner of a deploy"
    name = "openral_skill_runner" if deploy else "openral_unread"
    robot = _REPO / "robots/so100_follower/robot.yaml"
    params = {"robot_yaml": str(robot), "hal_mode": "sim", "joint_state_staleness_limit_s": "0.5"}
    argv = [
        sys.executable,
        *_LISTENERS[which],
        "--ros-args",
        *([] if deploy else ["-r", f"__node:={name}"]),
        *(arg for key, value in params.items() for arg in ("-p", f"{key}:={value}") if deploy),
    ]
    rclpy.init()
    asker = rclpy.create_node("openral_asker")

    def ask(service: type, topic: str, request: object, timeout_s: float) -> object:
        client = asker.create_client(service, f"/{name}/{topic}")
        assert client.wait_for_service(timeout_s), f"{which} does not start"
        future = client.call_async(request)
        rclpy.spin_until_future_complete(asker, future, timeout_sec=30.0)
        assert future.done(), f"{which} hangs at {topic}"
        return future.result()

    node = subprocess.Popen(_unread(argv), env=_env(rclpy.get_rmw_implementation_identifier()))
    try:
        configure = ChangeState.Request()
        configure.transition.id = 1
        ask(ChangeState, "change_state", configure, 90.0)
        ask(GetState, "get_state", GetState.Request(), 5.0)
        assert node.poll() is None
    finally:
        node.kill()
        node.wait()
        asker.destroy_node()
        rclpy.try_shutdown()


def test_the_dashboards_estop_goes_out_after_a_log_line() -> None:
    """Its output fills up while it serves; a request it refuses then logs a line."""
    _skip_without("rmw_cyclonedds_cpp")
    import rclpy
    from openral_safety_watchdog._qos import estop_qos
    from std_msgs.msg import Empty

    with socket.create_server(("127.0.0.1", 0)) as free:
        url = f"http://127.0.0.1:{free.getsockname()[1]}"
    code = "from openral_observability.dashboard import run_dashboard as run"
    read, write = os.pipe()  # held open here and never read
    rclpy.init()
    listener = rclpy.create_node("openral_stop_listener")
    stops: list[Empty] = []
    listener.create_subscription(Empty, "/openral/estop", stops.append, estop_qos())

    def ask(path: str, *, post: bool = False, **headers: str) -> None:
        request = urllib.request.Request(url + path, headers=headers, data=b"{}" if post else None)
        with contextlib.suppress(OSError):  # refused, or no answer
            urllib.request.urlopen(request, timeout=5).read()

    dashboard = subprocess.Popen(
        [sys.executable, "-c", f"{code}; run(port={url.rpartition(':')[2]})"],
        env=_env(rclpy.get_rmw_implementation_identifier()), stdout=write, stderr=write,
    )  # fmt: skip
    try:
        for _ in range(600):
            rclpy.spin_once(listener, timeout_sec=0.1)
            with contextlib.suppress(OSError):
                urllib.request.urlopen(url + "/healthz", timeout=1).read()
                if listener.count_publishers("/openral/estop"):
                    break
        else:
            pytest.fail("the dashboard does not start")
        filler = os.open(f"/proc/self/fd/{write}", os.O_WRONLY | os.O_NONBLOCK)
        with contextlib.suppress(BlockingIOError):
            while True:
                os.write(filler, b"x")
        os.close(filler)
        ask("/healthz", Host="somebody.else")
        ask("/api/actions/estop", post=True)
        for _ in range(20):
            rclpy.spin_once(listener, timeout_sec=0.1)
        assert stops, "the press went nowhere"
    finally:
        dashboard.kill()
        dashboard.wait()
        os.close(read)
        os.close(write)
        listener.destroy_node()
        rclpy.try_shutdown()
