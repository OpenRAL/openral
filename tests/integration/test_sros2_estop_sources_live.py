# SPDX-License-Identifier: Apache-2.0
"""Every E-STOP source still stops the robot under SROS2 Enforce (ADR-0130).

A stop that security refuses would be worse than the hole security closes. The real C++
safety kernel runs in its enclave with a keystore from the real ``openral security init``;
each source runs as its own process, in the enclave a deploy gives it, on Cyclone DDS and
(where installed) Fast DDS. A stop counts when the kernel itself reports it on
``/openral/safety_status``: latched, with a higher ``stop_epoch``.

Gated on ``OPENRAL_TEST_ROS_LIVE=1``, listed in ``scripts/ros_live_tests.sh``.
"""

from __future__ import annotations

import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Iterator
from pathlib import Path

import pytest
from openral_cli._dds_scope import join_robot_scope
from openral_core.ros_security import missing_keys_hint

from tests.integration._ros_pkg import ros_pkg_available

pytestmark = pytest.mark.skipif(
    not os.getenv("OPENRAL_TEST_ROS_LIVE"),
    reason="live rclpy graph — set OPENRAL_TEST_ROS_LIVE=1 and source install/setup.bash first.",
)

_REPO = Path(__file__).resolve().parents[2]
_ROBOT = "makermods_metal"
#: A per-PID test domain (50–99 is reserved for tests, `RESERVED_DOMAINS`).
_DOMAIN = str(50 + os.getpid() % 50)

#: The observer: the launch enclave cycles the kernel, resets it and reads its status.
_OBSERVER = """
import json, sys, time, rclpy
from lifecycle_msgs.srv import ChangeState
from openral_msgs.msg import SafetyStatus
from rclpy.qos import DurabilityPolicy, QoSProfile
from std_srvs.srv import Trigger
rclpy.init()
node = rclpy.create_node("openral_sros2_observer")
last = [False, 0]
def on_status(m):
    last[:] = [m.latched, m.stop_epoch]
node.create_subscription(SafetyStatus, "/openral/safety_status", on_status,
    QoSProfile(depth=10, durability=DurabilityPolicy.TRANSIENT_LOCAL))
change = node.create_client(ChangeState, "/openral_safety_kernel/change_state")
reset = node.create_client(Trigger, "/openral/estop_reset")
def call(client, request):
    if not client.wait_for_service(20.0):
        return False
    future = client.call_async(request)
    rclpy.spin_until_future_complete(node, future, timeout_sec=10.0)
    return future.done() and future.result().success
def until(ready, seconds):
    end = time.monotonic() + seconds
    while not ready() and time.monotonic() < end:
        rclpy.spin_once(node, timeout_sec=0.05)
    return ready()
for line in sys.stdin:
    command, *args = line.split()
    if command == "up":
        done = True
        for transition in (1, 3):
            request = ChangeState.Request()
            request.transition.id = transition
            done = done and call(change, request)
        done = done and until(lambda: last[1] > 0, 10.0)
    elif command == "clear":
        end = time.monotonic() + 20.0
        until(lambda: False, 1.2)
        while last[0] and time.monotonic() < end:
            call(reset, Trigger.Request())
            until(lambda: not last[0], 1.0)
        done = not last[0]
    else:  # stopped <epoch before> <seconds>
        done = until(lambda: last[0] and last[1] > int(args[0]), float(args[1]))
    print("SROS2_PROBE_RESULT " + json.dumps([bool(done), last[1]]), flush=True)
"""

#: Shared by the sources: a fresh publisher waits for the kernel, as every real one does by
#: being up long before it has to stop anything.
_PREAMBLE = """
import os, sys, threading, time, rclpy
from rclpy.executors import SingleThreadedExecutor
def run(node):
    executor = SingleThreadedExecutor()
    executor.add_node(node)
    threading.Thread(target=executor.spin, daemon=True).start()
def heard(publisher):
    end = time.monotonic() + 20
    while publisher.get_subscription_count() < 1:
        assert time.monotonic() < end, "no /openral/estop subscriber matched"
        time.sleep(0.05)
    time.sleep(0.5)
"""

#: name -> (the enclave a deploy runs it in, its code).
_SOURCES: dict[str, tuple[str, str]] = {
    "deadman watchdog": (
        "/",
        """
from openral_safety_watchdog.deadman_watchdog_node import DeadmanWatchdogNode
rclpy.init()
node = DeadmanWatchdogNode()
node.set_parameters([rclpy.parameter.Parameter("safe_action_deadline_s", value=0.3),
                     rclpy.parameter.Parameter("check_period_s", value=0.05)])
node.trigger_configure(); run(node)
heard(node._stop._publisher)
node.trigger_activate()  # arms it; it sends its stop once, so not before the kernel hears it
time.sleep(6)
""",
    ),
    "hardware pendant": (
        "/",
        """
from openral_safety_watchdog.hardware_estop_node import HardwareEstopNode
rclpy.init()
node = HardwareEstopNode()
pressed = []
node.read_pressed_hook = lambda: bool(pressed)
node.set_parameters([rclpy.parameter.Parameter("device", value="/dev/null")])
node.trigger_configure(); node.trigger_activate(); run(node)
heard(node._stop._publisher)
pressed.append(1)
time.sleep(2)
""",
    ),
    "human e-stop forwarder": (
        "/",
        """
from openral_human_estop.forwarder_node import HumanEstopForwarderNode
from std_msgs.msg import Empty
rclpy.init()
node = HumanEstopForwarderNode()
node.trigger_configure(); node.trigger_activate(); run(node)
# The button is another program on a robot. A secured Fast DDS never matches a publisher and a
# subscriber inside one participant, so it gets its own.
other = rclpy.Context(); other.init()
channel = rclpy.create_node("openral_sros2_human_channel", context=other)
button = channel.create_publisher(Empty, "/openral/human_estop", 10)
heard(button); heard(node._stop._publisher)
button.publish(Empty())
time.sleep(2)
""",
    ),
    "compliance recorder": (
        "/",
        """
import tempfile
os.environ["OPENRAL_COMPLIANCE_DIR"] = tempfile.mkdtemp()
from openral_compliance.recorder_node import ComplianceRecorderNode
rclpy.init()
node = ComplianceRecorderNode()
node.set_parameters([rclpy.parameter.Parameter("stop_when_inactive", value=True)])
node.trigger_configure(); node.trigger_activate(); run(node)
heard(node._stop._publisher)
node.trigger_deactivate()
time.sleep(2)
""",
    ),
    "HAL tracking fault": (
        "/openral/hal",
        """
from openral_core import RobotDescription
from openral_hal._tracking_watch import TrackingFault, TrackingWatch
from openral_hal.lifecycle import HALLifecycleNodeBase
rclpy.init()
node = HALLifecycleNodeBase("openral_hal_makermods_metal")
node._tracking = TrackingWatch(RobotDescription.from_yaml("robots/makermods_metal/robot.yaml"),
                               tolerance_rad=0.1, window_s=1.0)
node._open_stop_inputs(); run(node)
heard(node._estop_pub)
node._raise_tracking_fault(TrackingFault(
    joint="joint1", target=1.0, measured=0.0, error=1.0, progress=0.0, window_s=1.0))
time.sleep(2)
""",
    ),
    "dashboard": (
        "/openral/operator",
        """
import asyncio, json
from openral_observability.dashboard import TelemetryStore, app
from openral_observability.dashboard.estop_publisher import EstopPublisher
from openral_observability.dashboard.safety_status_subscriber import SafetyStatusSubscriber
estop, store = EstopPublisher(), TelemetryStore()
status = SafetyStatusSubscriber(store)
end = time.monotonic() + 20
while store.kernel_status.received == 0 and time.monotonic() < end:
    time.sleep(0.05)
answer = asyncio.run(app._send_estop(estop, None, store))
assert json.loads(bytes(answer.body)).get("acknowledged") is True, answer.body
""",
    ),
    "dashboard without its node (ros2 topic pub)": (
        "/openral/operator",
        """
import asyncio, json
from openral_observability.dashboard import app
answer = asyncio.run(app._estop_trigger_response())
assert answer.status_code == 200, answer.body
""",
    ),
    "openral jog start stopping again": (
        "/openral/operator",
        """
from openral_cli.estop import _relatch
rclpy.init()
_relatch(rclpy.create_node("openral_cli_jog"), 10.0, "test")
""",
    ),
    "ros2 topic pub in a secured terminal": (
        "/",
        """
import subprocess
subprocess.run(["ros2", "topic", "pub", "--once", "-w", "1", "/openral/estop",
                "std_msgs/msg/Empty", "{}"], check=True, timeout=40)
""",
    ),
}


class _Graph:
    """The secured kernel and its observer, on one RMW."""

    def __init__(self, env: dict[str, str], observer: subprocess.Popen[str]) -> None:
        self.env = env
        self._observer = observer

    def ask(self, command: str) -> tuple[bool, int]:
        assert self._observer.stdin is not None and self._observer.stdout is not None
        self._observer.stdin.write(command + "\n")
        self._observer.stdin.flush()
        said = []
        for line in self._observer.stdout:  # Fast DDS logs refusals to stdout too
            said.append(line)
            if "SROS2_PROBE_RESULT " in line:
                done, epoch = json.loads(line.partition("SROS2_PROBE_RESULT ")[2])
                return bool(done), int(epoch)
        raise AssertionError("the observer ended: " + "".join(said[-20:]))

    def run(self, enclave: str | None, code: str) -> subprocess.CompletedProcess[str]:
        env = dict(self.env)
        if enclave is None:  # a participant without keys
            env["ROS_SECURITY_ENABLE"] = "false"
        else:
            env["ROS_SECURITY_ENCLAVE_OVERRIDE"] = enclave
        return subprocess.run(
            [sys.executable, "-c", _PREAMBLE + code + "\nos._exit(0)"],
            env=env, cwd=_REPO, capture_output=True, text=True, timeout=90, check=False,
        )  # fmt: skip


@pytest.fixture(scope="module", params=["rmw_cyclonedds_cpp", "rmw_fastrtps_cpp"])
def graph(
    tmp_path_factory: pytest.TempPathFactory, request: pytest.FixtureRequest
) -> Iterator[_Graph]:
    pytest.importorskip("rclpy")
    pytest.importorskip("openral_msgs.msg")
    ros2 = shutil.which("ros2")
    if ros2 is None or not ros_pkg_available("sros2"):
        pytest.skip("needs a sourced ROS 2 with sros2")
    if not ros_pkg_available("openral_safety_kernel"):
        pytest.skip("needs a built openral_safety_kernel")
    # Cyclone is OpenRAL's RMW: its lane fails, never skips, when the RMW is missing.
    if request.param != "rmw_cyclonedds_cpp" and not ros_pkg_available(request.param):
        pytest.skip(f"{request.param} is not installed")
    keystore = tmp_path_factory.mktemp("sros2") / _ROBOT
    init = subprocess.run(
        [
            sys.executable, "-c", "from openral_cli.main import app; app()", "security", "init",
            _ROBOT, "--keystore", str(keystore), "--domain-id", _DOMAIN,
        ],
        capture_output=True, text=True, timeout=120, check=False,
    )  # fmt: skip
    assert init.returncode == 0, init.stdout + init.stderr
    env = {k: v for k, v in os.environ.items() if not k.startswith(("ROS_SECURITY_", "ROS_STATIC"))}
    env.update(
        RMW_IMPLEMENTATION=request.param,
        ROS_DOMAIN_ID=_DOMAIN,
        ROS_AUTOMATIC_DISCOVERY_RANGE="LOCALHOST",
        ROS_SECURITY_ENABLE="true",
        ROS_SECURITY_STRATEGY="Enforce",
        ROS_SECURITY_KEYSTORE=str(keystore),
    )
    probe = subprocess.run(
        [sys.executable, "-c", "import rclpy; rclpy.init(); rclpy.create_node('openral_probe')"],
        env=env, capture_output=True, text=True, timeout=60, check=False,
    )  # fmt: skip
    if "doesn't have the security libraries" in probe.stderr:
        pytest.skip("this Fast DDS is built without DDS-Security (RoboStack's is)")
    assert probe.returncode == 0, probe.stderr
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
        "estop_reset_cooldown_s": "0.2",
    }
    kernel = subprocess.Popen(
        [
            str(Path(prefix) / "lib/openral_safety_kernel/safety_kernel_node"),
            "--ros-args",
            *(arg for name, value in limits.items() for arg in ("-p", f"{name}:={value}")),
        ],
        env={**env, "ROS_SECURITY_ENCLAVE_OVERRIDE": "/openral/safety_kernel"},
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    observer = subprocess.Popen(
        [sys.executable, "-c", _OBSERVER],
        env={**env, "ROS_SECURITY_ENCLAVE_OVERRIDE": "/openral/launch"},
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    try:
        up = _Graph(env, observer)
        assert up.ask("up")[0], "the secured kernel never came up"
        yield up
    finally:
        observer.kill()
        observer.wait()
        kernel.send_signal(signal.SIGINT)
        try:
            kernel.wait(timeout=20)
        except subprocess.TimeoutExpired:
            kernel.kill()
            kernel.wait()


@pytest.mark.parametrize("source", sorted(_SOURCES))
def test_a_secured_graph_still_stops_from_every_source(graph: _Graph, source: str) -> None:
    released, before = graph.ask("clear")
    assert released
    enclave, code = _SOURCES[source]
    done = graph.run(enclave, code)
    stopped, _ = graph.ask(f"stopped {before} 5")
    assert stopped, f"{source}: the kernel never reported the stop\n{done.stdout}{done.stderr}"
    assert done.returncode == 0, done.stdout + done.stderr


def test_a_participant_without_keys_can_neither_stop_nor_reach_the_kernel(graph: _Graph) -> None:
    """The cost of closing the hole: an unsecured terminal's stop is refused, not delayed."""
    released, before = graph.ask("clear")
    assert released
    sent = graph.run(
        None,
        """
from std_msgs.msg import Empty
rclpy.init()
node = rclpy.create_node("openral_sros2_keyless")
publisher = node.create_publisher(Empty, "/openral/estop", 10)
for _ in range(30):
    publisher.publish(Empty())
    time.sleep(0.1)
""",
    )
    assert sent.returncode == 0, sent.stdout + sent.stderr
    assert graph.ask(f"stopped {before} 1")[0] is False


def _fresh_terminal(graph: _Graph) -> dict[str, str]:
    """A terminal that knows the robot's domain and nothing of its SROS2 keys."""
    return {k: v for k, v in graph.env.items() if not k.startswith("ROS_SECURITY_")}


_CLI = [sys.executable, "-c", "from openral_cli.main import app; app()"]


def test_a_fresh_terminal_releases_a_secured_robots_stop(graph: _Graph) -> None:
    _, before = graph.ask("clear")
    enclave, code = _SOURCES["openral jog start stopping again"]
    graph.run(enclave, code)
    assert graph.ask(f"stopped {before} 5")[0]
    done = subprocess.run(
        [*_CLI, "estop", "reset"],
        env=_fresh_terminal(graph), cwd=_REPO, capture_output=True, text=True, timeout=60,
        check=False,
    )  # fmt: skip
    assert done.returncode == 0, done.stdout + done.stderr
    assert f"SROS2 keystore {graph.env['ROS_SECURITY_KEYSTORE']}" in done.stderr
    graph.ask(f"stopped {sys.maxsize} 1")  # let the observer read the release
    assert graph.ask(f"stopped {before} 1")[0] is False


def test_an_exported_choice_wins_over_the_running_robot(graph: _Graph) -> None:
    env = {**_fresh_terminal(graph), "ROS_SECURITY_ENABLE": "false"}
    line = join_robot_scope(env, robot_id=None)
    assert "SROS2" not in line and "ROS_SECURITY_KEYSTORE" not in env
    # Starting it again would not help: the exported value wins again.
    assert "ROS_SECURITY_ENABLE=false is exported: unset it" in missing_keys_hint(env)
    del env["ROS_SECURITY_ENABLE"]
    assert "started without its keys: start it again" in missing_keys_hint(env)


def test_a_dashboard_from_a_fresh_terminal_stops_a_secured_robot(graph: _Graph) -> None:
    released, before = graph.ask("clear")
    assert released
    with socket.socket() as free:
        free.bind(("127.0.0.1", 0))
        port = free.getsockname()[1]
    dashboard = subprocess.Popen(
        [*_CLI, "dashboard", "--port", str(port)],
        env=_fresh_terminal(graph), cwd=_REPO, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True,
    )  # fmt: skip
    try:
        end = time.monotonic() + 60
        while True:
            with socket.socket() as up:
                if up.connect_ex(("127.0.0.1", port)) == 0:
                    break
            assert dashboard.poll() is None and time.monotonic() < end, "no dashboard"
            time.sleep(0.2)
        press = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/actions/estop", data=b"{}", method="POST",
            headers={"Content-Type": "application/json"},
        )  # fmt: skip
        # Pressed as it starts, before it need have found the kernel: it may say "not confirmed",
        # but the stop arrives. Once it knows the graph, a press is acknowledged.
        try:
            urllib.request.urlopen(press, timeout=30).close()
        except urllib.error.HTTPError as refused:
            said = json.loads(refused.read())
            assert refused.code == 503 and "NOT CONFIRMED" in said["error"], said
        assert graph.ask(f"stopped {before} 10")[0]
        with urllib.request.urlopen(press, timeout=30) as answer:
            said = json.loads(answer.read())
        assert said["acknowledged"] is True, said
    finally:
        dashboard.send_signal(signal.SIGINT)
        try:
            dashboard.wait(timeout=20)
        except subprocess.TimeoutExpired:
            dashboard.kill()
            dashboard.wait()
