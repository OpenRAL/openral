# SPDX-License-Identifier: Apache-2.0
"""Whoever started the safety kernel dies (``kill -9`` of ``ros2 launch``): the robot stops.

The kernel and a skill runner outside the launch would else go on moving a robot that nobody
supervises. Real ``ros2 launch``, real ``safety_kernel_node``, real ``SO100FollowerHAL`` on an
emulated servo bus. The counterpart: a deploy that ends normally leaves no stop behind.

Gated like the rest of the live tier::

    source /opt/ros/jazzy/setup.bash && source install/setup.bash
    OPENRAL_TEST_ROS_LIVE=1 pytest tests/integration/test_orphaned_kernel_live.py
"""

from __future__ import annotations

import contextlib
import math
import os
import shutil
import signal
import subprocess
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pytest

if not os.getenv("OPENRAL_TEST_ROS_LIVE"):
    pytest.skip(
        "live nodes: set OPENRAL_TEST_ROS_LIVE=1 and source install/setup.bash",
        allow_module_level=True,
    )
rclpy = pytest.importorskip("rclpy")
pytest.importorskip("lerobot")
pytest.importorskip("rustypot")
from openral_core.stop_epoch import STOP_HELD_TOPIC  # noqa: E402
from openral_msgs.msg import ActionChunk, SafetyStatus  # noqa: E402  # reason: needs ROS
from rclpy.qos import DurabilityPolicy, QoSProfile  # noqa: E402
from std_msgs.msg import Empty, UInt64  # noqa: E402
from std_srvs.srv import Trigger  # noqa: E402

from tests.integration.test_full_pipe_live import _KERNEL_PARAMS  # noqa: E402
from tests.integration.test_hal_exit_live import _energised, _energised_hal  # noqa: E402
from tests.sim.safety._kernel_subprocess import (  # noqa: E402
    activate_kernel_node,
    isolated_domain_id,
)

_KERNEL = "orphan_test_kernel"
_GOAL_POSITION = slice(42, 44)  # Feetech register

_LAUNCH = """
from launch import LaunchDescription
from launch_ros.actions import Node

def generate_launch_description():
    return LaunchDescription([
        Node(package="openral_safety_kernel", executable="safety_kernel_node", name={name!r},
             parameters=[{params!r}], output="screen"),
    ])
"""


@contextmanager
def _started(argv: list[str], log: Path) -> Iterator[tuple[subprocess.Popen[bytes], list[int]]]:
    """Run ``argv`` in a process group of its own; also yields the pids of its kernels."""
    kernels: list[int] = []
    with log.open("wb") as out:
        process = subprocess.Popen(argv, stdout=out, stderr=out, start_new_session=True)
    try:
        deadline = time.monotonic() + 30
        while not kernels and time.monotonic() < deadline:
            kernels += _descendants(process.pid, "safety_kernel_node")
            time.sleep(0.05)
        assert kernels, log.read_text()
        yield process, kernels
    finally:
        for pid in (process.pid, *kernels):
            with contextlib.suppress(ProcessLookupError):
                os.kill(pid, signal.SIGKILL)
        process.wait()


def _descendants(pid: int, executable: str) -> list[int]:
    found, queue = [], [pid]
    while queue:
        with contextlib.suppress(OSError):
            one = queue.pop()
            children = Path(f"/proc/{one}/task/{one}/children").read_text().split()
            queue += map(int, children)
            if Path(f"/proc/{one}/exe").resolve().name == executable:
                found.append(one)
    return found


class _Operator:
    """Watches the kernel's status and every ``/openral/estop``."""

    def __init__(self) -> None:
        self.node = rclpy.create_node("orphan_test_operator")
        self.statuses: list[Any] = []
        self.estops: list[Any] = []
        qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.node.create_subscription(
            SafetyStatus, "/openral/safety_status", self.statuses.append, qos
        )
        self.node.create_subscription(Empty, "/openral/estop", self.estops.append, 10)
        self.press = self.node.create_publisher(Empty, "/openral/estop", 10)
        self.report = self.node.create_publisher(UInt64, STOP_HELD_TOPIC, 10)
        self.reset_client = self.node.create_client(Trigger, "/openral/estop_reset")

    def activate(self) -> bool:
        reached = activate_kernel_node(
            _KERNEL, self.node, service_timeout_s=60.0, transition_timeout_s=30.0
        )
        return reached and self.spin(lambda: bool(self.statuses), 10)

    def spin(self, reached: Callable[[], bool], timeout_s: float) -> bool:
        deadline = time.monotonic() + timeout_s
        while not reached() and time.monotonic() < deadline:
            rclpy.spin_once(self.node, timeout_sec=0.01)
        return reached()

    def reset(self) -> Any:
        assert self.reset_client.wait_for_service(10)
        done = self.reset_client.call_async(Trigger.Request())
        rclpy.spin_until_future_complete(self.node, done, timeout_sec=10)
        return done.result()

    def reset_accepted(self, timeout_s: float) -> bool:
        return self.spin(lambda: bool(self.reset().success), timeout_s)


def _launch(tmp_path: Path, params: dict[str, object]) -> list[str]:
    if shutil.which("ros2") is None:
        pytest.skip("ros2 binary not on PATH; source install/setup.bash first")
    file = tmp_path / "kernel.launch.py"
    file.write_text(_LAUNCH.format(name=_KERNEL, params=params))
    return ["ros2", "launch", str(file)]


@pytest.mark.parametrize("stop", ["none", "pressed", "reported"])
def test_the_robot_stops_when_the_launch_is_killed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stop: str
) -> None:
    """The torque goes off at once, as at every other stop. A further stop changes nothing.

    ``pressed``: the dashboard, the pendant, a person's e-stop node and the deadman all publish
    ``/openral/estop``. ``reported``: only another node heard the stop, and tells the kernel.
    """
    monkeypatch.setenv("ROS_DOMAIN_ID", str(isolated_domain_id()))
    log = tmp_path / "launch.log"
    with (
        _started(_launch(tmp_path, _KERNEL_PARAMS), log) as (launch, kernels),
        _energised_hal(tmp_path) as (bus, hal, hal_log),
    ):
        operator = _Operator()
        assert operator.activate(), log.read_text()
        propose = operator.node.create_publisher(ActionChunk, "/openral/candidate_action", 1)
        sent = 0

        def feed() -> None:
            nonlocal sent
            sent += 1
            row = [0.05 * math.sin(sent / 10)] * 6
            propose.publish(ActionChunk(control_mode=0, horizon=1, n_dof=6, flat=row))

        def goals_change(for_s: float) -> bool:
            before = bytes(bus.registers[1][_GOAL_POSITION])
            return operator.spin(lambda: bytes(bus.registers[1][_GOAL_POSITION]) != before, for_s)

        operator.node.create_timer(0.02, feed)  # the runner, which outlives the launch
        assert goals_change(20), log.read_text() + str(operator.statuses[-1]) + hal_log.read_text()
        assert not operator.spin(lambda: operator.statuses[-1].latched, 2), "stops too early"
        assert _energised(bus) == 6

        launch.kill()
        launch.wait()
        killed = time.monotonic()
        assert goals_change(0.3), "the old launch still forwards: else this tests nothing"
        assert operator.spin(lambda: operator.statuses[-1].latched, 5), "nobody supervises"
        assert time.monotonic() - killed < 2.0
        assert operator.spin(lambda: _energised(bus) == 0, 1), hal_log.read_text()
        if stop == "pressed":
            operator.press.publish(Empty())
        if stop == "reported":
            operator.report.publish(UInt64(data=operator.statuses[-1].stop_epoch + 1))
        operator.spin(lambda: False, 2)
        assert _energised(bus) == 0
        status = operator.statuses[-1]
        assert status.latched
        assert status.drop_reason == SafetyStatus.DROP_OUTPUT_GONE
        assert len(operator.estops) == 1 + (stop == "pressed"), "published once"
        answer = operator.reset()
        assert not answer.success
        assert "gone" in answer.message
        assert Path(f"/proc/{kernels[0]}").exists(), "the kernel stays up and holds the stop"
        assert hal.poll() is None
        operator.node.destroy_node()


def test_a_robot_stopped_before_the_launch_died_says_that_no_reset_helps(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every reset is refused from then on, so the standing stop must not read "reset it"."""
    monkeypatch.setenv("ROS_DOMAIN_ID", str(isolated_domain_id()))
    log = tmp_path / "launch.log"
    rclpy.init()
    try:
        with _started(_launch(tmp_path, _KERNEL_PARAMS), log) as (launch, kernels):
            operator = _Operator()
            assert operator.activate(), log.read_text()
            operator.press.publish(Empty())
            assert operator.spin(lambda: operator.statuses[-1].latched, 5)
            assert operator.statuses[-1].drop_reason == SafetyStatus.DROP_EXTERNAL_ESTOP
            before = operator.statuses[-1]

            launch.kill()
            launch.wait()
            gone = SafetyStatus.DROP_OUTPUT_GONE
            assert operator.spin(lambda: operator.statuses[-1].drop_reason == gone, 3)
            operator.spin(lambda: False, 2)
            status = operator.statuses[-1]
            assert status.latched
            assert status.drop_reason == gone
            assert status.detail.endswith(before.detail), "what stopped it first is kept"
            assert status.stop_epoch == before.stop_epoch, "no second stop"
            assert len(operator.estops) == 1
            assert "gone" in operator.reset().message
            reader = os.open(f"/proc/{kernels[0]}/fd/1", os.O_RDONLY | os.O_NONBLOCK)
            try:
                answer = operator.reset()
            finally:
                os.close(reader)
            assert not answer.success, "somebody who looks into the dead pipe is no launch"
            assert "gone" in answer.message
            operator.node.destroy_node()
    finally:
        rclpy.shutdown()


@pytest.mark.parametrize("how", ["ros2 launch", "ros2 run | tee"])
def test_a_deploy_that_ends_normally_leaves_no_stop_for_the_next(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, how: str
) -> None:
    """Ctrl+C reaches the kernel and its reader together; whichever goes first, no stop stays."""
    monkeypatch.setenv("ROS_DOMAIN_ID", str(isolated_domain_id()))
    record = tmp_path / "robot.stop"
    params = {**_KERNEL_PARAMS, "hal_mode": "real", "stop_record_file": str(record)}
    argv = _launch(tmp_path, params)
    if how != "ros2 launch":
        import yaml  # reason: only this case writes a parameter file

        file = tmp_path / "kernel.yaml"
        file.write_text(yaml.safe_dump({"/**": {"ros__parameters": params}}))
        run = "ros2 run openral_safety_kernel safety_kernel_node --ros-args"
        argv = ["sh", "-c", f"{run} -r __node:={_KERNEL} --params-file {file} 2>&1 | tee"]
    for start in range(3):
        log = tmp_path / f"{start}.log"
        with _started(argv, log) as (deploy, kernels):
            rclpy.init()
            try:
                operator = _Operator()
                assert operator.activate(), log.read_text()
                if start == 0:  # a first start waits for a person
                    assert operator.statuses[-1].latched
                    assert operator.reset_accepted(10)
                else:
                    assert not operator.statuses[-1].latched, operator.statuses[-1].detail
                operator.spin(lambda: False, 1.5)
                assert not operator.statuses[-1].latched, operator.statuses[-1].detail
                operator.node.destroy_node()
            finally:
                rclpy.shutdown()
            os.killpg(deploy.pid, signal.SIGINT)
            deploy.wait(20)
            deadline = time.monotonic() + 10
            while Path(f"/proc/{kernels[0]}").exists() and time.monotonic() < deadline:
                time.sleep(0.02)
        assert b"clear" in record.read_bytes(), log.read_text()
