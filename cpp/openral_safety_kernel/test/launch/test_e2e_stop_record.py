"""A stop outlives the kernel process that latched it (``stop_record_file``).

Real ``safety_kernel_node`` processes, one after the other on one record file, ended the
ways a robot's kernel ends: SIGINT (Ctrl-C) and SIGKILL (a crash, a power cut). Only a
clean, unlatched exit lets the next kernel come up unlatched.

No mocks (CLAUDE.md §1.11): real rclpy, real openral_msgs IDL, real kernel binary.
"""

from __future__ import annotations

import os
import shutil
import signal
import subprocess
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

if not os.environ.get("OPENRAL_TEST_ROS_LIVE"):  # the live lane has these: missing is a failure
    pytest.importorskip("rclpy")
    pytest.importorskip("openral_msgs")

_PARAMS = {
    "n_dof": "3",
    "joint_position_min": "[-0.5, -0.5, -0.5]",
    "joint_position_max": "[0.5, 0.5, 0.5]",
    "joint_velocity_max": "[3.15, 3.15, 3.15]",
    "joint_torque_max": "[5.0, 5.0, 5.0]",
    "max_ee_speed_m_s": "0.5",
    "max_ee_accel_m_s2": "2.0",
    "max_force_n": "10.0",
    "max_torque_nm": "3.0",
    "contact_force_threshold_n": "5.0",
    "deadman_required": "false",
    "estop_reset_cooldown_s": "0.2",
}


class _Robot:
    """One record file and the kernels that run on it."""

    def __init__(self, record: Path) -> None:
        import rclpy
        from openral_msgs.msg import SafetyStatus
        from rclpy.qos import DurabilityPolicy, QoSProfile
        from std_msgs.msg import Empty

        self._args = [f"{k}:={v}" for k, v in {**_PARAMS, "stop_record_file": record}.items()]
        self._proc: subprocess.Popen[bytes] | None = None
        self._starts = 0
        self.status: Any = None
        self._node = rclpy.create_node("stop_record_helper")
        self._estop = self._node.create_publisher(Empty, "/openral/estop", 10)
        self._node.create_subscription(
            SafetyStatus,
            "/openral/safety_status",
            self._on_status,
            QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL),
        )

    def _on_status(self, msg: Any) -> None:
        self.status = msg

    def _spin_until(self, predicate: Any, timeout_s: float = 10.0) -> None:
        import rclpy

        deadline = time.monotonic() + timeout_s
        while not predicate():
            assert time.monotonic() < deadline, f"timed out; last status: {self.status}"
            rclpy.spin_once(self._node, timeout_sec=0.05)

    def _call(self, srv: Any, name: str, request: Any) -> Any:
        client = self._node.create_client(srv, name)
        assert client.wait_for_service(timeout_sec=15.0), name
        future = client.call_async(request)
        self._spin_until(future.done)
        self._node.destroy_client(client)
        assert future.result().success, name
        return future.result()

    def start(self) -> bool:
        """A new kernel, configured and activated. Returns whether it came up latched."""
        from lifecycle_msgs.msg import Transition
        from lifecycle_msgs.srv import ChangeState

        # A name of its own: DDS keeps a killed kernel's services listed for its lease.
        self._starts += 1
        name = f"safety_kernel_stop_record_{self._starts}"
        params = [arg for value in self._args for arg in ("-p", value)]
        self._proc = subprocess.Popen(
            [
                *("ros2", "run", "openral_safety_kernel", "safety_kernel_node"),
                *("--ros-args", "-r", f"__node:={name}", *params),
            ],
            start_new_session=True,
        )
        for transition in (Transition.TRANSITION_CONFIGURE, Transition.TRANSITION_ACTIVATE):
            request = ChangeState.Request()
            request.transition.id = transition
            self._call(ChangeState, f"/{name}/change_state", request)
            self.status = None if transition == Transition.TRANSITION_CONFIGURE else self.status
        self._spin_until(lambda: self.status is not None)
        return bool(self.status.latched)

    def stop(self) -> None:
        from std_msgs.msg import Empty

        self._estop.publish(Empty())
        self._spin_until(lambda: self.status.latched)

    def reset(self) -> None:
        from std_srvs.srv import Trigger

        time.sleep(0.25)  # past the cooldown
        client = self._node.create_client(Trigger, "/openral/estop_reset")
        for _ in range(5):  # a killed kernel's service may still be the one discovered
            client.call_async(Trigger.Request())
            try:
                self._spin_until(lambda: not self.status.latched, timeout_s=2.0)
                return
            except AssertionError:
                continue
        raise AssertionError(f"no reset; last status: {self.status}")

    def end(self, sig: signal.Signals) -> None:
        if self._proc is not None and self._proc.poll() is None:
            os.killpg(self._proc.pid, sig)
            self._proc.wait(timeout=15)
            time.sleep(0.5)  # `ros2 run` may go first
        self.status = None

    def close(self) -> None:
        self.end(signal.SIGKILL)
        self._node.destroy_node()


@pytest.fixture
def robot(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[_Robot]:
    import rclpy

    if shutil.which("ros2") is None and not os.environ.get("OPENRAL_TEST_ROS_LIVE"):
        pytest.skip("ros2 binary not on PATH; source install/setup.bash first")
    monkeypatch.setenv("ROS_DOMAIN_ID", str(50 + (os.getpid() % 50)))
    rclpy.init()
    robot = _Robot(tmp_path / "robot.stop")
    try:
        yield robot
    finally:
        robot.close()
        rclpy.shutdown()


def test_only_a_clean_unlatched_exit_comes_up_unlatched(robot: _Robot) -> None:
    assert robot.start(), "a first start has no record to say the robot was not stopped"
    assert "no stop record" in robot.status.detail
    assert not robot.status.never_stopped
    robot.reset()
    robot.end(signal.SIGINT)
    assert not robot.start(), "Ctrl-C on an unlatched kernel is a clean exit"
    assert robot.status.never_stopped
    robot.stop()
    robot.end(signal.SIGINT)
    assert robot.start(), "Ctrl-C does not reset a stop"
    for sig in (signal.SIGINT, signal.SIGKILL, signal.SIGINT):
        assert "external_estop" in robot.status.detail, "the first reason, not the restart"
        robot.end(sig)
        assert robot.start()
    assert "external_estop" in robot.status.detail
    robot.reset()
    robot.end(signal.SIGKILL)
    assert robot.start(), "a killed kernel cannot say it was not stopped"
    robot.stop()
    robot.end(signal.SIGKILL)
    assert robot.start(), "nor can a killed kernel lose a stop"
    assert not robot.status.never_stopped, "a start prompt must ask"


def test_the_next_deploy_after_a_crash_starts_stopped(
    robot: _Robot, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Its clean-up ended the crashed deploy's kernel with SIGINT, which recorded a normal end."""
    pytest.importorskip("openral_cli")
    from openral_cli.deploy_sim import GRAPH_ROOT_ENV, _stop_leftover_graph

    monkeypatch.setenv(GRAPH_ROOT_ENV, str(tmp_path))
    robot.start()
    robot.reset()
    assert _stop_leftover_graph(os.environ, grace_s=2.0) == 1
    robot.end(signal.SIGKILL)
    assert robot.start(), "nobody has looked at the robot since the crash"
