# SPDX-License-Identifier: Apache-2.0
"""A real deploy that ended because a part of it crashed starts stopped the next time.

The real ``deploy_e2e.launch.py`` under ``ros2 launch``, with the real C++ kernel, for a robot
whose arm is not plugged in: everything but the arm's driver comes up, so nothing can move.
"""

from __future__ import annotations

import contextlib
import os
import signal
import subprocess
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from openral_cli.deploy_sim import _ros2_argv_head

from tests.integration._ros_pkg import with_openral_venv

pytestmark = [
    pytest.mark.skipif(
        not os.getenv("OPENRAL_TEST_ROS_LIVE"),
        reason="live rclpy graph: set OPENRAL_TEST_ROS_LIVE=1 and source install/setup.bash first",
    ),
    pytest.mark.usefixtures("ros_domain"),  # a graph of its own for each test
]

_REPO = Path(__file__).resolve().parents[2]
_LAUNCH = _REPO / "packages/openral_rskill_ros/launch/deploy_e2e.launch.py"
_ROBOT = _REPO / "robots/so100_follower/robot.yaml"
_CLEAR = f"{'openral-stop-record 1 clear':<62} c"
_ARGS = {
    "robot_yaml": str(_ROBOT),
    "hal_mode": "real",
    "hal_package": "openral_hal_node",
    "hal_executable": "lifecycle_node.py",
    "hal_node_name": "openral_hal_unplugged",
    "enable_reasoner": "false",
    "enable_dashboard": "false",
    "enable_foxglove": "false",
}


def _started_by(pid: int) -> dict[int, str]:
    """Every process below ``pid``, with its command line."""
    found: dict[int, str] = {}
    for children in Path(f"/proc/{pid}/task").glob("*/children"):
        with contextlib.suppress(OSError):
            for child in children.read_text().split():
                found[int(child)] = Path(f"/proc/{child}/cmdline").read_text().replace("\0", " ")
                found |= _started_by(int(child))
    return found


class _Deploy:
    """One ``ros2 launch`` of the real graph, up to the start of the arm's driver."""

    def __init__(self, folder: Path, log: Path) -> None:
        from openral_msgs.msg import SafetyStatus
        from rclpy.qos import DurabilityPolicy, QoSProfile

        params = folder / "hal.yaml"
        params.write_text(
            f"/**:\n  ros__parameters:\n    robot_yaml: {_ROBOT}\n    hal_mode: real\n"
            # Never the manifest's: an arm on this machine would get torque.
            f"    port: {folder / 'no-such-tty'}\n"
        )
        args = [f"{name}:={value}" for name, value in _ARGS.items()]
        env = with_openral_venv(os.environ)
        env |= {"XDG_STATE_HOME": str(folder), "ROS_LOG_DIR": str(folder / "ros")}
        env["ROS_AUTOMATIC_DISCOVERY_RANGE"] = "LOCALHOST"
        self._log = log
        with log.open("wb") as out:
            self.process = subprocess.Popen(
                [*_ros2_argv_head(), "launch", str(_LAUNCH), *args, f"hal_params_file:={params}"],
                env=env, stdout=out, stderr=out, start_new_session=True,
            )  # fmt: skip
        import rclpy

        rclpy.init()
        self._node: Any = rclpy.create_node("unplanned_end_test")
        self._statuses: list[Any] = []
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self._node.create_subscription(
            SafetyStatus, "/openral/safety_status", self._statuses.append, latched
        )
        self._nodes: dict[int, str] = {}

    def comes_up(self, stopped: bool) -> None:
        if stopped:
            self.wait(lambda: "WAITING: the robot's driver" in self._log.read_text(), "wait", 90.0)
        else:
            self.starts_the_driver()
        self.wait(lambda: self._statuses, "the kernel's status", 10.0)
        self._nodes = _started_by(self.process.pid)

    def starts_the_driver(self) -> None:
        self.wait(lambda: self.pid_of("--node /openral_hal_unplugged"), "the start gate", 90.0)
        self.wait(lambda: "HAL connect failed" in self._log.read_text(), "the driver", 60.0)

    def wait(self, done: Any, what: str, timeout_s: float) -> None:
        import rclpy

        until = time.monotonic() + timeout_s
        while not done():
            assert time.monotonic() < until, f"no {what}:\n{self._log.read_text()[-6000:]}"
            rclpy.spin_once(self._node, timeout_sec=0.1)

    def pid_of(self, part: str) -> int | None:
        return next((p for p, cmd in _started_by(self.process.pid).items() if part in cmd), None)

    @property
    def status(self) -> Any:
        self._statuses.clear()
        self.wait(lambda: self._statuses, "status", 5.0)
        return self._statuses[-1]

    def reset(self) -> None:
        import rclpy
        from std_srvs.srv import Trigger

        client = self._node.create_client(Trigger, "/openral/estop_reset")
        assert client.wait_for_service(10.0)
        time.sleep(0.6)  # the cooldown
        answer = client.call_async(Trigger.Request())
        rclpy.spin_until_future_complete(self._node, answer, timeout_sec=10.0)
        assert answer.result().success, answer.result().message

    def crash(self, part: str) -> None:
        pid = self.pid_of(part)
        assert pid is not None, f"{part} does not run"
        os.kill(pid, signal.SIGSEGV)
        self.wait(lambda: f"[pid {pid}, exit code -11" in self._log.read_text(), "crash", 10.0)

    def ctrl_c(self) -> None:
        self.process.send_signal(signal.SIGINT)
        self.wait(lambda: "ctrl-c (SIGINT)" in self._log.read_text(), "shutdown", 10.0)

    def close(self) -> None:
        import rclpy

        self._node.destroy_node()
        rclpy.try_shutdown()
        with contextlib.suppress(subprocess.TimeoutExpired):
            self.process.wait(30.0)
        for pid, command in (self._nodes | _started_by(self.process.pid)).items():
            with contextlib.suppress(OSError):  # only what is still the process started here
                if Path(f"/proc/{pid}/cmdline").read_text().replace("\0", " ") == command:
                    os.kill(pid, signal.SIGKILL)
        self.process.kill()
        self.process.wait()


@contextlib.contextmanager
def _deploy(folder: Path, log: str, *, stopped: bool = False) -> Iterator[_Deploy]:
    import rclpy

    deploy: _Deploy | None = None
    try:
        deploy = _Deploy(folder, folder / log)
        deploy.comes_up(stopped)
        yield deploy
    finally:
        if deploy is not None:
            deploy.close()
        rclpy.try_shutdown()


@pytest.mark.parametrize(
    ("crashes", "reason"),
    [
        ("deadman_watchdog_node", "the deadman watchdog node exited -11"),
        ("runtime_node", "the skill runner exited -11"),
        ("openral_hal_node/lifecycle_node", "the robot's driver exited -11"),
        ("", "was killed, or the computer went down"),
    ],
    ids=["deadman", "runner", "driver", "launch"],
)
def test_after_a_crash_the_robot_waits_for_a_person(
    crashes: str, reason: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENRAL_UNIT_SERIAL", "A1")
    record = tmp_path / "openral/safety/so100_follower@A1.stop"
    record.parent.mkdir(parents=True)
    record.write_text(_CLEAR)
    with _deploy(tmp_path, "1.log") as deploy:
        assert not deploy.status.latched, deploy.status.detail
        if crashes:
            deploy.crash(crashes)
            if crashes != "deadman_watchdog_node":  # that one ends the deploy
                deploy.ctrl_c()
        else:
            deploy.process.kill()
    if crashes:
        assert record.read_text() == _CLEAR, "the kernel itself saw nothing wrong"

    with _deploy(tmp_path, "2.log", stopped=True) as deploy:
        status = deploy.status
        assert status.latched
        assert reason in status.detail
        deploy.reset()
        assert not deploy.status.latched
        deploy.starts_the_driver()
        deploy.ctrl_c()
        with contextlib.suppress(AssertionError):
            deploy.crash("runtime_node")  # while it shuts down: still a planned end

    assert record.read_text() == _CLEAR
    with _deploy(tmp_path, "3.log") as deploy:
        assert not deploy.status.latched, deploy.status.detail
        deploy.ctrl_c()
    assert not list(record.parent.glob("*.unplanned"))
