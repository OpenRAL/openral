# SPDX-License-Identifier: Apache-2.0
"""A real deploy that starts stopped powers no arm before a person's reset, and one reset frees it.

The real ``deploy_e2e.launch.py`` of an OpenArm under ``ros2 launch``: the real C++ kernel, HAL,
``ros2_control_node`` and controllers. Only the vendor's launch file is a double: it starts them
over ros2_control's own mock hardware instead of the CAN motors.
"""

from __future__ import annotations

import contextlib
import os
import re
import signal
import subprocess
import sys
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest
from openral_cli.deploy_sim import _ros2_argv_head

from tests.integration._ros2_control_stack import (
    driver_node,
    unavailable,
    wait_until,
    write_controller_config,
    write_generic_system_urdf,
)
from tests.integration._ros_pkg import with_openral_venv

_SKIP = unavailable()
pytestmark = [
    pytest.mark.skipif(
        not os.getenv("OPENRAL_TEST_ROS_LIVE"),
        reason="live rclpy graph: set OPENRAL_TEST_ROS_LIVE=1 and source install/setup.bash first",
    ),
    pytest.mark.skipif(_SKIP is not None, reason=str(_SKIP)),
    pytest.mark.usefixtures("ros_domain"),  # a graph of its own
]

_REPO = Path(__file__).resolve().parents[2]
_HAL = "openral_hal_openarm"
_VENDOR_LAUNCH = """
from launch import LaunchDescription
from launch_ros.actions import Node

def generate_launch_description():
    manager = {{"package": "controller_manager", "output": "screen"}}
    return LaunchDescription([
        Node(package="robot_state_publisher", executable="robot_state_publisher",
             parameters=[{{"robot_description": open({urdf!r}).read()}}]),
        Node(executable="ros2_control_node", parameters=[{config!r}], **manager),
        Node(executable="spawner", arguments={controllers!r}, **manager),
    ])
"""


def _vendor_overlay(folder: Path) -> tuple[Path, list[str]]:
    """An ament prefix with the vendor's packages, and the controllers its launch file starts."""
    from tests.integration.test_real_hal_estop_ros2_control_live import (
        _controller_joints,
        _real_hal,
    )

    hal = _real_hal("openarm")
    controllers = _controller_joints(hal)
    prefix = folder / "vendor"
    index = prefix / "share/ament_index/resource_index/packages"
    index.mkdir(parents=True)
    for package in ("openarm_bringup", "openarm_hardware", "openral_hal_openarm"):
        (index / package).touch()
    # The launch reads in the plugin whether it was built with patches/0002; nothing loads it here.
    library = prefix / "lib/libopenarm_hardware.so"
    library.parent.mkdir()
    library.write_bytes(b"activated, holding its present pose")
    (prefix / "share/openral_hal_openarm").symlink_to(_REPO / "packages/openral_hal_openarm")
    launch = prefix / "share/openarm_bringup/launch/openarm.bimanual.launch.py"
    launch.parent.mkdir(parents=True)
    urdf = write_generic_system_urdf(
        folder / "arm.urdf", name="openarm", joints=hal.ros2_control_joint_names()
    )
    config = write_controller_config(folder / "controllers.yaml", controllers)
    names = ["joint_state_broadcaster", *controllers]
    launch.write_text(_VENDOR_LAUNCH.format(urdf=str(urdf), config=str(config), controllers=names))
    return prefix, names


@contextlib.contextmanager
def _deploy(folder: Path, vendor: Path) -> Iterator[tuple[subprocess.Popen[bytes], Path]]:
    from tests.integration.test_real_hal_estop_ros2_control_live import _manifest_for

    params = folder / "hal.yaml"
    params.write_text(
        "/**:\n  ros__parameters:\n"
        f"    robot_yaml: {_manifest_for('openarm', folder)}\n    hal_mode: real\n"
    )
    args = {
        "robot_yaml": _REPO / "robots/openarm/robot.yaml",
        "hal_mode": "real",
        "hal_package": "openral_hal_node",
        "hal_executable": "lifecycle_node.py",
        "hal_node_name": _HAL,
        "hal_params_file": params,
        "enable_octomap": "false",
        "enable_reasoner": "false",
        "enable_dashboard": "false",
        "enable_foxglove": "false",
    }
    env = {
        **with_openral_venv(os.environ),
        "AMENT_PREFIX_PATH": f"{vendor}:{os.environ['AMENT_PREFIX_PATH']}",
        "OPENRAL_UNIT_SERIAL": "A1",
        "ROS_AUTOMATIC_DISCOVERY_RANGE": "LOCALHOST",
        "ROS_LOG_DIR": str(folder / "ros"),
        "XDG_STATE_HOME": str(folder),
    }
    log = folder / "deploy.log"
    with log.open("wb") as out:
        deploy = subprocess.Popen(
            [
                *_ros2_argv_head(),
                "launch",
                str(_REPO / "packages/openral_rskill_ros/launch/deploy_e2e.launch.py"),
                *(f"{name}:={value}" for name, value in args.items()),
            ],
            env=env,
            stdout=out,
            stderr=out,
            start_new_session=True,
        )
    try:
        yield deploy, log
    finally:
        if deploy.poll() is None:
            deploy.send_signal(signal.SIGINT)
        try:
            deploy.wait(40.0)
        except subprocess.TimeoutExpired:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(deploy.pid, signal.SIGKILL)
            deploy.wait()


def _asks(node: Any, spin: Callable[[float], None], kind: Any, service: str) -> Callable[[], Any]:
    """Ask ``service`` once; ``None`` while it does not answer."""
    client = node.create_client(kind, service)

    def ask() -> Any:
        if not client.service_is_ready():
            return None
        future = client.call_async(kind.Request())
        wait_until(spin, future.done, 5.0)
        return future.result() if future.done() else None

    return ask


def test_no_arm_is_powered_before_the_reset_and_one_reset_frees_the_robot(tmp_path: Path) -> None:
    from controller_manager_msgs.srv import ListControllers
    from lifecycle_msgs.srv import GetState
    from openral_msgs.msg import SafetyStatus
    from rclpy.qos import DurabilityPolicy, QoSProfile

    vendor, controllers = _vendor_overlay(tmp_path)
    with (
        _deploy(tmp_path, vendor) as (deploy, log),
        driver_node("start_waits_for_reset_test") as (node, spin),
    ):
        statuses: list[Any] = []
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        node.create_subscription(SafetyStatus, "/openral/safety_status", statuses.append, latched)
        state = _asks(node, spin, GetState, f"/{_HAL}/get_state")
        listed = _asks(node, spin, ListControllers, "/controller_manager/list_controllers")

        def said(what: str) -> bool:
            assert deploy.poll() is None, log.read_text()[-6000:]
            return what in log.read_text()

        def hal_is() -> str:
            answer = state()
            return "" if answer is None else str(answer.current_state.label)

        # The first start of this robot here: its kernel comes up stopped.
        assert wait_until(spin, lambda: said("WAITING: the robot's driver"), 120.0), log.read_text()
        since = time.monotonic()
        assert "openral estop reset --robot openarm" in log.read_text()
        # On a busy computer the HAL still loads its Python here.
        assert wait_until(spin, lambda: hal_is() != "", 60.0), log.read_text()[-6000:]
        spin(8.0)
        assert statuses[-1].latched
        assert statuses[-1].detail.startswith("latched at start")  # `openral estop reset` reads it
        assert hal_is() == "unconfigured"
        assert not re.search(r"ros2_control_node|spawner", log.read_text()), "the arms have power"
        assert deploy.poll() is None

        reset = subprocess.run(
            [sys.executable, "-c", "from openral_cli.main import app; app()", "estop", "reset"],
            capture_output=True,
            text=True,
            timeout=60.0,
            check=False,
            env={**os.environ, "ROS_AUTOMATIC_DISCOVERY_RANGE": "LOCALHOST"},
        )
        assert reset.returncode == 0, reset.stdout + reset.stderr
        most = 2 + int((time.monotonic() - since) / 30.0)
        _, _, after = reset.stdout.partition("the arms can get power")
        assert after, reset.stdout
        assert "driver was held back for this reset: it starts now" in after

        assert wait_until(spin, lambda: hal_is() == "active", 90.0), log.read_text()[-6000:]

        def all_controllers_run() -> bool:
            answer = listed()
            return answer is not None and {
                c.name for c in answer.controller if c.state == "active"
            } == set(controllers)

        assert wait_until(spin, all_controllers_run, 60.0), log.read_text()[-6000:]
        time.sleep(2.0)
        spin(1.5)
        assert not statuses[-1].latched, statuses[-1].detail
        assert "openral_hal.estop" not in log.read_text(), "the HAL never saw the old stop"
        assert log.read_text().count("WAITING: the robot's driver") <= most, "said every 30 s"


def test_ctrl_c_while_the_driver_waits_is_a_planned_end(tmp_path: Path) -> None:
    """In a terminal it reaches every process at once, the one that waits too."""
    vendor, _controllers = _vendor_overlay(tmp_path)
    with _deploy(tmp_path, vendor) as (deploy, log):
        until = time.monotonic() + 120.0
        while "WAITING: the robot's driver" not in log.read_text():
            assert time.monotonic() < until and deploy.poll() is None, log.read_text()[-6000:]
            time.sleep(0.2)
        os.killpg(deploy.pid, signal.SIGINT)
        assert deploy.wait(40.0) == 0, log.read_text()[-6000:]
        assert "FATAL" not in log.read_text()
        assert not re.search(r"ros2_control_node|spawner", log.read_text())
    assert not list((tmp_path / "openral/safety").glob("*.unplanned"))
