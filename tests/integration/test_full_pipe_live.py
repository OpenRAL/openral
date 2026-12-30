# SPDX-License-Identifier: Apache-2.0
"""``ros2 launch`` hangs and every node's output pipe is full: a stop still stops the robot.

The launch stops reading when its terminal is frozen (Ctrl+S, a stalled ssh session). Real
``safety_kernel_node``, real ``SO100FollowerHAL`` node on an emulated servo bus, each with a
pipe of its own that nobody reads.

Gated like the rest of the live tier::

    source /opt/ros/jazzy/setup.bash && source install/setup.bash
    OPENRAL_TEST_ROS_LIVE=1 pytest tests/integration/test_full_pipe_live.py
"""

from __future__ import annotations

import contextlib
import os
import sys
import time
import uuid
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
from openral_msgs.msg import ActionChunk, SafetyStatus  # noqa: E402  # reason: needs ROS
from rcl_interfaces.msg import Parameter, ParameterType, ParameterValue  # noqa: E402
from rcl_interfaces.srv import SetParameters  # noqa: E402
from rclpy.qos import DurabilityPolicy, QoSProfile  # noqa: E402
from std_msgs.msg import Empty  # noqa: E402

from tests.integration.test_hal_exit_live import _energised, _energised_hal  # noqa: E402
from tests.sim.safety._kernel_subprocess import (  # noqa: E402
    activate_kernel_node,
    isolated_domain_id,
    start_kernel,
    terminate_kernel,
)

pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="pty + pidfd are Linux-only")

_KERNEL_PARAMS: dict[str, object] = {
    "hal_mode": "sim",  # no stop record: it starts unlatched
    "n_dof": 6,
    "joint_position_min": [-3.0] * 6,
    "joint_position_max": [3.0] * 6,
    "joint_velocity_max": [100.0] * 6,
    "joint_torque_max": [50.0] * 6,
    "max_ee_speed_m_s": 5.0,
    "max_ee_accel_m_s2": 20.0,
    "max_force_n": 10.0,
    "max_torque_nm": 3.0,
    "contact_force_threshold_n": 5.0,
    "deadman_required": False,
}


@contextmanager
def _unread_pipe() -> Iterator[int]:
    read, write = os.pipe()
    try:
        yield write
    finally:
        os.close(write)
        os.close(read)


def _fill(pipe: int) -> None:
    os.set_blocking(pipe, False)
    for size in (4096, 1):
        with contextlib.suppress(BlockingIOError):
            while True:
                os.write(pipe, b"x" * size)
    os.set_blocking(pipe, True)


@pytest.mark.parametrize("stop", ["press", "violation"])
def test_a_stop_reaches_the_kernel_and_the_robot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stop: str
) -> None:
    monkeypatch.setenv("ROS_DOMAIN_ID", str(isolated_domain_id()))
    name = f"full_pipe_kernel_{uuid.uuid4().hex[:8]}"
    with _unread_pipe() as hal_out, _unread_pipe() as kernel_out:
        kernel = start_kernel(_KERNEL_PARAMS, name, log_path=f"/proc/self/fd/{kernel_out}")
        try:
            with _energised_hal(tmp_path, unread=hal_out) as (bus, hal, _):
                node = rclpy.create_node("full_pipe_operator")
                statuses: list[Any] = []
                node.create_subscription(
                    SafetyStatus,
                    "/openral/safety_status",
                    statuses.append,
                    QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL),
                )
                press = node.create_publisher(Empty, "/openral/estop", 10)
                propose = node.create_publisher(ActionChunk, "/openral/candidate_action", 1)
                change = node.create_client(SetParameters, f"/{name}/set_parameters")

                def spin(reached: Callable[[], bool], timeout_s: float) -> bool:
                    deadline = time.monotonic() + timeout_s
                    while not reached() and time.monotonic() < deadline:
                        rclpy.spin_once(node, timeout_sec=0.01)
                    return reached()

                assert activate_kernel_node(
                    name, node, service_timeout_s=60.0, transition_timeout_s=30.0
                )
                assert spin(
                    lambda: (
                        bool(statuses)
                        and press.get_subscription_count() >= 2
                        and propose.get_subscription_count() == 1
                        and change.service_is_ready()
                    ),
                    20,
                )
                assert not statuses[-1].latched

                _fill(hal_out)
                _fill(kernel_out)
                # A line that is no stop: the kernel refuses the change and says so.
                refused = Parameter(
                    name="n_dof",
                    value=ParameterValue(type=ParameterType.PARAMETER_INTEGER, integer_value=7),
                )
                change.call_async(SetParameters.Request(parameters=[refused]))
                spin(lambda: False, 0.5)
                statuses.clear()
                asked = time.monotonic()
                if stop == "press":
                    press.publish(Empty())
                else:
                    propose.publish(ActionChunk(control_mode=0, horizon=1, n_dof=6, flat=[9.0] * 6))
                assert spin(lambda: any(s.latched for s in statuses), 2), "the kernel hangs"
                assert spin(lambda: _energised(bus) == 0, 1), "the servos keep torque"
                assert time.monotonic() - asked < 1.0
                statuses.clear()
                assert spin(lambda: len(statuses) >= 2, 4), "the kernel's heartbeat ended"
                assert hal.poll() is None
                node.destroy_node()
        finally:
            terminate_kernel(kernel)
