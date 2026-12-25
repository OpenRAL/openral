"""The real safety kernel releases a sim HAL by stop number; an older release never does (ADR-0140).

The real ``safety_kernel_node`` binary (envelope from ``robots/so100_follower``) and a real
``ManifestHALLifecycleNode`` on the SO-100 MuJoCo twin, on one isolated DDS domain:

1. ``/openral/estop`` latches the kernel and the HAL; the twin's physics freezes.
2. ``/openral/estop_reset`` (the kernel's service) makes the kernel publish
   ``openral_msgs/EstopCleared`` itself: the HAL un-latches and physics resumes. Nothing else
   publishes a release.
3. A newer stop, then a late copy of the first release (as DDS may deliver it): the HAL stays
   latched and frozen. The kernel's next release, naming the newer stop, frees it.

No mocks (CLAUDE.md §1.11). Gated on ``OPENRAL_TEST_ROS_LIVE=1`` and a built
``openral_safety_kernel``::

    source /opt/ros/jazzy/setup.bash && source install/setup.bash
    OPENRAL_TEST_ROS_LIVE=1 MUJOCO_GL=egl pytest \
        tests/sim/safety/test_so100_hal_mujoco_kernel_release.py
"""

from __future__ import annotations

import os
import tempfile
import threading
import time
import uuid
from collections.abc import Callable
from contextlib import suppress
from pathlib import Path
from typing import Any

import pytest

from tests.sim.safety._kernel_subprocess import (
    activate_kernel_node,
    isolated_domain_id,
    start_kernel,
    terminate_kernel,
)

pytestmark = pytest.mark.skipif(
    not os.getenv("OPENRAL_TEST_ROS_LIVE"),
    reason="live rclpy graph + the kernel binary — set OPENRAL_TEST_ROS_LIVE=1 and source "
    "install/setup.bash first.",
)

_SO100_YAML = Path(__file__).resolve().parents[3] / "robots" / "so100_follower" / "robot.yaml"


def _until(predicate: Callable[[], bool], timeout_s: float = 10.0) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.02)
    return bool(predicate())


def test_the_kernel_releases_a_sim_hal_by_stop_number() -> None:
    rclpy = pytest.importorskip("rclpy")
    pytest.importorskip("mujoco")
    pytest.importorskip("openral_msgs")
    from openral_core import RobotDescription
    from openral_hal.lifecycle import ManifestHALLifecycleNode
    from openral_msgs.msg import EstopCleared, SafetyStatus
    from rclpy.duration import Duration
    from rclpy.executors import MultiThreadedExecutor
    from rclpy.parameter import Parameter
    from rclpy.qos import QoSDurabilityPolicy, QoSProfile, QoSReliabilityPolicy
    from std_msgs.msg import Empty
    from std_srvs.srv import Trigger

    name = f"openral_safety_kernel_{uuid.uuid4().hex[:8]}"
    log_path = Path(tempfile.mkdtemp()) / "kernel.log"
    kernel = start_kernel(
        RobotDescription.from_yaml(str(_SO100_YAML)),
        name,
        isolated_domain_id(),
        estop_reset_cooldown_s=0.2,
        log_path=log_path,
    )
    rclpy.init()
    try:
        activator = rclpy.create_node("kernel_release_activator")
        try:
            assert activate_kernel_node(name, activator, service_timeout_s=20.0), (
                log_path.read_text(errors="replace")[-3000:]
            )
        finally:
            activator.destroy_node()

        node: Any = ManifestHALLifecycleNode(
            "test_kernel_release_hal",
            parameter_overrides=[
                Parameter("robot_yaml", value=str(_SO100_YAML)),
                Parameter("hal_mode", value="sim"),
                Parameter("viewer_enabled", value=False),
            ],
        )
        helper = rclpy.create_node("test_kernel_release_helper")
        safety_qos = QoSProfile(
            reliability=QoSReliabilityPolicy.RELIABLE,
            durability=QoSDurabilityPolicy.VOLATILE,
            depth=10,
        )
        estop_pub = helper.create_publisher(Empty, "/openral/estop", safety_qos)
        releases: list[Any] = []
        helper.create_subscription(
            EstopCleared, "/openral/estop_cleared", releases.append, safety_qos
        )
        statuses: list[Any] = []
        helper.create_subscription(
            SafetyStatus,
            "/openral/safety_status",
            statuses.append,
            QoSProfile(
                reliability=QoSReliabilityPolicy.RELIABLE,
                durability=QoSDurabilityPolicy.TRANSIENT_LOCAL,
                depth=10,
            ),
        )
        reset = helper.create_client(Trigger, "/openral/estop_reset")
        executor = MultiThreadedExecutor(num_threads=3)
        executor.add_node(node)
        executor.add_node(helper)
        spin = threading.Thread(target=executor.spin, daemon=True)
        spin.start()

        def call_reset() -> bool:
            time.sleep(0.35)  # past the kernel's 0.2 s cooldown
            fut = reset.call_async(Trigger.Request())
            assert _until(fut.done, 5.0), "the kernel never answered estop_reset"
            return bool(fut.result().success)

        try:
            assert str(node.trigger_configure()).endswith("SUCCESS")
            assert str(node.trigger_activate()).endswith("SUCCESS")
            hal = node._hal

            def sim_ns() -> int:
                return int(hal.sim_time_ns())

            def frozen_for(seconds: float) -> bool:
                time.sleep(0.3)  # an idle tick already dequeued may still land
                t0 = sim_ns()
                time.sleep(seconds)
                return sim_ns() == t0

            def counted_alike() -> bool:
                """The HAL has counted the stop itself, and it and the kernel hold one number.

                A busy HAL can latch for the kernel's status and count its own copy of the stop
                seconds later, after its stop report. A release from before that is refused, as
                it must be, and takes a second reset.
                """
                gate = node._stop_gate
                return bool(gate._holds_stop and gate.floor == statuses[-1].stop_epoch)

            assert reset.wait_for_service(timeout_sec=10.0)
            assert _until(lambda: estop_pub.get_subscription_count() >= 2), "kernel + HAL"
            assert _until(lambda: bool(statuses) and statuses[-1].stop_epoch > 0)
            assert _until(lambda: node._stop_gate.floor == statuses[-1].stop_epoch)

            # 1. A stop latches the kernel and the HAL; physics freezes. One sent before the
            # kernel has found this node is lost, hence the repeats.
            deadline = time.monotonic() + 30.0
            while not statuses[-1].latched and time.monotonic() < deadline:
                estop_pub.publish(Empty())
                _until(lambda: bool(statuses[-1].latched), 5.0)
            assert statuses[-1].latched
            # A repeat may still be on its way to the kernel's callback, and it counts every stop.
            # Acknowledged, it is ahead of the kernel's next 1 Hz statuses; the first two that
            # arrive may be older ones.
            assert estop_pub.wait_for_all_acked(Duration(seconds=10)), "a stop is still on its way"
            seen = len(statuses)
            assert _until(lambda: len(statuses) >= seen + 3)
            assert _until(lambda: bool(node._estopped))
            assert frozen_for(0.5), "physics kept stepping through the stop"
            assert _until(counted_alike)
            first_stop = statuses[-1].stop_epoch

            # 2. The kernel's own release frees the HAL; nobody else published one.
            assert call_reset()
            assert _until(lambda: len(releases) == 1)
            assert releases[0].reason == "estop_reset"
            assert releases[0].stop_epoch == first_stop
            assert _until(lambda: not node._estopped), "the kernel's release did not free it"
            t0 = sim_ns()
            assert _until(lambda: sim_ns() > t0 + 50_000_000), "physics did not resume"

            # 3. A newer stop, then a late copy of the first release: refused.
            estop_pub.publish(Empty())
            assert _until(lambda: bool(node._estopped))
            assert _until(
                lambda: bool(statuses[-1].latched) and statuses[-1].stop_epoch > first_stop
            )
            stale_pub = helper.create_publisher(EstopCleared, "/openral/estop_cleared", safety_qos)
            assert _until(lambda: stale_pub.get_subscription_count() >= 1)
            stale_pub.publish(EstopCleared(stop_epoch=first_stop, reason="estop_reset"))
            assert _until(lambda: len(releases) == 2)  # the late copy was delivered
            assert frozen_for(0.5), "a late release of an older stop moved the twin"
            assert node._estopped, "a late release of an older stop cleared a newer one"
            assert _until(counted_alike)

            assert call_reset()
            assert _until(lambda: len(releases) == 3)
            assert releases[-1].stop_epoch == statuses[-1].stop_epoch > first_stop
            assert _until(lambda: not node._estopped), "the covering release did not free it"
        finally:
            with suppress(Exception):
                node.trigger_deactivate()
                node.trigger_cleanup()
            executor.shutdown()
            node.destroy_node()
            helper.destroy_node()
            spin.join(timeout=2.0)
    finally:
        rclpy.try_shutdown()
        terminate_kernel(kernel)
