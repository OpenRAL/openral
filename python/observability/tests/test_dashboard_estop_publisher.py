"""The dashboard's E-STOP publisher on a real ROS graph: who receives a stop."""

from __future__ import annotations

import asyncio
import json
import threading
import time

import pytest


def test_only_a_kernel_or_hal_on_the_graph_counts_as_a_receiver() -> None:
    rclpy = pytest.importorskip("rclpy")
    from openral_observability.dashboard.estop_publisher import EstopPublisher
    from std_msgs.msg import Empty

    publisher = EstopPublisher()
    if not publisher.available:
        publisher.close()
        pytest.skip("no ROS graph for the E-STOP publisher")
    recorder = rclpy.create_node("rosbag2_recorder")
    hal = rclpy.create_node("openral_hal_so101_follower")
    heard: list[object] = []
    try:
        recorder.create_subscription(Empty, EstopPublisher.ESTOP_TOPIC, lambda _m: None, 10)
        deadline = time.monotonic() + 5.0
        while (
            not publisher._node.count_subscribers(EstopPublisher.ESTOP_TOPIC)
            and time.monotonic() < deadline
        ):
            time.sleep(0.05)
        assert publisher.stop_receivers() == []
        hal.create_subscription(Empty, EstopPublisher.ESTOP_TOPIC, heard.append, 10)
        deadline = time.monotonic() + 5.0
        while not publisher.stop_receivers() and time.monotonic() < deadline:
            time.sleep(0.05)
        assert publisher.stop_receivers() == ["openral_hal_so101_follower"]
        assert publisher.hal_nodes() == ["openral_hal_so101_follower"]
        assert publisher.trigger() is True
        while not heard and time.monotonic() < deadline:
            rclpy.spin_once(hal, timeout_sec=0.1)
        assert heard
    finally:
        recorder.destroy_node()
        hal.destroy_node()
        publisher.close()


def test_a_real_kernel_status_acknowledges_a_first_and_a_repeated_stop() -> None:
    """Over DDS: a node that latches and counts like the kernel, and the dashboard's own nodes."""
    rclpy = pytest.importorskip("rclpy")
    pytest.importorskip("openral_msgs.msg")
    supervisor = pytest.importorskip("openral_safety.supervisor_node")
    from openral_observability.dashboard import TelemetryStore
    from openral_observability.dashboard.app import _send_estop
    from openral_observability.dashboard.estop_publisher import EstopPublisher
    from openral_observability.dashboard.safety_status_subscriber import SafetyStatusSubscriber
    from rclpy.executors import SingleThreadedExecutor

    publisher = EstopPublisher()
    store = TelemetryStore()
    status = SafetyStatusSubscriber(store)
    if not (publisher.available and status.available):
        status.close()
        publisher.close()
        pytest.skip("no ROS graph for the E-STOP publisher")
    kernel = supervisor.SafetyPassthroughNode(node_name="openral_safety_kernel")
    kernel.set_parameters([rclpy.parameter.Parameter("n_dof", value=1)])
    executor = SingleThreadedExecutor()
    executor.add_node(kernel)
    spinner = threading.Thread(target=executor.spin, daemon=True)
    spinner.start()
    try:
        assert store.safety_status_feed is True
        kernel.trigger_configure()
        kernel.trigger_activate()
        deadline = time.monotonic() + 10.0
        while store.kernel_status.received == 0 and time.monotonic() < deadline:
            time.sleep(0.05)
        for _press in ("first", "already latched"):
            counted = store.kernel_status.stop_epoch
            answer = asyncio.run(_send_estop(publisher, None, store))
            body = json.loads(bytes(answer.body))
            assert (answer.status_code, body.get("acknowledged")) == (200, True), body
            assert store.kernel_status.latched
            assert store.kernel_status.stop_epoch > counted
    finally:
        executor.shutdown()
        spinner.join(timeout=5.0)
        kernel.destroy_node()
        status.close()
        assert store.safety_status_feed is False
        publisher.close()
