"""The dashboard's E-STOP publisher on a real ROS graph: who receives a stop."""

from __future__ import annotations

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
