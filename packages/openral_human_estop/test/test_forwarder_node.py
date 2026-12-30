"""Real-rclpy test for the human estop forwarder.

Spins up the lifecycle node + a tiny publisher of
``/openral/human_estop``; asserts that the forwarder republishes onto
``/openral/estop`` and emits ``FailureTrigger(KIND_HUMAN)`` with the
configured ``channel_label``. No mocks (CLAUDE.md §1.11).
"""

from __future__ import annotations

import json
import threading
import time
from typing import Any

import pytest

rclpy = pytest.importorskip("rclpy")
pytest.importorskip("openral_msgs")

from openral_core import HumanEvidence
from openral_human_estop.forwarder_node import SAME_PRESS_S, HumanEstopForwarderNode
from openral_msgs.msg import FailureTrigger, SafetyStatus
from rclpy.executors import SingleThreadedExecutor
from rclpy.lifecycle import TransitionCallbackReturn
from rclpy.qos import DurabilityPolicy, QoSProfile
from std_msgs.msg import Empty


@pytest.fixture
def ros_context() -> Any:
    """Spin rclpy up / down per test."""
    rclpy.init()
    try:
        yield
    finally:
        rclpy.shutdown()


def _spin_until(executor: Any, predicate: Any, *, timeout_s: float = 2.0) -> bool:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        executor.spin_once(timeout_sec=0.02)
        if predicate():
            return True
    return False


def test_forwarder_republishes_estop_with_failure_trigger(
    ros_context: None,
) -> None:
    """/openral/human_estop → /openral/estop + FailureTrigger(KIND_HUMAN)."""
    node = HumanEstopForwarderNode(node_name="human_estop_forwarder_test")
    helper = rclpy.create_node("human_estop_forwarder_test_helper")
    human_pub = helper.create_publisher(Empty, "/openral/human_estop", 10)
    estop_received: list[Empty] = []
    failures_received: list[FailureTrigger] = []
    helper.create_subscription(Empty, "/openral/estop", estop_received.append, 10)
    helper.create_subscription(
        FailureTrigger,
        "/openral/failure/safety",
        failures_received.append,
        50,
    )

    # /openral/failure/safety is a shared safety bus in production — the
    # watchdog, the kernel, and this forwarder all publish on it, and a
    # parallel `colcon test` puts the sibling openral_safety_watchdog
    # test on the same DDS domain. Filter to OUR kind instead of
    # trusting message order; the assertion is "at least one
    # FailureTrigger(KIND_HUMAN) reached the bus", not "no other
    # publisher exists" — the latter would be a false production
    # invariant. Same realism applies if you ever wire openral_safety
    # into the runner during this test's lifetime.
    def _have_human_failure() -> bool:
        return any(ft.kind == FailureTrigger.KIND_HUMAN for ft in failures_received)

    executor = SingleThreadedExecutor()
    executor.add_node(node)
    executor.add_node(helper)
    try:
        from rclpy.parameter import Parameter

        node.set_parameters([Parameter("channel_label", Parameter.Type.STRING, "dashboard")])
        assert node.trigger_configure() == TransitionCallbackReturn.SUCCESS
        assert node.trigger_activate() == TransitionCallbackReturn.SUCCESS
        assert _spin_until(executor, lambda: human_pub.get_subscription_count() >= 1)
        human_pub.publish(Empty())
        assert _spin_until(executor, lambda: len(estop_received) >= 1)
        assert _spin_until(executor, _have_human_failure)
        ft = next(ft for ft in failures_received if ft.kind == FailureTrigger.KIND_HUMAN)
        assert ft.severity == FailureTrigger.SEVERITY_ABORT
        evidence = json.loads(ft.evidence_json)
        assert evidence["kind"] == "human"
        assert evidence["actor"] == "dashboard"
        # The whole point of evidence_json is that the reasoner can parse it.
        assert HumanEvidence.model_validate(evidence).actor == "dashboard"
    finally:
        executor.remove_node(node)
        executor.remove_node(helper)
        node.destroy_node()
        helper.destroy_node()


def test_forwarder_uses_default_channel_label_when_unset(ros_context: None) -> None:
    """When channel_label is empty, default ``unknown_human_channel`` is used."""
    node = HumanEstopForwarderNode(node_name="human_estop_default_channel")
    helper = rclpy.create_node("human_estop_default_channel_helper")
    human_pub = helper.create_publisher(Empty, "/openral/human_estop", 10)
    failures_received: list[FailureTrigger] = []
    helper.create_subscription(
        FailureTrigger,
        "/openral/failure/safety",
        failures_received.append,
        50,
    )

    # Same kind-filter rationale as test_forwarder_republishes_estop above —
    # /openral/failure/safety is a shared bus, so wait for OUR KIND_HUMAN
    # message instead of trusting [0].
    def _have_human_failure() -> bool:
        return any(ft.kind == FailureTrigger.KIND_HUMAN for ft in failures_received)

    executor = SingleThreadedExecutor()
    executor.add_node(node)
    executor.add_node(helper)
    try:
        assert node.trigger_configure() == TransitionCallbackReturn.SUCCESS
        assert node.trigger_activate() == TransitionCallbackReturn.SUCCESS
        assert _spin_until(executor, lambda: human_pub.get_subscription_count() >= 1)
        human_pub.publish(Empty())
        assert _spin_until(executor, _have_human_failure)
        ft = next(ft for ft in failures_received if ft.kind == FailureTrigger.KIND_HUMAN)
        evidence = json.loads(ft.evidence_json)
        assert evidence["actor"] == "unknown_human_channel"
        assert HumanEvidence.model_validate(evidence).actor == "unknown_human_channel"
    finally:
        executor.remove_node(node)
        executor.remove_node(helper)
        node.destroy_node()
        helper.destroy_node()


def test_repeats_of_one_press_all_stop_the_robot_and_are_reported_once(ros_context: None) -> None:
    """A release by the kernel, or a pause, makes the next message a press of its own."""
    node = HumanEstopForwarderNode(node_name="human_estop_repeats")
    helper = rclpy.create_node("human_estop_repeats_helper")
    human_pub = helper.create_publisher(Empty, "/openral/human_estop", 10)
    durable = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
    kernel = helper.create_publisher(SafetyStatus, "/openral/safety_status", durable)
    reports: list[FailureTrigger] = []
    reader = helper.create_subscription(
        FailureTrigger, "/openral/failure/safety", reports.append, 50
    )
    executor = SingleThreadedExecutor()
    executor.add_node(node)
    executor.add_node(helper)

    def humans() -> int:
        return sum(ft.kind == FailureTrigger.KIND_HUMAN for ft in reports)

    def press() -> None:
        """One message; it stops the robot at once, whichever press it belongs to."""
        assert node._stop is not None
        sent = node._stop._sent if node._stop.pending else 0
        heard_at = node._heard_at
        human_pub.publish(Empty())
        assert _spin_until(executor, lambda: node._heard_at > heard_at, timeout_s=0.5)
        assert node._stop.pending
        assert node._stop._sent > sent

    def status(*, latched: bool, epoch: int) -> None:
        kernel.publish(SafetyStatus(latched=latched, stop_epoch=epoch))
        assert _spin_until(
            executor,
            lambda: node._stop is not None and node._stop._status[1:3] == (latched, epoch),
        )

    try:
        assert node.trigger_configure() == TransitionCallbackReturn.SUCCESS
        assert node.trigger_activate() == TransitionCallbackReturn.SUCCESS
        assert _spin_until(
            executor,
            lambda: (  # both sides of each have matched
                human_pub.get_subscription_count() >= 1
                and node._human_sub.get_publisher_count() >= 1
                and kernel.get_subscription_count() >= 1
                and node._failure_pub.get_subscription_count() >= 1
                and reader.get_publisher_count() >= 1
            ),
            timeout_s=10.0,
        )
        status(latched=False, epoch=100)
        for _ in range(4):
            press()
        status(latched=True, epoch=104)  # confirmed; the adapter has not heard it yet
        assert not node._stop.pending
        press()
        assert _spin_until(executor, lambda: humans() == 1)

        status(latched=True, epoch=105)
        status(latched=False, epoch=105)  # a person reset the robot
        press()
        assert _spin_until(executor, lambda: humans() == 2)

        _spin_until(executor, lambda: False, timeout_s=SAME_PRESS_S + 0.2)
        press()
        press()
        assert _spin_until(executor, lambda: humans() == 3)
        _spin_until(executor, lambda: False, timeout_s=0.3)
        assert humans() == 3
    finally:
        executor.remove_node(node)
        executor.remove_node(helper)
        node.destroy_node()
        helper.destroy_node()


@pytest.mark.parametrize("released", [False, True])
def test_a_repeat_still_queued_when_the_forwarder_ends_stops_but_is_not_reported_again(
    released: bool,
) -> None:
    """After a reset by a person the same message is a press of its own."""
    alive = rclpy.Context()
    alive.init()
    rclpy.init()
    node = HumanEstopForwarderNode(node_name="human_estop_queued_repeat")
    helper = rclpy.create_node("human_estop_queued_repeat_helper", context=alive)
    human_pub = helper.create_publisher(Empty, "/openral/human_estop", 10)
    durable = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
    kernel = helper.create_publisher(SafetyStatus, "/openral/safety_status", durable)
    executor = SingleThreadedExecutor()
    executor.add_node(node)

    def status(*, latched: bool, epoch: int) -> None:
        kernel.publish(SafetyStatus(latched=latched, stop_epoch=epoch))
        assert _spin_until(
            executor,
            lambda: node._stop is not None and node._stop._status[1:3] == (latched, epoch),
        )

    try:
        assert node.trigger_configure() == TransitionCallbackReturn.SUCCESS
        assert node.trigger_activate() == TransitionCallbackReturn.SUCCESS
        assert _spin_until(
            executor,
            lambda: (
                human_pub.get_subscription_count() >= 1
                and node._human_sub.get_publisher_count() >= 1
            ),
            timeout_s=10.0,
        )
        status(latched=False, epoch=100)
        human_pub.publish(Empty())
        assert _spin_until(executor, lambda: node._stop is not None and node._stop.pending)
        status(latched=True, epoch=101)
        assert node._stop is not None and not node._stop.pending
        if released:
            status(latched=False, epoch=101)
        node._heard_at = time.monotonic()  # however slow this machine is
        human_pub.publish(Empty())  # no callback takes this one any more
        rclpy.shutdown()  # as a signal does
        press = node.last_look()
        assert press is not None, "every message stops the robot"
        assert (press.evidence is not None) is released
    finally:
        helper.destroy_node()
        node.destroy_node()
        alive.shutdown()
        rclpy.try_shutdown()


def test_a_press_that_dds_delivers_late_still_stops_the_robot_of_an_ended_forwarder() -> None:
    """Right after the two sides connect, Fast DDS took up to 1.2 s to deliver a press."""
    alive = rclpy.Context()
    alive.init()
    rclpy.init()
    node = HumanEstopForwarderNode(node_name="human_estop_late_press")
    helper = rclpy.create_node("human_estop_late_press_helper", context=alive)
    human_pub = helper.create_publisher(Empty, "/openral/human_estop", 10)
    late = threading.Timer(1.3, human_pub.publish, [Empty()])
    try:
        assert node.trigger_configure() == TransitionCallbackReturn.SUCCESS
        assert node.trigger_activate() == TransitionCallbackReturn.SUCCESS
        deadline = time.monotonic() + 10.0
        while not human_pub.get_subscription_count() and time.monotonic() < deadline:
            time.sleep(0.02)
        assert human_pub.get_subscription_count()
        time.sleep(1.0)  # both sides have matched
        rclpy.shutdown()  # as a signal does
        late.start()
        assert node.last_look() is not None
        assert node.last_look() is None  # one press, one report
    finally:
        late.cancel()
        helper.destroy_node()
        node.destroy_node()
        alive.shutdown()
        rclpy.try_shutdown()
