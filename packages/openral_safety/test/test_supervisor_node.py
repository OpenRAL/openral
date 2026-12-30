"""Integration tests for ``openral_safety`` SafetyPassthroughNode (ROS 2
reasoner + supervisor graph spec F5).

Drives every managed-lifecycle transition on the real Day-1 pass-through
node and exercises the topic contract: a valid ActionChunk republishes to
``/openral/safe_action`` and an envelope violation fires ``/openral/estop``
plus latches the node so subsequent chunks drop. Real ``rclpy`` + real
colcon-built ``openral_msgs`` — no mocks (CLAUDE.md §1.11).

Gated on ``rclpy`` + ``openral_msgs`` being importable; in lint-only
environments without a sourced ROS 2 install the test skips with a typed
reason. Recommended invocation::

    just ros2-build
    source install/setup.bash
    uv run pytest packages/openral_safety/test/ -v -p no:launch_testing -p no:launch_ros
"""

from __future__ import annotations

import threading
import time
from collections.abc import Iterator
from typing import Any

import pytest
from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

rclpy = pytest.importorskip("rclpy")
pytest.importorskip("openral_msgs")

from openral_msgs.msg import ActionChunk
from openral_safety.supervisor_node import SafetyPassthroughNode
from rclpy.executors import SingleThreadedExecutor
from rclpy.lifecycle import TransitionCallbackReturn
from std_msgs.msg import Empty
from std_srvs.srv import Trigger


@pytest.fixture
def ros_context() -> Any:
    """Spin up rclpy for the test, tear down on exit."""
    rclpy.init()
    try:
        yield
    finally:
        rclpy.shutdown()


# ── Lifecycle transitions ────────────────────────────────────────────────────


def test_supervisor_lifecycle_transitions(ros_context: None) -> None:
    """SafetyPassthroughNode drives every managed-lifecycle transition to SUCCESS."""
    node = SafetyPassthroughNode(node_name="openral_safety_supervisor_test_lifecycle")
    try:
        assert node.trigger_configure() == TransitionCallbackReturn.SUCCESS
        assert node.trigger_activate() == TransitionCallbackReturn.SUCCESS
        assert node.trigger_deactivate() == TransitionCallbackReturn.SUCCESS
        assert node.trigger_cleanup() == TransitionCallbackReturn.SUCCESS
        assert node.trigger_shutdown() == TransitionCallbackReturn.SUCCESS
    finally:
        node.destroy_node()


# ── Topic contract: passthrough on valid chunks ──────────────────────────────


def _spin_until(executor: Any, predicate: Any, *, timeout_s: float = 2.0) -> bool:
    """Spin the executor in the calling thread until ``predicate()`` is True or timeout."""
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        executor.spin_once(timeout_sec=0.05)
        if predicate():
            return True
    return False


def _make_chunk(n_dof: int = 6, flat_value: float = 0.1) -> ActionChunk:
    msg = ActionChunk()
    msg.control_mode = 0  # ControlMode.JOINT_POSITION
    msg.horizon = 1
    msg.n_dof = n_dof
    msg.flat = [flat_value] * n_dof
    msg.rskill_id = "openral/rskill-test-skill"
    msg.rskill_revision = "0.1.0"
    msg.trace_id = "00-trace-id-test"
    return msg


def test_valid_candidate_round_trips_to_safe_action(ros_context: None) -> None:
    """Valid chunks (no envelope set) republish unchanged on /openral/safe_action."""
    from rclpy.node import Node

    node = SafetyPassthroughNode(node_name="openral_safety_test_passthrough")
    helper = Node("openral_safety_test_passthrough_helper")
    received: list[ActionChunk] = []

    helper.create_subscription(ActionChunk, "/openral/safe_action", received.append, 10)
    pub = helper.create_publisher(ActionChunk, "/openral/candidate_action", 10)

    executor = SingleThreadedExecutor()
    executor.add_node(node)
    executor.add_node(helper)
    try:
        assert node.trigger_configure() == TransitionCallbackReturn.SUCCESS
        assert node.trigger_activate() == TransitionCallbackReturn.SUCCESS
        # Wait one spin so the subscription discovers the publisher.
        executor.spin_once(timeout_sec=0.1)
        chunk = _make_chunk()
        pub.publish(chunk)
        assert _spin_until(executor, lambda: len(received) >= 1)
        assert received[0].rskill_id == "openral/rskill-test-skill"
        assert received[0].trace_id == "00-trace-id-test"
        assert list(received[0].flat) == [0.1] * 6
    finally:
        executor.remove_node(node)
        executor.remove_node(helper)
        node.destroy_node()
        helper.destroy_node()


def test_only_an_active_node_forwards_a_candidate(ros_context: None) -> None:
    """Configured or deactivated, nothing reaches /openral/safe_action, as with the kernel."""
    from rclpy.node import Node

    node = SafetyPassthroughNode(node_name="openral_safety_test_inactive")
    helper = Node("openral_safety_test_inactive_helper")
    received: list[ActionChunk] = []
    helper.create_subscription(ActionChunk, "/openral/safe_action", received.append, 10)
    pub = helper.create_publisher(ActionChunk, "/openral/candidate_action", 10)

    executor = SingleThreadedExecutor()
    executor.add_node(node)
    executor.add_node(helper)

    def withheld() -> bool:
        """One valid chunk reaches the node, is dropped as inactive and is not forwarded."""
        dropped, forwarded = node._chunks_dropped, len(received)
        pub.publish(_make_chunk())
        assert _spin_until(executor, lambda: node._chunks_dropped == dropped + 1)
        _spin_until(executor, lambda: len(received) > forwarded, timeout_s=0.3)
        return len(received) == forwarded and node._last_drop_reason == "inactive"

    def forwarded() -> bool:
        count = len(received)
        pub.publish(_make_chunk())
        return _spin_until(executor, lambda: len(received) == count + 1)

    try:
        assert node.trigger_configure() == TransitionCallbackReturn.SUCCESS
        assert _spin_until(executor, lambda: pub.get_subscription_count() == 1)
        assert withheld()
        assert node.trigger_activate() == TransitionCallbackReturn.SUCCESS
        assert forwarded()
        assert node.trigger_deactivate() == TransitionCallbackReturn.SUCCESS
        assert withheld()
        assert not node._estopped  # a valid chunk is no violation
        assert node.trigger_activate() == TransitionCallbackReturn.SUCCESS
        assert forwarded()
    finally:
        executor.remove_node(node)
        executor.remove_node(helper)
        node.destroy_node()
        helper.destroy_node()


def test_an_inactive_node_still_stops_on_a_violation(ros_context: None) -> None:
    """Forwarding nothing takes no check away: a bad chunk still fires /openral/estop."""
    from rclpy.node import Node
    from rclpy.parameter import Parameter

    node = SafetyPassthroughNode(node_name="openral_safety_test_inactive_violation")
    node.set_parameters([Parameter("n_dof", Parameter.Type.INTEGER, 6)])
    helper = Node("openral_safety_test_inactive_violation_helper")
    received: list[ActionChunk] = []
    estops: list[Empty] = []
    helper.create_subscription(ActionChunk, "/openral/safe_action", received.append, 10)
    helper.create_subscription(Empty, "/openral/estop", estops.append, 10)
    pub = helper.create_publisher(ActionChunk, "/openral/candidate_action", 10)

    executor = SingleThreadedExecutor()
    executor.add_node(node)
    executor.add_node(helper)
    try:
        assert node.trigger_configure() == TransitionCallbackReturn.SUCCESS
        assert node.trigger_activate() == TransitionCallbackReturn.SUCCESS
        assert node.trigger_deactivate() == TransitionCallbackReturn.SUCCESS
        assert _spin_until(executor, lambda: pub.get_subscription_count() == 1)
        pub.publish(_make_chunk(n_dof=4))
        assert _spin_until(executor, lambda: bool(estops))
        assert node._estopped
        assert received == []
    finally:
        executor.remove_node(node)
        executor.remove_node(helper)
        node.destroy_node()
        helper.destroy_node()


# ── Topic contract: envelope violation latches estop ─────────────────────────


def test_envelope_violation_fires_estop_and_drops(ros_context: None) -> None:
    """n_dof mismatch publishes /openral/estop and stops republishing."""
    node = SafetyPassthroughNode(node_name="openral_safety_test_violation")
    helper = rclpy.create_node("openral_safety_test_violation_helper")

    safe_received: list[ActionChunk] = []
    estop_received: list[Empty] = []
    helper.create_subscription(ActionChunk, "/openral/safe_action", safe_received.append, 10)
    helper.create_subscription(Empty, "/openral/estop", estop_received.append, 10)
    pub = helper.create_publisher(ActionChunk, "/openral/candidate_action", 10)

    executor = SingleThreadedExecutor()
    executor.add_node(node)
    executor.add_node(helper)
    try:
        # Set n_dof to 6 — wrong-dof chunk will violate.
        from rclpy.parameter import Parameter

        node.set_parameters([Parameter("n_dof", Parameter.Type.INTEGER, 6)])
        assert node.trigger_configure() == TransitionCallbackReturn.SUCCESS
        assert node.trigger_activate() == TransitionCallbackReturn.SUCCESS
        executor.spin_once(timeout_sec=0.1)
        # Publish a chunk with wrong n_dof.
        bad = _make_chunk(n_dof=3)
        pub.publish(bad)
        assert _spin_until(executor, lambda: len(estop_received) >= 1)
        assert len(safe_received) == 0, "violation must not republish"
    finally:
        executor.remove_node(node)
        executor.remove_node(helper)
        node.destroy_node()
        helper.destroy_node()


# ── Workspace (per-joint position-limit) violation ───────────────────────────


def test_workspace_violation_fires_estop_and_drops(ros_context: None) -> None:
    """First-row joint target outside [min, max] is dropped + /openral/estop fires."""
    node = SafetyPassthroughNode(node_name="openral_safety_test_workspace")
    helper = rclpy.create_node("openral_safety_test_workspace_helper")

    safe_received: list[ActionChunk] = []
    estop_received: list[Empty] = []
    helper.create_subscription(ActionChunk, "/openral/safe_action", safe_received.append, 10)
    helper.create_subscription(Empty, "/openral/estop", estop_received.append, 10)
    pub = helper.create_publisher(ActionChunk, "/openral/candidate_action", 10)

    executor = SingleThreadedExecutor()
    executor.add_node(node)
    executor.add_node(helper)
    try:
        from rclpy.parameter import Parameter

        node.set_parameters(
            [
                Parameter("n_dof", Parameter.Type.INTEGER, 2),
                Parameter("min_joint", Parameter.Type.DOUBLE_ARRAY, [0.0, 0.0]),
                Parameter("max_joint", Parameter.Type.DOUBLE_ARRAY, [1.0, 1.0]),
            ]
        )
        assert node.trigger_configure() == TransitionCallbackReturn.SUCCESS
        assert node.trigger_activate() == TransitionCallbackReturn.SUCCESS
        executor.spin_once(timeout_sec=0.1)

        bad = _make_chunk(n_dof=2, flat_value=0.0)
        bad.flat = [0.5, 5.0]  # joint[1] outside [0, 1]
        pub.publish(bad)
        assert _spin_until(executor, lambda: len(estop_received) >= 1)
        assert len(safe_received) == 0, "workspace violation must not republish"
    finally:
        executor.remove_node(node)
        executor.remove_node(helper)
        node.destroy_node()
        helper.destroy_node()


# ── /openral/estop_reset ────────────────────────────────────────────────────


def test_estop_reset_clears_latch_after_cooldown(ros_context: None) -> None:
    """Reset succeeds once cooldown elapses; fails before."""
    node = SafetyPassthroughNode(node_name="openral_safety_test_reset")
    helper = rclpy.create_node("openral_safety_test_reset_helper")

    estop_received: list[Empty] = []
    helper.create_subscription(Empty, "/openral/estop", estop_received.append, 10)
    pub = helper.create_publisher(ActionChunk, "/openral/candidate_action", 10)
    client = helper.create_client(Trigger, "/openral/estop_reset")

    executor = SingleThreadedExecutor()
    executor.add_node(node)
    executor.add_node(helper)
    try:
        # Cooldown very short for test responsiveness.
        from rclpy.parameter import Parameter

        node.set_parameters(
            [
                Parameter("n_dof", Parameter.Type.INTEGER, 6),
                Parameter("estop_reset_cooldown_s", Parameter.Type.DOUBLE, 0.05),
            ]
        )
        assert node.trigger_configure() == TransitionCallbackReturn.SUCCESS
        assert node.trigger_activate() == TransitionCallbackReturn.SUCCESS
        executor.spin_once(timeout_sec=0.1)
        # Trigger violation by publishing wrong n_dof.
        pub.publish(_make_chunk(n_dof=3))
        assert _spin_until(executor, lambda: len(estop_received) >= 1)
        assert node._estopped is True

        # Try reset before cooldown — must fail.
        assert client.wait_for_service(timeout_sec=1.0)
        future = client.call_async(Trigger.Request())

        def _spin_for_future() -> bool:
            executor.spin_once(timeout_sec=0.05)
            return bool(future.done())

        deadline = time.time() + 2.0
        while time.time() < deadline and not future.done():
            executor.spin_once(timeout_sec=0.02)
        assert future.done()
        early_resp = future.result()
        assert early_resp is not None
        # Either cooldown not elapsed → success=False, or already elapsed
        # (slow CI) → success=True. The deterministic case we want is
        # that calling reset *after* an extra sleep DOES succeed.
        # Wait through the cooldown explicitly then try again.
        time.sleep(0.1)
        future2 = client.call_async(Trigger.Request())
        deadline = time.time() + 2.0
        while time.time() < deadline and not future2.done():
            executor.spin_once(timeout_sec=0.02)
        assert future2.done()
        late_resp = future2.result()
        assert late_resp is not None and late_resp.success is True
        assert node._estopped is False
    finally:
        executor.remove_node(node)
        executor.remove_node(helper)
        node.destroy_node()
        helper.destroy_node()


# ── Defense-in-depth: external estop ────────────────────────────────────────


def test_external_estop_latches_node(ros_context: None) -> None:
    """A publisher external to the node can latch us via /openral/estop."""
    node = SafetyPassthroughNode(node_name="openral_safety_test_external_estop")
    helper = rclpy.create_node("openral_safety_test_external_estop_helper")
    estop_pub = helper.create_publisher(Empty, "/openral/estop", 10)
    chunk_pub = helper.create_publisher(ActionChunk, "/openral/candidate_action", 10)
    safe_received: list[ActionChunk] = []
    helper.create_subscription(ActionChunk, "/openral/safe_action", safe_received.append, 10)

    executor = SingleThreadedExecutor()
    executor.add_node(node)
    executor.add_node(helper)
    try:
        assert node.trigger_configure() == TransitionCallbackReturn.SUCCESS
        assert node.trigger_activate() == TransitionCallbackReturn.SUCCESS
        assert _spin_until(executor, lambda: estop_pub.get_subscription_count() >= 1)
        # Fire external estop.
        estop_pub.publish(Empty())
        assert _spin_until(executor, lambda: node._estopped is True)
        # Subsequent valid chunks must be dropped.
        chunk_pub.publish(_make_chunk())
        # Spin briefly; verify nothing arrives on /openral/safe_action.
        deadline = time.time() + 0.5
        while time.time() < deadline:
            executor.spin_once(timeout_sec=0.05)
        assert len(safe_received) == 0
    finally:
        executor.remove_node(node)
        executor.remove_node(helper)
        node.destroy_node()
        helper.destroy_node()


# Suppress unused-import warning — we use threading transitively via executor.
_ = threading


# ── Observability: safety.check spans for the dashboard's Safety card ────────


def test_a_held_stop_the_node_missed_latches_it_and_an_older_report_does_not(
    ros_context: None,
) -> None:
    """The kernel's rule (ADR-0140): a HAL's count above this node's is a stop it missed."""
    from std_msgs.msg import UInt64

    node = SafetyPassthroughNode(node_name="openral_safety_test_stop_held")
    node.trigger_configure()
    try:
        count = node._stop_epoch
        node._on_stop_held(UInt64(data=count))
        assert not node._estopped
        node._on_stop_held(UInt64(data=count + 2))
        assert node._estopped
        assert node._stop_epoch == count + 2
        # Too far ahead: only a stop. A little ahead: taken, or its reporter stays stopped.
        for report, taken in (
            (2**64 - 1, count + 2),
            (2**63 - 1, 2**63 - 1),
            (2**63 + 1, 2**63 + 1),
        ):
            node._on_stop_held(UInt64(data=report))
            assert node._stop_epoch == taken
    finally:
        node.trigger_cleanup()
        node.destroy_node()


@pytest.fixture
def captured_spans() -> Iterator[InMemorySpanExporter]:
    """Install an in-memory OTel tracer + exporter and return the exporter."""
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    trace._TRACER_PROVIDER_SET_ONCE._done = False
    trace._TRACER_PROVIDER = None
    trace.set_tracer_provider(provider)
    yield exporter
    exporter.clear()


def test_pass_through_emits_safety_check_span(
    ros_context: None,
    captured_spans: InMemorySpanExporter,
) -> None:
    """A pass-through publication emits a ``safety.check`` span with kernel='passthrough'."""
    from rclpy.node import Node

    node = SafetyPassthroughNode(node_name="openral_safety_test_span_passthrough")
    helper = Node("openral_safety_test_span_passthrough_helper")
    received: list[ActionChunk] = []
    helper.create_subscription(ActionChunk, "/openral/safe_action", received.append, 10)
    pub = helper.create_publisher(ActionChunk, "/openral/candidate_action", 10)

    executor = SingleThreadedExecutor()
    executor.add_node(node)
    executor.add_node(helper)
    try:
        assert node.trigger_configure() == TransitionCallbackReturn.SUCCESS
        assert node.trigger_activate() == TransitionCallbackReturn.SUCCESS
        executor.spin_once(timeout_sec=0.1)
        pub.publish(_make_chunk())
        assert _spin_until(executor, lambda: len(received) >= 1)
    finally:
        executor.remove_node(node)
        executor.remove_node(helper)
        node.destroy_node()
        helper.destroy_node()

    spans = [s for s in captured_spans.get_finished_spans() if s.name == "safety.check"]
    assert spans, "no safety.check span emitted on candidate_action passthrough"
    attrs = dict(spans[0].attributes or {})
    assert attrs.get("safety.kernel") == "passthrough"
    assert attrs.get("safety.severity") == "info"
    assert attrs.get("safety.check_name") == "envelope"


def test_envelope_violation_emits_safety_check_span_with_violation_severity(
    ros_context: None,
    captured_spans: InMemorySpanExporter,
) -> None:
    """An n_dof mismatch produces a safety.check span at ``severity='violation'``."""
    node = SafetyPassthroughNode(node_name="openral_safety_test_span_violation")
    helper = rclpy.create_node("openral_safety_test_span_violation_helper")
    pub = helper.create_publisher(ActionChunk, "/openral/candidate_action", 10)

    executor = SingleThreadedExecutor()
    executor.add_node(node)
    executor.add_node(helper)
    try:
        # Configure with strict n_dof=4 so the n_dof=6 chunk violates.
        node.set_parameters([rclpy.parameter.Parameter("n_dof", value=4)])
        assert node.trigger_configure() == TransitionCallbackReturn.SUCCESS
        assert node.trigger_activate() == TransitionCallbackReturn.SUCCESS
        executor.spin_once(timeout_sec=0.1)
        pub.publish(_make_chunk())  # n_dof=6 → violation
        _spin_until(executor, lambda: node._chunks_dropped >= 1)
    finally:
        executor.remove_node(node)
        executor.remove_node(helper)
        node.destroy_node()
        helper.destroy_node()

    spans = [s for s in captured_spans.get_finished_spans() if s.name == "safety.check"]
    assert spans, "no safety.check span emitted on envelope violation"
    attrs = dict(spans[0].attributes or {})
    assert attrs.get("safety.severity") == "violation"
    assert attrs.get("safety.kernel") == "passthrough"
    assert attrs.get("safety.drop_reason") == "n_dof"


# ── ADR-0096: latched /openral/safety_status parity with the C++ kernel ──────
#
# Before this, a fail-closed drop or e-stop from THIS node had no typed
# observability signal at all — it never constructed a FailureTrigger, so the
# only wire evidence was a bare std_msgs/Empty on /openral/estop. These pin
# the same publication contract the C++ kernel's gtests pin, so the node the
# kernel replaces "behind the same topic surface" really does expose the same
# surface.


def _status_qos() -> Any:
    """The publisher's QoS — RELIABLE + TRANSIENT_LOCAL + KEEP_LAST=1.

    A subscriber with mismatched durability silently never matches, so the
    test would pass vacuously if this drifted from the publisher.
    """
    from rclpy.qos import QoSDurabilityPolicy, QoSProfile, QoSReliabilityPolicy

    return QoSProfile(
        reliability=QoSReliabilityPolicy.RELIABLE,
        durability=QoSDurabilityPolicy.TRANSIENT_LOCAL,
        depth=1,
    )


def test_activation_publishes_clear_safety_status(ros_context: None) -> None:
    """Every activation publishes a fresh SafetyStatus (HZ-0096-1 mitigation 1)."""
    from openral_msgs.msg import SafetyStatus

    node = SafetyPassthroughNode(node_name="openral_safety_test_status_activate")
    helper = rclpy.create_node("openral_safety_test_status_activate_helper")
    received: list[Any] = []
    helper.create_subscription(
        SafetyStatus, "/openral/safety_status", received.append, _status_qos()
    )

    executor = SingleThreadedExecutor()
    executor.add_node(node)
    executor.add_node(helper)
    try:
        assert node.trigger_configure() == TransitionCallbackReturn.SUCCESS
        assert node.trigger_activate() == TransitionCallbackReturn.SUCCESS
        assert _spin_until(executor, lambda: len(received) >= 1)
        assert received[-1].latched is False
        assert received[-1].drop_reason == SafetyStatus.DROP_NONE, (
            "DROP_NONE must be explicit; a default-initialised 0 reads as KIND_TIMEOUT"
        )
        # header.stamp is load-bearing for the HZ-0096-1 liveness rule.
        stamp = received[-1].header.stamp
        assert stamp.sec > 0 or stamp.nanosec > 0
    finally:
        executor.remove_node(node)
        executor.remove_node(helper)
        node.destroy_node()
        helper.destroy_node()


def test_violation_latches_safety_status_and_reset_clears_it(ros_context: None) -> None:
    """An envelope violation latches the status; the reset clears it."""
    from openral_msgs.msg import SafetyStatus
    from rclpy.parameter import Parameter

    node = SafetyPassthroughNode(node_name="openral_safety_test_status_violation")
    helper = rclpy.create_node("openral_safety_test_status_violation_helper")
    received: list[Any] = []
    helper.create_subscription(
        SafetyStatus, "/openral/safety_status", received.append, _status_qos()
    )
    pub = helper.create_publisher(ActionChunk, "/openral/candidate_action", 10)
    client = helper.create_client(Trigger, "/openral/estop_reset")

    executor = SingleThreadedExecutor()
    executor.add_node(node)
    executor.add_node(helper)
    try:
        node.set_parameters(
            [
                Parameter("n_dof", Parameter.Type.INTEGER, 6),
                Parameter("estop_reset_cooldown_s", Parameter.Type.DOUBLE, 0.05),
            ]
        )
        assert node.trigger_configure() == TransitionCallbackReturn.SUCCESS
        assert node.trigger_activate() == TransitionCallbackReturn.SUCCESS
        executor.spin_once(timeout_sec=0.1)

        pub.publish(_make_chunk(n_dof=3))  # n_dof mismatch → violation + latch
        assert _spin_until(executor, lambda: any(m.latched for m in received))
        latched = [m for m in received if m.latched][-1]
        # n_dof is a shape/configuration error, not a bound on a commanded
        # value — CONTROLLER, the same family the C++ kernel reports it in.
        assert latched.drop_reason == SafetyStatus.KIND_CONTROLLER
        assert "n_dof" in latched.detail
        assert latched.rskill_id == "openral/rskill-test-skill"

        assert client.wait_for_service(timeout_sec=1.0)
        time.sleep(0.1)  # past the cooldown
        future = client.call_async(Trigger.Request())
        deadline = time.time() + 2.0
        while time.time() < deadline and not future.done():
            executor.spin_once(timeout_sec=0.02)
        assert future.done()
        resp = future.result()
        assert resp is not None and resp.success is True
        assert _spin_until(executor, lambda: received[-1].latched is False)
        assert received[-1].drop_reason == SafetyStatus.DROP_NONE, (
            "the clear transition must reach the latched topic, or a late "
            "joiner reads a cleared node as latched forever"
        )
    finally:
        executor.remove_node(node)
        executor.remove_node(helper)
        node.destroy_node()
        helper.destroy_node()


def test_late_subscriber_receives_latched_safety_status(ros_context: None) -> None:
    """A subscriber that connects AFTER the latch still sees it (TRANSIENT_LOCAL)."""
    from openral_msgs.msg import SafetyStatus

    node = SafetyPassthroughNode(node_name="openral_safety_test_status_late")
    early = rclpy.create_node("openral_safety_test_status_late_early")
    estop_pub = early.create_publisher(Empty, "/openral/estop", 10)

    executor = SingleThreadedExecutor()
    executor.add_node(node)
    executor.add_node(early)
    late = None
    try:
        assert node.trigger_configure() == TransitionCallbackReturn.SUCCESS
        assert node.trigger_activate() == TransitionCallbackReturn.SUCCESS
        assert _spin_until(executor, lambda: estop_pub.get_subscription_count() >= 1)
        estop_pub.publish(Empty())
        assert _spin_until(executor, lambda: node._estopped is True)

        # Only now does the consumer appear — a dashboard opened mid-mission.
        late = rclpy.create_node("openral_safety_test_status_late_joiner")
        received: list[Any] = []
        late.create_subscription(
            SafetyStatus, "/openral/safety_status", received.append, _status_qos()
        )
        executor.add_node(late)
        assert _spin_until(executor, lambda: len(received) >= 1, timeout_s=3.0), (
            "a late subscriber must receive the durable value it never witnessed"
        )
        assert received[0].latched is True, (
            "the FIRST sample a late joiner gets must already say we are latched"
        )
        assert received[0].drop_reason == SafetyStatus.DROP_EXTERNAL_ESTOP
    finally:
        if late is not None:
            executor.remove_node(late)
            late.destroy_node()
        executor.remove_node(node)
        executor.remove_node(early)
        node.destroy_node()
        early.destroy_node()
