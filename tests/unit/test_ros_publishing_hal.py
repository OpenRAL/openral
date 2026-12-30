"""Unit tests for ``openral_runner.ROSPublishingHAL``.

Replaces a motor-driving HAL with a publisher of ``openral_msgs/ActionChunk`` on
``/openral/candidate_action``, behind the same ``HAL`` contract.

Two tiers (mirrors ``tests/unit/test_diagnostics_heartbeat.py``):

* **Construction / validation** — no rclpy. Read/send before connect raise typed
  errors; chunk-row → flat serialisation respects the row-major contract.
* **Live publish/subscribe** — rclpy-gated. Real adapter on a real ``LifecycleNode``,
  publishes an ``Action``, asserts the ``ActionChunk`` fields on a live subscriber.

Per CLAUDE.md §1.11 — no mocks; real Pydantic schemas, real ``RobotDescription`` fixture.
"""

from __future__ import annotations

import threading
import time

import pytest
from openral_core import (
    Action,
    ControlMode,
    EmbodimentKind,
    JointSpec,
    JointState,
    JointType,
    RobotCapabilities,
    RobotDescription,
    SafetyEnvelope,
)
from openral_core.exceptions import (
    ROSConfigError,
    ROSEStopRequested,
    ROSPerceptionStale,
    ROSRuntimeError,
)
from openral_runner.ros_publishing_hal import ROSPublishingHAL, _row_major_flatten


def _so100_like_description() -> RobotDescription:
    """Real ``RobotDescription`` with six revolute joints (SO-100-shaped)."""
    joints = [
        JointSpec(
            name=f"j{i}",
            joint_type=JointType.REVOLUTE,
            parent_link=f"link_{i}",
            child_link=f"link_{i + 1}",
        )
        for i in range(6)
    ]
    return RobotDescription(
        name="so100_test",
        embodiment_kind=EmbodimentKind.MANIPULATOR,
        joints=joints,
        capabilities=RobotCapabilities(
            supported_control_modes=[ControlMode.JOINT_POSITION],
        ),
        safety=SafetyEnvelope(),
    )


# ── Construction / validation (no rclpy) ─────────────────────────────────────


def test_row_major_flatten_handles_none_and_empty() -> None:
    """``_row_major_flatten`` returns [] for None / empty inputs."""
    assert _row_major_flatten(None) == []
    assert _row_major_flatten([]) == []


def test_row_major_flatten_row_major_order() -> None:
    """The flat array preserves row-major chunk ordering."""
    rows = [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]
    assert _row_major_flatten(rows) == [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]


def test_read_state_before_connect_raises() -> None:
    """The HAL Protocol mandates a connect/read sequence."""

    class _StubNode:
        """Constructor never touches the node — safe to use a stub."""

    hal = ROSPublishingHAL(
        node=_StubNode(),
        description=_so100_like_description(),
    )
    with pytest.raises(ROSRuntimeError, match=r"before connect"):
        hal.read_state()


def test_send_action_before_connect_raises() -> None:
    """Same as ``read_state``: connect must precede send."""

    class _StubNode:
        pass

    hal = ROSPublishingHAL(
        node=_StubNode(),
        description=_so100_like_description(),
    )
    action = Action(
        control_mode=ControlMode.JOINT_POSITION,
        horizon=1,
        joint_targets=[[0.0] * 6],
    )
    with pytest.raises(ROSRuntimeError, match=r"before connect"):
        hal.send_action(action)


def test_read_state_rejects_stale_joint_state() -> None:
    """A cached frame cannot keep a disconnected joint-state stream alive."""

    class _StubNode:
        pass

    hal = ROSPublishingHAL(
        node=_StubNode(),
        description=_so100_like_description(),
        joint_state_staleness_limit_s=0.01,
    )
    hal._connected = True
    hal._on_joint_state(
        JointState(
            name=[f"j{i}" for i in range(6)],
            position=[0.0] * 6,
            stamp_ns=time.time_ns(),
        )
    )
    assert hal.read_state().position == [0.0] * 6
    hal._last_state_received_s -= 0.02
    with pytest.raises(ROSPerceptionStale, match=r"Joint state is .*\(limit 0.01 s\)"):
        hal.read_state()


def test_estop_raises_typed() -> None:
    """``estop()`` raises the canonical ``ROSEStopRequested``."""

    class _StubNode:
        pass

    hal = ROSPublishingHAL(
        node=_StubNode(),
        description=_so100_like_description(),
    )
    with pytest.raises(ROSEStopRequested):
        hal.estop()


# ── Live publish/subscribe (rclpy-gated) ─────────────────────────────────────


def _rclpy_available() -> bool:
    """True iff rclpy + openral_msgs + sensor_msgs are importable."""
    try:
        import openral_msgs.msg  # noqa: F401
        import rclpy
        import rclpy.lifecycle  # noqa: F401
        import sensor_msgs.msg  # noqa: F401
    except ImportError:
        return False
    return True


@pytest.mark.skipif(
    not _rclpy_available(),
    reason="rclpy / openral_msgs / sensor_msgs not on PYTHONPATH; "
    "source a ROS 2 install + colcon-build openral_msgs to run live tests",
)
def test_publish_action_chunk_round_trip() -> None:
    """Real Action → ROSPublishingHAL → /openral/candidate_action subscriber."""
    import rclpy
    from openral_msgs.msg import ActionChunk
    from rclpy.lifecycle import LifecycleNode

    rclpy.init()
    received: list[ActionChunk] = []
    host: LifecycleNode | None = None
    sub_node = None
    try:
        host = LifecycleNode("openral_ros_publishing_hal_test")
        sub_node = rclpy.create_node("openral_ros_publishing_hal_test_sub")
        sub_node.create_subscription(
            ActionChunk,
            "/openral/candidate_action",
            received.append,
            1,
        )

        hal = ROSPublishingHAL(
            node=host,
            description=_so100_like_description(),
            skill_id_getter=lambda: "openral/test-skill",
            skill_revision_getter=lambda: "rev-1",
        )
        hal.connect()

        deadline = time.monotonic() + 1.0
        action = Action(
            control_mode=ControlMode.JOINT_POSITION,
            horizon=2,
            joint_targets=[[0.1, 0.2, 0.3, 0.4, 0.5, 0.6], [0.2] * 6],
            ee_name="tool0",
            frame_id="base_link",
            confidence=0.9,
        )
        # Spin briefly to let discovery complete.
        while time.monotonic() < deadline and not received:
            hal.send_action(action)
            rclpy.spin_once(host, timeout_sec=0.02)
            rclpy.spin_once(sub_node, timeout_sec=0.02)

        assert received, "no ActionChunk received within 1 s"
        chunk = received[0]
        assert int(chunk.n_dof) == 6
        assert int(chunk.horizon) == 2
        assert list(chunk.flat) == pytest.approx(
            [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.2, 0.2, 0.2, 0.2, 0.2, 0.2]
        )
        assert chunk.rskill_id == "openral/test-skill"
        assert chunk.rskill_revision == "rev-1"
        assert chunk.ee_name == "tool0"
        assert chunk.frame_id == "base_link"
        # control_mode == 0 (JOINT_POSITION) per the _CONTROL_MODE_TO_UINT8 map.
        assert int(chunk.control_mode) == 0
        # No active OTel context → empty trace_id (no fabrication).
        assert chunk.trace_id == ""

        received.clear()
        cartesian = Action(
            control_mode=ControlMode.CARTESIAN_DELTA,
            cartesian_delta=[(-0.176, 0.095, -0.309, 0.0, 0.013, 0.104)],
            cartesian_delta_scale=(0.05, 0.05, 0.05, 0.5, 0.5, 0.5),
            ee_name="tool0",
            frame_id="base_link",
        )
        deadline = time.monotonic() + 1.0
        while time.monotonic() < deadline and not received:
            hal.send_action(cartesian)
            rclpy.spin_once(host, timeout_sec=0.02)
            rclpy.spin_once(sub_node, timeout_sec=0.02)
        assert received, "no scaled Cartesian ActionChunk received within 1 s"
        assert cartesian.cartesian_delta is not None
        assert cartesian.cartesian_delta_scale is not None
        assert list(received[0].flat) == pytest.approx(list(cartesian.cartesian_delta[0]))
        assert list(received[0].cartesian_delta_scale) == pytest.approx(
            list(cartesian.cartesian_delta_scale)
        )

        hal.disconnect()
    finally:
        if sub_node is not None:
            sub_node.destroy_node()
        if host is not None:
            host.destroy_node()
        rclpy.shutdown()


@pytest.mark.skipif(
    not _rclpy_available(),
    reason="rclpy / openral_msgs / std_msgs not on PYTHONPATH",
)
def test_grouped_action_waits_for_real_applied_ack() -> None:
    """The final slot blocks until an ActionApplied ROS message arrives."""
    from std_msgs.msg import UInt64

    class _StubNode:
        pass

    hal = ROSPublishingHAL(
        node=_StubNode(),
        description=_so100_like_description(),
    )
    first = Action(
        control_mode=ControlMode.JOINT_POSITION,
        joint_targets=[[0.0] * 6],
        tick_index=7,
        tick_group_size=2,
    )
    second = first.model_copy(update={"joint_targets": [[0.1] * 6]})
    hal._wait_for_group_applied(first)

    def _ack_after_delay() -> None:
        time.sleep(0.05)
        ack = UInt64()
        ack.data = 7
        hal._on_action_applied(ack)

    ack_thread = threading.Thread(target=_ack_after_delay)
    ack_thread.start()
    started = time.monotonic()
    hal._wait_for_group_applied(second)
    elapsed = time.monotonic() - started
    ack_thread.join(timeout=1.0)
    assert elapsed >= 0.04

    hal.begin_goal()
    next_first = first.model_copy(update={"tick_index": 8})
    next_second = second.model_copy(update={"tick_index": 8})
    hal._wait_for_group_applied(next_first)

    def _ack_next_goal() -> None:
        time.sleep(0.05)
        ack = UInt64()
        ack.data = 8
        hal._on_action_applied(ack)

    next_ack_thread = threading.Thread(target=_ack_next_goal)
    next_ack_thread.start()
    started = time.monotonic()
    hal._wait_for_group_applied(next_second)
    elapsed = time.monotonic() - started
    next_ack_thread.join(timeout=1.0)
    assert elapsed >= 0.04


@pytest.mark.skipif(
    not _rclpy_available(),
    reason="rclpy / openral_msgs / std_msgs not on PYTHONPATH",
)
def test_single_action_waits_for_real_applied_ack() -> None:
    """A one-slot SO-101-style tick waits for the HAL's application ack."""
    from std_msgs.msg import UInt64

    class _StubNode:
        pass

    hal = ROSPublishingHAL(
        node=_StubNode(),
        description=_so100_like_description(),
    )
    action = Action(
        control_mode=ControlMode.JOINT_POSITION,
        joint_targets=[[0.0] * 6],
        tick_index=9,
    )

    def _ack_after_delay() -> None:
        time.sleep(0.05)
        hal._on_action_applied(UInt64(data=9))

    ack_thread = threading.Thread(target=_ack_after_delay)
    ack_thread.start()
    started = time.monotonic()
    hal._wait_for_group_applied(action)
    elapsed = time.monotonic() - started
    ack_thread.join(timeout=1.0)
    assert elapsed >= 0.04


def test_single_action_ack_timeout_is_bounded() -> None:
    """A dead HAL stops a single-slot rollout at the configured deadline."""

    class _StubNode:
        pass

    hal = ROSPublishingHAL(
        node=_StubNode(),
        description=_so100_like_description(),
        action_applied_timeout_s=0.01,
    )
    action = Action(
        control_mode=ControlMode.JOINT_POSITION,
        joint_targets=[[0.0] * 6],
        tick_index=10,
    )
    with pytest.raises(ROSRuntimeError, match=r"action tick 10 was not applied within 0.01 s"):
        hal._wait_for_group_applied(action)


def test_a_kernel_drop_ends_the_apply_wait_with_its_typed_reason() -> None:
    """A fail-closed drop latches nothing and the dropped tick is never applied: the wait ends
    at the drop, naming it (r10dr_on1), instead of running out its timeout (Spark
    ``bkB_on_rs_08``, 2026-11-02: 8 s on an advisory place refusal).

    A stale kernel input raises ``ROSPerceptionStale``, the type the runner's getter names; the
    getter is asked about that tick, and when it was published.
    """

    class _StubNode:
        pass

    seen: list[tuple[float, int]] = []

    def _drop(since: float, tick: int) -> tuple[str, type[Exception]] | None:
        seen.append((since, tick))
        return "/openral/safety_status:drop_voxel_unavailable (voxel_stale)", ROSPerceptionStale

    hal = ROSPublishingHAL(
        node=_StubNode(),
        description=_so100_like_description(),
        action_applied_timeout_s=30.0,
        drop_reason_getter=_drop,
    )
    action = Action(
        control_mode=ControlMode.JOINT_POSITION, joint_targets=[[0.0] * 6], tick_index=73
    )
    hal._tick_published_at = published = time.monotonic()  # what send_action stamps
    t0 = time.monotonic()
    with pytest.raises(
        ROSPerceptionStale, match=r"tick 73 was not applied \(kernel dropped it: .*voxel_stale"
    ):
        hal._wait_for_group_applied(action)
    assert time.monotonic() - t0 < 1.0, "not the 30 s timeout"
    assert seen == [(published, 73)]


def test_a_refusal_the_goal_outlives_skips_the_tick() -> None:
    """``payload_world``: the tick is refused, the arm holds, the skill's next tick goes out."""

    class _StubNode:
        pass

    hal = ROSPublishingHAL(
        node=_StubNode(),
        description=_so100_like_description(),
        action_applied_timeout_s=30.0,
        drop_reason_getter=lambda _since, _tick: ("/openral/safety_status:payload_world", None),
    )
    action = Action(
        control_mode=ControlMode.JOINT_POSITION, joint_targets=[[0.0] * 6], tick_index=75
    )
    hal._tick_published_at = time.monotonic()
    t0 = time.monotonic()
    hal._wait_for_group_applied(action)  # returns: no raise
    assert time.monotonic() - t0 < 1.0, "not the 30 s timeout"


def test_a_run_of_refused_slot_groups_is_known_until_a_tick_is_applied() -> None:
    """Only a group can lose one slot and leave a simulated HAL waiting (openral-pro#131)."""
    from types import SimpleNamespace

    hal = ROSPublishingHAL(
        node=SimpleNamespace(),
        description=_so100_like_description(),
        action_applied_timeout_s=30.0,
        drop_reason_getter=lambda _since, _tick: ("payload_world", None),
    )

    def _tick(tick: int, slots: int) -> None:
        hal._tick_published_at = float(tick)
        for _ in range(slots):
            hal._wait_for_group_applied(
                Action(
                    control_mode=ControlMode.JOINT_POSITION,
                    joint_targets=[[0.0] * 6],
                    tick_index=tick,
                    tick_group_size=slots,
                )
            )

    _tick(1, 1)
    assert hal.refused_run is None
    _tick(2, 2)
    _tick(3, 2)
    assert hal.refused_run == (2.0, 3), "from the first refused group to the newest"
    hal._on_action_applied(SimpleNamespace(data=4))
    _tick(4, 2)
    assert hal.refused_run is None
    _tick(5, 2)
    hal.begin_goal()
    assert hal.refused_run is None


def test_with_no_drop_reported_the_apply_wait_times_out_as_a_runtime_error() -> None:
    class _StubNode:
        pass

    hal = ROSPublishingHAL(
        node=_StubNode(),
        description=_so100_like_description(),
        action_applied_timeout_s=0.01,
        drop_reason_getter=lambda _since, _tick: None,
    )
    action = Action(
        control_mode=ControlMode.JOINT_POSITION, joint_targets=[[0.0] * 6], tick_index=74
    )
    with pytest.raises(ROSRuntimeError, match=r"tick 74 was not applied within 0.01 s"):
        hal._wait_for_group_applied(action)


@pytest.mark.skipif(
    not _rclpy_available(),
    reason="rclpy / openral_msgs / std_msgs not on PYTHONPATH",
)
def test_hal_lifecycle_publishes_single_action_ack() -> None:
    """The HAL-side bridge acknowledges a singleton after send_action returns."""
    import rclpy
    from openral_hal.lifecycle import HALLifecycleNodeBase
    from rclpy.lifecycle import LifecycleNode
    from std_msgs.msg import UInt64

    rclpy.init()
    node: HALLifecycleNodeBase | None = None
    peer: LifecycleNode | None = None
    try:
        node = HALLifecycleNodeBase("openral_single_action_ack_test")
        peer = LifecycleNode("openral_single_action_ack_peer")
        topic = "/openral/test/action_applied"
        received: list[int] = []
        node._action_applied_pub = node.create_publisher(UInt64, topic, 1)
        peer.create_subscription(UInt64, topic, lambda msg: received.append(int(msg.data)), 1)

        deadline = time.monotonic() + 1.0
        while time.monotonic() < deadline and node.count_subscribers(topic) == 0:
            rclpy.spin_once(node, timeout_sec=0.01)
            rclpy.spin_once(peer, timeout_sec=0.01)
        assert node.count_subscribers(topic) == 1

        node._publish_action_applied_if_complete(
            Action(
                control_mode=ControlMode.JOINT_POSITION,
                joint_targets=[[0.0] * 6],
                tick_index=11,
            )
        )
        deadline = time.monotonic() + 1.0
        while time.monotonic() < deadline and not received:
            rclpy.spin_once(peer, timeout_sec=0.02)
        assert received == [11]
    finally:
        if peer is not None:
            peer.destroy_node()
        if node is not None:
            node.destroy_node()
        rclpy.shutdown()


@pytest.mark.skipif(
    not _rclpy_available(),
    reason="rclpy / openral_msgs / std_msgs not on PYTHONPATH",
)
def test_hal_lifecycle_acks_a_restarted_runners_tick_one() -> None:
    """The ack follows the HAL's tick rule (hazard log Entry 036).

    The HAL adopts tick 1 above a watermark of 1 (a restarted runner); an ack
    that stayed monotonic would never report it, and the new runner would
    time out waiting on tick 1. A replayed tick is still not re-acked.
    """
    import rclpy
    from openral_hal.lifecycle import HALLifecycleNodeBase
    from rclpy.lifecycle import LifecycleNode
    from std_msgs.msg import UInt64

    rclpy.init()
    node: HALLifecycleNodeBase | None = None
    peer: LifecycleNode | None = None
    try:
        node = HALLifecycleNodeBase("openral_restart_ack_test")
        peer = LifecycleNode("openral_restart_ack_peer")
        topic = "/openral/test/action_applied_restart"
        received: list[int] = []
        node._action_applied_pub = node.create_publisher(UInt64, topic, 10)
        peer.create_subscription(UInt64, topic, lambda msg: received.append(int(msg.data)), 10)

        deadline = time.monotonic() + 1.0
        while time.monotonic() < deadline and node.count_subscribers(topic) == 0:
            rclpy.spin_once(node, timeout_sec=0.01)
            rclpy.spin_once(peer, timeout_sec=0.01)
        assert node.count_subscribers(topic) == 1

        for tick in (7, 5, 7, 1, 1, 2):
            node._publish_action_applied_if_complete(
                Action(
                    control_mode=ControlMode.JOINT_POSITION,
                    joint_targets=[[0.0] * 6],
                    tick_index=tick,
                )
            )
        deadline = time.monotonic() + 1.0
        while time.monotonic() < deadline and len(received) < 3:
            rclpy.spin_once(peer, timeout_sec=0.02)
        rclpy.spin_once(peer, timeout_sec=0.1)
        assert received == [7, 1, 2]
    finally:
        if peer is not None:
            peer.destroy_node()
        if node is not None:
            node.destroy_node()
        rclpy.shutdown()


@pytest.mark.skipif(
    not _rclpy_available(),
    reason="rclpy / openral_msgs / std_msgs not on PYTHONPATH",
)
def test_hal_lifecycle_ack_renumbers_only_for_a_new_runner_session() -> None:
    """With a runner session id the ack follows ``TickWatermark`` exactly.

    The same session's tick 1 is a replay (no re-ack); a new session's tick 1
    is acked once its action completed, and the counter continues from there.
    """
    import rclpy
    from openral_hal.lifecycle import HALLifecycleNodeBase
    from rclpy.lifecycle import LifecycleNode
    from std_msgs.msg import UInt64

    rclpy.init()
    node: HALLifecycleNodeBase | None = None
    peer: LifecycleNode | None = None
    try:
        node = HALLifecycleNodeBase("openral_session_ack_test")
        peer = LifecycleNode("openral_session_ack_peer")
        topic = "/openral/test/action_applied_session"
        received: list[int] = []
        node._action_applied_pub = node.create_publisher(UInt64, topic, 10)
        peer.create_subscription(UInt64, topic, lambda msg: received.append(int(msg.data)), 10)

        deadline = time.monotonic() + 1.0
        while time.monotonic() < deadline and node.count_subscribers(topic) == 0:
            rclpy.spin_once(node, timeout_sec=0.01)
            rclpy.spin_once(peer, timeout_sec=0.01)
        assert node.count_subscribers(topic) == 1

        for tick, session in ((7, 0xA), (1, 0xA), (5, 0xA), (1, 0xB), (1, 0xB), (2, 0xB)):
            node._publish_action_applied_if_complete(
                Action(
                    control_mode=ControlMode.JOINT_POSITION,
                    joint_targets=[[0.0] * 6],
                    tick_index=tick,
                    runner_session_id=session,
                )
            )
        deadline = time.monotonic() + 1.0
        while time.monotonic() < deadline and len(received) < 3:
            rclpy.spin_once(peer, timeout_sec=0.02)
        rclpy.spin_once(peer, timeout_sec=0.1)
        assert received == [7, 1, 2]
    finally:
        if peer is not None:
            peer.destroy_node()
        if node is not None:
            node.destroy_node()
        rclpy.shutdown()


@pytest.mark.skipif(
    not _rclpy_available(),
    reason="rclpy / openral_msgs not on PYTHONPATH",
)
def test_runner_session_id_round_trips_through_the_real_idl() -> None:
    """Encoder -> ``openral_msgs/ActionChunk`` -> ``decode_action_chunk`` keeps the id.

    The full uint64 range survives (the runner draws 64 random bits).
    """
    from openral_hal.lifecycle import decode_action_chunk

    class _StubNode:
        pass

    session = 2**64 - 1
    hal = ROSPublishingHAL(
        node=_StubNode(),
        description=_so100_like_description(),
        tick_index_getter=lambda: 5,
        runner_session_id=session,
    )
    chunk = hal._action_to_chunk(
        Action(control_mode=ControlMode.JOINT_POSITION, joint_targets=[[0.1] * 6])
    )
    assert chunk.runner_session_id == session  # type: ignore[attr-defined]  # reason: rosidl class
    decoded = decode_action_chunk(chunk)
    assert isinstance(decoded, Action)
    assert (decoded.tick_index, decoded.runner_session_id) == (5, session)


def test_runner_session_id_must_fit_the_uint64_wire_field() -> None:
    class _StubNode:
        pass

    with pytest.raises(ROSConfigError, match="uint64"):
        ROSPublishingHAL(
            node=_StubNode(),
            description=_so100_like_description(),
            runner_session_id=2**64,
        )


@pytest.mark.skipif(
    not _rclpy_available(),
    reason="rclpy / sensor_msgs not on PYTHONPATH",
)
def test_read_state_caches_joint_states() -> None:
    """A publisher on /joint_states fills the adapter's cached read_state."""
    import rclpy
    from rclpy.lifecycle import LifecycleNode
    from sensor_msgs.msg import JointState as RosJointState

    rclpy.init()
    host: LifecycleNode | None = None
    pub_node = None
    try:
        host = LifecycleNode("openral_ros_publishing_hal_test_state")
        hal = ROSPublishingHAL(
            node=host,
            description=_so100_like_description(),
        )
        hal.connect()
        # Before any /joint_states arrives, read_state must raise.
        with pytest.raises(ROSRuntimeError, match=r"no /joint_states"):
            hal.read_state()

        pub_node = rclpy.create_node("openral_ros_publishing_hal_test_state_pub")
        pub = pub_node.create_publisher(RosJointState, "/joint_states", 5)

        msg = RosJointState()
        msg.name = [f"j{i}" for i in range(6)]
        msg.position = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]
        msg.velocity = [0.0] * 6
        msg.effort = [0.0] * 6

        deadline = time.monotonic() + 1.0
        while time.monotonic() < deadline:
            pub.publish(msg)
            rclpy.spin_once(host, timeout_sec=0.02)
            rclpy.spin_once(pub_node, timeout_sec=0.02)
            try:
                state = hal.read_state()
                # First successful read — assert and break.
                assert list(state.position) == pytest.approx([0.0, 0.1, 0.2, 0.3, 0.4, 0.5])
                break
            except ROSRuntimeError:
                continue
        else:
            pytest.fail("read_state never returned a cached state within 1 s")

        hal.disconnect()
    finally:
        if pub_node is not None:
            pub_node.destroy_node()
        if host is not None:
            host.destroy_node()
        rclpy.shutdown()


@pytest.mark.skipif(
    not _rclpy_available(),
    reason="rclpy / openral_msgs not on PYTHONPATH",
)
def test_send_action_rejects_unsupported_control_mode() -> None:
    """cartesian_delta/twist, body_twist, gripper, composite_mode are wired onto
    ActionChunk; cartesian_pose, foot_placement, dex_hand_joint remain unserialised.
    """
    import rclpy
    from rclpy.lifecycle import LifecycleNode

    rclpy.init()
    host: LifecycleNode | None = None
    try:
        host = LifecycleNode("openral_ros_publishing_hal_test_modes")
        hal = ROSPublishingHAL(
            node=host,
            description=_so100_like_description(),
        )
        hal.connect()

        action = Action(control_mode=ControlMode.CARTESIAN_POSE, horizon=1)
        with pytest.raises(ROSConfigError, match=r"does not serialise"):
            hal.send_action(action)

        hal.disconnect()
    finally:
        if host is not None:
            host.destroy_node()
        rclpy.shutdown()


@pytest.mark.skipif(
    not _rclpy_available(),
    reason="rclpy / openral_msgs / std_msgs not on PYTHONPATH",
)
def test_a_barrier_release_between_the_check_and_the_deferral_is_not_lost() -> None:
    """Review finding: the node checked ``attachment_action_ack_ready`` and only then stored
    the deferred tick. A vision-bridge barrier release on the proprio thread between the two
    notified a deferred tick of 0 — nothing — and the tick was never acked (an 8 s goal
    abort). The interleaving is forced deterministically: the release lands right after the
    readiness check read "not ready". The tick must still be acked, exactly once."""
    import rclpy
    from openral_hal.lifecycle import HALLifecycleNodeBase
    from openral_hal.vision_attachment_bridge import (
        VisionAttachmentBridge,
        VisionAttachmentConfig,
    )
    from rclpy.lifecycle import LifecycleNode
    from std_msgs.msg import UInt64

    rclpy.init()
    node: HALLifecycleNodeBase | None = None
    peer: LifecycleNode | None = None
    try:
        node = HALLifecycleNodeBase("openral_lost_wakeup_ack_test")
        peer = LifecycleNode("openral_lost_wakeup_ack_peer")
        topic = "/openral/test/action_applied_lost_wakeup"
        received: list[int] = []
        node._action_applied_pub = node.create_publisher(UInt64, topic, 10)
        peer.create_subscription(UInt64, topic, lambda msg: received.append(int(msg.data)), 10)
        deadline = time.monotonic() + 1.0
        while time.monotonic() < deadline and node.count_subscribers(topic) == 0:
            rclpy.spin_once(node, timeout_sec=0.01)
            rclpy.spin_once(peer, timeout_sec=0.01)
        assert node.count_subscribers(topic) == 1

        robot = RobotDescription.from_yaml("robots/openarm/robot.yaml")
        bridge = VisionAttachmentBridge(
            None,
            robot,
            on_perception_ready=node._on_attachment_perception_ready,
            config=VisionAttachmentConfig(camera="head_zed"),
        )
        leg = bridge._legs[0]
        leg.pending = True  # a SegmentInView round trip holds the barrier
        node._vision_attachment = bridge
        ready = bridge.attachment_action_ack_ready

        def check_then_release() -> bool:
            settled = ready()
            if leg.pending:
                bridge._release_barrier(leg)  # the proprio thread's release, in the window
            return settled

        bridge.attachment_action_ack_ready = check_then_release  # type: ignore[method-assign]  # reason: forces the interleaving
        node._publish_action_applied_if_complete(
            Action(
                control_mode=ControlMode.JOINT_POSITION,
                joint_targets=[[0.0] * 16],
                tick_index=3,
            )
        )
        deadline = time.monotonic() + 1.0
        while time.monotonic() < deadline and not received:
            rclpy.spin_once(peer, timeout_sec=0.02)
        assert received == [3], "the deferred tick was stranded"
        node._on_attachment_perception_ready()  # a late duplicate notify: no second ack
        rclpy.spin_once(peer, timeout_sec=0.1)
        assert received == [3], "the tick was acked twice"
        assert node._deferred_action_applied_tick == 0
    finally:
        if peer is not None:
            peer.destroy_node()
        if node is not None:
            node.destroy_node()
        rclpy.shutdown()
