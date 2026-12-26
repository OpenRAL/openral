"""Every sim HAL heartbeats a fresh, empty attachment set until something is attached.

The deploy launch enables the kernel's attached-payload check for every
sim robot with collision capsules, and that check is fail-closed on a payload
it cannot verify — including one it has never heard about: a world state
whose ``attachment_stamp_ns`` is still 0 is unverifiable, so every joint
chunk is dropped as ``attached_overflow``. Before anything is attached,
"nothing attached, fresh" is the exact truth, and saying so is what lets the
kernel certify its motion. Seen on the OpenArm twin (lab Orin, 2026-09-22):
zero publishers on ``/openral/attachment_state`` and not one joint chunk
reached the arm. Since #683 every twin has the attachment API too, so the
attachment staging subscription is open beside the heartbeat; since #754 the
MuJoCo evidence tracker (and with it the declaration subscriptions) arms on
each of these robots' twins.

Real ``SimSensorBridge`` on a real rclpy node against real MuJoCo twins of
three different robots, so the guarantee is the bridge's, not one HAL's. Each
twin is built the way deploy builds it (``MujocoArmHAL.from_description`` on
the robot's manifest): the HALs' in-code description constants declare no
``role: gripper`` joint, so the tracker refuses them and the bridge withdraws
the stream (#752).
"""

from __future__ import annotations

import contextlib
import os
import time
from collections.abc import Callable
from typing import Any

import pytest

_LIVE_ROS = bool(os.getenv("OPENRAL_TEST_ROS_LIVE"))
_LIVE_ROS_REASON = (
    "live rclpy node construction — set OPENRAL_TEST_ROS_LIVE=1 in a clean shell "
    "(no torch import) and source install/setup.bash first."
)


def _twin(robot: str) -> Any:
    """``robots/<robot>/robot.yaml``'s MuJoCo twin, as ``resolve_hal`` builds it in deploy sim."""
    from pathlib import Path

    from openral_core import RobotDescription
    from openral_hal._mujoco_arm import MujocoArmHAL

    repo = Path(__file__).resolve().parents[2]
    desc = RobotDescription.from_yaml(str(repo / "robots" / robot / "robot.yaml"))
    return MujocoArmHAL.from_description(desc, gravity_enabled=False)


def _openarm() -> Any:
    return _twin("openarm")


def _so100() -> Any:
    return _twin("so100_follower")


def _franka() -> Any:
    return _twin("franka_panda")


def _sim_attached_tabletop() -> Any:
    """A HAL WITH the attachment API: ``SimAttachedHAL`` over the real tabletop_push scene."""
    from pathlib import Path

    from openral_core import RobotDescription
    from openral_hal.sim_attached import SimAttachedHAL
    from openral_hal.sim_bringup import build_sim_env_from_yaml

    repo = Path(__file__).resolve().parents[2]
    desc = RobotDescription.from_yaml(str(repo / "robots" / "so101_follower" / "robot.yaml"))
    env, seed = build_sim_env_from_yaml(str(repo / "scenes" / "sim" / "tabletop_cube_push.yaml"))
    return SimAttachedHAL(env, desc, env_reset_seed=seed)


@pytest.mark.skipif(not _LIVE_ROS, reason=_LIVE_ROS_REASON)
@pytest.mark.parametrize(
    "make_hal", [_openarm, _sim_attached_tabletop], ids=["twin", "scene_attached"]
)
def test_the_heartbeat_yields_to_another_attachment_authority(make_hal: Callable[[], Any]) -> None:
    """``attachment_heartbeat=False``: no publisher, no timer, nothing on the latched topic.

    The HAL node's vision attachment leg publishes revisions on the same
    TRANSIENT_LOCAL topic; a revision-0 heartbeat beside it would move the
    aggregator's attachment revision backwards on every timer tick. That holds
    for a HAL with the attachment API too (``SimAttachedHAL``, the Isaac and
    scene-attached path): it used to keep its publisher, so the leg's set and
    grasp/place declarations alternated with this bridge's empty snapshot.
    """
    rclpy = pytest.importorskip("rclpy")

    from openral_hal.sim_sensor_bridge import SimSensorBridge
    from rclpy.node import Node

    hal = make_hal()
    rclpy.init()
    try:
        node = Node("test_attachment_heartbeat_yields")
        try:
            hal.connect()
            bridge = SimSensorBridge(
                node, hal, hal.description, viewer_enabled=False, attachment_heartbeat=False
            )
            try:
                bridge.setup()
                assert bridge._attachment_pub is None
                assert bridge._attachment_timer is None
                assert node.count_publishers("/openral/attachment_state") == 0
            finally:
                bridge.teardown()
                hal.disconnect()
        finally:
            node.destroy_node()
    finally:
        rclpy.try_shutdown()


@pytest.mark.parametrize(
    "make_hal", [_openarm, _so100, _franka], ids=["openarm_v2", "so100", "franka_panda"]
)
def test_a_twin_heartbeats_an_empty_fresh_set(
    make_hal: Callable[[], Any],
) -> None:
    rclpy = pytest.importorskip("rclpy")
    pytest.importorskip("openral_msgs.msg", reason="openral_msgs is not built in this env")

    from openral_hal.sim_sensor_bridge import SimSensorBridge
    from openral_msgs.msg import AttachmentState
    from rclpy.node import Node
    from rclpy.qos import QoSDurabilityPolicy, QoSProfile, QoSReliabilityPolicy

    hal = make_hal()
    assert callable(getattr(hal, "update_attached_objects", None)), "a twin has the API (#683)"

    rclpy.init()
    try:
        node = Node(f"test_attachment_heartbeat_{hal.description.name}")
        # A peer node listens: the bridge publishes its first snapshot in ``setup()``, so
        # receipt never waits behind the bridge node's camera renders.
        listener = Node(f"test_attachment_heartbeat_listener_{hal.description.name}")
        try:
            received: list[AttachmentState] = []
            listener.create_subscription(
                AttachmentState,
                "/openral/attachment_state",
                received.append,
                QoSProfile(
                    reliability=QoSReliabilityPolicy.RELIABLE,
                    durability=QoSDurabilityPolicy.TRANSIENT_LOCAL,
                    depth=1,
                ),
            )
            # Same order as the HAL lifecycle node: connect, then activate the
            # bridge's streams via ``setup()``.
            hal.connect()
            bridge = SimSensorBridge(node, hal, hal.description, viewer_enabled=False)
            try:
                bridge.setup()
                # Publisher, heartbeat and attachment staging exist, and the evidence
                # tracker arms on the twin's gripper, so declarations are subscribed.
                assert bridge._attachment_pub is not None
                assert bridge._attachment_timer is not None
                assert bridge._attachment_sub is not None
                assert bridge._attachment_tracker is not None
                assert bridge._place_declaration_sub is not None
                assert bridge._grasp_declaration_sub is not None

                deadline = time.monotonic() + 2.0
                while not received and time.monotonic() < deadline:
                    rclpy.spin_once(listener, timeout_sec=0.05)
                assert received, "no /openral/attachment_state snapshot within 2 s of setup"
                msg = received[-1]
                assert list(msg.objects) == []
                assert msg.header.stamp.sec > 0 or msg.header.stamp.nanosec > 0, (
                    "an unstamped snapshot is exactly what the kernel fails closed on"
                )
                assert msg.place_declaration_valid is False
                assert msg.grasp_declaration_valid is False
            finally:
                bridge.teardown()
                hal.disconnect()
        finally:
            node.destroy_node()
            listener.destroy_node()
    finally:
        rclpy.shutdown()


@pytest.mark.skipif(not _LIVE_ROS, reason=_LIVE_ROS_REASON)
def test_a_real_arm_without_the_vision_leg_claims_nothing_about_its_jaws() -> None:
    """``hal_mode=real``, vision leg off: no publisher, no heartbeat, nothing latched.

    The HAL node builds ``SimSensorBridge`` in real mode too. A real arm has no
    attachment API, so before this fix the bridge heartbeated "nothing
    attached, fresh" for it — a claim no real evidence backs, which would let
    the kernel certify motion against an empty payload set while the jaws hold
    something. Silence makes the kernel's attached check fail closed instead.

    Real ``OpenArmRealHAL`` (CAN preflight off: the wiring under test never
    touches the bus) and the node's own heartbeat decision.
    """
    rclpy = pytest.importorskip("rclpy")

    from openral_hal.lifecycle import sim_attachment_heartbeat
    from openral_hal.openarm_real import OpenArmRealHAL
    from openral_hal.sim_sensor_bridge import SimSensorBridge
    from rclpy.node import Node

    heartbeat = sim_attachment_heartbeat(hal_mode="real", vision_attachment_enabled=False)
    assert heartbeat is False
    hal = OpenArmRealHAL(require_can_links=False)
    assert not hasattr(hal, "update_attached_objects"), "a real arm has no attach mechanics"
    rclpy.init()
    try:
        node = Node("test_attachment_heartbeat_real_mode")
        try:
            bridge = SimSensorBridge(
                node, hal, hal.description, viewer_enabled=False, attachment_heartbeat=heartbeat
            )
            try:
                bridge.setup()
                assert bridge._attachment_pub is None
                assert bridge._attachment_timer is None
                assert node.count_publishers("/openral/attachment_state") == 0
            finally:
                bridge.teardown()
        finally:
            node.destroy_node()
    finally:
        rclpy.try_shutdown()


@pytest.mark.skipif(not _LIVE_ROS, reason=_LIVE_ROS_REASON)
def test_a_twin_beside_the_vision_leg_never_holds_the_action_ack() -> None:
    """A vision-leg attachment (no MuJoCo body) is recorded unmasked; the ack barrier releases.

    Since #683 a twin has the attachment API, so with the vision leg as the authority
    the bridge stages its revisions into the twin. Its evidence (``segmenter_mask:…``)
    names no MuJoCo body; refusing it left the kernel-accepted revision pending, and
    ``attachment_action_ack_ready`` stayed False for every following action.
    """
    rclpy = pytest.importorskip("rclpy")
    pytest.importorskip("openral_msgs.msg", reason="openral_msgs is not built in this env")

    from openral_core import (
        AttachedCollisionObject,
        AttachedCollisionPrimitive,
        AttachmentEvidenceKind,
        BoxShape,
        Pose6D,
    )
    from openral_hal.openarm import OpenArmMujocoHAL
    from openral_hal.sim_sensor_bridge import SimSensorBridge
    from openral_msgs.msg import AttachedCollisionObject as ObjectMsg
    from openral_msgs.msg import AttachedCollisionPrimitive as PrimitiveMsg
    from openral_msgs.msg import AttachmentState
    from rclpy.node import Node
    from std_msgs.msg import UInt64

    # The in-code twin: it declares no depth camera, so the ack waits on no depth frame
    # (the manifest's ``head_zed`` would hold it for one, rightly) and only staging is tested.
    hal = OpenArmMujocoHAL(gravity_enabled=False)
    link = "openarm_left_link7"
    cup = AttachedCollisionObject(
        object_id="cup",
        attach_link=link,
        touch_links=[link],
        primitives=[
            AttachedCollisionPrimitive(
                shape=BoxShape(half_extents_m=(0.02, 0.02, 0.02)),
                pose_in_object=Pose6D(
                    xyz=(0.0, 0.0, 0.0), quat_xyzw=(0.0, 0.0, 0.0, 1.0), frame_id="cup"
                ),
            )
        ],
        pose_in_link=Pose6D(xyz=(0.0, 0.0, 0.05), quat_xyzw=(0.0, 0.0, 0.0, 1.0), frame_id=link),
        confidence=0.9,
        evidence_kind=AttachmentEvidenceKind.GRIPPER_FORCE,
        evidence_ref="segmenter_mask:cup@1#0/1",
        stamp_ns=1,
    )
    msg = AttachmentState()
    msg.revision = 1
    item = ObjectMsg()
    cup.fill_idl(item, primitive_factory=PrimitiveMsg)
    msg.objects.append(item)

    rclpy.init()
    try:
        node = Node("test_attachment_twin_vision_ack")
        try:
            hal.connect()
            bridge = SimSensorBridge(
                node, hal, hal.description, viewer_enabled=False, attachment_heartbeat=False
            )
            try:
                bridge.setup()
                assert bridge._attachment_sub is not None
                bridge._on_attachment_state(msg)
                bridge._on_attachment_state_applied(UInt64(data=1))
                assert bridge.attachment_action_ack_ready()
                assert [o.object_id for o in hal.read_attached_objects()] == ["cup"]
                assert hal.read_attached_body_ids() == frozenset()  # recorded, masks nothing
            finally:
                bridge.teardown()
                hal.disconnect()
        finally:
            node.destroy_node()
    finally:
        rclpy.try_shutdown()


@pytest.mark.skipif(not _LIVE_ROS, reason=_LIVE_ROS_REASON)
def test_reset_episode_publishes_an_empty_attachment_revision() -> None:
    """After ``reset_episode`` the bridge forgets the previous episode's payload.

    The reset puts every object back at its spawn pose; a payload left attached would
    stay masked from depth and stay in the kernel's attached set.
    """
    rclpy = pytest.importorskip("rclpy")
    pytest.importorskip("openral_msgs.msg", reason="openral_msgs is not built in this env")

    from openral_core import (
        AttachedCollisionObject,
        AttachedCollisionPrimitive,
        AttachmentEvidenceKind,
        BoxShape,
        Pose6D,
    )
    from openral_hal.sim_sensor_bridge import SimSensorBridge
    from openral_msgs.msg import AttachmentState
    from rclpy.node import Node
    from rclpy.qos import QoSDurabilityPolicy, QoSProfile, QoSReliabilityPolicy

    hal = _openarm()
    link = "openarm_left_link7"
    payload = AttachedCollisionObject(
        object_id="payload",
        attach_link=link,
        touch_links=[link],
        primitives=[
            AttachedCollisionPrimitive(
                shape=BoxShape(half_extents_m=(0.02, 0.02, 0.02)),
                pose_in_object=Pose6D(
                    xyz=(0.0, 0.0, 0.0), quat_xyzw=(0.0, 0.0, 0.0, 1.0), frame_id="payload"
                ),
            )
        ],
        pose_in_link=Pose6D(xyz=(0.0, 0.0, 0.05), quat_xyzw=(0.0, 0.0, 0.0, 1.0), frame_id=link),
        confidence=1.0,
        evidence_kind=AttachmentEvidenceKind.SIM_CONTACT,
        evidence_ref="mujoco_body:openarm_left_ee_inner_finger",  # a body of the twin's MJCF
        stamp_ns=1,
    )
    rclpy.init()
    try:
        node = Node("test_attachment_reset_episode")
        listener = Node("test_attachment_reset_episode_listener")  # never behind the renders
        try:
            received: list[AttachmentState] = []
            listener.create_subscription(
                AttachmentState,
                "/openral/attachment_state",
                received.append,
                QoSProfile(
                    reliability=QoSReliabilityPolicy.RELIABLE,
                    durability=QoSDurabilityPolicy.TRANSIENT_LOCAL,
                    depth=1,
                ),
            )
            hal.connect()
            bridge = SimSensorBridge(node, hal, hal.description, viewer_enabled=False)
            try:
                bridge.setup()
                update, read = hal.update_attached_objects, hal.read_attached_objects
                bridge._stage_attachment_objects([payload], revision=1, update=update, read=read)
                update([payload])
                assert hal.read_attached_body_ids()
                assert hal.reset_episode() == 1
                bridge.reset_attachments()
                assert hal.read_attached_objects() == []
                assert bridge._attachment_desired == []
                assert bridge._attachment_revision == 2
                assert bridge.attachment_action_ack_ready()
                deadline = time.monotonic() + 2.0
                while time.monotonic() < deadline and not (received and received[-1].revision == 2):
                    rclpy.spin_once(listener, timeout_sec=0.05)
                assert received and received[-1].revision == 2
                assert list(received[-1].objects) == []
            finally:
                bridge.teardown()
                hal.disconnect()
        finally:
            node.destroy_node()
            listener.destroy_node()
    finally:
        rclpy.try_shutdown()


@pytest.mark.skipif(not _LIVE_ROS, reason=_LIVE_ROS_REASON)
def test_the_hal_nodes_reset_episode_service_forgets_the_payload() -> None:
    """The HAL node's ``reset_episode`` service drives the attachment reset end to end.

    Production ``ManifestHALLifecycleNode`` (the SO-101 twin), real ``SimSensorBridge``,
    real ``openral_msgs`` on the wire: a payload staged through ``/openral/attachment_state``
    and acknowledged is dropped by a ``/openral/so101_follower/reset_episode`` call, the
    bridge publishes an empty revision, and nothing stays masked.
    """
    import threading
    from pathlib import Path

    rclpy = pytest.importorskip("rclpy")
    pytest.importorskip("openral_msgs.msg", reason="openral_msgs is not built in this env")

    from openral_core import (
        AttachedCollisionObject,
        AttachedCollisionPrimitive,
        AttachmentEvidenceKind,
        BoxShape,
        Pose6D,
    )
    from openral_hal.lifecycle import ManifestHALLifecycleNode
    from openral_msgs.msg import AttachedCollisionObject as ObjectMsg
    from openral_msgs.msg import AttachedCollisionPrimitive as PrimitiveMsg
    from openral_msgs.msg import AttachmentState
    from rclpy.executors import SingleThreadedExecutor
    from rclpy.node import Node
    from rclpy.parameter import Parameter
    from rclpy.qos import QoSDurabilityPolicy, QoSProfile, QoSReliabilityPolicy
    from std_msgs.msg import UInt64
    from std_srvs.srv import Trigger

    robot_yaml = Path(__file__).resolve().parents[2] / "robots" / "so101_follower" / "robot.yaml"
    link = "gripper"
    payload = AttachedCollisionObject(
        object_id="payload",
        attach_link=link,
        touch_links=[link],
        primitives=[
            AttachedCollisionPrimitive(
                shape=BoxShape(half_extents_m=(0.01, 0.01, 0.01)),
                pose_in_object=Pose6D(
                    xyz=(0.0, 0.0, 0.0), quat_xyzw=(0.0, 0.0, 0.0, 1.0), frame_id="payload"
                ),
            )
        ],
        pose_in_link=Pose6D(xyz=(0.0, 0.0, 0.03), quat_xyzw=(0.0, 0.0, 0.0, 1.0), frame_id=link),
        confidence=1.0,
        evidence_kind=AttachmentEvidenceKind.SIM_CONTACT,
        evidence_ref="mujoco_body:moving_jaw_so101_v1",  # a body of the twin's MJCF
        stamp_ns=1,
    )

    def wait_until(predicate: Callable[[], bool], timeout_s: float = 10.0) -> bool:
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            if predicate():
                return True
            time.sleep(0.02)
        return False

    rclpy.init()
    node: Any = ManifestHALLifecycleNode(
        "test_attachment_reset_episode_node",
        parameter_overrides=[
            Parameter("robot_yaml", value=str(robot_yaml)),
            Parameter("hal_mode", value="sim"),
            Parameter("publish_rate_hz", value=20.0),
            Parameter("viewer_enabled", value=False),
        ],
    )
    peer = Node("test_attachment_reset_episode_peer")
    executor = SingleThreadedExecutor()
    executor.add_node(node)
    executor.add_node(peer)
    latched = QoSProfile(
        reliability=QoSReliabilityPolicy.RELIABLE,
        durability=QoSDurabilityPolicy.TRANSIENT_LOCAL,
        depth=1,
    )
    state_pub = peer.create_publisher(AttachmentState, "/openral/attachment_state", latched)
    applied_pub = peer.create_publisher(UInt64, "/openral/attachment_state_applied", latched)
    received: list[AttachmentState] = []
    peer.create_subscription(AttachmentState, "/openral/attachment_state", received.append, latched)
    reset = peer.create_client(Trigger, "/openral/so101_follower/reset_episode")
    spin = threading.Thread(target=executor.spin, daemon=True)
    spin.start()
    try:
        assert str(node.trigger_configure()).endswith("SUCCESS"), "configure failed"
        assert str(node.trigger_activate()).endswith("SUCCESS"), "activate failed"
        bridge, hal = node._bridge, node._hal
        assert bridge is not None and hal is not None

        msg = AttachmentState()
        msg.header.stamp = peer.get_clock().now().to_msg()
        msg.revision = 1
        item = ObjectMsg()
        payload.fill_idl(item, primitive_factory=PrimitiveMsg)
        msg.objects.append(item)

        def staged() -> bool:
            # Not once: the bridge repeats its own state at 5 Hz on this topic, and a queue of
            # one keeps only the newest. A busy executor (the first renders) loses the other.
            if bridge._attachment_revision >= 1:
                return True
            state_pub.publish(msg)
            return False

        assert wait_until(staged), "revision 1 never staged"
        applied_pub.publish(UInt64(data=1))
        assert wait_until(lambda: bool(hal.read_attached_body_ids())), "payload never masked"

        assert reset.wait_for_service(timeout_sec=10.0), "reset_episode service not offered"
        future = reset.call_async(Trigger.Request())
        assert wait_until(future.done), "reset_episode never replied"
        assert future.result().success, future.result().message

        assert hal.read_attached_objects() == []
        assert hal.read_attached_body_ids() == frozenset()
        assert bridge._attachment_desired == []
        assert wait_until(lambda: any(m.revision == 2 and not list(m.objects) for m in received)), (
            "no empty revision published after the reset"
        )
    finally:
        with contextlib.suppress(Exception):  # reason: teardown after a failed assertion
            node.trigger_deactivate()
            node.trigger_cleanup()
        executor.shutdown()
        node.destroy_node()
        peer.destroy_node()
        rclpy.try_shutdown()
        spin.join(timeout=5.0)
