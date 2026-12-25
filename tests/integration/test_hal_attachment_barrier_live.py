# SPDX-License-Identifier: Apache-2.0
"""Live-ROS regression: a place-witness revision must release the action barrier.

Round 6 (``robocasa_sink_cup``) aborted a goal whose place had succeeded. Field log:
attachment revision 2 published at ``1786728108.893`` (ADR-0097 place witness — re-publishes
the same carried object under a bumped revision with a ``support_contact`` attestation);
``deferring action_applied tick=180 for attachment perception`` (HAL held the tick because
``SimSensorBridge.attachment_action_ack_ready()`` was False); no
``attachment perception barrier waiting for N ... depth frames`` line ever appeared
(applied-revision handler tested object-id addition only, witness added none, so nothing
armed/released); ``action group tick 180 was not applied within 8 s`` → goal abort.

Barrier exists so motion waits for new masked geometry; a witness-only re-publish masks
nothing new, so it releases immediately (guarded by ``attachment_action_ack_ready`` so an
earlier revision's outstanding depth/voxel frames are never skipped).

Live half: production ``ManifestHALLifecycleNode`` on a real ``SimAttachedHAL`` (real
``tabletop_push`` rollout, compiled ``MjModel`` with a free ``cube`` body), real
``SimSensorBridge``, real ``openral_msgs`` on the wire, release observed via a real
``/openral/action_applied`` message. No mocks (CLAUDE.md §1.11).

Gated on ``OPENRAL_TEST_ROS_LIVE=1``, listed in ``scripts/ros_live_tests.sh``. Locally::

    source /opt/ros/jazzy/setup.bash && just ros2-build
    source install/setup.bash
    just test-ros-live -k attachment_barrier
"""

from __future__ import annotations

import os
import threading
import time
from contextlib import suppress
from pathlib import Path
from typing import Any

import pytest
from openral_core import CameraTopicKind, camera_topic

os.environ.setdefault("MUJOCO_GL", "egl")

_LIVE_ROS = bool(os.getenv("OPENRAL_TEST_ROS_LIVE"))
_LIVE_ROS_REASON = (
    "live rclpy node + colcon openral_msgs overlay — set OPENRAL_TEST_ROS_LIVE=1 "
    "and source install/setup.bash first."
)

pytestmark = pytest.mark.skipif(not _LIVE_ROS, reason=_LIVE_ROS_REASON)

_REPO_ROOT = Path(__file__).resolve().parents[2]
_ROBOT_YAML = _REPO_ROOT / "robots" / "so101_follower" / "robot.yaml"
_SCENE_YAML = _REPO_ROOT / "scenes" / "sim" / "tabletop_cube_push.yaml"
# The scene's own free body — a real payload identity, not a placeholder.
_PAYLOAD_BODY = "cube"
_PAYLOAD_ID = f"sim:{_PAYLOAD_BODY}"
_TICK = 180
_DEADLINE_S = 10.0
# The manifest camera the vision attachment leg is pointed at (the wrist rig the
# rSkill describes), and a segmentation deadline long enough to hold the barrier
# across the assertions in the two-holder test while still being a bound.
_VISION_CAMERA = "wrist"
_VISION_DEADLINE_S = 8.0


def _wait_until(predicate: Any, *, timeout_s: float = _DEADLINE_S) -> bool:
    """Spin-wait on a live graph predicate (the executor runs on its own thread)."""
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.02)
    return False


def _heartbeat_until(staged: Any, publish: Any) -> bool:
    """Publish a revision as every attachment authority does: again, until it is taken over.

    ``/openral/attachment_state`` keeps one sample, so another writer's can replace this one in
    the reader's queue before a busy executor takes it.
    """
    return _wait_until(lambda: staged() or publish())


def _payload(description: Any, *, stamp_ns: int, witnessed: bool) -> Any:
    """One real ``AttachedCollisionObject`` for the scene's cube.

    ``witnessed=True`` is the ADR-0097 place attestation: same ``object_id``,
    same ``evidence_ref`` (so the perception mask is byte-identical), plus a
    real ``SupportContactWitness``.
    """
    from openral_core import (
        AttachedCollisionObject,
        AttachedCollisionPrimitive,
        AttachmentEvidenceKind,
        BoxShape,
        Pose6D,
        SupportContactWitness,
    )

    attach_link = description.joints[-1].child_link
    witness = (
        SupportContactWitness(
            support_id="sim:table",
            contact_point_in_object=(0.0, 0.0, -0.025),
            contact_normal_in_object=(0.0, 0.0, 1.0),
            patch_radius_m=0.05,
            max_penetration_m=0.001,
            confidence=1.0,
            evidence_kind=AttachmentEvidenceKind.SIM_GEOM_DISTANCE,
            stamp_ns=stamp_ns,
        )
        if witnessed
        else None
    )
    return AttachedCollisionObject(
        object_id=_PAYLOAD_ID,
        attach_link=attach_link,
        touch_links=[attach_link],
        primitives=[
            AttachedCollisionPrimitive(
                shape=BoxShape(half_extents_m=(0.025, 0.025, 0.025)),
                pose_in_object=Pose6D(
                    xyz=(0.0, 0.0, 0.0),
                    quat_xyzw=(0.0, 0.0, 0.0, 1.0),
                    frame_id=_PAYLOAD_ID,
                ),
            )
        ],
        pose_in_link=Pose6D(
            xyz=(0.0, 0.0, 0.03),
            quat_xyzw=(0.0, 0.0, 0.0, 1.0),
            frame_id=attach_link,
        ),
        confidence=1.0,
        evidence_kind=AttachmentEvidenceKind.SIM_CONTACT,
        evidence_ref=f"mujoco_body:{_PAYLOAD_BODY}",
        stamp_ns=stamp_ns,
        support_contact=witness,
    )


def test_place_witness_revision_releases_the_deferred_action_tick() -> None:
    """A bumped revision on an unchanged payload releases the deferred tick."""
    rclpy = pytest.importorskip("rclpy")
    pytest.importorskip("mujoco")
    pytest.importorskip("openral_msgs")

    from openral_core import Action, ControlMode, RobotDescription
    from openral_hal.lifecycle import ManifestHALLifecycleNode
    from openral_msgs.msg import (
        AttachedCollisionObject as AttachedCollisionObjectMsg,
    )
    from openral_msgs.msg import (
        AttachedCollisionPrimitive as AttachedCollisionPrimitiveMsg,
    )
    from openral_msgs.msg import AttachmentState
    from rclpy.executors import SingleThreadedExecutor
    from rclpy.node import Node
    from rclpy.parameter import Parameter
    from rclpy.qos import QoSDurabilityPolicy, QoSProfile, QoSReliabilityPolicy
    from std_msgs.msg import UInt64

    description = RobotDescription.from_yaml(str(_ROBOT_YAML))

    rclpy.init()
    node: Any = ManifestHALLifecycleNode(
        "test_attachment_barrier_live",
        parameter_overrides=[
            Parameter("robot_yaml", value=str(_ROBOT_YAML)),
            Parameter("hal_mode", value="sim"),
            Parameter("sim_env_yaml", value=str(_SCENE_YAML)),
            Parameter("publish_rate_hz", value=20.0),
            Parameter("viewer_enabled", value=False),
        ],
    )
    peer = Node("test_attachment_barrier_peer")
    executor = SingleThreadedExecutor()
    executor.add_node(node)
    executor.add_node(peer)

    latched = QoSProfile(
        reliability=QoSReliabilityPolicy.RELIABLE,
        durability=QoSDurabilityPolicy.TRANSIENT_LOCAL,
        depth=1,
    )
    control = QoSProfile(
        reliability=QoSReliabilityPolicy.RELIABLE,
        durability=QoSDurabilityPolicy.VOLATILE,
        depth=1,
    )
    state_pub = peer.create_publisher(AttachmentState, "/openral/attachment_state", latched)
    applied_pub = peer.create_publisher(UInt64, "/openral/attachment_state_applied", latched)
    acknowledged: list[int] = []
    peer.create_subscription(
        UInt64,
        "/openral/action_applied",
        lambda msg: acknowledged.append(int(msg.data)),
        control,
    )

    spin = threading.Thread(target=executor.spin, daemon=True)
    spin.start()
    try:
        assert str(node.trigger_configure()).endswith("SUCCESS"), "configure failed"
        assert str(node.trigger_activate()).endswith("SUCCESS"), "activate failed"
        bridge = node._bridge
        assert bridge is not None, "the manifest node wires the SimSensorBridge at activate"
        # The peer below is the attachment authority, and a deploy never has two: with its own
        # 5 Hz heartbeat the bridge reads that one instead whenever its executor is behind.
        bridge._attachment_timer.cancel()
        hal = node._hal

        def publish_revision(revision: int, *, witnessed: bool) -> None:
            """Publish one real atomic attachment snapshot on the live topic."""
            msg = AttachmentState()
            msg.header.stamp = peer.get_clock().now().to_msg()
            msg.revision = revision
            item = AttachedCollisionObjectMsg()
            _payload(description, stamp_ns=revision, witnessed=witnessed).fill_idl(
                item, primitive_factory=AttachedCollisionPrimitiveMsg
            )
            msg.objects.append(item)
            state_pub.publish(msg)

        # ── 1. Grasp: the payload enters the perception mask for the first time.
        assert _heartbeat_until(
            lambda: bridge._attachment_revision >= 1, lambda: publish_revision(1, witnessed=False)
        ), "the bridge never received the first attachment revision"
        applied_pub.publish(UInt64(data=1))
        assert _wait_until(bridge.attachment_action_ack_ready), (
            "the grasp revision never settled — the barrier is stuck before the "
            "case under test even starts"
        )

        # ── 2. Place witness: SAME object id, SAME evidence_ref, bumped revision.
        assert _heartbeat_until(
            lambda: bridge._attachment_revision >= 2 and bridge._attachment_pending is not None,
            lambda: publish_revision(2, witnessed=True),
        ), "the bridge never staged the place-witness revision"
        assert not bridge.attachment_action_ack_ready()

        # ── 3. A complete action group lands while that revision is pending.
        #      Two slots (arm + gripper) is the shape the runner emits per
        #      inference tick, and the shape whose group ack the barrier holds.
        arm_dim = sum(1 for joint in description.joints if joint.role != "gripper")
        for slot in (
            Action(
                control_mode=ControlMode.JOINT_POSITION,
                horizon=1,
                joint_targets=[[0.0] * arm_dim],
                tick_index=_TICK,
                tick_group_size=2,
                stamp_ns=1,
            ),
            Action(
                control_mode=ControlMode.GRIPPER_POSITION,
                horizon=1,
                gripper=[0.0],
                tick_index=_TICK,
                tick_group_size=2,
                stamp_ns=1,
            ),
        ):
            hal.send_action(slot)
        assert hal.last_committed_tick == _TICK, "the action group never committed"

        node._publish_action_applied_if_complete(slot)
        assert node._deferred_action_applied_tick == _TICK, (
            "the node must defer the tick while an attachment revision is pending"
        )
        assert not acknowledged, "the tick was acknowledged before perception settled"

        # ── 4. The kernel accepts the witness revision. THIS is the regression:
        #      no geometry entered the mask, so the barrier must release now.
        applied_pub.publish(UInt64(data=2))
        assert _wait_until(lambda: acknowledged == [_TICK]), (
            "the place-witness revision never released the deferred action tick — "
            "the goal would abort 8 s later on a place that succeeded; "
            f"observed acknowledgements: {acknowledged}"
        )
        assert bridge.attachment_action_ack_ready()
    finally:
        # Stop spinning BEFORE the transitions: the HAL node is single-threaded
        # in production, so its timers never overlap deactivate/cleanup. Run
        # them under a live spin thread and ``_publish_images`` publishes on a
        # publisher the bridge teardown just destroyed (``InvalidHandle``, #381).
        executor.shutdown()
        spin.join(timeout=5.0)
        with suppress(Exception):
            node.trigger_deactivate()
            node.trigger_cleanup()
        peer.destroy_node()
        node.destroy_node()
        rclpy.shutdown()


def _calibrated_so101(tmp_path: Path) -> Path:
    """The real SO-101 manifest plus an ILLUSTRATIVE gripper ``closure_calibration``.

    The SO-101's own calibration is sim-measured; this test is about barrier composition,
    not the SO-101's jaw, so it loads a copy with labelled, illustrative numbers; the URDF
    ref is made absolute so the copy resolves it.
    """
    import yaml

    data = yaml.safe_load(_ROBOT_YAML.read_text(encoding="utf-8"))
    data["assets"]["urdf"]["ref"] = "file:" + str(_ROBOT_YAML.parent / "so101_follower.urdf")
    for joint in data["joints"]:
        if joint.get("role") == "gripper":
            joint["closure_calibration"] = {
                "closed_position": 0.0,
                "closed_rest_offset": 0.0,
                "stall_gap": 0.1,
                "settle_tolerance": 0.01,
            }
    path = tmp_path / "so101_calibrated.yaml"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    return path


def test_a_vision_holder_and_an_attestation_only_revision_compose(tmp_path: Path) -> None:
    """Both barrier holders wired: the tick clears only when BOTH have settled.

    Landing the vision attachment leg put two holders on one barrier, pulling opposite ways:
    master's ``SimSensorBridge`` releases on an ``(object_id, evidence_ref)`` revision masking
    no new geometry (the ADR-0097 attestation-only re-publish, else a successful place aborts
    its own goal — the test above); the vision leg holds the same barrier across a bounded
    ``SegmentInView`` round trip, since unmeasured geometry must not be driven around.

    Merging them textually would let the first release win. This pins the resolution:
    ``_on_attachment_perception_ready`` re-checks every holder, each re-issues its own notify
    when it settles, so the last one to finish releases and neither behaviour is lost.

    Real components: production ``ManifestHALLifecycleNode`` with ``vision_attachment_enabled``,
    real ``VisionAttachmentBridge`` and ``SegmentInView`` client, real depth frame, real tf2,
    real ``openral_msgs`` on the wire, release observed via a real ``/openral/action_applied``
    message.

    Vision holder settles here on its own deadline (the bounded-wait property the leg is built
    on), driven by a service offered and never answered — a real DDS peer at a process
    boundary, not a substitute (CLAUDE.md §1.11), the wedged-perception case the deadline
    exists for.
    """
    rclpy = pytest.importorskip("rclpy")
    pytest.importorskip("mujoco")
    pytest.importorskip("openral_msgs")

    import numpy as np
    from geometry_msgs.msg import TransformStamped
    from openral_core import Action, ControlMode, JointState, RobotDescription
    from openral_hal.lifecycle import ManifestHALLifecycleNode
    from openral_msgs.msg import (
        AttachedCollisionObject as AttachedCollisionObjectMsg,
    )
    from openral_msgs.msg import (
        AttachedCollisionPrimitive as AttachedCollisionPrimitiveMsg,
    )
    from openral_msgs.msg import AttachmentState
    from openral_msgs.srv import SegmentInView
    from rclpy.executors import SingleThreadedExecutor
    from rclpy.node import Node
    from rclpy.parameter import Parameter
    from rclpy.qos import (
        QoSDurabilityPolicy,
        QoSHistoryPolicy,
        QoSProfile,
        QoSReliabilityPolicy,
    )
    from sensor_msgs.msg import Image
    from std_msgs.msg import UInt64
    from tf2_ros import StaticTransformBroadcaster

    robot_yaml = _calibrated_so101(tmp_path)
    description = RobotDescription.from_yaml(str(robot_yaml))
    # Read off the manifest, never invented: the vision producer attaches to the
    # gripper joint's PARENT link and defaults its TCP to the moving jaw.
    gripper = next(joint for joint in description.joints if joint.role == "gripper")
    attach_link, tcp_frame = gripper.parent_link, gripper.child_link
    camera = next(
        spec for spec in description.sensors if spec.name == _VISION_CAMERA and spec.intrinsics
    )
    depth_topic = camera_topic(_VISION_CAMERA, CameraTopicKind.DEPTH_IMAGE)
    segment_service = "/openral/perception/segment_in_view_barrier_itest"

    rclpy.init()
    node: Any = ManifestHALLifecycleNode(
        "test_attachment_barrier_vision_live",
        parameter_overrides=[
            Parameter("robot_yaml", value=str(robot_yaml)),
            Parameter("hal_mode", value="sim"),
            Parameter("sim_env_yaml", value=str(_SCENE_YAML)),
            # 1 Hz: the node feeds every joint-state read into the grasp
            # trigger, and an interleaved sim jaw reading would break the
            # settle window mid-burst below.
            Parameter("publish_rate_hz", value=1.0),
            Parameter("viewer_enabled", value=False),
            Parameter("vision_attachment_enabled", value=True),
            Parameter("vision_attachment_camera", value=_VISION_CAMERA),
            Parameter("vision_attachment_depth_topic", value=depth_topic),
            Parameter("vision_attachment_service", value=segment_service),
            Parameter("vision_attachment_deadline_s", value=_VISION_DEADLINE_S),
            # Required with the leg on: the launch passes the kernel's voxel deadline
            # and margin + resolution; these are the real-cell derivations.
            Parameter("vision_attachment_grid_max_age_s", value=1.0),
            Parameter("vision_attachment_release_clear_m", value=0.04),
        ],
    )
    peer = Node("test_attachment_barrier_vision_peer")
    # Offered so the client is ready, and NEVER spun, so no reply arrives and
    # the bounded deadline is what settles the holder.
    unanswered = Node("test_attachment_barrier_vision_segmenter")
    unanswered.create_service(SegmentInView, segment_service, lambda _req, resp: resp)

    executor = SingleThreadedExecutor()
    executor.add_node(node)
    executor.add_node(peer)

    latched = QoSProfile(
        reliability=QoSReliabilityPolicy.RELIABLE,
        durability=QoSDurabilityPolicy.TRANSIENT_LOCAL,
        depth=1,
    )
    control = QoSProfile(
        reliability=QoSReliabilityPolicy.RELIABLE,
        durability=QoSDurabilityPolicy.VOLATILE,
        depth=1,
    )
    sensor = QoSProfile(
        history=QoSHistoryPolicy.KEEP_LAST,
        depth=1,
        reliability=QoSReliabilityPolicy.BEST_EFFORT,
        durability=QoSDurabilityPolicy.VOLATILE,
    )
    state_pub = peer.create_publisher(AttachmentState, "/openral/attachment_state", latched)
    applied_pub = peer.create_publisher(UInt64, "/openral/attachment_state_applied", latched)
    depth_pub = peer.create_publisher(Image, depth_topic, sensor)
    acknowledged: list[int] = []
    peer.create_subscription(
        UInt64,
        "/openral/action_applied",
        lambda msg: acknowledged.append(int(msg.data)),
        control,
    )

    # The two hops the vision producer asks tf2 for. Real transforms on the real
    # buffer — TF2 stays the only source of frames (CLAUDE.md §2).
    broadcaster = StaticTransformBroadcaster(peer)
    hops = []
    for child, z in ((str(camera.frame_id), 0.05), (str(tcp_frame), 0.04)):
        tf = TransformStamped()
        tf.header.frame_id = attach_link
        tf.child_frame_id = child
        tf.transform.translation.z = z
        tf.transform.rotation.w = 1.0
        hops.append(tf)
    broadcaster.sendTransform(hops)

    spin = threading.Thread(target=executor.spin, daemon=True)
    spin.start()
    try:
        assert str(node.trigger_configure()).endswith("SUCCESS"), "configure failed"
        assert str(node.trigger_activate()).endswith("SUCCESS"), "activate failed"
        bridge = node._bridge
        vision = node._vision_attachment
        assert bridge is not None and vision is not None, (
            "this test needs BOTH holders wired — that is the case under test"
        )
        assert node._attachment_barrier_holders() == [bridge, vision]
        hal = node._hal

        def publish_revision(revision: int, *, witnessed: bool) -> None:
            msg = AttachmentState()
            msg.header.stamp = peer.get_clock().now().to_msg()
            msg.revision = revision
            item = AttachedCollisionObjectMsg()
            _payload(description, stamp_ns=revision, witnessed=witnessed).fill_idl(
                item, primitive_factory=AttachedCollisionPrimitiveMsg
            )
            msg.objects.append(item)
            state_pub.publish(msg)

        # ── 1. Grasp revision, acknowledged: the sim holder settles. ──────────
        assert _heartbeat_until(
            lambda: bridge._attachment_revision >= 1, lambda: publish_revision(1, witnessed=False)
        )
        applied_pub.publish(UInt64(data=1))
        assert _wait_until(bridge.attachment_action_ack_ready)
        assert _wait_until(node._attachment_perception_ready)

        # ── 2. A real depth frame, so the vision producer has its inputs. ─────
        depth = Image()
        depth.header.frame_id = str(camera.frame_id)
        depth.height, depth.width = 8, 8
        depth.encoding = "32FC1"
        depth.step = 4 * depth.width
        depth.data = np.full((8, 8), 0.25, dtype=np.float32).tobytes()

        def _depth_cached() -> bool:
            depth.header.stamp = peer.get_clock().now().to_msg()
            depth_pub.publish(depth)
            return vision._depth is not None

        assert _wait_until(_depth_cached), "the vision bridge never cached a depth frame"
        assert _wait_until(vision._client.service_is_ready), (
            "the SegmentInView server was never discovered; without it the "
            "bridge short-circuits and never holds the barrier"
        )

        # The producer looks both hops up at segmentation time; a lookup that misses
        # resolves the grasp at once (no barrier to hold), so wait for tf2 to hold them.
        from rclpy.time import Time

        for hop in hops:
            assert _wait_until(
                lambda hop=hop: vision._tf_buffer.can_transform(
                    hop.header.frame_id, hop.child_frame_id, Time()
                )
            ), f"tf2 never held {hop.header.frame_id} <- {hop.child_frame_id}"

        # ── 3. Load the jaws: the real trigger closes the vision barrier. ─────
        # Commanded closed, the jaw settles 0.4 short of it: a position stall.
        vision.observe_command(
            Action(
                control_mode=ControlMode.JOINT_POSITION,
                horizon=1,
                joint_targets=[[0.0] * len(description.joints)],
            )
        )
        # 30 Hz samples stamped a minute ahead of the HAL's own wall-clock joint states,
        # which the node feeds the same trigger at 1 Hz: every live sample for the rest of
        # the test is older than the burst and dropped as a repeat, so none can land
        # inside the settle window however slowly this loop runs.
        start_ns = time.time_ns() + 60 * 1_000_000_000
        for tick in range(12):
            vision.observe_joint_state(
                JointState(
                    name=[str(gripper.name)],
                    position=[0.4],
                    stamp_ns=start_ns + (tick + 1) * 33_333_333,
                )
            )
            if not vision.attachment_action_ack_ready():
                break
        assert not vision.attachment_action_ack_ready(), (
            "the position-stall trigger never fired; without a held vision "
            "barrier there is nothing to compose here"
        )
        assert not node._attachment_perception_ready()

        # ── 4. A complete action group lands while vision is still out. ───────
        arm_dim = sum(1 for joint in description.joints if joint.role != "gripper")
        for slot in (
            Action(
                control_mode=ControlMode.JOINT_POSITION,
                horizon=1,
                joint_targets=[[0.0] * arm_dim],
                tick_index=_TICK,
                tick_group_size=2,
                stamp_ns=1,
            ),
            Action(
                control_mode=ControlMode.GRIPPER_POSITION,
                horizon=1,
                gripper=[0.0],
                tick_index=_TICK,
                tick_group_size=2,
                stamp_ns=1,
            ),
        ):
            hal.send_action(slot)
        node._publish_action_applied_if_complete(slot)
        assert node._deferred_action_applied_tick == _TICK
        assert not acknowledged

        # ── 5. THE COMPOSITION. An attestation-only revision arrives and is
        #      acknowledged. Master's evidence_ref-keyed path releases the SIM
        #      holder immediately — but the tick must NOT be acknowledged,
        #      because the vision holder has not measured the payload yet.
        assert _heartbeat_until(
            lambda: bridge._attachment_revision >= 2 and bridge._attachment_pending is not None,
            lambda: publish_revision(2, witnessed=True),
        )
        applied_pub.publish(UInt64(data=2))
        assert _wait_until(bridge.attachment_action_ack_ready), (
            "the attestation-only revision did not release the SIM holder — "
            "master's (object_id, evidence_ref) fix was lost"
        )
        time.sleep(0.2)
        assert not acknowledged, (
            "the tick was acknowledged while the vision holder was still "
            "waiting on segmentation — one holder finishing must not release a "
            f"barrier the other still holds; observed: {acknowledged}"
        )
        assert node._deferred_action_applied_tick == _TICK

        # ── 6. The vision holder settles on its own bounded deadline, and the
        #      LAST holder to finish is the one that releases the tick.
        assert _wait_until(lambda: acknowledged == [_TICK], timeout_s=_VISION_DEADLINE_S + 8.0), (
            "the vision holder's deadline never released the deferred tick — "
            f"observed acknowledgements: {acknowledged}"
        )
        assert vision.attachment_action_ack_ready()
    finally:
        # Stop spinning BEFORE the transitions: the HAL node is single-threaded
        # in production, so its timers never overlap deactivate/cleanup. Run
        # them under a live spin thread and ``_publish_images`` publishes on a
        # publisher the bridge teardown just destroyed (``InvalidHandle``, #381).
        executor.shutdown()
        spin.join(timeout=5.0)
        with suppress(Exception):
            node.trigger_deactivate()
            node.trigger_cleanup()
        unanswered.destroy_node()
        peer.destroy_node()
        node.destroy_node()
        rclpy.shutdown()


@pytest.mark.parametrize(
    "unset", ["vision_attachment_grid_max_age_s", "vision_attachment_release_clear_m"]
)
def test_the_vision_leg_refuses_to_activate_without_the_kernels_bounds(unset: str) -> None:
    """``grid_max_age_s`` / ``release_clear_m`` belong to the kernel this deploy runs, so the
    generic HAL node has no fallback for them: with the leg on, an unset one (0.0) is a
    ``ROSConfigError`` naming it at activate, never a cell's values used silently."""
    rclpy = pytest.importorskip("rclpy")
    pytest.importorskip("mujoco")
    pytest.importorskip("openral_msgs")

    from openral_core.exceptions import ROSConfigError
    from openral_hal.lifecycle import ManifestHALLifecycleNode
    from rclpy.parameter import Parameter

    bounds = {"vision_attachment_grid_max_age_s": 1.0, "vision_attachment_release_clear_m": 0.04}
    bounds.pop(unset)
    rclpy.init()
    node: Any = ManifestHALLifecycleNode(
        "test_vision_leg_requires_kernel_bounds",
        parameter_overrides=[
            Parameter("robot_yaml", value=str(_ROBOT_YAML)),
            Parameter("hal_mode", value="sim"),
            Parameter("sim_env_yaml", value=str(_SCENE_YAML)),
            Parameter("viewer_enabled", value=False),
            Parameter("vision_attachment_enabled", value=True),
            Parameter("vision_attachment_camera", value=_VISION_CAMERA),
            *(Parameter(name, value=value) for name, value in bounds.items()),
        ],
    )
    try:
        assert str(node.trigger_configure()).endswith("SUCCESS"), "configure failed"
        with pytest.raises(ROSConfigError, match=unset):
            node._setup_vision_attachment()
        assert node._vision_attachment is None
    finally:
        with suppress(Exception):
            node.trigger_cleanup()
        node.destroy_node()
        rclpy.shutdown()


def _so101_slot_chunks(
    description: Any, jaw: float, *, tick: int, named: bool, jaw_named: bool = True
) -> list[Any]:
    """One SO-101 tick (arm + gripper slot) encoded as ``ROSPublishingHAL`` encodes it."""
    from openral_core import CONTROL_MODE_TO_UINT8, Action, ControlMode
    from openral_msgs.msg import ActionChunk
    from openral_runner.ros_publishing_hal import ROSPublishingHAL

    arm = [joint.name for joint in description.joints if joint.role != "gripper"]
    gripper = next(joint.name for joint in description.joints if joint.role == "gripper")
    slots = [
        Action(
            control_mode=ControlMode.JOINT_POSITION,
            horizon=1,
            joint_targets=[[0.0] * len(arm)],
            joint_names=arm if named else None,
            tick_index=tick,
            tick_group_size=2,
        ),
        Action(
            control_mode=ControlMode.GRIPPER_POSITION,
            horizon=1,
            gripper=[jaw],
            ee_name=gripper if jaw_named else None,
            tick_index=tick,
            tick_group_size=2,
        ),
    ]
    chunks = []
    for action in slots:
        flat, n_dof, horizon = ROSPublishingHAL._flatten_action_payload(action)
        chunk = ActionChunk()
        chunk.control_mode = CONTROL_MODE_TO_UINT8[action.control_mode]
        chunk.horizon, chunk.flat, chunk.n_dof = int(horizon), flat, int(n_dof)
        chunk.ee_name = action.ee_name or ""
        chunk.tick_index = tick
        chunk.tick_group_size = 2
        chunk.runner_session_id = 0xA11CE
        chunk.joint_names = list(action.joint_names or ())
        chunks.append(chunk)
    return chunks


def test_a_sim_attached_slot_group_reaches_the_trigger_and_an_unknown_one_clears_it(
    tmp_path: Path,
) -> None:
    """Round-6 phantom ATTACH, through the production ``_on_safe_action`` on ``SimAttachedHAL``.

    ``SimAttachedHAL`` had no ``last_applied_action``, so every slot group's jaw command was
    dropped and the trigger kept the start-pose ramp's close while the policy opened the
    jaw: an open, stationary jaw then read as a stall. Now the composed group reaches the
    trigger, and a committed group whose command cannot be read — an unnamed arm slot or an
    unnamed jaw slot — clears it (no ATTACH possible) rather than leaving the stale close in
    force. The trigger windows follow the
    node's joint-state rate.
    """
    rclpy = pytest.importorskip("rclpy")
    pytest.importorskip("mujoco")
    pytest.importorskip("openral_msgs")

    from openral_core import RobotDescription
    from openral_hal._grasp_trigger import PositionStallConfig
    from openral_hal.lifecycle import ManifestHALLifecycleNode
    from rclpy.parameter import Parameter

    robot_yaml = _calibrated_so101(tmp_path)
    description = RobotDescription.from_yaml(str(robot_yaml))
    rclpy.init()
    node: Any = ManifestHALLifecycleNode(
        "test_sim_attached_slot_group_trigger",
        parameter_overrides=[
            Parameter("robot_yaml", value=str(robot_yaml)),
            Parameter("hal_mode", value="sim"),
            Parameter("sim_env_yaml", value=str(_SCENE_YAML)),
            Parameter("publish_rate_hz", value=10.0),
            Parameter("viewer_enabled", value=False),
            Parameter("vision_attachment_enabled", value=True),
            Parameter("vision_attachment_camera", value=_VISION_CAMERA),
            Parameter("vision_attachment_grid_max_age_s", value=1.0),
            Parameter("vision_attachment_release_clear_m", value=0.04),
        ],
    )
    try:
        assert str(node.trigger_configure()).endswith("SUCCESS"), "configure failed"
        assert str(node.trigger_activate()).endswith("SUCCESS"), "activate failed"
        vision = node._vision_attachment
        assert vision is not None
        (leg,) = vision._legs
        assert leg.trigger._config == PositionStallConfig.for_rate(10.0), "10 Hz windows"
        assert type(node._hal).__name__ == "SimAttachedHAL"
        # The twin's joint states pause for the idle stepper's hold between VLA chunks;
        # the jaw evidence must outlive it or the heartbeat drops on every pause.
        assert vision._config.evidence_timeout_s == pytest.approx(
            node._bridge.idle_hold_s + 4.0 / 10.0
        )
        assert vision._config.evidence_run_spans_gaps, "a re-inference pause resets the run"

        leg.trigger.command(0.0)  # the start-pose ramp closed the jaw
        for chunk in _so101_slot_chunks(description, 0.6, tick=1, named=True):
            node._on_safe_action(chunk)
        assert node._hal.last_committed_tick == 1
        assert leg.trigger.last_command == pytest.approx(0.6), (
            "the slot group that opened the jaw never reached the trigger"
        )

        leg.trigger.command(0.0)
        for chunk in _so101_slot_chunks(description, 0.6, tick=2, named=False):
            node._on_safe_action(chunk)
        assert node._hal.last_committed_tick == 2, "the sim applied the group"
        # An arm slot with no joint_names may have written the jaw (a padded row cannot
        # say which joints it owns): the jaw command is unknown, so it is cleared.
        assert node._hal.last_applied_action is None
        assert leg.trigger.last_command is None, "an unreadable slot must not leave the close"

        leg.trigger.command(0.0)
        for chunk in _so101_slot_chunks(description, 0.6, tick=3, named=False, jaw_named=False):
            node._on_safe_action(chunk)
        assert node._hal.last_committed_tick == 3, "the sim applied the group"
        assert node._hal.last_applied_action is None
        assert leg.trigger.last_command is None, "an unknown command must not stay a close"
    finally:
        with suppress(Exception):
            node.trigger_deactivate()
            node.trigger_cleanup()
        node.destroy_node()
        rclpy.shutdown()
