"""HAL-side vision attachment client: fallback decisions and the mask/depth wire.

The bridge's ROS half needs a live graph and is covered by
``tests/integration/test_segment_in_view_service.py``. What is covered here is
everything the barrier's *safety* argument rests on and that can be decided
without one:

* ``resolve_segment_outcome`` — the
  full truth table of "what does this round trip mean", including that **no**
  input combination produces "skip the attachment".
* the ``mono8`` mask wire, encoded by the perception node and decoded by the
  HAL, round-tripped through a **real** SAM 2.1 mask fixture rather than a
  hand-drawn square (CLAUDE.md §1.11).
* ``depth_grid_from_image``, the depth decoder that
  turns a driver's ``32FC1`` / ``16UC1`` frame into the metric raster the
  producer gates on.
* the per-gripper leg wiring ``VisionAttachmentBridge.__init__`` resolves from
  the real SO-101 and bimanual OpenArm manifests (it creates no ROS entities, so
  ``node=None`` is the real constructor, not a double), the commanded-target feed
  (``observe_command``) and the grasp-target region payload (``region_attachment``).
"""

from __future__ import annotations

import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray
from openral_core import (
    Action,
    BoxShape,
    ControlMode,
    GripperClosureCalibration,
    JointState,
    RobotDescription,
)
from openral_core.exceptions import ROSConfigError
from openral_hal._grasp_trigger import PositionStallConfig
from openral_hal.lifecycle import twin_jaw_evidence_timeout_s
from openral_hal.vision_attachment_bridge import (
    DEFAULT_SEGMENT_SERVICE,
    VisionAttachmentBridge,
    VisionAttachmentConfig,
    _JawEvidence,
    decode_mono8_mask,
    mask_depth_skew_reason,
    resolve_segment_outcome,
)
from PIL import Image

_ERASER_MASK = Path("tests/unit/fixtures/sam2_wrist_eraser_mask.png")


def _real_mask() -> NDArray[np.bool_]:
    """The committed SAM 2.1 mask of the eraser in the SO-101's jaws."""
    return np.asarray(Image.open(_ERASER_MASK).convert("L")) > 0


def test_a_clean_reply_uses_its_masks() -> None:
    """ok=True with candidates is the only path that reaches the gates."""
    outcome = resolve_segment_outcome(timed_out=False, ok=True, failure_reason="", mask_count=3)
    assert outcome.use_masks is True
    assert outcome.reason == ""


def test_a_deadline_miss_falls_back_and_says_so() -> None:
    """The bounded wait expiring is a named, typed fallback — never a longer wait."""
    outcome = resolve_segment_outcome(timed_out=True, ok=False, failure_reason="", mask_count=0)
    assert outcome.use_masks is False
    assert outcome.reason.startswith("ROSDeadlineMissed:")


def test_a_deadline_miss_wins_over_a_late_ok() -> None:
    """Once the deadline fired, a reply that would have been fine is still late."""
    outcome = resolve_segment_outcome(timed_out=True, ok=True, failure_reason="", mask_count=3)
    assert outcome.use_masks is False
    assert outcome.reason.startswith("ROSDeadlineMissed:")


def test_a_typed_server_failure_is_carried_verbatim() -> None:
    """The node's own typed reason reaches the trace unrewritten."""
    outcome = resolve_segment_outcome(
        timed_out=False,
        ok=False,
        failure_reason="ROSPerceptionStale: no frame cached for camera 'wrist'",
        mask_count=0,
    )
    assert outcome.use_masks is False
    assert outcome.reason == "ROSPerceptionStale: no frame cached for camera 'wrist'"


def test_an_untyped_server_failure_still_gets_a_reason() -> None:
    """ok=False with an empty reason is still named, never silent."""
    outcome = resolve_segment_outcome(timed_out=False, ok=False, failure_reason="", mask_count=0)
    assert outcome.use_masks is False
    assert outcome.reason.startswith("ROSPerceptionStale:")


def test_ok_with_no_candidates_falls_back() -> None:
    """A success flag with an empty mask array cannot be gated, so it degrades."""
    outcome = resolve_segment_outcome(timed_out=False, ok=True, failure_reason="", mask_count=0)
    assert outcome.use_masks is False
    assert outcome.reason.startswith("ROSPerceptionStale:")


@pytest.mark.parametrize("timed_out", [True, False])
@pytest.mark.parametrize("ok", [True, False])
@pytest.mark.parametrize("mask_count", [0, 1, 3])
def test_every_outcome_is_named_or_clean(timed_out: bool, ok: bool, mask_count: int) -> None:
    """No input combination yields an unexplained fallback.

    The producer turns ``use_masks=False`` into the conservative GRIPPER_CLOSURE
    box, so an unnamed one would be an attachment nobody could explain from the
    trace (CLAUDE.md §1.4).
    """
    outcome = resolve_segment_outcome(
        timed_out=timed_out, ok=ok, failure_reason="", mask_count=mask_count
    )
    assert outcome.use_masks is (bool(outcome.reason) is False)
    assert outcome.use_masks or outcome.reason, "a fallback must carry its reason"


def test_mono8_round_trip_preserves_a_real_sam2_mask() -> None:
    """The perception encoder and the HAL decoder agree, pixel for pixel."""
    from openral_perception_ros.segmenter_node import mono8_bytes_from_mask

    mask = _real_mask()
    height, width = mask.shape
    payload = mono8_bytes_from_mask(mask)
    assert len(payload) == height * width
    decoded = decode_mono8_mask(payload, height=height, width=width)
    assert decoded.dtype == np.bool_
    assert np.array_equal(decoded, mask)
    assert int(decoded.sum()) == int(mask.sum()) > 0


def test_mono8_decode_accepts_any_nonzero_pixel() -> None:
    """A mask that arrived as 254 is still a mask, not an empty one."""
    decoded = decode_mono8_mask(bytes([0, 1, 254, 255]), height=2, width=2)
    assert decoded.tolist() == [[False, True], [True, True]]


def test_mono8_decode_rejects_a_size_mismatch() -> None:
    """A truncated payload is a typed error, not a reshaped guess."""
    with pytest.raises(ROSConfigError, match="mono8"):
        decode_mono8_mask(bytes([255, 0, 0]), height=2, width=2)


def test_a_mask_is_only_paired_with_depth_from_the_same_instant() -> None:
    """A mask captured one frame off its depth passes; one several frames off is refused."""
    depth_ns = 5_000_000_000
    skew = VisionAttachmentConfig().mask_depth_max_skew_s
    assert mask_depth_skew_reason([depth_ns], depth_ns, max_skew_s=skew) == ""
    assert mask_depth_skew_reason([depth_ns - 66_000_000], depth_ns, max_skew_s=skew) == ""
    reason = mask_depth_skew_reason(
        [depth_ns, depth_ns + 300_000_000], depth_ns, max_skew_s=skew
    )  # one stale candidate refuses the reply
    assert reason.startswith("ROSPerceptionStale:") and "0.300 s" in reason


def test_a_non_positive_mask_depth_skew_is_refused() -> None:
    with pytest.raises(ROSConfigError, match="mask_depth_max_skew_s"):
        VisionAttachmentBridge(
            None,
            _openarm(),
            config=VisionAttachmentConfig(camera="head_zed", mask_depth_max_skew_s=0.0),
        )


def test_default_config_points_at_the_perception_node_service() -> None:
    """The two halves agree on the service name without a literal in each."""
    from openral_perception_ros.segmenter_node import (
        DEFAULT_SEGMENT_SERVICE as PERCEPTION_DEFAULT,
    )

    assert VisionAttachmentConfig().service_name == DEFAULT_SEGMENT_SERVICE
    assert DEFAULT_SEGMENT_SERVICE == PERCEPTION_DEFAULT


def test_default_deadline_is_bounded_and_barrier_sized() -> None:
    """The wait is finite and stays the order of the ~100 ms barrier it rides in."""
    deadline = VisionAttachmentConfig().deadline_s
    assert 0.0 < deadline <= 1.0


def test_depth_decode_32fc1_is_metres() -> None:
    """A 32FC1 driver frame decodes straight through, zeros preserved."""
    pytest.importorskip("sensor_msgs")
    from openral_hal.depth_cloud import depth_grid_from_image
    from sensor_msgs.msg import Image as RosImage

    grid = np.array([[0.25, 0.0], [1.5, 2.0]], dtype="<f4")
    msg = RosImage()
    msg.height, msg.width = 2, 2
    msg.encoding = "32FC1"
    msg.step = 8
    msg.data = grid.tobytes()
    decoded = depth_grid_from_image(msg)
    assert decoded.dtype == np.float64
    assert decoded.tolist() == [[0.25, 0.0], [1.5, 2.0]]


def test_depth_decode_16uc1_is_millimetres() -> None:
    """A RealSense/OAK-D 16UC1 frame is rescaled to metres."""
    pytest.importorskip("sensor_msgs")
    from openral_hal.depth_cloud import depth_grid_from_image
    from sensor_msgs.msg import Image as RosImage

    grid = np.array([[250, 0], [1500, 2000]], dtype="<u2")
    msg = RosImage()
    msg.height, msg.width = 2, 2
    msg.encoding = "16UC1"
    msg.step = 4
    msg.data = grid.tobytes()
    decoded = depth_grid_from_image(msg)
    assert np.allclose(decoded, [[0.25, 0.0], [1.5, 2.0]])


def test_depth_decode_rejects_an_unsupported_encoding() -> None:
    """An RGB frame on the depth topic is a typed error, not garbage geometry."""
    pytest.importorskip("sensor_msgs")
    from openral_hal.depth_cloud import depth_grid_from_image
    from sensor_msgs.msg import Image as RosImage

    msg = RosImage()
    msg.height, msg.width = 1, 1
    msg.encoding = "rgb8"
    msg.step = 3
    msg.data = bytes(3)
    with pytest.raises(ROSConfigError, match="unsupported depth encoding"):
        depth_grid_from_image(msg)


def test_depth_decode_rejects_a_truncated_payload() -> None:
    """A short buffer never becomes a silently smaller depth frame."""
    pytest.importorskip("sensor_msgs")
    from openral_hal.depth_cloud import depth_grid_from_image
    from sensor_msgs.msg import Image as RosImage

    msg = RosImage()
    msg.height, msg.width = 4, 4
    msg.encoding = "32FC1"
    msg.step = 16
    msg.data = np.zeros(4, dtype="<f4").tobytes()
    with pytest.raises(ROSConfigError, match="payload has 4 samples"):
        depth_grid_from_image(msg)


# ── One leg per gripper (real manifests; ``__init__`` creates no ROS entities) ──


def _openarm() -> RobotDescription:
    return RobotDescription.from_yaml("robots/openarm/robot.yaml")


def test_an_uncalibrated_gripper_refuses_the_bridge() -> None:
    """A gripper with no ``closure_calibration``: a typed error, never guessed thresholds."""
    so101 = RobotDescription.from_yaml("robots/so101_follower/robot.yaml")
    so101 = so101.model_copy(
        update={
            "joints": [j.model_copy(update={"closure_calibration": None}) for j in so101.joints]
        }
    )
    with pytest.raises(ROSConfigError, match="closure_calibration"):
        VisionAttachmentBridge(None, so101, config=VisionAttachmentConfig(camera="wrist"))


def _so101_calibrated() -> RobotDescription:
    """SO-101 with an ILLUSTRATIVE calibration, independent of its sim-measured one."""
    description = RobotDescription.from_yaml("robots/so101_follower/robot.yaml")
    calibration = GripperClosureCalibration(
        closed_position=0.0, closed_rest_offset=0.0, stall_gap=0.1, settle_tolerance=0.01
    )
    joints = [
        j.model_copy(update={"closure_calibration": calibration}) if j.role == "gripper" else j
        for j in description.joints
    ]
    return description.model_copy(update={"joints": joints})


def _action(rows: list[list[float]], names: list[str] | None = None) -> Action:
    return Action(
        control_mode=ControlMode.JOINT_POSITION,
        horizon=len(rows),
        joint_targets=rows,
        joint_names=names,
    )


def test_a_whole_vector_action_commands_both_jaws_from_its_last_row() -> None:
    """Rows in manifest order; the trajectory goal (last row) is the command."""
    description = _openarm()
    bridge = VisionAttachmentBridge(
        None, description, config=VisionAttachmentConfig(camera="head_zed")
    )
    names = [j.name for j in description.joints]
    first, last = [0.0] * len(names), [0.0] * len(names)
    first[names.index("left_gripper")] = 0.7
    last[names.index("left_gripper")] = 0.05
    last[names.index("right_gripper")] = -0.6
    bridge.observe_command(_action([first, last]))
    left, right = bridge._legs
    assert left.trigger.last_command == 0.05
    assert right.trigger.last_command == -0.6


def test_the_applied_jaw_record_is_published_for_the_tracker() -> None:
    """#870: the jaw targets the trigger folds in leave on ``/openral/applied_jaw``, by joint
    name, in the jaw's own units; an action that places no jaw publishes nothing."""
    pytest.importorskip("sensor_msgs")
    from sensor_msgs.msg import JointState as RosJointState

    class _Pub:  # the rclpy publisher at the process boundary: records what it is handed
        msg_type = RosJointState

        def __init__(self) -> None:
            self.sent: list[RosJointState] = []

        def publish(self, msg: RosJointState) -> None:
            self.sent.append(msg)

    description = _openarm()
    bridge = VisionAttachmentBridge(
        None, description, config=VisionAttachmentConfig(camera="head_zed")
    )
    pub = bridge._applied_jaw_pub = _Pub()
    names = [j.name for j in description.joints]
    row = [0.0] * len(names)
    row[names.index("left_gripper")] = 0.05
    row[names.index("right_gripper")] = -0.6
    bridge.observe_command(_action([row]))
    (msg,) = pub.sent
    assert dict(zip(msg.name, msg.position, strict=True)) == {
        "left_gripper": 0.05,
        "right_gripper": -0.6,
    }
    bridge.observe_command(_action([[0.0] * 3], names=["no_such_a", "no_such_b", "no_such_c"]))
    assert len(pub.sent) == 1


def test_a_slot_action_commands_only_the_jaw_it_names() -> None:
    """ADR-0102: a zero-padded slot owns only ``joint_names``; the other hand keeps its command."""
    description = _openarm()
    bridge = VisionAttachmentBridge(
        None, description, config=VisionAttachmentConfig(camera="head_zed")
    )
    left, right = bridge._legs
    right.trigger.command(-0.5)
    slot = [f"left_joint{i}" for i in range(1, 8)] + ["left_gripper"]
    bridge.observe_command(_action([[0.1] * 7 + [0.0] + [0.0] * 8], names=slot))
    assert left.trigger.last_command == 0.0
    assert right.trigger.last_command == -0.5, "a zero pad is not a right-hand close command"


def _openarm_slot_group(left_jaw: float, right_jaw: float, *, tick: int = 1) -> list[Action]:
    """The four actions the real runner dispatches for one OpenArm v2 bimanual tick.

    Built by the runner's own ``_dispatch_slots`` against the real manifest — arm slots
    zero-padded to 16 dof at their manifest indices (``_pad_joint_payload``), gripper
    slots ``GRIPPER_POSITION`` with ``gripper=[value]`` and ``ee_name`` the gripper
    joint — then stamped with the tick the runner adds.
    """
    import importlib.util

    from openral_core import ActionSlot

    src = Path("packages/openral_rskill_ros/openral_rskill_ros/rskill_runner_node.py")
    spec = importlib.util.spec_from_file_location("_bridge_test_rskill_runner_node", src)
    assert spec is not None and spec.loader is not None
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    slots = [
        ActionSlot(
            range=(0, 6),
            control_mode=ControlMode.JOINT_POSITION,
            joint_names=[f"left_joint{i}" for i in range(1, 8)],
        ),
        ActionSlot(range=(7, 7), control_mode=ControlMode.GRIPPER_POSITION, ee="left_gripper"),
        ActionSlot(
            range=(8, 14),
            control_mode=ControlMode.JOINT_POSITION,
            joint_names=[f"right_joint{i}" for i in range(1, 8)],
        ),
        ActionSlot(range=(15, 15), control_mode=ControlMode.GRIPPER_POSITION, ee="right_gripper"),
    ]
    vector = np.array([0.1] * 7 + [left_jaw] + [-0.1] * 7 + [right_jaw], dtype=np.float32)
    group = runner._dispatch_slots(slots, vector, description=_openarm())
    for action in group:
        action.tick_index = tick
        action.runner_session_id = 0xA11CE
    return list(group)


def test_the_real_hals_applied_slot_group_commands_both_jaws() -> None:
    """ADR-0102: the jaws are GRIPPER_POSITION slots; the trigger folds the HAL's composition.

    The OpenArm HAL composes the four slots into one full-dof command and publishes it;
    ``last_applied_action`` is that command, and it is what the lifecycle node hands
    ``observe_command`` — so "short of the command" is measured against what the jaw was
    actually told, not against a second staging of the slots.
    """
    from openral_hal.openarm_real import OpenArmRealHAL

    description = _openarm()
    bridge = VisionAttachmentBridge(
        None, description, config=VisionAttachmentConfig(camera="head_zed")
    )
    left, right = bridge._legs
    published: list[tuple[str, dict[str, object]]] = []
    hal = OpenArmRealHAL(
        publish_fn=lambda topic, msg: published.append((topic, msg)), require_can_links=False
    )
    hal.connect()
    group = _openarm_slot_group(0.0, -0.75)
    assert [a.control_mode for a in group].count(ControlMode.GRIPPER_POSITION) == 2
    for action in group[:-1]:
        hal.send_action(action)
    # Read into a local so the None check does not narrow the property for later reads.
    pending = hal.last_applied_action
    assert pending is None, "an incomplete tick applied nothing"
    hal.send_action(group[-1])
    assert published, "the composed tick reached the controllers"
    applied = hal.last_applied_action
    assert applied is not None
    bridge.observe_command(applied)
    assert (left.trigger.last_command, right.trigger.last_command) == pytest.approx((0.0, -0.75))
    hal.disconnect()


def test_a_slot_handed_to_the_bridge_commands_no_jaw() -> None:
    """The bridge does not stage slots: only the HAL's applied command is folded in."""
    bridge = VisionAttachmentBridge(
        None, _openarm(), config=VisionAttachmentConfig(camera="head_zed")
    )
    for action in _openarm_slot_group(0.0, 0.0, tick=1):
        bridge.observe_command(action)
    assert all(leg.trigger.last_command is None for leg in bridge._legs)


def test_a_right_arm_slot_reads_the_right_jaw_column_not_the_left_pad() -> None:
    """A padded right slot owns ``right_gripper`` at manifest index 15, not at its own index 7.

    Index 7 of a right-hand padded row is ``left_gripper``'s zero pad: read there, a
    right jaw held open reads "commanded closed" and its stall test turns an open hand
    into an ATTACH.
    """
    description = _openarm()
    bridge = VisionAttachmentBridge(
        None, description, config=VisionAttachmentConfig(camera="head_zed")
    )
    left, right = bridge._legs
    left.trigger.command(0.7)
    names = [j.name for j in description.joints]
    row = [0.0] * len(names)
    owned = [f"right_joint{i}" for i in range(1, 8)] + ["right_gripper"]
    for name in owned:
        row[names.index(name)] = -0.1
    row[names.index("right_gripper")] = -0.6  # held open
    bridge.observe_command(_action([row], names=owned))
    assert right.trigger.last_command == pytest.approx(-0.6)
    assert left.trigger.last_command == pytest.approx(0.7), "the left pad commands nothing"
    # And the open right hand never attaches, however long it sits still.
    for tick in range(60):
        bridge.observe_joint_state(_gripper_sample(left=0.7, right=-0.6, stamp_ns=_at(tick)))
    assert not right.trigger.attached


def test_a_compact_row_is_read_positionally() -> None:
    """``len(row) == len(joint_names)``: ``joint_names[i]`` owns ``row[i]``."""
    bridge = VisionAttachmentBridge(
        None, _openarm(), config=VisionAttachmentConfig(camera="head_zed")
    )
    left, right = bridge._legs
    bridge.observe_command(_action([[0.05, -0.6]], names=["left_gripper", "right_gripper"]))
    assert (left.trigger.last_command, right.trigger.last_command) == (0.05, -0.6)
    bridge.observe_command(_action([[-0.3]], names=["right_gripper"]))
    assert (left.trigger.last_command, right.trigger.last_command) == (0.05, -0.3)


def test_a_row_of_any_other_length_commands_nothing() -> None:
    """Neither full dof nor as long as its names: unplaceable, so no jaw command."""
    bridge = VisionAttachmentBridge(
        None, _openarm(), config=VisionAttachmentConfig(camera="head_zed")
    )
    bridge.observe_command(_action([[0.0, 0.0, 0.0]], names=["left_gripper", "right_gripper"]))
    bridge.observe_command(_action([[0.0] * 8]))
    assert all(leg.trigger.last_command is None for leg in bridge._legs)


def test_a_non_joint_position_action_commands_no_jaw() -> None:
    bridge = VisionAttachmentBridge(
        None, _openarm(), config=VisionAttachmentConfig(camera="head_zed")
    )
    bridge.observe_command(
        Action(control_mode=ControlMode.JOINT_VELOCITY, horizon=1, joint_velocities=[[0.0] * 16])
    )
    assert all(leg.trigger.last_command is None for leg in bridge._legs)


def test_the_region_payload_is_the_declared_object_at_the_region() -> None:
    """Design §2.2 handover: the latched region, posed in the attach link, named for the kernel."""
    from openral_core import AttachmentEvidenceKind, DeployScene, PlaceRegion, Pose6D
    from openral_core.geometry import homogeneous_from_quat_xyz
    from openral_hal.vision_attachment_bridge import region_attachment

    scene = DeployScene.from_yaml(
        "tests/unit/fixtures/scenes/openarm_direct_dispatch_grasp.yaml"
    ).grasp_declaration
    assert scene is not None
    region = PlaceRegion(
        frame_id="openarm_base",
        pose=Pose6D(xyz=(0.45, 0.0, 0.09), quat_xyzw=(0, 0, 0, 1), frame_id="openarm_base"),
        half_extents=(0.03, 0.04, 0.05),
        evidence_ref="segment_in_view:test@0",
        stamp_ns=5,
    )
    declaration = scene.model_copy(update={"region": region})
    # attach link <- base: the hand 0.4 m out along x, rotated 90 deg about z.
    half = np.sqrt(0.5)
    t_base_from_link = homogeneous_from_quat_xyz((0.4, 0.0, 0.1), (0.0, 0.0, half, half))
    held = region_attachment(
        declaration,
        attach_link="openarm_left_link7",
        touch_links=("openarm_left_finger_pair",),
        t_link_from_region=np.linalg.inv(t_base_from_link).astype(np.float64),
        stamp_ns=7,
    )
    assert held.object_id == (declaration.object_id or declaration.target_id)
    assert held.evidence_kind is AttachmentEvidenceKind.GRASP_TARGET_REGION
    assert held.attach_link == "openarm_left_link7"
    (prim,) = held.primitives
    assert isinstance(prim.shape, BoxShape)
    assert prim.shape.half_extents_m == (0.03, 0.04, 0.05)
    back = t_base_from_link @ homogeneous_from_quat_xyz(
        held.pose_in_link.xyz, held.pose_in_link.quat_xyzw
    )
    np.testing.assert_allclose(back[:3, 3], (0.45, 0.0, 0.09), atol=1e-9)
    np.testing.assert_allclose(back[:3, :3], np.eye(3), atol=1e-9)


def test_the_region_payload_carries_a_witness_only_on_a_measured_support() -> None:
    """Isaac i42: the region payload still rests on the support it was measured on. Given
    that measured support top, the payload carries the ADR-0092 D6 witness on it — the
    plane under the payload's centre with normal +z in the base frame, both expressed in
    the (yawed) object frame, patch = the payload's footprint, penetration = the extrinsic
    bound capped at the kernel's 10 mm — and the wire's validity flag is set. Without one,
    nothing is attested (the flag stays down: the kernel exempts nothing)."""
    from openral_core import AttachmentEvidenceKind, DeployScene, PlaceRegion, Pose6D
    from openral_core.geometry import homogeneous_from_quat_xyz, yaw_to_quat_xyzw
    from openral_hal.vision_attachment_bridge import region_attachment

    scene = DeployScene.from_yaml(
        "tests/unit/fixtures/scenes/openarm_direct_dispatch_grasp.yaml"
    ).grasp_declaration
    assert scene is not None
    region = PlaceRegion(
        frame_id="openarm_base",
        pose=Pose6D(
            xyz=(0.2613, -0.1976, -0.4351),  # i42's tight fit
            quat_xyzw=yaw_to_quat_xyzw(np.deg2rad(76.0)),
            frame_id="openarm_base",
        ),
        half_extents=(0.069, 0.071, 0.030),
        evidence_ref="segment_in_view:test@0",
        stamp_ns=5,
    )
    declaration = scene.model_copy(update={"region": region})
    t_base_from_link = homogeneous_from_quat_xyz(
        (0.25, -0.2, -0.33), (0.0, 0.7071068, 0.0, 0.7071068)
    )
    support_z = -0.48  # i42's measured table top (its lower face is one 15 mm cell above)
    kwargs: dict[str, Any] = {
        "attach_link": "openarm_right_link7",
        "touch_links": ("openarm_right_finger_pair",),
        "t_link_from_region": np.linalg.inv(t_base_from_link),
        "stamp_ns": 7,
    }
    held = region_attachment(declaration, support_z=support_z, extrinsic_error_m=0.015, **kwargs)
    witness = held.support_contact
    assert witness is not None
    assert witness.support_id == f"map_support_under:{declaration.target_id}"
    assert witness.evidence_kind is AttachmentEvidenceKind.MAP_SUPPORT_PROXIMITY
    assert witness.stamp_ns == 7 == held.stamp_ns
    # The horizontal footprint's half-diagonal: the yaw-only box projected onto the plane.
    assert witness.patch_radius_m == pytest.approx(float(np.linalg.norm(region.half_extents[:2])))
    assert witness.max_penetration_m == pytest.approx(0.01)
    t_base_obj = t_base_from_link @ homogeneous_from_quat_xyz(
        held.pose_in_link.xyz, held.pose_in_link.quat_xyzw
    )
    point = t_base_obj @ np.append(witness.contact_point_in_object, 1.0)
    np.testing.assert_allclose(point[:3], (0.2613, -0.1976, support_z), atol=1e-9)
    normal = t_base_obj[:3, :3] @ np.asarray(witness.contact_normal_in_object)
    np.testing.assert_allclose(normal, (0.0, 0.0, 1.0), atol=1e-9)
    # The object frame is the (yaw-only) region's: the plane sits straight under its centre.
    np.testing.assert_allclose(
        witness.contact_point_in_object, (0.0, 0.0, support_z + 0.4351), atol=1e-9
    )
    np.testing.assert_allclose(witness.contact_normal_in_object, (0.0, 0.0, 1.0), atol=1e-9)
    bare = region_attachment(declaration, **kwargs)
    assert bare.support_contact is None
    assert held.model_copy(update={"support_contact": None}) == bare

    msgs = pytest.importorskip("openral_msgs.msg")
    for payload, valid in ((held, True), (bare, False)):
        wire = msgs.AttachedCollisionObject()
        payload.fill_idl(wire, primitive_factory=msgs.AttachedCollisionPrimitive)
        assert wire.support_contact_valid is valid
    assert wire.support_contact.patch_radius_m == 0.0  # the bare payload sends nothing


def test_the_i50_region_payload_embeds_the_targets_boundary_cell_and_not_the_support() -> None:
    """Isaac i50: after a clean region-payload ATTACH the kernel stopped on the target can's
    own second-layer cell (centre (0.2175, -0.2325, -0.4575)). The kernel exempts an
    attached payload's attach-time contact as embedded residue only at a snapshot distance
    of at most -r/2; against the tight held fit that cell sat at about -4 mm (not residue),
    so a commanded config ~19 mm below the measured one stopped on it. The payload is now
    the box the kernel latched — the held fit closed over the 15 mm cells it touches
    (``_kernel_closure``, as ``GraspTargetLeg.kernel_region`` publishes it): that cell's
    centre is inside, so it is residue (<= -7.5 mm). Grown up only: the support layer under
    the payload keeps a non-negative distance (never residue, HZ-0115-31). Distances are
    the kernel's own 15-axis box/cell SAT (``box_gap_lower_bound_m`` == ``box_box_distance``),
    on the payload as posed back from its attach link."""
    from openral_core import DeployScene, PlaceRegion, Pose6D
    from openral_core.geometry import homogeneous_from_quat_xyz, yaw_to_quat_xyzw
    from openral_core.perception_geometry import VoxelLattice
    from openral_hal._grasp_target_leg import _kernel_closure
    from openral_hal.vision_attachment_bridge import box_gap_lower_bound_m, region_attachment

    r = 0.015
    grid = VoxelLattice(
        "openarm_base",
        (0.0, -0.3, -0.6),
        (0.0, 0.0, 0.0, 1.0),
        r,
        (40, 40, 40),
        np.zeros(40 * 40 * 40, dtype=np.uint8),
    )
    yaw = np.deg2rad(-80.4)
    grow = 0.5 * r * (abs(np.cos(yaw)) + abs(np.sin(yaw)))
    # i50's latched region (0.2642, -0.1875, -0.4288) half (0.0735, 0.0576, 0.0362),
    # unclosed: the held (map-completed) fit the payload used to be.
    tight = PlaceRegion(
        frame_id="openarm_base",
        pose=Pose6D(
            xyz=(0.2642, -0.1875, -0.4288 - r / 4),
            quat_xyzw=yaw_to_quat_xyzw(yaw),
            frame_id="openarm_base",
        ),
        half_extents=(0.0735 - grow, 0.0576 - grow, 0.0362 - r / 4),
        evidence_ref="segment_in_view:i50@0",
        stamp_ns=5,
    )
    closed, note = _kernel_closure(tight, grid)
    assert note == ""
    np.testing.assert_allclose(closed.half_extents, (0.0735, 0.0576, 0.0362), atol=1e-9)
    np.testing.assert_allclose(closed.pose.xyz, (0.2642, -0.1875, -0.4288), atol=1e-9)

    scene = DeployScene.from_yaml(
        "tests/unit/fixtures/scenes/openarm_direct_dispatch_grasp.yaml"
    ).grasp_declaration
    assert scene is not None
    t_base_from_link = homogeneous_from_quat_xyz(
        (0.25, -0.2, -0.33), (0.0, 0.7071068, 0.0, 0.7071068)
    )

    def payload_box(region: PlaceRegion) -> tuple[Any, Any, Any]:
        held = region_attachment(
            scene.model_copy(update={"region": region}),
            attach_link="openarm_right_link7",
            touch_links=("openarm_right_finger_pair",),
            t_link_from_region=np.linalg.inv(t_base_from_link).astype(np.float64),
            stamp_ns=7,
            support_z=-0.48,
        )
        (prim,) = held.primitives
        t = t_base_from_link @ homogeneous_from_quat_xyz(
            held.pose_in_link.xyz, held.pose_in_link.quat_xyzw
        )
        assert isinstance(prim.shape, BoxShape)
        return t[:3, 3], t[:3, :3], np.asarray(prim.shape.half_extents_m)

    def cell(xyz: tuple[float, float, float]) -> tuple[Any, Any, Any]:
        return np.asarray(xyz), np.eye(3), np.full(3, r / 2)

    boundary = cell((0.2175, -0.2325, -0.4575))  # voxel_125244, the can's own 2nd layer
    support = cell((0.2625, -0.1875, -0.4875))  # the table layer under the payload
    d_tight = box_gap_lower_bound_m(payload_box(tight), boundary)
    d_closed = box_gap_lower_bound_m(payload_box(closed), boundary)
    assert -0.5 * r < d_tight < 0.0 and d_tight == pytest.approx(-0.004, abs=5e-4)
    assert d_closed <= -0.5 * r, "the target's own boundary cell is not embedded residue"
    for box in (payload_box(tight), payload_box(closed)):
        assert box_gap_lower_bound_m(box, support) >= 0.0, "the support layer became residue"


def test_a_bimanual_bridge_builds_one_leg_per_gripper() -> None:
    """OpenArm's two hands each get a trigger, a producer and a unique object id."""
    bridge = VisionAttachmentBridge(
        None, _openarm(), config=VisionAttachmentConfig(camera="head_zed")
    )
    assert bridge.gripper_joint_names == ("left_gripper", "right_gripper")
    left, right = bridge._legs
    assert left.producer.attach_link == "openarm_left_link7"
    assert right.producer.attach_link == "openarm_right_link7"
    assert left.object_id == "grasped_payload:left_gripper"
    assert left.object_id != right.object_id
    assert bridge.attachment_action_ack_ready()


def test_the_bimanual_tcp_is_the_gripper_joint_origin_without_tf() -> None:
    """The TCP comes from the manifest, so a link missing from TF cannot break it."""
    description = _openarm()
    bridge = VisionAttachmentBridge(
        None, description, config=VisionAttachmentConfig(camera="head_zed")
    )
    left_joint = next(j for j in description.joints if j.name == "left_gripper")
    left = bridge._legs[0]
    assert left.tcp_in_link == left_joint.origin_xyz == (-0.00143, -0.018, -0.068)
    assert left.tcp_frame == ""


def test_a_single_tcp_frame_override_is_refused_on_two_grippers() -> None:
    """``tcp_frame`` cannot say which hand it means, so it is a typed error."""
    with pytest.raises(ROSConfigError, match="single-gripper"):
        VisionAttachmentBridge(
            None,
            _openarm(),
            config=VisionAttachmentConfig(camera="head_zed", tcp_frame="openarm_left_hand_tcp"),
        )


def test_the_single_gripper_bridge_keeps_its_tf_tcp() -> None:
    """SO-101 still looks its TCP up as the moving jaw through tf2, as before."""
    bridge = VisionAttachmentBridge(
        None, _so101_calibrated(), config=VisionAttachmentConfig(camera="wrist")
    )
    (leg,) = bridge._legs
    assert leg.producer.attach_link == "gripper"
    assert leg.tcp_frame == "moving_jaw"


def test_tf_frames_maps_an_attach_link_to_its_published_name() -> None:
    """OpenArm's ``link7`` is published as ``ee_base_link``; unmapped links pass through."""
    mapped = VisionAttachmentBridge(
        None,
        _openarm(),
        config=VisionAttachmentConfig(
            camera="head_zed",
            tf_frames={"openarm_left_link7": "openarm_left_ee_base_link"},
        ),
    )
    assert mapped.tf_frame("openarm_left_link7") == "openarm_left_ee_base_link"
    assert mapped.tf_frame("openarm_right_link7") == "openarm_right_link7"
    plain = VisionAttachmentBridge(
        None, _openarm(), config=VisionAttachmentConfig(camera="head_zed")
    )
    assert plain.tf_frame("openarm_left_link7") == "openarm_left_link7"


def test_tf_frames_rejects_a_link_the_manifest_does_not_have() -> None:
    """A mapping for a non-existent link is a typo, not a silent no-op."""
    with pytest.raises(ROSConfigError, match="not links of"):
        VisionAttachmentBridge(
            None,
            _openarm(),
            config=VisionAttachmentConfig(
                camera="head_zed", tf_frames={"openarm_left_ee_base_link": "x"}
            ),
        )


def _at(tick: int) -> int:
    """Stamp of the ``tick``-th 30 Hz sample."""
    return 1_000_000_000 + tick * 33_333_333


def _gripper_sample(*, left: float | None, right: float | None, stamp_ns: int) -> JointState:
    """One OpenArm read carrying a jaw position for whichever grippers have a value.

    Effort is the real driver's: a zero for every joint, every tick.
    """
    named = [
        (name, value)
        for name, value in (("left_gripper", left), ("right_gripper", right))
        if value is not None
    ]
    return JointState(
        name=[name for name, _ in named] or ["left_joint1"],
        position=[value for _, value in named] or [0.0],
        effort=[0.0] * max(len(named), 1),
        stamp_ns=stamp_ns,
    )


def test_the_heartbeat_evidence_needs_every_gripper_for_n_samples_in_a_row() -> None:
    """Evidence is live only after N complete samples; one hand going quiet restarts it.

    Real bimanual bridge, no ROS: ``observe_joint_state`` with unloaded jaws
    fires no event, so it never touches the (absent) node.
    """
    bridge = VisionAttachmentBridge(
        None, _openarm(), config=VisionAttachmentConfig(camera="head_zed")
    )
    unloaded = 0.01  # an open-ish jaw, no command yet: present, never an event
    now = time.monotonic
    for tick in range(2):
        bridge.observe_joint_state(
            _gripper_sample(left=unloaded, right=unloaded, stamp_ns=_at(tick))
        )
    assert not bridge._evidence.live(now_s=now()), "two samples are under the debounce"
    bridge.observe_joint_state(_gripper_sample(left=unloaded, right=None, stamp_ns=_at(2)))
    bridge.observe_joint_state(_gripper_sample(left=unloaded, right=unloaded, stamp_ns=_at(3)))
    assert not bridge._evidence.live(now_s=now()), "a missing hand must restart the count"
    for tick in range(4, 6):
        bridge.observe_joint_state(
            _gripper_sample(left=unloaded, right=unloaded, stamp_ns=_at(tick))
        )
    assert bridge._evidence.live(now_s=now())
    assert not bridge._evidence.live(now_s=now() + 0.6), "evidence older than 0.5 s is dead"
    bridge.observe_joint_state(_gripper_sample(left=float("nan"), right=unloaded, stamp_ns=_at(6)))
    assert not bridge._evidence.live(now_s=now()), "a non-finite jaw position is a dead channel"
    assert bridge.missing_position_ticks == 2
    later = now() + 1.0
    bridge._evidence.observe(complete=True, stamp_ns=_at(7), now_s=later)
    assert not bridge._evidence.live(now_s=later), "a channel back from a gap must re-earn N"


def test_a_repeated_cached_joint_state_is_no_heartbeat_evidence() -> None:
    """One cached sample re-read every tick (stamp jittering by us) never makes evidence live.

    Nor does it keep evidence alive once real samples stop: liveness is refreshed only by
    a new sample.
    """
    bridge = VisionAttachmentBridge(
        None, _openarm(), config=VisionAttachmentConfig(camera="head_zed")
    )
    for i in range(30):
        jitter = (i % 5 - 2) * 1_000
        bridge.observe_joint_state(_gripper_sample(left=0.5, right=-0.5, stamp_ns=_at(0) + jitter))
    assert not bridge._evidence.live(now_s=time.monotonic()), "one sample, re-read, is one sample"
    for tick in range(1, 4):
        bridge.observe_joint_state(_gripper_sample(left=0.5, right=-0.5, stamp_ns=_at(tick)))
    assert bridge._evidence.live(now_s=time.monotonic())
    last_s = time.monotonic()
    bridge._evidence.observe(complete=True, stamp_ns=_at(3) + 2_000, now_s=last_s + 0.4)
    assert not bridge._evidence.live(now_s=last_s + 0.6), "a re-read refreshed liveness"
    assert all(leg.trigger.repeated_samples == 29 for leg in bridge._legs)


def test_heartbeat_evidence_counts_samples_and_restarts_across_a_gap() -> None:
    """Aligned with the trigger: ``consecutive_s`` AND ``consecutive_samples``, gap resets.

    Two samples 70 ms apart span ``consecutive_s`` (0.06 s) but are one short of the 3
    samples; samples 0.2 s apart (over ``max_gap_s``) never accumulate a run.
    """
    evidence = _JawEvidence(PositionStallConfig(), timeout_s=10.0)
    now = time.monotonic()
    for k in range(2):
        evidence.observe(complete=True, stamp_ns=k * 70_000_000, now_s=now)
    assert not evidence.live(now_s=now), "two late samples are under the sample count"
    evidence.observe(complete=True, stamp_ns=2 * 70_000_000, now_s=now)
    assert evidence.live(now_s=now)
    sparse = _JawEvidence(PositionStallConfig(), timeout_s=10.0)
    for k in range(20):
        sparse.observe(complete=True, stamp_ns=k * 200_000_000, now_s=now)
    assert not sparse.live(now_s=now), "a sample-time gap must restart the run"


def test_the_segment_request_is_sent_in_the_cameras_optical_frame() -> None:
    """Empty ``frame_id`` and the prompts carried by ``T_cam_from_link``.

    The segmenter reads an empty frame as "already in my optical frame", so the
    points must be the attach-link prompts moved through the inverse of the
    tf2 ``link <- camera`` transform the bridge already holds.
    """
    pytest.importorskip("openral_msgs")
    from openral_core.geometry import homogeneous_from_quat_xyz
    from openral_hal.vision_attachment_bridge import build_segment_request

    # A generic link <- optical transform (non-trivial rotation and offset).
    half = np.sqrt(0.5)
    t_link_from_cam = homogeneous_from_quat_xyz((0.1, -0.2, 0.35), (half, 0.0, half, 0.0))
    tcp = (-0.00143, -0.018, -0.068)  # OpenArm left_gripper origin_xyz
    tip = (0.0, 0.03, -0.1)
    request = build_segment_request(
        stamp_ns=1_500_000_000,
        camera="head_zed",
        t_link_from_cam=t_link_from_cam,
        tcp_in_link=tcp,
        negatives_in_link=[tip],
    )
    t_cam_from_link = np.linalg.inv(t_link_from_cam)
    assert request.frame_id == ""
    assert request.camera == "head_zed"
    assert (request.stamp.sec, request.stamp.nanosec) == (1, 500_000_000)
    for sent, point in ((request.tcp_point, tcp), (request.negative_points[0], tip)):
        np.testing.assert_allclose(
            (sent.x, sent.y, sent.z), (t_cam_from_link @ np.array([*point, 1.0]))[:3]
        )


def _so101_slot_group(jaw: float, *, tick: int, named: bool = True) -> list[Action]:
    """One SO-101 tick as the runner dispatches it: a padded arm slot + a gripper slot."""
    description = _so101_calibrated()
    arm = [j.name for j in description.joints if j.role != "gripper"]
    gripper = next(j.name for j in description.joints if j.role == "gripper")
    row = [0.1] * len(arm)  # the sim packer's arm-only width; names place it either way
    return [
        Action(
            control_mode=ControlMode.JOINT_POSITION,
            horizon=1,
            joint_targets=[row],
            joint_names=arm if named else None,
            tick_index=tick,
            tick_group_size=2,
            runner_session_id=0xA11CE,
        ),
        Action(
            control_mode=ControlMode.GRIPPER_POSITION,
            horizon=1,
            gripper=[jaw],
            ee_name=gripper,
            tick_index=tick,
            tick_group_size=2,
            runner_session_id=0xA11CE,
        ),
    ]


def test_the_sim_attached_hals_applied_slot_group_commands_the_jaw() -> None:
    """``SimAttachedHAL`` exposes ``last_applied_action`` too, so its groups reach the trigger.

    It had none: the lifecycle node logged once and kept the trigger's last command — the
    start-pose ramp's close — while the policy opened the jaw through slot groups, so an
    open, stationary jaw read as a stall. The composed group is the command; a group that
    does not compose still reports its jaw target (``gripper_targets_action``), and only a
    group with no placeable jaw target reads as unknown (``None``).
    """
    from openral_hal.sim_attached import SimAttachedHAL

    from tests.unit.fakes.fake_sim_env import FakeSimEnv

    description = _so101_calibrated()
    bridge = VisionAttachmentBridge(
        None, description, config=VisionAttachmentConfig(camera="wrist")
    )
    (leg,) = bridge._legs
    hal = SimAttachedHAL(FakeSimEnv(action_dim=len(description.joints)), description)
    hal.connect()
    arm = [j.name for j in description.joints if j.role != "gripper"]
    ramp = Action(
        control_mode=ControlMode.JOINT_POSITION,
        horizon=1,
        joint_targets=[[0.0] * len(arm)],
        joint_names=arm,
    )
    hal.send_action(ramp)
    assert hal.last_applied_action is ramp, "an ungrouped action is applied as sent"
    leg.trigger.command(0.0)  # the start-pose ramp closed the jaw
    first, last = _so101_slot_group(0.6, tick=1)
    hal.send_action(first)
    assert hal.last_applied_action is ramp, "a staged slot applied nothing"
    hal.send_action(last)
    assert hal.last_committed_tick == 1
    applied = hal.last_applied_action
    assert applied is not None and applied.tick_group_size <= 1
    bridge.observe_command(applied)
    assert leg.trigger.last_command == pytest.approx(0.6), "the group opened the jaw"
    for slot in _so101_slot_group(0.0, tick=2, named=False):
        hal.send_action(slot)
    assert hal.last_committed_tick == 2, "the sim applied it"
    # An arm slot with no joint_names may have written the jaw: nothing readable
    # can vouch for the jaw's target, so the record is None and the command clears.
    assert hal.last_applied_action is None, "an unreadable writer hides every jaw target"
    bridge.clear_command()
    assert leg.trigger.last_command is None, "an unknown command must not stay a close"
    blind = [slot.model_copy(update={"ee_name": None}) for slot in _so101_slot_group(0.6, tick=3)]
    for slot in blind:
        hal.send_action(slot)
    assert hal.last_committed_tick == 3
    assert hal.last_applied_action is None, "no jaw target anyone can place: unknown"
    bridge.clear_command()
    assert leg.trigger.last_command is None


def test_the_bridge_derives_its_trigger_windows_from_the_manifest_rate() -> None:
    """No config passed: the trigger and heartbeat windows follow ``control_rate_hz``."""
    description = _openarm()
    expected = PositionStallConfig.for_rate(description.control_rate_hz or 0.0)
    bridge = VisionAttachmentBridge(
        None, description, config=VisionAttachmentConfig(camera="head_zed")
    )
    assert bridge._evidence._config == expected
    assert all(leg.trigger._config == expected for leg in bridge._legs)
    assert description.action_spec is not None
    slow = description.model_copy(
        update={"action_spec": description.action_spec.model_copy(update={"control_freq_hz": 10.0})}
    )
    slow_bridge = VisionAttachmentBridge(
        None, slow, config=VisionAttachmentConfig(camera="head_zed")
    )
    assert slow_bridge._evidence._config.max_gap_s == pytest.approx(0.4)


def test_heartbeat_evidence_goes_live_on_a_jittered_10_hz_stream() -> None:
    """At 10 Hz the 30 Hz-tuned gap withheld the heartbeat forever; the derived one does not."""
    now = time.monotonic()
    stamps = [k * 100_000_000 + (13_000_000 if k % 2 else -9_000_000) for k in range(1, 8)]
    fixed = _JawEvidence(PositionStallConfig(), timeout_s=10.0)
    derived = _JawEvidence(PositionStallConfig.for_rate(10.0), timeout_s=10.0)
    for stamp in stamps:
        fixed.observe(complete=True, stamp_ns=stamp, now_s=now)
        derived.observe(complete=True, stamp_ns=stamp, now_s=now)
    assert not fixed.live(now_s=now)
    assert derived.live(now_s=now)


def test_the_jaw_evidence_timeout_stretches_only_on_the_idle_stepping_sim_twin() -> None:
    """``hal_mode:=real`` keeps the configured timeout, whatever else the node carries.

    The real OpenArm node also builds a ``SimSensorBridge`` (it has an ``idle_hold_s``);
    stretching on that alone turned a 0.5 s jaw-evidence timeout into ~2.1 s, past the
    kernel's 500 ms attached deadline, so a dead jaw channel kept a fresh heartbeat.
    """
    twin = {"idle_hold_s": 2.0, "configured_s": 0.5, "rate_hz": 40.0}
    assert twin_jaw_evidence_timeout_s(hal_mode="real", hal_idle_steps=True, **twin) is None
    assert twin_jaw_evidence_timeout_s(hal_mode="real", hal_idle_steps=False, **twin) is None
    assert twin_jaw_evidence_timeout_s(hal_mode="sim", hal_idle_steps=False, **twin) is None
    assert (
        twin_jaw_evidence_timeout_s(
            hal_mode="sim", hal_idle_steps=True, idle_hold_s=None, configured_s=0.5, rate_hz=40.0
        )
        is None
    ), "no idle stepper behind the bridge: no stretch"
    assert twin_jaw_evidence_timeout_s(
        hal_mode="sim", hal_idle_steps=True, **twin
    ) == pytest.approx(2.1)
    assert twin_jaw_evidence_timeout_s(
        hal_mode="sim", hal_idle_steps=True, idle_hold_s=2.0, configured_s=3.0, rate_hz=40.0
    ) == pytest.approx(3.0), "never lowered"


def test_the_twins_evidence_run_spans_a_reinference_pause_and_real_hardwares_does_not() -> None:
    """A 1.5 s pause inside the twin's 2.1 s timeout keeps the run; real resets on it.

    On the twin the first sample after the pause otherwise restarted the run, withholding
    evidence for ``consecutive_samples`` periods right as the arm moves again. A gap past
    the timeout still restarts the twin's run.
    """
    config = PositionStallConfig.for_rate(30.0)
    twin = _JawEvidence(config, timeout_s=2.1, spans_gaps=True)
    real = _JawEvidence(config, timeout_s=2.1)
    for evidence in (twin, real):
        for tick in range(4):
            evidence.observe(complete=True, stamp_ns=_at(tick), now_s=tick / 30.0)
        assert evidence.live(now_s=0.1)
        evidence.observe(complete=True, stamp_ns=_at(3) + 1_500_000_000, now_s=1.6)
    assert twin.live(now_s=1.6), "a pause inside the timeout broke the twin's run"
    assert not real.live(now_s=1.6), "real hardware must restart the run on a gap"
    twin.observe(complete=True, stamp_ns=_at(3) + 3_700_000_000, now_s=3.7)
    assert not twin.live(now_s=3.7), "a gap past the timeout must restart the run"


def test_a_malformed_mask_reply_falls_back_and_releases_the_barrier() -> None:
    """Review finding: ``decode_mono8_mask`` raising ``ROSConfigError`` on a reply whose mask
    bytes do not match its shape escaped ``_on_reply`` after the deadline timer was cancelled
    and the request cleared — killing the executor's spin with the barrier shut. It must
    resolve exactly as the deadline path does: the conservative GRIPPER_CLOSURE box, the
    barrier released."""
    pytest.importorskip("openral_msgs")
    rclpy = pytest.importorskip("rclpy")
    from openral_core import AttachmentEvidenceKind
    from openral_msgs.srv import SegmentInView
    from rclpy.task import Future
    from sensor_msgs.msg import Image as ImageMsg

    rclpy.init()
    try:
        node = rclpy.create_node("test_vision_attachment_malformed_mask")
        try:
            ready: list[bool] = []
            bridge = VisionAttachmentBridge(
                node, _so101_calibrated(), on_perception_ready=lambda: ready.append(True)
            )
            (leg,) = bridge._legs
            leg.pending = True  # ``_begin_segmentation`` closed the barrier
            future = Future()
            leg.inflight = future
            response = SegmentInView.Response()
            response.ok = True
            mask = ImageMsg(height=4, width=4, encoding="mono8")
            mask.data = bytes(3)  # 3 bytes for a 4x4 mask: malformed
            response.masks = [mask]
            future.set_result(response)
            bridge._on_reply(
                leg,
                future,
                generation=leg.generation,
                stamp_ns=1_000_000_000,
                t_link_from_cam=np.eye(4),
                tcp_in_link=(0.0, 0.0, 0.0),
                depth_entry=(np.zeros((4, 4)), 1_000_000_000, "cam"),
            )
            assert not leg.pending and ready == [True], "the barrier stayed shut"
            assert bridge.attachment_action_ack_ready()
            assert leg.attachment is not None
            assert leg.attachment.evidence_kind is AttachmentEvidenceKind.GRIPPER_CLOSURE
        finally:
            node.destroy_node()
    finally:
        rclpy.shutdown()


def test_a_reply_is_checked_against_the_depth_frame_its_request_named(
    capfd: pytest.CaptureFixture[str],
) -> None:
    """The ATTACH request names a depth frame; its masks meet that frame, not the newer one
    cached by the time the reply lands (a slow segmenter refused every mask against it)."""
    pytest.importorskip("openral_msgs")
    rclpy = pytest.importorskip("rclpy")
    from openral_msgs.srv import SegmentInView
    from rclpy.task import Future
    from sensor_msgs.msg import Image as ImageMsg

    asked_ns, later_ns = 26_000_000_000, 26_500_000_000
    rclpy.init()
    try:
        node = rclpy.create_node("test_vision_attachment_reply_depth")
        try:
            bridge = VisionAttachmentBridge(node, _so101_calibrated())
            (leg,) = bridge._legs
            bridge._depth = (np.zeros((4, 4)), later_ns, "cam")  # landed meanwhile
            for depth_ns in (asked_ns, later_ns):
                leg.pending = True
                future = Future()
                leg.inflight = future
                mask = ImageMsg(height=4, width=4, encoding="mono8", step=4)
                mask.header.stamp.sec, mask.header.stamp.nanosec = divmod(asked_ns, 10**9)
                mask.data = bytes([255] * 16)
                future.set_result(SegmentInView.Response(ok=True, masks=[mask]))
                bridge._on_reply(
                    leg,
                    future,
                    generation=leg.generation,
                    stamp_ns=asked_ns,
                    t_link_from_cam=np.eye(4),
                    tcp_in_link=(0.0, 0.0, 0.0),
                    depth_entry=(np.zeros((4, 4)), depth_ns, "cam"),
                )
                err = capfd.readouterr().err
                skewed = "mask captured 0.500 s from the depth frame" in err
                assert skewed == (depth_ns != asked_ns), err
        finally:
            node.destroy_node()
    finally:
        rclpy.shutdown()


_SELF_FILTERED = "/openral/world_cloud/self_filtered"


def test_the_self_filtered_cloud_cache_matches_by_capture_stamp_and_is_torn_down() -> None:
    """``kept_points`` hands back the self-filter's cloud nearest the depth frame's capture
    within the mask/depth skew bound (clouds are best-effort and some are lost: Isaac i30 had
    one in three, so an exact match left every fit unfiltered), never one further away, and
    the bridge's subscription to it goes with
    ``teardown``: the lifecycle node rebuilds the bridge on every activate, and a leaked
    full-resolution ``PointCloud2`` subscription kept every dead bridge decoding clouds."""
    pytest.importorskip("openral_msgs")
    rclpy = pytest.importorskip("rclpy")
    from sensor_msgs_py import point_cloud2
    from std_msgs.msg import Header

    def cloud(stamp_ns: int, points: NDArray[np.float32]) -> Any:
        header = Header(frame_id="openarm_base")
        header.stamp.sec, header.stamp.nanosec = divmod(stamp_ns, 1_000_000_000)
        return point_cloud2.create_cloud_xyz32(header, points.tolist())

    def on_topic(node: Any) -> int:
        return [sub.topic_name for sub in node.subscriptions].count(_SELF_FILTERED)

    rclpy.init()
    try:
        node = rclpy.create_node("test_vision_attachment_kept_cloud")
        try:
            config = VisionAttachmentConfig(
                camera="head_zed", self_filtered_cloud_topic=_SELF_FILTERED
            )
            for _ in range(2):  # two activate cycles, each with a freshly built bridge
                bridge = VisionAttachmentBridge(node, _openarm(), config=config)
                bridge.setup()
                try:
                    assert on_topic(node) == 1
                    points = np.array([[0.45, 0.0, 0.10], [0.46, 0.01, 0.12]], dtype=np.float32)
                    stamp = 12 * 1_000_000_000 + 345_000_000
                    bridge._on_kept_cloud(cloud(stamp, points))
                    for probe in (stamp, stamp + 100_000_000, stamp - 100_000_000):
                        kept = bridge.kept_points(probe, "openarm_base")
                        assert kept is not None
                        np.testing.assert_allclose(kept, points, atol=1e-6)
                    assert bridge.kept_points(stamp + 101_000_000, "openarm_base") is None
                    # The nearest capture wins, not the newest.
                    later = points + np.float32(1.0)
                    bridge._on_kept_cloud(cloud(stamp + 150_000_000, later))
                    near = bridge.kept_points(stamp + 60_000_000, "openarm_base")
                    assert near is not None
                    np.testing.assert_allclose(near, points, atol=1e-6)
                    far = bridge.kept_points(stamp + 90_000_000, "openarm_base")
                    assert far is not None
                    np.testing.assert_allclose(far, later, atol=1e-6)
                    for i in range(2, 10):  # eight newer captures roll the first one out
                        bridge._on_kept_cloud(cloud(stamp + i * 150_000_000, points))
                    assert bridge.kept_points(stamp, "openarm_base") is None
                    assert bridge.kept_points(stamp + 1_350_000_000, "openarm_base") is not None
                finally:
                    bridge.teardown()
                assert on_topic(node) == 0, "the self-filtered subscription outlived teardown"
                assert not bridge._kept_clouds
        finally:
            node.destroy_node()
    finally:
        rclpy.shutdown()


def test_each_close_logs_the_trigger_counters_once_at_attach_or_give_up(
    capfd: pytest.CaptureFixture[str],
) -> None:
    """Isaac i24-i29 closed the jaw six times and never logged why no ATTACH came. A close
    (command within ``stall_gap`` of closed, jaws empty) logs once as it starts and once at
    its outcome: the ATTACH, or the command leaving the band without one — with the gap
    resets and repeated samples of that close, and how near the last sample came."""
    pytest.importorskip("openral_msgs")
    rclpy = pytest.importorskip("rclpy")

    def close(bridge: VisionAttachmentBridge, target: float) -> None:
        bridge.observe_command(
            Action(
                control_mode=ControlMode.JOINT_POSITION,
                horizon=1,
                joint_names=["left_gripper"],
                joint_targets=[[target]],
            )
        )

    def read(bridge: VisionAttachmentBridge, q: float, stamp_ns: int) -> None:
        bridge.observe_joint_state(
            JointState(
                name=["left_gripper", "right_gripper"],
                position=[q, 0.0],
                effort=[0.0, 0.0],
                stamp_ns=stamp_ns,
            )
        )

    rclpy.init()
    try:
        node = rclpy.create_node("test_vision_attachment_close_log")
        try:
            bridge = VisionAttachmentBridge(
                node, _openarm(), config=VisionAttachmentConfig(camera="head_zed")
            )
            period = 1_000_000_000 // 30
            close(bridge, 0.0)  # a close opened again before the jaw ever stalls
            read(bridge, 0.5, period)
            read(bridge, 0.4, 2 * period)
            close(bridge, 1.0)
            read(bridge, 0.5, 3 * period)
            close(bridge, 0.0)
            # Stalled 0.2 rad short; a cached sample read twice and a 0.3 s gap that
            # restarts the windows once, then the ATTACH.
            stamps = [(4 + k) * period for k in range(4)]
            stamps += [stamps[-1], *(stamps[-1] + 300_000_000 + k * period for k in range(8))]
            for t in stamps:
                read(bridge, 0.2, t)
            close(bridge, 1.0)  # open: the close that attached ends quietly
            read(bridge, 0.2, stamps[-1] + period)
            bridge.teardown()
        finally:
            node.destroy_node()
    finally:
        rclpy.shutdown()
    err = capfd.readouterr().err
    assert err.count("grasp trigger left_gripper: close commanded") == 2, err
    assert "left_gripper: no ATTACH before the close ended — this close: 0 gap resets" in err
    assert "left_gripper: ATTACH — this close: 1 gap resets, 1 repeated samples" in err
    assert "last short_of_command=0.2000, settle spread=0.0000" in err
    assert err.count("this close:") == 2, "an outcome logged more than once per close"
    assert "right_gripper: close commanded" not in err, "an uncommanded jaw logged a close"


def test_grasp_events_carry_what_the_trigger_computed() -> None:
    """Issue #418: every ATTACH / DETACH goes out on ``/openral/grasp_events`` with the
    kind, the hand, the jaw measured / commanded / held, and the confirming sample's
    source stamp (sim clock in sim) — never the node clock."""
    pytest.importorskip("openral_msgs")
    rclpy = pytest.importorskip("rclpy")
    from openral_msgs.msg import GraspEvent as GraspEventMsg
    from rclpy.qos import QoSDurabilityPolicy, QoSProfile, QoSReliabilityPolicy

    rclpy.init()
    try:
        node = rclpy.create_node("test_vision_attachment_grasp_events")
        listener = rclpy.create_node("test_vision_attachment_grasp_events_rx")
        try:
            got: list[Any] = []
            listener.create_subscription(
                GraspEventMsg,
                "/openral/grasp_events",
                got.append,
                QoSProfile(
                    depth=10,
                    reliability=QoSReliabilityPolicy.RELIABLE,
                    durability=QoSDurabilityPolicy.VOLATILE,
                ),
            )
            bridge = VisionAttachmentBridge(
                node, _openarm(), config=VisionAttachmentConfig(camera="head_zed")
            )
            bridge.setup()
            leg = bridge._legs[0]
            assert leg.joint_name == "left_gripper"
            fired: list[tuple[bool, int]] = []  # (attached after, stamp) at each flip

            def step(command: float, q: float, stamp_ns: int) -> None:
                bridge.observe_command(
                    Action(
                        control_mode=ControlMode.JOINT_POSITION,
                        horizon=1,
                        joint_names=["left_gripper"],
                        joint_targets=[[command]],
                    )
                )
                before = leg.trigger.attached
                bridge.observe_joint_state(
                    JointState(
                        name=["left_gripper", "right_gripper"],
                        position=[q, 0.0],
                        effort=[0.0, 0.0],
                        stamp_ns=stamp_ns,
                    )
                )
                if leg.trigger.attached != before:
                    fired.append((leg.trigger.attached, stamp_ns))

            # Closed on a 0.2 rad object, then commanded open and the jaw opens past it.
            for tick in range(12):
                step(0.0, 0.2, _at(tick))
            for tick in range(12, 24):
                step(1.0, 0.4, _at(tick))
            deadline = time.monotonic() + 5.0
            while len(got) < 2 and time.monotonic() < deadline:
                rclpy.spin_once(listener, timeout_sec=0.1)
            bridge.teardown()
        finally:
            listener.destroy_node()
            node.destroy_node()
    finally:
        rclpy.shutdown()
    assert [attached for attached, _ in fired] == [True, False]
    assert [m.kind for m in got] == [GraspEventMsg.KIND_ATTACH, GraspEventMsg.KIND_DETACH]
    attach, detach = got
    for msg, (_, stamp_ns) in zip(got, fired, strict=True):
        assert msg.gripper_joint == "left_gripper"
        assert msg.hand_link == leg.producer.attach_link
        assert msg.stamp.sec * 1_000_000_000 + msg.stamp.nanosec == stamp_ns
    assert (attach.jaw_measured, attach.jaw_commanded, attach.hold_position) == (0.2, 0.0, 0.2)
    # The DETACH reports the hold it released, not the trigger's cleared one.
    assert (detach.jaw_measured, detach.jaw_commanded, detach.hold_position) == (0.4, 1.0, 0.2)


def _fire_attach(bridge: VisionAttachmentBridge) -> None:
    """Close the left jaw on a 0.2 rad object until the trigger ATTACHes."""
    for tick in range(12):
        bridge.observe_command(
            Action(
                control_mode=ControlMode.JOINT_POSITION,
                horizon=1,
                joint_names=["left_gripper"],
                joint_targets=[[0.0]],
            )
        )
        bridge.observe_joint_state(
            JointState(
                name=["left_gripper", "right_gripper"],
                position=[0.2, 0.0],
                effort=[0.0, 0.0],
                stamp_ns=_at(tick),
            )
        )


@pytest.mark.parametrize("tracker_owned", [False, True])
def test_with_the_tracker_owning_attachment_state_an_attach_is_only_an_event(
    tracker_owned: bool,
) -> None:
    """Issue #418 ``tracking`` / ``on`` (``publish_attachment_state=False``): the tracker binds from
    ``/openral/grasp_events`` and segments on its own, so the bridge runs no grasp/place leg
    and resolves no payload for the ATTACH (no ``SegmentInView`` client, nothing to segment);
    it still holds the action ack for the tracker's binding (see the next test). ``off``
    (the control) builds every legacy producer and resolve a payload: here the
    typed no-depth fallback, as no depth frame is fed."""
    pytest.importorskip("openral_msgs")
    rclpy = pytest.importorskip("rclpy")

    rclpy.init()
    try:
        node = rclpy.create_node("test_vision_attachment_tracker_owned")
        try:
            bridge = VisionAttachmentBridge(
                node,
                _openarm(),
                config=VisionAttachmentConfig(
                    camera="head_zed",
                    grasp_target_enabled=True,
                    place_target_enabled=True,
                    publish_attachment_state=not tracker_owned,
                ),
            )
            bridge.setup()
            leg = bridge._legs[0]
            _fire_attach(bridge)
            assert leg.trigger.attached
            legs = (bridge._grasp_target, bridge._place_target, bridge._client)
            publisher = bridge._attachment_pub
            bridge.teardown()
        finally:
            node.destroy_node()
    finally:
        rclpy.shutdown()
    assert (leg.attachment is None) is tracker_owned
    if tracker_owned:
        assert all(x is None for x in legs) and publisher is None
    else:
        assert all(x is not None for x in legs) and publisher is not None


@pytest.mark.parametrize("revision_arrives", [True, False])
def test_a_tracker_owned_attach_holds_the_ack_until_the_trackers_next_revision(
    revision_arrives: bool,
) -> None:
    """#418 ``tracking`` / ``on``: acking the ATTACH tick before the tracker's binding is on
    ``/openral/attachment_state`` would resume motion with the kernel still checking the
    pre-grasp set. The ack is held until a revision newer than the one seen at the ATTACH
    (a heartbeat of the same revision does not release it), and, as a segmentation is,
    for at most ``deadline_s``: past it the barrier releases, notifying the node."""
    pytest.importorskip("openral_msgs")
    rclpy = pytest.importorskip("rclpy")
    from openral_msgs.msg import AttachmentState
    from rclpy.qos import QoSDurabilityPolicy, QoSProfile, QoSReliabilityPolicy

    def spin_until(cond: Callable[[], bool], timeout_s: float) -> bool:
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            rclpy.spin_once(node, timeout_sec=0.02)
            if cond():
                return True
        return cond()

    def publish(revision: int) -> None:
        msg = AttachmentState()
        msg.revision = revision
        tracker.publish(msg)

    rclpy.init()
    try:
        node = rclpy.create_node("test_vision_attachment_tracker_barrier")
        try:
            tracker = node.create_publisher(
                AttachmentState,
                "/openral/attachment_state",
                QoSProfile(
                    reliability=QoSReliabilityPolicy.RELIABLE,
                    durability=QoSDurabilityPolicy.TRANSIENT_LOCAL,
                    depth=1,
                ),
            )
            notified: list[bool] = []
            bridge = VisionAttachmentBridge(
                node,
                _openarm(),
                on_perception_ready=lambda: notified.append(True),
                config=VisionAttachmentConfig(
                    camera="head_zed",
                    publish_attachment_state=False,
                    deadline_s=30.0 if revision_arrives else 0.2,
                ),
            )
            bridge.setup()
            publish(10)
            assert spin_until(lambda: bridge._tracker_revision == 10, 5.0)
            _fire_attach(bridge)
            assert bridge._legs[0].trigger.attached
            assert not bridge.attachment_action_ack_ready()
            if revision_arrives:
                publish(10)  # the tracker's heartbeat: the same set, not the binding
                spin_until(lambda: False, 0.3)
                assert not bridge.attachment_action_ack_ready()
                publish(11)
                assert spin_until(bridge.attachment_action_ack_ready, 5.0)
            else:
                assert spin_until(bridge.attachment_action_ack_ready, 5.0)
            assert notified
            bridge.teardown()
        finally:
            node.destroy_node()
    finally:
        rclpy.shutdown()


# ── Review findings on PR #346: release cap, jaw_at, released witness, REGRASP keep ──


def test_a_release_clearance_above_its_cap_is_refused() -> None:
    """``release_clear_m`` is also the region payload's support-witness rise tolerance, so an
    unbounded params-file value (0.3) would keep the support exemption through a 30 cm
    carry: refused above ``MAX_RELEASE_CLEAR_M`` (the kernel's world margin plus a cell,
    with headroom); the cap itself is accepted."""
    from openral_hal.vision_attachment_bridge import MAX_RELEASE_CLEAR_M

    with pytest.raises(ROSConfigError, match=r"release_clear_m=0\.3 exceeds"):
        VisionAttachmentBridge(
            None, _openarm(), config=VisionAttachmentConfig(camera="head_zed", release_clear_m=0.3)
        )
    VisionAttachmentBridge(
        None,
        _openarm(),
        config=VisionAttachmentConfig(camera="head_zed", release_clear_m=MAX_RELEASE_CLEAR_M),
    )


def test_a_neighbour_beside_the_jaw_is_not_at_it_though_the_jaw_box_overlaps_it() -> None:
    """Review finding: ``jaw_at`` took ANY overlap of the jaw link's bounding box with the
    region as "at it", and the OpenArm's finger_pair box (half 0.029 x 0.071 x 0.081 m)
    spans the whole jaw opening — a neighbour along its long axis passed, and its region
    became the payload. The test is now the jaw's closing midpoint (the box centre, between
    the fingers) within the reach: i41's centred grasp (hinge 9 cm above the can, midpoint
    13.5 mm off it) is at it; the same jaw 17 cm along base +y, its box still overlapping
    the can's region, is not — and the region is not the payload."""
    from tests.unit.test_grasp_target_leg import _I41_JAW, _i41_armed, _i41_region, _live_leg

    with _live_leg("test_jaw_at_neighbour_beside_the_box") as live:
        bridge, now_ns = live.bridge, live.leg._now_ns()
        right = _i41_armed(live, now_ns)
        region = _i41_region(now_ns)
        live.place("right", _I41_JAW)
        at, measure = bridge.jaw_at(right.jaw_link, region, reach_m=0.05)
        assert at and "closing midpoint" in measure, measure

        live.place("right", (_I41_JAW[0], _I41_JAW[1] + 0.17, _I41_JAW[2]))
        # (Since #349 the finger_pair box is the leader finger alone, no longer the whole
        # opening, so the old overlap no longer reaches this neighbour either; the
        # midpoint test still has to say "not at it".)
        at, measure = bridge.jaw_at(right.jaw_link, region, reach_m=0.05)
        assert not at, measure
        assert bridge._region_payload(right, stamp_ns=now_ns) is None


def test_a_jaw_lifted_before_the_attach_takes_the_region_where_it_closed() -> None:
    """#349 p6_mix00 / p5_mix02: the stall settles late, so the ATTACH fired with the jaw
    5-8 cm above the pre-grasp region ("jaw not at the region") and the grasp fell back
    to a crude box. The object has been rigid in the jaw since the close: the region's
    pose in the attach link at the last closing tick the jaw was at it is the payload's.
    No snapshot (never at the region during the close) still segments. Review D: once
    taken, the record is kept through the lift (jaw off the region, region re-stamped)
    until the close ends."""
    from tests.unit.test_grasp_target_leg import _I41_JAW, _i41_armed, _i41_region, _live_leg

    with _live_leg("test_jaw_lifted_before_attach") as live:
        bridge, now_ns = live.bridge, live.leg._now_ns()
        right = _i41_armed(live, now_ns)
        live.place("right", _I41_JAW)
        reference = bridge._region_payload(right, stamp_ns=now_ns)
        assert reference is not None
        right.region_spent = None

        right.close_baseline = (0, 0)  # a close is in progress, nothing attached
        bridge._note_close_region(right)
        assert right.close_region is None, "a jaw still closing records nothing"
        for _ in range(3):  # the jaw stalled on the object, at the region
            bridge._note_close_region(right)
        assert right.close_region is not None
        lifted = (_I41_JAW[0], _I41_JAW[1], _I41_JAW[2] + 0.08)
        live.place("right", lifted)
        assert not bridge.jaw_at(right.jaw_link, _i41_region(now_ns), reach_m=0.05)[0]
        # The lift, still stalled and not yet attached: the jaw is off the region now,
        # and the map re-stamps the frozen region. The record is kept (review D).
        live.leg.tracker.accept(_i41_region(now_ns + 1))
        for _ in range(3):
            bridge._note_close_region(right)
        assert right.close_region is not None
        right.trigger._loaded = True  # the ATTACH tick: kept, not cleared (p7_mix02)
        bridge._note_close_region(right)
        assert right.close_region is not None
        taken = bridge._region_payload(right, stamp_ns=now_ns)
        assert taken is not None
        assert np.allclose(taken[0].pose_in_link.xyz, reference[0].pose_in_link.xyz, atol=1e-6)

        right.trigger._loaded = False
        right.region_spent = None
        right.close_baseline = None
        bridge._note_close_region(right)  # the jaw opened: forgotten
        assert right.close_region is None
        # A close stalled away from the region from the start (a neighbour, #349
        # r21_mix07) records nothing and does not take the region.
        right.close_baseline = (0, 0)
        for _ in range(4):
            bridge._note_close_region(right)
        assert right.close_region is None
        assert bridge._region_payload(right, stamp_ns=now_ns) is None


def test_a_taken_region_re_stamped_by_the_map_is_still_spent() -> None:
    """Review follow-up: ``region_spent`` was keyed on the region's stamp, which the map
    re-stamps on every grid, so the same frozen region offered again after a re-stamp
    read as a fresh measurement and became a second payload. Keyed on the box and the
    generation it was accepted under, a re-stamp stays spent (a new declaration's equal box
    is a new payload: test_a_region_payload_hands_over_only_the_region_it_was_built_from)."""
    from tests.unit.test_grasp_target_leg import _I41_JAW, _i41_armed, _i41_region, _live_leg

    with _live_leg("test_region_spent_restamp") as live:
        bridge, now_ns = live.bridge, live.leg._now_ns()
        right = _i41_armed(live, now_ns)
        live.place("right", _I41_JAW)
        assert bridge._region_payload(right, stamp_ns=now_ns) is not None
        live.leg.tracker.accept(_i41_region(now_ns + 1))  # the map's re-stamp
        assert bridge._region_payload(right, stamp_ns=now_ns) is None


def test_the_region_payload_is_clipped_at_the_tool_point() -> None:
    """#349 p8/p9/p11_mix02: the margin's top bloat put the region box into the carrying
    wrist (payload vs openarm_left_link6). Given the tool point, nothing of the payload
    lies behind it along the approach; without it the box is the region's."""
    from openral_core import BoxShape, GraspDeclaration, PlaceRegion, Pose6D
    from openral_hal.vision_attachment_bridge import primitive_poses, region_attachment

    region = PlaceRegion(
        frame_id="openarm_left_link7",
        pose=Pose6D(xyz=(0.0, 0.0, -0.10), quat_xyzw=(0.0, 0.0, 0.0, 1.0), frame_id="l"),
        half_extents=(0.06, 0.04, 0.05),
        evidence_ref="test",
        stamp_ns=1,
    )
    declaration = GraspDeclaration(
        target_id="cell:box",
        contact_links=["openarm_left_finger_pair"],
        rskill_id="r",
        trace_id="t",
        timeout_s=10.0,
        stamp_ns=1,
        active=True,
        region=region,
    )
    kwargs: dict[str, Any] = {
        "attach_link": "openarm_left_link7",
        "touch_links": ["openarm_left_finger_pair"],
        "t_link_from_region": np.eye(4),
        "stamp_ns": 2,
    }
    tcp = (0.0, 0.0, -0.07)
    whole = region_attachment(declaration, **kwargs)
    clipped = region_attachment(declaration, **kwargs, tcp_in_link=tcp)
    assert isinstance(whole.primitives[0].shape, BoxShape)
    assert whole.primitives[0].shape.half_extents_m == (0.06, 0.04, 0.05)
    shape = clipped.primitives[0].shape
    assert isinstance(shape, BoxShape)
    (t,) = primitive_poses(clipped, np.eye(4))
    top = t[2, 3] + shape.half_extents_m[2]
    bottom = t[2, 3] - shape.half_extents_m[2]
    assert top == pytest.approx(-0.07) and bottom == pytest.approx(-0.15)


def test_a_segmented_payload_is_clipped_at_the_tool_point() -> None:
    """#349 d15_mix07: a mask that bled into the hand put a payload box behind the palm,
    against the carrying wrist. Box primitives are clipped at the tool point (front face
    kept); other shapes and a missing tool point leave the payload as it is."""
    from openral_core import (
        AttachedCollisionObject,
        AttachedCollisionPrimitive,
        AttachmentEvidenceKind,
        BoxShape,
        Pose6D,
        SphereShape,
    )
    from openral_hal.vision_attachment_bridge import (
        clip_payload_behind_tool_point,
        primitive_poses,
    )

    def prim(shape: Any, z: float) -> AttachedCollisionPrimitive:
        return AttachedCollisionPrimitive(
            shape=shape,
            pose_in_object=Pose6D(xyz=(0.0, 0.0, z), quat_xyzw=(0.0, 0.0, 0.0, 1.0), frame_id="p"),
        )

    held = AttachedCollisionObject(
        object_id="p",
        attach_link="openarm_left_link7",
        touch_links=["openarm_left_finger_pair"],
        primitives=[
            prim(BoxShape(half_extents_m=(0.03, 0.03, 0.05)), -0.10),  # z -0.15..-0.05
            prim(SphereShape(radius_m=0.02), -0.06),
        ],
        pose_in_link=Pose6D(
            xyz=(0.0, 0.0, 0.0), quat_xyzw=(0.0, 0.0, 0.0, 1.0), frame_id="openarm_left_link7"
        ),
        confidence=0.5,
        evidence_kind=AttachmentEvidenceKind.VISION_SEGMENTATION,
        evidence_ref="test",
        stamp_ns=1,
    )
    assert clip_payload_behind_tool_point(held, None) == held
    clipped = clip_payload_behind_tool_point(held, (0.0, 0.0, -0.07))
    box, sphere = clipped.primitives
    assert isinstance(box.shape, BoxShape)
    (t, _) = primitive_poses(clipped, np.eye(4))
    assert t[2, 3] + box.shape.half_extents_m[2] == pytest.approx(-0.07)
    assert t[2, 3] - box.shape.half_extents_m[2] == pytest.approx(-0.15)
    assert sphere == held.primitives[1]


def test_an_oblique_payload_box_is_clipped_without_losing_its_front() -> None:
    """#349 r17: segmented OBBs fitted to points in front of the palm can still poke a
    corner behind it when tilted. The box becomes the approach-aligned box enclosing it,
    cut at the plane: nothing behind, the front face where it was."""
    import itertools
    import math

    from openral_hal.vision_attachment_bridge import _clip_behind_tool_point

    th = math.radians(45.0)
    pose = np.eye(4)
    pose[:3, :3] = [
        [1.0, 0.0, 0.0],
        [0.0, math.cos(th), -math.sin(th)],
        [0.0, math.sin(th), math.cos(th)],
    ]
    pose[2, 3] = -0.10
    half = np.array([0.03, 0.03, 0.05])
    clipped_pose, clipped_half = _clip_behind_tool_point(pose, half, np.array([0.0, 0.0, -0.07]))

    def along_u(p: Any, h: Any) -> list[float]:
        return [
            -float((p[:3, 3] + p[:3, :3] @ (np.array(s) * h))[2])
            for s in itertools.product([-1, 1], repeat=3)
        ]

    assert min(along_u(clipped_pose, clipped_half)) == pytest.approx(0.07)
    assert max(along_u(clipped_pose, clipped_half)) == pytest.approx(max(along_u(pose, half)))


def test_a_grasp_without_context_still_poses_its_fallback_off_the_tool_point() -> None:
    """A typed precondition failure (no tf2, no depth) finished without a tool point and
    the jaw-span box landed on the attach link's origin, inside the wrist. It is now posed
    off the leg's own tool point, in front of the palm."""
    from tests.unit.test_grasp_target_leg import _live_leg

    with _live_leg("test_no_context_fallback") as live:
        bridge = live.bridge
        right = live.gripper("openarm_right_finger_pair")
        right.pending = True
        bridge._finish(
            right,
            generation=right.generation,
            stamp_ns=1,
            masks=[],
            scores=[],
            reason="ROSPerceptionStale: test",
        )
        held = right.attachment
        assert held is not None
        tcp = np.asarray(right.tcp_in_link)
        u = tcp / np.linalg.norm(tcp)
        assert float(np.asarray(held.pose_in_link.xyz) @ u) > float(np.linalg.norm(tcp))


def test_the_region_payload_carries_the_measured_box_as_its_refinement() -> None:
    """#349: the padded payload box ships the measured (unpadded) region as its stage-2
    refinement — the kernel checks the payload against the robot's own links as that
    box, the padding is for the map only. The refinement's first three DOP slabs are
    the measured box in the payload box's frame, inside it."""
    from openral_core import BoxShape, GraspDeclaration, PlaceRegion, Pose6D
    from openral_hal.vision_attachment_bridge import region_attachment

    def box(half: tuple[float, float, float]) -> PlaceRegion:
        return PlaceRegion(
            frame_id="openarm_left_link7",
            pose=Pose6D(xyz=(0.0, 0.0, -0.15), quat_xyzw=(0.0, 0.0, 0.0, 1.0), frame_id="l"),
            half_extents=half,
            evidence_ref="test",
            stamp_ns=1,
        )

    padded, measured = box((0.08, 0.06, 0.05)), box((0.06, 0.04, 0.035))
    declaration = GraspDeclaration(
        target_id="cell:box",
        contact_links=["openarm_left_finger_pair"],
        rskill_id="r",
        trace_id="t",
        timeout_s=10.0,
        stamp_ns=1,
        active=True,
        region=padded,
    )
    held = region_attachment(
        declaration,
        attach_link="openarm_left_link7",
        touch_links=["openarm_left_finger_pair"],
        t_link_from_region=np.eye(4),
        stamp_ns=2,
        inner_region=measured,
    )
    (prim,) = held.primitives
    assert isinstance(prim.shape, BoxShape)
    assert prim.shape.half_extents_m == pytest.approx((0.08, 0.06, 0.05))
    tight = prim.tight_geometry
    assert tight is not None
    assert tight.dop_lo_m[:3] == pytest.approx((-0.06, -0.04, -0.035))
    assert tight.dop_hi_m[:3] == pytest.approx((0.06, 0.04, 0.035))
    assert len(tight.hull_vertices_m) == 8


def _held_region_payload(live: Any) -> tuple[Any, int]:
    """The left hand holding the measured region payload with its support witness (the
    ``test_grasp_target_leg`` witness setup, through the bridge's real trigger path);
    returns ``(gripper, last joint-state stamp)``."""
    from openral_core import AttachmentEvidenceKind

    from tests.unit.test_grasp_target_leg import (
        _goal_scope,
        _grip,
        _held_block_lattice,
        _measured,
    )

    leg, bridge = live.leg, live.bridge
    now_ns = leg._now_ns()
    left = live.gripper("openarm_left_finger_pair")
    live.place("left", (0.45, 0.0, 0.18))
    live.place("right", (0.45, -0.30, 0.40))
    grid = _held_block_lattice()
    bridge._grid = (grid, now_ns, time.monotonic())
    leg.tracker.on_declaration(_goal_scope(stamp_ns=now_ns))
    leg._detect_approach(0.10, now_ns)
    live.place("left", (0.45, 0.0, 0.10))
    region = _measured(now_ns)
    leg.tracker.accept(region)
    leg._support = (region, region.pose.xyz[2] - region.half_extents[2] - grid.resolution)
    t = _grip(bridge, 0.29, t0_ns=1)
    held = left.attachment
    assert held is not None and held.evidence_kind is AttachmentEvidenceKind.GRASP_TARGET_REGION
    assert held.support_contact is not None and left.support_anchor is not None
    return left, t


def test_a_region_payload_released_before_its_witness_retired_freezes_without_it() -> None:
    """Review finding: ATTACH on the support, lift less than the rise tolerance, open the
    jaws — the frozen release record carried the grasp-time ``map_support_under`` witness
    through the whole window at the release pose, though the payload no longer rests on
    that plane there. The record is frozen without it."""
    from tests.unit.test_grasp_target_leg import _grip, _live_leg

    with _live_leg("test_released_region_payload_drops_its_witness") as live:
        bridge = live.bridge
        left, t = _held_region_payload(live)
        live.place("left", (0.45, 0.0, 0.13))  # lifted 30 mm: short of the 40 mm rise
        bridge._support_checked_s = 0.0
        bridge._retire_lifted_supports()
        assert left.attachment is not None and left.attachment.support_contact is not None
        _grip(bridge, 0.0, t0_ns=t)  # the jaws open: DETACH
        assert left.attachment is None and left.release is not None
        assert left.release.record.support_contact is None, "the witness rode the record"
        assert all(obj.support_contact is None for obj in bridge._attached_objects())


_REGRASP_DEPTH_SHAPE = (24, 32)
_REGRASP_DEPTH_STAMP_NS = 5_000_000_000
_REGRASP_OPTICAL = "test_regrasp_optical"


def _regrasp_inputs(live: Any) -> None:
    """A real depth frame (all invalid: 0 m), its CameraInfo, and a tf2 path to its frame:
    the REGRASP's ``SegmentInView`` round trip then runs asynchronously, and the producer
    gates the reply's mask against depth it cannot use (``depth_validity``)."""
    from geometry_msgs.msg import TransformStamped
    from sensor_msgs.msg import CameraInfo
    from sensor_msgs.msg import Image as ImageMsg

    height, width = _REGRASP_DEPTH_SHAPE
    depth = ImageMsg(height=height, width=width, encoding="32FC1", step=4 * width)
    depth.header.frame_id = _REGRASP_OPTICAL
    depth.header.stamp.sec = _REGRASP_DEPTH_STAMP_NS // 1_000_000_000
    depth.data = np.zeros(_REGRASP_DEPTH_SHAPE, dtype=np.float32).tobytes()
    live.bridge._on_depth(depth)
    info = CameraInfo(height=height, width=width)
    info.k = [40.0, 0.0, width / 2, 0.0, 40.0, height / 2, 0.0, 0.0, 1.0]
    info.p = [40.0, 0.0, width / 2, 0.0, 0.0, 40.0, height / 2, 0.0, 0.0, 0.0, 1.0, 0.0]
    live.bridge._on_camera_info(info)
    camera = TransformStamped()
    camera.header.frame_id = "openarm_base"
    camera.child_frame_id = _REGRASP_OPTICAL
    camera.transform.translation.z = 1.0
    camera.transform.rotation.x = 1.0  # looking down
    live.buffer.set_transform_static(camera, "test")


class _Segmenter:
    """A real ``SegmentInView`` server at the process boundary: every reply is one full
    mono8 mask stamped with the depth frame (so it is gated, never skew-refused), held
    until ``gate`` is set."""

    def __init__(self, live: Any) -> None:
        import threading

        import rclpy
        from openral_msgs.srv import SegmentInView
        from rclpy.callback_groups import ReentrantCallbackGroup
        from rclpy.executors import MultiThreadedExecutor

        self.gate = threading.Event()
        self.requests: list[Any] = []
        bridge = live.bridge
        self.node = rclpy.create_node(f"{live.node.get_name()}_segmenter")
        self.node.create_service(
            SegmentInView,
            bridge._config.service_name,
            self._segment,
            callback_group=ReentrantCallbackGroup(),
        )
        bridge._client = live.node.create_client(SegmentInView, bridge._config.service_name)
        self.executor = MultiThreadedExecutor(num_threads=3)
        for each in (live.node, self.node):
            self.executor.add_node(each)
        self.thread = threading.Thread(target=self.executor.spin, daemon=True)
        self.thread.start()
        assert _eventually(bridge._client.service_is_ready), "SegmentInView never discovered"

    def _segment(self, request: Any, response: Any) -> Any:
        from sensor_msgs.msg import Image as ImageMsg

        self.requests.append(request)
        self.gate.wait(timeout=30.0)
        height, width = _REGRASP_DEPTH_SHAPE
        mask = ImageMsg(height=height, width=width, encoding="mono8", step=width)
        mask.header.stamp.sec = _REGRASP_DEPTH_STAMP_NS // 1_000_000_000
        mask.data = bytes([255]) * (height * width)
        response.ok = True
        response.camera = request.camera
        response.masks = [mask]
        response.mask_scores_advisory = [0.9]
        return response

    def close(self) -> None:
        self.gate.set()
        self.executor.shutdown()
        self.thread.join(timeout=5.0)
        self.node.destroy_node()


def _eventually(predicate: Any, timeout_s: float = 10.0) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.01)
    return bool(predicate())


@pytest.mark.parametrize("outcome", ["rejected_reply", "deadline"])
def test_an_async_regrasp_that_resolves_without_a_fit_keeps_the_region_payload(
    outcome: str, capfd: pytest.CaptureFixture[str]
) -> None:
    """HZ-0115-34 beyond the synchronous no-depth path: a REGRASP of a held region payload
    whose ``SegmentInView`` round trip runs asynchronously — a real reply the producer
    rejects (``depth_validity``), or no reply before the deadline — keeps the payload (the
    one the leg holds now) instead of the jaw-span box, and releases the barrier."""
    pytest.importorskip("openral_msgs")
    from tests.unit.test_grasp_target_leg import _grip, _live_leg

    deadline_s = 20.0 if outcome == "rejected_reply" else 0.2
    with _live_leg(
        f"test_regrasp_async_{outcome}",
        service_name=f"/test_regrasp_async_{outcome}",
        deadline_s=deadline_s,
    ) as live:
        bridge = live.bridge
        left, t = _held_region_payload(live)
        held = left.attachment
        _regrasp_inputs(live)
        segmenter = _Segmenter(live)
        try:
            if outcome == "rejected_reply":
                segmenter.gate.set()
            _grip(bridge, 0.20, t0_ns=t)  # the jaw re-seats 0.09 rad while stalled: REGRASP
            assert _eventually(lambda: len(segmenter.requests) == 1), "REGRASP did not segment"
            assert _eventually(bridge.attachment_action_ack_ready), "the barrier stayed shut"
            assert left.attachment == held, "the region payload was replaced"
            assert left.regrasp_hold is None and left.inflight is None
        finally:
            segmenter.close()
        assert left.attachment == held, "a late reply replaced the kept payload"
    err = capfd.readouterr().err
    assert "REGRASP segmentation rejected" in err, err
    if outcome == "rejected_reply":
        assert "['depth_validity']" in err, "not the producer's own gate"
    else:
        assert "ROSDeadlineMissed" in err, err


def test_a_detach_while_a_regrasp_segments_leaves_nothing_attached() -> None:
    """A DETACH while the REGRASP's segmentation is in flight: nothing stays attached (the
    payload goes to its release record), ``regrasp_hold`` is cleared and the barrier
    released; the late reply is dropped — it neither re-attaches nor keeps anything."""
    pytest.importorskip("openral_msgs")
    from tests.unit.test_grasp_target_leg import _grip, _live_leg

    with _live_leg(
        "test_regrasp_detach_in_flight", service_name="/test_regrasp_detach", deadline_s=20.0
    ) as live:
        bridge = live.bridge
        left, t = _held_region_payload(live)
        _regrasp_inputs(live)
        segmenter = _Segmenter(live)
        try:
            t = _grip(bridge, 0.20, t0_ns=t)
            assert _eventually(lambda: len(segmenter.requests) == 1), "REGRASP did not segment"
            assert left.pending and left.regrasp_hold is not None and left.inflight is not None
            _grip(bridge, 0.0, t0_ns=t)  # the jaws open: DETACH
            assert left.attachment is None and left.regrasp_hold is None
            assert left.inflight is None and bridge.attachment_action_ack_ready()
            assert left.release is not None, "the payload went to its release record"
            segmenter.gate.set()  # the late reply
            time.sleep(0.5)
            assert left.attachment is None and left.regrasp_hold is None and not left.pending
        finally:
            segmenter.close()


def test_a_support_witness_retired_while_a_regrasp_segments_stays_retired() -> None:
    """The payload lifted past its rise tolerance while its REGRASP segments: the witness is
    retired on the payload the leg holds (the hold is only the marker that a region payload
    began the REGRASP), and the rejected reply keeps that retired payload — the witness is
    never resurrected from the pre-REGRASP copy."""
    pytest.importorskip("openral_msgs")
    from tests.unit.test_grasp_target_leg import _grip, _live_leg

    with _live_leg(
        "test_regrasp_support_retired", service_name="/test_regrasp_retired", deadline_s=20.0
    ) as live:
        bridge = live.bridge
        left, t = _held_region_payload(live)
        held = left.attachment
        _regrasp_inputs(live)
        segmenter = _Segmenter(live)
        try:
            _grip(bridge, 0.20, t0_ns=t)
            assert _eventually(lambda: len(segmenter.requests) == 1), "REGRASP did not segment"
            assert left.pending and left.regrasp_hold == held
            live.place("left", (0.45, 0.0, 0.16))  # lifted 60 mm: past the 40 mm rise
            bridge._support_checked_s = 0.0
            bridge._retire_lifted_supports()
            retired = held.model_copy(update={"support_contact": None})
            assert left.attachment == retired and left.support_anchor is None
            segmenter.gate.set()
            assert _eventually(bridge.attachment_action_ack_ready), "the barrier stayed shut"
            assert left.attachment == retired, "the witness came back with the kept payload"
            assert left.regrasp_hold is None
        finally:
            segmenter.close()


@pytest.mark.parametrize("aliased", [True, False])
def test_the_tcp_lookup_goes_through_tf_frames(aliased: bool) -> None:
    """SO-101: the TCP is the manifest's logical ``moving_jaw``, published on /tf as ``jaw``.

    With ``tf_frames={"moving_jaw": "jaw"}`` the TCP resolves through the alias (deploy
    trial g7 found it unresolved and fell back to the jaw box at the wrist); without the
    alias the manifest name is looked up and is missing.
    """
    tf2_ros = pytest.importorskip("tf2_ros")
    rclpy = pytest.importorskip("rclpy")
    from geometry_msgs.msg import TransformStamped

    rclpy.init()
    try:
        node = rclpy.create_node(f"test_tcp_alias_{int(aliased)}")
        try:
            bridge = VisionAttachmentBridge(
                node,
                _so101_calibrated(),
                config=VisionAttachmentConfig(
                    camera="wrist", tf_frames={"moving_jaw": "jaw"} if aliased else {}
                ),
            )
            buffer = tf2_ros.Buffer()
            bridge._tf_buffer = buffer
            jaw = TransformStamped()
            jaw.header.frame_id = "gripper"
            jaw.child_frame_id = "jaw"
            jaw.transform.translation.x = 0.0202
            jaw.transform.translation.y = 0.0188
            jaw.transform.translation.z = -0.0234
            jaw.transform.rotation.w = 1.0
            buffer.set_transform_static(jaw, "test")
            (leg,) = bridge._legs
            assert leg.tcp_frame == "moving_jaw"
            tcp = bridge._tcp_in(leg, "gripper")
            if aliased:
                assert tcp == pytest.approx((0.0202, 0.0188, -0.0234))
            else:
                assert tcp is None
        finally:
            node.destroy_node()
    finally:
        rclpy.shutdown()


@pytest.mark.parametrize("aliased", [True, False])
def test_the_fallback_box_is_posed_off_the_live_tcp(aliased: bool) -> None:
    """A precondition failure (no depth frame yet) still knows the hand: the jaw box sits at
    the live TCP, not the manifest gripper-joint origin (the SO-101's is the attach-link
    origin, inside the wrist: deploy trial g7's payload/wrist self-stop). Without a live
    TCP it keeps the manifest pose. Either way the box is the same jaw-span cube."""
    pytest.importorskip("openral_msgs")
    pytest.importorskip("tf2_ros")
    rclpy = pytest.importorskip("rclpy")
    from geometry_msgs.msg import TransformStamped
    from openral_core import BoxShape
    from openral_hal._grasp_trigger import GraspEvent as _Event

    rclpy.init()
    try:
        node = rclpy.create_node(f"test_fallback_pose_{int(aliased)}")
        try:
            so101 = _so101_calibrated()
            # The hand the jaw hangs off, by the manifest (the SO-101's gripper joint
            # parent: `gripper_base` here, `gripper` after the URDF-name commit on
            # feat/isaac-leisaac-pick-orange).
            attach_link = next(j.parent_link for j in so101.joints if j.role == "gripper")
            bridge = VisionAttachmentBridge(
                node,
                so101,
                config=VisionAttachmentConfig(
                    camera="wrist", tf_frames={"moving_jaw": "jaw"} if aliased else {}
                ),
            )
            bridge.setup()
            try:
                jaw = TransformStamped()
                jaw.header.frame_id = attach_link
                jaw.child_frame_id = "jaw"
                jaw.transform.translation.x = 0.0202
                jaw.transform.translation.y = 0.0188
                jaw.transform.translation.z = -0.0234
                jaw.transform.rotation.w = 1.0
                assert bridge._tf_buffer is not None
                bridge._tf_buffer.set_transform_static(jaw, "test")
                (leg,) = bridge._legs
                bridge._begin_segmentation(leg, _Event.ATTACH, stamp_ns=1_000_000_000)
                held = leg.attachment
                assert held is not None
                (box,) = held.primitives
                assert isinstance(box.shape, BoxShape)
                assert box.shape.half_extents_m == (0.05, 0.05, 0.05)
                centre = np.asarray(held.pose_in_link.xyz)
                if aliased:
                    tcp = np.array([0.0202, 0.0188, -0.0234])
                    # Along the attach-link -> TCP direction, at or beyond the TCP.
                    assert np.linalg.norm(np.cross(centre, tcp)) < 1e-9
                    assert float(centre @ tcp) >= float(tcp @ tcp) - 1e-12
                else:
                    np.testing.assert_allclose(centre, [0.0, 0.0, 0.0], atol=1e-12)
            finally:
                bridge.teardown()
        finally:
            node.destroy_node()
    finally:
        rclpy.shutdown()
