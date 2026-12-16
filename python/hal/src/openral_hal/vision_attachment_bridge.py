"""HAL-side client for the vision attachment-evidence path.

ROS wiring that turns ``_grasp_trigger`` events into
``openral_msgs/srv/SegmentInView`` calls, feeds the replies to
``VisionAttachmentEvidenceProducer``, and publishes the resulting
``AttachmentState`` the safety kernel already consumes.

The real-hardware sibling of the attachment leg in
``sim_sensor_bridge``, which reads MuJoCo ground truth. Enable it
explicitly (``vision_attachment_enabled``); the two must not both drive
``/openral/attachment_state``.

**Torch-free, by construction.** Everything model-shaped lives behind
the service, in ``openral_perception_ros.segmenter_node``. This module
imports numpy, rclpy and ``openral_core`` — never ``torch``, never
``transformers``, and never the runner's segmenter backend.

The deferred-ack barrier: the HAL already holds the ``action_applied``
acknowledgement of a grouped tick until attached-payload perception
settles (``attachment_action_ack_ready`` /
``_on_attachment_perception_ready``). In the simulator that wait is for
a transparent depth frame — about 100 ms. Segmentation rides inside
that same wait: a warmed SAM 2.1 call was measured at ~53 ms on the
reference GPU, so on that host the barrier does not grow at all. This
bridge exposes the same ``attachment_action_ack_ready`` shape, so the
node holds the tick for it exactly as it does for the simulator's depth
frames.

Three properties of that wait are non-negotiable:

* **It is bounded.** Every request carries a deadline
  (``VisionAttachmentConfig.deadline_s``). When it expires the
  attachment is resolved from what is in hand — nothing — rather than
  waiting longer. A robot that stalls because a perception node is
  wedged is a worse failure than a conservatively-shaped payload.
* **It never skips.** A timeout, a service failure, a missing depth
  frame and a missing transform all end in the producer's conservative
  jaw-span box, stamped ``AttachmentEvidenceKind.GRIPPER_CLOSURE`` at low
  confidence. Something is in the jaws either way; the collision
  checker must see *some* geometry.
* **It is visible.** Every fallback logs its typed reason and every
  attachment logs the gate report (CLAUDE.md §1.4). Nothing here
  degrades silently.

The kernel's attached-payload check fails closed on a snapshot it has never
heard (``attachment_stamp_ns == 0``) or one older than its deadline, so the
set is republished on a 0.2 s heartbeat — the same period as the simulator
bridge's. That heartbeat is a claim about the jaws, so it is only made while
the claim has evidence behind it: every gripper's jaw *position* channel must
have reported a finite value within ``VisionAttachmentConfig.evidence_timeout_s``,
in an unbroken run of new samples (repeated stamps do not count, a gap over
``PositionStallConfig.max_gap_s`` breaks the run) spanning at least
``PositionStallConfig.consecutive_s`` seconds of sample time and at least
``consecutive_samples`` samples, with no
grasp being resolved and every trigger agreeing with its leg's attachment. A
dead position channel therefore ages into a kernel drop, never into a stale
"nothing attached".

The grasp trigger is ``_grasp_trigger.PositionStallTrigger``: the jaw settling
short of a close command. It needs the command, so the HAL node feeds every
applied command through ``observe_command`` (the safety-approved target, the
chunk's last row — what the transport sends the trajectory controller). For an
ADR-0102 slot group that is the HAL's own composed full-dof action
(``last_applied_action``), handed over only once the HAL committed the tick: the
bridge never re-stages slots, so it cannot diverge from what the HAL applied.

Every grasp event supersedes whatever request its leg still has in flight: the
leg's generation advances, the old deadline timer is cancelled and the old future
dropped, so a late reply for an older event is discarded rather than overwriting
what the newer event decided (a DETACH while a segmentation is in flight resolves
to no attachment). A REGRASP always segments: the latched grasp-target region is a
pre-grasp measurement and is the payload only on the first ATTACH of its
declaration. A REGRASP on a held *region* payload whose segmentation the producer
rejects keeps that payload (``_GripperLeg.regrasp_hold``, HZ-0115-34) rather than
swapping in the generic jaw-span box: the object is still in the jaws, re-seated by at
most their own travel, and the box overlapped the arm's own link5 (Isaac i63).
Confirmation is geometric and an AND: a stall attaches with vision-measured
geometry only when vision agrees — the grasp-target leg's latched pre-grasp
region with the jaw at it (preferred: the hand occludes the head camera at that
moment, design §2.2 "Handover"), else a ``SegmentInView`` mask that clears the
producer's gates. A stall vision cannot confirm still attaches the conservative
``GRIPPER_CLOSURE`` jaw box (fail-closed for collision). Detach is an OR in
effect: the trigger alone detaches (vision is never asked to keep a payload
the jaws let go of).

With ``VisionAttachmentConfig.grasp_target_enabled`` (default off) the bridge
also owns the pre-grasp target producer leg (``_grasp_target_leg``): it
measures the live ``GraspDeclaration``'s region and every publication — event
or heartbeat — carries that declaration on the envelope, so the kernel reads
the region and the attachment set from one snapshot. With ``grasp_target_approach_m`` set
(default off) a declaration that names no search box — no target — is measured
around whichever one hand's TCP approaches occupied cells, so the policy, not
the reasoner, picks the object (``_grasp_target_leg`` "Approach-armed target").
An ATTACH that takes the measured region as its payload also attests the support
the leg measured under it (``region_attachment``), retired once the payload moves
off it (``_retire_lifted_supports``).

With ``VisionAttachmentConfig.place_target_enabled`` (default off) it also owns
the real place producer leg (``_place_target_leg``): while a payload is held it
measures the surface directly under it in the voxel map and, when one is measured,
every publication carries a ``PlaceDeclaration`` with that support patch as the
region (dispatch's optional declaration when there is one, else the leg's own),
and the payload gets a map-support proximity witness (not sensed contact) once.

**Threading.** On a sim HAL ``observe_joint_state`` runs on the HAL's proprio publisher
thread while the heartbeat, release poll, segmentation replies and both producer legs'
timers run on the executor. The bridge is therefore serialized by ONE re-entrant lock
(``_lock``), taken at every entry point that reads or mutates leg, tracker or attachment
state: ``observe_joint_state`` / ``observe_command`` / ``clear_command``, the heartbeat
(release poll and snapshot), the segmentation reply/deadline commits, every publish, and
the producer legs' ticks, replies, deadlines and declaration callbacks (the legs alias
it). Lock order is bridge lock -> ``GraspTargetTracker``'s own lock, never the reverse
(nothing run under the tracker lock takes the bridge lock). Slow pure work runs outside
it on a snapshot and is committed under it only if the leg's ``generation`` (the
tracker's, for the grasp leg) is unchanged: mask decode and depth back-projection of a
``SegmentInView`` reply (``_finish``, ``GraspTargetLeg._measure``) and the grasp leg's
support/seed column scan (``GraspTargetLeg._seed``). The bridge owns the one
``/openral/world_voxels`` subscription (``_on_voxels``): each grid is decoded once and
shared by both legs, its whole-grid occupied-cell scan deferred to first use and cached on
the lattice. tf2 lookups at the latest time pass no timeout — a
non-blocking buffer read — and run under the lock. On real hardware every caller is the
executor's one thread, so the lock is uncontended and behaviour is unchanged.
"""

from __future__ import annotations

import itertools
import math
import threading
import time
from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
from numpy.typing import NDArray
from openral_core import (
    AttachmentEvidenceKind,
    CameraTopicKind,
    ControlMode,
    JointSpec,
    JointType,
    MimicJoint,
    VisionAttachmentRuntime,
    camera_topic,
    curve_value,
)
from openral_core.depth_extrinsic import MAX_PLANAR_ERR_M
from openral_core.exceptions import ROSConfigError
from openral_core.geometry import base_displaced as _base_displaced
from openral_core.geometry import (
    base_prismatic,
    freeze_released_attachment,
    homogeneous_from_quat_xyz,
)
from openral_core.kinematics import (
    bounding_half_extents,
    box_gap_lower_bound_m,
)
from openral_core.kinematics import edge_chain as _edge_chain
from openral_core.kinematics import joint_motion as _joint_motion
from openral_core.kinematics import transform_from_xyz_rpy as _xyz_rpy_matrix
from openral_core.perception_geometry import lattice_from_msg
from openral_core.tracking_thresholds import load_tracking_thresholds

from openral_hal._grasp_target_leg import GraspTargetLeg, _locked
from openral_hal._grasp_trigger import (
    GraspEvent,
    PositionStallConfig,
    PositionStallTrigger,
    gripper_joints,
)
from openral_hal._place_target_leg import _WITNESS_PERIOD_S, PlaceTargetLeg, plane_witness
from openral_hal._tracking_watch import joint_row_targets
from openral_hal._vision_attachment_evidence import (
    VisionAttachmentEvidenceProducer,
    VisionGateConfig,
    palm_plane_m,
)

if TYPE_CHECKING:  # pragma: no cover — typing only
    from openral_core import (
        Action,
        AttachedCollisionObject,
        FixedAttachment,
        GraspDeclaration,
        IntrinsicsPinhole,
        JointState,
        PlaceRegion,
        RobotDescription,
    )
    from openral_core.perception_geometry import VoxelLattice
    from openral_core.schemas import TightCollisionGeometry

__all__ = [
    "BASE_STILL_M",
    "BASE_STILL_RAD",
    "DEFAULT_SEGMENT_SERVICE",
    "MAX_RELEASE_CLEAR_M",
    "ReleaseWindow",
    "SegmentOutcome",
    "VisionAttachmentBridge",
    "VisionAttachmentConfig",
    "base_displaced",
    "base_prismatic",
    "bounding_half_extents",
    "box_gap_lower_bound_m",
    "build_segment_request",
    "decode_mono8_mask",
    "freeze_released_attachment",
    "mask_depth_skew_reason",
    "mask_stamps_ns",
    "primitive_poses",
    "region_attachment",
    "resolve_segment_outcome",
]

#: The release window's clearance and lifetime: the one value the tracker and kernel use too.
_RELEASE = load_tracking_thresholds().release
_HAL = load_tracking_thresholds().hal

#: Service the perception-side segmenter node offers by default.
DEFAULT_SEGMENT_SERVICE = "/openral/perception/segment_in_view"

#: Largest accepted ``VisionAttachmentConfig.release_clear_m``, metres. The deploy derives
#: it as the kernel's world-voxel margin plus one octree cell (0.04 m on the real cell:
#: 20 mm + 20 mm); 0.1 m leaves headroom for a 5 cm margin over a coarse 5 cm cell and no
#: more. It is also the region payload's support-witness rise tolerance
#: (``_retire_lifted_supports``), so an unbounded value (a params-file 0.3) would keep the
#: support exemption through a 30 cm carry.
MAX_RELEASE_CLEAR_M = _HAL.max_release_clear_m


@dataclass
class _GripperLeg:
    """One gripper's trigger, producer, and in-flight segmentation state.

    A bimanual robot carries one leg per ``role: gripper`` joint; the two hands
    grasp independently, and each leg owns its own slot in the published
    attachment set.

    Attributes:
        joint_name: The gripper joint this leg watches.
        trigger: Position-stall trigger on that joint.
        producer: Evidence producer attached to that joint's parent link.
        object_id: Attachment identity, unique across legs.
        tcp_frame: tf2 frame to look the TCP up from, or empty to use
            ``tcp_in_link`` directly.
        tcp_in_link: TCP in the attach link — the gripper joint's
            ``origin_xyz``, i.e. the jaw child link's origin in the parent link.
            Needs no TF, so it holds even where the attach link is missing from
            the published tree (the vendored OpenArm URDF has no ``link7``).
        attachment: What this leg currently holds, or ``None``.
        inflight: The outstanding ``SegmentInView`` future, if any.
        deadline_timer: The one-shot deadline timer for that future, if any.
        generation: Bumped by every grasp event; a reply or deadline carrying an
            older one is stale and dropped.
        region_spent: ``_box_key`` of the measured region this leg already took as its
            payload, plus the tracker's ``region_generation``; an ATTACH offered that
            same region again (re-stamped by the map or not) segments instead, while a
            re-measured region or a later pick's (its own ``approach:<link>:<n>``
            identity) may be taken.
        pending: Whether this leg is holding the ack barrier.
        tracker_baseline: #418 ``tracking`` / ``on``: the tracker's newest attachment revision
            when this leg's ATTACH began holding the barrier (``None``: none seen yet); a
            revision above it releases the hold.
        jaw_link: The gripper joint's child link — what a ``GraspDeclaration``
            names in ``contact_links``.
        release: The payload this leg released and still publishes, frozen in
            the base frame, until its jaws are clear (``ReleaseWindow``).
        announced_uncommanded: Whether "no commanded target yet" was logged for this leg.
        close_baseline: The trigger's ``(gap_resets, repeated_samples)`` when the current
            close (command within ``stall_gap`` of closed, jaws empty) began, or ``None``
            outside one (``_log_close``).
        close_reported: Whether the current close's outcome was logged.
        misses: The current run of closes on this leg that ended without an ATTACH on
            one target (issue #353); each one, and the ATTACH that ends the run, is
            published as a ``KIND_GRASP_OUTCOME`` on ``/openral/failure/hal``
            (``_report_outcome``).
        miss_target: The declared ``target_id`` of that run (``""``: undeclared closes).
        support_anchor: ``(frame, payload origin, rise tolerance, slide tolerance)`` at the
            ATTACH whose region payload carries the measured-support witness, ``frame`` the
            support plane's (z up), until that witness is retired
            (``VisionAttachmentBridge._retire_lifted_supports``, or on a mobile base
            ``_check_base_motion``); ``None`` otherwise.
        support_base: A mobile base's ``base_joints`` positions when ``support_anchor`` was
            set (the support frame may ride the base); ``None`` otherwise.
        let_go_base: A mobile base's ``base_joints`` positions at the jaw's let-go — the
            first sample of a DETACH debounce — the reference of the release window that
            DETACH opens; ``None`` outside a DETACH debounce, or when they were unknown at
            let-go (``let_go_noted`` tells the two apart).
        let_go_noted: Whether this DETACH debounce's let-go sample was taken: an unknown
            reference stays unknown until the debounce ends, never replaced by a later one.
        regrasp_hold: The region payload this leg held when a REGRASP began segmenting,
            kept if that segmentation is rejected (``_finish``); ``None`` otherwise.
        close_region: ``(_box_key(target_id, region), t_link_from_region)`` at the first
            stalled tick of the current close the jaw was at the live grasp-target region
            (``_note_close_region``); ``None`` outside a close or if it never was. The
            ATTACH can fire after the lift began (the stall settles late), with the jaw
            already off the pre-grasp region; the object has been rigid in the jaw since
            the close, so its pose in the attach link is the one recorded here.
    """

    joint_name: str
    trigger: PositionStallTrigger
    producer: VisionAttachmentEvidenceProducer
    object_id: str
    tcp_frame: str
    tcp_in_link: tuple[float, float, float]
    attachment: Any = None
    inflight: Any = None
    deadline_timer: Any = None
    generation: int = 0
    region_spent: tuple[Any, ...] | None = None
    pending: bool = False
    jaw_link: str = ""
    release: ReleaseWindow | None = None
    announced_uncommanded: bool = False
    close_baseline: tuple[int, int] | None = None
    close_reported: bool = False
    misses: int = 0
    miss_target: str = ""
    support_anchor: tuple[str, tuple[float, float, float], float, float] | None = None
    support_base: tuple[float, ...] | None = None
    let_go_base: tuple[float, ...] | None = None
    let_go_noted: bool = False
    regrasp_hold: AttachedCollisionObject | None = None
    close_region: tuple[tuple[Any, ...], Any] | None = None
    close_jaw_q: float | None = None
    close_still_ticks: int = 0
    tracker_baseline: int | None = None


def _published(leg: _GripperLeg) -> AttachedCollisionObject | None:
    """What one leg publishes: its held payload, else its frozen release record, else ``None``.

    The one definition of a leg's slot in ``/openral/attachment_state``, shared by the
    bridge's snapshot and the place leg. Call under the bridge lock.
    """
    if leg.attachment is not None:
        held: AttachedCollisionObject = leg.attachment
        return held
    return leg.release.record if leg.release is not None else None


#: Mask/depth aspect-ratio agreement below which a resample is a resolution change.
_ASPECT_TOLERANCE = 1e-3

#: Heartbeat period, seconds — the simulator bridge's attachment heartbeat period.
_HEARTBEAT_PERIOD_S = 0.2

#: What the trigger computed, for the Layer-2 object tracker (issue #418).
_GRASP_EVENTS_TOPIC = "/openral/grasp_events"

#: The jaw target the HAL applied, per gripper joint, in the joint's own position units (#870):
#: the one jaw record the tracker's stalled-jaw read takes on a ``gripper_sign_only`` scene,
#: where the kernel's ``/openral/safe_action`` cannot see the target the backend holds.
_APPLIED_JAW_TOPIC = "/openral/applied_jaw"

#: Confidence on a region payload: the vision producer's own accepted-mask value, since the
#: region is a gated, map-verified head-view measurement of the same object.
_STALL_RAD = _HAL.stall_rad
_STALL_TICKS = _HAL.stall_ticks
"""Jaw travel per tick below which a closing jaw counts as stalled on an object."""

_REGION_CONFIDENCE = 0.7


def _box_key(target_id: str, region: Any) -> tuple[Any, ...]:
    """A region's identity across re-stamps: its target and box.

    A frozen region's re-stamp keeps both, so a record outlives the stamp it was taken at.
    """
    return (
        target_id,
        tuple(region.pose.xyz),
        tuple(region.pose.quat_xyzw),
        tuple(region.half_extents),
    )


class _JawEvidence:
    """Is every gripper's jaw position channel alive right now? — the heartbeat's gate.

    Pure bookkeeping on a caller-supplied monotonic clock. A sample counts only
    when *every* leg read a finite jaw position from it; one missing value, or a gap
    longer than the timeout, restarts the run, because a heartbeat claims
    something about every hand at once and a channel that just came back has
    not yet shown it is steady. The run is measured exactly as the trigger measures
    its debounce: at least ``consecutive_s`` of sample time AND at least
    ``consecutive_samples`` samples, restarted by a sample-time gap over ``max_gap_s``
    (``PositionStallConfig.is_gap``). A sample whose stamp repeats the last one
    (``PositionStallConfig.is_repeat``) is no evidence at all — a cached joint
    state re-read neither extends the run nor refreshes liveness.

    Args:
        config: The trigger windows: ``consecutive_s`` of unbroken complete samples
            before evidence is live, and the repeated-stamp rule.
        timeout_s: How old (monotonic) the newest complete sample may be.
        spans_gaps: Sim twin only (``VisionAttachmentConfig.evidence_run_spans_gaps``):
            a sample-time gap restarts the run only past ``timeout_s``, not past
            ``max_gap_s`` — the twin's joint states pause for every re-inference.

    Example:
        >>> config = PositionStallConfig(consecutive_s=0.05, consecutive_samples=2)
        >>> evidence = _JawEvidence(config, timeout_s=0.5)
        >>> evidence.observe(complete=True, stamp_ns=0, now_s=0.0)
        >>> evidence.observe(complete=True, stamp_ns=10, now_s=0.05)  # a repeat
        >>> evidence.live(now_s=0.05)
        False
        >>> evidence.observe(complete=True, stamp_ns=50_000_000, now_s=0.1)
        >>> evidence.live(now_s=0.5), evidence.live(now_s=0.7)
        (True, False)
    """

    def __init__(
        self, config: PositionStallConfig, *, timeout_s: float, spans_gaps: bool = False
    ) -> None:
        """Start with no evidence."""
        self._config = config
        self._timeout_s = timeout_s
        self._spans_gaps = spans_gaps
        self._since_ns: int | None = None
        self._samples = 0
        self._last_ns: int | None = None
        self._last_s: float | None = None

    def observe(self, *, complete: bool, stamp_ns: int, now_s: float) -> None:
        """Fold one joint-state sample in."""
        if self._config.is_repeat(stamp_ns, self._last_ns):
            return
        gap = (
            self._last_ns is not None and stamp_ns - self._last_ns > self._timeout_s * 1e9
            if self._spans_gaps
            else self._config.is_gap(stamp_ns, self._last_ns)
        )
        self._last_ns = stamp_ns
        stale = self._last_s is not None and now_s - self._last_s > self._timeout_s
        if not complete or stale or gap:
            self._since_ns = None
        if not complete:
            return
        if self._since_ns is None:
            self._since_ns, self._samples = stamp_ns, 0
        self._samples += 1
        self._last_s = now_s

    def live(self, *, now_s: float) -> bool:
        """Whether enough fresh, complete samples back a claim about the jaws."""
        return (
            self._since_ns is not None
            and self._last_ns is not None
            and self._last_ns - self._since_ns >= self._config.consecutive_s * 1e9
            and self._samples >= self._config.consecutive_samples
            and self._last_s is not None
            and now_s - self._last_s <= self._timeout_s
        )


#: An oriented box in the base frame: ``(centre (3,), rotation (3, 3), half extents (3,))``.
_Box = tuple["NDArray[np.float64]", "NDArray[np.float64]", "NDArray[np.float64]"]
#: A primitive in its owning frame: ``(frame <- primitive (4, 4), bounding half extents (3,))``.
_FramedBox = tuple["NDArray[np.float64]", "NDArray[np.float64]"]


def _link_boxes(description: RobotDescription, link: str) -> tuple[_FramedBox, ...]:
    """``link``'s manifest collision primitives, bounded as boxes, in the link frame."""
    return tuple(
        (
            _xyz_rpy_matrix(geom.origin_xyz_rpy[:3], geom.origin_xyz_rpy[3:]),
            bounding_half_extents(geom.shape),
        )
        for geom in description.collision_geometry
        if geom.link_name == link
    )


def _clip_behind_tool_point(
    pose: NDArray[np.float64], half: NDArray[np.float64], tcp: NDArray[np.float64]
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """A box (``pose`` in the link, ``half``) with nothing behind the plane at ``tcp``.

    The plane is perpendicular to the approach ``u = tcp / |tcp|`` at ``|tcp|``. A box
    with an axis within 30 degrees of ``u`` is cut along that axis at the plane through
    ``tcp`` perpendicular to it (its frame kept); a more oblique box is first replaced
    by the box aligned with ``u`` that encloses it (wider), then cut along ``u``. The
    front is kept whole either way (the cut axis's half extent never drops below 2.5 mm);
    unchanged when nothing lies behind the plane.

    Example:
        >>> import numpy as np
        >>> pose = np.eye(4)
        >>> pose[2, 3] = -0.10  # a box below the link origin
        >>> p, h = _clip_behind_tool_point(
        ...     pose, np.array([0.05, 0.05, 0.05]), np.array([0.0, 0.0, -0.07])
        ... )
        >>> round(float(p[2, 3]), 3), round(float(h[2]), 3)  # back face at z = -0.07
        (-0.11, 0.04)
    """
    reach = float(np.linalg.norm(tcp))
    if reach <= 0.0:
        return pose, half
    u = tcp / reach
    rot = pose[:3, :3]
    centre = pose[:3, 3]
    back = float(centre @ u) - float(np.abs(rot.T @ u) @ half)
    if back >= reach:
        return pose, half
    proj = rot.T @ u
    i = int(np.argmax(np.abs(proj)))
    if abs(proj[i]) >= math.cos(math.radians(30.0)):
        # A box axis within 30 degrees of the approach (a hand-aligned box: the OpenArm
        # tool point sits ~15 degrees off link7's axis): cut along it, at the plane
        # through the palm point perpendicular to that axis — nothing in front of that
        # plane is lost, and the box keeps its frame.
        axis = rot[:, i] * math.copysign(1.0, proj[i])
        excess = float(tcp @ axis) - (float(centre @ axis) - half[i])
        if excess <= 0.0:
            return pose, half
        cut = min(excess, 2.0 * (half[i] - 0.0025))
        out_pose, out_half = pose.copy(), half.copy()
        out_half[i] -= cut / 2.0
        out_pose[:3, 3] += axis * (cut / 2.0)
        return out_pose, out_half
    # A frame with u as an axis: u, then the box axis least aligned with u made
    # orthogonal to it, then their cross product (right-handed).
    j = int(np.argmin(np.abs(rot.T @ u)))
    e2 = rot[:, j] - float(rot[:, j] @ u) * u
    e2 = e2 / float(np.linalg.norm(e2))
    frame = np.column_stack([u, e2, np.cross(u, e2)])
    enclosing = np.abs(frame.T @ rot) @ half  # half extents of the enclosing box
    front = float(centre @ u) + enclosing[0]
    new_back = min(reach, front - 0.005)
    out_half = enclosing.copy()
    out_half[0] = (front - new_back) / 2.0
    out_centre = centre + u * ((front + new_back) / 2.0 - float(centre @ u))
    out_pose = np.eye(4)
    out_pose[:3, :3] = frame
    out_pose[:3, 3] = out_centre
    return out_pose, out_half


def clip_payload_behind_tool_point(
    obj: AttachedCollisionObject, tcp_in_link: tuple[float, float, float] | None
) -> AttachedCollisionObject:
    """``obj`` with every box primitive clipped so nothing lies behind the tool point.

    A held object is between and beyond the jaws, never behind them in the palm; a
    segmentation mask that bled into the hand put payload boxes there, against the
    carrying wrist (#349 d15_mix07: payload vs ``openarm_right_link6``, -22.8 mm). Each
    box is clipped like ``_clip_behind_tool_point``; other shapes are kept as they are.
    ``None`` (no tool point) returns ``obj`` unchanged.
    """
    if tcp_in_link is None:
        return obj
    from openral_core import BoxShape, Pose6D
    from openral_core.geometry import rotation_to_quat_wxyz

    tcp = np.asarray(tcp_in_link, dtype=np.float64)
    t_link_obj = homogeneous_from_quat_xyz(obj.pose_in_link.xyz, obj.pose_in_link.quat_xyzw)
    t_obj_link = np.linalg.inv(t_link_obj)
    out = []
    for prim, t_link_prim in zip(obj.primitives, primitive_poses(obj, np.eye(4)), strict=True):
        if not isinstance(prim.shape, BoxShape):
            out.append(prim)
            continue
        half = np.asarray(prim.shape.half_extents_m, dtype=np.float64)
        pose, clipped = _clip_behind_tool_point(t_link_prim, half, tcp)
        if np.array_equal(clipped, half):
            out.append(prim)
            continue
        t_obj_prim = t_obj_link @ pose
        w, x, y, z = rotation_to_quat_wxyz(t_obj_prim[:3, :3])
        out.append(
            prim.model_copy(
                update={
                    "shape": BoxShape(
                        half_extents_m=(float(clipped[0]), float(clipped[1]), float(clipped[2]))
                    ),
                    "pose_in_object": Pose6D(
                        xyz=(
                            float(t_obj_prim[0, 3]),
                            float(t_obj_prim[1, 3]),
                            float(t_obj_prim[2, 3]),
                        ),
                        quat_xyzw=(x, y, z, w),
                        frame_id=prim.pose_in_object.frame_id,
                    ),
                }
            )
        )
    return obj.model_copy(update={"primitives": out})


def _inner_box_refinement(
    pose: NDArray[np.float64],
    half: NDArray[np.float64],
    inner_pose: NDArray[np.float64],
    inner_half: NDArray[np.float64],
) -> TightCollisionGeometry:
    """The inner box as a stage-2 refinement of the box (``pose``, ``half``), box-local.

    Its 8 corners, clamped into the outer box so the kernel's containment proof holds,
    are the hull; the 26-DOP is their extent along ``DOP_AXES``.
    """
    from openral_core.schemas import DOP_AXES, TightCollisionGeometry

    to_box = np.linalg.inv(pose) @ inner_pose
    corners = np.array(
        [
            to_box[:3, :3] @ (np.array(s, dtype=np.float64) * inner_half) + to_box[:3, 3]
            for s in itertools.product((-1.0, 1.0), repeat=3)
        ]
    )
    corners = np.clip(corners, -half, half)
    axes = np.asarray(DOP_AXES, dtype=np.float64)
    proj = corners @ axes.T
    return TightCollisionGeometry(
        dop_lo_m=tuple(float(v) for v in proj.min(axis=0)),
        dop_hi_m=tuple(float(v) for v in proj.max(axis=0)),
        hull_vertices_m=tuple((float(c[0]), float(c[1]), float(c[2])) for c in corners),
    )


def region_attachment(
    declaration: GraspDeclaration,
    *,
    attach_link: str,
    touch_links: Sequence[str],
    t_link_from_region: NDArray[np.float64],
    stamp_ns: int,
    support_z: float | None = None,
    extrinsic_error_m: float = MAX_PLANAR_ERR_M,
    tcp_in_link: tuple[float, float, float] | None = None,
    inner_region: PlaceRegion | None = None,
) -> AttachedCollisionObject:
    """The grasp-target leg's latched pre-grasp region as the held payload (design §2.2).

    At ATTACH the hand occludes the head camera, so the region measured *before* the
    grasp (head-view mask + voxel map, gated and tracked by ``_grasp_target_leg``) is a
    better payload than a re-segmentation. One box primitive with the region's half
    extents, posed at the region in the attach link; ``object_id`` is the declaration's
    ``object_id`` (what the kernel's handover matches the attachment against) or, when
    that is empty, its ``target_id``. The bridge passes the held fit bloated by the
    grasp-target margin on the sides and top and closed over the map cells it touches
    (``GraspTargetLeg.kernel_region(payload=True)``, Isaac i50, HZ-0115-32) — the very box
    the kernel latches from the handover on (``GraspTargetLeg.fill``) — so the target's
    own boundary cells are embedded residue at the kernel's attach-time snapshot.

    **Support witness.** The target still rests on the support it was measured on, so
    the payload's own box meets the support's cells at ATTACH (Isaac i42: -1.9 mm, a
    stop 90 ms after the handover). Given ``support_z`` — the support top the grasp-target
    leg measured under *this* region (``GraspTargetLeg.measured_support``; the held
    region's lower face is pinned one voxel above it, the payload's rests on it) — the
    payload carries the ADR-0092 D6 ``SupportContactWitness`` on that plane
    (``_place_target_leg.plane_witness``,
    ``support_id = "map_support_under:<target_id>"``, ``MAP_SUPPORT_PROXIMITY``), stamped
    ``stamp_ns``. ``None`` — nothing measured for this region — attests nothing. Its
    patch radius is the attached box's footprint (the bloated, closed one, not the tight
    fit): the band must reach every support cell the attached box can press into, and a
    bloated box pressed down meets support cells at its corners a tight-fit radius leaves
    outside the band (a stop on the support it was attested on).

    Args:
        declaration: The live declaration, carrying the accepted ``region``.
        attach_link: The gripper's attach link (the producer's).
        touch_links: Links allowed to touch the payload (the producer's).
        t_link_from_region: ``(4, 4)`` pose of ``region.frame_id`` in ``attach_link``.
        stamp_ns: The ATTACH instant.
        support_z: The measured support top under the region, in ``region.frame_id``
            (z up), or ``None``.
        extrinsic_error_m: The depth extrinsic's accuracy bound (the witness's
            penetration bound, capped at the kernel's 10 mm).
        tcp_in_link: The tool point in ``attach_link``, or ``None``. Given, a box axis
            within 30 degrees of the link-origin -> tool-point (approach) direction is
            shortened so the box's back face sits on the tool point, front face fixed (never
            below 5 mm): the held object is between and beyond the jaws, never behind them
            in the palm. The bridge passes the tool point, or the measured (unpadded) region's
            back face when that is further back (``_padding_clip_point``): only padding goes.
            The margin bloat on the top otherwise reached the carrying wrist
            (#349 p8/p9/p11_mix02: payload vs ``openarm_left_link6``, -2.5 to -4.3 mm).
        inner_region: The measured (unpadded) region the padded one grew from, in the
            same frame, or ``None``. Given, it rides as the payload box's stage-2
            refinement (``tight_geometry``: clipped like the box, clamped inside it):
            the kernel checks the payload against the robot's own links as this
            measured box, keeping the padding for the map (#349: a padded carton 1 cm
            from the torso read -15 to -40 mm against it).

    Returns:
        The attachment, evidence ``GRASP_TARGET_REGION``.

    Raises:
        ROSConfigError: If the declaration carries no region.
    """
    from openral_core import (
        AttachedCollisionObject as _Attached,
    )
    from openral_core import (
        AttachedCollisionPrimitive,
        AttachmentEvidenceKind,
        BoxShape,
        Pose6D,
    )
    from openral_core.geometry import homogeneous_from_quat_xyz, rotation_to_quat_wxyz

    region = declaration.region
    if region is None:
        raise ROSConfigError(f"grasp target {declaration.target_id!r} carries no region.")
    object_id = declaration.object_id or declaration.target_id
    pose = t_link_from_region @ homogeneous_from_quat_xyz(region.pose.xyz, region.pose.quat_xyzw)
    half = np.asarray(region.half_extents, dtype=np.float64)
    if tcp_in_link is not None:
        pose, half = _clip_behind_tool_point(pose, half, np.asarray(tcp_in_link, dtype=np.float64))
    tight = None
    if inner_region is not None:
        inner_pose = t_link_from_region @ homogeneous_from_quat_xyz(
            inner_region.pose.xyz, inner_region.pose.quat_xyzw
        )
        inner_half = np.asarray(inner_region.half_extents, dtype=np.float64)
        if tcp_in_link is not None:
            inner_pose, inner_half = _clip_behind_tool_point(
                inner_pose, inner_half, np.asarray(tcp_in_link, dtype=np.float64)
            )
        tight = _inner_box_refinement(pose, half, inner_pose, inner_half)
    w, x, y, z = rotation_to_quat_wxyz(pose[:3, :3])
    held = _Attached(
        object_id=object_id,
        attach_link=attach_link,
        touch_links=list(touch_links),
        primitives=[
            AttachedCollisionPrimitive(
                shape=BoxShape(half_extents_m=(float(half[0]), float(half[1]), float(half[2]))),
                tight_geometry=tight,
                pose_in_object=Pose6D(
                    xyz=(0.0, 0.0, 0.0), quat_xyzw=(0.0, 0.0, 0.0, 1.0), frame_id=object_id
                ),
            )
        ],
        pose_in_link=Pose6D(
            xyz=(float(pose[0, 3]), float(pose[1, 3]), float(pose[2, 3])),
            quat_xyzw=(x, y, z, w),
            frame_id=attach_link,
        ),
        confidence=_REGION_CONFIDENCE,
        evidence_kind=AttachmentEvidenceKind.GRASP_TARGET_REGION,
        evidence_ref=f"grasp_target_region:{declaration.target_id}:{region.evidence_ref}@{stamp_ns}",
        stamp_ns=stamp_ns,
    )
    if support_z is None:
        return held
    witness = plane_witness(
        held,
        np.asarray(np.linalg.inv(t_link_from_region), dtype=np.float64),
        plane_z=support_z,
        support_id=f"map_support_under:{declaration.target_id}",
        extrinsic_error_m=extrinsic_error_m,
        detail=(
            f"support top z={support_z:.4f} measured under the target (support_top_from_voxels); "
            "the payload's lower face rests on it"
        ),
        stamp_ns=stamp_ns,
    )
    return held.model_copy(update={"support_contact": witness})


def primitive_poses(
    obj: AttachedCollisionObject, t_frame_from_link: NDArray[np.float64]
) -> list[NDArray[np.float64]]:
    """``frame <- primitive`` (4, 4) for each primitive of ``obj``, given ``frame <- link``."""
    t_object = t_frame_from_link @ homogeneous_from_quat_xyz(
        obj.pose_in_link.xyz, obj.pose_in_link.quat_xyzw
    )
    return [
        t_object @ homogeneous_from_quat_xyz(p.pose_in_object.xyz, p.pose_in_object.quat_xyzw)
        for p in obj.primitives
    ]


#: How far a mobile base's planar dofs (``base_joints``) may move (m / rad) from a
#: reference before what was measured or frozen in ``base_frame`` is wrong
#: (``base_displaced``). Calibration points: above sim joint jitter at standstill;
#: 0.01 rad is 1 cm at a 1 m reach.
BASE_STILL_M = 0.01
BASE_STILL_RAD = 0.01


def base_displaced(
    reference: Sequence[float] | None,
    now: Sequence[float] | None,
    prismatic: Sequence[bool],
) -> bool:
    """Whether a mobile base's planar dofs left ``reference`` (``BASE_STILL_M`` / ``_RAD``).

    ``openral_core.geometry.base_displaced`` at this module's bounds. Unknown (``None``) on
    either side counts as moved: fail-closed.

    Example:
        >>> base_displaced((0.0, 0.0, 3.14), (0.005, 0.0, -3.14), (True, True, False))
        False
        >>> base_displaced((0.0, 0.0, 0.0), (0.02, 0.0, 0.0), (True, True, False))
        True
    """
    return _base_displaced(
        reference, now, prismatic, planar_m=BASE_STILL_M, turn_rad=BASE_STILL_RAD
    )


@dataclass(frozen=True)
class ReleaseWindow:
    """One gripper's released payload, frozen in the base frame until the jaws are clear.

    Opened on that gripper's DETACH (design note §2.3 "Release"): the position-stall
    DETACH fires as the jaws *open* past their hold, before the hand retreats, so
    dropping the payload then lets the occupancy map re-mark it inside the fingers' world margin and
    the first retreat chunk stops on it. Instead the payload stays a published,
    fully checked attached record (``freeze_released_attachment``) — which also
    keeps the octomap bridge clearing its cells — until the hand and jaws it
    exempts are proven ``release_clear_m`` away, ``release_timeout_s`` passes, the
    gripper grasps again, or a mobile base leaves its let-go pose (``base_moved``).

    Attributes:
        record: The frozen record, attached to the base link.
        opened_s: Monotonic seconds at DETACH.
        hand_link: The held record's attach link (the hand), posed through tf2.
        hand_boxes: The hand's collision primitives, bounded, in the hand frame.
        jaws: ``(chain, boxes)`` per link the record exempts below the hand (its
            ``touch_links``: ``RobotDescription.grasp_contact_links`` of this gripper):
            the edges from the hand down to the link, each ``(edge, origin)``, and the
            link's bounded primitives in its frame. An edge is a jaw joint, a
            ``MimicJoint`` (the OpenArm's second finger, the Robotiq's knuckles and
            inner fingers; posed at ``value_at`` of its leader's angle) or a rigid
            ``fixed_attachments`` row (the Robotiq's outer finger on its knuckle).
            ``chain`` is ``None`` for a link the hand does not reach: then the
            clearance is unknown, never clear.
        urdf_curves: Each curved jaw joint's ``JointSpec.urdf_curve`` by name: a jaw
            position goes through it before posing (issue #533).
        base_dofs: A mobile base's ``base_joints`` positions at the jaw's let-go sample
            (the first of the DETACH debounce), ``None`` on a fixed base. The record is
            frozen in ``base_frame``, which rides the base while the released object
            stays in the world: the bridge checks ``base_moved`` on every joint-state
            sample and ends the window on the first one past this pose.
        base_prismatic: ``base_prismatic(description)``: which of those dofs are prismatic.
    """

    record: AttachedCollisionObject
    opened_s: float
    hand_link: str
    hand_boxes: tuple[_FramedBox, ...]
    jaws: tuple[
        tuple[tuple[tuple[Any, NDArray[np.float64]], ...] | None, tuple[_FramedBox, ...]], ...
    ]
    urdf_curves: Mapping[str, tuple[tuple[float, float], ...]] = field(default_factory=dict)
    base_dofs: tuple[float, ...] | None = None
    base_prismatic: tuple[bool, ...] = ()

    @classmethod
    def open(
        cls,
        description: RobotDescription,
        held: AttachedCollisionObject,
        *,
        base_link: str,
        t_base_from_link: NDArray[np.float64],
        now_s: float,
        stamp_ns: int,
        base_dofs: tuple[float, ...] | None = None,
    ) -> ReleaseWindow:
        """Freeze ``held`` and collect the geometry the separation test needs.

        Args:
            description: The robot manifest (collision geometry, jaw joints).
            held: The attachment held until DETACH.
            base_link: ``base_frame``: the collision model's root link, or a mobile
                base's link above only the planar ``base_joints`` (``_release_base_link``).
            t_base_from_link: The hand's pose in ``base_link`` at DETACH.
            now_s: Monotonic seconds at DETACH.
            stamp_ns: Source-clock stamp of the DETACH sample: the frozen record's
                ``stamp_ns`` (never earlier than ``held``'s), so a payload carried across
                a drive is not judged to predate the drive.
            base_dofs: A mobile base's ``base_joints`` positions at let-go; ``None`` on a
                fixed base.

        Returns:
            The open window.
        """
        jaws = tuple(
            (
                _edge_chain(description, held.attach_link, link),
                _link_boxes(description, link),
            )
            for link in held.touch_links
            if link != held.attach_link
        )
        return cls(
            record=freeze_released_attachment(
                held,
                base_link=base_link,
                t_base_from_link=t_base_from_link,
                stamp_ns=max(stamp_ns, held.stamp_ns),
            ),
            opened_s=now_s,
            hand_link=held.attach_link,
            hand_boxes=_link_boxes(description, held.attach_link),
            jaws=jaws,
            urdf_curves={j.name: j.urdf_curve for j in description.joints if j.urdf_curve},
            base_dofs=base_dofs,
            base_prismatic=base_prismatic(description) if base_dofs is not None else (),
        )

    def base_moved(self, base_dofs: Sequence[float] | None) -> bool:
        """Whether a mobile base has left its let-go pose, so the frozen record is wrong.

        Always ``False`` on a fixed base. On a mobile one unknown dofs count as moved:
        dropping the record is the fail-closed side (the object is again voxels the
        kernel avoids, and the voxel bridge stops clearing its box).

        Args:
            base_dofs: The ``base_joints`` positions now, or ``None`` when unknown.

        Returns:
            ``base_displaced`` from the let-go pose.
        """
        if self.base_dofs is None:
            return False
        return base_displaced(self.base_dofs, base_dofs, self.base_prismatic)

    def clearance_m(
        self,
        t_base_from_hand: NDArray[np.float64],
        positions: Mapping[str, float],
    ) -> float | None:
        """Lower bound on the gap between the frozen payload and every link it exempts.

        Args:
            t_base_from_hand: The hand's pose in the base frame now.
            positions: Latest joint positions by joint name (the jaws' angles).

        Returns:
            The smallest box-gap lower bound over (exempted link primitive,
            payload primitive) pairs, or ``None`` when a jaw position is unknown
            — unknown is never "clear".
        """
        placed: list[tuple[NDArray[np.float64], tuple[_FramedBox, ...]]] = [
            (t_base_from_hand, self.hand_boxes)
        ]
        for chain, jaw_boxes in self.jaws:
            if chain is None:
                return None  # a link the hand does not reach: unknown, never clear
            t_link = t_base_from_hand
            for edge, origin in chain:
                if isinstance(edge, JointSpec | MimicJoint):
                    # A mimic follower reads its leader's URDF value: multiplier * u + offset.
                    driving = edge.mimics if isinstance(edge, MimicJoint) else edge.name
                    if driving not in positions:
                        return None
                    q = positions[driving]
                    if driving in self.urdf_curves:
                        q = curve_value(self.urdf_curves[driving], q)
                    q = edge.value_at(q) if isinstance(edge, MimicJoint) else q
                    t_link = t_link @ origin @ _joint_motion(edge, q)
                else:  # a rigid fixed_attachments row
                    t_link = t_link @ origin
            placed.append((t_link, jaw_boxes))
        # The frozen record is attached to the base link: its link frame is the base.
        payload: list[_Box] = [
            (t[:3, 3], t[:3, :3], bounding_half_extents(primitive.shape))
            for t, primitive in zip(
                primitive_poses(self.record, np.eye(4)), self.record.primitives, strict=True
            )
        ]
        gap = np.inf
        for t_link, link_boxes in placed:
            for t_prim, half in link_boxes:
                t = t_link @ t_prim
                link_box = (t[:3, 3], t[:3, :3], half)
                for box in payload:
                    gap = min(gap, box_gap_lower_bound_m(link_box, box))
        return float(gap)

    def close_reason(
        self, *, now_s: float, clearance_m: float | None, clear_m: float, timeout_s: float
    ) -> str:
        """Why the window ends now — ``"timeout"`` or ``"separation"`` — or ``""`` to keep it.

        The bridge's other close reasons — ``"attach"`` (a new grasp) and ``"base_moved"``
        (``base_moved``, judged per joint-state sample) — are decided outside this.

        Args:
            now_s: Monotonic seconds now.
            clearance_m: ``clearance_m(...)`` now; ``None`` when unknown.
            clear_m: ``VisionAttachmentConfig.release_clear_m``.
            timeout_s: ``VisionAttachmentConfig.release_timeout_s``.

        Returns:
            The close reason, or ``""``.
        """
        if now_s - self.opened_s >= timeout_s:
            return "timeout"
        if clearance_m is not None and clearance_m > clear_m:
            return "separation"
        return ""


def _tree_links(description: RobotDescription) -> tuple[set[str], set[str]]:
    """``(parents, children)`` of every joint and fixed attachment in the manifest."""
    parents = {j.parent_link for j in description.joints}
    parents |= {f.parent_link for f in description.fixed_attachments}
    children = {j.child_link for j in description.joints}
    children |= {f.child_link for f in description.fixed_attachments}
    return parents, children


def _release_base_link(description: RobotDescription, *, hal_mode: str) -> str:
    """The manifest's ``base_frame``, proven to be a link the kernel's collision FK never moves.

    That is the root of the kinematic tree, or a link reached from the root only
    through fixed edges (``fixed`` joints, ``fixed_attachments``: the kernel's
    ``link_static_`` accepts those too) and — on a mobile manipulator — the manifest's
    planar ``base_joints``: the same dofs the deploy launch passes as the kernel's
    ``collision_base_dofs``, which it zeroes before the base-relative FK. Either way
    a record attached to ``base_frame`` stays put in every predicted configuration.
    On a mobile base that holds only while the base stands still, so the bridge
    drops the frozen record on the first joint-state sample whose base dofs left
    the let-go pose (``ReleaseWindow.base_moved``). That relaxation is sim-only
    until the safety WG signs it off for hardware: ``hal_mode`` other than
    ``"sim"`` refuses it.

    Args:
        description: The robot manifest.
        hal_mode: The HAL node's ``hal_mode`` (``"sim"`` or ``"real"``).

    Raises:
        ROSConfigError: ``base_frame`` is not a parent link of the tree, a joint
            other than a fixed or planar base joint (a lift, an arm joint) lies
            between it and the root, the walk to the root revisits a link (a cyclic
            manifest), or it passes a planar base joint outside ``hal_mode`` ``"sim"``.
    """
    base = description.base_frame
    parents, _children = _tree_links(description)
    if base not in parents:
        raise ROSConfigError(
            f"vision attachment: base_frame {base!r} of {description.name!r} is no joint's "
            "parent link (a leaf or an unknown link), so a released payload cannot be "
            "frozen on it."
        )
    planar = set(description.base_joints or ())
    edges: dict[str, JointSpec | FixedAttachment] = {
        e.child_link: e for e in description.fixed_attachments
    }
    edges.update({j.child_link: j for j in description.joints})
    link, seen, mobile = base, {base}, False
    while link in edges:
        edge = edges[link]
        if isinstance(edge, JointSpec) and edge.name in planar:
            mobile = True
        elif isinstance(edge, JointSpec) and edge.joint_type is not JointType.FIXED:
            raise ROSConfigError(
                f"vision attachment: base_frame {base!r} of {description.name!r} hangs below "
                f"{edge.name!r} (parent {edge.parent_link!r}), which is neither fixed nor one "
                f"of its planar base_joints {sorted(planar)}: the kernel's collision FK moves "
                "it, so a released payload cannot be frozen on it."
            )
        link = edge.parent_link
        if link in seen:
            raise ROSConfigError(
                f"vision attachment: the kinematic tree of {description.name!r} has a cycle "
                f"through {link!r} above base_frame {base!r}."
            )
        seen.add(link)
    if mobile and hal_mode != "sim":
        raise ROSConfigError(
            f"vision attachment: base_frame {base!r} of {description.name!r} rides its planar "
            f"base_joints; freezing a released payload on it is sim-only (hal_mode={hal_mode!r})"
            " until the safety WG signs it off for hardware."
        )
    return base


#: What one grasp needs from TF and the manifest before it can prompt:
#: ``(t_link_from_cam, tcp_in_link, negative_points_in_link)``.
#: A cached depth frame: ``(depth_m grid, header stamp ns, header frame_id)``.
_DepthEntry = tuple[NDArray[np.float64], int, str]

_PromptContext = tuple[
    "NDArray[np.float64]",
    tuple[float, float, float],
    list[tuple[float, float, float]],
]


@dataclass(frozen=True)
class VisionAttachmentConfig:
    """Wiring for ``VisionAttachmentBridge``.

    Attributes:
        camera: Logical camera id — a ``SensorSpec`` name in the robot manifest.
            Only the id and its existence come from the manifest: the optical
            frame is the depth image's ``header.frame_id`` and the intrinsics are
            the driver's live ``CameraInfo``, because this geometry feeds
            collision and a manifest's nominal values may not describe the
            stream (the OpenArm ZED: body-frame ``frame_id``, fx 960 vs a measured
            1498.18). Empty selects the manifest's first camera with intrinsics.
        depth_topic: ``sensor_msgs/Image`` topic carrying that camera's metric
            depth (``32FC1`` metres or ``16UC1`` millimetres), in a REP-103
            optical frame named by its header. The segmenter's RGB stream must
            be **registered** to it (same optical frame and view — true for the
            ZED ``rgb/color/rect`` / ``depth/depth_registered`` pair): the TCP is
            sent already in this frame, and masks are resampled onto it.
        camera_info_topic: ``sensor_msgs/CameraInfo`` for that depth stream.
            Empty / ``None`` → ``camera_topic(camera, CameraTopicKind.DEPTH_CAMERA_INFO)``.
            No message yet, an uncalibrated one, or one whose size differs from
            the depth raster sends the grasp to the conservative box — never to
            the manifest's nominal K.
        service_name: ``SegmentInView`` service to call.
        deadline_s: Upper bound on one segmentation, from request to reply.
            *Calibration point*, ``0.25`` s — a warmed call was measured at
            ~53 ms on the reference GPU plus a service round trip, so this is
            roughly a 4x margin over the measured path while staying the same
            order as the ~100 ms barrier it rides inside. A **CPU-only** host is
            far slower than that and must raise this deliberately; leaving it at
            the default there means every grasp falls back, which is safe,
            visible in the log, and useless.
        tcp_frame: tf2 frame of the tool center point. Empty resolves, on a
            single-gripper robot, to the gripper joint's ``child_link`` — the
            moving jaw — looked up through tf2, and on a multi-gripper robot to
            each gripper joint's ``origin_xyz`` (the same jaw link origin,
            read from the manifest without TF). A robot with a calibrated
            mid-jaw frame should name it here rather than accept the
            approximation. Single-gripper only: set on a robot with several
            gripper joints it is a ``ROSConfigError``.
        jaw_tip_frames: Optional tf2 frames used as **negative** prompt points,
            pushing the mask off the gripper fingers. Empty = none; the single
            positive point at the TCP is what makes the prompt meaningful.
            Single-gripper only, like ``tcp_frame``.
        object_id: Identity stamped on the attachment, suffixed
            ``:<gripper joint>`` so each hand's slot is unique. Vision cannot
            name what it segmented, so this is a stable slot ("the thing in the
            jaws"), not a recognition result.
        tf_frames: Manifest link name -> tf2 frame name, for robots whose
            published TF tree spells a link differently from the manifest. Used
            only for tf2 lookups (attach link <- camera / TCP / jaw tips); the
            published attachment keeps
            the manifest link, because the kernel's collision model is keyed on
            manifest links. Every entry must be a **proven identity** — the
            same rigid body with the same origin — never a nearby frame. The
            OpenArm case: the manifest's ``openarm_<side>_link7`` is the body
            joint7 drives, which the MJCF and the vendor URDF the real cell
            publishes both call ``openarm_<side>_ee_base_link`` (origin at
            joint7). Empty = look every link up by its manifest name.
        evidence_timeout_s: How old the newest joint-state sample carrying a
            finite jaw position for every gripper may be before the attachment
            heartbeat stops. *Calibration point*, ``0.5`` s — several HAL read
            ticks at any rate the cell runs, and well inside the kernel's
            attached-collision deadline, so a dead position channel surfaces as a
            kernel drop rather than as a stale "nothing attached".
        evidence_run_spans_gaps: Sim twin only — set by the HAL node exactly when
            ``twin_jaw_evidence_timeout_s`` applies (``hal_mode`` ``"sim"`` with an
            idle-stepping HAL). A joint-state sample gap shorter than
            ``evidence_timeout_s`` then does not restart the evidence run, so a
            re-inference pause does not withhold the heartbeat for a fresh debounce
            as the arm resumes. Default ``False``: real hardware streams continuously
            and any gap over ``max_gap_s`` restarts the run.
        grasp_target_enabled: Run the pre-grasp target producer leg
            (``_grasp_target_leg``): measure the live ``GraspDeclaration``'s
            region from its ``search_box``, the voxel map and ``SegmentInView``,
            and put it on every attachment publication. Default off.
        grasp_target_rate_hz: Re-measurement rate, 2-5 Hz (design §2.2).
        grasp_target_freeze_s: How long past its ``stamp_ns`` the last accepted
            region survives while the view is lost (the gripper occluding the
            target). ``None`` (default) = ``2 * grid_max_age_s``: at most twice
            the deploy's kernel voxel deadline. Refused above ``2 *
            grid_max_age_s`` — the kernel's ``grasp_region_max_age_s`` — past which
            the map the region was vouched against is superseded. *Calibration point.*
        grasp_target_min_cells: Fewest occupied cells the seed cluster above the
            support plane may have. *Calibration point.*
        grasp_target_min_cover: Fraction of the region's footprint cell count
            that must be occupied in the map. *Calibration point.*
        grasp_target_support_search_below_m: How far below the search box the
            target leg looks for the surface the target stands on, at most 0.5 m.
            *Calibration point.*
        grasp_target_support_probe_margin_m: Outer reach, from the target's
            footprint, of the ring that must be occupied for a layer to count as
            its support. *Calibration point.*
        grasp_target_occluder_margin_m: Distance (beyond one voxel) from the
            held region within which a declared contact link's hand point (its
            leg's TCP, ``jaw_point``) makes a shrunken re-fit an occlusion by the
            robot's own hand, at most 0.10 m; also how far beyond the region the TCP or
            the jaw's closing midpoint may be for an ATTACH to be on it (``jaw_at``).
            *Calibration point.*
        grasp_target_approach_m: Approach-armed target (``_grasp_target_leg``):
            while a live declaration has no ``search_box``, a hand whose TCP comes
            within this distance of occupied cells arms a one-hand declaration
            measured around its jaws, so no one has to name the target (the policy
            picks it). ``None`` = off (default). At most
            ``GraspDeclaration.MAX_HALF_EXTENT_M``. *Calibration point.*
        grasp_target_margin_m: How far the grasp target is bloated, metres
            (``VisionAttachmentRuntime.grasp_target_margin_m``, whose default this is:
            ``DEFAULT_GRASP_TARGET_MARGIN_M`` = ``0.0``, no bloat unless the scene names
            one): the kernel's pre-handover region is the held region grown by it on every
            face, downward too; the region payload grows by it on the sides and the top
            only (``GraspTargetLeg.kernel_region``), and from the handover on that payload
            box is also the region the kernel latches (``GraspTargetLeg.fill`` publishes
            it). ``0.0`` = unbloated. In
            ``[0, VisionAttachmentRuntime.MAX_GRASP_TARGET_MARGIN_M]``, else
            ``ROSConfigError`` from the leg. *Calibration point*, Safety-WG (HZ-0115-32).
        grasp_target_premeasure: Pre-measure object instances from head-camera
            segmentation before any hand arms, confirmed by the voxel map
            (``openral_core.object_primitives``, ``GraspTargetLeg(premeasure=True)``), so the region
            exists on the arming tick without the policy pausing
            (``docs/reference/object-primitives-design.md``). Prototype, default off;
            needs ``grasp_target_enabled``.
        release_clear_m: How far every link a released payload's frozen record
            exempts (the hand and its jaws) must be from it before the record is
            dropped (``ReleaseWindow``). The deploy sets it to the kernel's
            world-voxel margin plus one voxel resolution: once the record goes,
            the octomap re-marks the payload's cells, and a cell is a cube the
            kernel measures against at that margin. The ``0.04`` m default only
            serves code that builds the bridge directly (tests);
            ``ManifestHALLifecycleNode`` refuses to start the leg unless the
            deploy passes the value. A lower
            bound is measured (bounding boxes, separating axes), so the window can
            only stay open longer than the true gap needs. Also the region payload's
            support-witness rise tolerance. In ``(0, MAX_RELEASE_CLEAR_M]`` (0.1 m), else
            ``ROSConfigError`` at construction. *Calibration point.*
        release_timeout_s: Hard bound on a release window: the frozen record is
            dropped this long after DETACH even if the jaws were never proven
            clear — the kernel then sees the re-marked payload and stops a
            retreat still inside its margin (fail-closed). The bridge sees no goal
            end, so this is the window's bound when the hand does not retreat.
            *Calibration point*, ``3.0`` s.
        grid_max_age_s: Oldest ``/openral/world_voxels`` grid the grasp-target
            and place-target legs may use, seconds. The deploy sets it to the
            safety kernel's ``world_voxel_deadline_s``: a grid the kernel itself
            would refuse as stale cannot vouch for a region. The ``1.0`` s default
            only serves code that builds the bridge directly (tests);
            ``ManifestHALLifecycleNode`` refuses to start the leg unless the
            deploy passes the value.
        mask_depth_max_skew_s: Largest accepted ``|mask stamp - depth stamp|``:
            a ``SegmentInView`` mask (stamped with the RGB frame the segmenter
            captured) is only back-projected through a depth frame from the
            same instant. The ZED driver publishes RGB and depth of one grab
            with one stamp, so a same-grab pair has zero skew; ``0.1`` s admits
            the two latest caches being one frame apart at >= 10 Hz and refuses
            pairs several frames apart, across which the hand and the payload
            have moved. A refusal is a ``GRIPPER_CLOSURE`` fallback in the
            attachment path and a lost view in the grasp-target leg.
            *Calibration point.*
        place_target_enabled: Run the real place producer leg
            (``_place_target_leg``): measure the support patch directly under the
            carried payload from the voxel map, publish it as a place region (no
            dispatch declaration needed), and attest the map-support proximity
            witness. Default off; it rests on drafted, unapproved ADR-0097 /
            ADR-0092 D6 amendments.
        place_target_rate_hz: Measurement / re-verification rate.
        place_target_freeze_s: How long past its last verification a latched
            patch survives a lost view (the payload and hand occluding the board).
            ``None`` (default) = ``2 * grid_max_age_s``, which is also its ceiling:
            the kernel drops a place region older than that (``place_region_max_age_s``).
            *Calibration point.*
        place_target_search_depth_m: How far below the carried payload's bottom the
            leg looks for the surface it would land on. *Calibration point.*
        place_target_extrinsic_error_m: The depth extrinsic's accuracy bound: it
            grows the patch on every side and the free height, and is the witness
            tolerance with one voxel. Default
            ``openral_core.depth_extrinsic.MAX_PLANAR_ERR_M``. *Calibration point.*
        self_filtered_cloud_topic: The robot self-filter's output cloud
            (``openral_octomap_bridge``'s ``robot_self_filter``) for THIS camera's
            captures, set by the deploy launch when that filter runs. The grasp
            target leg then fits only masked pixels whose point the filter kept
            (``mask_without_removed_points``), so the robot's own fingers never enter
            the target's fit. Empty: no removal (the fit sees the hand).
        publish_attachment_state: Publish ``/openral/attachment_state``. ``False`` when
            the #418 object tracker owns that topic (``object_tracking: tracking | on``): the
            bridge is then only the grasp trigger feeding ``/openral/grasp_events`` (what
            the tracker binds from). No ``SegmentInView`` call, no grasp- or place-target
            leg, no depth / voxel subscription and no heartbeat — everything those produce
            would only feed the topic it no longer publishes. The ack barrier stays: an
            ATTACH holds the action ack until the tracker's next ``attachment_state``
            revision, at most ``deadline_s``.
    """

    camera: str = ""
    depth_topic: str = ""
    camera_info_topic: str | None = None
    self_filtered_cloud_topic: str = ""
    service_name: str = DEFAULT_SEGMENT_SERVICE
    deadline_s: float = _HAL.deadline_s
    tcp_frame: str = ""
    jaw_tip_frames: tuple[str, ...] = ()
    object_id: str = "grasped_payload"
    tf_frames: Mapping[str, str] = field(default_factory=dict)
    evidence_timeout_s: float = _HAL.evidence_timeout_s
    evidence_run_spans_gaps: bool = False
    grasp_target_enabled: bool = False
    grasp_target_rate_hz: float = _HAL.grasp_target_rate_hz
    grasp_target_freeze_s: float | None = None
    grasp_target_min_cells: int = _HAL.grasp_target_min_cells
    grasp_target_min_cover: float = _HAL.grasp_target_min_cover
    grasp_target_support_search_below_m: float = _HAL.grasp_target_support_search_below_m
    grasp_target_support_probe_margin_m: float = _HAL.grasp_target_support_probe_margin_m
    grasp_target_occluder_margin_m: float = _HAL.grasp_target_occluder_margin_m
    grasp_target_approach_m: float | None = None
    grasp_target_margin_m: float = VisionAttachmentRuntime.DEFAULT_GRASP_TARGET_MARGIN_M
    grasp_target_premeasure: bool = False
    # One release clearance and lifetime everywhere: the tracking thresholds file, `release`.
    release_clear_m: float = _RELEASE.clear_m
    release_timeout_s: float = _RELEASE.clear_timeout_s
    grid_max_age_s: float = _HAL.grid_max_age_s
    mask_depth_max_skew_s: float = 0.1
    place_target_enabled: bool = False
    place_target_rate_hz: float = _HAL.place_target_rate_hz
    place_target_freeze_s: float | None = None
    place_target_search_depth_m: float = _HAL.place_target_search_depth_m
    place_target_extrinsic_error_m: float = MAX_PLANAR_ERR_M
    publish_attachment_state: bool = True


@dataclass(frozen=True)
class SegmentOutcome:
    """What one ``SegmentInView`` round trip yielded, and why.

    Attributes:
        use_masks: Whether the reply carried candidates worth gating. ``False``
            sends the producer down its conservative fallback path.
        reason: Typed, human-readable explanation, empty only on the clean path.
            Logged and carried into the attachment trace.
    """

    use_masks: bool
    reason: str


def resolve_segment_outcome(
    *,
    timed_out: bool,
    ok: bool,
    failure_reason: str,
    mask_count: int,
) -> SegmentOutcome:
    """Decide how one service round trip resolves — pure, so it is testable.

    Every branch that is not "the segmenter returned candidates" ends in the
    conservative fallback, and every one of them names itself. There is no
    branch that skips the attachment.

    Args:
        timed_out: The deadline expired before a reply arrived.
        ok: The reply's ``ok`` flag.
        failure_reason: The reply's typed ``failure_reason``.
        mask_count: How many candidate masks the reply carried.

    Returns:
        The ``SegmentOutcome``.

    Example:
        >>> late = resolve_segment_outcome(
        ...     timed_out=True, ok=False, failure_reason="", mask_count=0
        ... )
        >>> late.use_masks, late.reason.split(":")[0]
        (False, 'ROSDeadlineMissed')
        >>> resolve_segment_outcome(timed_out=False, ok=True, failure_reason="", mask_count=3)
        SegmentOutcome(use_masks=True, reason='')
    """
    if timed_out:
        return SegmentOutcome(
            use_masks=False,
            reason="ROSDeadlineMissed: SegmentInView did not answer within the attach deadline",
        )
    if not ok:
        return SegmentOutcome(
            use_masks=False,
            reason=failure_reason or "ROSPerceptionStale: SegmentInView returned ok=False",
        )
    if mask_count == 0:
        return SegmentOutcome(
            use_masks=False,
            reason="ROSPerceptionStale: SegmentInView returned ok=True with no candidate masks",
        )
    return SegmentOutcome(use_masks=True, reason="")


def decode_mono8_mask(data: bytes, *, height: int, width: int) -> NDArray[np.bool_]:
    """Decode ``mono8`` mask bytes into an ``(H, W)`` boolean array.

    The reader half of ``segmenter_node.mono8_bytes_from_mask``. Any non-zero
    pixel is set — the producer writes 255, but a mask that survived a lossy hop
    must not silently become empty because it arrived as 254.

    Args:
        data: ``height * width`` tightly-packed bytes.
        height: Rows.
        width: Columns.

    Returns:
        The boolean mask.

    Raises:
        ROSConfigError: If the payload length does not match ``height * width``.

    Example:
        >>> decode_mono8_mask(bytes([255, 0]), height=1, width=2).tolist()
        [[True, False]]
    """
    flat = np.frombuffer(data, dtype=np.uint8)
    if flat.size != height * width:
        raise ROSConfigError(
            f"decode_mono8_mask: {flat.size} bytes for a {height}x{width} mono8 mask."
        )
    return np.asarray(flat.reshape(height, width) != 0, dtype=bool)


def mask_depth_skew_reason(
    mask_stamps_ns: Sequence[int], depth_stamp_ns: int, *, max_skew_s: float
) -> str:
    """Refuse masks whose capture stamp is too far from the depth frame they meet.

    The segmenter masks the RGB frame it captured and stamps each mask with that
    frame's stamp; the HAL back-projects the mask through the depth frame *it*
    holds. Nothing else pairs the two, so a mask from one instant laid on depth
    from another describes pixels of a scene that has since moved (the hand,
    the payload) — evidence of nothing.

    Args:
        mask_stamps_ns: Each mask's ``header.stamp``, ns.
        depth_stamp_ns: The depth frame's ``header.stamp``, ns.
        max_skew_s: Largest accepted ``|mask - depth|``, seconds.

    Returns:
        A typed reason (``ROSPerceptionStale: ...``) when any mask is too far
        off, else ``""``.

    Example:
        >>> mask_depth_skew_reason([1_000_000_000], 1_050_000_000, max_skew_s=0.1)
        ''
        >>> mask_depth_skew_reason([1_000_000_000], 1_200_000_000, max_skew_s=0.1)[:19]
        'ROSPerceptionStale:'
    """
    worst = max((abs(m - depth_stamp_ns) for m in mask_stamps_ns), default=0)
    if worst <= max_skew_s * 1e9:
        return ""
    return (
        f"ROSPerceptionStale: SegmentInView mask captured {worst / 1e9:.3f} s from the "
        f"depth frame it would be back-projected through (> {max_skew_s:.3f} s)"
    )


def mask_stamps_ns(masks: Sequence[Any]) -> list[int]:
    """``header.stamp`` of each ``sensor_msgs/Image`` mask, in ns."""
    return [int(m.header.stamp.sec) * 1_000_000_000 + int(m.header.stamp.nanosec) for m in masks]


def build_segment_request(
    *,
    stamp_ns: int,
    camera: str,
    t_link_from_cam: NDArray[np.float64],
    tcp_in_link: tuple[float, float, float],
    negatives_in_link: Sequence[tuple[float, float, float]] = (),
) -> Any:
    """Build a ``SegmentInView`` request whose prompts are in the camera's optical frame.

    The bridge already holds ``link <- camera`` from tf2, so it sends the TCP and
    jaw-tip prompts in the depth stream's own optical frame, with an empty
    ``frame_id`` — which the segmenter reads as "already in my optical frame" —
    instead of asking it to re-resolve a link its TF tree may not carry.
    Precondition: the segmenter's RGB is registered to the depth stream.

    Args:
        stamp_ns: The depth frame the masks will be back-projected through.
        camera: Logical camera id.
        t_link_from_cam: ``(4, 4)`` transform mapping optical-frame points into
            the attach link.
        tcp_in_link: TCP in the attach link.
        negatives_in_link: Jaw-tip negative prompts in the attach link.

    Returns:
        The ``openral_msgs.srv.SegmentInView.Request``.
    """
    from builtin_interfaces.msg import Time
    from geometry_msgs.msg import Point
    from openral_msgs.srv import SegmentInView

    t_cam_from_link = np.linalg.inv(t_link_from_cam)

    def _to_cam(point: tuple[float, float, float]) -> Any:
        x, y, z = (t_cam_from_link @ np.array([*point, 1.0], dtype=np.float64))[:3]
        return Point(x=float(x), y=float(y), z=float(z))

    request = SegmentInView.Request()
    request.stamp = Time(sec=stamp_ns // 1_000_000_000, nanosec=stamp_ns % 1_000_000_000)
    request.camera = camera
    request.frame_id = ""
    request.tcp_point = _to_cam(tcp_in_link)
    request.negative_points = [_to_cam(point) for point in negatives_in_link]
    return request


class VisionAttachmentBridge:
    """Drive SegmentInView from grasp events and hold the ack barrier for it.

    One leg per ``role: gripper`` joint: each has its own position-stall trigger,
    evidence producer, and in-flight request, and the barrier stays shut while
    any leg is pending. Every publish carries the union of every leg's current
    attachment, so one hand's grasp never erases the other's payload.

    Args:
        node: The HAL lifecycle node. Owns the executor these callbacks run on.
        description: The robot manifest — gripper joints, camera intrinsics,
            frames.
        on_perception_ready: Called when a held barrier is released, so the node
            can publish the deferred ``action_applied`` tick. Same callback the
            simulator bridge is given.
        config: Wiring and the segmentation deadline.
        gate_config: Geometric gate thresholds handed to the producer.
        trigger_config: Debounce for every leg's position-stall trigger and the heartbeat
            evidence; the thresholds are each gripper joint's own ``closure_calibration``
            in the manifest. ``None`` derives it from the manifest's control rate
            (``PositionStallConfig.for_rate``; the 30 Hz-tuned defaults when it declares
            none) — the HAL node passes one derived from the rate it actually feeds.
        hal_mode: The HAL node's ``hal_mode``. A mobile manipulator's release window
            (frozen on a ``base_frame`` that rides ``base_joints``) is sim-only
            (``_release_base_link``); default ``"real"`` refuses it.

    Raises:
        ROSConfigError: If the manifest cannot support the producer or the
            trigger (no gripper joints, a gripper joint with no
            ``closure_calibration``, no camera intrinsics),
            ``tcp_frame`` / ``jaw_tip_frames`` is set on a robot with more
            than one gripper joint, or a mobile base runs outside ``hal_mode`` ``"sim"``.

    Example:
        >>> from openral_core import RobotDescription
        >>> d = RobotDescription.from_yaml("robots/openarm/robot.yaml")
        >>> bridge = VisionAttachmentBridge(
        ...     None, d, config=VisionAttachmentConfig(camera="head_zed")
        ... )
        >>> bridge.gripper_joint_names
        ('left_gripper', 'right_gripper')
    """

    def __init__(  # noqa: PLR0915  # reason: flat attribute-init list
        self,
        node: Any,
        description: RobotDescription,
        *,
        on_perception_ready: Any = None,
        config: VisionAttachmentConfig | None = None,
        gate_config: VisionGateConfig | None = None,
        trigger_config: PositionStallConfig | None = None,
        hal_mode: str = "real",
    ) -> None:
        """Resolve manifest-derived wiring; create no ROS entities yet."""
        self._node = node
        self._description = description
        self._config = config or VisionAttachmentConfig()
        self._on_perception_ready = on_perception_ready
        rate_hz = description.control_rate_hz
        if trigger_config is None:
            trigger_config = (
                PositionStallConfig() if rate_hz is None else PositionStallConfig.for_rate(rate_hz)
            )
        self._legs = self._build_legs(gate_config, trigger_config)
        # The manifest K is never projected through: it only fills the
        # producer's signature on the no-mask paths, which never back-project.
        self._camera, self._no_mask_intrinsics = self._resolve_camera()
        if not (self._config.mask_depth_max_skew_s > 0.0 and self._config.grid_max_age_s > 0.0):
            raise ROSConfigError(
                "vision attachment: mask_depth_max_skew_s and grid_max_age_s must be positive, "
                f"got {self._config.mask_depth_max_skew_s} and {self._config.grid_max_age_s}."
            )
        if self._config.release_clear_m <= 0.0 or self._config.release_timeout_s <= 0.0:
            raise ROSConfigError(
                "vision attachment: release_clear_m and release_timeout_s must be positive, got "
                f"{self._config.release_clear_m} and {self._config.release_timeout_s}."
            )
        if self._config.release_clear_m > MAX_RELEASE_CLEAR_M:
            raise ROSConfigError(
                f"vision attachment: release_clear_m={self._config.release_clear_m} exceeds "
                f"{MAX_RELEASE_CLEAR_M} m (the kernel's world margin plus one cell, with "
                "headroom): it would keep a released record and a region payload's support "
                "witness far past where the kernel needs them."
            )
        self._base_link = _release_base_link(description, hal_mode=hal_mode)
        # A mobile base's planar dofs, read from the joint states (``_base_dofs``).
        self._base_joints = tuple(description.base_joints or ())
        self._base_prismatic = base_prismatic(description)
        # The base dofs at the grasp leg's last base-motion trip (or first sample): every
        # region measured since was measured within ``BASE_STILL_*`` of it (``_check_base_motion``).
        self._motion_ref: tuple[float, ...] | None = None
        self._motion_ref_set = False
        links = set().union(*_tree_links(description))
        unknown = sorted(set(self._config.tf_frames) - links)
        if unknown:
            raise ROSConfigError(
                f"vision attachment: tf_frames names {unknown}, which are not links of "
                f"{description.name!r}."
            )

        # (raster, stamp ns, header.frame_id) of the newest depth frame.
        self._depth: _DepthEntry | None = None
        # (lattice, source_stamp ns, monotonic receive time) of the newest
        # ``/openral/world_voxels`` grid: ONE subscription and decode shared by both
        # producer legs; its occupied centres are computed lazily, once, on first use.
        self._grid: tuple[VoxelLattice, int, float] | None = None
        self._voxel_sub: Any = None
        self._depth_sub: Any = None
        self._camera_info: Any = None
        # (capture stamp ns, frame, points) of the self-filter's last few output clouds.
        self._kept_clouds: deque[tuple[int, str, Any]] = deque(maxlen=8)
        self._kept_cloud_sub: Any = None
        self._grasp_event_pub: Any = None
        self._applied_jaw_pub: Any = None
        # Issue #353: ``KIND_GRASP_OUTCOME`` on /openral/failure/hal (a FailureBusPublisher).
        self._failure_bus: Any = None
        # #418 tracking / on: the tracker's /openral/attachment_state, read only for the ack
        # barrier (the newest revision seen, None before the first).
        self._tracker_state_sub: Any = None
        self._tracker_revision: int | None = None
        self._camera_info_sub: Any = None
        self._logged_depth_frame = False
        self._client: Any = None
        self._attachment_pub: Any = None
        self._tf_buffer: Any = None
        self._tf_listener: Any = None
        self._heartbeat_timer: Any = None
        self._heartbeat_open: bool | None = None
        self._evidence = _JawEvidence(
            trigger_config,
            timeout_s=self._config.evidence_timeout_s,
            spans_gaps=self._config.evidence_run_spans_gaps,
        )
        self._joint_order = [joint.name for joint in description.joints]
        self._warned_row_shape = False
        self._warned_slot = False
        self._revision = 0
        # (object_id, stamp_ns, attach_link) of the last set published at a new revision.
        self._published_keys: frozenset[tuple[str, int, str]] = frozenset()
        # Monotonic time of the last region-payload support-witness check (throttle).
        self._support_checked_s = 0.0
        # The one lock serializing the bridge and its producer legs (module docstring,
        # "Threading"); taken before any tracker lock, never after.
        self._lock = threading.RLock()
        # Latest joint positions by name: the jaws' angles for the release test.
        self._positions: dict[str, float] = {}
        self._grasp_target: GraspTargetLeg | None = (
            GraspTargetLeg(
                node,
                self,
                self._config,
                support_search_below_m=self._config.grasp_target_support_search_below_m,
                support_probe_margin_m=self._config.grasp_target_support_probe_margin_m,
                occluder_margin_m=self._config.grasp_target_occluder_margin_m,
                approach_m=self._config.grasp_target_approach_m,
                premeasure=self._config.grasp_target_premeasure,
            )
            if self._config.grasp_target_enabled and self._config.publish_attachment_state
            else None
        )
        self._place_target: PlaceTargetLeg | None = (
            PlaceTargetLeg(node, self, self._config)
            if self._config.place_target_enabled and self._config.publish_attachment_state
            else None
        )

    # ── wiring ───────────────────────────────────────────────────────────────

    def setup(self) -> None:
        """Create the depth subscription, TF listener, service client, publisher.

        With ``publish_attachment_state`` off (#418 ``tracking`` / ``on``) only the
        ``/openral/grasp_events`` publisher and the ``/openral/failure/hal`` grasp-outcome
        publisher (issue #353), which are always created.
        """
        import tf2_ros
        from openral_msgs.msg import AttachmentState
        from openral_msgs.msg import GraspEvent as GraspEventMsg
        from openral_msgs.srv import SegmentInView
        from openral_observability.failure_bus import (
            DEFAULT_RATE_LIMIT_HZ,
            FailureBusPublisher,
            FailureSource,
        )
        from rclpy.qos import (
            QoSDurabilityPolicy,
            QoSHistoryPolicy,
            QoSProfile,
            QoSReliabilityPolicy,
        )
        from sensor_msgs.msg import CameraInfo, Image
        from sensor_msgs.msg import JointState as RosJointState

        # An event stream (issue #418): safety/e-stop class, nothing latched.
        self._grasp_event_pub = self._node.create_publisher(
            GraspEventMsg,
            _GRASP_EVENTS_TOPIC,
            QoSProfile(
                history=QoSHistoryPolicy.KEEP_LAST,
                depth=10,
                reliability=QoSReliabilityPolicy.RELIABLE,
                durability=QoSDurabilityPolicy.VOLATILE,
            ),
        )
        # The applied jaw record (#870): control class, newest wins.
        self._applied_jaw_pub = self._node.create_publisher(
            RosJointState,
            _APPLIED_JAW_TOPIC,
            QoSProfile(
                history=QoSHistoryPolicy.KEEP_LAST,
                depth=1,
                reliability=QoSReliabilityPolicy.RELIABLE,
                durability=QoSDurabilityPolicy.VOLATILE,
            ),
        )
        # Unlimited at every severity: one event per gripper close at most, and a
        # suppressed miss or recovery would leave the reasoner's reflection wrong for good.
        self._failure_bus = FailureBusPublisher(
            self._node,
            FailureSource.HAL,
            rate_limit_hz={severity: None for severity in DEFAULT_RATE_LIMIT_HZ},
        )
        self._failure_bus.create_publisher()
        self._failure_bus.start()
        if not self._config.publish_attachment_state:
            # The ack barrier still holds an ATTACH until the tracker's next revision (its
            # binding of this hold) is on the latched topic the kernel reads.
            self._tracker_state_sub = self._node.create_subscription(
                AttachmentState,
                "/openral/attachment_state",
                self._on_tracker_attachment_state,
                QoSProfile(
                    reliability=QoSReliabilityPolicy.RELIABLE,
                    durability=QoSDurabilityPolicy.TRANSIENT_LOCAL,
                    depth=1,
                ),
            )
            self._node.get_logger().info(
                f"vision attachment bridge: grasp trigger only for {list(self.gripper_joint_names)}"
                f" -> {_GRASP_EVENTS_TOPIC} (the #418 object tracker owns "
                "/openral/attachment_state and segments on its own; an ATTACH holds the "
                f"action ack until its next revision, at most {self._config.deadline_s:.3f}s)"
            )
            return
        self._tf_buffer = tf2_ros.Buffer()
        self._tf_listener = tf2_ros.TransformListener(self._tf_buffer, self._node)

        depth_qos = QoSProfile(
            history=QoSHistoryPolicy.KEEP_LAST,
            depth=1,
            reliability=QoSReliabilityPolicy.BEST_EFFORT,
            durability=QoSDurabilityPolicy.VOLATILE,
        )
        self._depth_sub = self._node.create_subscription(
            Image, self._depth_topic(), self._on_depth, depth_qos
        )
        self._camera_info_sub = self._node.create_subscription(
            CameraInfo, self._camera_info_topic(), self._on_camera_info, depth_qos
        )
        if self._config.self_filtered_cloud_topic:
            from sensor_msgs.msg import PointCloud2

            self._kept_cloud_sub = self._node.create_subscription(
                PointCloud2, self._config.self_filtered_cloud_topic, self._on_kept_cloud, depth_qos
            )
        # Same class the simulator bridge publishes on: the kernel's authoritative
        # attachment snapshot is latched description-class data.
        state_qos = QoSProfile(
            reliability=QoSReliabilityPolicy.RELIABLE,
            durability=QoSDurabilityPolicy.TRANSIENT_LOCAL,
            depth=1,
        )
        self._attachment_pub = self._node.create_publisher(
            AttachmentState, "/openral/attachment_state", state_qos
        )
        self._client = self._node.create_client(SegmentInView, self._config.service_name)
        # The bridge is rebuilt on every HAL activate, and the aggregator rejects
        # a revision that moves backwards, so a counter restarting at 0 would
        # wedge the second activation. Seed from the node clock instead: host
        # wall time on a real cell, monotonic within a launch under sim time;
        # +1 per event after that. Nothing persists the last revision across
        # processes — the upgrade path, if wall time ever proves unfit, is to
        # read the latched topic's last revision before the first publish.
        self._revision = int(self._node.get_clock().now().nanoseconds)
        self._heartbeat_timer = self._node.create_timer(_HEARTBEAT_PERIOD_S, self._heartbeat)
        if self._grasp_target is not None or self._place_target is not None:
            from openral_msgs.msg import OccupancyVoxels

            voxel_qos = QoSProfile(  # the safety kernel's own profile for this topic
                history=QoSHistoryPolicy.KEEP_LAST,
                depth=1,
                reliability=QoSReliabilityPolicy.RELIABLE,
                durability=QoSDurabilityPolicy.VOLATILE,
            )
            self._voxel_sub = self._node.create_subscription(
                OccupancyVoxels, "/openral/world_voxels", self._on_voxels, voxel_qos
            )
        if self._grasp_target is not None:
            self._grasp_target.setup()
        if self._place_target is not None:
            self._place_target.setup()
        for leg in self._legs:
            self._node.get_logger().info(
                f"vision attachment bridge: gripper={leg.joint_name!r} camera={self._camera!r} "
                f"depth={self._depth_topic()!r} camera_info={self._camera_info_topic()!r} "
                f"service={self._config.service_name!r} "
                f"self_filtered_cloud={self._config.self_filtered_cloud_topic or 'none'!r} "
                f"attach_link={leg.producer.attach_link!r} "
                f"tcp={leg.tcp_frame or leg.tcp_in_link!r} "
                f"deadline={self._config.deadline_s:.3f}s "
                f"stall_thresholds(closed,rest,gap,settle,band)={leg.trigger.thresholds}"
            )

    @_locked
    def teardown(self) -> None:
        """Destroy every ROS entity; idempotent, and never leaves the barrier shut."""
        for leg in self._legs:
            self._supersede(leg)
        if self._grasp_target is not None:
            self._grasp_target.teardown()
        if self._place_target is not None:
            self._place_target.teardown()
        if self._heartbeat_timer is not None:
            self._heartbeat_timer.cancel()
            self._node.destroy_timer(self._heartbeat_timer)
            self._heartbeat_timer = None
        for sub in (
            self._depth_sub,
            self._voxel_sub,
            self._camera_info_sub,
            self._kept_cloud_sub,
            self._tracker_state_sub,
        ):
            if sub is not None:
                self._node.destroy_subscription(sub)
        self._depth_sub = self._voxel_sub = self._camera_info_sub = None
        self._kept_cloud_sub = self._tracker_state_sub = None
        if self._grasp_event_pub is not None:
            self._node.destroy_publisher(self._grasp_event_pub)
            self._grasp_event_pub = None
        if self._applied_jaw_pub is not None:
            self._node.destroy_publisher(self._applied_jaw_pub)
            self._applied_jaw_pub = None
        if self._failure_bus is not None:
            self._failure_bus.destroy()
            self._failure_bus = None
        self._kept_clouds.clear()
        if self._attachment_pub is not None:
            self._node.destroy_publisher(self._attachment_pub)
            self._attachment_pub = None
        self._client = None
        self._tf_listener = None
        self._tf_buffer = None
        # A bridge torn down mid-flight must not leave the node deferring an
        # acknowledgement forever. Clearing the flag is not enough now that the
        # node re-checks every barrier holder before releasing: a swallowed
        # notify is only safe because each holder re-issues one when it settles,
        # so the holder that goes away has to issue its last one here.
        for leg in self._legs:
            if leg.pending:
                self._release_barrier(leg)

    # ── barrier ──────────────────────────────────────────────────────────────

    @_locked
    def attachment_action_ack_ready(self) -> bool:
        """Whether attached-payload perception has settled for this tick.

        The same shape ``SimSensorBridge``
        exposes, so the node's deferred-ack path treats both identically.
        """
        return not any(leg.pending for leg in self._legs)

    def _hold_for_tracker(self, leg: _GripperLeg, event: GraspEvent) -> None:
        """#418 ``tracking`` / ``on``: hold an ATTACH's ack until the tracker's next revision.

        The tracker binds the hold from the grasp event and publishes the bound payload on
        ``/openral/attachment_state`` under a new revision; acking the tick before that
        revision is on the topic would let motion resume with the kernel still checking the
        pre-grasp set. Bounded exactly as a segmentation is: past ``deadline_s`` the barrier
        releases with a warning (the kernel keeps whatever the tracker published). A DETACH
        or a newer event supersedes the wait.
        """
        self._supersede(leg)  # the generation the deadline below carries
        if event is not GraspEvent.ATTACH:
            if leg.pending:
                self._release_barrier(leg)
            return
        leg.pending = True
        leg.tracker_baseline = self._tracker_revision
        generation = leg.generation
        leg.deadline_timer = self._node.create_timer(
            self._config.deadline_s, lambda: self._on_tracker_deadline(leg, generation)
        )
        self._node.get_logger().info(
            f"grasp trigger {leg.joint_name}: ATTACH — holding the action ack for the "
            f"tracker's attachment revision (newer than {leg.tracker_baseline})"
        )

    @_locked
    def _on_tracker_deadline(self, leg: _GripperLeg, generation: int) -> None:
        """Release a tracker wait that overran ``deadline_s``, visibly."""
        if generation != leg.generation or not leg.pending:
            return
        self._cancel_deadline(leg)
        self._node.get_logger().warning(
            f"grasp trigger {leg.joint_name}: no tracker attachment revision newer than "
            f"{leg.tracker_baseline} within {self._config.deadline_s:.3f}s; releasing the "
            "action ack on the set the kernel already has"
        )
        self._release_barrier(leg)

    @_locked
    def _on_tracker_attachment_state(self, msg: Any) -> None:
        """Note the tracker's revision; release every ATTACH waiting for a newer one."""
        revision = int(msg.revision)
        self._tracker_revision = revision
        for leg in self._legs:
            if leg.pending and (leg.tracker_baseline is None or revision > leg.tracker_baseline):
                self._cancel_deadline(leg)
                self._release_barrier(leg)

    def tf_frame(self, link: str) -> str:
        """The tf2 frame a manifest link is looked up as (``tf_frames``, else itself).

        Args:
            link: A manifest link name.

        Returns:
            The tf2 frame name.
        """
        return self._config.tf_frames.get(link, link)

    @property
    def gripper_joint_names(self) -> tuple[str, ...]:
        """The gripper joints this bridge watches, one leg each, in manifest order."""
        return tuple(leg.joint_name for leg in self._legs)

    # ── trigger ──────────────────────────────────────────────────────────────

    @_locked
    def observe_joint_state(self, state: JointState) -> None:
        """Fold one HAL read into every leg's grasp trigger and act on transitions.

        Also the heartbeat's liveness evidence: a sample counts only when every
        leg read a finite jaw position from it.

        Args:
            state: The tick's joint state, straight from the HAL.
        """
        self._positions.update(zip(state.name, (float(q) for q in state.position), strict=False))
        # First: what base motion made wrong is dropped before this sample's grasp transitions
        # can consume it (an ATTACH would hand a displaced region over).
        self._check_base_motion()
        complete = True
        for leg in self._legs:
            missing_before = leg.trigger.missing_position_ticks
            held_at = leg.trigger.hold_position  # a DETACH clears it; the event reports it
            event = leg.trigger.update(state)
            self._note_let_go(leg, event)
            if self._node is not None:
                self._log_close(leg, event)
                self._note_close_region(leg)
            if (
                leg.trigger.last_command is None
                and not leg.announced_uncommanded
                and self._node is not None
            ):
                # Visible, once: a leg whose jaw is never commanded can never ATTACH.
                leg.announced_uncommanded = True
                self._node.get_logger().info(
                    f"grasp trigger {leg.joint_name}: no commanded target yet — it cannot "
                    "ATTACH until an applied action commands this joint"
                )
            complete = complete and leg.trigger.missing_position_ticks == missing_before
            if event is None:
                continue
            self._publish_grasp_event(leg, event, int(state.stamp_ns), held_at)
            if not self._config.publish_attachment_state:
                # #418 tracking/on: the tracker binds from the event; the ack waits for it.
                self._hold_for_tracker(leg, event)
                continue
            if self._supersede(leg):
                self._node.get_logger().warning(
                    f"grasp trigger {leg.joint_name}: {event.value.upper()} superseded the "
                    "segmentation still in flight; its reply will be dropped"
                )
            if event is GraspEvent.DETACH:
                held = leg.attachment
                self._open_release(leg, stamp_ns=int(state.stamp_ns))
                leg.attachment = None
                leg.regrasp_hold = None
                # The grasp leg hears of it first, so the envelope of the DETACH snapshot
                # below no longer carries the released region.
                if self._grasp_target is not None and held is not None:
                    # The pick-complete path: the frozen record (None without tf2).
                    record = leg.release.record if leg.release is not None else None
                    self._grasp_target.on_detach(leg.jaw_link, record)
                elif self._grasp_target is not None:
                    # Nothing latched (a regrasp superseded before its reply): the hand
                    # may still be handed over, and nothing else would complete its pick.
                    self._grasp_target.on_hand_settled(leg.jaw_link)
                self._publish_attachment()
                if leg.pending:
                    self._release_barrier(leg)
                continue
            if leg.release is not None:
                self._close_release(leg, "attach")
            self._node.get_logger().info(
                f"grasp trigger {leg.joint_name}: {event.value.upper()} — holding the action "
                "ack for segmentation"
            )
            self._begin_segmentation(leg, event, stamp_ns=int(state.stamp_ns))
        self._evidence.observe(
            complete=complete, stamp_ns=int(state.stamp_ns), now_s=time.monotonic()
        )
        self._retire_lifted_supports()
        if self._place_target is not None:
            self._place_target.on_joint_state()

    def _publish_grasp_event(
        self, leg: _GripperLeg, event: GraspEvent, stamp_ns: int, held_at: float | None
    ) -> None:
        """Publish what the trigger computed on ``/openral/grasp_events`` (issue #418).

        Args:
            leg: The leg whose trigger fired.
            event: The confirmed transition.
            stamp_ns: Source-clock stamp of the joint-state sample that confirmed it.
            held_at: The trigger's hold before this sample (what a DETACH released).
        """
        if self._grasp_event_pub is None:
            return
        from openral_msgs.msg import GraspEvent as GraspEventMsg

        msg = GraspEventMsg()
        msg.kind = {
            GraspEvent.ATTACH: GraspEventMsg.KIND_ATTACH,
            GraspEvent.REGRASP: GraspEventMsg.KIND_REGRASP,
            GraspEvent.DETACH: GraspEventMsg.KIND_DETACH,
        }[event]
        msg.gripper_joint = leg.joint_name
        msg.hand_link = leg.producer.attach_link
        measured = self._positions.get(leg.joint_name)
        command = leg.trigger.last_command
        hold = held_at if event is GraspEvent.DETACH else leg.trigger.hold_position
        msg.jaw_measured = math.nan if measured is None else float(measured)
        msg.jaw_commanded = math.nan if command is None else float(command)
        msg.hold_position = math.nan if hold is None else float(hold)
        msg.stamp.sec, msg.stamp.nanosec = divmod(stamp_ns, 1_000_000_000)
        self._grasp_event_pub.publish(msg)

    def _padding_clip_point(
        self,
        leg: _GripperLeg,
        link: str,
        region: PlaceRegion,
        t_link_from_region: NDArray[np.float64],
    ) -> tuple[float, float, float] | None:
        """The tool point to clip the region payload at, or ``None`` to keep it whole.

        Only the margin padding may be clipped: the point on the approach at the tool
        point, or at the measured (unpadded) region's back face when that reaches further
        back, so ``region_attachment`` removes padding and never measured geometry.
        """
        tcp = self._tcp_in(leg, link)
        if tcp is None:
            return None
        point = np.asarray(tcp, dtype=np.float64)
        norm = float(np.linalg.norm(point))
        if norm <= 0.0:
            return None
        u = point / norm
        # The palm plane (the jaw joint's origin), not the tool point: an SO-101's tool
        # point is the jaw centre, with half the held object behind it.
        reach = palm_plane_m(point, leg.producer.palm_in_link)
        pose = t_link_from_region @ homogeneous_from_quat_xyz(
            region.pose.xyz, region.pose.quat_xyzw
        )
        half = np.asarray(region.half_extents, dtype=np.float64)
        # The measured region's back face along the approach: clip there when it reaches
        # behind the tool point (p13_mix02: a few mm), so only the padding goes.
        back = float(pose[:3, 3] @ u) - float(np.abs(pose[:3, :3].T @ u) @ half)
        plane = min(reach, back)
        if plane <= 0.0:
            return None
        clip = u * plane
        return (float(clip[0]), float(clip[1]), float(clip[2]))

    def _note_close_region(self, leg: _GripperLeg) -> None:
        """Record where the live grasp-target region sits in the attach link, while closing.

        Only during a close (``close_baseline`` set) with nothing attached, and only on a
        tick the jaw has STALLED (its position moved less than ``_STALL_RAD`` per tick for
        ``_STALL_TICKS`` ticks: the fingers are on an object): stalled at the region
        (``jaw_at``, the ATTACH check's own test) records it, stalled anywhere else
        clears it — a jaw that passed over the declared object and closed on its
        neighbour must not take the declared region (#349 r21_mix07: the payload was
        the declared region while the fingers held a neighbour, offset toward the
        torso). Once taken it is kept until the close ends (the jaw opens, or the ATTACH
        tick that reads it, p7_mix02): the lift it bridges moves the stalled jaw off the
        region, which must not clear it. It is keyed on the region's box, not its stamp —
        the map re-stamps a frozen region every grid without moving it. Read by
        ``_region_payload`` when the jaw has left the region by the ATTACH (#349: lifted
        5-8 cm first).
        """
        if leg.close_baseline is None:
            leg.close_region = None
            leg.close_jaw_q = None
            leg.close_still_ticks = 0
            return
        # Attached, or already taken: stop recording but KEEP the record — the lift it
        # bridges moves the jaw off the region, and this tick's ATTACH reads it.
        if (
            leg.trigger.attached
            or leg.close_region is not None
            or self._grasp_target is None
            or self._node is None
        ):
            return
        q = self._positions.get(leg.joint_name)
        previous, leg.close_jaw_q = leg.close_jaw_q, q
        if q is None or previous is None or abs(q - previous) >= _STALL_RAD:
            leg.close_still_ticks = 0
            return  # still closing (or no reading): the jaw is not on anything yet
        # Isaac republishes identical joint states between physics steps: one still
        # tick is not a stall, _STALL_TICKS in a row is.
        leg.close_still_ticks += 1
        if leg.close_still_ticks < _STALL_TICKS:
            return
        declaration = self._grasp_target.tracker.envelope(
            now_ns=int(self._node.get_clock().now().nanoseconds)
        )
        region = declaration.region if declaration is not None else None
        if declaration is None or region is None or leg.jaw_link not in declaration.contact_links:
            return
        at, _ = self.jaw_at(
            leg.jaw_link, region, reach_m=self._config.grasp_target_occluder_margin_m
        )
        if not at:
            leg.close_region = None  # stalled on something else
            return
        t_link_from_region = self._lookup(self.tf_frame(leg.producer.attach_link), region.frame_id)
        if t_link_from_region is not None:
            leg.close_region = (_box_key(declaration.target_id, region), t_link_from_region)

    def _log_close(self, leg: _GripperLeg, event: GraspEvent | None) -> None:
        """Log the trigger's counters once per close: as it starts, and at ATTACH or give-up.

        A close starts when the command enters ``stall_gap`` of closed with nothing held,
        and ends when the command leaves that band; its summary is logged at the ATTACH, or
        when it ends without one. Logging only — no threshold or decision reads this.
        """
        trigger = leg.trigger
        if leg.close_baseline is None:
            if not trigger.closing or trigger.attached:
                return
            leg.close_baseline = (trigger.gap_resets, trigger.repeated_samples)
            leg.close_reported = False
            self._node.get_logger().info(
                f"grasp trigger {leg.joint_name}: close commanded (target in joint units "
                f"{trigger.last_command:.4f}, thresholds(closed,rest,gap,settle,band)="
                f"{trigger.thresholds}) — watching for a stall"
            )
        if not leg.close_reported and (event is GraspEvent.ATTACH or not trigger.closing):
            leg.close_reported = True
            gaps, repeats = leg.close_baseline
            short, spread = trigger.last_short_of_command, trigger.last_settle_spread
            self._node.get_logger().info(
                f"grasp trigger {leg.joint_name}: "
                f"{'ATTACH' if event is GraspEvent.ATTACH else 'no ATTACH before the close ended'}"
                f" — this close: {trigger.gap_resets - gaps} gap resets, "
                f"{trigger.repeated_samples - repeats} repeated samples, last short_of_command="
                f"{'n/a' if short is None else f'{short:.4f}'}, settle spread="
                f"{'n/a' if spread is None else f'{spread:.4f}'}"
            )
            self._report_outcome(leg, attached=event is GraspEvent.ATTACH)
        if not trigger.closing:
            leg.close_baseline = None

    def _report_outcome(self, leg: _GripperLeg, *, attached: bool) -> None:
        """Publish ``KIND_GRASP_OUTCOME`` for a close that just ended (issue #353).

        A close that ended without an ATTACH is a ``miss``: ``SEVERITY_FAIL`` when the live
        grasp declaration names this hand's jaw link (dispatch said a grasp is under way,
        so the reasoner should replan now), ``SEVERITY_WARN`` otherwise (an undeclared
        close — a policy may close an empty hand for its own reasons — is buffered for the
        reasoner without waking it). A hand's run of misses is per target: a miss on a
        different target (or an undeclared one after a declared one) starts a new run.

        An ATTACH ends the runs it resolves, each published once as an ``attach`` at
        ``SEVERITY_INFO`` so the reasoner can drop that hand's reflection: this hand's
        own run, and any other hand's run on the same declared target (the operator's
        "try the other hand" succeeded). A first-try ATTACH that ends no run publishes
        nothing. Called from ``_log_close`` under the bridge lock. Evidence only: nothing
        here retries, re-opens or plans.

        Args:
            leg: The leg whose close ended.
            attached: Whether it ended in an ATTACH.
        """
        from openral_observability.failure_bus import (
            SEVERITY_FAIL,
            SEVERITY_INFO,
            SEVERITY_WARN,
        )

        declaration = None
        if self._grasp_target is not None:
            live = self._grasp_target.tracker.envelope(
                now_ns=int(self._node.get_clock().now().nanoseconds)
            )
            if live is not None and leg.jaw_link in live.contact_links:
                declaration = live
        target = declaration.target_id if declaration is not None else ""
        if not attached:
            if leg.misses and leg.miss_target != target:
                leg.misses = 0  # a different target starts a new run
            leg.misses += 1
            leg.miss_target = target
            severity = SEVERITY_FAIL if declaration is not None else SEVERITY_WARN
            self._publish_outcome(leg, "miss", leg.misses, severity, declaration)
            return
        ended = [leg] if leg.misses else []
        if target:
            ended += [
                other
                for other in self._legs
                if other is not leg and other.misses and other.miss_target == target
            ]
        for done in ended:
            misses, done.misses, done.miss_target = done.misses, 0, ""
            self._publish_outcome(done, "attach", misses, SEVERITY_INFO, declaration)

    def _publish_outcome(
        self,
        leg: _GripperLeg,
        outcome: Literal["miss", "attach"],
        misses: int,
        severity: int,
        declaration: GraspDeclaration | None,
    ) -> None:
        """Publish and log one ``KIND_GRASP_OUTCOME`` for ``leg`` (``_report_outcome``)."""
        from openral_core import GraspOutcomeEvidence
        from openral_observability.failure_bus import KIND_GRASP_OUTCOME

        trigger = leg.trigger
        evidence = GraspOutcomeEvidence(
            outcome=outcome,
            gripper_joint=leg.joint_name,
            jaw_link=leg.jaw_link,
            hand_link=leg.producer.attach_link,
            consecutive_misses=misses,
            target_id=declaration.target_id if declaration is not None else "",
            region_armed=declaration is not None and declaration.region is not None,
            short_of_command=trigger.last_short_of_command,
            settle_spread=trigger.last_settle_spread,
        )
        published = self._failure_bus is not None and self._failure_bus.publish(
            kind=KIND_GRASP_OUTCOME,
            severity=severity,
            evidence=evidence,
            rskill_id=declaration.rskill_id if declaration is not None else "",
            trace_id=(declaration.trace_id or None) if declaration is not None else None,
        )
        self._node.get_logger().info(
            f"grasp trigger {leg.joint_name}: grasp outcome {outcome} "
            f"(consecutive misses {misses}, target {evidence.target_id or 'undeclared'!r}, "
            f"severity {severity}) {'published' if published else 'NOT published'} on "
            "/openral/failure/hal"
        )

    @_locked
    def observe_command(self, action: Action) -> None:
        """Fold the command the HAL applied into every leg's trigger.

        The commanded target is the chunk's **last** row — what the ros2_control
        transport hands the trajectory controller as the goal. Pass what the HAL
        *applied*: for an ADR-0102 slot group, the HAL's composed full-dof action
        (``last_applied_action``) once it committed the tick — never the individual
        slots, which this bridge does not stage (a slot, ``tick_group_size > 1``, is
        ignored and logged once). A sim group that does not compose (a base-twist slot)
        hands over only its gripper targets as a compact row
        (``sim_attached.gripper_targets_action``), read positionally like any compact row.

        A ``JOINT_POSITION`` action: a full-dof row is padded and read at each owned
        joint's manifest index (every joint when it names none); a row as long as its
        ``joint_names`` is compact and read positionally; any other length is logged
        once and ignored (``_row_targets``). Any other action leaves every leg's last
        command as it is.

        Args:
            action: The command the HAL just applied (safety-approved).
        """
        if int(action.tick_group_size) > 1:
            if not self._warned_slot and self._node is not None:
                self._warned_slot = True
                self._node.get_logger().warning(
                    "grasp trigger: observe_command was handed a slot of a group, not the "
                    "HAL's applied command; not folded in (logged once)"
                )
            return
        if action.control_mode is not ControlMode.JOINT_POSITION or not action.joint_targets:
            return
        targets = self._row_targets(action.joint_targets[-1], action.joint_names)
        if targets is None:
            return
        jaws: dict[str, float] = {}
        for leg in self._legs:
            target = targets.get(leg.joint_name)
            if target is not None:
                leg.trigger.command(target)
                jaws[leg.joint_name] = target
        if jaws and self._applied_jaw_pub is not None:
            msg = self._applied_jaw_pub.msg_type()
            msg.name, msg.position = list(jaws), list(jaws.values())
            self._applied_jaw_pub.publish(msg)

    @_locked
    def clear_command(self) -> None:
        """Forget every leg's commanded target: the HAL applied a command nobody can read.

        Called by the HAL node when a committed slot group's command is unknown
        (``PositionStallTrigger.clear_command``): no leg may measure "short of the
        command" against an older one until the next readable command arrives.
        """
        for leg in self._legs:
            leg.trigger.clear_command()

    def _row_targets(
        self, row: Sequence[float], names: Sequence[str] | None
    ) -> dict[str, float] | None:
        """An ungrouped JOINT_POSITION row by joint name; ``None`` when unplaceable.

        A full-dof row is padded (ADR-0102): each owned joint is read at its manifest
        index, as the HAL's slot composition reads it — also when ``joint_names`` lists every
        joint, the padded reading being the contract. A row as long as ``joint_names``
        is compact: ``joint_names[i]`` owns ``row[i]``. Any other length says nothing
        placeable and is logged (once).
        """
        targets = joint_row_targets(row, names, self._joint_order)
        if targets is not None:
            return targets
        if not self._warned_row_shape and self._node is not None:
            self._warned_row_shape = True
            self._node.get_logger().warning(
                f"grasp trigger: ROSConfigError: a JOINT_POSITION row of {len(row)} values is "
                f"neither full dof ({len(self._joint_order)}) nor as long as its joint_names "
                f"({len(names or [])}); not folded in as a jaw command (logged once)"
            )
        return None

    @property
    @_locked
    def missing_position_ticks(self) -> int:
        """Ticks whose gripper carried no finite position, summed over every leg.

        A driver-health signal.
        """
        return sum(leg.trigger.missing_position_ticks for leg in self._legs)

    # ── segmentation round trip ──────────────────────────────────────────────

    def _supersede(self, leg: _GripperLeg) -> bool:
        """Invalidate the leg's in-flight request, if any; whether there was one.

        Advances the generation, cancels and destroys the deadline timer, and drops
        the future *before* cancelling it — ``rclpy.Future.cancel`` runs the done
        callback synchronously, and the generation check is what discards it. The
        barrier (``pending``) is left to the caller: the next request keeps it, a
        DETACH releases it.
        """
        leg.generation += 1
        self._cancel_deadline(leg)
        inflight, leg.inflight = leg.inflight, None
        if inflight is None:
            return False
        inflight.cancel()
        return True

    def _begin_segmentation(self, leg: _GripperLeg, event: GraspEvent, *, stamp_ns: int) -> None:
        """Attach the latched target region, or close the barrier and ask SegmentInView.

        Only an ATTACH may take the region: on a REGRASP the jaws have re-seated the
        payload away from where the pre-grasp region measured it, so it is segmented.
        """
        held_now = leg.attachment
        leg.regrasp_hold = (
            held_now
            if event is GraspEvent.REGRASP
            and held_now is not None
            and held_now.evidence_kind is AttachmentEvidenceKind.GRASP_TARGET_REGION
            else None
        )
        taken = self._region_payload(leg, stamp_ns=stamp_ns) if event is GraspEvent.ATTACH else None
        if taken is not None:
            held, region = taken
            leg.attachment = held
            self._node.get_logger().info(
                f"vision attachment {leg.joint_name}: {held.object_id!r} from the grasp-target "
                f"region ({held.evidence_ref}); no segmentation"
            )
            if self._grasp_target is not None:
                self._grasp_target.on_attach(leg.jaw_link, held, region=region)
            self._publish_attachment()
            if leg.pending:  # a superseded request was still holding the barrier
                self._release_barrier(leg)
            return
        leg.pending = True
        # One depth frame for the whole round trip: the request is stamped with it, the
        # reply's masks are skew-checked against it and back-projected through it (as the
        # grasp-target leg does), never against whatever frame is cached when it lands.
        depth_entry = self._depth
        context = self._gather_context(leg, depth_entry)
        if isinstance(context, str):  # a typed precondition failure
            # The fallback box is posed off the tool point: the live one when tf2 has
            # it (a missing depth frame or camera transform says nothing about the
            # hand), else ``_finish`` falls back to the manifest's.
            self._finish(
                leg,
                generation=leg.generation,
                stamp_ns=stamp_ns,
                masks=[],
                scores=[],
                reason=context,
                tcp_in_link=self._tcp_in(leg, self.tf_frame(leg.producer.attach_link)),
            )
            return
        t_link_from_cam, tcp_in_link, negatives = context
        if self._client is None or not self._client.service_is_ready():
            self._finish(
                leg,
                generation=leg.generation,
                stamp_ns=stamp_ns,
                masks=[],
                scores=[],
                reason=(
                    f"ROSDispatchUnavailable: no server on {self._config.service_name!r}; "
                    "is the segmenter node active?"
                ),
                t_link_from_cam=t_link_from_cam,
                tcp_in_link=tcp_in_link,
            )
            return

        assert depth_entry is not None  # ``_gather_context`` refused a missing one
        request = build_segment_request(
            stamp_ns=depth_entry[1],
            camera=self._camera,
            t_link_from_cam=t_link_from_cam,
            tcp_in_link=tcp_in_link,
            negatives_in_link=negatives,
        )
        generation = leg.generation
        future = self._client.call_async(request)
        leg.inflight = future
        future.add_done_callback(
            lambda fut: self._on_reply(
                leg,
                fut,
                generation=generation,
                stamp_ns=stamp_ns,
                t_link_from_cam=t_link_from_cam,
                tcp_in_link=tcp_in_link,
                depth_entry=depth_entry,
            )
        )
        leg.deadline_timer = self._node.create_timer(
            self._config.deadline_s,
            lambda: self._on_deadline(
                leg,
                generation=generation,
                stamp_ns=stamp_ns,
                t_link_from_cam=t_link_from_cam,
                tcp_in_link=tcp_in_link,
            ),
        )

    def _on_reply(
        self,
        leg: _GripperLeg,
        future: Any,
        *,
        generation: int,
        stamp_ns: int,
        t_link_from_cam: NDArray[np.float64],
        tcp_in_link: tuple[float, float, float],
        depth_entry: _DepthEntry,
    ) -> None:
        """Resolve the attachment from a SegmentInView reply (or its exception).

        The in-flight check and hand-off run under the lock; decoding and the fit run
        outside it, and ``_finish`` commits only while ``generation`` is still the leg's.
        ``depth_entry`` is the frame the request was stamped with: the masks are checked
        against it and back-projected through it.
        """
        with self._lock:
            if generation != leg.generation or future is not leg.inflight:
                return  # resolved by the deadline, or superseded by a newer grasp event
            self._cancel_deadline(leg)
            leg.inflight = None
        try:
            response = future.result()
        except Exception as exc:  # a service exception must degrade, not propagate
            self._finish(
                leg,
                generation=generation,
                stamp_ns=stamp_ns,
                masks=[],
                scores=[],
                reason=f"ROSDispatchUnavailable: SegmentInView raised {type(exc).__name__}: {exc}",
                t_link_from_cam=t_link_from_cam,
                tcp_in_link=tcp_in_link,
            )
            return
        if response is None:
            # A cancelled future resolves to None without raising. Belt and
            # braces behind the in-flight guard above: an AttributeError escaping
            # here would be swallowed by rclpy's callback wrapper and leave the
            # barrier held with no explanation anywhere.
            self._finish(
                leg,
                generation=generation,
                stamp_ns=stamp_ns,
                masks=[],
                scores=[],
                reason="ROSDispatchUnavailable: SegmentInView future resolved with no response",
                t_link_from_cam=t_link_from_cam,
                tcp_in_link=tcp_in_link,
            )
            return
        try:
            outcome = resolve_segment_outcome(
                timed_out=False,
                ok=bool(response.ok),
                failure_reason=str(response.failure_reason),
                mask_count=len(response.masks),
            )
            reason = outcome.reason
            use_masks = outcome.use_masks
            if use_masks:
                # Against the frame the request named, which _finish back-projects through.
                skew = mask_depth_skew_reason(
                    mask_stamps_ns(response.masks),
                    depth_entry[1],
                    max_skew_s=self._config.mask_depth_max_skew_s,
                )
                if skew:
                    use_masks, reason = False, skew
            masks = (
                [
                    decode_mono8_mask(bytes(image.data), height=image.height, width=image.width)
                    for image in response.masks
                ]
                if use_masks
                else []
            )
            scores = [float(s) for s in response.mask_scores_advisory] if use_masks else []
        except (ROSConfigError, ValueError, TypeError, AttributeError) as exc:
            # A malformed reply (mask bytes vs shape, a non-numeric score, a missing
            # field) is a perception failure, not a crash: escaping here would kill the
            # executor's spin with the barrier shut. Resolve as the deadline path does.
            masks, scores = [], []
            reason = (
                f"ROSPerceptionStale: malformed SegmentInView reply ({type(exc).__name__}: {exc})"
            )
        self._finish(
            leg,
            generation=generation,
            stamp_ns=stamp_ns,
            masks=masks,
            scores=scores,
            reason=reason,
            t_link_from_cam=t_link_from_cam,
            tcp_in_link=tcp_in_link,
            depth_entry=depth_entry,
        )

    @_locked
    def _on_deadline(
        self,
        leg: _GripperLeg,
        *,
        generation: int,
        stamp_ns: int,
        t_link_from_cam: NDArray[np.float64],
        tcp_in_link: tuple[float, float, float],
    ) -> None:
        """Resolve conservatively when the segmenter overran its budget."""
        if generation != leg.generation:
            return  # superseded: ``_supersede`` already destroyed that timer
        self._cancel_deadline(leg)
        inflight = leg.inflight
        if inflight is None:
            return
        # Drop the handle BEFORE cancelling. ``rclpy.Future.cancel`` completes
        # the future, which synchronously runs the done callback we registered —
        # and that callback's "is this still the in-flight one?" guard is the
        # only thing keeping it from resolving a reply that never arrived.
        leg.inflight = None
        inflight.cancel()
        outcome = resolve_segment_outcome(timed_out=True, ok=False, failure_reason="", mask_count=0)
        self._finish(
            leg,
            generation=generation,
            stamp_ns=stamp_ns,
            masks=[],
            scores=[],
            reason=outcome.reason,
            t_link_from_cam=t_link_from_cam,
            tcp_in_link=tcp_in_link,
        )

    def _finish(
        self,
        leg: _GripperLeg,
        *,
        generation: int,
        stamp_ns: int,
        masks: Sequence[NDArray[np.bool_]],
        scores: Sequence[float],
        reason: str,
        t_link_from_cam: NDArray[np.float64] | None = None,
        tcp_in_link: tuple[float, float, float] | None = None,
        depth_entry: _DepthEntry | None = None,
    ) -> None:
        """Gate, publish, log, and release the barrier — on every path.

        ``depth_entry`` is the frame a reply's masks were asked about; ``None`` (no
        masks: a precondition failure, the deadline) takes the cached one.

        ``masks`` empty is not an error branch: the producer answers it with its
        conservative jaw-span box, so the collision checker always receives
        geometry. The fit (back-projection) needs no bridge state and runs outside the
        lock; the result is committed under it only while ``generation`` is still the
        leg's — a grasp event meanwhile superseded it, and owns the barrier now.
        """
        # No live tool point (tf2 has no TCP): pose the fallback box off the leg's
        # manifest tool point (the gripper joint's origin), and say so — on a manifest
        # whose gripper joint has no origin (the SO-101) that is the attach link origin.
        if tcp_in_link is None:
            tcp_in_link = leg.tcp_in_link
            self._node.get_logger().warning(
                f"vision attachment {leg.joint_name}: no live TCP ({leg.tcp_frame!r} in tf2); "
                f"posing the fallback box off the manifest tool point {tcp_in_link}"
            )
        if depth_entry is None:
            depth_entry = self._depth
        depth = depth_entry[0] if depth_entry is not None else np.zeros((0, 0), dtype=np.float64)
        transform = t_link_from_cam if t_link_from_cam is not None else np.eye(4, dtype=np.float64)
        intrinsics = self._no_mask_intrinsics
        if masks:
            aligned = self._align_to_depth(masks, depth)
            if isinstance(aligned, str):
                masks, scores, reason = [], [], aligned
            else:
                masks, intrinsics = aligned

        def _fit(candidates: Sequence[NDArray[np.bool_]], advisory: Sequence[float]) -> Any:
            return leg.producer.on_grasp(
                masks=candidates,
                depth_m=depth,
                intrinsics=intrinsics,
                t_link_from_cam=transform,
                tcp_in_link=tcp_in_link,
                object_id=leg.object_id,
                stamp_ns=stamp_ns,
                mask_scores_advisory=advisory,
            )

        try:
            attachment, report = _fit(masks, scores)
        except ROSConfigError as exc:
            # Shape disagreements (mask vs depth vs intrinsics) are configuration
            # bugs, not grasp outcomes. They must neither stall the tick nor
            # leave the payload invisible, so the conservative box still ships.
            reason = f"ROSConfigError: {exc}"
            self._node.get_logger().error(f"vision attachment producer rejected inputs: {exc}")
            attachment, report = _fit([], [])
        if attachment is not None and tcp_in_link is not None:
            palm = palm_plane_m(tcp_in_link, leg.producer.palm_in_link)
            tcp = np.asarray(tcp_in_link, dtype=np.float64)
            clip = tcp / float(np.linalg.norm(tcp)) * palm if palm > 0.0 else None
            attachment = clip_payload_behind_tool_point(
                attachment,
                None if clip is None else (float(clip[0]), float(clip[1]), float(clip[2])),
            )
        if reason:
            self._node.get_logger().warning(
                f"vision attachment {leg.joint_name} fell back to GRIPPER_CLOSURE: {reason}"
            )
        self._node.get_logger().info(
            f"vision attachment {leg.joint_name}: accepted={report.accepted} "
            f"rejections={list(report.rejections)} "
            f"candidate={report.candidate_index}/{report.candidate_count} "
            f"points={report.point_count} extents_m={report.extents_m} "
            f"depth_valid={report.depth_valid_fraction:.2f} "
            f"mask_score_advisory={report.mask_score_advisory:.3f} (advisory only)"
        )
        with self._lock:
            if generation != leg.generation:
                self._node.get_logger().info(
                    f"vision attachment {leg.joint_name}: a newer grasp event superseded this "
                    "fit while it ran; dropped"
                )
                return
            kept, leg.regrasp_hold = leg.regrasp_hold, None
            if kept is not None and not report.accepted:
                # A REGRASP on a region payload whose re-segmentation the producer rejected
                # (the mask took in the arm, an off-extent fit): the object is still in the
                # jaws, re-seated by at most the jaw's own travel, and the measured region
                # payload is its geometry. The generic jaw box would replace it (HZ-0115-34:
                # Isaac i63, the box overlapped link5 by 32 mm and stopped a carry).
                self._node.get_logger().warning(
                    f"vision attachment {leg.joint_name}: REGRASP segmentation rejected "
                    f"({list(report.rejections) or reason}); keeping the held "
                    f"{kept.object_id!r} region payload instead of the jaw-span box"
                )
                self._publish_attachment()
                self._release_barrier(leg)
                return
            leg.attachment = attachment
            if self._grasp_target is not None and attachment is not None:
                # Segmented: handed over only if the payload is on the armed region (it
                # may be a neighbour — ``_region_payload`` refused the region for it).
                self._grasp_target.on_attach(leg.jaw_link, attachment, region=None)
            self._publish_attachment()
            self._release_barrier(leg)

    def _release_barrier(self, leg: _GripperLeg) -> None:
        """Reopen this leg's hold, re-check its hand's pick, let the node re-check the barrier."""
        leg.pending = False
        if self._grasp_target is not None:
            self._grasp_target.on_hand_settled(leg.jaw_link)
        if callable(self._on_perception_ready):
            self._on_perception_ready()

    def _cancel_deadline(self, leg: _GripperLeg) -> None:
        """Cancel and drop a leg's one-shot deadline timer, if any."""
        if leg.deadline_timer is None:
            return
        leg.deadline_timer.cancel()
        self._node.destroy_timer(leg.deadline_timer)
        leg.deadline_timer = None

    # ── inputs ───────────────────────────────────────────────────────────────

    def _region_payload(
        self, leg: _GripperLeg, *, stamp_ns: int
    ) -> tuple[AttachedCollisionObject, PlaceRegion] | None:
        """The latched grasp-target region as this leg's payload, when it is confirmed.

        Confirmation is geometric: the declaration names this leg's jaw link and the
        jaw is at the region (``jaw_at``: its TCP or its closing midpoint within
        ``grasp_target_occluder_margin_m`` of it).
        The region is a pre-grasp measurement, so a leg takes each measured
        region once (``region_spent``, keyed by ``target_id`` — one per pick — and the
        region's box, ``_box_key``): a later ATTACH offered the same region — the object
        set down and picked up again before any re-measurement — is segmented, while a
        region measured for the goal's next pick (a fresh identity) is a new payload.
        Returns the payload
        and the region it was built from (what ``GraspTargetLeg.on_attach`` hands
        over); ``None`` — logged when a declaration was live — sends the grasp to
        ``SegmentInView`` instead.
        """
        if self._grasp_target is None:
            return None
        # The envelope, not the raw held region: it applies the freeze TTL and the
        # declaration's own expiry, so a stale region is never handed over.
        declaration = self._grasp_target.tracker.envelope(
            now_ns=int(self._node.get_clock().now().nanoseconds)
        )
        region = declaration.region if declaration is not None else None
        if declaration is None or region is None or leg.jaw_link not in declaration.contact_links:
            return None
        # The region's box and accepting generation, not its stamp: the map re-stamps a
        # frozen region every grid (the same measurement), while a re-measurement or a
        # new declaration is a new payload even when the quantised box comes out equal.
        key = (
            *_box_key(declaration.target_id, region),
            self._grasp_target.tracker.region_generation,
        )
        if leg.region_spent == key:
            self._node.get_logger().info(
                f"vision attachment {leg.joint_name}: grasp-target region for "
                f"{declaration.target_id!r} (measured at {region.stamp_ns}) already handed "
                "over; segmenting instead"
            )
            return None
        link = self.tf_frame(leg.producer.attach_link)
        t_link_from_region = self._lookup(link, region.frame_id)
        at, measure = self.jaw_at(
            leg.jaw_link, region, reach_m=self._config.grasp_target_occluder_margin_m
        )
        if (
            not at
            and leg.close_region is not None
            and leg.close_region[0] == _box_key(declaration.target_id, region)
        ):
            # Lifted before the stall settled: pose it where the jaw closed on it.
            at, t_link_from_region = True, leg.close_region[1]
            self._node.get_logger().info(
                f"vision attachment {leg.joint_name}: jaw left the region before the ATTACH "
                f"({measure}); it was at the region during the close — the payload is posed "
                "in the attach link where the jaw closed on it"
            )
        why = ""
        if t_link_from_region is None:
            why = f"no tf2 {link} <- {region.frame_id}"
        elif not at:
            why = f"jaw not at the region: {measure}"
        if why or t_link_from_region is None:
            self._node.get_logger().warning(
                f"vision attachment {leg.joint_name}: grasp-target region for "
                f"{declaration.target_id!r} not used — {why}; segmenting instead"
            )
            return None
        leg.region_spent = key
        extrinsic = self._config.place_target_extrinsic_error_m
        # The payload is the held region lowered onto the measured support top (the
        # target's own bottom layer is payload, Isaac i56/i57), bloated by the
        # grasp-target margin on the sides and the top (never down: the support stays
        # outside it; HZ-0115-32) and closed
        # over the map cells it touches (``GraspTargetLeg.kernel_region(payload=True)`` —
        # the margin capped, clamped and logged there; the tight fit when the kernel got
        # the tight fit). It IS the box the kernel latches: ``GraspTargetLeg.fill``
        # publishes this payload box as the declaration's region from the handover on, so
        # the payload origin lies in the latched region, and the target's own boundary
        # cells sit at least half a cell inside it at the kernel's attach-time snapshot —
        # embedded residue, not obstacles (Isaac i50). The producer's own checks
        # (``on_attach``, ``measured_support``) keep the held ``region``.
        closed = self._grasp_target.kernel_region(declaration.target_id, region, payload=True)
        self._node.get_logger().info(
            f"vision attachment {leg.joint_name}: region payload for "
            f"{declaration.target_id!r} bloated by "
            f"{self._config.grasp_target_margin_m:.3f} m (sides+top) and closed over the "
            f"map cells it touches: half "
            f"{tuple(round(h, 4) for h in region.half_extents)} m held -> "
            f"{tuple(round(h, 4) for h in closed.half_extents)} m attached, "
            f"bottom z {region.pose.xyz[2] - region.half_extents[2]:.4f} -> "
            f"{closed.pose.xyz[2] - closed.half_extents[2]:.4f} (onto the measured support)"
        )
        held = region_attachment(
            declaration.model_copy(update={"region": closed}),
            attach_link=leg.producer.attach_link,
            touch_links=leg.producer.touch_links,
            t_link_from_region=t_link_from_region,
            stamp_ns=stamp_ns,
            support_z=self._grasp_target.measured_support(region),
            extrinsic_error_m=extrinsic,
            tcp_in_link=self._padding_clip_point(leg, link, region, t_link_from_region),
            inner_region=region,
        )
        leg.support_anchor = None
        if held.support_contact is not None:
            grid = self._grid
            # The payload's lower face rests on the support top (``lowered_to_support``),
            # so the witness lives until the payload has RISEN clear of the kernel's world
            # margin plus one cell (``release_clear_m``, the deploy's derivation, capped at
            # ``MAX_RELEASE_CLEAR_M``): retired any sooner, the support's own cells sit
            # inside the margin (a stop on the real cell's 20 mm margin). Sideways that
            # margin buys nothing — the support is under the payload, not beside it — so a
            # slide retires it past the measurement's own uncertainty alone.
            slide = max(grid[0].resolution if grid is not None else 0.0, extrinsic)
            rise = max(slide, self._config.release_clear_m)
            # The payload frame's ATTACH pose (below: its origin), in the support's
            # frame: the region's, z up (``plane_witness``).
            # The payload origin itself (the tool-point clip may have moved it off the
            # closed box's centre), back in the region's frame at the ATTACH.
            origin = np.linalg.inv(t_link_from_region) @ np.append(
                np.asarray(held.pose_in_link.xyz, dtype=np.float64), 1.0
            )
            anchor = (float(origin[0]), float(origin[1]), float(origin[2]))
            leg.support_anchor = (closed.frame_id, anchor, rise, slide)
            leg.support_base = self._base_dofs()
            self._node.get_logger().info(
                f"vision attachment {leg.joint_name}: {held.object_id!r} carries the measured "
                f"support witness ({held.support_contact.evidence_ref}); retired once the "
                f"payload rises > {rise * 1e3:.1f} mm or slides > {slide * 1e3:.1f} mm "
                "from here"
            )
        return held, region

    def _retire_lifted_supports(self) -> None:
        """Drop a region payload's support witness once the payload left where it rested.

        The witness attests the support measured under the target before the grasp
        (``region_attachment``). The kernel kills it once no exempt occupied cell touches
        the payload (``update_support_contact_witnesses``), but that liveness reads the
        map, and the octomap bridge clears none of a region payload's cells (it clears by
        tracker identity only, ``OctomapVoxelBridge::clear_by_identity``) — the kernel's
        band rides with the payload, so the carried object's own lowest cells, seen by the
        head camera, would keep it alive through the carry. The producer retires it
        on its own geometry instead: the payload frame, in the support plane's frame (z up),
        rose more than ``max(resolution, extrinsic_error_m,
        release_clear_m)`` above its ATTACH pose (``release_clear_m`` is the kernel's world
        margin plus a cell, as the payload rests on the support top), or moved horizontally
        more than ``max(resolution, extrinsic_error_m)`` (off the patch the witness was
        measured for: the margin is no reason to keep it sideways), or tf2 cannot place it
        (the exemption dies on any doubt). Sinking keeps it — still on the same plane, the
        kernel bounds the penetration (``max_penetration_m``). For good: the payload keeps
        its identity and stamp, and the kernel re-arms only a new (object, support, stamp)
        key. Throttled to the place leg's witness period.
        """
        now_s = time.monotonic()
        if now_s - self._support_checked_s < _WITNESS_PERIOD_S:
            return
        self._support_checked_s = now_s
        retired = False
        for leg in self._legs:
            anchor, held = leg.support_anchor, leg.attachment
            if anchor is None:
                continue
            if held is None or held.support_contact is None:
                leg.support_anchor = None  # released, or replaced by a segmented payload
                continue
            frame, origin, rise_tol, slide_tol = anchor
            t_frame_link = self._lookup(frame, self.tf_frame(held.attach_link))
            if t_frame_link is None:
                why = f"no tf2 {frame} <- {self.tf_frame(held.attach_link)}"
            else:
                pose = t_frame_link @ homogeneous_from_quat_xyz(
                    held.pose_in_link.xyz, held.pose_in_link.quat_xyzw
                )
                moved = pose[:3, 3] - np.asarray(origin)
                rise, slide = float(moved[2]), float(np.linalg.norm(moved[:2]))
                if rise <= rise_tol and slide <= slide_tol:
                    continue
                why = f"payload rose {rise * 1e3:+.1f} mm and slid {slide * 1e3:.1f} mm"
            self._retire_support(
                leg,
                held,
                f"{why} (tolerances: rise {rise_tol * 1e3:.1f} mm, slide {slide_tol * 1e3:.1f} mm)",
            )
            retired = True
        if retired and self._heartbeat_open:
            # At the current revision: no detach edge, no fresh attach-time baseline in the
            # kernel or the octomap bridge. A closed heartbeat carries it when it reopens.
            self._publish_snapshot()

    def _retire_support(self, leg: _GripperLeg, held: AttachedCollisionObject, why: str) -> None:
        """Drop ``held``'s support witness for good (the caller publishes)."""
        leg.support_anchor = leg.support_base = None
        leg.attachment = held.model_copy(update={"support_contact": None})
        self._node.get_logger().info(
            f"vision attachment {leg.joint_name}: support witness for {held.object_id!r} "
            f"retired — {why}"
        )

    def _gather_context(
        self, leg: _GripperLeg, depth_entry: _DepthEntry | None
    ) -> _PromptContext | str:
        """Collect depth, transforms and prompt geometry, or name what is missing.

        Returns the ``(t_link_from_cam, tcp_in_link, negative_points)`` tuple, or
        a typed reason string when a precondition is unmet. The caller turns
        either into an attachment; neither turns into a stall.
        """
        if depth_entry is None:
            return f"ROSPerceptionStale: no depth frame yet on {self._depth_topic()!r}"
        link = self.tf_frame(leg.producer.attach_link)
        # The optical frame is the one the depth raster says it is in — never
        # guessed from the manifest, whose frame_id may name a body frame.
        camera_frame = depth_entry[2]
        if not camera_frame:
            return "ROSPerceptionStale: depth frame has no header.frame_id"
        if not self._logged_depth_frame:
            self._logged_depth_frame = True
            manifest_frame = self._camera_frame()
            if camera_frame != manifest_frame:
                self._node.get_logger().info(
                    f"vision attachment: back-projecting in the depth header's frame "
                    f"{camera_frame!r}, not the manifest's {manifest_frame!r} for "
                    f"camera {self._camera!r}"
                )
        t_link_from_cam = self._lookup(link, camera_frame)
        if t_link_from_cam is None:
            return f"ROSPerceptionStale: no tf2 {link} <- {camera_frame}"
        tcp = self._tcp_in(leg, link)
        if tcp is None:
            return f"ROSPerceptionStale: no tf2 {link} <- {leg.tcp_frame}"
        negatives: list[tuple[float, float, float]] = []
        for frame in self._config.jaw_tip_frames:
            tip = self._lookup(link, frame)
            if tip is not None:
                negatives.append((float(tip[0, 3]), float(tip[1, 3]), float(tip[2, 3])))
        return t_link_from_cam, tcp, negatives

    def _tcp_in(self, leg: _GripperLeg, link: str) -> tuple[float, float, float] | None:
        """The leg's TCP in tf2 frame ``link`` (its attach link), or ``None`` without tf.

        ``tcp_frame`` is a manifest link (the gripper joint's child by default), so it is
        looked up through ``tf_frames`` like the attach link: the SO-101's logical
        ``moving_jaw`` is published as ``jaw``.
        """
        if not leg.tcp_frame:
            return leg.tcp_in_link
        t_link_from_tcp = self._lookup(link, self.tf_frame(leg.tcp_frame))
        if t_link_from_tcp is None:
            return None
        return (
            float(t_link_from_tcp[0, 3]),
            float(t_link_from_tcp[1, 3]),
            float(t_link_from_tcp[2, 3]),
        )

    def jaw_point(self, jaw_link: str, frame: str) -> tuple[float, float, float] | None:
        """Where the hand whose jaw link is ``jaw_link`` is, in tf2 frame ``frame``.

        The same TCP the attachment prompt uses: the leg's attach link through tf2
        (``tf_frames``-mapped) composed with its TCP — never a tf lookup of the jaw
        link itself, which may be a manifest-only link (the OpenArm's
        ``openarm_<side>_finger_pair`` is not a tf frame).

        Args:
            jaw_link: A gripper joint's child link, as ``GraspDeclaration.contact_links``
                names it.
            frame: The tf2 frame to express the point in.

        Returns:
            The point, or ``None`` for a link no leg owns or a missing transform.
        """
        leg = next((each for each in self._legs if each.jaw_link == jaw_link), None)
        if leg is None:
            return None
        link = self.tf_frame(leg.producer.attach_link)
        t_frame_from_link = self._lookup(frame, link)
        tcp = self._tcp_in(leg, link)
        if t_frame_from_link is None or tcp is None:
            return None
        x, y, z = (float(v) for v in t_frame_from_link[:3, :3] @ tcp + t_frame_from_link[:3, 3])
        return x, y, z

    def jaw_at(self, jaw_link: str, region: PlaceRegion, *, reach_m: float) -> tuple[bool, str]:
        """Whether the hand whose jaw link is ``jaw_link`` is at ``region``, and the measure.

        At it when a point that says the region is *between the fingers* lies in the
        region grown by ``reach_m`` on every face: its TCP (``jaw_point``), **or** the
        jaw's closing midpoint — the centre of ``jaw_link``'s manifest collision
        primitives (the release window's bounded boxes), posed at the jaw's last read
        angle through the attach link's tf2 pose and the gripper joint's origin. The TCP
        may sit at the finger hinge, a finger length above what the jaws close on (the
        OpenArm's does, Isaac i41); the jaw link's box centre is between the fingers. Never
        a box *overlap*: the OpenArm's finger_pair box spans the whole jaw opening, so any
        overlap accepted a neighbour up to ~7 cm beside the jaw along it. The TCP test is
        as strict as the midpoint's — the same reach, from a point the jaw's own span
        hangs below. Both are exact point-in-grown-box tests (the separating-axis gap on
        the region's own axes). An unknown jaw angle leaves the midpoint unposed — the
        TCP alone decides.

        Args:
            jaw_link: A gripper joint's child link (``GraspDeclaration.contact_links``).
            region: The held target region.
            reach_m: How far beyond the region the TCP may be.

        Returns:
            ``(at, measure)`` — ``measure`` is the log text for the decision.
        """
        leg = next((each for each in self._legs if each.jaw_link == jaw_link), None)
        if leg is None:
            return False, f"{jaw_link!r} is no gripper's jaw link"
        link = self.tf_frame(leg.producer.attach_link)
        t_region_from_link = self._lookup(region.frame_id, link)
        tcp = self._tcp_in(leg, link)
        if t_region_from_link is None or tcp is None:
            return False, f"jaw not located (no tf2 {region.frame_id} <- {link})"
        t_region = homogeneous_from_quat_xyz(region.pose.xyz, region.pose.quat_xyzw)
        target: _Box = (t_region[:3, 3], t_region[:3, :3], np.asarray(region.half_extents))
        point = t_region_from_link[:3, :3] @ np.asarray(tcp) + t_region_from_link[:3, 3]
        tcp_gap = box_gap_lower_bound_m((point, target[1], np.zeros(3)), target)
        measure = (
            f"jaw TCP at {tuple(round(float(v), 3) for v in point)} is {tcp_gap:.3f} m "
            f"outside the region (reach {reach_m} m)"
        )
        if tcp_gap <= reach_m:
            return True, measure
        # ponytail: the mean of the primitives' bounding-box centres as the closing midpoint;
        # a calibrated fingertip-midpoint frame per gripper if a jaw link's boxes ever sit
        # off its closing axis.
        boxes = _link_boxes(self._description, jaw_link)
        q = self._positions.get(leg.joint_name)
        if not boxes:
            return False, f"{measure}; {jaw_link} has no collision geometry"
        if q is None:
            return False, f"{measure}; {leg.joint_name} has no position yet to pose {jaw_link}"
        joint = next(j for j in self._description.joints if j.name == leg.joint_name)
        t_jaw = (
            t_region_from_link
            @ _xyz_rpy_matrix(joint.origin_xyz, joint.origin_rpy)
            @ _joint_motion(joint, q)
        )
        mid = np.mean([(t_jaw @ t_prim)[:3, 3] for t_prim, _ in boxes], axis=0)
        gap = box_gap_lower_bound_m((mid, target[1], np.zeros(3)), target)
        return gap <= reach_m, (
            f"{measure}; {jaw_link} closing midpoint (collision geometry at q={q:.3f}) at "
            f"{tuple(round(float(v), 3) for v in mid)} is {gap:.3f} m outside it"
        )

    def _on_voxels(self, msg: Any) -> None:
        """Decode the newest voxel grid once for both producer legs; scan nothing yet.

        ``source_stamp``, not ``header.stamp``: the octomap bridge restamps the header on
        every republish of a stalled octree; only this says how old the world is (unset,
        0, reads as stale in each leg). The whole-grid occupied-cell scan is deferred to
        the first leg that needs it (``VoxelLattice.occupied_centers`` caches it), so a
        grid nothing is armed for costs one decode.
        """
        source = msg.source_stamp
        source_ns = int(source.sec) * 1_000_000_000 + int(source.nanosec)
        try:
            lattice = lattice_from_msg(msg)
        except ROSConfigError as exc:
            self._grid = None
            self._node.get_logger().warning(f"vision attachment: voxel grid dropped — {exc}")
            return
        self._grid = (lattice, source_ns, time.monotonic())

    def _on_depth(self, msg: Any) -> None:
        """Cache the newest metric-depth raster for the attach camera."""
        from openral_hal.depth_cloud import depth_grid_from_image

        try:
            grid = depth_grid_from_image(msg)
        except ROSConfigError as exc:
            self._node.get_logger().warning(f"vision attachment depth dropped: {exc}")
            return
        stamp_ns = int(msg.header.stamp.sec) * 1_000_000_000 + int(msg.header.stamp.nanosec)
        self._depth = (grid, stamp_ns, str(msg.header.frame_id).strip())

    def _on_kept_cloud(self, msg: Any) -> None:
        """Cache the robot self-filter's recent output clouds by capture stamp."""
        from sensor_msgs_py import point_cloud2

        stamp_ns = int(msg.header.stamp.sec) * 1_000_000_000 + int(msg.header.stamp.nanosec)
        points = point_cloud2.read_points_numpy(msg, field_names=("x", "y", "z"), skip_nans=True)
        self._kept_clouds.append((stamp_ns, str(msg.header.frame_id), points))

    def kept_points(self, stamp_ns: int, frame: str) -> NDArray[np.float64] | None:
        """The self-filter's kept points of the capture nearest ``stamp_ns``, in ``frame``.

        The nearest cached self-filtered cloud within ``mask_depth_max_skew_s`` of the
        depth frame — the same bound a mask is held to against that frame. The clouds
        are best-effort full-resolution ``PointCloud2`` and some can be lost (Isaac
        2026-10-04: one in three reached the self-filter, before the deploy's Fast DDS
        large-data profile, ``docs/reference/dds-large-messages.md``), so an exact-capture
        match would leave fits unfiltered. A neighbouring capture can only REMOVE more masked pixels
        (``mask_without_removed_points`` never adds one): never a larger fit than the
        unfiltered one. ``None`` when no cloud is that close or its frame has no tf2
        transform: the grasp target leg then refuses the capture (lost view ``unfiltered``).
        """
        max_skew_ns = self._config.mask_depth_max_skew_s * 1e9
        nearest = min(
            (c for c in self._kept_clouds if abs(c[0] - stamp_ns) <= max_skew_ns),
            key=lambda c: abs(c[0] - stamp_ns),
            default=None,
        )
        if nearest is None:
            return None
        _, cloud_frame, points = nearest
        t = self._lookup(frame, cloud_frame)
        if t is None:
            return None
        pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        return pts @ t[:3, :3].T + t[:3, 3]

    def _on_camera_info(self, msg: Any) -> None:
        """Cache the newest ``CameraInfo`` for the depth stream."""
        self._camera_info = msg

    def _align_to_depth(
        self,
        masks: Sequence[NDArray[np.bool_]],
        depth: NDArray[np.float64],
    ) -> tuple[list[NDArray[np.bool_]], IntrinsicsPinhole] | str:
        """Live intrinsics for the depth raster and the masks on its grid, or a typed reason.

        The intrinsics come only from the driver's ``CameraInfo`` — this geometry
        feeds collision, so a missing or mismatched calibration falls back to the
        conservative box rather than to the manifest's nominal K. A mask at a
        different resolution of the same view (aspect within 1e-3) is resampled
        nearest-neighbour; a different crop is refused.
        """
        from openral_hal.depth_cloud import intrinsics_from_camera_info, resample_mask_nearest

        topic = self._camera_info_topic()
        if self._camera_info is None:
            return f"ROSPerceptionStale: no CameraInfo yet on {topic!r}"
        try:
            intrinsics = intrinsics_from_camera_info(self._camera_info)
        except ROSConfigError as exc:
            return f"ROSConfigError: {exc}"
        height, width = depth.shape
        if (intrinsics.height, intrinsics.width) != (height, width):
            return (
                f"ROSConfigError: CameraInfo on {topic!r} is {intrinsics.width}x"
                f"{intrinsics.height} but the depth raster is {width}x{height}"
            )
        aligned: list[NDArray[np.bool_]] = []
        for mask in masks:
            if mask.shape == depth.shape:
                aligned.append(mask)
                continue
            mask_h, mask_w = mask.shape
            if abs(mask_h * width - height * mask_w) > _ASPECT_TOLERANCE * mask_h * width:
                return (
                    f"ROSConfigError: mask {mask_w}x{mask_h} and depth {width}x{height} "
                    "differ in aspect — different crops, not a registered pair"
                )
            try:
                aligned.append(resample_mask_nearest(mask, (height, width)))
            except ROSConfigError as exc:
                return f"ROSConfigError: {exc}"
        return aligned, intrinsics

    def _lookup(
        self, target: str, source: str, *, stamp_ns: int | None = None
    ) -> NDArray[np.float64] | None:
        """``target <- source`` as a 4x4 — the latest, or at ``stamp_ns`` — or ``None``."""
        if target == source:
            return np.eye(4, dtype=np.float64)
        import rclpy
        from openral_core.geometry import homogeneous_from_quat_xyz

        at = rclpy.time.Time() if stamp_ns is None else rclpy.time.Time(nanoseconds=stamp_ns)
        try:
            tf = self._tf_buffer.lookup_transform(target, source, at)
        except Exception as exc:  # tf2 raises several distinct lookup errors
            self._node.get_logger().debug(f"tf {target} <- {source} unavailable: {exc}")
            return None
        t, q = tf.transform.translation, tf.transform.rotation
        return homogeneous_from_quat_xyz((t.x, t.y, t.z), (q.x, q.y, q.z, q.w))

    @_locked
    def _publish_attachment(self) -> None:
        """Publish every leg's current attachment as one snapshot at a fresh revision.

        A set that lost or replaced an object — a DETACH, a release window closing, a
        re-ATTACH — or that is empty is the kernel's detach edge for an armed grasp
        declaration (it retires on an empty set at a new revision, HZ-0115-3). The
        grasp leg hears of it first (``GraspTargetLeg.on_attachment_changed``), so the
        envelope this very snapshot carries already drops the pre-change region and
        names the fresh identity.
        """
        if self._attachment_pub is None:
            return
        self._revision += 1
        objects = self._attached_objects()
        keys = frozenset((obj.object_id, obj.stamp_ns, obj.attach_link) for obj in objects)
        changed = not keys or not keys >= self._published_keys
        self._published_keys = keys
        if changed and self._grasp_target is not None:
            self._grasp_target.on_attachment_changed(emptied=not keys)
        self._publish_snapshot(objects)

    # ── release window ───────────────────────────────────────────────────────

    def _open_release(self, leg: _GripperLeg, *, stamp_ns: int) -> None:
        """Freeze the payload a DETACH released, or say why it is dropped at once."""
        held = leg.attachment
        if held is None:
            self._node.get_logger().info(
                f"grasp trigger {leg.joint_name}: DETACH — nothing was attached"
            )
            return
        t_base_from_link = self._lookup(
            self.tf_frame(self._base_link), self.tf_frame(held.attach_link)
        )
        if t_base_from_link is None:
            # Without the hand's pose there is nothing honest to freeze; dropping
            # is the pre-window behaviour — the re-marked payload stops the retreat.
            self._node.get_logger().warning(
                f"release window not opened for {leg.joint_name}: no tf2 "
                f"{self.tf_frame(self._base_link)} <- {self.tf_frame(held.attach_link)}; "
                "dropping its attachment"
            )
            return
        base_dofs, leg.let_go_base, leg.let_go_noted = leg.let_go_base, None, False
        if self._base_joints and (
            base_dofs is None or base_displaced(base_dofs, self._base_dofs(), self._base_prismatic)
        ):
            # A mobile base whose dofs were unknown at let-go, or that has moved since,
            # would leave the frozen record wrong from the start: drop it now.
            self._node.get_logger().warning(
                f"release window not opened for {leg.joint_name}: base dofs "
                f"{list(self._base_joints)} unknown at let-go or moved since; dropping its "
                "attachment"
            )
            return
        window = ReleaseWindow.open(
            self._description,
            held,
            base_link=self._base_link,
            t_base_from_link=t_base_from_link,
            now_s=time.monotonic(),
            stamp_ns=stamp_ns,
            base_dofs=base_dofs,
        )
        leg.release = window
        if self._place_target is not None:
            self._place_target.tracker.on_released(held, window.record)
        self._node.get_logger().info(
            f"release window opened for {leg.joint_name}: {held.object_id!r} frozen in "
            f"{self._base_link!r} at {window.record.pose_in_link.xyz}; exempt links "
            f"{window.record.touch_links} until clear by {self._config.release_clear_m} m "
            f"or {self._config.release_timeout_s} s"
        )

    def _close_release(self, leg: _GripperLeg, reason: str) -> None:
        """Drop the leg's release window (the caller publishes), logging why once.

        Under the bridge lock, so the poll that judged the window and a re-ATTACH that
        closes it can never interleave.
        """
        leg.release = None
        self._node.get_logger().info(f"release window closed for {leg.joint_name}: reason={reason}")
        if self._grasp_target is not None and reason != "attach":
            # A re-ATTACH is a new grasp of the same hand, not the hand emptying.
            self._grasp_target.on_hand_settled(leg.jaw_link)

    def _note_let_go(self, leg: _GripperLeg, event: GraspEvent | None) -> None:
        """Pin a mobile base's dofs at the jaw's let-go: the first sample of a DETACH debounce.

        The release window that DETACH opens takes them as its reference, so base motion
        during the debounce is seen; cleared once the debounce breaks. No-op on a fixed base.
        """
        if not self._base_joints:
            return
        if event is not GraspEvent.DETACH and leg.trigger.pending_event is not GraspEvent.DETACH:
            leg.let_go_base, leg.let_go_noted = None, False
        elif not leg.let_go_noted:
            leg.let_go_base, leg.let_go_noted = self._base_dofs(), True

    def _base_dofs(self) -> tuple[float, ...] | None:
        """A mobile base's ``base_joints`` positions from the joint-state cache.

        ``None`` on a fixed base, or while any of them is missing or non-finite.
        """
        values = tuple(self._positions.get(name, math.nan) for name in self._base_joints)
        if not values or not all(math.isfinite(v) for v in values):
            return None
        return values

    def _check_base_motion(self) -> None:
        """Drop what a moving mobile base made wrong, on the first sample that shows it.

        Called per joint-state sample (``observe_joint_state``), so no publish path can
        resend a stale record after the base moved. Three things are measured or frozen
        in a frame that rides the base (``base_frame``, the voxel grid's frame): a release
        window's record (closed, ``base_moved`` from the let-go pose), a region payload's
        support witness (retired: the support stayed behind), and the grasp leg's held,
        not handed-over target region (retracted: ``GraspTargetLeg.on_base_moved``).
        Unknown dofs count as moved. No-op on a fixed base.
        """
        if not self._base_joints:
            return
        dofs = self._base_dofs()
        closed = retired = False
        for leg in self._legs:
            if leg.release is not None and leg.release.base_moved(dofs):
                self._close_release(leg, "base_moved")
                closed = True
            held = leg.attachment
            if (
                leg.support_anchor is not None
                and held is not None
                and held.support_contact is not None
                and base_displaced(leg.support_base, dofs, self._base_prismatic)
            ):
                self._retire_support(leg, held, "the base moved")
                retired = True
        target = self._grasp_target
        if target is not None:
            # A reference that predates every measurement since the last trip, never one
            # taken after a region arrived (the base may have moved in between); a trip also
            # voids the measurements still in flight (`GraspTargetTracker.on_base_moved`).
            if not self._motion_ref_set:
                self._motion_ref, self._motion_ref_set = dofs, True
            elif base_displaced(self._motion_ref, dofs, self._base_prismatic):
                self._motion_ref = dofs
                target.on_base_moved()
        if closed:
            self._publish_attachment()
        elif retired and self._heartbeat_open:
            self._publish_snapshot()

    @_locked
    def _poll_releases(self) -> None:
        """Close every window whose jaws are clear or whose time is up; publish if any did.

        Base motion is judged per joint-state sample instead (``_check_base_motion``).
        """
        now_s = time.monotonic()
        closed = False
        for leg in self._legs:
            window = leg.release
            if window is None:
                continue
            t_hand = self._lookup(self.tf_frame(self._base_link), self.tf_frame(window.hand_link))
            clearance = None if t_hand is None else window.clearance_m(t_hand, self._positions)
            reason = window.close_reason(
                now_s=now_s,
                clearance_m=clearance,
                clear_m=self._config.release_clear_m,
                timeout_s=self._config.release_timeout_s,
            )
            if reason:
                self._close_release(leg, reason)
                closed = True
        if closed:
            self._publish_attachment()

    @_locked
    def _heartbeat(self) -> None:
        """Republish the current set at the current revision, while evidence backs it.

        Fail-closed: no live jaw-position evidence, a grasp still being resolved, or a
        trigger that believes the jaws are loaded with no attachment yet each
        stop the heartbeat, so the kernel's snapshot ages into a drop instead of
        a stale claim. Each open/close transition is logged once.
        """
        if self._attachment_pub is None:
            return
        self._poll_releases()
        if not self._evidence.live(now_s=time.monotonic()):
            reason = "no live jaw-position evidence from every gripper"
        elif any(leg.pending for leg in self._legs):
            reason = "a grasp is being resolved"
        elif any(leg.trigger.attached != (leg.attachment is not None) for leg in self._legs):
            reason = "a trigger and its attachment disagree"
        else:
            reason = ""
        is_open = not reason
        if is_open != self._heartbeat_open:
            self._heartbeat_open = is_open
            if is_open:
                self._node.get_logger().info(
                    "vision attachment heartbeat: publishing — jaw-position evidence is live"
                )
            else:
                self._node.get_logger().warning(
                    f"vision attachment heartbeat: withheld — {reason}; the kernel's "
                    "attachment snapshot will age out"
                )
        if is_open:
            self._publish_snapshot()

    def _attached_objects(self) -> list[AttachedCollisionObject]:
        """Every leg's published payload (``_published``), in leg order."""
        return [obj for obj in map(_published, self._legs) if obj is not None]

    def _publish_snapshot(self, objects: list[AttachedCollisionObject] | None = None) -> None:
        """Publish ``objects`` (default: the legs' current set) at the current revision."""
        if objects is None:
            objects = self._attached_objects()
        from openral_msgs.msg import (
            AttachedCollisionObject,
            AttachedCollisionPrimitive,
            AttachmentState,
        )

        msg = AttachmentState()
        now = self._node.get_clock().now()
        msg.header.stamp = now.to_msg()
        msg.revision = self._revision
        if self._grasp_target is not None:
            self._grasp_target.fill(msg, now_ns=int(now.nanoseconds))
        if self._place_target is not None:
            self._place_target.fill(msg, now_ns=int(now.nanoseconds))
            objects = self._place_target.decorate(objects)
        for obj in objects:
            item = AttachedCollisionObject()
            obj.fill_idl(item, primitive_factory=AttachedCollisionPrimitive)
            msg.objects.append(item)
        self._attachment_pub.publish(msg)

    # ── manifest resolution ──────────────────────────────────────────────────

    def _sensors(self) -> list[Any]:
        """Every SensorSpec on the manifest, standalone and bundled."""
        specs = list(self._description.sensors)
        for bundle in self._description.sensor_bundles:
            specs.extend(bundle.sensors)
        return specs

    def _resolve_camera(self) -> tuple[str, IntrinsicsPinhole]:
        """Resolve the attach camera's id (and its existence) from the manifest."""
        specs = [spec for spec in self._sensors() if spec.intrinsics is not None]
        if self._config.camera:
            specs = [spec for spec in specs if spec.name == self._config.camera]
            if not specs:
                raise ROSConfigError(
                    f"vision attachment: camera {self._config.camera!r} has no SensorSpec with "
                    f"intrinsics on {self._description.name!r}."
                )
        if not specs:
            raise ROSConfigError(
                f"vision attachment needs a camera SensorSpec with intrinsics on "
                f"{self._description.name!r}; none declares any."
            )
        return str(specs[0].name), specs[0].intrinsics

    def _camera_frame(self) -> str:
        """The manifest's ``frame_id`` for the attach camera — logged, never projected in."""
        for spec in self._sensors():
            if spec.name == self._camera:
                return str(spec.frame_id)
        raise ROSConfigError(f"vision attachment: camera {self._camera!r} vanished from manifest.")

    def _build_legs(
        self,
        gate_config: VisionGateConfig | None,
        trigger_config: PositionStallConfig | None,
    ) -> list[_GripperLeg]:
        """One leg per gripper joint, with its TCP resolved.

        The TCP is the gripper's moving-jaw child link — an approximation, and
        named as one: no schema field carries a calibrated tool center point
        today, and the jaw link is the closest frame every manifest declares.
        With one gripper it is looked up through tf2 (``tcp_frame``, defaulting
        to the child link) exactly as before. With several, it is the joint's
        ``origin_xyz`` — the child link origin in the attach link, read from
        the manifest — because the attach link may be absent from the published
        TF tree, and per-hand frame overrides are not supported.
        """
        joints = gripper_joints(self._description)
        if len(joints) > 1 and (self._config.tcp_frame or self._config.jaw_tip_frames):
            raise ROSConfigError(
                f"vision attachment: tcp_frame / jaw_tip_frames are single-gripper settings, "
                f"but {self._description.name!r} has gripper joints "
                f"{[joint.name for joint in joints]}."
            )
        return [
            _GripperLeg(
                joint_name=joint.name,
                trigger=PositionStallTrigger(
                    self._description, joint_name=joint.name, config=trigger_config
                ),
                producer=VisionAttachmentEvidenceProducer(
                    self._description, gripper_joint=joint.name, config=gate_config
                ),
                object_id=f"{self._config.object_id}:{joint.name}",
                tcp_frame=(self._config.tcp_frame or joint.child_link) if len(joints) == 1 else "",
                tcp_in_link=joint.origin_xyz,
                jaw_link=joint.child_link,
            )
            for joint in joints
        ]

    def _depth_topic(self) -> str:
        """Configured depth topic, or the conventional per-camera default."""
        return self._config.depth_topic or camera_topic(self._camera, CameraTopicKind.DEPTH_IMAGE)

    def _camera_info_topic(self) -> str:
        """Configured depth ``CameraInfo`` topic, or the conventional per-camera default."""
        return self._config.camera_info_topic or camera_topic(
            self._camera, CameraTopicKind.DEPTH_CAMERA_INFO
        )
