#!/usr/bin/env python3
"""Promptable-segmenter service node (``segmenter`` rSkill kind).

Subscribes one or more camera ``sensor_msgs/Image`` streams, caches each
camera's last ``FRAME_HISTORY`` frames, and serves ``/openral/perception/segment_in_view``
(``openral_msgs/srv/SegmentInView``): a read-only, on-demand "which pixels of
camera Y's current view belong to the thing under *this* 3-D point?", backed by
a ``kind: "segmenter"`` rSkill (SAM 2.1 hiera-small) running **in process**
under the workspace's own ``transformers``
(``Sam2Segmenter``).

Driven by the HAL's vision attachment-evidence producer at attach / detach /
regrasp events — one shot per event, never per frame. Runs here, beside the
detector rSkills on the runner/GStreamer graph side, because the HAL is kept
torch-free and asks over the service instead of importing a model.

This is the **geometric** counterpart of the object-localization detector node
(``openral_perception_ros.ros_image_detector_node``, which serves
``locate_in_view`` for a free-text query): a different contract — no label
vocabulary, no score threshold, a point in and masks out.

**Intrinsics and frame.** The request carries a 3-D point, not a pixel, so
intrinsics stay on this side of the boundary. This node transforms that point
from the request's ``frame_id`` into the **image header's** ``frame_id`` — the
optical frame the camera driver declares for the pixels — through TF2 (the only
source of coordinate frames — CLAUDE.md §2), then projects it with the driver's
**live** ``CameraInfo`` K when ``camera_infos`` names one for that camera,
rescaled to the frame received. ``SensorSpec.frame_id`` is not an optical frame
on every robot (the OpenArm's ``head_zed`` names the ZED *body* frame, while the
driver stamps its images ``zed_left_camera_frame_optical``), and a manifest's
intrinsics may be nominal (that same camera: fx 960 declared, 1498.18 published,
2026-10-02), so both are fallbacks only, each warned about once per camera.
Nothing here hardcodes a pixel or a frame id.

**Why the reply is plural.** With ``segmenter.multimask`` the model emits
three nested hypotheses per point prompt (subpart / part / whole). Only
geometry can say which is the payload, and this node has no depth — so it
returns every candidate that cleared ``min_mask_area_px``, area ascending,
and the HAL picks. It does not pick by the model's own score: a mis-aimed
prompt was measured returning a mask covering 59.8% of a real frame at this
model's **top** score of 0.977.

**Lifecycle.** A *managed* lifecycle node, mirroring ``ros_image_detector_node``:
cameras/subscriptions/service live for the configured→cleanup span; the model
is built **and warmed** on ``on_activate``, released on ``on_deactivate``.
Warm-up is not optional — first forward pass measured ~742 ms vs ~53 ms
warmed, and only the warmed figure fits inside the ~100 ms deferred-ack
barrier the HAL holds while it calls this.

Parameters:
    cameras (str[]): logical cameras as ``"id=topic"`` entries. Each id MUST be
        a ``SensorSpec`` name in ``robot_yaml`` — that is where its fallback
        intrinsics and ``frame_id`` come from. Empty = a single camera
        ``primary_camera`` on ``image_topic``.
    camera_infos (str[]): optional ``"id=topic"`` entries naming each camera's
        ``sensor_msgs/CameraInfo`` (sensor-data QoS). A camera listed here is
        projected through the driver's live K and a request is refused
        (``ROSPerceptionStale``) until one has arrived; a camera not listed
        falls back to the manifest's nominal intrinsics, warned once. Each id
        must also be in ``cameras``.
    primary_camera (str): id of the default camera (used when a request leaves
        ``camera`` empty).
    image_topic (str): single-camera fallback topic; default empty — ``cameras`` or this
        must name a camera (ADR-0108), else configure raises ``ROSConfigError``.
    robot_yaml (str): RobotDescription path, for each camera's intrinsics +
        optical frame. Required.
    manifest_path (str): rSkill manifest path (``kind: "segmenter"``). Required.
    segment_in_view_service (str): service name. Default
        ``/openral/perception/segment_in_view``.
    publish_debug_masks (bool): **Default false.** Publish each successful reply
        again on ``debug_masks_topic`` as an ``openral_msgs/SegmentMasks``, so
        the dashboard's camera tiles can draw what was masked. Strictly
        diagnostic (see below). Off costs nothing: no publisher is created and
        no message is packed.
    debug_masks_topic (str): topic for the above. Default
        ``/openral/perception/masks``.
    device (str): ``auto`` (CUDA when available), ``cpu``, ``cuda``, ``cuda:N``.
        ``cpu`` is the honest setting on a pre-sm_70 dev GPU, where the CUDA
        wheels have no kernels for the card.
    max_frame_skew_s (float): a request with a non-zero ``stamp`` is served from
        the cached frame nearest that stamp, and refused (``ROSPerceptionStale``)
        when none is within this many seconds. Default ``0.1``, the HAL's own
        ``vision_attachment_mask_depth_max_skew_s``. A zero stamp is served from
        the newest frame.
    frame_wait_s (float): when no cached frame is within the skew and the newest is
        OLDER than the request's stamp, wait up to this long for a frame at or after it
        (``wait_for_frame``). Default ``0.2``. The image subscriptions run in their own
        callback group on a multi-threaded executor, so frames arrive while it waits.
    request_deadline_s (float): the requester's deadline per call, the HAL's
        ``vision_attachment_deadline_s`` (default ``0.25``). The wait is capped at
        this minus the time this request has already spent in the node and the last
        request's measured serve time (``frame_wait_budget_s``). The HAL round trip and
        time queued behind another call are not measured here, so they are not budgeted;
        a reply that still lands late is dropped by the HAL, which then falls back.
    camera_request_deadlines (list[str]): ``"camera=seconds"``: for those cameras both the
        frame wait and the deadline (the object tracker's cameras, whose requester allows
        seconds, not the HAL's 0.25 s: Spark restock R282, 2026-10-23, a third of the
        tracker's head-camera requests were refused before their trailing RGB frame
        landed). Unlisted cameras keep ``frame_wait_s`` / ``request_deadline_s``.
    camera_max_frame_skews (list[str]): ``"camera=seconds"``: ``max_frame_skew_s`` for those
        cameras (parsed as ``camera_request_deadlines``). The tracker's cameras: a 1080p
        BEST_EFFORT stream loses frames under load (Spark restock R288: the RGB twin of a
        third of the depth stamps never arrived; its neighbours were 0.2 s off). A request
        with ``exact_stamp`` (the tracker's own, issue #887) accepts no skew at all.

**Which frame a request is served from.** The HAL stamps a request with the depth
frame it will back-project the masks through, and refuses masks cut from a frame
too far from it. Serving the newest frame instead paired a slow segmenter's
masks with a depth frame 2-3 frames older (Isaac DROID deploy sim t3, 2026-10-16:
0.133-0.200 s at 15 Hz, every pre-measurement refused). So each camera keeps a
short history and the request's stamp picks the frame.

**The debug mask topic is not a second contract.** The HAL's producer takes its
masks from *its own* service reply and gates them on geometry; this topic exists
only so an operator can see the same masks on the dashboard, which has rendered
``topics.perception.overlays[camera].masks`` since PR #122 and had no producer
to render. Publishing happens *after* the response is fully built, and a failure
to publish is logged and swallowed — a display path must never be able to
degrade a grasp. Sensor-class QoS (``BEST_EFFORT`` / ``VOLATILE`` /
``KEEP_LAST=1``): only the newest mask set is worth drawing, and a dropped one
changes nothing.
"""

from __future__ import annotations

import math
import threading
import time
from collections import deque
from collections.abc import Callable, Collection, Sequence
from typing import TYPE_CHECKING, Any, TypeVar

from openral_perception_ros.camera_topics import parse_camera_entries, resolve_camera_topics

if TYPE_CHECKING:  # pragma: no cover — typing only, keeps numpy off the import path
    import numpy as np
    from numpy.typing import NDArray
    from openral_core import IntrinsicsPinhole, RobotDescription, SensorSpec

__all__ = [
    "FRAME_HISTORY",
    "box_prompt",
    "frame_nearest_stamp",
    "frame_wait_budget_s",
    "main",
    "make_segmenter_node",
    "mono8_bytes_from_mask",
    "projection_geometry",
    "sensor_spec_by_name",
    "wait_for_frame",
]

#: Service name the HAL's vision attachment bridge calls by default.
DEFAULT_SEGMENT_SERVICE = "/openral/perception/segment_in_view"

#: Diagnostic topic the latest mask set is re-published on when
#: ``publish_debug_masks`` is enabled. Mirrors the detector leg's
#: ``/openral/perception/objects``, and is the topic the dashboard's
#: ``PerceptionOverlaySubscriber`` reads to paint mask overlays.
DEFAULT_DEBUG_MASKS_TOPIC = "/openral/perception/masks"

#: Frames cached per camera, enough for the request a slow model serves late to still find
#: the frame its stamp names: the locator's own ``_LOCATE_FRAME_HISTORY_SIZE``. Issue #887
#: (GB10, 10 Hz, SAM 3 shared, requests 0.5-1.5 s late): 8 frames evicted it, 32 (3.2 s)
#: never did. About 200 MB per 1080p camera; at 30 Hz it spans 1.07 s.
FRAME_HISTORY = 32

#: Default ``max_frame_skew_s``: the HAL's ``vision_attachment_mask_depth_max_skew_s``.
DEFAULT_MAX_FRAME_SKEW_S = 0.1

#: Default ``frame_wait_s``: how long a request stamped AFTER the newest cached frame
#: waits for its frame to arrive (an RGB message trailing its depth twin: DROID t7).
DEFAULT_FRAME_WAIT_S = 0.2

#: Default ``request_deadline_s``: the HAL's ``vision_attachment_deadline_s``.
DEFAULT_REQUEST_DEADLINE_S = 0.25

#: The serve time (frame found -> reply built) assumed until a request is measured:
#: above the warmed SAM 2.1 path measured at 53-81 ms.
DEFAULT_SERVE_S = 0.1


def frame_wait_budget_s(frame_wait_s: float, request_deadline_s: float, *, serve_s: float) -> float:
    """How long a request may wait for its frame and still be answered inside its deadline.

    ``frame_wait_s`` capped at the requester's deadline minus the measured serve time;
    never negative. A request whose frame is not cached by then is refused
    (``ROSPerceptionStale``) rather than answered after the requester dropped it.

    Example:
        >>> round(frame_wait_budget_s(0.2, 0.25, serve_s=0.081), 3)
        0.169
        >>> frame_wait_budget_s(0.2, 0.25, serve_s=0.3)
        0.0
    """
    return max(0.0, min(frame_wait_s, request_deadline_s - serve_s))


def parse_camera_deadlines(entries: Sequence[str], cameras: Collection[str]) -> dict[str, float]:
    """``"camera=seconds"`` entries (``camera_request_deadlines``, ``camera_max_frame_skews``).

    Raises:
        ROSConfigError: An entry names a camera not in ``cameras``, or its seconds are not
            a positive finite number.

    Example:
        >>> parse_camera_deadlines(["", "head=1.5"], ["wrist", "head"])
        {'head': 1.5}
    """
    from openral_core import ROSConfigError

    out: dict[str, float] = {}
    for cid, raw in parse_camera_entries(entries).items():
        try:
            value = float(raw)
        except ValueError:
            value = math.nan
        if cid not in cameras or not math.isfinite(value) or value <= 0.0:
            raise ROSConfigError(
                f"per-camera seconds entry {cid}={raw!r}: needs a configured camera and a "
                "positive finite number of seconds"
            )
        out[cid] = value
    return out


_Frame = TypeVar("_Frame")


def frame_nearest_stamp(
    frames: Sequence[tuple[int, _Frame]], stamp_ns: int, *, max_skew_s: float
) -> tuple[_Frame | None, str]:
    """The cached frame a request stamped ``stamp_ns`` is served from, or why there is none.

    Args:
        frames: ``(stamp_ns, frame)`` pairs, oldest first.
        stamp_ns: The request's stamp. ``0`` (unstamped) takes the newest frame.
        max_skew_s: Largest accepted ``|frame stamp - stamp_ns|``, seconds.

    Returns:
        ``(frame, "")``, or ``(None, reason)`` with a typed ``ROSPerceptionStale`` reason.

    Example:
        >>> frames = [(1_000, "a"), (2_000, "b"), (3_000, "c")]
        >>> frame_nearest_stamp(frames, 2_100, max_skew_s=1e-6)
        ('b', '')
        >>> frame_nearest_stamp(frames, 0, max_skew_s=1e-6)
        ('c', '')
        >>> frame_nearest_stamp(frames, 9_000, max_skew_s=1e-6)[1][:19]
        'ROSPerceptionStale:'
    """
    if not frames:
        return None, "ROSPerceptionStale: no frame cached"
    if stamp_ns == 0:
        return frames[-1][1], ""
    best_ns, best = min(frames, key=lambda f: abs(f[0] - stamp_ns))
    skew = abs(best_ns - stamp_ns)
    if skew > max_skew_s * 1e9:
        return None, (
            f"ROSPerceptionStale: no cached frame within {max_skew_s:.3f} s of the requested "
            f"stamp (nearest {skew / 1e9:.3f} s off, {len(frames)} cached)"
        )
    return best, ""


def wait_for_frame(
    frames: Callable[[], Sequence[tuple[int, _Frame]]],
    arrived: threading.Condition,
    stamp_ns: int,
    *,
    max_skew_s: float,
    wait_s: float,
) -> tuple[_Frame | None, str]:
    """``frame_nearest_stamp``, waiting up to ``wait_s`` when the request is AHEAD of the cache.

    A request stamped with a depth frame can reach the segmenter before that frame's
    RGB twin (one render, two topics): then no cached frame is within the skew and the
    newest one is OLDER than the stamp (Isaac DROID deploy sim t7, 2026-10-16: 0.133 s,
    one frame). The frame it names is still on its way, so wait for it, woken by each
    new frame (``arrived`` is notified by the image callback, which must run on another
    thread). An empty cache counts as behind the stamp (the first frame may still be on
    its way). A request stamped before the newest frame, an unstamped one on an empty
    cache, or one still unmatched after ``wait_s``, is refused as before.

    Args:
        frames: Returns the cache, ``(stamp_ns, frame)`` oldest first; called under
            ``arrived``'s lock.
        arrived: Notified whenever a frame is cached.
        stamp_ns: The request's stamp; ``0`` takes the newest frame, never waits.
        max_skew_s: Largest accepted ``|frame stamp - stamp_ns|``, seconds.
        wait_s: Longest wait for a frame at or after ``stamp_ns``, seconds.

    Returns:
        ``frame_nearest_stamp``'s ``(frame, "")`` or ``(None, reason)``.

    Example:
        >>> cv = threading.Condition()
        >>> wait_for_frame(lambda: [(1_000, "a")], cv, 1_000, max_skew_s=0.1, wait_s=0.2)
        ('a', '')
    """
    deadline = time.monotonic() + max(wait_s, 0.0)
    with arrived:
        while True:
            cached = list(frames())
            frame, reason = frame_nearest_stamp(cached, stamp_ns, max_skew_s=max_skew_s)
            # An empty cache is behind every stamp: the first frame may be on its way.
            ahead = stamp_ns != 0 and (not cached or cached[-1][0] < stamp_ns)
            remaining = deadline - time.monotonic()
            if frame is not None or not ahead or remaining <= 0.0:
                if frame is None and ahead and wait_s > 0.0:
                    reason = f"{reason}; waited {wait_s:.3f} s for a frame at or after it"
                return frame, reason
            arrived.wait(timeout=remaining)


def sensor_spec_by_name(description: RobotDescription, name: str) -> SensorSpec | None:
    """Find a ``SensorSpec`` by name across ``sensors`` + ``sensor_bundles``.

    Args:
        description: The robot manifest.
        name: Sensor name, which is also the logical camera id in ``cameras``.

    Returns:
        The spec, or ``None`` when the manifest declares no such sensor.
    """
    for spec in description.sensors:
        if spec.name == name:
            return spec
    for bundle in description.sensor_bundles:
        for spec in bundle.sensors:
            if spec.name == name:
                return spec
    return None


def projection_geometry(
    spec: SensorSpec | None,
    *,
    width: int,
    height: int,
    header_frame_id: str,
    camera_info: Any = None,
) -> tuple[IntrinsicsPinhole, str, tuple[str, ...]]:
    """Pick the intrinsics and optical frame a cached frame is projected through.

    The image's own header frame wins over ``spec.frame_id`` (which may name a
    camera *body* frame), and the driver's live ``CameraInfo`` K wins over the
    manifest's (possibly nominal) intrinsics. Each fallback taken is named in
    the returned notes so the caller can log it (CLAUDE.md §1.4).

    Args:
        spec: The camera's manifest ``SensorSpec``; ``None`` for a camera the manifest
            does not declare (a scene's simulated depth camera the object tracker fits
            with, issue #418), which then needs both the live ``CameraInfo`` and an image
            header frame: there is no manifest value to fall back to.
        width: Width of the cached frame (pixels).
        height: Height of the cached frame (pixels).
        header_frame_id: ``header.frame_id`` of the cached image; blank when
            the driver left it empty.
        camera_info: The driver's latest ``sensor_msgs/CameraInfo`` for this
            camera, or ``None`` when none is configured.

    Returns:
        ``(intrinsics, optical_frame, fallbacks)`` — intrinsics rescaled to
        ``width`` x ``height``, the tf2 frame to project in, and one note per
        fallback taken (empty when both came from the live stream).

    Raises:
        ROSConfigError: The live ``CameraInfo`` is uncalibrated, or there is no
            live K and the manifest declares no intrinsics either, or a camera with no
            ``SensorSpec`` lacks the live K or the image header frame.

    Example:
        >>> from openral_core import RobotDescription
        >>> spec = sensor_spec_by_name(
        ...     RobotDescription.from_yaml("robots/openarm/robot.yaml"), "head_zed"
        ... )
        >>> k, frame, notes = projection_geometry(
        ...     spec, width=1920, height=1080, header_frame_id="zed_left_camera_frame_optical"
        ... )
        >>> (frame, k.fx, len(notes))
        ('zed_left_camera_frame_optical', 960.0, 1)
    """
    from openral_core import ROSConfigError, scale_intrinsics_to
    from openral_hal.depth_cloud import intrinsics_from_camera_info

    fallbacks: list[str] = []
    if spec is None:
        frame = header_frame_id.strip()
        if camera_info is None or not frame:
            raise ROSConfigError(
                "a camera with no SensorSpec in the robot manifest projects only through its "
                "live CameraInfo and its image header frame; "
                f"camera_info={'set' if camera_info is not None else 'missing'}, "
                f"header frame_id={frame!r}"
            )
        return (
            scale_intrinsics_to(intrinsics_from_camera_info(camera_info), width, height),
            frame,
            (),
        )
    if camera_info is not None:
        base = intrinsics_from_camera_info(camera_info)
    elif spec.intrinsics is not None:
        base = spec.intrinsics
        fallbacks.append(
            f"projecting through the manifest's nominal intrinsics for {spec.name!r} "
            "(no camera_infos entry); set camera_infos to use the driver's calibration"
        )
    else:
        raise ROSConfigError(
            f"camera {spec.name!r} has no camera_infos entry and no SensorSpec intrinsics"
        )
    frame = header_frame_id.strip()
    if not frame:
        frame = spec.frame_id
        fallbacks.append(
            f"image header frame_id is empty for {spec.name!r}; projecting in "
            f"SensorSpec.frame_id {spec.frame_id!r}, which must then be an optical frame"
        )
    return scale_intrinsics_to(base, width, height), frame, tuple(fallbacks)


def box_prompt(request: Any) -> tuple[float, float, float, float] | None:
    """A ``SegmentInView`` request's detector box prompt in pixels, or ``None`` (issue #418).

    Example:
        >>> from types import SimpleNamespace
        >>> box_prompt(SimpleNamespace(box_valid=True, box_xyxy=[10, 20, 110.5, 220]))
        (10.0, 20.0, 110.5, 220.0)
        >>> box_prompt(SimpleNamespace(box_valid=False, box_xyxy=[0, 0, 0, 0])) is None
        True
    """
    if not bool(getattr(request, "box_valid", False)):
        return None
    x0, y0, x1, y1 = (float(c) for c in request.box_xyxy)
    return (x0, y0, x1, y1)


def mono8_bytes_from_mask(mask: NDArray[np.bool_]) -> bytes:
    """Pack a boolean mask into ``mono8`` image bytes: 255 set, 0 clear.

    Raw ``mono8``, deliberately not run-length encoded: this is a one-shot event
    call, so a 640x480 mask is one ~307 kB image and at most three of them —
    well inside the barrier the caller already holds. An RLE codec would save a
    few hundred bytes in exchange for a bespoke encoder/decoder pair that the
    perception node and the safety-adjacent HAL producer would have to agree on
    exactly, forever. ``sensor_msgs/Image`` is already normative and already
    introspectable with ``ros2 topic echo``.

    Args:
        mask: ``(H, W)`` boolean array.

    Returns:
        ``H * W`` tightly-packed bytes, row-major.

    Example:
        >>> import numpy as np
        >>> list(mono8_bytes_from_mask(np.array([[True, False]])))
        [255, 0]
    """
    import numpy as np

    return bytes(np.asarray(mask, dtype=bool).astype(np.uint8) * np.uint8(255))


def _node_class() -> type:
    """Define the lifecycle node class behind lazy ROS imports, and return it.

    Hoisted out of ``main`` — unlike the sibling perception nodes, which
    define their class inside ``main()`` — so the live integration test can
    stand up the **real** node in-process rather than substitute a double
    (CLAUDE.md §1.11). The lazy-import property is unchanged: nothing ROS is
    imported until this is called, so the module still imports cleanly on a host
    without rclpy.
    """
    import numpy as np
    from openral_core import RobotDescription, ROSConfigError
    from openral_observability import log_lifecycle_errors
    from rclpy.lifecycle import LifecycleNode, LifecycleState, TransitionCallbackReturn
    from rclpy.qos import (
        QoSDurabilityPolicy,
        QoSHistoryPolicy,
        QoSProfile,
        QoSReliabilityPolicy,
    )
    from sensor_msgs.msg import CameraInfo, Image

    from openral_perception_ros.image_convert import ImageConvertError, image_to_bgr_bytes

    class SegmenterNode(LifecycleNode):  # type: ignore[misc]  # reason: rclpy is untyped at runtime
        """Cache camera frames; answer geometric point prompts with masks."""

        def __init__(self, node_name: str = "openral_segmenter") -> None:
            """Declare parameters; no ROS entities and no model yet."""
            super().__init__(node_name)
            from openral_observability import refuse_unavailable_transitions

            # A change_state the current state lacks (a repeated deactivate) is refused,
            # not raised out of the executor (rclpy kills the node on an unknown id).
            refuse_unavailable_transitions(self)
            self.declare_parameter("cameras", [""])
            self.declare_parameter("camera_infos", [""])
            self.declare_parameter("primary_camera", "default")
            self.declare_parameter("image_topic", "")
            self.declare_parameter("robot_yaml", "")
            self.declare_parameter("manifest_path", "")
            self.declare_parameter("segment_in_view_service", DEFAULT_SEGMENT_SERVICE)
            # Diagnostic only, and OFF by default: enabling it puts a few
            # hundred kB of mask on the wire per attach event purely so a human
            # can look at it (see the module docstring).
            self.declare_parameter("publish_debug_masks", False)
            self.declare_parameter("debug_masks_topic", DEFAULT_DEBUG_MASKS_TOPIC)
            self.declare_parameter("device", "auto")
            self.declare_parameter("max_frame_skew_s", DEFAULT_MAX_FRAME_SKEW_S)
            self.declare_parameter("frame_wait_s", DEFAULT_FRAME_WAIT_S)
            self.declare_parameter("request_deadline_s", DEFAULT_REQUEST_DEADLINE_S)
            self.declare_parameter("camera_request_deadlines", [""])
            self.declare_parameter("camera_max_frame_skews", [""])
            # The last served request's frame-found -> reply-built time (``frame_wait_budget_s``).
            self._serve_s = DEFAULT_SERVE_S
            # When the request being served entered the node (``_serve_segment_in_view``).
            self._request_started = time.perf_counter()
            self._waited_s = 0.0  # the current request's frame wait

            # The last FRAME_HISTORY (stamp_ns, (bgr, width, height, header.frame_id,
            # header.stamp)) per camera: the header travels with the pixels so geometry
            # and the reply's masks name the frame they actually came from, and a
            # request's stamp picks the frame (``frame_nearest_stamp``).
            self._frames: dict[str, deque[tuple[int, tuple[bytes, int, int, str, Any]]]] = {}
            # Notified on every cached frame; a service call waiting for its frame
            # (``wait_for_frame``) sleeps on it.
            self._frame_arrived = threading.Condition()
            from rclpy.callback_groups import MutuallyExclusiveCallbackGroup

            # The image callbacks' own group: they keep caching while a service call
            # waits for its frame (multi-threaded executor, ``main``).
            self._image_group = MutuallyExclusiveCallbackGroup()
            self._cameras: dict[str, str] = {}
            self._info_topics: dict[str, str] = {}
            self._infos: dict[str, Any] = {}
            self._warned: set[str] = set()
            self._primary_id = ""
            self._description: Any = None
            self._segmenter: Any = None
            self._model_name = ""
            self._subs: list[Any] = []
            self._srv: Any = None
            self._masks_pub: Any = None
            self._tf_buffer: Any = None
            self._tf_listener: Any = None

        # ── lifecycle ────────────────────────────────────────────────────────

        @log_lifecycle_errors
        def on_configure(self, state: LifecycleState) -> TransitionCallbackReturn:
            """Wire cameras, TF, subscriptions and the service (no model yet)."""
            del state
            gp = self.get_parameter
            robot_yaml = gp("robot_yaml").get_parameter_value().string_value
            if not robot_yaml:
                raise ValueError("segmenter_node requires a robot_yaml (camera intrinsics)")
            if not gp("manifest_path").get_parameter_value().string_value:
                raise ValueError("segmenter_node requires a manifest_path (kind: 'segmenter')")
            self._description = RobotDescription.from_yaml(robot_yaml)
            self._cameras = resolve_camera_topics(
                list(gp("cameras").get_parameter_value().string_array_value),
                primary_camera=gp("primary_camera").get_parameter_value().string_value,
                image_topic=gp("image_topic").get_parameter_value().string_value,
            )
            self._primary_id = next(iter(self._cameras))
            self._info_topics = parse_camera_entries(
                list(gp("camera_infos").get_parameter_value().string_array_value)
            )
            unknown = sorted(set(self._info_topics) - set(self._cameras))
            if unknown:
                raise ROSConfigError(
                    f"camera_infos names cameras {unknown} that `cameras` does not configure"
                )
            self._deadlines = parse_camera_deadlines(
                list(gp("camera_request_deadlines").get_parameter_value().string_array_value),
                self._cameras,
            )
            self._skews = parse_camera_deadlines(
                list(gp("camera_max_frame_skews").get_parameter_value().string_array_value),
                self._cameras,
            )

            import tf2_ros

            self._tf_buffer = tf2_ros.Buffer()
            self._tf_listener = tf2_ros.TransformListener(self._tf_buffer, self)

            # Sensor data class per CLAUDE.md §2: BEST_EFFORT / VOLATILE, KEEP_LAST 5. Depth
            # 1 dropped every frame landing while a callback ran (Spark restock R282: the
            # tracker's depth-stamped requests found no RGB twin); the cache keeps the
            # history a stamped request is served from.
            img_qos = QoSProfile(
                history=QoSHistoryPolicy.KEEP_LAST,
                depth=5,
                reliability=QoSReliabilityPolicy.BEST_EFFORT,
                durability=QoSDurabilityPolicy.VOLATILE,
            )
            self._subs = [
                self.create_subscription(
                    Image,
                    topic,
                    self._make_cache_cb(cid),
                    img_qos,
                    callback_group=self._image_group,
                )
                for cid, topic in self._cameras.items()
            ] + [
                self.create_subscription(CameraInfo, topic, self._make_info_cb(cid), img_qos)
                for cid, topic in self._info_topics.items()
            ]

            # An instantaneous query => a service, not a topic (CLAUDE.md §2).
            # Left on rmw's services-default QoS (RELIABLE / VOLATILE): a lost
            # request must not silently become a stalled attach barrier.
            self._srv = None
            try:
                from openral_msgs.srv import SegmentInView

                self._srv = self.create_service(
                    SegmentInView,
                    gp("segment_in_view_service").get_parameter_value().string_value,
                    self._serve_segment_in_view,
                )
            except ImportError:
                self.get_logger().warning(
                    "openral_msgs/srv/SegmentInView not built; segment_in_view service disabled"
                )
            self._open_debug_masks_publisher()
            self.get_logger().info(
                f"segmenter configured: cameras={self._cameras} primary={self._primary_id!r} "
                f"camera_infos={self._info_topics} "
                f"segment_in_view={'on' if self._srv else 'off'} "
                f"debug_masks={'on' if self._masks_pub else 'off'}"
            )
            return TransitionCallbackReturn.SUCCESS

        def _open_debug_masks_publisher(self) -> None:
            """Open the diagnostic mask publisher, but only when asked to.

            Default-off is the whole point: an operator who has not enabled it
            pays for no publisher, no serialization and no DDS traffic. The
            profile is sensor-class (``BEST_EFFORT`` / ``VOLATILE`` /
            ``KEEP_LAST=1``) and must MATCH the dashboard's subscriber — a
            RELIABLE publisher here would still match, but the reverse would
            not, and the overlay would sit blank with nothing to explain it.
            """
            gp = self.get_parameter
            if not gp("publish_debug_masks").get_parameter_value().bool_value:
                return
            try:
                from openral_msgs.msg import SegmentMasks
            except ImportError:
                self.get_logger().warning(
                    "openral_msgs/msg/SegmentMasks not built; debug mask topic disabled"
                )
                return
            self._masks_pub = self.create_publisher(
                SegmentMasks,
                gp("debug_masks_topic").get_parameter_value().string_value,
                QoSProfile(
                    history=QoSHistoryPolicy.KEEP_LAST,
                    depth=1,
                    reliability=QoSReliabilityPolicy.BEST_EFFORT,
                    durability=QoSDurabilityPolicy.VOLATILE,
                ),
            )

        @log_lifecycle_errors
        def on_activate(self, state: LifecycleState) -> TransitionCallbackReturn:
            """Build the segmenter backend and burn the cold forward pass."""
            if self._segmenter is None:
                started = time.perf_counter()
                self._segmenter = self._build_segmenter()
                # Not optional: the first call is ~742 ms vs ~53 ms warmed, and
                # only the warmed figure fits inside the HAL's deferred-ack
                # barrier. Paying it here moves the cost off the first grasp.
                try:
                    self._segmenter.warm_up()
                except Exception:  # reason: re-raised; a retried activate must build again
                    self._release_segmenter()
                    raise
                # The service handler's own lazy imports are part of the cold
                # first call too: `openral_hal`'s package __init__ pulls in every
                # HAL, measured 839 ms on Thor (2026-10-03) — that alone made the
                # first real call 1019 ms against the HAL's 0.25 s deadline while
                # the model was already warm (81 ms at 1920x1080, three prompt
                # points). Burn them here as well.
                import openral_core.geometry  # noqa: F401
                import openral_hal.depth_cloud  # noqa: F401

                self.get_logger().info(
                    "segmenter warmed (forward pass + service-path imports burned at "
                    f"activate) in {time.perf_counter() - started:.2f}s"
                )
            return super().on_activate(state)

        def on_deactivate(self, state: LifecycleState) -> TransitionCallbackReturn:
            """Release the model — frees its (GPU) memory."""
            self._release_segmenter()
            self.get_logger().info("segmenter deactivated (model released).")
            return super().on_deactivate(state)

        def on_cleanup(self, state: LifecycleState) -> TransitionCallbackReturn:
            """Tear down the model, subscriptions and the service."""
            del state
            self._release_segmenter()
            for sub in self._subs:
                self.destroy_subscription(sub)
            self._subs = []
            if self._srv is not None:
                self.destroy_service(self._srv)
                self._srv = None
            if self._masks_pub is not None:
                self.destroy_publisher(self._masks_pub)
                self._masks_pub = None
            self._tf_listener = None
            self._tf_buffer = None
            return TransitionCallbackReturn.SUCCESS

        def on_shutdown(self, state: LifecycleState) -> TransitionCallbackReturn:
            """Force cleanup."""
            return self.on_cleanup(state)

        def _release_segmenter(self) -> None:
            """Release the backend, idempotently; teardown must never raise."""
            segmenter = self._segmenter
            self._segmenter = None
            if segmenter is None:
                return
            try:
                segmenter.close()
            except Exception as exc:  # reason: teardown must not raise from a lifecycle cb
                self.get_logger().warning(f"segmenter close failed: {exc}")

        def _build_segmenter(self) -> Any:
            """Build the backend from the ``kind: segmenter`` manifest."""
            from openral_core.schemas import RSkillManifest
            from openral_rskill._diagnostics import phase_timer
            from openral_runner.backends.gstreamer.segmenter_factory import (
                build_manifest_segmenter,
            )

            gp = self.get_parameter
            manifest = RSkillManifest.from_yaml(
                gp("manifest_path").get_parameter_value().string_value
            )
            device = gp("device").get_parameter_value().string_value or "auto"
            with phase_timer("build", prefix="segmenter", gpu_mb=True, model=str(manifest.name)):
                segmenter = build_manifest_segmenter(manifest, device=device)
            # Named on every diagnostic mask set, so "whose masks are these" is
            # answerable from the topic alone.
            self._model_name = str(manifest.name)
            self.get_logger().info(f"segmenter model={manifest.name} device={device}")
            return segmenter

        # ── frame cache ──────────────────────────────────────────────────────

        def _make_cache_cb(self, cid: str) -> Callable[[Any], None]:
            def _cb(msg: Any) -> None:
                try:
                    bgr, w, h = image_to_bgr_bytes(msg)
                except ImageConvertError as exc:
                    self.get_logger().warning(
                        f"camera {cid!r}: dropping {msg.encoding!r} frame: {exc}",
                        throttle_duration_sec=5.0,
                    )
                    return
                header = msg.header
                stamp_ns = int(header.stamp.sec) * 1_000_000_000 + int(header.stamp.nanosec)
                with self._frame_arrived:
                    self._frames.setdefault(cid, deque(maxlen=FRAME_HISTORY)).append(
                        (stamp_ns, (bgr, w, h, str(header.frame_id), header.stamp))
                    )
                    self._frame_arrived.notify_all()

            return _cb

        def _make_info_cb(self, cid: str) -> Callable[[Any], None]:
            def _cb(msg: Any) -> None:
                self._infos[cid] = msg

            return _cb

        def _frame_for(self, camera: str, stamp: Any, *, exact: bool = False) -> tuple[Any, str]:
            """The cached frame of ``camera`` a request stamped ``stamp`` is served from.

            ``exact`` (the request's ``exact_stamp``) accepts no other frame: one still on
            its way is waited for, where its neighbour within the skew would be served now.

            The wait is bounded by the requester's deadline (``frame_wait_budget_s``).
            """
            if camera not in self._cameras:  # no subscription: its frame never arrives
                return None, (
                    f"ROSPerceptionStale: no frame cached for camera {camera!r} "
                    f"(known: {sorted(self._cameras)})"
                )
            gp = self.get_parameter
            started = time.perf_counter()
            # The deadline left after what this request has already spent in the node.
            deadline_s = self._deadlines.get(
                camera, gp("request_deadline_s").get_parameter_value().double_value
            )
            remaining_s = deadline_s - (started - self._request_started)
            frame, stale = wait_for_frame(
                lambda: self._frames.get(camera, ()),
                self._frame_arrived,
                int(stamp.sec) * 1_000_000_000 + int(stamp.nanosec),
                max_skew_s=0.0
                if exact
                else self._skews.get(
                    camera, gp("max_frame_skew_s").get_parameter_value().double_value
                ),
                wait_s=frame_wait_budget_s(
                    self._deadlines.get(
                        camera, gp("frame_wait_s").get_parameter_value().double_value
                    ),
                    remaining_s,
                    serve_s=self._serve_s,
                ),
            )
            self._waited_s = time.perf_counter() - started
            return frame, f"{stale} (camera {camera!r})" if stale else ""

        def _warn_once(self, message: str) -> None:
            """Log a fallback at warning level the first time it is taken."""
            if message not in self._warned:
                self._warned.add(message)
                self.get_logger().warning(message)

        # ── service ──────────────────────────────────────────────────────────

        def _serve_segment_in_view(self, request: Any, response: Any) -> Any:
            """``_on_segment_in_view``, measuring a served request's time outside the wait."""
            started, self._waited_s = time.perf_counter(), 0.0
            self._request_started = started
            response = self._on_segment_in_view(request, response)
            if response.ok:
                # ponytail: the last served request only; a moving max if serve times jitter.
                self._serve_s = time.perf_counter() - started - self._waited_s
            return response

        def _on_segment_in_view(self, request: Any, response: Any) -> Any:  # noqa: PLR0911 — reason: one named early return per fail-closed precondition; collapsing them would hide which one fired
            """Service: mask the object under a 3-D prompt point (and/or pixel box) in one frame.

            With ``box_valid`` (issue #418) ``box_xyxy`` is passed to the segmenter as a
            box prompt alongside the points, and the points become optional: a TCP point
            that does not project, or a prompt frame tf2 cannot place, is dropped
            instead of refusing the call. Without it the behaviour is unchanged.

            Every failure path is *typed and named* in ``failure_reason`` and
            leaves ``masks`` empty. It never raises: the caller is holding an
            action-acknowledgement barrier open, and a service exception would
            turn a degraded grasp into a stalled robot. An empty reply is the
            caller's cue to fall back conservatively, which it does.
            """
            camera = request.camera.strip() or self._primary_id
            response.camera = camera
            response.ok = False
            response.masks = []
            response.mask_scores_advisory = []
            response.failure_reason = ""

            if self._segmenter is None:  # inactive (model released)
                response.failure_reason = "ROSRuntimeError: segmenter node is not active"
                return response
            frame, stale = self._frame_for(camera, request.stamp, exact=bool(request.exact_stamp))
            if frame is None:
                response.failure_reason = stale
                self.get_logger().warning(response.failure_reason)
                return response
            # A camera the manifest does not declare (a scene's simulated depth camera)
            # projects through its live CameraInfo and image header only.
            spec = sensor_spec_by_name(self._description, camera)
            camera_info = self._infos.get(camera)
            if camera in self._info_topics and camera_info is None:
                # Configured for the live K but none has arrived: refuse rather
                # than silently project through the nominal one.
                response.failure_reason = (
                    f"ROSPerceptionStale: no CameraInfo received yet for camera {camera!r} "
                    f"on {self._info_topics[camera]!r}"
                )
                self.get_logger().warning(response.failure_reason)
                return response

            bgr, width, height, header_frame, image_stamp = frame
            try:
                intrinsics, optical_frame, fallbacks = projection_geometry(
                    spec,
                    width=width,
                    height=height,
                    header_frame_id=header_frame,
                    camera_info=camera_info,
                )
            except ROSConfigError as exc:
                response.failure_reason = f"ROSConfigError: {exc}"
                self.get_logger().warning(response.failure_reason)
                return response
            for note in fallbacks:
                self._warn_once(note)
            # Issue #418: a detector box in this camera's pixels, alongside the points.
            # With it the points are optional, so a point that cannot be placed is dropped.
            box = box_prompt(request)
            transform = self._prompt_transform(request, optical_frame)
            if transform is None and box is None:
                response.failure_reason = (
                    f"ROSPerceptionStale: no tf2 {optical_frame} <- "
                    f"{request.frame_id or optical_frame} at the requested stamp"
                )
                self.get_logger().warning(response.failure_reason)
                return response

            positive, negatives = self._prompt_pixels(request, transform, intrinsics)
            if positive is None and box is None:
                response.failure_reason = (
                    f"ROSConfigError: the TCP point does not project into camera {camera!r} "
                    "(behind the optical plane or outside the image)"
                )
                self.get_logger().warning(response.failure_reason)
                return response
            try:
                candidates = self._segmenter.segment(
                    bgr,
                    width,
                    height,
                    positive_points=[positive] if positive is not None else [],
                    negative_points=negatives,
                    box_xyxy=box,
                )
            except Exception as exc:  # never crash the service; the caller is waiting
                response.failure_reason = f"{type(exc).__name__}: {exc}"
                self.get_logger().warning(f"segment_in_view failed: {exc}")
                return response
            if not candidates:
                response.failure_reason = (
                    "ROSPerceptionStale: no mask cleared the manifest's min_mask_area_px"
                )
                return response

            # The masks are pixels of the cached image, so they carry ITS header
            # (optical frame + capture stamp): a consumer pairing them with a
            # depth frame can then tell which frame they were cut from.
            response.masks = [
                self._mask_image(candidate.mask, image_stamp, optical_frame)
                for candidate in candidates
            ]
            response.mask_scores_advisory = [
                float(candidate.score_advisory) for candidate in candidates
            ]
            response.ok = True
            self.get_logger().info(
                f"segment_in_view: camera={camera!r} candidates={len(candidates)} "
                f"areas={[c.area_px for c in candidates]} box={box} point={positive is not None}"
            )
            # LAST, and only after the reply is complete: the caller is holding
            # an action-acknowledgement barrier open on this call.
            self._publish_debug_masks(response, optical_frame)
            return response

        def _publish_debug_masks(self, response: Any, frame_id: str) -> None:
            """Re-publish a successful reply on the diagnostic mask topic.

            No-op unless ``publish_debug_masks`` opened the publisher. The
            message reuses the reply's own ``sensor_msgs/Image`` objects rather
            than re-encoding them, so enabling this costs one serialization and
            no second mask representation.

            Never raises: this is a display path, and a grasp must not degrade
            because a dashboard could not be fed (CLAUDE.md §1.1).
            """
            if self._masks_pub is None:
                return
            try:
                from openral_msgs.msg import SegmentMasks

                msg = SegmentMasks()
                # The source image's stamp, copied through — a mask that
                # describes a frame that is gone must be detectable as stale.
                msg.header.stamp = response.masks[0].header.stamp
                msg.header.frame_id = frame_id
                msg.camera = response.camera
                msg.rskill_id = self._model_name
                msg.masks = list(response.masks)
                msg.mask_scores_advisory = list(response.mask_scores_advisory)
                self._masks_pub.publish(msg)
            except Exception as exc:  # reason: a diagnostic topic must never degrade a grasp
                self.get_logger().warning(f"debug mask publish failed: {exc}")

        def _prompt_pixels(
            self, request: Any, transform: Any, intrinsics: Any
        ) -> tuple[tuple[float, float] | None, list[tuple[float, float]]]:
            """``(positive pixel | None, negative pixels)`` of the request's 3-D points.

            Negative prompts are hints (jaw tips): one that misses the image is dropped
            rather than failing the whole call — the positive point (or a box) is what
            makes the prompt meaningful. No transform (tf2 cannot place the prompt frame)
            places nothing.
            """
            from openral_runner.backends.gstreamer.sam2_segmenter import project_point_to_pixel

            if transform is None:
                return None, []
            positive = project_point_to_pixel(
                _apply_transform(transform, request.tcp_point), intrinsics
            )
            negatives = [
                pixel
                for point in request.negative_points
                if (pixel := project_point_to_pixel(_apply_transform(transform, point), intrinsics))
                is not None
            ]
            return positive, negatives

        def _prompt_transform(self, request: Any, camera_frame: str) -> Any:
            """``camera_optical <- request.frame_id`` as a 4x4, or ``None``.

            An empty ``frame_id`` means the caller already expressed the prompt
            in the camera's optical frame, which is the identity — stated
            explicitly rather than silently assumed for a populated frame.
            """
            source = request.frame_id.strip()
            if not source or source == camera_frame:
                return np.eye(4, dtype=np.float64)

            import rclpy
            from openral_core.geometry import homogeneous_from_quat_xyz

            for stamp, label in ((request.stamp, "requested stamp"), (rclpy.time.Time(), "latest")):
                try:
                    tf = self._tf_buffer.lookup_transform(camera_frame, source, stamp)
                except Exception as exc:  # tf2 raises several distinct lookup errors
                    self.get_logger().debug(
                        f"tf {camera_frame} <- {source} at {label} unavailable: {exc}"
                    )
                    continue
                if label != "requested stamp":
                    # Say so: the mask is then computed against a pose that is
                    # not the one the caller asked about (CLAUDE.md §1.4).
                    self.get_logger().warning(
                        f"tf {camera_frame} <- {source} unavailable at the requested stamp; "
                        "used the latest transform instead"
                    )
                t, q = tf.transform.translation, tf.transform.rotation
                return homogeneous_from_quat_xyz((t.x, t.y, t.z), (q.x, q.y, q.z, q.w))
            return None

        def _mask_image(self, mask: NDArray[np.bool_], stamp: Any, frame_id: str) -> Any:
            """Wrap one boolean mask as a ``mono8`` ``sensor_msgs/Image``."""
            height, width = mask.shape
            msg = Image()
            # The source image's stamp: the mask describes that frame's pixels,
            # and the trace replays against the frame actually segmented.
            msg.header.stamp = stamp
            msg.header.frame_id = frame_id
            msg.height = int(height)
            msg.width = int(width)
            msg.encoding = "mono8"
            msg.is_bigendian = 0
            msg.step = int(width)
            msg.data = mono8_bytes_from_mask(mask)
            return msg

    def _apply_transform(transform: Any, point: Any) -> tuple[float, float, float]:
        """Map a ``geometry_msgs/Point`` through a 4x4 homogeneous transform."""
        vec = np.asarray([point.x, point.y, point.z, 1.0], dtype=np.float64)
        out = transform @ vec
        return (float(out[0]), float(out[1]), float(out[2]))

    return SegmenterNode


def make_segmenter_node(node_name: str = "openral_segmenter") -> Any:
    """Construct the real segmenter lifecycle node (ROS imports happen here).

    The seam the live integration test uses to stand up the node in-process.

    Args:
        node_name: ROS node name.

    Returns:
        An un-configured ``SegmenterNode``; drive it with the usual
        ``trigger_configure()`` / ``trigger_activate()`` transitions.
    """
    return _node_class()(node_name)


def main(args: Sequence[str] | None = None) -> None:
    """Entry point: init ROS, spin the segmenter node, shut down cleanly."""
    import rclpy
    from openral_observability.rclpy_spin import (
        multi_threaded_executor,
        spin_executor_until_shutdown,
    )

    rclpy.init(args=args)
    node = make_segmenter_node()
    # Two threads: the image callbacks (their own group) keep caching while a
    # SegmentInView call waits for the frame its stamp names (``frame_wait_s``).
    executor = multi_threaded_executor(2)
    executor.add_node(node)
    try:
        try:
            spin_executor_until_shutdown(executor)  # quiet on the SIGINT shutdown race
        finally:
            executor.shutdown()
            node.destroy_node()
    finally:
        rclpy.try_shutdown()  # idempotent — no-op if context already shut down


if __name__ == "__main__":
    main()
