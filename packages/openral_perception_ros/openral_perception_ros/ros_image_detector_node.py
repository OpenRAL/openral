#!/usr/bin/env python3
"""ROS-Image object-detection producer (no GStreamer).

Subscribes one or more camera ``sensor_msgs/Image`` streams, runs a
GStreamer-free ``openral_runner`` detector backend, and publishes the detector's
``ObjectsMetadata`` as ``openral_msgs/PromptStamped`` on
``/openral/perception/objects``.

Backends, selected by ``manifest_path`` (2026-06-09 amendment):

* **legacy / RT-DETR** — with no ``manifest_path``, builds an
  ``ObjectsDetector`` (RT-DETR ONNX) from ``onnx_path`` + ``labels``.
* **manifest-driven** — with a ``manifest_path``, builds via
  ``build_manifest_detector``: ONNX for ``runtime: onnx``, or the
  open-vocabulary ``LocateAnythingDetector`` (``VLM_SIDECAR``) for
  ``runtime: pytorch``.

**Detector mode.** The manifest's ``detector.mode`` selects how the node
wires the detector (via ``detector_node_wiring``):

* ``continuous`` (default; RT-DETR, ``omdet-turbo-indoor``) — the **primary**
  camera runs the continuous detect+publish leg (streams ``ObjectsMetadata`` into
  world state). The node does **not** expose ``locate_in_view`` or subscribe the
  ``detector_query`` topic — a background producer is not reasoner-prompted.
* ``on_demand`` (``locateanything-3b-nf4``, ``omdet-turbo-locator``) — the node
  exposes the ``locate_in_view`` service + ``detector_query`` topic and does
  **not** publish continuously; every camera's latest frame is still cached so
  the service can answer about the current view.

**Camera-agnostic.** No camera name is baked in. The ``cameras`` param maps
logical camera ids to image topics; with none given it falls back to the
single ``image_topic`` under id ``primary_camera``. The reasoner picks a
viewpoint by camera id.

**locate_in_view service (on_demand only).** Offers
``/openral/perception/locate_in_view`` (``openral_msgs/srv/LocateInView``): a
read-only "is object X visible in camera Y right now?" — a one-shot detection
(``detect_with_query``, without disturbing the persistent query) on the
requested camera's latest cached frame by default, or an exact requested source
stamp for tracker calls, driven by the reasoner's
``locate_in_view`` tool. The dynamic ``query_topic`` (std_msgs/String)
retargets the persistent query via ``set_query``.

Parameters:
    cameras (str[]): logical cameras as ``"id=topic"`` entries. Empty = a single
        camera ``primary_camera`` on ``image_topic``.
    primary_camera (str): id of the primary (continuously-detected) camera.
    image_topic (str): single-camera fallback topic; default empty — ``cameras`` or this
        must name a camera (ADR-0108), else configure raises ``ROSConfigError``.
    output_topic (str): perception topic. Default /openral/perception/objects
    sensor_id (str): sensor name stamped on the metadata. Default "front_depth"
    onnx_path (str): RT-DETR ONNX path (legacy / onnx path).
    manifest_path (str): rSkill manifest path. When set, backend is manifest-driven.
    model_id, score_threshold, input_size, labels: legacy ONNX knobs.
    camera_infos (str[]): optional ``"id=topic"`` entries naming each camera's
        driver ``CameraInfo``. When one has arrived, every ``ObjectsMetadata`` for that
        camera carries its ``header.frame_id`` and ``K`` (``camera_frame_id`` /
        ``camera_intrinsics``) so the world-state lift projects through the real camera
        rather than the manifest's ``SensorSpec``; without one the metadata carries
        neither and the lift falls back to the manifest (logged once, here and there).
    max_rate_hz (float): continuous publish rate cap. Default 5.0
    query (str): initial open-vocab query override (VLM only).
    query_topic (str): std_msgs/String topic to retarget the continuous VLM query.
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Callable, Reversible, Sequence
from typing import Any

import numpy as np

from openral_perception_ros.camera_topics import parse_camera_entries, resolve_camera_topics

# Operators set this to ``debug`` to surface the continuous leg's per-publish
# DEBUG line (and any other detector DEBUG logs), which the default INFO console
# level hides. Read in ``on_configure``; ``openral deploy sim`` propagates the
# caller's environment to every launched node, so
# ``OPENRAL_DETECTOR_LOG_LEVEL=debug openral deploy sim …`` turns it on without a
# code change or a per-node ``--ros-args --log-level`` the wrapped launch can't
# easily inject.
DETECTOR_LOG_LEVEL_ENV = "OPENRAL_DETECTOR_LOG_LEVEL"

# Accepted spellings → the rclpy ``LoggingSeverity`` member name. ``warning`` is
# the common spelling; rclpy names it ``WARN``.
_LOG_LEVEL_ALIASES = {
    "debug": "DEBUG",
    "info": "INFO",
    "warn": "WARN",
    "warning": "WARN",
    "error": "ERROR",
    "fatal": "FATAL",
}

_LOCATE_FAILURE_REASON_MAX = 128
_LOCATE_FRAME_HISTORY_SIZE = 32
_CachedImageFrame = tuple[int, bytes, int, int]


def image_source_stamp_ns(msg: Any) -> int:  # reason: sensor_msgs/Image boundary
    """Convert an image header stamp to source nanoseconds.

    Example:
        >>> from sensor_msgs.msg import Image
        >>> image = Image()
        >>> image.header.stamp.sec, image.header.stamp.nanosec = 2, 3
        >>> image_source_stamp_ns(image)
        2000000003
    """
    stamp = msg.header.stamp
    return int(stamp.sec) * 1_000_000_000 + int(stamp.nanosec)


def new_locate_frame_history() -> deque[_CachedImageFrame]:
    """Create the bounded source-frame cache used by one camera."""
    return deque(maxlen=_LOCATE_FRAME_HISTORY_SIZE)


def select_locate_frame(
    frames: Reversible[_CachedImageFrame], requested_stamp_ns: int
) -> _CachedImageFrame | None:
    """Return latest for zero, otherwise only the exact stamped image.

    Example:
        >>> frames = [(10, b"old", 1, 1), (20, b"new", 1, 1)]
        >>> select_locate_frame(frames, 10)[1]
        b'old'
        >>> select_locate_frame(frames, 15) is None
        True
        >>> select_locate_frame(frames, 0)[1]
        b'new'
    """
    if requested_stamp_ns < 0 or not frames:
        return None
    if requested_stamp_ns == 0:
        return next(reversed(frames), None)
    return next((frame for frame in reversed(frames) if frame[0] == requested_stamp_ns), None)


def locate_frame_failure_reason(
    frames: Reversible[_CachedImageFrame], requested_stamp_ns: int
) -> str:
    """Classify a missing selected image without reporting a successful miss."""
    if requested_stamp_ns < 0:
        return "invalid_source_stamp"
    if requested_stamp_ns > 0 and frames:
        return "requested_frame_unavailable"
    return "no_frame"


def _locate_exception_reason(exc: Exception) -> str:
    """Return a short cause for a failed one-shot detector request."""
    detail = " ".join(str(exc).split())
    detail = "".join(char if char.isascii() and char.isprintable() else "?" for char in detail)
    return f"detector_exception:{type(exc).__name__}:{detail}"[:_LOCATE_FAILURE_REASON_MAX]


def normalize_log_level(value: str) -> str | None:
    """Normalise an operator-supplied log level to an rclpy severity name.

    Case-insensitive and whitespace-trimmed; ``warning`` aliases ``WARN``.
    Returns ``None`` for an empty / whitespace-only / unrecognised value so the
    caller leaves the logger at its default level (fail-safe — a typo never
    silences the node).

    Args:
        value: Operator input, e.g. from ``OPENRAL_DETECTOR_LOG_LEVEL``.

    Returns:
        One of ``"DEBUG"`` / ``"INFO"`` / ``"WARN"`` / ``"ERROR"`` / ``"FATAL"``,
        or ``None`` when unset or unrecognised.

    Example:
        >>> normalize_log_level("debug")
        'DEBUG'
        >>> normalize_log_level("  Warning ")
        'WARN'
        >>> normalize_log_level("") is None
        True
    """
    return _LOG_LEVEL_ALIASES.get(value.strip().lower())


def classify_continuous_tick(
    *, error: BaseException | None, detection_count: int | None
) -> tuple[str, str]:
    """Map one continuous detect+publish tick to its ``(log_level, message)``.

    The continuous leg is a best-effort background producer, so a single bad
    frame must not kill it — but it must never fail *silently* (CLAUDE.md §1.4).
    The trap is that the real detector publishes nothing when it sees nothing
    (the object-lift contract the world-state eviction relies on), so on
    ``/openral/perception/objects`` a *crashing* detector (e.g. a CUDA OOM under
    VLA co-residency on a small GPU) is indistinguishable from one watching a
    quiet scene — both leave the topic empty. This pure decision surfaces each
    outcome at the level that makes the leg observable without changing what
    lands on the bus:

    * a detect **exception** → ``warning`` — a crashing/OOM detector must be
      visible, not hidden at DEBUG;
    * an **empty** result (``detection_count`` ``0`` or ``None``) → ``info`` —
      a liveness signal proving the leg is alive and merely sees nothing, vs
      dead/stuck;
    * a **non-empty** result → ``debug`` — the normal, quiet path; the published
      metadata is itself the signal.

    Pure (no rclpy / clock): the caller applies its own throttling
    (``throttle_duration_sec``) and performs the publish, so this is unit-testable
    without a LifecycleNode or executor.

    Args:
        error: The exception ``detect()`` raised this tick, or ``None``.
        detection_count: Number of detections in the metadata, ``0`` for an empty
            result, or ``None`` when ``detect()`` returned no metadata.

    Returns:
        ``(level, message)`` where ``level`` is one of ``"warning"`` / ``"info"``
        / ``"debug"``.

    Example:
        >>> classify_continuous_tick(error=RuntimeError("CUDA OOM"), detection_count=None)[0]
        'warning'
        >>> classify_continuous_tick(error=None, detection_count=0)[0]
        'info'
        >>> classify_continuous_tick(error=None, detection_count=2)[0]
        'debug'
    """
    if error is not None:
        return (
            "warning",
            f"continuous detect raised {error!r}; nothing published this frame "
            "(a crashing detector looks identical to a quiet scene on the bus)",
        )
    if not detection_count:  # 0 or None — alive but saw nothing this frame
        return ("info", "continuous leg alive: 0 detections this frame (quiet scene)")
    return ("debug", f"continuous leg published {detection_count} detection(s)")


def camera_geometry_from_info(msg: Any) -> tuple[str, Any]:
    """``(header.frame_id, IntrinsicsPinhole)`` of a driver ``sensor_msgs/CameraInfo``.

    The frame and ``K`` a detection batch from that camera is projected through: on a
    ZED, ``zed_left_camera_frame_optical`` and fx 1498.18 — not the manifest's
    ``SensorSpec`` for the same camera, which may be a sim stand-in.

    Raises:
        ROSConfigError: The message is uncalibrated (all-zero ``K``) or names no frame.

    Example:
        >>> # Needs sensor_msgs; exercised in tests/unit/test_object_lift_real_camera.py
        >>> pass
    """
    from openral_core import ROSConfigError
    from openral_hal.depth_cloud import intrinsics_from_camera_info

    frame = str(msg.header.frame_id).strip()
    if not frame:
        raise ROSConfigError("CameraInfo has no header.frame_id: its K belongs to no frame")
    return frame, intrinsics_from_camera_info(msg)


def stamp_camera_geometry(md: Any, geometry: tuple[str, Any] | None) -> Any:
    """``md`` (an ``ObjectsMetadata``) carrying ``geometry``'s frame + K, or as-is when ``None``.

    Example:
        >>> from openral_core import IntrinsicsPinhole, ObjectsMetadata
        >>> md = ObjectsMetadata(
        ...     sensor_id="top", detections=[], model_id="m", frame_width=640, frame_height=360
        ... )
        >>> k = IntrinsicsPinhole(
        ...     width=1920, height=1080, fx=1498.18, fy=1498.18, cx=936.11, cy=541.81
        ... )
        >>> stamp_camera_geometry(md, ("zed_left_camera_frame_optical", k)).camera_frame_id
        'zed_left_camera_frame_optical'
        >>> stamp_camera_geometry(md, None).camera_intrinsics is None
        True
    """
    if geometry is None:
        return md
    frame, k = geometry
    # Re-validate rather than model_copy, so the frame/K pair contract is enforced.
    return type(md).model_validate(
        {**md.model_dump(), "camera_frame_id": frame, "camera_intrinsics": k}
    )


def _takes_score_threshold(detector: Any) -> bool:
    """Whether ``detector.detect_with_query`` accepts a per-call ``score_threshold``."""
    import inspect

    try:
        return "score_threshold" in inspect.signature(detector.detect_with_query).parameters
    except (TypeError, ValueError):
        return False


def crop_bgr(
    bgr: bytes, width: int, height: int, roi_norm_xyxy: Sequence[float]
) -> tuple[bytes, int, int, int, int] | None:
    """``(bytes, w, h, x0, y0)`` of the packed BGR frame cropped to a normalised ROI.

    ``roi_norm_xyxy`` is ``(x0, y0, x1, y1)`` in ``[0, 1]`` of the frame (clamped);
    ``None`` = detect on the whole frame (no ROI, or one with no area). Issue #418: a
    1920x1080 frame squashed to the detector's 640x640 left a restock carton ~40 px.

    Example:
        >>> crop_bgr(bytes(4 * 2 * 3), 4, 2, (0.5, 0.0, 1.0, 1.0))[1:]
        (2, 2, 2, 0)
    """
    if len(roi_norm_xyxy) != 4:
        return None
    a, b, c, d = (min(max(float(v), 0.0), 1.0) for v in roi_norm_xyxy)
    x0, y0 = int(a * width), int(b * height)
    x1, y1 = math.ceil(c * width), math.ceil(d * height)
    if x1 - x0 < 2 or y1 - y0 < 2:
        return None
    img = np.frombuffer(bgr, dtype=np.uint8).reshape(height, width, 3)
    return np.ascontiguousarray(img[y0:y1, x0:x1]).tobytes(), x1 - x0, y1 - y0, x0, y0


def uncrop_metadata(md: Any, x0: int, y0: int, width: int, height: int) -> Any:
    """``md`` (detected on a crop at ``(x0, y0)``) back in the full ``width x height`` frame.

    Shifts each detection's ``bbox_xyxy`` and, when present, its ``contour``.

    Example:
        >>> from openral_core import ObjectDetection2D, ObjectsMetadata
        >>> md = ObjectsMetadata(
        ...     sensor_id="c",
        ...     model_id="m",
        ...     frame_width=10,
        ...     frame_height=10,
        ...     detections=[ObjectDetection2D(label="box", confidence=0.5, bbox_xyxy=(1, 2, 3, 4))],
        ... )
        >>> uncrop_metadata(md, 100, 50, 640, 480).detections[0].bbox_xyxy
        (101, 52, 103, 54)
    """
    dets = [
        d.model_copy(
            update={"bbox_xyxy": (d.bbox_xyxy[0] + x0, d.bbox_xyxy[1] + y0,
                                  d.bbox_xyxy[2] + x0, d.bbox_xyxy[3] + y0),
                    "contour": None if d.contour is None
                    else [(x + x0, y + y0) for x, y in d.contour]}
        )
        for d in md.detections
    ]  # fmt: skip
    return md.model_copy(update={"detections": dets, "frame_width": width, "frame_height": height})


def _detector_node_class() -> type:
    """Define the lifecycle node class behind lazy ROS imports, and return it.

    Hoisted out of ``main`` (as ``segmenter_node._node_class`` is) so
    ``sam3_perception_node`` can host this node beside the segmenter in one
    process. Nothing ROS is imported until this is called.
    """
    from openral_msgs.msg import PromptStamped
    from openral_observability import log_lifecycle_errors
    from rclpy.lifecycle import LifecycleNode, LifecycleState, TransitionCallbackReturn
    from rclpy.qos import (
        QoSDurabilityPolicy,
        QoSHistoryPolicy,
        QoSProfile,
        QoSReliabilityPolicy,
    )
    from sensor_msgs.msg import CameraInfo, Image
    from std_msgs.msg import String

    from openral_perception_ros.image_convert import ImageConvertError, image_to_bgr_bytes

    class RosImageObjectDetectorNode(LifecycleNode):  # type: ignore[misc]  # reason: rclpy untyped
        """Subscribe camera Image(s), detect objects, publish + serve queries.

        A *managed* lifecycle node. The (GPU-heavy) detector backend
        is built on ``on_activate`` and released on ``on_deactivate``, so the
        reasoner can free the detector's VRAM (via ``LifecycleTransitionTool``)
        before a co-resident grab policy loads on an 8 GB GPU. Cameras, the
        publisher, subscriptions and the ``locate_in_view`` service live for the
        configured→cleanup span; only the detector model tracks active→inactive.
        """

        def __init__(self, node_name: str = "openral_ros_image_detector") -> None:
            super().__init__(node_name)
            from openral_observability import refuse_unavailable_transitions

            # A change_state the current state lacks (a repeated deactivate) is refused,
            # not raised out of the executor (rclpy kills the node on an unknown id).
            refuse_unavailable_transitions(self)
            self.declare_parameter("cameras", [""])
            self.declare_parameter("camera_infos", [""])
            self.declare_parameter("primary_camera", "default")
            self.declare_parameter("image_topic", "")
            self.declare_parameter("output_topic", "/openral/perception/objects")
            self.declare_parameter("sensor_id", "front_depth")
            self.declare_parameter("onnx_path", "")
            self.declare_parameter("manifest_path", "")
            self.declare_parameter("model_id", "rtdetr-coco-r18")
            self.declare_parameter("score_threshold", 0.5)
            self.declare_parameter("input_size", 640)
            self.declare_parameter("max_rate_hz", 5.0)
            self.declare_parameter("labels", [""])
            self.declare_parameter("query", "")
            self.declare_parameter("query_topic", "/openral/perception/detector_query")
            # "auto": the manifest's mode decides; "on": an on_demand locator also runs the
            # primary camera's continuous leg over `query` (``detector_node_wiring``).
            self.declare_parameter("continuous_leg", "auto")
            # An action's ``_action/status`` topic (the skill runner's execute_rskill): while
            # any of its goals is live the continuous leg skips frames, as the separate
            # continuous detector did when the reasoner deactivated it before every skill,
            # but the model stays loaded for locate_in_view. "" = never pause.
            self.declare_parameter("pause_continuous_on_action_status", "")
            # Per-detector service namespace so several on-demand
            # locators co-exist. The deploy launch sets these to
            # /openral/perception/<alias>/locate_in_view for each locator node;
            # the legacy single-detector default keeps back-compat. ``detector_id``
            # is echoed in the LocateInView response so the reasoner records which
            # locator answered.
            self.declare_parameter("locate_in_view_service", "/openral/perception/locate_in_view")
            self.declare_parameter("detector_id", "")

            # Last continuous tick that ran the detector, published or not (max_rate_hz).
            self._last_tick_ns = 0
            self._skill_live = False
            self._status_sub: Any = None
            self._status_gids: frozenset[tuple[int, ...]] = frozenset()
            # Bounded stamped BGR history per camera for exact on-demand queries.
            self._frames: dict[str, deque[_CachedImageFrame]] = {}
            # Built across lifecycle transitions. The detector model
            # is the only GPU-resident piece; it tracks active→inactive.
            self._detector: Any = None
            # 2D-IoU tracker for the continuous leg — stamps a stable
            # per-camera ``det_id`` on each detection so the reasoner can enumerate
            # and de-duplicate objects without the 3D lift. Built in on_configure.
            self._tracker: Any = None
            self._cameras: dict[str, str] = {}
            self._info_topics: dict[str, str] = {}
            # Latest driver CameraInfo per camera id, as (frame_id, IntrinsicsPinhole).
            self._camera_geometry: dict[str, tuple[str, Any]] = {}
            self._primary_id = ""
            self._sensor_id = ""
            self._min_period_ns = int(1e9 / 5.0)
            self._subs: list[Any] = []
            self._query_sub: Any = None
            self._pub: Any = None
            self._srv: Any = None
            # Detector-mode wiring (continuous publish leg vs on-demand
            # locate_in_view service); resolved from the manifest at on_configure.
            self._wiring: Any = None

        @log_lifecycle_errors
        def on_configure(self, state: LifecycleState) -> TransitionCallbackReturn:
            """Wire cameras, publisher, subscriptions and the service (no GPU yet)."""
            del state
            self._apply_env_log_level()
            gp = self.get_parameter
            self._sensor_id = gp("sensor_id").get_parameter_value().string_value
            self._min_period_ns = int(
                1e9 / max(gp("max_rate_hz").get_parameter_value().double_value, 0.1)
            )
            self._cameras = self._resolve_cameras()
            self._primary_id = next(iter(self._cameras))
            self._info_topics = parse_camera_entries(
                list(gp("camera_infos").get_parameter_value().string_array_value)
            )
            unknown = sorted(set(self._info_topics) - set(self._cameras))
            if unknown:
                from openral_core import ROSConfigError

                raise ROSConfigError(
                    f"camera_infos names cameras {unknown} that `cameras` does not configure"
                )
            self._camera_geometry = {}
            self._wiring = self._resolve_wiring()

            img_qos = QoSProfile(
                history=QoSHistoryPolicy.KEEP_LAST,
                depth=1,
                reliability=QoSReliabilityPolicy.BEST_EFFORT,
                durability=QoSDurabilityPolicy.VOLATILE,
            )
            out_qos = QoSProfile(
                history=QoSHistoryPolicy.KEEP_LAST,
                depth=5,
                reliability=QoSReliabilityPolicy.BEST_EFFORT,
                durability=QoSDurabilityPolicy.VOLATILE,
            )
            self._pub = self.create_publisher(
                PromptStamped, gp("output_topic").get_parameter_value().string_value, out_qos
            )
            # One subscription per camera. The primary camera runs the
            # continuous detect+publish leg ONLY for a `continuous` detector; an
            # `on_demand` locator caches frames but does not publish. Bind cid via
            # a default arg.
            self._subs = []
            for cid, topic in self._cameras.items():
                cb = (
                    self._make_primary_cb(cid)
                    if cid == self._primary_id and self._wiring.run_continuous_leg
                    else self._make_cache_cb(cid)
                )
                self._subs.append(self.create_subscription(Image, topic, cb, img_qos))
            for cid, topic in self._info_topics.items():
                self._subs.append(
                    self.create_subscription(CameraInfo, topic, self._make_info_cb(cid), img_qos)
                )
            status_topic = (
                gp("pause_continuous_on_action_status").get_parameter_value().string_value
            )
            if status_topic and self._wiring.run_continuous_leg:
                from action_msgs.msg import GoalStatus, GoalStatusArray
                from rclpy.qos import qos_profile_action_status_default

                live = (
                    GoalStatus.STATUS_ACCEPTED,
                    GoalStatus.STATUS_EXECUTING,
                    GoalStatus.STATUS_CANCELING,
                )

                def _on_status(msg: Any) -> None:
                    self._skill_live = any(st.status in live for st in msg.status_list)
                    # Which servers the pause waits on: a restarted one has a new gid and
                    # publishes no status until its first goal, so it must not hold it.
                    self._status_gids = self._status_publisher_gids()

                self._status_sub = self.create_subscription(
                    GoalStatusArray, status_topic, _on_status, qos_profile_action_status_default
                )
                self._subs.append(self._status_sub)
            if self._primary_id not in self._info_topics:
                self.get_logger().warning(
                    f"no camera_infos entry for {self._primary_id!r}: detections carry no image "
                    "frame or K, so the world-state lift projects through the manifest's "
                    f"SensorSpec {self._sensor_id!r} (a sim stand-in on real hardware)"
                )

            # locate_in_view service — only for `on_demand` detectors
            # and only if the IDL is built.
            self._srv = None
            if self._wiring.serve_on_demand:
                try:
                    from openral_msgs.srv import LocateInView

                    locate_service = (
                        self.get_parameter("locate_in_view_service")
                        .get_parameter_value()
                        .string_value
                    )
                    self._srv = self.create_service(
                        LocateInView,
                        locate_service,
                        self._on_locate_in_view,
                    )
                except ImportError:
                    self.get_logger().warning(
                        "openral_msgs/srv/LocateInView not built; locate_in_view service disabled"
                    )

            self.get_logger().info(
                f"ros_image_detector configured: cameras={self._cameras} "
                f"primary={self._primary_id!r} sensor_id={self._sensor_id}, "
                f"camera_infos={self._info_topics}, "
                f"mode={'on_demand' if self._wiring.serve_on_demand else 'continuous'}, "
                f"continuous_leg={'on' if self._wiring.run_continuous_leg else 'off'}, "
                f"locate_in_view={'on' if self._srv else 'off'}"
            )
            return TransitionCallbackReturn.SUCCESS

        @log_lifecycle_errors
        def on_activate(self, state: LifecycleState) -> TransitionCallbackReturn:
            """Build the detector backend and check its weights.

            The ONNX backend acquires its VRAM here, the others at the first detection.
            Weights this robot may not load fail the transition with the reason: left to
            the first detection, the node would be active and fail on every tick.
            """
            gp = self.get_parameter
            if self._detector is None:
                onnx_path = gp("onnx_path").get_parameter_value().string_value
                manifest_path = gp("manifest_path").get_parameter_value().string_value
                detector = self._build_detector(onnx_path, manifest_path)
                # The ONNX backend has no such method: it checks its file as it is built.
                check_weights = getattr(detector, "check_weights", None)
                if check_weights is not None:
                    check_weights()
                self._detector = detector  # only now: a retried activation checks again
                # The continuous leg stamps stable det_ids; the on-demand
                # locator (visibility queries) does not need identity.
                if self._wiring.run_continuous_leg and self._tracker is None:
                    from openral_core import DetectionTracker2D

                    self._tracker = DetectionTracker2D()
                initial_query = gp("query").get_parameter_value().string_value
                if initial_query and hasattr(self._detector, "set_query"):
                    self._detector.set_query(initial_query)
                # The detector_query retarget topic is wired only for an
                # `on_demand` locator — a `continuous` background producer is not
                # reasoner-retargetable even if its backend exposes set_query.
                if (
                    self._wiring.serve_on_demand
                    and hasattr(self._detector, "set_query")
                    and self._query_sub is None
                ):
                    self._query_sub = self.create_subscription(
                        String,
                        gp("query_topic").get_parameter_value().string_value,
                        self._on_query,
                        1,
                    )
            self.get_logger().info("ros_image_detector activated.")
            return super().on_activate(state)

        def on_deactivate(self, state: LifecycleState) -> TransitionCallbackReturn:
            """Release the detector backend — frees its (GPU) VRAM."""
            self._release_detector()
            self.get_logger().info("ros_image_detector deactivated (detector VRAM released).")
            return super().on_deactivate(state)

        def on_cleanup(self, state: LifecycleState) -> TransitionCallbackReturn:
            """Tear down the detector, publisher, subscriptions, and service."""
            del state
            self._release_detector()
            for sub in self._subs:
                self.destroy_subscription(sub)
            self._subs = []
            self._status_sub = None
            self._skill_live = False
            self._status_gids = frozenset()
            if self._query_sub is not None:
                self.destroy_subscription(self._query_sub)
                self._query_sub = None
            if self._srv is not None:
                self.destroy_service(self._srv)
                self._srv = None
            if self._pub is not None:
                self.destroy_publisher(self._pub)
                self._pub = None
            return TransitionCallbackReturn.SUCCESS

        def on_shutdown(self, state: LifecycleState) -> TransitionCallbackReturn:
            """Force cleanup."""
            return self.on_cleanup(state)

        def _release_detector(self) -> None:
            """Release the detector backend, freeing its VRAM.

            Best-effort + idempotent: a backend without ``close()`` (the ONNX
            path) or one whose teardown raises must not break the transition.
            """
            detector = self._detector
            self._detector = None
            if detector is None:
                return
            close = getattr(detector, "close", None)
            if callable(close):
                try:
                    close()
                except Exception as exc:  # reason: teardown must not raise from a lifecycle cb
                    self.get_logger().warning(f"detector close failed: {exc}")

        def _resolve_wiring(self) -> Any:
            """Resolve the detector-mode node wiring from the manifest.

            With a ``manifest_path``, the detector's ``mode`` selects continuous
            (publish leg) vs on-demand (locate_in_view service). The legacy ONNX
            path (no manifest) is a continuous background producer.
            """
            from openral_core.schemas import DetectorMode, RSkillManifest
            from openral_runner.backends.gstreamer.detector_factory import detector_node_wiring

            gp = self.get_parameter
            manifest_path = gp("manifest_path").get_parameter_value().string_value
            continuous_leg = gp("continuous_leg").get_parameter_value().string_value
            if manifest_path:
                manifest = RSkillManifest.from_yaml(manifest_path)
                if manifest.detector is not None:
                    return detector_node_wiring(
                        manifest.detector.mode, continuous_leg=continuous_leg
                    )
            return detector_node_wiring(DetectorMode.CONTINUOUS, continuous_leg=continuous_leg)

        def _resolve_cameras(self) -> dict[str, str]:
            """Resolve the camera-id -> topic map (camera-agnostic)."""
            gp = self.get_parameter
            return resolve_camera_topics(
                list(gp("cameras").get_parameter_value().string_array_value),
                primary_camera=gp("primary_camera").get_parameter_value().string_value,
                image_topic=gp("image_topic").get_parameter_value().string_value,
            )

        def _build_detector(self, onnx_path: str, manifest_path: str) -> Any:
            """Build the detector backend (manifest-driven, or legacy ONNX).

            Wrapped in ``phase_timer`` because this is where the detector
            acquires its VRAM — 0.9-1.3 GB per process on the SO-101 bench,
            enough that it is the reason that scene ships detector-off. It
            was the one GPU load on the deploy path with no start / 15 s
            heartbeat / done trace, so a slow or wedged detector build was
            indistinguishable from a slow bringup. `gpu_mb=True` puts the
            acquisition on the same footing as the VLA adapters' load phases.
            """
            from openral_rskill._diagnostics import phase_timer

            if manifest_path:
                from openral_core.schemas import RSkillManifest
                from openral_runner.backends.gstreamer.detector_factory import (
                    build_manifest_detector,
                )
                from openral_runner.backends.gstreamer.objects_detector import DetectorTier

                manifest = RSkillManifest.from_yaml(manifest_path)
                with phase_timer("build", prefix="detector", gpu_mb=True, model=str(manifest.name)):
                    # This node feeds system-memory BGR frames, which the zero-copy
                    # tier of a Jetson cannot read: never select a tier by platform.
                    detector, tier = build_manifest_detector(
                        manifest, onnx_path=onnx_path or None, tier=DetectorTier.CPU_ONNX
                    )
                self.get_logger().info(f"detector tier={tier.value} model={manifest.name}")
                return detector

            from openral_runner.backends.gstreamer.objects_detector import ObjectsDetector

            gp = self.get_parameter
            labels = [s for s in gp("labels").get_parameter_value().string_array_value if s]
            input_size = gp("input_size").get_parameter_value().integer_value
            with phase_timer("build", prefix="detector", gpu_mb=True, model="rtdetr-onnx"):
                return ObjectsDetector(
                    onnx_path,
                    labels=labels,
                    model_id=gp("model_id").get_parameter_value().string_value,
                    input_size=(input_size, input_size),
                    score_threshold=gp("score_threshold").get_parameter_value().double_value,
                )

        def _make_cache_cb(self, cid: str) -> Callable[[Any], None]:
            def _cb(msg: Any) -> None:
                self._cache_frame(cid, msg)

            return _cb

        def _make_primary_cb(self, cid: str) -> Callable[[Any], None]:
            def _cb(msg: Any) -> None:
                self._cache_frame(cid, msg)
                self._detect_and_publish(msg)

            return _cb

        def _make_info_cb(self, cid: str) -> Callable[[Any], None]:
            def _cb(msg: Any) -> None:
                self._on_camera_info(cid, msg)

            return _cb

        def _on_camera_info(self, cid: str, msg: Any) -> None:
            """Cache the driver's frame + K for ``cid`` (unusable -> not cached, logged)."""
            from openral_core import ROSConfigError

            try:
                self._camera_geometry[cid] = camera_geometry_from_info(msg)
            except ROSConfigError as exc:
                self._log_throttled("warning", f"camera_info({cid}) unusable: {exc}")

        def _stamp_camera(self, cid: str, md: Any) -> Any:
            """Attach ``cid``'s live frame + K to ``md`` when its CameraInfo has arrived."""
            return stamp_camera_geometry(md, self._camera_geometry.get(cid))

        def _cache_frame(self, cid: str, msg: Any) -> None:
            try:
                bgr, w, h = image_to_bgr_bytes(msg)
            except ImageConvertError as exc:
                self.get_logger().warning(
                    f"camera {cid!r}: dropping {msg.encoding!r} frame: {exc}",
                    throttle_duration_sec=5.0,
                )
                return
            history = self._frames.get(cid)
            if history is None:
                history = new_locate_frame_history()
                self._frames[cid] = history
            history.append((image_source_stamp_ns(msg), bgr, w, h))

        def _on_query(self, msg: Any) -> None:
            """Retarget the continuous open-vocab leg from a std_msgs/String."""
            if self._detector is None:
                return
            query = msg.data.strip()
            if not query:
                return
            try:
                self._detector.set_query(query)
                self.get_logger().info(f"detector query set to {query!r}")
            except Exception as exc:  # best-effort; a bad query must not crash perception
                self.get_logger().warning(f"set_query({query!r}) failed: {exc}")

        def _apply_env_log_level(self) -> None:
            """Honour ``OPENRAL_DETECTOR_LOG_LEVEL`` to make DEBUG visible on demand.

            The default ROS console level (INFO) hides the continuous leg's
            per-publish DEBUG line. Setting the env var to ``debug`` before
            ``openral deploy sim`` (whose launch propagates the environment to
            every node) raises this node's logger so those lines show, without a
            ``--ros-args --log-level`` the wrapped launch can't easily inject.
            """
            import os

            from rclpy.logging import LoggingSeverity, set_logger_level

            level_name = normalize_log_level(os.environ.get(DETECTOR_LOG_LEVEL_ENV, ""))
            if level_name is None:
                return
            set_logger_level(self.get_logger().name, LoggingSeverity[level_name])
            self.get_logger().info(
                f"detector logger level set to {level_name} via {DETECTOR_LOG_LEVEL_ENV}"
            )

        def _log_throttled(self, level: str, message: str) -> None:
            """Emit ``message`` at ``level``, throttled to once every few seconds.

            A persistent state — a per-frame detect crash, or a long quiet
            stretch — would otherwise log at the camera rate; the throttle keeps
            it to one line every ``throttle_duration_sec``.
            """
            log = self.get_logger()
            {"warning": log.warning, "info": log.info, "debug": log.debug}[level](
                message, throttle_duration_sec=5.0
            )

        def _detect_and_publish(self, msg: Any) -> None:
            if self._detector is None:  # inactive (VRAM released)
                return
            if self._skill_live:
                # A skill is running. Unless the action server that reported it is gone (the
                # runner died mid-goal, maybe already restarted): no status will ever clear
                # the flag, so clear it here.
                if self._status_sub is None or (self._status_gids & self._status_publisher_gids()):
                    return
                self._skill_live = False
                self.get_logger().warning(
                    "continuous leg resumed: the paused-on action's status publisher is gone"
                )
            now_ns = self.get_clock().now().nanoseconds
            if now_ns - self._last_tick_ns < self._min_period_ns:
                return
            frame = select_locate_frame(self._frames.get(self._primary_id, ()), 0)
            if frame is None:
                return
            _, bgr, w, h = frame
            # Every tick spends the period, also one that sees nothing or fails: max_rate_hz
            # caps detector passes, not publishes (a quiet scene or a failing load must not
            # run the model on every camera frame).
            self._last_tick_ns = now_ns
            # Best-effort producer: one bad frame must not kill the leg — but it
            # must never fail SILENTLY. The real detector publishes nothing when it
            # sees nothing, so a swallowed detect() crash (e.g. a CUDA
            # OOM under VLA co-residency) is invisible on /openral/perception/objects
            # — identical to a quiet scene. classify_continuous_tick raises that
            # crash to WARNING and logs a quiet-scene liveness heartbeat at INFO so
            # the leg is observable without changing what lands on the bus (issue
            # #12 / CLAUDE.md §1.4).
            try:
                md = self._detector.detect(bgr, w, h, self._sensor_id)
            except Exception as exc:  # surfaced at WARNING below, never swallowed
                level, message = classify_continuous_tick(error=exc, detection_count=None)
                self._log_throttled(level, message)
                return
            level, message = classify_continuous_tick(
                error=None, detection_count=None if md is None else len(md.detections)
            )
            self._log_throttled(level, message)
            if md is None:
                return
            # Stamp a stable per-camera det_id on each detection so the
            # reasoner can enumerate + de-duplicate objects (and the lift can carry
            # the id into 3D). Only the continuous leg tracks identity.
            if self._tracker is not None:
                md = md.model_copy(update={"detections": self._tracker.assign(list(md.detections))})
            md = self._stamp_camera(self._primary_id, md)
            out = PromptStamped()
            out.header.stamp = msg.header.stamp
            out.header.frame_id = self._sensor_id
            out.text = f"{len(md.detections)} objects"
            out.metadata_json = md.model_dump_json()
            self._pub.publish(out)

        def _status_publisher_gids(self) -> frozenset[tuple[int, ...]]:
            """The gids of the paused-on action status topic's current publishers."""
            if self._status_sub is None:
                return frozenset()
            infos = self.get_publishers_info_by_topic(self._status_sub.topic_name)
            return frozenset(tuple(info.endpoint_gid) for info in infos)

        def _on_locate_in_view(self, request: Any, response: Any) -> Any:
            """Service: one-shot 'is X in camera Y right now?'."""
            query = request.query.strip()
            camera = request.camera.strip() or self._primary_id
            response.camera = camera
            response.source_stamp_ns = 0
            response.failure_reason = ""
            requested_stamp_ns = int(getattr(request, "source_stamp_ns", 0))
            # Echo which locator answered (the request's selector, or
            # this node's own id when the caller left it empty).
            own_id = self.get_parameter("detector_id").get_parameter_value().string_value
            response.detector = request.detector.strip() or own_id
            if self._detector is None:  # inactive (VRAM released)
                response.found = False
                response.metadata_json = ""
                response.failure_reason = "detector_inactive"
                return response
            history = self._frames.get(camera)
            frame = select_locate_frame(history or (), requested_stamp_ns)
            if frame is None:
                response.found = False
                response.metadata_json = ""
                response.failure_reason = locate_frame_failure_reason(
                    history or (), requested_stamp_ns
                )
                self.get_logger().warning(
                    f"locate_in_view: source frame unavailable camera={camera!r} "
                    f"requested_stamp_ns={requested_stamp_ns} (known: {sorted(self._frames)})"
                )
                return response
            source_stamp_ns, bgr, w, h = frame
            response.source_stamp_ns = source_stamp_ns
            # #418: the caller's region of interest (normalised), detected on that crop and
            # answered in full-frame pixels; none (or empty) = the whole frame.
            crop = crop_bgr(bgr, w, h, list(getattr(request, "roi_norm_xyxy", ()) or ()))
            src, sw, sh, ox, oy = crop if crop is not None else (bgr, w, h, 0, 0)
            try:
                floor = float(getattr(request, "min_score", 0.0) or 0.0)
                if query and hasattr(self._detector, "detect_with_query"):
                    md = (
                        self._detector.detect_with_query(
                            src, sw, sh, self._sensor_id, query, score_threshold=floor
                        )
                        if floor > 0.0 and _takes_score_threshold(self._detector)
                        else self._detector.detect_with_query(src, sw, sh, self._sensor_id, query)
                    )
                else:
                    md = self._detector.detect(src, sw, sh, self._sensor_id)
                if md is not None and crop is not None:
                    md = uncrop_metadata(md, ox, oy, w, h)
            except Exception as exc:  # best-effort; never crash the service
                self.get_logger().warning(f"locate_in_view detect failed: {exc}")
                response.found = False
                response.metadata_json = ""
                response.failure_reason = _locate_exception_reason(exc)
                return response
            if md is None or not md.detections:
                response.found = False
                response.metadata_json = ""
            else:
                response.found = True
                response.metadata_json = self._stamp_camera(camera, md).model_dump_json()
            self.get_logger().info(
                f"locate_in_view: query={query!r} camera={camera!r} found={response.found}"
                f" crop={None if crop is None else (ox, oy, sw, sh)}"
            )
            return response

    return RosImageObjectDetectorNode


def make_detector_node(node_name: str = "openral_ros_image_detector") -> Any:
    """Construct the real detector lifecycle node (ROS imports happen here).

    Args:
        node_name: ROS node name.

    Returns:
        An un-configured ``RosImageObjectDetectorNode``.
    """
    return _detector_node_class()(node_name)


def main(args: Any = None) -> None:
    """Entry point: init ROS, spin the detector node, shut down cleanly."""
    import rclpy
    from rclpy.executors import ExternalShutdownException

    rclpy.init(args=args)
    node = make_detector_node()
    try:
        try:
            rclpy.spin(node)
        except (KeyboardInterrupt, ExternalShutdownException):
            pass  # context already shut down by the SIGINT handler
        finally:
            node.destroy_node()
    finally:
        rclpy.try_shutdown()  # idempotent — no-op if context already shut down


if __name__ == "__main__":
    main()
