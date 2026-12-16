r"""openral_world_state object-tracker lifecycle node (issue #418, WP D1).

Wraps ``openral_world_state.object_tracker.TrackerSession`` (all decisions live there) and
owns the wire:

* **Inputs.** Per configured camera: metric depth + its ``CameraInfo`` + the robot
  self-filter's ``robot_mask`` (``camera_topic(<cam>, DEPTH_IMAGE | DEPTH_CAMERA_INFO |
  ROBOT_MASK)``); ``/openral/world_voxels`` (grid + ``source_stamp``); ``/joint_states``;
  tf2 (``T_base<-cam`` at the depth stamp); the live ``/openral/grasp_declaration`` /
  ``/openral/place_declaration``; ``/openral/grasp_events`` (the HAL trigger's ATTACH /
  REGRASP / DETACH); ``/openral/safe_action`` (the approved gripper command: the
  tracker derives its own stalled-jaw ATTACH from it, ``JawStallDetector``; on a
  ``gripper_sign_only`` scene ``/openral/applied_jaw``, the HAL's applied jaw record, in its place).
* **Frames.** The last ``_DEPTH_KEPT`` depth frames wait (wall) at most ``_MASK_TF_WAIT_S``
  for the mask with their exact stamp and for tf at that stamp; the newest frame that has
  both is fed (older ones are dropped). One that still lacks either after the wait is fed for
  **ageing only** (design step 0) — never fitted. Waiting on the newest frame alone starved
  the loop whenever the mask lagged more than one depth period (restock's head camera).
* **Requests.** ``TrackerOutput.requests`` (at most one in flight; the core rate-caps) go
  to ``LocateInView`` (``locate_service``; the captured depth stamp is required, and
  camera/stamp mismatches discard boxes and become bounded query refusals) or
  ``SegmentInView`` (``DEFAULT_SEGMENT_SERVICE``: box prompt plus the prompt pixel back-projected
  through the frame's own depth, in the depth optical frame); every returned mask must
  echo that camera and match its exact depth stamp and optical frame before it is decoded.
  The answer is fed back with the frame it was issued on.
* **Outputs.** ``/openral/tracked_objects`` (``TrackedObjectSet``; RELIABLE, VOLATILE,
  KEEP_LAST 1) on every change and as a ``_HEARTBEAT_HZ`` heartbeat. The node also owns
  ``/openral/attachment_state`` (RELIABLE, TRANSIENT_LOCAL, KEEP_LAST 1): every hand's
  binding plus the live declarations (dispatch never measures a region; the HAL producers
  are gated off) with the regions the tracker measures: the grasp declaration's
  ``workspace_box`` as ``workspace_region`` while the tracker's own grid confirms it
  (``TrackerSession.workspace_region``, the producer's rule), the place declaration's
  ``region`` (``TrackerSession.place_region``: a declared ``place_zones_json`` zone the
  declaration names, a fixed-frame (``map`` / ``odom``) one re-expressed in the grid frame
  through tf2 at the grid's stamp; in ``on`` also a tracked destination) and, in
  ``tracking`` only, the grasp declaration's ``region`` (``TrackerSession.grasp_region``:
  the one target track's box while it lies wholly inside the declared ``search_box`` and
  within the declaration's size caps, never the ``search_box`` itself; ``on``'s exemption
  provider keys on track ids instead and gets none). Heartbeated only
  while joint states are fresh.
* **Revisions** are seeded from wall time (ns) at every activate plus the store's own
  counter, so they never regress across a node restart or re-activation (the kernel
  refuses a regressing ``tracked_objects`` revision, and the aggregator a regressing
  attachment revision).

``tracking`` / ``on`` are sim-only until Safety-WG review: the node refuses both unless
``hal_mode:=sim`` is set explicitly; unset means ``real``, as in the kernel (the CLI and the
launch refuse first).

Usage::

    ros2 run openral_world_state object_tracker_node --ros-args \\
        -p robot_yaml:=robots/so101_follower/robot.yaml -p mode:=tracking \\
        -p cameras:="['top']" -p grounding_wait_s:=8.0 -p cell_m:=0.015
"""

from __future__ import annotations

import copy
import json
import logging
import time
from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import structlog
from numpy.typing import NDArray
from openral_core import (
    IntrinsicsPinhole,
    ObjectQueryEvidence,
    ObjectsMetadata,
    ObjectSurfaceModelConfig,
    PlaceRegion,
    USDObjectCatalog,
)
from openral_core.exceptions import ROSConfigError
from openral_core.tracking_thresholds import load_tracking_thresholds
from openral_world_state.object_tracker.catalog import CatalogDeclarations
from openral_world_state.object_tracker.commands import SourceClock, jaw_commands
from openral_world_state.object_tracker.grounding import QueryEscalation, StandingQuery
from openral_world_state.object_tracker.heartbeat import StarvationFill

log = logging.getLogger(__name__)
slog = structlog.get_logger(__name__)

__all__ = [
    "backproject_pixel",
    "detector_boxes",
    "escalation_evidence",
    "image_array",
    "intrinsics_from_info",
    "main",
    "pick_depth_frame",
    "pick_masks",
]

#: ``SegmentInView`` server the HAL's vision bridge also calls.
DEFAULT_SEGMENT_SERVICE = "/openral/perception/segment_in_view"
#: Wall seconds a depth frame waits for its robot mask and tf before it is used for ageing only.
#: *Calibration point*: the self-filter's mask trails its depth frame by more than 0.3 s wall
#: on a slow sim (Spark restock, 2026-10-24: every head-camera frame aged at 0.3 s).
_MASK_TF_WAIT_S = 1.0
#: Depth frames per camera kept waiting for their mask (newest wins among the complete ones).
_DEPTH_KEPT = 4
#: ``tracked_objects`` (and, while joint states are fresh, ``attachment_state``) heartbeat.
_HEARTBEAT_HZ = 2.0
#: Frame loop.
_PROCESS_HZ = 15.0
#: No joint state for this long (node clock): the ``attachment_state`` heartbeat stops.
_ATTACHMENT_EVIDENCE_TIMEOUT_S = 1.0
_NS = 1_000_000_000
_FAILURE_REASON_MAX = 128
#: Robot masks kept per camera while their depth frame waits.
_MASKS_KEPT = 8
#: A request issued without its frame's source stamp is refused with this reason.
_STAMP_MISSING = {
    "locate_in_view": "locate_source_stamp_missing",
    "segment_in_view": "segment_request_stamp_missing",
}


_CONTRAST_LABELS = load_tracking_thresholds().tracker.locate_contrast_labels


def decode_instance_cells(
    object_ids: Sequence[str], counts: Sequence[int], cells: Sequence[int]
) -> dict[str, frozenset[tuple[int, int, int]]] | None:
    """Per-track cells of an ``openral_msgs/InstanceCells``, or ``None`` if its counts are off.

    Example:
        >>> d = decode_instance_cells(["trk:1", "trk:2"], [1, 2], [0, 0, 0, 1, 2, 3, 4, 5, 6])
        >>> {k: sorted(v) for k, v in d.items()}
        {'trk:1': [(0, 0, 0)], 'trk:2': [(1, 2, 3), (4, 5, 6)]}
        >>> decode_instance_cells(["trk:1"], [2], [0, 0, 0]) is None
        True
    """
    if len(counts) != len(object_ids) or 3 * sum(counts) != len(cells):
        return None
    it = iter(int(v) for v in cells)
    flat = list(zip(it, it, it, strict=True))
    out: dict[str, frozenset[tuple[int, int, int]]] = {}
    start = 0
    for oid, n in zip(object_ids, counts, strict=True):
        out[str(oid)] = frozenset(flat[start : start + n])
        start += n
    return out


def image_array(msg: Any) -> NDArray[Any]:  # reason: duck-typed sensor_msgs/Image
    """Decode a ``sensor_msgs/Image``: ``(H, W)`` metres or ``mono8``, or ``(H, W, 3)`` RGB.

    ``32FC1`` (metres) and ``16UC1`` (millimetres) become float64 metres (``0`` stays the
    REP-118 "no return"); ``mono8`` stays ``uint8``; ``rgb8`` / ``bgr8`` / ``rgba8`` /
    ``bgra8`` become ``uint8`` RGB (alpha dropped). Row padding (``step``) is honoured.

    Raises:
        ROSConfigError: On another encoding or a payload shorter than ``step * height``.

    Example:
        >>> from types import SimpleNamespace
        >>> m = SimpleNamespace(
        ...     encoding="16UC1", height=1, width=2, step=4, data=bytes([232, 3, 0, 0])
        ... )
        >>> image_array(m).tolist()
        [[1.0, 0.0]]
        >>> m = SimpleNamespace(encoding="bgra8", height=1, width=1, step=8, data=bytes(range(8)))
        >>> image_array(m).tolist()
        [[[2, 1, 0]]]
    """
    kinds = {
        "32FC1": ("<f4", 1, 1.0), "16UC1": ("<u2", 1, 1e-3), "mono8": ("u1", 1, None),
        "rgb8": ("u1", 3, None), "bgr8": ("u1", 3, None),
        "rgba8": ("u1", 4, None), "bgra8": ("u1", 4, None),
    }  # fmt: skip
    kind = kinds.get(str(msg.encoding))
    if kind is None:
        raise ROSConfigError(f"image_array: unsupported encoding {msg.encoding!r}.")
    dtype, ch, scale = kind
    h, w, step = int(msg.height), int(msg.width), int(msg.step)
    raw = np.frombuffer(bytes(msg.data), dtype=np.uint8)
    if raw.size < step * h:
        raise ROSConfigError(f"image_array: {raw.size} bytes for {h} rows of {step}.")
    item = np.dtype(dtype).itemsize
    rows = raw[: step * h].reshape(h, step)[:, : w * item * ch]
    arr = (
        np.ascontiguousarray(rows).view(dtype).reshape(h, w, ch)
        if ch > 1
        else (np.ascontiguousarray(rows).view(dtype).reshape(h, w))
    )
    if ch > 1:
        rgb = arr[..., [2, 1, 0]] if str(msg.encoding).startswith("bgr") else arr[..., :3]
        return np.ascontiguousarray(rgb)
    return arr.copy() if scale is None else arr.astype(np.float64) * scale


def intrinsics_from_info(msg: Any) -> IntrinsicsPinhole:  # reason: duck-typed CameraInfo
    """The driver's live pinhole ``K`` (never the manifest's nominal one).

    Example:
        >>> from types import SimpleNamespace
        >>> k = [500.0, 0, 320, 0, 500.0, 240, 0, 0, 1]
        >>> intrinsics_from_info(SimpleNamespace(width=640, height=480, k=k)).cx
        320.0
    """
    k = [float(v) for v in msg.k]
    return IntrinsicsPinhole(
        width=int(msg.width), height=int(msg.height), fx=k[0], fy=k[4], cx=k[2], cy=k[5]
    )


def _bbox_iou(mask: NDArray[np.bool_], box: tuple[float, float, float, float]) -> float:
    """IoU of ``mask``'s pixel bounding rectangle with ``box`` (``x0, y0, x1, y1``)."""
    rows, cols = np.nonzero(mask)
    mx0, my0, mx1, my1 = cols.min(), rows.min(), cols.max() + 1, rows.max() + 1
    ix = max(0.0, min(mx1, box[2]) - max(mx0, box[0]))
    iy = max(0.0, min(my1, box[3]) - max(my0, box[1]))
    inter = ix * iy
    union = (mx1 - mx0) * (my1 - my0) + (box[2] - box[0]) * (box[3] - box[1]) - inter
    return float(inter / union) if union > 0 else 0.0


def pick_masks(
    masks: Sequence[NDArray[np.bool_]],
    box_xyxy: tuple[float, float, float, float] | None,
    within_xyxy: tuple[float, float, float, float] | None = None,
    *,
    inside_fraction: float = 0.9,
) -> list[NDArray[np.bool_]]:
    """The segmenter's qualifying nested candidates, best first, for a **containing** fit.

    With a box prompt (a detector's box, or a track's projected box) the candidates at
    least ``inside_fraction`` inside it, the one whose own rectangle matches the box best
    first: the detector already said how far the object reaches, and SAM's nested
    candidates are a subpart, the object and the object spilled onto what it stands on.
    Without one, the candidates inside ``within_xyxy`` (a map seed's rectangle) or all of
    them, largest first (a subpart under-contains). The tracker falls back to the next
    candidate only when one cannot be fitted or splits on the map. *Calibration point:*
    ``inside_fraction``.

    Example:
        >>> a = np.zeros((8, 8), bool)
        >>> a[3:5, 3:5] = True
        >>> b = np.ones((8, 8), bool)
        >>> [int(m.sum()) for m in pick_masks([a, b], None)]
        [64, 4]
        >>> [int(m.sum()) for m in pick_masks([a, b], None, (3, 3, 5, 5))]
        [4]
        >>> [int(m.sum()) for m in pick_masks([b, a], (2, 2, 6, 6))]
        [4]
    """
    ok = [m for m in masks if m.any()]
    bound = box_xyxy if box_xyxy is not None else within_xyxy
    if bound is not None:
        x0, y0, x1, y1 = (round(v) for v in bound)
        ok = [
            m
            for m in ok
            if m[max(y0, 0) : max(y1, 0), max(x0, 0) : max(x1, 0)].sum()
            >= inside_fraction * m.sum()
        ]
    if box_xyxy is not None:
        return sorted(ok, key=lambda m: -_bbox_iou(m, box_xyxy))
    return sorted(ok, key=lambda m: -int(m.sum()))


def backproject_pixel(
    depth_m: NDArray[np.float64], k: IntrinsicsPinhole, uv: tuple[float, float], *, win: int = 2
) -> tuple[float, float, float] | None:
    """The optical-frame point under pixel ``uv``: median valid depth in a ``2*win+1`` window.

    Example:
        >>> k = IntrinsicsPinhole(width=4, height=4, fx=2.0, fy=2.0, cx=2.0, cy=2.0)
        >>> backproject_pixel(np.full((4, 4), 1.0), k, (3.0, 2.0))
        (0.5, 0.0, 1.0)
    """
    u, v = round(uv[0]), round(uv[1])
    h, w = depth_m.shape
    patch = depth_m[max(v - win, 0) : min(v + win + 1, h), max(u - win, 0) : min(u + win + 1, w)]
    valid = patch[np.isfinite(patch) & (patch > 0.0)]
    if not valid.size:
        return None
    z = float(np.median(valid))
    return ((uv[0] - k.cx) * z / k.fx, (uv[1] - k.cy) * z / k.fy, z)


def detector_scores(metadata_json: str) -> tuple[float, ...]:
    """``LocateInView``'s detection scores, parallel to ``detector_boxes``.

    Example:
        >>> md = ObjectsMetadata(
        ...     sensor_id="top",
        ...     model_id="m",
        ...     frame_width=64,
        ...     frame_height=48,
        ...     detections=[{"label": "box", "confidence": 0.2, "bbox_xyxy": (1, 2, 3, 4)}],
        ... )
        >>> detector_scores(md.model_dump_json())
        (0.2,)
    """
    if not metadata_json:
        return ()
    md = ObjectsMetadata.model_validate(json.loads(metadata_json))
    return tuple(float(d.confidence) for d in md.detections)


def contrast_query(label: str, contrast: Sequence[str]) -> str:
    """``label`` and the contrast labels that share no word with it, for ``LocateInView``.

    Example:
        >>> contrast_query("orange", ["can", "box"])
        'orange, can, box'
        >>> contrast_query("soup can", ["can", "box"])
        'soup can, box'
        >>> contrast_query("orange, citrus", ["can", "orange peel"])
        'orange, citrus, can'
    """
    own = {w for name in _names(label) for w in name.split()}
    return ", ".join([label, *(c for c in contrast if not own & set(c.lower().split()))])


def own_detections(metadata_json: str, label: str, *, contrast: bool) -> str:
    """The locate reply's detections the tracker keeps for ``label``.

    With contrast labels (``contrast``) the reply names a class per box, so only ``label``'s
    are kept (``contrasted``). Without them every box is the query's: LocateAnything names a
    box by its ``<ref>`` text ("the orange") or, with none, by the whole query ("orange,
    citrus"), neither of them a name in ``label`` (review of #521).

    Example:
        >>> own_detections("", "orange", contrast=False)
        ''
    """
    if not contrast:
        return metadata_json
    from openral_world_state.object_tracker.tracker import LOW_PROMPT_SCORE

    return contrasted(metadata_json, label, LOW_PROMPT_SCORE)


def locate_query(label: str, *, contrast: bool) -> str:
    """The ``LocateInView`` query for ``label``: with the contrast labels only if ``contrast``.

    Contrast labels need a detector that names each box with one class of the prompt
    (OmDet, ``zeroshot_hf``). LocateAnything names an unlabelled box with the whole query
    (``locateanything_detector.py``), so with contrast on ``contrasted`` dropped every one.

    Example:
        >>> locate_query("stock object", contrast=False)
        'stock object'
        >>> locate_query("orange", contrast=True).startswith("orange, ")
        True
    """
    return contrast_query(label, _CONTRAST_LABELS) if contrast else label


def attachment_publish_step(
    changes: int | None,
    last_changes: int | None,
    view: tuple[int, int, int],
    last_view: tuple[int, int, int] | None,
    *,
    heartbeat: bool,
) -> tuple[bool, bool]:
    """``(bump the attachment revision, publish)`` for one ``/openral/attachment_state`` tick.

    The revision versions the attachment SET only (``changes``: the session's
    ``attachment_changes``; ``None`` after a station edge, which republishes anew). ``view`` is
    the rest of the message, republished under the same revision when it changes: the live
    grasp / place declarations and the grid stamp a declared place zone was last re-expressed
    at (a new grid moves the zone's box in the grid frame). The kernel reads a revision edge
    with no payload as a detach, retiring an armed grasp region (``"detached"``), and one with
    a payload as a new set, restarting its contact snapshot: a bump per grid (the zone) or per
    declaration retired every ``tracking`` pick's grasp allowance before contact (AMR aisle,
    2026-11-20).

    Example:
        >>> attachment_publish_step(1, 1, (2, 3, 20), (2, 3, 10), heartbeat=False)
        (False, True)
        >>> attachment_publish_step(2, 1, (2, 3, 10), (2, 3, 10), heartbeat=False)
        (True, True)
        >>> attachment_publish_step(1, 1, (2, 3, 10), (2, 3, 10), heartbeat=False)
        (False, False)
    """
    bump = changes != last_changes
    return bump, bump or heartbeat or view != last_view


def _names(label: str) -> set[str]:
    """The class names a comma-joined prompt asks for (label and synonyms), lower-cased.

    Example:
        >>> sorted(_names("Orange, citrus"))
        ['citrus', 'orange']
    """
    return {n.strip().lower() for n in label.split(",") if n.strip()}


def contrasted(metadata_json: str, label: str, low_score: float) -> str:
    """``label``'s detections only; one under ``low_score`` another label covers better is gone.

    A low-confidence identity must at least beat generic alternatives asked beside it
    (``contrast_query``); a confident one is kept as it is.

    Example:
        >>> def md(*d):
        ...     return ObjectsMetadata(
        ...         sensor_id="top",
        ...         model_id="m",
        ...         frame_width=64,
        ...         frame_height=48,
        ...         detections=list(d),
        ...     ).model_dump_json()
        >>> can = {"label": "can", "confidence": 0.4, "bbox_xyxy": (10, 10, 30, 30)}
        >>> weak = {"label": "orange", "confidence": 0.2, "bbox_xyxy": (11, 10, 30, 31)}
        >>> sure = {"label": "orange", "confidence": 0.35, "bbox_xyxy": (11, 10, 30, 31)}
        >>> far = {"label": "orange", "confidence": 0.2, "bbox_xyxy": (40, 30, 50, 40)}
        >>> [
        ...     d["confidence"]
        ...     for d in json.loads(contrasted(md(can, weak, far), "orange", 0.3))["detections"]
        ... ]
        [0.2]
        >>> len(json.loads(contrasted(md(can, sure), "orange", 0.3))["detections"])
        1
        >>> len(json.loads(contrasted(md(sure), "orange, citrus", 0.3))["detections"])
        1
    """
    if not metadata_json:
        return metadata_json
    md = ObjectsMetadata.model_validate(json.loads(metadata_json))

    def iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
        ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
        iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
        union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - ix * iy
        return ix * iy / union if union > 0 else 0.0

    # A detector labels each box with ONE class of the prompt ("orange" or "citrus" for
    # "orange, citrus"): every one of them is the query's.
    names = _names(label)
    others = [d for d in md.detections if d.label.strip().lower() not in names]
    keep = [
        d
        for d in md.detections
        if d.label.strip().lower() in names
        and (
            d.confidence >= low_score
            or not any(
                o.confidence > d.confidence and iou(o.bbox_xyxy, d.bbox_xyxy) > 0.5 for o in others
            )
        )
    ]
    return md.model_copy(update={"detections": keep}).model_dump_json()


def detector_boxes(
    metadata_json: str, k: IntrinsicsPinhole
) -> tuple[tuple[float, float, float, float], ...]:
    """``LocateInView``'s ``ObjectsMetadata`` boxes, rescaled to the depth raster ``k``.

    Example:
        >>> md = ObjectsMetadata(
        ...     sensor_id="top",
        ...     model_id="m",
        ...     frame_width=640,
        ...     frame_height=480,
        ...     detections=[{"label": "orange", "confidence": 0.9, "bbox_xyxy": (64, 48, 128, 96)}],
        ... )
        >>> k = IntrinsicsPinhole(width=320, height=240, fx=1.0, fy=1.0, cx=1.0, cy=1.0)
        >>> detector_boxes(md.model_dump_json(), k)
        ((32.0, 24.0, 64.0, 48.0),)
    """
    if not metadata_json:
        return ()
    md = ObjectsMetadata.model_validate(json.loads(metadata_json))
    sx, sy = k.width / md.frame_width, k.height / md.frame_height
    return tuple(
        (b[0] * sx, b[1] * sy, b[2] * sx, b[3] * sy) for b in (d.bbox_xyxy for d in md.detections)
    )


def _resize_nearest(mask: NDArray[np.bool_], shape: tuple[int, ...]) -> NDArray[np.bool_]:
    """``mask`` on a ``shape`` raster by nearest neighbour (a registered RGB/depth pair)."""
    if mask.shape == shape:
        return mask
    rows = (np.arange(shape[0]) * mask.shape[0] // shape[0]).astype(int)
    cols = (np.arange(shape[1]) * mask.shape[1] // shape[1]).astype(int)
    return np.asarray(mask[np.ix_(rows, cols)], dtype=np.bool_)


@dataclass
class _Camera:
    """One tracked camera's latest inputs."""

    name: str
    info: IntrinsicsPinhole | None = None
    # (depth msg, monotonic receive time), oldest first.
    pending: deque[tuple[Any, float]] = field(default_factory=lambda: deque(maxlen=_DEPTH_KEPT))
    masks: dict[int, NDArray[np.uint8]] = field(default_factory=dict)


def pick_depth_frame(
    received_s: Sequence[float],
    ready: Callable[[int], bool],
    now_s: float,
    wait_s: float,
) -> int | None:
    """Which waiting depth frame to feed now (issue #418), or ``None`` to keep waiting.

    ``received_s`` are the frames' wall receive times, oldest first; ``ready(i)`` says frame
    ``i`` has its robot mask and tf. The newest ready frame wins (the caller drops it and every
    older one). With none ready, the oldest is fed for ageing only once it has waited
    ``wait_s``. A mask that trails by more than one depth period then still pairs with its
    frame, where waiting on the newest frame alone was reset by every new one.

    Example:
        >>> pick_depth_frame([0.0, 0.1, 0.2], lambda i: i == 1, 0.25, 1.0)
        1
        >>> pick_depth_frame([0.0, 0.1], lambda i: False, 0.5, 1.0) is None
        True
        >>> pick_depth_frame([0.0, 0.1], lambda i: False, 1.0, 1.0)
        0
    """
    for i in range(len(received_s) - 1, -1, -1):
        if ready(i):
            return i
    if received_s and now_s - received_s[0] >= wait_s:
        return 0
    return None


def escalation_evidence(
    escalation: QueryEscalation,
    query: StandingQuery,
    attempts: int,
    *,
    workspace: PlaceRegion | None = None,
) -> ObjectQueryEvidence:
    """The typed failure evidence for one tracker escalation (issue #418 Addendum G).

    ``waited_s`` is the source time since the query's current search started; ``attempts``
    the detection requests the node issued for it. Recent refusal observations and the
    declared grasp workspace travel with the failure for bounded reasoner recovery.

    Example:
        >>> from openral_core import ObjectQuery, ObjectQueryStatus
        >>> q = StandingQuery(
        ...     "grasp:obj:orange@1",
        ...     "0",
        ...     ObjectQuery(label="orange", count="one", role="target"),
        ...     "obj:orange@1",
        ...     ObjectQueryStatus.EXHAUSTED,
        ...     since_ns=0,
        ... )
        >>> e = QueryEscalation("exhausted", q.goal_id, "0", "orange", None, 60 * _NS)
        >>> escalation_evidence(e, q, 9).waited_s
        60.0
    """
    reason = "no_usable_observation"
    if query.observations:
        reason = query.observations[-1].reason
        if reason == "locate_found_nothing":
            reason = "object_not_found"
    return ObjectQueryEvidence(
        escalation=escalation.kind,
        goal_id=escalation.goal_id,
        query_id=escalation.query_id,
        label=escalation.label,
        role=query.query.role,
        waited_s=max(0.0, (escalation.stamp_ns - query.since_ns) / _NS),
        attempts=attempts,
        reason=reason,
        invocation_id=query.invocation_id,
        workspace=workspace,
        observations=query.observations[-8:],
        last_seen=escalation.last_seen,
    )


def _stamp_ns(stamp: Any) -> int:  # reason: builtin_interfaces/Time
    return int(stamp.sec) * _NS + int(stamp.nanosec)


def _service_failure_reason(prefix: str, exc: Exception) -> str:
    detail = " ".join(str(exc).split())
    detail = "".join(char if char.isascii() and char.isprintable() else "?" for char in detail)
    return f"{prefix}:{type(exc).__name__}:{detail}"[:_FAILURE_REASON_MAX]


def _locate_source_stamp_failure_reason(requested_ns: int, actual_ns: int) -> str:
    """Require a nonzero LocateInView response stamp to match the tracker frame."""
    if requested_ns <= 0 or actual_ns <= 0:
        return "locate_source_stamp_missing"
    if requested_ns != actual_ns:
        return "locate_source_stamp_mismatch"
    return ""


def _response_camera_failure_reason(service: str, requested: str, actual: str) -> str:
    """Require a service response to echo the camera selected by the tracker."""
    if not actual.strip():
        return f"{service}_camera_missing"
    if actual.strip() != requested.strip():
        return f"{service}_camera_mismatch"
    return ""


def _segment_response_failure_reason(  # noqa: PLR0911, PLR0912  # reason: ordered fail-closed checks
    requested_camera: str, requested_stamp_ns: int, requested_frame_id: str, response: Any
) -> str:
    """Reject a segment response unless every mask names the requested source frame."""
    server_reason = str(getattr(response, "failure_reason", "") or "").strip()
    if server_reason:
        return server_reason[:_FAILURE_REASON_MAX]
    if not bool(getattr(response, "ok", False)):
        return "segment_not_ok"
    camera_reason = _response_camera_failure_reason(
        "segment", requested_camera, str(getattr(response, "camera", "") or "")
    )
    if camera_reason:
        return camera_reason
    if requested_stamp_ns <= 0:
        return "segment_request_stamp_missing"
    expected_frame = requested_frame_id.strip()
    if not expected_frame:
        return "segment_request_frame_missing"
    masks = tuple(getattr(response, "masks", ()) or ())
    if not masks:
        return "segment_masks_missing"
    for mask in masks:
        header = getattr(mask, "header", None)
        if header is None:
            return "segment_mask_header_missing"
        stamp = getattr(header, "stamp", None)
        if stamp is None:
            return "segment_mask_stamp_missing"
        actual_stamp_ns = _stamp_ns(stamp)
        if actual_stamp_ns <= 0:
            return "segment_mask_stamp_missing"
        if actual_stamp_ns != requested_stamp_ns:
            return "segment_mask_stamp_mismatch"
        actual_frame = str(getattr(header, "frame_id", "") or "").strip()
        if not actual_frame:
            return "segment_mask_frame_missing"
        if actual_frame != expected_frame:
            return "segment_mask_frame_mismatch"
    return ""


def main() -> None:
    """Entry point for ``ros2 run openral_world_state object_tracker_node``."""
    import rclpy
    from openral_observability import configure_observability
    from rclpy.executors import ExternalShutdownException, MultiThreadedExecutor

    configure_observability(service_name="openral.object_tracker")
    rclpy.init()
    node = make_object_tracker_node()
    try:
        try:
            # Two threads: the callback group of the heartbeat fill runs beside a long fit.
            executor = MultiThreadedExecutor(num_threads=2)
            executor.add_node(node)
            executor.spin()
        except (KeyboardInterrupt, ExternalShutdownException):
            pass  # context already shut down by the SIGINT handler
        finally:
            node.destroy_node()
    finally:
        rclpy.try_shutdown()


def make_object_tracker_node() -> Any:  # reason: rclpy node, untyped
    """Build the lifecycle node (class defined here so the module imports without rclpy)."""
    from geometry_msgs.msg import Point
    from openral_core import (
        GraspDeclaration,
        ObjectQuery,
        PlaceDeclaration,
        PlaceZone,
        RobotDescription,
        camera_topic,
    )
    from openral_core.geometry import homogeneous_from_quat_xyz
    from openral_core.perception_geometry import lattice_from_msg
    from openral_core.schemas import CameraTopicKind
    from openral_msgs.msg import ActionChunk as ActionChunkMsg
    from openral_msgs.msg import AttachedCollisionObject as AttachedMsg
    from openral_msgs.msg import AttachedCollisionPrimitive as PrimitiveMsg
    from openral_msgs.msg import AttachmentState as AttachmentStateMsg
    from openral_msgs.msg import GraspDeclaration as GraspDeclarationMsg
    from openral_msgs.msg import GraspEvent as GraspEventMsg
    from openral_msgs.msg import ObjectQuery as ObjectQueryMsg
    from openral_msgs.msg import OccupancyVoxels
    from openral_msgs.msg import PlaceDeclaration as PlaceDeclarationMsg
    from openral_msgs.msg import TrackedObject as TrackedObjectMsg
    from openral_msgs.msg import TrackedObjectSet as TrackedObjectSetMsg
    from openral_msgs.srv import LocateInView, SegmentInView
    from openral_observability import FailureBusPublisher, FailureSource, world_state_span
    from openral_observability import semconv as _semconv
    from openral_observability.failure_bus import (
        KIND_OBJECT_QUERY,
        SEVERITY_FAIL,
        SEVERITY_WARN,
    )
    from openral_world_state.object_tracker import (
        CameraFrame,
        TrackerRequest,
        TrackerResult,
        carrier_boxes_by_frame,
        with_carrier_boxes,
    )
    from openral_world_state.object_tracker.session import (
        RELEASE_DWELL_S,
        RELEASED_CLEAR_TIMEOUT_S,
        GraspEventKind,
        TrackerSession,
        TrackingMode,
    )
    from openral_world_state.object_tracker.tracker import TrackerParams
    from pydantic import TypeAdapter
    from rclpy.lifecycle import LifecycleNode, TransitionCallbackReturn
    from rclpy.qos import QoSDurabilityPolicy, QoSProfile, QoSReliabilityPolicy
    from rclpy.time import Time
    from sensor_msgs.msg import CameraInfo, Image, JointState
    from std_msgs.msg import Bool as BoolMsg
    from std_msgs.msg import String as StringMsg

    sensor_qos = QoSProfile(
        reliability=QoSReliabilityPolicy.BEST_EFFORT,
        durability=QoSDurabilityPolicy.VOLATILE,
        depth=5,
    )
    reliable_1 = QoSProfile(
        reliability=QoSReliabilityPolicy.RELIABLE, durability=QoSDurabilityPolicy.VOLATILE, depth=1
    )
    latched_1 = QoSProfile(
        reliability=QoSReliabilityPolicy.RELIABLE,
        durability=QoSDurabilityPolicy.TRANSIENT_LOCAL,
        depth=1,
    )
    events_qos = QoSProfile(
        reliability=QoSReliabilityPolicy.RELIABLE,
        durability=QoSDurabilityPolicy.VOLATILE,
        depth=10,
    )
    kinds = {
        GraspEventMsg.KIND_ATTACH: GraspEventKind.ATTACH,
        GraspEventMsg.KIND_REGRASP: GraspEventKind.REGRASP,
        GraspEventMsg.KIND_DETACH: GraspEventKind.DETACH,
    }

    class ObjectTrackerNode(LifecycleNode):  # type: ignore[misc]  # reason: rclpy untyped
        """The object-tracker lifecycle node (module docstring)."""

        def __init__(self) -> None:  # noqa: PLR0915 # reason: one declare per node parameter
            super().__init__("openral_object_tracker")
            from openral_observability import refuse_unavailable_transitions

            # A change_state the current state lacks (a repeated deactivate) is refused,
            # not raised out of the executor (rclpy kills the node on an unknown id).
            refuse_unavailable_transitions(self)
            self.declare_parameter("robot_yaml", "")
            self.declare_parameter("mode", "tracking")
            # Fail closed: unset means a real cell (the kernel defaults the same way). Only an
            # explicit ``hal_mode:=sim`` lets tracking feed the grasp exemption.
            self.declare_parameter("hal_mode", "real")
            self.declare_parameter("cameras", [""])
            self.declare_parameter("cell_m", 0.015)
            self.declare_parameter("grounding_wait_s", 0.0)
            self.declare_parameter("grounding_required", False)
            self.declare_parameter("release_dwell_s", RELEASE_DWELL_S)
            # The kernel's hand-link set (DeployRuntime.workspace_contact_wrist_links).
            self.declare_parameter("wrist_links", 1)
            # The sim scene's gripper registration (the CLI resolves it from SCENES): the
            # HAL's jaw convention, so this node reads a command the same way; on a sign-only
            # scene it reads the HAL's applied jaw record instead of the commands (#870).
            self.declare_parameter("gripper_convention", "")
            self.declare_parameter("gripper_sign_only", False)
            # MUST equal the kernel's tracked_release_timeout_s and the voxel bridge's
            # released_clear_timeout_s (the launch passes one value to all three).
            self.declare_parameter("released_clear_timeout_s", RELEASED_CLEAR_TIMEOUT_S)
            # The declared static geometry as base-frame cell centres (the launch's static-cells
            # file, the safety kernel's): excused in the one-body test, never in the fit.
            self.declare_parameter("static_cells_file", "")
            # A scene carrier's boxes (#844): never in the map, marked back into the tracker's
            # own grid so what it carries stands on it (`with_carrier_boxes`).
            self.declare_parameter("carrier_support_frames", [""])
            self.declare_parameter("carrier_support_boxes", [0.0])
            # The deploy's prompt-time ObjectQuery list (JSON), grounded at start.
            self.declare_parameter("object_queries_json", "")
            # The station's declared place zones (DeployScene.place_zones, a JSON list of
            # core.PlaceZone): a place declaration naming one gets its box as the region.
            self.declare_parameter("place_zones_json", "")
            # Station-scoped zone choice: the robot's manipulation reach in the base / grid
            # frame, the world map's coverage ball (the launch's ``_coverage_ball``: the
            # kernel collision model's moving-link reach plus its margin). A candidate set of
            # same-slot zones resolves to the one whose box centre lies inside it. Radius 0 =
            # unknown: no candidate set ever resolves (fail closed).
            self.declare_parameter("zone_reach_center", [0.0, 0.0, 0.0])
            self.declare_parameter("zone_reach_radius_m", 0.0)
            self.declare_parameter("declared_object_catalog_json", "")
            self.declare_parameter("object_surface_model_json", "")
            self.declare_parameter("locate_service", "")
            self.declare_parameter("locate_contrast_labels", False)
            self.declare_parameter("joint_states_topic", "/joint_states")
            # EXPERIMENT (pro#51, sim-only): fit TARGET / DESTINATION boxes to the instance
            # mask propagator's cells (DeployRuntime.instance_cells).
            self.declare_parameter("instance_cells", False)
            # Addendum G active-search budget (source seconds): an unresolved query
            # escalates after search_start_s, is EXHAUSTED after search_max_s.
            self.declare_parameter("search_start_s", TrackerParams().search_start_s)
            self.declare_parameter("search_max_s", TrackerParams().search_max_s)
            # Station mode (mobile base): whether the station's perception starts ON. Off, the
            # node stays ACTIVE but consumes no frames and publishes the hands' held payloads
            # only (no tracks but held ones, no released records, no grasp / place
            # declaration, so no region and no tracked key reach the kernel), so the kernel's
            # attachment stream stays fresh and a held payload stays known while the base
            # drives. The skill runner switches it per skill on
            # ``/openral/object_tracker/station_perception`` (std_srvs/SetBool). ``True`` (a
            # fixed-base cell) is today's behaviour exactly.
            self.declare_parameter("station_perception_initially_on", True)
            self._station_on = True
            self._station_srv: Any = None
            self._failure_bus: Any = None
            self._attempts: dict[tuple[str, str], int] = {}
            self.session: TrackerSession | None = None
            self._carrier_boxes: dict[str, NDArray[np.float64]] = {}
            self.declared_object_catalog: USDObjectCatalog | None = None
            self.mode = TrackingMode.TRACKING
            self._cams: dict[str, _Camera] = {}
            self._subs: list[Any] = []
            self._timers: list[Any] = []
            self._pub_tracked: Any = None
            self._pub_attach: Any = None
            self._pub_clear: Any = None
            self._pub_diag: Any = None
            self._segment: Any = None
            self._locate: Any = None
            # The one service call in flight: (client, future), see `_drop_abandoned`.
            self._pending_call: tuple[Any, Any] | None = None
            # The frame of the last issued request: an answer about any other is stale.
            self._issued_frame: CameraFrame | None = None
            self._tf_buffer: Any = None
            self._tf_listener: Any = None
            self._aliases: dict[str, str] = {}
            self._active = False
            self._rev_base = 0
            self._last_tracked_rev = -1
            self._attach_key: int | None = None  # the attachment set the revision versions
            self._attach_view: tuple[int, int, int] | None = None
            self._attach_rev = 0
            self._joint_rx_ns = 0
            self._source_clock = SourceClock()
            # Keeps /openral/tracked_objects and /openral/attachment_state alive while a long
            # fit holds the executor (the kernel gates on the attachment stamp's age).
            self._fill: StarvationFill[Any] = StarvationFill()
            # Segmenter / locator answers awaiting `_process` (see `_answer`).
            self._answers: deque[tuple[CameraFrame, str, Any, tuple[TrackerResult, ...]]] = deque()
            self._fill_group: Any = None
            self._joint_order: list[str] = []

        def _p(self, name: str) -> Any:  # reason: rclpy parameter value
            return self.get_parameter(name).value

        # -- lifecycle -------------------------------------------------------------------

        def on_configure(self, state: object) -> TransitionCallbackReturn:
            import tf2_ros

            try:
                mode = TrackingMode(str(self._p("mode")))
                description = self._configure_session(mode)
            except (ROSConfigError, ValueError) as exc:
                self.get_logger().error(f"object tracker configure refused: {exc}")
                return TransitionCallbackReturn.FAILURE
            self.mode = mode
            self._joint_order = [j.name for j in description.joints]
            for j in description.joints:
                self._aliases[j.name] = j.name
                if j.sim_joint_name:
                    self._aliases[j.sim_joint_name] = j.name
            self._tf_buffer = tf2_ros.Buffer()
            self._tf_listener = tf2_ros.TransformListener(self._tf_buffer, self)
            self._subscribe()
            self._create_outputs()
            assert self.session is not None  # reason: set by _configure_session
            self.get_logger().info(
                f"object tracker configured: mode={self.mode.value} cameras={sorted(self._cams)} "
                f"frame={self.session.frame_id} hands={sorted(self.session.binders)} "
                f"locate={self._p('locate_service')!r}"
            )
            return TransitionCallbackReturn.SUCCESS

        def _configure_session(self, mode: TrackingMode) -> RobotDescription:
            """Build the session from the params; ``ROSConfigError`` / ``ValueError`` refuse."""
            wait_s = float(self._p("grounding_wait_s"))
            if wait_s <= 0.0:
                raise ROSConfigError("object tracker: grounding_wait_s must be set (> 0).")
            if str(self._p("hal_mode")) != "sim":
                raise ROSConfigError(
                    f"object tracker: mode={mode.value!r} is sim-only until Safety-WG "
                    "review; a real deploy runs object_tracking=off."
                )
            description = RobotDescription.from_yaml(str(self._p("robot_yaml")))
            self.session = TrackerSession(
                description,
                cell_m=float(self._p("cell_m")),
                grounding_wait_s=wait_s,
                grounding_required=bool(self._p("grounding_required")),
                release_dwell_s=float(self._p("release_dwell_s")),
                released_clear_timeout_s=float(self._p("released_clear_timeout_s")),
                require_hands=True,
                # The tracker reads a stalled jaw itself (sim only, enforced above): the HAL
                # trigger is unchanged and a real ATTACH is never doubled.
                derive_attach=True,
                wrist_links=int(self._p("wrist_links")),
                mode=mode,
                gripper_convention=str(self._p("gripper_convention")) or None,
                params=TrackerParams(
                    search_start_s=float(self._p("search_start_s")),
                    search_max_s=float(self._p("search_max_s")),
                ),
            )
            self._carrier_boxes = carrier_boxes_by_frame(
                list(self._p("carrier_support_frames")), list(self._p("carrier_support_boxes"))
            )
            static_file = str(self._p("static_cells_file"))
            surface_config = str(self._p("object_surface_model_json"))
            if surface_config:
                from openral_world_state.object_tracker.surface_model import ObjectSurfaceModels

                self.session.tracker.surface_models = ObjectSurfaceModels(
                    ObjectSurfaceModelConfig.model_validate_json(surface_config)
                )
            catalog_json = str(self._p("declared_object_catalog_json"))
            self.declared_object_catalog = (
                USDObjectCatalog.model_validate_json(catalog_json) if catalog_json else None
            )
            if self.declared_object_catalog is not None:
                self.session.tracker.catalog_declarations = CatalogDeclarations(
                    self.declared_object_catalog
                )
                slog.info(
                    "loaded authored USD object declarations",
                    revision=self.declared_object_catalog.source_revision,
                    object_count=len(self.declared_object_catalog.objects),
                    workspace_count=len(self.declared_object_catalog.workspaces),
                    behavior="calibrated_mismatch_refusal_only",
                )
            if static_file:
                from openral_world_state.object_tracker import read_static_cells

                self.session.tracker.set_static_geometry(read_static_cells(static_file))
            # tf2 ``grid <- frame``: re-expresses a fixed-frame place zone and a goal's scope (a
            # recalled memory node's box in ``map``, issue #631) in the grid frame.
            self.session.zone_transform = self._zone_lookup
            zones_json = str(self._p("place_zones_json"))
            if zones_json:
                zones = TypeAdapter(list[PlaceZone]).validate_json(zones_json)
                self.session.place_zones = {z.target_id: z for z in zones}
                # The deploy CLI checks zone frames, a launch arg does not: the session
                # refuses any zone outside the robot's fixed frames (`zone_frame_refusal`).
                refused = {
                    z.name: why
                    for z in zones
                    if (why := self.session.zone_frame_refusal(z)) is not None
                }
                if refused:
                    slog.error("object_tracker.place_zones_refused", zones=refused)
                radius = float(self._p("zone_reach_radius_m"))
                if radius > 0.0:
                    cx, cy, cz = (float(v) for v in self._p("zone_reach_center"))
                    self.session.zone_reach = ((cx, cy, cz), radius)
                slog.info(
                    "loaded declared place zones",
                    zones=sorted(z.name for z in zones),
                    fixed_frame=sorted(
                        f"{z.name}@{z.region.frame_id}"
                        for z in zones
                        if z.region.frame_id != self.session.frame_id and z.name not in refused
                    ),
                )
            raw = str(self._p("object_queries_json"))
            if raw:
                self.session.open_standing_queries(
                    TypeAdapter(list[ObjectQuery]).validate_json(raw)
                )
            return description

        def _subscribe(self) -> None:
            for name in [c for c in self._p("cameras") if c]:
                cam = self._cams[name] = _Camera(name)
                self._subs += [
                    self.create_subscription(
                        Image,
                        camera_topic(name, CameraTopicKind.DEPTH_IMAGE),
                        lambda m, c=cam: self._on_depth(c, m),
                        sensor_qos,
                    ),
                    self.create_subscription(
                        CameraInfo,
                        camera_topic(name, CameraTopicKind.DEPTH_CAMERA_INFO),
                        lambda m, c=cam: setattr(c, "info", intrinsics_from_info(m)),
                        sensor_qos,
                    ),
                    self.create_subscription(
                        Image,
                        camera_topic(name, CameraTopicKind.ROBOT_MASK),
                        lambda m, c=cam: self._on_mask(c, m),
                        sensor_qos,
                    ),
                ]
            self._subs += [
                self.create_subscription(
                    OccupancyVoxels, "/openral/world_voxels", self._on_voxels, reliable_1
                ),
                self.create_subscription(
                    JointState, str(self._p("joint_states_topic")), self._on_joints, sensor_qos
                ),
                self.create_subscription(
                    GraspEventMsg, "/openral/grasp_events", self._on_grasp_event, events_qos
                ),
                # The reasoner's stale-hold exit (``clear_hold`` tool): an object id to drop
                # if its hold is unconfirmed (``TrackerSession.clear_unconfirmed_hold``).
                self.create_subscription(
                    StringMsg, "/openral/object_tracker/clear_hold", self._on_clear_hold, events_qos
                ),
                # A sign-only jaw's target is the backend's state, which only the HAL can
                # read: take its applied record. Elsewhere the approved command is the jaw
                # target (#870).
                *(
                    [
                        self.create_subscription(
                            JointState, "/openral/applied_jaw", self._on_applied_jaw, reliable_1
                        )
                    ]
                    if bool(self._p("gripper_sign_only"))
                    else [
                        self.create_subscription(
                            ActionChunkMsg, "/openral/safe_action", self._on_safe_action, events_qos
                        )
                    ]
                ),
                self.create_subscription(
                    GraspDeclarationMsg,
                    "/openral/grasp_declaration",
                    self._on_grasp_declaration,
                    latched_1,
                ),
                self.create_subscription(
                    PlaceDeclarationMsg,
                    "/openral/place_declaration",
                    self._on_place_declaration,
                    latched_1,
                ),
            ]

            if self.get_parameter("instance_cells").value:  # EXPERIMENT (pro#51, sim-only)
                from openral_msgs.msg import InstanceCells as InstanceCellsMsg

                self._subs.append(
                    self.create_subscription(
                        InstanceCellsMsg,
                        "/openral/instance_cells",
                        self._on_instance_cells,
                        reliable_1,
                    )
                )

        def _on_instance_cells(self, msg: Any) -> None:
            """EXPERIMENT: the mask propagator's per-track vision-labelled voxel cells."""
            if self.session is None:
                return
            cells = decode_instance_cells(msg.object_ids, msg.cell_counts, msg.cells)
            if cells is None:
                self.get_logger().warning("object_tracker.instance_cells_malformed")
                return
            stamp = msg.header.stamp
            self.session.on_instance_cells(
                stamp.sec * 10**9 + stamp.nanosec,
                msg.header.frame_id,
                (msg.origin.x, msg.origin.y, msg.origin.z),
                msg.resolution,
                cells,
            )

        def _create_outputs(self) -> None:
            self._pub_tracked = self.create_publisher(
                TrackedObjectSetMsg, "/openral/tracked_objects", reliable_1
            )
            self._pub_attach = self.create_publisher(
                AttachmentStateMsg, "/openral/attachment_state", latched_1
            )
            # Whether every hand is clear of every target (``hands_clear_of_targets``): the
            # completion check asks its judge only then (Spark banana R336/R338/R340).
            self._pub_clear = self.create_publisher(
                BoolMsg, "/openral/object_tracker/hands_clear", reliable_1
            )
            # Every fit / grounding refusal by (key, reason), so a tracker that grounds
            # nothing says why on the graph too (#418 restock), not only in its log.
            from diagnostic_msgs.msg import DiagnosticArray

            self._pub_diag = self.create_publisher(DiagnosticArray, "/diagnostics", 10)
            self._diag_ns = 0
            # Addendum G escalations reach the reasoner on the failure bus.
            self._failure_bus = FailureBusPublisher(self, FailureSource.WORLD_STATE)
            self._failure_bus.create_publisher()
            from std_srvs.srv import SetBool

            self._station_on = bool(self._p("station_perception_initially_on"))
            self._station_srv = self.create_service(
                SetBool, "/openral/object_tracker/station_perception", self._on_station_perception
            )
            self._segment = self.create_client(SegmentInView, DEFAULT_SEGMENT_SERVICE)
            if self._p("locate_service"):
                self._locate = self.create_client(LocateInView, str(self._p("locate_service")))

        def on_activate(self, state: object) -> TransitionCallbackReturn:
            # Wall-time seed: a restarted or re-activated tracker never regresses a revision.
            from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
            from rclpy.clock import Clock, ClockType

            self._rev_base = time.time_ns()
            self._last_tracked_rev = -1
            self._fill_group = MutuallyExclusiveCallbackGroup()
            self._answers.clear()
            self._attach_key = None
            self._leave_station("activate")
            self._active = True
            self._timers = [
                self.create_timer(1.0 / _PROCESS_HZ, self._process),
                self.create_timer(1.0 / _HEARTBEAT_HZ, self._heartbeat),
                # /clock shares the fit callback group, so ROS time can stall during a fit.
                self.create_timer(
                    0.25,
                    self._fill_tick,
                    callback_group=self._fill_group,
                    clock=Clock(clock_type=ClockType.STEADY_TIME),
                ),
            ]
            if self._failure_bus is not None:
                self._failure_bus.start()
            return TransitionCallbackReturn.SUCCESS

        def on_deactivate(self, state: object) -> TransitionCallbackReturn:
            self._active = False
            self._leave_station("deactivate")
            if self._failure_bus is not None:
                self._failure_bus.stop()
            for t in self._timers:
                self.destroy_timer(t)
            self._timers = []
            return TransitionCallbackReturn.SUCCESS

        def _leave_station(self, transition: str) -> None:
            """Station mode: discard the previous station's tracks and released records.

            Tracks and frozen released records live in the base frame; on a mobile base they
            are wrong once it drives, and the skill runner toggles this node per skill
            (``station_perception_nodes``). Held payloads stay (``TrackerSession.leave_station``).
            Logged on every transition, empty or not (CLAUDE.md §1.4).
            """
            if self.session is None:
                return
            # The last station's in-flight call: its answer (and the frame it carries) is
            # never fed (`_answer`); the session frees its scheduler slot.
            self._station_left(transition, *self.session.leave_station())

        def _station_left(
            self,
            transition: str,
            dropped: list[str],
            released: list[str],
            *,
            carried: int = 0,
            clear_frames: bool = True,
        ) -> None:
            """The node's half of a station change (``TrackerSession.leave_station``, a base move).

            The in-flight call, the queued answers and the queued depth frames are about the
            last pose's frames and never reach the tracker; the track set and the attachment
            state are republished at once, with the carried tracks at the new pose and without
            the dropped ones and their regions. A pure carry (every 2 cm of a drive) logs at
            debug level.
            """
            assert self.session is not None
            self._issued_frame = None
            self._drop_abandoned()
            if clear_frames:  # a carry keeps queued frames: `_feed` refuses the old ones
                for cam in self._cams.values():
                    cam.pending.clear()
            self._answers.clear()
            quiet = transition == "base_moved" and not dropped and not released
            (self.get_logger().debug if quiet else self.get_logger().info)(
                f"object_tracker.station_reset transition={transition} "
                f"carried_tracks={carried} dropped_tracks={len(dropped)} "
                f"released_records={len(released)} "
                f"kept_tracks={len(self.session.tracker.store.all())}"
            )
            if self._active:
                self._attach_key = None  # republish at once, in the new state
                self._publish_tracked(force=True)

        def _on_station_perception(self, request: Any, response: Any) -> Any:
            """``std_srvs/SetBool``: switch the station's perception on (``data``) or off.

            Either edge discards the previous station (``_leave_station``); off, ``_process``
            consumes nothing and ``_publish_attachment`` carries held payloads only.
            """
            on = bool(request.data)
            if not self._active or self.session is None:
                # Not ACTIVE: nothing would consume frames or publish; the caller must not
                # take the switch as done.
                response.success = False
                response.message = "object tracker is not active"
                self.get_logger().warning(f"object_tracker.station_perception refused on={on}")
                return response
            if on != self._station_on:
                self._station_on = on
                self._leave_station("station_on" if on else "station_off")
                self._attach_key = None  # the switch itself changes what is published
                self._publish_attachment()
            self.get_logger().info(f"object_tracker.station_perception on={on}")
            response.success = True
            response.message = f"station_perception={'on' if on else 'off'}"
            return response

        def on_cleanup(self, state: object) -> TransitionCallbackReturn:
            for s in self._subs:
                self.destroy_subscription(s)
            self._subs = []
            for pub in (self._pub_tracked, self._pub_attach, self._pub_clear, self._pub_diag):
                if pub is not None:
                    self.destroy_publisher(pub)
            self._pub_clear = self._pub_diag = None
            self._drop_abandoned()
            for cli in (self._segment, self._locate):
                if cli is not None:
                    self.destroy_client(cli)
            self._pub_tracked = self._pub_attach = self._segment = self._locate = None
            if self._station_srv is not None:
                self.destroy_service(self._station_srv)
                self._station_srv = None
            if self._failure_bus is not None:
                self._failure_bus.destroy()
                self._failure_bus = None
            self._attempts.clear()
            self._cams.clear()
            if self._tf_listener is not None:
                self._tf_listener.unregister()  # its /tf and /tf_static subscriptions
            self._tf_listener = self._tf_buffer = None
            self.session = None
            return TransitionCallbackReturn.SUCCESS

        def on_shutdown(self, state: object) -> TransitionCallbackReturn:
            self.on_deactivate(state)
            return self.on_cleanup(state)

        # -- inputs ----------------------------------------------------------------------

        def _on_depth(self, cam: _Camera, msg: Any) -> None:
            cam.pending.append((msg, time.monotonic()))  # bounded: the tracker is not a queue

        def _on_mask(self, cam: _Camera, msg: Any) -> None:
            cam.masks[_stamp_ns(msg.header.stamp)] = image_array(msg)
            while len(cam.masks) > _MASKS_KEPT:
                del cam.masks[min(cam.masks)]

        def _on_voxels(self, msg: Any) -> None:
            if self.session is None:
                return
            stamp = _stamp_ns(msg.source_stamp) or _stamp_ns(msg.header.stamp)
            grid = lattice_from_msg(msg)
            for frame, boxes in self._carrier_boxes.items():
                # Unposed (no TF at the stamp, or cleaned up under us): the carrier is left
                # out and a carton on it finds no support, a refusal, never a cleared cell.
                t_link = self._zone_lookup(frame, stamp)
                if t_link is not None:
                    grid = with_carrier_boxes(grid, boxes, t_link)
            self.session.on_grid(grid, stamp)
            self._fill.touch(time.monotonic())

        def _on_joints(self, msg: Any) -> None:
            if self.session is None:
                return
            positions = {
                self._aliases[n]: float(q)
                for n, q in zip(msg.name, msg.position, strict=False)
                if n in self._aliases
            }
            stamp = _stamp_ns(msg.header.stamp) or int(self.get_clock().now().nanoseconds)
            self._joint_rx_ns = int(self.get_clock().now().nanoseconds)
            self._source_clock.observe(clock_ns=self._joint_rx_ns, stamp_ns=stamp)
            self._fill.joints(time.monotonic())
            self._fill.touch(time.monotonic())
            change = self.session.on_joint_state(positions, stamp)
            if change is not None and (self._station_on or change.dropped or change.released):
                # The base moved (#651): the session carried its tracks to the new pose, or
                # discarded them (fail closed). Either way what is queued or in flight is about
                # the old pose. With the station perception off nothing is: no reset to log.
                self._station_left(
                    change.why,
                    change.dropped,
                    change.released,
                    carried=len(change.carried),
                    clear_frames=change.why != "base_moved",
                )
            self._publish_attachment()

        def _on_safe_action(self, msg: Any) -> None:
            """The approved command's gripper targets, for the tracker's own stalled-jaw read.

            ``jaw_commands`` reads a full-dof row at each gripper's manifest index, a compact row
            by ``joint_names``, and an ADR-0102 slot group's one-value gripper slot by its
            ``ee_name`` (the arm slots of a group carry no jaw command).
            """
            if self.session is None:
                return
            got = jaw_commands(
                self.session.binders,
                self._joint_order,
                n_dof=int(msg.n_dof),
                flat=list(msg.flat),
                joint_names=list(msg.joint_names),
                tick_group_size=int(msg.tick_group_size),
                ee_name=str(msg.ee_name),
                to_position=self.session.jaw_to_position,
            )
            # In force from the joint states' source time at receipt, not the newest joint state
            # processed: the chunk carries no stamp, and with joint states queued behind it the
            # newest processed stamp is old, so a backlog of still jaw samples would be read
            # against it (``SourceClock``: the node's clock, in the joint stamps' time base).
            received = self._source_clock.source_at(int(self.get_clock().now().nanoseconds))
            stamp = max(received or 0, self.session.now_ns)
            for joint, target in got.items():
                self.session.on_jaw_command(joint, target, stamp)

        def _on_applied_jaw(self, msg: Any) -> None:
            """The HAL's applied jaw record (jaw units) for the stalled-jaw read (#870)."""
            if self.session is None:
                return
            received = self._source_clock.source_at(int(self.get_clock().now().nanoseconds))
            stamp = max(received or 0, self.session.now_ns)
            for joint, target in zip(msg.name, msg.position, strict=False):
                self.session.on_jaw_command(str(joint), float(target), stamp)

        def _on_grasp_event(self, msg: Any) -> None:
            kind = kinds.get(int(msg.kind))
            if self.session is None or kind is None:
                return
            self.session.on_grasp_event(
                kind,
                str(msg.gripper_joint),
                jaw=float(msg.jaw_measured),
                hold=float(msg.hold_position),
                stamp_ns=_stamp_ns(msg.stamp),
            )
            self._publish_tracked()
            self._publish_attachment()

        def _on_clear_hold(self, msg: Any) -> None:
            if self.session is None:
                return
            object_id = str(msg.data)
            outcome = self.session.clear_unconfirmed_hold(object_id, self.session.now_ns)
            self.get_logger().warning(f"object_tracker.clear_hold {object_id}: {outcome}")
            self._publish_tracked()
            self._publish_attachment()

        def _on_grasp_declaration(self, msg: Any) -> None:
            if self.session is None:
                return
            try:
                decl = GraspDeclaration.from_idl(msg)
            except (ValueError, TypeError) as exc:  # an invalid message must not stop spin
                self.get_logger().error(f"grasp declaration rejected: {exc}")
                return
            self.session.on_grasp_declaration(decl)
            self._publish_tracked()
            self._publish_attachment()

        def _on_place_declaration(self, msg: Any) -> None:
            if self.session is None:
                return
            try:
                decl = PlaceDeclaration.from_idl(msg)
            except (ValueError, TypeError) as exc:
                self.get_logger().error(f"place declaration rejected: {exc}")
                return
            self.session.on_place_declaration(decl)
            self._publish_attachment()

        def _lookup(self, frame: str, stamp_ns: int) -> NDArray[np.float64] | None:
            assert self.session is not None
            at = Time(nanoseconds=stamp_ns)
            if not self._tf_buffer.can_transform(self.session.frame_id, frame, at):
                return None
            tf = self._tf_buffer.lookup_transform(self.session.frame_id, frame, at).transform
            t, q = tf.translation, tf.rotation
            return homogeneous_from_quat_xyz((t.x, t.y, t.z), (q.x, q.y, q.z, q.w))

        def _zone_lookup(self, frame: str, stamp_ns: int) -> NDArray[np.float64] | None:
            """tf2 ``grid <- frame`` at ``stamp_ns`` (fixed-frame zone, goal scope), or ``None``."""
            return None if self._tf_buffer is None else self._lookup(frame, stamp_ns)

        # -- the frame loop --------------------------------------------------------------

        def _process(self) -> None:
            if self.session is None or not self._active:
                return
            self._fill.touch(time.monotonic())
            if not self._station_on:
                # Station perception off (the base drives): no frame is consumed, no query runs.
                for cam in self._cams.values():
                    cam.pending.clear()
                self._answers.clear()
                return
            # Service answers, one at a time, on this timer's (the node's default) group. The
            # frame is checked again here: a done callback that passed `_answer`'s check can
            # append after a station off/on cycle cleared the queue, and its frame (the last
            # station's) must not reach the tracker.
            while self._answers:
                answer = self._answers.popleft()
                if answer[0] is self._issued_frame:
                    self._feed(*answer)
            for cam in self._cams.values():
                if not cam.pending or cam.info is None:
                    continue
                looked: dict[int, tuple[Any, Any]] = {}

                def ready(
                    i: int, cam: _Camera = cam, looked: dict[int, tuple[Any, Any]] = looked
                ) -> bool:
                    msg = cam.pending[i][0]
                    stamp = _stamp_ns(msg.header.stamp)
                    looked[i] = (
                        cam.masks.get(stamp),
                        self._lookup(str(msg.header.frame_id), stamp),
                    )
                    return looked[i][0] is not None and looked[i][1] is not None

                picked = pick_depth_frame(
                    [rx for _, rx in cam.pending], ready, time.monotonic(), _MASK_TF_WAIT_S
                )
                if picked is None:
                    continue
                msg = cam.pending[picked][0]
                for _ in range(picked + 1):
                    cam.pending.popleft()
                stamp = _stamp_ns(msg.header.stamp)
                mask, t_cam = looked[picked]
                depth = image_array(msg)
                if mask is not None and mask.shape != depth.shape:
                    mask = None
                if mask is None or t_cam is None:
                    self.get_logger().debug(
                        f"object tracker {cam.name}@{stamp}: ageing only "
                        f"(mask={'ok' if mask is not None else 'missing'}, "
                        f"tf={'ok' if t_cam is not None else 'missing'})"
                    )
                frame = CameraFrame(cam.name, stamp, depth, cam.info, t_cam, mask)
                self._feed(frame, str(msg.header.frame_id), msg.header.stamp)

        def _feed(
            self,
            frame: CameraFrame,
            optical_frame: str,
            stamp_msg: Any,
            results: Sequence[TrackerResult] = (),
        ) -> None:
            assert self.session is not None
            if frame.stamp_ns <= self.session.base_moved_ns:
                return  # taken before the base moved off the last station (#651)
            out = self.session.on_frame(frame, wall_s=time.monotonic(), results=results)
            for e in out.escalations:
                self._escalate(e)
            self._publish_tracked()
            self._publish_attachment()
            self._fill.touch(time.monotonic())
            if out.requests:
                self._issue(out.requests[0], frame, optical_frame, stamp_msg)

        def _answer(
            self,
            frame: CameraFrame,
            optical_frame: str,
            stamp_msg: Any,
            result: TrackerResult,
        ) -> None:
            # Queued, never fed here: a future's done callback runs as an executor task
            # outside every callback group, so two segmenter answers fed from them ran the
            # (single-threaded) tracker concurrently on both executor threads (Spark R49/R62
            # stack dumps), leaving none for the heartbeat or `_fill_tick`: the set went stale
            # for 1.6 s of sim time and the kernel lost every tracked object mid-contact.
            if self._active and self.session is not None and frame is self._issued_frame:
                self._answers.append((frame, optical_frame, stamp_msg, (result,)))

        def _escalate(self, e: QueryEscalation) -> None:
            """Record one Addendum G escalation and send it to the reasoner.

            Typed failure ``ROSObjectNotInMemory`` (``ObjectQueryEvidence``): a structlog
            event (WARN unresolved, ERROR exhausted), a ``world_state.object_query`` span
            parented on the goal's skill-execution trace (its declaration's ``trace_id``)
            with the exception recorded, and a ``FailureTrigger`` on
            ``/openral/failure/world_state`` carrying that trace id (the recorded bag
            keeps it, CLAUDE.md §1.8). The tracker acts on none of it.
            """
            assert self.session is not None
            query = self.session.tracker.queries.get(e.goal_id, e.query_id)
            if query is None:  # the goal closed in the same tick: nothing to escalate
                return
            s = self.session
            decl = {"grasp": s.grasp_declaration, "place": s.place_declaration}.get(
                e.goal_id.split(":", 1)[0]
            )
            workspace = (
                s.grasp_declaration.workspace_box if s.grasp_declaration is not None else None
            )
            evidence = escalation_evidence(
                e,
                query,
                self._attempts.get(query.key, 0),
                workspace=workspace,
            )
            exc = evidence.to_exception()
            trace_id = decl.trace_id if decl is not None else ""
            rskill_id = decl.rskill_id if decl is not None else ""
            attrs = {
                "escalation": evidence.escalation,
                "goal_id": evidence.goal_id,
                "query_id": evidence.query_id,
                "label": evidence.label,
                "role": evidence.role.value,
                "waited_s": evidence.waited_s,
                "attempts": evidence.attempts,
                "reason": evidence.reason,
                "error_type": type(exc).__name__,
            }
            with world_state_span(
                _semconv.SPAN_WORLD_STATE_OBJECT_QUERY, traceparent=trace_id, **attrs
            ) as span:
                span.record_exception(exc)
                exhausted = evidence.escalation == "exhausted"
                emit = slog.error if exhausted else slog.warning
                emit("object_tracker.query_escalation", error=str(exc), **attrs)
                if self._failure_bus is not None:
                    self._failure_bus.publish(
                        kind=KIND_OBJECT_QUERY,
                        severity=SEVERITY_FAIL if exhausted else SEVERITY_WARN,
                        evidence=evidence,
                        rskill_id=rskill_id,
                        trace_id=trace_id or None,
                    )

        def _issue(
            self,
            req: TrackerRequest,
            frame: CameraFrame,
            optical_frame: str,
            stamp_msg: Any,
        ) -> None:
            self._drop_abandoned()
            self._issued_frame = frame  # only this frame's answers are fed (`_answer`)
            if frame.stamp_ns <= 0 and req.service in _STAMP_MISSING:
                self._refuse_request(
                    req, frame, optical_frame, stamp_msg, _STAMP_MISSING[req.service]
                )
                return
            slog.info(
                "object_tracker.request_issued",
                request_id=req.request_id,
                service=req.service,
                camera=req.camera,
                source_stamp_ns=frame.stamp_ns,
                query_key=req.query_key,
                object_id=req.object_id,
            )
            if req.query_key is not None:
                self._attempts[req.query_key] = self._attempts.get(req.query_key, 0) + 1
            if req.service == "locate_in_view":
                self._issue_locate(req, frame, optical_frame, stamp_msg)
            else:
                self._issue_segment(req, frame, optical_frame, stamp_msg)

        def _drop_abandoned(self) -> None:
            """Forget the previous service call if it never answered.

            The scheduler keeps one request in flight and issues the next only once that
            slot is free: answered (its future done) or abandoned past
            ``segment_budget_wall_s``. An abandoned call's future still sits in its client's
            pending table, holding its done callback and the ``CameraFrame`` it closes over,
            and a late reply would feed a request the scheduler already dropped; removing it
            frees both. Called before every issue, on a station switch and at cleanup.
            """
            pending, self._pending_call = self._pending_call, None
            if pending is None or pending[1].done():
                return
            client, future = pending
            client.remove_pending_request(future)
            slog.warning("object_tracker.request_abandoned_dropped")

        def _refuse_request(
            self,
            req: TrackerRequest,
            frame: CameraFrame,
            optical_frame: str,
            stamp_msg: Any,
            reason: str,
        ) -> None:
            self._answer(
                frame,
                optical_frame,
                stamp_msg,
                TrackerResult(req.request_id, failure_reason=reason),
            )

        def _issue_locate(
            self,
            req: TrackerRequest,
            frame: CameraFrame,
            optical_frame: str,
            stamp_msg: Any,
        ) -> None:
            if self._locate is None or not self._locate.service_is_ready():
                self._refuse_request(
                    req, frame, optical_frame, stamp_msg, "locate_service_unavailable"
                )
                return
            label = req.prompt or req.label
            contrast = bool(self.get_parameter("locate_contrast_labels").value)
            lreq = LocateInView.Request(
                query=locate_query(label, contrast=contrast), camera=req.camera, detector=""
            )
            lreq.source_stamp_ns = frame.stamp_ns
            lreq.roi_norm_xyxy = list(req.roi_norm_xyxy or ())
            lreq.min_score = float(req.min_score)
            future = self._locate.call_async(lreq)
            self._pending_call = (self._locate, future)

            def done_locate(f: Any) -> None:
                try:
                    res = f.result()
                except Exception as exc:
                    self._refuse_request(
                        req,
                        frame,
                        optical_frame,
                        stamp_msg,
                        _service_failure_reason("locate_service_exception", exc),
                    )
                    return
                failure_reason = (
                    str(getattr(res, "failure_reason", "") or "").strip()[:_FAILURE_REASON_MAX]
                    if res is not None
                    else "locate_service_empty_response"
                )
                if res is not None and not failure_reason:
                    failure_reason = _response_camera_failure_reason(
                        "locate", req.camera, str(getattr(res, "camera", "") or "")
                    )
                if res is not None and not failure_reason:
                    failure_reason = _locate_source_stamp_failure_reason(
                        frame.stamp_ns, int(getattr(res, "source_stamp_ns", 0) or 0)
                    )
                own = (
                    own_detections(str(res.metadata_json), label, contrast=contrast)
                    if res is not None and res.found and not failure_reason
                    else ""
                )
                boxes = detector_boxes(own, frame.intrinsics) if own else ()
                scores = detector_scores(own) if own else ()
                result = TrackerResult(
                    req.request_id,
                    None,
                    boxes,
                    box_scores=scores if len(scores) == len(boxes) else (),
                    failure_reason=failure_reason,
                )
                self._answer(frame, optical_frame, stamp_msg, result)

            future.add_done_callback(done_locate)

        def _issue_segment(
            self,
            req: TrackerRequest,
            frame: CameraFrame,
            optical_frame: str,
            stamp_msg: Any,
        ) -> None:
            uv = req.point_uv
            if uv is None and req.box_xyxy is not None:
                x0, y0, x1, y1 = req.box_xyxy
                uv = ((x0 + x1) / 2.0, (y0 + y1) / 2.0)
            point = None if uv is None else backproject_pixel(frame.depth_m, frame.intrinsics, uv)
            if point is None:
                self._refuse_request(
                    req, frame, optical_frame, stamp_msg, "segment_prompt_unprojectable"
                )
                return
            if self._segment is None or not self._segment.service_is_ready():
                self._refuse_request(
                    req, frame, optical_frame, stamp_msg, "segment_service_unavailable"
                )
                return
            sreq = SegmentInView.Request()
            sreq.stamp = stamp_msg
            sreq.camera = req.camera
            sreq.frame_id = optical_frame
            sreq.tcp_point.x, sreq.tcp_point.y, sreq.tcp_point.z = point
            for nuv in req.negative_uv:  # robot pixels beside a half-hidden object
                neg = backproject_pixel(frame.depth_m, frame.intrinsics, nuv)
                if neg is not None:
                    pt = Point()
                    pt.x, pt.y, pt.z = neg
                    sreq.negative_points.append(pt)
            sreq.box_valid = req.box_xyxy is not None
            if req.box_xyxy is not None:
                sreq.box_xyxy = [float(v) for v in req.box_xyxy]
            try:
                future = self._segment.call_async(sreq)
                self._pending_call = (self._segment, future)
            except Exception as exc:
                self._refuse_request(
                    req,
                    frame,
                    optical_frame,
                    stamp_msg,
                    _service_failure_reason("segment_service_exception", exc),
                )
                return

            def done_segment(f: Any) -> None:
                try:
                    res = f.result()
                except Exception as exc:
                    self._refuse_request(
                        req,
                        frame,
                        optical_frame,
                        stamp_msg,
                        _service_failure_reason("segment_service_exception", exc),
                    )
                    return
                if res is None:
                    failure_reason = "segment_service_empty_response"
                else:
                    failure_reason = _segment_response_failure_reason(
                        req.camera, frame.stamp_ns, optical_frame, res
                    )
                if failure_reason:
                    self._refuse_request(req, frame, optical_frame, stamp_msg, failure_reason)
                    return
                try:
                    masks = [
                        _resize_nearest(image_array(m) > 0, frame.depth_m.shape) for m in res.masks
                    ]
                except Exception as exc:
                    self._refuse_request(
                        req,
                        frame,
                        optical_frame,
                        stamp_msg,
                        _service_failure_reason("segment_mask_read_failure", exc),
                    )
                    return
                ok = pick_masks(masks, req.box_xyxy, req.within_xyxy)
                result = TrackerResult(
                    req.request_id, ok[0] if ok else None, alternatives=tuple(ok[1:])
                )
                self._answer(frame, optical_frame, stamp_msg, result)

            future.add_done_callback(done_segment)

        # -- outputs ---------------------------------------------------------------------

        def _publish_tracked(self, *, force: bool = False) -> None:
            if self.session is None or self._pub_tracked is None or not self._active:
                return
            snap = self.session.snapshot()
            rev = self._rev_base + snap.revision
            if not force and rev == self._last_tracked_rev:
                return
            self._last_tracked_rev = rev
            msg = TrackedObjectSetMsg()
            snap.model_copy(update={"revision": rev}).fill_idl(
                msg, object_factory=TrackedObjectMsg, primitive_factory=PrimitiveMsg
            )
            self._pub_tracked.publish(msg)
            self._fill.published(time.monotonic(), tracked=msg)

        def _publish_attachment(self, *, heartbeat: bool = False) -> None:
            s = self.session
            if s is None or self._pub_attach is None or not self._active:
                return
            place_decl = s.place_declaration
            # A zone's grid-frame box is re-expressed through tf2 at each grid's stamp (a fixed-
            # frame zone moves in the grid frame as the base settles): republished every grid,
            # never as a new revision (`attachment_publish_step`).
            zone_stamp = (
                s.grid_stamp_ns
                if place_decl is not None
                and place_decl.target_id.startswith(PlaceZone.TARGET_PREFIX)
                else 0
            )
            view = (id(s.grasp_declaration), id(place_decl), zone_stamp)
            bump, publish = attachment_publish_step(
                s.attachment_changes,
                self._attach_key,
                view,
                self._attach_view,
                heartbeat=heartbeat,
            )
            self._attach_key, self._attach_view = s.attachment_changes, view
            if bump:
                self._attach_rev += 1
            if not publish:
                return
            now = self.get_clock().now()
            msg = AttachmentStateMsg()
            msg.header.stamp = now.to_msg()
            msg.header.frame_id = s.frame_id
            msg.revision = self._rev_base + self._attach_rev
            # Station perception off: the hands' held payloads only. No released record, and no
            # declaration (so no grasp / place / workspace region and no tracked key): nothing
            # the kernel could read as an allowance while the base drives.
            on = self._station_on
            for obj in s.attachments() if on else s.held_attachments():
                item = AttachedMsg()
                obj.fill_idl(item, primitive_factory=PrimitiveMsg)
                msg.objects.append(item)
            grasp, place = (s.grasp_declaration, s.place_declaration) if on else (None, None)
            msg.grasp_declaration_valid = grasp is not None
            if grasp is not None:
                # The producer's workspace confirmation, redone on the tracker's grid; the
                # declared search_box as the region in `tracking`, while a target track sits in it
                # (`on`: none, `grasp_region` is None; the provider keys on track ids).
                ws = s.workspace_region()
                region = s.grasp_region()
                grasp.model_copy(update={"region": region, "workspace_region": ws}).fill_idl(
                    msg.grasp_declaration, query_factory=ObjectQueryMsg
                )
            msg.place_declaration_valid = place is not None
            if place is not None:
                # A declared zone (`tracking`), or the destination track (`on`): `place_region`.
                place.model_copy(update={"region": s.place_region()}).fill_idl(
                    msg.place_declaration
                )
            self._pub_attach.publish(msg)
            self._fill.published(time.monotonic(), attach=msg)

        def _publish_refusals(self) -> None:
            """``/diagnostics``: the tracker's refusal counts, at most every 5 s."""
            from diagnostic_msgs.msg import DiagnosticArray, DiagnosticStatus, KeyValue

            now = int(self.get_clock().now().nanoseconds)
            if self.session is None or now - self._diag_ns < 5 * _NS:
                return
            self._diag_ns = now
            counts = self.session.tracker.refusal_counts
            status = DiagnosticStatus(
                level=DiagnosticStatus.OK,
                name="openral_object_tracker: refusals",
                hardware_id=self.session.frame_id,
                message=f"{sum(counts.values())} refusals",
                values=[
                    KeyValue(key=f"{k}|{why}", value=str(n))
                    for (k, why), n in sorted(counts.items())
                ],
            )
            statuses = [status]
            catalog = self.session.tracker.catalog_declarations
            if catalog is not None:
                statuses.append(
                    DiagnosticStatus(
                        level=DiagnosticStatus.OK,
                        name="openral_object_tracker: catalog observations",
                        hardware_id=self.session.frame_id,
                        message="Candidate association and mismatch checks; no geometry tightening",
                        values=[KeyValue(key=k, value=v) for k, v in catalog.diagnostics().items()],
                    )
                )
            models = self.session.tracker.surface_models
            if models is not None:
                statuses.append(
                    DiagnosticStatus(
                        level=DiagnosticStatus.OK,
                        name="openral_object_tracker: observed surface models",
                        hardware_id=self.session.frame_id,
                        message="Observation only; unknown extent is not collision geometry",
                        values=[KeyValue(key=k, value=v) for k, v in models.diagnostics().items()],
                    )
                )
            msg = DiagnosticArray(status=statuses)
            msg.header.stamp = self.get_clock().now().to_msg()
            self._pub_diag.publish(msg)

        def _fill_tick(self) -> None:
            """Republish the last messages when a long callback has starved the heartbeat."""
            if not self._active:
                return
            tracked, attach = self._fill.due(time.monotonic())
            if tracked is not None and self._pub_tracked is not None:
                self._pub_tracked.publish(tracked)
            if attach is not None and self._pub_attach is not None:
                fresh = copy.deepcopy(attach)
                fresh.header.stamp = self.get_clock().now().to_msg()
                self._pub_attach.publish(fresh)

        def _heartbeat(self) -> None:
            self._fill.touch(time.monotonic())
            self._publish_tracked(force=True)
            if self.session is not None and self._active and self._station_on:
                self._pub_clear.publish(BoolMsg(data=self.session.hands_clear_of_targets()))
            self._publish_refusals()
            now = int(self.get_clock().now().nanoseconds)
            timeout = _ATTACHMENT_EVIDENCE_TIMEOUT_S * _NS
            if self._joint_rx_ns and now - self._joint_rx_ns <= timeout:
                self._publish_attachment(heartbeat=True)  # else the kernel's copy ages out

    return ObjectTrackerNode()
