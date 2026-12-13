#!/usr/bin/env python3
"""Bucket-2 converter node: OpenRAL custom msgs → standard ROS viz types.

- ``/openral/world_voxels`` (``OccupancyVoxels``) → ``/openral/world_voxels_cloud``
  (``PointCloud2``): one point per occupied voxel, at the voxel centre.
- ``/openral/attachment_state`` (``AttachmentState``) → ``/openral/viz/attachments``
  (``visualization_msgs/MarkerArray``): every attached object's collision
  primitives on its attach link (and the measured inner box a payload's stage-2
  refinement carries), plus the grasp / place declaration regions and the grasp
  declaration's search box and manipulation workspace.
- Parameter ``static_geometry_file`` (``DeployRuntime.static_geometry_file``) →
  ``/openral/viz/static_geometry`` (latched ``MarkerArray``): the declared fixtures
  the kernel always treats as occupied, drawn as their boxes and triangle meshes.
- ``/openral/failure/safety`` (kernel ``FailureTrigger``, kind collision) →
  ``/openral/viz/collisions`` (latched ``MarkerArray``): a red sphere where each kernel
  stop happened — the colliding voxel's centre (the voxel index mapped back through the
  grid the kernel checked, matched by the origin it discloses), or the first link's
  own frame for a link-vs-link stop — labelled with the link.
  With ``hide_static_voxels`` (default on) the voxel cloud leaves out the cells inside
  a declared box fixture (grown by one cell): walls, floor and fixtures are drawn once,
  by their markers, and the voxels show what the camera adds. Viewer only — the
  kernel's grid is unchanged.
- Parameter ``camera_cloud_topics`` (each depth camera's
  ``/openral/cameras/<name>/points``, the deploy's own cloud, and the self-filtered
  colour cloud) → its :func:`viz_cloud_topic` (``/openral/viz/cameras/<name>/points``,
  ``/openral/viz/world_cloud/self_filtered_rgb``): the same cloud, every field kept,
  thinned to ``viz_cloud_max_points`` finite points (:func:`decimate_cloud`), at
  most ``viz_cloud_max_hz`` a second (:func:`viz_cloud_due`). A
  full-resolution depth cloud (2 M points, 33 MB from a 1080p ZED) is octomap's input;
  viewers (the robot console over a tunnel, Foxglove) read this one. A source is
  subscribed only while its viewer copy has a subscriber.

Conversion math lives in pure functions (``occupied_voxel_centers``,
``attachment_markers``) so unit tests exercise it without a ROS context
(CLAUDE.md §1.11). ``rclpy``/``openral_msgs`` imports are deferred inside node
methods (PLC0415, ruff-exempt for ``packages/**``).
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import structlog
from numpy.typing import NDArray

if TYPE_CHECKING:
    from openral_msgs.msg import OccupancyVoxels

__all__ = [
    "ATTACHMENT_MARKERS_TOPIC",
    "STATIC_GEOMETRY_MARKERS_TOPIC",
    "Bucket2MarkersNode",
    "attachment_markers",
    "decimate_cloud",
    "main",
    "occupied_voxel_centers",
    "parse_attach_link_tf_frames",
    "static_geometry_markers",
    "viz_cloud_due",
    "viz_cloud_topic",
]

#: Points a viewer's copy of a depth cloud keeps (~0.6 MB at 16 bytes a point).
VIZ_CLOUD_MAX_POINTS = 40_000

#: Viewer copies of one cloud a second, at most. At camera rate (15-30 Hz) a single
#: camera's copy is ~10-20 MB/s, more than a tunnel or Wi-Fi carries: the frames
#: queue in socket buffers and a viewer sees the world seconds late. 2 Hz is ~1.3 MB/s.
VIZ_CLOUD_MAX_HZ = 2.0


def viz_cloud_due(last_s: float | None, now_s: float, max_hz: float) -> bool:
    """Whether a viewer copy may go out at ``now_s``, the last one having gone at ``last_s``.

    At most ``max_hz`` a second; ``max_hz <= 0`` lets every cloud through.

    Example:
        >>> (
        ...     viz_cloud_due(None, 5.0, 2.0),
        ...     viz_cloud_due(5.0, 5.3, 2.0),
        ...     viz_cloud_due(5.0, 5.5, 2.0),
        ... )
        (True, False, True)
        >>> viz_cloud_due(5.0, 5.01, 0.0)
        True
    """
    return max_hz <= 0 or last_s is None or now_s - last_s >= 1.0 / max_hz


def viz_cloud_topic(topic: str) -> str:
    """The viewer copy of a cloud topic.

    An ``/openral/...`` topic keeps its path under ``/openral/viz/``. Any other (a depth
    driver's own topic, pinned as the deploy's cloud) becomes a camera named after its
    path, so viewers find it with the per-camera clouds.

    Example:
        >>> viz_cloud_topic("/openral/cameras/head_zed/points")
        '/openral/viz/cameras/head_zed/points'
        >>> viz_cloud_topic("/openral/world_cloud/self_filtered_rgb")
        '/openral/viz/world_cloud/self_filtered_rgb'
        >>> viz_cloud_topic("/zed/zed_node/point_cloud/cloud_registered")
        '/openral/viz/cameras/zed_zed_node_point_cloud_cloud_registered/points'
    """
    if topic.startswith("/openral/"):
        return "/openral/viz/" + topic.removeprefix("/openral/")
    return f"/openral/viz/cameras/{topic.strip('/').replace('/', '_')}/points"


def decimate_cloud(
    data: bytes | memoryview,
    point_step: int,
    x_offset: int,
    max_points: int,
    width: int = 0,
    row_step: int = 0,
) -> tuple[bytes, int]:
    """Keep at most ``max_points`` evenly spaced points whose x is finite.

    ``data`` is a ``PointCloud2`` payload (little-endian float32 x at ``x_offset``);
    every field of a kept point is kept byte for byte, so rgb survives. When rows are
    padded (``row_step > width * point_step``) the padding is skipped.

    Returns:
        ``(payload, count)`` for a dense ``height = 1`` cloud.

    Example:
        >>> import numpy as np
        >>> pts = np.array([[0, 0, 0, 1], [np.nan, 0, 0, 1], [2, 0, 0, 1]], dtype=np.float32)
        >>> out, n = decimate_cloud(pts.tobytes(), 16, 0, 10)
        >>> n, np.frombuffer(out, dtype=np.float32).reshape(-1, 4)[:, 0].tolist()
        (2, [0.0, 2.0])
    """
    if point_step <= 0 or max_points <= 0:
        return b"", 0
    if width > 0 and row_step > width * point_step:
        h = len(data) // row_step
        grid = np.frombuffer(data, dtype=np.uint8, count=h * row_step).reshape(h, row_step)
        data = grid[:, : width * point_step].tobytes()
    n = len(data) // point_step
    if n == 0:
        return b"", 0
    rows = np.frombuffer(data, dtype=np.uint8, count=n * point_step).reshape(n, point_step)
    x = rows[:, x_offset : x_offset + 4].copy().view("<f4")[:, 0]
    keep = np.flatnonzero(np.isfinite(x))
    if keep.size > max_points:
        keep = keep[:: -(-keep.size // max_points)]
    return rows[keep].tobytes(), int(keep.size)


#: Where the attachment / declaration-region markers are published.
ATTACHMENT_MARKERS_TOPIC = "/openral/viz/attachments"
#: Where the declared static geometry is published (latched, once).
STATIC_GEOMETRY_MARKERS_TOPIC = "/openral/viz/static_geometry"

log = structlog.get_logger(__name__)


# ---------------------------------------------------------------------------
# Pure data types and conversion functions (no ROS imports)
# ---------------------------------------------------------------------------


def occupied_voxel_centers(
    origin: tuple[float, float, float],
    resolution: float,
    size: tuple[int, int, int],
    occupancy: Sequence[int] | NDArray[np.generic],
    orientation_xyzw: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0),
) -> list[tuple[float, float, float]]:
    """Return the centre positions of all occupied voxels.

    Row-major indexing, x fastest: ``idx = x + size_x * (y + size_y * z)``.
    ``openral_msgs/OccupancyVoxels`` is an ORIENTED lattice — its cell axes
    are the source map's, not ``header.frame_id``'s — so dropping the
    rotation draws every voxel in the wrong place whenever the robot isn't
    map-aligned.

    Args:
        origin: (ox, oy, oz) minimum corner of voxel (0, 0, 0) in metres.
        resolution: Edge length of one voxel in metres.
        size: (size_x, size_y, size_z) grid dimensions.
        occupancy: Flat occupancy array (length size_x*size_y*size_z).
            Non-zero → occupied.
        orientation_xyzw: Grid orientation ``(x, y, z, w)``. Defaults to
            identity for callers building an axis-aligned grid themselves; a
            caller decoding a wire message passes the message's own. An all-zero
            quaternion (the unset default) is rejected, never read as identity.

    Returns:
        List of (cx, cy, cz) centre coordinates for occupied voxels.

    Raises:
        ValueError: On a length mismatch, or a non-unit ``orientation_xyzw``.
    """
    sx, sy, sz = size
    expected = sx * sy * sz
    if len(occupancy) != expected:
        raise ValueError(f"occupancy length {len(occupancy)} != size_x*size_y*size_z={expected}")
    qx, qy, qz, qw = orientation_xyzw
    norm2 = qx * qx + qy * qy + qz * qz + qw * qw
    if not math.isfinite(norm2) or abs(norm2 - 1.0) > 1e-6:
        raise ValueError(
            f"orientation {orientation_xyzw!r} is not a unit quaternion "
            "(an unset OccupancyVoxels.orientation is all zeros, not identity)"
        )
    rot = np.array(
        (
            (1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw)),
            (2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw)),
            (2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx * qx + qy * qy)),
        )
    )
    # Vectorised: the grid is ~10^6 cells (r = 1.05 m at 20 mm) at several Hz; a Python
    # loop over it pinned a Thor core (2026-10-02) and starved octomap_server beside it.
    idx = np.flatnonzero(np.asarray(occupancy))
    x = idx % sx
    y = (idx // sx) % sy
    z = idx // (sx * sy)
    local = (np.stack((x, y, z), axis=1) + 0.5) * resolution
    centers = local @ rot.T + np.array(origin)
    return [tuple(c) for c in centers.tolist()]


def outside_boxes(
    centers: NDArray[np.float64],
    boxes: Sequence[tuple[NDArray[np.float64], NDArray[np.float64]]],
    pad_m: float,
) -> NDArray[np.bool_]:
    """Mask of ``centers`` ``(N, 3)`` outside every box ``(base_from_box 4x4, half_extents)``.

    A box is grown by ``pad_m`` on each side (a voxel centre within one cell of a face
    is that face's cell).

    >>> box = (np.eye(4), np.array([0.5, 0.5, 0.5]))
    >>> outside_boxes(np.array([[0.0, 0, 0], [0.55, 0, 0], [0.7, 0, 0]]), [box], 0.1).tolist()
    [False, False, True]
    """
    keep = np.ones(len(centers), dtype=bool)
    for base_from_box, half in boxes:
        inv = np.linalg.inv(base_from_box)
        local = centers @ inv[:3, :3].T + inv[:3, 3]
        keep &= ~np.all(np.abs(local) <= half + pad_m, axis=1)
    return keep


def static_boxes(path: str) -> list[tuple[NDArray[np.float64], NDArray[np.float64]]]:
    """The declared box fixtures of a ``StaticGeometry`` YAML as ``(base_from_box, half)``.

    Raises ``OSError`` (unreadable) or ``ValueError`` (malformed YAML or schema).
    """
    import yaml
    from openral_core import StaticBox, StaticGeometry
    from openral_core.geometry import homogeneous_from_quat_xyz

    try:
        raw = yaml.safe_load(Path(path).read_text())
    except yaml.YAMLError as exc:
        raise ValueError(f"{path}: not valid YAML: {exc}") from exc
    geometry = StaticGeometry.model_validate(raw)
    return [
        (
            np.asarray(homogeneous_from_quat_xyz(e.xyz, e.quat_xyzw), dtype=np.float64),
            np.asarray(e.half_extents, dtype=np.float64),
        )
        for e in geometry.static_geometry
        if isinstance(e, StaticBox)
    ]


#: Where kernel stops are drawn (latched ``MarkerArray``).
COLLISION_MARKERS_TOPIC = "/openral/viz/collisions"
#: A kernel stop: solid red.
COLLISION_RGBA = (1.0, 0.0, 0.0, 0.95)


def voxel_center(
    index: int,
    origin: tuple[float, float, float],
    resolution: float,
    size: tuple[int, int, int],
    orientation_xyzw: tuple[float, float, float, float],
) -> tuple[float, float, float]:
    """The centre of grid cell ``index`` (row-major, x fastest), as ``occupied_voxel_centers``.

    >>> voxel_center(5, (0.0, 0.0, 0.0), 0.1, (2, 3, 4), (0.0, 0.0, 0.0, 1.0))
    (0.15, 0.25, 0.05)
    """
    occupancy = np.zeros(size[0] * size[1] * size[2], dtype=np.uint8)
    occupancy[index] = 1
    (center,) = occupied_voxel_centers(origin, resolution, size, occupancy, orientation_xyzw)
    return tuple(round(c, 9) for c in center)  # type: ignore[return-value]


def collision_markers(stops: Sequence[tuple[str, tuple[float, float, float], str]]) -> Any:
    """Every kernel stop so far as red spheres + labels: ``(frame, xyz, label)`` each."""
    from visualization_msgs.msg import Marker, MarkerArray

    array = MarkerArray()
    for i, (frame, xyz, label) in enumerate(stops):
        t = np.eye(4)
        t[:3, 3] = xyz
        sphere = _marker("collision", frame, Marker.SPHERE, _pose_of(t), [0.05] * 3, COLLISION_RGBA)
        sphere.id = 2 * i
        t[2, 3] += 0.06
        text = _marker(
            "collision_label",
            frame,
            Marker.TEXT_VIEW_FACING,
            _pose_of(t),
            [0, 0, 0.04],
            COLLISION_RGBA,
        )
        text.id = 2 * i + 1
        text.text = label
        array.markers += [sphere, text]
    return array


def parse_attach_link_tf_frames(entries: Sequence[str]) -> dict[str, str]:
    """Parse ``"link=frame"`` entries into a manifest-link → TF-frame map.

    The same strings, and the same rules, as the octomap bridge's
    ``attach_link_tf_frames`` parameter (``payload_clearing.hpp``): empty
    entries are skipped (the ROS default ``[""]`` means none); a malformed
    entry or one link mapped to two frames is an error.

    Args:
        entries: ``"link=frame"`` strings, e.g. the scene's
            ``vision_attachment.tf_frames``.

    Returns:
        ``{link: frame}``; a link absent from it is its own TF frame.

    Raises:
        ValueError: On an entry without ``=``, with an empty side, or a link
            mapped to two different frames.

    Example:
        >>> parse_attach_link_tf_frames(["openarm_right_link7=openarm_right_ee_base_link", ""])
        {'openarm_right_link7': 'openarm_right_ee_base_link'}
    """
    out: dict[str, str] = {}
    for entry in entries:
        if not entry:
            continue
        link, sep, frame = entry.partition("=")
        if not sep or not link or not frame:
            raise ValueError(f"attach_link_tf_frames entry {entry!r} is not 'link=frame'")
        if out.get(link, frame) != frame:
            raise ValueError(f"attach link {link!r} mapped to both {out[link]!r} and {frame!r}")
        out[link] = frame
    return out


#: Payload colour per ``AttachedCollisionObject.evidence_kind`` (RGBA): what
#: measured the primitive decides how far to trust it, so it is the first thing
#: a viewer should read off the shape.
EVIDENCE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "grasp_target_region": (1.0, 0.55, 0.0, 0.45),  # orange — pre-grasp region payload
    "vision_segmentation": (0.0, 0.8, 1.0, 0.45),  # cyan — wrist-view segmentation
    "gripper_closure": (1.0, 0.9, 0.0, 0.45),  # yellow — conservative jaw-span box
}
#: Any other evidence kind (sim ground truth, operator, perception track).
OTHER_EVIDENCE_RGBA = (0.8, 0.3, 1.0, 0.45)
#: Declaration regions: active grasp green, active place blue, retracted grey.
GRASP_REGION_RGBA = (0.1, 0.9, 0.2, 0.2)
PLACE_REGION_RGBA = (0.2, 0.4, 1.0, 0.2)
INACTIVE_REGION_RGBA = (0.6, 0.6, 0.6, 0.12)
#: The grasp declaration's search box (where the target is looked for): faint white.
SEARCH_BOX_RGBA = (0.9, 0.9, 0.9, 0.08)
#: The manipulation workspace (#349): amber once map-confirmed, grey while only declared.
WORKSPACE_RGBA = (1.0, 0.75, 0.1, 0.1)
#: A payload's measured inner box (stage-2 refinement): the shape payload-vs-robot uses.
MEASURED_RGBA = (1.0, 1.0, 1.0, 0.6)
#: Declared static geometry: always-occupied fixtures.
STATIC_RGBA = (0.62, 0.55, 0.55, 0.10)

#: ``evidence_ref`` suffix of a released payload frozen on the base frame
#: (``openral_hal.vision_attachment_bridge.freeze_released_attachment``).
_FROZEN_RELEASE_SUFFIX = "|frozen_release"

# AttachedCollisionPrimitive.SHAPE_* (kept literal so the module imports without ROS).
_SHAPE_SPHERE, _SHAPE_CAPSULE, _SHAPE_BOX = 1, 2, 3
_SHAPE_DIMS = {_SHAPE_SPHERE: 1, _SHAPE_CAPSULE: 2, _SHAPE_BOX: 3}
_LABEL_RGBA = (1.0, 1.0, 1.0, 0.9)


def attachment_markers(state: Any, attach_link_tf_frames: Mapping[str, str] | None = None) -> Any:
    """Convert an ``openral_msgs/AttachmentState`` into a ``visualization_msgs/MarkerArray``.

    The array opens with one ``DELETEALL`` and then re-adds everything, so an
    object that left the attachment set (a detach, a closed release window)
    disappears with the next message instead of lingering.

    - Each attached object's primitives — ``CUBE`` (box), ``SPHERE``, and a
      capsule as a ``CYLINDER`` plus two end-cap ``SPHERE`` markers — in the
      attach link's TF frame at ``pose_in_link ∘ pose_in_object``, frame-locked
      so they ride the link. Semi-transparent, coloured by ``evidence_kind``
      (:data:`EVIDENCE_RGBA`), with a text label: short object id, evidence
      kind, ``support`` when ``support_contact_valid``, ``released`` for a
      frozen release record.
    - The grasp and place declarations' measured regions (only when the
      declaration and its ``region`` are both valid) as a translucent box plus
      wireframe edges in the region's own frame, green / blue while active and
      grey once retracted, labelled with the target id.
    - A box primitive's measured inner box (its stage-2 refinement, the first three
      ``tight_dop_lo``/``tight_dop_hi`` axes) as a white ``CUBE`` in ns
      ``attached_measured``: the shape the kernel checks payload-vs-robot with.
    - The grasp declaration's ``search_box`` (faint white) and manipulation
      workspace: ``workspace_region`` in amber once map-confirmed, else the declared
      ``workspace_box`` in grey.

    Args:
        state: An ``openral_msgs/AttachmentState``.
        attach_link_tf_frames: Manifest attach link → TF frame
            (:func:`parse_attach_link_tf_frames`). A link not in it is its own
            frame. Also applied to a region's ``frame_id``.

    Returns:
        The ``visualization_msgs/MarkerArray``, ``DELETEALL`` first.

    Raises:
        ValueError: On an unknown primitive shape or a wrong dimension count.
        openral_core.ROSConfigError: On a degenerate (all-zero) quaternion.
    """
    from visualization_msgs.msg import Marker, MarkerArray

    frames = attach_link_tf_frames or {}
    stamp = state.header.stamp
    adds: list[Any] = []
    for obj in state.objects:
        adds += _object_markers(obj, frames.get(obj.attach_link, obj.attach_link))
    declarations = (
        ("grasp", state.grasp_declaration_valid, state.grasp_declaration, GRASP_REGION_RGBA),
        ("place", state.place_declaration_valid, state.place_declaration, PLACE_REGION_RGBA),
    )
    for name, valid, decl, active_rgba in declarations:
        if valid and decl.region_valid:
            frame = frames.get(decl.region.frame_id, decl.region.frame_id)
            rgba = active_rgba if decl.active else INACTIVE_REGION_RGBA
            text = f"{name}: {decl.target_id}" + ("" if decl.active else " (inactive)")
            adds += _region_markers(f"{name}_region", decl.region, frame, rgba, text)
    if state.grasp_declaration_valid:
        g = state.grasp_declaration
        boxes = [("search_box", g.search_box_valid, g.search_box, SEARCH_BOX_RGBA, "search box")]
        if g.workspace_region_valid:
            boxes.append(
                ("workspace", True, g.workspace_region, WORKSPACE_RGBA, "workspace (confirmed)")
            )
        else:
            boxes.append(
                (
                    "workspace",
                    g.workspace_box_valid,
                    g.workspace_box,
                    INACTIVE_REGION_RGBA,
                    "workspace (declared, unconfirmed)",
                )
            )
        for ns, valid, region, rgba, text in boxes:
            if valid:
                adds += _region_markers(
                    ns, region, frames.get(region.frame_id, region.frame_id), rgba, text
                )
    for i, m in enumerate(adds, start=1):
        m.id = i
        m.header.stamp = stamp
    return MarkerArray(markers=[Marker(action=Marker.DELETEALL), *adds])


def _mat(pose: Any) -> Any:
    """``geometry_msgs/Pose`` -> ``(4, 4)`` homogeneous transform."""
    from openral_core.geometry import homogeneous_from_quat_xyz

    p, q = pose.position, pose.orientation
    return homogeneous_from_quat_xyz((p.x, p.y, p.z), (q.x, q.y, q.z, q.w))


def _pose_of(t: Any) -> Any:
    """``(4, 4)`` homogeneous transform -> ``geometry_msgs/Pose``."""
    from geometry_msgs.msg import Point, Pose, Quaternion
    from openral_core.geometry import rotation_to_quat_wxyz

    w, x, y, z = rotation_to_quat_wxyz(t[:3, :3])
    return Pose(
        position=Point(x=float(t[0, 3]), y=float(t[1, 3]), z=float(t[2, 3])),
        orientation=Quaternion(x=x, y=y, z=z, w=w),
    )


def _marker(
    ns: str,
    frame: str,
    kind: int,
    pose: Any,
    scale: Sequence[float],
    rgba: Sequence[float],
    text: str = "",
) -> Any:
    """One ``ADD`` marker, frame-locked (id and stamp are set by the caller)."""
    from visualization_msgs.msg import Marker

    m = Marker(ns=ns, type=kind, action=Marker.ADD, text=text, pose=pose)
    m.header.frame_id = frame
    # Ride the frame: the attachment state is republished on change only, so a
    # marker posed once must follow its link as the arm moves.
    m.frame_locked = True
    m.scale.x, m.scale.y, m.scale.z = (float(v) for v in scale)
    m.color.r, m.color.g, m.color.b, m.color.a = (float(v) for v in rgba)
    return m


def _object_markers(obj: Any, frame: str) -> list[Any]:
    """One attached object's primitives plus its label, in ``frame``."""
    from visualization_msgs.msg import Marker

    rgba = EVIDENCE_RGBA.get(obj.evidence_kind, OTHER_EVIDENCE_RGBA)
    t_obj = _mat(obj.pose_in_link)
    out: list[Any] = []
    for prim in obj.primitives:
        t = t_obj @ _mat(prim.pose_in_object)
        dims = [float(d) for d in prim.shape_dimensions]
        if _SHAPE_DIMS.get(prim.shape_type) != len(dims):
            raise ValueError(
                f"{obj.object_id!r}: primitive shape {prim.shape_type} with "
                f"{len(dims)} dimension(s) is not a sphere/capsule/box"
            )
        if prim.shape_type == _SHAPE_BOX:
            box = [2 * d for d in dims]
            out.append(_marker("attached", frame, Marker.CUBE, _pose_of(t), box, rgba))
            lo, hi = list(prim.tight_dop_lo)[:3], list(prim.tight_dop_hi)[:3]
            if len(lo) == 3 and len(hi) == 3:
                # The refinement's first three 26-DOP axes are the box's own x/y/z: the
                # measured inner box, the shape payload-vs-robot is checked with.
                inner = t.copy()
                inner[:3, 3] = t[:3, :3] @ ((np.asarray(lo) + np.asarray(hi)) / 2.0) + t[:3, 3]
                size = [b - a for a, b in zip(lo, hi, strict=True)]
                out.append(
                    _marker(
                        "attached_measured",
                        frame,
                        Marker.CUBE,
                        _pose_of(inner),
                        size,
                        MEASURED_RGBA,
                    )
                )
            continue
        d = 2 * dims[0]
        seg = dims[1] if prim.shape_type == _SHAPE_CAPSULE else 0.0
        if seg > 0.0:  # capsule: segment along local +Z (CapsuleShape convention)
            cyl = (d, d, seg)
            out.append(_marker("attached", frame, Marker.CYLINDER, _pose_of(t), cyl, rgba))
        for z in sorted({-seg / 2, seg / 2}):
            cap = t.copy()
            cap[:3, 3] = t[:3, 3] + t[:3, 2] * z
            out.append(_marker("attached", frame, Marker.SPHERE, _pose_of(cap), (d, d, d), rgba))
    tags = [obj.object_id.rsplit(":", 1)[-1][:24], obj.evidence_kind]
    if obj.support_contact_valid:
        tags.append("support")
    if obj.evidence_ref.endswith(_FROZEN_RELEASE_SUFFIX):
        tags.append("released")
    label_pose = _pose_of(t_obj)
    out.append(
        _marker(
            "attached_label",
            frame,
            Marker.TEXT_VIEW_FACING,
            label_pose,
            (0, 0, 0.025),
            _LABEL_RGBA,
            " · ".join(tags),
        )
    )
    return out


def _region_markers(
    ns: str, region: Any, frame: str, rgba: Sequence[float], text: str
) -> list[Any]:
    """A ``PlaceRegion``: translucent box, wireframe edges and a label above it."""
    from geometry_msgs.msg import Point, Pose
    from visualization_msgs.msg import Marker

    he = (region.half_extents.x, region.half_extents.y, region.half_extents.z)
    box = _marker(ns, frame, Marker.CUBE, region.pose, [2 * h for h in he], rgba)
    edges = _marker(ns, frame, Marker.LINE_LIST, region.pose, (0.003, 0, 0), (*rgba[:3], 1.0))
    signs = (-1, 1)
    corners = [(sx * he[0], sy * he[1], sz * he[2]) for sx in signs for sy in signs for sz in signs]
    for i, a in enumerate(corners):
        for b in corners[i + 1 :]:
            if sum(p != q for p, q in zip(a, b, strict=True)) == 1:  # one axis apart: an edge
                edges.points += [Point(x=a[0], y=a[1], z=a[2]), Point(x=b[0], y=b[1], z=b[2])]
    p = region.pose.position
    top = Pose(position=Point(x=p.x, y=p.y, z=p.z + he[2] + 0.03))
    label = _marker(
        f"{ns}_label", frame, Marker.TEXT_VIEW_FACING, top, (0, 0, 0.03), _LABEL_RGBA, text
    )
    return [box, edges, label]


def static_geometry_markers(path: str, frame: str) -> Any:
    """The declared static geometry (``StaticGeometry`` YAML) as a ``MarkerArray``.

    Every box is a translucent ``CUBE`` at its pose; every mesh a ``TRIANGLE_LIST`` from
    its ``.npz`` (``vertices``, ``triangles``). Both are in ``frame`` — the manifest
    ``base_frame`` the file is declared in — and labelled with their ``source``.

    Raises:
        openral_core.ROSConfigError: the file is missing or does not validate, or a
            mesh file is missing or malformed.
    """
    from pathlib import Path

    import yaml
    from geometry_msgs.msg import Point
    from openral_core import ROSConfigError, StaticBox, StaticGeometry
    from openral_core.geometry import homogeneous_from_quat_xyz
    from visualization_msgs.msg import Marker, MarkerArray

    p = Path(path)
    try:
        geometry = StaticGeometry.model_validate(yaml.safe_load(p.read_text()))
    except (OSError, yaml.YAMLError, ValueError) as exc:
        raise ROSConfigError(f"static geometry {p}: {exc}") from exc
    out: list[Any] = [Marker(action=Marker.DELETEALL)]
    for entry in geometry.static_geometry:
        if isinstance(entry, StaticBox):
            t = homogeneous_from_quat_xyz(entry.xyz, entry.quat_xyzw)
            size = [2 * h for h in entry.half_extents]
            out.append(
                _marker("static_geometry", frame, Marker.CUBE, _pose_of(t), size, STATIC_RGBA)
            )
            continue
        mesh = p.parent / entry.file
        try:
            with np.load(mesh) as data:
                verts = np.asarray(data["vertices"], dtype=np.float64)
                tris = np.asarray(data["triangles"], dtype=np.int64)
            if tris.size and (tris.min() < 0 or tris.max() >= len(verts)):
                raise ValueError(f"triangle index outside 0..{len(verts) - 1}")
        except (OSError, KeyError, ValueError) as exc:
            raise ROSConfigError(f"static mesh {mesh}: {exc}") from exc
        m = _marker(
            "static_geometry",
            frame,
            Marker.TRIANGLE_LIST,
            _pose_of(homogeneous_from_quat_xyz(entry.xyz, entry.quat_xyzw)),  # the mesh's own pose
            (1, 1, 1),
            STATIC_RGBA,
        )
        m.points = [
            Point(x=float(x), y=float(y), z=float(z)) for x, y, z in verts[tris.reshape(-1)]
        ]
        out.append(m)
    for i, m in enumerate(out[1:], start=1):
        m.id = i
        m.frame_locked = False
    return MarkerArray(markers=out)


# ---------------------------------------------------------------------------
# ROS node (all rclpy / message imports deferred to methods — PLC0415)
# ---------------------------------------------------------------------------


class Bucket2MarkersNode:
    """Read-only converter node for Bucket-2 custom message types.

    Subscribes to ``/openral/world_voxels`` and ``/openral/attachment_state``
    and re-publishes them as standard ROS visualization types (``PointCloud2``,
    ``MarkerArray`` on :data:`ATTACHMENT_MARKERS_TOPIC`). Parameter
    ``attach_link_tf_frames`` (``"link=frame"`` list) renames manifest attach
    links to their TF frames. Never commands the robot.
    """

    def __init__(self) -> None:
        """Initialise subscriptions and publishers, then log readiness."""
        import rclpy
        import rclpy.node
        import rclpy.qos

        self._node: rclpy.node.Node = rclpy.node.Node("bucket2_markers")

        qos = rclpy.qos.QoSProfile(
            reliability=rclpy.qos.ReliabilityPolicy.RELIABLE,
            history=rclpy.qos.HistoryPolicy.KEEP_LAST,
            depth=1,
        )

        from openral_msgs.msg import OccupancyVoxels
        from sensor_msgs.msg import PointCloud2

        self._pub_cloud = self._node.create_publisher(
            PointCloud2, "/openral/world_voxels_cloud", qos
        )

        self._sub_voxels = self._node.create_subscription(
            OccupancyVoxels,
            "/openral/world_voxels",
            self._on_world_voxels,
            qos,
        )

        # The attachment set is latched description-class data published on
        # change only, so both ends are TRANSIENT_LOCAL: a late subscriber
        # (this node, or a Foxglove client joining mid-grasp) still gets it.
        from openral_msgs.msg import AttachmentState
        from visualization_msgs.msg import MarkerArray

        latched = rclpy.qos.QoSProfile(
            reliability=rclpy.qos.ReliabilityPolicy.RELIABLE,
            durability=rclpy.qos.DurabilityPolicy.TRANSIENT_LOCAL,
            history=rclpy.qos.HistoryPolicy.KEEP_LAST,
            depth=1,
        )
        # Manifest attach link -> TF frame renames, the strings the HAL gets as
        # `vision_attachment_tf_frames` (the octomap bridge's parameter of the
        # same name). A malformed map is ignored whole, as the bridge does.
        entries = self._node.declare_parameter("attach_link_tf_frames", [""]).value
        try:
            self._tf_frames = parse_attach_link_tf_frames(list(entries or []))
        except ValueError:
            log.exception("bucket2: attach_link_tf_frames malformed — ignoring the whole map")
            self._tf_frames = {}
        self._pub_attachments = self._node.create_publisher(
            MarkerArray, ATTACHMENT_MARKERS_TOPIC, latched
        )
        self._sub_attachments = self._node.create_subscription(
            AttachmentState, "/openral/attachment_state", self._on_attachment_state, latched
        )
        # Declared static geometry (`static_geometry_file`, in `base_frame`): published
        # once, latched. A file the deploy launch already validated; a bad one is logged.
        static_file = str(self._node.declare_parameter("static_geometry_file", "").value or "")
        base_frame = str(self._node.declare_parameter("base_frame", "").value or "")
        self._pub_static = None
        if static_file and base_frame:
            from openral_core import ROSConfigError

            self._pub_static = self._node.create_publisher(
                MarkerArray, STATIC_GEOMETRY_MARKERS_TOPIC, latched
            )
            try:
                self._pub_static.publish(static_geometry_markers(static_file, base_frame))
            except ROSConfigError:
                log.exception("bucket2: static_geometry_file unreadable — not drawn")
        # Voxels inside a declared box fixture are drawn once, by the fixture's marker.
        self._hidden_boxes: list[tuple[NDArray[np.float64], NDArray[np.float64]]] = []
        if static_file and bool(self._node.declare_parameter("hide_static_voxels", True).value):
            try:
                self._hidden_boxes = static_boxes(static_file)
            except (OSError, ValueError):
                log.exception("bucket2: static boxes unreadable — every voxel drawn")

        # Kernel stops, drawn where they happened. The voxel a stop names is an index into
        # the grid the kernel checked: kept here by origin (the last few) to map it back.
        import collections

        from openral_msgs.msg import FailureTrigger

        self._grids: collections.deque[
            tuple[
                str,
                tuple[float, float, float],
                float,
                tuple[int, int, int],
                tuple[float, float, float, float],
            ]
        ] = collections.deque(maxlen=16)
        self._stops: list[tuple[str, tuple[float, float, float], str]] = []
        self._pub_collisions = self._node.create_publisher(
            MarkerArray, COLLISION_MARKERS_TOPIC, latched
        )
        failure_qos = rclpy.qos.QoSProfile(
            reliability=rclpy.qos.ReliabilityPolicy.RELIABLE,
            history=rclpy.qos.HistoryPolicy.KEEP_LAST,
            depth=50,
        )
        self._sub_failure = self._node.create_subscription(
            FailureTrigger, "/openral/failure/safety", self._on_failure, failure_qos
        )

        self._open_viz_clouds()
        log.info("bucket2_markers node ready", attach_link_tf_frames=self._tf_frames)

    # ------------------------------------------------------------------
    # Subscription callbacks
    # ------------------------------------------------------------------

    def _open_viz_clouds(self) -> None:
        """Viewer copies of the depth cameras' clouds (sensor QoS both ways: latest wins)."""
        import rclpy.qos
        from sensor_msgs.msg import PointCloud2

        sensor_qos = rclpy.qos.QoSProfile(
            reliability=rclpy.qos.ReliabilityPolicy.BEST_EFFORT,
            history=rclpy.qos.HistoryPolicy.KEEP_LAST,
            depth=1,
        )
        topics = self._node.declare_parameter("camera_cloud_topics", [""]).value or []
        self._viz_max = int(
            self._node.declare_parameter("viz_cloud_max_points", VIZ_CLOUD_MAX_POINTS).value
        )
        self._viz_max_hz = float(
            self._node.declare_parameter("viz_cloud_max_hz", VIZ_CLOUD_MAX_HZ).value
        )
        self._viz_last: dict[
            int, float
        ] = {}  # id(viewer publisher) -> monotonic s of its last cloud
        self._viz_qos = sensor_qos
        # [source topic, viewer publisher, source subscription or None]
        self._viz_clouds: list[list[Any]] = []
        for topic in dict.fromkeys(str(t) for t in topics if t):
            pub = self._node.create_publisher(PointCloud2, viz_cloud_topic(topic), sensor_qos)
            self._viz_clouds.append([topic, pub, None])
            log.info("bucket2_markers: viewer cloud", source=topic, max_points=self._viz_max)
        if self._viz_clouds:
            from rclpy.clock import Clock, ClockType

            # Steady time: under use_sim_time a paused /clock would stall it, and a
            # viewer that subscribes meanwhile would get no cloud until sim time moves.
            self._node.create_timer(
                1.0, self._follow_viz_viewers, clock=Clock(clock_type=ClockType.STEADY_TIME)
            )

    def _follow_viz_viewers(self) -> None:
        """Subscribe to a source cloud only while its viewer copy has a subscriber.

        An unwatched cloud is then never received at all, and the self filter, which
        copies its colour cloud only while that has a subscriber, does no work for it.
        """
        from sensor_msgs.msg import PointCloud2

        for entry in self._viz_clouds:
            topic, pub, sub = entry
            watched = pub.get_subscription_count() > 0
            if watched and sub is None:
                entry[2] = self._node.create_subscription(
                    PointCloud2,
                    topic,
                    lambda msg, pub=pub: self._on_camera_cloud(msg, pub),
                    self._viz_qos,
                )
            elif not watched and sub is not None:
                self._node.destroy_subscription(sub)
                entry[2] = None

    def _on_camera_cloud(self, msg: Any, pub: Any) -> None:  # reason: rclpy types are untyped
        """Publish ``msg`` thinned to ``viz_cloud_max_points`` (see :func:`decimate_cloud`)."""
        import time

        from sensor_msgs.msg import PointCloud2, PointField

        # Steady time, like the viewer timer: a paused sim clock must not stall viewers.
        now = time.monotonic()
        if not viz_cloud_due(self._viz_last.get(id(pub)), now, self._viz_max_hz):
            return  # dropped before thinning: a skipped frame costs nothing
        x = next((f for f in msg.fields if f.name == "x"), None)
        if x is None or x.datatype != PointField.FLOAT32 or msg.is_bigendian:
            return  # not a float32 little-endian xyz cloud: nothing a viewer reads
        data, count = decimate_cloud(
            memoryview(msg.data),  # no copy of a camera-rate cloud before thinning
            int(msg.point_step),
            x.offset,
            self._viz_max,
            width=int(msg.width),
            row_step=int(msg.row_step),
        )
        out = PointCloud2()
        out.header = msg.header
        out.height = 1
        out.width = count
        out.fields = msg.fields
        out.is_bigendian = False
        out.point_step = msg.point_step
        out.row_step = msg.point_step * count
        out.data = data
        out.is_dense = True
        pub.publish(out)
        self._viz_last[id(pub)] = now

    def _on_world_voxels(self, msg: OccupancyVoxels) -> None:
        """Convert OccupancyVoxels → PointCloud2 and publish."""
        from sensor_msgs.msg import PointCloud2, PointField

        origin = (msg.origin.x, msg.origin.y, msg.origin.z)
        size = (int(msg.size_x), int(msg.size_y), int(msg.size_z))
        occupancy = np.asarray(msg.occupancy)
        resolution = float(msg.resolution)
        # The grid's lattice is the OctoMap's; without its rotation every voxel
        # is drawn somewhere the obstacle is not.
        orientation = (
            float(msg.orientation.x),
            float(msg.orientation.y),
            float(msg.orientation.z),
            float(msg.orientation.w),
        )

        self._grids.append((str(msg.header.frame_id), origin, resolution, size, orientation))
        try:
            centers = occupied_voxel_centers(origin, resolution, size, occupancy, orientation)
        except ValueError:
            log.exception("bucket2: malformed OccupancyVoxels message — skipping")
            return

        points: NDArray[np.float64] = np.asarray(centers, dtype=np.float64).reshape(-1, 3)
        if self._hidden_boxes and len(points):
            points = points[outside_boxes(points, self._hidden_boxes, resolution)]

        cloud = PointCloud2()
        cloud.header = msg.header
        cloud.height = 1
        cloud.width = len(points)
        cloud.is_dense = True
        cloud.is_bigendian = False

        # xyz as three float32 fields (4 bytes each, 12 bytes per point)
        cloud.fields = [
            PointField(name="x", offset=0, datatype=PointField.FLOAT32, count=1),
            PointField(name="y", offset=4, datatype=PointField.FLOAT32, count=1),
            PointField(name="z", offset=8, datatype=PointField.FLOAT32, count=1),
        ]
        cloud.point_step = 12
        cloud.row_step = cloud.point_step * cloud.width

        cloud.data = np.asarray(points, dtype="<f4").tobytes()

        self._pub_cloud.publish(cloud)
        log.debug("bucket2: published world_voxels_cloud", points=len(points))

    def _on_failure(self, msg: object) -> None:
        """A kernel collision stop → a red marker where it happened (latched, accumulated)."""
        import json

        from openral_msgs.msg import FailureTrigger

        if msg.kind != FailureTrigger.KIND_COLLISION:  # type: ignore[attr-defined]
            return
        try:
            ev = json.loads(msg.evidence_json)  # type: ignore[attr-defined]
            link_a, other = str(ev["link_a"]), str(ev["link_b_or_object"])
        except (ValueError, KeyError, TypeError):
            log.exception("bucket2: collision evidence unreadable — not drawn")
            return
        label = f"STOP {link_a}"
        if other.startswith("voxel_"):
            want = ev.get("world_grid_origin_m")
            grid = next(
                (
                    g
                    for g in reversed(self._grids)
                    if want is None or np.allclose(g[1], want, atol=1e-6)
                ),
                None,
            )
            if grid is None:
                log.warning("bucket2: no grid matching the stop's origin — not drawn", origin=want)
                return
            frame, origin, res, size, orientation = grid
            xyz = voxel_center(int(other[len("voxel_") :]), origin, res, size, orientation)
        else:
            frame, xyz, label = link_a, (0.0, 0.0, 0.0), f"STOP {link_a} vs {other}"
        self._stops.append((frame, xyz, label))
        self._pub_collisions.publish(collision_markers(self._stops))

    def _on_attachment_state(self, msg: object) -> None:
        """Convert AttachmentState → MarkerArray (DELETEALL + re-add) and publish."""
        from openral_core import ROSConfigError

        try:
            markers = attachment_markers(msg, self._tf_frames)
        except (ValueError, ROSConfigError):
            log.exception("bucket2: malformed AttachmentState message — skipping")
            return
        self._pub_attachments.publish(markers)

    def spin(self) -> None:
        """Block and spin the node until shutdown."""
        import rclpy

        rclpy.spin(self._node)

    def destroy(self) -> None:
        """Tear down the node."""
        self._node.destroy_node()


def main() -> None:
    """Entry point for the ``bucket2_markers`` console script."""
    import rclpy

    rclpy.init()
    node = Bucket2MarkersNode()
    try:
        node.spin()
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy()
        rclpy.shutdown()
