# python/hal/src/openral_hal/sim_sensor_bridge.py
"""Shared sim-sensor + viewer bridge for scene-attached HAL lifecycle nodes.

Republishes whatever a sim HAL (``SimAttachedHAL``: a scene-attached
``SimAttachedHAL`` or a MuJoCo twin) exposes — RGB camera frames
(``read_images``) on ``/openral/cameras/<n>/image`` and an optional live
``mujoco.viewer`` — for any manifest-driven node, so franka/ur5e/... reach
deploy-sim scene+camera+viewer parity without per-package wiring. Phase 2
adds ``/scan`` + depth ``PointCloud2``. rclpy is imported lazily so the
module stays import-safe in pure-Python CI.

It also owns the E-stop ground-truth record: one
``sim.estop_ground_truth_snapshot`` line per kernel stop — MuJoCo contacts,
near-miss distances, joint state, base TF, and the candidate chunk the
kernel was checking — so a stop can be adjudicated real-vs-false after the
fact (on Isaac: PhysX contacts, ``isaac_estop_ground_truth_record``).
Diagnostics only: nothing on that path gates, delays, or alters actuation.
"""

from __future__ import annotations

import contextlib
import copy
import functools
import json
import math
import os
import struct
import subprocess
import sys
import time
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import structlog
from openral_core import CameraTopicKind, camera_topic, sensor_name_to_slot

from openral_hal._gl_context import release_gl_context
from openral_hal.convex_distance import ConvexDistance, convex_geom_distance
from openral_hal.mobile_base_bridge import describes_mobile_base

# Throttle dashboard thumbnail emission to ~1 Hz per camera (1e9 ns).
# The live ROS topic stays at the higher camera_rate_hz; only the OTel
# ``sensors.read_latest`` span is rate-limited to avoid ballooning OTLP
# payload with redundant thumbnails (the dashboard polls at ~1 Hz anyway).
_THUMB_INTERVAL_NS = 1_000_000_000
_IMAGE_DIM = 3  # HWC ndarray
# How far (pixels) a depth raster's principal point may sit from its centre and still
# be the image MuJoCo renders from that camera (``_render_registered_colour``).
_REGISTERED_PRINCIPAL_TOL_PX = 0.5
_RGB_CHANNELS = 3
#: The finest stride the MuJoCo depth camera's colour image is rendered at, unless
#: ``depth_pixel_stride`` names one: the pre-#883 default, so a 1920x1080 head_zed keeps
#: its 480x270 colour for the segmenter and the depth estimator while its depth is cast
#: at the ray budget. Consumers resample masks to the depth raster.
_DEPTH_COLOUR_STRIDE = 4
# Cap on the pre-attach occupancy snapshot (#272). A partial set would answer
# "not pre-existing" for cells it never looked at, so an over-large grid is
# refused and reported truncated instead of sampled.
_MAX_PREATTACH_CELLS = 2_000_000

# Below this a quaternion carries no usable direction; keep the identity
# rotation rather than dividing by ~0.
_DEGENERATE_QUAT_NORM = 1e-12

# -- E-stop ground-truth snapshot bounds --
# Near-miss probe: kernel stops on a mm-cm margin, so MuJoCo's contact list is
# usually empty; ground truth is signed geom distance (convex_distance.
# convex_geom_distance, not mj_geomDistance — two silent failure modes on
# RoboCasa-fixture/panda-mesh pairs, see that module's docstring) for pairs
# whose bounding spheres are within this gap, closest-first, truncated to a
# few. Old caps (256/8) saturated on mobilebase-floor pairs at 0-2mm and hid
# an arm 17-30mm inside a freezer door; fixed by scoping to
# kernel_checked_body_ids(), these caps are the backup. Costs ~2-4ms/pair vs
# ~9us, so candidates are pre-thinned by a certified distmax_m
# (separating-axis) window: 1-24 of 74-259 candidates solved, ~0.1-0.7s/
# snapshot on the 4 RoboCasa matrix scenes.
_NEAREST_PROBE_DISTMAX_M = 0.10
_NEAREST_PROBE_MAX_CALLS = 4096
_NEAREST_PROBE_MAX_PAIRS = 32
# Wall-time budget for the exact solves of ONE snapshot, all probes together. The
# snapshot runs on the HAL node's single-threaded executor, the thread that also
# handles ``/openral/estop_cleared``: two overlapping so100 mesh hulls once held it
# for 14.5 s, past the live test's 10 s clear timeout. Once the budget is spent the
# remaining pairs are no longer solved: a pair the window test cannot reject is
# recorded ``method="solve-skipped"`` (uncertified, only its lower bound) and counted
# in ``solve_skipped_pairs``, so the omission is visible, never read as "nothing
# was near". An overlapping pair still being solved then is given up too (18 s for one
# so100 pair on a loaded CPU, which held a person's reset back): it is recorded as
# overlapping, ``method="gjk-overlap"``, uncertified, its depth not measured.
_SNAPSHOT_SOLVE_BUDGET_S = 2.0
# Voxel-backing probe: rays per cube axis, per side. The cube is sampled by
# three orthogonal `rays_per_axis**2` ray fans (one per base-frame axis), so
# the cost is `3 * n**2` `mj_ray` calls — 27 at the default, once, at a
# terminal event. A depth-derived occupancy cell is always backed by a
# *surface*, so surface sampling is the right test (see
# ``voxel_backing_record``).
_VOXEL_BACKING_RAYS_PER_AXIS = 3
# Tolerance on |q|^2 for a published grid orientation. Wide enough for a
# quaternion that has been through a wire round-trip, far too tight for the
# all-zero one an unset field carries.
_QUAT_NORM_TOL = 1e-6
# Ray start stand-off outside the cube face, as a fraction of the cell size.
# Large enough that a surface lying exactly on the face is still struck,
# small enough that geometry outside the cell is never attributed to it.
_VOXEL_BACKING_EPS_FRACTION = 0.01
# Cap on backing geoms reported per cell; a cell is 25 mm across and cannot
# plausibly be backed by more distinct geoms than this.
_VOXEL_BACKING_MAX_GEOMS = 8
# Cartesian dimensions — a grid size, an origin and a half-extent triple.
_XYZ = 3
# Emitted verbatim on every stop line. ``ncon`` is NOT a penetration oracle:
# MuJoCo contype/conaffinity exclusions can suppress contacts entirely
# (observed in the field — an arm 30 mm inside a freezer door with
# ``ncon == 0``), so the near-miss probe is the adjudicator.
_CONTACTS_CAVEAT = (
    "robot_world_contacts==0 does NOT mean no interpenetration: MuJoCo "
    "contype/conaffinity exclusions can suppress contacts entirely (field-"
    "observed: arm 30mm inside a freezer door with ncon==0). Adjudicate with "
    "the nearest_*_pairs probes, not with the contact list. Those probes "
    "measure only between SOLID geoms, on EVERY side — robot, payload and "
    "world (a geom with neither contype nor conaffinity is a marker or a "
    "visual shell, not an obstacle, and is excluded; the counts are in "
    "nearest_*_coverage.noncollidable_{world,side,other}_geoms_excluded); a "
    "pair whose bitmasks merely fail to meet each other is still measured, "
    "because suppression is a property of the pair, not of the geom."
)
# Candidate chunks retained for predicted-horizon reconstruction. The kernel
# checks the chunk it has just received; a small ring covers the delivery
# race between ``/openral/candidate_action`` and ``/openral/estop`` without
# unbounded growth.
_CANDIDATE_CHUNK_HISTORY = 3
# A collision evidence older than this is not attributed to the stop being
# snapshotted (0.5 s ≫ the kernel's publish-then-estop gap, ≪ a rollout).
_ESTOP_EVIDENCE_WINDOW_NS = 500_000_000

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from builtin_interfaces.msg import Time
    from openral_core import RobotDescription
    from openral_core.depth_extrinsic import OpticalMount
    from openral_core.schemas import SensorSpec
    from sensor_msgs.msg import LaserScan

    from openral_hal.proprio_snapshot import ProprioFrame

log = structlog.get_logger(__name__)

#: At most one ``/scan`` problem warning of a kind per this many ns (the publisher thread
#: would otherwise log one per observation).
_SCAN_WARN_PERIOD_NS = 10_000_000_000

__all__ = [
    "SimSensorBridge",
    "attached_model_slip",
    "candidate_chunk_digest",
    "collision_model_mesh_slop",
    "constant_scan_no_hit_ranges",
    "estop_ground_truth_snapshot",
    "grid_current_at",
    "grid_with_origin",
    "initial_configuration_stop_record",
    "isaac_estop_ground_truth_record",
    "kernel_checked_body_ids",
    "next_scan_due",
    "occupied_cell_keys",
    "preattach_verdict",
    "scan_ranges_on_wire",
    "should_idle_step",
    "voxel_backing_record",
]


def grid_settles_attachment(
    *,
    source_stamp_ns: int,
    transparent_depth_ns: int,
    grid_attachment_revision: int,
    required_revision: int,
) -> bool:
    """Does a world-voxel grid end an attachment's perception barrier?

    It must be later than the transparent depth frame the barrier counted AND carry that
    attachment's clearing: the octomap bridge stamps every grid with the attachment revision it
    had applied (``OccupancyVoxels.attachment_revision``, 0 = it certified nothing). A fresh
    grid the bridge built before it consumed the revision still holds the payload's own cells
    (#418 r7po_on1: the kernel stopped on the held orange 167 ms before the clear landed).
    Ordering only: no kernel check is skipped or relaxed.

    Example:
        >>> grid_settles_attachment(
        ...     source_stamp_ns=11,
        ...     transparent_depth_ns=10,
        ...     grid_attachment_revision=7,
        ...     required_revision=7,
        ... )
        True
        >>> grid_settles_attachment(
        ...     source_stamp_ns=11,
        ...     transparent_depth_ns=10,
        ...     grid_attachment_revision=6,
        ...     required_revision=7,
        ... )
        False
    """
    return source_stamp_ns > transparent_depth_ns and grid_attachment_revision >= required_revision


#: Wall seconds the barrier's voxel wait may last before it says so (it still never releases early).
BARRIER_VOXEL_WARN_S = 5.0


def constant_scan_no_hit_ranges(*, n_beams: int, max_range_m: float) -> list[float]:
    """Return an ``n_beams``-long list with every beam clamped to ``max_range_m``.

    The synthetic fan used when no live MuJoCo handle is bound (the in-process
    digital twin has no scene to ray-cast), in the ray-casters' convention: a
    beam that hit nothing reads ``max_range_m``. ``/scan`` carries those beams as
    ``+inf`` (``scan_ranges_on_wire``). Pure (no rclpy) so it is unit-testable
    in isolation.

    Example:
        >>> constant_scan_no_hit_ranges(n_beams=3, max_range_m=12.0)
        [12.0, 12.0, 12.0]
    """
    return [float(max_range_m)] * int(n_beams)


def next_scan_due(next_due_ns: int | None, now_ns: int, rate_hz: float) -> int | None:
    """When the scan after one observed at ``now_ns`` is due, or ``None`` if this one is not.

    ``next_due_ns`` is what the previous call returned (``None`` before the first scan).
    The schedule advances by whole periods (``1 / rate_hz``, sim time, due 1 % early for
    integer-ns step rounding), so steps that do not divide the period still average the
    configured rate instead of losing the remainder at every scan. It resyncs to
    ``now_ns`` when it fell more than a period behind (a pause) and when sim time went
    back past the last scan's slot (a reset), so neither bursts nor silences ``/scan``.

    Example:
        >>> next_scan_due(None, 0, 10.0)
        100000000
        >>> next_scan_due(100_000_000, 50_000_000, 10.0) is None  # inside the period
        True
        >>> next_scan_due(100_000_000, 166_000_000, 10.0)  # late: the phase is kept
        200000000
    """
    period_ns = int(1e9 / max(rate_hz, 1.0))
    if next_due_ns is None or now_ns < next_due_ns - period_ns:
        return now_ns + period_ns
    # 1 % slack: integer-ns sim steps (3 x 33_333_333 ns at 30 Hz) land a few ns short.
    slack_ns = period_ns // 100
    if now_ns < next_due_ns - slack_ns:
        return None
    following = next_due_ns + period_ns
    return following if following - slack_ns > now_ns else now_ns + period_ns


def scan_ranges_on_wire(ranges: Sequence[float], *, max_range_m: float) -> list[float]:
    """The ``LaserScan.ranges`` for a ray-cast fan: a beam that hit nothing is ``+inf``.

    The ray-casters clamp a missed beam to ``max_range_m``; a real lidar driver
    publishes ``+inf`` for it (REP-117). On the wire ``max_range_m`` reads as a return:
    Karto's range check is inclusive, so slam_toolbox took every missed beam as a wall
    point riding with the robot, and those points dragged its scan match towards "did
    not move". In a 20 m walled MuJoCo room it under-counted travel by ~14 % (4.31 m
    true, 3.72 m mapped), and Nav2 drove past its goals. Nav2 discards ``+inf``
    (``inf_is_valid`` off), as it does on hardware: a beam clears the costmap only
    up to a return, so free space with nothing in range is not cleared, on the
    real lidar as here. ``inf_is_valid`` stays off because the payload filter's
    dropped beams are ``+inf`` too, and clearing through a payload could erase a
    real obstacle behind it (``payload_scan_filter_node``).

    Example:
        >>> scan_ranges_on_wire([1.5, 12.0, 12.0001], max_range_m=12.0)
        [1.5, inf, inf]
        >>> scan_ranges_on_wire([5.599999904632568], max_range_m=5.6)  # float32(5.6)
        [inf]
    """
    # The ray-casters clamp in float32; float32(5.6) is just below the float64 5.6, so
    # the clamp must be compared at float32 precision or it reads as a return.
    limit = min(max_range_m, struct.unpack("f", struct.pack("f", max_range_m))[0])
    return [float(r) if r < limit else math.inf for r in ranges]


@functools.lru_cache(maxsize=1)
def glfw_display_usable() -> bool:
    """Whether GLFW can open a display here, probed in a child process.

    MuJoCo's viewer initialises GLFW in C, and a failure there (``mju_error``) exits
    the whole process: a ``DISPLAY`` that is set but unreachable, or a
    ``WAYLAND_DISPLAY`` without a Wayland session, cannot be caught in-process. The
    child takes that exit instead. Cached: the answer does not change while the node
    runs.

    Example:
        >>> isinstance(glfw_display_usable(), bool)
        True
    """
    if not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
        return False
    probe = "import sys; from mujoco.glfw import glfw; sys.exit(0 if glfw.init() else 1)"
    try:
        done = subprocess.run(  # reason: our own interpreter, a fixed script
            [sys.executable, "-c", probe], capture_output=True, timeout=10.0, check=False
        )
    except (OSError, subprocess.TimeoutExpired):
        return False
    return done.returncode == 0


def should_idle_step(
    now_ns: int,
    last_action_ns: int,
    idle_hold_ns: int,
    *,
    step_while_active: bool = False,
) -> bool:
    """Return True iff the sim-only idle stepper should advance the env now.

    Scene-attached environments yield to active skills: they step with a
    zero/HOLD action only when no real action arrived within the idle-hold
    window. Bare ``MujocoArmHAL`` opts into ``step_while_active`` because its
    ``send_action`` advances only one physics tick; the wall-time stepper must
    keep integrating the current control target or simulation time, camera
    timers, and ``/clock`` collapse during a rollout.

    Pure (no rclpy / no I/O) so it is unit-testable in isolation. The
    single-threaded rclpy executor guarantees the idle timer and
    ``_on_safe_action`` never run concurrently, so this timestamp comparison
    alone is a sufficient hand-off — no lock is needed.

    Args:
        now_ns: Current monotonic clock in nanoseconds (``time.monotonic_ns()``).
        last_action_ns: Monotonic ns of the last real action through the HAL's
            ``send_action`` (``SimAttachedHAL.last_action_ns``); ``0`` if none.
        idle_hold_ns: Quiet window in ns. A real action within this window of
            ``now_ns`` suppresses the idle tick.
        step_while_active: Keep stepping despite recent actions. Used only by
            bare MuJoCo arms whose action path does not advance wall time.

    Returns:
        ``True`` to idle-step now, ``False`` to yield to a recent action.

    Example:
        >>> should_idle_step(now_ns=1_000_000_000, last_action_ns=0, idle_hold_ns=200_000_000)
        True
        >>> should_idle_step(
        ...     now_ns=1_000_000_000, last_action_ns=950_000_000, idle_hold_ns=200_000_000
        ... )
        False
    """
    return step_while_active or now_ns - last_action_ns >= idle_hold_ns


def _raster_point_colours(depth: Any, rgb: Any, clearing: Any) -> Any:
    """Each ``points_from_depth_grid`` point's colour, read off its own raster pixel.

    The cloud is the raster's measured (``> 0``) and cleared pixels in row-major order,
    so each point takes its pixel's colour exactly (no re-projection, which can land on
    the neighbouring pixel); a clearing endpoint (the robot occluded that ray) is grey.

    Example:
        >>> import numpy as np
        >>> depth = np.array([[0.0, 2.0], [0.0, 0.0]], dtype=np.float32)
        >>> rgb = np.arange(12, dtype=np.uint8).reshape(2, 2, 3)
        >>> clearing = np.array([[True, False], [False, False]])
        >>> _raster_point_colours(depth, rgb, clearing).tolist()
        [[128, 128, 128], [3, 4, 5]]
        >>> _raster_point_colours(depth, rgb, None).tolist()
        [[3, 4, 5]]
    """
    import numpy as np

    measured = np.asarray(depth) > 0.0
    selected = measured if clearing is None else measured | np.asarray(clearing, dtype=bool)
    return np.where(measured[selected][:, None], rgb[selected], np.uint8(128)).astype(np.uint8)


def _rgb8_image(rgb: Any, *, frame_id: str, stamp: Any) -> Any:
    """Pack an ``(H, W, 3)`` uint8 array as an ``rgb8`` ``sensor_msgs/Image``."""
    from sensor_msgs.msg import Image as RosImage

    h, w = int(rgb.shape[0]), int(rgb.shape[1])
    msg = RosImage()
    msg.header.stamp = stamp
    msg.header.frame_id = frame_id
    msg.height = h
    msg.width = w
    msg.encoding = "rgb8"
    msg.is_bigendian = 0
    msg.step = 3 * w
    msg.data = rgb.astype("uint8").tobytes()
    return msg


def frame_stamp_ns(
    node_now_ns: int,
    frame_time_ns: int | None,
    sim_now_ns: int | None,
    *,
    on_sim_clock: bool = False,
) -> int:
    """Stamp for a sim sensor frame: the sim time it shows.

    On the sim clock itself (``on_sim_clock``: the node's ROS time is driven by
    ``/clock``, which the HAL publishes from this same sim) the stamp IS
    ``frame_time_ns``. Otherwise it is the node's now minus the frame's age on the sim
    clock, as below. The age form alone was early on the sim clock: the node's clock
    follows ``/clock`` one publish behind the HAL's newest ``sim_now_ns``, so a frame read
    right after a step was stamped one or more control periods before the time it shows
    (issue #418 run sf_dr2: robot returns matched the joint state 67-400 ms after the
    cloud stamp), and the robot self-filter posed the arm too early.

    A renderer can deliver a frame steps after the physics state it shows (Isaac's
    RTX pipeline: 4 steps, 133 ms at 30 Hz), and the HAL reports the sim time each
    frame shows (``SimAttachedHAL.read_image_times``). Stamping at the node's now
    labelled that frame as current (issue #361). Its age, ``sim_now_ns -
    frame_time_ns``, carries into any clock domain by the same rule as the
    joint-state republish (``joint_state_republish_stamp_ns``), so the frame pairs
    with joint states and TF at the time it shows. No frame time or sim clock, or a
    negative or >5 s age (another clock domain), keeps the node's now.

    Example:
        >>> frame_stamp_ns(10_000_000_000, 2_000_000_000, 2_133_000_000)
        9867000000
        >>> frame_stamp_ns(10_000_000_000, None, 2_133_000_000)
        10000000000
        >>> frame_stamp_ns(2_066_000_000, 2_000_000_000, 2_133_000_000, on_sim_clock=True)
        2000000000
    """
    if frame_time_ns is None or sim_now_ns is None:
        return node_now_ns
    from openral_hal.lifecycle import joint_state_republish_stamp_ns

    return joint_state_republish_stamp_ns(
        node_now_ns,
        frame_time_ns,
        wall_now_ns=sim_now_ns,
        sim_time_ns=frame_time_ns if on_sim_clock else None,
    )


def _frame_for_camera(images: dict[str, Any], obs_key: str, name: str) -> Any:
    """Resolve a camera's frame from a ``read_images()`` dict, or ``None``.

    The sim backends behind ``SimAttachedHAL`` key their frame dicts by
    different conventions: a scene-attached rollout (LIBERO /
    robocasa) keys by the VLA slot (``obs_key`` — ``camera1`` / ``camera2``),
    while the ``MujocoTwinRollout`` of a ``MujocoArmHAL`` (bare or composed
    digital twin) keys by the sensor ``name``. Try the slot first, then fall
    back to the name so both conventions resolve.

    Without the fallback, so101's slot ``camera1`` never matched its
    MujocoArmHAL frame keyed ``front`` and no frame ever published (issue #88);
    openarm was unaffected only because its sensor names equal their VLA slots.
    """
    arr = images.get(obs_key)
    if arr is None and name != obs_key:
        arr = images.get(name)
    return arr


def _optical_frame_rgb_cameras(sensors: Any) -> list[Any]:
    """RGB camera specs that own a dedicated ``*_optical_frame``.

    These are the cameras ``SimSensorBridge._publish_camera_optical_tfs``
    broadcasts a live ``base_frame -> <camera>_optical_frame`` TF for, so the
    world-state object-lift can project the world voxel map into them. A camera
    whose ``frame_id`` is a robot link (e.g. an eye-in-hand at ``panda_hand``)
    already has TF from ``robot_state_publisher`` and is excluded. Pure (no
    rclpy / MuJoCo) so it is unit-testable in isolation.
    """
    return [
        s
        for s in sensors
        if getattr(s, "modality", None) == "rgb"
        and str(getattr(s, "frame_id", "")).endswith("_optical_frame")
    ]


def _static_optical_mount(
    spec: SensorSpec, sensors: Sequence[SensorSpec], *, backend_places_depth: bool
) -> OpticalMount | None:
    """The ``OpticalMount`` whose optical child the bridge latches on /tf_static, or ``None``.

    ``openral_core.depth_extrinsic.optical_mount`` of ``spec`` over ``sensors`` (so the
    frame is the one ``image_frame_id`` and the real deploy launch name), where the mount
    frame is body-convention and so needs the child. ``None`` too for a depth sensor's
    mount on a backend that places depth cameras itself (``backend_places_depth``: a
    non-MuJoCo backend such as Isaac ships each depth frame with the camera's own pose,
    which the depth leg broadcasts as ``base -> <that optical frame>`` on /tf): a frame
    has one parent. Pure (no rclpy / MuJoCo), so it is unit-testable in isolation.

    Example:
        >>> from openral_core import RobotDescription
        >>> arm = RobotDescription.from_yaml("robots/openarm/robot.yaml").sensors
        >>> top = next(s for s in arm if s.name == "top")
        >>> _static_optical_mount(top, arm, backend_places_depth=False)[1:]
        ('zed_camera_link', 'zed_camera_link_optical_frame')
        >>> _static_optical_mount(top, arm, backend_places_depth=True) is None  # live
        True
    """
    from openral_core.depth_extrinsic import optical_mount

    from openral_hal.depth_cloud import is_depth_sensor

    placed = optical_mount(spec, sensors)
    if placed is None or placed.optical == placed.frame:
        return None
    if backend_places_depth and is_depth_sensor(placed.sensor):
        return None
    return placed


def _body_record(model: Any, data: Any, body_id: int) -> dict[str, object]:
    """MJCF body id → ``{id, name, world_xyz, world_quat_wxyz}``, the body's world pose.

    Both halves are load-bearing, and for a long time only the first was here.
    A *position* does not place a body: reconstructing a recorded stop drives
    the robot to ``robot_joint_state`` and then has to put the carried object
    back where it was, and without the orientation the payload lands at its
    reset attitude. Every payload-side distance in every round recorded before
    this reconstructed a different configuration than the one that stopped,
    which made the whole ``attached_payload`` stop class unadjudicable after
    the fact (#172) — a CLAUDE.md §1.8 violation in the producer.

    The orientation is all that is needed. A body's geoms are placed by
    ``geom_pos`` / ``geom_quat``, which are *model* constants rather than
    state, so ``(xpos, xquat)`` plus the same compiled model determines every
    geom of the body exactly. Articulated payloads are covered because
    ``attached_bodies`` carries the whole attached set, one record each.
    """
    import mujoco  # reason: optional sim dep

    return {
        "id": int(body_id),
        "name": mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, int(body_id)),
        "world_xyz": [round(float(value), 6) for value in data.xpos[int(body_id)]],
        "world_quat_wxyz": [round(float(value), 6) for value in data.xquat[int(body_id)]],
    }


def _body_names(model: Any, body_ids: frozenset[int]) -> list[str]:
    """Sorted MJCF names for ``body_ids`` (unnamed bodies dropped)."""
    import mujoco  # reason: optional sim dep

    names = (
        mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, int(body_id)) for body_id in body_ids
    )
    return sorted(str(name) for name in names if name)


def _contact_records(
    model: Any,
    data: Any,
    *,
    side: frozenset[int],
    other_excluded: frozenset[int],
) -> list[dict[str, object]]:
    """Live MuJoCo contacts crossing the ``side`` boundary, as JSON records.

    A contact is kept when exactly one of its two geoms sits on a body in
    ``side`` and the other body is not in ``other_excluded`` — i.e. the
    boundary the caller wants adjudicated (payload↔everything, or
    robot↔world once the payload bodies are excluded). Each record carries
    both geom names, both body names, both body world positions, the signed
    contact distance (negative = interpenetration, MuJoCo's own sign
    convention) and the contact point, so an offline tool can compare the
    kernel's evidence against the simulator's ground truth without the scene.

    The ``_a`` side is always the ``side`` member (MuJoCo orders a contact's
    geoms by id, which would otherwise put the payload / robot on either
    side depending on the scene's geom numbering).
    """
    import mujoco  # reason: optional sim dep

    records: list[dict[str, object]] = []
    for index in range(int(data.ncon)):
        contact = data.contact[index]
        geom_a, geom_b = int(contact.geom1), int(contact.geom2)
        body_a = int(model.geom_bodyid[geom_a])
        body_b = int(model.geom_bodyid[geom_b])
        if (body_a in side) == (body_b in side):
            continue
        if body_b in side:  # normalise: ``side`` member first
            geom_a, geom_b = geom_b, geom_a
            body_a, body_b = body_b, body_a
        if body_b in other_excluded:
            continue
        records.append(
            {
                "distance_m": round(float(contact.dist), 6),
                "geom_a": mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, geom_a),
                "geom_b": mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, geom_b),
                "body_a": mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, body_a),
                "body_b": mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, body_b),
                "body_a_world_xyz": [round(float(v), 6) for v in data.xpos[body_a]],
                "body_b_world_xyz": [round(float(v), 6) for v in data.xpos[body_b]],
                "position_xyz": [round(float(v), 6) for v in contact.pos],
            }
        )
    return records


def _pair_distance_lower_bound(model: Any, data: Any, side_geoms: Any, other_geoms: Any) -> Any:
    """A **finite** lower bound on the true distance of every candidate pair.

    The bounding-sphere bound ``|c_a - c_b| - r_a - r_b`` needs both radii, and
    MuJoCo reports ``geom_rbound == 0`` for the geoms that have no bounding
    sphere at all: planes and heightfields. Treating those as radius ``inf``
    scores every pair involving one at ``-inf``, which sorts them ahead of
    every finite pair and lets a handful of scene planes consume the whole
    exact-distance budget (a RoboCasa kitchen ships four — the room floor and
    its backing, each with a ``_vis`` twin).

    A plane needs no sphere: its exact distance to another geom's bounding
    sphere is ``|n · (c - p)| - r``, where ``n`` is the plane's local +z in
    world. That is still a valid lower bound and it is finite, so a floor
    ranks on merit against a cabinet. Heightfields keep ``-inf`` (no cheap
    bound exists, and scenes carry at most a couple).

    Returns:
        ``(len(side_geoms), len(other_geoms))`` float64 lower bounds.
    """
    import mujoco  # reason: optional sim dep
    import numpy as np

    xpos = np.asarray(data.geom_xpos, dtype=np.float64)
    xmat = np.asarray(data.geom_xmat, dtype=np.float64).reshape(-1, 3, 3)
    gtype = np.asarray(model.geom_type, dtype=np.int64)
    raw_rbound = np.asarray(model.geom_rbound, dtype=np.float64)
    rbound = np.where(raw_rbound <= 0.0, np.inf, raw_rbound)
    centre_gap = np.linalg.norm(
        xpos[side_geoms][:, None, :] - xpos[other_geoms][None, :, :], axis=-1
    )
    gap = centre_gap - rbound[side_geoms][:, None] - rbound[other_geoms][None, :]

    plane = int(mujoco.mjtGeom.mjGEOM_PLANE)

    def plane_bound(plane_ids: Any, point_ids: Any) -> Any:
        """``(len(plane_ids), len(point_ids))`` distances from planes to spheres."""
        # Plane surface normal = the geom frame's +z (third column of xmat).
        normals = xmat[plane_ids][:, :, 2]
        offsets = np.einsum("pk,pk->p", normals, xpos[plane_ids])
        signed = np.einsum("pk,ok->po", normals, xpos[point_ids]) - offsets[:, None]
        return np.abs(signed) - rbound[point_ids][None, :]

    side_planes = np.flatnonzero(gtype[side_geoms] == plane)
    other_planes = np.flatnonzero(gtype[other_geoms] == plane)
    if side_planes.size:
        gap[side_planes, :] = plane_bound(side_geoms[side_planes], other_geoms)
    if other_planes.size:
        gap[:, other_planes] = plane_bound(other_geoms[other_planes], side_geoms).T
    return gap


def _round_robin_candidates(gap: Any, distmax_m: float, max_calls: int) -> tuple[Any, int]:
    """Pick the exact-distance probe set, one side geom at a time.

    ``gap`` is the ``(n_side, n_other)`` bounding-sphere lower bound on the
    true geom distance. Ranking it *globally* and taking the first
    ``max_calls`` entries starves whole links: an unbounded geom
    (``geom_rbound == 0`` — every plane and heightfield in the scene) has no
    sphere, so every pair involving one scores ``-inf`` and sorts ahead of
    every finite pair. A RoboCasa kitchen has four such geoms (the room floor
    and its backing, each with a ``_vis`` twin) and a robosuite mobile Panda
    has ~70 geoms, so ~280 robot↔floor pairs monopolise a 256-call budget and
    the arm's genuine near-misses are never probed at all. The snapshot then
    reads "nothing was near link N" when the probe simply never looked —
    which is how a real stop gets adjudicated *false*.

    So spend the budget round-robin: every side geom contributes its own
    closest candidate before any side geom contributes its second, with the
    side geoms visited closest-first. Every robot geom is therefore probed at
    least once whenever ``max_calls >= n_side``, and the cost stays bounded by
    ``max_calls`` exactly as before.

    Args:
        gap: ``(n_side, n_other)`` float lower bounds (``-inf`` allowed).
        distmax_m: probe window; pairs above it are not candidates.
        max_calls: hard cap on exact distance solves.

    Returns:
        ``(pairs, n_candidates)`` — ``pairs`` is an ``(k, 2)`` int array of
        ``(row, col)`` indices into ``gap`` with ``k <= max_calls``, ordered
        by round-robin rank; ``n_candidates`` is how many pairs were within
        ``distmax_m`` in total, so the caller can report truncation.
    """
    import numpy as np

    valid = gap <= distmax_m
    per_row_counts = valid.sum(axis=1)
    n_candidates = int(per_row_counts.sum())
    if n_candidates == 0:
        return np.zeros((0, 2), dtype=np.int64), 0
    # Each row's candidates, closest-first; invalid entries sort to the end.
    row_order = np.argsort(np.where(valid, gap, np.inf), axis=1, kind="stable")
    # Visit the side geoms closest-first so a tie on rank still reports the
    # nearer link before the farther one.
    best_per_row = np.where(per_row_counts > 0, gap.min(axis=1), np.inf)
    rows = np.argsort(best_per_row, kind="stable")
    rows = rows[per_row_counts[rows] > 0]
    picked: list[tuple[int, int]] = []
    budget = min(int(max_calls), n_candidates)
    rank = 0
    while len(picked) < budget:
        for row in rows:
            if rank >= int(per_row_counts[row]):
                continue
            picked.append((int(row), int(row_order[row, rank])))
            if len(picked) >= budget:
                break
        rank += 1
    return np.asarray(picked, dtype=np.int64).reshape(-1, 2), n_candidates


def _nearest_pair_records(
    model: Any,
    data: Any,
    *,
    side: frozenset[int],
    other_excluded: frozenset[int] = frozenset(),
    other_included: frozenset[int] | None = None,
    within_side: bool = False,
    distmax_m: float,
    max_pairs: int,
    max_calls: int = _NEAREST_PROBE_MAX_CALLS,
    solve_deadline: float | None = None,
) -> tuple[list[dict[str, object]], dict[str, object]]:
    """Closest signed geom distances across the ``side`` boundary.

    The safety kernel stops on a *margin*, so a genuine stop usually leaves
    NO MuJoCo contact at the measured configuration — ``ncon`` alone cannot
    say whether a predicted ``-15 mm`` hit was real (contype/conaffinity
    exclusions can suppress a contact even at 30 mm of interpenetration).
    This measures signed distance (negative = interpenetration) for every
    ``side``↔other geom pair whose bounding spheres are within
    ``distmax_m``, ranked closest-first, truncated to ``max_pairs``.

    **The measurement is `convex_geom_distance`, not `mujoco.mj_geomDistance`
    — that call returns confidently wrong numbers on exactly the pair class
    this probe exists to adjudicate.** Measured on ``robocasa_fridge_drawer``
    layout 9, ``robot0_link7_collision`` vs
    ``fridge_right_group_freezer_door_main``: the default native-CCD path
    returned ``+0.000000`` via a 126.264 mm witness segment lying outside
    *both* geoms; libccd returned ``-57 mm`` / ``-352 mm`` through a 48 mm
    panel; certified truth is ``+0.148512 mm``. This is a degenerate
    configuration, not a distance regime — displacing the link a picometre
    gives the right answer — so no probe window avoids it, and a scene's
    reset pose is exactly where such configurations live. Every number this
    probe emits carries ``distance_certified``; the coverage block counts
    both certified and uncertified so a downstream adjudicator can refuse
    rather than believe
    (``tools/validation_matrix.py::probe_is_distance_certified``).

    The other side is either an explicit body set (``other_included`` — used
    for payload↔robot-link self-pairs, which are not "everything else") or,
    by default, every body outside ``side`` and ``other_excluded``.

    **Every side is restricted to solid geoms** — a geom with neither
    ``contype`` nor ``conaffinity`` cannot collide with anything and the
    kernel never checks it, so measuring against it manufactures
    meaningless penetrations. That rule used to apply only to the
    enumerated world side, which is how a purely visual mesh once carried
    a stop: the 2026-08-23 fridge round reported ``robot0_g42_vis ~
    fridge_main_group_g43`` at 0.000 m and was adjudicated
    ``real-contact``, while the nearest *solid* pair on the same link
    (``robot0_link7_collision``) was 2.5 mm clear. Both exclusion counts
    are reported (``noncollidable_side_geoms_excluded``,
    ``noncollidable_other_geoms_excluded``) so the omission is visible,
    and their presence is what lets a downstream adjudicator trust a 0 m
    pair at all. Applies to both sides — a body carries visual geoms
    alongside its collision ones, so scoping a side by body does not
    scope it to solid geometry.

    Bounded by construction: a vectorised distance-lower-bound prefilter
    (``_pair_distance_lower_bound``) reduces the O(n·m) pair set, then at
    most ``max_calls`` exact distance calls run, shared fairly across side
    geoms by ``_round_robin_candidates`` so no link is starved out of the
    report. Each call gets a **certified** window rejection first — a
    separating-axis bound that *proves* the pair is outside ``distmax_m``
    — which keeps the exact instrument affordable without weakening
    anything: a rejected pair was provably out of range, never
    heuristically dropped. Pure MuJoCo reads, no ROS.

    The prefilter is what a scene's floors used to defeat: MuJoCo reports
    ``geom_rbound == 0`` for geoms with no bounding sphere (planes,
    heightfields), and reading that as radius ``inf`` scored every such
    pair at ``-inf``, ahead of every finite pair. A plane is now bounded
    exactly (``|n · (c - p)| - r``), so a floor competes on real distance
    instead of pre-empting the queue. Round-robin bounds the residual: a
    heightfield still has no cheap bound and keeps ``-inf``, but it can
    cost each side geom only its first call, never the whole budget.

    Returns:
        ``(records, coverage)`` — ``records`` is the closest ``max_pairs``
        pairs; ``coverage`` reports how much of the candidate set the budget
        actually reached, so a *silent* omission can never be read as "nothing
        was near".
    """
    import mujoco  # reason: optional sim dep
    import numpy as np

    coverage: dict[str, object] = {
        "distmax_m": float(distmax_m),
        "candidate_pairs": 0,
        "probed_pairs": 0,
        "max_calls": int(max_calls),
        "truncated": False,
        "solve_skipped_pairs": 0,
        "side_geoms": 0,
        "side_geoms_probed": 0,
        "noncollidable_world_geoms_excluded": 0,
        "noncollidable_side_geoms_excluded": 0,
        "noncollidable_other_geoms_excluded": 0,
        # Both are reported so an UNCERTIFIED distance can never be read as a
        # certified one by omission. `certified_pairs` counts what a verdict
        # may rest on; `uncertified_pairs` counts what it may not.
        "certified_pairs": 0,
        "uncertified_pairs": 0,
        "distance_instrument": "openral_hal.convex_distance.convex_geom_distance",
    }
    body_of_geom = np.asarray(model.geom_bodyid, dtype=np.int64)
    if body_of_geom.size == 0:
        return [], coverage
    # A geom with NEITHER contype NOR conaffinity is not solid: MuJoCo can
    # never contact it and the kernel never checks one, so measuring against
    # it manufactures meaningless penetrations (round 5/6: payload "134 mm
    # inside cab_1_left_group_reg_main", a RoboCasa region marker; 2026-08-23:
    # a stop called `real-contact` on `robot0_g42_vis`, a visual shell). Same
    # rule the support producer draws (``_sim_attachment_evidence.
    # _support_candidate_geoms``). Applies to BOTH sides — a body carries
    # visual geoms alongside its collision ones, so scoping a side by BODY
    # does not scope it to solid geometry. Pairs whose bitmasks merely fail
    # to *meet* are still measured: suppression is a property of the pair,
    # not the geom, which is what the probe adjudicates.
    collidable = (np.asarray(model.geom_contype, dtype=np.int64) != 0) | (
        np.asarray(model.geom_conaffinity, dtype=np.int64) != 0
    )
    in_side = np.isin(body_of_geom, np.fromiter(side, dtype=np.int64, count=len(side)))
    side_geoms = np.flatnonzero(in_side & collidable)
    coverage["noncollidable_side_geoms_excluded"] = int(np.count_nonzero(in_side & ~collidable))
    if other_included is not None:
        in_other = np.isin(
            body_of_geom,
            np.fromiter(other_included, dtype=np.int64, count=len(other_included)),
        )
        # The two sides are normally disjoint (payload vs robot link), and
        # subtracting `side` keeps a body appearing in both from being measured
        # against itself. `within_side` is the case where the other side IS the
        # side (link vs link), where that subtraction would empty it outright —
        # the same-body and mirror masks below do that job instead.
        if not within_side:
            in_other = in_other & ~in_side
    else:
        excluded = np.isin(
            body_of_geom,
            np.fromiter(other_excluded, dtype=np.int64, count=len(other_excluded)),
        )
        in_other = ~in_side & ~excluded
        coverage["noncollidable_world_geoms_excluded"] = int(
            np.count_nonzero(in_other & ~collidable)
        )
    other_geoms = np.flatnonzero(in_other & collidable)
    coverage["noncollidable_other_geoms_excluded"] = int(np.count_nonzero(in_other & ~collidable))
    coverage["side_geoms"] = int(side_geoms.size)
    if side_geoms.size == 0 or other_geoms.size == 0:
        return [], coverage
    gap = _pair_distance_lower_bound(model, data, side_geoms, other_geoms)
    if within_side:
        # Probing a set against ITSELF (link<->link). Two pair classes are
        # excluded as +inf (not post-filtered, so they never consume an exact
        # call): (1) same body — a link's own geoms touch by construction, the
        # kernel skips them (`lb == lb2`), and a 0 m self-pair would bury the
        # pair that actually stopped; (2) the mirror — with one set on both
        # sides every pair appears twice, (a, b) and (b, a); keeping the
        # lower geom id (arbitrary but total) keeps exactly one.
        side_bodies = body_of_geom[side_geoms][:, None]
        other_bodies = body_of_geom[other_geoms][None, :]
        mirrored = side_geoms[:, None] >= other_geoms[None, :]
        gap = np.where((side_bodies == other_bodies) | mirrored, np.inf, gap)
    candidates, n_candidates = _round_robin_candidates(gap, distmax_m, max_calls)
    coverage["candidate_pairs"] = n_candidates
    coverage["probed_pairs"] = int(candidates.shape[0])
    coverage["truncated"] = bool(n_candidates > candidates.shape[0])
    coverage["side_geoms_probed"] = int(np.unique(candidates[:, 0]).size)
    if candidates.size == 0:
        return [], coverage
    probed: list[tuple[float, int, int, ConvexDistance]] = []
    uncertified = 0
    for row, col in candidates:
        geom_side = int(side_geoms[int(row)])
        geom_other = int(other_geoms[int(col)])
        measured = convex_geom_distance(
            model,
            data,
            geom_side,
            geom_other,
            distmax_m=float(distmax_m),
            # Past the snapshot's time budget only the cheap window rejection runs.
            exact=solve_deadline is None or time.monotonic() < solve_deadline,
            deadline=solve_deadline,  # nor does the pair being solved then run on
        )
        if measured.method == "beyond-window":
            continue  # PROVABLY nothing within the probe window for this pair
        if not measured.certified:
            uncertified += 1
        probed.append((measured.distance_m, geom_side, geom_other, measured))
    probed.sort(key=lambda item: item[0])
    coverage["certified_pairs"] = int(len(probed) - uncertified)
    coverage["uncertified_pairs"] = int(uncertified)
    coverage["solve_skipped_pairs"] = sum(
        1 for *_rest, measured in probed if measured.method == "solve-skipped"
    )
    records = [
        {
            **measured.as_record(),
            "geom_a": mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, geom_side),
            "geom_b": mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, geom_other),
            "body_a": mujoco.mj_id2name(
                model, mujoco.mjtObj.mjOBJ_BODY, int(model.geom_bodyid[geom_side])
            ),
            "body_b": mujoco.mj_id2name(
                model, mujoco.mjtObj.mjOBJ_BODY, int(model.geom_bodyid[geom_other])
            ),
        }
        for _distance, geom_side, geom_other, measured in probed[:max_pairs]
    ]
    return records, coverage


def kernel_checked_body_ids(model: Any, description: Any) -> frozenset[int]:
    """MJCF bodies for exactly the links the safety kernel collision-checks.

    The manifest's ``collision_geometry`` **is** the kernel's collision model:
    a link with no entry is deliberately invisible to the check. On
    ``panda_mobile`` that exempts ``base_link`` (the base parks ~1 cm from
    cabinets; base-vs-world is Nav2's costmap job); its two fingers are checked
    since #861 (``panda_finger_pair`` and the ``panda_finger_follower`` mimic link).

    Scoping the near-miss probe to this set is what makes a stop record
    readable on a mobile manipulator: probing the *whole* robot ranks the
    wheels' 0-2 mm floor contact above everything and buries the arm — which
    in the field very nearly produced a wrong verdict on a stop where the arm
    was 17-30 mm inside a freezer door.

    Resolution is exact, not name-mangled: a link is the MJCF body carrying
    the joint whose ``child_link`` names it, looked up through that joint's
    ``sim_joint_name`` (robosuite's ``robot0_joint7`` for ``panda_link7``),
    falling back to a body of the link's own name for jointless links.
    Returns an empty set when the manifest declares no collision geometry —
    the caller then has no kernel scope to honour and must say so.
    """
    return frozenset(kernel_checked_link_bodies(model, description).values())


def kernel_checked_link_bodies(model: Any, description: Any) -> dict[str, int]:
    """Map each kernel-checked link name to its MJCF body id.

    The name-keyed form of ``kernel_checked_body_ids`` — needed wherever a
    diagnostic has to line a manifest ``collision_geometry`` entry up with the
    MuJoCo geometry it is supposed to enclose (see
    ``collision_model_mesh_slop``). Links the model does not carry are
    simply absent, so the caller can report the shortfall rather than guess.
    """
    import mujoco  # reason: optional sim dep

    links = {g.link_name for g in getattr(description, "collision_geometry", [])}
    if not links:
        return {}
    out: dict[str, int] = {}
    # A mimic follower (panda_mobile's right finger) maps by its own sim joint too.
    edges = [*getattr(description, "joints", []), *getattr(description, "mimic_joints", [])]
    for joint in edges:
        if joint.child_link not in links or joint.child_link in out:
            continue
        jid = int(
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, joint.sim_joint_name or joint.name)
        )
        if jid >= 0:
            out[joint.child_link] = int(model.jnt_bodyid[jid])
    for link in links:  # jointless (welded) links, if the MJCF names them directly
        if link in out:
            continue
        bid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, link))
        if bid >= 0:
            out[link] = bid
    # A fixed attachment's child the MJCF names otherwise (panda_hand: robosuite's
    # `gripper0_right_right_gripper`, upstream's `hand`) is the first body carrying
    # geometry in the jointless subtree under its parent link's body (#864).
    for att in getattr(description, "fixed_attachments", []):
        if att.child_link in links and att.child_link not in out and att.parent_link in out:
            welded = _welded_geometry_body(model, out[att.parent_link])
            if welded is not None:
                out[att.child_link] = welded
    return out


def _welded_geometry_body(model: Any, parent: int) -> int | None:
    """First body (breadth first) with geoms in ``parent``'s jointless subtree, or ``None``."""
    queue = [b for b in range(model.nbody) if b != parent and model.body_parentid[b] == parent]
    while queue:
        body = queue.pop(0)
        if int(model.body_jntnum[body]) != 0:
            continue
        if int(model.body_geomnum[body]) > 0:
            return body
        queue += [b for b in range(model.nbody) if b != body and model.body_parentid[b] == body]
    return None


def welded_link_from_body(model: Any, description: Any, bodies: dict[str, int]) -> dict[str, Any]:
    """Per welded fixed-attachment link: the 4x4 taking its bound body's frame to the link's.

    ``kernel_checked_link_bodies`` binds a fixed attachment's child the MJCF names otherwise
    (panda_hand -> robosuite's ``gripper0_right_right_gripper``) to a body whose frame is not
    the manifest link's: RoboCasa's gripper root is turned 90 degrees about z and its mount
    sits 0.5 mm nearer the flange (CodeRabbit 4945161348). A consumer of body-local
    coordinates maps them with this; the body id alone stays right for probe scoping.
    Both frames are taken relative to the parent link's body: the body's by its static
    MJCF ``body_pos`` / ``body_quat`` chain (jointless, so pose-independent), the link's by
    the attachment's ``origin_xyz`` / ``origin_rpy``.
    """
    import numpy as np
    from openral_core.kinematics import transform_from_xyz_rpy

    out: dict[str, Any] = {}
    for att in getattr(description, "fixed_attachments", []):
        body, parent = bodies.get(att.child_link), bodies.get(att.parent_link)
        if body is None or parent is None:
            continue
        in_parent = np.eye(4)
        b = int(body)
        while b != parent:
            if b == 0:  # reached the world: the body is not under the parent link
                break
            w, x, y, z = (float(v) for v in model.body_quat[b])
            local = np.eye(4)
            local[:3, :3] = [
                [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
            ]
            local[:3, 3] = model.body_pos[b]
            in_parent = local @ in_parent
            b = int(model.body_parentid[b])
        if b != parent:
            continue
        link = transform_from_xyz_rpy(att.origin_xyz, att.origin_rpy)
        out[att.child_link] = np.linalg.inv(link) @ in_parent
    return out


def _body_collision_points(model: Any, body_id: int) -> Any:
    """Sampled points on a body's SOLID geometry, in body-local coordinates.

    Mesh geoms contribute their vertices; primitives contribute their bounding
    box corners, which *overstate* the primitive's extent and therefore
    understate the slop computed from them — the safe direction for a budget
    (see ``collision_model_mesh_slop``). Visual-only geoms (neither
    ``contype`` nor ``conaffinity``) are skipped: the kernel's OBB is
    documented as enclosing the *collision* mesh.
    """
    import mujoco  # reason: optional sim dep
    import numpy as np

    chunks: list[Any] = []
    for geom in range(int(model.ngeom)):
        if int(model.geom_bodyid[geom]) != body_id:
            continue
        if int(model.geom_contype[geom]) == 0 and int(model.geom_conaffinity[geom]) == 0:
            continue
        flat = np.zeros(9)
        mujoco.mju_quat2Mat(flat, model.geom_quat[geom])
        rot = flat.reshape(3, 3)
        pos = np.asarray(model.geom_pos[geom], dtype=np.float64)
        if int(model.geom_type[geom]) == int(mujoco.mjtGeom.mjGEOM_MESH):
            mesh = int(model.geom_dataid[geom])
            start = int(model.mesh_vertadr[mesh])
            count = int(model.mesh_vertnum[mesh])
            verts = np.asarray(model.mesh_vert[start : start + count], dtype=np.float64)
            chunks.append((verts.reshape(-1, 3) @ rot.T) + pos)
        else:
            size = np.asarray(model.geom_size[geom], dtype=np.float64)
            reach = float(np.max(size)) if size.size else 0.0
            corners = np.array(
                [
                    [sx, sy, sz]
                    for sx in (-reach, reach)
                    for sy in (-reach, reach)
                    for sz in (-reach, reach)
                ],
                dtype=np.float64,
            )
            chunks.append((corners @ rot.T) + pos)
    return np.vstack(chunks) if chunks else np.zeros((0, 3))


def collision_model_mesh_slop(model: Any, description: Any) -> dict[str, object]:
    """How far the kernel's collision model reaches beyond the real meshes.

    **The number every world-voxel adjudication needs, and the one the
    2026-08-22 round did not have.** The safety kernel checks manifest
    ``collision_geometry`` OBBs against occupancy voxels; the near-miss probe
    (``estop_ground_truth_snapshot``) measures MuJoCo *mesh* against MuJoCo
    *mesh*. Those are different quantities, and subtracting one from the other
    without this term makes a legitimate conservative stop look like a false
    positive.

    A box around a rounded link is tight on its **faces** and loose at its
    **corners** — necessarily, not by sloppy authoring. Measured against
    ``panda_mj_description`` under mujoco 3.8.0, ``panda_mobile``'s OBBs are
    sub-millimetre on every face and 23-88 mm out at the corners. That
    completes, rather than contradicts, the mesh verification that withdrew
    the "OBBs are too big" hypothesis: both are true, of different questions.

    The admissible gap between a kernel distance and a probe distance is
    therefore ``corner_slop(link) + voxel_half_diagonal``; only a gap wider
    than that is unexplained by the collision model's own conservatism.

    Args:
        model: live ``mujoco.MjModel``.
        description: the ``RobotDescription`` whose ``collision_geometry`` is
            the kernel's collision model.

    Returns:
        ``{"links": {<link>: {...}}, "max_corner_slop_m": float,
        "unresolved_links": [...], "method": str}``. Each link entry carries
        ``obb_half_extents_m``, ``face_slop_m`` (per axis),
        ``corner_slop_m`` — the largest distance from an OBB corner to the
        nearest sampled collision point — and ``hull_overhang_m`` (#221): the
        link's declared stage-2 hull's own overhang past its source mesh, or
        ``None`` when the link ships no hull or the hull's overhang was never
        measured — ``has_stage2_hull`` (#260) separates those two cases, which
        a consumer needs because only the second leaves a pair unadjudicable.
        ``{}`` when the manifest declares no
        collision geometry, so the caller reports "no budget" rather than
        assuming zero.

    Example:
        >>> # slop = collision_model_mesh_slop(model, description)
        >>> # slop["max_corner_slop_m"]  # e.g. 0.0559 on panda_mobile
    """
    import numpy as np

    entries = list(getattr(description, "collision_geometry", []) or [])
    if not entries:
        return {}
    bodies = kernel_checked_link_bodies(model, description)
    to_link = welded_link_from_body(model, description, bodies)
    links: dict[str, object] = {}
    unresolved: list[str] = []
    worst = 0.0
    for entry in entries:
        name = str(entry.link_name)
        body_id = bodies.get(name)
        # The corner-slop budget is an OBB notion: a capsule / sphere link (the
        # OpenArm manifest) has no corners to measure, so it joins
        # `unresolved_links` rather than crashing the E-stop snapshot. Like a
        # link with no MuJoCo body, it adds nothing to `max_corner_slop_m`, so
        # the published budget covers resolved links only; a consumer must
        # check `unresolved_links` before scoring a stop against it.
        half_extents = getattr(entry.shape, "half_extents_m", None)
        half = np.asarray(half_extents if half_extents is not None else [], dtype=np.float64)
        if body_id is None or half.size != _XYZ:
            if name not in links and name not in unresolved:
                unresolved.append(name)
            continue
        points = _body_collision_points(model, int(body_id))
        if name in to_link:  # a welded body whose frame is not the link's (panda_hand)
            points = points @ to_link[name][:3, :3].T + to_link[name][:3, 3]
        if points.shape[0] == 0:
            if name not in links and name not in unresolved:
                unresolved.append(name)
            continue
        origin = np.asarray(entry.origin_xyz_rpy, dtype=np.float64)
        rot = _rpy_to_matrix(float(origin[3]), float(origin[4]), float(origin[5]))
        local = (points - origin[:3]) @ rot  # collision points in the OBB frame
        extent = np.abs(local).max(axis=0)
        corners = np.array(
            [
                [sx * half[0], sy * half[1], sz * half[2]]
                for sx in (-1.0, 1.0)
                for sy in (-1.0, 1.0)
                for sz in (-1.0, 1.0)
            ],
            dtype=np.float64,
        )
        corner_slop = float(
            max(float(np.min(np.linalg.norm(local - corner, axis=1))) for corner in corners)
        )
        worst = max(worst, corner_slop)
        if name in unresolved:  # a capsule entry came first; the box resolves the link
            unresolved.remove(name)
        previous = links.get(name)
        if isinstance(previous, dict) and float(previous["corner_slop_m"]) >= corner_slop:
            continue  # a link with several boxes keeps its worst one
        tight = getattr(entry, "tight_geometry", None)
        overhang = None if tight is None else tight.hull_overhang_m
        hull_vertices = () if tight is None else (tight.hull_vertices_m or ())
        links[name] = {
            "obb_half_extents_m": [round(float(v), 6) for v in half],
            "face_slop_m": [round(float(v), 6) for v in (half - extent)],
            "corner_slop_m": round(corner_slop, 6),
            "collision_points_sampled": int(points.shape[0]),
            # The hull's own overhang past its source mesh (#221), or `None`
            # when the link ships no stage-2 hull or the hull's overhang was
            # never measured. `hal_admissible_gap_m` sums two links' entries
            # to budget a hull-fidelity self-collision stop.
            "hull_overhang_m": None if overhang is None else round(float(overhang), 6),
            # Whether a stage-2 hull exists for this link at all (#260). A
            # `None` overhang is two different facts — no hull, or a hull whose
            # overhang was never measured — and only the second leaves a pair
            # unadjudicable. Without this a consumer cannot tell them apart and
            # charges a hull budget for a pair the kernel measured with boxes:
            # `panda_link1` ships no stage-2 hull by decision (its refined
            # envelope moved its own stops by 0.0003 mm and was withdrawn), so
            # every self-pair naming it was permanently `unadjudicated`.
            "has_stage2_hull": bool(len(hull_vertices)),
        }
    return {
        "links": links,
        "max_corner_slop_m": round(worst, 6),
        "unresolved_links": sorted(unresolved),
        "method": (
            "OBB corner -> nearest sampled collision point (mesh vertices; "
            "primitives sampled at their bounding-box corners, which understates "
            "the slop). An upper bound on corner-to-surface distance, so a gap "
            "WIDER than corner_slop + voxel half-diagonal is unexplained by "
            "collision-model conservatism."
        ),
    }


def _payload_collision_points(model: Any, data: Any, root_body_id: int) -> Any:
    """Sampled points on a payload subtree's SOLID geometry, in the root frame.

    The payload counterpart of ``_body_collision_points``, and deliberately
    *not* the same sampling. That one samples every primitive at the corners of
    a cube of its largest half-size, which overstates the geometry and so
    understates the robot-side slop — the safe direction there, because the
    robot's OBBs come from the manifest and are only ever loose. Here the
    measured quantity is the producer's own lowering, so an overstated point
    set would charge an exactly-lowered box geom slop it does not have. Every
    point below therefore lies ON the real surface: mesh vertices, a box's
    corners, a sphere's axis extrema, a capsule's cap poles and equator.

    It reads the *live* ``data`` rather than the model defaults because a
    payload subtree can articulate, and it expresses every point in the ROOT
    body frame — the frame ``extract_body_primitives`` lowers
    ``pose_in_object`` into, so the two are directly comparable.
    """
    import numpy as np

    from openral_hal._sim_attachment_evidence import _body_subtree, geom_surface_points

    subtree = _body_subtree(model, root_body_id)
    root_rot = np.asarray(data.xmat[root_body_id], dtype=np.float64).reshape(3, 3)
    root_pos = np.asarray(data.xpos[root_body_id], dtype=np.float64)
    chunks: list[Any] = []
    for geom in range(int(model.ngeom)):
        if int(model.geom_bodyid[geom]) not in subtree:
            continue
        if int(model.geom_contype[geom]) == 0 and int(model.geom_conaffinity[geom]) == 0:
            continue
        rot = root_rot.T @ np.asarray(data.geom_xmat[geom], dtype=np.float64).reshape(3, 3)
        pos = root_rot.T @ (np.asarray(data.geom_xpos[geom], dtype=np.float64) - root_pos)
        local = geom_surface_points(model, geom)
        if local.shape[0]:
            chunks.append((local @ rot.T) + pos)
    return np.vstack(chunks) if chunks else np.zeros((0, 3))


_DOP_VERTEX_EPS = 1e-9
"""Slack for the 3x3 solves behind `_dop_vertices`, in metres and determinant.

Numerical, not geometric: it rejects three planes that share a direction and
admits a vertex the solve placed a nanometre outside its own halfspaces. Nine
orders below the 25 mm lattice this budget is compared against.
"""


def _dop_vertices(dop_lo: Any, dop_hi: Any) -> Any:
    """Vertices of a 26-DOP, from its 26 halfspaces.

    The DOP is ``{x : lo[i] <= u_i.x <= hi[i]}`` over ``DOP_AXES``. Its vertices
    are where three of those 26 planes meet and the remaining 23 still hold, so
    they are enumerated directly: 2600 triples, one 3x3 solve each, vectorised.
    No halfspace-intersection library, no interior point to seed, and no
    dependency this module does not already have.

    Why vertices at all: the quantity an adjudicator needs is how far the
    kernel's MODEL of the payload reaches past the real mesh, and for a convex
    model that is ``max over the model of dist(x, mesh)``. Distance to a convex
    set is a convex function, so its maximum over a polytope is attained at a
    **vertex** — the same reason a box's term is its corner slop and not
    something sampled over its faces.

    Returns:
        ``(n, 3)`` vertices in the DOP's own frame, or an empty array when the
        polytope is degenerate.
    """
    import itertools

    import numpy as np
    from openral_core.schemas import DOP_AXES

    axes = np.asarray(DOP_AXES, dtype=np.float64)
    normals = np.vstack([axes, -axes])
    offsets = np.concatenate(
        [np.asarray(dop_hi, dtype=np.float64), -np.asarray(dop_lo, dtype=np.float64)]
    )
    triples = np.asarray(list(itertools.combinations(range(len(normals)), 3)), dtype=np.int64)
    a = normals[triples]  # (m, 3, 3)
    b = offsets[triples]  # (m, 3)
    # Skip the near-singular triples (three planes sharing a direction) before
    # solving, so a LinAlgError cannot take the whole snapshot down.
    keep = np.abs(np.linalg.det(a)) > _DOP_VERTEX_EPS
    if not keep.any():
        return np.zeros((0, 3))
    # `b[..., None]` because NumPy 2 reads a stack of (m, 3) right-hand sides
    # as ONE (m, 3) matrix, not m vectors — solve then complains that m != 3.
    points: Any = np.linalg.solve(a[keep], b[keep][..., None])[..., 0]
    # A candidate is a vertex only if every OTHER halfspace still contains it.
    # The tolerance absorbs the 3x3 solve, nothing geometric.
    inside = (points @ normals.T <= offsets + _DOP_VERTEX_EPS).all(axis=1)
    return np.unique(np.round(points[inside], 9), axis=0)


def _payload_model_overhang_m(prim: Any, points: Any) -> float:
    """How far ONE payload primitive's kernel model reaches past the real mesh.

    The payload-side analogue of a link's ``hull_overhang_m`` (#221), and the
    term a **world-voxel** payload stop needs. ``corner_slop_m`` beside it is
    the box's, which stays correct for a payload **self** stop (box vs box
    either way) and over-states this one by exactly what the refinement
    recovered — which is how a real defect hides behind a generous budget.

    Measured over whichever solid the kernel actually checks: the refinement's
    DOP when the primitive carries one (#266), the box otherwise. Both are
    convex, so the maximum is at a vertex in both cases — the box's eight
    corners, or the DOP's.

    Deliberately the DOP and not the stage-2 hull, even when a hull ships: the
    hull is budget-capped (``kMaxStage2PerCheck``) and the kernel falls back to
    the DOP whenever the cap binds, so the DOP is the bound that always holds.
    Charging the hull's tighter number would under-budget exactly the stops that
    exhausted the cap.
    """
    import numpy as np

    half_extents = getattr(prim.shape, "half_extents_m", None)
    if half_extents is None:
        return 0.0  # a sphere/capsule primitive is checked as itself; no overhang
    rot = _quat_xyzw_to_matrix(prim.pose_in_object.quat_xyzw)
    centre = np.asarray(prim.pose_in_object.xyz, dtype=np.float64)
    local = (points - centre) @ rot  # payload surface in the primitive's frame
    tight = prim.tight_geometry
    if tight is None:
        half = np.asarray(half_extents, dtype=np.float64)
        vertices = np.asarray(
            [
                (sx * half[0], sy * half[1], sz * half[2])
                for sx in (-1.0, 1.0)
                for sy in (-1.0, 1.0)
                for sz in (-1.0, 1.0)
            ]
        )
    else:
        vertices = _dop_vertices(tight.dop_lo_m, tight.dop_hi_m)
        if vertices.shape[0] == 0:
            return float("inf")  # degenerate: say "no budget", never zero
    # Vertex to nearest sampled surface point. The same approximation
    # `corner_slop_m` already makes, and in the same direction: a sample set
    # under-states the surface, so the distance to it over-states the overhang.
    return float(max(np.min(np.linalg.norm(local - v, axis=1)) for v in vertices))


def attached_payload_mesh_slop(
    model: Any,
    data: Any,
    *,
    attached_body_ids: frozenset[int],
    max_primitives: int = 16,
) -> dict[str, object]:
    """How far a carried payload's kernel primitives reach beyond its meshes.

    The payload-side half of the adjudication budget, missing from the
    2026-08-22 attached-payload round. For a world-voxel stop only the
    robot link is an OBB — the other side is a voxel cube, covered by
    ``collision_model_mesh_slop`` plus the cell half-diagonal. An
    *attached-payload self-collision* stop has an OBB on **both** sides:
    the kernel checks the payload's published primitives against the link
    OBBs (``check_attached_self_collision``), while the ground-truth probe
    still measures mesh against mesh — charging only the link's corner
    slop under-counts the admissible gap by the payload's own.

    Not hypothetical: in the 2026-08-22 ``baguette`` round the kernel
    stopped on ``attached:sim:obj_main`` vs ``panda_link2`` at -4.63 mm
    while the probe put the nearest payload mesh 75.86 mm from the same
    link. The kernel's own arithmetic at that configuration puts the pair
    at +21.71 mm — a 54.15 mm representation gap, of which
    ``panda_link2``'s 48.22 mm corner slop is only the robot's share.

    Payload primitives come from ``extract_body_primitives``, which lowers
    a *mesh* geom to its local AABB (clustering geoms past
    ``max_primitives``); a sphere/box geom lowers exactly and contributes
    nothing. This calls that producer directly and measures what it
    actually publishes, so the budget cannot drift from the geometry the
    kernel was handed.

    Args:
        model: live ``mujoco.MjModel``.
        data: live ``mujoco.MjData`` — a payload subtree can articulate, so
            the primitives and the sampled points are both taken live.
        attached_body_ids: root body ids of the currently carried payloads.
        max_primitives: the producer's per-object primitive cap, mirrored
            here so the measurement matches the published decomposition.

    Returns:
        ``{"objects": {<body>: {...}}, "max_corner_slop_m": float,
        "unresolved_objects": [...], "method": str}``, or ``{}`` when nothing
        is carried — so the caller reports "no budget" rather than assuming
        zero. Each object entry carries ``n_primitives``,
        ``n_box_primitives`` (the subset that can be loose at all),
        ``corner_slop_m`` and ``collision_points_sampled``.

    Example:
        >>> # slop = attached_payload_mesh_slop(
        >>> #     model, data, attached_body_ids=frozenset({380})
        >>> # )
        >>> # slop["max_corner_slop_m"]  # payload's share of the budget
    """
    import numpy as np

    from openral_hal._sim_attachment_evidence import extract_body_primitives

    if not attached_body_ids:
        return {}
    objects: dict[str, object] = {}
    unresolved: list[str] = []
    worst = 0.0
    worst_overhang = 0.0
    for body_id in sorted(attached_body_ids):
        named = _body_names(model, frozenset({int(body_id)}))
        name = named[0] if named else f"body_{int(body_id)}"
        points = _payload_collision_points(model, data, int(body_id))
        if points.shape[0] == 0:
            unresolved.append(name)
            continue
        prims = extract_body_primitives(
            model,
            data,
            root_body_id=int(body_id),
            object_id=name,
            max_primitives=max_primitives,
        )
        if not prims:
            unresolved.append(name)
            continue
        corner_slop = 0.0
        model_overhang = 0.0
        boxes = 0
        for prim in prims:
            model_overhang = max(model_overhang, _payload_model_overhang_m(prim, points))
            # Only BOX primitives can be loose: a sphere/capsule geom lowers to
            # a sphere/capsule the kernel checks as such, with no corner to
            # overhang. Boxes are where the mesh AABB and the cluster merge
            # land, so they carry the whole payload-side term.
            half_extents = getattr(prim.shape, "half_extents_m", None)
            if half_extents is None:
                continue
            boxes += 1
            half = np.asarray(half_extents, dtype=np.float64)
            rot = _quat_xyzw_to_matrix(prim.pose_in_object.quat_xyzw)
            centre = np.asarray(prim.pose_in_object.xyz, dtype=np.float64)
            local = (points - centre) @ rot  # payload points in the primitive frame
            for sx in (-1.0, 1.0):
                for sy in (-1.0, 1.0):
                    for sz in (-1.0, 1.0):
                        corner = np.array([sx * half[0], sy * half[1], sz * half[2]])
                        corner_slop = max(
                            corner_slop, float(np.min(np.linalg.norm(local - corner, axis=1)))
                        )
        worst = max(worst, corner_slop)
        worst_overhang = max(worst_overhang, model_overhang)
        objects[name] = {
            # The WORLD-VOXEL term (#266): how far the solid the kernel checks
            # -- the refinement's DOP, or the box when there is none -- reaches
            # past this payload's real mesh. `corner_slop_m` below is the box's
            # and stays the SELF-stop term; charging it to a world-voxel stop
            # over-budgets a refined primitive by the whole recovery.
            "model_overhang_m": round(model_overhang, 6),
            "n_primitives": len(prims),
            "n_box_primitives": boxes,
            "corner_slop_m": round(corner_slop, 6),
            "collision_points_sampled": int(points.shape[0]),
            # #266 disclosure, the payload twin of `has_stage2_hull` (#260):
            # how many of those boxes the kernel does NOT check as boxes in the
            # world-voxel sweep, because they carry a proved-contained
            # refinement. `corner_slop_m` above is still the right budget for an
            # attached-payload SELF stop — that path is box-vs-box either way —
            # but charging it to a world-voxel payload stop over-budgets a
            # refined primitive by the whole amount the refinement recovered,
            # which is how a real defect hides. Stated rather than left to be
            # inferred from the round's date.
            "n_stage2_primitives": sum(1 for prim in prims if prim.tight_geometry is not None),
        }
    return {
        "objects": objects,
        "max_corner_slop_m": round(worst, 6),
        "max_model_overhang_m": round(worst_overhang, 6),
        "unresolved_objects": sorted(unresolved),
        "method": (
            "published primitive corner -> nearest sampled payload collision "
            "point, over the primitives extract_body_primitives actually "
            "publishes (mesh geoms lower to their local AABB; clustering above "
            "the primitive cap inflates further; sphere/box geoms lower "
            "exactly and contribute 0). The payload's share of the "
            "attached-payload self-collision budget; a world-voxel payload "
            "stop needs its own term whenever n_stage2_primitives > 0, since "
            "the kernel checked the refinement there, not this box (#266)."
        ),
    }


def _quat_xyzw_to_matrix(quat_xyzw: Any) -> Any:
    """Unit quaternion ``(x, y, z, w)`` to a 3x3 rotation matrix."""
    import numpy as np

    qx, qy, qz, qw = (float(v) for v in quat_xyzw)
    norm = (qx * qx + qy * qy + qz * qz + qw * qw) ** 0.5
    if norm < _DEGENERATE_QUAT_NORM:
        return np.eye(3)
    qx, qy, qz, qw = qx / norm, qy / norm, qz / norm, qw / norm
    return np.array(
        [
            [1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw)],
            [2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw)],
            [2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx * qx + qy * qy)],
        ]
    )


def _rpy_to_matrix(roll: float, pitch: float, yaw: float) -> Any:
    """Fixed-axis roll-pitch-yaw to a 3x3 rotation matrix (``R = Rz Ry Rx``)."""
    import numpy as np

    cr, sr = np.cos(roll), np.sin(roll)
    cp, sp = np.cos(pitch), np.sin(pitch)
    cy, sy = np.cos(yaw), np.sin(yaw)
    return np.array(
        [
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr],
        ]
    )


#: How many non-collidable shells one ray will look past inside a single cell
#: before giving up. RoboCasa fixtures wrap a collision geom in one visual
#: shell; four allows for nested decoration without letting a pathological
#: scene turn one probe ray into an unbounded march.
_VOXEL_BACKING_MAX_LAYERS = 4


def _geom_is_collidable(model: Any, geom_id: int) -> bool:
    """MuJoCo's own predicate: a geom with neither bitmask forms no contact pair.

    The same test `openral_sim.backends.depth_camera.noncollidable_geom_ids`
    applies when it hides decoration from the depth cast (#180), stated here
    rather than imported so Layer 0 does not take a dependency on the sim
    backend for one bitmask check.
    """
    return bool(int(model.geom_contype[geom_id]) or int(model.geom_conaffinity[geom_id]))


def _voxel_cube_hits(
    model: Any,
    data: Any,
    *,
    centre_world: Any,
    rot: Any,
    resolution: float,
    rays_per_axis: int,
) -> tuple[list[int], int, int]:
    """Geoms whose surface passes through one cell cube, by ray sampling.

    Three orthogonal fans, one per cube axis, each ``rays_per_axis**2`` rays
    started one stand-off outside a face. A strike counts only while it lies
    inside the cube, so geometry merely *behind* the cell is never attributed
    to it. Returns ``(geom_ids, rays_cast, rays_hit)`` — the counts are the
    coverage attestation that keeps "nothing found" distinct from "did not
    look".

    **A ray does not stop at decoration.** ``mj_ray`` reports only the nearest
    strike, so a non-collidable shell in front of the collidable surface it
    wraps would be the only thing this ever saw — and the cell would be
    adjudicated ``noncollidable_world`` ("the map disagrees with the world")
    when a solid surface is millimetres behind it, inside the same cell. That
    is not hypothetical: it is what the 2026-09-06 battery recorded on
    ``counter_1_right``, whose ``_top_visual`` shell sits inside the same 25 mm
    cell as the countertop's collision geom, on 6 of the 8 stops that carried a
    backing record at all. Since #180 the depth cast makes exactly these geoms
    transparent, so a cell like that was created by the *collidable* surface —
    and the diagnostic that adjudicates the stop was the only thing still
    blind to it.

    So a ray that strikes a non-collidable geom inside the cube is re-cast from
    just past that strike, up to ``_VOXEL_BACKING_MAX_LAYERS`` times, and
    both the shell and whatever it hides are recorded. The verdict precedence
    in ``voxel_backing_record`` then does the rest: ``solid_world``
    outranks ``noncollidable_world``, so the cell reads as explained by real
    geometry, while a cell with genuinely nothing solid behind the decoration
    still reads ``noncollidable_world``.
    """
    import mujoco  # reason: optional sim dep
    import numpy as np

    half = resolution / 2.0
    eps = resolution * _VOXEL_BACKING_EPS_FRACTION
    span = 2.0 * half + eps  # strikes past the far face are not this cell's
    n = max(int(rays_per_axis), 1)
    taps = [(k + 0.5) / n * 2.0 * half - half for k in range(n)]
    geomid = np.zeros(1, dtype=np.int32)
    hits: dict[int, None] = {}
    cast = 0
    hit_count = 0
    for axis in range(3):
        direction = np.ascontiguousarray(rot[:, axis])
        u = rot[:, (axis + 1) % 3]
        v = rot[:, (axis + 2) % 3]
        for du in taps:
            for dv in taps:
                start = np.ascontiguousarray(
                    centre_world - direction * (half + eps) + u * du + v * dv
                )
                cast += 1
                travelled = 0.0
                struck = False
                for _layer in range(_VOXEL_BACKING_MAX_LAYERS):
                    geomid[0] = -1
                    distance = float(
                        mujoco.mj_ray(model, data, start, direction, None, 1, -1, geomid)
                    )
                    if geomid[0] < 0 or distance < 0.0:
                        break
                    travelled += distance
                    if travelled > span:  # past the far face; not this cell's
                        break
                    struck = True
                    hits.setdefault(int(geomid[0]), None)
                    if _geom_is_collidable(model, int(geomid[0])):
                        break  # real geometry found; nothing behind it matters
                    # A decoration shell: step just past it and look again,
                    # still inside this cell.
                    step = distance + eps
                    start = np.ascontiguousarray(start + direction * step)
                    travelled += eps
                if struck:
                    hit_count += 1
    return sorted(hits), cast, hit_count


def _collidable_geoms_overlapping_cube(
    model: Any,
    data: Any,
    *,
    centre_world: Any,
    resolution: float,
) -> list[int]:
    """Collidable geoms whose world AABB overlaps the cell — what the rays can miss.

    ``_voxel_cube_hits`` walks a ray past a non-collidable strike and casts
    again, which finds a solid slab *behind* a decoration shell. It cannot find
    one **coincident** with it. RoboCasa builds every counter top that way:
    ``robocasa/models/fixtures/counter.py`` emits one full-span
    ``<name>_top_visual`` (``contype=0``) and then tiles the *same* volume with
    collidable chunks via ``_get_chunks``. Their surfaces are the same plane, so
    stepping ``distance + eps`` past the visual's face lands *inside* the chunk,
    where the ray reports no further entry surface and the chunk is never seen.

    Measured on ``2026-09-07-adr0101-live-1``: 9 of 27 rays struck
    ``counter_1_right_group_top_visual`` and nothing else, so the cell read
    ``noncollidable_world`` — while the certified probe put the collidable chunk
    ``counter_1_right_group_top_0``'s surface at ``z = 0.920`` and the cell
    spanned ``z in [0.900, 0.925]``. The solid geometry was inside the cell the
    whole time.

    This is a **conservative supplement**, not a replacement: an AABB overlap can
    claim a geom whose actual surface misses the cube, so it may report backing
    that a surface test would not. For a diagnostic whose failure mode is
    calling real geometry "decoration" (#180), erring toward *found* is the
    right direction — and it never removes a class the rays did find.
    """
    import numpy as np  # reason: optional sim dep, imported locally module-wide

    half = resolution / 2.0
    lo = np.asarray(centre_world, dtype=np.float64) - half
    hi = np.asarray(centre_world, dtype=np.float64) + half
    found: list[int] = []
    for geom_id in range(int(model.ngeom)):
        if not _geom_is_collidable(model, geom_id):
            continue
        # `geom_aabb` is (centre, half-extent) in the geom's own frame. Rotating
        # the half-extent by |R| gives the world-axis-aligned bound of the
        # rotated box — exact for a box, an over-bound for anything else, which
        # is the conservative direction.
        aabb = np.asarray(model.geom_aabb[geom_id], dtype=np.float64)
        rotation = np.asarray(data.geom_xmat[geom_id], dtype=np.float64).reshape(3, 3)
        centre = np.asarray(data.geom_xpos[geom_id], dtype=np.float64) + rotation @ aabb[:3]
        extent = np.abs(rotation) @ aabb[3:]
        if np.all(centre - extent <= hi) and np.all(centre + extent >= lo):
            found.append(geom_id)
    return found


def _classify_voxel_hits(
    model: Any,
    geom_ids: list[int],
    *,
    robot_body_ids: frozenset[int],
    attached_body_ids: frozenset[int],
) -> list[dict[str, object]]:
    """Name each backing geom and say which side of the map/world line it sits on."""
    import mujoco  # reason: optional sim dep

    out: list[dict[str, object]] = []
    for geom in geom_ids[:_VOXEL_BACKING_MAX_GEOMS]:
        body = int(model.geom_bodyid[geom])
        collidable = int(model.geom_contype[geom]) != 0 or int(model.geom_conaffinity[geom]) != 0
        if body in attached_body_ids:
            kind = "attached_payload"
        elif body in robot_body_ids:
            kind = "self_occupancy_suspect"
        elif collidable:
            kind = "solid_world"
        else:
            kind = "noncollidable_world"
        out.append(
            {
                "class": kind,
                "geom": mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, geom),
                "body": mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, body),
                "collidable": bool(collidable),
            }
        )
    return out


def _rot_from_quat_xyzw(quat: Sequence[float]) -> Any:
    """3x3 rotation from ``(x, y, z, w)``, or ``None`` if it is not a rotation.

    ``OccupancyVoxels.orientation`` defaults to the all-zero quaternion when a
    producer never sets it, and that is not identity. Returning ``None`` lets
    the caller refuse rather than silently probe an unrotated cube.
    """
    import numpy as np

    q = np.asarray(list(quat), dtype=np.float64)
    if q.shape != (4,) or not np.all(np.isfinite(q)) or abs(float(q @ q) - 1.0) > _QUAT_NORM_TOL:
        return None
    x, y, z, w = (float(v) for v in q)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def voxel_backing_record(
    model: Any,
    data: Any,
    *,
    voxel_index: int,
    grid_origin: Sequence[float],
    grid_resolution: float,
    grid_size: Sequence[int],
    robot_body_ids: frozenset[int],
    attached_body_ids: frozenset[int] = frozenset(),
    base_frame_body: str | None = None,
    grid_orientation_xyzw: Sequence[float] = (0.0, 0.0, 0.0, 1.0),
    rays_per_axis: int = _VOXEL_BACKING_RAYS_PER_AXIS,
) -> dict[str, object]:
    """What MuJoCo geometry, if any, backs one occupancy voxel.

    The kernel stops on a cell in ``/openral/world_voxels``; the near-miss
    probes measure MuJoCo against MuJoCo and never look at the map, so a
    stop could be adjudicated "nothing was there" when map and world
    disagree. That gap hides in the probe's two blind spots — it excludes
    every robot body from the world side, and every non-collidable geom —
    so this locates the cell and asks MuJoCo directly, with no exclusions:

    * ``solid_world`` — a collidable world geom passes through the cell;
      the stop is explained by real geometry.
    * ``attached_payload`` — the carried object; should have been cleared
      from world occupancy by the bridge.
    * ``self_occupancy_suspect`` — the robot's own body, base and mount
      included. "suspect" because a robot body in the cell *now* is
      equally the signature of a correct stop on a link that reached real
      geometry — it cannot tell "the robot wrote this cell" from "the
      robot has since moved into it" (2026-08-23 fridge reconstruction:
      backing body ``robot0_link7``, the stopping link, 1.9 mm inside a
      freezer door). Read as a prompt to check the near-miss pairs, never
      as a finding alone.
    * ``noncollidable_world`` — a marker/visual geom. Since #180 these are
      transparent to the depth cast (no longer occupancy in sim), so a
      cell backed only by decoration is now a probe/stale-cell signal, not
      a live map defect; the ray is re-cast past it (``_voxel_cube_hits``)
      so any slab behind wins as ``solid_world``. Still reported when
      genuinely all there is.
    * ``unbacked`` — nothing at all: a phantom or stale cell.

    Method: three orthogonal ray fans, one per base-frame cube axis, each
    ``rays_per_axis**2`` rays started just outside one face and accepted
    only where the strike lies inside the cube. A depth-derived occupancy
    cell is created by a *surface* return, so surface sampling is the
    matching test — a cell buried strictly inside a solid is not sought.
    ``rays_cast``/``rays_hit`` are reported so ``unbacked`` reads as
    "looked and found nothing", never "did not look".

    Args:
        model: live ``mujoco.MjModel``.
        data: live ``mujoco.MjData`` at the stop instant.
        voxel_index: the kernel's world-obstacle index — the integer in a
            ``safety.collision`` line's ``b=voxel_<n>``. Row-major with x
            fastest, matching ``OccupancyVoxels``.
        grid_origin: base-frame position of voxel ``(0,0,0)``'s minimum corner.
        grid_resolution: cell size in metres.
        grid_size: ``(size_x, size_y, size_z)``.
        robot_body_ids: the robot's own MJCF bodies (the depth self-filter
            set), which is what makes ``self_occupancy_suspect`` cover the base
            and mount the world-side probe excludes.
        attached_body_ids: currently carried payload bodies.
        base_frame_body: MJCF body the grid frame denotes. ``None`` treats the
            grid as already world-aligned (synthetic/world-frame grids).
        grid_orientation_xyzw: the grid's own rotation, ``OccupancyVoxels
            .orientation``. The published lattice is the OctoMap's, so its axes
            are not ``base_frame``'s and this is what places a cell: a cell is
            ``grid_origin + R * ((index + 0.5) * resolution)``, and the cube's
            ray fans are cast along ``base_rot @ R``. Defaults to identity for
            a caller building an axis-aligned grid itself; the all-zero value
            an unset field carries is refused (``verdict`` ``"out_of_range"``),
            never read as identity — a confident verdict about the wrong cube
            is worse than none.
        rays_per_axis: rays per side of each face fan.

    Returns:
        A JSON-safe dict with ``voxel_index``, ``voxel_ijk``, ``base_xyz``,
        ``world_xyz``, ``resolution_m``, ``half_diagonal_m``, ``verdict``,
        ``classes``, ``backing`` (geom/body/class records), ``rays_cast``,
        ``rays_hit`` and ``method``. ``verdict`` is ``"out_of_range"`` when the
        index does not address a cell of this grid.

    Example:
        >>> # voxel_backing_record(model, data, voxel_index=76001,
        >>> #     grid_origin=(-0.8, -0.8, -0.3), grid_resolution=0.025,
        >>> #     grid_size=(64, 64, 64), robot_body_ids=self_bodies)
    """
    import mujoco  # reason: optional sim dep
    import numpy as np

    size = [int(v) for v in grid_size]
    resolution = float(grid_resolution)
    record: dict[str, object] = {
        "voxel_index": int(voxel_index),
        "resolution_m": round(resolution, 6),
        "half_diagonal_m": round(resolution * float(np.sqrt(3.0)) / 2.0, 6),
        "rays_cast": 0,
        "rays_hit": 0,
        "backing": [],
        "classes": [],
        "method": (
            "three orthogonal ray fans across the cell cube; a strike is "
            "attributed only when it lies inside the cube. No geom class is "
            "excluded: robot bodies and non-collidable markers are reported, "
            "not filtered."
        ),
    }
    total = size[0] * size[1] * size[2] if len(size) == _XYZ else 0
    if total <= 0 or resolution <= 0.0 or not 0 <= int(voxel_index) < total:
        record["verdict"] = "out_of_range"
        return record
    index = int(voxel_index)
    ix = index % size[0]
    iy = (index // size[0]) % size[1]
    iz = index // (size[0] * size[1])
    origin = np.asarray(list(grid_origin), dtype=np.float64)
    # ``OccupancyVoxels`` is an ORIENTED lattice — its cell axes are the source
    # map's, not ``base_frame``'s — so the cell is built along the grid's axes
    # and then carried into the base frame. Ignoring this probes a cube that is
    # not the one the kernel stopped on, which is the difference between
    # adjudicating a stop and inventing a verdict about it.
    grid_rot = _rot_from_quat_xyzw(grid_orientation_xyzw)
    if grid_rot is None:
        record["verdict"] = "out_of_range"
        record["reason"] = "grid_orientation is not a unit quaternion"
        return record
    local = (np.array([ix, iy, iz], dtype=np.float64) + 0.5) * resolution
    centre_base = origin + grid_rot @ local
    rot = np.eye(3, dtype=np.float64)
    offset: Any = np.zeros(3, dtype=np.float64)
    if base_frame_body is not None:
        body_id = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, base_frame_body))
        if body_id >= 0:
            rot = np.asarray(data.xmat[body_id], dtype=np.float64).reshape(3, 3)
            offset = np.asarray(data.xpos[body_id], dtype=np.float64)
    centre_world = rot @ centre_base + offset
    # The cube's own axes in world: the base body's rotation composed with the
    # grid's. The ray fans below are cast along these, so a grid rotation left
    # out here would sample a differently-oriented cube at the right centre.
    cube_rot = rot @ grid_rot
    record["voxel_ijk"] = [int(ix), int(iy), int(iz)]
    record["base_xyz"] = [round(float(v), 6) for v in centre_base]
    record["world_xyz"] = [round(float(v), 6) for v in centre_world]
    # The cube's world AXES, not just its centre. A centre alone does not
    # reproduce the cube: at 25 mm cells the half-diagonal is 21.65 mm, and a
    # geom whose centre sits ~44 mm out (measured, 2026-09-12 `fridge-on/r06`)
    # reaches inside on one orientation and not on another. Re-adjudicating a
    # recorded stop offline — replaying the state and asking the cube again,
    # which is how a verdict gets checked after the fact — was impossible
    # without this, so a fix to the classifier could only ever be compared
    # across DIFFERENT stops.
    record["cube_rot_world"] = [[round(float(v), 9) for v in row] for row in cube_rot]

    hits, cast, hit_count = _voxel_cube_hits(
        model,
        data,
        centre_world=centre_world,
        rot=cube_rot,
        resolution=resolution,
        rays_per_axis=rays_per_axis,
    )
    record["rays_cast"] = cast
    record["rays_hit"] = hit_count

    # The rays cannot see a collidable geom coincident with a decoration shell
    # (every RoboCasa counter top). Consulted only when they found no
    # collidable **world** geometry — covering (1) nothing solid at all (the
    # coincident-shell case this was added for), (2) solid geometry that is all
    # ROBOT — the `self_occupancy_suspect` signature, genuinely ambiguous on 27
    # rays between "the cell holds the robot" and "the cell holds the robot
    # *and* a world surface the fans missed" (2026-09-07, `fridge-s2`: 15 of 27
    # rays, `robot0_link2_collision`, no world geom found — no way to tell
    # which) — and (3) solid geometry that is all CARRIED PAYLOAD, for the same
    # reason and found the same way (#272).
    #
    # An attached payload is in neither the world nor the robot, and leaving it
    # out of this condition suppressed the sweep exactly as a world geom would
    # while satisfying none of the reasoning that makes suppression safe: "a
    # cell whose world backing the rays already found is left alone" is not true
    # of a cell whose only collidable hit is the object the robot is holding.
    # The result was a FALSE `attached_payload` verdict on the normal case — a
    # payload resting on a surface, both in one cell — which is the verdict
    # #272's whole census is built on.
    swept = not any(
        _geom_is_collidable(model, geom)
        and int(model.geom_bodyid[geom]) not in robot_body_ids
        and int(model.geom_bodyid[geom]) not in attached_body_ids
        for geom in hits
    )
    record["collidable_overlap_swept"] = swept
    if swept:
        hits = sorted(
            set(hits)
            | set(
                _collidable_geoms_overlapping_cube(
                    model, data, centre_world=centre_world, resolution=resolution
                )
            )
        )

    backing = _classify_voxel_hits(
        model,
        hits,
        robot_body_ids=robot_body_ids,
        attached_body_ids=attached_body_ids,
    )
    classes = {str(entry["class"]) for entry in backing}
    record["backing"] = backing
    record["classes"] = sorted(classes)
    # Precedence is adjudication order, not severity: real geometry EXPLAINS the
    # stop and outranks everything; only when nothing solid backs the cell does
    # the map's disagreement with the world become the headline.
    for kind in (
        "solid_world",
        "attached_payload",
        "self_occupancy_suspect",
        "noncollidable_world",
    ):
        if kind in classes:
            record["verdict"] = kind
            break
    else:
        record["verdict"] = "unbacked"
    return record


def _grid_stamp_ns(entry: Mapping[str, object]) -> int:
    """The header stamp a cached grid geometry was published with, or -1."""
    stamp = entry.get("stamp_ns")
    return stamp if isinstance(stamp, int) else -1


def grid_with_origin(
    history: Sequence[Mapping[str, object]], origin: Sequence[float], *, tol_m: float = 1e-9
) -> Mapping[str, object] | None:
    """The cached grid whose published origin is the one the kernel discloses.

    Exact where the stamp proxy is structural guesswork. ``CollisionEvidence
    .world_grid_origin_m`` (#275) names the grid the check actually ran
    against, so the index decodes against that grid and no other. The stamp
    proxy cannot do this: the graph runs on ``/clock`` and every stamp in it
    quantises to the same tick, so two grids published inside one tick are
    indistinguishable by stamp while naming different cells.

    Newest match wins, so a window that returns to an earlier origin resolves
    to the most recent occurrence. ``None`` when the kernel disclosed nothing
    or no cached grid matches -- the caller then falls back to the stamp proxy
    and records that it did, rather than silently decoding against a grid the
    kernel never held.
    """
    if origin is None or len(tuple(origin)) != _XYZ:
        return None
    want = tuple(float(v) for v in origin)
    best: Mapping[str, object] | None = None
    for entry in history:
        cached = entry.get("origin")
        if not isinstance(cached, tuple) or len(cached) != _XYZ:
            continue
        if any(abs(float(a) - b) > tol_m for a, b in zip(cached, want, strict=True)):
            continue
        if best is None or _grid_stamp_ns(entry) >= _grid_stamp_ns(best):
            best = entry
    return best


def grid_current_at(
    history: Sequence[Mapping[str, object]], stamp_ns: int
) -> Mapping[str, object] | None:
    """The newest grid geometry whose header stamp is not after ``stamp_ns``.

    A ``safety.collision`` line names its cell as an index into the grid the
    KERNEL held when it tripped, and the kernel does not say which grid that
    was. Decoding that index against the latest grid the bridge has received
    is only right while the two are the same message — and they are not, as
    soon as the base drifts across one lattice boundary: the published window
    is snapped to the octree's cell boundaries (``build_lattice``), so a drift
    that crosses one shifts the whole window by a cell and every index in the
    newer grid names the cell one over. One cell is the whole grid resolution.

    Picks by stamp, never by arrival: the grid current at ``stamp_ns`` is the
    newest one stamped at or before it. ``None`` when nothing in ``history``
    is old enough — the caller then has no grid it can honestly decode against
    and must say so rather than fall back to a newer one.
    """
    best: Mapping[str, object] | None = None
    for entry in history:
        st = _grid_stamp_ns(entry)
        if st < 0 or st > stamp_ns:
            continue
        if best is None or st > _grid_stamp_ns(best):
            best = entry
    return best


def attached_model_slip(
    model: Any,
    data: Any,
    *,
    description: Any,
    attached_objects: Sequence[Any],
) -> list[dict[str, object]]:
    """Where the KERNEL thinks each carried payload is, against where it is.

    The kernel never sees the payload. It sees ``attach_link`` and a
    ``pose_in_link`` fixed at the attach, and places the payload by forward
    kinematics from there on every check. The simulator meanwhile moves the
    real body -- and a payload can slip in the gripper, settle, or be pushed,
    after which the kernel is checking a model that is no longer where the
    object is. Every millimetre of that is charged as collision depth against
    cells the real object is nowhere near (#275: stops reporting 31-36 mm
    against certified gaps of ~0 mm, on a cell the mesh only touches, with the
    payload's own DOP overhang measured at <= 6.4 mm -- nothing about the
    geometry could explain it, which leaves the pose).

    Computed the way the kernel computes it, from the same ``pose_in_link``,
    composed onto the attach link's live simulated pose, and compared with the
    attached body's live simulated pose. Pure: no rclpy. One record per
    attached object; an object whose attach link or body cannot be resolved is
    reported with ``resolved: False`` rather than dropped, so a missing number
    is a stated fact and never a silent zero.

    Returns:
        ``[{object_id, attach_link, resolved, kernel_world_xyz, sim_world_xyz,
        slip_m}]`` -- ``slip_m`` is the straight-line distance between the two
        placements, in metres.
    """
    import mujoco  # reason: optional sim dep
    import numpy as np

    link_bodies = kernel_checked_link_bodies(model, description) if description is not None else {}
    out: list[dict[str, object]] = []
    for obj in attached_objects:
        object_id = str(getattr(obj, "object_id", ""))
        attach_link = str(getattr(obj, "attach_link", ""))
        rec: dict[str, object] = {
            "object_id": object_id,
            "attach_link": attach_link,
            "resolved": False,
        }
        body_name = object_id.split(":", 1)[-1]
        body_id = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body_name))
        link_id = link_bodies.get(attach_link, -1)
        if link_id < 0:
            link_id = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, attach_link))
        pose = getattr(obj, "pose_in_link", None)
        if body_id < 0 or link_id < 0 or pose is None:
            rec["reason"] = "attach link, payload body or pose_in_link unresolved"
            out.append(rec)
            continue
        link_rot = np.asarray(data.xmat[link_id], dtype=np.float64).reshape(3, 3)
        link_pos = np.asarray(data.xpos[link_id], dtype=np.float64)
        rel = _rot_from_quat_xyzw(tuple(float(v) for v in pose.quat_xyzw))
        if rel is None:
            rec["reason"] = "pose_in_link quaternion is not unit"
            out.append(rec)
            continue
        kernel_pos = link_pos + link_rot @ np.asarray(pose.xyz, dtype=np.float64)
        sim_pos = np.asarray(data.xpos[body_id], dtype=np.float64)
        # Orientation too. A translation-only slip understates a payload that
        # PIVOTS in the gripper: the origin barely moves while the far end of a
        # 42 mm half-extent object sweeps tens of millimetres. The bound on how
        # far ANY point of the kernel's model is from the body is the
        # translation plus the chord the rotation sweeps at the body's radius.
        kernel_rot = link_rot @ rel
        sim_rot = np.asarray(data.xmat[body_id], dtype=np.float64).reshape(3, 3)
        cos_theta = (np.trace(kernel_rot.T @ sim_rot) - 1.0) / 2.0
        theta = float(np.arccos(np.clip(cos_theta, -1.0, 1.0)))
        radius = 0.0
        for geom in range(int(model.ngeom)):
            if int(model.geom_bodyid[geom]) != body_id:
                continue
            reach = float(np.linalg.norm(np.asarray(model.geom_pos[geom]))) + float(
                model.geom_rbound[geom]
            )
            radius = max(radius, reach)
        translation = float(np.linalg.norm(kernel_pos - sim_pos))
        rec.update(
            {
                "resolved": True,
                "kernel_world_xyz": [round(float(v), 6) for v in kernel_pos],
                "sim_world_xyz": [round(float(v), 6) for v in sim_pos],
                "slip_m": round(translation, 6),
                "rotation_deg": round(float(np.degrees(theta)), 3),
                "body_radius_m": round(radius, 6),
                "max_point_slip_m": round(translation + 2.0 * np.sin(theta / 2.0) * radius, 6),
            }
        )
        out.append(rec)
    return out


def occupied_cell_keys(
    *,
    occupancy: Sequence[int] | Any,
    grid_origin: Sequence[float],
    grid_resolution: float,
    grid_size: Sequence[int],
    grid_orientation_xyzw: Sequence[float],
    base_rot: Any,
    base_offset: Any,
    max_cells: int = _MAX_PREATTACH_CELLS,
) -> tuple[frozenset[tuple[int, int, int]], bool]:
    """Every occupied cell of one published grid, as world-lattice integer keys.

    The published lattice is the source map's, fixed in map/odom, so a cell's
    WORLD centre is stable across messages even as the base-frame ``origin``
    slides with the robot. Quantising that centre by the resolution therefore
    gives a key that names the same physical cell in any later message, which
    is what lets a stop ask whether its cell predates an event.

    Keys are ``floor(centre_world / resolution)`` — which cell of the world
    lattice the centre falls in, NOT the nearest lattice node. Rounding is the
    wrong operator and fails in the ordinary case: when the grid origin is a
    multiple of the resolution every cell centre sits exactly on a rounding
    boundary, so ``rint`` and ``round`` disagree on all of them and the same
    physical cell keys two ways. Under ``floor`` a centre sits half a cell from
    either edge, the furthest it can be from a boundary.

    The lattice need not align with multiples of the resolution for this to be
    a bijection — only to be consistent, which it is, because every message
    comes from the one map. ``preattach_verdict`` still compares over a
    one-cell neighbourhood, so a lattice that does drift shows up as an
    adjacent hit rather than a silent miss.

    Args:
        occupancy: the message's ``occupancy`` bytes; non-zero is occupied.
        grid_origin: base-frame position of voxel ``(0,0,0)``'s minimum corner.
        grid_resolution: cell size in metres.
        grid_size: ``(size_x, size_y, size_z)``.
        grid_orientation_xyzw: the grid's own rotation (``OccupancyVoxels
            .orientation``). A non-unit quaternion yields an empty set, never
            an identity assumption — same posture as ``voxel_backing_record``.
        base_rot: 3x3 world rotation of the grid's ``header.frame_id`` body.
        base_offset: world position of that body.
        max_cells: refuse to build a set larger than this, reporting the
            truncation rather than silently sampling part of the grid.

    Returns:
        ``(keys, truncated)``. ``truncated`` is True when the occupied count
        exceeded ``max_cells``, in which case ``keys`` is empty — a partial set
        would answer "not pre-existing" for cells it simply never looked at,
        which is the one wrong answer this record must not give.
    """
    import numpy as np

    size = [int(v) for v in grid_size]
    resolution = float(grid_resolution)
    total = size[0] * size[1] * size[2] if len(size) == _XYZ else 0
    # A non-unit quaternion is refused rather than read as identity, same as
    # ``voxel_backing_record``: a confident set about the wrong lattice is worse
    # than no set.
    grid_rot = (
        _rot_from_quat_xyzw(grid_orientation_xyzw) if total > 0 and resolution > 0.0 else None
    )
    if grid_rot is None:
        return frozenset(), False
    occ = np.asarray(occupancy, dtype=np.uint8).reshape(-1)
    if occ.size < total:
        return frozenset(), False
    flat = np.flatnonzero(occ[:total])
    if flat.size > int(max_cells):
        return frozenset(), True
    if flat.size == 0:
        return frozenset(), False
    ix = flat % size[0]
    iy = (flat // size[0]) % size[1]
    iz = flat // (size[0] * size[1])
    local = (np.stack([ix, iy, iz], axis=1).astype(np.float64) + 0.5) * resolution
    centre_base = (
        np.asarray(list(grid_origin), dtype=np.float64)
        + local @ np.asarray(grid_rot, dtype=np.float64).T
    )
    centre_world = centre_base @ np.asarray(base_rot, dtype=np.float64).T + np.asarray(
        base_offset, dtype=np.float64
    )
    keys = np.floor(centre_world / resolution).astype(np.int64)
    return frozenset(map(tuple, keys.tolist())), False


def preattach_verdict(
    *,
    world_xyz: Sequence[float],
    resolution: float,
    preattach_keys: frozenset[tuple[int, int, int]] | None,
) -> dict[str, object]:
    """Did the cell at ``world_xyz`` already exist when the payload was masked?

    The question #272 turns on. A carried payload stopping on a cell that
    predates its own grasp is stopping on occupancy it authored while it was
    still world geometry; one that postdates the grasp is a live map defect
    with a different cause. A single stop snapshot cannot tell those apart --
    ``voxel_backing_record``'s ``attached_payload`` verdict says only that the
    payload is in the cell NOW.

    **``preexisting`` is not a finding on its own, and reading it alone inverts
    what it means.** A cell backed by world geometry is ALWAYS pre-existing --
    the counter was there before the grasp -- so counting how many stops report
    True answers nothing. The payload-authored case is the *conjunction*:
    ``voxel_backing_record``'s verdict is ``attached_payload`` (no ``solid_world``
    in the cell at all) AND this says the cell predates the attach. Measured
    2026-09-12, a 4-round `fridge` battery produced three stops all reporting
    ``preexisting: True`` of which exactly one was payload-authored.

    ``within_one_cell`` is reported beside the exact hit as the cheap guard on
    the keying itself: the key quantises a float centre, and if the published
    lattice ever drifts relative to the resolution the same physical cell lands
    one key over. A neighbourhood hit makes that visible instead of silently
    answering "no".

    Returns:
        A JSON-safe dict, or ``{"available": False, ...}`` when no pre-attach
        snapshot was taken -- never a bare False, which would read as "the cell
        is new" when the truth is "nobody looked".
    """
    if preattach_keys is None:
        return {"available": False, "reason": "no pre-attach grid snapshot"}
    if not preattach_keys:
        return {"available": False, "reason": "pre-attach grid snapshot was empty or truncated"}
    res = float(resolution)
    if res <= 0.0:
        return {"available": False, "reason": "grid resolution is not positive"}
    key = tuple(math.floor(float(v) / res) for v in world_xyz)
    neighbourhood = any(
        (key[0] + dx, key[1] + dy, key[2] + dz) in preattach_keys
        for dx in (-1, 0, 1)
        for dy in (-1, 0, 1)
        for dz in (-1, 0, 1)
    )
    return {
        "available": True,
        "preexisting": key in preattach_keys,
        "within_one_cell": neighbourhood,
        "cell_key": list(key),
        "preattach_cells": len(preattach_keys),
    }


def voxel_backing_for_cell(
    model: Any,  # reason: optional MuJoCo pybind type
    data: Any,  # reason: optional MuJoCo pybind type
    cell: Mapping[str, Any],
    *,
    robot_body_ids: frozenset[int],
    attached_body_ids: frozenset[int],
    base_frame_body: str | None,
) -> dict[str, object] | None:
    """``voxel_backing_record`` for one cached ``/openral/world_voxels`` cell.

    The single place a cell dict is unpacked into that function's arguments, so
    the two callers cannot disagree about which of them they pass -- and they
    did. The in-snapshot path carried ``grid_orientation_xyzw``; the late path
    (``SimSensorBridge._late_voxel_backing``) omitted it and silently took
    the identity default, which places the probe cube by the OctoMap lattice's
    axes only when those happen to be the base frame's. On a rotated base they
    are not: three world-collision stops measured on a live
    ``robocasa_baguette`` carry decoded to cells 2.9-3.1 m from the stopping
    link, and every one reported ``verdict: "unbacked"`` with 27 rays cast and
    0 hits -- a confident verdict about the wrong cube, which
    ``voxel_backing_record``'s own contract calls worse than none.

    That is the path that matters. The snapshot is never delayed for the
    kernel's evidence, so the late path is where most stops are adjudicated:
    14 of 15 across the 2026-08-26 battery, and 3 of 3 on the runs above.

    Returns ``None`` when the cell names no index.
    """
    if cell.get("index") is None:
        return None
    return voxel_backing_record(
        model,
        data,
        voxel_index=int(cell["index"]),
        grid_origin=list(cell.get("origin", (0.0, 0.0, 0.0))),
        # The grid's lattice is the OctoMap's; without its rotation this
        # probes a cube the kernel never stopped on.
        grid_orientation_xyzw=list(cell.get("orientation", (0.0, 0.0, 0.0, 1.0))),
        grid_resolution=float(cell.get("resolution", 0.0)),
        grid_size=list(cell.get("size", (0, 0, 0))),
        robot_body_ids=robot_body_ids,
        attached_body_ids=attached_body_ids,
        base_frame_body=cell.get("frame_body", base_frame_body),
    )


def estop_ground_truth_snapshot(
    model: Any,
    data: Any,
    *,
    robot_body_ids: frozenset[int],
    attached_body_ids: frozenset[int] = frozenset(),
    probe_body_ids: frozenset[int] | None = None,
    base_frame_body: str | None = None,
    joint_state: Any = None,
    description: Any = None,
    evidence_voxel: Any = None,
    distmax_m: float = _NEAREST_PROBE_DISTMAX_M,
    max_pairs: int = _NEAREST_PROBE_MAX_PAIRS,
    max_calls: int = _NEAREST_PROBE_MAX_CALLS,
    solve_budget_s: float = _SNAPSHOT_SOLVE_BUDGET_S,
) -> dict[str, object]:
    """MuJoCo ground truth for one safety stop, attached payload or not.

    Every kernel E-stop gets one of these (CLAUDE.md §1.4) — without it a
    stop cannot be adjudicated real-vs-false after the fact. Payload
    sections populate only when something is carried; robot↔world
    sections always populate, which a PRE-GRASP arm↔world stop needs (the
    2026-08-13 post-fix matrix had 3 of 4 stops in that class with zero
    ground truth).

    **Contact lists are not a penetration oracle.** MuJoCo
    contype/conaffinity exclusions can suppress a contact entirely (field
    round: an arm 30 mm inside a freezer door with ``ncon == 0``). An
    empty ``robot_world_contacts`` means "MuJoCo reported no contact",
    never "nothing is interpenetrating" — the ``nearest_*_pairs`` probes
    are the adjudicator, and the record carries this as
    ``contacts_caveat``.

    **The probes measure only between solid geoms, on every side.** A
    geom with neither ``contype`` nor ``conaffinity`` cannot collide with
    anything and is never checked by the kernel, so a signed distance
    against one is not a penetration (rounds 5/6: payload "134 mm inside
    ``cab_1_left_group_reg_main``", a RoboCasa region marker; 2026-08-23
    fridge round: ``robot0_g42_vis``, a visual shell, touching the
    freezer door at 0.000 m while the nearest solid pair on the same link
    was 2.5 mm clear). The filter covers the robot and payload sides too,
    not just the world side — scoping a probe side by *body* does not
    scope it to solid geometry, since a link body carries its visual
    meshes alongside its collision geom (same rule as
    ``_sim_attachment_evidence._support_candidate_geoms``). Each probe's
    coverage block reports ``noncollidable_world_geoms_excluded``,
    ``noncollidable_side_geoms_excluded`` and
    ``noncollidable_other_geoms_excluded`` so the omission is visible,
    not silent, letting a downstream adjudicator tell a trustworthy 0 m
    pair from one recorded before the filter existed. Pairs whose
    bitmasks merely fail to *meet* are still measured: suppression is a
    property of the pair, not the geom, and that is what the probe
    adjudicates.

    Args:
        model: live ``mujoco.MjModel``.
        data: live ``mujoco.MjData`` at the stop instant.
        robot_body_ids: the robot's own MJCF body ids (the depth self-filter
            set — derived from the manifest joint prefixes). Scopes the
            contact lists and the payload↔world exclusion.
        attached_body_ids: currently carried payload body ids (empty when
            nothing is attached).
        probe_body_ids: robot bodies the near-miss probes may rank — the
            kernel-checked links from ``kernel_checked_body_ids``.
            ``None`` falls back to ``robot_body_ids`` and is reported as
            ``probe_robot_scope: "all_robot_bodies"``, which on a mobile base
            lets wheel↔floor pairs (0-2 mm, and deliberately unchecked by the
            kernel) crowd out the arm.
        base_frame_body: MJCF body that ``base_frame`` denotes on ``/tf``.
            The kernel's collision FK is base-relative, so its world pose is
            what maps a reconstructed configuration back into MuJoCo world
            coordinates.
        joint_state: the HAL's ``JointState`` at the stop
            (the same vector the kernel seeded ``q_meas`` from), or ``None``.
        description: the ``RobotDescription`` whose ``collision_geometry`` is
            the kernel's collision model. Supplying it turns on
            ``adjudication_budget`` (``collision_model_mesh_slop``) and
            widens the probe window to that budget.
        evidence_voxel: the world-voxel cell the kernel stopped on, as
            ``{"index": int, "origin": (x, y, z), "resolution": float,
            "size": (nx, ny, nz)}`` (optionally ``"frame_body"``). Supplying it
            turns on ``evidence_voxel_backing``
            (``voxel_backing_record``) — the only part of this record that
            looks at the MAP rather than at MuJoCo alone.
        distmax_m: near-miss probe window *floor*. The window actually used is
            ``max(distmax_m, admissible_gap_m)`` and is reported as
            ``adjudication_budget.probe_distmax_used_m``.
        max_pairs: cap on reported nearest pairs, per probe.
        solve_budget_s: wall-time budget for the exact solves of the whole
            snapshot (every probe). Past it, pairs the window test cannot reject
            are reported ``method="solve-skipped"`` (uncertified) and counted in
            each probe's ``solve_skipped_pairs``, and an overlapping pair still being
            solved is reported without its depth (``"gjk-overlap"``); this bounds how
            long the snapshot holds the HAL executor (and so ``/openral/estop_cleared``).
        max_calls: cap on exact distance solves per probe. The
            prefilter ranks candidates by proximity first and spends the
            budget round-robin across the probed geoms, so this truncates the
            far end of each probe, never the close one, and never at the cost
            of leaving a geom unprobed while the budget covers the geom count.

    Returns:
        A JSON-safe dict: ``stop_class`` (``"attached_payload"`` when a
        payload is carried, else ``"robot_world"``), ``sim_time_s``,
        ``contacts_caveat``, ``attached_bodies``, ``payload_contacts``,
        ``robot_world_contacts``, ``nearest_robot_world_pairs``,
        ``nearest_probe_coverage``, ``nearest_payload_world_pairs``,
        ``nearest_payload_world_coverage``, ``nearest_payload_robot_pairs``,
        ``nearest_payload_robot_coverage``, ``probe_robot_scope``,
        ``probe_excluded_robot_bodies``, ``robot_joint_state``,
        ``base_frame_tf``, ``adjudication_budget`` and
        ``evidence_voxel_backing``.

        ``adjudication_budget`` makes a kernel number and a probe number
        comparable: the kernel measures OBB-to-voxel, the probes measure
        mesh-to-mesh, and the admissible gap is
        ``corner_slop(link) + voxel_half_diagonal`` (the 2026-08-22 round
        subtracted the two directly with only the quantization term and
        called a conservative, correct ``panda_link1`` stop a false
        positive).

        ``evidence_voxel_backing`` is the map-side half — what MuJoCo has
        at the cell the kernel stopped on, no geom class excluded; ``None``
        when no evidence voxel was supplied.

        Each probe's coverage block is what makes an *absent* pair
        readable: an empty near-miss list means "nothing was close" only
        when ``truncated`` is false and ``side_geoms_probed == side_geoms``.
        ``noncollidable_world_geoms_excluded`` /
        ``noncollidable_side_geoms_excluded`` /
        ``noncollidable_other_geoms_excluded`` name the non-solid geometry
        the probe deliberately skipped, per side. Payload coverage blocks
        are ``{}`` when nothing is carried, matching their empty pair lists.
    """
    attached_bodies = sorted(attached_body_ids)
    attached = frozenset(attached_bodies)
    probe_robot = robot_body_ids if probe_body_ids is None else (probe_body_ids & robot_body_ids)
    # The probe measures MESH-to-mesh; the kernel measures OBB-to-voxel. Widen
    # the window to the gap the collision model's own conservatism can already
    # account for, so the backing geometry of a stop cannot fall outside the
    # probe purely because the OBB corner reached further than the mesh. Widen
    # only: a derived window narrower than the default would recreate
    # silence-as-evidence from the other side.
    slop = collision_model_mesh_slop(model, description) if description is not None else {}
    voxel_half_diagonal = 0.0
    if isinstance(evidence_voxel, dict):
        cell_m: Any = evidence_voxel.get("resolution", 0.0)
        voxel_half_diagonal = float(cell_m) * 3.0**0.5 / 2.0
    max_slop: Any = slop.get("max_corner_slop_m", 0.0)
    budget = float(max_slop or 0.0) + voxel_half_diagonal
    # An attached-payload SELF stop has an OBB on both sides — the payload's
    # published primitives against the link OBBs — so the voxel term does not
    # apply and the payload's own corner slop does. Charging only the link's
    # share under-counts the admissible gap and makes a conservative, correct
    # stop read as a misattributed one.
    payload_slop = attached_payload_mesh_slop(model, data, attached_body_ids=attached)
    max_payload_slop: Any = payload_slop.get("max_corner_slop_m", 0.0)
    # #266: the world-voxel payload composition. `inf` when a degenerate
    # refinement left the overhang unmeasurable — the consumer must then read
    # "no budget", never a zero it would score a correct stop against.
    max_payload_overhang: Any = payload_slop.get("max_model_overhang_m", 0.0)
    payload_world_budget = float(max_payload_overhang or 0.0) + voxel_half_diagonal
    self_budget = float(max_slop or 0.0) + float(max_payload_slop or 0.0)
    # Widen the probe window to whichever comparison this stop needs, never
    # narrow it: a window derived below the default would recreate
    # silence-as-evidence from the other side.
    distmax_used = max(float(distmax_m), budget, self_budget if attached_bodies else 0.0)
    distmax_m = distmax_used
    # World side excludes the WHOLE robot, not just the probed subset: a link
    # the kernel does not check (the gripper, the base) is still the robot,
    # never an obstacle it could be "near".
    solve_deadline = time.monotonic() + float(solve_budget_s)
    robot_world_pairs, robot_world_coverage = _nearest_pair_records(
        model,
        data,
        side=probe_robot,
        other_excluded=attached | robot_body_ids,
        distmax_m=distmax_m,
        max_pairs=max_pairs,
        max_calls=max_calls,
        solve_deadline=solve_deadline,
    )
    # Payload↔world: the margin stop a carried object triggers, which realized
    # contacts alone cannot adjudicate.
    # Payload↔robot-link self-pairs: the kernel's own
    # ``check_attached_self_collision``. A sink_cup stop at -0.62 mm against
    # panda_link5 was unadjudicable without this.
    payload_world_pairs: list[dict[str, object]] = []
    payload_world_coverage: dict[str, object] = {}
    payload_robot_pairs: list[dict[str, object]] = []
    payload_robot_coverage: dict[str, object] = {}
    if attached_bodies:
        payload_world_pairs, payload_world_coverage = _nearest_pair_records(
            model,
            data,
            side=attached,
            other_excluded=robot_body_ids,
            distmax_m=distmax_m,
            max_pairs=max_pairs,
            max_calls=max_calls,
            solve_deadline=solve_deadline,
        )
        payload_robot_pairs, payload_robot_coverage = _nearest_pair_records(
            model,
            data,
            side=attached,
            other_included=probe_robot,
            distmax_m=distmax_m,
            max_pairs=max_pairs,
            max_calls=max_calls,
            solve_deadline=solve_deadline,
        )
    # Link<->link self-pairs: the kernel's own `check_self_collision`. Until
    # #216 this probe did not exist, and the whole robot being excluded from
    # every other probe's far side made such a pair STRUCTURALLY impossible to
    # emit — so a `kind=self` stop naming two bare links had no ground truth at
    # all, and the harness scored it against world geometry instead (#208).
    # Unconditional: unlike the payload probes this needs nothing carried.
    link_link_pairs, link_link_coverage = _nearest_pair_records(
        model,
        data,
        side=probe_robot,
        other_included=probe_robot,
        within_side=True,
        distmax_m=distmax_m,
        max_pairs=max_pairs,
        max_calls=max_calls,
        solve_deadline=solve_deadline,
    )
    voxel_backing: dict[str, object] | None = None
    if isinstance(evidence_voxel, dict):
        voxel_backing = voxel_backing_for_cell(
            model,
            data,
            evidence_voxel,
            robot_body_ids=robot_body_ids,
            attached_body_ids=attached,
            base_frame_body=base_frame_body,
        )
    snapshot: dict[str, object] = {
        "stop_class": "attached_payload" if attached_bodies else "robot_world",
        "sim_time_s": round(float(data.time), 6),
        "contacts_caveat": _CONTACTS_CAVEAT,
        "probe_robot_scope": "all_robot_bodies"
        if probe_body_ids is None
        else "kernel_checked_links",
        "probe_excluded_robot_bodies": _body_names(model, robot_body_ids - probe_robot),
        "attached_bodies": [_body_record(model, data, body_id) for body_id in attached_bodies],
        "payload_contacts": _contact_records(model, data, side=attached, other_excluded=frozenset())
        if attached_bodies
        else [],
        "robot_world_contacts": _contact_records(
            model, data, side=robot_body_ids, other_excluded=attached
        ),
        "nearest_robot_world_pairs": robot_world_pairs,
        "nearest_probe_coverage": robot_world_coverage,
        "nearest_payload_world_pairs": payload_world_pairs,
        "nearest_payload_world_coverage": payload_world_coverage,
        "nearest_payload_robot_pairs": payload_robot_pairs,
        "nearest_payload_robot_coverage": payload_robot_coverage,
        "nearest_link_link_pairs": link_link_pairs,
        "nearest_link_link_coverage": link_link_coverage,
        # The budget every kernel-vs-probe comparison needs, carried with the
        # verdict so no future round has to reconstruct it.
        "adjudication_budget": {
            "rule": (
                "kernel distances are OBB-to-voxel; ground-truth probes are "
                "mesh-to-mesh. The admissible gap is "
                "corner_slop(link) + voxel_half_diagonal."
            ),
            "max_corner_slop_m": slop.get("max_corner_slop_m"),
            "voxel_half_diagonal_m": round(voxel_half_diagonal, 6),
            "admissible_gap_m": round(budget, 6),
            "probe_distmax_default_m": round(float(_NEAREST_PROBE_DISTMAX_M), 6),
            "probe_distmax_used_m": round(distmax_used, 6),
            "collision_model_slop": slop or None,
            # The self-collision half. Distinct from the block above because
            # the geometry is: no voxel is involved, and BOTH sides are OBBs.
            # The payload-vs-WORLD-VOXEL half (#266), and the block the
            # adjudicator was missing entirely: 97 % of the 2026-09-10 A/B's
            # 15 mm stops were this class, and every one of them was charged
            # the top-level ROBOT LINK's corner slop — a term for a pair the
            # stop does not involve. One OBB-or-DOP and one voxel, so the
            # composition is the payload's own model overhang plus the cell
            # half-diagonal.
            "payload_world_voxel": {
                "rule": (
                    "an attached-payload WORLD stop (collision_kind 'world', "
                    "link_a 'attached:<id>') is checked payload-model to voxel "
                    "cube, with no robot link on either side. The admissible "
                    "gap against a mesh-to-mesh probe is "
                    "payload_model_overhang + voxel_half_diagonal. The overhang "
                    "is measured over whichever solid the kernel checks -- the "
                    "#266 refinement's DOP where one ships, the box otherwise "
                    "-- so it is NOT max_payload_corner_slop_m, which is the "
                    "box's and belongs to the self-collision block."
                ),
                "max_payload_model_overhang_m": payload_slop.get("max_model_overhang_m"),
                "voxel_half_diagonal_m": round(voxel_half_diagonal, 6),
                "admissible_gap_m": round(payload_world_budget, 6),
                "payload_slop": payload_slop or None,
            }
            if attached_bodies
            else None,
            "self_collision": {
                "rule": (
                    "an attached-payload self stop (collision_kind 'self', "
                    "link_a 'attached:<id>') is checked payload-primitive-OBB "
                    "to link-OBB, with no voxel on either side. The admissible "
                    "gap against a mesh-to-mesh probe is "
                    "corner_slop(link) + payload_corner_slop -- per-link slop "
                    "is in collision_model_slop.links[<link_b>]."
                ),
                "max_link_corner_slop_m": slop.get("max_corner_slop_m"),
                "max_payload_corner_slop_m": payload_slop.get("max_corner_slop_m"),
                "admissible_gap_m": round(self_budget, 6),
                "payload_slop": payload_slop or None,
            }
            if attached_bodies
            else None,
            # The link<->link half (#216). Distinct again: no voxel, no
            # payload, and since #202 the kernel may have judged the pair at
            # HULL fidelity rather than box, which needs a different term.
            "link_link": {
                "rule": (
                    "a link-vs-link self stop (collision_kind 'self', both "
                    "parties bare links) is checked OBB-to-OBB, or -- when both "
                    "links ship stage-2 tight geometry (#191/#202) -- exact "
                    "hull to exact hull. Neither has a voxel. Against a "
                    "mesh-to-mesh probe the admissible gap is "
                    "corner_slop(link_a) + corner_slop(link_b) for the BOX "
                    "case, or hull_overhang_m(link_a) + hull_overhang_m(link_b) "
                    "for the HULL case (#221) -- both per-link, not maxed, so "
                    "the consumer looks them up in collision_model_slop.links "
                    "by the kernel's own party names rather than reading a "
                    "value off this block. A link with no measured overhang "
                    "(no stage-2 hull, or a hull with no source mesh) leaves "
                    "the pair unadjudicable. Which case applies is stated by "
                    "the kernel, not inferred -- `safety.collision "
                    "depth_is_box_bound=1` (#213) means the reported depth is "
                    "the OBB's bound and the box term applies."
                ),
                "max_corner_slop_m": slop.get("max_corner_slop_m"),
                # A snapshot-wide upper bound for the BOX case only: both sides
                # are links, so this charges the worst-observed corner slop
                # twice. It is deliberately not the tightest possible number --
                # see the per-link entries in collision_model_slop.links for
                # that -- but it needs no pair identity, unlike the hull term.
                "admissible_gap_box_m": round(2.0 * float(max_slop or 0.0), 6),
            }
            if slop
            else None,
        },
        "evidence_voxel_backing": voxel_backing,
        "robot_joint_state": _joint_state_record(joint_state),
        "base_frame_tf": None,
    }
    if base_frame_body is not None:
        import mujoco  # reason: optional sim dep

        body_id = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, base_frame_body))
        if body_id >= 0:
            snapshot["base_frame_tf"] = {
                "body": base_frame_body,
                "world_xyz": [round(float(v), 6) for v in data.xpos[body_id]],
                "world_quat_wxyz": [round(float(v), 6) for v in data.xquat[body_id]],
            }
    return snapshot


def _joint_state_record(joint_state: Any) -> dict[str, object] | None:
    """A HAL ``JointState`` as the JSON ``robot_joint_state`` block, or ``None``."""
    if joint_state is None:
        return None
    return {
        "name": list(joint_state.name),
        "position": [round(float(value), 6) for value in joint_state.position],
        "velocity": [round(float(value), 6) for value in joint_state.velocity],
        "stamp_ns": int(joint_state.stamp_ns),
    }


def isaac_estop_ground_truth_record(
    contacts: Mapping[str, Any],
    *,
    joint_state: Any = None,
    evidence_voxel: Mapping[str, object] | None = None,
    attached_object_ids: Sequence[str] = (),
) -> dict[str, object]:
    """The Isaac counterpart of ``estop_ground_truth_snapshot``, from a sidecar reply.

    ``contacts`` is ``_IsaacSimSidecar.contact_ground_truth()`` (the sidecar's
    PhysX contact report for the last physics step). The keys follow the MuJoCo
    record where they mean the same thing -- ``sim_time_s``,
    ``robot_world_contacts`` (here one record per collider pair with
    ``min_separation_m``, negative = penetration), ``nearest_robot_world_pairs``,
    ``contacts_caveat``, ``robot_joint_state`` -- and stay out where Isaac has no
    honest equivalent: no payload sections (a carried object is a non-robot
    collider, so its contacts with the robot are in ``robot_world_contacts``;
    the kernel's attached ids are listed as ``attached_object_ids``), no
    ``adjudication_budget`` and no voxel backing (both need MuJoCo geometry).
    ``nearest_robot_world_pairs`` is ``None`` and says why
    (``nearest_unavailable_reason``): PhysX offers no shape-to-shape distance,
    so a pair beyond the contactOffset band is invisible, and an empty contact
    list is not "nothing was close".

    Example:
        >>> reply = {
        ...     "sim_time_ns": 4_850_000_000,
        ...     "robot_world_contacts": [],
        ...     "nearest_robot_world_pairs": None,
        ...     "contacts_caveat": "...",
        ... }
        >>> rec = isaac_estop_ground_truth_record(reply)
        >>> rec["backend"], rec["sim_time_s"], rec["stop_class"], rec["robot_world_contacts"]
        ('isaacsim', 4.85, 'robot_world', [])
    """
    sim_time_ns = contacts.get("sim_time_ns")
    pairs = contacts.get("robot_world_contacts") or []
    return {
        "backend": "isaacsim",
        "stop_class": "attached_payload" if attached_object_ids else "robot_world",
        "attached_object_ids": sorted(attached_object_ids),
        "sim_time_s": None if sim_time_ns is None else round(int(sim_time_ns) / 1e9, 6),
        "contacts_caveat": contacts.get("contacts_caveat"),
        "robot_world_contacts": list(pairs),
        "max_penetration_m": max(
            (max(0.0, -float(p["min_separation_m"])) for p in pairs), default=0.0
        ),
        "self_contact_points": contacts.get("self_contact_points"),
        "nearest_robot_world_pairs": contacts.get("nearest_robot_world_pairs"),
        "nearest_unavailable_reason": contacts.get("nearest_unavailable_reason"),
        "robot_prim": contacts.get("robot_prim"),
        "robot_joint_state": _joint_state_record(joint_state),
        "evidence_voxel": None if evidence_voxel is None else dict(evidence_voxel),
    }


def candidate_chunk_digest(
    *,
    stamp_ns: int,
    control_mode: int,
    horizon: int,
    n_dof: int,
    flat: Sequence[float],
    cartesian_delta_scale: Sequence[float] = (),
    ee_name: str = "",
    frame_id: str = "",
    rskill_id: str = "",
    trace_id: str = "",
    tick_index: int = 0,
    runner_session_id: int = 0,
) -> dict[str, object]:
    """One ``openral_msgs/ActionChunk``'s fields as a JSON-safe FK input.

    A predicted-horizon stop (``CollisionEvidence.horizon_step >= 0``) was
    evaluated at a configuration that exists nowhere in the simulator: the
    kernel integrated this chunk forward from the measured state (rows are
    joint configurations for JOINT_POSITION, joint velocity increments for
    JOINT_VELOCITY, or EE twists driven through the damped-least-squares
    Jacobian for CARTESIAN_DELTA — see
    ``cpp/openral_safety_kernel/src/lifecycle_kernel.cpp``). TF cannot
    reproduce it, so the snapshot logs the chunk itself: with the measured
    joint state, ``horizon_step`` and the kernel's own params, an offline
    tool can re-run that FK exactly.

    ``flat`` is reshaped into ``horizon`` rows of ``n_dof``; a length that
    disagrees with ``horizon * n_dof`` is reported as-is under
    ``flat`` with ``shape_mismatch: true`` rather than silently truncated.

    ``runner_session_id`` (0 = a session-less producer) is recorded with ``tick_index``:
    the tick number alone is ambiguous across a runner restart, so an adjudicator
    needs the pair to tell which runner produced the chunk the kernel stopped on.

    Example:
        >>> digest = candidate_chunk_digest(
        ...     stamp_ns=1, control_mode=5, horizon=2, n_dof=3, flat=[0.0, 0.1, 0.2, 0.3, 0.4, 0.5]
        ... )
        >>> digest["control_mode"], digest["ticks"]
        ('cartesian_delta', [[0.0, 0.1, 0.2], [0.3, 0.4, 0.5]])
    """
    from openral_core.schemas import UINT8_TO_CONTROL_MODE

    mode = UINT8_TO_CONTROL_MODE.get(int(control_mode))
    values = [round(float(value), 6) for value in flat]
    digest: dict[str, object] = {
        "stamp_ns": int(stamp_ns),
        "control_mode": mode.value if mode is not None else int(control_mode),
        "control_mode_uint8": int(control_mode),
        "horizon": int(horizon),
        "n_dof": int(n_dof),
        "cartesian_delta_scale": [round(float(v), 6) for v in cartesian_delta_scale],
        "ee_name": str(ee_name),
        "frame_id": str(frame_id),
        "rskill_id": str(rskill_id),
        "trace_id": str(trace_id),
        "tick_index": int(tick_index),
        "runner_session_id": int(runner_session_id),
    }
    if int(horizon) > 0 and int(n_dof) > 0 and len(values) == int(horizon) * int(n_dof):
        width = int(n_dof)
        digest["ticks"] = [values[i : i + width] for i in range(0, len(values), width)]
    else:
        digest["flat"] = values
        digest["shape_mismatch"] = True
    return digest


def initial_configuration_stop_record(
    snapshot: Mapping[str, object],
    *,
    stop_seq: int,
    last_action_ns: int,
    candidate_chunks_seen: int,
) -> dict[str, object] | None:
    """Classify a kernel stop that landed before the robot was ever commanded.

    A stop with ``last_action_ns == 0`` differs categorically from the
    mid-task stop the ``sim.estop_ground_truth_snapshot`` line reads like:
    no action has reached ``SimAttachedHAL.send_action`` yet — the single
    choke point every real action passes, stamped *before* any early
    return — so the configuration the kernel refused is the one the
    **scene reset produced**, not one a policy drove into. The robot was
    **spawned** somewhere unsafe, not doing something unsafe, and no
    policy, chunk, or margin tweak can clear it. The remedy is a
    scene-config change (a different seed, or pinned ``layout_ids`` /
    ``style_ids`` in ``backend_options``), not a safety one.

    This is observability only (CLAUDE.md §1.4): the stop itself is
    correct and is neither suppressed, delayed, nor altered — an initial
    pose that interpenetrates the scene is exactly what the kernel exists
    to refuse. This only names it, so an operator reading a run's
    artifacts does not spend a round debugging a policy that never got to
    act.

    ``candidate_chunks_seen`` is reported but deliberately does **not**
    gate: a chunk the kernel *rejected* is a candidate that was never
    applied, and that stop is still at the initial configuration.

    Args:
        snapshot: The ``estop_ground_truth_snapshot`` record for this stop.
            Read for ``sim_time_s`` and the closest ``nearest_robot_world_pairs``
            entry; any missing key is simply omitted from the result.
        stop_seq: The bridge's monotonic stop counter, joining this line to the
            ``sim.estop_ground_truth_snapshot`` line for the same stop.
        last_action_ns: ``SimAttachedHAL.last_action_ns`` — ``0`` until the
            first ``send_action``.
        candidate_chunks_seen: How many chunks the kernel had been offered on
            ``/openral/candidate_action`` when the stop fired.

    Returns:
        A JSON-safe record, or ``None`` when at least one action has already
        been applied (an ordinary mid-task stop, already fully covered by
        ``sim.estop_ground_truth_snapshot``).

    Example:
        >>> pairs = [{"body_a": "robot0_link7", "body_b": "fridge_door", "distance_m": 0.0025}]
        >>> record = initial_configuration_stop_record(
        ...     {"sim_time_s": 4.85, "nearest_robot_world_pairs": pairs},
        ...     stop_seq=1,
        ...     last_action_ns=0,
        ...     candidate_chunks_seen=0,
        ... )
        >>> record["violation"], record["nearest_robot_world_pair"]["body_b"]
        ('initial_configuration', 'fridge_door')
        >>> initial_configuration_stop_record(
        ...     {}, stop_seq=2, last_action_ns=17, candidate_chunks_seen=3
        ... ) is None
        True
    """
    if int(last_action_ns) != 0:
        return None
    record: dict[str, object] = {
        "violation": "initial_configuration",
        "stop_seq": int(stop_seq),
        "candidate_chunks_seen": int(candidate_chunks_seen),
        "detail": (
            "the safety kernel stopped before any action reached the HAL, so "
            "the refused configuration is the one the scene reset produced. "
            "This is a scene-initialization defect, not a policy or margin "
            "one: re-seed the scene or pin backend_options.layout_ids / "
            "style_ids to a combination whose initial pose is clear."
        ),
    }
    sim_time_s = snapshot.get("sim_time_s")
    if isinstance(sim_time_s, (int, float)):
        record["sim_time_s"] = float(sim_time_s)
    pairs = snapshot.get("nearest_robot_world_pairs")
    if isinstance(pairs, list) and pairs and isinstance(pairs[0], dict):
        record["nearest_robot_world_pair"] = dict(pairs[0])
    return record


@dataclass(frozen=True)
class _DepthCastCamera:
    """One camera of a ``_DepthCast``: what the executor fixed at the snapshot, and its cast."""

    name: str
    spec: SensorSpec
    kwargs: dict[str, Any]
    k: list[float]  # the depth raster's intrinsics
    pose: Any  # (4, 4) optical_in_base at the snapshot
    rgb: Any  # colour rendered at the snapshot on its own raster, or None
    colour_k: list[float]  # the colour raster's intrinsics
    strides: tuple[int, int]  # (depth stride, colour stride) in full-resolution pixels
    future: Future[tuple[Any, Any]]  # (depth raster, clearing mask) from the worker


@dataclass(frozen=True)
class _DepthCast:
    """One depth frame in flight: every camera's ray-cast from the same instant."""

    model: Any  # the live MjModel it was snapshotted from (a reset replaces it)
    epoch: int  # the bridge's episode when it started (an in-place reset bumps it)
    stamp: Any  # builtin_interfaces/Time of the snapshot
    barrier_revision: int  # the attachment barrier armed when it started
    excluded_bodies: frozenset[int]  # bodies masked from the cast (robot + attached)
    cameras: list[_DepthCastCamera]


class SimSensorBridge:
    """Wire + tear down sim-sensor publishers and the viewer on a lifecycle node.

    Args:
        node: the HAL ``LifecycleNode`` (provides ``create_publisher`` /
            ``create_timer`` / ``get_logger``).
        hal: the connected HAL; scene streams activate only when it exposes
            ``read_images`` / ``mujoco_handles``.
        description: host manifest — gates streams on declared sensors.
        viewer_enabled: open ``mujoco.viewer.launch_passive`` (graceful headless).
        camera_rate_hz / viewer_sync_rate_hz: timer rates.
        scan_rate_hz: LaserScan publish rate (Hz). Gated on manifest lidar_2d.
        scan_n_beams: Number of ray-cast beams per scan cycle.
        scan_max_range_m: Sensor max range; "no hit" beams clamp to this.
        scan_min_range_m: Sensor min range (near-field filter).
        depth_pixel_stride: Sim depth-cast pixel stride; ``0`` (default) sizes it from
            each sensor's declared resolution (``depth_cloud.depth_cast_stride``).
    """

    def __init__(  # noqa: PLR0915 — flat attribute-init list; extracting helpers would only obscure it
        self,
        node: Any,
        hal: Any,
        description: RobotDescription,
        *,
        viewer_enabled: bool = True,
        camera_rate_hz: float = 10.0,
        viewer_sync_rate_hz: float = 30.0,
        scan_rate_hz: float = 10.0,
        scan_n_beams: int = 360,
        scan_max_range_m: float = 12.0,
        scan_min_range_m: float = 0.05,
        depth_rate_hz: float = 10.0,
        depth_max_range_m: float = 5.0,
        depth_pixel_stride: int = 0,
        idle_hold_ms: float = 2000.0,
        attachment_heartbeat: bool = True,
        attachment_kernel_checked: bool = True,
        attachment_kernel_link_names: Sequence[str] | None = None,
        on_step: Any = None,
        on_attachment_perception_ready: Any = None,
    ) -> None:
        """Bind the node + HAL + manifest; opens no publishers until ``setup``.

        ``idle_hold_ms`` is the sim-only idle stepper's quiet window: it
        advances the env with a zero/HOLD action only when no real action has
        arrived within this window (so an active skill always wins). Default
        2000 ms — it MUST exceed the slowest action cadence of an active skill,
        which for a VLA is the re-inference gap (SmolVLA ≈ 0.45 s/chunk; π0.5 /
        MolmoAct ≈ 1 s). The original 200 ms assumed a 30-200 Hz S1 stream and
        so RACED a 2 Hz VLA: it injected ~8 HOLD steps between policy actions,
        corrupting the trajectory and burning the episode horizon (~100 env
        steps consumed in ~12 policy actions → the VLA never finished a grasp).
        2 s sits comfortably above any VLA re-inference gap yet below the
        reasoner's ~5 s idle tick, so idle-stepping resumes (cameras stay live)
        within ~2 s once a skill stops. A truly idle scene (no action ever,
        ``last_action_ns == 0``) idle-steps immediately.

        ``on_step``: an optional zero-arg callback invoked after each
        successful ``idle_step`` — the node uses it to refresh the proprio
        snapshot so odom / joint_state stay fresh while the scene idles. It runs
        in this bridge's (default / "sim") callback group, so reading the
        simulator inside it is safe.
        """
        self._node = node
        self._on_step = on_step
        self._on_attachment_perception_ready = on_attachment_perception_ready
        self._attachment_heartbeat = attachment_heartbeat
        # What the deploy launch told the HAL about the safety kernel's attached check:
        # whether it runs at all, and the collision-model link names it resolves. Without
        # the check nothing ever acknowledges an attachment revision.
        self._attachment_kernel_checked = attachment_kernel_checked
        self._attachment_kernel_link_names = (
            None if attachment_kernel_link_names is None else tuple(attachment_kernel_link_names)
        )
        self._hal = hal
        self._description = description
        self._viewer_enabled = viewer_enabled
        self._camera_rate_hz = camera_rate_hz
        self._idle_hold_ns = int(max(idle_hold_ms, 0.0) * 1_000_000)
        self._viewer_sync_rate_hz = viewer_sync_rate_hz
        self._scan_rate_hz = scan_rate_hz
        self._scan_from_snapshot = False
        self._scan_next_due_ns: int | None = None
        self._scan_last_frame: ProprioFrame | None = None
        self._scan_warned_ns: dict[str, int] = {}
        self._scan_n_beams = scan_n_beams
        self._scan_max_range_m = scan_max_range_m
        self._scan_min_range_m = scan_min_range_m
        self._depth_rate_hz = depth_rate_hz
        self._depth_max_range_m = depth_max_range_m
        if depth_pixel_stride < 0:
            from openral_core.exceptions import ROSConfigError

            raise ROSConfigError(
                f"depth_pixel_stride must be >= 0 (0 = sized from the sensor), got "
                f"{depth_pixel_stride}"
            )
        self._depth_pixel_stride = depth_pixel_stride
        # The depth ray-cast's worker (``_start_depth_cast``): one thread, one cast in
        # flight, on the caster's own (source model, MjModel copy, MjData) triple.
        self._depth_cast_pool: ThreadPoolExecutor | None = None
        self._depth_cast_copy: tuple[Any, Any, Any] | None = None
        self._depth_cast_pending: _DepthCast | None = None
        # Node-clock ns the last cast started (casts start at most once a depth period),
        # and the episode a cast belongs to (``reset_attachments`` bumps it: an in-place
        # reset keeps the MjModel, so ``_DepthCast.model`` alone cannot tell).
        self._depth_cast_started_ns: int | None = None
        self._depth_cast_epoch = 0
        # Advertised lazily, keyed by camera name — a manifest camera earns its
        # topic on its first real frame (see _advertise_camera).
        self._image_pubs: dict[str, Any] = {}
        self._camera_qos: Any = None
        # RGB CameraInfo per camera: cuVSLAM/nvblox need the pinhole intrinsics
        # + a TF-valid frame, which plain RGB streams don't otherwise carry.
        self._camera_info_pubs: dict[str, Any] = {}
        self._camera_info_specs: dict[str, Any] = {}
        # Per RGB camera: the tf2 frame its pixels are in (``image_frame_id``), stamped on
        # its Image and CameraInfo alike.
        self._image_frames: dict[str, str] = {}
        # (name, width, height) -> that camera's CameraInfo (or None): its K is static,
        # so it is built once per raster size and only re-stamped per frame.
        self._rgb_infos: dict[tuple[str, int, int], Any] = {}
        self._image_obs_key: dict[str, str] = {}
        # Per-camera last thumbnail emit timestamp (ns). Throttles the OTel
        # ``sensors.read_latest`` span to ~1 Hz while the ROS topic publishes
        # at the full camera_rate_hz.
        self._last_thumb_ns: dict[str, int] = {}
        self._image_missing_warned: set[str] = set()
        self._image_timer: Any = None
        self._camera_tf_timer: Any = None
        # (2026-06-04 idle-stepper amendment) — sim-only free-running
        # stepper timer. Created in setup ONLY when the HAL exposes ``idle_step``
        # AND has live MuJoCo handles (both sim gates); never against a real HAL.
        self._idle_timer: Any = None
        # ADR-0137: an e-stop hold that failed during this latch is not retried until it clears.
        self._estop_hold_failed: bool = False
        self._viewer: Any = None
        self._viewer_timer: Any = None
        self._scan_pub: Any = None
        self._scan_timer: Any = None
        # Depth-camera → PointCloud2 publishers, one per depth SensorSpec.
        # Feeds octomap_server → safety kernel world-collision voxel check.
        # Gated on live MuJoCo handles; _depth_disabled prevents repeated warnings.
        self._depth_pubs: dict[str, Any] = {}
        # Per depth camera, a dense 32FC1 depth image + CameraInfo
        # alongside the PointCloud2, so nvblox's projective depth integrator
        # (which rejects the sparse hit-only cloud) can build a `/map`.
        self._depth_image_pubs: dict[str, Any] = {}
        self._depth_info_pubs: dict[str, Any] = {}
        # A MuJoCo depth camera also publishes its colour at the depth raster,
        # registered to it pixel for pixel (``_render_registered_colour``): one
        # (model, renderer, scene option) and Image/CameraInfo pair each; a camera whose
        # K the MJCF camera cannot render registered, or whose render fails, is disabled once.
        self._depth_colour_pubs: dict[str, tuple[Any, Any]] = {}
        self._depth_colour_renderers: dict[str, tuple[Any, Any, Any]] = {}
        self._depth_colour_disabled: set[str] = set()
        # Optical frames latched on /tf_static under a manifest mount
        # (``_publish_optical_mount``): never also broadcast live, a frame has one parent.
        self._static_optical_frames: set[str] = set()
        # Backend RGB-D frames already published (identity per camera) and the
        # cameras warned for a colour/depth size mismatch (``_publish_depth_frame``).
        self._depth_frames_published: dict[str, Any] = {}
        self._depth_clouds_published: dict[str, Any] = {}
        self._depth_colour_mismatch_warned: set[str] = set()
        self._depth_timer: Any = None
        self._attachment_sub: Any = None
        self._attachment_ack_sub: Any = None
        self._attachment_voxel_sub: Any = None
        self._attachment_pub: Any = None
        self._place_declaration_sub: Any = None
        self._grasp_declaration_sub: Any = None
        # E-stop ground truth (diagnostics only — never gates anything).
        # ``/openral/estop`` triggers the snapshot; the candidate-chunk ring
        # and the last collision evidence let an offline tool reconstruct a
        # PREDICTED-horizon stop, whose configuration TF cannot reproduce.
        self._estop_sub: Any = None
        self._candidate_action_sub: Any = None
        self._safety_failure_sub: Any = None
        self._candidate_chunks: deque[dict[str, object]] = deque(maxlen=_CANDIDATE_CHUNK_HISTORY)
        self._last_collision_evidence: dict[str, object] | None = None
        # Geometry (not occupancy) of the last /openral/world_voxels grid, so a
        # `b=voxel_<n>` evidence line can be located in space at the stop.
        self._last_voxel_grid: dict[str, object] | None = None
        # Recent grid geometries WITH their header stamps (#275). The kernel's
        # evidence names a cell by index into the grid the kernel held; the
        # grid current at the evidence stamp is what that index decodes
        # against, and it is not always the latest one received. 32 at 10 Hz
        # is ~3 s, well past the 500 ms evidence window.
        self._voxel_grid_history: deque[dict[str, object]] = deque(maxlen=32)
        self._last_grid_decode: dict[str, object] | None = None
        # #272: the occupancy of the last grid, kept ONLY so the next masking
        # attach can freeze it. A stop then asks whether its cell predates the
        # grasp -- the difference between a payload tripping on occupancy it
        # authored itself and a live map defect with another cause.
        self._last_voxel_occupancy: Any = None
        self._preattach_cells: frozenset[tuple[int, int, int]] | None = None
        self._preattach_stamp_ns: int = 0
        self._preattach_revision: int = -1
        self._preattach_truncated: bool = False
        self._last_collision_evidence_ns: int = 0
        self._collision_evidence_warned: bool = False
        self._estop_seq: int = 0
        self._estop_stamp_ns: int = 0
        self._estop_awaiting_evidence: bool = False
        self._attachment_timer: Any = None
        self._attachment_revision: int = 0
        self._attachment_applied_revision: int = -1
        self._attachment_desired: list[Any] = []
        self._attachment_pending: list[Any] | None = None
        self._attachment_tracker: Any = None
        # The tracker on the manifest's own twin MJCF whose names the kernel knows, when the
        # HAL's scene model names its bodies otherwise (``_bind_attachment_tracker``).
        self._attachment_twin_tracker: Any = None
        self._attachment_depth_frames_remaining: int = 0
        self._attachment_voxel_updates_remaining: int = 0
        self._attachment_expect_voxel_update: bool = False
        # The attachment revision the armed barrier waits for a cleared grid for, and the
        # one-shot wall-clock note if that wait runs long (log only: never a release).
        self._attachment_barrier_revision: int = 0
        self._barrier_voxel_timer: Any = None
        # Wall/sim clocks when the barrier opened, for the per-grasp wait log.
        self._barrier_t0: tuple[float, int] | None = None
        self._attachment_transparent_depth_stamp_ns: int | None = None
        self._depth_disabled: set[str] = set()
        self._depth_base_body: str | None = None
        self._depth_base_body_id: int = -1
        # The MJCF body ``base_frame`` DENOTES on /tf — the arm mount, which on
        # a robosuite mobile manipulator sits a 0.70 m pedestal above the
        # chassis root cached above. Every ``base_frame -> …`` extrinsic is
        # measured against this one, so the published depth cloud lands where TF
        # says it does (ADR-0095). Equals ``_depth_base_body`` on fixed bases.
        self._base_frame_body: str | None = None
        # Robot's own MJCF body ids — dropped from the depth cloud so the
        # base-mounted camera doesn't voxelise the arm into its own world map.
        self._depth_self_bodies: frozenset[int] = frozenset()
        self._depth_bodies_resolved: bool = False
        self._tf_broadcaster: Any = None
        # Static world->base_frame TF (gives a fixed-base sim arm the
        # world root its TF tree otherwise lacks, so task-space state layouts
        # like ``libero_eef8d`` can read the WORLD-frame EE pose the policy was
        # trained on). Published once from the base body's MuJoCo world pose;
        # skipped for mobile bases (they publish odom->base).
        self._static_tf_broadcaster: Any = None
        self._world_base_published: bool = False
        # Cross-frame lift — RGB cameras whose optical-frame TF failed
        # to resolve (no MJCF camera); warned once, then skipped.
        self._camera_tf_disabled: set[str] = set()
        # OPENRAL_DASHBOARD_FLIP_180 — flip ONLY the dashboard thumbnail 180° so
        # bottom-up MuJoCo (LIBERO) renders show upright. The published Image (and
        # thus the policy observation) stays raw; the world_state node applies the
        # same display-only flip to its thumbnail, so both `sensors.read_latest`
        # emitters agree and the dashboard card never flickers between orientations.
        import os  # reason: env-gated display feature

        self._dashboard_flip_180 = os.environ.get(
            "OPENRAL_DASHBOARD_FLIP_180", ""
        ).strip().lower() in ("1", "true", "yes", "on")
        # Offscreen "cinecam" recorder (website-video capture): when
        # OPENRAL_CINECAM_DIR is set, render the pulled-back free-camera view
        # (same pose as the onscreen viewer) to numbered JPGs each tick. Robust
        # vs the onscreen GLFW window, which the desktop WM can unmap.
        self._cinecam_renderer: Any = None
        self._cinecam_cam: Any = None
        self._cinecam_opt: Any = None
        self._cinecam_timer: Any = None
        self._cinecam_frame: int = 0
        self._cinecam_out_dir: str = ""
        self._cinecam_model: Any = None
        self._cinecam_w: int = 0
        self._cinecam_h: int = 0
        self._cinecam_base_body: Any = None
        self._cinecam_setup_az: float = 0.0
        self._cinecam_setup_el: float = 0.0
        self._cinecam_setup_dist: float = 1.0

    @property
    def idle_hold_s(self) -> float:
        """The idle stepper's quiet window, in seconds.

        The longest gap between joint states the twin produces while an active
        skill pauses between actions.
        """
        return self._idle_hold_ns / 1e9

    def setup(self) -> None:
        """Activate every stream the manifest + HAL support. Idempotent-safe per activate."""
        # An on-demand renderer (Isaac) only needs frames as often as they are published.
        set_frame_period = getattr(self._hal, "set_frame_period_s", None)
        if callable(set_frame_period):
            set_frame_period(1.0 / max(self._camera_rate_hz, self._depth_rate_hz, 1.0))
        self._setup_cameras()
        self._setup_idle_stepper()
        self._setup_cinecam()
        self._setup_viewer()
        self._setup_scan()
        self._setup_attachment_state()
        self._setup_estop_ground_truth()
        self._setup_depth()
        # The first snapshot now, not after the 0.2 s timer: on a single-threaded executor the
        # timer queues behind the cameras' first renders, and the kernel's attached check fails
        # closed until a snapshot arrives. A no-op when the stream was withdrawn above.
        self._publish_attachment_state()

    def teardown(self) -> None:  # noqa: PLR0912, PLR0915  # reason: one symmetric resource cleanup
        """Cancel timers, destroy publishers, and close the viewer (idempotent)."""
        for t in (
            self._image_timer,
            self._camera_tf_timer,
            self._idle_timer,
            self._viewer_timer,
            self._cinecam_timer,
            self._scan_timer,
            self._depth_timer,
            self._attachment_timer,
        ):
            if t is not None:
                t.cancel()
        self._image_timer = self._idle_timer = self._camera_tf_timer = None
        self._viewer_timer = self._scan_timer = self._depth_timer = None
        self._attachment_timer = None
        self._cinecam_timer = None
        if self._depth_cast_pool is not None:
            # No wait: the cast reads only the caster's own model/data copies.
            self._depth_cast_pool.shutdown(wait=False, cancel_futures=True)
            self._depth_cast_pool = None
        self._depth_cast_pending = None
        self._depth_cast_copy = None
        self._depth_cast_started_ns = None
        if self._attachment_sub is not None:
            self._node.destroy_subscription(self._attachment_sub)
            self._attachment_sub = None
        if self._attachment_ack_sub is not None:
            self._node.destroy_subscription(self._attachment_ack_sub)
            self._attachment_ack_sub = None
        if self._attachment_voxel_sub is not None:
            self._node.destroy_subscription(self._attachment_voxel_sub)
            self._attachment_voxel_sub = None
        if self._place_declaration_sub is not None:
            self._node.destroy_subscription(self._place_declaration_sub)
            self._place_declaration_sub = None
        if self._grasp_declaration_sub is not None:
            self._node.destroy_subscription(self._grasp_declaration_sub)
            self._grasp_declaration_sub = None
        self._teardown_estop_ground_truth()
        if self._attachment_pub is not None:
            self._node.destroy_publisher(self._attachment_pub)
            self._attachment_pub = None
        if self._cinecam_renderer is not None:
            with contextlib.suppress(Exception):  # reason: renderer GL ctx may be gone
                self._cinecam_renderer.close()
            self._cinecam_renderer = None
        for pub in (*self._image_pubs.values(), *self._camera_info_pubs.values()):
            self._node.destroy_publisher(pub)
        self._image_pubs.clear()
        self._camera_info_pubs.clear()
        self._camera_info_specs.clear()
        self._image_frames.clear()
        self._rgb_infos.clear()
        self._image_obs_key.clear()
        self._camera_qos = None
        self._last_thumb_ns.clear()
        self._image_missing_warned.clear()
        if self._scan_pub is not None:
            self._node.destroy_publisher(self._scan_pub)
            self._scan_pub = None
        for pub in (
            *self._depth_pubs.values(),
            *self._depth_image_pubs.values(),
            *self._depth_info_pubs.values(),
            *(p for pair in self._depth_colour_pubs.values() for p in pair),
        ):
            self._node.destroy_publisher(pub)
        self._depth_pubs.clear()
        self._depth_image_pubs.clear()
        self._depth_info_pubs.clear()
        self._depth_colour_pubs.clear()
        for _model, renderer, _opt in self._depth_colour_renderers.values():
            with contextlib.suppress(Exception):  # reason: GL context already gone
                renderer.close()
        self._depth_colour_renderers.clear()
        self._depth_colour_disabled.clear()
        self._static_optical_frames.clear()
        self._depth_frames_published.clear()
        self._depth_clouds_published.clear()
        self._depth_colour_mismatch_warned.clear()
        self._depth_disabled.clear()
        self._depth_base_body = None
        self._depth_base_body_id = -1
        self._base_frame_body = None
        self._depth_self_bodies = frozenset()
        self._depth_bodies_resolved = False
        self._camera_tf_disabled.clear()
        self._tf_broadcaster = None
        self._static_tf_broadcaster = None
        self._world_base_published = False
        self.close_viewer()

    def close_viewer(self) -> None:
        """Close the MuJoCo passive viewer, if one is open. Idempotent; no rclpy calls.

        Also reached on a signal-driven exit, where ``teardown`` never runs (the rclpy
        context is already down): a viewer thread still running when GLFW's atexit
        ``terminate`` fires aborts (or segfaults) the HAL process.
        """
        if self._viewer is not None:
            with contextlib.suppress(Exception):  # reason: viewer already closed
                self._viewer.close()
            self._viewer = None

    # -- RGB cameras --
    def _setup_cameras(self) -> None:
        if not hasattr(self._hal, "read_images"):
            return
        rgb = [s for s in self._description.sensors if s.modality == "rgb"]
        if not rgb:
            return
        from rclpy.qos import QoSDurabilityPolicy, QoSProfile, QoSReliabilityPolicy

        self._camera_qos = QoSProfile(
            reliability=QoSReliabilityPolicy.RELIABLE,
            durability=QoSDurabilityPolicy.VOLATILE,
            depth=1,
        )
        # Record what the manifest declares, but do NOT advertise yet — each
        # camera earns its topic in ``_advertise_camera`` on its first real
        # frame. A manifest may declare a camera the *current* scene cannot
        # supply (robocasa's synthetic ``head`` nav cam is mobile-base-only and
        # opt-in via ``OPENRAL_ROBOCASA_HEAD_CAM``, set only when a
        # capability-matched rSkill consumes ``observation.images.head``);
        # advertising eagerly would publish a permanently silent
        # ``/openral/cameras/head/image`` that reads to any subscriber as a
        # live stream merely slow — waiting forever instead of failing.
        # Scenes key rendered frames by VLA slot (LIBERO emits only those;
        # robocasa also aliases them) — ``_frame_for_camera`` falls back to the
        # sensor name. The topic stays ``/openral/cameras/<sensor.name>/image``.
        self._image_obs_key.update(sensor_name_to_slot(self._description))
        from openral_core.depth_extrinsic import image_frame_id

        for s in rgb:
            self._camera_info_specs[s.name] = s
            self._image_frames[s.name] = image_frame_id(s, self._description.sensors)
            # A body-convention mount's optical child, as a real driver publishes it.
            self._publish_optical_mount(s, self._description.sensors)
        self._image_timer = self._node.create_timer(
            1.0 / max(self._camera_rate_hz, 1.0), self._publish_images
        )
        # Cross-frame lift — broadcast base_frame -> <camera>_optical_frame
        # for every RGB camera that owns a dedicated optical frame, from live
        # MuJoCo poses, so the world-state object-lift can project the world
        # voxel map into any detection camera (generic over robots/camera names).
        from tf2_ros import TransformBroadcaster

        if self._tf_broadcaster is None:
            self._tf_broadcaster = TransformBroadcaster(self._node)
        self._camera_tf_timer = self._node.create_timer(
            1.0 / max(self._camera_rate_hz, 1.0), self._publish_camera_optical_tfs
        )
        self._node.get_logger().info(
            f"SimSensorBridge: {len(rgb)} camera(s) declared, each advertised on "
            "its first frame: " + ", ".join(f"{s.name}<-{self._image_obs_key[s.name]}" for s in rgb)
        )

    def _advertise_camera(self, name: str) -> Any:
        """Create (once) and return the ``Image`` publisher for one camera.

        Called from ``_publish_images`` the first time the backend supplies
        a frame for ``name``, so the topic set on the graph is exactly the set
        of cameras this scene can actually render — never a superset drawn from
        the manifest (CLAUDE.md §1.4, explicit beats implicit).

        The matching ``camera_info`` publisher is created alongside so any
        manifest camera can serve a pinhole consumer (cuVSLAM rig build, nvblox
        mono-depth framing) — link-framed cameras get TF from
        ``robot_state_publisher``, optical-frame cameras from
        ``_publish_camera_optical_tfs``. Both are published per-frame
        (VOLATILE) so a late-joining subscriber never misses a latched-once
        message.
        """
        pub = self._image_pubs.get(name)
        if pub is not None:
            return pub
        from sensor_msgs.msg import CameraInfo
        from sensor_msgs.msg import Image as RosImage

        pub = self._node.create_publisher(RosImage, camera_topic(name), self._camera_qos)
        self._image_pubs[name] = pub
        self._camera_info_pubs[name] = self._node.create_publisher(
            CameraInfo, camera_topic(name, CameraTopicKind.CAMERA_INFO), self._camera_qos
        )
        self._node.get_logger().info(
            f"SimSensorBridge: advertising {camera_topic(name)} "
            f"(obs key '{self._image_obs_key.get(name, name)}')"
        )
        return pub

    def _publish_images(self) -> None:
        """Republish cached camera frames from the HAL as sensor_msgs/Image.

        Reads ``SimAttachedHAL.read_images`` (a dict of
        ``camera_name -> HWC uint8 NDArray``) and publishes each frame on
        ``/openral/cameras/<name>/image``.  The obs-key lookup (via
        ``_image_obs_key``) lets LIBERO-style scenes (keyed by VLA slot
        ``camera1`` / ``camera2``) coexist with robocasa real-name keys.

        Encoding handles mono8 / rgb8 / rgba8 arrays automatically. Frame
        data is copied bytewise — no compression hop.

        An OTel ``sensors.read_latest`` span (with JPEG thumbnail) is emitted
        at most once per second per camera so the dashboard Perception card
        updates without ballooning the OTLP payload.
        """
        reader = getattr(self._hal, "read_images", None)
        if reader is None or not self._image_obs_key:
            return
        from sensor_msgs.msg import Image as RosImage

        images = reader()  # dict[str, ndarray HWC uint8]
        if not isinstance(images, dict) or not images:
            return
        now = self._node.get_clock().now()
        image_times, sim_now_ns = self._frame_times()
        from openral_observability.producer import (
            encode_rgb_thumbnail,
            record_sensor_frame_attrs,
        )
        from opentelemetry import trace

        tracer = trace.get_tracer(__name__)
        now_ns = time.monotonic_ns()
        for name, obs_key in self._image_obs_key.items():
            arr = _frame_for_camera(images, obs_key, name)
            if arr is None:
                if name not in self._image_missing_warned:
                    self._image_missing_warned.add(name)
                    self._node.get_logger().warning(
                        f"SimSensorBridge: no frame for camera '{name}' "
                        f"(expected obs key '{obs_key}' or name '{name}'); "
                        f"available keys: {sorted(images.keys())}. "
                        f"{camera_topic(name)} stays unadvertised "
                        "until a frame arrives. Check the scene's --robot "
                        "override matches sensor layout, and whether this "
                        "camera is opt-in (robocasa's synthetic 'head' nav cam "
                        "needs a mobile base plus OPENRAL_ROBOCASA_HEAD_CAM=1, "
                        "which `openral deploy` sets only when a "
                        "capability-matched rSkill consumes it)."
                    )
                continue
            if arr.ndim != _IMAGE_DIM or arr.shape[2] not in (1, _RGB_CHANNELS, 4):
                continue
            pub = self._advertise_camera(name)
            # The time the frame shows, not the publish time (issue #361).
            frame_time_ns = _frame_for_camera(image_times, obs_key, name)
            stamp = self._frame_stamp(now, frame_time_ns, sim_now_ns)
            h, w, c = arr.shape
            msg = RosImage()
            msg.header.stamp = stamp
            # The frame its CameraInfo names (``image_frame_id``): a consumer that places
            # the pixels by the image header must find the same optical frame in TF.
            msg.header.frame_id = self._image_frames.get(name, name)
            msg.height = int(h)
            msg.width = int(w)
            msg.encoding = "mono8" if c == 1 else "rgb8" if c == _RGB_CHANNELS else "rgba8"
            msg.is_bigendian = 0
            msg.step = int(w * c)
            msg.data = bytes(arr.astype("uint8").tobytes())
            pub.publish(msg)
            info_pub = self._camera_info_pubs.get(name)
            if info_pub is not None:
                info = self._cached_rgb_camera_info(name, int(w), int(h), stamp)
                if info is not None:
                    info_pub.publish(info)
            # Emit a ``sensors.read_latest`` span at most once per second per
            # camera (dashboard polls at ~1 Hz; higher rate would balloon OTLP
            # payload with redundant thumbnails).
            last = self._last_thumb_ns.get(name, 0)
            if now_ns - last < _THUMB_INTERVAL_NS:
                continue
            self._last_thumb_ns[name] = now_ns
            # Display-only 180° flip for the dashboard thumbnail (the published
            # Image above stays raw for the policy/world_state path). Keeps this
            # emitter's thumbnail in the same orientation as world_state's.
            thumb_arr = (
                arr[::-1, ::-1] if (self._dashboard_flip_180 and c == _RGB_CHANNELS) else arr
            )
            thumb = encode_rgb_thumbnail(thumb_arr) if c == _RGB_CHANNELS else None
            with tracer.start_as_current_span("sensors.read_latest") as span:
                span.set_attribute("openral.sensors.source", name)
                record_sensor_frame_attrs(
                    span,
                    modality="rgb",
                    encoding=msg.encoding,
                    width=int(w),
                    height=int(h),
                    channels=int(c),
                    age_ms=0.0,
                    thumbnail_bytes=thumb,
                )

    def _frame_times(self) -> tuple[dict[str, int], int | None]:
        """The HAL's per-camera frame times and its sim now (``({}, None)`` without them)."""
        read_times = getattr(self._hal, "read_image_times", None)
        times = read_times() if callable(read_times) else {}
        read_now = getattr(self._hal, "sim_time_ns", None)
        sim_now_ns = read_now() if callable(read_now) else None
        return (times if isinstance(times, dict) else {}), sim_now_ns

    def _frame_stamp(self, now: Any, frame_time_ns: int | None, sim_now_ns: int | None) -> Any:
        """``frame_stamp_ns`` as a header stamp in ``now``'s clock.

        The node's clock is the sim clock when its ROS time is active (``use_sim_time``,
        ``/clock`` published by this HAL node from the same sim the frame times are on).
        """
        on_sim_clock = bool(getattr(self._node.get_clock(), "ros_time_is_active", False))
        ns = frame_stamp_ns(now.nanoseconds, frame_time_ns, sim_now_ns, on_sim_clock=on_sim_clock)
        return type(now)(nanoseconds=ns, clock_type=now.clock_type).to_msg()

    def _cached_rgb_camera_info(self, name: str, width: int, height: int, stamp: Any) -> Any:
        """``_rgb_camera_info`` built once per ``(name, width, height)``, re-stamped per frame."""
        key = (name, width, height)
        if key not in self._rgb_infos:
            self._rgb_infos[key] = self._rgb_camera_info(name, width, height, None)
        info = self._rgb_infos[key]
        if info is not None:
            info.header.stamp = stamp
        return info

    def _rgb_camera_info(self, name: str, width: int, height: int, stamp: Any) -> Any:
        """``CameraInfo`` for an RGB camera's ``width`` x ``height`` frame, or None.

        cuVSLAM builds its rig from these intrinsics, nvblox frames the mono depth against
        the camera's ``*_optical_frame``, and the object detector stamps frame + K on its
        detections for the world-state lift. MuJoCo: its cameras are square-pixel with a
        vertical ``fovy``, so ``fy = (h/2)/tan(fovy/2)``, ``fx = fy``, principal point at
        the image centre. A backend that reports the K it renders each camera with
        (``camera_intrinsics()``, Isaac) gets that K scaled per axis to the frame, with its
        lens (``distortion_model`` + ``D``) as rendered: a distorted camera's consumers
        rectify with it (``lens_rectify``) instead of falling back to a manifest pinhole.
        None for any other backend, a camera the backend reports no K for, or an
        unresolvable MJCF camera.

        Stamped in ``image_frame_id``, like the camera's Image: a camera sharing another
        sensor's mount (the AMR's ``top`` on ``head_zed``) is in that mount's optical
        frame, a body-convention mount in its ``<frame>_optical_frame``, which TF places.
        """
        import math

        spec = self._camera_info_specs.get(name)
        if spec is None:
            return None
        from openral_core.depth_extrinsic import image_frame_id

        from openral_hal.depth_cloud import camera_info_from_intrinsics, mjcf_camera_name

        frame = self._image_frames.get(name) or image_frame_id(spec, self._description.sensors)
        handle = getattr(self._hal, "mujoco_handles", lambda: None)()
        if handle is None:
            from openral_core import scale_intrinsics_to

            reported = getattr(self._hal, "camera_intrinsics", None)
            k = (reported() if reported is not None else {}).get(name)
            if k is None:
                return None
            k = scale_intrinsics_to(k, width, height)
            return camera_info_from_intrinsics(
                width=width,
                height=height,
                fx=k.fx,
                fy=k.fy,
                cx=k.cx,
                cy=k.cy,
                frame_id=frame,
                stamp=stamp,
                distortion_model=k.distortion_model,
                d=k.distortion_coeffs,
            )
        model, _ = handle

        import mujoco

        cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, mjcf_camera_name(spec))
        if cam_id < 0:
            return None
        fovy = float(model.cam_fovy[cam_id])
        fy = (height / 2.0) / math.tan(math.radians(fovy) / 2.0)
        return camera_info_from_intrinsics(
            width=width,
            height=height,
            fx=fy,
            fy=fy,
            cx=width / 2.0,
            cy=height / 2.0,
            frame_id=frame,
            stamp=stamp,
        )

    def _publish_camera_optical_tfs(self) -> None:
        """Broadcast ``base_frame -> <camera>_optical_frame`` for every RGB camera.

        Cross-frame object-lift: the world-state lifter projects the
        world voxel map (built from the robot's body-mounted depth sensor) into
        each detection camera using that camera's extrinsics. This publishes
        those extrinsics live from MuJoCo poses — generic over any robot and any
        camera name (the MJCF camera is resolved from each ``SensorSpec``'s
        ``metadata.mjcf_camera``). Only cameras that own a dedicated
        ``*_optical_frame`` are broadcast: a camera whose ``frame_id`` is a robot
        link (e.g. an eye-in-hand at ``panda_hand``) already has TF from
        ``robot_state_publisher`` and must not be clobbered. No-op for non-MuJoCo
        backends or cameras whose MJCF name doesn't resolve (warned once).
        """
        # Keyed off the *declared* set, not the advertised one: the optical
        # extrinsic is a property of the manifest + MJCF, so it stays available
        # from configure time rather than waiting on the first rendered frame.
        if self._tf_broadcaster is None or not self._camera_info_specs:
            return
        handle = getattr(self._hal, "mujoco_handles", lambda: None)()
        if handle is None:
            return
        model, data = handle
        self._resolve_depth_base_body(model)
        if self._base_frame_body is None:
            return

        # Publish the world root for a fixed-base sim arm (once).
        self._publish_world_base_tf(model, data)

        from geometry_msgs.msg import TransformStamped
        from openral_core.exceptions import ROSConfigError

        from openral_hal.depth_cloud import camera_optical_tf_to_base, mjcf_camera_name

        base_frame_id = getattr(self._description, "base_frame", "base_link")
        stamp = self._node.get_clock().now().to_msg()
        specs = {s.name: s for s in _optical_frame_rgb_cameras(self._description.sensors)}
        for name in self._camera_info_specs:
            spec = specs.get(name)
            if spec is None or name in self._camera_tf_disabled:
                continue
            if str(spec.frame_id) in self._static_optical_frames:
                continue  # latched under a manifest mount: a frame has one parent
            try:
                xyz, quat = camera_optical_tf_to_base(
                    model=model,
                    data=data,
                    camera_name=mjcf_camera_name(spec),
                    base_body_name=self._base_frame_body,
                )
            except ROSConfigError as exc:
                self._camera_tf_disabled.add(name)
                self._node.get_logger().warning(
                    f"camera optical TF {name!r} disabled: {exc}; "
                    "check the SensorSpec's mjcf_camera metadata."
                )
                continue
            tf = TransformStamped()
            tf.header.stamp = stamp
            tf.header.frame_id = base_frame_id
            tf.child_frame_id = spec.frame_id
            tf.transform.translation.x = xyz[0]
            tf.transform.translation.y = xyz[1]
            tf.transform.translation.z = xyz[2]
            tf.transform.rotation.x = quat[0]
            tf.transform.rotation.y = quat[1]
            tf.transform.rotation.z = quat[2]
            tf.transform.rotation.w = quat[3]
            self._tf_broadcaster.sendTransform(tf)

    def _publish_world_base_tf(self, model: object, data: object) -> None:
        """Publish a static ``world -> base_frame`` TF from the base body's sim pose.

        A robosuite-attached fixed-base arm (LIBERO franka, ur5e, ...) roots its
        TF tree at ``base_frame`` (panda_link0) with NO parent, yet the robot
        sits at a non-origin world pose (LIBERO mounts the franka at world
        ``[-0.66, 0, 0.912]``, varying by suite). The benchmark feeds the policy
        the WORLD-frame EE pose (robosuite ``robot0_eef_pos``); without this
        transform the ``libero_eef8d`` task-space state layout could only read
        the base-relative EE pose (off by the mount — the policy would see the
        EE ~0.9 m below where it trained). Publishing the base body's live
        MuJoCo world pose as ``world -> base_frame`` makes
        ``tf_lookup("world", "panda_hand_tcp")`` equal robosuite's eef.

        Static (the base is fixed) + latched, so the skill_runner's tf_lookup
        gets it even joining late. Skipped for MOBILE bases — they publish a
        live ``odom -> base`` and a second parent for ``base`` would corrupt the
        tree (detected via
        ``describes_mobile_base``, the same
        predicate the lifecycle node attaches the ``odom`` publisher on).
        """
        if self._world_base_published:
            return
        if describes_mobile_base(self._description):
            self._world_base_published = True  # mobile: odom owns base->world; nothing to do
            return
        if self._base_frame_body is None:
            return

        import mujoco  # reason: defer optional sim dep
        from geometry_msgs.msg import TransformStamped
        from tf2_ros import StaticTransformBroadcaster

        # The body ``base_frame`` denotes, not the chassis root — this TF *is*
        # the base frame's pose (ADR-0095). Identical on a fixed-base arm.
        bid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, self._base_frame_body))
        if bid < 0:
            return
        pos = data.xpos[bid]  # type: ignore[attr-defined]  # world position of the base body
        quat_wxyz = data.xquat[bid]  # type: ignore[attr-defined]  # MuJoCo quaternion is wxyz
        if self._static_tf_broadcaster is None:
            self._static_tf_broadcaster = StaticTransformBroadcaster(self._node)
        base_frame_id = getattr(self._description, "base_frame", "base_link")
        tf = TransformStamped()
        tf.header.stamp = self._node.get_clock().now().to_msg()
        tf.header.frame_id = "world"
        tf.child_frame_id = base_frame_id
        tf.transform.translation.x = float(pos[0])
        tf.transform.translation.y = float(pos[1])
        tf.transform.translation.z = float(pos[2])
        tf.transform.rotation.w = float(quat_wxyz[0])
        tf.transform.rotation.x = float(quat_wxyz[1])
        tf.transform.rotation.y = float(quat_wxyz[2])
        tf.transform.rotation.z = float(quat_wxyz[3])
        self._static_tf_broadcaster.sendTransform(tf)
        self._world_base_published = True
        self._node.get_logger().info(
            f"published static world->{base_frame_id} at "
            f"[{float(pos[0]):.3f}, {float(pos[1]):.3f}, {float(pos[2]):.3f}] "
            "(fixed-base sim world root)"
        )

    # -- Sim-only free-running idle stepper --
    def _setup_idle_stepper(self) -> None:
        """Create the sim-only idle-step timer, gated on a callable ``idle_step``.

        Gate (the PRIMARY safety gate): the HAL exposes a callable ``idle_step``,
        defined ONLY on the sim HAL shell (``SimAttachedHAL``). A real
        HAL never defines it, so the timer is never created against real
        hardware. This is the real guarantee, not "zero is harmless" (a zero
        vector is a HOLD in sim but "drive to 0 rad" — violent — on a real
        absolute-position arm).

        No MuJoCo-handle gate (dropped in a later revision): idle-stepping
        is valid for any wrapped SimRollout, so a non-MuJoCo backend (Isaac Sim
        sidecar, ManiSkill3) keeps its cameras live when idle too. ``idle_step``
        itself returns ``False`` for a non-sim HAL, and the
        catch-once-and-disable guard below contains any per-tick fault.

        The timer runs at ``camera_rate_hz`` so step-then-publish stays matched
        (the existing camera timer republishes the freshened ``_last_obs``); no
        separate rate param is introduced. The single-threaded rclpy executor
        ensures the idle callback and ``_on_safe_action`` never run
        concurrently, so ``should_idle_step``'s timestamp check is a
        sufficient hand-off (no lock).
        """
        if not callable(getattr(self._hal, "idle_step", None)):
            return
        # Drive the idle stepper on WALL time, never the
        # node's clock. Under ``use_sim_time`` (simulation clock authority) a node-clock
        # timer fires off ``/clock`` — but the idle step is what ADVANCES
        # ``/clock`` (it steps the sim), so a sim-time timer here deadlocks: no
        # step → no /clock → no fire. A SYSTEM_TIME clock breaks the cycle so the
        # sim keeps stepping and bootstraps /clock. Harmless on wall-clock runs
        # (SYSTEM_TIME == the node clock there).
        from rclpy.clock import Clock, ClockType

        self._idle_timer = self._node.create_timer(
            1.0 / max(self._camera_rate_hz, 1.0),
            self._idle_step_tick,
            clock=Clock(clock_type=ClockType.SYSTEM_TIME),
        )
        self._node.get_logger().info(
            f"SimSensorBridge: sim-only idle stepper @ {self._camera_rate_hz:.1f} Hz "
            f"(idle_hold={self._idle_hold_ns / 1e6:.0f} ms) — keeps cameras live when idle."
        )

    def _step_estop_hold(self) -> None:
        """One e-stop hold tick (ADR-0137); a failure freezes the robot until the latch clears.

        Contained like the idle stepper's errors, but recoverable: one warning, then no
        retry (no per-tick warning loop) until ``/openral/estop_cleared``, after which
        idle stepping resumes and a later latch tries the hold again.
        """
        step_estop_hold = getattr(self._hal, "step_estop_hold", None)
        if not callable(step_estop_hold) or self._estop_hold_failed:
            return
        try:
            stepped = bool(step_estop_hold())
        except Exception as exc:  # reason: contain a per-tick crash-loop; warn once, freeze
            self._estop_hold_failed = True
            self._node.get_logger().warning(
                f"SimSensorBridge: e-stop hold step failed: {exc}; this robot freezes until "
                "the e-stop is cleared"
            )
            return
        if stepped and self._on_step is not None:
            self._on_step()  # the proprio snapshot, so /joint_states follows the step

    def _idle_step_tick(self) -> None:
        """Advance the sim one HOLD tick when no recent real action has arrived.

        Yields to active skills via ``should_idle_step``, and holds while the node's
        e-stop latch is set (sim physics frozen until ``/openral/estop_cleared``); the
        camera-publish timer then republishes the freshened ``_last_obs`` (publish
        path unchanged).

        Containment: ``idle_step`` fires autonomously on this timer (with
        ``last_action_ns == 0`` an idle scene starts stepping immediately). If
        it raises — most likely an ``env.step`` action-dim mismatch on a native
        backend whose true width was not probed (the documented probe gap;
        ``so101_box`` wants 6-D but the fallback is 11-D) — we log ONE loud
        warning and cancel/disable this timer so it cannot crash-loop the graph
        every tick. We do NOT swallow silently: one warning, then stop.
        """
        # Already disabled (e.g. by a prior error) — a callback queued before
        # the cancel must be a no-op, never re-trigger the disabled path.
        if self._idle_timer is None:
            return
        # The node's /openral/estop latch freezes sim physics until /openral/estop_cleared:
        # the node drops every command while latched, and without this an idle tick kept
        # stepping physics — the twin tracking its last ctrl, the clock running on. The
        # HAL is not torn down (reads and cameras keep serving the frozen state); a real
        # HAL never gets this timer. Same latch read as ``MobileBaseBridge``.
        # The exception: one robot of a shared world (ADR-0137), which the other robots
        # keep stepping. Its HAL steps a hold instead (``SimAttachedHAL.step_estop_hold``:
        # every joint target kept, the base stopped), so its joint states stay current.
        if getattr(self._node, "_estopped", False):
            self._step_estop_hold()
            return
        # Out of the latch: a hold that failed during it may be tried at the next one.
        self._estop_hold_failed = False
        idle_step = getattr(self._hal, "idle_step", None)
        if not callable(idle_step):
            return
        last_action_ns = int(getattr(self._hal, "last_action_ns", 0))
        step_while_active = bool(getattr(self._hal, "_step_while_active", False))
        if not should_idle_step(
            time.monotonic_ns(),
            last_action_ns,
            self._idle_hold_ns,
            step_while_active=step_while_active,
        ):
            return
        try:
            # Hand the tick's WALL period to the HAL so it advances that much
            # SIM time. The idle timer is deliberately on SYSTEM_TIME (see
            # _start_idle_stepper), but every other timer on this node (camera
            # republisher, camera-TF, cinecam) runs on the node clock, which
            # under `use_sim_time` IS the sim clock this callback advances — a
            # single physics step per tick leaves sim time at ~2% of wall,
            # those timers fire ~50x slower than nominal, and the aggregator
            # latches every camera STALE. Bare MuJoCo arms also run this during
            # active skills: send_action() advances one physics tick, not one
            # wall-time slice.
            stepped = idle_step(wall_dt_s=1.0 / max(self._camera_rate_hz, 1.0))
        except Exception as exc:  # reason: contain a per-tick crash-loop; warn once + disable
            self._node.get_logger().warning(
                f"SimSensorBridge: idle stepper disabled after error: {exc}. "
                "Possibly an env action-dim mismatch (an explicit env_action_dim "
                "override that disagrees with the backend's step width; native "
                "backends now expose their own action_dim so the probe resolves it). "
                "Cameras will only refresh while a skill is actively stepping the env."
            )
            if self._idle_timer is not None:
                self._idle_timer.cancel()
                self._idle_timer = None
            return
        # The env advanced; refresh the proprio snapshot so the
        # control group's odom/joint_state publishers stay fresh while idle. Not after
        # a suppressed step: a HAL a refused reset disconnected has no state to read.
        if stepped and self._on_step is not None:
            self._on_step()

    # -- 2-D LiDAR / LaserScan --
    def _setup_scan(self) -> None:
        """Create the ``/scan`` publisher + timer, gated only on manifest lidar_2d.

        Gate: the manifest declares a ``lidar_2d`` sensor
        (``RobotDescription.lidar_sensor is not None``); franka/ur5e/so100 nodes
        without one never advertise a scan topic.

        The publisher is created whenever a lidar is declared, regardless of
        whether the HAL has live MuJoCo handles. ``_compute_scan_ranges``
        ray-casts against the scene when handles are bound (``SimAttachedHAL``)
        and emits a constant ``max_range`` no-hit fan otherwise (the in-process
        digital twin has no scene to ray-cast, so "no hit everywhere" is the
        honest reading slam_toolbox / Nav2 boot on). This makes the bridge the
        single owner of ``/scan`` — issue #191 Phase 3 removed the panda_mobile
        node's separate digital-twin no-hit publisher.
        """
        if self._description.lidar_sensor is None:
            return
        from rclpy.qos import QoSDurabilityPolicy, QoSProfile, QoSReliabilityPolicy
        from sensor_msgs.msg import LaserScan

        # `/scan` is BEST_EFFORT (sensor-class data per CLAUDE.md §2 ROS QoS
        # table). slam_toolbox and Nav2 both subscribe BEST_EFFORT by default.
        scan_qos = QoSProfile(
            reliability=QoSReliabilityPolicy.BEST_EFFORT,
            durability=QoSDurabilityPolicy.VOLATILE,
            depth=5,
        )
        self._scan_pub = self._node.create_publisher(LaserScan, "/scan", scan_qos)
        # A backend that returns its lidar fan with each observation (Isaac: no MuJoCo
        # handles, a `read_scan`) is published by the HAL's proprio publisher thread,
        # once per new observation and stamped with its sim time
        # (`publish_scan_from_frame`). On this executor thread, which env.step and
        # render hold, a 10 Hz timer reached 1.5-3.3 Hz, past Nav2's collision-monitor
        # source timeout. MuJoCo ray-casts MjData, so it stays on the executor thread.
        self._scan_from_snapshot = getattr(
            self._hal, "mujoco_handles", lambda: None
        )() is None and callable(getattr(self._hal, "read_scan", None))
        if not self._scan_from_snapshot:
            self._scan_timer = self._node.create_timer(
                1.0 / max(self._scan_rate_hz, 1.0), self._publish_scan
            )
        lidar = self._description.lidar_sensor
        log.info(
            "sim_sensor_bridge.scan_publishing",
            rate_hz=self._scan_rate_hz,
            source="observation" if self._scan_from_snapshot else "timer",
            frame=lidar.frame_id,
            beams=self._scan_n_beams,
            range_m=(self._scan_min_range_m, self._scan_max_range_m),
        )

    def _publish_scan(self) -> None:
        """Construct + publish a /scan message (live MJCF ray-cast or synthetic no-hit).

        Lifted from the retired panda_mobile node's ``_publish_scan`` /
        ``_compute_scan_ranges``. Uses the same
        ``openral_sim.backends.robocasa.synthesize_laser_scan_2d`` call
        and identical no-hit fallback so nav-stack behaviour is bit-identical
        to the panda_mobile node.
        """
        if self._scan_pub is None:
            return
        n_beams = int(self._scan_n_beams)
        max_range = float(self._scan_max_range_m)
        ranges = self._compute_scan_ranges(n_beams=n_beams, max_range_m=max_range)
        self._scan_pub.publish(self._scan_message(ranges, self._node.get_clock().now().to_msg()))

    def publish_scan_from_frame(self, frame: ProprioFrame) -> None:
        """Publish the scan a proprio frame carries, once per observation, at most at the rate.

        Called from the HAL's publisher thread (never touches the simulator; the range
        conversion happens here, not on the executor thread): each new frame with a
        ``scan`` is published, stamped like ``/odom`` and its TF (the node clock), when
        ``next_scan_due`` says its slot has come, in sim time (``time.monotonic_ns`` for a
        HAL with no sim clock). A frame already seen is never re-published. A frame
        without a scan publishes nothing (no beams are made up) and warns, throttled; a
        fan whose beam count differs from ``scan_n_beams`` is published as the sensor
        gave it, its ``angle_increment`` from its own count, and warns, throttled.
        """
        if self._scan_pub is None or not self._scan_from_snapshot:
            return
        if frame is self._scan_last_frame:
            return
        self._scan_last_frame = frame
        if frame.scan is None:
            self._warn_scan(
                "sim_sensor_bridge.scan_missing",
                detail="the manifest declares a lidar_2d but the backend's observation "
                "carries no scan; /scan is not published",
            )
            return
        now_ns = frame.sim_time_ns if frame.sim_time_ns is not None else time.monotonic_ns()
        next_due = next_scan_due(self._scan_next_due_ns, now_ns, float(self._scan_rate_hz))
        if next_due is None:
            return
        self._scan_next_due_ns = next_due
        ranges: list[float] = frame.scan.tolist()
        if len(ranges) != int(self._scan_n_beams):
            self._warn_scan(
                "sim_sensor_bridge.scan_beam_count_mismatch",
                configured_beams=int(self._scan_n_beams),
                sensor_beams=len(ranges),
                detail="published with the sensor's own beam count and angle_increment",
            )
        # Stamped like /odom and odom->base TF (the node clock), not with the frame's sim
        # time: that can run one step ahead of the last /clock, and a consumer that
        # transforms the scan at its stamp (Nav2's collision monitor) would then need TF
        # from the future and drop the source (Spark, 2026-11-15).
        self._scan_pub.publish(self._scan_message(ranges, self._node.get_clock().now().to_msg()))

    def _warn_scan(self, event: str, **fields: object) -> None:
        """Log a ``/scan`` problem at most once per ``_SCAN_WARN_PERIOD_NS`` per ``event``."""
        now = time.monotonic_ns()
        last = self._scan_warned_ns.get(event)
        if last is not None and now - last < _SCAN_WARN_PERIOD_NS:
            return
        self._scan_warned_ns[event] = now
        log.warning(event, **fields)

    def _scan_message(self, ranges: list[float], stamp: Time) -> LaserScan:
        """A ``LaserScan`` of ``ranges`` (the bridge's -π..π fan) stamped ``stamp``.

        ``angle_increment`` follows ``len(ranges)``, the beams actually cast.
        """
        from sensor_msgs.msg import LaserScan

        n_beams = len(ranges)
        max_range = float(self._scan_max_range_m)
        min_range = float(self._scan_min_range_m)
        scan_rate = float(self._scan_rate_hz)
        lidar = self._description.lidar_sensor
        frame_id = lidar.frame_id if lidar is not None else "base_link"

        msg = LaserScan()
        msg.header.stamp = stamp
        msg.header.frame_id = frame_id
        msg.angle_min = float(-math.pi)
        msg.angle_max = float(math.pi)
        msg.angle_increment = float(2.0 * math.pi / max(n_beams, 1))
        msg.scan_time = float(1.0 / max(scan_rate, 1.0))
        msg.time_increment = 0.0
        msg.range_min = min_range
        msg.range_max = max_range
        msg.ranges = scan_ranges_on_wire(ranges, max_range_m=max_range)
        msg.intensities = []
        return msg

    def _compute_scan_ranges(self, *, n_beams: int, max_range_m: float) -> list[float]:
        """Return scan ranges — live MJCF ray-cast if handles are bound, else no-hit fan.

        Mirrors the retired panda_mobile node's ``_compute_scan_ranges``
        exactly: tries ``hal.mujoco_handles()``, falls back to a
        ``max_range_m``-clamped no-hit list so slam_toolbox / Nav2 treat every
        beam as "nothing in front of me" rather than NaN-poisoning their grids.
        """
        handle = getattr(self._hal, "mujoco_handles", lambda: None)()
        if handle is None:
            # The bare digital twin: no scene to ray-cast. (A backend that returns its
            # fan with the observation is published by `publish_scan_from_frame`.)
            return constant_scan_no_hit_ranges(n_beams=n_beams, max_range_m=max_range_m)
        model, data = handle
        from openral_core import (  # reason: scoped to scan synthesis
            extract_base_sim_joint_names,
        )
        from openral_sim.backends.robocasa import (  # reason: optional dep
            synthesize_laser_scan_2d,
        )

        # Pull MJCF joint names from the HAL's description so the
        # sim-side helper doesn't depend on hardcoded robosuite /
        # robocasa naming conventions.
        base_names: tuple[str, str, str] | None = None
        description = getattr(self._hal, "description", None)
        if description is not None:
            base_names = extract_base_sim_joint_names(description)

        kwargs: dict[str, object] = {}
        height = self._scan_world_height_m()
        if height is not None:
            kwargs["laser_height_m"] = height
        # Cast from the lidar's own mount body when the twin has it, so origin,
        # height and heading are the lidar frame's (a mount turned by yaw pi, or
        # 0.33 m ahead of the base, is then what the scan's frame_id says).
        lidar = self._description.lidar_sensor
        if lidar is not None and lidar.parent_frame:
            kwargs["origin_body_name"] = lidar.parent_frame
            kwargs["mount_xyz_rpy"] = lidar.static_transform_xyz_rpy

        ranges = synthesize_laser_scan_2d(
            model=model,
            data=data,
            base_joint_names=base_names,
            n_beams=n_beams,
            max_range_m=max_range_m,
            **kwargs,  # type: ignore[arg-type]  # reason: optional world-z override
        )
        return [float(r) for r in ranges]

    def _scan_world_height_m(self) -> float | None:
        """World z to cast the fan at, derived from the manifest's mount pose.

        ``synthesize_laser_scan_2d`` takes a **world** z, and hardcoding it is
        what let the ray and the frame drift apart: the fan was cast 0.30 m
        above the floor while the scan was published in ``base_link``, the
        robot0_base_pos platform frame at 0.700 m, so Nav2 placed every return
        0.40 m too high.

        Both now come from one number. The manifest declares the lidar's mount
        in ``static_transform_xyz_rpy`` (published as the ``base_link ->
        base_scan`` static TF by ``deploy_e2e.launch.py``), and this adds it to the
        base frame's own world z, so the cast follows the robot instead of
        sitting at a fixed world height — which also means a base that changes
        height (a ramp, a lift column) no longer casts through the floor.

        Returns ``None`` when the manifest declares no mount or the HAL cannot
        report a 6-DoF base pose, leaving ``synthesize_laser_scan_2d`` on its
        own default rather than guessing.
        """
        lidar = self._description.lidar_sensor
        if lidar is None or lidar.static_transform_xyz_rpy is None:
            return None
        mount_z = float(lidar.static_transform_xyz_rpy[2])
        pose = getattr(self._hal, "base_pose_6dof", None)
        if not callable(pose):
            return None
        resolved = pose()
        if resolved is None:
            return None
        (_, _, base_z), _ = resolved
        return float(base_z) + mount_z

    # -- Depth PointCloud2 --
    def _setup_attachment_state(self) -> None:
        """Publish attachment snapshots; stage revisions when the sim HAL supports them.

        Every sim HAL gets the publisher and its 5 Hz heartbeat. The deploy
        launch enables the kernel's attached-payload check for every sim robot
        with collision capsules, and that check is fail-closed on a payload it
        cannot verify — including one it has *never heard about*: a world state
        whose ``attachment_stamp_ns`` is still 0 is treated as unverifiable and
        every JOINT chunk is dropped as ``attached_overflow``. A HAL without the
        attachment API (``update_attached_objects`` / ``read_attached_objects``;
        every sim HAL has it since #683) has no attach mechanics at all, so
        "nothing attached, fresh" is the exact truth for it, and saying so is
        what lets the kernel certify its motion. Seen on the OpenArm twin,
        lab Orin, 2026-09-22: zero publishers on ``/openral/attachment_state`` and
        not one joint chunk ever reached the arm. Only the staging path — the
        subscriptions and the MuJoCo evidence tracker that drive real
        attach/release transitions — needs the API.

        When the tracker cannot be armed for a twin that drives a gripper
        (``twin_drives_gripper``: the tracker refuses the robot, or names links
        the kernel's model lacks), the publisher and heartbeat are withdrawn:
        the twin could carry a payload nobody measures, so the kernel's attached
        check must fail closed rather than read "nothing carried" (#752). A twin
        with no gripper keeps the heartbeat.

        ``attachment_heartbeat=False`` opens no publisher, no timer and no
        evidence tracker, whatever the HAL; the staging subscriptions stay, so a
        HAL with the attachment API still masks what the other authority attaches
        and still holds the attachment barrier for it. The HAL node sets it
        (``lifecycle.sim_attachment_heartbeat``) when its vision attachment leg is
        on — that leg publishes revisions on the same latched topic, and a
        revision-0 heartbeat beside it would move the aggregator's revision
        backwards on every timer tick — and under
        ``hal_mode:=real``, where "nothing attached" is a claim no evidence
        backs.
        """
        if not self._attachment_heartbeat:
            # Another authority owns the topic — even for a HAL with the attachment
            # API (``SimAttachedHAL``), whose MuJoCo evidence tracker would otherwise
            # still publish beside the vision leg: two writers on one latched topic,
            # the leg's set and declarations alternating with this bridge's empty
            # revision-0 snapshot (Isaac deploy sim, 2026-10-04).
            self._node.get_logger().info(
                "attachment heartbeat off: another attachment authority publishes "
                "/openral/attachment_state"
            )
        from openral_msgs.msg import AttachmentState
        from rclpy.qos import (
            QoSDurabilityPolicy,
            QoSProfile,
            QoSReliabilityPolicy,
        )

        qos = QoSProfile(
            reliability=QoSReliabilityPolicy.RELIABLE,
            durability=QoSDurabilityPolicy.TRANSIENT_LOCAL,
            depth=1,
        )
        if self._attachment_heartbeat:
            self._attachment_pub = self._node.create_publisher(
                AttachmentState,
                "/openral/attachment_state",
                qos,
            )
            self._attachment_timer = self._node.create_timer(
                0.2,
                self._publish_attachment_state,
            )
            self._withdraw_if_unmeasured()
        update = getattr(self._hal, "update_attached_objects", None)
        read = getattr(self._hal, "read_attached_objects", None)
        if not callable(update) or not callable(read):
            # Nothing here can measure a declared target, so place/grasp
            # declarations are not subscribed and never relayed: the envelope
            # carries none and the kernel exempts nothing.
            self._node.get_logger().info(
                "place/grasp declarations not measured: HAL has no attachment API"
            )
            return
        self._attachment_sub = self._node.create_subscription(
            AttachmentState,
            "/openral/attachment_state",
            self._on_attachment_state,
            qos,
        )
        from std_msgs.msg import UInt64

        self._attachment_ack_sub = self._node.create_subscription(
            UInt64,
            "/openral/attachment_state_applied",
            self._on_attachment_state_applied,
            qos,
        )
        from openral_msgs.msg import OccupancyVoxels

        voxel_qos = QoSProfile(
            reliability=QoSReliabilityPolicy.RELIABLE,
            durability=QoSDurabilityPolicy.VOLATILE,
            depth=1,
        )
        self._attachment_voxel_sub = self._node.create_subscription(
            OccupancyVoxels,
            "/openral/world_voxels",
            self._on_attachment_world_voxels,
            voxel_qos,
        )
        handles = getattr(self._hal, "mujoco_handles", lambda: None)()
        if (
            handles is not None
            and self._attachment_heartbeat
            and not self._attachment_kernel_checked
        ):
            self._node.get_logger().warning(
                "automatic sim attachment evidence disabled: the safety kernel does not check "
                "attached payloads on this robot (no collision model), so nothing would "
                "acknowledge an attachment"
            )
        elif handles is not None and self._attachment_heartbeat:
            from openral_core.exceptions import ROSConfigError

            from openral_hal._sim_attachment_evidence import (
                SimAttachmentEvidenceTracker,
                twin_drives_gripper,
            )

            model, _data = handles
            try:
                tracker = SimAttachmentEvidenceTracker(model, self._description, stable_ticks=1)
                unknown = self._bind_attachment_tracker(tracker)
                if unknown:
                    # The robot can grasp, but every set naming these links would be rejected.
                    self._withdraw_attachment_stream(
                        "automatic sim attachment evidence refused: attach/touch links "
                        f"{unknown} are not in the safety kernel's collision model"
                    )
                    return
                self._attachment_tracker = tracker
                add_observer = getattr(self._hal, "add_post_step_observer", None)
                if callable(add_observer):
                    add_observer(self._observe_attachment_evidence)
                    self._node.get_logger().info(
                        "automatic sim attachment evidence armed at the post-step boundary"
                    )
                    self._setup_place_declaration()
                    self._setup_grasp_declaration()
                else:
                    # Never fed, the tracker would leave the heartbeat certifying "nothing
                    # carried" while the twin's gripper can hold a payload.
                    self._attachment_tracker = None
                    self._withdraw_attachment_stream(
                        "automatic sim attachment evidence has no post-step observer"
                    )
            except ROSConfigError as exc:
                if not twin_drives_gripper(self._description):
                    # No gripper in the twin: an empty set is the truth, keep heartbeating it.
                    self._node.get_logger().warning(
                        f"automatic sim attachment evidence disabled: {exc}"
                    )
                    return
                # The twin can close a gripper on a payload but nothing measures it.
                self._withdraw_attachment_stream(
                    f"automatic sim attachment evidence refused: {exc}"
                )

    def _withdraw_if_unmeasured(self) -> None:
        """Withdraw the heartbeat when the kernel checks payloads nothing here can measure.

        The launch turns the kernel's attached check on for a MuJoCo scene (this HAL's
        contact tracker measures grasps there) and off for an Isaac / SAPIEN one with no
        tracking or vision leg. A scene whose declared backend says MuJoCo but whose HAL
        has no MuJoCo handles (ManiSkill scenes historically declare ``mujoco``) would
        otherwise heartbeat "nothing carried" to a kernel that trusts it (#754 review).
        """
        if (
            self._attachment_kernel_checked
            and getattr(self._hal, "mujoco_handles", lambda: None)() is None
        ):
            from openral_hal._sim_attachment_evidence import twin_drives_gripper

            if twin_drives_gripper(self._description):
                self._withdraw_attachment_stream(
                    "the safety kernel checks attached payloads but this sim HAL has no "
                    "MuJoCo contacts to measure grasps"
                )

    def _bind_attachment_tracker(self, tracker: Any) -> list[str]:
        """Name ``tracker``'s hands as the kernel's collision model does; the links it can't.

        ``bind_kernel_links`` first (manifest links, or this model's own bodies). A scene
        model whose bodies neither the manifest nor the kernel names (LIBERO's robosuite
        Panda, ``robot0_right_hand``, beside a kernel lowered from the menagerie twin's
        ``hand``) then takes the names of the same robot's tracker on that twin MJCF
        (``description.assets.mjcf``), when the twin binds and every attach frame agrees
        (``SimAttachmentEvidenceTracker.adopt_kernel_names``).
        """
        names = self._attachment_kernel_link_names
        if names is None:
            return []
        unknown: list[str] = tracker.bind_kernel_links(names)
        if not unknown:
            return []
        twin = self._attachment_twin_tracker or self._kernel_twin_tracker(names)
        if twin is not None and tracker.adopt_kernel_names(twin):
            self._attachment_twin_tracker = twin
            self._node.get_logger().info(
                f"sim attachment evidence names this scene's hands as the kernel's twin: "
                f"{list(tracker.attach_links)}"
            )
            return []
        return unknown

    def _kernel_twin_tracker(self, names: tuple[str, ...]) -> Any:
        """A tracker on the manifest's twin MJCF bound to ``names``, or ``None`` (logged)."""
        mjcf = self._description.assets.mjcf
        if not mjcf:
            return None
        import mujoco
        from openral_core.assets import AssetFetchError, AssetRefError, resolve_asset
        from openral_core.exceptions import ROSConfigError

        from openral_hal._sim_attachment_evidence import SimAttachmentEvidenceTracker

        try:
            path = resolve_asset(mjcf, "mjcf")
            if path is None:
                return None
            model = mujoco.MjModel.from_xml_path(str(path))
            twin = SimAttachmentEvidenceTracker(model, self._description, stable_ticks=1)
        except (AssetFetchError, AssetRefError, ROSConfigError, ValueError) as exc:
            self._node.get_logger().warning(f"sim attachment evidence: no kernel twin: {exc}")
            return None
        return None if twin.bind_kernel_links(names) else twin

    def _withdraw_attachment_stream(self, reason: str) -> None:
        """Stop the attachment heartbeat so the kernel's attached check fails closed.

        A fresh empty set would tell the kernel "nothing carried" while the twin may hold
        a payload nobody measures; with the stream gone the attachment state goes stale
        and the kernel refuses motion until the cause is fixed (#752).
        """
        if self._attachment_timer is not None:
            self._node.destroy_timer(self._attachment_timer)
            self._attachment_timer = None
        if self._attachment_pub is not None:
            # Destroyed, not just dropped: rclpy keeps a node's publishers alive, and a
            # silent one would still be advertised as an authority on the topic.
            self._node.destroy_publisher(self._attachment_pub)
            self._attachment_pub = None
        self._node.get_logger().error(
            f"{reason}; /openral/attachment_state withdrawn, so the kernel fails closed"
        )

    def _setup_place_declaration(self) -> None:
        """Subscribe dispatch's place-phase declarations (ADR-0097).

        This is the dispatch → HAL half of the declaration's path; the World
        State half is the attestation it licenses, which rides the existing
        `/openral/attachment_state` snapshot. TRANSIENT_LOCAL so a producer
        armed after the dispatcher sees the goal's declaration rather than
        missing it, and depth 1 because only the newest declaration is ever in
        force.
        """
        from openral_msgs.msg import PlaceDeclaration as PlaceDeclarationMsg
        from rclpy.qos import (
            QoSDurabilityPolicy,
            QoSProfile,
            QoSReliabilityPolicy,
        )

        self._place_declaration_sub = self._node.create_subscription(
            PlaceDeclarationMsg,
            "/openral/place_declaration",
            self._on_place_declaration,
            QoSProfile(
                reliability=QoSReliabilityPolicy.RELIABLE,
                durability=QoSDurabilityPolicy.TRANSIENT_LOCAL,
                depth=1,
            ),
        )

    def _on_place_declaration(self, msg: object) -> None:
        """Hand one declaration to the attestation producer, or refuse it.

        Refusal is the fail-closed direction and it is logged, never silent: a
        declaration naming a target that does not exist in this scene must not
        be treated as "no declaration happened", because an operator who
        mistyped a target is owed the error (HZ-0097-2's attributability).
        """
        if self._attachment_tracker is None:
            return
        from openral_core import PlaceDeclaration
        from openral_core.exceptions import ROSConfigError

        try:
            declaration = PlaceDeclaration.from_idl(msg)
        except (ValueError, TypeError) as exc:
            self._node.get_logger().error(f"place declaration rejected: {exc}")
            return
        try:
            self._attachment_tracker.set_place_declaration(
                declaration if declaration.active else None
            )
        except ROSConfigError as exc:
            self._node.get_logger().error(str(exc))
            return
        if declaration.active:
            self._node.get_logger().info(
                f"place declaration armed target={declaration.target_id} "
                f"object={declaration.object_id or '<carried>'} "
                f"rskill={declaration.rskill_id or '<unset>'} "
                f"trace={declaration.trace_id or '<unset>'} "
                f"timeout_s={declaration.timeout_s:.1f}"
            )
        else:
            self._node.get_logger().info(
                f"place declaration retracted target={declaration.target_id}"
            )

    def _setup_grasp_declaration(self) -> None:
        """Subscribe dispatch's grasp-phase declarations (real pick-and-place design §2.1).

        The grasp mirror of :meth:`_setup_place_declaration`, same QoS for the
        same reasons. Like the place one it exists only where the attachment
        evidence tracker does: a twin without the attachment API measures
        nothing, so it relays nothing and the kernel exempts nothing.
        """
        from openral_msgs.msg import GraspDeclaration as GraspDeclarationMsg
        from rclpy.qos import (
            QoSDurabilityPolicy,
            QoSProfile,
            QoSReliabilityPolicy,
        )

        self._grasp_declaration_sub = self._node.create_subscription(
            GraspDeclarationMsg,
            "/openral/grasp_declaration",
            self._on_grasp_declaration,
            QoSProfile(
                reliability=QoSReliabilityPolicy.RELIABLE,
                durability=QoSDurabilityPolicy.TRANSIENT_LOCAL,
                depth=1,
            ),
        )

    def _on_grasp_declaration(self, msg: object) -> None:
        """Hand one grasp declaration to the region producer, or refuse it (logged)."""
        if self._attachment_tracker is None:
            return
        from openral_core import GraspDeclaration
        from openral_core.exceptions import ROSConfigError

        try:
            declaration = GraspDeclaration.from_idl(msg)
        except (ValueError, TypeError) as exc:
            self._node.get_logger().error(f"grasp declaration rejected: {exc}")
            return
        try:
            self._attachment_tracker.set_grasp_declaration(
                declaration if declaration.active else None
            )
        except ROSConfigError as exc:
            self._node.get_logger().error(str(exc))
            return
        if declaration.active:
            self._node.get_logger().info(
                f"grasp declaration armed target={declaration.target_id} "
                f"links={','.join(declaration.contact_links)} "
                f"rskill={declaration.rskill_id or '<unset>'} "
                f"trace={declaration.trace_id or '<unset>'} "
                f"timeout_s={declaration.timeout_s:.1f}"
            )
        else:
            self._node.get_logger().info(
                f"grasp declaration retracted target={declaration.target_id}"
            )

    def _on_attachment_state(self, msg: object) -> None:
        """Apply one complete attachment snapshot to the sim perception mask."""
        from openral_core import AttachedCollisionObject
        from openral_core.exceptions import ROSConfigError

        update = getattr(self._hal, "update_attached_objects", None)
        read = getattr(self._hal, "read_attached_objects", None)
        if not callable(update) or not callable(read):
            return
        try:
            objects = [
                AttachedCollisionObject.from_idl(item)
                for item in msg.objects  # type: ignore[attr-defined]
            ]
            revision = int(msg.revision)  # type: ignore[attr-defined]
            if revision < self._attachment_revision:
                raise ValueError(
                    f"attachment revision moved backwards: {revision} < {self._attachment_revision}"
                )
            if revision == self._attachment_revision and objects == self._attachment_desired:
                return
            self._stage_attachment_objects(objects, revision=revision, update=update, read=read)
        except (ROSConfigError, ValueError, TypeError) as exc:
            self._node.get_logger().error(f"attachment state rejected by sim HAL: {exc}")

    def _stage_attachment_objects(
        self,
        objects: list[Any],
        *,
        revision: int,
        update: Any,
        read: Any,
    ) -> None:
        """Stage one atomic revision with conservative detach/attach ordering."""
        current = {obj.object_id: obj for obj in read()}
        desired_ids = {obj.object_id for obj in objects}
        # Detach ordering is conservative: unmask removed objects first while
        # the kernel still carries their old payload geometry.
        update([obj for object_id, obj in current.items() if object_id in desired_ids])
        self._attachment_desired = objects
        self._attachment_pending = objects
        self._attachment_revision = revision

    def _on_attachment_state_applied(self, msg: object) -> None:
        """Mask newly attached bodies only after the kernel accepts the revision.

        The barrier this releases exists for exactly one reason: a body that
        has just entered the perception mask is still baked into the world map,
        so motion must wait until a transparent depth frame (and the voxel
        raster behind it) has cleared it. Its trigger is therefore *new masked
        geometry*, and the mask is resolved from each object's
        ``evidence_ref`` (``SimAttachedHAL.update_attached_objects`` expands
        that body and its subtree into ``read_attached_body_ids``) — so
        comparing ``(object_id, evidence_ref)`` against the currently masked
        set decides it exactly, not approximately.

        The previous membership test was ``object_id`` *addition* only, which
        deadlocked the ADR-0097 place witness: attesting support contact
        re-publishes the SAME payload under a bumped revision, so nothing was
        "added", nothing released the barrier, and a tick the lifecycle node
        had deferred on ``attachment_action_ack_ready()`` was never
        acknowledged — the goal aborted 8 s later on a place that had in fact
        succeeded. A partial detach (2 payloads → 1) had the same shape.

        A revision that masks nothing new — an attestation-only re-publish, a
        partial detach — changes no perception geometry, so there is nothing to
        settle and the barrier releases immediately. The release is still
        guarded by ``attachment_action_ack_ready`` so an earlier revision's
        outstanding depth/voxel frames are never skipped.
        """
        revision = int(msg.data)  # type: ignore[attr-defined]
        if revision != self._attachment_revision or self._attachment_pending is None:
            return
        update = getattr(self._hal, "update_attached_objects", None)
        if not callable(update):
            return
        from openral_core.exceptions import ROSConfigError

        try:
            masked = {
                (obj.object_id, obj.evidence_ref)
                for obj in getattr(self._hal, "read_attached_objects", lambda: [])()
            }
            masks_new_geometry = any(
                (obj.object_id, obj.evidence_ref) not in masked for obj in self._attachment_pending
            )
            update(self._attachment_pending)
            self._attachment_applied_revision = revision
            self._attachment_pending = None
            if masks_new_geometry:
                self._attachment_barrier_revision = revision
                self._barrier_t0 = (time.monotonic(), int(self._node.get_clock().now().nanoseconds))
                self._freeze_preattach_occupancy(revision)
                self._attachment_depth_frames_remaining = 1 if self._depth_pubs else 0
                self._attachment_expect_voxel_update = (
                    self._node.count_publishers("/openral/world_voxels") > 0
                )
                self._node.get_logger().info(
                    "attachment perception barrier waiting for "
                    f"{self._attachment_depth_frames_remaining} transparent depth frames"
                )
                if self._attachment_depth_frames_remaining == 0:
                    self._notify_attachment_perception_ready()
                else:
                    # The barrier holds the runner, so the sim does not step and its
                    # clock (which paces the depth timer) stands still: a backend that
                    # renders on demand renders the frame now and it is published now,
                    # or none goes out until the idle stepper's hold (2 s) runs out.
                    refresh = getattr(self._hal, "refresh_frames", None)
                    if callable(refresh) and refresh():
                        self._publish_depth_clouds()
            elif self.attachment_action_ack_ready():
                self._node.get_logger().info(
                    f"attachment revision {revision} masks no new geometry; "
                    "releasing the attachment perception barrier"
                )
                self._notify_attachment_perception_ready()
        except ROSConfigError as exc:
            self._node.get_logger().error(
                f"kernel accepted attachment revision {revision}, but sim mask update failed: {exc}"
            )

    def _publish_attachment_state(self) -> None:
        """Heartbeat the authoritative sim attachment set for kernel freshness."""
        if self._attachment_pub is None:
            return
        self._publish_attachment_message()

    def _observe_attachment_evidence(self) -> None:
        """Stage and publish exact MuJoCo attach/release transitions post-step."""
        if self._attachment_tracker is None or self._attachment_pending is not None:
            return
        handles = getattr(self._hal, "mujoco_handles", lambda: None)()
        update = getattr(self._hal, "update_attached_objects", None)
        read = getattr(self._hal, "read_attached_objects", None)
        if handles is None or not callable(update) or not callable(read):
            return
        _model, data = handles
        transition = self._attachment_tracker.update(
            data,
            stamp_ns=int(self._node.get_clock().now().nanoseconds),
        )
        if transition is None:
            return
        self._stage_attachment_objects(
            transition,
            revision=self._attachment_revision + 1,
            update=update,
            read=read,
        )
        object_ids = [obj.object_id for obj in transition]
        self._node.get_logger().info(
            f"automatic sim attachment revision {self._attachment_revision}: {object_ids}"
        )
        self._publish_attachment_message()

    def reset_attachments(self) -> None:
        """Forget the previous episode's attachments after the HAL's ``reset_episode``.

        The reset put every object back at its spawn pose, so nothing is held: the
        MuJoCo evidence tracker restarts from no contact, and when this bridge owns
        ``/openral/attachment_state`` it publishes an empty revision, staged as any
        detach is (it masks nothing new, so no barrier is held). Under another
        authority (the vision leg) that authority is reset by the caller. A depth cast
        still in flight shows the previous episode, so it is dropped unpublished.
        """
        self._depth_cast_epoch += 1
        handles = getattr(self._hal, "mujoco_handles", lambda: None)()
        if self._attachment_tracker is not None and handles is not None:
            from openral_hal._sim_attachment_evidence import SimAttachmentEvidenceTracker

            fresh = SimAttachmentEvidenceTracker(handles[0], self._description, stable_ticks=1)
            # Named as setup named the one it replaces: on a model the kernel lowered from the
            # MJCF (the WidowX's `wx250s/*`), the constructor's manifest names are ones the
            # kernel rejects, and its never-acknowledged revision would stall the bridge.
            unknown = self._bind_attachment_tracker(fresh)
            if unknown:  # same model and names as setup, which armed: not expected
                self._withdraw_attachment_stream(
                    f"sim attachment evidence disarmed at reset: links {unknown} are not in "
                    "the safety kernel's collision model"
                )
            self._attachment_tracker = None if unknown else fresh
        update = getattr(self._hal, "update_attached_objects", None)
        read = getattr(self._hal, "read_attached_objects", None)
        if self._attachment_pub is None or not callable(update) or not callable(read):
            return
        if self._attachment_desired:
            self._stage_attachment_objects(
                [], revision=self._attachment_revision + 1, update=update, read=read
            )
        self._publish_attachment_message()

    def _publish_attachment_message(self) -> None:
        """Publish the current authoritative attachment snapshot."""
        if self._attachment_pub is None:
            return
        from openral_msgs.msg import (
            AttachedCollisionObject,
            AttachedCollisionPrimitive,
            AttachmentState,
        )

        msg = AttachmentState()
        msg.header.stamp = self._node.get_clock().now().to_msg()
        msg.revision = self._attachment_revision
        for obj in self._attachment_desired:
            item = AttachedCollisionObject()
            obj.fill_idl(item, primitive_factory=AttachedCollisionPrimitive)
            msg.objects.append(item)
        self._fill_place_declaration(msg)
        self._fill_grasp_declaration(msg)
        self._attachment_pub.publish(msg)

    def _fill_place_declaration(self, msg: Any) -> None:
        """Attach the live place declaration, region and all (ADR-0097).

        Refreshed on every publication rather than snapshotted with the object
        records, because the region is expressed in the robot **base** frame —
        the frame the occupancy grid the allowance applies to lives in — and that
        frame moves under a driving base while the object records do not. Its
        accuracy is therefore bounded by this publication period; a sim place
        phase parks the base, and the kernel additionally refuses a region whose
        frame does not match the grid's.

        It rides the envelope rather than each ``AttachedCollisionObject`` for a
        second reason: this node subscribes its own topic to stage revisions, and
        that staging compares the decoded object list against the desired one. A
        per-object field refreshed every publication would make that comparison
        churn a revision on every heartbeat.
        """
        msg.place_declaration_valid = False
        if self._attachment_tracker is None:
            return
        handles = getattr(self._hal, "mujoco_handles", lambda: None)()
        if handles is None:
            return
        _model, data = handles
        declaration = self._attachment_tracker.place_declaration(
            data,
            stamp_ns=int(self._node.get_clock().now().nanoseconds),
        )
        if declaration is None:
            return
        from openral_msgs.msg import (  # reason: ROS import at call time
            AttachedCollisionPrimitive,
        )

        msg.place_declaration_valid = True
        # The factory encodes the declared target's own geometry (ADR-0098) when
        # the tracker measured any; a region with none never calls it.
        declaration.fill_idl(
            msg.place_declaration,
            primitive_factory=AttachedCollisionPrimitive,
        )

    def _fill_grasp_declaration(self, msg: Any) -> None:
        """Attach the live grasp declaration with its measured region.

        Refreshed on every publication on the envelope, for the reasons
        :meth:`_fill_place_declaration` gives: the region is posed in the moving
        base frame, and an envelope field cannot churn the staged revision.
        """
        msg.grasp_declaration_valid = False
        if self._attachment_tracker is None:
            return
        handles = getattr(self._hal, "mujoco_handles", lambda: None)()
        if handles is None:
            return
        _model, data = handles
        # The region's lower face sits one cell above the support (the real
        # producer's rule), so it needs the lattice's cell edge: no grid yet means
        # the tracker publishes the declaration region-less (exempts nothing).
        resolution = None if self._last_voxel_grid is None else self._last_voxel_grid["resolution"]
        if isinstance(resolution, float):
            self._attachment_tracker.set_voxel_resolution(resolution)
        declaration = self._attachment_tracker.grasp_declaration(
            data,
            stamp_ns=int(self._node.get_clock().now().nanoseconds),
        )
        if declaration is None:
            return
        msg.grasp_declaration_valid = True
        from openral_msgs.msg import ObjectQuery  # reason: ROS import at call time

        declaration.fill_idl(msg.grasp_declaration, query_factory=ObjectQuery)

    def _setup_depth(self) -> None:
        """Create a PointCloud2 publisher + timer per depth SensorSpec.

        Gate conditions (both must hold to publish):
        1. The manifest declares ≥1 depth/point_cloud SensorSpec with intrinsics
           (``depth_cloud.is_depth_sensor(s)`` is True for at least one sensor).
        2. The HAL exposes live MuJoCo handles
           (``hal.mujoco_handles()`` returns a non-``None`` pair).

        When either gate fails the method returns silently — no publisher,
        no timer, no TF broadcaster. This lets arm-only robots use the bridge
        without advertising any depth topics.

        Lifted from the retired panda_mobile node's ``_setup_depth_publishers``.
        QoS matches panda_mobile's BEST_EFFORT depth QoS.
        """
        # Publish if the HAL ray-casts depth (MuJoCo) OR surfaces ready clouds in
        # obs (non-MuJoCo, e.g. the Isaac scene). Otherwise no topics.
        has_mujoco = getattr(self._hal, "mujoco_handles", lambda: None)() is not None
        has_obs_depth = callable(getattr(self._hal, "read_depth_clouds", None))
        if not (has_mujoco or has_obs_depth):
            return
        from openral_hal import depth_cloud

        depth_specs = [s for s in self._description.sensors if depth_cloud.is_depth_sensor(s)]
        if not depth_specs:
            return

        from rclpy.qos import (
            QoSDurabilityPolicy,
            QoSProfile,
            QoSReliabilityPolicy,
        )
        from sensor_msgs.msg import CameraInfo, Image, PointCloud2
        from tf2_ros import TransformBroadcaster

        if self._tf_broadcaster is None:  # may already exist (RGB camera TFs)
            self._tf_broadcaster = TransformBroadcaster(self._node)

        # Megabyte samples: under Fast DDS they arrive only with the deploy's large-data
        # profile (docs/reference/dds-large-messages.md); best effort is the sensor class.
        depth_qos = QoSProfile(
            reliability=QoSReliabilityPolicy.BEST_EFFORT,
            durability=QoSDurabilityPolicy.VOLATILE,
            depth=5,
        )
        # CameraInfo is low-rate + near-static: RELIABLE + TRANSIENT_LOCAL so any
        # subscriber QoS (nvblox's included) matches and late joiners get it.
        info_qos = QoSProfile(
            reliability=QoSReliabilityPolicy.RELIABLE,
            durability=QoSDurabilityPolicy.TRANSIENT_LOCAL,
            depth=1,
        )
        for spec in depth_specs:
            self._depth_pubs[spec.name] = self._node.create_publisher(
                PointCloud2, camera_topic(spec.name, CameraTopicKind.POINTS), depth_qos
            )
            # Dense depth image + CameraInfo for nvblox's depth integrator.
            self._depth_image_pubs[spec.name] = self._node.create_publisher(
                Image, camera_topic(spec.name, CameraTopicKind.DEPTH_IMAGE), depth_qos
            )
            self._depth_info_pubs[spec.name] = self._node.create_publisher(
                CameraInfo, camera_topic(spec.name, CameraTopicKind.DEPTH_CAMERA_INFO), info_qos
            )
            # Its own mount: the depth leg stamps a sensor's raster in its own
            # optical frame (``depth_optical_frame_id``), whatever mount it shares.
            self._publish_optical_mount(spec, ())
        from rclpy.clock import Clock, ClockType

        period_s = 1.0 / max(self._depth_rate_hz, 1.0)
        # A MuJoCo cast runs off-thread (``_start_depth_cast``): poll four times a period
        # so a finished frame goes out within a quarter period; casts still start at most
        # once a period.
        self._depth_timer = self._node.create_timer(
            period_s / 4 if has_mujoco else period_s,
            self._publish_depth_clouds,
            # Steady: under use_sim_time the attachment barrier can pause stepping and so
            # /clock, and a finished cast must still be collected and the next started.
            clock=Clock(clock_type=ClockType.STEADY_TIME),
        )
        self._node.get_logger().info(
            f"SimSensorBridge: publishing {len(depth_specs)} depth camera(s) "
            "(PointCloud2 + 32FC1 depth image + CameraInfo): "
            + ", ".join(s.name for s in depth_specs)
            + f" @ {self._depth_rate_hz:.1f} Hz"
            + (
                "; registered colour for " + ", ".join(sorted(self._depth_colour_pubs))
                if self._depth_colour_pubs
                else ""
            )
        )

    def _publish_optical_mount(self, spec: SensorSpec, sensors: Sequence[SensorSpec]) -> None:
        """Latch ``<mount> -> <mount>_optical_frame`` for a body-frame camera mount.

        The mount is ``openral_core.depth_extrinsic.optical_mount``'s over ``sensors``:
        the one rule ``image_frame_id`` (the frame an RGB camera's pixels are stamped
        in) and the real deploy launch read, so this publishes the frame the object
        lift looks up. An RGB camera that ``shares_mount_with`` another sensor gets
        *that* sensor's optical child (OpenArm ``top`` on ``head_zed``).
        A depth sensor whose ``frame_id`` is a body-convention camera mount with a
        manifest pose (``parent_frame`` + ``static_transform_xyz_rpy``, published by
        the deploy launch) gets its optical child here, the way a real camera
        driver publishes its own optical frame under its mount. Its sim camera
        sits at that same mount (``SensorSpec.sim_placement``), so the raster,
        the cloud and the registered colour are placed by TF where they were
        cast. A sensor already framed optically, or with no manifest mount, keeps
        the live ``base -> optical`` TF of ``_publish_depth_frame``. So does a depth
        sensor's mount on a backend that places depth cameras itself (Isaac;
        ``_static_optical_mount``): that frame is on TF only while the backend
        renders the depth camera.
        """
        from openral_hal.depth_cloud import BODY_TO_OPTICAL_QUAT_XYZW

        placed = _static_optical_mount(
            spec,
            sensors,
            backend_places_depth=getattr(self._hal, "mujoco_handles", lambda: None)() is None
            and callable(getattr(self._hal, "read_depth_clouds", None)),
        )
        if placed is None or placed.optical in self._static_optical_frames:  # latched
            return
        optical = placed.optical
        from geometry_msgs.msg import TransformStamped
        from tf2_ros import StaticTransformBroadcaster

        if self._static_tf_broadcaster is None:
            self._static_tf_broadcaster = StaticTransformBroadcaster(self._node)
        tf = TransformStamped()
        tf.header.stamp = self._node.get_clock().now().to_msg()
        tf.header.frame_id = placed.frame
        tf.child_frame_id = optical
        qx, qy, qz, qw = BODY_TO_OPTICAL_QUAT_XYZW
        tf.transform.rotation.x = qx
        tf.transform.rotation.y = qy
        tf.transform.rotation.z = qz
        tf.transform.rotation.w = qw
        self._static_tf_broadcaster.sendTransform(tf)
        self._static_optical_frames.add(optical)

    def _start_depth_cast(self, model: Any, data: Any) -> _DepthCast | None:
        """Snapshot this instant and hand every MuJoCo depth camera's ray-cast to the worker.

        Runs on the executor thread, which also steps the env: everything that reads the
        live ``MjData`` or needs the GL context happens here, at one instant. The post-step
        state is copied (``mj_copyData``) into the caster's own ``MjData`` on the caster's
        own ``MjModel`` copy (``_transparent_geoms`` rewrites ``geom_group`` while it casts;
        the live model's renderers must not see that), the camera's optical pose in
        ``base_frame`` is read (identity when no base body resolves; the manifest mount then
        carries the TF), and its colour is rendered at the raster the cast will produce
        (``_render_registered_colour``). Only the per-pixel ``mj_ray`` loop, which releases
        the GIL in every call, runs on the worker (#883): it used to hold this thread for
        about a second a frame on an Orin, and the sim, and so ``/joint_states``, stood still.
        """
        import mujoco  # reason: defer optional sim dep
        import numpy as np
        from openral_core.exceptions import ROSConfigError
        from openral_sim.backends.depth_camera import synthesize_depth_frame

        from openral_hal.depth_cloud import (
            camera_optical_tf_to_base,
            depth_cast_stride,
            depth_synth_kwargs,
            is_depth_sensor,
        )

        if self._depth_cast_pool is None:
            # Made here, not at setup: the HAL's MuJoCo handles may appear after it.
            self._depth_cast_pool = ThreadPoolExecutor(
                max_workers=1, thread_name_prefix="openral-depth-cast"
            )
        pool = self._depth_cast_pool
        self._resolve_depth_base_body(model)
        if self._depth_cast_copy is None or self._depth_cast_copy[0] is not model:
            # Keyed by model: RoboCasa builds a fresh MjModel on every reset.
            cast_model = copy.copy(model)
            self._depth_cast_copy = (model, cast_model, mujoco.MjData(cast_model))
        _, cast_model, cast_data = self._depth_cast_copy
        mujoco.mj_copyData(cast_data, model, data)
        # The snapshot's instant, read beside the copy: rendering advances a host_wall clock.
        stamp = self._node.get_clock().now().to_msg()
        excluded_bodies = self._depth_excluded_body_ids()
        base_body = self._depth_base_body_id if self._depth_base_body_id >= 0 else None
        max_range_default = float(self._depth_max_range_m)
        specs = {s.name: s for s in self._description.sensors if is_depth_sensor(s)}
        cameras: list[_DepthCastCamera] = []
        for name in self._depth_pubs:
            spec = specs.get(name)
            if name in self._depth_disabled or spec is None or spec.intrinsics is None:
                continue
            # A sensor that owns its sim camera casts at its own intrinsics; the
            # scene's RGB render size describes some other camera.
            kwargs = depth_synth_kwargs(
                spec,
                max_range_default=max_range_default,
                render_size=None if spec.sim_placement is not None else self._render_size(),
            )
            # Sized from the manifest's declared resolution, not the render-rescaled one:
            # a scene that renders a 256x256 sensor at 512x512 keeps its stride.
            stride = depth_cast_stride(
                int(spec.intrinsics.width),
                int(spec.intrinsics.height),
                override=self._depth_pixel_stride,
            )
            # The colour stays at master's resolution: only the ray-cast is budgeted.
            colour_stride = (
                stride if self._depth_pixel_stride > 0 else min(stride, _DEPTH_COLOUR_STRIDE)
            )
            # Rounded up to a multiple of the colour stride: the depth raster is then the
            # colour raster's every k-th pixel, same aspect, so a mask segmented on the
            # colour aligns (``VisionAttachmentBridge._align_to_depth``). 1920x1080 casts
            # at stride 24 (80x45, inside the ray budget) instead of 23.
            stride = -(-stride // colour_stride) * colour_stride
            # Each raster's own intrinsics: the manifest's, scaled by 1/stride.
            k = [float(kwargs[key]) / stride for key in ("fx", "fy", "cx", "cy")]
            colour_k = [float(kwargs[key]) / colour_stride for key in ("fx", "fy", "cx", "cy")]
            if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, kwargs["camera_name"]) < 0:
                # Before the colour render, which would blame the camera's intrinsics.
                self._disable_depth_camera(
                    name,
                    ROSConfigError(
                        f"camera {kwargs['camera_name']!r} not found in the MuJoCo model"
                    ),
                )
                continue
            try:
                pose = np.eye(4)
                if self._base_frame_body is not None:
                    from openral_core.geometry import homogeneous_from_quat_xyz

                    xyz, quat = camera_optical_tf_to_base(
                        model=model,
                        data=data,
                        camera_name=kwargs["camera_name"],
                        base_body_name=self._base_frame_body,
                    )
                    pose = homogeneous_from_quat_xyz(xyz, quat)
            except ROSConfigError as exc:
                self._disable_depth_camera(name, exc)
                continue
            # ``np.arange(0, width, colour_stride)``'s length, as the cast's own raster.
            cw = -(-int(kwargs["width"]) // colour_stride)
            ch = -(-int(kwargs["height"]) // colour_stride)
            rgb = self._render_registered_colour(
                name, model, data, kwargs["camera_name"], cw, ch, colour_k
            )
            future = pool.submit(
                synthesize_depth_frame,
                model=cast_model,
                data=cast_data,
                stride=stride,
                exclude_body_id=base_body,
                exclude_body_ids=excluded_bodies or None,
                **kwargs,
            )
            cameras.append(
                _DepthCastCamera(
                    name, spec, kwargs, k, pose, rgb, colour_k, (stride, colour_stride), future
                )
            )
        if not cameras:
            return None
        return _DepthCast(
            model=model,
            epoch=self._depth_cast_epoch,
            stamp=stamp,
            barrier_revision=self._attachment_barrier_revision,
            excluded_bodies=excluded_bodies,
            cameras=cameras,
        )

    def _disable_depth_camera(self, name: str, exc: Exception) -> None:
        """Stop casting a depth camera whose MJCF camera does not resolve (warned once)."""
        self._depth_disabled.add(name)
        self._node.get_logger().warning(
            f"depth camera {name!r} disabled: {exc}; check the SensorSpec's mjcf_camera metadata."
        )

    def _render_registered_colour(
        self,
        name: str,
        model: Any,
        data: Any,
        camera_name: str,
        w: int,
        h: int,
        k: list[float],
    ) -> Any:
        """The depth camera's colour rendered on a ``w`` x ``h`` raster of its optical frame.

        The raster is its own (``_DEPTH_COLOUR_STRIDE``), sampled at the depth pixels for
        the coloured cloud; consumers resample masks to the depth raster.

        The real head camera's driver publishes RGB registered to its depth (same
        optical frame, same raster): the segmenter masks the colour and the
        attachment leg back-projects that mask through the depth. This is the sim's
        version: the same MJCF camera, the same instant (the ``MjData`` the depth was
        cast from). MuJoCo renders square pixels about the image centre with the
        camera's ``fovy``, so registration needs the raster's ``fx == fy``, a centred
        principal point, and ``fy`` equal to the one the ``fovy`` implies; a camera
        model that breaks it gets no colour (``None``), warned once, rather than a
        frame misregistered against its depth.
        """
        import math

        import mujoco  # reason: defer optional sim dep

        from openral_hal.depth_cloud import apply_robosuite_visual_geomgroups

        if name in self._depth_colour_disabled:
            return None
        fx, fy, cx, cy = k
        cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, camera_name)
        fy_fovy = (
            (h / 2.0) / math.tan(math.radians(float(model.cam_fovy[cam_id])) / 2.0)
            if cam_id >= 0
            else float("nan")
        )
        if not (
            abs(fx - fy) <= 1e-3 * fy
            and abs(cx - w / 2.0) <= _REGISTERED_PRINCIPAL_TOL_PX
            and abs(cy - h / 2.0) <= _REGISTERED_PRINCIPAL_TOL_PX
            and abs(fy - fy_fovy) <= 1e-2 * fy
        ):
            self._depth_colour_disabled.add(name)
            self._node.get_logger().warning(
                f"registered colour for depth camera {name!r} disabled: raster K "
                f"fx={fx:.2f} fy={fy:.2f} cx={cx:.2f} cy={cy:.2f} ({w}x{h}) is not the "
                f"square, centred pinhole its MJCF camera renders (fy from fovy "
                f"{fy_fovy:.2f}); check the sensor's intrinsics against the camera's fovy."
            )
            return None
        # Keyed by model too: RoboCasa builds a fresh MjModel on every reset, and a
        # renderer bound to a freed model renders garbage.
        cached = self._depth_colour_renderers.get(name)
        try:
            if cached is None or cached[0] is not model:
                if cached is not None:
                    with contextlib.suppress(Exception):  # reason: GL context already gone
                        cached[1].close()
                # Robosuite/RoboCasa collision shells (group 0) would cover the
                # textured geoms otherwise.
                opt = mujoco.MjvOption()
                apply_robosuite_visual_geomgroups(opt, model)
                cached = (model, mujoco.Renderer(model, height=h, width=w), opt)
                self._depth_colour_renderers[name] = cached
            cached[1].update_scene(data, camera=camera_name, scene_option=cached[2])
            return cached[1].render()
        except Exception as exc:  # reason: GL/render failure must not stop depth
            self._depth_colour_disabled.add(name)
            self._node.get_logger().warning(
                f"registered colour for depth camera {name!r} disabled: render failed "
                f"({exc!s}); publishing depth only."
            )
            return None
        finally:
            if self._depth_colour_renderers:  # ``teardown`` may come from another thread
                release_gl_context()

    def _resolve_depth_base_body(self, model: object) -> None:
        """Resolve + cache the MJCF base bodies (self-exclusion **and** TF parent).

        Two distinct bodies, deliberately (ADR-0095):

        * ``_depth_base_body`` — the chassis root (``mobilebase0_base`` under a
          composed kitchen, bare ``"base"`` on synthetic MJCFs). This is the
          ``mj_multiRay`` body-exclude anchor, so rays don't strike the camera's
          own mount at range ~0.
        * ``_base_frame_body`` — the body ``base_frame`` denotes on ``/tf`` (the
          0.70 m arm mount ``mobilebase0_support`` on a robosuite mobile base).
          Every ``base_frame -> …`` extrinsic is measured against this one, so
          the published cloud lands where TF says it does. Identical to the
          chassis root on fixed-base arms.

        Also populates ``_depth_self_bodies`` — the robot's own MJCF body ids
        for the depth self-filter, derived from the manifest's sim_joint_name
        prefixes (arm + base + gripper).

        Runs once per configure. The result is cached by a flag, not by the
        resolved names: a fixed dual-arm (OpenArm) legitimately resolves both
        bodies to ``None``, and keying "already resolved" on that re-ran this on
        every depth frame (Thor, 2026-10-02: 31k log lines in 14 min).
        """
        if self._depth_bodies_resolved:
            return
        import mujoco  # reason: defer optional sim dep

        from openral_hal.depth_cloud import (
            resolve_base_body_name,
            resolve_base_frame_body_name,
            robot_self_body_ids,
        )

        description = getattr(self._hal, "description", None)
        base_body = resolve_base_body_name(model, description=description)
        self._depth_base_body = base_body
        self._depth_base_body_id = (
            int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, base_body))
            if base_body is not None
            else -1
        )
        self._base_frame_body = resolve_base_frame_body_name(model, description=description)
        # Robot self-body set (arm + base + gripper) for the depth self-filter.

        sim_names = (
            [j.sim_joint_name for j in description.joints] if description is not None else []
        )
        self._depth_self_bodies = robot_self_body_ids(model, sim_names)
        self._depth_bodies_resolved = True
        self._node.get_logger().info(
            "SimSensorBridge: depth self-filter "
            f"base_body={self._depth_base_body!r} "
            f"base_frame_body={self._base_frame_body!r} "
            f"robot_bodies={len(self._depth_self_bodies)}"
        )

    def _render_size(self) -> tuple[int, int] | None:
        """Resolution the scene actually rendered its RGB frames at, or ``None``.

        deploy-sim scenes render the same MuJoCo camera at
        ``scene.observation_width``/``height`` (e.g. 128 or 640), which can
        differ from the manifest's nominal intrinsics resolution. The depth
        synth must back-project at the render resolution so its cloud lines up
        with the RGB the detector ran on; this reads the live rendered RGB frame
        shape (the ground truth of what robosuite rendered) and returns
        ``(width, height)`` so ``depth_synth_kwargs`` can rescale the
        intrinsics. Returns ``None`` when no frame is available yet (the synth
        then falls back to the manifest's nominal intrinsics).
        """
        reader = getattr(self._hal, "read_images", None)
        if reader is None:
            return None
        images = reader()
        if not isinstance(images, dict):
            return None
        for arr in images.values():
            shape = getattr(arr, "shape", None)
            if shape is not None and len(shape) == _IMAGE_DIM:
                h, w = int(shape[0]), int(shape[1])
                if w > 0 and h > 0:
                    return (w, h)
        return None

    def _publish_depth_clouds(self) -> None:
        """Publish the finished depth cast, then start the next one (one in flight).

        The deploy-sim source for octomap_server. Each depth ``SensorSpec`` is
        ray-cast **once** per frame (``_start_depth_cast``) into a dense
        metric-depth raster, which is published three ways: as the ``32FC1``
        ``sensor_msgs/Image`` (+ ``CameraInfo``) nvblox's projective integrator
        consumes, and — back-projected by
        ``openral_hal.depth_cloud.points_from_depth_grid`` — as the
        camera-optical-frame ``sensor_msgs/PointCloud2`` octomap_server lifts into
        the world map, alongside a live ``base_link -> <camera>_optical_frame`` TF.
        A camera whose MJCF name doesn't resolve is disabled after one warning (sim
        sensor, not a safety path).

        The cast is the whole cost of a frame: one per-pixel ``mj_ray`` per strided
        pixel (never ``mj_multiRay``, #195), twice when a self-body pass runs. The
        default stride (``depth_cloud.depth_cast_stride``) fits each camera's
        *declared* resolution (256x256 and 1920x1080 alike) to 4096 pixels, so about
        8k ``mj_ray`` calls a frame: tens of ms on a desktop, more on an Orin. A sensor
        cast at the scene's render size keeps that stride, so its rays scale with the
        render: ``front_depth`` in the 512x512 RoboCasa task scenes casts 16384. It
        runs on a worker thread, so this timer never blocks ``env.step`` (#883). The
        timer polls four times a depth period: a frame is published within a quarter
        period of its cast finishing, stamped with the instant it was cast from, and
        the next cast starts at most once a period, so the rate is
        ``depth_publish_rate_hz`` or about the cast's own throughput, whichever is
        lower. A frame cast before a reset (a replaced model, or an in-place
        ``reset_attachments``) is dropped, and so is one whose masked bodies an attach or
        detach has since changed.
        """
        if not self._depth_pubs:
            return
        handle = getattr(self._hal, "mujoco_handles", lambda: None)()
        if handle is None:
            # Non-MuJoCo backend: publish the base_link clouds the HAL surfaces.
            self._publish_depth_clouds_from_obs()
            return
        model, data = handle
        pending = self._depth_cast_pending
        if pending is not None:
            if not all(cam.future.done() for cam in pending.cameras):
                return
            self._depth_cast_pending = None
            if (
                pending.model is model
                and pending.epoch == self._depth_cast_epoch
                # An attach or detach mid-cast: the frame masks the superseded payload.
                and pending.excluded_bodies == self._depth_excluded_body_ids()
            ):
                self._publish_depth_cast(pending)
        now_ns = time.monotonic_ns()  # steady, like the timer: a paused /clock never stalls it
        last_ns = self._depth_cast_started_ns
        # An eighth of a period of slack: the poll a period on may read the clock a hair early.
        min_gap_ns = 0.875e9 / max(self._depth_rate_hz, 1.0)
        if last_ns is not None and 0 <= now_ns - last_ns < min_gap_ns:
            return
        self._depth_cast_started_ns = now_ns
        self._depth_cast_pending = self._start_depth_cast(model, data)

    def _publish_depth_cast(self, cast: _DepthCast) -> None:
        """Publish one finished ``_DepthCast``: cloud, depth + colour images, live TF."""
        import numpy as np
        from openral_core.exceptions import ROSConfigError
        from openral_sim.depth_frames import depth_frame

        from openral_hal.depth_cloud import (
            depth_optical_frame_id,
            pointcloud2_from_points_xyz,
            points_from_depth_grid,
        )

        stamp = cast.stamp
        for cam in cast.cameras:
            pub = self._depth_pubs.get(cam.name)
            if pub is None or cam.name in self._depth_disabled:
                continue
            try:
                # Re-raises the worker's error; any other error propagates.
                depth_grid, clearing = cam.future.result()
                rgb = np.zeros((0, 0, _RGB_CHANNELS), np.uint8)
                if cam.rgb is not None:
                    # The colour pixel covering each depth pixel's full-resolution
                    # sample (both rasters start at pixel 0).
                    dh, dw = np.asarray(depth_grid).shape
                    ch, cw = cam.rgb.shape[:2]
                    step, colour_step = cam.strides
                    rows = np.minimum(np.arange(dh) * step // colour_step, ch - 1)
                    cols = np.minimum(np.arange(dw) * step // colour_step, cw - 1)
                    rgb = cam.rgb[np.ix_(rows, cols)]
                frame = depth_frame(depth_grid, rgb, cam.k, cam.pose)
                fx, fy, cx, cy = (float(v) for v in frame["k"])
                # octomap's cloud is that same raster back-projected through the
                # same intrinsics — not a second cast of the same rays.
                points = points_from_depth_grid(
                    frame["depth"],
                    clearing=clearing,
                    max_range_m=float(cam.kwargs["max_range_m"]),
                    fx=fx,
                    fy=fy,
                    cx=cx,
                    cy=cy,
                )
                # Coloured from the frame's own registered RGB, for viewers (octomap
                # and the kernel read x/y/z only).
                rgb = frame["rgb"]
                colours = _raster_point_colours(frame["depth"], rgb, clearing) if rgb.size else None
                cloud = pointcloud2_from_points_xyz(
                    points, frame_id=depth_optical_frame_id(cam.spec), stamp=stamp, rgb=colours
                )
                pub.publish(cloud)
                if (
                    self._attachment_depth_frames_remaining > 0
                    and cast.barrier_revision == self._attachment_barrier_revision
                ):
                    # One transparent cloud has now gone out: the attachment perception
                    # barrier can count this frame. Only a cast started after the barrier
                    # armed: one already in flight was cast with the payload still opaque.
                    self._record_attachment_depth_frame(
                        stamp_ns=int(stamp.sec) * 1_000_000_000 + int(stamp.nanosec)
                    )
                # Depth Image/CameraInfo (and the live optical TF) through the one RGB-D
                # frame path every backend shares (``_publish_depth_frame``); the colour
                # goes out on its own raster with its own CameraInfo.
                self._publish_depth_frame(
                    cam.name,
                    cam.spec,
                    {**frame, "rgb": np.zeros((0, 0, _RGB_CHANNELS), np.uint8)},
                    stamp,
                    tf_stamp=stamp if self._base_frame_body is not None else None,
                )
                if cam.rgb is not None:
                    self._publish_depth_colour(cam, stamp)
            except ROSConfigError as exc:
                self._disable_depth_camera(cam.name, exc)

    def _publish_depth_colour(self, cam: _DepthCastCamera, stamp: Any) -> None:
        """A MuJoCo depth camera's colour ``Image`` + its own ``CameraInfo``."""
        from openral_hal.depth_cloud import camera_info_from_intrinsics, depth_optical_frame_id

        optical = depth_optical_frame_id(cam.spec)
        fx, fy, cx, cy = cam.colour_k
        h, w = cam.rgb.shape[:2]
        image_pub, info_pub = self._colour_publishers(cam.name)
        image_pub.publish(_rgb8_image(cam.rgb, frame_id=optical, stamp=stamp))
        info_pub.publish(
            camera_info_from_intrinsics(
                width=w, height=h, fx=fx, fy=fy, cx=cx, cy=cy, frame_id=optical, stamp=stamp
            )
        )

    def attachment_action_ack_ready(self) -> bool:
        """Return whether attachment geometry and transparent depth are settled."""
        pending_addition = self._attachment_pending is not None and bool(self._attachment_pending)
        return (
            not pending_addition
            and self._attachment_depth_frames_remaining == 0
            and self._attachment_voxel_updates_remaining == 0
        )

    def _notify_attachment_perception_ready(self) -> None:
        """Release a deferred action acknowledgement after map-clearing frames."""
        t0, self._barrier_t0 = self._barrier_t0, None
        if t0 is not None:
            self._node.get_logger().info(
                "attachment perception barrier released: revision "
                f"{self._attachment_barrier_revision} waited "
                f"{time.monotonic() - t0[0]:.2f} s wall / "
                f"{(int(self._node.get_clock().now().nanoseconds) - t0[1]) * 1e-9:.2f} s sim"
            )
        callback = self._on_attachment_perception_ready
        if callable(callback):
            callback()

    def _record_attachment_depth_frame(self, *, stamp_ns: int) -> None:
        """Count one transparent depth frame toward attachment-map readiness."""
        if self._attachment_depth_frames_remaining <= 0:
            return
        self._attachment_depth_frames_remaining -= 1
        self._node.get_logger().info(
            "attachment perception barrier depth frame; "
            f"remaining={self._attachment_depth_frames_remaining}"
        )
        if self._attachment_depth_frames_remaining == 0:
            self._attachment_transparent_depth_stamp_ns = stamp_ns
            if self._attachment_expect_voxel_update:
                self._attachment_voxel_updates_remaining = 1
                self._arm_barrier_voxel_warning(stamp_ns)
            else:
                self._notify_attachment_perception_ready()

    def _arm_barrier_voxel_warning(self, transparent_stamp_ns: int) -> None:
        """Say so (WARN, once) if no cleared grid settles the barrier within a wall bound.

        The wait itself is unchanged and never ends early; the runner's own action-applied
        deadline is the timeout path. The note carries the stamps a replay needs.
        """
        import threading

        self._cancel_barrier_voxel_warning()
        revision = self._attachment_barrier_revision

        def _warn() -> None:
            if self._attachment_voxel_updates_remaining <= 0:
                return
            last = self._voxel_grid_history[-1] if self._voxel_grid_history else {}
            self._node.get_logger().warning(
                f"attachment perception barrier: no world_voxels grid carries revision "
                f"{revision} after the transparent depth stamp {transparent_stamp_ns} ns for "
                f"{BARRIER_VOXEL_WARN_S:.0f} s (newest grid: source_stamp="
                f"{last.get('stamp_ns')} ns, "
                f"attachment_revision={last.get('attachment_revision')});"
                " still holding the runner (its action-applied deadline is the timeout)"
            )

        timer = threading.Timer(BARRIER_VOXEL_WARN_S, _warn)
        timer.daemon = True
        self._barrier_voxel_timer = timer
        timer.start()

    def _cancel_barrier_voxel_warning(self) -> None:
        timer, self._barrier_voxel_timer = self._barrier_voxel_timer, None
        if timer is not None:
            timer.cancel()

    def _on_attachment_world_voxels(self, msg: object) -> None:
        """Wait for post-depth OctoMap rasterizations before releasing motion.

        Also retains the grid's *geometry* (never its occupancy bytes), which
        is what turns a ``b=voxel_<n>`` evidence line into a position the
        ground-truth record can interrogate — see ``_evidence_voxel``.
        """
        self._last_voxel_grid = {
            "origin": (
                float(msg.origin.x),  # type: ignore[attr-defined]  # reason: ROS subscription type
                float(msg.origin.y),  # type: ignore[attr-defined]  # reason: ROS subscription type
                float(msg.origin.z),  # type: ignore[attr-defined]  # reason: ROS subscription type
            ),
            # The grid's lattice is the OctoMap's, so `origin` alone does not
            # place a cell — a stop recorded without this rotation cannot be
            # re-located afterwards, which is the whole job of this record.
            "orientation": (
                float(msg.orientation.x),  # type: ignore[attr-defined]  # reason: ROS subscription type
                float(msg.orientation.y),  # type: ignore[attr-defined]  # reason: ROS subscription type
                float(msg.orientation.z),  # type: ignore[attr-defined]  # reason: ROS subscription type
                float(msg.orientation.w),  # type: ignore[attr-defined]  # reason: ROS subscription type
            ),
            "resolution": float(msg.resolution),  # type: ignore[attr-defined]  # reason: ROS subscription type
            "size": (
                int(msg.size_x),  # type: ignore[attr-defined]  # reason: ROS subscription type
                int(msg.size_y),  # type: ignore[attr-defined]  # reason: ROS subscription type
                int(msg.size_z),  # type: ignore[attr-defined]  # reason: ROS subscription type
            ),
        }
        # Retained for one masking attach only (#272), never for the record.
        self._last_voxel_occupancy = msg.occupancy  # type: ignore[attr-defined]  # reason: ROS subscription type
        header = msg.header  # type: ignore[attr-defined]  # reason: ROS subscription type
        source_stamp_ns = int(header.stamp.sec) * 1_000_000_000 + int(header.stamp.nanosec)
        grid_revision = int(msg.attachment_revision)  # type: ignore[attr-defined]  # reason: ROS msg
        self._voxel_grid_history.append(
            {
                **self._last_voxel_grid,
                "stamp_ns": source_stamp_ns,
                "attachment_revision": grid_revision,
            }
        )
        if self._attachment_voxel_updates_remaining <= 0:
            return
        transparent_stamp_ns = self._attachment_transparent_depth_stamp_ns
        if transparent_stamp_ns is None or not grid_settles_attachment(
            source_stamp_ns=source_stamp_ns,
            transparent_depth_ns=transparent_stamp_ns,
            grid_attachment_revision=grid_revision,
            required_revision=self._attachment_barrier_revision,
        ):
            return
        self._attachment_voxel_updates_remaining -= 1
        if self._attachment_voxel_updates_remaining == 0:
            self._cancel_barrier_voxel_warning()
            self._attachment_expect_voxel_update = False
            self._attachment_transparent_depth_stamp_ns = None
            self._notify_attachment_perception_ready()

    # -- E-stop ground truth (diagnostics only) --
    def _setup_estop_ground_truth(self) -> None:
        """Subscribe the topics one adjudicable stop record needs.

        Gate: live MuJoCo handles or an Isaac contacts source (there is no
        ground truth without a simulator). Deliberately NOT gated on attachment support — the
        pre-grasp arm↔world stop is the class this closes.

        * ``/openral/estop`` — fires the snapshot at the stop instant.
        * ``/openral/candidate_action`` — the chunk the kernel was checking
          (the only reconstruction input for a PREDICTED-horizon stop).
        * ``/openral/failure/safety`` — the kernel's own
          ``CollisionEvidence``, which carries
          ``horizon_step`` / ``link_a`` / ``min_distance_m``.
        * ``/openral/world_voxels`` — the grid geometry that turns that
          evidence's ``b=voxel_<n>`` index into a position, so the record can
          report what backs the cell (subscribed here only when the attachment
          bridge has not already claimed it).

        An Isaac-backed HAL (no MuJoCo handles, but an env exposing
        ``contact_ground_truth``) arms the same subscriptions; its stops log
        PhysX contacts instead (``isaac_estop_ground_truth_record``).

        Diagnostics only: nothing here gates, delays, or alters actuation.
        """
        has_mujoco = getattr(self._hal, "mujoco_handles", lambda: None)() is not None
        if not has_mujoco and self._contact_ground_truth_source() is None:
            return
        from openral_msgs.msg import ActionChunk, FailureTrigger
        from rclpy.qos import QoSDurabilityPolicy, QoSProfile, QoSReliabilityPolicy
        from std_msgs.msg import Empty

        estop_qos = QoSProfile(
            reliability=QoSReliabilityPolicy.RELIABLE,
            durability=QoSDurabilityPolicy.VOLATILE,
            depth=10,
        )
        self._estop_sub = self._node.create_subscription(
            Empty,
            "/openral/estop",
            self._on_estop_ground_truth,
            estop_qos,
        )
        # Depth 50 matches the kernel's chunk/failure QoS (and the node's own
        # ``/openral/safe_action`` subscription) so a multi-slot tick cannot
        # silently drop the very chunk that was checked. ``/openral/safe_action``
        # cannot serve here: a REJECTED chunk is never republished on it, so
        # the candidate bus is the only place the stopped motion exists.
        bus_qos = QoSProfile(
            reliability=QoSReliabilityPolicy.RELIABLE,
            durability=QoSDurabilityPolicy.VOLATILE,
            depth=50,
        )
        self._candidate_action_sub = self._node.create_subscription(
            ActionChunk,
            "/openral/candidate_action",
            self._on_candidate_action,
            bus_qos,
        )
        self._safety_failure_sub = self._node.create_subscription(
            FailureTrigger,
            "/openral/failure/safety",
            self._on_safety_failure,
            bus_qos,
        )
        if self._attachment_voxel_sub is None:
            # A world-voxel stop names its cell as an INDEX; without the grid's
            # geometry that index cannot be turned into a position, and the
            # record is left unable to say what backs the cell. The attachment
            # bridge owns this subscription when the HAL supports attachment;
            # this covers the HALs that do not, so the pre-grasp arm↔world
            # stop this method exists for is never the one missing it.
            from openral_msgs.msg import OccupancyVoxels

            self._attachment_voxel_sub = self._node.create_subscription(
                OccupancyVoxels,
                "/openral/world_voxels",
                self._on_attachment_world_voxels,
                QoSProfile(
                    reliability=QoSReliabilityPolicy.RELIABLE,
                    durability=QoSDurabilityPolicy.VOLATILE,
                    depth=1,
                ),
            )
        self._node.get_logger().info(
            "SimSensorBridge: e-stop ground truth armed ("
            + (
                "MuJoCo contacts + near-miss distances"
                if has_mujoco
                else "Isaac PhysX contacts, no near-miss distances"
            )
            + f" + last {_CANDIDATE_CHUNK_HISTORY} candidate chunks + world-voxel "
            + ("backing)." if has_mujoco else "cell).")
        )

    def _contact_ground_truth_source(self) -> Any:
        """The wrapped env's ``contact_ground_truth`` (Isaac sidecar), or ``None``."""
        getter = getattr(getattr(self._hal, "env", None), "contact_ground_truth", None)
        return getter if callable(getter) else None

    def _teardown_estop_ground_truth(self) -> None:
        """Destroy the stop-record subscriptions and drop their caches."""
        for sub in (self._estop_sub, self._candidate_action_sub, self._safety_failure_sub):
            if sub is not None:
                self._node.destroy_subscription(sub)
        self._estop_sub = None
        self._candidate_action_sub = None
        self._safety_failure_sub = None
        self._last_voxel_grid = None
        self._voxel_grid_history.clear()
        self._last_grid_decode = None
        self._last_voxel_occupancy = None
        self._preattach_cells = None
        self._preattach_truncated = False
        # Cleared with the set, not left behind: a stale revision or stamp
        # reported beside ``available: False`` reads as provenance for a
        # snapshot that no longer exists.
        self._preattach_stamp_ns = 0
        self._preattach_revision = -1
        self._candidate_chunks.clear()
        self._last_collision_evidence = None
        self._last_collision_evidence_ns = 0
        self._collision_evidence_warned = False
        self._estop_awaiting_evidence = False

    def _on_candidate_action(self, msg: object) -> None:
        """Cache one candidate chunk digest for predicted-horizon reconstruction."""
        header = msg.header  # type: ignore[attr-defined]  # reason: ROS subscription type
        self._candidate_chunks.append(
            candidate_chunk_digest(
                stamp_ns=int(header.stamp.sec) * 1_000_000_000 + int(header.stamp.nanosec),
                control_mode=int(msg.control_mode),  # type: ignore[attr-defined]
                horizon=int(msg.horizon),  # type: ignore[attr-defined]
                n_dof=int(msg.n_dof),  # type: ignore[attr-defined]
                flat=list(msg.flat),  # type: ignore[attr-defined]
                cartesian_delta_scale=list(msg.cartesian_delta_scale),  # type: ignore[attr-defined]
                ee_name=str(msg.ee_name),  # type: ignore[attr-defined]
                frame_id=str(msg.frame_id),  # type: ignore[attr-defined]
                rskill_id=str(msg.rskill_id),  # type: ignore[attr-defined]
                trace_id=str(msg.trace_id),  # type: ignore[attr-defined]
                tick_index=int(msg.tick_index),  # type: ignore[attr-defined]
                runner_session_id=int(msg.runner_session_id),  # type: ignore[attr-defined]
            )
        )

    def _on_safety_failure(self, msg: object) -> None:
        """Cache the kernel's collision evidence; emit it late if it lost the race.

        The kernel publishes the failure trigger and then the E-stop, but
        cross-topic delivery order is not guaranteed. The snapshot is never
        delayed for the evidence (the sim state must be captured at the stop
        instant); when it arrives afterwards it is emitted as its own line,
        joined to the snapshot by ``stop_seq``.
        """
        from openral_msgs.msg import FailureTrigger

        if int(msg.kind) != FailureTrigger.KIND_COLLISION:  # type: ignore[attr-defined]
            return
        from openral_core import CollisionEvidence
        from pydantic import ValidationError

        try:
            evidence = CollisionEvidence.model_validate_json(
                str(msg.evidence_json)  # type: ignore[attr-defined]
            )
        except ValidationError as exc:
            if not self._collision_evidence_warned:
                self._collision_evidence_warned = True
                self._node.get_logger().warning(
                    f"collision evidence not decodable as CollisionEvidence: {exc}"
                )
            return
        header = msg.header  # type: ignore[attr-defined]  # reason: ROS subscription type
        stamp_ns = int(header.stamp.sec) * 1_000_000_000 + int(header.stamp.nanosec)
        self._last_collision_evidence_ns = stamp_ns
        self._last_collision_evidence = {
            "stamp_ns": stamp_ns,
            "rskill_id": str(msg.rskill_id),  # type: ignore[attr-defined]
            "trace_id": str(msg.trace_id),  # type: ignore[attr-defined]
            **evidence.model_dump(mode="json"),
        }
        if self._estop_awaiting_evidence:
            self._estop_awaiting_evidence = False
            backing = self._late_voxel_backing()
            self._node.get_logger().error(
                "sim.estop_ground_truth_evidence "
                + json.dumps(
                    {
                        "stop_seq": self._estop_seq,
                        "collision_evidence": self._last_collision_evidence,
                        "evidence_voxel_backing": backing,
                        "backing_after_snapshot_ns": (
                            int(self._node.get_clock().now().nanoseconds) - self._estop_stamp_ns
                            if backing is not None
                            else None
                        ),
                    },
                    sort_keys=True,
                )
            )

    def _on_estop_ground_truth(self, _msg: object) -> None:
        """Log MuJoCo ground truth for EVERY kernel stop, attached or not.

        Supersedes the attached-payload-only ``sim.attached_payload_estop_snapshot``
        line (no in-tree consumer keyed on that name), which early-returned
        whenever nothing was carried — so the pre-grasp arm↔world stops that
        dominate real runs produced no ground truth at all and could not be
        adjudicated real-vs-false.

        Emits one ``sim.estop_ground_truth_snapshot`` JSON line:
        ``estop_ground_truth_snapshot`` (contacts, near-miss distances,
        joint state, base TF) plus the cached candidate chunks and the
        kernel's collision evidence when it has already landed. Diagnostics
        only — no gating, no actuation effect.

        READING THE RECORD: an empty ``robot_world_contacts`` is NOT
        "nothing was touching". MuJoCo's contype/conaffinity exclusions can
        suppress a contact even at deep interpenetration (field-observed: an
        arm 30 mm inside a freezer door with ``ncon == 0``). Adjudicate a
        stop with the ``nearest_*_pairs`` probes; the contact list only ever
        confirms, never refutes. Those probes measure only against SOLID world
        geometry — a geom with neither ``contype`` nor ``conaffinity`` is a
        marker, and measuring against one manufactured the physically
        meaningless "payload 134 mm inside ``cab_1_left_group_reg_main``" of
        rounds 5/6. The record repeats both facts as ``contacts_caveat`` so a
        single grepped line stays self-explaining.
        """
        handles = getattr(self._hal, "mujoco_handles", lambda: None)()
        if handles is None:
            self._on_estop_isaac_ground_truth()
            return
        model, data = handles
        # Cameras/depth may never have run (they own the lazy resolve).
        self._resolve_depth_base_body(model)
        attached = self._depth_excluded_body_ids() - self._depth_self_bodies
        # Rank the near-miss probes over the links the KERNEL checks. Probing
        # the whole robot buries the arm under the base's 0-2 mm floor
        # contact — geometry the manifest deliberately leaves out of
        # collision_geometry — which nearly produced a wrong field verdict.
        probe_bodies = kernel_checked_body_ids(model, self._description) or None
        # Decide freshness BEFORE the snapshot, because the evidence voxel is
        # derived from the same cached evidence. Reading it ungated attributed
        # the PREVIOUS stop's cell to this one whenever the current evidence
        # had not arrived: the record then carried ``collision_evidence: null``
        # beside an ``evidence_voxel_backing`` for a different stop entirely.
        now_ns = int(self._node.get_clock().now().nanoseconds)
        evidence = self._last_collision_evidence
        age_ns = now_ns - self._last_collision_evidence_ns
        fresh = evidence is not None and 0 <= age_ns <= _ESTOP_EVIDENCE_WINDOW_NS
        snapshot = estop_ground_truth_snapshot(
            model,
            data,
            robot_body_ids=self._depth_self_bodies,
            attached_body_ids=attached,
            probe_body_ids=probe_bodies,
            base_frame_body=self._base_frame_body,
            joint_state=self._read_joint_state(),
            description=self._description,
            evidence_voxel=self._evidence_voxel() if fresh else None,
        )
        # The snapshot's own backing record (only built when the evidence was
        # already fresh); the late path annotates its own copy.
        backing = snapshot.get("evidence_voxel_backing")
        if isinstance(backing, dict):
            self._annotate_preattach(backing)
        self._estop_seq += 1
        self._estop_stamp_ns = now_ns
        self._estop_awaiting_evidence = not fresh
        self._node.get_logger().error(
            "sim.estop_ground_truth_snapshot "
            + json.dumps(
                {
                    "stop_seq": self._estop_seq,
                    "stamp_ns": now_ns,
                    "attachment_revision": self._attachment_revision,
                    **snapshot,
                    # Where the kernel's model of each payload is against where
                    # the body is, at this instant (#275).
                    "payload_model_slip": attached_model_slip(
                        model,
                        data,
                        description=self._description,
                        attached_objects=getattr(self._hal, "read_attached_objects", list)(),
                    ),
                    "candidate_action_chunks": list(self._candidate_chunks),
                    "collision_evidence": evidence if fresh else None,
                },
                sort_keys=True,
            )
        )
        self._log_initial_configuration_stop(snapshot)

    def _on_estop_isaac_ground_truth(self) -> None:
        """The Isaac half of ``_on_estop_ground_truth``: PhysX contacts at the stop.

        Same line name, ``stop_seq`` join and late-evidence handling as the MuJoCo
        record, built by ``isaac_estop_ground_truth_record`` from the sidecar's
        ``contacts`` endpoint. Runs on the executor thread that also steps the env,
        so the sidecar REQ socket is never used concurrently. A sidecar fault is
        logged inside the record, never raised: diagnostics must not take the
        stop handling down with them.
        """
        source = self._contact_ground_truth_source()
        if source is None:
            return
        from openral_core.exceptions import ROSError

        now_ns = int(self._node.get_clock().now().nanoseconds)
        evidence = self._last_collision_evidence
        age_ns = now_ns - self._last_collision_evidence_ns
        fresh = evidence is not None and 0 <= age_ns <= _ESTOP_EVIDENCE_WINDOW_NS
        try:
            contacts: Mapping[str, Any] = source()
            error = None
        except ROSError as exc:  # reason: a stop record must survive a sidecar fault
            contacts, error = {}, f"{type(exc).__name__}: {exc}"
        snapshot = isaac_estop_ground_truth_record(
            contacts,
            joint_state=self._read_joint_state(),
            evidence_voxel=self._evidence_voxel() if fresh else None,
            attached_object_ids=[
                obj.object_id for obj in getattr(self._hal, "read_attached_objects", list)()
            ],
        )
        if error is not None:
            snapshot["contacts_error"] = error
        self._estop_seq += 1
        self._estop_stamp_ns = now_ns
        self._estop_awaiting_evidence = not fresh
        self._node.get_logger().error(
            "sim.estop_ground_truth_snapshot "
            + json.dumps(
                {
                    "stop_seq": self._estop_seq,
                    "stamp_ns": now_ns,
                    **snapshot,
                    "candidate_action_chunks": list(self._candidate_chunks),
                    "collision_evidence": evidence if fresh else None,
                },
                sort_keys=True,
            )
        )
        self._log_initial_configuration_stop(snapshot)

    def _log_initial_configuration_stop(self, snapshot: dict[str, object]) -> None:
        """Name a stop that fired before the robot was ever commanded.

        The snapshot line above records *what* the kernel refused; without this
        one it reads exactly like a mid-task stop, and the 2026-08-22
        ``PickPlaceFridgeShelfToDrawer`` round cost a debugging cycle on a
        policy that had not yet applied a single chunk — the arm was already
        24.7 mm inside the fridge's freezer door at the reset pose. Emitting
        ``sim.estop_initial_configuration`` puts "the scene spawned the robot
        in collision" in the artifacts as its own grep-able line.

        Diagnostics only (CLAUDE.md §1.4): nothing here gates, delays, or
        alters the stop, which is correct and must stand.
        """
        record = initial_configuration_stop_record(
            snapshot,
            stop_seq=self._estop_seq,
            last_action_ns=int(getattr(self._hal, "last_action_ns", 0)),
            candidate_chunks_seen=len(self._candidate_chunks),
        )
        if record is None:
            return
        self._node.get_logger().error(
            "sim.estop_initial_configuration " + json.dumps(record, sort_keys=True)
        )

    def _evidence_voxel(self) -> dict[str, object] | None:
        """The world-voxel cell of the pending stop, located in the live grid.

        A ``safety.collision`` line names the cell only as ``voxel_<n>`` — an
        index into a grid the kernel does not republish. Pairing that index
        with the geometry of the last ``/openral/world_voxels`` message is what
        lets ``voxel_backing_record`` ask MuJoCo what is actually there.
        Returns ``None`` when the stop was not a world-voxel stop, when no grid
        has been seen, or when the evidence is too old to attribute.
        """
        evidence = self._last_collision_evidence
        latest = self._last_voxel_grid
        if evidence is None or latest is None:
            return None
        name = evidence.get("link_b_or_object")
        if not isinstance(name, str) or not name.startswith("voxel_"):
            return None
        index = name.removeprefix("voxel_")
        if not index.isdigit():
            return None
        # The grid the KERNEL held is the one current at the evidence stamp,
        # not the newest one here (#275). Both decodes are recorded so a
        # divergence is a visible fact on the record rather than a silent
        # one-cell error in every `world_xyz` (`grid_decode` in the backing).
        from typing import cast

        evidence_stamp = _grid_stamp_ns(evidence)
        # The kernel's own disclosure first (#275). It names the grid the check
        # ran against, which the stamp proxy can only approximate -- and cannot
        # approximate at all inside one `/clock` tick.
        disclosed = evidence.get("world_grid_origin_m")
        by_origin = (
            grid_with_origin(self._voxel_grid_history, disclosed)
            if isinstance(disclosed, (list, tuple))
            else None
        )
        matched = by_origin or grid_current_at(self._voxel_grid_history, evidence_stamp)
        latest_stamp = (
            _grid_stamp_ns(self._voxel_grid_history[-1]) if self._voxel_grid_history else None
        )
        chosen: Mapping[str, object] = matched if matched is not None else latest
        matched_stamp = None if matched is None else _grid_stamp_ns(matched)
        # The origin tuples are built by `_on_attachment_world_voxels` in this
        # module, three floats each; the cast states that rather than widening
        # the cache's type for one read.
        self._last_grid_decode = {
            "evidence_stamp_ns": evidence_stamp,
            "decode_grid_stamp_ns": matched_stamp,
            "latest_grid_stamp_ns": latest_stamp,
            "decode_is_latest": matched_stamp is None
            or latest_stamp is None
            or matched_stamp == latest_stamp,
            "decode_origin": list(cast("tuple[float, float, float]", chosen["origin"])),
            "latest_origin": list(cast("tuple[float, float, float]", latest["origin"])),
            "resolution_m": float(cast("float", chosen["resolution"])),
            "fallback_to_latest": matched is None,
            # How the grid was chosen. "origin" is the kernel's own disclosure
            # and is exact; "stamp" is the proxy and cannot separate two grids
            # inside one clock tick; "latest" is neither and is a fallback.
            "decode_source": (
                "origin"
                if by_origin is not None
                else ("stamp" if matched is not None else "latest")
            ),
            "kernel_disclosed_origin": list(disclosed)
            if isinstance(disclosed, (list, tuple))
            else None,
            # How many distinct base-frame origins the cached history holds.
            # NOT a count of window shifts: the lattice is world-fixed and the
            # origin is its corner expressed in the moving base frame, so this
            # changes whenever the base moves at all (measured 2026-09-12:
            # fractional-cell steps of 0.05-0.43 on consecutive frames, i.e.
            # base wobble). A real window remap is a WHOLE-cell jump -- read
            # `recent_origins` for that. Zero still rules the hazard out.
            "distinct_origins_in_history": len(
                {
                    tuple(cast("tuple[float, float, float]", g["origin"]))
                    for g in self._voxel_grid_history
                }
            ),
            # The trail itself, newest last, so the per-frame window shift is a
            # number in cells rather than a count. Measured 2026-09-12: the
            # window moved on 24 of 32 frames during a fridge place, so which
            # grid the kernel held inside one publish period decides the cell.
            "recent_origins": [
                [_grid_stamp_ns(g), *cast("tuple[float, float, float]", g["origin"])]
                for g in list(self._voxel_grid_history)[-6:]
            ],
        }
        return {"index": int(index), **{k: v for k, v in chosen.items() if k != "stamp_ns"}}

    def _late_voxel_backing(self) -> dict[str, object] | None:
        """What backs the tripping cell, probed when the evidence arrived late.

        The snapshot is never delayed for the evidence — the sim state must be
        captured at the stop instant — but the *map-side* half of the record is
        derived from that evidence, so a late arrival used to drop it silently.
        Across the 2026-08-26 five-round battery that was 14 of 15 stops: the
        cell the kernel stopped on could not be classified as backed by real
        geometry, by decoration, or by nothing at all, which is the question
        every world-voxel stop turns on.

        Probing here instead is sound for the geometry this record is about.
        The cell is a fixed world position and the fixtures that back it do not
        move; the line reports ``backing_after_snapshot_ns`` so a reader can
        see how long after the stop the probe ran and discount a *moving*
        backing body (a settling payload, the robot itself) accordingly.

        Returns ``None`` when the stop named no voxel, when no grid geometry
        has been seen, or when the HAL is not MuJoCo-backed.
        """
        evidence_voxel = self._evidence_voxel()
        if evidence_voxel is None:
            return None
        handles = getattr(self._hal, "mujoco_handles", lambda: None)()
        if handles is None:
            return None
        model, data = handles
        return self._annotate_preattach(
            voxel_backing_for_cell(
                model,
                data,
                evidence_voxel,
                robot_body_ids=self._depth_self_bodies,
                attached_body_ids=self._depth_excluded_body_ids() - self._depth_self_bodies,
                base_frame_body=self._base_frame_body,
            )
        )

    def _read_joint_state(self) -> Any:
        """The HAL's joint state at the stop, or ``None`` if it cannot be read.

        This is the same vector the kernel seeded ``q_meas`` from (the HAL
        publishes it on ``/joint_states``), so it is the FK seed an offline
        reconstruction of a predicted-horizon stop needs.
        """
        from openral_core.exceptions import ROSError

        read_state = getattr(self._hal, "read_state", None)
        if not callable(read_state):
            return None
        try:
            return read_state()
        except ROSError as exc:  # reason: a stop record must survive a HAL read fault
            self._node.get_logger().warning(f"e-stop snapshot has no joint state: {exc}")
            return None

    def _freeze_preattach_occupancy(self, revision: int) -> None:
        """Snapshot the occupied cells at the instant a payload becomes masked.

        Taken on the masking transition rather than continuously: the question
        (#272) is whether a stop's cell predates THIS grasp, and one frozen set
        answers it without carrying per-cell history for the whole run.

        The snapshot is deliberately taken from the last grid received BEFORE
        the mask is applied, which is the state the payload itself was still
        writing into. A failure here is recorded and never raised -- this is
        diagnostics, and no perception barrier or actuation depends on it.
        """
        grid = self._last_voxel_grid
        occupancy = self._last_voxel_occupancy
        if grid is None or occupancy is None:
            self._preattach_cells = None
            self._preattach_truncated = False
            return
        handles = getattr(self._hal, "mujoco_handles", lambda: None)()
        if handles is None:
            self._preattach_cells = None
            return
        model, data = handles
        import mujoco  # reason: optional sim dep
        import numpy as np

        rot = np.eye(3, dtype=np.float64)
        offset: Any = np.zeros(3, dtype=np.float64)
        if self._base_frame_body is not None:
            body_id = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, self._base_frame_body))
            if body_id >= 0:
                rot = np.asarray(data.xmat[body_id], dtype=np.float64).reshape(3, 3)
                offset = np.asarray(data.xpos[body_id], dtype=np.float64)
        try:
            keys, truncated = occupied_cell_keys(
                occupancy=occupancy,
                grid_origin=grid["origin"],  # type: ignore[arg-type]  # reason: heterogeneous cache
                grid_resolution=float(grid["resolution"]),  # type: ignore[arg-type]  # reason: ditto
                grid_size=grid["size"],  # type: ignore[arg-type]  # reason: ditto
                grid_orientation_xyzw=grid["orientation"],  # type: ignore[arg-type]  # reason: ditto
                base_rot=rot,
                base_offset=offset,
            )
        except (ValueError, TypeError) as exc:
            self._preattach_cells = None
            self._node.get_logger().warning(f"pre-attach occupancy snapshot failed: {exc}")
            return
        self._preattach_cells = keys
        self._preattach_truncated = truncated
        self._preattach_stamp_ns = int(self._node.get_clock().now().nanoseconds)
        self._preattach_revision = int(revision)
        self._node.get_logger().info(
            "sim.preattach_occupancy_frozen "
            + json.dumps(
                {
                    "revision": int(revision),
                    "cells": len(keys),
                    "truncated": truncated,
                    "resolution_m": float(grid["resolution"]),  # type: ignore[arg-type]  # reason: ditto
                    "stamp_ns": self._preattach_stamp_ns,
                },
                sort_keys=True,
            )
        )

    def _annotate_preattach(self, backing: dict[str, object] | None) -> dict[str, object] | None:
        """Add the pre-attach provenance to a backing record, in place."""
        if backing is None:
            return None
        world_xyz = backing.get("world_xyz")
        resolution = backing.get("resolution_m")
        if not isinstance(world_xyz, list) or not isinstance(resolution, (int, float)):
            return backing
        verdict = preattach_verdict(
            world_xyz=world_xyz,
            resolution=float(resolution),
            preattach_keys=self._preattach_cells,
        )
        verdict["truncated"] = self._preattach_truncated
        verdict["attach_revision"] = self._preattach_revision
        verdict["frozen_stamp_ns"] = self._preattach_stamp_ns
        backing["preattach"] = verdict
        if self._last_grid_decode is not None:
            backing["grid_decode"] = dict(self._last_grid_decode)
        return backing

    def _depth_excluded_body_ids(self) -> frozenset[int]:
        """Robot and attached-payload bodies excluded from world perception."""
        read_attached_ids = getattr(self._hal, "read_attached_body_ids", None)
        attached_ids = (
            frozenset(int(body_id) for body_id in read_attached_ids())
            if callable(read_attached_ids)
            else frozenset()
        )
        return self._depth_self_bodies | attached_ids

    def _publish_depth_clouds_from_obs(self) -> None:
        """Publish the HAL's ready clouds in each camera's optical frame, and its RGB-D frames.

        Non-MuJoCo path: the HAL derives each depth camera's ``(N, 3)`` ``base_link``
        cloud from the backend's registered RGB-D frame, coloured per pixel
        (``hal.read_depth_clouds()`` / ``read_depth_cloud_colours()``). Each is expressed
        back in the camera's optical frame (by the frame's own ``optical_in_base``) and
        stamped there, as the MuJoCo clouds are: ``octomap_server`` casts every ray from
        the origin of the cloud's ``frame_id``, so a ``base_link`` cloud cast them from the
        robot base, cleared cells the camera never looked through and never cleared the ones
        it did (issue #418, Spark R27/R32/R33: a pushed banana's old cells, seen through,
        stayed mapped and split its track). A backend that also renders
        the camera's metric depth with its colour (``hal.read_depth_frames()``) gets
        those published as the camera's depth and colour streams
        (``_publish_depth_frame``).
        """
        read = getattr(self._hal, "read_depth_clouds", None)
        clouds = read() if callable(read) else {}
        now = self._node.get_clock().now()
        # Each cloud / RGB-D frame stamped with the time its render shows (issue #361).
        frame_times, sim_now_ns = self._frame_times()
        read_frames = getattr(self._hal, "read_depth_frames", None)
        frames = read_frames() if callable(read_frames) else {}
        read_colours = getattr(self._hal, "read_depth_cloud_colours", None)
        colours = read_colours() if callable(read_colours) and clouds else {}
        if clouds:
            import numpy as np

            from openral_hal.depth_cloud import depth_optical_frame_id, pointcloud2_from_points_xyz

            specs_by_name = {s.name: s for s in self._description.sensors}
            for name, pub in self._depth_pubs.items():
                pts = clouds.get(name)
                if pts is None or pts.size == 0:
                    continue
                frame = frames.get(name)
                if frame is None or name not in specs_by_name:
                    # No camera pose: a base-frame cloud would cast octomap's rays from
                    # the robot base. Publish nothing rather than a wrong map.
                    if name not in self._depth_disabled:
                        self._depth_disabled.add(name)
                        self._node.get_logger().warning(
                            f"depth camera {name!r}: a cloud with no registered frame "
                            "(no optical pose); not publishing it to octomap."
                        )
                    continue
                # Each backend cloud once (by identity; the reference held here keeps
                # the id from being reused): a timer faster than the backend's frames
                # must not feed octomap the same cloud again.
                if self._depth_clouds_published.get(name) is pts:
                    continue
                self._depth_clouds_published[name] = pts
                stamp = self._frame_stamp(now, frame_times.get(name), sim_now_ns)
                # Each point coloured from the pixel it came from, for viewers: the robot
                # self filter strips it from octomap's input and publishes it, robot
                # removed, on /openral/world_cloud/self_filtered_rgb.
                rgb = colours.get(name)
                if rgb is not None and len(rgb) != len(pts):
                    rgb = None
                optical_in_base = np.asarray(frame["optical_in_base"], dtype=np.float32)
                optical_in_base = optical_in_base.reshape(4, 4)
                # float32 throughout (the cloud's own precision, < 1 um off a float64
                # pass): this runs on the HAL's single executor between action ticks.
                pts_optical = (np.asarray(pts, dtype=np.float32) - optical_in_base[:3, 3]) @ (
                    optical_in_base[:3, :3]
                )
                cloud = pointcloud2_from_points_xyz(
                    np.asarray(pts_optical, dtype=np.float32),  # no copy: already float32
                    frame_id=depth_optical_frame_id(specs_by_name[name]),
                    stamp=stamp,
                    rgb=rgb,
                )
                pub.publish(cloud)
                if self._attachment_depth_frames_remaining > 0:
                    # A backend cloud from after the attachment has gone out. On a
                    # backend without body masking (Isaac) it still shows the payload;
                    # the octomap bridge clears that by the attachment's pose, as on
                    # real hardware (#349) — the barrier only needs a fresh cloud.
                    self._record_attachment_depth_frame(
                        stamp_ns=int(stamp.sec) * 1_000_000_000 + int(stamp.nanosec)
                    )
        if not frames:
            return
        specs = {s.name: s for s in self._description.sensors if s.name in self._depth_pubs}
        for name, frame in frames.items():
            spec = specs.get(name)
            if spec is None or self._depth_frames_published.get(name) is frame:
                continue
            self._depth_frames_published[name] = frame
            self._publish_depth_frame(
                name,
                spec,
                frame,
                self._frame_stamp(now, frame_times.get(name), sim_now_ns),
                tf_stamp=self._frame_stamp(now, sim_now_ns, sim_now_ns),
            )

    def _colour_publishers(self, name: str) -> tuple[Any, Any]:
        """The depth camera's colour ``Image`` + ``CameraInfo`` publishers, created once.

        Same QoS as the RGB cameras (RELIABLE / VOLATILE, depth 1), which matches
        both reliable and best-effort subscribers.
        """
        pubs = self._depth_colour_pubs.get(name)
        if pubs is None:
            from rclpy.qos import QoSDurabilityPolicy, QoSProfile, QoSReliabilityPolicy
            from sensor_msgs.msg import CameraInfo
            from sensor_msgs.msg import Image as RosImage

            qos = QoSProfile(
                reliability=QoSReliabilityPolicy.RELIABLE,
                durability=QoSDurabilityPolicy.VOLATILE,
                depth=1,
            )
            pubs = (
                self._node.create_publisher(RosImage, camera_topic(name), qos),
                self._node.create_publisher(
                    CameraInfo, camera_topic(name, CameraTopicKind.CAMERA_INFO), qos
                ),
            )
            self._depth_colour_pubs[name] = pubs
        return pubs

    def _publish_depth_frame(
        self, name: str, spec: Any, frame: Any, stamp: Any, *, tf_stamp: Any
    ) -> None:
        """One backend RGB-D frame → depth + colour ``Image``/``CameraInfo`` and the optical TF.

        The streams a real RGB-D driver publishes (the ZED's ``depth_registered`` +
        ``rgb/color/rect`` pairs), on the camera's canonical topics: the metric
        depth (``32FC1``, ``0.0`` = no return) and its colour from the same render,
        both stamped in ``depth_optical_frame_id(spec)`` with one ``CameraInfo``
        (the backend's own K), and ``base_frame -> <optical frame>`` on /tf from the
        camera's pose as the backend placed it. That is exactly what the vision
        attachment leg (segmenter + HAL bridge) consumes. A frame whose colour does
        not match its depth raster publishes the depth only, warned once.

        ``stamp`` is the time the frame shows; ``tf_stamp`` (the backend state time) stamps
        the optical TF, which the backend measured at the current step, so the TF
        history stays true and a lookup at ``stamp`` finds the pose of that time.
        ``tf_stamp=None`` publishes no TF, and neither does an optical frame latched
        under a manifest mount (``_publish_optical_mount``: a frame has one parent). An
        empty ``rgb`` (the camera has no registered colour) publishes the depth only.
        """
        import numpy as np
        from geometry_msgs.msg import TransformStamped
        from openral_core.geometry import rotation_to_quat_wxyz

        from openral_hal.depth_cloud import (
            camera_info_from_intrinsics,
            depth_image_from_grid,
            depth_optical_frame_id,
        )

        depth = np.asarray(frame["depth"], dtype=np.float32)
        rgb = np.asarray(frame["rgb"], dtype=np.uint8)
        fx, fy, cx, cy = (float(v) for v in np.asarray(frame["k"], dtype=np.float64).reshape(4))
        optical_in_base = np.asarray(frame["optical_in_base"], dtype=np.float64).reshape(4, 4)
        h, w = int(depth.shape[0]), int(depth.shape[1])
        optical = depth_optical_frame_id(spec)
        info = camera_info_from_intrinsics(
            width=w, height=h, fx=fx, fy=fy, cx=cx, cy=cy, frame_id=optical, stamp=stamp
        )
        if (
            self._tf_broadcaster is not None
            and tf_stamp is not None
            and optical not in self._static_optical_frames  # latched under its mount
        ):
            qw, qx, qy, qz = rotation_to_quat_wxyz(optical_in_base[:3, :3])
            tf = TransformStamped()
            tf.header.stamp = tf_stamp
            tf.header.frame_id = getattr(self._description, "base_frame", "base_link")
            tf.child_frame_id = optical
            tf.transform.translation.x = float(optical_in_base[0, 3])
            tf.transform.translation.y = float(optical_in_base[1, 3])
            tf.transform.translation.z = float(optical_in_base[2, 3])
            tf.transform.rotation.x = float(qx)
            tf.transform.rotation.y = float(qy)
            tf.transform.rotation.z = float(qz)
            tf.transform.rotation.w = float(qw)
            self._tf_broadcaster.sendTransform(tf)

        self._depth_image_pubs[name].publish(
            depth_image_from_grid(depth, frame_id=optical, stamp=stamp)
        )
        self._depth_info_pubs[name].publish(info)
        if rgb.shape == (h, w, _RGB_CHANNELS):
            image_pub, info_pub = self._colour_publishers(name)
            image_pub.publish(_rgb8_image(rgb, frame_id=optical, stamp=stamp))
            info_pub.publish(info)
        elif rgb.size and name not in self._depth_colour_mismatch_warned:
            self._depth_colour_mismatch_warned.add(name)
            self._node.get_logger().warning(
                f"depth camera {name!r}: colour {rgb.shape} does not match its depth raster "
                f"{(h, w)}; publishing depth only"
            )

    # -- Viewer --
    def _setup_viewer(self) -> None:
        handles = getattr(self._hal, "mujoco_handles", lambda: None)()
        if not self._viewer_enabled or handles is None:
            return
        model, data = handles
        if sys.platform.startswith("linux") and not glfw_display_usable():
            # Checked up front: without a working display, MuJoCo's GLFW init fails
            # inside C (``mju_error``) and ends the whole process before the ``except``
            # below can turn it into a warning. A DISPLAY that points nowhere (the dev
            # container's default, a stale ``ssh -X``) is as fatal as none (#700 item 7).
            self._node.get_logger().warning(
                "SimSensorBridge: no working display (GLFW cannot open one); viewer "
                "skipped, continuing headless."
            )
            return
        try:
            import mujoco.viewer  # reason: optional dep — robosuite/mujoco ships it

            # Hide both side panels (left settings / right info) so the window
            # shows only the simulation render — the panels are still reachable
            # at runtime via Tab / Shift+Tab.
            self._viewer = mujoco.viewer.launch_passive(
                model, data, show_left_ui=False, show_right_ui=False
            )
            # Mirror RoboCasa's offscreen camera render config: hide geom group 0
            # (the collision shell, which RoboCasa colours dark red by convention)
            # and show group 1 (the textured visual geoms). The passive viewer
            # renders ALL groups by default, so without this the kitchen shows up
            # as a red collision box even though the /camera streams (group 1
            # only) render correctly.
            with contextlib.suppress(Exception):
                self._viewer.opt.geomgroup[0] = 0  # collision — hide
                self._viewer.opt.geomgroup[1] = 1  # visual — show
            # Open the viewer on a 3rd-person scene camera (agentview/top/…),
            # falling back to the base-aligned free camera for camera-less twins.
            self._aim_viewer_camera(model, data)
        except Exception as exc:  # reason: GL/DISPLAY failures are non-fatal (headless)
            self._node.get_logger().warning(
                f"SimSensorBridge: viewer launch failed ({exc!s}); continuing headless. "
                "Common causes: no DISPLAY, MUJOCO_GL=egl (use 'glfw'), missing libglfw/libGL."
            )
            self._viewer = None
            return
        self._viewer_timer = self._node.create_timer(
            1.0 / max(self._viewer_sync_rate_hz, 1.0), self._sync_viewer
        )
        self._node.get_logger().info(
            f"SimSensorBridge: MuJoCo viewer open @ {self._viewer_sync_rate_hz:.1f} Hz."
        )

    def _aim_viewer_camera(self, model: Any, data: Any) -> None:
        """Set the viewer's opening **free-camera** pose (mouse stays live).

        Sets the initial viewpoint via
        ``openral_hal.depth_cloud.initial_viewer_camera`` — eye at the
        authored overview camera (``agentview`` / ``top`` / …) with the orbit
        pivot on the robot base, else the base-aligned default. The camera stays
        ``mjCAMERA_FREE`` so the user can drag to orbit and scroll to zoom; we
        only set the initial view. Best effort: any failure leaves the default.
        """
        if self._viewer is None:
            return
        with contextlib.suppress(Exception):
            import mujoco  # reason: optional sim dep

            from openral_hal.depth_cloud import initial_viewer_camera

            lookat, distance, azimuth, elevation = initial_viewer_camera(
                model=model, data=data, description=getattr(self._hal, "description", None)
            )
            with self._viewer.lock():
                cam = self._viewer.cam
                cam.type = mujoco.mjtCamera.mjCAMERA_FREE
                cam.lookat[:] = lookat
                cam.distance = distance
                cam.azimuth = azimuth
                cam.elevation = elevation

    def _sync_viewer(self) -> None:
        if self._viewer is None:
            return
        try:
            self._viewer.sync()
        except Exception as exc:  # reason: viewer closed by user
            self._node.get_logger().warning(f"viewer sync failed; closing: {exc!s}")
            if self._viewer_timer is not None:
                self._viewer_timer.cancel()
                self._viewer_timer = None
            self._viewer = None

    # -- offscreen cinecam recorder (website-video capture) --
    def _configure_cinecam_camera(self, mujoco: Any, model: Any, data: Any) -> Any:
        """Build the free-camera pose from the viewer default + env overrides.

        Resolves the opening pose via ``initial_viewer_camera``, then applies
        absolute overrides (``OPENRAL_CINECAM_AZ_DEG`` / ``_EL_DEG`` / ``_DIST_M``)
        and deltas (``_AZ_OFFSET_DEG`` / ``_EL_OFFSET_DEG`` / ``_DIST_DELTA_M``),
        resolves the base body for the follow-cam, and snapshots the final pose
        as the baseline for the live ``OPENRAL_CINECAM_TUNE`` deltas.
        """
        import os  # reason: env-gated capture feature

        from openral_hal.depth_cloud import initial_viewer_camera, resolve_base_body_name

        cam = mujoco.MjvCamera()
        lookat, distance, azimuth, elevation = initial_viewer_camera(
            model=model, data=data, description=getattr(self._hal, "description", None)
        )
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.lookat[:] = lookat
        cam.distance = distance
        cam.azimuth = azimuth
        cam.elevation = elevation
        for env_key, attr in (
            ("OPENRAL_CINECAM_AZ_DEG", "azimuth"),
            ("OPENRAL_CINECAM_EL_DEG", "elevation"),
            ("OPENRAL_CINECAM_DIST_M", "distance"),
        ):
            val = os.environ.get(env_key)
            if val:
                setattr(cam, attr, float(val))
        az_off = os.environ.get("OPENRAL_CINECAM_AZ_OFFSET_DEG")
        if az_off:
            cam.azimuth = float(cam.azimuth) + float(az_off)
        el_off = os.environ.get("OPENRAL_CINECAM_EL_OFFSET_DEG")  # +ve = less top-down
        if el_off:
            cam.elevation = float(cam.elevation) + float(el_off)
        dist_delta = os.environ.get("OPENRAL_CINECAM_DIST_DELTA_M")  # -ve = closer
        if dist_delta:
            cam.distance = max(0.3, float(cam.distance) + float(dist_delta))
        self._cinecam_base_body = resolve_base_body_name(
            model, description=getattr(self._hal, "description", None)
        )
        self._cinecam_setup_az = float(cam.azimuth)
        self._cinecam_setup_el = float(cam.elevation)
        self._cinecam_setup_dist = float(cam.distance)
        return cam

    def _setup_cinecam(self) -> None:
        """Render the pulled-back free-camera view to JPGs when OPENRAL_CINECAM_DIR is set.

        Offscreen (EGL) render — robust against the onscreen GLFW viewer being
        unmapped/throttled by the desktop WM. Frame pose matches the viewer
        (``openral_hal.depth_cloud.initial_viewer_camera``); collision shells
        are hidden so RoboCasa textures show. ``OPENRAL_CINECAM_SIZE`` (``WxH``,
        default ``1280x960``) and ``OPENRAL_CINECAM_FPS`` (default ``12``) tune it.
        """
        import os  # reason: env-gated debug/capture feature

        out_dir = os.environ.get("OPENRAL_CINECAM_DIR")
        if not out_dir:
            return
        handles = getattr(self._hal, "mujoco_handles", lambda: None)()
        if handles is None:
            return
        model, data = handles
        try:
            import mujoco  # reason: optional sim dep

            from openral_hal.depth_cloud import apply_robosuite_visual_geomgroups

            size = os.environ.get("OPENRAL_CINECAM_SIZE", "1280x960")
            width, height = (int(v) for v in size.lower().split("x"))
            fps = float(os.environ.get("OPENRAL_CINECAM_FPS", "12"))
            os.makedirs(out_dir, exist_ok=True)
            self._cinecam_out_dir = out_dir
            # The MJCF offscreen framebuffer defaults to 640x480; enlarge it so
            # the cinecam can render at the requested (higher) resolution.
            with contextlib.suppress(Exception):
                model.vis.global_.offwidth = max(int(model.vis.global_.offwidth), width)
                model.vis.global_.offheight = max(int(model.vis.global_.offheight), height)
            try:
                self._cinecam_renderer = mujoco.Renderer(model, height=height, width=width)
            except Exception:  # reason: offscreen framebuffer smaller than request
                width = int(model.vis.global_.offwidth)
                height = int(model.vis.global_.offheight)
                self._cinecam_renderer = mujoco.Renderer(model, height=height, width=width)
            self._cinecam_model = model
            self._cinecam_w = width
            self._cinecam_h = height
            self._cinecam_opt = mujoco.MjvOption()
            apply_robosuite_visual_geomgroups(self._cinecam_opt, model)
            self._cinecam_cam = self._configure_cinecam_camera(mujoco, model, data)
            release_gl_context()
        except Exception as exc:  # reason: GL/render failure is non-fatal
            self._node.get_logger().warning(
                f"SimSensorBridge: cinecam setup failed ({exc!s}); no offscreen capture."
            )
            self._cinecam_renderer = None
            return
        self._cinecam_timer = self._node.create_timer(1.0 / max(fps, 1.0), self._render_cinecam)
        self._node.get_logger().info(
            f"SimSensorBridge: cinecam recording {width}x{height} @ {fps:.0f} Hz → {out_dir}"
        )

    def _render_cinecam(self) -> None:
        if self._cinecam_renderer is None or self._cinecam_cam is None:
            return
        handles = getattr(self._hal, "mujoco_handles", lambda: None)()
        if handles is None:
            return
        model, data = handles
        try:
            import mujoco  # reason: optional sim dep
            from PIL import Image  # reason: optional dep — present in the sim env

            # robosuite rebuilds its sim (a fresh MjModel) on env reset, so the
            # renderer bound to the setup-time model would render a frozen scene.
            # Rebuild it (same size + scene opts) whenever the live model changes.
            if model is not self._cinecam_model:
                with contextlib.suppress(Exception):
                    self._cinecam_renderer.close()
                self._cinecam_renderer = mujoco.Renderer(
                    model, height=self._cinecam_h, width=self._cinecam_w
                )
                from openral_hal.depth_cloud import apply_robosuite_visual_geomgroups

                apply_robosuite_visual_geomgroups(self._cinecam_opt, model)
                self._cinecam_model = model
            # Ensure derived kinematics (geom_xpos) reflect the latest qpos.
            mujoco.mj_forward(model, data)
            # Follow-cam: re-pin lookat to the live base position so a navigating
            # robot stays centred (OPENRAL_CINECAM_FOLLOW=1). Lift the pivot to
            # ~torso height for a nicer frame.
            import os  # reason: env-gated

            if os.environ.get("OPENRAL_CINECAM_FOLLOW") and self._cinecam_base_body:
                bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, self._cinecam_base_body)
                if bid >= 0:
                    self._cinecam_cam.lookat[0] = float(data.xpos[bid][0])
                    self._cinecam_cam.lookat[1] = float(data.xpos[bid][1])
                    self._cinecam_cam.lookat[2] = float(data.xpos[bid][2]) + 0.5
            # Live tuning: re-read "az_delta el_delta dist_delta" from the tune
            # file each tick so framing can be dialed in without a relaunch.
            tune_path = os.environ.get("OPENRAL_CINECAM_TUNE")
            if tune_path and os.path.exists(tune_path):
                with contextlib.suppress(Exception):
                    with open(tune_path) as _tf:
                        parts = _tf.read().split()
                    az_d, el_d, dist_d = (float(parts[0]), float(parts[1]), float(parts[2]))
                    self._cinecam_cam.azimuth = self._cinecam_setup_az + az_d
                    self._cinecam_cam.elevation = self._cinecam_setup_el + el_d
                    self._cinecam_cam.distance = max(0.3, self._cinecam_setup_dist + dist_d)
            self._cinecam_renderer.update_scene(
                data, camera=self._cinecam_cam, scene_option=self._cinecam_opt
            )
            rgb = self._cinecam_renderer.render()
            release_gl_context()  # ``teardown`` may come from another thread
            self._cinecam_frame += 1
            path = f"{self._cinecam_out_dir}/f_{self._cinecam_frame:05d}.jpg"
            Image.fromarray(rgb).save(path, quality=88)
        except Exception as exc:  # reason: a dropped frame must not crash the HAL
            with contextlib.suppress(Exception):
                self._node.get_logger().warning(f"cinecam frame failed: {exc!s}")
