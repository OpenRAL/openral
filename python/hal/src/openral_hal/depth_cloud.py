# SPDX-License-Identifier: Apache-2.0
"""Reusable, robot-agnostic depth-camera → PointCloud2 plumbing.

A deploy-sim HAL node turns each depth ``SensorSpec`` into a
``sensor_msgs/PointCloud2`` that ``octomap_server`` lifts into the OctoMap
feeding the safety kernel's world-collision check. Shared pieces so a node
only wires publishers/timers:

* ``is_depth_sensor`` / ``mjcf_camera_name`` / ``depth_synth_kwargs`` /
  ``depth_optical_frame_id`` — pure SensorSpec adapters (no ROS / MuJoCo import).
* ``camera_optical_tf_to_base`` — camera-optical-frame → base transform
  from the live MuJoCo poses.
* ``points_from_depth_grid`` — back-project a depth raster into an
  ``(N, 3)`` optical-frame cloud (one ray-cast feeds both depth image and
  cloud; see ``openral_hal.sim_sensor_bridge``).
* ``pointcloud2_from_points_xyz`` — pack an ``(N, 3)`` array into a
  ``sensor_msgs/PointCloud2``.
* ``intrinsics_from_camera_info`` / ``resample_mask_nearest`` — real-camera
  image geometry: the driver's live K, and an RGB-resolution mask brought onto
  the depth raster.

Synth: ``openral_sim.backends.depth_camera.synthesize_depth_image``.
"""

from __future__ import annotations

import functools
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import NDArray

if TYPE_CHECKING:
    from openral_core.schemas import IntrinsicsPinhole

# REP-103 optical (x right, y down, z forward) expressed in the MuJoCo
# camera frame (x right, y up, z back): flip y and z.
_OPTICAL_IN_MJCAM = np.diag([1.0, -1.0, -1.0])

# Degenerate eye→lookat distance below which the azimuth/elevation are undefined.
_MIN_EYE_DISTANCE_M = 1e-6

# Deploy-viewer framing on an authored scene camera: lift the orbit pivot off the
# floor onto the robot body, and pull the eye back, so cluttered mobile-manip
# scenes show the whole robot instead of a floor-filling counter close-up.
_VIEWER_LOOKAT_LIFT_M = 0.7
_VIEWER_PULLBACK_M = 2.0

# A CameraInfo K is a row-major 3x3.
_CAMERA_INFO_K_LEN = 9


def is_depth_sensor(spec: Any) -> bool:
    """True when ``spec`` is a depth/point-cloud camera with intrinsics.

    Intrinsics are required to back-project pixels, so a depth ``SensorSpec``
    without them is not usable by the synth and is skipped. The rule itself is
    ``SensorSpec.is_depth_camera``; this is the HAL's name for it.
    """
    return bool(spec.is_depth_camera)


# REP-103 body frame (x forward, y left, z up) -> its optical child (x right,
# y down, z forward): rpy (-pi/2, 0, -pi/2), as an xyzw quaternion.
BODY_TO_OPTICAL_QUAT_XYZW: tuple[float, float, float, float] = (-0.5, 0.5, -0.5, 0.5)


def depth_optical_frame_id(spec: Any) -> str:
    """The optical frame a depth sensor's sim raster, cloud and colour are stamped in.

    A sim depth raster is optical-convention by construction (x right, y down, z
    forward). A sensor whose ``frame_id`` is already an ``*_optical_frame`` keeps
    it; a body-convention ``frame_id`` (a camera *mount* such as the ZED's
    ``zed_camera_link``) gets its REP-103 child ``<frame_id>_optical_frame``,
    which ``SimSensorBridge`` publishes under the mount
    (``BODY_TO_OPTICAL_QUAT_XYZW``). Stamping optical data with the body frame
    rotates every consumer's geometry by 90 degrees about two axes.

    Example:
        >>> from types import SimpleNamespace
        >>> depth_optical_frame_id(SimpleNamespace(frame_id="zed_camera_link"))
        'zed_camera_link_optical_frame'
        >>> depth_optical_frame_id(SimpleNamespace(frame_id="front_depth_optical_frame"))
        'front_depth_optical_frame'
    """
    from openral_core.depth_extrinsic import optical_frame_id

    return optical_frame_id(spec.frame_id)


def mjcf_camera_name(spec: Any) -> str:
    """Resolve the MJCF ``<camera>`` name backing a depth ``SensorSpec``.

    Prefers ``spec.metadata['mjcf_camera']`` (the sim camera name, which can
    differ from the ROS-facing sensor name), falling back to ``spec.name``.
    """
    meta = getattr(spec, "metadata", {}) or {}
    name = meta.get("mjcf_camera")
    if isinstance(name, str) and name:
        return name
    return str(spec.name)


def depth_synth_kwargs(
    spec: Any,
    *,
    max_range_default: float,
    render_size: tuple[int, int] | None = None,
) -> dict[str, Any]:
    """Map a depth ``SensorSpec`` to ``synthesize_depth_pointcloud`` kwargs.

    Pulls width/height/fx/fy/cx/cy from the pinhole intrinsics and the range
    gates from ``range_min_m`` / ``range_max_m`` (falling back to
    ``max_range_default`` when ``range_max_m`` is unset). Ray-cast pinhole
    model: ``(u-cx)/fx, (v-cy)/fy``.

    When ``render_size`` is given (the scene's ``observation_width``/``height``),
    intrinsics are rescaled to it first via ``openral_core.scale_intrinsics_to``
    so the back-projected cloud matches the RGB the env rendered at that
    resolution. ``None`` keeps the manifest's nominal intrinsics.
    """
    from openral_core import scale_intrinsics_to

    intr = spec.intrinsics
    if render_size is not None:
        intr = scale_intrinsics_to(intr, render_size[0], render_size[1])
    return {
        "camera_name": mjcf_camera_name(spec),
        "width": int(intr.width),
        "height": int(intr.height),
        "fx": float(intr.fx),
        "fy": float(intr.fy),
        "cx": float(intr.cx),
        "cy": float(intr.cy),
        "min_range_m": float(spec.range_min_m) if spec.range_min_m is not None else 0.0,
        "max_range_m": (
            float(spec.range_max_m) if spec.range_max_m is not None else float(max_range_default)
        ),
    }


#: Rays per pass a sim depth camera's *declared* resolution is strided to when no
#: explicit stride is set: a 256x256 camera at stride 4, the size the per-pixel
#: ``mj_ray`` cast was budgeted for (#883). A camera cast at a larger render size
#: keeps the stride, so it casts more.
DEPTH_RAY_BUDGET = 4096


def depth_cast_stride(
    width: int, height: int, *, override: int = 0, ray_budget: int = DEPTH_RAY_BUDGET
) -> int:
    """The pixel stride a sim depth camera of ``width`` x ``height`` casts at.

    ``override`` > 0 (``--hal depth_pixel_stride=``) wins. Otherwise the smallest
    stride whose strided raster (``ceil(width/s) * ceil(height/s)`` rays) fits
    ``ray_budget``, so the cast cost follows the sensor's declared resolution:
    a 1920x1080 camera casts about as many rays as a 256x256 one at stride 4.

    Example:
        >>> depth_cast_stride(256, 256)
        4
        >>> depth_cast_stride(1920, 1080)
        23
        >>> depth_cast_stride(1920, 1080, override=4)
        4
    """
    if override > 0:
        return int(override)
    stride = 1
    while -(-width // stride) * -(-height // stride) > ray_budget:
        stride += 1
    return stride


def robot_self_body_ids(model: Any, sim_joint_names: Any) -> frozenset[int]:
    """Resolve the robot's own MJCF body ids, for depth self-filtering.

    Returns every body whose name shares a prefix (first ``_``-delimited
    token) with one of the robot's ``sim_joint_name``s — e.g. ``mobilebase0``
    / ``robot0`` / ``gripper0`` in a robosuite/RoboCasa scene — plus every
    descendant of those matched roots (needed because robosuite names some
    nested arm bodies generically).

    Why: without this a base-mounted depth camera voxelises the robot's own
    arm into the world map and the kernel's world-collision check flags it
    against itself.
    """
    import mujoco  # reason: defer optional sim dep

    prefixes = {n.split("_", 1)[0] for n in sim_joint_names if n}
    if not prefixes:
        return frozenset()
    out: set[int] = set()
    for i in range(int(model.nbody)):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, i)
        if name and name.split("_", 1)[0] in prefixes:
            out.add(i)
    # MuJoCo body ids are parent-before-child. Include generic / unnamed
    # descendants below any matched robot root without pulling in sibling
    # kitchen fixtures.
    for i in range(1, int(model.nbody)):
        if int(model.body_parentid[i]) in out:
            out.add(i)
    return frozenset(out)


def resolve_base_body_name(model: Any, *, description: Any = None) -> str | None:
    """Resolve the MJCF body backing a robot's ``base_frame``, or ``None``.

    When a ``RobotDescription`` is given, derives ``<prefix>_base`` from the
    first base joint's prefix first, then tries these bare names in order,
    returning the first that exists in ``model``:

    * ``mobilebase0_base`` — real mobile base of a robosuite/RoboCasa mobile
      manipulator. Tried before ``robot0_base``: in those composed scenes
      ``robot0_base`` is a placeholder mount at a fixed offset (e.g.
      ``(10, 10, 0)``), so locking onto it frames empty space.
    * ``base`` — synthetic / single-body twins.
    * ``robot0_base`` — fixed-arm robosuite (LIBERO etc.), where it *is* the base.
    * ``base_link`` — generic fallback.

    Returns ``None`` when no candidate exists, so callers (e.g. the viewer
    camera) can fall back to the model bounds.
    """
    import mujoco  # reason: defer optional sim dep
    from openral_core import extract_base_sim_joint_names

    candidates: list[str] = []
    if description is not None:
        base_names = extract_base_sim_joint_names(description)
        if base_names:
            first = base_names[0]
            prefix = first.split("_joint_")[0] if "_joint_" in first else ""
            if prefix:
                candidates.append(f"{prefix}_base")
    candidates += ["mobilebase0_base", "base", "robot0_base", "base_link"]
    for name in candidates:
        if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name) >= 0:
            return name
    return None


def resolve_base_frame_body_name(model: Any, *, description: Any = None) -> str | None:
    """Resolve the MJCF body whose pose the robot's ``base_frame`` TF carries.

    Not always ``resolve_base_body_name`` (ADR-0095). That resolves the
    chassis *root* — the right anchor for the depth self-filter's
    ``mj_multiRay`` body-exclude and the viewer's follow camera. This resolves
    the body ``base_frame`` denotes on ``/tf``, which any extrinsic published
    as ``base_frame -> <child>`` must be measured against. Tries
    ``<prefix>_support`` first, then falls back to
    ``resolve_base_body_name``'s chassis candidates. Fixed-base arms
    (LIBERO franka, ur5e, …) have no ``_support`` body and resolve unchanged.

    Why they differ: on robosuite/RoboCasa mobile manipulators, OmronMobileBase
    stacks a geomless ground-level root (``mobilebase0_base``, world z 0) under
    a 0.70 m pedestal whose top plate (``mobilebase0_support``) carries the arm
    and cameras. ``base_link`` on ``/tf`` is that pedestal top —
    ``MobileBaseBridge`` publishes
    ``odom -> base_link`` from ``base_pose_6dof()`` (RoboCasa's
    ``robot0_base_pos``, z = 0.70 m), the convention the pi05 / rldx / XR-1
    state assemblers were trained against. Measuring against the ground-level
    root instead put the depth cloud, the OctoMap and the kernel's world-voxel
    grid 0.70 m out for every TF consumer.

    Returns ``None`` when no candidate body is present.
    """
    import mujoco  # reason: defer optional sim dep
    from openral_core import extract_base_sim_joint_names

    if description is not None:
        base_names = extract_base_sim_joint_names(description)
        if base_names:
            first = base_names[0]
            prefix = first.split("_joint_")[0] if "_joint_" in first else ""
            mount = f"{prefix}_support"
            if prefix and mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, mount) >= 0:
                return mount
    return resolve_base_body_name(model, description=description)


# Substrings of a 3rd-person "workspace overview" camera, preference order:
# robosuite/RoboCasa robot0_agentview_*, gym-aloha top, then frontview/front.
# `top` ranks above bare `front` so aloha picks its top-down overview over
# `front_close`. Matched case-insensitively against model camera names.
_VIEWER_CAMERA_PREFS: tuple[str, ...] = ("agentview", "top", "frontview", "front")


def preferred_viewer_camera_id(
    model: Any, *, prefer: tuple[str, ...] = _VIEWER_CAMERA_PREFS
) -> int:
    """Pick a named MJCF camera for the viewer to open on; ``-1`` if none.

    Returns the id of the first camera whose name contains a ``prefer``
    substring, else the first declared camera, else ``-1`` (caller falls back
    to ``base_aligned_free_camera``).

    Why: scene cameras are authored to frame the action, avoiding the free
    orbit camera's occlusion in cluttered scenes (a base-centred orbit in a
    RoboCasa kitchen ends up staring at a wall).

    Example:
        >>> import mujoco
        >>> m = mujoco.MjModel.from_xml_string(
        ...     "<mujoco><worldbody>"
        ...     "<camera name='robot0_eye_in_hand'/><camera name='robot0_agentview_left'/>"
        ...     "<body name='b'><geom type='box' size='.1 .1 .1'/></body>"
        ...     "</worldbody></mujoco>"
        ... )
        >>> cid = preferred_viewer_camera_id(m)
        >>> mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_CAMERA, cid)
        'robot0_agentview_left'
    """
    import mujoco  # reason: defer optional sim dep

    ncam = int(model.ncam)
    if ncam == 0:
        return -1
    names = [
        (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_CAMERA, i) or "").lower() for i in range(ncam)
    ]
    for pref in prefer:
        for i, name in enumerate(names):
            if pref in name:
                return i
    return 0  # any authored camera beats the occlusion-prone free orbit


def apply_robosuite_visual_geomgroups(opt: Any, model: Any) -> bool:
    """Hide collision shells in a robosuite/RoboCasa model so textures show.

    Sets ``opt.geomgroup`` to hide group 0 (collision) and show group 1
    (textured visual). Gated on a robosuite signature — a ``robot0_`` /
    ``gripper0_`` / ``mobilebase0_`` body, or an ``agentview`` / ``frontview``
    camera — not on geom counts, since gym/dm_control scenes (gym-aloha) put
    their *visual* geoms in group 0. Returns ``True`` when it acted.

    Why: robosuite/RoboCasa's offscreen renderer shows only group 1, but
    ``mujoco.viewer`` shows every group by default, so the viewer otherwise
    looks like a flat-coloured collision box.
    """
    import mujoco  # reason: defer optional sim dep

    prefixes = ("robot0_", "gripper0_", "mobilebase0_")
    is_robosuite = any(
        (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, i) or "").startswith(prefixes)
        for i in range(int(model.nbody))
    ) or any(
        sig in (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_CAMERA, i) or "")
        for i in range(int(model.ncam))
        for sig in ("agentview", "frontview")
    )
    if not is_robosuite:
        return False
    opt.geomgroup[0] = 0  # collision shells — hide
    opt.geomgroup[1] = 1  # textured visual geoms — show
    return True


def base_aligned_free_camera(
    *,
    model: Any,
    data: Any,
    base_body_name: str | None = None,
    azimuth_offset_deg: float = 135.0,
    elevation_deg: float = -25.0,
    distance_scale: float = 2.0,
    max_distance_m: float = 3.5,
) -> tuple[tuple[float, float, float], float, float, float]:
    """Free-camera framing centred on the robot base, aligned to its frame.

    Points the camera at the base body's world origin (``lookat`` = base
    position) and offsets the azimuth by the base frame's world yaw, so the
    opening view is framed the same relative to the robot's forward (+X) axis
    regardless of world placement.

    Why: MuJoCo's world frame is immutable and the orbit camera's
    azimuth/elevation are world-relative, so the viewer cannot be re-rooted
    onto ``base_link``.

    Args:
        model: Live ``mujoco.MjModel``.
        data: Live ``mujoco.MjData`` (read for the base body's current pose).
        base_body_name: MJCF body backing the robot's ``base_frame``. When
            ``None`` or absent, falls back to ``model.stat.center`` with no
            yaw offset.
        azimuth_offset_deg: Bearing of the camera relative to the base +X axis.
            Only used as the fallback when a scene has no authored camera (see
            ``preferred_viewer_camera_id``).
        elevation_deg: Camera elevation (negative looks down).
        distance_scale: Orbit distance as a multiple of ``model.stat.extent``.
        max_distance_m: Hard cap on the orbit distance, since ``model.stat.extent``
            is the whole-model bound (a RoboCasa kitchen is ~20 m across) and
            would otherwise shrink the robot to a speck; small scenes (a
            tabletop ~1-2 m) stay below the cap.

    Returns:
        ``(lookat_xyz, distance, azimuth_deg, elevation_deg)``.

    Example:
        >>> import mujoco
        >>> m = mujoco.MjModel.from_xml_string(
        ...     "<mujoco><worldbody><body name='base'>"
        ...     "<geom type='box' size='.1 .1 .1'/></body></worldbody></mujoco>"
        ... )
        >>> d = mujoco.MjData(m)
        >>> mujoco.mj_forward(m, d)
        >>> lookat, dist, az, el = base_aligned_free_camera(model=m, data=d, base_body_name="base")
        >>> lookat
        (0.0, 0.0, 0.0)
        >>> round(az, 1)
        135.0
    """
    import mujoco  # reason: defer optional sim dep

    extent = float(getattr(model.stat, "extent", 1.0)) or 1.0
    distance = min(extent * float(distance_scale), float(max_distance_m))

    bid = -1
    if base_body_name:
        bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, base_body_name)
    if bid < 0:
        center = np.asarray(model.stat.center, dtype=np.float64)
        return (
            (float(center[0]), float(center[1]), float(center[2])),
            distance,
            float(azimuth_offset_deg),
            float(elevation_deg),
        )

    base_pos = np.asarray(data.xpos[bid], dtype=np.float64)
    rot_world_base = np.asarray(data.xmat[bid], dtype=np.float64).reshape(3, 3)
    base_yaw_deg = float(np.degrees(np.arctan2(rot_world_base[1, 0], rot_world_base[0, 0])))
    return (
        (float(base_pos[0]), float(base_pos[1]), float(base_pos[2])),
        distance,
        base_yaw_deg + float(azimuth_offset_deg),
        float(elevation_deg),
    )


def initial_viewer_camera(
    *, model: Any, data: Any, description: Any = None
) -> tuple[tuple[float, float, float], float, float, float]:
    """Opening **free-camera** pose for the viewer ``(lookat, distance, az, el)``.

    The viewer always uses a *free* camera (``mjCAMERA_FREE``, not
    ``mjCAMERA_FIXED``) so the user keeps mouse control (drag to orbit, scroll
    to zoom); this only sets the initial viewpoint. When the scene ships an
    authored overview camera (``preferred_viewer_camera_id``), the eye is
    placed at that camera's world position with the orbit pivot on the robot
    base, so the opening view matches the authored vantage while staying
    interactive. Otherwise falls back to ``base_aligned_free_camera``.

    MuJoCo places the eye at ``lookat - distance · f`` where the unit forward
    ``f = (cos el cos az, cos el sin az, sin el)``; the returned tuple recovers
    it via ``distance = ‖lookat - eye‖``, ``azimuth = atan2(fy, fx)``,
    ``elevation = asin(fz)``.
    """
    import mujoco  # reason: defer optional sim dep

    base_body = resolve_base_body_name(model, description=description)
    cam_id = preferred_viewer_camera_id(model)
    if cam_id >= 0:
        eye = np.asarray(data.cam_xpos[cam_id], dtype=np.float64)
        bid = (
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, base_body)
            if base_body is not None
            else -1
        )
        lookat = (
            np.asarray(data.xpos[bid], dtype=np.float64)
            if bid >= 0
            else np.asarray(model.stat.center, dtype=np.float64)
        )
        forward = lookat - eye
        distance = float(np.linalg.norm(forward))
        if distance > _MIN_EYE_DISTANCE_M:
            forward /= distance
            azimuth = float(np.degrees(np.arctan2(forward[1], forward[0])))
            elevation = float(np.degrees(np.arcsin(np.clip(forward[2], -1.0, 1.0))))
            # Frame the robot *body* (not the floor its base sits on) and pull the
            # eye back so cluttered deploy scenes (RoboCasa) show the whole robot
            # rather than a floor-filling close-up of the authored counter cam.
            lookat = lookat + np.array([0.0, 0.0, _VIEWER_LOOKAT_LIFT_M])
            distance += _VIEWER_PULLBACK_M
            return (
                (float(lookat[0]), float(lookat[1]), float(lookat[2])),
                distance,
                azimuth,
                elevation,
            )
    return base_aligned_free_camera(model=model, data=data, base_body_name=base_body)


def camera_optical_tf_to_base(
    *,
    model: Any,
    data: Any,
    camera_name: str,
    base_body_name: str,
) -> tuple[tuple[float, float, float], tuple[float, float, float, float]]:
    """Live transform of a camera's optical frame, expressed in the base body.

    Returns ``(translation_xyz, quaternion_xyzw)`` mapping the camera optical
    frame (REP-103) into ``base_body_name``'s frame, so a node can broadcast
    ``base_frame -> <camera>_optical_frame`` from the current MuJoCo poses and
    octomap_server can resolve the published cloud.

    Args:
        model: Live ``mujoco.MjModel``.
        data: Live ``mujoco.MjData``.
        camera_name: MJCF camera name.
        base_body_name: MJCF body whose frame the robot's ``base_frame`` tracks.

    Raises:
        ROSConfigError: camera or base body absent from the model.
    """
    import mujoco  # reason: defer optional sim dep
    from openral_core.exceptions import ROSConfigError  # reason: defer core import

    cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, camera_name)
    if cam_id < 0:
        raise ROSConfigError(f"camera {camera_name!r} not found in the MuJoCo model.")
    base_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, base_body_name)
    if base_id < 0:
        raise ROSConfigError(f"base body {base_body_name!r} not found in the MuJoCo model.")

    cam_pos = np.asarray(data.cam_xpos[cam_id], dtype=np.float64)
    rot_world_cam = np.asarray(data.cam_xmat[cam_id], dtype=np.float64).reshape(3, 3)
    base_pos = np.asarray(data.xpos[base_id], dtype=np.float64)
    rot_world_base = np.asarray(data.xmat[base_id], dtype=np.float64).reshape(3, 3)

    rot_world_opt = rot_world_cam @ _OPTICAL_IN_MJCAM
    rot_base_world = rot_world_base.T
    translation = rot_base_world @ (cam_pos - base_pos)
    rot_base_opt = np.ascontiguousarray(rot_base_world @ rot_world_opt)

    quat_wxyz = np.zeros(4, dtype=np.float64)
    mujoco.mju_mat2Quat(quat_wxyz, rot_base_opt.ravel())
    qw, qx, qy, qz = (float(v) for v in quat_wxyz)
    return (
        (float(translation[0]), float(translation[1]), float(translation[2])),
        (qx, qy, qz, qw),
    )


def pointcloud2_from_points_xyz(
    points: NDArray[np.float32],
    *,
    frame_id: str,
    stamp: Any = None,
    rgb: NDArray[np.uint8] | None = None,
) -> Any:
    """Pack an ``(N, 3)`` float32 array into a ``sensor_msgs/PointCloud2``.

    The cloud is an unordered list (``height=1``, ``width=N``) of XYZ float32
    points — the standard layout octomap_server's ``cloud_in`` expects. With
    ``rgb`` each point also carries the PCL ``rgb`` field (``0x00RRGGBB`` in a
    float32), which viewers (Foxglove, RViz) colour by; consumers that read only
    ``x``/``y``/``z`` are unaffected.

    Args:
        points: ``(N, 3)`` float32 array of XYZ in the ``frame_id`` frame.
        frame_id: tf2 frame the points live in (the camera optical frame).
        stamp: ``builtin_interfaces/Time`` for the header; ``None`` leaves the
            default (zero) stamp — callers normally pass ``node.get_clock().now()``.
        rgb: optional ``(N, 3)`` uint8 colour per point.
    """
    from sensor_msgs.msg import PointCloud2, PointField  # reason: defer ROS dep

    pts = np.ascontiguousarray(points, dtype="<f4")
    n = int(pts.shape[0])

    msg = PointCloud2()
    msg.header.frame_id = frame_id
    if stamp is not None:
        msg.header.stamp = stamp
    msg.height = 1
    msg.width = n
    msg.fields = [
        PointField(name="x", offset=0, datatype=PointField.FLOAT32, count=1),
        PointField(name="y", offset=4, datatype=PointField.FLOAT32, count=1),
        PointField(name="z", offset=8, datatype=PointField.FLOAT32, count=1),
    ]
    if rgb is not None:
        c = np.asarray(rgb, dtype=np.uint32).reshape(n, 3)
        packed = ((c[:, 0] << 16) | (c[:, 1] << 8) | c[:, 2]).astype("<u4")
        msg.fields.append(PointField(name="rgb", offset=12, datatype=PointField.FLOAT32, count=1))
        pts = np.hstack([pts.reshape(n, 3), packed.view("<f4").reshape(n, 1)])
    msg.is_bigendian = False
    msg.point_step = 4 * len(msg.fields)
    msg.row_step = msg.point_step * n
    msg.data = pts.reshape(-1).tobytes()
    msg.is_dense = True
    return msg


@functools.lru_cache(maxsize=16)
def _pixel_rays(
    height: int, width: int, fx: float, fy: float, cx: float, cy: float
) -> NDArray[np.float32]:
    """``(H, W, 3)`` optical-frame rays ``((u - cx) / fx, (v - cy) / fy, 1)``, read-only.

    Example:
        >>> _pixel_rays(1, 2, 4.0, 4.0, 1.0, 0.5)[0].tolist()
        [[-0.25, -0.125, 1.0], [0.0, -0.125, 1.0]]
    """
    rays = np.empty((height, width, 3), dtype=np.float32)
    rays[..., 0] = ((np.arange(width, dtype=np.float64) - cx) / fx)[None, :]
    rays[..., 1] = ((np.arange(height, dtype=np.float64) - cy) / fy)[:, None]
    rays[..., 2] = 1.0
    rays.flags.writeable = False
    return rays


def cloud_from_depth_frame(
    depth: NDArray[np.float32],
    rgb: NDArray[np.uint8],
    k: NDArray[np.float64],
    optical_in_base: NDArray[np.float64],
    *,
    max_planar_range_m: float | None = None,
) -> tuple[NDArray[np.float32], NDArray[np.uint8] | None]:
    """A registered RGB-D frame as a ``base_frame`` cloud with each point's own colour.

    Back-projects every measured pixel (``depth > 0``) through ``k`` =
    ``[fx, fy, cx, cy]`` (``points_from_depth_grid``, REP-103 optical), moves the
    points into the base frame by ``optical_in_base``, and colours each from the
    pixel it came from, so no point is re-projected. ``max_planar_range_m`` keeps
    points whose base-frame XY distance is within it (the depth sensor's range).
    The colours are ``None`` when ``rgb`` is not an ``(H, W, 3)`` raster of the
    depth's size.

    Example:
        >>> depth = np.array([[0.0, 2.0], [1.0, 0.0]], dtype=np.float32)
        >>> rgb = np.zeros((2, 2, 3), dtype=np.uint8)
        >>> rgb[0, 1] = (255, 0, 0)
        >>> pts, col = cloud_from_depth_frame(depth, rgb, np.array([1.0, 1.0, 0.0, 0.0]), np.eye(4))
        >>> pts.tolist(), col.tolist()
        ([[2.0, 0.0, 2.0], [0.0, 1.0, 1.0]], [[255, 0, 0], [0, 0, 0]])
        >>> cloud_from_depth_frame(
        ...     depth, rgb, np.array([1.0, 1.0, 0.0, 0.0]), np.eye(4), max_planar_range_m=1.5
        ... )[0].tolist()
        [[0.0, 1.0, 1.0]]
    """
    grid = np.asarray(depth, dtype=np.float32)
    fx, fy, cx, cy = (float(v) for v in np.asarray(k, dtype=np.float64).reshape(4))
    # The pinhole ray of every pixel, as points_from_depth_grid lifts them, cached per
    # raster size and K (a camera's never change): the per-frame cost is one gather by
    # flat pixel index, a scale and one matrix product, in float32 (the cloud's own
    # precision). Flat indices, not a boolean mask over the (H, W, 3) rays: the same
    # points, ~30 % faster, and the colours and range filter reuse the same indices.
    z = grid.reshape(-1)
    idx = np.flatnonzero(z > 0.0)
    pts_opt = _pixel_rays(grid.shape[0], grid.shape[1], fx, fy, cx, cy).reshape(-1, 3)[idx]
    pts_opt *= z[idx, None]
    pose = np.asarray(optical_in_base, dtype=np.float64).reshape(4, 4)
    pts = pts_opt @ pose[:3, :3].T.astype(np.float32)
    pts += pose[:3, 3].astype(np.float32)
    if max_planar_range_m is not None:
        keep = pts[:, 0] ** 2 + pts[:, 1] ** 2 <= float(max_planar_range_m) ** 2
        pts = pts[keep]
        idx = idx[keep]
    colour_raster = np.asarray(rgb)
    colours: NDArray[np.uint8] | None = None
    if colour_raster.ndim == 3 and colour_raster.shape[:2] == grid.shape:  # noqa: PLR2004  # reason: (H, W, C)
        # The same row-major pixel order as the points.
        flat_rgb = colour_raster.reshape(-1, colour_raster.shape[2])
        colours = np.ascontiguousarray(flat_rgb[idx, :3], dtype=np.uint8)
    return pts, colours


def depth_image_from_grid(
    depth: NDArray[np.float32],
    *,
    frame_id: str,
    stamp: Any = None,
) -> Any:
    """Pack an ``(H, W)`` metric-depth raster into a ``32FC1 sensor_msgs/Image``.

    The dense, organised depth image nvblox's projective depth integrator
    consumes — produced by
    ``openral_sim.backends.depth_camera.synthesize_depth_image``. Pixels are
    perpendicular optical-Z metres, ``0.0`` = no measurement (nvblox skips them).

    Args:
        depth: ``(H, W)`` float32 depth raster in metres (optical-Z).
        frame_id: tf2 frame the image lives in (the camera optical frame); must
            match the companion ``CameraInfo``.
        stamp: ``builtin_interfaces/Time`` header stamp; ``None`` leaves zero.
    """
    from sensor_msgs.msg import Image  # reason: defer ROS dep

    grid = np.ascontiguousarray(depth, dtype="<f4")
    h, w = int(grid.shape[0]), int(grid.shape[1])

    msg = Image()
    msg.header.frame_id = frame_id
    if stamp is not None:
        msg.header.stamp = stamp
    msg.height = h
    msg.width = w
    msg.encoding = "32FC1"
    msg.is_bigendian = 0
    msg.step = 4 * w
    msg.data = grid.reshape(-1).tobytes()
    return msg


def points_from_depth_grid(
    depth: NDArray[np.float32],
    *,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    clearing: NDArray[np.bool_] | None = None,
    max_range_m: float | None = None,
) -> NDArray[np.float32]:
    """Back-project an ``(H, W)`` metric-depth raster into an ``(N, 3)`` cloud.

    The inverse of the pinhole projection the depth synth casts: a pixel
    ``(col, row)`` holding perpendicular optical-Z ``z`` becomes
    ``((col - cx) / fx · z, (row - cy) / fy · z, z)`` in the camera optical
    frame (REP-103). Pixels reading exactly ``0.0`` (the "no measurement"
    sentinel) are dropped.

    ``clearing`` marks pixels whose only return was a self-filtered body (own
    link, an acknowledged payload): no depth, but the ray behind is free, so
    a ``max_range_m`` endpoint is emitted there, letting OctoMap clear
    occluded cells instead of leaving them frozen. Passing the mask
    ``openral_sim.backends.depth_camera.synthesize_depth_frame`` returns
    reproduces what
    ``synthesize_depth_pointcloud``
    would cast separately, from one ray-cast — one cast per camera per frame
    instead of two (depth image + cloud).

    Args:
        depth: ``(H, W)`` float32 depth raster in metres (optical-Z), ``0.0``
            where there is no measurement — i.e. what
            ``openral_sim.backends.depth_camera.synthesize_depth_image``
            returns and ``depth_image_from_grid`` packs.
        fx: Focal length x **of this raster** (pixels) — for a strided synth the
            stride-scaled value, the same one the companion ``CameraInfo``
            advertises (see ``camera_info_from_intrinsics``).
        fy: Focal length y of this raster (pixels).
        cx: Principal point x of this raster (pixels).
        cy: Principal point y of this raster (pixels).
        clearing: ``(H, W)`` bool mask of self-filtered rays with no farther
            surface, from
            ``openral_sim.backends.depth_camera.synthesize_depth_frame``.
            ``None`` (the default) emits measured returns only.
        max_range_m: Euclidean range the clearing endpoints are placed at.
            Required when ``clearing`` marks any pixel.

    Returns:
        ``(N, 3)`` float32 XYZ in the camera optical frame, row-major in pixel
        order; ``(0, 3)`` when no pixel is measured or cleared.

    Raises:
        ROSConfigError: ``clearing`` marks a pixel but ``max_range_m`` is unset,
            or its shape disagrees with ``depth``.

    Example:
        >>> import numpy as np
        >>> # (1, 2) raster: pixel (row 0, col 0) has no measurement.
        >>> grid = np.array([[0.0, 2.0]], dtype=np.float32)
        >>> points_from_depth_grid(grid, fx=4.0, fy=4.0, cx=1.0, cy=0.5).tolist()
        [[0.0, -0.25, 2.0]]
        >>> # …and now pixel (0, 0) is the robot's own arm: free to 4 m.
        >>> free = np.array([[True, False]])
        >>> [
        ...     [round(v, 4) for v in p]
        ...     for p in points_from_depth_grid(
        ...         grid, fx=4.0, fy=4.0, cx=1.0, cy=0.5, clearing=free, max_range_m=4.0
        ...     ).tolist()
        ... ]
        [[-0.9631, -0.4815, 3.8523], [0.0, -0.25, 2.0]]
    """
    from openral_core.exceptions import ROSConfigError  # reason: defer core import

    grid = np.asarray(depth, dtype=np.float32)
    measured = grid > 0.0
    if clearing is None:
        selected = measured
    else:
        free = np.asarray(clearing, dtype=np.bool_)
        if free.shape != grid.shape:
            raise ROSConfigError(
                f"clearing mask {free.shape} does not match the depth raster {grid.shape}."
            )
        if free.any() and max_range_m is None:
            raise ROSConfigError(
                "points_from_depth_grid needs max_range_m to place the self-filter's "
                "clearing endpoints; pass the same value the cast used."
            )
        selected = measured | free
    rows, cols = np.nonzero(selected)  # row-major order: matches the ray order
    if rows.size == 0:
        return np.zeros((0, 3), dtype=np.float32)
    # Pinhole ray through each selected pixel, in the camera optical frame.
    ray = np.empty((rows.size, 3), dtype=np.float64)
    ray[:, 0] = (cols.astype(np.float64) - cx) / fx
    ray[:, 1] = (rows.astype(np.float64) - cy) / fy
    ray[:, 2] = 1.0
    # Measured pixels scale the ray by optical-Z; cleared pixels are placed at
    # max_range along the UNIT ray, exactly as the cloud synth does.
    z = grid[rows, cols].astype(np.float64)
    points = ray * z[:, None]
    if clearing is not None:
        free_sel = np.asarray(clearing, dtype=np.bool_)[rows, cols] & ~measured[rows, cols]
        if np.any(free_sel):
            unit = ray[free_sel] / np.linalg.norm(ray[free_sel], axis=1, keepdims=True)
            points[free_sel] = unit * float(max_range_m)  # type: ignore[arg-type]  # reason: guarded above
    return points.astype(np.float32)


def depth_grid_from_image(msg: Any) -> NDArray[np.float64]:
    """Decode a ``sensor_msgs/Image`` depth frame into an ``(H, W)`` metre raster.

    The inverse of ``depth_image_from_grid``, and the reader half the HAL's
    vision attachment bridge needs: on real hardware the wrist depth arrives
    from a camera driver, not from the simulator that produced it here. Both
    REP-118 depth encodings are accepted, because both are shipped by drivers
    OpenRAL already supports (``openral_sensors.realsense`` /
    ``openral_sensors.luxonis`` publish ``16UC1``; the sim bridge and
    ``depth_provider_node`` publish ``32FC1``).

    Args:
        msg: A ``sensor_msgs/Image`` with encoding ``32FC1`` (metres) or
            ``16UC1`` (millimetres, the RealSense/OAK-D convention).

    Returns:
        An ``(H, W)`` float64 raster in **metres**. ``0`` stays ``0`` — the
        REP-118 "no measurement" value, which every consumer here treats as
        invalid depth rather than as a surface at the optical centre.

    Raises:
        ROSConfigError: On an unsupported encoding, or a payload whose length
            does not match ``height * width``.
    """
    from openral_core.exceptions import ROSConfigError

    height, width = int(msg.height), int(msg.width)
    encoding = str(msg.encoding)
    if encoding == "32FC1":
        dtype: str = "<f4"
        scale = 1.0
    elif encoding == "16UC1":
        dtype, scale = "<u2", 1e-3
    else:
        raise ROSConfigError(
            f"depth_grid_from_image: unsupported depth encoding {encoding!r}; "
            "expected '32FC1' (metres) or '16UC1' (millimetres)."
        )
    flat = np.frombuffer(bytes(msg.data), dtype=dtype)
    if flat.size != height * width:
        raise ROSConfigError(
            f"depth_grid_from_image: {encoding} payload has {flat.size} samples "
            f"for a {height}x{width} frame."
        )
    return np.asarray(flat, dtype=np.float64).reshape(height, width) * scale


def camera_info_from_intrinsics(
    *,
    width: int,
    height: int,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    frame_id: str,
    stamp: Any = None,
    distortion_model: str = "plumb_bob",
    d: Sequence[float] = (),
) -> Any:
    """Build a ``sensor_msgs/CameraInfo`` for a synthesised image.

    The intrinsics are those of the **rasterised** image — for a strided depth
    synth (``openral_sim.backends.depth_camera.synthesize_depth_image``) the
    caller passes the stride-scaled values (``fx / stride`` … ``cy / stride``,
    ``width``/``height`` = the strided raster dims) so the model is consistent
    with the image nvblox receives.

    Distortion defaults to zero (``plumb_bob``, ``D = [0,0,0,0,0]``) — the MuJoCo
    pinhole ray-cast has no lens distortion; a renderer with a lens (Isaac) passes its
    ``distortion_model`` and ``d`` (``IntrinsicsPinhole`` naming; ``none`` becomes a
    zero ``plumb_bob``). Identity rectification ``R`` and a ``P`` that mirrors ``K``
    (no stereo baseline).

    Args:
        width: Rasterised image width (pixels).
        height: Rasterised image height (pixels).
        fx: Focal length x of the rasterised image (pixels).
        fy: Focal length y of the rasterised image (pixels).
        cx: Principal point x of the rasterised image (pixels).
        cy: Principal point y of the rasterised image (pixels).
        frame_id: tf2 frame; must match the companion image.
        stamp: ``builtin_interfaces/Time`` header stamp; ``None`` leaves zero.
        distortion_model: REP-104 model name (``plumb_bob``, ``rational_polynomial``,
            ``equidistant``) or ``none``.
        d: The model's coefficients; empty = all zero.
    """
    from sensor_msgs.msg import CameraInfo  # reason: defer ROS dep

    msg = CameraInfo()
    msg.header.frame_id = frame_id
    if stamp is not None:
        msg.header.stamp = stamp
    msg.height = int(height)
    msg.width = int(width)
    if distortion_model == "none":
        distortion_model, d = "plumb_bob", ()
    if not d:
        # Zero coefficients keep the model: an equidistant (fisheye) lens is not pinhole.
        d = [0.0] * {"equidistant": 4, "rational_polynomial": 8}.get(distortion_model, 5)
    msg.distortion_model = distortion_model
    msg.d = [float(v) for v in d]
    msg.k = [fx, 0.0, cx, 0.0, fy, cy, 0.0, 0.0, 1.0]
    msg.r = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
    msg.p = [fx, 0.0, cx, 0.0, 0.0, fy, cy, 0.0, 0.0, 0.0, 1.0, 0.0]
    return msg


def intrinsics_from_camera_info(msg: Any) -> IntrinsicsPinhole:
    """Read pinhole intrinsics back out of a ``sensor_msgs/CameraInfo``.

    The inverse of :func:`camera_info_from_intrinsics`: ``fx = k[0]``,
    ``fy = k[4]``, ``cx = k[2]``, ``cy = k[5]``, plus ``width``/``height``.
    Duck-typed, so it takes the real ROS message or anything shaped like it.
    This is how a consumer projects through the camera driver's **live**
    calibration instead of a manifest's nominal ``SensorSpec.intrinsics`` —
    on the OpenArm Thor cell the ZED Mini publishes fx = fy = 1498.18 where
    the manifest declares 960 (2026-10-02). Distortion is not carried over:
    the driver's rectified streams publish none.

    Args:
        msg: A ``sensor_msgs/CameraInfo`` (or duck-typed equivalent).

    Returns:
        The intrinsics at the message's own ``width`` x ``height``.

    Raises:
        ROSConfigError: ``k`` is absent or not nine values, a focal length is
            not positive, or the resolution is zero — an uncalibrated
            ``CameraInfo`` (the all-zero default) must never become a pinhole.

    Example:
        >>> from types import SimpleNamespace
        >>> info = SimpleNamespace(
        ...     width=1920,
        ...     height=1080,
        ...     k=[1498.18, 0.0, 936.11, 0.0, 1498.18, 541.81, 0.0, 0.0, 1.0],
        ... )
        >>> k = intrinsics_from_camera_info(info)
        >>> (k.width, k.fx, k.cx, k.cy)
        (1920, 1498.18, 936.11, 541.81)
    """
    from openral_core.exceptions import ROSConfigError  # reason: defer core import
    from openral_core.schemas import IntrinsicsPinhole  # reason: defer core import

    raw_k = getattr(msg, "k", None)  # a numpy array on a real rclpy message
    k = [] if raw_k is None else [float(v) for v in raw_k]
    width = int(getattr(msg, "width", 0) or 0)
    height = int(getattr(msg, "height", 0) or 0)
    if len(k) != _CAMERA_INFO_K_LEN or k[0] <= 0.0 or k[4] <= 0.0 or width <= 0 or height <= 0:
        raise ROSConfigError(
            f"intrinsics_from_camera_info: uncalibrated CameraInfo (k={k}, "
            f"{width}x{height}); the camera driver published no usable K."
        )
    return IntrinsicsPinhole(width=width, height=height, fx=k[0], fy=k[4], cx=k[2], cy=k[5])


def resample_mask_nearest(mask: NDArray[np.bool_], shape: tuple[int, int]) -> NDArray[np.bool_]:
    """Resample a boolean mask to ``shape`` by nearest neighbour on pixel centres.

    Brings a mask segmented on a camera's RGB stream onto that camera's depth
    raster when the two publish at different resolutions of the same view
    (the ZED Mini: RGB at native resolution, depth at ``pub_resolution``).
    Destination pixel ``(r, c)`` samples source pixel
    ``floor((r + 0.5) * H_src / H_dst)``, ``floor((c + 0.5) * W_src / W_dst)`` —
    centre-to-centre, so a 2x downsample neither shifts the mask by half a
    pixel nor favours one edge.

    Args:
        mask: ``(H_src, W_src)`` boolean mask.
        shape: Target ``(H_dst, W_dst)``.

    Returns:
        ``(H_dst, W_dst)`` boolean mask.

    Raises:
        ROSConfigError: ``mask`` is not 2-D, ``shape`` is not positive, or the
            two aspect ratios differ by more than 1 % — that is a different
            crop, not a different resolution, and no resample can align it.

    Example:
        >>> import numpy as np
        >>> m = np.zeros((4, 4), dtype=bool)
        >>> m[2:, 2:] = True
        >>> resample_mask_nearest(m, (2, 2)).tolist()
        [[False, False], [False, True]]
    """
    from openral_core.exceptions import ROSConfigError  # reason: defer core import

    src = np.asarray(mask, dtype=bool)
    h_dst, w_dst = int(shape[0]), int(shape[1])
    if src.ndim != 2 or h_dst <= 0 or w_dst <= 0:  # noqa: PLR2004 — reason: a mask is 2-D
        raise ROSConfigError(
            f"resample_mask_nearest: need a 2-D mask and a positive shape; "
            f"got {src.shape} -> {(h_dst, w_dst)}."
        )
    h_src, w_src = src.shape
    sy, sx = h_src / h_dst, w_src / w_dst
    if abs(sy - sx) > 0.01 * max(sy, sx):
        raise ROSConfigError(
            f"resample_mask_nearest: aspect mismatch {src.shape} -> {(h_dst, w_dst)}; "
            "the mask and the target are different crops, not different resolutions."
        )
    rows = np.minimum(((np.arange(h_dst) + 0.5) * sy).astype(np.intp), h_src - 1)
    cols = np.minimum(((np.arange(w_dst) + 0.5) * sx).astype(np.intp), w_src - 1)
    return np.asarray(src[np.ix_(rows, cols)], dtype=np.bool_)
