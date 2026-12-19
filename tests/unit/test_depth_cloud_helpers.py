# SPDX-License-Identifier: Apache-2.0
"""Unit coverage for the reusable depth-cloud HAL helpers.

These are the robot-agnostic pieces a deploy-sim HAL node uses to turn a
depth ``SensorSpec`` into a ``sensor_msgs/PointCloud2`` for octomap_server:

* `is_depth_sensor` / `mjcf_camera_name` / `depth_synth_kwargs` — pure
  SensorSpec adapters (no ROS, no MuJoCo).
* `camera_optical_tf_to_base` — the live camera-optical-frame → base TF,
  ray-cast-free, against a real `mujoco.MjModel`.
* `pointcloud2_from_points_xyz` — packs an (N,3) array into PointCloud2
  (needs `sensor_msgs`; skipped when ROS isn't on the path).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import numpy.typing as npt
import pytest
from openral_core.schemas import IntrinsicsPinhole, SensorSpec
from openral_hal.depth_cloud import (
    camera_optical_tf_to_base,
    depth_synth_kwargs,
    is_depth_sensor,
    mjcf_camera_name,
)


def _depth_spec() -> SensorSpec:
    return SensorSpec(
        name="front_depth",
        modality="depth",
        frame_id="front_depth_optical_frame",
        rate_hz=10.0,
        intrinsics=IntrinsicsPinhole(width=64, height=48, fx=40.0, fy=40.0, cx=32.0, cy=24.0),
        range_min_m=0.2,
        range_max_m=4.0,
        metadata={"mjcf_camera": "robot0_agentview_left"},
    )


def test_is_depth_sensor_discriminates_modality() -> None:
    assert is_depth_sensor(_depth_spec()) is True
    rgb = SensorSpec(name="cam", modality="rgb", frame_id="f", rate_hz=20.0)
    assert is_depth_sensor(rgb) is False
    # depth modality but no intrinsics → cannot back-project → not usable.
    no_intr = SensorSpec(name="d", modality="depth", frame_id="f", rate_hz=10.0)
    assert is_depth_sensor(no_intr) is False


def test_mjcf_camera_name_prefers_metadata_then_falls_back_to_name() -> None:
    assert mjcf_camera_name(_depth_spec()) == "robot0_agentview_left"
    bare = SensorSpec(
        name="head_depth",
        modality="depth",
        frame_id="f",
        rate_hz=10.0,
        intrinsics=IntrinsicsPinhole(width=8, height=8, fx=4.0, fy=4.0, cx=4.0, cy=4.0),
    )
    assert mjcf_camera_name(bare) == "head_depth"


def test_depth_synth_kwargs_extracts_intrinsics_and_ranges() -> None:
    kw = depth_synth_kwargs(_depth_spec(), max_range_default=8.0)
    assert kw["camera_name"] == "robot0_agentview_left"
    assert kw["width"] == 64
    assert kw["height"] == 48
    assert kw["fx"] == 40.0
    assert kw["cy"] == 24.0
    assert kw["min_range_m"] == 0.2
    assert kw["max_range_m"] == 4.0  # from range_max_m, not the default


def test_depth_synth_kwargs_uses_default_when_range_absent() -> None:
    spec = SensorSpec(
        name="d",
        modality="depth",
        frame_id="f",
        rate_hz=10.0,
        intrinsics=IntrinsicsPinhole(width=8, height=8, fx=4.0, fy=4.0, cx=4.0, cy=4.0),
    )
    kw = depth_synth_kwargs(spec, max_range_default=5.0)
    assert kw["max_range_m"] == 5.0
    assert kw["min_range_m"] == 0.0


# ── live camera-optical → base TF (real MuJoCo, no GL) ────────────────────

_TF_MJCF = """
<mujoco model="cam_tf_test">
  <worldbody>
    <body name="base" pos="1 0 0">
      <geom type="box" size="0.1 0.1 0.1"/>
    </body>
    <camera name="depth0" pos="0 0 0"/>
  </worldbody>
</mujoco>
"""


def test_camera_optical_tf_to_base_translation_and_orientation() -> None:
    mujoco = pytest.importorskip("mujoco")
    model = mujoco.MjModel.from_xml_string(_TF_MJCF)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)

    xyz, quat_xyzw = camera_optical_tf_to_base(
        model=model, data=data, camera_name="depth0", base_body_name="base"
    )
    # Camera at world origin, base body at (1,0,0): optical origin expressed
    # in the base frame is (-1, 0, 0).
    assert np.allclose(xyz, [-1.0, 0.0, 0.0], atol=1e-6)
    # Default MuJoCo camera looks down world -Z; optical→base rotation is a
    # 180° flip about x (REP-103 optical y/z vs MuJoCo cam y/z) → quat
    # (x=1, y=0, z=0, w=0).
    q = np.asarray(quat_xyzw, dtype=float)
    q *= np.sign(q[0]) or 1.0  # fix sign ambiguity for the assert
    assert np.allclose(q, [1.0, 0.0, 0.0, 0.0], atol=1e-6)


# ── base body resolution (real MuJoCo, no GL) ─────────────────────────────


def test_resolve_base_body_name_prefers_existing_candidates() -> None:
    mujoco = pytest.importorskip("mujoco")
    from openral_hal.depth_cloud import resolve_base_body_name

    # Fixed-arm robosuite naming: only ``robot0_base`` exists.
    robosuite = mujoco.MjModel.from_xml_string(
        "<mujoco><worldbody><body name='robot0_base'>"
        "<geom type='box' size='.1 .1 .1'/></body></worldbody></mujoco>"
    )
    assert resolve_base_body_name(robosuite) == "robot0_base"

    # Synthetic twin: bare ``base`` wins over the later candidates.
    synthetic = mujoco.MjModel.from_xml_string(
        "<mujoco><worldbody>"
        "<body name='base'><geom type='box' size='.1 .1 .1'/></body>"
        "<body name='robot0_base'><geom type='box' size='.1 .1 .1'/></body>"
        "</worldbody></mujoco>"
    )
    assert resolve_base_body_name(synthetic) == "base"


def test_resolve_base_body_name_prefers_mobile_base_over_robot0_placeholder() -> None:
    mujoco = pytest.importorskip("mujoco")
    from openral_hal.depth_cloud import resolve_base_body_name

    # RoboCasa mobile-manipulator naming: both bodies exist, but robot0_base is
    # a placeholder mount left at a fixed offset; mobilebase0_base is the real
    # base. The mobile base must win (else the viewer frames empty space).
    model = mujoco.MjModel.from_xml_string(
        "<mujoco><worldbody>"
        "<body name='robot0_base' pos='10 10 0'><geom type='box' size='.1 .1 .1'/></body>"
        "<body name='mobilebase0_base' pos='0 0 0'><geom type='box' size='.1 .1 .1'/></body>"
        "</worldbody></mujoco>"
    )
    assert resolve_base_body_name(model) == "mobilebase0_base"


def test_resolve_base_body_name_returns_none_when_absent() -> None:
    mujoco = pytest.importorskip("mujoco")
    from openral_hal.depth_cloud import resolve_base_body_name

    model = mujoco.MjModel.from_xml_string(
        "<mujoco><worldbody><body name='counter_top'>"
        "<geom type='box' size='.1 .1 .1'/></body></worldbody></mujoco>"
    )
    assert resolve_base_body_name(model) is None


# ── robosuite collision-geom hiding (real MuJoCo, no GL) ──────────────────


def test_apply_robosuite_visual_geomgroups_hides_collision_for_robosuite() -> None:
    mujoco = pytest.importorskip("mujoco")
    from openral_hal.depth_cloud import apply_robosuite_visual_geomgroups

    # Robosuite signature: a robot0_-prefixed body → hide group 0, show group 1.
    robosuite = mujoco.MjModel.from_xml_string(
        "<mujoco><worldbody><body name='robot0_base'>"
        "<geom type='box' size='.1 .1 .1'/></body></worldbody></mujoco>"
    )
    opt = mujoco.MjvOption()
    opt.geomgroup[0] = 1
    acted = apply_robosuite_visual_geomgroups(opt, robosuite)
    assert acted is True
    assert opt.geomgroup[0] == 0  # collision hidden
    assert opt.geomgroup[1] == 1  # visual shown


def test_apply_robosuite_visual_geomgroups_detects_via_agentview_camera() -> None:
    mujoco = pytest.importorskip("mujoco")
    from openral_hal.depth_cloud import apply_robosuite_visual_geomgroups

    # Custom robosuite composition without a robot0_ body, but with an agentview
    # camera (the robosuite signature) → still hide collision.
    model = mujoco.MjModel.from_xml_string(
        "<mujoco><worldbody><camera name='agentview'/>"
        "<body name='openarm_root'><geom type='box' size='.1 .1 .1'/></body></worldbody></mujoco>"
    )
    opt = mujoco.MjvOption()
    assert apply_robosuite_visual_geomgroups(opt, model) is True
    assert opt.geomgroup[0] == 0


def test_apply_robosuite_visual_geomgroups_noop_for_dm_control() -> None:
    mujoco = pytest.importorskip("mujoco")
    from openral_hal.depth_cloud import apply_robosuite_visual_geomgroups

    # No robosuite naming (à la gym-aloha, whose VISUAL geoms live in group 0):
    # must NOT touch geomgroup, else those visuals get blanked.
    dm = mujoco.MjModel.from_xml_string(
        "<mujoco><worldbody><body name='vx300s_left/base_link'>"
        "<geom type='box' size='.1 .1 .1' group='0'/></body></worldbody></mujoco>"
    )
    opt = mujoco.MjvOption()
    opt.geomgroup[0] = 1
    acted = apply_robosuite_visual_geomgroups(opt, dm)
    assert acted is False
    assert opt.geomgroup[0] == 1  # untouched → group-0 visuals stay visible


# ── preferred viewer camera selection (real MuJoCo, no GL) ────────────────


def test_preferred_viewer_camera_prefers_agentview() -> None:
    mujoco = pytest.importorskip("mujoco")
    from openral_hal.depth_cloud import preferred_viewer_camera_id

    model = mujoco.MjModel.from_xml_string(
        "<mujoco><worldbody>"
        "<camera name='robot0_eye_in_hand'/>"
        "<camera name='robot0_agentview_left'/>"
        "<camera name='robot0_agentview_right'/>"
        "<body name='b'><geom type='box' size='.1 .1 .1'/></body>"
        "</worldbody></mujoco>"
    )
    cid = preferred_viewer_camera_id(model)
    assert mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_CAMERA, cid) == "robot0_agentview_left"


def test_preferred_viewer_camera_picks_top_over_front_close_for_aloha() -> None:
    mujoco = pytest.importorskip("mujoco")
    from openral_hal.depth_cloud import preferred_viewer_camera_id

    # gym-aloha's real camera set: the top-down overview must win over the
    # ``front_close`` zoom (``top`` is ranked above bare ``front``).
    model = mujoco.MjModel.from_xml_string(
        "<mujoco><worldbody>"
        "<camera name='left_pillar'/><camera name='right_pillar'/>"
        "<camera name='top'/><camera name='angle'/><camera name='front_close'/>"
        "<camera name='left_wrist'/><camera name='right_wrist'/>"
        "<body name='b'><geom type='box' size='.1 .1 .1'/></body>"
        "</worldbody></mujoco>"
    )
    cid = preferred_viewer_camera_id(model)
    assert mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_CAMERA, cid) == "top"


def test_preferred_viewer_camera_falls_back_to_first_then_none() -> None:
    mujoco = pytest.importorskip("mujoco")
    from openral_hal.depth_cloud import preferred_viewer_camera_id

    # No overview cam → first authored camera (e.g. a wrist cam) still beats free orbit.
    wrist_only = mujoco.MjModel.from_xml_string(
        "<mujoco><worldbody><camera name='robot0_eye_in_hand'/>"
        "<body name='b'><geom type='box' size='.1 .1 .1'/></body></worldbody></mujoco>"
    )
    assert preferred_viewer_camera_id(wrist_only) == 0

    # No cameras at all → -1, so the caller uses the base-aligned free camera.
    no_cam = mujoco.MjModel.from_xml_string(
        "<mujoco><worldbody><body name='b'>"
        "<geom type='box' size='.1 .1 .1'/></body></worldbody></mujoco>"
    )
    assert preferred_viewer_camera_id(no_cam) == -1


# ── initial viewer camera (free-cam pose from a scene camera) ─────────────


def test_initial_viewer_camera_places_free_eye_at_scene_camera() -> None:
    mujoco = pytest.importorskip("mujoco")
    from openral_hal.depth_cloud import (
        _VIEWER_LOOKAT_LIFT_M,
        _VIEWER_PULLBACK_M,
        initial_viewer_camera,
    )

    # base at origin; an agentview camera at (2, 0, 1.5). initial_viewer_camera
    # opens looking from the authored camera's direction, but applies the
    # deploy-video framing (commit 5e3cd084): the orbit pivot is lifted off the
    # base by _VIEWER_LOOKAT_LIFT_M and the eye pulled back by _VIEWER_PULLBACK_M
    # so cluttered scenes show the whole robot, not a floor-filling close-up.
    model = mujoco.MjModel.from_xml_string(
        "<mujoco><worldbody>"
        "<body name='base'><geom type='box' size='.1 .1 .1'/></body>"
        "<camera name='robot0_agentview_left' pos='2 0 1.5'/>"
        "</worldbody></mujoco>"
    )
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)

    lookat, dist, az, el = initial_viewer_camera(model=model, data=data)
    # Pivot = base ([0,0,0]) lifted by the framing constant.
    assert np.allclose(lookat, [0.0, 0.0, _VIEWER_LOOKAT_LIFT_M], atol=1e-6)
    # The camera→base ray has length 2.5 (‖(2,0,1.5)‖); the opening distance pulls
    # the eye back by the pullback constant beyond it.
    assert dist == pytest.approx(2.5 + _VIEWER_PULLBACK_M, abs=1e-5)
    # The lift/pullback don't rotate the view: az/el still point camera→base.
    f = np.array(
        [
            np.cos(np.radians(el)) * np.cos(np.radians(az)),
            np.cos(np.radians(el)) * np.sin(np.radians(az)),
            np.sin(np.radians(el)),
        ]
    )
    assert np.allclose(f, [-0.8, 0.0, -0.6], atol=1e-5)  # unit camera→base ray


def test_initial_viewer_camera_falls_back_to_base_aligned_without_cameras() -> None:
    mujoco = pytest.importorskip("mujoco")
    from openral_hal.depth_cloud import base_aligned_free_camera, initial_viewer_camera

    model = mujoco.MjModel.from_xml_string(
        "<mujoco><worldbody><body name='base'>"
        "<geom type='box' size='.1 .1 .1'/></body></worldbody></mujoco>"
    )
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    # No cameras → identical to the base-aligned fallback.
    assert initial_viewer_camera(model=model, data=data) == base_aligned_free_camera(
        model=model, data=data, base_body_name="base"
    )


# ── base-aligned free camera (real MuJoCo, no GL) ─────────────────────────

_CAM_MJCF = """
<mujoco model="base_cam_test">
  <worldbody>
    <body name="base" pos="0 0 0">
      <geom type="box" size="0.1 0.1 0.1"/>
    </body>
  </worldbody>
</mujoco>
"""

# A base translated to (2, 3, 0) and yawed 90° about world +Z.
_CAM_MJCF_YAWED = """
<mujoco model="base_cam_yaw_test">
  <worldbody>
    <body name="base" pos="2 3 0" euler="0 0 90">
      <geom type="box" size="0.1 0.1 0.1"/>
    </body>
  </worldbody>
</mujoco>
"""


def test_base_aligned_free_camera_centres_and_aligns_at_origin() -> None:
    mujoco = pytest.importorskip("mujoco")
    from openral_hal.depth_cloud import base_aligned_free_camera

    model = mujoco.MjModel.from_xml_string(_CAM_MJCF)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)

    lookat, distance, azimuth, elevation = base_aligned_free_camera(
        model=model, data=data, base_body_name="base"
    )
    # Base at the world origin, identity orientation → lookat is the origin,
    # azimuth is the bare offset (no yaw), distance scales with model extent.
    assert np.allclose(lookat, [0.0, 0.0, 0.0], atol=1e-6)
    assert azimuth == pytest.approx(135.0)
    assert elevation == pytest.approx(-25.0)
    assert distance == pytest.approx(float(model.stat.extent) * 2.0)  # small scene < cap


def test_base_aligned_free_camera_tracks_position_and_yaw() -> None:
    mujoco = pytest.importorskip("mujoco")
    from openral_hal.depth_cloud import base_aligned_free_camera

    model = mujoco.MjModel.from_xml_string(_CAM_MJCF_YAWED)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)

    lookat, _distance, azimuth, _elevation = base_aligned_free_camera(
        model=model, data=data, base_body_name="base", azimuth_offset_deg=135.0
    )
    # lookat follows the base origin; azimuth is offset by the base's 90° yaw so
    # the framing stays identical relative to the robot's own forward axis.
    assert np.allclose(lookat, [2.0, 3.0, 0.0], atol=1e-6)
    assert azimuth == pytest.approx(225.0, abs=1e-4)


def test_base_aligned_free_camera_caps_distance_for_large_scenes() -> None:
    mujoco = pytest.importorskip("mujoco")
    from openral_hal.depth_cloud import base_aligned_free_camera

    # A ~20 m-wide composed scene (à la a RoboCasa kitchen): the base body sits
    # at one end while model.stat.extent reflects the whole room.
    big = mujoco.MjModel.from_xml_string(
        "<mujoco><worldbody>"
        "<body name='base' pos='0 -5 0'><geom type='box' size='.1 .1 .1'/></body>"
        "<geom name='far_wall' type='box' pos='10 10 0' size='0.1 5 3'/>"
        "</worldbody></mujoco>"
    )
    data = mujoco.MjData(big)
    mujoco.mj_forward(big, data)
    assert float(big.stat.extent) * 2.0 > 3.5  # extent-based distance would blow past the cap
    _lookat, distance, _az, _el = base_aligned_free_camera(
        model=big, data=data, base_body_name="base", max_distance_m=3.5
    )
    # Capped so the robot stays screen-filling instead of a speck 40 m away.
    assert distance == pytest.approx(3.5)


def test_base_aligned_free_camera_falls_back_when_base_absent() -> None:
    mujoco = pytest.importorskip("mujoco")
    from openral_hal.depth_cloud import base_aligned_free_camera

    model = mujoco.MjModel.from_xml_string(_CAM_MJCF)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)

    # Unknown / None base body → centre on the model, no yaw offset, still safe.
    lookat, distance, azimuth, _elevation = base_aligned_free_camera(
        model=model, data=data, base_body_name="does_not_exist"
    )
    assert np.allclose(lookat, np.asarray(model.stat.center), atol=1e-6)
    assert azimuth == pytest.approx(135.0)
    assert distance > 0.0

    none_lookat, _d, none_az, _e = base_aligned_free_camera(
        model=model, data=data, base_body_name=None
    )
    assert np.allclose(none_lookat, np.asarray(model.stat.center), atol=1e-6)
    assert none_az == pytest.approx(135.0)


def test_robot_self_body_ids_matches_prefixes() -> None:
    mujoco = pytest.importorskip("mujoco")
    from openral_hal.depth_cloud import robot_self_body_ids

    xml = """
    <mujoco model="self_bodies">
      <worldbody>
        <body name="robot0_link1">
          <geom type="box" size="0.1 0.1 0.1"/>
          <body name="generic_forearm">
            <geom type="capsule" size="0.03 0.1"/>
          </body>
        </body>
        <body name="mobilebase0_base"><geom type="box" size="0.1 0.1 0.1"/></body>
        <body name="counter_top"><geom type="box" size="0.1 0.1 0.1"/></body>
      </worldbody>
    </mujoco>
    """
    model = mujoco.MjModel.from_xml_string(xml)
    # sim_joint_names like robosuite/robocasa emits.
    ids = robot_self_body_ids(model, ["robot0_joint1", "mobilebase0_joint_mobile_forward"])
    names = {mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, i) for i in ids}
    assert "robot0_link1" in names
    assert "generic_forearm" in names
    assert "mobilebase0_base" in names
    assert "counter_top" not in names  # kitchen fixture stays in the world map
    assert robot_self_body_ids(model, []) == frozenset()


def test_camera_optical_tf_unknown_camera_raises() -> None:
    mujoco = pytest.importorskip("mujoco")
    from openral_core.exceptions import ROSConfigError

    model = mujoco.MjModel.from_xml_string(_TF_MJCF)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    with pytest.raises(ROSConfigError):
        camera_optical_tf_to_base(
            model=model, data=data, camera_name="missing", base_body_name="base"
        )


# ── PointCloud2 packing (needs sensor_msgs) ──────────────────────────────


def test_pointcloud2_from_points_xyz_packs_fields() -> None:
    pytest.importorskip("sensor_msgs")
    from openral_hal.depth_cloud import pointcloud2_from_points_xyz

    points = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=np.float32)
    msg = pointcloud2_from_points_xyz(points, frame_id="cam_optical", stamp=None)
    assert msg.header.frame_id == "cam_optical"
    assert msg.height == 1
    assert msg.width == 2
    assert msg.point_step == 12  # 3 × float32
    assert msg.row_step == 24
    assert msg.is_dense is True
    assert [f.name for f in msg.fields] == ["x", "y", "z"]
    # Round-trip the raw buffer back to floats.
    flat = np.frombuffer(bytes(msg.data), dtype=np.float32)
    assert np.allclose(flat, points.ravel())


def test_depth_image_from_grid_packs_32fc1() -> None:
    pytest.importorskip("sensor_msgs")
    from openral_hal.depth_cloud import depth_image_from_grid

    grid = np.array([[1.0, 2.0, 0.0], [3.0, 0.0, 4.5]], dtype=np.float32)  # (H=2, W=3)
    msg = depth_image_from_grid(grid, frame_id="front_depth_optical_frame", stamp=None)
    assert msg.header.frame_id == "front_depth_optical_frame"
    assert msg.encoding == "32FC1"
    assert (msg.height, msg.width) == (2, 3)
    assert msg.step == 4 * 3  # float32 row
    assert msg.is_bigendian == 0
    # Round-trip the raw buffer back to the grid (row-major, 0.0 sentinels kept).
    flat = np.frombuffer(bytes(msg.data), dtype="<f4")
    assert np.allclose(flat, grid.ravel())


# ── raster → cloud back-projection (pure numpy, no ROS / MuJoCo) ─────────


def test_points_from_depth_grid_back_projects_pinhole() -> None:
    """``(col-cx)/fx·z, (row-cy)/fy·z, z`` per non-zero pixel, row-major."""
    from openral_hal.depth_cloud import points_from_depth_grid

    # (H=2, W=3) raster; the (row 1, col 1) pixel has no measurement.
    grid = np.array([[1.0, 2.0, 3.0], [4.0, 0.0, 6.0]], dtype=np.float32)
    fx = fy = 4.0
    cx, cy = 1.0, 0.5
    points = points_from_depth_grid(grid, fx=fx, fy=fy, cx=cx, cy=cy)

    assert points.dtype == np.float32
    # 5 non-zero pixels, in row-major order, the 0.0 sentinel dropped.
    expected = np.array(
        [
            [(c - cx) / fx * grid[r, c], (r - cy) / fy * grid[r, c], grid[r, c]]
            for r in range(2)
            for c in range(3)
            if grid[r, c] != 0.0
        ],
        dtype=np.float32,
    )
    assert points.shape == (5, 3)
    assert np.allclose(points, expected)


def test_points_from_depth_grid_all_zero_is_empty() -> None:
    """An all-sentinel raster (nothing in range) yields an empty ``(0, 3)`` cloud."""
    from openral_hal.depth_cloud import points_from_depth_grid

    grid = np.zeros((4, 5), dtype=np.float32)
    points = points_from_depth_grid(grid, fx=8.0, fy=8.0, cx=2.5, cy=2.0)
    assert points.shape == (0, 3)
    assert points.dtype == np.float32


def test_camera_info_from_intrinsics_builds_pinhole() -> None:
    pytest.importorskip("sensor_msgs")
    from openral_hal.depth_cloud import camera_info_from_intrinsics

    info = camera_info_from_intrinsics(
        width=64,
        height=48,
        fx=40.0,
        fy=41.0,
        cx=32.0,
        cy=24.0,
        frame_id="front_depth_optical_frame",
        stamp=None,
    )
    assert info.header.frame_id == "front_depth_optical_frame"
    assert (info.width, info.height) == (64, 48)
    assert info.distortion_model == "plumb_bob"
    assert list(info.d) == [0.0, 0.0, 0.0, 0.0, 0.0]
    # K = [fx 0 cx; 0 fy cy; 0 0 1]
    assert list(info.k) == [40.0, 0.0, 32.0, 0.0, 41.0, 24.0, 0.0, 0.0, 1.0]
    # P mirrors K (no stereo baseline), R = identity.
    assert list(info.p) == [40.0, 0.0, 32.0, 0.0, 0.0, 41.0, 24.0, 0.0, 0.0, 0.0, 1.0, 0.0]
    assert list(info.r) == [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]


# ── real-camera image geometry: live CameraInfo K, RGB mask → depth raster ─

# The ZED Mini's K as its driver published it on the OpenArm Thor cell
# (2026-10-02, /zed/zed_node/rgb/color/rect/camera_info and .../depth/camera_info,
# both 1920x1080, frame zed_left_camera_frame_optical). The manifest's head_zed
# declares the nominal fx = fy = 960, cx = 960, cy = 540.
_ZED_THOR_K = (1498.18, 1498.18, 936.11, 541.81)
_ZED_OPTICAL = "zed_left_camera_frame_optical"


def _openarm_head_zed() -> SensorSpec:
    from openral_core import RobotDescription

    desc = RobotDescription.from_yaml("robots/openarm/robot.yaml")
    return next(s for s in desc.sensors if s.name == "head_zed")


def test_intrinsics_from_camera_info_inverts_the_builder_on_the_real_head_zed() -> None:
    pytest.importorskip("sensor_msgs")
    from openral_hal.depth_cloud import camera_info_from_intrinsics, intrinsics_from_camera_info

    nominal = _openarm_head_zed().intrinsics
    assert nominal is not None
    info = camera_info_from_intrinsics(
        width=nominal.width,
        height=nominal.height,
        fx=nominal.fx,
        fy=nominal.fy,
        cx=nominal.cx,
        cy=nominal.cy,
        frame_id=_ZED_OPTICAL,
    )
    back = intrinsics_from_camera_info(info)
    assert (back.width, back.height, back.fx, back.fy, back.cx, back.cy) == (
        nominal.width,
        nominal.height,
        nominal.fx,
        nominal.fy,
        nominal.cx,
        nominal.cy,
    )


def test_intrinsics_from_camera_info_reads_the_measured_zed_k() -> None:
    sensor_msgs = pytest.importorskip("sensor_msgs.msg")
    from openral_hal.depth_cloud import intrinsics_from_camera_info

    fx, fy, cx, cy = _ZED_THOR_K
    info = sensor_msgs.CameraInfo()
    info.header.frame_id = _ZED_OPTICAL
    info.width, info.height = 1920, 1080
    info.k = [fx, 0.0, cx, 0.0, fy, cy, 0.0, 0.0, 1.0]
    k = intrinsics_from_camera_info(info)
    assert (k.width, k.height, k.fx, k.fy, k.cx, k.cy) == (1920, 1080, fx, fy, cx, cy)
    # The point of reading it live: the nominal focal length is 36 % short.
    nominal = _openarm_head_zed().intrinsics
    assert nominal is not None
    assert abs(k.fx - nominal.fx) / k.fx > 0.35


def test_intrinsics_from_camera_info_refuses_an_uncalibrated_message() -> None:
    sensor_msgs = pytest.importorskip("sensor_msgs.msg")
    from openral_core.exceptions import ROSConfigError
    from openral_hal.depth_cloud import intrinsics_from_camera_info

    info = sensor_msgs.CameraInfo()  # the all-zero default a driver sends before calibrating
    info.width, info.height = 1920, 1080
    with pytest.raises(ROSConfigError, match="uncalibrated"):
        intrinsics_from_camera_info(info)


def test_resampled_real_sam_mask_back_projects_to_the_same_centroid() -> None:
    """RGB at native resolution, depth at half: the resampled mask lands on the same object.

    The mask is real SAM 2.1 output (``tests/unit/fixtures/sam2_masks.SOURCE.txt``);
    depth is the analytic plane it masked, at wrist range, as in
    ``test_vision_attachment_evidence``.
    """
    from openral_core import RobotDescription, scale_intrinsics_to
    from openral_core.perception_geometry import backproject_masked_depth
    from openral_hal.depth_cloud import resample_mask_nearest
    from PIL import Image

    mask = np.asarray(
        Image.open("tests/unit/fixtures/sam2_wrist_eraser_mask.png").convert("1"), dtype=bool
    )
    height, width = mask.shape
    wrist = next(
        s.intrinsics
        for s in RobotDescription.from_yaml("robots/so101_follower/robot.yaml").sensors
        if s.name == "wrist"
    )
    assert wrist is not None

    def centroid(m: npt.NDArray[np.bool_], h: int, w: int) -> npt.NDArray[np.float64]:
        pts, frac = backproject_masked_depth(
            m,
            np.full((h, w), 0.15),
            scale_intrinsics_to(wrist, w, h),
            min_depth_m=0.05,
            max_depth_m=1.0,
        )
        assert frac == 1.0
        assert len(pts) > 0
        mean: npt.NDArray[np.float64] = pts.mean(axis=0)
        return mean

    half = resample_mask_nearest(mask, (height // 2, width // 2))
    assert half.shape == (height // 2, width // 2)
    full_c = centroid(mask, height, width)
    half_c = centroid(half, height // 2, width // 2)
    # Within one world voxel (20 mm) — in fact far tighter.
    assert float(np.linalg.norm(full_c - half_c)) < 0.020


def test_resample_mask_nearest_refuses_an_aspect_mismatch() -> None:
    from openral_core.exceptions import ROSConfigError
    from openral_hal.depth_cloud import resample_mask_nearest

    with pytest.raises(ROSConfigError, match="aspect mismatch"):
        resample_mask_nearest(np.zeros((1080, 1920), dtype=bool), (480, 640))


# ── full deploy-sim chain: SensorSpec → synth → PointCloud2 ───────────────

_CHAIN_MJCF = """
<mujoco model="depth_chain_test">
  <worldbody>
    <camera name="robot0_agentview_left" pos="0 0 0"/>
    <geom name="wall" type="box" pos="0 0 -1.5" size="5 5 0.1"/>
  </worldbody>
</mujoco>
"""


def test_sensorspec_to_pointcloud2_end_to_end() -> None:
    """Exactly what `_publish_depth_clouds` runs, minus the rclpy node.

    One `synthesize_depth_image` cast per frame; the `PointCloud2` is that
    raster back-projected, not a second cast.
    """
    mujoco = pytest.importorskip("mujoco")
    pytest.importorskip("sensor_msgs")
    from openral_hal.depth_cloud import pointcloud2_from_points_xyz, points_from_depth_grid
    from openral_sim.backends.depth_camera import synthesize_depth_image

    model = mujoco.MjModel.from_xml_string(_CHAIN_MJCF)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)

    spec = _depth_spec()  # metadata.mjcf_camera == "robot0_agentview_left"
    stride = 4
    kwargs = depth_synth_kwargs(spec, max_range_default=8.0)
    depth = synthesize_depth_image(model=model, data=data, stride=stride, **kwargs)
    points = points_from_depth_grid(
        depth,
        fx=kwargs["fx"] / stride,
        fy=kwargs["fy"] / stride,
        cx=kwargs["cx"] / stride,
        cy=kwargs["cy"] / stride,
    )
    cloud = pointcloud2_from_points_xyz(points, frame_id=spec.frame_id, stamp=None)

    assert cloud.header.frame_id == "front_depth_optical_frame"
    assert cloud.width > 0  # the wall is in range → a non-empty cloud
    assert cloud.width == points.shape[0]
    # Wall near face at 1.4 m, within the spec's [0.2, 4.0] range.
    assert np.allclose(points[:, 2], 1.4, atol=1e-2)


# A wall that covers only the middle of the field of view, so the raster
# carries both real returns and 0.0 sentinels and the sparse cloud is a
# strict subset of the dense raster.
_PARTIAL_MJCF = """
<mujoco model="depth_partial_cover">
  <worldbody>
    <camera name="robot0_agentview_left" pos="0 0 0"/>
    <geom name="wall" type="box" pos="0 0 -1.5" size="0.35 0.35 0.1"/>
  </worldbody>
</mujoco>
"""


def test_cloud_from_raster_equals_a_second_cast() -> None:
    """The published cloud needs no second ray-cast: the raster already holds it.

    `_publish_depth_clouds` used to call BOTH synths, so every pixel was cast
    twice per published frame. The bridge now casts once and back-projects.
    This pins the equivalence that makes that legitimate — on a partially
    covered view, so misses (`0.0` sentinels) are exercised too.
    """
    mujoco = pytest.importorskip("mujoco")
    from openral_hal.depth_cloud import points_from_depth_grid
    from openral_sim.backends.depth_camera import (
        synthesize_depth_image,
        synthesize_depth_pointcloud,
    )

    model = mujoco.MjModel.from_xml_string(_PARTIAL_MJCF)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)

    spec = _depth_spec()
    stride = 2
    kwargs = depth_synth_kwargs(spec, max_range_default=8.0)
    depth = synthesize_depth_image(model=model, data=data, stride=stride, **kwargs)
    derived = points_from_depth_grid(
        depth,
        fx=kwargs["fx"] / stride,
        fy=kwargs["fy"] / stride,
        cx=kwargs["cx"] / stride,
        cy=kwargs["cy"] / stride,
    )
    cast_again = synthesize_depth_pointcloud(model=model, data=data, stride=stride, **kwargs)

    # The view is genuinely mixed: some pixels hit the wall, some see nothing.
    assert 0 < derived.shape[0] < depth.size
    assert derived.shape == cast_again.shape
    assert np.allclose(derived, cast_again, atol=1e-5)


def test_pointcloud2_from_points_xyz_packs_rgb() -> None:
    pytest.importorskip("sensor_msgs")
    from openral_hal.depth_cloud import pointcloud2_from_points_xyz
    from sensor_msgs_py import point_cloud2

    points = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=np.float32)
    rgb = np.array([[255, 0, 0], [1, 2, 3]], dtype=np.uint8)
    msg = pointcloud2_from_points_xyz(points, frame_id="base_link", rgb=rgb)
    assert [f.name for f in msg.fields] == ["x", "y", "z", "rgb"]
    assert msg.point_step == 16
    # xyz-only readers (octomap, world_cloud_bridge) still see the points.
    xyz = point_cloud2.read_points_numpy(msg, field_names=("x", "y", "z"))
    assert np.allclose(xyz, points)
    packed = np.frombuffer(bytes(msg.data), dtype="<u4").reshape(2, 4)[:, 3]
    assert packed.tolist() == [0xFF0000, 0x010203]


def test_cloud_from_depth_frame_matches_per_pixel_back_projection() -> None:
    """Every measured pixel in range lands at its pinhole point, with its own colour."""
    from openral_hal.depth_cloud import cloud_from_depth_frame

    rng = np.random.default_rng(0)
    depth = rng.uniform(0.3, 2.5, (12, 16)).astype(np.float32)
    depth[rng.random(depth.shape) < 0.2] = 0.0
    rgba = rng.integers(0, 256, (12, 16, 4), dtype=np.uint8)
    k = np.array([20.0, 22.0, 7.5, 5.5])
    pose = np.eye(4)
    pose[:3, :3] = [[0.0, -1.0, 0.0], [0.0, 0.0, -1.0], [1.0, 0.0, 0.0]]
    pose[:3, 3] = [0.1, -0.5, 0.6]
    pts, colours = cloud_from_depth_frame(depth, rgba, k, pose, max_planar_range_m=1.5)
    expected_pts, expected_rgb = [], []
    for v, u in zip(*np.nonzero(depth > 0.0), strict=True):
        z = float(depth[v, u])
        p_opt = np.array([(u - k[2]) / k[0] * z, (v - k[3]) / k[1] * z, z])
        p = pose[:3, :3] @ p_opt + pose[:3, 3]
        if p[0] ** 2 + p[1] ** 2 <= 1.5**2:
            expected_pts.append(p)
            expected_rgb.append(rgba[v, u, :3])
    assert colours is not None
    np.testing.assert_allclose(pts, np.array(expected_pts), atol=1e-5)
    np.testing.assert_array_equal(colours, np.array(expected_rgb))


def test_depth_cast_stride_fits_every_declared_depth_sensor_to_the_ray_budget() -> None:
    """#883: the default stride follows each manifest's declared resolution, not a constant.

    Every depth sensor the shipped manifests declare is strided to at most
    ``DEPTH_RAY_BUDGET`` rays, by the smallest stride that does it; an explicit override wins.
    """
    from openral_core import RobotDescription
    from openral_hal.depth_cloud import DEPTH_RAY_BUDGET, depth_cast_stride, is_depth_sensor

    repo = Path(__file__).resolve().parents[2]
    sizes = {
        (s.intrinsics.width, s.intrinsics.height)
        for path in sorted(repo.glob("robots/*/robot.yaml"))
        for s in RobotDescription.from_yaml(str(path)).sensors
        if is_depth_sensor(s) and s.intrinsics is not None
    }
    assert {(256, 256), (1920, 1080)} <= sizes
    for width, height in sizes:
        stride = depth_cast_stride(width, height)
        rays = -(-width // stride) * -(-height // stride)
        assert rays <= DEPTH_RAY_BUDGET, (width, height, stride)
        if stride > 1:
            fewer = depth_cast_stride(width, height, override=stride - 1)
            assert -(-width // fewer) * -(-height // fewer) > DEPTH_RAY_BUDGET
    assert depth_cast_stride(256, 256) == 4  # unchanged from the old fixed default
    assert depth_cast_stride(1920, 1080) == 23
    assert depth_cast_stride(1920, 1080, override=4) == 4
