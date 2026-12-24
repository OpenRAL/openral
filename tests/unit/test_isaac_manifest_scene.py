"""Unit tests for the robot-agnostic Isaac scene marshalling.

Two halves, both GPU-free:

* the **openral side** — ``_build_robot_spec`` serialises the *real*
  ``franka_panda`` ``RobotDescription`` (no placeholder manifest, CLAUDE.md
  §1.11) into the JSON the py3.11 sidecar reads: URDF path resolved to a file,
  actuated joints in manifest order, an 8-D JOINT_POSITION action contract;
* the **sidecar side** — ``map_dof_to_manifest`` maps a full Isaac articulation
  DOF vector back to the manifest joint order, including the two-finger →
  one-gripper collapse, against the exact joint names the Panda URDF emits;
  and ``resolve_beam_range`` walks one lidar beam past the robot's own body.

The sidecar scene module (``tools/isaac_manifest_scene.py``) imports cleanly
without a live Kit app — the heavy Isaac imports live inside ``build()`` — so we
import ``map_dof_to_manifest`` directly by putting ``tools/`` on ``sys.path``.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import numpy.typing as npt
import pytest
from openral_core import RobotDescription
from openral_sim.backends.isaac_sim import _build_robot_spec, _sensor_dict


def test_wrist_brown_calibration_survives_sidecar_serialization() -> None:
    path = _repo_root() / "robots/openarm/robot.yaml"
    robot = RobotDescription.from_yaml(str(path))
    sensors = robot.sensors
    for sensor in sensors:
        if sensor.name not in ("wrist_left", "wrist_right"):
            continue
        assert sensor.intrinsics is not None
        assert _sensor_dict(sensor)["intrinsics"] == sensor.intrinsics.model_dump()


def _repo_root() -> Path:
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "robots").is_dir() and (parent / "pyproject.toml").is_file():
            return parent
    raise RuntimeError("repo root not found")


@pytest.fixture(scope="module")
def franka() -> RobotDescription:
    return RobotDescription.from_yaml(str(_repo_root() / "robots" / "franka_panda" / "robot.yaml"))


@pytest.fixture(scope="module")
def panda_mobile() -> RobotDescription:
    return RobotDescription.from_yaml(str(_repo_root() / "robots" / "panda_mobile" / "robot.yaml"))


# ── openral side: _build_robot_spec ───────────────────────────────────────────


def test_build_robot_spec_franka_shape(franka: RobotDescription) -> None:
    spec = _build_robot_spec(franka, "franka_panda")

    # URDF resolved to a real on-disk file (python:robot_descriptions:... form).
    assert Path(spec["urdf_path"]).is_file()
    assert spec["urdf_path"].endswith(".urdf")

    # Fixed-base arm: no planar base_joints → root pinned.
    assert spec["fix_base"] is True
    assert spec["base_joints"] is None

    # 7 arm joints + 1 gripper, in manifest order; base joints excluded (none).
    names = [j["name"] for j in spec["joints"]]
    assert names == [
        "panda_joint1",
        "panda_joint2",
        "panda_joint3",
        "panda_joint4",
        "panda_joint5",
        "panda_joint6",
        "panda_joint7",
        "panda_gripper",
    ]
    roles = {j["name"]: j["role"] for j in spec["joints"]}
    assert roles["panda_joint1"] == "arm"
    assert roles["panda_gripper"] == "gripper"


def test_build_robot_spec_franka_action_contract(franka: RobotDescription) -> None:
    spec = _build_robot_spec(franka, "franka_panda")
    action = spec["action"]
    assert action["control_mode"] == "joint_position"
    assert action["dim"] == 8  # 7 arm + 1 gripper
    (gripper,) = spec["grippers"]
    # The manifest's MuJoCo sim_joint_name (finger_joint1) is not a URDF joint;
    # the gripper resolves to the one non-mimic finger below panda_hand.
    assert gripper["leader"] == "panda_finger_joint1"
    assert (gripper["closed"], gripper["open"]) == pytest.approx((0.0, 0.04))
    assert gripper["followers"] == [
        {"dof": "panda_finger_joint2", "multiplier": 1.0, "offset": 0.0}
    ]


def test_build_robot_spec_sensors_serialised(franka: RobotDescription) -> None:
    spec = _build_robot_spec(franka, "franka_panda")
    rgb = [s for s in spec["sensors"] if s["modality"] == "rgb"]
    assert rgb, "franka manifest declares RGB cameras"
    cam = rgb[0]
    assert cam["intrinsics"] is not None
    assert set(cam["intrinsics"]) == {
        "width",
        "height",
        "fx",
        "fy",
        "cx",
        "cy",
        "distortion_model",
        "distortion_coeffs",
    }


def test_build_robot_spec_panda_mobile_base(panda_mobile: RobotDescription) -> None:
    spec = _build_robot_spec(panda_mobile, "panda_mobile")

    # All non-fixed joints in manifest order: 3 base + 7 arm + 1 gripper = 11.
    names = [j["name"] for j in spec["joints"]]
    roles = {j["name"]: j["role"] for j in spec["joints"]}
    assert names[:3] == ["base_x", "base_y", "base_yaw"]
    assert all(roles[b] == "base" for b in ("base_x", "base_y", "base_yaw"))
    assert roles["panda_joint1"] == "arm"
    assert roles["panda_gripper"] == "gripper"
    assert len(names) == 11

    # Action contract: 7 arm + 1 gripper + 3 base-twist channels.
    assert spec["action"]["dim"] == 11
    assert spec["action"]["has_base"] is True
    assert spec["base_joints"] == ["base_x", "base_y", "base_yaw"]

    # The arm is always pinned (kinematic base teleports the pinned root).
    assert spec["fix_base"] is True

    # panda_mobile declares a NORMALISED [0, 1] gripper width: the URDF's 0.04 m
    # finger travel drives the joint (never 1.0 m), and /joint_states maps back
    # onto the manifest's [0, 1].
    (gripper,) = spec["grippers"]
    assert gripper["open"] == pytest.approx(0.04)
    assert (gripper["manifest_closed"], gripper["manifest_open"]) == (0.0, 1.0)
    # Arm joints keep their URDF names (the manifest's sim_joint_name is the
    # robosuite MJCF's robot0_joint1, which the URDF does not have).
    urdf_names = {j["name"]: j["urdf_name"] for j in spec["joints"]}
    assert urdf_names["panda_joint1"] == "panda_joint1"
    assert urdf_names["base_x"] is None


def test_build_robot_spec_panda_mobile_has_depth_and_lidar(panda_mobile: RobotDescription) -> None:
    spec = _build_robot_spec(panda_mobile, "panda_mobile")
    modalities = {s["modality"] for s in spec["sensors"]}
    assert "depth" in modalities  # front_depth
    assert "lidar_2d" in modalities  # base_scan


# ── sidecar side: map_dof_to_manifest ─────────────────────────────────────────


@pytest.fixture(scope="module")
def _manifest_scene_mod() -> object:
    tools = str(_repo_root() / "tools")
    if tools not in sys.path:
        sys.path.insert(0, tools)
    import isaac_manifest_scene

    return isaac_manifest_scene


_PANDA_DOFS = [f"panda_joint{i}" for i in range(1, 8)] + [
    "panda_finger_joint1",
    "panda_finger_joint2",
]


def test_map_dof_to_manifest_franka(_manifest_scene_mod: object, franka: RobotDescription) -> None:
    map_dof_to_manifest = _manifest_scene_mod.map_dof_to_manifest  # type: ignore[attr-defined]
    spec = _build_robot_spec(franka, "franka_panda")

    values = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.02, 0.02], dtype=np.float32)
    mapped = map_dof_to_manifest(
        values,
        dof_index={n: i for i, n in enumerate(_PANDA_DOFS)},
        manifest_joints=spec["joints"],
        grippers=spec["grippers"],
    )

    assert mapped.shape == (8,)
    # Arm joints map straight through by URDF name.
    np.testing.assert_allclose(mapped[:7], values[:7], rtol=0, atol=1e-6)
    # Gripper: the leader finger's 0.02 m of 0.04 m travel = half of the
    # manifest's normalised [0, 1] width.
    assert mapped[7] == pytest.approx(0.5)
    # Velocities scale the same way, without the offset.
    rates = map_dof_to_manifest(
        values,
        dof_index={n: i for i, n in enumerate(_PANDA_DOFS)},
        manifest_joints=spec["joints"],
        grippers=spec["grippers"],
        rates=True,
    )
    assert rates[7] == pytest.approx(0.5)


def test_map_dof_to_manifest_base_joints_from_pose(
    _manifest_scene_mod: object, panda_mobile: RobotDescription
) -> None:
    map_dof_to_manifest = _manifest_scene_mod.map_dof_to_manifest  # type: ignore[attr-defined]
    spec = _build_robot_spec(panda_mobile, "panda_mobile")

    # panda_mobile order: 3 base + 7 arm + 1 gripper. Base joints are NOT URDF
    # DOFs — they come from the kinematic base pose (x, y, yaw).
    values = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.04, 0.04], dtype=np.float32)
    mapped = map_dof_to_manifest(
        values,
        dof_index={n: i for i, n in enumerate(_PANDA_DOFS)},
        manifest_joints=spec["joints"],
        grippers=spec["grippers"],
        base_values=[1.5, -0.5, 0.785],  # x, y, yaw
        base_joints=spec["base_joints"],
    )

    assert mapped.shape == (11,)
    np.testing.assert_allclose(mapped[:3], [1.5, -0.5, 0.785], rtol=0, atol=1e-6)
    np.testing.assert_allclose(mapped[3:10], values[:7], rtol=0, atol=1e-6)
    assert mapped[10] == pytest.approx(1.0)  # fully open = the manifest's 1.0


def test_map_dof_to_manifest_unresolved_joint_is_zero(_manifest_scene_mod: object) -> None:
    map_dof_to_manifest = _manifest_scene_mod.map_dof_to_manifest  # type: ignore[attr-defined]
    # A manifest joint absent from the articulation → 0.0, never an index error.
    mapped = map_dof_to_manifest(
        np.array([1.0], dtype=np.float32),
        dof_index={"panda_joint1": 0},
        manifest_joints=[{"name": "ghost_joint", "role": "arm", "urdf_name": "ghost"}],
        grippers=[],
    )
    assert mapped.shape == (1,)
    assert mapped[0] == 0.0


def test_strip_urdf_mimics_keeps_every_joint(_manifest_scene_mod: object) -> None:
    """OpenArm's real URDF: mimics gone, joints and package:// meshes untouched."""
    import xml.etree.ElementTree as ET

    strip = _manifest_scene_mod.strip_urdf_mimics  # type: ignore[attr-defined]
    urdf = _repo_root() / "robots" / "openarm" / "openarm.urdf"
    source = urdf.read_text()
    out = ET.fromstring(strip(source, str(urdf.parent)))
    assert not list(out.iter("mimic"))
    assert len(list(out.iter("joint"))) == len(list(ET.fromstring(source).iter("joint")))
    assert all(
        m.attrib["filename"].startswith("package://openarm_description/") for m in out.iter("mesh")
    )


# ── sidecar side: resolve_beam_range ──────────────────────────────────────────
#
# The PhysX scene query is a parameter of `resolve_beam_range`'s real signature
# (Isaac's `raycast_closest(start, dir, span)`), so these drive it with plain
# closures describing a world — no patching, no stub object standing in for a
# collaborator (CLAUDE.md §1.11).


def _world(*bodies: tuple[float, str]) -> object:
    """A `raycast_closest` over bodies at fixed +x distances from the origin.

    Each body is ``(x_from_origin_m, prim_path)``. The ray is always +x here, so
    a hit is the nearest body ahead of ``start`` within ``span``.
    """
    ordered = sorted(bodies)

    def raycast_closest(
        start: tuple[float, float, float],
        _direction: tuple[float, float, float],
        span: float,
    ) -> dict[str, object] | None:
        for x, prim in ordered:
            distance = x - start[0]
            if 0.0 <= distance <= span:
                return {"hit": True, "distance": distance, "rigidBody": prim}
        return None

    return raycast_closest


_BEAM = {
    "robot_prim": "/panda",
    "origin_xy": (0.0, 0.0),
    "angle_rad": 0.0,
    "z": 0.30,
    "range_max_m": 12.0,
}


def test_beam_recasts_past_the_robots_own_chassis(_manifest_scene_mod: object) -> None:
    """Regression for #194: a self-hit must not read "clear all the way out".

    With `range_min_m` at the sensor minimum the ray starts INSIDE the chassis,
    so the robot is the first thing every beam hits. The old code reported
    `range_max_m` for such a beam — 12 m of empty space where a wall stands.
    """
    resolve_beam_range = _manifest_scene_mod.resolve_beam_range  # type: ignore[attr-defined]

    # Chassis at 0.20 m (inside the 0.43 m circumscribed radius), wall at 3 m.
    got = resolve_beam_range(
        _world((0.20, "/panda/base_link"), (3.0, "/World/wall")),
        range_min_m=0.05,
        **_BEAM,
    )
    assert got == pytest.approx(3.0, abs=1e-3), (
        "a beam that starts inside the chassis must be re-cast past the robot and "
        "report the obstacle behind it, not range_max"
    )


def test_beam_reports_the_nearest_real_obstacle_not_the_robot_behind_it(
    _manifest_scene_mod: object,
) -> None:
    """Identity, not distance: a near WORLD hit is kept even inside the chassis radius."""
    resolve_beam_range = _manifest_scene_mod.resolve_beam_range  # type: ignore[attr-defined]

    got = resolve_beam_range(
        _world((0.25, "/World/toe_kick"), (3.0, "/World/wall")),
        range_min_m=0.05,
        **_BEAM,
    )
    assert got == pytest.approx(0.25, abs=1e-3), (
        "0.25 m is inside the chassis radius but it is not the robot — the old "
        "0.55 m radial cutoff is exactly what deleted returns like this one"
    )


def test_beam_below_range_min_is_not_reported(_manifest_scene_mod: object) -> None:
    """The sensor's own floor still applies: nothing is invented closer than it."""
    resolve_beam_range = _manifest_scene_mod.resolve_beam_range  # type: ignore[attr-defined]

    got = resolve_beam_range(_world((0.02, "/World/dust")), range_min_m=0.05, **_BEAM)
    assert got == pytest.approx(12.0), "a return inside range_min is not a measurement"


def test_beam_gives_up_rather_than_looping_on_the_robot(_manifest_scene_mod: object) -> None:
    """A beam that never leaves the robot reads range_max — bounded, not hung."""
    resolve_beam_range = _manifest_scene_mod.resolve_beam_range  # type: ignore[attr-defined]

    def all_robot(
        start: tuple[float, float, float],
        _direction: tuple[float, float, float],
        span: float,
    ) -> dict[str, object]:
        del span
        return {"hit": True, "distance": 0.01, "rigidBody": "/panda/link_" + str(start[0])}

    assert resolve_beam_range(all_robot, range_min_m=0.05, **_BEAM) == pytest.approx(12.0)


def test_beam_misses_read_range_max(_manifest_scene_mod: object) -> None:
    """An empty world is an honest max-range fan, never NaN or a fabricated hit."""
    resolve_beam_range = _manifest_scene_mod.resolve_beam_range  # type: ignore[attr-defined]

    assert resolve_beam_range(_world(), range_min_m=0.05, **_BEAM) == pytest.approx(12.0)


def test_beam_self_skip_follows_the_imported_robot_prim(_manifest_scene_mod: object) -> None:
    """Self-hits are keyed on the robot's own prim, not a hardcoded ``/panda``.

    An environment USD can hold a prim whose path merely starts with the robot's
    name (``/panda_shelf``): that is the world, and must be reported.
    """
    resolve_beam_range = _manifest_scene_mod.resolve_beam_range  # type: ignore[attr-defined]
    beam = {**_BEAM, "robot_prim": "/openarm"}

    got = resolve_beam_range(
        _world((0.10, "/openarm/base_link"), (2.0, "/World/wall")), range_min_m=0.05, **beam
    )
    assert got == pytest.approx(2.0, abs=1e-3)
    got = resolve_beam_range(
        _world((0.10, "/openarm_shelf/rack"), (2.0, "/World/wall")), range_min_m=0.05, **beam
    )
    assert got == pytest.approx(0.10, abs=1e-3)


# ── sidecar side: compose_planar (spawn ∘ odom) ───────────────────────────────


def test_compose_planar_identity_spawn_is_odom(_manifest_scene_mod: object) -> None:
    compose_planar = _manifest_scene_mod.compose_planar  # type: ignore[attr-defined]
    assert compose_planar((0.0, 0.0, 0.0, 0.0), [1.5, -0.5, 0.3]) == pytest.approx(
        (1.5, -0.5, 0.0, 0.3)
    )


def test_compose_planar_odom_moves_in_the_spawn_heading(_manifest_scene_mod: object) -> None:
    """Driving 2 m forward from a spawn facing +y (the warehouse aisle) moves along +y."""
    compose_planar = _manifest_scene_mod.compose_planar  # type: ignore[attr-defined]
    x, y, z, yaw = compose_planar((-4.8, 0.0, 0.0, np.pi / 2), [2.0, 0.0, 0.0])
    assert (x, y, z, yaw) == pytest.approx((-4.8, 2.0, 0.0, np.pi / 2))
    # A strafe left (+y in the base frame) from that heading moves toward -x.
    x, y, _, _ = compose_planar((-4.8, 0.0, 0.0, np.pi / 2), [0.0, 1.0, 0.0])
    assert (x, y) == pytest.approx((-5.8, 0.0))


def test_compose_planar_keeps_the_spawn_height(_manifest_scene_mod: object) -> None:
    compose_planar = _manifest_scene_mod.compose_planar  # type: ignore[attr-defined]
    assert compose_planar((0.0, 0.0, 1.2, 0.0), [0.4, 0.0, 0.0])[2] == pytest.approx(1.2)


def test_kinematic_base_odom_twist_is_the_motion_not_the_command(
    _manifest_scene_mod: object, panda_mobile: RobotDescription
) -> None:
    """#849: the kinematic omni base reports what its step moved it by.

    A step that drives the base reads that twist back exactly (any heading, across the yaw
    wrap); a step that leaves it still reads zero, whatever was commanded before it.
    """
    mod = _manifest_scene_mod
    step = mod.kinematic_base_step  # type: ignore[attr-defined]  # reason: fixture-loaded module
    measure = mod.planar_body_twist  # type: ignore[attr-defined]  # reason: fixture-loaded module
    assert panda_mobile.action_spec is not None
    hz = panda_mobile.action_spec.control_freq_hz
    assert hz is not None
    dt = 1.0 / hz  # the scene's control period
    pose = [0.4, -1.2, 2.0]
    for twist in [(0.2, 0.0, 0.3), (0.0, 0.15, -0.1), (-0.1, 0.05, 0.1)]:
        after = step(pose, *twist, dt)
        assert measure(pose, after, dt) == pytest.approx(twist, abs=1e-9)
        pose = after
    # A heading reported wrapped (PhysX) across +-pi is a small turn, not a full one.
    wrapped = measure([0.0, 0.0, np.pi - 0.005], [0.0, 0.0, -np.pi + 0.005], dt)
    assert wrapped == pytest.approx((0.0, 0.0, 0.01 / dt))
    # A still step (the NaN base slots of an arm-only step, or a zero /cmd_vel).
    assert measure(pose, step(pose, 0.0, 0.0, 0.0, dt), dt) == (0.0, 0.0, 0.0)


def test_the_kinematic_scene_reports_the_twist_its_step_applied(
    _manifest_scene_mod: object, monkeypatch: pytest.MonkeyPatch
) -> None:
    """#849: `_integrate_base` stores the applied twist, `_observe` reports it, a step without
    base slots and a reset zero it. The Kit boundary (`_place_robot`, the base observation)
    is stubbed; the scene's own state machine is real."""
    mod: Any = _manifest_scene_mod
    scene = object.__new__(mod.IsaacManifestScene)
    scene._has_base, scene._diff_drive, scene._wheel_idx, scene._wheel_angles = True, None, [], None
    scene._base_pose, scene._base_dt, scene._kinematic_twist = [0.0, 0.0, 0.0], 0.05, (0, 0, 0)
    scene._target, scene._attachments, scene._slot_plan, scene._spec = np.zeros(1), [], [], {}
    scene._place_robot = lambda: None
    scene._write_slots = lambda target, action: None
    scene._drive_joint_positions = lambda target: None
    scene._scan_ranges = lambda: None
    base = next(c for c in type(scene).__mro__ if c.__name__ == "IsaacSceneBase")
    monkeypatch.setattr(base, "_observe", lambda self, *, with_frames=True: {})

    def reported() -> Any:
        return scene._observe(with_frames=False)["base_twist"]

    scene._apply_action(np.array([0.2, 0.0, 0.3], dtype=np.float32))
    assert reported() == pytest.approx([0.2, 0.0, 0.0, 0.0, 0.0, 0.3], abs=1e-6)
    # An action too narrow to carry the base slots applies nothing: the base reads still.
    scene._apply_action(np.array([np.nan], dtype=np.float32))
    assert reported() == pytest.approx([0.0] * 6)
    scene._apply_action(np.array([0.2, 0.0, 0.3], dtype=np.float32))
    scene._activate_placement_success = lambda value: None
    scene._release_carried = lambda: None
    scene._boot_placement_success, scene._objects = None, []
    scene._on_reset(np.random.default_rng(0))
    assert reported() == pytest.approx([0.0] * 6)


def test_look_at_aims_the_camera_x_axis(_manifest_scene_mod: object) -> None:
    mod = _manifest_scene_mod
    rot = mod.look_at_matrix(np.array([0.0, 0.0, 1.0]), np.array([1.0, 0.0, 0.0]))  # type: ignore[attr-defined]
    assert rot[:, 0] == pytest.approx(np.array([1.0, 0.0, -1.0]) / np.sqrt(2.0))
    assert rot[:, 1] == pytest.approx([0.0, 1.0, 0.0])
    assert np.linalg.det(rot) == pytest.approx(1.0)


def test_camera_fov_comes_from_the_mount_else_the_manifest(_manifest_scene_mod: object) -> None:
    mod = _manifest_scene_mod
    k = {"width": 640, "fx": 320.0}
    assert mod.camera_hfov_deg({"intrinsics": k}) == pytest.approx(90.0)  # type: ignore[attr-defined]
    assert mod.camera_hfov_deg({"mount": {"hfov_deg": 70.0}, "intrinsics": k}) == 70.0  # type: ignore[attr-defined]
    assert mod.camera_hfov_deg({}) is None  # type: ignore[attr-defined]


def test_object_rpy_is_the_urdf_order(_manifest_scene_mod: object) -> None:
    """A scene object's roll/pitch/yaw compose as ``Rz·Ry·Rx``: a YCB box authored
    lying down stands on end with a quarter-turn roll, then turns by its yaw."""
    rpy_quat = _manifest_scene_mod._rpy_quat  # type: ignore[attr-defined]  # reason: module loaded off sys.path
    pose = _manifest_scene_mod.pose_matrix((0.1, 0.2, -0.08), rpy_quat(np.pi / 2, 0.0, np.pi / 2))  # type: ignore[attr-defined]  # reason: module loaded off sys.path
    rz = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    rx = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])
    np.testing.assert_allclose(pose[:3, :3], rz @ rx, atol=1e-12)
    np.testing.assert_allclose(pose[:3, 3], [0.1, 0.2, -0.08])
    np.testing.assert_allclose(rpy_quat(0.0, 0.0, 0.4), _manifest_scene_mod._yaw_quat(0.4))  # type: ignore[attr-defined]  # reason: module loaded off sys.path


# ── finger friction (Isaac i58/i59) ───────────────────────────────────────────


def _robot_stage() -> Any:  # pxr ships no stubs: a Usd.Stage
    """A real in-memory USD stage: two finger joints driving links with collision geometry,
    an arm link with its own, and a finger-named visual that no joint drives."""
    from pxr import Usd, UsdGeom, UsdPhysics

    stage = Usd.Stage.CreateInMemory()
    for path in (
        "/openarm/hand/ee_link1",
        "/openarm/hand/ee_link2",
        "/openarm/link7",
    ):
        UsdGeom.Xform.Define(stage, path)
        UsdGeom.Cube.Define(stage, f"{path}/collision")
        UsdPhysics.CollisionAPI.Apply(stage.GetPrimAtPath(f"{path}/collision"))
    UsdGeom.Cube.Define(stage, "/openarm/hand/finger_visual")
    for name, child in (("finger_joint1", "ee_link1"), ("finger_joint2", "ee_link2")):
        joint = UsdPhysics.RevoluteJoint.Define(stage, f"/openarm/joints/{name}")
        joint.GetBody1Rel().SetTargets([f"/openarm/hand/{child}"])
    joint = UsdPhysics.RevoluteJoint.Define(stage, "/openarm/joints/joint7")
    joint.GetBody1Rel().SetTargets(["/openarm/link7"])
    return stage


def test_finger_friction_binds_the_links_the_finger_joints_drive(
    _manifest_scene_mod: object,
) -> None:
    pytest.importorskip("pxr")
    from pxr import UsdPhysics, UsdShade

    stage = _robot_stage()
    result = _manifest_scene_mod.apply_finger_friction(  # type: ignore[attr-defined]
        stage, "/openarm", ["finger_joint1", "finger_joint2"], 0.9
    )
    assert sorted(result.bound) == ["/openarm/hand/ee_link1", "/openarm/hand/ee_link2"]
    assert result.missing_joints == []
    assert result.displaced == []
    material = UsdShade.Material.Get(stage, "/World/Physics_Materials/finger_pad")
    physics = UsdPhysics.MaterialAPI(material.GetPrim())
    assert physics.GetStaticFrictionAttr().Get() == pytest.approx(0.9)
    assert physics.GetDynamicFrictionAttr().Get() == pytest.approx(0.9)
    for collider in ("/openarm/hand/ee_link1/collision", "/openarm/hand/ee_link2/collision"):
        resolved = UsdShade.MaterialBindingAPI(stage.GetPrimAtPath(collider)).ComputeBoundMaterial(
            "physics"
        )[0]
        assert resolved.GetPath() == material.GetPath(), "a finger collider inherits the pad"
    for untouched in ("/openarm/link7/collision", "/openarm/hand/finger_visual"):
        resolved = UsdShade.MaterialBindingAPI(stage.GetPrimAtPath(untouched)).ComputeBoundMaterial(
            "physics"
        )[0]
        assert not resolved, f"{untouched} is not driven by a finger joint"


def test_finger_friction_without_a_finger_joint_binds_nothing(
    _manifest_scene_mod: object,
) -> None:
    pytest.importorskip("pxr")
    stage = _robot_stage()
    result = _manifest_scene_mod.apply_finger_friction(stage, "/openarm", ["no_such_joint"])  # type: ignore[attr-defined]
    assert result.bound == []
    assert result.missing_joints == ["no_such_joint"]
    assert result.combine_max is False
    assert not stage.GetPrimAtPath("/World/Physics_Materials/finger_pad")


def _pad_for(stage: object, prim: str) -> object:
    from pxr import UsdShade

    return UsdShade.MaterialBindingAPI(stage.GetPrimAtPath(prim)).ComputeBoundMaterial(  # type: ignore[attr-defined]
        "physics"
    )[0]


def test_finger_friction_partial_match_reports_the_missing_joint(
    _manifest_scene_mod: object,
) -> None:
    pytest.importorskip("pxr")
    stage = _robot_stage()
    result = _manifest_scene_mod.apply_finger_friction(  # type: ignore[attr-defined]
        stage, "/openarm", ["finger_joint1", "finger_joint_dropped"]
    )
    assert result.missing_joints == ["finger_joint_dropped"]
    assert result.bound == ["/openarm/hand/ee_link1"]
    assert _pad_for(stage, "/openarm/hand/ee_link1/collision")
    assert not _pad_for(stage, "/openarm/hand/ee_link2/collision"), "the other finger is unbound"


def test_finger_friction_forces_the_pad_over_a_descendant_material(
    _manifest_scene_mod: object,
) -> None:
    pytest.importorskip("pxr")
    from pxr import UsdPhysics, UsdShade

    stage = _robot_stage()
    own = UsdShade.Material.Define(stage, "/World/Physics_Materials/slippery")
    UsdPhysics.MaterialAPI.Apply(own.GetPrim()).CreateStaticFrictionAttr(0.1)
    collider = "/openarm/hand/ee_link1/collision"
    UsdShade.MaterialBindingAPI.Apply(stage.GetPrimAtPath(collider)).Bind(
        own, UsdShade.Tokens.weakerThanDescendants, "physics"
    )
    result = _manifest_scene_mod.apply_finger_friction(  # type: ignore[attr-defined]
        stage, "/openarm", ["finger_joint1", "finger_joint2"]
    )
    assert result.displaced == [collider]
    assert _pad_for(stage, collider).GetPath() == "/World/Physics_Materials/finger_pad", (  # type: ignore[attr-defined]
        "the pad, not the descendant's material, resolves on the collider"
    )


def test_finger_friction_reports_whether_max_combine_was_applied(
    _manifest_scene_mod: object,
) -> None:
    pytest.importorskip("pxr")
    try:
        from pxr import PhysxSchema  # noqa: F401
    except ImportError:
        has_physx = False
    else:
        has_physx = True
    result = _manifest_scene_mod.apply_finger_friction(  # type: ignore[attr-defined]
        _robot_stage(), "/openarm", ["finger_joint1"]
    )
    assert result.combine_max is has_physx


@pytest.mark.parametrize("friction", [0.0, -1.0, float("nan"), float("inf")])
def test_finger_friction_refuses_a_bad_coefficient(
    _manifest_scene_mod: object, friction: float
) -> None:
    with pytest.raises(ValueError, match="friction"):
        _manifest_scene_mod.apply_finger_friction(object(), "/robot", ["j"], friction)  # type: ignore[attr-defined]


# ── a gripper slot is a jaw position (#864); commands are converted before it ──


@pytest.mark.parametrize(
    ("robot_id", "closed_cmd", "open_cmd"),
    [
        # robots driven by an isaac_sim scene under scenes/
        ("panda_mobile", 0.0, 1.0),  # jaw position; robosuite's +1 is converted to 0.0
        ("franka_panda", 0.0, 1.0),  # normalized_open_unit
        ("openarm", 0.0, None),  # raw_joint_rad passthrough: per-jaw command_range
    ],
)
def test_isaac_gripper_command_follows_the_end_effector_convention(
    _manifest_scene_mod: object, robot_id: str, closed_cmd: float, open_cmd: float | None
) -> None:
    """A closed jaw position drives every Isaac gripper to its URDF closed target, an open
    one to its open target. The slot is the manifest's jaw position on every robot (#864);
    panda_mobile's ``normalized_close_symmetric`` +1 becomes 0.0 before it (pack_isaac_action)."""
    to_urdf = _manifest_scene_mod.manifest_to_urdf_gripper  # type: ignore[attr-defined]
    desc = RobotDescription.from_yaml(str(_repo_root() / "robots" / robot_id / "robot.yaml"))
    spec = _build_robot_spec(desc, robot_id)
    ranges = {e.name: e.command_range for e in desc.end_effectors}
    assert spec["grippers"]
    for g in spec["grippers"]:
        opening = open_cmd
        if opening is None:  # OpenArm: the open end of this jaw's command_range
            command_range = ranges[g["name"]]
            assert command_range is not None
            opening = max(command_range, key=abs)
        assert to_urdf(g, closed_cmd) == pytest.approx(g["closed"])
        assert to_urdf(g, opening) == pytest.approx(g["open"])
        assert g["open"] != pytest.approx(g["closed"])


def test_a_width_meters_gripper_is_refused_in_the_isaac_scene() -> None:
    """A physical convention with no mapping onto the joint fails the scene build."""
    from openral_core.exceptions import ROSConfigError

    desc = RobotDescription.from_yaml(str(_repo_root() / "robots" / "franka_panda" / "robot.yaml"))
    ee = desc.end_effectors[0].model_copy(
        update={"command_convention": "width_meters", "command_range": (0.0, 0.08)}
    )
    desc = desc.model_copy(update={"end_effectors": [ee, *desc.end_effectors[1:]]})
    with pytest.raises(ROSConfigError, match="width_meters"):
        _build_robot_spec(desc, "franka_panda")


# ── time base: one scene step is one control period (issue #355) ─────────────


@pytest.fixture(scope="module")
def _scene_base_mod() -> object:
    tools = str(_repo_root() / "tools")
    if tools not in sys.path:
        sys.path.insert(0, tools)
    import _isaac_scene_base

    return _isaac_scene_base


@pytest.mark.parametrize(
    ("physics_dt_s", "control_freq_hz", "expected"),
    [(1 / 60, 30.0, 2), (1 / 200, 50.0, 4), (1 / 60, 60.0, 1), (1 / 240, 30.0, 8)],
)
def test_substeps_derived_from_physics_and_control_rate(
    _scene_base_mod: object, physics_dt_s: float, control_freq_hz: float, expected: int
) -> None:
    assert _scene_base_mod.derive_physics_substeps(physics_dt_s, control_freq_hz) == expected  # type: ignore[attr-defined]  # reason: tools module


@pytest.mark.parametrize("control_freq_hz", [30.0, 50.0, 25.0, 60.0, 20.0, 15.0, 120.0])
def test_physics_dt_gives_every_rate_a_whole_number_of_steps(
    _scene_base_mod: object, control_freq_hz: float
) -> None:
    """The scene's World runs at physics_dt_for(rate): never below 60 Hz, and one
    control period is always a whole number of physics steps — so a 50 Hz or 25 Hz
    robot (the ALOHA manifests) gets a faithful tick instead of a boot refusal."""
    mod = _scene_base_mod
    dt = mod.physics_dt_for(control_freq_hz)  # type: ignore[attr-defined]  # reason: tools module
    assert 1.0 / dt >= 60.0 - 1e-6
    n = mod.derive_physics_substeps(dt, control_freq_hz)  # type: ignore[attr-defined]  # reason: tools module
    assert n * dt == pytest.approx(1.0 / control_freq_hz)
    assert (control_freq_hz != 30.0) or n == 2  # 30 Hz keeps Isaac's validated 60 Hz


def test_non_integer_substep_ratio_is_refused_not_rounded(_scene_base_mod: object) -> None:
    # 60 Hz physics / 25 Hz control = 2.4 steps: no faithful tick exists.
    with pytest.raises(ValueError, match=r"60 Hz.*25 Hz.*ratio 2\.400"):
        _scene_base_mod.derive_physics_substeps(1 / 60, 25.0)  # type: ignore[attr-defined]  # reason: tools module
    with pytest.raises(ValueError, match="must be > 0"):
        _scene_base_mod.derive_physics_substeps(1 / 60, 0.0)  # type: ignore[attr-defined]  # reason: tools module


def test_build_robot_spec_carries_the_control_rate(
    franka: RobotDescription, panda_mobile: RobotDescription
) -> None:
    assert _build_robot_spec(franka, "franka_panda")["action"]["control_freq_hz"] == 30.0
    assert _build_robot_spec(panda_mobile, "panda_mobile")["action"]["control_freq_hz"] == 30.0


def test_build_robot_spec_refuses_a_manifest_without_a_control_rate(
    franka: RobotDescription,
) -> None:
    from openral_core.exceptions import ROSConfigError

    silent = franka.model_copy(update={"action_spec": None})
    with pytest.raises(ROSConfigError, match=r"action_spec\.control_freq_hz"):
        _build_robot_spec(silent, "franka_panda")


def test_manifest_scene_time_base_from_the_spec(
    _manifest_scene_mod: object, panda_mobile: RobotDescription
) -> None:
    """GPU-free: the scene's constructor needs no Kit; build() resolves substeps."""
    spec = _build_robot_spec(panda_mobile, "panda_mobile")
    scene = _manifest_scene_mod.IsaacManifestScene(  # type: ignore[attr-defined]  # reason: tools module
        robot_spec=spec,
        obs_height=8,
        obs_width=8,
        instruction="hold",
        success_key="is_success",
        max_steps=10,
    )
    # The kinematic base integrates one control period per step, not a 0.05 s default.
    assert scene._base_dt == pytest.approx(1 / 30)
    assert scene.physics_substeps is None  # derived at build, never a silent pin
    assert scene.sim_dt_per_tick_s is None  # unknown before the world exists
    with pytest.raises(RuntimeError, match="resolve_time_base"):
        scene._substeps()
    # Isaac's default 1/60 s physics dt against the 30 Hz manifest rate → 2.
    assert scene.resolve_time_base(1 / 60, 30.0) == 2
    assert scene.sim_dt_per_tick_s == pytest.approx(1 / 30)


def test_manifest_scene_refuses_a_spec_without_a_control_rate(
    _manifest_scene_mod: object, franka: RobotDescription
) -> None:
    spec = _build_robot_spec(franka, "franka_panda")
    spec["action"].pop("control_freq_hz")
    with pytest.raises(ValueError, match=r"action\.control_freq_hz"):
        _manifest_scene_mod.IsaacManifestScene(  # type: ignore[attr-defined]  # reason: tools module
            robot_spec=spec,
            obs_height=8,
            obs_width=8,
            instruction="hold",
            success_key="is_success",
            max_steps=10,
        )


def test_explicit_substep_pin_wins_over_derivation(
    _scene_base_mod: object, capsys: pytest.CaptureFixture[str]
) -> None:
    class Pinned(_scene_base_mod.IsaacSceneBase):  # type: ignore[misc,name-defined]  # reason: tools module
        physics_substeps = 3

    scene = Pinned(obs_height=8, obs_width=8, instruction="x", success_key="s", max_steps=1)
    # 60 Hz / 30 Hz would derive 2; the class pin wins and is reported as such.
    assert scene.resolve_time_base(1 / 60, 30.0) == 3
    assert scene.sim_dt_per_tick_s == pytest.approx(3 / 60)
    assert "override" in capsys.readouterr().out


# ── RGB lens validity + render softening ──────────────────────────────────────

# The OpenArm ZED-M left lens, VGA raw: the Oct-2 Brown fit (the policy's training camera)
# and its monotonic rational extension (fitted 2026-10-07 to the SDK's raw->rect map; equal
# to the Brown fit within 0.007 px inside its calibrated radius).
_ZED_TOP_K = {"width": 672, "height": 376, "fx": 388.508267, "fy": 388.527128,
              "cx": 336.707405, "cy": 190.106848}  # fmt: skip
_ZED_TOP_BROWN = [-0.358038981, 0.187982349, -0.000311155, 0.000069646, -0.056267709]
_ZED_TOP_RATIONAL = [-1.441958182143234, 0.7289916610988222, -0.000311155, 6.9646e-05,
                     0.19532166359108094, -1.0824447975648817, 0.1369386641081563,
                     0.5689119070450521]  # fmt: skip


def test_a_brown_fit_that_folds_inside_the_frame_is_refused(_manifest_scene_mod: object) -> None:
    """Isaac inverts the lens per output pixel; past the fold there is no ray, so the
    renderer draws swirls at the image edge. The Oct-2 fit folds at r_d 0.858 < 0.995."""
    mod = _manifest_scene_mod
    assert mod.radial_fold_radius(_ZED_TOP_BROWN) == pytest.approx(0.858, abs=1e-3)  # type: ignore[attr-defined]
    with pytest.raises(ValueError, match=r"folds at normalised radius 0\.858"):
        mod.check_radial_reaches_corners("top", _ZED_TOP_K, _ZED_TOP_BROWN)  # type: ignore[attr-defined]


def test_the_rational_extension_reaches_the_corners_and_keeps_the_brown_interior(
    _manifest_scene_mod: object,
) -> None:
    mod = _manifest_scene_mod
    mod.check_radial_reaches_corners("top", _ZED_TOP_K, _ZED_TOP_RATIONAL)  # type: ignore[attr-defined]

    def radial(c: list[float], r: npt.NDArray[np.floating[Any]]) -> npt.NDArray[np.floating[Any]]:
        k1, k2, _, _, k3, k4, k5, k6 = (c + [0.0] * 8)[:8]
        r2 = r * r
        out: npt.NDArray[np.floating[Any]] = (
            r * (1 + k1 * r2 + k2 * r2**2 + k3 * r2**3) / (1 + k4 * r2 + k5 * r2**2 + k6 * r2**3)
        )
        return out

    r = np.linspace(0.0, 0.8, 200)  # well inside the Brown fit's valid range
    px = np.abs(radial(_ZED_TOP_RATIONAL, r) - radial(_ZED_TOP_BROWN, r)) * _ZED_TOP_K["fx"]
    assert px.max() < 0.05


def test_the_wrist_calibrations_pass_the_corner_check(_manifest_scene_mod: object) -> None:
    """Real fixtures: the committed wrist Arducam calibrations are monotonic to their corners."""
    path = _repo_root() / "robots/openarm/robot.yaml"
    robot = RobotDescription.from_yaml(str(path))
    sensors = robot.sensors
    for s in sensors:
        if s.name in ("wrist_left", "wrist_right"):
            assert s.intrinsics is not None
            k = s.intrinsics.model_dump()
            _manifest_scene_mod.check_radial_reaches_corners(s.name, k, k["distortion_coeffs"])  # type: ignore[attr-defined]


def test_rational_polynomial_is_a_schema_model() -> None:
    from openral_core import IntrinsicsPinhole

    k = IntrinsicsPinhole(
        **_ZED_TOP_K, distortion_model="rational_polynomial", distortion_coeffs=_ZED_TOP_RATIONAL
    )
    assert IntrinsicsPinhole.model_validate_json(k.model_dump_json()) == k


def test_blur_softens_without_shifting_or_darkening(_manifest_scene_mod: object) -> None:
    blur = _manifest_scene_mod.blur_rgb  # type: ignore[attr-defined]
    rng = np.random.default_rng(0)
    img = rng.integers(0, 256, size=(40, 60, 3), dtype=np.uint8)
    assert blur(img, 0.0) is img
    out = blur(img, 0.9)
    assert out.shape == img.shape and out.dtype == np.uint8
    assert abs(float(out.mean()) - float(img.mean())) < 0.5
    assert float(np.abs(np.diff(out.astype(float), axis=1)).mean()) < float(
        np.abs(np.diff(img.astype(float), axis=1)).mean()
    )
    dot = np.zeros((11, 11, 3), dtype=np.uint8)
    dot[5, 5] = 255
    peak = np.unravel_index(np.argmax(blur(dot, 1.0)[..., 0]), (11, 11))
    assert tuple(int(i) for i in peak) == (5, 5)


def test_image_blur_option_is_bounded() -> None:
    from openral_sim.backends.isaac_sim import IsaacSimOptions
    from pydantic import ValidationError

    assert IsaacSimOptions().image_blur_sigma_px == 0.0
    assert IsaacSimOptions(image_blur_sigma_px=0.9).image_blur_sigma_px == 0.9
    with pytest.raises(ValidationError):
        IsaacSimOptions(image_blur_sigma_px=-0.1)
    with pytest.raises(ValidationError):
        IsaacSimOptions(image_blur_sigma_px=6.0)


def test_relight_matches_exposure_and_auto_exposure_hits_target(
    _manifest_scene_mod: object,
) -> None:
    """One stop of scene-linear gain through the inverse op-6 tonemap is monotone, keeps
    black at black, and the AE gain brings a dark frame's mean luma to the target."""
    relight = _manifest_scene_mod.relight_rgb  # type: ignore[attr-defined]
    ae_gain = _manifest_scene_mod.auto_exposure_gain  # type: ignore[attr-defined]
    ramp = np.repeat(np.arange(256, dtype=np.uint8)[None, :, None], 3, axis=2)
    up = relight(ramp, (2.0, 2.0, 2.0)).astype(int)
    assert up[0, 0, 0] == 0 and (np.diff(up[0, :, 0]) >= 0).all() and (up >= ramp).all()
    assert (relight(ramp, (1.0, 1.0, 1.0)) == ramp).all()
    rng = np.random.default_rng(0)
    dark = rng.integers(10, 90, size=(64, 96, 3), dtype=np.uint8)
    g = ae_gain(dark, 107.0, (1.0, 1.0, 1.2))
    lit = relight(dark, (g, g, 1.2 * g)).astype(float) @ np.array([0.299, 0.587, 0.114])
    assert g > 1.0 and abs(float(lit.mean()) - 107.0) < 3.0


def test_camera_image_post_needs_exposure_ev() -> None:
    from openral_sim.backends.isaac_sim import IsaacSimOptions
    from pydantic import ValidationError

    post = {"wrist_left": {"blur_sigma_px": 1.5, "auto_exposure_target": 107}}
    opts = IsaacSimOptions(exposure_ev=-1.0, image_blur_sigma_px=0.9, camera_image_post=post)
    assert opts.camera_image_post["wrist_left"].blur_sigma_px == 1.5
    IsaacSimOptions(camera_image_post={"wrist_left": {"blur_sigma_px": 1.5}})  # blur alone: fine
    with pytest.raises(ValidationError):
        IsaacSimOptions(camera_image_post=post)
    with pytest.raises(ValidationError):
        IsaacSimOptions(exposure_ev=-1.0, camera_image_post={"w": {"white_balance_rgb": (0, 1, 1)}})


def test_measured_followers_and_finger_coupling_are_rejected_together() -> None:
    """``measured`` re-sends the uncoupled target before every substep, so the coupling
    would be silently inactive (#421 review)."""
    from openral_sim.backends.isaac_sim import IsaacSimOptions
    from pydantic import ValidationError

    IsaacSimOptions(gripper_followers_track="measured")
    IsaacSimOptions(gripper_finger_coupling_rad=0.05)
    with pytest.raises(ValidationError, match="set only one"):
        IsaacSimOptions(gripper_followers_track="measured", gripper_finger_coupling_rad=0.05)


def test_robot_material_recolour_targets_only_matching_robot_materials(
    _manifest_scene_mod: object,
) -> None:
    """OpenArm's upstream `.dae` meshes ship a "matte_black" at diffuse 0.247 (renders grey);
    the recolour sets only matching materials bound under the robot prim."""
    pytest.importorskip("pxr")
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade

    stage = Usd.Stage.CreateInMemory()

    def material(path: str, rgb: tuple[float, float, float]) -> object:
        mat = UsdShade.Material.Define(stage, path)
        sh = UsdShade.Shader.Define(stage, f"{path}/Shader")
        sh.CreateIdAttr("UsdPreviewSurface")
        sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*rgb))
        mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
        return mat

    black = material("/World/robot/Looks/palette_01_matte_black_001_material", (0.247,) * 3)
    silver = material("/World/robot/Looks/palette_00_metal_silver_001_material", (0.65,) * 3)
    shelf = material("/World/Looks/shelf_matte_black_material", (0.5,) * 3)  # not the robot's
    for prim_path, mat in (
        ("/World/robot/link1/visual_a", black),
        ("/World/robot/link1/visual_b", silver),
        ("/World/shelf/mesh", shelf),
    ):
        UsdShade.MaterialBindingAPI.Apply(UsdGeom.Mesh.Define(stage, prim_path).GetPrim()).Bind(mat)

    changed = _manifest_scene_mod.recolor_robot_materials(  # type: ignore[attr-defined]
        stage, "/World/robot", {"*matte_black*": [0.03, 0.03, 0.03]}
    )
    assert list(changed) == ["/World/robot/Looks/palette_01_matte_black_001_material"]

    def diffuse(path: str) -> tuple[float, ...]:
        shader = UsdShade.Shader(stage.GetPrimAtPath(f"{path}/Shader"))
        return tuple(shader.GetInput("diffuseColor").Get())

    assert diffuse("/World/robot/Looks/palette_01_matte_black_001_material") == pytest.approx(
        (0.03, 0.03, 0.03)
    )
    assert diffuse("/World/robot/Looks/palette_00_metal_silver_001_material") == pytest.approx(
        (0.65, 0.65, 0.65)
    )
    assert diffuse("/World/Looks/shelf_matte_black_material") == pytest.approx((0.5, 0.5, 0.5))


def test_robot_material_recolour_writes_the_connected_material_input(
    _manifest_scene_mod: object,
) -> None:
    """Isaac's URDF importer exposes the colour as a Material interface input that the
    shader's diffuseColor is connected to; the recolour must write that source."""
    pytest.importorskip("pxr")
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade

    stage = Usd.Stage.CreateInMemory()
    mat = UsdShade.Material.Define(stage, "/World/robot/Materials/palette_01_matte_black")
    iface = mat.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f)
    iface.Set(Gf.Vec3f(0.05, 0.05, 0.05))
    sh = UsdShade.Shader.Define(stage, "/World/robot/Materials/palette_01_matte_black/S")
    sh.CreateIdAttr("UsdPreviewSurface")
    sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(iface)
    mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
    mesh = UsdGeom.Mesh.Define(stage, "/World/robot/link1/visual").GetPrim()
    UsdShade.MaterialBindingAPI.Apply(mesh).Bind(mat)

    _manifest_scene_mod.recolor_robot_materials(  # type: ignore[attr-defined]
        stage, "/World/robot", {"*matte_black*": [0.01, 0.01, 0.01]}
    )
    assert tuple(iface.Get()) == pytest.approx((0.01, 0.01, 0.01))


def test_robot_material_colours_are_validated() -> None:
    from openral_sim.backends.isaac_sim import IsaacSimOptions
    from pydantic import ValidationError

    opts = IsaacSimOptions(robot_material_colors={"*matte_black*": (0.03, 0.03, 0.03)})
    assert opts.robot_material_colors["*matte_black*"] == (0.03, 0.03, 0.03)
    with pytest.raises(ValidationError, match="RGB in"):
        IsaacSimOptions(robot_material_colors={"*": (1.2, 0.0, 0.0)})


def test_robot_material_recolour_reaches_instanced_visuals(_manifest_scene_mod: object) -> None:
    """Isaac's URDF importer instances the visuals, so their materials are read-only
    instance proxies: the recolour de-instances only the instances holding a match."""
    pytest.importorskip("pxr")
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade

    stage = Usd.Stage.CreateInMemory()
    proto = "/Prototypes/link_visual"
    mesh = UsdGeom.Mesh.Define(stage, f"{proto}/mesh").GetPrim()
    mat = UsdShade.Material.Define(stage, f"{proto}/Looks/palette_01_matte_black")
    mat.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.05, 0.05, 0.05))
    UsdShade.MaterialBindingAPI.Apply(mesh).Bind(mat)
    collider = stage.DefinePrim("/World/robot/link1/collisions")
    collider.GetReferences().AddInternalReference(proto)
    collider.SetInstanceable(True)
    visual = stage.DefinePrim("/World/robot/link1/visuals")
    visual.GetReferences().AddInternalReference(proto)
    visual.SetInstanceable(True)
    stage.GetPrimAtPath("/Prototypes").SetActive(False)
    assert stage.GetPrimAtPath("/World/robot/link1/visuals/mesh").IsInstanceProxy()

    changed = _manifest_scene_mod.recolor_robot_materials(  # type: ignore[attr-defined]
        stage, "/World/robot", {"*matte_black*": [0.01, 0.01, 0.01]}
    )
    assert changed
    for root in ("visuals", "collisions"):
        prim = stage.GetPrimAtPath(f"/World/robot/link1/{root}/mesh")
        bound, _ = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()
        assert tuple(bound.GetInput("diffuseColor").Get()) == pytest.approx((0.01, 0.01, 0.01))


def _noisy(x: float, y: float, yaw: float, **noise: object) -> dict[str, object]:
    base: dict[str, object] = {
        "xy_sigma_m": [0.01, 0.01],
        "yaw_sigma_deg": 10.0,
        "clip_sigma": 2.0,
        "keep_inside_xy": None,
        "max_tries": 200,
    }
    return {"xyz": [x, y, 0.2], "yaw": yaw, "pose_noise": {**base, **noise}}


def test_object_pose_noise_is_seeded_truncated_and_collision_free(
    _manifest_scene_mod: object,
) -> None:
    """Two tote cartons (OpenArm pick-and-place E14 footprints) 8 mm apart, inside a tote floor."""
    mod = _manifest_scene_mod
    sample = mod.sample_object_poses  # type: ignore[attr-defined]
    overlap = mod._rects_overlap  # type: ignore[attr-defined]
    corners = mod._rect_corners  # type: ignore[attr-defined]
    tote = [[-0.14, -0.18], [0.094, 0.168]]
    objs = [
        _noisy(0.04, 0.07, -1.57, keep_inside_xy=tote),
        _noisy(0.04, -0.01, -1.57, keep_inside_xy=tote),
        {"xyz": [-0.06, -0.09, 0.2], "yaw": 0.0},  # no noise: always declared
    ]
    foot = [(0.0, 0.0, 0.0368, 0.0175)] * 3
    first = sample(objs, foot, np.random.default_rng(7))
    assert first == sample(objs, foot, np.random.default_rng(7))
    assert first != sample(objs, foot, np.random.default_rng(8))
    for seed in range(200):
        poses = sample(objs, foot, np.random.default_rng(seed))
        assert poses[2] == (-0.06, -0.09, 0.0, "declared")
        quads = [corners(x, y, yaw, f) for (x, y, yaw, _), f in zip(poses, foot, strict=True)]
        for (x, y, yaw, status), obj in zip(poses[:2], objs[:2], strict=True):
            assert status == "sampled"
            assert abs(x - obj["xyz"][0]) <= 0.02 + 1e-12  # type: ignore[index]
            assert abs(y - obj["xyz"][1]) <= 0.02 + 1e-12  # type: ignore[index]
            assert abs(yaw - obj["yaw"]) <= np.radians(20) + 1e-12
        assert not overlap(quads[0], quads[1], 0.002)
        for q in quads[:2]:
            assert np.all(q >= np.add(tote[0], 0.002)) and np.all(q <= np.subtract(tote[1], 0.002))


def test_object_pose_noise_falls_back_to_the_declared_pose(_manifest_scene_mod: object) -> None:
    sample = _manifest_scene_mod.sample_object_poses  # type: ignore[attr-defined]
    # A carton wider than its keep-inside box can never be placed.
    objs = [_noisy(0.0, 0.0, 0.0, keep_inside_xy=[[-0.01, -0.01], [0.01, 0.01]], max_tries=5)]
    assert sample(objs, [(0.0, 0.0, 0.03, 0.03)], np.random.default_rng(0)) == [
        (0.0, 0.0, 0.0, "declared_fallback")
    ]


def test_object_pose_noise_schema() -> None:
    from openral_sim.backends.isaac_sim import IsaacSimOptions

    opts = IsaacSimOptions(
        objects=[
            {
                "usd": "isaac:Isaac/Props/YCB/Axis_Aligned_Physics/003_cracker_box.usd",
                "name": "cracker_box",
                "xyz": (0.0, 0.0, 0.2),
                "dynamic": True,
                "pose_noise": {"xy_sigma_m": (0.01, 0.005), "yaw_sigma_deg": 6.0},
            }
        ]
    )
    noise = opts.objects[0].pose_noise
    assert noise is not None and noise.clip_sigma == 2.0 and noise.keep_inside_xy is None
    with pytest.raises(ValueError, match="xy_sigma_m"):
        IsaacSimOptions(
            objects=[
                {
                    "usd": "a.usd",
                    "name": "a",
                    "xyz": (0, 0, 0),
                    "dynamic": True,
                    "pose_noise": {"xy_sigma_m": (-1, 0)},
                }
            ]
        )
    with pytest.raises(ValueError, match="keep_inside_xy"):
        IsaacSimOptions(
            objects=[
                {
                    "usd": "a.usd",
                    "name": "a",
                    "xyz": (0, 0, 0),
                    "dynamic": True,
                    "pose_noise": {"keep_inside_xy": ((0.1, 0.0), (0.0, 0.1))},
                }
            ]
        )


def test_render_desc_scales_rgb_rasters_and_can_drop_depth() -> None:
    """OpenArm π0.5 speed knobs: wrists rendered at 224 px high keep their field of view."""
    from openral_sim.backends.isaac_sim import _render_desc

    path = _repo_root() / "robots/openarm/robot.yaml"
    desc = RobotDescription.from_yaml(str(path))
    desc = desc.model_copy(update={"sensors": desc.sensors})
    before = {s.name: s for s in desc.sensors}
    out, scale = _render_desc(desc, {"wrist_left": 224, "wrist_right": 224}, depth_cameras=False)
    after = {s.name: s for s in out.sensors}
    assert not any(s.modality == "depth" for s in out.sensors)
    assert any(s.modality == "depth" for s in desc.sensors)  # the manifest has one to drop
    for name in ("wrist_left", "wrist_right"):
        k0, k1 = before[name].intrinsics, after[name].intrinsics
        assert k0 is not None and k1 is not None
        assert k1.height == 224 and scale[name] == pytest.approx(224 / k0.height)
        assert k1.width == round(k0.width * scale[name])
        # Same field of view: focal length over raster is unchanged.
        assert k1.fx / k1.width == pytest.approx(k0.fx / k0.width, rel=2e-3)
        assert k1.distortion_coeffs == k0.distortion_coeffs
    untouched = [n for n, s in before.items() if s.modality == "rgb" and n not in scale]
    assert all(after[n].intrinsics == before[n].intrinsics for n in untouched)


def test_a_depth_camera_takes_an_explicit_render_override() -> None:
    """#418 restock: head_zed (1920x1080 manifest) rendered at 960x540 on the scene's ask."""
    from openral_sim.backends.isaac_sim import _render_desc

    desc = RobotDescription.from_yaml(str(_repo_root() / "robots/openarm/robot.yaml"))
    k0 = next(s for s in desc.sensors if s.name == "head_zed").intrinsics
    assert k0 is not None and (k0.width, k0.height) == (1920, 1080)
    out, scale = _render_desc(desc, {"head_zed": 540}, depth_cameras=True)
    k1 = next(s for s in out.sensors if s.name == "head_zed").intrinsics
    assert k1 is not None and (k1.width, k1.height) == (960, 540)
    assert k1.fx / k1.width == pytest.approx(k0.fx / k0.width, rel=2e-3)
    assert scale == {"head_zed": 0.5}
    # Not named: the manifest raster (3d250308).
    assert _render_desc(desc, {}, depth_cameras=True)[0] == desc


def test_render_options_are_validated() -> None:
    from openral_sim.backends.isaac_sim import IsaacSimOptions

    opts = IsaacSimOptions(camera_render_height={"top": 224}, depth_cameras=False)
    assert opts.depth_cameras is False
    with pytest.raises(ValueError, match="camera_render_height"):
        IsaacSimOptions(camera_render_height={"top": 8})
    with pytest.raises(ValueError, match="physics_substeps"):
        IsaacSimOptions(physics_substeps=2)  # type: ignore[call-arg]  # reason: asserts the removed knob is rejected


def test_joint_drive_gains_become_importer_pattern_dicts(_manifest_scene_mod: object) -> None:
    from openral_sim.backends.isaac_sim import IsaacSimOptions

    drive_gain_overrides = _manifest_scene_mod.drive_gain_overrides  # type: ignore[attr-defined]

    gains = {"joint[123]$": (70.0, 2.75), "joint[567]$": (10.0, 0.7)}
    opts = IsaacSimOptions(joint_drive_gains=gains)
    stiffness, damping = drive_gain_overrides(
        {k: list(v) for k, v in opts.joint_drive_gains.items()}
    )
    # Catch-all default first, so joints no pattern names keep the stiff default.
    assert list(stiffness) == [".*", "joint[123]$", "joint[567]$"]
    assert stiffness[".*"] == 1000.0 and damping[".*"] == 100.0
    assert stiffness["joint[567]$"] == 10.0 and damping["joint[567]$"] == 0.7
    assert drive_gain_overrides(None) == ({".*": 1000.0}, {".*": 100.0})
    with pytest.raises(ValueError, match="joint_drive_gains"):
        IsaacSimOptions(joint_drive_gains={"joint1": (-1.0, 0.0)})
    with pytest.raises(ValueError):
        IsaacSimOptions(joint_drive_gains={"joint[": (1.0, 0.0)})


def test_color_lut_option_validates_and_maps_per_channel(_manifest_scene_mod: object) -> None:
    from openral_sim.backends.isaac_sim import IsaacCameraImagePost

    apply_color_lut = _manifest_scene_mod.apply_color_lut  # type: ignore[attr-defined]
    lut = ([v // 2 for v in range(256)], list(range(256)), [255 - v for v in range(256)])
    post = IsaacCameraImagePost(color_lut_rgb=lut)
    img = np.arange(4 * 5 * 3, dtype=np.uint8).reshape(4, 5, 3) * 3
    out = apply_color_lut(img, post.model_dump(mode="json")["color_lut_rgb"])
    assert (out[..., 0] == img[..., 0] // 2).all()
    assert (out[..., 1] == img[..., 1]).all()
    assert (out[..., 2] == 255 - img[..., 2]).all()
    with pytest.raises(ValueError, match="color_lut_rgb"):
        IsaacCameraImagePost(color_lut_rgb=(list(range(255)), list(range(256)), list(range(256))))
    with pytest.raises(ValueError, match="color_lut_rgb"):
        IsaacCameraImagePost(color_lut_rgb=([256] * 256, list(range(256)), list(range(256))))


def test_gripper_joint_curve_maps_commands_and_states_through_the_curve(
    _manifest_scene_mod: object,
) -> None:
    """OpenArm right jaw: reading -0.28 on a 6 cm carton <-> URDF finger -0.69; open stays 1:1.
    A command lands on the finger through the curve and the finger reads back through it."""
    from openral_core.exceptions import ROSConfigError
    from openral_sim.backends.isaac_sim import IsaacSimOptions, _curve_gripper_specs
    from openral_sim.registry import ROBOTS

    mod: Any = _manifest_scene_mod
    curve = [(0.0, 0.0), (-0.28, -0.69), (-0.785, -0.785)]
    spec = _build_robot_spec(ROBOTS.get("openarm")(), "openarm")
    _curve_gripper_specs(spec, {"right_gripper": curve})
    g = next(g for g in spec["grippers"] if g["name"] == "right_gripper")
    assert mod.manifest_to_urdf_gripper(g, -0.28) == pytest.approx(-0.69)
    assert mod.manifest_to_urdf_gripper(g, -0.785) == pytest.approx(-0.785)
    assert mod.manifest_to_urdf_gripper(g, -0.14) == pytest.approx(-0.345)
    m_pts, u_pts = mod._curve_by_urdf(g["curve"])
    assert float(np.interp(-0.69, u_pts, m_pts)) == pytest.approx(-0.28)
    with pytest.raises(ROSConfigError, match="gripper_joint_curve"):
        _curve_gripper_specs(spec, {"right_joint1": curve})
    with pytest.raises(ValueError, match="monotonic"):
        IsaacSimOptions(
            gripper_joint_curve={"right_gripper": [(0.0, 0.0), (-0.3, 0.1), (-0.7, -0.7)]}
        )


def test_finger_coupling_holds_the_free_finger_at_the_stalled_one(
    _manifest_scene_mod: object,
) -> None:
    """One motor for both OpenArm fingers: a finger may close at most `margin` past its
    partner's mirrored position; opening is never limited; free fingers close together."""
    from openral_sim.registry import ROBOTS

    mod: Any = _manifest_scene_mod
    spec = _build_robot_spec(ROBOTS.get("openarm")(), "openarm")
    g = next(g for g in spec["grippers"] if g["name"] == "right_gripper")
    f = g["followers"][0]
    idx = {g["leader"]: 0, f["dof"]: 1}

    def mirror(lead: float) -> float:
        return float(f["multiplier"] * lead + f["offset"])

    closed, opened = g["closed"], g["open"]
    cmd = np.array([closed, mirror(closed)], dtype=np.float32)
    # Leader stalled near open on the object, follower already nearly shut: follower held.
    q = np.array([0.88 * opened, mirror(0.05 * opened)], dtype=np.float32)
    out = mod.couple_finger_targets(cmd, q, [g], idx, 0.1)
    assert out[0] == pytest.approx(closed)
    assert (out[1] - f["offset"]) / f["multiplier"] == pytest.approx(
        0.88 * opened - 0.1 * np.sign(opened - closed), abs=1e-5
    )
    # Both free and level: each leads the other by at most the margin per step (the pair
    # closes together, ~margin x control rate).
    q_level = np.array([0.5 * opened, mirror(0.5 * opened)], dtype=np.float32)
    step = mod.couple_finger_targets(cmd, q_level, [g], idx, 0.1)
    toward_closed = 0.1 * np.sign(closed - opened)
    assert step[0] == pytest.approx(0.5 * opened + toward_closed, abs=1e-5)
    assert step[1] == pytest.approx(mirror(0.5 * opened + toward_closed), abs=1e-5)
    # Opening is never limited.
    cmd_open = np.array([opened, mirror(opened)], dtype=np.float32)
    assert np.allclose(mod.couple_finger_targets(cmd_open, q, [g], idx, 0.1), cmd_open)
    # With velocities: a partner still closing freely holds nothing back, so the pair closes
    # at drive speed; a stalled partner (qd = 0) still holds at the margin.
    v_close = 3.0 * np.sign(closed - opened)  # leader units, rad/s toward closed
    qd = np.array([v_close, f["multiplier"] * v_close], dtype=np.float32)
    assert np.allclose(mod.couple_finger_targets(cmd, q_level, [g], idx, 0.1, qd=qd), cmd)
    held = mod.couple_finger_targets(cmd, q, [g], idx, 0.1, qd=np.zeros(2, np.float32))
    assert np.allclose(held, out)


# ── sidecar side: IsaacSceneBase.reset renders after the warmup hook ─────────


def test_reset_renders_after_the_warmup_hook(_manifest_scene_mod: object) -> None:
    """The reset image must come from the physics state its joint state is read at.

    ``_after_warmup`` may step physics without rendering (the manifest scene's
    hold correction under soft drives: up to 90 steps); the image grabbed before
    it would then be ~1.5 s older than the state it is paired with.
    """
    import _isaac_scene_base  # tools/ is on sys.path via the fixture

    calls: list[tuple[str, bool | None]] = []

    class World:
        def reset(self) -> None:
            calls.append(("reset", None))

        def step(self, render: bool = False) -> None:
            calls.append(("step", render))

    class Scene(_isaac_scene_base.IsaacSceneBase):  # type: ignore[misc]  # reason: Any-typed tools base
        warmup_steps = 2

        def _after_warmup(self) -> None:
            for _ in range(3):
                self._world.step(render=False)

        def _images(self) -> dict[str, Any]:
            calls.append(("observe", None))
            return {}

        def _state(self) -> Any:
            return np.zeros(1, dtype=np.float32)

    scene = Scene(obs_height=1, obs_width=1, instruction="", success_key="s", max_steps=1)
    scene._world = World()
    scene.reset(seed=0)

    steps = [c for c in calls if c[0] == "step"]
    assert steps[:2] == [("step", True)] * 2  # warmup renders
    assert steps[2:5] == [("step", False)] * 3  # the hook's unrendered settling
    # One rendered step after the hook, and nothing between it and the observation.
    assert calls[-2:] == [("step", True), ("observe", None)]


def test_object_pose_noise_yaw_offsets_pick_one_orientation(_manifest_scene_mod: object) -> None:
    """``(0, 90)`` offsets: every draw is square or quarter-turned, both occur."""
    import numpy as np

    sample = _manifest_scene_mod.sample_object_poses  # type: ignore[attr-defined]
    obj = _noisy(0.0, 0.0, 0.0, yaw_sigma_deg=3.0, yaw_offsets_deg=[0.0, 90.0])
    yaws = [
        np.degrees(sample([obj], [(0, 0, 0.03, 0.05)], np.random.default_rng(s))[0][2])
        for s in range(60)
    ]
    near0 = [y for y in yaws if abs(y) <= 6.0]
    near90 = [y for y in yaws if abs(y - 90.0) <= 6.0]
    assert len(near0) + len(near90) == len(yaws)
    assert near0 and near90


def test_object_pose_noise_single_offset_keeps_layouts(_manifest_scene_mod: object) -> None:
    import numpy as np

    sample = _manifest_scene_mod.sample_object_poses  # type: ignore[attr-defined]
    rect = [(0, 0, 0.03, 0.05)]
    old = sample([_noisy(0.0, 0.0, 0.0)], rect, np.random.default_rng(7))
    new = sample([_noisy(0.0, 0.0, 0.0, yaw_offsets_deg=[0.0])], rect, np.random.default_rng(7))
    assert old == new


def test_a_depth_camera_renders_at_its_manifest_raster_not_the_policy_width(
    _manifest_scene_mod: Any,
) -> None:
    """#418 restock: the OpenArm head_zed (manifest 1920x1080) rendered at 512x288 because a
    depth camera was capped at the scene's observation_width -- a policy setting. A carton
    was ~31 px where the real ZED sees ~110, so the tracker's detector could not find it.
    A depth camera's raster comes from its sensor spec."""
    zed = next(
        s
        for s in RobotDescription.from_yaml(str(_repo_root() / "robots/openarm/robot.yaml")).sensors
        if s.name == "head_zed"
    )
    assert zed.intrinsics is not None
    meta = {"modality": zed.modality, "intrinsics": zed.intrinsics.model_dump()}
    assert _manifest_scene_mod.camera_resolution(meta, 512, 384) == (1920, 1080)


# ── #418: the Robotiq's mimic followers move with their leader ───────────────


@pytest.fixture(scope="module")
def droid_grippers() -> list[dict[str, Any]]:
    desc = RobotDescription.from_yaml(str(_repo_root() / "robots/droid_franka_robotiq/robot.yaml"))
    grippers = _build_robot_spec(desc, "droid_franka_robotiq")["grippers"]
    assert grippers, "the DROID spec carries its Robotiq gripper"
    return list(grippers)


def test_droid_followers_get_the_leaders_velocity_cap(
    _manifest_scene_mod: Any, droid_grippers: list[dict[str, Any]]
) -> None:
    """The URDF gives the 2F-85's followers 0.5 rad/s (28.65 deg/s) against the leader's
    5.0: imported as caps, they crept ~2 deg per tick behind a closing jaw (Spark probe,
    2026-10-21). Every follower is raised to |multiplier| x the leader's cap."""
    (g,) = droid_grippers
    caps: dict[str, float | None] = {g["leader"]: 286.4789}
    caps.update({f["dof"]: 28.64789 for f in g["followers"]})
    raised = _manifest_scene_mod.follower_velocity_caps(droid_grippers, caps)
    assert set(raised) == {f["dof"] for f in g["followers"]}
    for f in g["followers"]:
        assert raised[f["dof"]] == pytest.approx(abs(float(f["multiplier"])) * 286.4789)
    # Never lowers a cap, and a leader without one raises nothing.
    assert (
        _manifest_scene_mod.follower_velocity_caps(
            droid_grippers, {**caps, **{f["dof"]: 1e4 for f in g["followers"]}}
        )
        == {}
    )
    assert _manifest_scene_mod.follower_velocity_caps(droid_grippers, {g["leader"]: None}) == {}


def test_droid_followers_track_the_measured_leader(
    _manifest_scene_mod: Any, droid_grippers: list[dict[str, Any]]
) -> None:
    """`gripper_followers_track: measured`: a contact-stalled leader (measured 0.1 rad,
    commanded 0.7) holds every follower at the mimic of 0.1, as the real four-bar does."""
    (g,) = droid_grippers
    names = [g["leader"], *(f["dof"] for f in g["followers"]), "panda_joint1"]
    dof_index = {n: i for i, n in enumerate(names)}
    target = np.full(len(names), 0.7, np.float32)
    q = np.full(len(names), 0.3, np.float32)
    q[dof_index[g["leader"]]] = 0.1
    out = _manifest_scene_mod.mimic_follower_targets(target, q, droid_grippers, dof_index)
    for f in g["followers"]:
        want = float(f["multiplier"]) * 0.1 + float(f["offset"])
        assert out[dof_index[f["dof"]]] == pytest.approx(want, abs=1e-6)
    assert out[dof_index[g["leader"]]] == pytest.approx(0.7)  # the leader keeps its command
    assert out[dof_index["panda_joint1"]] == pytest.approx(0.7)
    assert target[dof_index[g["followers"][0]["dof"]]] == pytest.approx(0.7)  # a copy


def test_openamrobot_lidar_fan_is_cast_from_its_mount_not_the_base(
    _manifest_scene_mod: object,
) -> None:
    """OpenAMRobot's lidar sits 0.33 m ahead of the base, turned by yaw pi.

    The sidecar cast the fan from the base at base heading while /scan is stamped in
    the lidar frame, so every return came out mirrored front to back and SLAM mapped
    forward driving as reverse (Isaac warehouse, 2026-11-05: odom +6.97 m, map -4.72 m).
    """
    mod: Any = _manifest_scene_mod
    manifest = Path(__file__).resolve().parents[2] / "robots" / "openamrobot_v2" / "robot.yaml"
    desc = RobotDescription.from_yaml(str(manifest))
    lidar = _sensor_dict(next(s for s in desc.sensors if s.name == "base_scan"))
    assert lidar["parent_frame"] == "lidar_link"
    # lidar_link in the root frame, from the vendored URDF: base_footprint -> base_link
    # -> lidar_link (0.330, 0, 0.124, yaw pi); the mount itself is identity.
    root_to_lidar = mod.mount_matrix([0.33, 0.0, 0.124, 0.0, 0.0, np.pi]) @ mod.mount_matrix(
        lidar["static_transform_xyz_rpy"]
    )
    x, y, z, _yaw = mod.lidar_world_pose((0.0, 0.0, 0.0, 0.0), root_to_lidar)
    assert (x, y) == pytest.approx((0.33, 0.0))

    assert z == pytest.approx(0.124)

    def wall_ahead(start: tuple[float, float, float], d: Any, span: float) -> Any:
        """The PhysX query (`raycast_closest`), over a wall at world x = 3 m."""
        if d[0] <= 1e-9:
            return None
        dist = (3.0 - start[0]) / d[0]
        return {"hit": True, "distance": dist, "rigidBody": "/wall"} if 0 <= dist <= span else None

    from types import SimpleNamespace

    def scan(root_to_lidar: Any) -> Any:
        """The scene's own `_scan_ranges`, on the state `build` leaves it in."""
        scene = SimpleNamespace(
            _scan_query=SimpleNamespace(raycast_closest=wall_ahead),
            _lidar={"n_channels": 360, "range_min_m": 0.0, "range_max_m": 12.0},
            _spawn=(0.0, 0.0, 0.0, 0.0),
            _base_pose=[0.0, 0.0, 0.0],
            _root_to_lidar=root_to_lidar,
            _scan_z=0.30,
            _robot_prim="/openamrobot",
            # A kinematic base at its spawn (IsaacManifestScene._planar_world's own case).
            _planar_world=lambda: mod.compose_planar((0.0, 0.0, 0.0, 0.0), [0.0, 0.0, 0.0]),
        )
        return mod.IsaacManifestScene._scan_ranges(scene)

    mounted = scan(root_to_lidar)
    # The lidar frame faces backwards: its -pi beam (index 0) looks along the robot's
    # +x, from 0.33 m ahead of the base; its 0 beam (index 180) looks behind: nothing.
    assert float(mounted[0]) == pytest.approx(3.0 - 0.33)
    assert float(mounted[180]) == pytest.approx(12.0)
    # The old base-frame fan: the wall shows up at the 0 beam, 3 m out (mirrored).
    base = scan(None)
    assert float(base[180]) == pytest.approx(3.0)
    assert float(base[0]) == pytest.approx(12.0)


def _world_all(inside: str | None, *bodies: tuple[float, str]) -> object:
    """PhysX's ``raycast_all(start, dir, span, report_fn)`` over bodies at +x distances.

    ``inside`` is a collider the ray STARTS in (PhysX reports it at distance 0, the
    initial overlap); ``bodies`` are ``(x_from_origin_m, prim_path)`` ahead.
    """
    from types import SimpleNamespace

    def raycast_all(start: tuple[float, float, float], _d: object, span: float, report) -> bool:  # type: ignore[no-untyped-def]  # reason: PhysX callback shape
        if inside is not None:
            report(SimpleNamespace(distance=0.0, rigid_body=inside, collision=inside))
        for x, prim in sorted(bodies):
            distance = x - start[0]
            if 0.0 <= distance <= span and not report(
                SimpleNamespace(distance=distance, rigid_body=prim, collision=prim)
            ):
                break
        return True

    return raycast_all


def test_a_lidar_inside_the_chassis_collider_still_sees_the_wall(
    _manifest_scene_mod: object,
) -> None:
    """OpenAMRobot's lidar sits inside the chassis collision box (Isaac, 2026-11-05).

    PhysX reports a ray that starts inside a shape as a hit at distance 0. The
    closest-hit walk stepped 1 mm per self hit and read range_max for the beam (no
    beam returned in full_warehouse; the SLAM map stayed empty). With every hit
    reported, the robot's own are dropped and the wall is the range.
    """
    resolve_beam_range = _manifest_scene_mod.resolve_beam_range  # type: ignore[attr-defined]

    def closest_inside(start: object, _d: object, span: float) -> dict[str, object]:
        del start, span
        return {"hit": True, "distance": 0.0, "rigidBody": "/panda/base_link"}

    stuck = resolve_beam_range(closest_inside, range_min_m=0.05, **_BEAM)
    assert stuck == pytest.approx(12.0), "the closest-hit walk cannot leave a collider it starts in"
    got = resolve_beam_range(
        closest_inside,
        range_min_m=0.05,
        raycast_all=_world_all(
            "/panda/base_link", (0.30, "/panda/wheel_left"), (3.0, "/World/wall")
        ),
        **_BEAM,
    )
    assert got == pytest.approx(3.0, abs=1e-6)


def test_raycast_all_keeps_a_near_world_hit_and_misses_read_range_max(
    _manifest_scene_mod: object,
) -> None:
    resolve_beam_range = _manifest_scene_mod.resolve_beam_range  # type: ignore[attr-defined]

    near = resolve_beam_range(
        None,
        range_min_m=0.05,
        raycast_all=_world_all("/panda/base_link", (0.25, "/World/toe_kick"), (3.0, "/World/w")),
        **_BEAM,
    )
    assert near == pytest.approx(0.25, abs=1e-6)
    empty = resolve_beam_range(
        None, range_min_m=0.05, raycast_all=_world_all("/panda/base_link"), **_BEAM
    )
    assert empty == pytest.approx(12.0)


def _amr_urdf_dof_names() -> list[str]:
    """The OpenAMRobot 2.0 URDF's movable joints, in file order."""
    import xml.etree.ElementTree as ET

    urdf = Path(__file__).resolve().parents[2] / "robots/openamrobot_v2/openamrobot_v2.urdf"
    root = ET.parse(urdf).getroot()
    return [j.get("name", "") for j in root.iter("joint") if j.get("type") != "fixed"]


def test_gravity_feed_forward_covers_the_amr_arms_and_nothing_else(
    _manifest_scene_mod: object,
) -> None:
    """The AMR aisle scene's pattern feeds forward the 14 arm joints: not the lift, not
    the fingers, not the planar base."""
    gravity_feed_forward_dofs = _manifest_scene_mod.gravity_feed_forward_dofs  # type: ignore[attr-defined]

    names = _amr_urdf_dof_names()
    pairs = gravity_feed_forward_dofs({r"openarm_(left|right)_joint[1-7]": 1.0}, names)
    assert sorted(names[i] for i, _ in pairs) == sorted(
        f"openarm_{side}_joint{j}" for side in ("left", "right") for j in range(1, 8)
    )
    assert {k for _, k in pairs} == {1.0}


def _shipped_isaac_gravity() -> dict[str, tuple[str, dict[str, float]]]:
    """Every shipped Isaac scene: path -> (robot_id, its ``gravity_compensation``)."""
    import yaml

    root = Path(__file__).resolve().parents[2]
    found: dict[str, tuple[str, dict[str, float]]] = {}
    for path in sorted((root / "scenes").glob("*/*.yaml")):
        doc = yaml.safe_load(path.read_text())
        scene = (doc or {}).get("scene") or {}
        if scene.get("backend") == "isaacsim":
            options = scene.get("backend_options") or {}
            found[str(path.relative_to(root))] = (
                str(doc.get("robot_id")),
                dict(options.get("gravity_compensation") or {}),
            )
    return found


def test_the_panda_isaac_scenes_feed_gravity_forward_on_the_arm_only(
    _manifest_scene_mod: object,
) -> None:
    """#864: the panda_mobile twin sagged ~17 mm under gravity on the sidecar's stock drives
    (kp 1000, no feed-forward), so the kernel stopped a floor near-miss the real Franka (its
    controller compensates gravity) would not. Both panda Isaac scenes feed gravity forward
    on panda_joint1-7 at k=1; the fingers and the base keep theirs. No other shipped Isaac
    scene declares one."""
    gravity_feed_forward_dofs = _manifest_scene_mod.gravity_feed_forward_dofs  # type: ignore[attr-defined]

    names = [j.name for j in RobotDescription.from_yaml("robots/panda_mobile/robot.yaml").joints]
    names += ["panda_finger_joint1"]  # the URDF's leader finger (manifest: panda_gripper)
    scenes = _shipped_isaac_gravity()
    panda = {p: g for p, (robot, g) in scenes.items() if robot == "panda_mobile"}
    assert sorted(panda) == [
        "scenes/deploy/isaac_panda_mobile_urdf.yaml",
        "scenes/deploy/isaac_panda_mobile_warehouse.yaml",
    ]
    for gravity in panda.values():
        pairs = gravity_feed_forward_dofs(gravity, names)
        assert sorted(names[i] for i, _ in pairs) == [f"panda_joint{j}" for j in range(1, 8)]
        assert {k for _, k in pairs} == {1.0}
    others = {p: g for p, (robot, g) in scenes.items() if robot != "panda_mobile"}
    assert others and all(g == {} for g in others.values())


def test_a_later_gravity_pattern_wins_like_joint_drive_gains(_manifest_scene_mod: object) -> None:
    gravity_feed_forward_dofs = _manifest_scene_mod.gravity_feed_forward_dofs  # type: ignore[attr-defined]

    names = _amr_urdf_dof_names()
    pairs = dict(
        gravity_feed_forward_dofs({r"openarm_.*_joint\d": 1.0, "openarm_left_joint4": 0.0}, names)
    )
    assert pairs[names.index("openarm_left_joint4")] == 0.0
    assert pairs[names.index("openarm_right_joint4")] == 1.0


def test_a_gravity_pattern_naming_no_urdf_joint_is_refused(_manifest_scene_mod: object) -> None:
    """Manifest names (``left_joint4``) where URDF names belong must not switch it off quietly."""
    gravity_feed_forward_dofs = _manifest_scene_mod.gravity_feed_forward_dofs  # type: ignore[attr-defined]

    with pytest.raises(RuntimeError, match="left_joint4"):
        gravity_feed_forward_dofs({"left_joint4": 1.0}, _amr_urdf_dof_names())
    assert gravity_feed_forward_dofs(None, _amr_urdf_dof_names()) == []


def test_a_skill_switches_the_gravity_feed_forward_off_and_on(_manifest_scene_mod: object) -> None:
    """Off zeroes the feed-forward at once and skips it each step; on resumes it.

    The restock policy was trained without it (aisle, 2026-12-06): the runner switches it off
    for those goals and on for MoveIt's moves, which otherwise stall ~0.1 rad short.
    """
    from types import SimpleNamespace

    efforts: list[list[float]] = []
    robot = SimpleNamespace(
        set_joint_efforts=lambda tau, joint_indices: efforts.append([float(t) for t in tau]),
        _articulation_view=SimpleNamespace(
            _physics_view=SimpleNamespace(
                get_gravity_compensation_forces=lambda: np.array([[3.0, -2.0]], dtype=np.float32)
            )
        ),
    )
    scene = SimpleNamespace(
        _robot=robot,
        _gravity_on=True,
        _gravity_idx=np.array([0, 1], dtype=np.int64),
        _gravity_k=np.ones(2, dtype=np.float32),
        _gravity_col_offset=0,
        _gravity_cap=np.full(2, 10.0, dtype=np.float32),
    )
    cls = _manifest_scene_mod.IsaacManifestScene  # type: ignore[attr-defined]
    cls._compensate_gravity(scene)
    assert efforts == [[3.0, -2.0]]
    assert cls.set_gravity_compensation(scene, False) == {"enabled": False, "joints": 2}
    assert efforts[-1] == [0.0, 0.0]
    cls._compensate_gravity(scene)
    assert len(efforts) == 2  # off: no feed-forward this step
    assert cls.set_gravity_compensation(scene, True) == {"enabled": True, "joints": 2}
    cls._compensate_gravity(scene)
    assert efforts[-1] == [3.0, -2.0]


@pytest.mark.parametrize("worst", [0.0825, 0.4675])
def test_a_robot_that_cannot_hold_its_reset_pose_fails_at_spawn(
    _manifest_scene_mod: ModuleType, worst: float
) -> None:
    """Issue #833: a tote embedded in the lift column needed a 0.4675 rad hold correction
    on an arm joint; healthy scenes need under 0.1 rad."""
    names = _amr_urdf_dof_names()
    correction = [0.01] * len(names)
    correction[names.index("openarm_left_joint1")] = worst
    if worst < 0.25:
        _manifest_scene_mod.check_reset_hold("amr_1", correction, names)
        return
    with pytest.raises(RuntimeError, match=r"'amr_1'.*'openarm_left_joint1'.*0\.4675.*jammed"):
        _manifest_scene_mod.check_reset_hold("amr_1", correction, names)


def test_the_reset_hold_check_skips_dofs_no_position_drive_holds(
    _manifest_scene_mod: ModuleType,
) -> None:
    """The velocity-driven wheels turn freely during the hold passes, so their entry is no
    hold correction (issue #833's jammed run logged 1.9121 rad on ``right_wheel_joint``)."""
    names = _amr_urdf_dof_names()
    correction = [0.01] * len(names)
    correction[names.index("right_wheel_joint")] = 1.9121
    wheels = {"left_wheel_joint", "right_wheel_joint"}
    _manifest_scene_mod.check_reset_hold("amr_1", correction, names, wheels)
    with pytest.raises(RuntimeError, match=r"'right_wheel_joint'"):
        _manifest_scene_mod.check_reset_hold("amr_1", correction, names)


def test_a_tote_away_from_its_parents_origin_still_contains_its_cartons(
    _manifest_scene_mod: object,
) -> None:
    """The carry test is done in the tote's own frame, so its bounds must be too.

    q5090, 2026-11-16: with the bound in the parent's frame a tote at x = 0.88 m got a box
    around x = 0.7..1.0 m, its cartons (near the tote's origin) were "outside", and the
    tote never carried them.
    """
    pytest.importorskip("pxr")
    from pxr import Gf, Usd, UsdGeom

    stage = Usd.Stage.CreateInMemory()
    tote = UsdGeom.Xform.Define(stage, "/World/Tote")
    tote.AddTranslateOp().Set(Gf.Vec3d(0.88, -1.14, 0.2585))
    wall = UsdGeom.Cube.Define(stage, "/World/Tote/Walls")
    wall.CreateSizeAttr(1.0)
    wall.AddScaleOp().Set(Gf.Vec3f(0.28, 0.40, 0.14))
    lo, hi = _manifest_scene_mod.prim_own_bounds(tote.GetPrim())  # type: ignore[attr-defined]
    assert lo == pytest.approx([-0.14, -0.20, -0.07]) and hi == pytest.approx([0.14, 0.20, 0.07])
    carton_in_tote = [0.044, 0.094, 0.0]  # the stock carton, in the tote's frame
    assert all(a <= c <= b for a, c, b in zip(lo, carton_in_tote, hi, strict=True))


# A tote on lift_carriage_link whose collision boxes centre at (0.37, 0, -0.355).
_TOTE_CENTER = [0.37, 0.0, -0.355]
_TOTE_BOUNDS = (np.array([-0.15, -0.2, -0.075]), np.array([0.15, 0.2, 0.075]))
_FLT_MAX = float(np.finfo(np.float32).max)


def _tote_at(x: float) -> npt.NDArray[np.float64]:
    pose = np.eye(4)
    pose[:3, 3] = (x, 0.0, -0.355)
    return pose


def test_a_link_attachment_where_its_collision_says_has_no_offset(_manifest_scene_mod: Any) -> None:
    offset = _manifest_scene_mod.attachment_pose_offset_m(
        _tote_at(0.37), _TOTE_BOUNDS, _TOTE_CENTER
    )
    assert offset == pytest.approx(0.0, abs=1e-9)
    assert not _manifest_scene_mod.attachment_pose_refused(offset)


def test_a_link_attachment_left_behind_by_a_moved_spawn_is_refused(
    _manifest_scene_mod: Any,
) -> None:
    """#834: the spawn moved 0.423 m, the tote did not, and PhysX threw the robot out."""
    offset = _manifest_scene_mod.attachment_pose_offset_m(
        _tote_at(0.37 + 0.423), _TOTE_BOUNDS, _TOTE_CENTER
    )
    assert offset == pytest.approx(0.423)
    assert _manifest_scene_mod.attachment_pose_refused(offset)


def test_the_prim_bounds_are_rotated_into_the_link_frame(_manifest_scene_mod: Any) -> None:
    # Bounds off the prim's origin: yawed 90 degrees, their centre (0.1, 0, 0) lands on +y.
    pose = np.eye(4)
    pose[:2, :2] = [[0.0, -1.0], [1.0, 0.0]]
    bounds = (np.array([0.0, -0.1, -0.1]), np.array([0.2, 0.1, 0.1]))
    offset_m = _manifest_scene_mod.attachment_pose_offset_m
    assert offset_m(pose, bounds, [0.0, 0.1, 0.0]) == pytest.approx(0.0, abs=1e-9)
    assert offset_m(pose, bounds, [0.1, 0.0, 0.0]) == pytest.approx(math.sqrt(0.02))


def test_a_nan_offset_is_refused(_manifest_scene_mod: Any) -> None:
    # A NaN origin passes LinkCollisionGeometry, and NaN > tolerance is False.
    offset = _manifest_scene_mod.attachment_pose_offset_m(
        _tote_at(0.37), _TOTE_BOUNDS, [math.nan, 0.0, -0.355]
    )
    assert math.isnan(offset)
    assert _manifest_scene_mod.attachment_pose_refused(offset)


def test_a_link_attachment_without_a_collision_center_or_bounds_is_not_checked(
    _manifest_scene_mod: Any,
) -> None:
    offset_m = _manifest_scene_mod.attachment_pose_offset_m
    assert offset_m(_tote_at(5.0), _TOTE_BOUNDS, None) is None
    # prim_own_bounds of a prim with no default/render geometry: USD's empty GfRange3d.
    empty = (np.full(3, _FLT_MAX), np.full(3, -_FLT_MAX))
    assert offset_m(_tote_at(5.0), empty, _TOTE_CENTER) is None
    assert offset_m(_tote_at(5.0), (np.full(3, math.inf), np.zeros(3)), _TOTE_CENTER) is None
    assert not _manifest_scene_mod.attachment_pose_refused(None)


# ── several robots in one stage (openral-pro#99) ──────────────────────────────


def _amr_scene(mod: Any, name: str, spawn: tuple[float, float, float, float]) -> Any:
    desc = RobotDescription.from_yaml(str(_repo_root() / "robots/openamrobot_v2/robot.yaml"))
    return mod.IsaacManifestScene(
        robot_spec=_build_robot_spec(desc, "openamrobot_v2"),
        name=name,
        spawn_pose=spawn,
        obs_height=8,
        obs_width=8,
        instruction="",
        success_key="is_success",
        max_steps=10,
    )


def test_two_amr_bases_overlap_only_when_their_footprints_meet(_manifest_scene_mod: object) -> None:
    """Two AMRs face each other; a base is teleported, so only this check sees a crash."""
    mod: Any = _manifest_scene_mod
    south = _amr_scene(mod, "south", (0.0, 0.0, 0.0, 0.0))
    north = _amr_scene(mod, "north", (2.0, 0.0, 0.0, np.pi))  # 2 m ahead, facing south
    assert south._spec["footprint_polygon"][0] == [0.415, 0.19]  # the manifest's Nav2 octagon
    south._peers = north._peers = {"south": south, "north": north}
    assert south.footprint_overlaps() == []
    # Each drives 0.55 m toward the other: 0.9 m apart, front edges 0.415 m out -> 7 cm gap.
    south._base_pose = north._base_pose = [0.55, 0.0, 0.0]
    assert south.footprint_overlaps() == []
    south._base_pose = north._base_pose = [0.6, 0.0, 0.0]  # 0.8 m apart: the fronts meet
    assert south.footprint_overlaps() == north.footprint_overlaps() == [["north", "south"]]
    north._base_pose = [0.6, 0.7, 0.0]  # north sidesteps (its +y is world -y): clear again
    assert south.footprint_overlaps() == []


def test_a_scene_of_several_robots_needs_distinct_names(_manifest_scene_mod: object) -> None:
    """Refused before any Isaac import: no Kit is needed to see it."""
    mod: Any = _manifest_scene_mod
    a, b = _amr_scene(mod, "a", (0.0,) * 4), _amr_scene(mod, "a", (1.0, 0.0, 0.0, 0.0))
    with pytest.raises(ValueError, match="its own name"):
        mod.IsaacManifestScene.build_all([a, b])
    with pytest.raises(ValueError, match="its own name"):
        mod.IsaacManifestScene.build_all([a, _amr_scene(mod, "", (1.0, 0.0, 0.0, 0.0))])


def test_only_the_world_owner_jitters_the_shared_objects(_manifest_scene_mod: object) -> None:
    """A second robot shares the owner's object registries; a reset jitters them once."""
    mod: Any = _manifest_scene_mod
    owner = _amr_scene(mod, "south", (0.0,) * 4)
    rider = _amr_scene(mod, "north", (2.0, 0.0, 0.0, 0.0))
    owner._objects.append({"name": "box", "xyz": [0.0, 0.0, 0.0], "pose_noise": {"xy_m": 0.1}})
    rider._share_world(owner)
    assert rider._objects is owner._objects and rider._object_prims is owner._object_prims
    rider._jitter_objects(np.random.default_rng(0))  # no-op: would need the owner's prims


# ── wheel-driven differential base (upstream's DiffDrive) ────────────────────


def test_the_openamrobot_urdf_declares_its_diff_drive(_manifest_scene_mod: object) -> None:
    """The scene drives the OpenAMRobot through upstream's own DiffDrive declaration."""
    mod: Any = _manifest_scene_mod
    urdf = (_repo_root() / "robots/openamrobot_v2/openamrobot_v2.urdf").read_text()
    drive = mod.urdf_diff_drive(urdf)
    assert drive == {
        "left": "left_wheel_joint",
        "right": "right_wheel_joint",
        "separation": 0.4,
        "radius": 0.098,
        "accel": (0.5, 1.0),
    }
    casters = mod.urdf_caster_links(urdf, ("left_wheel_joint", "right_wheel_joint"))
    assert casters == ["bl_wheel_link", "br_wheel_link", "fl_wheel_link", "fr_wheel_link"]


def test_a_urdf_without_a_diff_drive_declares_none(_manifest_scene_mod: object) -> None:
    """Every other vendored robot URDF declares no DiffDrive: those bases stay as they are."""
    mod: Any = _manifest_scene_mod
    others = [
        p
        for p in (_repo_root() / "robots").glob("*/*.urdf")
        if p.parent.name not in ("openamrobot_v2", "openamrobot_v2_upstream")
    ]
    assert others
    for path in others:
        assert mod.urdf_diff_drive(path.read_text()) is None, path.name


def test_wheel_odometry_follows_an_arc(_manifest_scene_mod: object) -> None:
    """Many small wheel increments of a constant turn integrate to the exact arc."""
    mod: Any = _manifest_scene_mod
    r, sep, v, w, dt = 0.098, 0.4, 0.2, 0.5, 0.01
    d_left, d_right = (v - w * sep / 2) * dt / r, (v + w * sep / 2) * dt / r
    pose = [0.0, 0.0, 0.0]
    for _ in range(200):  # 2 s
        pose = mod.wheel_odometry_step(pose, d_left, d_right, r, sep)
    assert pose[2] == pytest.approx(w * 2.0, abs=1e-9)
    assert pose[0] == pytest.approx(v / w * math.sin(w * 2.0), abs=1e-6)
    assert pose[1] == pytest.approx(v / w * (1 - math.cos(w * 2.0)), abs=1e-6)


def test_a_wrapped_wheel_angle_reads_as_the_short_turn(_manifest_scene_mod: object) -> None:
    mod: Any = _manifest_scene_mod
    assert mod._wrapped_delta(-math.pi + 0.01, math.pi - 0.01) == pytest.approx(0.02)
    assert mod._wrapped_delta(0.3, 0.1) == pytest.approx(0.2)


def test_a_wheel_driven_base_poses_its_cameras_before_each_render(
    _manifest_scene_mod: object,
) -> None:
    """The base moves under PhysX between commands: the cameras follow it at render time."""
    mod: Any = _manifest_scene_mod
    posed: list[int] = []
    scene = object.__new__(mod.IsaacManifestScene)
    scene._follow_links = lambda: None
    scene._update_camera_poses = lambda: posed.append(1)
    scene._diff_drive = None
    mod.IsaacManifestScene._before_render(scene)
    assert posed == []  # a kinematic base is posed where it is teleported
    scene._diff_drive = {"left": "l", "right": "r"}
    mod.IsaacManifestScene._before_render(scene)
    assert posed == [1]


class _FakeWheelBase:
    """A two-wheel articulation root: wheel angles, a planar root pose and its velocities."""

    def __init__(self) -> None:
        self.q: npt.NDArray[np.float64] = np.zeros(3)  # [left wheel, right wheel, an arm joint]
        self.qd: npt.NDArray[np.float64] = np.zeros(3)
        self.pos: npt.NDArray[np.float64] = np.array([1.0, 2.0, 0.1])
        self.yaw = 0.3
        self.lin: npt.NDArray[np.float64] = np.zeros(3)
        self.ang: npt.NDArray[np.float64] = np.zeros(3)
        self.wheel_speeds: list[list[float]] = []

    def get_joint_positions(self) -> npt.NDArray[np.float64]:
        return self.q.copy()

    def get_joint_velocities(self) -> npt.NDArray[np.float64]:
        return self.qd.copy()

    def get_world_pose(self) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
        half = self.yaw / 2.0
        return self.pos.copy(), np.array([np.cos(half), 0.0, 0.0, np.sin(half)])

    def get_linear_velocity(self) -> npt.NDArray[np.float64]:
        return self.lin.copy()

    def get_angular_velocity(self) -> npt.NDArray[np.float64]:
        return self.ang.copy()

    def set_linear_velocity(self, v: npt.NDArray[np.float64]) -> None:
        self.lin = np.asarray(v, dtype=np.float64)

    def set_angular_velocity(self, w: npt.NDArray[np.float64]) -> None:
        self.ang = np.asarray(w, dtype=np.float64)


def test_a_stopped_wheel_base_parks_only_at_rest_and_a_drive_releases_it(
    _manifest_scene_mod: object,
) -> None:
    """Zero twist + at rest parks the base (wheels held, brake on, odometry frozen); a coasting
    base is braked by its wheels, never pinned; a drive releases it; reset clears it."""
    mod: Any = _manifest_scene_mod
    scene = object.__new__(mod.IsaacManifestScene)
    robot = _FakeWheelBase()
    scene._robot = robot
    scene._diff_drive = {"left": "l", "right": "r", "separation": 0.4, "radius": 0.1,
                         "accel": (10.0, 10.0)}  # fmt: skip
    scene._wheel_idx = [0, 1]
    scene._wheel_twist = (0.0, 0.0)
    scene._wheel_angles = None
    scene._wheel_hold = scene._root_hold = None
    scene._base_pose = [0.0, 0.0, 0.0]
    scene._base_dt = 0.1
    scene._physics_dt_s = 1.0 / 120.0
    scene._mount_z = 0.0
    scene._set_wheel_speeds = lambda left, right: robot.wheel_speeds.append([left, right])
    scene._update_camera_poses = lambda: None

    robot.lin = np.array([0.2, 0.0, 0.0])  # still coasting at a zero command
    scene._drive_wheels(0.0, 0.0)
    assert scene._wheel_hold is None and robot.wheel_speeds[-1] == [0.0, 0.0]

    robot.lin = np.zeros(3)  # at rest: parked here
    scene._drive_wheels(0.0, 0.0)
    assert scene._wheel_hold == (0.0, 0.0)
    assert scene._root_hold == pytest.approx((1.0, 2.0, 0.3))

    # The arms' reaction turns the base and a wheel: the brake servoes it back, odometry stays.
    robot.yaw, robot.q[0] = 0.31, 0.05
    scene._hold_wheels()
    assert robot.ang[2] == pytest.approx(-mod._WHEEL_HOLD_GAIN * 0.01)
    assert robot.wheel_speeds[-1][0] < 0.0  # the wheel is pulled back too
    scene._update_wheel_odometry()
    robot.q[0] = 0.08
    scene._update_wheel_odometry()
    assert scene._base_pose == [0.0, 0.0, 0.0]
    # The joint state's base joints are that odometry, as the real base's PlatformBaseHAL
    # reports its /odom (#790): the turned root is unseen there too.
    scene._base_joints = ["base_x", "base_y", "base_yaw"]
    scene._manifest_joints = [{"name": n} for n in scene._base_joints]
    scene._dof_index, scene._grippers = {}, []
    assert list(scene._joint_positions()) == [0.0, 0.0, 0.0]

    # A push faster than the tires' grip is only braked by mu * g * dt per substep.
    robot.yaw, robot.lin = 0.3, np.array([1.0, 0.0, 0.0])
    scene._hold_wheels()
    assert robot.lin[0] == pytest.approx(1.0 - mod._BRAKE_TRACTION * mod._GRAVITY / 120.0)

    scene._drive_wheels(0.5, 0.0)  # a navigation skill drives: released
    assert scene._wheel_hold is None and scene._root_hold is None


def test_odom_twist_is_the_wheels_measured_motion_and_zero_parked(
    _manifest_scene_mod: object,
) -> None:
    """#788: /odom's twist is what the wheels measure, so a base still coasting after a zero
    command reads as moving (StoppedGoalChecker waits for it); parked, it reads zero."""
    mod: Any = _manifest_scene_mod
    scene = object.__new__(mod.IsaacManifestScene)
    robot = _FakeWheelBase()
    scene._robot = robot
    scene._diff_drive = {"left": "l", "right": "r", "separation": 0.4, "radius": 0.1}
    scene._wheel_idx = [1, 0]  # the left wheel is joint 1: the index map, not the order, rules
    scene._wheel_hold = None
    robot.qd = np.array([3.0, 1.0, 9.0])  # right 3 rad/s, left 1 rad/s, an arm joint ignored
    twist = scene._measured_base_twist()
    assert twist.dtype == np.float32
    assert twist.tolist() == pytest.approx([0.2, 0.0, 0.0, 0.0, 0.0, 0.5])
    scene._wheel_hold = (0.0, 0.0)  # parked: a wheel against its hold is slip, not motion
    assert scene._measured_base_twist().tolist() == [0.0] * 6


def test_an_estop_reparks_a_pushed_base_where_it_is_now(_manifest_scene_mod: Any) -> None:
    """A parked base pushed off its park: the e-stop hold must not keep driving it back to
    the old wheel angles and root pose. It is re-parked at the present pose, wheels at zero."""
    from types import SimpleNamespace

    speeds: list[tuple[float, float]] = []
    latched: list[str] = []
    scene = SimpleNamespace(
        _robot=SimpleNamespace(get_joint_positions=lambda: np.zeros(4, dtype=np.float32)),
        _target=np.zeros(4, dtype=np.float32),
        _arm_dof_idx=[0, 1],
        _drive_joint_positions=lambda target: None,
        _wheel_idx=[2, 3],
        _wheel_twist=(0.3, 0.0),
        _wheel_hold=(1.0, 1.0),  # the old park, before the push
        _root_hold=(0.0, 0.0, 0.0),
        _latch_base=lambda: latched.append("present"),
        _set_wheel_speeds=lambda left, right: speeds.append((left, right)),
    )
    _manifest_scene_mod.IsaacManifestScene.hold_present_pose(scene)
    assert latched == ["present"]
    assert speeds == [(0.0, 0.0)]
    assert scene._wheel_twist == (0.0, 0.0)


def test_a_calibration_naming_the_far_jaw_end_closed_is_refused(
    panda_mobile: RobotDescription,
) -> None:
    """The Isaac slot reads the manifest end nearer zero as closed; a calibration that says
    the other end is closed would turn every close into an open, so it is refused (#864)."""
    from openral_core.exceptions import ROSConfigError

    data = panda_mobile.model_dump()
    grip = next(j for j in data["joints"] if j["name"] == "panda_gripper")
    grip["closure_calibration"]["closed_position"] = 1.0
    with pytest.raises(ROSConfigError, match="not the manifest end nearer zero"):
        _build_robot_spec(RobotDescription.model_validate(data), "panda_mobile")
