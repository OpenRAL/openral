"""Schema-compliance tests for every in-tree robot, scene, and sensor manifest.

Every manifest YAML in ``robots/``, ``scenes/benchmark/``, ``scenes/sim/``,
and ``scenes/deploy/`` must be explicitly listed in the registry below —
not glob-discovered, so a new file forces conscious registration and the
registries stand as the audit trail of what exists and its schema tier.

Coverage:
- ``_ROBOT_IDS``       → ``robots/<id>/robot.yaml``       via ``RobotDescription``
- ``_BENCHMARK_STEMS`` → ``scenes/benchmark/<stem>.yaml`` via ``BenchmarkScene``
- ``_SIM_STEMS``       → ``scenes/sim/<stem>.yaml``       via ``SimScene``
- ``_DEPLOY_STEMS``    → ``scenes/deploy/<stem>.yaml``    via ``DeployScene``
- Per-robot sensor entries → ``SensorSpec`` (intrinsics for RGB/depth/
  stereo; n_channels + range for lidar/point-cloud).

New manifest: add it to the matching registry constant, then
``just test -k test_all_manifests``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml

# ─── Explicit registries — update when adding a manifest ──────────────────────

_ROBOT_IDS: list[str] = [
    "aloha_agilex",
    "aloha_bimanual",
    "anvil_openarm_v2",
    "droid_franka_robotiq",
    "franka_panda",
    "g1",
    "galaxea_a1",
    "google_robot",
    "gr1",
    "h1",
    "h2",
    "makermods_metal",
    "makermods_metal_station",
    "openarm",
    "openamrobot_v2",
    "openamrobot_v2_upstream",
    "panda_mobile",
    "panda_mobile_vslam",
    "pusht_2d",
    "r1pro",
    "rizon4",
    "rizon_dual",
    "sawyer",
    "so100_follower",
    "so101_follower",
    "ur10e",
    "ur5e",
    "widowx",
]

_BENCHMARK_STEMS: list[str] = [
    "aloha_insertion",
    "aloha_transfer_cube",
    "behavior_turning_on_radio",
    "libero_10",
    "libero_goal",
    "libero_object",
    "libero_spatial",
    "maniskill_pick_cube",
    "metaworld_button_press",
    "metaworld_door_open",
    "metaworld_drawer_open",
    "metaworld_pick_place",
    "metaworld_push",
    "pusht",
    "rlbench_close_jar",
    "rlbench_meat_off_grill",
    "rlbench_open_drawer",
    "robocasa_pnp",
    "robotwin_beat_block_hammer",
    "robotwin_handover_block",
    "robotwin_lift_pot",
    "robotwin_place_empty_cup",
    "robotwin_stack_blocks_two",
    "vlabench_select_fruit",
    "widowx_carrot_on_plate",
]

_SIM_STEMS: list[str] = [
    "aloha_transfer_cube",
    "behavior_turning_on_radio",
    "franka_tabletop_push",
    "isaac_arena_droid_banana_in_bowl",
    "isaac_leisaac_pick_orange",
    "isaac_makermods_metal_pen_holder",
    "isaac_makermods_metal_pick_place",
    "libero_spatial",
    "makermods_metal_pen_holder",
    "makermods_metal_pick_place",
    "openamrobot_v2_upstream_grocery_store",
    "openarm_tabletop",
    "pusht",
    "robocasa_gr1_pnp_cup_to_drawer",
    "robocasa_panda_mobile_kitchen",
    "robocasa_pnp",
    "so101_tube_insertion",
    "so101_tube_insertion_lerobot",
    "tabletop_cube_push",
    "widowx_carrot_on_plate",
    "xr1_robocasa365_close_blender_lid",
    "xr1_robocasa365_open_drawer",
    "xr1_robocasa_pnp",
    "xr1_vlabench_select_fruit",
]

_DEPLOY_STEMS: list[str] = [
    "behavior_r1pro",
    "g1_vln",
    "galaxea_a1_bench",
    "h2_walk",
    "isaac_arena_droid_banana_in_bowl",
    "isaac_franka_urdf",
    "isaac_leisaac_pick_orange",
    "isaac_panda_mobile_urdf",
    "isaac_openarm_warehouse",
    "isaac_openamrobot_v2_warehouse",
    "isaac_panda_mobile_warehouse",
    "libero_object",
    "libero_pnp",
    "openamrobot_v2_empty",
    "openamrobot_v2_upstream_grocery_store",
    "openamrobot_v2_upstream_real_grocery_shop",
    "openamrobot_v2_walls",
    "openamrobot_v2_walls_clearing",
    "openarm_bench",
    "openarm_tabletop",
    "openarm_real_autonomous",
    "openarm_real_world_voxels",
    "openarm_zed_octomap",
    "rizon_dual_bench",
    "robocasa_baguette",
    "robocasa_deliver_straw",
    "robocasa_drawer_utensil",
    "robocasa_fridge_drawer",
    "robocasa_navigate",
    "robocasa_pnp",
    "robocasa_sink_cup",
    "robocasa_vslam",
    "robocasa_vslam_mono",
    "r1pro_twin",
    "so101_bench",
    "so101_box",
    "widowx_twin",
    "aloha_agilex_twin",
    "galaxea_a1_twin",
]


# ─── Repository-root helper ───────────────────────────────────────────────────


def _repo_root() -> Path | None:
    """Return the repository root by walking up from this file, or None."""
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "robots").is_dir() and (parent / "scenes").is_dir():
            return parent
    return None


_ROOT = _repo_root()


def _require_root() -> Path:
    if _ROOT is None:
        pytest.skip("No repo root found (wheel install?)")
    return _ROOT


# ─── Completeness guards — fail when the on-disk set ≠ registry ───────────────


def test_robot_registry_is_complete() -> None:
    """Every ``robots/<id>/robot.yaml`` on disk is listed in ``_ROBOT_IDS``."""
    root = _require_root()
    on_disk = sorted(
        d.name for d in (root / "robots").iterdir() if d.is_dir() and (d / "robot.yaml").is_file()
    )
    registered = sorted(_ROBOT_IDS)
    unlisted = [r for r in on_disk if r not in registered]
    assert not unlisted, (
        f"robots/ contains manifests not listed in _ROBOT_IDS: {unlisted}. "
        "Add them to the registry in this file and verify they pass validation."
    )
    missing = [r for r in registered if r not in on_disk]
    assert not missing, (
        f"_ROBOT_IDS references robot IDs with no robot.yaml on disk: {missing}. "
        "Remove stale entries from the registry."
    )


def test_benchmark_scene_registry_is_complete() -> None:
    """Every ``scenes/benchmark/*.yaml`` on disk is listed in ``_BENCHMARK_STEMS``."""
    root = _require_root()
    on_disk = sorted(p.stem for p in (root / "scenes" / "benchmark").glob("*.yaml"))
    registered = sorted(_BENCHMARK_STEMS)
    unlisted = [s for s in on_disk if s not in registered]
    assert not unlisted, (
        f"scenes/benchmark/ contains files not listed in _BENCHMARK_STEMS: {unlisted}. "
        "Add them and verify they pass BenchmarkScene validation."
    )
    missing = [s for s in registered if s not in on_disk]
    assert not missing, f"_BENCHMARK_STEMS has stale entries (no file on disk): {missing}."


def test_sim_scene_registry_is_complete() -> None:
    """Every ``scenes/sim/*.yaml`` on disk is listed in ``_SIM_STEMS``."""
    root = _require_root()
    on_disk = sorted(p.stem for p in (root / "scenes" / "sim").glob("*.yaml"))
    registered = sorted(_SIM_STEMS)
    unlisted = [s for s in on_disk if s not in registered]
    assert not unlisted, (
        f"scenes/sim/ contains files not listed in _SIM_STEMS: {unlisted}. "
        "Add them and verify they pass SimScene validation."
    )
    missing = [s for s in registered if s not in on_disk]
    assert not missing, f"_SIM_STEMS has stale entries (no file on disk): {missing}."


def test_deploy_scene_registry_is_complete() -> None:
    """Every ``scenes/deploy/*.yaml`` on disk is listed in ``_DEPLOY_STEMS``."""
    root = _require_root()
    on_disk = sorted(p.stem for p in (root / "scenes" / "deploy").glob("*.yaml"))
    registered = sorted(_DEPLOY_STEMS)
    unlisted = [s for s in on_disk if s not in registered]
    assert not unlisted, (
        f"scenes/deploy/ contains files not listed in _DEPLOY_STEMS: {unlisted}. "
        "Add them and verify they pass DeployScene validation."
    )
    missing = [s for s in registered if s not in on_disk]
    assert not missing, f"_DEPLOY_STEMS has stale entries (no file on disk): {missing}."


# ─── Helpers ─────────────────────────────────────────────────────────────────


def _robot_yaml(robot_id: str) -> Path:
    return _require_root() / "robots" / robot_id / "robot.yaml"


def _scene_yaml(tier: str, stem: str) -> Path:
    return _require_root() / "scenes" / tier / f"{stem}.yaml"


def _collect_sensors() -> list[tuple[str, Any]]:
    """Return (``robot_id/sensor_name``, raw dict) for every declared sensor."""
    if _ROOT is None:
        return []
    params: list[tuple[str, Any]] = []
    for robot_id in _ROBOT_IDS:
        path = _ROOT / "robots" / robot_id / "robot.yaml"
        if not path.is_file():
            continue
        with open(path, encoding="utf-8") as fh:
            data = yaml.safe_load(fh)
        for sensor in data.get("sensors", []) or []:
            params.append((f"{robot_id}/{sensor.get('name', '?')}", sensor))
    return params


_SENSOR_PARAMS = _collect_sensors()


# ─── Robot manifest validation ────────────────────────────────────────────────


@pytest.mark.parametrize("robot_id", _ROBOT_IDS)
def test_robot_manifest_validates(robot_id: str) -> None:
    """``robots/<id>/robot.yaml`` round-trips through ``RobotDescription``."""
    from openral_core.schemas import RobotDescription

    desc = RobotDescription.from_yaml(str(_robot_yaml(robot_id)))
    assert desc.name, f"{robot_id}: RobotDescription.name must be non-empty"
    assert desc.joints, f"{robot_id}: RobotDescription must declare at least one joint"


# ─── Per-robot sensor spec validation ────────────────────────────────────────


@pytest.mark.parametrize(
    "sensor_id,sensor_raw",
    _SENSOR_PARAMS,
    ids=[sid for sid, _ in _SENSOR_PARAMS],
)
def test_sensor_spec_validates(sensor_id: str, sensor_raw: dict[str, Any]) -> None:
    """Each sensor entry in a robot manifest validates as ``SensorSpec``.

    Modality-specific invariants enforced here (beyond Pydantic field typing):

    - ``rgb`` / ``depth`` / ``stereo`` → ``intrinsics`` block is required.
    - ``lidar_2d`` / ``point_cloud``   → ``n_channels``, ``range_min_m``,
      and ``range_max_m`` are all required.
    """
    from openral_core.schemas import SensorModality, SensorSpec

    spec = SensorSpec.model_validate(sensor_raw)

    if spec.modality in (SensorModality.RGB, SensorModality.DEPTH, SensorModality.STEREO):
        assert spec.intrinsics is not None, (
            f"{sensor_id}: modality={spec.modality!r} but missing 'intrinsics' "
            "(width, height, fx, fy, cx, cy)."
        )

    if spec.modality in (SensorModality.LIDAR_2D, SensorModality.POINT_CLOUD):
        missing = [
            f for f in ("n_channels", "range_min_m", "range_max_m") if getattr(spec, f) is None
        ]
        assert not missing, f"{sensor_id}: lidar/point-cloud sensor missing fields: {missing}."


# ─── BenchmarkScene validation ────────────────────────────────────────────────


@pytest.mark.parametrize("stem", _BENCHMARK_STEMS)
def test_benchmark_scene_validates(stem: str) -> None:
    """``scenes/benchmark/<stem>.yaml`` round-trips through ``BenchmarkScene``."""
    from openral_core.schemas import BenchmarkScene

    scene = BenchmarkScene.from_yaml(str(_scene_yaml("benchmark", stem)))
    assert scene.scene.id
    assert scene.task.success_key
    assert scene.task.max_steps is not None
    assert scene.n_episodes > 0


# ─── SimScene validation ──────────────────────────────────────────────────────


@pytest.mark.parametrize("stem", _SIM_STEMS)
def test_sim_scene_validates(stem: str) -> None:
    """``scenes/sim/<stem>.yaml`` round-trips through ``SimScene``."""
    from openral_core.schemas import SimScene

    scene = SimScene.from_yaml(str(_scene_yaml("sim", stem)))
    assert scene.scene.id
    assert scene.task.id


# ─── DeployScene validation ───────────────────────────────────────────────────


@pytest.mark.parametrize("stem", _DEPLOY_STEMS)
def test_deploy_scene_validates(stem: str) -> None:
    """``scenes/deploy/<stem>.yaml`` round-trips through ``DeployScene``."""
    from openral_core.schemas import DeployScene

    scene = DeployScene.from_yaml(str(_scene_yaml("deploy", stem)))
    assert scene.scene.id


# ─── Scene sensors never name a robot sensor ──────────────────────────────────

_TIERED_STEMS: list[tuple[str, str]] = [
    *(("benchmark", s) for s in _BENCHMARK_STEMS),
    *(("sim", s) for s in _SIM_STEMS),
    *(("deploy", s) for s in _DEPLOY_STEMS),
]


@pytest.mark.parametrize(
    ("tier", "stem"), _TIERED_STEMS, ids=[f"{t}/{s}" for t, s in _TIERED_STEMS]
)
def test_scene_sensors_never_name_a_robot_sensor(tier: str, stem: str) -> None:
    """No committed scene has a sensor entry named like a robot-manifest sensor.

    A robot sensor — geometry, frame, intrinsics and real-hardware ``deploy_binding`` —
    lives in ``robots/<id>/robot.yaml`` so every scene on that robot sees the same camera;
    a scene only adds workcell cameras under new names. ``check_scene_sensor_overrides``
    is the rule every deploy path, ``deploy validate`` and ``openral check`` enforce.
    """
    from openral_core.schemas import (
        BenchmarkScene,
        DeployScene,
        RobotDescription,
        SimScene,
        check_scene_sensor_overrides,
    )

    models: dict[str, type[BenchmarkScene] | type[SimScene] | type[DeployScene]] = {
        "benchmark": BenchmarkScene,
        "sim": SimScene,
        "deploy": DeployScene,
    }
    model = models[tier]
    scene = model.from_yaml(str(_scene_yaml(tier, stem)))
    if scene.robot_id is None or not scene.sensors:
        return
    robot = RobotDescription.from_yaml(str(_robot_yaml(scene.robot_id)))
    check_scene_sensor_overrides(robot.sensors, scene.sensors)
