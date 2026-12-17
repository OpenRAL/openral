"""Station-scoped place-zone choice on the real OpenAMRobot 2.0 manifest.

The aisle declares one slot at six shelves in ``map`` (``s<k>_lower_slot_1``). The runner
names every zone the prompt matches as a candidate set (``zone_candidates_target_id``); the
tracker keeps the one whose box centre, re-expressed in the grid frame at the base's pose
(``zone_transform`` + ``rebase_box``), lies inside the robot's reach: the world map's coverage
ball the launch measures from the kernel's collision model (``_coverage_ball``). Docked at
shelf 3 -> ``s3``; midway between two shelves -> none; a fixed-base unique zone -> unchanged.
"""

from __future__ import annotations

import importlib.util
import math
import os
import sys
from pathlib import Path

import numpy as np
import pytest
from numpy.typing import NDArray

_ROOT = Path(__file__).resolve().parents[2]
_LAUNCH = _ROOT / "packages/openral_rskill_ros/launch/deploy_e2e.launch.py"
_S = 1_000_000_000
_SPACING_M = 2.0  # shelf pitch along map x in this fixture


@pytest.fixture(scope="module")
def reach() -> tuple[tuple[float, float, float], float]:
    """The real coverage ball for openamrobot_v2 (what the launch hands the tracker)."""
    for dep in ("launch", "launch_ros", "lifecycle_msgs", "openral_foxglove_bringup"):
        pytest.importorskip(dep, reason=f"{dep} is a module-level import of the launch file")
    pytest.importorskip("openral_safety", reason="the collision lowering lives in openral_safety")
    from openral_core import RobotDescription
    from openral_safety.envelope_loader import collision_params_from_description

    spec = importlib.util.spec_from_file_location("deploy_e2e_launch_zone_choice", _LAUNCH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["deploy_e2e_launch_zone_choice"] = module
    spec.loader.exec_module(module)
    desc = RobotDescription.from_yaml(str(_ROOT / "robots/openamrobot_v2/robot.yaml"))
    base = set(desc.base_joints or [])
    ball = module._coverage_ball(
        collision_params_from_description(desc),
        [j.position_limits for j in desc.joints],
        [i for i, j in enumerate(desc.joints) if j.name in base],
        0.02,
    )
    assert ball.radius < _SPACING_M, "the fixture's shelves must be farther apart than reach"
    return (tuple(float(v) for v in ball.centre), float(ball.radius))  # type: ignore[return-value]


def _session(reach: tuple[tuple[float, float, float], float]) -> object:
    from openral_core import PlaceRegion, PlaceZone, Pose6D, RobotDescription
    from openral_world_state.object_tracker import TrackerSession

    s = TrackerSession(
        RobotDescription.from_yaml(str(_ROOT / "robots/openamrobot_v2/robot.yaml")),
        cell_m=0.02,
        grounding_wait_s=5.0,
    )
    (_, _, cz), _ = reach
    zones = []
    for k in range(1, 7):
        pose = Pose6D(xyz=(_SPACING_M * k, 0.0, cz), quat_xyzw=(0, 0, 0, 1), frame_id="map")
        box = PlaceRegion(frame_id="map", pose=pose, half_extents=(0.188, 0.062, 0.074))
        zones.append(PlaceZone(name=f"s{k}_lower_slot_1", aliases=("lower_1",), region=box))
    s.place_zones = {z.target_id: z for z in zones}
    s.zone_reach = reach
    s.grid_stamp_ns = 10 * _S
    s._now_ns = 10 * _S  # the newest stamp the tracker saw
    return s


def _dock(s: object, base_xy: tuple[float, float]) -> None:
    from openral_core.geometry import homogeneous_from_quat_xyz

    base_in_map = homogeneous_from_quat_xyz((base_xy[0], base_xy[1], 0.0), (0.0, 0.0, 0.0, 1.0))

    def grid_from(frame: str, stamp_ns: int) -> NDArray[np.float64]:
        assert frame == "map"
        return np.asarray(np.linalg.inv(base_in_map), dtype=np.float64)

    s.zone_transform = grid_from  # type: ignore[attr-defined]


def _choose(s: object) -> str | None:
    from openral_world_state.object_tracker.session import zone_candidates_target_id

    zones = list(s.place_zones.values())  # type: ignore[attr-defined]
    target = zone_candidates_target_id(zones)
    region = s._zone_region(target, s.frame_id)  # type: ignore[attr-defined]
    return None if region is None else str(region.evidence_ref)


def test_docked_at_shelf_three_the_s3_slot_is_chosen(
    reach: tuple[tuple[float, float, float], float],
) -> None:
    s = _session(reach)
    (cx, cy, _), _ = reach
    _dock(s, (3 * _SPACING_M - cx, -cy))  # s3's slot sits at the reach ball's centre
    assert _choose(s) == "declared:s3_lower_slot_1"


def _board_grid(frame: str, centre: tuple[float, float, float], *, board: bool) -> object:
    """A 2 cm lattice around ``centre``: a shelf board right under a slot whose floor sits at
    ``centre`` (``board=True``), or the same space empty."""
    from openral_core.perception_geometry import VoxelLattice

    dims = (40, 30, 6)
    occ = np.zeros(dims, dtype=np.uint8)
    if board:
        occ[:, :, 2] = 1  # the layer just below the floor
    origin = (centre[0] - 0.4, centre[1] - 0.3, centre[2] - 0.06)
    return VoxelLattice(frame, origin, (0.0, 0.0, 0.0, 1.0), 0.02, dims, occ.ravel(order="F"))


def test_the_workspace_grows_over_the_docked_shelfs_slot(
    reach: tuple[tuple[float, float, float], float], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Issue #866: the runner cannot pick one of six stations' slots, so the tracker grows the
    declared workspace over the one in reach, padded sideways by the hand's half-width, once
    the map shows the board the slot stands on; never past the schema's workspace bound."""
    from openral_core import GraspDeclaration, PlaceDeclaration, PlaceRegion, Pose6D
    from openral_core.kinematics import hand_half_width_m
    from openral_world_state.object_tracker.session import zone_candidates_target_id

    s = _session(reach)
    (cx, cy, cz), _ = reach
    _dock(s, (3 * _SPACING_M - cx, -cy))  # s3's slot centred at (cx, cy, cz) in the base frame
    frame = s.frame_id  # type: ignore[attr-defined]
    grid = _board_grid(frame, (cx, cy, cz - 0.074), board=True)
    grow = s._workspace_over_zone  # type: ignore[attr-defined]
    pose = Pose6D(xyz=(cx, cy + 0.3, cz), quat_xyzw=(0, 0, 0, 1), frame_id=frame)
    box = PlaceRegion(frame_id=frame, pose=pose, half_extents=(0.2, 0.1, 0.1))
    assert grow(box, grid) is box  # no declaration
    target = zone_candidates_target_id(list(s.place_zones.values()))  # type: ignore[attr-defined]
    s.place_declaration = PlaceDeclaration(  # type: ignore[attr-defined]
        target_id=target, timeout_s=60.0, stamp_ns=10 * _S
    )
    grown = grow(box, grid)
    pad = hand_half_width_m(s.description)  # type: ignore[attr-defined]
    lo_y = grown.pose.xyz[1] - grown.half_extents[1]
    hi_y = grown.pose.xyz[1] + grown.half_extents[1]
    assert lo_y == pytest.approx(cy - 0.062 - pad) and hi_y == pytest.approx(cy + 0.4)
    assert grown.half_extents[2] == pytest.approx(0.1)  # never padded in z
    assert "s3_lower_slot_1" in grown.evidence_ref
    # The map does not show the slot's board (a zone resolved off the shelf): not grown.
    assert grow(box, _board_grid(frame, (cx, cy, cz - 0.074), board=False)) is box
    # Equal to identity yet not (0, 0, 0, 1) exactly: still grown.
    flipped = box.model_copy(update={"pose": pose.model_copy(update={"quat_xyzw": (0, 0, 0, -1)})})
    assert grow(flipped, grid) is not flipped

    # The pad is cut in quarters until the hull is within the volume bound, then dropped.
    def hull_volume(p: float) -> float:
        hx = max(0.2, 0.188 + p)  # the box and the zone share x and z centres
        hy = (cy + 0.4 - min(cy + 0.2, cy - 0.062 - p)) / 2
        return 8.0 * hx * hy * 0.1

    padded = hull_volume(pad)
    assert 8.0 * math.prod(grown.half_extents) == pytest.approx(padded)
    for step in (0.75, 0.5, 0.25, 0.0):
        bound = hull_volume(step * pad) * (1 + 1e-9)
        monkeypatch.setattr(GraspDeclaration, "MAX_WORKSPACE_VOLUME_M3", bound)
        hull = grow(box, grid)
        assert hull.pose.xyz[1] - hull.half_extents[1] == pytest.approx(cy - 0.062 - step * pad)
    monkeypatch.setattr(GraspDeclaration, "MAX_WORKSPACE_VOLUME_M3", padded / 4)
    assert grow(box, grid) is box
    monkeypatch.undo()
    # CodeRabbit on #875: a place declaration past its backstop (still stored until dispatch
    # retracts it) widens nothing.
    s._now_ns = 71 * _S  # type: ignore[attr-defined]  # 61 s after its stamp, timeout 60 s
    assert grow(box, grid) is box
    s._now_ns = 10 * _S  # type: ignore[attr-defined]
    _dock(s, (3.5 * _SPACING_M - cx, -cy))  # between two shelves: no slot, no growth
    s._zone_cache = None  # type: ignore[attr-defined]
    assert grow(box, grid) is box


def test_midway_between_two_shelves_no_slot_is_chosen(
    reach: tuple[tuple[float, float, float], float],
) -> None:
    s = _session(reach)
    (cx, cy, _), _ = reach
    _dock(s, (3.5 * _SPACING_M - cx, -cy))  # s3 and s4 both a half pitch from the centre
    assert _choose(s) is None  # both in reach (ambiguous) or both out: none, fail closed


def test_an_unresolved_candidate_blocks_the_choice_until_it_resolves(
    reach: tuple[tuple[float, float, float], float],
) -> None:
    """Docked at shelf 3 with a seventh candidate declared in ``odom`` and no ``odom``
    transform yet: s3 alone is in reach of the resolved ones, but the unresolved one may be
    too, so nothing is chosen (and nothing cached). Once it resolves (out of reach): s3."""
    from openral_core import PlaceRegion, PlaceZone, Pose6D
    from openral_core.geometry import homogeneous_from_quat_xyz

    s = _session(reach)
    (cx, cy, cz), _ = reach
    pose = Pose6D(xyz=(_SPACING_M * 9, 0.0, cz), quat_xyzw=(0, 0, 0, 1), frame_id="odom")
    box = PlaceRegion(frame_id="odom", pose=pose, half_extents=(0.188, 0.062, 0.074))
    odom = PlaceZone(name="s9_lower_slot_1", aliases=("lower_1",), region=box)
    s.place_zones[odom.target_id] = odom  # type: ignore[attr-defined]
    base_in_map = homogeneous_from_quat_xyz((3 * _SPACING_M - cx, -cy, 0.0), (0.0, 0.0, 0.0, 1.0))
    odom_ready = False

    def grid_from(frame: str, stamp_ns: int) -> NDArray[np.float64] | None:
        if frame == "odom" and not odom_ready:
            return None
        return np.asarray(np.linalg.inv(base_in_map), dtype=np.float64)

    s.zone_transform = grid_from  # type: ignore[attr-defined]
    assert _choose(s) is None
    odom_ready = True
    assert _choose(s) == "declared:s3_lower_slot_1"


def test_without_a_reach_no_candidate_set_resolves(
    reach: tuple[tuple[float, float, float], float],
) -> None:
    s = _session(reach)
    s.zone_reach = None  # type: ignore[attr-defined]
    (cx, cy, _), _ = reach
    _dock(s, (3 * _SPACING_M - cx, -cy))
    assert _choose(s) is None


def test_a_fixed_base_unique_zone_resolves_exactly_as_before() -> None:
    """The committed OpenArm shelf zones' base-frame zone, one name: no reach, no tf2, unchanged."""
    import yaml
    from openral_core import PlaceZone, RobotDescription
    from openral_world_state.object_tracker import TrackerSession
    from pydantic import TypeAdapter

    raw = yaml.safe_load(
        (_ROOT / "scenes/deploy/place_zones/openarm_restock_shelf.yaml").read_text()
    )
    zones = TypeAdapter(list[PlaceZone]).validate_python(raw["place_zones"])
    s = TrackerSession(
        RobotDescription.from_yaml(str(_ROOT / "robots/openarm/robot.yaml")),
        cell_m=0.02,
        grounding_wait_s=5.0,
    )
    s.place_zones = {z.target_id: z for z in zones}
    s.grid_stamp_ns = 10 * _S
    zone = next(z for z in zones if z.name == "upper_slot_2")
    region = s._zone_region(zone.target_id, zone.region.frame_id)
    assert region is not None and region.evidence_ref == "declared:upper_slot_2"
    assert region.pose == zone.region.pose


# The private Pro checkout holding the aisle scene; unset (CI, other hosts) skips.
_AISLE = Path(os.environ.get("OPENRAL_PRO_DIR") or "/nonexistent") / (
    "scenes/deploy/amr_shelf_aisle.yaml"
)


@pytest.mark.skipif(
    not _AISLE.exists(), reason="set OPENRAL_PRO_DIR to a Pro checkout with the aisle scene"
)
def test_at_each_aisle_dock_the_slot_of_that_shelf_is_chosen(
    reach: tuple[tuple[float, float, float], float],
) -> None:
    """The real aisle scene: the base exactly at each ``nav_goals`` dock picks its own shelf's
    ``s<k>_lower_slot_1`` out of the six that share the alias ``lower_1``."""
    import warnings

    from openral_core import DeployScene, RobotDescription
    from openral_core.geometry import homogeneous_from_quat_xyz
    from openral_world_state.object_tracker import TrackerSession
    from openral_world_state.object_tracker.session import zone_candidates_target_id

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        scene = DeployScene.from_yaml(str(_AISLE))
    s = TrackerSession(
        RobotDescription.from_yaml(str(_ROOT / "robots/openamrobot_v2/robot.yaml")),
        cell_m=0.02,
        grounding_wait_s=5.0,
    )
    s.place_zones = {z.target_id: z for z in scene.place_zones}
    s.zone_reach = reach
    s.grid_stamp_ns = 10 * _S
    target = zone_candidates_target_id([z for z in scene.place_zones if "lower_1" in z.aliases])
    assert len(target.split("|")) == 6
    for goal in scene.nav_goals:
        base_in_map = homogeneous_from_quat_xyz(goal.pose.xyz, goal.pose.quat_xyzw)
        s.zone_transform = lambda frame, stamp_ns, t=base_in_map: np.linalg.inv(t)
        s.grid_stamp_ns += _S  # a new grid per dock: `_zone_region` caches per grid stamp
        region = s._zone_region(target, s.frame_id)
        assert region is not None, goal.name
        assert region.evidence_ref == f"declared:{goal.name}_lower_slot_1"
