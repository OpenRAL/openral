"""Each robot's place in the shared world, and what stopped it, reach ``/api/mission``.

openral-pro#99: a fleet console draws every robot of a scene with several robots in one
``world`` frame (``world_pose``, and a static ``world -> map`` TF per robot graph), and an
operator judges a reset from the stop's detail (``latch_detail``). Each robot's graph reads
its one-robot slice of the shared scene, written by ``openral deploy fleet`` (OpenRAL Pro).
"""

from __future__ import annotations

import importlib.util
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pytest
import yaml
from openral_core import DeployScene, Pose6D
from openral_core.geometry import (
    homogeneous_from_quat_xyz,
    quat_xyzw_to_yaw,
    yaw_to_quat_xyzw,
)
from openral_core.scene_paths import SCENE_ROBOT_ENV
from openral_observability.dashboard import TelemetryStore
from openral_observability.dashboard.app import mission_view
from openral_observability.dashboard.store import _within_latch_window

REPO_ROOT = Path(__file__).resolve().parents[2]
LAUNCH = REPO_ROOT / "packages/openral_rskill_ros/launch/deploy_e2e.launch.py"

# The kernel's collision evidence for a carried carton pressed into a shelf.
_COLLISION = json.dumps(
    {
        "kind": "collision",
        "collision_kind": "world",
        "link_a": "attached:trk:2",
        "link_b_or_object": "voxel_464002",
        "horizon_step": -1,
        "min_distance_m": -0.0145,
        "joint_positions_rad": [0.0] * 6,
    }
)
_DETAIL = {
    "kind": "collision",
    "collision_kind": "world",
    "link": "attached:trk:2",
    "other": "voxel_464002",
    "depth_m": 0.0145,
}


@pytest.fixture(scope="module")
def launch_module() -> object:
    """The real launch file, loaded by path: it is not an importable package."""
    for dep in ("launch", "launch_ros", "lifecycle_msgs", "openral_foxglove_bringup"):
        pytest.importorskip(dep, reason=f"{dep} is a module-level import of the launch file")
    spec = importlib.util.spec_from_file_location("deploy_e2e_launch_world_pose", LAUNCH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["deploy_e2e_launch_world_pose"] = module
    spec.loader.exec_module(module)
    return module


def _at(x: float, y: float, yaw: float, frame: str) -> dict[str, object]:
    return {"xyz": [x, y, 0.0], "quat_xyzw": list(yaw_to_quat_xyzw(yaw)), "frame_id": frame}


#: North's slice of an aisle it shares with another AMR: it starts at (-0.4, 2.4) in ``world``
#: facing south (-y), so the aisle's world goal (0.4, 1.1, yaw 0) is 1.3 m ahead and 0.8 m to
#: its left in its map, turned +90 degrees.
_NORTH_START = Pose6D(
    xyz=(-0.4, 2.4, 0.0), quat_xyzw=yaw_to_quat_xyzw(-math.pi / 2), frame_id="world"
)


def _aisle_file(tmp_path: Path) -> Path:
    raw = {
        "scene": {"id": "aisle", "backend": "isaacsim"},
        "robot_id": "openamrobot_v2",
        "base_pose": _NORTH_START.model_dump(mode="json"),
        "nav_goals": [{"name": "s5", "pose": _at(1.3, 0.8, math.pi / 2, "map")}],
    }
    path = tmp_path / "aisle.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    return path


def test_a_robot_graph_places_its_map_in_the_shared_world(
    launch_module: object, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``world -> map`` is the robot's start: it maps its own goals back onto the world's."""
    path = _aisle_file(tmp_path)
    monkeypatch.setenv(SCENE_ROBOT_ENV, "north")
    north = DeployScene.from_yaml(str(path))
    pose = launch_module._scene_robot_world_pose(north)  # type: ignore[attr-defined]  # reason: module loaded by path
    assert pose == _NORTH_START
    # The goal north reads in its map, through world <- map, is the scene's world goal.
    world_from_map = homogeneous_from_quat_xyz(pose.xyz, pose.quat_xyzw)
    goal = north.nav_goals[0].pose
    assert world_from_map @ np.array([*goal.xyz, 1.0]) == pytest.approx(
        [0.4, 1.1, 0.0, 1.0], abs=1e-9
    )
    node = launch_module._world_map_tf_node(pose, "map")  # type: ignore[attr-defined]  # reason: module loaded by path
    args = [str(a) for a in node._Node__arguments]  # reason: launch_ros keeps no public accessor
    values = dict(zip(args[::2], args[1::2], strict=True))
    assert (values["--frame-id"], values["--child-frame-id"]) == ("world", "map")
    assert [float(values[k]) for k in ("--x", "--y", "--z")] == pytest.approx(pose.xyz)
    assert [float(values[k]) for k in ("--qx", "--qy", "--qz", "--qw")] == pytest.approx(
        pose.quat_xyzw
    )
    assert quat_xyzw_to_yaw(*pose.quat_xyzw) == pytest.approx(-math.pi / 2)


def test_a_one_robot_graph_has_no_world_pose(
    launch_module: object, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No ``$OPENRAL_SCENE_ROBOT``: a slice, or any one-robot scene, has none."""
    monkeypatch.delenv(SCENE_ROBOT_ENV, raising=False)
    world_pose = launch_module._scene_robot_world_pose  # type: ignore[attr-defined]  # reason: module loaded by path
    assert world_pose(DeployScene.from_yaml(str(_aisle_file(tmp_path)))) is None
    one = DeployScene.from_yaml(str(REPO_ROOT / "scenes/deploy/openamrobot_v2_empty.yaml"))
    assert world_pose(one) is None
    assert world_pose(None) is None


def test_world_pose_reaches_the_mission_view_only_when_set() -> None:
    store = TelemetryStore()
    assert "world_pose" not in mission_view(store.snapshot())
    store.set_world_pose(-0.4, 2.4, -math.pi / 2)
    assert mission_view(store.snapshot())["world_pose"] == {
        "x": -0.4,
        "y": 2.4,
        "yaw": -math.pi / 2,
        "frame": "world",
    }


def _latch(store: TelemetryStore, latched: bool, reason: int = 10) -> None:
    store.set_safety_status(
        latched=latched,
        drop_reason=reason,
        drop_reason_label="kind_collision" if latched else "none",
        detail="",
        rskill_id="",
        trace_id="",
        stamp_unix=time.time(),
    )


def _stop(
    store: TelemetryStore, evidence: str = _COLLISION, kind_label: str = "kind_collision"
) -> None:
    store.record_safety_failure(
        kind_label=kind_label,
        severity_label="severity_abort",
        evidence_json=evidence,
        rskill_id="hf://qualia/restock",
        trace_id="",
        stamp_unix=time.time(),
    )


@pytest.mark.parametrize("stop_first", [True, False], ids=["stop-then-latch", "latch-then-stop"])
def test_a_latched_collision_names_what_it_hit(stop_first: bool) -> None:
    """The trigger and the latch ride two topics: either order gives the same detail."""
    store = TelemetryStore()
    assert mission_view(store.snapshot())["latch_detail"] is None
    if stop_first:
        _stop(store)
        _latch(store, True)
    else:
        _latch(store, True)
        _stop(store)
    view = mission_view(store.snapshot())
    assert view["latch_detail"] == pytest.approx(_DETAIL)
    _latch(store, True)  # the 1 Hz re-publish keeps it
    assert mission_view(store.snapshot())["latch_detail"] == pytest.approx(_DETAIL)
    _latch(store, False)
    assert mission_view(store.snapshot())["latch_detail"] is None


def test_a_peer_stop_reads_apart_from_a_world_stop() -> None:
    """``latch_detail`` keeps the evidence's ``collision_kind`` (#793)."""
    store = TelemetryStore()
    peer = json.loads(_COLLISION) | {"collision_kind": "peer", "link_b_or_object": "peer_voxel_3"}
    _stop(store, json.dumps(peer))
    _latch(store, True)
    detail = mission_view(store.snapshot())["latch_detail"]
    assert detail["collision_kind"] == "peer"
    assert detail["other"] == "peer_voxel_3"


def _peer_stop() -> str:
    peer = json.loads(_COLLISION) | {"collision_kind": "peer", "link_b_or_object": "peer_voxel_3"}
    return json.dumps(peer)


def test_a_peer_stop_right_after_a_world_stop_is_its_own_row() -> None:
    """Same kind, severity and skill, other ``collision_kind``: not folded into the world row."""
    store = TelemetryStore()
    _stop(store)
    _stop(store, _peer_stop())
    _latch(store, True)
    assert mission_view(store.snapshot())["latch_detail"]["collision_kind"] == "peer"
    rows = [e for e in store.snapshot()["events"] if e["kind"] == "safety.failure"]
    assert len(rows) == 2


def _age_last_stop(
    store: TelemetryStore, seconds: float, kind_label: str = "kind_collision"
) -> None:
    """Move the latest ``kind_label`` stop's recorded arrival ``seconds`` into the past."""
    ts, detail = store._last_stop_by_kind[kind_label]
    store._last_stop_by_kind[kind_label] = (ts - seconds, detail)


@pytest.mark.parametrize(
    "latch_first", [True, False], ids=["latch-then-repeat", "repeat-then-latch"]
)
def test_a_latch_long_after_the_first_stop_takes_a_near_repeat(latch_first: bool) -> None:
    """Stops repeat for 3 s before the latch: the latch is near a repeat, not the first stop."""
    store = TelemetryStore()
    _stop(store)
    _age_last_stop(store, 3.0)  # past the 2 s latch window, still in the 5 s coalescing run
    if latch_first:
        _latch(store, True)
        assert mission_view(store.snapshot())["latch_detail"] is None
        _stop(store)
    else:
        _stop(store)
        _latch(store, True)
    assert mission_view(store.snapshot())["latch_detail"] == pytest.approx(_DETAIL)
    assert store.snapshot()["topics"]["safety_failure"]["repeats"] == 1


def test_a_latch_without_a_stop_has_no_detail() -> None:
    """An operator E-STOP (no kernel stop) gets no detail."""
    store = TelemetryStore()
    _latch(store, True, reason=7)
    assert mission_view(store.snapshot())["latch_detail"] is None


_STALE = '{"kind": "perception", "sensor_id": "/openral/world_voxels", "staleness_ms": 900.0}'


def _latch_as(store: TelemetryStore, label: str, reason: int) -> None:
    store.set_safety_status(
        latched=True,
        drop_reason=reason,
        drop_reason_label=label,
        detail="",
        rskill_id="",
        trace_id="",
        stamp_unix=time.time(),
    )


def test_a_contact_flipping_between_world_and_peer_adds_one_row_per_kind() -> None:
    """A camera-seen peer can trip the world phase or the peer phase first, chunk by chunk."""
    store = TelemetryStore()
    for _ in range(10):
        _stop(store)
        _stop(store, _peer_stop())
    rows = [e for e in store.snapshot()["events"] if e["kind"] == "safety.failure"]
    assert len(rows) == 2
    assert store.snapshot()["topics"]["safety_failure"]["repeats"] == 18


def test_a_stream_of_other_stops_is_not_a_collision_latch_s_cause() -> None:
    """Stale-input refusals every chunk, then a collision latch whose trigger lands after it."""
    store = TelemetryStore()
    for _ in range(5):
        _stop(store, _STALE, kind_label="kind_perception")
    _latch(store, True)
    assert mission_view(store.snapshot())["latch_detail"] is None
    _stop(store)
    assert mission_view(store.snapshot())["latch_detail"] == pytest.approx(_DETAIL)


def test_an_operator_estop_during_a_stop_stream_takes_no_detail() -> None:
    store = TelemetryStore()
    _stop(store, _STALE, kind_label="kind_perception")
    _stop(store)
    _latch_as(store, "drop_external_estop", 106)
    assert mission_view(store.snapshot())["latch_detail"] is None


def test_a_latch_near_a_repeat_takes_the_repeat_s_own_detail() -> None:
    """A repeat matches the row's kind, not its link or depth: the latch shows the repeat's."""
    store = TelemetryStore()
    _stop(store)
    _age_last_stop(store, 3.0)
    later = json.loads(_COLLISION) | {"link_a": "link3", "min_distance_m": -0.05}
    _stop(store, json.dumps(later))
    _latch(store, True)
    detail = mission_view(store.snapshot())["latch_detail"]
    assert (detail["link"], detail["depth_m"]) == ("link3", pytest.approx(0.05))


def test_a_closer_stop_replaces_the_latch_s_detail() -> None:
    """A stop 1.5 s before the latch, then its real trigger right after: the trigger wins."""
    store = TelemetryStore()
    _stop(store)
    _age_last_stop(store, 1.5)
    _latch(store, True)
    assert mission_view(store.snapshot())["latch_detail"]["link"] == "attached:trk:2"
    _stop(store, _peer_stop())
    assert mission_view(store.snapshot())["latch_detail"]["collision_kind"] == "peer"
    _stop(store)  # arrives later than the peer stop, so farther from the latch: no take-back
    assert mission_view(store.snapshot())["latch_detail"]["collision_kind"] == "peer"


@pytest.mark.parametrize(
    ("stop", "latch", "same"),
    [(100.0, 102.0, True), (102.0, 100.0, True), (100.0, 102.01, False), (130.0, 100.0, False)],
)
def test_a_stop_belongs_to_a_latch_within_two_seconds_either_side(
    stop: float, latch: float, same: bool
) -> None:
    """An old collision's detail is not borrowed by a later latch, nor a later stop's."""
    assert _within_latch_window(stop, latch) is same


def test_other_stops_name_their_joint_and_carry_no_depth() -> None:
    store = TelemetryStore()
    _latch(store, True, reason=1)
    force = '{"kind": "force", "joint_or_ee": "arm_joint_2", "measured_n": 9.0, "limit_n": 5.0}'
    _stop(store, force)
    assert mission_view(store.snapshot())["latch_detail"] == {
        "kind": "force",
        "collision_kind": None,
        "link": "arm_joint_2",
        "other": "",
        "depth_m": None,
    }


def test_the_dashboard_refuses_a_malformed_world_pose() -> None:
    from openral_cli.main import app
    from typer.testing import CliRunner

    for bad in ("1,2", "a,b,c", "nan,0,0"):
        result = CliRunner().invoke(app, ["dashboard", "--world-pose", bad])
        assert result.exit_code == 2, (bad, result.output)
