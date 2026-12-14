"""A peer's scene carrier reaches ``peer_voxels`` through the composed deploy graph (#793).

Robot a of a two-robot sim scene lists robot b as a peer. The scene's ``link_attachments``
give each robot a tote with ``collision``. The composed ``openral_peer_voxels`` node gets
peer b's collision model with b's tote as a link, and without a's own.

Per CLAUDE.md §1.11: the real ``isaac_openamrobot_v2_warehouse`` scene (plus the totes, in
a copy), the real ``openamrobot_v2`` manifest, a real ``LaunchContext`` and
``compose_runtime_graph``. No mocks.
"""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path
from typing import Any

import pytest
import yaml

pytest.importorskip("launch")
pytest.importorskip("launch_ros")
pytest.importorskip("openral_core")
pytest.importorskip("openral_safety")

pytestmark = pytest.mark.skipif(
    not os.environ.get("ROS_DISTRO"),
    reason="ROS_DISTRO not set — these tests require a sourced ROS 2 installation.",
)

_REPO_ROOT = Path(__file__).resolve().parents[3]
_LAUNCH_FILE = _REPO_ROOT / "packages" / "openral_rskill_ros" / "launch" / "deploy_e2e.launch.py"
_SCENE = _REPO_ROOT / "scenes" / "deploy" / "isaac_openamrobot_v2_warehouse.yaml"
_FLOOR = {
    "shape": {"shape": "box", "half_extents_m": [0.1191, 0.1759, 0.0045]},
    "origin_xyz_rpy": [0.3737, -0.0059, -0.42105, 0.0, 0.0, 0.0],
}


def _tote(prim: str, robot: str) -> dict[str, object]:
    return {"prim": prim, "link": "lift_carriage_link", "robot": robot, "collision": [_FLOOR]}


def _text(subs: object) -> str:
    if isinstance(subs, list | tuple):
        return "".join(getattr(sub, "text", str(sub)) for sub in subs)
    return str(subs)


def _peer_voxels_params(graph: list[object]) -> dict[str, Any]:
    from launch_ros.actions import Node

    for entity in graph:
        if isinstance(entity, Node) and getattr(entity, "_Node__node_executable", None) == (
            "peer_voxels"
        ):
            return {
                _text(key): value
                for params in getattr(entity, "_Node__parameters", None) or ()
                if isinstance(params, dict)
                for key, value in params.items()
            }
    raise AssertionError("peer_voxels not in the composed graph")


def test_the_composed_peer_grid_node_gets_the_peers_tote(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from launch import LaunchContext
    from launch.actions import DeclareLaunchArgument

    raw = yaml.safe_load(_SCENE.read_text(encoding="utf-8"))
    raw["scene"]["backend_options"]["link_attachments"] = [_tote("Tote", "a"), _tote("ToteB", "b")]
    scene = tmp_path / "two_totes.yaml"
    scene.write_text(yaml.safe_dump(raw), encoding="utf-8")
    monkeypatch.setenv("OPENRAL_SCENE_ROBOT", "a")
    monkeypatch.setenv(
        "OPENRAL_SCENE_PEERS", '[{"name": "b", "robot_id": "openamrobot_v2", "domain": 34}]'
    )
    monkeypatch.setenv("ROS_DOMAIN_ID", "30")
    monkeypatch.delenv("ROS_SECURITY_ENABLE", raising=False)

    spec = importlib.util.spec_from_file_location("deploy_e2e_launch_peer_carrier", _LAUNCH_FILE)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    ctx = LaunchContext()
    cfg = ctx.launch_configurations
    cfg["robot_yaml"] = str(_REPO_ROOT / "robots" / "openamrobot_v2" / "robot.yaml")
    cfg["hal_package"] = "openral_hal_node"
    cfg["hal_executable"] = "lifecycle_node.py"
    cfg["hal_node_name"] = "openral_hal_test"
    cfg["hal_params_file"] = str(tmp_path / "hal-params.yaml")
    for entity in module.generate_launch_description().entities:
        if isinstance(entity, DeclareLaunchArgument):
            entity.execute(ctx)
    cfg["hal_mode"] = "sim"
    cfg["enable_slam"] = "false"
    cfg["enable_nav2"] = "false"
    cfg["enable_octomap"] = "true"
    cfg["enable_octomap_kernel_check"] = "true"
    cfg["enable_object_detector"] = "false"
    cfg["enable_dashboard"] = "false"
    cfg["deploy_config"] = str(scene)

    params = _peer_voxels_params(list(module.compose_runtime_graph(ctx)))
    # launch_ros normalises each list element to its YAML text.
    names = [yaml.safe_load(_text(n)) for n in params["peer_b.collision_link_names"]]
    assert "ToteB" in names, "peer b's tote is a link of peer b in the peer grid"
    assert "Tote" not in names, "this robot's own tote is not the peer's"
