"""A carrier on a robot modelled from its MJCF reaches the composed graph whole (#793).

WidowX's manifest has no collision geometry: its kernel model is lowered from the MJCF
twin. With a scene carrier the composed safety kernel gets that arm model plus the
carrier, named in ``collision_carrier_links``, and the robot self-filter is handed the
same model. Before, the kernel got the carrier alone.

Per CLAUDE.md §1.11: the real ``widowx_twin`` scene (plus the carrier, in a copy), the
real manifest and MJCF, a real ``LaunchContext`` and ``compose_runtime_graph``. No mocks.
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
pytest.importorskip("mujoco")

pytestmark = pytest.mark.skipif(
    not os.environ.get("ROS_DISTRO"),
    reason="ROS_DISTRO not set — these tests require a sourced ROS 2 installation.",
)

_REPO_ROOT = Path(__file__).resolve().parents[3]
_LAUNCH_FILE = _REPO_ROOT / "packages" / "openral_rskill_ros" / "launch" / "deploy_e2e.launch.py"
_SCENE = _REPO_ROOT / "scenes" / "deploy" / "widowx_twin.yaml"
_FLOOR = {
    "shape": {"shape": "box", "half_extents_m": [0.06, 0.06, 0.005]},
    "origin_xyz_rpy": [0.0, 0.0, 0.1, 0.0, 0.0, 0.0],
}


def _text(subs: object) -> str:
    if isinstance(subs, list | tuple):
        return "".join(getattr(sub, "text", str(sub)) for sub in subs)
    return str(subs)


def _params(graph: list[object], executable: str) -> dict[str, Any]:
    from launch_ros.actions import Node

    for entity in graph:
        if isinstance(entity, Node) and getattr(entity, "_Node__node_executable", None) == (
            executable
        ):
            return {
                _text(key): value
                for params in getattr(entity, "_Node__parameters", None) or ()
                if isinstance(params, dict)
                for key, value in params.items()
            }
    raise AssertionError(f"{executable} not in the composed graph")


def _strings(value: object) -> list[str]:
    """A string-array parameter: launch_ros normalises each element to its YAML text."""
    assert isinstance(value, list | tuple)
    return [yaml.safe_load(_text(v)) for v in value]


def test_the_composed_kernel_keeps_the_mjcf_arm_beside_the_carrier(tmp_path: Path) -> None:
    from launch import LaunchContext
    from launch.actions import DeclareLaunchArgument

    raw = yaml.safe_load(_SCENE.read_text(encoding="utf-8"))
    raw["scene"].setdefault("backend_options", {})["link_attachments"] = [
        {"prim": "Tray", "link": "gripper_link", "collision": [_FLOOR]}
    ]
    scene = tmp_path / "widowx_tray.yaml"
    scene.write_text(yaml.safe_dump(raw), encoding="utf-8")

    spec = importlib.util.spec_from_file_location("deploy_e2e_launch_carrier_mjcf", _LAUNCH_FILE)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    ctx = LaunchContext()
    cfg = ctx.launch_configurations
    cfg["robot_yaml"] = str(_REPO_ROOT / "robots" / "widowx" / "robot.yaml")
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
    graph = list(module.compose_runtime_graph(ctx))

    kernel = _params(graph, "safety_kernel_node")
    names = _strings(kernel["collision_link_names"])
    assert _strings(kernel["collision_carrier_links"]) == ["Tray"]
    assert names[-1] == "Tray"
    assert "wx250s/upper_arm_link" in names and "wx250s/gripper_link" in names
    # The arm's capsules are still there: more primitives than the tray's one box.
    assert len(kernel["collision_capsule_link"]) >= 2
    assert len(kernel["collision_box_link"]) == 1
    # The self-filter poses the same model, so it drops the tray's returns too.
    self_filter = _params(graph, "robot_self_filter")
    assert _strings(self_filter["collision_link_names"]) == names
