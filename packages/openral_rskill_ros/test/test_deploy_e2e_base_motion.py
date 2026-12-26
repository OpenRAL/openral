"""On a real deploy a navigation twist reaches the base through the safety kernel, or not at all.

Real manifests, a real ``LaunchContext`` and the real ``compose_runtime_graph``.
"""

from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Any

import pytest
import yaml
from _launch_test_common import import_launch_module

pytest.importorskip("launch")
pytest.importorskip("launch_ros")
pytest.importorskip("openral_core")
pytest.importorskip("mujoco")

pytestmark = [
    pytest.mark.skipif(
        not os.environ.get("ROS_DISTRO"),
        reason="ROS_DISTRO not set — these tests require a sourced ROS 2 installation.",
    ),
    pytest.mark.usefixtures("host_confined_ros_graph"),
]

_REPO_ROOT = Path(__file__).resolve().parents[3]
_LAUNCH_FILE = _REPO_ROOT / "packages" / "openral_rskill_ros" / "launch" / "deploy_e2e.launch.py"
_AMR = _REPO_ROOT / "robots" / "openamrobot_v2" / "robot.yaml"


def _nodes(robot_yaml: Path, hal_mode: str) -> dict[str, dict[str, Any]]:
    """Every node the deploy would start, by executable, with its evaluated parameters.

    Nodes behind an event handler (started once the HAL is active) are included.
    """
    from launch import LaunchContext
    from launch.actions import DeclareLaunchArgument, RegisterEventHandler
    from launch.events.process import ProcessExited
    from launch_ros.actions import Node
    from launch_ros.utilities import evaluate_parameters

    module = import_launch_module(_LAUNCH_FILE)
    ctx = LaunchContext()
    cfg = ctx.launch_configurations
    cfg["robot_yaml"] = str(robot_yaml)
    cfg["hal_package"] = "openral_hal_node"
    cfg["hal_executable"] = "lifecycle_node.py"
    cfg["hal_node_name"] = "openral_hal_openamrobot_v2"
    cfg["hal_params_file"] = "/tmp/openral-test-hal-params.yaml"
    for entity in module.generate_launch_description().entities:
        if isinstance(entity, DeclareLaunchArgument):
            entity.execute(ctx)
    cfg["hal_mode"] = hal_mode
    for leg in ("slam", "nav2", "octomap", "object_detector", "dashboard"):
        cfg[f"enable_{leg}"] = "false"

    found: dict[str, dict[str, Any]] = {}
    exited = ProcessExited(action=None, name="hal", cmd=[], cwd=None, env=None, pid=1, returncode=0)
    for entity in module.compose_runtime_graph(ctx):
        candidates = [entity]
        if isinstance(entity, RegisterEventHandler):
            on_exit = getattr(entity.event_handler, "_OnActionEventBase__on_event", None)
            gated_on_hal = getattr(on_exit, "__qualname__", "").startswith("_after_hal_active")
            candidates = list(on_exit(exited, ctx)) if on_exit and gated_on_hal else []
        for node in candidates:
            if not isinstance(node, Node):
                continue
            merged: dict[str, Any] = {}
            for params in evaluate_parameters(ctx, node._Node__parameters):
                if isinstance(params, dict):
                    merged.update(params)
            found[str(node._Node__node_executable)] = merged
    return found


_RELAY = "twist_to_action_relay_node.py"


def test_a_platform_that_cannot_be_routed_gets_no_navigation_goal() -> None:
    """``openamrobot_v2``: its platform has no input for a twist OpenRAL checked."""
    nodes = _nodes(_AMR, "real")
    for executable in ("runtime_node", "reasoner_node.py"):
        assert "'openamrobot_v2'" in nodes[executable]["base_motion_refusal"], executable
    assert _RELAY not in nodes


def test_a_routed_platform_is_relayed_through_the_kernel(tmp_path: Path) -> None:
    raw = yaml.safe_load(_AMR.read_text(encoding="utf-8"))
    (base,) = [p for p in raw["hal"]["parameters"]["defaults"]["parts"] if "Base" in p["entry"]]
    base["params"] |= {
        "nav_twist_topic": "/platform/nav_twist",
        "cmd_vel_topic": "/platform/checked_twist",
    }
    manifest = _AMR.with_name("routed_test_robot.yaml")  # beside its URDF: paths are relative
    manifest.write_text(yaml.safe_dump(raw), encoding="utf-8")
    try:
        nodes = _nodes(manifest, "real")
    finally:
        manifest.unlink()
    assert nodes["runtime_node"]["base_motion_refusal"] == ""
    assert nodes[_RELAY]["cmd_vel_topic"] == "/platform/nav_twist"
    assert nodes[_RELAY]["hal_mode"] == "real"


def test_sim_navigation_is_not_refused() -> None:
    assert _nodes(_AMR, "sim")["runtime_node"]["base_motion_refusal"] == ""


@pytest.mark.parametrize(("hal_mode", "relay"), [("real", "true"), ("sim", "false")])
def test_openrals_own_nav2_is_relayed_on_real_hardware(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, hal_mode: str, relay: str
) -> None:
    # An ament prefix holding the real package, so no built overlay is needed.
    index = tmp_path / "share/ament_index/resource_index/packages"
    index.mkdir(parents=True)
    (index / "openral_nav2_bringup").touch()
    (tmp_path / "share/openral_nav2_bringup").symlink_to(
        _REPO_ROOT / "packages/openral_nav2_bringup"
    )
    monkeypatch.setenv("AMENT_PREFIX_PATH", f"{tmp_path}:{os.environ['AMENT_PREFIX_PATH']}")
    include = import_launch_module(_LAUNCH_FILE)._build_nav2_include(
        "g1.yaml", use_sim_time=False, hal_mode=hal_mode, base_speeds=(0.3, math.inf)
    )
    arguments = dict(include.launch_arguments)
    assert arguments["cmd_vel_relay"] == relay
    # What the kernel enforces, a lower bound of the scene included; "" is "no bound".
    assert arguments["max_base_linear_speed_m_s"] == "0.3"
    assert arguments["max_base_angular_speed_rad_s"] == ""
