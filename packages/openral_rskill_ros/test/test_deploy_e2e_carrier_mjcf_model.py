"""A carrier on a robot modelled from its MJCF reaches the composed graph whole (#793).

WidowX's manifest has no collision geometry: its kernel model is lowered from the MJCF
twin. With a scene carrier the composed safety kernel gets that arm model plus the
carrier, named in ``collision_carrier_links``, the robot self-filter is handed the same
model, the predictive-Cartesian EE link stays the arm's, and the real
``safety_kernel_node`` configures and activates on those parameters. Before, the kernel
got the carrier alone.

Per CLAUDE.md §1.11: the real ``widowx_twin`` scene (plus the carrier, in a copy), the
real manifest and MJCF, a real ``LaunchContext`` and ``compose_runtime_graph``, the real
kernel binary. No mocks.
"""

from __future__ import annotations

import importlib.util
import os
import time
import uuid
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
_ROBOT = _REPO_ROOT / "robots" / "widowx" / "robot.yaml"
_SCENE = _REPO_ROOT / "scenes" / "deploy" / "widowx_twin.yaml"
_CARRIER = "Tray"
_FLOOR = {
    "shape": {"shape": "box", "half_extents_m": [0.06, 0.06, 0.005]},
    "origin_xyz_rpy": [0.0, 0.0, 0.1, 0.0, 0.0, 0.0],
}


@pytest.fixture(autouse=True)
def _twin_loads() -> None:
    """WidowX's twin is an ``rd:`` description: without it the launch has no arm model."""
    import mujoco
    from openral_core import RobotDescription
    from openral_core.assets import resolve_asset

    description = RobotDescription.from_yaml(str(_ROBOT))
    assert description.assets.mjcf is not None, "WidowX's kernel model is its MJCF twin"
    try:
        path = resolve_asset(description.assets.mjcf, "mjcf", manifest_dir=_ROBOT.parent)
        mujoco.MjModel.from_xml_path(str(path))
    except Exception as exc:  # reason: any failure to load is "not available here"
        pytest.skip(f"the WidowX MJCF twin ({description.assets.mjcf}) does not load: {exc!r}")


def _text(subs: object) -> str:
    if isinstance(subs, list | tuple):
        return "".join(getattr(sub, "text", str(sub)) for sub in subs)
    return str(subs)


def _plain(value: object) -> object:
    """A launch_ros-normalised parameter value as the plain value a node receives."""
    if isinstance(value, int | float | bool):
        return value
    if isinstance(value, list | tuple):
        if value and hasattr(value[0], "text"):  # one value, as substitutions
            return yaml.safe_load(_text(value))
        return [_plain(v) for v in value]
    return yaml.safe_load(str(value))


def _kernel_and_filter(
    tmp_path: Path, *, carrier: bool, allowed_pairs: list[list[str]] | None = None
) -> tuple[dict[str, Any], dict[str, Any]]:
    """The composed safety kernel's and robot self-filter's parameters, as plain values.

    ``allowed_pairs`` is the scene's ``extra_allowed_collision_pairs``.
    """
    from launch import LaunchContext
    from launch.actions import DeclareLaunchArgument
    from launch_ros.actions import Node

    raw = yaml.safe_load(_SCENE.read_text(encoding="utf-8"))
    if carrier:
        raw["scene"].setdefault("backend_options", {})["link_attachments"] = [
            {"prim": _CARRIER, "link": "gripper_link", "collision": [_FLOOR]}
        ]
    if allowed_pairs:
        raw["extra_allowed_collision_pairs"] = allowed_pairs
    scene = tmp_path / f"widowx_{'tray' if carrier else 'bare'}.yaml"
    scene.write_text(yaml.safe_dump(raw), encoding="utf-8")

    spec = importlib.util.spec_from_file_location("deploy_e2e_launch_carrier_mjcf", _LAUNCH_FILE)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    ctx = LaunchContext()
    cfg = ctx.launch_configurations
    cfg["robot_yaml"] = str(_ROBOT)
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
    # As `openral deploy sim` hands the scene's safety block and allowed pairs over.
    from openral_core import DeployScene

    cfg["workcell_json"] = DeployScene.from_yaml(str(scene)).model_dump_json(exclude_unset=True)

    found: dict[str, dict[str, Any]] = {}
    for entity in module.compose_runtime_graph(ctx):
        executable = getattr(entity, "_Node__node_executable", None)
        if isinstance(entity, Node) and executable in ("safety_kernel_node", "robot_self_filter"):
            found[executable] = {
                _text(key): _plain(value)
                for params in getattr(entity, "_Node__parameters", None) or ()
                if isinstance(params, dict)
                for key, value in params.items()
            }
    return found["safety_kernel_node"], found["robot_self_filter"]


def _ee_link(kernel: dict[str, Any]) -> str:
    return str(kernel["collision_link_names"][kernel["collision_ee_link_index"]])


def test_the_composed_kernel_keeps_the_mjcf_arm_beside_the_carrier(tmp_path: Path) -> None:
    bare, _ = _kernel_and_filter(tmp_path, carrier=False)
    kernel, self_filter = _kernel_and_filter(tmp_path, carrier=True)
    names = kernel["collision_link_names"]
    assert kernel["collision_carrier_links"] == [_CARRIER]
    # The arm, link for link, then the carrier.
    assert names == [*bare["collision_link_names"], _CARRIER]
    assert kernel["collision_capsule_link"] == bare["collision_capsule_link"]
    assert len(kernel["collision_box_link"]) == 1
    # The look-ahead still steers the arm's own link, never the carrier below it.
    assert _ee_link(kernel) == _ee_link(bare) != _CARRIER
    # The self-filter poses the same model, so it drops the tray's returns too.
    assert self_filter["collision_link_names"] == names


def test_a_workcell_pair_in_manifest_names_resolves_in_the_mjcf_model(tmp_path: Path) -> None:
    """The scene writes ``[Tray, upper_arm_link]``; the kernel's link is the MJCF body."""
    kernel, _ = _kernel_and_filter(tmp_path, carrier=True)
    paired, _ = _kernel_and_filter(
        tmp_path, carrier=True, allowed_pairs=[[_CARRIER, "upper_arm_link"]]
    )
    names = paired["collision_link_names"]

    def pairs(params: dict[str, Any]) -> set[frozenset[str]]:
        flat = params["collision_allowed_pairs"]
        return {frozenset((names[a], names[b])) for a, b in zip(flat[::2], flat[1::2], strict=True)}

    assert pairs(paired) - pairs(kernel) == {frozenset((_CARRIER, "wx250s/upper_arm_link"))}
    # A link neither the manifest nor the model has is still refused.
    from openral_core.exceptions import ROSConfigError

    with pytest.raises(ROSConfigError, match="no_such_link"):
        _kernel_and_filter(tmp_path, carrier=True, allowed_pairs=[[_CARRIER, "no_such_link"]])


def test_the_real_kernel_configures_on_the_composed_model(tmp_path: Path) -> None:
    """``safety_kernel_node`` reaches ACTIVE on the composed arm-plus-carrier parameters."""
    rclpy = pytest.importorskip("rclpy")
    ament_index = pytest.importorskip("ament_index_python.packages")
    try:
        ament_index.get_package_prefix("openral_safety_kernel")
    except ament_index.PackageNotFoundError:
        pytest.skip("openral_safety_kernel is not built here (colcon overlay not sourced)")
    from tests.sim.safety._kernel_subprocess import (
        activate_kernel_node,
        isolated_domain_id,
        start_kernel,
        terminate_kernel,
    )

    kernel, _ = _kernel_and_filter(tmp_path, carrier=True)
    kernel["use_sim_time"] = False  # no /clock here; the lifecycle does not need one
    node_name = f"safety_kernel_carrier_{uuid.uuid4().hex[:8]}"
    log = tmp_path / "kernel.log"
    proc = start_kernel(
        kernel,
        node_name,
        isolated_domain_id(),
        log_path=log,
        params_file=tmp_path / "kernel.yaml",
    )
    try:
        time.sleep(1.5)
        rclpy.init()
        try:
            helper = rclpy.create_node("carrier_model_helper")
            active = activate_kernel_node(node_name, helper)
            helper.destroy_node()
        finally:
            rclpy.shutdown()
    finally:
        terminate_kernel(proc)
    output = log.read_text(encoding="utf-8", errors="replace")
    assert active, f"the kernel refused the composed model:\n{output[-3000:]}"
    assert f"carrier link {_CARRIER}" in output, output[-3000:]
