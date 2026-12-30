"""Every ROS package a package launches or imports is declared in its ``package.xml``.

``rosdep install`` and ``colcon build --packages-up-to`` only see ``package.xml``. An
undeclared package builds fine and then stops the launch with "package '...' not found",
or the node with ModuleNotFoundError.
"""

from __future__ import annotations

import ast
import re
import xml.etree.ElementTree as ET
from collections.abc import Callable
from functools import cache
from pathlib import Path
from typing import Any

import pytest
import yaml

REPO = Path(__file__).resolve().parents[2]
_MANIFESTS = sorted([*REPO.glob("packages/*/package.xml"), *REPO.glob("cpp/*/package.xml")])

#: (package, launched or imported package) that is optional on purpose, and why.
_OPTIONAL = {
    ("openral_rskill_ros", "moveit_ros_move_group"): "started only when installed",
    ("openral_rskill_ros", "pick_ik"): "MoveIt's other IK plugin, used only when installed",
    ("openral_rskill_ros", "openral_slam_bringup"): "only with SLAM on",
    # One robot's vendor bringup (`hal.real_bringup`), with that vendor's controllers.
    ("openral_rskill_ros", "openral_hal_openarm"): "only for the real OpenArm",
    ("openral_rskill_ros", "openral_hal_rizon"): "only for the real dual Rizon",
    ("openral_rskill_ros", "openral_hal_unitree"): "only for the real G1 and H2",
    ("openral_rskill_ros", "zed_wrapper"): "a vendor driver a scene names, in its own workspace",
    ("openral_hal_openarm", "openarm_bringup"): "the vendor's own workspace",
    ("openral_hal_openarm", "openarm_hardware"): "the vendor's own workspace",
    ("openral_hal_unitree", "unitree_g1_description"): "NVIDIA's, from deps.repos",
    ("openral_slam_bringup", "isaac_ros_visual_slam"): "NVIDIA's, for the cuVSLAM backend",
    ("openral_slam_bringup", "nvblox_ros"): "NVIDIA's, for the cuVSLAM backend",
    # The kernel's own CI build stays C++ only; kernel_only.launch.py is a bench launch.
    ("openral_safety_kernel", "launch"): "bench launch",
    ("openral_safety_kernel", "launch_ros"): "bench launch",
    ("openral_safety_kernel", "openral_safety"): "bench launch",
}


@cache
def _manifest_values(pattern: str, *path: str) -> set[str]:
    """Every value under ``path`` in the YAML files matching ``pattern`` (lists are walked)."""
    found: list[Any] = [
        yaml.load(f.read_text("utf-8"), Loader=yaml.CSafeLoader) for f in REPO.glob(pattern)
    ]
    for key in path:
        flat = [i for v in found for i in (v if isinstance(v, list) else [v])]
        found = [v[key] for v in flat if isinstance(v, dict) and v.get(key)]
    assert found, f"no {'.'.join(path)} in {pattern}"
    return {str(v) for v in found}


def _hal_packages() -> set[str]:
    from openral_cli.deploy_sim import _GENERIC_HAL_PACKAGE

    return {_GENERIC_HAL_PACKAGE}


#: A package name a launch file gets from outside, as written there, and where it comes from.
_FROM_OUTSIDE: dict[str, Callable[[], set[str]]] = {
    "LaunchConfiguration('hal_package').perform(context)": _hal_packages,
    "real_bringup.partition(':')": lambda: {
        v.partition(":")[0] for v in _manifest_values("robots/*/robot.yaml", "hal", "real_bringup")
    },
    "_XACRO[robot_model]": lambda: {"unitree_g1_description", "openral_hal_unitree"},
    "d.package": lambda: _manifest_values("scenes/deploy/*.yaml", "drivers", "package"),
}


def _name(manifest: Path) -> str:
    name = ET.parse(manifest).getroot().findtext("name")
    assert name
    return name


def _run_depends(manifest: Path) -> set[str]:
    root = ET.parse(manifest).getroot()
    return {str(e.text) for e in root if e.tag in {"depend", "exec_depend"}}


def _called(node: ast.Call) -> str:
    return str(getattr(node.func, "attr", getattr(node.func, "id", "")))


def _resolve(expr: ast.expr, tree: ast.Module) -> set[str]:
    """The package names ``expr`` can hold, through assignments and call arguments.

    Raises:
        AssertionError: the name comes from somewhere this cannot follow: say where in
            ``_FROM_OUTSIDE``.
    """
    if isinstance(expr, ast.Constant):
        return {str(expr.value)}
    if ast.unparse(expr) in _FROM_OUTSIDE:
        return _FROM_OUTSIDE[ast.unparse(expr)]()
    sources: list[ast.expr] = []
    if isinstance(expr, ast.Name):
        functions = [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)]
        scopes: list[ast.AST] = [f for f in functions if any(n is expr for n in ast.walk(f))]
        # Innermost function first, then the module.
        for scope in [*scopes[::-1], tree]:
            for node in ast.walk(scope):
                if isinstance(node, ast.Assign) and any(
                    isinstance(n, ast.Name) and n.id == expr.id
                    for target in node.targets
                    for n in ast.walk(target)
                ):
                    sources.append(node.value)
            args = [a.arg for a in scope.args.args] if isinstance(scope, ast.FunctionDef) else []
            if isinstance(scope, ast.FunctionDef) and expr.id in args:
                for call in ast.walk(tree):
                    if isinstance(call, ast.Call) and _called(call) == scope.name:
                        sources += call.args[args.index(expr.id) :][:1]
                        sources += [k.value for k in call.keywords if k.arg == expr.id]
            if sources:
                break
    assert sources, f"cannot tell what `{ast.unparse(expr)}` names: add it to _FROM_OUTSIDE"
    return {pkg for source in sources for pkg in _resolve(source, tree)}


@cache
def _launched(source: str) -> set[str]:
    """Every package a launch file starts a node of, or looks up the share directory of."""
    tree = ast.parse(source)
    found: set[str] = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        values: list[ast.expr] = [k.value for k in node.keywords if k.arg == "package"]
        if _called(node) in {
            "FindPackageShare",
            "get_package_prefix",
            "get_package_share_directory",
        }:
            values += node.args[:1]
        found |= {pkg for value in values for pkg in _resolve(value, tree)}
    return found


#: Python packages that only an installed ROS 2 has, beside ``*_msgs`` and ``*_interfaces``.
_ROS_PYTHON = {
    "ament_index_python",
    "launch",
    "launch_ros",
    "launch_testing",
    "message_filters",
    "rclpy",
    "rosbag2_py",
    "sensor_msgs_py",
    "tf2_ros",
}


def _imported(manifest: Path) -> set[str]:
    """The ROS packages the package's own Python (not its tests) imports."""
    modules: set[str] = set()
    for path in manifest.parent.rglob("*.py"):
        if "test" in path.relative_to(manifest.parent).parts:
            continue
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Import):
                modules |= {alias.name.partition(".")[0] for alias in node.names}
            elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
                modules.add(node.module.partition(".")[0])
    ros = _ROS_PYTHON | {_name(m) for m in _MANIFESTS}
    # `packages/world_state` ships its module under another name.
    modules = {"openral_world_state" if m == "openral_world_state_ros" else m for m in modules}
    return {m for m in modules if m in ros or m.endswith(("_msgs", "_interfaces"))}


@pytest.mark.parametrize("manifest", _MANIFESTS, ids=_name)
def test_launched_and_imported_packages_are_declared(manifest: Path) -> None:
    name = _name(manifest)
    files = sorted((manifest.parent / "launch").glob("*.py"))
    used = {pkg for f in files for pkg in _launched(f.read_text(encoding="utf-8"))}
    used |= _imported(manifest)
    optional = {pkg for owner, pkg in _OPTIONAL if owner == name}
    assert used - _run_depends(manifest) - optional - {name} == set()
    assert optional <= used, "an optional package is no longer used: drop it"


def test_the_deploy_launch_starts_the_hal_node_package() -> None:
    """It is named through a launch argument, so a scan for literals misses it (#892 review)."""
    launch = REPO / "packages/openral_rskill_ros/launch/deploy_e2e.launch.py"
    assert "openral_hal_node" in _launched(launch.read_text(encoding="utf-8"))


def test_in_tree_run_dependencies_have_no_cycle() -> None:
    """colcon refuses to order a workspace whose packages depend on each other."""
    graph = {_name(m): _run_depends(m) for m in _MANIFESTS}
    left = {name: deps & graph.keys() for name, deps in graph.items()}
    while ready := {name for name, deps in left.items() if not deps & left.keys()}:
        left = {name: deps for name, deps in left.items() if name not in ready}
    assert left == {}


@pytest.mark.parametrize("path", ["Justfile", "docker/inference/Dockerfile.x86"])
def test_packages_select_builds_every_in_tree_dependency(path: str) -> None:
    """``--packages-select`` fails when a selected package's in-tree dependency is not built."""
    graph = {_name(m): _run_depends(m) for m in _MANIFESTS}
    text = (REPO / path).read_text(encoding="utf-8")
    # Every selection in the file, together: Docker builds the vendor package in an earlier step.
    lists = re.findall(r"colcon build[^&#]*?--packages-select((?:\s|\\|\w)+)", text)
    selected = {word for found in lists for word in re.findall(r"\w+", found)} & graph.keys()
    assert "openral_rskill_ros" in selected
    assert {d for name in selected for d in graph[name] & graph.keys()} - selected == set()


def test_the_deploy_image_builds_every_package_the_workspace_builds() -> None:
    """``enable_slam`` fails in an image that left openral_slam_bringup out."""

    def selected(path: str) -> set[str]:
        text = (REPO / path).read_text(encoding="utf-8")
        blocks = re.findall(r"--packages-select((?:(?: |\\\n)+\w+)+)", text)
        assert blocks, f"no --packages-select in {path}"
        return {name for block in blocks for name in re.findall(r"\w+", block)}

    workspace = selected("Justfile")
    assert "openral_safety_kernel" in workspace
    assert workspace - selected("docker/inference/Dockerfile.x86") == set()
