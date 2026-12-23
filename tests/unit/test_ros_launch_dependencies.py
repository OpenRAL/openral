"""Every ROS package a launch file starts is declared in its ``package.xml``.

``rosdep install`` and ``colcon build --packages-up-to`` only see ``package.xml``. An
undeclared package builds fine and then stops the launch with "package '...' not found".
"""

from __future__ import annotations

import ast
import re
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
_MANIFESTS = sorted([*REPO.glob("packages/*/package.xml"), *REPO.glob("cpp/*/package.xml")])

#: (package, launched package) that is optional on purpose; package.xml says why.
_OPTIONAL = {
    ("openral_rskill_ros", "moveit_ros_move_group"),
    ("openral_rskill_ros", "openral_slam_bringup"),
    ("openral_hal_openarm", "openarm_bringup"),
}


def _name(manifest: Path) -> str:
    name = ET.parse(manifest).getroot().findtext("name")
    assert name
    return name


def _run_depends(manifest: Path) -> set[str]:
    root = ET.parse(manifest).getroot()
    return {str(e.text) for e in root if e.tag in {"depend", "exec_depend"}}


def _launched(source: str) -> set[str]:
    """Literal ``package=`` values and package-share lookups in a launch file."""
    found: set[str] = set()
    for node in ast.walk(ast.parse(source)):
        if not isinstance(node, ast.Call):
            continue
        values: list[ast.expr] = [k.value for k in node.keywords if k.arg == "package"]
        called = getattr(node.func, "attr", getattr(node.func, "id", ""))
        if called in {"FindPackageShare", "get_package_share_directory"}:
            values += node.args[:1]
        found |= {str(v.value) for v in values if isinstance(v, ast.Constant)}
    return found


@pytest.mark.parametrize("manifest", _MANIFESTS, ids=_name)
def test_launched_packages_are_declared(manifest: Path) -> None:
    name = _name(manifest)
    files = sorted((manifest.parent / "launch").glob("*.py"))
    launched = {pkg for f in files for pkg in _launched(f.read_text(encoding="utf-8"))}
    optional = {pkg for owner, pkg in _OPTIONAL if owner == name}
    assert launched - _run_depends(manifest) - optional - {name} == set()
    assert optional <= launched, "an optional package is no longer launched: drop it"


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
