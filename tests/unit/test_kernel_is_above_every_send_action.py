"""Every ``send_action`` call in the shipped source is behind the C++ safety kernel.

The kernel checks what arrives on ``/openral/candidate_action``. So code may call
``send_action`` in two places only: on a ``ROSPublishingHAL``, which publishes there, or in
the HAL node, which plays what the kernel republished on ``/openral/safe_action`` (and the
HALs that node owns). A new caller anywhere else could drive a robot with no check: route it
through ``ROSPublishingHAL`` instead of adding it here.

A source scan, because "nothing else calls this" is not something a fixture can show.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
_SOURCE_DIRS = ("python", "packages", "tools", "examples", "scripts", "skills", "rskills")

_BEFORE_THE_KERNEL = {
    "packages/openral_rskill_ros/openral_rskill_ros/rskill_runner_node.py",
    "packages/openral_nav2_bringup/openral_nav2_bringup/twist_to_action_relay_node.py",
}
_AFTER_THE_KERNEL = {
    "python/hal/src/openral_hal/lifecycle.py",
    "python/hal/src/openral_hal/composed.py",
    "python/hal/src/openral_hal/so100_follower.py",
}


def _is_test(path: Path) -> bool:
    return path.name.startswith("test_") or not {"test", "tests"}.isdisjoint(path.parts)


def _calls(path: Path, name: str) -> bool:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    return any(
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == name
        for node in ast.walk(tree)
    )


def test_send_action_is_called_only_on_the_kernel_path() -> None:
    callers = {
        str(path.relative_to(_REPO_ROOT))
        for top in _SOURCE_DIRS
        for path in (_REPO_ROOT / top).rglob("*.py")
        if not _is_test(path.relative_to(_REPO_ROOT)) and _calls(path, "send_action")
    }
    assert callers == _BEFORE_THE_KERNEL | _AFTER_THE_KERNEL


def test_the_callers_before_the_kernel_hold_a_publishing_hal() -> None:
    for name in _BEFORE_THE_KERNEL:
        text = (_REPO_ROOT / name).read_text(encoding="utf-8")
        assert "ROSPublishingHAL(" in text, name
        assert "build_hal(" not in text, name


def test_nothing_installed_can_stand_in_for_the_kernel() -> None:
    """Only the kernel publishes ``/openral/safe_action``; the test stand-in cannot be started."""
    publisher = re.compile(r"create_\w*publisher[^;)]*\"/openral/safe_action\"")
    publishers = {
        path.relative_to(_REPO_ROOT)
        for top in (*_SOURCE_DIRS, "cpp")
        for suffix in ("py", "cpp")
        for path in (_REPO_ROOT / top).rglob(f"*.{suffix}")
        if not _is_test(path.relative_to(_REPO_ROOT))
        and publisher.search(path.read_text(encoding="utf-8"))
    }
    stand_in = Path("packages/openral_safety/openral_safety/supervisor_node.py")
    assert publishers - {stand_in} == {Path("cpp/openral_safety_kernel/src/lifecycle_kernel.cpp")}

    assert "PROGRAMS" not in (_REPO_ROOT / "packages/openral_safety/CMakeLists.txt").read_text()
    tree = ast.parse((_REPO_ROOT / stand_in).read_text(encoding="utf-8"))
    assert not any(isinstance(node, ast.FunctionDef) and node.name == "main" for node in tree.body)
