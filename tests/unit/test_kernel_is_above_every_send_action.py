"""Every ``send_action`` call in the shipped source is behind the C++ safety kernel.

The kernel checks what arrives on ``/openral/candidate_action``. So code may call
``send_action`` in two places only: on a ``ROSPublishingHAL``, which publishes there, or in
the HAL node, which plays what the kernel republished on ``/openral/safe_action`` (and the
HALs that node owns). One caller passes the kernel by, in simulation only: the mobile base's
``/cmd_vel``. A new caller anywhere else could drive a robot with no check: route it through
``ROSPublishingHAL`` instead of adding it here.

A source scan, because "nothing else calls this" is not something a fixture can show.
"""

from __future__ import annotations

import ast
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
_SOURCE_DIRS = ("python", "packages", "cpp", "tools", "examples", "scripts", "skills", "rskills")

_BEFORE_THE_KERNEL = {
    "packages/openral_rskill_ros/openral_rskill_ros/rskill_runner_node.py",
    "packages/openral_nav2_bringup/openral_nav2_bringup/twist_to_action_relay_node.py",
}
_AFTER_THE_KERNEL = {
    "python/hal/src/openral_hal/lifecycle.py",
    "python/hal/src/openral_hal/composed.py",
    "python/hal/src/openral_hal/so100_follower.py",
}
_IN_SIMULATION_ONLY = {"python/hal/src/openral_hal/mobile_base_bridge.py"}
_SEND_NAMES = {"send_action", "_send_action_traced"}
_SAFE_ACTION = "/openral/safe_action"
# These name the topic to read it, record it or guard it, and publish other topics.
_READS_SAFE_ACTION = {
    "packages/openral_safety_watchdog/openral_safety_watchdog/deadman_watchdog_node.py",
    "packages/world_state/openral_world_state_ros/object_tracker_node.py",
    "python/hal/src/openral_hal/lifecycle.py",
}


def _is_test(path: Path) -> bool:
    return path.name.startswith("test_") or not {"test", "tests"}.isdisjoint(path.parts)


def _python_sources() -> dict[str, ast.Module]:
    """Every shipped Python file, with the installed programs that have no ``.py`` suffix."""
    sources = {}
    for top in _SOURCE_DIRS:
        for path in (_REPO_ROOT / top).rglob("*"):
            name = path.relative_to(_REPO_ROOT)
            if _is_test(name) or not path.is_file() or path.suffix not in ("", ".py"):
                continue
            if not path.suffix:
                with path.open("rb") as file:
                    if b"python" not in file.readline(200):
                        continue
            sources[str(name)] = ast.parse(path.read_text(encoding="utf-8"))
    return sources


def _names_used(tree: ast.Module) -> set[str]:
    """The attributes and names a file uses, called or handed on, without what it defines."""
    return {
        node.attr if isinstance(node, ast.Attribute) else node.id
        for node in ast.walk(tree)
        if isinstance(node, ast.Attribute | ast.Name)
    }


def test_send_action_is_called_only_on_the_kernel_path() -> None:
    sources = _python_sources()
    assert "packages/openral_rskill_ros/scripts/runtime_node" in sources
    callers = {name for name, tree in sources.items() if _names_used(tree) & _SEND_NAMES}
    assert callers == _BEFORE_THE_KERNEL | _AFTER_THE_KERNEL | _IN_SIMULATION_ONLY


def test_the_callers_before_the_kernel_hold_a_publishing_hal() -> None:
    for name in _BEFORE_THE_KERNEL:
        text = (_REPO_ROOT / name).read_text(encoding="utf-8")
        assert "ROSPublishingHAL(" in text, name
        assert "build_hal(" not in text, name


def test_nothing_installed_can_stand_in_for_the_kernel() -> None:
    """Only the kernel publishes ``/openral/safe_action``; the test stand-in cannot be started."""
    sources = _python_sources()
    publishers = {
        name
        for name, tree in sources.items()
        if any("publisher" in used and "create" in used for used in _names_used(tree))
        and any(
            isinstance(node, ast.Constant) and node.value == _SAFE_ACTION for node in ast.walk(tree)
        )
    }
    stand_in = "packages/openral_safety/openral_safety/supervisor_node.py"
    assert publishers == _READS_SAFE_ACTION | {stand_in}
    for name in _READS_SAFE_ACTION:
        for call in (node for node in ast.walk(sources[name]) if isinstance(node, ast.Call)):
            made = getattr(call.func, "attr", "") or getattr(call.func, "id", "")
            inside = {n.value for n in ast.walk(call) if isinstance(n, ast.Constant)}
            assert not (made.endswith("publisher") and _SAFE_ACTION in inside), name
    in_cpp = {
        str(path.relative_to(_REPO_ROOT))
        for top in ("cpp", "packages")
        for path in (_REPO_ROOT / top).rglob("*.[ch]pp")
        if not _is_test(path.relative_to(_REPO_ROOT))
        and f'"{_SAFE_ACTION}"' in path.read_text(encoding="utf-8")
    }
    assert in_cpp == {"cpp/openral_safety_kernel/src/lifecycle_kernel.cpp"}

    assert "PROGRAMS" not in (_REPO_ROOT / "packages/openral_safety/CMakeLists.txt").read_text()
    tree = ast.parse((_REPO_ROOT / stand_in).read_text(encoding="utf-8"))
    assert not any(isinstance(node, ast.FunctionDef) and node.name == "main" for node in tree.body)
