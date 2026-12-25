"""Refuse a new dependency between OpenRAL packages.

CLAUDE.md §3 forbids crossing the seven layers without a recorded decision, and nothing
checked it. ``ALLOWED`` below freezes the edges that exist today, by AST and with lazy,
``TYPE_CHECKING`` and ``import_module("...")`` imports counted: hiding an import inside a
function does not remove the dependency. Test code is not checked.

* A new edge fails. Record the decision first, then add the edge here in the same PR.
* An edge that no longer exists also fails: delete it, so it cannot come back unnoticed.

Being in ``ALLOWED`` means "exists", not "is good": the commented edges go against the layer
order and are candidates for removal.

Usage::

    uv run python tools/check_import_contract.py           # check
    uv run python tools/check_import_contract.py --print   # today's edges, to paste below

Standard library only. Not part of the runtime.
"""

from __future__ import annotations

import ast
import sys
from pathlib import Path

#: Source directory -> the ``openral_*`` modules it may import.
ALLOWED: dict[str, frozenset[str]] = {
    "packages/openral_compliance": frozenset(
        {"openral_core", "openral_msgs", "openral_observability", "openral_safety_watchdog"}
    ),
    "packages/openral_foxglove_bringup": frozenset({"openral_core", "openral_msgs"}),
    "packages/openral_hal_node": frozenset({"openral_hal"}),
    "packages/openral_hal_openarm": frozenset({"openral_core"}),
    "packages/openral_hal_rizon": frozenset({"openral_core"}),
    "packages/openral_hal_unitree": frozenset({"openral_core", "openral_hal"}),
    "packages/openral_human_estop": frozenset(
        {"openral_core", "openral_msgs", "openral_safety_watchdog"}
    ),
    "packages/openral_nav2_bringup": frozenset(
        {"openral_core", "openral_hal", "openral_msgs", "openral_runner"}
    ),
    "packages/openral_perception_ros": frozenset(
        {
            "openral_core",
            "openral_hal",
            "openral_msgs",
            "openral_observability",
            "openral_rskill",
            "openral_runner",
        }
    ),
    "packages/openral_prompt_router": frozenset({"openral_msgs", "openral_observability"}),
    "packages/openral_reasoner_ros": frozenset(
        {
            "openral_core",
            "openral_msgs",
            "openral_observability",
            "openral_reasoner",
            "openral_rskill",
            "openral_sim",
            "openral_state_adapter",
            "openral_world_state",
            "openral_world_state_ros",
        }
    ),
    "packages/openral_rskill_ros": frozenset(
        {
            "openral_core",
            "openral_dataset",
            "openral_foxglove_bringup",
            "openral_hal",
            "openral_msgs",
            "openral_observability",
            "openral_reasoner",
            "openral_rskill",
            "openral_runner",
            "openral_safety",
            "openral_sensors",
            "openral_sim",
            "openral_state_adapter",
            "openral_world_state",
            "openral_world_state_ros",
        }
    ),
    "packages/openral_safety": frozenset({"openral_core", "openral_msgs", "openral_observability"}),
    "packages/openral_safety_watchdog": frozenset({"openral_core", "openral_msgs"}),
    "packages/openral_slam_bringup": frozenset({"openral_core"}),
    "packages/world_state": frozenset(
        {"openral_core", "openral_msgs", "openral_observability", "openral_world_state"}
    ),
    "python/cli": frozenset(
        {
            "openral_core",
            "openral_dataset",
            "openral_detect",
            "openral_hal",
            "openral_msgs",
            "openral_observability",
            "openral_reasoner",
            "openral_rskill",
            "openral_safety",
            "openral_sensors",
            "openral_sim",
        }
    ),
    # openral_hal: lazy asset fetchers, against the layer order.
    "python/core": frozenset({"openral_hal"}),
    "python/dataset": frozenset({"openral_core", "openral_observability"}),
    # openral_cli: against the layer order.
    "python/detect": frozenset(
        {
            "openral_cli",
            "openral_core",
            "openral_observability",
            "openral_rskill",
            "openral_sensors",
        }
    ),
    # openral_sim: against the layer order.
    "python/hal": frozenset(
        {"openral_core", "openral_msgs", "openral_observability", "openral_sensors", "openral_sim"}
    ),
    # openral_foxglove_bringup: a wheel importing a ROS package.
    "python/observability": frozenset({"openral_core", "openral_foxglove_bringup", "openral_msgs"}),
    "python/reasoner": frozenset({"openral_core", "openral_observability"}),
    "python/rskill": frozenset({"openral_core", "openral_observability", "openral_world_state"}),
    # openral_sim: against the layer order.
    "python/runner": frozenset(
        {
            "openral_core",
            "openral_dataset",
            "openral_hal",
            "openral_msgs",
            "openral_observability",
            "openral_rskill",
            "openral_sensors",
            "openral_sim",
            "openral_world_state",
        }
    ),
    "python/sensors": frozenset({"openral_core"}),
    "python/sim": frozenset(
        {
            "openral_core",
            "openral_dataset",
            "openral_hal",
            "openral_observability",
            "openral_rskill",
            "openral_runner",
            "openral_world_state",
        }
    ),
    "python/state_adapter": frozenset({"openral_core"}),
    "python/world_state": frozenset({"openral_core", "openral_observability"}),
}

_TEST_DIRS = {"test", "tests", "__pycache__", "build", "install", "log"}


def openral_imports(source: str, filename: str = "<string>") -> list[tuple[int, str]]:
    """``(line, top-level module)`` of every ``openral_*`` import in *source*.

    Example:
        >>> openral_imports("def f():\\n    from openral_hal.protocol import HAL\\n")
        [(2, 'openral_hal')]
    """
    hits: list[tuple[int, str]] = []
    for node in ast.walk(ast.parse(source, filename)):
        if not isinstance(node, ast.Import | ast.ImportFrom | ast.Call):
            continue
        names: list[str] = []
        if isinstance(node, ast.Import):
            names = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            names = [node.module]
        elif isinstance(node, ast.Call) and node.args and isinstance(node.args[0], ast.Constant):
            called = getattr(node.func, "attr", getattr(node.func, "id", ""))
            if called in {"import_module", "__import__"}:
                names = [str(node.args[0].value)]
        tops = {name.partition(".")[0] for name in names}
        hits += [(node.lineno, top) for top in sorted(tops) if top.startswith("openral_")]
    return hits


def find_edges(repo: Path) -> dict[str, dict[str, str]]:
    """Source directory -> imported ``openral_*`` module -> first ``file:line`` that does it."""
    edges: dict[str, dict[str, str]] = {}
    for root in sorted([*repo.glob("python/*/"), *repo.glob("packages/*/")]):
        owner = root.relative_to(repo).as_posix()
        own = {init.parent.name for init in root.glob("src/*/__init__.py")}
        own |= {init.parent.name for init in root.glob("*/__init__.py")}
        found: dict[str, str] = {}
        for path in sorted(root.rglob("*.py")):
            if _TEST_DIRS & set(path.relative_to(root).parts):
                continue
            for line, module in openral_imports(path.read_text(encoding="utf-8"), str(path)):
                if module not in own:
                    found.setdefault(module, f"{path.relative_to(repo).as_posix()}:{line}")
        if found:
            edges[owner] = dict(sorted(found.items()))
    return edges


def problems(edges: dict[str, dict[str, str]]) -> list[str]:
    """Every difference between *edges* and ``ALLOWED``, one line each."""
    out: list[str] = []
    for owner in sorted(edges.keys() | ALLOWED.keys()):
        found, allowed = edges.get(owner, {}), ALLOWED.get(owner, frozenset())
        out += [
            f"{where}: new dependency {owner} -> {module}"
            for module, where in found.items()
            if module not in allowed
        ]
        out += [
            f"{owner} -> {module} no longer exists: delete it from ALLOWED"
            for module in sorted(allowed - found.keys())
        ]
    return out


def main(argv: list[str] | None = None) -> int:
    """Check the repository this file is in. Returns 1 on any difference."""
    edges = find_edges(Path(__file__).resolve().parents[1])
    if "--print" in (sys.argv[1:] if argv is None else argv):
        for owner, found in edges.items():
            print(
                f'    "{owner}": frozenset({{{", ".join(f"{chr(34)}{m}{chr(34)}" for m in found)}}}),'
            )
        return 0
    differences = problems(edges)
    for line in differences:
        print(line)
    if differences:
        print(
            "check_import_contract: a layer boundary needs a recorded decision before it is "
            "crossed (CLAUDE.md §3); then edit ALLOWED in tools/check_import_contract.py."
        )
    return int(bool(differences))


if __name__ == "__main__":
    raise SystemExit(main())
