"""The wheels work without the repository: declared dependencies, no checkout file at import."""

from __future__ import annotations

import ast
import importlib.util
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import tomllib

REPO = Path(__file__).resolve().parents[2]

_spec = importlib.util.spec_from_file_location(
    "check_import_contract", REPO / "tools" / "check_import_contract.py"
)
assert _spec is not None and _spec.loader is not None
contract = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(contract)

#: Imported lazily and not declared, because the other package depends on this one already
#: (a cycle) or is ROS-only. Shrink it; do not add to it.
_KNOWN_UNDECLARED = {
    ("cli", "openral_msgs"),
    ("cli", "openral_safety"),
    ("core", "openral_hal"),
    ("hal", "openral_msgs"),
    ("hal", "openral_sim"),
    ("observability", "openral_foxglove_bringup"),
    ("observability", "openral_msgs"),
    ("runner", "openral_msgs"),
    ("runner", "openral_sim"),
}


def _declared(package: Path) -> set[str]:
    project = tomllib.loads((package / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    extras = project.get("optional-dependencies", {}).values()
    lines = [*project["dependencies"], *(d for extra in extras for d in extra)]
    return {re.split(r"[\[<>=!~; ]", d, maxsplit=1)[0].lower().replace("-", "_") for d in lines}


def test_every_imported_openral_package_is_declared() -> None:
    missing = {
        (owner.removeprefix("python/"), module)
        for owner, found in contract.find_edges(REPO).items()
        if owner.startswith("python/")
        for module in found.keys() - _declared(REPO / owner)
    }
    assert missing == _KNOWN_UNDECLARED


def test_structlog_is_declared_where_it_is_imported() -> None:
    undeclared = set()
    for package in REPO.glob("python/*/"):
        if "structlog" in _declared(package):
            continue
        for path in (package / "src").rglob("*.py"):
            for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
                if isinstance(node, ast.Import) and any(a.name == "structlog" for a in node.names):
                    undeclared.add(path.relative_to(REPO).as_posix())
    assert undeclared == set()


def test_openral_hal_imports_without_a_checkout(tmp_path: Path) -> None:
    """The real package copied out of the repository, as a wheel install lays it out."""
    shutil.copytree(REPO / "python/hal/src/openral_hal", tmp_path / "openral_hal")
    code = f"""
import openral_hal, openral_hal.panda_mobile as pm
from openral_core.exceptions import ROSConfigError
assert openral_hal.__file__.startswith({str(tmp_path)!r}), openral_hal.__file__
from openral_hal import *
from openral_hal.panda_mobile import *
try:
    pm.PANDA_MOBILE_DESCRIPTION
except ROSConfigError as exc:
    print("ROSConfigError:", exc)
"""
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(tmp_path), *sys.path])}
    run = subprocess.run(
        [sys.executable, "-c", code],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
    )
    assert run.returncode == 0, run.stderr
    assert "ships with the OpenRAL repository" in run.stdout


@pytest.mark.parametrize("module", ["__init__", "panda_mobile"])
def test_a_type_checker_does_not_see_the_module_getattr(module: str) -> None:
    """Seen, it gives every misspelled or removed ``openral_hal`` name type ``object``."""
    path = REPO / "python/hal/src/openral_hal" / f"{module}.py"
    top_level = ast.parse(path.read_text(encoding="utf-8")).body
    assert "__getattr__" not in {n.name for n in top_level if isinstance(n, ast.FunctionDef)}


def test_the_panda_mobile_constants_still_import_from_a_checkout() -> None:
    from openral_core import RobotDescription
    from openral_hal import PANDA_MOBILE_BASE_JOINT_NAMES, PANDA_MOBILE_JOINT_NAMES
    from openral_hal.panda_mobile import PANDA_MOBILE_DESCRIPTION, PandaMobileHAL

    on_disk = RobotDescription.from_yaml(str(REPO / "robots/panda_mobile/robot.yaml"))
    assert on_disk == PANDA_MOBILE_DESCRIPTION
    assert PandaMobileHAL().description == PANDA_MOBILE_DESCRIPTION
    assert PANDA_MOBILE_JOINT_NAMES[:3] == PANDA_MOBILE_BASE_JOINT_NAMES
    assert len(PANDA_MOBILE_JOINT_NAMES) == 11
