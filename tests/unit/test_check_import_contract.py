"""The import contract: today's package edges pass, a new one is refused."""

from __future__ import annotations

import importlib.util
import shutil
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]

_spec = importlib.util.spec_from_file_location(
    "check_import_contract", REPO / "tools" / "check_import_contract.py"
)
assert _spec is not None and _spec.loader is not None
contract = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(contract)


def test_the_repository_matches_the_frozen_edges() -> None:
    edges = contract.find_edges(REPO)
    assert "python/core" in edges and "packages/openral_rskill_ros" in edges
    assert contract.problems(edges) == []


@pytest.mark.parametrize(
    "line",
    [
        "import openral_runner\n",
        "def late():\n    from openral_runner.hal_factory import x\n",
        "import importlib\nm = importlib.import_module('openral_runner.x')\n",
    ],
)
def test_a_new_edge_is_refused_however_it_is_written(tmp_path: Path, line: str) -> None:
    """A copy of the real openral_core source tree with one import added."""
    shutil.copytree(REPO / "python/core", tmp_path / "python/core")
    (tmp_path / "python/core/src/openral_core/licensing.py").open("a").write(line)
    found = contract.problems(contract.find_edges(tmp_path))
    new = [p for p in found if "new dependency" in p]
    assert len(new) == 1
    assert new[0].startswith("python/core/src/openral_core/licensing.py:")
    assert new[0].endswith("python/core -> openral_runner")


def test_an_edge_that_disappeared_must_be_deleted_from_the_contract() -> None:
    edges = contract.find_edges(REPO)
    del edges["python/hal"]["openral_sensors"]
    assert contract.problems(edges) == [
        "python/hal -> openral_sensors no longer exists: delete it from ALLOWED"
    ]
