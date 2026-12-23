"""Dependabot watches every place a dependency is pinned.

A directory it is not told about is silently never updated.
"""

from __future__ import annotations

import fnmatch
import subprocess
from pathlib import Path

import yaml

_REPO = Path(__file__).resolve().parents[2]


def _watched() -> dict[str, list[str]]:
    config = yaml.safe_load((_REPO / ".github/dependabot.yml").read_text(encoding="utf-8"))
    return {
        entry["package-ecosystem"]: entry.get("directories") or [entry["directory"]]
        for entry in config["updates"]
    }


def _tracked_directories(pattern: str) -> set[str]:
    files = subprocess.run(
        ["git", "ls-files", pattern], cwd=_REPO, capture_output=True, text=True, check=True
    ).stdout.split()
    assert files, f"nothing tracked matches {pattern}"
    return {(Path("/") / f).parent.as_posix() for f in files}


def test_the_lockfile_ci_installs_from_is_updated() -> None:
    """The ``pip`` ecosystem edits ``pyproject.toml`` and leaves ``uv.lock`` behind."""
    watched = _watched()
    assert watched["uv"] == ["/"]
    assert "pip" not in watched


def test_every_dockerfile_and_composite_action_is_watched() -> None:
    watched = _watched()
    for ecosystem, pattern in (("docker", "*Dockerfile*"), ("github-actions", "*/action.yml")):
        for directory in _tracked_directories(pattern):
            assert any(fnmatch.fnmatch(directory, glob) for glob in watched[ecosystem]), (
                f"{ecosystem} updates miss {directory}"
            )
