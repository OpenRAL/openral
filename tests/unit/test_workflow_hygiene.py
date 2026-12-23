"""Every workflow pins its actions, limits its token and runs what ``just lint`` runs."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pytest
import yaml

_REPO = Path(__file__).resolve().parents[2]
_WORKFLOWS = sorted((_REPO / ".github/workflows").glob("*.yml"))
_ACTIONS = sorted((_REPO / ".github/actions").glob("*/action.yml"))


def _load(path: Path) -> dict[str, Any]:
    loaded: dict[str, Any] = yaml.safe_load(path.read_text(encoding="utf-8"))
    return loaded


@pytest.mark.parametrize(
    "path", [*_WORKFLOWS, *_ACTIONS], ids=lambda p: f"{p.parent.name}/{p.stem}"
)
def test_actions_are_pinned_to_a_commit(path: Path) -> None:
    """A tag can be moved to other code; a commit cannot."""
    used = re.findall(r"^\s*(?:- )?uses:\s*(\S+)", path.read_text(encoding="utf-8"), re.MULTILINE)
    loose = [u for u in used if not u.startswith("./") and not re.search(r"@[0-9a-f]{40}$", u)]
    assert not loose


@pytest.mark.parametrize("path", _WORKFLOWS, ids=lambda p: p.stem)
def test_workflow_tokens_are_read_only_by_default(path: Path) -> None:
    """A job that needs more asks for it itself (docker-build has the one job)."""
    permissions = _load(path).get("permissions")
    assert isinstance(permissions, dict), "no top-level permissions: the repository default applies"
    writes = {scope for scope, access in permissions.items() if access == "write"}
    assert writes <= ({"packages"} if path.stem == "docker-build" else set())


def _quality_steps() -> list[dict[str, Any]]:
    steps: list[dict[str, Any]] = _load(_REPO / ".github/workflows/quality.yml")["jobs"]["quality"][
        "steps"
    ]
    return steps


def test_quality_runs_every_pre_commit_hook() -> None:
    """A hook runs only where a contributor installed it; a skipped one has its own step."""
    steps = _quality_steps()
    step = next(s for s in steps if "pre-commit run --all-files" in s.get("run", ""))
    ran = "\n".join(s.get("run", "") for s in steps)
    config = _load(_REPO / ".pre-commit-config.yaml")
    entries = {h["id"]: str(h.get("entry", "")) for r in config["repos"] for h in r["hooks"]}
    entries |= {"ruff": "uv run ruff check .", "ruff-format": "uv run ruff format --check ."}
    skipped = step["env"]["SKIP"].split(",")
    assert not [hook for hook in skipped if not entries[hook] or entries[hook] not in ran]


def test_quality_checks_the_git_sources_of_every_file() -> None:
    """The selector picks no test for a doc, and a doc can tell a user to install a moving ref."""
    from tests.unit import test_git_source_pins as pins

    (run,) = [s["run"] for s in _quality_steps() if "test_git_source_pins" in s.get("run", "")]
    assert run.split("-k ")[1] in pins.test_no_unpinned_git_spec_anywhere.__name__


def test_quality_runs_every_lint_check() -> None:
    """A check that only ``just lint`` runs is a check nobody is held to."""
    justfile = (_REPO / "Justfile").read_text(encoding="utf-8")
    recipe = justfile.split("\nlint:\n", 1)[1].split("\n\n", 1)[0]
    checks = [line.strip() for line in recipe.splitlines() if line.strip()]
    assert len(checks) > 5
    ran = "\n".join(step.get("run", "") for step in _quality_steps())
    assert not [check for check in checks if check not in ran]
