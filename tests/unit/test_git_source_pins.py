"""Third-party git sources the installers run on the host are fetched at a fixed commit."""

from __future__ import annotations

import importlib.util
import re
import shutil
import subprocess
from pathlib import Path

import pytest
from openral_sim import _deps

_REPO = Path(__file__).resolve().parents[2]
_FILES = (
    "python/sim/src/openral_sim/_deps.py",
    "python/sim/src/openral_sim/backends/simpler_env.py",
    "tools/verify_test_envs.py",
)
_SHA = re.compile(r"[0-9a-f]{40}")
_PLANS = ("robocasa_kitchen", "robocasa_gr1", "simpler_env", "vlabench")


def _git(repo: Path, *args: str) -> str:
    done = subprocess.run(
        ["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@example.invalid", *args],
        check=True, capture_output=True, text=True,
    )  # fmt: skip
    return done.stdout.strip()


@pytest.fixture
def upstream(tmp_path: Path) -> tuple[str, str, str]:
    """A real git repo with two commits: ``(url, pinned sha, newer HEAD sha)``."""
    repo = tmp_path / "upstream"
    repo.mkdir()
    _git(repo, "init", "-q")
    _git(repo, "config", "uploadpack.allowAnySHA1InWant", "true")
    shas = []
    for text in ("reviewed", "moved"):
        (repo / "setup.py").write_text(text)
        _git(repo, "add", "setup.py")
        _git(repo, "-c", "commit.gpgsign=false", "commit", "-q", "-m", text)
        shas.append(_git(repo, "rev-parse", "HEAD"))
    return repo.as_uri(), shas[0], shas[1]


def test_pinned_clone_fetches_the_pin_not_the_branch_tip(
    tmp_path: Path, upstream: tuple[str, str, str]
) -> None:
    url, pin, _ = upstream
    dest = tmp_path / "with space" / "clone"
    dest.parent.mkdir()
    script = _deps._pinned_clone_script(shutil.which("git") or "git", url, pin, dest)
    subprocess.run(["bash", "-c", script], check=True)
    assert _git(dest, "rev-parse", "HEAD") == pin
    assert (dest / "setup.py").read_text() == "reviewed"


def test_existing_clone_is_kept_and_reported(
    tmp_path: Path, upstream: tuple[str, str, str]
) -> None:
    """An installed robot's editable clone is patched in place: never moved, only reported."""
    url, pin, head = upstream
    dest = tmp_path / "clone"
    subprocess.run(["git", "clone", "-q", url, str(dest)], check=True)
    (dest / "setup.py").write_text("patched locally")
    script = _deps._pinned_clone_script(shutil.which("git") or "git", url, pin, dest)
    done = subprocess.run(["bash", "-c", script], check=True, capture_output=True, text=True)
    assert pin in done.stderr
    assert head in done.stderr
    assert (dest / "setup.py").read_text() == "patched locally"


@pytest.mark.parametrize("backend", _PLANS)
def test_plan_commands_and_hint_name_no_moving_ref(backend: str) -> None:
    plan = _deps.get_plan(backend)
    assert plan is not None
    for text in [*(" ".join(step.argv) for step in plan.steps), plan.manual_hint]:
        for line in re.split(r"&&|;|\n", text):
            if "git+https" in line or re.search(r"\bclone\b.*https|remote add", line):
                # A clone is allowed when the same command pins it afterwards.
                assert _SHA.search(text), line
        for spec in re.findall(r"git\+https://[^\s\"']+", text):
            assert re.search(r"@[0-9a-f]{40}$", spec), spec
    assert not re.search(r"clone --depth=1 https://github.com/robocasa", plan.manual_hint)


def test_no_unpinned_git_spec_in_the_installers() -> None:
    """Every ``git+https`` spec outside a comment ends in a commit or a ``*_SHA`` name."""
    offenders = []
    for rel in _FILES:
        source = (_REPO / rel).read_text(encoding="utf-8")
        lines = [line.split("#", 1)[0] for line in source.splitlines()]
        for number, line in enumerate(lines, 1):
            code = line + "".join(lines[number : number + 1])  # a spec may wrap once
            pinned = re.search(r"@([0-9a-f]{40}|\{_?[A-Z_]+_(SHA|PIN)\})", code)
            if "git+https://github.com" in line and "`" not in code and not pinned:
                offenders.append(f"{rel}:{number}")
    assert not offenders


def test_verify_tool_uses_the_same_pins() -> None:
    spec = importlib.util.spec_from_file_location(
        "verify_test_envs", _REPO / "tools" / "verify_test_envs.py"
    )
    assert spec is not None
    assert spec.loader is not None
    tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)
    assert tool.SIMPLER_ENV_SPEC == _deps._SIMPLER_ENV_GIT_URL
    assert tool.ROBOCASA_GR1_SHA == _deps._ROBOCASA_GR1_SHA
    for name in ("ROBOCASA_GR1_SHA", "PYREP_SHA", "RLBENCH_SHA", "THREEDDA_SHA", "CLIP_SHA"):
        assert _SHA.fullmatch(getattr(tool, name)), name
