"""Third-party git sources the installers run on the host are fetched at a fixed commit."""

from __future__ import annotations

import importlib.util
import re
import shutil
import subprocess
from pathlib import Path
from types import ModuleType

import pytest
from openral_sim import _deps

_REPO = Path(__file__).resolve().parents[2]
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


def _install(argv: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(argv, capture_output=True, text=True, check=False)


def test_pinned_clone_fetches_the_pin_not_the_branch_tip(
    tmp_path: Path, upstream: tuple[str, str, str]
) -> None:
    url, pin, _ = upstream
    dest = tmp_path / "with space" / "clone"
    done = _install(_deps._pinned_clone_argv(url, pin, dest))
    assert done.returncode == 0, done.stderr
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
    done = _install(_deps._pinned_clone_argv(url, pin, dest))
    assert done.returncode == 0, done.stderr
    assert pin in done.stdout
    assert head in done.stdout
    assert (dest / "setup.py").read_text() == "patched locally"


@pytest.mark.parametrize("backend", _PLANS)
def test_a_pasted_hint_leaves_the_shell_open(
    backend: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The hint is printed after a failure, so its first commands often fail again."""
    monkeypatch.setenv("OPENRAL_CACHE_HOME", str(tmp_path / "cache"))
    hint = _deps.get_plan(backend).manual_hint
    # mkdir works and nothing else is found, so the command after it fails.
    (tmp_path / "mkdir").symlink_to(shutil.which("mkdir") or "/bin/mkdir")
    env = {"PATH": str(tmp_path), "HOME": str(tmp_path)}
    done = subprocess.run(
        [shutil.which("bash") or "bash", "--norc"],
        input=f"{hint}\necho still-here\n", env=env, cwd=tmp_path,
        capture_output=True, text=True, check=False,
    )  # fmt: skip
    assert "still-here" in done.stdout, done.stderr


@pytest.mark.parametrize("backend", _PLANS)
def test_plan_commands_and_hint_name_no_moving_ref(backend: str) -> None:
    plan = _deps.get_plan(backend)
    assert plan is not None
    for text in [*(" ".join(step.argv) for step in plan.steps), plan.manual_hint]:
        for line in re.split(r"&&|;|\n", text):
            if re.search(r"git\+https|https://github\.com", line):
                assert _SHA.search(line), line
        for spec in re.findall(r"git\+https://[^\s\"']+", text):
            assert re.search(r"@[0-9a-f]{40}$", spec), spec


def _verify_tool() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "verify_test_envs", _REPO / "tools" / "verify_test_envs.py"
    )
    assert spec is not None
    assert spec.loader is not None
    tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)
    return tool


def test_verify_tool_uses_the_same_pins() -> None:
    tool = _verify_tool()
    assert tool.SIMPLER_ENV_SPEC == _deps._SIMPLER_ENV_GIT_URL
    assert tool.ROBOCASA_GR1_SHA == _deps._ROBOCASA_GR1_SHA
    for name in ("ROBOCASA_GR1_SHA", "PYREP_SHA", "RLBENCH_SHA", "THREEDDA_SHA", "CLIP_SHA"):
        assert _SHA.fullmatch(getattr(tool, name)), name
