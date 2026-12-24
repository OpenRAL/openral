"""Third-party git sources the installers run on the host are fetched at a fixed commit."""

from __future__ import annotations

import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from types import ModuleType

import pytest
from openral_sim import _deps
from structlog.testing import capture_logs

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


def _record_install(site: Path, dist: str, origin: dict[str, object]) -> None:
    """The metadata pip and uv leave behind for a git or an editable install."""
    info = site / f"{dist.replace('-', '_')}-1.0.dist-info"
    info.mkdir(parents=True)
    (info / "METADATA").write_text(f"Metadata-Version: 2.1\nName: {dist}\nVersion: 1.0\n")
    (info / "direct_url.json").write_text(json.dumps(origin))


def test_an_installed_backend_at_another_commit_is_reported(
    tmp_path: Path, upstream: tuple[str, str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Nothing reinstalls a backend that already imports, so its age must be said."""
    url, pin, head = upstream
    clone = tmp_path / "my clones" / "VLABench"
    subprocess.run(["git", "clone", "-q", url, str(clone)], check=True)
    site = tmp_path / "site"
    git_origin: dict[str, object] = {"url": url, "vcs_info": {"vcs": "git", "commit_id": head}}
    _record_install(site, "vlabench", {"url": clone.as_uri(), "dir_info": {"editable": True}})
    _record_install(site, "simpler_env", git_origin)
    monkeypatch.syspath_prepend(str(site))
    sources = (
        _deps.PinnedSource("VLABench", pin),
        _deps.PinnedSource("simpler-env", pin, f"simpler-env @ git+{url}@{pin}"),
        _deps.PinnedSource("not-installed-anywhere", pin),
    )
    plan = replace(_deps.get_plan("vlabench"), backend_id="t", probe=lambda: True, sources=sources)
    monkeypatch.setitem(_deps._PLANS, "t", lambda: plan)
    with capture_logs() as logs:
        _deps.ensure_backend_deps("t")
    assert [(e["log_level"], e["commit"], e["pinned"]) for e in logs] == [
        ("warning", head, pin)
    ] * 2
    move, reinstall = (e["fix"] for e in logs)
    assert pin in reinstall and "uv pip install" in reinstall

    # The printed command moves the clone and keeps what is only on this disk (assets).
    (clone / "assets.zip").write_text("12 GB")
    (clone / "setup.py").write_text("patched")
    command = move.removeprefix("to move it: ").split(", then")[0]
    subprocess.run(["bash", "-c", command], check=True, capture_output=True)
    assert _git(clone, "rev-parse", "HEAD") == pin
    assert (clone / "assets.zip").exists()
    (site / "simpler_env-1.0.dist-info" / "direct_url.json").unlink()  # as from PyPI
    with capture_logs() as logs:
        _deps.ensure_backend_deps("t")
    assert logs == []


@pytest.mark.parametrize("backend", _PLANS)
def test_every_fetched_source_is_compared_when_already_installed(backend: str) -> None:
    plan = _deps.get_plan(backend)
    fetched = {sha for step in plan.steps for sha in _SHA.findall(" ".join(step.argv))}
    assert fetched == {source.sha for source in plan.sources}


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


def test_no_unpinned_git_spec_anywhere() -> None:
    """Every ``git+https`` spec, in code, comment or doc, ends in a commit or a constant for one."""
    tracked = subprocess.run(
        ["git", "ls-files", "*.py", "*.md", "*.toml", "*.yaml", "*.yml", "*.sh", "Justfile"],
        cwd=_REPO, check=True, capture_output=True, text=True,
    ).stdout.split()  # fmt: skip
    spec = re.compile(r"git\+https://github\.com/(?!OpenRAL/)[\w.-]+/[\w.-]+")
    pinned = re.compile(r"[\"'\s]*(?:f\")?@([0-9a-f]{40}|\{_?[A-Z0-9_]+_(SHA|PIN|REV)\})")
    offenders = []
    for rel in set(tracked) - {"CHANGELOG.md", "tests/unit/test_git_source_pins.py"}:
        text = (_REPO / rel).read_text(encoding="utf-8")
        for match in spec.finditer(text):
            if not pinned.match(text, match.end()):  # the pin may be on the next line
                offenders.append(f"{rel}:{text.count(chr(10), 0, match.start()) + 1}")
    assert not offenders


def _verify_tool() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "verify_test_envs", _REPO / "tools" / "verify_test_envs.py"
    )
    assert spec is not None
    assert spec.loader is not None
    tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)
    return tool


@pytest.mark.parametrize("name", ["ROBOCASA_GR1", "PYREP", "RLBENCH", "THREEDDA"])
def test_verify_tool_refuses_an_older_clone(
    name: str,
    tmp_path: Path,
    upstream: tuple[str, str, str],
    monkeypatch: pytest.MonkeyPatch,
    capfd: pytest.CaptureFixture[str],
) -> None:
    """A clone from before the pins, or at an old one, must not be what the lane tests."""
    url, pin, head = upstream
    tool = _verify_tool()
    root = tmp_path / "repo"
    (root / ".venv/bin").mkdir(parents=True)
    python = root / ".venv/bin/python"
    # Runs the real clone helper. Every install is a no-op: none may touch this venv.
    python.write_text(
        f'#!/bin/sh\nif [ "$2" = openral_core.pinned_clone ]; then exec {sys.executable} "$@"; fi\n'
    )
    python.chmod(0o755)
    monkeypatch.setattr(tool, "REPO_ROOT", root)
    order = ["PYREP", "RLBENCH", "THREEDDA"]
    for other in [*order, "ROBOCASA_GR1"]:
        dest = tmp_path / other
        monkeypatch.setattr(tool, f"{other}_DIR", dest)
        monkeypatch.setattr(tool, f"{other}_REPO", url)
        monkeypatch.setattr(tool, f"{other}_SHA", head if other != name else pin)
        subprocess.run(["git", "clone", "-q", url, str(dest)], check=True)
    if name == "ROBOCASA_GR1":
        uv = tmp_path / "bin/uv"
        uv.parent.mkdir()
        uv.write_text("#!/bin/sh\nexit 0\n")
        uv.chmod(0o755)
        monkeypatch.setenv("PATH", f"{uv.parent}:{os.environ['PATH']}")
        code = tool._provision_after_sync("robocasa-gr1")
    else:
        monkeypatch.setattr(tool, "POLICY_SRC", tmp_path)
        monkeypatch.setattr(tool, "COPPELIASIM_ROOT", tmp_path)
        monkeypatch.setattr(tool, "RLBENCH_PYTHON", python)
        code = tool._provision_rlbench()
    assert code == 1
    assert f"{tmp_path / name} is at {head}, not the pinned {pin}" in capfd.readouterr().err


def test_verify_tool_uses_the_same_pins() -> None:
    tool = _verify_tool()
    assert tool.SIMPLER_ENV_SPEC == _deps._SIMPLER_ENV_GIT_URL
    assert tool.ROBOCASA_GR1_SHA == _deps._ROBOCASA_GR1_SHA
    for name in ("ROBOCASA_GR1_SHA", "PYREP_SHA", "RLBENCH_SHA", "THREEDDA_SHA", "CLIP_SHA"):
        assert _SHA.fullmatch(getattr(tool, name)), name


def test_verify_tool_keeps_every_clone_under_the_home_directory() -> None:
    """Installing a clone runs its setup.py, so it belongs where only this user can write."""
    tool = _verify_tool()
    dirs = [getattr(tool, name) for name in vars(tool) if name.endswith("_DIR")]
    assert tool.ROBOCASA_GR1_DIR in dirs
    for path in dirs:
        assert path.is_relative_to(Path.home() / ".cache" / "openral"), path
