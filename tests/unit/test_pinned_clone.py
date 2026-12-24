"""``openral_core.pinned_clone`` on real git repositories: every state a clone folder can be in."""

from __future__ import annotations

import fcntl
import os
import shutil
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

import pytest
from openral_core.exceptions import ROSConfigError
from openral_core.pinned_clone import (
    _REPO_VARS,
    clone_head,
    ensure_pinned_clone,
    fetch_pinned_clone,
)

pytestmark = pytest.mark.skipif(shutil.which("git") is None, reason="git not on PATH")


def _git(repo: Path, *args: str) -> str:
    done = subprocess.run(
        ["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@example.invalid", *args],
        check=True, capture_output=True, text=True,
    )  # fmt: skip
    return done.stdout.strip()


@pytest.fixture
def upstream(tmp_path: Path) -> tuple[str, str, str]:
    """``(url, pinned sha, newer HEAD sha)`` of a two-commit repository."""
    repo = tmp_path / "upstream"
    repo.mkdir()
    _git(repo, "init", "-q")
    _git(repo, "config", "uploadpack.allowAnySHA1InWant", "true")
    for text in ("reviewed", "moved"):
        (repo / "setup.py").write_text(text)
        _git(repo, "add", "setup.py")
        _git(repo, "-c", "commit.gpgsign=false", "commit", "-q", "-m", text)
    return repo.as_uri(), _git(repo, "rev-parse", "HEAD~1"), _git(repo, "rev-parse", "HEAD")


def _run(*args: str | Path) -> subprocess.Popen[str]:
    argv = [sys.executable, "-m", "openral_core.pinned_clone", *map(str, args)]
    return subprocess.Popen(argv, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)


@pytest.mark.parametrize("state", ["missing", "empty", "symlink to an empty folder"])
def test_nothing_there_is_fetched(
    state: str, tmp_path: Path, upstream: tuple[str, str, str]
) -> None:
    url, pin, _ = upstream
    dest = tmp_path / "repos" / "clone"
    if state == "empty":
        dest.mkdir(parents=True)
    elif state != "missing":
        (tmp_path / "big disk").mkdir()
        dest.parent.mkdir()
        dest.symlink_to(tmp_path / "big disk")
    ensure_pinned_clone(url, pin, dest)
    assert clone_head(dest) == pin
    assert (dest / "setup.py").read_text() == "reviewed"
    ensure_pinned_clone("file:///gone", pin, dest)  # nothing to fetch the second time


@pytest.mark.parametrize("on_mismatch", ["warn", "refuse", "checkout"])
def test_an_interrupted_clone_says_what_to_delete(
    on_mismatch: str, tmp_path: Path, upstream: tuple[str, str, str]
) -> None:
    url, pin, _ = upstream
    dest = tmp_path / "clone"
    _git(tmp_path, "init", "-q", str(dest))
    run = _run("--on-mismatch", on_mismatch, url, pin, dest)
    out, _ = run.communicate(timeout=60)
    assert run.returncode == 1
    assert f"move or delete {dest} and run it again" in out
    assert "Traceback" not in out


def test_a_folder_that_is_no_clone_is_not_touched(
    tmp_path: Path, upstream: tuple[str, str, str]
) -> None:
    url, pin, _ = upstream
    (tmp_path / "clone").mkdir()
    (tmp_path / "clone" / "notes.txt").write_text("mine")
    with pytest.raises(ROSConfigError, match="not a git checkout"):
        ensure_pinned_clone(url, pin, tmp_path / "clone", on_mismatch="warn")
    assert (tmp_path / "clone" / "notes.txt").read_text() == "mine"


def test_a_clone_at_another_commit(
    tmp_path: Path, upstream: tuple[str, str, str], events_of: Callable[[str], list[Any]]
) -> None:
    url, pin, head = upstream
    dest = tmp_path / "clone"
    _git(tmp_path, "clone", "-q", url, str(dest))
    with pytest.raises(ROSConfigError, match=f"{head}, not the pinned {pin}"):
        ensure_pinned_clone(url, pin, dest)
    logs = events_of("openral_core.pinned_clone._log")
    ensure_pinned_clone(url, pin, dest, on_mismatch="warn")
    assert [(e["commit"], e["pinned"]) for e in logs] == [(head, pin)]
    assert clone_head(dest) == head
    (dest / "untracked.py").touch()
    ensure_pinned_clone(url, pin, dest, on_mismatch="checkout")
    assert clone_head(dest) == pin
    assert (dest / "untracked.py").exists()


@pytest.mark.skipif(os.geteuid() != 0, reason="only root can give a clone to another user")
def test_a_clone_of_another_user(
    tmp_path: Path, upstream: tuple[str, str, str], events_of: Callable[[str], list[Any]]
) -> None:
    """A cache mounted into a container: usable, but never without saying its commit is unknown."""
    url, pin, _ = upstream
    dest = tmp_path / "clone"
    ensure_pinned_clone(url, pin, dest)
    for path in (dest, dest / ".git"):
        os.chown(path, 12345, 12345)
    logs = events_of("openral_core.pinned_clone._log")
    ensure_pinned_clone(url, pin, dest, on_mismatch="warn")
    ensure_pinned_clone(url, pin, dest, on_mismatch="checkout")
    assert [(e["event"], e["owner_uid"]) for e in logs] == [
        ("pinned_clone.commit_unknown", 12345)
    ] * 2
    with pytest.raises(ROSConfigError, match="dubious ownership"):
        ensure_pinned_clone(url, pin, dest)


def test_a_clone_finished_since_the_caller_looked_is_kept(
    tmp_path: Path, upstream: tuple[str, str, str]
) -> None:
    """Published between the caller's own check and the fetch: asked again under the lock."""
    url, pin, _ = upstream
    dest = tmp_path / "clone"
    fetch_pinned_clone(url, pin, dest)
    inode = dest.stat().st_ino
    fetch_pinned_clone("file:///gone", pin, dest, keep_if=lambda d: (d / "setup.py").is_file())
    assert dest.stat().st_ino == inode
    fetch_pinned_clone(url, pin, dest, keep_if=lambda d: (d / "missing.py").is_file())
    assert dest.stat().st_ino != inode


def test_installs_at_the_same_time_share_one_clone(
    tmp_path: Path, upstream: tuple[str, str, str]
) -> None:
    url, pin, _ = upstream
    dest = tmp_path / "repos" / "clone"
    killed = dest.parent / ".staging-clone-killed"  # gigabytes, for a real source
    killed.mkdir(parents=True)
    runs = [_run(url, pin, dest) for _ in range(4)]
    for run in runs:
        out, _ = run.communicate(timeout=60)
        assert run.returncode == 0, out
    assert clone_head(dest) == pin
    assert sorted(p.name for p in dest.parent.iterdir()) == [".clone.lock", "clone"]


def test_a_failed_fetch_leaves_nothing(tmp_path: Path, upstream: tuple[str, str, str]) -> None:
    url, _, _ = upstream
    dest = tmp_path / "repos" / "clone"
    for sha, reason in (("0" * 40, "Failed to fetch"), ("main", "not a full SHA")):
        with pytest.raises(ROSConfigError, match=reason):
            fetch_pinned_clone(url, sha, dest)
    assert not dest.exists()
    assert not list(tmp_path.glob("repos/.staging*"))


def test_fetch_replaces_an_incomplete_cache_entry(
    tmp_path: Path, upstream: tuple[str, str, str]
) -> None:
    url, pin, _ = upstream
    dest = tmp_path / "clone"
    fetch_pinned_clone(url, pin, dest)
    (dest / "setup.py").unlink()
    fetch_pinned_clone(url, pin, dest)
    assert (dest / "setup.py").exists()


@pytest.mark.parametrize("on_mismatch", ["warn", "refuse", "checkout"])
@pytest.mark.parametrize("broken", ["empty .git", "core.worktree elsewhere", "GIT_DIR is set"])
def test_an_enclosing_repository_is_never_read_or_moved(
    broken: str,
    on_mismatch: Literal["warn", "refuse", "checkout"],
    tmp_path: Path,
    upstream: tuple[str, str, str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    url, pin, head = upstream
    outer = tmp_path / "outer"
    _git(tmp_path, "clone", "-q", url, str(outer))
    dest = outer / "cache" / "clone"
    (dest / ".git").mkdir(parents=True)
    if broken == "core.worktree elsewhere":
        _git(dest, "init", "-q")
        _git(dest, "fetch", "-q", url, head)
        _git(dest, "update-ref", "HEAD", head)
        _git(dest, "config", "core.worktree", str(outer))
    elif broken == "GIT_DIR is set":  # git sets it for its hooks
        monkeypatch.setenv("GIT_DIR", str(outer / ".git"))
    with pytest.raises(ROSConfigError, match="move or delete"):
        ensure_pinned_clone(url, pin, dest, on_mismatch=on_mismatch)
    monkeypatch.delenv("GIT_DIR", raising=False)
    assert _git(outer, "rev-parse", "HEAD") == head
    assert (outer / "setup.py").read_text() == "moved"


def test_cleaning_up_keeps_the_staging_folder_of_a_longer_name(
    tmp_path: Path, upstream: tuple[str, str, str]
) -> None:
    """Another process may be fetching ``e2-more`` there right now."""
    url, pin, _ = upstream
    (tmp_path / "repos" / ".staging-e2-more-abcd1234").mkdir(parents=True)
    (tmp_path / "repos" / ".staging-e2-abcd1234").mkdir()
    fetch_pinned_clone(url, pin, tmp_path / "repos" / "e2")
    assert (tmp_path / "repos" / ".staging-e2-more-abcd1234").is_dir()
    assert not (tmp_path / "repos" / ".staging-e2-abcd1234").exists()


def test_an_unusable_cache_folder_is_named(tmp_path: Path, upstream: tuple[str, str, str]) -> None:
    url, pin, _ = upstream
    (tmp_path / "cache").write_text("a file")
    dest = tmp_path / "cache" / "clone"
    for fetch in (ensure_pinned_clone, fetch_pinned_clone):
        with pytest.raises(ROSConfigError, match=f"cannot use {dest}"):
            fetch(url, pin, dest)


def test_moving_a_clone_waits_for_the_lock(tmp_path: Path, upstream: tuple[str, str, str]) -> None:
    url, pin, head = upstream
    dest = tmp_path / "clone"
    _git(tmp_path, "clone", "-q", url, str(dest))
    with open(tmp_path / ".clone.lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        run = _run("--on-mismatch", "checkout", url, pin, dest)
        with pytest.raises(subprocess.TimeoutExpired):
            run.wait(timeout=3)
        assert clone_head(dest) == head
    out, _ = run.communicate(timeout=60)
    assert run.returncode == 0, out
    assert clone_head(dest) == pin


def test_every_variable_git_calls_local_to_a_repository_is_dropped(tmp_path: Path) -> None:
    assert set(_git(tmp_path, "rev-parse", "--local-env-vars").split()) <= _REPO_VARS
