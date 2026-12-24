"""Third-party git sources fetched at a fixed commit, one implementation for all of them.

Used by the HAL's asset fetchers, the simulator installers (``openral_sim._deps``, which
run it as ``python -m openral_core.pinned_clone``), the sidecar launchers and
``tools/verify_test_envs.py``. What they fetch is run on the host, so the commit is
pinned and what is already on disk is never used without a word when it is not that commit.

A fetch is built in a staging directory beside the destination and renamed into place, so
the destination is never partial. A file lock makes a second process wait and then use the
first one's clone.
"""

from __future__ import annotations

import argparse
import contextlib
import fcntl
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path
from typing import Literal

import structlog

from openral_core.exceptions import ROSConfigError

__all__ = [
    "clone_changes",
    "clone_head",
    "ensure_pinned_clone",
    "fetch_pinned_clone",
    "warn_other_commit",
]

_log = structlog.get_logger(__name__)
_FULL_SHA = re.compile(r"[0-9a-f]{40}")
_STAGING = ".staging-"
# Variables that belong to one repository (git sets them for its hooks): they would replace
# the folder git is run in. ``git rev-parse --local-env-vars`` lists them, and GIT_NAMESPACE.
_REPO_VARS = frozenset(
    {
        "GIT_ALTERNATE_OBJECT_DIRECTORIES",
        "GIT_COMMON_DIR",
        "GIT_CONFIG",
        "GIT_CONFIG_COUNT",
        "GIT_CONFIG_PARAMETERS",
        "GIT_DIR",
        "GIT_GRAFT_FILE",
        "GIT_IMPLICIT_WORK_TREE",
        "GIT_INDEX_FILE",
        "GIT_NAMESPACE",
        "GIT_NO_REPLACE_OBJECTS",
        "GIT_OBJECT_DIRECTORY",
        "GIT_PREFIX",
        "GIT_REPLACE_REF_BASE",
        "GIT_SHALLOW_FILE",
        "GIT_WORK_TREE",
    }
)
# Settings given in the environment (a proxy, a login): only a command that uses the network
# gets them.
_CONFIG_VARS = frozenset({"GIT_CONFIG_COUNT", "GIT_CONFIG_PARAMETERS"})


def _git(repo: Path, *args: str, why: str) -> str:
    """Run git in ``repo`` and return its stdout; a failure is a ``ROSConfigError``.

    Git does not look for a repository above ``repo``.
    """
    dropped = _REPO_VARS - _CONFIG_VARS if args[0] in {"fetch", "submodule"} else _REPO_VARS
    git = shutil.which("git")
    if git is None:
        raise ROSConfigError(f"{why}: `git` is not on the PATH. Install git.")
    done = subprocess.run(
        [git, "-C", str(repo), *args],
        env={
            **{k: v for k, v in os.environ.items() if k not in dropped},
            "GIT_CEILING_DIRECTORIES": str(repo.resolve().parent),
            "GIT_TERMINAL_PROMPT": "0",
        },
        capture_output=True,
        text=True,
        errors="replace",
        check=False,
    )
    if done.returncode != 0:
        raise ROSConfigError(f"{why}: {done.stderr.strip() or f'git exited {done.returncode}'}")
    return done.stdout.strip()


def _is_absent(path: Path) -> bool:
    """Whether ``path`` is missing or an empty directory: nothing there to lose."""
    return not path.exists() or (path.is_dir() and next(path.iterdir(), None) is None)


def _identity(path: Path) -> tuple[int, int] | None:
    """Which directory ``path`` is now; another one after a rename into place."""
    try:
        stat = path.stat()
    except FileNotFoundError:
        return None
    return stat.st_dev, stat.st_ino


@contextlib.contextmanager
def _path_errors(what: str, path: Path) -> Iterator[None]:
    """An unusable folder (no permission, a file in the way, a full disk) as ``ROSConfigError``."""
    try:
        yield
    except OSError as exc:
        raise ROSConfigError(f"cannot use {path} for {what}: {exc}") from exc


@contextlib.contextmanager
def _locked(dest: Path) -> Iterator[None]:
    dest.parent.mkdir(parents=True, exist_ok=True)
    with open(dest.parent / f".{dest.name}.lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def fetch_pinned_clone(
    repo_url: str,
    sha: str,
    repo_dir: Path,
    *,
    submodule: str | None = None,
    what: str = "pinned asset repo",
    keep_if: Callable[[Path], bool] | None = None,
) -> None:
    """Put ``repo_url`` at commit ``sha`` into ``repo_dir``, replacing what is there.

    For a cache whose content the caller has just found missing or incomplete; use
    ``ensure_pinned_clone`` for a clone that may already be good. If another process put a
    new clone there while this one waited, that one is kept.

    Args:
        repo_url: Git remote to fetch from.
        sha: Full commit SHA. Never a branch or tag, which can move.
        repo_dir: Destination. A symlink is followed.
        submodule: Optional submodule path to ``update --init`` (relative
            gitdir links survive the rename).
        what: Human label for error messages (e.g. ``"OpenArm v2"``).
        keep_if: The caller's completeness check, asked again under the lock: when it holds
            for ``repo_dir``, another process finished it since the caller looked, and it is
            kept.

    Raises:
        ROSConfigError: ``sha`` is not a full SHA, ``git`` is missing, the
            fetch / checkout / submodule init fails, or ``repo_dir`` cannot be used.
    """
    with _path_errors(what, repo_dir):
        _fetch(repo_url, sha, repo_dir, submodule=submodule, what=what, keep_if=keep_if)


def _fetch(
    repo_url: str,
    sha: str,
    repo_dir: Path,
    *,
    submodule: str | None,
    what: str,
    keep_if: Callable[[Path], bool] | None,
) -> None:
    why = f"Failed to fetch {what} (pin {sha[:10]}) from {repo_url}"
    if not _FULL_SHA.fullmatch(sha):
        raise ROSConfigError(f"{why}: the pin {sha!r} is not a full SHA")
    dest = repo_dir.resolve()
    before = _identity(dest)
    with _locked(dest):
        if _identity(dest) != before or (keep_if is not None and keep_if(dest)):
            return
        prefix = f"{_STAGING}{dest.name}-"
        for stale in list(dest.parent.iterdir()):  # a fetch that was killed
            # mkdtemp's own part has no "-": ".staging-e2-more-x" belongs to "e2-more".
            if stale.name.startswith(prefix) and "-" not in stale.name[len(prefix) :]:
                shutil.rmtree(stale, ignore_errors=True)
        staging = Path(tempfile.mkdtemp(prefix=prefix, dir=dest.parent))
        staging.chmod(0o755)  # mkdtemp's 0700 would stay on the clone
        try:
            _git(staging, "init", "-q", why=why)
            _git(staging, "remote", "add", "origin", repo_url, why=why)
            _git(staging, "fetch", "-q", "--depth", "1", "origin", sha, why=why)
            _git(staging, "checkout", "-q", "--detach", "FETCH_HEAD", why=why)
            if submodule:
                _git(staging, "submodule", "update", "--init", submodule, why=why)
            if not _is_absent(dest):
                shutil.rmtree(dest)
            staging.rename(dest)
        except OSError as exc:
            raise ROSConfigError(f"{why}: cannot put it at {dest}: {exc}") from exc
        finally:
            shutil.rmtree(staging, ignore_errors=True)


def clone_head(clone: Path) -> str:
    """The full SHA the git checkout at ``clone`` is on.

    Raises:
        ROSConfigError: ``clone`` has no usable ``.git`` of its own (an enclosing repository
            is never read), or git cannot tell: a fetch interrupted before its first commit,
            or a clone that belongs to another user.
    """
    if not (clone / ".git").exists():
        raise ROSConfigError(f"{clone} is not a git checkout")
    why = f"cannot read the commit of {clone}"
    top = _git(clone, "rev-parse", "--show-toplevel", why=why)
    if Path(top).resolve() != clone.resolve():
        raise ROSConfigError(f"{why}: its .git belongs to the checkout at {top}")
    return _git(clone, "rev-parse", "HEAD", why=why)


def clone_changes(clone: Path) -> str:
    """The tracked files of ``clone`` that differ from its commit, as ``git status`` lists them.

    ``""`` when there are none. Untracked files are not changes. Call ``clone_head`` first:
    it refuses a folder without a repository of its own.

    Raises:
        ROSConfigError: git cannot read the clone.
    """
    why = f"cannot read the state of {clone}"
    return _git(clone, "status", "--porcelain", "--untracked-files=no", why=why)


def _move_hint(clone: Path, sha: str) -> str:
    at = f"git -C {shlex.quote(str(clone))}"
    return (
        f"to move it: {at} fetch --depth 1 origin {sha} && {at} checkout -f --detach {sha}, "
        "then run the same command again (discards edits to tracked files, keeps the rest)"
    )


def warn_other_commit(clone: Path, head: str, sha: str) -> None:
    """Log that ``clone`` is at ``head``, not the pinned ``sha``, and how to move it."""
    _log.warning(
        "pinned_clone.other_commit",
        path=str(clone),
        commit=head,
        pinned=sha,
        fix=_move_hint(clone, sha),
    )


def ensure_pinned_clone(
    repo_url: str,
    sha: str,
    dest: Path,
    *,
    on_mismatch: Literal["warn", "refuse", "checkout"] = "refuse",
    what: str = "pinned source",
) -> None:
    """Fetch ``repo_url`` at ``sha`` into ``dest`` unless a clone is already there.

    A missing or empty ``dest`` is fetched. An existing clone at another commit is, by
    ``on_mismatch``: kept with a warning (``warn``, for clones installed editable and patched
    in place), an error (``refuse``), or moved to ``sha`` (``checkout``). git reads no clone
    that belongs to another user, for example a cache mounted into a container: its
    commit is then unknown, which ``refuse`` refuses and the others only warn about.

    Raises:
        ROSConfigError: The fetch or the move failed, ``dest`` holds something else than a
            readable clone, ``refuse`` applies, or ``dest`` cannot be used. Says what to
            delete.
    """
    with _path_errors(what, dest):
        _ensure(repo_url, sha, dest, on_mismatch=on_mismatch, what=what)


def _ensure(repo_url: str, sha: str, dest: Path, *, on_mismatch: str, what: str) -> None:
    if _is_absent(dest):
        fetch_pinned_clone(repo_url, sha, dest, what=what)
    try:
        head = clone_head(dest)
    except ROSConfigError as exc:
        owner = dest.stat().st_uid
        if on_mismatch != "refuse" and (dest / ".git").exists() and owner != os.geteuid():
            _log.warning(
                "pinned_clone.commit_unknown",
                path=str(dest),
                owner_uid=owner,
                pinned=sha,
                reason="the clone belongs to another user, so git does not read it",
            )
            return
        raise ROSConfigError(
            f"{exc}. {what} belongs there at {sha}: move or delete {dest} and run it again."
        ) from exc
    if head == sha:
        return
    if on_mismatch == "warn":
        warn_other_commit(dest, head, sha)
    elif on_mismatch == "refuse":
        raise ROSConfigError(
            f"{dest} is at {head}, not the pinned {sha}: refusing to use it. Delete it to "
            f"fetch the pinned commit, or {_move_hint(dest, sha)}."
        )
    else:
        why = f"cannot move {dest} to the pinned {sha}"
        with _locked(dest.resolve()):
            if clone_head(dest) == sha:  # another process moved it while this one waited
                return
            _git(dest, "fetch", "-q", "--depth", "1", repo_url, sha, why=why)
            _git(dest, "checkout", "-q", "--detach", sha, why=why)


def main(argv: Sequence[str] | None = None) -> int:
    """``python -m openral_core.pinned_clone URL SHA DEST``: ``ensure_pinned_clone``."""
    parser = argparse.ArgumentParser(prog="python -m openral_core.pinned_clone")
    parser.add_argument("url")
    parser.add_argument("sha")
    parser.add_argument("dest", type=Path)
    parser.add_argument("--on-mismatch", choices=("warn", "refuse", "checkout"), default="refuse")
    args = parser.parse_args(argv)
    try:
        ensure_pinned_clone(
            args.url, args.sha, args.dest, on_mismatch=args.on_mismatch, what=args.url
        )
    except ROSConfigError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
