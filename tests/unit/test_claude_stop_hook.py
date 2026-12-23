"""The Claude Code Stop hook blocks a cloud session while `scripts/check.py` fails.

Runs the real `.claude/hooks/on-stop.sh` as Claude Code does (JSON on stdin,
`CLAUDE_PROJECT_DIR` set) with the real `scripts/check.py`, in a throwaway repo. The check
passes there while nothing differs from `origin/master`. After a change it fails on the
missing `uv.lock`, before it needs any tool or the network.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
HOOK = REPO_ROOT / ".claude" / "hooks" / "on-stop.sh"
BLOCK = 2


def _stop(
    project: Path, *, remote: str = "true", cwd: Path | None = None, tmp: Path | None = None
) -> subprocess.CompletedProcess[str]:
    env = {
        **os.environ,
        "CLAUDE_PROJECT_DIR": str(project),
        "CLAUDE_CODE_REMOTE": remote,
        "TMPDIR": str(tmp or project.parent),
    }
    payload = json.dumps({"session_id": "a1b2-c3", "cwd": str(cwd or project)})
    return subprocess.run(
        ["bash", str(HOOK)], input=payload, env=env, capture_output=True, text=True, check=False
    )


def _git(repo: Path, *args: str) -> None:
    identity = ["-c", "user.name=t", "-c", "user.email=t@example.com"]
    subprocess.run(["git", "-C", str(repo), *identity, *args], check=True)


@pytest.fixture
def project(tmp_path: Path) -> Path:
    """Create a repo that holds the real checker and has no change yet."""
    repo = tmp_path / "project"
    (repo / "scripts").mkdir(parents=True)
    shutil.copy(REPO_ROOT / "scripts" / "check.py", repo / "scripts")
    _git(repo, "init", "-q")
    _git(repo, "add", ".")
    _git(repo, "commit", "-qm", "x")
    _git(repo, "update-ref", "refs/remotes/origin/master", "HEAD")
    return repo


def _break(repo: Path) -> None:
    (repo / "new.py").write_text("x = 1\n")


def test_passing_check_lets_claude_stop(project: Path) -> None:
    done = _stop(project)
    assert done.returncode == 0
    assert "No changes" in done.stderr


def test_failing_check_sends_claude_back_with_the_output(project: Path) -> None:
    _break(project)
    done = _stop(project)
    assert done.returncode == BLOCK
    assert "uv.lock" in done.stderr
    assert done.stdout.strip()  # empty stdout can read as a missing hook script


def test_third_failure_in_a_row_gives_up_loudly(project: Path) -> None:
    _break(project)
    assert [_stop(project).returncode for _ in range(2)] == [BLOCK, BLOCK]
    done = _stop(project)
    assert done.returncode == 0
    assert "Do not merge" in json.loads(done.stdout)["systemMessage"]


def test_a_pass_resets_the_count(project: Path) -> None:
    _break(project)
    assert [_stop(project).returncode for _ in range(2)] == [BLOCK, BLOCK]
    (project / "new.py").unlink()
    assert _stop(project).returncode == 0
    _break(project)
    assert _stop(project).returncode == BLOCK


def test_an_unwritable_temp_folder_gives_up_instead_of_looping(project: Path) -> None:
    _break(project)
    done = _stop(project, tmp=project / "missing")
    assert done.returncode == 0
    assert "Do not merge" in json.loads(done.stdout)["systemMessage"]


def test_the_worktree_claude_works_in_is_the_one_checked(project: Path, tmp_path: Path) -> None:
    other = tmp_path / "other"
    _git(project, "worktree", "add", "-q", str(other))
    assert _stop(project, cwd=other).returncode == 0
    _break(other)
    assert _stop(project, cwd=other).returncode == BLOCK
    (other / "scripts" / "check.py").unlink()
    assert _stop(project, cwd=other).returncode == BLOCK


def test_another_repo_is_not_checked(project: Path, tmp_path: Path) -> None:
    unrelated = tmp_path / "unrelated"
    shutil.copytree(project, unrelated)
    _break(unrelated)
    assert _stop(unrelated).returncode == BLOCK
    assert _stop(project, cwd=unrelated).returncode == 0


def test_missing_check_script_blocks(tmp_path: Path) -> None:
    assert _stop(tmp_path).returncode == BLOCK


@pytest.mark.parametrize("remote", ["", "false"])
def test_local_sessions_skip_the_checks(project: Path, remote: str) -> None:
    _break(project)
    assert _stop(project, remote=remote).returncode == 0


def test_settings_run_the_hook_and_protect_it() -> None:
    settings = json.loads((REPO_ROOT / ".claude" / "settings.json").read_text())
    (hook,) = settings["hooks"]["Stop"][0]["hooks"]
    assert hook["args"] == ["${CLAUDE_PROJECT_DIR}/.claude/hooks/on-stop.sh"]
    deny = settings["permissions"]["deny"]
    assert {"Edit(/.claude/hooks/**)", "Edit(/scripts/check.py)"} <= set(deny)
