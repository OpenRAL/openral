"""The Claude Code Stop hook blocks a cloud session while `scripts/check.py` fails.

Runs the real `.claude/hooks/on-stop.sh` as Claude Code does (JSON on stdin,
`CLAUDE_PROJECT_DIR` set) against a throwaway project whose check passes or fails.
"""

from __future__ import annotations

import json
import os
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
        "TMPDIR": str(tmp or project),
    }
    payload = json.dumps({"session_id": "a1b2-c3", "cwd": str(cwd or project)})
    return subprocess.run(
        ["bash", str(HOOK)], input=payload, env=env, capture_output=True, text=True, check=False
    )


def _project(tmp_path: Path, exit_code: int) -> Path:
    (tmp_path / "scripts").mkdir(exist_ok=True)
    (tmp_path / "scripts" / "check.py").write_text(
        f"import sys\nprint('ruff check failed')\nsys.exit({exit_code})\n"
    )
    return tmp_path


def test_passing_check_lets_claude_stop(tmp_path: Path) -> None:
    assert _stop(_project(tmp_path, 0)).returncode == 0


def test_failing_check_sends_claude_back_with_the_output(tmp_path: Path) -> None:
    done = _stop(_project(tmp_path, 1))
    assert done.returncode == BLOCK
    assert "ruff check failed" in done.stderr
    assert done.stdout.strip()  # empty stdout can read as a missing hook script


def test_third_failure_in_a_row_gives_up_loudly(tmp_path: Path) -> None:
    project = _project(tmp_path, 1)
    assert [_stop(project).returncode for _ in range(2)] == [BLOCK, BLOCK]
    done = _stop(project)
    assert done.returncode == 0
    assert "Do not merge" in json.loads(done.stdout)["systemMessage"]


def test_a_pass_resets_the_count(tmp_path: Path) -> None:
    for exit_code, expected in [(1, BLOCK), (1, BLOCK), (0, 0), (1, BLOCK)]:
        assert _stop(_project(tmp_path, exit_code)).returncode == expected


def test_an_unwritable_temp_folder_gives_up_instead_of_looping(tmp_path: Path) -> None:
    done = _stop(_project(tmp_path, 1), tmp=tmp_path / "missing")
    assert done.returncode == 0
    assert "Do not merge" in json.loads(done.stdout)["systemMessage"]


def test_the_worktree_claude_works_in_is_the_one_checked(tmp_path: Path) -> None:
    main, other = tmp_path / "main", tmp_path / "other"
    main.mkdir()
    _project(main, 0)
    git = ["git", "-C", str(main), "-c", "user.name=t", "-c", "user.email=t@example.com"]
    for args in (["init", "-q"], ["add", "."], ["commit", "-qm", "x"]):
        subprocess.run([*git, *args], check=True)
    subprocess.run([*git, "worktree", "add", "-q", str(other)], check=True)
    _project(other, 1)
    assert _stop(main, cwd=other).returncode == BLOCK
    (other / "scripts" / "check.py").unlink()
    assert _stop(main, cwd=other).returncode == BLOCK
    unrelated = tmp_path / "unrelated"
    unrelated.mkdir()
    subprocess.run(["git", "init", "-q", str(_project(unrelated, 1))], check=True)
    assert _stop(main, cwd=unrelated).returncode == 0


def test_missing_check_script_blocks(tmp_path: Path) -> None:
    assert _stop(tmp_path).returncode == BLOCK


@pytest.mark.parametrize("remote", ["", "false"])
def test_local_sessions_skip_the_checks(tmp_path: Path, remote: str) -> None:
    assert _stop(_project(tmp_path, 1), remote=remote).returncode == 0


def test_settings_run_the_hook_and_protect_it() -> None:
    settings = json.loads((REPO_ROOT / ".claude" / "settings.json").read_text())
    (hook,) = settings["hooks"]["Stop"][0]["hooks"]
    assert hook["args"] == ["${CLAUDE_PROJECT_DIR}/.claude/hooks/on-stop.sh"]
    deny = settings["permissions"]["deny"]
    assert {"Edit(/.claude/hooks/**)", "Edit(/scripts/check.py)"} <= set(deny)
