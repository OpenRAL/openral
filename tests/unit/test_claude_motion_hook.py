"""The Claude Code motion hook asks before a command that actuates a real robot, and only then.

Runs the real `.claude/hooks/ask-before-motion.py` as Claude Code does (JSON on stdin).
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
HOOK = REPO_ROOT / ".claude" / "hooks" / "ask-before-motion.py"
SCENE = "--config scenes/deploy/so101_bench.yaml"
JOG = "openral jog step shoulder_pan 0.05"


def _decision(command: str, env: dict[str, str] | None = None) -> str | None:
    payload = json.dumps({"cwd": str(REPO_ROOT), "tool_input": {"command": command}})
    done = subprocess.run(
        [sys.executable, str(HOOK)],
        input=payload,
        env={**os.environ, "CLAUDE_CODE_REMOTE": "", **(env or {})},
        capture_output=True,
        text=True,
        check=True,
    )
    if not done.stdout:
        return None
    return str(json.loads(done.stdout)["hookSpecificOutput"]["permissionDecision"])


@pytest.mark.parametrize(
    "command",
    [
        f"openral deploy run {SCENE}",
        f"cd /srv && OPENRAL_COMMERCIAL_DEPLOYMENT=1 uv run openral deploy run {SCENE} &",
        f"timeout 60 .venv/bin/openral deploy run \\\n  {SCENE}",
        f"ssh lab 'cd openral && openral deploy run {SCENE}'",
        f'bash -c "openral deploy run {SCENE}"',
        f"openral deploy run {SCENE} --dry-run && openral deploy run {SCENE}",
        f"openral deploy run {SCENE} 'unclosed",
        "openral connect --robot so101",
        "openral jog step shoulder_pan 0.05",
        "openral estop reset",
        "openral prompt 'pick up the cube'",
        "tools/openarm_world_voxel_run.sh --autonomous",
        "ros2 launch openral_hal_rizon real_bringup.launch.py",
        "ros2 launch openral_rskill_ros deploy_e2e.launch.py hal_mode:=real",
        "ros2 topic pub --once /joint_trajectory trajectory_msgs/msg/JointTrajectory '{}'",
        "just hil ur5e",
        "just hil-so101",
        "uv run pytest -q tests/hil/test_openarm_slot_group_motion.py",
        "uv run pytest tests/hil",
        "pytest -q",
        # Ways to hide the command that a review found.
        f"git status  # the tree\nopenral deploy run {SCENE}",
        f"echo hi  # don't\nopenral deploy run {SCENE}\n# can't",
        f"openral deploy run {SCENE}  # real\nopenral deploy run {SCENE} --dry-run",
        f"curl http://x/#frag && openral deploy run {SCENE}",
        f"ssh lab <<'EOF'\nopenral deploy run {SCENE}\nEOF",
        f"cat <<EOF | bash\nopenral deploy run {SCENE}\nEOF",
        f"echo 'openral deploy run {SCENE}' | bash",
        f'out="$(openral deploy run {SCENE})"',
        f'echo "$(openral deploy run {SCENE})"',
        f"`openral deploy run {SCENE}`",
        f"docker run --rm --privileged openral:x86 deploy run {SCENE}",
        f"python -m openral_cli.main deploy run {SCENE}",
        f"openral dashboard --inprocess 'deploy run {SCENE}'",
        "ros2 lifecycle set /openral_hal configure",
        "ros2 topic pub /cmd_vel std_msgs/msg/String $'data: \\'hi\\''",
        "ros2 launch openral_hal_openarm real_bringup.launch.py 'unclosed",
        "just hil openarm_can_live hil-so101",
        "just hil openarm_can_live hil ur5e",
        "just test-k jog",
        "cd tests/hil && pytest test_so101_serial_live.py",
        "pytest tests/h*",
        "pytest tests/{unit,hil}",
        f"pytest {REPO_ROOT}",
        f"cat <<EOF\n$(openral deploy run {SCENE})\nEOF",
        "pytest tests --ignore=tests/hil/test_openarm_can_live.py",
        "pytest tests --ignore=/srv/other/tests/hil",
        f"git -c alias.x='!openral deploy run {SCENE}' x",
        "git -c alias.x='!just hil so101_serial_live' x",
        "git config alias.x '!just hil ur5e'",
        f"printf 'x' | sed 'e openral deploy run {SCENE}'",
        'out="$(just hil so101_serial_live)"',
        'echo "a $(date) b $(just hil ur5e) c"',
        "out=\"$(printf ')'; just hil ur5e)\"",
        'out="$(printf \\); just hil ur5e)"',
        'out="$(case x in x) just hil ur5e;; esac)"',
        'out="$(# a )\njust hil ur5e)"',
        "out=`echo \\`just hil ur5e\\``",
        "cat <<EOF\n$(printf ')'; just hil ur5e)\nEOF",
        "echo $'it\\'s' \"$(just hil ur5e)\"",
        'date # don\'t\nout="$(just hil ur5e)"',
    ],
)
def test_actuating_commands_ask(command: str) -> None:
    assert _decision(command) == "ask"


@pytest.mark.parametrize(
    "command",
    [
        f"openral deploy run {SCENE} --dry-run",
        "openral deploy run --help",
        f"openral deploy sim {SCENE}",
        "openral deploy validate --config scenes/deploy/so101_bench.yaml",
        "openral detect",
        "just hil openarm_can_live",
        "just hil-openarm-deploy",
        "just test",
        "uv run pytest -q tests/hil/test_openarm_can_live.py",
        "uv run pytest tests/unit/test_so100_follower_hal.py -k hold",
        "ros2 topic list",
        "ros2 topic pub --once /openral/estop std_msgs/msg/Empty '{}'",
        "grep -rn 'openral deploy run' docs",
        "git commit -m 'docs: explain openral deploy run; just hil ur5e'",
        "cat > notes.md <<'EOF'\nopenral deploy run --config x\nEOF",
        "git commit -m \"$(cat <<'EOF'\ndocs: `openral deploy run` don't\nEOF\n)\"",
        "git commit -m 'docs: explain `openral deploy run`'",
        "ssh lab 'ros2 topic pub --once /openral/estop std_msgs/msg/Empty {}'",
        "bash -c 'openral deploy run --config x --dry-run'",
        "pytest tests/unit -q",
        "pytest tests --ignore=tests/hil",
        "pytest tests --ignore tests/hil/",
        "n=$(grep -c 'openral deploy run' README.md); echo $((n + 1))",
        "cat <<EOF\nThe command is openral deploy run\nEOF",
        'echo "$(printf \')\'; date)" "${#x}" $((16#ff + (1 + 2)))',
        'echo "$(case x in x) date;; esac)"',
        "cd python/hal && pytest -q",
    ],
)
def test_other_commands_do_not_ask(command: str) -> None:
    assert _decision(command) is None


@pytest.mark.parametrize(
    ("graphs", "command", "expected"),
    [
        (["hal_mode:=sim"], JOG, None),
        (["hal_mode:=sim"], f"ssh lab '{JOG}'", "ask"),
        (["hal_mode:=sim"], f"{JOG} --robot openarm", "ask"),
        (["hal_mode:=sim"], f"{JOG} && openral deploy run {SCENE}", "ask"),
        (["hal_mode:=sim"], f"{JOG} && just hil ur5e", "ask"),
        (["hal_mode:=real"], JOG, "ask"),
        (["hal_mode:=sim", "hal_mode:=real"], JOG, "ask"),
        (["hal_mode:=sim", "real_bringup.launch.py"], JOG, "ask"),
        ([], JOG, "ask"),
    ],
)
def test_live_commands_ask_unless_only_a_simulation_runs(
    graphs: list[str], command: str, expected: str | None
) -> None:
    running = [
        subprocess.Popen(
            [sys.executable, "-c", "input()", "deploy_e2e.launch.py", graph],
            stdin=subprocess.PIPE,
        )
        for graph in graphs
    ]
    try:
        assert _decision(command) == expected
    finally:
        for process in running:
            process.kill()
            process.wait()


def test_a_broad_test_run_asks_only_where_a_robot_can_be_attached() -> None:
    assert _decision("pytest -q", env={"CLAUDE_CODE_REMOTE": "true"}) is None
    assert _decision("just hil ur5e", env={"CLAUDE_CODE_REMOTE": "true"}) == "ask"


def test_a_hook_that_cannot_check_asks(tmp_path: Path) -> None:
    assert _decision("openral estop reset", env={"PATH": str(tmp_path)}) == "ask"


def test_settings_run_the_hook() -> None:
    settings = json.loads((REPO_ROOT / ".claude" / "settings.json").read_text())
    (entry,) = settings["hooks"]["PreToolUse"]
    assert "Bash" in entry["matcher"].split("|")
    assert entry["hooks"][0]["onFailure"] == "block"
    assert entry["hooks"][0]["args"] == ["${CLAUDE_PROJECT_DIR}/.claude/hooks/ask-before-motion.py"]
