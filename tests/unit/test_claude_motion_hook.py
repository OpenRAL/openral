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


def _decision(command: str, env: dict[str, str] | None = None) -> str | None:
    payload = json.dumps({"tool_name": "Bash", "tool_input": {"command": command}})
    done = subprocess.run(
        [sys.executable, str(HOOK)],
        input=payload,
        env={**os.environ, **(env or {})},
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
    ],
)
def test_other_commands_do_not_ask(command: str) -> None:
    assert _decision(command) is None


@pytest.mark.parametrize(
    ("graphs", "expected"),
    [(["sim"], None), (["real"], "ask"), (["sim", "real"], "ask"), ([], "ask")],
)
def test_live_commands_ask_unless_only_a_simulation_runs(
    graphs: list[str], expected: str | None
) -> None:
    running = [
        subprocess.Popen(
            [sys.executable, "-c", "input()", "deploy_e2e.launch.py", f"hal_mode:={mode}"],
            stdin=subprocess.PIPE,
        )
        for mode in graphs
    ]
    try:
        assert _decision("openral jog step shoulder_pan 0.05") == expected
    finally:
        for process in running:
            process.kill()
            process.wait()


def test_a_hook_that_cannot_check_asks(tmp_path: Path) -> None:
    assert _decision("openral estop reset", env={"PATH": str(tmp_path)}) == "ask"


def test_settings_run_the_hook() -> None:
    settings = json.loads((REPO_ROOT / ".claude" / "settings.json").read_text())
    (entry,) = settings["hooks"]["PreToolUse"]
    assert "Bash" in entry["matcher"].split("|")
    assert entry["hooks"][0]["args"] == ["${CLAUDE_PROJECT_DIR}/.claude/hooks/ask-before-motion.py"]
