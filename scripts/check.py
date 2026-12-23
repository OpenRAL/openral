#!/usr/bin/env python3
"""Fast pre-PR checks: `python3 scripts/check.py`, from any clone with `uv` on PATH.

Runs the `quality` CI checks that need no workspace sync, in parallel, and prints what it
left for CI. With a synced `.venv` it also runs the unit tests the diff selects, for at
most `TEST_TIMEOUT_S`. Exits 1 when any check fails and 0 when the tree has no change
against `origin/master`. The Claude Code Stop hook (`.claude/hooks/on-stop.sh`) calls it.
"""

from __future__ import annotations

import json
import os
import re
import signal
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from fnmatch import fnmatch
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BASE = "origin/master"
TEST_TIMEOUT_S = 90
CHECK_TIMEOUT_S = 240
TAIL_LINES = 40
PYTEST_NO_TESTS = 5
TIMED_OUT = 124
STOP_GRACE_S = 10
# Never run here: they can move an attached robot (hil) or need ROS or a simulator.
NOT_UNIT = ("tests/hil", "tests/integration", "tests/sim")
SIM_GLOB = "python/*/tests/test_sim_*"
ISOLATED = ["uv", "run", "--quiet", "--isolated", "--no-project", "--python", "3.12"]
# The tools below import these packages, so they are installed from this checkout.
LOCAL = ["--with-editable", "python/core", "--with-editable", "python/observability"]
TOOL = [*ISOLATED, *LOCAL, "python"]


def _git(*args: str) -> list[str] | None:
    """Return the output lines of a git command, or None when it fails."""
    done = subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=False)
    return done.stdout.splitlines() if done.returncode == 0 else None


def changed_files() -> list[str] | None:
    """Return the paths that differ from the merge base, or None when it is unknown."""
    base = _git("merge-base", BASE, "HEAD")
    if not base:
        return None
    tracked = _git("diff", "--name-only", base[0])
    untracked = _git("ls-files", "--others", "--exclude-standard")
    if tracked is None or untracked is None:
        return None
    return sorted({*tracked, *untracked})


def _stop_group(process: subprocess.Popen[str]) -> None:
    """Stop a command and its children: `uv run` does not pass a kill on to them."""
    for sig in (signal.SIGTERM, signal.SIGKILL):
        try:
            os.killpg(process.pid, sig)
            process.communicate(timeout=STOP_GRACE_S)
        except subprocess.TimeoutExpired:
            continue
        except ProcessLookupError:
            return


def run(name: str, cmd: list[str], timeout_s: int = CHECK_TIMEOUT_S) -> tuple[str, int, str]:
    """Run one check and return its name, exit code and combined output."""
    try:
        process = subprocess.Popen(
            cmd,
            cwd=ROOT,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            start_new_session=True,
        )
    except OSError as exc:
        return name, 127, str(exc)
    try:
        out, _ = process.communicate(timeout=timeout_s)
    except subprocess.TimeoutExpired:
        _stop_group(process)
        return name, TIMED_OUT, f"timed out after {timeout_s} s"
    return name, process.returncode, out


def static_checks() -> list[tuple[str, list[str]]]:
    """Return the checks that need no workspace sync."""
    lock = (ROOT / "uv.lock").read_text()
    locked = re.search(r'^name = "ruff"\nversion = "([^"]+)"', lock, re.MULTILINE)
    ruff = locked[1] if locked else "latest"
    return [
        ("uv lock", ["uv", "lock", "--check"]),
        ("ruff check", ["uvx", f"ruff@{ruff}", "check", "."]),
        ("ruff format", ["uvx", f"ruff@{ruff}", "format", "--check", "."]),
        ("methods index", [*TOOL, "tools/refresh_methods_linenos.py", "--check", "--coverage"]),
        ("nav2 visual", [*TOOL, "tools/gen_nav2_visual.py", "--check"]),
        ("ROS topic graph", [*TOOL, "tools/gen_ros_topic_graph.py", "--check"]),
        ("no Pro imports", [*TOOL, "tools/check_no_pro_imports.py"]),
        ("schema drift", [*TOOL, "tools/schema_export.py", "--check"]),
        ("rSkill SKILL.md drift", [*TOOL, "tools/generate_rskill_skillmd.py", "--check"]),
    ]


def unit_test_command(plan: dict[str, str]) -> tuple[list[str] | None, str | None]:
    """Turn a `tools/select_tests.py` plan into (pytest command, what CI still has to run)."""
    if plan["full_run"] == "true":
        return None, "the full unit suite (the diff touches a file every test depends on)"
    isolated = plan["isolated_targets"].split()
    selected = plan["targets"].split()
    targets = [
        t
        for t in selected
        if t.rstrip("/") != "tests" and not t.startswith(NOT_UNIT) and not fnmatch(t, SIM_GLOB)
    ]
    left = [f"isolated tests: {' '.join(isolated)}"] if isolated else []
    if len(targets) < len(selected):
        left.append(f"{len(selected) - len(targets)} selected HIL, integration and sim tests")
    if any(t.startswith("python/") for t in targets):
        left.append(SIM_GLOB)
    later = "; ".join(left) or None
    if not targets:
        return None, later
    ignored = [*(f"--ignore={t}" for t in isolated), f"--ignore-glob={SIM_GLOB}"]
    plugins = ["-p", "no:launch_testing", "-p", "no:launch_ros"]
    return ["uv", "run", "--no-sync", "pytest", *targets, *ignored, "-q", *plugins], later


def run_selected_tests(files: list[str]) -> tuple[str | None, str | None]:
    """Run the unit tests `files` select; return (failure output, what CI still has to run)."""
    if not (ROOT / ".venv").is_dir():
        return None, "unit tests (no .venv; run `just sync`)"
    selector = [*TOOL, "tools/select_tests.py", "--github-output", "--files", *files]
    _, code, out = run("select tests", selector)
    if code != 0:
        return out, None
    pytest, later = unit_test_command(json.loads(out))
    if pytest is None:
        return None, later
    _, code, out = run("unit tests", pytest, TEST_TIMEOUT_S)
    if code == TIMED_OUT:
        return None, f"the selected unit tests (over {TEST_TIMEOUT_S} s here)"
    return (None if code in (0, PYTEST_NO_TESTS) else out), later


def main() -> int:
    """Run every check, print a summary and return the exit code."""
    files = changed_files()
    if files == []:
        print(f"No changes against {BASE}; nothing to check.")
        return 0
    left = ["mypy --strict", "mkdocs build --strict", "openral check", "colcon build + ctest"]
    failed: list[str] = []
    with ThreadPoolExecutor() as pool:
        for name, code, out in pool.map(lambda c: run(*c), static_checks()):
            if code != 0:
                failed.append(name)
                print(f"--- {name} failed ({code}) ---")
                print("\n".join(out.splitlines()[-TAIL_LINES:]))
    if files is None:
        left.append(f"unit tests (no merge base with {BASE}; fetch it)")
    else:
        failure, later = run_selected_tests(files)
        if failure is not None:
            failed.append("unit tests")
            print("--- unit tests failed ---")
            print("\n".join(failure.splitlines()[-TAIL_LINES:]))
        if later:
            left.append(later)
    print(f"Left for CI: {'; '.join(left)}")
    print(f"FAILED: {', '.join(failed)}" if failed else "All fast checks passed.")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
