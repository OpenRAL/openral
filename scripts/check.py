#!/usr/bin/env python3
"""Fast pre-PR checks: `python3 scripts/check.py`, from any clone with `uv` on PATH.

Runs the `quality` CI checks that need no workspace sync, in parallel, and prints what it
left for CI. With a synced `.venv` it also runs the unit tests the diff selects, for at
most `TEST_TIMEOUT_S`. Exits 1 when any check fails and 0 when the tree has no change
against `origin/master`. The Claude Code Stop hook (`.claude/hooks/on-stop.sh`) calls it.
"""

from __future__ import annotations

import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import tomllib

ROOT = Path(__file__).resolve().parent.parent
BASE = "origin/master"
TEST_TIMEOUT_S = 90
CHECK_TIMEOUT_S = 240
TAIL_LINES = 40
PYTEST_NO_TESTS = 5
TIMED_OUT = 124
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


def run(name: str, cmd: list[str], timeout_s: int = CHECK_TIMEOUT_S) -> tuple[str, int, str]:
    """Run one check and return its name, exit code and combined output."""
    try:
        done = subprocess.run(
            cmd,
            cwd=ROOT,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=timeout_s,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return name, TIMED_OUT, f"timed out after {timeout_s} s"
    except OSError as exc:
        return name, 127, str(exc)
    return name, done.returncode, done.stdout


def static_checks() -> list[tuple[str, list[str]]]:
    """Return the checks that need no workspace sync."""
    lock = tomllib.loads((ROOT / "uv.lock").read_text())
    ruff = next(p["version"] for p in lock["package"] if p["name"] == "ruff")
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


def run_selected_tests(files: list[str]) -> tuple[str | None, str | None]:
    """Run the unit tests `files` select; return (failure output, what CI still has to run)."""
    if not (ROOT / ".venv").is_dir():
        return None, "unit tests (no .venv; run `just sync`)"
    selector = [*TOOL, "tools/select_tests.py", "--github-output", "--files", *files]
    _, code, out = run("select tests", selector)
    if code != 0:
        return out, None
    plan = json.loads(out)
    if plan["full_run"] == "true":
        return None, "the full unit suite (the diff touches a file every test depends on)"
    later = f"isolated tests: {plan['isolated_targets']}" if plan["isolated_targets"] else None
    targets = plan["targets"].split()
    if not targets:
        return None, later
    flags = ["-q", "-p", "no:launch_testing", "-p", "no:launch_ros"]
    pytest = ["uv", "run", "--no-sync", "pytest", *targets, *flags]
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
