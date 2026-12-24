"""No command reaches a robot unless a person asked for the hardware tests (``--hil``)."""

from __future__ import annotations

import os
import re
import runpy
import subprocess
import sys
from pathlib import Path

import pytest

_REPO = Path(__file__).resolve().parents[2]
_HIL = sorted((_REPO / "tests/hil").glob("test_*.py"))
# Every opt-in a lab shell may have left exported, and a robot that answers: this host.
_LAB_SHELL = {
    "ALOHA_REQUIRE_HW": "1",
    "FRANKA_REQUIRE_HW": "1",
    "GALAXEA_A1_DEPLOY_HIL": "1",
    "GALAXEA_A1_HIL": "1",
    "OPENARM_DEPLOY_HIL": "1",
    "SAWYER_REQUIRE_HW": "1",
    "UR10E_HOST": "127.0.0.1",
    "UR5E_HOST": "127.0.0.1",
}
# The test modules probe the robot when they are imported (a TCP connect, a servo ping).
_RUN = """
import sys, pytest
rc = pytest.main(sys.argv[1:])
print("imported:", [m for m in sys.modules if "tests.hil._" in m or "hil.test_" in m])
sys.exit(rc)
"""


def _pytest(*args: str) -> str:
    run = subprocess.run(
        [sys.executable, "-c", _RUN, "-q", "-rs", "-p", "no:cacheprovider", *args],
        cwd=_REPO,
        env={**os.environ, **_LAB_SHELL},
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    return run.stdout + run.stderr


@pytest.mark.parametrize("target", ["tests/hil", "tests/hil/test_franka_panda.py"])
def test_every_hardware_test_is_skipped_and_never_imported(target: str) -> None:
    output = _pytest(target)
    expected = _HIL if target == "tests/hil" else [_REPO / target]
    assert f"\n{len(expected)} skipped in " in output, output
    assert "pass --hil" in output
    assert "imported: []" in output


def test_the_modules_the_motion_hook_lets_an_agent_run_exist_and_need_the_option_too() -> None:
    """The hook lets `just hil <name>` through for these: a rename must not go stale."""
    hook = runpy.run_path(str(_REPO / ".claude/hooks/ask-before-motion.py"))
    found = {name: list(_REPO.glob(f"tests/*/test_{name}.py")) for name in hook["READ_ONLY_HIL"]}
    assert [name for name, paths in found.items() if len(paths) != 1] == []
    # One that turned out to need no robot has moved to another tier: its entry is harmless.
    listed = sorted(str(path) for (path,) in found.values() if path.parent.name == "hil")
    assert listed
    output = _pytest(*listed)
    assert f"\n{len(listed)} skipped in " in output, output
    assert "imported: []" in output


def test_doctest_collection_does_not_import_them() -> None:
    """`--doctest-modules` adds a second collector per file, helpers included."""
    output = _pytest("--doctest-modules", "tests/hil")
    assert f"\n{len(_HIL)} skipped in " in output, output
    assert "imported: []" in output


def test_a_keyword_run_over_all_tests_does_not_import_them() -> None:
    """`just test-k` collects every test root."""
    output = _pytest("tests/hil", "tests/unit/test_lane_report.py", "-k", "franka or lane")
    assert "imported: []" in output


def test_the_option_runs_them() -> None:
    """A read-only one, so this is safe on a lab host too."""
    output = _pytest("--hil", "tests/hil/test_detect_jetson_live.py")
    assert "pass --hil" not in output
    assert re.search(r"imported: \['[\w.]*test_detect_jetson_live'\]", output), output


def test_only_the_hil_recipes_ask_for_them() -> None:
    asking = {
        name
        for name, body in re.findall(
            r"^([\w-]+)[^\n:]*:[^\n]*\n((?:[ \t]+[^\n]*\n|\n)+)",
            (_REPO / "Justfile").read_text(encoding="utf-8"),
            re.MULTILINE,
        )
        if "--hil" in body
    }
    assert asking == {"hil", "hil-openarm-deploy"}
    # ci.md: no lab runner is registered, and a workflow must not reach one.
    for path in [*(_REPO / ".github").rglob("*.yml"), _REPO / "pyproject.toml"]:
        assert "--hil" not in path.read_text(encoding="utf-8"), path
