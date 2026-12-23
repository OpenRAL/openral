"""`scripts/check.py` leaves non-unit tests to CI and stops what it started on a timeout."""

from __future__ import annotations

import importlib.util
import json
import sys
import time
from pathlib import Path
from types import ModuleType

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def check() -> ModuleType:
    spec = importlib.util.spec_from_file_location("fast_checks", REPO_ROOT / "scripts/check.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_hil_and_isolated_tests_are_never_run(
    check: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Run the real selector on a HAL change; only the final pytest call is recorded."""
    (tmp_path / ".venv").mkdir()
    selector = [sys.executable, str(REPO_ROOT / "tools/select_tests.py"), "--github-output"]
    _, code, plan = check.run(
        "plan", [*selector, "--files", "python/hal/src/openral_hal/so100_follower.py"]
    )
    assert code == 0
    assert "tests/hil/test_so101_serial_live.py" in json.loads(plan)["targets"]
    commands: list[list[str]] = []

    def record(name: str, cmd: list[str], timeout_s: int = 0) -> tuple[str, int, str]:
        commands.append(cmd)
        return name, 0, plan if name == "select tests" else ""

    monkeypatch.setattr(check, "ROOT", tmp_path)
    monkeypatch.setattr(check, "run", record)
    failure, later = check.run_selected_tests(["python/hal/src/openral_hal/so100_follower.py"])
    pytest_command = commands[-1]
    assert failure is None
    assert "HIL" in later
    assert "tests/unit/test_so100_follower_hal.py" in pytest_command
    assert not [arg for arg in pytest_command if arg.startswith(check.NOT_UNIT)]
    for isolated in json.loads(plan)["isolated_targets"].split():
        assert f"--ignore={isolated}" in pytest_command


def test_a_timeout_stops_the_children_too(check: ModuleType, tmp_path: Path) -> None:
    beat = tmp_path / "beat"
    script = f"while true; do date +%s%N > {beat}; sleep 0.1; done"
    _, code, _ = check.run("slow", ["bash", "-c", f"bash -c '{script}'; true"], timeout_s=1)
    assert code == check.TIMED_OUT
    last = beat.read_text()
    time.sleep(0.5)
    assert beat.read_text() == last
