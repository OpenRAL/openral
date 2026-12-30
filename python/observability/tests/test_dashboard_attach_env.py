"""The dashboard that a simulation starts beside itself stays off a real robot's secured graph."""

from __future__ import annotations

import os
from pathlib import Path

import pytest
from openral_observability.dashboard.attach import spawn_dashboard


@pytest.mark.parametrize(
    ("exported", "given"), [(None, "false"), ("", "false"), ("true", "true"), ("false", "false")]
)
def test_the_attached_dashboard_looks_for_no_robots_keys(
    exported: str | None, given: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Unset, ``openral dashboard`` takes the keys of a secured robot on its domain."""
    program = tmp_path / "openral"  # stands in for the child process, which only says its value
    program.write_text(f'#!/bin/sh\necho "$ROS_SECURITY_ENABLE" > {tmp_path}/given\n')
    program.chmod(0o755)
    monkeypatch.setenv("PATH", f"{tmp_path}{os.pathsep}{os.environ['PATH']}")
    if exported is None:
        monkeypatch.delenv("ROS_SECURITY_ENABLE", raising=False)
    else:
        monkeypatch.setenv("ROS_SECURITY_ENABLE", exported)
    with spawn_dashboard(port=1, ready_timeout_s=5.0) as url:
        assert url is None
    assert (tmp_path / "given").read_text().strip() == given
