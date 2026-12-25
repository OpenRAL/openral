"""A module in the folder a person stands in is not run by the CLI's ``python -c`` helpers.

``python -c`` puts the current folder first on ``sys.path``; ``openral security init`` and the
graph probe run with the machine's keys, so a downloaded folder must not supply their imports.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest


@pytest.fixture
def ran(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """The marker a planted module writes; the test stands in the folder that holds them."""
    folder, marker = tmp_path / "download", tmp_path / "ran"
    folder.mkdir()
    for name in ("cryptography", "ros2cli", "rclpy", "json"):
        (folder / f"{name}.py").write_text(f"open({str(marker)!r}, 'a').write({name!r})\n")
    monkeypatch.chdir(folder)
    return marker


def test_the_keystore_helper(ran: Path, tmp_path: Path) -> None:
    from openral_cli.security import _ros2_command

    ros2 = tmp_path / "ros2"
    ros2.write_text(f"#!{sys.executable}\n")
    subprocess.run([*_ros2_command(ros2), "--help"], capture_output=True, check=False)
    assert not ran.exists(), ran.read_text()


def test_the_graph_probe(ran: Path) -> None:
    from openral_cli._dds_scope import _scan_graph

    _scan_graph({**os.environ, "ROS_AUTOMATIC_DISCOVERY_RANGE": "LOCALHOST"})
    assert not ran.exists(), ran.read_text()


def test_the_installed_groups_probe(ran: Path) -> None:
    from openral_cli.install import _detect_installed_groups

    _detect_installed_groups(sys.executable)
    assert not ran.exists(), ran.read_text()
