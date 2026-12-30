"""A module in the folder a person stands in is not run by the CLI's ``python -c`` helpers.

``python -c`` puts the current folder first on ``sys.path``; ``openral security init`` and the
graph probe run with the machine's keys, so a downloaded folder must not supply their imports.
An empty element of ``PYTHONPATH`` (``$PYTHONPATH:/opt/foo`` with nothing in it) names it too.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest


@pytest.fixture(params=[False, True], ids=["plain", "empty-pythonpath-element"])
def ran(request: pytest.FixtureRequest, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """The marker a planted module writes; the test stands in the folder that holds them."""
    folder, marker = tmp_path / "download", tmp_path / "ran"
    folder.mkdir()
    for name in ("cryptography", "ros2cli", "rclpy", "json"):
        (folder / f"{name}.py").write_text(f"open({str(marker)!r}, 'a').write({name!r})\n")
    monkeypatch.chdir(folder)
    if request.param:
        monkeypatch.setenv("PYTHONPATH", os.pathsep + os.environ.get("PYTHONPATH", "/opt/foo"))
    return marker


def test_the_keystore_helper(ran: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from openral_cli.security import generate_keystore
    from openral_core.exceptions import ROSConfigError

    ros2 = tmp_path / "ros2"
    ros2.write_text(f"#!{sys.executable}\n")
    ros2.chmod(0o755)
    monkeypatch.setenv("PATH", str(tmp_path), prepend=os.pathsep)
    with pytest.raises(ROSConfigError):  # this interpreter has no ros2cli, or it refuses the policy
        generate_keystore("not a policy", tmp_path / "keystore", domain="77")
    assert not ran.exists(), ran.read_text()


def test_the_graph_probe(ran: Path) -> None:
    from openral_cli._dds_scope import _scan_graph

    _scan_graph({**os.environ, "ROS_AUTOMATIC_DISCOVERY_RANGE": "LOCALHOST"})
    assert not ran.exists(), ran.read_text()


def test_the_installed_groups_probe(ran: Path) -> None:
    from openral_cli.install import _detect_installed_groups

    _detect_installed_groups(sys.executable)
    assert not ran.exists(), ran.read_text()
