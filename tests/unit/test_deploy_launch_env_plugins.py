"""``openral.launch_env``: an installed package tells a deploy's graph something at its start.

Real ``EntryPoint`` objects over real modules; only the metadata lookup is replaced.
"""

from __future__ import annotations

import importlib.metadata
from importlib.metadata import EntryPoint
from pathlib import Path

import pytest
from openral_cli import deploy_sim


def test_a_launch_env_plugin_reaches_the_graph_and_a_broken_one_stops_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    module = f"launch_env_{tmp_path.name}"
    (tmp_path / f"{module}.py").write_text(
        "def good():\n    return {'OPENRAL_X_RUN': '1'}\n"
        "def refused():\n    raise ImportError('no licence')\n"
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setenv("ROS_DOMAIN_ID", "93")
    eps = [
        EntryPoint(name, f"{module}:{name}", "openral.launch_env")
        for name in ("refused", "good", "absent")
    ]
    real = importlib.metadata.entry_points
    monkeypatch.setattr(
        importlib.metadata,
        "entry_points",
        lambda **kw: eps if kw.get("group") == "openral.launch_env" else real(**kw),
    )
    env = deploy_sim._prepare_launch_env(hal_mode="sim", robot_id="openarm")
    assert env["OPENRAL_X_RUN"] == "1"
    out = capsys.readouterr().out
    assert "refused: no licence" in out and "absent:" in out
