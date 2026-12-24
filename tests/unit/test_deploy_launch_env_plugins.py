"""``openral.launch_env``: an installed package tells a deploy's graph something at its start.

Real ``EntryPoint`` objects over real modules; only the metadata lookup is replaced.
"""

from __future__ import annotations

import importlib.metadata
from collections.abc import Callable
from importlib.metadata import EntryPoint
from pathlib import Path

import pytest
from openral_cli import deploy_sim
from openral_core.exceptions import ROSSafetyViolation


@pytest.fixture
def plugins(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Callable[..., dict[str, str]]:
    """The environment of a deploy with these plugins: ``name=<the body of its function>``."""

    def env(hal_mode: str = "sim", **bodies: str) -> dict[str, str]:
        module = f"launch_env_{tmp_path.name}"
        (tmp_path / f"{module}.py").write_text(
            "".join(f"def {name}():\n    {body}\n" for name, body in bodies.items() if body)
        )
        monkeypatch.syspath_prepend(str(tmp_path))
        monkeypatch.setenv("ROS_DOMAIN_ID", "93")
        eps = [EntryPoint(n, f"{module}:{n}", "openral.launch_env") for n in bodies]
        real = importlib.metadata.entry_points
        monkeypatch.setattr(
            importlib.metadata,
            "entry_points",
            lambda **kw: eps if kw.get("group") == "openral.launch_env" else real(**kw),
        )
        return deploy_sim._prepare_launch_env(hal_mode=hal_mode, robot_id="openarm")

    return env


def test_a_launch_env_plugin_reaches_the_graph_and_is_named(
    plugins: Callable[..., dict[str, str]], capsys: pytest.CaptureFixture[str]
) -> None:
    assert plugins(good="return {'OPENRAL_PRO_RUN': '1'}")["OPENRAL_PRO_RUN"] == "1"
    assert "good sets: OPENRAL_PRO_RUN" in capsys.readouterr().out


def test_a_broken_plugin_stops_nothing(
    plugins: Callable[..., dict[str, str]], capsys: pytest.CaptureFixture[str]
) -> None:
    env = plugins(
        refused="raise ImportError('no licence')",
        absent="",
        number="return {'OPENRAL_PRO_N': 5}",
        nothing="return None",
        ends="raise SystemExit(3)",
        markup="raise OSError('cannot read [/etc/openral/licence.json]')",
        good="return {'OPENRAL_PRO_RUN': '1'}",
    )
    assert env["OPENRAL_PRO_RUN"] == "1" and "OPENRAL_PRO_N" not in env
    out = " ".join(capsys.readouterr().out.split())
    assert "refused: no licence" in out and "cannot read [/etc/openral/licence.json]" in out
    assert all(f"{name}: " in out for name in ("absent", "number", "nothing", "ends"))


@pytest.mark.parametrize("hal_mode", ["sim", "real"])
@pytest.mark.parametrize(
    "name",
    [
        "ROS_DOMAIN_ID",
        "ROS_AUTOMATIC_DISCOVERY_RANGE",
        "ROS_STATIC_PEERS",
        "ROS_SECURITY_ENABLE",
        "RMW_IMPLEMENTATION",
        "CYCLONEDDS_URI",
        "FASTRTPS_DEFAULT_PROFILES_FILE",
        "LD_PRELOAD",
        "PYTHONPATH",
        "PATH",
        "OPENRAL_ALLOW_NETWORK_ROS",
        "OPENRAL_ALLOW_UNVERIFIED_GRAPH",
        "OPENRAL_DEPLOY_OWNER",
        "OPENRAL_PRO_X=1\\0ROS_DOMAIN_ID",
    ],
)
def test_a_plugin_cannot_change_what_the_launcher_decided(
    plugins: Callable[..., dict[str, str]],
    capsys: pytest.CaptureFixture[str],
    hal_mode: str,
    name: str,
) -> None:
    """It was merged after the network was confined: a simulation joined the LAN (#227)."""
    without = plugins(hal_mode)
    given = plugins(hal_mode, wide=f"return {{'{name}': 'SUBNET', 'OPENRAL_PRO_RUN': '1'}}")
    assert given == without  # nothing of it, the harmless name included
    assert "wide: refused" in capsys.readouterr().out


def test_a_plugin_can_stop_a_start_for_safety(plugins: Callable[..., dict[str, str]]) -> None:
    raises = "from openral_core.exceptions import ROSSafetyViolation as E; raise E('unsafe')"
    with pytest.raises(ROSSafetyViolation, match="unsafe"):
        plugins(guard=raises)
