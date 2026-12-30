"""deploy sim forwards the scene YAML to manifest-driven arms in sim mode.

Uses ``scenes/deploy/libero_pnp.yaml`` — a DeployScene (env-only, no task)
that resolves to ``franka_panda`` via ``SCENES.fixed_robot("libero_spatial")``.
``openral deploy sim --config`` is strict on DeployScene, so the
fixture must be DeployScene-shaped.

Parents depth: tests/unit/test_*.py → parents[0]=tests/unit, parents[1]=tests,
parents[2]=repo root (matches every other test in this directory, e.g.
test_cli_deploy_sim.py line 38).
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from openral_cli.deploy_sim import (
    LaunchInvocation,
    _scene_hal_defaults,
    resolve_launch_invocation,
)
from openral_core import RobotDescription
from openral_core.exceptions import ROSConfigError

_REPO = Path(__file__).resolve().parents[2]
_SCENE = _REPO / "scenes/deploy/libero_pnp.yaml"


def test_sim_mode_injects_sim_env_yaml() -> None:
    """Manifest-driven HAL (franka_panda) gets sim_env_yaml in sim mode."""
    assert _SCENE.is_file(), f"missing fixture: {_SCENE}"
    inv = resolve_launch_invocation(
        config=_SCENE,
        robot_override="franka_panda",
        dashboard_port=4318,
        reset_to_pose_service=None,
        hal_mode="sim",
    )
    assert inv.hal_params["sim_env_yaml"] == str(_SCENE.resolve())


def test_real_mode_does_not_inject_scene() -> None:
    """Manifest-driven HAL (ur5e) does not get sim_env_yaml in real mode."""
    inv = resolve_launch_invocation(
        config=None,
        robot_override="ur5e",
        dashboard_port=4318,
        reset_to_pose_service=None,
        hal_mode="real",
    )
    assert "sim_env_yaml" not in inv.hal_params


def _g1_scene_on(robot: str, mode: str, hal: dict[str, object] | None = None) -> LaunchInvocation:
    """The G1 scene (``hal.defaults.walking_enabled``) deployed with ``--robot <robot>``."""
    return resolve_launch_invocation(
        config=_REPO / "scenes/deploy/g1_vln.yaml",
        robot_override=robot,
        dashboard_port=4318,
        reset_to_pose_service=None,
        hal_param_overrides=hal,
        hal_mode=mode,
    )


def test_sim_drops_the_scene_defaults_another_robot_does_not_take(
    capsys: pytest.CaptureFixture[str],
) -> None:
    inv = _g1_scene_on("h1", "sim", {"viewer_enabled": False})
    assert "walking_enabled" not in inv.hal_params
    assert json.loads(str(inv.hal_params["hal_transport_json"])) == {"viewer_enabled": False}
    said = " ".join(capsys.readouterr().out.split())
    assert "ignoring hal.defaults `walking_enabled` of the scene, written for 'g1'" in said


def test_the_scenes_own_robot_keeps_its_defaults(capsys: pytest.CaptureFixture[str]) -> None:
    assert _g1_scene_on("g1", "sim").hal_params["walking_enabled"] is True
    assert "ignoring hal.defaults" not in capsys.readouterr().out


def test_a_scene_default_that_only_a_part_of_hal_takes_is_kept() -> None:
    """``--hal parts=...`` names the driver, and one foreign key made the others foreign too."""
    composed = RobotDescription.from_yaml(str(_REPO / "robots/openamrobot_v2/robot.yaml"))
    hal: dict[str, object] = {
        "parts": [{"entry": "openral_hal.franka_panda_real:FrankaPandaRealHAL"}]
    }
    scene = {"fci_ip": "192.168.1.2", "walking_enabled": True}
    kept = _scene_hal_defaults(composed, scene, hal, hal_mode="sim", written_for="g1")
    assert kept == {"fci_ip": "192.168.1.2"}


@pytest.mark.parametrize("key", ["viewer_enabeld", "walking_enabled"])
def test_a_hal_key_stays_strict_on_another_robot(key: str) -> None:
    """``walking_enabled`` is in the scene too, but here the operator asked for it."""
    with pytest.raises(ROSConfigError, match=rf"--hal holds `{key}`"):
        _g1_scene_on("h1", "sim", {key: False})


def test_a_real_run_refuses_them_and_says_where_the_key_comes_from() -> None:
    with pytest.raises(ROSConfigError) as refused:
        _g1_scene_on("ur5e", "real")
    message = str(refused.value)
    assert "`walking_enabled` comes from the scene's hal.defaults" in message
    assert "written for robot 'g1', not 'ur5e'" in message
