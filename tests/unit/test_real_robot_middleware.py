"""What a real deploy says about its ROS middleware before it starts."""

from __future__ import annotations

from pathlib import Path

import pytest
from openral_cli import deploy_sim
from openral_cli.deploy_sim import _warn_about_middleware

_ROBOTS = Path(__file__).resolve().parents[2] / "robots"
_ARM_WITH_CAMERAS = _ROBOTS / "openarm" / "robot.yaml"
_ARM_WITHOUT = _ROBOTS / "ur5e" / "robot.yaml"
_CYCLONE = {"RMW_IMPLEMENTATION": "rmw_cyclonedds_cpp"}
_UBUNTU, _ENOUGH = 212_992, 4_194_304


@pytest.mark.parametrize(
    "env", [{}, {"RMW_IMPLEMENTATION": ""}, {"RMW_IMPLEMENTATION": "rmw_fastrtps_cpp"}]
)
def test_fast_dds_names_the_dangers_and_the_way_out(
    env: dict[str, str], capsys: pytest.CaptureFixture[str]
) -> None:
    _warn_about_middleware(env, _ARM_WITH_CAMERAS, rmem_max=_UBUNTU)
    out = capsys.readouterr().out
    assert "e-stop" in out
    assert "export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp" in out
    assert "EVERY terminal" in out
    assert "sudo sysctl -w net.core.rmem_max=4194304" in out


@pytest.mark.parametrize(
    ("robot", "rmem_max"), [(_ARM_WITH_CAMERAS, _ENOUGH), (_ARM_WITHOUT, _UBUNTU)]
)
def test_the_buffer_is_named_only_where_it_matters(
    robot: Path, rmem_max: int, capsys: pytest.CaptureFixture[str]
) -> None:
    _warn_about_middleware({}, robot, rmem_max=rmem_max)
    assert "rmem_max" not in capsys.readouterr().out
    _warn_about_middleware(_CYCLONE, robot, rmem_max=rmem_max)
    assert capsys.readouterr().out == ""


def test_cyclone_with_cameras_and_a_small_buffer(capsys: pytest.CaptureFixture[str]) -> None:
    _warn_about_middleware(_CYCLONE, _ARM_WITH_CAMERAS, rmem_max=_UBUNTU)
    out = capsys.readouterr().out
    assert "net.core.rmem_max is 212992" in out
    assert "Fast DDS" not in out


def test_zenoh_is_left_alone(capsys: pytest.CaptureFixture[str]) -> None:
    env = {"RMW_IMPLEMENTATION": "rmw_zenoh_cpp"}
    _warn_about_middleware(env, _ARM_WITH_CAMERAS, rmem_max=_UBUNTU)
    assert capsys.readouterr().out == ""


def test_a_real_deploy_says_it_and_a_sim_does_not(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path))
    monkeypatch.setenv("RMW_IMPLEMENTATION", "rmw_fastrtps_cpp")
    monkeypatch.setattr(deploy_sim, "_run_launch", lambda *_args, **_kwargs: 0)
    said = {}
    for mode in ("real", "sim"):
        invocation = deploy_sim.resolve_launch_invocation(
            config=None,
            robot_override="so100_follower",
            dashboard_port=4318,
            reset_to_pose_service=None,
            hal_mode=mode,
            hal_param_overrides={"port": "/dev/ttyUSB0"} if mode == "real" else None,
        )
        capsys.readouterr()
        assert deploy_sim.run_launch_invocation(invocation, run_preflight=False) == 0
        said[mode] = "runs on Fast DDS" in capsys.readouterr().out
    assert said == {"real": True, "sim": False}


def test_the_page_it_names_exists() -> None:
    assert (_ROBOTS.parent / "docs" / "reference" / "real-robot-middleware.md").is_file()
