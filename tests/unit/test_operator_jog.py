"""#847 operator jog: the deploy switch, the launch's kernel params, and the reasoner's hints.

The kernel rule itself is pinned in
``cpp/openral_safety_kernel/test/test_lifecycle_kernel.cpp`` (the ``*Jog*`` tests); the
dashboard actions in ``python/observability/tests/test_dashboard_actions.py``.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any

import pytest
from openral_core import DeployRuntime, RobotDescription
from openral_core.exceptions import ROSConfigError

_REPO = Path(__file__).resolve().parents[2]
_LAUNCH = _REPO / "packages/openral_rskill_ros/launch/deploy_e2e.launch.py"


@pytest.fixture(scope="module")
def launch_module() -> Any:
    """The real launch file, loaded by path — it is not an importable package."""
    for dep in ("launch", "launch_ros", "lifecycle_msgs", "openral_foxglove_bringup"):
        pytest.importorskip(dep, reason=f"{dep} is a module-level import of the launch file")
    spec = importlib.util.spec_from_file_location("deploy_e2e_launch_jog", _LAUNCH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["deploy_e2e_launch_jog"] = module
    spec.loader.exec_module(module)
    return module


def test_the_jog_is_off_unless_the_scene_turns_it_on() -> None:
    assert DeployRuntime().operator_jog_enabled is False
    assert DeployRuntime(operator_jog_enabled=True).operator_jog_enabled is True


def test_the_launch_takes_the_jog_row_period_from_the_manifest(launch_module: Any) -> None:
    robot = RobotDescription.from_yaml(str(_REPO / "robots/openarm/robot.yaml"))
    derive = launch_module._operator_jog_kernel_params
    assert derive(False, robot) == {"jog_enabled": False}
    params = derive(True, robot)
    assert params["jog_enabled"] is True
    assert robot.control_rate_hz is not None
    assert params["jog_control_period_s"] == pytest.approx(1.0 / robot.control_rate_hz)
    grippers = [j.name for j in robot.joints if j.role == "gripper"]
    assert grippers, "the OpenArm manifest names its grippers"
    assert params["jog_hold_command_joints"] == grippers


def test_the_launch_omits_an_empty_gripper_hold_list(launch_module: Any) -> None:
    """launch_ros refuses an empty list param: a robot without grippers passes none."""
    robot = RobotDescription.from_yaml(str(_REPO / "robots/openarm/robot.yaml"))
    gripperless = robot.model_copy(
        update={
            "joints": [
                j.model_copy(update={"role": None}) if j.role == "gripper" else j
                for j in robot.joints
            ]
        }
    )
    params = launch_module._operator_jog_kernel_params(True, gripperless)
    assert params["jog_enabled"] is True
    assert "jog_hold_command_joints" not in params


def test_the_launch_refuses_a_jog_on_a_mobile_robot(launch_module: Any) -> None:
    robot = RobotDescription.from_yaml(str(_REPO / "robots/openamrobot_v2/robot.yaml"))
    assert robot.base_joints
    with pytest.raises(ROSConfigError, match="base_joints"):
        launch_module._operator_jog_kernel_params(True, robot)


def test_the_launch_refuses_a_jog_without_a_control_rate(launch_module: Any) -> None:
    robot = RobotDescription.from_yaml(str(_REPO / "robots/openarm/robot.yaml"))
    rateless = robot.model_copy(update={"action_spec": None})
    with pytest.raises(ROSConfigError, match="control_freq_hz"):
        launch_module._operator_jog_kernel_params(True, rateless)


def test_the_reasoner_waits_for_an_operator_who_is_jogging() -> None:
    from openral_reasoner.context import _CONTROLLER_STATE_REFLECTIONS

    for state in ("drop_jog_active", "drop_jog_refused"):
        assert "wait for the operator" in _CONTROLLER_STATE_REFLECTIONS[state]
    assert "reset" in _CONTROLLER_STATE_REFLECTIONS["drop_jog_idle"]
