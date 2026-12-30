"""ADR-0127 Decision 1: ``deploy run`` of a mobile base leaves navigation to its platform.

``deploy sim`` keeps OpenRAL's own SLAM + Nav2 + ``MobileBaseBridge``. ``deploy run`` of a
robot with ``base_joints`` (today only ``openamrobot_v2``) launches neither, and the HAL node
attaches no bridge: the platform owns ``/odom``, ``odom -> base`` and the final ``/cmd_vel``,
and OpenRAL sends ``navigate_to_pose`` goals to the platform's own server only when its twist
goes through the safety kernel, which no shipped manifest can do yet. There is no setting:
the deploy command decides, and a scene that asks for OpenRAL's SLAM or Nav2 on such a real
deploy is refused. Real manifests and scenes throughout; no ``ros2 launch`` is run.
"""

from __future__ import annotations

import importlib.util
import json
import shutil
from pathlib import Path
from typing import Any

import pytest
import yaml
from openral_cli.deploy_sim import LaunchInvocation, resolve_launch_invocation
from openral_core import RobotDescription
from openral_core.exceptions import ROSConfigError
from openral_hal.mobile_base_bridge import (
    base_motion_refusal,
    platform_nav_twist_topic,
    platform_owns_navigation,
)

_REPO = Path(__file__).resolve().parents[2]


def _robot(name: str) -> RobotDescription:
    return RobotDescription.from_yaml(str(_REPO / "robots" / name / "robot.yaml"))


@pytest.mark.parametrize(
    ("robot", "hal_mode", "owned"),
    [
        ("openamrobot_v2", "real", True),
        ("openamrobot_v2", "sim", False),
        ("panda_mobile", "sim", False),
        ("openarm", "real", False),  # no mobile base
    ],
)
def test_platform_owns_navigation_follows_the_deploy_command(
    robot: str, hal_mode: str, owned: bool
) -> None:
    assert platform_owns_navigation(_robot(robot), hal_mode=hal_mode) is owned


def _routed(robot: RobotDescription) -> RobotDescription:
    """The manifest of a platform that lets OpenRAL check its navigation twist."""
    raw = robot.model_dump(mode="json")
    (base,) = [p for p in raw["hal"]["parameters"]["defaults"]["parts"] if "Base" in p["entry"]]
    base["params"] |= {
        "nav_twist_topic": "/platform/nav_twist",
        "cmd_vel_topic": "/platform/checked_twist",
    }
    return RobotDescription.model_validate(raw)


@pytest.mark.parametrize("robot", ["openamrobot_v2", "g1", "h2"])
def test_a_real_base_whose_twist_skips_the_kernel_is_refused_by_name(robot: str) -> None:
    refusal = base_motion_refusal(_robot(robot), hal_mode="real", enable_nav2=False)
    assert repr(robot) in refusal
    assert "without the safety kernel" in refusal
    assert "simulation" in refusal and "to the kernel" in refusal, "what works, and the way back"
    assert base_motion_refusal(_robot(robot), hal_mode="sim", enable_nav2=False) == ""


def test_a_platform_that_routes_its_twist_may_navigate() -> None:
    robot = _robot("openamrobot_v2")
    assert platform_nav_twist_topic(robot) is None
    routed = _routed(robot)
    assert platform_nav_twist_topic(routed) == "/platform/nav_twist"
    assert base_motion_refusal(routed, hal_mode="real", enable_nav2=False) == ""


@pytest.mark.parametrize(
    ("enable_nav2", "robot", "safety", "modes", "missing"),
    [
        (False, "openamrobot_v2", {"max_base_linear_speed_m_s": None}, None, "max_base_linear"),
        (False, "openamrobot_v2", {}, ["joint_position"], "body_twist"),
        (True, "g1", {"max_base_angular_speed_rad_s": None}, None, "max_base_angular"),
    ],
)
def test_a_route_whose_relay_would_not_start_is_refused(
    enable_nav2: bool, robot: str, safety: dict[str, None], modes: list[str] | None, missing: str
) -> None:
    """The relay refuses such a manifest and exits: the twist would not reach the kernel."""
    description = _robot(robot)
    raw = (_routed(description) if not enable_nav2 else description).model_dump(mode="json")
    raw["safety"] |= safety
    if modes is not None:
        raw["capabilities"]["supported_control_modes"] = modes
    changed = RobotDescription.model_validate(raw)
    refusal = base_motion_refusal(changed, hal_mode="real", enable_nav2=enable_nav2)
    assert missing in refusal and "simulation" in refusal


def _real_scene(tmp_path: Path, runtime: str = "") -> Path:
    scene = tmp_path / "openamrobot_real.yaml"
    scene.write_text(
        "scene:\n  id: openamrobot_lab\n"
        "robot_id: openamrobot_v2\n"
        "runtime:\n  enable_octomap: false\n" + runtime,
        encoding="utf-8",
    )
    return scene


def _resolve(config: Path, hal_mode: str) -> LaunchInvocation:
    return resolve_launch_invocation(
        config=config,
        robot_override=None,
        dashboard_port=4318,
        reset_to_pose_service=None,
        hal_mode=hal_mode,
    )


def _launch_arg(inv: LaunchInvocation, name: str) -> str:
    values = [a.split(":=", 1)[1] for a in inv.argv_template if a.startswith(f"{name}:=")]
    assert len(values) == 1, (name, values)
    return values[0]


def test_deploy_run_launches_no_openral_slam_or_nav2(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("OPENRAL_UNIT_SERIAL", "AMR-TEST-0001")
    inv = _resolve(_real_scene(tmp_path), "real")
    assert _launch_arg(inv, "enable_slam") == "false"
    assert _launch_arg(inv, "enable_nav2") == "false"
    assert "navigation goals are refused" in " ".join(capsys.readouterr().out.split())


@pytest.mark.parametrize("key", ["enable_slam", "enable_nav2"])
def test_deploy_run_refuses_a_scene_asking_for_openral_navigation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, key: str
) -> None:
    monkeypatch.setenv("OPENRAL_UNIT_SERIAL", "AMR-TEST-0001")
    with pytest.raises(ROSConfigError, match="platform owns navigation"):
        _resolve(_real_scene(tmp_path, f"  {key}: true\n"), "real")


_NAV = {"nav_twist_topic": "/platform/nav_twist", "cmd_vel_topic": "/platform/checked_twist"}


def _parts(**base_params: str | None) -> list[object]:
    """openamrobot_v2's parts, its base part with ``base_params`` too."""
    parts = _robot("openamrobot_v2").model_dump(mode="json")["hal"]["parameters"]["defaults"][
        "parts"
    ]
    (base,) = [p for p in parts if "Base" in p["entry"]]
    base["params"] |= base_params
    return list(parts)


def _deploy_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, routed: bool, hal: dict[str, object]
) -> LaunchInvocation:
    monkeypatch.setenv("OPENRAL_UNIT_SERIAL", "AMR-TEST-0001")
    monkeypatch.setenv("OPENRAL_ROBOTS_DIR", str(tmp_path / "robots"))
    robot = tmp_path / "robots" / "openamrobot_v2"
    shutil.copytree(_REPO / "robots" / "openamrobot_v2", robot)
    (robot.parent / "openarm").symlink_to(_REPO / "robots" / "openarm")  # its arms
    if routed:
        raw = yaml.safe_load((robot / "robot.yaml").read_text())
        raw["hal"]["parameters"]["defaults"]["parts"] = _parts(**_NAV)
        (robot / "robot.yaml").write_text(yaml.safe_dump(raw, sort_keys=False))
    return resolve_launch_invocation(
        config=_real_scene(tmp_path),
        robot_override=None,
        dashboard_port=4318,
        reset_to_pose_service=None,
        hal_mode="real",
        hal_param_overrides=hal,
    )


@pytest.mark.parametrize(
    ("routed", "hal"),
    [
        (False, {"parts": _parts(**_NAV)}),
        (False, {"nav_twist_topic": "/platform/nav_twist"}),  # for a HAL that is the base part
        (True, {"parts": _parts()}),  # odometry only: the word is nowhere in it
        (True, {"parts": []}),
        (True, {"parts": _parts(**{**_NAV, "cmd_vel_topic": "/cmd_vel"})}),
        (True, {"parts": _parts(**{**_NAV, "nav_twist_topic": "/elsewhere"})}),
    ],
    ids=["added", "added on top", "dropped", "no parts", "other drive topic", "other nav topic"],
)
def test_the_platforms_twist_route_is_set_in_the_manifest_alone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, routed: bool, hal: dict[str, object]
) -> None:
    """The relay to the kernel would not follow the HAL to another topic."""
    with pytest.raises(ROSConfigError, match="nav_twist_topic cannot be set"):
        _deploy_run(tmp_path, monkeypatch, routed=routed, hal=hal)


@pytest.mark.parametrize("routed", [False, True])
@pytest.mark.parametrize("setting", ["odom_topic", "left_can_interface"])
def test_a_driver_setting_that_keeps_the_route_passes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, routed: bool, setting: str
) -> None:
    value = "/work/nav_twist_topic/setting"
    hal: dict[str, object] = (
        {"parts": _parts(odom_topic=value, **(_NAV if routed else {}))}
        if setting == "odom_topic"
        else {setting: value}
    )
    inv = _deploy_run(tmp_path, monkeypatch, routed=routed, hal=hal)
    assert value in json.dumps(inv.hal_params)


def test_deploy_sim_keeps_openral_slam_and_nav2() -> None:
    inv = _resolve(_REPO / "scenes" / "deploy" / "openamrobot_v2_walls.yaml", "sim")
    assert _launch_arg(inv, "enable_slam") == "true"
    assert _launch_arg(inv, "enable_nav2") == "true"


def _launch_module() -> Any:  # reason: a launch file loaded as a module
    """The real launch file, loaded by path (it is not an importable package)."""
    import sys

    for dep in ("launch", "launch_ros", "lifecycle_msgs", "openral_foxglove_bringup"):
        pytest.importorskip(dep, reason=f"{dep} is a module-level import of the launch file")
    path = _REPO / "packages" / "openral_rskill_ros" / "launch" / "deploy_e2e.launch.py"
    spec = importlib.util.spec_from_file_location("deploy_e2e_launch_platform_nav", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["deploy_e2e_launch_platform_nav"] = module
    try:
        spec.loader.exec_module(module)
    finally:
        sys.modules.pop("deploy_e2e_launch_platform_nav", None)
    return module


def test_the_palette_waits_for_the_platforms_navigate_to_pose_without_naming_its_nodes() -> None:
    """The Nav2 rSkill reaches the palette once the platform's server is advertised.

    The platform's node names are not OpenRAL's to assume, so the helper waits on the action
    alone; with OpenRAL's own Nav2 it also waits for ``/bt_navigator`` to be active.
    """
    module = _launch_module()
    platform = module._palette_reseed_cmd(lifecycle_node="", timeout_s=600.0)
    own = module._palette_reseed_cmd(lifecycle_node="/bt_navigator")
    assert platform[platform.index("--action") + 1] == "/navigate_to_pose"
    assert "--lifecycle-node" not in platform
    assert platform[platform.index("--timeout-s") + 1] == "600.0"
    assert own[own.index("--lifecycle-node") + 1] == "/bt_navigator"


@pytest.mark.usefixtures("_rclpy_ctx")
@pytest.mark.parametrize(("hal_mode", "bridged"), [("real", False), ("sim", True)])
def test_the_hal_node_bridges_the_base_only_when_openral_owns_navigation(
    hal_mode: str, bridged: bool
) -> None:
    """Real HAL node + real openamrobot_v2 HAL (sim twin, or the real composite unconnected).

    On ``deploy run`` no ``/odom`` publisher and no ``/cmd_vel`` subscription exist, so
    nothing gives the base a second TF parent or bypasses the platform's arbitration.
    """
    from openral_hal.lifecycle import _ManifestHALLifecycleNode
    from rclpy.parameter import Parameter

    params = [
        Parameter("robot_yaml", value=str(_REPO / "robots" / "openamrobot_v2" / "robot.yaml")),
        Parameter("hal_mode", value=hal_mode),
    ]
    if hal_mode == "real":  # build the composite without its CAN links up
        params.append(Parameter("hal_transport_json", value='{"require_can_links": false}'))
    # The HAL parameters are read-only (#537): set_parameters is refused, so they go in
    # at construction, as the launch file passes them.
    node = _ManifestHALLifecycleNode(f"t_platform_nav_{hal_mode}", parameter_overrides=params)
    try:
        node._hal = node._create_hal()
        node._attach_mobile_base_bridge()
        assert (node._mobile_base is not None) is bridged
        assert node.count_publishers("/odom") == int(bridged)
        assert node.count_subscribers("/cmd_vel") == int(bridged)
    finally:
        if node._mobile_base is not None:
            node._mobile_base.teardown()
        node.destroy_node()
