# SPDX-License-Identifier: Apache-2.0
"""A hand-run ``deploy_e2e.launch.py hal_mode:=real`` refuses a networked ROS graph.

``openral deploy run`` confines its launch env (``openral_cli._dds_scope``); a
plain ``ros2 launch`` did not, so a robot started by hand ran on SUBNET discovery
where any LAN host could publish ``/openral/safe_action``. The launch now applies
the same decision (``openral_core.ros_graph_scope``) to the environment it runs
under.
"""

from __future__ import annotations

import os
import re
from collections.abc import MutableMapping
from pathlib import Path
from types import ModuleType

import pytest
import structlog
from openral_core.exceptions import ROSConfigError

_LAUNCH_FILE = Path(__file__).resolve().parent.parent / "launch" / "deploy_e2e.launch.py"
_REPO_ROOT = Path(__file__).resolve().parents[3]


@pytest.fixture(scope="module")
def launch_module() -> ModuleType:
    """Import ``deploy_e2e.launch.py`` by path; skip without a sourced ROS 2 (§1.11)."""
    pytest.importorskip("launch")
    pytest.importorskip("launch_ros")
    pytest.importorskip("openral_foxglove_bringup.topics")
    if not os.environ.get("ROS_DISTRO"):
        pytest.skip("ROS_DISTRO not set — launch_ros requires a sourced ROS 2 install.")
    from _launch_test_common import import_launch_module

    return import_launch_module(_LAUNCH_FILE)


@pytest.mark.parametrize(
    "env",
    [
        {},  # unset range = SUBNET to ROS
        {"ROS_AUTOMATIC_DISCOVERY_RANGE": ""},
        {"ROS_AUTOMATIC_DISCOVERY_RANGE": "SUBNET"},
        {"ROS_AUTOMATIC_DISCOVERY_RANGE": "LOCALHOST", "ROS_STATIC_PEERS": "10.0.0.2"},
        {"ROS_LOCALHOST_ONLY": "0", "ROS_AUTOMATIC_DISCOVERY_RANGE": "SUBNET"},
        {"ROS_AUTOMATIC_DISCOVERY_RANGE": "SUBNET", "OPENRAL_ALLOW_NETWORK_ROS": "true"},
        # Fast DDS discovery server / Zenoh reach other hosts whatever the range says.
        {"ROS_AUTOMATIC_DISCOVERY_RANGE": "LOCALHOST", "ROS_DISCOVERY_SERVER": "10.0.0.9:11811"},
        {"ROS_AUTOMATIC_DISCOVERY_RANGE": "LOCALHOST", "RMW_IMPLEMENTATION": "rmw_zenoh_cpp"},
        {"ROS_LOCALHOST_ONLY": "1", "RMW_IMPLEMENTATION": "rmw_zenoh_cpp"},
    ],
)
def test_a_real_hal_on_a_networked_graph_is_refused(
    launch_module: ModuleType, env: dict[str, str]
) -> None:
    with pytest.raises(ROSConfigError, match="OPENRAL_ALLOW_NETWORK_ROS"):
        launch_module._require_host_confined_real_graph("real", env)


@pytest.mark.parametrize(
    "env",
    [
        {"ROS_AUTOMATIC_DISCOVERY_RANGE": "LOCALHOST"},
        {"ROS_LOCALHOST_ONLY": "1", "ROS_AUTOMATIC_DISCOVERY_RANGE": "SUBNET"},
    ],
)
def test_a_host_confined_real_hal_launches(launch_module: ModuleType, env: dict[str, str]) -> None:
    launch_module._require_host_confined_real_graph("real", env)


def test_an_opted_in_networked_real_hal_without_sros2_is_refused(
    launch_module: ModuleType,
) -> None:
    """ADR-0130: the opt-in acknowledges the network; only SROS2 Enforce secures it."""
    with pytest.raises(ROSConfigError, match="without SROS2"):
        launch_module._require_host_confined_real_graph(
            "real", {"ROS_AUTOMATIC_DISCOVERY_RANGE": "SUBNET", "OPENRAL_ALLOW_NETWORK_ROS": "1"}
        )


def test_a_freshly_sourced_shell_is_refused_and_told_why(launch_module: ModuleType) -> None:
    """``setup.bash`` exports SUBNET when unset; a hand-run launch cannot re-scope its
    own already-started environment, so it refuses and names the cause."""
    with pytest.raises(ROSConfigError, match=r"setup\.bash"):
        launch_module._require_host_confined_real_graph(
            "real", {"ROS_AUTOMATIC_DISCOVERY_RANGE": "SUBNET"}
        )


@pytest.mark.parametrize("hal_mode", ["hardware", "Real", "rael"])
def test_any_non_sim_mode_is_checked(launch_module: ModuleType, hal_mode: str) -> None:
    """Fail closed: the launch composes the hardware path for every non-"sim" value."""
    with pytest.raises(ROSConfigError, match="OPENRAL_ALLOW_NETWORK_ROS"):
        launch_module._require_host_confined_real_graph(hal_mode, {})


def test_discovery_off_is_refused(launch_module: ModuleType) -> None:
    """OFF hides the robot's own nodes from each other: refuse, point at LOCALHOST."""
    with pytest.raises(ROSConfigError, match="use LOCALHOST"):
        launch_module._require_host_confined_real_graph(
            "real", {"ROS_AUTOMATIC_DISCOVERY_RANGE": "off"}
        )


def test_a_sim_is_not_checked(launch_module: ModuleType) -> None:
    """Sims are confined by ``openral deploy sim``; this gate is for real HALs."""
    launch_module._require_host_confined_real_graph(
        "sim", {"ROS_AUTOMATIC_DISCOVERY_RANGE": "SUBNET"}
    )


_HAL_NODE = "openral_hal_scope_test"


def _walk_real_deploy(
    launch_module: ModuleType, started: list[object], *, robot_yaml: Path, hal_params: Path
) -> None:
    """Walk the whole ``deploy_e2e`` description for a ``hal_mode:=real`` deploy.

    Nothing is spawned (``walk_launch``), so this is safe on a host with hardware.
    """
    pytest.importorskip("openral_safety")
    from _launch_test_common import walk_launch
    from launch import LaunchContext

    hal_params.write_text("{}\n")
    context = LaunchContext()
    context.launch_configurations.update(
        {
            "robot_yaml": str(robot_yaml),
            "hal_package": "openral_hal_node",
            "hal_executable": "lifecycle_node.py",
            "hal_node_name": _HAL_NODE,
            "hal_params_file": str(hal_params),
            "hal_mode": "real",
            "enable_dashboard": "false",
        }
    )
    walk_launch(launch_module.generate_launch_description(), context, started)


_UR5E = _REPO_ROOT / "robots" / "ur5e" / "robot.yaml"
_SCOPE_VARS = (
    "ROS_LOCALHOST_ONLY",
    "ROS_STATIC_PEERS",
    "ROS_DISCOVERY_SERVER",
    "RMW_IMPLEMENTATION",
    "CYCLONEDDS_URI",
    "FASTRTPS_DEFAULT_PROFILES_FILE",
    "FASTDDS_DEFAULT_PROFILES_FILE",
    "OPENRAL_ALLOW_NETWORK_ROS",
)


@pytest.fixture
def scope_env(monkeypatch: pytest.MonkeyPatch) -> pytest.MonkeyPatch:
    """No inherited variable that widens or narrows the ROS scope."""
    for name in _SCOPE_VARS:
        monkeypatch.setenv(name, "")  # so what the launch binds is undone after the test
        monkeypatch.delenv(name)
    return monkeypatch


def test_a_refused_launch_starts_no_process(
    launch_module: ModuleType, scope_env: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The whole launch, not the gate alone: a refused scope reaches no node or process (#558).

    Fails if the gate moves after anything that starts a process — later in the
    returned graph, into a timer, or out of the launch.
    """
    scope_env.setenv("ROS_AUTOMATIC_DISCOVERY_RANGE", "SUBNET")
    started: list[object] = []
    with pytest.raises(ROSConfigError, match="OPENRAL_ALLOW_NETWORK_ROS"):
        _walk_real_deploy(
            launch_module, started, robot_yaml=_UR5E, hal_params=tmp_path / "hal.yaml"
        )
    assert started == []


def test_a_refused_launch_reads_no_manifest(
    launch_module: ModuleType, scope_env: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The refusal comes before any composition work, so it is what the operator sees.

    A launch whose manifest does not exist still answers with the scope refusal: the
    gate runs before ``robot.yaml`` is read, let alone a node composed. Moved later in
    ``compose_runtime_graph``, the manifest (or a missing vendor bringup) fails first
    and hides the security refusal.
    """
    scope_env.setenv("ROS_AUTOMATIC_DISCOVERY_RANGE", "SUBNET")
    started: list[object] = []
    with pytest.raises(ROSConfigError, match="OPENRAL_ALLOW_NETWORK_ROS"):
        _walk_real_deploy(
            launch_module,
            started,
            robot_yaml=tmp_path / "absent" / "robot.yaml",
            hal_params=tmp_path / "hal.yaml",
        )
    assert started == []


def test_the_same_launch_host_confined_starts_the_graph(
    launch_module: ModuleType, scope_env: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Control for the tests above: confined, the same walk reaches the HAL."""
    pytest.importorskip("mujoco")
    from openral_core import dds_loopback

    bound: list[str] = []
    bind = dds_loopback.bind_launch_graph

    def record(env: MutableMapping[str, str], *, launch: str) -> None:
        bind(env, launch=launch)
        bound.extend(re.findall(r'address="([^"]+)"', env["CYCLONEDDS_URI"]))

    scope_env.setattr(dds_loopback, "bind_launch_graph", record)
    scope_env.setenv("ROS_AUTOMATIC_DISCOVERY_RANGE", "LOCALHOST")
    started: list[object] = []
    _walk_real_deploy(launch_module, started, robot_yaml=_UR5E, hal_params=tmp_path / "hal.yaml")
    assert _HAL_NODE in {str(getattr(entity, "_Node__node_name", "")) for entity in started}
    assert bound == ["127.0.0.1"], "its nodes would keep DDS sockets on the network"


def test_an_opted_in_networked_graph_is_logged_once(
    launch_module: ModuleType, tmp_path: Path
) -> None:
    """#558: the launch gate is the one emitter; ``deploy run``'s scoping logs nothing.

    An opted-in networked graph runs only under SROS2 Enforce (ADR-0130), so this
    builds a real keystore.
    """
    dds_scope = pytest.importorskip("openral_cli._dds_scope")
    security = pytest.importorskip("openral_cli.security")
    from openral_core.ros_security import render_sros2_policy

    if security.shutil.which("ros2") is None:
        pytest.skip("SROS2 keystore needs `ros2` on PATH")
    security.generate_keystore(render_sros2_policy({}), tmp_path / "ks", domain="77")
    env = {
        "ROS_AUTOMATIC_DISCOVERY_RANGE": "SUBNET",
        "OPENRAL_ALLOW_NETWORK_ROS": "1",
        "ROS_DOMAIN_ID": "77",
        "ROS_SECURITY_ENABLE": "true",
        "ROS_SECURITY_STRATEGY": "Enforce",
        "ROS_SECURITY_KEYSTORE": str(tmp_path / "ks"),
    }
    with structlog.testing.capture_logs() as logs:
        for _ in range(2):  # orphan reap + launch env, as one deploy run does
            dds_scope.confine_real_scope(dict(env), robot_id="openarm")
        launch_module._require_host_confined_real_graph("real", env)
    warnings = [log for log in logs if log["log_level"] == "warning"]
    assert [log["event"] for log in warnings] == ["deploy_e2e.real_robot_graph_networked"]
    assert "ROS_AUTOMATIC_DISCOVERY_RANGE=SUBNET" in warnings[0]["scope"]


def test_without_sros2_no_process_is_given_an_enclave(
    launch_module: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Security off: the hand-off changes nothing, so an unsecured deploy is untouched."""
    from launch import LaunchContext

    monkeypatch.delenv("ROS_SECURITY_ENABLE", raising=False)
    monkeypatch.delenv("ROS_SECURITY_ENCLAVE_OVERRIDE", raising=False)
    enclave_env = launch_module._hand_off_enclaves(LaunchContext())
    assert enclave_env("/openral/safety_kernel") == {}
    assert "ROS_SECURITY_ENCLAVE_OVERRIDE" not in os.environ


def test_a_secured_launch_with_peers_names_the_peers_before_the_keystore(
    launch_module: ModuleType, scope_env: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A direct ``ros2 launch`` with peers under SROS2 gets the peer reason (#793).

    Fails if the peer refusal moves after a keystore check (the scope gate's or
    ``_hand_off_enclaves``'): the broken keystore
    would then be what the operator is told about, and fixing it would not help.
    """
    from openral_core import ScenePeer
    from openral_core.scene_paths import SCENE_PEERS_ENV, format_scene_peers

    scope_env.setenv("ROS_AUTOMATIC_DISCOVERY_RANGE", "LOCALHOST")
    scope_env.setenv("ROS_SECURITY_ENABLE", "true")
    scope_env.setenv("ROS_SECURITY_STRATEGY", "Enforce")
    scope_env.setenv("ROS_SECURITY_KEYSTORE", str(tmp_path / "empty_keystore"))
    scope_env.setenv(
        SCENE_PEERS_ENV, format_scene_peers([ScenePeer(name="b", robot_id="amr", domain=34)])
    )
    started: list[object] = []
    with pytest.raises(ROSConfigError, match="ROS_SECURITY_ENABLE=true: the SROS2 keystore"):
        _walk_real_deploy(
            launch_module, started, robot_yaml=_UR5E, hal_params=tmp_path / "hal.yaml"
        )
    assert started == []


def test_a_malformed_peer_list_is_a_typed_refusal(
    launch_module: ModuleType, scope_env: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A malformed ``$OPENRAL_SCENE_PEERS`` raises ``ROSConfigError``, as in the CLI."""
    from openral_core.scene_paths import SCENE_PEERS_ENV

    scope_env.setenv("ROS_AUTOMATIC_DISCOVERY_RANGE", "LOCALHOST")
    scope_env.setenv(SCENE_PEERS_ENV, "{}")
    started: list[object] = []
    with pytest.raises(ROSConfigError, match="is not a list of"):
        _walk_real_deploy(
            launch_module, started, robot_yaml=_UR5E, hal_params=tmp_path / "hal.yaml"
        )
    assert started == []


def test_a_secured_launch_refuses_a_broken_keystore(
    launch_module: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """In every hal_mode, before any node is composed (ADR-0130)."""
    from launch import LaunchContext

    monkeypatch.setenv("ROS_SECURITY_ENABLE", "true")
    monkeypatch.setenv("ROS_SECURITY_STRATEGY", "Enforce")
    monkeypatch.setenv("ROS_SECURITY_KEYSTORE", str(tmp_path))
    with pytest.raises(ROSConfigError, match="no usable enclave"):
        launch_module._hand_off_enclaves(LaunchContext())


def test_a_secured_launch_outside_the_launch_enclave_is_refused(
    launch_module: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Any other enclave is denied the kernel's change_state: the graph would never come up."""
    from launch import LaunchContext

    security = pytest.importorskip("openral_cli.security")
    from openral_core.ros_security import render_sros2_policy

    if security.shutil.which("ros2") is None:
        pytest.skip("SROS2 keystore needs `ros2` on PATH")
    security.generate_keystore(render_sros2_policy({}), tmp_path / "ks", domain="77")
    for name, value in {
        "ROS_DOMAIN_ID": "77",
        "ROS_SECURITY_ENABLE": "true",
        "ROS_SECURITY_STRATEGY": "Enforce",
        "ROS_SECURITY_KEYSTORE": str(tmp_path / "ks"),
    }.items():
        monkeypatch.setenv(name, value)
    monkeypatch.delenv("ROS_SECURITY_ENCLAVE_OVERRIDE", raising=False)
    with pytest.raises(ROSConfigError, match="/openral/launch enclave"):
        launch_module._hand_off_enclaves(LaunchContext())


def test_a_keystore_older_than_the_base_twist_rule_is_named_at_start(
    launch_module: ModuleType, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Updating OpenRAL does not change a keystore that exists: only a new one has the rule."""
    security = pytest.importorskip("openral_cli.security")
    from openral_core import RobotDescription
    from openral_core.ros_security import base_command_topics, render_sros2_policy

    if security.shutil.which("ros2") is None:
        pytest.skip("SROS2 keystore needs `ros2` on PATH")
    # The shipped manifest leaves its base's command topic open; an operator adds it.
    shipped = (_REPO_ROOT / "robots" / "openamrobot_v2" / "robot.yaml").read_text()
    joints = 'joints: ["base_x", "base_y", "base_yaw"]'
    before, _, after = shipped.partition(joints)
    params = after.replace("params:", "params:\n            cmd_vel_topic: /platform/twist", 1)
    robot = tmp_path / "openamrobot_v2" / "robot.yaml"
    robot.parent.mkdir()
    (tmp_path / "openarm").symlink_to(_REPO_ROOT / "robots" / "openarm")  # its arms' manifest
    robot.write_text(before + joints + params)
    topics = base_command_topics(RobotDescription.from_yaml(str(robot)))
    assert topics == ["/platform/twist"]
    for name, policy in {
        "old": render_sros2_policy({}),
        "new": render_sros2_policy({}, base_topics=topics),
    }.items():
        security.generate_keystore(policy, tmp_path / name, domain="77")
        env = {"ROS_SECURITY_ENABLE": "true", "ROS_SECURITY_KEYSTORE": str(tmp_path / name)}
        launch_module._warn_open_base_twist(str(robot), env)
        said = capsys.readouterr().out
        assert ("openral security init openamrobot_v2 --force" in said) == (name == "old")
    launch_module._warn_open_base_twist(str(robot), {})
    assert capsys.readouterr().out == ""
