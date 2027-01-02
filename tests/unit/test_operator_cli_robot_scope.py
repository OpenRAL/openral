"""`join_robot_scope`: `openral prompt` / `estop reset --robot` join the deploy's graph (#557).

A real deploy runs on ``real_domain_id(robot_id)`` with LOCALHOST discovery. The
operator commands derive the same scope with the deploy's own function and say
which domain they used and where it came from. The live proof that this reaches
a real graph is ``tests/integration/test_operator_cli_robot_domain_live.py``.

No mocks of OpenRAL code (CLAUDE.md §1.11): the real ``openral_cli._dds_scope``
on plain environment dicts, and the real CLI app through Typer's runner.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest
from openral_cli import _dds_scope
from openral_cli._cyclone import CYCLONE_CONFIG
from openral_cli.main import app
from openral_core.exceptions import ROSConfigError
from openral_core.ros_security import (
    ENCLAVE_OVERRIDE_ENV,
    HAL_ENCLAVE,
    KERNEL_ENCLAVE,
    missing_keys_hint,
)
from typer.testing import CliRunner

from tests.unit.conftest import visible


def test_robot_id_applies_the_deploys_scope_to_a_fresh_shell() -> None:
    env = {"ROS_AUTOMATIC_DISCOVERY_RANGE": "SUBNET"}  # setup.bash, nothing exported
    deploy_env = dict(env)
    _dds_scope.confine_real_scope(deploy_env, robot_id="openarm")

    line = _dds_scope.join_robot_scope(env, robot_id="openarm")

    assert env == deploy_env
    assert env["ROS_DOMAIN_ID"] == _dds_scope.real_domain_id("openarm")
    assert line == (
        f"ros scope: ROS_DOMAIN_ID={env['ROS_DOMAIN_ID']} (robot 'openarm') "
        "ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST"
    )


def test_an_exported_domain_wins_and_a_mismatch_is_said_out_loud() -> None:
    derived = _dds_scope.real_domain_id("openarm")
    env = {"ROS_DOMAIN_ID": "31"}
    line = _dds_scope.join_robot_scope(env, robot_id="openarm")
    assert env["ROS_DOMAIN_ID"] == "31"
    assert f"(exported, overrides robot 'openarm''s {derived}" in line
    assert f"without this export is on {derived}" in line


def test_an_exported_domain_equal_to_the_robots_is_not_flagged() -> None:
    derived = _dds_scope.real_domain_id("openarm")
    line = _dds_scope.join_robot_scope({"ROS_DOMAIN_ID": derived}, robot_id="openarm")
    assert f"ROS_DOMAIN_ID={derived} (exported, = robot 'openarm')" in line


@pytest.mark.parametrize("robot_id", [None, ""])
def test_without_a_robot_it_is_the_graph_a_simulation_runs_on(robot_id: str | None) -> None:
    """`openral estop` stops there, so its reset, a prompt and a jog must look there too."""
    env = {"ROS_AUTOMATIC_DISCOVERY_RANGE": "SUBNET"}
    simulation = dict(env)
    _dds_scope.confine_sim_scope(simulation)
    line = _dds_scope.join_robot_scope(env, robot_id=robot_id)
    assert env == simulation
    assert line == (
        "ros scope: ROS_DOMAIN_ID=77 (simulation; pass --robot <id> to reach a real deploy) "
        "ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST"
    )


def test_localhost_only_is_reported_instead_of_the_range() -> None:
    env = {"ROS_LOCALHOST_ONLY": "1"}
    line = _dds_scope.join_robot_scope(env, robot_id="openarm")
    assert line.endswith(" ROS_LOCALHOST_ONLY=1")


def test_a_networked_scope_is_refused_like_the_deploy_refuses_it() -> None:
    env = {"ROS_STATIC_PEERS": "10.0.0.5"}
    with pytest.raises(ROSConfigError, match=_dds_scope.ALLOW_NETWORK_ROS_ENV):
        _dds_scope.join_robot_scope(env, robot_id="openarm")
    assert env == {"ROS_STATIC_PEERS": "10.0.0.5"}  # a refusal leaves the env alone


@pytest.mark.parametrize("command", [["prompt", "hi"], ["estop", "reset"], ["dashboard"]])
def test_the_cli_exits_2_before_touching_ros_on_a_refused_scope(
    command: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ROS_STATIC_PEERS", "10.0.0.5")
    for name in (_dds_scope.ALLOW_NETWORK_ROS_ENV, "ROS_LOCALHOST_ONLY", "RMW_IMPLEMENTATION"):
        monkeypatch.delenv(name, raising=False)
    # Set (to ROS's "unset") so monkeypatch restores them even if the CLI wrote them.
    monkeypatch.setenv("ROS_DOMAIN_ID", "")
    monkeypatch.setenv("ROS_AUTOMATIC_DISCOVERY_RANGE", "")
    result = CliRunner().invoke(app, [*command, "--robot", "openarm"])
    assert result.exit_code == 2, result.output
    assert _dds_scope.ALLOW_NETWORK_ROS_ENV in result.output


def test_the_dashboard_joins_the_robots_graph_and_names_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Started beside a deploy, its E-STOP must land on the deploy's domain, not domain 0."""
    monkeypatch.setenv("ROS_DOMAIN_ID", "")
    monkeypatch.setenv("ROS_AUTOMATIC_DISCOVERY_RANGE", "SUBNET")
    for name in (_dds_scope.ALLOW_NETWORK_ROS_ENV, "ROS_LOCALHOST_ONLY", "RMW_IMPLEMENTATION"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))  # no enrolment, no account settings
    # A bad --world-pose ends the command after the scope is joined, before it serves.
    result = CliRunner().invoke(app, ["dashboard", "--robot", "openarm", "--world-pose", "x"])
    assert result.exit_code == 2, result.output
    assert "openral dashboard: ros scope: ROS_DOMAIN_ID=43 (robot 'openarm')" in result.output
    assert os.environ["ROS_DOMAIN_ID"] == "43"


def test_the_stop_confirmation_knows_the_hal_by_the_deploys_name() -> None:
    from openral_observability.dashboard.estop_publisher import stop_receivers

    assert stop_receivers([_dds_scope.hal_node_name("openarm")]) == ["openral_hal_openarm"]


def test_the_hal_node_name_is_the_one_the_deploy_launches() -> None:
    from openral_cli import deploy_sim

    spec = deploy_sim._derive_hal_spec("openarm", None)
    assert spec.node_name == _dds_scope.hal_node_name("openarm") == "openral_hal_openarm"


class TestDeployHint:
    """The deploy names ``--robot`` only where a fresh shell's ``--robot`` lands on its graph."""

    @staticmethod
    def _printed(env: dict[str, str], hal_mode: str, capsys: pytest.CaptureFixture[str]) -> str:
        from openral_cli import deploy_sim

        deploy_sim._print_ros_scope(env, hal_mode=hal_mode, robot_id="openarm")
        return capsys.readouterr().out

    def test_the_stop_command_names_the_discovery_server(
        self, capsys: pytest.CaptureFixture[str]
    ) -> None:
        env = {"ROS_DOMAIN_ID": "43", "ROS_DISCOVERY_SERVER": "10.0.0.2:11811"}
        lines = self._printed(env, "real", capsys).splitlines()
        (stop,) = (line for line in lines if "to stop the robot" in line)
        assert "ROS_DISCOVERY_SERVER=10.0.0.2:11811" in stop
        assert "OPENRAL_ALLOW_NETWORK_ROS=1" in stop

    def test_a_real_robot_on_its_derived_domain_gets_the_hint(
        self, capsys: pytest.CaptureFixture[str]
    ) -> None:
        env = {"ROS_AUTOMATIC_DISCOVERY_RANGE": "SUBNET"}
        _dds_scope.confine_real_scope(env, robot_id="openarm")
        out = self._printed(env, "real", capsys)
        assert "pass them --robot openarm" in out
        assert "to stop the robot from a terminal: openral estop --robot openarm\n" in out

    def test_another_terminal_is_told_the_middleware(
        self, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """On another one it sees the robot, but `estop reset` gets no answer."""
        env = {"ROS_AUTOMATIC_DISCOVERY_RANGE": "SUBNET"}
        env |= {"RMW_IMPLEMENTATION": "rmw_cyclonedds_cpp", "CYCLONEDDS_URI": CYCLONE_CONFIG}
        _dds_scope.confine_real_scope(env, robot_id="openarm")
        out = self._printed(env, "real", capsys)
        export = next(line for line in out.splitlines() if "other terminals" in line)
        assert export.endswith(" RMW_IMPLEMENTATION=rmw_cyclonedds_cpp")
        assert "--robot openarm instead of exporting, but export RMW_IMPLEMENTATION=" in out
        env["CYCLONEDDS_URI"] = "file:///etc/openral/site.xml"
        assert "CYCLONEDDS_URI=file:///etc/openral/site.xml" in self._printed(env, "real", capsys)

    def test_a_path_in_brackets_survives_in_the_printed_commands(
        self, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """Rich reads `[lab]` as markup; the stop would look for its keys in another folder."""
        env = {"ROS_SECURITY_KEYSTORE": "/data/[lab]/:robot:/keys"}
        _dds_scope.confine_real_scope(env, robot_id="openarm")
        lines = self._printed(env, "real", capsys).splitlines()
        for command in ("openral estop --robot", "openral deploy env --robot", "ros scope:"):
            assert "/data/[lab]/:robot:/keys" in next(line for line in lines if command in line), (
                command
            )

    def test_an_exported_domain_or_a_sim_gets_no_hint(
        self, capsys: pytest.CaptureFixture[str]
    ) -> None:
        exported = {"ROS_DOMAIN_ID": "31", "ROS_AUTOMATIC_DISCOVERY_RANGE": "LOCALHOST"}
        out = self._printed(exported, "real", capsys)
        assert "pass them --robot" not in out
        # Plain `ros2` needs the DDS binding, on the domain this deploy really runs on.
        assert 'eval "$(ROS_DOMAIN_ID=31 openral deploy env --robot openarm)"' in out
        assert ": ROS_DOMAIN_ID=31 openral estop --robot openarm\n" in out
        sim = {"ROS_AUTOMATIC_DISCOVERY_RANGE": "SUBNET"}
        _dds_scope.confine_sim_scope(sim)
        out = self._printed(sim, "sim", capsys)
        assert "--robot" not in out
        assert "to stop the robot from a terminal: openral estop\n" in out


@pytest.fixture
def secured_kernel(
    sros2_env: Callable[[str], dict[str, str]], tmp_path: Path
) -> Iterator[Callable[..., dict[str, str]]]:
    """Start a process with the environment a secured deploy gives its safety kernel."""
    started: list[subprocess.Popen[bytes]] = []

    def _start(domain: str, enclave: str = KERNEL_ENCLAVE, **extra: str) -> dict[str, str]:
        secured = sros2_env(domain)
        env = {**os.environ, **secured, ENCLAVE_OVERRIDE_ENV: enclave, **extra}
        started.append(visible(subprocess.Popen(["sleep", "60"], env=env, cwd=tmp_path)))
        return secured

    yield _start
    for process in started:
        process.kill()
        process.wait()


@pytest.mark.parametrize("env", [{}, {"ROS_SECURITY_ENABLE": "", "ROS_SECURITY_KEYSTORE": ""}])
def test_a_robot_running_under_sros2_is_joined_with_its_own_keystore(
    env: dict[str, str], secured_kernel: Callable[..., dict[str, str]]
) -> None:
    """Also in the inference container, whose compose file exports the variables empty."""
    domain = _dds_scope.real_domain_id("openarm")
    secured = secured_kernel(domain)
    env = dict(env)
    line = _dds_scope.join_robot_scope(env, robot_id="openarm")
    assert {name: env.get(name) for name in secured} == secured
    assert line.endswith(
        f", SROS2 keystore {secured['ROS_SECURITY_KEYSTORE']} of the running robot"
    )


def test_a_secured_robots_domain_is_compared_as_ros_reads_it(
    secured_kernel: Callable[..., dict[str, str]],
) -> None:
    secured = secured_kernel("43", ROS_DOMAIN_ID="053")
    env = {"ROS_DOMAIN_ID": "0x2b"}
    _dds_scope.join_robot_scope(env, robot_id="openarm")
    assert env.get("ROS_SECURITY_KEYSTORE") == secured["ROS_SECURITY_KEYSTORE"]


@pytest.mark.parametrize("host_has_the_path", [False, True])
def test_a_robot_whose_keystore_is_in_a_container_is_refused_with_the_way_out(
    host_has_the_path: bool,
    sros2_env: Callable[[str], dict[str, str]],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Root on the host reads a container's processes, but its keystore path is not the host's."""
    if subprocess.run(["unshare", "-rm", "true"], capture_output=True, check=False).returncode:
        pytest.skip("lacks the Linux rights for a user and mount namespace")
    domain = _dds_scope.real_domain_id("openarm")
    keys = tmp_path / "keys"  # inside the namespace: a mount of its own, as in a container
    keys.mkdir()
    env = {**os.environ, **sros2_env(domain), ENCLAVE_OVERRIDE_ENV: KERNEL_ENCLAVE}
    env["ROS_SECURITY_KEYSTORE"] = str(keys / "keystore")
    inside = f"mount -t tmpfs none {keys} && mkdir {keys}/keystore && echo up && exec sleep 60"
    robot = subprocess.Popen(
        ["unshare", "-rm", "sh", "-c", inside], env=env, stdout=subprocess.PIPE
    )
    try:
        assert robot.stdout is not None
        assert robot.stdout.readline() == b"up\n"
        if host_has_the_path:
            (keys / "keystore").mkdir()  # another robot's keys, by chance at the same path
        operator_env: dict[str, str] = {}
        with pytest.raises(ROSConfigError, match=f"{keys}/keystore.*inside the container"):
            _dds_scope.join_robot_scope(operator_env, robot_id="openarm")
        assert operator_env == {}
        monkeypatch.setenv("ROS_DOMAIN_ID", domain)
        reset = CliRunner().invoke(app, ["estop", "reset"])
        assert reset.exit_code == 2
        assert "openral estop reset: refusing to join the ROS graph: the robot on" in reset.output
        assert "inside the container" in missing_keys_hint({"ROS_DOMAIN_ID": domain})
    finally:
        robot.kill()
        robot.wait()


def test_only_a_secured_kernel_on_the_robots_domain_gives_keys(
    secured_kernel: Callable[..., dict[str, str]],
) -> None:
    """Another domain, another process of a robot, an unsecured robot: no keys, as before."""
    domain = _dds_scope.real_domain_id("openarm")
    secured_kernel(str(int(domain) + 1))
    secured_kernel(domain, enclave=HAL_ENCLAVE)
    secured_kernel(domain, ROS_SECURITY_ENABLE="false")
    env: dict[str, str] = {}
    _dds_scope.join_robot_scope(env, robot_id="openarm")
    assert not [name for name in env if name.startswith("ROS_SECURITY_")]


def test_a_secured_robot_beside_an_unsecured_one_on_its_domain_gives_no_keys(
    secured_kernel: Callable[..., dict[str, str]],
) -> None:
    """The derived domains of two models can be equal, and the two robots do not see each other."""
    domain = _dds_scope.real_domain_id("openarm")
    assert domain == _dds_scope.real_domain_id("makermods_metal")
    secured_kernel(domain)
    env: dict[str, str] = {}
    unsecured = {k: v for k, v in os.environ.items() if not k.startswith("ROS_SECURITY_")}
    kernel = visible(
        subprocess.Popen(
            ["/opt/openral/lib/openral_safety_kernel/safety_kernel_node", "60"],
            executable=shutil.which("sleep"),
            env={**unsecured, "ROS_DOMAIN_ID": domain},
        )
    )
    try:
        _dds_scope.join_robot_scope(env, robot_id="openarm")
    finally:
        kernel.kill()
        kernel.wait()
    assert not [name for name in env if name.startswith("ROS_SECURITY_")]


def test_only_the_named_robots_keys_are_taken(
    secured_kernel: Callable[..., dict[str, str]], tmp_path: Path
) -> None:
    """Three models derive one domain; the deploy marks its kernel with the robot's HAL."""
    domain = _dds_scope.real_domain_id("openarm")
    (tmp_path / "other").mkdir()
    secured_kernel(
        domain, ROS_SECURITY_KEYSTORE="other", OPENRAL_ROBOT_HAL="openral_hal_makermods_metal"
    )
    before_its_deploy: dict[str, str] = {}
    line = _dds_scope.join_robot_scope(before_its_deploy, robot_id="openarm")
    assert "SROS2" not in line
    assert not [name for name in before_its_deploy if name.startswith("ROS_SECURITY_")]
    assert "start it again" not in missing_keys_hint(
        {"ROS_DOMAIN_ID": domain}, robot_hal="openral_hal_openarm"
    )
    secured = secured_kernel(domain, OPENRAL_ROBOT_HAL="openral_hal_openarm")
    env: dict[str, str] = {}
    _dds_scope.join_robot_scope(env, robot_id="openarm")
    assert env["ROS_SECURITY_KEYSTORE"] == secured["ROS_SECURITY_KEYSTORE"]


@pytest.mark.parametrize("in_a_container", [False, True])
def test_two_secured_robots_on_one_domain_are_not_guessed_between(
    in_a_container: bool, secured_kernel: Callable[..., dict[str, str]], tmp_path: Path
) -> None:
    """Also when the keystore of the other one is not on this file system."""
    domain = _dds_scope.real_domain_id("openarm")
    secured_kernel(domain)
    if not in_a_container:
        (tmp_path / "other").mkdir()
    secured_kernel(domain, ROS_SECURITY_KEYSTORE="other")
    env: dict[str, str] = {}
    with pytest.raises(ROSConfigError, match=r"more than one robot.*export"):
        _dds_scope.join_robot_scope(env, robot_id="openarm")
    assert env == {}


@pytest.mark.skipif(os.getuid() != 0, reason="starts a process of another user")
def test_another_users_robot_beside_ours_is_not_ignored(
    secured_kernel: Callable[..., dict[str, str]],
) -> None:
    """Its domain and its keys are not readable, so our keys could take us off its graph."""
    domain = _dds_scope.real_domain_id("openarm")
    env: dict[str, str] = {}
    kernel = visible(
        subprocess.Popen(["/x/safety_kernel_node", "60"], executable="/usr/bin/sleep", user=65534)
    )
    try:
        _dds_scope.join_robot_scope(dict(env), robot_id="openarm")  # nothing of ours to confuse
        secured_kernel(domain)
        with pytest.raises(ROSConfigError, match=r"another user.*ROS_SECURITY_ENABLE=false"):
            _dds_scope.join_robot_scope(env, robot_id="openarm")
        assert env == {}
        ours = secured_kernel(domain, OPENRAL_ROBOT_HAL="openral_hal_openarm")
        _dds_scope.join_robot_scope(env, robot_id="openarm")  # the mark says which is meant
        assert env["ROS_SECURITY_KEYSTORE"] == ours["ROS_SECURITY_KEYSTORE"]
    finally:
        kernel.kill()
        kernel.wait()


def test_a_keystore_that_does_not_fit_is_refused_and_leaves_the_env_alone(
    secured_kernel: Callable[..., dict[str, str]], tmp_path: Path
) -> None:
    secured_kernel(_dds_scope.real_domain_id("openarm"), ROS_SECURITY_KEYSTORE="gone")
    env = {"ROS_SECURITY_STRATEGY": "Permissive"}
    with pytest.raises(ROSConfigError, match=str(tmp_path / "gone")):  # its cwd, not ours
        _dds_scope.join_robot_scope(env, robot_id="openarm")
    assert env == {"ROS_SECURITY_STRATEGY": "Permissive"}


def test_a_line_of_the_prompt_leaves_no_domain_for_the_next_one(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """`estop`, then `estop --robot openarm`: the second went to the simulation's domain."""
    from openral_cli.main import _dispatch_repl_line, _ros_env

    for name in _ros_env():
        monkeypatch.delenv(name)
    monkeypatch.setenv("ROS_AUTOMATIC_DISCOVERY_RANGE", "SUBNET")
    monkeypatch.setitem(sys.modules, "rclpy", None)  # nothing goes out, also with ROS sourced
    _dispatch_repl_line("estop")
    assert f"ROS_DOMAIN_ID={_dds_scope.SIM_DOMAIN_ID}" in capsys.readouterr().err
    assert _ros_env() == {"ROS_AUTOMATIC_DISCOVERY_RANGE": "SUBNET"}
    _dispatch_repl_line("estop --robot openarm")
    said = capsys.readouterr().err
    assert f"ROS_DOMAIN_ID={_dds_scope.real_domain_id('openarm')}" in said
    assert "exported" not in said


@pytest.mark.parametrize("domain", ["0x4d", "0115", "77"])
def test_a_stop_takes_a_domain_as_ros_reads_it(domain: str) -> None:
    """Hex and octal are domains to ROS: the robot runs there, so the stop must go there."""
    done = subprocess.run(
        [sys.executable, "-c", "import sys; sys.modules['rclpy'] = None\n"
         "from openral_cli.main import app; app()", "estop"],
        env={**os.environ, "ROS_DOMAIN_ID": domain}, capture_output=True, text=True,
        timeout=60, check=False,
    )  # fmt: skip
    assert "is not a number" not in done.stderr
    assert "source ROS first" in done.stderr, "it got as far as ROS"


@pytest.mark.parametrize("domain", ["4_3", "08", "0x4_3", "0b101", "233", "-1"])
def test_a_stop_refuses_a_domain_that_ros_reads_as_another_or_not_at_all(domain: str) -> None:
    done = CliRunner().invoke(app, ["estop"], env={"ROS_DOMAIN_ID": domain})
    assert done.exit_code == 2
    assert "STOP NOT SENT" in done.stderr and "is not a number from 0 to 232" in done.stderr


def test_a_real_robots_domain_is_compared_as_ros_reads_it() -> None:
    from openral_cli.estop import _real_robots_here

    launch = ("deploy_e2e.launch.py", "hal_mode:=real", "hal_node_name:=openral_hal_octal_test")
    with subprocess.Popen(
        [sys.executable, "-c", "print(flush=True); input()", *launch],
        env={**os.environ, "ROS_DOMAIN_ID": "077"}, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
    ) as deploy:  # fmt: skip
        assert deploy.stdout is not None
        deploy.stdout.readline()
        found = _real_robots_here()
        deploy.kill()
    assert ("octal_test", "63") in found
