# SPDX-License-Identifier: Apache-2.0
"""ADR-0130 policy and keystore checks (``openral_core.ros_security``, ``openral security``).

The live DDS-Security behaviour of each enclave is in
``tests/integration/test_sros2_enclaves_live.py``; this covers the policy text
rendered from real robot manifests and the keystore checks, with a real keystore
where one is needed (``sros2_env``, skipped without a sourced ROS 2).
"""

from __future__ import annotations

import os
import shutil
import subprocess
import time
import xml.etree.ElementTree as ET
from collections.abc import Callable
from pathlib import Path

import pytest
import structlog
from openral_core import RobotDescription, ros_security
from openral_core.exceptions import ROSConfigError
from openral_core.ros_security import (
    DEFAULT_ENCLAVE,
    HAL_ENCLAVE,
    KERNEL_ENCLAVE,
    LAUNCH_ENCLAVE,
    OPENRAL_ENCLAVES,
    OPERATOR_ENCLAVE,
    base_command_topics,
    default_operator_enclave,
    keystore_in_use,
    render_sros2_policy,
    require_secure_ros_graph,
    running_robot_security,
    unprotected_command_topics,
)

from tests.unit.conftest import skip_without_sros2, visible

_REPO = Path(__file__).resolve().parents[2]


def _denied(policy: str, enclave: str, group: str, right: str) -> set[str]:
    """Names under ``<group right="DENY">`` in ``enclave``'s profile."""
    root = ET.fromstring(policy)
    for node in root.iter("enclave"):
        if node.get("path") == enclave:
            return {
                item.text or ""
                for element in node.iter(group)
                if element.get(right) == "DENY"
                for item in element
            }
    raise AssertionError(f"no enclave {enclave}")


def test_every_openral_enclave_is_in_the_policy() -> None:
    root = ET.fromstring(render_sros2_policy({}))
    assert [e.get("path") for e in root.iter("enclave")] == list(OPENRAL_ENCLAVES)


def test_the_manifest_command_and_state_topics_join_the_denials() -> None:
    """Galaxea A1's vendor topics break the ros2_control naming conventions."""
    robot = RobotDescription.from_yaml(str(_REPO / "robots" / "galaxea_a1" / "robot.yaml"))
    policy = render_sros2_policy(robot.onboard_compute)
    denied = _denied(policy, DEFAULT_ENCLAVE, "topics", "publish")
    assert {
        "/arm_joint_target_position",
        "/gripper_position_control_host",
        "/joint_states_host",
    } <= denied
    assert "/arm_joint_target_position" not in _denied(policy, KERNEL_ENCLAVE, "topics", "publish")


def test_only_the_hal_may_publish_a_bases_checked_twist() -> None:
    """A base part's ``cmd_vel_topic`` drives the platform after the kernel; nothing checks it."""
    raw = RobotDescription.from_yaml(
        str(_REPO / "robots" / "openamrobot_v2" / "robot.yaml")
    ).model_dump(mode="json")
    (base,) = [p for p in raw["hal"]["parameters"]["defaults"]["parts"] if "Base" in p["entry"]]
    base["params"]["cmd_vel_topic"] = "platform/checked_twist"
    robot = RobotDescription.model_validate(raw)
    policy = render_sros2_policy(robot.onboard_compute, base_topics=base_command_topics(robot))
    for enclave in OPENRAL_ENCLAVES:
        may_publish = "/platform/checked_twist" not in _denied(policy, enclave, "topics", "publish")
        assert may_publish == (enclave in (HAL_ENCLAVE, KERNEL_ENCLAVE)), enclave


def test_a_base_topic_of_the_hal_itself_is_protected_too() -> None:
    """A HAL that is one base takes the parameter without a ``parts`` list."""
    raw = RobotDescription.from_yaml(
        str(_REPO / "robots" / "openamrobot_v2" / "robot.yaml")
    ).model_dump(mode="json")
    raw["hal"]["parameters"]["defaults"] = {"cmd_vel_topic": "/base/twist"}
    assert base_command_topics(RobotDescription.model_validate(raw)) == ["/base/twist"]
    for private in ("~/twist", "{node}/twist"):  # ROS puts the HAL's own name there
        raw["hal"]["parameters"]["defaults"] = {"cmd_vel_topic": private}
        with pytest.raises(ROSConfigError, match="depends on the name of the node"):
            base_command_topics(RobotDescription.model_validate(raw))


def test_a_keystore_older_than_the_twist_rule_is_named(
    sros2_env: Callable[[str], dict[str, str]],
) -> None:
    env = sros2_env("23")  # its policy knows no base topic
    assert unprotected_command_topics(env, ["/platform/checked_twist"]) == [
        "/platform/checked_twist"
    ]
    assert unprotected_command_topics(env, ["/openral/safe_action"]) == []
    assert unprotected_command_topics(env, ["/base/commands"]) == []  # by the rule "rt/*/commands"
    assert unprotected_command_topics({**env, "ROS_SECURITY_ENABLE": "false"}, ["/x"]) == []
    env["ROS_SECURITY_KEYSTORE"] = "/nowhere"
    with pytest.raises(ROSConfigError, match="cannot read"):
        unprotected_command_topics(env, ["/x"])


def test_only_the_kernel_may_serve_the_estop_reset() -> None:
    """A fake server's success would make `openral estop reset` unlatch the HAL early."""
    policy = render_sros2_policy({})
    for enclave in OPENRAL_ENCLAVES:
        served = "/openral/estop_reset" not in _denied(policy, enclave, "services", "reply")
        assert served == (enclave == KERNEL_ENCLAVE), enclave


def test_only_the_launch_reconfigures_the_skill_runner() -> None:
    """Its parameters hold the real-robot gates; the launch configures it."""
    policy = render_sros2_policy({})
    for enclave in OPENRAL_ENCLAVES:
        requests = _denied(policy, enclave, "services", "request")
        for service in ("change_state", "set_parameters", "set_parameters_atomically"):
            allowed = f"/openral_skill_runner/{service}" not in requests
            assert allowed == (enclave in (KERNEL_ENCLAVE, LAUNCH_ENCLAVE)), (enclave, service)


def test_only_the_operator_jogs_and_only_the_kernel_serves_the_jog() -> None:
    """#847: jog_start clears the latch like a reset; a jog step moves the arm."""
    policy = render_sros2_policy({})
    for enclave in OPENRAL_ENCLAVES:
        replies = _denied(policy, enclave, "services", "reply")
        for service in ("/openral/jog_start", "/openral/jog_stop"):
            assert (service not in replies) == (enclave == KERNEL_ENCLAVE), (enclave, service)
        may_step = "/openral/jog_step" not in _denied(policy, enclave, "topics", "publish")
        assert may_step == (enclave in (KERNEL_ENCLAVE, OPERATOR_ENCLAVE)), enclave
    for enclave in (HAL_ENCLAVE, DEFAULT_ENCLAVE):
        requests = _denied(policy, enclave, "services", "request")
        assert {"/openral/jog_start", "/openral/jog_stop"} <= requests, enclave
    operator_requests = _denied(policy, OPERATOR_ENCLAVE, "services", "request")
    assert "/openral/jog_start" not in operator_requests


def test_the_operator_keeps_the_g1_blend_in_and_nothing_else_on_the_safety_nodes() -> None:
    requests = _denied(render_sros2_policy({}), OPERATOR_ENCLAVE, "services", "request")
    assert "/safety_controller/set_parameters" not in requests
    assert "/safety_controller/change_state" in requests
    assert "/openral_safety_kernel/set_parameters" in requests


def test_a_non_numeric_domain_is_a_typed_refusal(tmp_path: Path) -> None:
    env = {
        "ROS_SECURITY_ENABLE": "true",
        "ROS_SECURITY_STRATEGY": "Enforce",
        "ROS_SECURITY_KEYSTORE": str(tmp_path),
        "ROS_DOMAIN_ID": "4 3",
    }
    with pytest.raises(ROSConfigError):
        require_secure_ros_graph(env)


def test_a_non_numeric_domain_is_refused_with_a_real_keystore(
    sros2_env: Callable[[str], dict[str, str]],
) -> None:
    with pytest.raises(ROSConfigError, match="not a domain number"):
        require_secure_ros_graph({**sros2_env("23"), "ROS_DOMAIN_ID": "abc"})


def test_a_keystore_from_before_the_skill_runner_was_protected_works_with_a_warning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from openral_cli.security import generate_keystore

    skip_without_sros2()
    protected = tuple(n for n in ros_security._PROTECTED_NODES if n != "openral_skill_runner")
    env = {"ROS_SECURITY_ENABLE": "true", "ROS_SECURITY_STRATEGY": "Enforce", "ROS_DOMAIN_ID": "33"}
    for name in ("new", "old"):
        if name == "old":
            monkeypatch.setattr(ros_security, "_PROTECTED_NODES", protected)
        generate_keystore(render_sros2_policy({}), tmp_path / name, domain="33")
        with structlog.testing.capture_logs() as logs:
            require_secure_ros_graph({**env, "ROS_SECURITY_KEYSTORE": str(tmp_path / name)})
        events = [log["event"] for log in logs]
        assert events == (["ros_security.keystore_outdated"] if name == "old" else [])


def test_an_exported_enclave_wins_over_the_operator_default() -> None:
    env = {"ROS_SECURITY_ENABLE": "true", "ROS_SECURITY_ENCLAVE_OVERRIDE": "/openral/hal"}
    default_operator_enclave(env)
    assert env["ROS_SECURITY_ENCLAVE_OVERRIDE"] == "/openral/hal"
    unsecured: dict[str, str] = {}
    default_operator_enclave(unsecured)
    assert unsecured == {}


@pytest.mark.parametrize(
    "runs", ["here", "without its kernel", "in a container", "as another user"]
)
def test_force_does_not_replace_the_keystore_of_a_running_robot(runs: str, tmp_path: Path) -> None:
    """New commands would get the new keys, which the running kernel does not trust.

    In a container the keystore is mounted at another path; another user's is not readable.
    """
    from openral_cli.main import app
    from typer.testing import CliRunner

    skip_without_sros2()
    keystore = tmp_path / "openarm"
    args = ["security", "init", "openarm", "--keystore", str(keystore), "--domain-id", "43"]
    assert CliRunner().invoke(app, args).exit_code == 0
    before = (keystore / "enclaves" / "cert.pem").read_bytes()
    env = {
        **os.environ,
        "ROS_SECURITY_ENABLE": "true",
        "ROS_SECURITY_KEYSTORE": "openarm",
        "ROS_SECURITY_ENCLAVE_OVERRIDE": KERNEL_ENCLAVE,
    }
    if runs == "without its kernel":  # the HAL drives the motors, and also needs these keys
        env["ROS_SECURITY_ENCLAVE_OVERRIDE"] = HAL_ENCLAVE
    if runs in ("here", "without its kernel"):
        kernel = visible(subprocess.Popen(["sleep", "60"], env=env, cwd=tmp_path))
    elif runs == "as another user":
        if os.getuid() != 0:
            pytest.skip("starts a process of another user")
        kernel = visible(
            subprocess.Popen(
                ["/x/safety_kernel_node", "60"], executable="/usr/bin/sleep", user=65534
            )
        )
    else:
        if subprocess.run(["unshare", "-rm", "true"], capture_output=True, check=False).returncode:
            pytest.skip("lacks the Linux rights for a user and mount namespace")
        (tmp_path / "keys").mkdir()
        inside = f"mount --bind {keystore} {tmp_path}/keys && echo up && exec sleep 60"
        kernel = subprocess.Popen(
            ["unshare", "-rm", "sh", "-c", inside],
            env={**env, "ROS_SECURITY_KEYSTORE": f"{tmp_path}/keys"},
            stdout=subprocess.PIPE,
        )
        assert kernel.stdout is not None
        assert kernel.stdout.readline() == b"up\n"
    try:
        refused = CliRunner().invoke(app, [*args, "--force"])
    finally:
        kernel.kill()
        kernel.wait()
    assert refused.exit_code == 1
    assert "a running robot uses, or may use" in refused.output
    assert (keystore / "enclaves" / "cert.pem").read_bytes() == before
    assert CliRunner().invoke(app, [*args, "--force"]).exit_code == 0


def _as_nobody(check: Callable[[], bool], before: Callable[[], None] = lambda: None) -> bool:
    """``check`` in a fork without root: that user may not be able to read this interpreter."""
    shell = os.fork()
    if shell == 0:
        true = False
        try:
            before()
            os.setgroups([])
            os.setresgid(65534, 65534, 65534)
            os.setresuid(65534, 65534, 65534)
            true = check()
        finally:
            os._exit(0 if true else 3)
    return os.waitstatus_to_exitcode(os.waitpid(shell, 0)[1]) == 0


def test_a_host_that_hides_other_users_processes_gives_no_keys() -> None:
    """``/proc`` mounted with hidepid=1 refuses even their command line."""
    if os.getuid() != 0:
        pytest.skip("needs root to mount /proc")
    mount = "mount --make-rprivate / && mount -t proc -o hidepid=1 proc /proc"
    probe = ["unshare", "-m", "sh", "-c", mount]
    if subprocess.run(probe, capture_output=True, check=False).returncode:
        pytest.skip("lacks the Linux rights to mount /proc")

    def _hide() -> None:
        os.unshare(os.CLONE_NEWNS)
        subprocess.run(mount, shell=True, check=True)

    assert _as_nobody(lambda: running_robot_security("43") == {}, before=_hide)


def test_a_kernel_with_more_rights_than_the_shell_counts_as_running() -> None:
    """Linux then refuses its environment to its own user, e.g. with CAP_SYS_NICE from systemd."""
    if os.getuid() != 0 or shutil.which("setpriv") is None:
        pytest.skip("needs root and setpriv to give one process of a user more rights")
    user = ["setpriv", "--reuid", "65534", "--regid", "65534", "--clear-groups"]
    more = ["--inh-caps", "+sys_nice", "--ambient-caps", "+sys_nice"]
    if subprocess.run([*user, *more, "true"], capture_output=True, check=False).returncode:
        pytest.skip("lacks the Linux rights to give a process CAP_SYS_NICE")
    kernel = subprocess.Popen(
        [*user, *more, "bash", "-c", "echo up; exec -a /x/safety_kernel_node sleep 60"],
        stdout=subprocess.PIPE,
    )
    try:
        assert kernel.stdout is not None
        assert kernel.stdout.readline() == b"up\n"
        while b"safety_kernel_node" not in Path(f"/proc/{kernel.pid}/cmdline").read_bytes()[:30]:
            time.sleep(0.01)
        assert _as_nobody(lambda: keystore_in_use(Path("/tmp")))
    finally:
        kernel.kill()
        kernel.wait()


def test_force_regenerates_and_a_refused_init_keeps_the_keystore(tmp_path: Path) -> None:
    """`--force` swaps the new keystore in only once it is complete."""
    from openral_cli.main import app
    from typer.testing import CliRunner

    skip_without_sros2()
    keystore = tmp_path / "openarm"
    runner = CliRunner()
    args = ["security", "init", "openarm", "--keystore", str(keystore), "--domain-id", "43"]
    first = runner.invoke(app, args)
    assert first.exit_code == 0, first.output
    old_cert = (keystore / "enclaves" / "cert.pem").read_bytes()

    refused = runner.invoke(app, args)
    assert refused.exit_code == 1
    assert (keystore / "enclaves" / "cert.pem").read_bytes() == old_cert

    forced = runner.invoke(app, [*args, "--force"])
    assert forced.exit_code == 0, forced.output
    assert (keystore / "enclaves" / "cert.pem").read_bytes() != old_cert
    assert not (tmp_path / ".openarm.new").exists()
    require_secure_ros_graph(
        {
            "ROS_SECURITY_ENABLE": "true",
            "ROS_SECURITY_STRATEGY": "Enforce",
            "ROS_SECURITY_KEYSTORE": str(keystore),
            "ROS_DOMAIN_ID": "43",
        }
    )


def test_init_works_with_the_cryptography_openral_installs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """ros2 finds the venv's newer cryptography when a venv is on PYTHONPATH; sros2 then
    failed with "curve must be an EllipticCurve instance"."""
    import cryptography
    from openral_cli.security import generate_keystore

    skip_without_sros2()
    ours = Path(cryptography.__file__).parents[1]
    monkeypatch.setenv("PYTHONPATH", f"{ours}{os.pathsep}{os.environ.get('PYTHONPATH', '')}")
    keystore = tmp_path / "keystore"
    generate_keystore(render_sros2_policy({}), keystore, domain="43")
    assert require_secure_ros_graph(_secured(keystore, "43")) == keystore


def test_without_cryptography_the_missing_ros2_part_is_named() -> None:
    """cryptography comes with sros2; its absence must not hide what ros2 says itself."""
    import sys

    from openral_cli.security import _ROS2_WITH_CURVE_FIX

    done = subprocess.run(  # -S: a Python without any installed package
        [sys.executable, "-S", "-E", "-c", _ROS2_WITH_CURVE_FIX, "security"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert "No module named 'ros2cli'" in done.stderr, done.stderr


def test_init_names_the_missing_openssl_before_it_makes_a_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import shutil

    from openral_cli.security import generate_keystore

    skip_without_sros2()
    only_ros2 = tmp_path / "bin"
    only_ros2.mkdir()
    (only_ros2 / "ros2").symlink_to(str(shutil.which("ros2")))
    monkeypatch.setenv("PATH", str(only_ros2))
    with pytest.raises(ROSConfigError, match="apt install openssl"):
        generate_keystore(render_sros2_policy({}), tmp_path / "keystore", domain="43")
    assert not (tmp_path / "keystore").exists()


def test_init_of_an_unknown_robot_is_one_line() -> None:
    from openral_cli.main import app
    from typer.testing import CliRunner

    result = CliRunner().invoke(app, ["security", "init", "no_such_robot"])
    assert result.exit_code == 1
    assert "openral security init: robot manifest for 'no_such_robot' not found" in result.output


def _secured(keystore: Path, domain: str) -> dict[str, str]:
    return {
        "ROS_SECURITY_ENABLE": "true",
        "ROS_SECURITY_STRATEGY": "Enforce",
        "ROS_SECURITY_KEYSTORE": str(keystore),
        "ROS_DOMAIN_ID": domain,
    }


def test_the_domain_is_read_from_the_signed_governance(
    sros2_env: Callable[[str], dict[str, str]],
) -> None:
    """DDS loads governance.p7s; an edited governance.xml must not change the answer."""
    env = sros2_env("31")
    keystore = Path(env["ROS_SECURITY_KEYSTORE"])
    unsigned = keystore / "enclaves" / "governance.xml"
    original = unsigned.read_text()
    unsigned.write_text(original.replace("<id>31</id>", "<id>32</id>"))
    try:
        with pytest.raises(ROSConfigError, match="not ROS_DOMAIN_ID=32"):
            require_secure_ros_graph(_secured(keystore, "32"))
        require_secure_ros_graph(_secured(keystore, "31"))
    finally:
        unsigned.write_text(original)


def test_an_allow_everything_keystore_is_refused(tmp_path: Path) -> None:
    """`ros2 security create_enclave` signs allow-all permissions: valid, but not a policy."""
    from openral_cli.security import _require_tools, _ros2_command

    skip_without_sros2()
    ros2 = _ros2_command(_require_tools())
    keystore = tmp_path / "plain"
    env = {**os.environ, "ROS_DOMAIN_ID": "33"}
    subprocess.run(
        [*ros2, "security", "create_keystore", str(keystore)],
        env=env,
        capture_output=True,
        check=True,
    )
    for enclave in OPENRAL_ENCLAVES:
        subprocess.run(
            [*ros2, "security", "create_enclave", str(keystore), enclave],
            env=env,
            capture_output=True,
            check=True,
        )
    with pytest.raises(ROSConfigError, match="not an OpenRAL policy"):
        require_secure_ros_graph(_secured(keystore, "33"))
