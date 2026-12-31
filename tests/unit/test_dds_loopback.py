# SPDX-License-Identifier: Apache-2.0
"""A host-only ROS graph is bound to loopback, whatever DDS setup the operator already has."""

from __future__ import annotations

import shlex
import socket
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest
from openral_cli._cyclone import CYCLONE_CONFIG, apply_cyclone_config
from openral_cli._dds_scope import confine_real_scope, confine_sim_scope, join_robot_scope
from openral_cli.deploy_sim import FASTDDS_LARGE_DATA_PROFILE, apply_fastdds_large_data_profile
from openral_cli.main import app
from openral_core.dds_loopback import (
    FASTDDS_HOST_ONLY_PROFILE,
    bind_host_only_graph,
    bind_launch_graph,
    bind_robot_graph,
    require_loopback_sockets,
    scope_prefix,
    unbind_host_only_graph,
)
from openral_core.exceptions import ROSConfigError
from openral_core.ros_graph_scope import require_host_confined_ros_scope
from typer.testing import CliRunner

_CYCLONE = "rmw_cyclonedds_cpp"
_FAST = "rmw_fastrtps_cpp"


def _host_only(rmw: str, **extra: str) -> dict[str, str]:
    return {"ROS_AUTOMATIC_DISCOVERY_RANGE": "LOCALHOST", "RMW_IMPLEMENTATION": rmw, **extra}


def _confine(env: dict[str, str]) -> None:
    confine_real_scope(env, robot_id="openarm")


@pytest.mark.parametrize("confine", [_confine, confine_sim_scope])
def test_every_deploy_scope_that_stays_on_the_host_is_bound(confine) -> None:  # type: ignore[no-untyped-def]  # reason: two plain functions
    cyclone = {"RMW_IMPLEMENTATION": _CYCLONE}
    confine(cyclone)
    assert 'NetworkInterface address="127.0.0.1"' in cyclone["CYCLONEDDS_URI"]
    fast = {"RMW_IMPLEMENTATION": _FAST}
    confine(fast)
    assert fast["FASTRTPS_DEFAULT_PROFILES_FILE"] == str(FASTDDS_HOST_ONLY_PROFILE)
    # The deploy's large-data step keeps it: the bound profile carries the same values.
    assert apply_fastdds_large_data_profile(fast) == str(FASTDDS_HOST_ONLY_PROFILE)


def test_an_unset_rmw_binds_both_vendors() -> None:
    env = {"ROS_LOCALHOST_ONLY": "1"}
    bind_host_only_graph(env)
    assert set(env) == {
        "ROS_LOCALHOST_ONLY",
        "CYCLONEDDS_URI",
        "FASTRTPS_DEFAULT_PROFILES_FILE",
        "SKIP_DEFAULT_XML_FILE",
    }
    assert unbind_host_only_graph(env)
    # OpenRAL's Cyclone settings may stay: they fit a graph over the network too.
    assert env == {"ROS_LOCALHOST_ONLY": "1", "CYCLONEDDS_URI": CYCLONE_CONFIG}


def test_a_default_profiles_file_in_the_working_directory_is_left_out_and_named(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "DEFAULT_FASTRTPS_PROFILES.xml").write_text("<profiles/>")
    env = _host_only(_FAST)
    bind_host_only_graph(env)
    assert env["SKIP_DEFAULT_XML_FILE"] == "1"
    said = capsys.readouterr()
    assert str(tmp_path / "DEFAULT_FASTRTPS_PROFILES.xml") in said.err
    assert not said.out  # `openral deploy env`'s output is evaluated by a shell
    assert not bind_host_only_graph(env)
    assert not capsys.readouterr().err


def test_a_terminal_with_only_the_two_exports_is_bound_by_every_operator_command() -> None:
    """The exports a deploy used to print: without the binding, Cyclone reaches nobody."""
    env = _host_only(_CYCLONE, ROS_DOMAIN_ID="43")
    join_robot_scope(env, robot_id=None)
    deploy = {"RMW_IMPLEMENTATION": _CYCLONE}
    _confine(deploy)
    assert env["CYCLONEDDS_URI"] == deploy["CYCLONEDDS_URI"]


def test_a_networked_graph_is_not_bound_and_drops_an_older_binding() -> None:
    env = _host_only(_CYCLONE)
    bind_host_only_graph(env)
    env.update(ROS_AUTOMATIC_DISCOVERY_RANGE="SUBNET", OPENRAL_ALLOW_NETWORK_ROS="1")
    assert bind_host_only_graph(env)
    assert env["CYCLONEDDS_URI"] == CYCLONE_CONFIG


@pytest.mark.parametrize("rmw", [_CYCLONE, _FAST])
def test_a_stop_source_drops_an_old_binding_on_a_graph_that_reaches_other_hosts(rmw: str) -> None:
    """As left by an earlier `deploy env`. With it the stop would never leave this host."""
    env = _host_only(rmw)
    bind_host_only_graph(env)
    del env["ROS_AUTOMATIC_DISCOVERY_RANGE"]
    env.update(ROS_STATIC_PEERS="192.0.2.7", OPENRAL_ALLOW_NETWORK_ROS="1")
    assert bind_robot_graph(env)
    assert "127.0.0.1" not in env.get("CYCLONEDDS_URI", "")
    assert "FASTRTPS_DEFAULT_PROFILES_FILE" not in env and "SKIP_DEFAULT_XML_FILE" not in env


@pytest.mark.parametrize("sourced", [{}, {"ROS_AUTOMATIC_DISCOVERY_RANGE": "LOCALHOST"}])
def test_a_process_started_by_hand_gets_room_beside_a_large_deploy(sourced: dict[str, str]) -> None:
    """Cyclone's own limit is 32 programs: a stop source started 33rd would not run."""
    env = {"RMW_IMPLEMENTATION": _CYCLONE, **sourced}
    bind_robot_graph(env)
    assert "<MaxAutoParticipantIndex>99<" in env["CYCLONEDDS_URI"]
    deploy = {"RMW_IMPLEMENTATION": _CYCLONE}
    _confine(deploy)
    apply_cyclone_config(deploy)
    assert env["CYCLONEDDS_URI"] == deploy["CYCLONEDDS_URI"], "or its launch would bind again"


def test_a_dds_file_that_is_not_utf8_does_not_end_a_stop_source(tmp_path: Path) -> None:
    own = tmp_path / "site.xml"
    text = "<CycloneDDS><Domain><!-- \xe9 -->{}</Domain></CycloneDDS>"
    own.write_bytes(text.format("").encode("latin-1"))
    env = {"RMW_IMPLEMENTATION": _CYCLONE, "CYCLONEDDS_URI": f"file://{own}"}
    assert bind_robot_graph(env)
    assert "127.0.0.1" in env["CYCLONEDDS_URI"]
    own.write_bytes(text.format("<Discovery><Peers/></Discovery>").encode("latin-1"))
    with pytest.raises(ROSConfigError, match="lists remote peers"):
        require_host_confined_ros_scope(env)
    own.write_text('<?xml version="1.0" encoding="utf-32"?><profiles/>')
    fast = {"RMW_IMPLEMENTATION": _FAST, "FASTRTPS_DEFAULT_PROFILES_FILE": str(own)}
    with pytest.raises(ROSConfigError, match="cannot be read"):
        bind_robot_graph(fast)


def test_a_binding_from_before_a_reboot_is_renewed() -> None:
    env = _host_only(_CYCLONE)
    bind_host_only_graph(env)
    now = env["CYCLONEDDS_URI"]
    tag = now.partition("<Tag>")[2].partition("</Tag>")[0]
    assert tag.startswith("openral-")
    env["CYCLONEDDS_URI"] = now.replace(tag, "openral-0123456789abcdef")
    bind_host_only_graph(env)
    assert env["CYCLONEDDS_URI"] == now


def test_an_operators_cyclone_config_is_kept_and_extended(tmp_path: Path) -> None:
    own = tmp_path / "cyclone.xml"
    own.write_text(
        "<CycloneDDS><Domain><!-- <Interfaces> left at the default --><Internal>"
        '<SocketReceiveBufferSize min="10MB"/></Internal></Domain></CycloneDDS>'
    )
    for uri in (f"file://{own}", own.read_text()):
        env = _host_only(_CYCLONE, CYCLONEDDS_URI=uri)
        bind_host_only_graph(env)
        assert env["CYCLONEDDS_URI"].startswith(uri + ",<CycloneDDS>")
        assert '"127.0.0.1"' in env["CYCLONEDDS_URI"]
        assert not bind_host_only_graph(env)
        assert unbind_host_only_graph(env)
        assert env["CYCLONEDDS_URI"] == uri


@pytest.mark.parametrize(
    "general",
    [
        '<Interfaces><NetworkInterface name="eth0"/></Interfaces>',
        '<Interfaces><NetworkInterface name="lo"/><NetworkInterface name="eth0"/></Interfaces>',
        '<Interfaces><NetworkInterface autodetermine="true"/></Interfaces>',
        "<NetworkInterfaceAddress>eth0</NetworkInterfaceAddress>",
    ],
)
def test_a_cyclone_config_on_a_network_interface_is_refused_by_name(general: str) -> None:
    uri = f"<CycloneDDS><Domain><General>{general}</General></Domain></CycloneDDS>"
    env = {"RMW_IMPLEMENTATION": _CYCLONE, "CYCLONEDDS_URI": uri}
    with pytest.raises(ROSConfigError, match=r"this host only. Remove <Interfaces>"):
        confine_real_scope(env, robot_id="openarm")
    assert env == {"RMW_IMPLEMENTATION": _CYCLONE, "CYCLONEDDS_URI": uri}


def test_a_cyclone_config_already_on_loopback_gets_only_the_tag() -> None:
    uri = (
        '<CycloneDDS><Domain><General><Interfaces><NetworkInterface name="lo"/></Interfaces>'
        "</General></Domain></CycloneDDS>"
    )
    env = _host_only(_CYCLONE, CYCLONEDDS_URI=uri)
    bind_host_only_graph(env)
    added = env["CYCLONEDDS_URI"].removeprefix(uri)
    assert "<Tag>openral-" in added and "NetworkInterface" not in added


@pytest.mark.parametrize("empty", ["<Tag></Tag>", "<Tag> </Tag>", "<Tag/>"])
def test_an_operators_empty_cyclone_tag_gets_ours(empty: str) -> None:
    """Empty is Cyclone's default, as a copy of its full configuration has it."""
    uri = f"<CycloneDDS><Domain><Discovery>{empty}</Discovery></Domain></CycloneDDS>"
    env = _host_only(_CYCLONE, CYCLONEDDS_URI=uri)
    bind_host_only_graph(env)
    assert "<Tag>openral-" in env["CYCLONEDDS_URI"].removeprefix(uri)
    own = _host_only(_CYCLONE, CYCLONEDDS_URI=uri.replace(empty, "<Tag>site</Tag>"))
    bind_host_only_graph(own)
    assert "openral-" not in own["CYCLONEDDS_URI"]


def test_an_operators_unbound_fastdds_profile_is_refused_and_a_bound_one_kept(
    tmp_path: Path,
) -> None:
    own = tmp_path / "site_fastdds.xml"
    own.write_text(FASTDDS_LARGE_DATA_PROFILE.read_text())
    env = _host_only(_FAST, FASTRTPS_DEFAULT_PROFILES_FILE=str(own), SKIP_DEFAULT_XML_FILE="1")
    with pytest.raises(ROSConfigError, match=r"openral_udpv4 listens on every interface"):
        bind_host_only_graph(env)
    assert env["FASTRTPS_DEFAULT_PROFILES_FILE"] == str(own)
    own.write_text(FASTDDS_HOST_ONLY_PROFILE.read_text())
    assert not bind_host_only_graph(env)
    own.write_text("<profiles/>")
    with pytest.raises(ROSConfigError, match="no default participant profile"):
        bind_host_only_graph(env)


@pytest.mark.parametrize(
    ("allowed", "refused_for"),
    [
        ("<interface>lo</interface>", None),
        ("<address>127.0.0.1</address><interface>lo</interface>", None),
        ("<address>127.0.0.1</address><interface>eth0</interface>", "<interface>eth0"),
        ("<interface>127.0.0.1</interface><address>10.0.0.5</address>", "<address>10.0.0.5"),
        ("<address>127.0.0.1</address><netmask>lo</netmask>", "<netmask>lo"),
        ("", "every interface"),
    ],
)
def test_every_entry_of_an_operators_white_list_counts(
    allowed: str, refused_for: str | None, tmp_path: Path
) -> None:
    own = tmp_path / "site.xml"
    own.write_text(
        FASTDDS_HOST_ONLY_PROFILE.read_text().replace("<address>127.0.0.1</address>", allowed)
    )
    env = _host_only(_FAST, FASTRTPS_DEFAULT_PROFILES_FILE=str(own))
    if refused_for is None:
        bind_host_only_graph(env)
        assert env["FASTRTPS_DEFAULT_PROFILES_FILE"] == str(own)
        return
    with pytest.raises(ROSConfigError, match=refused_for):
        bind_host_only_graph(env)


def test_a_lone_sending_socket_among_the_dds_ports_is_not_an_open_robot() -> None:
    """Its port is random. On domains from 101 up it falls among the DDS ports now and then."""
    domain = "231"
    port = 7400 + 250 * int(domain) + 234
    env = {"ROS_AUTOMATIC_DISCOVERY_RANGE": "LOCALHOST", "ROS_DOMAIN_ID": domain}
    with (
        socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sending,
        socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as second,
    ):
        sending.bind(("", port))
        require_loopback_sockets(env, rmw=_FAST)
        second.bind(("127.0.0.1", port + 1))  # now it is a pair, as DDS listens
        with pytest.raises(ROSConfigError, match=r"receives on 0\.0\.0\.0"):
            require_loopback_sockets(env, rmw=_FAST)


def test_a_vendor_link_on_loopback_does_not_vouch_for_an_open_cyclone() -> None:
    """Cyclone sends from the network address here, and another library from 127.0.0.1."""
    env = _host_only(_CYCLONE, ROS_DOMAIN_ID="231")
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as other:
        other.bind(("127.0.0.1", 0))
        require_loopback_sockets(env, rmw=_CYCLONE)
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as cyclone:
            try:
                cyclone.connect(("192.0.2.7", 9))  # sends nothing, but takes its local address
            except OSError:
                pytest.skip("this computer has no network address")
            here = cyclone.getsockname()[0]
            with pytest.raises(ROSConfigError, match=f"it sends from {here}"):
                require_loopback_sockets(env, rmw=_CYCLONE, only_ros=True)
            # In a HAL it may be the SDK's link to its robot: a node of its own decides.
            with pytest.raises(ROSConfigError):
                require_loopback_sockets(env, rmw=_CYCLONE)


def test_a_launch_that_already_runs_a_node_is_refused() -> None:
    """launch_ros runs it in an rclpy context of its own. Unbound, it could not start the kernel."""
    env = _host_only(_CYCLONE, ROS_DOMAIN_ID="231")
    port = 7400 + 250 * 231 + 10
    with (
        socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as one,
        socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as two,
    ):
        one.bind(("", port))
        two.bind(("", port + 1))
        with pytest.raises(ROSConfigError, match="a ROS node already runs in this launch"):
            bind_launch_graph(env, launch="demo")
        bind_launch_graph(env, launch="demo")  # bound before the node started: fine


@pytest.mark.parametrize("spelling", ["0256", "0xae", "174"])
def test_the_sockets_are_looked_for_on_the_domain_that_ros_reads(spelling: str) -> None:
    env = _host_only(_FAST, ROS_DOMAIN_ID=spelling)
    with (
        socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as one,
        socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as two,
    ):
        one.bind(("", 7400 + 250 * 174 + 10))
        two.bind(("", 7400 + 250 * 174 + 11))
        with pytest.raises(ROSConfigError, match=r"it receives on 0\.0\.0\.0"):
            require_loopback_sockets(env, rmw=_FAST)
    with pytest.raises(ROSConfigError, match="not a number that ROS accepts"):
        require_loopback_sockets({**env, "ROS_DOMAIN_ID": "0999"}, rmw=_FAST)


def test_shared_memory_alone_or_a_transport_defined_twice_is_not_a_binding(tmp_path: Path) -> None:
    """For the first, rmw_fastrtps adds a UDP transport of its own, on every interface."""
    shipped = FASTDDS_HOST_ONLY_PROFILE.read_text()
    own = tmp_path / "site.xml"
    env = _host_only(_FAST, FASTRTPS_DEFAULT_PROFILES_FILE=str(own))
    used = "<transport_id>openral_udpv4</transport_id>"
    last = shipped.rindex(used)
    own.write_text(shipped[:last] + shipped[last + len(used) :])
    with pytest.raises(ROSConfigError, match="has no UDPv4 transport"):
        bind_host_only_graph(env)
    own.write_text(
        shipped.replace(
            "</transport_descriptors>",
            f"<transport_descriptor>{used}<type>UDPv4</type></transport_descriptor>"
            "</transport_descriptors>",
        )
    )
    with pytest.raises(ROSConfigError, match="openral_udpv4 more than once"):
        bind_host_only_graph(env)


def test_a_fastdds_transport_setting_nobody_knows_counts_as_leaving_the_host(
    tmp_path: Path,
) -> None:
    """Fast DDS has a second list, ``<interfaces>``, and later releases may add a third."""
    own = tmp_path / "site.xml"
    own.write_text(
        FASTDDS_HOST_ONLY_PROFILE.read_text().replace(
            "<interfaceWhiteList>",
            '<interfaces><allowlist><interface name="eth0"/></allowlist></interfaces>'
            "<interfaceWhiteList>",
        )
    )
    with pytest.raises(ROSConfigError, match="has <interfaces>, which OpenRAL does not know"):
        bind_host_only_graph(_host_only(_FAST, FASTRTPS_DEFAULT_PROFILES_FILE=str(own)))


@pytest.mark.parametrize(
    "inside",
    [
        "<Discovery><Tag>site</Tag></Discovery>",
        '<General><Interfaces><NetworkInterface name="lo"/></Interfaces></General>',
    ],
)
def test_a_cyclone_binding_for_one_domain_only_is_refused(inside: str) -> None:
    """It says nothing about the robot's domain, which would run without it."""
    for_one = f'<CycloneDDS><Domain Id="5">{inside}</Domain></CycloneDDS>'
    with pytest.raises(ROSConfigError, match="<Domain Id"):
        bind_host_only_graph(_host_only(_CYCLONE, CYCLONEDDS_URI=for_one))
    env = _host_only(_CYCLONE, CYCLONEDDS_URI=for_one.replace('"5"', '"any"'))
    assert bind_host_only_graph(env)


def test_a_process_started_by_hand_is_bound_in_a_sourced_shell() -> None:
    """``setup.bash`` exports SUBNET, which is nobody's choice of the network."""
    for sourced in ({}, {"ROS_AUTOMATIC_DISCOVERY_RANGE": "SUBNET"}):
        env = {"RMW_IMPLEMENTATION": _CYCLONE, **sourced}
        assert bind_robot_graph(env)
        assert env["ROS_AUTOMATIC_DISCOVERY_RANGE"] == "LOCALHOST"
        assert "127.0.0.1" in env["CYCLONEDDS_URI"]
    chosen = {"ROS_AUTOMATIC_DISCOVERY_RANGE": "SUBNET", "OPENRAL_ALLOW_NETWORK_ROS": "1"}
    before = dict(chosen)
    assert not bind_robot_graph(chosen) and chosen == before


def test_a_process_started_by_hand_under_sros2_must_be_told_the_graph() -> None:
    """The robot may be on another computer: a guess could leave a stop source alone."""
    env = {"ROS_AUTOMATIC_DISCOVERY_RANGE": "SUBNET", "ROS_SECURITY_ENABLE": "true"}
    before = dict(env)
    with pytest.raises(ROSConfigError, match="OPENRAL_ALLOW_NETWORK_ROS=1"):
        bind_robot_graph(env)
    assert env == before
    env["ROS_AUTOMATIC_DISCOVERY_RANGE"] = "LOCALHOST"
    assert bind_robot_graph(env)


def test_the_shipped_large_data_profile_is_replaced_by_its_bound_twin() -> None:
    """The docs tell a hand-started driver to export it."""
    env = _host_only(_FAST, FASTRTPS_DEFAULT_PROFILES_FILE=str(FASTDDS_LARGE_DATA_PROFILE))
    bind_host_only_graph(env)
    assert env["FASTRTPS_DEFAULT_PROFILES_FILE"] == str(FASTDDS_HOST_ONLY_PROFILE)


def test_an_operators_bound_profile_with_a_name_of_ours_is_kept(tmp_path: Path) -> None:
    own = tmp_path / FASTDDS_HOST_ONLY_PROFILE.name
    own.write_text(FASTDDS_HOST_ONLY_PROFILE.read_text() + "<!-- this site -->\n")
    env = _host_only(_FAST, FASTRTPS_DEFAULT_PROFILES_FILE=str(own))
    bind_host_only_graph(env)
    assert env["FASTRTPS_DEFAULT_PROFILES_FILE"] == str(own)
    assert f"FASTRTPS_DEFAULT_PROFILES_FILE={own} " in scope_prefix(env)
    ours = _host_only(_FAST)
    bind_host_only_graph(ours)
    assert "FASTRTPS_DEFAULT_PROFILES_FILE" not in scope_prefix(ours)


def test_the_bound_profile_is_the_large_data_profile_plus_the_white_list() -> None:
    def canonical(path: Path, *, drop: str = "") -> str:
        root = ET.parse(path).getroot()
        dropped = 0
        for parent in list(root.iter()):
            for child in list(parent):
                if drop and child.tag.endswith(drop):
                    assert [a.text for a in child] == ["127.0.0.1"]
                    parent.remove(child)
                    dropped += 1
        assert dropped == bool(drop)
        return ET.canonicalize(ET.tostring(root), strip_text=True)

    assert canonical(FASTDDS_HOST_ONLY_PROFILE, drop="interfaceWhiteList") == canonical(
        FASTDDS_LARGE_DATA_PROFILE
    )


def test_an_rmw_that_cannot_be_bound_is_refused() -> None:
    with pytest.raises(ROSConfigError, match="binds only Cyclone DDS and Fast DDS"):
        bind_host_only_graph(_host_only("rmw_connextdds"))


def test_deploy_env_prints_what_a_ros2_terminal_needs() -> None:
    deploy = {"RMW_IMPLEMENTATION": _CYCLONE}
    _confine(deploy)
    apply_cyclone_config(deploy)
    clean = dict.fromkeys(
        ("ROS_DOMAIN_ID", "ROS_AUTOMATIC_DISCOVERY_RANGE", "ROS_LOCALHOST_ONLY",
         "ROS_STATIC_PEERS", "CYCLONEDDS_URI", "FASTRTPS_DEFAULT_PROFILES_FILE")
    )  # fmt: skip
    result = CliRunner().invoke(
        app, ["deploy", "env", "--robot", "openarm"], env={**clean, "RMW_IMPLEMENTATION": _CYCLONE}
    )
    assert result.exit_code == 0, result.output
    shell = subprocess.run(
        ["bash", "-c", f"eval {shlex.quote(result.stdout)}; "
         'printf "%s\\n" "$ROS_DOMAIN_ID" "$ROS_AUTOMATIC_DISCOVERY_RANGE" "$CYCLONEDDS_URI"'],
        env={"PATH": "/usr/bin:/bin"}, capture_output=True, text=True, check=True,
    )  # fmt: skip
    assert shell.stdout.splitlines() == [
        deploy[k] for k in ("ROS_DOMAIN_ID", "ROS_AUTOMATIC_DISCOVERY_RANGE", "CYCLONEDDS_URI")
    ]


def test_deploy_env_says_when_an_exported_domain_is_not_the_robots() -> None:
    """After `deploy env --robot openarm`, the same for another robot kept openarm's domain."""
    result = CliRunner().invoke(
        app,
        ["deploy", "env", "--robot", "so101_follower"],
        env={"ROS_DOMAIN_ID": "43", "ROS_AUTOMATIC_DISCOVERY_RANGE": "LOCALHOST"},
    )
    assert "ROS_DOMAIN_ID=43" in result.stdout
    assert "overrides robot 'so101_follower'" in result.stderr
    assert "unset ROS_DOMAIN_ID" in result.stderr


@pytest.mark.parametrize(("domain", "warned"), [("43", True), ("0x4d", False)])
def test_deploy_env_for_the_simulation_says_when_it_is_not_there(domain: str, warned: bool) -> None:
    """A terminal that joined a robot stays there: its next `ros2 topic pub` would drive the arm."""
    env = {"ROS_DOMAIN_ID": domain, "ROS_AUTOMATIC_DISCOVERY_RANGE": "LOCALHOST"}
    result = CliRunner().invoke(app, ["deploy", "env"], env=env)
    assert f"ROS_DOMAIN_ID={domain}" in result.stdout
    assert ("may be a real robot's" in result.stderr) is warned
    assert ("unset ROS_DOMAIN_ID" in result.stderr) is warned


def test_deploy_env_prints_everything_the_binding_sets() -> None:
    from openral_cli.deploy_sim import scope_exports

    env = {"ROS_LOCALHOST_ONLY": "1"}
    bind_host_only_graph(env)
    printed = scope_exports(env)
    assert all(f"{name}=" in printed for name in env)


def _in_a_shell(printed: str, name: str, **shell: str) -> str:
    done = subprocess.run(
        ["bash", "-c", f'eval {shlex.quote(printed)}; printf "%s" "${{{name}-unset}}"'],
        env={"PATH": "/usr/bin:/bin", **shell}, capture_output=True, text=True, check=True,
    )  # fmt: skip
    return done.stdout


def test_deploy_env_carries_the_opt_in_and_drops_an_old_binding() -> None:
    """For a graph over the network: with either wrong, that terminal's stop stays at home."""
    old = _host_only(_FAST, CYCLONEDDS_URI="", ROS_DOMAIN_ID="31")
    bind_host_only_graph(old)
    shell = {**old, "ROS_STATIC_PEERS": "192.0.2.7", "OPENRAL_ALLOW_NETWORK_ROS": "1"}
    clean = {"ROS_LOCALHOST_ONLY": None, "ROS_SECURITY_ENABLE": None}
    result = CliRunner().invoke(app, ["deploy", "env"], env={**clean, **shell})
    assert result.exit_code == 0, result.output
    printed = result.stdout
    for name in ("FASTRTPS_DEFAULT_PROFILES_FILE", "SKIP_DEFAULT_XML_FILE"):
        assert _in_a_shell(printed, name, **old) == "unset"
    assert _in_a_shell(printed, "OPENRAL_ALLOW_NETWORK_ROS", **old) == "1"
    bound = _host_only(_FAST)
    bind_host_only_graph(bound)
    from openral_cli.deploy_sim import scope_exports

    assert scope_exports(bound, bound).startswith("export ")
    assert "OPENRAL_ALLOW_NETWORK_ROS" not in scope_exports(bound, bound)


def test_a_printed_command_carries_the_operators_own_cyclone_config() -> None:
    """A robot with its own <Tag> hears only who has the same."""
    own = "<CycloneDDS><Domain><Discovery><Tag>site a</Tag></Discovery></Domain></CycloneDDS>"
    env = _host_only(_CYCLONE, CYCLONEDDS_URI=own)
    bind_host_only_graph(env)
    printed = f"export {scope_prefix(env)}"
    assert _in_a_shell(printed, "CYCLONEDDS_URI") == own
    ours = _host_only(_CYCLONE)
    bind_host_only_graph(ours)
    assert "CYCLONEDDS_URI" not in scope_prefix(ours)


def test_a_printed_command_carries_the_discovery_server_and_the_operators_profile() -> None:
    """Without the server the command would bind itself to this host and miss the robot."""
    env = _host_only(
        _FAST, ROS_DISCOVERY_SERVER="10.0.0.2:11811", FASTRTPS_DEFAULT_PROFILES_FILE="/etc/site.xml"
    )
    printed = f"export {scope_prefix(env)}"
    assert _in_a_shell(printed, "ROS_DISCOVERY_SERVER") == "10.0.0.2:11811"
    assert _in_a_shell(printed, "FASTRTPS_DEFAULT_PROFILES_FILE") == "/etc/site.xml"
    assert _in_a_shell(printed, "OPENRAL_ALLOW_NETWORK_ROS") == "1"


def test_a_refused_scope_leaves_the_environment_as_it_was() -> None:
    env = {"RMW_IMPLEMENTATION": "rmw_connextdds", "ROS_SECURITY_ENABLE": "false"}
    before = dict(env)
    for robot in (None, "openarm"):
        with pytest.raises(ROSConfigError):
            join_robot_scope(env, robot_id=robot)
        assert env == before


def test_a_hand_run_launch_binds_and_says_what_other_terminals_need(
    capsys: pytest.CaptureFixture[str],
) -> None:
    env = _host_only(_CYCLONE, ROS_DOMAIN_ID="31")
    bind_launch_graph(env, launch="deploy_e2e")
    assert "127.0.0.1" in env["CYCLONEDDS_URI"]
    said = capsys.readouterr().out
    assert f'eval "$(ROS_DOMAIN_ID=31 RMW_IMPLEMENTATION={_CYCLONE} openral deploy env)"' in said
    assert f"a terminal: ROS_DOMAIN_ID=31 RMW_IMPLEMENTATION={_CYCLONE} openral estop\n" in said
    bind_launch_graph(env, launch="deploy_e2e")  # under `openral deploy` it is bound already
    assert capsys.readouterr().out == ""


def test_a_bound_scope_with_the_operators_own_file_is_still_host_only(tmp_path: Path) -> None:
    """The launch re-checks the env the deploy bound; a path and inline XML mix in one variable."""
    own = tmp_path / "cyclone.xml"
    own.write_text("<CycloneDDS><Domain/></CycloneDDS>")
    env = {"RMW_IMPLEMENTATION": _CYCLONE, "CYCLONEDDS_URI": str(own)}
    _confine(env)
    assert require_host_confined_ros_scope(env) is None
    own.write_text("<CycloneDDS><Domain><Discovery><Peers/></Discovery></Domain></CycloneDDS>")
    with pytest.raises(ROSConfigError, match="lists remote peers"):
        require_host_confined_ros_scope(env)
