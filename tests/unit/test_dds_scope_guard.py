# SPDX-License-Identifier: Apache-2.0
"""A simulation and a real robot must not end up on one ROS graph.

On 2026-09-05 they did (#227): `openral deploy sim` set no DDS scope, so it
inherited an unset `ROS_DOMAIN_ID` (domain 0, subnet-wide multicast discovery)
and joined a live bimanual OpenArm's graph on another host. `/joint_states` got
two publishers, the sim's state assembler read `openarm_left_joint1..right_joint7`
where it wanted `panda_gripper`, and ten A/B rounds died in ~50 s each looking
like policy failures. Nothing actuated — luck, not design: the robot's stack
used its own topic names and had no subscriber on `/openral/candidate_action`.

Two controls, covering different directions: **confinement** stops a sim
reaching out to a robot; **the occupancy guard** stops a launch in *either*
direction joining a graph a robot is already on (which confinement can't, since
a real robot's graph legitimately spans machines). The guard's signature is a
foreign `/joint_states` publisher — every robot has exactly one, real or sim.

No mocks of OpenRAL code (CLAUDE.md §1.11): real `openral_cli._dds_scope`
functions and the real typed exception. Only the graph *scan* (a subprocess
boundary to a DDS network) is a substituted seam.
"""

from __future__ import annotations

import hashlib
import os
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import ClassVar

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from openral_cli import _dds_scope
from openral_core.exceptions import ROSConfigError


class TestConfineSimScope:
    def test_a_sim_is_pinned_off_the_default_domain_and_to_its_own_host(self) -> None:
        """Unset means domain 0 + SUBNET, which is how the OpenArm was reached."""
        env: dict[str, str] = {}
        _dds_scope.confine_sim_scope(env)
        assert env["ROS_DOMAIN_ID"] == _dds_scope.SIM_DOMAIN_ID
        assert env["ROS_DOMAIN_ID"] != "0"
        assert env["ROS_AUTOMATIC_DISCOVERY_RANGE"] == "LOCALHOST"

    def test_localhost_not_off_so_the_sims_own_nodes_still_find_each_other(self) -> None:
        """``OFF`` would hide the graph from itself; ``LOCALHOST`` keeps the host.

        Measured against the live robot: ``LOCALHOST`` hid its nodes while
        same-host discovery was unaffected, whereas ``OFF`` sees nothing at all.
        """
        env: dict[str, str] = {}
        _dds_scope.confine_sim_scope(env)
        assert env["ROS_AUTOMATIC_DISCOVERY_RANGE"] != "OFF"

    def test_an_exported_but_empty_scope_is_treated_as_unset(self) -> None:
        """ROS reads an empty value as the default (SUBNET, domain 0): a compose file
        passing ``VAR=${VAR:-}`` must not leave the sim on the LAN."""
        env = {"ROS_AUTOMATIC_DISCOVERY_RANGE": "", "ROS_DOMAIN_ID": " "}
        _dds_scope.confine_sim_scope(env)
        assert env["ROS_AUTOMATIC_DISCOVERY_RANGE"] == "LOCALHOST"
        assert env["ROS_DOMAIN_ID"] == _dds_scope.SIM_DOMAIN_ID

    def test_a_sourced_shells_subnet_is_confined(self) -> None:
        """``source /opt/ros/jazzy/setup.bash`` exports SUBNET whenever the range is
        unset, so an exported SUBNET is ROS's default, not a choice. Observed
        2026-11-12: ``deploy sim`` ran on SUBNET in every freshly sourced shell."""
        env = {"ROS_AUTOMATIC_DISCOVERY_RANGE": "SUBNET"}
        _dds_scope.confine_sim_scope(env)
        assert env["ROS_AUTOMATIC_DISCOVERY_RANGE"] == "LOCALHOST"

    def test_the_opt_in_keeps_an_operators_subnet(self) -> None:
        """Attaching a dashboard from another host has to stay possible."""
        env = {
            "ROS_DOMAIN_ID": "5",
            "ROS_AUTOMATIC_DISCOVERY_RANGE": "SUBNET",
            _dds_scope.ALLOW_NETWORK_ROS_ENV: "1",
        }
        _dds_scope.confine_sim_scope(env)
        assert env["ROS_AUTOMATIC_DISCOVERY_RANGE"] == "SUBNET"
        assert env["ROS_DOMAIN_ID"] == "5"

    def test_a_range_ros_never_exports_is_an_operator_choice(self) -> None:
        env = {"ROS_DOMAIN_ID": "5", "ROS_AUTOMATIC_DISCOVERY_RANGE": "SYSTEM_DEFAULT"}
        _dds_scope.confine_sim_scope(env)
        assert env == {"ROS_DOMAIN_ID": "5", "ROS_AUTOMATIC_DISCOVERY_RANGE": "SYSTEM_DEFAULT"}


class TestConfineRealScope:
    """A real robot's graph stays on its host: every peer can command the arm."""

    def test_an_unset_scope_is_confined_to_this_host_and_off_domain_zero(self) -> None:
        env: dict[str, str] = {}
        _dds_scope.confine_real_scope(env, robot_id="openarm")
        assert env["ROS_AUTOMATIC_DISCOVERY_RANGE"] == "LOCALHOST"
        assert env["ROS_DOMAIN_ID"] == _dds_scope.real_domain_id("openarm")
        assert env["ROS_DOMAIN_ID"] not in {"0", _dds_scope.SIM_DOMAIN_ID}

    def test_an_exported_but_empty_scope_is_treated_as_unset(self) -> None:
        """ROS reads an empty value as the default — SUBNET, domain 0."""
        env = {"ROS_AUTOMATIC_DISCOVERY_RANGE": "", "ROS_DOMAIN_ID": ""}
        _dds_scope.confine_real_scope(env, robot_id="openarm")
        assert env["ROS_AUTOMATIC_DISCOVERY_RANGE"] == "LOCALHOST"
        assert env["ROS_DOMAIN_ID"] == _dds_scope.real_domain_id("openarm")

    def test_the_domain_is_stable_and_in_the_safe_range_for_every_robot(self) -> None:
        for robot_id in ("openarm", "so101_follower", "franka_panda", "rizon4", ""):
            domain = _dds_scope.real_domain_id(robot_id)
            assert domain == _dds_scope.real_domain_id(robot_id)
            assert 10 <= int(domain) <= 101
            assert domain != _dds_scope.SIM_DOMAIN_ID

    @settings(max_examples=2000, deadline=None)
    @given(robot_id=st.text())
    def test_no_robot_id_lands_on_a_reserved_domain(self, robot_id: str) -> None:
        """42 by explicit request, plus every domain a sim, test or lab harness uses."""
        domain = int(_dds_scope.real_domain_id(robot_id))
        assert 10 <= domain <= 101
        assert domain not in _dds_scope.RESERVED_DOMAINS
        assert domain != 42

    @settings(max_examples=2000, deadline=None)
    @given(robot_id=st.text())
    def test_ids_that_never_hit_a_reserved_domain_keep_their_domain(self, robot_id: str) -> None:
        """The reservations moved only ids whose old hash was reserved (documented)."""
        digest = int.from_bytes(hashlib.sha256(robot_id.encode()).digest()[:8], "big")
        before = tuple(d for d in range(10, 102) if d != 77)[digest % 91]
        if before not in _dds_scope.RESERVED_DOMAINS:
            assert _dds_scope.real_domain_id(robot_id) == str(before)

    def test_known_robot_domains_are_pinned(self) -> None:
        """openarm kept 43; so101_follower used to hash onto 52 (a test domain), now 39."""
        assert _dds_scope.real_domain_id("openarm") == "43"
        assert _dds_scope.real_domain_id("so101_follower") == "39"

    def test_an_explicit_host_confined_scope_wins(self) -> None:
        env = {"ROS_DOMAIN_ID": "42", "ROS_AUTOMATIC_DISCOVERY_RANGE": "LOCALHOST"}
        _dds_scope.confine_real_scope(env, robot_id="openarm")
        assert env["ROS_DOMAIN_ID"] == "42"
        assert env["ROS_AUTOMATIC_DISCOVERY_RANGE"] == "LOCALHOST"

    @pytest.mark.parametrize("subnet", ["SUBNET", "subnet", " SUBNET "])
    def test_a_sourced_shells_subnet_is_confined_not_refused(self, subnet: str) -> None:
        """setup.bash exports SUBNET when unset: without the opt-in it is ROS's
        default, so ``deploy run`` confines it rather than refusing every stock shell."""
        env = {"ROS_AUTOMATIC_DISCOVERY_RANGE": subnet}
        _dds_scope.confine_real_scope(env, robot_id="openarm")
        assert env["ROS_AUTOMATIC_DISCOVERY_RANGE"] == "LOCALHOST"
        assert env["ROS_DOMAIN_ID"] == _dds_scope.real_domain_id("openarm")

    @pytest.mark.parametrize(
        "scope",
        [
            {"ROS_AUTOMATIC_DISCOVERY_RANGE": "SYSTEM_DEFAULT"},
            {"ROS_AUTOMATIC_DISCOVERY_RANGE": "SUBNET", "ROS_STATIC_PEERS": "10.0.0.2"},
            {"ROS_STATIC_PEERS": "192.168.1.20"},
            {"ROS_AUTOMATIC_DISCOVERY_RANGE": "LOCALHOST", "ROS_STATIC_PEERS": "10.0.0.2"},
        ],
    )
    def test_a_networked_scope_without_the_opt_in_is_refused(self, scope: dict[str, str]) -> None:
        env = dict(scope)
        with pytest.raises(ROSConfigError) as excinfo:
            _dds_scope.confine_real_scope(env, robot_id="openarm")
        assert _dds_scope.ALLOW_NETWORK_ROS_ENV in str(excinfo.value)
        assert "/openral/safe_action" in str(excinfo.value)
        assert env == scope, "a refusal must leave the env untouched"

    @pytest.mark.parametrize(
        "scope",
        [
            {"ROS_DISCOVERY_SERVER": "10.0.0.9:11811"},
            {"RMW_IMPLEMENTATION": "rmw_zenoh_cpp"},
        ],
    )
    def test_a_discovery_server_or_zenoh_needs_the_opt_in(self, scope: dict[str, str]) -> None:
        """Neither is confined by the discovery range the default sets."""
        with pytest.raises(ROSConfigError, match=_dds_scope.ALLOW_NETWORK_ROS_ENV):
            _dds_scope.confine_real_scope(dict(scope), robot_id="openarm")

    def test_a_vendor_config_that_lists_peers_needs_the_opt_in(self, tmp_path: Path) -> None:
        """DDS XML peers reach other hosts whatever the ROS_* variables say."""
        profile = tmp_path / "fastdds.xml"
        profile.write_text(
            "<profiles><participant profile_name='p' is_default_profile='true'><rtps>"
            "<builtin><initialPeersList><locator><udpv4><address>10.0.0.7</address>"
            "</udpv4></locator></initialPeersList></builtin></rtps></participant></profiles>"
        )
        server = tmp_path / "client.xml"
        server.write_text(
            "<profiles><participant profile_name='c' is_default_profile='true'><rtps><builtin>"
            "<discovery_config><discoveryProtocol>CLIENT</discoveryProtocol>"
            "<discoveryServersList><RemoteServer prefix='44.53.00.5f.45.50.52.4f.53.49.4d.41'>"
            "<metatrafficUnicastLocatorList><locator><udpv4><address>10.0.0.9</address>"
            "</udpv4></locator></metatrafficUnicastLocatorList></RemoteServer>"
            "</discoveryServersList></discovery_config></builtin></rtps></participant></profiles>"
        )
        for scope in (
            {"CYCLONEDDS_URI": "<Discovery><Peers><Peer address='10.0.0.7'/></Peers></Discovery>"},
            {"CYCLONEDDS_URI": f"file://{profile.parent / 'missing.xml'}"},
            {"FASTRTPS_DEFAULT_PROFILES_FILE": str(profile)},
            {"FASTDDS_DEFAULT_PROFILES_FILE": str(profile), "ROS_LOCALHOST_ONLY": "1"},
            {"FASTRTPS_DEFAULT_PROFILES_FILE": str(server)},
        ):
            with pytest.raises(ROSConfigError, match=_dds_scope.ALLOW_NETWORK_ROS_ENV):
                _dds_scope.confine_real_scope(dict(scope), robot_id="openarm")

    def test_a_vendor_config_without_peers_stays_host_confined(self) -> None:
        """The deploy's own large-data Fast DDS profile lists no peers."""
        from openral_cli.deploy_sim import FASTDDS_LARGE_DATA_PROFILE

        env = {"FASTRTPS_DEFAULT_PROFILES_FILE": str(FASTDDS_LARGE_DATA_PROFILE)}
        _dds_scope.confine_real_scope(env, robot_id="openarm")
        assert env["ROS_AUTOMATIC_DISCOVERY_RANGE"] == "LOCALHOST"

    def test_opted_in_static_peers_still_default_the_range_to_localhost(
        self, sros2_env: Callable[[str], dict[str, str]]
    ) -> None:
        """Peers alone leave the range unset, which ROS reads as SUBNET (the whole LAN)."""
        env = {
            **sros2_env(_dds_scope.real_domain_id("openarm")),
            "ROS_STATIC_PEERS": "10.0.0.5",
            _dds_scope.ALLOW_NETWORK_ROS_ENV: "1",
        }
        _dds_scope.confine_real_scope(env, robot_id="openarm")
        assert env["ROS_AUTOMATIC_DISCOVERY_RANGE"] == "LOCALHOST"
        assert env["ROS_STATIC_PEERS"] == "10.0.0.5"

    def test_the_legacy_localhost_only_flag_is_host_confined(self) -> None:
        """rcl (Jazzy) lets ROS_LOCALHOST_ONLY=1 override the range and the static
        peers ("will be ignored"), so the graph is host-confined: no refusal."""
        env = {
            "ROS_LOCALHOST_ONLY": "1",
            "ROS_AUTOMATIC_DISCOVERY_RANGE": "SUBNET",
            "ROS_STATIC_PEERS": "10.0.0.2",
        }
        _dds_scope.confine_real_scope(env, robot_id="openarm")
        assert env["ROS_DOMAIN_ID"] == _dds_scope.real_domain_id("openarm")

    def test_localhost_only_zero_does_not_confine(self) -> None:
        env = {"ROS_LOCALHOST_ONLY": "0", "ROS_AUTOMATIC_DISCOVERY_RANGE": "SYSTEM_DEFAULT"}
        with pytest.raises(ROSConfigError):
            _dds_scope.confine_real_scope(env, robot_id="openarm")

    def test_an_opt_in_other_than_one_does_not_count(self) -> None:
        """Without the exact opt-in, SUBNET stays ROS's default and is confined."""
        env = {"ROS_AUTOMATIC_DISCOVERY_RANGE": "SUBNET", _dds_scope.ALLOW_NETWORK_ROS_ENV: "true"}
        _dds_scope.confine_real_scope(env, robot_id="openarm")
        assert env["ROS_AUTOMATIC_DISCOVERY_RANGE"] == "LOCALHOST"

    def test_the_opt_in_keeps_the_networked_scope_and_still_leaves_domain_zero(
        self, sros2_env: Callable[[str], dict[str, str]]
    ) -> None:
        env = {
            **sros2_env(_dds_scope.real_domain_id("openarm")),
            "ROS_AUTOMATIC_DISCOVERY_RANGE": "SUBNET",
            _dds_scope.ALLOW_NETWORK_ROS_ENV: "1",
        }
        del env["ROS_DOMAIN_ID"]  # defaulted by the confinement, then checked against the keystore
        _dds_scope.confine_real_scope(env, robot_id="openarm")
        assert env["ROS_AUTOMATIC_DISCOVERY_RANGE"] == "SUBNET"
        assert env["ROS_DOMAIN_ID"] == _dds_scope.real_domain_id("openarm")

    def test_the_opt_in_without_sros2_is_refused(self) -> None:
        """ADR-0130: acknowledging the network does not stop a peer publishing safe_action."""
        env = {"ROS_AUTOMATIC_DISCOVERY_RANGE": "SUBNET", _dds_scope.ALLOW_NETWORK_ROS_ENV: "1"}
        with pytest.raises(ROSConfigError, match="without SROS2"):
            _dds_scope.confine_real_scope(env, robot_id="openarm")
        assert "ROS_DOMAIN_ID" not in env  # a refusal leaves the env untouched

    @pytest.mark.parametrize("strategy", ["Permissive", "enforce", ""])
    def test_sros2_short_of_enforce_is_refused(
        self, sros2_env: Callable[[str], dict[str, str]], strategy: str
    ) -> None:
        """Permissive admits a participant without keys; rcl reads the value case-sensitively."""
        env = {
            **sros2_env(_dds_scope.real_domain_id("openarm")),
            "ROS_SECURITY_STRATEGY": strategy,
            "ROS_AUTOMATIC_DISCOVERY_RANGE": "SUBNET",
            _dds_scope.ALLOW_NETWORK_ROS_ENV: "1",
        }
        with pytest.raises(ROSConfigError, match="ROS_SECURITY_STRATEGY=Enforce"):
            _dds_scope.confine_real_scope(env, robot_id="openarm")

    def test_a_networked_zenoh_graph_is_refused_even_with_a_keystore(
        self, sros2_env: Callable[[str], dict[str, str]]
    ) -> None:
        """Zenoh's access control is its own config; the DDS keystore secures nothing there."""
        env = {
            **sros2_env(_dds_scope.real_domain_id("openarm")),
            "RMW_IMPLEMENTATION": "rmw_zenoh_cpp",
            _dds_scope.ALLOW_NETWORK_ROS_ENV: "1",
        }
        with pytest.raises(ROSConfigError, match="SROS2 enclaves secure DDS only"):
            _dds_scope.confine_real_scope(env, robot_id="openarm")

    def test_a_keystore_for_another_domain_is_refused(
        self, sros2_env: Callable[[str], dict[str, str]]
    ) -> None:
        """Every node would fail to join; say so before the launch rather than node by node."""
        env = {**sros2_env("23"), "ROS_DOMAIN_ID": "24"}
        with pytest.raises(ROSConfigError, match="not ROS_DOMAIN_ID=24"):
            _dds_scope.confine_real_scope(env, robot_id="openarm")

    def test_a_host_confined_graph_with_sros2_on_checks_the_keystore(self, tmp_path: Path) -> None:
        """Security on is checked whatever the scope: a broken keystore fails here."""
        env = {
            "ROS_SECURITY_ENABLE": "true",
            "ROS_SECURITY_STRATEGY": "Enforce",
            "ROS_SECURITY_KEYSTORE": str(tmp_path),
        }
        with pytest.raises(ROSConfigError, match="no usable enclave '/'"):
            _dds_scope.confine_real_scope(env, robot_id="openarm")

    def test_a_sim_is_unchanged(self) -> None:
        """The sim keeps its fixed domain; only real robots hash."""
        env: dict[str, str] = {}
        _dds_scope.confine_sim_scope(env)
        assert env["ROS_AUTOMATIC_DISCOVERY_RANGE"] == "LOCALHOST"
        assert env["ROS_DOMAIN_ID"] == _dds_scope.SIM_DOMAIN_ID


class TestDeployRunAppliesTheRealScope:
    """``deploy run`` builds its launch env through the confinement, not around it."""

    def test_the_launch_env_is_confined_for_a_real_robot(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from openral_cli import deploy_sim

        for name in ("ROS_DOMAIN_ID", "ROS_AUTOMATIC_DISCOVERY_RANGE", "ROS_STATIC_PEERS"):
            monkeypatch.delenv(name, raising=False)
        env = deploy_sim._prepare_launch_env(hal_mode="real", robot_id="openarm")
        assert env["ROS_AUTOMATIC_DISCOVERY_RANGE"] == "LOCALHOST"
        assert env["ROS_DOMAIN_ID"] == _dds_scope.real_domain_id("openarm")

    def test_the_printed_scope_matches_a_localhost_only_graph(
        self, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """ROS_LOCALHOST_ONLY=1 overrides the range: never reported as SUBNET, and exported."""
        from openral_cli import deploy_sim

        deploy_sim._print_ros_scope(
            {"ROS_DOMAIN_ID": "43", "ROS_LOCALHOST_ONLY": "1", "ROS_STATIC_PEERS": "10.0.0.2"}
        )
        out = capsys.readouterr().out
        assert "SUBNET" not in out
        assert "export ROS_DOMAIN_ID=43 ROS_LOCALHOST_ONLY=1 ROS_STATIC_PEERS=10.0.0.2" in out

    def test_the_exports_for_a_networked_graph_carry_the_opt_in(
        self, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """Without it an `openral` command in that terminal confines itself to loopback."""
        from openral_cli import deploy_sim

        env = {"ROS_AUTOMATIC_DISCOVERY_RANGE": "SUBNET", "ROS_DOMAIN_ID": "77"}
        deploy_sim._print_ros_scope({**env, "OPENRAL_ALLOW_NETWORK_ROS": "1"})
        (line,) = (x for x in capsys.readouterr().out.splitlines() if "other terminals" in x)
        assert "OPENRAL_ALLOW_NETWORK_ROS=1" in line
        deploy_sim._print_ros_scope({**env, "ROS_AUTOMATIC_DISCOVERY_RANGE": "LOCALHOST"})
        assert "OPENRAL_ALLOW_NETWORK_ROS" not in capsys.readouterr().out

    def test_the_printed_scope_carries_the_sros2_variables(
        self, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """`openral prompt` / `estop reset` in another terminal must join the secured graph."""
        from openral_cli import deploy_sim

        deploy_sim._print_ros_scope(
            {
                "ROS_DOMAIN_ID": "43",
                "ROS_AUTOMATIC_DISCOVERY_RANGE": "LOCALHOST",
                "ROS_SECURITY_ENABLE": "true",
                "ROS_SECURITY_STRATEGY": "Enforce",
                "ROS_SECURITY_KEYSTORE": "/ks",
            }
        )
        assert (
            "ROS_SECURITY_ENABLE=true ROS_SECURITY_STRATEGY=Enforce ROS_SECURITY_KEYSTORE=/ks"
            in capsys.readouterr().out
        )

    def test_a_secured_launch_runs_in_the_launch_enclave(
        self, monkeypatch: pytest.MonkeyPatch, sros2_env: Callable[[str], dict[str, str]]
    ) -> None:
        """Only that enclave may drive the kernel's lifecycle (ADR-0130)."""
        from openral_cli import deploy_sim
        from openral_core.ros_security import ENCLAVE_OVERRIDE_ENV, LAUNCH_ENCLAVE

        for name, value in sros2_env(_dds_scope.SIM_DOMAIN_ID).items():
            monkeypatch.setenv(name, value)
        monkeypatch.delenv(ENCLAVE_OVERRIDE_ENV, raising=False)
        env = deploy_sim._prepare_launch_env(hal_mode="sim", robot_id="openarm")
        assert env[ENCLAVE_OVERRIDE_ENV] == LAUNCH_ENCLAVE

    def test_the_launch_env_refuses_a_networked_real_robot(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from openral_cli import deploy_sim

        monkeypatch.delenv(_dds_scope.ALLOW_NETWORK_ROS_ENV, raising=False)
        monkeypatch.setenv("ROS_AUTOMATIC_DISCOVERY_RANGE", "SYSTEM_DEFAULT")
        with pytest.raises(ROSConfigError):
            deploy_sim._prepare_launch_env(hal_mode="real", robot_id="openarm")

    @pytest.mark.parametrize("hal_mode", ["sim", "real"])
    def test_a_freshly_sourced_shell_is_confined(
        self, monkeypatch: pytest.MonkeyPatch, hal_mode: str
    ) -> None:
        """The 2026-11-12 regression: ``setup.bash`` exported SUBNET, so ``deploy sim``
        ran on the LAN and ``deploy run`` refused a real robot as networked."""
        from openral_cli import deploy_sim

        for name in ("ROS_DOMAIN_ID", "ROS_LOCALHOST_ONLY", "ROS_STATIC_PEERS"):
            monkeypatch.delenv(name, raising=False)
        monkeypatch.delenv(_dds_scope.ALLOW_NETWORK_ROS_ENV, raising=False)
        monkeypatch.setenv("ROS_AUTOMATIC_DISCOVERY_RANGE", "SUBNET")
        env = deploy_sim._prepare_launch_env(hal_mode=hal_mode, robot_id="so101_follower")
        assert env["ROS_AUTOMATIC_DISCOVERY_RANGE"] == "LOCALHOST"


class TestGraphOccupancyGuard:
    """The guard is symmetric: same rule whichever side launches first."""

    _ROBOT_GRAPH: ClassVar[dict[str, list[object]]] = {
        "joint_state_publishers": [{"node": "joint_state_broadcaster", "namespace": "/"}],
        "nodes": [
            "/controller_manager",
            "/joint_state_broadcaster",
            "/openarm_left_hardware_interface",
        ],
    }
    _EMPTY_GRAPH: ClassVar[dict[str, list[object]]] = {"joint_state_publishers": [], "nodes": []}

    def test_a_sim_refuses_to_start_beside_a_robot(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """The 2026-09-05 direction, and it must fail closed rather than read it."""
        monkeypatch.delenv(_dds_scope.ALLOW_UNVERIFIED_GRAPH_ENV, raising=False)
        monkeypatch.setattr(_dds_scope, "_scan_graph", lambda _env: self._ROBOT_GRAPH)
        with pytest.raises(ROSConfigError) as excinfo:
            _dds_scope.assert_graph_unoccupied({}, hal_mode="sim")
        message = str(excinfo.value)
        assert "/joint_states already has 1 publisher" in message
        assert "joint_state_broadcaster" in message, "must name who is already there"
        assert "real hardware" in message, "ros2_control signature must be called out"
        # The way out must still be named — but it is an action, not an env var.
        assert "different host or ROS_DOMAIN_ID" in message
        assert "stop the other graph" in message
        # #664: the occupant may be a graph one domain over, and the message says so.
        assert "next ROS_DOMAIN_ID up or down" in message
        assert "at least 2 domains apart" in message

    def test_a_real_robot_refuses_to_start_beside_an_existing_graph(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The reverse direction — the one confinement cannot cover."""
        monkeypatch.delenv(_dds_scope.ALLOW_UNVERIFIED_GRAPH_ENV, raising=False)
        monkeypatch.setattr(_dds_scope, "_scan_graph", lambda _env: self._ROBOT_GRAPH)
        with pytest.raises(ROSConfigError) as excinfo:
            _dds_scope.assert_graph_unoccupied({}, hal_mode="real")
        assert "a real robot" in str(excinfo.value)

    def test_an_empty_graph_launches(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """The guard must not block the normal case."""
        monkeypatch.delenv(_dds_scope.ALLOW_UNVERIFIED_GRAPH_ENV, raising=False)
        monkeypatch.setattr(_dds_scope, "_scan_graph", lambda _env: self._EMPTY_GRAPH)
        _dds_scope.assert_graph_unoccupied({}, hal_mode="sim")

    def test_an_unreadable_graph_refuses_rather_than_assumes_it_is_clear(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A guard that passes when its instrument is broken is worse than none.

        The same posture the adjudicator takes for an uncertified probe: absence
        of evidence is not evidence of absence.
        """
        monkeypatch.delenv(_dds_scope.ALLOW_UNVERIFIED_GRAPH_ENV, raising=False)
        monkeypatch.setattr(_dds_scope, "_scan_graph", lambda _env: None)
        with pytest.raises(ROSConfigError) as excinfo:
            _dds_scope.assert_graph_unoccupied({}, hal_mode="sim")
        assert "could not read the ROS graph" in str(excinfo.value)

    @pytest.mark.parametrize("failed", [None, _dds_scope._NO_ROS])
    @pytest.mark.parametrize("bound_failed", [True, False])
    def test_a_robot_that_one_look_found_counts_when_the_other_failed(
        self, monkeypatch: pytest.MonkeyPatch, failed: str | None, bound_failed: bool
    ) -> None:
        """No variable waives an occupied graph, also not the one for an unreadable graph."""
        env = {"RMW_IMPLEMENTATION": "rmw_cyclonedds_cpp"}
        _dds_scope.confine_sim_scope(env)
        monkeypatch.setenv(_dds_scope.ALLOW_UNVERIFIED_GRAPH_ENV, "1")
        looks: list[str] = []

        def look(seen: dict[str, str]) -> dict[str, list[object]] | str | None:
            looks.append(seen.get("CYCLONEDDS_URI", ""))
            bound = "127.0.0.1" in looks[-1]
            return failed if bound is bound_failed else self._ROBOT_GRAPH

        monkeypatch.setattr(_dds_scope, "_scan_graph", look)
        with pytest.raises(ROSConfigError, match="/joint_states already has 1 publisher"):
            _dds_scope.assert_graph_unoccupied(env, hal_mode="sim")
        assert len(set(looks)) == 2, "one look with the binding, one without"

    def test_a_host_without_ros_is_not_refused(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """No ``rclpy`` means no graph to collide with — do not block the launch.

        Distinct from an unreadable graph above, and the distinction is load
        bearing: a host with no ROS cannot run ``ros2 launch`` either, so the
        launch fails on its own with a clearer message than this guard could
        give. Refusing here would block every non-ROS machine (CI included) from
        exercising the launch path while buying no safety, since there is no
        robot within reach.
        """
        monkeypatch.delenv(_dds_scope.ALLOW_UNVERIFIED_GRAPH_ENV, raising=False)
        monkeypatch.setattr(_dds_scope, "_scan_graph", lambda _env: _dds_scope._NO_ROS)
        _dds_scope.assert_graph_unoccupied({}, hal_mode="sim")

    def test_no_ros_is_not_confused_with_an_unreadable_graph(self) -> None:
        """The two outcomes must stay distinguishable at the seam itself."""
        assert _dds_scope._NO_ROS is not None
        assert isinstance(_dds_scope._NO_ROS, str)

    def test_the_occupied_graph_refusal_cannot_be_waived(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """No env var starts a robot onto a graph that already carries one.

        The predecessor `OPENRAL_ALLOW_SHARED_GRAPH` waived this as well as the
        unreadable-graph refusal, so the one legitimate need (a broken probe)
        doubled as a switch for the #227 guard — and the documented OpenArm
        bring-up *required* setting it, which teaches operators to set it.
        Both spellings are pinned here so neither reopens the hole.
        """
        monkeypatch.setattr(_dds_scope, "_scan_graph", lambda _env: self._ROBOT_GRAPH)
        for name in ("OPENRAL_ALLOW_SHARED_GRAPH", _dds_scope.ALLOW_UNVERIFIED_GRAPH_ENV):
            monkeypatch.setenv(name, "1")
            with pytest.raises(ROSConfigError):
                _dds_scope.assert_graph_unoccupied({}, hal_mode="sim")
            monkeypatch.delenv(name, raising=False)

    def test_the_refusal_offers_no_env_var_as_a_remedy(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """An operator must not read "set X=1" as a way past a live robot."""
        monkeypatch.setattr(_dds_scope, "_scan_graph", lambda _env: self._ROBOT_GRAPH)
        with pytest.raises(ROSConfigError) as excinfo:
            _dds_scope.assert_graph_unoccupied({}, hal_mode="sim")
        message = str(excinfo.value)
        assert "OPENRAL_ALLOW_SHARED_GRAPH" not in message
        assert _dds_scope.ALLOW_UNVERIFIED_GRAPH_ENV not in message
        assert "no env var that waives this" in message

    def test_the_escape_hatch_covers_only_an_unreadable_graph(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A broken probe is the instrument failing, not a hazard detected.

        Without a way past it, an environment where `rclpy` will not import
        makes a deploy unrecoverable — so this one refusal stays waivable.
        """
        monkeypatch.setattr(_dds_scope, "_scan_graph", lambda _env: None)
        with pytest.raises(ROSConfigError):
            _dds_scope.assert_graph_unoccupied({}, hal_mode="sim")
        monkeypatch.setenv(_dds_scope.ALLOW_UNVERIFIED_GRAPH_ENV, "1")
        _dds_scope.assert_graph_unoccupied({}, hal_mode="sim")

    def test_the_refusal_names_the_scope_it_checked(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Without the scope the operator cannot tell which graph was scanned."""
        monkeypatch.delenv(_dds_scope.ALLOW_UNVERIFIED_GRAPH_ENV, raising=False)
        monkeypatch.setattr(_dds_scope, "_scan_graph", lambda _env: self._ROBOT_GRAPH)
        env = {"ROS_DOMAIN_ID": "77", "ROS_AUTOMATIC_DISCOVERY_RANGE": "LOCALHOST"}
        with pytest.raises(ROSConfigError) as excinfo:
            _dds_scope.assert_graph_unoccupied(env, hal_mode="sim")
        assert "ROS_DOMAIN_ID=77" in str(excinfo.value)
        assert "LOCALHOST" in str(excinfo.value)

    def test_an_unset_scope_is_reported_as_the_dangerous_default(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """`domain 0` / `SUBNET` is the combination that caused the incident."""
        monkeypatch.delenv(_dds_scope.ALLOW_UNVERIFIED_GRAPH_ENV, raising=False)
        monkeypatch.setattr(_dds_scope, "_scan_graph", lambda _env: self._ROBOT_GRAPH)
        with pytest.raises(ROSConfigError) as excinfo:
            _dds_scope.assert_graph_unoccupied({}, hal_mode="sim")
        assert "0 (unset)" in str(excinfo.value)
        assert "SUBNET (unset)" in str(excinfo.value)


class TestScanGraphReadsTheProbeThroughDdsLogs:
    """Fast DDS logs to the probe's stdout from its own thread (docker-build 44997629639)."""

    _LOG = "\x1b[37;1m2026-11-22 07:44:58.508 "
    _SHM = "\x1b[31;1m[RTPS_MSG_OUT Error] No such file or directory -> Function init"

    def _scan(self, monkeypatch: pytest.MonkeyPatch, stdout: str) -> object:
        """The real ``_scan_graph`` over a real subprocess that prints ``stdout``."""
        monkeypatch.setattr(_dds_scope, "_probe_source", lambda: f"print({stdout!r}, end='')")
        return _dds_scope._scan_graph({})

    def test_a_log_line_before_and_around_the_result_is_skipped(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        graph = '{"joint_state_publishers": [], "nodes": ["/openral_test_domain_high"]}'
        stdout = f"{self._SHM}\n{self._LOG}{_dds_scope._PROBE_RESULT}{graph}\n{self._SHM}\n"
        assert self._scan(monkeypatch, stdout) == {
            "joint_state_publishers": [],
            "nodes": ["/openral_test_domain_high"],
        }

    def test_the_result_is_one_write_when_python_does_not_buffer(self) -> None:
        """The real probe, as in our images (``PYTHONUNBUFFERED=1``), writing to a pipe that keeps
        each write a packet of its own. ``rclpy`` is hidden, so that it answers at once."""
        read_end, write_end = os.pipe2(os.O_DIRECT)
        try:
            source = "import sys\nsys.modules['rclpy'] = None\n" + _dds_scope._probe_source()
            env = {**os.environ, "PYTHONUNBUFFERED": "1"}
            command = [sys.executable, "-c", source]
            try:
                subprocess.run(command, stdout=write_end, env=env, timeout=60, check=True)
            finally:
                os.close(write_end)
            writes = list(iter(lambda: os.read(read_end, 65536), b""))
        finally:
            os.close(read_end)
        assert writes == [f'{_dds_scope._PROBE_RESULT}{{"no_ros": true}}\n'.encode()]

    def test_logs_without_a_result_are_an_unreadable_graph(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The fail-closed outcome stays: no tagged result, no graph read."""
        assert self._scan(monkeypatch, f"{self._SHM}\n") is None
        assert self._scan(monkeypatch, '{"joint_state_publishers": [], "nodes": []}') is None


def test_reserved_domains_are_public_in_core_and_cover_the_sim() -> None:
    from openral_core.ros_graph_scope import RESERVED_DOMAINS

    assert _dds_scope.RESERVED_DOMAINS is RESERVED_DOMAINS
    assert int(_dds_scope.SIM_DOMAIN_ID) in RESERVED_DOMAINS
