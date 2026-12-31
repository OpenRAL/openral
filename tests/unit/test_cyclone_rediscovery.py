"""Every `openral` command and deploy graph runs Cyclone with OpenRAL's settings.

Cyclone's own interval is 8 s, so after a cut longer than its 10 s lease a stop pressed on one side
was unheard on the other for up to 7 s. And it gives only 32 programs a node. What the settings
really do is shown live in ``tests/integration/test_cyclone_rediscovery_live.py``.
"""

from __future__ import annotations

import os
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest
from openral_cli._cyclone import (
    CYCLONE_CONFIG,
    CYCLONEDDS_URI_ENV,
    apply_cyclone_config,
    missing_cyclone_settings,
)
from openral_cli.deploy_sim import _apply_rmw_default
from openral_cli.main import app
from openral_core.dds_loopback import bind_host_only_graph, own_cyclone_uri
from openral_core.ros_graph_scope import networked_ros_scope
from typer.testing import CliRunner

_CYCLONE = {"RMW_IMPLEMENTATION": "rmw_cyclonedds_cpp"}


@pytest.mark.parametrize("unset", [{}, {CYCLONEDDS_URI_ENV: ""}, {CYCLONEDDS_URI_ENV: " "}])
def test_cyclone_gets_the_short_interval(
    unset: dict[str, str], capsys: pytest.CaptureFixture[str]
) -> None:
    env = {**_CYCLONE, **unset}
    _apply_rmw_default(env)
    assert env[CYCLONEDDS_URI_ENV] == CYCLONE_CONFIG
    assert "cyclonedds_uri=openral" in capsys.readouterr().out


def test_an_operator_config_wins_and_is_named(capsys: pytest.CaptureFixture[str]) -> None:
    env = {**_CYCLONE, CYCLONEDDS_URI_ENV: "file:///etc/openral/site_cyclone.xml"}
    _apply_rmw_default(env)
    assert env[CYCLONEDDS_URI_ENV] == "file:///etc/openral/site_cyclone.xml"
    assert "cyclonedds_uri=operator" in capsys.readouterr().out


@pytest.mark.parametrize("own", ["", CYCLONE_CONFIG, "file://{site}"])
def test_the_settings_and_the_loopback_binding_share_the_variable(own: str, tmp_path: Path) -> None:
    """The binding is not an operator's config, so it must not cost a bound robot the settings."""
    site = tmp_path / "site.xml"
    site.write_text("<CycloneDDS><Domain><Discovery/></Domain></CycloneDDS>")
    own = own.format(site=site)
    env = {**_CYCLONE, "ROS_AUTOMATIC_DISCOVERY_RANGE": "LOCALHOST", CYCLONEDDS_URI_ENV: own}
    bind_host_only_graph(env)
    assert "127.0.0.1" in env[CYCLONEDDS_URI_ENV]
    whose = "operator" if own.startswith("file:") else "openral"
    for _ in range(2):
        assert apply_cyclone_config(env) == whose
        assert "127.0.0.1" in env[CYCLONEDDS_URI_ENV]
        assert own_cyclone_uri(env[CYCLONEDDS_URI_ENV]) == (own or CYCLONE_CONFIG)
    bound = env[CYCLONEDDS_URI_ENV]
    assert not bind_host_only_graph(env) and env[CYCLONEDDS_URI_ENV] == bound


@pytest.mark.parametrize("rmw", ["", "rmw_fastrtps_cpp", "rmw_zenoh_cpp"])
def test_other_middlewares_get_no_cyclone_config(
    rmw: str, capsys: pytest.CaptureFixture[str]
) -> None:
    env = {"RMW_IMPLEMENTATION": rmw, "OPENRAL_FASTDDS_SHM_CLEAN": "0"}
    _apply_rmw_default(env)
    assert CYCLONEDDS_URI_ENV not in env
    assert "cyclonedds_uri=n/a" in capsys.readouterr().out


def test_the_shipped_config_keeps_a_graph_on_this_host() -> None:
    """``networked_ros_scope`` refuses a Cyclone config that adds peers; ours adds none."""
    env = {**_CYCLONE, "ROS_AUTOMATIC_DISCOVERY_RANGE": "LOCALHOST", "ROS_DOMAIN_ID": "77"}
    _apply_rmw_default(env)
    assert networked_ros_scope(env) is None


def test_the_limit_stays_inside_the_ports_of_one_domain() -> None:
    """Index ``i`` uses ports 7410 + 2i and the next; the next domain starts at 7400 + 250."""
    limit = ET.fromstring(CYCLONE_CONFIG).findtext("Domain/Discovery/MaxAutoParticipantIndex")
    assert limit is not None and 10 + 2 * int(limit) + 1 < 250


def test_every_command_gets_the_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RMW_IMPLEMENTATION", "rmw_cyclonedds_cpp")
    monkeypatch.setenv(CYCLONEDDS_URI_ENV, "")
    assert CliRunner().invoke(app, ["estop", "reset", "--help"]).exit_code == 0
    assert os.environ[CYCLONEDDS_URI_ENV] == CYCLONE_CONFIG
    assert apply_cyclone_config(os.environ) == "openral", "set by the command, not by the operator"


def test_a_file_of_the_operator_is_read_for_what_it_lacks(tmp_path: Path) -> None:
    config = tmp_path / "site.xml"
    config.write_text(CYCLONE_CONFIG)
    assert missing_cyclone_settings({CYCLONEDDS_URI_ENV: f"file://{config}"}) == []
    config.write_text(CYCLONE_CONFIG.replace("MaxAutoParticipantIndex", "MaxMessageSize"))
    assert missing_cyclone_settings({CYCLONEDDS_URI_ENV: str(config)}) == [
        "MaxAutoParticipantIndex"
    ]
    assert len(missing_cyclone_settings({CYCLONEDDS_URI_ENV: "/not/there.xml"})) == 2


def test_a_setting_in_a_comment_does_not_count() -> None:
    off = CYCLONE_CONFIG.replace("<MaxAuto", "<!--\n<MaxAuto").replace(
        "1s</SPDPInterval>", "1s</SPDPInterval>-->"
    )
    assert missing_cyclone_settings({CYCLONEDDS_URI_ENV: off}) == [
        "MaxAutoParticipantIndex",
        "SPDPInterval",
    ]


@pytest.mark.parametrize(
    ("value", "networked"),
    [
        ("{own},{peer}", True),
        ("{own}{peer}", True),
        ("{peer},{own}", True),
        ("<Domain><Discovery/></Domain>,{peer}", True),
        ("<CycloneDDS/>,{peer}", True),
        ("<!-- ours -->{own},{peer}", True),
        ("{own},/not/there.xml", True),
        ("{own},{own}", False),
    ],
)
def test_peers_are_found_in_every_part_of_a_mixed_config(
    value: str, networked: bool, tmp_path: Path
) -> None:
    """Cyclone reads inline XML and files side by side; some of the files went unread here."""
    site = tmp_path / "site.xml"
    site.write_text(
        "<CycloneDDS><Domain><Discovery><Peers><Peer address='192.0.2.7'/></Peers>"
        "</Discovery></Domain></CycloneDDS>"
    )
    env = {**_CYCLONE, "ROS_AUTOMATIC_DISCOVERY_RANGE": "LOCALHOST"}
    env[CYCLONEDDS_URI_ENV] = value.format(own=CYCLONE_CONFIG, peer=f"file://{site}")
    assert (networked_ros_scope(env) is not None) is networked
