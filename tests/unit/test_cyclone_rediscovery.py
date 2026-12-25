"""The deploy launch environment makes Cyclone announce its nodes every second.

Cyclone's own interval is 8 s, so after a cut longer than its 10 s lease a stop pressed on one side
was unheard on the other for up to 7 s. That a node really announces itself that often is shown
live in ``tests/integration/test_cyclone_rediscovery_live.py``.
"""

from __future__ import annotations

import pytest
from openral_cli.deploy_sim import CYCLONE_REDISCOVERY, CYCLONEDDS_URI_ENV, _apply_rmw_default
from openral_core.ros_graph_scope import networked_ros_scope

_CYCLONE = {"RMW_IMPLEMENTATION": "rmw_cyclonedds_cpp"}


@pytest.mark.parametrize("unset", [{}, {CYCLONEDDS_URI_ENV: ""}, {CYCLONEDDS_URI_ENV: " "}])
def test_cyclone_gets_the_short_interval(
    unset: dict[str, str], capsys: pytest.CaptureFixture[str]
) -> None:
    env = {**_CYCLONE, **unset}
    _apply_rmw_default(env)
    assert env[CYCLONEDDS_URI_ENV] == CYCLONE_REDISCOVERY
    assert "cyclonedds_uri=openral" in capsys.readouterr().out


def test_an_operator_config_wins_and_is_named(capsys: pytest.CaptureFixture[str]) -> None:
    env = {**_CYCLONE, CYCLONEDDS_URI_ENV: "file:///etc/openral/site_cyclone.xml"}
    _apply_rmw_default(env)
    assert env[CYCLONEDDS_URI_ENV] == "file:///etc/openral/site_cyclone.xml"
    assert "cyclonedds_uri=operator" in capsys.readouterr().out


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
