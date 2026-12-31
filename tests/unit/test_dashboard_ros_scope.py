# SPDX-License-Identifier: Apache-2.0
"""Which ROS graph ``openral dashboard`` and what it starts are on: the real command, over HTTP."""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pytest
from openral_cli.main import app
from typer.testing import CliRunner

_CLI = [sys.executable, "-c", "from openral_cli.main import app; app()", "dashboard"]


def _terminal(home: Path, **env: str) -> dict[str, str]:
    """A terminal that says nothing about ROS, without this host's openral.com enrolment."""
    drop = ("ROS_", "RMW_", "CYCLONEDDS", "FASTRTPS", "SKIP_DEFAULT", "OPENRAL_", "OTEL_")
    kept = {k: v for k, v in os.environ.items() if not k.startswith(drop)}
    ui = home / "ui"  # so it downloads none
    ui.mkdir(exist_ok=True)
    (ui / "index.html").write_text("<html></html>")
    return {
        **kept, "HOME": str(home), "OPENRAL_CACHE_DIR": str(home),
        "OPENRAL_DASHBOARD_UI_DIR": str(ui), **env,
    }  # fmt: skip


@contextmanager
def _dashboard(*args: str, env: dict[str, str]) -> Iterator[tuple[str, subprocess.Popen[str]]]:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    process = subprocess.Popen(
        [*_CLI, "--port", str(port), *args],
        env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
    )  # fmt: skip
    try:
        yield f"http://127.0.0.1:{port}/", process
    finally:
        process.terminate()
        process.wait(timeout=20)


def _ask(url: str, body: dict[str, Any] | None = None) -> tuple[int, dict[str, Any]]:
    """GET, or POST ``body``, once the dashboard is up."""
    data = None if body is None else json.dumps(body).encode()
    request = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    deadline = time.monotonic() + 60
    while True:
        try:
            with opener.open(request, timeout=30) as answer:
                return answer.status, json.load(answer)
        except urllib.error.HTTPError as exc:
            return exc.code, json.load(exc)
        except OSError:
            if time.monotonic() > deadline:
                raise
            time.sleep(0.1)


def test_telemetry_is_served_beside_a_dds_config_that_names_an_interface(tmp_path: Path) -> None:
    """`sim run --dashboard` needs no ROS. Its E-STOP then says that it is not there."""
    uri = (
        '<CycloneDDS><Domain><General><Interfaces><NetworkInterface name="eth0"/></Interfaces>'
        "</General></Domain></CycloneDDS>"
    )
    env = _terminal(tmp_path, RMW_IMPLEMENTATION="rmw_cyclonedds_cpp", CYCLONEDDS_URI=uri)
    with _dashboard(env=env) as (url, process):
        status, config = _ask(url + "api/config")
        assert status == 200 and "selects a network interface" in config["ros_off"]
        status, said = _ask(url + "api/actions/estop", {"args": {}})
        assert status == 503 and "E-STOP NOT AVAILABLE" in said["error"][:200]
        assert "hardware E-stop" in said["error"][:200]
        _, state = _ask(url + "api/state")
        assert not state["topics"]["safety"]["estopped"], "never shown as pressed"
    assert process.stdout is not None
    assert "WARNING: telemetry only. E-STOP" in process.stdout.read()


def test_a_named_robots_dashboard_still_refuses_that_config(tmp_path: Path) -> None:
    uri = "<CycloneDDS><Domain><General><NetworkInterfaceAddress>eth0</NetworkInterfaceAddress>"
    done = CliRunner().invoke(
        app,
        ["dashboard", "--robot", "openarm"],
        env={
            "RMW_IMPLEMENTATION": "rmw_cyclonedds_cpp", "CYCLONEDDS_URI": uri,
            "ROS_DOMAIN_ID": None, "ROS_AUTOMATIC_DISCOVERY_RANGE": None,
        },
    )  # fmt: skip
    assert done.exit_code == 2 and "refusing to join" in done.stderr


def test_a_real_deploy_started_by_a_dashboard_needs_the_robots_id(tmp_path: Path) -> None:
    done = subprocess.run(
        [*_CLI, "--inprocess", "openral deploy run --config scene.yaml"],
        env=_terminal(tmp_path), capture_output=True, text=True, timeout=60, check=False,
    )  # fmt: skip
    assert done.returncode == 2, done.stdout + done.stderr
    assert "add --robot <robot_id>" in done.stderr and "E-STOP does not reach" in done.stderr


@pytest.mark.parametrize(
    ("args", "words"),
    [(("--robot", "openarm"), " deploy run"), (("--robot", "openarm"), ""), ((), "")],
)
def test_what_a_dashboard_starts_picks_its_own_domain(
    tmp_path: Path, args: tuple[str, ...], words: str
) -> None:
    """`openral estop --robot ID` looks for the robot there, also when a script deploys it."""
    say = tmp_path / "say"
    say.write_text(
        '#!/bin/sh\necho "CHILD domain=${ROS_DOMAIN_ID-none} $OTEL_EXPORTER_OTLP_PROTOCOL"'
    )
    say.chmod(0o755)
    with _dashboard(*args, "--inprocess", f"{say}{words}", env=_terminal(tmp_path)) as (
        url,
        process,
    ):
        assert _ask(url + "healthz")[0] == 200
    assert process.stdout is not None
    said = process.stdout.read()
    assert "CHILD domain=none http/protobuf" in said
    assert ("WARNING: this dashboard is on the simulation's" in said) is ("--robot" not in args)
