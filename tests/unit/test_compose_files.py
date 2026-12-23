"""The repo's docker-compose files: what they mount and what they publish."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pytest
import yaml

_REPO = Path(__file__).resolve().parents[2]
_FILES = [_REPO / "docker-compose.dev.yml", _REPO / "docker/inference/docker-compose.yaml"]


def _services(path: Path) -> dict[str, dict[str, Any]]:
    services: dict[str, dict[str, Any]] = yaml.safe_load(path.read_text())["services"]
    return services


@pytest.mark.parametrize("path", _FILES, ids=lambda p: p.name)
def test_every_mounted_repo_path_exists(path: Path) -> None:
    """Docker creates a missing bind source as an empty root-owned directory."""
    for name, service in _services(path).items():
        for volume in service.get("volumes", []):
            source = volume.split(":")[0]
            if source.startswith("."):
                assert (path.parent / source).exists(), f"{name} mounts {source}, which is missing"


def test_the_dev_stack_binds_to_this_machine_by_default() -> None:
    services = _services(_REPO / "docker-compose.dev.yml")
    for name, service in services.items():
        for port in service.get("ports", []):
            assert port.startswith("${OPENRAL_DEV_STACK_BIND:-127.0.0.1}:"), (name, port)


def test_the_dev_shell_reaches_the_collector_on_the_host_network() -> None:
    """`network_mode: host` has no compose DNS: a service name does not resolve there."""
    services = _services(_REPO / "docker-compose.dev.yml")
    shell = services["openral-dev"]
    assert shell["network_mode"] == "host"
    endpoint = next(e for e in shell["environment"] if e.startswith("OTEL_EXPORTER_OTLP_ENDPOINT="))
    assert not any(f"//{name}:" in endpoint for name in services), endpoint


def test_the_dev_image_installs_only_what_the_lockfile_pins() -> None:
    """`uv sync --frozen || uv sync` turned any failure into an unlocked resolve."""
    syncs = [
        line.strip()
        for line in (_REPO / "Dockerfile.dev").read_text().splitlines()
        if "uv sync" in line and not line.lstrip().startswith("#")
    ]
    assert syncs, "Dockerfile.dev no longer syncs"
    assert all(line.count("uv sync") == line.count("--frozen") for line in syncs), syncs


def test_the_inference_image_example_command_reaches_deploy_run() -> None:
    """The image's entrypoint is the bare `openral` CLI: a command names `deploy` itself."""
    from openral_cli.main import app
    from typer.testing import CliRunner

    compose = (_REPO / "docker/inference/docker-compose.yaml").read_text()
    example = re.search(r"`command: (\[[^`]+\])`", compose)
    assert example is not None
    argv = json.loads(example.group(1))
    result = CliRunner().invoke(app, [*argv[: argv.index("--config")], "--help"])
    assert result.exit_code == 0, result.output
    assert argv[:2] == ["deploy", "run"]
