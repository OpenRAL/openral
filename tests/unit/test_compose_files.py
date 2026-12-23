"""The repo's docker-compose files: what they mount and what they publish."""

from __future__ import annotations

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
