"""No shipped ``robot.yaml`` holds a key that loading drops: it would look like a setting."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest
import yaml
from openral_core import RobotDescription
from pydantic import BaseModel

_ROBOTS = sorted((Path(__file__).resolve().parents[2] / "robots").glob("*/robot.yaml"))


def _ignored(raw: object, loaded: object, where: str = "") -> Iterator[str]:
    """Keys of ``raw`` that ``loaded`` has no field for, at any depth."""
    if isinstance(raw, dict) and isinstance(loaded, BaseModel):
        for key, value in raw.items():
            if key in type(loaded).model_fields:
                yield from _ignored(value, getattr(loaded, key), f"{where}.{key}")
            else:
                yield f"{where}.{key}"
    elif isinstance(raw, dict) and isinstance(loaded, dict):
        for key, value in raw.items():
            yield from _ignored(value, loaded.get(key), f"{where}.{key}")
    elif isinstance(raw, list) and isinstance(loaded, list | tuple):
        for index, (value, item) in enumerate(zip(raw, loaded, strict=False)):
            yield from _ignored(value, item, f"{where}[{index}]")


@pytest.mark.parametrize("path", _ROBOTS, ids=lambda path: path.parent.name)
def test_every_key_is_read_into_the_manifest(path: Path) -> None:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert list(_ignored(raw, RobotDescription.from_yaml(str(path)))) == []
