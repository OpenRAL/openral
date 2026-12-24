"""A manifest that declares a protection nothing implements says so when it loads."""

from __future__ import annotations

import warnings
from pathlib import Path

import pytest
import yaml
from openral_core import RobotDescription

_ROBOTS = Path(__file__).resolve().parents[2] / "robots"


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("no_go_zones", [{"vertices": [[0, 0], [1, 0], [1, 1]]}]),
        ("human_in_loop_required", ["OpenRAL/rskill-act-aloha"]),
        ("e_stop_topic", "/my_cell/estop"),
        ("cycle_time_violation_threshold_ms", 2.0),
    ],
)
def test_declaring_an_unenforced_field_warns(tmp_path: Path, field: str, value: object) -> None:
    manifest = yaml.safe_load((_ROBOTS / "openarm" / "robot.yaml").read_text())
    manifest["safety"][field] = value
    path = tmp_path / "robot.yaml"
    path.write_text(yaml.safe_dump(manifest))
    with pytest.warns(FutureWarning, match=rf"NOT ENFORCED.*safety\.{field}"):
        loaded = RobotDescription.from_yaml(str(path))
    assert getattr(loaded.safety, field) == value  # still loads: refusing is a later decision


def test_shipped_manifests_do_not_warn() -> None:
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=".*NOT ENFORCED.*")
        for path in _ROBOTS.glob("*/robot.yaml"):
            description = RobotDescription.from_yaml(str(path))
            RobotDescription.model_validate(description.model_dump())
