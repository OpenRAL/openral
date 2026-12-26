"""``RobotDescription`` loads ``schema_version: "0.3"``, and ``"0.2"`` as ``"0.3"``."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml
from openral_core import RobotDescription
from openral_core.exceptions import ROSConfigError

REPO_ROOT = Path(__file__).resolve().parents[2]


def _ur5e() -> dict[str, object]:
    raw = yaml.safe_load((REPO_ROOT / "robots/ur5e/robot.yaml").read_text(encoding="utf-8"))
    assert raw["schema_version"] == "0.3"
    assert isinstance(raw, dict)
    return raw


def test_a_current_manifest_loads() -> None:
    assert RobotDescription.model_validate(_ur5e()).schema_version == "0.3"


def test_a_released_0_2_manifest_loads_as_current() -> None:
    assert RobotDescription.model_validate(
        {**_ur5e(), "schema_version": "0.2"}
    ) == RobotDescription.model_validate(_ur5e())


@pytest.mark.parametrize("version", ["0.1", "0.4", "1.0", "garbage"])
def test_any_other_schema_version_is_refused(version: str) -> None:
    raw = _ur5e()
    raw["schema_version"] = version
    with pytest.raises(ROSConfigError, match=r"'0\.3' and '0\.2' load"):
        RobotDescription.model_validate(raw)


def test_an_unknown_key_is_refused_not_dropped() -> None:
    """A misspelled or unsupported field used to validate and silently do nothing."""
    from pydantic import ValidationError

    raw = _ur5e()
    raw["arms_hoem_pose"] = {"shoulder_pan_joint": 0.0}  # misspelled on purpose
    with pytest.raises(ValidationError, match="arms_hoem_pose"):
        RobotDescription.model_validate(raw)
