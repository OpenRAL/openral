"""A file that asks for something nothing implements is refused with the reason.

The fields below were declared for a long time and read by no component, so a value in one
of them promised a behaviour that does not exist. They are gone from the schemas; a manifest
that still asks for one says so at load instead of being quietly ignored.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml
from openral_core import Action, ControlMode, ExecuteRskillTool, RobotDescription, SafetyEnvelope
from openral_core.schemas import RSkillManifest
from pydantic import ValidationError

_REPO = Path(__file__).resolve().parents[2]
_ROBOTS = _REPO / "robots"

#: field, a value that asks for something, the value ``model_dump()`` used to write.
_RETIRED_SAFETY = [
    ("no_go_zones", [{"vertices": [[0, 0], [1, 0], [1, 1]]}], []),
    ("human_in_loop_required", ["OpenRAL/rskill-act-aloha"], []),
    ("e_stop_topic", "/my_cell/estop", "/safety/e_stop"),
    ("e_stop_qos", "best_effort", "reliable"),
    ("cycle_time_violation_threshold_ms", 2.0, 5.0),
]


def _write_openarm(tmp_path: Path, field: str, value: object) -> str:
    manifest = yaml.safe_load((_ROBOTS / "openarm" / "robot.yaml").read_text())
    manifest["safety"][field] = value
    path = tmp_path / "robot.yaml"
    path.write_text(yaml.safe_dump(manifest))
    return str(path)


@pytest.mark.parametrize(("field", "value", "_default"), _RETIRED_SAFETY)
def test_a_robot_that_asks_for_a_retired_protection_is_refused(
    tmp_path: Path, field: str, value: object, _default: object
) -> None:
    path = _write_openarm(tmp_path, field, value)
    with pytest.raises(ValidationError, match=rf"{field}.*protects nothing.*delete the key"):
        RobotDescription.from_yaml(path)


@pytest.mark.parametrize(("field", "_value", "default"), _RETIRED_SAFETY)
def test_a_saved_manifest_with_the_old_default_still_loads(
    tmp_path: Path, field: str, _value: object, default: object
) -> None:
    """``openral detect`` wrote every default into the robot.yaml it generated."""
    loaded = RobotDescription.from_yaml(_write_openarm(tmp_path, field, default))
    assert field not in loaded.safety.model_dump()
    assert loaded == RobotDescription.from_yaml(str(_ROBOTS / "openarm" / "robot.yaml"))


def test_an_rskill_envelope_that_asks_for_one_is_refused() -> None:
    manifest = yaml.safe_load((_REPO / "rskills" / "act-aloha" / "rskill.yaml").read_text())
    manifest["envelope"] = {"max_ee_speed_m_s": 0.2, "no_go_zones": [{"vertices": [[0, 0]]}]}
    with pytest.raises(ValidationError, match="no_go_zones"):
        RSkillManifest.model_validate(manifest)


def test_the_error_names_every_retired_field_at_once() -> None:
    with pytest.raises(ValidationError, match="no_go_zones, e_stop_topic"):
        SafetyEnvelope.model_validate(
            {"no_go_zones": [{"vertices": [[0, 0]]}], "e_stop_topic": "/my_cell/estop"}
        )


def test_loading_does_not_change_the_callers_mapping() -> None:
    raw = {"max_ee_speed_m_s": 0.2, "no_go_zones": []}
    SafetyEnvelope.model_validate(raw)
    assert raw == {"max_ee_speed_m_s": 0.2, "no_go_zones": []}


def test_an_action_cannot_carry_a_safety_override() -> None:
    row = [[0.0] * 6]
    with pytest.raises(ValidationError, match="safety_overrides"):
        Action(
            control_mode=ControlMode.JOINT_POSITION,
            joint_targets=row,
            safety_overrides={"workspace_box": "off"},
        )
    old = Action.model_validate(
        {"control_mode": "joint_position", "joint_targets": row, "safety_overrides": {}}
    )
    assert "safety_overrides" not in old.model_dump()


def test_execute_rskill_does_not_offer_a_tolerance_nothing_reads() -> None:
    assert "progress_tolerance" not in ExecuteRskillTool.model_json_schema()["properties"]
    call = {"tool": "execute_rskill", "rskill_id": "OpenRAL/rskill-act-aloha"}
    with pytest.raises(ValidationError, match="progress_tolerance"):
        ExecuteRskillTool.model_validate(call | {"progress_tolerance": 0.1})
    # A call recorded before the field was retired still decodes.
    assert ExecuteRskillTool.model_validate(call | {"progress_tolerance": None})
