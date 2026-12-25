"""A safety setting nobody can enforce is refused, wherever a file can carry one.

A misspelled limit used to be dropped, so ``max_ee_sped_m_s: 0.1`` left the arm at the
0.5 m/s default.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml
from openral_core import (
    BenchmarkScene,
    DeployScene,
    RobotDescription,
    SafetyEnvelope,
    SimScene,
    load_scene_strict,
)
from openral_core.exceptions import ROSConfigError
from openral_core.schemas import RSkillManifest
from pydantic import ValidationError

_REPO = Path(__file__).resolve().parents[2]
_ROBOT = _REPO / "robots" / "openarm" / "robot.yaml"
_SKILL = _REPO / "rskills" / "act-aloha" / "rskill.yaml"
_SCENE = _REPO / "scenes" / "deploy" / "so101_box.yaml"


def _copy(tmp_path: Path, source: Path, block: str, **entries: object) -> Path:
    raw = yaml.safe_load(source.read_text(encoding="utf-8"))
    raw[block] = {**(raw.get(block) or {}), **entries}
    path = tmp_path / source.name
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    return path


def _assert_names_all_three(message: str, path: Path) -> None:
    assert "max_ee_sped_m_s" in message
    assert str(path) in message
    assert "did you mean `max_ee_speed_m_s`?" in message


def test_a_robot_file_with_a_misspelled_limit_is_refused(tmp_path: Path) -> None:
    path = _copy(tmp_path, _ROBOT, "safety", max_ee_sped_m_s=0.1)
    with pytest.raises(ValidationError) as caught:
        RobotDescription.from_yaml(str(path))
    _assert_names_all_three(str(caught.value), path)


def test_an_rskill_file_with_a_misspelled_limit_is_refused(tmp_path: Path) -> None:
    path = _copy(tmp_path, _SKILL, "envelope", max_ee_sped_m_s=0.1)
    with pytest.raises(ValidationError) as caught:
        RSkillManifest.from_yaml(str(path))
    _assert_names_all_three(str(caught.value), path)


def test_a_deploy_scene_with_a_misspelled_limit_is_refused(tmp_path: Path) -> None:
    path = _copy(tmp_path, _SCENE, "safety", max_ee_sped_m_s=0.1)
    with pytest.raises(ROSConfigError) as caught:
        load_scene_strict(str(path), DeployScene)
    _assert_names_all_three(str(caught.value), path)


def test_a_key_like_no_setting_lists_the_settings() -> None:
    with pytest.raises(ValidationError, match=r"`zzz` is not a setting of .*max_torque_nm"):
        SafetyEnvelope.model_validate({"zzz": 1})


def test_the_published_schema_forbids_unknown_keys_too() -> None:
    assert SafetyEnvelope.model_json_schema()["additionalProperties"] is False


def test_a_dead_field_says_how_to_convert_the_file(tmp_path: Path) -> None:
    path = _copy(tmp_path, _ROBOT, "safety", e_stop_topic="/my_cell/estop")
    with pytest.raises(ValidationError) as caught:
        RobotDescription.from_yaml(str(path))
    message = str(caught.value)
    assert "never did anything" in message
    assert f"openral robot convert {path}" in message


def test_every_file_in_the_tree_still_loads() -> None:
    for path in sorted(_REPO.glob("robots/*/robot.yaml")):
        assert RobotDescription.from_yaml(str(path)).schema_version == "0.3"
        assert yaml.safe_load(path.read_text(encoding="utf-8"))["schema_version"] == "0.3"
    for path in sorted(_REPO.glob("rskills/*/rskill.yaml")):
        RSkillManifest.from_yaml(str(path))
    for path in sorted(_REPO.glob("scenes/deploy/*.yaml")):
        load_scene_strict(str(path), DeployScene)
    for path in sorted(_REPO.glob("scenes/sim/*.yaml")):
        load_scene_strict(str(path), SimScene)
    for path in sorted(_REPO.glob("scenes/benchmark/*.yaml")):
        load_scene_strict(str(path), BenchmarkScene)
