"""A key that is not a setting is refused in every block of a robot file, with its path.

``SensorSpec`` and ``IntrinsicsPinhole`` are also read from scenes and unit files, which
get the same refusal. Files that OpenRAL 0.4.0 wrote or shipped keep loading.
"""

from __future__ import annotations

import gzip
import json
import warnings
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import yaml
from openral_cli.convert import ConvertError, convert_text
from openral_core import DeployScene, RobotDescription, load_scene_strict
from openral_core.exceptions import ROSConfigError
from openral_core.schemas import RobotUnit
from openral_hal.resolver import refuse_unknown_hal_defaults
from pydantic import ValidationError

_REPO = Path(__file__).resolve().parents[2]
_FIXTURES = Path(__file__).parent / "fixtures" / "robot_manifests"
_ALOHA = _REPO / "robots" / "aloha_agilex" / "robot.yaml"
_SCENE = _REPO / "scenes" / "deploy" / "openarm_tabletop.yaml"
_UNIT = _REPO / "robots" / "so101_follower" / "units" / "bench_laptop.yaml"

#: (blocks to walk to, misspelled key, closest real one), one per block of a robot file.
_BLOCKS: list[tuple[tuple[str | int, ...], str, str]] = [
    (("joints", 1), "velocity_limt", "velocity_limit"),
    (("end_effectors", 0), "max_grip_force", "max_grip_force_n"),
    (("sensors", 0), "parent_fram", "parent_frame"),
    (("sensors", 0, "intrinsics"), "widt", "width"),
    (("capabilities",), "embodiment_tag", "embodiment_tags"),
    (("observation_spec",), "state_shap", "state_shape"),
    (("action_spec",), "control_freq", "control_freq_hz"),
    (("sensor_bundles", 0), "sensor", "sensors"),
    (("compute_local",), "gpu_vram", "gpu_vram_gb"),
]


def _misspelled(at: tuple[str | int, ...], key: str) -> dict[str, Any]:
    """The Agilex Aloha's file with one key added at ``at``."""
    raw: dict[str, Any] = yaml.safe_load(_ALOHA.read_text(encoding="utf-8"))
    raw.setdefault("sensor_bundles", [{"bundle_name": "cameras", "sensors": []}])
    raw.setdefault("compute_local", {})
    block: Any = raw
    for part in at:
        block = block[part]
    block[key] = 1
    return raw


def _write(tmp_path: Path, raw: object) -> Path:
    path = tmp_path / "file.yaml"
    path.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")
    return path


def _assert_named(message: str, path: Path, where: str, near: str) -> None:
    assert str(path) in message
    assert where in message
    assert f"did you mean `{near}`?" in message


@pytest.mark.parametrize(("at", "key", "near"), _BLOCKS, ids=str)
def test_every_block_of_a_robot_file_refuses_a_misspelled_key(
    tmp_path: Path, at: tuple[str | int, ...], key: str, near: str
) -> None:
    raw = _misspelled(at, key)
    path = _write(tmp_path, raw)
    where = ".".join(str(part) for part in (*at, key))
    with pytest.raises(ValidationError) as caught:
        RobotDescription.from_yaml(str(path))
    _assert_named(str(caught.value), path, where, near)

    # The converter leaves the choice to the author and says the same.
    with pytest.raises(ConvertError) as refused:
        convert_text(path.read_text(encoding="utf-8"), path=path)
    _assert_named(str(refused.value), path, where, near)


def test_all_misspelled_keys_are_reported_at_once(tmp_path: Path) -> None:
    raw = _misspelled(("joints", 0), "velocity_limt")
    raw["joints"][3]["effort_limt"] = 1
    with pytest.raises(ValidationError) as caught:
        RobotDescription.from_yaml(str(_write(tmp_path, raw)))
    assert [error["loc"] for error in caught.value.errors()] == [
        ("joints", 0, "velocity_limt"),
        ("joints", 3, "effort_limt"),
    ]


@pytest.mark.parametrize(
    ("at", "where"),
    [((), "sensors.0.parent_fram"), (("intrinsics",), "sensors.0.intrinsics.parent_fram")],
)
def test_a_scene_camera_with_an_unknown_key_is_refused(
    tmp_path: Path, at: tuple[str, ...], where: str
) -> None:
    raw = yaml.safe_load(_SCENE.read_text(encoding="utf-8"))
    raw["sensors"] = yaml.safe_load(_ALOHA.read_text(encoding="utf-8"))["sensors"][:1]
    block = raw["sensors"][0]
    for part in at:
        block = block[part]
    block["parent_fram"] = "world"
    path = _write(tmp_path, raw)
    loaders: tuple[Callable[[], DeployScene], ...] = (
        lambda: load_scene_strict(str(path), DeployScene),
        lambda: DeployScene.from_yaml(str(path)),
    )
    for load in loaders:
        with pytest.raises((ROSConfigError, ValidationError)) as caught:
            load()
        assert str(path) in str(caught.value)
        assert where in str(caught.value)
        assert "Correct the key or delete it" in str(caught.value)
        assert "convert" not in str(caught.value)  # nothing converts a scene's cameras
    with pytest.raises(ConvertError, match=where):
        convert_text(path.read_text(encoding="utf-8"))


def test_a_unit_file_with_an_unknown_intrinsics_key_is_refused(tmp_path: Path) -> None:
    raw = yaml.safe_load(_UNIT.read_text(encoding="utf-8"))
    camera = yaml.safe_load(_ALOHA.read_text(encoding="utf-8"))["sensors"][0]
    raw["sensors"][0]["intrinsics"] = {**camera["intrinsics"], "distortion_coeff": [0.1]}
    path = _write(tmp_path, raw)
    with pytest.raises(ValidationError) as caught:
        RobotUnit.from_yaml(str(path))
    _assert_named(
        str(caught.value), path, "sensors.0.intrinsics.distortion_coeff", "distortion_coeffs"
    )
    assert "convert" not in str(caught.value)


#: Every robot file that 0.4.0's ``openral detect`` writes (robot_files_written_v0.4.0.SOURCE.txt).
_WRITTEN_BY_0_4_0 = [
    json.loads(line)
    for line in gzip.decompress((_FIXTURES / "robot_files_written_v0.4.0.jsonl.gz").read_bytes())
    .decode()
    .splitlines()
]


def test_the_0_4_0_fixture_holds_every_robot_it_shipped() -> None:
    assert len({raw["name"] for raw in _WRITTEN_BY_0_4_0}) == 26


@pytest.mark.parametrize("raw", _WRITTEN_BY_0_4_0, ids=lambda raw: raw["name"])
def test_a_robot_file_that_0_4_0_wrote_still_starts_and_converts(
    tmp_path: Path, raw: dict[str, Any]
) -> None:
    source = tmp_path / raw["name"] / "robot.yaml"
    source.parent.mkdir()
    source.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")
    if raw["name"] == "openamrobot_v2":  # it imports the arms' collision shapes
        (tmp_path / "openarm").symlink_to(_REPO / "robots" / "openarm")
    replaced = raw["assets"]["mjcf"] == "menagerie:trossen_wx250s"
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        before = RobotDescription.from_yaml(str(source))
        refuse_unknown_hal_defaults(before, mode="real")
    messages = [str(entry.message) for entry in caught]
    assert len(messages) == replaced
    if replaced:
        assert before.assets.mjcf == "rd:widow_mj_description"
        assert f"{source}: `assets.mjcf: menagerie:trossen_wx250s`" in messages[0]
        assert "openral robot convert" in messages[0]

    done = convert_text(source.read_text(encoding="utf-8"), path=source)
    assert done.remaining == ""
    said = "assets.mjcf: menagerie:trossen_wx250s to rd:widow_mj_description, which replaced it."
    assert (said in done.changes) == replaced
    source.write_text(done.text, encoding="utf-8")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert RobotDescription.from_yaml(str(source)) == before


def test_the_current_format_refuses_a_replaced_value(tmp_path: Path) -> None:
    raw = next(raw for raw in _WRITTEN_BY_0_4_0 if raw["name"] == "widowx")
    path = _write(tmp_path, {**raw, "schema_version": "0.3"})
    with pytest.raises(ValidationError, match="menagerie:trossen_wx250s"):
        RobotDescription.from_yaml(str(path))


@pytest.mark.parametrize(
    ("name", "ignored"),
    [
        ("gr1", {"has_humanoid_balance": 1, "grasp_force_n": 2}),
        ("openamrobot_v2", {"origin_xyz": 2, "origin_rpy": 2, "axis_xyz": 2}),
    ],
)
def test_a_copy_of_a_shipped_0_4_0_robot_file_still_starts_and_converts(
    tmp_path: Path, name: str, ignored: dict[str, int]
) -> None:
    source = tmp_path / name / "robot.yaml"
    source.parent.mkdir()
    source.write_bytes((_FIXTURES / f"{name}_v0.4.0.yaml").read_bytes())
    (tmp_path / "openarm").symlink_to(_REPO / "robots" / "openarm")  # it imports these arms
    with pytest.warns(FutureWarning, match="never did anything") as caught:
        before = RobotDescription.from_yaml(str(source))
        refuse_unknown_hal_defaults(before, mode="real")
    messages = [str(warning.message) for warning in caught]
    for key, count in ignored.items():
        assert len([message for message in messages if f"{key}`" in message]) == count, key
    assert all(str(source) in message for message in messages)

    text = source.read_text(encoding="utf-8")
    done = convert_text(text, path=source)
    assert done.remaining == ""
    for key, count in ignored.items():
        said = [change for change in done.changes if f"{key}: commented out (was " in change]
        assert len(said) == count, key
        assert done.text.count(f"# {key}:") >= count
    source.write_text(done.text, encoding="utf-8")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert RobotDescription.from_yaml(str(source)) == before


def test_the_current_format_refuses_the_keys_older_files_may_hold(tmp_path: Path) -> None:
    raw = yaml.safe_load((_FIXTURES / "gr1_v0.4.0.yaml").read_text(encoding="utf-8"))
    path = _write(tmp_path, {**raw, "schema_version": "0.3"})
    with pytest.raises(ValidationError, match=r"end_effectors\.0\.grasp_force_n"):
        RobotDescription.from_yaml(str(path))
