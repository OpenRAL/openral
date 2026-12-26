"""``openral robot convert`` updates an old file without touching a limit or a comment."""

from __future__ import annotations

import os
import resource
import signal
from pathlib import Path

import pytest
import yaml
from openral_cli.convert import (
    ConvertError,
    convert_file,
    convert_text,
)
from openral_cli.main import app
from openral_core import RobotDescription
from openral_core.exceptions import ROSConfigError
from typer.testing import CliRunner

_REPO = Path(__file__).resolve().parents[2]
_FIXTURES = Path(__file__).parent / "fixtures" / "robot_manifests"
#: The robot.yaml of these robots exactly as OpenRAL 0.3.1 shipped them.
_OPENARM_01 = _FIXTURES / "openarm_v0.3.1.yaml"
_UR5E_01 = _FIXTURES / "ur5e_v0.3.1.yaml"

_DEAD = """\
  # The bench must never be entered.
  no_go_zones:
    - vertices: [[0, 0], [1, 0], [1, 1]]  # the bench
      height: 0.4

  e_stop_topic: /my_cell/estop  # wired to the red button
"""


def _run(*args: str) -> tuple[int, str]:
    result = CliRunner().invoke(app, ["robot", "convert", *args])
    return result.exit_code, result.output


def _with_dead_fields(source: Path) -> str:
    text = source.read_text(encoding="utf-8")
    assert text.count("\nsafety:\n") == 1
    return text.replace("\nsafety:\n", "\nsafety:\n" + _DEAD)


def _comments(text: str) -> list[str]:
    return [line.split("#", 1)[1].strip() for line in text.splitlines() if "#" in line]


def test_a_released_simulation_robot_converts_and_loads(tmp_path: Path) -> None:
    path = tmp_path / "robot.yaml"
    path.write_bytes(_OPENARM_01.read_bytes())
    with pytest.raises(ROSConfigError, match="openral robot convert"):
        RobotDescription.from_yaml(str(path))

    code, output = _run(str(path), "--write")

    assert code == 0, output
    loaded = RobotDescription.from_yaml(str(path))
    assert loaded.schema_version == "0.3"
    assert loaded.safety.joint_state_staleness_limit_s == 0.5
    assert "staleness_limit_s" not in loaded.hal.parameters.defaults
    assert (tmp_path / "robot.yaml.bak").read_bytes() == _OPENARM_01.read_bytes()


def test_a_released_real_robot_is_never_given_a_number(tmp_path: Path) -> None:
    path = tmp_path / "robot.yaml"
    path.write_bytes(_UR5E_01.read_bytes())
    code, output = _run(str(path), "--write")
    assert code == 1
    assert "safety.contact_force_threshold_n" in output  # what is left to measure
    before = yaml.safe_load(_UR5E_01.read_text(encoding="utf-8"))
    assert yaml.safe_load(path.read_text(encoding="utf-8")) == {**before, "schema_version": "0.3"}


def test_only_dead_fields_change_and_every_comment_stays() -> None:
    text = _with_dead_fields(_REPO / "robots" / "openarm" / "robot.yaml")
    done = convert_text(text)
    before, after = yaml.safe_load(text), yaml.safe_load(done.text)
    for name in ("no_go_zones", "e_stop_topic"):
        del before["safety"][name]
    assert after == before
    assert not [comment for comment in _comments(text) if comment not in done.text]
    assert "# no_go_zones:" in done.text  # what the author wrote stays readable
    assert [change for change in done.changes if "no_go_zones" in change]
    RobotDescription.model_validate(after)


def test_without_write_nothing_is_touched_and_the_change_is_shown(tmp_path: Path) -> None:
    path = tmp_path / "robot.yaml"
    path.write_bytes(_OPENARM_01.read_bytes())
    code, output = _run(str(path))
    assert code == 0
    assert "+  joint_state_staleness_limit_s: 0.5" in output
    assert "--write" in output
    assert path.read_bytes() == _OPENARM_01.read_bytes()
    assert not (tmp_path / "robot.yaml.bak").exists()


def test_an_existing_backup_is_never_overwritten(tmp_path: Path) -> None:
    path, backup = tmp_path / "robot.yaml", tmp_path / "robot.yaml.bak"
    path.write_bytes(_OPENARM_01.read_bytes())
    backup.write_text("the only good copy", encoding="utf-8")
    code, output = _run(str(path), "--write")
    assert code == 2
    assert "robot.yaml.bak" in output
    assert path.read_bytes() == _OPENARM_01.read_bytes()
    assert backup.read_text(encoding="utf-8") == "the only good copy"


def test_a_misspelled_limit_is_left_to_the_author() -> None:
    text = _OPENARM_01.read_text(encoding="utf-8").replace(
        "\nsafety:\n", "\nsafety:\n  max_ee_sped_m_s: 0.1\n"
    )
    with pytest.raises(ConvertError, match="did you mean `max_ee_speed_m_s`"):
        convert_text(text)


def test_two_different_staleness_limits_are_left_to_the_author() -> None:
    text = _OPENARM_01.read_text(encoding="utf-8").replace(
        "\nsafety:\n", "\nsafety:\n  joint_state_staleness_limit_s: 0.1\n"
    )
    with pytest.raises(ConvertError, match=r"0\.5.*0\.1"):
        convert_text(text)


@pytest.mark.parametrize(
    ("block", "text"),
    [
        ("safety", (_REPO / "scenes/deploy/so101_box.yaml").read_text(encoding="utf-8")),
        ("envelope", (_REPO / "rskills/act-aloha/rskill.yaml").read_text(encoding="utf-8")),
    ],
)
def test_scenes_and_rskills_convert_too(block: str, text: str) -> None:
    raw = yaml.safe_load(text)
    if block in raw:
        old = text.replace(f"\n{block}:\n", f"\n{block}:\n  human_in_loop_required: [x]\n")
    else:
        old = text + f"\n{block}:\n  human_in_loop_required: [x]\n"
    done = convert_text(old)
    # A skill that keeps an `envelope`, even an empty one, is refused at dispatch.
    assert yaml.safe_load(done.text) == raw
    assert done.remaining == ""


def test_a_skills_real_limit_is_left_to_the_author() -> None:
    text = (_REPO / "rskills/act-aloha/rskill.yaml").read_text(encoding="utf-8")
    limits = "\nenvelope:\n  human_in_loop_required: [x]\n  max_ee_speed_m_s: 0.1\n"
    done = convert_text(text + limits)
    assert yaml.safe_load(done.text)["envelope"] == {"max_ee_speed_m_s": 0.1}
    assert "max_ee_speed_m_s" in done.remaining and "deploy scene" in done.remaining


def test_an_empty_envelope_is_removed() -> None:
    text = (_REPO / "rskills/act-aloha/rskill.yaml").read_text(encoding="utf-8")
    done = convert_text(text + "\nenvelope: {}\n")
    assert yaml.safe_load(done.text) == yaml.safe_load(text)
    assert done.changes


def test_a_current_file_is_reported_as_current() -> None:
    for path in (_REPO / "robots").glob("*/robot.yaml"):
        done = convert_text(path.read_text(encoding="utf-8"))
        assert done.changes == [], path


def test_windows_line_endings_survive() -> None:
    done = convert_text(_OPENARM_01.read_text(encoding="utf-8").replace("\n", "\r\n"))
    assert "\n" not in done.text.replace("\r\n", "")


def test_a_file_that_cannot_be_backed_up_does_not_end_the_run(tmp_path: Path) -> None:
    stuck = tmp_path / ("r" * 247 + ".yaml")  # with ".bak" it is longer than a name may be
    good = tmp_path / "robot.yaml"
    for path in (stuck, good):
        path.write_bytes(_OPENARM_01.read_bytes())
    code, output = _run(str(stuck), str(good), "--write")
    assert code == 2
    assert f"{stuck}: " in output
    assert stuck.read_bytes() == _OPENARM_01.read_bytes()
    assert RobotDescription.from_yaml(str(good)).schema_version == "0.3"


@pytest.mark.parametrize("block", ["sensors: null", "sensors: {}", "safety: []", "safety: false"])
def test_an_empty_scene_block_of_the_wrong_type_is_not_current(block: str) -> None:
    done = convert_text(f"scene: {{id: x}}\n{block}\n")
    assert block.split(":", maxsplit=1)[0] in done.remaining


@pytest.mark.parametrize("block", ["sensors: []", "safety: null"])
def test_an_empty_scene_block_of_the_right_type_is_current(block: str) -> None:
    assert not convert_text(f"scene: {{id: x}}\n{block}\n").remaining


def test_a_driver_setting_that_no_driver_takes_is_reported(tmp_path: Path) -> None:
    text = (_REPO / "robots" / "so101_follower" / "robot.yaml").read_text(encoding="utf-8")
    assert text.count("calibrate_on_connect:") == 1
    path = tmp_path / "robot.yaml"
    path.write_text(text.replace("calibrate_on_connect:", "calibrate_on_conect:"), encoding="utf-8")
    code, output = _run(str(path))
    assert code == 1
    assert "`calibrate_on_conect` (did you mean `calibrate_on_connect`?)" in output


def test_many_nested_aliases_do_not_stall_it() -> None:
    lists = "\n".join(f"    k{i}: &a{i} [*a{i - 1}, *a{i - 1}]" for i in range(1, 60))
    text = f"scene: {{id: x}}\nhal:\n  defaults:\n    k0: &a0 [1]\n{lists}\n"
    assert convert_text(text).text == text


def test_a_removed_value_of_nested_aliases_is_shown_short() -> None:
    """20 levels: written out they are megabytes, and the old code still ends."""
    lists = "\n".join(f"    k{i}: &a{i} [*a{i - 1}, *a{i - 1}]" for i in range(1, 20))
    text = (_REPO / "robots" / "openarm" / "robot.yaml").read_text(encoding="utf-8")
    text = text.replace('schema_version: "0.3"', 'schema_version: "0.2"').replace(
        "\ncapabilities:\n",
        f"\ncapabilities:\n  has_humanoid_balance:\n    k0: &a0 [1]\n{lists}\n",
    )
    said = [c for c in convert_text(text).changes if "has_humanoid_balance" in c]
    assert len(said) == 1 and len(said[0]) < 2000


@pytest.mark.parametrize("value", ["false", "0"])
def test_an_envelope_that_is_no_mapping_does_not_end_the_run(tmp_path: Path, value: str) -> None:
    wrong, good = tmp_path / "rskill.yaml", tmp_path / "robot.yaml"
    skill = (_REPO / "rskills" / "act-aloha" / "rskill.yaml").read_text(encoding="utf-8")
    wrong.write_text(f"{skill}\nenvelope: {value}\n", encoding="utf-8")
    good.write_bytes(_OPENARM_01.read_bytes())
    code, output = _run(str(wrong), str(good), "--write")
    assert code == 2, output
    assert "`envelope` must be a mapping" in output
    assert good.read_bytes() != _OPENARM_01.read_bytes()


def test_a_private_file_stays_private_and_a_link_a_link(tmp_path: Path) -> None:
    real, link = tmp_path / "real.yaml", tmp_path / "robot.yaml"
    real.write_bytes(_OPENARM_01.read_bytes())
    real.chmod(0o600)
    link.symlink_to(real)
    code, output = _run(str(link), "--write")
    assert code == 0, output
    assert link.is_symlink()
    assert real.read_bytes() != _OPENARM_01.read_bytes()
    for path in (real, tmp_path / "robot.yaml.bak"):
        assert path.stat().st_mode & 0o777 == 0o600
    assert sorted(p.name for p in tmp_path.iterdir()) == [
        "real.yaml",
        "robot.yaml",
        "robot.yaml.bak",
    ]


def test_a_write_that_fails_leaves_the_original(tmp_path: Path) -> None:
    """A full disk, by the file size limit: the longer new file does not fit, the backup does.

    No backup is left, so that a second run is not refused.
    """
    path = tmp_path / "robot.yaml"
    original = _with_dead_fields(_OPENARM_01).encode("utf-8")
    path.write_bytes(original)
    child = os.fork()
    if child == 0:
        signal.signal(signal.SIGXFSZ, signal.SIG_IGN)
        resource.setrlimit(resource.RLIMIT_FSIZE, (len(original), len(original)))
        try:
            convert_file(path, write=True)
        except OSError:
            os._exit(7)
        os._exit(0)
    assert os.waitstatus_to_exitcode(os.waitpid(child, 0)[1]) == 7
    assert path.read_bytes() == original
    assert [p.name for p in tmp_path.iterdir()] == ["robot.yaml"]


@pytest.mark.skipif(os.geteuid() != 0, reason="only root can give a file to another user")
def test_root_leaves_the_file_to_its_owner(tmp_path: Path) -> None:
    path = tmp_path / "robot.yaml"
    path.write_bytes(_OPENARM_01.read_bytes())
    path.chmod(0o600)
    os.chown(path, 1234, 2345)
    code, output = _run(str(path), "--write")
    assert code == 0, output
    assert (path.stat().st_uid, path.stat().st_gid) == (1234, 2345)
    for written in (path, tmp_path / "robot.yaml.bak"):
        assert (written.stat().st_uid, written.stat().st_mode & 0o777) == (1234, 0o600)


def test_the_copy_is_for_the_owner_alone_and_the_file_keeps_its_mode(tmp_path: Path) -> None:
    """The copy may lie in a more open folder than the file: beside a link to it."""
    path = tmp_path / "robot.yaml"
    path.write_bytes(_OPENARM_01.read_bytes())
    path.chmod(0o664)
    convert_file(path, write=True)
    assert path.stat().st_mode & 0o777 == 0o664
    assert (tmp_path / "robot.yaml.bak").stat().st_mode & 0o777 == 0o600


def test_when_even_the_original_cannot_be_put_back_the_message_names_the_copy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "robot.yaml"
    path.write_bytes(_OPENARM_01.read_bytes())
    sync, synced = os.fsync, []

    def failing_after_the_copy(fd: int) -> None:
        synced.append(fd)
        if len(synced) > 1:
            raise OSError(5, "Input/output error")
        sync(fd)

    monkeypatch.setattr(os, "fsync", failing_after_the_copy)
    with pytest.raises(ConvertError, match=r"half written; the original is .*robot\.yaml\.bak"):
        convert_file(path, write=True)
    assert (tmp_path / "robot.yaml.bak").read_bytes() == _OPENARM_01.read_bytes()


@pytest.mark.parametrize("saved", ["in place", "as a new file", "not there for a moment"])
def test_a_change_saved_meanwhile_is_not_overwritten(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, saved: str
) -> None:
    """Even one saved while the copy is made, in place or, as many editors do, as a new file."""
    path, new = tmp_path / "robot.yaml", tmp_path / "new"
    path.write_bytes(_OPENARM_01.read_bytes())
    sync = os.fsync

    def saved_while_the_copy_is_made(fd: int) -> None:
        sync(fd)
        new.write_bytes(_OPENARM_01.read_bytes())
        if saved == "in place":
            path.write_bytes(b"newer")
        elif saved == "as a new file":
            new.replace(path)
        else:
            path.unlink()

    monkeypatch.setattr(os, "fsync", saved_while_the_copy_is_made)
    with pytest.raises(ConvertError, match="changed meanwhile"):
        convert_file(path, write=True)
    if saved == "in place":
        assert path.read_bytes() == b"newer"
    assert not path.with_name("robot.yaml.bak").exists()  # else the next run is refused


def test_the_file_stays_the_same_file(tmp_path: Path) -> None:
    """Written in place: a rename would fail on a file mounted into a container."""
    path = tmp_path / "robot.yaml"
    path.write_bytes(_OPENARM_01.read_bytes())
    before = path.stat().st_ino
    convert_file(path, write=True)
    assert path.stat().st_ino == before
    assert path.read_bytes() != _OPENARM_01.read_bytes()


def test_a_file_that_may_not_be_written_to_is_left_alone(tmp_path: Path) -> None:
    folder = tmp_path / "shared"
    folder.mkdir()
    folder.chmod(0o777)
    path = folder / "robot.yaml"
    path.write_bytes(_OPENARM_01.read_bytes())
    path.chmod(0o444)
    child = os.fork()
    if child == 0:  # by a relative path: the parents of tmp_path are the owner's alone
        try:
            os.chdir(folder)
            if os.geteuid() == 0:
                os.setgroups([])
                os.setgid(1000)
                os.setuid(1000)
            convert_file(Path("robot.yaml"), write=True)
        except PermissionError:
            os._exit(7)
        except BaseException:
            os._exit(1)
        os._exit(0)
    assert os.waitstatus_to_exitcode(os.waitpid(child, 0)[1]) == 7
    assert path.read_bytes() == _OPENARM_01.read_bytes()
    assert [p.name for p in folder.iterdir()] == ["robot.yaml"]


def test_an_interrupt_while_writing_leaves_the_copy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "robot.yaml"
    path.write_bytes(_OPENARM_01.read_bytes())
    synced: list[int] = []

    def interrupted(fd: int) -> None:
        synced.append(fd)
        if len(synced) == 2:  # the copy is synced first, then the file itself
            raise KeyboardInterrupt

    monkeypatch.setattr(os, "fsync", interrupted)
    with pytest.raises(KeyboardInterrupt):
        convert_file(path, write=True)
    assert (tmp_path / "robot.yaml.bak").read_bytes() == _OPENARM_01.read_bytes()
