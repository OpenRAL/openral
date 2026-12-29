"""Unit tests for ``openral deploy run``."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest
import yaml
from openral_cli import deploy_sim as _deploy_sim
from openral_cli.deploy_sim import LaunchInvocation
from openral_cli.main import app
from typer.testing import CliRunner

_REPO_ROOT = Path(__file__).resolve().parents[2]


def _write_deploy_scene_yaml(
    tmp_path: Path, *, robot_id: str = "so100_follower", robot_unit: str | None = None
) -> Path:
    """Write a minimal, schema-valid DeployScene YAML."""
    out = tmp_path / "deploy_scene.yaml"
    unit = f"robot_unit: {robot_unit}\n" if robot_unit else ""
    out.write_text(
        f"scene:\n  id: deploy/zero\n  backend: mujoco\nrobot_id: {robot_id}\n{unit}",
        encoding="utf-8",
    )
    return out


def test_help_renders() -> None:
    result = CliRunner().invoke(app, ["deploy", "run", "--help"])
    assert result.exit_code == 0, result.output
    assert "--config" in result.output
    assert "--robot" in result.output
    assert "--dry-run" in result.output
    assert "DeployScene" in result.output


def test_missing_config_path_fails() -> None:
    result = CliRunner().invoke(app, ["deploy", "run", "--config", "/tmp/does-not-exist.yaml"])
    assert result.exit_code != 0
    assert "config" in result.output.lower()


def test_sim_only_robot_fails_fast(tmp_path: Path) -> None:
    config = _write_deploy_scene_yaml(tmp_path, robot_id="g1")
    result = CliRunner().invoke(app, ["deploy", "run", "--config", str(config)])
    assert result.exit_code != 0
    assert "g1" in result.output


def test_real_mode_shells_launch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, LaunchInvocation] = {}

    def _fake_run(invocation: LaunchInvocation, *, run_preflight: bool = True) -> int:
        captured["inv"] = invocation
        return 0

    monkeypatch.setattr(_deploy_sim, "run_launch_invocation", _fake_run)

    config = _write_deploy_scene_yaml(tmp_path, robot_id="so100_follower")
    result = CliRunner().invoke(app, ["deploy", "run", "--config", str(config)])

    assert result.exit_code == 0, result.output
    inv = captured["inv"]
    assert inv.robot_id == "so100_follower"
    assert "sim_robot_yaml" not in inv.hal_params


def test_real_mode_forwards_foxglove_and_initial_task(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    captured: dict[str, LaunchInvocation] = {}

    def _fake_run(invocation: LaunchInvocation, *, run_preflight: bool = True) -> int:
        captured["inv"] = invocation
        return 0

    monkeypatch.setattr(_deploy_sim, "run_launch_invocation", _fake_run)
    config = _write_deploy_scene_yaml(tmp_path)
    result = CliRunner().invoke(
        app,
        [
            "deploy",
            "run",
            "--config",
            str(config),
            "--foxglove",
            "--foxglove-port",
            "9876",
            "--initial-task",
            "place-box-on-shelf",
        ],
    )

    assert result.exit_code == 0, result.output
    inv = captured["inv"]
    assert inv.enable_foxglove is True
    assert inv.foxglove_port == 9876
    assert inv.initial_task_prompt == "place-box-on-shelf"


def test_real_mode_dry_run_prints_launch_without_shelling(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def _fail_run(invocation: LaunchInvocation, *, run_preflight: bool = True) -> int:
        raise AssertionError("dry-run must not shell ros2 launch")

    monkeypatch.setattr(_deploy_sim, "run_launch_invocation", _fail_run)

    config = _write_deploy_scene_yaml(tmp_path, robot_id="so100_follower")
    result = CliRunner().invoke(app, ["deploy", "run", "--config", str(config), "--dry-run"])

    assert result.exit_code == 0, result.output
    assert "hal_mode=real" in result.output
    assert "hal_params:" in result.output
    assert "argv:" in result.output


def test_real_mode_forwards_deploy_config_for_sensor_leg(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`deploy run` forwards its --config path as the `deploy_config` launch arg.

    The runtime node opens the deploy config's `sensors:` readers from that
    path and publishes the physical cameras onto
    /openral/cameras/<sensor_id>/image — without it a real deploy has no
    camera publisher at all (the sim HAL bridge only exists in sim mode).
    """
    captured: dict[str, LaunchInvocation] = {}

    def _fake_run(invocation: LaunchInvocation, *, run_preflight: bool = True) -> int:
        captured["inv"] = invocation
        return 0

    monkeypatch.setattr(_deploy_sim, "run_launch_invocation", _fake_run)

    config = _write_deploy_scene_yaml(
        tmp_path, robot_id="so101_follower", robot_unit="bench_laptop"
    )
    result = CliRunner().invoke(app, ["deploy", "run", "--config", str(config)])

    assert result.exit_code == 0, result.output
    inv = captured["inv"]
    assert f"deploy_config:={config.resolve()}" in inv.argv_template


def test_deploy_validate_flags_missing_calibration(tmp_path: Path) -> None:
    """`deploy validate` errors when a serial HAL has no calibration (the exact
    gap that fails at runtime with 'has no calibration registered')."""
    config = tmp_path / "scene.yaml"
    config.write_text(
        "scene:\n  id: so101_bench\n"
        "robot_id: so101_follower\nrobot_unit: bench_laptop\n"
        "hal:\n  defaults:\n    port: /dev/ttyACM0\n    calibrate_on_connect: false\n",
        encoding="utf-8",
    )
    result = CliRunner().invoke(app, ["deploy", "validate", "--config", str(config)])
    assert result.exit_code != 0, result.output
    assert "calibration" in result.output.lower()


def test_deploy_validate_refuses_a_robot_with_units_but_no_unit_selected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """SO-101 camera bindings are per host: a real deploy that names no unit is refused."""
    monkeypatch.delenv("OPENRAL_ROBOT_UNIT", raising=False)
    config = tmp_path / "scene.yaml"
    config.write_text(
        "scene:\n  id: so101_bench\nrobot_id: so101_follower\n"
        "hal:\n  defaults:\n    port: /dev/ttyACM0\n",
        encoding="utf-8",
    )
    result = CliRunner().invoke(app, ["deploy", "validate", "--config", str(config)])
    assert result.exit_code != 0, result.output
    assert "none is selected" in " ".join(result.output.split())


def test_deploy_validate_ready_with_committed_calibration(tmp_path: Path) -> None:
    """A scene `hal:` binding with a committed calibration passes validation
    (no --hal needed); a not-attached device is a warning, not an error."""
    (tmp_path / "calibration").mkdir()
    (tmp_path / "calibration" / "so_follower.json").write_text("{}", encoding="utf-8")
    config = tmp_path / "scene.yaml"
    config.write_text(
        "scene:\n  id: so101_bench\n"
        "robot_id: so101_follower\nrobot_unit: bench_laptop\n"
        "hal:\n  defaults:\n    port: /dev/ttyACM0\n    id: so_follower\n"
        "    calibration_dir: calibration\n    calibrate_on_connect: false\n",
        encoding="utf-8",
    )
    result = CliRunner().invoke(app, ["deploy", "validate", "--config", str(config)])
    assert result.exit_code == 0, result.output
    assert "ready" in result.output.lower()
    # The cameras are the manifest's, bound there too: the scene declares none.
    assert "declare no sensors" not in result.output
    assert "no deploy_binding" not in result.output


def test_deploy_validate_refuses_a_scene_naming_a_robot_camera(tmp_path: Path) -> None:
    """A deploy scene never touches a robot camera: a `sensors:` entry reusing the
    manifest's `wrist` name fails validation instead of rebinding it."""
    config = tmp_path / "scene.yaml"
    config.write_text(
        "scene:\n  id: so101_bench\n"
        "robot_id: so101_follower\n"
        "sensors:\n  - name: wrist\n    modality: rgb\n"
        "    frame_id: wrist_camera\n    rate_hz: 30.0\n"
        "    deploy_binding: {backend: opencv_thread, backend_params: {device: /dev/video0}}\n",
        encoding="utf-8",
    )
    result = CliRunner().invoke(app, ["deploy", "validate", "--config", str(config)])
    assert result.exit_code != 0, result.output
    assert "'wrist'" in result.output
    assert "defined by the robot manifest" in result.output


def test_sim_mode_forwards_deploy_config_for_boot_timeout() -> None:
    """`deploy sim` forwards its --config path as `deploy_config` too.

    It used to be appended only on `hal_mode == "real"`, so on the sim path the
    launch's `hal_transition_timeout_s("")` fell back to the 300 s floor and a
    scene's `backend_options.boot_timeout_s` (1200 s for a cold Isaac Sim boot)
    was silently ignored. The real-only camera leg is gated on `hal_mode` inside
    the launch instead. Drives the real CLI on a real shipped scene (--dry-run
    prints the launch argv without shelling ros2).
    """
    from openral_hal.sim_bringup import (
        HAL_TRANSITION_TIMEOUT_FLOOR_S,
        hal_transition_timeout_s,
    )

    repo = Path(__file__).resolve().parents[2]
    config = (repo / "scenes/deploy/isaac_franka_urdf.yaml").resolve()
    result = CliRunner(env={"COLUMNS": "100000"}).invoke(
        app, ["deploy", "sim", "--config", str(config), "--dry-run"]
    )

    assert result.exit_code == 0, result.output
    assert f"deploy_config:={config}" in result.output
    # ...and what the launch derives from it is the scene's budget, not the floor.
    assert float(hal_transition_timeout_s(str(config))) > HAL_TRANSITION_TIMEOUT_FLOOR_S


def test_deploy_list_skips_gitignored_local_operator_copies(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import openral_rskill.loader

    repo = Path(__file__).resolve().parents[2]
    deploy = tmp_path / "scenes" / "deploy"
    (deploy / "local").mkdir(parents=True)
    (deploy / "calibration").mkdir()
    for rel in ("openarm_bench.yaml", "calibration/openarm.yaml", "local/openarm_bench.yaml"):
        (deploy / rel).write_text((repo / "scenes/deploy/openarm_bench.yaml").read_text())
    monkeypatch.setattr(openral_rskill.loader, "find_repo_root_from", lambda _p: tmp_path)

    result = CliRunner().invoke(app, ["deploy", "list"])
    assert result.exit_code == 0, result.output
    assert result.output.split() == [
        "scenes/deploy/calibration/openarm.yaml",
        "scenes/deploy/openarm_bench.yaml",
    ]


def _so101_with(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, file: str, extra: str) -> Path:
    """The SO-101's folder as ``$OPENRAL_ROBOTS_DIR`` holds it, ``extra`` added to ``file``."""
    robots = tmp_path / "robots"
    shutil.copytree(_REPO_ROOT / "robots" / "so101_follower", robots / "so101_follower")
    path = robots / "so101_follower" / file
    text = path.read_text(encoding="utf-8")
    path.write_text(text.replace("\nsafety:\n", f"\nsafety:\n{extra}", 1), encoding="utf-8")
    if path.read_text(encoding="utf-8") == text:
        path.write_text(f"{text}\n{extra}", encoding="utf-8")
    monkeypatch.setenv("OPENRAL_ROBOTS_DIR", str(robots))
    return path


@pytest.mark.parametrize("mode", ["run", "sim"])
@pytest.mark.parametrize(
    ("file", "extra", "said"),
    [
        (
            "robot.yaml",
            "  max_ee_sped_m_s: 0.1\n",
            ["safety.max_ee_sped_m_s: ", "did you mean `max_ee_speed_m_s`?"],
        ),
        (
            "robot.yaml",
            "  max_base_linear_speed_m_s: fast\n",
            ["safety.max_base_linear_speed_m_s: ", "valid number"],
        ),
        ("robot.yaml", "  - [\n", ["line "]),
        ("units/bench_laptop.yaml", "sensrs: []\n", ["sensrs: "]),
    ],
    ids=["misspelled", "no-number", "no-yaml", "unit"],
)
def test_a_mistake_in_the_robots_file_is_one_readable_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
    file: str,
    extra: str,
    said: list[str],
) -> None:
    """It ended in a traceback, the message at the bottom."""
    path = _so101_with(monkeypatch, tmp_path, file, extra)
    scene = _REPO_ROOT / "scenes" / "deploy" / "so101_bench.yaml"
    result = CliRunner(env={"COLUMNS": "100000"}).invoke(
        app, ["deploy", mode, "--config", str(scene), "--dry-run"]
    )
    assert isinstance(result.exception, SystemExit), repr(result.exception)
    assert result.exit_code == 1
    assert result.output.count(str(path)) == 1, result.output
    for part in said:
        assert part in result.output


def test_a_unit_files_sensor_that_the_robot_lacks_names_the_unit_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = _so101_with(monkeypatch, tmp_path, "units/bench_laptop.yaml", "")
    text = path.read_text(encoding="utf-8")
    path.write_text(text.replace("sensors:\n", "sensors:\n  - {name: tpo}\n", 1), encoding="utf-8")
    scene = str(_REPO_ROOT / "scenes" / "deploy" / "so101_bench.yaml")
    result = CliRunner(env={"COLUMNS": "100000"}).invoke(
        app, ["deploy", "run", "--config", scene, "--dry-run"]
    )
    assert result.exit_code == 1, result.output
    assert f"{path}: sensor overlay(s) 'tpo' name no robot-manifest sensor" in result.output


@pytest.mark.parametrize("mode", ["run", "sim"])
@pytest.mark.parametrize("file", ["robot.yaml", "units/bench_laptop.yaml"])
def test_a_robots_file_that_is_not_utf_8_is_one_readable_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str, file: str
) -> None:
    path = _so101_with(monkeypatch, tmp_path, file, "")
    path.write_bytes("# Prüfstand\n".encode("latin-1") + path.read_bytes())
    scene = str(_REPO_ROOT / "scenes" / "deploy" / "so101_bench.yaml")
    result = CliRunner(env={"COLUMNS": "100000"}).invoke(
        app, ["deploy", mode, "--config", scene, "--dry-run"]
    )
    assert isinstance(result.exception, SystemExit), repr(result.exception)
    assert f"failed to load {path}: not UTF-8 text" in result.output, result.output


@pytest.mark.parametrize("argv", [["run", "--dry-run"], ["validate"]], ids=["run", "validate"])
@pytest.mark.parametrize("place", ["robot", "scene", "--hal"])
@pytest.mark.parametrize("loads", [True, False])
def test_a_misspelled_driver_setting_does_not_reach_a_real_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, argv: list[str], place: str, loads: bool
) -> None:
    """The setting was dropped, and the driver opened its default port."""
    path = _so101_with(monkeypatch, tmp_path, "robot.yaml", "")
    (tmp_path / "openral_broken_sim.py").write_text("raise ImportError('gone')\n", "utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    scene = tmp_path / "scene.yaml"
    text = (_REPO_ROOT / "scenes" / "deploy" / "so101_bench.yaml").read_text(encoding="utf-8")
    if place == "scene":
        text = text.replace("    port: ", "    prot: ", 1)
    scene.write_text(text, encoding="utf-8")
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if place == "robot":
        data["hal"].setdefault("parameters", {}).setdefault("defaults", {})["prot"] = "/dev/x"
    if not loads:
        data["hal"]["sim"] = "openral_broken_sim:Hal"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    extra = ["--hal", "prot=/dev/x"] if place == "--hal" else []
    result = CliRunner(env={"COLUMNS": "100000"}).invoke(
        app, ["deploy", *argv, "--config", str(scene), *extra]
    )
    assert isinstance(result.exception, SystemExit), repr(result.exception)
    assert result.exit_code == 1, result.output
    assert "`prot` (did you mean `port`?)" in result.output, result.output
    assert ("openral_broken_sim" in result.output) is not loads, result.output


def test_rskill_check_and_dataset_convert_name_a_mistake_in_the_robots_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = str(_so101_with(monkeypatch, tmp_path, "robot.yaml", "  max_ee_sped_m_s: 0.1\n"))
    bag = tmp_path / "bag.mcap"  # the robot's file is read first
    bag.touch()
    for argv in (
        ["rskill", "check", "act-aloha", "--robot", path],
        ["dataset", "from-bag", str(bag), "--robot", path, "--output", str(tmp_path / "out")],
    ):
        result = CliRunner(env={"COLUMNS": "100000"}).invoke(app, argv)
        assert isinstance(result.exception, SystemExit), repr(result.exception)
        assert result.exit_code == 1, result.output
        assert "did you mean `max_ee_speed_m_s`?" in result.output


def test_a_message_with_square_brackets_is_printed_whole(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Rich takes ``[a-z0-9]`` for markup and left it out."""
    path = _so101_with(monkeypatch, tmp_path, "robot.yaml", "  max_ee_sped_m_s: 0.1\n")
    text = path.read_text(encoding="utf-8")
    path.write_text(text.replace('"generic/usb_uvc_rgb"', '"RealSense D455"'), encoding="utf-8")
    scene = str(_REPO_ROOT / "scenes" / "deploy" / "so101_bench.yaml")
    for argv in (
        ["deploy", "run", "--config", scene, "--dry-run"],
        ["deploy", "sim", "--config", scene, "--dry-run"],
        ["deploy", "validate", "--config", scene],
        ["rskill", "check", "act-aloha", "--robot", str(path)],
    ):
        result = CliRunner(env={"COLUMNS": "100000"}).invoke(app, argv)
        assert result.exit_code == 1, result.output
        assert "'^[a-z0-9][a-z0-9_-]*/[a-z0-9][a-z0-9_.-]*$'" in result.output, result.output


def test_a_mistake_in_a_robot_whose_geometry_is_imported_names_that_robot(tmp_path: Path) -> None:
    for robot in ("openarm", "openamrobot_v2"):
        (tmp_path / robot).mkdir()
        shutil.copy(_REPO_ROOT / "robots" / robot / "robot.yaml", tmp_path / robot)
    source = tmp_path / "openarm" / "robot.yaml"
    text = source.read_text(encoding="utf-8")
    source.write_text(
        text.replace("\nsafety:\n", "\nsafety:\n  max_base_linear_speed_m_s: fast\n", 1),
        encoding="utf-8",
    )
    result = CliRunner(env={"COLUMNS": "100000"}).invoke(
        app,
        ["rskill", "check", "act-aloha", "--robot", str(tmp_path / "openamrobot_v2/robot.yaml")],
    )
    assert result.exit_code == 1, result.output
    assert "collision_geometry_imports.openarm.safety.max_base_linear_speed_m_s: " in result.output
    source.write_bytes(b"\xff")
    result = CliRunner(env={"COLUMNS": "100000"}).invoke(
        app,
        ["rskill", "check", "act-aloha", "--robot", str(tmp_path / "openamrobot_v2/robot.yaml")],
    )
    assert result.exit_code == 1, result.output
    assert "collision_geometry_imports.openarm: its robot.yaml is not UTF-8" in result.output
    source.unlink()
    result = CliRunner(env={"COLUMNS": "100000"}).invoke(
        app,
        ["rskill", "check", "act-aloha", "--robot", str(tmp_path / "openamrobot_v2/robot.yaml")],
    )
    assert isinstance(result.exception, SystemExit), repr(result.exception)
    assert f"No such file or directory: {source}" in result.output, result.output


@pytest.mark.parametrize("command", ["validate", "sim"])
def test_the_driver_that_would_run_must_load_before_the_launch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, command: str
) -> None:
    """`deploy validate` said ready, and the launch failed on the missing vendor library."""
    (tmp_path / "openral_broken_driver.py").write_text(
        'import ctypes\nctypes.CDLL("libopenral_no_such_vendor.so")\n', encoding="utf-8"
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    robots = tmp_path / "robots"
    monkeypatch.setenv("OPENRAL_ROBOTS_DIR", str(robots))
    for robot in ("openarm", "openamrobot_v2"):
        shutil.copytree(_REPO_ROOT / "robots" / robot, robots / robot)
    path = robots / "openamrobot_v2" / "robot.yaml"
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if command == "validate":
        data["hal"]["parameters"]["defaults"]["parts"][0]["entry"] = "openral_broken_driver:Hal"
    else:
        data["hal"]["sim"] = "openral_broken_driver:Hal"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    scene = _write_deploy_scene_yaml(tmp_path, robot_id="openamrobot_v2")
    argv = ["deploy", command, "--config", str(scene)]
    result = CliRunner(env={"COLUMNS": "100000"}).invoke(
        app, argv if command == "validate" else [*argv, "--dry-run"]
    )
    assert isinstance(result.exception, SystemExit), repr(result.exception)
    assert result.exit_code == 1, result.output
    assert "libopenral_no_such_vendor.so" in result.output


@pytest.mark.parametrize(
    ("in_manifest", "in_scene", "refused"),
    [
        ("openarm_real:OpenArmRealHAL", "franka_panda_real:FrankaPandaRealHAL", True),
        ("franka_panda_real:FrankaPandaRealHAL", "openarm_real:OpenArmRealHAL", False),
    ],
)
def test_the_parts_the_scene_names_are_the_ones_checked(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    in_manifest: str,
    in_scene: str,
    refused: bool,
) -> None:
    robots = tmp_path / "robots"
    monkeypatch.setenv("OPENRAL_ROBOTS_DIR", str(robots))
    for robot in ("openarm", "openamrobot_v2"):
        shutil.copytree(_REPO_ROOT / "robots" / robot, robots / robot)
    path = robots / "openamrobot_v2" / "robot.yaml"
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    parts = data["hal"]["parameters"]["defaults"]["parts"]
    scene = _write_deploy_scene_yaml(tmp_path, robot_id="openamrobot_v2")
    parts[0]["entry"] = f"openral_hal.{in_scene}"
    with scene.open("a", encoding="utf-8") as file:
        file.write(yaml.safe_dump({"hal": {"defaults": {"parts": parts}}}))
        file.write("runtime: {enable_octomap: false}\n")  # no octomap server here
    parts[0]["entry"] = f"openral_hal.{in_manifest}"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    result = CliRunner(env={"COLUMNS": "100000"}).invoke(
        app, ["deploy", "validate", "--config", str(scene)]
    )
    assert result.exit_code == int(refused), repr(result.exception)
    assert ("is supported in simulation only" in result.output) is refused, result.output
    assert ("✗ resolve:" in result.output) is refused, result.output
