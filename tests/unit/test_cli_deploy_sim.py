"""Unit tests for ``openral deploy sim``.

No mocks (CLAUDE.md §1.11). The CLI is exercised via Typer's
``CliRunner`` against the real openarm DeployScene config with
``--dry-run`` so the launch is never shelled out. The end-to-end
``ros2 launch`` smoke test is gated on the presence of ``ros2`` +
``OPENRAL_DEPLOY_SIM_SMOKE=1``; without both it skips per CLAUDE.md
§1.11.
"""

from __future__ import annotations

import os
import re
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import pytest
from openral_cli import deploy_sim
from openral_cli.deploy_sim import (
    _HEAD_CAM_ENV,
    LaunchInvocation,
    _alloc_conf_var,
    _apply_palette_head_cam,
    _capability_matched_manifests,
    _cmdline_is_openral_graph_process,
    _derive_hal_spec,
    _preflight_palette_deps,
    _preflight_preload_rskill,
    _prepare_launch_env,
    _resolve_clock_origin,
    _resolve_slam_backend,
    _ros2_argv_head,
    _run_launch,
    _scan_params_from_description,
    _scene_builds_bare_twin,
    _spawn_launch,
    _terminate_launch_group,
    assert_ros2_packages_discoverable,
    resolve_launch_invocation,
    run_launch_invocation,
)
from openral_cli.main import app
from openral_core import RobotDescription, RSkillManifest
from openral_core.exceptions import ROSCapabilityMismatch, ROSConfigError
from pydantic import ValidationError
from typer.testing import CliRunner

_REPO_ROOT = Path(__file__).resolve().parents[2]
_OPENARM_CONFIG = _REPO_ROOT / "scenes" / "deploy" / "openarm_tabletop.yaml"
_PANDA_MOBILE_CONFIG = _REPO_ROOT / "scenes" / "deploy" / "robocasa_pnp.yaml"
_SO101_CONFIG = _REPO_ROOT / "scenes" / "deploy" / "so101_box.yaml"
_LIBERO_PNP_CONFIG = _REPO_ROOT / "scenes" / "deploy" / "libero_pnp.yaml"
_BEHAVIOR_CONFIG = _REPO_ROOT / "scenes" / "deploy" / "behavior_r1pro.yaml"


def test_bh_deploy_sim_help_renders() -> None:
    """``openral deploy sim --help`` lists every primary flag, no --rskill."""
    runner = CliRunner()
    result = runner.invoke(app, ["deploy", "sim", "--help"])
    assert result.exit_code == 0, result.output
    for flag in ("--config", "--robot", "--dashboard-port", "--hal", "--dry-run"):
        assert flag in result.output, f"{flag} missing from help"
    # --rskill was removed: the reasoner picks the active rSkill
    # dynamically from rskills/ at on_configure. (--rskill-install is the auto-install switch.)
    assert not re.search(r"--rskill(?![-\w])", result.output)
    assert "--enable-sim-clock" not in result.output


def test_bh_deploy_sim_dry_run_openarm() -> None:
    """Dry-run dispatch against the in-tree openarm DeployScene config."""
    assert _OPENARM_CONFIG.is_file(), f"missing fixture: {_OPENARM_CONFIG}"
    runner = CliRunner()
    result = runner.invoke(
        app,
        ["deploy", "sim", "--config", str(_OPENARM_CONFIG), "--dry-run"],
    )
    assert result.exit_code == 0, result.output
    flat = " ".join(result.output.split())
    assert "robot=openarm" in flat
    assert "manifest.name=openarm_v2" in flat
    assert "hal_package=openral_hal_node" in flat
    assert "hal_node_name=openral_hal_openarm" in flat
    assert "deploy_e2e.launch.py" in flat
    assert "robots/openarm/robot.yaml" in flat
    # Envelope is synthesised at launch time from robot.yaml — never a file.
    assert "synthesised at launch time" in flat
    # And the CLI's argv no longer carries an envelope_file:= arg.
    assert "envelope_file:=" not in flat


def test_bh_deploy_sim_resolve_openarm_invocation() -> None:
    """Resolution returns the right argv template for openarm; no envelope file."""
    invocation = resolve_launch_invocation(
        config=_OPENARM_CONFIG,
        robot_override=None,
        dashboard_port=4318,
        reset_to_pose_service=None,
        hal_param_overrides=None,
    )
    assert invocation.robot_id == "openarm"
    assert invocation.robot_manifest_name == "openarm_v2"
    assert invocation.robot_yaml == _REPO_ROOT / "robots" / "openarm" / "robot.yaml"
    assert invocation.hal.package == "openral_hal_node"
    assert invocation.hal.executable == "lifecycle_node.py"
    assert invocation.hal.node_name == "openral_hal_openarm"
    # openarm is manifest-driven: robot_yaml + hal_mode are injected; HAL kwargs
    # live in hal.parameters. The scene's `composition` makes it a bare twin, so
    # no `sim_env_yaml` scene-attach (openarm composes its own MJCF). The tabletop arena
    # composition lives on the DeployScene now (not the robot manifest), so it is
    # forwarded to the node as `scene_composition_json`.
    import json

    from openral_core import DeployScene

    expected_composition = DeployScene.from_yaml(str(_OPENARM_CONFIG)).composition
    assert expected_composition is not None
    assert invocation.hal.bare_twin_sim is True
    assert invocation.hal_params == {
        "robot_yaml": str(_REPO_ROOT / "robots" / "openarm" / "robot.yaml"),
        "hal_mode": "sim",
        "scene_composition_json": expected_composition.model_dump_json(),
    }
    # The composer + the overview camera pose come from the scene, not robot.yaml.
    _comp = json.loads(str(invocation.hal_params["scene_composition_json"]))
    assert _comp["composer"].endswith("compose_openarm_tabletop_mjcf")
    assert _comp["params"]["top_camera_pos"] == [0.20, 0.0, 0.95]
    assert "sim_env_yaml" not in invocation.hal_params
    assert invocation.reset_to_pose_service == "/openral/openarm/reset_to_pose"
    # MoveIt approach is opt-in; empty default keeps the legacy snap
    # and is NOT forwarded as a launch arg (ros2 launch rejects empty name:=).
    assert invocation.approach_skill_id == ""
    joined = " ".join(invocation.argv_template)
    assert "approach_skill_id:=" not in joined
    # The argv head is `_ros2_argv_head()` — the venv interpreter plus the
    # resolved `ros2` script, not a bare `ros2`, so the launch file is parsed
    # without apt dist-packages shadowing the venv. Assert on what follows it.
    _head = len(_ros2_argv_head())
    assert invocation.argv_template[_head : _head + 3] == [
        "launch",
        "openral_rskill_ros",
        "deploy_e2e.launch.py",
    ]
    assert "envelope_file:=" not in joined  # no file path of any kind
    assert "HAL_PARAMS_FILE_PLACEHOLDER" in joined
    assert "hal_package:=openral_hal_node" in joined
    # Default is enable_slam=false; the launch arg is still
    # forwarded so the OpaqueFunction can read it.
    assert "enable_slam:=false" in joined
    assert invocation.enable_slam is False
    assert invocation.clock_origin == "simulation"
    assert "clock_origin:=simulation" in joined
    assert "enable_sim_clock:=" not in joined


def test_deploy_sim_so101_bare_twin_mujoco_uses_simulation_clock_origin() -> None:
    """SO-101 bare MuJoCo twin exposes sim_time_ns and can publish /clock."""
    invocation = resolve_launch_invocation(
        config=_SO101_CONFIG,
        robot_override=None,
        dashboard_port=4318,
        reset_to_pose_service=None,
        hal_param_overrides={"viewer_enabled": False},
    )

    assert invocation.robot_id == "so101_follower"
    assert invocation.hal.bare_twin_sim is True
    assert invocation.clock_origin == "simulation"
    joined = " ".join(invocation.argv_template)
    assert "clock_origin:=simulation" in joined
    assert "enable_sim_clock:=" not in joined


def test_deploy_sim_so100_bare_twin_mujoco_uses_simulation_clock_origin(
    tmp_path: Path,
) -> None:
    """SO-100 bare MuJoCo twin uses sim time in a free-axis MuJoCo scene."""
    # An unregistered scene id → nothing to scene-attach to → bare twin.
    config = tmp_path / "so100_workbench.yaml"
    config.write_text(
        """
robot_id: so100_follower

scene:
  id: so100_workbench
  backend: mujoco

base_pose:
  xyz: [0.0, 0.0, 0.0]
  quat_xyzw: [0.0, 0.0, 0.0, 1.0]
  frame_id: world
""".lstrip(),
        encoding="utf-8",
    )

    invocation = resolve_launch_invocation(
        config=config,
        robot_override=None,
        dashboard_port=4318,
        reset_to_pose_service=None,
        hal_param_overrides={"viewer_enabled": False},
    )

    assert invocation.robot_id == "so100_follower"
    assert invocation.hal.bare_twin_sim is True
    assert invocation.clock_origin == "simulation"
    joined = " ".join(invocation.argv_template)
    assert "clock_origin:=simulation" in joined
    assert "enable_sim_clock:=" not in joined


def test_deploy_sim_scene_attached_mujoco_uses_simulation_clock_origin() -> None:
    """Scene-attached MuJoCo HALs publish simulator time on /clock."""
    invocation = resolve_launch_invocation(
        config=_PANDA_MOBILE_CONFIG,
        robot_override=None,
        dashboard_port=4318,
        reset_to_pose_service=None,
        hal_param_overrides={"viewer_enabled": False},
    )

    assert invocation.robot_id == "panda_mobile"
    assert invocation.hal.bare_twin_sim is False
    assert invocation.clock_origin == "simulation"
    joined = " ".join(invocation.argv_template)
    assert "clock_origin:=simulation" in joined
    assert "enable_sim_clock:=" not in joined


def test_deploy_sim_scene_attached_sapien_registry_uses_generic_hal(tmp_path: Path) -> None:
    """SAPIEN sidecar robots scene-attach through the one generic HAL package."""
    # Registered SAPIEN scene families, so the scene rule picks scene-attach.
    for robot_id, family in (("widowx", "simpler_env"), ("aloha_agilex", "robotwin")):
        config = tmp_path / f"{robot_id}.yaml"
        config.write_text(
            f'robot_id: "{robot_id}"\n'
            "scene:\n"
            f"  id: {family}/_hal_deploy_noop\n"
            "  backend: sapien\n"
            "  observation_height: 128\n"
            "  observation_width: 128\n"
            "  cameras: []\n"
        )
        invocation = resolve_launch_invocation(
            config=config,
            robot_override=None,
            dashboard_port=4318,
            reset_to_pose_service=None,
            hal_param_overrides=None,
        )

        assert invocation.hal.package == "openral_hal_node"
        assert invocation.hal.bare_twin_sim is False
        assert invocation.clock_origin == "simulation"
        assert invocation.hal_params["sim_env_yaml"] == str(config.resolve())
        joined = " ".join(invocation.argv_template)
        assert "hal_package:=openral_hal_node" in joined
        assert "clock_origin:=simulation" in joined


def test_deploy_sim_behavior_r1pro_uses_generic_scene_hal() -> None:
    invocation = resolve_launch_invocation(
        config=_BEHAVIOR_CONFIG,
        robot_override=None,
        dashboard_port=4318,
        reset_to_pose_service=None,
        hal_param_overrides=None,
    )
    assert invocation.robot_id == "r1pro"
    assert invocation.hal.package == "openral_hal_node"
    assert invocation.hal_params["sim_env_yaml"] == str(_BEHAVIOR_CONFIG.resolve())
    assert invocation.clock_origin == "simulation"


def test_deploy_sim_real_mode_uses_host_wall_clock_origin() -> None:
    """Real deployments never publish OpenRAL /clock; they use the graph wall clock."""
    invocation = resolve_launch_invocation(
        config=None,
        robot_override="franka_panda",
        dashboard_port=4318,
        reset_to_pose_service=None,
        hal_param_overrides=None,
        hal_mode="real",
    )

    assert invocation.clock_origin == "host_wall"
    joined = " ".join(invocation.argv_template)
    assert "clock_origin:=host_wall" in joined
    assert "enable_sim_clock:=" not in joined


def test_deploy_sim_object_detector_manifest_selects_vlm() -> None:
    """A detector manifest auto-enables the leg and is forwarded.

    Passing ``--object-detector-manifest`` for the LocateAnything VLM rSkill must
    auto-enable the object-detection leg (no ONNX file needed) and forward both the
    resolved manifest path and the open-vocab query into the launch argv.
    """
    manifest = _REPO_ROOT / "rskills" / "locateanything-3b-nf4" / "rskill.yaml"
    invocation = resolve_launch_invocation(
        config=_OPENARM_CONFIG,
        robot_override=None,
        dashboard_port=4318,
        reset_to_pose_service=None,
        hal_param_overrides=None,
        object_detector_manifest=str(manifest),
        object_detector_query="red mug",
    )
    assert invocation.enable_object_detector is True
    assert invocation.object_detector_manifest == str(manifest.resolve())
    assert invocation.object_detector_query == "red mug"
    joined = " ".join(invocation.argv_template)
    assert f"object_detector_manifest:={manifest.resolve()}" in joined
    assert "object_detector_query:=red mug" in joined
    assert "enable_object_detector:=true" in joined


def test_deploy_sim_object_detector_manifest_alias_resolves_to_rskills() -> None:
    """``object_detector_manifest: sam3-continuous`` names rskills/sam3-continuous.

    A scene outside this repo (OpenRAL Pro's aisle scenes) cannot use a path
    relative to the scene file, so the continuous detector takes an alias like
    ``object_detector_locators`` does.
    """
    manifest = (_REPO_ROOT / "rskills" / "sam3-continuous" / "rskill.yaml").resolve()
    invocation = resolve_launch_invocation(
        config=_OPENARM_CONFIG,
        robot_override=None,
        dashboard_port=4318,
        reset_to_pose_service=None,
        hal_param_overrides=None,
        object_detector_manifest="sam3-continuous",
    )
    assert invocation.enable_object_detector is True
    assert invocation.object_detector_manifest == str(manifest)
    assert f"object_detector_manifest:={manifest}" in " ".join(invocation.argv_template)


def test_deploy_sim_object_detector_manifest_uses_its_own_onnx(tmp_path: Path) -> None:
    """A manifest-only ONNX detector runs the model.onnx beside its manifest, not R18's."""
    skill = tmp_path / "rtdetr-v2-r50vd"
    skill.mkdir()
    manifest = skill / "rskill.yaml"
    manifest.write_text((_REPO_ROOT / "rskills" / "rtdetr-v2-r50vd" / "rskill.yaml").read_text())
    (skill / "model.onnx").write_bytes(b"onnx")
    invocation = resolve_launch_invocation(
        config=_OPENARM_CONFIG,
        robot_override=None,
        dashboard_port=4318,
        reset_to_pose_service=None,
        hal_param_overrides=None,
        object_detector_manifest=str(manifest),
    )
    assert invocation.object_detector_onnx == (skill / "model.onnx").resolve()
    assert f"object_detector_onnx:={(skill / 'model.onnx').resolve()}" in " ".join(
        invocation.argv_template
    )


def test_deploy_sim_reward_monitor_forwarded() -> None:
    """``--enable-reward-monitor`` forwards the leg + overrides into the argv.

    The reward monitor runs parallel to the VLA; the launch sets the reasoner's
    ``task_progress_available`` from this flag. A ``local://`` manifest (pre-quantized
    NF4 checkpoint) and the default task must be forwarded; with it off, no blank
    ``reward_monitor_*:=`` arg reaches ros2 launch.
    """
    invocation = resolve_launch_invocation(
        config=_OPENARM_CONFIG,
        robot_override=None,
        dashboard_port=4318,
        reset_to_pose_service=None,
        hal_param_overrides=None,
        enable_reward_monitor=True,
        reward_monitor_manifest="local:///tmp/robometer-nf4-ckpt",
        reward_monitor_task="stack the blocks",
    )
    joined = " ".join(invocation.argv_template)
    assert "enable_reward_monitor:=true" in joined
    assert "reward_monitor_manifest:=local:///tmp/robometer-nf4-ckpt" in joined
    assert "reward_monitor_task:=stack the blocks" in joined


def test_deploy_sim_no_reward_monitor_emits_no_empty_launch_args() -> None:
    """Reward monitor off (default): the leg is false and no blank override is sent."""
    invocation = resolve_launch_invocation(
        config=_OPENARM_CONFIG,
        robot_override=None,
        dashboard_port=4318,
        reset_to_pose_service=None,
        hal_param_overrides=None,
    )
    joined = " ".join(invocation.argv_template)
    assert "enable_reward_monitor:=false" in joined
    assert "reward_monitor_manifest:=" not in joined
    assert "reward_monitor_task:=" not in joined
    assert "reward_monitor_score_window_s:=" not in joined
    assert "enable_completion_check:=false" in joined
    assert "completion_check_judge:=scene_vlm" in joined


def test_deploy_sim_scene_sets_the_reward_score_window() -> None:
    """The banana scene runs Robometer beside the VLA over 8 s windows (Spark R219)."""
    invocation = resolve_launch_invocation(
        config=_REPO_ROOT / "scenes" / "deploy" / "isaac_arena_droid_banana_in_bowl.yaml",
        robot_override=None,
        dashboard_port=4318,
        reset_to_pose_service=None,
        hal_param_overrides=None,
    )
    joined = " ".join(invocation.argv_template)
    assert "enable_reward_monitor:=true" in joined
    assert "reward_monitor_score_window_s:=8.0" in joined
    # ...and the completion check that judges its success with the scene VLM.
    assert "enable_completion_check:=true" in joined and "enable_scene_vlm:=true" in joined


def test_deploy_sim_default_slam_visual_impl_is_isaac_ros() -> None:
    """With no scene runtime override, the visual SLAM impl defaults to isaac_ros.

    The impl arg is always forwarded (harmlessly ignored unless slam_backend is
    ``visual``); with no scene stereo rig pinned, no blank ``slam_stereo_cameras:=``
    reaches ros2 launch.
    """
    invocation = resolve_launch_invocation(
        config=_OPENARM_CONFIG,
        robot_override=None,
        dashboard_port=4318,
        reset_to_pose_service=None,
        hal_param_overrides=None,
    )
    assert invocation.slam_visual_impl == "isaac_ros"
    assert invocation.slam_stereo_cameras is None
    joined = " ".join(invocation.argv_template)
    assert "slam_visual_impl:=isaac_ros" in joined
    assert "slam_stereo_cameras:=" not in joined


def test_deploy_sim_robocasa_vslam_scene_routes_to_pycuvslam_multicam() -> None:
    """The shipped robocasa_vslam scene resolves to the visual pycuvslam rig.

    End-to-end packaging check: the lidar-less panda_mobile_vslam manifest routes
    `_resolve_slam_backend` to ``visual``, the scene pins the PyCuVSLAM impl and
    the two shoulder cameras, and the manifest is forwarded (so the node derives
    the rig frame for multi-camera mode).
    """
    scene = _REPO_ROOT / "scenes" / "deploy" / "robocasa_vslam.yaml"
    invocation = resolve_launch_invocation(
        config=scene,
        robot_override=None,
        dashboard_port=4318,
        reset_to_pose_service=None,
        hal_param_overrides=None,
    )
    assert invocation.slam_backend == "visual"
    assert invocation.slam_visual_impl == "pycuvslam"
    assert invocation.slam_stereo_cameras == ("shoulder_left", "shoulder_right")
    joined = " ".join(invocation.argv_template)
    assert "enable_slam:=true" in joined
    assert "slam_backend:=visual" in joined
    assert "slam_visual_impl:=pycuvslam" in joined
    assert "slam_stereo_cameras:=shoulder_left,shoulder_right" in joined
    # robot_yaml is forwarded so the node derives the rig frame (base_frame).
    assert f"robot_yaml:={invocation.robot_yaml}" in joined


def test_deploy_sim_robocasa_vslam_mono_scene_routes_to_mono_rgbd() -> None:
    """The shipped robocasa_vslam_mono scene resolves to the mono RGBD rig.

    One RGB camera (shoulder_left) drives the mono path: the scene pins the
    PyCuVSLAM impl and a single ``slam_mono_camera`` (no stereo pair), which the
    launch turns into cuVSLAM RGBD + the DA3 depth provider + nvblox. Forwarded
    as ``slam_mono_camera:=<name>`` with no ``slam_stereo_cameras:=``.
    """
    scene = _REPO_ROOT / "scenes" / "deploy" / "robocasa_vslam_mono.yaml"
    invocation = resolve_launch_invocation(
        config=scene,
        robot_override=None,
        dashboard_port=4318,
        reset_to_pose_service=None,
        hal_param_overrides=None,
    )
    assert invocation.slam_backend == "visual"
    assert invocation.slam_visual_impl == "pycuvslam"
    assert invocation.slam_mono_camera == "shoulder_left"
    assert invocation.slam_stereo_cameras is None
    joined = " ".join(invocation.argv_template)
    assert "slam_visual_impl:=pycuvslam" in joined
    assert "slam_mono_camera:=shoulder_left" in joined
    assert "slam_stereo_cameras:=" not in joined
    # DA3 sidecar autostart is the default posture — the launch-side default is
    # true, so the arg is only forwarded on opt-out.
    assert invocation.slam_depth_sidecar_autostart is True
    assert "slam_depth_sidecar_autostart:=" not in joined


def test_deploy_sim_mono_scene_sidecar_optout_forwards_false(tmp_path: Path) -> None:
    """A scene with ``slam_depth_sidecar_autostart: false`` opts out via argv."""
    scene_yaml = (_REPO_ROOT / "scenes" / "deploy" / "robocasa_vslam_mono.yaml").read_text(
        encoding="utf-8"
    )
    # Anchor on the indented runtime key (the same phrase also appears in the
    # scene's comment header, which must stay untouched).
    scene_yaml = scene_yaml.replace(
        "\n  slam_mono_camera: shoulder_left\n",
        "\n  slam_mono_camera: shoulder_left\n  slam_depth_sidecar_autostart: false\n",
    )
    scene = tmp_path / "mono_optout.yaml"
    scene.write_text(scene_yaml, encoding="utf-8")
    invocation = resolve_launch_invocation(
        config=scene,
        robot_override=None,
        dashboard_port=4318,
        reset_to_pose_service=None,
        hal_param_overrides=None,
    )
    assert invocation.slam_depth_sidecar_autostart is False
    assert "slam_depth_sidecar_autostart:=false" in " ".join(invocation.argv_template)


def test_panda_mobile_vslam_manifest_is_lidarless_vision_slam() -> None:
    """The shipped variant is the lidar-less visual-SLAM twin of panda_mobile."""
    rd = RobotDescription.from_yaml(
        str(_REPO_ROOT / "robots" / "panda_mobile_vslam" / "robot.yaml")
    )
    assert rd.name == "panda_mobile_vslam"
    assert rd.capabilities.has_lidar is False
    assert rd.capabilities.has_vision_slam is True
    names = {s.name for s in rd.sensors}
    assert {"shoulder_left", "shoulder_right"} <= names  # the cuVSLAM rig
    assert "base_scan" not in names  # lidar dropped


def test_deploy_sim_scene_pins_pycuvslam_and_stereo_rig(tmp_path: Path) -> None:
    """A scene runtime pinning pycuvslam + a stereo rig forwards both into the argv."""
    config = tmp_path / "vision_slam.yaml"
    config.write_text(
        'robot_id: "widowx"\n'
        "scene:\n"
        "  id: simpler_env/_hal_deploy_noop\n"
        "  backend: sapien\n"
        "  observation_height: 128\n"
        "  observation_width: 128\n"
        "  cameras: []\n"
        "runtime:\n"
        "  slam_visual_impl: pycuvslam\n"
        "  slam_stereo_cameras: [front_left, front_right]\n"
    )
    invocation = resolve_launch_invocation(
        config=config,
        robot_override=None,
        dashboard_port=4318,
        reset_to_pose_service=None,
        hal_param_overrides=None,
    )
    assert invocation.slam_visual_impl == "pycuvslam"
    assert invocation.slam_stereo_cameras == ("front_left", "front_right")
    joined = " ".join(invocation.argv_template)
    assert "slam_visual_impl:=pycuvslam" in joined
    assert "slam_stereo_cameras:=front_left,front_right" in joined


def test_deploy_sim_no_detector_emits_no_empty_launch_args(tmp_path: Path) -> None:
    """With no usable backend, the leg downgrades off and emits no empty args.

    Regression: ``ros2 launch`` rejects ``object_detector_manifest:=`` (empty
    value), so the optional detector overrides must be omitted entirely when
    unset rather than forwarded blank — otherwise the whole graph aborts at
    launch. (Surfaced bringing up robocasa deploy-sim without a detector.)

    The detector is on by default, but auto-downgrades to off when no
    backend is available. An explicit ``--object-detector-onnx`` selects the
    RT-DETR path; pointing it at a guaranteed-absent file (and supplying no
    manifest) reproduces the no-weights condition deterministically on every
    host — neither omdet nor RT-DETR can build, so the leg downgrades off.
    """
    invocation = resolve_launch_invocation(
        config=_OPENARM_CONFIG,
        robot_override=None,
        dashboard_port=4318,
        reset_to_pose_service=None,
        hal_param_overrides=None,
        object_detector_onnx=tmp_path / "absent-rtdetr.onnx",
        # no object_detector_manifest / query → RT-DETR path, weights absent → off
    )
    assert invocation.enable_object_detector is False
    # Every forwarded arg is a well-formed ``name:=value`` with a non-empty value.
    for arg in invocation.argv_template:
        if ":=" in arg:
            name, _, value = arg.partition(":=")
            assert value != "", f"empty launch arg {name!r} would abort ros2 launch"
    joined = " ".join(invocation.argv_template)
    assert "object_detector_manifest:=" not in joined
    assert "object_detector_query:=" not in joined
    assert "enable_object_detector:=false" in joined


def test_deploy_sim_default_detector_is_omdet_when_available(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Default detector = open-vocab omdet-turbo-indoor when its deps import.

    No ``--object-detector-*`` override + omdet runtime deps present → the leg is
    on and resolves to the omdet-turbo-indoor manifest (grounds arbitrary
    indoor/kitchen objects, unlike the fixed COCO-80 of RT-DETR).
    """
    monkeypatch.setattr(deploy_sim, "_omdet_runtime_available", lambda: True)
    invocation = resolve_launch_invocation(
        config=_OPENARM_CONFIG,
        robot_override=None,
        dashboard_port=4318,
        reset_to_pose_service=None,
        hal_param_overrides=None,
    )
    omdet = _REPO_ROOT / "rskills" / "omdet-turbo-indoor" / "rskill.yaml"
    assert invocation.enable_object_detector is True
    assert invocation.object_detector_manifest == str(omdet.resolve())
    joined = " ".join(invocation.argv_template)
    assert f"object_detector_manifest:={omdet.resolve()}" in joined
    assert "enable_object_detector:=true" in joined


def test_deploy_sim_default_detector_falls_back_to_rtdetr_when_omdet_absent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """omdet deps absent → graceful fallback to the in-tree RT-DETR COCO ONNX.

    The leg stays on (the ONNX ships in-tree), no manifest is forwarded, and the
    onnx arg points at rskills/rtdetr-coco-r18/model.onnx.
    """
    monkeypatch.setattr(deploy_sim, "_omdet_runtime_available", lambda: False)
    # The RT-DETR ONNX is gitignored (absent in bare CI); assert the
    # fallback-selection logic, not the presence of the binary.
    monkeypatch.setattr(deploy_sim, "_object_detector_onnx_present", lambda _p: True)
    invocation = resolve_launch_invocation(
        config=_OPENARM_CONFIG,
        robot_override=None,
        dashboard_port=4318,
        reset_to_pose_service=None,
        hal_param_overrides=None,
    )
    rtdetr = _REPO_ROOT / "rskills" / "rtdetr-coco-r18" / "model.onnx"
    assert invocation.enable_object_detector is True
    assert invocation.object_detector_manifest == ""
    joined = " ".join(invocation.argv_template)
    assert "object_detector_manifest:=" not in joined
    assert "enable_object_detector:=true" in joined
    assert f"object_detector_onnx:={rtdetr}" in joined


def test_deploy_sim_default_locator_is_omdet_turbo_locator_when_available(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Default on-demand locator is omdet-turbo-locator when omdet deps import."""
    monkeypatch.setattr(deploy_sim, "_omdet_runtime_available", lambda: True)
    invocation = resolve_launch_invocation(
        config=_OPENARM_CONFIG,
        robot_override=None,
        dashboard_port=4318,
        reset_to_pose_service=None,
        hal_param_overrides=None,
    )
    locator = _REPO_ROOT / "rskills" / "omdet-turbo-locator" / "rskill.yaml"
    assert invocation.object_detector_locators == (str(locator.resolve()),)
    joined = " ".join(invocation.argv_template)
    assert f"object_detector_locators:={locator.resolve()}" in joined


def test_deploy_sim_no_locator_when_omdet_absent(monkeypatch: pytest.MonkeyPatch) -> None:
    """omdet deps absent → no default on-demand locator (RT-DETR continuous still on)."""
    monkeypatch.setattr(deploy_sim, "_omdet_runtime_available", lambda: False)
    invocation = resolve_launch_invocation(
        config=_OPENARM_CONFIG,
        robot_override=None,
        dashboard_port=4318,
        reset_to_pose_service=None,
        hal_param_overrides=None,
    )
    assert invocation.object_detector_locators == ()
    assert "object_detector_locators:=" not in " ".join(invocation.argv_template)


def test_deploy_sim_explicit_locator_alias_resolves_to_manifest(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An explicit --object-detector-locator alias resolves to its in-tree manifest."""
    # Keep the detector leg on so locators resolve: the RT-DETR ONNX is gitignored
    # (absent in bare CI), which would otherwise downgrade the leg off.
    monkeypatch.setattr(deploy_sim, "_object_detector_onnx_present", lambda _p: True)
    invocation = resolve_launch_invocation(
        config=_OPENARM_CONFIG,
        robot_override=None,
        dashboard_port=4318,
        reset_to_pose_service=None,
        hal_param_overrides=None,
        object_detector_locators=["locateanything-3b-nf4"],
    )
    locator = _REPO_ROOT / "rskills" / "locateanything-3b-nf4" / "rskill.yaml"
    assert invocation.object_detector_locators == (str(locator.resolve()),)
    assert f"object_detector_locators:={locator.resolve()}" in " ".join(invocation.argv_template)


@pytest.mark.parametrize(
    "leg",
    [
        {"object_detector_manifest": "sam3-continuous"},
        {"object_detector_locators": ["sam3-locator"], "enable_object_detector": False},
        {
            "enable_object_detector": False,
            "enable_scene_vlm": True,
            "scene_vlm_manifest": "sam3-locator",
        },
        {
            "enable_object_detector": False,
            "enable_reward_monitor": True,
            "reward_monitor_manifest": "sam3-locator",
        },
        {
            "enable_object_detector": False,
            "runtime_overrides": {
                "vision_attachment": {
                    "enabled": True,
                    "camera": "top",
                    "rgb_topic": "/openral/cameras/top/image",
                    "rgb_camera_info_topic": "/openral/cameras/top/camera_info",
                    "depth_topic": "/openral/cameras/top/depth",
                    "depth_camera_info_topic": "/openral/cameras/top/depth_camera_info",
                    "segmenter_manifest": "sam3-grasped-object-mask",
                }
            },
        },
    ],
    ids=["detector", "locator", "scene_vlm", "reward", "segmenter"],
)
def test_a_commercial_deploy_refuses_restricted_perception_before_launch(
    leg: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Refused in the preflight, not by a node that dies once the graph is up."""
    monkeypatch.setattr(deploy_sim, "_object_detector_onnx_present", lambda _p: True)
    monkeypatch.delenv("OPENRAL_ALLOW_NONCOMMERCIAL", raising=False)
    monkeypatch.setenv("OPENRAL_COMMERCIAL_DEPLOYMENT", "1")
    leg = {
        k: str(_REPO_ROOT / "rskills" / v / "rskill.yaml")
        if k in ("scene_vlm_manifest", "reward_monitor_manifest")
        else v
        for k, v in leg.items()
    }

    def resolve() -> object:
        return resolve_launch_invocation(
            config=_OPENARM_CONFIG,
            robot_override=None,
            dashboard_port=4318,
            reset_to_pose_service=None,
            hal_param_overrides=None,
            **leg,
        )

    with pytest.raises(ROSConfigError, match="Commercial deployment is blocked"):
        resolve()
    monkeypatch.setenv("OPENRAL_ALLOW_NONCOMMERCIAL", "1")
    resolve()


def test_a_commercial_deploy_starts_with_the_default_perception(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(deploy_sim, "_omdet_runtime_available", lambda: True)
    monkeypatch.delenv("OPENRAL_ALLOW_NONCOMMERCIAL", raising=False)
    monkeypatch.setenv("OPENRAL_COMMERCIAL_DEPLOYMENT", "1")
    assert resolve_launch_invocation(
        config=_OPENARM_CONFIG,
        robot_override=None,
        dashboard_port=4318,
        reset_to_pose_service=None,
        hal_param_overrides=None,
        enable_scene_vlm=True,
        enable_reward_monitor=True,
    ).object_detector_locators


def test_a_deploy_refuses_an_unknown_commercial_value(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENRAL_COMMERCIAL_DEPLOYMENT", "enabled")
    with pytest.raises(ROSConfigError, match="OPENRAL_COMMERCIAL_DEPLOYMENT='enabled'"):
        resolve_launch_invocation(
            config=_OPENARM_CONFIG,
            robot_override=None,
            dashboard_port=4318,
            reset_to_pose_service=None,
            hal_param_overrides=None,
        )


def test_deploy_sim_no_implicit_locator_when_detector_disabled() -> None:
    """--no-object-detector with no explicit locator → no continuous detector AND
    no implicit on-demand locator (the omdet-turbo-locator default only applies
    when the detector is on)."""
    invocation = resolve_launch_invocation(
        config=_OPENARM_CONFIG,
        robot_override=None,
        dashboard_port=4318,
        reset_to_pose_service=None,
        hal_param_overrides=None,
        enable_object_detector=False,
    )
    assert invocation.object_detector_locators == ()
    assert "object_detector_locators:=" not in " ".join(invocation.argv_template)


def test_deploy_sim_explicit_locator_survives_no_object_detector() -> None:
    """An explicit --object-detector-locator is honoured even with
    --no-object-detector: the on-demand locator is an independent grounding
    source (loads per-query, evicts), so a lean deploy can ground without the
    VRAM-heavy always-on detector."""
    invocation = resolve_launch_invocation(
        config=_OPENARM_CONFIG,
        robot_override=None,
        dashboard_port=4318,
        reset_to_pose_service=None,
        hal_param_overrides=None,
        enable_object_detector=False,
        object_detector_locators=["omdet-turbo-locator"],
    )
    locator = _REPO_ROOT / "rskills" / "omdet-turbo-locator" / "rskill.yaml"
    assert invocation.object_detector_locators == (str(locator.resolve()),)
    assert f"object_detector_locators:={locator.resolve()}" in " ".join(invocation.argv_template)


def test_deploy_sim_no_object_detector_flag_disables() -> None:
    """``--no-object-detector`` (enable_object_detector=False) turns the leg off."""
    invocation = resolve_launch_invocation(
        config=_OPENARM_CONFIG,
        robot_override=None,
        dashboard_port=4318,
        reset_to_pose_service=None,
        hal_param_overrides=None,
        enable_object_detector=False,
    )
    assert invocation.enable_object_detector is False
    joined = " ".join(invocation.argv_template)
    assert "enable_object_detector:=false" in joined
    assert "object_detector_manifest:=" not in joined
    for arg in invocation.argv_template:
        if ":=" in arg:
            name, _, value = arg.partition(":=")
            assert value != "", f"empty launch arg {name!r} would abort ros2 launch"


def test_bh_deploy_sim_so101_manifest_driven_bare_twin() -> None:
    """so101_box builds a bare twin inside the scene's composed box arena.

    `openral deploy sim` is a digital twin, so the node builds a bare
    `MujocoArmHAL.from_description` from the robot manifest (its `assets.mjcf`)
    rather than opening the Feetech serial bus. The CLI forwards the resolved
    `robots/so101_follower/robot.yaml` as `robot_yaml` + `hal_mode="sim"`; the
    DeployScene's `composition` (the so101_box arena) makes it a bare twin (no
    `sim_env_yaml` scene-attach) and rides as `scene_composition_json`. The one
    generic `openral_hal_node` package hosts it; `openral_hal_so101_follower` is
    only the ROS node NAME.
    """
    invocation = resolve_launch_invocation(
        config=_SO101_CONFIG,
        robot_override=None,
        dashboard_port=4318,
        reset_to_pose_service=None,
        hal_param_overrides=None,
    )
    assert invocation.robot_id == "so101_follower"
    assert invocation.hal.package == "openral_hal_node"
    assert invocation.hal.node_name == "openral_hal_so101_follower"
    assert invocation.hal.bare_twin_sim is True
    assert "compose_so101_box_mjcf" in str(invocation.hal_params["scene_composition_json"])
    assert invocation.hal_params["robot_yaml"] == str(
        _REPO_ROOT / "robots" / "so101_follower" / "robot.yaml"
    )
    assert invocation.hal_params["hal_mode"] == "sim"
    # Bare twin → no scene-attach and no legacy sim_robot_yaml param.
    assert "sim_env_yaml" not in invocation.hal_params
    assert "sim_robot_yaml" not in invocation.hal_params


def test_g1_vln_scene_enables_walking_controller() -> None:
    invocation = resolve_launch_invocation(
        config=_REPO_ROOT / "scenes" / "deploy" / "g1_vln.yaml",
        robot_override=None,
        dashboard_port=4318,
        reset_to_pose_service=None,
        hal_param_overrides=None,
    )
    assert invocation.robot_id == "g1"
    assert invocation.hal_params["walking_enabled"] is True


def test_h2_walk_scene_selects_the_agile_s0() -> None:
    invocation = resolve_launch_invocation(
        config=_REPO_ROOT / "scenes" / "deploy" / "h2_walk.yaml",
        robot_override=None,
        dashboard_port=4318,
        reset_to_pose_service=None,
        hal_param_overrides=None,
    )
    assert invocation.robot_id == "h2"
    assert invocation.hal_params["s0_controller"] == "agile_velocity"


def test_hal_robot_yaml_cannot_diverge_from_the_safety_manifest() -> None:
    """`--hal robot_yaml=…` must not drive one robot under another's safety config."""
    with pytest.raises(ROSConfigError, match="safety kernel is configured"):
        resolve_launch_invocation(
            config=_SO101_CONFIG,
            robot_override=None,
            dashboard_port=4318,
            reset_to_pose_service=None,
            hal_param_overrides={"robot_yaml": str(_REPO_ROOT / "robots/franka_panda/robot.yaml")},
        )
    same = resolve_launch_invocation(
        config=_SO101_CONFIG,
        robot_override=None,
        dashboard_port=4318,
        reset_to_pose_service=None,
        hal_param_overrides=None,
    ).hal_params["robot_yaml"]
    invocation = resolve_launch_invocation(
        config=_SO101_CONFIG,
        robot_override=None,
        dashboard_port=4318,
        reset_to_pose_service=None,
        hal_param_overrides={"robot_yaml": same},
    )
    assert invocation.hal_params["robot_yaml"] == same


@pytest.mark.parametrize("key", ["hal_mode", "robot_yaml"])
def test_scene_hal_defaults_cannot_set_launch_owned_params(tmp_path: Path, key: str) -> None:
    """A scene's `hal.defaults` must not turn `deploy sim` into a real-HAL launch (CWE-807)."""
    value = "real" if key == "hal_mode" else "/elsewhere/robot.yaml"
    text = (_REPO_ROOT / "scenes" / "deploy" / "so101_bench.yaml").read_text(encoding="utf-8")
    text = text.replace(
        "    calibrate_on_connect: false\n",
        f'    calibrate_on_connect: false\n    {key}: "{value}"\n',
        1,
    )
    scene = tmp_path / "so101_bench.yaml"
    scene.write_text(text, encoding="utf-8")
    with pytest.raises(ROSConfigError, match="launch-owned"):
        resolve_launch_invocation(
            config=scene,
            robot_override=None,
            dashboard_port=4318,
            reset_to_pose_service=None,
            hal_param_overrides=None,
        )


def test_hal_override_cannot_contradict_the_deploy_mode() -> None:
    with pytest.raises(ROSConfigError, match="contradicts this 'sim' deploy"):
        resolve_launch_invocation(
            config=_SO101_CONFIG,
            robot_override=None,
            dashboard_port=4318,
            reset_to_pose_service=None,
            hal_param_overrides={"hal_mode": "real"},
        )


def test_bh_deploy_sim_hal_executables_have_main_entrypoint() -> None:
    """Every HAL node script a robot can resolve to actually calls ``main()``.

    Regression: ament runs each ``lifecycle_node.py`` directly as ``__main__``;
    so100's node once shipped without a ``main()`` guard and silently exited 0
    with no /joint_states. Assert the guard on every derivable HAL executable.
    """
    seen_packages: set[str] = set()
    for manifest in sorted((_REPO_ROOT / "robots").glob("*/robot.yaml")):
        hal = _derive_hal_spec(manifest.parent.name, None)
        if hal.package in seen_packages:
            continue
        seen_packages.add(hal.package)
        node = _REPO_ROOT / "packages" / hal.package / hal.package / hal.executable
        assert node.is_file(), f"HAL executable not found: {node}"
        assert 'if __name__ == "__main__":' in node.read_text(), (
            f'{node} lacks an `if __name__ == "__main__": main()` guard — '
            "ament runs it as __main__, so without the guard the node never "
            "starts (silent exit 0)."
        )


def test_bh_deploy_sim_enable_slam_forwards_launch_arg_and_flag() -> None:
    """--enable-slam toggles the launch arg and the dataclass field."""
    invocation = resolve_launch_invocation(
        config=_OPENARM_CONFIG,
        robot_override=None,
        dashboard_port=4318,
        reset_to_pose_service=None,
        hal_param_overrides=None,
        enable_slam=True,
    )
    assert invocation.enable_slam is True
    joined = " ".join(invocation.argv_template)
    assert "enable_slam:=true" in joined


# SLAM backend selection (cuVSLAM/nvblox visual vs slam_toolbox lidar).


@pytest.mark.parametrize(
    ("has_lidar", "has_vision_slam", "enable_slam", "expected"),
    [
        (True, False, True, "lidar"),  # lidar robot → 2D slam_toolbox
        (False, True, True, "visual"),  # lidar-less + vision SLAM → cuVSLAM+nvblox
        (True, True, True, "lidar"),  # both flags → lidar wins (no AI depth needed)
        (False, False, True, "none"),  # neither → nothing to map
        (True, False, False, "none"),  # explicit --no-enable-slam forces off
        (False, True, False, "none"),  # explicit off beats vision capability too
    ],
)
def test_resolve_slam_backend(
    has_lidar: bool, has_vision_slam: bool, enable_slam: bool, expected: str
) -> None:
    assert (
        _resolve_slam_backend(
            has_lidar=has_lidar,
            has_vision_slam=has_vision_slam,
            enable_slam=enable_slam,
        )
        == expected
    )


def test_bh_deploy_sim_lidar_robot_forwards_slam_backend_lidar() -> None:
    """panda_mobile (lidar) resolves the lidar backend and forwards it."""
    invocation = resolve_launch_invocation(
        config=_PANDA_MOBILE_CONFIG,
        robot_override=None,
        dashboard_port=4318,
        reset_to_pose_service=None,
        hal_param_overrides=None,
    )
    assert invocation.enable_slam is True
    assert invocation.slam_backend == "lidar"
    assert "slam_backend:=lidar" in " ".join(invocation.argv_template)


def test_bh_deploy_sim_no_slam_robot_forwards_backend_none() -> None:
    """openarm (no lidar, no vision SLAM) resolves backend ``none``."""
    invocation = resolve_launch_invocation(
        config=_OPENARM_CONFIG,
        robot_override=None,
        dashboard_port=4318,
        reset_to_pose_service=None,
        hal_param_overrides=None,
    )
    assert invocation.slam_backend == "none"
    assert "slam_backend:=none" in " ".join(invocation.argv_template)


def test_bh_deploy_sim_forwards_hal_mode_sim() -> None:
    """``deploy sim`` forwards ``hal_mode:=sim`` so the reasoner's
    action-mode palette gate admits the scene's robosuite-OSC cartesian skills.
    """
    invocation = resolve_launch_invocation(
        config=_OPENARM_CONFIG,
        robot_override=None,
        dashboard_port=4318,
        reset_to_pose_service=None,
        hal_param_overrides=None,
    )
    # Default deploy-sim path: hal_mode defaults to "sim".
    assert invocation.hal_mode == "sim"
    assert "hal_mode:=sim" in " ".join(invocation.argv_template)


def test_bh_deploy_run_forwards_hal_mode_real() -> None:
    """``deploy run`` (``hal_mode="real"``) shells the SAME launch
    with ``hal_mode:=real`` so the reasoner admits only the robot's declared
    ``supported_control_modes``.

    Uses ur5e: a manifest-driven HAL with a real-hardware backend
    (``hal.real``), so real mode resolves instead of raising
    ROSCapabilityMismatch for a sim-only robot.
    """
    invocation = resolve_launch_invocation(
        config=None,
        robot_override="ur5e",
        dashboard_port=4318,
        reset_to_pose_service=None,
        hal_param_overrides=None,
        hal_mode="real",
    )
    assert invocation.hal_mode == "real"
    assert "hal_mode:=real" in " ".join(invocation.argv_template)


def test_deploy_sim_octomap_auto_off_without_depth_sensor() -> None:
    """openarm has no depth SensorSpec → octomap auto-disabled."""
    invocation = resolve_launch_invocation(
        config=_OPENARM_CONFIG,
        robot_override=None,
        dashboard_port=4318,
        reset_to_pose_service=None,
        hal_param_overrides=None,
    )
    assert invocation.enable_octomap is False
    assert "enable_octomap:=false" in " ".join(invocation.argv_template)


def test_deploy_sim_octomap_auto_on_with_depth_sensor() -> None:
    """panda_mobile declares a depth SensorSpec → octomap auto-on."""
    invocation = resolve_launch_invocation(
        config=_PANDA_MOBILE_CONFIG,
        robot_override=None,
        dashboard_port=4318,
        reset_to_pose_service=None,
        hal_param_overrides=None,
    )
    assert invocation.enable_octomap is True
    assert "enable_octomap:=true" in " ".join(invocation.argv_template)


def test_deploy_sim_octomap_explicit_override_wins() -> None:
    """``--no-enable-octomap`` overrides the depth-sensor auto-on."""
    invocation = resolve_launch_invocation(
        config=_PANDA_MOBILE_CONFIG,
        robot_override=None,
        dashboard_port=4318,
        reset_to_pose_service=None,
        hal_param_overrides=None,
        enable_octomap=False,
    )
    assert invocation.enable_octomap is False
    assert "enable_octomap:=false" in " ".join(invocation.argv_template)


def test_bh_deploy_sim_hal_override_wins() -> None:
    """--hal key=value overrides the per-robot default node param."""
    # issue #191 Phase 3b — openarm's scene params moved to the manifest, so
    # `viewer_enabled` is the remaining overridable node param. The default is
    # True; an explicit override must win.
    invocation = resolve_launch_invocation(
        config=_OPENARM_CONFIG,
        robot_override=None,
        dashboard_port=4318,
        reset_to_pose_service=None,
        hal_param_overrides={"viewer_enabled": False},
    )
    assert invocation.hal_params["viewer_enabled"] is False


def test_bh_deploy_sim_hal_spec_is_the_generic_package() -> None:
    """Every robot runs the one generic ``openral_hal_node`` package.

    The package must be a real ROS package on disk (with a matching ``<name>``)
    — a spec pointing at a package that does not exist can never be built by
    ``just ros2-build`` nor pass ``assert_ros2_packages_discoverable``. The ROS
    node NAME stays ``openral_hal_<robot_id>`` (it namespaces the topics).
    """
    for manifest in sorted((_REPO_ROOT / "robots").glob("*/robot.yaml")):
        robot_id = manifest.parent.name
        hal = _derive_hal_spec(robot_id, None)
        assert hal.package == "openral_hal_node"
        assert hal.node_name == f"openral_hal_{robot_id}"
        pkg_xml = _REPO_ROOT / "packages" / hal.package / "package.xml"
        assert f"<name>{hal.package}</name>" in pkg_xml.read_text()


def test_bh_deploy_sim_bare_twin_is_decided_by_the_scene(tmp_path: Path) -> None:
    """Bare twin iff the scene composes its own arena or names no registered scene."""
    from openral_core import DeployScene

    pytest.importorskip("openral_sim")
    assert _scene_builds_bare_twin(None) is True
    assert _scene_builds_bare_twin(DeployScene.from_yaml(str(_OPENARM_CONFIG))) is True
    assert _scene_builds_bare_twin(DeployScene.from_yaml(str(_SO101_CONFIG))) is True
    assert _scene_builds_bare_twin(DeployScene.from_yaml(str(_PANDA_MOBILE_CONFIG))) is False
    unregistered = tmp_path / "unregistered.yaml"
    unregistered.write_text("robot_id: so100_follower\nscene:\n  id: nowhere\n  backend: mujoco\n")
    assert _scene_builds_bare_twin(DeployScene.from_yaml(str(unregistered))) is True


def test_bh_deploy_sim_robot_without_registry_entry_resolves(tmp_path: Path) -> None:
    """A manifest-only robot deploys with no Python table entry.

    ``anvil_openarm_v2`` was never in the removed per-robot table; it resolves
    to the generic manifest-driven node as a bare twin.
    """
    scene_yaml = tmp_path / "anvil.yaml"
    scene_yaml.write_text(
        "robot_id: anvil_openarm_v2\nscene:\n  id: anvil_bench\n  backend: mujoco\n"
    )
    invocation = resolve_launch_invocation(
        config=scene_yaml,
        robot_override=None,
        dashboard_port=4318,
        reset_to_pose_service=None,
        hal_param_overrides=None,
    )
    assert invocation.hal.package == "openral_hal_node"
    assert invocation.hal.bare_twin_sim is True
    assert "sim_env_yaml" not in invocation.hal_params


def test_bh_deploy_sim_honours_openral_robots_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``$OPENRAL_ROBOTS_DIR`` supplies the manifest, exactly as ``sim run`` resolves it."""
    import shutil as _shutil

    robots_dir = tmp_path / "robots"
    _shutil.copytree(_REPO_ROOT / "robots" / "so101_follower", robots_dir / "so101_follower")
    monkeypatch.setenv("OPENRAL_ROBOTS_DIR", str(robots_dir))
    invocation = resolve_launch_invocation(
        config=_SO101_CONFIG,
        robot_override=None,
        dashboard_port=4318,
        reset_to_pose_service=None,
        hal_param_overrides=None,
    )
    assert invocation.robot_yaml == robots_dir / "so101_follower" / "robot.yaml"


def test_bh_deploy_sim_sim_mode_needs_a_simulatable_robot(tmp_path: Path) -> None:
    """A real-only robot (no hal.sim, no sim: block) on a bare-twin scene fails early."""
    scene_yaml = tmp_path / "sawyer.yaml"
    scene_yaml.write_text("robot_id: sawyer\nscene:\n  id: nowhere\n  backend: mujoco\n")
    with pytest.raises(ROSCapabilityMismatch, match="cannot be simulated"):
        resolve_launch_invocation(
            config=scene_yaml,
            robot_override=None,
            dashboard_port=4318,
            reset_to_pose_service=None,
            hal_param_overrides=None,
        )


def test_bh_deploy_sim_hal_transport_json_forwards_every_hal_kwarg() -> None:
    """``--hal`` keys ride as ``hal_transport_json`` so undeclared kwargs are not dropped."""
    import json

    invocation = resolve_launch_invocation(
        config=_OPENARM_CONFIG,
        robot_override=None,
        dashboard_port=4318,
        reset_to_pose_service=None,
        hal_param_overrides={"left_can_interface": "can7"},
    )
    assert json.loads(str(invocation.hal_params["hal_transport_json"])) == {
        "left_can_interface": "can7"
    }


def test_bh_deploy_sim_unknown_robot_fails() -> None:
    """Unsupported robot_id raises ROSConfigError with the supported set."""
    with pytest.raises(ROSConfigError) as ei:
        resolve_launch_invocation(
            config=None,
            robot_override="nonexistent",
            dashboard_port=4318,
            reset_to_pose_service=None,
            hal_param_overrides=None,
        )
    assert "nonexistent" in str(ei.value)
    assert "OPENRAL_ROBOTS_DIR" in str(ei.value)


def test_bh_deploy_sim_robot_the_scene_cannot_build_fails() -> None:
    """``--robot`` outside the scene's registered robots is refused (SCENES.resolve_robot)."""
    with pytest.raises(ROSConfigError, match="can only instantiate"):
        resolve_launch_invocation(
            config=_OPENARM_CONFIG,
            robot_override="franka_panda",
            dashboard_port=4318,
            reset_to_pose_service=None,
            hal_param_overrides=None,
        )


def test_a_composed_scene_refuses_another_robots_manifest() -> None:
    """The composer builds the declared robot, so ``--robot`` cannot put another one there."""
    scene = Path("scenes/deploy/openamrobot_v2_upstream_grocery_store.yaml")

    def resolve(robot: str | None) -> str:
        return resolve_launch_invocation(
            config=scene,
            robot_override=robot,
            dashboard_port=4318,
            reset_to_pose_service=None,
            hal_param_overrides=None,
        ).robot_id

    with pytest.raises(ROSConfigError, match="composes a model with 'openamrobot_v2_upstream'"):
        resolve("openamrobot_v2")
    assert resolve(None) == resolve("openamrobot_v2_upstream") == "openamrobot_v2_upstream"


def test_bh_deploy_sim_missing_config_fails() -> None:
    """A missing --config path exits non-zero with a clear typer error."""
    runner = CliRunner()
    result = runner.invoke(
        app,
        ["deploy", "sim", "--config", "/tmp/does-not-exist.yaml", "--dry-run"],
    )
    assert result.exit_code != 0
    lower = result.output.lower()
    assert "invalid value" in lower
    assert "config" in lower


def test_bh_deploy_sim_missing_robot_in_yaml_fails(tmp_path: Path) -> None:
    """DeployScene without robot_id + no --robot override is rejected.

    ``noop/zero`` is not a fixed-robot scene (no ``SCENES.fixed_robot``
    fallback), so the resolver must report ``robot_id is undefined``.
    """
    bare = tmp_path / "free_axis_scene.yaml"
    bare.write_text("scene:\n  id: noop/zero\n  backend: mujoco\n  cameras: []\n")
    with pytest.raises(ROSConfigError) as ei:
        resolve_launch_invocation(
            config=bare,
            robot_override=None,
            dashboard_port=4318,
            reset_to_pose_service=None,
            hal_param_overrides=None,
        )
    assert "robot_id is undefined" in str(ei.value)


def test_bh_preflight_palette_deps_silent_when_no_capability_match(tmp_path: Path) -> None:
    """A repo with rskills/ but no capability-matching skills returns silently.

    Uses ``h1`` from the in-tree registry (humanoid: 0 skills match in the
    current registry per ``build_tool_palette``). The preflight should
    not gate on capability misses — that's the reasoner's job to
    surface at on_configure.
    """
    h1_yaml = _REPO_ROOT / "robots" / "h1" / "robot.yaml"
    if not h1_yaml.is_file():
        pytest.skip(f"missing fixture: {h1_yaml}")
    # No raise / no exit — silent return.
    _preflight_palette_deps(repo_root=_REPO_ROOT, robot_yaml=h1_yaml)


def test_bh_preflight_palette_deps_returns_silent_when_no_rskills_dir(tmp_path: Path) -> None:
    """An empty repo root (no ``rskills/``) is a clean no-op, not an error."""
    (tmp_path / "robots").mkdir()
    (tmp_path / "rskills").mkdir()  # exists but empty
    fake_yaml = _REPO_ROOT / "robots" / "openarm" / "robot.yaml"
    _preflight_palette_deps(repo_root=tmp_path, robot_yaml=fake_yaml)


@pytest.fixture()
def _just_on_path(monkeypatch: pytest.MonkeyPatch) -> None:
    """Pretend `just` is installed: the install path refuses up front without it (CI lacks it)."""
    real_which = shutil.which
    monkeypatch.setattr(
        shutil,
        "which",
        lambda name, *a, **kw: "/usr/bin/just" if name == "just" else real_which(name, *a, **kw),
    )


@pytest.mark.usefixtures("_just_on_path")
def test_bh_preflight_palette_deps_drops_blocked_non_tty_when_extras_missing(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """franka + missing pi05 extras + non-TTY → drop-and-proceed with the hint.

    Real fixture: ``robots/franka_panda/robot.yaml`` matches several in-tree
    rSkills via ``build_tool_palette`` — the policy-extras-gated
    ``rskill-pi05-franka_panda-libero_spatial`` (``model_family=pi05``, imports
    ``transformers`` gated behind the default ``vla`` group)
    and the family-less ``rskill-moveit``
    (``kind: ros_action``, no policy extras, always importable). Because a
    dispatchable skill survives a pi05 miss, the advisory preflight does
    NOT hard-fail: it drops the blocked pi05 skill and proceeds, printing
    the install hint for the dropped skill. The empty-palette hard-fail
    path (every matching skill blocked → ``typer.Exit(1)``) is covered by
    ``test_bh_preflight_install_cmd_uses_just_sync_all_packages``, which
    force-misses every family. The test asserts on the structured
    proceed-path output (no install attempt) — this is what CI / scripts
    see.

    The printed install command MUST go through ``just sync
    --all-packages --group <X>`` rather than bare ``uv sync --group
    <X>``. Without ``--all-packages``, uv tears down every workspace
    member (openral-core, openral-cli, ...) — and the next ROS launch
    then fails with the exact ``No module named 'openral_core'`` the
    preflight is meant to prevent. ``just sync`` also wraps the
    hf-libero distutils-uninstall repair around the sync.
    """
    franka_yaml = _REPO_ROOT / "robots" / "franka_panda" / "robot.yaml"
    if not franka_yaml.is_file():
        pytest.skip(f"missing fixture: {franka_yaml}")

    # Force non-interactive without touching the underlying TTY of the
    # test runner. sys.stdin.isatty + sys.stdout.isatty both False →
    # preflight skips the typer.confirm prompt entirely.
    import sys as _sys

    # pi05 is importable in every default env (the `vla` group), so hide
    # transformers from the import system: ``sys.modules[name] = None`` is how it
    # spells "absent", and the real probe then reports the miss.
    monkeypatch.setitem(_sys.modules, "transformers", None)

    # The pi05 miss blocks rskill-pi05-franka_panda-libero_spatial, but the family-less
    # rskill-moveit stays dispatchable → palette is
    # non-empty → the advisory preflight drops the blocked skill and
    # proceeds (no Exit). Disable auto-install (default=1) so the test
    # exercises the warn-and-proceed path without calling `just sync`.
    monkeypatch.setenv("OPENRAL_AUTO_INSTALL_DEPS", "0")
    monkeypatch.setattr(_sys.stdin, "isatty", lambda: False)
    monkeypatch.setattr(_sys.stdout, "isatty", lambda: False)

    # A surviving dispatchable skill means the preflight returns cleanly.
    _preflight_palette_deps(repo_root=_REPO_ROOT, robot_yaml=franka_yaml)

    out = capsys.readouterr().out
    assert "proceeding" in out and "dropped from the reasoner palette" in out, (
        "preflight should drop the blocked pi05 skill and proceed (the "
        "family-less rskill-moveit keeps the palette non-empty); "
        f"got:\n{out}"
    )
    assert "just sync --all-packages" in out, (
        "preflight install command must go through `just sync "
        "--all-packages` so workspace members survive AND the hf-libero "
        "uninstall trap is repaired; got:\n"
        f"{out}"
    )
    # pi05 maps to the default `vla` group.
    assert "--group vla" in out, out


@pytest.mark.usefixtures("_just_on_path")
def test_bh_preflight_install_cmd_uses_just_sync_all_packages(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Forced-miss preflight prints ``just sync --all-packages --group <X>``.

    Companion to ``test_bh_preflight_palette_deps_blocks_non_tty_when_extras_missing``
    that does NOT skip when the extras happen to already be installed:
    monkeypatch ``openral_sim.policy_deps.can_import_policy_family`` to
    always say "missing" so the test reliably exercises the
    install-command print path and asserts the regression invariants:

    * goes through ``just sync --all-packages`` (NOT bare ``uv sync``),
      so workspace members survive AND the hf-libero distutils trap is
      repaired before+after;
    * the pi05 family expands to ``--group vla`` (per the ``install_groups``
      pi05 registers on ``POLICIES``);
    * the pre-fix command shape ``uv sync --group ...`` never appears.
    """
    import sys as _sys

    import typer
    from openral_sim import policy_deps as _pd

    franka_yaml = _REPO_ROOT / "robots" / "franka_panda" / "robot.yaml"
    if not franka_yaml.is_file():
        pytest.skip(f"missing fixture: {franka_yaml}")

    monkeypatch.setenv("OPENRAL_AUTO_INSTALL_DEPS", "0")
    monkeypatch.setattr(
        _pd, "can_import_policy_family", lambda _family: (False, "forced miss for test")
    )
    monkeypatch.setattr(_sys.stdin, "isatty", lambda: False)
    monkeypatch.setattr(_sys.stdout, "isatty", lambda: False)

    with pytest.raises(typer.Exit) as ei:
        _preflight_palette_deps(repo_root=_REPO_ROOT, robot_yaml=franka_yaml)
    assert ei.value.exit_code == 1

    out = capsys.readouterr().out
    # The line printed by the non-TTY branch is
    # ``  {shlex.join(install_cmd)}`` (two-space indent). Locate it
    # precisely so the regression guard isn't fooled by per-skill hint
    # strings elsewhere in the output that still read
    # ``uv sync --group sim ...`` (pre-existing wording in
    # ``openral_sim.policy_deps.model_family_install_hint``).
    install_lines = [
        ln.strip()
        for ln in out.splitlines()
        if ln.startswith("  ") and ("sync" in ln) and ("--group" in ln)
    ]
    # First matching line is from the per-skill hint; the install_cmd
    # line is the one that begins with the binary name.
    cmd_lines = [ln for ln in install_lines if ln.startswith(("just ", "uv "))]
    assert cmd_lines, f"no install-command line found in:\n{out}"
    cmd_line = cmd_lines[-1]
    assert cmd_line.startswith("just sync --all-packages "), (
        "preflight install command must be `just sync --all-packages "
        "--group <X>`; got:\n"
        f"{cmd_line}"
    )
    assert "--group vla" in cmd_line, cmd_line
    # Installing a policy group must be ADDITIVE — `--inexact` preserves
    # packages from sibling groups already in the venv (the omdet detector's
    # `timm`, robosuite, rldx's pyzmq/msgpack). Without it, `uv sync --group
    # rldx` is exact-match and silently uninstalls `timm`, so the OmDet-Turbo
    # detector then ImportErrors on every frame and /openral/perception/objects
    # stays empty (issue #12). Mirrors the robocasa AUTO_INSTALL plan, which
    # already uses --inexact for exactly this reason.
    assert "--inexact" in cmd_line, (
        "preflight install command must pass --inexact so installing one group "
        "does not uninstall another run-critical group's packages (e.g. the "
        f"omdet detector's timm); got:\n{cmd_line}"
    )


def test_bh_preflight_refuses_when_just_is_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A rig without `just` must be told so, not handed a subprocess traceback.

    `just` is a separate binary from the workspace's `uv`, so a host can be
    fully provisioned — venv synced, colcon built, every ROS package resolving
    — and still die here. Before this guard the failure was
    `FileNotFoundError: [Errno 2] ... 'just'` raised out of `subprocess`, which
    names neither what wanted `just` nor how to get it. Hit on the lab Thor.

    The refusal is deliberate: falling back to a bare `uv sync` would drop
    `--all-packages` and uninstall the workspace members, breaking the very
    launch the install was meant to enable (see the call site's comment 1).
    """
    import sys as _sys

    from openral_core.exceptions import ROSConfigError
    from openral_sim import policy_deps as _pd

    franka_yaml = _REPO_ROOT / "robots" / "franka_panda" / "robot.yaml"
    if not franka_yaml.is_file():
        pytest.skip(f"missing fixture: {franka_yaml}")

    monkeypatch.setenv("OPENRAL_AUTO_INSTALL_DEPS", "1")  # the install is wanted
    monkeypatch.setattr(
        _pd, "can_import_policy_family", lambda _family: (False, "forced miss for test")
    )
    monkeypatch.setattr(_sys.stdin, "isatty", lambda: False)
    monkeypatch.setattr(_sys.stdout, "isatty", lambda: False)
    monkeypatch.setattr(
        shutil, "which", lambda name: None if name == "just" else "/usr/bin/" + name
    )

    with pytest.raises(ROSConfigError) as ei:
        _preflight_palette_deps(repo_root=_REPO_ROOT, robot_yaml=franka_yaml)
    message = str(ei.value)
    assert "uv tool install rust-just" in message, (
        f"the refusal must name the remedy; got:\n{message}"
    )
    assert "OPENRAL_AUTO_INSTALL_DEPS=0" in message, (
        f"the refusal must name the way past it; got:\n{message}"
    )


def test_bh_preflight_without_just_proceeds_when_the_install_is_declined(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``OPENRAL_AUTO_INSTALL_DEPS=0`` skips the install, so a rig without `just` proceeds.

    The refusal above names this as the way past it; the preflight must then not
    demand the tool it will not run. Every skill is forced blocked here, so the
    declined install ends in the empty-palette exit, not the `just` refusal.
    """
    import sys as _sys

    import typer
    from openral_sim import policy_deps as _pd

    franka_yaml = _REPO_ROOT / "robots" / "franka_panda" / "robot.yaml"
    if not franka_yaml.is_file():
        pytest.skip(f"missing fixture: {franka_yaml}")

    monkeypatch.setenv("OPENRAL_AUTO_INSTALL_DEPS", "0")
    monkeypatch.setattr(
        _pd, "can_import_policy_family", lambda _family: (False, "forced miss for test")
    )
    monkeypatch.setattr(_sys.stdin, "isatty", lambda: False)
    monkeypatch.setattr(_sys.stdout, "isatty", lambda: False)
    monkeypatch.setattr(
        shutil, "which", lambda name: None if name == "just" else "/usr/bin/" + name
    )

    with pytest.raises(typer.Exit):
        _preflight_palette_deps(repo_root=_REPO_ROOT, robot_yaml=franka_yaml)


@pytest.mark.usefixtures("_just_on_path")
def test_bh_preflight_accept_propagates_auto_install_consent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Accepting the preflight install sets ``OPENRAL_AUTO_INSTALL_DEPS=1``.

    The operator's "yes, install" must propagate to the launched graph: the scene
    backend's ``on_configure`` asset/dep install (openral_sim._assets, gated on
    that env var) would otherwise re-prompt and block before the viewer opens
    ``run_launch_invocation`` copies ``os.environ`` into the
    launch env, so setting it here carries the single consent answer downstream.
    """
    import contextlib
    import sys as _sys

    import typer
    from openral_sim import policy_deps as _pd

    # _preflight_palette_deps sets OPENRAL_AUTO_INSTALL_DEPS=1 directly in the
    # real os.environ (production side-effect, asserted below). Register it with
    # monkeypatch up front so teardown restores the pre-test state and the var
    # does not leak into later tests (e.g. the typer.confirm interleave test,
    # whose prompt path that var would silently bypass).
    monkeypatch.delenv("OPENRAL_AUTO_INSTALL_DEPS", raising=False)

    # franka_panda matches rSkills with concrete model families (pi05, smolvla,
    # rldx, act, …) that have known install groups, so install_cmd is built and
    # the install/consent path is exercised. openarm only matches moveit rSkills
    # (model_family='') which have no install groups after pi05-openarm-vision
    # was removed, leaving install_cmd=None and the consent path unreachable.
    franka_yaml = _REPO_ROOT / "robots" / "franka_panda" / "robot.yaml"
    if not franka_yaml.is_file():
        pytest.skip(f"missing fixture: {franka_yaml}")

    # No pre-set consent; interactive TTY; user accepts; the install subprocess
    # "succeeds" (process-boundary fake). monkeypatch.delenv restores the absent
    # var on teardown, so this never leaks into other tests.
    monkeypatch.delenv("OPENRAL_AUTO_INSTALL_DEPS", raising=False)
    monkeypatch.setattr(
        _pd, "can_import_policy_family", lambda _family: (False, "forced miss for test")
    )
    monkeypatch.setattr(_sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr(_sys.stdout, "isatty", lambda: True)
    monkeypatch.setattr(typer, "confirm", lambda *_a, **_k: True)
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *a, **_k: subprocess.CompletedProcess(a[0] if a else [], 0),
    )

    # All matched skills stay blocked after the faked install → preflight raises
    # typer.Exit; the consent env var must have been set BEFORE that.
    with contextlib.suppress(typer.Exit):
        _preflight_palette_deps(repo_root=_REPO_ROOT, robot_yaml=franka_yaml)

    assert os.environ.get("OPENRAL_AUTO_INSTALL_DEPS") == "1"


@pytest.mark.usefixtures("_just_on_path")
def test_bh_preflight_warns_and_proceeds_when_some_skills_importable(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A partial miss drops the blocked skill(s) and PROCEEDS (no exit).

    The preflight is advisory: the reasoner already drops unimportable
    rSkills at on_configure and runs the rest. franka_panda's palette is
    robot-WIDE (matches act / molmoact2 / pi05 / rldx / smolvla / xvla),
    so blocking just one family must NOT take the whole launch down — the
    importable remainder is still dispatchable. Regression guard for the
    pre-fix behaviour where ANY missing extra hard-exited(1).
    """
    import sys as _sys

    from openral_sim import policy_deps as _pd

    franka_yaml = _REPO_ROOT / "robots" / "franka_panda" / "robot.yaml"
    if not franka_yaml.is_file():
        pytest.skip(f"missing fixture: {franka_yaml}")

    # Block ONLY the rldx family; every other family is reported
    # importable so the palette keeps a dispatchable remainder.
    monkeypatch.setenv("OPENRAL_AUTO_INSTALL_DEPS", "0")
    monkeypatch.setattr(
        _pd,
        "can_import_policy_family",
        lambda family: (False, "blocked for test") if family == "rldx" else (True, None),
    )
    monkeypatch.setattr(_sys.stdin, "isatty", lambda: False)
    monkeypatch.setattr(_sys.stdout, "isatty", lambda: False)

    # Must NOT raise — blocked rldx skill(s) are dropped, the rest proceed.
    _preflight_palette_deps(repo_root=_REPO_ROOT, robot_yaml=franka_yaml)

    out = capsys.readouterr().out
    assert "proceeding" in out, f"expected a warn-and-proceed message; got:\n{out}"
    assert "will be\ndropped" in out or "will be dropped" in out.replace("\n", " "), out
    # The rldx install hint is still surfaced so the operator can enable it.
    assert "--group rldx" in out, out


@pytest.mark.usefixtures("_just_on_path")
def test_bh_preflight_auto_installs_when_env_set(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """OPENRAL_AUTO_INSTALL_DEPS=1 installs missing extras + continues.

    Non-TTY (CI / background) path: the env var is the same unattended-
    consent signal openral_sim._assets / _deps honour. We fake the
    ``just sync`` subprocess (process boundary, CLAUDE.md §1.11) and flip
    the import probe to "importable" once it runs, then assert the
    preflight re-probes clean and returns without exiting.
    """
    import sys as _sys
    import types

    from openral_sim import policy_deps as _pd

    # franka_panda has rSkills with concrete model families → install_cmd built.
    # openarm only matches moveit rSkills (model_family='') with no install
    # groups after pi05-openarm-vision was removed, so install_cmd=None and
    # the auto-install path is unreachable.
    franka_yaml = _REPO_ROOT / "robots" / "franka_panda" / "robot.yaml"
    if not franka_yaml.is_file():
        pytest.skip(f"missing fixture: {franka_yaml}")

    state = {"installed": False}
    calls: list[list[str]] = []

    def fake_can_import(_family: str) -> tuple[bool, str | None]:
        return (True, None) if state["installed"] else (False, "missing before install")

    def fake_run(cmd: list[str], *, check: bool = False, cwd: str | None = None) -> object:
        calls.append(cmd)
        state["installed"] = True  # the install "succeeded"
        return types.SimpleNamespace(returncode=0)

    monkeypatch.setenv("OPENRAL_AUTO_INSTALL_DEPS", "1")
    monkeypatch.setattr(_pd, "can_import_policy_family", fake_can_import)
    monkeypatch.setattr(subprocess, "run", fake_run)
    monkeypatch.setattr(_sys.stdin, "isatty", lambda: False)
    monkeypatch.setattr(_sys.stdout, "isatty", lambda: False)

    # Must NOT raise — install runs, re-probe clears the block.
    _preflight_palette_deps(repo_root=_REPO_ROOT, robot_yaml=franka_yaml)

    assert calls, "auto-install should have shelled out to `just sync`"
    assert calls[0][:3] == ["just", "sync", "--all-packages"], calls[0]
    out = capsys.readouterr().out
    assert "extras installed" in out, out


@pytest.mark.usefixtures("_just_on_path")
def test_bh_preflight_auto_install_failure_exits_with_code(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A failed auto-install surfaces the non-zero exit, never drops silently."""
    import sys as _sys
    import types

    import typer
    from openral_sim import policy_deps as _pd

    # franka_panda has rSkills with concrete model families → install_cmd built
    # and the failed-install exit-code path is reachable. openarm only matches
    # moveit rSkills (model_family='') with no install groups after
    # pi05-openarm-vision was removed, so install_cmd=None and the failure path
    # would exit(1) for "palette empty", not exit(7) for "just sync failed".
    franka_yaml = _REPO_ROOT / "robots" / "franka_panda" / "robot.yaml"
    if not franka_yaml.is_file():
        pytest.skip(f"missing fixture: {franka_yaml}")

    def fake_run(cmd: list[str], *, check: bool = False, cwd: str | None = None) -> object:
        return types.SimpleNamespace(returncode=7)

    monkeypatch.setenv("OPENRAL_AUTO_INSTALL_DEPS", "1")
    monkeypatch.setattr(
        _pd, "can_import_policy_family", lambda _family: (False, "forced miss for test")
    )
    monkeypatch.setattr(subprocess, "run", fake_run)
    monkeypatch.setattr(_sys.stdin, "isatty", lambda: False)
    monkeypatch.setattr(_sys.stdout, "isatty", lambda: False)

    with pytest.raises(typer.Exit) as ei:
        _preflight_palette_deps(repo_root=_REPO_ROOT, robot_yaml=franka_yaml)
    assert ei.value.exit_code == 7


def test_bh_assert_ros2_packages_discoverable_all_present() -> None:
    """When every package resolves, the assertion is a no-op."""
    fake = {
        "openral_rskill_ros": "/ws/install/openral_rskill_ros",
        "openral_hal_node": "/ws/install/openral_hal_node",
    }
    assert_ros2_packages_discoverable(
        ["openral_rskill_ros", "openral_hal_node"],
        prefix_lookup=fake.get,
    )


def test_bh_assert_ros2_packages_discoverable_overlay_not_sourced() -> None:
    """Missing packages → ROSConfigError naming each and telling the user to source the overlay.

    Reproduces the operator failure seen with ``openral deploy sim --robot
    franka_panda``: ``ros2`` is on PATH but ``install/setup.bash`` was
    never sourced, so ``ros2 launch`` searches only ``/opt/ros/jazzy``
    and the OpenRAL packages are missing.
    """
    with pytest.raises(ROSConfigError) as ei:
        assert_ros2_packages_discoverable(
            ["openral_rskill_ros", "openral_hal_node"],
            prefix_lookup=lambda _pkg: None,
        )
    msg = str(ei.value)
    assert "openral_rskill_ros" in msg
    assert "openral_hal_node" in msg
    assert "just ros2-build" in msg
    assert "source install/setup.bash" in msg
    # Disambiguate the user's "is it called rskill now?" guess.
    assert "not ``rskill``" in msg


def test_bh_assert_ros2_packages_discoverable_partial_only_lists_missing() -> None:
    """A stale build where only the HAL is missing reports just the HAL."""
    fake = {"openral_rskill_ros": "/ws/install/openral_rskill_ros"}
    with pytest.raises(ROSConfigError) as ei:
        assert_ros2_packages_discoverable(
            ["openral_rskill_ros", "openral_hal_node"],
            prefix_lookup=fake.get,
        )
    msg = str(ei.value)
    assert "openral_hal_node" in msg
    assert "openral_rskill_ros" not in msg.split("ROS package(s):", 1)[1].split(".", 1)[0]


@pytest.mark.skipif(
    shutil.which("ros2") is None or os.environ.get("OPENRAL_DEPLOY_SIM_SMOKE") != "1",
    reason=(
        "ros2 not on PATH or OPENRAL_DEPLOY_SIM_SMOKE=1 not set. The live "
        "smoke test additionally needs ``just ros2-build`` + ``source "
        "install/setup.bash``."
    ),
)
def test_bh_deploy_sim_live_launch_openarm() -> None:
    """End-to-end: actually invoke ``ros2 launch`` against the openarm graph."""
    import subprocess
    import sysconfig
    import tempfile

    import yaml as _yaml

    invocation = resolve_launch_invocation(
        config=_OPENARM_CONFIG,
        robot_override=None,
        dashboard_port=4318,
        reset_to_pose_service=None,
        hal_param_overrides={"viewer_enabled": False},
    )
    hal_tmp = tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False, encoding="utf-8")
    try:
        _yaml.safe_dump({"/**": {"ros__parameters": invocation.hal_params}}, hal_tmp)
        hal_tmp.close()
        argv = [
            arg.replace("HAL_PARAMS_FILE_PLACEHOLDER", hal_tmp.name)
            for arg in invocation.argv_template
        ]
        # Mirror ``deploy_sim_command``: ros2 launch runs under the
        # system Python, so export OPENRAL_VENV_SITE + PYTHONPATH so
        # the launch's deferred openral_core / openral_safety imports
        # resolve against the workspace venv.
        env = os.environ.copy()
        venv_site = sysconfig.get_paths()["purelib"]
        env["OPENRAL_VENV_SITE"] = venv_site
        env["PYTHONPATH"] = (
            f"{venv_site}{os.pathsep}{env['PYTHONPATH']}" if env.get("PYTHONPATH") else venv_site
        )
        # The launch graph has no natural exit (lifecycle nodes tick
        # indefinitely until SIGINT/SIGTERM); we deliberately time it
        # out at 20s and treat that as "launch came up healthy". The
        # critical signal — that the safety kernel loaded from ROS
        # params — is captured in the partial stdout via subprocess's
        # output= buffer on TimeoutExpired.
        try:
            completed = subprocess.run(argv, timeout=20, check=False, capture_output=True, env=env)
        except subprocess.TimeoutExpired as exc:
            output = (exc.output or b"").decode(errors="replace")
            assert "envelope loaded from ROS params" in output, output
            return
        assert completed.returncode == 0, completed.stderr.decode(errors="replace")
    finally:
        Path(hal_tmp.name).unlink(missing_ok=True)


def test_bh_prepare_launch_env_defaults_expandable_segments(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """_prepare_launch_env (shared by `deploy sim` AND `deploy run`) defaults the
    expandable-segments CUDA allocator so the runtime_node's VLA load doesn't
    fragment-OOM on a tight 8 GiB GPU. ``setdefault`` → an operator
    override wins.

    Only the spelling the installed torch reads is set. Setting both used to be
    the cross-version story, but torch 2.9 renamed
    ``PYTORCH_CUDA_ALLOC_CONF`` → ``PYTORCH_ALLOC_CONF`` and logs a deprecation
    warning whenever the old one is present, so setting both meant that warning
    on every single launch.

    Regression guard: the fix originally lived only in run_launch_invocation, but
    `deploy sim` shells through deploy_sim_command's own inline env build — so the
    var never reached the runtime_node. Both paths now route through this helper.
    """
    import openral_core.gpu

    monkeypatch.delenv("PYTORCH_ALLOC_CONF", raising=False)
    monkeypatch.delenv("PYTORCH_CUDA_ALLOC_CONF", raising=False)
    # A discrete-GPU host: the real Tegra probe finds no L4T release file. The
    # Tegra branch has its own test below.
    monkeypatch.setattr(openral_core.gpu, "TEGRA_RELEASE_PATH", tmp_path / "nv_tegra_release")
    env = _prepare_launch_env()
    chosen = _alloc_conf_var()
    other = "PYTORCH_CUDA_ALLOC_CONF" if chosen == "PYTORCH_ALLOC_CONF" else "PYTORCH_ALLOC_CONF"
    assert env[chosen] == "expandable_segments:True"
    assert other not in env, "setting both spellings is what triggers torch's deprecation warning"
    assert env["OPENRAL_VENV_SITE"]  # venv site is exported for editable .pth resolution

    monkeypatch.setenv(chosen, "garbage_collection_threshold:0.9")
    assert _prepare_launch_env()[chosen] == "garbage_collection_threshold:0.9"


def test_bh_prepare_launch_env_leaves_the_allocator_alone_on_tegra(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """On a Jetson, expandable segments are NOT defaulted.

    torch's expandable-segments allocator queries NVML GPU-fabric info on its
    first allocation, which the integrated GPU cannot answer: on the lab AGX Orin
    (torch 2.13+cu130) the runtime_node raised ``Expected NVML_SUCCESS ==
    ...nvmlDeviceGetGpuFabricInfoV_...`` 363 s into a policy load, while the
    same load in the same venv without the variable succeeded. Unified memory
    also makes the discrete-card fragmentation headroom moot. An operator's
    explicit setting still passes through untouched.
    """
    import openral_core.gpu

    chosen = _alloc_conf_var()
    monkeypatch.delenv("PYTORCH_ALLOC_CONF", raising=False)
    monkeypatch.delenv("PYTORCH_CUDA_ALLOC_CONF", raising=False)
    # The real Tegra probe, pointed at a captured AGX Orin L4T release file.
    orin_release = Path(__file__).parent / "fixtures" / "jetson" / "orin_agx" / "nv_tegra_release"
    assert orin_release.is_file(), orin_release
    monkeypatch.setattr(openral_core.gpu, "TEGRA_RELEASE_PATH", orin_release)
    assert chosen not in _prepare_launch_env()

    monkeypatch.setenv(chosen, "expandable_segments:True")
    assert _prepare_launch_env()[chosen] == "expandable_segments:True"


def test_bh_run_launch_invocation_sets_expandable_segments(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """run_launch_invocation defaults PYTORCH_ALLOC_CONF=expandable_segments:True.

    The runtime_node loads VLA weights on the GPU; on a tight 8 GiB card the
    default CUDA allocator fragments and OOMs at the forward pass even for an
    NF4 model that otherwise fits (molmoact2-libero-nf4 peaks ~7.6 GiB).
    expandable_segments recovers the fragmented headroom.
    ``setdefault`` so an operator override wins. Only the spelling the installed
    torch reads is set — see the sibling `_prepare_launch_env` test for why
    setting both is not free.
    """
    import openral_cli.deploy_sim as _ds

    inv = resolve_launch_invocation(
        config=_OPENARM_CONFIG,
        robot_override=None,
        dashboard_port=4318,
        reset_to_pose_service=None,
        hal_param_overrides={"viewer_enabled": False},
    )
    captured: dict[str, dict[str, str]] = {}

    def _fake_run_launch(argv: list[str], env: dict[str, str], **_kw: object) -> int:
        captured["env"] = env
        return 0

    monkeypatch.setattr(_ds, "_run_launch", _fake_run_launch)
    import openral_core.gpu

    # The real Tegra probe, pointed at a release file that does not exist.
    monkeypatch.setattr(openral_core.gpu, "TEGRA_RELEASE_PATH", tmp_path / "nv_tegra_release")

    monkeypatch.delenv("PYTORCH_ALLOC_CONF", raising=False)
    monkeypatch.delenv("PYTORCH_CUDA_ALLOC_CONF", raising=False)
    assert run_launch_invocation(inv, run_preflight=False) == 0
    assert captured["env"][_alloc_conf_var()] == "expandable_segments:True"

    # An explicit operator setting must win (setdefault, not overwrite).
    monkeypatch.setenv(_alloc_conf_var(), "garbage_collection_threshold:0.9")
    assert run_launch_invocation(inv, run_preflight=False) == 0
    assert captured["env"][_alloc_conf_var()] == "garbage_collection_threshold:0.9"


def test_deploy_run_preflight_reaps_orphans_and_checks_the_overlay(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``deploy run`` must run the same preflights as ``deploy sim``.

    The overlay check and the orphan reap used to live only in the
    ``deploy sim`` command body, so a crashed ``deploy run`` left graph
    processes holding GPU memory and ``/dev/shm/fastrtps_*`` lockfiles until
    someone happened to run ``deploy sim`` — and the next ``deploy run``
    failed with a terse ``Failed init_port fastrtps_port7000`` rather than
    reaping them. Real hardware is where a stale HAL matters most.
    """
    import openral_cli.deploy_sim as _ds

    inv = resolve_launch_invocation(
        config=_OPENARM_CONFIG,
        robot_override=None,
        dashboard_port=4318,
        reset_to_pose_service=None,
        hal_param_overrides={"viewer_enabled": False},
    )
    called: list[str] = []

    def _reap(*_a: object, **_kw: object) -> int:
        called.append("reap")
        return 0

    monkeypatch.setattr(
        _ds,
        "assert_ros2_packages_discoverable",
        lambda *_a, **_kw: called.append("overlay_check"),
    )
    monkeypatch.setattr(_ds, "_kill_orphan_openral_graph_processes", _reap)
    monkeypatch.setattr(
        _ds,
        "_preflight_palette_deps",
        lambda **_kw: called.append("palette"),
    )
    monkeypatch.setattr(_ds, "_run_launch", lambda *_a, **_kw: 0)

    assert run_launch_invocation(inv, run_preflight=True) == 0

    assert called == ["overlay_check", "reap", "palette"], (
        f"expected the deploy-sim preflight order, got {called}"
    )


def test_deploy_run_preflight_can_still_be_skipped(monkeypatch: pytest.MonkeyPatch) -> None:
    """``run_preflight=False`` stays a full bypass — nothing probes or reaps."""
    import openral_cli.deploy_sim as _ds

    inv = resolve_launch_invocation(
        config=_OPENARM_CONFIG,
        robot_override=None,
        dashboard_port=4318,
        reset_to_pose_service=None,
        hal_param_overrides={"viewer_enabled": False},
    )
    called: list[str] = []

    monkeypatch.setattr(
        _ds, "assert_ros2_packages_discoverable", lambda *_a, **_kw: called.append("overlay_check")
    )
    monkeypatch.setattr(
        deploy_sim, "_kill_orphan_openral_graph_processes", lambda *_a, **_kw: called.append("reap")
    )
    monkeypatch.setattr(_ds, "_run_launch", lambda *_a, **_kw: 0)

    assert run_launch_invocation(inv, run_preflight=False) == 0
    assert called == []


# ── Launch process-group teardown (orphan-reap hardening) ───────────────────
#
# These exercise the real teardown path with real child processes (no
# mocks, CLAUDE.md §1.11): the bug they guard against is deploy_sim's
# launch tree orphaning onto /tf_static + the GPU when the CLI exits.


def _pgid_alive(pgid: int) -> bool:
    """True while any process in ``pgid`` is still alive (signal 0 probe)."""
    try:
        os.killpg(pgid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def test_terminate_launch_group_reaps_whole_session_tree() -> None:
    """``_terminate_launch_group`` SIGKILLs a child tree that ignores SIGINT.

    Spawns a session leader (``start_new_session=True``) that traps
    SIGINT and forks a grandchild — the shape of ``ros2 launch`` + a node
    that doesn't shut down cleanly. With a short grace the helper must
    escalate to SIGKILL and leave nothing in the group alive.
    """
    # Session leader ignores SIGINT, spawns a child, then sleeps. Mirrors
    # a launch tree where graceful SIGINT does NOT bring the tree down.
    script = (
        "import signal, subprocess, sys, time\n"
        "signal.signal(signal.SIGINT, signal.SIG_IGN)\n"
        "subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(120)'])\n"
        "time.sleep(120)\n"
    )
    proc = subprocess.Popen([sys.executable, "-c", script], start_new_session=True)
    pgid = os.getpgid(proc.pid)
    try:
        assert _pgid_alive(pgid)
        # grace_s small: SIGINT is ignored, so the helper must escalate.
        _terminate_launch_group(proc, grace_s=1.0)
        # Give the kernel a beat to reap after SIGKILL.
        for _ in range(50):
            if not _pgid_alive(pgid):
                break
            time.sleep(0.1)
        assert not _pgid_alive(pgid), "launch group survived teardown"
    finally:
        with __import__("contextlib").suppress(ProcessLookupError, OSError):
            os.killpg(pgid, signal.SIGKILL)


def test_terminate_launch_group_graceful_sigint_path() -> None:
    """A SIGINT-respecting tree exits within grace without needing SIGKILL."""
    # Default SIGINT handling: the process dies on the forwarded SIGINT.
    proc = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(120)"],
        start_new_session=True,
    )
    pgid = os.getpgid(proc.pid)
    try:
        _terminate_launch_group(proc, grace_s=10.0)
        assert proc.poll() is not None, "child should have exited on SIGINT"
        assert not _pgid_alive(pgid)
    finally:
        with __import__("contextlib").suppress(ProcessLookupError, OSError):
            os.killpg(pgid, signal.SIGKILL)


def test_run_launch_returns_exit_code_and_leaves_no_orphans(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``_run_launch`` runs a real command, returns its code, reaps the group.

    The host-wide argv sweep stays off: it kills every live deploy graph on the machine,
    and this test killed a running #418 Spark trial's launch, runtime, HAL and kernel
    (r4dr_shadow2, 2026-10-17), leaving its other nodes orphaned on the ROS domain.
    """
    monkeypatch.setenv("OPENRAL_SKIP_ORPHAN_REAP", "1")
    rc = _run_launch(
        [sys.executable, "-c", "import sys; sys.exit(7)"],
        dict(os.environ),
        grace_s=5.0,
    )
    assert rc == 7


def test_run_launch_child_honours_sigint_even_when_the_cli_ignores_it() -> None:
    """A CLI started with SIGINT ignored (``cmd &`` in a script, nohup) must not hand
    that to ``ros2 launch``: an ignored SIGINT is inherited across exec, the launch then
    ignores the very signal teardown forwards to it, and every node only dies at the
    SIGKILL/SIGTERM backstop (the HAL exit -15 of 2026-10-04's Isaac runs)."""
    probe = (
        "import signal, sys\n"
        "sys.exit(3 if signal.getsignal(signal.SIGINT) is signal.SIG_IGN else 0)"
    )
    previous = signal.signal(signal.SIGINT, signal.SIG_IGN)
    try:
        proc = _spawn_launch([sys.executable, "-c", probe], dict(os.environ))
    finally:
        signal.signal(signal.SIGINT, previous)
    assert proc.wait(timeout=30) == 0


def test_orphan_needles_cover_tf_publishers_and_sidecar() -> None:
    """The reaper matches the three process types that used to leak.

    Regression guard for the rldx-rc365 bug: the static_transform_publisher
    (z=0.4 /tf_static poisoning), the URDF robot_state_publisher, and the
    rldx GPU sidecar were absent from the needle set, so they survived
    every startup reap. Sample cmdlines are the real argv signatures
    observed live via ``/proc/<pid>/cmdline``.
    """
    static_tf = (
        "/opt/ros/jazzy/lib/tf2_ros/static_transform_publisher --x 0.0 --y 0.0 "
        "--z 0.4 --frame-id base_link --child-frame-id panda_link0 "
        "--ros-args -r __node:=static_base_link_to_panda_link0"
    )
    rsp = (
        "/opt/ros/jazzy/lib/robot_state_publisher/robot_state_publisher "
        "--ros-args -r __node:=robot_state_publisher --params-file /tmp/launch_params_x"
    )
    sidecar = (
        "/home/u/.cache/openral/rldx-sidecar/source/.venv/bin/python "
        "/home/u/.cache/openral/rldx-sidecar/boot_server.py"
    )
    assert _cmdline_is_openral_graph_process(static_tf)
    assert _cmdline_is_openral_graph_process(rsp)
    assert _cmdline_is_openral_graph_process(sidecar)
    # A CO-RUNNING third-party stack must survive the sweep. zed_wrapper runs
    # the very same robot_state_publisher / static_transform_publisher
    # executables under the same user; reaping them left the ZED node alive
    # with its optical frames gone, so octomap_server rejected every cloud for
    # an unknown source frame and the map stayed empty while the graph
    # reported healthy (observed on hardware 2026-09-07). Real argv from
    # `ros2 launch zed_wrapper zed_camera.launch.py`.
    zed_rsp = (
        "/opt/ros/jazzy/lib/robot_state_publisher/robot_state_publisher "
        "--ros-args -r __node:=zed_state_publisher -r __ns:=/zed "
        "--params-file /tmp/launch_params_ni2h -r robot_description:=zed_description"
    )
    zed_static_tf = (
        "/opt/ros/jazzy/lib/tf2_ros/static_transform_publisher --x 0 --y 0 --z 0 "
        "--frame-id map --child-frame-id zed_odom "
        "--ros-args -r __node:=zed_map_broadcaster -r __ns:=/zed"
    )
    assert not _cmdline_is_openral_graph_process(zed_rsp)
    assert not _cmdline_is_openral_graph_process(zed_static_tf)
    # Perception / critic graph nodes (were leaking when graceful shutdown
    # overran ``grace_s``).
    reward_node = (
        "python3 /ws/install/lib/openral_perception_ros/reward_monitor_node.py "
        "--ros-args -r __node:=openral_reward_monitor"
    )
    detector_node = (
        "python3 /ws/install/lib/openral_perception_ros/ros_image_detector_node.py "
        "--ros-args -r __node:=openral_ros_image_detector_omdet_turbo_locator"
    )
    critic_node = (
        "python3 /ws/install/lib/openral_reasoner_ros/critic_producer_node.py "
        "--ros-args -r __node:=openral_critic_producer"
    )
    assert _cmdline_is_openral_graph_process(reward_node)
    assert _cmdline_is_openral_graph_process(detector_node)
    assert _cmdline_is_openral_graph_process(critic_node)
    # An unrelated user process must NOT match.
    assert not _cmdline_is_openral_graph_process("/usr/bin/python3 -m http.server 8000")
    # An unrelated torch compile_worker (not under the openral sidecar venv)
    # must NOT match — the needle is the openral cache path, not torch itself.
    assert not _cmdline_is_openral_graph_process(
        "/usr/bin/python /usr/lib/python3.12/site-packages/torch/_inductor/"
        "compile_worker/__main__.py --kind=fork"
    )
    # A non-openral static_transform_publisher (different executable path
    # prefix is still tf2_ros, so this WOULD match) — but an unrelated
    # editor / shell must not.
    assert not _cmdline_is_openral_graph_process("vim /etc/hosts")


def test_orphan_needles_cover_the_world_voxel_nodes() -> None:
    """The octomap pair was the one graph member the sweep never matched.

    `ros2 launch` starts them in their own session, so a caller's ``killpg``
    misses them too — between the two gaps they were the only nodes that could
    survive indefinitely, and 46 of them (oldest 23.7 h) were found alive on
    a dev laptop on 2026-09-10. The cost is not the RSS: each holds its Fast-DDS
    ``fastrtps_port<N>_el`` lock file, so the next run on that domain fails
    ``open_and_lock_file`` and its policy is handed 0 chunks.

    Real argv signatures read from ``/proc/<pid>/cmdline`` of the survivors.
    """
    voxel_bridge = (
        "/home/u/workspace/openral/install/lib/openral_octomap_bridge/octomap_voxel_bridge "
        "--ros-args -r __node:=openral_octomap_voxel_bridge "
        "--params-file /tmp/launch_params_ab12cd"
    )
    octomap_server = (
        "/opt/ros/jazzy/lib/octomap_server/octomap_server_node "
        "--ros-args -r __node:=openral_octomap_server "
        "-r cloud_in:=/openral/points --params-file /tmp/launch_params_ef34gh"
    )
    assert _cmdline_is_openral_graph_process(voxel_bridge)
    assert _cmdline_is_openral_graph_process(octomap_server)
    # ``octomap_server_node`` is an upstream binary any stack may run — the ZED
    # lesson above — so a co-running one under a different node name survives.
    foreign_server = (
        "/opt/ros/jazzy/lib/octomap_server/octomap_server_node "
        "--ros-args -r __node:=zed_octomap_server -r __ns:=/zed"
    )
    assert not _cmdline_is_openral_graph_process(foreign_server)


def test_reap_is_skipped_when_parallel_workers_share_the_host(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``OPENRAL_SKIP_ORPHAN_REAP=1`` was documented in three places, read in none.

    The sweep matches by argv signature, which is identical across the
    battery's concurrent workers, so worker B's startup reap killed worker A's
    live graph. ``tools/ceiling_battery.sh`` has exported this since it went
    parallel; until now it bought nothing, and worker 1 idled 626 s to its
    timeout having never seen its action server.
    """
    called: list[str] = []
    monkeypatch.setattr(
        deploy_sim, "_kill_orphan_openral_graph_processes", lambda *_a, **_kw: called.append("reap")
    )

    monkeypatch.setenv("OPENRAL_SKIP_ORPHAN_REAP", "1")
    deploy_sim._reap_orphans_with_log()
    assert called == [], "a concurrent sibling's graph must survive the sweep"

    monkeypatch.delenv("OPENRAL_SKIP_ORPHAN_REAP")
    deploy_sim._reap_orphans_with_log()
    assert called == ["reap"], "the default is still to reap"


def test_real_deploy_refuses_skip_orphan_reap(monkeypatch: pytest.MonkeyPatch) -> None:
    """HZ-0390-5 option (b): ``deploy run`` refuses the skip; ``deploy sim`` keeps it.

    On real hardware a skipped sweep can leave a live HAL with no kernel,
    watchdog or E-stop behind it. The refusal is raised by the resolver, before
    any launch argv exists, so ``deploy run`` never reaches ``_run_launch``.
    """
    monkeypatch.setenv("OPENRAL_SKIP_ORPHAN_REAP", "1")
    with pytest.raises(ROSConfigError, match="OPENRAL_SKIP_ORPHAN_REAP"):
        resolve_launch_invocation(
            config=None,
            robot_override="ur5e",
            dashboard_port=4318,
            reset_to_pose_service=None,
            hal_param_overrides=None,
            hal_mode="real",
        )

    invocation = resolve_launch_invocation(
        config=None,
        robot_override="ur5e",
        dashboard_port=4318,
        reset_to_pose_service=None,
        hal_param_overrides=None,
        hal_mode="sim",
    )
    assert invocation.hal_mode == "sim"
    reaped: list[str] = []
    monkeypatch.setattr(
        deploy_sim, "_kill_orphan_openral_graph_processes", lambda *_a, **_kw: reaped.append("r")
    )
    deploy_sim._reap_orphans_with_log()
    assert reaped == [], "deploy sim still honours the skip"


def test_exit_sweep_spares_a_concurrent_siblings_graph(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``_run_launch``'s exit sweep honours ``OPENRAL_SKIP_ORPHAN_REAP=1`` too.

    The startup reap honoured the flag, but the sweep that runs when a launch
    exits did not: the first battery worker to finish SIGKILLed every other
    worker's live graph. A real sibling process carrying a graph needle in its
    argv must survive a real ``_run_launch`` that exits while the flag is set.
    """
    sibling = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(30)", "deploy_e2e.launch.py"]
    )
    try:
        cmdline = Path(f"/proc/{sibling.pid}/cmdline")
        deadline = time.monotonic() + 5.0
        while b"deploy_e2e" not in cmdline.read_bytes() and time.monotonic() < deadline:
            time.sleep(0.01)
        monkeypatch.setenv("OPENRAL_SKIP_ORPHAN_REAP", "1")
        assert deploy_sim._run_launch(["true"], dict(os.environ), grace_s=1.0) == 0
        # SIGKILL lands asynchronously; give it time to show before asserting.
        with pytest.raises(subprocess.TimeoutExpired):
            sibling.wait(timeout=0.5)
    finally:
        sibling.kill()
        sibling.wait()


def test_scan_params_derived_from_robot_yaml_lidar() -> None:
    """Single source — deploy_sim maps the panda_mobile
    robot.yaml ``lidar_2d`` sensor onto the HAL ``scan_*`` ROS params
    instead of hardcoding a per-robot scan envelope."""
    description = RobotDescription.from_yaml(
        str(_REPO_ROOT / "robots" / "panda_mobile" / "robot.yaml")
    )
    lidar = description.lidar_sensor
    assert lidar is not None, "panda_mobile robot.yaml must declare a lidar_2d sensor"
    assert _scan_params_from_description(description) == {
        "scan_publish_rate_hz": lidar.rate_hz,
        "scan_n_beams": lidar.n_channels,
        "scan_max_range_m": lidar.range_max_m,
        "scan_min_range_m": lidar.range_min_m,
    }


def test_scan_params_empty_for_robot_without_lidar() -> None:
    """The derivation is generic + a no-op: a manipulator with no
    ``lidar_2d`` sensor yields no ``scan_*`` params."""
    description = RobotDescription.from_yaml(str(_REPO_ROOT / "robots" / "openarm" / "robot.yaml"))
    assert description.lidar_sensor is None
    assert _scan_params_from_description(description) == {}


def test_nav2_param_overrides_from_robot_yaml() -> None:
    """Nav2 footprint + robot_radius + inflation_radius + motion_model derive
    from the panda_mobile robot.yaml (footprint_polygon + footprint_radius +
    base_kinematics) so the Nav2 bringup needs no hand-vendored per-robot param
    values."""
    description = RobotDescription.from_yaml(
        str(_REPO_ROOT / "robots" / "panda_mobile" / "robot.yaml")
    )
    assert description.footprint_radius == pytest.approx(0.35)
    assert description.base_kinematics == "omni"
    # inflation_radius = the polygon's circumscribed radius hypot(0.35, 0.25)
    # (0.430, > footprint_radius) + NAV2_INFLATION_CLEARANCE_M (0.05) = 0.480,
    # >= the 0.444 m padded circumscribed radius Nav2 computes.
    assert description.nav2_param_overrides() == {
        # The measured outline, not the circle: only a polygon can be grown to
        # cover a carried payload, which is what openral_nav2_bringup's
        # footprint publisher pushes onto the costmaps at runtime.
        "footprint": "[[0.35, 0.25], [-0.35, 0.25], [-0.35, -0.25], [0.35, -0.25]]",
        "robot_radius": "0.35",
        "inflation_radius": "0.480",
        "motion_model": "Omni",
    }


def test_nav2_param_overrides_emit_the_use_the_radius_sentinel_without_a_polygon() -> None:
    """A radius-only mobile base must not inherit the base file's polygon.

    Nav2 reads both ``""`` and ``"[]"`` as "no polygon, use robot_radius". Were
    the key left unrewritten, a robot with no ``footprint_polygon`` would take
    whatever outline the shared ``nav2_panda_mobile.yaml`` happens to ship —
    panda's — onto its own collision surface.
    """
    description = RobotDescription.from_yaml(
        str(_REPO_ROOT / "robots" / "panda_mobile" / "robot.yaml")
    ).model_copy(update={"footprint_polygon": None})

    assert description.nav2_footprint_param() == "[]"
    assert description.nav2_param_overrides()["footprint"] == "[]"


def test_nav2_param_overrides_empty_for_fixed_base_arm() -> None:
    """A fixed-base arm declares no mobile-base props -> no Nav2 overrides."""
    description = RobotDescription.from_yaml(str(_REPO_ROOT / "robots" / "openarm" / "robot.yaml"))
    assert description.footprint_radius is None
    assert description.base_kinematics is None
    assert description.nav2_param_overrides() == {}


def test_footprint_polygon_accepts_valid_and_rejects_too_few_points() -> None:
    """footprint_polygon is optional; when set it needs >= 3 base-frame XY points."""
    base = RobotDescription.from_yaml(
        str(_REPO_ROOT / "robots" / "panda_mobile" / "robot.yaml")
    ).model_dump()

    ok = RobotDescription.model_validate(
        {**base, "footprint_polygon": [[0.35, 0.25], [-0.35, 0.25], [-0.35, -0.25]]}
    )
    assert ok.footprint_polygon == [(0.35, 0.25), (-0.35, 0.25), (-0.35, -0.25)]

    with pytest.raises(ValidationError):
        RobotDescription.model_validate({**base, "footprint_polygon": [[0.0, 0.0], [1.0, 1.0]]})

    with pytest.raises(ValidationError):
        RobotDescription.model_validate({**base, "footprint_polygon": []})


def test_footprint_polygon_rejects_non_finite_vertices() -> None:
    """NaN/inf vertices are rejected (they would silently render nothing)."""
    base = RobotDescription.from_yaml(
        str(_REPO_ROOT / "robots" / "panda_mobile" / "robot.yaml")
    ).model_dump()
    for bad in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValidationError):
            RobotDescription.model_validate(
                {**base, "footprint_polygon": [[0.0, 0.0], [1.0, 0.0], [0.0, bad]]}
            )


def test_footprint_polygon_defaults_none_for_fixed_base_arm() -> None:
    description = RobotDescription.from_yaml(str(_REPO_ROOT / "robots" / "openarm" / "robot.yaml"))
    assert description.footprint_polygon is None


def test_panda_mobile_declares_real_footprint_polygon() -> None:
    """panda_mobile carries the OmronMobileBase collision box as a 0.70x0.50 m
    rectangle (half-extents 0.35 x 0.25), centered on base_link."""
    description = RobotDescription.from_yaml(
        str(_REPO_ROOT / "robots" / "panda_mobile" / "robot.yaml")
    )
    assert description.footprint_polygon == [
        (0.35, 0.25),
        (-0.35, 0.25),
        (-0.35, -0.25),
        (0.35, -0.25),
    ]


# ── Foxglove live-scene bridge ────────────────────────────────────────────────


def test_deploy_sim_foxglove_follows_the_dashboard_by_default() -> None:
    """The Foxglove bridge is on whenever the dashboard is (ADR-0129), off headless.

    The dashboard's 3D view proxies the bridge at ``/ws``, so a deploy with the
    dashboard gets it without ``--foxglove``; ``--no-dashboard`` keeps the
    headless/CI boot path bridge-free.
    """
    invocation = resolve_launch_invocation(
        config=_OPENARM_CONFIG,
        robot_override=None,
        dashboard_port=4318,
        reset_to_pose_service=None,
        hal_param_overrides=None,
    )
    assert invocation.enable_foxglove is True
    assert invocation.foxglove_port == 8765
    joined = " ".join(invocation.argv_template)
    assert "enable_foxglove:=true" in joined
    assert "foxglove_port:=8765" in joined
    headless = resolve_launch_invocation(
        config=_OPENARM_CONFIG,
        robot_override=None,
        dashboard_port=4318,
        reset_to_pose_service=None,
        hal_param_overrides=None,
        enable_dashboard=False,
    )
    assert headless.enable_foxglove is False
    assert "enable_foxglove:=false" in " ".join(headless.argv_template)


def test_deploy_sim_foxglove_enabled_forwards_launch_args() -> None:
    """``--foxglove`` forwards ``enable_foxglove:=true`` + the port.

    The launch file reads these args in ``compose_runtime_graph`` to decide
    whether to append the bridge node wrapped in a ``TimerAction``.
    """
    invocation = resolve_launch_invocation(
        config=_OPENARM_CONFIG,
        robot_override=None,
        dashboard_port=4318,
        reset_to_pose_service=None,
        hal_param_overrides=None,
        enable_foxglove=True,
        foxglove_port=8765,
    )
    assert invocation.enable_foxglove is True
    assert invocation.foxglove_port == 8765
    joined = " ".join(invocation.argv_template)
    assert "enable_foxglove:=true" in joined
    assert "foxglove_port:=8765" in joined


def test_deploy_sim_foxglove_custom_port_forwarded() -> None:
    """A custom ``--foxglove-port`` is forwarded into the launch argv."""
    invocation = resolve_launch_invocation(
        config=_OPENARM_CONFIG,
        robot_override=None,
        dashboard_port=4318,
        reset_to_pose_service=None,
        hal_param_overrides=None,
        enable_foxglove=True,
        foxglove_port=9999,
    )
    assert invocation.foxglove_port == 9999
    assert "foxglove_port:=9999" in " ".join(invocation.argv_template)


# ── Deploy memory bundle (--memory-dir) ─────────────────────────────────────


def _resolve_with_memory_dir(memory_dir: str) -> object:
    return resolve_launch_invocation(
        config=_OPENARM_CONFIG,
        robot_override=None,
        dashboard_port=4318,
        reset_to_pose_service=None,
        hal_param_overrides=None,
        memory_dir=memory_dir,
    )


def test_deploy_sim_memory_dir_forwards_all_present_bundle_artifacts(tmp_path: Path) -> None:
    """--memory-dir forwards a launch arg per present bundle artifact."""
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    (bundle / "scene_graph.json").write_text("{}", encoding="utf-8")
    (bundle / "map.yaml").write_text("image: map.pgm\n", encoding="utf-8")
    (bundle / "object_memory.json").write_text("{}", encoding="utf-8")
    argv = _resolve_with_memory_dir(str(bundle)).argv_template  # type: ignore[attr-defined]
    assert f"memory_md_path:={bundle / 'MEMORY.md'}" in argv
    # object_memory.json opts the world-state object memory into persistence (issue #636).
    assert f"object_memory_path:={bundle / 'object_memory.json'}" in argv
    assert f"spatial_memory_path:={bundle / 'scene_graph.json'}" in argv
    assert f"map_path:={bundle / 'map.yaml'}" in argv


def test_deploy_sim_memory_dir_omits_absent_artifacts(tmp_path: Path) -> None:
    """A fresh bundle (only the dir) forwards memory_md_path but not scene_graph / map."""
    bundle = tmp_path / "empty_bundle"
    bundle.mkdir()
    argv = _resolve_with_memory_dir(str(bundle)).argv_template  # type: ignore[attr-defined]
    assert any(a.startswith("memory_md_path:=") for a in argv)
    assert not any(a.startswith("spatial_memory_path:=") for a in argv)
    assert not any(a.startswith("map_path:=") for a in argv)
    assert not any(a.startswith("object_memory_path:=") for a in argv)


def test_deploy_sim_no_memory_dir_forwards_no_bundle_args() -> None:
    """Without --memory-dir (and no scene memory_dir) no bundle args are forwarded."""
    invocation = resolve_launch_invocation(
        config=_OPENARM_CONFIG,
        robot_override=None,
        dashboard_port=4318,
        reset_to_pose_service=None,
        hal_param_overrides=None,
    )
    argv = invocation.argv_template
    assert not any(a.startswith("memory_md_path:=") for a in argv)
    assert not any(a.startswith("map_path:=") for a in argv)


def test_deploy_sim_memory_dir_must_be_existing_directory(tmp_path: Path) -> None:
    """A --memory-dir that is not an existing directory fails loud (not a silent skip)."""
    with pytest.raises(ROSConfigError, match=r"not an existing directory"):
        _resolve_with_memory_dir(str(tmp_path / "does_not_exist"))


# ── Multi-task deploy (LIBERO spatial) ────────────────────────────────────


def test_deploy_sim_initial_task_forwarded_as_prompt() -> None:
    """--initial-task is the only source of the deploy startup prompt."""
    override = "put the groceries in the basket"
    invocation = resolve_launch_invocation(
        config=_LIBERO_PNP_CONFIG,
        robot_override=None,
        dashboard_port=4318,
        reset_to_pose_service=None,
        hal_param_overrides=None,
        initial_task_prompt=override,
    )
    assert invocation.initial_task_prompt == override
    assert any(f"initial_task_prompt:={override}" in arg for arg in invocation.argv_template)


def test_deploy_sim_no_tasks_no_initial_prompt() -> None:
    """A DeployScene without tasks: produces empty initial_task_prompt (idle mode)."""
    invocation = resolve_launch_invocation(
        config=_OPENARM_CONFIG,
        robot_override=None,
        dashboard_port=4318,
        reset_to_pose_service=None,
        hal_param_overrides=None,
    )
    assert invocation.initial_task_prompt == ""
    # No initial_task_prompt:= in argv when there are no tasks.
    assert all("initial_task_prompt:=" not in arg for arg in invocation.argv_template)


def test_deploy_sim_dry_run_libero_shows_startup_prompt() -> None:
    """deploy sim --initial-task … --dry-run shows startup_prompt in output + argv."""
    assert _LIBERO_PNP_CONFIG.is_file(), f"missing fixture: {_LIBERO_PNP_CONFIG}"
    runner = CliRunner()
    result = runner.invoke(
        app,
        [
            "deploy",
            "sim",
            "--config",
            str(_LIBERO_PNP_CONFIG),
            "--initial-task",
            "pick the bowl and place it on the plate",
            "--dry-run",
        ],
    )
    assert result.exit_code == 0, result.output
    # The rich summary block must mention the startup prompt
    assert "startup_prompt" in result.output
    # And the argv must carry the initial_task_prompt argument
    assert "initial_task_prompt:=" in result.output


def test_deploy_sim_help_includes_initial_task_flag() -> None:
    """``openral deploy sim --help`` documents the --initial-task flag."""
    runner = CliRunner()
    result = runner.invoke(app, ["deploy", "sim", "--help"])
    assert result.exit_code == 0, result.output
    assert "--initial-task" in result.output


_SO101_BENCH_CONFIG = _REPO_ROOT / "scenes" / "deploy" / "so101_bench.yaml"


def test_deploy_scene_runtime_block_parses_from_so101_bench() -> None:
    """so101_bench pins its full DeployRuntime posture explicitly (real fixture)."""
    from openral_core import DeployScene

    scene = DeployScene.from_yaml(str(_SO101_BENCH_CONFIG))
    rt = scene.runtime
    assert rt is not None
    assert rt.enable_slam is False
    assert rt.enable_nav2 is False
    assert rt.enable_octomap is False
    assert rt.enable_octomap_kernel_check is True
    # Detector-off is the committed default for this scene: on the 8 GB bench
    # card the two detector processes (0.9 + 1.3 GB) alongside the reward
    # monitor left 125 MiB and the VLA load OOM'd. Pass
    # ``--enable-object-detector`` to opt back in on a larger card.
    assert rt.enable_object_detector is False
    assert rt.enable_reward_monitor is True
    assert rt.enable_critic is False
    assert rt.spatial_memory_ingest is True


def test_deploy_sim_scene_runtime_applies_when_cli_unset() -> None:
    """DeployScene.runtime pins the posture when no CLI flag is passed.

    so101_bench pins ``enable_reward_monitor: true`` — the resolver must bring
    the reward leg up (auto-pairing the manifest) with no CLI flag at all.
    """
    invocation = resolve_launch_invocation(
        config=_SO101_BENCH_CONFIG,
        robot_override=None,
        dashboard_port=4318,
        reset_to_pose_service=None,
        hal_param_overrides=None,
    )
    joined = " ".join(invocation.argv_template)
    assert "enable_reward_monitor:=true" in joined
    assert "reward_monitor_manifest:=" in joined  # auto-paired / default in-tree manifest
    assert "enable_slam:=false" in joined
    assert "enable_critic:=false" in joined


def test_deploy_sim_cli_flag_overrides_scene_runtime() -> None:
    """An explicit CLI flag beats the scene's runtime block (CLI > scene > auto)."""
    invocation = resolve_launch_invocation(
        config=_SO101_BENCH_CONFIG,
        robot_override=None,
        dashboard_port=4318,
        reset_to_pose_service=None,
        hal_param_overrides=None,
        enable_reward_monitor=False,
    )
    joined = " ".join(invocation.argv_template)
    assert "enable_reward_monitor:=false" in joined
    assert "reward_monitor_manifest:=" not in joined


# ---------------------------------------------------------------------------
# Repo-root resolution (`_repo_root_from`)
#
# The robots/ and rskills/ manifest trees are repo data, not package data, so
# a wheel install's __file__ lives in site-packages and has no robots/
# ancestor. These cover the three-step resolution order that keeps `openral
# deploy sim` usable off a published wheel.
# ---------------------------------------------------------------------------


def _make_fake_checkout(root: Path) -> Path:
    """Create a directory that looks like an OpenRAL checkout to the resolver."""
    (root / "robots").mkdir(parents=True)
    (root / "rskills").mkdir(parents=True)
    return root


def test_repo_root_from_source_checkout_walks_up_from_file(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Step 2: an editable/source install resolves from the module's __file__."""
    monkeypatch.delenv("OPENRAL_REPO_ROOT", raising=False)
    root = deploy_sim._repo_root_from(Path(deploy_sim.__file__))
    assert (root / "robots").is_dir()
    assert (root / "rskills").is_dir()
    # The real in-tree fixture this repo ships, so we know we found *our* root.
    assert (root / "robots" / "panda_mobile" / "robot.yaml").is_file()


def test_repo_root_from_wheel_install_falls_back_to_cwd(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Step 3: a site-packages __file__ still resolves when cwd is a checkout.

    This is the wheel-install case: `uv tool install openral-cli` puts
    deploy_sim.py under ~/.local/share/uv/tools/, which has no robots/
    ancestor, so the __file__ walk cannot succeed and only cwd can.
    """
    monkeypatch.delenv("OPENRAL_REPO_ROOT", raising=False)
    site_packages = tmp_path / "site-packages" / "openral_cli"
    site_packages.mkdir(parents=True)
    checkout = _make_fake_checkout(tmp_path / "checkout")
    monkeypatch.chdir(checkout)

    assert deploy_sim._repo_root_from(site_packages / "deploy_sim.py") == checkout


def test_repo_root_from_env_override_wins(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Step 1: OPENRAL_REPO_ROOT beats both the __file__ walk and cwd."""
    checkout = _make_fake_checkout(tmp_path / "explicit")
    monkeypatch.setenv("OPENRAL_REPO_ROOT", str(checkout))

    # Start from the real source tree, which would otherwise resolve to the
    # actual repo root — the env var must take precedence over it.
    assert deploy_sim._repo_root_from(Path(deploy_sim.__file__)) == checkout


def test_repo_root_from_env_override_rejects_non_checkout(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A bogus OPENRAL_REPO_ROOT fails loud rather than silently falling through."""
    empty = tmp_path / "not-a-checkout"
    empty.mkdir()
    monkeypatch.setenv("OPENRAL_REPO_ROOT", str(empty))

    with pytest.raises(ROSConfigError, match="does not look like an OpenRAL checkout"):
        deploy_sim._repo_root_from(Path(deploy_sim.__file__))


def test_repo_root_from_unresolvable_names_both_escape_hatches(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """With no checkout anywhere, the error must point at clone + env var."""
    monkeypatch.delenv("OPENRAL_REPO_ROOT", raising=False)
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)

    with pytest.raises(ROSConfigError) as excinfo:
        deploy_sim._repo_root_from(elsewhere / "deploy_sim.py")

    message = str(excinfo.value)
    assert "OPENRAL_REPO_ROOT" in message
    assert "git clone" in message


# ---------------------------------------------------------------------------
# Scene-asset preflight (`_preflight_scene_assets`)
#
# Slow out-of-tree provisioning — RoboCasa's ~11 GB asset pull, the Isaac /
# RoboTwin sidecar venvs, the RLBench / BEHAVIOR / VLABench "install it
# yourself" refusals — otherwise happens inside the HAL's on_configure, which
# tools/lifecycle_autostart.py bounds at 300 s and the nav2 palette re-seed
# helper at 120 s. Provisioning ahead of `ros2 launch` takes that work out of
# the deadline. Real in-tree scene YAMLs + the real registry, no mocks
# (CLAUDE.md §1.11).
# ---------------------------------------------------------------------------


def test_scene_asset_preflight_is_a_noop_without_a_config() -> None:
    """No scene, nothing to provision — and no import of the sim stack."""
    deploy_sim._preflight_scene_assets(None)


def test_scene_asset_preflight_skips_scenes_with_nothing_to_fetch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A pip-only backend must not reach `ensure_backend_deps` at all.

    LIBERO installs from a dependency group and fetches no out-of-tree asset
    bundle, so it registers no `provision=` hook. Prompting about an install
    the launch does not need would be pure noise.
    """
    called: list[str] = []

    def _boom(backend_id: str) -> None:
        called.append(backend_id)
        raise AssertionError("provisioner reached for a scene with no provision hook")

    monkeypatch.setattr("openral_sim._deps.ensure_backend_deps", _boom)
    deploy_sim._preflight_scene_assets(Path("scenes/deploy/libero_object.yaml"))
    assert called == []


def test_scene_asset_preflight_provisions_the_kitchen_fork(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A `robocasa/<task>` scene provisions the kitchen fork before launch.

    Stops at `ensure_backend_deps` so the assertion holds on a host without
    robocasa installed — the fork id is the part that was historically wrong,
    and raising from there also re-checks the advisory contract.
    """
    seen: list[str] = []

    def _record_then_stop(backend_id: str) -> None:
        seen.append(backend_id)
        raise RuntimeError("stop before the import probe")

    monkeypatch.setattr("openral_sim._deps.ensure_backend_deps", _record_then_stop)
    deploy_sim._preflight_scene_assets(Path("scenes/deploy/robocasa_baguette.yaml"))
    assert seen == ["robocasa_kitchen"]


def test_scene_asset_preflight_provisions_a_sidecar_backend(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The preflight generalises past RoboCasa to the sidecar backends.

    An Isaac scene builds a multi-GB NVIDIA-index venv on first use; that is
    the same 300 s `on_configure` race RoboCasa hit, so it must be provisioned
    ahead of the launch too.
    """
    seen: list[str] = []

    monkeypatch.setattr("openral_sim._deps.ensure_backend_deps", seen.append)
    monkeypatch.setattr(
        "openral_sim.backends.isaac_sim._sidecar_python",
        lambda: seen.append("venv"),
    )

    deploy_sim._preflight_scene_assets(Path("scenes/deploy/isaac_franka_urdf.yaml"))

    assert seen == ["isaac_client", "venv"]


def test_scene_asset_preflight_is_advisory_when_provisioning_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A provisioning failure must not abort the launch.

    The backend retries at on_configure and raises a typed error carrying the
    upstream stderr, which is a better message than anything we could
    synthesise here — so the preflight warns and returns.
    """
    monkeypatch.setattr("openral_sim._deps.ensure_backend_deps", lambda backend_id: None)

    def _fail() -> None:
        raise RuntimeError("network is down")

    monkeypatch.setattr("openral_sim.backends.isaac_sim._sidecar_python", _fail)
    # Must not raise.
    deploy_sim._preflight_scene_assets(Path("scenes/deploy/isaac_franka_urdf.yaml"))


@pytest.mark.parametrize(
    ("scene_id", "backend_id"),
    [
        ("robocasa", "robocasa_kitchen"),
        ("robocasa/PickPlaceCounterToCabinet", "robocasa_kitchen"),
        ("robocasa/gr1/PnPCanToDrawerClose", "robocasa_gr1"),
    ],
)
def test_robocasa_scenes_declare_their_own_fork(
    scene_id: str, backend_id: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each robocasa scene's hook provisions the fork that scene actually needs.

    The kitchen and GR1 packages both import as `robocasa` and ship different
    asset trees, so provisioning the wrong one leaves the scene unrunnable.
    """
    from openral_sim import SCENES

    seen: list[str] = []

    def _record_then_stop(requested: str) -> None:
        seen.append(requested)
        raise RuntimeError("stop before the import probe")

    monkeypatch.setattr("openral_sim._deps.ensure_backend_deps", _record_then_stop)

    provision = SCENES.provision(scene_id)
    assert provision is not None
    with pytest.raises(RuntimeError):
        provision()
    assert seen == [backend_id]


def test_every_backend_with_out_of_tree_assets_declares_a_provisioner() -> None:
    """The registry, not the CLI, is the list of what needs preflighting.

    A new backend that clones a repo or downloads an asset bundle inside its
    scene factory silently reintroduces the `on_configure` timeout unless it
    declares `provision=`. Pinning both sides of the split makes that an
    explicit choice rather than an omission.
    """
    from openral_sim import SCENES

    needs_assets = {"robocasa", "isaac_sim", "robotwin", "rlbench", "behavior", "vlabench"}
    # Pip-installed backends: a dependency group is all they need.
    pip_only = {"libero_object", "metaworld", "maniskill3", "aloha_transfer_cube", "pusht"}

    for scene_id in sorted(needs_assets):
        assert SCENES.provision(scene_id) is not None, f"{scene_id} lost its provision hook"
    for scene_id in sorted(pip_only):
        assert SCENES.provision(scene_id) is None, f"{scene_id} gained an unexpected hook"


# ── Synthetic RoboCasa `head` nav camera, derived from the palette (issue #91) ──


def _matched(robot_id: str) -> list[RSkillManifest]:
    """Capability-matched in-tree manifests for a robot, as the preflight sees them."""
    robot_yaml = _REPO_ROOT / "robots" / robot_id / "robot.yaml"
    if not robot_yaml.is_file():
        pytest.skip(f"missing fixture: {robot_yaml}")
    return _capability_matched_manifests(_REPO_ROOT, RobotDescription.from_yaml(str(robot_yaml)))


def test_bh_head_cam_enabled_when_palette_consumes_it(monkeypatch: pytest.MonkeyPatch) -> None:
    """panda_mobile matches the InternVLA-N1 VLN rSkill → head cam turned on.

    The nav rSkill declares ``observation.images.head`` in ``sensors_required``
    and RoboCasa only renders that camera under ``OPENRAL_ROBOCASA_HEAD_CAM``.
    Nothing used to set it, so the pairing the nav scene exists for produced no
    head frames at all (issue #91).
    """
    monkeypatch.delenv(_HEAD_CAM_ENV, raising=False)
    matched = _matched("panda_mobile")
    assert any(
        s.vla_feature_key == "observation.images.head" for m in matched for s in m.sensors_required
    ), "fixture drift: no capability-matched panda_mobile rSkill consumes the head camera"

    assert _apply_palette_head_cam(matched) is True
    assert os.environ[_HEAD_CAM_ENV] == "1"


def test_bh_head_cam_left_off_for_manipulation_only_palette(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A palette with no head-camera consumer pays for no extra render."""
    monkeypatch.delenv(_HEAD_CAM_ENV, raising=False)
    assert _apply_palette_head_cam(_matched("franka_panda")) is False
    assert _HEAD_CAM_ENV not in os.environ


def test_bh_head_cam_respects_operator_opt_out(monkeypatch: pytest.MonkeyPatch) -> None:
    """An explicit ``OPENRAL_ROBOCASA_HEAD_CAM=0`` still forces the render off."""
    monkeypatch.setenv(_HEAD_CAM_ENV, "0")
    assert _apply_palette_head_cam(_matched("panda_mobile")) is False
    assert os.environ[_HEAD_CAM_ENV] == "0"


def test_bh_head_cam_wired_into_the_shared_preflight(monkeypatch: pytest.MonkeyPatch) -> None:
    """``_preflight_palette_deps`` is the hook — both deploy entrypoints call it."""
    monkeypatch.delenv(_HEAD_CAM_ENV, raising=False)
    # Advisory drop-and-proceed path only: never shell `just sync` from a test.
    monkeypatch.setenv("OPENRAL_AUTO_INSTALL_DEPS", "0")
    monkeypatch.setattr(sys.stdin, "isatty", lambda: False)
    monkeypatch.setattr(sys.stdout, "isatty", lambda: False)

    _preflight_palette_deps(
        repo_root=_REPO_ROOT,
        robot_yaml=_REPO_ROOT / "robots" / "panda_mobile" / "robot.yaml",
    )
    assert os.environ.get(_HEAD_CAM_ENV) == "1"


def _openarm_scene_with_octomap(tmp_path: Path, extra: str) -> Path:
    """The committed OpenArm tabletop scene with its ``runtime`` octomap block edited.

    Anchors on the indented runtime keys, which appear once each; the same
    words also occur in the scene's comment header and must stay untouched.

    Both the enable flag and any pinned ``octomap_cloud_topic`` are rewritten
    from whatever the committed scene currently says, rather than replacing one
    known literal. These tests assert what ``resolve_launch_invocation`` does
    with a *given* octomap posture, so they must set that posture outright: when
    the fixture anchored on ``enable_octomap: false`` and the scene was later
    turned on with a pinned cloud topic, the replace silently no-ops and the
    "unpinned" case inherited the scene's pin — failing a test about the
    resolver for a reason that had nothing to do with the resolver.
    """
    text = (_REPO_ROOT / "scenes" / "deploy" / "openarm_tabletop.yaml").read_text(encoding="utf-8")
    text = re.sub(r"\n  octomap_cloud_topic:[^\n]*\n", "\n", text)
    text = re.sub(
        r"\n  enable_octomap: (?:true|false)\n", f"\n  enable_octomap: true\n{extra}", text
    )
    scene = tmp_path / "openarm_octomap.yaml"
    scene.write_text(text, encoding="utf-8")
    return scene


def test_scene_pinned_octomap_cloud_topic_is_forwarded(tmp_path: Path) -> None:
    """A workcell can point octomap_server at the topic its depth driver publishes.

    Unpinned, the launch derives ``/openral/cameras/head_zed/points`` from the
    manifest's depth sensor, back-projected by the **sim** sensor bridge —
    nothing publishes it under ``hal_mode:=real``. So without this field a real
    deploy runs octomap_server against silence and the map,
    ``/openral/world_voxels`` and the dashboard pointcloud card all stay empty
    while every node reports healthy. The ZED topic below is
    ``mTopicRoot + "point_cloud/cloud_registered"`` from zed_camera_component.
    """
    topic = "/zed/zed_node/point_cloud/cloud_registered"
    scene = _openarm_scene_with_octomap(tmp_path, f"  octomap_cloud_topic: {topic}\n")
    invocation = resolve_launch_invocation(
        config=scene,
        robot_override=None,
        dashboard_port=4318,
        reset_to_pose_service=None,
        hal_param_overrides=None,
    )
    assert invocation.enable_octomap is True
    assert invocation.octomap_cloud_topic == topic
    assert f"octomap_cloud_topic:={topic}" in " ".join(invocation.argv_template)


def test_an_unpinned_octomap_cloud_topic_leaves_the_launch_default(tmp_path: Path) -> None:
    """Unset must forward nothing — ``ros2 launch`` rejects an empty ``name:=``."""
    scene = _openarm_scene_with_octomap(tmp_path, "")
    invocation = resolve_launch_invocation(
        config=scene,
        robot_override=None,
        dashboard_port=4318,
        reset_to_pose_service=None,
        hal_param_overrides=None,
    )
    assert invocation.enable_octomap is True
    assert invocation.octomap_cloud_topic is None
    assert "octomap_cloud_topic:=" not in " ".join(invocation.argv_template)


def test_zed_twin_scene_pins_host_wall_clock() -> None:
    """A bare MuJoCo twin fed by a real ZED must run on wall-clock.

    Found on Thor 2026-09-24: under the auto-selected simulated clock,
    ``octomap_server`` sat near t=0 and dropped every wall-stamped ZED cloud as
    "from the future" — 53 s of graph, zero clouds inserted, no world voxels.
    """
    invocation = resolve_launch_invocation(
        config=_REPO_ROOT / "scenes" / "deploy" / "openarm_zed_octomap.yaml",
        robot_override=None,
        dashboard_port=4318,
        reset_to_pose_service=None,
        hal_param_overrides={"viewer_enabled": False},
    )
    assert invocation.hal.bare_twin_sim is True
    assert invocation.clock_origin == "host_wall"
    assert "clock_origin:=host_wall" in " ".join(invocation.argv_template)


def test_pinned_clock_origin_wins_and_simulation_needs_a_clock() -> None:
    twin = _SO101_CONFIG  # bare MuJoCo twin: exposes a sim clock
    assert _resolve_clock_origin(hal_mode="sim", config=twin) == "simulation"
    assert _resolve_clock_origin(hal_mode="sim", config=twin, pinned="host_wall") == "host_wall"
    assert _resolve_clock_origin(hal_mode="sim", config=twin, pinned="simulation") == "simulation"
    assert _resolve_clock_origin(hal_mode="real", config=twin) == "host_wall"
    with pytest.raises(ROSConfigError, match="real deploy"):
        _resolve_clock_origin(hal_mode="real", config=twin, pinned="simulation")


def test_a_simulation_pin_is_refused_on_a_clockless_sim_backend(tmp_path: Path) -> None:
    """``pusht`` is registered without ``sim_clock``: nothing there would publish ``/clock``."""
    pytest.importorskip("openral_sim")
    from openral_sim import SCENES

    assert SCENES.meta("pusht").get("sim_clock") is not True
    # A scene-attached deploy scene (no `composition`), re-pointed at the clockless backend.
    text = (_REPO_ROOT / "scenes" / "deploy" / "behavior_r1pro.yaml").read_text(encoding="utf-8")
    assert '\n  id: "behavior"\n' in text and "\ncomposition:" not in text
    scene = tmp_path / "pusht_attached.yaml"
    scene.write_text(text.replace('\n  id: "behavior"\n', "\n  id: pusht\n"), encoding="utf-8")
    assert _resolve_clock_origin(hal_mode="sim", config=scene) == "host_wall"
    with pytest.raises(ROSConfigError, match="sim backend without a clock"):
        _resolve_clock_origin(hal_mode="sim", config=scene, pinned="simulation")


def test_implicit_visual_slam_without_named_cameras_is_downgraded() -> None:
    """panda_mobile_vslam has vision SLAM and no lidar; with no scene naming a rig, the
    manifest-derived SLAM default is switched off before launch (Nav2 follows it)."""
    invocation = resolve_launch_invocation(
        config=None,
        robot_override="panda_mobile_vslam",
        dashboard_port=4318,
        reset_to_pose_service=None,
        hal_param_overrides={"viewer_enabled": False},
    )
    assert invocation.enable_slam is False
    assert invocation.enable_nav2 is False


def test_explicit_visual_slam_without_named_cameras_is_refused() -> None:
    """An explicit request fails loud before launch instead of a SLAM node dying later."""
    with pytest.raises(ROSConfigError, match="names no cameras"):
        resolve_launch_invocation(
            config=None,
            robot_override="panda_mobile_vslam",
            dashboard_port=4318,
            reset_to_pose_service=None,
            hal_param_overrides={"viewer_enabled": False},
            enable_slam=True,
        )


def test_default_detector_is_downgraded_when_no_camera_publishes_on_a_real_deploy(
    tmp_path: Path,
) -> None:
    """The SO-100 manifest binds none of its cameras (a scene never binds a robot camera),
    so a real deploy has no RGB topic: the implicit detector is switched off rather than
    the launch refusing the whole graph."""
    scene = tmp_path / "so100_real.yaml"
    scene.write_text("scene:\n  id: so100_real\nrobot_id: so100_follower\n", encoding="utf-8")
    invocation = resolve_launch_invocation(
        config=scene,
        robot_override=None,
        dashboard_port=4318,
        reset_to_pose_service=None,
        hal_param_overrides=None,
        hal_mode="real",
    )
    assert invocation.enable_object_detector is False


def _vslam_scene(tmp_path: Path, runtime_edits: dict[str, str | None]) -> Path:
    """``robocasa_vslam.yaml`` with some ``runtime:`` keys rewritten or dropped (value None)."""
    text = (_REPO_ROOT / "scenes" / "deploy" / "robocasa_vslam.yaml").read_text(encoding="utf-8")
    for key, value in runtime_edits.items():
        pattern = rf"\n  {key}:[^\n]*"
        assert re.search(pattern, text), key
        text = re.sub(pattern, "" if value is None else f"\n  {key}: {value}", text)
    scene = tmp_path / "vslam.yaml"
    scene.write_text(text, encoding="utf-8")
    return scene


def test_a_mono_camera_is_not_enough_for_isaac_ros(tmp_path: Path) -> None:
    """Only pycuvslam reads slam_mono_camera; isaac_ros with no stereo pair is refused."""
    scene = _vslam_scene(
        tmp_path,
        {
            "slam_visual_impl": "isaac_ros",
            "slam_stereo_cameras": None,
            "enable_nav2": "false\n  slam_mono_camera: shoulder_left",
        },
    )
    with pytest.raises(ROSConfigError, match="only read by pycuvslam"):
        resolve_launch_invocation(
            config=scene,
            robot_override=None,
            dashboard_port=4318,
            reset_to_pose_service=None,
            hal_param_overrides={"viewer_enabled": False},
        )


def test_nav2_over_stereo_vslam_resolves_with_a_depth_sensor(tmp_path: Path) -> None:
    """nvblox maps from the robot's depth sensor; panda_mobile_vslam declares ``front_depth``,
    so an explicit Nav2 request over its stereo rig resolves. (No in-tree vision-SLAM robot
    lacks a depth sensor, so the refusal branch has no real manifest to exercise it.)"""
    scene = _vslam_scene(tmp_path, {"enable_nav2": "true"})
    ok = resolve_launch_invocation(
        config=scene,
        robot_override=None,
        dashboard_port=4318,
        reset_to_pose_service=None,
        hal_param_overrides={"viewer_enabled": False},
    )
    assert ok.enable_nav2 is True


def test_scene_preload_pair_is_forwarded_only_when_the_scene_sets_it(tmp_path: Path) -> None:
    """``DeployRuntime.preload_rskill_id`` / ``preload_prompt`` → ``preload_*:=`` launch args.

    A scene that pins a policy has the skill_runner load it right after
    activation, outside any goal's deadman first-chunk window; the OpenArm bench
    ships with the pair unset, so it and the tabletop scene forward nothing (ros2
    launch rejects an empty ``name:=``).
    """
    bench = _REPO_ROOT / "scenes" / "deploy" / "openarm_bench.yaml"
    pinned = tmp_path / "openarm_bench.yaml"
    pinned.write_text(
        bench.read_text().replace(
            "  # preload_rskill_id: <Hub id of the cell's OpenArm rSkill>\n"
            "  # preload_prompt: <its training instruction>\n",
            "  preload_rskill_id: OpenRAL/rskill-openarm-example\n"
            "  preload_prompt: put-the-box-on-the-shelf\n",
        )
    )
    assert pinned.read_text() != bench.read_text()
    invocation = resolve_launch_invocation(
        config=pinned,
        robot_override=None,
        dashboard_port=4318,
        reset_to_pose_service=None,
        hal_param_overrides=None,
        hal_mode="real",
    )
    assert invocation.preload_rskill_id == "OpenRAL/rskill-openarm-example"
    assert invocation.preload_prompt == "put-the-box-on-the-shelf"
    joined = " ".join(invocation.argv_template)
    assert "preload_rskill_id:=OpenRAL/rskill-openarm-example" in joined
    assert "preload_prompt:=put-the-box-on-the-shelf" in joined

    for config, mode in ((bench, "real"), (_OPENARM_CONFIG, "sim")):
        invocation = resolve_launch_invocation(
            config=config,
            robot_override=None,
            dashboard_port=4318,
            reset_to_pose_service=None,
            hal_param_overrides=None,
            hal_mode=mode,
        )
        assert invocation.preload_rskill_id == ""
        assert "preload_rskill_id:=" not in " ".join(invocation.argv_template)


def test_scene_preload_revision_is_forwarded_with_the_preload_id(tmp_path: Path) -> None:
    """``DeployRuntime.preload_rskill_revision`` → ``preload_rskill_revision:=`` (SO-101 bench).

    The policy is resident per (id, revision): a goal pinning a revision the
    preload did not use evicts the warm skill, so a scene must be able to pin it.
    """
    text = (_REPO_ROOT / "scenes" / "deploy" / "so101_bench.yaml").read_text(encoding="utf-8")
    text = text.replace(
        "\nruntime:\n",
        "\nruntime:\n  preload_rskill_id: rskill-smolvla-so101-eraser_place\n"
        "  preload_rskill_revision: v1.2.0\n",
        1,
    )
    scene = tmp_path / "so101_bench.yaml"
    scene.write_text(text, encoding="utf-8")
    invocation = resolve_launch_invocation(
        config=scene,
        robot_override=None,
        dashboard_port=4318,
        reset_to_pose_service=None,
        hal_param_overrides=None,
        hal_mode="real",
    )
    assert invocation.preload_rskill_revision == "v1.2.0"
    joined = " ".join(invocation.argv_template)
    assert "preload_rskill_id:=rskill-smolvla-so101-eraser_place" in joined
    assert "preload_rskill_revision:=v1.2.0" in joined
    assert "preload_prompt:=" not in joined


def test_deploy_vision_attachment_block_maps_to_hal_params_and_launch_args(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``runtime.vision_attachment`` reaches the HAL as ``vision_attachment_*`` params and
    the launch as the segmenter args; an explicit ``--hal`` override still wins."""
    import yaml

    monkeypatch.delenv("OPENRAL_ROBOT_UNIT", raising=False)
    scene_src = _REPO_ROOT / "scenes" / "deploy" / "openarm_real_world_voxels.yaml"
    data = yaml.safe_load(scene_src.read_text(encoding="utf-8"))
    data["runtime"]["vision_attachment"].update(enabled=True, device="cpu", evidence_timeout_s=0.75)
    scene = tmp_path / "vision_leg.yaml"
    scene.write_text(yaml.safe_dump(data), encoding="utf-8")

    invocation = resolve_launch_invocation(
        config=scene,
        robot_override="openarm",
        dashboard_port=4318,
        reset_to_pose_service=None,
        hal_param_overrides={"vision_attachment_deadline_s": 0.4},
        enable_dashboard=False,
    )

    hal = {k: v for k, v in invocation.hal_params.items() if k.startswith("vision_attachment_")}
    assert hal == {
        "vision_attachment_enabled": True,
        "vision_attachment_camera": "head_zed",
        "vision_attachment_depth_topic": "/zed/zed_node/depth/depth_registered",
        "vision_attachment_camera_info_topic": "/zed/zed_node/depth/camera_info",
        "vision_attachment_deadline_s": 0.4,  # --hal wins over the scene's 0.25
        "vision_attachment_evidence_timeout_s": 0.75,
        "vision_attachment_grasp_target_enabled": False,
        "vision_attachment_grasp_target_approach_m": 0.0,
        # The scene names its margin, 1.5 x its 20 mm octomap (HZ-0115-32; the default is 0).
        "vision_attachment_grasp_target_margin_m": 0.03,
        "vision_attachment_grasp_target_premeasure": False,
        "vision_attachment_place_target_enabled": False,
        "vision_attachment_release_timeout_s": 3.0,
        "vision_attachment_tf_frames": [
            "openarm_left_link7=openarm_left_ee_base_link",
            "openarm_right_link7=openarm_right_ee_base_link",
        ],
    }
    manifest = _REPO_ROOT / "rskills/rskill-sam2_1-any-grasped_object_mask/rskill.yaml"
    assert manifest.is_file()
    for arg in (
        "enable_vision_attachment:=true",
        "vision_attachment_camera:=head_zed",
        "vision_attachment_rgb_topic:=/zed/zed_node/rgb/color/rect/image",
        "vision_attachment_rgb_camera_info_topic:=/zed/zed_node/rgb/color/rect/camera_info",
        f"vision_attachment_segmenter_manifest:={manifest.resolve()}",
        "vision_attachment_segmenter_device:=cpu",
    ):
        assert arg in invocation.argv_template


def _openarm_cell_scene(
    tmp_path: Path, *, runtime: dict[str, object], leg: dict[str, object]
) -> Path:
    """The committed OpenArm cell scene with ``runtime`` / ``vision_attachment`` overrides."""
    import yaml

    scene_src = _REPO_ROOT / "scenes" / "deploy" / "openarm_real_world_voxels.yaml"
    data = yaml.safe_load(scene_src.read_text(encoding="utf-8"))
    data["runtime"].update(runtime)
    data["runtime"]["vision_attachment"].update(leg)
    scene = tmp_path / "cell.yaml"
    scene.write_text(yaml.safe_dump(data), encoding="utf-8")
    return scene


def _invoke_cell(scene: Path, hal_mode: str = "sim") -> LaunchInvocation:
    return resolve_launch_invocation(
        config=scene,
        robot_override="openarm",
        dashboard_port=4318,
        reset_to_pose_service=None,
        hal_param_overrides=None,
        enable_dashboard=False,
        hal_mode=hal_mode,
    )


def test_deploy_vision_attachment_producers_reach_the_hal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Both producer legs forward as HAL params; nothing about the cell rides along."""
    monkeypatch.delenv("OPENRAL_ROBOT_UNIT", raising=False)
    scene = _openarm_cell_scene(
        tmp_path,
        runtime={"grasp_allowance_enabled": True},
        leg={
            "enabled": True,
            "grasp_target_enabled": True,
            "place_target_enabled": True,
            "release_timeout_s": 4.5,
        },
    )
    hal = _invoke_cell(scene).hal_params
    assert hal["vision_attachment_release_timeout_s"] == 4.5  # the scene's calibration
    assert hal["vision_attachment_grasp_target_enabled"] is True
    assert hal["vision_attachment_place_target_enabled"] is True
    assert "vision_attachment_robot_unit" not in hal


def test_deploy_vision_attachment_segmenter_manifest_accepts_an_rskills_alias(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``segmenter_manifest: sam3-grasped-object-mask`` resolves like a locator alias."""
    monkeypatch.delenv("OPENRAL_ROBOT_UNIT", raising=False)
    scene = _openarm_cell_scene(
        tmp_path,
        runtime={},
        leg={"enabled": True, "segmenter_manifest": "sam3-grasped-object-mask"},
    )
    manifest = _REPO_ROOT / "rskills" / "sam3-grasped-object-mask" / "rskill.yaml"
    assert manifest.is_file()
    assert (
        f"vision_attachment_segmenter_manifest:={manifest.resolve()}"
        in _invoke_cell(scene).argv_template
    )


@pytest.mark.parametrize(
    "leg",
    [
        {"enabled": False, "grasp_target_enabled": True},
        {"enabled": True, "grasp_target_enabled": False},
    ],
)
def test_deploy_refuses_grasp_allowance_without_its_producer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, leg: dict[str, object]
) -> None:
    """On real the kernel would arm the exemption with nothing measuring the region; the
    twin keeps it (its MuJoCo evidence tracker is the producer)."""
    monkeypatch.delenv("OPENRAL_ROBOT_UNIT", raising=False)
    scene = _openarm_cell_scene(tmp_path, runtime={"grasp_allowance_enabled": True}, leg=leg)
    with pytest.raises(ROSConfigError, match="grasp_target_enabled"):
        _invoke_cell(scene, hal_mode="real")
    assert "grasp_allowance_enabled:=true" in _invoke_cell(scene).argv_template


@pytest.mark.parametrize(
    "override",
    [
        {"vision_attachment_grasp_target_enabled": False},
        {"vision_attachment_enabled": False},
    ],
)
def test_deploy_run_refuses_a_hal_override_that_turns_the_producer_off(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, override: dict[str, object]
) -> None:
    """The scene enables the target leg, but ``--hal`` turns it off on the HAL: the refusal
    judges the effective HAL params, so the override cannot arm an unmeasured exemption."""
    monkeypatch.delenv("OPENRAL_ROBOT_UNIT", raising=False)
    scene = _openarm_cell_scene(
        tmp_path,
        runtime={"grasp_allowance_enabled": True},
        leg={"enabled": True, "grasp_target_enabled": True},
    )

    def invoke(overrides: dict[str, object] | None) -> LaunchInvocation:
        return resolve_launch_invocation(
            config=scene,
            robot_override="openarm",
            dashboard_port=4318,
            reset_to_pose_service=None,
            hal_param_overrides=overrides,
            enable_dashboard=False,
            hal_mode="real",
        )

    with pytest.raises(ROSConfigError, match="--hal"):
        invoke(override)
    hal = invoke(None).hal_params
    assert hal["vision_attachment_grasp_target_enabled"] is True


def test_deploy_vision_attachment_off_forwards_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    """The committed scene keeps the leg off: no HAL param, no launch arg."""
    monkeypatch.delenv("OPENRAL_ROBOT_UNIT", raising=False)
    invocation = resolve_launch_invocation(
        config=_REPO_ROOT / "scenes" / "deploy" / "openarm_real_world_voxels.yaml",
        robot_override="openarm",
        dashboard_port=4318,
        reset_to_pose_service=None,
        hal_param_overrides=None,
        enable_dashboard=False,
    )
    assert not any(k.startswith("vision_attachment_") for k in invocation.hal_params)
    assert not any("vision_attachment" in a for a in invocation.argv_template)


@pytest.mark.parametrize(
    ("scene", "expected", "sign_only"),
    [
        # robosuite environments: -1 opens, +1 closes, and the jaw follows only the sign.
        ("libero_pnp", "normalized_close_symmetric", True),
        ("robocasa_pnp", "normalized_close_symmetric", True),
        ("behavior_r1pro", "normalized_open_symmetric", False),
        # A bare twin: the robot's own end effector encoding applies.
        ("so101_box", "", False),
    ],
)
def test_scene_gripper_convention_comes_from_the_scene_registry(
    scene: str, expected: str, sign_only: bool
) -> None:
    """The registration the launch hands the safety kernel, the runner and (#864, CodeRabbit
    4945968629) the object tracker, which converts a jaw command as the HAL does."""
    from openral_cli.deploy_sim import _scene_gripper_registration

    repo = Path(__file__).resolve().parents[2]
    config = repo / "scenes" / "deploy" / f"{scene}.yaml"
    assert _scene_gripper_registration(config) == (expected, sign_only)
    assert _scene_gripper_registration(None) == ("", False)


def _tracking(scene: str, mode: str) -> Any:
    from openral_core import DeployScene

    deploy = DeployScene.from_yaml(
        str(Path(__file__).resolve().parents[2] / "scenes/deploy" / scene)
    )
    assert deploy.runtime is not None
    runtime = deploy.runtime.model_copy(update={"object_tracking": mode, "grounding_wait_s": 3.0})
    return deploy.model_copy(update={"runtime": runtime})


def test_object_queries_follow_the_graded_task_only_with_tracking_on() -> None:
    """Issue #418: PickOrange's three oranges are one count-all class into the plate, the
    DROID banana one into the bowl; tracking off or an ungraded prompt forwards nothing."""
    import json

    from openral_cli.deploy_sim import _object_queries_json

    orange = _tracking("isaac_leisaac_pick_orange.yaml", "on")
    assert json.loads(_object_queries_json(orange, "Grab orange and place into plate")) == [
        # obj:orange_1's derived search box is sim ground truth (`sim:`): never a seed.
        {"label": "orange", "count": "all", "role": "target", "min_instances": 1, "synonyms": []},
        {
            "label": "plate",
            "count": "one",
            "role": "destination",
            "min_instances": 1,
            "synonyms": [],
        },
    ]
    banana = _tracking("isaac_arena_droid_banana_in_bowl.yaml", "tracking")
    labels = [
        (q["label"], q["count"])
        for q in json.loads(
            _object_queries_json(banana, "pick up the banana and place it in the bowl")
        )
    ]
    assert labels == [("banana", "one"), ("bowl", "one")]
    off = _tracking("isaac_leisaac_pick_orange.yaml", "off")
    assert _object_queries_json(off, "Grab orange and place into plate") == ""
    assert _object_queries_json(orange, "dance") == ""


def test_external_usd_catalog_and_surface_config_reach_shared_launch_args(
    tmp_path: Path,
) -> None:
    """Both deploy modes use the resolver that loads and forwards the same plain records."""
    import json

    import yaml

    pytest.importorskip("pxr.Usd", reason="install optional scene-usd group")
    catalog_file = tmp_path / "catalog.usda"
    shutil.copyfile(
        _REPO_ROOT / "docs/tutorials/deploy/usd-object-catalog-example.usda", catalog_file
    )
    scene_data = yaml.safe_load(_SO101_CONFIG.read_text(encoding="utf-8"))
    scene_data["object_catalog"] = {
        "usd": "catalog.usda",
        "prim_path": "/Cell/Catalog",
        "expected_revision": "tutorial-v1",
    }
    scene_data["runtime"] = {
        "object_tracking": "tracking",
        "grounding_wait_s": 3.0,
        "object_surface_model": {
            "voxel_m": 0.01,
            "max_points": 2048,
            "max_voxels": 4096,
            "max_iterations": 30,
            "max_correspondence_m": 0.05,
            "max_rmse_m": 0.02,
            "min_overlap": 0.1,
        },
    }
    scene_path = tmp_path / "scene.yaml"
    scene_path.write_text(yaml.safe_dump(scene_data), encoding="utf-8")

    invocation = resolve_launch_invocation(
        config=scene_path,
        robot_override=None,
        dashboard_port=4318,
        reset_to_pose_service=None,
        hal_param_overrides=None,
        hal_mode="sim",
    )
    params = {
        arg.split(":=", maxsplit=1)[0]: arg.split(":=", maxsplit=1)[1]
        for arg in invocation.argv_template
        if ":=" in arg
    }
    catalog = json.loads(params["declared_object_catalog_json"])
    surface = json.loads(params["object_surface_model_json"])
    assert catalog["source_revision"] == "tutorial-v1"
    assert catalog["objects"][0]["name"] == "orange"
    assert surface["max_points"] == 2048


def test_deploy_refuses_external_catalog_when_object_tracking_is_off(
    tmp_path: Path,
) -> None:
    """The shared sim/run resolver must not silently discard declared records."""
    import yaml

    scene_data = yaml.safe_load(_SO101_CONFIG.read_text(encoding="utf-8"))
    scene_data["object_catalog"] = {
        "usd": "not-opened.usda",
        "expected_revision": "r1",
    }
    scene_data["runtime"] = {"object_tracking": "off"}
    scene_path = tmp_path / "tracking-off.yaml"
    scene_path.write_text(yaml.safe_dump(scene_data), encoding="utf-8")

    with pytest.raises(ROSConfigError, match=r"object_catalog requires.*object_tracking"):
        resolve_launch_invocation(
            config=scene_path,
            robot_override=None,
            dashboard_port=4318,
            reset_to_pose_service=None,
            hal_param_overrides=None,
            hal_mode="sim",
        )


def test_the_declared_target_seeds_the_query_its_placement_label_names() -> None:
    """A placement ``label`` renames the class; the scene's search box follows it."""
    import json

    from openral_cli.deploy_sim import _object_queries_json

    orange = _tracking("isaac_leisaac_pick_orange.yaml", "tracking")
    options = dict(orange.scene.backend_options)
    success = dict(options["placement_success"])
    task = "Grab orange and place into plate"
    success["tasks"] = {
        task: [
            {**p, "label": "fruit"} if p["object"] == "orange_1" else p
            for p in success["tasks"][task]
        ]
    }
    options["placement_success"] = success
    # A user-declared box (non-sim evidence): the scene's own is sim ground truth, never a seed.
    decl = orange.grasp_declaration
    assert decl is not None and decl.search_box is not None
    box = decl.search_box.model_copy(update={"evidence_ref": "operator:orange_tray"})
    relabelled = orange.model_copy(
        update={
            "scene": orange.scene.model_copy(update={"backend_options": options}),
            "grasp_declaration": decl.model_copy(update={"search_box": box}),
        }
    )
    seeded = {q["label"]: "seed" in q for q in json.loads(_object_queries_json(relabelled, task))}
    assert seeded == {"fruit": True, "orange": False, "plate": False}


_PI05_PRELOAD = _REPO_ROOT / "rskills" / "pi05-metal-pick-place"


def test_preflight_preload_rskill_is_silent_without_a_preload() -> None:
    """An empty ``preload_rskill_id`` (the scene default) is not a refusal."""
    _preflight_preload_rskill("")


def test_preflight_preload_rskill_warns_on_an_unloadable_manifest(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A preload that does not resolve warns and launches: the runner reports the same
    failure and stays up, so a Hub blip must not take the whole deploy down."""
    (tmp_path / "rskill.yaml").write_text("name: [not, a, manifest\n", encoding="utf-8")
    _preflight_preload_rskill(str(tmp_path))
    out = " ".join(capsys.readouterr().out.split())
    assert "does not resolve" in out and "launching anyway" in out, out


def test_preflight_preload_rskill_refuses_a_license_the_runner_refuses(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import typer

    monkeypatch.delenv("OPENRAL_ALLOW_NONCOMMERCIAL", raising=False)
    monkeypatch.setenv("OPENRAL_COMMERCIAL_DEPLOYMENT", "1")
    with pytest.raises(typer.Exit):
        _preflight_preload_rskill(str(_REPO_ROOT / "rskills" / "rldx1-ft-libero-nf4"))
    assert "Commercial deployment is blocked" in " ".join(capsys.readouterr().out.split())


def test_preflight_preload_rskill_passes_when_the_policy_imports() -> None:
    """Real in-tree pi05 manifest + the default `vla` group installed → launch proceeds."""
    from openral_sim.policy_deps import can_import_policy_family

    if not (_PI05_PRELOAD / "rskill.yaml").is_file():
        pytest.skip(f"missing fixture: {_PI05_PRELOAD}")
    ok, reason = can_import_policy_family("pi05")
    if not ok:
        pytest.skip(f"pi05 extras absent in this venv ({reason}); run `just sync`")
    _preflight_preload_rskill(str(_PI05_PRELOAD))


def test_preflight_preload_rskill_refuses_with_the_install_command(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Missing policy packages → exit 1 naming `just sync --all-packages --group vla`.

    Regression for Thor 2026-11-14: a bare-synced venv lacked ``accelerate``, the
    graph came up (the OpenArm stepped both arms to zero) and only then did the
    preload fail. The real probe runs: ``sys.modules[name] = None`` is how the
    import system spells "absent", so ``find_spec`` reports the miss.
    """
    import sys as _sys

    import typer

    if not (_PI05_PRELOAD / "rskill.yaml").is_file():
        pytest.skip(f"missing fixture: {_PI05_PRELOAD}")
    monkeypatch.setitem(_sys.modules, "accelerate", None)
    with pytest.raises(typer.Exit) as ei:
        _preflight_preload_rskill(str(_PI05_PRELOAD))
    assert ei.value.exit_code == 1
    out = " ".join(capsys.readouterr().out.split())
    assert "refusing to launch" in out and "accelerate" in out, out
    assert "just sync --all-packages --group vla" in out, out


_BOGUS_REVISION = "0" * 40
# An OpenRAL Pro skill published public: no in-tree manifest, so it must come from the Hub.
_HUB_ONLY_RSKILL = "OpenRAL/rskill-openwam_alpha-franka_panda-libero-bf16"
_HUB_ONLY_REVISION = "ded8cc24b5d77a929126966d44b2e90ed97ed83c"


def test_preflight_preload_rskill_resolves_an_in_tree_name_before_the_hub(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """An in-tree manifest is found by its ``name`` (not its directory) even with a
    pinned revision, exactly as the runner's resolver does — so no Hub lookup runs.

    The id names ``rskills/pi05-metal-pick-place``; with a revision that exists on no
    repo, a Hub fetch would fail and print the "does not resolve" warning.
    """
    if not (_PI05_PRELOAD / "rskill.yaml").is_file():
        pytest.skip(f"missing fixture: {_PI05_PRELOAD}")
    _preflight_preload_rskill("OpenRAL/rskill-pi05-makermods_metal-pick_place", _BOGUS_REVISION)
    assert "does not resolve" not in capsys.readouterr().out


def test_preflight_preload_rskill_reads_a_hub_id_at_its_pinned_revision(
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A Hub-only id is read at the scene's pinned revision: the real revision
    resolves, and one that does not exist warns — the default branch would have
    resolved, so the warning proves the pin reached the fetch."""
    import openral_sim.policy_deps as _policy_deps

    huggingface_hub = pytest.importorskip("huggingface_hub")
    try:
        info = huggingface_hub.HfApi(token=False).model_info(
            _HUB_ONLY_RSKILL, revision=_HUB_ONLY_REVISION
        )
    except Exception as exc:  # any Hub / network failure means skip
        pytest.skip(f"Hub unreachable: {exc}")
    if info.private or info.gated:
        pytest.skip(f"{_HUB_ONLY_RSKILL} is no longer public and ungated")
    # This test is about the revision pin, not whether the policy imports here.
    monkeypatch.setattr(_policy_deps, "can_import_policy_manifest", lambda _m: (True, None))

    _preflight_preload_rskill(_HUB_ONLY_RSKILL, _HUB_ONLY_REVISION)
    assert "does not resolve" not in capsys.readouterr().out

    _preflight_preload_rskill(_HUB_ONLY_RSKILL, _BOGUS_REVISION)
    assert "does not resolve" in " ".join(capsys.readouterr().out.split())


def test_preflight_preload_rskill_reads_the_pinned_snapshot_offline(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The pin path without the Hub: a Hub-only id pinned to a commit sha resolves from
    that sha's snapshot in the rSkill cache (``hf_hub_download`` returns a cached
    commit-sha file without a request), and the snapshot's policy is probed."""
    import openral_rskill.loader as _loader

    if not (_PI05_PRELOAD / "rskill.yaml").is_file():
        pytest.skip(f"missing fixture: {_PI05_PRELOAD}")
    repo_id = "OpenRAL/rskill-offline-pin-fixture"  # in no search path → the Hub branch
    sha = "1" * 40
    snapshot = tmp_path / "models--OpenRAL--rskill-offline-pin-fixture" / "snapshots" / sha
    snapshot.mkdir(parents=True)
    (snapshot / "rskill.yaml").write_text(
        (_PI05_PRELOAD / "rskill.yaml").read_text(encoding="utf-8"), encoding="utf-8"
    )
    monkeypatch.setattr(_loader, "_CACHE_HOME", tmp_path)

    _preflight_preload_rskill(repo_id, sha)
    assert "does not resolve" not in capsys.readouterr().out
