"""One SAM 3 per robot: the deploy launch folds the SAM 3 jobs into the locator's process.

Two robots on one 32 GB RTX 5090 each ran a SAM 3 locator, a SAM 3 continuous detector and
a SAM 2.1 segmenter beside a pi0.5 policy, three CUDA contexts per robot, and OOMed. With
the continuous detector, the tracker's locator and the vision-attachment segmenter all SAM 3
on the same weights, ``deploy_e2e`` launches no ``openral_ros_image_detector``: locator 0
runs the continuous leg (``continuous_leg=on``) and hosts the segmenter in the same process
(``sam3_perception_node.py``), and the reasoner never evicts that shared model.

Real ``LaunchContext`` + real ``compose_runtime_graph`` + the real in-tree SAM 3 manifests,
same harness as ``test_deploy_e2e_tracking_autostart.py`` (CLAUDE.md §1.11).
"""

from __future__ import annotations

import doctest
import importlib.util
import os
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("launch")
pytest.importorskip("launch_ros")
pytest.importorskip("openral_core")
pytest.importorskip("mujoco")

pytestmark = pytest.mark.skipif(
    not os.environ.get("ROS_DISTRO"),
    reason="ROS_DISTRO not set — these tests require a sourced ROS 2 installation.",
)

_REPO_ROOT = Path(__file__).resolve().parents[3]
_LAUNCH_FILE = _REPO_ROOT / "packages" / "openral_rskill_ros" / "launch" / "deploy_e2e.launch.py"
_RSKILLS = _REPO_ROOT / "rskills"
_LOCATOR_NODE = "openral_ros_image_detector_sam3_any_locator_bf16"


def _module() -> Any:
    spec = importlib.util.spec_from_file_location("deploy_e2e_sam3_sharing", _LAUNCH_FILE)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _compose(
    segmenter: str, *, detector: str = "sam3-continuous", locator: str = "sam3-locator"
) -> list[Any]:
    """An OpenArm Isaac deploy with a detector, a locator, tracking and the segmenter."""
    from launch import LaunchContext
    from launch.actions import DeclareLaunchArgument

    module = _module()
    ctx = LaunchContext()
    cfg = ctx.launch_configurations
    cfg["robot_yaml"] = str(_REPO_ROOT / "robots" / "openarm" / "robot.yaml")
    cfg["hal_package"] = "openral_hal_node"
    cfg["hal_executable"] = "lifecycle_node.py"
    cfg["hal_node_name"] = "openral_hal_test"
    cfg["hal_params_file"] = "/tmp/openral-test-hal-params.yaml"
    for entity in module.generate_launch_description().entities:
        if isinstance(entity, DeclareLaunchArgument):
            entity.execute(ctx)
    cfg["hal_mode"] = "sim"
    cfg["enable_dashboard"] = "false"
    cfg["enable_octomap"] = "true"
    cfg["enable_reasoner"] = "true"
    cfg["enable_object_detector"] = "true"
    cfg["object_detector_manifest"] = str(_RSKILLS / detector / "rskill.yaml")
    cfg["object_detector_locators"] = str(_RSKILLS / locator / "rskill.yaml")
    cfg["enable_vision_attachment"] = "true"
    cfg["vision_attachment_segmenter_manifest"] = str(_RSKILLS / segmenter / "rskill.yaml")
    cfg["object_tracking"] = "tracking"
    cfg["deploy_config"] = str(_REPO_ROOT / "scenes" / "deploy" / "isaac_openarm_warehouse.yaml")
    cfg["grounding_wait_s"] = "8.0"
    return list(module.compose_runtime_graph(ctx))


def _text(value: Any) -> str:
    return (
        "".join(getattr(s, "text", "") for s in value)
        if isinstance(value, list | tuple)
        else str(value)
    )


def _nodes(entities: list[Any]) -> dict[str, list[Any]]:
    """Composed ``Node`` actions by executable name."""
    from launch_ros.actions import Node

    found: dict[str, list[Any]] = {}
    for entity in entities:
        if isinstance(entity, Node):
            found.setdefault(_text(entity._Node__node_executable), []).append(entity)
    return found


def _node_names(entities: list[Any]) -> list[str]:
    from launch_ros.actions import Node

    return [
        _text(e._Node__node_name) for e in entities if isinstance(e, Node) and e._Node__node_name
    ]


def _reasoner_param(entities: list[Any], name: str) -> Any:
    from launch_ros.actions import LifecycleNode

    for entity in entities:
        if isinstance(entity, LifecycleNode) and entity._Node__node_name == "openral_reasoner":
            (params,) = entity._Node__parameters
            for key, value in params.items():
                if _text(key) == name:
                    return value
            return None
    pytest.fail("no openral_reasoner in the composed graph")


def _peers(entities: list[Any], name: str) -> list[str]:
    import yaml

    value = _reasoner_param(entities, name)
    # launch_ros stores each list item as yaml-encoded substitutions.
    return [] if value is None else [str(yaml.safe_load(_text(v))) for v in value]


def test_sharing_decision_doctest() -> None:
    module = _module()
    finder = doctest.DocTestFinder()
    runner = doctest.DocTestRunner()
    for test in finder.find(module._sam3_sharing, "_sam3_sharing", globs=vars(module)):
        runner.run(test)
    assert runner.failures == 0 and runner.tries >= 4


def test_all_sam3_runs_in_the_locator_process() -> None:
    import yaml

    entities = _compose("sam3-grasped-object-mask")
    names = _node_names(entities)
    assert "openral_ros_image_detector" not in names
    assert _LOCATOR_NODE not in names and "openral_segmenter" not in names  # not standalone

    (proc,) = _nodes(entities)["sam3_perception_node.py"]
    args = [_text(a) for a in proc._Node__arguments]
    assert args == ["--detector-node", _LOCATOR_NODE, "--segmenter-node", "openral_segmenter"]
    (params_file,) = proc._Node__parameters
    path = Path(_text(params_file.param_file))
    sections = yaml.safe_load(path.read_text(encoding="utf-8"))
    locator = sections[f"/**/{_LOCATOR_NODE}"]["ros__parameters"]
    segmenter = sections["/**/openral_segmenter"]["ros__parameters"]
    assert locator["continuous_leg"] == "on"
    assert locator["pause_continuous_on_action_status"] == "/openral/execute_rskill/_action/status"
    assert locator["query"] == "box"  # sam3-continuous's vocabulary
    assert locator["manifest_path"].endswith("sam3-locator/rskill.yaml")
    assert segmenter["manifest_path"].endswith("sam3-grasped-object-mask/rskill.yaml")

    # The reasoner never evicts the shared model.
    for key in ("vram_lifecycle_peers", "lifecycle_peer_node_ids"):
        assert "openral_ros_image_detector" not in _peers(entities, key)
    assert _LOCATOR_NODE not in _peers(entities, "vram_lifecycle_peers")
    assert _LOCATOR_NODE in _peers(entities, "lifecycle_peer_node_ids")  # still LLM-toggleable


def test_a_sam2_segmenter_keeps_its_own_process() -> None:
    entities = _compose("rskill-sam2_1-any-grasped_object_mask-bf16")
    names = _node_names(entities)
    assert "openral_ros_image_detector" not in names  # the detector still folds in
    assert _LOCATOR_NODE in names and "openral_segmenter" in names
    assert "sam3_perception_node.py" not in _nodes(entities)


def test_a_graph_without_a_sam3_locator_composes_as_before() -> None:
    """OmDet detector + locator, SAM 2.1 segmenter: three processes, nothing folded."""
    from launch_ros.actions import LifecycleNode

    entities = _compose(
        "rskill-sam2_1-any-grasped_object_mask-bf16",
        detector="omdet-turbo-indoor",
        locator="omdet-turbo-locator",
    )
    names = _node_names(entities)
    assert "openral_ros_image_detector" in names and "openral_segmenter" in names
    assert "sam3_perception_node.py" not in _nodes(entities)
    assert "openral_ros_image_detector" in _peers(entities, "vram_lifecycle_peers")
    (locator,) = [
        e
        for e in entities
        if isinstance(e, LifecycleNode)
        and _text(e._Node__node_name).startswith("openral_ros_image_detector_")
    ]
    (params,) = locator._Node__parameters
    keys = {_text(k) for k in params}
    assert not keys & {"continuous_leg", "pause_continuous_on_action_status"}
