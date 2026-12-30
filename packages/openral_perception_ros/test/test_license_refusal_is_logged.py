"""A perception node that may not, or cannot, load its weights says so and stays inactive.

rclpy turns an error raised in a lifecycle callback into an unlogged ``ERROR``: the
operator saw a node die with no reason.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

pytest.importorskip("rclpy")
pytest.importorskip("openral_msgs")
pytest.importorskip("openral_perception_ros")

pytestmark = pytest.mark.skipif(
    not os.environ.get("ROS_DISTRO"),
    reason="ROS_DISTRO not set — these tests require a sourced ROS 2 installation.",
)

_REPO_ROOT = Path(__file__).resolve().parents[3]


@pytest.mark.parametrize(
    ("module", "skill"),
    [
        ("ros_image_detector_node", "locateanything-3b-nf4"),
        ("segmenter_node", "sam3-grasped-object-mask"),
    ],
)
def test_a_refused_license_is_logged_and_the_node_stays_inactive(
    module: str,
    skill: str,
    monkeypatch: pytest.MonkeyPatch,
    capfd: pytest.CaptureFixture[str],
) -> None:
    import importlib

    import rclpy
    from rclpy.lifecycle import TransitionCallbackReturn
    from rclpy.parameter import Parameter

    monkeypatch.setenv("OPENRAL_COMMERCIAL_DEPLOYMENT", "1")
    monkeypatch.delenv("OPENRAL_ALLOW_NONCOMMERCIAL", raising=False)
    node_module = importlib.import_module(f"openral_perception_ros.{module}")
    make = getattr(node_module, "make_detector_node", None) or node_module.make_segmenter_node
    rclpy.init()
    node = make("test_license_refusal")
    try:
        params = {
            "manifest_path": str(_REPO_ROOT / "rskills" / skill / "rskill.yaml"),
            "robot_yaml": str(_REPO_ROOT / "robots" / "so101_follower" / "robot.yaml"),
            "image_topic": "/test_license/top/image",
            "primary_camera": "wrist",
            "sensor_id": "wrist",
        }
        node.set_parameters(
            [Parameter(k, value=v) for k, v in params.items() if node.has_parameter(k)]
        )
        assert node.trigger_configure() == TransitionCallbackReturn.SUCCESS
        assert node.trigger_activate() == TransitionCallbackReturn.FAILURE
        captured = capfd.readouterr()
        assert "Commercial deployment is blocked" in captured.out + captured.err
    finally:
        node.destroy_node()
        rclpy.shutdown()


def test_a_detector_with_refused_weights_does_not_become_active(
    tmp_path: Path, capfd: pytest.CaptureFixture[str]
) -> None:
    """It was active and failed at every tick, asking the Hub each time."""
    import numpy as np
    import rclpy
    import yaml
    from openral_perception_ros.ros_image_detector_node import make_detector_node
    from openral_rskill.quantization_gate import pro_quantization_installed
    from rclpy.lifecycle import TransitionCallbackReturn
    from rclpy.parameter import Parameter
    from safetensors.numpy import save_file

    if pro_quantization_installed():
        pytest.skip("OpenRAL Pro loads int8 weights")
    weights = tmp_path / "weights"
    weights.mkdir()
    manifest = yaml.safe_load(
        (_REPO_ROOT / "rskills" / "omdet-turbo-indoor" / "rskill.yaml").read_text()
    )
    manifest["weights_uri"] = f"local://{weights}"
    path = tmp_path / "rskill.yaml"
    path.write_text(yaml.safe_dump(manifest))
    rclpy.init()
    node = make_detector_node("test_weights_refusal")
    try:
        node.set_parameters(
            [
                Parameter("manifest_path", value=str(path)),
                Parameter("image_topic", value="/test_weights/top/image"),
                Parameter("sensor_id", value="top"),
            ]
        )
        assert node.trigger_configure() == TransitionCallbackReturn.SUCCESS
        save_file({"q.weight": np.ones((8, 8), np.int8)}, weights / "model.safetensors")
        # Twice: a retried activation checks again.
        for _ in range(2):
            assert node.trigger_activate() == TransitionCallbackReturn.FAILURE
            assert node._detector is None
        captured = capfd.readouterr()
        assert "q.weight" in captured.out + captured.err

        save_file({"q.weight": np.ones((8, 8), np.float16)}, weights / "model.safetensors")
        assert node.trigger_activate() == TransitionCallbackReturn.SUCCESS
        assert node._detector is not None
    finally:
        node.destroy_node()
        rclpy.shutdown()


def test_a_segmenter_with_an_incomplete_model_never_becomes_active(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str]
) -> None:
    """Issue #886: a checkpoint that leaves the mask decoder random loads without an error."""
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    import rclpy
    from openral_core import RSkillManifest
    from openral_perception_ros.segmenter_node import make_segmenter_node
    from openral_runner.backends.gstreamer import sam3_shared
    from rclpy.lifecycle import TransitionCallbackReturn
    from rclpy.parameter import Parameter

    from tests.unit.fakes.fake_hub import fake_hub, use_hub
    from tests.unit.fakes.tiny_sam3 import tiny_sam3_files

    manifest = _REPO_ROOT / "rskills" / "sam3-grasped-object-mask" / "rskill.yaml"
    commit = str(RSkillManifest.from_yaml(str(manifest)).weights_uri).partition("@")[2]
    monkeypatch.setattr(sam3_shared, "_REFUSED", {})
    with fake_hub("facebook/sam3", commit, tiny_sam3_files(drop="mask_decoder.")) as hub:
        use_hub(hub.url, tmp_path / "hub", monkeypatch)
        rclpy.init()
        node = make_segmenter_node("test_incomplete_model")
        try:
            node.set_parameters(
                [
                    Parameter("manifest_path", value=str(manifest)),
                    Parameter(
                        "robot_yaml",
                        value=str(_REPO_ROOT / "robots" / "so101_follower" / "robot.yaml"),
                    ),
                    Parameter("cameras", value=["wrist=/test_incomplete/wrist/image"]),
                    Parameter("device", value="cpu"),
                ]
            )
            assert node.trigger_configure() == TransitionCallbackReturn.SUCCESS
            # Twice: a retry must not find a backend kept from the failed attempt.
            for _ in range(2):
                capfd.readouterr()
                assert node.trigger_activate() == TransitionCallbackReturn.FAILURE
                assert node._segmenter is None
                captured = capfd.readouterr()
                assert "Sam3Model from facebook/sam3" in captured.out + captured.err
        finally:
            node.destroy_node()
            rclpy.shutdown()
