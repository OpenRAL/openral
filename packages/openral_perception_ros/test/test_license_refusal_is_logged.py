"""A perception node that may not load its weights says so and stays inactive.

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
