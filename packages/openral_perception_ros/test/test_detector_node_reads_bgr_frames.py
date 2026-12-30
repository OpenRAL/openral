"""The image detector node builds a detector that reads the frames it feeds.

The node hands system-memory BGR frames to ``detect()``. On a Jetson with OpenRAL
Pro, selecting a tier by platform gave it the zero-copy detector, which has no
``detect()``.
"""

from __future__ import annotations

import os
from importlib.metadata import EntryPoint
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("rclpy")
pytest.importorskip("openral_msgs")
pytest.importorskip("openral_perception_ros")
pytest.importorskip("onnxruntime")
pytest.importorskip("onnx")

pytestmark = pytest.mark.skipif(
    not os.environ.get("ROS_DISTRO"),
    reason="ROS_DISTRO not set — these tests require a sourced ROS 2 installation.",
)

_REPO_ROOT = Path(__file__).resolve().parents[3]


class ZeroCopyTier:
    """Has the shape of Pro's detector: it takes a buffer handle, not a frame."""

    def __init__(self, onnx_path: str, **kwargs: object) -> None:
        self.args = (onnx_path, kwargs)

    def detect_nvmm(self, handle: object, sensor_id: str) -> None:
        raise AssertionError("no GPU buffer reaches this node")


def test_on_a_jetson_with_the_zero_copy_tier_the_node_still_reads_bgr(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import rclpy
    from openral_perception_ros.ros_image_detector_node import make_detector_node
    from openral_runner.backends.gstreamer import objects_detector
    from openral_runner.backends.gstreamer.pipeline import Platform

    from tests.unit.conftest import _write_rtdetr_like_onnx

    tier = EntryPoint(
        name="nvmm_aggregator", value=f"{__name__}:ZeroCopyTier", group="openral.detector_tiers"
    )
    monkeypatch.setattr(objects_detector, "detect_platform", lambda: Platform.TEGRA)
    monkeypatch.setattr(objects_detector, "entry_points", lambda group: (tier,))
    (tmp_path / "nvbuf_loads.py").write_text("def load(): pass\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    nvbuf = EntryPoint(name="nvbufsurface", value="nvbuf_loads", group="openral.pro_modules")
    monkeypatch.setattr("openral_rskill.backend_registry.entry_points", lambda group: (nvbuf,))
    zero_copy = objects_detector.DetectorTier.NVMM_AGGREGATOR
    assert objects_detector.select_detector_tier() is zero_copy  # what the node must not take
    model = tmp_path / "model.onnx"
    _write_rtdetr_like_onnx(model)
    rclpy.init()
    node = make_detector_node("test_detector_reads_bgr")
    try:
        detector = node._build_detector(
            str(model), str(_REPO_ROOT / "rskills" / "rtdetr-coco-r18" / "rskill.yaml")
        )
        found = detector.detect(np.zeros((480, 640, 3), np.uint8), 640, 480, "top")
        assert found is not None
        assert len(found.detections) == 2
    finally:
        node.destroy_node()
        rclpy.shutdown()
