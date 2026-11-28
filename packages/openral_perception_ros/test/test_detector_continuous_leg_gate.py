"""The detector node's continuous leg: rate gate and skill pause, on a real ROS graph.

Real ``ros_image_detector_node`` (``make_detector_node``), real ``sam3-locator``
manifest with ``continuous_leg=on`` (the merged SAM 3 leg ``deploy_e2e`` launches),
real ``sensor_msgs/Image`` and ``action_msgs/GoalStatusArray`` traffic. The Hub is
offline with an empty cache, so every detector pass fails the way a robot without
the gated weights does: fast, with ``ROSRuntimeError``. That makes the tick itself
observable without a stand-in detector.

* A tick that yields nothing (here: a failed load) still spends the ``max_rate_hz``
  period. Before, the gate advanced only on a publish, so a quiet scene or a failing
  load ran the detector on every camera frame.
* The skill pause is held only by the status publishers that reported the live goal:
  a runner restarted mid-goal (a new publisher, no status yet) does not keep it paused.
"""

from __future__ import annotations

import os
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("rclpy")
pytest.importorskip("openral_msgs")
pytest.importorskip("openral_perception_ros")

pytestmark = pytest.mark.skipif(
    not os.environ.get("ROS_DISTRO"),
    reason="ROS_DISTRO not set — these tests require a sourced ROS 2 installation.",
)

_REPO_ROOT = Path(__file__).resolve().parents[3]
_LOCATOR = _REPO_ROOT / "rskills" / "sam3-locator" / "rskill.yaml"
_IMAGE_TOPIC = "/test_gate/top/image"
_STATUS_TOPIC = "/test_gate/execute_rskill/_action/status"


@pytest.fixture
def offline_hub(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """No network and an empty HF cache: the gated SAM 3 cannot load."""
    transformers = pytest.importorskip("transformers")
    from huggingface_hub import constants

    # Import SAM 3 now, so a tick's failed load takes milliseconds, not the import's seconds.
    _ = transformers.Sam3Model

    monkeypatch.setattr(constants, "HF_HUB_OFFLINE", True)
    monkeypatch.setattr(constants, "HF_HUB_CACHE", str(tmp_path))


@pytest.fixture
def graph(offline_hub: None) -> Iterator[tuple[Any, Any]]:
    """An active detector node (merged SAM 3 leg, paused on ``_STATUS_TOPIC``) and a peer."""
    import rclpy
    from openral_perception_ros.ros_image_detector_node import make_detector_node
    from rclpy.parameter import Parameter

    rclpy.init()
    node = make_detector_node("test_gate_detector")
    peer = rclpy.create_node("test_gate_peer")
    node.set_parameters(
        [
            Parameter("manifest_path", value=str(_LOCATOR)),
            Parameter("image_topic", value=_IMAGE_TOPIC),
            Parameter("primary_camera", value="top"),
            Parameter("sensor_id", value="top"),
            Parameter("continuous_leg", value="on"),
            Parameter("pause_continuous_on_action_status", value=_STATUS_TOPIC),
            Parameter("max_rate_hz", value=0.1),  # the node's floor: one tick per 10 s
        ]
    )
    node.trigger_configure()
    node.trigger_activate()
    try:
        yield node, peer
    finally:
        node.destroy_node()
        peer.destroy_node()
        rclpy.try_shutdown()


def _spin_until(nodes: tuple[Any, Any], done: Callable[[], bool], timeout_s: float = 5.0) -> bool:
    import rclpy

    end = time.monotonic() + timeout_s
    while time.monotonic() < end:
        for n in nodes:
            rclpy.spin_once(n, timeout_sec=0.02)
        if done():
            return True
    return False


def _frame() -> Any:
    from sensor_msgs.msg import Image

    msg = Image(height=8, width=8, encoding="bgr8", step=24)
    msg.data = bytes(8 * 8 * 3)
    return msg


def _image_pub(peer: Any) -> Any:
    from rclpy.qos import QoSProfile, QoSReliabilityPolicy
    from sensor_msgs.msg import Image

    qos = QoSProfile(depth=1, reliability=QoSReliabilityPolicy.BEST_EFFORT)
    return peer.create_publisher(Image, _IMAGE_TOPIC, qos)


def _status_pub(peer: Any, *, executing: bool) -> Any:
    """A status publisher as an action server keeps one, with one goal's state latched."""
    from action_msgs.msg import GoalStatus, GoalStatusArray
    from rclpy.qos import qos_profile_action_status_default

    pub = peer.create_publisher(GoalStatusArray, _STATUS_TOPIC, qos_profile_action_status_default)
    if executing:
        pub.publish(GoalStatusArray(status_list=[GoalStatus(status=GoalStatus.STATUS_EXECUTING)]))
    return pub


def _send_frames_until(nodes: tuple[Any, Any], pub: Any, done: Callable[[], bool]) -> bool:
    end = time.monotonic() + 10.0
    while time.monotonic() < end:
        pub.publish(_frame())
        if _spin_until(nodes, done, timeout_s=0.2):
            return True
    return False


def test_a_failed_tick_spends_the_rate_period(graph: tuple[Any, Any]) -> None:
    node, peer = graph
    pub = _image_pub(peer)
    assert _send_frames_until(graph, pub, lambda: node._last_tick_ns != 0)
    first = node._last_tick_ns
    # More frames inside the 10 s period: the failed load is not retried per frame.
    for _ in range(5):
        pub.publish(_frame())
        _spin_until(graph, lambda: False, timeout_s=0.1)
    assert node._last_tick_ns == first


def test_the_pause_holds_for_the_reporting_server_not_a_restarted_one(
    graph: tuple[Any, Any],
) -> None:
    node, peer = graph
    images = _image_pub(peer)
    runner = _status_pub(peer, executing=True)
    assert _spin_until(graph, lambda: node._skill_live)
    # Paused: frames arrive, the detector never runs.
    for _ in range(5):
        images.publish(_frame())
        _spin_until(graph, lambda: False, timeout_s=0.1)
    assert node._last_tick_ns == 0

    # The runner dies mid-goal and a new one comes up before the next frame. An idle
    # action server publishes no status, so nothing will ever say the goal ended.
    peer.destroy_publisher(runner)
    _status_pub(peer, executing=False)
    assert _send_frames_until(graph, images, lambda: node._last_tick_ns != 0)
    assert not node._skill_live
