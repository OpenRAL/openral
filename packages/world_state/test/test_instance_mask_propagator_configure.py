"""The mask propagator never comes up with part of its SAM 2 models (real node, real DDS)."""

from __future__ import annotations

import os
import sys
import threading
import time

import pytest

rclpy = pytest.importorskip("rclpy")
pytest.importorskip("openral_msgs")
transformers = pytest.importorskip("transformers")
torch = pytest.importorskip("torch")


def test_a_failed_model_load_is_retried_on_the_next_configure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The network drops after the video model: the next configure must load the rest."""
    from lifecycle_msgs.msg import Transition
    from lifecycle_msgs.srv import ChangeState
    from openral_world_state_ros import instance_mask_propagator_node as propagator

    monkeypatch.setenv("ROS_DOMAIN_ID", str(110 + os.getpid() % 90))
    monkeypatch.setenv("ROS_AUTOMATIC_DISCOVERY_RANGE", "LOCALHOST")
    monkeypatch.setattr(sys, "argv", ["instance_mask_propagator_node", "--camera", "head"])
    loaded: list[str] = []
    dropped: list[str] = []

    def hub(name: str) -> object:
        """The Hugging Face download, the one part replaced; it drops once."""

        def from_pretrained(*_args: object, **_kwargs: object) -> torch.nn.Module:
            loaded.append(name)
            if name == "Sam2Model" and not dropped:
                dropped.append(name)
                raise OSError("connection dropped")
            return torch.nn.Module()

        return staticmethod(from_pretrained)

    names = {"Sam2VideoModel", "Sam2VideoProcessor", "Sam2Model", "Sam2Processor"}
    for name in names:
        monkeypatch.setattr(getattr(transformers, name), "from_pretrained", hub(name))

    node = threading.Thread(target=propagator.main, daemon=True)
    node.start()
    deadline = time.monotonic() + 30.0
    while not rclpy.ok() and time.monotonic() < deadline:
        time.sleep(0.05)
    client_node = rclpy.create_node("test_propagator_client")
    try:
        client = client_node.create_client(ChangeState, "/instance_mask_propagator/change_state")
        assert client.wait_for_service(timeout_sec=30.0)

        def configure() -> bool:
            request = ChangeState.Request()
            request.transition.id = Transition.TRANSITION_CONFIGURE
            future = client.call_async(request)
            executor = rclpy.executors.SingleThreadedExecutor()
            executor.add_node(client_node)
            executor.spin_until_future_complete(future, timeout_sec=30.0)
            return bool(future.result().success)

        assert not configure()
        loaded.clear()
        assert configure()
        assert set(loaded) == names
    finally:
        client_node.destroy_node()
        rclpy.shutdown()
        node.join(timeout=10.0)
