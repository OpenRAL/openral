"""The prompt router forwards only while active, once per prompt (real node, real DDS)."""

from __future__ import annotations

import time
from collections.abc import Callable

import pytest

rclpy = pytest.importorskip("rclpy")
pytest.importorskip("openral_msgs")
pytest.importorskip("openral_prompt_router")


def _spin(node: object, other: object, until: Callable[[], bool], timeout_s: float) -> bool:
    deadline = time.monotonic() + timeout_s
    while not until() and time.monotonic() < deadline:
        rclpy.spin_once(node, timeout_sec=0.02)
        rclpy.spin_once(other, timeout_sec=0.02)
    return until()


def test_forwards_only_while_active_and_once_after_a_second_configure() -> None:
    from openral_msgs.msg import PromptStamped
    from openral_prompt_router.prompt_router_node import PromptRouterNode

    rclpy.init()
    router = PromptRouterNode()
    operator = rclpy.create_node("test_prompt_operator")
    heard: list[str] = []
    pub = operator.create_publisher(PromptStamped, "/openral/prompt_in/cli", 10)
    operator.create_subscription(
        PromptStamped, "/openral/prompt", lambda m: heard.append(m.text), 10
    )

    def matched() -> bool:
        return bool(
            pub.get_subscription_count() > 0 and operator.count_publishers("/openral/prompt") > 0
        )

    def send(text: str) -> None:
        assert _spin(router, operator, matched, 10.0), "no DDS match"
        pub.publish(PromptStamped(text=text))
        _spin(router, operator, lambda: False, 1.0)

    try:
        router.trigger_configure()
        send("before activate")
        assert heard == []
        router.trigger_activate()
        send("active")
        assert heard == ["active"]
        router.trigger_deactivate()
        send("inactive")
        assert heard == ["active"]
        router.trigger_cleanup()
        router.trigger_configure()
        router.trigger_activate()
        send("again")
        assert heard == ["active", "again"]
    finally:
        operator.destroy_node()
        router.destroy_node()
        rclpy.shutdown()
