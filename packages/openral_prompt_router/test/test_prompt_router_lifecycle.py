"""The prompt router takes prompts only while active, and says so otherwise (real DDS)."""

from __future__ import annotations

import time
from collections.abc import Callable, Iterator

import pytest

rclpy = pytest.importorskip("rclpy")
pytest.importorskip("openral_msgs")
pytest.importorskip("openral_prompt_router")


class _Rig:
    """The router, and an operator node that sends prompts and hears what is forwarded."""

    def __init__(self) -> None:
        from openral_msgs.msg import PromptStamped
        from openral_prompt_router.prompt_router_node import PromptRouterNode

        self._msg = PromptStamped
        self.router = PromptRouterNode()
        self.operator = rclpy.create_node("test_prompt_operator")
        self.heard: list[str] = []
        self.pub = self.operator.create_publisher(PromptStamped, "/openral/prompt_in/cli", 10)
        self.operator.create_subscription(
            PromptStamped, "/openral/prompt", lambda m: self.heard.append(m.text), 10
        )

    def spin(
        self, until: Callable[[], bool], timeout_s: float = 10.0, *, router: bool = True
    ) -> bool:
        deadline = time.monotonic() + timeout_s
        while not until() and time.monotonic() < deadline:
            if router:
                rclpy.spin_once(self.router, timeout_sec=0.02)
            rclpy.spin_once(self.operator, timeout_sec=0.02)
        return until()

    def matched(self) -> bool:
        """Both hops are matched, and no endpoint of an earlier configure is left."""
        fanout = self.router._pub
        return bool(
            self.pub.get_subscription_count() == 1
            and self.operator.count_publishers("/openral/prompt") == 1
            and fanout is not None
            and fanout.get_subscription_count() == 1
        )

    def unheard(self) -> bool:
        """The sender can tell that no router listens."""
        return bool(self.pub.get_subscription_count() == 0)

    def send(self, text: str) -> None:
        self.pub.publish(self._msg(text=text))

    def forwards(self, text: str) -> bool:
        assert self.spin(self.matched), "no DDS match"
        self.send(text)
        return self.spin(lambda: self.heard[-1:] == [text])


@pytest.fixture
def rig() -> Iterator[_Rig]:
    rclpy.init()
    rig = _Rig()
    try:
        yield rig
    finally:
        rig.operator.destroy_node()
        rig.router.destroy_node()
        rclpy.shutdown()


def test_takes_prompts_only_while_active_and_once_after_a_second_configure(rig: _Rig) -> None:
    rig.router.trigger_configure()
    rig.spin(lambda: False, 1.0)
    assert rig.unheard(), "a prompt sent now would be accepted and lost"
    rig.router.trigger_activate()
    assert rig.forwards("active")
    rig.router.trigger_deactivate()
    assert rig.spin(rig.unheard)
    rig.router.trigger_activate()
    assert rig.forwards("active again")
    rig.router.trigger_deactivate()
    rig.router.trigger_cleanup()
    rig.router.trigger_configure()
    rig.router.trigger_activate()
    assert rig.forwards("after cleanup")
    rig.spin(lambda: False, 0.5)
    assert rig.heard == ["active", "active again", "after cleanup"]


def test_forwards_nothing_after_a_shutdown_from_active(rig: _Rig) -> None:
    rig.router.trigger_configure()
    rig.router.trigger_activate()
    assert rig.forwards("active")
    rig.router.trigger_shutdown()
    assert rig.spin(rig.unheard)
    rig.send("after shutdown")
    rig.spin(lambda: False, 1.0)
    assert rig.heard == ["active"]


@pytest.mark.parametrize("leave", ["trigger_deactivate", "trigger_shutdown"])
def test_a_prompt_still_queued_when_the_router_stops_is_logged_not_forwarded(
    rig: _Rig, leave: str, capfd: pytest.CaptureFixture[str]
) -> None:
    rig.router.trigger_configure()
    rig.router.trigger_activate()
    assert rig.forwards("active")
    rig.send("queued")
    rig.spin(lambda: False, 0.5, router=False)
    getattr(rig.router, leave)()
    rig.spin(lambda: False, 0.5)
    assert rig.heard == ["active"]
    err = capfd.readouterr().err
    assert "dropped prompt source=cli text='queued'" in err
