"""An inactive HAL node still hears ``/openral/estop``.

Between configure and activate, and again after deactivate, the hardware is connected and may
be energised. Real node, real lifecycle transitions and DDS, on the MuJoCo UR5e twin with a
``LifecycleEStopHAL`` stop in front of it (the twin alone is latch-only).
"""

from __future__ import annotations

import time
from collections.abc import Callable, Iterator

import pytest

rclpy = pytest.importorskip("rclpy")
pytest.importorskip("mujoco")
pytest.importorskip("openral_msgs.msg")

from openral_hal.lifecycle import _FactoryHALLifecycleNode
from openral_hal.protocol import EStopRecovery
from openral_hal.ur import UR5eHAL
from openral_msgs.msg import EstopCleared
from rclpy.executors import SingleThreadedExecutor
from rclpy.qos import QoSProfile, QoSReliabilityPolicy
from std_msgs.msg import Empty


class _StoppableTwin(UR5eHAL):
    """The UR5e twin with the resettable stop its real HAL declares; records each call."""

    estop_recovery = EStopRecovery.RESETTABLE

    def __init__(self) -> None:
        super().__init__()
        self.calls: list[str] = []
        self.on_connect: Callable[[], None] = lambda: None

    def connect(self) -> None:
        super().connect()
        self.on_connect()

    def estop(self) -> None:
        self.calls.append("estop")

    def reset_estop(self) -> None:
        self.calls.append("reset")


class _Rig:
    """The HAL node plus a peer that presses the e-stop and releases it."""

    def __init__(self) -> None:
        self.hal = _StoppableTwin()
        self.node = _FactoryHALLifecycleNode("t_inactive_estop", lambda: self.hal)
        self.peer = rclpy.create_node("t_inactive_estop_peer")
        qos = QoSProfile(depth=10, reliability=QoSReliabilityPolicy.RELIABLE)
        self.estop_pub = self.peer.create_publisher(Empty, "/openral/estop", qos)
        self.cleared_pub = self.peer.create_publisher(EstopCleared, "/openral/estop_cleared", qos)
        self.executor = SingleThreadedExecutor()
        self.executor.add_node(self.node)
        self.executor.add_node(self.peer)

    def spin_until(self, done: Callable[[], bool], timeout_s: float = 5.0) -> bool:
        deadline = time.monotonic() + timeout_s
        while not done() and time.monotonic() < deadline:
            self.executor.spin_once(timeout_sec=0.05)
        return done()

    def stop(self) -> None:
        assert self.spin_until(lambda: self.estop_pub.get_subscription_count() > 0), (
            "nothing on the HAL node listens to /openral/estop"
        )
        floor = self.node._stop_gate.floor
        self.estop_pub.publish(Empty())
        assert self.spin_until(lambda: self.node._stop_gate.floor > floor)

    def release(self) -> None:
        assert self.spin_until(lambda: self.cleared_pub.get_subscription_count() > 0)
        self.cleared_pub.publish(EstopCleared(stop_epoch=self.node._stop_gate.floor))
        assert self.spin_until(lambda: self.node._release_held or not self.node._estopped)

    def close(self) -> None:
        self.executor.shutdown()
        self.node._stop_publisher_thread()  # a test may end while the node is active
        self.hal.disconnect()
        self.node.destroy_node()
        self.peer.destroy_node()


@pytest.fixture
def rig() -> Iterator[_Rig]:
    rclpy.init()
    rig = _Rig()
    try:
        yield rig
    finally:
        rig.close()
        rclpy.try_shutdown()


def _ok(result: object) -> None:
    assert str(result).endswith("SUCCESS"), result


def test_a_configured_node_hears_a_stop_before_its_first_activate(rig: _Rig) -> None:
    _ok(rig.node.trigger_configure())
    rig.stop()
    assert rig.hal.calls == ["estop"]
    _ok(rig.node.trigger_activate())
    assert rig.node._estopped, "activate cleared the latch"


def test_a_stop_pressed_while_the_hal_connects_is_applied_after_it(rig: _Rig) -> None:
    def press() -> None:
        deadline = time.monotonic() + 5.0
        while rig.estop_pub.get_subscription_count() == 0 and time.monotonic() < deadline:
            time.sleep(0.02)
        rig.estop_pub.publish(Empty())

    rig.hal.on_connect = press
    _ok(rig.node.trigger_configure())
    assert rig.spin_until(lambda: rig.hal.calls == ["estop"]), "the stop was lost"
    assert rig.node._estopped


def test_a_deactivated_node_hears_a_stop_and_never_re_energises(rig: _Rig) -> None:
    _ok(rig.node.trigger_configure())
    _ok(rig.node.trigger_activate())
    _ok(rig.node.trigger_deactivate())
    assert rig.node._safe_action_sub is None, "an inactive node must not take commands"

    rig.stop()
    assert rig.hal.calls == ["estop"]
    rig.release()
    assert rig.hal.calls == ["estop"], "a release re-armed an inactive robot"
    assert rig.node._estopped

    _ok(rig.node.trigger_activate())
    assert rig.hal.calls == ["estop", "reset"]
    assert not rig.node._estopped


def test_a_stop_after_a_held_release_cancels_it(rig: _Rig) -> None:
    _ok(rig.node.trigger_configure())
    rig.stop()
    rig.release()
    assert rig.node._release_held
    rig.stop()
    _ok(rig.node.trigger_activate())
    assert rig.node._estopped, "a release granted before the newest stop was applied"
    assert "reset" not in rig.hal.calls

    rig.release()  # active again: a covering release applies at once
    assert not rig.node._estopped


def test_cleanup_closes_the_stop_inputs(rig: _Rig) -> None:
    _ok(rig.node.trigger_configure())
    _ok(rig.node.trigger_cleanup())
    listening = [
        topic
        for topic in ("/openral/estop", "/openral/estop_cleared", "/openral/safety_status")
        for info in rig.peer.get_subscriptions_info_by_topic(topic)
        if info.node_name == rig.node.get_name()
    ]
    assert not listening
