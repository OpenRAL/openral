"""``StopRepeater`` on a real lifecycle node, against real kernel messages on real DDS.

The real kernel is in ``tests/integration/test_estop_repeats_until_confirmed_live.py``; here the
messages it sends arrive in the orders that are hard to provoke with it.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Iterator

import pytest

rclpy = pytest.importorskip("rclpy")
pytest.importorskip("openral_msgs")

from openral_msgs.msg import EstopCleared, SafetyStatus
from openral_safety_watchdog._qos import estop_qos, status_qos
from openral_safety_watchdog.stop_repeater import (
    REPEAT_PERIOD_S,
    LastPress,
    StopRepeater,
    finish_stop,
)
from rclpy.executors import SingleThreadedExecutor
from std_msgs.msg import Empty


class _Rig:
    """A source node and a kernel's side of the topics, on separate executors."""

    def __init__(self) -> None:
        self.source = rclpy.create_node("stop_repeater_source")
        self.kernel = rclpy.create_node("stop_repeater_kernel_side")
        self.stops: list[float] = []
        self.kernel.create_subscription(
            Empty, "/openral/estop", lambda _: self.stops.append(time.monotonic()), estop_qos()
        )
        self._status = self.kernel.create_publisher(
            SafetyStatus, "/openral/safety_status", status_qos()
        )
        self._cleared = self.kernel.create_publisher(
            EstopCleared, "/openral/estop_cleared", estop_qos()
        )
        self.repeater = StopRepeater(self.source)
        self._executors = []
        for node in (self.source, self.kernel):
            executor = SingleThreadedExecutor()
            executor.add_node(node)
            self._executors.append(executor)
        assert self.spin(
            lambda: (
                self.kernel.count_publishers("/openral/estop") >= 1
                and self._status.get_subscription_count() >= 1
                and self._cleared.get_subscription_count() >= 1
                and self.repeater._publisher.get_subscription_count() >= 1
            ),
            10.0,
        )

    def spin(self, ready: Callable[[], bool], seconds: float, *, source: bool = True) -> bool:
        end = time.monotonic() + seconds
        while not ready() and time.monotonic() < end:
            for executor in self._executors[0 if source else 1 :]:
                executor.spin_once(timeout_sec=0.005)
        return ready()

    def status(self, *, latched: bool, epoch: int) -> None:
        self._status.publish(SafetyStatus(latched=latched, stop_epoch=epoch))

    def cleared(self, epoch: int, reason: str = "estop_reset") -> None:
        self._cleared.publish(EstopCleared(stop_epoch=epoch, reason=reason))

    def known(self, epoch: int, *, latched: bool = False) -> None:
        """The kernel reports ``epoch`` and the source hears it."""
        self.status(latched=latched, epoch=epoch)
        assert self.spin(lambda: self.repeater._status.stop_epoch == epoch, 5.0)


@pytest.fixture
def rig() -> Iterator[_Rig]:
    rclpy.init()
    try:
        rig = _Rig()
        yield rig
        rig.repeater.close()
        rig.source.destroy_node()
        rig.kernel.destroy_node()
    finally:
        rclpy.shutdown()


def test_it_repeats_until_a_latched_status_with_a_newer_epoch(rig: _Rig) -> None:
    rig.known(100, latched=True)  # latched by an older stop: not a confirmation of this one
    rig.repeater.stop()
    assert rig.spin(lambda: len(rig.stops) >= 3, 3.0)
    rig.status(latched=True, epoch=100)  # its 1 Hz repeat
    rig.spin(lambda: False, 0.5)
    assert rig.repeater.pending
    rig.status(latched=True, epoch=101)
    assert rig.spin(lambda: not rig.repeater.pending, 3.0)
    sent = len(rig.stops)
    rig.spin(lambda: False, 5 * REPEAT_PERIOD_S)
    assert len(rig.stops) == sent


def test_a_restarted_kernel_has_not_counted_the_stop(rig: _Rig) -> None:
    rig.known(100)
    rig.repeater.stop()
    rig.status(latched=False, epoch=5_000_000)  # seeded from a later wall clock, not latched
    rig.cleared(5_000_000, "not_latched")
    sent = len(rig.stops)
    assert rig.spin(lambda: len(rig.stops) >= sent + 3, 3.0)
    assert rig.repeater.pending


def test_a_source_that_was_held_up_does_not_undo_a_reset(rig: _Rig) -> None:
    """The latch and the reset both happened while the node did not run: no repeat on waking."""
    rig.known(100)
    rig.repeater.stop()
    assert rig.spin(lambda: len(rig.stops) == 1, 3.0, source=False)
    rig.status(latched=True, epoch=101)
    rig.cleared(101)
    rig.status(latched=False, epoch=101)  # KEEP_LAST=1: the latched one is gone
    rig.spin(lambda: False, 1.0, source=False)
    rig.spin(lambda: False, 5 * REPEAT_PERIOD_S)
    assert not rig.repeater.pending
    assert len(rig.stops) == 1


def test_a_node_that_is_always_late_still_repeats(rig: _Rig) -> None:
    rig.known(100)
    rig.repeater.stop()
    for _ in range(4):
        time.sleep(4 * REPEAT_PERIOD_S)
        rig.spin(lambda: False, 0.02)
    rig.spin(lambda: False, 0.05, source=False)
    assert len(rig.stops) >= 3


def test_a_press_whose_evidence_cannot_be_built_still_stops_the_robot(rig: _Rig) -> None:
    """Who pressed matters less than the stop: it is asked for after the stop went out."""

    def evidence() -> object:
        raise RuntimeError("no such parameter")

    finish_stop(rig.repeater, last_look=lambda: LastPress("pressed while ending", evidence))
    assert rig.spin(lambda: len(rig.stops) > 1, 5.0), "the stop went out, and was repeated"
