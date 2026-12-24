"""Send ``/openral/estop`` until the safety kernel says that it counted the stop.

``/openral/estop`` is VOLATILE: a stop sent before the kernel's subscription is matched is
lost, and matching took up to 4 s on Fast DDS. A source that sent it once and then latched
stayed silent for ever. ``StopRepeater`` sends at once, then every ``REPEAT_PERIOD_S`` until
the rule the dashboard uses (``openral_core.stop_epoch.StopAcknowledgement``) is met: a status
received after the stop, latched, with a higher ``stop_epoch``.

**An old repeat never undoes a reset.** Repeating ends for good at the confirmation, which
belongs to the epoch the stop started from. Until then the kernel refuses a reset, because every
stop it receives restarts its reset cooldown and the period is shorter than that cooldown. A
release of a newer stop ends it as well, for a node that was held up and missed the latch.

**A kernel that never answers** is sent the stop for as long as the node is configured, with an
ERROR after ``FIRST_LOG_S`` and then every ``LOG_PERIOD_S``. A kernel that comes back is
therefore latched by the first repeat it receives.
"""

from __future__ import annotations

import time
from typing import Any, Final

from openral_core.stop_epoch import KernelStatus, StopAcknowledgement

__all__ = ["FIRST_LOG_S", "LOG_PERIOD_S", "REPEAT_PERIOD_S", "StopRepeater"]

#: Shorter than the kernel's default ``estop_reset_cooldown_s`` (0.5 s), see the module text.
REPEAT_PERIOD_S: Final[float] = 0.2
#: An already latched kernel answers with its next 1 Hz status, so not sooner than that.
FIRST_LOG_S: Final[float] = 2.0
LOG_PERIOD_S: Final[float] = 10.0


class StopRepeater:
    """Publishes a stop on ``/openral/estop`` until the kernel confirms it.

    Owned by a node from configure to cleanup, on the node's own executor. Deactivating the
    node does not end a stop that it already sent.

    Args:
        node: The E-stop source.
        status_topic: The kernel's ``SafetyStatus``.
    """

    def __init__(self, node: Any, *, status_topic: str = "/openral/safety_status") -> None:
        """Open the publisher, the two kernel subscriptions and the (steady-clock) timer."""
        from openral_msgs.msg import EstopCleared, SafetyStatus
        from rclpy.clock import Clock, ClockType
        from std_msgs.msg import Empty

        from openral_safety_watchdog._qos import estop_qos, status_qos

        self._node = node
        self._empty = Empty
        self._status = KernelStatus(0, False, 0)
        self._pending: StopAcknowledgement | None = None
        self._sent = 0
        self._skipped = False
        self._since = self._last_tick = self._next_log = 0.0
        self._publisher = node.create_publisher(Empty, "/openral/estop", estop_qos())
        self._subscriptions = [
            node.create_subscription(SafetyStatus, status_topic, self._on_status, status_qos()),
            node.create_subscription(
                EstopCleared, "/openral/estop_cleared", self._on_cleared, estop_qos()
            ),
        ]
        # Steady: a paused or dead sim clock must not hold a stop back.
        self._timer = node.create_timer(
            REPEAT_PERIOD_S, self._tick, clock=Clock(clock_type=ClockType.STEADY_TIME)
        )

    @property
    def pending(self) -> bool:
        """Whether a stop was sent that the kernel has not confirmed yet."""
        return self._pending is not None

    def stop(self) -> None:
        """Send a stop now, and again until the kernel confirms this one."""
        now = time.monotonic()
        if self._pending is None:
            self._since, self._sent, self._next_log = now, 0, now + FIRST_LOG_S
        self._last_tick = now
        self._pending = StopAcknowledgement(self._status)
        self._publish()

    def close(self) -> None:
        """Release everything; a stop still unconfirmed is no longer repeated, and says so."""
        if self._pending is not None:
            self._node.get_logger().error(
                f"safety.stop_abandoned sent={self._sent}: this node is going away before the "
                "safety kernel confirmed its stop"
            )
            self._pending = None
        self._node.destroy_timer(self._timer)
        for subscription in self._subscriptions:
            self._node.destroy_subscription(subscription)
        self._subscriptions = []
        self._node.destroy_publisher(self._publisher)

    def _publish(self) -> None:
        self._sent += 1
        self._publisher.publish(self._empty())

    def _tick(self) -> None:
        if self._pending is None:
            return
        now = time.monotonic()
        late = now - self._last_tick > 2 * REPEAT_PERIOD_S
        self._last_tick = now
        self._skipped = late and not self._skipped
        if self._skipped:
            # This node was held up and rclpy runs timers first: hear what the kernel said
            # meanwhile before repeating. The next tick sends, however late it is itself.
            return
        self._publish()
        if now >= self._next_log:
            self._next_log = now + LOG_PERIOD_S
            self._node.get_logger().error(
                f"safety.stop_unconfirmed for_s={now - self._since:.1f} sent={self._sent} "
                f"subscribers={self._publisher.get_subscription_count()} "
                f"kernel_statuses={self._status.received}: the safety kernel has not confirmed "
                "the stop; still sending it. Is the kernel running? Use the hardware E-stop."
            )

    def _on_status(self, msg: Any) -> None:
        self._status = KernelStatus(
            self._status.received + 1, bool(msg.latched), int(msg.stop_epoch)
        )
        if self._pending is not None and self._pending.by(self._status):
            self._settle("confirmed")

    def _on_cleared(self, msg: Any) -> None:
        if self._pending is not None and self._pending.by_release(int(msg.stop_epoch), msg.reason):
            self._settle("released")

    def _settle(self, how: str) -> None:
        self._pending = None
        self._node.get_logger().info(
            f"safety.stop_{how} sent={self._sent} after_s={time.monotonic() - self._since:.2f}"
        )
