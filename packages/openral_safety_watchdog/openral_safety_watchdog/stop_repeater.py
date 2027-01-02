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

**A kernel that never answers** is sent the stop for as long as the node exists, also after its
cleanup (``after_cleanup``), with an ERROR after ``FIRST_LOG_S`` and then every ``LOG_PERIOD_S``.
A kernel that comes back is therefore latched by the first repeat it receives.

**A signal that ends the node** does not end a stop that is still unconfirmed: ``finish_stop``
goes on with it until ``FINISH_BY_S``, and the node exits that much later. The deadman also
sends one there when it leaves a running goal unwatched. SIGHUP (a closed terminal) counts as
such a signal, see ``openral_core.ros_signals.hangup_as_terminate``. The finisher starts anew:
it sends at once and does not wait to hear that the kernel had counted the stop. A reset granted
while no repeat arrived, which takes longer than the cooldown, is therefore undone. That is the
safe side: what the ended node knew cannot tell its own stop from another source's.

**A source that hears no kernel says so before it is needed.** The kernel reports its status
every second. Without one for ``KERNEL_SILENT_S`` the source logs an ERROR, and again every
``LOG_PERIOD_S``: it is on another ROS graph than the robot, or no kernel runs.
"""

from __future__ import annotations

import contextlib
import os
import time
from collections.abc import Callable
from typing import Any, Final, NamedTuple

from openral_core.ros_signals import stop_through_signals
from openral_core.stop_epoch import KernelStatus, StopAcknowledgement

__all__ = [
    "FINISH_BY_S",
    "FINISH_S",
    "FIRST_LOG_S",
    "KERNEL_SILENT_S",
    "LOG_PERIOD_S",
    "REPEAT_PERIOD_S",
    "LastPress",
    "StopRepeater",
    "finish_stop",
]

#: The kernel refuses an ``estop_reset_cooldown_s`` (0.5 s by default) below this, see the module
#: text; ``kMinEstopResetCooldownS`` in lifecycle_kernel.cpp must not be shorter.
REPEAT_PERIOD_S: Final[float] = 0.2
#: An already latched kernel answers with its next 1 Hz status, so not sooner than that.
FIRST_LOG_S: Final[float] = 2.0
LOG_PERIOD_S: Final[float] = 10.0
#: Five of the kernel's 1 Hz statuses; Fast DDS also takes up to 4.7 s to find it.
KERNEL_SILENT_S: Final[float] = 6.0
#: A last look and the stop after it end this long after the node's spin: before ``ros2 launch``
#: and ``docker stop`` send SIGKILL (10 s after the signal; a callback still running then, and the
#: exit itself, take up to 2 s of those). The SIGTERM of ``ros2 launch`` at 5 s is ignored here.
#: On a loaded host Fast DDS took up to 4.12 s to connect the finisher with the kernel.
FINISH_BY_S: Final[float] = 7.5
#: The stop gets at least this long, also after a last look that hung.
FINISH_S: Final[float] = 4.0
#: Who stopped the robot: the recorder, the reasoner and the skill runner read it.
_EVIDENCE_TOPIC: Final[str] = "/openral/failure/safety"
#: No further reader of the evidence was found for this long: then all have been, unless the
#: ended node knew one that is still missing.
_READERS_SETTLE_S: Final[float] = 0.5
#: So long after the kernel has confirmed the stop a missing reader is still waited for. It may be
#: dead: DDS drops one that ended without a word only when its lease is over. The compliance
#: recorder gives a latch 5 s to be explained, or until a reset (``ESTOP_EXPLAIN_WINDOW_S``). The
#: confirmation came up to 2.9 s after the latch on Fast DDS, and with one dead reader the trigger
#: up to 3.9 s after it (measured). A later one leaves the stop and the person unconnected.
_MISSING_READER_S: Final[float] = 1.5
#: Longest wait for the readers' acknowledgement between two repeats of the stop, and after the
#: last one. Fast DDS took up to 0.63 s for it (measured).
_ACK_POLL_S: Final[float] = 0.02
_LAST_ACK_S: Final[float] = 0.8


class LastPress(NamedTuple):
    """Why a source stops the robot, and the report of it that goes out after the stop."""

    why: str  # for the log
    #: Builds the FailureTrigger that says who, after the stop is out. ``None``: that has been
    #: reported, and only the stop goes out.
    evidence: Callable[[], Any] | None


class StopRepeater:
    """Publishes a stop on ``/openral/estop`` until the kernel confirms it.

    Owned by a node from its first configure, on the node's own executor. Neither a deactivate nor
    a cleanup ends a stop that the node already sent.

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
        self._status_topic = status_topic
        self._empty = Empty
        self._status = KernelStatus(0, False, 0)
        self._pending: StopAcknowledgement | None = None
        #: The kernel's status when the last stop went out, and whether it released since.
        self._before = self._status
        self._released = False
        #: The press behind the pending stop, while its evidence has not gone out.
        self._untold: LastPress | None = None
        self._sent = 0
        self._skipped = False
        self._since = self._next_log = 0.0
        self._last_tick = self._heard = time.monotonic()
        self._next_silent_log = self._heard + KERNEL_SILENT_S
        self._silent = False
        #: Readers of the evidence by endpoint id, noted while no stop is pending: a signal closes
        #: the node's context, and then they cannot be asked for.
        self._evidence_readers: dict[bytes, str] = {}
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

    @property
    def released(self) -> bool:
        """Whether the kernel released the robot since the last ``stop``, as far as heard here.

        In doubt it says yes: a first status, or a release that was granted before that stop.
        """
        return self._released

    def stop(self, press: LastPress | None = None, to: Any = None) -> None:
        """Send a stop now, and again until the kernel confirms this one.

        Args:
            press: Why. Its evidence is published once, after the stop. ``None`` for a repeat of
                a press that has been reported.
            to: The node's ``FailureTrigger`` publisher, for ``press``. When a signal has closed
                the ROS context by then, neither goes out and this raises; ``finish_stop`` then
                sends both.
        """
        if press is not None:
            self._untold = press
        self._before, self._released = self._status, False
        now = time.monotonic()
        if self._pending is None:
            self._since, self._sent, self._next_log = now, 0, now + FIRST_LOG_S
            self._skipped = False
        self._last_tick = now
        self._pending = StopAcknowledgement(self._status)
        self._publish()
        if press is not None:
            if press.evidence is not None:
                to.publish(press.evidence())
            self._untold = None

    def after_cleanup(self) -> StopRepeater | None:
        """What a node keeps when it is cleaned up: this one until its stop is confirmed.

        The next configure takes it over, and so does ``finish_stop`` when the process ends.
        """
        if self.pending:
            return self
        self.close()
        return None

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
            with contextlib.suppress(Exception):  # reason: a stop source must not die of this look
                self._evidence_readers = _evidence_readers(self._node)
        now = time.monotonic()
        late = now - self._last_tick > 2 * REPEAT_PERIOD_S
        self._last_tick = now
        self._skipped = late and not self._skipped
        if self._skipped:
            # This node was held up and rclpy runs timers first: hear what the kernel said
            # meanwhile before repeating. The next tick sends, however late it is itself.
            return
        if self._pending is not None:
            self._repeat(now)
        if now >= self._next_silent_log:
            self._next_silent_log = now + LOG_PERIOD_S
            self._silent = True
            self._node.get_logger().error(
                f"safety.no_kernel_heard for_s={now - self._heard:.0f} "
                f"ROS_DOMAIN_ID={os.environ.get('ROS_DOMAIN_ID', '').strip() or '0'}: a stop "
                "from this node reaches no safety kernel. Is the robot running, and on this ROS "
                "graph? Start this node in a terminal where you first ran "
                '`eval "$(openral deploy env --robot <robot_id>)"`. The robot and this terminal '
                "need the same OPENRAL_ALLOW_NETWORK_ROS: 1 for a robot you opened to the network, "
                "unset for one on this host only. Still listening. Until the kernel is heard, use "
                "the hardware E-stop."
            )

    def _repeat(self, now: float) -> None:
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
        self._heard = time.monotonic()
        self._next_silent_log = self._heard + KERNEL_SILENT_S
        if self._silent:
            self._silent = False
            self._node.get_logger().info("safety.kernel_heard: stops reach the safety kernel")
        self._status = KernelStatus(
            self._status.received + 1, bool(msg.latched), int(msg.stop_epoch)
        )
        # An unlatched status like the one before the stop only says that the kernel has not
        # heard it yet.
        if not self._status.latched and self._status[1:3] != self._before[1:3]:
            self._released = True
        if self._pending is not None and self._pending.by(self._status):
            self._settle("confirmed")

    def _on_cleared(self, msg: Any) -> None:
        self._released = True
        if self._pending is not None and self._pending.by_release(int(msg.stop_epoch), msg.reason):
            self._settle("released")

    def _settle(self, how: str) -> None:
        self._pending = None
        self._node.get_logger().info(
            f"safety.stop_{how} sent={self._sent} after_s={time.monotonic() - self._since:.2f}"
        )


def finish_stop(
    repeater: StopRepeater | None,
    args: list[str] | None = None,
    *,
    last_look: Callable[[], LastPress | None] | None = None,
    look_interrupted: Callable[[], LastPress | None] = lambda: None,
) -> None:
    """Go on with a stop that is still unconfirmed when its node ends, until ``FINISH_BY_S``.

    For the ``finally`` around a stop source's ``spin_until_signal``, inside
    ``openral_core.ros_signals.let_callbacks_finish``. A signal has shut the node's ROS context
    down by then, and a publisher on it sends nothing more. The stop therefore goes out on a node
    and context of its own, until the kernel confirms it or, with an ERROR, until the time is up.
    Does nothing when there is no stop to send.

    Args:
        repeater: The node's own, or ``None`` when it never configured.
        args: What the process gave ``rclpy.init``: remaps and the security enclave apply here.
        last_look: Asked when no stop is pending: a press that the robot must still stop for,
            for example one whose callback had not started, or ``None``. Should it hang, a signal
            10 s after the first interrupts it.
        look_interrupted: Asked in its place when ``last_look`` was interrupted, with whatever it
            had found.
    """
    if repeater is None:
        return
    end_by = time.monotonic() + FINISH_BY_S
    look = last_look
    press: LastPress | None = None
    begun = False

    def finish() -> None:
        nonlocal begun
        begun = True  # signals are held from here on
        _finish_stop(repeater, args, press, end_by)
        repeater._pending = repeater._untold = None  # done: a second call is for a later stop

    while not begun:
        try:
            if look is not None and not repeater.pending:
                press = look()
            look = None
            if press is None and not repeater.pending:
                return
            if press is None:
                press = repeater._untold  # the signal came between its stop and its evidence
            stop_through_signals(finish)
        except KeyboardInterrupt:  # one in 10 s: while it looked, or on the way to the stop
            if look is not None:
                look = look_interrupted if press is None else None


def _evidence_readers(node: Any) -> dict[bytes, str]:
    """Who reads ``_EVIDENCE_TOPIC``: the node's name by endpoint id, the same for every asker."""
    return {
        bytes(reader.endpoint_gid): f"{reader.node_namespace.rstrip('/')}/{reader.node_name}"
        for reader in node.get_subscriptions_info_by_topic(_EVIDENCE_TOPIC)
    }


def _finish_stop(
    ended: StopRepeater, args: list[str] | None, press: LastPress | None, end_by: float
) -> None:
    import rclpy
    from rclpy.executors import SingleThreadedExecutor

    context = rclpy.Context()
    # No log file: on a full or read-only disk rcl would refuse to start, and no stop go out.
    context.init(args=args, initialize_logging=False)
    try:
        node = rclpy.create_node("openral_stop_finisher", context=context)
        repeater = StopRepeater(node, status_topic=ended._status_topic)
        executor = SingleThreadedExecutor(context=context)
        executor.add_node(node)
        repeater.stop()
        report = None if press is None else _EvidenceReport(node, press, ended._evidence_readers)
        deadline = max(end_by, time.monotonic() + FINISH_S)
        while time.monotonic() < deadline:
            confirmed = not repeater.pending
            if (report is None or report.delivered(confirmed=confirmed)) and confirmed:
                break
            executor.spin_once(timeout_sec=0.05)
        if report is not None:
            report.close()
        repeater.close()  # says so when the kernel never confirmed it
        node.destroy_node()
    finally:
        context.try_shutdown()


class _EvidenceReport:
    """Who pressed, sent once from the finisher. It never raises: the stop matters more.

    Once, because the recorder and the reasoner take a second one for a second stop. Whoever is
    found after that gets nothing, so it waits for the readers that the ended node ``knew``.
    """

    def __init__(self, node: Any, press: LastPress, knew: dict[bytes, str]) -> None:
        self._node = node
        self._evidence: Any = None
        self._publisher: Any = None
        self._since = time.monotonic()
        self._confirmed_at: float | None = None  # the stop, by the kernel
        self._missing = dict(knew)  # not found yet
        self._readers: dict[bytes, str] = {}  # there now
        self._served: dict[bytes, str] | None = None  # there when it was sent
        self._unmatched = 0  # so many of these DDS had not connected to the publisher
        self._delivered = False
        node.get_logger().error(press.why)
        if press.evidence is None:
            return  # reported already
        try:
            from openral_msgs.msg import FailureTrigger

            from openral_safety_watchdog._qos import failure_qos

            self._evidence = press.evidence()
            self._publisher = node.create_publisher(FailureTrigger, _EVIDENCE_TOPIC, failure_qos())
        except Exception as exc:  # reason: the repeats of the stop must go on
            self._lost(repr(exc))

    def delivered(self, *, confirmed: bool = False, last_chance: bool = False) -> bool:
        """Send it once the readers are found; whether they all have it, or it failed.

        Asked again and again between the repeats of the stop, so it never waits long. On the
        ``last_chance`` it waits for no further reader, but longer for the acknowledgement.
        """
        from rclpy.duration import Duration

        if self._publisher is None or self._delivered:
            return True
        try:
            if self._served is None:
                if not (self._found_all(confirmed) or last_chance) or not self._matched():
                    return False
                self._served = self._readers  # once, also when it fails
                # Not waited for: a healthy reader is connected about when it is listed (up to 1 ms
                # later, measured), one with another type or QoS never, and the others would wait.
                self._unmatched = len(self._served) - self._matched()
                self._publisher.publish(self._evidence)
            wait = Duration(seconds=_LAST_ACK_S if last_chance else _ACK_POLL_S)
            self._delivered = bool(self._publisher.wait_for_all_acked(wait))  # no: the time is up
        except Exception as exc:  # reason: the repeats of the stop must go on
            self._lost(repr(exc))
            return True
        return self._delivered

    def _matched(self) -> int:
        return int(self._publisher.get_subscription_count())

    def _found_all(self, confirmed: bool) -> bool:
        now = time.monotonic()
        self._look(now)
        if confirmed and self._confirmed_at is None:
            self._confirmed_at = now
        if now - self._since < _READERS_SETTLE_S:
            return False
        too_late = self._confirmed_at is not None and now - self._confirmed_at >= _MISSING_READER_S
        return not self._missing or too_late

    def _look(self, now: float) -> None:
        readers = self._readers
        with contextlib.suppress(Exception):  # reason: without the list it goes by time alone
            readers = _evidence_readers(self._node)
        if readers.keys() != self._readers.keys():
            self._since = now
        self._readers = readers  # also for the names, which DDS learns later than the ids
        for gid in readers:
            self._missing.pop(gid, None)

    def close(self) -> None:
        """The time is up or the stop confirmed: say so if a reader may lack it."""
        delivered = self.delivered(last_chance=True)
        if self._publisher is None:
            return
        if self._served is None:
            self._lost("nobody listens")
            return
        why = [] if delivered else ["not acknowledged"]
        if self._unmatched > 0:
            names = ", ".join(sorted(self._served.values()))
            why.append(f"{self._unmatched} of its readers not connected: among {names}")
        late = dict(self._missing)
        self._look(time.monotonic())
        late |= {gid: who for gid, who in self._readers.items() if gid not in self._served}
        if late:
            why.append(f"sent before it was found by {', '.join(sorted(late.values()))}")
        if why:
            self._lost("; ".join(why))

    def _lost(self, why: str) -> None:
        self._publisher = None
        self._node.get_logger().error(f"safety.stop_evidence_lost error={why}")
