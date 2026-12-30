"""Whether a node that latches on ``/openral/estop`` may honour a release (ADR-0140).

The safety kernel counts every ``/openral/estop`` message on the wire: the one it publishes
when it latches, and every one it receives from another publisher. ``SafetyStatus.stop_epoch``
carries that count, and so does every ``/openral/estop_cleared``
(``openral_msgs/EstopCleared``), which only the kernel publishes. A HAL or runner counts the
stop messages it receives since the newest epoch it knows was released, so it knows the
lowest epoch a release must carry to cover them. A release granted before a stop this node
holds carries a lower epoch and is refused, however late it arrives. DDS does not order
``/openral/estop`` against ``/openral/estop_cleared``, so arrival order proves nothing
(#847 review). A latched status newer than the last release honoured latches the node too,
so a stop that reaches the kernel but not this node still holds it.

An unlatched kernel status (``stop_epoch`` E) tells a node that every stop up to E was
released, but not which of the stops it received since its last release are among them: a
newer stop may overtake the older status on the wire. So it moves the node's base forward only
while the node holds no stop it has not seen released; otherwise only a release covering every
stop the node received frees it (#881 review).

The kernel can miss messages this node counted: it was down, not yet matched, or held up while
a stop was repeated. No release would then ever cover them. So a latched node tells the kernel
its ``floor`` on ``STOP_HELD_TOPIC`` (``StopEpochGate.unheard_floor``) until a kernel status
shows a count at least as high. The kernel raises its count to it and latches; it never lowers
anything for it, and an older report changes nothing. The next reset then frees every node.
This is also how the counts meet again after a kernel restart with the wall clock stepped back.

A node cut off for longer misses a stop and its reset altogether. Only the count, higher on an
unlatched status or on a release, shows it afterwards (``StopEpochGate.missed_stop``). Latching
then would be wrong, as the kernel has nothing left to release; what ran before the stop must
end.

One message does not count: the kernel's own ``/openral/estop`` for a stop it made because its
launch is gone. No reset is granted for that one, and reported back as a stop of its own it would
cut the torque of an arm that is being lowered. The message is empty, so it is known by when it
was sent (``launch_gone_at_ns``). Any other message counts, also when that copy was lost.

The same count tells whoever publishes a stop whether the kernel acted on it
(``StopAcknowledgement``): the dashboard's E-STOP, ``openral jog start``, and the sources that
repeat a stop until the kernel has it (deadman watchdog, hardware pendant, human forwarder).
"""

from __future__ import annotations

from typing import Final, NamedTuple

__all__ = [
    "ENDED_GOAL_LISTED_S",
    "PASSTHROUGH_FRAME_ID",
    "START_GATE_NODE",
    "STOP_HELD_PERIOD_S",
    "STOP_HELD_TOPIC",
    "KernelStatus",
    "StopAcknowledgement",
    "StopEpochGate",
    "UnansweredReset",
    "launch_gone_at_ns",
    "restarted_between",
]

#: The ``header.frame_id`` in every ``SafetyStatus`` of the Python ``SafetyPassthroughNode``; the
#: kernel leaves it empty. The pass-through checks no joint speed, force or workspace, so a real
#: robot's runner does not take it for the kernel.
PASSTHROUGH_FRAME_ID: Final[str] = "safety_passthrough"

#: ``std_msgs/UInt64``, the stop count a latched HAL or runner holds and the kernel has not
#: shown yet. It can only stop the robot: the kernel latches on it and never releases for it.
STOP_HELD_TOPIC: Final[str] = "/openral/stop_held"
#: Shorter than the kernel's reset cooldown (0.5 s): a person's reset comes after the report.
STOP_HELD_PERIOD_S: Final[float] = 0.2

#: The runner's action server goes on listing an ended ``ExecuteRskill`` goal, as ended, this long.
#: By it the deadman watchdog tells a goal that is over from one whose runner was replaced: a
#: younger goal that a status does not list stays watched.
ENDED_GOAL_LISTED_S: Final[float] = 900.0

#: How far the kernel's status for a gone launch and its own ``/openral/estop`` may be apart.
#: Both carry this host's clock; 18 ms was the most measured, on an overloaded machine. A later
#: copy counts as a stop. A press taken for a lost copy still stops: the kernel counts it, and its
#: next status, at most 1 s later, says so.
_COPY_WITHIN_NS: Final[int] = 100_000_000


def launch_gone_at_ns(status: object) -> int | None:
    """When the kernel sent this ``SafetyStatus``, if it stopped because its launch is gone.

    ``None`` for every other status; 0 for one without a stamp.

    Example:
        >>> from types import SimpleNamespace
        >>> launch_gone_at_ns(SimpleNamespace(latched=True, drop_reason=4)) is None
        True
    """
    reason = getattr(type(status), "DROP_OUTPUT_GONE", None)
    if reason is None or getattr(status, "drop_reason", None) != reason:
        return None
    if not getattr(status, "latched", False):
        return None
    stamp = status.header.stamp  # type: ignore[attr-defined]  # reason: untyped ROS message
    return int(stamp.sec) * 1_000_000_000 + int(stamp.nanosec)


class StopEpochGate:
    """One latching node's view of the kernel's stop count. Not thread-safe; use one lock.

    ``note_stop`` answers whether the message counted, ``note_status`` whether to latch.

    Example:
        >>> gate = StopEpochGate()
        >>> gate.note_status(latched=False, stop_epoch=100)  # the kernel, running
        False
        >>> gate.note_stop()  # stop 101 reaches this node
        True
        >>> gate.note_status(latched=True, stop_epoch=101)  # the kernel's latch for it
        True
        >>> gate.accept_release(101)  # granted after stop 101: covers it
        True
        >>> gate.note_stop()  # stop 102 reaches this node...
        True
        >>> gate.accept_release(101)  # ...so a late copy of the old release is refused
        False
        >>> gate.accept_release(102)
        True
        >>> gate.note_stop()  # stop 103 overtakes the kernel's older unlatched status...
        True
        >>> gate.note_status(latched=False, stop_epoch=102)
        False
        >>> gate.accept_release(102)  # ...so the release it went out with is still refused
        False
        >>> gate.unheard_floor(latched=True)  # until the kernel counts stop 103: tell it
        103
        >>> gate.note_status(latched=True, stop_epoch=103)
        True
        >>> gate.unheard_floor(latched=True) is None
        True
    """

    def __init__(self) -> None:
        """Start knowing no epoch: a release is honoured until a stop arrives."""
        self._floor = 0
        self._holds_stop = False  # an /openral/estop received since the last release honoured
        self._honoured = 0  # the epoch of the last release honoured
        self._kernel = 0  # the kernel's newest count, as its last status or release said
        self._status = 0  # that of its last status; 0: none, or one from before a release
        self._copy_due_ns = 0  # when the kernel sent its status for a gone launch; 0: none due
        self._launch_gone = False  # that status came; its 1 Hz repeats announce no new copy

    @property
    def floor(self) -> int:
        """The lowest ``stop_epoch`` a release must carry to be honoured now."""
        return self._floor

    def note_stop(self, *, sent_ns: int = 0) -> bool:
        """Record one ``/openral/estop`` message this node received, sent at ``sent_ns``.

        ``False`` for the kernel's own copy of a stop for a gone launch: it changes nothing.
        At most one message is taken for it, and only one sent when the kernel sent its status.

        Always past the newest epoch heard: that status or release may predate this stop, and
        the kernel's own count may run ahead of the copies that reached this node.
        """
        if self._copy_due_ns and abs(sent_ns - self._copy_due_ns) <= _COPY_WITHIN_NS:
            self._copy_due_ns = 0
            return False
        self._floor = max(self._floor, self._kernel) + 1
        self._holds_stop = True
        return True

    def note_status(
        self, *, latched: bool, stop_epoch: int, launch_gone_at_ns: int | None = None
    ) -> bool:
        """Record a kernel ``SafetyStatus``; ``True`` when this node must latch for it.

        A status without the field (``stop_epoch`` 0) changes nothing. An unlatched status
        moves the base forward only while no stop received here is unreleased: the status may
        predate a stop that reached this node first.

        A release can overtake a status from before its stop. That status lies between the last
        one and the release, where a restarted kernel's count, a clock in microseconds, does not
        come to lie. It does not take the count back, or ``missed_stop`` would tell of the released
        stop. Only one such status is believed: with a second one the stop wins.

        ``launch_gone_at_ns`` (the function of that name) says that the kernel's own copy of this
        stop is still to come, unless a stop came before it.
        """
        if stop_epoch <= 0:
            return False
        if launch_gone_at_ns is not None and not self._launch_gone:
            self._launch_gone = True
            if latched and not self._holds_stop:
                self._copy_due_ns = launch_gone_at_ns
        if self._kernel == 0 and self._holds_stop and not latched:
            # Stopped before any kernel was heard, and this kernel does not hold that stop.
            self._floor = max(self._floor, stop_epoch + 1)
        overtaken = 0 < self._status <= stop_epoch < self._kernel
        self._status = 0 if overtaken else stop_epoch
        if not overtaken:
            self._kernel = stop_epoch
        if latched:
            self._floor = max(self._floor, stop_epoch)
            return stop_epoch > self._honoured
        if not self._holds_stop:
            self._floor = max(self._floor, stop_epoch)
        return False

    def missed_stop(self, stop_epoch: int) -> bool:
        """Whether a release or an unlatched status shows a stop this node never heard.

        Ask while the node is not latched, and before ``note_status`` or ``accept_release``.
        The first count heard is only the baseline. A restarted kernel counts higher too.
        """
        return 0 < self._kernel < stop_epoch

    def accept_release(self, stop_epoch: int) -> bool:
        """Whether to honour a release granted at ``stop_epoch``; records it when honoured."""
        if stop_epoch < self._floor:
            return False
        self._honoured = max(self._honoured, stop_epoch)
        self._kernel = max(self._kernel, stop_epoch)
        self._floor = stop_epoch
        self._holds_stop = False
        self._copy_due_ns = 0
        self._launch_gone = False
        return True

    def unheard_floor(self, *, latched: bool) -> int | None:
        """What to publish on ``STOP_HELD_TOPIC`` now, or ``None``.

        The floor, while this node is ``latched`` and the kernel's newest count is below it: a
        reset granted at that count would be refused here, for ever.
        """
        return self._floor if latched and self._kernel < self._floor else None


#: A kernel's count starts at its wall clock in microseconds and grows by one per stop: one that
#: is a second's worth further is another kernel's, or the same one's after a new configure.
_RESTARTED = 1_000_000


def restarted_between(known: int, now: int) -> bool:
    """Whether these two counts are of two kernels, or of one that was configured anew.

    Example:
        >>> restarted_between(100, 103)  # three stops
        False
        >>> restarted_between(100, 5_000_100), restarted_between(100, 99)
        (True, True)
    """
    return not 0 <= now - known < _RESTARTED


#: The node of ``tools/wait_for_free_kernel.py``, on the graph while a deploy holds its robot's
#: driver back until the kernel is reset.
START_GATE_NODE: Final[str] = "openral_start_gate"

#: ``SafetyStatus.DROP_JOG_ACTIVE`` and ``DROP_JOG_REFUSED``: someone holds an open jog session.
_JOG_OPEN: Final[frozenset[int]] = frozenset({112, 113})


class KernelStatus(NamedTuple):
    """The part of a ``/openral/safety_status`` that acknowledges an E-STOP."""

    received: int  # how many statuses came so far, this one included
    latched: bool
    stop_epoch: int
    drop_reason: int = 255  # ``SafetyStatus.DROP_NONE``

    @property
    def is_free(self) -> bool:
        """Not stopped, and not only opened for a person who jogs the stopped robot.

        Example:
            >>> KernelStatus(1, False, 100).is_free, KernelStatus(1, True, 100).is_free
            (True, False)
            >>> KernelStatus(1, False, 100, 112).is_free  # an open jog session
            False
        """
        return not self.latched and self.drop_reason not in _JOG_OPEN

    def acknowledges_after(self, before: KernelStatus) -> bool:
        """Whether this status shows a stop the kernel counted since ``before``.

        Latched alone is not enough: a kernel latched before the press says so too. It counts
        every stop it receives, so its ``stop_epoch`` must have advanced.

        Example:
            >>> before = KernelStatus(4, True, 100)
            >>> KernelStatus(5, True, 100).acknowledges_after(before)  # its 1 Hz repeat
            False
            >>> KernelStatus(6, True, 101).acknowledges_after(before)
            True
        """
        return (
            self.received > before.received and self.latched and self.stop_epoch > before.stop_epoch
        )


class UnansweredReset:
    """What a reset did whose answer never came: released, still stopped, or unknown.

    A kernel can grant the reset while its answer is lost: DDS drops an answer to a client that
    the kernel's side has not connected to yet. Silence therefore never means "still stopped". Only
    a status that comes after the time ran out says anything; a live kernel sends one a second.

    One such status that says "released" is enough. "Still stopped" needs a second one: a kernel
    that was held up first sends the status that was due, and handles the waiting reset after it.
    A status whose count is not that of the kernel that was asked says nothing: a restarted kernel
    never got the reset, and starts unstopped in simulation. Neither does one from an open jog
    session: it is unstopped because somebody started to jog from the stop, not because of the
    reset. Take unknown for released: the robot may move.

    Example:
        >>> reset = UnansweredReset(KernelStatus(4, True, 101), KernelStatus(19, True, 101))
        >>> reset.by(KernelStatus(19, True, 101), 0.1) is None  # nothing new yet
        True
        >>> reset.by(KernelStatus(20, True, 101), 0.2) is None  # maybe from before the reset
        True
        >>> reset.by(KernelStatus(21, False, 101), 0.3)
        True
    """

    #: How long to wait for the statuses that tell, in seconds: they come one a second, but a
    #: kernel that was held up may send the second right behind the first, which does not count.
    WAIT_S: Final[float] = 4.0
    #: A kernel handles a waiting reset well within this time after its first status.
    _HANDLED_S: Final[float] = 0.5

    def __init__(self, asked: KernelStatus, timed_out: KernelStatus) -> None:
        """Start from the newest status at the request, and that when the time ran out."""
        self._asked = asked
        self._received = timed_out.received
        self._stopped_since_s: float | None = None

    def by(self, status: KernelStatus, now_s: float) -> bool | None:
        """``True`` released, ``False`` still stopped, ``None`` not known yet.

        Args:
            status: The newest status now.
            now_s: The time now on a steady clock, in seconds.
        """
        if status.received <= self._received:
            return None
        self._received = status.received
        if restarted_between(self._asked.stop_epoch, status.stop_epoch):
            return None
        if status.drop_reason in _JOG_OPEN:
            return None
        if not status.latched:
            # Unstopped before the reset too: this does not show that the reset ran, and a HAL or
            # runner that waits for its release may still be stopped.
            return True if self._asked.latched else None
        if self._stopped_since_s is None:
            self._stopped_since_s = now_s
        return False if now_s - self._stopped_since_s >= self._HANDLED_S else None


class StopAcknowledgement:
    """Whether the kernel acknowledged a stop published after this was made.

    The kernel publishes its status at once when it latches; already latched, it counts the
    stop and says so with its next 1 Hz status. Being subscribed to ``/openral/estop`` proves
    neither: a hung kernel is subscribed too.

    Example:
        >>> ack = StopAcknowledgement(KernelStatus(0, False, 0))  # nothing received yet
        >>> ack.by(KernelStatus(1, True, 100))  # a durable sample, maybe older than the stop
        False
        >>> ack.by(KernelStatus(2, True, 101))
        True
        >>> ack = StopAcknowledgement(KernelStatus(4, False, 900))
        >>> ack.by(KernelStatus(5, True, 100))  # restarted, its clock behind the old one's
        False
        >>> ack.by(KernelStatus(6, True, 101))
        True
    """

    def __init__(self, before: KernelStatus) -> None:
        """Start from the newest status known when the stop is published."""
        self._before = before

    def by(self, status: KernelStatus) -> bool:
        """Whether ``status``, the newest one now, shows a stop counted since ``before``."""
        if self._before.received == 0:  # the first status ever: it may predate the stop
            self._before = status
            return False
        counted = status.stop_epoch - self._before.stop_epoch
        if not 0 <= counted < _RESTARTED:
            # Another kernel, whose count starts at its own clock. It may be latched from its
            # start and not have this stop, so its status is the one to compare with.
            self._before = status
            return False
        return status.acknowledges_after(self._before)

    def by_release(self, stop_epoch: int, reason: str) -> bool:
        """Whether a ``/openral/estop_cleared`` shows a stop counted since, then released.

        Someone who repeats a stop must end here too: the latched status between the stop and
        a person's reset can be missed, and one more repeat would undo that reset. A grant
        that found nothing latched proves no stop (a restarted kernel answers so), and before
        any status there is nothing to compare with: neither ends it, so the stop goes on.

        Example:
            >>> ack = StopAcknowledgement(KernelStatus(4, False, 100))
            >>> ack.by_release(100, "estop_reset")  # granted before the stop
            False
            >>> ack.by_release(900, "not_latched")
            False
            >>> ack.by_release(101, "estop_reset")
            True
        """
        return (
            self._before.received > 0
            and stop_epoch > self._before.stop_epoch
            and reason != "not_latched"
        )
