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

Refusals fail safe. A stop this node received that the kernel never counted (the kernel was
down, or lost that message) leaves this node one count ahead of every later release: it stays
latched until it is restarted. A kernel restarted after the wall clock stepped back counts
below what this node knows: restart this node too.

The same count tells whoever publishes a stop whether the kernel acted on it
(``StopAcknowledgement``): the dashboard's E-STOP, ``openral jog start``, and the sources that
repeat a stop until the kernel has it (deadman watchdog, hardware pendant, human forwarder).
"""

from __future__ import annotations

from typing import NamedTuple

__all__ = ["KernelStatus", "StopAcknowledgement", "StopEpochGate"]


class StopEpochGate:
    """One latching node's view of the kernel's stop count. Not thread-safe; use one lock.

    Example:
        >>> gate = StopEpochGate()
        >>> gate.note_status(latched=False, stop_epoch=100)  # the kernel, running
        False
        >>> gate.note_stop()  # stop 101 reaches this node
        >>> gate.note_status(latched=True, stop_epoch=101)  # the kernel's latch for it
        True
        >>> gate.accept_release(101)  # granted after stop 101: covers it
        True
        >>> gate.note_stop()  # stop 102 reaches this node...
        >>> gate.accept_release(101)  # ...so a late copy of the old release is refused
        False
        >>> gate.accept_release(102)
        True
        >>> gate.note_stop()  # stop 103 overtakes the kernel's older unlatched status...
        >>> gate.note_status(latched=False, stop_epoch=102)
        False
        >>> gate.accept_release(102)  # ...so the release it went out with is still refused
        False
    """

    def __init__(self) -> None:
        """Start knowing no epoch: a release is honoured until a stop arrives."""
        self._released_through = 0  # every stop up to this epoch is known released
        self._stops_since = 0  # /openral/estop messages received since then
        self._status_floor = 0  # the newest epoch a latched kernel status named
        self._honoured = 0  # the epoch of the last release honoured

    @property
    def floor(self) -> int:
        """The lowest ``stop_epoch`` a release must carry to be honoured now."""
        return max(self._released_through + self._stops_since, self._status_floor)

    def note_stop(self) -> None:
        """Record one ``/openral/estop`` message this node received."""
        self._stops_since += 1

    def note_status(self, *, latched: bool, stop_epoch: int) -> bool:
        """Record a kernel ``SafetyStatus``; ``True`` when this node must latch for it.

        A status without the field (``stop_epoch`` 0) changes nothing. An unlatched status
        moves the base forward only while no stop received here is unreleased: the status may
        predate a stop that reached this node first.
        """
        if stop_epoch <= 0:
            return False
        if latched:
            self._status_floor = max(self._status_floor, stop_epoch)
            return stop_epoch > self._honoured
        if self._stops_since == 0:
            self._advance(stop_epoch)
        return False

    def accept_release(self, stop_epoch: int) -> bool:
        """Whether to honour a release granted at ``stop_epoch``; records it when honoured."""
        if stop_epoch < self.floor:
            return False
        self._honoured = max(self._honoured, stop_epoch)
        self._advance(stop_epoch)
        return True

    def _advance(self, stop_epoch: int) -> None:
        if stop_epoch > self._released_through:
            self._released_through = stop_epoch
            self._stops_since = 0


class KernelStatus(NamedTuple):
    """The part of a ``/openral/safety_status`` that acknowledges an E-STOP."""

    received: int  # how many statuses came so far, this one included
    latched: bool
    stop_epoch: int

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
        if status.stop_epoch < self._before.stop_epoch:
            # A count never goes down while a kernel runs: this one restarted, with an earlier
            # clock. Its status may predate the stop too, so it is the one to compare with.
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
