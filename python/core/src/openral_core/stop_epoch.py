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

Refusals fail safe. A stop this node received that the kernel never counted (the kernel
was down) keeps this node latched; E-STOP then Release recovers, because the kernel counts
that stop and its release covers both. A kernel restarted after the wall clock stepped back
counts below what this node knows: restart this node too.
"""

from __future__ import annotations

__all__ = ["StopEpochGate"]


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

        A status without the field (``stop_epoch`` 0) changes nothing.
        """
        if stop_epoch <= 0:
            return False
        if latched:
            self._status_floor = max(self._status_floor, stop_epoch)
            return stop_epoch > self._honoured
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
