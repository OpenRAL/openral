"""The hold a stop puts on the reasoner until its operator speaks again.

An e-stop aborts the running skill, and the operator's reset un-latches the kernel, the HAL
and the runner. Nothing in that sequence says "carry on": the operator may still have a hand
in the cell. So a stop arms this hold, and only an operator prompt that arrives once the
kernel is running again (not latched, no operator jog open) releases it. The mission stays
in memory; ``ReasonerCore`` sends nothing while the hold stands.

A restarted reasoner cannot know what it missed, and a restarted kernel counts stops from a
new base, so an unfinished mission it restores is held too.

Pure (no rclpy) and not thread-safe: the node feeds it from its executor thread.
"""

from __future__ import annotations

__all__ = ["NOT_LATCHED_RELEASE", "OperatorHold"]

#: ``EstopCleared.reason`` of a reset that found nothing latched: it released no stop.
NOT_LATCHED_RELEASE = "not_latched"


class OperatorHold:
    """Whether the reasoner must wait for its operator after a stop.

    Example:
        >>> hold = OperatorHold()
        >>> hold.note_status(latched=True, jogging=False, stop_epoch=101)  # a stop
        True
        >>> hold.release()  # a prompt while the kernel is latched resumes nothing
        False
        >>> hold.note_status(latched=False, jogging=False, stop_epoch=101)  # reset
        False
        >>> hold.held
        True
        >>> hold.release()  # the operator's next prompt
        True
        >>> hold.held
        False
    """

    def __init__(self) -> None:
        """Start free: nothing is held until a stop is seen."""
        self._held = False
        self._blocked = False  # kernel latched, or an operator jog is open
        self._epoch = 0  # newest kernel stop count seen (0: none yet)
        self._generation = 0

    @property
    def held(self) -> bool:
        """True from a stop until the operator's first prompt after the release."""
        return self._held

    @property
    def releasable(self) -> bool:
        """True while held with the kernel running again: only the operator is missing."""
        return self._held and not self._blocked

    @property
    def blocked(self) -> bool:
        """True while the kernel is latched or an operator jog is open."""
        return self._blocked

    @property
    def generation(self) -> int:
        """Moves on every stop and every release: a plan from another generation is stale."""
        return self._generation

    def arm(self) -> None:
        """Hold now: a stop, or an unfinished mission after a restart or a deactivation."""
        self._held = True
        self._generation += 1

    def note_status(self, *, latched: bool, jogging: bool, stop_epoch: int) -> bool:
        """Record a kernel ``SafetyStatus``; ``True`` when it reported a new stop.

        A stop count that moved is a stop even when this status is not latched: the stop
        and its reset both happened between two statuses. The first count seen is only the
        baseline. An open jog seen while nothing is held is a stop too: it only opens from one.
        """
        newer = stop_epoch > self._epoch
        stopped = (latched and newer) or (newer and self._epoch > 0)
        stopped = stopped or ((latched or jogging) and not self._held)
        self._epoch = max(self._epoch, stop_epoch)
        self._blocked = latched or jogging
        if stopped:
            self.arm()
        return stopped

    def note_release(self, *, stop_epoch: int, reason: str) -> bool:
        """Record an accepted ``EstopCleared``; ``True`` when it covers a stop not seen before.

        ``/openral/estop_cleared`` and ``/openral/safety_status`` are separate topics, so a
        release can arrive first, or after the prompt that already released its stop.
        """
        unseen = stop_epoch > self._epoch or stop_epoch <= 0
        if self._epoch == 0 and reason == NOT_LATCHED_RELEASE:
            unseen = False
        self._epoch = max(self._epoch, stop_epoch)
        if unseen:
            self.arm()
        return unseen

    def release(self) -> bool:
        """The operator spoke; ``True`` when that ends the hold."""
        if not self.releasable:
            return False
        self._held = False
        self._generation += 1
        return True
