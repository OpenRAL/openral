"""When a node that latches on ``/openral/estop`` may honour ``/openral/estop_cleared``.

The safety kernel accepts ``/openral/estop_reset`` only once ``estop_reset_cooldown_s`` has
passed since its last E-stop, and every ``/openral/estop`` message restarts that cooldown.
A HAL or runner that sees ``/openral/estop_cleared`` sooner than that after its own last
``/openral/estop`` is therefore holding a release the kernel could not have granted after
that stop: a stale one, sent before the stop and delivered after it. DDS does not order the
two topics against each other, because they come from different publishers. Such a release
is refused, so the node stays latched. A release refused by mistake (the stop reached this
node late) is retried by the operator once the cooldown passes (#847 review).
"""

from __future__ import annotations

import math

__all__ = ["DEFAULT_ESTOP_RESET_COOLDOWN_S", "estop_release_is_stale"]

#: The kernel's default ``estop_reset_cooldown_s`` (``kDefaultEstopResetCooldownSec``).
DEFAULT_ESTOP_RESET_COOLDOWN_S = 0.5


def estop_release_is_stale(last_estop_at: float | None, now: float, cooldown_s: float) -> bool:
    """Whether a release seen at ``now`` comes too soon after the stop seen at ``last_estop_at``.

    Times are one monotonic clock's seconds. A ``cooldown_s`` that is negative or not finite
    falls back to the kernel default: a bad value never disables the check.

    Example:
        >>> estop_release_is_stale(10.0, 10.2, 0.5)
        True
        >>> estop_release_is_stale(10.0, 10.6, 0.5)
        False
        >>> estop_release_is_stale(None, 10.0, 0.5)
        False
    """
    if last_estop_at is None:
        return False
    if not math.isfinite(cooldown_s) or cooldown_s < 0.0:
        cooldown_s = DEFAULT_ESTOP_RESET_COOLDOWN_S
    return now - last_estop_at < cooldown_s
