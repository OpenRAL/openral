"""A sim scene whose sidecar refuses ``reset`` (process-boundary double, CLAUDE.md §1.11).

The Isaac sidecar refuses a reset its robot cannot hold (``check_reset_hold``, openral#840)
and the HAL sees the refusal as an exception from ``env.reset``. ``refusing_resets`` makes a
real in-process env answer its resets that way, so a test drives the HAL's refusal path on
a real scene without booting Isaac. Production code never imports it.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any


@contextmanager
def refusing_resets(env: Any, error: Exception) -> Iterator[list[int | None]]:
    """While inside, ``env.reset`` records its seed and raises ``error``; yields the seeds."""
    seeds: list[int | None] = []
    real_reset = env.reset

    def _refuse(*args: Any, seed: int | None = None, **kwargs: Any) -> Any:
        seeds.append(seed)
        raise error

    env.reset = _refuse
    try:
        yield seeds
    finally:
        env.reset = real_reset
