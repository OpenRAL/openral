"""The kernel's shortest reset cooldown is not shorter than any period at which a stop repeats.

An E-stop source sends an unconfirmed stop again every period, and each copy the kernel hears
restarts the cooldown. A cooldown shorter than that would accept a reset between two copies,
and the next copy would stop the robot again. That the kernel refuses a shorter one is pinned
in ``test_lifecycle_kernel.cpp``.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

_REPO = Path(__file__).resolve().parents[2]


def _constant(path: str, name: str) -> float:
    found = re.search(rf"\b{name}(?:: Final\[float\])? = ([\d.]+)", (_REPO / path).read_text())
    assert found is not None, f"{name} is not in {path}"
    return float(found[1])


@pytest.mark.parametrize(
    ("path", "name"),
    [
        (
            "packages/openral_safety_watchdog/openral_safety_watchdog/stop_repeater.py",
            "REPEAT_PERIOD_S",
        ),
        ("python/core/src/openral_core/stop_epoch.py", "STOP_HELD_PERIOD_S"),
    ],
)
def test_the_shortest_cooldown_outlasts_a_repeat(path: str, name: str) -> None:
    kernel = "cpp/openral_safety_kernel/src/lifecycle_kernel.cpp"
    assert _constant(kernel, "kMinEstopResetCooldownS") >= _constant(path, name)
