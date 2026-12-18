"""``openral_core.estop_release``: a bad cooldown never disables the stale-release check."""

from __future__ import annotations

import math
import re
from pathlib import Path

import pytest
from openral_core.estop_release import DEFAULT_ESTOP_RESET_COOLDOWN_S, estop_release_is_stale


@pytest.mark.parametrize("cooldown_s", [-1.0, math.nan, math.inf * -1])
def test_a_bad_cooldown_falls_back_to_the_kernel_default(cooldown_s: float) -> None:
    assert estop_release_is_stale(10.0, 10.0 + DEFAULT_ESTOP_RESET_COOLDOWN_S / 2, cooldown_s)
    assert not estop_release_is_stale(10.0, 10.0 + DEFAULT_ESTOP_RESET_COOLDOWN_S, cooldown_s)


def test_zero_cooldown_honours_every_release() -> None:
    assert not estop_release_is_stale(10.0, 10.0, 0.0)


def test_the_default_matches_the_kernel() -> None:
    hpp = Path(__file__).resolve().parents[2] / (
        "cpp/openral_safety_kernel/include/openral_safety_kernel/lifecycle_kernel.hpp"
    )
    match = re.search(r"kDefaultEstopResetCooldownSec = ([0-9.]+);", hpp.read_text())
    assert match is not None
    assert float(match.group(1)) == DEFAULT_ESTOP_RESET_COOLDOWN_S
