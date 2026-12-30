# SPDX-License-Identifier: Apache-2.0
"""When ``tools/wait_for_free_kernel.py`` lets a deploy start its robot's driver.

The wait with the real kernel and launch: ``tests/integration/test_start_waits_for_reset_live.py``.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any

import pytest
from openral_core.stop_epoch import KernelStatus

_NOW_NS = 1_800_000_000 * 10**9


def _tool() -> Any:
    path = Path(__file__).resolve().parents[2] / "tools" / "wait_for_free_kernel.py"
    spec = importlib.util.spec_from_file_location("wait_for_free_kernel", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize(
    ("latched", "drop_reason", "age_s", "why"),
    [
        (False, 255, 0.0, None),
        (False, 255, 2.9, None),
        (True, 100, 0.0, "stopped by external_estop: 'the deadman exited -11'"),
        (False, 255, 3.1, "does not report"),  # hung or dead: what it last said is worth nothing
        (True, 100, 3.1, "does not report"),
        (False, 255, -0.5, "does not report"),  # the clock was set back: the next one tells
        (False, 112, 0.0, "jogs"),  # an open jog session is no reset
        (False, 113, 0.0, "jogs"),
    ],
)
def test_the_driver_starts_only_when_a_live_kernel_is_not_stopped(
    latched: bool, drop_reason: int, age_s: float, why: str | None
) -> None:
    tool = _tool()
    heard = tool.Heard(
        KernelStatus(1, latched, 100, drop_reason),
        "external_estop: 'the deadman exited -11'",
        _NOW_NS - round(age_s * 1e9),
    )
    held = tool.held_back_by(heard, _NOW_NS)
    assert held is None if why is None else why in held


def test_a_kernel_that_was_never_heard_counts_as_stopped() -> None:
    assert "counts as stopped" in _tool().held_back_by(None, _NOW_NS)
