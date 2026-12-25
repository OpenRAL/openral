"""When a signal interrupts a stop source, and when it must not (``let_callbacks_finish``)."""

from __future__ import annotations

import signal

import pytest
from openral_core import ros_signals

_SIGNALS = [signal.SIGINT, signal.SIGTERM, signal.SIGHUP]


@pytest.mark.parametrize("signum", _SIGNALS, ids=lambda s: s.name)
def test_a_signal_interrupts_only_before_rclpy_handles_it(signum: signal.Signals) -> None:
    before = signal.getsignal(signum)
    with ros_signals.let_callbacks_finish() as rclpy_handles_signals:
        with pytest.raises(KeyboardInterrupt):
            signal.raise_signal(signum)
        rclpy_handles_signals()
        signal.raise_signal(signum)
        signal.raise_signal(signum)
    assert signal.getsignal(signum) == before


def test_a_signal_interrupts_a_node_that_hangs(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ros_signals, "_HUNG_S", 0.0)
    with ros_signals.let_callbacks_finish() as rclpy_handles_signals:
        rclpy_handles_signals()
        signal.raise_signal(signal.SIGTERM)
        with pytest.raises(KeyboardInterrupt):
            signal.raise_signal(signal.SIGTERM)
