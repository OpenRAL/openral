"""When a signal interrupts a stop source, and when it must not (``let_callbacks_finish``)."""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Iterator

import pytest
from openral_core import ros_signals

from tests.sim.safety._kernel_subprocess import isolated_domain_id

_SIGNALS = [signal.SIGINT, signal.SIGTERM, signal.SIGHUP]


@pytest.fixture(autouse=True)
def _as_a_terminal_starts_it() -> Iterator[None]:
    """Default handlers: a shell that starts pytest with ``&``, as CI does, ignores SIGINT."""
    before = {signum: signal.getsignal(signum) for signum in _SIGNALS}
    signal.signal(signal.SIGINT, signal.default_int_handler)
    signal.signal(signal.SIGTERM, signal.SIG_DFL)
    signal.signal(signal.SIGHUP, signal.SIG_DFL)
    yield
    for signum, handler in before.items():
        signal.signal(signum, handler)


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


@pytest.mark.parametrize("signum", _SIGNALS, ids=lambda s: s.name)
def test_a_signal_the_process_ignores_stays_ignored(signum: signal.Signals) -> None:
    """``nohup``, or a script's ``&``."""
    signal.signal(signum, signal.SIG_IGN)
    with ros_signals.let_callbacks_finish():
        assert signal.getsignal(signum) is signal.SIG_IGN
        signal.raise_signal(signum)
    assert signal.getsignal(signum) is signal.SIG_IGN


def test_a_signal_interrupts_a_node_that_hangs(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ros_signals, "_HUNG_S", 0.0)
    with ros_signals.let_callbacks_finish() as rclpy_handles_signals:
        rclpy_handles_signals()
        signal.raise_signal(signal.SIGTERM)
        with pytest.raises(KeyboardInterrupt):
            signal.raise_signal(signal.SIGTERM)


def test_a_second_signal_right_behind_does_not_interrupt_the_stop_of_a_node_that_hung(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(ros_signals, "_HUNG_S", 0.2)
    with ros_signals.let_callbacks_finish() as rclpy_handles_signals:
        rclpy_handles_signals()
        signal.raise_signal(signal.SIGTERM)
        time.sleep(0.3)
        with pytest.raises(KeyboardInterrupt):
            signal.raise_signal(signal.SIGINT)
        try:
            signal.raise_signal(signal.SIGTERM)  # a wrapper passing Ctrl+C on
        except KeyboardInterrupt:  # uncaught, it would end pytest
            pytest.fail("the second signal interrupted again")


@pytest.mark.parametrize("closes", ["while it waits", "while it sets up the wait"])
def test_a_node_without_timers_ends_when_its_context_closes(closes: str) -> None:
    """On a signal rclpy wakes the executor first and closes the context after that. One that
    was quick to wait again was never woken: 31 of 240 nodes on a loaded machine."""
    rclpy = pytest.importorskip("rclpy")

    class Context(rclpy.Context):  # type: ignore[misc, name-defined]  # reason: rclpy ships no stubs
        """Closes, as on a signal, without waking anybody: after ``ok`` said yes, if asked."""

        close_next = False

        def ok(self) -> bool:
            answer: bool = super().ok()
            if answer and self.close_next:
                self.handle.shutdown()
            return answer

    context = Context()
    context.init(domain_id=isolated_domain_id())
    node = rclpy.create_node("no_timers", context=context)
    returned = threading.Event()

    def spin() -> None:
        ros_signals.spin_until_signal(node)
        returned.set()

    spinning = threading.Thread(target=spin, daemon=True)
    context.close_next = closes == "while it sets up the wait"
    spinning.start()
    if not context.close_next:
        time.sleep(0.5)
        assert spinning.is_alive()
        context.handle.shutdown()
    assert returned.wait(10.0), "it goes on waiting, or raised"
    spinning.join()
    node.destroy_node()


def test_a_failed_start_of_the_signal_thread_keeps_the_earlier_wakeup_descriptor() -> None:
    """No descriptor left for the pipe: whoever listened for signals before still hears them."""
    code = """
import os, resource, signal
from openral_core.ros_signals import wake_on_signal
_, earlier = os.pipe()
os.set_blocking(earlier, False)
signal.set_wakeup_fd(earlier)
_, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
resource.setrlimit(resource.RLIMIT_NOFILE, (earlier + 1, hard))
try:
    with wake_on_signal(lambda: None):
        raise SystemExit("a pipe was still to be had")
except OSError:
    pass
assert signal.set_wakeup_fd(-1) == earlier
"""
    done = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=60, check=False
    )
    assert done.returncode == 0, done.stderr


def test_the_signal_thread_gives_the_earlier_wakeup_descriptor_back() -> None:
    heard, earlier = os.pipe()
    os.set_blocking(earlier, False)
    before = signal.set_wakeup_fd(earlier)
    try:
        with ros_signals.wake_on_signal(lambda: None):
            pass
        assert signal.set_wakeup_fd(before) == earlier
    finally:
        signal.set_wakeup_fd(before)
        os.close(heard)
        os.close(earlier)


def test_a_terminal_that_closes_while_the_signal_thread_starts_still_ends_the_process() -> None:
    code = """
import os, signal, threading
from openral_core.ros_signals import hangup_as_terminate
start = threading.Thread.start
def closed_meanwhile(self):
    os.kill(os.getpid(), signal.SIGHUP)
    start(self)
threading.Thread.start = closed_meanwhile
signal.signal(signal.SIGHUP, signal.SIG_DFL)
hangup_as_terminate()
signal.pause()
"""
    done = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, timeout=20, check=False
    )
    assert done.returncode in (-signal.SIGHUP, -signal.SIGTERM), done.stderr
