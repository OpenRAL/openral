"""Get a stop out of a process that a signal is ending."""

from __future__ import annotations

import signal
import threading
from collections.abc import Callable
from typing import Any

__all__ = ["stop_through_signals"]


def stop_through_signals(stop: Callable[[], None]) -> None:
    """Run ``stop`` to its end, whatever SIGINT, SIGTERM or SIGHUP arrives meanwhile.

    rclpy closes every ROS context of the process on a signal, from a thread of its own. After
    Ctrl+C, ``KeyboardInterrupt`` can therefore run before that happened: a context that still
    reads as usable then closes in the middle of the stop, and rclpy drops what is published on
    it without an error. ``stop`` runs once that thread has ended, so there ``context.ok()`` is
    final and a new context stays open. Signals are ignored until it returns, so ``stop`` must
    be bounded in time. rclpy's own handlers stay removed: the caller is ending. Off the main
    thread Python allows no handlers, and only the part about ROS holds.

    Args:
        stop: Sends the stop, and waits for its confirmation for a limited time.

    Example:
        >>> stop_through_signals(lambda: print("stopped"))  # doctest: +SKIP
        stopped
    """
    main = threading.current_thread() is threading.main_thread()
    held = (signal.SIGINT, signal.SIGTERM, signal.SIGHUP) if main else ()
    before: dict[signal.Signals, Any] = {}
    while True:
        try:
            from rclpy.signals import (  # noqa: PLC0415  # reason: core stays importable without ROS
                uninstall_signal_handlers,
            )

            uninstall_signal_handlers()  # joins rclpy's signal thread
            for signum in held:
                before.setdefault(signum, signal.getsignal(signum))
                signal.signal(signum, lambda *_: None)
            break
        except KeyboardInterrupt:  # a second Ctrl+C before they were held: start over
            continue
    try:
        stop()
    finally:
        for signum, handler in before.items():
            signal.signal(signum, signal.SIG_DFL if handler is None else handler)
