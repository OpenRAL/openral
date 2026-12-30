"""Get a stop out of a process that a signal is ending."""

from __future__ import annotations

import os
import signal
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from types import FrameType
from typing import Any, Final

__all__ = [
    "SIGNAL_BURST_S",
    "hangup_as_terminate",
    "let_callbacks_finish",
    "one_interrupt_per_burst",
    "spin_until_signal",
    "stop_through_signals",
    "wake_on_signal",
]

#: Signals this soon after the one that interrupted are the same wish to end: a wrapper passing
#: Ctrl+C on next to the terminal, or SIGINT followed by SIGTERM.
SIGNAL_BURST_S: Final[float] = 1.0
#: What ``signal.getsignal`` returns; ``None`` is a handler that Python did not install.
_Handler = Callable[[int, FrameType | None], object] | int | signal.Handlers
_HELD: Final = (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)
#: A node still there this long after its first signal hangs: then a signal interrupts it.
_HUNG_S: Final[float] = 10.0
#: How long a signal can go unnoticed, see ``spin_until_signal``.
_LOOK_AGAIN_S: Final[float] = 0.2


@contextmanager
def _handled_by(handler: Callable[[int, object], None]) -> Iterator[Callable[[], None]]:
    """Put ``handler`` on the three signals; yields what puts the earlier ones back."""
    before: dict[signal.Signals, _Handler] = {}

    def give_back() -> None:
        while before:
            signum, earlier = before.popitem()
            signal.signal(signum, earlier)

    try:
        for signum in _HELD:
            earlier = signal.getsignal(signum)
            if earlier is not None and earlier != signal.SIG_IGN:
                before[signum] = earlier
                signal.signal(signum, handler)
        yield give_back
    finally:
        give_back()


@contextmanager
def let_callbacks_finish(
    hangs: Callable[[], bool] = lambda: False,
) -> Iterator[Callable[[], None]]:
    """Let SIGINT, SIGTERM and SIGHUP end a stop source's ``rclpy.spin``, but no callback of it.

    Python's own handler raises ``KeyboardInterrupt`` wherever the node happens to be. In the
    callback that sends a stop, before the stop is noted, that loses it without a word. Here a
    signal raises nothing once rclpy handles signals: rclpy closes the ROS context, which ends
    ``spin`` after the running callback. Before that, a signal raises ``KeyboardInterrupt`` and
    so ends the start-up; and once more 10 s after the first signal, when something must be
    hanging. The 10 s then begin again.

    Enter it before ``rclpy.init()``. A signal the process was started to ignore (``nohup``)
    stays ignored. Main thread only.

    Args:
        hangs: Whether the running callback hangs, asked in the handler: then a signal also
            raises before the 10 s are over. It must take no lock.

    Yields:
        Call it right after ``rclpy.init()``.

    Example:
        >>> with let_callbacks_finish() as rclpy_handles_signals:
        ...     rclpy_handles_signals()  # after rclpy.init()
    """
    initialised = False
    first_at: float | None = None

    def note(_signum: int, _frame: object) -> None:
        nonlocal first_at
        now = time.monotonic()
        first_at = now if first_at is None else first_at
        if not initialised or now - first_at > _HUNG_S or hangs():
            first_at = now  # the next signal must not cut off the stop that follows
            raise KeyboardInterrupt

    def rclpy_handles_signals() -> None:
        nonlocal initialised
        initialised = True

    with _handled_by(note):
        yield rclpy_handles_signals


@contextmanager
def one_interrupt_per_burst(
    on_signal: Callable[[], None] = lambda: None,
) -> Iterator[Callable[[], None]]:
    """Make SIGINT, SIGTERM and SIGHUP raise one ``KeyboardInterrupt``, however many arrive.

    For a command that must still send a stop when it is interrupted: the signals of the next
    ``SIGNAL_BURST_S`` are ignored, so none lands between the first and
    ``stop_through_signals``. Enter it before ``rclpy.init()``. rclpy then puts these handlers
    back when its own are removed, instead of the default that kills the process. A signal the
    process was started to ignore (``nohup``) stays ignored. Main thread only.

    Args:
        on_signal: Called in the handler on every signal, before the interrupt is raised: a
            callback may swallow the interrupt, but not what this noted. It must not block.

    Yields:
        Puts the earlier handlers back, as leaving the block does: call it once the stop is
        out, so that the next signal ends the process at once.

    Example:
        >>> with one_interrupt_per_burst():
        ...     pass
    """
    raised_at = -SIGNAL_BURST_S

    def interrupt(_signum: int, _frame: object) -> None:
        nonlocal raised_at
        on_signal()
        now = time.monotonic()
        if now - raised_at >= SIGNAL_BURST_S:
            raised_at = now
            raise KeyboardInterrupt

    with _handled_by(interrupt) as give_back:
        yield give_back


def spin_until_signal(node: Any) -> None:  # noqa: ANN401  # reason: rclpy ships no stubs
    """``rclpy.spin(node)`` that always ends after a signal, whatever the node is doing.

    On a signal rclpy wakes its executors first and closes the context after that. An executor
    that looks in between finds the context open and waits again, for ever if the node has no
    timer: 1 of 10 nodes on a loaded machine needed a second signal. This one looks again every
    ``_LOOK_AGAIN_S``. A stop source uses it with ``let_callbacks_finish``.

    Args:
        node: The ``rclpy`` node, on an initialised context.

    Example:
        >>> spin_until_signal(node)  # doctest: +SKIP
    """
    from rclpy.executors import (  # noqa: PLC0415  # reason: core stays importable without ROS
        ExternalShutdownException,
        SingleThreadedExecutor,
    )
    from rclpy.impl.implementation_singleton import (  # noqa: PLC0415  # reason: as above
        rclpy_implementation,
    )

    executor = SingleThreadedExecutor(context=node.context)
    executor.add_node(node)
    try:
        while node.context.ok():
            try:
                executor.spin_once(timeout_sec=_LOOK_AGAIN_S)
            # The context closed while the executor waited, or while it set up the wait.
            except (ExternalShutdownException, rclpy_implementation.RCLError):
                if node.context.ok():
                    raise
    finally:
        executor.remove_node(node)


def hangup_as_terminate() -> None:
    """Make a closed terminal (SIGHUP) end this process as SIGTERM does, not kill it at once.

    rclpy handles SIGINT and SIGTERM only. A Python handler alone would not do: it runs once the
    ROS wait returns, which can be never. So a thread hears of the signal through
    ``signal.set_wakeup_fd``, which this takes for the process, and passes it on. Main thread
    only, before ``rclpy.init()``. ``nohup`` keeps its meaning.

    Example:
        >>> hangup_as_terminate()  # doctest: +SKIP
    """
    if signal.getsignal(signal.SIGHUP) is not signal.SIG_DFL:
        return

    def pass_on(signum: int) -> None:
        if signum == signal.SIGHUP:
            os.kill(os.getpid(), signal.SIGTERM)

    _hear_signals(pass_on)
    signal.signal(signal.SIGHUP, lambda *_: None)  # last: until it is heard, it must still kill


@contextmanager
def wake_on_signal(wake: Callable[[], None]) -> Iterator[None]:
    """Call ``wake`` from a thread of its own on every SIGINT, SIGTERM and SIGHUP.

    For a process that runs rclpy **without** its signal handlers
    (``SignalHandlerOptions.NO``), because those close every ROS context at once and what is
    published after that goes nowhere. A Python handler (``one_interrupt_per_burst``) then ends
    the spin, but runs only once the ROS wait returns: ``wake`` must see to that. Takes
    ``signal.set_wakeup_fd`` for the process, so not together with ``hangup_as_terminate``.
    Main thread only.

    Leaving the block ends the thread. Else it would keep ``wake``, and so the executor and the
    ROS context, until the process exits. The DDS library is then unloaded under its running
    threads, which can end the process with a segmentation fault.

    Args:
        wake: Ends the wait, from another thread. An executor's ``wake`` does.

    Example:
        >>> with wake_on_signal(lambda: None):
        ...     pass
    """

    def heard(signum: int) -> None:
        if signum in _HELD:
            wake()

    listener, wakeup, before = _hear_signals(heard)
    try:
        yield
    finally:
        signal.set_wakeup_fd(before)
        os.close(wakeup)
        listener.join()


def _hear_signals(on_signal: Callable[[int], None]) -> tuple[threading.Thread, int, int]:
    """Call ``on_signal`` from a daemon thread for every signal that has a Python handler.

    Takes ``signal.set_wakeup_fd`` last, so that a failure leaves the earlier one in place.

    Returns:
        The thread, the descriptor that ends it when closed, and the wakeup fd from before.
    """
    heard, wakeup = os.pipe()
    os.set_blocking(wakeup, False)

    def listen() -> None:
        while signums := os.read(heard, 64):
            for signum in signums:
                on_signal(signum)
        os.close(heard)

    listener = threading.Thread(target=listen, name="signals", daemon=True)
    try:
        listener.start()
    except RuntimeError:  # the system has no thread left
        os.close(heard)
        os.close(wakeup)
        raise
    try:
        before = signal.set_wakeup_fd(wakeup, warn_on_full_buffer=False)
    except ValueError:  # not the main thread
        os.close(wakeup)  # ends the listener
        raise
    return listener, wakeup, before


def stop_through_signals(stop: Callable[[], None]) -> None:
    """Run ``stop`` to its end, whatever SIGINT, SIGTERM or SIGHUP arrives meanwhile.

    rclpy closes every ROS context of the process on a signal, from a thread of its own. After
    Ctrl+C, ``KeyboardInterrupt`` can therefore run before that happened: a context that still
    reads as usable then closes in the middle of the stop, and rclpy drops what is published on
    it without an error. ``stop`` runs once that thread has ended, so there ``context.ok()`` is
    final and a new context stays open. Signals are ignored until it returns, so ``stop`` must
    be bounded in time. rclpy's own handlers stay removed: the caller is ending.

    Removing them puts back what was there before ``rclpy.init()``. For SIGTERM that is the
    default, which kills, until this function holds the signal some microseconds later;
    ``one_interrupt_per_burst`` and ``let_callbacks_finish`` shorten that gap: rclpy itself sets
    the default for a moment before it puts a handler back. Only a process without rclpy's
    handlers (``SignalHandlerOptions.NO``, as the HAL node) has no such gap. **Off the main
    thread** Python allows no handlers: no signal is held, and with rclpy's handling gone for
    the whole process a SIGTERM kills it.

    Args:
        stop: Sends the stop, and waits for its confirmation for a limited time.

    Example:
        >>> stop_through_signals(lambda: print("stopped"))  # doctest: +SKIP
        stopped
    """
    held = _HELD if threading.current_thread() is threading.main_thread() else ()
    before: dict[signal.Signals, _Handler | None] = {}
    while True:
        try:
            from rclpy.signals import (  # noqa: PLC0415  # reason: core stays importable without ROS
                SignalHandlerOptions,
                get_current_signal_handlers_options,
                uninstall_signal_handlers,
            )

            # Even with none installed it sets the default for a moment, and a signal then kills.
            if get_current_signal_handlers_options() != SignalHandlerOptions.NO:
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
