"""Spin an rclpy executor on a worker thread without a teardown traceback.

rclpy's SIGINT handler shuts the context down first. An executor thread already past
its shutdown check then builds its next wait set on the dead context and raises
``ExternalShutdownException`` (or ``RCLError: ... context is not valid``) out of
``executor.spin`` — on a ``threading.Thread`` that prints a traceback on every Ctrl-C
(the Isaac ``deploy sim`` teardown, 2026-10-04). A subscription take racing the shutdown
raises a bare ``RuntimeError`` ("Unable to convert call argument '0' to Python object",
the segmenter, 2026-10-04); ``RCLError`` and ``InvalidHandle`` are ``RuntimeError``
subclasses. That is teardown, not a fault.

``multi_threaded_executor`` is the executor to spin on more than one thread: rclpy's own
one busy-loops under Fast DDS, the middleware of a host that sets none.
"""

from __future__ import annotations

import weakref
from typing import Any
from weakref import WeakKeyDictionary

__all__ = ["multi_threaded_executor", "spin_executor_until_shutdown", "spin_node_until_shutdown"]


def multi_threaded_executor(num_threads: int) -> Any:  # reason: rclpy executor is untyped
    """An rclpy ``MultiThreadedExecutor`` that does not busy-loop under Fast DDS.

    A subscription whose callback is queued leaves the wait set, but its QoS event handlers
    stay in it. Under ``rmw_fastrtps_cpp`` these share the reader's status condition, which
    its unread message keeps set: each wait returns at once with nothing ready, thousands of
    times a second, holding the GIL the queued callback needs to take the message. So an
    event handler waits until its subscription's callback has taken the message; the event
    itself is kept by the middleware.

    Example:
        >>> import pytest
        >>> _ = pytest.importorskip("rclpy")
        >>> from openral_observability.rclpy_spin import multi_threaded_executor
        >>> callable(multi_threaded_executor)
        True
    """
    from rclpy.event_handler import EventHandler
    from rclpy.executors import MultiThreadedExecutor

    class _Executor(MultiThreadedExecutor):  # type: ignore[misc]  # reason: rclpy is untyped
        def __init__(self) -> None:
            # reason for Any: rclpy's Subscription is untyped
            self._reader_of: WeakKeyDictionary[object, weakref.ref[Any] | None] = (
                WeakKeyDictionary()
            )
            super().__init__(num_threads=num_threads)

        def can_execute(self, entity: object) -> bool:
            if not super().can_execute(entity):
                return False
            if not isinstance(entity, EventHandler):
                return True
            if entity not in self._reader_of:  # None: a publisher's
                self._reader_of[entity] = next(
                    (
                        weakref.ref(subscription)
                        for node in self.get_nodes()
                        for subscription in node.subscriptions
                        if entity in subscription.event_handlers
                    ),
                    None,
                )
            reader = self._reader_of[entity]
            subscription = reader() if reader is not None else None
            return subscription is None or not subscription._executor_event

    return _Executor()


def spin_executor_until_shutdown(executor: Any) -> None:  # reason: rclpy executor is untyped
    """``executor.spin()`` until a signal-driven shutdown, which ends it quietly.

    ``ExternalShutdownException``, ``KeyboardInterrupt`` and a ``RuntimeError`` (which
    covers ``RCLError`` / ``InvalidHandle``) raised after the context went down all
    return normally. A ``RuntimeError`` with the context still up is a real error and
    propagates; so does everything else.

    Meant as ``threading.Thread(target=spin_executor_until_shutdown, args=(executor,))``.
    Same contract as ``openral_hal.lifecycle.spin_until_shutdown`` (a node) and
    ``openral_rskill_ros.compose.spin_until_shutdown`` (an executor); kept per layer,
    this one in the lowest layer so the runner and the dashboard can share it.
    """
    import rclpy
    from rclpy.executors import ExternalShutdownException

    try:
        executor.spin()
    except RuntimeError:
        if rclpy.ok():
            raise
    except (KeyboardInterrupt, ExternalShutdownException):
        pass


def spin_node_until_shutdown(node: Any) -> None:  # reason: rclpy Node is untyped
    """``rclpy.spin(node)`` with the same quiet-teardown contract as the executor form.

    Spins ``node`` on a private ``SingleThreadedExecutor`` through
    ``spin_executor_until_shutdown``; the caller still destroys the node and calls
    ``rclpy.try_shutdown()``.
    """
    from rclpy.executors import SingleThreadedExecutor

    executor = SingleThreadedExecutor()
    executor.add_node(node)
    try:
        spin_executor_until_shutdown(executor)
    finally:
        executor.shutdown()
