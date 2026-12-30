"""Stand-in action servers at the ROS graph boundary.

Real ``rclpy.action.ActionServer`` instances of the real IDL types, answering
the way the wrapped servers do (accept, succeed with an empty result) without
the processes behind them: the OpenRAL runner's ``/openral/execute_rskill`` and
Nav2's ``/navigate_to_pose``. Tests hold the returned server and ``destroy()``
it. Lives under ``tests/integration/fakes/`` per CLAUDE.md §1.11 — production
code never imports it.
"""

from __future__ import annotations

from typing import Any


def execute_rskill_server(node: Any, received: list[Any] | None = None) -> Any:
    """Serve ``/openral/execute_rskill``; record each accepted goal in ``received``."""
    from openral_msgs.action import ExecuteRskill
    from rclpy.action import ActionServer
    from rclpy.action.server import GoalResponse

    def _goal(goal: Any) -> Any:
        if received is not None:
            received.append(goal)
        return GoalResponse.ACCEPT

    def _execute(handle: Any) -> Any:
        handle.succeed()
        return ExecuteRskill.Result()

    return ActionServer(
        node, ExecuteRskill, "/openral/execute_rskill", _execute, goal_callback=_goal
    )


def navigate_to_pose_server(node: Any) -> Any:
    """Serve Nav2's ``/navigate_to_pose``; every goal succeeds at once."""
    from nav2_msgs.action import NavigateToPose
    from rclpy.action import ActionServer

    def _execute(handle: Any) -> Any:
        handle.succeed()
        return NavigateToPose.Result()

    return ActionServer(node, NavigateToPose, "/navigate_to_pose", _execute)


def held_navigate_to_pose_server(
    node: Any, outcomes: list[str], *, accept_cancel: bool = True, hold_s: float = 30.0
) -> Any:
    """Serve ``/navigate_to_pose`` holding each goal open, as Nav2 does while driving."""
    from nav2_msgs.action import NavigateToPose

    return _held_server(
        node,
        NavigateToPose,
        "/navigate_to_pose",
        outcomes,
        accept_cancel=accept_cancel,
        hold_s=hold_s,
    )


def held_move_group_server(node: Any, outcomes: list[str], *, hold_s: float = 30.0) -> Any:
    """Serve ``/move_action`` holding each goal open, as MoveIt does while it plans."""
    from moveit_msgs.action import MoveGroup

    return _held_server(
        node, MoveGroup, "/move_action", outcomes, accept_cancel=True, hold_s=hold_s
    )


def _held_server(
    node: Any,
    action: Any,
    name: str,
    outcomes: list[str],
    *,
    accept_cancel: bool,
    hold_s: float,
) -> Any:
    """Serve ``name``, each goal held open.

    Each goal appends ``"executing"`` to ``outcomes`` when it starts, then ends
    ``"canceled"`` when a cancel arrives and ``accept_cancel`` is set, else ``"succeeded"``
    after ``hold_s`` or once the returned server's ``release()`` is called. Tests call
    ``release()`` before ``destroy()`` so no held goal outlives its server.
    """
    import threading
    import time

    from rclpy.action import ActionServer
    from rclpy.action.server import CancelResponse
    from rclpy.callback_groups import ReentrantCallbackGroup

    released = threading.Event()

    def _cancel(_request: Any) -> Any:
        return CancelResponse.ACCEPT if accept_cancel else CancelResponse.REJECT

    def _execute(handle: Any) -> Any:
        outcomes.append("executing")
        end = time.monotonic() + hold_s
        while time.monotonic() < end and not released.is_set():
            if handle.is_cancel_requested:
                handle.canceled()
                outcomes.append("canceled")
                return action.Result()
            time.sleep(0.02)
        handle.succeed()
        outcomes.append("succeeded")
        return action.Result()

    server = ActionServer(
        node,
        action,
        name,
        _execute,
        cancel_callback=_cancel,
        callback_group=ReentrantCallbackGroup(),
    )
    server.release = released.set
    return server
