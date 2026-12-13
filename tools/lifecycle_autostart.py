#!/usr/bin/env python3
"""Drive a ROS 2 LifecycleNode through CONFIGURE → ACTIVATE with retries.

Used by ``packages/openral_rskill_ros/launch/deploy_e2e.launch.py`` to
auto-activate ``/openral_slam_toolbox``, not via ``ros2 lifecycle set``:

1. Discovery race: a robocasa-kitchen first boot can spend ~30s importing
   robosuite/robocasa before the node is visible, so a fixed-delay
   ``TimerAction`` either finds "Node not found" or overwaits fast boots.
2. launch_ros's ``lifecycle_event_manager`` logs a false transition failure
   on Jazzy whenever ``response.success=false`` — slam_toolbox 2.8.4's
   ``on_configure`` (``src/slam_toolbox_common.cpp:139``) actually returns
   SUCCESS and the FSM does transition; not patchable from this tree.

Waits ``--service-timeout-s`` for ``<node>/change_state``, then drives
CONFIGURE then ACTIVATE, each bounded by ``--transition-timeout-s`` (must
cover a robocasa-kitchen ``on_configure``, which can exceed a minute: MuJoCo
+ robosuite import, ``env.reset``, a possible ``uv`` rebuild). Exits 0 on
success, non-zero if the FSM state never advances. An absent ``change_state``
service is informational by default (many callers autostart optional nodes);
``--required`` makes it an error instead, for a node whose absence must fail
the graph rather than pass quietly.

Under SROS2 it joins as ``LAUNCH_ENCLAVE`` (ADR-0130): every other enclave is
refused ``change_state`` on the kernel, the HAL and the E-stop producers.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from typing import Any

import rclpy
from lifecycle_msgs.msg import Transition
from lifecycle_msgs.srv import ChangeState, GetState
from openral_core.ros_security import ENCLAVE_OVERRIDE_ENV, LAUNCH_ENCLAVE, ros_security_enabled

_STATE_TO_TRANSITION = {
    "inactive": [Transition.TRANSITION_CONFIGURE],
    "active": [Transition.TRANSITION_CONFIGURE, Transition.TRANSITION_ACTIVATE],
}


# The FSM states that mean a transition landed. ACTIVATE starts from ``inactive``, so
# ``inactive`` is not evidence that it advanced.
_GOAL_STATES = {"configure": {"inactive", "active"}, "activate": {"active"}}
# The state a transition that answered success=True lands in.
_CONFIRMED_STATE = {"configure": "inactive", "activate": "active"}
# Slice of the change_state wait between get_state reads: a dropped reply (Jazzy
# ``failed to send response (timeout)``) is noticed within this, not after the budget.
_POLL_SLICE_S = 2.0


def _service_path(node: str, suffix: str) -> str:
    return f"{node.rstrip('/')}/{suffix}"


def _wait_for_service(
    node: Any,
    service_name: str,
    timeout_s: float,
    srv_type: type,
) -> Any:
    deadline = time.monotonic() + timeout_s
    client = node.create_client(srv_type, service_name)
    while time.monotonic() < deadline:
        if client.wait_for_service(timeout_sec=1.0):
            return client
        rclpy.spin_once(node, timeout_sec=0.0)
    msg = f"service {service_name!r} never appeared within {timeout_s:.1f}s"
    raise TimeoutError(msg)


def _read_state(node: Any, target_node: str, get_state_client: Any) -> str:
    del target_node  # used by callers for log context; not needed here
    req = GetState.Request()
    future = get_state_client.call_async(req)
    rclpy.spin_until_future_complete(node, future, timeout_sec=5.0)
    resp = future.result()
    if resp is None:
        return ""
    label: str = resp.current_state.label
    return label


def _drive_transition(
    node: Any,
    target_node: str,
    change_state_client: Any,
    get_state_client: Any,
    transition_id: int,
    transition_label: str,
    transition_timeout_s: float,
) -> str:
    """Drive one transition; return the state it was confirmed in (raise if it was not)."""
    req = ChangeState.Request()
    req.transition.id = transition_id
    # Send the label as well. rclpy's lifecycle server resolves a labelled
    # request through ``get_transition_by_label`` and answers an invalid one
    # with ``success=False``; an id-only request goes straight to
    # ``trigger_transition_by_id``, whose ``RCLError`` escapes the service
    # callback and kills the target node's executor. So a transition made
    # redundant by another activator between our state read and this call
    # (e.g. ACTIVATE on a node already active) is now a refused request that
    # the post-call state check below accepts, not a crashed node.
    req.transition.label = transition_label
    future = change_state_client.call_async(req)
    # ``change_state`` runs on_<transition> synchronously on the single-
    # threaded executor, so the future resolves only when it returns.
    # robocasa-kitchen ``configure`` can block >1 min (MuJoCo + robosuite
    # import, ``env.reset``, a cold ``uv`` build measured at ~27s) — a
    # fixed 30s timeout previously returned ``future.result()=None`` and
    # false-failed a transition that was about to succeed. Wait the
    # caller-supplied budget instead. A dropped reply leaves the future pending although the FSM moved: read the state
    # between slices and accept it as soon as it is the transition's goal state.
    goal = _GOAL_STATES.get(transition_label, {"inactive", "active"})
    deadline = time.monotonic() + transition_timeout_s
    while True:
        remaining = deadline - time.monotonic()
        rclpy.spin_until_future_complete(
            node, future, timeout_sec=max(0.0, min(_POLL_SLICE_S, remaining))
        )
        if future.done() or remaining <= _POLL_SLICE_S:
            break
        if (state := _read_state(node, target_node, get_state_client)) in goal:
            return state
    resp = future.result()
    # Post-call state is the source of truth, not ``resp.success``: Jazzy's
    # first CONFIGURE returns ``success=false`` even though the FSM
    # transitions, and a spin timing out at the deadline yields
    # ``resp=None`` even if ``on_configure`` finished microseconds later.
    # Grace-poll the state so an in-flight settle isn't misread as failure.
    grace_deadline = time.monotonic() + 5.0
    while True:
        post_state = _read_state(node, target_node, get_state_client)
        if post_state in goal:
            return post_state
        if resp is not None and resp.success:
            return _CONFIRMED_STATE[transition_label]
        if time.monotonic() >= grace_deadline:
            break
        rclpy.spin_once(node, timeout_sec=0.2)
    msg = (
        f"transition {transition_label!r} on {target_node!r} did not advance the "
        f"FSM within {transition_timeout_s:.1f}s (post-call state={post_state!r}, "
        f"response.success={getattr(resp, 'success', None)!r})"
    )
    raise RuntimeError(msg)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--node", required=True, help="Target lifecycle node name (e.g. /openral_slam_toolbox)."
    )
    parser.add_argument(
        "--target",
        choices=("inactive", "active"),
        default="active",
        help="Goal state: drive CONFIGURE → INACTIVE, or +ACTIVATE → ACTIVE.",
    )
    parser.add_argument(
        "--required",
        action="store_true",
        help=(
            "Treat an absent change_state service as a failure (exit 1) rather "
            "than informational. For nodes a caller gates the graph on."
        ),
    )
    parser.add_argument(
        "--service-timeout-s",
        type=float,
        default=30.0,
        help="Seconds to wait for the change_state service to appear.",
    )
    parser.add_argument(
        "--transition-timeout-s",
        type=float,
        default=300.0,
        help=(
            "Seconds to wait for each CONFIGURE / ACTIVATE transition to "
            "complete. Must cover the node's slowest on_configure — a "
            "robocasa-kitchen HAL first-boot (MuJoCo + robosuite import + "
            "env.reset, plus a possible uv rebuild) can exceed a minute."
        ),
    )
    args = parser.parse_args()

    if ros_security_enabled(os.environ):
        os.environ[ENCLAVE_OVERRIDE_ENV] = LAUNCH_ENCLAVE
    rclpy.init()
    node = rclpy.create_node("openral_lifecycle_autostart")
    try:
        change_state_name = _service_path(args.node, "change_state")
        get_state_name = _service_path(args.node, "get_state")
        try:
            change_state_client = _wait_for_service(
                node, change_state_name, args.service_timeout_s, ChangeState
            )
            get_state_client = _wait_for_service(
                node, get_state_name, args.service_timeout_s, GetState
            )
        except TimeoutError as exc:
            if args.required:
                print(
                    f"lifecycle-autostart: {exc} (--required)",
                    file=sys.stderr,
                )
                return 1
            print(f"lifecycle-autostart: {exc}", file=sys.stderr)
            return 0  # absent server is informational unless --required

        current = _read_state(node, args.node, get_state_client)
        transitions = _STATE_TO_TRANSITION[args.target]
        labels = {
            Transition.TRANSITION_CONFIGURE: "configure",
            Transition.TRANSITION_ACTIVATE: "activate",
        }
        for tid in transitions:
            label = labels[tid]
            if current == "active":
                # Already at goal.
                break
            if current == "inactive" and label == "configure":
                continue  # already configured; only need activate
            # The state the transition was confirmed in, not one more read: a single read
            # that timed out on a busy node returned "" and failed a HAL that was ACTIVE.
            current = _drive_transition(
                node,
                args.node,
                change_state_client,
                get_state_client,
                tid,
                label,
                args.transition_timeout_s,
            )
        print(
            f"lifecycle-autostart: {args.node} reached state={current!r} (target={args.target!r})"
        )
        # A caller gates on the exit code (deploy_e2e releases Nav2 on 0): only a
        # confirmed target state is success.
        return 0 if current == args.target else 1
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    sys.exit(main())
