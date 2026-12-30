#!/usr/bin/env python3
"""ROS 2 reasoner + supervisor graph spec §5 bullet 2 — human estop forwarder lifecycle node.

Subscribes to ``/openral/human_estop`` (where UI / Slack / voice
adapters publish), and republishes onto ``/openral/estop``, repeated until the
safety kernel confirms the stop (``stop_repeater``), plus emits one
``FailureTrigger(KIND_HUMAN, HumanEvidence(channel=...))`` per press on
``/openral/failure/safety``. An adapter repeats its press until the kernel confirms
it (see the README): every message stops the robot, the repeats are one press.
The C++ safety kernel + HAL both subscribe to ``/openral/estop`` independently
(defense in depth, CLAUDE.md §1.1).
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
from typing import Any, Final

import rclpy
from openral_core.ros_log_dir import writable_ros_log_dir
from openral_core.ros_signals import hangup_as_terminate, let_callbacks_finish, spin_until_signal
from openral_core.unread_output import never_block_on_output
from openral_safety_watchdog.graph_binding import join_robot_graph
from openral_safety_watchdog.stop_repeater import LastPress, StopRepeater, finish_stop
from openral_safety_watchdog.transition_guard import refuse_unavailable_transitions
from rclpy.executors import ExternalShutdownException
from rclpy.lifecycle import LifecycleNode, LifecycleState, TransitionCallbackReturn

__all__ = ["SAME_PRESS_S", "HumanEstopForwarderNode", "main"]

_LAST_LOOK_S: Final[float] = 3.5
"""How long a forwarder that is ending waits for a press still on its way.

Fast DDS delivers a press sent just after the two sides connected late: up to 1.2 s measured, and
it offers what is unconfirmed again every 3 s. A press ends the wait at once. The wait is part of
the time that ``finish_stop`` has (``FINISH_BY_S``).
"""

SAME_PRESS_S: Final[float] = 1.0
"""A message that comes later than this after the one before it is a new press."""


class HumanEstopForwarderNode(LifecycleNode):  # type: ignore[misc]  # reason: rclpy untyped
    """Forwards ``/openral/human_estop`` onto ``/openral/estop``.

    Parameters:
        ``channel_label``: Free-text tag on the HumanEvidence (e.g.,
            ``"dashboard"``, ``"slack"``, ``"voice"``). Default
            ``"unknown_human_channel"``.
    """

    def __init__(self, node_name: str = "openral_human_estop_forwarder") -> None:
        """Declare parameters; opens no resources until on_configure."""
        super().__init__(node_name)
        # An id-only change_state the current state lacks (a repeated activate) is refused,
        # not raised out of the executor (rclpy would kill this E-stop source).
        refuse_unavailable_transitions(self)
        self.declare_parameter("channel_label", "unknown_human_channel")

        self._human_sub: Any = None
        self._heard_at = -math.inf  # the last message, whichever press it belongs to
        self._stop: StopRepeater | None = None
        self._failure_pub: Any = None

    def on_configure(self, state: LifecycleState) -> TransitionCallbackReturn:
        """Open subscription + publishers."""
        del state
        from openral_msgs.msg import FailureTrigger
        from rclpy.qos import QoSDurabilityPolicy, QoSProfile, QoSReliabilityPolicy
        from std_msgs.msg import Empty

        estop_qos = QoSProfile(
            reliability=QoSReliabilityPolicy.RELIABLE,
            durability=QoSDurabilityPolicy.VOLATILE,
            depth=10,
        )
        failure_qos = QoSProfile(
            reliability=QoSReliabilityPolicy.RELIABLE,
            durability=QoSDurabilityPolicy.VOLATILE,
            depth=50,
        )
        self._heard_at = -math.inf
        self._stop = self._stop or StopRepeater(self)
        self._failure_pub = self.create_publisher(
            FailureTrigger, "/openral/failure/safety", failure_qos
        )
        self._human_sub = self.create_subscription(
            Empty, "/openral/human_estop", self._on_human_estop, estop_qos
        )
        return TransitionCallbackReturn.SUCCESS

    def on_activate(self, state: LifecycleState) -> TransitionCallbackReturn:
        """No additional resources to start."""
        del state
        return TransitionCallbackReturn.SUCCESS

    def on_deactivate(self, state: LifecycleState) -> TransitionCallbackReturn:
        """No additional resources to stop."""
        del state
        return TransitionCallbackReturn.SUCCESS

    def on_cleanup(self, state: LifecycleState) -> TransitionCallbackReturn:
        """Release subscription + publishers."""
        del state
        if self._human_sub is not None:
            self.destroy_subscription(self._human_sub)
            self._human_sub = None
        if self._stop is not None:
            self._stop = self._stop.after_cleanup()
        if self._failure_pub is not None:
            self.destroy_publisher(self._failure_pub)
            self._failure_pub = None
        return TransitionCallbackReturn.SUCCESS

    def on_shutdown(self, state: LifecycleState) -> TransitionCallbackReturn:
        """Force cleanup."""
        return self.on_cleanup(state)

    def _channel(self) -> str:
        label = self.get_parameter("channel_label").get_parameter_value().string_value
        return label or "unknown_human_channel"

    def _evidence(self, reason: str = "human_estop") -> Any:
        """The ``FailureTrigger(KIND_HUMAN)`` for one press."""
        from openral_msgs.msg import FailureTrigger

        trigger = FailureTrigger()
        trigger.header.stamp = self.get_clock().now().to_msg()
        trigger.kind = FailureTrigger.KIND_HUMAN
        trigger.severity = FailureTrigger.SEVERITY_ABORT
        # openral_core.HumanEvidence — actor is REQUIRED and the model forbids
        # extra keys, so the channel belongs in `actor`, not a `channel` key.
        evidence = {"kind": "human", "actor": self._channel(), "reason": reason}
        trigger.evidence_json = json.dumps(evidence)
        trigger.rskill_id = ""
        trigger.trace_id = ""
        return trigger

    def _on_human_estop(self, _msg: object) -> None:
        """Stop, repeated until the kernel confirms it, + one HumanEvidence per press.

        Every message stops the robot in full. One that follows another within ``SAME_PRESS_S``,
        with no release by the kernel in between, repeats that press and is not reported again.
        """
        assert self._stop is not None and self._failure_pub is not None
        if self._repeats_a_press():
            self._stop.stop()
            return
        why = "safety.human_estop_forwarded while ending"
        self._stop.stop(LastPress(why, self._evidence), self._failure_pub)
        self.get_logger().warning(f"safety.human_estop_forwarded channel={self._channel()!r}")

    def _repeats_a_press(self) -> bool:
        """Note a message; whether it repeats a press that has been reported."""
        assert self._stop is not None
        now = time.monotonic()
        repeats = now - self._heard_at <= SAME_PRESS_S and not self._stop.released
        self._heard_at = now
        return repeats

    def last_look(self) -> LastPress | None:
        """For ``finish_stop``: a press that had arrived, or was about to, when the signal came.

        A repeat of a reported press stops the robot too, and is not reported again. DDS still
        delivers on a closed ROS context, and the message can still be taken.
        """
        until = time.monotonic() + _LAST_LOOK_S
        while self._human_sub is not None:
            sub = self._human_sub
            with sub.handle:
                if sub.handle.take_message(sub.msg_type, sub.raw) is not None:
                    evidence = None if self._repeats_a_press() else self._evidence
                    return LastPress("safety.human_estop_forwarded while ending", evidence)
            if time.monotonic() >= until:
                break
            time.sleep(0.005)
        return None

    def look_interrupted(self) -> LastPress | None:
        """In place of ``last_look`` when a signal cut it off: it may have taken a press.

        Nobody saw one, so the evidence says ``read_interrupted``, not ``human_estop``.
        """
        if self._human_sub is None:
            return None
        why = "safety.human_estop_forwarded reason='read_interrupted' while ending"
        return LastPress(why, lambda: self._evidence("read_interrupted"))


def main(args: list[str] | None = None) -> int:
    """Entry point for ``ros2 run openral_human_estop forwarder_node``."""
    os.environ.update(writable_ros_log_dir())  # a full disk must not keep a stop source away
    never_block_on_output()  # nor may a log line that nobody reads hold up its stop
    hangup_as_terminate()  # a closed terminal: finish the stop, as after SIGTERM
    join_robot_graph()
    # A signal must not cut off the callback that sends a stop, nor a second one the finisher.
    with let_callbacks_finish() as rclpy_handles_signals:
        rclpy.init(args=args)
        rclpy_handles_signals()
        try:
            node = HumanEstopForwarderNode()
            try:
                spin_until_signal(node)
            except (KeyboardInterrupt, ExternalShutdownException):
                pass  # context already shut down by the SIGINT handler
            finally:
                # The kernel may not have the last stop yet, nor this node the last press.
                finish_stop(
                    node._stop,
                    args,
                    last_look=node.last_look,
                    look_interrupted=node.look_interrupted,
                )
                node.destroy_node()
        finally:
            rclpy.try_shutdown()  # idempotent — no-op if already shut down
    return 0


if __name__ == "__main__":
    sys.exit(main())
