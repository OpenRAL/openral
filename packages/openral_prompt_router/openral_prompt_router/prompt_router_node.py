#!/usr/bin/env python3
"""``prompt_router_node`` lifecycle node.

Single node that fans in operator prompts from any external source
into a normalised ``openral_msgs/PromptStamped`` stream on
``/openral/prompt``. In v1 the only external adapter is the CLI
(``openral prompt "do X"`` publishes directly to ``/openral/prompt_in/cli``,
which this node forwards onto ``/openral/prompt`` after enriching the
``metadata_json`` with the source tag). The reasoner consumes
``/openral/prompt`` exclusively — sources never publish there directly.

Arbitration (capability review §3.F10):

* Single FIFO queue with KEEP_LAST=10 on each per-source input and on
  the fan-out topic.
* Source priority tag is stamped onto ``metadata_json`` as
  ``{"source": "<source>", "priority": <int>, ...}``; human-source
  prompts get priority 100 so they overtake auto-prompts (priority
  10).
* No silent drops. The inputs are subscribed only while the node is active, so a sender
  sees no router (``openral prompt`` says so, the dashboard answers 503) instead of a
  prompt that is accepted and lost. One that arrived but was not read yet when the node
  leaves the active state is logged as dropped, never forwarded.

Startup prompt (multi-task deploy):

``openral deploy sim`` can deliver a ``startup_prompt`` ROS string
parameter. When non-empty, the node publishes it onto ``/openral/prompt``
at ``on_activate`` time (before any operator can send a competing prompt),
so the reasoner's first tick immediately sees the scene's ``tasks:`` goals
without requiring a separate ``openral prompt`` invocation. The startup
prompt is emitted with the ``"cli"`` source (priority 100) so it is
treated as a human-level operator instruction.
"""

from __future__ import annotations

import json
import sys
import time
from typing import Any

import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.impl.implementation_singleton import rclpy_implementation
from rclpy.lifecycle import LifecycleNode, LifecycleState, TransitionCallbackReturn
from rclpy.qos import (
    QoSDurabilityPolicy,
    QoSHistoryPolicy,
    QoSProfile,
    QoSReliabilityPolicy,
)

try:  # pragma: no cover — gated by colcon-built artifact
    from openral_msgs.msg import PromptStamped as IDLPromptStamped
except ImportError:  # pragma: no cover
    IDLPromptStamped = None


__all__ = ["DEFAULT_SOURCES", "PromptRouterNode"]

# Per capability review §3.F10: /openral/prompt uses
# RELIABLE + VOLATILE + KEEP_LAST=10.
_QOS_PROMPT = QoSProfile(
    history=QoSHistoryPolicy.KEEP_LAST,
    depth=10,
    reliability=QoSReliabilityPolicy.RELIABLE,
    durability=QoSDurabilityPolicy.VOLATILE,
)

# Bound on how long on_activate waits for the reasoner's /openral/prompt
# subscriber to be discovered before emitting the one-shot startup prompt.
# Generous: the reasoner's on_configure loads the skill palette (seconds) and
# only then creates the subscription; missing the prompt boots the run idle.
_STARTUP_PROMPT_SUBSCRIBER_TIMEOUT_S = 30.0
# The node whose subscription the startup prompt waits for. Any other
# subscriber (a `ros2 topic echo`, a bag recorder, the dashboard) matching
# first would release the wait while the reasoner is still configuring.
_REASONER_NODE_NAME = "openral_reasoner"

# v1 adapter registry — only the CLI source is wired. Priorities chosen
# so a human prompt overtakes an auto-prompt (the
# reasoner is below operator authority).
DEFAULT_SOURCES: dict[str, int] = {
    "cli": 100,  # human, highest
    "dashboard": 100,  # human, same priority as CLI
    "auto": 10,  # machine cascade (EmitPromptTool self-cascades)
}


class PromptRouterNode(LifecycleNode):  # type: ignore[misc]  # reason: rclpy untyped
    """ROS 2 lifecycle prompt-fan-in node.

    Each registered source listens on ``/openral/prompt_in/<source>``
    and republishes the message onto ``/openral/prompt`` after stamping
    a ``{"source": "<source>", "priority": <int>}`` field onto
    ``metadata_json``.

    Args:
        node_name: ROS node name; default ``openral_prompt_router``.
        sources: Mapping ``source_name → priority``. Defaults to
            ``DEFAULT_SOURCES``. A deployment YAML may restrict
            this set; the router only listens to sources declared
            here (per capability review §3.F10, the "per-source allowlist").
    """

    def __init__(
        self,
        *,
        node_name: str = "openral_prompt_router",
        sources: dict[str, int] | None = None,
    ) -> None:
        """Initialise; no rclpy I/O until on_configure."""
        super().__init__(node_name)
        from openral_observability import refuse_unavailable_transitions

        # A change_state the current state lacks (a repeated deactivate) is refused,
        # not raised out of the executor (rclpy kills the node on an unknown id).
        refuse_unavailable_transitions(self)
        self._sources = dict(sources or DEFAULT_SOURCES)
        self._pub: Any = None  # reason: rclpy is untyped
        self._subs: list[tuple[str, Any]] = []  # reason: rclpy is untyped
        self._active = False
        self._forwarded_count: int = 0
        # Declare the startup_prompt parameter so `openral deploy sim`
        # can pass `startup_prompt:=<text>` as a launch argument. The
        # node reads it in on_activate and publishes it as the first
        # operator-priority prompt. An empty string (the default) means
        # "no startup prompt — idle until the operator sends one."
        self.declare_parameter("startup_prompt", "")

    # ── lifecycle ──────────────────────────────────────────────────────────

    def on_configure(self, state: LifecycleState) -> TransitionCallbackReturn:
        """Build the fan-out publisher; the inputs are subscribed on activate."""
        del state
        if IDLPromptStamped is None:
            self.get_logger().error(
                "openral_msgs not on PYTHONPATH — colcon-build openral_msgs and source install/",
            )
            return TransitionCallbackReturn.FAILURE
        self._pub = self.create_publisher(IDLPromptStamped, "/openral/prompt", _QOS_PROMPT)
        self.get_logger().info(
            f"on_configure: will route {sorted(self._sources.keys())} → /openral/prompt",
        )
        return TransitionCallbackReturn.SUCCESS

    def on_activate(self, state: LifecycleState) -> TransitionCallbackReturn:
        """Subscribe one input per allowed source, and publish the startup prompt if configured."""
        del state
        for source, priority in self._sources.items():
            topic = f"/openral/prompt_in/{source}"
            sub = self.create_subscription(
                IDLPromptStamped,
                topic,
                lambda msg, _s=source, _p=priority: self._on_inbound(_s, _p, msg),
                _QOS_PROMPT,
            )
            self._subs.append((source, sub))
        self._active = True
        startup_prompt = self.get_parameter("startup_prompt").get_parameter_value().string_value
        if startup_prompt:
            self._publish_startup_prompt(startup_prompt)
        self.get_logger().info("on_activate")
        return TransitionCallbackReturn.SUCCESS

    def on_deactivate(self, state: LifecycleState) -> TransitionCallbackReturn:
        """Stop listening: a sender now sees that nothing will forward its prompt."""
        del state
        self._unsubscribe()
        self.get_logger().info("on_deactivate")
        return TransitionCallbackReturn.SUCCESS

    def on_cleanup(self, state: LifecycleState) -> TransitionCallbackReturn:
        """Drop the subscriptions and the publisher, so a second configure starts clean."""
        del state
        self._unsubscribe()
        if self._pub is not None:
            self.destroy_publisher(self._pub)
        self._pub = None
        return TransitionCallbackReturn.SUCCESS

    def on_shutdown(self, state: LifecycleState) -> TransitionCallbackReturn:
        """Shutdown can come straight from active: stop forwarding, then clean up."""
        return self.on_cleanup(state)

    def on_error(self, state: LifecycleState) -> TransitionCallbackReturn:
        """A transition that raised part way leaves nothing subscribed."""
        return self.on_cleanup(state)

    def _unsubscribe(self) -> None:
        """Destroy the inputs, logging each prompt that arrived and was not forwarded."""
        self._active = False
        for source, sub in self._subs:
            with sub.handle:
                while (taken := sub.handle.take_message(sub.msg_type, sub.raw)) is not None:
                    self._warn_dropped(source, taken[0])
            self.destroy_subscription(sub)
        self._subs = []

    def _warn_dropped(self, source: str, msg: Any) -> None:  # reason: rclpy message
        self.get_logger().warning(
            f"dropped prompt source={source} text={msg.text!r}: the router is not active"
        )

    # ── callback ───────────────────────────────────────────────────────────

    def _on_inbound(self, source: str, priority: int, msg: Any) -> None:  # reason: rclpy message
        """Forward a prompt onto ``/openral/prompt`` with the source tag."""
        if self._pub is None or not self._active:
            self._warn_dropped(source, msg)
            return
        # Merge the source tag into the existing metadata_json (preserve
        # any fields the source set, but our {source, priority} pair wins).
        try:
            metadata = json.loads(msg.metadata_json) if msg.metadata_json else {}
            if not isinstance(metadata, dict):
                metadata = {"_inbound": metadata}
        except (json.JSONDecodeError, TypeError):
            metadata = {"_inbound_raw": msg.metadata_json}
        metadata["source"] = source
        metadata["priority"] = priority

        fanout = IDLPromptStamped()
        fanout.header = msg.header
        fanout.text = msg.text
        fanout.metadata_json = json.dumps(metadata, sort_keys=True)
        self._pub.publish(fanout)
        self._forwarded_count += 1
        self.get_logger().info(
            f"forwarded prompt source={source} priority={priority} text={msg.text!r}",
        )

    def _publish_startup_prompt(self, text: str) -> None:
        """Publish ``text`` as a ``cli``-priority operator prompt at activate time.

        This is the multi-task deploy path: ``openral deploy sim`` passes the
        scene's ``tasks:`` goals as the ``startup_prompt`` ROS parameter so the
        reasoner's first tick already sees the operator's goal without requiring a
        separate ``openral prompt`` invocation.

        The prompt is tagged as source=``"cli"`` (priority 100) to match the
        behaviour of a human operator typing ``openral prompt "..."`` in a
        terminal — the same high-priority path that preempts any queued
        auto-prompts.
        """
        if self._pub is None:
            return
        # `/openral/prompt` is RELIABLE + VOLATILE, so a sample
        # published before the reasoner's subscriber has been discovered is
        # silently dropped — the reasoner would boot idle and emit "provide a
        # task" instead of seeing the scene's startup goal. The router activates
        # before the reasoner finishes configuring, so wait (bounded) for at
        # least one matched subscriber before emitting this one-shot prompt.
        # DDS discovery runs on its own thread, so this poll does not deadlock
        # the (separate-process) reasoner that we are waiting on.
        deadline = time.monotonic() + _STARTUP_PROMPT_SUBSCRIBER_TIMEOUT_S
        while not self._reasoner_subscribed() and time.monotonic() < deadline:
            time.sleep(0.05)
        if not self._reasoner_subscribed():
            self.get_logger().warning(
                f"startup_prompt: no {_REASONER_NODE_NAME} subscriber on /openral/prompt after "
                f"{_STARTUP_PROMPT_SUBSCRIBER_TIMEOUT_S:.0f}s; publishing anyway "
                "(reasoner may miss it under VOLATILE QoS)",
            )
        msg = IDLPromptStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = "openral_prompt_router"
        msg.text = text
        msg.metadata_json = json.dumps(
            {"source": "cli", "priority": DEFAULT_SOURCES["cli"], "startup": True},
            sort_keys=True,
        )
        self._pub.publish(msg)
        self._forwarded_count += 1
        self.get_logger().info(
            f"startup_prompt published source=cli priority={DEFAULT_SOURCES['cli']} text={text!r}",
        )

    def _reasoner_subscribed(self) -> bool:
        """Whether the reasoner's ``/openral/prompt`` subscription is discovered AND matched.

        The graph (node names) and this publisher's endpoint matching are discovered
        separately; a sample published between the two is dropped under VOLATILE. The
        publisher only exposes a matched COUNT, so every discovered subscription must be
        matched, the reasoner's among them (#421 review). A subscriber with incompatible
        QoS never matches: the wait then ends on its timeout, with the warning.
        """
        if self._pub is None:
            return False
        subs = self.get_subscriptions_info_by_topic("/openral/prompt")
        return any(
            info.node_name == _REASONER_NODE_NAME for info in subs
        ) and self._pub.get_subscription_count() >= len(subs)

    # ── public helpers for tests ───────────────────────────────────────────

    @property
    def forwarded_count(self) -> int:
        """Number of prompts the router has forwarded since ``on_configure``."""
        return self._forwarded_count


def main(args: list[str] | None = None) -> int:
    """Entry point for ``ros2 run openral_prompt_router prompt_router_node``."""
    from openral_observability import configure_observability

    # Idempotent + no-op when OTEL_EXPORTER_OTLP_ENDPOINT is unset.
    configure_observability(service_name="openral.prompt_router")

    rclpy.init(args=args)
    try:
        node = PromptRouterNode()
        try:
            # Not `rclpy.spin`: a signal wakes it before the context closes, and a node without a
            # timer that waits again just then goes on until a second signal.
            while rclpy.ok():
                try:
                    rclpy.spin_once(node, timeout_sec=0.2)
                except rclpy_implementation.RCLError:  # the context closed as the wait was set up
                    if rclpy.ok():
                        raise
        except (KeyboardInterrupt, ExternalShutdownException):
            pass  # context already shut down by the SIGINT handler
        finally:
            node.destroy_node()
    finally:
        rclpy.try_shutdown()  # idempotent — no-op if context already shut down
    return 0


if __name__ == "__main__":
    sys.exit(main())
