"""Persistent ROS 2 e-stop publisher for the dashboard (safety-critical).

A shell-out ``ros2 topic pub`` per press spawns a FRESH publisher that must
rediscover subscribers before delivering — ~1 s, and racing discovery, so the
message could be published before any subscriber matched and be silently
LOST (observed live: the robot kept moving).

This holds ONE publisher, created at dashboard startup, so DDS discovery of the
HAL / kernel / runner subscribers happens ONCE at launch. Every later press then
publishes instantly on the already-matched publisher (sub-millisecond, no
subprocess, no discovery race).

The operator prompt rides the same node (openral#679): a shell-out ``openral prompt``
per prompt had the same race, and a prompt it reported sent sometimes never reached
the prompt router.

Degrades gracefully: when rclpy / ROS is unavailable (a standalone dashboard
with no workspace sourced) construction leaves the publisher inert and callers
fall back to the shell-out path.
"""

from __future__ import annotations

import os
import tempfile
import threading
from collections.abc import Iterable
from typing import Any

from openral_observability.rclpy_spin import spin_executor_until_shutdown


def routers_subscribed(infos: Any, router_node: str) -> int:
    """How many of a topic's subscriptions belong to ``router_node`` (by node name).

    Example:
        >>> from types import SimpleNamespace as N
        >>> routers_subscribed(
        ...     [N(node_name="openral_prompt_router"), N(node_name="ros2cli_123")],
        ...     "openral_prompt_router",
        ... )
        1
        >>> routers_subscribed([N(node_name="rosbag2_recorder")], "openral_prompt_router")
        0
    """
    return sum(1 for i in infos or [] if getattr(i, "node_name", "") == router_node)


#: The nodes that stop the robot on ``/openral/estop``: the safety kernel and the HAL
#: (``openral_hal_<robot id>``, the name every deploy gives it).
KERNEL_NODE = "openral_safety_kernel"
_HAL_NODE_PREFIX = "openral_hal_"


def stop_receivers(node_names: Iterable[str]) -> list[str]:
    """The nodes among a topic's subscribers that stop the robot: the kernel and the HAL.

    Any other subscriber (the dashboard's own status node, a bag recorder, ``ros2 topic
    echo``) stops nothing. Only ``KERNEL_NODE`` confirms an E-STOP: a HAL that heard one the
    kernel did not count refuses every release until the kernel has (``openral_core.stop_epoch``).

    Example:
        >>> stop_receivers(["openral_hal_openarm", "rosbag2_recorder", "openral_safety_kernel"])
        ['openral_hal_openarm', 'openral_safety_kernel']
        >>> stop_receivers(["openral_dashboard_safety_status"])
        []
    """
    return sorted({n for n in node_names if n == KERNEL_NODE or n.startswith(_HAL_NODE_PREFIX)})


def hal_nodes(node_names: Iterable[str]) -> list[str]:
    """The robot HALs among ``node_names`` (``openral_hal_<robot id>``), sorted.

    Example:
        >>> hal_nodes(["openral_safety_kernel", "openral_hal_openarm"])
        ['openral_hal_openarm']
    """
    return sorted({n for n in node_names if n.startswith(_HAL_NODE_PREFIX)})


def writable_ros_log_dir() -> dict[str, str]:
    """``ROS_LOG_DIR`` for a stop when ROS's own log folder cannot take a file, else empty.

    ``rcl`` refuses to initialise without one, so on a read-only disk neither this node nor a
    ``ros2 topic pub`` would start and no E-STOP would go out.

    Example:
        >>> set(writable_ros_log_dir()) <= {"ROS_LOG_DIR"}
        True
    """
    home = os.environ.get("ROS_HOME") or os.path.join(os.path.expanduser("~"), ".ros")
    own = os.environ.get("ROS_LOG_DIR") or os.path.join(home, "log")
    for folder in (own, "/dev/shm", "/run", "/tmp"):
        try:
            if folder == own:
                os.makedirs(folder, exist_ok=True)
            fd, probe = tempfile.mkstemp(prefix=".openral-", dir=folder)
            os.close(fd)
            os.unlink(probe)
        except OSError:
            continue
        return {} if folder == own else {"ROS_LOG_DIR": folder}
    return {}


class EstopPublisher:
    """A launch-time-created, always-matched publisher for the e-stop topics."""

    ESTOP_TOPIC = "/openral/estop"
    PROMPT_TOPIC = "/openral/prompt_in/dashboard"
    JOG_STEP_TOPIC = "/openral/jog_step"
    OPERATOR_ACTION_TOPIC = "/openral/operator_action"
    JOG_START_SERVICE = "/openral/jog_start"
    JOG_STOP_SERVICE = "/openral/jog_stop"
    # The node that forwards the dashboard's prompts to the reasoner (openral_prompt_router).
    ROUTER_NODE = "openral_prompt_router"

    def __init__(self) -> None:
        """Create the node + publishers now (at launch) so discovery happens early."""
        self._node: Any = None
        self._estop_pub: Any = None
        self._prompt_pub: Any = None
        self._prompt_cls: Any = None
        self._jog_pub: Any = None
        self._jog_cls: Any = None
        self._action_pub: Any = None
        self._action_cls: Any = None
        self._jog_session_cls: Any = None
        self._jog_clients: dict[str, Any] = {}
        self._executor: Any = None
        self._thread: threading.Thread | None = None
        self._empty_cls: Any = None
        self._owns_rclpy = False
        try:
            self._start()
        except Exception:  # reason: a ROS hiccup must never break the dashboard
            self.close()

    def _start(self) -> None:
        import rclpy
        from rclpy.executors import SingleThreadedExecutor
        from rclpy.node import Node
        from rclpy.qos import QoSDurabilityPolicy, QoSProfile, QoSReliabilityPolicy
        from std_msgs.msg import Empty

        if not rclpy.ok():
            os.environ.update(writable_ros_log_dir())
            rclpy.init()
            self._owns_rclpy = True
        self._empty_cls = Empty
        self._node = Node("openral_dashboard_estop")
        # Match the HAL/kernel/runner estop subscriptions (RELIABLE, VOLATILE,
        # depth 10) so the publisher discovers + connects to them.
        qos = QoSProfile(
            reliability=QoSReliabilityPolicy.RELIABLE,
            durability=QoSDurabilityPolicy.VOLATILE,
            depth=10,
        )
        self._estop_pub = self._node.create_publisher(Empty, self.ESTOP_TOPIC, qos)
        # The operator prompt, with the prompt router's input QoS (RELIABLE, VOLATILE,
        # depth 10, as ``openral prompt``). Without openral_msgs the prompt falls back to
        # the shell-out; E-STOP is unaffected.
        try:
            from openral_msgs.msg import PromptStamped

            self._prompt_cls = PromptStamped
            self._prompt_pub = self._node.create_publisher(PromptStamped, self.PROMPT_TOPIC, qos)
        except ImportError:
            self._prompt_pub = None
        # #847: operator jog steps, with the kernel's control-class QoS (RELIABLE, VOLATILE,
        # depth 1): a shell-out ``ros2 topic pub`` per step took seconds and raced discovery.
        try:
            from openral_msgs.msg import JogStep

            jog_qos = QoSProfile(
                reliability=QoSReliabilityPolicy.RELIABLE,
                durability=QoSDurabilityPolicy.VOLATILE,
                depth=1,
            )
            self._jog_cls = JogStep
            self._jog_pub = self._node.create_publisher(JogStep, self.JOG_STEP_TOPIC, jog_qos)
        except ImportError:
            self._jog_pub = None
        # Operator-action announcements (#468) for the jog's actions (#847), at the recorder's
        # QoS: a ``ros2 topic pub --wait-matching-subscriptions`` per action waited up to 3 s
        # whenever no recorder was up, and every jog step waited with it.
        try:
            from openral_msgs.msg import OperatorAction

            self._action_cls = OperatorAction
            self._action_pub = self._node.create_publisher(
                OperatorAction, self.OPERATOR_ACTION_TOPIC, qos
            )
        except ImportError:
            self._action_pub = None
        # #847: the kernel's jog start / Done services. A ``ros2 service call`` shell-out per
        # call started a fresh node and waited on discovery: 5-10 s on a busy graph.
        try:
            from openral_msgs.srv import JogSession

            self._jog_session_cls = JogSession
            self._jog_clients = {
                name: self._node.create_client(JogSession, name)
                for name in (self.JOG_START_SERVICE, self.JOG_STOP_SERVICE)
            }
        except ImportError:
            self._jog_clients = {}
        # Spin in a daemon thread so DDS discovery / liveliness run continuously
        # from launch; publishing itself happens from the request thread (rclpy
        # publishers are thread-safe), so a press never waits on the executor.
        self._executor = SingleThreadedExecutor()
        self._executor.add_node(self._node)
        self._thread = threading.Thread(
            target=spin_executor_until_shutdown,
            args=(self._executor,),
            name="openral_dashboard_estop_spin",
            daemon=True,
        )
        self._thread.start()

    @property
    def available(self) -> bool:
        """True when the persistent publisher is live (rclpy + ROS present)."""
        return self._estop_pub is not None

    def trigger(self) -> bool:
        """Publish /openral/estop instantly. Returns False if unavailable.

        ``True`` says it was published, not that anything heard it: see ``stop_receivers``.
        """
        return self._publish(self._estop_pub)

    def stop_receivers(self) -> list[str]:
        """The kernel / HAL nodes now matched on ``/openral/estop``; empty when none is.

        Read after ``trigger``, never as a condition for it: discovery may still be running.
        """
        if self._estop_pub is None or self._node is None:
            return []
        if self._estop_pub.get_subscription_count() == 0:
            return []
        infos = self._node.get_subscriptions_info_by_topic(self.ESTOP_TOPIC)
        return stop_receivers(str(getattr(i, "node_name", "")) for i in infos or [])

    def hal_nodes(self) -> list[str]:
        """The robot HALs on this dashboard's ROS graph now: whose graph it is."""
        return [] if self._node is None else hal_nodes(self._node.get_node_names())

    @property
    def prompts(self) -> bool:
        """True when operator prompts go through this node, not the ``openral prompt`` CLI."""
        return self._prompt_pub is not None

    def prompt(self, text: str, metadata_json: str) -> int | None:
        """Publish one operator prompt on the dashboard's prompt-router input.

        Returns how many prompt routers it reached (0: none on the graph, so nothing will act on
        it), or ``None`` when this node carries no prompts (use the shell-out). Only the router's
        subscription counts: a bag recorder or ``ros2 topic echo`` on the topic forwards nothing.
        """
        if self._prompt_pub is None or self._prompt_cls is None or self._node is None:
            return None
        matched = routers_subscribed(
            self._node.get_subscriptions_info_by_topic(self.PROMPT_TOPIC), self.ROUTER_NODE
        )
        if matched == 0:
            return 0
        msg = self._prompt_cls()
        msg.header.stamp = self._node.get_clock().now().to_msg()
        msg.header.frame_id = "openral_dashboard"
        msg.text = text
        msg.metadata_json = metadata_json
        self._prompt_pub.publish(msg)  # once: a prompt is not idempotent like the e-stop latch
        return matched

    def jog_step(self, session_id: str, joint: str, delta: float, step_id: str = "") -> int | None:
        """Publish one operator jog step (#847) on ``/openral/jog_step``.

        Returns how many safety kernels it reached (0: none, so nothing was sent; a bag
        recorder does not count), or ``None`` when this node carries no jog steps (use the
        shell-out). Published once: a step is a motion, not an idempotent latch.
        """
        if self._jog_pub is None or self._jog_cls is None or self._node is None:
            return None
        matched = routers_subscribed(
            self._node.get_subscriptions_info_by_topic(self.JOG_STEP_TOPIC), KERNEL_NODE
        )
        if matched:
            msg = self._jog_cls()
            msg.session_id, msg.joint, msg.delta = session_id, joint, float(delta)
            msg.step_id = step_id
            self._jog_pub.publish(msg)
        return matched

    def jog_session(
        self, service: str, session_id: str, timeout_s: float
    ) -> tuple[bool, str, str] | None:
        """Call the kernel's ``/openral/jog_start`` or ``/openral/jog_stop`` once (#847).

        Returns ``(success, message, session_id)`` from the kernel, or ``None`` when this node
        cannot make the call now (no client, or the kernel's service not discovered yet: use
        the shell-out). Blocks the calling thread, never the executor's.

        Raises:
            TimeoutError: the kernel did not answer within ``timeout_s``; the request may
                still have been served.
        """
        client = self._jog_clients.get(service)
        if client is None or self._jog_session_cls is None or not client.service_is_ready():
            return None
        request = self._jog_session_cls.Request()
        request.session_id = session_id
        answered = threading.Event()
        future = client.call_async(request)
        future.add_done_callback(lambda _f: answered.set())
        if not answered.wait(timeout_s):
            client.remove_pending_request(future)
            raise TimeoutError(f"{service} did not answer within {timeout_s} s")
        result = future.result()
        return bool(result.success), str(result.message), str(result.session_id)

    def operator_action(self, action: str, channel_label: str, actor_id: str, detail: str) -> bool:
        """Announce one operator action on ``/openral/operator_action`` (#468), once.

        Returns ``False`` when this node carries no announcements (use the shell-out).
        """
        if self._action_pub is None or self._action_cls is None:
            return False
        msg = self._action_cls()
        msg.action, msg.channel_label, msg.actor_id, msg.detail = (
            action,
            channel_label,
            actor_id,
            detail,
        )
        self._action_pub.publish(msg)
        return True

    def _publish(self, pub: Any) -> bool:
        if pub is None or self._empty_cls is None:
            return False
        # Publish a few times: cheap insurance against a single lost datagram on
        # a safety topic. Idempotent (the estop is a latch), sub-millisecond.
        msg = self._empty_cls()
        for _ in range(3):
            pub.publish(msg)
        return True

    def close(self) -> None:
        """Tear down the node + executor; shut down rclpy only if we started it."""
        import contextlib

        if self._executor is not None:
            with contextlib.suppress(Exception):
                self._executor.shutdown()
        if self._node is not None:
            with contextlib.suppress(Exception):
                self._node.destroy_node()
        if self._owns_rclpy:
            with contextlib.suppress(Exception):
                import rclpy

                if rclpy.ok():
                    rclpy.shutdown()
        self._node = None
        self._estop_pub = None
        self._prompt_pub = None
        self._jog_pub = None
        self._action_pub = None
        self._jog_clients = {}
        self._executor = None
