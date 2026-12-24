"""``openral prompt`` CLI adapter.

Publishes a one-shot ``openral_msgs/PromptStamped`` onto
``/openral/prompt_in/cli`` and exits. ``prompt_router_node``
(``packages/openral_prompt_router``) fans it out onto ``/openral/prompt``
after stamping ``{"source": "cli", "priority": 100}`` onto
``metadata_json``; the F4 reasoner consumes ``/openral/prompt``.

Wire shape:

* QoS: ``RELIABLE + VOLATILE + KEEP_LAST=10`` (matches the router's
  subscription so a one-shot publish survives even a late-subscribing router).
* ``metadata_json``: ``{"source_cli": true}``, plus ``"new_goal": true`` under
  ``--new-goal`` (see ``openral_reasoner.node_policy.should_rebuild_mission``) and
  ``"correlation_id": "<id>"`` under ``--correlation-id`` (``prompt_correlation_id``);
  the router appends ``source`` / ``priority``.

``rclpy`` is imported lazily inside the command so ``openral --help`` stays
sub-second when ROS is not sourced.
"""

from __future__ import annotations

import json
import os
import re
import time
from typing import Any

import typer

from openral_cli._dds_scope import (
    ROBOT_OPTION_HELP,
    join_robot_scope_or_exit,
    require_robot_on_graph,
    subscribers_of,
)

__all__ = ["prompt_command"]

_INPUT_PREFIX = "/openral/prompt_in/"
_ROUTER_NODE = "openral_prompt_router"


def _wait_for_reader(
    node: Any,  # noqa: ANN401  # reason: rclpy Node, imported lazily
    pub: Any,  # noqa: ANN401  # reason: rclpy Publisher, imported lazily
    topic: str,
    *,
    timeout_s: float,
    robot: str | None,
) -> None:
    """Spin until whoever acts on ``topic`` is matched, else exit 3 before anything is sent.

    The publish is one-shot: sent earlier it is lost, sent anyway a late reader could act on a
    prompt the caller was told had failed. Discovery can fall back from SHM to UDP
    (`RTPS_TRANSPORT_SHM Error: Failed init_port`, ~1 s added); the 5 s default covers normal
    interactive use, cold-boot deploys can need 10-15 s (``--discovery-wait-s``).
    """
    import rclpy  # noqa: PLC0415  # reason: heavy ROS dep deferred

    # On a router input, for the router by name: a bag recorder forwards nothing.
    to_router = topic.startswith(_INPUT_PREFIX)
    deadline = time.monotonic() + timeout_s
    while not (
        pub.get_subscription_count() > 0
        and (not to_router or _ROUTER_NODE in subscribers_of(node, topic))
    ):
        if time.monotonic() >= deadline:
            typer.echo(
                f"openral prompt: no {_ROUTER_NODE if to_router else 'subscriber'} on {topic} "
                f"after {timeout_s:.1f} s; nothing published. Is the launch up on ROS_DOMAIN_ID="
                f"{os.environ.get('ROS_DOMAIN_ID', '').strip() or '0'}"
                f"{'' if robot else ' (a real deploy: pass --robot <id>)'}?",
                err=True,
            )
            raise typer.Exit(code=3)
        rclpy.spin_once(node, timeout_sec=0.05)


def prompt_command(
    text: str = typer.Argument(..., help='Prompt text, e.g. "pick the red cube"'),
    topic: str = typer.Option(
        "/openral/prompt_in/cli",
        help="ROS topic to publish on; defaults to the prompt-router's CLI input.",
    ),
    wait_s: float = typer.Option(
        1.0,
        help=(
            "Seconds to wait after publish before exiting. Gives the prompt-router "
            "time to receive on a fresh DDS discovery; 0 exits immediately."
        ),
    ),
    discovery_wait_s: float = typer.Option(
        5.0,
        help=(
            "Seconds to spin waiting for the prompt-router to discover the publisher "
            "before giving up (exit 3, nothing published). Cold-boot deploys with stale "
            "Fast-DDS shared-memory remnants need 10-15 s; the default 5 s matches "
            "the interactive use case where the launch has been up for a while."
        ),
    ),
    new_goal: bool = typer.Option(
        False,
        "--new-goal",
        help=(
            "Mark this prompt as a NEW goal that replaces the reasoner's current "
            "mission. Without it, a prompt sent while a mission is in progress is "
            "treated as conversational context (an answer to a reasoner question, "
            "a hint) and does NOT rebuild the task queue. After a stop, a goal without it "
            "starts nothing."
        ),
    ),
    correlation_id: str | None = typer.Option(
        None,
        "--correlation-id",
        help=(
            "Your id for this prompt (a letter or digit, then letters, digits and . _ : -; at "
            "most 128). The "
            "mission this prompt starts carries it, so a program can tell that mission "
            "from an earlier one with the same text. A prompt taken as a reply to a "
            "mission in progress starts none: pass --new-goal to replace it."
        ),
    ),
    robot: str | None = typer.Option(None, "--robot", help=ROBOT_OPTION_HELP),
) -> None:
    """Publish a one-shot PromptStamped on the prompt-router CLI input topic.

    Requires a sourced ROS 2 install. Exits 0 on success, 2 when
    ``rclpy`` / ``openral_msgs`` are not importable (after pointing
    the user at ``just ros2-build`` + ``source install/setup.bash``) or the
    ROS scope is networked without the opt-in, 3 when nothing was published:
    ``--robot``'s HAL node is not on the graph, or no prompt router listens
    within ``--discovery-wait-s``. Prints the ROS domain and range
    it used first.

    Example::

        openral prompt --robot openarm "pick the red cube"
    """
    from openral_core.robot_ui import (  # noqa: PLC0415  # reason: lazy CLI import
        CORRELATION_ID_PATTERN,
    )

    if correlation_id is not None and not re.fullmatch(CORRELATION_ID_PATTERN, correlation_id):
        typer.echo(
            "openral prompt: --correlation-id starts with a letter or digit, then takes "
            "letters, digits and . _ : - (at most 128)",
            err=True,
        )
        raise typer.Exit(code=2)
    join_robot_scope_or_exit("openral prompt", robot_id=robot)  # before rclpy.init() (#557)
    try:
        import rclpy  # noqa: PLC0415  # reason: heavy ROS dep deferred
        from openral_msgs.msg import (  # noqa: PLC0415  # reason: heavy ROS dep deferred
            PromptStamped,
        )
        from rclpy.qos import (  # noqa: PLC0415
            QoSDurabilityPolicy,
            QoSHistoryPolicy,
            QoSProfile,
            QoSReliabilityPolicy,
        )
    except ImportError as exc:
        typer.echo(
            f"openral prompt: cannot import rclpy / openral_msgs ({exc!s}). "
            "Run `just ros2-build` then `source install/setup.bash` first.",
            err=True,
        )
        raise typer.Exit(code=2) from exc

    from openral_core.ros_security import (  # noqa: PLC0415  # reason: lazy CLI import
        default_operator_enclave,
    )

    # Under SROS2 only the operator enclave may make this call (ADR-0130).
    default_operator_enclave(os.environ)
    rclpy.init()
    try:
        node = rclpy.create_node("openral_cli_prompt")
        require_robot_on_graph("openral prompt", node, robot_id=robot, timeout_s=discovery_wait_s)
        qos = QoSProfile(
            history=QoSHistoryPolicy.KEEP_LAST,
            depth=10,
            reliability=QoSReliabilityPolicy.RELIABLE,
            durability=QoSDurabilityPolicy.VOLATILE,
        )
        pub = node.create_publisher(PromptStamped, topic, qos)

        msg = PromptStamped()
        msg.header.stamp = node.get_clock().now().to_msg()
        msg.header.frame_id = "openral_cli_prompt"
        msg.text = text
        metadata: dict[str, object] = {"source_cli": True}
        if new_goal:
            metadata["new_goal"] = True
        if correlation_id is not None:
            metadata["correlation_id"] = correlation_id
        msg.metadata_json = json.dumps(metadata, sort_keys=True)

        _wait_for_reader(node, pub, topic, timeout_s=discovery_wait_s, robot=robot)
        pub.publish(msg)
        typer.echo(
            f"openral prompt: published on {topic} text={text!r} "
            f"(matched_subs={pub.get_subscription_count()})",
        )

        if wait_s > 0:
            time.sleep(wait_s)
        node.destroy_node()
    finally:
        rclpy.shutdown()
