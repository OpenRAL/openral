"""``openral estop reset`` — clear every e-stop latch, kernel first.

An e-stop latches in three places: the safety kernel (cleared only by its
``/openral/estop_reset`` ``std_srvs/Trigger`` service, which enforces the
post-estop cooldown) and, independently, every HAL and the rSkill runner
(cleared only by an ``std_msgs/Empty`` on ``/openral/estop_cleared``). Calling
the kernel service alone leaves the runner latched, and it then rejects every
goal. This command performs the same sequence as the dashboard's
``estop_reset`` action (``POST /api/actions/estop_reset``):

1. call ``/openral/estop_reset``;
2. only if the kernel answered ``success=true``, broadcast
   ``/openral/estop_cleared`` so the HAL + runner un-latch.

A refused or unanswered kernel reset never broadcasts the clear: the HAL and
runner must not resume while the kernel still holds its latch.

``rclpy`` is imported lazily inside the command so ``openral --help`` stays
sub-second when ROS is not sourced.
"""

from __future__ import annotations

import os
import time

import typer

from openral_cli._dds_scope import (
    ROBOT_OPTION_HELP,
    join_robot_scope_or_exit,
    require_robot_on_graph,
)

__all__ = [
    "CLEARED_TOPIC",
    "RESET_SERVICE",
    "announce_operator_action",
    "broadcast_estop_cleared",
    "estop_app",
]

RESET_SERVICE = "/openral/estop_reset"
_STATUS_TOPIC = "/openral/safety_status"
OPERATOR_ACTION_TOPIC = "/openral/operator_action"
CLEARED_TOPIC = "/openral/estop_cleared"

estop_app = typer.Typer(
    name="estop",
    help="Safety e-stop operator commands. Requires a sourced ROS 2 install.",
    no_args_is_help=True,
)


@estop_app.command("reset")
def estop_reset_command(
    service_timeout_s: float = typer.Option(
        15.0,
        help="Seconds to wait for the kernel's reset service to appear and answer.",
    ),
    operator: str = typer.Option(
        "",
        help=(
            "Who is resetting, recorded pseudonymously (HMAC under $OPENRAL_ACTOR_KEY) in the "
            "compliance log; the name itself is never stored or sent."
        ),
    ),
    discovery_wait_s: float = typer.Option(
        5.0,
        help=(
            "Seconds to wait for /openral/estop_cleared subscribers (HAL, runner) to "
            "match before broadcasting anyway."
        ),
    ),
    robot: str | None = typer.Option(None, "--robot", help=ROBOT_OPTION_HELP),
) -> None:
    """Reset the safety kernel, then broadcast /openral/estop_cleared.

    Exit codes: 0 every latch cleared; 1 the kernel refused the reset (e.g.
    inside its cooldown — retry); 2 ``rclpy`` not importable, or a networked ROS
    scope without the opt-in; 3 the kernel's reset service never answered, or
    ``--robot``'s HAL node is not on the graph. On 1, 2 and 3 nothing is
    broadcast. A reset the kernel accepted whose clear is then not broadcast (the kernel
    reads latched again, its status cannot be read, or the CLI is interrupted) publishes
    ``/openral/estop`` again and exits 1: every layer stays stopped, retry. Prints the ROS
    domain and range it used first.

    Example::

        openral estop reset --robot openarm
    """
    join_robot_scope_or_exit("openral estop reset", robot_id=robot)  # before rclpy.init() (#557)
    try:
        import rclpy  # noqa: PLC0415  # reason: heavy ROS dep deferred
        from std_srvs.srv import Trigger  # noqa: PLC0415  # reason: heavy ROS dep deferred
    except ImportError as exc:
        typer.echo(
            f"openral estop reset: cannot import rclpy ({exc!s}). "
            "Source /opt/ros/<distro>/setup.bash and the workspace install first.",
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
        node = rclpy.create_node("openral_cli_estop_reset")
        require_robot_on_graph(
            "openral estop reset", node, robot_id=robot, timeout_s=discovery_wait_s
        )
        _announce_reset(node, operator, discovery_wait_s)
        client = node.create_client(Trigger, RESET_SERVICE)
        if not client.wait_for_service(timeout_sec=service_timeout_s):
            typer.echo(
                f"openral estop reset: {RESET_SERVICE} not offered after "
                f"{service_timeout_s:.1f} s — is the safety kernel running on "
                f"ROS_DOMAIN_ID={os.environ.get('ROS_DOMAIN_ID', '').strip() or '0'}"
                f"{'' if robot else ' (a real deploy: pass --robot <id>)'}? Nothing cleared.",
                err=True,
            )
            raise typer.Exit(code=3)
        future = client.call_async(Trigger.Request())
        rclpy.spin_until_future_complete(node, future, timeout_sec=service_timeout_s)
        response = future.result() if future.done() else None
        if response is None:
            typer.echo(
                f"openral estop reset: {RESET_SERVICE} did not answer within "
                f"{service_timeout_s:.1f} s. Nothing cleared.",
                err=True,
            )
            raise typer.Exit(code=3)
        if not response.success:
            typer.echo(
                f"openral estop reset: kernel REFUSED the reset ({response.message!r}); "
                f"{CLEARED_TOPIC} NOT broadcast — HAL and runner stay latched. Retry "
                "once the cause is gone / the cooldown has passed.",
                err=True,
            )
            raise typer.Exit(code=1)
        typer.echo(f"openral estop reset: kernel latch cleared ({response.message!r})")
        try:
            n_subs = broadcast_estop_cleared(node, discovery_wait_s, "openral estop reset")
        except BaseException:
            # The kernel is clear, the HAL and runner are not: stop the kernel again, so a
            # retry starts from one consistent stop (#877 review).
            _relatch(node, discovery_wait_s, "openral estop reset")
            raise
        typer.echo(
            f"openral estop reset: broadcast {CLEARED_TOPIC} (matched_subs={n_subs}); "
            "HAL and runner accept new goals."
        )
        node.destroy_node()
    finally:
        rclpy.try_shutdown()


_ESTOP_TOPIC = "/openral/estop"


def _relatch(node: object, wait_s: float, cmd: str) -> None:
    """Stop again: the kernel cleared its latch but the HAL and runner were not un-latched.

    A jog start that may have opened a session nobody holds (no answer in time, an
    interrupted or refused release), or a reset whose clear was not broadcast (#847/#877
    review): ``/openral/estop`` latches the kernel again so every layer agrees the robot is
    stopped, rather than leave the kernel clear (or a session open until the idle timeout).
    """
    import rclpy  # noqa: PLC0415  # reason: heavy ROS dep deferred
    from rclpy.qos import (  # noqa: PLC0415  # reason: heavy ROS dep deferred
        QoSDurabilityPolicy,
        QoSProfile,
        QoSReliabilityPolicy,
    )
    from std_msgs.msg import Empty  # noqa: PLC0415  # reason: heavy ROS dep deferred

    qos = QoSProfile(
        reliability=QoSReliabilityPolicy.RELIABLE,
        durability=QoSDurabilityPolicy.VOLATILE,
        depth=10,
    )
    pub = node.create_publisher(  # type: ignore[attr-defined]  # reason: node is object
        Empty, _ESTOP_TOPIC, qos
    )
    deadline = time.monotonic() + wait_s
    while time.monotonic() < deadline and pub.get_subscription_count() == 0:
        rclpy.spin_once(node, timeout_sec=0.05)
    for _ in range(3):  # idempotent: a latch
        pub.publish(Empty())
    flush_deadline = time.monotonic() + 0.5
    while time.monotonic() < flush_deadline:
        rclpy.spin_once(node, timeout_sec=0.05)
    typer.echo(f"{cmd}: published {_ESTOP_TOPIC}: the robot stays stopped.", err=True)


def broadcast_estop_cleared(node: object, discovery_wait_s: float, who: str) -> int:
    """Broadcast ``/openral/estop_cleared`` so the HAL and runner un-latch; matched subscribers.

    Only after the kernel cleared its own latch (a reset, or a jog session opening), and only
    while it still reads unlatched on ``/openral/safety_status``: a stop that lands between the
    kernel's answer and this broadcast must not be released at the HAL (#847 review). The
    status stays subscribed through the subscriber wait and is re-read before each copy, so a
    stop during that wait is not released either. Exits 1 when the kernel reads latched
    again, or its status cannot be read.
    """
    import rclpy  # noqa: PLC0415  # reason: heavy ROS dep deferred
    from openral_msgs.msg import SafetyStatus  # noqa: PLC0415  # reason: heavy ROS dep deferred
    from rclpy.qos import (  # noqa: PLC0415  # reason: heavy ROS dep deferred
        QoSDurabilityPolicy,
        QoSProfile,
        QoSReliabilityPolicy,
    )
    from std_msgs.msg import Empty  # noqa: PLC0415  # reason: heavy ROS dep deferred

    # The kernel's status is RELIABLE + TRANSIENT_LOCAL: the latest value arrives on join.
    status_qos = QoSProfile(
        reliability=QoSReliabilityPolicy.RELIABLE,
        durability=QoSDurabilityPolicy.TRANSIENT_LOCAL,
        depth=1,
    )
    latest: list[bool] = []
    status_sub = node.create_subscription(  # type: ignore[attr-defined]  # reason: node is object
        SafetyStatus, _STATUS_TOPIC, lambda m: latest.append(bool(m.latched)), status_qos
    )

    def refuse_if_latched() -> None:
        if latest and not latest[-1]:
            return
        node.destroy_subscription(status_sub)  # type: ignore[attr-defined]  # reason: untyped node
        why = "reads latched again (a newer stop)" if latest else "status could not be read"
        typer.echo(
            f"{who}: the kernel {why} on {_STATUS_TOPIC}; {CLEARED_TOPIC} NOT broadcast — "
            "the HAL and runner stay latched.",
            err=True,
        )
        raise typer.Exit(code=1)

    deadline = time.monotonic() + discovery_wait_s
    while time.monotonic() < deadline and not latest:
        rclpy.spin_once(node, timeout_sec=0.05)
    refuse_if_latched()

    # Same QoS as the HAL/runner subscriptions (safety class), so it matches.
    qos = QoSProfile(
        reliability=QoSReliabilityPolicy.RELIABLE,
        durability=QoSDurabilityPolicy.VOLATILE,
        depth=10,
    )
    pub = node.create_publisher(  # type: ignore[attr-defined]  # reason: node is object
        Empty, CLEARED_TOPIC, qos
    )
    deadline = time.monotonic() + discovery_wait_s
    while time.monotonic() < deadline and pub.get_subscription_count() == 0:
        rclpy.spin_once(node, timeout_sec=0.05)
        refuse_if_latched()
    n_subs = int(pub.get_subscription_count())
    if n_subs == 0:
        typer.echo(
            f"{who}: no subscriber on {CLEARED_TOPIC} after "
            f"{discovery_wait_s:.1f} s; broadcasting anyway — a HAL or runner that "
            "is not up yet will still be latched when it starts.",
            err=True,
        )
    # A few copies: cheap insurance against one lost datagram; the clear
    # is idempotent on every subscriber.
    for _ in range(3):
        rclpy.spin_once(node, timeout_sec=0.0)
        refuse_if_latched()
        pub.publish(Empty())
    node.destroy_subscription(status_sub)  # type: ignore[attr-defined]  # reason: node is object
    # Give the RELIABLE writer a moment to deliver before the node dies.
    flush_deadline = time.monotonic() + 0.5
    while time.monotonic() < flush_deadline:
        rclpy.spin_once(node, timeout_sec=0.05)
    return n_subs


def _announce_reset(node: object, operator: str, discovery_wait_s: float) -> None:
    """Announce who is resetting on ``/openral/operator_action`` before the reset happens."""
    announce_operator_action(node, "estop_reset", operator, discovery_wait_s)


def announce_operator_action(
    node: object, action: str, operator: str, discovery_wait_s: float, detail: str = ""
) -> None:
    """Announce an operator action on ``/openral/operator_action`` before it happens.

    The compliance recorder records the reset either way (it sees the latch clear); this only
    says who. Without ``$OPENRAL_ACTOR_KEY`` the operator stays anonymous: a name is never sent.
    """
    import rclpy  # noqa: PLC0415  # reason: heavy ROS dep deferred
    from openral_core import (  # noqa: PLC0415  # reason: lazy CLI import
        ACTOR_KEY_ENV,
        pseudonymous_actor_id,
    )
    from openral_msgs.msg import OperatorAction  # noqa: PLC0415  # reason: heavy ROS dep deferred
    from rclpy.qos import (  # noqa: PLC0415  # reason: heavy ROS dep deferred
        QoSDurabilityPolicy,
        QoSProfile,
        QoSReliabilityPolicy,
    )

    key = os.environ.get(ACTOR_KEY_ENV, "")
    if operator and not key:
        typer.echo(
            f"openral: ${ACTOR_KEY_ENV} unset, so --operator is not recorded.",
            err=True,
        )
    qos = QoSProfile(
        reliability=QoSReliabilityPolicy.RELIABLE,
        durability=QoSDurabilityPolicy.VOLATILE,
        depth=10,
    )
    pub = node.create_publisher(OperatorAction, OPERATOR_ACTION_TOPIC, qos)  # type: ignore[attr-defined]
    deadline = time.monotonic() + min(discovery_wait_s, 2.0)
    while time.monotonic() < deadline and pub.get_subscription_count() == 0:
        rclpy.spin_once(node, timeout_sec=0.05)
    msg = OperatorAction()
    msg.header.stamp = node.get_clock().now().to_msg()  # type: ignore[attr-defined]
    msg.action = action
    msg.detail = detail
    msg.channel_label = "cli"
    msg.actor_id = pseudonymous_actor_id(operator, key) if operator and key else ""
    pub.publish(msg)
