"""``openral estop reset`` — clear every e-stop latch, kernel first.

An e-stop latches in three places: the safety kernel (cleared only by its
``/openral/estop_reset`` ``std_srvs/Trigger`` service, which enforces the
post-estop cooldown) and, independently, every HAL and the rSkill runner. The
kernel releases those itself when it accepts the reset: it publishes
``openral_msgs/EstopCleared`` on ``/openral/estop_cleared`` naming the newest stop
it covers, and a HAL or runner holding a newer stop stays latched (ADR-0140). This
command is the dashboard's ``estop_reset`` action (``POST /api/actions/estop_reset``)
from a terminal: it calls ``/openral/estop_reset`` and reports the answer.

``rclpy`` is imported lazily inside the command so ``openral --help`` stays
sub-second when ROS is not sourced.
"""

from __future__ import annotations

import contextlib
import os
import time
from typing import TYPE_CHECKING

import typer

from openral_cli._dds_scope import (
    KERNEL_NODE,
    ROBOT_OPTION_HELP,
    join_robot_scope_or_exit,
    require_robot_on_graph,
    subscribers_of,
)

if TYPE_CHECKING:
    from openral_core.stop_epoch import KernelStatus

__all__ = [
    "CLEARED_TOPIC",
    "RESET_SERVICE",
    "announce_operator_action",
    "estop_app",
]

RESET_SERVICE = "/openral/estop_reset"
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
            "Seconds to wait for the robot's HAL node and the operator-action recorder to "
            "be discovered."
        ),
    ),
    robot: str | None = typer.Option(None, "--robot", help=ROBOT_OPTION_HELP),
) -> None:
    """Reset the safety kernel, which then releases the HAL and runner itself (ADR-0140).

    Exit codes: 0 the kernel accepted the reset and published the release; 1 the kernel
    refused it (e.g. inside its cooldown — retry); 2 ``rclpy`` not importable, or a networked
    ROS scope without the opt-in; 3 the kernel's reset service never answered, or
    ``--robot``'s HAL node is not on the graph. Prints the ROS domain and range it used first,
    then why the kernel is stopped, before it resets and again with the result.

    The answer can be lost although the reset took effect. Without one the kernel's next statuses
    decide (``UnansweredReset``): released is 0; still stopped, or unknown, is 3.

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
        missing_keys_hint,
    )
    from openral_core.stop_epoch import START_GATE_NODE  # noqa: PLC0415  # reason: lazy CLI import

    # Under SROS2 only the operator enclave may make this call (ADR-0130).
    default_operator_enclave(os.environ)
    rclpy.init()
    try:
        node = rclpy.create_node("openral_cli_estop_reset")
        require_robot_on_graph(
            "openral estop reset", node, robot_id=robot, timeout_s=discovery_wait_s
        )
        kernel = _KernelWatch(node)
        client = node.create_client(Trigger, RESET_SERVICE)
        if not client.wait_for_service(timeout_sec=service_timeout_s):
            typer.echo(
                f"openral estop reset: {RESET_SERVICE} not offered after "
                f"{service_timeout_s:.1f} s — is the safety kernel running on "
                f"ROS_DOMAIN_ID={os.environ.get('ROS_DOMAIN_ID', '').strip() or '0'}"
                f"{'' if robot else ' (a real deploy: pass --robot <id>)'}? Nothing cleared."
                f"{missing_keys_hint(os.environ)}",
                err=True,
            )
            raise typer.Exit(code=3)
        kernel.stop_reason()
        # Last before the call: the recorder names an operator only for 2 s after this.
        _announce_reset(node, operator, discovery_wait_s)
        why = kernel.stop_reason(wait_s=0.0)  # that took up to 2 s: a newer stop has its own
        typer.echo(f"openral estop reset: {why}")
        asked = kernel.status
        # The deploy holds the robot's driver back while its kernel is stopped.
        starts = (
            " The robot's driver was held back for this reset: it starts now."
            if START_GATE_NODE in node.get_node_names()
            else ""
        )
        if starts:
            typer.echo(
                "openral estop reset: this deploy's driver waits for this reset. It starts right "
                "after it, and the arms can get power: keep clear of them."
            )
        else:  # the gate itself may not run yet
            typer.echo(
                "openral estop reset: if this deploy is still starting, its driver starts after "
                "this reset, and the arms of a real robot can get power: keep clear of them."
            )
        future = client.call_async(Trigger.Request())
        rclpy.spin_until_future_complete(node, future, timeout_sec=service_timeout_s)
        response = future.result() if future.done() else None
        if response is None:
            no_answer = (
                f"openral estop reset: {RESET_SERVICE} did not answer within "
                f"{service_timeout_s:.1f} s"
            )
            released = kernel.released_without_an_answer(asked)
            if released:
                typer.echo(
                    f"{no_answer}, but the kernel reports that it is not stopped any more: the "
                    "reset took effect, the robot can move (a HAL or runner holding a newer stop "
                    f"stays latched).{starts} Before the reset, {why}"
                )
                return
            typer.echo(
                f"{no_answer}. "
                + (
                    "It is unknown whether the stop was released: the kernel's status does not "
                    "tell, it hangs, or it was restarted. Treat the robot as released and free to "
                    f"move until {_STATUS_TOPIC} keeps saying that it is stopped; press the "
                    "E-stop to be sure."
                    if released is None
                    else "The kernel reports that it is still stopped. Try again."
                ),
                err=True,
            )
            raise typer.Exit(code=3)
        if not response.success:
            typer.echo(
                f"openral estop reset: kernel REFUSED the reset ({response.message!r}); "
                "the HAL and runner stay latched. Retry once the cause is gone / the "
                f"cooldown has passed. Before the reset, {why}",
                err=True,
            )
            raise typer.Exit(code=1)
        typer.echo(
            f"openral estop reset: kernel latch cleared ({response.message!r}); the kernel "
            f"published its release on {CLEARED_TOPIC} (a HAL or runner holding a newer "
            f"stop stays latched).{starts} Before the reset, {why}"
        )
        node.destroy_node()
    finally:
        rclpy.try_shutdown()


_ESTOP_TOPIC = "/openral/estop"
_STATUS_TOPIC = "/openral/safety_status"
#: The kernel is discovered, then a kernel latched already answers with a 1 Hz status.
_RELATCH_MIN_WAIT_S = 3.0
#: Signals are ignored meanwhile, so ``--wait-s`` does not lengthen it further.
_RELATCH_MAX_WAIT_S = 5.0


#: How long the reset waits for the kernel to say why it is stopped. It never waits for more:
#: a reset must not depend on it.
_STOP_REASON_WAIT_S = 2.0


class _KernelWatch:
    """What the kernel says on ``/openral/safety_status``: why it is stopped, and its stop count.

    Made early, so the latched status has usually arrived by the time the reset is due.
    """

    def __init__(self, node: object) -> None:
        from openral_core.stop_epoch import (  # noqa: PLC0415  # reason: lazy CLI import
            KernelStatus,
        )
        from openral_msgs.msg import (  # noqa: PLC0415  # reason: heavy ROS dep deferred
            SafetyStatus,
        )
        from rclpy.qos import (  # noqa: PLC0415  # reason: heavy ROS dep deferred
            QoSDurabilityPolicy,
            QoSProfile,
            QoSReliabilityPolicy,
        )

        self._node = node
        self._newest: SafetyStatus | None = None
        #: How many came, and the newest one's latch, count and reason.
        self.status = KernelStatus(0, False, 0)

        def on_status(msg: SafetyStatus) -> None:
            self._newest = msg
            self.status = KernelStatus(
                self.status.received + 1,
                bool(msg.latched),
                int(msg.stop_epoch),
                int(msg.drop_reason),
            )

        node.create_subscription(  # type: ignore[attr-defined]  # reason: node is object
            SafetyStatus,
            _STATUS_TOPIC,
            on_status,
            QoSProfile(
                reliability=QoSReliabilityPolicy.RELIABLE,
                durability=QoSDurabilityPolicy.TRANSIENT_LOCAL,
                depth=1,
            ),
        )

    def released_without_an_answer(self, asked: KernelStatus) -> bool | None:
        """What the reset did, by the statuses from here on (``UnansweredReset``)."""
        import rclpy  # noqa: PLC0415  # reason: heavy ROS dep deferred
        from openral_core.stop_epoch import (  # noqa: PLC0415  # reason: lazy CLI import
            UnansweredReset,
        )

        reset = UnansweredReset(asked, self.status)
        deadline = time.monotonic() + reset.WAIT_S
        released = None
        while released is None and time.monotonic() < deadline:
            rclpy.spin_once(self._node, timeout_sec=0.05)
            released = reset.by(self.status, time.monotonic())
        return released

    def stop_reason(self, wait_s: float = _STOP_REASON_WAIT_S) -> str:
        """Why the kernel is stopped, in one sentence. Its text is quoted, never shown raw.

        Waits up to ``wait_s`` for its first status.
        """
        import rclpy  # noqa: PLC0415  # reason: heavy ROS dep deferred
        from openral_msgs.msg import (  # noqa: PLC0415  # reason: heavy ROS dep deferred
            SafetyStatus,
        )
        from openral_observability.failure_bus import (  # noqa: PLC0415  # reason: lazy CLI import
            drop_reason_label,
        )

        deadline = time.monotonic() + wait_s
        rclpy.spin_once(self._node, timeout_sec=0)
        while self._newest is None and time.monotonic() < deadline:
            rclpy.spin_once(self._node, timeout_sec=0.05)
        status = self._newest
        if status is None:
            return f"the kernel did not say why it is stopped (nothing on {_STATUS_TOPIC})."
        if not status.latched:
            return "the kernel was not stopped."
        label = drop_reason_label(int(status.drop_reason), SafetyStatus)
        return f"the kernel was stopped by {label}: {status.detail!r}."


def _relatch(node: object, wait_s: float, cmd: str) -> object:
    """Stop again: a jog start that may have opened a session nobody holds (#847 review).

    No answer in time, or an interrupted start: ``/openral/estop`` latches the kernel again
    so every layer agrees the robot is stopped, rather than leave a session open until the
    idle timeout. Published at once and then until the kernel acknowledges it on
    ``/openral/safety_status`` (``StopAcknowledgement``, the dashboard's rule), for ``wait_s``
    but at least 3 s and at most 5 s. A HAL or a bag recorder that heard it does not latch the
    kernel, and neither does a hung kernel that is subscribed. Without that it never claims the
    robot stays stopped.
    Run it with ``stop_through_signals``: a signal may still be closing ``node``'s context.

    Returns:
        The ROS objects it used. Drop them only where signals end the process again: Cyclone then
        waits about 5 s for a subscriber that hangs, such as the kernel.
    """
    import rclpy  # noqa: PLC0415  # reason: heavy ROS dep deferred
    from openral_core.stop_epoch import (  # noqa: PLC0415  # reason: lazy CLI import
        KernelStatus,
        StopAcknowledgement,
    )
    from rclpy.executors import (  # noqa: PLC0415  # reason: heavy ROS dep deferred
        SingleThreadedExecutor,
    )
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
    context = node.context  # type: ignore[attr-defined]  # reason: node is object
    if not context.ok():  # Ctrl+C or SIGTERM: rclpy shut the caller's context down already
        context = rclpy.Context()
        # No log file: on a full or read-only disk rcl would refuse to start, and no stop go out.
        context.init(initialize_logging=False)
        node = rclpy.create_node("openral_cli_relatch", context=context)
    executor = SingleThreadedExecutor(context=context)
    executor.add_node(node)
    pub = node.create_publisher(  # type: ignore[attr-defined]  # reason: node is object
        Empty, _ESTOP_TOPIC, qos
    )
    pub.publish(Empty())  # before anything that listens for the answer
    used = (context, node, executor, pub)
    bounded_s = min(_RELATCH_MAX_WAIT_S, max(_RELATCH_MIN_WAIT_S, wait_s))  # nan: the minimum
    with contextlib.suppress(OSError):  # a closed terminal must not end the stop
        typer.echo(
            f"{cmd}: stopping the robot again, for up to {bounded_s:.0f} s; Ctrl+C is ignored "
            "until then.",
            err=True,
        )
    from openral_msgs.msg import SafetyStatus  # noqa: PLC0415  # reason: after the stop

    status = KernelStatus(0, False, 0)
    ack = StopAcknowledgement(status)

    def on_status(msg: SafetyStatus) -> None:
        nonlocal status
        status = KernelStatus(status.received + 1, bool(msg.latched), int(msg.stop_epoch))

    node.create_subscription(  # type: ignore[attr-defined]  # reason: node is object
        SafetyStatus,
        _STATUS_TOPIC,
        on_status,
        QoSProfile(
            reliability=QoSReliabilityPolicy.RELIABLE,
            durability=QoSDurabilityPolicy.TRANSIENT_LOCAL,
            depth=10,
        ),
    )
    deadline = time.monotonic() + bounded_s
    while time.monotonic() < deadline:
        pub.publish(Empty())  # idempotent: a latch
        executor.spin_once(timeout_sec=0.05)
        if ack.by(status):
            typer.echo(
                f"{cmd}: published {_ESTOP_TOPIC} and the kernel reports the stop: "
                "the robot stays stopped.",
                err=True,
            )
            return used
    receivers = subscribers_of(node, _ESTOP_TOPIC)
    why = (
        f"{KERNEL_NODE} is subscribed but did not report the stop"
        if KERNEL_NODE in receivers
        else f"{KERNEL_NODE} is not among its subscribers ({', '.join(receivers) or 'none'})"
    )
    typer.echo(
        f"{cmd}: published {_ESTOP_TOPIC}, but {why}: stopping the robot again is NOT "
        "confirmed, press the independent E-STOP.",
        err=True,
    )
    return used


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
