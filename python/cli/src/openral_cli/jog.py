"""``openral jog`` — recover a latched stop by hand, one joint step at a time (#847).

The headless twin of the dashboard's ``jog_start`` / ``jog`` / ``jog_stop`` actions. The
safety kernel decides everything (``DeployRuntime.operator_jog_enabled``):

* ``openral jog start`` calls ``/openral/jog_start``, which opens a session only from a
  latched stop (after the reset cooldown) and clears the kernel's latch; the HAL and
  runner are then un-latched with ``/openral/estop_cleared``, as a reset does. Until the
  session ends the kernel drops every chunk but a jog step. It prints the session's id:
  only its holder steps or ends the session (``--session`` or ``$OPENRAL_JOG_SESSION``),
  and a second start is refused while it is open. An E-STOP ends it, whoever holds it.
* ``openral jog step JOINT DELTA`` sends one step on ``/openral/jog_step``. The kernel
  ramps that one joint from its measured value, holds every other joint, runs every open
  check, and drops a refused step without a latch. Whether it moved is on
  ``/openral/safety_status`` (``DROP_JOG_REFUSED`` when not).
* ``openral jog stop`` is "done": it ends the session, the kernel stays unlatched and the
  policy runs again. Nothing else ends it but an E-stop (latched) or the kernel's idle
  timeout (re-latches).

Every command is announced on ``/openral/operator_action`` for the compliance recorder.
Only run it while you can see the arm, at the cell or on a live camera.
"""

from __future__ import annotations

import math
import os
import time

import typer

from openral_cli._dds_scope import (
    ROBOT_OPTION_HELP,
    join_robot_scope_or_exit,
    require_robot_on_graph,
)
from openral_cli.estop import announce_operator_action, broadcast_estop_cleared

__all__ = ["JOG_SESSION_ENV", "JOG_START_SERVICE", "JOG_STEP_TOPIC", "JOG_STOP_SERVICE", "jog_app"]

JOG_START_SERVICE = "/openral/jog_start"
JOG_STOP_SERVICE = "/openral/jog_stop"
JOG_STEP_TOPIC = "/openral/jog_step"
JOG_SESSION_ENV = "OPENRAL_JOG_SESSION"
_ESTOP_TOPIC = "/openral/estop"

jog_app = typer.Typer(
    name="jog",
    help="Operator jog out of a latched stop (#847). Requires a sourced ROS 2 install.",
    no_args_is_help=True,
)

_OPERATOR = typer.Option(
    "", help="Who is jogging, recorded pseudonymously (HMAC under $OPENRAL_ACTOR_KEY)."
)
_ROBOT = typer.Option(None, "--robot", help=ROBOT_OPTION_HELP)
_WAIT = typer.Option(5.0, help="Seconds to wait for the kernel to appear and answer.")
_SESSION = typer.Option(
    "",
    "--session",
    envvar=JOG_SESSION_ENV,
    help=f"The id `openral jog start` printed (default ${JOG_SESSION_ENV}).",
)


def _require_session(cmd: str, session: str) -> str:
    """The session id, or exit 2: only the session's opener steps or ends it."""
    if not session:
        typer.echo(
            f"{cmd}: no session id; pass the one `openral jog start` printed with --session "
            f"or ${JOG_SESSION_ENV}.",
            err=True,
        )
        raise typer.Exit(code=2)
    return session


def _node(cmd: str, robot: str | None, wait_s: float) -> object:
    """Join the robot's ROS scope and return a node on it; exits 2 without rclpy."""
    join_robot_scope_or_exit(cmd, robot_id=robot)  # before rclpy.init() (#557)
    try:
        import rclpy  # noqa: PLC0415  # reason: heavy ROS dep deferred
    except ImportError as exc:
        typer.echo(f"{cmd}: cannot import rclpy ({exc!s}); source ROS first.", err=True)
        raise typer.Exit(code=2) from exc
    from openral_core.ros_security import (  # noqa: PLC0415  # reason: lazy CLI import
        default_operator_enclave,
    )

    default_operator_enclave(os.environ)  # under SROS2 only the operator enclave may jog
    rclpy.init()
    node = rclpy.create_node("openral_cli_jog")
    require_robot_on_graph(cmd, node, robot_id=robot, timeout_s=wait_s)
    return node


def _relatch(node: object, wait_s: float, cmd: str) -> None:
    """Stop again: a start that may have opened a session nobody holds (#847 review).

    The kernel may have cleared its latch for a session whose id was never printed (no
    answer in time, or a newer stop before the HAL was un-latched): ``/openral/estop``
    latches it again rather than leave it unlatched until the idle timeout.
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


def _session_call(
    cmd: str,
    node: object,
    service: str,
    wait_s: float,
    session: str = "",
    relatch_unanswered: bool = False,
) -> tuple[str, str]:
    """Call an ``openral_msgs/JogSession``; exit 3 unanswered, 1 refused.

    Returns the kernel's message and the response's ``session_id`` (a start's new id). With
    ``relatch_unanswered``, an offered service that does not answer in time stops the robot
    again before exiting: the call may have opened a session whose id never arrived.
    """
    import rclpy  # noqa: PLC0415  # reason: heavy ROS dep deferred
    from openral_msgs.srv import JogSession  # noqa: PLC0415  # reason: heavy ROS dep deferred

    client = node.create_client(  # type: ignore[attr-defined]  # reason: node is object
        JogSession, service
    )
    if not client.wait_for_service(timeout_sec=wait_s):
        typer.echo(f"{cmd}: {service} not offered — is operator_jog_enabled on?", err=True)
        raise typer.Exit(code=3)
    future = client.call_async(JogSession.Request(session_id=session))
    rclpy.spin_until_future_complete(node, future, timeout_sec=wait_s)
    response = future.result() if future.done() else None
    if response is None:
        typer.echo(f"{cmd}: {service} did not answer within {wait_s:.1f} s.", err=True)
        if relatch_unanswered:
            _relatch(node, wait_s, cmd)
        raise typer.Exit(code=3)
    if not response.success:
        typer.echo(f"{cmd}: the kernel refused ({response.message!r}).", err=True)
        raise typer.Exit(code=1)
    return str(response.message), str(response.session_id)


@jog_app.command("start")
def jog_start_command(
    operator: str = _OPERATOR, robot: str | None = _ROBOT, wait_s: float = _WAIT
) -> None:
    """Open a jog session from a latched stop, then un-latch the HAL and runner.

    Prints the session's id: pass it to ``step`` / ``stop`` (``--session`` or
    ``$OPENRAL_JOG_SESSION``). Exit codes: 0 open; 1 refused (nothing latched, the cooldown, a
    session already open); 2 no rclpy; 3 no kernel.

    Example::

        openral jog start --robot openarm
    """
    cmd = "openral jog start"
    node = _node(cmd, robot, wait_s)  # exits 2 with a diagnostic when ROS is not sourced
    import rclpy  # noqa: PLC0415  # reason: heavy ROS dep deferred

    try:
        # Opening a session clears the latch: the recorder files it as a reset.
        announce_operator_action(node, "estop_reset", operator, wait_s, detail="jog_start")
        message, session = _session_call(
            cmd, node, JOG_START_SERVICE, wait_s, relatch_unanswered=True
        )
        typer.echo(f"{cmd}: {message}")
        try:
            n = broadcast_estop_cleared(node, wait_s, cmd)
        except typer.Exit:
            # Not un-latched, and the id is not printed: nobody would hold the open session.
            _relatch(node, wait_s, cmd)
            raise
        typer.echo(f"{cmd}: HAL and runner un-latched (matched_subs={n}); only jog steps move it.")
        typer.echo(f"export {JOG_SESSION_ENV}={session}")
    finally:
        rclpy.try_shutdown()


@jog_app.command("step")
def jog_step_command(
    joint: str = typer.Argument(..., help="The joint to move (a manifest joint name)."),
    delta: float = typer.Argument(..., help="Signed step in rad (the kernel caps it at 0.02)."),
    operator: str = _OPERATOR,
    robot: str | None = _ROBOT,
    wait_s: float = _WAIT,
    session: str = _SESSION,
) -> None:
    """Send one jog step; the kernel admits it or drops it (see /openral/safety_status).

    Exit codes: 0 delivered; 2 no rclpy or a bad delta; 3 no kernel subscribed.

    Example::

        openral jog step openarm_left_joint4 -- -0.02
    """
    cmd = "openral jog step"
    if not math.isfinite(delta) or delta == 0.0:
        typer.echo(f"{cmd}: delta must be a finite non-zero number.", err=True)
        raise typer.Exit(code=2)
    session = _require_session(cmd, session)
    node = _node(cmd, robot, wait_s)  # exits 2 with a diagnostic when ROS is not sourced
    import rclpy  # noqa: PLC0415  # reason: heavy ROS dep deferred
    from openral_msgs.msg import JogStep  # noqa: PLC0415  # reason: heavy ROS dep deferred
    from rclpy.qos import (  # noqa: PLC0415  # reason: heavy ROS dep deferred
        QoSDurabilityPolicy,
        QoSProfile,
        QoSReliabilityPolicy,
    )

    try:
        announce_operator_action(node, "jog", operator, wait_s, detail=f"{joint} {delta}")
        # The kernel's QoS: control class, one command, never replayed late.
        qos = QoSProfile(
            reliability=QoSReliabilityPolicy.RELIABLE,
            durability=QoSDurabilityPolicy.VOLATILE,
            depth=1,
        )
        pub = node.create_publisher(  # type: ignore[attr-defined]  # reason: node is object
            JogStep, JOG_STEP_TOPIC, qos
        )
        deadline = time.monotonic() + wait_s
        while time.monotonic() < deadline and pub.get_subscription_count() == 0:
            rclpy.spin_once(node, timeout_sec=0.05)
        if pub.get_subscription_count() == 0:
            typer.echo(f"{cmd}: no kernel on {JOG_STEP_TOPIC}; is the jog enabled?", err=True)
            raise typer.Exit(code=3)
        pub.publish(JogStep(session_id=session, joint=joint, delta=float(delta)))
        flush_deadline = time.monotonic() + 0.3
        while time.monotonic() < flush_deadline:
            rclpy.spin_once(node, timeout_sec=0.05)
        typer.echo(f"{cmd}: sent {joint} {delta:+g} rad; /openral/safety_status says if it moved.")
    finally:
        rclpy.try_shutdown()


@jog_app.command("stop")
def jog_stop_command(
    operator: str = _OPERATOR,
    robot: str | None = _ROBOT,
    wait_s: float = _WAIT,
    session: str = _SESSION,
) -> None:
    """End the jog session; normal checks resume for every chunk.

    Example::

        openral jog stop --robot openarm
    """
    cmd = "openral jog stop"
    session = _require_session(cmd, session)
    node = _node(cmd, robot, wait_s)  # exits 2 with a diagnostic when ROS is not sourced
    import rclpy  # noqa: PLC0415  # reason: heavy ROS dep deferred

    try:
        announce_operator_action(node, "jog", operator, wait_s, detail="stop")
        typer.echo(f"{cmd}: {_session_call(cmd, node, JOG_STOP_SERVICE, wait_s, session)[0]}")
    finally:
        rclpy.try_shutdown()
