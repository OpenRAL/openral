"""Production ``rclpy`` transport for every ``RosControlHAL`` robot.

`RosControlHAL` is deliberately wire-format-free: it turns an `Action` into a
plain dict and hands it to an injected `publish_fn`. Something has to be that
callable on real hardware. Until this module existed nothing was — the default
was `_default_publish`, a `log.debug` no-op — so `openral deploy run` against a
real ros2_control arm sent commands into a logger and read back zeros, for every
robot in that family (OpenArm, UR5e, UR10e, Franka, Sawyer). Only the serial
arms (SO-100/SO-101, whose HAL owns its own bus) actually moved, which is why
the gap went unnoticed.

This transport is robot-agnostic on purpose. It is built entirely from what the
HAL already reports about itself:

* `command_bindings()` — one publisher per entry, typed by the entry's
  `ControllerKind`, so a single-controller UR and the four-controller bimanual
  OpenArm are the same code path.
* `ros2_control_joint_names()` — the names `/joint_states` is keyed by.
* `joint_state_topic` — the aggregated state topic.

Adding a robot therefore needs no transport code at all: give its HAL those
three (the base class already answers all of them) and the lifecycle node wires
this automatically. A robot whose controllers speak a format not yet in
`ControllerKind` is the one case that needs a change here — and it fails loudly
at wire-up rather than publishing a type DDS will silently drop.

Joint state is merged **by name, never by index**. Independently publishing
controllers give no ordering guarantee, and on a robot whose controllers are
split per limb each message carries only that limb's joints.

Arrival time is tracked per message and surfaced via `last_arrival`, which is
what lets `RosControlHAL.read_state` measure real staleness instead of time
since `connect()`.

**Stop seam.** The transport also implements `ControllerStopSeam`, which is
how `/openral/estop` reaches the controller: `deactivate_controllers` calls
`controller_manager`'s `switch_controller` (STRICT) for the HAL's
`controller_names()` and then confirms through `list_controllers` that every
one reads `inactive`; `activate_controllers` is the mirror for a `RESETTABLE`
re-arm. Vendor stops go through `call_trigger` (`std_srvs/Trigger` clients)
and `publish_empty` (`std_msgs/Empty` publishers), both created at wire-up
from what the HAL declared in `vendor_stop_services()` /
`vendor_stop_topics()`, so the stop path never creates an entity — and so a
vendor stop on an undeclared name is refused rather than silently absent.
`swap_controllers` (`ControllerSwapSeam`) is the one-request hand-over a robot
whose hardware releases unclaimed joints needs instead of plain deactivation;
it is STRICT too, so the manager refuses it whole rather than apply the
deactivations without the activation.

Service calls run on a private helper node with its own executor: the e-stop
callback runs on the lifecycle node's single-threaded executor, and a future
issued from inside a callback can only complete if something *else* spins
the client. Bounded by the HAL's `stop_timeout_s`.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

import structlog

from openral_hal.ros_control import ControllerKind, ControllerSwitchReport, TriggerReport

if TYPE_CHECKING:  # pragma: no cover - import-time typing only
    from collections.abc import Sequence

    from rclpy.node import Node

__all__ = ["RosControlDrivable", "RosControlTransport"]

#: `controller_manager` namespace every ros2_control robot in this repo runs
#: its manager under. Overridable per transport for a namespaced manager.
_DEFAULT_CONTROLLER_MANAGER = "/controller_manager"

#: `controller_manager_msgs/srv/SwitchController` strictness: refuse the whole
#: switch if any named controller cannot move. A best-effort stop that leaves
#: one controller active is not a stop — and a best-effort *swap* drops an
#: activation that cannot happen (a controller not `inactive`) while still
#: applying the deactivations, which releases every joint the chain held
#: (controller_manager 4.48.1 `switch_controller_cb`; review of #571).
_STRICT = 2

#: Components of a `TWIST` command: vx, vy, vz, wx, wy, wz.
_TWIST_DIM = 6


@runtime_checkable
class RosControlDrivable(Protocol):
    """What a HAL must expose to be driven by `RosControlTransport`.

    Membership is **structural, not by ancestry**, so a HAL that reimplements
    the ros2_control fan-out on `HALBase` rather than inheriting still gets
    wired. Gating the lifecycle node on `isinstance(..., RosControlHAL)` would
    leave such a robot with no transport and no error — the failure this whole
    surface exists to prevent.

    A HAL opts in by answering these; the base class answers all four, so for
    most robots that is automatic.
    """

    def command_bindings(self) -> dict[str, ControllerKind]:
        """Controller topics this HAL publishes to, each with its wire format."""
        ...

    def ros2_control_joint_names(self) -> list[str]:
        """Joint names in ros2_control's namespace, in action-vector order."""
        ...

    @property
    def joint_state_topic(self) -> str:
        """Aggregated ``sensor_msgs/JointState`` topic to read."""
        ...

    def attach_transport(
        self,
        publish_fn: Callable[[str, dict[str, object]], None],
        state_fn: Callable[[], dict[str, object]],
        stamp_fn: Callable[[], float] | None = None,
    ) -> None:
        """Bind the live transport's callables to this HAL."""
        ...


log = structlog.get_logger(__name__)

#: Command QoS per CLAUDE.md §2: control is RELIABLE, VOLATILE, shallow. A
#: trajectory that arrives late is worse than one that is dropped and resent.
_COMMAND_DEPTH = 1

#: At most one `hal.command_unheard` per topic in this time, while nobody listens on it.
_UNHEARD_LOG_PERIOD_S = 1.0

#: State QoS. `joint_state_broadcaster` publishes RELIABLE, and a BEST_EFFORT
#: subscriber is compatible with a RELIABLE publisher, so this reads a live
#: broadcaster while still tolerating a lossy link.
_STATE_DEPTH = 10
#: How long `spin_for_answer` waits at a time.
_LOOK_AGAIN_S = 0.2


class RosControlTransport:
    """Bridges one `RosControlHAL` to live ros2_control topics.

    Args:
        node: A live `rclpy` node the publishers/subscription are created on.
            Ownership stays with the caller (the lifecycle node).
        command_topics: Controller topics, from `hal.command_topics()`.
        joint_names: ros2_control joint names, from
            `hal.ros2_control_joint_names()`.
        joint_state_topic: Aggregated state topic, from `hal.joint_state_topic`.
        command_kinds: Wire format per topic, from `hal.command_bindings()`.
            A topic absent from the mapping defaults to
            `ControllerKind.JOINT_TRAJECTORY`, which is what every
            ros2_control robot in this repo runs.
        controller_names: Controllers the stop seam switches, from
            `hal.controller_names()`. Empty leaves the seam unwired (the HAL
            then reports its stop as unproven).
        trigger_services: `std_srvs/Trigger` services the HAL's vendor stop
            may call, from `hal.vendor_stop_services()`.
        empty_topics: `std_msgs/Empty` topics the HAL's vendor stop may
            publish on, from `hal.vendor_stop_topics()`.
        controller_manager: Namespace of the `controller_manager` node.

    Raises:
        ROSConfigError: If no command topic or no joint name was given — a HAL
            that reports neither cannot be driven, and failing here is far
            cheaper than a silent no-op on hardware.
    """

    def __init__(
        self,
        node: Node,
        *,
        command_topics: list[str],
        joint_names: list[str],
        joint_state_topic: str = "/joint_states",
        command_kinds: dict[str, ControllerKind] | None = None,
        controller_names: Sequence[str] = (),
        trigger_services: Sequence[str] = (),
        empty_topics: Sequence[str] = (),
        controller_manager: str = _DEFAULT_CONTROLLER_MANAGER,
    ) -> None:
        """Create one publisher per command topic and subscribe to the state topic."""
        # `openral_hal` must import without a ROS 2 install (unit tests, docs
        # builds, CI lanes with no rclpy), so every ROS symbol below is imported
        # at call time rather than at module scope — hence the PLC0415 waivers.
        from openral_core.exceptions import ROSConfigError  # noqa: PLC0415

        if not command_topics:
            raise ROSConfigError(
                "RosControlTransport needs at least one command topic; the HAL "
                "reported none, so nothing it publishes could reach a controller."
            )
        if not joint_names:
            raise ROSConfigError(
                "RosControlTransport needs the ros2_control joint names; the HAL "
                "reported none, so incoming /joint_states could not be matched."
            )

        kinds = dict(command_kinds or {})
        unknown = sorted(set(kinds) - set(command_topics))
        if unknown:
            raise ROSConfigError(
                f"RosControlTransport was given controller kinds for topic(s) {unknown} "
                f"that are not in command_topics {sorted(command_topics)}. A kind that "
                "names no topic silently governs nothing, which is how a controller ends "
                "up commanded with the wrong message type."
            )
        self._kinds = {t: kinds.get(t, ControllerKind.JOINT_TRAJECTORY) for t in command_topics}

        from rclpy.qos import (  # noqa: PLC0415  # reason: rclpy is a ROS-only dep; the HAL package must import without it
            DurabilityPolicy,
            HistoryPolicy,
            QoSProfile,
            ReliabilityPolicy,
        )
        from sensor_msgs.msg import JointState as RosJointState  # noqa: PLC0415

        self._node = node
        self._joint_names = list(joint_names)
        self._joint_state_topic = joint_state_topic
        # Effort is `None` for a joint whose message carried no effort value: an
        # absent channel must stay distinguishable from a zero (unloaded) reading.
        self._latest: dict[str, tuple[float, float, float | None]] = {}
        # `time.monotonic()` of each joint's own newest position: controllers publish
        # independently, so one arm going quiet must not hide behind the other's messages.
        self._arrival: dict[str, float] = {}

        command_qos = QoSProfile(
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.VOLATILE,
            history=HistoryPolicy.KEEP_LAST,
            depth=_COMMAND_DEPTH,
        )
        # One publisher per topic, typed by the kind the HAL declared. Getting
        # this wrong is invisible at runtime — DDS drops a mismatched type
        # without delivering it and without erroring — so the type is chosen
        # here, once, from the declaration rather than assumed at publish time.
        self._pubs = {
            topic: node.create_publisher(_message_type(self._kinds[topic]), topic, command_qos)
            for topic in command_topics
        }

        # Topic -> `time.monotonic()` of its last `hal.command_unheard`, while nobody listens.
        self._unheard: dict[str, float] = {}

        state_qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.VOLATILE,
            history=HistoryPolicy.KEEP_LAST,
            depth=_STATE_DEPTH,
        )
        self._sub = node.create_subscription(
            RosJointState, joint_state_topic, self._on_joint_state, state_qos
        )

        # ── Stop seam ────────────────────────────────────────────────────────
        # Safety-class QoS (CLAUDE.md §2): RELIABLE, VOLATILE, KEEP_LAST=10.
        stop_qos = QoSProfile(
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.VOLATILE,
            history=HistoryPolicy.KEEP_LAST,
            depth=10,
        )
        from std_msgs.msg import Empty  # noqa: PLC0415  # reason: ROS-only dep

        self._controller_names = tuple(controller_names)
        self._controller_manager = controller_manager.rstrip("/")
        self._empty_pubs = {
            topic: node.create_publisher(Empty, topic, stop_qos) for topic in empty_topics
        }
        self._empty_type: Any = Empty
        # Helper node + executor for service calls made from inside a callback
        # of `node` (see module docstring). Same context, so the same graph.
        from controller_manager_msgs.srv import (  # noqa: PLC0415  # reason: ROS-only dep
            ConfigureController,
            ListControllers,
            SwitchController,
        )
        from rclpy.executors import SingleThreadedExecutor  # noqa: PLC0415
        from rclpy.node import Node as _Node  # noqa: PLC0415
        from std_srvs.srv import Trigger  # noqa: PLC0415  # reason: ROS-only dep

        self._switch_type: Any = SwitchController
        self._list_type: Any = ListControllers
        self._configure_type: Any = ConfigureController
        self._helper = _Node(f"{node.get_name()}_controller_stop", context=node.context)
        self._executor = SingleThreadedExecutor(context=node.context)
        self._executor.add_node(self._helper)
        self._switch_client = self._helper.create_client(
            SwitchController, f"{self._controller_manager}/switch_controller"
        )
        self._list_client = self._helper.create_client(
            ListControllers, f"{self._controller_manager}/list_controllers"
        )
        self._configure_client = self._helper.create_client(
            ConfigureController, f"{self._controller_manager}/configure_controller"
        )
        self._trigger_clients: dict[str, Any] = {
            service: self._helper.create_client(Trigger, service) for service in trigger_services
        }
        log.info(
            "hal.transport.ready",
            command_topics=list(self._pubs),
            joint_state_topic=joint_state_topic,
            joints=len(self._joint_names),
            stop_controllers=list(self._controller_names),
            vendor_stop_services=list(self._trigger_clients),
            vendor_stop_topics=list(self._empty_pubs),
        )

    # ── Injected callables ────────────────────────────────────────────────────

    def publish(self, topic: str, msg: dict[str, object]) -> None:
        """Send one HAL command dict to its controller in that controller's format.

        The message type follows the `ControllerKind` the HAL declared for this
        topic in `command_bindings` — `trajectory_msgs/JointTrajectory` for a
        `JointTrajectoryController`, `std_msgs/Float64MultiArray` for the
        forward-command family, `isaac_ros_deploy_interfaces/JointCommandTrajectory`
        and `geometry_msgs/Twist` for NVIDIA's isaac_ros_deploy controllers.

        The message's own `joint_names` are used verbatim, so this cannot
        misroute a value the HAL placed correctly; it falls back to the full
        joint list only for a HAL that omits them.

        A `JointTrajectory` gets every row of the chunk as a point, evenly
        spaced up to the HAL's deadline; a `Float64MultiArray` (forward
        command) only the last row, since it carries no time. A
        `JointCommandTrajectory` (NVIDIA `ForwardJointCommandController`) gets
        the measured pose as step 0 followed by every row. A `TWIST` topic is
        commanded from the dict's `twist`, not from `joint_targets`.

        Args:
            topic: One of `command_topics`.
            msg: The HAL's command dict.

        Raises:
            ROSConfigError: The topic is not one this transport owns, or the
                payload is a shape this transport cannot express — both are
                contract drift between HAL and transport, which must be loud.
        """
        from openral_core.exceptions import ROSConfigError  # noqa: PLC0415

        publisher = self._pubs.get(topic)
        if publisher is None:
            raise ROSConfigError(
                f"RosControlTransport has no publisher for {topic!r}; the HAL "
                f"publishes to topics it never declared in command_topics(). "
                f"Declared: {sorted(self._pubs)}"
            )

        kind = self._kinds[topic]
        if kind is ControllerKind.TWIST:
            self._publish_twist(publisher, topic, msg)
            return

        # A payload this transport cannot express must be loud. Returning
        # quietly would drop a command on the actuation path with nothing above
        # debug in the logs — the exact silent no-op this transport exists to
        # end. A HAL whose controllers take something else (a scalar gripper
        # position, say) needs that message type implemented here, not skipped
        # at runtime.
        if "joint_targets" not in msg:
            raise ROSConfigError(
                f"RosControlTransport cannot express the command {sorted(msg)} sent to "
                f"{topic!r}: every ControllerKind it publishes is commanded from "
                f"'joint_targets', and this one ({self._kinds[topic].value}) is no "
                "exception. Add the kind that controller speaks to ControllerKind rather "
                "than letting the command be dropped."
            )
        targets = msg.get("joint_targets")
        if not isinstance(targets, list) or not targets:
            # Distinct from the above: the HAL had nothing to send this tick.
            log.debug("hal.transport.empty_command", topic=topic)
            return
        raw_names = msg.get("joint_names")
        names = (
            [str(n) for n in raw_names]
            if isinstance(raw_names, list) and raw_names
            else list(self._joint_names)
        )
        last_step = targets[-1]
        if not isinstance(last_step, list) or len(last_step) != len(names):
            raise ROSConfigError(
                f"RosControlTransport: {topic!r} names {len(names)} joint(s) but the "
                f"chunk's final step has "
                f"{len(last_step) if isinstance(last_step, list) else 'a non-list'}."
            )

        if kind is ControllerKind.JOINT_COMMAND_TRAJECTORY:
            self._publish_joint_command_trajectory(publisher, topic, msg, names, targets)
            return

        if kind is ControllerKind.FORWARD_COMMAND:
            from std_msgs.msg import Float64MultiArray  # noqa: PLC0415  # reason: ROS-only dep

            # A forward controller takes a bare vector in the order its own
            # `joints` parameter declares — there is no room in the message for
            # names, so the HAL's ordering is the whole contract. The length
            # check above is therefore the only guard available.
            command = Float64MultiArray()
            command.data = [float(v) for v in last_step]
            self._send(publisher, topic, command)
            return

        from trajectory_msgs.msg import (  # noqa: PLC0415  # reason: ROS-only dep
            JointTrajectory,
            JointTrajectoryPoint,
        )

        # Every row of the chunk becomes a point, evenly spaced up to the
        # chunk's deadline, so the controller interpolates through the chunk's
        # shape rather than driving a straight line to its last row. A
        # single-row tick (what the chunked executor emits) is one point at
        # one control period. Rows are validated against the final one above:
        # a ragged chunk is a HAL bug, not something to publish partially.
        total_s = self._time_from_start_s(msg, topic)
        traj = JointTrajectory()
        traj.joint_names = names
        step_s = total_s / len(targets)
        for i, row in enumerate(targets, start=1):
            if not isinstance(row, list) or len(row) != len(names):
                raise ROSConfigError(
                    f"RosControlTransport: {topic!r} chunk row {i - 1} has "
                    f"{len(row) if isinstance(row, list) else 'a non-list'} value(s) "
                    f"for {len(names)} joint(s)."
                )
            point = JointTrajectoryPoint()
            point.positions = [float(v) for v in row]
            seconds = step_s * i
            point.time_from_start.sec = int(seconds)
            point.time_from_start.nanosec = int((seconds - int(seconds)) * 1e9)
            traj.points.append(point)
        self._send(publisher, topic, traj)

    def _send(
        self,
        publisher: Any,  # noqa: ANN401  # reason: rclpy publisher is untyped without a ROS install
        topic: str,
        message: Any,  # noqa: ANN401  # reason: a ROS message of the topic's type
    ) -> None:
        """Publish one command, and say so when no controller can hear it.

        A command is sent once and not kept (VOLATILE). No subscriber is certain loss; a
        subscriber proves nothing: DDS counts a killed controller for up to 20 s.
        """
        if publisher.get_subscription_count() > 0:
            self._unheard.pop(topic, None)
        else:
            now = time.monotonic()
            if now - self._unheard.get(topic, -math.inf) >= _UNHEARD_LOG_PERIOD_S:
                self._unheard[topic] = now
                log.error(
                    "hal.command_unheard",
                    topic=topic,
                    controllers=list(self._controller_names),
                    detail="no controller listens on this topic: the command is lost",
                )
        publisher.publish(message)

    def unheard_topics(self) -> list[str]:
        """Command topics on which nobody listened when the newest command was sent."""
        return sorted(self._unheard)

    def state(self) -> dict[str, object]:
        """Return the newest joint state of the joints heard so far, in the HAL's order.

        A joint whose position never arrived is left out of `name` and of every
        channel: a stand-in 0.0 would read as a measured pose. The HAL matches by
        `name` and refuses a state that lacks one of its joints. `effort` is `[]`
        unless every listed joint carries a real effort value, so a driver that
        publishes no effort reads as "no effort channel" rather than as an
        unloaded gripper.
        """
        heard = [n for n in self._joint_names if n in self._latest]
        positions: list[float] = []
        velocities: list[float] = []
        efforts: list[float | None] = []
        for name in heard:
            p, v, e = self._latest[name]
            positions.append(p)
            velocities.append(v)
            efforts.append(e)
        complete = [e for e in efforts if e is not None]
        return {
            "name": heard,
            "position": positions,
            "velocity": velocities,
            "effort": complete if len(complete) == len(efforts) else [],
        }

    def last_arrival(self) -> float:
        """Oldest per-joint `time.monotonic()` arrival; 0.0 until every joint was heard.

        Per joint, not per message: a topic that keeps arriving but omits a joint
        goes stale, so the HAL refuses the state instead of reading an old or
        made-up value for it (the rule `InterbotixTransport.last_arrival` has).
        """
        if self.missing_joints():
            return 0.0
        return min(self._arrival[n] for n in self._joint_names)

    # ── ControllerStopSeam ────────────────────────────────────────────────────

    def deactivate_controllers(
        self, names: Sequence[str], *, timeout_s: float
    ) -> ControllerSwitchReport:
        """Deactivate `names` through `switch_controller` (STRICT), then confirm `inactive`.

        A `JointTrajectoryController` that is deactivated holds its last
        position command (zeroes velocity / effort ones), stops accepting
        trajectories on its topic and writes nothing until re-activated —
        verified against `ros2_controllers` jazzy — so this is the stop. The
        report's `ok` is the manager's `ok` **and** the post-switch listing.
        """
        return self._switch(names, activate=False, timeout_s=timeout_s)

    def activate_controllers(
        self, names: Sequence[str], *, timeout_s: float
    ) -> ControllerSwitchReport:
        """Activate `names` through `switch_controller` (STRICT), then confirm `active`."""
        return self._switch(names, activate=True, timeout_s=timeout_s)

    def swap_controllers(
        self,
        *,
        deactivate: Sequence[str],
        activate: Sequence[str],
        timeout_s: float,
    ) -> ControllerSwitchReport:
        """Deactivate `deactivate` and activate `activate` in ONE `switch_controller` request.

        Implements `ControllerSwapSeam` for robots whose hardware releases
        unclaimed joints: the hand-over happens inside one controller-manager
        switch, so no update cycle runs with the joints unclaimed. Requested
        STRICT (see `_STRICT`): a controller that cannot make its transition
        (an `activate` one not `inactive`, a `deactivate` one not `active`)
        refuses the whole request and nothing moves. `ok` is the manager's `ok`
        **and** a post-switch listing with every `deactivate` controller
        `inactive` and every `activate` controller `active`; `states` is that
        listing either way.
        """
        return self._switch_request(
            deactivate=tuple(deactivate),
            activate=tuple(activate),
            strictness=_STRICT,
            timeout_s=timeout_s,
        )

    def call_trigger(self, service: str, *, timeout_s: float) -> TriggerReport:
        """Call one declared `std_srvs/Trigger` service and return its response.

        Discovery and the call share one ``timeout_s`` deadline.

        Raises:
            ROSConfigError: If `service` was not declared at wire-up.
        """
        from openral_core.exceptions import ROSConfigError  # noqa: PLC0415

        client = self._trigger_clients.get(service)
        if client is None:
            raise ROSConfigError(
                f"RosControlTransport has no Trigger client for {service!r}; the HAL calls a "
                f"service it never declared in vendor_stop_services(). Declared: "
                f"{sorted(self._trigger_clients)}"
            )
        deadline = time.monotonic() + timeout_s
        if not client.wait_for_service(timeout_sec=timeout_s):
            return TriggerReport(success=False, message=f"{service} not available")
        future = client.call_async(client.srv_type.Request())
        spin_for_answer(self._helper, future, self._executor, deadline)
        if not future.done():
            return TriggerReport(success=False, message=f"{service} did not answer")
        exc = future.exception()
        if exc is not None:
            return TriggerReport(success=False, message=f"{service}: {exc}")
        response = future.result()
        return TriggerReport(success=bool(response.success), message=str(response.message))

    def publish_empty(self, topic: str) -> None:
        """Publish one `std_msgs/Empty` on a declared vendor-stop topic.

        Raises:
            ROSConfigError: If `topic` was not declared at wire-up.
        """
        from openral_core.exceptions import ROSConfigError  # noqa: PLC0415

        publisher = self._empty_pubs.get(topic)
        if publisher is None:
            raise ROSConfigError(
                f"RosControlTransport has no Empty publisher for {topic!r}; the HAL publishes "
                f"on a topic it never declared in vendor_stop_topics(). Declared: "
                f"{sorted(self._empty_pubs)}"
            )
        publisher.publish(self._empty_type())

    def configure_controller(self, name: str, *, timeout_s: float) -> bool:
        """Configure one loaded controller (`configure_controller`); True when the manager says ok.

        Part of `ControllerSwapSeam`: the STRICT swap is refused whole while its holding
        controller is `unconfigured`, so a HAL configures it before swapping.
        """
        deadline = time.monotonic() + timeout_s
        if not self._configure_client.wait_for_service(timeout_sec=timeout_s):
            return False
        request = self._configure_type.Request()
        request.name = name
        future = self._configure_client.call_async(request)
        spin_for_answer(self._helper, future, self._executor, deadline)
        if not future.done() or future.exception() is not None:
            return False
        return bool(future.result().ok)

    def controller_states(self, *, timeout_s: float) -> dict[str, str]:
        """Return `{name: state}` from `list_controllers`; empty if the manager did not answer."""
        deadline = time.monotonic() + timeout_s
        if not self._list_client.wait_for_service(timeout_sec=timeout_s):
            return {}
        future = self._list_client.call_async(self._list_type.Request())
        spin_for_answer(self._helper, future, self._executor, deadline)
        if not future.done() or future.exception() is not None:
            return {}
        return {str(c.name): str(c.state) for c in future.result().controller}

    def close(self) -> None:
        """Destroy the helper node (lifecycle cleanup)."""
        self._executor.remove_node(self._helper)
        self._helper.destroy_node()

    def _switch(
        self, names: Sequence[str], *, activate: bool, timeout_s: float
    ) -> ControllerSwitchReport:
        """One STRICT ``switch_controller`` call, confirmed via ``list_controllers``."""
        wanted = tuple(names)
        return self._switch_request(
            deactivate=() if activate else wanted,
            activate=wanted if activate else (),
            strictness=_STRICT,
            timeout_s=timeout_s,
        )

    def _switch_request(
        self,
        *,
        deactivate: tuple[str, ...],
        activate: tuple[str, ...],
        strictness: int,
        timeout_s: float,
    ) -> ControllerSwitchReport:
        """One ``switch_controller`` call, confirmed via ``list_controllers``.

        Service discovery, the switch and its confirmation share **one** ``timeout_s``
        deadline, so the call returns within the budget however the manager stalls.
        """
        wanted = deactivate + activate
        targets = {n: "inactive" for n in deactivate} | {n: "active" for n in activate}
        if not wanted:
            return ControllerSwitchReport(
                ok=False, controllers=wanted, detail="no controller names to switch"
            )
        deadline = time.monotonic() + timeout_s
        manager = f"{self._controller_manager}/switch_controller"
        if not self._switch_client.wait_for_service(timeout_sec=timeout_s):
            return ControllerSwitchReport(
                ok=False, controllers=wanted, detail=f"{manager} not available"
            )
        request = self._switch_type.Request()
        request.activate_controllers = list(activate)
        request.deactivate_controllers = list(deactivate)
        request.strictness = strictness
        request.activate_asap = True
        # The manager's own switch timeout stays the full budget: `0` would mean its 1 s
        # default (controller_manager 4.48.1 `switch_controller_cb`), and a manager that
        # aborts a nearly-applied stop because *our* budget is nearly spent helps nobody.
        # Our wait below is what is bounded.
        request.timeout.sec = int(timeout_s)
        request.timeout.nanosec = int((timeout_s - int(timeout_s)) * 1e9)
        future = self._switch_client.call_async(request)
        spin_for_answer(self._helper, future, self._executor, deadline)
        if not future.done():
            return ControllerSwitchReport(
                ok=False, controllers=wanted, detail=f"{manager} did not answer"
            )
        exc = future.exception()
        if exc is not None:
            return ControllerSwitchReport(ok=False, controllers=wanted, detail=f"{manager}: {exc}")
        response = future.result()
        # Confirmation gets only what is left of `timeout_s`: the whole stop is bounded by
        # the caller's budget, never a full extra window per phase.
        states = self._controller_states_of(wanted, timeout_s=_left(deadline))
        confirmed = all(states.get(n) == target for n, target in targets.items())
        # `message` joined the response after Humble; read it defensively.
        message = str(getattr(response, "message", "") or "")
        detail = (
            f"switch_controller ok={bool(response.ok)} {message}".strip() + f"; listed {states}"
        )
        return ControllerSwitchReport(
            ok=bool(response.ok) and confirmed, controllers=wanted, states=states, detail=detail
        )

    def _controller_states_of(self, names: Sequence[str], *, timeout_s: float) -> dict[str, str]:
        """Return ``{name: state}`` for ``names``, ``not_listed`` for any the manager omits."""
        listed = self.controller_states(timeout_s=timeout_s)
        return {n: listed.get(n, "not_listed") for n in names}

    # ── Kind-specific publishers ──────────────────────────────────────────────

    def _publish_twist(
        self,
        publisher: Any,  # noqa: ANN401  # reason: rclpy publisher is untyped without a ROS install
        topic: str,
        msg: dict[str, object],
    ) -> None:
        """Publish the command dict's ``twist`` as one ``geometry_msgs/Twist``.

        Raises:
            ROSConfigError: If ``twist`` is missing, not 6 values, or not finite —
                a velocity command this transport would have to guess at.
        """
        from geometry_msgs.msg import Twist  # noqa: PLC0415  # reason: ROS-only dep
        from openral_core.exceptions import ROSConfigError  # noqa: PLC0415

        raw = msg.get("twist")
        if not isinstance(raw, list | tuple) or len(raw) != _TWIST_DIM:
            raise ROSConfigError(
                f"RosControlTransport: {topic!r} is a twist topic and needs 'twist' as 6 "
                f"floats (vx, vy, vz, wx, wy, wz); got {raw!r}."
            )
        values = [float(v) for v in raw]
        if not all(math.isfinite(v) for v in values):
            raise ROSConfigError(f"RosControlTransport: non-finite twist for {topic!r}: {values}")
        twist = Twist()
        twist.linear.x, twist.linear.y, twist.linear.z = values[0], values[1], values[2]
        twist.angular.x, twist.angular.y, twist.angular.z = values[3], values[4], values[5]
        self._send(publisher, topic, twist)

    def _publish_joint_command_trajectory(
        self,
        publisher: Any,  # noqa: ANN401  # reason: rclpy publisher is untyped without a ROS install
        topic: str,
        msg: dict[str, object],
        names: list[str],
        targets: list[object],
    ) -> None:
        """Publish a chunk as ``isaac_ros_deploy_interfaces/JointCommandTrajectory``.

        NVIDIA's ``ForwardJointCommandController`` places step ``i`` at
        ``header.stamp + i * step_dt`` and interpolates linearly between steps;
        step 0 is reached at the stamp itself. So step 0 is the **measured**
        position of every named joint and the chunk's rows follow, evenly
        spaced up to the HAL's deadline — the same "interpolate from where the
        robot is" semantics a ``JointTrajectory`` gets from its controller.
        ``kp`` / ``kd`` stay empty, so the controller's configured gains apply.

        Raises:
            ROSConfigError: A ragged chunk, or a joint whose measured position
                has never arrived on the state topic (no step 0 to start from).
        """
        from builtin_interfaces.msg import Duration  # noqa: PLC0415  # reason: ROS-only dep
        from isaac_ros_deploy_interfaces.msg import (  # noqa: PLC0415  # reason: vendor ROS-only dep
            JointCommandTrajectory,
        )
        from openral_core.exceptions import ROSConfigError  # noqa: PLC0415

        unheard = [n for n in names if n not in self._latest]
        if unheard:
            raise ROSConfigError(
                f"RosControlTransport: no measured position yet for {unheard} on "
                f"{self._joint_state_topic}; a JointCommandTrajectory to {topic!r} must start "
                "from where the robot is, so the command is refused rather than started "
                "from an assumed pose."
            )
        rows: list[list[float]] = [[self._latest[n][0] for n in names]]
        for i, row in enumerate(targets):
            if not isinstance(row, list) or len(row) != len(names):
                raise ROSConfigError(
                    f"RosControlTransport: {topic!r} chunk row {i} has "
                    f"{len(row) if isinstance(row, list) else 'a non-list'} value(s) "
                    f"for {len(names)} joint(s)."
                )
            rows.append([float(v) for v in row])
        step_s = self._time_from_start_s(msg, topic) / len(targets)
        traj = JointCommandTrajectory()
        traj.header.stamp = self._node.get_clock().now().to_msg()
        step_dt = Duration()
        step_dt.sec = int(step_s)
        step_dt.nanosec = int((step_s - int(step_s)) * 1e9)
        traj.step_dt = step_dt
        traj.names = list(names)
        traj.position = [v for row in rows for v in row]
        traj.horizon = len(rows)
        self._send(publisher, topic, traj)

    # ── Introspection ─────────────────────────────────────────────────────────

    def seen_joints(self) -> set[str]:
        """Joint names that have actually appeared on the state topic."""
        return set(self._latest)

    def missing_joints(self) -> list[str]:
        """Expected joints the state topic has never reported."""
        return [n for n in self._joint_names if n not in self._latest]

    # ── Internals ─────────────────────────────────────────────────────────────

    def _time_from_start_s(self, msg: dict[str, object], topic: str) -> float:
        """Deadline of the chunk's last point, as the HAL supplied it.

        The HAL derives it from the manifest's ``action_spec.control_freq_hz``
        (``horizon / rate``); the controller's speed is
        ``(target - measured) / deadline``, so a wrong deadline is a wrong
        speed. There is deliberately no fallback: a 100 ms constant once lived
        here and asked a 30 Hz stream to cover each step in a third of its
        period (issue #303). A command without a deadline is refused.

        Raises:
            ROSConfigError: If the message carries no positive `time_from_start_s`.
        """
        from openral_core.exceptions import ROSConfigError  # noqa: PLC0415

        raw = msg.get("time_from_start_s")
        if isinstance(raw, int | float) and float(raw) > 0.0:
            return float(raw)
        raise ROSConfigError(
            f"RosControlTransport: the command for {topic!r} carries no positive "
            f"'time_from_start_s' (got {raw!r}). A JointTrajectory without a deadline "
            "would be driven at an arbitrary speed; the HAL derives it from the "
            "manifest's action_spec.control_freq_hz, so declare that field."
        )

    def _on_joint_state(self, msg: Any) -> None:  # noqa: ANN401  # reason: duck-typed sensor_msgs/JointState keeps this module ROS-free at import
        """Merge one `sensor_msgs/JointState` into the cache, by name.

        A name without a position is skipped: it is not a reading of that joint.
        """
        names = list(getattr(msg, "name", []))
        positions = list(getattr(msg, "position", []))
        velocities = list(getattr(msg, "velocity", []))
        efforts = list(getattr(msg, "effort", []))
        now = time.monotonic()
        for i, name in enumerate(names[: len(positions)]):
            self._latest[str(name)] = (
                positions[i],
                velocities[i] if i < len(velocities) else 0.0,
                efforts[i] if i < len(efforts) else None,
            )
            self._arrival[str(name)] = now


def spin_for_answer(
    helper: Any,  # noqa: ANN401  # reason: rclpy Node is untyped
    future: Any,  # noqa: ANN401  # reason: rclpy Future is untyped
    executor: Any,  # noqa: ANN401  # reason: rclpy Executor is untyped
    deadline: float,
) -> None:
    """Spin ``helper`` until ``future`` is done or ``time.monotonic()`` is past ``deadline``.

    In short waits: Python raises a signal's ``KeyboardInterrupt`` only between two of them.
    In one long wait, a service that took the request and ended would hold a Ctrl+C until the
    deadline, and the HAL's exit would have no time left for its stop.
    """
    import rclpy  # noqa: PLC0415  # reason: this module imports without ROS 2

    while True:
        left_s = _left(deadline)
        rclpy.spin_until_future_complete(
            helper, future, executor=executor, timeout_sec=min(left_s, _LOOK_AGAIN_S)
        )
        if future.done() or left_s <= _LOOK_AGAIN_S:
            return


def _left(deadline: float) -> float:
    """Seconds left before a ``time.monotonic()`` deadline, floored at zero."""
    return max(0.0, deadline - time.monotonic())


def _message_type(kind: ControllerKind) -> type:
    """Return the ROS message class one `ControllerKind` is commanded with.

    Imported at call time so this module still imports without a ROS 2
    installation (unit tests, docs builds, CI lanes with no rclpy). Each class is
    bound to an explicitly annotated local on the way out: with no ROS 2 install
    to import from, mypy sees these as `Any`, and returning `Any` from a
    `-> type` function is exactly what `--strict` rejects.

    Raises:
        ROSConfigError: For a kind with no message mapping. Unreachable while
            the enum and this function agree; it exists so that adding a member
            without teaching this function fails at wire-up rather than
            publishing a plausible-but-wrong type onto the actuation path.
    """
    from openral_core.exceptions import ROSConfigError  # noqa: PLC0415

    message_type: type
    if kind is ControllerKind.JOINT_TRAJECTORY:
        from trajectory_msgs.msg import JointTrajectory  # noqa: PLC0415  # reason: ROS-only dep

        message_type = JointTrajectory
        return message_type
    if kind is ControllerKind.FORWARD_COMMAND:
        from std_msgs.msg import Float64MultiArray  # noqa: PLC0415  # reason: ROS-only dep

        message_type = Float64MultiArray
        return message_type
    if kind is ControllerKind.JOINT_COMMAND_TRAJECTORY:
        from isaac_ros_deploy_interfaces.msg import (  # noqa: PLC0415  # reason: vendor ROS-only dep
            JointCommandTrajectory,
        )

        message_type = JointCommandTrajectory
        return message_type
    if kind is ControllerKind.TWIST:
        from geometry_msgs.msg import Twist  # noqa: PLC0415  # reason: ROS-only dep

        message_type = Twist
        return message_type
    raise ROSConfigError(  # pragma: no cover - guarded by test_every_controller_kind_maps
        f"RosControlTransport has no message type for ControllerKind {kind!r}. "
        "Add one here in the same change that adds the enum member."
    )
