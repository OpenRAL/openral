"""A mobile base driven by its own platform stack, seen through odometry and a twist topic.

Some mobile bases ship their own drive stack. OpenAMRobot's platform runs a
micro-ROS motor board and a ``robot_localization`` EKF (``openamr-platform-sw``
``real_bringup.launch.py``). OpenRAL does not replace that stack; it talks to it:

* the base pose and velocity come from the platform's ``nav_msgs/Odometry``;
* ``BODY_TWIST`` is published as ``geometry_msgs/Twist`` on ``cmd_vel_topic``, only
  when one is configured.

Without ``cmd_vel_topic`` (the default) the part is odometry-only: it creates no
publisher, a zero twist is a no-op and any non-zero twist is refused with
``ROSCapabilityMismatch`` before any part of a composite moves. A platform whose final
base command passes through its own arbitration (OpenAMRobot: ``twist_mux``, a
software stop, a smoother and ``collision_monitor``) has no input OpenRAL may publish
on until the platform defines a reviewed, arbitrated one with its own priority,
timeout, stale-message rejection and stop behaviour. Publishing onto a remapped copy of
its final ``/cmd_vel`` would bypass that chain.

On ``deploy run`` the platform owns navigation (ADR-0127 Decision 1): it publishes
``/odom`` and ``odom -> base`` itself, OpenRAL attaches no ``MobileBaseBridge`` and runs no
Nav2 of its own, so the part reads the platform's ``/odom`` directly (the default
``odom_topic``).

The platform's Nav2 drives the base only through this part. With ``nav_twist_topic`` set, the
deploy relays the twist the platform's navigation publishes there to the safety kernel, and
the part publishes the accepted one on ``cmd_vel_topic``. Without it a ``navigate_to_pose``
goal is refused (``openral_hal.mobile_base_bridge.base_motion_refusal``). The part refuses a
non-zero twist while anything else publishes on ``cmd_vel_topic``: that would be a second
path to the motors, around the kernel.

A platform keeps driving on the last twist it got. So the part keeps a twist for at most
``_TWIST_HOLD_S``: when no accepted one follows (the safety kernel hangs, the relay is gone),
it sends zero itself, from a thread of its own that a stuck arm driver does not block. Only
the platform can cover the rest, this process dying: it must time out a silent input.

The part's joints are the robot's three planar base joints; their positions are the
odometry pose (x, y, yaw).
"""

from __future__ import annotations

import math
import threading
import time
from typing import Any

import structlog
from openral_core import BODY_TWIST_DIM, RobotDescription
from openral_core.exceptions import (
    ROSCapabilityMismatch,
    ROSConfigError,
    ROSEStopRequested,
    ROSPerceptionStale,
    ROSRuntimeError,
)
from openral_core.schemas import Action, ControlMode, JointState

__all__ = ["PlatformBaseHAL"]

log = structlog.get_logger(__name__)

_UNACTUATED_TWIST_EPS = 1e-6
_PLANAR_BASE_DOF = 3
#: A twist drives this long without a new one: as the simulated bases do (``sim_attached``
#: ``_BASE_TWIST_HOLD_NS``) and ``diff_drive_controller`` (``cmd_vel_timeout``).
_TWIST_HOLD_S = 0.5
_HOLD_CHECK_S = 0.05
#: The zero twist is repeated, one per check: the platform may listen best-effort.
_HOLD_ZEROS = 5
#: The last zero before the HAL ends waits this long to be confirmed. With its repeats within the
#: HAL process's own limit at exit (``lifecycle._REAL_DISCONNECT_LIMIT_S``).
_STOP_ACK_LIMIT_S = 1.0
#: How long the graph may take to show this part's own publisher.
_ENDPOINT_LIMIT_S = 2.0


class PlatformBaseHAL:
    """Planar base part over a platform's odometry and twist topics (see module doc).

    Args:
        description: Description whose joints are the three ``base_joints``.
        odom_topic: The platform's ``nav_msgs/Odometry``.
        cmd_vel_topic: An arbitrated ``geometry_msgs/Twist`` input the platform
            defines for OpenRAL; ``None`` (default) leaves the part odometry-only.
        nav_twist_topic: Where the platform's navigation publishes its twist for OpenRAL to
            check (read by the deploy, not here). Needs ``cmd_vel_topic``.
        staleness_limit_s: Odometry older than this fails ``read_state``.

    Raises:
        ROSConfigError: The description does not declare three base joints, or
            ``nav_twist_topic`` is set without a different ``cmd_vel_topic``.
    """

    def __init__(
        self,
        *,
        description: RobotDescription,
        odom_topic: str = "/odom",
        cmd_vel_topic: str | None = None,
        nav_twist_topic: str | None = None,
        staleness_limit_s: float = 0.5,
    ) -> None:
        """Store the wiring; ROS resources are created at ``attach_ros_node``."""
        if not description.base_joints or len(description.base_joints) != _PLANAR_BASE_DOF:
            raise ROSConfigError(
                f"PlatformBaseHAL needs base_joints [x, y, yaw]; got {description.base_joints}"
            )
        if nav_twist_topic is not None and (
            cmd_vel_topic is None or nav_twist_topic.lstrip("/") == cmd_vel_topic.lstrip("/")
        ):
            raise ROSConfigError(
                f"PlatformBaseHAL: nav_twist_topic {nav_twist_topic!r} needs a different "
                f"cmd_vel_topic for the checked twist; got {cmd_vel_topic!r}."
            )
        self.description = description
        self._odom_topic = odom_topic
        self._cmd_vel_topic = cmd_vel_topic
        self._staleness_limit_s = staleness_limit_s
        self._differential = description.base_kinematics == "differential"
        self._node: Any = None
        self._pub: Any = None
        self._sub: Any = None
        self._lock = threading.Lock()
        self._pose: tuple[float, float, float] | None = None
        self._twist: tuple[float, float, float, float, float, float] = (0.0,) * 6
        self._arrival = 0.0
        self._connected = False
        self._stop_owed = False  # connected with a twist topic, last zero twist not yet sent
        self._drive_lock = threading.Lock()  # a late zero must not follow a newer twist
        self._driven_at: float | None = None  # the last twist that moves; None: it stands
        self._hold_watch: threading.Thread | None = None
        self._watch_ends = threading.Event()

    def attach_ros_node(self, node: Any) -> None:  # noqa: ANN401  # reason: rclpy node
        """Create the odometry subscription, and the twist publisher if configured."""
        from geometry_msgs.msg import Twist  # noqa: PLC0415  # reason: ROS-only import
        from nav_msgs.msg import Odometry  # noqa: PLC0415
        from rclpy.qos import QoSProfile, ReliabilityPolicy  # noqa: PLC0415

        self._node = node
        self._twist_type = Twist
        self._sub = node.create_subscription(
            Odometry,
            self._odom_topic,
            self._on_odom,
            QoSProfile(depth=10, reliability=ReliabilityPolicy.BEST_EFFORT),
        )
        if self._cmd_vel_topic is None:
            return
        try:
            self._pub = node.create_publisher(Twist, self._cmd_vel_topic, 1)
            self._await_own_publisher(node)
        except Exception:
            # The node may be configured again, with a new HAL: a publisher left here would
            # count as another one that drives the base.
            self._release_endpoints()
            raise

    def _await_own_publisher(self, node: Any) -> None:  # noqa: ANN401  # reason: rclpy node
        """Return once the graph shows this part's publisher, some milliseconds after creation.

        ``check_action`` takes it off the count of publishers. Uncounted, it would hide another.
        """
        own = (node.get_name(), node.get_namespace())
        deadline = time.monotonic() + _ENDPOINT_LIMIT_S
        while own not in [
            (p.node_name, p.node_namespace)
            for p in node.get_publishers_info_by_topic(self._cmd_vel_topic)
        ]:
            if time.monotonic() > deadline:
                raise ROSRuntimeError(
                    f"PlatformBaseHAL: its own publisher on {self._cmd_vel_topic!r} does not "
                    "appear on the ROS graph, so it cannot tell whether another one drives."
                )
            time.sleep(0.002)

    def _on_odom(self, msg: Any) -> None:  # noqa: ANN401  # reason: nav_msgs/Odometry
        p, q, t = msg.pose.pose.position, msg.pose.pose.orientation, msg.twist.twist
        yaw = math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))
        with self._lock:
            self._pose = (float(p.x), float(p.y), yaw)
            self._twist = (t.linear.x, t.linear.y, 0.0, 0.0, 0.0, t.angular.z)
            self._arrival = time.monotonic()

    def connect(self) -> None:
        """Require the node; odometry freshness is checked at ``read_state``."""
        if self._node is None:
            raise ROSRuntimeError(
                "PlatformBaseHAL needs attach_ros_node before connect "
                "(the HAL lifecycle node provides it)."
            )
        self._connected = True
        self._stop_owed = self._pub is not None
        if self._pub is not None and self._hold_watch is None:
            self._watch_ends.clear()
            self._hold_watch = threading.Thread(
                target=self._watch_hold, name="platform_base_hold", daemon=True
            )
            self._hold_watch.start()

    def disconnect(self) -> None:
        """Stop the base and release its ROS endpoints; idempotent.

        The endpoints live on the lifecycle node, which outlives this HAL across a
        cleanup/configure cycle, so a kept subscription would feed a dead instance
        beside the new one's.
        """
        try:
            if self._stop_owed:
                self._stop_base()
                self._stop_owed = False
        finally:  # a failed stop still releases this HAL's endpoints
            self._connected = False
            self._watch_ends.set()
            if self._hold_watch is not None:
                self._hold_watch.join()
                self._hold_watch = None
            self._release_endpoints()

    def _release_endpoints(self) -> None:
        if self._sub is not None:
            self._node.destroy_subscription(self._sub)
        if self._pub is not None:
            self._node.destroy_publisher(self._pub)
        self._sub = self._pub = None

    def _stop_base(self, limit_s: float = math.inf) -> bool:
        """Repeat the zero twist, and wait until every subscriber has it; whether they do.

        The first zero goes out at once. All else ends within ``limit_s``: the pauses take at
        most half of it, the confirmation what is left.

        Needs the node's context to be up: the HAL process keeps it so when a signal ends it
        (``lifecycle._run_hal_node``). Only the platform itself can stop the base when this
        process is killed: it must time out a silent input. A stop that nobody took is logged;
        one that never got out also raises, unless the context is down or nothing drives.
        """
        from rclpy.duration import Duration  # noqa: PLC0415  # reason: ROS-only import

        deadline = time.monotonic() + limit_s
        pause_s = min(_HOLD_CHECK_S, limit_s / (2 * _HOLD_ZEROS))
        delivered = sent = False
        failure: Exception | None = None
        if self._pub is not None and self._node.context.ok():
            for _ in range(_HOLD_ZEROS):
                try:
                    self._drive(0.0, 0.0, 0.0)
                    sent = True
                except Exception as exc:  # reason: the next repeat may still get out
                    failure = exc
                    log.error("platform_base.stop_not_sent", error=str(exc))
                left_s = deadline - time.monotonic()
                if left_s <= 0:
                    break
                time.sleep(min(pause_s, left_s))
            if sent and self._pub.get_subscription_count() == 0:
                log.warning("platform_base.stop_no_subscriber", topic=self._cmd_vel_topic)
                return True
            # Never below zero: rclpy waits without end for that.
            ack_limit_s = max(0.0, min(_STOP_ACK_LIMIT_S, deadline - time.monotonic()))
            delivered = sent and self._pub.wait_for_all_acked(Duration(seconds=ack_limit_s))
        delivered = delivered and self._node.context.ok()
        if not delivered:
            log.critical(
                "platform_base.stop_not_delivered",
                topic=self._cmd_vel_topic,
                hint="If the base still moves, press the independent E-STOP.",
            )
        if failure is not None and not sent:
            raise failure  # the caller must not take this for a clean disconnect
        return delivered

    def _watch_hold(self) -> None:
        """Send zero once the last twist is older than ``_TWIST_HOLD_S`` (its own thread)."""
        zeros = 0
        while not self._watch_ends.wait(_HOLD_CHECK_S):
            expired, failed = False, ""
            with self._drive_lock:
                driven = self._driven_at
                if driven is not None and time.monotonic() - driven > _TWIST_HOLD_S:
                    self._driven_at, zeros, expired = None, _HOLD_ZEROS, True
                elif driven is not None:
                    zeros = 0  # driven again
                if zeros:
                    try:
                        self._pub.publish(self._twist_type())
                        zeros -= 1
                    except Exception as exc:  # reason: the watch must live on and try again
                        failed = str(exc)
            # Logged after the zero: writing a log line may block.
            if expired:
                log.warning(
                    "platform_base.twist_expired",
                    topic=self._cmd_vel_topic,
                    hold_s=_TWIST_HOLD_S,
                    hint="No accepted twist followed; the base is told to stop.",
                )
            if failed and self._node.context.ok():
                log.critical("platform_base.stop_not_sent", error=failed)

    @property
    def base_pose(self) -> tuple[float, float, float]:
        """The latest odometry ``(x, y, yaw)``."""
        return self._fresh()[0]

    @property
    def base_twist(self) -> tuple[float, float, float, float, float, float]:
        """The latest odometry body twist."""
        with self._lock:
            return self._twist

    def _fresh(self) -> tuple[tuple[float, float, float], float]:
        with self._lock:
            pose, arrival = self._pose, self._arrival
        age = time.monotonic() - arrival
        if pose is None or age > self._staleness_limit_s:
            raise ROSPerceptionStale(
                f"PlatformBaseHAL: no odometry on {self._odom_topic} within "
                f"{self._staleness_limit_s} s (age {age:.3f} s)."
            )
        return pose, arrival

    def read_state(self) -> JointState:
        """The base joints at the odometry pose."""
        if not self._connected:
            raise ROSRuntimeError("PlatformBaseHAL.read_state() while not connected.")
        (x, y, yaw), arrival = self._fresh()
        vx, vy, _, _, _, wz = self.base_twist
        # Odometry twist is in the body frame; base_x/base_y are odom-frame coordinates,
        # so their rates are the body velocity rotated by yaw.
        c, s = math.cos(yaw), math.sin(yaw)
        age_s = max(time.monotonic() - arrival, 0.0)
        return JointState(
            name=list(self.description.base_joints or []),
            position=[x, y, yaw],
            velocity=[c * vx - s * vy, s * vx + c * vy, wz],
            effort=[],  # odometry measures no effort; never zero-filled (JointState)
            # Wall clock, as every HAL stamps JointState; arrival stays monotonic for
            # the staleness check.
            stamp_ns=time.time_ns() - int(age_s * 1e9),
        )

    def send_action(self, action: Action) -> None:
        """Publish a ``BODY_TWIST``; refuse other modes and, on a diff base, any ``vy``.

        Odometry-only (no ``cmd_vel_topic``): a zero twist is a no-op, others are refused.
        """
        if not self._connected:
            raise ROSRuntimeError("PlatformBaseHAL.send_action() while not connected.")
        vx, vy, _vz, _wx, _wy, wz = self.check_action(action)
        if self._pub is None:
            return  # odometry-only; check_action refused any non-zero twist
        self._drive(vx, vy, wz)

    def _drive(self, vx: float, vy: float, wz: float) -> None:
        msg = self._twist_type()
        msg.linear.x, msg.linear.y, msg.angular.z = vx, vy, wz
        with self._drive_lock:
            if any((vx, vy, wz)):
                self._driven_at = time.monotonic()
                self._pub.publish(msg)
                return
            try:
                self._pub.publish(msg)
            except Exception:
                if self._driven_at is not None:
                    self._driven_at = -math.inf  # expired: ``_watch_hold`` sends it at once
                raise
            self._driven_at = None

    def check_action(self, action: Action) -> tuple[float, float, float, float, float, float]:
        """Refuse anything but an actuable ``BODY_TWIST``; return its twist.

        ``ComposedHAL`` asks this before commanding any part, so a joint target for
        the base (a whole-robot row) is refused before the arm has moved.
        """
        if action.control_mode != ControlMode.BODY_TWIST.value:
            raise ROSConfigError(
                f"PlatformBaseHAL drives the base by BODY_TWIST only; got {action.control_mode}."
            )
        if not action.body_twist or len(action.body_twist[-1]) != BODY_TWIST_DIM:
            raise ROSConfigError("PlatformBaseHAL: BODY_TWIST needs a 6-float row.")
        vx, vy, vz, wx, wy, wz = (float(v) for v in action.body_twist[-1])
        unactuated = (vy, vz, wx, wy) if self._differential else (vz, wx, wy)
        if any(abs(v) > _UNACTUATED_TWIST_EPS for v in unactuated):
            raise ROSConfigError(
                f"PlatformBaseHAL ({self.description.base_kinematics} base) cannot actuate "
                f"{(vx, vy, vz, wx, wy, wz)}."
            )
        moving = any(abs(v) > _UNACTUATED_TWIST_EPS for v in (vx, vy, vz, wx, wy, wz))
        if self._cmd_vel_topic is None and moving:
            raise ROSCapabilityMismatch(
                f"PlatformBaseHAL on '{self.description.name}' is odometry-only: no "
                "cmd_vel_topic is configured, so OpenRAL has no arbitrated input to drive "
                "the base through. Base motion goes through the platform's own navigation."
            )
        if self._pub is not None and moving:
            others = self._node.count_publishers(self._pub.topic_name) - 1
            if others > 0:
                self._drive(0.0, 0.0, 0.0)  # do not leave the last twist standing
                raise ROSCapabilityMismatch(
                    f"PlatformBaseHAL on '{self.description.name}': {others} other publisher(s) "
                    f"on {self._cmd_vel_topic!r} can drive the base around the safety kernel. "
                    "Only this node may publish there."
                )
        return (vx, vy, vz, wx, wy, wz)

    def finish_estop(self, *, timeout_s: float) -> None:
        """``FinishEStopHAL``: the repeated, confirmed zero of ``disconnect``, at once.

        ``timeout_s`` bounds all of it but the first zero. Not confirmed, or
        too short for the usual pauses, it is left to ``disconnect``, which still follows.

        Raises:
            ROSEStopRequested: Always, unless no zero got out.
        """
        if self._stop_owed:
            hurried = timeout_s < 2 * _HOLD_ZEROS * _HOLD_CHECK_S
            self._stop_owed = not self._stop_base(timeout_s) or hurried
        raise ROSEStopRequested(f"Emergency stop on the base of '{self.description.name}'.")

    def estop(self) -> None:
        """Command zero twist, then raise.

        The platform's own E-stop chain is the authority over its motors. This
        only stops OpenRAL from commanding motion; an odometry-only part has none to stop.
        """
        if self._pub is not None:
            self._drive(0.0, 0.0, 0.0)
        raise ROSEStopRequested(f"Emergency stop on the base of '{self.description.name}'.")
