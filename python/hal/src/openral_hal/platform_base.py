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
        if self._cmd_vel_topic is not None:
            self._pub = node.create_publisher(Twist, self._cmd_vel_topic, 1)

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

    def disconnect(self) -> None:
        """Stop the base and release its ROS endpoints; idempotent.

        The endpoints live on the lifecycle node, which outlives this HAL across a
        cleanup/configure cycle, so a kept subscription would feed a dead instance
        beside the new one's.
        """
        try:
            if self._connected and self._pub is not None:
                self._pub.publish(self._twist_type())
        finally:  # a failed stop publish still releases this HAL's endpoints
            self._connected = False
            if self._node is not None:
                if self._sub is not None:
                    self._node.destroy_subscription(self._sub)
                if self._pub is not None:
                    self._node.destroy_publisher(self._pub)
            self._sub = self._pub = None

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
        msg = self._twist_type()
        msg.linear.x, msg.linear.y, msg.angular.z = vx, vy, wz
        self._pub.publish(msg)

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
                self._pub.publish(self._twist_type())  # do not leave the last twist standing
                raise ROSCapabilityMismatch(
                    f"PlatformBaseHAL on '{self.description.name}': {others} other publisher(s) "
                    f"on {self._cmd_vel_topic!r} can drive the base around the safety kernel. "
                    "Only this node may publish there."
                )
        return (vx, vy, vz, wx, wy, wz)

    def estop(self) -> None:
        """Command zero twist, then raise.

        The platform's own E-stop chain is the authority over its motors. This
        only stops OpenRAL from commanding motion; an odometry-only part has none to stop.
        """
        if self._pub is not None:
            self._pub.publish(self._twist_type())
        raise ROSEStopRequested(f"Emergency stop on the base of '{self.description.name}'.")
