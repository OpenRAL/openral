"""Generic mobile-base ROS wiring for the manifest-driven HAL lifecycle node.

Sibling of ``SimSensorBridge``. Where the
sensor bridge owns cameras / depth / scan / viewer, this bridge owns the
**planar mobile base** streams every wheeled/holonomic robot needs:

1. **``/odom``** (``nav_msgs/Odometry``) — pose from the HAL's ``base_pose``
   (or the richer ``base_pose_6dof`` when the HAL surfaces a robocasa-style
   6-DoF proprio), twist from the HAL's latched ``base_twist``.
2. **``odom -> base_link`` TF** — the same transform on ``/tf`` (slam_toolbox +
   Nav2 resolve frames through TF).
3. **``/cmd_vel`` → ``BODY_TWIST``** — Nav2 / teleop publish
   ``geometry_msgs/Twist``; the bridge maps each message to a 6-vec BODY_TWIST
   ``Action`` and applies it via the node's
   ``_send_action_traced``. This path bypasses the safety kernel (Nav2's
   ``velocity_smoother`` caps velocity), so it exists in simulation only: on a
   real robot a navigation twist goes through
   ``twist_to_action_relay_node`` and the kernel (``base_motion_refusal``).

The manifest-driven ``ManifestHALLifecycleNode``
attaches this bridge in ``on_activate_post_subs`` **iff the manifest declares
``base_joints``** — so adding a mobile robot needs only that manifest field, no
per-robot lifecycle subclass (issue #191 Phase 3). Frame ids come from the
robot's ``RobotDescription`` (``odom_frame`` / ``base_frame``)
so nothing is hardcoded (CLAUDE.md §2 — TF2 is the only source of frames).

Lifted verbatim from the panda_mobile bespoke node's ``_publish_odom`` /
``_on_cmd_vel`` so nav-stack behaviour stays bit-identical.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

from openral_core.geometry import yaw_to_quat_xyzw
from openral_core.schemas import ControlMode

if TYPE_CHECKING:
    from openral_core import RobotDescription


def describes_mobile_base(description: RobotDescription) -> bool:
    """Whether ``description`` declares a planar mobile base.

    The single predicate behind "does something already own ``odom ->
    base_frame``?". ``ManifestHALLifecycleNode`` attaches a
    ``MobileBaseBridge`` on exactly this condition, so anything that must
    NOT publish a second parent for the base frame (the sim sensor bridge's
    static ``world -> base_frame`` root) has to ask the same question — a
    divergent test (e.g. reading ``footprint_radius``, a Nav2 tuning knob a
    mobile robot may legitimately omit) splits ``/tf`` into two unconnected
    trees and makes ``map`` unreachable.

    Args:
        description: The robot manifest.

    Returns:
        ``True`` when the manifest declares ``base_joints``.

    Example:
        >>> from openral_hal.panda_mobile import PANDA_MOBILE_DESCRIPTION
        >>> describes_mobile_base(PANDA_MOBILE_DESCRIPTION)
        True
    """
    return bool(description.base_joints)


def platform_owns_navigation(description: RobotDescription, *, hal_mode: str) -> bool:
    """Whether the robot's own platform owns navigation in this deploy (ADR-0127 Decision 1).

    The deploy command decides; there is no setting. ``deploy sim`` keeps OpenRAL's SLAM,
    Nav2 and ``MobileBaseBridge``. ``deploy run`` (``hal_mode="real"``) of a robot with a
    mobile base leaves navigation, localization, ``/odom``, ``odom -> base`` and the final
    ``/cmd_vel`` to the platform's own stack: OpenRAL launches neither SLAM nor Nav2 and
    attaches no ``MobileBaseBridge``. It sends the platform's server a ``navigate_to_pose``
    goal only when that server's twist goes through the safety kernel
    (``base_motion_refusal``). Today ``openamrobot_v2`` is the only manifest with a mobile
    base and a real HAL.

    Args:
        description: The robot manifest.
        hal_mode: The deploy's HAL mode, ``"sim"`` or ``"real"``.

    Returns:
        ``True`` for a real deploy of a manifest that declares ``base_joints``.

    Example:
        >>> from openral_hal.panda_mobile import PANDA_MOBILE_DESCRIPTION
        >>> platform_owns_navigation(PANDA_MOBILE_DESCRIPTION, hal_mode="sim")
        False
        >>> platform_owns_navigation(PANDA_MOBILE_DESCRIPTION, hal_mode="real")
        True
    """
    return hal_mode == "real" and describes_mobile_base(description)


def platform_nav_routes(parameters: Mapping[str, object]) -> list[tuple[object, object, object]]:
    """Where HAL construction parameters send a platform's navigation twist.

    One ``(entry, nav_twist_topic, cmd_vel_topic)`` for each part that names a
    ``nav_twist_topic``. A top-level one has entry ``None``: it reaches a HAL that is a
    ``PlatformBaseHAL`` itself.

    Example:
        >>> platform_nav_routes({"nav_twist_topic": "/nav", "cmd_vel_topic": "/drive"})
        [(None, '/nav', '/drive')]
        >>> platform_nav_routes({"port": "/dev/ttyUSB0"})
        []
    """
    parts = parameters.get("parts")
    parts = [p for p in parts if isinstance(p, dict)] if isinstance(parts, list) else []
    named = [(None, parameters), *((str(p.get("entry")), p.get("params")) for p in parts)]
    return [
        (entry, params["nav_twist_topic"], params.get("cmd_vel_topic"))
        for entry, params in named
        if isinstance(params, Mapping) and params.get("nav_twist_topic")
    ]


def platform_nav_twist_topic(description: RobotDescription) -> str | None:
    """The topic a platform's own navigation publishes its twist on for OpenRAL to check.

    Set as ``nav_twist_topic`` in the base part's ``params`` (``PlatformBaseHAL``), together
    with ``cmd_vel_topic``. The deploy then relays it to the safety kernel, and the HAL
    publishes what the kernel accepts on ``cmd_vel_topic``. ``None``: the platform's twist
    never passes OpenRAL.
    """
    parameters = description.hal.parameters
    routes = platform_nav_routes(parameters.defaults) if parameters is not None else []
    return next((str(nav) for entry, nav, cmd_vel in routes if entry and cmd_vel), None)


def twist_relay_refusal(description: RobotDescription, *, hal_mode: str) -> str:
    """Why ``twist_to_action_relay_node`` does not start for this robot; ``""`` when it does.

    The node runs this check itself, and ``base_motion_refusal`` calls a base routed only when
    it passes: a relay that exits at start leaves the twist unchecked.

    Args:
        description: The robot manifest.
        hal_mode: The deploy's HAL mode, ``"sim"`` or ``"real"``.

    Example:
        >>> from openral_hal.panda_mobile import PANDA_MOBILE_DESCRIPTION
        >>> twist_relay_refusal(PANDA_MOBILE_DESCRIPTION, hal_mode="sim")[:39]
        "'panda_mobile' declares base_joints, so"
    """
    name = description.name
    if description.base_joints and hal_mode != "real":
        return (
            f"{name!r} declares base_joints, so in sim MobileBaseBridge already consumes "
            "/cmd_vel (ADR-0040/0099); relaying too would double-actuate every command"
        )
    if ControlMode.BODY_TWIST not in description.capabilities.supported_control_modes:
        return f"{name!r} does not support body_twist"
    safety = description.safety
    if safety.max_base_linear_speed_m_s is None or safety.max_base_angular_speed_rad_s is None:
        # The kernel skips an unset bound, so the relay would add no speed limit at all
        # (hazard-log Entry 060 Amendment 1, ruling 1).
        return (
            f"{name!r} does not declare both safety.max_base_linear_speed_m_s and "
            "safety.max_base_angular_speed_rad_s; the kernel would not bound the relayed twist"
        )
    return ""


def base_motion_refusal(description: RobotDescription, *, hal_mode: str, enable_nav2: bool) -> str:
    """Why this deploy may not start a server that drives the base; ``""`` when it may.

    On a real robot every motion passes the safety kernel. A navigation goal starts a server
    that streams its own twist, so it is accepted only where the deploy relays that twist to
    the kernel: OpenRAL's own Nav2 (``enable_nav2``, always relayed on real hardware) or a
    platform whose base part declares ``platform_nav_twist_topic``, and only when that relay
    starts for this robot (``twist_relay_refusal``). The runner and the
    reasoner palette refuse a ``RosIntegration.moves_base_itself`` skill with this text.

    Args:
        description: The robot manifest.
        hal_mode: The deploy's HAL mode, ``"sim"`` or ``"real"``.
        enable_nav2: Whether the deploy starts OpenRAL's own Nav2.

    Example:
        >>> from openral_hal.panda_mobile import PANDA_MOBILE_DESCRIPTION
        >>> base_motion_refusal(PANDA_MOBILE_DESCRIPTION, hal_mode="sim", enable_nav2=True)
        ''
        >>> base_motion_refusal(PANDA_MOBILE_DESCRIPTION, hal_mode="real", enable_nav2=False)[:30]
        "robot 'panda_mobile': its navi"
    """
    if hal_mode != "real":
        return ""
    if enable_nav2 or platform_nav_twist_topic(description) is not None:
        broken = twist_relay_refusal(description, hal_mode=hal_mode)
        if not broken:
            return ""
        fix = f"correct the robot manifest, the relay refuses to start: {broken}"
    elif describes_mobile_base(description):
        fix = (
            "the platform publishes its navigation twist on a topic of its own and takes the "
            "checked one on another; set nav_twist_topic and cmd_vel_topic on the base part"
        )
    else:
        fix = "run OpenRAL's own Nav2 (enable_nav2), whose twist the deploy relays"
    return (
        f"robot {description.name!r}: its navigation would drive the real base without the "
        "safety kernel checking the velocity, so it works in simulation only (openral deploy "
        f"sim). To allow it here, route the velocity to the kernel first: {fix} "
        "(packages/openral_nav2_bringup/README.md)"
    )


class MobileBaseBridge:
    """Owns ``/odom`` + ``odom->base_link`` TF + ``/cmd_vel``→BODY_TWIST for a node.

    Attach from a lifecycle node's ``on_activate_post_subs`` when the robot has a
    planar base (``RobotDescription.base_joints``); call ``teardown`` from
    ``on_deactivate_pre_teardown``. The HAL must expose ``base_pose``
    (``(x, y, yaw)``); ``base_pose_6dof()`` and ``base_twist`` are used when
    present and degrade gracefully when absent.
    """

    def __init__(
        self,
        node: Any,
        hal: Any,
        description: RobotDescription,
        *,
        odom_rate_hz: float = 20.0,
        cmd_vel_topic: str = "/cmd_vel",
        proprio: Any = None,
    ) -> None:
        """Bind node + HAL + manifest; opens no publishers until ``setup``.

        ``proprio``: when supplied (sim-attached HALs), odom is NOT
        published from a timer on the executor thread — that thread is busy
        stepping/rendering the sim, which starved ``odom->base_link`` to ~1.8 Hz.
        Instead the node's dedicated publisher thread calls
        ``publish_from_snapshot``, which reads this plain-data snapshot rather
        than the simulator. ``None`` (real HALs) keeps the legacy odom timer
        reading ``hal.base_pose`` directly.
        """
        self._node = node
        self._hal = hal
        self._description = description
        self._odom_rate_hz = odom_rate_hz
        self._cmd_vel_topic = cmd_vel_topic
        self._proprio = proprio
        self._odom_frame = description.odom_frame
        self._base_frame = description.base_frame
        self._odom_pub: Any = None
        self._tf_broadcaster: Any = None
        self._odom_timer: Any = None
        self._cmd_vel_sub: Any = None

    def setup(self) -> None:
        """Create the ``/odom`` publisher + TF broadcaster + timer + ``/cmd_vel`` sub."""
        from nav_msgs.msg import Odometry
        from rclpy.qos import QoSDurabilityPolicy, QoSProfile, QoSReliabilityPolicy
        from tf2_ros import TransformBroadcaster

        # /odom is RELIABLE — Nav2 wants every sample.
        odom_qos = QoSProfile(
            reliability=QoSReliabilityPolicy.RELIABLE,
            durability=QoSDurabilityPolicy.VOLATILE,
            depth=10,
        )
        self._odom_pub = self._node.create_publisher(Odometry, "/odom", odom_qos)
        self._tf_broadcaster = TransformBroadcaster(self._node)
        # Sim-attached HALs publish odom from the node's dedicated
        # thread (``publish_from_snapshot``); only the legacy (real-HAL /
        # in-process-twin) path drives it from a timer on the executor thread.
        if self._proprio is None:
            self._odom_timer = self._node.create_timer(
                1.0 / max(self._odom_rate_hz, 1.0), self._publish_odom
            )

        # /cmd_vel → BODY_TWIST bridge (out-of-scope path). Empty topic
        # disables the subscription (purely Action-driven).
        if self._cmd_vel_topic:
            from geometry_msgs.msg import Twist

            cmd_vel_qos = QoSProfile(
                reliability=QoSReliabilityPolicy.RELIABLE,
                durability=QoSDurabilityPolicy.VOLATILE,
                depth=1,
            )
            self._cmd_vel_sub = self._node.create_subscription(
                Twist, self._cmd_vel_topic, self._on_cmd_vel, cmd_vel_qos
            )
        self._node.get_logger().info(
            f"MobileBaseBridge: /odom @ {self._odom_rate_hz:.1f} Hz, "
            f"TF {self._odom_frame}->{self._base_frame}, "
            f"cmd_vel={self._cmd_vel_topic or '(disabled)'}"
        )

    def teardown(self) -> None:
        """Stop the timer + destroy the publishers/subscription. Idempotent."""
        if self._odom_timer is not None:
            self._odom_timer.cancel()
            self._odom_timer = None
        if self._odom_pub is not None:
            self._node.destroy_publisher(self._odom_pub)
            self._odom_pub = None
        self._tf_broadcaster = None
        if self._cmd_vel_sub is not None:
            self._node.destroy_subscription(self._cmd_vel_sub)
            self._cmd_vel_sub = None

    def publish_from_snapshot(self) -> None:
        """Publish one ``/odom`` + TF sample (dedicated-thread entry).

        Called from the node's publisher thread for sim-attached HALs; reads the
        proprio snapshot, never the simulator. Thin alias over ``_publish_odom``
        (which already branches on ``self._proprio``) so the threading contract is
        explicit at the call site.
        """
        self._publish_odom()

    def _publish_odom(self) -> None:
        """Construct + publish ``/odom`` and broadcast the ``odom->base_link`` TF."""
        if self._odom_pub is None or self._hal is None:
            return
        from nav_msgs.msg import Odometry

        # On the sim-attached path read the post-step snapshot (plain
        # data) so this control-group callback never touches the simulator off
        # the sim thread; the legacy path reads the HAL directly.
        if self._proprio is not None:
            frame = self._proprio.latest()
            if frame is None:
                return
            base_pose = frame.base_pose
            pose_6dof = frame.base_pose_6dof
            bt: tuple[float, ...] = frame.base_twist
        else:
            from openral_core.exceptions import ROSPerceptionStale

            getter = getattr(self._hal, "base_pose_6dof", None)
            try:
                pose_6dof = getter() if getter is not None else None
                base_pose = self._hal.base_pose
            except ROSPerceptionStale as exc:
                # A real base's odometry can be late (none yet at activation, an EKF
                # pause). Publishing nothing lets odom -> base go stale, so Nav2 stops
                # on its own TF timeout; raising here would kill the HAL node's
                # executor and leave the base on its last twist.
                self._node.get_logger().warning(
                    f"mobile_base_bridge: no /odom published: {exc}", throttle_duration_sec=2.0
                )
                return
            bt = getattr(self._hal, "base_twist", (0.0, 0.0, 0.0, 0.0, 0.0, 0.0))

        # Prefer a 6-DoF proprio (robocasa base pos+quat) so base_z carries the
        # platform height and any non-yaw rotation survives; fall back to the
        # planar (x, y, yaw) projection for the in-process digital twin / non-MJCF
        # backends. Without the 6-DoF path the downstream state assembler sees
        # base_z = 0 and the policy reaches at the wrong height.
        x, y, yaw = base_pose
        if pose_6dof is not None:
            (px, py, pz), (qx, qy, qz, qw) = pose_6dof
        else:
            px, py, pz = float(x), float(y), 0.0
            qx, qy, qz, qw = yaw_to_quat_xyzw(yaw)

        now = self._node.get_clock().now().to_msg()
        msg = Odometry()
        msg.header.stamp = now
        msg.header.frame_id = self._odom_frame
        msg.child_frame_id = self._base_frame
        msg.pose.pose.position.x = px
        msg.pose.pose.position.y = py
        msg.pose.pose.position.z = pz
        msg.pose.pose.orientation.x = qx
        msg.pose.pose.orientation.y = qy
        msg.pose.pose.orientation.z = qz
        msg.pose.pose.orientation.w = qw
        # Twist in the child (base_link) frame per REP-105 (``bt`` resolved above
        # from the snapshot or the HAL): the HAL's ``base_twist`` — a backend's own
        # held setpoint (``read_base_twist``: the G1 WBC command, the AMR twin's wheel
        # measurement), else a measured ``obs["base_twist"]`` (the Isaac bases), else the
        # latched command its exact Euler integration follows; absent → zero.
        msg.twist.twist.linear.x = float(bt[0])
        msg.twist.twist.linear.y = float(bt[1])
        msg.twist.twist.linear.z = float(bt[2])
        msg.twist.twist.angular.x = float(bt[3])
        msg.twist.twist.angular.y = float(bt[4])
        msg.twist.twist.angular.z = float(bt[5])
        self._odom_pub.publish(msg)

        self._broadcast_odom_tf(now, (px, py, pz), (qx, qy, qz, qw))

    def _broadcast_odom_tf(
        self,
        stamp: object,
        translation: tuple[float, float, float],
        rotation: tuple[float, float, float, float],
    ) -> None:
        """Broadcast the ``odom->base_link`` transform for the given pose."""
        if self._tf_broadcaster is None:
            return
        from geometry_msgs.msg import TransformStamped

        px, py, pz = translation
        qx, qy, qz, qw = rotation
        t = TransformStamped()
        t.header.stamp = stamp
        t.header.frame_id = self._odom_frame
        t.child_frame_id = self._base_frame
        t.transform.translation.x = px
        t.transform.translation.y = py
        t.transform.translation.z = pz
        t.transform.rotation.x = qx
        t.transform.rotation.y = qy
        t.transform.rotation.z = qz
        t.transform.rotation.w = qw
        self._tf_broadcaster.sendTransform(t)

    def _on_cmd_vel(self, msg: object) -> None:
        """Bridge ``geometry_msgs/Twist`` on ``/cmd_vel`` to a BODY_TWIST Action.

        Maps the message into the canonical 6-vec ``[vx, vy, vz, wx, wy, wz]`` —
        only ``linear.x`` / ``linear.y`` / ``angular.z`` carry signal on a planar
        holonomic base. Simulation only: this path bypasses the safety kernel
        (ADR-0040/0099; Nav2's ``velocity_smoother`` enforces caps). The relay onto
        ``/openral/candidate_action``,
        ``openral_nav2_bringup/twist_to_action_relay_node.py``, refuses this bridge's
        robots in sim so ``/cmd_vel`` is never actuated twice.
        """
        from openral_core.schemas import Action, ControlMode

        if self._hal is None or getattr(self._node, "_estopped", False):
            return
        linear = getattr(msg, "linear", None)
        angular = getattr(msg, "angular", None)
        if linear is None or angular is None:
            return
        row = [
            float(getattr(linear, "x", 0.0) or 0.0),
            float(getattr(linear, "y", 0.0) or 0.0),
            0.0,
            0.0,
            0.0,
            float(getattr(angular, "z", 0.0) or 0.0),
        ]
        action = Action(
            control_mode=ControlMode.BODY_TWIST,
            horizon=1,
            body_twist=[tuple(row)],
            frame_id=self._base_frame,
        )
        self._node._send_action_traced(action, source="cmd_vel")
