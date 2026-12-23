"""Real-hardware HAL adapters for the Universal Robots UR5e and UR10e.

Where ``openral_hal.ur`` ships MuJoCo-backed sim adapters, this module
wraps ``ur_robot_driver`` (URCap/RTDE) under the same
``openral_hal.protocol.HAL`` Protocol so a real arm is reachable
without changing Skill/Reasoner code. Real-HW path:
``RosControlHAL`` + a ``ros2_control``
controller manager driven by ``ur_robot_driver``, which runs as a ROS 2
node exposing ``/joint_states`` + a ``scaled_joint_trajectory_controller``
command channel (RFC §5.1 control QoS), and speaks RTDE to the URCap's
``external_control`` program on the teach pendant.

Wrapper over bare ``RosControlHAL``: pins UR-series defaults
(controller name, joint-trajectory topic differ from a generic
``ros2_control`` deployment); advertises typed
``UR5e_REAL_DESCRIPTION``/``UR10e_REAL_DESCRIPTION`` constants the
manifests (``robots/ur5e``/``robots/ur10e``) pin to; surfaces the
deadman/E-stop subscription contract the safety supervisor expects.

License posture (CLAUDE.md §1.9): ``ur_robot_driver`` is BSD-3 (open); the
manifest's ``sdk_kind`` is marked ``closed`` to flag that the runtime path
requires a real arm + URCap, not a restrictive Python/driver license.

Example::

    from openral_hal.ur_real import UR5eRealHAL  # doctest: +SKIP

    hal = UR5eRealHAL(robot_ip="192.168.1.42")  # doctest: +SKIP
    hal.connect()  # doctest: +SKIP
    state = hal.read_state()  # doctest: +SKIP
    hal.disconnect()  # doctest: +SKIP
"""

from __future__ import annotations

from collections.abc import Callable

import structlog
from openral_core.exceptions import ROSRuntimeError
from openral_core.schemas import RobotDescription

from openral_hal._real_description import make_real_description
from openral_hal.protocol import EStopRecovery
from openral_hal.ros_control import ControllerStopSeam, RosControlHAL
from openral_hal.ur import UR5e_DESCRIPTION, UR10e_DESCRIPTION

log = structlog.get_logger(__name__)

__all__ = [
    "UR5eRealHAL",
    "UR5e_REAL_DESCRIPTION",
    "UR10eRealHAL",
    "UR10e_REAL_DESCRIPTION",
]


# ── Driver defaults ───────────────────────────────────────────────────────────
# ``ur_robot_driver`` ships these names in its launch files and tutorials;
# pinning them as defaults keeps every UR deployment identical.
_UR_CONTROLLER_NAME = "scaled_joint_trajectory_controller"
_UR_JOINT_STATE_TOPIC = "/joint_states"
_UR_DEADMAN_TOPIC = "/io_and_status_controller/safety_mode"
# ``ur_robot_driver``'s dashboard client: ``stop`` (``std_srvs/Trigger``) stops
# the program running on the teach pendant — the ``external_control`` URCap
# program that streams our joint commands — so the arm performs a controlled
# stop and the driver's control connection ends. Recovery is an operator
# action on the pendant / dashboard (``play`` + ``resend_robot_program``) and a
# fresh lifecycle start, hence ``RESTART_REQUIRED``.
_UR_DASHBOARD_STOP_SERVICE = "/dashboard_client/stop"


# ── Real-HW RobotDescription constants ───────────────────────────────────────
# Shared with the Franka / Sawyer / ALOHA real-HW adapters via the
# ``make_real_description`` helper — see ``_real_description.py``.

UR5e_REAL_DESCRIPTION = make_real_description(
    UR5e_DESCRIPTION,
    sdk_kind="closed",
)

UR10e_REAL_DESCRIPTION = make_real_description(
    UR10e_DESCRIPTION,
    sdk_kind="closed",
)


class _URRealHAL(RosControlHAL):
    """Shared implementation for the UR5e and UR10e real-hardware adapters.

    Wraps ``RosControlHAL`` with UR-driver-specific defaults: the
    ``scaled_joint_trajectory_controller`` controller name and the standard
    ``/joint_states`` topic that ``ur_robot_driver`` publishes to.

    The deadman subscription contract is left to the safety supervisor (the
    HAL records the topic it expects via ``deadman_topic``).  Per
    CLAUDE.md §5 the HAL never silences a ``ROSEStopRequested`` raised by
    ``estop``.

    **Lifecycle e-stop.** ``estop()`` first deactivates the
    ``scaled_joint_trajectory_controller`` through ``controller_manager``
    (the generic ``RosControlHAL`` stop — the controller holds position and
    drops late trajectories), then calls ``ur_robot_driver``'s
    ``/dashboard_client/stop`` (``std_srvs/Trigger``), which stops the
    ``external_control`` program on the pendant so the robot itself performs
    a controlled stop and the driver's control connection ends. Both
    acknowledgements go into ``last_stop_report``. Recovery is
    ``RESTART_REQUIRED``: the operator restarts the program on the pendant
    (or ``/dashboard_client/play`` + ``resend_robot_program``), then restarts
    the HAL lifecycle node and re-aligns.

    Args:
        description: One of ``UR5e_REAL_DESCRIPTION`` /
            ``UR10e_REAL_DESCRIPTION`` (or any UR-shaped
            ``RobotDescription``).
        robot_ip: Static IP of the UR controller (the URCap ``external_control``
            program connects back to the driver here).  Recorded for
            observability / launch-file generation; the driver is expected to
            have been started with this IP already.
        controller_name: ``ros2_control`` controller name; defaults to the
            ``scaled_joint_trajectory_controller`` shipped by
            ``ur_robot_driver``.
        joint_state_topic: ROS 2 topic the driver publishes joint state on.
        publish_fn / state_fn: Inject a ``SimTransport``
            (or any callable pair) at construction time to drive the adapter
            in unit / integration tests without a live ROS 2 stack.
        staleness_limit_s: Maximum age of a ``read_state()`` reading before
            ``ROSPerceptionStale`` is raised (per the HAL Protocol).
            ``None`` (default) reads the manifest's
            ``safety.joint_state_staleness_limit_s``.
        deadman_topic: Topic the safety supervisor subscribes to in order to
            cut motor power when a deadman / E-stop is released.  Defaults to
            ``/io_and_status_controller/safety_mode`` (the topic the UR
            driver publishes ``ur_msgs/msg/SafetyMode`` on).
        dashboard_stop_service: The ``std_srvs/Trigger`` service ``estop``
            calls to stop the pendant program. Defaults to
            ``/dashboard_client/stop``.
    """

    needs_whole_joint_rows = True

    #: The dashboard ``stop`` ends the pendant program; only an operator can
    #: start it again, so the lifecycle node must not re-arm in process.
    estop_recovery: EStopRecovery = EStopRecovery.RESTART_REQUIRED

    def __init__(
        self,
        description: RobotDescription,
        *,
        robot_ip: str | None = None,
        controller_name: str = _UR_CONTROLLER_NAME,
        joint_state_topic: str = _UR_JOINT_STATE_TOPIC,
        publish_fn: Callable[[str, dict[str, object]], None] | None = None,
        state_fn: Callable[[], dict[str, object]] | None = None,
        staleness_limit_s: float | None = None,
        deadman_topic: str = _UR_DEADMAN_TOPIC,
        dashboard_stop_service: str = _UR_DASHBOARD_STOP_SERVICE,
    ) -> None:
        """Initialise with ``ur_robot_driver``'s controller, topic and dashboard defaults."""
        super().__init__(
            description,
            controller_name=controller_name,
            joint_state_topic=joint_state_topic,
            publish_fn=publish_fn,
            state_fn=state_fn,
            staleness_limit_s=staleness_limit_s,
        )
        self.robot_ip = robot_ip
        self.deadman_topic = deadman_topic
        self.dashboard_stop_service = dashboard_stop_service

    # ── Lifecycle e-stop ─────────────────────────────────────────────────────

    def vendor_stop_services(self) -> list[str]:
        """The dashboard ``stop`` Trigger the vendor stop calls."""
        return [self.dashboard_stop_service]

    def _vendor_stop(self, seam: ControllerStopSeam) -> str:
        """Stop the pendant program via ``ur_robot_driver``'s dashboard client.

        Raises:
            ROSRuntimeError: If the dashboard did not acknowledge the stop.
        """
        ack = seam.call_trigger(self.dashboard_stop_service, timeout_s=self._stop_timeout_s)
        log.critical(
            "hal.estop.vendor_stop",
            robot=self.description.name,
            service=self.dashboard_stop_service,
            success=ack.success,
            message=ack.message,
        )
        if not ack.success:
            raise ROSRuntimeError(
                f"{self.dashboard_stop_service} refused to stop the pendant program: "
                f"{ack.message or 'no message'}"
            )
        return self.dashboard_stop_service


class UR5eRealHAL(_URRealHAL):
    """Real-hardware HAL adapter for the Universal Robots UR5e.

    Drives a real UR5e via ``ros2_control`` + ``ur_robot_driver`` (URCap +
    RTDE).  The Python adapter itself contains no ``rclpy`` import — the
    transport is injected, so the same class drives the real arm in
    production and a ``SimTransport`` in
    unit tests.

    Args:
        robot_ip: Static IP of the UR5e controller, e.g. ``"192.168.1.42"``.
            Recorded for observability; the driver itself must have been
            launched against this IP separately.
        publish_fn: Optional injected publish callable for tests.
        state_fn: Optional injected state-read callable for tests.
        staleness_limit_s: Maximum age of a cached state.

    Example::

        >>> from openral_hal.sim_transport import SimTransport
        >>> from openral_hal.ur_real import UR5eRealHAL
        >>> transport = SimTransport(n_joints=6)
        >>> hal = UR5eRealHAL(
        ...     publish_fn=transport.publish,
        ...     state_fn=transport.state,
        ... )
        >>> hal.description.name
        'ur5e'
        >>> hal.description.sdk_kind
        'closed'
        >>> hal.description.hal.real
        'openral_hal.ur_real:UR5eRealHAL'
    """

    def __init__(
        self,
        *,
        robot_ip: str | None = None,
        publish_fn: Callable[[str, dict[str, object]], None] | None = None,
        state_fn: Callable[[], dict[str, object]] | None = None,
        staleness_limit_s: float | None = None,
        description: RobotDescription | None = None,
    ) -> None:
        """Initialise the UR5e real-HW HAL; transport defaults match ``ur_robot_driver``.

        ``description`` is the loaded manifest (threaded by ``build_hal``);
        ``None`` falls back to ``UR5e_REAL_DESCRIPTION``.
        """
        super().__init__(
            description or UR5e_REAL_DESCRIPTION,
            robot_ip=robot_ip,
            publish_fn=publish_fn,
            state_fn=state_fn,
            staleness_limit_s=staleness_limit_s,
        )


class UR10eRealHAL(_URRealHAL):
    """Real-hardware HAL adapter for the Universal Robots UR10e.

    Identical to ``UR5eRealHAL`` except for the wrapped
    ``RobotDescription`` (12.5 kg payload, 1.30 m reach, larger
    torques) — ``ur_robot_driver`` itself is the same binary for both arms,
    differentiated by the URDF and per-joint envelope.

    Args mirror ``UR5eRealHAL``.

    Example::

        >>> from openral_hal.sim_transport import SimTransport
        >>> from openral_hal.ur_real import UR10eRealHAL
        >>> transport = SimTransport(n_joints=6)
        >>> hal = UR10eRealHAL(
        ...     publish_fn=transport.publish,
        ...     state_fn=transport.state,
        ... )
        >>> hal.description.name
        'ur10e'
        >>> hal.description.hal.real
        'openral_hal.ur_real:UR10eRealHAL'
    """

    def __init__(
        self,
        *,
        robot_ip: str | None = None,
        publish_fn: Callable[[str, dict[str, object]], None] | None = None,
        state_fn: Callable[[], dict[str, object]] | None = None,
        staleness_limit_s: float | None = None,
        description: RobotDescription | None = None,
    ) -> None:
        """Initialise the UR10e real-HW HAL; transport defaults match ``ur_robot_driver``.

        ``description`` is the loaded manifest (threaded by ``build_hal``);
        ``None`` falls back to ``UR10e_REAL_DESCRIPTION``.
        """
        super().__init__(
            description or UR10e_REAL_DESCRIPTION,
            robot_ip=robot_ip,
            publish_fn=publish_fn,
            state_fn=state_fn,
            staleness_limit_s=staleness_limit_s,
        )
