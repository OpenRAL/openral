"""Real-hardware HAL adapter for the Franka Emika Panda over the FCI.

Targets a **physical** Panda driven through ``franka_ros2`` (``libfranka`` +
``franka_hardware``) and a ``ros2_control`` joint trajectory controller —
the production sibling of the MuJoCo-backed
``openral_hal.franka_panda.FrankaPandaHAL``; both expose
``FRANKA_PANDA_DESCRIPTION`` so upper layers see one normative robot
regardless of where the joints physically live.

License posture (CLAUDE.md §1.9): the Franka FCI/``libfranka`` stack is
closed but permissive (vendor-licensed binaries, free for research/
commercial); ``franka_ros2`` is Apache-2.0. The manifest declares
``sdk_kind: "closed_with_api"`` and sets ``hal.real`` to this adapter.

Transport: the hot path is ``ros2_control``; this module does not import
``rclpy`` and instead subclasses ``openral_hal.ros_control.RosControlHAL``,
which takes injected ``publish_fn``/``state_fn`` callables. The lifecycle
node in ``packages/openral_hal_node`` attaches the production
``RosControlTransport`` at runtime (the adapter is structurally
``RosControlDrivable``); unit tests inject ``SimTransport`` for the same code
path without ROS 2 installed.

Example:
    >>> from openral_hal.franka_panda_real import FrankaPandaRealHAL
    >>> from openral_hal.sim_transport import SimTransport
    >>> transport = SimTransport(n_joints=8)
    >>> hal = FrankaPandaRealHAL(
    ...     fci_ip="192.168.1.10",
    ...     publish_fn=transport.publish,
    ...     state_fn=transport.state,
    ... )
    >>> hal.description.name
    'franka_panda'
    >>> hal.controller_name
    'franka_arm_controller'
"""

from __future__ import annotations

from collections.abc import Callable

import structlog
from openral_core.exceptions import ROSConfigError
from openral_core.schemas import RobotDescription

from openral_hal._real_description import make_real_description
from openral_hal.franka_panda import FRANKA_PANDA_DESCRIPTION
from openral_hal.protocol import EStopRecovery
from openral_hal.ros_control import RosControlHAL

__all__ = ["FRANKA_PANDA_REAL_DESCRIPTION", "FrankaPandaRealHAL"]

log = structlog.get_logger(__name__)

# Default ros2_control controller exported by ``franka_ros2``'s
# ``franka.launch.py``.  Override at construction time when a custom
# controller (e.g. ``cartesian_impedance_example_controller``) is loaded.
_DEFAULT_FRANKA_CONTROLLER: str = "franka_arm_controller"

# Default joint state topic published by ``franka_ros2`` (the global
# ``/joint_states`` topic aggregates the FCI feedback across all controllers
# managed by ``controller_manager``).
_DEFAULT_FRANKA_JOINT_STATE_TOPIC: str = "/joint_states"

# ``franka_ros2``'s error-recovery *action* (``franka_msgs/action/ErrorRecovery``).
# Recorded as the recovery step the operator runs after an e-stop; it is a
# recovery, not a stop, and ``estop()`` never publishes to it. (An earlier
# version published a dict to ``/error_recovery/goal`` on e-stop; that went to
# an undeclared topic the transport refused, so it was a silent no-op.)
_DEFAULT_FRANKA_ERROR_RECOVERY: str = "/error_recovery"

_PublishFn = Callable[[str, dict[str, object]], None]
_StateFn = Callable[[], dict[str, object]]


# ── RobotDescription ─────────────────────────────────────────────────────────
# The real-HW manifest shares kinematics + safety envelope + capabilities +
# ``hal`` entrypoints with the sim-side ``FRANKA_PANDA_DESCRIPTION``; only
# ``sdk_kind`` differs.  The eval-layer YAML at ``robots/franka_panda/robot.yaml``
# pins to this constant; drift is guarded by
# ``tests/unit/test_robot_manifests_match_hal_constants.py``.

FRANKA_PANDA_REAL_DESCRIPTION = make_real_description(
    FRANKA_PANDA_DESCRIPTION,
    sdk_kind="closed_with_api",
)


class FrankaPandaRealHAL(RosControlHAL):
    """HAL adapter for a physical Franka Emika Panda over the FCI.

    A ``RosControlHAL`` subclass (the same shape as the UR adapters) that pins
    the Franka-specific configuration: the FCI hostname, the ``franka_ros2``
    controller name, and the error-recovery action the operator runs after an
    e-stop. Subclassing rather than wrapping is what makes this adapter
    structurally ``RosControlDrivable``, so the lifecycle node attaches the
    production ``RosControlTransport`` to it under ``hal_mode:=real`` — a
    composed wrapper exposed none of that surface and was never wired, so a
    real Panda deploy published into a no-op logger.

    **Lifecycle e-stop.** The stop *is* the generic ``RosControlHAL`` one:
    deactivating ``franka_arm_controller`` through ``controller_manager``
    makes ``franka_hardware``'s ``on_deactivate`` call ``libfranka``'s
    ``stopRobot()``, so the FCI control loop ends and the arm holds. There is
    no separate vendor stop service, and the error-recovery action is
    deliberately **not** invoked here — it clears a reflex, which is a
    recovery step, not a stop. Recovery is ``RESTART_REQUIRED``: the operator
    releases the Franka user stop, runs ``error_recovery_action``
    (``franka_msgs/action/ErrorRecovery``), restarts the HAL lifecycle node
    and re-aligns.

    Args:
        fci_ip: Hostname or IP of the Franka FCI (the robot's "control" port,
            typically ``172.16.0.2`` for the default lab subnet).  Required;
            ``libfranka`` will refuse to connect without it.  Stored as
            metadata only — the actual TCP connection is opened by
            ``franka_hardware`` inside the lifecycle node.
        controller_name: Name of the ``ros2_control`` joint trajectory
            controller exposed by ``franka_ros2``.  Defaults to
            ``"franka_arm_controller"``.
        joint_state_topic: ROS 2 topic publishing
            ``sensor_msgs/JointState``.  Defaults to ``"/joint_states"``.
        command_topic: ROS 2 topic for joint trajectory commands.  Defaults
            to ``"/<controller_name>/joint_trajectory"`` (set by
            ``RosControlHAL``).
        error_recovery_action: Name of ``franka_ros2``'s error-recovery
            action the operator runs before re-arming after an e-stop.
            Recorded for diagnostics and bring-up docs; never called by
            ``estop()``.  Defaults to ``"/error_recovery"``.
        publish_fn: Callable forwarding messages to ROS 2 topics.  Production
            use injects the lifecycle node's publisher; tests inject
            ``SimTransport.publish``.
        state_fn: Callable returning the latest raw joint state as a dict.
            Production use injects the lifecycle node's subscriber callback;
            tests inject ``SimTransport.state``.
        staleness_limit_s: Maximum age of a ``read_state()`` reading before
            ``ROSPerceptionStale`` is raised. ``None`` (default) reads the manifest's
            ``safety.joint_state_staleness_limit_s``.
        description: The loaded ``robots/<id>/robot.yaml`` manifest
            (threaded by ``build_hal``). ``None`` falls back to the
            in-code ``FRANKA_PANDA_REAL_DESCRIPTION`` mirror.

    Raises:
        ROSConfigError: If ``fci_ip`` is empty / whitespace.

    Example:
        >>> from openral_hal.franka_panda_real import FrankaPandaRealHAL
        >>> from openral_hal.sim_transport import SimTransport
        >>> transport = SimTransport(n_joints=8)
        >>> hal = FrankaPandaRealHAL(
        ...     fci_ip="172.16.0.2",
        ...     publish_fn=transport.publish,
        ...     state_fn=transport.state,
        ... )
        >>> hal.connect()
        >>> hal.description.name
        'franka_panda'
        >>> hal.disconnect()
    """

    needs_whole_joint_rows = True
    real_unsupported = (
        "OpenRAL has never driven a physical Panda, and this adapter cannot read one: the "
        "manifest's gripper joint is not in the driver's joint states"
    )

    #: ``stopRobot()`` ends the FCI session; the reflex must be cleared and
    #: the FCI re-armed by the operator before any command may flow.
    estop_recovery: EStopRecovery = EStopRecovery.RESTART_REQUIRED

    def __init__(
        self,
        *,
        fci_ip: str = "172.16.0.2",
        controller_name: str = _DEFAULT_FRANKA_CONTROLLER,
        joint_state_topic: str = _DEFAULT_FRANKA_JOINT_STATE_TOPIC,
        command_topic: str | None = None,
        error_recovery_action: str = _DEFAULT_FRANKA_ERROR_RECOVERY,
        publish_fn: _PublishFn | None = None,
        state_fn: _StateFn | None = None,
        staleness_limit_s: float | None = None,
        description: RobotDescription | None = None,
    ) -> None:
        """Initialise the adapter; no TCP connection is opened until ``connect()``."""
        if not fci_ip or not fci_ip.strip():
            raise ROSConfigError(
                "FrankaPandaRealHAL requires a non-empty fci_ip "
                "(the robot's FCI hostname or IP, e.g. '172.16.0.2')."
            )
        super().__init__(
            description or FRANKA_PANDA_REAL_DESCRIPTION,
            controller_name=controller_name,
            joint_state_topic=joint_state_topic,
            command_topic=command_topic,
            publish_fn=publish_fn,
            state_fn=state_fn,
            staleness_limit_s=staleness_limit_s,
        )
        self._fci_ip = fci_ip
        self._error_recovery_action = error_recovery_action

    # ── Franka-specific metadata ──────────────────────────────────────────

    @property
    def fci_ip(self) -> str:
        """Hostname / IP of the FCI; consumed by ``franka_hardware``."""
        return self._fci_ip

    @property
    def error_recovery_action(self) -> str:
        """``franka_ros2`` error-recovery action the operator runs before re-arming."""
        return self._error_recovery_action

    # ── Lifecycle ─────────────────────────────────────────────────────────

    def connect(self) -> None:
        """Open the ROS 2 transport to the ``franka_ros2`` controller.

        The actual ``libfranka`` TCP socket is owned by ``franka_hardware``
        inside the lifecycle node; this call only marks the adapter live on
        the injected / attached transport.

        Raises:
            ROSRuntimeError: If already connected.
        """
        log.info(
            "hal.connect",
            robot=self.description.name,
            fci_ip=self._fci_ip,
            controller=self._controller_name,
        )
        super().connect()
