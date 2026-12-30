"""SO100FollowerHAL — HAL adapter wrapping lerobot's SO-100 follower arm.

This adapter bridges ``lerobot.robots.so_follower.SO100Follower`` to the
``openral_hal.HAL`` Protocol.  ``lerobot`` is an **optional** dependency;
the module imports cleanly without it and only raises ``ROSConfigError`` at
``connect()`` time when the package is missing.

Unit angles
-----------
lerobot's ``SOFollower`` (with ``use_degrees=True``, its default) exposes joint
positions in **degrees**.  openral ``JointState`` and ``Action`` use
**radians** for revolute joints per the ``JointSpec`` contract.  This adapter
converts transparently:

- ``get_observation()`` degrees → ``read_state()`` radians
- ``send_action(Action)`` radians → ``send_action(dict)`` degrees

The gripper joint is kept in [0, 100] (lerobot's normalised range) on the
lerobot side and mapped to [0, 1] in the ``Action`` gripper field.

Example:
    >>> from openral_hal.so100_follower import SO100FollowerHAL, SO100_DESCRIPTION
    >>> hal = SO100FollowerHAL(port="/dev/ttyUSB0")
    >>> hal.description.name
    'so100_follower'
    >>> hal.description.embodiment_kind.value
    'manipulator'
"""

from __future__ import annotations

import contextlib
import math
import os
import threading
import time
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import structlog
from openral_core.exceptions import (
    ROSConfigError,
    ROSEStopRequested,
    ROSRuntimeError,
)
from openral_core.schemas import (
    Action,
    ActionRepresentation,
    ActionSpec,
    AssetRefs,
    ControlMode,
    EmbodimentKind,
    EndEffectorSpec,
    GripperReadMode,
    HalEntrypoints,
    JointSpec,
    JointState,
    JointType,
    RobotCapabilities,
    RobotDescription,
    SafetyEnvelope,
    SimDescription,
    SimGripperDescription,
    UrdfAsset,
)

from openral_hal._base import (
    HALBase,
    refuse_a_row_not_placeable_by_position,
    resolve_staleness_limit_s,
)
from openral_hal._sensor_wiring import with_sensors
from openral_hal.feetech_torque_watcher import (
    FeetechTorqueWatcher,
    let_driver_in,
    release_port,
    take_port,
)
from openral_hal.protocol import EStopRecovery
from openral_hal.ros_control import DownstreamStopReport

if TYPE_CHECKING:
    # Import only for type checking — lerobot is optional at runtime.
    from lerobot.robots import Robot as _LeRobotRobot
    from lerobot.robots.so_follower import SO100Follower
    from lerobot.robots.so_follower import SOFollowerRobotConfig as _SOFollowerRobotConfig

__all__ = ["SO100_DESCRIPTION", "SO100FollowerHAL", "so100_with_sensors"]

log = structlog.get_logger(__name__)

# ── Canonical joint order (matches lerobot's bus motor dict order) ─────────────

_SO100_JOINT_NAMES: list[str] = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
]

# ── E-stop ────────────────────────────────────────────────────────────────────
# The SO-100/SO-101 e-stop is an IEC 60204-1 **category 0** stop: torque off on
# every servo, so the arm goes limp and drops under gravity. It is the
# behaviour this HAL has always had (it came from lerobot's
# ``disable_torque_on_disconnect=True`` default); it is now set explicitly at
# ``connect()`` and named in every ``DownstreamStopReport`` so a change of stop
# category is a visible decision, not a library default (issue #526).
_ESTOP_VENDOR_STOP = "torque_off (IEC 60204-1 category 0)"
# lerobot's own ``MotorsBus.disconnect`` uses 5 retries for its torque-off
# writes; the e-stop matches it. Each try is one bounded serial transaction.
_ESTOP_TORQUE_RETRIES = 5
# Torque_Enable register value meaning "torque off" (Feetech STS/SCS).
_TORQUE_DISABLED = 0
_TORQUE_ENABLED = 1
# The torque watcher lowers the arm for at most 5 s and then cuts. This process cuts itself when
# the watcher is not done by the first, or does not answer a stop within the second.
_LOWERING_LIMIT_S = 5.5
_WATCHER_ANSWER_S = 0.5

# ── Canonical RobotDescription for the SO-100 follower arm ────────────────────

# Joints, base frame and safety equal robots/so100_follower/robot.yaml, except the speed and
# effort limits, which stay lower here: the manifest's are not measured on this arm
# (tests/unit/test_incode_descriptions_match_manifests.py).
SO100_DESCRIPTION = RobotDescription(
    name="so100_follower",
    embodiment_kind=EmbodimentKind.MANIPULATOR,
    base_frame="base",
    joints=[
        JointSpec(
            name="shoulder_pan",
            joint_type=JointType.REVOLUTE,
            parent_link="base",
            child_link="shoulder",
            position_limits=(-2.0944, 2.0944),
            velocity_limit=math.pi,
            effort_limit=1.5,
            has_torque_sensor=False,
            actuator_kind="servo",
        ),
        JointSpec(
            name="shoulder_lift",
            joint_type=JointType.REVOLUTE,
            parent_link="shoulder",
            child_link="upper_arm",
            position_limits=(-1.7453, 1.7453),
            velocity_limit=math.pi,
            effort_limit=1.5,
            has_torque_sensor=False,
            actuator_kind="servo",
        ),
        JointSpec(
            name="elbow_flex",
            joint_type=JointType.REVOLUTE,
            parent_link="upper_arm",
            child_link="lower_arm",
            position_limits=(-1.7453, 1.7453),
            velocity_limit=math.pi,
            effort_limit=1.5,
            has_torque_sensor=False,
            actuator_kind="servo",
        ),
        JointSpec(
            name="wrist_flex",
            joint_type=JointType.REVOLUTE,
            parent_link="lower_arm",
            child_link="wrist",
            position_limits=(-1.7453, 1.7453),
            velocity_limit=math.pi,
            effort_limit=0.5,
            has_torque_sensor=False,
            actuator_kind="servo",
        ),
        JointSpec(
            name="wrist_roll",
            joint_type=JointType.REVOLUTE,
            parent_link="wrist",
            child_link="gripper_base",
            position_limits=(-3.1416, 3.1416),
            velocity_limit=math.pi,
            effort_limit=0.5,
            has_torque_sensor=False,
            actuator_kind="servo",
        ),
        JointSpec(
            name="gripper",
            joint_type=JointType.REVOLUTE,
            parent_link="gripper_base",
            child_link="gripper_finger",
            position_limits=(0.0, 1.0),  # [0=closed, 1=open] normalised
            velocity_limit=1.0,
            effort_limit=1.5,
            has_torque_sensor=False,
            actuator_kind="servo",
            role="gripper",
            fixed_jaw_link="gripper_base",
        ),
    ],
    end_effectors=[
        EndEffectorSpec(
            name="gripper",
            kind="parallel_gripper",
            command_convention="normalized_open_unit",
            n_dof=1,
            max_grip_force_n=5.0,
        )
    ],
    capabilities=RobotCapabilities(
        supported_control_modes=[ControlMode.JOINT_POSITION],
        embodiment_tags=["so100_follower"],
    ),
    safety=SafetyEnvelope(
        workspace_box_min_xyz=(-0.4, -0.4, 0.0),
        workspace_box_max_xyz=(0.4, 0.4, 0.6),
        max_ee_speed_m_s=0.3,
        max_joint_speed_factor=0.5,
        # Matches the shipped manifests this robot deploys with
        # (robots/so100_follower/robot.yaml, robots/so101_follower/robot.yaml).
        # Tightening only, per openral_safety.envelope_loader: a skill may
        # raise this, never clear it. Enforcement is the deploy graph's
        # --required deadman autostart gate, not the C++ kernel, which parses
        # the field and does not yet consult it (safety-WG item).
        deadman_required=True,
        max_force_n=10.0,
        max_torque_nm=3.0,
        max_ee_accel_m_s2=2.0,  # matches both shipped manifests
        contact_force_threshold_n=5.0,
        self_collision_margin_m=0.0,
        # runner ramp to starting_pose — the former defaults, declared (issue #303)
        starting_pose_max_joint_speed_rad_s=0.5,
        starting_pose_tolerance_rad=0.05,
        joint_state_staleness_limit_s=0.5,  # provisional, mirrors the YAML
    ),
    sdk_kind="open",
    # Control rate: the runner ticks at it, the HAL node publishes proprio at
    # it, and the recorder stamps it as fps (issue #303). Mirrors the YAML.
    action_spec=ActionSpec(
        dim=6,
        representation=ActionRepresentation.JOINT_POSITIONS,
        control_freq_hz=30.0,
    ),
    hal=HalEntrypoints(sim=None, real="openral_hal.so100_follower:SO100FollowerHAL"),
    assets=AssetRefs(
        urdf=UrdfAsset(ref="rd:so_arm100_description"),
        mjcf="rd:so_arm100_mj_description",
    ),
    sim=SimDescription(
        grippers=[
            SimGripperDescription(
                joint="gripper",
                ctrl_range=(-0.174, 1.75),
                qpos_addrs=(5,),
                # qpos_scale unused by AFFINE_LOW_HIGH, kept to satisfy
                # the manifest invariant.
                qpos_scale=1.924,
                read_mode=GripperReadMode.AFFINE_LOW_HIGH,
            ),
        ],
    ),
)


# ── Sensor-wired description factory (issue #23) ──────────────────────────────


def so100_with_sensors(
    catalog_ids: list[str] | None = None,
) -> RobotDescription:
    """Return a copy of ``SO100_DESCRIPTION`` with catalog sensors attached.

    The reference LeRobot SO-100 setup uses a single Logitech C920 scene
    camera; pass ``None`` to get that default, or pass an explicit list of
    catalog ids (``"logitech/c920"``, ``"intel/realsense_d405"``, …) to
    override.  Pass ``[]`` to get an empty sensor loadout.

    Args:
        catalog_ids: Catalog ids to resolve, or ``None`` for the LeRobot
            reference loadout (``["logitech/c920"]``).

    Returns:
        A new ``RobotDescription`` with ``sensors`` / ``sensor_bundles``
        populated.

    Example:
        >>> desc = so100_with_sensors()
        >>> desc.sensors[0].vendor
        'Logitech'
    """
    if catalog_ids is None:
        catalog_ids = ["logitech/c920"]
    return with_sensors(SO100_DESCRIPTION, catalog_ids)


# ── Helpers ────────────────────────────────────────────────────────────────────


def _deg_to_rad(deg: float) -> float:
    """Convert degrees to radians."""
    return deg * math.pi / 180.0


def _joint_values_to_lerobot(step: Sequence[float]) -> dict[str, float]:
    """Manifest-order joint values → lerobot's ``{"<joint>.pos": float}`` dict.

    THE single unit conversion on the SO-100/101 actuation path — radians →
    degrees for the five arm joints, ``[0, 1]`` → ``[0, 100]`` for the gripper
    channel, used by ``send_action`` via ``_action_to_lerobot``. Callers
    validate ``len(step) == len(_SO100_JOINT_NAMES)``.
    """
    out: dict[str, float] = {}
    for i, name in enumerate(_SO100_JOINT_NAMES):
        val = step[i]
        if name == "gripper":
            out[f"{name}.pos"] = val * 100.0  # [0, 1] → [0, 100]
        else:
            out[f"{name}.pos"] = _rad_to_deg(val)
    return out


def _rad_to_deg(rad: float) -> float:
    """Convert radians to degrees."""
    return rad * 180.0 / math.pi


def _hold_pose_on_torque_enable(bus: object) -> None:
    """Make every torque-on of ``bus`` hold the current pose: ``Goal := Present`` first.

    An STS3215 enabling torque drives to its ``Goal_Position`` register, which
    reads ``0`` after power-up (measured on the bench SO-101, firmware 3.10,
    while ``Present_Position`` read 947-3170). lerobot's ``connect()`` ends in
    ``configure()``, whose ``torque_disabled()`` block re-enables torque with
    whatever goal the servo holds, so a stale or power-up goal was a full-speed
    jump at connect. This wraps ``bus.enable_torque`` (the one call that path,
    and every lerobot torque-on, goes through) so each motor first gets
    ``Goal_Position := Present_Position``, read back, before its torque-on.

    First its ``Torque_Limit`` is set to ``Max_Torque_Limit``, as a power-up does, and read back.
    An arm that was lowered when an earlier HAL ended (``feetech_lowering``) may still have a
    limit near 0, which nothing else writes: it would hold nothing, or let go later.

    Raises:
        ROSRuntimeError: (from the wrapped call) when a limit or a goal does not read
            back as written; torque is then never enabled.
    """
    enable = bus.enable_torque  # type: ignore[attr-defined]  # reason: lerobot MotorsBus
    read = bus.read  # type: ignore[attr-defined]  # reason: lerobot MotorsBus
    write = bus.write  # type: ignore[attr-defined]  # reason: lerobot MotorsBus

    def enable_holding_pose(motors: object = None, num_retry: int = 0) -> None:
        if motors is None:
            names: list[object] = list(bus.motors)  # type: ignore[attr-defined]  # reason: lerobot MotorsBus
        elif isinstance(motors, (str, int)):
            names = [motors]
        else:
            names = list(motors)  # type: ignore[call-overload]  # reason: Sequence[str]
        for motor in names:
            full = read("Max_Torque_Limit", motor, normalize=False, num_retry=num_retry)
            limit = read("Torque_Limit", motor, normalize=False, num_retry=num_retry)
            if int(limit) != int(full):
                log.warning("hal.torque_limit.restored", motor=motor, was=int(limit), now=int(full))
                write("Torque_Limit", motor, full, normalize=False, num_retry=num_retry)
                limit = read("Torque_Limit", motor, normalize=False, num_retry=num_retry)
            if int(limit) != int(full):
                raise ROSRuntimeError(
                    f"{motor}: Torque_Limit reads back {limit} after writing {full}; "
                    "refusing to enable torque"
                )
            present = read("Present_Position", motor, normalize=False, num_retry=num_retry)
            write("Goal_Position", motor, present, normalize=False, num_retry=num_retry)
            goal = read("Goal_Position", motor, normalize=False, num_retry=num_retry)
            if int(goal) != int(present):
                raise ROSRuntimeError(
                    f"{motor}: Goal_Position reads back {goal} after writing {present}; "
                    "refusing to enable torque"
                )
        enable(motors, num_retry=num_retry)

    enable_holding_pose.holds_pose = True  # type: ignore[attr-defined]  # reason: marker for reset_estop
    bus.enable_torque = enable_holding_pose  # type: ignore[attr-defined]  # reason: instance seam


def _lower_ids(bus: Any) -> list[int]:  # noqa: ANN401  # reason: lerobot MotorsBus
    """The servos to lower: all but the gripper, which holds what it has until the cut."""
    return [m.id for name, m in bus.motors.items() if name != "gripper"]


# ── SO100FollowerHAL ────────────────────────────────────────────────────────────────


class SO100FollowerHAL(HALBase):
    """HAL adapter wrapping lerobot's SO-100 follower arm.

    The adapter is instantiated without a live robot connection; call
    ``connect()`` to open the USB serial port.  No ``lerobot`` import happens
    at module load time so the class can be used in environments where lerobot
    is not installed (e.g., CI type-checking runs).

    For testing without hardware, pass an already-constructed lerobot
    ``Robot`` instance via the ``robot`` keyword argument.  The injected robot
    is used directly and no serial port is opened:

        >>> from openral_hal.so100_sim import SO100DigitalTwin, SO100DigitalTwinConfig
        >>> twin = SO100DigitalTwin(SO100DigitalTwinConfig())
        >>> hal = SO100FollowerHAL(robot=twin)
        >>> hal.connect()
        >>> hal.description.name
        'so100_follower'

    Args:
        port: USB serial port, e.g. ``"/dev/ttyUSB0"``.  Ignored when
            ``robot`` is provided.  Defaults to ``"/dev/ttyUSB0"`` on
            Linux / ``"/dev/cu.usbserial-0001"`` on macOS.
        calibrate_on_connect: If ``True`` (default ``False``), run lerobot's
            interactive calibration wizard at ``connect()`` time.  Set to
            ``False`` for automated / HIL use; the stored calibration file is
            used instead.
        max_relative_target: Per-joint or scalar cap on goal-position deltas
            forwarded to the motor bus.  ``None`` means no capping.  Ignored
            when ``robot`` is provided.
        staleness_limit_s: How old (seconds) a ``read_state()`` timestamp may
            be before ``ROSPerceptionStale`` is raised. ``None`` (default) reads the manifest's
            ``safety.joint_state_staleness_limit_s``.
        robot: Optional pre-constructed lerobot ``Robot`` instance.  When
            provided, ``connect()`` calls ``robot.connect()`` directly instead
            of constructing a ``SO100Follower`` and opening the serial port.
            Intended for testing via ``SO100DigitalTwin``.
        description: The loaded ``robots/<id>/robot.yaml`` manifest
            (threaded by ``build_hal``). ``None`` falls back to the
            in-code ``SO100_DESCRIPTION`` mirror.

    Raises:
        ROSConfigError: At ``connect()`` time if ``lerobot`` is not installed
            and no ``robot`` was injected.
    """

    needs_whole_joint_rows = True

    # A proven torque-off keeps the motor bus open for reads only, and
    # ``reset_estop()`` re-arms it holding the present pose (Goal := Present before
    # torque on), so a release resumes without a restart. An unproven stop closes
    # the bus, and ``reset_estop()`` then refuses: restart the lifecycle node.
    estop_recovery: EStopRecovery = EStopRecovery.RESETTABLE

    def __init__(
        self,
        port: str = "/dev/ttyUSB0",
        *,
        calibrate_on_connect: bool = False,
        id: str | None = None,  # reason: mirrors lerobot RobotConfig.id verbatim
        calibration_dir: str | None = None,  # reason: mirrors lerobot RobotConfig.calibration_dir
        max_relative_target: float | dict[str, float] | None = None,
        staleness_limit_s: float | None = None,
        robot: _LeRobotRobot | None = None,
        description: RobotDescription | None = None,
    ) -> None:
        """Initialise the adapter; does not open any connection yet.

        ``id`` is lerobot's calibration identity: the stored calibration file
        resolves to ``<calibration_dir>/<id>.json``. ``calibration_dir``
        defaults (in lerobot) to ``~/.cache/huggingface/lerobot/calibration/
        robots/so_follower/``; pass it to load a calibration committed
        alongside the deploy config instead — so the deploy owns its own
        calibration and never silently picks up a stale/other cached file
        (two ``so_follower/*.json`` for one arm is a real footgun). Without an
        ``id`` (and with ``calibrate_on_connect=False``) the bus connects but
        every ``get_observation()`` raises ``has no calibration registered`` —
        pass the same ``id`` the arm was calibrated with
        (``lerobot-calibrate --robot.id=<id>``), e.g. via the deploy config's
        ``hal.params.id`` + ``hal.params.calibration_dir``.
        """
        # The loaded manifest (build_hal threads it) wins — so101_follower
        # reuses this class and must report its own name/limits.
        self.description: RobotDescription = description or SO100_DESCRIPTION
        self._port = port
        self._calibrate_on_connect = calibrate_on_connect
        self._id = id
        self._calibration_dir = calibration_dir
        self._max_relative_target = max_relative_target
        self._staleness_limit_s = resolve_staleness_limit_s(self.description, staleness_limit_s)
        self._injected_robot: _LeRobotRobot | None = robot

        self._robot: _LeRobotRobot | None = None
        self._connected: bool = False
        self._last_obs_time: float = 0.0
        self._last_obs: dict[str, float] = {}
        self._last_stop_report: DownstreamStopReport | None = None
        # Out-of-process torque-off on HAL death (issue #545); real bus only.
        self._torque_watcher: FeetechTorqueWatcher | None = None
        # Held while this HAL may have torque on; whoever cuts torque for it needs it.
        self._port_lock: int | None = None
        # After a proven torque-off: the lerobot session kept open for reads only
        # (``read_state_estopped``) and for ``reset_estop``. Never used to command.
        self._estop_robot: _LeRobotRobot | None = None
        # Serialises every user of the serial bus (reads, commands, the e-stop's torque
        # writes, the re-arm), which may run on different executor threads. Each holds
        # it for one bounded transaction, so an e-stop waits at most one of them.
        self._bus_lock = threading.Lock()
        # Bumped by every ``estop()``: a re-arm that waited outside the lock (spawning
        # the torque watcher) aborts when an e-stop arrived meanwhile.
        self._estop_gen = 0
        # The torque watcher is lowering the arm: this HAL has given the bus away for good.
        self._lowering = False
        self._lowering_ends_at = 0.0

    @property
    def lowering(self) -> bool:
        """Whether the arm is being lowered now (``start_lowering``). Records the outcome once.

        Asked again and again until it is ``False``, it also ends a lowering whose watcher hangs.
        """
        watcher = self._torque_watcher
        late = time.monotonic() > self._lowering_ends_at
        if self._lowering and (late or watcher is None or not watcher.alive):
            self._end_lowering()
        return self._lowering

    @property
    def last_stop_report(self) -> DownstreamStopReport | None:
        """Report of the most recent ``estop()``; ``None`` before the first / after ``connect()``.

        The ``DownstreamStopReporting`` surface the lifecycle node reads to log
        ERROR "hardware estop completed" (acknowledged) or FATAL (not).
        """
        _ = self.lowering  # may have just ended
        return self._last_stop_report

    # ── Lifecycle ──────────────────────────────────────────────────────────────

    def connect(self) -> None:
        """Open the USB serial connection to the SO-100 arm.

        If a ``robot`` was passed at construction time, that instance is used
        directly (no serial port is opened).  Otherwise, a ``SO100Follower``
        is constructed from ``port`` and the lerobot package is imported lazily.

        Raises:
            ROSConfigError: If ``lerobot`` is not installed and no robot was
                injected, or if already connected.
            ROSRuntimeError: If the underlying serial open fails.
        """
        if self._connected:
            raise ROSRuntimeError(f"SO100FollowerHAL(port={self._port!r}) is already connected.")
        self._close_estop_session()  # a restart after an e-stop: free the port first

        if self._injected_robot is not None:
            # Use the pre-constructed robot (e.g. SO100DigitalTwin for testing).
            try:
                self._injected_robot.connect(calibrate=self._calibrate_on_connect)
            except Exception as exc:
                raise ROSRuntimeError(f"Injected robot connect() failed: {exc}") from exc
            self._robot = self._injected_robot
        else:
            robot = self._build_robot()
            _hold_pose_on_torque_enable(robot.bus)
            self._lock_port()
            # Arm the out-of-process torque-off watcher BEFORE lerobot's
            # connect() enables torque, so no window exists in which a SIGKILL
            # leaves the servos energized (issue #545). No watcher, no torque.
            try:
                self._torque_watcher = FeetechTorqueWatcher.spawn(
                    self._port,
                    [m.id for m in robot.bus.motors.values()],
                    robot.bus.default_baudrate,
                    lower_ids=_lower_ids(robot.bus),
                )
            except (OSError, RuntimeError) as exc:
                self._unlock_port()
                raise ROSRuntimeError(
                    f"SO-100 torque watcher failed to arm for {self._port!r}; refusing to "
                    f"energize the servos: {exc}"
                ) from exc
            # Before torque goes on: after an interrupt, ``disconnect()`` cuts it.
            self._robot = robot
            try:
                robot.connect(calibrate=self._calibrate_on_connect)
            except Exception as exc:
                with contextlib.suppress(Exception):
                    robot.disconnect()
                self._robot = None
                self._stop_torque_watcher(clean=False)
                raise ROSRuntimeError(
                    f"Failed to connect to SO-100 on {self._port!r}: {exc}"
                ) from exc

        try:
            self._preflight_servo_ping(self._robot)
        except Exception:
            with contextlib.suppress(Exception):
                self._robot.disconnect()
            self._robot = None
            self._stop_torque_watcher(clean=False)
            raise
        self._connected = True
        self._last_obs_time = time.monotonic()
        self._last_stop_report = None
        log.info("hal.connect", robot="so100_follower", port=self._port)

    def _lock_port(self) -> None:
        """Before torque goes on: from here on nobody else cuts it, or lowers this arm.

        Raises:
            ROSRuntimeError: Somebody still does, or has the port open for himself.
        """
        try:
            self._port_lock = take_port(self._port)
            let_driver_in(self._port_lock)
        except OSError as exc:
            raise ROSRuntimeError(
                f"The arm on {self._port!r} is not free ({exc.strerror}). Another deploy or "
                "program uses it, or its last deploy has just ended: then it is still being "
                "lowered (a few seconds) or its torque is still being cut. Start again when it "
                "hangs limp. If it stays stiff and nothing uses it, the port is stuck: support the "
                "arm, switch its power off, unplug the USB cable and plug it in again."
            ) from exc

    def _unlock_port(self) -> None:
        lock, self._port_lock = self._port_lock, None
        if lock is not None:
            release_port(lock)

    def _build_robot(self) -> SO100Follower:
        """Build lerobot's ``SO100Follower`` for the port, without opening it.

        Raises:
            ROSConfigError: ``lerobot`` or its motor driver is missing, or the port
                does not exist.
        """
        try:
            from lerobot.robots.so_follower import (  # noqa: PLC0415
                SO100Follower,
                SOFollowerRobotConfig,
            )
        except ModuleNotFoundError as exc:
            raise ROSConfigError(
                "lerobot is not installed. Install it with: uv add lerobot --package openral-hal"
            ) from exc

        from pathlib import Path  # noqa: PLC0415

        cfg: _SOFollowerRobotConfig = SOFollowerRobotConfig(
            port=self._port,
            id=self._id,  # calibration identity → <calibration_dir>/<id>.json
            # None → lerobot's default HF cache dir; a path → the deploy's
            # committed calibration (see __init__).
            calibration_dir=Path(self._calibration_dir) if self._calibration_dir else None,
            max_relative_target=self._max_relative_target,
            # Explicit, not lerobot's default: torque off on disconnect is
            # the category-0 stop this HAL's e-stop relies on (#526).
            disable_torque_on_disconnect=True,
            use_degrees=True,  # adapter converts degrees ↔ radians
        )
        try:
            robot = SO100Follower(cfg)
        except ImportError as exc:
            # lerobot>=0.7's SerialMotorsBus checks for `rustypot` with
            # `require_package`, which raises a plain ImportError (no `.name`);
            # surface a typed config error instead of the raw traceback.
            raise ROSConfigError(
                f"SO-100 driver dependency missing: {exc}. "
                "Install with: uv add 'lerobot[feetech]' --package openral-hal"
            ) from exc
        if not os.path.exists(self._port):
            raise ROSConfigError(
                f"SO-100 serial port {self._port!r} does not exist. "
                "Connect the arm via USB, or pass --port /dev/ttyUSBn."
            )
        return robot

    def read_state_torque_free(self) -> JointState:
        """Open the port, read the joints once and close it, writing nothing to the servos.

        For looking at an arm (``openral connect``): ``connect()`` enables torque, and
        ``disconnect()`` cuts it, which drops a raised arm. Here torque stays as it is.
        Angles use the calibration stored in the servos.

        Raises:
            ROSConfigError: As ``connect()``, or a ``robot`` was injected (no serial port).
            ROSRuntimeError: Already connected, the port is held by another process, a
                servo does not answer, or its stored calibration is empty.
        """
        if self._injected_robot is not None:
            raise ROSConfigError("read_state_torque_free() reads a serial port, not a robot.")
        if self._connected or self._estop_robot is not None:
            raise ROSRuntimeError(f"SO100FollowerHAL(port={self._port!r}) is already connected.")
        bus = self._build_robot().bus
        try:
            bus.connect()
            bus.calibration = bus.read_calibration()
            read = bus.sync_read("Present_Position", num_retry=2)
        except Exception as exc:
            raise ROSRuntimeError(
                f"Cannot read the SO-100/SO-101 on {self._port!r}: {exc}. Check the 12 V "
                "supply and that no deploy holds the port."
            ) from exc
        finally:
            bus.disconnect(disable_torque=False)
        return JointState(
            name=_SO100_JOINT_NAMES,
            position=self._obs_to_positions({f"{name}.pos": v for name, v in read.items()}),
            stamp_ns=time.time_ns(),
        )

    def _preflight_servo_ping(self, robot: _LeRobotRobot) -> None:
        """Ping every servo so a dark/half-powered bus fails LOUD at connect.

        lerobot's ``send_action`` is fire-and-forget — the write expects no
        status packet — so a bus that drops every *read* still ``connect()``s
        cleanly and then silently freezes mid-run: the policy commands big
        moves while ``read_state`` returns ``"There is no status packet!"`` on
        every id and the observed joint state never changes (exactly the SO-101
        symptom we hit — 1500+ read failures, frozen ``state_to_policy``, no
        motion). Ping each motor once here and raise a typed
        ``ROSConfigError`` naming the unresponsive ids, so a comms/power
        fault surfaces at bring-up instead of as a mystery freeze under load.

        No-op when the robot exposes no pingable ``bus`` (an injected
        ``SO100DigitalTwin`` in tests) — there is no real servo to verify.
        """
        bus = getattr(robot, "bus", None)
        ping = getattr(bus, "ping", None)
        if not callable(ping):
            return
        dark: list[str] = []
        for name in _SO100_JOINT_NAMES:
            try:
                if ping(name, num_retry=2) is None:
                    dark.append(name)
            except Exception:  # reason: any comms error = that servo is dark
                dark.append(name)
        if dark:
            raise ROSConfigError(
                f"SO-100 pre-flight servo ping failed for {dark} on {self._port!r}: "
                "the motor bus is not answering. Check the arm's 12 V power (a "
                "USB-only ~5 V feed browns out the servos), the USB-serial "
                "adapter/cable, and that no other process holds the port. "
                "send_action is fire-and-forget, so without this pre-flight the "
                "arm would silently freeze mid-run instead of failing here."
            )

    def disconnect(self) -> None:
        """Close the USB connection, disabling motor torque.  Idempotent.

        Also after an interrupted ``connect``, ``estop`` or ``reset_estop``: as long as a
        session or an armed torque watcher is left, torque is not proven off.
        """
        self._close_estop_session()
        if not self._connected and self._robot is None and self._torque_watcher is None:
            return
        if self.lowering:  # asked to end while the arm is on its way down: cut now
            self._end_lowering()
            return
        torque_cut = False
        if self._robot is not None:
            try:
                self._robot.disconnect()
                torque_cut = True
            except Exception as exc:  # reason: the watcher re-cuts torque below, logged
                log.error("hal.disconnect.failed", port=self._port, error=str(exc))
        self._robot = None
        self._connected = False
        # A disconnect that raised has not proven torque off: let the watcher
        # run its own torque-off pass on the now-released port (fail closed).
        self._stop_torque_watcher(clean=torque_cut)
        self._unlock_port()
        log.info("hal.disconnect", robot="so100_follower", port=self._port)

    def start_lowering(self) -> bool:
        """End for good, but let the arm sink instead of fall. Returns at once.

        For an end that no person asked for as a stop: Ctrl-C, SIGTERM, a launch that is gone.
        The bus is closed with torque on and the torque watcher takes over: it holds the pose,
        takes the torque limit away and cuts torque after at most ``LOWER_LIMIT_S``. This HAL
        commands nothing any more. ``estop()`` and ``disconnect()`` cut at once meanwhile.
        ``lowering`` says when it is over and ``last_stop_report`` how it ended.

        Returns:
            ``False`` when there is nothing to lower with (torque is off, no real bus, the bus
            did not close): the caller stops as usual.
        """
        watcher = self._torque_watcher
        if not self._connected or watcher is None or not watcher.alive:
            return False
        self._connected = False  # before the lock, as in estop()
        with self._bus_lock:
            robot = self._robot
            if robot is None:
                return False
            try:
                robot.bus.disconnect(disable_torque=False)
            except Exception as exc:  # reason: the caller cuts torque instead
                log.error("hal.lowering.bus_not_closed", port=self._port, error=str(exc))
                return False
            self._unlock_port()  # the lowering process needs it
            self._lowering = True
            self._lowering_ends_at = time.monotonic() + _LOWERING_LIMIT_S
            watcher.lower()
            self._robot = None
        log.warning("hal.lowering.started", robot=self.description.name, port=self._port)
        return True

    def _end_lowering(self) -> None:
        """Cut torque now if the watcher has not done so yet, and record how it ended."""
        watcher, self._torque_watcher = self._torque_watcher, None
        if watcher is None:
            return
        off = watcher.cut(timeout_s=_WATCHER_ANSWER_S)
        self._lowering = False
        self._last_stop_report = DownstreamStopReport(
            stopped=off,
            controllers=tuple(_SO100_JOINT_NAMES),
            vendor_stop=_ESTOP_VENDOR_STOP,
            detail="arm lowered, torque off on every servo (read back)"
            if off
            else "torque off not proven after lowering the arm, neither by the torque watcher nor "
            "by this process",
        )
        log.critical("hal.lowering.ended", port=self._port, torque_off=off)

    def _require_torque_watcher(self) -> None:
        """E-stop before a bus write if the armed torque watcher has died (Entry 081).

        Without it a later HAL crash would leave the servos energized, so a
        dead watcher is treated like any other loss of a safety function:
        torque off on every servo, then ``ROSEStopRequested``. No-op when no
        watcher was armed (an injected robot has no serial bus).

        Raises:
            ROSEStopRequested: The watcher exited.
        """
        watcher = self._torque_watcher
        if watcher is None or watcher.alive:
            return
        try:
            self.estop()
        finally:
            log.critical(
                "hal.torque_watcher.lost",
                robot=self.description.name,
                port=self._port,
                exit_code=watcher.proc.returncode,
            )

    def _stop_torque_watcher(self, *, clean: bool) -> None:
        """Retire the torque watcher; ``clean=False`` has torque cut first."""
        watcher, self._torque_watcher = self._torque_watcher, None
        if clean:
            if watcher is not None:
                watcher.stop(clean=True)
        else:
            self._unlock_port()  # the watcher needs it
            if watcher is not None:
                watcher.cut()

    # ── Hot path ───────────────────────────────────────────────────────────────

    def read_state(self) -> JointState:
        """Return the latest joint state in radians.

        Raises:
            ROSRuntimeError: If not connected.
            ROSPerceptionStale: If the last observation is too old.

        Returns:
            ``JointState`` with positions in radians (gripper in [0, 1]).
        """
        self._require_connected("read_state")
        with self._bus_lock:
            robot = self._robot
            if not self._connected or robot is None:  # e-stopped while waiting for the bus
                raise ROSRuntimeError(f"{type(self).__name__}.read_state(): not connected.")
            return self._observe(robot)

    def read_state_estopped(self) -> JointState:
        """Read the joint state during an e-stop, through the read-only session.

        ``EStopObservableHAL``: after a proven torque-off the bus stays open for
        reads, so the node keeps publishing while the arm is limp and moved by hand.
        Only ``get_observation`` (``Present_Position`` reads) touches the bus here.

        Raises:
            ROSRuntimeError: No read-only session (no e-stop, or the torque-off
                was not proven and the bus was closed), or the read failed.
        """
        with self._bus_lock:
            robot = self._estop_robot
            if robot is None:
                raise ROSRuntimeError(
                    f"{type(self).__name__}.read_state_estopped(): no read-only session "
                    "(not e-stopped, or the torque-off was not proven and the bus was closed)."
                )
            return self._observe(robot)

    def _observe(self, robot: _LeRobotRobot) -> JointState:
        """One ``get_observation`` as a ``JointState`` (radians; gripper in [0, 1])."""
        try:
            obs: dict[str, object] = robot.get_observation()
        except Exception as exc:
            raise ROSRuntimeError(f"get_observation() failed: {exc}") from exc

        self._last_obs_time = time.monotonic()
        self._last_obs = {k: float(v) for k, v in obs.items() if isinstance(v, (int, float))}

        positions = self._obs_to_positions(self._last_obs)
        return JointState(
            name=_SO100_JOINT_NAMES,
            position=positions,
            stamp_ns=time.time_ns(),
        )

    def send_action(self, action: Action) -> None:
        """Forward one action step to the SO-100 motor bus.

        Only the **first step** of the action chunk is sent; lerobot handles
        single-step commands.  Action chunks are executed by calling
        ``send_action`` repeatedly in the skill executor's async loop.

        Args:
            action: The ``Action`` produced by a Skill.  Must use
                ``ControlMode.JOINT_POSITION`` with ``joint_targets`` set.

        Raises:
            ROSRuntimeError: If not connected.
            ROSConfigError: If the action cannot be converted.
        """
        self._require_connected("send_action")
        self._require_torque_watcher()
        lerobot_action = self._action_to_lerobot(action)
        self._send_on_bus(lerobot_action)

    def _send_on_bus(self, lerobot_action: dict[str, float]) -> None:
        """One command under the bus lock, refused if an e-stop landed while waiting."""
        with self._bus_lock:
            robot = self._robot
            if not self._connected or robot is None:
                raise ROSRuntimeError(f"{type(self).__name__}.send_action(): not connected.")
            try:
                robot.send_action(lerobot_action)
            except Exception as exc:
                raise ROSRuntimeError(f"send_action() failed: {exc}") from exc

    def estop(self) -> None:
        """Trigger an emergency stop: drop the connection, cut torque on every servo, raise.

        A category-0 stop (``_ESTOP_VENDOR_STOP``). The connection flag drops
        **first**, so no further ``send_action`` from this HAL reaches the bus.
        Then ``Torque_Enable=0`` is written to every servo and read back; each
        servo is attempted even if an earlier one failed, so the report names
        every motor that did and did not acknowledge. With torque proven off on
        every servo the lerobot session stays open for reads only
        (``read_state_estopped``) and for ``reset_estop``; otherwise it is closed
        (``disconnect()``, which with ``disable_torque_on_disconnect=True`` writes
        torque off once more) and the robot needs a lifecycle restart.

        The outcome is recorded in ``last_stop_report``: ``stopped`` only when
        every servo acknowledged the write **and** reads back torque off. A
        failure is never swallowed — it lands in the report and the lifecycle
        node logs FATAL ``downstream_stop=unacknowledged``. A HAL that is not
        connected, or a robot with no motor bus to verify, reports
        ``stopped=False``: a local latch is never reported as a downstream stop.

        Raises:
            ROSEStopRequested: Always.
        """
        # Before the lock: a command waiting for the bus sees it and is refused.
        self._connected = False
        self._estop_gen += 1
        if self._torque_watcher is not None:
            # Should this process hang in the bus and be killed, the arm is not lowered first.
            self._torque_watcher.no_lowering()
        if self._lowering:
            self._end_lowering()
            raise ROSEStopRequested(
                f"Emergency stop on '{self.description.name}' at port '{self._port}' while the "
                f"arm was being lowered: {'torque off' if self._stop_proven() else 'NOT proven'}."
            )
        with self._bus_lock:
            # The live session, or the read-only one a previous proven stop kept: a
            # second stop cuts torque through it again rather than dropping it unclosed.
            robot = self._robot if self._robot is not None else self._estop_robot
            # Kept until torque is cut: a ``disconnect()`` after an interrupt cuts it then.
            self._robot = robot
            self._estop_robot = None
            report = self._cut_torque(robot)
            self._robot = None
            self._last_stop_report = report
            # Kept only after a proven stop; ``_cut_torque`` closed it otherwise.
            self._estop_robot = robot if report.stopped else None
        # Unproven stop: the watcher retries the torque-off on the closed port.
        self._stop_torque_watcher(clean=report.stopped)
        log.critical("hal.estop", robot=self.description.name, port=self._port)
        verdict = "acknowledged" if report.stopped else "NOT acknowledged"
        raise ROSEStopRequested(
            f"Emergency stop triggered on SO-100/SO-101 ('{self.description.name}') at port "
            f"'{self._port}' (downstream stop {verdict}: {report.detail})."
        )

    def _stop_proven(self) -> bool:
        return self._last_stop_report is not None and self._last_stop_report.stopped

    def _cut_torque(self, robot: _LeRobotRobot | None) -> DownstreamStopReport:
        """Write and read back ``Torque_Enable=0`` per servo, report.

        The session stays open after a proven stop (every servo reads back torque
        off), for reads and ``reset_estop``; otherwise it is closed here.
        """
        motors = tuple(_SO100_JOINT_NAMES)
        if robot is None:
            log.critical(
                "hal.estop.unproven",
                robot=self.description.name,
                reason="HAL not connected; no motor bus to stop",
            )
            return DownstreamStopReport(
                stopped=False,
                controllers=motors,
                vendor_stop=_ESTOP_VENDOR_STOP,
                detail="HAL not connected: no motor bus to stop; only the local latch holds",
            )

        states: dict[str, str] = {}
        problems: list[str] = []
        notes: list[str] = []
        bus = getattr(robot, "bus", None)
        if bus is None or not (
            callable(getattr(bus, "write", None)) and callable(getattr(bus, "read", None))
        ):
            problems.append("robot exposes no motor bus: torque off cannot be written or read back")
        else:
            for motor in motors:
                try:
                    # ``MotorsBus.write`` waits for the servo's status packet, so a
                    # return is the servo acknowledging the write; the read-back
                    # proves the register holds it.
                    bus.write(
                        "Torque_Enable",
                        motor,
                        _TORQUE_DISABLED,
                        normalize=False,
                        num_retry=_ESTOP_TORQUE_RETRIES,
                    )
                    value = bus.read(
                        "Torque_Enable", motor, normalize=False, num_retry=_ESTOP_TORQUE_RETRIES
                    )
                except Exception as exc:  # reason: one dark servo must not skip the others
                    states[motor] = "torque_unknown"
                    problems.append(f"{motor}: {type(exc).__name__}: {exc}")
                    continue
                if int(value) == _TORQUE_DISABLED:
                    states[motor] = "torque_off"
                else:
                    states[motor] = "torque_on"
                    problems.append(f"{motor}: Torque_Enable reads back {value}")

        if problems:
            # Not proven: close the session (lerobot writes torque off once more)
            # and leave recovery to a lifecycle restart.
            try:
                robot.disconnect()
            except Exception as exc:  # reason: a close failure must land in the report, not escape
                problems.append(f"disconnect failed: {type(exc).__name__}: {exc}")
        else:
            notes.append("bus kept open read-only")

        report = DownstreamStopReport(
            stopped=not problems,
            controllers=motors,
            controller_states=states,
            vendor_stop=_ESTOP_VENDOR_STOP,
            detail="; ".join(problems)
            if problems
            else "; ".join(["torque off on every servo (read back)", *notes]),
        )
        log.critical(
            "hal.estop.downstream_stopped"
            if report.stopped
            else "hal.estop.downstream_unacknowledged",
            robot=self.description.name,
            **report.fields(),
        )
        return report

    def reset_estop(self) -> None:
        """Re-arm after a proven e-stop, holding the present pose.

        The lifecycle node calls this on ``/openral/estop_cleared`` (after the
        kernel accepted the reset) and keeps its latch when it raises. In order:
        re-arm the out-of-process torque watcher (real bus; no watcher, no
        torque) — outside the bus lock, so an e-stop meanwhile is never held up
        by it, and the re-arm aborts if one arrived — then set every servo's
        ``Goal_Position := Present_Position`` and read it back, enable torque, and
        read ``Torque_Enable`` back on every servo. Only then does the HAL accept
        commands again. On any failure torque is cut again: proven, the read-only
        session is kept (the arm stays limp and observable); not proven, the
        session is closed, the stop is recorded as unacknowledged, and only a
        lifecycle restart recovers.

        Raises:
            ROSRuntimeError: No read-only session (no proven stop: restart the
                lifecycle node), no motor bus, the watcher did not arm, an e-stop
                arrived during the re-arm, or a goal or torque read-back did not
                match.
        """
        with self._bus_lock:
            robot = self._estop_robot
            if robot is None:
                raise ROSRuntimeError(
                    f"{type(self).__name__}.reset_estop(): the e-stop's torque-off was not "
                    "proven, so the bus was closed; restart the lifecycle node and re-align."
                )
            bus = getattr(robot, "bus", None)
            if bus is None or not callable(getattr(bus, "enable_torque", None)):
                raise ROSRuntimeError(
                    f"{type(self).__name__}.reset_estop(): no motor bus to re-arm."
                )
            gen = self._estop_gen
            session: _LeRobotRobot = robot
        watcher: FeetechTorqueWatcher | None = None
        if self._injected_robot is None:
            try:
                watcher = FeetechTorqueWatcher.spawn(
                    self._port,
                    [m.id for m in bus.motors.values()],
                    bus.default_baudrate,
                    lower_ids=_lower_ids(bus),
                )
            except (OSError, RuntimeError) as exc:
                raise ROSRuntimeError(
                    f"SO-100 torque watcher failed to re-arm for {self._port!r}; refusing "
                    f"to energize the servos: {exc}"
                ) from exc
        with self._bus_lock:
            if self._estop_gen != gen or self._estop_robot is not session:
                # An e-stop landed while the watcher armed: it already cut torque.
                if watcher is not None:
                    watcher.stop(clean=True)
                raise ROSRuntimeError(
                    f"{type(self).__name__}.reset_estop(): an e-stop arrived during the "
                    "re-arm; the arm stays stopped."
                )
            self._torque_watcher = watcher
            if not getattr(bus.enable_torque, "holds_pose", False):
                _hold_pose_on_torque_enable(bus)
            try:
                bus.enable_torque(num_retry=_ESTOP_TORQUE_RETRIES)
                wrong = [
                    motor
                    for motor in _SO100_JOINT_NAMES
                    if int(
                        bus.read(
                            "Torque_Enable",
                            motor,
                            normalize=False,
                            num_retry=_ESTOP_TORQUE_RETRIES,
                        )
                    )
                    != _TORQUE_ENABLED
                ]
                if wrong:
                    raise ROSRuntimeError(f"Torque_Enable does not read back 1 on {wrong}")
            except Exception as exc:
                proven = self._cut_torque_keeping_session(bus)
                if not proven:
                    # Only a proven stop may keep the session (and be released again).
                    self._estop_robot = None
                    assert session is not None  # checked under the first lock
                    try:
                        session.disconnect()
                    except Exception as close_exc:  # reason: the watcher cuts torque next
                        log.error(
                            "hal.estop.session_close_failed", port=self._port, error=str(close_exc)
                        )
                    self._last_stop_report = DownstreamStopReport(
                        stopped=False,
                        controllers=tuple(_SO100_JOINT_NAMES),
                        vendor_stop=_ESTOP_VENDOR_STOP,
                        detail=f"re-arm failed ({exc}) and torque off was not proven again",
                    )
                self._stop_torque_watcher(clean=proven)
                raise ROSRuntimeError(
                    f"{type(self).__name__}.reset_estop() failed, torque cut again "
                    f"({'proven' if proven else 'NOT proven: restart the lifecycle node'}): {exc}"
                ) from exc
            self._robot = session
            self._estop_robot = None
            self._connected = True
            self._last_obs_time = time.monotonic()
            self._last_stop_report = None
        log.warning("hal.estop.reset", robot=self.description.name, port=self._port)

    def _cut_torque_keeping_session(self, bus: object) -> bool:
        """Torque off on every servo after a failed re-arm; ``True`` when all read back off."""
        ok = True
        for motor in _SO100_JOINT_NAMES:
            try:
                bus.write(  # type: ignore[attr-defined]  # reason: lerobot MotorsBus
                    "Torque_Enable",
                    motor,
                    _TORQUE_DISABLED,
                    normalize=False,
                    num_retry=_ESTOP_TORQUE_RETRIES,
                )
                value = bus.read(  # type: ignore[attr-defined]  # reason: lerobot MotorsBus
                    "Torque_Enable", motor, normalize=False, num_retry=_ESTOP_TORQUE_RETRIES
                )
                ok = ok and int(value) == _TORQUE_DISABLED
            except Exception as exc:  # reason: try every servo, report the failure
                log.critical("hal.estop.reset.torque_cut_failed", motor=motor, error=str(exc))
                ok = False
        return ok

    def _close_estop_session(self) -> None:
        """Close the read-only session kept after a proven e-stop (if any)."""
        with self._bus_lock:
            robot, self._estop_robot = self._estop_robot, None
        if robot is not None:
            try:
                robot.disconnect()
            except Exception as exc:  # reason: torque is already proven off; log the close
                log.error("hal.estop.session_close_failed", port=self._port, error=str(exc))
            self._unlock_port()

    # ── Internal helpers ───────────────────────────────────────────────────────

    @staticmethod
    def _obs_to_positions(obs: dict[str, float]) -> list[float]:
        """Convert a lerobot observation dict to an ordered position list.

        Non-gripper joints are converted from degrees to radians.
        The gripper value (already 0-100) is normalised to [0, 1].
        """
        result: list[float] = []
        for name in _SO100_JOINT_NAMES:
            val = obs.get(f"{name}.pos", 0.0)
            if name == "gripper":
                result.append(val / 100.0)
            else:
                result.append(_deg_to_rad(val))
        return result

    def _action_to_lerobot(self, action: Action) -> dict[str, float]:
        """Convert an ``Action`` to lerobot's ``{"<joint>.pos": float}`` dict.

        Only ``JOINT_POSITION`` mode is supported.  Uses the first step of the
        chunk (``joint_targets[0]``).

        Raises:
            ROSConfigError: If mode is unsupported, targets are missing, or
                ``joint_names`` does not name every joint in bus order (the
                step is read by position: a joint it leaves out would be
                driven to its 0.0 padding).
        """
        if action.control_mode != ControlMode.JOINT_POSITION:
            raise ROSConfigError(
                f"SO100FollowerHAL only supports JOINT_POSITION; got {action.control_mode!r}."
            )
        if not action.joint_targets or not action.joint_targets[0]:
            raise ROSConfigError("action.joint_targets[0] is required for SO100FollowerHAL.")

        step = action.joint_targets[0]
        n = len(_SO100_JOINT_NAMES)
        if len(step) != n:
            raise ROSConfigError(
                f"action.joint_targets[0] has {len(step)} values; SO-100 has {n} joints."
            )
        refuse_a_row_not_placeable_by_position(action, list(_SO100_JOINT_NAMES), "SO100FollowerHAL")
        return _joint_values_to_lerobot(step)
