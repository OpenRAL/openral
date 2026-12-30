"""openral schema v0 — normative Pydantic v2 contracts for all layers.

This is the single source of truth for the data contracts between layers.
Anything imported from openral_core.__init__ is public API.
Breaking changes require a SemVer MAJOR bump (pre-1.0: MINOR) and a migration entry.
"""

from __future__ import annotations

import base64
import binascii
import difflib
import hashlib
import hmac
import itertools
import math
import os
import re
import warnings
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from enum import Enum, StrEnum
from pathlib import Path
from types import MappingProxyType
from typing import (
    Annotated,
    Any,
    ClassVar,
    Final,
    Literal,
    NamedTuple,
    Self,
    TypeAlias,
    TypeVar,
    get_args,
)

from pydantic import (
    AfterValidator,
    AliasChoices,
    BaseModel,
    ConfigDict,
    Field,
    PositiveFloat,
    StringConstraints,
    TypeAdapter,
    ValidationError,
    ValidationInfo,
    field_serializer,
    field_validator,
    model_validator,
)
from pydantic_core import InitErrorDetails, PydanticCustomError

# ROSConfigError lives in the sibling `exceptions` module and is the
# canonical exception family for any configuration-level failure (see
# CLAUDE.md §5).
from openral_core.code_refs import check_code_ref, check_ros_interface_package
from openral_core.exceptions import ROSConfigError, ROSGPUMemoryError, ROSObjectNotInMemory
from openral_core.time_base import scene_control_rate_hz

_ModelT = TypeVar("_ModelT", bound=BaseModel)


def _repeated(names: Iterable[str]) -> list[str]:
    """The names that occur more than once, sorted (every "names unique" check here)."""
    return sorted(n for n, count in Counter(names).items() if count > 1)


#: ``type`` of the validation error for a key that is not a setting (``_StrictKeys``).
UNKNOWN_KEY_ERROR: Final = "unknown_key"


def _refuse_retired_keys(data: object, retired: Mapping[str, object], why: str) -> object:
    """Drop retired keys that hold their old default; refuse any other value.

    ``retired`` maps each removed field to the default it had. ``model_dump()`` wrote those
    defaults into saved files, where they never asked for anything, so they still load.

    Raises:
        ValueError: A retired key holds another value, so its author expects an effect
            that does not exist.
    """
    if not isinstance(data, Mapping):
        return data
    asked = [key for key in retired if key in data and data[key] != retired[key]]
    if asked:
        raise ValueError(f"{', '.join(asked)}: {why}")
    return {key: value for key, value in data.items() if key not in retired}


def _source_file(info: ValidationInfo) -> str:
    """The file being validated, as ``_load_yaml_model`` recorded it; empty when unknown."""
    return str((info.context or {}).get("manifest_path", ""))


class _StrictKeys(BaseModel):
    """Base of the hand-written settings blocks: an unknown key is refused, never ignored.

    Pydantic's own refusal names the key and its path; this one adds the file and the closest
    real name, since a misspelling is the usual cause.
    """

    model_config = ConfigDict(extra="forbid")

    @model_validator(mode="before")
    @classmethod
    def _refuse_unknown_keys(cls, data: object, info: ValidationInfo) -> object:
        if not isinstance(data, Mapping):
            return data
        path, known = _source_file(info), list(cls.model_fields)
        wrong: list[InitErrorDetails] = []
        for key, value in data.items():
            if key in cls.model_fields:
                continue
            near = difflib.get_close_matches(str(key), known, n=1)
            hint = f"did you mean `{near[0]}`?" if near else f"the settings are {known}."
            message = (
                f"{f'{path}: ' if path else ''}`{key}` is not a setting of {cls.__name__}, so it "
                f"would do nothing; {hint} Correct the key or delete it."
            )
            error = PydanticCustomError(UNKNOWN_KEY_ERROR, "{message}", {"message": message})
            wrong.append(InitErrorDetails(type=error, loc=(str(key),), input=value))
        if wrong:  # pydantic puts the path of this block in front of each key
            raise ValidationError.from_exception_data(cls.__name__, wrong)
        return data


def _errors_under(exc: ValidationError, *loc: str) -> ValidationError:
    """``exc`` with ``loc`` in front of each error's own place."""
    return ValidationError.from_exception_data(
        exc.title,
        [
            InitErrorDetails(
                type=PydanticCustomError(e["type"], "{message}", {"message": e["msg"]}),
                loc=(*loc, *e["loc"]),
                input=e["input"],
            )
            for e in exc.errors()
        ],
    )


def _load_yaml_model(model: type[_ModelT], path: str) -> _ModelT:
    """Load ``path`` as YAML and validate it against ``model``.

    Validators read the path from the context (``manifest_path``): to name the file in an
    error, and to resolve what sits beside it.

    Shared body for every ``from_yaml`` classmethod in this module
    (docs/methods/14-duplication-watch.md — "from_yaml classmethods").
    """
    # Deferred to avoid the yaml import cost at module import.
    from openral_core._safe_yaml import safe_load  # noqa: PLC0415  # reason: deferred

    with open(path, encoding="utf-8") as fh:
        data = safe_load(fh)
    return model.model_validate(data, context={"manifest_path": Path(path)})


# ─── Enums ─────────────────────────────────────────────────────────────────────


class EmbodimentKind(str, Enum):
    """Top-level kinematic class of a robot body."""

    HUMANOID = "humanoid"
    MANIPULATOR = "manipulator"
    BIMANUAL = "bimanual"
    QUADRUPED = "quadruped"
    MOBILE_BASE = "mobile_base"
    MOBILE_MANIPULATOR = "mobile_manipulator"
    DRONE = "drone"


class JointType(str, Enum):
    """Kinematic joint type following URDF conventions."""

    REVOLUTE = "revolute"
    PRISMATIC = "prismatic"
    CONTINUOUS = "continuous"
    FIXED = "fixed"
    FLOATING = "floating"
    PLANAR = "planar"


class ClockOrigin(str, Enum):
    """Authoritative source for OpenRAL ``stamp_ns`` values.

    ``/clock`` is not an origin; it is the ROS 2 projection of one of these
    authorities into nodes that run with ``use_sim_time=true``.
    """

    HOST_WALL = "host_wall"
    SIMULATION = "simulation"
    HARDWARE_SYNCED = "hardware_synced"


class ClockEpoch(str, Enum):
    """Epoch that a ``stamp_ns`` value is measured from."""

    UNIX = "unix"
    SIMULATION_ELAPSED = "simulation_elapsed"
    HARDWARE = "hardware"


JointRole: TypeAlias = Literal[
    "arm",
    "base",
    "gripper",
    "torso",
    "leg",
    "head",
    "neck",
    "wheel",
    "unknown",
]
"""Structural classification of a ``JointSpec``.

Carries the joint's *purpose* in the embodiment's morphology — what
the runner, safety kernel, and dataset bridge need to identify a
channel without relying on name-substring heuristics (e.g.
``"gripper" in name.lower()`` in ``rskill_runner_node._build_joint_permutation``
which silently misclassifies any joint with ``"gripper"`` in the name).

``"unknown"`` is the default so legacy manifests load unchanged; the
fleet annotates incrementally as this rolls out.
"""


class ClockAuthority(BaseModel):
    """Named origin for OpenRAL timestamps across sim, rSkills, ROS, and hardware.

    The invariant is: every serialized ``stamp_ns`` is measured in the active
    deployment's OpenRAL timestamp domain. Simulation deployments may publish
    that domain onto ROS ``/clock``; real deployments normally use host wall
    time or a PTP/hardware clock already synchronized into the graph. rSkills
    consume stamps from this domain; they do not create a separate clock.

    Attributes:
        origin: Physical/logical source of the timestamp domain.
        epoch: Epoch used by ``stamp_ns``.
        clock_id: Stable human-readable authority identifier.
        publishes_ros_clock: Whether this authority is projected onto ROS
            ``/clock`` for nodes using ``use_sim_time``.
        timestep_s: Optional logical simulation/control timestep in seconds.
            ``None`` means event-driven or externally determined.
        notes: Optional operator-facing context.

    Example:
        >>> ClockAuthority.simulation("robocasa", timestep_s=0.05).epoch
        <ClockEpoch.SIMULATION_ELAPSED: 'simulation_elapsed'>
    """

    origin: ClockOrigin
    epoch: ClockEpoch
    clock_id: str = Field(min_length=1)
    publishes_ros_clock: bool = False
    timestep_s: float | None = Field(default=None, gt=0)
    notes: str | None = None

    @classmethod
    def host_wall(cls, clock_id: str = "host_wall") -> ClockAuthority:
        """Return the default real-deployment authority: host wall/ROS system time."""
        return cls(origin=ClockOrigin.HOST_WALL, epoch=ClockEpoch.UNIX, clock_id=clock_id)

    @classmethod
    def simulation(
        cls,
        clock_id: str,
        *,
        timestep_s: float | None = None,
        publishes_ros_clock: bool = True,
    ) -> ClockAuthority:
        """Return a simulator-owned elapsed-time authority."""
        return cls(
            origin=ClockOrigin.SIMULATION,
            epoch=ClockEpoch.SIMULATION_ELAPSED,
            clock_id=clock_id,
            publishes_ros_clock=publishes_ros_clock,
            timestep_s=timestep_s,
        )

    @classmethod
    def hardware_synced(
        cls,
        clock_id: str,
        *,
        epoch: ClockEpoch = ClockEpoch.UNIX,
    ) -> ClockAuthority:
        """Return a hardware/PTP authority already synchronized to the graph."""
        return cls(origin=ClockOrigin.HARDWARE_SYNCED, epoch=epoch, clock_id=clock_id)

    @model_validator(mode="after")
    def _validate_origin_epoch(self) -> ClockAuthority:
        if (
            self.origin is ClockOrigin.SIMULATION
            and self.epoch is not ClockEpoch.SIMULATION_ELAPSED
        ):
            raise ValueError("simulation clock authorities must use epoch='simulation_elapsed'")
        if self.origin is ClockOrigin.HOST_WALL and self.epoch is not ClockEpoch.UNIX:
            raise ValueError("host_wall clock authorities must use epoch='unix'")
        if self.origin is ClockOrigin.HARDWARE_SYNCED and self.publishes_ros_clock:
            raise ValueError(
                "hardware_synced authorities must be mapped into the ROS graph clock, "
                "not published as a competing /clock source"
            )
        return self


class ControlMode(str, Enum):
    """Action space / control interface exposed by a robot or skill."""

    JOINT_POSITION = "joint_position"
    JOINT_VELOCITY = "joint_velocity"
    JOINT_TORQUE = "joint_torque"
    JOINT_TRAJECTORY = "joint_trajectory"
    CARTESIAN_POSE = "cartesian_pose"  # 6D EE pose absolute
    CARTESIAN_DELTA = "cartesian_delta"  # 6D EE delta
    CARTESIAN_TWIST = "cartesian_twist"  # 6D velocity
    BODY_TWIST = "body_twist"  # base linear/angular velocity
    FOOT_PLACEMENT = "foot_placement"  # discrete footsteps
    GRIPPER_BINARY = "gripper_binary"
    GRIPPER_POSITION = "gripper_position"
    DEX_HAND_JOINT = "dex_hand_joint"  # multi-DoF fingers
    # Sim-only robosuite-composite multiplexer flag (e.g.
    # ``HybridMobileBase.set_goal`` reads ``action[-1]`` to switch the
    # arm controller between "achieved" (frozen) and "desired"
    # (responds to delta) modes). 1-D value in ``[-1, +1]``. Real-HW
    # adapters with independent arm + base controllers ignore this.
    COMPOSITE_MODE = "composite_mode"


# Single source of truth for the `openral_msgs/ActionChunk.control_mode`
# uint8 wire encoding. Both producers (`openral_runner.ros_publishing_hal`)
# and consumers (`openral_hal.lifecycle.decode_action_chunk`, the base
# `_on_safe_action` decoder every robot now shares) import this so a
# wire-format change happens in one place. The order
# matches the enum declaration above and the C++ kernel's
# ``cpp/openral_safety_kernel/include/openral_safety_kernel/validator.hpp::ControlMode``.
CONTROL_MODE_TO_UINT8: dict[ControlMode, int] = {
    ControlMode.JOINT_POSITION: 0,
    ControlMode.JOINT_VELOCITY: 1,
    ControlMode.JOINT_TORQUE: 2,
    ControlMode.JOINT_TRAJECTORY: 3,
    ControlMode.CARTESIAN_POSE: 4,
    ControlMode.CARTESIAN_DELTA: 5,
    ControlMode.CARTESIAN_TWIST: 6,
    ControlMode.BODY_TWIST: 7,
    ControlMode.FOOT_PLACEMENT: 8,
    ControlMode.GRIPPER_BINARY: 9,
    ControlMode.GRIPPER_POSITION: 10,
    ControlMode.DEX_HAND_JOINT: 11,
    ControlMode.COMPOSITE_MODE: 12,
}

# Inverse mapping for consumers that decode `ActionChunk.control_mode`
# back to the ControlMode enum.
UINT8_TO_CONTROL_MODE: dict[int, ControlMode] = {v: k for k, v in CONTROL_MODE_TO_UINT8.items()}

# Width of a BODY_TWIST / CARTESIAN_* twist row: (vx, vy, vz, wx, wy, wz).
# Single source for the HAL packers + safety supervisor that validate
# 6-vec twist payloads; matches ``Action.body_twist`` (a 6-tuple).
BODY_TWIST_DIM = 6

# Obstacle-clearance buffer added to the base's circumscribed radius (the
# larger of ``footprint_radius`` and the farthest ``footprint_polygon``
# vertex) to derive the Nav2 costmap ``inflation_radius`` (see
# ``RobotDescription.nav2_param_overrides``). Nav2 requires
# ``inflation_radius >= the circumscribed radius of the padded footprint``,
# else it logs an error and drops the cheap circumscribed-cost gate. The
# default 0.01 m ``footprint_padding`` moves a vertex out by at most
# 0.01·√2 m, and the radius is rounded up to the cell, so a 0.05 m buffer
# (one cell at the default resolution) clears both and gives a thin
# obstacle-avoidance halo.
NAV2_INFLATION_CLEARANCE_M = 0.05


class SensorModality(str, Enum):
    """Physical sensing modality."""

    RGB = "rgb"
    DEPTH = "depth"
    STEREO = "stereo"
    IR = "ir"
    POINT_CLOUD = "point_cloud"
    LIDAR_2D = "lidar_2d"
    IMU = "imu"
    FORCE_TORQUE = "force_torque"
    JOINT_STATE = "joint_state"
    TACTILE_VISION = "tactile_vision"
    TACTILE_ARRAY = "tactile_array"
    AUDIO = "audio"
    GPS = "gps"
    BATTERY = "battery"


class Hand(str, Enum):
    """Laterality of an end-effector."""

    LEFT = "left"
    RIGHT = "right"
    NA = "na"


# ─── Sensors ───────────────────────────────────────────────────────────────────


class IntrinsicsPinhole(_StrictKeys):
    """Pinhole camera intrinsics.

    Attributes:
        width: Image width in pixels.
        height: Image height in pixels.
        fx: Focal length in x (pixels).
        fy: Focal length in y (pixels).
        cx: Principal point x (pixels).
        cy: Principal point y (pixels).
        distortion_model: Distortion model name, in ROS ``CameraInfo`` naming:
            ``plumb_bob`` (Brown, ``[k1, k2, p1, p2, k3]``), ``rational_polynomial``
            (OpenCV rational, ``[k1, k2, p1, p2, k3, k4, k5, k6]``: the radial term
            is ``(1 + k1 r^2 + k2 r^4 + k3 r^6) / (1 + k4 r^2 + k5 r^4 + k6 r^6)``),
            ``equidistant`` (fisheye, ``[k1, k2, k3, k4]``) or ``none``.
        distortion_coeffs: Distortion coefficients, in the model's order.

    Example:
        >>> IntrinsicsPinhole(width=640, height=480, fx=600.0, fy=600.0, cx=320.0, cy=240.0)
        IntrinsicsPinhole(width=640, height=480, fx=600.0, fy=600.0, cx=320.0, cy=240.0, ...)
    """

    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    distortion_model: Literal["plumb_bob", "rational_polynomial", "equidistant", "none"] = (
        "plumb_bob"
    )
    distortion_coeffs: list[float] = Field(default_factory=list)


def scale_intrinsics_to(base: IntrinsicsPinhole, width: int, height: int) -> IntrinsicsPinhole:
    """Linearly rescale pinhole intrinsics to a new render resolution.

    For a camera with a *fixed* field of view, ``fx``/``fy``/``cx``/``cy`` scale
    linearly with the image dimensions: a frame rendered at twice the width has
    twice the focal length (px) and twice the principal-point x. This is the
    consistency rule deploy-sim needs — the canonical manifest pins one nominal
    resolution, but a scene may render the same MuJoCo camera at another
    (``scene.observation_width``/``height``). Publishing the manifest's nominal
    intrinsics on a different-resolution render would back-project depth pixels
    and project occupancy voxels with the wrong focal length, corrupting the
    OctoMap voxels and the 2D→3D object lift. Scaling keeps the published camera
    model matched to whatever was actually rendered.

    The distortion model and coefficients are preserved unchanged (coefficients
    are resolution-independent for the normalised plumb-bob model). When the
    target already equals ``base``'s resolution the input is returned as-is.

    Args:
        base: Nominal pinhole intrinsics (e.g. from a ``SensorSpec``).
        width: Target render width in pixels (``> 0``).
        height: Target render height in pixels (``> 0``).

    Returns:
        Intrinsics scaled so ``(fx, fy, cx, cy)`` correspond to ``(width,
        height)`` at the same field of view as ``base``.

    Raises:
        ValueError: If ``width`` or ``height`` is not strictly positive.

    Example:
        >>> base = IntrinsicsPinhole(width=256, height=256, fx=256.0, fy=256.0, cx=128.0, cy=128.0)
        >>> hi = scale_intrinsics_to(base, 640, 640)
        >>> (hi.width, hi.fx, hi.cx)
        (640, 640.0, 320.0)
    """
    if width <= 0 or height <= 0:
        raise ValueError(f"target resolution must be positive; got ({width}, {height})")
    if width == base.width and height == base.height:
        return base
    sx = width / base.width
    sy = height / base.height
    return IntrinsicsPinhole(
        width=width,
        height=height,
        fx=base.fx * sx,
        fy=base.fy * sy,
        cx=base.cx * sx,
        cy=base.cy * sy,
        distortion_model=base.distortion_model,
        distortion_coeffs=list(base.distortion_coeffs),
    )


class CameraSimPlacement(BaseModel):
    """Where a camera sensor's (RGB or depth) camera sits in the sim MJCF.

    Lets the generic HAL camera rig (``openral_hal._camera_rig``) splice a
    manifest camera into a bare-arm MJCF that ships no ``<camera>`` elements, so
    a ``deploy sim`` digital twin renders the robot's declared cameras without a
    per-robot scene composer. A camera is a property of the robot's sensor suite
    (the wrist camera is bolted to the gripper; the overhead camera is a declared
    sensor), so its sim pose lives on the ``SensorSpec``, not in a scene.

    The rig only splices a camera that is *absent* from the loaded MJCF, so this
    is a no-op for scene-attached or already-composed models (those carry their
    own cameras).

    Attributes:
        parent_body: MJCF body the camera is rigidly mounted to (tracks that
            body's pose — e.g. the gripper/``Fixed_Jaw`` for a wrist camera).
            ``None`` mounts it world-fixed in ``<worldbody>`` (an overhead /
            third-person camera).
        pos: Camera position ``(x, y, z)`` in metres, in ``parent_body``'s frame
            (or world when ``parent_body`` is ``None``).
        target: Look-at point ``(x, y, z)`` in the same frame; the camera's
            MuJoCo ``-z`` view axis is oriented from ``pos`` toward it.
        up: World-up hint used to level the camera roll. Defaults to ``(0, 0, 1)``.
            A camera physically mounted upside-down (e.g. a wrist phone bolted
            inverted on the gripper) uses ``(0, 0, -1)`` to roll the image 180°.
        fovy_deg: Vertical field of view in degrees. ``None`` derives it from the
            sensor's pinhole ``intrinsics`` (``2·atan(height / (2·fy))``) so the
            rendered FoV matches the declared camera model.

    Example:
        >>> CameraSimPlacement(pos=(0.5, 0.3, 0.75), target=(0.5, 0.3, 0.0)).parent_body is None
        True
    """

    model_config = ConfigDict(extra="forbid")

    parent_body: str | None = None
    pos: tuple[float, float, float]
    target: tuple[float, float, float]
    up: tuple[float, float, float] = (0.0, 0.0, 1.0)
    fovy_deg: float | None = None


class SensorSpec(_StrictKeys):
    """Generalizable sensor descriptor — covers all modalities.

    Attributes:
        name: Human-readable sensor name, e.g. "head_rgb", "left_wrist_depth".
        modality: Physical sensing modality.
        frame_id: tf2 frame name.
        parent_frame: tf2 parent frame (for static transform).
        static_transform_xyz_rpy: Static transform from parent to this sensor.
        static_transform_calibrated: ``static_transform_xyz_rpy`` is a measured
            calibration of this robot's mount, not a nominal (CAD) value. A real deploy
            with the world-voxel check runs a cloud source only on a calibrated mount
            (``openral_core.depth_extrinsic``).
        intrinsics_calibrated: ``intrinsics`` were measured for this robot's camera, not
            a nominal stand-in: a sim renders this field of view (not the twin's), and a
            real DA3 depth estimate may scale by it.
        rate_hz: Expected publishing rate in Hz.
        intrinsics: Pinhole camera intrinsics (if applicable).
        encoding: Image encoding, e.g. "rgb8", "16UC1".
        vla_feature_key: VLA observation dict key this sensor maps to, e.g.
            'observation.images.camera1'. Used by skill loaders to auto-wire
            sensors to VLA input_features.
        shares_mount_with: Another sensor of this robot that is the same physical
            device (a stereo camera's colour stream and its depth): this one sits at
            THAT sensor's mount (``parent_frame`` + ``static_transform_xyz_rpy``, a
            unit's calibration included), so a sim renders both from one pose.
            ``None``: the sensor declares its own mount, if any.
        ros2_topic: The image topic an *external* ROS 2 driver publishes
            (``/camera/color/image_raw``, ``/zed/zed_node/...``). ``None`` (every
            in-tree manifest) means OpenRAL itself produces the sensor (sim
            bridge or sensor leg) under the canonical ``camera_topic(name, kind)``
            layout. Today it is read only by the RealSense calibration command.
            Nothing remaps it onto ``camera_topic(name)`` yet (ADR-0108 Decision
            2, not implemented), so a camera served only by a vendor driver does
            not reach the canonical topics: bind it through a ``deploy_binding``
            (e.g. the ``ros2_image`` backend) to publish it there.
        ros2_msg_type: ROS 2 message type, e.g. "sensor_msgs/Image". None for
            non-ROS robots (USB, sim-only).
        qos_profile: QoS profile key.
        catalog_id: Optional sensor catalog id used as provenance for a
            catalog-backed physical device. The spec remains fully materialized;
            calibrated intrinsics, placement, feature keys, and serials stay on
            this instance.
        vendor: Sensor vendor name.
        model: Sensor model, e.g. "RealSense D455".
        driver_pkg: ROS 2 driver package name.
        metadata: Additional key-value metadata.
    """

    model_config = ConfigDict(use_enum_values=True)

    name: str
    modality: SensorModality
    frame_id: str
    parent_frame: str | None = None
    static_transform_xyz_rpy: tuple[float, float, float, float, float, float] | None = None
    static_transform_calibrated: bool = False
    rate_hz: float
    # Image / depth / stereo
    intrinsics: IntrinsicsPinhole | None = None
    intrinsics_calibrated: bool = False
    encoding: str | None = None
    fov_h_deg: float | None = None
    fov_v_deg: float | None = None
    # Optional override carrying the MJCF/MuJoCo camera name when it differs
    # from this sensor's logical ``name`` (issue #191 Phase 3b — mirrors
    # ``JointSpec.sim_joint_name``). ``MujocoArmHAL.read_images`` renders it, else
    # ``name`` if a composed scene renamed it, keying the frame by the sensor
    # ``name`` so ``SimSensorBridge`` finds it. ``None`` = "MJCF camera
    # name matches ``name``" (the common case). E.g. openarm's ``base`` sensor
    # renders the MJCF ``top`` camera.
    sim_camera_name: str | None = None
    # Where this camera sits in the sim MJCF. When set, the generic
    # HAL camera rig (``openral_hal._camera_rig``) splices the camera into a
    # bare-arm MJCF that ships no ``<camera>`` elements, so a ``deploy sim`` twin
    # renders the robot's declared cameras without a per-robot scene composer.
    # ``None`` = not rigged (the MJCF is expected to already declare the camera,
    # e.g. a scene-attached or composed-props model).
    sim_placement: CameraSimPlacement | None = None
    shares_mount_with: str | None = None
    # LiDAR / point cloud
    n_channels: int | None = None
    range_min_m: float | None = None
    range_max_m: float | None = None
    # IMU
    accel_noise_density: float | None = None
    gyro_noise_density: float | None = None
    # F/T
    n_axes: int | None = None
    # Tactile
    tactile_grid: tuple[int, int] | None = None
    vla_feature_key: str | None = None
    # ROS 2 wiring
    ros2_topic: str | None = None
    ros2_msg_type: str | None = None
    qos_profile: Literal["sensor_data", "reliable", "transient_local", "parameters"] = "sensor_data"
    # Driver / vendor
    catalog_id: str | None = Field(
        default=None,
        pattern=r"^[a-z0-9][a-z0-9_-]*/[a-z0-9][a-z0-9_.-]*$",
        description=(
            "Optional openral_sensors catalog id for the physical device this "
            "fully materialized SensorSpec was derived from. Calibration and "
            "instance wiring remain explicit on the spec."
        ),
    )
    vendor: str | None = None
    model: str | None = None
    driver_pkg: str | None = None
    # Real-device binding for `openral deploy run` — the runtime counterpart to
    # `sim_placement`. Host-specific (`openral detect` fills it per host); a
    # manifest that names one reference cell commits that cell's binding. A robot
    # sensor carries it in robot.yaml only — a deploy scene never touches a robot
    # sensor; a workcell camera carries it on its own DeployScene.sensors entry.
    # See `SensorDeployBinding`. Forward ref (defined with the reader
    # schemas below) resolved by the `SensorSpec.model_rebuild()` after it.
    deploy_binding: SensorDeployBinding | None = None
    metadata: dict[str, object] = Field(default_factory=dict)

    @property
    def is_depth_camera(self) -> bool:
        """A depth / point-cloud camera with intrinsics.

        The one test for "can this be back-projected into a cloud": the sim bridge's
        depth synth, the sim cloud topic (``deploy_cloud_topic``), the
        Nav2-over-visual-SLAM guard and the launch's depth-camera pick all use it.

        Example:
            >>> desc = RobotDescription.from_yaml("robots/panda_mobile/robot.yaml")
            >>> ", ".join(s.name for s in desc.sensors if s.is_depth_camera)
            'front_depth'
        """
        return self.modality in ("depth", "point_cloud") and self.intrinsics is not None

    @property
    def is_cloud_source(self) -> bool:
        """A depth camera or 3D lidar whose driver can feed ``octomap_server`` a cloud.

        Wider than :attr:`is_depth_camera`: a real driver builds its own
        ``PointCloud2``, so no pinhole intrinsics are needed (a 3D lidar has none).
        On a real deploy any such sensor auto-enables the octomap leg, which then
        needs the driver's topic pinned (:func:`deploy_cloud_topic`).

        Example:
            >>> SensorSpec(
            ...     name="lidar", modality="point_cloud", frame_id="lidar", rate_hz=10.0
            ... ).is_cloud_source
            True
        """
        return self.modality in ("depth", "point_cloud")


#: Root of the canonical camera topic layout. Spelled here and nowhere else; build
#: topics with :func:`camera_topic`.
CAMERA_TOPIC_PREFIX: Final[str] = "/openral/cameras"


class CameraTopicKind(StrEnum):
    """Per-camera stream suffix under ``CAMERA_TOPIC_PREFIX/<sensor name>/``."""

    IMAGE = "image"
    CAMERA_INFO = "camera_info"
    DEPTH_IMAGE = "depth/image"
    DEPTH_CAMERA_INFO = "depth/camera_info"
    POINTS = "points"
    #: The robot self-filter's per-pixel robot mask (mono8: 0 free, 128 uncertain,
    #: 255 robot), at the depth image's stamp.
    ROBOT_MASK = "robot_mask"


def camera_topic(
    name: str,
    kind: CameraTopicKind = CameraTopicKind.IMAGE,
    *,
    prefix: str = CAMERA_TOPIC_PREFIX,
) -> str:
    """The canonical ROS topic of camera ``name``'s ``kind`` stream.

    ``<prefix>/<name>/<kind>`` — the only place the camera layout is spelled.
    Producers (sim bridge, sensor leg) and consumers (world state, perception,
    reasoner, Foxglove, launch files) all build through it, so a camera's
    publisher and subscribers can never drift apart.

    Args:
        name: ``SensorSpec.name`` of the camera.
        kind: Which stream of that camera.
        prefix: Topic root; override only for a namespaced graph.

    Returns:
        The absolute topic name.

    Raises:
        ROSConfigError: ``name`` is empty or contains ``/``.

    Example:
        >>> camera_topic("wrist")
        '/openral/cameras/wrist/image'
        >>> camera_topic("front_depth", CameraTopicKind.POINTS)
        '/openral/cameras/front_depth/points'
    """
    if not name or "/" in name:
        raise ROSConfigError(f"camera name must be a non-empty single path segment, got {name!r}")
    return f"{prefix}/{name}/{kind.value}"


class SensorBundle(_StrictKeys):
    """Multi-modal sensor group, e.g. RealSense D455 = (RGB, depth, IMU).

    Attributes:
        bundle_name: Unique name for this bundle.
        sensors: List of constituent sensor specs.
        sync: Synchronization strategy.
        sync_tolerance_ms: Tolerance for approximate synchronization.
    """

    bundle_name: str
    sensors: list[SensorSpec]
    sync: Literal["hardware", "approximate", "none"] = "approximate"
    sync_tolerance_ms: float = 30.0


def sensor_name_to_slot(description: RobotDescription | None) -> dict[str, str]:
    """Map each RGB sensor NAME to its VLA slot, in manifest order.

    The slot is the ``vla_feature_key`` suffix (``observation.images.camera1``
    -> ``camera1``), falling back to the sensor name when the sensor declares
    no key. Slots are the one camera namespace shared by ``openral sim run``,
    ``deploy sim`` and ``deploy run``: ``image_preprocessing.aliases`` keys
    and adapter ``camera_keys`` are slots, while topics and sim renders stay
    keyed by sensor name.

    Example:
        >>> desc = RobotDescription.from_yaml("robots/so101_follower/robot.yaml")
        >>> sensor_name_to_slot(desc)
        {'top': 'camera1', 'wrist': 'camera2'}
    """
    if description is None:
        return {}
    return {
        s.name: s.vla_feature_key.rsplit(".", 1)[-1] if s.vla_feature_key else s.name
        for s in description.sensors
        if s.modality == "rgb"
    }


def required_vla_camera_slots(
    manifest: RSkillManifest, description: RobotDescription | None
) -> tuple[str, ...]:
    """RGB VLA slots an rSkill consumes on this robot, in robot manifest order.

    The robot's slots (``sensor_name_to_slot``) trimmed to the ones the
    manifest's ``sensors_required`` names by ``vla_feature_key`` — a Franka
    exposes ``camera3`` for VLABench while a LIBERO skill wants only
    ``camera1``/``camera2``. All robot slots when the manifest names none.

    Example:
        >>> desc = RobotDescription.from_yaml("robots/franka_panda/robot.yaml")
        >>> skill = RSkillManifest.from_yaml("rskills/smolvla-libero/rskill.yaml")
        >>> required_vla_camera_slots(skill, desc)
        ('camera1', 'camera2')
    """
    slots = tuple(sensor_name_to_slot(description).values())
    required = _required_rgb_slots(manifest.sensors_required)
    return tuple(slot for slot in slots if slot in required) if required else slots


def check_scene_sensor_overrides(
    manifest_sensors: Iterable[SensorSpec], scene_sensors: Iterable[SensorSpec]
) -> None:
    """Refuse a scene sensor entry that names a sensor the robot manifest defines.

    A sensor the robot manifest declares belongs to the robot: its name, modality and
    frames live in ``robot.yaml``, so every scene on that robot sees the same camera.
    ``DeployScene.sensors`` only adds workcell cameras, under names the manifest does
    not use, and those carry their own geometry and binding. What differs per host or
    per physical unit (device path, driver topic, calibrated mount and intrinsics) goes
    in a ``RobotUnit`` overlay instead (``resolve_sensor_overlays``).

    Args:
        manifest_sensors: The robot manifest's ``sensors``.
        scene_sensors: The ``DeployScene.sensors`` entries.

    Raises:
        ROSConfigError: A scene entry reuses a manifest sensor's name.

    Example:
        >>> desc = RobotDescription.from_yaml("robots/openarm/robot.yaml")
        >>> check_scene_sensor_overrides(desc.sensors, [])
    """
    robot_names = {s.name for s in manifest_sensors}
    clashes = [entry.name for entry in scene_sensors if entry.name in robot_names]
    if clashes:
        raise ROSConfigError(
            f"scene sensor(s) {', '.join(repr(n) for n in clashes)} are defined by the robot "
            "manifest. A deploy scene never redefines a robot camera — its name, modality and "
            "frames live in robots/<robot_id>/robot.yaml. Put a per-host binding or per-unit "
            "calibration in a unit overlay (robots/<robot_id>/units/<unit>.yaml, selected by "
            "the scene's robot_unit or $OPENRAL_ROBOT_UNIT), or give a workcell camera its own "
            "name."
        )


def merge_deploy_sensors(
    manifest_sensors: Iterable[SensorSpec],
    scene_sensors: Iterable[SensorSpec],
) -> list[SensorSpec]:
    """The deploy's sensor set: the robot manifest's sensors, then the scene's workcell ones.

    A scene only adds sensors (``check_scene_sensor_overrides`` refuses one that reuses a
    manifest sensor's name), so this is a checked concatenation, in declaration order.

    Raises:
        ROSConfigError: A scene entry names a sensor the robot manifest defines.

    Example:
        >>> desc = RobotDescription.from_yaml("robots/so101_follower/robot.yaml")
        >>> ", ".join(s.name for s in merge_deploy_sensors(desc.sensors, []))
        'top, wrist'
    """
    manifest = list(manifest_sensors)
    scene = list(scene_sensors)
    check_scene_sensor_overrides(manifest, scene)
    return [*manifest, *scene]


def sim_scene_description(
    description: RobotDescription, backend_options: Mapping[str, object] | None
) -> RobotDescription:
    """The robot as a sim scene runs it: the scene's control rate and its simulated sensors.

    Three ``SceneSpec.backend_options`` keys change the robot a sim scene drives. Every
    ``deploy sim`` consumer (the CLI, the launch's kernel / runner / recorder rates,
    ``build_hal``'s scene-attached HAL) and the Isaac scene apply them here, so all of
    them read one description:

    * ``control_freq_hz`` replaces ``action_spec.control_freq_hz``
      (:func:`openral_core.time_base.scene_control_rate_hz`): the runner ticks, the
      HAL publishes proprio and the sim steps at the scene's rate.
    * ``sim_sensors``: ``SensorSpec`` entries the scene simulates for this robot only,
      appended to its sensors. Depth cameras only (the world map's input on a robot
      whose real cameras are RGB), with intrinsics and no ``deploy_binding`` (nothing
      real publishes them); a name the manifest uses is refused.
    * ``gripper_joint_curve``: ``{gripper joint: [(value, urdf value), …]}`` replaces
      that joint's ``JointSpec.urdf_curve`` — how this twin's jaw reading maps onto
      the URDF finger, so the kernel, the self-filter, /tf and the sim pose one finger
      (issue #533).
    * ``link_attachments`` entries with ``collision`` (boxes, capsules or spheres in
      the carrying link's frame): the carried prim (a tote on a lift) becomes a rigid
      link of the robot, ``fixed_attachments`` child of that link, named after the
      prim. The kernel then checks it against the world and the arms, and the octomap
      self-filter drops its returns as it drops the robot's own, so a carrier that
      rides the robot leaves no trail in the world map. Pairs with every link rigidly
      fixed to the carrying link (their distance never changes) are allowed; the hand
      links' pairs are not (openral-pro#109): the kernel checks them and offers them to an
      exemption provider, which tolerates the hand reaching in by phase. In a scene
      of several robots, only this robot's (``$OPENRAL_SCENE_ROBOT``) entries apply.

    Pure (``openral_core`` has no logging dependency): each caller reports the result
    (``deploy sim`` prints it, ``SimAttachedHAL`` logs ``sim.time_base``, the runner's
    goal span records ``control.rate_hz``). A real deploy never calls this: the
    hardware's rate and sensors are the manifest's.

    Raises:
        ROSConfigError: A bad ``control_freq_hz``, a rate override on a manifest
            without ``action_spec``, or a ``sim_sensors`` entry that is invalid, not a
            depth camera with intrinsics, bound to hardware, or reuses a manifest name or
            another entry's, or a merged description ``RobotDescription`` refuses (e.g.
            a ``shares_mount_with`` naming no mount-declaring sensor).

    Example:
        >>> desc = RobotDescription.from_yaml("robots/so101_follower/robot.yaml")
        >>> sim_scene_description(desc, {"control_freq_hz": 60}).control_rate_hz
        60.0
        >>> sim_scene_description(desc, {}) is desc
        True
    """
    options = backend_options or {}
    update: dict[str, object] = {}
    manifest_hz = description.control_rate_hz
    scene_hz = scene_control_rate_hz(options, manifest_hz)
    if scene_hz is not None and scene_hz != manifest_hz:
        if description.action_spec is None:
            raise ROSConfigError(
                f"backend_options.control_freq_hz={scene_hz:g} overrides the control rate of "
                f"robot {description.name!r}, which declares no action_spec."
            )
        update["action_spec"] = description.action_spec.model_copy(
            update={"control_freq_hz": scene_hz}
        )
    raw_sensors = options.get("sim_sensors")
    if raw_sensors:
        try:
            added = TypeAdapter(list[SensorSpec]).validate_python(raw_sensors)
        except ValidationError as exc:
            raise ROSConfigError(f"backend_options.sim_sensors is invalid: {exc}") from exc
        bad = [s.name for s in added if not s.is_depth_camera or s.deploy_binding is not None]
        if bad:
            raise ROSConfigError(
                f"backend_options.sim_sensors {bad}: a simulated sensor must be a depth "
                "camera with intrinsics and no deploy_binding."
            )
        dupes = _repeated(s.name for s in added)
        if dupes:
            raise ROSConfigError(f"backend_options.sim_sensors names {dupes} more than once.")
        update["sensors"] = merge_deploy_sensors(description.sensors, added)
    raw_curves = options.get("gripper_joint_curve")
    if raw_curves:
        update["joints"] = _with_urdf_curves(
            description, raw_curves, "backend_options.gripper_joint_curve"
        )
    carriers = _link_attachment_carriers(description, options.get("link_attachments"))
    if carriers is not None:
        update.update(carriers)
    if not update:
        return description
    # Re-run RobotDescription's validators on the merged robot (``model_copy`` skips
    # them), so e.g. a sim sensor's dangling ``shares_mount_with`` is refused here.
    try:
        return RobotDescription.model_validate({**dict(description), **update})
    except ValidationError as exc:
        raise ROSConfigError(
            f"robot {description.name!r} with this scene's backend_options is invalid: {exc}"
        ) from exc


#: Suffix of the fixed joint ``sim_scene_description`` adds for a scene carrier: its child
#: link is the carrier (``moveit_config.moveit_hand_contact_pairs`` reads it).
CARRIER_JOINT_SUFFIX = "_carrier_joint"


def _link_attachment_carriers(
    description: RobotDescription, raw: object
) -> dict[str, object] | None:
    """The ``sim_scene_description`` update that makes collision-bearing carriers robot links.

    ``None`` when no entry of ``raw`` (``backend_options.link_attachments``) for this robot
    declares ``collision``.

    Raises:
        ROSConfigError: An entry with no ``prim``, a carrier on a link the robot does not
            have, a carrier name a link already uses, or ``collision`` entries that are not
            collision primitives.
    """
    if not isinstance(raw, list):
        return None
    me = os.environ.get("OPENRAL_SCENE_ROBOT")  # openral_core.scene_paths.SCENE_ROBOT_ENV
    entries = [
        a
        for a in raw
        if isinstance(a, Mapping)
        and a.get("collision")
        and (a.get("robot") is None or me is None or a.get("robot") == me)
    ]
    if not entries:
        return None
    links = {j.child_link for j in description.joints} | {
        f.child_link for f in description.fixed_attachments
    }
    links |= {j.parent_link for j in description.joints} | {
        f.parent_link for f in description.fixed_attachments
    }
    links |= {m.child_link for m in description.mimic_joints} | {
        m.parent_link for m in description.mimic_joints
    }
    fixed = list(description.fixed_attachments)
    geometry = list(description.collision_geometry)
    pairs = list(description.allowed_collision_pairs)
    for entry in entries:
        if not isinstance(entry.get("prim"), str) or not entry["prim"]:
            raise ROSConfigError(f"link_attachments entry {dict(entry)!r} names no prim.")
        name = entry["prim"].replace("/", "_")
        link = str(entry.get("link", ""))
        if link not in links:
            raise ROSConfigError(
                f"link_attachments {entry['prim']!r} rides {link!r}, which is not a link of "
                f"robot {description.name!r}."
            )
        if name in links:
            raise ROSConfigError(
                f"link_attachments {entry['prim']!r} would add link {name!r}, which robot "
                f"{description.name!r} already has."
            )
        try:
            prims = TypeAdapter(list[LinkCollisionGeometry]).validate_python(
                [{**dict(c), "link_name": name} for c in entry["collision"]]
            )
        except (ValidationError, TypeError, ValueError) as exc:
            raise ROSConfigError(
                f"link_attachments {entry['prim']!r}: collision is invalid: {exc}"
            ) from exc
        # Every link rigidly fixed to the carrying one keeps a constant distance to the
        # carrier: checking those pairs could only latch a stop that never clears.
        rigid = {link}
        grown = True
        while grown:  # ponytail: a fixed chain is a handful of rows; re-scan until stable
            grown = False
            for f in fixed:
                for a, b in ((f.parent_link, f.child_link), (f.child_link, f.parent_link)):
                    if a in rigid and b not in rigid:
                        rigid.add(b)
                        grown = True
        fixed.append(
            FixedAttachment(
                name=f"{name}{CARRIER_JOINT_SUFFIX}",
                parent_link=link,
                child_link=name,
                origin_xyz=(0.0, 0.0, 0.0),
                origin_rpy=(0.0, 0.0, 0.0),
            )
        )
        geometry.extend(prims)
        # Only geometric facts are allowed pairs. The hand reaching into the carrier is a
        # contact phase: the kernel offers a hand-against-carrier pair to its exemption
        # provider (API v6), and a planned motion keeps clear of it.
        pairs.extend((name, other) for other in sorted(rigid))
        links.add(name)
    return {
        "fixed_attachments": fixed,
        "collision_geometry": geometry,
        "allowed_collision_pairs": pairs,
    }


def link_attachment_carrier_links(backend_options: Mapping[str, object] | None) -> list[str]:
    """The links ``sim_scene_description`` adds for this robot's collision-bearing carriers.

    The launch hands them to the kernel as ``collision_carrier_links``: what a carrier
    holds rests in it by design, so its geometry is checked against the arms
    (self-collision) and the scene's other robots, not against the world grid (its
    contents) or an attached payload, held or frozen after release (lifted out of it, or
    released into it). The kernel refuses them outside ``hal_mode == "sim"``.

    Example:
        >>> link_attachment_carrier_links(
        ...     {
        ...         "link_attachments": [
        ...             {"prim": "A/Tote", "link": "l", "collision": [{}]},
        ...             {"prim": "B", "link": "l"},
        ...         ]
        ...     }
        ... )
        ['A_Tote']
    """
    raw = (backend_options or {}).get("link_attachments")
    me = os.environ.get("OPENRAL_SCENE_ROBOT")  # openral_core.scene_paths.SCENE_ROBOT_ENV
    return [
        str(a["prim"]).replace("/", "_")
        for a in (raw if isinstance(raw, list) else [])
        if isinstance(a, Mapping)
        and a.get("collision")
        and (a.get("robot") is None or me is None or a.get("robot") == me)
    ]


def collision_boxes_aabb(
    collision: Iterable[Mapping[str, object]] | None,
) -> tuple[list[float], list[float]] | None:
    """``(lo, hi)`` of the axis-aligned box around box collision primitives in their link frame.

    Each entry is a ``LinkCollisionGeometry`` without ``link_name`` (URDF rpy). ``None``
    with no entries or any non-box one: the box would not bound the geometry.

    Example:
        >>> wall = {
        ...     "shape": {"shape": "box", "half_extents_m": [0.1, 0.2, 0.05]},
        ...     "origin_xyz_rpy": [0.3, 0.0, -0.4, 0.0, 0.0, 0.0],
        ... }
        >>> lo, hi = collision_boxes_aabb([wall])
        >>> tuple(round(v, 3) for v in lo)
        (0.2, -0.2, -0.45)
        >>> tuple(round(v, 3) for v in hi)
        (0.4, 0.2, -0.35)
        >>> sphere = {"shape": {"shape": "sphere", "radius_m": 0.1}}
        >>> collision_boxes_aabb([wall, sphere]) is None
        True
    """
    corners: list[tuple[float, ...]] = []
    for c in collision or []:
        geom = LinkCollisionGeometry.model_validate({**dict(c), "link_name": "carrier"})
        if not isinstance(geom.shape, BoxShape):
            return None
        x, y, z, roll, pitch, yaw = geom.origin_xyz_rpy
        cr, sr, cp, sp = math.cos(roll), math.sin(roll), math.cos(pitch), math.sin(pitch)
        cy, sy = math.cos(yaw), math.sin(yaw)
        rot = (
            (cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr),
            (sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr),
            (-sp, cp * sr, cp * cr),
        )
        for corner in itertools.product(*((-h, h) for h in geom.shape.half_extents_m)):
            corners.append(
                tuple(
                    o + sum(r * v for r, v in zip(row, corner, strict=True))
                    for o, row in zip((x, y, z), rot, strict=True)
                )
            )
    if not corners:
        return None
    return [min(c[i] for c in corners) for i in range(3)], [
        max(c[i] for c in corners) for i in range(3)
    ]


def link_attachment_contents(backend_options: Mapping[str, object] | None) -> dict[str, object]:
    """``robot_self_filter`` params for the contents of this robot's carriers, or ``{}``.

    A ``link_attachments`` entry with ``collision`` and ``contents_above_m`` holds the
    objects it ``carries`` inside its bounding box, raised by ``contents_above_m`` (what
    sticks out over the rim). While the base drives, the self-filter drops the points in
    that box: the carried objects ride the robot then, and would otherwise leave a trail
    in the world map. Parked, the contents are mapped as any object is; the carrier itself
    never is (issue #844), and the octomap bridge clears what the contents left once the
    carrier moves (``carrier_contents_above_m``, per link, tells it where the rim is). The box
    is in the carrier link's frame (``sim_scene_description`` adds the link).
    In a scene of several robots, only this robot's (``$OPENRAL_SCENE_ROBOT``) entries apply.

    Raises:
        ROSConfigError: ``contents_above_m`` is not a finite number >= 0, or its entry
            ``collision`` is empty or not all boxes (``collision_boxes_aabb``).

    Example:
        >>> wall = {
        ...     "shape": {"shape": "box", "half_extents_m": [0.1, 0.2, 0.05]},
        ...     "origin_xyz_rpy": [0.3, 0.0, -0.4, 0.0, 0.0, 0.0],
        ... }
        >>> p = link_attachment_contents(
        ...     {
        ...         "link_attachments": [
        ...             {"prim": "Tote", "link": "l", "collision": [wall], "contents_above_m": 0.1}
        ...         ]
        ...     }
        ... )
        >>> p["carrier_contents_links"], [round(v, 3) for v in p["carrier_contents_boxes"]]
        (['Tote'], [0.3, 0.0, -0.35, 0.0, 0.0, 0.0, 0.1, 0.2, 0.1])
    """
    raw = (backend_options or {}).get("link_attachments")
    me = os.environ.get("OPENRAL_SCENE_ROBOT")  # openral_core.scene_paths.SCENE_ROBOT_ENV
    links: list[str] = []
    boxes: list[float] = []
    rims: list[float] = []
    for entry in raw if isinstance(raw, list) else []:
        if not isinstance(entry, Mapping) or entry.get("contents_above_m") is None:
            continue
        if entry.get("robot") is not None and me is not None and entry.get("robot") != me:
            continue
        above = entry["contents_above_m"]
        number = isinstance(above, int | float) and not isinstance(above, bool)
        if not number or not 0 <= above < math.inf:
            raise ROSConfigError(
                f"link_attachments {entry.get('prim')!r}: contents_above_m must be a finite "
                f"number >= 0, got {above!r}"
            )
        aabb = collision_boxes_aabb(entry.get("collision"))
        if aabb is None:
            raise ROSConfigError(
                f"link_attachments {entry['prim']!r}: contents_above_m needs collision, "
                "all of it boxes"
            )
        lo, hi = aabb
        hi[2] += float(above)
        links.append(str(entry["prim"]).replace("/", "_"))
        rims.append(float(above))
        boxes.extend([(a + b) / 2 for a, b in zip(lo, hi, strict=True)] + [0.0, 0.0, 0.0])
        boxes.extend((b - a) / 2 for a, b in zip(lo, hi, strict=True))
    if not links:
        return {}
    return {
        "carrier_contents_links": links,
        "carrier_contents_boxes": boxes,
        "carrier_contents_above_m": rims,
    }


def _with_urdf_curves(
    description: RobotDescription, raw: object, what: str, *, grippers_only: bool = True
) -> list[JointSpec]:
    """``description.joints`` with each entry of ``raw`` as that joint's ``urdf_curve``.

    The points (``(value, urdf value)``, any order) are sorted by value. ``what`` names
    the source in errors (a sim scene's ``backend_options`` or a robot unit).
    ``grippers_only`` limits the names to ``role: gripper`` joints (``gripper_joint_curve``);
    a unit's ``joint_curve`` may name any joint.

    Raises:
        ROSConfigError: Not a mapping, a name that is not an allowed joint, or points
            ``JointSpec.urdf_curve`` refuses.
    """
    if not isinstance(raw, Mapping):
        raise ROSConfigError(f"{what} must map joint -> points")
    allowed = {j.name for j in description.joints if j.role == "gripper" or not grippers_only}
    unknown = sorted(set(map(str, raw)) - allowed)
    if unknown:
        kind = "gripper joint" if grippers_only else "joint"
        raise ROSConfigError(f"{what} names no {kind}: {unknown} (known: {sorted(allowed)})")
    joints: list[JointSpec] = []
    for joint in description.joints:
        points = raw.get(joint.name)
        if points is None:
            joints.append(joint)
            continue
        try:
            if any(len(p) != _MIN_CURVE_POINTS for p in points):
                raise ValueError("every point must be a (value, urdf value) pair")
            curve = tuple(sorted((float(p[0]), float(p[1])) for p in points))
            joints.append(JointSpec.model_validate({**dict(joint), "urdf_curve": curve}))
        except (TypeError, ValueError, IndexError) as exc:
            raise ROSConfigError(f"{what}[{joint.name!r}] is invalid: {exc}") from exc
    return joints


ROBOT_UNIT_ENV = "OPENRAL_ROBOT_UNIT"
"""Env var naming the ``robots/<robot_id>/units/<unit>.yaml`` overlay for this host.

Wins over ``DeployScene.robot_unit`` so one committed scene runs on several cells."""

UNIT_SERIAL_ENV = "OPENRAL_UNIT_SERIAL"
"""Env var with this unit's serial number; wins over ``RobotUnit.serial``."""
ORG_ID_ENV = "OPENRAL_ORG_ID"
"""Env var with the deploying organisation's id; wins over ``RobotUnit.org_id``."""
SITE_ID_ENV = "OPENRAL_SITE_ID"
"""Env var with the deployer site the unit runs at (no manifest field: sites move)."""

_RESOURCE_TOKEN = r"^[A-Za-z0-9._:-]{1,64}$"
"""An identity value safe inside ``OTEL_RESOURCE_ATTRIBUTES`` (no ``,`` / ``=`` / spaces)."""


class UnitIdentity(NamedTuple):
    """Which machine is running, for every telemetry and compliance record it emits.

    Stamped on the OTel resource as ``openral.unit.serial`` / ``openral.org.id`` /
    ``openral.site.id`` (EU Machinery Regulation 2023/1230: the log must name the machine).
    """

    serial: str | None
    org_id: str | None
    site_id: str | None


def resolve_unit_identity(
    robot_yaml: str | Path, scene_unit: str | None, *, required: bool
) -> UnitIdentity:
    """The serial, org and site of the unit this host runs.

    Each value is its env var if set (``$OPENRAL_UNIT_SERIAL`` / ``$OPENRAL_ORG_ID`` /
    ``$OPENRAL_SITE_ID``), else the selected ``RobotUnit``'s field (unit chosen as in
    ``resolve_sensor_overlays``), else, for serial and org on a real deploy, the openral.com
    enrolment (``openral robot link``). A real deploy (``required``) without a serial is refused:
    records that cannot name the machine they came from are not evidence of anything.

    Raises:
        ROSConfigError: ``required`` and no serial resolves, or a value is not a plain token.

    Example:
        >>> resolve_unit_identity("robots/franka_panda/robot.yaml", None, required=False).org_id
    """
    from openral_core.robot_ui import (  # noqa: PLC0415  # reason: robot_ui imports this module
        RobotEnrolment,
        enrolment_path,
    )

    unit_name = os.environ.get(ROBOT_UNIT_ENV) or scene_unit
    unit = load_robot_unit(robot_yaml, unit_name) if unit_name else None
    # A robot linked to openral.com carries its serial (and org) in its enrolment. Real
    # deploys only: a sim run on the robot's computer is not that unit's evidence.
    path = enrolment_path()
    enrolled = None
    serial = os.environ.get(UNIT_SERIAL_ENV) or (unit.serial if unit else None)
    org_id = os.environ.get(ORG_ID_ENV) or (unit.org_id if unit else None)
    # Read only when it would fill a gap: a broken file never blocks a deploy that has both.
    if required and not (serial and org_id) and path.is_file():
        try:
            enrolled = RobotEnrolment.model_validate_json(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:  # pydantic's ValidationError is a ValueError
            raise ROSConfigError(f"{path}: not a robot enrolment ({exc})") from exc
    identity = UnitIdentity(
        serial=serial or (enrolled.serial if enrolled else None),
        org_id=org_id or ((enrolled.org or None) if enrolled else None),
        site_id=os.environ.get(SITE_ID_ENV) or None,
    )
    for field, value in identity._asdict().items():
        if value is not None and not re.fullmatch(_RESOURCE_TOKEN, value):
            raise ROSConfigError(
                f"unit {field} {value!r} must match {_RESOURCE_TOKEN} "
                "(it rides in OTEL_RESOURCE_ATTRIBUTES)"
            )
    if required and identity.serial is None:
        raise ROSConfigError(
            f"a hardware deploy needs the unit's serial: link the robot on openral.com "
            f"(`openral robot link`), set ${UNIT_SERIAL_ENV}, or `serial:` in the "
            f"robots/<robot>/units/<unit>.yaml selected by ${ROBOT_UNIT_ENV}"
        )
    return identity


def apply_sensor_overlays(
    sensors: Iterable[SensorSpec], overlays: Iterable[SensorOverlay]
) -> list[SensorSpec]:
    """Robot-manifest sensors with each ``SensorOverlay``'s set fields laid over them.

    An overlay only replaces the per-host / per-unit fields ``SensorOverlay`` allows
    (``deploy_binding``, ``ros2_topic``, ``static_transform_xyz_rpy``, ``intrinsics``);
    name, modality and frames stay the manifest's. The result is re-validated as a
    ``SensorSpec``.

    Raises:
        ROSConfigError: An overlay names no manifest sensor, or names one twice.

    Example:
        >>> desc = RobotDescription.from_yaml("robots/so101_follower/robot.yaml")
        >>> fix = SensorOverlay(name="top", static_transform_xyz_rpy=(0, 0, 0.5, 0, 0, 0))
        >>> apply_sensor_overlays(desc.sensors, [fix])[0].static_transform_xyz_rpy
        (0.0, 0.0, 0.5, 0.0, 0.0, 0.0)
    """
    by_name: dict[str, SensorOverlay] = {}
    for overlay in overlays:
        if overlay.name in by_name:
            raise ROSConfigError(f"sensor overlay names {overlay.name!r} twice")
        by_name[overlay.name] = overlay
    out = list(sensors)
    unknown = sorted(set(by_name) - {s.name for s in out})
    if unknown:
        raise ROSConfigError(
            f"sensor overlay(s) {', '.join(repr(n) for n in unknown)} name no robot-manifest "
            f"sensor (manifest has: {', '.join(s.name for s in out)})"
        )
    return [
        SensorSpec.model_validate(
            {**s.model_dump(), **by_name[s.name].model_dump(exclude={"name"}, exclude_unset=True)}
        )
        if s.name in by_name
        else s
        for s in out
    ]


def load_robot_unit(robot_yaml: str | Path, unit: str) -> RobotUnit:
    """Load ``<robot_yaml dir>/units/<unit>.yaml`` and check it belongs to that robot.

    Raises:
        ROSConfigError: The file is missing, or its ``robot_id`` / ``unit`` disagree with
            the manifest directory name / the requested unit.

    Example:
        >>> load_robot_unit("robots/so101_follower/robot.yaml", "bench_laptop").robot_id
        'so101_follower'
    """
    manifest_dir = Path(robot_yaml).parent
    path = manifest_dir / "units" / f"{unit}.yaml"
    if not path.is_file():
        have = sorted(p.stem for p in (manifest_dir / "units").glob("*.yaml"))
        raise ROSConfigError(
            f"robot unit {unit!r} not found at {path} (available: {', '.join(have) or 'none'})"
        )
    loaded = RobotUnit.from_yaml(str(path))
    if loaded.robot_id != manifest_dir.name or loaded.unit != unit:
        raise ROSConfigError(
            f"{path} declares robot_id={loaded.robot_id!r} unit={loaded.unit!r}; "
            f"expected robot_id={manifest_dir.name!r} unit={unit!r}"
        )
    return loaded


def gripper_hands(description: RobotDescription) -> tuple[tuple[str, ...], ...]:
    """The robot's hands: its ``role: gripper`` joints' ``child_link``s, grouped per hand.

    A hand is the set of gripper joints that hang off one arm: joints sharing a
    ``parent_link``, plus any gripper joint whose parent is another gripper joint's
    child (a chained finger). An SO-101's one jaw joint is one hand; an OpenArm's two
    finger-pair joints are two hands (one per arm); an R1 Pro's four finger joints are
    two hands of two fingers. The reasoner's grasp grounding makes a declaration name
    one hand; the HAL's approach-armed grasp target arms for one hand at a time.

    Example:
        >>> gripper_hands(RobotDescription.from_yaml("robots/openarm/robot.yaml"))
        (('openarm_left_finger_pair',), ('openarm_right_finger_pair',))
        >>> gripper_hands(RobotDescription.from_yaml("robots/r1pro/robot.yaml"))[0]
        ('left_gripper_finger_link1', 'left_gripper_finger_link2')
    """
    grippers = [j for j in description.joints if j.role == "gripper"]
    parent_of = {j.child_link: j.parent_link for j in grippers}
    hands: dict[str, list[str]] = {}
    for j in grippers:
        hands.setdefault(_gripper_mount(parent_of, j.parent_link), []).append(j.child_link)
    return tuple(tuple(links) for links in hands.values())


def hand_joint(description: RobotDescription, contact_links: Sequence[str]) -> str | None:
    """The one gripper joint whose ``child_link`` a declaration names, else ``None``.

    The ``ObjectQuery.hand`` hint (issue #418): a hand of several finger joints, or links
    of no gripper joint, give no hint.

    Example:
        >>> so101 = RobotDescription.from_yaml("robots/so101_follower/robot.yaml")
        >>> hand_joint(so101, ["moving_jaw"])
        'gripper'
    """
    names = [
        j.name for j in description.joints if j.role == "gripper" and j.child_link in contact_links
    ]
    return names[0] if len(names) == 1 else None


def gripper_command_to_position(
    description: RobotDescription, joint_name: str
) -> Callable[[float], float]:
    """Map a gripper joint's command value into the units of its measured position.

    A gripper command travels in its end effector's ``command_convention``; the joint's
    position is reported in its ``position_limits`` units. They coincide for most
    manifests (DROID's and the SO-101's ``normalized_open_unit`` on a ``[0, 1]`` channel,
    the OpenArm's ``raw_joint_rad``), but not for panda_mobile: its commands are
    robosuite's ``normalized_close_symmetric`` (``+1`` closed, ``-1`` open) while
    Isaac reports the jaw as a ``[0 closed, 1 open]`` fraction of its travel (#861). A
    stall read that compares the two raw would take a ``+1`` close for an open command.

    For a normalised convention the map is linear between the convention's closed / open
    command values and the joint's closed / open ends, clamped to that travel (the sim
    scenes drive the jaw the same way, ``tools/isaac_manifest_scene``'s
    ``manifest_to_urdf_gripper``). The closed end is ``closure_calibration.closed_position``,
    else the ``position_limits`` end nearer zero; the open end is the limit farther from it.
    ``raw_joint_rad`` (or no declared convention) is already the joint's value and maps to
    itself. ``width_meters`` has no mapping onto a joint (Isaac refuses it too).

    The driving end effector is the actuated, non-``tool`` one named like the joint, else
    the one mounted on the joint's hand (r1pro's ``left_gripper`` drives both left fingers,
    each mapped onto its own limits), else, on a robot with one gripper joint, every
    actuated non-``tool`` end effector (franka_panda's ``panda_hand`` drives
    ``panda_gripper``): the Isaac scene's ``IsaacActionLayout.grippers_for`` rule. A
    convention a sim scene declares in place of the end effector's
    (``scene_gripper_convention``) is not seen here.

    Args:
        description: The robot manifest.
        joint_name: A ``role: "gripper"`` joint.

    Returns:
        ``command -> position`` for that joint.

    Raises:
        ROSConfigError: The joint is not a gripper joint of the manifest; its end
            effectors declare conflicting conventions; gripper end effectors declare a
            convention but none can be tied to this joint (by name, hand mount or a single
            gripper); the convention is ``width_meters``; or a
            normalised convention drives a joint with no ``position_limits``.

    Example:
        >>> d = RobotDescription.from_yaml("robots/panda_mobile/robot.yaml")
        >>> to_position = gripper_command_to_position(d, "panda_gripper")
        >>> to_position(1.0), to_position(-1.0), to_position(0.0)
        (0.0, 1.0, 0.5)
        >>> droid = RobotDescription.from_yaml("robots/droid_franka_robotiq/robot.yaml")
        >>> gripper_command_to_position(droid, "finger_joint")(0.3)
        0.3
    """
    grippers = [j for j in description.joints if j.role == "gripper"]
    spec = next((j for j in grippers if j.name == joint_name), None)
    if spec is None:
        raise ROSConfigError(
            f"{joint_name!r} is not a role='gripper' joint of {description.name!r}."
        )
    drivers = _gripper_drivers(description, joint_name)
    if drivers is None:
        raise ROSConfigError(
            f"no end effector of {description.name!r} can be tied to gripper {joint_name!r}, "
            "so its command's unit is unknown."
        )
    conventions = {ee.command_convention for ee in drivers}
    if len(conventions) > 1:
        raise ROSConfigError(
            f"end effectors driving gripper {joint_name!r} of {description.name!r} declare "
            f"conflicting command conventions {sorted(str(c) for c in conventions)}."
        )
    convention = next(iter(conventions), None)
    if convention == "width_meters":
        raise ROSConfigError(
            f"gripper {joint_name!r} of {description.name!r} takes width_meters commands, "
            "which have no mapping onto the joint's position."
        )
    ends = GRIPPER_CONVENTION_ENDS.get(convention or "")
    if ends is None:
        return float
    if spec.position_limits is None:
        raise ROSConfigError(
            f"gripper {joint_name!r} of {description.name!r} takes a normalised command but "
            "declares no position_limits to map it onto."
        )
    lo, hi = (float(v) for v in spec.position_limits)
    calibration = spec.closure_calibration
    closed = calibration.closed_position if calibration is not None else min(lo, hi, key=abs)
    opened = hi if abs(hi - closed) >= abs(lo - closed) else lo
    cmd_closed, cmd_open = ends

    def to_position(value: float) -> float:
        fraction = min(max((float(value) - cmd_closed) / (cmd_open - cmd_closed), 0.0), 1.0)
        return closed + fraction * (opened - closed)

    return to_position


def _gripper_drivers(
    description: RobotDescription, joint_name: str
) -> list[EndEffectorSpec] | None:
    """End effectors whose ``command_convention`` drives gripper ``joint_name``; ``None``: untied.

    The actuated non-``tool`` end effector named like the joint, else on a robot with one
    gripper joint every actuated non-``tool`` one (``gripper_command_to_position`` refuses
    conflicting conventions), else the one mounted on the joint's hand (its ``parent_link`` is
    the finger's mount, as ``gripper_hands``: r1pro's ``left_gripper`` drives both left
    fingers). ``None`` when the
    robot declares conventions but none can be tied to this joint; ``[]`` when it declares
    none (the joint's value is its own).
    """
    declared = [
        ee
        for ee in description.end_effectors
        if ee.actuated and ee.kind != "tool" and ee.command_convention is not None
    ]
    grippers = [j for j in description.joints if j.role == "gripper"]
    parent_of = {j.child_link: j.parent_link for j in grippers}
    mounts = {_gripper_mount(parent_of, j.parent_link) for j in grippers if j.name == joint_name}
    # One gripper: every declared end effector drives it, so conflicting conventions are refused.
    # Several (a hand per arm, a hand of fingers): the end effectors mounted on its hand.
    drivers = [ee for ee in declared if ee.name == joint_name] or (
        declared if len(grippers) == 1 else [ee for ee in declared if ee.parent_link in mounts]
    )
    return None if declared and not drivers else drivers


def jaw_position_maps(
    description: RobotDescription, *, convention: str | None = None
) -> dict[str, Callable[[float], float]]:
    """Per gripper joint: a ``GRIPPER_POSITION`` command -> the jaw position the sim drives.

    THE conversion a gripper command gets where it becomes a joint column (#864), shared by
    the HAL's slot groups (``SimAttachedHAL``), the object tracker's stalled-jaw read
    (``TrackerSession.jaw_to_position``) and the Isaac action layout
    (``IsaacActionLayout.to_position``): ``gripper_command_to_position`` per joint.
    ``convention`` is a scene's registered ``gripper_convention``, read in place of every
    gripper end effector's (LIBERO drives franka_panda, ``normalized_open_unit``, with
    robosuite's ``normalized_close_symmetric``: its +1 closes). The map is linear and keeps no
    state: a backend whose jaw integrates its commands (robosuite's ``PandaGripper`` takes only
    the sign, 0.2 of the travel per step) reports the target it holds instead
    (``SimAttachedHAL``'s ``held_gripper_commands`` read), never rebuilt from the commands.
    A gripper the manifest ties to no end effector is left out (placed as sent); every
    other unit error raises, and so does a ``convention`` that is no ``GripperConvention``
    (a misspelt one would otherwise map as the identity).

    Example:
        >>> d = RobotDescription.from_yaml("robots/panda_mobile/robot.yaml")
        >>> linear = jaw_position_maps(d)["panda_gripper"]
        >>> linear(0.5)
        0.25
        >>> franka = RobotDescription.from_yaml("robots/franka_panda/robot.yaml")
        >>> grip = jaw_position_maps(franka, convention="normalized_close_symmetric")
        >>> to_jaw = grip["panda_gripper"]
        >>> to_jaw(1.0)
        0.0
    """
    if convention is not None:
        if convention not in get_args(GripperConvention):
            raise ROSConfigError(
                f"gripper convention {convention!r} is not a GripperConvention "
                f"({', '.join(get_args(GripperConvention))})."
            )
        description = description.model_copy(
            update={
                "end_effectors": [
                    e.model_copy(update={"command_convention": convention})
                    if e.actuated and e.kind != "tool"
                    else e
                    for e in description.end_effectors
                ]
            }
        )
    return {
        j.name: gripper_command_to_position(description, j.name)
        for j in description.joints
        if j.role == "gripper" and _gripper_drivers(description, j.name) is not None
    }


def _gripper_mount(parent_of: Mapping[str, str], link: str) -> str:
    """Climb a chained finger (``parent_of``: gripper child -> parent link) to its arm link."""
    seen: set[str] = set()
    while link in parent_of and link not in seen:
        seen.add(link)
        link = parent_of[link]
    return link


def resolve_sensor_overlays(
    robot_yaml: str | Path, scene_unit: str | None, *, required: bool
) -> list[SensorOverlay]:
    """The sensor overlays of the robot unit this host runs.

    The unit is ``$OPENRAL_ROBOT_UNIT`` if set, else the scene's ``robot_unit``. With
    neither, there is nothing to overlay; but when ``required`` (a real deploy) and the
    robot ships a ``units/`` directory, that is refused: its bindings and calibration
    are per unit, so running on the manifest's nominal values would be a silent guess.

    Raises:
        ROSConfigError: A required unit is not selected, or the selected one is invalid.

    Example:
        >>> resolve_sensor_overlays("robots/franka_panda/robot.yaml", None, required=True)
        []
    """
    unit = os.environ.get(ROBOT_UNIT_ENV) or scene_unit
    if not unit:
        units_dir = Path(robot_yaml).parent / "units"
        if required and units_dir.is_dir():
            have = sorted(p.stem for p in units_dir.glob("*.yaml"))
            raise ROSConfigError(
                f"{Path(robot_yaml).parent.name} has per-unit sensor overlays "
                f"({', '.join(have)}) but none is selected: set ${ROBOT_UNIT_ENV} or the "
                "scene's robot_unit to the unit this host drives"
            )
        return []
    return list(load_robot_unit(robot_yaml, unit).sensors)


def unit_gripper_curves(
    description: RobotDescription, robot_yaml: str | Path, scene_unit: str | None
) -> RobotDescription:
    """The robot with its unit's calibration curves as its joints' ``urdf_curve``.

    The real-deploy counterpart of a sim scene's ``backend_options.gripper_joint_curve``
    (``sim_scene_description``): a reading maps onto its URDF joint through the unit's
    servo calibration, which is per unit. ``gripper_joint_curve`` names grippers (a jaw's
    stroke); ``joint_curve`` any joint (e.g. a wrist roll whose calibrated zero is a
    quarter turn from the URDF's). The unit is ``$OPENRAL_ROBOT_UNIT`` if set, else
    ``scene_unit``; with neither, or a unit without curves, ``description`` itself.

    Raises:
        ROSConfigError: The unit is invalid, names an unknown joint (or a non-gripper in
            ``gripper_joint_curve``), names one joint in both maps, or has a bad curve.

    Example:
        >>> desc = RobotDescription.from_yaml("robots/so101_follower/robot.yaml")
        >>> real = unit_gripper_curves(desc, "robots/so101_follower/robot.yaml", "bench_laptop")
        >>> real.joints[-1].urdf_curve is not None
        True
    """
    unit = os.environ.get(ROBOT_UNIT_ENV) or scene_unit
    if not unit:
        return description
    loaded = load_robot_unit(robot_yaml, unit)
    both = sorted(set(loaded.gripper_joint_curve) & set(loaded.joint_curve))
    if both:
        raise ROSConfigError(
            f"unit {unit!r} names {both} in both gripper_joint_curve and joint_curve"
        )
    if loaded.gripper_joint_curve:
        description = description.model_copy(
            update={
                "joints": _with_urdf_curves(
                    description, loaded.gripper_joint_curve, f"unit {unit!r} gripper_joint_curve"
                )
            }
        )
    if loaded.joint_curve:
        description = description.model_copy(
            update={
                "joints": _with_urdf_curves(
                    description,
                    loaded.joint_curve,
                    f"unit {unit!r} joint_curve",
                    grippers_only=False,
                )
            }
        )
    return description


def publishing_sensors(
    manifest_sensors: Iterable[SensorSpec],
    scene_sensors: Iterable[SensorSpec],
    hal_mode: str,
) -> list[SensorSpec]:
    """The sensors that actually publish a camera topic on a deploy.

    Sim: the manifest's sensors, which the sim sensor bridge renders (bound or not; a
    scene-only hardware camera has no sim publisher). Real: ``merge_deploy_sensors``, keeping
    only sensors with a ``deploy_binding`` — an unbound sensor gets no reader and so no topic.
    The one rule both ``openral deploy`` (pre-launch decisions) and ``deploy_e2e.launch.py``
    (which camera each consumer subscribes to) use, so they cannot disagree.

    Example:
        >>> arm = RobotDescription.from_yaml("robots/openarm/robot.yaml")
        >>> sim = publishing_sensors(arm.sensors, [], "sim")
        >>> ", ".join(s.name for s in sim if s.modality == "rgb")
        'top, wrist_left, wrist_right'
        >>> bound = publishing_sensors(arm.sensors, [], "real")  # bindings in the manifest
        >>> ", ".join(s.name for s in bound)
        'head_zed, top, wrist_left, wrist_right'
    """
    if hal_mode != "real":
        return list(manifest_sensors)
    return [s for s in merge_deploy_sensors(manifest_sensors, scene_sensors) if s.deploy_binding]


def deploy_cloud_topic(
    manifest_sensors: Iterable[SensorSpec],
    *,
    pinned: str | None,
    hal_mode: str,
    estimated_camera: str | None = None,
) -> str:
    """The ``PointCloud2`` topic a deploy's cloud consumers read, or ``""`` when it has none.

    ``octomap_server`` (``cloud_in``) and the world-state object lift's depth fallback
    both read it. A pinned ``DeployRuntime.octomap_cloud_topic`` wins. Next, a
    ``DeployRuntime.estimated_depth_camera``: the depth provider publishes that RGB
    camera's DA3 cloud on ``camera_topic(<name>, POINTS)``, sim and real alike.
    Otherwise, in sim, the sim sensor bridge back-projects each :attr:`SensorSpec.is_depth_camera`
    onto ``camera_topic(<name>, POINTS)``, so exactly one such camera names the cloud.
    On a real deploy nothing in-tree publishes a cloud (the sensor leg publishes depth
    *images*), so the answer is ``""`` until the driver's own topic is pinned. The one
    rule ``openral deploy`` (pre-launch refusal) and ``deploy_e2e.launch.py`` share.

    Raises:
        ROSConfigError: sim, nothing pinned, and several depth cameras: which one is
            mapped must be declared (pin ``runtime.octomap_cloud_topic``), not "first
            one wins".

    Example:
        >>> desc = RobotDescription.from_yaml("robots/panda_mobile/robot.yaml")
        >>> deploy_cloud_topic(desc.sensors, pinned=None, hal_mode="sim")
        '/openral/cameras/front_depth/points'
        >>> deploy_cloud_topic(desc.sensors, pinned=None, hal_mode="real")
        ''
        >>> deploy_cloud_topic(desc.sensors, pinned="/camera/depth/color/points", hal_mode="real")
        '/camera/depth/color/points'
        >>> deploy_cloud_topic(desc.sensors, pinned=None, hal_mode="real", estimated_camera="head")
        '/openral/cameras/head/points'
    """
    if pinned:
        return pinned
    if estimated_camera:
        return camera_topic(estimated_camera, CameraTopicKind.POINTS)
    if hal_mode == "real":
        return ""
    depth = [s.name for s in manifest_sensors if s.is_depth_camera]
    if len(depth) > 1:
        raise ROSConfigError(
            f"several depth cameras ({', '.join(depth)}) could feed the world map; pin "
            "runtime.octomap_cloud_topic to the one to map, e.g. "
            f"{camera_topic(depth[0], CameraTopicKind.POINTS)!r}"
        )
    return camera_topic(depth[0], CameraTopicKind.POINTS) if depth else ""


# ─── Joints / Actuation ────────────────────────────────────────────────────────


class GripperClosureCalibration(BaseModel):
    """How a ``role: gripper`` joint's *position* reads "closed on an object".

    The position-stall grasp trigger (``openral_hal._grasp_trigger``) needs no effort
    channel: a jaw commanded toward closed that settles short of the command by more than
    its empty-close error is stalled on something. These are the numbers that turn that into
    thresholds, in the joint's own position units: robot-type constants of the gripper
    mechanism, declared in the robot manifest and derived from teleop data; not per cell
    (CLAUDE.md §1.2: cited measurements, never a library default).

    Attributes:
        closed_position: The commanded position of a fully closed jaw. Must be an end of the
            joint's ``position_limits``: "closer to closed" is read as the distance to it.
        closed_rest_offset: How far from ``closed_position`` the jaw rests when it closes on
            nothing (mechanical stop, servo deadband). Measured from teleop data.
        stall_gap: How much further from closed than the command (beyond
            ``closed_rest_offset``) a settled jaw must sit to read as stalled on an object.
            Also (halved) the hysteresis for slip / release / re-seat, and the close-command
            band when ``close_band`` is unset.
        settle_tolerance: Largest position span over the trigger's settle window for the jaw
            to count as stationary. A few position-encoder LSBs.
        close_band: How far from ``closed_position`` a command may be and still count as a
            close command, the band ATTACH reads. ``None`` (the default) is ``stall_gap``,
            the behaviour before this field existed. A gripper whose policy grasps with a
            partly open command (the SO-101's SmolVLA holds an orange commanded at ~0.20 of
            its travel) needs a wider band than its stall threshold.

    Example:
        >>> GripperClosureCalibration(
        ...     closed_position=0.0,
        ...     closed_rest_offset=0.0086,
        ...     stall_gap=0.08,
        ...     settle_tolerance=0.001,
        ... ).stall_gap
        0.08
        >>> GripperClosureCalibration(
        ...     closed_position=0.0, stall_gap=0.02, settle_tolerance=0.01, close_band=0.25
        ... ).command_band
        0.25
        >>> GripperClosureCalibration(
        ...     closed_position=0.0, stall_gap=0.08, settle_tolerance=0.001
        ... ).command_band
        0.08
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    closed_position: float
    closed_rest_offset: float = Field(default=0.0, ge=0.0)
    stall_gap: float = Field(gt=0.0)
    settle_tolerance: float = Field(gt=0.0)
    close_band: float | None = Field(default=None, gt=0.0)

    @property
    def command_band(self) -> float:
        """The close-command band in force: ``close_band``, else ``stall_gap``."""
        return self.close_band if self.close_band is not None else self.stall_gap


_Finite = Annotated[float, Field(allow_inf_nan=False)]


def _refuse_nan_or_negative(value: float | None) -> float | None:
    """Refuse a ceiling that is NaN or negative; ``None`` and ``inf`` mean "no bound"."""
    if value is not None and not value >= 0.0:  # False on NaN too
        raise ValueError(f"a limit must be >= 0 and not NaN; got {value}")
    return value


_Limit = Annotated[float, AfterValidator(_refuse_nan_or_negative)]
"""A safety ceiling. The kernel tests ``value > limit``, which a NaN limit never trips."""


class JointSpec(_StrictKeys):
    """URDF-derived joint specification.

    Attributes:
        name: Joint name matching the URDF.
        joint_type: Kinematic joint type.
        parent_link: Parent link name.
        child_link: Child link name.
        axis_xyz: Rotation/translation axis unit vector.
        position_limits: (min, max) in the unit of the value that travels
            on this channel — radians or metres for arm joints, and
            ``(0.0, 1.0)`` for a gripper whose HAL contract is a normalised
            jaw fraction (i.e. one declared ``normalised`` in
            ``SimDescription.grippers``). The safety kernel's envelope,
            the rSkill runner's pre-clamp and the supervisor's
            ``gripper_min`` / ``gripper_max`` all compare a **commanded
            Action value** against these bounds, so declaring a normalised
            gripper's mechanical radian range here stops the envelope from
            constraining that channel at all (issue #62). A mechanical range
            that differs from the channel unit belongs in
            ``SimGripperDescription.ctrl_range`` / the URDF.
        velocity_limit: Maximum velocity (rad/s, or m/s for a prismatic joint). The
            safety kernel compares it with JOINT_VELOCITY rows only: a JOINT_POSITION
            or JOINT_TRAJECTORY row has no step or speed bound.
        effort_limit: Maximum effort (N or Nm).
        has_position_sensor: Whether position feedback is available.
        has_velocity_sensor: Whether velocity feedback is available.
        has_torque_sensor: Whether the joint has a dedicated joint torque
            sensor. A torque *estimate* derived from motor current does
            not count: declare ``False`` for current-derived estimates so
            force decisions do not over-trust them.
        backlash_estimate: Estimated backlash in radians.
        actuator_kind: Type of actuator.
        sim_joint_name: Optional override carrying the **MJCF/MuJoCo
            joint name** as it appears in the simulator's compiled
            model when that name differs from ``name``. The HAL
            uses ``name`` for the world-state contract (it's the
            URDF-shaped logical identifier the safety supervisor sees
            on every chunk); a separate ``sim_joint_name`` lets a
            sim-adapter look up ``mj_name2id`` without hardcoding
            robosuite / robocasa / MuJoCo naming conventions in
            backend modules. ``None`` means "the MJCF joint name
            matches ``name``" — true for every fixed-base
            manipulator we ship; only mobile bases and humanoids
            whose MJCF auto-prefixes joints (robosuite's
            ``mobilebase0_…`` namespace, GR-1's ``robot0_…``) need
            it.
        role: Structural classification. The downstream
            runner / safety / dataset-bridge code identifies grippers
            and base DoFs by this tag instead of substring-matching the
            joint name (which silently misclassifies any joint
            containing ``"gripper"``, e.g. ``"gripper_pose"``). Default
            ``"unknown"`` keeps legacy manifests loadable; the fleet
            annotates incrementally as this rolls out.
        closure_calibration: Position-stall grasp-trigger calibration for a
            ``role: "gripper"`` joint (``GripperClosureCalibration``). ``None``
            = uncalibrated: the HAL's vision attachment leg refuses to arm a
            trigger on that joint rather than guess thresholds.
        fixed_jaw_link: For a ``role: "gripper"`` joint whose fixed jaw is
            part of a body link rather than a finger link of its own (the
            SO-101: the fixed jaw is the ``gripper`` link, the joint's
            ``parent_link``), the link that carries that fixed jaw. Read by
            the MuJoCo sim attachment evidence, which counts that link's body as
            the gripper's second contact branch (it must be the joint's
            ``parent_link``; #752), and by the tracked grasp exemption (issue
            #418 K2, an exemption-provider
            rule since ADR-0121 step 3; the kernel's
            ``tracked_grasp_extra_contact_links``), which may then exempt it
            against the selected tracked object's box like the moving jaw;
            the legacy ``grasp_contact_links`` allowlist is unchanged.
            ``None`` (default) = the jaws are all finger links.
        origin_xyz: Fixed translation (metres) of this joint's frame in
            its ``parent_link`` frame — the URDF ``<joint><origin xyz>``.
            With ``origin_rpy`` and ``axis_xyz`` it gives the
            kernel everything it needs for forward kinematics.
            Default ``(0, 0, 0)``; populated by the offline lowering tool
            (from MJCF/URDF) only for robots that enable self-collision
            checking — legacy manifests are unaffected.
        origin_rpy: Fixed orientation (roll, pitch, yaw, radians) of this
            joint's frame in its ``parent_link`` frame — the URDF
            ``<joint><origin rpy>``. Default ``(0, 0, 0)``.
        urdf_curve: For a joint whose reported value is not the URDF joint
            value its link moves by (a gripper's stroke; a servo whose calibrated
            zero is not the URDF's, e.g. a wrist roll a quarter turn off), the piecewise-linear
            calibration ``((value, urdf value), …)``: at least two points,
            finite, strictly increasing in ``value`` and strictly monotonic in
            ``urdf value``; clamped outside the end points (``numpy.interp``).
            The Robotiq 2F-85 reads a jaw fraction ``f`` its URDF ``finger_joint``
            takes as ``pi/4 (1 - f)``; the OpenArm jaw in the Isaac restock twin
            reads 0.316 rad where its URDF finger is at 0.42 (issue #533). Every
            consumer that poses the link applies it: the safety kernel and the
            self-filter (``collision_curve_*``), the HAL's ``~/urdf_joint_states``
            (``urdf_joint_map``), the Isaac sidecar. A ``MimicJoint`` reads its
            leader's URDF value (``urdf_value``), never the reported one. ``None``
            (default) = the value is the URDF value. A sim scene's
            ``backend_options.gripper_joint_curve`` replaces it for that twin
            (``sim_scene_description``).
    """

    name: str
    joint_type: JointType
    parent_link: str
    child_link: str
    axis_xyz: tuple[_Finite, _Finite, _Finite] = (0.0, 0.0, 1.0)
    origin_xyz: tuple[_Finite, _Finite, _Finite] = (0.0, 0.0, 0.0)
    origin_rpy: tuple[_Finite, _Finite, _Finite] = (0.0, 0.0, 0.0)
    position_limits: tuple[float, float] | None = None
    velocity_limit: _Limit | None = None
    effort_limit: _Limit | None = None
    has_position_sensor: bool = True
    has_velocity_sensor: bool = True
    has_torque_sensor: bool = False
    backlash_estimate: float | None = None
    actuator_kind: (
        Literal["dc", "bldc", "stepper", "servo", "tendon", "hydraulic", "pneumatic"] | None
    ) = None
    sim_joint_name: str | None = None
    role: JointRole = "unknown"
    closure_calibration: GripperClosureCalibration | None = None
    fixed_jaw_link: str | None = None
    urdf_curve: tuple[tuple[float, float], ...] | None = None

    @field_validator("position_limits")
    @classmethod
    def _position_limits_are_a_range(
        cls, value: tuple[float, float] | None
    ) -> tuple[float, float] | None:
        """Refuse a NaN or inverted range; an infinite end means "no bound"."""
        if value is not None and not value[0] <= value[1]:  # False on NaN too
            raise ValueError(f"position_limits needs min <= max and no NaN; got {value}")
        return value

    @model_validator(mode="after")
    def _fixed_jaw_only_on_a_gripper(self) -> JointSpec:
        if self.fixed_jaw_link is not None and (self.role != "gripper" or not self.fixed_jaw_link):
            raise ValueError(
                f"joint {self.name!r}: fixed_jaw_link needs role 'gripper' and a link name"
            )
        return self

    @model_validator(mode="after")
    def _check_urdf_curve(self) -> JointSpec:
        if self.urdf_curve is None:
            return self
        check_urdf_curve(self.urdf_curve, f"joint {self.name!r} urdf_curve")
        return self

    def urdf_value(self, value: float) -> float:
        """The URDF joint value this joint's link is posed at for reported ``value``.

        Example:
            >>> j = JointSpec(
            ...     name="finger_joint",
            ...     joint_type="revolute",
            ...     parent_link="a",
            ...     child_link="b",
            ...     role="gripper",
            ...     urdf_curve=((0.0, 0.8), (1.0, 0.0)),
            ... )
            >>> j.urdf_value(0.25), j.urdf_value(2.0)
            (0.6000000000000001, 0.0)
        """
        if self.urdf_curve is None:
            return value
        return curve_value(self.urdf_curve, value)

    def urdf_slope(self, value: float) -> float:
        """``d urdf_value / d value`` at ``value`` (``0`` where the curve clamps)."""
        if self.urdf_curve is None:
            return 1.0
        return curve_slope(self.urdf_curve, value)


_MIN_CURVE_POINTS = 2
"""A calibration curve's fewest points, and the length of each ``(value, urdf value)`` pair."""


def check_urdf_curve(points: Sequence[Sequence[float]], what: str) -> None:
    """Refuse a calibration curve ``JointSpec.urdf_curve`` cannot hold.

    Raises:
        ValueError: Fewer than two points, a point that is not a finite pair, values
            that are not strictly increasing, or URDF values not strictly monotonic.

    Example:
        >>> check_urdf_curve([(0.0, 0.0), (1.0, 0.05)], "gripper")
    """
    if len(points) < _MIN_CURVE_POINTS:
        raise ValueError(f"{what} needs at least {_MIN_CURVE_POINTS} points")
    if any(
        len(p) != _MIN_CURVE_POINTS or not all(math.isfinite(float(v)) for v in p) for p in points
    ):
        raise ValueError(f"{what}: every point must be a finite (value, urdf value) pair")
    xs = [float(p[0]) for p in points]
    us = [float(p[1]) for p in points]
    rising = all(b > a for a, b in itertools.pairwise(us))
    falling = all(b < a for a, b in itertools.pairwise(us))
    if not all(b > a for a, b in itertools.pairwise(xs)) or not (rising or falling):
        raise ValueError(
            f"{what} must be sorted by strictly increasing value and strictly monotonic "
            f"in urdf value, got {[tuple(p) for p in points]}"
        )


def curve_value(points: Sequence[Sequence[float]], x: float) -> float:
    """Piecewise-linear ``points`` at ``x``, clamped to the end points (``numpy.interp``).

    ``points`` are ``(x, y)`` sorted by strictly increasing ``x`` (``check_urdf_curve``).

    Example:
        >>> curve_value([(0.0, 0.0), (0.316, 0.42), (0.785, 0.785)], 0.316)
        0.42
    """
    if math.isnan(x):
        return x  # an invalid reading stays invalid, as without a curve
    if x <= points[0][0]:
        return float(points[0][1])
    for (x0, y0), (x1, y1) in itertools.pairwise(points):
        if x <= x1:
            return float(y0 + (y1 - y0) * (x - x0) / (x1 - x0))
    return float(points[-1][1])


def curve_slope(points: Sequence[Sequence[float]], x: float) -> float:
    """``d curve_value / dx`` at ``x``: the segment's slope, ``0`` outside the end points.

    At a breakpoint, the slope of the segment ending there.

    Example:
        >>> curve_slope([(0.0, 0.0), (1.0, 0.05)], 0.5), curve_slope([(0.0, 0.0), (1.0, 0.05)], 2)
        (0.05, 0.0)
    """
    if math.isnan(x):
        return x
    if x < points[0][0] or x > points[-1][0]:
        return 0.0
    for (x0, y0), (x1, y1) in itertools.pairwise(points):
        if x <= x1:
            return float((y1 - y0) / (x1 - x0))
    return 0.0


GripperConvention: TypeAlias = Literal[
    "normalized_open_unit",
    "normalized_open_symmetric",
    "normalized_close_symmetric",
    "binary_close_one",
    "raw_joint_rad",
    "width_meters",
]
"""How a gripper command value is encoded — on both sides of the wire.

An rSkill declares the encoding it emits on its ``GRIPPER_*`` actuator
(``ControlModeSemantics.gripper_convention``); a robot declares the encoding
each gripper end effector consumes (``EndEffectorSpec.command_convention``).
``rSkill.check_gripper_conventions`` refuses to load a skill whose encoding
differs from the end effector it drives — silently mis-encoding the gripper
between scenes / robots is a top observed mis-actuation failure — and the
safety kernel bounds every ``GRIPPER_*`` chunk by that end effector's
``command_range``.

Conventions:

* ``normalized_open_unit`` — ``0.0 = fully closed``, ``1.0 = fully open``.
  Most lerobot / SmolVLA / pi0.5 LIBERO checkpoints.
* ``normalized_open_symmetric`` — ``-1.0 = fully closed``, ``+1.0 = fully open``.
  Some MetaWorld checkpoints.
* ``normalized_close_symmetric`` — ``-1.0 = fully open``, ``+1.0 = fully closed``.
  robosuite's gripper action (RoboCasa).
* ``binary_close_one`` — ``0.0 = open``, ``1.0 = close`` (single bit).
* ``raw_joint_rad`` — raw per-finger joint angle in radians (Fourier dexhands,
  some humanoid skills).
* ``width_meters`` — physical gripper width in metres (Franka FCI native).
"""

# The value range each normalized convention defines. Physical conventions
# (radians, metres) have no intrinsic range: the end effector must declare it.
GRIPPER_CONVENTION_RANGES: dict[str, tuple[float, float]] = {
    "normalized_open_unit": (0.0, 1.0),
    "normalized_open_symmetric": (-1.0, 1.0),
    "normalized_close_symmetric": (-1.0, 1.0),
    "binary_close_one": (0.0, 1.0),
}

# The command value at (closed, open) for each normalized convention. Read-only: the Isaac
# scene's gripper map and ``gripper_command_to_position`` both read it.
GRIPPER_CONVENTION_ENDS: Mapping[str, tuple[float, float]] = MappingProxyType(
    {
        "normalized_open_unit": (0.0, 1.0),
        "normalized_open_symmetric": (-1.0, 1.0),
        "normalized_close_symmetric": (1.0, -1.0),
        "binary_close_one": (1.0, 0.0),
    }
)


class EndEffectorSpec(_StrictKeys):
    """End-effector specification.

    Attributes:
        name: End-effector name.
        kind: Type of end-effector.
        hand: Laterality.
        n_dof: Number of controllable degrees of freedom.
        max_grip_force_n: Maximum grip force in Newtons, from the datasheet.
            Information only: no component limits a grip by it.
        max_payload_kg: Maximum payload in kg, from the datasheet. Information
            only: no component refuses a heavier object.
        workspace_radius_m: Reach radius in meters.
        tactile_sensors: List of tactile SensorSpec names attached to this EE.
        actuated: Whether the end-effector is driven by an actuator.
            False for passive tools (inert flanges,
            magnetic plates without electromagnet, kinematic-only
            mounts). When False, the safety kernel rejects any
            chunk addressed at this EE — the chunk routes to a
            no-op rather than risking unintended motion. Default
            True: every actuated gripper / dexterous hand / suction
            cup we ship is driven.
        command_convention: Encoding of the value a ``GRIPPER_*`` action
            addressed at this end effector carries when it reaches the HAL
            (see ``GripperConvention``). An rSkill whose gripper convention
            differs is refused at load time. Every actuated
            ``parallel_gripper`` in ``robots/`` declares it.
        command_range: Inclusive ``(min, max)`` the safety kernel bounds
            every ``GRIPPER_*`` value addressed at this end effector by, in
            ``command_convention``'s unit. Defaults to the convention's own
            range for the normalized conventions; REQUIRED for the physical
            ones (``raw_joint_rad``, ``width_meters``).
        parent_link: The link the end effector hangs from (its gripper joints'
            ``parent_link``). Lets a sim twin route a ``GRIPPER_POSITION`` addressed
            by this end effector's name to the gripper joint on that link. ``None``
            = undeclared.

    Example:
        >>> ee = EndEffectorSpec(
        ...     name="left_gripper",
        ...     kind="parallel_gripper",
        ...     command_convention="raw_joint_rad",
        ...     command_range=(0.0, 0.7854),
        ... )
        >>> ee.resolved_command_range()
        (0.0, 0.7854)
        >>> EndEffectorSpec(
        ...     name="g", kind="parallel_gripper", command_convention="normalized_open_unit"
        ... ).resolved_command_range()
        (0.0, 1.0)
    """

    name: str
    kind: Literal["parallel_gripper", "suction", "dexterous_hand", "tool", "none"]
    hand: Hand = Hand.NA
    n_dof: int = 1
    max_grip_force_n: float | None = None
    max_payload_kg: float | None = None
    workspace_radius_m: float | None = None
    tactile_sensors: list[str] = Field(default_factory=list)
    actuated: bool = True
    command_convention: GripperConvention | None = None
    command_range: tuple[float, float] | None = None
    parent_link: str | None = None

    @model_validator(mode="after")
    def _check_command_encoding(self) -> EndEffectorSpec:
        """A command range needs a convention, lies inside it, and is non-empty."""
        if self.command_range is not None:
            lo, hi = self.command_range
            if self.command_convention is None:
                raise ValueError(
                    f"EndEffectorSpec({self.name!r}): command_range needs command_convention."
                )
            if not (math.isfinite(lo) and math.isfinite(hi)) or lo >= hi:
                raise ValueError(
                    f"EndEffectorSpec({self.name!r}): command_range must be finite with "
                    f"min < max; got {self.command_range!r}."
                )
            natural = GRIPPER_CONVENTION_RANGES.get(self.command_convention)
            if natural is not None and (lo < natural[0] or hi > natural[1]):
                raise ValueError(
                    f"EndEffectorSpec({self.name!r}): command_range {self.command_range!r} "
                    f"exceeds {self.command_convention!r}'s own range {natural!r}."
                )
        elif (
            self.command_convention is not None
            and self.command_convention not in GRIPPER_CONVENTION_RANGES
        ):
            raise ValueError(
                f"EndEffectorSpec({self.name!r}): command_convention "
                f"{self.command_convention!r} is physical, so command_range is required."
            )
        return self

    def resolved_command_range(self) -> tuple[float, float] | None:
        """The kernel's bound for this end effector, or ``None`` if undeclared."""
        if self.command_range is not None:
            return self.command_range
        if self.command_convention is None:
            return None
        return GRIPPER_CONVENTION_RANGES[self.command_convention]


# ─── Capabilities ──────────────────────────────────────────────────────────────

LocomotionKind: TypeAlias = Literal["bipedal", "quadruped", "wheeled", "tracked", "none"]

# cuMotion (Isaac ROS) GPU floor for the MoveIt planner gate. cuRobo
# needs an Ampere-or-newer GPU, CUDA toolkit >= 13, and a nominal 8 GB card.
# Nominal-8 GB GPUs report ~7.99 GiB (the probe divides MiB by 1024), so the
# VRAM floor sits just below 8.0 GiB rather than at it — otherwise a real 8 GB
# card (e.g. RTX 4070 Laptop, 8188 MiB -> 7.996 GiB) would be wrongly excluded.
_CUMOTION_MIN_COMPUTE_CAPABILITY: tuple[int, int] = (8, 0)
_CUMOTION_MIN_CUDA_MAJOR: int = 13
_CUMOTION_MIN_VRAM_GIB: float = 7.5


def _cuda_major(version: str) -> int | None:
    """Return the leading integer of a CUDA toolkit version string, or ``None``.

    Accepts forms like ``"13"``, ``"13.2"``, ``"13.0.1"``; returns ``None`` for
    anything without a leading integer.
    """
    head = version.strip().split(".", 1)[0]
    try:
        return int(head)
    except ValueError:
        return None


class ComputeSpec(_StrictKeys):
    """Compute profile for one deployment tier — runtime inference and GPU capabilities.

    Used for all three deployment tiers:

    * **Edge** — on-robot SoC (Jetson AGX Orin, NVIDIA Thor).
    * **Local** — laptop / workstation tethered to the robot or running the simulation.
    * **Cloud** — remote GPU node reachable via SSH or HTTP.

    Attached to ``RobotDescription`` as ``compute_edge``, ``compute_local``,
    and ``compute_cloud``.  Consumed by ``rSkill.check_runtime`` and
    ``rSkill.check_quantization_dtype`` to match ``RSkillManifest.runtime`` /
    ``quantization.dtype`` against what the hardware can actually execute.

    Attributes:
        compute_tops: Peak compute in INT8 TOPS (0 = unknown).
        system_memory_gb: Total system / unified RAM in GB (0 = unknown).
        num_gpus: Number of GPUs on this node (default 1; use > 1 for cloud
            multi-GPU pods — total VRAM budget = ``gpu_vram_gb * num_gpus``).
        gpu_vram_gb: VRAM of a single GPU in GB (0 when no discrete GPU).
        cuda_compute_capability: Highest CUDA compute capability (major, minor),
            e.g. ``(8, 9)`` for Ada Lovelace, ``(10, 0)`` for Blackwell.
            ``None`` on non-CUDA hosts.
        cuda_toolkit_version: ``nvcc`` version string, e.g. ``"12.4"``.
            ``None`` when CUDA is absent or the version cannot be determined.
        tensorrt_version: TensorRT runtime version string when importable.
        gpu_supported_runtimes: Inference runtimes the hardware can execute,
            used by ``rSkill.check_capabilities`` to match
            ``RSkillManifest.runtime``.  Empty list = "unknown — skip check".
        gpu_supported_dtypes: Quantization dtypes the accelerator supports
            (derived from CUDA compute capability or platform).  Empty =
            "unknown — skip check".
        nvmm_available: Whether ``libnvbufsurface.so`` is present on this node
            (Tegra L4T multimedia stack).  ``True`` enables the NVMM zero-copy
            sensor-ingest path; probed on all tiers and returns ``False``
            gracefully when the library is absent.
        endpoint: Remote access address for cloud / SSH nodes.
            Format: ``ssh://user@host[:port]`` or ``https://host:port``.
            ``None`` for edge and local nodes.
        network_latency_ms: Measured round-trip latency to this node in ms.
            Populated by the SSH probe; ``None`` for local/edge (no network hop).
            Used by the reasoner dispatcher to decide whether cloud dispatch
            fits within a skill's latency budget.

    Example:
        >>> spec = ComputeSpec(
        ...     gpu_vram_gb=24.0,
        ...     cuda_compute_capability=(8, 9),
        ...     cuda_toolkit_version="13.2",
        ... )
        >>> spec.supports_cumotion()
        True
    """

    compute_tops: float = 0.0
    system_memory_gb: float = 0.0
    num_gpus: int = 1
    gpu_vram_gb: float = 0.0
    cuda_compute_capability: tuple[int, int] | None = None
    cuda_toolkit_version: str | None = None
    tensorrt_version: str | None = None
    gpu_supported_runtimes: list[RSkillRuntime] = Field(default_factory=list)
    gpu_supported_dtypes: list[QuantizationDtype] = Field(default_factory=list)
    nvmm_available: bool = False
    endpoint: str | None = None
    network_latency_ms: float | None = None

    def supports_cumotion(self) -> bool:
        """Whether this compute spec meets the cuMotion (Isaac ROS) GPU floor.

        cuMotion's CUDA motion planner requires an Ampere-or-newer GPU (compute
        capability >= 8.0), CUDA toolkit >= 13.0, and a nominal 8 GB card. The
        MoveIt planner gate uses this to choose the cuMotion planning pipeline;
        when ``False`` it falls back to OMPL.

        Returns:
            ``True`` only when compute capability, CUDA toolkit version, and
            VRAM all clear the cuMotion floor. ``False`` on any non-CUDA host or
            when the CUDA toolkit version is unknown (the floor cannot be
            confirmed, so the gate stays closed).
        """
        if self.cuda_compute_capability is None:
            return False
        if self.cuda_compute_capability < _CUMOTION_MIN_COMPUTE_CAPABILITY:
            return False
        if self.cuda_toolkit_version is None:
            return False
        cuda_major = _cuda_major(self.cuda_toolkit_version)
        if cuda_major is None or cuda_major < _CUMOTION_MIN_CUDA_MAJOR:
            return False
        return self.gpu_vram_gb >= _CUMOTION_MIN_VRAM_GIB


class RobotCapabilities(_StrictKeys):
    """Physical capability flags for a robot body.

    Describes what the *robot* can do (sensors, actuation, embodiment tags).
    Runtime compute / GPU properties live on ``ComputeSpec`` and are
    attached to the ``RobotDescription`` via its ``compute`` field.

    Attributes:
        locomotion: Locomotion types available.
        can_lift_kg: Maximum payload in kg.
        has_dexterous_hands: Whether dexterous hands are present.
        has_tactile: Whether tactile sensing is available.
        has_force_control: Whether force/impedance control is supported.
        has_vision: Whether camera(s) are present.
        has_lidar: Whether LiDAR is present. Gates the 2D-lidar
            ``slam_toolbox`` backend.
        has_vision_slam: Whether the robot should run camera-based visual
            SLAM (cuVSLAM + nvblox) for localization/mapping, for robots
            that lack a lidar. Gates the visual SLAM backend.
            Independent of ``has_lidar``; when both are set the lidar
            backend wins (it does not require an AI depth model).
        has_audio: Whether audio I/O is present.
        bimanual: Whether the robot has two arms.
        supported_control_modes: List of supported ControlMode values.
        supported_vla_embodiments: VLA embodiment IDs this robot can run.
        embodiment_tags: Short tags mapping to VLA heads / dataset splits.
    """

    locomotion: list[LocomotionKind] = Field(
        default_factory=lambda: ["none"]  # type: ignore[arg-type]  # reason: ["none"] satisfies LocomotionKind at runtime; cast would be noisier
    )
    can_lift_kg: float = 0.0
    has_dexterous_hands: bool = False
    has_tactile: bool = False
    has_force_control: bool = False
    has_vision: bool = True
    has_lidar: bool = False
    has_vision_slam: bool = False
    has_audio: bool = False
    bimanual: bool = False
    supported_control_modes: list[ControlMode] = Field(default_factory=list)
    supported_vla_embodiments: list[str] = Field(default_factory=list)
    embodiment_tags: list[str] = Field(default_factory=list)


# ─── Safety ────────────────────────────────────────────────────────────────────


#: Removed ``SafetyEnvelope`` fields and their old defaults. No component ever read one.
RETIRED_SAFETY_FIELDS: Mapping[str, object] = {
    "no_go_zones": [],
    "human_in_loop_required": [],
    "e_stop_topic": "/safety/e_stop",
    "e_stop_qos": "reliable",
    "cycle_time_violation_threshold_ms": 5.0,
}


class SafetyEnvelope(_StrictKeys):
    """Safety constraints handed to the C++ safety kernel.

    Three fields are **declared, not yet enforced by the kernel**: ``max_force_n``
    (the enforced contact bound is per joint, ``max_external_joint_torque_nm``, issue
    #373), ``max_ee_accel_m_s2`` and ``deadman_required`` are passed to the kernel as ROS
    parameters but no check consults them. Each attribute below says so.

    ``no_go_zones``, ``human_in_loop_required``, ``e_stop_topic``, ``e_stop_qos`` and
    ``cycle_time_violation_threshold_ms`` were removed: nothing read them. A file that still
    sets one is refused, unless it holds the old default. Any other unknown key is refused
    too: a misspelled limit would otherwise leave the default in force.

    Attributes:
        workspace_box_min_xyz: Lower corner of allowed workspace (m). The
            kernel checks it only against CARTESIAN_POSE chunk positions.
        workspace_box_max_xyz: Upper corner of allowed workspace (m). Same
            scope as ``workspace_box_min_xyz``.
        max_ee_speed_m_s: Maximum end-effector linear speed in m/s.
            Also the C++ safety kernel's CARTESIAN_TWIST linear bound.
        max_ee_accel_m_s2: Maximum end-effector acceleration in m/s².
            **Declared, not yet enforced by the kernel**: passed as a ROS
            parameter, but no check compares an acceleration against it.
        max_joint_speed_factor: Fraction of joint velocity_limit allowed in a
            JOINT_VELOCITY row. Not applied to position rows, which have no speed bound.
        max_force_n: Declared maximum contact force in Newtons. **Not
            enforced**: it is validated here and passed to the C++ safety
            kernel as a parameter, but no check compares a force against it.
            The enforced contact bound is per joint,
            ``max_external_joint_torque_nm`` (issue #373).
        max_torque_nm: Maximum joint torque in Nm. The kernel caps
            JOINT_TORQUE chunks at ``min(joint.torque_limit, this)``.
        deadman_required: Whether a deadman switch is required.
            **Declared, not yet enforced by the kernel**: passed as a ROS
            parameter but never consulted. The deploy launch starts the
            deadman watchdog unconditionally, whatever this says.
        contact_force_threshold_n: Robot ceiling on the additive place-force
            refusal: the kernel uses the smaller of this and the live place
            declaration's positive threshold. Requires a fresh calibrated
            payload-to-target witness; not a general contact monitor or a
            permission to make contact.
        max_cartesian_step_m: Per-control-mode bound the C++ safety
            kernel enforces — per-step magnitude bound on
            CARTESIAN_DELTA's xyz triplet (Euclidean, after
            ``cartesian_delta_scale``). ``None`` means "no per-mode
            check declared, skip". It is a norm, so a controller with a
            per-axis output limit ``a`` needs at least ``a·√3`` here or
            in-distribution diagonal moves E-stop.
        max_cartesian_step_rad: Per-control-mode kernel bound —
            per-step magnitude bound on
            CARTESIAN_DELTA's axis-angle triplet (Euclidean). ``None``
            skips the check.
        max_ee_angular_speed_rad_s: Per-control-mode kernel bound —
            angular component bound
            for CARTESIAN_TWIST (the linear bound reuses
            ``max_ee_speed_m_s``). ``None`` skips the check.
        max_base_linear_speed_m_s: Per-control-mode kernel bound —
            BODY_TWIST linear bound
            (Euclidean over vx,vy,vz). ``None`` skips the check;
            mobile manipulators / wheeled bases declare it. Must be
            finite and > 0 (``inf`` would disable the kernel bound).
        max_base_angular_speed_rad_s: Per-control-mode kernel bound —
            BODY_TWIST angular
            bound (Euclidean over wx,wy,wz; for planar bases only
            wz is non-zero). ``None`` skips the check.
        self_collision_margin_m: Clearance margin (m) for the
            kernel's self/world/voxel geometric checks; a pair closer than
            this fires. Default ``0.0`` (collide on touch). A small
            **negative** value tolerates the grazing contact inherent to a
            compact arm's in-distribution operating envelope (e.g. the
            SO-101 pen VLA, whose links graze at true ≈ 0) while still
            catching a real jam (deeper penetration). Loosening this is a
            safety-WG decision and must be justified against the true
            (non-convex mesh) envelope clearance, not the conservative
            primitive distance.
        starting_pose_max_joint_speed_rad_s: Approach speed (rad/s) of every
            non-prismatic joint on the skill runner's ramp from the live pose to
            a skill's ``starting_pose``. Declared per robot, never derived: a
            rated ``velocity_limit`` is a ceiling, not an approach speed (issue
            #303 — deriving it put the OpenArm at 2 rad/s). The runner caps each
            joint at ``min(this, joint.velocity_limit)``. ``None`` = undeclared;
            a real robot with a non-prismatic joint must declare it.
        starting_pose_tolerance_rad: Per-joint distance (rad) within which a
            non-prismatic joint counts as at its starting pose, both for the
            ramp and for verifying arrival before the policy starts. ``None`` =
            undeclared; a real robot with a non-prismatic joint must declare it.
        starting_pose_max_joint_speed_m_s: The same approach speed for
            **prismatic** joints, in m/s (a gripper's 0.041 m stroke is not
            comparable to a radian). Also capped by ``joint.velocity_limit``.
            A real robot with a prismatic joint must declare it.
        starting_pose_tolerance_m: The per-joint arrival tolerance for
            prismatic joints, in m. A real robot with a prismatic joint must
            declare it.
        joint_state_staleness_limit_s: Age (s) past which a joint-state
            reading is refused as stale — by the real HAL's ``read_state``
            (``ROSPerceptionStale``) and by the skill runner's blocking waits.
            The one place a rig declares it: ``build_hal`` threads it into the
            HAL and ``deploy_e2e.launch.py`` into the runner in real mode.
            Must come from a measurement on the deploy host
            (``tools/joint_state_staleness_probe.py``). ``None`` = undeclared;
            a real robot must declare it.
        max_external_joint_torque_nm: Per-joint ceiling (N·m, ``JointSpec.name``
            → value) on the external torque the kernel's momentum observer
            estimates (issue #373 collision tier): over it, the kernel latches
            an E-stop with ``KIND_FORCE``. A joint not listed is not monitored;
            empty (the default) turns the tier off. Requires
            ``RobotDescription.force_observer``. A deploy scene or rSkill may
            add joints or lower values, never raise or drop one. Per joint, not
            a hand force: near a singularity ``pinv(Jᵀ)`` turns the OpenArm's
            no-contact residual into 45-100 N (#373 step-2), so a hand-force
            bound cannot be judged there.
    """

    workspace_box_min_xyz: tuple[_Finite, _Finite, _Finite] | None = None
    workspace_box_max_xyz: tuple[_Finite, _Finite, _Finite] | None = None
    max_ee_speed_m_s: _Limit = 0.5
    max_ee_accel_m_s2: _Limit = 1.0
    max_joint_speed_factor: _Limit = 0.7
    max_force_n: _Limit = 50.0
    max_torque_nm: _Limit = 10.0
    deadman_required: bool = True
    contact_force_threshold_n: _Limit = 30.0
    # Per-control-mode bounds the C++ safety kernel enforces. None =
    # "not declared": the kernel treats the bound as +inf for that robot.
    max_cartesian_step_m: _Limit | None = None
    max_cartesian_step_rad: _Limit | None = None
    max_ee_angular_speed_rad_s: _Limit | None = None
    # Finite and positive: `+inf` would read as "no bound" in the kernel (issue #405).
    max_base_linear_speed_m_s: float | None = Field(default=None, gt=0.0, allow_inf_nan=False)
    max_base_angular_speed_rad_s: float | None = Field(default=None, gt=0.0, allow_inf_nan=False)
    self_collision_margin_m: _Finite = 0.0  # negative tolerates grazing
    starting_pose_max_joint_speed_rad_s: float | None = Field(default=None, gt=0.0)
    starting_pose_tolerance_rad: float | None = Field(default=None, gt=0.0)
    starting_pose_max_joint_speed_m_s: float | None = Field(default=None, gt=0.0)
    starting_pose_tolerance_m: float | None = Field(default=None, gt=0.0)
    joint_state_staleness_limit_s: float | None = Field(default=None, gt=0.0)
    max_external_joint_torque_nm: dict[
        str, Annotated[float, Field(gt=0.0, allow_inf_nan=False)]
    ] = Field(default_factory=dict)

    @model_validator(mode="before")
    @classmethod
    def _refuse_retired_fields(cls, data: object, info: ValidationInfo) -> object:
        """Refuse a file that asks for a protection that does not exist."""
        path = _source_file(info)
        where = f"{path}: " if path else ""
        return _refuse_retired_keys(
            data,
            RETIRED_SAFETY_FIELDS,
            f"{where}removed from the safety settings. It never did anything, so it protects "
            "nothing: guard the cell by other means (the e-stop topic is always "
            f"/openral/estop). Run `openral robot convert {path or '<file>'}` to update the "
            "file, or delete the key.",
        )


# ─── VLA observation / action specs ────────────────────────────────────────────


class StateRepresentation(str, Enum):
    """State vector representation format."""

    JOINT_POSITIONS = "joint_positions"
    EEF_POS_AXISANGLE = "eef_pos_axisangle"
    EEF_POS_EULER = "eef_pos_euler"
    EEF_POS_QUAT = "eef_pos_quat"
    EEF_POS_AXISANGLE_GRIPPER = "eef_pos_axisangle_gripper"


class ActionRepresentation(str, Enum):
    """Action vector representation format."""

    JOINT_POSITIONS = "joint_positions"
    JOINT_VELOCITIES = "joint_velocities"
    DELTA_EE_6D_PLUS_GRIPPER = "delta_ee_6d_plus_gripper"
    DELTA_EE_6D = "delta_ee_6d"
    # 3-D end-effector translation delta (dx, dy, dz) + 1 gripper scalar = 4-D.
    # The MetaWorld mocap controller and similar planar-reach envs drive only EE
    # translation, not orientation. Distinct from the 6-D
    # variants so the derived cartesian segment is 3 wide, not 6.
    DELTA_EE_3D_PLUS_GRIPPER = "delta_ee_3d_plus_gripper"
    CARTESIAN_POSE = "cartesian_pose"


class JointUnits(str, Enum):
    """Angular units a joint-position checkpoint was trained in.

    A joint-position VLA consumes state and emits actions in ONE angular
    convention (whatever its training dataset recorded). openral's
    ``JointState`` / ``Action`` contract is **radians**, so the
    skill_runner must convert deg<->rad at the policy boundary when the
    checkpoint is in degrees. Getting this wrong is not subtle: feeding a
    degrees-trained policy radians makes every observation ~57x too small
    (out-of-distribution -> garbage actions), and emitting its degree actions
    as radians makes the HAL command ~57x too large (the arm slams its
    limits). Declaring it on the manifest removes the fragile runtime guess.
    """

    DEGREES = "degrees"
    RADIANS = "radians"


class RSkillAction(str, Enum):
    """Closed vocabulary of high-level action verbs an rSkill can perform.

    Declared on ``RSkillManifest.actions`` so the reasoner's LLM tool
    palette can present each skill with a structured "what does it do"
    label, in addition to the free-form ``description`` and the slug.
    The LLM scores tools primarily on natural-language description, but
    a closed verb vocabulary lets the palette pre-filter and lets the
    schema be unit-testable. New entries are additive.

    Categories (descriptive only — not part of the wire format):

    - Manipulation primitives: ``PICK``, ``PLACE``, ``PICK_AND_PLACE``,
      ``TRANSFER``, ``GRASP``, ``RELEASE``.
    - Articulated / contact-rich: ``OPEN``, ``CLOSE``, ``PUSH``, ``PULL``,
      ``SLIDE``, ``INSERT``, ``POUR``, ``WIPE``, ``ROTATE``.
    - Motion: ``REACH``; ``LOOK`` (aim a camera at a point).
    - Mobile (for mobile-manipulator embodiments): ``NAVIGATE``.
    - Social / expressive: ``WAVE``, ``SHAKE``.
    - Generalist marker: ``GENERALIST`` for foundation / multi-task
      checkpoints (e.g. RoboCasa-365, DROID, MetaWorld-MT50). The palette
      surfaces a generalist skill for goals that don't match a specific
      verb.
    - Perception / reasoning (non-actuating S2 kinds): ``DETECT`` (detector),
      ``QUERY`` (scene VLM), ``MONITOR`` (reward monitor),
      ``PLAN`` (playbook decision procedure). These verbs are
      registry/discovery metadata only — their skills are reached via
      read-only reasoner tools or system-prompt injection, never an
      ``ExecuteRskill`` dispatch.
    """

    PICK = "pick"
    PLACE = "place"
    PICK_AND_PLACE = "pick_and_place"
    TRANSFER = "transfer"
    GRASP = "grasp"
    RELEASE = "release"
    OPEN = "open"
    CLOSE = "close"
    PUSH = "push"
    PULL = "pull"
    SLIDE = "slide"
    INSERT = "insert"
    POUR = "pour"
    WIPE = "wipe"
    ROTATE = "rotate"
    REACH = "reach"
    LOOK = "look"
    NAVIGATE = "navigate"
    WAVE = "wave"
    SHAKE = "shake"
    GENERALIST = "generalist"
    DETECT = "detect"
    QUERY = "query"
    MONITOR = "monitor"
    PLAN = "plan"


class ObservationSpec(_StrictKeys):
    """VLA observation configuration for this robot.

    Attributes:
        state_key: Observation dict key for the state vector.
        state_shape: Shape of the state tensor, e.g. ``(6,)`` for 6-D EEF.
        state_representation: How the state vector is encoded.
        image_flip_180: **Deprecated; has no effect on image processing.** The
            live knob is the per-checkpoint
            ``RSkillManifest.image_preprocessing.flip_180``. Kept so existing
            manifests still load; setting it emits a ``FutureWarning``.
    """

    state_key: str = "observation.state"
    state_shape: tuple[int, ...] = ()
    state_representation: StateRepresentation | None = None
    image_flip_180: bool = False

    @field_validator("image_flip_180")
    @classmethod
    def _warn_deprecated_image_flip_180(cls, v: bool) -> bool:
        """Warn when a manifest sets the dead ``image_flip_180`` field (§1.4).

        A stdlib ``FutureWarning`` (stderr), not a log line: ``openral_core``
        has no logging dependency, and an unconfigured structlog prints to stdout,
        which corrupts ``--json`` CLI output. ``FutureWarning`` because manifest
        authors are end users: Python hides ``DeprecationWarning`` outside
        ``__main__`` by default, so ``sim run`` would never show it.
        """
        if not v:  # `false` is the no-op default; model_dump() round-trips carry it
            return v
        import warnings  # noqa: PLC0415  # reason: only paid when the deprecated key is present

        warnings.warn(
            "RobotDescription.observation_spec.image_flip_180 is deprecated and ignored; "
            "set RSkillManifest.image_preprocessing.flip_180 instead",
            FutureWarning,
            stacklevel=2,
        )
        return v


class ActionSpec(_StrictKeys):
    """VLA action configuration for this robot.

    Attributes:
        dim: Dimensionality of the action vector. ``None`` = not declared: the
            dataset recorder then takes the width from the action itself. A
            robot whose policy contract is not committed declares only the
            control rate rather than a guessed width (issue #303).
        representation: How the action vector is encoded.
        control_freq_hz: Control frequency the actions are executed at — the
            runner's tick, the HAL node's proprio publish rate, the real
            ros2_control HAL's trajectory deadline, and the recorder's fps.
        chunk_size: Number of action steps per inference call (chunk size H).
    """

    dim: int | None = None
    representation: ActionRepresentation | None = None
    control_freq_hz: float | None = None
    chunk_size: int | None = None


# ─── Robot description (top-level) ─────────────────────────────────────────────


class GripperReadMode(str, Enum):
    """How ``openral_hal.MujocoArmHAL`` reports the gripper qpos.

    ``SUM_OVER_SCALE`` (default) — ``clip(sum(qpos[addrs]) / scale, 0, 1)``.
      Matches the Franka parallel gripper where two finger qpos are summed
      and divided by ``2 * max_finger_extent`` (=0.08 m for Panda).  Public
      surface is normalised ``[0, 1]``.
    ``AFFINE_LOW_HIGH`` — ``(qpos[addrs[0]] - ctrl_range[0]) / (ctrl_range[1] - ctrl_range[0])``.
      Used by the SO-100 menagerie ``Jaw`` joint, a 1-DoF revolute with a
      non-zero closed position (``-0.174`` rad).  Public surface is
      normalised ``[0, 1]``.
    ``PASSTHROUGH`` — ``qpos[addrs[0]]`` reported verbatim, in the same
      physical units as the MJCF (metres for Aloha prismatic fingers,
      radians for OpenArm revolute jaws).  The public surface is **not**
      ``[0, 1]`` — Skills must accept the raw range.
    """

    SUM_OVER_SCALE = "sum_over_scale"
    AFFINE_LOW_HIGH = "affine_low_high"
    PASSTHROUGH = "passthrough"


class GripperWriteMode(str, Enum):
    """How ``openral_hal.MujocoArmHAL`` maps an Action's gripper value to ``ctrl``.

    ``NORMALISED`` (default) — input is ``[0, 1]``, mapped affinely to
      ``ctrl_range``.  ``low`` ↔ closed (Action.gripper = 0), ``high`` ↔
      open (Action.gripper = 1).
    ``PASSTHROUGH`` — input is in the same physical units as ``ctrl_range``
      (metres / radians), written directly to ``ctrl``.  MuJoCo's actuator
      ``ctrlrange`` does the clipping.  Used by Aloha (positive-finger
      metres) and OpenArm (jaw radians).
    """

    NORMALISED = "normalised"
    PASSTHROUGH = "passthrough"


class SimGripperDescription(BaseModel):
    """Gripper wiring inside a MuJoCo MJCF.

    Exactly one of ``joint`` and ``end_effector`` is set. A ``joint`` gripper is a
    manifest joint: commanded inside ``JOINT_POSITION`` rows and published in the
    joint state. An ``end_effector`` gripper is not a manifest joint (the real HAL
    of the Galaxea A1 publishes six arm joints and takes the gripper only as a
    ``GRIPPER_POSITION`` action): the twin takes it as ``GRIPPER_POSITION``
    (``Action.gripper[0]``, ``NORMALISED``) and reports it in ``health`` as
    ``<end_effector>_position_normalized``, never in the joint state.

    Attributes:
        joint: Name of the gripper joint as it appears in
            ``RobotDescription.joints`` (the public, lerobot-style name —
            not the menagerie MJCF name). ``None`` for an end-effector gripper.
        end_effector: Name of a ``RobotDescription.end_effectors`` entry the
            gripper realises when it has no manifest joint; requires an explicit
            ``actuator_index``.
        ctrl_range: ``(low, high)`` raw control range for the gripper
            actuator.  In ``NORMALISED`` write mode, ``low`` ↔ closed
            (Action.gripper = 0), ``high`` ↔ open (Action.gripper = 1).  In
            ``PASSTHROUGH`` write mode this is informational — MuJoCo clips
            on its own.
        qpos_addrs: ``qpos`` indices used to compute the reported gripper
            position.  When the gripper has multiple finger joints (Franka),
            list every finger's qpos index.
        qpos_scale: Span used to normalise the summed/raw gripper qpos to
            ``[0, 1]``.  For Franka with two fingers each in ``[0, 0.04]`` m,
            ``qpos_scale = 0.08``.  Ignored by ``AFFINE_LOW_HIGH`` and
            ``PASSTHROUGH`` read modes but kept for symmetry with the
            base-class invariant.
        read_mode: How to report the qpos — see ``GripperReadMode``.
        write_mode: How to map an Action's gripper value to ``ctrl`` — see
            ``GripperWriteMode``.
        actuator_index: Explicit MJCF actuator index that receives the
            (mapped) gripper command.  When omitted, defaults to the
            position of ``joint`` in ``RobotDescription.joints``
            (i.e. the 1:1 mapping derived by ``SimDescription`` for arm
            joints).
        mirror_actuator_index: Optional second actuator that receives the
            **negation** of the (mapped) gripper command.  Models the
            Aloha parallel jaws where one motor drives ``+x`` and the
            other ``-x`` to keep the fingers symmetric.  ``None`` for
            single-actuator grippers.
    """

    model_config = ConfigDict(extra="forbid")

    joint: str | None = None
    end_effector: str | None = None
    ctrl_range: tuple[float, float]
    qpos_addrs: tuple[int, ...]
    qpos_scale: float
    read_mode: GripperReadMode = GripperReadMode.SUM_OVER_SCALE
    write_mode: GripperWriteMode = GripperWriteMode.NORMALISED
    actuator_index: int | None = None
    mirror_actuator_index: int | None = None

    @model_validator(mode="after")
    def _one_target(self) -> SimGripperDescription:
        """A gripper is a manifest joint or an end effector, never both or neither."""
        if (self.joint is None) == (self.end_effector is None):
            raise ValueError("sim.grippers[]: set exactly one of `joint` and `end_effector`.")
        if self.end_effector is not None and (
            self.actuator_index is None or self.write_mode is not GripperWriteMode.NORMALISED
        ):
            raise ValueError(
                f"sim.grippers[].end_effector={self.end_effector!r} needs an explicit "
                "actuator_index and write_mode: normalised (Action.gripper is [0, 1])."
            )
        return self


# The single description-asset ref grammar. The schema validator
# below only checks the ref *string* shape (cheap, no I/O); the resolver in
# ``openral_core.assets`` does the file resolution. Both must accept the same
# schemes, so keep these in lock-step with ``openral_core.assets``.
_ASSET_SCHEMES = (
    "rd:",
    "file:",
    "gym_aloha:",
    "openarm:",
    "unitree:",
    "makermods:",
    "galaxea:",
    "robotwin:",
    "robosuite:",
    "behavior:",
    "simpler:",
)
_ROS2_DYNAMIC = "ros2://robot_description"


def _validate_ref(v: str) -> str:
    """Reject any asset ref that is neither the dynamic marker nor a known scheme."""
    if v == _ROS2_DYNAMIC or v.startswith(_ASSET_SCHEMES):
        return v
    raise ValueError(
        f"asset ref {v!r} must start with one of {_ASSET_SCHEMES} or be {_ROS2_DYNAMIC!r}"
    )


class UrdfAsset(BaseModel):
    """A URDF asset reference plus its ``robot_state_publisher`` wiring.

    The ``ref`` is resolved by
    ``openral_core.assets.resolve_asset``; ``root_frame`` and
    ``base_to_root_xyz_rpy`` carry the static transform that bridges a URDF
    whose root link differs from the robot's ``base_frame`` (e.g. Franka's
    ``panda_link0`` mounted onto a ``base_link`` mobile platform).

    Attributes:
        ref: Asset reference (``rd:<module>``, ``file:<relpath>``, or
            ``ros2://robot_description`` for runtime topic-supplied URDFs).
        root_frame: The URDF's root link name when it differs from
            ``RobotDescription.base_frame``. ``None`` → the URDF root
            equals ``base_frame`` (no static transform needed).
        base_to_root_xyz_rpy: The 6-DoF transform ``[x, y, z, roll, pitch,
            yaw]`` (metres + radians) published via
            ``static_transform_publisher`` to bridge ``base_frame`` to
            ``root_frame``. ``None`` when ``root_frame`` is ``None``.

    Example:
        >>> UrdfAsset(ref="rd:panda_description", root_frame="panda_link0").root_frame
        'panda_link0'
    """

    model_config = ConfigDict(extra="forbid")

    ref: str
    root_frame: str | None = None
    base_to_root_xyz_rpy: tuple[float, float, float, float, float, float] | None = None

    @field_validator("ref")
    @classmethod
    def _validate_urdf_ref(cls, v: str) -> str:
        return _validate_ref(v)


class AssetRefs(BaseModel):
    """The unified description-asset block on ``RobotDescription``.

    Replaces the scattered ``urdf_path`` / ``mjcf_uri`` /
    ``srdf_path`` (+ the earlier URDF-root fields) with one block whose refs
    share the ``openral_core.assets.resolve_asset`` grammar.

    Attributes:
        urdf: URDF asset (with optional ``robot_state_publisher`` wiring),
            or ``None`` when the robot ships no URDF.
        mjcf: MJCF asset ref (MuJoCo wiring), or ``None``.
        srdf: SRDF asset ref whose ``disable_collisions`` block seeds
            ``RobotDescription.allowed_collision_pairs``, or ``None``.

    Example:
        >>> AssetRefs(urdf=UrdfAsset(ref="rd:panda_description")).urdf.ref
        'rd:panda_description'
    """

    model_config = ConfigDict(extra="forbid")

    urdf: UrdfAsset | None = None
    mjcf: str | None = None
    srdf: str | None = None

    @field_validator("mjcf", "srdf")
    @classmethod
    def _validate_optional_ref(cls, v: str | None) -> str | None:
        return None if v is None else _validate_ref(v)


class SimDescription(BaseModel):
    """MuJoCo wiring for a single-arm robot, consumed by ``MujocoArmHAL``.

    The MJCF itself is named by ``RobotDescription.assets.mjcf``;
    this block carries only the joint↔qpos/qvel/actuator
    plumbing. All fields are optional with defaults derived from
    ``RobotDescription.joints``.  The default mapping is "1:1 in joint
    order, offset by 7 (qpos) / 6 (qvel) if ``floating_base`` is True" —
    which is correct for every robot in the open core today bar minor
    gripper bookkeeping.

    Attributes:
        floating_base: If True, the robot's MJCF has a 6-DoF free joint
            before the actuated joints (humanoids).  In that case the
            default ``joint_qpos_addr[joints[i].name] = 7 + i`` and
            ``joint_qvel_addr[joints[i].name] = 6 + i``.
        joint_qpos_addr: Optional override of the joint→qpos-index map.
            When omitted, the default 1:1 mapping is used.
        joint_qvel_addr: Optional override of the joint→qvel-index map.
            When omitted, defaults to ``joint_qpos_addr`` (or its default).
        actuator_index: Optional override of the joint→actuator-index map.
            When omitted, defaults to the 1:1 mapping ``joints[i].name → i``.
        grippers: Optional list of ``SimGripperDescription`` entries.
            Each must reference a joint by name that is also present in
            ``RobotDescription.joints``.  Single-arm robots have one
            entry (or none); bimanual robots have two (left + right).
        settle_steps_default: Pinned number of ``mj_step`` calls executed
            per ``MujocoArmHAL.send_action``. ``None`` (default) derives it at
            connect so one action is one control period of
            ``action_spec.control_freq_hz`` (issue #358); a pinned count is
            honoured and logged as an override that leaves the twin wall-paced.
        keyframe_index: When set, ``MujocoArmHAL.connect`` calls
            ``mj_resetDataKeyframe(model, data, keyframe_index)`` before
            ``mj_forward``.  Required for MJCFs whose default
            ``MjData.qpos`` (zeros) sits outside the actuator
            ``ctrlrange`` — e.g. the gym-aloha parallel jaws, whose
            fingers have ``ctrlrange=[0.021, 0.057]`` and never recover
            from qpos = 0.
        seed_ctrl_from_qpos: When True, ``MujocoArmHAL.connect``
            seeds ``data.ctrl[actuator] = data.qpos[joint_qpos_addr]``
            for every controllable joint so position actuators hold the
            initial pose on the first ``mj_step``.  Required by the
            OpenArm v2 MJCF (its position actuators with per-class PD
            gains will drive ``qpos`` to ``ctrl == 0`` otherwise).

    Example:
        >>> SimDescription(floating_base=True).floating_base
        True
    """

    model_config = ConfigDict(extra="forbid")

    floating_base: bool = False
    joint_qpos_addr: dict[str, int] | None = None
    joint_qvel_addr: dict[str, int] | None = None
    actuator_index: dict[str, int] | None = None
    grippers: list[SimGripperDescription] = Field(default_factory=list)
    settle_steps_default: int | None = Field(default=None, ge=1)
    keyframe_index: int | None = None
    seed_ctrl_from_qpos: bool = False


class TopCameraDefaults(BaseModel):
    """Default placement for the scene-level "top" (a.k.a. "base") camera.

    Per-robot scene defaults consumed by sim backends that render an
    overview camera (today: the ``openarm_tabletop_pnp`` scene). The
    values describe a look-at camera pointed from ``pos`` toward
    ``target`` with vertical field-of-view ``fovy`` in degrees.

    Backend YAML overrides (``scene.backend_options.top_camera_*``) still
    win — this submodel is the *default* fed to the composer when no
    override is set, replacing the previous module-level constants in
    ``openral_sim.backends.openarm_robosuite._assets``.

    Attributes:
        pos: ``(x, y, z)`` world-frame camera position in metres.
        target: ``(x, y, z)`` world-frame look-at point in metres.
        fovy: Vertical field-of-view in degrees.

    Example:
        >>> TopCameraDefaults(pos=(0.2, 0.0, 0.95), target=(0.65, 0.0, 0.05), fovy=65.0).fovy
        65.0
    """

    model_config = ConfigDict(extra="forbid")

    pos: tuple[float, float, float]
    target: tuple[float, float, float]
    fovy: float = Field(gt=0.0, lt=180.0)


class SceneComposition(BaseModel):
    """Declarative MJCF scene composition for a manifest-driven HAL.

    Lets a robot whose sim HAL needs a *composed* MJCF (a bare arm spliced onto
    a tabletop + props) declare the composer in its manifest instead of a
    bespoke ``_create_hal`` lifecycle subclass (issue #191 Phase 3b). The
    manifest-driven node calls ``composer`` before constructing the HAL and
    threads the resulting MJCF path in as the HAL's ``mjcf_path``.

    The composer is a ``"module.path:function"`` import string. The function is
    called with ``**params`` and MUST return ``(xml: str, meshdir: Path)`` — the
    composed MJCF XML and the mesh directory it references (the node writes the
    XML next to ``meshdir`` so relative mesh paths resolve). Today's only
    composer is ``openral_sim.backends.openarm_robosuite._assets:compose_openarm_tabletop_mjcf``.
    The composer must live in an ``openral_*`` package (``check_code_ref``), checked
    here and again before the import.

    Attributes:
        composer: ``"module.path:function"`` returning ``(xml, meshdir)``.
        params: Keyword arguments for the composer (e.g. ``robot_lift_z``,
            ``white_background``).

    Example:
        >>> sc = SceneComposition(
        ...     composer="openral_sim.scenes:compose_tabletop",
        ...     params={"robot_lift_z": 0.36, "white_background": True},
        ... )
        >>> sc.params["robot_lift_z"]
        0.36
    """

    model_config = ConfigDict(extra="forbid")

    composer: str
    params: dict[str, object] = Field(default_factory=dict)

    @field_validator("composer")
    @classmethod
    def _composer_is_openral_code(cls, value: str) -> str:
        # ValueError, not ROSConfigError: pydantic wraps only ValueError into a
        # ValidationError, which every "skip an unloadable file" loop catches.
        try:
            return check_code_ref(value, setting="composition.composer")
        except ROSConfigError as exc:
            raise ValueError(str(exc)) from exc


class SceneDefaults(BaseModel):
    """Per-robot scene rendering defaults.

    These are values that scene composers may consult when the
    ``SimScene`` YAML does not override them. Today the
    only field is ``top_camera``, which the
    ``openarm_tabletop_pnp`` backend consumes; future scenes can extend
    this submodel as new defaults are pulled out of backend hardcodes.

    Attributes:
        top_camera: Default placement for the scene-overview camera.

    Example:
        >>> sd = SceneDefaults(
        ...     top_camera=TopCameraDefaults(
        ...         pos=(0.2, 0.0, 0.95),
        ...         target=(0.65, 0.0, 0.05),
        ...         fovy=65.0,
        ...     ),
        ... )
        >>> sd.top_camera.pos
        (0.2, 0.0, 0.95)
    """

    model_config = ConfigDict(extra="forbid")

    top_camera: TopCameraDefaults | None = None
    # issue #191 Phase 3b — declarative MJCF scene composition (openarm tabletop).
    # The manifest-driven node composes the MJCF before building the HAL.
    composition: SceneComposition | None = None


# ─── Collision geometry ─────────────────────────────────────────────


class SphereShape(BaseModel):
    """Sphere collision primitive — the simplest convex link/obstacle volume.

    Attributes:
        shape: Discriminator (always ``"sphere"``).
        radius_m: Sphere radius in metres.

    Example:
        >>> SphereShape(radius_m=0.05).shape
        'sphere'
    """

    model_config = ConfigDict(extra="forbid")

    shape: Literal["sphere"] = "sphere"
    radius_m: float = Field(gt=0.0)


class CapsuleShape(BaseModel):
    """Capsule collision primitive — a segment swept by a radius.

    The central segment runs along the local +Z axis from ``-length_m / 2``
    to ``+length_m / 2`` (the MJCF / URDF capsule convention); it is placed
    and oriented by the owning frame (``LinkCollisionGeometry.origin_xyz_rpy``
    for a link, ``AttachedCollisionPrimitive.pose_in_object`` for a payload).
    Capsules bound most robot links tightly, so the safety check stays
    conservative.

    Attributes:
        shape: Discriminator (always ``"capsule"``).
        radius_m: Capsule radius in metres.
        length_m: Length of the central segment in metres (the cylinder
            portion; the total span is ``length_m + 2 * radius_m``). ``0.0``
            degenerates to a sphere.

    Example:
        >>> CapsuleShape(radius_m=0.04, length_m=0.3).length_m
        0.3
    """

    model_config = ConfigDict(extra="forbid")

    shape: Literal["capsule"] = "capsule"
    radius_m: float = Field(gt=0.0)
    length_m: float = Field(ge=0.0)


class BoxShape(BaseModel):
    """Oriented box (OBB) collision primitive — a rectangular convex block.

    An axis-aligned box in the primitive's local frame (placed and oriented by
    the owning frame's ``origin_xyz_rpy`` / ``pose``), spanning
    ``[-half_extents_m[k], +half_extents_m[k]]`` along each local axis ``k``.

    A box fits a *blocky* link (a near-cubic housing, e.g. the SO-ARM100/101
    ``base``) far tighter than a capsule: a capsule's circular cross-section
    must bulge past the block's flat faces, so it over-reports clearance at
    poses where the flat faces are what actually face a neighbour. That bulge
    is what makes the manifest capsule model false-E-stop the SO-101 at its
    home pose (base↔lower_arm / base↔wrist reported penetrating while the true
    mesh clearance is +0.16 m / +0.24 m). See issue #84.

    Attributes:
        shape: Discriminator (always ``"box"``).
        half_extents_m: Half-sizes ``(hx, hy, hz)`` along the local x/y/z axes
            in metres (the full box is ``2*hx x 2*hy x 2*hz``).

    Example:
        >>> BoxShape(half_extents_m=(0.055, 0.048, 0.036)).shape
        'box'
    """

    model_config = ConfigDict(extra="forbid")

    shape: Literal["box"] = "box"
    half_extents_m: tuple[PositiveFloat, PositiveFloat, PositiveFloat]


CollisionShape: TypeAlias = Annotated[
    CapsuleShape | SphereShape | BoxShape, Field(discriminator="shape")
]
"""Discriminated union of convex collision primitives.

Discriminator field is ``shape``. Used by ``LinkCollisionGeometry``
(robot links) and ``AttachedCollisionPrimitive`` (carried payloads). Mesh primitives are
excluded — the allocation-free safety kernel checks only convex analytic
shapes; mesh-accurate collision is a planning-layer concern.

Notes:

- Validating a mapping requires the ``shape`` key; an untagged dict (e.g.
  ``{"radius_m": ...}``) is rejected with ``union_tag_not_found`` rather than
  structurally guessed. Every ``robots/`` manifest already writes the tag.
- Constructing a member directly is unaffected: ``BoxShape(...)`` still fills
  ``shape="box"`` from its default.
- Never dump a shape with ``exclude_defaults=True`` — it drops the tag and
  the result no longer re-validates.
"""


DOP_AXES: tuple[tuple[float, float, float], ...] = (
    (1.0, 0.0, 0.0),
    (0.0, 1.0, 0.0),
    (0.0, 0.0, 1.0),
    (0.5773502691896258, 0.5773502691896258, 0.5773502691896258),
    (0.5773502691896258, 0.5773502691896258, -0.5773502691896258),
    (0.5773502691896258, -0.5773502691896258, 0.5773502691896258),
    (0.5773502691896258, -0.5773502691896258, -0.5773502691896258),
    (0.7071067811865476, 0.7071067811865476, 0.0),
    (0.7071067811865476, -0.7071067811865476, 0.0),
    (0.7071067811865476, 0.0, 0.7071067811865476),
    (0.7071067811865476, 0.0, -0.7071067811865476),
    (0.0, 0.7071067811865476, 0.7071067811865476),
    (0.0, 0.7071067811865476, -0.7071067811865476),
)
"""The 26-DOP's 13 unit axis directions, in the owning box's own local frame.

Deliberate mirror of ``kDopAxis`` in
``cpp/openral_safety_kernel/include/openral_safety_kernel/collision.hpp``: the
manifest and the kernel must index the same slab with the same direction, or
the containment proof recorded in one does not transfer to the other. See
``docs/methods/14-duplication-watch.md``.

The first three entries **are** the box's own axes, which is load-bearing
rather than cosmetic: a 26-DOP lies inside its own first three slabs, so
checking those three against the box's half-extents proves containment for the
whole polytope without enumerating a single vertex.
"""

MAX_TIGHT_HULL_VERTICES = 320
"""Ceiling on a stage-2 hull's vertex count, mirroring ``kMaxTightHullVertices``.

A cost bound set by measurement, not a geometry choice: the kernel's stage-2
support function is an exhaustive scan (the only form whose result is provably
the true support, which is what keeps its distance bound sound), so its cost is
linear in the vertex count and the staged path stops paying for itself past
roughly this many vertices. See ``docs/reference/collision-hull-narrow-phase.md``.
"""

TIGHT_CONTAINMENT_EPSILON_M = 1e-9
"""Floating-point slack when checking a hull vertex against its own DOP slab.

Mirrors ``kTightContainmentEpsilonM``. The slab bound is the maximum of ``u·x``
over the same vertex set, so the relation is an equality on at least one vertex
per axis and the only open question is evaluation order. One nanometre buys
numerical agreement, not geometric room.
"""


class TightCollisionGeometry(BaseModel):
    """Tight convex geometry refining a link's ``BoxShape`` for the kernel's narrow phases.

    The safety kernel's arm-link-vs-world-voxel check runs a **staged** narrow
    phase when a link declares this: a 26-DOP separating-axis bound on every
    occupied cell, then GJK on the link's exact convex hull for the cells the
    DOP cannot clear. Self-collision does the same for a box pair the OBBs
    cannot separate, when *both* links declare a stage-2 hull — which retired
    the ``panda_link5``/``panda_link7`` allowed-collision exemption (issue
    #191). Both stages are strict subsets of the box they refine, so the
    broad-phase window (sized from ``half_extents_m`` alone) does not move.
    Expressed in the box's own local frame (``LinkCollisionGeometry.origin_xyz_rpy``).

    Containment is checked here, again by the kernel at ``on_configure``
    (``validate_tight_geometry``), and once more against the real source mesh
    by ``tests/unit/test_collision_tight_geometry.py`` — **definitional
    rather than fitted**: the slabs are tangent halfspaces ``u·x <= max over
    the mesh of u·x``, the hull is ``conv(vertices)`` of the mesh, no
    optimiser tolerance anywhere.

    Generated by ``tools/generate_tight_geometry.py``; not hand-authored.

    Attributes:
        dop_lo_m: Per-axis lower slab bound along ``DOP_AXES``, 13 entries.
        dop_hi_m: Per-axis upper slab bound, 13 entries.
        hull_vertices_m: Exact convex-hull vertices in the box frame, at most
            ``MAX_TIGHT_HULL_VERTICES`` of them. **Empty means stage 1
            only** — the DOP still tightens the check, but no exact test runs.
            That is the representation a link whose hull is over the ceiling
            gets, and it is a cost decision, not a safety one: the DOP is a
            containing solid either way.
        hull_overhang_m: How far the hull's surface reaches past the real
            source mesh it was built from, sampled by
            ``tools/generate_tight_geometry.py`` (issue #221). Containment
            (``mesh ⊆ hull``) is proved elsewhere; this is the *other*
            direction, and it is what an offline adjudicator needs to charge a
            hull-fidelity self-collision stop an admissible gap instead of
            leaving it unscorable. ``None`` when ``hull_vertices_m`` is empty,
            or when the hull has no source mesh on disk to measure against —
            never defaulted to ``0``, since that would silently claim a
            perfect fit.

    Example:
        >>> t = TightCollisionGeometry(
        ...     dop_lo_m=(-0.05,) * 13,
        ...     dop_hi_m=(0.05,) * 13,
        ... )
        >>> t.hull_vertices_m
        ()
    """

    model_config = ConfigDict(extra="forbid")

    dop_lo_m: tuple[float, ...]
    dop_hi_m: tuple[float, ...]
    hull_vertices_m: tuple[tuple[float, float, float], ...] = ()
    hull_overhang_m: float | None = None

    @model_validator(mode="after")
    def _check_slabs_and_containment(self) -> Self:
        n = len(DOP_AXES)
        if len(self.dop_lo_m) != n or len(self.dop_hi_m) != n:
            msg = f"dop_lo_m and dop_hi_m must each have {n} entries, one per DOP_AXES direction"
            raise ValueError(msg)
        for i, (lo, hi) in enumerate(zip(self.dop_lo_m, self.dop_hi_m, strict=True)):
            if not (math.isfinite(lo) and math.isfinite(hi)):
                msg = f"DOP slab {i} is not finite"
                raise ValueError(msg)
            if lo > hi:
                msg = f"DOP slab {i} is inverted: lo={lo} > hi={hi}"
                raise ValueError(msg)
        if self.hull_overhang_m is not None:
            if not self.hull_vertices_m:
                msg = (
                    "hull_overhang_m is set but hull_vertices_m is empty -- "
                    "there is no hull to overhang"
                )
                raise ValueError(msg)
            if not (math.isfinite(self.hull_overhang_m) and self.hull_overhang_m >= 0.0):
                msg = f"hull_overhang_m must be finite and non-negative, got {self.hull_overhang_m}"
                raise ValueError(msg)
        if len(self.hull_vertices_m) > MAX_TIGHT_HULL_VERTICES:
            msg = (
                f"hull_vertices_m has {len(self.hull_vertices_m)} vertices, over the "
                f"{MAX_TIGHT_HULL_VERTICES} the kernel's stage-2 cost budget allows; "
                "leave it empty to run stage 1 (the 26-DOP) only"
            )
            raise ValueError(msg)
        for v in self.hull_vertices_m:
            for i, axis in enumerate(DOP_AXES):
                s = axis[0] * v[0] + axis[1] * v[1] + axis[2] * v[2]
                if (
                    s > self.dop_hi_m[i] + TIGHT_CONTAINMENT_EPSILON_M
                    or s < self.dop_lo_m[i] - TIGHT_CONTAINMENT_EPSILON_M
                ):
                    msg = (
                        f"hull vertex {v} escapes DOP slab {i} "
                        f"([{self.dop_lo_m[i]}, {self.dop_hi_m[i]}], support {s}); "
                        "the hull must lie inside the DOP or the containment chain breaks"
                    )
                    raise ValueError(msg)
        return self


def check_tight_geometry_fits_box(
    shape: CollisionShape,
    tight: TightCollisionGeometry,
    owner: str,
) -> None:
    """Prove a stage-2 refinement stays inside the box it refines.

    The kernel's broad-phase window is sized from ``half_extents_m`` alone, so
    a tight representation that reached *outside* that box would make the
    kernel skip cells it should visit — a missed collision, not a lost
    conservatism. That is why this is checked at the manifest/producer
    boundary rather than deferred to the kernel, and why both owners of a
    ``TightCollisionGeometry`` (a robot link and a carried payload primitive)
    run the same check rather than two hand-copied ones.

    It is cheap because the DOP's first three axes are the box's own: a 26-DOP
    lies inside its own first three slabs, so those three bounds prove
    containment for the entire polytope.

    Args:
        shape: The primitive ``tight`` refines. Must be a ``BoxShape``.
        tight: The refinement.
        owner: How to name the offender in the error — ``"link 'panda_link1'"``
            or ``"attached primitive 3"``.

    Raises:
        ValueError: ``shape`` is not a box, or a slab reaches outside it. No
            slack is allowed; the shipped boxes carry a real 0.055-0.132 mm
            inward margin.

    Example:
        >>> check_tight_geometry_fits_box(
        ...     BoxShape(half_extents_m=(0.1, 0.1, 0.1)),
        ...     TightCollisionGeometry(dop_lo_m=(-0.05,) * 13, dop_hi_m=(0.05,) * 13),
        ...     "link 'demo'",
        ... )
    """
    if not isinstance(shape, BoxShape):
        msg = (
            f"{owner} declares tight_geometry on a {type(shape).__name__}; it refines a "
            "BoxShape only, because the box is the broad-phase bound the containment "
            "proof is stated against"
        )
        raise ValueError(msg)
    for k, half in enumerate(shape.half_extents_m):
        if tight.dop_lo_m[k] < -half or tight.dop_hi_m[k] > half:
            msg = (
                f"{owner} tight_geometry escapes its box on axis {k}: "
                f"slab [{tight.dop_lo_m[k]}, {tight.dop_hi_m[k]}] is not inside "
                f"[{-half}, {half}]; a tight representation that reaches outside the box "
                "would make the kernel's broad phase skip cells it must visit"
            )
            raise ValueError(msg)


class LinkCollisionGeometry(BaseModel):
    """One convex collision volume rigidly attached to a robot link.

    The lowered, kernel-facing form of a link's collision geometry. Authored
    by hand, or emitted by the offline lowering tool from a robot's MJCF or
    URDF + SRDF source; the kernel loads these into pre-sized buffers at
    ``on_configure`` and never parses the source geometry on the hot path.
    ``link_name`` is a ``JointSpec`` link (``joints`` stays normative for
    the kinematic chain — this adds geometry only).

    Attributes:
        link_name: The ``JointSpec.child_link`` (or
            ``JointSpec.parent_link``) this volume is attached to.
        shape: The convex primitive (capsule, sphere, or box).
        origin_xyz_rpy: Pose of the primitive in the link frame —
            ``(x, y, z, roll, pitch, yaw)`` in metres and radians.
        tight_geometry: Optional tighter convex geometry the safety kernel uses
            *in place of* ``shape`` in two narrow phases: arm-link vs world
            voxel, and — when both links of a pair declare it — self-collision
            box vs box. ``shape`` remains the broad-phase bound, the
            containment proof, and the geometry every other check uses. Only
            valid on a ``BoxShape``, and only when it fits inside it.

    Example:
        >>> g = LinkCollisionGeometry(
        ...     link_name="link_1",
        ...     shape=CapsuleShape(radius_m=0.04, length_m=0.3),
        ... )
        >>> g.origin_xyz_rpy
        (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    """

    model_config = ConfigDict(extra="forbid")

    link_name: str
    shape: CollisionShape
    origin_xyz_rpy: tuple[_Finite, _Finite, _Finite, _Finite, _Finite, _Finite] = (
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
    )
    tight_geometry: TightCollisionGeometry | None = None

    @model_validator(mode="after")
    def _tight_geometry_fits_inside_the_box(self) -> Self:
        """Prove the DOP is inside the box it refines, at the manifest boundary."""
        if self.tight_geometry is not None:
            check_tight_geometry_fits_box(
                self.shape, self.tight_geometry, f"link {self.link_name!r}"
            )
        return self


class CollisionGeometryImport(BaseModel):
    """Collision volumes taken from another robot's manifest, renamed onto this robot's links.

    A robot built from another robot (an OpenArm on a mobile platform) reuses that
    robot's lowered, Safety-WG-reviewed arm geometry instead of a copy that drifts
    when the source is re-lowered. ``RobotDescription.from_yaml`` resolves it: every
    ``collision_geometry`` entry of ``robots/<robot>/robot.yaml`` whose ``link_name``
    is a ``link_map`` key is appended with ``link_name`` renamed to the value. The
    link frames must be identical in both robots (same joint origins and axes), since
    the volumes are expressed in them.

    Example:
        >>> CollisionGeometryImport(robot="openarm", link_map={"openarm_left_link1": "l1"}).robot
        'openarm'
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    robot: str = Field(min_length=1, pattern=r"^[a-z0-9_]+$")
    """Source manifest id: ``robots/<robot>/robot.yaml`` beside this one."""
    link_map: dict[str, str] = Field(min_length=1)
    """Source ``link_name`` -> this robot's link; only these links are imported."""


def _resolve_collision_geometry_imports(data: dict[str, Any], path: Path) -> dict[str, Any]:
    """``data`` with every ``collision_geometry_imports`` entry appended, renamed.

    Idempotent: a target link whose authored geometry equals the import (a resolved
    manifest dumped and loaded again) keeps it as is.

    Raises:
        ValueError: An import names a link its source has no geometry for, a target
            link that ``data`` authors different geometry for, or a target link two
            imports both map onto.
    """
    authored: dict[str, list[dict[str, Any]]] = {}
    for g in data.get("collision_geometry") or []:
        authored.setdefault(g.get("link_name"), []).append(g)
    out = list(data.get("collision_geometry") or [])
    targets: set[str] = set()
    for raw in data.get("collision_geometry_imports") or []:
        imp = CollisionGeometryImport.model_validate(raw)
        try:
            source = RobotDescription.from_yaml(str(path.parent.parent / imp.robot / "robot.yaml"))
        except ValidationError as exc:  # pydantic would report its keys as this file's own
            raise _errors_under(exc, "collision_geometry_imports", imp.robot) from exc
        except UnicodeDecodeError as exc:  # it does not name its file
            raise ValueError(
                f"collision_geometry_imports.{imp.robot}: its robot.yaml is not UTF-8 text: {exc}"
            ) from exc
        for src_link, link in imp.link_map.items():
            if link in targets:
                raise ValueError(f"collision_geometry_imports map two links onto {link!r}")
            targets.add(link)
            entries = [
                g.model_copy(update={"link_name": link})
                for g in source.collision_geometry
                if g.link_name == src_link
            ]
            if not entries:
                raise ValueError(
                    f"collision_geometry_imports: robot {imp.robot!r} has no geometry for "
                    f"link {src_link!r}"
                )
            if link in authored:
                have = [type(entries[0]).model_validate(g) for g in authored[link]]
                if have != entries:
                    raise ValueError(
                        f"collision_geometry for {link!r} is both authored and imported from "
                        f"{imp.robot!r}; keep one source"
                    )
                continue
            out += [g.model_dump(mode="json") for g in entries]
    return {**data, "collision_geometry": out}


class FixedAttachment(BaseModel):
    """A rigid, zero-DoF parent→child link attachment in the kinematic tree.

    ``RobotDescription.joints`` enumerates only the robot's **movable**
    joints — consumed unfiltered as the action-vector width, the sim
    ``qpos`` map, the reasoner's rSkill state-contract filter and the
    runner's joint permutation, so a zero-DoF entry there would corrupt all
    four. But a real robot's collision tree also contains rigid mounts (a
    Franka hand bolted to the flange, a bimanual rig's two arm pedestals),
    and without them the tree is a *forest*.

    This list is that missing connectivity and nothing else: no limits, no
    sensors, no DoF, never a command channel, invisible to every ``joints``
    consumer. The safety envelope loader unions it with ``joints`` to build
    the collision tree and **refuses to load a robot whose collision links
    do not form one connected tree**
    (``openral_safety.envelope_loader.collision_params_from_description``).

    Every value must come from the robot's real URDF/MJCF at the zero
    configuration — the same source ``joints``' own ``origin_xyz`` /
    ``origin_rpy`` come from. Never hand-estimate a mount transform.

    Attributes:
        name: Attachment name, matching the source URDF ``<joint>`` name where
            one exists (a composed multi-hop mount is named for its endpoint).
        parent_link: The link this attachment hangs from. Must be reachable
            from the tree's single root.
        child_link: The rigidly attached link.
        origin_xyz: Translation (metres) of ``child_link``'s frame in
            ``parent_link``'s frame. When the source model inserts intermediate
            links between the two, this is the **composed** transform, exactly
            as ``openral_safety.urdf_lowering.lower_joint_fk`` computes it
            for movable joints.
        origin_rpy: Orientation ``(roll, pitch, yaw)`` in radians, same frame
            convention as ``origin_xyz``.
        sweep_xyz: A travel the child link makes from ``origin`` that nothing
            reports (``None`` = rigid): a translation in the child's own frame,
            reached along a straight line. The kernel still poses the link at
            ``origin``; the collision lowering fits its geometry over the whole
            travel, so the model covers every position (the Galaxea A1's fingers,
            vendor ``fixed`` joints that slide 30 mm with no joint state).

    Example:
        >>> a = FixedAttachment(
        ...     name="panda_hand_joint",
        ...     parent_link="panda_link7",
        ...     child_link="panda_hand",
        ...     origin_xyz=(0.0, 0.0, 0.107),
        ...     origin_rpy=(0.0, 0.0, -0.7853981633974483),
        ... )
        >>> a.child_link
        'panda_hand'
    """

    model_config = ConfigDict(extra="forbid")

    name: str
    parent_link: str
    child_link: str
    origin_xyz: tuple[_Finite, _Finite, _Finite] = (0.0, 0.0, 0.0)
    origin_rpy: tuple[_Finite, _Finite, _Finite] = (0.0, 0.0, 0.0)
    sweep_xyz: tuple[float, float, float] | None = None


class MimicJoint(BaseModel):
    """A link posed by another joint's value: ``q = multiplier * u[mimics] + offset``.

    ``u[mimics]`` is the leader's URDF value (``JointSpec.urdf_value``): its reported
    value through its ``urdf_curve`` when it has one (the DROID Robotiq jaw fraction
    ``f`` is the URDF ``finger_joint`` angle ``pi/4 (1 - f)``), else the value itself.

    The URDF ``<mimic>`` / MuJoCo joint-equality relation, for a link that
    moves but has **no command channel of its own** — the OpenArm's second
    (follower) finger, driven through the first by the gripper's linkage.
    ``RobotDescription.joints`` is consumed unfiltered as the action width,
    the sim ``qpos`` map and the runner's permutation, so a follower cannot be
    a ``JointSpec``; and a ``FixedAttachment`` cannot move. This is the third
    edge kind of the collision tree, and nothing else: no limits, no sensor,
    no DoF, invisible to every ``joints`` consumer. The safety kernel poses
    ``child_link`` rigidly at the mimicked value every check
    (``JointKind::kMimicRevolute`` / ``kMimicPrismatic``), so the follower
    finger is checked at the opening the gripper is commanded to, like every
    other link, instead of swept over its whole stroke
    (``docs/reference/finger-mimic-geometry.md``).

    Every geometric value comes from the robot's real URDF/MJCF (``openral
    collision lower`` re-injects ``origin_*`` / ``axis_xyz`` from the MJCF and
    refuses a ``multiplier`` / ``offset`` the MJCF equality disagrees with).
    Never hand-estimate one.

    Attributes:
        name: Joint name, matching the source URDF ``<joint>`` where one exists.
        parent_link: The link this joint hangs from.
        child_link: The link it poses. Defined by no other edge.
        mimics: The ``JointSpec`` (by ``name``) whose value drives this one.
        multiplier: ``q = multiplier * u[mimics] + offset``; finite, non-zero.
        offset: Same relation; finite, in the joint's own unit.
        joint_type: ``revolute`` (or ``continuous``) or ``prismatic``.
        axis_xyz: This joint's own axis in its frame (the source model's, not
            the leader's: the OpenArm follower's axis is the leader's negated
            in the URDF, the same with ``multiplier = -1``; the MJCF spells it
            as the same axis with ``multiplier = 1``).
        origin_xyz: Translation (metres) of the joint frame in ``parent_link``.
        origin_rpy: Orientation ``(roll, pitch, yaw)``, radians, same frame.
        sim_joint_name: The MJCF joint this is, when the twin spells it
            differently (the OpenArm's ``openarm_left_finger_joint2``).

    Example:
        >>> m = MimicJoint(
        ...     name="openarm_left_finger_joint2",
        ...     parent_link="openarm_left_link7",
        ...     child_link="openarm_left_finger_follower",
        ...     mimics="left_gripper",
        ...     multiplier=1.0,
        ...     axis_xyz=(1.0, 0.0, 0.0),
        ...     origin_xyz=(-0.00143, 0.018, -0.068),
        ... )
        >>> m.value_at(0.5)
        0.5
    """

    model_config = ConfigDict(extra="forbid")

    name: str
    parent_link: str
    child_link: str
    mimics: str
    multiplier: float = 1.0
    offset: float = 0.0
    joint_type: JointType = JointType.REVOLUTE
    axis_xyz: tuple[float, float, float] = (0.0, 0.0, 1.0)
    origin_xyz: tuple[_Finite, _Finite, _Finite] = (0.0, 0.0, 0.0)
    origin_rpy: tuple[_Finite, _Finite, _Finite] = (0.0, 0.0, 0.0)
    sim_joint_name: str | None = None

    @model_validator(mode="after")
    def _check_relation(self) -> Self:
        if self.child_link == self.parent_link:
            raise ValueError(f"mimic_joints[{self.name!r}] attaches {self.child_link!r} to itself")
        if not (math.isfinite(self.multiplier) and math.isfinite(self.offset)):
            raise ValueError(f"mimic_joints[{self.name!r}]: multiplier/offset must be finite")
        if self.multiplier == 0.0:
            raise ValueError(
                f"mimic_joints[{self.name!r}]: multiplier 0 makes the link fixed; declare a "
                "fixed_attachments row instead"
            )
        if self.joint_type == JointType.FIXED:
            raise ValueError(
                f"mimic_joints[{self.name!r}]: a mimic joint moves; a fixed one is a "
                "fixed_attachments row"
            )
        if self.joint_type not in (JointType.REVOLUTE, JointType.CONTINUOUS, JointType.PRISMATIC):
            raise ValueError(
                f"mimic_joints[{self.name!r}]: joint_type {self.joint_type.value!r} is not "
                "revolute, continuous or prismatic; the kernel has no mimic kind for it"
            )
        return self

    def value_at(self, leader_value: float) -> float:
        """This joint's value when the mimicked joint's URDF value is ``leader_value``."""
        return self.multiplier * leader_value + self.offset


_NonNegative = Annotated[float, Field(ge=0.0, allow_inf_nan=False)]


class LinkInertial(BaseModel):
    """Rigid-body inertial of one kinematic-tree link, in that link's frame.

    Feeds the safety kernel's external-torque observer (issue #373). The frame
    is the manifest's own link frame — the one ``joints`` /
    ``fixed_attachments`` / ``mimic_joints`` pose — so a source body whose
    frame differs is re-expressed by the lowering
    (``openral_safety.dynamics_lowering``), never copied raw. Bodies of the
    source model that no manifest link names (a welded camera mount) are
    folded into the link they hang from.

    Attributes:
        link: Manifest link name (a ``joints`` / ``fixed_attachments`` /
            ``mimic_joints`` endpoint).
        mass_kg: Mass (kg).
        com_xyz_m: Centre of mass in the link frame (m).
        inertia_kgm2: Inertia tensor about the COM in link-frame axes,
            ``(ixx, iyy, izz, ixy, ixz, iyz)`` (kg·m²).

    Example:
        >>> LinkInertial(
        ...     link="upper",
        ...     mass_kg=1.3,
        ...     com_xyz_m=(0.2, 0.0, 0.0),
        ...     inertia_kgm2=(0.01, 0.011, 0.01, 0.0, 0.0, 0.0),
        ... ).mass_kg
        1.3
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    link: str
    mass_kg: _NonNegative
    com_xyz_m: tuple[_Finite, _Finite, _Finite] = (0.0, 0.0, 0.0)
    inertia_kgm2: tuple[_NonNegative, _NonNegative, _NonNegative, _Finite, _Finite, _Finite] = (
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
    )


class JointFriction(BaseModel):
    """Rotor + friction model of one joint, for the external-torque observer.

    The observer subtracts ``offset_nm + coulomb_nm·tanh(q̇/v_c) + viscous·q̇``
    from the measured effort and adds ``armature`` to the joint-space inertia.
    Anything left over reads as external torque, so an unmodelled term here is
    a false contact (issue #373 step-2: stiction alone is ±0.6-0.8 N·m at the
    OpenArm's J4).

    Attributes:
        joint: ``JointSpec.name``.
        armature_kgm2: Reflected rotor inertia (kg·m², or kg for a prismatic joint).
        viscous_nm_s_per_rad: Viscous friction coefficient.
        coulomb_nm: Coulomb friction magnitude.
        offset_nm: Constant bias of the effort reading.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    joint: str
    armature_kgm2: _NonNegative = 0.0
    viscous_nm_s_per_rad: _NonNegative = 0.0
    coulomb_nm: _NonNegative = 0.0
    offset_nm: _Finite = 0.0


class ForceObserverSpec(BaseModel):
    """Dynamics model for the safety kernel's external joint-torque observer (#373).

    A generalized-momentum observer over the collision tree estimates the
    external torque on every joint from measured position, velocity and
    effort. The kernel stops the arm when a joint's estimate exceeds its
    ``SafetyEnvelope.max_external_joint_torque_nm`` ceiling (the collision
    tier). The model alone enforces nothing: a robot with this block and no
    ceiling runs the observer for disclosure only
    (``/openral/safety/external_torque``).

    Attributes:
        source: Provenance of the numbers (the lowering command and source
            model), for review.
        gravity_xyz_m_s2: Gravity in the kinematic root frame.
        gain_per_s: Observer bandwidth K (1/s): the estimate's time constant
            is 1/K.
        coulomb_velocity_rad_s: Velocity scale of the Coulomb ``tanh``.
        limit_margin_rad: A monitored joint this close to a position limit
            invalidates the estimate (a hard stop pushes back like a contact).
        links: One inertial per kinematic-tree link; a link not listed is
            massless.
        joints: Per-joint friction; a joint not listed has none.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    source: str
    gravity_xyz_m_s2: tuple[_Finite, _Finite, _Finite] = (0.0, 0.0, -9.81)
    gain_per_s: float = Field(default=50.0, gt=0.0, allow_inf_nan=False)
    coulomb_velocity_rad_s: float = Field(default=0.05, gt=0.0, allow_inf_nan=False)
    limit_margin_rad: _NonNegative = 0.02
    links: list[LinkInertial] = Field(min_length=1)
    joints: list[JointFriction] = Field(default_factory=list)

    @model_validator(mode="after")
    def _unique_names(self) -> Self:
        for label, names in (
            ("links", [x.link for x in self.links]),
            ("joints", [x.joint for x in self.joints]),
        ):
            dupes = _repeated(names)
            if dupes:
                raise ValueError(f"force_observer.{label} names {dupes} more than once")
        return self


class HalParameters(BaseModel):
    """Per-robot HAL construction defaults declared in the manifest.

    Carries the transport / constructor keyword arguments a robot's HAL needs
    — the SO-100's serial ``port`` + ``baud``, a ros2_control arm's
    ``robot_ip`` / ``fci_ip`` — so the manifest is the single source of those
    defaults instead of a per-robot lifecycle-node subclass. This is the
    schema seam that lets the unified, ``robot.yaml``-driven
    ``ManifestHALLifecycleNode`` serve a parameterised HAL without
    a bespoke ``_create_hal``.

    ``openral_hal.build_hal`` merges ``defaults`` **underneath** any
    explicit ``transport`` kwargs (so a ``deploy run`` override wins) and then
    drops every key the target HAL constructor does not accept — exactly the
    filtering it already applies to ``transport``. Empty by default, so robots
    that need no construction kwargs (the derived ``MujocoArmHAL`` arms) are
    unaffected.

    Attributes:
        defaults: HAL constructor / transport keyword defaults, e.g.
            ``{"port": "/dev/ttyACM0", "baud": 1_000_000}`` for the SO-100 or
            ``{"robot_ip": "192.168.1.10"}`` for a real UR arm.
        can_bus_bindings: Maps a key of ``defaults`` to the **role token**
            that identifies which physical CAN bus fills it, e.g.
            ``{"left_can_interface": "left", "right_can_interface": "right"}``.
            Declaring this opts the robot into having ``openral detect``
            overwrite those defaults with the interface names actually found
            on the host, instead of shipping one lab's names to every user.

            A CAN interface name is a property of the *host*, not of the
            robot: the same arm is ``openarm_left`` on a machine with a udev
            rule and ``can1`` on one without. The manifest therefore declares
            only which parameter each bus fills and how to recognise it; the
            value is discovered. Robots with no CAN bus leave this empty and
            are untouched.

            The token is matched case-insensitively as a substring of the
            interface name, so it works for any bus count — one entry for a
            single-bus arm, two for a bimanual station, N for an N-limb
            machine. Matching is never positional: alphabetical order is a
            coincidence, and binding the left arm's trajectory to the right
            arm's bus is exactly the failure this avoids. An entry that
            matches no interface, or more than one, is reported as a warning
            and leaves the manifest value untouched (CLAUDE.md §1.4).

    Example:
        >>> HalParameters(defaults={"port": "/dev/ttyACM0"}).defaults["port"]
        '/dev/ttyACM0'
        >>> HalParameters(can_bus_bindings={"left_can_interface": "left"}).can_bus_bindings
        {'left_can_interface': 'left'}
    """

    model_config = ConfigDict(extra="forbid")

    defaults: dict[str, object] = Field(default_factory=dict)
    can_bus_bindings: dict[str, str] = Field(default_factory=dict)


class HalEntrypoints(BaseModel):
    """Per-robot simulation and real-hardware HAL import strings.

    The two HALs a robot can expose, declared independently so the choice of
    HAL *type* lives in the manifest (never in environment config or runtime
    params). Each value is a ``"module:Attr"`` import string resolved by
    ``openral_hal.build_hal``, or ``None`` when the robot has no HAL of
    that kind (sim-only / real-only / scene-only).

    Attributes:
        sim: Import string for the simulation HAL. When ``None`` **and**
            ``RobotDescription.sim`` is populated, the resolver derives
            ``MujocoArmHAL.from_description`` — so every plain arm
            leaves this null. Set it explicitly only for a non-generic sim
            HAL (e.g. ``"openral_hal.panda_mobile:PandaMobileHAL"``, which has
            no ``sim:`` block to derive from).
        real: Import string for the real-hardware HAL (e.g.
            ``"openral_hal.ur_real:UR5eRealHAL"``). ``None`` for sim-only
            robots; the resolver raises ``ROSCapabilityMismatch`` if
            ``mode="real"`` is requested on a robot whose ``real`` is ``None``.
        parameters: Per-robot HAL construction defaults (serial ``port``,
            ``robot_ip``, …) merged into the constructor by
            ``openral_hal.build_hal``. Empty by default.
        real_bringup: Optional vendor ``ros2_control`` bringup that
            ``deploy run`` includes next to the real HAL, as
            ``"<ros_package>:<file>.launch.py"`` (resolved under that
            package's ``share/<pkg>/launch/``). ``None`` means no bringup is
            included; there is no convention-based fallback.

    Example:
        >>> HalEntrypoints(real="openral_hal.ur_real:UR5eRealHAL").sim is None
        True
        >>> HalEntrypoints(real_bringup="openral_hal_openarm:real_bringup.launch.py").real_bringup
        'openral_hal_openarm:real_bringup.launch.py'
    """

    model_config = ConfigDict(extra="forbid")

    sim: str | None = None
    real: str | None = None
    parameters: HalParameters = Field(default_factory=HalParameters)
    real_bringup: str | None = Field(
        default=None, pattern=r"^[A-Za-z0-9_]+:[A-Za-z0-9_.\-]+\.launch\.py$"
    )

    @field_validator("sim", "real")
    @classmethod
    def _entrypoint_is_openral_code(cls, value: str | None, info: ValidationInfo) -> str | None:
        if value is None:
            return None
        try:  # ValueError so pydantic raises a ValidationError (see SceneComposition)
            return check_code_ref(value, setting=f"hal.{info.field_name}")
        except ROSConfigError as exc:
            raise ValueError(str(exc)) from exc


#: Keys that robot files shipped with OpenRAL 0.1.0 to 0.4.0 held although nothing read them,
#: per block, with what to do about each. A copy of such a file must keep its robot starting,
#: so a ``"0.2"`` manifest loads without them, with a warning. ``"0.3"`` refuses them.
SHIPPED_IGNORED_KEYS: Mapping[str, Mapping[str, str]] = {
    "capabilities": {"has_humanoid_balance": "there is no such setting."},
    "end_effectors": {
        "grasp_force_n": "the datasheet field is `max_grip_force_n`; set it if you know it.",
        "origin_xyz": "the joint of this name holds the mount.",
        "origin_rpy": "the joint of this name holds the mount.",
        "axis_xyz": "the joint of this name holds the axis.",
    },
}


#: Values that robot files written or shipped by OpenRAL 0.1.0 to 0.4.0 held and that were
#: replaced since: block, then key, then old value to the new one, which means the same. A
#: ``"0.2"`` manifest loads with the new value and a warning. ``"0.3"`` refuses the old one.
SHIPPED_REPLACED_VALUES: Mapping[str, Mapping[str, Mapping[str, str]]] = {
    # The same MuJoCo Menagerie model; the `menagerie:` scheme never resolved a file.
    "assets": {"mjcf": {"menagerie:trossen_wx250s": "rd:widow_mj_description"}},
}


def _migrate_shipped_manifest(data: Mapping[str, Any], path: str) -> dict[str, Any]:
    """A ``"0.2"`` manifest as ``"0.3"``; warns per ignored key and per replaced value."""
    out = {**data, "schema_version": "0.3"}
    for block, keys in SHIPPED_REPLACED_VALUES.items():
        for key, values in keys.items():
            entry = out.get(block)
            old = entry.get(key) if isinstance(entry, Mapping) else None
            if isinstance(entry, Mapping) and isinstance(old, str) and old in values:
                warnings.warn(
                    f"{path or 'robot manifest'}: `{block}.{key}: {old}` is read as "
                    f"`{values[old]}`, which replaced it. schema_version 0.3 refuses the old "
                    f"value. Run `openral robot convert {path or '<file>'}`.",
                    FutureWarning,
                    stacklevel=2,
                )
                out[block] = {**entry, key: values[old]}
    for block, ignored in SHIPPED_IGNORED_KEYS.items():
        entries = out.get(block)
        several = isinstance(entries, list)
        items: list[Any] = entries if isinstance(entries, list) else [entries]
        kept = []
        for index, entry in enumerate(items):
            if not isinstance(entry, Mapping):
                kept.append(entry)
                continue
            where = f"{block}.{index}" if several else block
            for key in (key for key in ignored if key in entry):
                warnings.warn(
                    f"{path or 'robot manifest'}: `{where}.{key}` never did anything and is "
                    f"ignored; {ignored[key]} schema_version 0.3 refuses it. Run `openral robot "
                    f"convert {path or '<file>'}`.",
                    FutureWarning,
                    stacklevel=2,
                )
            kept.append({key: value for key, value in entry.items() if key not in ignored})
        if block in out:
            out[block] = kept if several else kept[0]
    return out


class RobotDescription(BaseModel):
    """Top-level robot manifest — one per robot, published to HuggingFace Hub.

    Attributes:
        name: Robot name, e.g. "so100_follower".
        embodiment_kind: Top-level kinematic class.
        assets: Unified URDF / MJCF / SRDF reference block
            (``openral_core.assets.resolve_asset`` grammar). Empty by default.
        base_frame: Base link tf2 frame name.
        odom_frame: Odometry tf2 frame name.
        map_frame: Map tf2 frame name.
        joints: List of joint specifications.
        end_effectors: List of end-effector specifications.
        sensors: List of individual sensor specs.
        sensor_bundles: List of multi-modal sensor bundles.
        capabilities: Capability flags for skill matching.
        safety: Safety envelope constraints.
        ros2_namespace: ROS 2 namespace prefix.
        middleware: ROS 2 middleware selection.
        onboard_compute: Onboard compute descriptors.
        sdk_kind: Whether the SDK is open or closed.
        hal: Simulation + real-hardware HAL import strings (``deploy sim`` uses ``hal.sim``,
            ``deploy run`` uses ``hal.real``).
        observation_spec: VLA observation configuration.
        action_spec: VLA action configuration.
        sim: Optional MuJoCo wiring for ``openral_hal.MujocoArmHAL``; lets the HAL build
            entirely from the manifest.
        scene_defaults: Optional per-robot scene rendering defaults (``TopCameraDefaults``).
        base_joints: Optional ordered ``[forward, side, yaw]`` ``JointSpec.name`` refs for a
            planar mobile base; ``None`` for fixed-base manipulators.
        arms_down_pose: Optional joint targets (``JointSpec.name`` -> rad or m) of a pose that keeps
            the arms clear of the robot's own sensors and footprint. A mobile base's runner
            moves the named joints there before every drive, and the reasoner may ask for it
            before a manipulation skill (``ExecuteRskill.start_from_home``). Base joints may
            not be named; gripper joints are never commanded by it. ``None``: no such pose.
        arms_home_pose: Optional joint targets of the pose a manipulation policy's home
            prompt ends in (the pose its training episodes start and end at). Same rules as
            ``arms_down_pose``. A ``SuccessCondition.arms_at_home`` goal succeeds once every
            hand is within the runner's ``arms_home_radius_m`` of where this pose puts it,
            and on a robot that declares it the runner plans to ``arms_down_pose`` only
            from there. ``None``: no trained home; the runner plans down from anywhere.
        collision_geometry: Per-link convex collision primitives (capsules / spheres) for the safety
            kernel. Empty by default.
        allowed_collision_pairs: Link-name pairs excluded from self-collision (from the SRDF
            ``disable_collisions`` block on real robots).
        force_observer: Optional dynamics model for the kernel's external joint-torque
            observer (issue #373); see ``ForceObserverSpec``.
        compute_edge: Compute spec for the on-robot accelerator; falls back to ``compute_local``
            when ``None``.
        compute_local: Compute spec for the attached workstation / laptop.
        compute_cloud: Optional remote compute endpoint (SSH or HTTPS).
        schema_version: On-disk schema version. ``"0.3"`` refuses an unknown key
            in every block. A ``"0.2"`` manifest without one means the same and loads as
            ``"0.3"``; ``SHIPPED_IGNORED_KEYS`` in it only warn. ``"0.1"`` is refused until
            ``openral robot convert`` updates it.

    Example:
        >>> desc = RobotDescription(
        ...     name="smoke_robot",
        ...     embodiment_kind=EmbodimentKind.MANIPULATOR,
        ...     joints=[
        ...         JointSpec(
        ...             name="j1",
        ...             joint_type=JointType.REVOLUTE,
        ...             parent_link="base_link",
        ...             child_link="link_1",
        ...         )
        ...     ],
        ...     capabilities=RobotCapabilities(
        ...         supported_control_modes=[ControlMode.JOINT_POSITION],
        ...         embodiment_tags=["smoke"],
        ...     ),
        ...     safety=SafetyEnvelope(),
        ... )
        >>> assert desc.name == "smoke_robot"
    """

    # An unknown key is refused, not dropped: a misspelled or unsupported field would
    # otherwise validate and silently do nothing.
    model_config = ConfigDict(extra="forbid")

    name: str
    embodiment_kind: EmbodimentKind
    assets: AssetRefs = Field(default_factory=AssetRefs)
    base_frame: str = "base_link"
    odom_frame: str = "odom"
    map_frame: str = "map"
    joints: list[JointSpec]
    end_effectors: list[EndEffectorSpec] = Field(default_factory=list)
    sensors: list[SensorSpec] = Field(default_factory=list)
    sensor_bundles: list[SensorBundle] = Field(default_factory=list)
    capabilities: RobotCapabilities
    safety: SafetyEnvelope
    ros2_namespace: str = ""
    middleware: Literal["fastdds", "cyclonedds", "zenoh"] = "cyclonedds"
    onboard_compute: dict[str, object] = Field(default_factory=dict)
    sdk_kind: Literal["open", "closed_with_api", "closed"] = "open"
    hal: HalEntrypoints = Field(default_factory=HalEntrypoints)
    observation_spec: ObservationSpec | None = None
    action_spec: ActionSpec | None = None
    sim: SimDescription | None = None
    scene_defaults: SceneDefaults | None = None
    base_joints: list[str] | None = None
    # robot_state_publisher wiring now lives on ``assets.urdf``
    # (``root_frame`` + ``base_to_root_xyz_rpy``) — see ``UrdfAsset``.
    # Nav2 — generic mobile-base properties so a per-robot
    # Nav2 param file need not be hand-vendored. ``footprint_radius``
    # feeds Nav2's ``robot_radius`` (collision envelope, metres) and
    # ``base_kinematics`` selects the MPPI ``motion_model`` ("omni" /
    # "holonomic" → holonomic + symmetric lateral bound;
    # "differential" / "ackermann" → the matching upstream model).
    # Both ``None`` on fixed-base arms (no Nav2).
    footprint_radius: float | None = Field(default=None, gt=0.0)
    base_kinematics: Literal["differential", "holonomic", "omni", "ackermann"] | None = None
    # Geometric safety. ``collision_geometry`` is the lowered,
    # kernel-facing set of per-link convex primitives; ``allowed_collision_pairs``
    # is the self-collision exclusion matrix (adjacent links touch by design).
    # Both are authored by hand or emitted by the offline lowering tool from
    # this robot's MJCF or URDF + SRDF. ``assets.srdf`` points at an SRDF whose
    # ``disable_collisions`` block is the canonical source for
    # ``allowed_collision_pairs`` on real robots. All empty / ``None`` keeps
    # existing manifests loadable; ``joints`` stays normative for the chain, so
    # URDF/SRDF contribute geometry + ACM only (no dual source of truth).
    collision_geometry: list[LinkCollisionGeometry] = Field(default_factory=list)
    # Geometry reused from another manifest (``CollisionGeometryImport``), resolved
    # into ``collision_geometry`` by ``from_yaml``; kept for provenance.
    collision_geometry_imports: list[CollisionGeometryImport] = Field(default_factory=list)
    allowed_collision_pairs: list[tuple[str, str]] = Field(default_factory=list)
    # Rigid (zero-DoF) links of the kinematic tree that ``joints`` cannot
    # carry — ``joints`` is consumed unfiltered as a DoF vector, so a fixed
    # entry there would corrupt the action width, the qpos map, the reasoner's
    # state-contract filter and the runner's permutation. Empty for a robot
    # whose movable joints already connect every collision link. See
    # ``FixedAttachment``.
    fixed_attachments: list[FixedAttachment] = Field(default_factory=list)
    # Links posed by another joint's value (URDF ``<mimic>``): the OpenArm's
    # follower finger. Moving, but no command channel, so not a ``JointSpec``.
    # See ``MimicJoint``.
    mimic_joints: list[MimicJoint] = Field(default_factory=list)
    # Issue #373: inertials + friction for the kernel's external-torque
    # observer, lowered from the robot's MJCF. See ``ForceObserverSpec``.
    force_observer: ForceObserverSpec | None = None
    # Dashboard overlay — optional base footprint as a list of
    # base-frame ``(x, y)`` vertices in metres (CCW by convention). Used to
    # draw the robot's true outline on the SLAM occupancy grid; ``None``
    # falls back to the ``footprint_radius`` circle. Independent of
    # ``footprint_radius`` (a robot may declare either, both, or neither).
    footprint_polygon: list[tuple[float, float]] | None = Field(default=None)
    # A pose that keeps the arms out of the sensors' view and inside the footprint: where the
    # runner parks them before a drive and, on the reasoner's request, before a manipulation
    # skill. Joint name -> target. See ``_validate_arm_poses``.
    arms_down_pose: dict[str, float] | None = None
    # Where a policy's home prompt leaves the arms (see the class docstring).
    arms_home_pose: dict[str, float] | None = None
    # Three compute tiers replacing the single ``compute`` slot.
    # Edge: on-robot SoC (Jetson). Local: workstation / tethered laptop.
    # Cloud: SSH or HTTPS remote endpoint (set manually or via detect).
    compute_edge: ComputeSpec | None = None
    compute_local: ComputeSpec | None = None
    compute_cloud: ComputeSpec | None = None
    # Current on-disk format. "0.2": staleness is the typed
    # safety.joint_state_staleness_limit_s (not hal.parameters.defaults) and a
    # real manifest declares every REAL_HARDWARE_SAFETY_FIELDS value. "0.3": an
    # unknown key is refused. See _migrate_schema_version; a manifest
    # without this field loads as current.
    schema_version: Literal["0.3"] = "0.3"

    #: `SafetyEnvelope` fields the safety kernel's envelope loader reads and
    #: that carry a schema default. A real robot must declare every one of them
    #: itself: a schema default is a number nobody measured on that rig, and it
    #: would otherwise reach the kernel silently (issue #303 follow-up).
    #: Declared is not enforced: ``max_force_n`` (issue #373 enforces a per-joint
    #: ``max_external_joint_torque_nm`` instead),
    #: ``max_ee_accel_m_s2`` and ``deadman_required`` are required here as
    #: declarations, but no kernel check consults them (see `SafetyEnvelope`).
    REAL_HARDWARE_SAFETY_FIELDS: ClassVar[tuple[str, ...]] = (
        "max_ee_speed_m_s",
        "max_ee_accel_m_s2",
        "max_joint_speed_factor",
        "max_force_n",
        "max_torque_nm",
        "contact_force_threshold_n",
        "deadman_required",
        "self_collision_margin_m",
    )

    #: The subset of `REAL_HARDWARE_SAFETY_FIELDS` the kernel loads but no
    #: check consults yet. Still required, so the declaration is in place
    #: when enforcement lands; the validator's error names them as such.
    UNENFORCED_REAL_HARDWARE_SAFETY_FIELDS: ClassVar[tuple[str, ...]] = (
        "max_ee_accel_m_s2",
        "max_force_n",
        "deadman_required",
    )

    @property
    def control_rate_hz(self) -> float | None:
        """The robot's declared control rate, ``action_spec.control_freq_hz``, or ``None``.

        The one place a robot's rate lives: the skill runner ticks at it, the
        HAL node publishes proprio at it, the real ros2_control HAL derives every
        trajectory deadline from it, and the recorder stamps it as fps.

        Example:
            >>> RobotDescription.from_yaml("robots/openarm/robot.yaml").control_rate_hz
            30.0
        """
        spec = self.action_spec
        if spec is None or spec.control_freq_hz is None or spec.control_freq_hz <= 0.0:
            return None
        return float(spec.control_freq_hz)

    @model_validator(mode="before")
    @classmethod
    def _migrate_schema_version(cls, data: object, info: ValidationInfo) -> object:
        """Read a ``"0.2"`` manifest as ``"0.3"``; refuse every other version.

        Also refuses the retired ``home_pose`` key: it was renamed ``arms_down_pose``, and
        dropped silently the runner would skip lowering the arms before a drive.

        Raises:
            ROSConfigError: ``schema_version`` is neither, or ``home_pose`` is set.
        """
        if not isinstance(data, Mapping):
            return data
        if "home_pose" in data:
            raise ROSConfigError(
                f"robot manifest {data.get('name')!r}: `home_pose` was renamed "
                "`arms_down_pose` (where the runner parks the arms before a drive); "
                "`arms_home_pose` is where a policy's home prompt leaves them. Rename the key."
            )
        version = str(data.get("schema_version", "0.3"))
        if version == "0.2":
            return _migrate_shipped_manifest(data, _source_file(info))
        if version != "0.3":
            path = _source_file(info) or "<file>"
            raise ROSConfigError(
                f"robot manifest {data.get('name')!r} ({path}): schema_version {version!r} is "
                f"not supported; '0.3' and '0.2' load. Run `openral robot convert {path}` to "
                "update a '0.1' file. It cannot supply the safety values a real robot must "
                "have measured (robots/README.md); it lists the ones still missing."
            )
        return data

    @model_validator(mode="after")
    def _validate_real_hardware_contract(self) -> RobotDescription:
        """A manifest with a real HAL must declare every value the real path consumes.

        Only robots with ``hal.real`` set are held to this; a sim-only manifest
        keeps the schema defaults. Every gap is reported at once, so one load
        names everything the rig still has to declare:

        * ``action_spec.control_freq_hz`` > 0 — the runner tick and every
          trajectory deadline (issue #303).
        * every field in ``REAL_HARDWARE_SAFETY_FIELDS`` set explicitly in
          ``safety`` (an explicit value equal to the default is fine; what is
          refused is silently inheriting it). ``max_force_n`` is required as a
          declaration but is not yet enforced by the kernel (issue #373); the
          same holds for ``max_ee_accel_m_s2`` and ``deadman_required``.
        * the starting-pose approach speed and tolerance for every joint type
          the robot has: ``safety.starting_pose_max_joint_speed_rad_s`` /
          ``safety.starting_pose_tolerance_rad`` when it has a non-prismatic
          joint, ``safety.starting_pose_max_joint_speed_m_s`` /
          ``safety.starting_pose_tolerance_m`` when it has a prismatic one —
          the runner's approach has no default speed, and a radian tolerance
          on a 4 cm gripper stroke is always "arrived".
        * ``safety.joint_state_staleness_limit_s`` — the HAL's and the runner's
          joint-state freshness window.

        On any manifest, ``safety.joint_state_staleness_limit_s`` and a
        ``hal.parameters.defaults.staleness_limit_s`` are refused together:
        one number, one place.
        """
        if (
            self.safety.joint_state_staleness_limit_s is not None
            and "staleness_limit_s" in self.hal.parameters.defaults
        ):
            raise ValueError(
                f"robot {self.name!r} declares both safety.joint_state_staleness_limit_s and "
                "hal.parameters.defaults.staleness_limit_s; keep only the typed safety field "
                "(build_hal passes it to the HAL)."
            )
        if not self.hal.real:
            return self
        missing: list[str] = []
        if self.control_rate_hz is None:
            missing.append("action_spec.control_freq_hz (> 0 Hz)")
        declared = self.safety.model_fields_set
        missing.extend(
            f"safety.{name}" for name in self.REAL_HARDWARE_SAFETY_FIELDS if name not in declared
        )
        required = ["joint_state_staleness_limit_s"]
        if any(j.joint_type is not JointType.PRISMATIC for j in self.joints):
            required += ["starting_pose_max_joint_speed_rad_s", "starting_pose_tolerance_rad"]
        if any(j.joint_type is JointType.PRISMATIC for j in self.joints):
            required += ["starting_pose_max_joint_speed_m_s", "starting_pose_tolerance_m"]
        missing.extend(
            f"safety.{name} (> 0)" for name in required if getattr(self.safety, name) is None
        )
        if missing:
            unenforced = [
                f"safety.{name}"
                for name in self.UNENFORCED_REAL_HARDWARE_SAFETY_FIELDS
                if f"safety.{name}" in missing
            ]
            note = (
                f". Of these, {', '.join(unenforced)} must be declared but are not yet "
                "enforced by the safety kernel (max_force_n: issue #373)"
                if unenforced
                else ""
            )
            raise ValueError(
                f"robot {self.name!r} declares a real HAL ({self.hal.real}) but not every "
                "value the real path consumes. A schema default is a number nobody "
                "measured on this rig, so each must be declared in the manifest: "
                + ", ".join(missing)
                + note
            )
        return self

    @model_validator(mode="after")
    def _validate_arm_poses(self) -> RobotDescription:
        """Each pose names movable non-base joints, one not a gripper, each in its range."""
        by_name = {j.name: j for j in self.joints}
        base = set(self.base_joints or ())
        for field in ("arms_down_pose", "arms_home_pose"):
            pose = getattr(self, field)
            if pose is None:
                continue
            if not pose:
                raise ValueError(f"{field} must name at least one joint (omit it for none)")
            for name, value in pose.items():
                joint = by_name.get(name)
                if joint is None:
                    raise ValueError(f"{field} names {name!r}, which is not a joint")
                if name in base or joint.role == "base":
                    raise ValueError(f"{field} names base joint {name!r}: a pose never drives")
                if not math.isfinite(value):
                    raise ValueError(f"{field}[{name!r}] must be finite")
                limits = joint.position_limits
                if limits is not None and not limits[0] <= value <= limits[1]:
                    raise ValueError(
                        f"{field}[{name!r}]={value} is outside its position_limits {limits}"
                    )
            if all(by_name[n].role == "gripper" for n in pose):
                # A move to a pose never drives a gripper (it may hold an object).
                raise ValueError(f"{field} must name at least one non-gripper joint")
        return self

    @model_validator(mode="after")
    def _validate_footprint_polygon(self) -> RobotDescription:
        """A declared footprint polygon needs >= 3 vertices with finite coords."""
        min_polygon_vertices = 3
        poly = self.footprint_polygon
        if poly is None:
            return self
        if len(poly) < min_polygon_vertices:
            raise ValueError(
                f"footprint_polygon needs >= {min_polygon_vertices} vertices; got {len(poly)}"
            )
        if any(not math.isfinite(c) for pt in poly for c in pt):
            raise ValueError("footprint_polygon vertices must be finite (no NaN/inf)")
        return self

    @model_validator(mode="after")
    def _validate_fixed_attachments(self) -> RobotDescription:
        """Each link may be defined by exactly one edge — a joint, an attachment or a mimic.

        Two edges claiming the same ``child_link`` make the link's pose
        ambiguous, and the safety kernel would silently take whichever the
        loader visited last. Reject the ambiguity at load time instead. A
        ``mimic_joints`` row must also name a ``joints`` entry to follow.
        """
        if not self.fixed_attachments and not self.mimic_joints:
            return self
        defined_by: dict[str, str] = {j.child_link: f"joint {j.name!r}" for j in self.joints}
        edges = [(f"fixed_attachments[{a.name!r}]", a) for a in self.fixed_attachments] + [
            (f"mimic_joints[{m.name!r}]", m) for m in self.mimic_joints
        ]
        for label, edge in edges:
            if edge.child_link == edge.parent_link:
                raise ValueError(f"{label} attaches {edge.child_link!r} to itself")
            prior = defined_by.get(edge.child_link)
            if prior is not None:
                raise ValueError(
                    f"{label} re-defines child_link {edge.child_link!r}, already defined by "
                    f"{prior}; a link's pose must have exactly one source"
                )
            defined_by[edge.child_link] = label
        joint_names = {j.name for j in self.joints}
        for m in self.mimic_joints:
            if m.mimics not in joint_names:
                raise ValueError(
                    f"mimic_joints[{m.name!r}] mimics {m.mimics!r}, which is not in joints"
                )
        return self

    def grasp_contact_links(self, gripper_joints: Iterable[str] | None = None) -> tuple[str, ...]:
        """The links a grasp may touch: every ``role: gripper`` jaw, follower fingers included.

        The ``role: gripper`` joints' ``child_link`` first (the leader jaws the
        HAL names in a ``GraspDeclaration``), then the ``child_link`` of every
        ``mimic_joints`` row following one of those joints — the other jaw of
        the same gripper, which the kernel must exempt in the grasp region too
        (ADR-0115) — then every ``fixed_attachments`` child rigid on one of those
        mimic finger links, transitively (the Robotiq 2F-85's outer fingers,
        ``*_bar``, on its outer knuckles). The launch passes this as the kernel's
        ``grasp_contact_links``. ``gripper_joints`` restricts it to those gripper
        joints (one hand of a bimanual robot: the attachment producers' touch links and
        the release window's exempt links). User-approved 2026-10-16, needs Safety-WG review and a
        hazard-log row: the fixed-child rule affects every robot with a fixed child on
        a mimic finger (only ``droid_franka_robotiq`` in-tree).

        Example:
            >>> d = RobotDescription.from_yaml("robots/openarm/robot.yaml")
            >>> d.grasp_contact_links()[:2]
            ('openarm_left_finger_pair', 'openarm_right_finger_pair')
            >>> d = RobotDescription.from_yaml("robots/droid_franka_robotiq/robot.yaml")
            >>> d.grasp_contact_links()[-2:]
            ('left_bar', 'right_bar')
        """
        grippers = [j for j in self.joints if j.role == "gripper"]
        if gripper_joints is not None:
            wanted = set(gripper_joints)
            grippers = [j for j in grippers if j.name in wanted]
        names = {j.name for j in grippers}
        mimic = [m.child_link for m in self.mimic_joints if m.mimics in names]
        fixed: list[str] = []
        rigid_on = set(mimic)
        grown = True
        while grown:  # ponytail: a fixed chain is a handful of rows; re-scan until stable
            grown = False
            for a in self.fixed_attachments:
                if a.parent_link in rigid_on and a.child_link not in rigid_on:
                    fixed.append(a.child_link)
                    rigid_on.add(a.child_link)
                    grown = True
        return tuple(j.child_link for j in grippers) + tuple(mimic) + tuple(fixed)

    def fixed_jaw_links(self, gripper_joints: Iterable[str] | None = None) -> tuple[str, ...]:
        """The ``role: gripper`` joints' ``fixed_jaw_link`` s not already grasp-contact links.

        The launch passes this as the safety kernel's
        ``tracked_grasp_extra_contact_links`` when the tracked grasp exemption is on, i.e.
        only with an exemption provider (issue #418 K2, hazard OT-6, ADR-0121; Safety-WG
        review pending). ``gripper_joints``
        restricts it as in ``grasp_contact_links``.

        Example:
            >>> d = RobotDescription.from_yaml("robots/so101_follower/robot.yaml")
            >>> d.fixed_jaw_links()
            ('gripper',)
            >>> RobotDescription.from_yaml("robots/openarm/robot.yaml").fixed_jaw_links()
            ()
        """
        wanted = None if gripper_joints is None else set(gripper_joints)
        contact = set(self.grasp_contact_links(gripper_joints))
        out: list[str] = []
        for j in self.joints:
            link = j.fixed_jaw_link
            if j.role != "gripper" or link is None or (wanted is not None and j.name not in wanted):
                continue
            if link not in contact and link not in out:
                out.append(link)
        return tuple(out)

    def hand_links(self, wrist_links: int = 1) -> tuple[str, ...]:
        """The robot's hand links: the jaws, the link carrying them, and the wrist behind it.

        Every ``role: gripper`` jaw, mimic follower and fixed child of a mimic finger
        (``grasp_contact_links``), then —
        once per hand — the mount the hand's leader jaws hang off (a chained finger
        climbed to its arm, as in ``gripper_hands``): the link that carries the gripper;
        then the link that carrier hangs off, the wrist (never a root link: a gripper
        mounted on the robot's base adds nothing). Each carrier is followed by every link
        welded onto it through ``fixed_attachments`` (transitively): one rigid body with it,
        split only by how the manifest is written (panda_mobile's ``panda_hand``, the palm on
        ``panda_link7``, openral#867: Isaac q39, the palm 18.6 mm clear of the can in PhysX,
        refused on a can-top cell at -1.4 mm because it was no hand link). A carrier welded
        on through ``fixed_attachments`` (DROID's Robotiq base on panda_link8 on panda_link7)
        hangs off the first actuated link of that rigid chain. The launch passes this as the safety
        kernel's ``workspace_contact_links`` (issue #349): the only links the
        manipulation-workspace contact rule ever relaxes. The wrist is in because a hand
        working at a tote's rim brings it within one voxel of the rim (8/8 deploy-sim
        stops, r23: PhysX 10 mm clear, the 15 mm map cells read -4 mm); the forearm and
        everything behind it never are. Derived from the manifest, never configured by
        name.

        Args:
            wrist_links: How many actuated links behind the carrier are the wrist, climbing
                the joint chain (never past a root link). ``1`` is the one link; the
                workspace contact rule may take ``2``
                (``DeployRuntime.workspace_contact_wrist_links``; DROID's
                ``panda_link6``, Isaac R50-R82: the wrist housing commanded into the
                table or the bowl rim with no physical contact; Safety-WG review owed).

        Raises:
            ValueError: ``wrist_links`` outside ``[1, 2]``.

        Example:
            >>> d = RobotDescription.from_yaml("robots/openarm/robot.yaml")
            >>> d.hand_links()[-2:]
            ('openarm_left_link6', 'openarm_right_link6')
            >>> d = RobotDescription.from_yaml("robots/droid_franka_robotiq/robot.yaml")
            >>> d.hand_links()[-1], d.hand_links(wrist_links=2)[-2:]
            ('panda_link7', ('panda_link7', 'panda_link6'))
            >>> RobotDescription.from_yaml("robots/panda_mobile/robot.yaml").hand_links()[2:]
            ('panda_link7', 'panda_hand', 'panda_link6')
        """
        if wrist_links not in (1, 2):
            raise ValueError(f"wrist_links must be 1 or 2, got {wrist_links!r}")
        grippers = [j for j in self.joints if j.role == "gripper"]
        parent_of = {j.child_link: j.parent_link for j in grippers}
        welded: dict[str, list[str]] = {}
        for a in self.fixed_attachments:
            welded.setdefault(a.parent_link, []).append(a.child_link)
        links = list(self.grasp_contact_links())
        carriers: list[str] = []
        for j in grippers:
            carrier = _gripper_mount(parent_of, j.parent_link)
            if carrier not in links:
                links.append(carrier)
                carriers.append(carrier)
                parts = list(welded.get(carrier, ()))
                while parts:  # the carrier's rigid body: what is welded onto it, transitively
                    part = parts.pop(0)
                    if part not in links:
                        links.append(part)
                        parts.extend(welded.get(part, ()))
        for carrier in carriers:
            links.extend(w for w in self.wrist_links_of(carrier, wrist_links) if w not in links)
        return tuple(links)

    def wrist_links_of(self, carrier: str, wrist_links: int = 1) -> tuple[str, ...]:
        """The ``wrist_links`` actuated links a gripper carrier hangs off, nearest first.

        The carrier's joint parent, or, for a carrier welded on through
        ``fixed_attachments`` (DROID: Robotiq base -> panda_link8 -> panda_link7), the first
        actuated link of that rigid chain (Spark R15: panda_link7 2.4 mm from the banana in
        PhysX, refused as ``not_hand_link``); then up the joint chain. Never a root link
        (the robot's base). ``hand_links`` and the object tracker's hand both read it.

        Raises:
            ValueError: ``wrist_links`` outside ``[1, 2]``.

        Example:
            >>> d = RobotDescription.from_yaml("robots/droid_franka_robotiq/robot.yaml")
            >>> d.wrist_links_of("robotiq_arg2f_base_link", 2)
            ('panda_link7', 'panda_link6')
        """
        if wrist_links not in (1, 2):
            raise ValueError(f"wrist_links must be 1 or 2, got {wrist_links!r}")
        joint_parent = {j.child_link: j.parent_link for j in self.joints}
        rigid_parent = {a.child_link: a.parent_link for a in self.fixed_attachments}
        if carrier in joint_parent:
            wrist: str | None = joint_parent[carrier]
        else:
            wrist, seen = rigid_parent.get(carrier), {carrier}
            while wrist is not None and wrist not in joint_parent and wrist not in seen:
                seen.add(wrist)
                wrist = rigid_parent.get(wrist)
        out: list[str] = []
        while wrist is not None and wrist in joint_parent and len(out) < wrist_links:
            out.append(wrist)
            wrist = joint_parent[wrist]
        return tuple(out)

    @model_validator(mode="before")
    @classmethod
    def _resolve_collision_geometry_imports_from_path(
        cls,
        data: Any,  # noqa: ANN401  # reason: raw pre-validation input
        info: ValidationInfo,
    ) -> Any:  # noqa: ANN401  # reason: raw pre-validation input
        """Resolve the imports when the loader passed the manifest's path (``from_yaml``)."""
        path = (info.context or {}).get("manifest_path")
        if path is None or not isinstance(data, dict) or not data.get("collision_geometry_imports"):
            return data
        return _resolve_collision_geometry_imports(data, Path(path))

    @model_validator(mode="after")
    def _validate_collision_geometry_imports_resolved(self) -> RobotDescription:
        """Every imported link has geometry: the imports were resolved, not dropped.

        Only ``from_yaml`` can resolve them (it knows the sibling manifests), so a
        manifest validated from a bare dict would otherwise reach the kernel with no
        volumes on the imported links. Refused here instead.
        """
        have = {g.link_name for g in self.collision_geometry}
        missing = sorted(
            {link for imp in self.collision_geometry_imports for link in imp.link_map.values()}
            - have
        )
        if missing:
            raise ValueError(
                f"collision_geometry_imports are unresolved for links {missing}; load the "
                "manifest with RobotDescription.from_yaml, which reads the source manifests"
            )
        return self

    @model_validator(mode="after")
    def _validate_force_observer(self) -> RobotDescription:
        """The observer's links and joints, and every torque ceiling, name real ones.

        A ceiling on a joint nothing estimates would be a declared bound that
        is silently not enforced, so it is refused here, before the kernel.
        """
        joint_names = {j.name for j in self.joints}
        ceilings = set(self.safety.max_external_joint_torque_nm)
        if unknown := sorted(ceilings - joint_names):
            raise ValueError(f"safety.max_external_joint_torque_nm names unknown joints {unknown}")
        if self.force_observer is None:
            if ceilings:
                raise ValueError(
                    "safety.max_external_joint_torque_nm needs force_observer: no model, "
                    "nothing estimates the torque it bounds"
                )
            return self
        if not self.collision_geometry:
            raise ValueError(
                "force_observer needs collision_geometry: the kernel builds the observer's "
                "kinematic tree from the collision lowering"
            )
        tree_links = (
            {j.parent_link for j in self.joints}
            | {j.child_link for j in self.joints}
            | {a.parent_link for a in self.fixed_attachments}
            | {a.child_link for a in self.fixed_attachments}
            | {m.child_link for m in self.mimic_joints}
        )
        if unknown := sorted({x.link for x in self.force_observer.links} - tree_links):
            raise ValueError(f"force_observer.links names links outside the tree: {unknown}")
        if unknown := sorted({x.joint for x in self.force_observer.joints} - joint_names):
            raise ValueError(f"force_observer.joints names unknown joints {unknown}")
        return self

    @model_validator(mode="after")
    def _validate_base_joints_against_joints(self) -> RobotDescription:
        """Ensure ``base_joints`` is well-formed: ≥3 entries, all real joint names.

        `extract_base_sim_joint_names` specialises to the
        planar-base case (3 entries: forward / side / yaw). A robot
        manifest declaring `base_joints: [base_x]` would silently
        miss the helper's gate and fall back to module defaults.
        Reject the shape up front so the misconfiguration is loud.
        """
        if self.base_joints is None:
            return self
        planar_base_dof = 3
        if len(self.base_joints) < planar_base_dof:
            raise ValueError(
                f"base_joints must declare at least {planar_base_dof} entries "
                f"(forward, side, yaw) for the planar-base helper to engage; "
                f"got {len(self.base_joints)}."
            )
        joint_names = {j.name for j in self.joints}
        for ref in self.base_joints:
            if ref not in joint_names:
                raise ValueError(
                    f"base_joints[*]={ref!r} is not present in joints (have: {sorted(joint_names)})"
                )
        return self

    @model_validator(mode="after")
    def _validate_shared_sensor_mounts(self) -> RobotDescription:
        """``shares_mount_with`` names another sensor here that declares its own mount.

        One level only: the named sensor carries ``parent_frame`` and
        ``static_transform_xyz_rpy`` and shares no mount itself, so the pose a consumer
        reads is always one declared (and per-unit calibrated) transform.
        """
        by_name = {s.name: s for s in self.sensors}
        for sensor in self.sensors:
            ref = sensor.shares_mount_with
            if ref is None:
                continue
            target = by_name.get(ref)
            if (
                ref == sensor.name
                or target is None
                or target.shares_mount_with is not None
                or target.parent_frame is None
                or target.static_transform_xyz_rpy is None
            ):
                raise ValueError(
                    f"sensor {sensor.name!r}: shares_mount_with={ref!r} must name another "
                    "sensor of this robot that declares parent_frame + "
                    "static_transform_xyz_rpy and shares no mount itself."
                )
        return self

    @property
    def lidar_sensor(self) -> SensorSpec | None:
        """The first declared 2-D LiDAR / scan sensor, or ``None``.

        The panda_mobile HAL synthesises a ``sensor_msgs/
        LaserScan`` from MuJoCo ray-casts; its beam count
        (``SensorSpec.n_channels``), range
        (``SensorSpec.range_min_m`` / ``SensorSpec.range_max_m``)
        and rate (``SensorSpec.rate_hz``) live on this descriptor so
        ``openral deploy sim`` and the HAL lifecycle node read one source of
        truth from ``robot.yaml`` instead of each hardcoding scan params.
        """
        return next(
            (s for s in self.sensors if s.modality == SensorModality.LIDAR_2D.value),
            None,
        )

    def nav2_footprint_param(self) -> str:
        """This base's Nav2 ``footprint`` parameter string.

        ``nav2_costmap_2d`` reads ``footprint`` as a string of
        ``[[x, y], ...]`` vertices and treats **both** ``""`` and ``"[]"``
        as "no polygon — use ``robot_radius``". So a robot that declares
        ``footprint_polygon`` gets its measured outline, and one that
        declares only ``footprint_radius`` gets ``"[]"``, which keeps
        Nav2 on its cheaper circular path rather than silently inheriting
        the base param file's polygon (some other robot's shape).

        A polygon matters beyond accuracy: only a polygon footprint can
        express a carried payload, which is what
        ``openral_nav2_bringup``'s footprint publisher pushes onto the
        costmaps' ``footprint`` topic while an object is attached.

        Example:
            >>> from openral_core import RobotDescription
            >>> RobotDescription.from_yaml("robots/panda_mobile/robot.yaml").nav2_footprint_param()
            '[[0.35, 0.25], [-0.35, 0.25], [-0.35, -0.25], [0.35, -0.25]]'
        """
        if not self.footprint_polygon:
            return "[]"
        inner = ", ".join(f"[{x:g}, {y:g}]" for x, y in self.footprint_polygon)
        return f"[{inner}]"

    def nav2_param_overrides(self) -> dict[str, str]:
        """Nav2 param substitutions derived from this robot's base props.

        Lets the Nav2 bringup stay generic: instead of
        hand-vendoring a per-robot ``nav2_<robot>.yaml``, the launch
        rewrites a shared base param file with these key→value
        substitutions. Maps ``footprint_radius`` → ``robot_radius``
        (collision envelope), the costmap ``inflation_radius`` (the
        circumscribed radius — ``footprint_radius`` or the farthest
        ``footprint_polygon`` vertex, whichever is larger — plus
        ``NAV2_INFLATION_CLEARANCE_M``, so it stays ≥ the circumscribed
        radius Nav2 derives from the footprint it actually uses —
        otherwise Nav2 errors and falls back to slow full-footprint
        collision checks), ``footprint_polygon`` →
        the costmap ``footprint`` polygon (see
        ``nav2_footprint_param``), and ``base_kinematics`` →
        the MPPI ``motion_model``. Returns an empty dict for fixed-base
        arms (no mobile base → no Nav2). Velocity limits remain Nav2
        tuning in the base param file; ``nav2.launch.py`` clamps them to
        ``safety.max_base_*`` separately (it needs the base file's values).
        """
        overrides: dict[str, str] = {}
        if self.footprint_radius is not None or self.footprint_polygon:
            # Emitted even for a radius-only robot, as Nav2's "[]" sentinel:
            # leaving the key unrewritten would hand that robot whatever
            # polygon the shared base file happens to ship.
            overrides["footprint"] = self.nav2_footprint_param()
            circumscribed = max(
                [self.footprint_radius or 0.0]
                + [math.hypot(x, y) for x, y in self.footprint_polygon or []]
            )
            overrides["inflation_radius"] = f"{circumscribed + NAV2_INFLATION_CLEARANCE_M:.3f}"
        if self.footprint_radius is not None:
            overrides["robot_radius"] = str(self.footprint_radius)
        if self.base_kinematics is not None:
            overrides["motion_model"] = {
                "omni": "Omni",
                "holonomic": "Omni",
                "differential": "DiffDrive",
                "ackermann": "Ackermann",
            }[self.base_kinematics]
        return overrides

    @model_validator(mode="after")
    def _validate_sim_against_joints(self) -> RobotDescription:
        """Ensure every ``sim.grippers[*]`` names a manifest joint or end effector, once."""
        if self.sim is None:
            return self
        joint_names = {j.name for j in self.joints}
        ee_names = {e.name for e in self.end_effectors}
        for gripper in self.sim.grippers:
            if gripper.joint is not None and gripper.joint not in joint_names:
                raise ValueError(
                    f"sim.grippers[].joint={gripper.joint!r} is not present "
                    f"in joints (have: {sorted(joint_names)})"
                )
            if gripper.end_effector is not None and gripper.end_effector not in ee_names:
                raise ValueError(
                    f"sim.grippers[].end_effector={gripper.end_effector!r} is not present "
                    f"in end_effectors (have: {sorted(ee_names)})"
                )
        # Duplicate guard — a gripper can't be listed twice (would
        # double-apply the write in send_action).
        # Keyed by kind: a joint and an end effector may share a name (aloha_agilex's
        # `left_gripper` is both) and are distinct targets.
        targets = [
            ("joint", g.joint) if g.joint is not None else ("end_effector", g.end_effector)
            for g in self.sim.grippers
        ]
        if len(targets) != len(set(targets)):
            raise ValueError(f"sim.grippers contains duplicate joint names: {targets}")
        return self

    @classmethod
    def from_yaml(cls, path: str) -> RobotDescription:
        """Load and validate a ``RobotDescription`` YAML manifest from disk.

        Args:
            path: Filesystem path to the ``robot.yaml`` file.

        Returns:
            A validated ``RobotDescription``.

        Raises:
            FileNotFoundError: If ``path`` does not exist.
            pydantic.ValidationError: If the YAML fails schema validation.

        ``collision_geometry_imports`` are resolved here, from the sibling manifests
        beside ``path`` (``CollisionGeometryImport``).

        Example:
            >>> # RobotDescription.from_yaml("robots/franka_panda/robot.yaml")
        """
        return _load_yaml_model(cls, path)

    def validate_for_e2e_pipeline(self) -> None:
        """Assert this manifest carries every field the e2e ROS graph needs.

        The C++ safety kernel (``cpp/openral_safety_kernel``)
        reads per-joint ``position_limits`` / ``velocity_limit`` /
        ``effort_limit`` + the global ``safety:`` block. Per-joint
        limit fields are *optional* on ``JointSpec`` for sim-only
        robots, but they become mandatory the moment you ask
        ``openral deploy sim`` to bring up the kernel against this robot.

        This method makes the e2e contract explicit and fails loud
        listing every missing field. Pair it with
        ``openral_safety.envelope_loader.compute_intersection(robot,
        skill=None)`` for the actual envelope synthesis — this method
        only validates.

        Raises:
            ROSConfigError: If any actuated joint is missing
                ``position_limits``, ``velocity_limit``, or
                ``effort_limit``. The error lists every missing field
                at once so the operator does not have to fix one,
                re-run, fix the next.
        """
        missing: list[str] = []
        for joint in self.joints:
            if joint.joint_type not in (
                JointType.REVOLUTE,
                JointType.PRISMATIC,
                JointType.CONTINUOUS,
            ):
                continue
            if joint.position_limits is None:
                missing.append(f"joints[{joint.name}].position_limits")
            if joint.velocity_limit is None:
                missing.append(f"joints[{joint.name}].velocity_limit")
            if joint.effort_limit is None:
                missing.append(f"joints[{joint.name}].effort_limit")
        if missing:
            raise ROSConfigError(
                f"RobotDescription({self.name!r}) is missing fields required by "
                f"the e2e safety kernel: {missing}. Set them on the matching "
                "JointSpec(s) in robots/<robot_id>/robot.yaml."
            )


def extract_base_sim_joint_names(
    description: RobotDescription,
) -> tuple[str, str, str] | None:
    """Return ``(forward, side, yaw)`` MJCF joint names from any mobile-base description.

    Generic, robot-agnostic helper. Consumes
    ``RobotDescription.base_joints`` + each referenced joint's
    ``JointSpec.sim_joint_name`` override. Works for any robot whose
    ``robot.yaml`` declares both:

    * ``base_joints: [<forward>, <side>, <yaw>]`` at the top level.
    * Each of the three referenced joints carries a
      ``sim_joint_name: "..."`` mapping its URDF-shape ``name`` to the
      MJCF/MuJoCo joint name the simulator emits (typically auto-prefixed
      under a composed scene).

    Returns ``None`` when the description has no ``base_joints`` block,
    fewer than three entries (the schema permits arbitrary list length for
    future non-planar bases — this helper specialises to the planar-base
    case), or any referenced joint lacks ``sim_joint_name``. Callers should
    treat ``None`` as "fall back to module defaults" — the sim-side
    ray-cast helpers in ``openral_sim.backends.robocasa`` accept this.

    Args:
        description: The robot's manifest, loaded via
            ``RobotDescription.from_yaml``.

    Returns:
        ``(forward, side, yaw)`` MJCF joint names, or ``None`` when
        the description doesn't carry a complete mobile-base block.

    Example:
        >>> # See `robots/panda_mobile/robot.yaml` for a real fixture.
        >>> desc = RobotDescription(
        ...     name="ex",
        ...     embodiment_kind=EmbodimentKind.MOBILE_MANIPULATOR,
        ...     joints=[
        ...         JointSpec(
        ...             name="base_x",
        ...             joint_type=JointType.PRISMATIC,
        ...             parent_link="world",
        ...             child_link="base_x_link",
        ...             sim_joint_name="mobilebase0_joint_mobile_forward",
        ...         ),
        ...         JointSpec(
        ...             name="base_y",
        ...             joint_type=JointType.PRISMATIC,
        ...             parent_link="base_x_link",
        ...             child_link="base_y_link",
        ...             sim_joint_name="mobilebase0_joint_mobile_side",
        ...         ),
        ...         JointSpec(
        ...             name="base_yaw",
        ...             joint_type=JointType.REVOLUTE,
        ...             parent_link="base_y_link",
        ...             child_link="base_link",
        ...             sim_joint_name="mobilebase0_joint_mobile_yaw",
        ...         ),
        ...     ],
        ...     capabilities=RobotCapabilities(embodiment_tags=["ex"]),
        ...     safety=SafetyEnvelope(),
        ...     base_joints=["base_x", "base_y", "base_yaw"],
        ... )
        >>> extract_base_sim_joint_names(desc)[0]
        'mobilebase0_joint_mobile_forward'
    """
    # Planar mobile bases carry exactly three holonomic axes (forward,
    # side, yaw); the schema doesn't constrain `base_joints` length so
    # future non-planar bases can declare richer surfaces, but this
    # helper specialises here.
    planar_base_dof = 3
    if description.base_joints is None or len(description.base_joints) < planar_base_dof:
        return None
    by_name = {j.name: j for j in description.joints}
    sim_names: list[str | None] = []
    for ref in description.base_joints[:planar_base_dof]:
        spec = by_name.get(ref)
        if spec is None:
            return None
        sim_names.append(spec.sim_joint_name)
    if any(n is None for n in sim_names):
        return None
    forward, side, yaw = sim_names
    # Narrow tuple[str | None, ...] → tuple[str, str, str] for type checkers.
    assert isinstance(forward, str)
    assert isinstance(side, str)
    assert isinstance(yaw, str)
    return (forward, side, yaw)


# ─── World state ───────────────────────────────────────────────────────────────


class JointState(BaseModel):
    """Real-time joint state snapshot.

    Attributes:
        name: Ordered list of joint names.
        position: Joint positions (rad or m).
        velocity: Joint velocities (rad/s or m/s).
        effort: Joint efforts (Nm or N), all joints or none. Empty means not
            measured; a producer never zero-fills an unmeasured joint, since a
            torque observer reads 0.0 as an unloaded joint (#373).
        stamp_ns: ROS 2 timestamp in nanoseconds.
    """

    name: list[str]
    position: list[float]
    velocity: list[float] = Field(default_factory=list)
    effort: list[float] = Field(default_factory=list)
    stamp_ns: int


class Pose6D(BaseModel):
    """6D pose: position + quaternion.

    Attributes:
        xyz: Position (x, y, z) in meters.
        quat_xyzw: Quaternion (x, y, z, w).
        frame_id: tf2 reference frame.
    """

    xyz: tuple[float, float, float]
    quat_xyzw: tuple[float, float, float, float]
    frame_id: str


class DetectedObject(BaseModel):
    """A detected object in the scene.

    Attributes:
        label: Semantic class label.
        confidence: Detection confidence in [0, 1].
        pose: 6D pose in the world or camera frame.
        bbox_3d: 3D bounding box (x_min, y_min, z_min, x_max, y_max, z_max).
        track_id: Persistent track ID across frames.
        existence: The object memory's belief, as a probability in [0, 1], that the
            object is still where it was remembered (issue #636). ``None`` when the
            producer keeps no belief (a raw detection, an older publisher).
    """

    label: str
    confidence: float
    pose: Pose6D
    bbox_3d: tuple[float, float, float, float, float, float] | None = None
    track_id: int | None = None
    existence: float | None = Field(default=None, ge=0.0, le=1.0)


class AttachmentEvidenceKind(str, Enum):
    """Evidence source that confirmed a robot/object attachment or its support.

    ``SIM_CONTACT`` and ``SIM_GEOM_DISTANCE`` are both simulator ground truth,
    and the distinction is load-bearing rather than cosmetic. A simulator's
    *contact list* is not a proximity oracle: MuJoCo's ``contype`` /
    ``conaffinity`` bitmasks suppress whole geom pairs, so an object flush on a
    counter can generate no contact record at all. ``SIM_GEOM_DISTANCE`` names
    the signed closest-distance probe (``mj_geomDistance``), which sees the
    pairs the contact list hides. A consumer reading a witness must not infer
    from ``SIM_CONTACT`` that a solver contact existed, nor from
    ``SIM_GEOM_DISTANCE`` that one did not.
    """

    SIM_CONTACT = "sim_contact"
    SIM_GEOM_DISTANCE = "sim_geom_distance"
    # A torque/force-sensing gripper read a grasp load. Kept for such grippers and for
    # records written before ``GRIPPER_CLOSURE`` existed; no in-tree producer stamps it.
    GRIPPER_FORCE = "gripper_force"
    PERCEPTION_TRACK = "perception_track"
    OPERATOR = "operator"
    # A ``kind: "segmenter"`` rSkill masked the payload in a wrist RGB-D frame
    # and the masked depth passed the producer's geometric gates (containment
    # between the jaws, payload volume, depth validity). The mask's own model
    # score is never part of that decision — a confidently-wrong mask covering
    # half the frame is rejected on volume, not on confidence.
    VISION_SEGMENTATION = "vision_segmentation"
    # ``mj_contactForce`` over MuJoCo's solver contact list (ADR-0100). It
    # inherits that list's blind spot by construction — ``contype`` /
    # ``conaffinity`` suppression can empty a pair that is demonstrably in
    # contact — so absence of a force witness is never evidence of no contact.
    SIM_CONTACT_FORCE = "sim_contact_force"
    # Proximity to a support plane the producer MEASURED in the voxel map; NOT
    # sensed contact (real pick-and-place design §2.3, ADR-0092 D6 amendment,
    # drafted). The place leg attests it once per place declaration (lowest
    # primitive within max(1 voxel, extrinsic bound) of the plane it latched,
    # centre over the patch, gripper loaded); a vision pick at ATTACH, on the
    # support measured under its grasp-target region, until the payload moves.
    # Never read it as a touch, nor the measured surface as a proven support.
    MAP_SUPPORT_PROXIMITY = "map_support_proximity"
    # A position-only gripper closed and stalled short of its command (the position-stall
    # trigger, no effort channel) and vision could not confirm the shape: the conservative
    # jaw-span box. Says only "something keeps the jaws apart", never what or how heavy.
    GRIPPER_CLOSURE = "gripper_closure"
    # The grasp-target leg's pre-grasp measured region (head-view segmentation + voxel map,
    # ``PlaceRegion``) reused as the payload at ATTACH, gated by the jaw lying at the region
    # (real pick-and-place design §2.2 "Handover"). Pre-grasp geometry, not a grasp-time view.
    GRASP_TARGET_REGION = "grasp_target_region"
    # Issue #418: the Layer-2 tracker bound a tracked object (``TrackedObject``) whose
    # containing fit meets the hand's measured pinch volume at ATTACH. ``object_id`` is
    # the tracked id; the kernel retires ``(object_id, epoch)``.
    TRACKED_OBJECT = "tracked_object"
    # Issue #418: an ATTACH with no tracked object at the pinch: the pinch-volume box,
    # never extended toward the palm. It gets no identity clearing.
    PINCH_FALLBACK = "pinch_fallback"


class PlaceRegion(BaseModel):
    """The bounded region of a declared place target (ADR-0097 amendment).

    The volume inside which the declared payload's world-collision margin is
    reduced by ``min(1.5 x voxel, 40 mm)`` (ADR-0097's Second Amendment,
    2026-08-15 — 37.5 mm at sim's 25 mm cells, 40 mm rather than 75 mm at a
    real 50 mm grid since the absolute ceiling still binds) so it can
    physically reach the support contact the place witness is *earned by*.
    Round-6 validation: without it the flagship counter->cabinet insertion
    cannot complete even with a correct declaration — passing through an
    enclosed target's opening means passing within margin distance of
    voxel-quantised walls, and at 25 mm cells that quantisation closes the
    opening's predicted clearance 22-30 mm before the payload arrives. A
    witness earned by touching can never arm if the payload is stopped
    before it can touch.

    **Producer-supplied, producer-specific.** Sim computes it from the
    declared body's MuJoCo model subtree; real hardware measures the support
    slab directly under the carried payload from the live voxel map
    (``openral_hal._place_target_leg``, default off, drafted ADR amendments
    pending). The kernel is producer-agnostic: it consumes this box identically whoever
    measured it, and never derives one itself.

    The box is **oriented**, not axis-aligned — the axis-aligned hull of a
    rotated receptacle is strictly larger, i.e. more permissive. Absent
    (``PlaceDeclaration.region is None``) means no allowance at all — the
    pre-amendment margins, unchanged. A degenerate or over-large region is
    rejected here and again in the kernel, both times toward "no allowance".

    The same type also carries the producer-measured region of a
    ``GraspDeclaration`` (real pick-and-place design §2.1), under that
    declaration's tighter caps and with ``geometry`` always empty.

    Attributes:
        frame_id: Frame ``pose`` is expressed in. Must be the robot base
            frame — the frame ``OccupancyVoxels`` is published in. The kernel
            refuses a region whose frame does not match the occupancy grid's,
            because a region measured in one frame and applied in another is a
            relaxation aimed at the wrong volume. (A ``PlaceZone`` or a declared
            ``search_box`` / ``workspace_box`` may name a fixed frame — ``map`` /
            ``odom`` — but its producer re-expresses it in the grid frame,
            ``openral_core.geometry.rebase_box``, before the kernel sees it.)
        pose: Region box centre pose in ``frame_id``.
        half_extents: Box half-extents along its own axes (m), each in
            ``(0, MAX_HALF_EXTENT_M]``.
        evidence_ref: What the producer measured the box from, for
            attributability (HZ-0097-2/4). Free text, never parsed.
        stamp_ns: Producer timestamp.
        geometry: The declared target's own collision primitives, each posed in
            ``frame_id`` (ADR-0098, survey Path B). Empty — the default, and
            what every producer that cannot measure geometry publishes — leaves
            the region behaving exactly as it did before ADR-0098. Supplying it
            lets the kernel adjudicate a cell against the modelled surface
            instead of against the 25 mm cube that quantised it, bounded so that
            it can never be more permissive than the box alone: the kernel uses
            the modelled distance only while it is within the blanket allowance
            that cell would have been granted anyway.

    Example:
        >>> region = PlaceRegion(
        ...     frame_id="base_link",
        ...     pose=Pose6D(
        ...         xyz=(0.6, 0.1, 1.1), quat_xyzw=(0.0, 0.0, 0.0, 1.0), frame_id="base_link"
        ...     ),
        ...     half_extents=(0.20, 0.18, 0.12),
        ...     evidence_ref="mujoco_body_subtree:cab_1_left_group_main",
        ... )
        >>> round(region.volume_m3(), 5)
        0.03456
    """

    model_config = ConfigDict(extra="forbid")

    #: Ceiling on one half-extent. A declaration names ONE receptacle, so a
    #: 3 m box is a producer error, not a target.
    MAX_HALF_EXTENT_M: ClassVar[float] = 1.5
    #: Ceiling on the box's volume — a 2 m cube. Same reasoning, applied to the
    #: product rather than to any single side.
    MAX_VOLUME_M3: ClassVar[float] = 8.0
    #: Ceiling on ``geometry``, and the same number the safety kernel's own
    #: ``kMaxPlaceTargetPrimitives`` enforces — one bound, declared twice, so a
    #: region that validates here cannot overflow there. A producer whose
    #: declared subtree carries more primitives than this publishes **no**
    #: geometry and keeps the box, rather than publishing a truncated body: half
    #: a receptacle is a worse model than none, because the missing half would
    #: be adjudicated as if it were not there.
    MAX_GEOMETRY_PRIMITIVES: ClassVar[int] = 64

    frame_id: str = Field(min_length=1)
    pose: Pose6D
    half_extents: tuple[float, float, float]
    evidence_ref: str = ""
    stamp_ns: int = Field(default=0, ge=0)
    geometry: tuple[AttachedCollisionPrimitive, ...] = ()

    @model_validator(mode="after")
    def _validate_region(self) -> PlaceRegion:
        for axis, value in zip("xyz", self.half_extents, strict=True):
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(
                    f"PlaceRegion half-extent {axis}={value!r} must be finite and positive; "
                    "a region with no interior licenses nothing."
                )
            if value > self.MAX_HALF_EXTENT_M:
                raise ValueError(
                    f"PlaceRegion half-extent {axis}={value!r} exceeds the "
                    f"{self.MAX_HALF_EXTENT_M} m bound; a declaration names one receptacle."
                )
        if self.volume_m3() > self.MAX_VOLUME_M3:
            raise ValueError(
                f"PlaceRegion volume {self.volume_m3()!r} m^3 exceeds the "
                f"{self.MAX_VOLUME_M3} m^3 bound; a declaration names one receptacle, not a room."
            )
        if len(self.geometry) > self.MAX_GEOMETRY_PRIMITIVES:
            raise ValueError(
                f"PlaceRegion.geometry carries {len(self.geometry)} primitives, past the "
                f"{self.MAX_GEOMETRY_PRIMITIVES} the safety kernel will accept. Publish the "
                "region with no geometry rather than a truncated body."
            )
        for primitive in self.geometry:
            if primitive.pose_in_object.frame_id != self.frame_id:
                raise ValueError(
                    f"PlaceRegion.geometry primitive is posed in "
                    f"{primitive.pose_in_object.frame_id!r}, not the region's own "
                    f"{self.frame_id!r}. Target geometry is posed in the region frame, not "
                    "relative to the region box."
                )
        return self

    def volume_m3(self) -> float:
        """Volume of the region box in cubic metres."""
        hx, hy, hz = self.half_extents
        return 8.0 * hx * hy * hz

    @classmethod
    def from_idl(cls, msg: object) -> Self:
        """Decode the duck-typed OpenRAL ROS IDL message without importing ROS."""
        pose = msg.pose  # type: ignore[attr-defined]
        half = msg.half_extents  # type: ignore[attr-defined]
        return cls(
            frame_id=str(msg.frame_id),  # type: ignore[attr-defined]
            pose=Pose6D(
                xyz=(float(pose.position.x), float(pose.position.y), float(pose.position.z)),
                quat_xyzw=(
                    float(pose.orientation.x),
                    float(pose.orientation.y),
                    float(pose.orientation.z),
                    float(pose.orientation.w),
                ),
                frame_id=str(msg.frame_id),  # type: ignore[attr-defined]
            ),
            half_extents=(float(half.x), float(half.y), float(half.z)),
            evidence_ref=str(msg.evidence_ref),  # type: ignore[attr-defined]
            stamp_ns=int(msg.stamp_ns),  # type: ignore[attr-defined]
            geometry=tuple(
                AttachedCollisionPrimitive.from_idl(item, object_id=str(msg.frame_id))  # type: ignore[attr-defined]
                for item in msg.geometry  # type: ignore[attr-defined]
            ),
        )

    def fill_idl(
        self, msg: object, *, primitive_factory: Callable[[], object] | None = None
    ) -> None:
        """Populate a duck-typed OpenRAL ROS IDL message without importing ROS.

        Args:
            msg: A duck-typed ``openral_msgs/PlaceRegion`` to populate in place.
            primitive_factory: Builds one empty ``AttachedCollisionPrimitive``
                message. Required only when ``geometry`` is non-empty —
                dispatch never measures geometry, so its publication path never
                needs one.

        Raises:
            ROSConfigError: ``geometry`` is non-empty and no
                ``primitive_factory`` was supplied. Dropping the geometry
                silently would leave the kernel adjudicating a declared target
                it was told nothing about, which reads on the wire exactly like
                a producer that measured nothing.
        """
        msg.frame_id = self.frame_id  # type: ignore[attr-defined]
        msg.pose.position.x = float(self.pose.xyz[0])  # type: ignore[attr-defined]
        msg.pose.position.y = float(self.pose.xyz[1])  # type: ignore[attr-defined]
        msg.pose.position.z = float(self.pose.xyz[2])  # type: ignore[attr-defined]
        msg.pose.orientation.x = float(self.pose.quat_xyzw[0])  # type: ignore[attr-defined]
        msg.pose.orientation.y = float(self.pose.quat_xyzw[1])  # type: ignore[attr-defined]
        msg.pose.orientation.z = float(self.pose.quat_xyzw[2])  # type: ignore[attr-defined]
        msg.pose.orientation.w = float(self.pose.quat_xyzw[3])  # type: ignore[attr-defined]
        msg.half_extents.x = float(self.half_extents[0])  # type: ignore[attr-defined]
        msg.half_extents.y = float(self.half_extents[1])  # type: ignore[attr-defined]
        msg.half_extents.z = float(self.half_extents[2])  # type: ignore[attr-defined]
        msg.evidence_ref = self.evidence_ref  # type: ignore[attr-defined]
        msg.stamp_ns = int(self.stamp_ns)  # type: ignore[attr-defined]
        msg.geometry = []  # type: ignore[attr-defined]
        if self.geometry and primitive_factory is None:
            raise ROSConfigError(
                f"PlaceRegion for {self.frame_id!r} carries {len(self.geometry)} target "
                "primitives but fill_idl was given no primitive_factory to encode them. "
                "Publishing the region without its geometry is indistinguishable on the wire "
                "from a producer that measured none."
            )
        for primitive in self.geometry:
            item = primitive_factory()  # type: ignore[misc]  # reason: guarded above
            primitive.fill_idl(item)
            msg.geometry.append(item)  # type: ignore[attr-defined]


class ObjectRole(StrEnum):
    """What a prompt-named object is to the task (issue #418).

    ``CONTEXT`` covers neighbours and supports: tracked, never a target.
    """

    TARGET = "target"
    DESTINATION = "destination"
    CONTEXT = "context"


class ObjectQueryStatus(StrEnum):
    """Status of one standing ``ObjectQuery`` in the World State tracker (#418 Addendum G).

    Separate from the per-object ``TrackStatus``. ``RESOLVED`` does not mean "every
    instance found": the tracker keeps detecting while resolved. ``EXHAUSTED`` (search
    budget spent) is terminal for the goal and hands off to the replanning ladder.
    """

    UNRESOLVED = "unresolved"
    RESOLVING = "resolving"
    RESOLVED = "resolved"
    EXHAUSTED = "exhausted"


class ObjectQuery(BaseModel):
    """A class of objects a prompt names; never geometry the kernel uses (issue #418).

    Rides ``GraspDeclaration.target_queries`` / ``PlaceDeclaration.destination_query``
    into the Layer-2 object tracker, which keeps it as a standing query for the life of
    the goal and grounds every instance of the class.

    Attributes:
        label: Open-vocabulary label, e.g. ``"orange"``.
        count: ``"one"`` still tracks every match (the policy chooses); ``"all"`` names
            the whole class.
        role: What the objects are to the task.
        hand: Gripper joint name, a hint for the policy/reasoner only.
        seed: Optional search hint (sim-derived or scene graph) in the grid frame or a
            fixed tf2 frame. Seeds prompts; ``geometry`` must be empty. On a grasp
            declaration's one seeded TARGET query (a recalled memory node, issue #631) it
            also scopes the query in ``tracking``: only a track centred in it, re-expressed
            through tf2, is an instance; no tf2 and none is. Never kernel geometry.
        min_instances: CONFIRMED instances that make the query ``RESOLVED``; at most
            ``TrackedObjectSet.MAX_OBJECTS``, the most the tracker can hold.
        synonyms: Other names for the same class, sent with ``label`` to an
            open-vocabulary locator as one class list (``"box, carton"``); empty = the
            label alone. Additive (#418), never geometry.

    Example:
        >>> query = ObjectQuery(label="orange", count="all", role=ObjectRole.TARGET)
        >>> query.min_instances
        1
    """

    model_config = ConfigDict(extra="forbid")

    label: str = Field(min_length=1)
    count: Literal["one", "all"]
    role: ObjectRole
    hand: str | None = None
    seed: PlaceRegion | None = None
    min_instances: int = Field(default=1, ge=1)
    synonyms: tuple[Annotated[str, Field(min_length=1)], ...] = ()

    @model_validator(mode="after")
    def _validate_query(self) -> ObjectQuery:
        if self.seed is not None and self.seed.geometry:
            raise ValueError("ObjectQuery.seed.geometry must be empty; a seed is a search hint.")
        if self.count == "one" and self.min_instances != 1:
            raise ValueError("ObjectQuery with count='one' resolves on exactly one instance.")
        if self.min_instances > TrackedObjectSet.MAX_OBJECTS:
            # More CONFIRMED instances than the tracker can hold never resolves; the
            # goal would end EXHAUSTED and read as "object not found".
            raise ValueError(
                f"ObjectQuery.min_instances {self.min_instances} exceeds the tracker's "
                f"{TrackedObjectSet.MAX_OBJECTS}-object capacity; it could never resolve."
            )
        return self

    @classmethod
    def from_idl(cls, msg: object) -> Self:
        """Decode the duck-typed ``openral_msgs/ObjectQuery`` without importing ROS."""
        return cls(
            label=str(msg.label),  # type: ignore[attr-defined]
            count=str(msg.count),  # type: ignore[attr-defined]
            role=ObjectRole(str(msg.role)),  # type: ignore[attr-defined]
            hand=str(msg.hand) or None,  # type: ignore[attr-defined]
            seed=PlaceRegion.from_idl(msg.seed) if bool(msg.seed_valid) else None,  # type: ignore[attr-defined]
            min_instances=int(msg.min_instances),  # type: ignore[attr-defined]
            synonyms=tuple(str(s) for s in getattr(msg, "synonyms", ())),
        )

    def fill_idl(self, msg: object) -> None:
        """Populate a duck-typed ``openral_msgs/ObjectQuery`` without importing ROS."""
        msg.label = self.label  # type: ignore[attr-defined]
        msg.count = self.count  # type: ignore[attr-defined]
        msg.role = self.role.value  # type: ignore[attr-defined]
        msg.hand = self.hand or ""  # type: ignore[attr-defined]
        msg.min_instances = int(self.min_instances)  # type: ignore[attr-defined]
        msg.synonyms = list(self.synonyms)  # type: ignore[attr-defined]
        msg.seed_valid = self.seed is not None  # type: ignore[attr-defined]
        if self.seed is not None:
            self.seed.fill_idl(msg.seed)  # type: ignore[attr-defined]


class PlaceDeclaration(BaseModel):
    """Dispatch's typed statement that a place phase is active for a payload.

    The ADR-0097 distinction between "arrived at its declared destination"
    and "grazed a wall" mid-carry — never inferred from motion or simulator
    introspection. On its own it exempts nothing: it only lets a producer
    attest a place-phase ``SupportContactWitness`` on the declared
    target, which the kernel then exempts under the pick witness's own
    bounds/hysteresis (ADR-0092 D6). Scoped to one goal execution; dies on
    retraction, goal end/cancel, E-stop, or ``timeout_s`` after
    ``stamp_ns``, whichever fires first (HZ-0097-3).

    Drafted amendment (ADR-0097, default off): the real place producer
    (``openral_hal._place_target_leg``) measures the surface directly under the
    carried payload and attaches it as the region of dispatch's goal-scope
    declaration (``target_id="surface"``, the runner's ``place_approach_enabled``);
    it never declares on its own, and the region dies with the declaration, the
    payload and the region's age bound.

    Attributes:
        target_id: Identity of the declared place target, e.g.
            ``"sim:cab_1_left_group_main"``; an attested ``support_id`` must
            name it or a surface of it.
        object_id: Payload the declaration scopes to
            (``AttachedCollisionObject.object_id``); empty = whichever
            payload is carried.
        rskill_id: Dispatching skill, for attributability (HZ-0097-2).
        trace_id: OTel trace id, for attributability (HZ-0097-2).
        timeout_s: Backstop expiry window in seconds after ``stamp_ns``; capped
            at ``MAX_TIMEOUT_S``.
        stamp_ns: Dispatcher timestamp; with ``active`` this is the whole
            liveness key.
        active: ``False`` retracts the declaration.
        contact_force_threshold_n: Per-declaration contact-force bound
            (ADR-0100); ``0.0`` = no force gate. The kernel caps a positive
            bound at ``SafetyEnvelope.contact_force_threshold_n``; a task
            can lower the robot ceiling, never raise it.
        region: Producer-measured bounded region of the target (ADR-0097's
            2026-08-14 amendment); ``None`` = no approach allowance
            (pre-amendment margins). Dies with the declaration.
        search_box: Optional gravity-aligned box (in the voxel grid's base
            frame) naming the surface a place may use: a hint only. The real
            place producer measures the support directly under the carried
            payload with or without it; when set, it refuses a measured patch
            whose centre lies outside the box. The reasoner grounds it from an
            optional ``PlaceTargetRef`` (a lifted detection or a recalled memory
            node, padded); dispatch passes it through unchanged. It never arms
            anything — the allowance is always the producer-measured ``region``.
            ``geometry`` must be empty.
        destination_query: Optional class the destination belongs to (a plate, a
            bowl; issue #418), with role ``DESTINATION``. The tracker grounds it; it
            arms nothing. A shelf slot is a declared ``PlaceZone``
            instead, named by ``target_id`` ``zone:<name>``.

    Example:
        >>> declaration = PlaceDeclaration(
        ...     target_id="sim:cab_1_left_group_main",
        ...     rskill_id="openral/pi05-robocasa",
        ...     timeout_s=60.0,
        ...     stamp_ns=1_000_000_000,
        ... )
        >>> declaration.is_live(now_ns=31_000_000_000)
        True
        >>> declaration.is_live(now_ns=91_000_000_000)
        False
    """

    model_config = ConfigDict(extra="forbid")

    #: Ceiling on ``timeout_s``. The hazard the backstop bounds is a
    #: declaration outliving *its own goal execution*, so the ceiling is set at
    #: goal scale, not mission scale: strictly above the largest
    #: ``latency_budget.max_execution_s`` any in-tree rSkill manifest declares
    #: (420 s, ``rskills/lingbot-va-galaxea-a1-fruit-placement``), so no
    #: legitimate goal can have its declaration expired early by the cap, and
    #: far below anything that would span a mission.
    MAX_TIMEOUT_S: ClassVar[float] = 600.0

    #: Ceiling on ``contact_force_threshold_n`` (ADR-0100). A threshold is a
    #: bound on permitted contact, so an absurd one is not merely useless — it
    #: reads as a gate that is armed while being unreachable in practice. The
    #: value is ISO/TS 15066 Table A.2's quasi-static limit for hands and
    #: fingers (140 N), which is the most permissive body region in the table
    #: and therefore the highest number any place declaration could honestly
    #: justify. Mirrored in the kernel as ``kMaxContactForceThresholdN``: one
    #: bound declared on both sides of the wire, so a schema-valid declaration
    #: can never overflow the kernel.
    MAX_CONTACT_FORCE_THRESHOLD_N: ClassVar[float] = 140.0

    target_id: str = ""
    object_id: str = ""
    rskill_id: str = ""
    trace_id: str = ""
    invocation_id: str = Field(default="", pattern=r"^(?:[0-9a-f]{32})?$")
    timeout_s: float = Field(gt=0.0)
    stamp_ns: int = Field(ge=0)
    active: bool = True
    region: PlaceRegion | None = None
    contact_force_threshold_n: float = 0.0
    search_box: PlaceRegion | None = None
    destination_query: ObjectQuery | None = None

    @model_validator(mode="after")
    def _validate_declaration(self) -> PlaceDeclaration:
        if self.timeout_s > self.MAX_TIMEOUT_S:
            raise ValueError(
                f"PlaceDeclaration.timeout_s {self.timeout_s!r} exceeds the "
                f"{self.MAX_TIMEOUT_S} s backstop ceiling."
            )
        if (
            self.destination_query is not None
            and self.destination_query.role is not ObjectRole.DESTINATION
        ):
            raise ValueError("PlaceDeclaration.destination_query must have role 'destination'.")
        if self.active and not self.target_id:
            raise ValueError("An active PlaceDeclaration must name a target_id.")
        if self.search_box is not None and self.search_box.geometry:
            raise ValueError(
                "PlaceDeclaration.search_box.geometry must be empty; a search box is only "
                "the box the place producer measures the support surface in."
            )
        if not math.isfinite(self.contact_force_threshold_n):
            raise ValueError(
                "PlaceDeclaration.contact_force_threshold_n must be finite; "
                f"got {self.contact_force_threshold_n!r}."
            )
        if self.contact_force_threshold_n > self.MAX_CONTACT_FORCE_THRESHOLD_N:
            raise ValueError(
                f"PlaceDeclaration.contact_force_threshold_n "
                f"{self.contact_force_threshold_n!r} exceeds the "
                f"{self.MAX_CONTACT_FORCE_THRESHOLD_N} N ceiling."
            )
        return self

    def is_live(self, *, now_ns: int) -> bool:
        """Is this declaration still in force at ``now_ns``?

        Fails toward dead: a retracted declaration, one past its backstop, and
        one stamped in the future (a clock that jumped, which is not evidence
        of anything) are all dead. A dead declaration permits no place-witness
        attestation, which is the pre-ADR-0097 behaviour.

        **Clock-domain contract.** ``now_ns`` and ``stamp_ns`` must be
        readings of the *same* clock, and that clock is the publishing graph's
        ROS clock: the dispatching rSkill runner stamps the declaration from
        ``node.get_clock().now()``, the evidence producer re-stamps its
        publications from the same clock, and the safety kernel compares against
        its own. Under ``use_sim_time`` that domain is **simulator** time, whose
        readings are small (order 1e9 ns) where wall time is order 1.79e18 ns.
        A consumer that has no such reading of its own must use the newest stamp
        observed on the message stream carrying the declaration — never
        ``time.time_ns``, which reports a wall epoch that puts every sim-stamped
        declaration ~57 years past its backstop and silently kills it.

        Args:
            now_ns: Consumer's current time, same clock as ``stamp_ns`` — see
                the clock-domain contract above.

        Returns:
            ``True`` only while the declaration is active and inside its
            backstop window.
        """
        if not self.active:
            return False
        elapsed_ns = now_ns - self.stamp_ns
        return 0 <= elapsed_ns <= int(self.timeout_s * 1e9)

    @classmethod
    def from_idl(cls, msg: object) -> Self:
        """Decode the duck-typed OpenRAL ROS IDL message without importing ROS."""
        return cls(
            target_id=str(msg.target_id),  # type: ignore[attr-defined]
            object_id=str(msg.object_id),  # type: ignore[attr-defined]
            rskill_id=str(msg.rskill_id),  # type: ignore[attr-defined]
            trace_id=str(msg.trace_id),  # type: ignore[attr-defined]
            invocation_id=str(getattr(msg, "invocation_id", "")),
            timeout_s=float(msg.timeout_s),  # type: ignore[attr-defined]
            stamp_ns=int(msg.stamp_ns),  # type: ignore[attr-defined]
            active=bool(msg.active),  # type: ignore[attr-defined]
            contact_force_threshold_n=float(getattr(msg, "contact_force_threshold_n", 0.0)),
            region=(
                PlaceRegion.from_idl(msg.region)  # type: ignore[attr-defined]
                if bool(getattr(msg, "region_valid", False))
                else None
            ),
            search_box=(
                PlaceRegion.from_idl(msg.search_box)  # type: ignore[attr-defined]
                if bool(getattr(msg, "search_box_valid", False))
                else None
            ),
            destination_query=(
                ObjectQuery.from_idl(msg.destination_query)  # type: ignore[attr-defined]
                if bool(getattr(msg, "destination_query_valid", False))
                else None
            ),
        )

    def fill_idl(
        self, msg: object, *, primitive_factory: Callable[[], object] | None = None
    ) -> None:
        """Populate a duck-typed OpenRAL ROS IDL message without importing ROS.

        Args:
            msg: A duck-typed ``openral_msgs/PlaceDeclaration`` to populate.
            primitive_factory: Forwarded to ``PlaceRegion.fill_idl``; needed
                only when the region carries the declared target's own geometry
                (ADR-0098). Dispatch never measures geometry, so its publication
                path never needs one.
        """
        msg.target_id = self.target_id  # type: ignore[attr-defined]
        msg.object_id = self.object_id  # type: ignore[attr-defined]
        msg.rskill_id = self.rskill_id  # type: ignore[attr-defined]
        msg.trace_id = self.trace_id  # type: ignore[attr-defined]
        msg.invocation_id = self.invocation_id  # type: ignore[attr-defined]
        msg.timeout_s = float(self.timeout_s)  # type: ignore[attr-defined]
        msg.stamp_ns = int(self.stamp_ns)  # type: ignore[attr-defined]
        msg.active = bool(self.active)  # type: ignore[attr-defined]
        msg.contact_force_threshold_n = float(  # type: ignore[attr-defined]
            self.contact_force_threshold_n
        )
        msg.region_valid = self.region is not None  # type: ignore[attr-defined]
        if self.region is not None:
            self.region.fill_idl(
                msg.region,  # type: ignore[attr-defined]
                primitive_factory=primitive_factory,
            )
        # Never carries geometry (validated), so no primitive factory is needed.
        msg.search_box_valid = self.search_box is not None  # type: ignore[attr-defined]
        if self.search_box is not None:
            self.search_box.fill_idl(msg.search_box)  # type: ignore[attr-defined]
        msg.destination_query_valid = self.destination_query is not None  # type: ignore[attr-defined]
        if self.destination_query is not None:
            self.destination_query.fill_idl(msg.destination_query)  # type: ignore[attr-defined]


#: A place-zone name: lower-case words joined by ``_`` (``upper_slot_2``).
_ZONE_NAME = r"^[a-z0-9]+(?:_[a-z0-9]+)*$"


class PlaceZone(BaseModel):
    """A named place zone on fixed station furniture (a shelf slot), declared by the station.

    The destination of a prompt such as "put box x3 into upper slot 2" is a position on a
    fixed shelf, which an open-vocabulary detector cannot ground (unlike a plate, a tracked
    ``DESTINATION`` object). A station declares such positions here
    (``DeployScene.place_zones``); the rSkill runner names the one a goal's prompt names as its
    goal-scope ``PlaceDeclaration.target_id`` (``zone:<name>``, ``place_zone_for_prompt``) and
    the Layer-2 object tracker publishes ``region`` as the declaration's place region while a
    payload is held (``TrackerSession.place_region``). The zone arms nothing on its own.

    **A declared, not measured, region** — a deliberate exception to ADR-0097's
    producer-measured rule, sound only for furniture that does not move in the zone's frame.
    Safety-WG review, a hazard-log row and an ADR amendment are owed.

    **Two frames** (``region.frame_id``, checked against the robot by ``openral deploy``):

    * the robot base frame (the voxel grid's) — a fixed-base station only (``manipulator`` /
      ``bimanual``): on a moving base a base-frame box rides away from the furniture;
    * the robot's ``map_frame`` ("station mode", any embodiment whose deploy publishes that
      map — its SLAM or the platform's navigation —, e.g. one set per shelf an AMR docks at),
      gravity-aligned (a yaw-only quaternion; ``geometry.is_gravity_aligned``). The tracker
      re-expresses it in the grid frame through tf2 at the grid's ``source_stamp`` every
      publish (``rebase_box``, at most 0.5 deg of base tilt); no tf2 at that stamp, or more
      tilt, and the zone yields no region. The kernel still receives a grid-frame region and
      still refuses any other frame (``frame_mismatch``).

    Any other frame is refused by the deploy, ``odom_frame`` included (odometry drifts while
    the base drives). Schema-wise both are the same model. One zone names itself once: its
    name and aliases are distinct.

    Attributes:
        name: The zone's name, lower-case words joined by ``_`` (``upper_slot_2``).
        aliases: Other names a prompt may use (``upper_2``), same form.
        region: The zone's box in the robot base frame, or in its map frame (above);
            ``geometry`` empty, ``pose`` in ``region.frame_id``.

    Example:
        >>> zone = PlaceZone(
        ...     name="upper_slot_2",
        ...     aliases=("upper_2",),
        ...     region=PlaceRegion(
        ...         frame_id="openarm_base",
        ...         pose=Pose6D(
        ...             xyz=(0.527, 0.214, -0.178),
        ...             quat_xyzw=(0.0, 0.0, 0.0, 1.0),
        ...             frame_id="openarm_base",
        ...         ),
        ...         half_extents=(0.188, 0.062, 0.064),
        ...     ),
        ... )
        >>> zone.target_id
        'zone:upper_slot_2'
        >>> shelf = zone.model_copy(  # station mode: the same slot, fixed in the map
        ...     update={
        ...         "region": zone.region.model_copy(
        ...             update={
        ...                 "frame_id": "map",
        ...                 "pose": Pose6D(
        ...                     xyz=(4.2, -1.5, 0.62),
        ...                     quat_xyzw=(0.0, 0.0, 0.0, 1.0),
        ...                     frame_id="map",
        ...                 ),
        ...             }
        ...         )
        ...     }
        ... )
        >>> PlaceZone.model_validate_json(shelf.model_dump_json()) == shelf
        True
    """

    model_config = ConfigDict(extra="forbid")

    #: ``PlaceDeclaration.target_id`` prefix naming a declared zone.
    TARGET_PREFIX: ClassVar[str] = "zone:"

    name: Annotated[str, StringConstraints(pattern=_ZONE_NAME)]
    aliases: tuple[Annotated[str, StringConstraints(pattern=_ZONE_NAME)], ...] = ()
    region: PlaceRegion

    @model_validator(mode="after")
    def _validate_zone(self) -> Self:
        if self.region.geometry:
            raise ValueError(f"PlaceZone {self.name!r}: region.geometry must be empty.")
        # One zone names itself once: a repeated alias, or its own name as an alias, is a
        # typo (refused before aliases could repeat across zones, and still).
        names = (self.name, *self.aliases)
        if len(set(names)) != len(names):
            raise ValueError(
                f"PlaceZone {self.name!r}: its name and aliases repeat {_repeated(names)}."
            )
        # The tracker frame-checks `region.frame_id` only, and the IDL drops the pose's own
        # frame: a pose written in another frame would arm the box at the wrong place.
        if self.region.pose.frame_id != self.region.frame_id:
            raise ValueError(
                f"PlaceZone {self.name!r}: region.pose is in {self.region.pose.frame_id!r}, "
                f"not the region's {self.region.frame_id!r}."
            )
        return self

    @property
    def target_id(self) -> str:
        """The ``PlaceDeclaration.target_id`` naming this zone."""
        return f"{self.TARGET_PREFIX}{self.name}"


#: A navigation goal's off-plane tolerance (z, quaternion x/y) and unit-quaternion tolerance.
_PLANAR_TOL: Final = 1e-6
_UNIT_QUAT_TOL: Final = 1e-3


class NavGoal(BaseModel):
    """A named navigation goal a mobile robot drives to: a station of the cell (ADR-0133).

    Declared task knowledge, not a measured pose: the cell names where its stations are
    (the pose in front of a shelf, a charging spot) so Nav2 can drive there and the reasoner
    can pick one by name. It grants nothing; Nav2's costmaps and the kernel still check every
    motion, and a goal that cannot be planned fails in Nav2. Not a ``PlaceZone`` (a put-down
    box in the base frame).

    Attributes:
        name: The goal's name, lower-case words joined by ``_`` (``s6``, ``shelf_6``).
        aliases: Other names a prompt may use, same form.
        pose: Where the base goes and its heading (the yaw), in the robot's map frame
            (``RobotDescription.map_frame``, checked by the deploy), the frame Nav2 plans in.
            Planar: z = 0 and a unit yaw-only quaternion.
        description: What the station is, for the reasoner (``"in front of shelf 6"``).

    Example:
        >>> goal = NavGoal(
        ...     name="s6",
        ...     aliases=("shelf_6",),
        ...     pose=Pose6D(xyz=(0.0, 0.0, 0.0), quat_xyzw=(0.0, 0.0, 0.0, 1.0), frame_id="map"),
        ...     description="in front of shelf 6",
        ... )
        >>> goal.node_id
        'nav_goal:s6'
    """

    model_config = ConfigDict(extra="forbid")

    #: Spatial-memory ``node_id`` prefix of a declared goal.
    NODE_PREFIX: ClassVar[str] = "nav_goal:"

    name: Annotated[str, StringConstraints(pattern=_ZONE_NAME)]
    aliases: tuple[Annotated[str, StringConstraints(pattern=_ZONE_NAME)], ...] = ()
    pose: Pose6D
    description: str | None = None

    @model_validator(mode="after")
    def _planar_pose_in_a_frame(self) -> Self:
        x, y, z, w = self.pose.quat_xyzw
        if not self.pose.frame_id:
            raise ValueError(f"NavGoal {self.name!r}: pose.frame_id is empty.")
        if not all(math.isfinite(v) for v in (*self.pose.xyz, x, y, z, w)):
            raise ValueError(f"NavGoal {self.name!r}: the pose is not finite.")
        if max(abs(self.pose.xyz[2]), abs(x), abs(y)) > _PLANAR_TOL:
            raise ValueError(
                f"NavGoal {self.name!r}: a navigation goal is planar (z = 0, yaw only); got "
                f"xyz {self.pose.xyz} quat_xyzw {self.pose.quat_xyzw}."
            )
        if abs(math.hypot(z, w) - 1.0) > _UNIT_QUAT_TOL:
            raise ValueError(f"NavGoal {self.name!r}: quat_xyzw is not a unit quaternion.")
        return self

    @property
    def node_id(self) -> str:
        """The spatial-memory ``PLACE`` node this goal is seeded as."""
        return f"{self.NODE_PREFIX}{self.name}"


def repeated_nav_goal_names(goals: Sequence[NavGoal]) -> list[str]:
    """Names or aliases used by more than one goal (or twice by one), sorted.

    Example:
        >>> pose = Pose6D(xyz=(0, 0, 0), quat_xyzw=(0, 0, 0, 1), frame_id="map")
        >>> repeated_nav_goal_names([NavGoal(name="s1", pose=pose), NavGoal(name="s1", pose=pose)])
        ['s1']
    """
    return _repeated(n for g in goals for n in (g.name, *g.aliases))


def place_zone_for_prompt(prompt: str, zones: Sequence[PlaceZone]) -> PlaceZone | None:
    """The one declared zone a prompt names, or ``None`` (fail closed).

    Deterministic: the prompt is lower-cased with every non-alphanumeric run read as ``_``
    ("upper slot 2" → ``upper_slot_2``), and a zone matches when its name or an alias occurs
    in it as whole words. No zone, or several different ones, named → ``None``: the goal
    then arms no zone, never "any declared zone".

    Example:
        >>> zone = PlaceZone.model_validate(
        ...     {
        ...         "name": "upper_slot_2",
        ...         "region": {
        ...             "frame_id": "openarm_base",
        ...             "pose": {
        ...                 "xyz": [0.5, 0.2, -0.2],
        ...                 "quat_xyzw": [0, 0, 0, 1],
        ...                 "frame_id": "openarm_base",
        ...             },
        ...             "half_extents": [0.1, 0.06, 0.06],
        ...         },
        ...     }
        ... )
        >>> place_zone_for_prompt("Restock box x3 into upper slot 2", [zone]).name
        'upper_slot_2'
        >>> place_zone_for_prompt("restock box x3 into upper slot 20", [zone]) is None
        True
    """
    text = "_" + re.sub(r"[^a-z0-9]+", "_", prompt.lower()).strip("_") + "_"
    named = [z for z in zones if any(f"_{n}_" in text for n in (z.name, *z.aliases))]
    return named[0] if len(named) == 1 else None


class GraspDeclaration(BaseModel):
    """Dispatch's typed statement that a grasp phase is active for a target.

    Field-for-field the grasp mirror of ``PlaceDeclaration`` (real
    pick-and-place design §2.1; ADR draft "Declaration-scoped grasp-target
    contact for gripper finger links" in
    ``docs/reference/real-pick-place-adr-drafts.md``): dispatch names the
    target and the gripper contact links, the attachment evidence producer
    measures the target's oriented ``region``, and the safety kernel bounds
    the exemption. On its own it exempts nothing — dispatch never supplies a
    region (the rSkill runner strips one) and ``region is None`` means no
    exemption. Scoped to one goal execution; dies on retraction, goal
    end/cancel, E-stop, or ``timeout_s`` after ``stamp_ns``.

    The caps ``MAX_TIMEOUT_S`` / ``MAX_HALF_EXTENT_M`` / ``MAX_VOLUME_M3`` are
    **Safety-WG placeholders** from the ADR draft, not ratified bounds; they
    sit far below ``PlaceRegion``'s own caps because a grasp region names one
    graspable object, not a receptacle. ``region.geometry`` must be empty in
    v1.

    Attributes:
        target_id: Identity of the declared grasp target, e.g.
            ``"cell:pick_box"``. Required while ``active``.
        object_id: Payload identity the grasp produces once attached
            (``AttachedCollisionObject.object_id``); empty = discovered at
            attach time.
        contact_links: Gripper links the declaration names, e.g.
            ``("openarm_left_finger_pair",)``. Non-empty while ``active``. A
            consumer intersects these with its own launch-derived allowlist.
        rskill_id: Dispatching skill, for attributability (HZ-0115-2).
        trace_id: OTel trace id, for attributability (HZ-0115-2).
        timeout_s: Backstop expiry window in seconds after ``stamp_ns``; capped
            at ``MAX_TIMEOUT_S``.
        stamp_ns: Dispatcher timestamp; with ``active`` this is the whole
            liveness key.
        active: ``False`` retracts the declaration.
        region: Producer-measured oriented box around the target; ``None`` =
            no exemption. Dies with the declaration.
        search_box: Optional box (in the voxel grid's base frame, or a fixed
            tf2 frame such as ``odom`` / ``map`` that the producer re-expresses
            in the grid frame every tick, so a scene's box stays put while a
            mobile base moves) the target
            producer searches the occupancy map in for a seed: a search hint only,
            with no support semantics — the producer measures the support layer
            from the voxel map itself (the box is padded so that layer lies inside
            it). It only *seeds* perception and never arms anything:
            the exemption is always the measured ``region``. The reasoner grounds
            it from a named ``GraspTargetRef`` (the generic path); unlike
            ``region`` a direct-dispatch scene may also supply it; dispatch passes
            it through unchanged. ``None`` = no search, so the producer never
            measures a region. **Pending deprecation (issue #418):** a scene
            setting it gets a ``FutureWarning`` from ``DeployScene.from_yaml``
            (OpenRAL's own producers set it on every goal and do not warn).
            ``target_queries`` grounded by the Layer-2 tracker replace it, but it
            stays the only input of the HAL grasp-target leg while
            ``DeployRuntime.object_tracking`` is ``off`` (the posture ``deploy
            run`` allows), and, unless sim ground truth, it seeds the tracker's
            TARGET query. It is removed only after #418
            phase 5, with an on-disk ``schema_version`` bump and a migrator.
        workspace_box: Optional manipulation workspace (issue #349,
            ``docs/reference/manipulation-workspace-contact.md``) in the voxel
            grid's base frame, or a fixed tf2 frame like ``search_box`` (the
            confirmed ``workspace_region`` is always in the grid's frame) — the
            box the task works in (the source tote's
            interior for a pick). Like ``search_box`` a scene may *declare* it and
            dispatch passes it through unchanged; it arms nothing on its own.
            Capped by ``MAX_WORKSPACE_HALF_EXTENT_M`` / ``MAX_WORKSPACE_VOLUME_M3``;
            ``geometry`` must be empty. ``None`` = no workspace.
        workspace_region: The producer-*confirmed* workspace: ``workspace_box``
            itself (never grown), stamped with the ``source_stamp`` of the fresh
            voxel grid that confirmed it holds occupied cells. Producer-supplied
            only, exactly like ``region`` — a scene can never supply it
            (``DeployScene._reject_scene_supplied_place_region``) and the rSkill
            runner strips it. With the kernel's ``workspace_contact_enabled`` the
            robot's hand links may touch occupied cells centred inside it while
            the hand is slow. ``None`` = no workspace contact.
        target_queries: The classes the prompt names (issue #418), at most
            ``MAX_TARGET_QUERIES``, each with role ``TARGET`` or ``CONTEXT``. The
            Layer-2 tracker grounds every instance of each class; they arm nothing.
            Side by side with ``search_box``, which is pending deprecation.

    Example:
        >>> declaration = GraspDeclaration(
        ...     target_id="cell:pick_box",
        ...     contact_links=("openarm_left_finger_pair",),
        ...     timeout_s=70.0,
        ...     stamp_ns=1_000_000_000,
        ... )
        >>> declaration.is_live(now_ns=31_000_000_000)
        True
        >>> declaration.is_live(now_ns=72_000_000_000)
        False
    """

    model_config = ConfigDict(extra="forbid")

    #: Ceiling on ``timeout_s`` (Safety-WG placeholder): a grasp is one phase
    #: of a goal, not the goal.
    MAX_TIMEOUT_S: ClassVar[float] = 120.0
    #: Seconds a goal-built declaration outlives its goal's budget (the reasoner's patience,
    #: the runner's resolved execution budget) before the backstop expires it.
    TIMEOUT_MARGIN_S: ClassVar[float] = 10.0
    #: Ceiling on one region half-extent (Safety-WG placeholder).
    MAX_HALF_EXTENT_M: ClassVar[float] = 0.20
    #: Ceiling on the region volume (Safety-WG placeholder).
    MAX_VOLUME_M3: ClassVar[float] = 0.03
    #: Ceiling on one workspace half-extent (Safety-WG placeholder, #349): one
    #: tote interior or shelf slot, not a room. Mirrored by the kernel.
    MAX_WORKSPACE_HALF_EXTENT_M: ClassVar[float] = 0.50
    #: Ceiling on the workspace volume (Safety-WG placeholder, #349).
    MAX_WORKSPACE_VOLUME_M3: ClassVar[float] = 0.25
    #: Ceiling on ``target_queries`` (issue #418).
    MAX_TARGET_QUERIES: ClassVar[int] = 8

    target_id: str = ""
    object_id: str = ""
    contact_links: tuple[str, ...] = ()
    rskill_id: str = ""
    trace_id: str = ""
    invocation_id: str = Field(default="", pattern=r"^(?:[0-9a-f]{32})?$")
    timeout_s: float = Field(gt=0.0)
    stamp_ns: int = Field(ge=0)
    active: bool = True
    region: PlaceRegion | None = None
    search_box: PlaceRegion | None = None
    workspace_box: PlaceRegion | None = None
    workspace_region: PlaceRegion | None = None
    target_queries: tuple[ObjectQuery, ...] = Field(default=(), max_length=MAX_TARGET_QUERIES)

    @model_validator(mode="after")
    def _validate_declaration(self) -> GraspDeclaration:
        if self.timeout_s > self.MAX_TIMEOUT_S:
            raise ValueError(
                f"GraspDeclaration.timeout_s {self.timeout_s!r} exceeds the "
                f"{self.MAX_TIMEOUT_S} s backstop ceiling."
            )
        if self.active and not self.target_id:
            raise ValueError("An active GraspDeclaration must name a target_id.")
        if self.active and not self.contact_links:
            raise ValueError("An active GraspDeclaration must name its gripper contact_links.")
        if any(not link for link in self.contact_links):
            raise ValueError("GraspDeclaration.contact_links may not contain an empty name.")
        if any(query.role is ObjectRole.DESTINATION for query in self.target_queries):
            raise ValueError(
                "GraspDeclaration.target_queries may not name a destination; that is "
                "PlaceDeclaration.destination_query."
            )
        if self.search_box is not None and self.search_box.geometry:
            raise ValueError(
                "GraspDeclaration.search_box.geometry must be empty; a search box is only "
                "the oriented box the target producer looks for a seed in."
            )
        self._check_workspace_boxes()
        if self.region is not None:
            if self.region.geometry:
                raise ValueError(
                    "GraspDeclaration.region.geometry must be empty in v1; a grasp region is "
                    "the measured oriented box only."
                )
            for axis, value in zip("xyz", self.region.half_extents, strict=True):
                if value > self.MAX_HALF_EXTENT_M:
                    raise ValueError(
                        f"GraspDeclaration region half-extent {axis}={value!r} exceeds the "
                        f"{self.MAX_HALF_EXTENT_M} m bound; a grasp region names one object."
                    )
            if self.region.volume_m3() > self.MAX_VOLUME_M3:
                raise ValueError(
                    f"GraspDeclaration region volume {self.region.volume_m3()!r} m^3 exceeds "
                    f"the {self.MAX_VOLUME_M3} m^3 bound."
                )
        return self

    def _check_workspace_boxes(self) -> None:
        """``workspace_box`` / ``workspace_region``: an oriented box within the workspace caps."""
        for name in ("workspace_box", "workspace_region"):
            box: PlaceRegion | None = getattr(self, name)
            if box is None:
                continue
            if box.geometry:
                raise ValueError(
                    f"GraspDeclaration.{name}.geometry must be empty; a workspace is an "
                    "oriented box only."
                )
            for axis, value in zip("xyz", box.half_extents, strict=True):
                if value > self.MAX_WORKSPACE_HALF_EXTENT_M:
                    raise ValueError(
                        f"GraspDeclaration {name} half-extent {axis}={value!r} exceeds the "
                        f"{self.MAX_WORKSPACE_HALF_EXTENT_M} m bound; a workspace is one tote "
                        "or shelf slot."
                    )
            if box.volume_m3() > self.MAX_WORKSPACE_VOLUME_M3:
                raise ValueError(
                    f"GraspDeclaration {name} volume {box.volume_m3()!r} m^3 exceeds the "
                    f"{self.MAX_WORKSPACE_VOLUME_M3} m^3 bound."
                )

    def is_live(self, *, now_ns: int) -> bool:
        """Is this declaration still in force at ``now_ns``?

        Same rule and same clock-domain contract as
        ``PlaceDeclaration.is_live``: ``now_ns`` must be a reading of the
        publishing graph's ROS clock (simulator time under ``use_sim_time``),
        or the newest stamp on the stream that carried the declaration — never
        ``time.time_ns``. Retracted, expired and future-stamped declarations
        are all dead; a dead declaration exempts nothing.

        Args:
            now_ns: Consumer's current time, same clock as ``stamp_ns``.

        Returns:
            ``True`` only while the declaration is active and inside its
            backstop window.
        """
        if not self.active:
            return False
        elapsed_ns = now_ns - self.stamp_ns
        return 0 <= elapsed_ns <= int(self.timeout_s * 1e9)

    @classmethod
    def from_idl(cls, msg: object) -> Self:
        """Decode the duck-typed OpenRAL ROS IDL message without importing ROS."""
        return cls(
            target_id=str(msg.target_id),  # type: ignore[attr-defined]
            object_id=str(msg.object_id),  # type: ignore[attr-defined]
            contact_links=tuple(str(link) for link in msg.contact_links),  # type: ignore[attr-defined]
            rskill_id=str(msg.rskill_id),  # type: ignore[attr-defined]
            trace_id=str(msg.trace_id),  # type: ignore[attr-defined]
            invocation_id=str(getattr(msg, "invocation_id", "")),
            timeout_s=float(msg.timeout_s),  # type: ignore[attr-defined]
            stamp_ns=int(msg.stamp_ns),  # type: ignore[attr-defined]
            active=bool(msg.active),  # type: ignore[attr-defined]
            region=(
                PlaceRegion.from_idl(msg.region)  # type: ignore[attr-defined]
                if bool(getattr(msg, "region_valid", False))
                else None
            ),
            search_box=(
                PlaceRegion.from_idl(msg.search_box)  # type: ignore[attr-defined]
                if bool(getattr(msg, "search_box_valid", False))
                else None
            ),
            workspace_box=(
                PlaceRegion.from_idl(msg.workspace_box)  # type: ignore[attr-defined]
                if bool(getattr(msg, "workspace_box_valid", False))
                else None
            ),
            workspace_region=(
                PlaceRegion.from_idl(msg.workspace_region)  # type: ignore[attr-defined]
                if bool(getattr(msg, "workspace_region_valid", False))
                else None
            ),
            target_queries=tuple(
                ObjectQuery.from_idl(item) for item in getattr(msg, "target_queries", ())
            ),
        )

    def fill_idl(self, msg: object, *, query_factory: Callable[[], object] | None = None) -> None:
        """Populate a duck-typed ``openral_msgs/GraspDeclaration`` without importing ROS.

        A grasp region never carries geometry (v1), so no primitive factory is
        needed.

        Args:
            msg: A duck-typed ``openral_msgs/GraspDeclaration`` to populate.
            query_factory: Builds one empty ``ObjectQuery`` message. Required only
                when ``target_queries`` is non-empty.

        Raises:
            ROSConfigError: ``target_queries`` is non-empty and no ``query_factory``
                was given; dropping them would read as a prompt that named nothing.
        """
        if self.target_queries and query_factory is None:
            raise ROSConfigError(
                f"GraspDeclaration {self.target_id!r} carries {len(self.target_queries)} "
                "target_queries but fill_idl was given no query_factory to encode them."
            )
        msg.target_queries = []  # type: ignore[attr-defined]
        for query in self.target_queries:
            item = query_factory()  # type: ignore[misc]  # reason: guarded above
            query.fill_idl(item)
            msg.target_queries.append(item)  # type: ignore[attr-defined]
        msg.target_id = self.target_id  # type: ignore[attr-defined]
        msg.object_id = self.object_id  # type: ignore[attr-defined]
        msg.contact_links = list(self.contact_links)  # type: ignore[attr-defined]
        msg.rskill_id = self.rskill_id  # type: ignore[attr-defined]
        msg.trace_id = self.trace_id  # type: ignore[attr-defined]
        msg.invocation_id = self.invocation_id  # type: ignore[attr-defined]
        msg.timeout_s = float(self.timeout_s)  # type: ignore[attr-defined]
        msg.stamp_ns = int(self.stamp_ns)  # type: ignore[attr-defined]
        msg.active = bool(self.active)  # type: ignore[attr-defined]
        msg.region_valid = self.region is not None  # type: ignore[attr-defined]
        if self.region is not None:
            self.region.fill_idl(msg.region)  # type: ignore[attr-defined]
        msg.search_box_valid = self.search_box is not None  # type: ignore[attr-defined]
        if self.search_box is not None:
            self.search_box.fill_idl(msg.search_box)  # type: ignore[attr-defined]
        msg.workspace_box_valid = self.workspace_box is not None  # type: ignore[attr-defined]
        if self.workspace_box is not None:
            self.workspace_box.fill_idl(msg.workspace_box)  # type: ignore[attr-defined]
        msg.workspace_region_valid = self.workspace_region is not None  # type: ignore[attr-defined]
        if self.workspace_region is not None:
            self.workspace_region.fill_idl(msg.workspace_region)  # type: ignore[attr-defined]


class SupportContactWitness(BaseModel):
    """Bounded attestation that a payload rests on a named support surface.

    Attachment says what the robot is carrying; it does not say the payload
    is free of its environment (ADR-0092 D6). A grasped baguette still lies
    on the counter while the gripper closes, and the safety kernel correctly
    sees that as a payload-vs-world penetration. This witness is World
    State's statement that one specific contact is legitimate — the kernel
    exempts nothing else. Absent witness, absent exemption: the kernel stops.

    Geometry is expressed in the **attached object's own frame**,
    deliberately not the base frame and not voxel indices: indices
    decorrelate as a mobile base drives and the occupancy lattice re-phases
    underneath the robot, while the physical contact persists — the object
    frame moves with the payload, so the attested plane keeps naming the
    same physical support face.

    ``max_penetration_m`` is a **physical** depth. A 25 mm occupancy lattice
    reads a 1 mm physical contact as up to ~15 mm of penetration because the
    surface cell's cube overshoots the true surface; the kernel accounts for
    that discretisation separately and geometrically, so inflating this field
    to cover it would license real penetration.

    Attributes:
        support_id: Identity of the supporting environment surface.
        contact_point_in_object: A point on the support plane, object frame.
        contact_normal_in_object: Unit outward support normal in the object
            frame, pointing from the supporting solid toward the payload.
        patch_radius_m: Lateral radius of the supported patch about the contact
            point. Contact outside it is never exempt.
        max_penetration_m: Attested bound on the physical penetration depth.
        confidence: Witness confidence in ``[0, 1]``.
        evidence_kind: Source that measured the support contact. The MuJoCo
            producer attests ``SIM_GEOM_DISTANCE`` — a signed closest-distance
            probe, not the solver's contact list, which ``contype`` /
            ``conaffinity`` suppression can leave empty under a payload that is
            demonstrably resting on a surface.
        evidence_ref: Optional trace/contact reference.
        stamp_ns: Producer timestamp. With ``support_id`` this keys the safety
            kernel's re-arm check, so a witness that already died after
            separation stays dead until a genuinely new one is attested.

    Example:
        >>> witness = SupportContactWitness(
        ...     support_id="sim:counter_main",
        ...     contact_point_in_object=(0.0, 0.0, -0.025),
        ...     contact_normal_in_object=(0.0, 0.0, 1.0),
        ...     patch_radius_m=0.1,
        ...     max_penetration_m=0.00118,
        ...     confidence=1.0,
        ...     evidence_kind=AttachmentEvidenceKind.SIM_GEOM_DISTANCE,
        ...     stamp_ns=1,
        ... )
        >>> witness.patch_radius_m
        0.1
    """

    model_config = ConfigDict(extra="forbid")

    support_id: str = Field(min_length=1)
    contact_point_in_object: tuple[float, float, float]
    contact_normal_in_object: tuple[float, float, float]
    patch_radius_m: float = Field(gt=0.0)
    max_penetration_m: float = Field(ge=0.0)
    confidence: float = Field(ge=0.0, le=1.0)
    evidence_kind: AttachmentEvidenceKind
    evidence_ref: str | None = None
    stamp_ns: int = Field(ge=0)

    _UNIT_NORMAL_TOLERANCE: ClassVar[float] = 1e-6

    @model_validator(mode="after")
    def _validate_witness(self) -> SupportContactWitness:
        norm = math.sqrt(sum(component * component for component in self.contact_normal_in_object))
        if not math.isfinite(norm) or abs(norm - 1.0) > self._UNIT_NORMAL_TOLERANCE:
            raise ValueError(
                "SupportContactWitness.contact_normal_in_object must be a unit vector "
                f"(norm {norm!r})."
            )
        return self

    @classmethod
    def from_idl(cls, msg: object) -> Self:
        """Decode the duck-typed OpenRAL ROS IDL message without importing ROS."""
        point = msg.contact_point_in_object  # type: ignore[attr-defined]
        normal = msg.contact_normal_in_object  # type: ignore[attr-defined]
        return cls(
            support_id=str(msg.support_id),  # type: ignore[attr-defined]
            contact_point_in_object=(float(point.x), float(point.y), float(point.z)),
            contact_normal_in_object=(float(normal.x), float(normal.y), float(normal.z)),
            patch_radius_m=float(msg.patch_radius_m),  # type: ignore[attr-defined]
            max_penetration_m=float(msg.max_penetration_m),  # type: ignore[attr-defined]
            confidence=float(msg.confidence),  # type: ignore[attr-defined]
            evidence_kind=AttachmentEvidenceKind(str(msg.evidence_kind)),  # type: ignore[attr-defined]
            evidence_ref=str(msg.evidence_ref) or None,  # type: ignore[attr-defined]
            stamp_ns=int(msg.stamp_ns),  # type: ignore[attr-defined]
        )

    def fill_idl(self, msg: object) -> None:
        """Populate a duck-typed OpenRAL ROS IDL message without importing ROS."""
        msg.support_id = self.support_id  # type: ignore[attr-defined]
        point = msg.contact_point_in_object  # type: ignore[attr-defined]
        point.x, point.y, point.z = self.contact_point_in_object
        normal = msg.contact_normal_in_object  # type: ignore[attr-defined]
        normal.x, normal.y, normal.z = self.contact_normal_in_object
        msg.patch_radius_m = float(self.patch_radius_m)  # type: ignore[attr-defined]
        msg.max_penetration_m = float(self.max_penetration_m)  # type: ignore[attr-defined]
        msg.confidence = float(self.confidence)  # type: ignore[attr-defined]
        msg.evidence_kind = self.evidence_kind.value  # type: ignore[attr-defined]
        msg.evidence_ref = self.evidence_ref or ""  # type: ignore[attr-defined]
        msg.stamp_ns = int(self.stamp_ns)  # type: ignore[attr-defined]


class ContactForceWitness(BaseModel):
    """Bounded attestation of a MEASURED contact force on the declared target.

    The second observable on the place path (ADR-0100, Path C): force is what
    distinguishes "set down" from "crush" once position clearance hits zero.
    The gate this feeds only ever adds a refusal — never widens an ADR-0097
    allowance or moves a margin. ``magnitude_n`` is Newtons only when
    ``magnitude_calibrated`` (no published work validates MuJoCo contact
    force against real F/T measurements; FORGE arXiv:2408.04587 re-tunes on
    hardware); ``direction_in_object`` has no such caveat (arXiv:2602.14174).
    Absence of a witness is never evidence of no contact — ``contype``/
    ``conaffinity`` suppression can empty the solver's contact list under a
    payload demonstrably in contact.

    Attributes:
        target_id: Surface the measured contact is against; the gate arms
            only when this names the live declaration's target or a surface of it.
        direction_in_object: Unit contact-force direction in the attached
            object's frame (not base frame — decorrelates as a mobile base drives).
        magnitude_n: Contact force magnitude; Newtons only when
            ``magnitude_calibrated``, else an ignored uncalibrated number.
        magnitude_calibrated: ``False`` (default, uncalibrated) means the force gate does not arm.
        calibration_ref: Names the calibration ``magnitude_n`` was produced
            under; required when ``magnitude_calibrated``.
        confidence: Witness confidence in ``[0, 1]``.
        evidence_kind: Source that measured the force; the MuJoCo producer
            attests ``AttachmentEvidenceKind.SIM_CONTACT_FORCE``.
        evidence_ref: Optional trace / producer reference.
        stamp_ns: Producer timestamp; with ``target_id`` keys the kernel's re-arm check.

    Example:
        >>> witness = ContactForceWitness(
        ...     target_id="sim:cab_1_left_group_main",
        ...     direction_in_object=(0.0, 0.0, 1.0),
        ...     magnitude_n=4.5,
        ...     magnitude_calibrated=False,
        ...     confidence=1.0,
        ...     evidence_kind=AttachmentEvidenceKind.SIM_CONTACT_FORCE,
        ...     stamp_ns=1,
        ... )
        >>> witness.magnitude_calibrated
        False
    """

    model_config = ConfigDict(extra="forbid")

    target_id: str = Field(min_length=1)
    direction_in_object: tuple[float, float, float]
    magnitude_n: float = Field(ge=0.0)
    magnitude_calibrated: bool = False
    calibration_ref: str | None = None
    confidence: float = Field(ge=0.0, le=1.0)
    evidence_kind: AttachmentEvidenceKind
    evidence_ref: str | None = None
    stamp_ns: int = Field(ge=0)

    _UNIT_DIRECTION_TOLERANCE: ClassVar[float] = 1e-6

    @model_validator(mode="after")
    def _validate_witness(self) -> ContactForceWitness:
        norm = math.sqrt(sum(component * component for component in self.direction_in_object))
        if not math.isfinite(norm) or abs(norm - 1.0) > self._UNIT_DIRECTION_TOLERANCE:
            raise ValueError(
                f"ContactForceWitness.direction_in_object must be a unit vector (norm {norm!r})."
            )
        if not math.isfinite(self.magnitude_n):
            raise ValueError("ContactForceWitness.magnitude_n must be finite.")
        # A calibrated magnitude that cannot name its calibration is exactly the
        # claim CLAUDE.md 1.2 forbids: it asserts Newtons with no way to check
        # what produced them. Refuse it at the schema rather than let the kernel
        # decline it silently later.
        if self.magnitude_calibrated and not (self.calibration_ref or "").strip():
            raise ValueError(
                "ContactForceWitness.calibration_ref is required when magnitude_calibrated is true."
            )
        return self

    @classmethod
    def from_idl(cls, msg: object) -> Self:
        """Decode the duck-typed OpenRAL ROS IDL message without importing ROS."""
        direction = msg.direction_in_object  # type: ignore[attr-defined]
        return cls(
            target_id=str(msg.target_id),  # type: ignore[attr-defined]
            direction_in_object=(
                float(direction.x),
                float(direction.y),
                float(direction.z),
            ),
            magnitude_n=float(msg.magnitude_n),  # type: ignore[attr-defined]
            magnitude_calibrated=bool(msg.magnitude_calibrated),  # type: ignore[attr-defined]
            calibration_ref=str(msg.calibration_ref) or None,  # type: ignore[attr-defined]
            confidence=float(msg.confidence),  # type: ignore[attr-defined]
            evidence_kind=AttachmentEvidenceKind(str(msg.evidence_kind)),  # type: ignore[attr-defined]
            evidence_ref=str(msg.evidence_ref) or None,  # type: ignore[attr-defined]
            stamp_ns=int(msg.stamp_ns),  # type: ignore[attr-defined]
        )

    def fill_idl(self, msg: object) -> None:
        """Populate a duck-typed OpenRAL ROS IDL message without importing ROS."""
        msg.target_id = self.target_id  # type: ignore[attr-defined]
        direction = msg.direction_in_object  # type: ignore[attr-defined]
        direction.x, direction.y, direction.z = self.direction_in_object
        msg.magnitude_n = float(self.magnitude_n)  # type: ignore[attr-defined]
        msg.magnitude_calibrated = bool(self.magnitude_calibrated)  # type: ignore[attr-defined]
        msg.calibration_ref = self.calibration_ref or ""  # type: ignore[attr-defined]
        msg.confidence = float(self.confidence)  # type: ignore[attr-defined]
        msg.evidence_kind = self.evidence_kind.value  # type: ignore[attr-defined]
        msg.evidence_ref = self.evidence_ref or ""  # type: ignore[attr-defined]
        msg.stamp_ns = int(self.stamp_ns)  # type: ignore[attr-defined]


def _tight_geometry_from_idl(msg: object) -> TightCollisionGeometry | None:
    """Decode a duck-typed primitive's optional stage-2 refinement.

    ``None`` whenever the wire carries no usable refinement: the pre-#266
    message, every primitive whose sim geom lowered exactly and has nothing to
    refine, **and** anything malformed.

    Malformed **fails down**, and that is the whole design of this function.
    The kernel's ``ingest_attached_objects`` drops a refinement it cannot prove
    and keeps the payload as its box; if this raised instead, one bad producer
    message would keep the kernel running while killing the world-state
    subscriber callback that decodes the very same bytes
    (``openral_world_state_ros.lifecycle_node``,
    ``openral_hal.sim_sensor_bridge``). Two behaviours for one wire condition
    is the defect — not which of them is stricter.

    The refinement is dropped whole, never half-kept: the slabs and the hull
    are one containment chain, and half of one is not a bound. An over-budget
    or ragged hull drops the **vertices only** and keeps the slabs, which is
    stage 1 — the same thing the kernel does with it, and the same thing the
    producer emits for the same condition.
    """
    dop_lo = [float(value) for value in getattr(msg, "tight_dop_lo", ())]
    dop_hi = [float(value) for value in getattr(msg, "tight_dop_hi", ())]
    flat = [float(value) for value in getattr(msg, "tight_hull_vertices", ())]
    if len(dop_lo) != len(DOP_AXES) or len(dop_hi) != len(DOP_AXES):
        return None  # absent, or a half-filled pair of slab arrays
    if len(flat) % 3 != 0 or len(flat) // 3 > MAX_TIGHT_HULL_VERTICES:
        flat = []  # unusable hull; the slabs still bound the payload
    return TightCollisionGeometry(
        dop_lo_m=tuple(dop_lo),
        dop_hi_m=tuple(dop_hi),
        hull_vertices_m=tuple((flat[i], flat[i + 1], flat[i + 2]) for i in range(0, len(flat), 3)),
    )


#: ``AttachedCollisionPrimitive.geometry_source`` on the wire (``SOURCE_*``); an unknown code is
#: ``fallback``: nothing is exempted on a value the reader does not know.
_GEOMETRY_SOURCES: dict[int, Literal["fallback", "measured", "grown"]] = {
    0: "fallback",
    1: "measured",
    2: "grown",
}
_GEOMETRY_SOURCE_CODES: dict[str, int] = {v: k for k, v in _GEOMETRY_SOURCES.items()}


class AttachedCollisionPrimitive(BaseModel):
    """One bounded payload primitive positioned in its object frame.

    Attributes:
        shape: The convex primitive (capsule, sphere, or box).
        pose_in_object: Pose of the primitive in the owning object's frame.
        tight_geometry: Optional tighter convex geometry the safety kernel uses
            *in place of* ``shape`` in the payload-vs-world-voxel check — the
            same staged 26-DOP → exact-hull narrow phase a robot link gets from
            ``LinkCollisionGeometry.tight_geometry``, and the same containment
            rule: only valid on a ``BoxShape``, and only when it fits inside
            it. ``shape`` stays the broad-phase bound and the geometry every
            other check uses.

            ``None`` is not a defect — a sphere/box/capsule sim geom lowers
            *exactly* and has nothing to refine. It is only a mesh geom, whose
            lowering is its local AABB, that leaves a real gap: measured across
            the 2026-09-10 resolution A/B (424 samples, 4 scenes) a carried
            payload's box corners stand a median 50.78 mm proud of the mesh,
            2.3-3.9x the entire world-voxel quantisation term, and 97 % of
            15 mm-arm stops were payload-vs-world (issue #266).
        geometry_source: Where the geometry came from (issue #418, hazard OT-10): ``measured``
            (the tracked or single provisional object's own fitted geometry), ``grown`` (retired
            2026-11-02: the tracker no longer grows a payload; the code stays readable on the
            wire, nothing produces it) or ``fallback`` (the pinch volume, or boxes of
            candidates that may not be the held object; the default, and what a reader treats an
            unknown code as). Only measured and grown primitives can explain the payload's own
            cells to the exemption provider (a held object's own cells, sim only; ADR-0121).

    Example:
        >>> p = AttachedCollisionPrimitive(
        ...     shape=BoxShape(half_extents_m=(0.03, 0.03, 0.09)),
        ...     pose_in_object=Pose6D(
        ...         xyz=(0.0, 0.0, 0.0),
        ...         quat_xyzw=(0.0, 0.0, 0.0, 1.0),
        ...         frame_id="sim:obj_main",
        ...     ),
        ... )
        >>> p.tight_geometry is None
        True
        >>> p.geometry_source
        'fallback'
    """

    model_config = ConfigDict(extra="forbid")

    shape: CollisionShape
    pose_in_object: Pose6D
    tight_geometry: TightCollisionGeometry | None = None
    geometry_source: Literal["fallback", "measured", "grown"] = "fallback"

    @model_validator(mode="after")
    def _tight_geometry_fits_inside_the_box(self) -> Self:
        """Prove the refinement is inside the box, at the producer boundary."""
        if self.tight_geometry is not None:
            check_tight_geometry_fits_box(
                self.shape, self.tight_geometry, "attached collision primitive"
            )
        return self

    @classmethod
    def from_idl(cls, msg: object, *, object_id: str) -> Self:
        """Decode one duck-typed attached primitive without importing ROS."""
        dimensions = [float(value) for value in msg.shape_dimensions]  # type: ignore[attr-defined]
        shape_type = int(msg.shape_type)  # type: ignore[attr-defined]
        if shape_type == int(msg.SHAPE_SPHERE):  # type: ignore[attr-defined]
            if len(dimensions) != 1:
                raise ValueError("Attached sphere requires one shape dimension.")
            shape: CollisionShape = SphereShape(radius_m=dimensions[0])
        elif shape_type == int(msg.SHAPE_CAPSULE):  # type: ignore[attr-defined]
            if len(dimensions) != 2:  # noqa: PLR2004
                raise ValueError("Attached capsule requires two shape dimensions.")
            shape = CapsuleShape(radius_m=dimensions[0], length_m=dimensions[1])
        elif shape_type == int(msg.SHAPE_BOX):  # type: ignore[attr-defined]
            if len(dimensions) != 3:  # noqa: PLR2004
                raise ValueError("Attached box requires three shape dimensions.")
            shape = BoxShape(half_extents_m=(dimensions[0], dimensions[1], dimensions[2]))
        else:
            raise ValueError(f"Unknown attached collision shape type: {shape_type}")
        pose = msg.pose_in_object  # type: ignore[attr-defined]
        return cls(
            shape=shape,
            pose_in_object=Pose6D(
                xyz=(
                    float(pose.position.x),
                    float(pose.position.y),
                    float(pose.position.z),
                ),
                quat_xyzw=(
                    float(pose.orientation.x),
                    float(pose.orientation.y),
                    float(pose.orientation.z),
                    float(pose.orientation.w),
                ),
                frame_id=object_id,
            ),
            tight_geometry=_tight_geometry_from_idl(msg),
            geometry_source=_GEOMETRY_SOURCES.get(
                int(getattr(msg, "geometry_source", 0)), "fallback"
            ),
        )

    def fill_idl(self, msg: object) -> None:
        """Populate one duck-typed attached primitive without importing ROS.

        Args:
            msg: A duck-typed ``openral_msgs/AttachedCollisionPrimitive`` to
                populate in place.

        Raises:
            ROSConfigError: The primitive is none of the three shapes the IDL
                can carry.

        Fail-closed: an unrepresentable shape raises here rather than
        publishing ``shape_type=0`` (the IDL default, indistinguishable from
        "no shape"). Mirrors the fail-closed pattern in
        ``openral_cli.collision.collision_primitive_envelope`` and this
        class's own ``from_idl``, which already refuses an unknown
        ``shape_type``.
        """
        if isinstance(self.shape, SphereShape):
            msg.shape_type = msg.SHAPE_SPHERE  # type: ignore[attr-defined]
            msg.shape_dimensions = [float(self.shape.radius_m)]  # type: ignore[attr-defined]
        elif isinstance(self.shape, CapsuleShape):
            msg.shape_type = msg.SHAPE_CAPSULE  # type: ignore[attr-defined]
            msg.shape_dimensions = [  # type: ignore[attr-defined]
                float(self.shape.radius_m),
                float(self.shape.length_m),
            ]
        elif isinstance(self.shape, BoxShape):
            msg.shape_type = msg.SHAPE_BOX  # type: ignore[attr-defined]
            msg.shape_dimensions = [  # type: ignore[attr-defined]
                float(value) for value in self.shape.half_extents_m
            ]
        else:
            raise ROSConfigError(
                f"attached collision primitive {self.shape.shape!r} has no "
                "openral_msgs/AttachedCollisionPrimitive encoding. Add a SHAPE_* "
                "constant and a branch here (and in from_idl) before carrying it "
                "on a payload — it must never be published as an unset shape."
            )
        pose = msg.pose_in_object  # type: ignore[attr-defined]
        pose.position.x, pose.position.y, pose.position.z = self.pose_in_object.xyz
        (
            pose.orientation.x,
            pose.orientation.y,
            pose.orientation.z,
            pose.orientation.w,
        ) = self.pose_in_object.quat_xyzw
        msg.geometry_source = _GEOMETRY_SOURCE_CODES[self.geometry_source]  # type: ignore[attr-defined]
        tight = self.tight_geometry
        msg.tight_dop_lo = [] if tight is None else list(tight.dop_lo_m)  # type: ignore[attr-defined]
        msg.tight_dop_hi = [] if tight is None else list(tight.dop_hi_m)  # type: ignore[attr-defined]
        msg.tight_hull_vertices = (  # type: ignore[attr-defined]
            []
            if tight is None
            else [coordinate for vertex in tight.hull_vertices_m for coordinate in vertex]
        )


class AttachedCollisionObject(BaseModel):
    """Collision geometry rigidly attached to a robot link.

    The object is removed from world occupancy only when the same geometry is
    present here, so collision checking never loses the carried payload. The
    removal itself is the occupancy bridge's (``openral_octomap_bridge`` clears
    the payload's own cells out of ``/openral/world_voxels`` while it appears
    here); the kernel keeps checking the payload as robot geometry.

    Attributes:
        object_id: Stable perception/world identity.
        attach_link: Robot link that owns the link-relative pose.
        touch_links: Explicit robot links allowed to contact the object.
        primitives: Bounded collision geometry in the object frame.
        pose_in_link: Object pose whose ``frame_id`` equals ``attach_link``.
        mass_kg: Optional payload mass for real controller integration.
        center_of_mass_m: Optional payload CoG in the attached-object frame.
        inertia_kg_m2: Optional row-major 3x3 inertia matrix.
        confidence: Attachment confidence in ``[0, 1]``.
        evidence_kind: Source that confirmed the attachment.
        evidence_ref: Optional trace/contact/track reference.
        stamp_ns: Confirmation timestamp.
        contact_force: Optional attestation of a measured contact force on the
            declared place target (ADR-0100). ``None`` — the default, and what
            every producer that cannot measure force publishes — means the
            declaration-scoped force gate never arms and geometry decides
            alone. The gate it feeds only ever adds a refusal; it never
            licenses a contact the geometry refuses.
        support_contact: Optional attestation that this payload is in bounded
            support contact with a named environment surface (ADR-0092 D6).
            ``None`` — the honest value for any producer that cannot measure
            support contact, including the vision attachment producer — means
            the safety kernel exempts no payload-vs-world contact at all.
        epoch: Tracked-object epoch (issue #418): ``+1`` at every re-grounding after a
            release. With ``object_id`` it is the kernel's retirement key. ``0`` for
            every producer that does not track.
        geometry_revision: Revision of the bound geometry within one binding; the
            kernel unions revisions, so bound geometry only grows. ``0`` = first.
        released_by_link: ``None`` while the object is held. Set, the payload was let go
            by that robot link: ``attach_link`` is a link the robot never moves (its root)
            and ``pose_in_link`` the pose where it was released. The safety kernel then
            treats it as a frozen payload: never checked against the world, still an
            obstacle to every robot link, the releasing link and ``touch_links`` exempt
            against it only until the kernel measures them clear or its release timeout
            passes. The kernel refuses one on a link the robot moves.
    """

    model_config = ConfigDict(extra="forbid")

    object_id: str = Field(min_length=1)
    attach_link: str = Field(min_length=1)
    touch_links: list[str] = Field(min_length=1)
    primitives: list[AttachedCollisionPrimitive] = Field(min_length=1, max_length=16)
    pose_in_link: Pose6D
    mass_kg: float | None = Field(default=None, ge=0.0)
    center_of_mass_m: tuple[float, float, float] | None = None
    inertia_kg_m2: tuple[float, ...] | None = Field(default=None, min_length=9, max_length=9)
    confidence: float = Field(ge=0.0, le=1.0)
    evidence_kind: AttachmentEvidenceKind
    evidence_ref: str | None = None
    stamp_ns: int = Field(ge=0)
    support_contact: SupportContactWitness | None = None
    contact_force: ContactForceWitness | None = None
    epoch: int = Field(default=0, ge=0)
    geometry_revision: int = Field(default=0, ge=0)
    released_by_link: str | None = Field(default=None, min_length=1)

    @model_validator(mode="after")
    def _validate_attachment(self) -> AttachedCollisionObject:
        if self.released_by_link == self.attach_link:
            raise ValueError(
                "AttachedCollisionObject.released_by_link names the link that let the payload "
                "go; a released payload is attached to a link the robot never moves "
                f"({self.attach_link!r})."
            )
        if self.pose_in_link.frame_id != self.attach_link:
            raise ValueError(
                "AttachedCollisionObject.pose_in_link.frame_id must equal attach_link "
                f"({self.pose_in_link.frame_id!r} != {self.attach_link!r})."
            )
        if len(set(self.touch_links)) != len(self.touch_links):
            raise ValueError("AttachedCollisionObject.touch_links must be unique.")
        for primitive in self.primitives:
            if primitive.pose_in_object.frame_id != self.object_id:
                raise ValueError(
                    "AttachedCollisionPrimitive.pose_in_object.frame_id must equal "
                    f"object_id ({primitive.pose_in_object.frame_id!r} != {self.object_id!r})."
                )
        if self.mass_kg is None and (
            self.center_of_mass_m is not None or self.inertia_kg_m2 is not None
        ):
            raise ValueError("AttachedCollisionObject payload CoG/inertia requires mass_kg.")
        return self

    @classmethod
    def from_idl(cls, msg: object) -> Self:
        """Decode the duck-typed OpenRAL ROS IDL message without importing ROS."""
        center_of_mass = None
        if bool(msg.center_of_mass_valid):  # type: ignore[attr-defined]
            center = msg.center_of_mass_m  # type: ignore[attr-defined]
            center_of_mass = (float(center.x), float(center.y), float(center.z))
        inertia = (
            tuple(float(value) for value in msg.inertia_kg_m2)  # type: ignore[attr-defined]
            if bool(msg.inertia_valid)  # type: ignore[attr-defined]
            else None
        )
        pose = msg.pose_in_link  # type: ignore[attr-defined]
        attach_link = str(msg.attach_link)  # type: ignore[attr-defined]
        return cls(
            object_id=str(msg.object_id),  # type: ignore[attr-defined]
            attach_link=attach_link,
            touch_links=list(msg.touch_links),  # type: ignore[attr-defined]
            primitives=[
                AttachedCollisionPrimitive.from_idl(item, object_id=str(msg.object_id))  # type: ignore[attr-defined]
                for item in msg.primitives  # type: ignore[attr-defined]
            ],
            pose_in_link=Pose6D(
                xyz=(
                    float(pose.position.x),
                    float(pose.position.y),
                    float(pose.position.z),
                ),
                quat_xyzw=(
                    float(pose.orientation.x),
                    float(pose.orientation.y),
                    float(pose.orientation.z),
                    float(pose.orientation.w),
                ),
                frame_id=attach_link,
            ),
            mass_kg=(
                float(msg.mass_kg)  # type: ignore[attr-defined]
                if bool(msg.mass_valid)  # type: ignore[attr-defined]
                else None
            ),
            center_of_mass_m=center_of_mass,
            inertia_kg_m2=inertia,
            confidence=float(msg.confidence),  # type: ignore[attr-defined]
            evidence_kind=AttachmentEvidenceKind(str(msg.evidence_kind)),  # type: ignore[attr-defined]
            evidence_ref=str(msg.evidence_ref) or None,  # type: ignore[attr-defined]
            stamp_ns=int(msg.stamp_ns),  # type: ignore[attr-defined]
            contact_force=(
                ContactForceWitness.from_idl(msg.contact_force)  # type: ignore[attr-defined]
                if bool(getattr(msg, "contact_force_valid", False))
                else None
            ),
            support_contact=(
                SupportContactWitness.from_idl(msg.support_contact)  # type: ignore[attr-defined]
                if bool(msg.support_contact_valid)  # type: ignore[attr-defined]
                else None
            ),
            epoch=int(getattr(msg, "epoch", 0)),
            geometry_revision=int(getattr(msg, "geometry_revision", 0)),
            released_by_link=str(getattr(msg, "released_by_link", "")) or None,
        )

    def fill_idl(self, msg: object, *, primitive_factory: Callable[[], object]) -> None:
        """Populate a duck-typed OpenRAL ROS IDL message without importing ROS."""
        msg.object_id = self.object_id  # type: ignore[attr-defined]
        msg.attach_link = self.attach_link  # type: ignore[attr-defined]
        msg.touch_links = list(self.touch_links)  # type: ignore[attr-defined]
        msg.primitives = []  # type: ignore[attr-defined]
        for primitive in self.primitives:
            item = primitive_factory()
            primitive.fill_idl(item)
            msg.primitives.append(item)  # type: ignore[attr-defined]
        pose = msg.pose_in_link  # type: ignore[attr-defined]
        pose.position.x, pose.position.y, pose.position.z = self.pose_in_link.xyz
        (
            pose.orientation.x,
            pose.orientation.y,
            pose.orientation.z,
            pose.orientation.w,
        ) = self.pose_in_link.quat_xyzw
        msg.mass_valid = self.mass_kg is not None  # type: ignore[attr-defined]
        msg.mass_kg = float(self.mass_kg or 0.0)  # type: ignore[attr-defined]
        msg.center_of_mass_valid = self.center_of_mass_m is not None  # type: ignore[attr-defined]
        if self.center_of_mass_m is not None:
            center = msg.center_of_mass_m  # type: ignore[attr-defined]
            center.x, center.y, center.z = self.center_of_mass_m
        msg.inertia_valid = self.inertia_kg_m2 is not None  # type: ignore[attr-defined]
        msg.inertia_kg_m2 = (  # type: ignore[attr-defined]
            [float(value) for value in self.inertia_kg_m2]
            if self.inertia_kg_m2 is not None
            else [0.0] * 9
        )
        msg.confidence = float(self.confidence)  # type: ignore[attr-defined]
        msg.evidence_kind = self.evidence_kind.value  # type: ignore[attr-defined]
        msg.evidence_ref = self.evidence_ref or ""  # type: ignore[attr-defined]
        msg.stamp_ns = int(self.stamp_ns)  # type: ignore[attr-defined]
        msg.support_contact_valid = self.support_contact is not None  # type: ignore[attr-defined]
        if self.support_contact is not None:
            self.support_contact.fill_idl(msg.support_contact)  # type: ignore[attr-defined]
        msg.contact_force_valid = self.contact_force is not None  # type: ignore[attr-defined]
        if self.contact_force is not None:
            self.contact_force.fill_idl(msg.contact_force)  # type: ignore[attr-defined]
        msg.epoch = int(self.epoch)  # type: ignore[attr-defined]
        msg.geometry_revision = int(self.geometry_revision)  # type: ignore[attr-defined]
        msg.released_by_link = self.released_by_link or ""  # type: ignore[attr-defined]


class TrackStatus(StrEnum):
    """Lifecycle status of one ``TrackedObject`` (issue #418).

    Only ``CONFIRMED`` / ``OCCLUDED`` / ``BOUND`` tracks can ever be eligible for a
    kernel exemption; the kernel decides that, never this status alone.
    """

    TENTATIVE = "tentative"  # fitted, not yet map-confirmed
    CONFIRMED = "confirmed"  # camera fit + map confirmation within max age
    OCCLUDED = "occluded"  # no camera sees it; the map holds it
    SPLIT = "split"  # a foreign body inside its box; ineligible until a camera re-fit
    BOUND = "bound"  # attached to a hand
    RELEASED = "released"  # detached; settling; awaiting re-grounding
    LOST = "lost"  # the map refutes it and no camera re-finds it


class FitKind(StrEnum):
    """How a ``TrackedObject``'s containing geometry was fitted (issue #418)."""

    SILHOUETTE_CONE = "silhouette_cone"
    MULTI_VIEW_CONE = "multi_view_cone"
    PINCH_FALLBACK = "pinch_fallback"


def _pose_from_idl(pose: object, frame_id: str) -> Pose6D:
    """Decode a duck-typed ``geometry_msgs/Pose`` into a ``Pose6D`` in ``frame_id``."""
    p, q = pose.position, pose.orientation  # type: ignore[attr-defined]
    return Pose6D(
        xyz=(float(p.x), float(p.y), float(p.z)),
        quat_xyzw=(float(q.x), float(q.y), float(q.z), float(q.w)),
        frame_id=frame_id,
    )


class TrackedObject(BaseModel):
    """One object the Layer-2 tracker grounds, tracks, binds and releases (issue #418).

    Python proposes the geometry; the safety kernel re-verifies cover on its own grid
    and decides every exemption. ``box`` and ``tight`` are a *containing* fit of the
    object (never a hull of sampled surface points), under the grasp-region caps the
    kernel mirrors: ``GraspDeclaration.MAX_HALF_EXTENT_M`` / ``MAX_VOLUME_M3``, at
    most ``MAX_TIGHT_HULLS`` hulls of at most ``MAX_HULL_VERTICES`` vertices.

    Attributes:
        object_id: ``"trk:<n>"``, unique for the session, never reused.
        epoch: ``+1`` at every re-grounding after release; the kernel retires
            ``(object_id, epoch)``.
        label: Open-vocabulary label of the query that grounded it.
        role: Role of that query.
        declaration_key: ``"<GraspDeclaration.target_id>@<stamp_ns>"`` that grounded it.
        status: Track lifecycle status.
        box: Gravity-aligned box in the grid frame containing the fitted solid
            (+ half a cell). ``geometry`` must be empty.
        tight: Convex hull(s) of the same containing set, posed in ``box.frame_id``.
        fit_kind: How the containing set was fitted.
        support_z: Measured support top under the object (grid frame, m).
        support_ref: ``"static:<collider>"`` | ``"trk:<n>"`` | ``"map"``.
        floor_z: Highest support top ever seen under it + 1 cell: the clearing floor.
        visible_cells: Cells the camera's surface points fell in at the last fit.
        occupied_cells: Of those, cells occupied at the last confirmation.
        last_fit_stamp_ns: Depth-frame stamp of the last camera fit (source clock).
        last_confirmed_stamp_ns: Grid ``source_stamp`` of the last confirmation.
        bound_hand: Gripper joint while ``BOUND``.
        attach_link: Link the object is bound to while ``BOUND``.
        pose_in_link: Attach-time object pose, ``frame_id == attach_link``.
        identity_inferred: Re-associated after release/loss by proximity, not continuity.
        provisional: The last fit was taken while the robot hid more of the object than the
            occluder band re-adds (A4 not held), so ``box`` / ``tight`` may under-contain it.
            Such geometry may only shrink what is exempted or cleared (K2 exemption,
            octomap identity clearing); it never becomes payload geometry. Cleared by the
            first fit with the robot back inside the band.

    Example:
        >>> box = PlaceRegion(
        ...     frame_id="base",
        ...     pose=Pose6D(xyz=(0.07, -0.30, 0.05), quat_xyzw=(0, 0, 0, 1), frame_id="base"),
        ...     half_extents=(0.03, 0.03, 0.03),
        ... )
        >>> track = TrackedObject(
        ...     object_id="trk:1",
        ...     epoch=0,
        ...     label="orange",
        ...     role=ObjectRole.TARGET,
        ...     declaration_key="obj:orange_1@0",
        ...     status=TrackStatus.CONFIRMED,
        ...     box=box,
        ...     fit_kind=FitKind.SILHOUETTE_CONE,
        ...     support_z=0.02,
        ...     support_ref="map",
        ...     floor_z=0.035,
        ...     visible_cells=4,
        ...     occupied_cells=4,
        ...     last_fit_stamp_ns=1,
        ...     last_confirmed_stamp_ns=1,
        ... )
        >>> track.status.value
        'confirmed'
    """

    model_config = ConfigDict(extra="forbid")

    #: Hull caps the kernel mirrors (issue #418).
    MAX_TIGHT_HULLS: ClassVar[int] = 4
    MAX_HULL_VERTICES: ClassVar[int] = 64

    object_id: str = Field(min_length=1)
    epoch: int = Field(ge=0)
    label: str = Field(min_length=1)
    role: ObjectRole
    declaration_key: str
    status: TrackStatus
    box: PlaceRegion
    tight: tuple[AttachedCollisionPrimitive, ...] = Field(default=(), max_length=MAX_TIGHT_HULLS)
    fit_kind: FitKind
    support_z: float = Field(allow_inf_nan=False)
    support_ref: str
    floor_z: float = Field(allow_inf_nan=False)
    visible_cells: int = Field(ge=0)
    occupied_cells: int = Field(ge=0)
    last_fit_stamp_ns: int = Field(ge=0)
    last_confirmed_stamp_ns: int = Field(ge=0)
    bound_hand: str | None = None
    attach_link: str | None = None
    pose_in_link: Pose6D | None = None
    identity_inferred: bool = False
    provisional: bool = False

    @model_validator(mode="after")
    def _validate_track(self) -> TrackedObject:
        if self.box.geometry:
            raise ValueError("TrackedObject.box.geometry must be empty; hulls ride in `tight`.")
        if any(v > GraspDeclaration.MAX_HALF_EXTENT_M for v in self.box.half_extents):
            raise ValueError(
                f"TrackedObject.box half-extents {self.box.half_extents!r} exceed the "
                f"{GraspDeclaration.MAX_HALF_EXTENT_M} m grasp-region cap; one object."
            )
        if self.box.volume_m3() > GraspDeclaration.MAX_VOLUME_M3:
            raise ValueError(
                f"TrackedObject.box volume {self.box.volume_m3()!r} m^3 exceeds the "
                f"{GraspDeclaration.MAX_VOLUME_M3} m^3 grasp-region cap."
            )
        for hull in self.tight:
            if hull.pose_in_object.frame_id != self.box.frame_id:
                raise ValueError("TrackedObject.tight hulls are posed in box.frame_id.")
            tight = hull.tight_geometry
            if tight is not None and len(tight.hull_vertices_m) > self.MAX_HULL_VERTICES:
                raise ValueError(
                    f"TrackedObject.tight hull has {len(tight.hull_vertices_m)} vertices, "
                    f"past the kernel's {self.MAX_HULL_VERTICES}."
                )
        if self.floor_z < self.support_z:
            raise ValueError("TrackedObject.floor_z lies below support_z; the floor only rises.")
        if self.status is TrackStatus.BOUND and (
            not self.bound_hand or not self.attach_link or self.pose_in_link is None
        ):
            raise ValueError("A BOUND TrackedObject names bound_hand, attach_link, pose_in_link.")
        if self.pose_in_link is not None and self.pose_in_link.frame_id != self.attach_link:
            raise ValueError("TrackedObject.pose_in_link.frame_id must equal attach_link.")
        return self

    @classmethod
    def from_idl(cls, msg: object) -> Self:
        """Decode the duck-typed ``openral_msgs/TrackedObject`` without importing ROS."""
        attach_link = str(msg.attach_link)  # type: ignore[attr-defined]
        box = PlaceRegion.from_idl(msg.box)  # type: ignore[attr-defined]
        return cls(
            object_id=str(msg.object_id),  # type: ignore[attr-defined]
            epoch=int(msg.epoch),  # type: ignore[attr-defined]
            label=str(msg.label),  # type: ignore[attr-defined]
            role=ObjectRole(str(msg.role)),  # type: ignore[attr-defined]
            declaration_key=str(msg.declaration_key),  # type: ignore[attr-defined]
            status=TrackStatus(str(msg.status)),  # type: ignore[attr-defined]
            box=box,
            tight=tuple(
                AttachedCollisionPrimitive.from_idl(item, object_id=box.frame_id)
                for item in msg.tight  # type: ignore[attr-defined]
            ),
            fit_kind=FitKind(str(msg.fit_kind)),  # type: ignore[attr-defined]
            support_z=float(msg.support_z),  # type: ignore[attr-defined]
            support_ref=str(msg.support_ref),  # type: ignore[attr-defined]
            floor_z=float(msg.floor_z),  # type: ignore[attr-defined]
            visible_cells=int(msg.visible_cells),  # type: ignore[attr-defined]
            occupied_cells=int(msg.occupied_cells),  # type: ignore[attr-defined]
            last_fit_stamp_ns=int(msg.last_fit_stamp_ns),  # type: ignore[attr-defined]
            last_confirmed_stamp_ns=int(msg.last_confirmed_stamp_ns),  # type: ignore[attr-defined]
            bound_hand=str(msg.bound_hand) or None,  # type: ignore[attr-defined]
            attach_link=attach_link or None,
            pose_in_link=(
                _pose_from_idl(msg.pose_in_link, attach_link)  # type: ignore[attr-defined]
                if bool(msg.pose_in_link_valid)  # type: ignore[attr-defined]
                else None
            ),
            identity_inferred=bool(msg.identity_inferred),  # type: ignore[attr-defined]
            provisional=bool(msg.provisional),  # type: ignore[attr-defined]
        )

    def fill_idl(self, msg: object, *, primitive_factory: Callable[[], object]) -> None:
        """Populate a duck-typed ``openral_msgs/TrackedObject`` without importing ROS."""
        msg.object_id = self.object_id  # type: ignore[attr-defined]
        msg.epoch = int(self.epoch)  # type: ignore[attr-defined]
        msg.label = self.label  # type: ignore[attr-defined]
        msg.role = self.role.value  # type: ignore[attr-defined]
        msg.declaration_key = self.declaration_key  # type: ignore[attr-defined]
        msg.status = self.status.value  # type: ignore[attr-defined]
        self.box.fill_idl(msg.box)  # type: ignore[attr-defined]
        msg.tight = []  # type: ignore[attr-defined]
        for hull in self.tight:
            item = primitive_factory()
            hull.fill_idl(item)
            msg.tight.append(item)  # type: ignore[attr-defined]
        msg.fit_kind = self.fit_kind.value  # type: ignore[attr-defined]
        msg.support_z = float(self.support_z)  # type: ignore[attr-defined]
        msg.support_ref = self.support_ref  # type: ignore[attr-defined]
        msg.floor_z = float(self.floor_z)  # type: ignore[attr-defined]
        msg.visible_cells = int(self.visible_cells)  # type: ignore[attr-defined]
        msg.occupied_cells = int(self.occupied_cells)  # type: ignore[attr-defined]
        msg.last_fit_stamp_ns = int(self.last_fit_stamp_ns)  # type: ignore[attr-defined]
        msg.last_confirmed_stamp_ns = int(self.last_confirmed_stamp_ns)  # type: ignore[attr-defined]
        msg.bound_hand = self.bound_hand or ""  # type: ignore[attr-defined]
        msg.attach_link = self.attach_link or ""  # type: ignore[attr-defined]
        msg.pose_in_link_valid = self.pose_in_link is not None  # type: ignore[attr-defined]
        if self.pose_in_link is not None:
            pose = msg.pose_in_link  # type: ignore[attr-defined]
            pose.position.x, pose.position.y, pose.position.z = self.pose_in_link.xyz
            (
                pose.orientation.x,
                pose.orientation.y,
                pose.orientation.z,
                pose.orientation.w,
            ) = self.pose_in_link.quat_xyzw
        msg.identity_inferred = bool(self.identity_inferred)  # type: ignore[attr-defined]
        msg.provisional = bool(self.provisional)  # type: ignore[attr-defined]


class TrackedObjectSet(BaseModel):
    """The tracker's whole object set, one revision (issue #418).

    Published on ``/openral/tracked_objects`` and relayed on ``world_state_fast``. The
    kernel refuses the whole set on a frame mismatch, a cap breach, a non-monotone
    ``revision`` or a future stamp. ``schema_version`` is pinned because traces replay it.

    Attributes:
        schema_version: On-disk/wire schema version.
        frame_id: Must equal the voxel grid frame; every ``box`` is in it.
        stamp_ns: Producer stamp (source clock).
        revision: Strictly increasing per publisher.
        objects: At most ``MAX_OBJECTS`` tracks, one per ``object_id``.

    Example:
        >>> TrackedObjectSet(frame_id="base", stamp_ns=0, revision=0).objects
        []
    """

    model_config = ConfigDict(extra="forbid")

    #: Mirrored by the safety kernel's fixed capacity.
    MAX_OBJECTS: ClassVar[int] = 32

    schema_version: Literal["1"] = "1"
    frame_id: str = Field(min_length=1)
    stamp_ns: int = Field(ge=0)
    revision: int = Field(ge=0)
    objects: list[TrackedObject] = Field(default_factory=list, max_length=MAX_OBJECTS)

    @model_validator(mode="after")
    def _validate_set(self) -> TrackedObjectSet:
        ids = [obj.object_id for obj in self.objects]
        if len(set(ids)) != len(ids):
            raise ValueError("TrackedObjectSet.objects carry a duplicate object_id.")
        for obj in self.objects:
            if obj.box.frame_id != self.frame_id:
                raise ValueError(
                    f"TrackedObject {obj.object_id!r} box is in {obj.box.frame_id!r}, not the "
                    f"set's {self.frame_id!r}."
                )
        return self

    @classmethod
    def from_idl(cls, msg: object) -> Self:
        """Decode the duck-typed ``openral_msgs/TrackedObjectSet`` without importing ROS."""
        return cls(
            schema_version=str(msg.schema_version),  # type: ignore[attr-defined]
            frame_id=str(msg.frame_id),  # type: ignore[attr-defined]
            stamp_ns=int(msg.stamp_ns),  # type: ignore[attr-defined]
            revision=int(msg.revision),  # type: ignore[attr-defined]
            objects=[TrackedObject.from_idl(item) for item in msg.objects],  # type: ignore[attr-defined]
        )

    def fill_idl(
        self,
        msg: object,
        *,
        object_factory: Callable[[], object],
        primitive_factory: Callable[[], object],
    ) -> None:
        """Populate a duck-typed ``openral_msgs/TrackedObjectSet`` without importing ROS."""
        msg.schema_version = self.schema_version  # type: ignore[attr-defined]
        msg.frame_id = self.frame_id  # type: ignore[attr-defined]
        msg.stamp_ns = int(self.stamp_ns)  # type: ignore[attr-defined]
        msg.revision = int(self.revision)  # type: ignore[attr-defined]
        msg.objects = []  # type: ignore[attr-defined]
        for obj in self.objects:
            item = object_factory()
            obj.fill_idl(item, primitive_factory=primitive_factory)
            msg.objects.append(item)  # type: ignore[attr-defined]


class TaskVerdict(StrEnum):
    """Whether a policy run did what it was asked (issue #635).

    ``UNKNOWN`` is a verdict of its own, never a success: it is what a run reports when
    nothing declared a success condition, or perception could not decide it.
    """

    UNKNOWN = "unknown"
    SUCCEEDED = "succeeded"
    #: Done, short of full credit: a scene graded the object placed (``partial``, score
    #: >= 0.5) but below its success grade, and the object was let go. The task ends; the
    #: reasoner moves on. A lower grade (``semi``: lifted, not at the target) fails.
    PARTIAL = "partial"
    FAILED = "failed"


class TaskOutcome(BaseModel):
    """The typed outcome of one ``ExecuteRskill`` run (issue #635).

    Rides ``ExecuteRskill.Result.task_outcome_json`` beside the ``task_outcome`` uint8,
    the ``rskill.execute`` span and the reasoner's ``## EXECUTION`` line. It is the task's
    verdict; ``Result.success`` stays the execution's (the goal ended without a fault).

    Attributes:
        verdict: Succeeded, failed, or unknown.
        source: What decided it: ``success_condition`` (a declared ``SuccessCondition``
            over the tracked objects), ``skill`` (the skill's own completion signal, e.g.
            a wrapped action's terminal status), ``checker`` (an external completion
            check ended the goal through ``/openral/rskill/complete``), ``scene`` (the
            scene's own success condition for the prompt, e.g. deploy sim's
            ``placement_success`` grade, which wins over the tracker's), or ``none``.
        reason: One line saying why, for a person and for the reasoner.
        object_ids: The tracked objects the verdict was read from: those resting in the
            region, else the one seen held or elsewhere. Empty when none.
        resting: How many objects of the label rest in the region.
        required: How many the condition needs (0 when no condition judged).
        held_s: Seconds of tracker evidence over which the condition has held (0 when
            it does not hold).

    Example:
        >>> TaskOutcome(verdict=TaskVerdict.UNKNOWN, reason="no success condition").source
        'none'
    """

    model_config = ConfigDict(extra="forbid")

    #: Bound on ``reason`` (it is rendered into the reasoner's prompt).
    MAX_REASON_CHARS: ClassVar[int] = 240

    verdict: TaskVerdict
    source: Literal["success_condition", "scene", "skill", "checker", "none"] = "none"
    reason: str = Field(max_length=MAX_REASON_CHARS)
    object_ids: tuple[str, ...] = ()
    resting: int = Field(default=0, ge=0)
    required: int = Field(default=0, ge=0)
    held_s: float = Field(default=0.0, ge=0.0)


class SuccessCondition(BaseModel):
    """What success means for a policy run, as a predicate over world state (issue #635).

    Two predicates: *at least ``min_count`` objects labelled ``object_label`` rest,
    released, with their box centres inside ``region``, and have for ``settle_s``*; or,
    with ``arms_at_home``, *every hand is within the runner's ``arms_home_radius_m`` of where
    the robot manifest's ``arms_home_pose`` puts it* (judged by the rSkill runner from the
    measured joints and the manifest's kinematics, no tracker).
    ``openral_core.success.SuccessJudge`` judges it over the object tracker's
    ``TrackedObjectSet`` s; the rSkill runner reports the ``TaskOutcome`` of every run and,
    with ``end_on_success``, ends a run that satisfies it.

    Declared per goal (``ExecuteRskill.Goal.success_condition``), which wins, or per scene
    and prompt (``DeployScene.success_conditions``). Advisory: it can only end a goal or
    label its result; it commands nothing and is never a safety-kernel input.

    Attributes:
        object_label: Label of the tracked objects (``TrackedObject.label``, compared
            case-folded). Any track of the label counts, so an object of that class
            already resting in ``region`` does too.
        region: Box an object's centre must rest inside, in the tracker's grid frame
            (the robot base frame); ``geometry`` empty. Another frame is never
            re-expressed: the verdict is ``unknown``.
        min_count: How many objects must rest in the region.
        settle_s: Seconds of tracker evidence the predicate must hold over (> 0: one
            tracked set alone never decides a success).
        max_evidence_gap_s: Longest gap between two sets the tracker publishes that the
            hold may span; a longer one restarts ``settle_s``.
        arms_at_home: The home predicate instead of the object one (``object_label`` and
            ``region`` then unset). Scene-declared only: the goal's wire field carries the
            object predicate.
        end_on_success: End the run once the condition has settled. Off by default: the
            verdict then only labels the result, and the run still ends on its budget,
            its skill or a completion check. A wrong ``succeeded`` (the tracker holding
            a track for something that is not there) then costs a label, not the task.

    Example:
        >>> region = PlaceRegion(
        ...     frame_id="base",
        ...     pose=Pose6D(xyz=(0.3, 0.1, 0.02), quat_xyzw=(0, 0, 0, 1), frame_id="base"),
        ...     half_extents=(0.03, 0.03, 0.03),
        ... )
        >>> SuccessCondition(object_label="cube", region=region).min_count
        1
    """

    model_config = ConfigDict(extra="forbid")

    object_label: str | None = Field(default=None, min_length=1, max_length=64)
    region: PlaceRegion | None = None
    arms_at_home: bool = False
    min_count: int = Field(default=1, ge=1, le=32)
    settle_s: float = Field(default=1.0, gt=0.0, le=60.0)
    max_evidence_gap_s: float = Field(default=2.0, gt=0.0, le=60.0)
    end_on_success: bool = False

    @model_validator(mode="after")
    def _validate_condition(self) -> Self:
        if self.arms_at_home:
            if self.object_label is not None or self.region is not None:
                raise ValueError("SuccessCondition.arms_at_home takes no object_label or region.")
            return self
        if self.object_label is None or self.region is None:
            raise ValueError("SuccessCondition needs object_label and region, or arms_at_home.")
        if self.region.geometry:
            raise ValueError("SuccessCondition.region.geometry must be empty.")
        if self.region.pose.frame_id != self.region.frame_id:
            raise ValueError(
                f"SuccessCondition.region.pose is in {self.region.pose.frame_id!r}, not the "
                f"region's {self.region.frame_id!r}."
            )
        if not all(math.isfinite(v) for v in self.region.pose.xyz):
            raise ValueError("SuccessCondition.region.pose.xyz must be finite.")
        norm = math.hypot(*self.region.pose.quat_xyzw)
        if not math.isfinite(norm) or math.isclose(norm, 0.0, abs_tol=1e-6):
            raise ValueError("SuccessCondition.region.pose.quat_xyzw is not a rotation.")
        return self

    @classmethod
    def from_idl(cls, msg: object) -> Self:
        """Decode the duck-typed ``openral_msgs/SuccessCondition`` without importing ROS.

        A zero ``min_count`` / ``settle_s`` / ``max_evidence_gap_s`` (an unset wire
        field) reads as the schema default, never as "no settle".
        """
        defaults = cls.model_fields
        return cls(
            object_label=str(msg.object_label),  # type: ignore[attr-defined]
            region=PlaceRegion.from_idl(msg.region),  # type: ignore[attr-defined]
            min_count=int(msg.min_count) or defaults["min_count"].default,  # type: ignore[attr-defined]
            settle_s=float(msg.settle_s) or defaults["settle_s"].default,  # type: ignore[attr-defined]
            max_evidence_gap_s=float(msg.max_evidence_gap_s)  # type: ignore[attr-defined]
            or defaults["max_evidence_gap_s"].default,
            end_on_success=bool(msg.end_on_success),  # type: ignore[attr-defined]
        )

    def fill_idl(self, msg: object) -> None:
        """Populate a duck-typed ``openral_msgs/SuccessCondition`` without importing ROS."""
        if self.object_label is None or self.region is None:
            raise ValueError("an arms_at_home SuccessCondition has no wire form")
        msg.object_label = self.object_label  # type: ignore[attr-defined]
        self.region.fill_idl(msg.region)  # type: ignore[attr-defined]
        msg.min_count = int(self.min_count)  # type: ignore[attr-defined]
        msg.settle_s = float(self.settle_s)  # type: ignore[attr-defined]
        msg.max_evidence_gap_s = float(self.max_evidence_gap_s)  # type: ignore[attr-defined]
        msg.end_on_success = bool(self.end_on_success)  # type: ignore[attr-defined]


def success_condition_for_prompt(
    prompt: str, conditions: Mapping[str, SuccessCondition]
) -> SuccessCondition | None:
    """The condition ``conditions`` declares for ``prompt``, or ``None`` (issue #635).

    A scene keys its conditions by the task prompt; the match ignores case and
    surrounding / repeated whitespace, nothing else. A goal with another prompt (a
    wrapped Nav2 move, a different task) is judged by none of them.

    Example:
        >>> region = PlaceRegion(
        ...     frame_id="base",
        ...     pose=Pose6D(xyz=(0.3, 0.1, 0.02), quat_xyzw=(0, 0, 0, 1), frame_id="base"),
        ...     half_extents=(0.03, 0.03, 0.03),
        ... )
        >>> declared = {"Place the cube": SuccessCondition(object_label="cube", region=region)}
        >>> success_condition_for_prompt("  place the  CUBE ", declared).object_label
        'cube'
        >>> success_condition_for_prompt("go to the dock", declared) is None
        True
    """

    def key(text: str) -> str:
        return " ".join(text.split()).casefold()

    wanted = key(prompt)
    return next((c for p, c in conditions.items() if key(p) == wanted), None)


class OccupancyGridRef(BaseModel):
    """Reference to a 2D occupancy grid for mobile-base world-collision.

    Mirrors the ``nav_msgs/OccupancyGrid`` metadata that
    ``openral_runner.slam_bridge`` already decodes. The kernel consumes a
    bounded, fixed-capacity copy; a grid exceeding the configured capacity or
    older than the staleness deadline is treated as unavailable
    (fail-closed). The occupancy bytes are referenced by topic, not inlined.

    Attributes:
        frame_id: tf2 frame the grid origin is expressed in (e.g. ``"map"``).
        resolution_m: Edge length of one cell, in metres.
        width: Grid width in cells.
        height: Grid height in cells.
        origin: Pose of cell ``(0, 0)``'s lower-left corner.
        data_topic: ROS 2 topic carrying the ``nav_msgs/OccupancyGrid``.
    """

    model_config = ConfigDict(extra="forbid")

    frame_id: str
    resolution_m: float = Field(gt=0.0)
    width: int = Field(ge=0)
    height: int = Field(ge=0)
    origin: Pose6D
    data_topic: str


class FrameEncoding(str, Enum):
    """How the bytes inside a ``SensorFrame`` are interpreted.

    The first four values are raw per-pixel layouts. ``JPEG`` / ``PNG`` are
    compressed forms; the runner decodes lazily. ``CUDA_NV12`` /
    ``CUDA_RGBA`` and ``RAW`` mark frames whose payload is an opaque handle
    (NVMM pointer, DMA-BUF fd) — the ``data`` field is empty and the consumer
    must read via ``handle``. ``CUDA_NV12`` is the Tegra NVMM default;
    ``CUDA_RGBA`` is the x86 DeepStream NVMM layout.
    """

    BGR8 = "bgr8"
    RGB8 = "rgb8"
    MONO8 = "mono8"
    DEPTH16 = "depth16"
    JPEG = "jpeg"
    PNG = "png"
    CUDA_NV12 = "cuda_nv12"
    CUDA_RGBA = "cuda_rgba"
    RAW = "raw"


class SensorFrame(BaseModel):
    """A single sensor frame — metadata plus an optional inline payload.

    A ``SensorFrame`` is the carrier passed from a ``SensorReader`` into
    ``WorldState.image_frames``. Exactly one of ``data``,
    ``topic``, or ``handle`` is populated:

    * ``data`` carries the pixel bytes for in-process delivery and for trace
      capture. JSON-serialized as base64 by Pydantic, so payloads round-trip
      through ``model_dump_json`` / ``model_validate_json``.
    * ``topic`` points at a ROS 2 topic — the bytes live on the ROS 2 bus and
      the consumer subscribes for them, which is what ``WorldState.images``
      carries. ``Ros2ImageSensorReader`` does NOT return this shape: it
      subscribes on the caller's behalf and inlines the decoded pixels as
      ``data``, because every ``read_latest`` consumer (the VLA observation
      builder, trace capture, the republishing sensor leg) needs the bytes,
      not a second subscription.
    * ``handle`` is an opaque integer (e.g. CUDA NVMM pointer, DMA-BUF file
      descriptor) — in-process only, never serialized. Set by the
      ``GStreamerSensorReader`` when frames stay on the GPU.

    Attributes:
        sensor_id: Sensor name; matches ``SensorSpec.name``.
        stamp_monotonic_ns: Capture-time monotonic timestamp in nanoseconds.
        stamp_wall_ns: Capture-time wall-clock timestamp in nanoseconds.
        encoding: How to interpret the bytes.
        width: Image width in pixels.
        height: Image height in pixels.
        channels: Number of channels (3 for RGB/BGR, 1 for MONO/DEPTH).
        data: Optional inline pixel payload (or compressed bytes for
            ``JPEG`` / ``PNG``). Mutually exclusive with ``topic`` /
            ``handle``.
        topic: Optional ROS 2 topic reference. Mutually exclusive with
            ``data`` / ``handle``.
        handle: Optional opaque in-process handle (NVMM / DMA-BUF). Mutually
            exclusive with ``data`` / ``topic``.
        metadata: Free-form per-frame metadata (gain, exposure, …).

    Example:
        >>> SensorFrame(
        ...     sensor_id="wrist_rgb",
        ...     stamp_monotonic_ns=1,
        ...     stamp_wall_ns=2,
        ...     encoding=FrameEncoding.RGB8,
        ...     width=640,
        ...     height=480,
        ...     topic=camera_topic("wrist_rgb"),
        ... ).channels
        3
    """

    model_config = ConfigDict(extra="forbid")

    sensor_id: str
    stamp_monotonic_ns: int = Field(ge=0)
    stamp_wall_ns: int = Field(ge=0)
    encoding: FrameEncoding
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    channels: int = Field(default=3, gt=0)
    data: bytes | None = None
    topic: str | None = None
    handle: int | None = None
    metadata: dict[str, object] = Field(default_factory=dict)

    @field_validator("data", mode="before")
    @classmethod
    def _decode_data(cls, value: Any) -> bytes | None:  # noqa: ANN401  # reason: Pydantic field_validator passes raw input
        """Accept raw ``bytes`` or a base64-encoded ``str`` (from JSON)."""
        if value is None or isinstance(value, bytes):
            return value
        if isinstance(value, str):
            try:
                return base64.b64decode(value, validate=True)
            except (ValueError, binascii.Error) as exc:
                raise ValueError(
                    f"SensorFrame.data string must be valid base64; got {value!r}"
                ) from exc
        raise TypeError(
            f"SensorFrame.data must be bytes or a base64 string; got {type(value).__name__}"
        )

    @field_serializer("data", when_used="json")
    def _encode_data(self, value: bytes | None) -> str | None:
        """JSON-serialize the binary payload as base64 (preserves arbitrary bytes)."""
        return None if value is None else base64.b64encode(value).decode("ascii")

    def model_post_init(self, _context: object) -> None:
        """Exactly one of (data, topic, handle) must be set."""
        populated = [bool(self.data), self.topic is not None, self.handle is not None]
        n = sum(populated)
        if n != 1:
            raise ValueError(
                f"SensorFrame({self.sensor_id!r}): exactly one of "
                f"(data, topic, handle) must be set; got {n}."
            )


class WorldState(BaseModel):
    """Snapshot consumed by Reasoner and Skills.

    Attributes:
        stamp_ns: Snapshot timestamp in nanoseconds.
        joint_state: Current joint state.
        base_pose: Base link pose (mobile robots).
        base_twist: Base link twist (vx, vy, vz, wx, wy, wz).
        policy_state: Optional simulator-native proprioception vector for a
            checkpoint whose state includes more than joint positions/velocities.
            Populated through a typed HAL -> WorldState topic; never inferred.
        ee_poses: End-effector poses keyed by EE name.
        contact_forces: Contact forces keyed by contact name.
        images: Sensor name → ROS 2 topic reference (not the raw image).
        image_frames: Optional per-sensor ``SensorFrame`` snapshot for
            no-ROS / in-process deployments. When ``None`` the
            consumer reads frames via ``images`` topic refs as before.
        point_clouds: Sensor name → ROS 2 topic reference.
        tactile: Sensor name → ROS 2 topic reference.
        detected_objects: List of detected objects.
        battery_pct: Battery percentage in [0, 100].
        diagnostics: Per-component diagnostic status.
        attached_objects: Collision objects carried by robot links. These are
            absent from world occupancy and remain collision-active as payloads.
        attachment_revision: Monotonic producer revision for atomic snapshots.
        attachment_stamp_ns: Timestamp of the last accepted attachment update.
        place_declaration: The place-phase declaration in force for the carried
            payload as the evidence producer resolved it (ADR-0097 and its
            2026-08-14 amendment), including the producer-measured
            ``PlaceRegion``. ``None`` means no place phase is declared,
            which is no place witness and no approach allowance. It rides here
            rather than on a channel of its own because the amendment extends the
            payload already crossing the dispatch → HAL → World State boundary,
            and because the kernel must apply the region and the attachment set
            it is scoped to from one and the same snapshot.
        grasp_declaration: The grasp-phase declaration in force as the
            evidence producer resolved it (real pick-and-place design §2.1),
            including the producer-measured target region. ``None`` means no
            grasp phase is declared, i.e. no exemption. Carried beside
            ``place_declaration`` for the same one-snapshot reason.
        occupancy_grid: Optional 2D occupancy grid reference for mobile-base
            footprint checks. ``None`` until populated; an absent or stale
            grid is treated as unavailable (fail-closed).
        tracked_objects: The Layer-2 tracker's object set (issue #418), relayed on
            the fast stream for the kernel and the voxel bridge. ``None`` = no tracker.
    """

    stamp_ns: int
    joint_state: JointState
    base_pose: Pose6D | None = None
    base_twist: tuple[float, float, float, float, float, float] | None = None
    policy_state: list[float] | None = None
    ee_poses: dict[str, Pose6D] = Field(default_factory=dict)
    contact_forces: dict[str, tuple[float, ...]] = Field(default_factory=dict)
    images: dict[str, str] = Field(default_factory=dict)
    image_frames: dict[str, SensorFrame] | None = None
    point_clouds: dict[str, str] = Field(default_factory=dict)
    tactile: dict[str, str] = Field(default_factory=dict)
    detected_objects: list[DetectedObject] = Field(default_factory=list)
    battery_pct: float | None = None
    diagnostics: dict[str, Literal["ok", "warn", "error", "stale"]] = Field(default_factory=dict)
    attached_objects: list[AttachedCollisionObject] = Field(default_factory=list)
    attachment_revision: int = Field(default=0, ge=0)
    attachment_stamp_ns: int = Field(default=0, ge=0)
    place_declaration: PlaceDeclaration | None = None
    grasp_declaration: GraspDeclaration | None = None
    occupancy_grid: OccupancyGridRef | None = None
    tracked_objects: TrackedObjectSet | None = None


# ─── Spatial memory — persistent scene graph ──────────────────────────


class SpatialNodeKind(str, Enum):
    """Kind of node in the persistent scene-graph spatial memory.

    ``OBJECT`` is the foundation (an accumulated ``DetectedObject``);
    ``PLACE`` is a standable navigation waypoint; ``ROOM`` is a semantic area
    grouping places/objects; ``AGENT`` is a person or robot with a pose — the
    requester of a task is an ``AGENT`` so "bring it back to me" resolves to a
    concrete goal.
    """

    OBJECT = "object"
    PLACE = "place"
    ROOM = "room"
    AGENT = "agent"


class SpatialRelationKind(str, Enum):
    """Kind of directed edge between scene-graph nodes.

    ``CONTAINS`` links a room/container to what is inside it (a fridge
    ``CONTAINS`` a wine bottle); ``AT_PLACE`` links an object/agent to the
    waypoint to stand at to reach it; ``TRAVERSABLE_TO`` is the topological
    navigation graph between places/rooms; ``ON`` / ``NEAR`` are incidental
    object-to-object spatial relations.
    """

    CONTAINS = "contains"
    AT_PLACE = "at_place"
    TRAVERSABLE_TO = "traversable_to"
    ON = "on"
    NEAR = "near"


class ObjectBeliefState(str, Enum):
    """Whether a remembered object is believed to still be where it was seen (issue #636).

    ``PRESENT``: the world-state object memory believes it is there. ``UNCERTAIN``:
    remembered but not confirmed (restored from disk, or its evidence has decayed).
    ``ABSENT``: the object memory evicted it — its place was seen clear, or it went
    undetected for long enough. An absent node keeps its last pose and history, for
    "where was X".
    """

    PRESENT = "present"
    UNCERTAIN = "uncertain"
    ABSENT = "absent"


def belief_state(existence: float | None) -> ObjectBeliefState:
    """The state a ``DetectedObject.existence`` reads as: present above 0.5, else uncertain.

    0.5 is log-odds 0, neither confirmed nor refuted. ``None`` (a producer that keeps
    no belief) reads as present, as before #636. ``ABSENT`` is never returned: an
    absent object is one the memory dropped from its remembered set.

    Example:
        >>> belief_state(0.5).value, belief_state(0.9).value, belief_state(None).value
        ('uncertain', 'present', 'present')
    """
    if existence is None or existence > 0.5:  # noqa: PLR2004  # reason: p of log-odds 0
        return ObjectBeliefState.PRESENT
    return ObjectBeliefState.UNCERTAIN


class SpatialNode(BaseModel):
    """A persistent, typed node in the scene-graph spatial memory.

    A superset of ``DetectedObject`` for ``kind == OBJECT``; also used for
    places, rooms, and agents. The pose is anchored in a durable, drift-corrected
    frame (typically the tf2 ``map`` frame); consumers resolve it to the live
    base frame at query time via tf2 — the node never stores a raw transform.

    This is **advisory** world-model state consumed by the S2 Reasoner. It is
    never a safety input (CLAUDE.md §1.1): the safety kernel gates
    only on the live, bounded geometric world.

    Attributes:
        node_id: Stable identifier, unique within a ``SceneGraph``.
        kind: Node kind (object / place / room / agent).
        pose: 6D pose, anchored in the durable map frame.
        label: Semantic label or name (e.g. ``"fridge"``, ``"kitchen"``).
        confidence: Confidence in [0, 1] for a perceived node.
        bbox_3d: Optional 3D bounding box
            (x_min, y_min, z_min, x_max, y_max, z_max).
        embedding_ref: Optional handle into the vector store for
            open-vocabulary matching; ``None`` → label-only.
        is_container: Whether the node can hold other nodes (fridge, cabinet).
        occludes_contents: Whether contents are unobservable until the
            container is opened. Requires ``is_container``.
        first_seen_ns: Timestamp of first observation, in nanoseconds.
        last_seen_ns: Timestamp of the most recent observation, in nanoseconds;
            must be ``>= first_seen_ns``.
        observation_count: Number of times this node has been observed.
        aliases: Other names the node answers to exactly (a declared station's aliases).
        description: What the node is, for the reasoner (a declared station's description).
        declared: Declared task knowledge (``DeployScene.nav_goals``), not perceived.
        state: Existence belief for an object node (``ObjectBeliefState``); defaults
            to ``present``, which is what an older scene-graph file migrates to.

    Example:
        >>> node = SpatialNode(
        ...     node_id="fridge",
        ...     kind=SpatialNodeKind.OBJECT,
        ...     pose=Pose6D(xyz=(3.0, 1.0, 0.9), quat_xyzw=(0.0, 0.0, 0.0, 1.0), frame_id="map"),
        ...     label="fridge",
        ...     is_container=True,
        ...     occludes_contents=True,
        ...     first_seen_ns=1,
        ...     last_seen_ns=2,
        ... )
        >>> node.is_container
        True
    """

    model_config = ConfigDict(extra="forbid")

    node_id: str = Field(min_length=1)
    kind: SpatialNodeKind
    pose: Pose6D
    label: str = ""
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    bbox_3d: tuple[float, float, float, float, float, float] | None = None
    embedding_ref: str | None = None
    is_container: bool = False
    occludes_contents: bool = False
    first_seen_ns: int = Field(ge=0)
    last_seen_ns: int = Field(ge=0)
    observation_count: int = Field(default=1, ge=1)
    aliases: tuple[str, ...] = ()
    description: str = ""
    declared: bool = False
    state: ObjectBeliefState = ObjectBeliefState.PRESENT

    @model_validator(mode="after")
    def _check_node_invariants(self) -> SpatialNode:
        """Enforce temporal ordering and the container/occlusion relationship."""
        if self.last_seen_ns < self.first_seen_ns:
            raise ValueError(
                f"SpatialNode({self.node_id!r}): last_seen_ns ({self.last_seen_ns}) "
                f"must be >= first_seen_ns ({self.first_seen_ns})."
            )
        if self.occludes_contents and not self.is_container:
            raise ValueError(
                f"SpatialNode({self.node_id!r}): occludes_contents requires is_container."
            )
        return self


class SpatialEdge(BaseModel):
    """A directed relation between two scene-graph nodes.

    Attributes:
        src: ``node_id`` of the source node.
        dst: ``node_id`` of the destination node.
        kind: Relation kind.
    """

    model_config = ConfigDict(extra="forbid")

    src: str = Field(min_length=1)
    dst: str = Field(min_length=1)
    kind: SpatialRelationKind


class SceneGraph(BaseModel):
    """Persistent hierarchical scene-graph spatial memory.

    The durable, queryable world model the S2 Reasoner consults to recall where
    objects/places/agents are and how to navigate to them. Distinct from the
    ephemeral collision grid and **advisory only** — never a safety
    input (CLAUDE.md §1.1).

    Invariants (enforced): node ids are unique; every edge references existing
    nodes.

    Attributes:
        schema_version: On-disk schema version (CLAUDE.md §1.6). ``"0.2"`` added
            ``SpatialNode.aliases`` / ``description`` / ``declared`` (ADR-0133); a
            ``"0.2"`` graph does not load under a ``"0.1"`` reader (``extra="forbid"``).
            ``"0.3"`` added ``SpatialNode.state`` (issue #636), which a ``"0.2"``
            reader refuses the same way. A ``"0.1"`` or ``"0.2"`` file is migrated on
            load (``_migrate_scene_graph``): the added fields take their defaults, so
            the migration only restamps the version.
        nodes: All scene-graph nodes.
        edges: All directed relations between nodes.
    """

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["0.3"] = "0.3"
    nodes: list[SpatialNode] = Field(default_factory=list)
    edges: list[SpatialEdge] = Field(default_factory=list)

    @model_validator(mode="before")
    @classmethod
    def _migrate_scene_graph(cls, data: object) -> object:
        """Migrate a ``"0.1"`` / ``"0.2"`` graph to ``"0.3"`` (the added node fields default)."""
        if isinstance(data, Mapping) and data.get("schema_version") in ("0.1", "0.2"):
            return {**data, "schema_version": "0.3"}
        return data

    @model_validator(mode="after")
    def _check_graph_integrity(self) -> SceneGraph:
        """Node ids are unique and every edge references existing nodes."""
        ids = [node.node_id for node in self.nodes]
        known = set(ids)
        if len(ids) != len(known):
            raise ValueError("SceneGraph node_id values must be unique.")
        for edge in self.edges:
            if edge.src not in known:
                raise ValueError(f"SceneGraph edge references unknown src node: {edge.src!r}")
            if edge.dst not in known:
                raise ValueError(f"SceneGraph edge references unknown dst node: {edge.dst!r}")
        return self


class RecallObjectQuery(BaseModel):
    """Read-only query to recall a remembered object.

    At least one of ``text`` / ``label`` must be non-empty. ``text`` is matched
    against node embeddings when an embedder is configured,
    otherwise matching falls back to ``label``.

    Attributes:
        text: Free-text query (open-vocabulary match).
        label: Exact label match.
        near: Optional pose to bias results toward (proximity).
        max_age_ns: Optional recency filter — drop nodes whose ``last_seen_ns``
            is older than this many nanoseconds before "now".
        limit: Maximum number of matches to return.
    """

    model_config = ConfigDict(extra="forbid")

    text: str = ""
    label: str = ""
    near: Pose6D | None = None
    max_age_ns: int | None = Field(default=None, ge=0)
    limit: int = Field(default=5, ge=1, le=100)

    @model_validator(mode="after")
    def _require_query_term(self) -> RecallObjectQuery:
        """Reject an empty query — a recall must name what it is looking for."""
        if not self.text and not self.label:
            raise ValueError("RecallObjectQuery requires a non-empty text or label.")
        return self


class ApproachViewpoint(BaseModel):
    """A camera-facing standoff pose for viewing/manipulating an object.

    Attributes:
        pose: Base/EE goal pose (map frame) at a standoff from the object,
            oriented so the gripper-mounted camera faces it.
        standoff_m: Standoff distance from the object, in metres.
        camera_frame_id: tf2 frame of the camera the viewpoint orients toward.
    """

    model_config = ConfigDict(extra="forbid")

    pose: Pose6D
    standoff_m: float = Field(gt=0.0)
    camera_frame_id: str = Field(min_length=1)


class RecallObjectMatch(BaseModel):
    """One ranked match from a ``RecallObjectQuery``.

    Attributes:
        node_id: The matched node's id.
        label: The matched node's label.
        pose: The object's recalled pose (map frame).
        score: Match score in [0, 1].
        last_seen_ns: When the object was last observed, in nanoseconds.
        approach: Optional computed camera-facing approach viewpoint.
        inside_container_id: Set when the object is inside an occluding container
            that must be opened first; ``None`` otherwise.
        state: The node's existence belief; an ``absent`` match is where the object
            was, not where it is.
    """

    model_config = ConfigDict(extra="forbid")

    node_id: str = Field(min_length=1)
    label: str = ""
    pose: Pose6D
    score: float = Field(ge=0.0, le=1.0)
    last_seen_ns: int = Field(ge=0)
    approach: ApproachViewpoint | None = None
    inside_container_id: str | None = None
    state: ObjectBeliefState = ObjectBeliefState.PRESENT


class RecallObjectResult(BaseModel):
    """Result of a ``RecallObjectQuery``.

    Attributes:
        matches: Ranked matches (possibly empty — an empty result is how the
            query reports "unknown"; callers raise / handle
            ``ROSObjectNotInMemory`` rather than
            fabricating a pose).
    """

    model_config = ConfigDict(extra="forbid")

    matches: list[RecallObjectMatch] = Field(default_factory=list)


class ResolvePlaceQuery(BaseModel):
    """Read-only query to resolve a place/room/agent reference to a goal.

    Attributes:
        reference: Free-text, id, or label of the target (e.g. ``"kitchen"``,
            ``"where I was standing"``, a node id).
        kind: Optional node-kind filter (room / place / agent).
    """

    model_config = ConfigDict(extra="forbid")

    reference: str = Field(min_length=1)
    kind: SpatialNodeKind | None = None


class ResolvePlaceResult(BaseModel):
    """Result of a ``ResolvePlaceQuery``.

    Attributes:
        node_id: The resolved node's id.
        goal: Navigation goal pose (map frame).
        path_node_ids: Ordered ``traversable_to`` path of node ids from the
            robot's current place to the goal (empty when no path is needed or
            known).
        declared: The goal is a declared station (``SpatialNode.declared``,
            ``DeployScene.nav_goals``), whose orientation is part of the goal; a
            perceived place's pose orientation is not.
    """

    model_config = ConfigDict(extra="forbid")

    node_id: str = Field(min_length=1)
    goal: Pose6D
    path_node_ids: list[str] = Field(default_factory=list)
    declared: bool = False


# ─── Action ────────────────────────────────────────────────────────────────────


class Action(BaseModel):
    """A single action step or chunk produced by a Skill.

    Attributes:
        control_mode: Target action space.
        horizon: Number of steps (1 = single step, H = chunk).
        joint_targets: Joint position targets, shape ``(H, N)``.
        joint_velocities: Joint velocity targets, shape ``(H, N)``.
        joint_torques: Joint torque targets, shape ``(H, N)``.
        cartesian_pose: EE pose targets.
        cartesian_delta: EE pose deltas.
        cartesian_twist: EE velocity targets.
        body_twist: Base twist targets.
        foot_placements: Discrete footstep targets.
        gripper: Gripper commands in [0, 1].
        dex_hand_joints: Dexterous hand joint targets.
        confidence: rSkill confidence in [0, 1].
        stamp_ns: Action timestamp in nanoseconds.
        ee_name: Target end-effector name.
        frame_id: Reference frame for Cartesian actions.
        cartesian_delta_scale: Per-axis physical range for a native normalized
            Cartesian-delta controller. Predictive safety applies
            ``clip(raw, -1, 1) * scale``; the raw delta remains unchanged for
            the HAL. ``None`` means the policy already emits physical units.
        joint_names: Robot joint names this action's rows target, in the
            emitting slot's order (ADR-0102). ``None`` = a whole-vector action in
            ``RobotDescription.joints`` order. Set for JOINT_* slots, which are
            zero-padded to full dof and so cannot otherwise say which joints they
            own; authoritative over slot arrival order when present.
        tick_index: Shared 1-based inference tick for every slot emitted by one
            policy step. Preserved across the ROS safety wire so a simulation HAL
            can commit a multi-surface action atomically after every slot passes.
        tick_group_size: Number of non-discard slots emitted for this inference
            tick. ``1`` keeps single-surface actions unchanged.
        runner_session_id: Random nonzero id of the rSkill runner process that
            emitted this action (``ActionChunk.runner_session_id``). A HAL keys
            its replay watermark on ``(runner_session_id, tick_index)`` because
            ``tick_index`` restarts with every runner process. ``0`` = unknown
            (session-less producer), which keeps the tick-only replay heuristic.
    """

    control_mode: ControlMode
    horizon: int = 1
    # one of the following is populated:
    joint_targets: list[list[float]] | None = None
    joint_velocities: list[list[float]] | None = None
    joint_torques: list[list[float]] | None = None
    cartesian_pose: list[Pose6D] | None = None
    cartesian_delta: list[tuple[float, ...]] | None = None
    cartesian_twist: list[tuple[float, ...]] | None = None
    body_twist: list[tuple[float, float, float, float, float, float]] | None = None
    foot_placements: list[dict[str, object]] | None = None
    gripper: list[float] | None = None
    dex_hand_joints: list[list[float]] | None = None
    # Sim-only robosuite-composite multiplexer flag, 1-D
    # value per horizon step in [-1, +1].
    composite_mode: list[float] | None = None
    # metadata
    confidence: float = 1.0
    stamp_ns: int = 0
    ee_name: str | None = None
    frame_id: str | None = None
    cartesian_delta_scale: tuple[float, ...] | None = None
    # ADR-0102. Robot joint names this action's rows target, in the emitting
    # slot's own order. ``None`` = a whole-vector action in
    # ``RobotDescription.joints`` order (every single-slot skill, and every
    # pre-0102 producer). Set by ``_dispatch_slots`` for JOINT_* slots, whose
    # payload is zero-padded to full dof and therefore cannot say which joints
    # it owns — 0.0 is a legal target, so no amount of introspection recovers
    # it. ``ee_name`` already plays this role for gripper / Cartesian slots.
    # When set, this is AUTHORITATIVE over slot arrival order.
    joint_names: list[str] | None = None
    tick_index: int = Field(default=0, ge=0)
    tick_group_size: int = Field(default=1, ge=1)
    runner_session_id: int = Field(default=0, ge=0, le=2**64 - 1)

    @model_validator(mode="before")
    @classmethod
    def _refuse_safety_overrides(cls, data: object) -> object:
        """An action never carries a way around a safety check."""
        return _refuse_retired_keys(
            data,
            {"safety_overrides": {}},
            "removed; no component ever read it, and an action cannot override a safety check.",
        )

    @model_validator(mode="after")
    def _validate_cartesian_delta_scale(self) -> Action:
        scale = self.cartesian_delta_scale
        if scale is None:
            return self
        if self.control_mode is not ControlMode.CARTESIAN_DELTA:
            raise ValueError(
                "Action.cartesian_delta_scale is allowed only for CARTESIAN_DELTA actions"
            )
        if not self.cartesian_delta:
            raise ValueError(
                "Action.cartesian_delta_scale requires a non-empty cartesian_delta payload"
            )
        widths = {len(row) for row in self.cartesian_delta}
        if widths != {len(scale)}:
            raise ValueError(
                "Action.cartesian_delta_scale length must match every Cartesian row; "
                f"scale={len(scale)}, row_widths={sorted(widths)}"
            )
        if any(not math.isfinite(value) or value <= 0.0 for value in scale):
            raise ValueError("Action.cartesian_delta_scale values must be finite and > 0")
        return self


# ─── Compute / Quantization ────────────────────────────────────────────────────


class QuantizationDtype(str, Enum):
    """Numeric format used to represent model weights and activations.

    Attributes:
        FP32: 32-bit float (full precision, reference).
        FP16: 16-bit float (GPU-native, common default).
        BF16: Brain-float16 (Ampere+ GPUs, TPUs; better dynamic range than FP16).
        INT8: 8-bit integer (CPU/GPU; good accuracy/speed trade-off).
        FP8: 8-bit float, E4M3 (Ada/Hopper+; keeps floating-point dynamic
            range at INT8's memory cost, which matters for transformer
            activations that INT8's fixed scale clips). Carried in a TensorRT
            engine as explicit ``QuantizeLinear``/``DequantizeLinear`` node
            pairs in the ONNX graph, not as a builder precision flag.
        INT4: 4-bit integer (edge / memory-constrained; some accuracy loss).
        FP4_NVFP4: NVIDIA FP4 format (Blackwell; highest throughput). Block
            size 16 with an FP32/FP16/BF16 scale — distinct from the MX
            formats, which scale per 32 elements with an E8M0 exponent.

    Example:
        >>> QuantizationDtype.INT8.value
        'int8'
        >>> QuantizationDtype.FP8.value
        'fp8'
    """

    FP32 = "fp32"
    FP16 = "fp16"
    BF16 = "bf16"
    INT8 = "int8"
    FP8 = "fp8"
    INT4 = "int4"
    FP4_NVFP4 = "fp4_nvfp4"


class QuantizationBackend(str, Enum):
    """Inference backend that will execute the quantized model.

    Attributes:
        PYTORCH: ``torch.quantization`` / ``bitsandbytes`` / ``torchao``.
        ONNX: ``onnxruntime`` with quantization pre-applied at export.
        TENSORRT: NVIDIA TensorRT engine (INT8 / FP8 calibrated).
        GGUF: llama.cpp / ggml GGUF format (CPU and Metal).
        MLX: Apple MLX framework (Apple Silicon only).

    Example:
        >>> QuantizationBackend.PYTORCH.value
        'pytorch'
    """

    PYTORCH = "pytorch"
    ONNX = "onnx"
    TENSORRT = "tensorrt"
    GGUF = "gguf"
    MLX = "mlx"


_SUB_16_BIT_DTYPES = frozenset(
    {
        QuantizationDtype.INT8,
        QuantizationDtype.FP8,
        QuantizationDtype.INT4,
        QuantizationDtype.FP4_NVFP4,
    }
)


# ``hf://org/repo[@rev]`` or ``local://path``: an rSkill's checkpoint reference. Defined here
# because ``QuantizationVariant`` uses it; ``RSkillManifest`` below shares it.
_WEIGHTS_URI_PATTERN = (
    r"^(?:hf:\/\/[A-Za-z0-9][A-Za-z0-9._-]*\/[A-Za-z0-9._-]+(?:@[A-Za-z0-9._-]+)?"
    r"|local:\/\/[A-Za-z0-9._\/-]+)$"
)


class QuantizationVariant(BaseModel):
    """One quantized variant of an rSkill, published in the rSkill's own Hub repo (ADR-0139).

    Attributes:
        backend: Inference backend that runs this variant (``pytorch`` =
            bitsandbytes NF4/int8, ``onnx`` = a quantized ONNX graph, ``gguf``).
            ``tensorrt`` is refused: an engine is compiled for one device, so it is
            built on the target, never published.
        weights_uri: The variant's own pre-quantized checkpoint, a pinned
            ``hf://org/repo@<sha>`` (same form as ``RSkillManifest.weights_uri``).
            ``None`` = quantize the rSkill's default weights at load.
        benchmarks: Results measured at this variant's dtype. The rSkill's own
            ``benchmarks`` describe the default variant only (CLAUDE.md §1.4).

    Example:
        >>> v = QuantizationVariant(weights_uri="hf://OpenRAL/rskill-x@" + "0" * 40)
        >>> v.backend.value, v.weights_uri.endswith("@" + "0" * 40)
        ('pytorch', True)
    """

    model_config = ConfigDict(extra="forbid")

    backend: QuantizationBackend = QuantizationBackend.PYTORCH
    weights_uri: str | None = Field(default=None, pattern=_WEIGHTS_URI_PATTERN)
    benchmarks: dict[str, float] = Field(default_factory=dict)

    @field_validator("weights_uri")
    @classmethod
    def _hub_pack_is_pinned(cls, v: str | None) -> str | None:
        """A Hub pack names an immutable commit (CLAUDE.md §1.8): the variant is that commit.

        A branch or tag (``@main``) is refused: it can move without a manifest change.
        """
        if v is not None and v.startswith("hf://"):
            _, _, rev = v.partition("@")
            if not re.fullmatch(r"[0-9a-f]{40}", rev):
                raise ValueError(
                    f"quantization variant weights_uri {v!r} must pin a full commit sha "
                    "(hf://org/repo@<40-hex sha>)"
                )
        return v

    @field_validator("backend")
    @classmethod
    def _no_device_bound_backend(cls, v: QuantizationBackend) -> QuantizationBackend:
        """A TensorRT engine is built per device from ONNX, never published (ADR-0139)."""
        if v is QuantizationBackend.TENSORRT:
            raise ValueError(
                "a quantization variant cannot be a TensorRT engine: engines are compiled for one "
                "GPU and TensorRT version, so they are built on the target from an ONNX variant "
                "(ADR-0139)"
            )
        return v


class QuantizationConfig(BaseModel):
    """Full specification of how to quantize a skill's model weights.

    Attributes:
        dtype: Target numeric format.
        backend: Inference backend that will execute the model.
        per_channel: Use per-channel (vs per-tensor) quantization.
        calibration_dataset: HuggingFace dataset ID or local path used for
            post-training calibration (INT8 / TensorRT only).
        extra: Backend-specific overrides (e.g. ``{"calibration_steps": 128}``).
            ``extra["pro_dtype"]`` is deprecated (ADR-0139): it is read as
            ``variants={pro_dtype: QuantizationVariant()}`` plus
            ``pro_default=pro_dtype``.
        variants: Quantized variants published with this rSkill, keyed by dtype
            (ADR-0139). ``dtype`` is then the default variant and must be
            fp32, fp16 or bf16, so open can load it. A variant of 8 bits or
            fewer still needs OpenRAL Pro to load (ADR-0123).
        pro_default: The variant to load when OpenRAL Pro's quantization module
            is installed and the run names no dtype. Must be a key of ``variants``.

    Example:
        >>> cfg = QuantizationConfig(dtype=QuantizationDtype.INT8)
        >>> cfg.backend
        <QuantizationBackend.PYTORCH: 'pytorch'>
    """

    dtype: QuantizationDtype = QuantizationDtype.FP32
    backend: QuantizationBackend = QuantizationBackend.PYTORCH
    per_channel: bool = False
    calibration_dataset: str | None = None
    extra: dict[str, object] = Field(default_factory=dict)
    variants: dict[QuantizationDtype, QuantizationVariant] = Field(default_factory=dict)
    pro_default: QuantizationDtype | None = None

    @field_validator("extra")
    @classmethod
    def _check_pro_dtype(cls, v: dict[str, object]) -> dict[str, object]:
        """``extra["pro_dtype"]``, when set, must name a ``QuantizationDtype``."""
        pro = v.get("pro_dtype")
        if pro is not None and (
            not isinstance(pro, str) or pro not in {d.value for d in QuantizationDtype}
        ):
            raise ValueError(
                f"quantization.extra.pro_dtype={pro!r} is not a QuantizationDtype "
                f"({sorted(d.value for d in QuantizationDtype)})"
            )
        return v

    @model_validator(mode="after")
    def _check_variants(self) -> QuantizationConfig:
        """Read the deprecated ``extra.pro_dtype``, then check the variants and ``pro_default``.

        The legacy key is moved, not copied: it leaves a copy of ``extra`` so the
        config round-trips through ``model_dump``. A legacy config keeps loading as
        before, including one whose default is already sub-16-bit; the
        open-loadable-default rule applies to ``variants`` declared directly.
        """
        pro = self.extra.get("pro_dtype")
        legacy = pro is not None
        if legacy:
            if self.variants or self.pro_default is not None:
                raise ValueError(
                    "quantization.extra.pro_dtype is replaced by variants + pro_default "
                    "(ADR-0139); "
                    "declare one or the other, not both"
                )
            warnings.warn(
                "quantization.extra.pro_dtype is deprecated (ADR-0139): declare "
                f"variants: {{{pro}: {{}}}} and pro_default: {pro}",
                DeprecationWarning,
                stacklevel=2,
            )
            dtype = QuantizationDtype(str(pro))
            self.extra = {k: v for k, v in self.extra.items() if k != "pro_dtype"}
            if dtype != self.dtype:
                self.variants = {dtype: QuantizationVariant()}
                self.pro_default = dtype
        if self.variants and not legacy and self.dtype in _SUB_16_BIT_DTYPES:
            raise ValueError(
                f"quantization.dtype={self.dtype.value!r} with variants: the default variant "
                "must be "
                "fp32, fp16 or bf16 so open can load it; declare the quantized one under variants "
                "(ADR-0139)"
            )
        if self.dtype in self.variants:
            raise ValueError(
                f"quantization.variants lists {self.dtype.value!r}, the default dtype; a variant "
                "is a precision other than the default"
            )
        if self.pro_default is not None and self.pro_default not in self.variants:
            raise ValueError(
                f"quantization.pro_default={self.pro_default.value!r} is not a declared variant "
                f"({sorted(d.value for d in self.variants)})"
            )
        return self

    def runtime_dtype(self, *, pro_installed: bool = False) -> QuantizationDtype:
        """The dtype loaded when the run names none: ``pro_default`` under Pro, else ``dtype``.

        Example:
            >>> cfg = QuantizationConfig(dtype="bf16", variants={"int4": {}}, pro_default="int4")
            >>> cfg.runtime_dtype().value, cfg.runtime_dtype(pro_installed=True).value
            ('bf16', 'int4')
        """
        if pro_installed and self.pro_default is not None:
            return self.pro_default
        return self.dtype

    def declares(self, dtype: QuantizationDtype) -> bool:
        """Whether this rSkill ships ``dtype``: the default or a declared variant.

        A config with no ``variants`` declares only its ``dtype``; callers that
        allow free per-run overrides for such legacy manifests check
        ``variants`` themselves.

        Example:
            >>> cfg = QuantizationConfig(dtype="bf16", variants={"int4": {}})
            >>> cfg.declares(QuantizationDtype.INT4), cfg.declares(QuantizationDtype.INT8)
            (True, False)
        """
        return dtype == self.dtype or dtype in self.variants


class DeviceInfo(BaseModel):
    """Snapshot of the host compute capabilities used for runtime selection.

    Attributes:
        device_str: PyTorch-style device string (``"cpu"``, ``"cuda:0"``, ``"mps"``).
        gpu_memory_bytes: Total GPU VRAM in bytes (0 if CPU-only).
        cuda_compute_capability: CUDA compute capability major/minor pair.
        cpu_count: Logical CPU count.
        arch: CPU architecture string.

    Example:
        >>> info = DeviceInfo(device_str="cpu")
        >>> info.gpu_memory_bytes
        0
    """

    device_str: str = "cpu"
    gpu_memory_bytes: int = 0
    cuda_compute_capability: tuple[int, int] | None = None
    cpu_count: int = 1
    arch: str = "x86_64"


# ─── Skill lifecycle ────────────────────────────────────────────────────────────


class RSkillState(str, Enum):
    """Primary lifecycle states for a Skill node.

    Matches the ROS 2 Managed Node state machine with openral extensions.

    States
    ------
    ``unconfigured``
        Initial state.  Weights are not loaded.
    ``inactive``
        Configured and weights loaded; not yet warmed up.  Accepts no actions.
    ``active``
        Ready to execute.  ``step()`` may be called.
    ``finalized``
        Terminal state after ``shutdown()``.  Cannot transition further.
    ``error``
        Unrecoverable failure.  Requires external intervention.
    """

    UNCONFIGURED = "unconfigured"
    INACTIVE = "inactive"
    ACTIVE = "active"
    FINALIZED = "finalized"
    ERROR = "error"


class RSkillInfo(BaseModel):
    """Snapshot of a Skill's runtime state — published on ``/skill/<name>/info``.

    Attributes:
        name: rSkill name (e.g. ``"noop_skill"``).
        version: SemVer string.
        state: Current primary lifecycle state.
        weights_loaded: Whether model weights have been loaded into memory.
        quantized: Whether weights have been quantized for the target runtime.
        warmed_up: Whether the model has been warmed up (first inference run).
        embodiment_tags: Embodiment tags from the skill manifest.
        role: rSkill role: ``"s1"`` (fast policy) or ``"s2"`` (slow reasoning).
            S0 cerebellar control is never an rSkill (it ships as ros2_control
            controllers), so there is no ``"s0"``.
        latency_budget_ms: Maximum allowed inference latency in milliseconds.
        last_inference_ms: Actual latency of the most recent ``step()`` call.
        error_msg: Human-readable error description when ``state == "error"``.
        stamp_ns: Timestamp of this snapshot in nanoseconds.

    Example:
        >>> info = RSkillInfo(name="hello", version="0.1.0", state=RSkillState.UNCONFIGURED)
        >>> info.weights_loaded
        False
        >>> info.state
        <RSkillState.UNCONFIGURED: 'unconfigured'>
    """

    name: str
    version: str = "0.1.0"
    state: RSkillState = RSkillState.UNCONFIGURED
    weights_loaded: bool = False
    quantized: bool = False
    warmed_up: bool = False
    embodiment_tags: list[str] = Field(default_factory=list)
    role: Literal["s1", "s2"] = "s1"
    latency_budget_ms: float | None = None
    last_inference_ms: float | None = None
    error_msg: str | None = None
    stamp_ns: int = 0


# ─── rSkill package manifest ──────────────────────────────────────────────────
#
# An ``rSkill`` is the *packaged, signed, capability-tagged distribution
# format* for a robot skill (CLAUDE.md §3 rSkill packaging / RFC §1.4, §8.7).  One HF Hub
# repo per rSkill, containing weights + ``rskill.yaml`` + optional engine
# files + ``README.md`` with a runnable example.
#
# This is **distinct from** the runtime ``Skill`` ABC (see
# ``openral_rskill.Skill``) and the ``RSkillInfo`` runtime snapshot above:
#   - ``Skill``         : in-process lifecycle node (S0/S1/S2 ABC).
#   - ``RSkillInfo``     : runtime state snapshot of a live ``Skill``.
#   - ``RSkillManifest``: on-disk / Hub-side package descriptor.


class RSkillLicensePosture(str, Enum):
    """License posture surfaced at install time (CLAUDE.md §3 VLA license matrix)."""

    APACHE_2_0 = "apache-2.0"
    MIT = "mit"
    BSD = "bsd"
    # Research use only, or commercial terms not confirmed (pi0.6, pi0.7).
    PERMISSIVE_RESEARCH = "permissive_research"
    NVIDIA_NON_COMMERCIAL = "nvidia_non_commercial"  # GR00T N1 / N1.5 / N1.6 weights
    NVIDIA_OPEN_MODEL = "nvidia_open_model"  # GR00T N1.7+ — Open Model License, commercial OK
    RLWRLD_NON_COMMERCIAL = "rlwrld_non_commercial"  # RLDX-1 weights
    CC_BY_NC_SA_4_0 = "cc-by-nc-sa-4.0"  # InternVLA-N1 weights (InternRobotics)
    FLUX_NON_COMMERCIAL = "flux_non_commercial"  # Open Vision Banana (FLUX.2 [klein]) weights
    # LFM Open License v1.0 (LiquidAI LFM2 derivatives, e.g. NaT VLA): commercial use only for
    # organizations under $10M annual revenue. Treated as not commercial-allowed (the
    # loader needs OPENRAL_ALLOW_NONCOMMERCIAL=1 for a commercial deploy, and logs it).
    LFM_OPEN_1_0 = "lfm1.0"
    # OpenMDW 1.1 (Linux Foundation; NVIDIA Cosmos 3 weights): commercial and
    # non-commercial use permitted, keep the license and NOTICE when redistributing.
    OPENMDW_1_1 = "openmdw-1.1"
    # Apple Machine Learning Research Model License (Depth Pro 2 weights): research use
    # only, no commercial product, revocable; redistribution keeps the license + notice.
    APPLE_AMLR = "apple-amlr"
    # Llama 2 Community License (OpenVLA derivatives): commercial use under 700M monthly
    # active users and Meta's Acceptable Use Policy. Treated as not commercial-allowed: whoever
    # deploys has to accept those terms (OPENRAL_ALLOW_NONCOMMERCIAL=1).
    LLAMA_2 = "llama2"
    # Gemma Terms of Use (PaliGemma derivatives: pi0, pi0-FAST, pi0.5): commercial use permitted
    # under Google's Prohibited Use Policy; redistribution carries the terms and a notice, which
    # tools/rskill_publisher.py adds. For these models it rests on openpi's licence files and
    # the maintainer's decision, not on a confirmation by Physical Intelligence.
    GEMMA = "gemma"
    PROPRIETARY = "proprietary"  # vendor terms: SAM 3, Helix, Skild, Gemini Robotics
    UNKNOWN = "unknown"

    @property
    def allows_commercial_use(self) -> bool:
        """Whether weights under this posture may be deployed commercially.

        The one source every consumer reads (the loader's license guard, the model
        card, the SKILL.md discovery view): ``apache-2.0`` / ``mit`` / ``bsd``,
        ``nvidia_open_model`` (GR00T N1.7+), ``openmdw-1.1`` (NVIDIA Cosmos 3) and
        ``gemma`` (π0, π0-FAST and π0.5, under the Gemma Prohibited Use Policy).
        Every other posture, ``unknown`` included, is conservatively False.

        Example:
            >>> RSkillLicensePosture.OPENMDW_1_1.allows_commercial_use
            True
            >>> RSkillLicensePosture.LFM_OPEN_1_0.allows_commercial_use
            False
        """
        return self in _LICENSES_ALLOWING_COMMERCIAL


class RSkillRuntime(str, Enum):
    """Inference runtime hint declared in the manifest (RFC §7.3)."""

    PYTORCH = "pytorch"
    ONNX = "onnx"
    TENSORRT = "tensorrt"
    TRT_LLM = "trt_llm"
    VLLM = "vllm"
    GGUF = "gguf"
    MLX = "mlx"
    JAX = "jax"


class RSkillLatencyBudget(BaseModel):
    """Per-stage latency budget declared in ``rskill.yaml``.

    Attributes:
        per_chunk_ms: End-to-end ``step()`` budget.  CI fails if exceeded on
            the reference host (CLAUDE.md §2).
        warmup_ms: Maximum allowed warm-up time during ``activate()``.
        load_ms: Maximum allowed weight-load time during ``configure()``.
        max_execution_s: Total execution budget for one ``execute_rskill`` goal, in graph-clock
            seconds under ``use_sim_time``, else wall. A VLA policy never self-terminates (only
            wrapped-ROS skills raise ``ROSRskillGoalSatisfied``), so a deploy
            dispatch with ``deadline_s=0`` (the LLM's "use the manifest default"
            sentinel) would otherwise run forever. The skill_runner resolves
            ``deadline_s<=0`` to this value (or a global default) and aborts the
            goal when it lapses so the reasoner re-evaluates the outcome —
            CLAUDE.md §3 "Deadline fallback mandatory". It is also a ceiling: a
            goal's own ``deadline_s`` above it is capped to it, and the lapsed goal
            ends ``success=False`` (``FAILURE_DEADLINE_MISSED``). ``None`` = fall
            back to the runner's global default, with no ceiling.
    """

    per_chunk_ms: float = Field(gt=0)
    warmup_ms: float | None = Field(default=None, gt=0)
    load_ms: float | None = Field(default=None, gt=0)
    max_execution_s: float | None = Field(default=None, gt=0)


class SensorRequirement(BaseModel):
    """One sensor an rSkill needs the robot to provide.

    Used by ``RSkillManifest.sensors_required`` to declare the inputs
    the policy expects. The compatibility check resolves each entry against
    a ``RobotDescription``'s ``sensors`` list and rejects the pairing
    if no robot sensor satisfies the requirement.

    Resolution rules (in order):

    1. If ``vla_feature_key`` is set, the robot MUST expose exactly one
       sensor with that ``vla_feature_key``. The check then verifies
       ``modality`` matches and (if specified) the sensor's intrinsics meet
       ``min_width`` / ``min_height``.
    2. Otherwise, the robot must expose at least ``count`` sensors of the
       requested ``modality`` (each meeting any specified resolution
       minimum).

    Attributes:
        modality: Required physical modality (``rgb``, ``depth``, ``imu``…).
        vla_feature_key: Optional exact key the VLA expects, e.g.
            ``"observation.images.camera1"``. When set, the robot's matching
            ``SensorSpec.vla_feature_key`` must be identical.
        min_width: Minimum image width in pixels (RGB/depth/IR/stereo only).
        min_height: Minimum image height in pixels.
        count: Number of robot sensors of this modality required when
            ``vla_feature_key`` is unset. Ignored when ``vla_feature_key``
            is provided (a key uniquely identifies one sensor).

    Example:
        >>> SensorRequirement(
        ...     modality=SensorModality.RGB,
        ...     vla_feature_key="observation.images.camera1",
        ...     min_width=224,
        ...     min_height=224,
        ... )  # doctest: +ELLIPSIS
        SensorRequirement(modality=<SensorModality.RGB: 'rgb'>, ...)
    """

    model_config = ConfigDict(extra="forbid")

    modality: SensorModality
    vla_feature_key: str | None = None
    min_width: int | None = Field(default=None, gt=0)
    min_height: int | None = Field(default=None, gt=0)
    count: int = Field(default=1, ge=1)


def _required_rgb_slots(sensors_required: list[SensorRequirement]) -> set[str]:
    """VLA slots named by the RGB ``sensors_required[].vla_feature_key`` entries."""
    return {
        req.vla_feature_key.rsplit(".", 1)[-1]
        for req in sensors_required
        if req.modality == SensorModality.RGB and req.vla_feature_key
    }


class ImagePreprocessing(BaseModel):
    """Per-rSkill image preprocessing contract.

    Properties of how the *checkpoint* was trained against image frames,
    surfaced on the manifest so the sim adapter does not have to learn
    them from a YAML override. ``vla.extra`` overrides on the eval
    config still win — see ``openral_rskill._vla_core.resolve_image_preprocessing``.

    Attributes:
        flip_180: Apply ``torch.flip(t, dims=[1, 2])`` (H+W reversal) to
            every camera frame before the policy forward. SmolVLA / pi05
            LIBERO checkpoints want this on; the RoboCasa checkpoints
            published by RoMALab / DAVIAN-Robotics want it off.
        flip_vertical: Apply ``img[::-1, :, :]`` (vertical-only, H-axis
            reversal) BEFORE any 180° rotation. Mirrors
            ``robocasa.wrappers.gym_wrapper.RoboCasaGymEnv.process_img``,
            which the canonical openpi-robocasa eval applies before
            feeding frames to the policy. Required for
            ``robocasa/robocasa365_checkpoints/pi05_pretrain_human300``
            and its lerobot-converted siblings; the RoMALab MG_300
            checkpoint does NOT want this flip.
        input_template: Format string used to name image tensors in the
            policy input batch — for example ``"observation.images.{cam}"``
            for SmolVLA / pi05 RoMALab vs ``"observation.image.{cam}"``
            for ruiname/pi05-robocasa-10tasks-200k.
        aliases: Per-checkpoint rename map from a VLA *slot* (the
            ``vla_feature_key`` suffix a ``sensors_required`` entry names,
            e.g. ``camera1``) to the *model*'s expected input feature name
            (e.g. ``image``). Keys are slots — never sensor or scene camera
            names — so the map means the same thing on ``openral sim run``,
            ``deploy sim`` and ``deploy run`` (see ``sensor_name_to_slot``);
            ``unknown_alias_slots`` reports keys that break this rule. Empty
            means pass through unchanged. SmolVLA / pi05 LIBERO want
            ``{"camera1": "image", "camera2": "image2"}``.
        norm_tag: Normalization statistics tag for policies that use
            multiple checkpoints or training distributions (e.g. MolmoAct2
            with ``norm_tag="so100_so101_molmoact2"`` for SO-100/101
            finetuned weights). Optional; ``None`` means the adapter's
            default tag applies. Used by ``predict_action`` methods to
            select the right norm_stats entry at inference time.
        image_max_crops: Cap on the number of image tiles a multi-crop
            image processor (Molmo / MolmoAct2 family) produces per camera
            frame. Each extra 378px crop adds ~182 pooled image tokens and
            attention cost is quadratic in the token count, so this is the
            primary *activation*-memory lever (the NF4 weights are fixed at
            ~3.5 GiB; what overflows an 8 GiB card is the crop activations).
            Optional; ``None`` keeps the checkpoint's own default (8 for
            MolmoAct2). A per-rollout ``vla.extra["image_max_crops"]`` (or
            the ``OPENRAL_MOLMOACT2_MAX_CROPS`` env) still overrides this
            per-checkpoint default. Must be ``>= 1`` when set.
        resize_width: Exact checkpoint input width. When set with
            ``resize_height``, adapters resize the source frame before
            policy inference. This lets a high-resolution detector feed coexist
            with a policy trained at a lower native render size.
        resize_height: Exact checkpoint input height; must be set together
            with ``resize_width``.
    """

    model_config = ConfigDict(extra="forbid")

    flip_180: bool = False
    flip_vertical: bool = False
    input_template: str = "observation.images.{cam}"
    aliases: dict[str, str] = Field(default_factory=dict)
    norm_tag: str | None = None
    image_max_crops: int | None = Field(default=None, ge=1)
    resize_width: int | None = Field(default=None, gt=0)
    resize_height: int | None = Field(default=None, gt=0)

    @model_validator(mode="after")
    def _validate_resize_pair(self) -> ImagePreprocessing:
        if (self.resize_width is None) != (self.resize_height is None):
            raise ValueError(
                "ImagePreprocessing.resize_width and resize_height must be set together"
            )
        return self

    def unknown_alias_slots(self, sensors_required: list[SensorRequirement]) -> list[str]:
        """Alias keys that are not a slot declared by ``sensors_required``.

        Example:
            >>> req = SensorRequirement(
            ...     modality=SensorModality.RGB, vla_feature_key="observation.images.camera1"
            ... )
            >>> ImagePreprocessing(aliases={"camera1": "image", "top": "x"}).unknown_alias_slots(
            ...     [req]
            ... )
            ['top']
        """
        declared = _required_rgb_slots(sensors_required)
        return [key for key in self.aliases if key not in declared]


_REGISTRY_ID_PATTERN = r"^[a-z][a-z0-9_]*$"
"""Shape of an open registry identifier (``StateLayout``, ``EmbodimentTag``,
``BenchmarkName``, ``ModelFamily``): lower-case snake_case, leading letter.

These four ids used to be closed ``Literal`` sets, so adding a robot, a policy
family, a benchmark suite or a state layout meant editing this module. They are
now OPEN, pattern-validated strings; membership is checked where the registry
lives (``openral_sim.POLICIES``, ``openral_state_adapter.registered_layouts``,
``robots/*/robot.yaml``, ``benchmarks/*.yaml``) and by the in-tree CI guard
``tests/unit/test_manifest_registry_ids.py``. The pattern still rejects the
malformed spellings (hyphens, upper case, empty, leading digit)."""

StateLayout: TypeAlias = Annotated[str, StringConstraints(pattern=_REGISTRY_ID_PATTERN)]
"""Per-checkpoint proprioception layout id (open; ``_REGISTRY_ID_PATTERN``).

Membership is NOT checked here: a task-space layout without a registered
assembler is dropped by the reasoner palette and refused by
``openral_state_adapter.assemble_state`` (``ROSConfigError``); CI checks every
in-tree manifest layout against ``registered_layouts()`` plus the sim adapters'
layout maps.

In-tree layouts:

* ``smolvla_9d``, ``human300_16d``, ``gr1``, ``rc365``.
* ``simpler_widowx`` matches RLWRLD/RLDX-1-FT-SIMPLER-WIDOWX's ``bridge_orig``
  modality config (8 scalar state keys, single ``video.image_0`` camera,
  Bridge-data orientation rotation). ``simpler_google`` matches
  RLWRLD/RLDX-1-FT-SIMPLER-GOOGLE's ``fractal20220817_data`` modality config
  (8 scalar state keys including a 4-D quaternion in ``state.r{x,y,z,w}``,
  single ``video.image`` camera, sticky-gripper postprocessing).
* ``libero_eef8d`` — LIBERO 8-D task-space proprio ``eef_pos(3) ‖
  eef_axisangle(3) ‖ gripper_qpos(2)`` in the world frame, what the
  lerobot/smolvla_libero, pi05-libero and xvla-libero checkpoints were trained
  on. The benchmark (``openral sim run``) supplies it directly; deploy
  assembles it from live TF (EE pose) + JointState (gripper) via the
  ``libero_eef8d`` assembler. Without it the runner would feed raw joint-space
  state to a task-space policy.

A layout names the SHAPE the checkpoint was trained on — field order,
frame convention, gripper encoding, quaternion handedness. The per-robot
SOURCE bindings (which TF frame is "the EE", which joint names are "the
gripper") live on ``StateContractBindings``. The
``openral_state_adapter`` registry maps each layout id to an assembler
function that joins shape + bindings + live JointState + live TF.
"""


WRAPPED_TASK_SPACE_LAYOUTS: frozenset[StateLayout] = frozenset(
    {"rc365", "human300_16d", "libero_eef8d"},
)
"""Layouts that are TASK-space composites (Cartesian poses + gripper widths),
NOT one-scalar-per-joint. These layouts REQUIRE
``StateContract.bindings`` to name the source TF frames + JointState
entries — the cross-validator on ``StateContract`` enforces this at
manifest load. The remaining layouts (``smolvla_9d``, ``gr1``,
``simpler_*``) are joint-space slices (potentially across multiple
controller groups, as in GR1's 29-D waist+arms+hands composite) that the
runner serves verbatim from ``observation.joint_state.position``; a
robot.yaml with the matching joint count dispatches them without an
assembler.
"""


class StateContractBindings(BaseModel):
    """Per-robot source bindings for an rSkill's `state_contract.layout`.

    Symmetric to ``ControlModeSemantics`` on the action side
    (``joint_order`` + ``reference_frame`` + ``gripper_convention``):
    the rSkill manifest names the *shape* via ``StateContract.layout``;
    these bindings name the *sources* on the deploying robot. The
    layout-adapter registry (``openral_state_adapter``) joins shape +
    bindings + live ``sensor_msgs/JointState`` + live ``/tf`` into
    the per-checkpoint state vector.

    Bindings are required for layouts in ``WRAPPED_TASK_SPACE_LAYOUTS``
    and forbidden otherwise (the joint-space layouts have no source to
    parameterise).

    Attributes:
        eef_frame: tf2 link name of the end effector
            (e.g. ``"panda_hand"``). Required for any layout reading
            EE position / orientation.
        base_frame: tf2 link name of the mobile base
            (e.g. ``"base_link"``). Required for any layout reading
            base position / orientation OR base-relative EE poses.
        world_frame: tf2 root frame the base pose is expressed in
            (default ``"map"`` — slam_toolbox publishes ``map → odom →
            base_link``). Set to ``"odom"`` for deployments without SLAM.
        gripper_qpos_joints: ``JointState.name`` entries whose positions
            populate the gripper-width slot(s) of the layout, in the
            order the policy expects (e.g. ``["panda_finger_joint1",
            "panda_finger_joint2"]``). Empty for grasper-less robots
            or layouts without a gripper slot.
        quaternion_convention: Component order of any quaternion in the
            assembled vector. ROS / TF2 default is ``"xyzw"`` (the
            ``geometry_msgs/Quaternion`` field order). Some upstream
            checkpoints expect ``"wxyz"`` — declare it here so the
            assembler permutes once, at the boundary.
    """

    model_config = ConfigDict(extra="forbid")

    eef_frame: str | None = None
    base_frame: str | None = None
    world_frame: str | None = "map"
    gripper_qpos_joints: list[str] = Field(default_factory=list)
    quaternion_convention: Literal["xyzw", "wxyz"] = "xyzw"


class StateContract(BaseModel):
    """Per-rSkill state-vector contract.

    Surfaces the proprioception layout the *checkpoint* was trained
    against so the runtime adapter does not have to learn it from a
    YAML override.

    Attributes:
        layout: Named proprioception layout — see ``StateLayout``.
            LIBERO / MetaWorld / pusht / aloha leave this ``None`` and
            consume the raw joint-position vector directly.
        dim: Explicit state dimension override. The runtime adapter
            clips or pads the env state vector to this width before
            handing it to the policy.
        bindings: Per-robot source bindings — TF frame names + JointState
            entries the runtime adapter pulls values from. REQUIRED when
            ``layout`` is in ``WRAPPED_TASK_SPACE_LAYOUTS``,
            FORBIDDEN otherwise (joint-space layouts have no source to
            parameterise).
    """

    model_config = ConfigDict(extra="forbid")

    layout: StateLayout | None = None
    dim: int | None = Field(default=None, gt=0)
    bindings: StateContractBindings | None = None

    @model_validator(mode="after")
    def _validate_bindings(self) -> StateContract:
        if self.layout in WRAPPED_TASK_SPACE_LAYOUTS:
            if self.bindings is None:
                raise ValueError(
                    f"StateContract.layout={self.layout!r} is a wrapped task-space "
                    "layout and REQUIRES `bindings` to name the per-robot TF "
                    "frames + JointState entries.",
                )
            # Layout-specific binding requirements (the registry's
            # assemblers read these; if absent the assembler would raise
            # at runtime — surface the missing-field at manifest load).
            if self.layout in {"human300_16d", "rc365"}:
                missing = [
                    name
                    for name in ("eef_frame", "base_frame")
                    if getattr(self.bindings, name) is None
                ]
                if missing:
                    raise ValueError(
                        f"StateContract.layout={self.layout!r} requires "
                        f"bindings.{', bindings.'.join(missing)} — these "
                        f"layouts include EE and base poses.",
                    )
            elif self.layout == "libero_eef8d":
                # Absolute world-frame EE pose + gripper — needs eef_frame and
                # at least one gripper joint; base_frame is irrelevant (the
                # franka is fixed-base, the pose is taken in the world frame).
                if self.bindings.eef_frame is None:
                    raise ValueError(
                        "StateContract.layout='libero_eef8d' requires "
                        "bindings.eef_frame — it reads the world-frame EE pose.",
                    )
                if not self.bindings.gripper_qpos_joints:
                    raise ValueError(
                        "StateContract.layout='libero_eef8d' requires "
                        "bindings.gripper_qpos_joints (1 parallel-gripper joint "
                        "or 2 per-finger joints) for the gripper slot.",
                    )
        elif self.bindings is not None:
            raise ValueError(
                f"StateContract.layout={self.layout!r} is a joint-space "
                "layout; `bindings` must be omitted (it would have no effect).",
            )
        return self


class ActionSlot(BaseModel):
    """One contiguous slice of an rSkill's action vector.

    The skill_runner reads ``ActionContract.slots`` and emits one
    typed ``Action`` per non-discard slot per step. All actions
    inherit the parent step's ``trace_id`` so the safety supervisor
    and downstream telemetry can join them post-hoc.

    Attributes:
        range: Inclusive ``[start, end]`` indices into the flat policy
            action vector. ``range[0]`` must be ≤ ``range[1]``; both
            must fall within ``[0, ActionContract.dim)``.
        control_mode: The ``ControlMode`` the slice is routed to.
            The HAL whitelist on the target robot must include this
            mode (the palette filter rejects the rSkill at install
            time otherwise). ``None`` only when ``discard`` is
            ``True``.
        discard: When ``True`` the slice is dropped silently — used
            for dataset artefacts like RoboCasa365's torso
            placeholder dim or paired gripper channels. The slot
            still occupies its range so coverage validation works;
            no ``Action`` is emitted.
        ee: End-effector name from the robot's
            ``RobotDescription.end_effectors`` /
            ``RobotDescription.joints``. REQUIRED for
            ``CARTESIAN_*`` modes (the pose is computed in the named
            EE's frame) and for ``GRIPPER_*`` modes (names the
            actuator). FORBIDDEN for ``BODY_TWIST`` and
            ``JOINT_POSITION``.
        frame: tf2 frame name. REQUIRED for cartesian + body-twist
            modes (the slice's bytes are expressed in this frame).
            FORBIDDEN for joint-position and gripper modes.
        joint_names: Robot joint names this slice targets, in slot
            order. REQUIRED for ``JOINT_POSITION`` / ``JOINT_VELOCITY``
            / ``JOINT_TORQUE`` when the slot covers fewer than all
            robot joints; FORBIDDEN for non-joint modes. Length must
            equal ``range[1] - range[0] + 1``.
        input_bounds: Optional inclusive controller-input bounds. The
            skill runner clips this slot before safety and HAL dispatch,
            matching native controllers that clip normalized policy
            outputs before applying physical scaling.
    """

    model_config = ConfigDict(extra="forbid")

    range: tuple[int, int]
    control_mode: ControlMode | None = None
    discard: bool = False
    ee: str | None = None
    frame: str | None = None
    joint_names: list[str] = Field(default_factory=list)
    input_bounds: tuple[float, float] | None = None

    @model_validator(mode="after")
    def _validate_slot(self) -> ActionSlot:  # noqa: PLR0912, PLR0915  # reason: validates each control-mode slot's field requirements; one branch per mode family
        lo, hi = self.range
        if lo > hi:
            raise ValueError(f"ActionSlot.range must satisfy start <= end; got [{lo}, {hi}]")
        if lo < 0:
            raise ValueError(f"ActionSlot.range start must be >= 0; got {lo}")
        if self.discard:
            if self.control_mode is not None:
                raise ValueError(
                    "ActionSlot: discard=True is mutually exclusive with control_mode "
                    f"(got {self.control_mode!r})"
                )
            if (
                self.ee is not None
                or self.frame is not None
                or self.joint_names
                or self.input_bounds is not None
            ):
                raise ValueError(
                    "ActionSlot: discard=True forbids ee / frame / joint_names / input_bounds "
                    "(no routing target needed for a discarded slice)"
                )
            return self
        if self.control_mode is None:
            raise ValueError("ActionSlot: control_mode is required when discard is False")
        if self.input_bounds is not None:
            input_min, input_max = self.input_bounds
            if not math.isfinite(input_min) or not math.isfinite(input_max):
                raise ValueError("ActionSlot.input_bounds values must be finite")
            if input_min >= input_max:
                raise ValueError(
                    "ActionSlot.input_bounds must satisfy min < max; "
                    f"got [{input_min}, {input_max}]"
                )
        # Per-mode field requirements.
        mode = self.control_mode
        width = hi - lo + 1
        if mode in _JOINT_MODES:
            if self.ee is not None:
                raise ValueError(f"ActionSlot[{mode.value}]: ee is forbidden")
            if self.frame is not None:
                raise ValueError(f"ActionSlot[{mode.value}]: frame is forbidden")
            if self.joint_names and len(self.joint_names) != width:
                raise ValueError(
                    f"ActionSlot[{mode.value}]: joint_names length "
                    f"({len(self.joint_names)}) must equal slot width ({width})"
                )
        elif mode in _CARTESIAN_MODES:
            if self.ee is None:
                raise ValueError(f"ActionSlot[{mode.value}]: ee is required")
            if self.frame is None:
                raise ValueError(f"ActionSlot[{mode.value}]: frame is required")
            if self.joint_names:
                raise ValueError(f"ActionSlot[{mode.value}]: joint_names is forbidden")
        elif mode is ControlMode.BODY_TWIST:
            if self.ee is not None:
                raise ValueError("ActionSlot[body_twist]: ee is forbidden")
            if self.frame is None:
                raise ValueError("ActionSlot[body_twist]: frame is required")
            if self.joint_names:
                raise ValueError("ActionSlot[body_twist]: joint_names is forbidden")
        elif mode in _GRIPPER_MODES:
            if self.ee is None:
                raise ValueError(f"ActionSlot[{mode.value}]: ee is required")
            if self.frame is not None:
                raise ValueError(f"ActionSlot[{mode.value}]: frame is forbidden")
            if self.joint_names:
                raise ValueError(f"ActionSlot[{mode.value}]: joint_names is forbidden")
        elif mode is ControlMode.COMPOSITE_MODE:
            # Sim-only multiplexer flag, 1-D, no ee/frame/joints.
            if width != 1:
                raise ValueError(f"ActionSlot[composite_mode]: slot width must be 1; got {width}")
            if self.ee is not None:
                raise ValueError("ActionSlot[composite_mode]: ee is forbidden")
            if self.frame is not None:
                raise ValueError("ActionSlot[composite_mode]: frame is forbidden")
            if self.joint_names:
                raise ValueError("ActionSlot[composite_mode]: joint_names is forbidden")
        return self


_JOINT_MODES: frozenset[ControlMode] = frozenset(
    {ControlMode.JOINT_POSITION, ControlMode.JOINT_VELOCITY, ControlMode.JOINT_TORQUE}
)
_CARTESIAN_MODES: frozenset[ControlMode] = frozenset(
    {ControlMode.CARTESIAN_POSE, ControlMode.CARTESIAN_DELTA, ControlMode.CARTESIAN_TWIST}
)
_GRIPPER_MODES: frozenset[ControlMode] = frozenset(
    {ControlMode.GRIPPER_BINARY, ControlMode.GRIPPER_POSITION}
)


class JointCalibration(BaseModel):
    """Per-joint affine from robot units to a checkpoint's policy units.

    ``policy = scale * robot + offset``, where ``robot`` is the openral unit of
    the joint (radians for an arm joint, the manifest's normalized ``[0, 1]``
    jaw fraction for a gripper). It is a property of the TRAINING DATA, so it
    lives on the rSkill manifest (``ActionContract.joint_calibration``) and is
    honored by ``openral_rskill._policy_io.PolicyIOCodec`` on both the state fed
    in and the action out. LeIsaac's SO-101 recordings, for example, store
    ``lerobot = (deg - jl0) / (jl1 - jl0) * (ml1 - ml0) + ml0`` per joint.

    Example:
        >>> JointCalibration(scale=57.29578).offset
        0.0
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    scale: float
    offset: float = 0.0

    @model_validator(mode="after")
    def _finite_nonzero(self) -> JointCalibration:
        if not (math.isfinite(self.scale) and math.isfinite(self.offset)) or self.scale == 0.0:
            raise ValueError(
                f"JointCalibration needs a finite non-zero scale and a finite offset; "
                f"got scale={self.scale}, offset={self.offset}"
            )
        return self


class ActionContract(BaseModel):
    """Per-rSkill action-vector contract.

    Mirrors ``StateContract`` for the action side. Carries the
    output dimensionality the checkpoint emits so the dataset bridge
    (and any downstream consumer) can bind the LeRobot v3 ``action``
    feature shape without consulting the sim or hardware adapter.

    The sim-specific action contract belongs on the
    per-checkpoint rSkill manifest, not on the physical
    ``RobotDescription`` (the same Franka emits 7-D delta-EEF on
    LIBERO vs 8-D joint pos on a hardware deploy).

    Attributes:
        dim: Dimensionality of the action vector emitted by
            ``Skill.step()`` / ``PolicyAdapter.step()``. Required when
            this contract is set.
        representation: Optional named representation (mirrors
            ``ActionSpec.representation``). When set, downstream
            consumers can map between equivalent representations
            (e.g. ``joint_positions`` → ``delta_ee_6d_plus_gripper``).
        slots: Declarative slot layout. When set, every
            index in ``[0, dim)`` must be covered by exactly one
            ``ActionSlot`` (no gaps, no overlaps). The
            skill_runner reads this to dispatch slices of the policy
            vector onto typed ``Action`` objects. When ``None``,
            the runner falls back to the legacy single-Action path
            (one implicit ``JOINT_POSITION`` slot covering the whole
            vector). Manifests carrying ``slots`` are exempt from the
            ``dim <= len(robot.joints)`` invariant because
            the slot decoder gives a typed contract per slice instead.
        cartesian_delta_scale: Per-axis physical range for a normalized
            Cartesian controller. Predictive safety applies
            ``clip(raw, -1, 1) * scale``. ``None`` means identity (the policy
            already emits physical units).
        joint_names: The checkpoint's joint order on the whole-vector joint
            path, spelled as ``RobotDescription.joints`` names (matched BY NAME
            by ``openral_rskill._policy_io.PolicyIOCodec``). ``None`` means the
            codec derives the order from the checkpoint's own feature names, or
            identity. Forbidden together with ``slots`` (each JOINT_* slot
            carries its own ``joint_names``).
        gripper_scale: Policy-unit gripper value per robot-unit value. The HAL
            gripper contract is a normalized ``[0, 1]`` jaw fraction; a LeRobot
            SO-ARM checkpoint's gripper channel is ``[0, 100]`` → ``100.0``.
            Applied by the codec on BOTH the joint and the slot path.
        joint_calibration: Per robot joint name, the ``JointCalibration`` affine
            (``policy = scale * robot + offset``) the checkpoint's state and action
            are in. Joints it names bypass ``joint_units`` / ``gripper_scale``
            (unnamed joints keep them). Forbidden with ``slots`` and with a
            ``gripper_scale`` other than 1.0 (two gripper maps would contradict).
        control_freq_hz: The rate (Hz) the checkpoint was trained to be
            executed at — one action-chunk row per control period. ``None`` =
            undeclared (the runner uses the robot's
            ``action_spec.control_freq_hz`` unchecked). When declared, the skill
            runner refuses a goal whose tick rate differs: there is no temporal
            resampler, and executing a 15 Hz policy at 30 Hz doubles its
            commanded speed.
    """

    model_config = ConfigDict(extra="forbid")

    dim: int = Field(gt=0)
    representation: ActionRepresentation | None = None
    control_freq_hz: float | None = Field(default=None, gt=0.0)
    slots: list[ActionSlot] | None = None
    cartesian_delta_scale: tuple[float, ...] | None = None
    joint_names: list[str] | None = None
    gripper_scale: float = Field(default=1.0, gt=0.0)
    # Angular convention the checkpoint's joint state/action are in. openral's
    # Action/JointState contract is radians, so the skill_runner converts
    # deg↔rad at the policy boundary when this is DEGREES. When None the runner
    # falls back to a fragile stats-magnitude heuristic — declare it explicitly
    # for joint-position checkpoints (a wrong guess sends ~57x commands and the
    # arm slams its limits). Governs BOTH the state fed in and the action out.
    joint_units: JointUnits | None = None
    joint_calibration: dict[str, JointCalibration] | None = None

    @model_validator(mode="after")
    def _validate_joint_calibration(self) -> ActionContract:
        if self.joint_calibration is None:
            return self
        if not self.joint_calibration:
            raise ValueError("ActionContract.joint_calibration must be omitted or non-empty")
        if self.slots is not None:
            raise ValueError(
                "ActionContract.joint_calibration applies to the whole-vector joint path; "
                "it is not supported together with slots"
            )
        if self.gripper_scale != 1.0:
            raise ValueError(
                "ActionContract.joint_calibration and gripper_scale both map the gripper; "
                "calibrate the gripper joint in joint_calibration and drop gripper_scale"
            )
        return self

    @model_validator(mode="after")
    def _validate_joint_names(self) -> ActionContract:
        names = self.joint_names
        if names is None:
            return self
        if self.slots is not None:
            raise ValueError(
                "ActionContract.joint_names applies to the whole-vector joint path; "
                "with slots, declare joint_names on each JOINT_* ActionSlot instead"
            )
        if len(names) != self.dim:
            raise ValueError(
                f"ActionContract.joint_names has {len(names)} entries but dim={self.dim}"
            )
        if len(set(names)) != len(names):
            raise ValueError(f"ActionContract.joint_names has duplicates: {names!r}")
        return self

    @model_validator(mode="after")
    def _validate_slots_cover_dim(self) -> ActionContract:
        if self.slots is not None:
            if not self.slots:
                raise ValueError(
                    "ActionContract.slots: must be omitted (None) or a non-empty list; "
                    "empty lists silently lose the whole policy vector"
                )
            # Range bounds vs dim.
            for slot in self.slots:
                lo, hi = slot.range
                if hi >= self.dim:
                    raise ValueError(
                        f"ActionContract.slots: slot range [{lo}, {hi}] exceeds "
                        f"action_contract.dim={self.dim}"
                    )
            # Coverage: every index in [0, dim) appears in exactly one slot. Walk the
            # sorted intervals so the work scales with the slot count, not with a
            # manifest-supplied dim.
            ranges = sorted(slot.range for slot in self.slots)
            missing: list[tuple[int, int]] = []
            overlapping: list[tuple[int, int]] = []
            next_free = 0  # one past the highest index covered so far
            for lo, hi in ranges:
                if lo > next_free:
                    missing.append((next_free, lo - 1))
                elif lo < next_free:
                    overlapping.append((lo, min(hi, next_free - 1)))
                next_free = max(next_free, hi + 1)
            if next_free < self.dim:
                missing.append((next_free, self.dim - 1))
            if missing:
                raise ValueError(
                    f"ActionContract.slots: index ranges {missing!r} are not covered by any "
                    f"slot (dim={self.dim}). Declare a discard slot for unused channels."
                )
            if overlapping:
                raise ValueError(
                    f"ActionContract.slots: index ranges {overlapping!r} are covered by "
                    "multiple slots; ranges must be disjoint."
                )
        return self

    @model_validator(mode="after")
    def _validate_cartesian_delta_scale(self) -> ActionContract:
        scale = self.cartesian_delta_scale
        if scale is None:
            return self
        if any(not math.isfinite(value) or value <= 0.0 for value in scale):
            raise ValueError("ActionContract.cartesian_delta_scale values must be finite and > 0")
        widths: list[int] = []
        if self.slots is not None:
            widths = [
                slot.range[1] - slot.range[0] + 1
                for slot in self.slots
                if slot.control_mode is ControlMode.CARTESIAN_DELTA
            ]
        elif self.representation in (
            ActionRepresentation.DELTA_EE_6D,
            ActionRepresentation.DELTA_EE_6D_PLUS_GRIPPER,
        ):
            widths = [_EE_6D_WIDTH]
        elif self.representation is ActionRepresentation.DELTA_EE_3D_PLUS_GRIPPER:
            widths = [_EE_3D_WIDTH]
        if not widths:
            raise ValueError(
                "ActionContract.cartesian_delta_scale requires a CARTESIAN_DELTA "
                "slot or delta-EE representation"
            )
        if any(width != len(scale) for width in widths):
            raise ValueError(
                "ActionContract.cartesian_delta_scale length must match every "
                f"CARTESIAN_DELTA slot; scale={len(scale)}, slot_widths={widths}"
            )
        return self


# Representation → ControlMode + canonical slot layout. The
# single source of truth shared by the skill_runner (action dispatch)
# and the reasoner (deploy-path palette gate): given a VLA's declared
# ``ActionRepresentation`` we derive (a) which ``ControlMode`` s the
# target robot must advertise, and (b) the typed ``ActionSlot`` layout
# the runner dispatches the flat policy vector through.
_EE_6D_WIDTH = 6  # (dx, dy, dz, drx, dry, drz) — 6-DoF cartesian slice.
_EE_3D_WIDTH = 3  # (dx, dy, dz) — translation-only cartesian slice (MetaWorld-style).


def control_modes_for_representation(rep: ActionRepresentation) -> set[ControlMode]:
    """Map an ``ActionRepresentation`` to the ``ControlMode`` s it drives.

    Used by the reasoner's deploy-path palette gate: a skill is
    only offered when the target robot advertises *every* mode in the
    returned set.

    Args:
        rep: The VLA's declared action-vector representation.

    Returns:
        The set of ``ControlMode`` s the representation maps onto.

    Example:
        >>> control_modes_for_representation(ActionRepresentation.DELTA_EE_6D_PLUS_GRIPPER) == {
        ...     ControlMode.CARTESIAN_DELTA,
        ...     ControlMode.GRIPPER_POSITION,
        ... }
        True
    """
    if rep is ActionRepresentation.JOINT_POSITIONS:
        return {ControlMode.JOINT_POSITION}
    if rep is ActionRepresentation.JOINT_VELOCITIES:
        return {ControlMode.JOINT_VELOCITY}
    if rep is ActionRepresentation.DELTA_EE_6D:
        return {ControlMode.CARTESIAN_DELTA}
    if rep in (
        ActionRepresentation.DELTA_EE_6D_PLUS_GRIPPER,
        ActionRepresentation.DELTA_EE_3D_PLUS_GRIPPER,
    ):
        return {ControlMode.CARTESIAN_DELTA, ControlMode.GRIPPER_POSITION}
    # CARTESIAN_POSE — the only remaining enum member.
    return {ControlMode.CARTESIAN_POSE}


# The canonical set of ControlModes the
# DEFAULT sim HAL action-packers can actually execute, the single source
# of truth for the reasoner's ``hal_mode="sim"`` palette gate (see
# ``openral_reasoner_ros.reasoner_node._action_executable``).
#
# This is the *default-sim-packer contract*. The packers in
# ``python/hal/src/openral_hal/sim_attached.py`` are pinned to this exact
# set — every member here is handled by at least one packer path, and no
# packer handles a mode that is not here. The lockstep is enforced (both
# directions) by ``tests/unit/test_sim_executable_modes_match_packers.py``.
#
# Provenance of each member:
#   * JOINT_POSITION  — ``pack_action_for_env`` + ``_pack_with_composite_split``.
#   * JOINT_VELOCITY  — ``_pack_with_composite_split`` (HybridMobileBase base part).
#   * CARTESIAN_DELTA — both packers (robosuite OSC arm slot).
#   * GRIPPER_POSITION— both packers (gripper slot).
#   * COMPOSITE_MODE  — ``_pack_with_composite_split`` (HybridMobileBase multiplexer flag).
#   * BODY_TWIST      — intercepted in ``SimAttachedHAL.send_action`` and applied
#                       via ``_apply_body_twist_to_qpos`` (direct base-qpos write,
#                       NOT through a packer else-branch).
#
# Modes deliberately EXCLUDED (no sim packer path → would E-stop mid-run):
# JOINT_TORQUE, JOINT_TRAJECTORY, GRIPPER_BINARY (decoded by
# ``openral_hal.lifecycle.decode_action_chunk`` but never pack-executed);
# CARTESIAN_POSE (not even decoded — ``decode_action_chunk`` returns None for
# it, as it carries a Pose6D rather than a flat row); and CARTESIAN_TWIST,
# FOOT_PLACEMENT, DEX_HAND_JOINT (no sim controller at all).
SIM_EXECUTABLE_CONTROL_MODES: frozenset[ControlMode] = frozenset(
    {
        ControlMode.JOINT_POSITION,
        ControlMode.JOINT_VELOCITY,
        ControlMode.CARTESIAN_DELTA,
        ControlMode.GRIPPER_POSITION,
        ControlMode.BODY_TWIST,
        ControlMode.COMPOSITE_MODE,
    }
)


def canonical_slots_for_representation(
    rep: ActionRepresentation,
    *,
    dim: int,
    description: RobotDescription,
) -> list[ActionSlot] | None:
    """Build the canonical ``ActionSlot`` layout for a representation.

    The skill_runner calls this to expand a skill that declares
    only ``ActionContract.representation`` (no explicit ``slots``) into a
    typed slot layout it can dispatch. Joint representations return
    ``None`` so the caller keeps the legacy whole-vector ``JOINT_POSITION``
    path; cartesian / gripper representations get one slot per control
    mode, addressed at the robot's primary end-effector
    (``description.end_effectors[0]``).

    ``EndEffectorSpec`` carries no explicit tf-frame field, so the
    end-effector's ``name`` is used as the slot ``frame`` (the EE name is
    the tf frame the cartesian pose/delta is expressed in for the
    canonical embodiments).

    Args:
        rep: The VLA's declared action-vector representation.
        dim: Dimensionality of the policy's flat action vector.
        description: The target robot — its primary end-effector names
            the cartesian/gripper slots.

    Returns:
        For joint representations: ``None`` (caller keeps the legacy
        whole-vector ``JOINT_POSITION`` path). Otherwise a list of typed
        ``ActionSlot`` s that satisfy the per-slot validators.

    Raises:
        ROSConfigError: If the representation needs an end-effector but
            ``description.end_effectors`` is empty, or if ``dim`` is too
            small for the layout (``DELTA_EE_6D`` / ``CARTESIAN_POSE``
            need ``dim >= 6``; ``DELTA_EE_6D_PLUS_GRIPPER`` needs
            ``dim >= 7``).

    Example:
        >>> desc = RobotDescription(
        ...     name="ex_robot",
        ...     embodiment_kind=EmbodimentKind.MANIPULATOR,
        ...     joints=[
        ...         JointSpec(
        ...             name="j1",
        ...             joint_type=JointType.REVOLUTE,
        ...             parent_link="base_link",
        ...             child_link="link_1",
        ...         )
        ...     ],
        ...     end_effectors=[EndEffectorSpec(name="ee0", kind="parallel_gripper")],
        ...     capabilities=RobotCapabilities(),
        ...     safety=SafetyEnvelope(),
        ... )
        >>> slots = canonical_slots_for_representation(
        ...     ActionRepresentation.DELTA_EE_6D, dim=6, description=desc
        ... )
        >>> slots[0].control_mode is ControlMode.CARTESIAN_DELTA
        True
    """
    if rep in (ActionRepresentation.JOINT_POSITIONS, ActionRepresentation.JOINT_VELOCITIES):
        # Legacy whole-vector JOINT path — the caller emits one implicit
        # JOINT_POSITION / JOINT_VELOCITY slot covering the whole vector.
        return None

    if not description.end_effectors:
        raise ROSConfigError(
            f"canonical_slots_for_representation: representation {rep.value!r} addresses "
            "an end-effector but the robot description declares no end_effectors; "
            "cannot build a cartesian/gripper slot layout."
        )
    primary = description.end_effectors[0]
    ee_name = primary.name
    # EndEffectorSpec has no explicit tf-frame field; the EE name is the
    # tf frame the cartesian pose/delta is expressed in.
    ee_frame = ee_name

    has_gripper = rep in (
        ActionRepresentation.DELTA_EE_6D_PLUS_GRIPPER,
        ActionRepresentation.DELTA_EE_3D_PLUS_GRIPPER,
    )
    # Translation-only representations carry a 3-wide cartesian slice; all
    # others (6-DoF delta / cartesian pose) carry the full 6-wide slice.
    cart_width = (
        _EE_3D_WIDTH if rep is ActionRepresentation.DELTA_EE_3D_PLUS_GRIPPER else _EE_6D_WIDTH
    )
    min_dim = cart_width + 1 if has_gripper else cart_width
    if dim < min_dim:
        raise ROSConfigError(
            f"canonical_slots_for_representation: representation {rep.value!r} requires "
            f"dim >= {min_dim} but action_contract.dim={dim} is too small for the layout."
        )

    cart_mode = (
        ControlMode.CARTESIAN_POSE
        if rep is ActionRepresentation.CARTESIAN_POSE
        else ControlMode.CARTESIAN_DELTA
    )
    slots: list[ActionSlot] = [
        ActionSlot(
            range=(0, cart_width - 1),
            control_mode=cart_mode,
            ee=ee_name,
            frame=ee_frame,
        )
    ]
    if has_gripper:
        slots.append(
            ActionSlot(
                range=(cart_width, dim - 1),
                control_mode=ControlMode.GRIPPER_POSITION,
                ee=ee_name,
            )
        )
    return slots


# ─── TaskSpace — layer-neutral action-space view ─────────────


class TaskSpaceFamily(str, Enum):
    """Coarse classification of a ``ControlMode`` for task-space views.

    Redundant with ``ControlMode`` (derivable via
    ``_FAMILY_FOR_MODE``) but stored on ``TaskSpaceSegment`` so the
    object reads cleanly in logs / dashboards and so family↔mode consistency is
    validated once at construction.
    """

    JOINT = "joint"  # joint_position / joint_velocity / joint_torque / joint_trajectory
    CARTESIAN = "cartesian"  # cartesian_pose / cartesian_delta / cartesian_twist
    GRIPPER = "gripper"  # gripper_binary / gripper_position
    BASE = "base"  # body_twist / foot_placement
    DEX_HAND = "dex_hand"  # dex_hand_joint
    COMPOSITE = "composite"  # composite_mode multiplexer flag


# Single source of truth mapping every ControlMode to its TaskSpaceFamily. Keyed
# exhaustively over the enum so a new ControlMode without a family entry trips
# the lockstep test (tests/unit/test_task_space.py::test_every_mode_has_family).
_FAMILY_FOR_MODE: dict[ControlMode, TaskSpaceFamily] = {
    ControlMode.JOINT_POSITION: TaskSpaceFamily.JOINT,
    ControlMode.JOINT_VELOCITY: TaskSpaceFamily.JOINT,
    ControlMode.JOINT_TORQUE: TaskSpaceFamily.JOINT,
    ControlMode.JOINT_TRAJECTORY: TaskSpaceFamily.JOINT,
    ControlMode.CARTESIAN_POSE: TaskSpaceFamily.CARTESIAN,
    ControlMode.CARTESIAN_DELTA: TaskSpaceFamily.CARTESIAN,
    ControlMode.CARTESIAN_TWIST: TaskSpaceFamily.CARTESIAN,
    ControlMode.BODY_TWIST: TaskSpaceFamily.BASE,
    ControlMode.FOOT_PLACEMENT: TaskSpaceFamily.BASE,
    ControlMode.GRIPPER_BINARY: TaskSpaceFamily.GRIPPER,
    ControlMode.GRIPPER_POSITION: TaskSpaceFamily.GRIPPER,
    ControlMode.DEX_HAND_JOINT: TaskSpaceFamily.DEX_HAND,
    ControlMode.COMPOSITE_MODE: TaskSpaceFamily.COMPOSITE,
}


class TaskSpaceSegment(BaseModel):
    """One typed slice of an action vector, layer-neutral.

    The normalized form of an ``ActionSlot`` (rSkill side) or a robot's
    advertised control mode (robot side), stripped of the slot's absolute
    ``[start, end]`` indices so robot capabilities and scene expectations — which
    are not policy vectors — can be expressed in the same vocabulary.

    Attributes:
        family: Coarse classification, derived from ``control_mode`` and
            validated to match ``_FAMILY_FOR_MODE``.
        control_mode: The ``ControlMode`` this slice routes to.
        width: Number of scalar dimensions the slice occupies (> 0). For the
            gripper this is the audit's "is the gripper a dimension?" answered
            structurally — a 1-D ``GRIPPER_*`` segment.
        target: End-effector name for ``CARTESIAN_*`` / ``GRIPPER_*`` /
            ``DEX_HAND_JOINT`` modes (the frame / actuator the slice drives);
            ``None`` for joint / base / composite modes. May be ``None`` even for
            EE modes when the producer could not resolve an end-effector (e.g. a
            representation-expanded skill on a robot with no declared EE) — the
            matcher reports that as a reason rather than failing construction.
    """

    model_config = ConfigDict(extra="forbid")

    family: TaskSpaceFamily
    control_mode: ControlMode
    width: int = Field(gt=0)
    target: str | None = None

    @model_validator(mode="after")
    def _validate_family(self) -> TaskSpaceSegment:
        expected = _FAMILY_FOR_MODE[self.control_mode]
        if self.family is not expected:
            raise ValueError(
                f"TaskSpaceSegment: family={self.family.value!r} does not match "
                f"control_mode={self.control_mode.value!r} (expected "
                f"family={expected.value!r})"
            )
        return self


class TaskSpaceMatch(BaseModel):
    """Result of ``task_space_compatible``.

    Attributes:
        ok: ``True`` when every skill segment is executable on the robot.
        reasons: Human-readable explanation of each incompatibility; empty when
            ``ok`` is ``True``.
    """

    model_config = ConfigDict(extra="forbid")

    ok: bool
    reasons: list[str] = Field(default_factory=list)


class TaskSpace(BaseModel):
    """Layer-neutral view of an action interface as ordered typed segments.

    Produced from an rSkill's ``ActionContract`` (and, in a later
    phase, declared by a scene) so the three asset layers — robots, rSkills,
    scenes — share one comparable object instead of three implicit encodings
    (a flat ``supported_control_modes`` set, an ``ActionContract``, and a
    runtime-probed ``action_dim``). It is *derived*, never a hand-authored
    manifest field, so it cannot drift from the primitives it is built on.

    Attributes:
        segments: Ordered, non-empty list of ``TaskSpaceSegment``. Order
            matches the flat action-vector layout for skill-derived spaces.
        representation: The source ``ActionRepresentation`` when known
            (carried through from ``ActionContract``), for diagnostics.

    Example:
        >>> ts = TaskSpace(
        ...     segments=[
        ...         TaskSpaceSegment(
        ...             family=TaskSpaceFamily.CARTESIAN,
        ...             control_mode=ControlMode.CARTESIAN_DELTA,
        ...             width=6,
        ...             target="panda_hand",
        ...         ),
        ...         TaskSpaceSegment(
        ...             family=TaskSpaceFamily.GRIPPER,
        ...             control_mode=ControlMode.GRIPPER_POSITION,
        ...             width=1,
        ...             target="panda_hand",
        ...         ),
        ...     ],
        ... )
        >>> ts.total_dim
        7
        >>> sorted(m.value for m in ts.control_modes) == ["cartesian_delta", "gripper_position"]
        True
    """

    model_config = ConfigDict(extra="forbid")

    segments: list[TaskSpaceSegment]
    representation: ActionRepresentation | None = None

    @model_validator(mode="after")
    def _validate_nonempty(self) -> TaskSpace:
        if not self.segments:
            raise ValueError("TaskSpace.segments must be a non-empty list")
        return self

    @property
    def total_dim(self) -> int:
        """Sum of segment widths — the flat action-vector dimensionality."""
        return sum(seg.width for seg in self.segments)

    @property
    def control_modes(self) -> set[ControlMode]:
        """The distinct ``ControlMode`` s this space drives."""
        return {seg.control_mode for seg in self.segments}

    @classmethod
    def from_action_contract(cls, action: ActionContract, robot: RobotDescription) -> TaskSpace:
        """Build the task space an rSkill emits, expanding slots / representation.

        Resolution order:

        1. ``action.slots`` set → one segment per non-discard slot.
        2. else ``action.representation`` set → expand via
           ``canonical_slots_for_representation`` (returns ``None`` for joint
           representations, falling through to step 3).
        3. else → a single whole-vector ``JOINT_POSITION`` segment (legacy path).

        Args:
            action: The rSkill's per-checkpoint action contract.
            robot: The robot the skill is being matched against — used by the
                representation expander to resolve the primary end-effector.

        Returns:
            The normalized ``TaskSpace`` the checkpoint's action vector
            occupies.

        Example:
            >>> from openral_core.schemas import (
            ...     ActionSlot,
            ...     EmbodimentKind,
            ...     EndEffectorSpec,
            ...     JointSpec,
            ...     JointType,
            ...     RobotCapabilities,
            ...     SafetyEnvelope,
            ... )
            >>> robot = RobotDescription(
            ...     name="franka_panda",
            ...     embodiment_kind=EmbodimentKind.MANIPULATOR,
            ...     joints=[
            ...         JointSpec(
            ...             name="j1",
            ...             joint_type=JointType.REVOLUTE,
            ...             parent_link="base_link",
            ...             child_link="link_1",
            ...         )
            ...     ],
            ...     end_effectors=[EndEffectorSpec(name="panda_hand", kind="parallel_gripper")],
            ...     capabilities=RobotCapabilities(
            ...         supported_control_modes=[ControlMode.JOINT_POSITION],
            ...         embodiment_tags=["franka_panda"],
            ...     ),
            ...     safety=SafetyEnvelope(),
            ... )
            >>> ac = ActionContract(
            ...     dim=7,
            ...     slots=[
            ...         ActionSlot(
            ...             range=(0, 5),
            ...             control_mode=ControlMode.CARTESIAN_DELTA,
            ...             ee="panda_hand",
            ...             frame="panda_hand",
            ...         ),
            ...         ActionSlot(
            ...             range=(6, 6), control_mode=ControlMode.GRIPPER_POSITION, ee="panda_hand"
            ...         ),
            ...     ],
            ... )
            >>> ts = TaskSpace.from_action_contract(ac, robot)
            >>> ts.total_dim
            7
            >>> [seg.family.value for seg in ts.segments] == ["cartesian", "gripper"]
            True
        """
        slots = action.slots
        if slots is None and action.representation is not None:
            slots = canonical_slots_for_representation(
                action.representation, dim=action.dim, description=robot
            )
        if slots is None:
            # Legacy whole-vector path: an undeclared layout is joint-position.
            return cls(
                segments=[
                    TaskSpaceSegment(
                        family=TaskSpaceFamily.JOINT,
                        control_mode=ControlMode.JOINT_POSITION,
                        width=action.dim,
                    )
                ],
                representation=action.representation,
            )
        segments: list[TaskSpaceSegment] = []
        for slot in slots:
            mode = slot.control_mode
            if mode is None:  # discard slot — occupies range, emits no Action.
                continue
            lo, hi = slot.range
            segments.append(
                TaskSpaceSegment(
                    family=_FAMILY_FOR_MODE[mode],
                    control_mode=mode,
                    width=hi - lo + 1,
                    target=slot.ee,
                )
            )
        return cls(segments=segments, representation=action.representation)


def task_space_compatible(
    skill_space: TaskSpace,
    robot: RobotDescription,
    *,
    hal_mode: Literal["sim", "real"] = "real",
) -> TaskSpaceMatch:
    """Check an rSkill's ``TaskSpace`` is executable on a robot.

    The single cross-layer gate replacing implicit ``embodiment_tags``/dim
    matching. Compatible when every segment's ``control_mode`` is executable
    for ``hal_mode`` (``"sim"``: ``SIM_EXECUTABLE_CONTROL_MODES``;
    ``"real"``: the robot's ``capabilities.supported_control_modes``), every
    ``CARTESIAN_*``/``GRIPPER_*``/``DEX_HAND_JOINT`` segment names a real
    end-effector, and the total joint-segment width fits the robot's joint count.

    Args:
        skill_space: The task space the rSkill emits (``TaskSpace.from_action_contract``).
        robot: The target robot description.
        hal_mode: ``"sim"`` (default-sim OSC packers) or ``"real"`` (hardware controllers).

    Returns:
        A ``TaskSpaceMatch`` — ``ok`` plus a reason per incompatibility.

    Example:
        >>> from openral_core.schemas import (
        ...     EmbodimentKind,
        ...     EndEffectorSpec,
        ...     JointSpec,
        ...     JointType,
        ...     RobotCapabilities,
        ...     SafetyEnvelope,
        ... )
        >>> robot = RobotDescription(
        ...     name="franka_panda",
        ...     embodiment_kind=EmbodimentKind.MANIPULATOR,
        ...     joints=[
        ...         JointSpec(
        ...             name="j1",
        ...             joint_type=JointType.REVOLUTE,
        ...             parent_link="base_link",
        ...             child_link="link_1",
        ...         )
        ...     ],
        ...     end_effectors=[EndEffectorSpec(name="panda_hand", kind="parallel_gripper")],
        ...     capabilities=RobotCapabilities(
        ...         supported_control_modes=[ControlMode.JOINT_POSITION],
        ...         embodiment_tags=["franka_panda"],
        ...     ),
        ...     safety=SafetyEnvelope(),
        ... )
        >>> space = TaskSpace(
        ...     segments=[
        ...         TaskSpaceSegment(
        ...             family=TaskSpaceFamily.CARTESIAN,
        ...             control_mode=ControlMode.CARTESIAN_DELTA,
        ...             width=6,
        ...             target="panda_hand",
        ...         )
        ...     ]
        ... )
        >>> # Real hardware needs a cartesian controller the Franka does not declare:
        >>> task_space_compatible(space, robot, hal_mode="real").ok
        False
        >>> # In sim the robosuite OSC packer synthesises it from joint commands:
        >>> task_space_compatible(space, robot, hal_mode="sim").ok
        True
    """
    reasons: list[str] = []
    if hal_mode == "sim":
        executable: set[ControlMode] = set(SIM_EXECUTABLE_CONTROL_MODES)
    else:
        executable = {ControlMode(m) for m in robot.capabilities.supported_control_modes}
    ee_names = {ee.name for ee in robot.end_effectors}
    n_joints = len(robot.joints)

    joint_width = 0
    for seg in skill_space.segments:
        if seg.control_mode not in executable:
            reasons.append(
                f"control_mode {seg.control_mode.value!r} not executable in "
                f"hal_mode={hal_mode!r} (segment family={seg.family.value!r}, "
                f"width={seg.width})"
            )
        if seg.family in (
            TaskSpaceFamily.CARTESIAN,
            TaskSpaceFamily.GRIPPER,
            TaskSpaceFamily.DEX_HAND,
        ):
            if seg.target is None:
                reasons.append(
                    f"{seg.family.value} segment ({seg.control_mode.value}) has no "
                    "target end-effector to address"
                )
            elif seg.target not in ee_names:
                reasons.append(
                    f"{seg.family.value} segment targets end-effector "
                    f"{seg.target!r}, not declared on robot {robot.name!r} "
                    f"(have: {sorted(ee_names)})"
                )
        if seg.family is TaskSpaceFamily.JOINT:
            joint_width += seg.width

    if joint_width > n_joints:
        reasons.append(
            f"joint-segment width {joint_width} exceeds robot joint count "
            f"{n_joints} on {robot.name!r}"
        )

    return TaskSpaceMatch(ok=not reasons, reasons=reasons)


# ─── Scene side of the task space — the third layer ─────────


class SceneTaskSpace(BaseModel):
    """The action interface a scene-adapter family executes.

    The scene leg of the cross-layer task-space contract. A scene picks a
    *backend adapter* (LIBERO OSC, RoboCasa composite, gym-aloha joints, the
    RLBench PyRep sidecar, …) and that adapter — not the coarse
    ``PhysicsBackend`` and not the individual scene instance — fixes which
    ``ControlMode`` s the policy's flat action vector is interpreted as.
    Many scenes share one adapter (the four LIBERO suites, RoboCasa's ~100
    prebuilt PnP tasks), so the executed task space is declared once per
    *family* and keyed by the same vocabulary rSkills already use in
    ``RSkillManifest.evaluated_tasks`` (the leading token before any
    ``"/"``: ``"libero_spatial"``, ``"rlbench"``, ``"robocasa"``, …).

    Attributes:
        modes: The ``ControlMode`` s the adapter executes. An rSkill is
            scene-compatible when its ``TaskSpace`` control modes are a
            subset of this set.
        action_dim: The flat action-vector width the adapter steps, when fixed
            (LIBERO 7, MetaWorld 4, ALOHA 14). ``None`` when it varies by task
            or robot composition (RoboCasa 11-vs-12 base skew, ManiSkill
            per-task), in which case only ``modes`` is checked.
        runs_via_default_packers: ``True`` when every mode is in
            ``SIM_EXECUTABLE_CONTROL_MODES`` (the deploy-sim default packers
            could also drive it). ``False`` for adapters that drive a dedicated
            controller path outside the default packers — RLBench's
            ``CARTESIAN_POSE`` motion planner, RoboCasa-GR1's whole-body BASIC
            composite — mirroring ``KNOWN_SIM_GAPS`` in the sweep.
    """

    model_config = ConfigDict(extra="forbid")

    modes: frozenset[ControlMode]
    action_dim: int | None = Field(default=None, gt=0)
    runs_via_default_packers: bool = True


def scene_family(task_id: str) -> str:
    """Reduce an ``evaluated_tasks`` entry to its scene-family key.

    The family is the leading token before any ``"/"`` — ``"rlbench/open_drawer"``
    → ``"rlbench"``, ``"libero_spatial"`` → ``"libero_spatial"``.

    Example:
        >>> scene_family("rlbench/open_drawer")
        'rlbench'
        >>> scene_family("metaworld")
        'metaworld'
    """
    return task_id.split("/", 1)[0]


# Single source of truth for the control interface each scene-adapter family
# executes. Keyed by ``scene_family(evaluated_task)``. Adding an rSkill that
# declares a new task family with no entry here trips the scene sweep
# (tests/unit/test_task_space_sweep.py::test_scene_families_are_declared), so a
# new backend must record what it actually drives — the same lockstep discipline
# SIM_EXECUTABLE_CONTROL_MODES has with the packers.
SCENE_FAMILY_TASK_SPACE: dict[str, SceneTaskSpace] = {
    # LIBERO robosuite OSC: 7-D [xyz_delta(3) | axis_angle_delta(3) | gripper(1)].
    "libero_spatial": SceneTaskSpace(
        modes=frozenset({ControlMode.CARTESIAN_DELTA, ControlMode.GRIPPER_POSITION}),
        action_dim=7,
    ),
    "libero_object": SceneTaskSpace(
        modes=frozenset({ControlMode.CARTESIAN_DELTA, ControlMode.GRIPPER_POSITION}),
        action_dim=7,
    ),
    "libero_goal": SceneTaskSpace(
        modes=frozenset({ControlMode.CARTESIAN_DELTA, ControlMode.GRIPPER_POSITION}),
        action_dim=7,
    ),
    "libero_10": SceneTaskSpace(
        modes=frozenset({ControlMode.CARTESIAN_DELTA, ControlMode.GRIPPER_POSITION}),
        action_dim=7,
    ),
    # MetaWorld mocap: 4-D [xyz_delta(3) | gripper(1)] — translation only.
    "metaworld": SceneTaskSpace(
        modes=frozenset({ControlMode.CARTESIAN_DELTA, ControlMode.GRIPPER_POSITION}),
        action_dim=4,
    ),
    # SimplerEnv WidowX bridge OSC: 7-D [xyz_delta(3) | rpy_delta(3) | gripper(1)].
    "simpler_env": SceneTaskSpace(
        modes=frozenset({ControlMode.CARTESIAN_DELTA, ControlMode.GRIPPER_POSITION}),
        action_dim=7,
    ),
    # VLABench Franka Panda EE control: 7-D [pos_delta(3) | euler_delta(3) | gripper(1)],
    # in-process on lerobot 0.6.0. Same interface as the LIBERO/SimplerEnv
    # OSC families — drivable by the default sim packers.
    "vlabench": SceneTaskSpace(
        modes=frozenset({ControlMode.CARTESIAN_DELTA, ControlMode.GRIPPER_POSITION}),
        action_dim=7,
    ),
    # gym-aloha bimanual joints: 14-D [2 x (6 arm + 1 gripper)].
    "aloha_transfer_cube": SceneTaskSpace(
        modes=frozenset({ControlMode.JOINT_POSITION}), action_dim=14
    ),
    "aloha_insertion": SceneTaskSpace(modes=frozenset({ControlMode.JOINT_POSITION}), action_dim=14),
    # RoboTwin SAPIEN dual-arm joints: 14-D, via the out-of-process sidecar.
    "robotwin": SceneTaskSpace(modes=frozenset({ControlMode.JOINT_POSITION}), action_dim=14),
    # ManiSkill3 pd_joint_pos: width is per-task (LiftCube 8) — left unfixed.
    "maniskill3": SceneTaskSpace(modes=frozenset({ControlMode.JOINT_POSITION}), action_dim=None),
    # PushT pymunk: 2-D absolute pusher position, driven as the robot's two
    # prismatic tip_x/tip_y joints (robot mode aligned).
    "pusht": SceneTaskSpace(modes=frozenset({ControlMode.JOINT_POSITION}), action_dim=2),
    # RoboCasa panda_mobile BASIC/HybridMobileBase composite: arm OSC delta +
    # gripper + base joint-velocity + the composite multiplexer flag. Width is
    # 11 (BASIC) or 12 (HybridMobileBase) — left unfixed.
    "robocasa": SceneTaskSpace(
        modes=frozenset(
            {
                ControlMode.CARTESIAN_DELTA,
                ControlMode.GRIPPER_POSITION,
                ControlMode.JOINT_VELOCITY,
                ControlMode.COMPOSITE_MODE,
            }
        ),
        action_dim=None,
    ),
    # RLBench CoppeliaSim/PyRep: 8-D [pos(3) | quat(4) | gripper(1)] absolute
    # keypose, executed by a motion planner — NOT the default sim packers.
    "rlbench": SceneTaskSpace(
        modes=frozenset({ControlMode.CARTESIAN_POSE, ControlMode.GRIPPER_POSITION}),
        action_dim=8,
        runs_via_default_packers=False,
    ),
    # BEHAVIOR-1K OmniGibson R1 Pro mixed 23-D: base body_twist(3) + torso+arms
    # joint_position(4+7+7) + grippers(1+1), committed atomically as one
    # official evaluator step.
    "behavior": SceneTaskSpace(
        modes=frozenset(
            {
                ControlMode.BODY_TWIST,
                ControlMode.JOINT_POSITION,
                ControlMode.GRIPPER_POSITION,
            }
        ),
        action_dim=23,
    ),
}


def scene_task_space_compatible(family: str, skill_space: TaskSpace) -> TaskSpaceMatch:
    """Check an rSkill's ``TaskSpace`` is executable by a scene family.

    The third leg of the cross-layer gate: a skill fits a
    scene when every ``ControlMode`` it emits is in the scene family's
    executed set, and — when the family fixes a width — its total dimensionality
    matches. Pairs with ``task_space_compatible`` (rSkill x robot); together
    they close the rSkill x robot x scene triangle the audit found unconnected.

    Args:
        family: The scene-family key (see ``scene_family``).
        skill_space: The task space the rSkill emits
            (``TaskSpace.from_action_contract``).

    Returns:
        A ``TaskSpaceMatch`` — ``ok`` plus a reason per incompatibility.
        An unknown ``family`` is reported as a single reason (not an exception)
        so a sweep can collect every gap in one pass.

    Example:
        >>> space = TaskSpace(
        ...     segments=[
        ...         TaskSpaceSegment(
        ...             family=TaskSpaceFamily.JOINT,
        ...             control_mode=ControlMode.JOINT_POSITION,
        ...             width=14,
        ...         )
        ...     ]
        ... )
        >>> scene_task_space_compatible("robotwin", space).ok
        True
    """
    spec = SCENE_FAMILY_TASK_SPACE.get(family)
    if spec is None:
        return TaskSpaceMatch(
            ok=False,
            reasons=[
                f"scene family {family!r} has no declared task space in SCENE_FAMILY_TASK_SPACE"
            ],
        )
    reasons: list[str] = []
    extra = skill_space.control_modes - spec.modes
    if extra:
        reasons.append(
            f"control mode(s) {sorted(m.value for m in extra)} not executable by "
            f"scene family {family!r} (executes {sorted(m.value for m in spec.modes)})"
        )
    if spec.action_dim is not None and skill_space.total_dim != spec.action_dim:
        reasons.append(
            f"action dim {skill_space.total_dim} != scene family {family!r} "
            f"expected dim {spec.action_dim}"
        )
    return TaskSpaceMatch(ok=not reasons, reasons=reasons)


class ControlModeSemantics(BaseModel):
    """Action-space semantics declared on each ``ActuatorRequirement``.

    Closes Gap 2 of the rSkill self-containment audit: ``kind`` alone
    ("joint_position") doesn't say whether the policy emits absolute targets
    or per-step deltas, in which joint order, in which reference frame, or
    how it encodes the gripper. Today these are assumed at the adapter
    level and silently broken when porting a skill between embodiments.

    The block is REQUIRED on every actuator entry of a manifest. For
    the canonical embodiments the loader still auto-fills ``n_dof`` /
    ``vla_action_key`` from the robot YAML; semantics must be declared
    explicitly on the manifest because they are a property of the *trained
    checkpoint*, not the robot.

    Attributes:
        mode: Whether the action vector represents absolute targets
            (joint positions, end-effector pose) or deltas from the current
            state. Required.
        gripper_convention: Encoding of the gripper slot in the action
            vector. Required when the parent ``ActuatorRequirement.kind``
            is ``ControlMode.GRIPPER_BINARY`` or
            ``ControlMode.GRIPPER_POSITION``; forbidden otherwise.
        joint_order: Ordered list of joint names matching the channels
            the policy emits. Optional for canonical embodiments
            (the robot YAML's ``ActionSpec.joint_names`` is the
            source of truth); REQUIRED for ``"custom"`` embodiments.
        reference_frame: tf2 frame the action is expressed in. Required
            when the parent ``ActuatorRequirement.kind`` is one of
            ``ControlMode.CARTESIAN_POSE``,
            ``ControlMode.CARTESIAN_DELTA``, or
            ``ControlMode.CARTESIAN_TWIST``; forbidden otherwise.

    Example:
        >>> sem = ControlModeSemantics(mode="absolute")
        >>> sem.mode
        'absolute'
        >>> sem.gripper_convention is None and sem.reference_frame is None
        True
    """

    model_config = ConfigDict(extra="forbid")

    mode: Literal["absolute", "delta"]
    gripper_convention: GripperConvention | None = None
    joint_order: list[str] | None = None
    reference_frame: str | None = None


class ActuatorRequirement(BaseModel):
    """One actuator slot an rSkill emits actions for.

    Symmetric with ``SensorRequirement`` on the action side.
    The compatibility check resolves each entry against a
    ``RobotDescription``'s ``action_spec`` and rejects pairings
    whose declared ``ControlMode`` is not advertised by the robot.

    For predefined embodiments (one of the 9 canonical
    ``robots/<id>/robot.yaml`` slugs), ``n_dof`` and ``vla_action_key``
    are optional — the loader auto-fills them from the robot YAML at
    compatibility-check time. For the ``"custom"`` embodiment escape
    hatch they MUST be set on the manifest; the
    ``RSkillManifest`` cross-validator enforces this.

    Attributes:
        kind: The action interface the skill emits (e.g.
            ``ControlMode.JOINT_POSITION``,
            ``ControlMode.CARTESIAN_DELTA``). Reuses the canonical
            ``ControlMode`` enum so the manifest, the safety kernel,
            ``Action.control_mode``, and ``RobotDescription.action_spec``
            all share one source of truth.
        n_dof: Optional degrees of freedom the skill emits. Auto-filled
            from the robot YAML for predefined embodiments; REQUIRED on
            the manifest when ``"custom"`` is in
            ``RSkillManifest.embodiment_tags``.
        vla_action_key: Optional slot name the policy emits, e.g.
            ``"action.joints.arm_left"``. Auto-filled for predefined
            embodiments; REQUIRED on the manifest when ``"custom"`` is
            in ``RSkillManifest.embodiment_tags``.
        control_mode_semantics: Action-space semantics for this slot.
            REQUIRED — closes Gap 2 of the rSkill self-containment audit.
            Cross-validators enforce: gripper kinds require
            ``gripper_convention``; cartesian kinds require
            ``reference_frame``; other kinds forbid both.

    Example:
        >>> a = ActuatorRequirement(
        ...     kind=ControlMode.JOINT_POSITION,
        ...     control_mode_semantics=ControlModeSemantics(mode="absolute"),
        ... )
        >>> a.kind is ControlMode.JOINT_POSITION
        True
        >>> a.n_dof is None and a.vla_action_key is None
        True
    """

    model_config = ConfigDict(extra="forbid")

    kind: ControlMode
    n_dof: int | None = Field(default=None, gt=0)
    vla_action_key: str | None = None
    control_mode_semantics: ControlModeSemantics

    @model_validator(mode="after")
    def _check_semantics_per_kind(self) -> ActuatorRequirement:
        """Enforce per-kind semantics rules (Gap 2).

        Three rules:

        1. Gripper kinds (``GRIPPER_BINARY`` / ``GRIPPER_POSITION``) require
           ``gripper_convention`` to be set; non-gripper kinds forbid it.
        2. Cartesian kinds (``CARTESIAN_POSE`` / ``CARTESIAN_DELTA`` /
           ``CARTESIAN_TWIST``) require ``reference_frame``; non-cartesian
           kinds forbid it.
        3. ``mode`` itself is always required (enforced by typing).
        """
        sem = self.control_mode_semantics
        is_gripper = self.kind in _GRIPPER_MODES
        is_cartesian = self.kind in _CARTESIAN_MODES

        if is_gripper and sem.gripper_convention is None:
            raise ValueError(
                f"ActuatorRequirement(kind={self.kind.value!r}) requires "
                "control_mode_semantics.gripper_convention to be set "
                "(gripper kinds need an explicit encoding declaration)."
            )
        if not is_gripper and sem.gripper_convention is not None:
            raise ValueError(
                f"ActuatorRequirement(kind={self.kind.value!r}) must not declare "
                "control_mode_semantics.gripper_convention — only GRIPPER_* "
                "kinds carry a gripper encoding."
            )
        if is_cartesian and sem.reference_frame is None:
            raise ValueError(
                f"ActuatorRequirement(kind={self.kind.value!r}) requires "
                "control_mode_semantics.reference_frame to be set "
                "(cartesian kinds need an explicit tf2 frame)."
            )
        if not is_cartesian and sem.reference_frame is not None:
            raise ValueError(
                f"ActuatorRequirement(kind={self.kind.value!r}) must not declare "
                "control_mode_semantics.reference_frame — only CARTESIAN_* "
                "kinds carry a reference frame."
            )
        return self


class EmbodimentExtra(BaseModel):
    """Sensor + actuator surface for a ``"custom"`` embodiment.

    Required when ``"custom"`` appears in
    ``RSkillManifest.embodiment_tags``; forbidden otherwise. This
    is the explicit "I know what I'm doing" hatch for skill manifests
    targeting embodiments that do not have a canonical
    ``robots/<id>/robot.yaml`` in tree.

    Reuses ``SensorRequirement`` and ``ActuatorRequirement``
    on the assumption that the natural shape of "what this embodiment
    offers" mirrors "what the skill needs" — the loader just runs the
    same compat check it would run against a real robot YAML.

    Attributes:
        sensors: Sensor slots this custom embodiment exposes (≥1).
        actuators: Actuator slots this custom embodiment exposes (≥1).

    Example:
        >>> from openral_core import SensorModality, ControlMode
        >>> EmbodimentExtra(
        ...     sensors=[SensorRequirement(modality=SensorModality.RGB)],
        ...     actuators=[
        ...         ActuatorRequirement(
        ...             kind=ControlMode.JOINT_POSITION,
        ...             n_dof=6,
        ...             vla_action_key="action.joints.arm",
        ...             control_mode_semantics=ControlModeSemantics(mode="absolute"),
        ...         )
        ...     ],
        ... )  # doctest: +ELLIPSIS
        EmbodimentExtra(sensors=[...], actuators=[...])
    """

    model_config = ConfigDict(extra="forbid")

    sensors: list[SensorRequirement] = Field(min_length=1)
    actuators: list[ActuatorRequirement] = Field(min_length=1)


# ─── rSkill V1 registry identifiers ─────────────────────────────────────────
#
# Open, pattern-validated ids (``_REGISTRY_ID_PATTERN``). Adding a robot HAL,
# benchmark suite, or VLA family does NOT edit this module: the id is checked
# against its registry at the CLI / loader boundary and by the in-tree CI guard
# ``tests/unit/test_manifest_registry_ids.py``.

EmbodimentTag: TypeAlias = Annotated[str, StringConstraints(pattern=_REGISTRY_ID_PATTERN)]
"""Embodiment tag (open; ``_REGISTRY_ID_PATTERN``).

One per ``robots/<id>/robot.yaml`` shipped in tree,
plus ``"custom"`` as the explicit "I know what I'm doing" escape hatch and
``"any"`` as the explicit **embodiment-agnostic wildcard**.

``"multi"`` is a repo-name aggregate token (CLAUDE.md §3 rSkill packaging): the
``<robot>`` segment a skill declaring >1 concrete robot uses (e.g. the
``moveit-*`` ROS wrappers). It is a member of the Literal so the name validator
can accept it; a manifest normally lists the specific robots in
``embodiment_tags`` rather than the aggregate.

``"any"`` is the *declared* way to say "this rSkill runs on every embodiment":
perception kinds (``detector`` / ``vlm`` / ``reward``) and ``playbook``
decision procedures use ``embodiment_tags: ["any"]``. An empty ``embodiment_tags``
is rejected by ``RSkillManifest._check_embodiment_tags_present`` — agnosticism
must be declared, never derived from an empty list (CLAUDE.md §1.4). The rSkill↔robot
gate (``openral_rskill.loader.rSkill.check_embodiment_tags``) treats ``"any"`` in a
skill's tags as match-any; a robot never declares ``"any"``.

``"mobile_base"`` is a CLASS tag (not a specific robot): any robot with a planar
base + ``body_twist`` actuator declares it so base-only rSkills (Nav2
NavigateToPose, etc.) can target the whole class without naming each specific
mobile platform. Robot-specific tags (e.g. ``"panda_mobile"``) coexist on the
same ``RobotDescription`` for skills that DO depend on the specific composition.

The in-tree CI guard (``tests/unit/test_manifest_registry_ids.py``) restricts
every ``rskills/*/rskill.yaml`` tag to {``any``, ``custom``, ``multi``} plus the
tags some ``robots/*/robot.yaml`` declares, so a typo cannot land in a manifest
where the loader's compat check would silently never match;
``openral_rskill.loader.intree_embodiment_tags`` is that set. When
``"custom"`` is used, the manifest MUST also populate
``embodiment_extra`` (see ``EmbodimentExtra``); the cross-validator
on ``RSkillManifest`` enforces this.
"""

BenchmarkName: TypeAlias = Annotated[str, StringConstraints(pattern=_REGISTRY_ID_PATTERN)]
"""Benchmark suite id (open; ``_REGISTRY_ID_PATTERN``).

One per ``benchmarks/<id>.yaml`` suite in tree.

Membership is checked against the checkout (``benchmarks/*.yaml`` plus
``scenes/benchmark/*.yaml`` stems, ``openral_rskill.loader.known_benchmark_ids``)
by the benchmark writeback (``update_rskill_benchmarks``), the ``openral
benchmark scene`` guard and CI; ``rSkill.from_pretrained`` only WARNS on an
unknown suite, since a Hub install may have no checkout to compare against.

Used as keys in ``RSkillManifest.benchmarks``. Each value is the headline
success rate ``[0.0, 1.0]`` the skill achieves on that suite. The full
breakdown lives in the matching ``rskills/<id>/eval/<key>.json``.

``aloha_insertion`` / ``aloha_transfer_cube`` are retained as task-level ids
(the act-aloha* manifests cite their per-task paper numbers) even though the
two single-task suites were unified into ``aloha.yaml`` — the unified suite
auto-filters per rSkill so a single run scores one ACT checkpoint's one task.
"""

ModelFamily: TypeAlias = Annotated[str, StringConstraints(pattern=_REGISTRY_ID_PATTERN)]
"""VLA / policy family the skill belongs to (open; ``_REGISTRY_ID_PATTERN``).

Membership is checked against the policy registry ``openral_sim.POLICIES``
(the runner refuses an unregistered family at dispatch; CI checks every
in-tree manifest). In-tree families: ``smolvla``, ``pi05``, ``xvla``, ``xr1``,
``act``, ``diffusion``, ``rldx``, ``molmoact2``, ``gr00t``, ``diffuser_actor``,
``openvla``, ``lingbot_vla2``, ``lingbot_vla_v2``, ``lingbot_vla``, ``lingbot_va_a1``,
``nat_vla``, ``cosmos3``, ``internvla_n1``.

Used by the eval / runner adapters to dispatch to the right
``openral_sim.backends.<family>`` policy adapter without
string-matching the skill name. Adding a family means registering the
matching adapter in ``openral_sim.POLICIES`` — not editing this module.

``xr1`` (Xiaomi Robotics XR-1 / ``MiBoTForActionGeneration``) runs
out-of-process because its released checkpoints pin transformers 4.57.1
and FlashAttention 2.8.3 (the sidecar installs torch 2.9.1 rather than
upstream's 2.8.0, which publishes no linux-aarch64 wheel). The adapter consumes the
three public benchmark checkpoints; the bare 5B ``model_states.pt`` is
a post-training seed, not an executable policy.

``gr00t`` (NVIDIA Isaac GR00T N1.x / N2) runs out-of-process via a ZMQ
sidecar in an isolated Python 3.10 venv, sharing the architecture of the
``rldx`` adapter (RLDX-1 is itself a GR00T-N1.5 finetune).

``lingbot_vla2`` (Robbyant LingBot-VLA 2.0, Qwen3-VL-4B backbone + sparse-MoE
flow-matching action expert, Apache-2.0 code + weights) runs out-of-process
via a ZMQ sidecar in its own Python 3.12 + torch-2.9.1 venv — the upstream
``lingbotvla`` package pins ``torch==2.8.0`` / ``transformers==4.57.3`` +
custom Triton MoE kernels, incompatible with the workspace transformers>=5
(the torch half of that pin set is overridden to 2.9.1 because 2.8.0 has no
linux-aarch64 wheel; adapter: ``openral_sim.policies.lingbot_vla2``).

``lingbot_vla_v2`` is the same LingBot-VLA 2.0 model run **in-process** through
lerobot>=0.7's vendored ``LingbotVLAV2Policy`` (no Triton-MoE / transformers 4.57
pins), for LeRobot-format checkpoints that ship their ``policy_{pre,post}processor``
pipeline (adapter: ``openral_sim.policies.lingbot_vla_v2``).

``cosmos3`` (NVIDIA Cosmos 3 Edge / Nano world action model, OpenMDW-1.1 weights)
runs **in-process** through lerobot>=0.7's ``Cosmos3Policy`` as an action policy — the
video it predicts alongside the action chunk is discarded. LeRobot-format LIBERO
checkpoints only (adapter: ``openral_sim.policies.cosmos3``). Distinct from the
``cosmos3-edge`` S2 reasoner, which serves the base model's text tower.

``lingbot_vla`` (Robbyant LingBot-VLA 1.0, 4B Qwen2.5-VL-3B backbone + a *dense*
Qwen2 flow-matching action expert; paper "A Pragmatic VLA Foundation Model",
arXiv 2601.18692) is the RoboTwin post-train checkpoint. It shares the v2
sidecar transport + adapter but loads from the separate V1 upstream repo
(``github.com/robbyant/lingbot-vla``) in its own ``transformers==4.51.3`` /
``lerobot==0.4.2`` venv, driven by ``tools/_lingbot_vla2_server.py --variant v1``
(adapter: ``openral_sim.policies.lingbot_vla2`` id ``lingbot_vla``).

``lingbot_va_a1`` is the Galaxea A1 EEF deployment adapter for the LingBot-VA
checkpoint. It connects to versioned local Camera Bridge and policy-gateway
services owned by the separately maintained A1 Runtime, without importing its
checkout. Runtime owns the exact model configuration, EEF transforms, cache
semantics, and IK; OpenRAL validates the gateway identity and returns its
joint/gripper proposals through the normal safety and HAL path.

``openvla`` (OpenVLA / OpenVLA-OFT) is a transformers *custom-code* model
loaded in-process (``trust_remote_code``, gated by
``OPENRAL_ALLOW_REMOTE_CODE=1``); the adapter de-normalizes the policy's
discrete action tokens with the checkpoint's embedded ``unnorm_key`` stats
and replays the action chunk closed-loop.

``internvla_n1`` (InternRobotics InternVLA-N1 / DualVLN, arXiv:2512.08186) is
a dual-system vision-language NAVIGATION policy (Qwen2.5-VL-7B System-2 +
NavDP DiT System-1). Upstream InternNav pins ``transformers==4.51.0`` —
incompatible with the workspace — so it runs out-of-process via the same ZMQ
sidecar architecture as ``rldx``. The adapter consumes RGB-D + instruction
and emits a 6-D ``BODY_TWIST`` velocity command for a mobile base.
"""

# Regexes pinned at module scope so error messages stay consistent and
# the patterns stay greppable.
_HF_HUB_ID_PATTERN = r"^[A-Za-z0-9][A-Za-z0-9._-]*\/[A-Za-z0-9._-]+$"
_SEMVER_PATTERN = r"^\d+\.\d+\.\d+(?:-[0-9A-Za-z.-]+)?(?:\+[0-9A-Za-z.-]+)?$"
_HF_DATASET_URI_PATTERN = (
    r"^hf:\/\/[A-Za-z0-9][A-Za-z0-9._-]*\/[A-Za-z0-9._-]+(?:@[A-Za-z0-9._-]+)?$"
)
_HTTPS_URL_PATTERN = r"^https?:\/\/[^\s]+$"

# Unresolved-scaffold sentinels. ``rskills/template/rskill.yaml`` ships
# ``name: "TEMPLATE_ORG/rskill-TEMPLATE_ID"`` and ``hf://TEMPLATE_ORG/TEMPLATE_ID``
# placeholders that ``openral rskill new`` (``_rskill_scaffolder``) rewrites. The
# publish gate (``_rskill_doc_validator`` / ``rskill_publisher``) rejects manifests
# that still carry them, and the reasoner palette refuses to offer them as
# dispatchable skills (``RSkillManifest.is_scaffold_placeholder``). Canonical
# here so every consumer shares one definition. These never appear in a real,
# published manifest.
RSKILL_TEMPLATE_SENTINELS: tuple[str, ...] = ("TEMPLATE_ORG", "TEMPLATE_ID")


def contains_rskill_template_sentinel(text: str | None) -> bool:
    """True when ``text`` carries an unresolved rSkill scaffold sentinel.

    Example:
        >>> contains_rskill_template_sentinel("TEMPLATE_ORG/rskill-TEMPLATE_ID")
        True
        >>> contains_rskill_template_sentinel("OpenRAL/rskill-qwen35_4b-any-general")
        False
        >>> contains_rskill_template_sentinel(None)
        False
    """
    if not text:
        return False
    return any(s in text for s in RSKILL_TEMPLATE_SENTINELS)


# Per-file URI pattern accepted by ``RSkillProcessors``. Requires a
# file tail (``/path/to/file.ext``) so the implicit-snapshot shape
# ``hf://owner/repo`` is rejected. The whole point of the processors
# block is to name the artefact, not the repo.
_PROCESSOR_URI_PATTERN = (
    r"^hf:\/\/[A-Za-z0-9][A-Za-z0-9._-]*\/[A-Za-z0-9._-]+(?:@[A-Za-z0-9._-]+)?"
    r"\/[A-Za-z0-9._\/-]+\.[A-Za-z0-9]+$"
)

_LICENSES_ALLOWING_COMMERCIAL: frozenset[RSkillLicensePosture] = frozenset(
    {
        RSkillLicensePosture.APACHE_2_0,
        RSkillLicensePosture.MIT,
        RSkillLicensePosture.BSD,
        # NVIDIA Open Model License (GR00T N1.7+) permits commercial use,
        # unlike the OneWay Noncommercial License on N1 / N1.5 / N1.6.
        RSkillLicensePosture.NVIDIA_OPEN_MODEL,
        # OpenMDW 1.1 (NVIDIA Cosmos 3) permits commercial use.
        RSkillLicensePosture.OPENMDW_1_1,
        # Gemma Terms of Use (pi0, pi0-FAST, pi0.5): commercial outside the Prohibited Use Policy.
        RSkillLicensePosture.GEMMA,
    }
)

# Model families whose adapters consume the modern lerobot
# ``PolicyProcessorPipeline``. Manifests of these families MUST declare a
# ``RSkillProcessors`` block; ``act`` may omit it to use the legacy
# norm-stats-in-safetensors path (e.g. ``rskills/act-aloha``).
# Families whose adapters load a lerobot PolicyProcessorPipeline. Not diffusion
# (stats come from the checkpoint; the processor path is opt-in), rldx (the
# sidecar reads its own statistics.json) or molmoact2 (reads norm_stats.json):
# their checkpoints ship no processor JSONs, so requiring the block forced URIs
# to files that do not exist.
_MODERN_PROCESSOR_FAMILIES: frozenset[str] = frozenset({"smolvla", "pi05", "xvla"})


class RSkillProcessors(BaseModel):
    """Explicit lerobot ``PolicyProcessorPipeline`` artefact pointers.

    Closes Gap 1 + Gap 3 of the rSkill self-containment audit. Replaces the
    implicit ``snapshot_download(repo_id)`` →
    ``make_pre_post_processors(pretrained_path=...)`` fetch path used today
    by the SmolVLA / pi05 / xVLA / Diffusion / modern-ACT adapters. Two
    files are required because lerobot's pipeline ships them as a pair: a
    preprocessor that normalises the policy input batch and a
    postprocessor that un-normalises the action chunk.

    Each URI must point at a specific file (the implicit-snapshot shape
    ``hf://owner/repo`` with no file tail is rejected). Two URI schemes
    accepted:

    * ``hf://owner/repo[@rev]/path/to/file.json`` — file inside an HF Hub
      repo, revision-pinnable.

    Attributes:
        preprocessor_uri: Per-file URI to the policy preprocessor JSON.
        postprocessor_uri: Per-file URI to the policy postprocessor JSON.

    Example:
        >>> RSkillProcessors(
        ...     preprocessor_uri="hf://lerobot/smolvla_libero/policy_preprocessor.json",
        ...     postprocessor_uri="hf://lerobot/smolvla_libero/policy_postprocessor.json",
        ... )  # doctest: +ELLIPSIS
        RSkillProcessors(preprocessor_uri='hf://...preprocessor.json', postprocessor_uri='hf://...postprocessor.json')
    """

    model_config = ConfigDict(extra="forbid")

    preprocessor_uri: str = Field(pattern=_PROCESSOR_URI_PATTERN)
    postprocessor_uri: str = Field(pattern=_PROCESSOR_URI_PATTERN)

    @model_validator(mode="after")
    def _check_distinct(self) -> RSkillProcessors:
        """Reject when both URIs point at the same file."""
        if self.preprocessor_uri == self.postprocessor_uri:
            raise ValueError(
                "RSkillProcessors: preprocessor_uri and postprocessor_uri "
                "must point to different files (got "
                f"{self.preprocessor_uri!r} twice)."
            )
        return self


RSkillKind: TypeAlias = Literal[
    "vla",
    "wam",
    "ros_action",
    "ros_service",
    "detector",
    "segmenter",
    "depth_estimator",
    "vlm",
    "reward",
    "playbook",
]
"""Discriminator selecting how an rSkill is instantiated at the loader.

* ``"vla"`` — learnable Vision-Language-Action policy. Requires
  ``RSkillManifest.model_family`` and ``RSkillManifest.weights_uri``;
  resolved by the policy adapter dispatch in ``openral_rskill`` (the
  pre-existing path used by every in-tree rSkill prior to this discriminator
  landing).
* ``"wam"`` — World Action Model: a policy that also predicts future
  observations. Same shape and resolve path as ``"vla"`` (``POLICY_KINDS``);
  adapters come from the ``openral.policies`` entry-point group (OpenRAL Pro).
* ``"ros_action"`` — wraps an existing ROS 2 action server. Requires a
  ``RosIntegration`` block. ``model_family`` and ``weights_uri`` are
  forbidden. ``chunk_size`` is pinned to ``1`` so the safety supervisor's
  per-row check sees every commanded position.
* ``"ros_service"`` — wraps an existing ROS 2 service. Same constraints as
  ``"ros_action"``.
* ``"detector"`` — perception producer that runs an exported detection model
  (RT-DETR / D-FINE ONNX) on the camera tee and publishes
  ``ObjectsMetadata``; emits no
  ``Action``. Requires a
  ``DetectorContract`` block and ``RSkillManifest.weights_uri``
  (the exported ONNX / TensorRT engine). ``model_family`` and
  ``action_contract`` / ``state_contract`` are forbidden.
* ``"segmenter"`` — perception producer that answers a **geometric** prompt
  (a point, or a small set of positive/negative points, in pixel coordinates)
  with a binary mask over the current camera frame. Unlike ``"detector"`` it
  carries no label vocabulary and no score threshold: it does not say *what*
  the pixels are, only *which* pixels belong to the prompted thing. Its
  consumer is the HAL's vision attachment-evidence producer, which intersects
  the mask with the wrist depth frame to bound a grasped payload. Requires a
  ``SegmenterContract`` block and ``RSkillManifest.weights_uri``;
  ``model_family``, ``detector``, ``reward``, ``ros_integration``,
  ``action_contract`` / ``state_contract``, ``processors``,
  ``image_preprocessing``, ``n_action_steps`` and ``starting_pose`` are
  FORBIDDEN, and ``actuators_required`` MUST be empty — a segmenter actuates
  nothing.
* ``"depth_estimator"`` — perception producer that estimates a dense depth
  raster from one RGB frame (Depth Anything 3, Depth Pro 2). Its consumer is the
  depth provider node, which publishes the raster for nvblox / the world-collision
  map. Requires a ``DepthEstimatorContract`` block and
  ``RSkillManifest.weights_uri``; ``runtime`` picks the backend (``pytorch`` = the
  in-tree sidecar for the contract's ``family``, ``tensorrt`` = a backend
  registered under the ``openral.depth_estimator_backends`` entry-point group,
  shipped by OpenRAL Pro). The same VLA-only fields ``"segmenter"`` forbids are
  forbidden, and ``actuators_required`` MUST be empty.
* ``"vlm"`` — vision/video-language model used as a scene-understanding
  perception component (e.g. Qwen3.5-4B NF4). Accepts RGB image or video
  frames and a natural-language query; returns a text answer. Emits no
  actions or bounding boxes. Runs at S2 rate (``role: "s2"``), so it is
  surfaced to the reasoner as a read-only scene-query tool, never as an
  ``ExecuteRskill`` policy. ``weights_uri`` REQUIRED; ``actuators_required``
  MUST be empty; ``action_contract``, ``state_contract``, ``detector``,
  ``ros_integration``, ``processors``, ``image_preprocessing``,
  ``n_action_steps``, and ``starting_pose`` are FORBIDDEN. ``model_family``
  is OPTIONAL metadata.
* ``"playbook"`` — a symbolic, human-authored **decision procedure** (a
  Markdown standard-operating-procedure) the S2 Reasoner *reads*, not code it
  executes. Carries no weights, no actuators, no ROS server, no Action
  contract — it is the symbolic counterpart to a ``vla`` policy. Requires a
  ``PlaybookContract`` block and ``role: "s2"``; ``chunk_size`` MUST be
  ``1`` (required field, no Action rows); ``actuators_required`` MUST be empty;
  ``actions`` MUST include ``RSkillAction.PLAN``. ``weights_uri``,
  ``model_family``, ``min_vram_gb``, ``detector``, ``reward``,
  ``ros_integration``, ``processors``, ``image_preprocessing``,
  ``action_contract``, ``state_contract``, ``n_action_steps``, ``starting_pose``
  are FORBIDDEN. Surfaced to the reasoner by injecting its ``PLAYBOOK.md`` body
  into the system prompt (or via a retrieval tool at scale), never as an
  ``ExecuteRskill`` policy.
"""

ROS_WRAPPER_KINDS: frozenset[str] = frozenset({"ros_action", "ros_service"})
"""Kinds that wrap an existing ROS 2 action / service server: no weights, no VRAM, and
dispatchable only while their ``ros_integration.interface_name`` is on the ROS graph."""
# Kinds the policy adapter path runs: a WAM acts exactly like a VLA (it also
# imagines future frames, which the adapter keeps for itself).
POLICY_KINDS: frozenset[str] = frozenset({"vla", "wam"})


def _drop_json_schema_default(schema: dict[str, Any]) -> None:
    """Remove ``default`` from a field's JSON Schema whose value a validator always sets."""
    schema.pop("default", None)


RSKILL_ROLE_BY_KIND: dict[RSkillKind, Literal["s1", "s2"]] = {
    "vla": "s1",
    "wam": "s1",
    "ros_action": "s1",
    "ros_service": "s1",
    "detector": "s1",
    "segmenter": "s1",
    "depth_estimator": "s1",
    "vlm": "s2",
    "reward": "s2",
    "playbook": "s2",
}
"""Slot each ``RSkillKind`` runs in (CLAUDE.md §3 dual-system pattern). A manifest that
omits ``role`` gets this value; one that declares it must match (schema 0.2; 0.1 files are
migrated with a warning). No kind maps to ``"s0"``:
S0 cerebellar control ships as ros2_control controllers, never as an rSkill."""

EXECUTE_RSKILL_KINDS: frozenset[str] = POLICY_KINDS | ROS_WRAPPER_KINDS
"""Kinds the ExecuteRskill runner can dispatch: policies and wrapped ROS servers. Every
other kind is a perception producer (detector / segmenter / depth_estimator), a scene-query
or reward model (vlm / reward), or a decision procedure the reasoner reads (playbook). The
reasoner palette, the runner's resolver and its pre-load gate all read this one set."""

# Embodiment-agnostic rSkills (perception kinds detector / vlm / reward, and
# ``playbook`` decision procedures) do not target a specific embodiment. They
# declare this **explicitly** with the wildcard ``embodiment_tags: ["any"]``
# — never an empty list, which ``_check_embodiment_tags_present``
# rejects. The rSkill↔robot gate (``openral_rskill.loader.rSkill.check_embodiment_tags``)
# treats ``"any"`` in a skill's tags as match-any.


#: Wrapped ROS goals that drive only a mobile base, planned on Nav2's costmap. Spin, BackUp and
#: DriveOnHeading are left out: newer Nav2 lets the goal itself turn their collision checks off.
_ROS_BASE_GOALS: Final[frozenset[tuple[str, str]]] = frozenset(
    {
        ("nav2_msgs", "NavigateToPose"),
        ("nav2_msgs", "NavigateThroughPoses"),
        ("nav2_msgs", "FollowWaypoints"),
        ("nav2_msgs", "FollowGPSWaypoints"),
        ("nav2_msgs", "FollowPath"),
        ("nav2_msgs", "DockRobot"),
        ("nav2_msgs", "UndockRobot"),
        ("opennav_docking_msgs", "DockRobot"),
        ("opennav_docking_msgs", "UndockRobot"),
    }
)
#: Wrapped ROS interfaces that only compute or wait. A plan one returns moves the robot only
#: when OpenRAL replays it.
_ROS_MOVES_NOTHING: Final[frozenset[tuple[str, str]]] = frozenset(
    {
        ("moveit_msgs", "GetMotionPlan"),
        ("moveit_msgs", "GetCartesianPath"),
        ("nav2_msgs", "ComputePathToPose"),
        ("nav2_msgs", "ComputePathThroughPoses"),
        ("nav2_msgs", "SmoothPath"),
        ("nav2_msgs", "IsPathValid"),
        ("nav2_msgs", "Wait"),
    }
)


class RosIntegration(BaseModel):
    """Wiring for an rSkill that wraps an existing ROS 2 action or service.

    Populated when ``RSkillManifest.kind`` is ``"ros_action"`` or
    ``"ros_service"``. The
    ``ROSActionRskill`` adapter reads
    this block at configure time to build the right action / service client
    on the host ``LifecycleNode``.

    Attributes:
        package: IDL package name (e.g. ``"moveit_msgs"``, ``"nav2_msgs"``).
            Imported lazily so manifests for un-installed ROS packages
            still parse — the loader raises
            ``ROSConfigError`` only when the
            skill is actually resolved.
        interface_type: Action / service type name inside ``package`` (e.g.
            ``"MoveGroup"``, ``"NavigateToPose"``).
        interface_name: Fully-qualified ROS path of the running server
            (e.g. ``"/move_action"``, ``"/navigate_to_pose"``).
        result_trajectory_field: Dotted accessor pointing at a
            ``trajectory_msgs/JointTrajectory`` inside the action result
            (e.g. ``"planned_trajectory.joint_trajectory"`` for MoveIt's
            ``MoveGroup``). When set, the adapter replays one waypoint per
            ``step`` call onto
            ``/openral/candidate_action`` (so the safety supervisor + HAL
            see every position). When ``None`` the action is treated as
            result-only: the adapter awaits the action result, raises
            ``ROSRskillGoalSatisfied`` on
            success, and never emits an
            ``Action`` chunk. This second mode
            covers wrapped ROS packages that drive actuators on their own
            (Nav2's behaviour tree publishes ``cmd_vel`` directly).
        default_goal_json: JSON dict literal used to construct the goal
            message. v1 hard-codes the target here — the structured-prompt
            path that lowers LLM-emitted JSON into
            ``ExecuteRskill.Goal.prompt_metadata_json`` is a follow-up.
            REQUIRED so that a wrapped skill is always invocable end-to-end
            without per-call schema work.
        ros_dependencies: Apt / colcon packages the operator must have
            installed for the wrapped server to be reachable (e.g.
            ``"ros-${ROS_DISTRO}-moveit"``). Surfaced by ``ral skill check``
            and quoted in ``ROSConfigError``
            messages when the action client fails to connect.
        completes_task_on_success: Opt-in: the wrapped action's own success is
            the task's success, so the reasoner completes its active mission
            task when this skill's goal succeeds — no reward model or VLM
            verdict needed. Set it only for actions whose success criterion
            *is* the task (Nav2 ``NavigateToPose``: SUCCEEDED means "within the
            goal tolerance of the pose"), never for a planner whose success only
            means "a plan exists". Default ``False`` keeps the reward / VLM gate.

    Example:
        >>> ri = RosIntegration(
        ...     package="moveit_msgs",
        ...     interface_type="MoveGroup",
        ...     interface_name="/move_action",
        ...     result_trajectory_field="planned_trajectory.joint_trajectory",
        ...     default_goal_json='{"target_joint_positions": [0, 0, 0, 0, 0, 0, 0]}',
        ...     ros_dependencies=["ros-${ROS_DISTRO}-moveit"],
        ... )
        >>> ri.package
        'moveit_msgs'
    """

    model_config = ConfigDict(extra="forbid")

    package: str = Field(min_length=1, max_length=200)
    interface_type: str = Field(min_length=1, max_length=200)
    interface_name: str = Field(min_length=1, max_length=200)
    result_trajectory_field: str | None = Field(default=None, max_length=200)
    default_goal_json: str = Field(min_length=2, max_length=10_000)
    ros_dependencies: list[str] = Field(default_factory=list)
    completes_task_on_success: bool = False
    goal_builder: Literal["joint", "pose", "look_at", "moveit"] | None = None
    """Optional goal-lowering adapter over the shared
    ``ROSActionRskill`` MoveGroup engine. ``None`` (the default) sends
    ``default_goal_json`` + LLM overrides verbatim (the raw-IDL escape hatch).
    The named builders consume a typed block from the merged goal and lower it
    into MoveGroup constraints:

    * ``"joint"`` — a ``joint`` block (``positions``, ``joint_names``) →
      ``joint_constraints`` (``JointGoalRskill``).
    * ``"pose"`` — a ``pose`` block (``position``, ``orientation`` as a
      quaternion array with ``quaternion_order``, ``link_name``) → MoveGroup
      position + orientation constraints for a Cartesian end-effector goal
      (``PoseGoalRskill``).
    * ``"moveit"`` — the reasoner-level goal of the one MoveIt rSkill
      (``target``: named pose / joints / end-effector pose / look-at, in the robot's
      own names), lowered per robot by ``openral_rskill.moveit_goal`` into one of the
      three below.
    * ``"look_at"`` — a ``look_at`` block (``target_xyz``, ``camera``, …) → the
      same pose-constraint lowering, with the gaze pose computed from the
      camera's live TF pose (``LookAtRskill``,
      a specialisation of the ``pose`` builder)."""

    @field_validator("package")
    @classmethod
    def _check_package_is_ros_interface(cls, v: str) -> str:
        """``package`` is imported, so it must name a rosidl IDL package."""
        try:  # ValueError so pydantic raises a ValidationError (see SceneComposition)
            return check_ros_interface_package(v, setting="ros_integration.package")
        except ROSConfigError as exc:
            raise ValueError(str(exc)) from exc

    @field_validator("interface_name")
    @classmethod
    def _check_interface_name_is_ros_path(cls, v: str) -> str:
        """``interface_name`` is the running server's ROS topic path."""
        if not v.startswith("/"):
            raise ValueError(
                f"RosIntegration.interface_name must be a fully-qualified ROS "
                f"path starting with '/', got {v!r}."
            )
        return v

    @field_validator("default_goal_json")
    @classmethod
    def _check_default_goal_json_parses(cls, v: str) -> str:
        """Reject manifests that ship un-parseable goal JSON."""
        import json  # noqa: PLC0415  # reason: stdlib, defer to keep import-time cheap

        try:
            parsed = json.loads(v)
        except json.JSONDecodeError as exc:
            raise ValueError(f"RosIntegration.default_goal_json is not valid JSON: {exc}") from exc
        if not isinstance(parsed, dict):
            raise ValueError(
                "RosIntegration.default_goal_json must encode a JSON object, "
                f"got {type(parsed).__name__}."
            )
        return v

    @property
    def kernel_bypass(self) -> str:
        """Why the safety kernel might not see the wrapped server's motion; ``""`` when it does.

        An allowlist of ``(package, interface_type)``: MoveIt ``MoveGroup`` when OpenRAL
        replays the plan (``ROSActionRskill`` also requires ``plan_only``), Nav2 base
        goals (``moves_base_itself``, routed or refused by the deploy) and interfaces that
        move nothing. The runner and the reasoner palette refuse every other type. A type
        joins by a reviewed change to the sets above this class, never by a manifest field:
        a skill could set that itself.

        Example:
            >>> gripper = RosIntegration(
            ...     package="franka_msgs",
            ...     interface_type="Grasp",
            ...     interface_name="/franka_gripper/grasp",
            ...     default_goal_json="{}",
            ... )
            >>> "not on the reviewed list" in gripper.kernel_bypass
            True
        """
        wrapped = (self.package, self.interface_type)
        if wrapped in _ROS_BASE_GOALS or wrapped in _ROS_MOVES_NOTHING:
            return ""
        what = f"{self.package}/{self.interface_type} at {self.interface_name!r}"
        if wrapped == ("moveit_msgs", "MoveGroup"):
            if self.result_trajectory_field is not None:
                return ""
            return (
                f"{what} has no result_trajectory_field, so OpenRAL would not replay the plan "
                "through the safety kernel"
            )
        return (
            f"{what} is not on the reviewed list of wrapped ROS interfaces, so the safety "
            "kernel might not check a motion it starts. Wrap a planner that returns a "
            "trajectory OpenRAL replays, or add the type to the list in openral_core/schemas.py "
            "(RosIntegration.kernel_bypass) in a reviewed change"
        )

    @property
    def moves_base_itself(self) -> bool:
        """Whether the wrapped server drives a mobile base with its own velocity stream.

        True for the reviewed Nav2 and docking goals; ``kernel_bypass`` refuses the rest.
        On a real robot the runner refuses such a skill unless the deploy says that it
        routes that stream through the safety kernel (``openral_hal.mobile_base_bridge``'s
        ``base_motion_refusal``; ``BASE_MOTION_NOT_STATED``).

        Example:
            >>> RosIntegration(
            ...     package="nav2_msgs",
            ...     interface_type="NavigateToPose",
            ...     interface_name="/navigate_to_pose",
            ...     default_goal_json="{}",
            ... ).moves_base_itself
            True
        """
        return (self.package, self.interface_type) in _ROS_BASE_GOALS


#: Default of the runner's and the reasoner's ``base_motion_refusal`` parameter: on a real robot
#: it refuses a ``RosIntegration.moves_base_itself`` skill. The deploy launch sets the parameter,
#: to ``""`` when the twist is relayed through the safety kernel.
BASE_MOTION_NOT_STATED: Final[str] = (
    "on a real robot a server that drives the base itself runs only when the deploy says that "
    "its velocity passes the safety kernel, and nothing did (parameter base_motion_refusal). "
    "Start it with `openral deploy run`"
)


class DetectorEngine(str, Enum):
    """Backend that executes a ``kind: "detector"`` rSkill.

    Selects which runtime detector class ``build_manifest_detector``
    constructs. ``None`` (the default on ``DetectorContract``) preserves
    the legacy ``runtime``-keyed dispatch: ``runtime: onnx``/``tensorrt`` →
    RT-DETR ONNX, ``runtime: pytorch`` → the LocateAnything VLM sidecar. Set it
    explicitly to opt into a backend that the ``runtime`` value alone cannot
    disambiguate (e.g. an in-process Transformers open-vocabulary detector,
    which is also ``runtime: pytorch``).

    Attributes:
        RTDETR_ONNX: Fixed-label RT-DETR / D-FINE ONNX export (CPU / NVMM
            tiers). Equivalent to leaving ``engine`` unset with an
            ``onnx``/``tensorrt`` runtime.
        VLM_SIDECAR: Out-of-process open-vocabulary visual-grounding VLM
            (LocateAnything-3B). Equivalent to leaving ``engine`` unset with a
            ``pytorch`` runtime. Query-driven (prompted).
        OVB_SIDECAR: Out-of-process Open Vision Banana generative perception
            model (FLUX.2 [klein] fine-tuned to paint referring-segmentation
            masks). Query-driven: the query becomes a referring expression, the
            painted mask is decoded in the main env and each connected region
            becomes one box. Needs the ``DetectorContract.ovb`` block.
        ZEROSHOT_HF: In-process Transformers open-vocabulary detector
            (``AutoModelForZeroShotObjectDetection`` — e.g. OmDet-Turbo). Runs
            against a **fixed** class vocabulary (the manifest ``labels``)
            every frame, so it behaves like a large closed-vocabulary detector
            that needs no prompting — an unprompted background producer that
            populates the world object list with far more than the 80 COCO
            classes.
        SAM3_HF: In-process Meta SAM 3 (``Sam3Model`` — ``facebook/sam3``)
            text-prompted concept segmenter, run one forward pass per label of
            the query; each instance becomes one box named with the label it
            was prompted with. Query-driven (an on-demand locator).

    Example:
        >>> DetectorEngine.ZEROSHOT_HF.value
        'zeroshot_hf'
        >>> DetectorEngine.SAM3_HF.value
        'sam3_hf'
    """

    RTDETR_ONNX = "rtdetr_onnx"
    VLM_SIDECAR = "vlm_sidecar"
    ZEROSHOT_HF = "zeroshot_hf"
    OVB_SIDECAR = "ovb_sidecar"
    SAM3_HF = "sam3_hf"


class DetectorMode(str, Enum):
    """Invocation mode of a ``kind: "detector"`` rSkill.

    The axis **orthogonal** to ``DetectorEngine``: where ``engine`` says
    *how* the model runs, ``mode`` says *when the reasoner invokes it* and
    therefore how its output reaches the LLM.

    Attributes:
        CONTINUOUS: An always-on background producer. Runs on the camera tee
            every frame and streams ``ObjectsMetadata`` into
            ``WorldState.detected_objects``; the reasoner reads it **passively**
            (via world state / ``recall_object``) and never prompts it. It is
            **not** an ExecuteRskill-dispatchable tool and carries no actuation
            authority. RT-DETR (closed vocab) and OmDet-Turbo (frozen open
            vocab) are continuous. The reasoner may still toggle it via
            ``LifecycleTransitionTool`` to free VRAM.
        ON_DEMAND: A prompted locator the reasoner invokes only when it needs
            to find a specific object **right now**. Surfaces the read-only
            ``locate_in_view`` tool backed by an open-vocabulary
            detector; it is not run continuously. LocateAnything is on-demand.

    The two modes cleanly separate "open-vocabulary" from "prompting":
    continuous detectors cover a fixed bank of classes the reasoner reads for
    free; the on-demand locator handles the long tail that bank does not cover.

    Example:
        >>> DetectorMode.CONTINUOUS.value
        'continuous'
        >>> DetectorMode.ON_DEMAND.value
        'on_demand'
    """

    CONTINUOUS = "continuous"
    ON_DEMAND = "on_demand"


class OvbDetectorConfig(BaseModel):
    """Diffusion settings for an ``engine: ovb_sidecar`` detector.

    Open Vision Banana ships a fine-tuned FLUX.2 [klein] *transformer* only; the
    sidecar assembles it into the base ``Flux2KleinPipeline`` (text encoder,
    VAE, scheduler). The manifest's ``weights_uri`` names the OVB repo, this
    block names the base pipeline and the transformer subfolder inside the OVB
    repo, both pinned so a trace replays the exact weights (CLAUDE.md §1.8).

    Attributes:
        base_pipeline_uri: ``hf://<repo>@<40-hex sha>`` of the base FLUX.2
            [klein] pipeline the OVB transformer was fine-tuned from.
        transformer_subfolder: Path of the fine-tuned ``transformer/`` folder
            inside the ``weights_uri`` repo.
        num_inference_steps: Denoising steps per query (upstream default 28).
        guidance_scale: Classifier-free guidance scale (upstream default 3.5).
        seed: Generator seed, fixed so a query is reproducible.

    Example:
        >>> c = OvbDetectorConfig(
        ...     base_pipeline_uri="hf://black-forest-labs/FLUX.2-klein-base-4B@"
        ...     "a3b4f4849157f664bdbc776fd7453c2783562f4d",
        ...     transformer_subfolder="final_models/4B/zeroshot/"
        ...     "checkpoint-87500-95000-w25/transformer",
        ... )
        >>> c.num_inference_steps
        28
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    base_pipeline_uri: str = Field(
        pattern=r"^hf:\/\/[A-Za-z0-9][A-Za-z0-9._-]*\/[A-Za-z0-9._-]+@[0-9a-f]{40}$"
    )
    transformer_subfolder: str = Field(pattern=r"^[A-Za-z0-9._-]+(?:\/[A-Za-z0-9._-]+)*$")
    num_inference_steps: int = Field(default=28, gt=0)
    guidance_scale: float = Field(default=3.5, ge=0.0)
    seed: int = Field(default=0, ge=0)


class DetectorContract(BaseModel):
    """Manifest contract for ``kind: "detector"`` rSkills.

    Carries the configuration the runtime
    ``ObjectsDetector`` needs to instantiate an
    exported detection model (RT-DETR / D-FINE ONNX) and match its output
    indices to semantic class labels.

    Required when ``RSkillManifest.kind`` is ``"detector"``; forbidden
    for all other kinds (enforced by
    ``RSkillManifest._check_kind_consistency``).

    Attributes:
        labels: Ordered class-label list; the integer class-id the model
            emits is used as an index into this list.  At least one label
            is required.
        input_size: Model input resolution as ``(width, height)`` in pixels.
            Both dimensions must be > 0.  Default ``(640, 640)`` matches the
            RT-DETR / D-FINE default export resolution.
        score_threshold: Detections with confidence below this value are
            discarded before publishing.  Must be in ``[0.0, 1.0]``.
            Default ``0.5``.
        engine: Optional explicit backend selector (``DetectorEngine``).
            ``None`` (default) keeps the legacy ``runtime``-keyed dispatch.
            Set it to disambiguate backends that share a ``runtime`` — e.g.
            ``zeroshot_hf`` for an in-process Transformers open-vocabulary
            detector, which is ``runtime: pytorch`` like the VLM sidecar.
        mode: Invocation mode (``DetectorMode``; default ``continuous``).
            Declares whether the detector is an always-on background producer
            (output reaches the reasoner via world state) or an on-demand
            prompted locator (surfaces the ``locate_in_view`` tool).

    Example:
        >>> c = DetectorContract(
        ...     labels=["person", "bicycle", "car"],
        ...     input_size=(640, 640),
        ...     score_threshold=0.4,
        ... )
        >>> c.labels[0]
        'person'
        >>> c.mode
        <DetectorMode.CONTINUOUS: 'continuous'>
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    labels: list[str] = Field(min_length=1)
    input_size: tuple[int, int] = (640, 640)
    score_threshold: float = Field(ge=0.0, le=1.0, default=0.5)
    engine: DetectorEngine | None = None
    mode: DetectorMode = DetectorMode.CONTINUOUS
    # VLM-sidecar detectors (LocateAnything-3B) resize each frame so its longest
    # edge is at most this many pixels before grounding. Lower = fewer image
    # tokens = lower activation VRAM peak (the lever for co-residency with a
    # reward model on a small GPU); higher = sharper. ``None`` keeps the
    # backend default (1024). Ignored by ONNX/zero-shot detectors.
    max_side: int | None = Field(default=None, gt=0)
    # Base pipeline + transformer subfolder for ``engine: ovb_sidecar``; required
    # for that engine and forbidden for every other one.
    ovb: OvbDetectorConfig | None = None

    @model_validator(mode="after")
    def _check_ovb_block(self) -> DetectorContract:
        """``ovb`` is present iff ``engine`` is ``ovb_sidecar``."""
        is_ovb = self.engine is DetectorEngine.OVB_SIDECAR
        if is_ovb and self.ovb is None:
            raise ValueError("DetectorContract: engine 'ovb_sidecar' needs an `ovb` block.")
        if not is_ovb and self.ovb is not None:
            raise ValueError(
                f"DetectorContract: `ovb` is only valid with engine 'ovb_sidecar' "
                f"(engine={self.engine!r})."
            )
        return self

    @field_validator("input_size")
    @classmethod
    def _check_input_size_positive(cls, v: tuple[int, int]) -> tuple[int, int]:
        """Both width and height must be strictly positive."""
        w, h = v
        if w <= 0 or h <= 0:
            raise ValueError(
                f"DetectorContract.input_size must have both dimensions > 0, got {v!r}."
            )
        return v


class SegmenterEngine(str, Enum):
    """Backend that executes a ``kind: "segmenter"`` rSkill.

    The segmenter counterpart of ``DetectorEngine``. There is no legacy
    ``runtime``-keyed fallback to preserve here, so
    ``SegmenterContract.engine`` is REQUIRED — a segmenter manifest always
    names its backend outright.

    Attributes:
        SAM2_HF: In-process Transformers ``Sam2Model`` promptable segmenter
            (SAM 2.1 Hiera). Consumes positive/negative point prompts in pixel
            coordinates and emits binary masks at the frame's own resolution.
        SAM3_HF: In-process Transformers ``Sam3TrackerModel`` (SAM 3's point / box
            prompted head), same prompts and masks as ``SAM2_HF``. Shares one SAM 3
            per process with a ``DetectorEngine.SAM3_HF`` locator: the tracker reuses
            the locator's vision backbone.

    Example:
        >>> SegmenterEngine.SAM2_HF.value
        'sam2_hf'
        >>> SegmenterEngine.SAM3_HF.value
        'sam3_hf'
    """

    SAM2_HF = "sam2_hf"
    SAM3_HF = "sam3_hf"


class SegmenterContract(BaseModel):
    """Manifest contract for ``kind: "segmenter"`` rSkills.

    The sibling of ``DetectorContract`` for models that answer a
    **geometric** prompt rather than a semantic one: a detector is asked
    "where are the cups?" and replies with labelled, scored boxes; a
    segmenter is asked "what is the extent of the thing under *this
    pixel*?" and replies with a mask. It carries **no** ``labels`` and
    **no** ``score_threshold`` — it never classifies, and its consumer
    never gates on model confidence.

    That is a safety property, not an oversight: the mask feeds the HAL's
    vision attachment-evidence producer, which turns masked depth into the
    collision payload a manipulator plans around. Only geometry (containment
    between the jaws, payload extent, depth validity) can reject a bad mask;
    a measured instance of a 59.8%-of-frame mask returned at the model's own
    top score of 0.977 is what removed ``score_threshold`` from this
    contract.

    Required when ``RSkillManifest.kind`` is ``"segmenter"``; forbidden for
    all other kinds (``RSkillManifest._check_kind_consistency``). Like
    ``detector`` / ``vlm``, a pure perception producer: no Action chunks, no
    actuators.

    Attributes:
        engine: Backend that executes the model (``SegmenterEngine``).
            REQUIRED — there is no ``runtime``-keyed fallback for this kind.
        max_prompt_points: Upper bound on how many prompt points one request may
            carry (positive TCP point plus optional negative jaw-tip points).
            Bounds the request so a caller cannot make one segmentation
            unboundedly expensive. Default ``8``.
        multimask: Ask the backend for its multi-hypothesis head (SAM 2 returns
            three nested candidates per point prompt) instead of a single mask.
            The consumer picks among candidates on **geometry**, never on the
            model's per-candidate score. Default ``True``.
        min_mask_area_px: Masks smaller than this many set pixels are discarded
            as degenerate before they ever reach the depth intersection — a
            handful of pixels cannot bound a payload. Default ``64``.

    Example:
        >>> c = SegmenterContract(engine=SegmenterEngine.SAM2_HF)
        >>> c.engine.value
        'sam2_hf'
        >>> (c.max_prompt_points, c.multimask, c.min_mask_area_px)
        (8, True, 64)
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    engine: SegmenterEngine
    max_prompt_points: int = Field(default=8, ge=1)
    multimask: bool = True
    min_mask_area_px: int = Field(default=64, ge=1)


class DepthEstimatorFamily(str, Enum):
    """Model family of a ``kind: "depth_estimator"`` rSkill: which network the backend runs.

    Attributes:
        DA3: Depth Anything 3 (``depth-anything/DA3*``), the ``depth-anything-3``
            package. ``DA3METRIC-*`` predicts canonical depth; the main series
            (``DA3-SMALL`` ..) predicts relative depth plus its own camera.
        DEPTH_PRO2: Apple Depth Pro 2 (``apple/DepthPro2-*``), the ``depth_pro_2``
            package. Predicts metres given the camera's focal length in pixels.

    Example:
        >>> DepthEstimatorFamily.DEPTH_PRO2.value
        'depth_pro2'
    """

    DA3 = "da3"
    DEPTH_PRO2 = "depth_pro2"


class DepthOutput(str, Enum):
    """What a depth estimator's raw output means, so the consumer knows how to get metres.

    Attributes:
        METRIC: Metres along the optical axis. The backend is given the camera's focal
            length in pixels of the image it sees (Depth Pro 2's ``f_px``).
        CANONICAL_FOCAL: Depth at a fixed canonical focal length:
            ``metres = mean(fx, fy) * raw / canonical_focal_px``, with ``fx``/``fy`` the
            camera focal scaled to the output raster (DA3METRIC, focal 300).
        RELATIVE: Not documented as metric (DA3 main series). Never converted to metres
            and never fed to the safety kernel's world map (metric mode refuses it). Only
            the SLAM path uses it, with the model's own K, and publishes it unconverted:
            nvblox and cuVSLAM read it as approximately metres, so the ``/map`` and the
            odometry scale carry the model's scale error.

    Example:
        >>> DepthOutput.CANONICAL_FOCAL.value
        'canonical_focal'
    """

    METRIC = "metric"
    CANONICAL_FOCAL = "canonical_focal"
    RELATIVE = "relative"


class DepthEstimatorContract(BaseModel):
    """Manifest contract for ``kind: "depth_estimator"`` rSkills.

    A monocular depth model turns one RGB frame into a dense depth raster. The
    depth provider node (``openral_perception_ros``) sends it frames over the
    sidecar wire and converts the raw output to metres with the camera's own
    calibrated focal length, never a focal the model guesses: a cloud placed for
    collision checking must scale with the real lens.

    Required when ``RSkillManifest.kind`` is ``"depth_estimator"``; forbidden for
    every other kind. ``RSkillManifest.runtime`` picks the backend: ``pytorch`` runs
    the in-tree sidecar for ``family``; any other runtime (``tensorrt``) is looked up
    in the ``openral.depth_estimator_backends`` entry-point group.

    Attributes:
        family: Which network the backend runs (``DepthEstimatorFamily``).
        output: What the raw output means (``DepthOutput``).
        canonical_focal_px: The focal length (pixels) ``canonical_focal`` output is
            expressed at. REQUIRED for ``canonical_focal``, forbidden otherwise.
        process_res: Longest side the backend resizes a frame to before inference;
            ``None`` = the model's native input resolution (Depth Pro 2 runs at the
            input's own size).
        predicts_intrinsics: The backend returns its own pinhole estimate with every
            raster. Only such a model can serve the SLAM path, which has no
            ``CameraInfo`` to convert with.

    Example:
        >>> c = DepthEstimatorContract(
        ...     family=DepthEstimatorFamily.DA3,
        ...     output=DepthOutput.CANONICAL_FOCAL,
        ...     canonical_focal_px=300.0,
        ...     process_res=504,
        ... )
        >>> (c.output.value, c.canonical_focal_px, c.predicts_intrinsics)
        ('canonical_focal', 300.0, False)
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    family: DepthEstimatorFamily
    output: DepthOutput
    canonical_focal_px: float | None = Field(default=None, gt=0.0)
    process_res: int | None = Field(default=None, ge=14)
    predicts_intrinsics: bool = False

    @model_validator(mode="after")
    def _check_canonical_focal(self) -> DepthEstimatorContract:
        """``canonical_focal_px`` is set exactly when ``output`` is ``canonical_focal``."""
        canonical = self.output is DepthOutput.CANONICAL_FOCAL
        if canonical != (self.canonical_focal_px is not None):
            raise ValueError(
                "DepthEstimatorContract: canonical_focal_px is required for "
                "output='canonical_focal' and forbidden otherwise "
                f"(output={self.output.value!r}, canonical_focal_px={self.canonical_focal_px!r})"
            )
        return self


class RewardContract(BaseModel):
    """Manifest contract for ``kind: "reward"`` rSkills.

    Carries the configuration a robotic **reward / progress-monitor** model
    (e.g. Robometer-4B, a Qwen3-VL-4B reward foundation model) needs to score
    a rollout. A reward skill runs in parallel with a ``kind: "vla"`` policy,
    continuously ingesting the VLA's camera frames into a rolling window, and
    emits per-frame **progress** ∈ ``progress_range`` and per-frame **success**
    probability. The Reasoner queries it on demand (``QueryTaskProgressTool``)
    to decide whether to continue, escalate to a scene VLM, advance, or replan.
    The signal is **advisory only** — it never actuates and never gates motors
    (CLAUDE.md §1.1).

    Required when ``RSkillManifest.kind`` is ``"reward"``; forbidden for all
    other kinds (enforced by ``RSkillManifest._check_kind_consistency``).
    Like ``detector`` / ``vlm``, a reward skill is a pure perception consumer:
    it emits no Action chunks and requires no actuators.

    Attributes:
        progress_range: ``(min, max)`` of the normalized per-frame progress
            scalar. Default ``(0.0, 1.0)`` — Robometer's discrete/binned mode
            (see ``num_bins``) emits progress already in ``[0, 1]``.
        success_threshold: Per-frame success probability at/above which the
            frame is considered a task success. In ``[0.0, 1.0]``; default
            ``0.5``.
        preference: Whether the model also exposes a trajectory-preference
            head (Robometer does). Default ``False`` — the progress/success
            path is the Reasoner-facing contract; preference is future work.
        backend: Which reward runtime scores this skill. ``"robometer"``
            (default) → the fine-tuned Robometer RewardModel in-process;
            ``"topreward"`` → the zero-shot TOPReward monitor (lerobot
            ``TOPRewardModel``, per-frame progress from a prefix sweep of
            ``P("True" | video, instruction)``), run in-process. Selects the
            backend in ``build_reward_monitor``; existing manifests default to
            ``"robometer"`` so behavior is unchanged.
        frame_window_s: Length of the rolling frame buffer in seconds. The node
            evicts frames older than this relative to the newest. Must be > 0.
        target_fps: Frame-sampling rate fed to the model (Robometer's example
            uses 3 fps). Must be > 0. This is an S2-cadence monitor, not a
            per-control-step signal.
        num_bins: Discrete-mode bin count for the progress head. Robometer's
            discrete mode yields per-frame normalized progress in ``[0, 1]``;
            continuous mode yields raw regression values. Must be > 0;
            default ``100``.
        instruction_required: Whether a natural-language task instruction must
            accompany the frames (Robometer requires one). Default ``True``.
        check_floor: Below this progress value the attempt is clearly not done
            → no VLM adjudication, straight to the replanning ladder. Must be
            ≤ ``success_threshold``; default ``0.4`` (calibrated for robometer's
            loose/general eval distribution that wanders ~0.55-0.78).
        plateau_window_s: Trailing window (seconds) over which
            ``progress_trend ≈ 0`` indicates the policy has stopped getting
            closer to the goal. Default ``3.0``.
        plateau_tolerance: ε band absorbing critic noise when deciding whether
            the trend is flat. Default ``0.05``.
        default_patience_s: Baseline execution ceiling (seconds) used as a
            backstop before the Reasoner escalates. Default ``30.0``.

    Example:
        >>> c = RewardContract(frame_window_s=8.0, target_fps=3.0)
        >>> c.progress_range
        (0.0, 1.0)
        >>> c.success_threshold
        0.5
        >>> c.check_floor
        0.4
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    progress_range: tuple[float, float] = (0.0, 1.0)
    success_threshold: float = Field(ge=0.0, le=1.0, default=0.5)
    preference: bool = False
    backend: Literal["robometer", "topreward"] = "robometer"
    frame_window_s: float = Field(gt=0.0)
    target_fps: float = Field(gt=0.0)
    num_bins: int = Field(gt=0, default=100)
    instruction_required: bool = True
    check_floor: float = Field(ge=0.0, le=1.0, default=0.4)
    plateau_window_s: float = Field(gt=0.0, default=3.0)
    plateau_tolerance: float = Field(ge=0.0, default=0.05)
    default_patience_s: float = Field(gt=0.0, default=30.0)

    @field_validator("progress_range")
    @classmethod
    def _check_progress_range(cls, v: tuple[float, float]) -> tuple[float, float]:
        """``progress_range`` must be a non-degenerate ``(min, max)`` interval."""
        lo, hi = v
        if hi <= lo:
            raise ValueError(f"RewardContract.progress_range must have max > min, got {v!r}.")
        return v

    @model_validator(mode="after")
    def _check_floor_le_threshold(self) -> RewardContract:
        """``check_floor`` must be ≤ ``success_threshold``."""
        if self.check_floor > self.success_threshold:
            raise ValueError(
                f"RewardContract.check_floor ({self.check_floor}) must be ≤ "
                f"success_threshold ({self.success_threshold})."
            )
        return self


class PlaybookContract(BaseModel):
    """Manifest contract for ``kind: "playbook"`` rSkills.

    A **playbook** is a human-authored standard-operating-procedure — a
    structured Markdown document describing *how the S2 Reasoner should approach
    a class of task*: its trigger, the ordered decision steps it composes from
    existing reasoner tools, the bound on those steps, and its verifiable
    acceptance (``done``) predicate. It is **content the reasoner reads, never
    code it executes**, and carries no weights, actuators, ROS server, or Action
    contract — the symbolic counterpart to a ``vla`` policy.

    Required when ``RSkillManifest.kind`` is ``"playbook"``; forbidden for
    all other kinds (enforced by ``RSkillManifest._check_kind_consistency``).
    The ``body_uri`` Markdown body is what the reasoner injects into its system
    prompt (or retrieves by ``trigger`` similarity at scale); the manifest
    ``description`` + ``trigger`` drive selection. Advisory only — a playbook
    changes what the LLM *decides*, never its actuation authority: every motion
    it triggers is still an ``ExecuteRskill`` → Action chunk → C++ safety kernel
    (CLAUDE.md §1.1).

    Attributes:
        trigger: Natural-language description of when this playbook applies.
            Used as the retrieval key when more playbooks are installed than
            fit the system prompt (the deferred ``load_playbook`` tool).
        body_uri: Repo-relative path to the Markdown SOP (e.g. ``"./PLAYBOOK.md"``).
        composes_tools: The ``ReasonerToolCall`` discriminators the SOP uses
            (``execute_rskill``, ``recall_object``, ``locate_in_view``,
            ``query_scene``, ``query_task_progress``, ``memory_write``,
            ``memory_search`` …). Advisory — a manifest-level hint of the
            playbook's tool surface; at least one entry is required.
        done_predicate: Natural-language acceptance test the playbook verifies
            before declaring success (e.g. ``"the target object is in the
            gripper"``).
        max_steps: Hard bound on the number of tool calls before the playbook
            must terminate (no hidden default — CLAUDE.md §1.4). Must be > 0.

    Example:
        >>> p = PlaybookContract(
        ...     trigger="the goal names a physical object whose location is not given",
        ...     body_uri="./PLAYBOOK.md",
        ...     composes_tools=["recall_object", "locate_in_view", "execute_rskill"],
        ...     done_predicate="the target object is confirmed in view at a known pose",
        ...     max_steps=12,
        ... )
        >>> p.max_steps
        12
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    trigger: str = Field(min_length=1, max_length=500)
    body_uri: str = Field(min_length=1)
    composes_tools: list[str] = Field(min_length=1)
    done_predicate: str = Field(min_length=1, max_length=500)
    max_steps: int = Field(gt=0)


class RSkillManifest(BaseModel):
    """Pydantic model of the ``rskill.yaml`` package manifest (V1).

    On-disk schema for an rSkill HF Hub repo; loaded by capability-checking
    against a ``RobotDescription``, then constructing a runtime
    ``Skill``. Commercial-use posture is derived from
    ``license`` via ``is_commercial_use_allowed``.

    Attributes:
        schema_version: On-disk format version (CLAUDE.md §1.6). ``"0.2"`` is
            current; ``"0.2"`` made ``role`` derived from ``kind``. ``"0.1"`` files
            still load: a declared role that disagrees with the kind is migrated to
            the kind's slot with a ``UserWarning`` (see ``_derive_role``).
            Refusing unknown ``envelope`` keys did not raise it: OpenRAL 0.4.0
            refuses a version it does not know, so robots on it could not load a
            newly published skill, and no published skill has an ``envelope``.
        name: HF Hub identifier ``<owner>/<repo>``, e.g. ``"openral/rskill-pick-cube-so100"``.
        version: SemVer string of the rSkill package (not the wrapped weights).
        license: License posture surfaced at install time; drives ``is_commercial_use_allowed``.
        role: rSkill slot, fixed by ``kind`` — ``"s1"`` (policies, ROS wrappers,
            detector / segmenter) or ``"s2"`` (vlm / reward / playbook). Optional on
            disk: omitted, it is filled from ``RSKILL_ROLE_BY_KIND``; declared, it
            must match (schema 0.2). ``"s0"`` is refused in every version: S0
            ships as ros2_control controllers.
        model_family: Closed VLA / policy family; drives the runner's adapter dispatch.
        embodiment_tags: Robot embodiments targeted; must intersect the robot's tags.
            ``"custom"`` requires ``embodiment_extra``.
        embodiment_extra: Sensor + actuator surface for ``"custom"``; required
            iff ``"custom"`` is tagged, ``None`` otherwise.
        capabilities_required: Per-flag ``RobotCapabilities`` requirements
            the target robot must satisfy.
        sensors_required: Sensor inputs the policy expects. See ``SensorRequirement``.
        actuators_required: At least one ``ActuatorRequirement``; matched
            against the robot's ``action_spec.control_mode``.
        runtime: Preferred inference runtime.
        quantization: Default ``QuantizationConfig`` for this rSkill.
        weights_uri: HF Hub revision-pinned URI or local path to weights;
            production deployments pin a SHA (CLAUDE.md operating principle 8).
        base_weights_uri: Base checkpoint a low-rank adapter in ``weights_uri``
            is merged into at load (``kind`` ``vla``/``wam`` only). When set,
            ``weights_uri`` is the adapter repo — its ``config.json`` and
            processors drive the policy — and the backbone weights come from
            here. Same URI grammar as ``weights_uri``; must differ from it.
        chunk_size: Action-chunk length emitted per ``Skill.step``.
        latency_budget: Latency contract enforced by CI on the reference host (CLAUDE.md §2).
        min_vram_gb: Optional minimum VRAM (GB) per quantization dtype; informational only.
        fallback_skill_id: rSkill id to substitute on failure (RFC §8.3 replanning ladder).
        benchmarks: Canonical suite id → success rate ``[0.0, 1.0]``; full
            per-task breakdown lives in the matching ``eval/<key>.json``.
        evaluated_tasks: Benchmark task ids / families trained or validated on;
            gates a scene's ``task.id`` against it (empty = permissive).
        sim_env_control_mode: Optional simulator controller override
            (``"relative"``/``"absolute"``); ``None`` = backend default.
        gravity_compensation: Whether the arm controller the checkpoint was trained
            under added gravity feed-forward. ``False`` (a policy trained on a twin whose
            arms sag under gravity): a twin that compensates gravity (Isaac
            ``gravity_compensation``) turns it off for this skill's goals, from the
            starting pose to the goal's end, so the policy runs under the dynamics it
            was trained on. ``True`` (default): the twin keeps its scene setting.
        policy_extras: Adapter-owned runtime knobs copied into ``VLASpec.extra``
            at CLI composition.
        paper_url: Canonical paper URL for this skill / family.
        dataset_uri: HF Hub URI for the training dataset.
        source_repo: HF Hub URI for the upstream weights repo.
        description: REQUIRED. Short (1-500 char) summary surfaced to operators
            and the reasoner's tool palette.
        default_prompt: Optional verbatim task string the checkpoint was
            trained on; fallback when the goal's ``prompt`` is empty.
        actions: REQUIRED. Closed-vocabulary action verbs (≥1); see ``RSkillAction``.
        objects: Optional free-form object keywords (discriminative hints for the LLM).
        scenes: Optional free-form scene / environment keywords.
        processors: Per-file lerobot ``PolicyProcessorPipeline`` URIs; required
            for modern families (``smolvla``/``pi05``/``xvla``/``diffusion``/``rldx``).
        image_preprocessing: Per-checkpoint image knobs (flip, camera renames);
            ``None`` = schema defaults.
        state_contract: Per-checkpoint proprioception layout.
        action_contract: Per-checkpoint action vector contract (dim + optional representation).
        n_action_steps: Replay cadence; omit when equal to ``chunk_size``.

    Example:
        >>> m = RSkillManifest(
        ...     name="openral/rskill-pick-cube-so100",
        ...     version="0.1.0",
        ...     license=RSkillLicensePosture.APACHE_2_0,
        ...     role="s1",
        ...     kind="vla",
        ...     model_family="smolvla",
        ...     embodiment_tags=["so100_follower"],
        ...     runtime=RSkillRuntime.PYTORCH,
        ...     weights_uri="hf://lerobot/smolvla_base",
        ...     chunk_size=16,
        ...     latency_budget=RSkillLatencyBudget(per_chunk_ms=100.0),
        ...     description="Pick a cube on the SO-100 follower arm.",
        ...     actions=[RSkillAction.PICK],
        ...     objects=["cube"],
        ...     scenes=["tabletop"],
        ...     actuators_required=[
        ...         ActuatorRequirement(
        ...             kind=ControlMode.JOINT_POSITION,
        ...             control_mode_semantics=ControlModeSemantics(mode="absolute"),
        ...         ),
        ...     ],
        ...     processors=RSkillProcessors(
        ...         preprocessor_uri="hf://lerobot/smolvla_base/policy_preprocessor.json",
        ...         postprocessor_uri="hf://lerobot/smolvla_base/policy_postprocessor.json",
        ...     ),
        ... )
        >>> m.is_commercial_use_allowed
        True
        >>> m.schema_version
        '0.2'
    """

    model_config = ConfigDict(use_enum_values=False, extra="forbid")

    schema_version: Literal["0.1", "0.2"] = "0.2"
    name: str = Field(pattern=_HF_HUB_ID_PATTERN)
    version: str = Field(pattern=_SEMVER_PATTERN)
    license: RSkillLicensePosture = RSkillLicensePosture.UNKNOWN
    # Optional on disk: ``_derive_role`` sets it from ``kind`` before validation, so the
    # default is never what a validated manifest carries. The published JSON Schema
    # therefore states no default (``_drop_json_schema_default``).
    role: Literal["s1", "s2"] = Field(default="s1", json_schema_extra=_drop_json_schema_default)
    # Discriminator selecting the loader / runner branch. Required (no
    # default) so every manifest declares it explicitly — see
    # ``RSkillKind`` for the semantics of each value and which other
    # fields are required / forbidden per kind.
    kind: RSkillKind
    # Required when `kind == "vla"`, forbidden otherwise (enforced by
    # ``_check_kind_consistency``).
    model_family: ModelFamily | None = None
    # Every kind must declare >=1 tag (enforced by `_check_embodiment_tags_present`):
    # actuating kinds name their embodiments; agnostic kinds (detector / vlm /
    # reward / playbook) declare the explicit wildcard ["any"]. Empty is rejected.
    embodiment_tags: list[EmbodimentTag] = Field(default_factory=list)
    embodiment_extra: EmbodimentExtra | None = None
    capabilities_required: dict[str, bool | float | int | str] = Field(default_factory=dict)
    sensors_required: list[SensorRequirement] = Field(default_factory=list)
    actuators_required: list[ActuatorRequirement] = Field(default_factory=list)
    runtime: RSkillRuntime = RSkillRuntime.PYTORCH
    quantization: QuantizationConfig = Field(default_factory=QuantizationConfig)
    # Required when `kind == "vla"`, forbidden otherwise (a wrapped ROS
    # action has no weights to download). Enforced by
    # ``_check_kind_consistency``.
    weights_uri: str | None = Field(default=None, pattern=_WEIGHTS_URI_PATTERN)
    # A LoRA adapter's base checkpoint (policy kinds only); see the docstring.
    base_weights_uri: str | None = Field(default=None, pattern=_WEIGHTS_URI_PATTERN)
    chunk_size: int = Field(gt=0)
    latency_budget: RSkillLatencyBudget
    min_vram_gb: dict[QuantizationDtype, float] | None = None
    fallback_skill_id: str | None = Field(default=None, pattern=_HF_HUB_ID_PATTERN)
    benchmarks: dict[BenchmarkName, float] = Field(default_factory=dict)
    evaluated_tasks: list[str] = Field(default_factory=list)
    sim_env_control_mode: str | None = None
    gravity_compensation: bool = True
    paper_url: str | None = Field(default=None, pattern=_HTTPS_URL_PATTERN)
    dataset_uri: str | None = Field(default=None, pattern=_HF_DATASET_URI_PATTERN)
    source_repo: str | None = Field(default=None, pattern=_HF_DATASET_URI_PATTERN)
    description: str = Field(min_length=1, max_length=500)
    # The literal task string the checkpoint was conditioned on. Used only
    # when an ExecuteRskill goal carries an empty `prompt`.
    default_prompt: str | None = Field(default=None, min_length=1, max_length=500)
    # Per-skill action vocabulary surfaced to the reasoner LLM
    # tool palette so it can pick the right skill for a given goal.
    actions: list[RSkillAction] = Field(min_length=1)
    objects: list[str] = Field(default_factory=list)
    scenes: list[str] = Field(default_factory=list)
    # Optional per-skill safety envelope. NOT ENFORCED, SO A SKILL THAT SETS IT IS
    # REFUSED: the kernel is configured once, at launch, from the robot ceiling and
    # the deploy scene. The manifest still loads, but the reasoner is not offered the
    # skill and the runner refuses to dispatch it (``rSkill.check_dispatchable``)
    # rather than run it at looser limits. ``envelope_loader.compute_intersection``
    # can intersect it (the tighter value wins, a loosening raises ROSConfigError),
    # but no deploy path passes it a skill. To tighten a deployment, use
    # ``DeployScene.safety``.
    envelope: SafetyEnvelope | None = None

    @field_validator("benchmarks")
    @classmethod
    def _validate_benchmark_scores(cls, v: dict[str, float]) -> dict[str, float]:
        """Reject benchmark scores outside ``[0.0, 1.0]``."""
        for key, score in v.items():
            if not 0.0 <= score <= 1.0:
                raise ValueError(
                    f"benchmarks[{key!r}] = {score!r} is out of range; success "
                    "rates must satisfy 0.0 <= score <= 1.0"
                )
        return v

    @field_validator("min_vram_gb")
    @classmethod
    def _validate_vram_positive(
        cls, v: dict[QuantizationDtype, float] | None
    ) -> dict[QuantizationDtype, float] | None:
        """Reject zero / negative VRAM entries."""
        if v is None:
            return v
        for dtype, gb in v.items():
            if gb <= 0:
                raise ValueError(f"min_vram_gb[{dtype.value!r}] = {gb!r} must be > 0")
        return v

    def active_min_vram_gb(
        self, *, pro_installed: bool = False, dtype: QuantizationDtype | None = None
    ) -> float | None:
        """Declared VRAM (GB) for this skill at its **active** quantization dtype.

        Reads ``min_vram_gb[dtype]`` when the caller passes the dtype the load
        resolved to (a policy's loader lets ``$OPENRAL_QUANTIZATION_DTYPE`` and the
        ``VLASpec`` override the manifest — ``openral_sim._quantization.
        resolved_runtime_dtype`` computes it; core cannot read those). Otherwise
        ``min_vram_gb[quantization.runtime_dtype(pro_installed=...)]``:
        ``quantization.dtype``, or ``quantization.pro_default`` when the
        caller reports OpenRAL Pro's quantization module installed. Returns
        ``None`` when ``min_vram_gb`` is unset or has no entry for that dtype
        (the size is simply not declared — the caller decides whether that is an
        error). See ``assert_vla_reward_fits`` for the pair check that consumes this.

        Example:
            >>> m = RSkillManifest.from_yaml(
            ...     "rskills/rskill-internvla_n1-mobile_base-vln/rskill.yaml"
            ... )
            >>> m.active_min_vram_gb(), m.active_min_vram_gb(pro_installed=True)
            (16.6, 7.0)
            >>> m.active_min_vram_gb(pro_installed=True, dtype=QuantizationDtype.BF16)
            16.6
        """
        if self.min_vram_gb is None:
            return None
        if dtype is None:
            dtype = self.quantization.runtime_dtype(pro_installed=pro_installed)
        return self.min_vram_gb.get(dtype)

    def weights_uri_for(self, dtype: QuantizationDtype) -> str | None:
        """The checkpoint a load at ``dtype`` reads (ADR-0139).

        A variant that ships its own pre-quantized pack names it in
        ``quantization.variants[dtype].weights_uri``; every other dtype (the
        default, or a variant quantized from the default weights at load) reads
        ``weights_uri``.

        Example:
            >>> m = RSkillManifest.from_yaml("rskills/qwen35-4b-nf4/rskill.yaml")
            >>> m.weights_uri_for(QuantizationDtype.BF16) == m.weights_uri
            True
            >>> m.weights_uri_for(QuantizationDtype.INT4).startswith("hf://OpenRAL/")
            True
        """
        variant = self.quantization.variants.get(dtype)
        if variant is not None and variant.weights_uri is not None:
            return variant.weights_uri
        return self.weights_uri

    @model_validator(mode="before")
    @classmethod
    def _derive_role(cls, data: object) -> object:
        """Set ``role`` to the slot ``kind`` runs in (``RSKILL_ROLE_BY_KIND``); refuse ``s0``.

        ``role`` is derived, not free: omitted, it is filled from the kind.

        * ``"s0"`` is refused in every schema version: S0 cerebellar control
          ships as ros2_control controllers, and there is no S0 rSkill runtime.
        * A declared role that differs from the kind's slot is refused under
          schema ``"0.2"``. A ``"0.1"`` file predates the rule, so an ``s1`` /
          ``s2`` declared there is migrated to the kind's slot with a
          ``UserWarning`` naming both values. Anything 0.1 already refused stays
          refused: an unknown value, and a playbook not declaring ``s2``.

        A ``kind`` that is not a known kind name, including a non-string such as
        a YAML list, is left for field validation to reject.
        """
        if not isinstance(data, Mapping):
            return data
        kind = data.get("kind")
        if not isinstance(kind, str) or kind not in RSKILL_ROLE_BY_KIND:
            return data
        expected = RSKILL_ROLE_BY_KIND[kind]
        declared = data.get("role")
        name = data.get("name")
        if declared == "s0":
            raise ValueError(
                f"RSkillManifest({name!r}): role='s0' is not loadable as an rSkill; "
                "S0 cerebellar control ships as ros2_control controllers, and there is "
                f"no S0 rSkill runtime. kind={kind!r} requires role={expected!r}."
            )
        if declared is not None and declared != expected:
            migratable = declared in ("s1", "s2") and kind != "playbook"
            if migratable and str(data.get("schema_version", "0.2")) == "0.1":
                warnings.warn(
                    f"RSkillManifest({name!r}): schema_version 0.1 declares role="
                    f"{declared!r} for kind={kind!r}; migrated to {expected!r}, the slot "
                    "the kind runs in (schema 0.2 refuses the mismatch).",
                    UserWarning,
                    stacklevel=2,
                )
            else:
                raise ValueError(
                    f"RSkillManifest({name!r}): kind={kind!r} requires role={expected!r} "
                    f"(got {declared!r}); the role is the slot the kind runs in."
                )
        return {**data, "role": expected}

    @model_validator(mode="after")
    def _check_self_referential_fallback(self) -> RSkillManifest:
        """A skill cannot list itself as its own fallback."""
        if self.fallback_skill_id is not None and self.fallback_skill_id == self.name:
            raise ValueError(
                f"fallback_skill_id ({self.fallback_skill_id!r}) cannot equal the "
                "skill's own name; pick a different rSkill id or leave it null."
            )
        return self

    @model_validator(mode="after")
    def _check_embodiment_tags_present(self) -> RSkillManifest:
        """Every rSkill must declare at least one embodiment tag.

        Empty ``embodiment_tags`` is rejected for **all** kinds: agnosticism is a
        contract to declare, not to derive from an empty list (CLAUDE.md §1.4).
        An rSkill that genuinely runs on every embodiment — perception kinds
        (``detector`` / ``vlm`` / ``reward``) and ``playbook`` decision
        procedures — declares the explicit wildcard ``embodiment_tags: ["any"]``;
        actuating kinds (``vla`` / ``ros_action`` / ``ros_service`` / ``wam``)
        name the specific embodiments they target.
        """
        if not self.embodiment_tags:
            raise ValueError(
                f"RSkillManifest({self.name!r}): embodiment_tags must be non-empty. "
                'Declare the specific embodiment(s) this skill targets, or ["any"] '
                "for an embodiment-agnostic skill (perception / playbook kinds)."
            )
        return self

    @model_validator(mode="after")
    def _check_custom_embodiment_extra(self) -> RSkillManifest:
        """Enforce the ``"custom"`` ↔ ``embodiment_extra`` contract.

        Three rules:

        1. ``"custom"`` in ``embodiment_tags`` → ``embodiment_extra``
           MUST be set.
        2. ``embodiment_extra`` set → ``"custom"`` MUST be in
           ``embodiment_tags`` (otherwise the extra block is dead
           weight; reject loudly).
        3. When ``"custom"`` is in ``embodiment_tags``, every entry in
           ``actuators_required`` MUST have both ``n_dof`` and
           ``vla_action_key`` populated — the loader has no canonical
           robot YAML to auto-fill them from.
        """
        is_custom = "custom" in self.embodiment_tags
        has_extra = self.embodiment_extra is not None
        if is_custom and not has_extra:
            raise ValueError(
                "embodiment_tags contains 'custom' but embodiment_extra is not set; "
                "custom embodiments must declare their sensor + actuator surface "
                ". Either drop 'custom' or populate embodiment_extra."
            )
        if has_extra and not is_custom:
            raise ValueError(
                "embodiment_extra is set but 'custom' is not in embodiment_tags; "
                "the extra block is only meaningful for the custom-embodiment hatch "
                ". Either add 'custom' to embodiment_tags or drop "
                "embodiment_extra."
            )
        if is_custom:
            for i, act in enumerate(self.actuators_required):
                if act.n_dof is None or act.vla_action_key is None:
                    raise ValueError(
                        f"actuators_required[{i}] is missing n_dof or "
                        "vla_action_key. These are auto-filled from the robot "
                        "YAML for canonical embodiments, but 'custom' has no "
                        "canonical YAML — set both fields explicitly on the "
                        "manifest."
                    )
        return self

    @property
    def is_commercial_use_allowed(self) -> bool:
        """Derive commercial-use posture from ``license``.

        ``RSkillLicensePosture.allows_commercial_use`` of the manifest's license:
        permissive and commercial-OK postures → True, every other posture
        (including ``unknown``) → False, conservatively. The loader
        consults this in ``rSkill._check_license``; users wanting to
        deploy a non-commercial skill in a research context set
        ``OPENRAL_ALLOW_NONCOMMERCIAL=1`` per CLAUDE.md §1.9.
        """
        return self.license.allows_commercial_use

    @property
    def is_scaffold_placeholder(self) -> bool:
        """True when this is an unresolved ``rskills/template/`` scaffold.

        Checks the identity fields (``name``, ``weights_uri``,
        ``source_repo``) for the ``RSKILL_TEMPLATE_SENTINELS``. The
        scaffold parses as a valid manifest (so tests can load it) but is not a
        real, loadable skill: the reasoner palette must not offer it as
        dispatchable, and the publish gate rejects it. One predicate so callers
        don't re-derive the sentinel check.
        """
        return any(
            contains_rskill_template_sentinel(field)
            for field in (self.name, self.weights_uri, self.base_weights_uri, self.source_repo)
        )

    @property
    def actuates_manipulator(self) -> bool | None:
        """Whether the skill moves an arm, gripper or hand, from ``actuators_required``.

        ``True`` when any actuator is outside the base family (``TaskSpaceFamily.BASE``:
        ``body_twist`` / ``foot_placement``), ``False`` when every one is a base mode (Nav2,
        a VLN policy), ``None`` when it actuates nothing. The one predicate the runner's
        station mode and object-target grounding, and the reasoner palette, decide on.

        Example:
            >>> nav2 = "rskills/rskill-nav2-navigate-to-pose/rskill.yaml"
            >>> RSkillManifest.from_yaml(nav2).actuates_manipulator
            False
            >>> pi05 = "rskills/pi05-metal-pick-place/rskill.yaml"
            >>> RSkillManifest.from_yaml(pi05).actuates_manipulator
            True
        """
        families = {_FAMILY_FOR_MODE[a.kind] for a in self.actuators_required}
        if not families:
            return None
        return families != {TaskSpaceFamily.BASE}

    @property
    def actuates_base(self) -> bool:
        """Whether the skill drives the mobile base (any ``body_twist`` / ``foot_placement``).

        A whole-body policy that drives and grasps moves the base on purpose, so the runner does
        not end its goal when the kernel retires an allowance for base motion (issue #790).

        Example:
            >>> nav2 = "rskills/rskill-nav2-navigate-to-pose/rskill.yaml"
            >>> RSkillManifest.from_yaml(nav2).actuates_base
            True
            >>> pi05 = "rskills/pi05-metal-pick-place/rskill.yaml"
            >>> RSkillManifest.from_yaml(pi05).actuates_base
            False
        """
        return any(
            _FAMILY_FOR_MODE[a.kind] is TaskSpaceFamily.BASE for a in self.actuators_required
        )

    # ── Preprocessing block ───────────────────────────────────────────────
    # Knobs the trained checkpoint needs to interpret IO. Grouped here so
    # manifest readers see them together. ``processors`` is the explicit
    # per-file URI block (Gap 1 + Gap 3); ``image_preprocessing`` /
    # ``state_contract`` carry the small bits of checkpoint metadata that
    # can't be encoded in the processor JSONs. Precedence at adapter
    # construction: ``spec_extra`` > manifest > schema default. See
    # ``openral_rskill._vla_core.resolve_image_preprocessing``,
    # ``resolve_state_dim``, ``resolve_camera_keys``, and ``apply_chunk_replay``.
    policy_extras: dict[str, object] = Field(default_factory=dict)
    processors: RSkillProcessors | None = None
    image_preprocessing: ImagePreprocessing | None = None
    state_contract: StateContract | None = None
    # Action contract mirrors state_contract for the
    # bridge's LeRobot v3 feature binding. Optional today (backward-compat
    # with checkpoints that pre-date the bridge); the dataset bridge
    # requires either this OR RobotDescription.action_spec.dim, raising
    # ROSConfigError when both are missing.
    action_contract: ActionContract | None = None
    # Replay cadence (actions executed per inference). ``None`` = the adapter's
    # own default. Resolved for every adapter by
    # ``openral_rskill._vla_core.resolve_n_action_steps``; bounded by ``chunk_size``
    # (``_check_n_action_steps_within_chunk``).
    n_action_steps: int | None = Field(default=None, gt=0)
    # Optional initial joint pose the policy expects an episode to
    # start from, in each joint's native unit (radians for revolute,
    # metres for prismatic). The deploy runner
    # (``rskill_runner_node.expand_starting_pose``) accepts two widths:
    # one value per ``RobotDescription.joints`` entry, in robot.yaml
    # order; or one value per joint the ``action_contract.slots`` name
    # (``openral_rskill._policy_io.slot_state_joint_names``: slot range
    # order, i.e. the policy's own order; it needs a declared
    # ``state_contract.dim`` equal to that joint count), which sets those joints by
    # name and holds every other joint (a mobile base, a lift) at its
    # measured position. When the two widths are equal (the slots name
    # every robot joint), the pose is read in robot.yaml order. Sim
    # adapters apply this as the qpos at
    # ``reset()``.
    #
    # When omitted, sim adapters fall back to a kinematic default
    # (e.g. elbows at +π/2). There is no implicit "centre-of-training"
    # discovery — if a specific start pose matters, declare it here.
    starting_pose: list[float] | None = None

    # Wiring for wrapped ROS 2 actions / services. REQUIRED when
    # ``kind in {"ros_action", "ros_service"}``; FORBIDDEN otherwise. The
    # ``_check_kind_consistency`` validator enforces this so that a VLA
    # manifest cannot accidentally carry stale wrapper config.
    ros_integration: RosIntegration | None = None

    # Detector model contract. REQUIRED when ``kind == "detector"``;
    # FORBIDDEN otherwise. Carries the class-label list, input resolution, and
    # score threshold the runtime ObjectsDetector reads at configure time.
    # A detector emits no Action chunks and requires no actuators — it is a
    # pure perception producer.
    detector: DetectorContract | None = None

    # Promptable-segmenter contract. REQUIRED when ``kind == "segmenter"``;
    # FORBIDDEN otherwise. Carries the backend selector and the prompt/mask
    # bounds a geometric segmenter (SAM 2.1) needs. Like a detector it is a pure
    # perception producer — no Action chunks, no actuators — but it answers a
    # point prompt with a mask instead of a vocabulary with labelled boxes.
    segmenter: SegmenterContract | None = None

    # Monocular depth contract. REQUIRED when ``kind == "depth_estimator"``;
    # FORBIDDEN otherwise. Names the network family and what its raw output means,
    # so the depth provider converts it to metres with the camera's own focal.
    depth_estimator: DepthEstimatorContract | None = None

    # Reward / progress-monitor model contract. REQUIRED when
    # ``kind == "reward"``; FORBIDDEN otherwise. Carries the rolling-window +
    # sampling-rate + progress-range config a robotic reward model (Robometer)
    # needs. A reward skill is a pure perception consumer — it emits no Action
    # chunks, requires no actuators, and its progress/success signal is
    # advisory-only (never gates motors).
    reward: RewardContract | None = None

    # The reward/progress-monitor rSkill this VLA pairs with (an rSkill
    # ``name``, e.g. ``"OpenRAL/rskill-robometer_4b-any-general"``). A VLA emits no success
    # signal of its own, so the reasoner needs a reward model resident alongside it
    # to know whether the policy is progressing / has finished. Allowed
    # ONLY for ``kind == "vla"`` (forbidden otherwise — it is a reference FROM a VLA,
    # distinct from the ``reward`` contract a reward-kind manifest carries). ``None``
    # defers to the deployment default reward model — it does NOT mean "run without
    # reward". The deploy refuses to launch a VLA + reward pair that does not fit GPU
    # VRAM together (pre-load check over both manifests' ``min_vram_gb``).
    reward_rskill_name: str | None = None

    # Playbook decision-procedure contract. REQUIRED when
    # ``kind == "playbook"``; FORBIDDEN otherwise. Carries the SOP body pointer,
    # the trigger/done predicate, and the tool-call step bound. A playbook is a
    # symbolic, authored decision procedure the S2 Reasoner reads — it carries no
    # weights and never actuates (its proposed motions still cross the kernel).
    playbook: PlaybookContract | None = None

    # Optional JSON-Schema (OpenAPI / JSON-Schema 7 shape)
    # describing the per-skill ``goal_params_json`` payload the LLM may
    # attach to an ``ExecuteRskillTool`` dispatch. The reasoner's
    # ``build_tool_palette`` surfaces this verbatim as the per-skill
    # tool ``parameters`` block in the LLM's tool definition, so the
    # provider's structured-output / tool-use path generates well-formed
    # JSON the wrapped-ROS adapter can merge onto its ``default_goal_json``.
    # ``None`` (default) means "no structured params for this skill" —
    # backward-compat for every existing VLA / wrapped-ROS manifest. The
    # field is intentionally a free ``dict[str, Any]`` (not a typed
    # JSONSchema Pydantic model) because the schema must support the full
    # JSON-Schema vocabulary the LLM provider expects.
    goal_params_schema: dict[str, Any] | None = None

    @model_validator(mode="after")
    def _check_processors_required_for_modern_families(self) -> RSkillManifest:
        """Modern lerobot families MUST declare a ``processors`` block.

        Closes Gap 1 + Gap 3: SmolVLA / pi05 / xVLA adapters consume the
        modern ``PolicyProcessorPipeline`` and must be able to download
        exactly the preprocessor + postprocessor artefacts from per-file
        URIs. Other families may omit the block: ACT's and Diffusion's legacy
        checkpoints carry norm stats inside ``model.safetensors`` (both adapters
        use ``manifest.processors`` when declared and refuse a normalised
        checkpoint with neither), RLDX's sidecar and MolmoAct2's model read their own
        stats files.
        """
        # model_family is an open ``ModelFamily`` id or None for wrapped-ROS
        # kinds; the `in` check is safe against None and unknown families.
        if self.model_family in _MODERN_PROCESSOR_FAMILIES and self.processors is None:
            raise ValueError(
                f"RSkillManifest({self.name!r}): model_family={self.model_family!r} "
                "requires a `processors` block (preprocessor_uri + postprocessor_uri): "
                "its adapter loads a lerobot PolicyProcessorPipeline."
            )
        return self

    @model_validator(mode="after")
    def _check_n_action_steps_within_chunk(self) -> RSkillManifest:
        """``n_action_steps`` cannot replay more actions than one chunk holds."""
        if self.n_action_steps is not None and self.n_action_steps > self.chunk_size:
            raise ValueError(
                f"RSkillManifest({self.name!r}): n_action_steps={self.n_action_steps} "
                f"exceeds chunk_size={self.chunk_size}"
            )
        return self

    @model_validator(mode="after")
    def _check_joint_units_declared(self) -> RSkillManifest:
        """A joint-position rSkill MUST declare its ``action_contract.joint_units``.

        The skill_runner converts deg↔rad at the policy boundary. When the
        manifest omits the units it falls back to a stats-magnitude heuristic
        that silently mis-detected a degrees-trained SmolVLA SO-101 checkpoint as
        radians — feeding the policy ~57x too-small state and emitting ~57x
        too-large HAL commands, which drove a real arm into its joint limits
        (issue #135). openral's ``JointState`` / ``Action`` contract is radians,
        so getting this wrong is a hardware-safety hazard, not a nicety. Making
        it a required field means a new joint-position rSkill cannot merge without
        a verified declaration. EE-space representations (``delta_ee_*``,
        ``cartesian_pose``) are unaffected — their action is not joint angles.
        """
        ac = self.action_contract
        if (
            ac is not None
            and ac.representation is ActionRepresentation.JOINT_POSITIONS
            and ac.joint_units is None
        ):
            raise ValueError(
                f"RSkillManifest({self.name!r}): action_contract.representation is "
                "'joint_positions' but action_contract.joint_units is not declared. "
                "Add `joint_units: degrees|radians`, verified against the checkpoint's "
                "normalizer stats (a manipulator joint peaking above ~5 (~90°+) is "
                "degrees; all channels under π is radians). See issue #135 — a wrong "
                "guess sends ~57x commands and the arm slams its limits."
            )
        return self

    @model_validator(mode="after")
    def _check_kind_consistency(self) -> RSkillManifest:  # noqa: PLR0911, PLR0912, PLR0915  # reason: each branch is a separate kind (one early return each) — splitting would obscure the per-kind contract table
        """Enforce the per-``kind`` field shape for VLA vs ROS-wrapper vs detector.

        Rules:

        * ``kind == "vla"`` → ``model_family`` REQUIRED,
          ``weights_uri`` REQUIRED, ``ros_integration`` FORBIDDEN,
          ``detector`` FORBIDDEN.
          ``actuators_required`` REQUIRED (≥1 entry).
          The existing VLA adapter dispatch path consumes both required
          fields; without them the loader cannot build a runtime skill.
        * ``kind in {"ros_action", "ros_service"}`` →
          ``ros_integration`` REQUIRED; ``model_family``,
          ``weights_uri``, ``processors``, ``state_contract``,
          ``action_contract``, ``n_action_steps``,
          ``image_preprocessing``, ``starting_pose``,
          ``detector`` all FORBIDDEN
          (none of them have meaning for a wrapped server). ``chunk_size``
          is pinned to ``1`` so that each waypoint of a planner trajectory
          is its own ``Action`` chunk — the safety supervisor only checks
          row 0 of every chunk today (``supervisor_node.py``), and we MUST
          NOT let rows 1..N actuate unchecked.
          ``actuators_required`` REQUIRED (≥1 entry).
        * ``kind == "detector"`` → ``detector`` REQUIRED;
          ``weights_uri`` REQUIRED (the exported ONNX / TensorRT engine);
          ``model_family``, ``ros_integration``,
          ``action_contract``, ``state_contract``,
          ``processors``, ``n_action_steps``, ``starting_pose``
          all FORBIDDEN (a detector has no VLA policy family, no ROS wrapper,
          and no VLA inference lifecycle);
          ``actuators_required`` MUST be empty (a detector actuates
          nothing).
        * ``kind == "segmenter"`` → ``segmenter`` REQUIRED;
          ``weights_uri`` REQUIRED; the same VLA-only fields the
          ``detector`` branch forbids are forbidden here, plus
          ``detector`` itself (the two contracts are alternatives, never
          both); ``actuators_required`` MUST be empty.
        * ``kind == "depth_estimator"`` → ``depth_estimator`` REQUIRED;
          ``weights_uri`` REQUIRED; the fields ``segmenter`` forbids are
          forbidden, plus ``segmenter`` itself; ``actuators_required`` MUST be
          empty. ``depth_estimator`` is forbidden for every other kind.
        * ``kind == "wam"`` → the same rules as ``"vla"``.
        * ``base_weights_uri`` → policy kinds only, and never equal to
          ``weights_uri``.
        """
        # A ``playbook`` block belongs only to kind='playbook'. One guard here
        # forbids it for every other kind, so the per-kind branches
        # below stay focused on their own required/forbidden fields.
        if self.kind != "playbook" and self.playbook is not None:
            raise ValueError(
                f"RSkillManifest({self.name!r}): kind={self.kind!r} forbids a "
                "`playbook` block (it is for kind='playbook' decision procedures only)."
            )

        # `reward_rskill_name` pairs a VLA with its progress-monitor
        # reward rSkill; it is a reference FROM a VLA and meaningless on any other
        # kind. One guard forbids it everywhere except kind='vla'.
        if self.kind not in POLICY_KINDS and self.reward_rskill_name is not None:
            raise ValueError(
                f"RSkillManifest({self.name!r}): kind={self.kind!r} forbids "
                "`reward_rskill_name` (it pairs a VLA with its reward model; "
                "kind='vla' only)."
            )

        # A ``depth_estimator`` block belongs only to kind='depth_estimator'.
        if self.kind != "depth_estimator" and self.depth_estimator is not None:
            raise ValueError(
                f"RSkillManifest({self.name!r}): kind={self.kind!r} forbids "
                "`depth_estimator` (it is for kind='depth_estimator' depth producers only)."
            )

        if self.kind not in POLICY_KINDS and self.base_weights_uri is not None:
            raise ValueError(
                f"RSkillManifest({self.name!r}): kind={self.kind!r} forbids "
                "`base_weights_uri` (an adapter's base checkpoint; kind='vla'/'wam' only)."
            )

        if self.kind in POLICY_KINDS:
            if self.base_weights_uri is not None and self.base_weights_uri == self.weights_uri:
                raise ValueError(
                    f"RSkillManifest({self.name!r}): `base_weights_uri` equals `weights_uri`; "
                    "the base checkpoint must be a different repo from the adapter."
                )
            if self.model_family is None:
                raise ValueError(
                    f"RSkillManifest({self.name!r}): kind={self.kind!r} requires "
                    "`model_family` to be set."
                )
            if self.weights_uri is None:
                raise ValueError(
                    f"RSkillManifest({self.name!r}): kind={self.kind!r} requires "
                    "`weights_uri` to be set."
                )
            if self.ros_integration is not None:
                raise ValueError(
                    f"RSkillManifest({self.name!r}): kind={self.kind!r} forbids "
                    "`ros_integration` (it is for wrapped ROS 2 servers only)."
                )
            if self.detector is not None:
                raise ValueError(
                    f"RSkillManifest({self.name!r}): kind={self.kind!r} forbids "
                    "`detector` (it is for kind='detector' perception producers only)."
                )
            if self.segmenter is not None:
                raise ValueError(
                    f"RSkillManifest({self.name!r}): kind={self.kind!r} forbids "
                    "`segmenter` (it is for kind='segmenter' mask producers only)."
                )
            if self.reward is not None:
                raise ValueError(
                    f"RSkillManifest({self.name!r}): kind={self.kind!r} forbids "
                    "`reward` (it is for kind='reward' progress monitors only)."
                )
            if not self.actuators_required:
                raise ValueError(
                    f"RSkillManifest({self.name!r}): kind={self.kind!r} requires at least one "
                    "`actuators_required` entry."
                )
            return self

        if self.kind in ROS_WRAPPER_KINDS:
            if self.ros_integration is None:
                raise ValueError(
                    f"RSkillManifest({self.name!r}): kind={self.kind!r} requires "
                    "a `ros_integration` block."
                )
            forbidden = {
                "model_family": self.model_family,
                "weights_uri": self.weights_uri,
                "processors": self.processors,
                "state_contract": self.state_contract,
                "action_contract": self.action_contract,
                "n_action_steps": self.n_action_steps,
                "image_preprocessing": self.image_preprocessing,
                "starting_pose": self.starting_pose,
                "detector": self.detector,
                "segmenter": self.segmenter,
                "reward": self.reward,
            }
            set_fields = sorted(name for name, value in forbidden.items() if value is not None)
            if set_fields:
                raise ValueError(
                    f"RSkillManifest({self.name!r}): kind={self.kind!r} forbids "
                    f"these VLA-only fields: {set_fields!r}. Drop them from the "
                    "manifest (wrapped ROS skills have no weights or policy "
                    "preprocessing)."
                )
            if self.chunk_size != 1:
                raise ValueError(
                    f"RSkillManifest({self.name!r}): kind={self.kind!r} requires "
                    f"chunk_size=1, got {self.chunk_size}. Wrapped trajectories "
                    "must be emitted one waypoint per chunk so the safety "
                    "supervisor's per-row check sees every commanded position."
                )
            if not self.actuators_required:
                raise ValueError(
                    f"RSkillManifest({self.name!r}): kind={self.kind!r} requires at least one "
                    "`actuators_required` entry."
                )
            return self

        if self.kind == "detector":
            if self.detector is None:
                raise ValueError(
                    f"RSkillManifest({self.name!r}): kind='detector' requires a "
                    "`detector` block (labels, input_size, score_threshold)."
                )
            if self.weights_uri is None:
                raise ValueError(
                    f"RSkillManifest({self.name!r}): kind='detector' requires "
                    "`weights_uri` (the exported ONNX / TensorRT engine path)."
                )
            forbidden_detector = {
                "model_family": self.model_family,
                "segmenter": self.segmenter,
                "ros_integration": self.ros_integration,
                "action_contract": self.action_contract,
                "state_contract": self.state_contract,
                "processors": self.processors,
                "n_action_steps": self.n_action_steps,
                "starting_pose": self.starting_pose,
                "reward": self.reward,
            }
            set_detector_forbidden = sorted(
                name for name, value in forbidden_detector.items() if value is not None
            )
            if set_detector_forbidden:
                raise ValueError(
                    f"RSkillManifest({self.name!r}): kind='detector' forbids "
                    f"these fields: {set_detector_forbidden!r}. A detector is a "
                    "pure perception producer — it has no VLA policy family, no "
                    "ROS wrapper, no VLA inference lifecycle (processors / "
                    "n_action_steps / starting_pose), and emits no actions or "
                    "proprioception."
                )
            if self.actuators_required:
                raise ValueError(
                    f"RSkillManifest({self.name!r}): kind='detector' requires "
                    f"`actuators_required` to be empty (got {len(self.actuators_required)} "
                    "entries). A detector actuates nothing."
                )
            return self

        if self.kind == "segmenter":
            if self.segmenter is None:
                raise ValueError(
                    f"RSkillManifest({self.name!r}): kind='segmenter' requires a "
                    "`segmenter` block (engine, max_prompt_points, multimask)."
                )
            if self.weights_uri is None:
                raise ValueError(
                    f"RSkillManifest({self.name!r}): kind='segmenter' requires "
                    "`weights_uri` (the Hugging Face segmentation-model repository)."
                )
            forbidden_segmenter = {
                "detector": self.detector,
                "reward": self.reward,
                "model_family": self.model_family,
                "ros_integration": self.ros_integration,
                "action_contract": self.action_contract,
                "state_contract": self.state_contract,
                "processors": self.processors,
                "n_action_steps": self.n_action_steps,
                "image_preprocessing": self.image_preprocessing,
                "starting_pose": self.starting_pose,
            }
            set_segmenter_forbidden = sorted(
                name for name, value in forbidden_segmenter.items() if value is not None
            )
            if set_segmenter_forbidden:
                raise ValueError(
                    f"RSkillManifest({self.name!r}): kind='segmenter' forbids "
                    f"these fields: {set_segmenter_forbidden!r}. A segmenter is a "
                    "pure perception producer — it answers a geometric point "
                    "prompt with a mask, so it has no label vocabulary, no VLA "
                    "policy family, no ROS wrapper, and no VLA inference "
                    "lifecycle."
                )
            if self.actuators_required:
                raise ValueError(
                    f"RSkillManifest({self.name!r}): kind='segmenter' requires "
                    f"`actuators_required` to be empty (got "
                    f"{len(self.actuators_required)} entries). A segmenter actuates nothing."
                )
            return self

        if self.kind == "depth_estimator":
            if self.depth_estimator is None:
                raise ValueError(
                    f"RSkillManifest({self.name!r}): kind='depth_estimator' requires a "
                    "`depth_estimator` block (family, output)."
                )
            if self.weights_uri is None:
                raise ValueError(
                    f"RSkillManifest({self.name!r}): kind='depth_estimator' requires "
                    "`weights_uri` (the Hugging Face depth-model repository)."
                )
            forbidden_depth = {
                "detector": self.detector,
                "segmenter": self.segmenter,
                "reward": self.reward,
                "model_family": self.model_family,
                "ros_integration": self.ros_integration,
                "action_contract": self.action_contract,
                "state_contract": self.state_contract,
                "processors": self.processors,
                "n_action_steps": self.n_action_steps,
                "image_preprocessing": self.image_preprocessing,
                "starting_pose": self.starting_pose,
            }
            set_depth_forbidden = sorted(
                name for name, value in forbidden_depth.items() if value is not None
            )
            if set_depth_forbidden:
                raise ValueError(
                    f"RSkillManifest({self.name!r}): kind='depth_estimator' forbids "
                    f"these fields: {set_depth_forbidden!r}. A depth estimator is a "
                    "pure perception producer — one RGB frame in, one depth raster "
                    "out — with no VLA policy family, no ROS wrapper and no VLA "
                    "inference lifecycle."
                )
            if self.actuators_required:
                raise ValueError(
                    f"RSkillManifest({self.name!r}): kind='depth_estimator' requires "
                    f"`actuators_required` to be empty (got "
                    f"{len(self.actuators_required)} entries). A depth estimator actuates "
                    "nothing."
                )
            return self

        if self.kind == "vlm":
            if self.weights_uri is None:
                raise ValueError(
                    f"RSkillManifest({self.name!r}): kind='vlm' requires "
                    "`weights_uri` (the Hugging Face model repository)."
                )
            forbidden_vlm = {
                # A scene VLM is not a policy: an open ``ModelFamily`` id no
                # longer rejects e.g. ``qwen35`` at the field, so forbid it here.
                "model_family": self.model_family,
                "detector": self.detector,
                "segmenter": self.segmenter,
                "reward": self.reward,
                "ros_integration": self.ros_integration,
                "action_contract": self.action_contract,
                "state_contract": self.state_contract,
                "processors": self.processors,
                "n_action_steps": self.n_action_steps,
                "image_preprocessing": self.image_preprocessing,
                "starting_pose": self.starting_pose,
            }
            set_vlm_forbidden = sorted(
                name for name, value in forbidden_vlm.items() if value is not None
            )
            if set_vlm_forbidden:
                raise ValueError(
                    f"RSkillManifest({self.name!r}): kind='vlm' forbids "
                    f"these fields: {set_vlm_forbidden!r}. A scene VLM is a "
                    "pure perception component — it has no action contract, no "
                    "detector block, no ROS wrapper, and no VLA policy "
                    "preprocessing."
                )
            if self.actuators_required:
                raise ValueError(
                    f"RSkillManifest({self.name!r}): kind='vlm' requires "
                    f"`actuators_required` to be empty (got {len(self.actuators_required)} "
                    "entries). A scene VLM actuates nothing."
                )
            return self

        if self.kind == "reward":
            if self.reward is None:
                raise ValueError(
                    f"RSkillManifest({self.name!r}): kind='reward' requires a "
                    "`reward` block (frame_window_s, target_fps, progress_range)."
                )
            if self.weights_uri is None:
                raise ValueError(
                    f"RSkillManifest({self.name!r}): kind='reward' requires "
                    "`weights_uri` (the Hugging Face reward-model repository)."
                )
            forbidden_reward = {
                "detector": self.detector,
                "segmenter": self.segmenter,
                "model_family": self.model_family,
                "ros_integration": self.ros_integration,
                "action_contract": self.action_contract,
                "state_contract": self.state_contract,
                "processors": self.processors,
                "n_action_steps": self.n_action_steps,
                "image_preprocessing": self.image_preprocessing,
                "starting_pose": self.starting_pose,
            }
            set_reward_forbidden = sorted(
                name for name, value in forbidden_reward.items() if value is not None
            )
            if set_reward_forbidden:
                raise ValueError(
                    f"RSkillManifest({self.name!r}): kind='reward' forbids "
                    f"these fields: {set_reward_forbidden!r}. A reward monitor is a "
                    "pure perception consumer — it has no action contract, no "
                    "detector block, no ROS wrapper, and no VLA policy "
                    "preprocessing."
                )
            if self.actuators_required:
                raise ValueError(
                    f"RSkillManifest({self.name!r}): kind='reward' requires "
                    f"`actuators_required` to be empty (got {len(self.actuators_required)} "
                    "entries). A reward monitor actuates nothing."
                )
            return self

        if self.kind == "playbook":
            if self.playbook is None:
                raise ValueError(
                    f"RSkillManifest({self.name!r}): kind='playbook' requires a "
                    "`playbook` block (trigger, body_uri, done_predicate, max_steps)."
                )
            if RSkillAction.PLAN not in self.actions:
                raise ValueError(
                    f"RSkillManifest({self.name!r}): kind='playbook' requires the "
                    f"'plan' action verb in `actions` (got "
                    f"{[a.value for a in self.actions]!r})."
                )
            if self.chunk_size != 1:
                raise ValueError(
                    f"RSkillManifest({self.name!r}): kind='playbook' requires "
                    f"chunk_size=1, got {self.chunk_size}. A playbook emits no "
                    "Action rows."
                )
            forbidden_playbook = {
                "model_family": self.model_family,
                "weights_uri": self.weights_uri,
                "min_vram_gb": self.min_vram_gb,
                "detector": self.detector,
                "segmenter": self.segmenter,
                "reward": self.reward,
                "ros_integration": self.ros_integration,
                "processors": self.processors,
                "image_preprocessing": self.image_preprocessing,
                "action_contract": self.action_contract,
                "state_contract": self.state_contract,
                "n_action_steps": self.n_action_steps,
                "starting_pose": self.starting_pose,
                "envelope": self.envelope,
            }
            set_playbook_forbidden = sorted(
                name for name, value in forbidden_playbook.items() if value is not None
            )
            if set_playbook_forbidden:
                raise ValueError(
                    f"RSkillManifest({self.name!r}): kind='playbook' forbids "
                    f"these fields: {set_playbook_forbidden!r}. A playbook is a "
                    "symbolic decision procedure — it has no weights, no actuators, "
                    "no ROS wrapper, no detector/reward block, and no VLA inference "
                    "lifecycle."
                )
            if self.actuators_required:
                raise ValueError(
                    f"RSkillManifest({self.name!r}): kind='playbook' requires "
                    f"`actuators_required` to be empty (got "
                    f"{len(self.actuators_required)} entries). A playbook actuates "
                    "nothing."
                )
            return self

        # kind == "wam": no extra schema constraint here; loader rejects at
        # resolve time.
        return self

    @property
    def reads_world_state_policy_state(self) -> bool:
        """Whether the skill runner feeds this policy ``WorldState.policy_state``.

        Set by ``policy_extras.use_world_state_policy_state`` (truthiness, as the
        runner reads it). Such a policy never receives the robot's joint vector, so
        the reasoner's palette gates it on a live ``/openral/policy_state`` publisher
        instead of on the joint count. The one reader of the key: the runner's
        ``obs["state"]`` selection and the palette's state-contract gate both call it.
        """
        return bool(self.policy_extras.get("use_world_state_policy_state"))

    @classmethod
    def from_yaml(cls, path: str) -> RSkillManifest:
        """Load and validate an ``rskill.yaml`` from disk.

        Args:
            path: Filesystem path to the manifest YAML.

        Returns:
            A validated ``RSkillManifest``.

        Raises:
            FileNotFoundError: If ``path`` does not exist.
            pydantic.ValidationError: If the YAML fails schema validation.
        """
        return _load_yaml_model(cls, path)


# ── rSkill HF-repo naming convention ────────────────────────────────────────
# Enforced published-repo shape (CLAUDE.md §3 rSkill packaging), ratified by the
# org naming audit:
#
#   <owner>/rskill-<model>-<robot>-<task>-<quant>       (weight-bearing kinds)
#   <owner>/rskill-<model>-<robot>-<task>               (ros_action / ros_service)
#   <owner>/rskill-playbook-<name>                      (kind == "playbook")
#
# Grammar rules:
# - Hyphens are ONLY the segment separators; every token uses underscores
#   internally. So a name parses by a plain ``split("-")`` into exactly 5 parts
#   (``rskill`` + 4 segments) — no anchored vocab matching needed.
# - Each segment matches ``^[a-z0-9][a-z0-9_]*$``.
# - ``<model>`` ∈ ``CANONICAL_MODEL_TOKENS`` (a versioned checkpoint token,
#   NOT the bare ``ModelFamily``, so future gr00t_n2 / rldx2 don't collide).
# - ``<robot>`` is validated by shape here (robot ids are an open registry);
#   CI checks in-tree names against ``robots/*/robot.yaml`` tags plus
#   ``CANONICAL_ROBOT_NAME_TOKENS`` (``"any"``, and ``"multi"`` for skills that
#   declare >1 concrete robot).
# - ``<task>`` is AUTHOR-CHOSEN — validated by shape only, never by equality
#   against ``evaluated_tasks`` (that collapses e.g. so101 "pen" vs
#   "pick_place_pen", or omdet "indoor" vs "locator"). ``expected_repo_name``
#   only *suggests* a default task slug.
# - ``<quant>`` ∈ ``CANONICAL_QUANT_TOKENS``. ``int4`` weights ship as
#   bitsandbytes NF4, so the schema dtype ``int4`` maps to the token ``nf4``.
#   Weightless wrappers (``ros_action`` / ``ros_service``) OMIT ``<quant>``.
# - When ``model_family`` is set (VLA skills), the ``<model>`` token must instead be
#   family-consistent — in ``_MODEL_FAMILY_ALLOWED_TOKENS`` for that family, or
#   the family id itself for a family with no entry there — so a smolvla
#   checkpoint can't be mislabelled ``pi05`` and a new family needs no edit here.

_DEFAULT_RSKILL_OWNER = "OpenRAL"
"""Owner used when a manifest ``name`` carries no ``<owner>/`` prefix."""

_RSKILL_NAME_SEGMENT_RE = re.compile(r"^[a-z0-9][a-z0-9_]*$")
"""Every name segment (model / robot / task / quant / playbook name) shape."""

# Split-on-hyphen part counts (the leading ``rskill`` counts as one):
#   5 → ``rskill-<model>-<robot>-<task>-<quant>``  (weight-bearing kinds)
#   4 → ``rskill-<model>-<robot>-<task>``          (ROS wrappers, no quant)
#   3 → ``rskill-playbook-<name>``                 (playbooks)
_RSKILL_NAME_PARTS = 5
_RSKILL_ROS_NAME_PARTS = 4
_RSKILL_PLAYBOOK_NAME_PARTS = 3

CANONICAL_QUANT_TOKENS: frozenset[str] = frozenset({"fp32", "fp16", "bf16", "int8", "nf4"})
"""Canonical ``<quant>`` name tokens for weight-bearing kinds. ``int4`` → ``nf4``
(bitsandbytes NF4). The ROS wrappers (``_WEIGHTLESS_KINDS``) carry no
weights and OMIT the ``<quant>`` segment entirely (a 4-part name)."""

_WEIGHTLESS_KINDS: frozenset[str] = frozenset({"ros_action", "ros_service"})
"""Kinds that wrap an existing ROS interface — no weights, so their name has no
``<quant>`` segment: ``rskill-<model>-<robot>-<task>``."""

_NAME_TAIL_QUANT_LIKE: frozenset[str] = CANONICAL_QUANT_TOKENS | {"none"}
"""Trailing tokens the author-slug fallback drops from a name tail — the quant
tokens plus the legacy ``none`` some pre-convention names carried."""

CANONICAL_MODEL_TOKENS: frozenset[str] = frozenset(
    {
        # VLA / policy checkpoint tokens. Where a ModelFamily exists the token
        # matches it verbatim; versioned families use a versioned token.
        "smolvla",  # family smolvla
        "pi05",  # family pi05
        "xvla",  # family xvla
        "xr1",  # family xr1 (Xiaomi Robotics-1 / MiBoT)
        "act",  # family act
        "diffusion",  # family diffusion
        "molmoact2",  # family molmoact2
        "openvla",  # family openvla (bare)
        "openvla_oft",  # family openvla, OFT checkpoint
        "gr00t_n17",  # family gr00t, N1.7 checkpoint
        "rldx1_ft",  # family rldx, RLDX-1 finetune
        "3d_diffuser_actor",  # family diffuser_actor
        "lingbot_vla",  # family lingbot_vla
        "lingbot_vla2",  # family lingbot_vla2
        "lingbot_vla_v2",  # family lingbot_vla_v2 (lerobot in-process port)
        "cosmos3",  # family cosmos3 (NVIDIA Cosmos 3 action policy, lerobot in-process)
        "nat_vla",  # family nat_vla (NaT VLA, LFM2-VL + NAT action tokens)
        "lingbot_va_a1",  # family lingbot_va_a1
        "internvla_n1",  # family internvla_n1 (InternVLA-N1 / DualVLN)
        # Non-VLA tool-model tokens (detector / segmenter / depth_estimator / vlm / reward).
        "sam2_1",  # SAM 2.1 Hiera promptable segmenter
        "sam3",  # Meta SAM 3 text-prompted (concept) detector
        "da3metric_large",  # Depth Anything 3 metric (large) depth estimator
        "da3_small",  # Depth Anything 3 small depth estimator (relative + own K)
        "depth_pro2_s",  # Apple Depth Pro 2 S metric depth estimator
        "omdet_turbo",
        "rtdetr_coco_r18",
        "rtdetr_v2_r50vd",
        "robometer_4b",
        "topreward_qwen3vl_4b",
        "locateanything_3b",
        "open_vision_banana_4b",  # Open Vision Banana 4B referring-segmentation locator
        "qwen35_4b",
        # ROS wrapped-action tool tokens (ros_action / ros_service).
        "moveit",
        "nav2",
    }
)
"""Canonical ``<model>`` name tokens — the versioned checkpoint vocabulary the
repo-naming convention allows. Distinct from ``ModelFamily`` (a runner
dispatch key): several tokens can share one family (openvla / openvla_oft) and
non-VLA tool models (omdet_turbo, robometer_4b, moveit, …) have no family at
all. Adding a checkpoint token here lets a new rSkill publish under it."""

_MODEL_FAMILY_TO_TOKEN: dict[str, str] = {
    "smolvla": "smolvla",
    "pi05": "pi05",
    "xvla": "xvla",
    "xr1": "xr1",
    "act": "act",
    "diffusion": "diffusion",
    "molmoact2": "molmoact2",
    "rldx": "rldx1_ft",
    "gr00t": "gr00t_n17",
    "gr00t_b1k": "gr00t_n17",
    "diffuser_actor": "3d_diffuser_actor",
    "openvla": "openvla_oft",
    "lingbot_vla": "lingbot_vla",
    "lingbot_vla2": "lingbot_vla2",
    "lingbot_va_a1": "lingbot_va_a1",
    "internvla_n1": "internvla_n1",
}
"""VLA ``ModelFamily`` → its canonical ``<model>`` *suggestion* token
(the single token ``expected_repo_name`` proposes). A family absent from this
map suggests its own id."""

_MODEL_FAMILY_ALLOWED_TOKENS: dict[str, frozenset[str]] = {
    "smolvla": frozenset({"smolvla"}),
    "pi05": frozenset({"pi05"}),
    "xvla": frozenset({"xvla"}),
    "xr1": frozenset({"xr1"}),
    "act": frozenset({"act"}),
    "diffusion": frozenset({"diffusion"}),
    "molmoact2": frozenset({"molmoact2"}),
    "rldx": frozenset({"rldx1_ft"}),
    "gr00t": frozenset({"gr00t_n17"}),
    # The BEHAVIOR-1K organizer checkpoint: same N1.7 model, its own sidecar runtime.
    "gr00t_b1k": frozenset({"gr00t_n17"}),
    "diffuser_actor": frozenset({"3d_diffuser_actor"}),
    # A manifest family ``openvla`` may carry the base or the OFT checkpoint.
    "openvla": frozenset({"openvla", "openvla_oft"}),
    "lingbot_vla": frozenset({"lingbot_vla"}),
    "lingbot_vla2": frozenset({"lingbot_vla2"}),
    "lingbot_va_a1": frozenset({"lingbot_va_a1"}),
    "internvla_n1": frozenset({"internvla_n1"}),
}
"""The documented **family → allowed ``<model>`` tokens** map: when a manifest
declares ``model_family``, the name's ``<model>`` segment must be one of these
(a per-family allowlist rather than a bare ``startswith`` stem, so
``lingbot_vla`` and ``lingbot_vla2`` — where one string prefixes the other —
stay distinct). A family absent from this map allows exactly its own id
(``_allowed_model_tokens``), so only the special cases need an entry."""


def _allowed_model_tokens(model_family: str) -> frozenset[str]:
    """``<model>`` tokens a ``model_family`` may use; default ``{model_family}``."""
    return _MODEL_FAMILY_ALLOWED_TOKENS.get(model_family, frozenset({model_family}))


_EMBODIMENT_TO_ROBOT_TOKEN: dict[str, str] = {
    "so100_follower": "so100",
    "so101_follower": "so101",
}
"""EmbodimentTag values whose ``<robot>`` name token is shortened: the
``_follower`` suffix carries no information in a repo name (there is no other
so100/so101 embodiment), so names use the bare robot id."""

CANONICAL_ROBOT_NAME_TOKENS: frozenset[str] = frozenset({"any", "multi"})
"""Reserved robot-agnostic ``<robot>`` name tokens: the ``"any"`` wildcard and
the ``"multi"`` aggregate (a skill declaring >1 concrete robot). Concrete robot
tokens are an open registry (``robots/*/robot.yaml``): ``repo_name_is_canonical``
checks them by shape only, and CI checks in-tree names against the robot tags
(with the ``so10x_follower`` tags shortened to ``so100``/``so101`` via
``_EMBODIMENT_TO_ROBOT_TOKEN``) plus these reserved tokens."""


def _robot_token_for_manifest(manifest: RSkillManifest) -> str:
    """Suggest the ``<robot>`` token: ``multi`` for >1 concrete tag, else the first.

    Concrete = any tag other than the ``"any"`` wildcard. A skill declaring
    several concrete robots (the ``moveit-*`` case) collapses to ``"multi"``.
    An empty / wildcard-only tag list yields ``"any"``.
    """
    concrete = [t for t in manifest.embodiment_tags if t != "any"]
    if len(concrete) > 1:
        return "multi"
    if len(concrete) == 1:
        return _EMBODIMENT_TO_ROBOT_TOKEN.get(concrete[0], concrete[0])
    return "any"


def _model_token_for_manifest(manifest: RSkillManifest) -> str:
    """Suggest the ``<model>`` token.

    VLA skills map their ``model_family`` through
    ``_MODEL_FAMILY_TO_TOKEN`` (defaulting to the family id itself). Non-VLA
    skills (no ``model_family``) match
    the current repo tail against ``CANONICAL_MODEL_TOKENS`` by longest
    prefix (e.g. ``omdet-turbo-locator`` → ``omdet_turbo``).

    Raises:
        ValueError: If no canonical token can be determined.
    """
    if manifest.model_family is not None:
        return _MODEL_FAMILY_TO_TOKEN.get(manifest.model_family, manifest.model_family)
    tail = _repo_tail_slug(manifest.name)
    candidates = [t for t in CANONICAL_MODEL_TOKENS if tail == t or tail.startswith(f"{t}_")]
    if not candidates:
        raise ValueError(
            f"RSkillManifest({manifest.name!r}): cannot determine a canonical "
            f"<model> token for a {manifest.kind!r} skill — no CANONICAL_MODEL_TOKENS "
            f"entry is a prefix of {tail!r}. Add one or rename the skill."
        )
    return max(candidates, key=len)


def _repo_tail_slug(name: str) -> str:
    """Return the ``rskill-``-stripped repo tail as an underscore slug.

    ``"OpenRAL/rskill-omdet_turbo-any-locator"`` → ``"omdet_turbo_any_locator_fp16"``.
    """
    repo = name.split("/", 1)[1] if "/" in name else name
    tail = repo.removeprefix("rskill-")
    return tail.lower().replace("-", "_")


def _task_slug_for_manifest(manifest: RSkillManifest, model_token: str, robot_token: str) -> str:
    """Suggest the AUTHOR-OWNED ``<task>`` slug (a default only — never enforced).

    Priority:

    1. ``evaluated_tasks`` — first entry's ``scene_family``.
    2. ``benchmarks`` — lexicographically first suite key.
    3. The current repo tail with the ``<model>`` / ``<robot>`` prefixes and a
       trailing quant-like token removed — recovers an author's discriminator
       that lives only in the name (``omdet-turbo-locator`` → ``locator``; the
       two so101 pen skills → ``pen`` vs ``pick_place_pen``), which the benchmark
       fields cannot distinguish. Idempotent on an already-canonical name and
       drops a stale/legacy trailing quant token (``fp32`` / ``none``).
    4. ``scenes`` — first scene keyword.
    5. ``"main"`` — shape-valid placeholder when nothing else is available.
    """
    if manifest.evaluated_tasks:
        return scene_family(manifest.evaluated_tasks[0]).lower().replace("-", "_")
    if manifest.benchmarks:
        return sorted(manifest.benchmarks)[0].lower().replace("-", "_")
    tail = _repo_tail_slug(manifest.name)
    for prefix in (model_token, robot_token):
        if tail == prefix:
            tail = ""
        elif tail.startswith(f"{prefix}_"):
            tail = tail[len(prefix) + 1 :]
    segments = tail.split("_")
    if len(segments) > 1 and segments[-1] in _NAME_TAIL_QUANT_LIKE:
        tail = "_".join(segments[:-1])
    elif tail in _NAME_TAIL_QUANT_LIKE:
        tail = ""
    tail = tail.strip("_")
    if tail and tail != robot_token and _RSKILL_NAME_SEGMENT_RE.match(tail):
        return tail
    if manifest.scenes:
        return manifest.scenes[0].lower().replace("-", "_")
    return "main"


def repo_name_is_canonical(name: str, *, kind: RSkillKind, model_family: str | None = None) -> bool:
    """Return ``True`` when ``name`` obeys the repo-naming grammar for ``kind``.

    Three shapes, chosen by ``kind``:

    * ``playbook`` → ``rskill-playbook-<name>`` (3 parts).
    * ``ros_action`` / ``ros_service`` (``_WEIGHTLESS_KINDS``) →
      ``rskill-<model>-<robot>-<task>`` (4 parts) — no ``<quant>`` segment, since
      a ROS wrapper carries no weights.
    * every other kind → ``rskill-<model>-<robot>-<task>`` (4 parts, ADR-0139: the
      precision is a manifest variant, not part of the id), or the legacy
      ``rskill-<model>-<robot>-<task>-<quant>`` (5 parts) with ``<quant>`` ∈
      ``CANONICAL_QUANT_TOKENS``, accepted until the Hub migration renames it
      (see :func:`repo_name_has_dtype_segment`).

    In all cases ``<robot>`` and ``<task>`` match the segment shape (robot ids
    are an open registry, vocabulary-checked in CI). The owner prefix
    (``<owner>/``) is ignored.

    When ``model_family`` is given (a VLA skill), the ``<model>`` segment must
    be family-consistent — one of ``_MODEL_FAMILY_ALLOWED_TOKENS`` for that
    family, or the family id itself for a family with no entry — so a
    checkpoint can't be mislabelled with another family's token. When
    ``model_family`` is ``None`` (tool / ROS skills, or a pure name check)
    ``<model>`` ∈ ``CANONICAL_MODEL_TOKENS`` is required.

    Example:
        >>> repo_name_is_canonical("OpenRAL/rskill-smolvla-franka_panda-libero_spatial", kind="vla")
        True
        >>> repo_name_is_canonical(
        ...     "OpenRAL/rskill-moveit-multi-motion", kind="ros_action"
        ... )  # ROS wrapper: no quant segment
        True
        >>> repo_name_is_canonical(
        ...     "OpenRAL/rskill-pi05-franka_panda-libero-bf16",
        ...     kind="vla",
        ...     model_family="smolvla",
        ... )  # wrong family token
        False
        >>> repo_name_is_canonical("OpenRAL/rskill-playbook-find_object", kind="playbook")
        True
        >>> repo_name_is_canonical(
        ...     "OpenRAL/rskill-smolvla-franka_panda-libero_spatial", kind="vla"
        ... )  # ADR-0139: no dtype segment
        True
        >>> repo_name_is_canonical("OpenRAL/rskill-smolvla-libero", kind="vla")  # old 3-part name
        False
    """
    repo = name.split("/", 1)[1] if "/" in name else name
    parts = repo.split("-")
    if parts[0] != "rskill":
        return False
    if kind == "playbook":
        return (
            len(parts) == _RSKILL_PLAYBOOK_NAME_PARTS
            and parts[1] == "playbook"
            and bool(_RSKILL_NAME_SEGMENT_RE.match(parts[2]))
        )
    if kind in _WEIGHTLESS_KINDS:
        if len(parts) != _RSKILL_ROS_NAME_PARTS:
            return False
        _, model, robot, task = parts
        quant_ok = True
    elif len(parts) == _RSKILL_ROS_NAME_PARTS:
        _, model, robot, task = parts
        quant_ok = True
    else:
        if len(parts) != _RSKILL_NAME_PARTS:
            return False
        _, model, robot, task, quant = parts
        quant_ok = quant in CANONICAL_QUANT_TOKENS
    model_ok = (
        model in CANONICAL_MODEL_TOKENS
        if model_family is None
        else model in _allowed_model_tokens(model_family)
    )
    return (
        model_ok
        and bool(_RSKILL_NAME_SEGMENT_RE.match(robot))
        and bool(_RSKILL_NAME_SEGMENT_RE.match(task))
        and quant_ok
    )


def repo_name_has_dtype_segment(name: str) -> bool:
    """Whether a weight-bearing rSkill id still ends in the legacy ``-<quant>`` segment.

    ADR-0139 moves the precision out of the id and into
    ``quantization.variants``; the publisher warns on such a name.

    Example:
        >>> repo_name_has_dtype_segment("OpenRAL/rskill-smolvla-franka_panda-libero_spatial-bf16")
        True
        >>> repo_name_has_dtype_segment("OpenRAL/rskill-smolvla-franka_panda-libero_spatial")
        False
    """
    repo = name.split("/", 1)[1] if "/" in name else name
    parts = repo.split("-")
    return len(parts) == _RSKILL_NAME_PARTS and parts[-1] in CANONICAL_QUANT_TOKENS


def expected_repo_name(manifest: RSkillManifest) -> str:
    """Suggest the canonical HF-repo name for an rSkill manifest.

    Returns a name that satisfies ``repo_name_is_canonical`` for the
    manifest's ``kind`` — the value the publisher prints on a mismatch and
    ``--fix-name`` writes back. The ``<task>`` segment is a *suggested default*
    (see ``_task_slug_for_manifest``); it is author-owned and the migration
    agent may refine it. The owner prefix is preserved from
    ``RSkillManifest.name`` (default ``_DEFAULT_RSKILL_OWNER``).

    Playbooks map to ``<owner>/rskill-playbook-<name>``; ROS wrappers
    (``ros_action`` / ``ros_service``) to ``<owner>/rskill-<model>-<robot>-<task>``
    (no ``<quant>``); every other kind to ``<owner>/rskill-<model>-<robot>-<task>``:
    an rSkill id carries no dtype (ADR-0139). A legacy ``…-<quant>`` id still passes
    ``repo_name_is_canonical``, but the suggestion is always the dtype-free one, so
    ``--fix-name`` and the publisher's warning name the id it should move to.

    Raises:
        ValueError: If no canonical ``<model>`` token can be determined (see
            ``_model_token_for_manifest``).

    Example:
        >>> m = RSkillManifest(
        ...     name="OpenRAL/rskill-smolvla-franka_panda-libero_spatial",
        ...     version="0.1.0",
        ...     license=RSkillLicensePosture.APACHE_2_0,
        ...     role="s1",
        ...     kind="vla",
        ...     model_family="smolvla",
        ...     embodiment_tags=["franka_panda"],
        ...     runtime=RSkillRuntime.PYTORCH,
        ...     weights_uri="hf://lerobot/smolvla_base",
        ...     chunk_size=16,
        ...     latency_budget=RSkillLatencyBudget(per_chunk_ms=100.0),
        ...     quantization=QuantizationConfig(dtype=QuantizationDtype.BF16),
        ...     evaluated_tasks=["libero_spatial"],
        ...     description="SmolVLA on LIBERO.",
        ...     actions=[RSkillAction.GENERALIST],
        ...     actuators_required=[
        ...         ActuatorRequirement(
        ...             kind=ControlMode.JOINT_POSITION,
        ...             control_mode_semantics=ControlModeSemantics(mode="absolute"),
        ...         ),
        ...     ],
        ...     processors=RSkillProcessors(
        ...         preprocessor_uri="hf://lerobot/smolvla_base/policy_preprocessor.json",
        ...         postprocessor_uri="hf://lerobot/smolvla_base/policy_postprocessor.json",
        ...     ),
        ... )
        >>> expected_repo_name(m)
        'OpenRAL/rskill-smolvla-franka_panda-libero_spatial'
    """
    owner = manifest.name.split("/", 1)[0] if "/" in manifest.name else _DEFAULT_RSKILL_OWNER
    if manifest.kind == "playbook":
        tail = _repo_tail_slug(manifest.name).removeprefix("playbook_").strip("_")
        name = tail if tail and _RSKILL_NAME_SEGMENT_RE.match(tail) else "main"
        return f"{owner}/rskill-playbook-{name}"
    model = _model_token_for_manifest(manifest)
    robot = _robot_token_for_manifest(manifest)
    task = _task_slug_for_manifest(manifest, model, robot)
    return f"{owner}/rskill-{model}-{robot}-{task}"


def assert_vla_reward_fits(
    vla: RSkillManifest,
    reward: RSkillManifest,
    gpu_total_gb: float,
    *,
    margin_gb: float = 0.5,
    pro_installed: bool = False,
    vla_dtype: QuantizationDtype | None = None,
) -> float:
    """Verify a VLA + its paired reward model co-reside in GPU VRAM.

    A VLA emits no success signal of its own, so the reasoner needs the reward
    model resident *alongside* the running policy. This is the
    pre-load gate: both sizes are declared in their manifests, so we check the
    pair fits before the VLA is ever loaded — failing fast and loud instead of a
    mid-run CUDA OOM. It checks the **model pair footprint** only (a necessary
    condition); the sim / ROS overhead is budgeted separately.

    Args:
        vla: The VLA manifest (``kind == "vla"``) about to be loaded.
        reward: Its paired reward manifest (``kind == "reward"``).
        gpu_total_gb: The GPU's total VRAM in GB.
        margin_gb: Headroom reserved for fragmentation / framework overhead.
        pro_installed: OpenRAL Pro's quantization module is installed, so each
            manifest's ``quantization.pro_default`` is what loads.
        vla_dtype: The dtype the VLA's loader resolved to, when the caller knows it
            (``openral_sim._quantization.resolved_runtime_dtype``:
            ``$OPENRAL_QUANTIZATION_DTYPE`` and the ``VLASpec`` override the
            manifest). ``None`` budgets ``vla.quantization.runtime_dtype``. The
            reward model always loads at its manifest's runtime dtype.

    Returns:
        The combined VRAM (GB) the pair requires (``vla + reward``).

    Raises:
        ROSConfigError: Either manifest does not declare ``min_vram_gb`` for its
            active dtype — co-residency we are about to *require* cannot be
            verified, so the operator must declare the size.
        ROSGPUMemoryError: ``vla + reward + margin_gb > gpu_total_gb`` — the pair
            does not fit; the deploy must not run a VLA without its reward signal.

    See ``tests/unit/test_vla_reward_pairing.py`` for fixture-backed coverage
    (smolvla-libero + robometer-4b-nf4 = 6.7 GB, fits 8 GB, OOMs a 4 GB card).
    """
    vla_gb = vla.active_min_vram_gb(pro_installed=pro_installed, dtype=vla_dtype)
    vla_dtype = vla_dtype or vla.quantization.runtime_dtype(pro_installed=pro_installed)
    reward_gb = reward.active_min_vram_gb(pro_installed=pro_installed)
    missing = [m.name for m, gb in ((vla, vla_gb), (reward, reward_gb)) if gb is None]
    if missing:
        raise ROSConfigError(
            f"cannot verify VLA+reward VRAM co-residency: {missing!r} do not declare "
            f"min_vram_gb for their active dtype (VLA {vla_dtype.value}). Declare it "
            f"so the pair can be "
            f"checked before load."
        )
    assert vla_gb is not None and reward_gb is not None  # narrowed by the guard above
    combined = vla_gb + reward_gb
    if combined + margin_gb > gpu_total_gb:
        raise ROSGPUMemoryError(
            f"VLA {vla.name!r} ({vla_gb:.2f} GB @ "
            f"{vla_dtype.value}) + "
            f"reward {reward.name!r} ({reward_gb:.2f} GB @ "
            f"{reward.quantization.runtime_dtype(pro_installed=pro_installed).value}) "
            f"= {combined:.2f} GB + {margin_gb:.2f} GB margin exceeds GPU VRAM "
            f"{gpu_total_gb:.2f} GB. A VLA must run with its reward model resident; "
            f"pick a smaller-footprint pair or a larger GPU."
        )
    return combined


# ─── Skill evaluation results (rskills/<id>/eval/<benchmark>.json) ───────────
#
# Every benchmarked rSkill ships one ``eval/<benchmark>.json`` file per
# benchmark suite it has been (or will be) evaluated on.  Four shapes are
# already in tree (``rskills/{smolvla-libero, smolvla-metaworld, pi05-libero-int8,
# xvla-libero}/eval/*.json``); CLAUDE.md §3 rSkill packaging lists ``eval/`` as required
# packaging.  This schema pins the format so ``rSkill.from_yaml`` can
# validate every JSON it finds and ``openral benchmark report`` can aggregate
# across skills.


class RSkillEvalSource(BaseModel):
    """Provenance for a benchmark result block.

    Used inside ``RSkillEvalResult`` so consumers know where the numbers
    came from (paper vs local reproduction) without having to read the
    ``_comment`` line.

    Attributes:
        paper: Plain-text title of the source paper / report.
        arxiv: Optional arxiv URL or id.
        model_variant: Which checkpoint variant the numbers describe
            (e.g. ``"SmolVLA (0.45B)"``).
        evaluated_by: Free-text — ``"upstream authors"`` or a contributor.
        reproduced_locally: ``True`` only when OpenRAL CI / contributor
            re-ran the benchmark and the listed numbers match.
        reproduction_planned: Optional plan for closing the gap when
            ``reproduced_locally`` is ``False``.
        reproduction_cli: Either a single command string or a structured
            ``{description, single_suite_example, all_suites, suite_max_steps,
            notes}`` block (matches the LIBERO eval JSON shape).
        table: Optional pointer at a specific table in the source paper.
        status: Optional state marker — ``"in_progress"``, ``"deferred"``,
            ``"reproduced"`` — for benchmarks that are not yet final.
    """

    model_config = ConfigDict(extra="allow")

    paper: str
    arxiv: str | None = None
    model_variant: str
    evaluated_by: str
    reproduced_locally: bool
    reproduction_planned: str | None = None
    reproduction_cli: dict[str, object] | str | None = None
    table: str | None = None
    status: str | None = None


class RSkillEvalBenchmark(BaseModel):
    """The benchmark suite a ``RSkillEvalResult`` was measured against.

    Attributes:
        name: Canonical suite name (``"LIBERO"``, ``"MetaWorld"``,
            ``"ALOHA"``, ``"PushT"``, ``"RoboCasa"`` …).  Used by
            ``openral benchmark report`` to group rows.
        dataset: Optional HF dataset identifier.
        protocol: Free-text description of the eval protocol.
        robot: ``robot_id`` the benchmark was evaluated on.
        simulator: Free-text simulator description.
    """

    model_config = ConfigDict(extra="allow")

    name: str
    dataset: str | None = None
    protocol: str
    robot: str
    simulator: str


class RSkillEvalResult(BaseModel):
    """Pydantic model of a ``rskills/<id>/eval/<benchmark>.json`` file.

    The ``results`` and ``baselines`` blocks are intentionally
    benchmark-specific — LIBERO has four sub-suites with success rates,
    MetaWorld carries an MT50 average, ALOHA has a single cube-transfer
    rate.  We require the metadata blocks (``source``, ``benchmark``,
    ``eval_config``) but leave ``results`` as a free-form dict so each
    benchmark can declare its own keys.

    Attributes:
        schema_version: Semver-ish version string for this on-disk format.
        source: Provenance — paper / reproduction state.
        benchmark: Suite identity (name, robot, simulator).
        eval_config: Free-form configuration the benchmark was run with
            (chunk size, image size, denoising steps, …).
        results: Free-form per-task / per-suite success rates.
        baselines: Optional free-form comparison numbers from prior work.
        trace_id: Hex OTel trace id (32 chars) for the rollout that
            produced this result. Set by ``openral benchmark run`` /
            ``benchmark scene`` from the ``cli.command`` root span so
            reviewers can deep-link from
            ``rskills/<id>/eval/<benchmark>.json`` straight to the
            trace tree in Jaeger / Tempo. ``None`` when there is no trace
            to point at: paper-cited numbers
            (``reproduced_locally: false``), and local runs with no OTLP
            endpoint configured (no ``--dashboard``, no
            ``OTEL_EXPORTER_OTLP_ENDPOINT``), where observability is in
            no-op mode.
        grade_counts: Episodes per final placement grade (``complete`` /
            ``partial`` / ``semi`` / ``fail``) on a graded scene
            (``info["placement_grade"]``); ``None`` when no episode was graded.

    Example:
        >>> # RSkillEvalResult.model_validate_json(
        >>> #     '{"schema_version": "0.1", "source": {...}, ...}')
    """

    model_config = ConfigDict(extra="allow")

    schema_version: str = "0.1"
    source: RSkillEvalSource
    benchmark: RSkillEvalBenchmark
    eval_config: dict[str, object] = Field(default_factory=dict)
    results: dict[str, object]
    baselines: dict[str, object] = Field(default_factory=dict)
    # OTel design doc §6 P2: link the eval JSON to the OTel trace tree
    # that produced it. Hex trace id (32 chars), no ``traceparent``
    # — the dataset / trace cross-reference is a one-way pointer at
    # the top of the run, not a propagation seam.
    trace_id: str | None = Field(default=None, pattern=r"^[0-9a-f]{32}$")
    grade_counts: dict[str, Annotated[int, Field(ge=0)]] | None = None

    @classmethod
    def from_json(cls, path: str) -> RSkillEvalResult:
        """Load and validate a ``rskills/<id>/eval/<benchmark>.json`` file.

        Args:
            path: Filesystem path to the JSON file.

        Returns:
            A validated ``RSkillEvalResult``.

        Raises:
            FileNotFoundError: If ``path`` does not exist.
            pydantic.ValidationError: If the JSON fails schema validation.
        """
        import json as _json  # noqa: PLC0415  # reason: deferred import

        with open(path, encoding="utf-8") as fh:
            data = _json.load(fh)
        return cls.model_validate(data)


# ─── Validation-matrix round verdicts (outputs/validation-matrix/<round>/) ───
#
# The collision stack is validated by replaying a fixed scene set on a GPU
# host and reading the artifacts each run leaves. Before this ledger (~17
# rounds) that reading was manual and several rounds left no written
# conclusion (``docs/reference/collision-validation-evidence.md``, "Standing
# caveats" §5). ``tools/validation_matrix.py`` now derives one
# ``ValidationRoundVerdicts`` per round from recorded artifacts only, so
# "what changed since the last round" is a diff
# (``ValidationRoundDiff``) rather than re-reading logs.
#
# The kernel's verdict is transcribed verbatim
# (``ValidationStopEvidence``) and adjudicated only against the
# simulator's ground truth (``ValidationGroundTruthAdjudication``) — a
# "false positive" label is about the world model, never licence to relax a
# margin.


ValidationOutcome: TypeAlias = Literal[
    "completed",
    "estop-collision-real",
    "estop-collision-false-positive",
    "estop-collision-within-quantization",
    "estop-collision-unadjudicated",
    "estop-initial-configuration",
    "deadline-after-grasp",
    "deadline-no-grasp",
    "harness-error",
]
"""How one scene of a validation round ended.

``completed`` is the only success. The four ``estop-collision-*`` values all
mean the C++ safety kernel stopped the run and differ only in what the
simulator's ground truth says about that stop; ``estop-initial-configuration``
means the stop landed before any action reached the HAL, so it is a
scene-initialisation defect rather than a stack one (see
``openral_hal.sim_sensor_bridge.initial_configuration_stop_record``).
``harness-error`` means the run never produced a usable artifact set.
"""


GroundTruthAdjudication: TypeAlias = Literal[
    "real-contact",
    "false-positive",
    "within-quantization",
    "unadjudicated",
]
"""Verdict of the simulator ground-truth probe on a kernel stop.

``real-contact`` — some probed pair of **solid** geoms is at or below 0 m, so
geometry really is touching. ``false-positive`` — the nearest true geometry is
further from the tripping party than the admissible kernel-vs-probe gap can
explain; this requires a *published* gap, since the voxel term alone is a lower
bound on it and exceeding a lower bound establishes nothing.
``within-quantization`` — the kernel was conservative by an amount that
gap accounts for, which is correct behaviour. ``unadjudicated`` — the probe did
not cover the stop (truncated, no snapshot recorded, no budget known, or the
recorded probe does not attest that both of its sides were collidability
filtered, in which case a 0 m pair may be a purely visual mesh and cannot
support ``real-contact``).
"""


class ValidationStopEvidence(BaseModel):
    """The kernel's ``safety.collision`` verdict for one scene, transcribed.

    Every field is read verbatim out of the ``safety.collision`` log line the
    C++ kernel emits; nothing is recomputed. ``min_distance_m`` is the depth of
    the cell the kernel *reported*, ``sweep_min_distance_m`` the depth of the
    deepest cell its sweep found — they differ only when a support-contact
    witness exempted a deeper cell, which makes their inequality the
    authoritative "was an exemption live at the trip" evidence.

    Attributes:
        kind: The kernel's collision kind (``"world"``, ``"self"``).
        party_a: First party — a robot link, or ``attached:<object_id>`` when
            the declared payload is the subject.
        party_b: Second party — usually ``voxel_<index>`` for a world stop.
        horizon_step: Predicted-horizon index the verdict was evaluated at.
            ``-1`` is the reactive (measured-state) check.
        min_distance_m: Reported penetration depth, negative when inside.
        sweep_min_distance_m: Deepest cell the sweep found, negative when
            inside. ``None`` when the kernel build did not report it.
        place_allowance_active: Whether the ADR-0097 place-approach allowance
            was applied on the trip itself.
        place_target: Declared place target at the trip, empty when none.
        depth_is_box_bound: Whether the reported ``min_distance_m`` is the
            OBB's **bound** rather than a measurement of the geometry the
            evidence names (#213). Set by the kernel only for a self-collision
            pair whose two links both ship a stage-2 hull and whose hulls the
            GJK found overlapping — GJK proves an overlap but does not size
            one. Sound (the hull is inside its box, so the box can only report
            more penetration) but loose: -31.97 mm for a ~1.5 mm hull
            interpenetration on ``panda_link5``/``panda_link7``. An adjudicator
            must charge the box budget for such a stop, never treat the number
            as a hull measurement. ``False`` on a snapshot recorded before
            #213.
        exemption_active: ``True`` when ``sweep_min_distance_m`` is strictly
            deeper than ``min_distance_m`` — a deeper cell was exempted.
            ``None`` when the sweep depth was not reported.

    Example:
        >>> ev = ValidationStopEvidence(
        ...     kind="world",
        ...     party_a="panda_link5",
        ...     party_b="voxel_170781",
        ...     horizon_step=0,
        ...     min_distance_m=-0.0209178,
        ...     sweep_min_distance_m=-0.0209178,
        ... )
        >>> ev.exemption_active
        False
    """

    model_config = ConfigDict(extra="allow")

    kind: str
    party_a: str
    party_b: str
    horizon_step: int
    min_distance_m: float
    sweep_min_distance_m: float | None = None
    place_allowance_active: bool = False
    place_target: str = ""
    depth_is_box_bound: bool = False

    @property
    def exemption_active(self) -> bool | None:
        """Whether the sweep found a deeper cell than the one reported."""
        if self.sweep_min_distance_m is None:
            return None
        return self.sweep_min_distance_m < self.min_distance_m - 1e-9

    @property
    def involves_payload(self) -> bool:
        """Whether the declared payload — not a bare robot link — tripped."""
        return self.party_a.startswith("attached:") or self.party_b.startswith("attached:")


class ValidationGroundTruthAdjudication(BaseModel):
    """What the simulator's own probe says about a kernel stop.

    Derived from the ``sim.estop_ground_truth_snapshot`` line the sim HAL emits
    per stop. The probe measures against solid world geometry only and carries
    its own caveat that a zero contact count is *not* an emptiness test, so the
    adjudication is driven by the distance probes rather than the contact list.

    Attributes:
        verdict: The adjudication.
        stop_class: The probe's own class for the stop (``"robot_world"``, ``"attached_payload"``).
        sim_time_s: Simulator time at the stop.
        grid_resolution_m: Occupancy-grid edge length; sets the quantization budget.
        quantization_budget_m: Half the grid cell's body diagonal — the voxel-only
            term, not the whole admissible gap.
        admissible_gap_m: Budget applied to ``discrepancy_m``; prefers the HAL's
            own ``adjudication_budget.admissible_gap_m`` (88.2 mm vs. a 25 mm
            grid's 21.7 mm voxel-only term on the 2026-08-23 rounds), else
            ``quantization_budget_m`` for a pre-budget snapshot.
        budget_source: Where ``admissible_gap_m`` came from —
            ``"hal-adjudication-budget"``, ``"grid-quantization"`` (a lower
            bound only: can prove ``within-quantization``, never
            ``false-positive``), or ``""`` (no budget; rounds before #144
            published none and two verdicts were over-convicted on that alone).
        probe_collidability_filtered: Whether both probe sides were
            solid-geom-restricted; ``False`` on pre-filter snapshots (a 0 m
            pair may be a visual mesh, so cannot support ``real-contact``).
        probe_distance_certified: Whether every probe distance is
            proof-certified (``openral_hal.convex_distance``); ``False`` on
            ``mujoco.mj_geomDistance`` snapshots, which read confidently wrong
            ``0.000 m`` for pairs whose certified value is ``+14.8``/``+82.2``/
            ``+107.9 mm`` — such a probe withdraws the verdict to
            ``unadjudicated`` rather than reversing it.
        unadjudicated_reason: Why the verdict is ``unadjudicated`` (empty
            otherwise) — distinguishes a harness fault from a run fact.
        nearest_any_m: Distance of the closest probed pair of any kind;
            ``None`` when nothing was within ``distmax_m``.
        nearest_tripping_party_m: Distance of the closest pair naming the
            kernel's tripping party; ``None`` when out of range.
        nearest_pair: Bodies/geoms of the closest probed pair, verbatim.
        discrepancy_m: ``nearest_tripping_party_m`` minus the kernel's
            ``min_distance_m`` — clearance the kernel did not see.
        probed_pairs: Pairs the probe actually measured.
        probe_truncated: Whether the probe hit its call budget (a truncated
            probe can never support ``false-positive``).
        distmax_m: The probe's cutoff distance.
        payload_contacts: MuJoCo contact count involving the payload.

    Example:
        >>> adj = ValidationGroundTruthAdjudication(
        ...     verdict="real-contact", stop_class="attached_payload", sim_time_s=17.5
        ... )
        >>> adj.verdict
        'real-contact'
    """

    model_config = ConfigDict(extra="allow")

    verdict: GroundTruthAdjudication
    stop_class: str | None = None
    sim_time_s: float | None = None
    grid_resolution_m: float | None = None
    quantization_budget_m: float | None = None
    admissible_gap_m: float | None = None
    budget_source: str = ""
    probe_collidability_filtered: bool | None = None
    probe_distance_certified: bool | None = None
    unadjudicated_reason: str = ""
    nearest_any_m: float | None = None
    nearest_tripping_party_m: float | None = None
    nearest_pair: dict[str, object] = Field(default_factory=dict)
    discrepancy_m: float | None = None
    probed_pairs: int | None = None
    probe_truncated: bool | None = None
    distmax_m: float | None = None
    payload_contacts: int | None = None


class ValidationWitnessTimeline(BaseModel):
    """The attach / witness / place-declaration lifecycle of one scene.

    Reconstructed from the run's monitor JSONL (producer side) and the kernel's
    own ``safety.support_witness_*`` / ``safety.place_region_*`` log lines
    (consumer side). Both are recorded because a disagreement between them is
    itself a finding.

    Attributes:
        attach_t_s: Monitor time of the first payload attach, ``None`` if the
            run never grasped.
        detach_t_s: Monitor time of the payload detach, if any.
        support_id: The support body the witness last attested against.
        kernel_witness_armed: ``safety.support_witness_armed`` line count.
        kernel_witness_separated: ``safety.support_witness_separated`` count.
        place_declaration_seen: Whether a place declaration with a
            producer-measured region reached the monitor.
        place_region_armed: Whether the kernel armed the declared place region.
        place_allowance_active_lines: How many lines disclosed
            ``place_allowance_active=1``. ``0`` means the approach allowance
            never applied anywhere in the run.

    Example:
        >>> ValidationWitnessTimeline(attach_t_s=176.32).place_allowance_active_lines
        0
    """

    model_config = ConfigDict(extra="allow")

    attach_t_s: float | None = None
    detach_t_s: float | None = None
    support_id: str | None = None
    kernel_witness_armed: int = 0
    kernel_witness_separated: int = 0
    place_declaration_seen: bool = False
    place_region_armed: bool = False
    place_allowance_active_lines: int = 0


class ValidationSceneVerdict(BaseModel):
    """One scene of one validation round, as a queryable record.

    Attributes:
        scene: Short scene key (``"baguette"``, ``"sink_cup"``, ``"fridge"``,
            ``"utensil"``).
        config_path: Repo-relative path of the DeployScene YAML that ran.
        config_sha256: Digest of that YAML's bytes as executed, so a round can
            be reproduced even if the scene later changes.
        seed: The scene seed in force.
        prompt: The instruction dispatched to the policy.
        rskill_id: The rSkill the run dispatched.
        outcome: The scene's outcome.
        task_success_final: ``success`` from the terminal
            ``sim.task_success_final`` line. ``None`` when the run never
            emitted one.
        task_success_ever: ``ever_succeeded`` from the same line.
        task_success_steps: Simulator steps the episode ran.
        task_success_transitions: Success-predicate transitions observed.
        stop: The kernel's verdict, when the run was stopped.
        ground_truth: Adjudication of that stop against the simulator.
        witness: The attach / witness / declaration lifecycle.
        monitor_records: How many records the run's monitor wrote from a ROS
            subscription — every line except its own ``monitor_started`` /
            ``monitor_stopped`` pair. ``None`` when no monitor JSONL exists.
            **Zero means the monitor received nothing**, which is a harness
            fault (its DDS participant never saw the graph) and must not be
            read as "the run stopped before there was anything to see".
        dispatch_failure_reason: ``failure_reason`` reported by the action
            client, verbatim — or, when the dispatcher died before writing a
            status line at all, why it did.
        wall_s: Wall-clock seconds the dispatch took.
        artifacts: Round-relative paths of the files this verdict was derived
            from, so every field is traceable to a file.
        harness_error_reason: Why the run produced no usable artifact set —
            the graph never came up, or the deploy CLI rejected its own argv.
            Non-empty exactly when ``outcome`` is ``harness-error``, so a
            failed launch can never be read as a clean deadline.

    Example:
        >>> v = ValidationSceneVerdict(
        ...     scene="fridge",
        ...     config_path="scenes/deploy/robocasa_fridge_drawer.yaml",
        ...     seed=1,
        ...     outcome="estop-initial-configuration",
        ... )
        >>> v.outcome
        'estop-initial-configuration'
    """

    model_config = ConfigDict(extra="allow")

    scene: str
    config_path: str
    config_sha256: str | None = None
    seed: int
    prompt: str = ""
    rskill_id: str = ""
    outcome: ValidationOutcome
    task_success_final: bool | None = None
    task_success_ever: bool | None = None
    task_success_steps: int | None = None
    task_success_transitions: int | None = None
    stop: ValidationStopEvidence | None = None
    ground_truth: ValidationGroundTruthAdjudication | None = None
    witness: ValidationWitnessTimeline = Field(default_factory=ValidationWitnessTimeline)
    monitor_records: int | None = None
    dispatch_failure_reason: str = ""
    wall_s: float | None = None
    artifacts: dict[str, str] = Field(default_factory=dict)
    harness_error_reason: str = ""


class ValidationRoundMetadata(BaseModel):
    """What was executed, on what, from what — the reproducibility half.

    Every field answers a "why couldn't we reproduce a past round" question:
    which code ran, whether the overlay was built from it, which dependency
    set, which entry point.

    Attributes:
        round_id: Directory name of the round, e.g. ``"2026-08-22-master-1"``.
        started_at: ISO-8601 UTC timestamp the round began.
        host: Hostname of the validation runner.
        executed_sha: Full git SHA of the checkout that ran.
        worktree_clean: Whether ``git status --porcelain`` was empty; ``None``
            only for pre-harness imports (``run`` refuses a dirty worktree).
        overlay_built_at_ns: Modification time of the built ROS overlay, to
            prove it isn't older than the sources.
        launcher_path: Absolute path of the ``openral`` entry point invoked.
        repo_root: Absolute path exported as ``OPENRAL_REPO_ROOT``.
        robot_manifest_path: Repo-relative path of the resolved robot manifest.
        robot_id: The robot id the scenes resolved to.
        sync_groups: Dependency groups the environment was synced with.
        stack_argv: The launch argv shared by every scene, verbatim.
        safety_overrides_absent: ``True`` only when the composed argv was
            checked and carries no safety-knob override; a round is refused
            rather than recorded ``False``.
        collision_scale: The #188 graded-velocity band the kernel ran with,
            when armed; empty = shipped default (disabled). Arrives via
            ``OPENRAL_COLLISION_SCALE_*`` env vars, invisible to argv inspection.
        gpu_name: GPU the round ran on, when ``nvidia-smi`` was available.
        notes_path: Round-relative path of the human-readable notes.
        scene_dirs: Scene key → round-relative artifact directory; empty =
            same name as the scene key.
        seed: The scene seed the round pinned; read with ``executed_sha`` for
            a true reproducibility pair (a seed mismatch is a before/after).
        artifact_stem: Filename stem of every per-scene artifact; pre-harness
            rounds used ``"seed1"``.
        imported_from: Absolute path of the pre-harness round this was
            imported from, if any.
        scene_pins: Scene ``runtime:`` keys the round pinned (no CLI flag
            exists for them); read with ``stack_argv`` for the whole executed stack.

    Example:
        >>> m = ValidationRoundMetadata(
        ...     round_id="2026-08-22-master-1",
        ...     started_at="2026-08-22T10:02:00Z",
        ...     executed_sha="2edcf67" + "0" * 33,
        ...     worktree_clean=True,
        ... )
        >>> m.safety_overrides_absent
        True
    """

    model_config = ConfigDict(extra="allow")

    round_id: str
    started_at: str
    host: str = ""
    executed_sha: str
    worktree_clean: bool | None
    overlay_built_at_ns: int | None = None
    launcher_path: str = ""
    repo_root: str = ""
    robot_manifest_path: str | None = None
    robot_id: str | None = None
    sync_groups: list[str] = Field(default_factory=list)
    stack_argv: list[str] = Field(default_factory=list)
    safety_overrides_absent: bool = True
    collision_scale: dict[str, float] = Field(default_factory=dict)
    gpu_name: str | None = None
    ros_domain_id: str = ""
    """``ROS_DOMAIN_ID`` the round ran on; ``""`` means unset, i.e. domain 0.

    Recorded from #227 onward. Before it, no round's DDS scope was captured, so
    it is not knowable after the fact whether one shared a ROS graph with
    another machine — which is exactly what happened on 2026-09-05, when a sim
    on the default scope consumed a live OpenArm's ``/joint_states``.
    """
    ros_automatic_discovery_range: str = ""
    """``ROS_AUTOMATIC_DISCOVERY_RANGE``; ``""`` means unset, i.e. ``SUBNET`` —
    discovery across the whole subnet, which is how a robot on another host
    reaches a simulation."""
    notes_path: str | None = None
    scene_dirs: dict[str, str] = Field(default_factory=dict)
    seed: int = 1
    artifact_stem: str = "run"
    imported_from: str | None = None
    scene_pins: dict[str, bool] = Field(default_factory=dict)


class ValidationRoundVerdicts(BaseModel):
    """One validation round's machine-readable result — ``verdicts.json``.

    This is the on-disk contract ``tools/validation_matrix.py`` writes and
    ``docs/reference/collision-validation-evidence.md`` is fed from.

    Attributes:
        schema_version: On-disk format version.
        metadata: Reproducibility metadata for the round.
        scenes: One verdict per scene, in execution order.

    Example:
        >>> r = ValidationRoundVerdicts(
        ...     metadata=ValidationRoundMetadata(
        ...         round_id="r1",
        ...         started_at="2026-08-22T10:02:00Z",
        ...         executed_sha="0" * 40,
        ...         worktree_clean=True,
        ...     ),
        ...     scenes=[],
        ... )
        >>> r.schema_version
        '0.1'
    """

    model_config = ConfigDict(extra="allow")

    schema_version: str = "0.1"
    metadata: ValidationRoundMetadata
    scenes: list[ValidationSceneVerdict] = Field(default_factory=list)

    @classmethod
    def from_json(cls, path: str) -> ValidationRoundVerdicts:
        """Load and validate a round's ``verdicts.json``.

        Args:
            path: Filesystem path to the JSON file.

        Returns:
            A validated ``ValidationRoundVerdicts``.

        Raises:
            FileNotFoundError: If ``path`` does not exist.
            pydantic.ValidationError: If the JSON fails schema validation.
        """
        import json as _json  # noqa: PLC0415  # reason: deferred import

        with open(path, encoding="utf-8") as fh:
            data = _json.load(fh)
        return cls.model_validate(data)

    def scene(self, name: str) -> ValidationSceneVerdict | None:
        """Return the verdict for ``name``, or ``None`` when absent.

        Args:
            name: The scene key.

        Returns:
            The matching ``ValidationSceneVerdict``, if the round ran it.
        """
        return next((s for s in self.scenes if s.scene == name), None)


class ValidationSceneDelta(BaseModel):
    """How one scene's verdict moved between two rounds.

    Attributes:
        scene: The scene key.
        baseline_outcome: Outcome in the baseline round, ``None`` if the scene
            is new.
        outcome: Outcome in the current round, ``None`` if the scene was
            dropped.
        changed: Whether the outcome differs.
        changed_fields: Field-by-field deltas, as
            ``{field: {"from": ..., "to": ...}}``, for the comparable subset
            (outcome, task success, tripping pair, distances, allowance).

    Example:
        >>> d = ValidationSceneDelta(
        ...     scene="baguette",
        ...     baseline_outcome="estop-collision-real",
        ...     outcome="estop-collision-false-positive",
        ...     changed=True,
        ... )
        >>> d.changed
        True
    """

    model_config = ConfigDict(extra="allow")

    scene: str
    baseline_outcome: ValidationOutcome | None = None
    outcome: ValidationOutcome | None = None
    changed: bool = False
    changed_fields: dict[str, dict[str, object]] = Field(default_factory=dict)


class ValidationRoundDiff(BaseModel):
    """Round-over-round comparison — the "what changed" artifact.

    Attributes:
        schema_version: On-disk format version.
        round_id: The newer round.
        baseline_round_id: The round it is compared against.
        executed_sha: SHA the newer round ran.
        baseline_executed_sha: SHA the baseline ran.
        seed: Scene seed the newer round pinned.
        baseline_seed: Scene seed the baseline pinned. The SHA alone does not
            make a comparison a reproducibility one: the scene seed decides the
            initial configuration, so two rounds at one SHA on different seeds
            are a before/after of two different scenes. A seed-1-vs-seed-2 diff
            was labelled ``reproducibility`` for exactly that reason.
        scenes: Per-scene deltas, in the newer round's order.

    Example:
        >>> d = ValidationRoundDiff(
        ...     round_id="b",
        ...     baseline_round_id="a",
        ...     executed_sha="0" * 40,
        ...     baseline_executed_sha="0" * 40,
        ...     seed=1,
        ...     baseline_seed=2,
        ... )
        >>> d.same_sha, d.is_reproducibility
        (True, False)
    """

    model_config = ConfigDict(extra="allow")

    schema_version: str = "0.1"
    round_id: str
    baseline_round_id: str
    executed_sha: str
    baseline_executed_sha: str
    seed: int | None = None
    baseline_seed: int | None = None
    scenes: list[ValidationSceneDelta] = Field(default_factory=list)

    @property
    def same_sha(self) -> bool:
        """Whether both rounds ran the same code."""
        return self.executed_sha == self.baseline_executed_sha

    @property
    def same_seed(self) -> bool:
        """Whether both rounds pinned the same scene seed."""
        return self.seed == self.baseline_seed

    @property
    def is_reproducibility(self) -> bool:
        """Whether this compares one configuration with itself.

        Same code **and** same seed. Anything else is a before/after: a seed
        change moves the scene's initial configuration, so the two rounds are
        not repeats of one another however equal their SHAs are.
        """
        return self.same_sha and self.same_seed

    @property
    def changed_scenes(self) -> list[str]:
        """Scene keys whose outcome moved between the two rounds."""
        return [s.scene for s in self.scenes if s.changed]


# ─── Sim environment specs (scene x task x VLA composition) ──────────────────
#
# These three models compose into a ``SimEnvironment``, the swappable
# triple consumed by ``openral_sim`` to validate rSkills before hardware
# deployment (CLAUDE.md §6 "WAMs / sim eval").
#
# Design notes:
#   - The registry pattern (string ids ↔ Python factories) keeps these specs
#     fully serialisable and YAML-friendly while letting backend code live in
#     ``openral_sim.{policies,backends}``.
#   - Backends (LIBERO, MetaWorld, ...) are imported lazily by the factory;
#     the schemas have no hard dependency on physics packages.
#   - ``SimEnvironment`` itself does NOT bake in a specific physics engine —
#     the engine is declared on ``SceneSpec``.


class PhysicsBackend(str, Enum):
    """Physics / scene backend used to instantiate a ``SceneSpec``.

    Attributes:
        MUJOCO: Vanilla MuJoCo (CPU / single-env). Default for LIBERO, MetaWorld,
            and VLABench (native lerobot 0.6.0 VLABenchEnv, in-process).
        MUJOCO_MJX: MuJoCo MJX (XLA, GPU-batched headless rollouts).
        PYBULLET: PyBullet (legacy adapters, contact-rich tabletop).
        SAPIEN: SAPIEN (Hillbot/UCSD physics + ray-traced rendering). The
            engine under ManiSkill3 and RoboTwin 2.0; the RoboTwin dual-arm
            benchmark backend runs it out-of-process via a py3.12 sidecar.
            ManiSkill3 scenes predate this slot and historically
            declared ``MUJOCO`` — new SAPIEN backends use this value.
        ISAACSIM: NVIDIA Isaac Sim (Omniverse + PhysX + RTX, GPU) — the
            ``isaac_sim`` scene, driven out-of-process via a py3.11 sidecar.
        COPPELIASIM: CoppeliaSim/PyRep — the RLBench benchmark backend, driven
            out-of-process via a py3.10 sidecar.
        GENESIS: Genesis (physics-language unification). Future.
        MOCK: In-process mock with no physics — used for wiring smoketests.
    """

    MUJOCO = "mujoco"
    MUJOCO_MJX = "mujoco_mjx"
    PYBULLET = "pybullet"
    SAPIEN = "sapien"
    ISAACSIM = "isaacsim"
    COPPELIASIM = "coppeliasim"
    GENESIS = "genesis"
    MOCK = "mock"


class SceneSpec(BaseModel):
    """A physics scene declaration — the WORLD the robot acts in.

    A scene is a deterministic, reproducible MuJoCo / MJX / etc. world: assets,
    lighting, cameras, fixed objects.  Tasks (``TaskSpec``) are evaluated
    INSIDE a scene; multiple tasks can share one scene (e.g. ``libero_spatial``
    has 10 tasks per suite).

    Attributes:
        id: Stable scene identifier used by the eval registry, e.g.
            ``"libero_spatial"``, ``"metaworld_mt50"``, ``"so100_tabletop"``.
        backend: Physics backend used to instantiate the scene.
        assets_uri: Optional URI pointing at scene assets.  When ``None``,
            the registered adapter resolves assets internally (LIBERO /
            MetaWorld pull theirs from their own packages).  Read by the
            ``isaac_sim`` scene as its environment USD (a local path, an
            ``http(s)://`` / ``omniverse://`` URL, or ``isaac:<path>`` under
            the installed Isaac Sim asset root); other adapters ignore it.
        observation_height: Default render height in pixels for camera obs.
        observation_width: Default render width in pixels for camera obs.
        cameras: List of camera names the scene exposes.  Adapters use this
            both to render and to map sensors to VLA feature keys.
        backend_options: Backend-specific overrides
            (e.g. ``{"render_modes": ["rgb_array"]}``).  Opaque to the core
            schema: each sim backend owns the model that validates it,
            declared via ``SCENES.register(..., options_model=...)`` and run
            at load time by ``SCENES.validate_options``.

    Example:
        >>> s = SceneSpec(id="libero_spatial", backend=PhysicsBackend.MUJOCO)
        >>> s.observation_width
        256
    """

    model_config = ConfigDict(extra="forbid")

    id: str
    backend: PhysicsBackend = PhysicsBackend.MUJOCO
    assets_uri: str | None = None
    observation_height: int = Field(default=256, gt=0)
    observation_width: int = Field(default=256, gt=0)
    cameras: list[str] = Field(default_factory=list)
    backend_options: dict[str, object] = Field(default_factory=dict)


class TaskSpec(BaseModel):
    """A task declaration — WHAT the robot must achieve inside a scene.

    Tasks decouple scene assets (``SceneSpec``) from goal-conditioning. The
    same scene can host many tasks; the same task can occasionally be run in
    multiple compatible scenes (rare; usually 1:1 with ``scene_id``).

    Success is evaluated by the scene adapter — the reward / success signal
    comes from the underlying gym env (``info['is_success']``,
    ``info['success']``, terminal reward, …).  ``success_key`` lets manifest
    authors override which info field the runner reads.

    Attributes:
        id: Stable task identifier, e.g. ``"libero_spatial/task_0"``,
            ``"metaworld/push-v3"``.  Adapters split on ``/`` to resolve.
        scene_id: ID of the ``SceneSpec`` this task runs in.
        instruction: Natural-language goal handed to the VLA as the
            ``"task"`` text input.  Some adapters override this with a
            description baked into the underlying suite (LIBERO, MetaWorld).
        max_steps: Episode budget. Adapters may clip to scene-internal limits.
            ``None`` means unset; ``BenchmarkScene`` enforces a concrete value
            via its model validator.
        success_key: Key inside ``info`` returned by ``env.step()`` whose
            truthy value marks task success. ``None`` means unset;
            ``BenchmarkScene`` enforces a concrete value via its model
            validator (required for paper-comparison benchmarks).
        metadata: Free-form per-task notes (paper reference, dataset split, …).

    Example:
        >>> t = TaskSpec(
        ...     id="libero_spatial/task_0",
        ...     scene_id="libero_spatial",
        ...     instruction="pick up the black bowl",
        ...     max_steps=200,
        ...     success_key="is_success",
        ... )
        >>> t.max_steps
        200
        >>> t.success_key
        'is_success'
        >>> TaskSpec(id="libero_spatial/task_0", scene_id="libero_spatial").max_steps is None
        True
    """

    model_config = ConfigDict(extra="forbid")

    id: str
    scene_id: str
    instruction: str = ""
    max_steps: int | None = Field(default=None, gt=0)
    success_key: str | None = None
    metadata: dict[str, object] = Field(default_factory=dict)


class VLASpec(BaseModel):
    """A VLA / policy declaration — the BRAIN driving the robot.

    Lightweight pointer to a policy: either an installed rSkill (referenced
    by manifest name) or a raw HF Hub repo. The eval registry resolves this
    to a runtime adapter that returns ``Action`` objects.

    Attributes:
        id: Adapter id in the eval registry, e.g. ``"smolvla"``, ``"pi05"``,
            ``"xvla"``, ``"random"``, ``"zero"``. Picks the loader.
        weights_uri: Where to fetch weights from. Pass a bare rSkill
            reference: a name (``smolvla-libero``), a path (``rskills/smolvla-libero``),
            or a bare HF repo ID (``OpenRAL/rskill-smolvla-franka_panda-libero_spatial``). The
            ``openral_sim.SimRunner`` requires a locally-resolvable
            reference — raw ``"hf://"`` URIs are rejected. Other URI shapes
            (e.g. ``"mock://"``) are still parsed by the schema so unit tests
            of the eval registries can run without an rSkill, but they will
            fail-fast if used with the runner.
        device: Torch device override. ``"auto"`` picks ``cuda:0`` if
            available, otherwise ``cpu``.
        quantization: Optional quantization override for this run.
        deterministic: When True, set ``torch.use_deterministic_algorithms``
            and disable cuDNN benchmarking.
        extra: Adapter-specific options, e.g. ``{"chunk_size": 16}``.

    Example:
        >>> v = VLASpec(id="smolvla", weights_uri="rskills/smolvla-libero")
        >>> v.device
        'auto'
    """

    model_config = ConfigDict(extra="forbid")

    id: str
    weights_uri: str
    device: str = "auto"
    quantization: QuantizationConfig | None = None
    deterministic: bool = False
    extra: dict[str, object] = Field(default_factory=dict)


class SimEnvironment(BaseModel):
    """A full sim configuration: the swappable (robot x scene x task x VLA) tuple.

    The composed runtime form of a ``SimScene`` plus an
    ``RSkillManifest``. ``openral_sim``'s CLI builds it; adapters
    consume it. Not loaded from YAML directly — ``from_yaml`` raises.

    Attributes:
        robot_id: ID into the eval ``ROBOTS`` registry. Matches a robot's
            ``RobotDescription.name`` or an embodiment shortcut (e.g.
            ``"so100_follower"``, ``"franka_panda"``).
        scene: Scene the robot acts in.
        task: Task to evaluate. ``task.scene_id`` MUST equal ``scene.id``.
        vla: Policy that drives the robot.
        base_pose: Optional per-episode mounting pose for the robot in the
            scene's world frame. ``None`` means "use the scene adapter's
            default" (e.g. an URDF's identity placement). Only honoured by
            **free-axis** scene adapters; setting it on a scene that
            registers with a ``fixed_robot=`` constraint (LIBERO,
            MetaWorld, RoboCasa, PushT, ALOHA) is rejected at CLI
            compose-time. The pose's ``frame_id`` is expected to be
            ``"world"``; adapters anchor on the robot's
            ``RobotDescription.base_frame``.
        seed: Global random seed (env reset, action sampling, torch RNG).
        n_episodes: Number of episodes to run.  ``1`` for a smoketest;
            ≥ 50 for an honest single-task success rate.
        record_video: Whether to ask the runner to record video frames.
        save_dir: Optional directory to write artefacts (video, traces, json
            summary). ``None`` means "discard outputs".
        metadata: Free-form notes (commit SHA, run owner, etc.).
        robot_unit: The scene's ``robot_unit`` (``DeployScene.robot_unit``): the
            ``robots/<robot_id>/units/<unit>.yaml`` overlay whose calibrated sensors the
            sim renders. ``$OPENRAL_ROBOT_UNIT`` overrides it, as on a deploy.

    Example:
        >>> env = SimEnvironment(
        ...     robot_id="franka_panda",
        ...     scene=SceneSpec(id="libero_spatial"),
        ...     task=TaskSpec(
        ...         id="libero_spatial/task_0",
        ...         scene_id="libero_spatial",
        ...         instruction="pick up the cube",
        ...     ),
        ...     vla=VLASpec(id="smolvla", weights_uri="hf://lerobot/smolvla_libero"),
        ... )
        >>> env.task.scene_id == env.scene.id
        True
    """

    model_config = ConfigDict(extra="forbid")

    robot_id: str
    scene: SceneSpec
    task: TaskSpec
    vla: VLASpec
    base_pose: Pose6D | None = None
    seed: int = 0
    n_episodes: int = Field(default=1, gt=0)
    record_video: bool = False
    save_dir: str | None = None
    metadata: dict[str, object] = Field(default_factory=dict)
    robot_unit: str | None = None

    def model_post_init(self, _context: object) -> None:
        """Cross-field validation: task.scene_id must match scene.id."""
        if self.task.scene_id != self.scene.id:
            raise ValueError(
                f"SimEnvironment.task.scene_id ({self.task.scene_id!r}) does not "
                f"match scene.id ({self.scene.id!r}); a task can only run in its "
                f"declared scene."
            )


class BenchmarkMetadata(BaseModel):
    """Provenance block required on every BenchmarkScene.

    ``paper`` / ``honest_scope`` are the published-protocol citation +
    a one-sentence "what this eval actually measured" statement.

    ``display_name`` / ``simulator`` are optional paper-comparison
    labels that surface into ``RSkillEvalResult.benchmark``
    when present — ``display_name`` becomes ``benchmark.name`` and
    ``simulator`` becomes ``benchmark.simulator``. Before the scene-hierarchy
    convergence these lived in a free-form dict on the deleted ``BenchmarkSpec``; moving
    them per-scene keeps them with their provenance and lets the
    aggregator emit identical JSON whether driven by ``run_benchmark``
    (suite) or ``run_benchmark_scene`` (single scene).
    """

    model_config = ConfigDict(extra="forbid")

    paper: str
    honest_scope: str
    display_name: str | None = None
    simulator: str | None = None


class LaunchInclude(BaseModel):
    """A vendor ROS 2 launch file a deploy has to bring up alongside the graph.

    Some sensors are not opened by OpenRAL at all — they are published by the
    vendor's own driver, and the scene's ``SensorDeployBinding`` merely
    *subscribes* to what that driver puts on the bus (``backend:
    ros2_image``). The binding names the topic but not who publishes it, so
    until this existed an operator had to start the driver by hand in a second
    terminal and every camera fed that way was silently empty when they forgot.

    Same shape as the HAL's ``real_bringup.launch.py`` convention, but declared
    as data rather than by file name: a driver needs *arguments* (which camera
    model, which override YAML), and those are host-specific — which is exactly
    what a ``DeployScene`` is for.

    Resolved through ``FindPackageShare``, so the launch comes from the sourced
    overlay like any other vendor package, and a missing package fails loudly at
    launch-parse time rather than leaving a topic quietly unpublished.

    Attributes:
        package: ROS 2 package providing the launch file.
        launch_file: File name inside that package's ``launch/`` directory.
        args: Launch arguments, forwarded verbatim. Values are strings because
            that is what ``ros2 launch`` takes; ``"true"``/``"false"`` for
            booleans.

    Example:
        >>> LaunchInclude(package="zed_wrapper", launch_file="zed_camera.launch.py").args
        {}
    """

    model_config = ConfigDict(extra="forbid")

    package: str
    launch_file: str
    args: dict[str, str] = Field(default_factory=dict)


class VisionAttachmentRuntime(BaseModel):
    """The real-hardware vision attachment leg of a deploy (``DeployRuntime.vision_attachment``).

    When ``enabled``, ``openral deploy`` launches the SAM 2.1 segmenter lifecycle node
    (``openral_perception_ros`` ``segmenter_node``) and turns on the HAL's vision
    attachment-evidence bridge (the ``vision_attachment_*`` HAL parameters), which publishes
    the grasped payload on ``/openral/attachment_state``.

    **Coupling rule:** on real hardware the leg ALWAYS turns the safety kernel's attached-payload
    check on with it (``attached_collision_enabled``, 1000 ms deadline), never the leg alone: the
    payload is checked as attached geometry only by the kernel. The leg's payload is
    geometry-only, so the octomap bridge never clears it from the map (it clears only a #418
    ``tracked_object`` binding, by identity) and it stays a mapped obstacle the kernel may stop
    on (fail closed).

    Default off. Turning it on for a real cell is a Safety-WG decision (hazard log): the
    grasp trigger is the gripper's *position* stalling short of a close command (the OpenArm
    gripper reports no effort), its thresholds the manifest's robot-type constants
    (``JointSpec.closure_calibration``) derived from teleop data, not per cell.

    Attributes:
        enabled: Bring the leg up. Requires all four topics below.
        camera: Manifest sensor name the segmenter and the bridge use (e.g. ``head_zed``).
        rgb_topic: The camera driver's RGB ``Image`` topic the segmenter caches.
        rgb_camera_info_topic: The driver's ``CameraInfo`` for that RGB stream.
        depth_topic: The driver's metric depth ``Image`` the bridge back-projects.
        depth_camera_info_topic: The driver's ``CameraInfo`` for the depth stream.
        segmenter_manifest: ``kind: segmenter`` rSkill manifest (repo- or scene-relative
            ``.yaml`` path, or an ``rskills/`` alias such as ``sam3-grasped-object-mask``).
        device: Segmenter torch device (``auto`` / ``cuda`` / ``cpu``).
        deadline_s: How long the bridge waits for one segmenter reply.
        evidence_timeout_s: How old the newest joint-state sample carrying a jaw position for
            every gripper may be before the attachment heartbeat stops (HAL param
            ``vision_attachment_evidence_timeout_s``).
        tf_frames: ``{manifest link: TF frame}`` renames where the live TF tree's frame names
            differ from the manifest's links.
        grasp_target_enabled: Run the pre-grasp target producer on the bridge (HAL param
            ``vision_attachment_grasp_target_enabled``): it measures the region the kernel's
            grasp-target exemption arms with, so ``deploy run`` refuses
            ``DeployRuntime.grasp_allowance_enabled`` without it. Default off.
        grasp_target_approach_m: Approach-armed grasp target (HAL param
            ``vision_attachment_grasp_target_approach_m``; needs ``grasp_target_enabled``):
            with no named target, a hand whose TCP comes within this many metres of
            occupied voxels arms a one-hand declaration measured around its jaws, and
            the rSkill runner arms a goal-scope declaration for every goal so the
            policy, not the reasoner, picks what to grasp. ``None`` = off (default).
            Calibration point; at most ``GraspDeclaration.MAX_HALF_EXTENT_M``.
        grasp_target_premeasure: Pre-measure every object instance near a hand (or in a
            named search box) from head-camera segmentation before any hand arms, each
            camera box confirmed by the voxel map, and arm the region from the tracked
            instance nearest the hand on the arming tick (HAL param
            ``vision_attachment_grasp_target_premeasure``; needs ``grasp_target_enabled``),
            so the region exists before contact without the policy pausing for an
            unoccluded view. Source order: camera instance first, the map confirms it and
            holds it while the declared hand occludes it
            (``docs/reference/object-primitives-design.md``, issue #349). Prototype;
            default off.
        grasp_target_margin_m: How far the grasp target is bloated, metres (HAL param
            ``vision_attachment_grasp_target_margin_m``; design note §2.1 "Grasp-target
            margin"). Before the handover the region the kernel exempts for the declared
            finger links is the measured target grown by this margin on every face,
            **downward too** — the finger links may press up to this far into the support
            under the target (and into anything else within it) without a stop. From the
            handover on, the attached payload — the target lowered onto the measured support
            top and grown by it on the four sides and the top, never down — is also the
            region the kernel latches and keeps exempting the finger links over until the
            payload leaves it, carried with the hand and checked against the environment.
            The producer's own gates keep the measured region. Default ``0.0`` (no bloat,
            the safer side): a scene that wants the wider exemption names it (the real
            OpenArm cell's 20 mm octomap needs ``>= 0.03`` to cover the support layer,
            design note §2.1). In ``[0, MAX_GRASP_TARGET_MARGIN_M]`` (0.05 m); the margin,
            not the measurement, shrinks when a bloated box would exceed the declaration's
            caps (logged). Calibration point, task-dependent; a Safety-WG setting (hazard
            row HZ-0115-32).
        place_target_enabled: Run the real place producer (HAL param
            ``vision_attachment_place_target_enabled``): while a payload is held it
            measures the support surface directly under it from the voxel map, arms a
            place region for it and attests the map-support proximity witness. No place
            target needs naming. Default off.
        release_timeout_s: How long the bridge's release window waits for the payload to
            clear the jaws (HAL param ``vision_attachment_release_timeout_s``). Calibration
            point. The window's grid age and clearance are not scene knobs: the deploy
            launch derives them from the kernel's voxel deadline, world margin and octree
            resolution.

    Example:
        >>> VisionAttachmentRuntime(camera="head_zed").enabled
        False
    """

    #: Ceiling on ``grasp_target_margin_m`` (Safety-WG bound, HZ-0115-32).
    MAX_GRASP_TARGET_MARGIN_M: ClassVar[float] = 0.05
    #: The margin a deploy scene gets when it names none: no bloat (CLAUDE.md §6, safer
    #: by default); a scene names its margin (the user's 2-3 cm choice) explicitly.
    DEFAULT_GRASP_TARGET_MARGIN_M: ClassVar[float] = 0.0

    model_config = ConfigDict(extra="forbid")

    enabled: bool = False
    camera: str = Field(min_length=1)
    rgb_topic: str | None = None
    rgb_camera_info_topic: str | None = None
    depth_topic: str | None = None
    depth_camera_info_topic: str | None = None
    segmenter_manifest: str = "rskills/rskill-sam2_1-any-grasped_object_mask/rskill.yaml"
    device: str = "auto"
    deadline_s: float = Field(default=0.25, gt=0)
    evidence_timeout_s: float = Field(default=0.5, gt=0)
    tf_frames: dict[str, str] = Field(default_factory=dict)
    grasp_target_enabled: bool = False
    grasp_target_approach_m: float | None = Field(
        default=None, gt=0, le=GraspDeclaration.MAX_HALF_EXTENT_M
    )
    grasp_target_margin_m: float = Field(
        default=DEFAULT_GRASP_TARGET_MARGIN_M, ge=0.0, le=MAX_GRASP_TARGET_MARGIN_M
    )
    grasp_target_premeasure: bool = False
    place_target_enabled: bool = False
    release_timeout_s: float = Field(default=3.0, gt=0)

    @model_validator(mode="after")
    def _require_driver_topics(self) -> Self:
        # Every topic comes from the driver: on real hardware the manifest's nominal
        # intrinsics must never be projected (Thor 2026-10-02: driver fx 1498 vs nominal 960).
        if self.enabled:
            missing = [
                name
                for name in (
                    "rgb_topic",
                    "rgb_camera_info_topic",
                    "depth_topic",
                    "depth_camera_info_topic",
                )
                if not getattr(self, name)
            ]
            if missing:
                raise ValueError(
                    f"vision_attachment.enabled requires {', '.join(missing)}: the leg projects "
                    "only through the driver's own topics and CameraInfo, never the manifest's "
                    "nominal intrinsics"
                )
        if self.grasp_target_approach_m is not None and not self.grasp_target_enabled:
            raise ValueError(
                "vision_attachment.grasp_target_approach_m needs grasp_target_enabled: the "
                "approach-armed target is measured by the grasp-target producer"
            )
        if self.grasp_target_premeasure and not self.grasp_target_enabled:
            raise ValueError(
                "vision_attachment.grasp_target_premeasure needs grasp_target_enabled: the "
                "instances are pre-measured by the grasp-target producer"
            )
        return self


class StaticBox(BaseModel):
    """One declared static fixture as an oriented box in the robot's ``base_frame``.

    Example:
        >>> StaticBox(
        ...     source="/World/Cell/LeftWall",
        ...     xyz=(0.3, 0.55, 0.08),
        ...     half_extents=(0.675, 0.018, 0.82),
        ... ).kind
        'box'
    """

    model_config = ConfigDict(extra="forbid")

    #: How far ``quat_xyzw``'s norm may sit from 1 (an exported rotation, rounded).
    UNIT_QUAT_TOL: ClassVar[float] = 0.1

    kind: Literal["box"] = "box"
    source: str = ""
    xyz: tuple[float, float, float]
    quat_xyzw: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0)
    half_extents: tuple[float, float, float]

    @model_validator(mode="after")
    def _validate_box(self) -> Self:
        if not all(math.isfinite(v) for v in (*self.xyz, *self.quat_xyzw, *self.half_extents)):
            raise ValueError("StaticBox values must be finite.")
        if any(h < 0.0 for h in self.half_extents):
            raise ValueError(f"StaticBox half_extents must be >= 0, got {self.half_extents}.")
        if abs(math.sqrt(sum(q * q for q in self.quat_xyzw)) - 1.0) > self.UNIT_QUAT_TOL:
            raise ValueError(f"StaticBox quat_xyzw must be a unit quaternion: {self.quat_xyzw}.")
        return self


class StaticMesh(BaseModel):
    """One declared static fixture as a triangle mesh in the robot's ``base_frame``.

    ``file`` is an ``.npz`` with ``vertices`` (N, 3) metres and ``triangles`` (M, 3)
    indices, relative to the ``StaticGeometry`` YAML that lists it. ``xyz`` /
    ``quat_xyzw`` place the mesh's own frame in the geometry's frame (default: the same
    frame), so one mesh file serves every copy of a fixture (each rack of an aisle).

    Example:
        >>> StaticMesh(source="/World/OMAR/Rack", file="Rack.npz").kind
        'mesh'
    """

    model_config = ConfigDict(extra="forbid")

    kind: Literal["mesh"] = "mesh"
    source: str = ""
    file: str = Field(min_length=1)
    triangles: int | None = Field(default=None, ge=0)
    xyz: tuple[float, float, float] = (0.0, 0.0, 0.0)
    quat_xyzw: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0)

    @model_validator(mode="after")
    def _validate_pose(self) -> Self:
        if not all(math.isfinite(v) for v in (*self.xyz, *self.quat_xyzw)):
            raise ValueError("StaticMesh pose values must be finite.")
        if abs(math.sqrt(sum(q * q for q in self.quat_xyzw)) - 1.0) > StaticBox.UNIT_QUAT_TOL:
            raise ValueError(f"StaticMesh quat_xyzw must be a unit quaternion: {self.quat_xyzw}.")
        return self


class StaticGeometry(BaseModel):
    """A cell's declared static geometry (``DeployRuntime.static_geometry_file``).

    Example:
        >>> g = StaticGeometry.model_validate(
        ...     {
        ...         "static_geometry": [
        ...             {"kind": "box", "xyz": [0.9, 0.0, 0.1], "half_extents": [0.02, 0.55, 0.8]},
        ...             {"kind": "mesh", "file": "Rack.npz"},
        ...         ]
        ...     }
        ... )
        >>> " ".join(e.kind for e in g.static_geometry)
        'box mesh'
    """

    model_config = ConfigDict(extra="forbid")

    static_geometry: list[Annotated[StaticBox | StaticMesh, Field(discriminator="kind")]] = Field(
        default_factory=list
    )


_USD_LOCAL_POSE_MAX_OFFSET_M = 100.0
_USD_OBJECT_SHAPE_MAX_DIMENSION_M = 2.0
_USD_WORKSPACE_MAX_HALF_EXTENT_M = 5.0


class USDLocalPose(BaseModel):
    """Authored transform in a USD object-local or stage frame."""

    model_config = ConfigDict(extra="forbid")

    xyz_m: tuple[float, float, float] = (0.0, 0.0, 0.0)
    quat_xyzw: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0)

    @model_validator(mode="after")
    def _finite_and_bounded(self) -> Self:
        if any(not math.isfinite(v) or abs(v) > _USD_LOCAL_POSE_MAX_OFFSET_M for v in self.xyz_m):
            raise ValueError("USD local pose xyz_m must be finite and within 100 m")
        if any(not math.isfinite(v) for v in self.quat_xyzw):
            raise ValueError("USD local pose quaternion must be finite")
        norm = math.sqrt(sum(v * v for v in self.quat_xyzw))
        if not math.isclose(norm, 1.0, rel_tol=0.0, abs_tol=1e-5):
            raise ValueError("USD local pose quaternion must be normalized")
        return self


class USDObjectPrimitive(BaseModel):
    """Authored analytic solid in an object's local frame; never read from live xforms."""

    model_config = ConfigDict(extra="forbid")

    shape: CollisionShape
    dimension_semantics: Literal["nominal", "maximum"]
    pose_in_object: USDLocalPose = Field(default_factory=USDLocalPose)

    @model_validator(mode="after")
    def _dimensions_are_bounded(self) -> Self:
        shape = self.shape
        dimensions = (
            (shape.radius_m,)
            if isinstance(shape, SphereShape)
            else (shape.radius_m, shape.length_m)
            if isinstance(shape, CapsuleShape)
            else shape.half_extents_m
        )
        if any(not math.isfinite(v) or v > _USD_OBJECT_SHAPE_MAX_DIMENSION_M for v in dimensions):
            raise ValueError("USD declared shape dimensions must be finite and <= 2 m")
        return self


class USDDeclaredObject(BaseModel):
    """Catalog identity and optional object-local authored shape for one USD prim."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(pattern=r"^[A-Za-z_][A-Za-z0-9_]*$")
    prim_path: str = Field(pattern=r"^/(?:[A-Za-z_][A-Za-z0-9_]*/)*[A-Za-z_][A-Za-z0-9_]*$")
    label: str = Field(min_length=1, max_length=128)
    shape: USDObjectPrimitive | None = None
    workspace_ids: tuple[str, ...] = Field(default=(), max_length=16)

    @field_validator("workspace_ids")
    @classmethod
    def _workspace_ids_are_names(cls, values: tuple[str, ...]) -> tuple[str, ...]:
        if any(not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", value) for value in values):
            raise ValueError("USD object workspace_ids must be identifier names")
        return values

    @field_validator("label")
    @classmethod
    def _label_is_not_blank(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("USD object label must not be blank")
        return value


class USDDeclaredWorkspace(BaseModel):
    """Authored box workspace in the catalog's named USD stage frame."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(pattern=r"^[A-Za-z_][A-Za-z0-9_]*$")
    prim_path: str = Field(pattern=r"^/(?:[A-Za-z_][A-Za-z0-9_]*/)*[A-Za-z_][A-Za-z0-9_]*$")
    role: Literal["search", "workspace"]
    location: Literal["fixed", "movable"]
    shape: BoxShape
    pose_in_stage: USDLocalPose = Field(default_factory=USDLocalPose)

    @model_validator(mode="after")
    def _dimensions_are_bounded(self) -> Self:
        if any(
            not math.isfinite(v) or v > _USD_WORKSPACE_MAX_HALF_EXTENT_M
            for v in self.shape.half_extents_m
        ):
            raise ValueError("USD workspace half-extents must be finite and <= 5 m")
        return self


class CatalogMeasurementCalibration(BaseModel):
    """Externally established error bound for attributed object surface measurements.

    The bound must cover depth, extrinsics and point attribution/outliers. Declaring
    it is not calibration proof; the referenced calibration must exist independently.
    No defaults establish a physical bound, sensor support or freshness policy.
    """

    model_config = ConfigDict(extra="forbid")

    point_error_bound_m: float = Field(ge=0.0, allow_inf_nan=False)
    calibration_reference: str = Field(min_length=1, max_length=256)
    sensor_ids: tuple[str, ...] = Field(min_length=1, max_length=32)
    max_age_s: float = Field(gt=0.0, allow_inf_nan=False)

    @field_validator("calibration_reference")
    @classmethod
    def _nonblank_reference(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("calibration_reference must not be blank")
        return value

    @field_validator("sensor_ids")
    @classmethod
    def _unique_sensor_ids(cls, values: tuple[str, ...]) -> tuple[str, ...]:
        if any(
            not value or value != value.strip() or len(value) > 128  # noqa: PLR2004 # reason: sensor ID wire bound
            for value in values
        ):
            raise ValueError("sensor_ids must be nonblank bounded identifiers")
        if len(set(values)) != len(values):
            raise ValueError("sensor_ids must be unique")
        return values


class USDObjectCatalog(BaseModel):
    """Validated OpenRAL records read from external USD customData."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1]
    source_revision: str = Field(min_length=1, max_length=128)
    units: Literal["m"]
    stage_frame_id: str = Field(min_length=1, max_length=128)
    measurement_calibration: CatalogMeasurementCalibration | None = None
    objects: tuple[USDDeclaredObject, ...] = Field(default=(), max_length=512)
    workspaces: tuple[USDDeclaredWorkspace, ...] = Field(default=(), max_length=64)

    @field_validator("source_revision", "stage_frame_id")
    @classmethod
    def _nonblank_metadata(cls, value: str) -> str:
        value = value.strip()
        if not value or any(char.isspace() for char in value):
            raise ValueError("USD source_revision and stage_frame_id must be nonblank tokens")
        return value

    @model_validator(mode="after")
    def _references_are_unique_and_resolved(self) -> Self:
        names = [obj.name for obj in self.objects] + [
            workspace.name for workspace in self.workspaces
        ]
        prims = [obj.prim_path for obj in self.objects] + [
            workspace.prim_path for workspace in self.workspaces
        ]
        if len(names) != len(set(names)) or len(prims) != len(set(prims)):
            raise ValueError("USD catalog names and prim paths must be unique")
        if not self.objects and not self.workspaces:
            raise ValueError("USD catalog must declare at least one object or workspace")
        workspace_names = {workspace.name for workspace in self.workspaces}
        for obj in self.objects:
            unknown = set(obj.workspace_ids) - workspace_names
            if unknown:
                raise ValueError(
                    f"USD object {obj.name!r} references unknown workspaces {sorted(unknown)}"
                )
            if len(obj.workspace_ids) != len(set(obj.workspace_ids)):
                raise ValueError(f"USD object {obj.name!r} repeats a workspace id")
        return self


class USDObjectCatalogRef(BaseModel):
    """External USD source, reader configuration, and catalog metadata."""

    model_config = ConfigDict(extra="forbid")

    usd: str | None = Field(default=None, min_length=1, max_length=2_048)
    prim_path: str = "/"
    expected_revision: str = Field(min_length=1, max_length=128)
    reader_python: str | None = Field(default=None, min_length=1, max_length=2_048)

    @field_validator("usd")
    @classmethod
    def _source_is_nonblank(cls, value: str | None) -> str | None:
        if value is None:
            return None
        value = value.strip()
        if not value:
            raise ValueError("USD source path must not be blank")
        return value

    @field_validator("expected_revision")
    @classmethod
    def _expected_revision_is_token(cls, value: str) -> str:
        value = value.strip()
        if not value or any(char.isspace() for char in value):
            raise ValueError("USD expected_revision must be a nonblank token")
        return value

    @field_validator("prim_path")
    @classmethod
    def _prim_path_is_absolute(cls, value: str) -> str:
        if value != "/" and not re.fullmatch(
            r"/(?:[A-Za-z_][A-Za-z0-9_]*/)*[A-Za-z_][A-Za-z0-9_]*", value
        ):
            raise ValueError("USD catalog prim_path must be / or an absolute prim path")
        return value

    @field_validator("reader_python")
    @classmethod
    def _reader_python_is_absolute(cls, value: str | None) -> str | None:
        if value is not None and not Path(value).is_absolute():
            raise ValueError("USD catalog reader_python must be an absolute executable path")
        return value


class SurfaceFreeSpaceCalibration(BaseModel):
    """External sensor/pose error bounds required to retire observed surface cells.

    The reference identifies independently established calibration evidence; this
    configuration does not establish that evidence or authorize world-map clearing.
    """

    model_config = ConfigDict(extra="forbid")

    calibration_ref: str = Field(min_length=1, max_length=256)
    sensor_ids: tuple[Annotated[str, Field(min_length=1, max_length=128)], ...] = Field(
        min_length=1, max_length=16
    )
    depth_error_m: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    pose_error_m: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    pixel_error: int = Field(ge=0, le=64)
    max_age_s: float = Field(gt=0.0, le=600.0, allow_inf_nan=False)

    @model_validator(mode="after")
    def _calibration_tokens(self) -> Self:
        if not self.calibration_ref.strip():
            raise ValueError("free-space calibration_ref must not be blank")
        if any(not name.strip() or name != name.strip() for name in self.sensor_ids):
            raise ValueError("free-space sensor_ids must be nonblank sensor identifiers")
        if len(set(self.sensor_ids)) != len(self.sensor_ids):
            raise ValueError("free-space sensor_ids must be unique")
        return self


class ObjectSurfaceModelConfig(BaseModel):
    """Resource and convergence bounds for observation-only object surface registration."""

    model_config = ConfigDict(extra="forbid")

    voxel_m: float = Field(gt=0.0, le=0.10, allow_inf_nan=False)
    max_points: int = Field(ge=4, le=8_192)
    max_voxels: int = Field(ge=4, le=8_192)
    max_iterations: int = Field(ge=1, le=100)
    max_correspondence_m: float = Field(gt=0.0, le=1.0, allow_inf_nan=False)
    max_rmse_m: float = Field(gt=0.0, le=1.0, allow_inf_nan=False)
    min_overlap: float = Field(gt=0.0, le=1.0, allow_inf_nan=False)
    free_space_calibration: SurfaceFreeSpaceCalibration | None = None

    @model_validator(mode="after")
    def _registration_bounds_are_consistent(self) -> Self:
        if self.max_correspondence_m < self.voxel_m:
            raise ValueError("max_correspondence_m must be >= voxel_m")
        if self.max_rmse_m > self.max_correspondence_m:
            raise ValueError("max_rmse_m must be <= max_correspondence_m")
        return self


class DeployRuntime(BaseModel):
    """Committed deploy-posture toggles for a workcell scene.

    Every runtime leg ``openral deploy sim`` / ``deploy run`` can bring up is
    declared here so a committed ``DeployScene`` pins its posture
    explicitly instead of relying on per-invocation CLI flags. Precedence is
    ``CLI flag > scene runtime > auto`` — an explicit CLI flag always wins,
    and ``None`` means "auto" (the manifest-derived / built-in default the CLI
    documents for that flag: SLAM from ``capabilities.has_lidar``/vision-SLAM,
    Nav2 tracks SLAM, octomap from a depth SensorSpec, detector on,
    kernel-check on, reward monitor / critic off).

    Host-operational knobs (dashboard, foxglove, ports, dataset recording,
    ``--initial-task``, ``--dry-run``) stay CLI-only — they describe the
    invocation, not the workcell.

    Relative ``*_manifest`` / ``object_detector_onnx`` paths that exist next
    to the scene YAML are resolved against the scene's directory; otherwise
    the value is passed through verbatim (repo-relative default / alias).
    """

    model_config = ConfigDict(extra="forbid")

    enable_reasoner: bool | None = None
    enable_slam: bool | None = None
    enable_nav2: bool | None = None
    enable_octomap: bool | None = None
    """The octomap world-collision leg (``octomap_server`` -> ``/openral/world_voxels``).
    ``None`` = auto: on when the deploy has a cloud to map (``deploy_cloud_topic``: a
    pinned ``octomap_cloud_topic``, ``estimated_depth_camera``'s cloud, the sim bridge's
    depth camera) or, on real hardware, any depth / point-cloud sensor; an RGB camera alone
    never auto-enables it. ``true`` with no such cloud and no ``estimated_depth_camera``
    estimates depth from the one RGB camera that qualifies
    (``openral_core.depth_extrinsic.auto_estimated_depth_camera``; refused when none or
    several do). ``false`` = off."""
    enable_octomap_kernel_check: bool | None = None
    octomap_cloud_topic: str | None = None
    """The ``PointCloud2`` topic ``octomap_server`` consumes as ``cloud_in``,
    i.e. what the world map is actually built from (``deploy_cloud_topic``).
    ``None`` under ``deploy sim`` = ``/openral/cameras/<name>/points`` of the
    manifest's one depth sensor with intrinsics, which the **sim** sensor bridge
    back-projects; a manifest with several must pin the one to map.

    On real hardware nothing in-tree publishes a cloud, so ``deploy run`` refuses
    to start octomap (enabled explicitly or auto-enabled by a depth / point-cloud
    sensor) until this names what the driver already publishes: ``zed_wrapper``
    emits ``/<name>/point_cloud/cloud_registered``, RealSense
    ``/camera/depth/color/points``. Set ``enable_octomap: false`` to run without
    the world map. A pin outside ``/openral/cameras/`` on a ``deploy sim`` twin is
    a real driver, so the twin runs on host wall time (see ``clock_origin``)."""
    clock_origin: Literal["host_wall", "simulation"] | None = None
    """Pin the graph's clock authority instead of deriving it. ``None`` (auto) =
    host wall time for ``deploy run``; for ``deploy sim``, the simulator's clock
    whenever the backend exposes one (every bare MuJoCo twin does), unless
    ``octomap_cloud_topic`` names a real driver's cloud (outside
    ``/openral/cameras/``), which selects ``host_wall``.

    A real ZED or RealSense driver stamps on wall-clock. Under the simulated clock
    ``octomap_server`` (``use_sim_time``) sits near t=0, treats every
    wall-stamped cloud as from the future and drops it, so the map and
    ``/openral/world_voxels`` stay empty while every node reports healthy.

    ``simulation`` is refused for ``deploy run`` (a real robot has no sim clock),
    for a sim backend that exposes no clock, and together with a real driver's
    ``octomap_cloud_topic``."""
    world_voxel_deadline_s: float = Field(default=1.0, gt=0, json_schema_extra={"maximum": 2.0})
    """How long the safety kernel trusts the last ``/openral/world_voxels`` grid
    (its ``world_voxel_deadline_ms``); past it every chunk drops with
    ``DROP_VOXEL_UNAVAILABLE``. It must exceed the octomap source's
    insert-to-publish gap on this rig (cloud period plus octomap's insert time),
    with margin: 1.0 s tolerates octomap down to about 1 Hz. A slower source
    (a 1 Hz scanning lidar, a CPU-only host inserting dense clouds) needs a
    longer deadline or the robot never moves; that is fail-closed, not unsafe.

    Hard cap 2.0 s (2x the pre-2026-09-25 value), refused at load: past it the
    kernel would keep checking chunks against a map that old. A source that
    cannot keep octomap under it is not a world-voxel source. The kernel and the
    octomap bridge (``max_octree_age_s``) refuse it themselves too, so a node
    launched without this schema cannot run looser."""
    max_octree_age_s: float | None = Field(default=None, gt=0)
    """How long the octomap bridge republishes the last octree it received.
    ``None`` = equal to ``world_voxel_deadline_s``. Must not exceed it, so the
    kernel, not the bridge, fails closed on a silent camera: worst case from the
    last inserted cloud to the drop is this plus the deadline (hazard log Entry 033)."""
    world_voxel_data_age_budget_s: float = Field(
        default=1.5, gt=0, json_schema_extra={"maximum": 3.0}
    )
    """How old the sensor data behind a voxel grid may be when the safety kernel
    checks a chunk against it (its ``world_voxel_data_age_budget_ms``), measured
    from the grid's ``source_stamp``: the capture stamp of the newest cloud in
    the octree. Past it, or with no source stamp, the chunk drops as
    ``DROP_VOXEL_UNAVAILABLE`` (``voxel_stale``), not latched (hazard log Entry
    034). The receipt deadline above cannot see pipeline latency; this can.

    The default is the Thor ZED-M measurement (mock hardware, 2026-09-24):
    capture-to-kernel age p50 227 ms, p99 ~1.0 s, max 1.09 s, so 1.5 s clears
    the tail with headroom. Measure your own rig and declare its value: set
    below the rig's latency tail the robot stops (fail closed), never moves
    unsafely. It is independent of ``world_voxel_deadline_s`` /
    ``max_octree_age_s``: those bound a silent source by receipt time, this
    bounds the world's age whatever the receipt time, so no ordering between
    them is required, and a smaller budget is only stricter.

    Hard cap 3.0 s (2x the pre-2026-09-25 value), refused at load: a larger
    budget would certify chunks against a world seconds old. The kernel refuses
    it at configure too, and its own default is this 1.5 s: there is no
    "off" while the world check is enabled."""
    robot_self_filter_padding_m: float = Field(
        default=0.02, ge=0, json_schema_extra={"maximum": 0.1}
    )
    """How far beyond the robot's collision primitives (and a held payload's) a
    real depth return still counts as the robot and is removed by
    ``openral_octomap_bridge``'s ``robot_self_filter`` before octomap inserts
    the cloud. Real camera path only; sim renders the robot transparent.

    0.02 m is measured AT REST on the OpenArm Thor and Orin cells (2026-09-25,
    ZED-M, arms at q = 0): the robot's own depth returns end 5-7.5 mm outside
    the kernel's link hulls. The tail with the arms moving is unmeasured
    (``scenes/deploy/openarm_real_world_voxels.yaml``). Derive it per rig from the
    camera's depth noise at working range, the camera extrinsic error, how far
    a link moves between the cloud's capture and the joint state used to pose
    it, and half a voxel. It is also
    the width of the blind shell around the arm: an obstacle that close to the
    robot is removed with it, so a larger value hides more of the world from
    the kernel's check (hazard log Entry 035). Too small leaves robot surface
    in the map, which stops the robot against itself (fail closed).

    Hard cap 0.10 m (2x the pre-2026-09-25 value), refused at load: a wider
    blind shell hides obstacles the arm can reach within one chunk. The
    self-filter node refuses it too (and a negative or non-finite value),
    forwarding nothing."""
    joint_states_topic: str | None = None
    """Explicit override for the ``sensor_msgs/JointState`` topic the deploy
    runtime's Python nodes (in-process world state + the runner's joint-state
    cache) ingest. The C++ safety kernel always keeps the full-rate
    ``/joint_states``.

    ``None`` (auto) derives it: on ``deploy run`` of a robot whose real HAL is
    ros2_control-drivable (OpenArm, Franka, UR, Sawyer), the HAL node's own
    rate-limited ``/<hal_node>/joint_states`` republish; otherwise
    ``/joint_states``. The broadcaster's full-rate stream (0.5-1 kHz) would
    wake the Python executor on every message and starve an in-process VLA of
    the GIL. See ``openral_hal.hal_joint_states_topic``."""
    enable_object_detector: bool | None = None
    object_detector_onnx: str | None = None
    object_detector_manifest: str | None = None
    object_detector_query: str | None = None
    object_detector_locators: list[str] | None = None
    enable_reward_monitor: bool | None = None
    reward_monitor_manifest: str | None = None
    reward_monitor_task: str | None = None
    reward_monitor_score_window_s: float | None = Field(default=None, gt=0.0)
    """Seconds of recent footage each reward heartbeat scores (the node's
    ``score_window_s``). ``None`` = the node default, 2 s, sized for an 8 GB card;
    the backend subsamples any window to its ``max_frames``."""
    enable_critic: bool | None = None
    enable_completion_check: bool | None = None
    """Hold the policy on a reward success (>= 0.6) or a release, ask the scene VLM whether
    the task is done, then end the goal as a success or resume it
    (``completion_check_node``). Needs the reward monitor, the critic leg and the scene VLM.
    ``None`` = off."""
    completion_check_judge: Literal["scene_vlm", "reasoner"] | None = None
    """Who answers the completion check: ``scene_vlm`` (default; needs the scene VLM) or
    ``reasoner`` (the reasoner's model, ``OPENRAL_REASONER_*`` env, on all cameras at once)."""
    enable_scene_vlm: bool | None = None
    """Bring up the scene-VLM query service so the reasoner is offered the
    read-only ``query_scene`` tool. ``None`` = off unless the CLI passes
    ``--enable-scene-vlm``. Backward-compatible addition: a scene that omits it
    behaves exactly as before."""
    scene_vlm_manifest: str | None = None
    """Path to the ``kind: "vlm"`` rSkill manifest backing ``query_scene``.
    Scene-relative like the other manifest paths. ``None`` defaults to the
    in-tree ``rskills/qwen35-4b-nf4``. Ignored unless ``enable_scene_vlm``."""
    spatial_memory_ingest: bool | None = None
    approach_skill_id: str | None = None
    preload_rskill_id: str | None = None
    """rSkill the skill_runner resolves and loads right after it activates, so
    the first ``execute_rskill`` goal finds it resident. The deadman watchdog
    opens its first-chunk window when a goal is accepted, so a multi-minute
    cold load of a large policy inside a goal is E-stopped — correctly.
    Loading before any goal exists keeps the watchdog exactly as strict.
    Goals are rejected while the preload is in flight
    (``rskill_runner.preload_done`` marks the end). Any resolvable id: an
    installed Hub repo id or an in-tree name."""
    preload_rskill_revision: str | None = None
    """Hub revision (branch, tag or commit) pinned for ``preload_rskill_id``.
    Part of the resident key ``(rskill_id, revision, prompt)``: it must equal
    the ``revision`` later goals send, or they evict the preloaded skill.
    ``None`` = the unpinned default revision. Ignored without
    ``preload_rskill_id``."""
    preload_prompt: str | None = None
    """Prompt the preload warms the policy with. The runner keeps a policy
    resident per ``(rskill_id, revision)`` and passes each goal's own prompt
    to it per step, so a goal with a different prompt reuses the preloaded
    policy. For a single-instruction finetune use the training string,
    verbatim."""
    slam_visual_impl: Literal["isaac_ros", "pycuvslam"] | None = None
    """Which cuVSLAM implementation the visual SLAM backend composes when
    ``slam_backend`` resolves to ``"visual"`` (``capabilities.has_vision_slam``,
    no lidar). Orthogonal to the backend choice: the backend is *what* sensing
    modality localises the robot (lidar vs camera), this is *which engine binary*
    the host has installed.

    * ``"isaac_ros"`` — the composable ``isaac_ros_visual_slam`` C++ node
      (``cuvslam.launch.py``). NITROS zero-copy + raw-image undistortion +
      mono/IMU/RGB-D modes, but needs the operator's full Isaac ROS apt stack.
    * ``"pycuvslam"`` — the same cuVSLAM engine run in-process from NVIDIA's
      PyCuVSLAM pip wheel (``pycuvslam.launch.py``); rectified stereo only, no
      apt stack. For sim hosts / GPU boxes without the Isaac ROS install.

    ``None`` = ``"isaac_ros"`` (the established default — do not silently pick
    ``pycuvslam`` just because the wheel is present; §1.4). Ignored unless the
    resolved backend is ``"visual"``."""
    slam_stereo_cameras: tuple[str, str] | None = None
    """The ``(left, right)`` camera *names* forming the rectified stereo rig the
    visual SLAM backend tracks, e.g. ``["left", "right"]`` or
    ``["front_left", "front_right"]``. Each name maps by the OpenRAL convention
    to ``/openral/cameras/<name>/image`` (+ ``/camera_info``); the launch
    forwards those topics to whichever visual impl is composed (Isaac ROS
    ``image_0/1_topic`` or PyCuVSLAM ``left/right_image_topic``). ``None`` =
    the impl's built-in ``left``/``right`` default. The two names must differ."""
    slam_mono_camera: str | None = None
    """The single camera *name* the visual SLAM backend tracks in **mono RGBD**
    mode — one RGB camera fused with the DA3 metric-depth provider for scale,
    the lidar-less path for robots without a stereo rig. When set, the launch
    points PyCuVSLAM at ``/openral/cameras/<name>/image`` (+ ``/camera_info``),
    auto-composes the depth provider (so cuVSLAM *and* nvblox get depth), and
    runs cuVSLAM's ``OdometryMode.RGBD``. ``pycuvslam``-only (the Isaac ROS
    impl has its own RGB-D wiring). Mutually exclusive with
    ``slam_stereo_cameras``; ``None`` = stereo/multi-camera."""
    slam_depth_sidecar_autostart: bool = True
    """Whether the deploy launch spawns the depth sidecar of the DA3-SMALL rSkill
    (``tools/depth_estimator_sidecar.py``, ZMQ port 5771) alongside the mono visual
    SLAM graph. Only meaningful when ``slam_mono_camera`` is set. ``False`` =
    the sidecar is operator-run / shared (e.g. one sidecar serving several
    deploys, or a dev venv via ``$OPENRAL_DA3_DEPTH_SIDECAR_VENV``). First
    autostart provisions the sidecar venv, which can take minutes; the depth
    provider retries until it answers."""
    estimated_depth_camera: str | None = None
    """An RGB camera (a manifest or scene sensor *name*) whose metric depth Depth
    Anything V3 estimates, so the world-collision map gets a cloud on a robot with no
    depth sensor (a ``top`` / context camera), in sim and on real hardware alike. The
    launch runs the depth provider on that camera with ``DA3METRIC-LARGE`` (its own
    sidecar, ZMQ port 5772): metric depth from the camera's own ``CameraInfo`` focal,
    published with that ``CameraInfo`` and back-projected to
    ``/openral/cameras/<name>/points``, which becomes ``octomap_server``'s input
    (``deploy_cloud_topic``); the robot self filter always runs on it (DA3 sees the arm).

    An ESTIMATE, not a measurement: it can misplace or miss surfaces (glass, low texture,
    far range), and it reaches the safety kernel's world voxels. The launch logs that at
    WARN. ``estimated_depth_rskill`` swaps the model (e.g. Depth Pro 2). Any RGB camera
    with ``intrinsics`` qualifies (top, context or wrist) once it is
    tied to the robot by a declared mount: ``parent_frame`` + ``static_transform_xyz_rpy``
    on it or on the sensor it ``shares_mount_with``; in sim, an ``*_optical_frame``
    camera the bridge places from the MJCF also does
    (``openral_core.depth_extrinsic.resolve_estimated_depth_camera``). A camera in
    ``world`` or on a bare robot link is refused. An estimate never replaces a
    measurement: the camera is REFUSED whenever the robot or the scene has any measured
    depth or point-cloud sensor (``SensorSpec.is_cloud_source``), in sim and on real
    hardware alike, with no override; the refusal names each such sensor and whether it
    is the robot's or the scene's. Map that sensor's cloud (``octomap_cloud_topic``)
    instead (Safety-WG, hazard HZ-0382-6). On ``deploy run`` that mount must be
    calibrated in ``units/<unit>.yaml`` like any cloud source's
    (``depth_extrinsic_problems``).
    Mutually exclusive with ``octomap_cloud_topic`` (which cloud is mapped must be one
    answer) and with ``slam_mono_camera`` naming the same camera (both would publish
    its depth topics). ``None`` = off, unless ``enable_octomap: true`` (explicit) has no
    other cloud (no pinned ``octomap_cloud_topic``, no measured depth sensor's): then the
    deploy picks the one RGB camera this accepts
    (``openral_core.depth_extrinsic.auto_estimated_depth_camera``), with a loud WARN, and
    refuses naming them when several qualify (set this to choose) or each camera's problems
    when none does. Backward-compatible addition."""
    estimated_depth_rskill: str | None = None
    """The ``kind: depth_estimator`` rSkill that estimates ``estimated_depth_camera``'s
    depth: a directory under ``rskills/`` or a path to its ``rskill.yaml``. ``None`` =
    ``rskill-da3metric_large-any-metric_depth`` (Depth Anything 3 metric, Apache-2.0).
    Its contract's ``output`` must be ``metric`` or ``canonical_focal``; a ``relative``
    model is refused by the depth provider. A non-commercial skill (Depth Pro 2,
    ``apple-amlr``) needs ``OPENRAL_ALLOW_NONCOMMERCIAL=1``. Only valid with
    ``estimated_depth_camera`` set, or with ``enable_octomap: true`` (the camera the deploy
    then picks, ``auto_estimated_depth_camera``). Backward-compatible addition."""
    vision_attachment: VisionAttachmentRuntime | None = None
    """The vision attachment leg (segmenter + the HAL's attachment-evidence bridge).
    ``None`` or ``enabled: false`` = not launched, and the graph is exactly as without
    it. Enabled on ``deploy run``, it always turns the kernel's attached check on too
    (see ``VisionAttachmentRuntime``). Backward-compatible addition."""
    grasp_allowance_enabled: bool = False
    """Turn on the safety kernel's grasp-target exemption (its ``grasp_allowance_enabled``):
    while a live ``GraspDeclaration`` carries a producer-measured region, world-voxel cells
    centred in that box do not trip the declared gripper contact links. The launch always
    passes the kernel its allowlist, ``grasp_contact_links`` = the manifest's
    ``role: gripper`` joints' ``child_link``s, so a declaration can never name a link the
    robot does not grip with. Default off, and off is the graph exactly as without it;
    turning it on is pending Safety-WG review (real pick-and-place design §2.1/§3,
    ``docs/reference/real-pick-place-adr-drafts.md``). Backward-compatible addition.
    ``openral deploy run`` refuses it on unless ``vision_attachment.enabled`` and
    ``vision_attachment.grasp_target_enabled`` are on too: the kernel would arm with no
    producer measuring the region (``deploy sim``'s MuJoCo evidence tracker measures it)."""
    workspace_contact_enabled: bool = False
    """Turn on the safety kernel's manipulation-workspace contact rule (issue #349, its
    ``workspace_contact_enabled``; ``docs/reference/manipulation-workspace-contact.md``):
    while a live ``GraspDeclaration`` carries a producer-confirmed ``workspace_region``,
    world-voxel cells centred in that box do not trip the robot's **hand** links (the
    launch derives them from the manifest, ``RobotDescription.hand_links()``) as long as the
    hand's speed is at most ``workspace_contact_max_speed_mps`` **and** its lead
    over the measured pose is at most ``workspace_contact_max_lead_m``. Arm links,
    contact outside the workspace and a fast or far-leading hand stop as before. Requires
    ``grasp_allowance_enabled`` (the workspace rides the grasp declaration) and both
    bounds. Default off,
    and off is the graph exactly as without it. **Sim-only until Safety-WG review:**
    ``openral deploy run`` and ``deploy_e2e`` on a non-sim HAL refuse it on.
    Backward-compatible addition."""
    workspace_contact_max_speed_mps: float | None = Field(default=None, gt=0.0, le=1.0)
    """The hand speed bound (m/s) of the workspace contact rule (impact energy): the
    largest displacement of any point of a hand link's collision geometry over one control
    period (``action_spec.control_freq_hz``) at the **measured** joint velocity
    (``/joint_states``) — impact energy is set by how fast the hand actually moves, and a
    commanded jump into an obstacle is the lead bound's job. Without a fresh measured
    velocity the kernel falls back to the speed between consecutive **commanded** rows
    (row 0 from the previously accepted command while fresh, else the measured state),
    which reads the hand faster. Required when ``workspace_contact_enabled`` — there is no
    default the kernel would silently use. **Calibration point**: see
    ``docs/reference/manipulation-workspace-contact.md`` §8. Capped at 1 m/s (``le=1.0``),
    beyond which the rule is not a contact-energy bound at all."""
    workspace_contact_max_lead_m: float | None = Field(default=None, gt=0.0, le=0.10)
    """The hand lead (push) bound (m) of the workspace contact rule: the largest
    displacement of any point of a hand link's collision geometry between the MEASURED
    configuration and each checked row. On a joint-PD arm commanded-minus-measured is what
    the drives push with, so this bounds how hard a hand may press into what it touches —
    the speed bound alone would let a hand whose stationary target is buried deep keep
    pushing. Required when ``workspace_contact_enabled``. **Calibration point**: see
    ``docs/reference/manipulation-workspace-contact.md`` §8 (the real-hardware value is a
    Safety-WG decision). Capped at 0.10 m (``le=0.10``), mirrored by the kernel's
    ``kMaxWorkspaceContactLeadM``. Backward-compatible addition."""
    workspace_explained_cells: bool | None = Field(default=None, deprecated=True, exclude=True)
    """Retired (issue #418 K7 left with the deleted ``ContactExemptions`` provider,
    openral-pro#115). Kept in the schema so an older scene still validates; any value is
    ignored with a ``FutureWarning``."""
    workspace_contact_wrist_links: int = Field(default=1, ge=1, le=2)
    """How many actuated links behind the gripper's carrier the workspace contact rule
    takes as the wrist (``RobotDescription.hand_links(wrist_links=...)``). ``1`` is the
    manifest's one wrist link; ``2`` adds the next link up the chain (DROID's
    ``panda_link6``, the wrist housing: Isaac R50-R82 stopped on it commanded into the
    table or the bowl rim with no physical contact; 2026-10-21 decision, sim only,
    Safety-WG review and a hazard-log row owed). Only the kernel's contact rule reads it;
    the self-filter's mask keeps the one-link set. Backward-compatible addition."""
    operator_reply_timeout_s: float | None = Field(default=None, ge=0.0)
    """How long (s) the reasoner waits on the operator before its mission moves on without
    them: an unanswered question to the operator abandons the active task, and a safety
    latch nobody resets ends the mission (every remaining task abandoned as blocked). ``0``
    waits forever; ``None`` keeps the reasoner's own default. A sim run with nobody at the
    dashboard sets it short. Never resets a latch: only the operator does."""
    payload_world_contact_refuses: bool = False
    """The safety kernel refuses a chunk whose carried payload (an attached object) touches
    the world, without latching an e-stop: the arm keeps its last accepted command and the
    skill may go on. The robot's own links touching the world, itself or a peer, and the
    payload touching the robot or a peer, still latch. Default off (every world contact
    latches). **Sim-only until Safety-WG review**: ``openral deploy run`` and the launch on a
    non-sim HAL refuse it."""
    operator_jog_enabled: bool = False
    """Let an operator recover a latched stop by jogging one joint at a time (#847): the
    safety kernel's ``/openral/jog_start`` opens a session from a stop, each
    ``/openral/jog_step`` (one joint, at most 0.02 rad, ramped from the measured pose at
    <= 0.1 rad/s per ``action_spec.control_freq_hz`` row) runs every open check, and a
    refused step is dropped without a latch. The session is its opener's: only the id
    ``jog_start`` returned steps it or ends it. Nothing else moves the robot meanwhile; an
    idle session re-latches after 60 s, and only the operator's "done" (``/openral/jog_stop``)
    hands the robot back. Grippers are held at their last command, not at measured.
    Refusal-only: the open kernel relaxes no check, so a step out of a real overlap is refused
    (tolerating it is an ADR-0121 exemption provider's). Not for robots with ``base_joints``
    (the launch refuses it). Sim and real. Default off. Backward-compatible addition."""
    payload_sweep_clear_enabled: bool = False
    """Turn on the octomap bridge's payload clearing in the OCTREE (its
    ``payload_sweep_clear_service`` = octomap_server's ``~/clear_bbox``): every
    ``payload_sweep_clear_period_s`` only uniquely bound, valid tracked payloads can
    clear guarded cells above known supports and outside neighbor/static keep-outs.
    Untracked and pinch-fallback geometry never grants clearing. Per-cell ownership
    remains incomplete: an unknown obstacle inside the fitted payload can still be
    removed. Default off; no raw octree clearing service is configured when off.
    **Sim-only until Safety-WG review**: ``openral deploy run``
    and ``deploy_e2e`` on a non-sim HAL refuse it on. Backward-compatible addition."""
    exemption_provider: str = ""
    """Safety-kernel exemption provider (ADR-0121): a pluginlib class deriving
    ``openral_safety_kernel::ExemptionProvider`` (e.g. OpenRAL Pro's
    ``openral_pro_safety_exemptions/ContactPhases``), forwarded as the launch's
    ``exemption_provider`` argument. Empty (default) = none: the in-tree rules decide.
    The kernel fails closed on any provider it cannot load, and the provider can only
    tolerate pairs on the manifest's hand links. **Sim-only**: ``openral deploy run``, the
    launch and the kernel each refuse it off sim. Backward-compatible addition."""
    static_geometry_file: str | None = None
    """Declared static geometry of the cell (``StaticGeometry`` YAML; scene-relative, else
    repo-relative): walls, shelf frame, table, tote shell, in the robot's ``base_frame``.
    The launch samples its surfaces and the octomap bridge marks every cell they pass
    through occupied in every published grid, whatever the camera has seen — so a fixture
    out of the head camera's view still stops an arm (``docs/reference/
    manipulation-workspace-contact.md`` §3.1). Only ADDS occupancy, the fail-closed
    direction, so it needs no measurement and is allowed on real hardware; the launch
    refuses it with the octomap leg off rather than drop declared walls. For a sim
    scene, ``tools/derive_scene_inputs.py`` exports it from the static colliders (an
    Isaac stage or a MuJoCo model). Backward-compatible addition."""
    map_static_geometry_file: str | None = None
    """Declared static geometry fixed in the SLAM ``map`` frame (``StaticGeometry`` YAML;
    scene-relative, else repo-relative): the racks of an aisle a mobile robot drives
    between, which ``static_geometry_file`` (the robot's ``base_frame``) cannot hold. The
    launch samples its surfaces as ``static_geometry_file``'s and the octomap bridge moves
    them into the base frame through TF on every grid it publishes, marking each cell
    they cross occupied, so MoveIt and the safety kernel see a rack the head camera has
    not. Only ADDS occupancy; a grid is not published while ``map`` -> ``base_frame`` is
    unavailable. Needs the octomap leg. OpenRAL Pro's fleet scenes declare it in ``world``
    and re-express it in each robot's map. Backward-compatible addition."""
    object_tracking: Literal["off", "tracking", "on"] = "off"
    """Layer-2 object tracker posture (issue #418). ``off``: no tracker (every real
    deploy). ``tracking`` (open, sim-only pending Safety-WG review): the tracker grounds
    the goal queries, owns ``attachment_state`` (the held payload is its box, cleared from
    the voxel map by tracked identity) and measures the boxes the kernel's open box rules
    take: the grasp declaration's ``region`` (the target track's box until the hand holds
    it, ``TrackerSession.grasp_region``), the place declaration's ``region`` and the
    workspace region; the HAL grasp- and place-target legs stand down. ``on``: as
    ``tracking`` minus the grasp ``region``, plus the tracker-keyed exemption rules OpenRAL
    Pro's exemption provider supplies, so ``on`` requires ``exemption_provider`` (ADR-0121
    step 3). The former ``shadow`` and ``bind`` load as deprecated aliases of ``tracking``
    with a ``FutureWarning``; ``shadow``'s observe-only posture is gone. Set explicitly per
    scene."""
    instance_cells: bool = False
    """EXPERIMENT (vision + voxel fusion, pro#51; sim-only, Safety-WG review owed): run the
    instance mask propagator beside the object tracker. It follows the tracker's TARGET and
    DESTINATION tracks with SAM2.1 video masks on the first tracked camera and lifts them into
    voxel cells; the tracker fits those tracks' boxes to the cells, so an object keeps its
    identity through contact, a slip or a drop (``ObjectTracker.apply_instance_cells``). Needs
    ``object_tracking`` not ``off`` (the launch refuses it otherwise). Backward-compatible
    addition."""
    release_rskill_after_goal: bool = False
    """Unload the skill runner's policy from the GPU when each goal ends, instead of keeping
    it resident for the next goal. For several robots sharing one GPU (openral-pro#99): a
    robot's idle policy must not starve another robot's. The next goal pays the cold load
    inside the deadman watchdog's first-chunk window (120 s in the deploy launch; goal to
    first chunk measured 26-28 s for the restock pi0.5 on an RTX 5090). A policy whose cold
    load exceeds that window is e-stopped at its next goal: leave this off for it.
    Backward-compatible addition."""
    grounding_wait_s: float | None = Field(default=None, gt=0.0)
    """How long (source time) a goal waits for every query to reach CONFIRMED before the
    tracker logs ``grounding_incomplete``. Required whenever ``object_tracking`` is not
    ``off``, so no hidden default decides it. **Calibration point.**"""
    grounding_required: bool = False
    """With it, a goal whose queries are not grounded within ``grounding_wait_s`` is
    refused; without it the goal proceeds with no exemption for that query."""
    object_surface_model: ObjectSurfaceModelConfig | None = None
    """Optional resource-bounded object-local registration settings. This config
    controls observation/model work only; it grants no contact or safety allowance."""

    @field_validator("workspace_explained_cells", mode="before")
    @classmethod
    def _ignore_retired_explained_cells(cls, value: object) -> None:
        """Ignore the retired ``workspace_explained_cells`` with a ``FutureWarning``."""
        if value is None:
            return None
        import warnings  # noqa: PLC0415  # reason: only paid when the retired key is present

        warnings.warn(
            "DeployRuntime.workspace_explained_cells is retired and ignored (issue #418 K7 "
            "left with the deleted ContactExemptions provider, openral-pro#115).",
            FutureWarning,
            stacklevel=2,
        )
        return None

    @field_validator("object_tracking", mode="before")
    @classmethod
    def _map_deprecated_tracking_modes(cls, value: object) -> object:
        """Map the removed ``shadow`` / ``bind`` onto ``tracking`` with a ``FutureWarning``.

        ``FutureWarning``, as ``image_flip_180``'s: scene authors are end users, and Python
        hides (Pending)DeprecationWarning outside ``__main__``.
        """
        if value not in ("shadow", "bind"):
            return value
        import warnings  # noqa: PLC0415  # reason: only paid when a deprecated mode is present

        warnings.warn(
            f"DeployRuntime.object_tracking={value!r} is deprecated and maps to 'tracking' "
            "(the tracker owns attachment_state and measures the grasp/place/workspace boxes; "
            "shadow's observe-only posture is gone). Real deploys use 'off'.",
            FutureWarning,
            stacklevel=2,
        )
        return "tracking"

    @model_validator(mode="after")
    def _check_object_tracking(self) -> Self:
        if self.object_tracking != "off" and self.grounding_wait_s is None:
            raise ValueError(
                f"DeployRuntime.object_tracking={self.object_tracking!r} needs an explicit "
                "grounding_wait_s."
            )
        if self.object_surface_model is not None and self.object_tracking == "off":
            raise ValueError("DeployRuntime.object_surface_model requires object_tracking")
        if self.object_tracking == "on" and not self.exemption_provider:
            raise ValueError(
                "DeployRuntime.object_tracking='on' requires exemption_provider (ADR-0121): the "
                "tracked-object grasp exemption is provided by an exemption provider, and 'on' "
                "stands the HAL's grasp-region producer down. Use 'tracking' without one."
            )
        return self

    @model_validator(mode="after")
    def _check_workspace_contact(self) -> Self:
        if not self.workspace_contact_enabled:
            return self
        if not self.grasp_allowance_enabled:
            raise ValueError(
                "workspace_contact_enabled requires grasp_allowance_enabled: the workspace "
                "rides the grasp declaration."
            )
        if self.workspace_contact_max_speed_mps is None:
            raise ValueError(
                "workspace_contact_enabled requires workspace_contact_max_speed_mps (> 0): "
                "the hand speed bound is a calibration point, never a silent default."
            )
        if self.workspace_contact_max_lead_m is None:
            raise ValueError(
                "workspace_contact_enabled requires workspace_contact_max_lead_m (> 0, "
                "<= 0.10 m): the hand lead (push) bound is a calibration point, never a "
                "silent default."
            )
        return self

    @property
    def voxel_freshness_s(self) -> tuple[float, float]:
        """``(world_voxel_deadline_s, max_octree_age_s)`` with the age defaulted.

        Example:
            >>> DeployRuntime().voxel_freshness_s
            (1.0, 1.0)
            >>> DeployRuntime(world_voxel_deadline_s=2.0, max_octree_age_s=1.5).voxel_freshness_s
            (2.0, 1.5)
        """
        deadline = self.world_voxel_deadline_s
        return deadline, self.max_octree_age_s or deadline

    @field_validator(
        "world_voxel_deadline_s", "world_voxel_data_age_budget_s", "robot_self_filter_padding_m"
    )
    @classmethod
    def _check_perception_caps(cls, value: float, info: ValidationInfo) -> float:
        # Hard caps, 2x the values these fields had before 2026-09-25. Raising
        # one is a safety decision (hazard log Entries 034/035), not a rig knob.
        # Mirrored in the nodes (tests/unit/test_perception_caps_mirror.py).
        cap, why = {
            "world_voxel_deadline_s": (
                2.0,
                "the kernel would keep checking chunks against a voxel grid that old",
            ),
            "world_voxel_data_age_budget_s": (
                3.0,
                "the kernel would certify chunks against a world seconds old",
            ),
            "robot_self_filter_padding_m": (
                0.1,
                "a wider blind shell hides obstacles the arm can reach",
            ),
        }[str(info.field_name)]
        if value > cap:
            raise ValueError(
                f"{info.field_name} ({value}) exceeds its hard cap {cap} "
                f"(2x the pre-2026-09-25 value): {why}"
            )
        return value

    @model_validator(mode="after")
    def _check_voxel_freshness(self) -> Self:
        deadline, age = self.voxel_freshness_s
        if age > deadline:
            raise ValueError(
                f"max_octree_age_s ({age}) must not exceed world_voxel_deadline_s ({deadline}): "
                "the bridge would keep republishing an octree the kernel should already "
                "have stopped trusting"
            )
        return self

    @model_validator(mode="after")
    def _check_stereo_cameras(self) -> Self:
        if self.slam_stereo_cameras is not None:
            left, right = self.slam_stereo_cameras
            if not left or not right:
                raise ValueError("slam_stereo_cameras names must be non-empty")
            if left == right:
                raise ValueError(
                    f"slam_stereo_cameras must name two distinct cameras, got {left!r} twice"
                )
        if (
            self.estimated_depth_rskill is not None
            and self.estimated_depth_camera is None
            and self.enable_octomap is not True
        ):
            # With ``enable_octomap: true`` the deploy may pick the camera itself
            # (``auto_estimated_depth_camera``); this rSkill then estimates its depth.
            raise ValueError(
                "estimated_depth_rskill needs estimated_depth_camera set (or "
                "enable_octomap: true, which picks the camera)"
            )
        if self.estimated_depth_camera is not None:
            if not self.estimated_depth_camera:
                raise ValueError("estimated_depth_camera must be a non-empty camera name")
            if self.octomap_cloud_topic:
                raise ValueError(
                    "estimated_depth_camera and octomap_cloud_topic both name the world "
                    "map's cloud; set one"
                )
            if self.estimated_depth_camera == self.slam_mono_camera:
                raise ValueError(
                    f"estimated_depth_camera and slam_mono_camera both run a depth provider "
                    f"on {self.estimated_depth_camera!r}, publishing its depth topics twice"
                )
        if self.slam_mono_camera is not None:
            if not self.slam_mono_camera:
                raise ValueError("slam_mono_camera must be a non-empty camera name")
            if self.slam_stereo_cameras is not None:
                raise ValueError(
                    "slam_mono_camera and slam_stereo_cameras are mutually exclusive "
                    "(mono RGBD tracks one camera; stereo tracks a pair)"
                )
        return self


#: The frame several robots of one scene share (``openral deploy fleet``, OpenRAL Pro).
SHARED_SCENE_FRAME = "world"


class DeployScene(BaseModel):
    """Unified deploy/workcell scene for ``openral deploy sim`` and ``deploy run``.

    Carries the physical/logical workcell: scene identity, optional robot mount,
    sim composition, and deploy-time safety/collision tightening. No task, no
    eval config — the reasoner/operator supplies goals at runtime.

    ``composition`` lets a deploy scene declare the MJCF composer that
    builds its environment (e.g. the openarm tabletop arena: table + cubes +
    drawer + overview camera) instead of the robot manifest carrying it: the
    robot manifest describes the robot, the scene describes the scene. ``openral
    deploy sim`` threads it to the manifest-driven HAL node. ``openral deploy
    run`` ignores it because real-world geometry is physical, not MJCF.

    ``safety`` tightens the robot manifest's ``SafetyEnvelope``; loosening
    is rejected before launch. ``extra_allowed_collision_pairs`` is the only
    sanctioned collision loosening: additive per-pair ACM entries, never a global
    self-collision disable.

    The file carries no ``schema_version``. ``safety`` refusing unknown keys did not
    add one: OpenRAL 0.4.0 refuses any unknown top-level key, so it could not load a
    scene that has it.
    """

    model_config = ConfigDict(extra="forbid")

    scene: SceneSpec
    object_catalog: USDObjectCatalogRef | None = None
    """Optional customData catalog source in the external environment USD.
    ``usd`` defaults to ``scene.assets_uri``; authored records are never
    derived from simulator poses."""
    robot_id: str | None = None
    base_pose: Pose6D | None = None
    seed: int = 0
    """Simulator reset seed for ``deploy sim``. Ignored by ``deploy run``.
    Defaults to 0, preserving the pre-field deploy-sim episode."""
    composition: SceneComposition | None = None
    safety: SafetyEnvelope | None = None
    extra_allowed_collision_pairs: list[tuple[str, str]] = Field(default_factory=list)
    sensors: list[SensorSpec] = Field(default_factory=list)
    """Workcell-mounted cameras (overhead / front) — physically part of the cell,
    not the robot.

    A deploy scene never touches a sensor the robot manifest defines: every entry
    must use a name the manifest does not (``check_scene_sensor_overrides`` refuses
    a clash), and carries its own geometry and binding. A robot camera's
    real-hardware ``SensorSpec.deploy_binding`` lives in its unit overlay
    (``robot_unit``) or ``robots/<robot_id>/robot.yaml``. ``merge_deploy_sensors``
    appends these entries after the manifest's sensors.

    Entries whose ``deploy_binding`` is set are opened by the real-deploy
    sensor leg and published on ``/openral/cameras/<name>/image``."""
    robot_unit: str | None = None
    """The ``robots/<robot_id>/units/<unit>.yaml`` overlay this cell runs: per-host
    sensor bindings and per-unit calibration (``SensorOverlay``). ``$OPENRAL_ROBOT_UNIT``
    overrides it, so one scene serves several cells. ``None`` = none; a real deploy of a
    robot that ships ``units/`` then refuses (``resolve_sensor_overlays``)."""
    drivers: list[LaunchInclude] = Field(default_factory=list)
    """Vendor sensor drivers this workcell needs on the bus.

    A ``deploy_binding`` with a ``ros2_*`` backend subscribes to a topic somebody
    else publishes; these are the launches that publish them. ``deploy run``
    includes each one on the real path (``hal_mode:=real``) before the sensor leg
    starts reading, so a camera reached over ROS comes up with the graph instead
    of needing a second terminal — the failure mode otherwise is a silently empty
    panel, not an error.

    Empty for a workcell whose sensors OpenRAL opens directly (``opencv_thread``,
    ``gstreamer``): those need no driver. Ignored on the sim path, where cameras
    are rendered rather than driven."""
    hal: HalParameters | None = None
    """Deploy-time HAL binding for this workcell.

    The scene's host-specific HAL construction defaults — serial ``port``,
    lerobot calibration identity (``id`` + ``calibration_dir``),
    ``calibrate_on_connect`` — the same shape as the robot manifest's
    ``HalEntrypoints.parameters``. This is the HAL analogue of the
    per-sensor ``SensorSpec.deploy_binding``: the robot manifest stays
    authoritative for the HAL *adapter* + generic defaults, while the committed
    workcell scene carries the host-specific transport + calibration so
    ``openral deploy run --config <scene>`` is self-contained (no ``--hal``
    overrides needed). ``deploy run`` resolves a **relative** ``calibration_dir``
    against this scene file's directory (mirroring the ``--hal`` behaviour) and
    merges these defaults into the HAL params *above* the robot-manifest
    defaults but *below* any explicit ``--hal`` override, so the precedence is
    ``--hal`` > scene ``hal`` > ``robot.yaml`` ``hal.parameters.defaults``.
    ``None`` = fall back to the manifest defaults + ``--hal`` overrides."""
    memory_dir: str | None = None
    """Path to a per-robot deploy memory bundle directory
    holding any of ``MEMORY.md`` (self-maintained semantic memory), ``scene_graph.json``
    (3D world-state graph → ``recall_object``), and ``map.yaml`` (2D occupancy grid →
    nav2 ``map_server``). ``openral deploy sim`` derives the three launch paths from it
    by convention (each artifact loaded by its correct consumer). ``--memory-dir`` on
    the CLI overrides this. ``None`` = no bundle (the reasoner starts with empty
    memory). Advisory only — never a safety-kernel input (§1.1)."""
    reasoner_notes: str = ""
    """Standing instructions for the reasoner in this cell, appended to its system prompt as
    an ``## OPERATOR NOTES`` block on every run: what the operator knows it should do here
    (an order of operations, an argument it must not drop, a skill to prefer). Advisory
    only — never a safety-kernel input (§1.1). Empty = no block."""
    runtime: DeployRuntime | None = None
    """Committed deploy-posture toggles (see ``DeployRuntime``). ``None``
    = every leg on its CLI/auto default. CLI flags override field-by-field."""
    place_declaration: PlaceDeclaration | None = None
    """Committed place-phase declaration for **direct** dispatch (ADR-0097).

    A reasoner grounds the place target per goal and puts the declaration on
    the ``ExecuteRskill`` goal, which wins over this. A direct dispatch has no
    reasoner in the loop, and the scene is the only place that knows the task's
    place target — so a counter→cabinet scene declares it here, and ``openral
    deploy sim`` / ``deploy run`` inject it into the rSkill runner, which scopes
    it to each goal it dispatches (armed on start, retracted on end / cancel /
    E-stop).

    ``None`` means no declaration, so no place witness can ever arm and payload
    contact mid-carry stops the robot exactly as it does now. The declaration
    licenses nothing on its own: it only makes measured support contact *on the
    declared target* attestable.

    A scene declares a target, never a **region**: a scene file cannot measure
    geometry, and ``PlaceRegion.frame_id`` is the robot base frame, which on
    a mobile base moves under any box a file could name. The producer that
    resolves the target measures it (in sim, from the declared body's MuJoCo
    subtree), so ``place_declaration.region`` is rejected here rather than
    carried to the kernel — see ``_reject_scene_supplied_place_region``."""
    grasp_declaration: GraspDeclaration | None = None
    """Committed grasp-phase declaration for **direct** dispatch (real
    pick-and-place design §2.1), the grasp mirror of ``place_declaration``.

    Names the grasp target and the gripper ``contact_links``; ``openral deploy
    sim`` / ``deploy run`` inject it into the rSkill runner, which scopes it to
    each goal it dispatches (armed on start, retracted on end / cancel /
    E-stop) unless the goal carries its own. ``None`` means no declaration and
    no exemption. Same rule as the place one: a scene names a target, never a
    **region** — ``grasp_declaration.region`` is rejected by
    ``_reject_scene_supplied_place_region``.

    **Direct-dispatch path only** (reasoner off, attended): what to pick is task
    knowledge, so a committed cell scene carries none. The generic path is
    reasoner-grounded — the LLM names an ``ExecuteRskillTool.grasp_target``, the
    reasoner grounds its ``search_box`` from perception, and the goal carries the
    declaration (design §2.2)."""
    success_conditions: dict[str, SuccessCondition] = Field(default_factory=dict)
    """What success means for this scene's tasks, by prompt (issue #635).

    ``openral deploy sim`` / ``deploy run`` forward them (``success_conditions_json``) to
    the rSkill runner, which judges a goal that carries no condition of its own by the one
    its prompt names (``success_condition_for_prompt``) and reports the ``TaskOutcome``.
    Empty — every scene before #635 — declares nothing: a policy run's task outcome is
    ``unknown``. Advisory, never a safety-kernel input."""
    place_zones: list[PlaceZone] = Field(default_factory=list)
    """Named place zones on the cell's fixed furniture (shelf slots), see ``PlaceZone``.

    ``openral deploy sim`` / ``deploy run`` forward them (``place_zones_json``, from the
    shared ``resolve_launch_invocation``) to the rSkill runner, whose
    goal-scope place declaration names the one zone the goal's prompt names
    (``place_zone_for_prompt``), and to the object tracker, which publishes it as the place
    region while a payload is held (sim only: ``deploy run`` refuses every tracking mode
    until Safety-WG sign-off). A zone is in the robot base frame (fixed-base robots only) or
    in its map frame (any robot whose deploy publishes the map; re-expressed through tf2): the
    deploy refuses
    anything else (``PlaceZone``). Names are unique across zones; an alias may repeat only
    across zones in one fixed frame (the same slot at several stations, chosen by reach at run
    time; the deploy refuses a repeat among base-frame zones). Empty = no
    zone; a prompt naming none arms none. Declared, not measured: Safety-WG review owed."""

    nav_goals: list[NavGoal] = Field(default_factory=list)
    """Named navigation goals: the cell's stations a mobile robot drives to (ADR-0133).

    ``openral deploy sim`` / ``deploy run`` forward them (``nav_goals_json``) to the
    reasoner, which seeds each as a ``PLACE`` node of its spatial memory, so
    ``resolve_place`` returns its pose and the context lists it; the Nav2 rSkill drives
    there. Refused on a robot without a mobile base. Names and aliases are unique. Empty =
    none."""

    @model_validator(mode="after")
    def _unique_zone_names(self) -> Self:
        # Zone names are unique across the scene, and no alias is another zone's name. An
        # alias may repeat only across zones that all share one frame: the same slot at
        # several stations of a mobile robot, declared in its map frame and told apart
        # by the robot's reach at run time (`zone_candidates_target_id`). The deploy, which
        # knows the robot, still refuses a repeat among base-frame zones
        # (`_check_place_zone_frames`), so a fixed-base scene is refused exactly as before.
        # Backward compatible: every file that loaded still loads.
        names = [z.name for z in self.place_zones]
        frames: dict[str, set[str]] = {}
        for z in self.place_zones:
            for a in z.aliases:
                frames.setdefault(a, set()).add(z.region.frame_id)
        dupes = sorted(
            {*_repeated(names)}
            | {a for a in frames if a in names}
            | {a for a, fs in frames.items() if len(fs) > 1}
        )
        if dupes:
            raise ValueError(
                f"place_zones names must be unique, no alias may be a zone name, and a "
                f"repeated alias must stay in one frame; refused: {dupes}."
            )
        dupes = repeated_nav_goal_names(self.nav_goals)
        if dupes:
            raise ValueError(f"nav_goals names/aliases must be unique; repeated: {dupes}.")
        # A blank prompt would name every goal sent without one (a wrapped move).
        if any(not prompt.strip() for prompt in self.success_conditions):
            raise ValueError("success_conditions keys are task prompts; a blank one is refused.")
        return self

    @model_validator(mode="before")
    @classmethod
    def _one_robot(cls, v: object) -> object:
        """A scene with several robots starts with OpenRAL Pro's ``openral deploy fleet``.

        Before ``extra="forbid"``, so the refusal names the command; ``SimScene`` and
        ``BenchmarkScene`` inherit it.
        """
        if isinstance(v, dict) and "robots" in v:
            raise ValueError(
                "lists several robots: start them with `openral deploy fleet` (OpenRAL Pro); "
                "`deploy sim`/`deploy run` start one robot"
            )
        return v

    @model_validator(mode="before")
    @classmethod
    def _reject_legacy_vla_block(cls, v: object) -> object:
        if isinstance(v, dict) and "vla" in v:
            raise ROSConfigError(
                "'vla:' block is not accepted in scene configs. Pass --rskill on the CLI instead."
            )
        return v

    @model_validator(mode="after")
    def _reject_scene_supplied_place_region(self) -> Self:
        """A scene may declare a place *target*; it may never supply its region.

        ADR-0097's amendment makes ``PlaceRegion`` producer-supplied: the
        region is what buys the payload a reduced world-collision margin, and it
        is only sound because a producer *measured* the declared target. A
        committed scene is dispatch — it names a target it cannot measure, in a
        base frame that moves — so a region here would arm a margin relaxation
        around a volume nobody observed (hazard log HZ-0097-2/4). Rejecting it
        leaves exactly the pre-amendment margins, which is the fail-closed
        direction.

        The same rule, for the same reason, applies to
        ``grasp_declaration.region``: only the producer that measured the
        grasp target may supply it (HZ-0115-2).

        ``grasp_declaration.search_box`` is **not** refused, deliberately: it
        tells the target producer where in the occupancy map to look for a
        seed and arms nothing. The exemption is only ever the region the
        producer measured from the camera and cross-checked against the map
        inside that box (real pick-and-place design §2.2).

        The same split holds for the manipulation workspace (issue #349): a
        scene may declare ``grasp_declaration.workspace_box``, never the
        confirmed ``workspace_region`` the kernel acts on.
        """
        if (
            self.grasp_declaration is not None
            and self.grasp_declaration.workspace_region is not None
        ):
            raise ValueError(
                "grasp_declaration.workspace_region is producer-supplied (issue #349): only "
                "the producer that confirmed the workspace against a fresh voxel map may set "
                "it. Declare grasp_declaration.workspace_box instead."
            )
        if self.grasp_declaration is not None and self.grasp_declaration.region is not None:
            raise ValueError(
                "grasp_declaration.region is producer-supplied (real pick-and-place design "
                "§2.1): a scene file cannot measure the grasp target. Declare the target and "
                "contact_links only — the evidence producer attaches the measured region."
            )
        if self.place_declaration is not None and self.place_declaration.region is not None:
            raise ValueError(
                "place_declaration.region is producer-supplied (ADR-0097's 2026-08-14 "
                "amendment): a scene file cannot measure the declared target's geometry, "
                "and the region is expressed in the robot base frame, which moves. Declare "
                "the target only — the evidence producer that resolves it attaches the "
                "measured region."
            )
        return self

    @classmethod
    def from_yaml(cls, path: str) -> Self:
        """Load and validate a scene YAML from disk.

        Inherited by ``SimScene`` and ``BenchmarkScene``, which
        validate against their own (stricter) schemas via ``cls``.

        A scene whose ``grasp_declaration`` sets ``search_box`` gets a ``FutureWarning``
        (pending deprecation, issue #418). It is raised here, at the user-facing load, and
        not by ``GraspDeclaration``'s validator: OpenRAL's own producers (the reasoner's
        grounding, ``from_idl`` decodes, the HAL leg's re-validation) build declarations
        with a box on every goal, and a warning escalated to an error there would escape
        their ``except ValueError`` handling.
        """
        from openral_core._safe_yaml import safe_load  # noqa: PLC0415  # reason: deferred yaml
        from openral_core.scene_paths import anchor_scene_paths  # noqa: PLC0415  # reason: as yaml

        with open(path, encoding="utf-8") as fh:
            data = safe_load(fh)
        # Relative asset paths resolve beside the scene file first (scene_paths.py).
        scene = cls.model_validate(
            anchor_scene_paths(data, Path(path).parent), context={"manifest_path": Path(path)}
        )
        if scene.grasp_declaration is not None and scene.grasp_declaration.search_box is not None:
            # FutureWarning, as `image_flip_180`'s: scene authors are end users, and Python
            # hides (Pending)DeprecationWarning outside __main__. stacklevel=2 names the caller.
            warnings.warn(
                f"{path}: grasp_declaration.search_box is pending deprecation (issue #418): "
                "the Layer-2 object tracker grounds target_queries instead. It still seeds the "
                "HAL grasp-target leg (object_tracking off, so `deploy run` too) and, "
                "unless it is sim ground truth, the tracker's TARGET query (tracking, on). "
                "It is removed only after #418 phase 5, with a schema migrator.",
                FutureWarning,
                stacklevel=2,
            )
        return scene


class SimScene(DeployScene):
    """Scene + task for ``openral sim run``.

    All task fields are overridable at the CLI level. ``max_steps`` and
    ``success_key`` are optional — omit them for open-ended experiments.
    Accepts a BenchmarkScene YAML transparently (the eval-specific fields
    ``n_episodes``, ``seed``, and ``metadata`` simply fill the defaults).
    """

    model_config = ConfigDict(extra="forbid")

    task: TaskSpec
    seed: int = 0
    n_episodes: int = Field(default=1, gt=0)
    record_video: bool = False
    save_dir: str | None = None
    metadata: dict[str, object] | BenchmarkMetadata = Field(default_factory=dict)

    @model_validator(mode="after")
    def _task_scene_id_matches(self) -> SimScene:
        if self.task.scene_id != self.scene.id:
            raise ValueError(
                f"task.scene_id={self.task.scene_id!r} does not match scene.id={self.scene.id!r}"
            )
        return self


class BenchmarkScene(SimScene):
    """Full benchmark eval spec for ``openral benchmark``.

    ``n_episodes``, ``seed``, and ``metadata`` are required with no
    defaults — they must match the published evaluation protocol.
    The task must supply ``success_key`` and ``max_steps``.
    """

    model_config = ConfigDict(extra="forbid")

    n_episodes: int = Field(gt=0)  # required — no default
    seed: int  # required — no default
    metadata: BenchmarkMetadata  # typed, required

    @model_validator(mode="after")
    def _require_task_eval_fields(self) -> BenchmarkScene:
        if self.task.success_key is None:
            raise ValueError(
                "BenchmarkScene.task.success_key is required. "
                "Set it to the env info[] key that signals success (e.g. 'is_success')."
            )
        if self.task.max_steps is None:
            raise ValueError(
                "BenchmarkScene.task.max_steps is required. "
                "Set it to the paper's canonical step budget."
            )
        return self


# ─── Standalone protocol descriptor (eval suites are bare lists now) ─────────
#
# A benchmark suite is a bare ``list[BenchmarkScene]`` on disk and in memory;
# the suite id is the filename stem. Load via
# ``openral_core.load_benchmark_suite`` and validate suite-level
# invariants (uniform robot_id/n_episodes/seed/metadata; unique task ids;
# non-empty) via ``openral_core.raise_on_invalid_suite``. Output is a
# validated ``RSkillEvalResult`` JSON in
# ``rskills/<vla>/eval/<benchmark_id>.json`` with ``reproduced_locally=true``.
#
# Each ``BenchmarkScene`` carries its own ``robot_id``, ``task``,
# ``n_episodes``, ``seed``, and ``BenchmarkMetadata``.
# ``ProtocolSpec`` below is a standalone schema for describing a
# protocol outside a suite (design-doc drafts, benchmark-report tooling).


class ProtocolSpec(BaseModel):
    """Stand-alone eval-protocol descriptor.

    Each ``BenchmarkScene`` now carries its own ``n_episodes`` /
    ``seed`` / ``task.success_key`` / ``task.max_steps``; ``ProtocolSpec`` is
    retained as a public schema for describing a protocol independently of a
    suite (ADR drafts, benchmark-report tooling).

    Pins the methodology so two rSkills evaluated under the same benchmark
    produce apples-to-apples numbers (e.g. LIBERO: 10 episodes per task,
    fixed seed range, ``is_success``).

    Attributes:
        n_episodes: Number of independent episodes per task. Honest
            success rates need >= 10 per task for the published LIBERO /
            MetaWorld protocols.
        seeds: Seed list applied per task (paired index-wise with the
            episode index). Length MUST be >= ``n_episodes``; runners
            slice ``seeds[:n_episodes]`` so re-runs are reproducible.
        success_key: ``info`` key on the gym ``step()`` return whose truthy
            value marks task success. Default ``"is_success"`` (LIBERO
            convention); MetaWorld uses ``"success"``.
        max_steps: Per-task episode budget. Adapters may clip to
            scene-internal limits; the value here is the protocol ceiling.
        min_reps: Minimum number of completed episodes per task before the
            result JSON is written. Guards against a crash mid-suite
            producing a misleadingly partial roll-up. ``None`` means
            "require every task x episode".

    Example:
        >>> p = ProtocolSpec(n_episodes=10, seeds=list(range(10)), max_steps=280)
        >>> p.success_key
        'is_success'
    """

    model_config = ConfigDict(extra="forbid")

    n_episodes: int = Field(default=10, gt=0)
    seeds: list[int] = Field(default_factory=lambda: list(range(10)))
    success_key: str = "is_success"
    max_steps: int = Field(default=280, gt=0)
    min_reps: int | None = Field(default=None, ge=1)

    def model_post_init(self, _context: object) -> None:
        """Cross-field validation: seeds list must cover n_episodes."""
        if len(self.seeds) < self.n_episodes:
            raise ValueError(
                f"ProtocolSpec.seeds has {len(self.seeds)} entries but "
                f"n_episodes={self.n_episodes}; provide at least n_episodes "
                f"seeds so re-runs are reproducible."
            )
        if self.min_reps is not None and self.min_reps > self.n_episodes:
            raise ValueError(
                f"ProtocolSpec.min_reps ({self.min_reps}) exceeds "
                f"n_episodes ({self.n_episodes}); a benchmark cannot require "
                f"more completed reps than it schedules."
            )


# ─── Inference runner ─────────────────────────────────────────────
#
# This introduces a hardware inference runner: the loop that closes
# ``WorldState → Skill.step → HAL.send_action`` at a cadence, mirroring the
# sim ``SimRunner`` for hardware. The schemas below are the on-disk
# contract for ``openral deploy --config <yaml>`` (sibling of ``openral sim run``) and
# the in-process record returned by the runner.
#
# These schemas are additive — they do not change ``SimEnvironment``,
# ``RSkillEvalResult``, or any pre-existing model. ``SensorFrame`` and
# ``FrameEncoding`` are declared earlier in this file because
# ``WorldState.image_frames`` references them.


class SensorReaderBackend(str, Enum):
    """Which ``SensorReader`` implementation to instantiate.

    ``opencv_thread`` is the default and mirrors lerobot's per-camera
    background-thread pattern. ``galaxea_a1_camera_bridge`` consumes the
    versioned paired raw-frame service owned by an external A1 Runtime process
    without importing Runtime or opening either RealSense device.
    ``ros2_image`` subscribes to a ROS 2 image topic published by a vendor
    driver — the path for streams that exist only because an SDK computed them
    (ZED stereo depth, RealSense aligned depth), which no ``/dev/video*`` read
    can reach. ``gstreamer`` runs a GStreamer pipeline whose appsink
    delivers frames (NVMM / DMA-BUF on Jetson; CPU bytes on x86).

    ``holoscan`` is **reserved-but-unimplemented**: a 2026-05-12 evaluation
    of NVIDIA Holoscan SDK as a parallel ingest backbone
    deferred adoption (lean GStreamer with custom NvBufSurface glue
    won the comparison). The enum value exists so a future PR can add
    the backend additively without bumping the schema again; configs
    that select it today raise ``ROSConfigError`` at factory time.
    """

    OPENCV_THREAD = "opencv_thread"
    ROS2_IMAGE = "ros2_image"
    GSTREAMER = "gstreamer"
    HOLOSCAN = "holoscan"
    GALAXEA_A1_CAMERA_BRIDGE = "galaxea_a1_camera_bridge"


class DeadlineOverrunPolicy(str, Enum):
    """What the inference runner does when a tick exceeds the deadline.

    ``warn`` logs + records an OTel attribute but still sends the action
    (mirrors lerobot's record loop). ``drop`` skips the action for this
    tick — used when stale actions are worse than no action (e.g. velocity
    control). ``raise`` is test-only: raises ``ROSDeadlineMissed``.
    """

    WARN = "warn"
    DROP = "drop"
    RAISE = "raise"


class SensorReaderConfig(BaseModel):
    """Per-sensor backend configuration for the inference runner.

    Picks which ``SensorReader`` backend services a sensor and how the
    pipeline is parameterised. The optional ``publish_to_ros`` tee lets a
    GStreamer pipeline publish a downsampled stream to a ROS 2 topic for
    observability (rosbag2 / rqt_image_view) without putting the hot path
    through ROS.

    Attributes:
        sensor_id: Sensor name; MUST match a ``SensorSpec.name`` in the
            target ``RobotDescription``.
        backend: Which ``SensorReaderBackend`` to instantiate.
        backend_params: Backend-specific keyword arguments forwarded to the
            reader constructor. For ``gstreamer`` typically a single
            ``"pipeline"`` string. For ``opencv_thread`` typically
            ``{"device": "/dev/video0", "fps": 30}``.
        max_age_ms: How stale a frame may be before
            ``SensorReader.read_latest`` raises. Defaults to ~3 frames at
            30 Hz.
        publish_to_ros: If True, the reader tees a downsampled stream to
            ``publish_topic`` at ``publish_rate_hz``. ``gstreamer`` backend only;
            every other backend refuses it.
        publish_topic: ROS 2 topic to publish to when ``publish_to_ros`` is
            True. Required iff ``publish_to_ros``.
        publish_rate_hz: Downsample rate for the ROS tee.
        publish_frame_id: TF frame stamped on the tee's ``Image`` and
            ``CameraInfo`` headers (``SensorSpec.frame_id``). ``None`` stamps
            ``sensor_id``. Only valid with ``publish_to_ros``.
        publish_camera_info: Manifest intrinsics (``SensorSpec.intrinsics``).
            When set, the tee also publishes ``sensor_msgs/CameraInfo`` on the
            image topic's sibling (``.../<name>/image`` →
            ``.../<name>/camera_info``), scaled to each published frame.
            ``None`` publishes images only. Only valid with ``publish_to_ros``.

    Example:
        >>> SensorReaderConfig(
        ...     sensor_id="wrist_rgb",
        ...     backend=SensorReaderBackend.GSTREAMER,
        ...     backend_params={
        ...         "pipeline": "v4l2src device=/dev/video0 ! "
        ...         "nvv4l2decoder ! nvvideoconvert ! appsink"
        ...     },
        ...     publish_to_ros=True,
        ...     publish_topic=camera_topic("wrist_rgb"),
        ...     publish_rate_hz=5.0,
        ... ).backend.value
        'gstreamer'
    """

    model_config = ConfigDict(extra="forbid")

    sensor_id: str
    backend: SensorReaderBackend = SensorReaderBackend.OPENCV_THREAD
    backend_params: dict[str, object] = Field(default_factory=dict)
    max_age_ms: int = Field(default=100, gt=0)
    publish_to_ros: bool = False
    publish_topic: str | None = None
    publish_rate_hz: float | None = Field(default=None, gt=0)
    publish_frame_id: str | None = None
    publish_camera_info: IntrinsicsPinhole | None = None

    def model_post_init(self, _context: object) -> None:
        """Cross-field validation for the ROS tee."""
        if not self.publish_to_ros and (
            self.publish_frame_id is not None or self.publish_camera_info is not None
        ):
            raise ValueError(
                f"SensorReaderConfig({self.sensor_id!r}): publish_frame_id / "
                f"publish_camera_info are set but publish_to_ros is False; they "
                f"only configure the ROS tee."
            )
        if self.publish_to_ros and self.backend != SensorReaderBackend.GSTREAMER:
            raise ValueError(
                f"SensorReaderConfig({self.sensor_id!r}): publish_to_ros needs the "
                f"gstreamer backend (got {self.backend.value!r}); only its in-pipeline "
                f"tee publishes to ROS. Other backends are published by the deploy "
                f"sensor leg's SensorRosPublisher, not by this flag."
            )
        if self.publish_to_ros and self.publish_topic is None:
            raise ValueError(
                f"SensorReaderConfig({self.sensor_id!r}): publish_to_ros is "
                f"True but publish_topic is unset; a ROS tee needs a topic."
            )
        if self.publish_topic is not None and not self.publish_to_ros:
            raise ValueError(
                f"SensorReaderConfig({self.sensor_id!r}): publish_topic is "
                f"set but publish_to_ros is False; enable publish_to_ros "
                f"explicitly or drop the topic."
            )


class SensorDeployBinding(BaseModel):
    """Real-device binding that lets ``openral deploy run`` open a sensor.

    The runtime counterpart to ``SensorSpec.sim_placement``: ``sim_placement``
    says how the **sim** renders a camera; ``deploy_binding`` says how a **real**
    deploy opens it — which ``SensorReaderBackend`` and its
    ``/dev/video*`` / pipeline parameters. It is host/site-specific (a
    ``/dev/video*`` index differs per machine).

    A robot camera (wrist / head / the robot's own overview) takes it from its
    host's unit overlay, ``robots/<id>/units/<unit>.yaml`` (``SensorOverlay``),
    or from ``robots/<id>/robot.yaml`` for a robot with a single reference host;
    a deploy scene never redefines a robot sensor. A workcell-mounted camera
    (overhead / front) declares it on its own, distinctly named
    ``DeployScene.sensors`` entry. Either way the deploy
    sensor leg (``openral_rskill_ros.sensor_leg``) opens every
    ``SensorSpec`` that carries one and publishes it on
    ``/openral/cameras/<name>/image``.

    Attributes:
        backend: Which ``SensorReaderBackend`` opens the device.
        backend_params: Backend-specific reader kwargs, e.g.
            ``{"device": "/dev/video0", "fps": 30}`` for ``opencv_thread`` or a
            ``{"pipeline": ...}`` string for ``gstreamer``.
        max_age_ms: How stale a frame may be before the reader raises.

    Example:
        >>> SensorDeployBinding(
        ...     backend=SensorReaderBackend.OPENCV_THREAD,
        ...     backend_params={"device": "/dev/video0", "fps": 30},
        ... ).backend.value
        'opencv_thread'
    """

    model_config = ConfigDict(extra="forbid")

    backend: SensorReaderBackend = SensorReaderBackend.OPENCV_THREAD
    backend_params: dict[str, object] = Field(default_factory=dict)
    max_age_ms: int = Field(default=100, gt=0)


class SensorOverlay(BaseModel):
    """Per-host / per-unit values for ONE sensor the robot manifest declares.

    The robot manifest owns a sensor's identity and semantics (name, modality,
    ``frame_id``, ``parent_frame``); what differs between two physical units of the
    same robot type — the device path or serial in ``deploy_binding``, the vendor
    driver topic, the calibrated mount pose and intrinsics — goes here. Any other
    field is refused (``extra="forbid"``). Applied by ``apply_sensor_overlays``.

    Attributes:
        name: The robot-manifest sensor this overlays.
        deploy_binding: This host's real-device binding.
        ros2_topic: This host's vendor-driver topic.
        static_transform_xyz_rpy: This unit's calibrated mount, in the manifest's
            ``parent_frame``.
        intrinsics: This unit's calibrated intrinsics.

    Example:
        >>> SensorOverlay(name="top", ros2_topic="/cam/image").ros2_topic
        '/cam/image'
    """

    model_config = ConfigDict(extra="forbid")

    name: str
    deploy_binding: SensorDeployBinding | None = None
    ros2_topic: str | None = None
    static_transform_xyz_rpy: tuple[float, float, float, float, float, float] | None = None
    intrinsics: IntrinsicsPinhole | None = None


class RobotUnit(BaseModel):
    """One physical unit / host of a robot type: ``robots/<robot_id>/units/<unit>.yaml``.

    Selected by ``$OPENRAL_ROBOT_UNIT`` or ``DeployScene.robot_unit``; see
    ``resolve_sensor_overlays``.

    Attributes:
        schema_version: On-disk schema version.
        robot_id: The ``robots/<robot_id>`` directory this unit belongs to.
        unit: The unit name, equal to the file stem.
        sensors: Overlays for the robot manifest's sensors.
        serial: The unit's serial number (``$OPENRAL_UNIT_SERIAL`` wins); see
            ``resolve_unit_identity``.
        org_id: The organisation operating the unit (``$OPENRAL_ORG_ID`` wins).
        gripper_joint_curve: ``{gripper joint: [(value, urdf value), …]}``: this unit's
            jaw calibration, replacing the joint's ``JointSpec.urdf_curve`` on a real
            deploy (``unit_gripper_curves``) the way a sim scene's
            ``backend_options.gripper_joint_curve`` does for its twin, so the kernel, the
            self-filter and ``/tf`` pose the finger where this unit's servo puts it.
        joint_curve: ``{joint: [(value, urdf value), …]}``: the same for any joint, e.g.
            a wrist roll whose calibrated zero is a quarter turn from the URDF's zero
            (an offset is a two-point curve of slope 1). A joint is named in at most one
            of the two maps.

    Example:
        >>> RobotUnit(robot_id="so101_follower", unit="bench_laptop").sensors
        []
    """

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["0.1"] = "0.1"
    robot_id: str
    unit: str
    sensors: list[SensorOverlay] = Field(default_factory=list)
    serial: str | None = Field(default=None, pattern=_RESOURCE_TOKEN)
    org_id: str | None = Field(default=None, pattern=_RESOURCE_TOKEN)
    gripper_joint_curve: dict[str, list[tuple[float, float]]] = Field(default_factory=dict)
    joint_curve: dict[str, list[tuple[float, float]]] = Field(default_factory=dict)

    @classmethod
    def from_yaml(cls, path: str) -> RobotUnit:
        """Load and validate a unit overlay YAML file.

        Example:
            >>> RobotUnit.from_yaml("robots/so101_follower/units/bench_laptop.yaml").unit
            'bench_laptop'
        """
        return _load_yaml_model(cls, path)


# `SensorSpec.deploy_binding` forward-references `SensorDeployBinding`, which the
# reader schemas (and their `SensorReaderBackend` enum) define here rather than
# up at `SensorSpec`. Resolve that annotation now that the target exists.
SensorSpec.model_rebuild()
SensorOverlay.model_rebuild()
# `PlaceRegion.geometry` names `AttachedCollisionPrimitive`, which this module
# defines several hundred lines BELOW `PlaceRegion` — the place-phase schemas
# were written before a declared target carried geometry. `from __future__
# import annotations` defers the annotation; this resolves it. `PlaceDeclaration`
# embeds a `PlaceRegion`, so it is rebuilt with it.
PlaceRegion.model_rebuild()
ObjectQuery.model_rebuild()
PlaceDeclaration.model_rebuild()
GraspDeclaration.model_rebuild()


class HalConfig(BaseModel):
    """Configuration for a HAL adapter instantiation by the inference runner.

    Picks which HAL adapter class to use (sim digital twin vs real hardware)
    and how to reach the robot (serial port, FCI URI, ROS 2 namespace).
    Adapter-specific fields are forwarded as ``params``.

    Attributes:
        adapter: HAL adapter id, e.g. ``"so100_follower"``,
            ``"so100_digital_twin"``, ``"franka_panda_real"``, ``"ur5e_real"``,
            ``"ros_control"``. Resolved against the HAL registry.
        transport: Transport-layer parameters. Examples:
            ``{"port": "/dev/ttyACM0", "baud": 1_000_000}`` for SO-100;
            ``{"fci_uri": "172.16.0.2"}`` for Franka;
            ``{"namespace": "/ur5e"}`` for ros2_control.
        params: Adapter-specific keyword arguments forwarded to the
            constructor (e.g. calibration overrides).

    Example:
        >>> HalConfig(
        ...     adapter="so100_follower",
        ...     transport={"port": "/dev/ttyACM0", "baud": 1_000_000},
        ... ).adapter
        'so100_follower'
    """

    model_config = ConfigDict(extra="forbid")

    adapter: str
    transport: dict[str, object] = Field(default_factory=dict)
    params: dict[str, object] = Field(default_factory=dict)


class TickResult(BaseModel):
    """One tick's record returned by ``InferenceRunner.tick``.

    Carries the timing breakdown so the parent OTel span can attach exact
    sub-stage durations and the latency budget enforcement can flag
    violations without re-instrumenting.

    The hardware fields (``sensors_ms``..``hal_ms``, ``safety_violations``,
    ``action_applied``) are the original (v1) hardware
    surface. The sim-specific fields
    (``step_idx``..``truncated``) were added when
    ``SimRunner`` adopted per-step tick semantics; hardware leaves
    them at their defaults (``None``), so a hardware tick serialises
    identically to v1 under ``model_dump(exclude_none=True)``.

    Attributes:
        stamp_ns: Tick wall-clock timestamp in nanoseconds (tick start).
        tick_idx: 0-indexed tick counter within a run.
        sensors_ms: ``SensorReader.read_latest`` total wall-time.
        world_state_ms: ``WorldStateAggregator.snapshot`` wall-time.
        inference_ms: ``Skill.step`` wall-time (the chunk dispatch cost,
            not the full chunked inference — see ``ChunkedExecutor``).
        safety_ms: Safety check wall-time.
        hal_ms: ``HAL.send_action`` wall-time.
        tick_ms: End-to-end tick wall-time including the rate-limiter
            overhead.
        chunk_index: Index of the action played out from a chunked
            executor. ``None`` for non-chunked skills.
        safety_violations: List of safety-violation reason strings emitted
            during this tick. Non-empty implies the action was either
            clamped or dropped per the safety policy.
        action_applied: ``False`` when the
            ``DeadlineOverrunPolicy`` was ``drop`` and the runner
            elected not to publish this tick's action, **or** when a sim
            tick is the reset-tick between episodes (no inference / env
            step happened).
        step_idx: 0-indexed step within the current episode. Set by
            ``SimRunner`` on step-ticks; ``None`` on hardware ticks
            and on sim reset-ticks.
        episode_idx: 0-indexed episode within the current run. Set by
            ``SimRunner`` on every tick (including reset-ticks);
            ``None`` on hardware ticks.
        reward: Env step reward for this tick. Set by ``SimRunner``
            on step-ticks; ``None`` on hardware ticks and reset-ticks.
        terminated: Whether the env signalled natural termination this
            tick. Set by ``SimRunner``; ``None`` elsewhere.
        truncated: Whether the env hit its step budget this tick. Set by
            ``SimRunner``; ``None`` elsewhere.
        trace_context: Full W3C ``traceparent`` for this tick's
            ``rskill.tick`` span, in the form
            ``00-<trace_id_hex>-<span_id_hex>-<flags_hex>``. Optional —
            set by the runner when an OTel context is active so offline
            consumers (dataset writers, post-hoc analysers) can resume
            the trace without re-deriving it from the live span. Default
            ``None`` for byte-identical v1 JSON under
            ``model_dump(exclude_none=True)``.
    """

    model_config = ConfigDict(extra="forbid")

    stamp_ns: int = Field(ge=0)
    tick_idx: int = Field(ge=0)
    sensors_ms: float = Field(default=0.0, ge=0)
    world_state_ms: float = Field(default=0.0, ge=0)
    inference_ms: float = Field(default=0.0, ge=0)
    safety_ms: float = Field(default=0.0, ge=0)
    hal_ms: float = Field(default=0.0, ge=0)
    tick_ms: float = Field(ge=0)
    chunk_index: int | None = None
    safety_violations: list[str] = Field(default_factory=list)
    action_applied: bool = True
    # Sim-only fields. Default None so hardware ticks
    # round-trip byte-identically with v1 JSON under exclude_none=True.
    step_idx: int | None = Field(default=None, ge=0)
    episode_idx: int | None = Field(default=None, ge=0)
    reward: float | None = None
    terminated: bool | None = None
    truncated: bool | None = None
    # OTel design doc §7 P1: persist the W3C traceparent for offline
    # consumers. The value at runtime is the live span's parent — the
    # field is purely a serialised escape hatch for dataset writers /
    # openral replay. Always optional so existing JSON round-trips under
    # exclude_none=True.
    trace_context: str | None = None


class RunResult(BaseModel):
    """Aggregated summary returned by ``InferenceRunner.run``.

    Attributes:
        n_ticks: Total ticks executed.
        success: Task success when the runner has a success signal (sim,
            scripted goal). ``None`` for open-ended hardware runs.
        budget_violations: Count of ticks whose ``tick_ms`` exceeded the
            rSkill manifest's ``RSkillLatencyBudget.per_chunk_ms``.
        avg_inference_ms: Mean of ``TickResult.inference_ms``.
        p99_inference_ms: 99th-percentile of ``TickResult.inference_ms``.
        avg_tick_ms: Mean of ``TickResult.tick_ms``.
        p99_tick_ms: 99th-percentile of ``TickResult.tick_ms``.
        trace_id: OTel trace id (hex) of the run's root span. ``None`` when
            tracing is not configured.
        save_dir: Directory where artefacts were written, when configured.
        metadata: Free-form metadata (runner id, host, git SHA, …).
    """

    model_config = ConfigDict(extra="forbid")

    n_ticks: int = Field(ge=0)
    success: bool | None = None
    budget_violations: int = Field(default=0, ge=0)
    avg_inference_ms: float = Field(default=0.0, ge=0)
    p99_inference_ms: float = Field(default=0.0, ge=0)
    avg_tick_ms: float = Field(default=0.0, ge=0)
    p99_tick_ms: float = Field(default=0.0, ge=0)
    trace_id: str | None = None
    save_dir: str | None = None
    metadata: dict[str, object] = Field(default_factory=dict)


# ─── Failure evidence ────────────────────────────────────────────


class _FailureEvidenceBase(BaseModel):
    """Common base for every ``FailureEvidence`` variant.

    Each variant declares ``kind: Literal["..."] = "..."`` as the
    discriminator field. Subclasses must set ``kind`` to the exact
    string the union dispatcher matches on.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)


class TimeoutEvidence(_FailureEvidenceBase):
    """Evidence for ``KIND_TIMEOUT`` — an operation missed its deadline.

    Attributes:
        kind: Discriminator (always ``"timeout"``).
        operation: Short name of the operation that timed out (e.g.
            ``"skill.step"``, ``"hal.read_state"``, ``"reasoner.tick"``).
        deadline_s: Configured deadline in seconds.
        elapsed_s: Actual elapsed wall-clock time in seconds.
    """

    kind: Literal["timeout"] = "timeout"
    operation: str
    deadline_s: float = Field(gt=0)
    elapsed_s: float = Field(ge=0)


class ForceEvidence(_FailureEvidenceBase):
    """Evidence for ``KIND_FORCE`` — measured force exceeded a safety limit.

    Attributes:
        kind: Discriminator (always ``"force"``).
        joint_or_ee: Name of the joint or end-effector that tripped the limit.
        measured_n: Measured (or estimated) value, in ``unit``.
        limit_n: Configured ceiling, in ``unit``.
        unit: ``"N"`` for a force, ``"Nm"`` for a joint torque — the safety
            kernel's external-torque observer reports per-joint N·m (#373).
    """

    kind: Literal["force"] = "force"
    joint_or_ee: str
    measured_n: float
    limit_n: float = Field(gt=0)
    unit: Literal["N", "Nm"] = "N"


class WorkspaceEvidence(_FailureEvidenceBase):
    """Evidence for ``KIND_WORKSPACE`` — EE pose left the safety AABB.

    Attributes:
        kind: Discriminator (always ``"workspace"``).
        ee_name: End-effector that violated the box.
        measured_xyz: Measured position in metres.
        box_min: Box minimum corner (``x_min, y_min, z_min``).
        box_max: Box maximum corner (``x_max, y_max, z_max``).
    """

    kind: Literal["workspace"] = "workspace"
    ee_name: str
    measured_xyz: tuple[float, float, float]
    box_min: tuple[float, float, float]
    box_max: tuple[float, float, float]


class PerceptionStaleEvidence(_FailureEvidenceBase):
    """Evidence for ``KIND_PERCEPTION`` — a sensor frame went stale.

    Attributes:
        kind: Discriminator (always ``"perception"``).
        sensor_id: ``SensorSpec.name`` of the stale sensor, or the topic of a stale
            safety-kernel input (``/openral/world_voxels``,
            ``/openral/world_state_fast``, ``/joint_states``).
        staleness_ms: Observed age of the last frame, in milliseconds (for an input
            never received, the kernel reports the time since its activation).
        threshold_ms: Staleness threshold that was crossed, in milliseconds.
    """

    kind: Literal["perception"] = "perception"
    sensor_id: str
    staleness_ms: float = Field(ge=0)
    threshold_ms: float = Field(gt=0)


class CriticEvidence(_FailureEvidenceBase):
    """Evidence for ``KIND_CRITIC`` — a critic flagged an action below threshold.

    Attributes:
        kind: Discriminator (always ``"critic"``).
        critic_id: Identifier of the critic that fired (model id or hand-rolled).
        score: Critic output in the critic's native range.
        threshold: Configured pass threshold.
    """

    kind: Literal["critic"] = "critic"
    critic_id: str
    score: float
    threshold: float


class ControllerEvidence(_FailureEvidenceBase):
    """Evidence for ``KIND_CONTROLLER`` — a ros2_control controller faulted.

    Attributes:
        kind: Discriminator (always ``"controller"``).
        controller_name: Failing controller (e.g. ``"joint_trajectory_controller"``).
        state: Reported controller state (e.g. ``"inactive"``, ``"error"``).
        detail: Free-form detail from the controller manager.
    """

    kind: Literal["controller"] = "controller"
    controller_name: str
    state: str
    detail: str = ""


class SelfVerifyEvidence(_FailureEvidenceBase):
    """Evidence for ``KIND_SELFVERIFY`` — a self-check failed.

    Attributes:
        kind: Discriminator (always ``"selfverify"``).
        check: Short check identifier (e.g. ``"action_chunk.shape"``).
        expected: Expected value as a string.
        observed: Observed value as a string.
    """

    kind: Literal["selfverify"] = "selfverify"
    check: str
    expected: str
    observed: str


class HumanEvidence(_FailureEvidenceBase):
    """Evidence for ``KIND_HUMAN`` — a human triggered an intervention.

    Attributes:
        kind: Discriminator (always ``"human"``).
        actor: Identifier of the operator (e.g. ``"slack:alice"``, ``"gui"``).
        reason: Free-form reason given by the actor.
    """

    kind: Literal["human"] = "human"
    actor: str
    reason: str = ""


class WamEvidence(_FailureEvidenceBase):
    """Evidence for ``KIND_WAM`` — a world-action-model discrepancy.

    Attributes:
        kind: Discriminator (always ``"wam"``).
        horizon: Rollout horizon at which the discrepancy was measured.
        discrepancy: Scalar discrepancy in the WAM's native units.
        wam_id: Identifier of the WAM that fired.
    """

    kind: Literal["wam"] = "wam"
    horizon: int = Field(gt=0)
    discrepancy: float
    wam_id: str


class ReasonerTimeoutEvidence(_FailureEvidenceBase):
    """Evidence for ``KIND_REASONER_TIMEOUT`` — the LLM call missed its deadline.

    Attributes:
        kind: Discriminator (always ``"reasoner_timeout"``).
        model: Model identifier (e.g. ``"claude-opus-4-7"``).
        deadline_s: Configured deadline in seconds.
        elapsed_s: Actual elapsed wall-clock time in seconds.
    """

    kind: Literal["reasoner_timeout"] = "reasoner_timeout"
    model: str
    deadline_s: float = Field(gt=0)
    elapsed_s: float = Field(ge=0)


_COLLISION_EVIDENCE_STRING_MAX = 256


class CollisionEvidence(_FailureEvidenceBase):
    """Evidence for ``KIND_COLLISION`` — a proposed motion would collide.

    Attributes:
        kind: Discriminator (always ``"collision"``).
        collision_kind: ``"self"`` (link vs link), ``"world"`` (link vs
            obstacle) or ``"peer"`` (link vs another robot of the scene, its
            ``/openral/peer_voxels`` grid, ADR-0137).
        link_a: Robot link whose collision volume tripped the check.
        link_b_or_object: The other robot link (self-collision) or the world
            object / occupancy region (world-collision).
        horizon_step: Chunk step (horizon index) where the collision was first
            detected, or ``REACTIVE_HORIZON_STEP`` (``-1``) when the hit is a
            REACTIVE one — the robot's *measured* configuration already
            collides, so no prediction step is involved. The C++ safety kernel
            emits ``-1`` for that check (``check_config(q_meas, -1)`` in
            ``cpp/openral_safety_kernel/src/lifecycle_kernel.cpp``); it is the
            common case for Cartesian control modes, whose reactive
            measured-state check is the guaranteed floor.
        min_distance_m: Signed minimum distance at detection, in metres
            (negative means interpenetration). ``-sys.float_info.max`` (the C++
            kernel's ``lowest()``) means no distance was evaluated: a pair the
            kernel could not evaluate, or the contact-force gate, which has no
            geometric pair. Never a depth.
        joint_positions_rad: The configuration the kernel ran forward
            kinematics on for ``horizon_step`` — the exact vector handed to
            ``forward_kinematics``, in the envelope's dof order, with mobile-base
            dofs zeroed (the kernel checks the arm in ``base_link``). This is
            what makes a stop adjudicatable: a *predicted* step's configuration
            exists in no other artifact, because it depends on the kernel's own
            damped-least-squares Jacobian, its lambda and its seed dt — so
            replaying such a stop against the measured joints reads geometry the
            kernel never checked. Empty only on a record emitted before the field
            existed: a kernel that reports a collision has a collision model by
            construction, and its FK buffer is always ``n_dof`` long.
        joint_names: Optional joint names in the exact same order as
            ``joint_positions_rad``. Missing on older records or when the
            producer cannot establish a same-length name vector.
        sweep_min_distance_m: Minimum distance over all checked pairs, including
            exempted pairs. It does not identify the pair named by the link fields.
        workspace_denial_reason: Readable reason the workspace rule did not
            tolerate the reported pair, mapped from the kernel's existing code.
        workspace_contact_active: Whether a live workspace contact region was
            active during the check, when reported by the producer. This is the
            kernel's in-tree rule, which is off when an exemption provider applies
            workspace contact (ADR-0121), so it reads ``False`` on every provider stop.
        workspace_declaration_live: Whether the grasp declaration's workspace was live
            at the stop, whoever applies it (the in-tree rule or a provider). ``False``
            with a declared workspace means it had lapsed or been dropped. ``None`` from
            a producer that predates the field.
        grasp_exemption_active: Whether a live grasp exemption was active during
            the check, when reported by the producer.
        grasp_exemption_source: Which grasp exemption the check ran under (ADR-0121):
            ``region`` (ADR-0115), ``tracked`` (in-tree K2), ``provider`` (an exemption
            provider replacing the region) or ``none``; ``None`` from a producer that
            predates it. Backward-compatible addition.
        grasp_exemption_provider: The provider's name when ``grasp_exemption_source`` is
            ``provider``. Backward-compatible addition.
        depth_is_box_bound: Whether ``min_distance_m`` reports a bounding-box
            lower bound instead of a tight-geometry distance.
        place_allowance_active: Whether the ADR-0097 place-approach allowance was
            active at the stop (disclosure, never justification). ``None`` from a
            producer that predates the field.
        place_target: The place declaration's target while that allowance is active;
            present only when ``place_allowance_active`` is true.
        payload_evidence_kind: Attached-payload source kind from the accepted
            attachment wire, only when the reported pair is a carried payload.
        payload_evidence_ref: Producer reference paired with
            ``payload_evidence_kind``, when present and bounded.
        world_grid_origin_m: Base-frame position of voxel ``(0,0,0)``'s minimum
            corner in the occupancy grid **this check ran against**, when the
            other party is a world voxel; ``None`` otherwise and on any
            producer that predates the field. The kernel names its cell only
            as ``voxel_<n>``, an index into a grid it does not republish, so a
            consumer has to pair that index with a grid of its own — and the
            published window is snapped to the source lattice, so a base drift
            across one cell boundary shifts the whole window and the same index
            names a different cell. Matching on a stamp cannot separate two
            grids inside one clock tick (`/clock` quantises every stamp in the
            graph to the tick); matching on this origin is exact.
        world_cell_center_m: Base-frame centre of that world voxel, when the other
            party is one; ``None`` otherwise and on any producer that predates the
            field. The grid's dimensions are not in the evidence, so without it the
            index names no place a reasoner or an operator can look at.
    """

    #: Sentinel ``horizon_step`` for a reactive (measured-state) collision.
    REACTIVE_HORIZON_STEP: ClassVar[int] = -1

    kind: Literal["collision"] = "collision"
    collision_kind: Literal["self", "world", "peer"]
    link_a: str
    link_b_or_object: str
    horizon_step: int = Field(ge=REACTIVE_HORIZON_STEP)
    min_distance_m: float = Field(allow_inf_nan=False)
    joint_positions_rad: list[float] = Field(default_factory=list)
    joint_names: list[str] | None = None
    sweep_min_distance_m: float | None = Field(default=None, allow_inf_nan=False)
    workspace_denial_reason: (
        Literal[
            "not_applicable_or_exempt",
            "not_hand_link",
            "hand_speed_over_limit_or_unknown",
            "hand_lead_over_limit_or_unknown",
            "cell_center_outside_workspace",
            "cell_unexplained",
        ]
        | None
    ) = None
    workspace_contact_active: bool | None = None
    workspace_declaration_live: bool | None = None
    grasp_exemption_active: bool | None = None
    grasp_exemption_source: Literal["region", "tracked", "provider", "none"] | None = None
    grasp_exemption_provider: str | None = Field(
        default=None, min_length=1, max_length=_COLLISION_EVIDENCE_STRING_MAX
    )
    depth_is_box_bound: bool | None = None
    place_allowance_active: bool | None = None
    place_target: str | None = Field(
        default=None, min_length=1, max_length=_COLLISION_EVIDENCE_STRING_MAX
    )
    payload_evidence_kind: str | None = Field(
        default=None, min_length=1, max_length=_COLLISION_EVIDENCE_STRING_MAX
    )
    payload_evidence_ref: str | None = Field(
        default=None, min_length=1, max_length=_COLLISION_EVIDENCE_STRING_MAX
    )
    world_grid_origin_m: tuple[float, float, float] | None = None
    world_cell_center_m: tuple[float, float, float] | None = None

    @field_validator("joint_positions_rad")
    @classmethod
    def _joint_positions_are_finite(cls, values: list[float]) -> list[float]:
        if any(not math.isfinite(value) for value in values):
            raise ValueError("joint_positions_rad must contain only finite values")
        return values

    @model_validator(mode="after")
    def _diagnostic_fields_match_the_reported_configuration(self) -> Self:
        if self.joint_names is not None:
            if len(self.joint_names) != len(self.joint_positions_rad):
                raise ValueError("joint_names must pair one-to-one with joint_positions_rad")
            if any(
                not name.strip() or len(name) > _COLLISION_EVIDENCE_STRING_MAX
                for name in self.joint_names
            ):
                raise ValueError(
                    "joint_names must be nonblank strings of at most "
                    f"{_COLLISION_EVIDENCE_STRING_MAX} characters"
                )
        if (self.payload_evidence_kind is None) != (self.payload_evidence_ref is None):
            raise ValueError(
                "payload_evidence_kind and payload_evidence_ref must be present together"
            )
        if (self.grasp_exemption_source == "provider") != (
            self.grasp_exemption_provider is not None
        ):
            raise ValueError(
                "grasp_exemption_provider is present exactly when grasp_exemption_source is "
                "'provider'"
            )
        if self.place_target is not None and self.place_allowance_active is not True:
            raise ValueError("place_target is present only while place_allowance_active is true")
        return self

    @property
    def is_reactive(self) -> bool:
        """``True`` when the hit came from the measured-state (reactive) check."""
        return self.horizon_step == CollisionEvidence.REACTIVE_HORIZON_STEP


class ObjectQueryObservation(BaseModel):
    """One refused observation attempt behind an object-query failure.

    Attributes:
        camera: Camera that produced the observation.
        stamp_ns: Source-clock stamp of the observation.
        reason: Bounded tracker refusal code.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    camera: str = Field(min_length=1, max_length=128)
    stamp_ns: int = Field(ge=0)
    reason: str = Field(min_length=1, max_length=128)


class ObjectQueryEvidence(_FailureEvidenceBase):
    """Evidence for ``KIND_OBJECT_QUERY`` — a standing object query could not be resolved.

    Issue #418 Addendum G. The World State tracker publishes it on
    ``/openral/failure/world_state`` when a query stays ``UNRESOLVED`` for its search
    start or its search budget is spent. The reasoner uses the bounded dispatch-attempt
    budget; exhaustion leaves the active task stopped without a human handoff. The typed
    failure is ``ROSObjectNotInMemory`` (``to_exception``).

    Attributes:
        kind: Discriminator (always ``"object_query"``).
        escalation: ``"unresolved"`` or ``"exhausted"``.
        goal_id: Tracker goal (``"<grasp|place>:<target_id>@<stamp_ns>"``), suffixed
            with ``#<invocation_id>`` when received through the ExecuteRskill action.
        query_id: The query's key within the goal.
        label: The query's open-vocabulary label.
        role: What the object is to the task.
        waited_s: Source seconds the current search has run.
        attempts: Detection requests the tracker spent on the query in this goal.
        reason: Last geometry, workspace, or search failure reason.
        invocation_id: ExecuteRskill action goal UUID that owns the declaration.
        workspace: Declared grasp workspace, when present.
        observations: Last bounded observation attempts with their refusal reasons.
        last_seen: The last lost match's box, a search prior only (never kernel
            geometry); ``None`` if never seen.

    Example:
        >>> ev = ObjectQueryEvidence(
        ...     escalation="exhausted",
        ...     goal_id="grasp:obj:orange@1",
        ...     query_id="0",
        ...     label="orange",
        ...     role=ObjectRole.TARGET,
        ...     waited_s=60.0,
        ...     attempts=9,
        ... )
        >>> type(ev.to_exception()).__name__
        'ROSObjectNotInMemory'
    """

    kind: Literal["object_query"] = "object_query"
    escalation: Literal["unresolved", "exhausted"]
    goal_id: str = Field(min_length=1)
    query_id: str
    label: str = Field(min_length=1)
    role: ObjectRole
    waited_s: float = Field(ge=0.0, allow_inf_nan=False)
    attempts: int = Field(ge=0)
    reason: str = Field(default="object_not_found", min_length=1, max_length=128)
    invocation_id: str = Field(default="", pattern=r"^(?:[0-9a-f]{32})?$")
    workspace: PlaceRegion | None = None
    observations: list[ObjectQueryObservation] = Field(default_factory=list, max_length=8)
    last_seen: PlaceRegion | None = None

    def to_exception(self) -> ROSObjectNotInMemory:
        """The typed failure this evidence records (CLAUDE.md §5)."""
        return ROSObjectNotInMemory(
            f"object query {self.escalation}: {self.label!r} ({self.role.value}, query "
            f"{self.goal_id}/{self.query_id}) not resolved after {self.waited_s:.1f} s and "
            f"{self.attempts} detection attempt(s); reason={self.reason}"
        )


class GraspOutcomeEvidence(_FailureEvidenceBase):
    """Evidence for ``KIND_GRASP_OUTCOME`` — one hand's close ended without an ATTACH.

    Issue #353. The HAL vision attachment bridge publishes it on
    ``/openral/failure/hal`` once per close whose command left the close band before the
    gripper trigger confirmed an ATTACH (``outcome="miss"``), and once per hand whose run
    of misses an ATTACH ends (``outcome="attach"``, the recovery): that hand's own ATTACH,
    or another hand attaching the same declared target. A first-try ATTACH that ends no
    run publishes nothing. It is task evidence for the reasoner, never a
    safety signal: the robot is safe, the task is not progressing. Nothing in the HAL acts
    on it; the reasoner reflects on it (``openral_reasoner.context.reflect_on_grasp_miss``).

    Attributes:
        kind: Discriminator (always ``"grasp_outcome"``).
        outcome: ``"miss"`` (the close ended with nothing attached) or ``"attach"`` (this
            hand's run of misses ended: it, or another hand, attached the target).
        gripper_joint: The gripper joint whose trigger ran the close (manifest name).
        jaw_link: That joint's child link, the name a ``GraspTargetRef.contact_links``
            entry uses for this hand.
        hand_link: The link the trigger measures the pinch on (the attach link).
        consecutive_misses: This hand's run of misses on one target, this one included for
            ``"miss"``; the run the ATTACH ended for ``"attach"``. A miss on a different
            target (or an undeclared one after a declared one) starts a new run.
        target_id: The live grasp declaration's ``target_id`` when it named this hand's
            jaw link; ``""`` when no declaration named it (an undeclared close).
        region_armed: Whether that declaration carried a producer-measured region when
            the close ended.
        short_of_command: The trigger's last ``|q - closed| - |command - closed|``, in
            the gripper joint's own units (how far the jaw stopped short of the command;
            negative = past it); ``None`` before any classified sample.
        settle_spread: The trigger's last settle-window position spread, in the joint's
            units; ``None`` before any classified sample.

    Example:
        >>> ev = GraspOutcomeEvidence(
        ...     outcome="miss",
        ...     gripper_joint="left_gripper",
        ...     jaw_link="openarm_left_finger_pair",
        ...     hand_link="openarm_left_link7",
        ...     consecutive_misses=1,
        ...     target_id="cell:pick_box",
        ...     short_of_command=0.031,
        ... )
        >>> ev.kind, ev.region_armed
        ('grasp_outcome', False)
    """

    kind: Literal["grasp_outcome"] = "grasp_outcome"
    outcome: Literal["miss", "attach"]
    # Unconstrained like the JointSpec names and GraspDeclaration.target_id they copy: the
    # HAL builds this on its joint-state path, where a refusal must not be possible. The
    # bounds below hold by construction there (the trigger only classifies finite samples).
    gripper_joint: str
    jaw_link: str
    hand_link: str
    consecutive_misses: int = Field(ge=1)
    target_id: str = ""
    region_armed: bool = False
    short_of_command: float | None = Field(default=None, allow_inf_nan=False)
    settle_spread: float | None = Field(default=None, ge=0.0, allow_inf_nan=False)


class SuppressedSummaryEvidence(_FailureEvidenceBase):
    """Evidence for ``KIND_SUPPRESSED_SUMMARY`` — rolling rate-limit roll-up.

    Emitted at ~1 Hz by ``openral_observability.FailureBusPublisher``
    when one or more ``(kind, severity)`` buckets dropped events during
    the past window.

    Attributes:
        kind: Discriminator (always ``"suppressed_summary"``).
        window_s: Length of the summarized window, in seconds.
        kinds: Parallel array of suppressed ``KIND_*`` values.
        severities: Parallel array of suppressed ``SEVERITY_*`` values.
        counts: Parallel array of dropped-event counts per bucket.
    """

    kind: Literal["suppressed_summary"] = "suppressed_summary"
    window_s: float = Field(gt=0)
    kinds: list[int] = Field(default_factory=list)
    severities: list[int] = Field(default_factory=list)
    counts: list[int] = Field(default_factory=list)

    @model_validator(mode="after")
    def _check_parallel_arrays(self) -> SuppressedSummaryEvidence:
        """Enforce that ``kinds`` / ``severities`` / ``counts`` are parallel."""
        if not (len(self.kinds) == len(self.severities) == len(self.counts)):
            msg = (
                "SuppressedSummaryEvidence requires parallel arrays "
                f"(kinds={len(self.kinds)}, severities={len(self.severities)}, "
                f"counts={len(self.counts)})"
            )
            raise ROSConfigError(msg)
        return self


FailureEvidence: TypeAlias = (
    TimeoutEvidence
    | ForceEvidence
    | WorkspaceEvidence
    | PerceptionStaleEvidence
    | CriticEvidence
    | ControllerEvidence
    | SelfVerifyEvidence
    | HumanEvidence
    | WamEvidence
    | ReasonerTimeoutEvidence
    | CollisionEvidence
    | ObjectQueryEvidence
    | GraspOutcomeEvidence
    | SuppressedSummaryEvidence
)
"""Discriminated union for ``FailureTrigger.evidence_json`` payloads.

The discriminator field is ``kind`` (a string Literal on each variant).
Consumers decode an incoming ``evidence_json`` string with::

    from pydantic import TypeAdapter
    from openral_core import FailureEvidence

    evidence = TypeAdapter(FailureEvidence).validate_json(msg.evidence_json)

Producers serialize via ``evidence.model_dump_json()``.

The union mirrors the ``KIND_*`` constants on
``openral_msgs/msg/FailureTrigger``. Adding a new
variant requires adding a new ``KIND_*`` constant to the IDL.
"""


# ─── Compliance records ──────────────────────────────────────────
#
# The record kinds the compliance recorder writes to the on-robot log and
# exports as OTLP log records (issue #467, ADR-0125). Retention floors carry
# the EU Machinery Regulation 2023/1230 Annex III §1.1.9 / §1.2.1(f) duties
# (5-year intervention and safety-software trace) and the AI Act Art. 19 /
# 26(6) six-month log minimum. Unit and org identity ride on the OTel resource
# (``openral.unit.serial``, ``openral.org.id``), not on each record.


class RetentionClass(StrEnum):
    """Retention class of a compliance record; its floor is ``RETENTION_FLOOR_DAYS``.

    A record's class follows from its kind (``ComplianceRecord.retention_class``);
    callers never set it. Org policy may keep records longer, never shorter.
    """

    AI_LOG_6M = "ai_log_6m"
    """AI Act Art. 19(1) / 26(6): logs kept at least six months."""
    MR_SAFETY_DECISION_1Y = "mr_safety_decision_1y"
    """Safety-related decision data, one year (product policy, see ADR-0125)."""
    MR_TRACE_5Y = "mr_trace_5y"
    """MR Annex III §1.2.1(f): intervention and safety-software trace, five years."""
    INCIDENT_10Y = "incident_10y"
    """Incident records feeding technical documentation, ten years."""
    TELEMETRY_RAW = "telemetry_raw"
    """Raw telemetry; not a compliance record, no floor."""


RETENTION_FLOOR_DAYS: Mapping[RetentionClass, int] = MappingProxyType(
    {
        RetentionClass.AI_LOG_6M: 184,  # longest six calendar months
        RetentionClass.MR_SAFETY_DECISION_1Y: 366,  # a year spanning 29 Feb
        RetentionClass.MR_TRACE_5Y: 1827,  # 5 * 365 + 2 leap days
        RetentionClass.INCIDENT_10Y: 3653,
        RetentionClass.TELEMETRY_RAW: 0,
    }
)
"""Minimum days a record of each class is kept before it may be deleted.

Example:
    >>> RETENTION_FLOOR_DAYS[RetentionClass.MR_TRACE_5Y]
    1827
"""

_HEX32 = r"^[0-9a-f]{32}$"
_INT64_MAX = 2**63 - 1  # OTLP int attributes are int64
_TRACEPARENT = re.compile(r"^[0-9a-f]{2}-([0-9a-f]{32})-([0-9a-f]{16})-[0-9a-f]{2}$")
_HEX64 = r"^[0-9a-f]{64}$"


def trace_ids_from_wire(wire: str) -> tuple[str | None, str | None]:
    """``(trace_id, span_id)`` from a wire trace field: traceparent, raw 32 hex, or ``""``.

    The forms ``FailureTrigger`` / ``SafetyStatus`` (traceparent), ``Tick`` (raw hex) and an
    unset field (``""``) carry (ISSUE-109). The one parser compliance records use.

    Raises:
        ValueError: ``wire`` is none of those forms.

    Example:
        >>> trace_ids_from_wire("00-" + "a" * 32 + "-" + "b" * 16 + "-01")[1]
        'bbbbbbbbbbbbbbbb'
        >>> trace_ids_from_wire("")
        (None, None)
    """
    if wire == "":
        return None, None
    if match := _TRACEPARENT.match(wire):
        return match[1], match[2]
    if re.fullmatch(_HEX32, wire):
        return wire, None
    raise ValueError(f"not a trace id or W3C traceparent: {wire[:64]!r}")


ACTOR_KEY_ENV = "OPENRAL_ACTOR_KEY"
"""The deployer-held key operator identities are pseudonymised under (``Actor.actor_id``)."""


def pseudonymous_actor_id(identity: str, key: str) -> str:
    """HMAC-SHA256 hex of an operator identity under the deployer's key.

    The same operator maps to the same id within one deployer, so interventions can be
    attributed on an authority's request, while the record itself holds no name: only the
    deployer, who holds ``key``, can link the id back (GDPR Art. 4(5) pseudonymisation).

    Raises:
        ValueError: ``identity`` or ``key`` is empty.

    Example:
        >>> len(pseudonymous_actor_id("alice", "deployer-secret"))
        64
    """
    if not identity or not key:
        raise ValueError("pseudonymous_actor_id needs a non-empty identity and key")
    return hmac.new(key.encode(), identity.encode(), hashlib.sha256).hexdigest()


class Actor(BaseModel):
    """Who performed an intervention, without naming them.

    Attributes:
        channel_label: The channel the action came through, as configured on
            the producing node (``"pendant"``, ``"dashboard"``, ``"slack"``).
        actor_id: Pseudonymous operator id: HMAC-SHA256 hex of the operator
            identity under an org key the deployer holds. ``None`` when the
            channel cannot identify the operator.

    Example:
        >>> Actor(channel_label="pendant").actor_id is None
        True
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    channel_label: str = Field(min_length=1)
    actor_id: str | None = Field(default=None, pattern=_HEX64)


class SoftwareComponent(BaseModel):
    """One installed software component, for MR Annex III §1.1.9 identification.

    Attributes:
        name: Component name (package, rSkill id, model id, firmware).
        version: Version or revision string as installed.
        sha256: Content digest, when the component is a file or weight set.
        safety_relevant: True for software necessary for the machine to
            operate safely (the safety kernel, its envelope, safety rSkills).
        signature_ok: Signature verification result; ``None`` until signing
            exists (CLAUDE.md §3 rSkill provenance).
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str = Field(min_length=1)
    version: str = Field(min_length=1)
    sha256: str | None = Field(default=None, pattern=_HEX64)
    safety_relevant: bool = False
    signature_ok: bool | None = None


class _ComplianceRecordBase(BaseModel):
    """Envelope shared by every ``ComplianceRecord`` kind.

    Attributes:
        schema_version: Version of this record kind's schema.
        record_id: Unique record id, 32 lowercase hex (a UUID's hex form).
        stream_id: The emitter that wrote the record (one per process, fresh on restart).
        seq: Gap-free sequence number within ``stream_id``; a gap is a lost record, a
            new ``stream_id`` is a new process.
        ts_ns: Event time, UTC nanoseconds since the Unix epoch.
        clock_source: How the producing host's clock was disciplined.
        trace_id: OTel trace id, 32 hex, when the event ran under a span.
        span_id: OTel span id, 16 hex.
        parent_record_id: The record this one was caused by (a kernel stop
            caused by a plan decision, say).
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    _retention: ClassVar[RetentionClass]

    schema_version: Literal["0.1"] = "0.1"
    record_id: str = Field(pattern=_HEX32)
    stream_id: str | None = Field(default=None, pattern=_HEX32)
    seq: int = Field(ge=0, le=_INT64_MAX)
    ts_ns: int = Field(ge=0, le=_INT64_MAX)
    clock_source: Literal["ptp", "ntp", "monotonic_unsynced"]
    trace_id: str | None = Field(default=None, pattern=_HEX32)
    span_id: str | None = Field(default=None, pattern=r"^[0-9a-f]{16}$")
    parent_record_id: str | None = Field(default=None, pattern=_HEX32)

    @model_validator(mode="before")
    @classmethod
    def _normalise_trace_context(cls, data: object) -> object:
        """Accept the wire forms of ``trace_id``: a W3C traceparent, raw hex, or ``""``.

        ``FailureTrigger`` / ``SafetyStatus`` carry a full traceparent, ``Tick`` raw hex
        and an unset field is ``""`` (ISSUE-109); the envelope stores the 32-hex id and
        takes ``span_id`` from the traceparent when none is given.
        """
        if not isinstance(data, dict):
            return data
        trace_id = data.get("trace_id")
        if not isinstance(trace_id, str):
            return data
        try:
            parsed_trace, parsed_span = trace_ids_from_wire(trace_id)
        except ValueError:
            return data  # the field pattern refuses it
        return {**data, "trace_id": parsed_trace, "span_id": data.get("span_id") or parsed_span}

    @property
    def retention_class(self) -> RetentionClass:
        """The retention class this record kind is kept under."""
        return self._retention


class FailureRecord(_ComplianceRecordBase):
    """A ``FailureTrigger`` from the failure bus.

    Attributes:
        kind: Discriminator (always ``"failure"``).
        source: Failure-bus topic suffix (``/openral/failure/<source>``).
        failure_kind: ``FailureTrigger.KIND_*`` value.
        severity: ``FailureTrigger.SEVERITY_*`` value (0 info … 3 abort).
        evidence: Decoded ``evidence_json``; ``None`` when the producer sent none.
        rskill_id: The rSkill running when the failure fired.

    Example:
        >>> FailureRecord(
        ...     record_id="0" * 32,
        ...     seq=1,
        ...     ts_ns=0,
        ...     clock_source="ntp",
        ...     source="safety",
        ...     failure_kind=7,
        ...     severity=3,
        ...     trace_id="00-" + "a" * 32 + "-" + "b" * 16 + "-01",
        ... ).span_id
        'bbbbbbbbbbbbbbbb'
    """

    _retention = RetentionClass.AI_LOG_6M

    kind: Literal["failure"] = "failure"
    source: Literal["hal", "sensor", "rskill", "safety", "wam", "critic", "world_state"]
    failure_kind: int = Field(ge=0, le=255)
    severity: int = Field(ge=0, le=3)
    evidence: FailureEvidence | None = Field(default=None, discriminator="kind")
    rskill_id: str | None = None


class SafetyStopRecord(_ComplianceRecordBase):
    """The machine was stopped by a safety function or a person.

    Attributes:
        kind: Discriminator (always ``"safety_stop"``).
        trigger_source: What commanded the stop.
        drop_reason: ``SafetyStatus.drop_reason`` code (a ``KIND_*`` or ``DROP_*``).
        detail: Human-readable detail, as on ``SafetyStatus.detail``.
        evidence: Typed evidence for the stop, when the producer sent it.
        stop_cmd_ts_ns: When the stop was commanded.
        halt_ts_ns: When motion was confirmed stopped, when known.
        latched: Whether the stop latched (needs a reset to clear).
        rskill_id: The rSkill running at the stop.
        risk_ref: Hazard-log entry id this stop class maps to, when known.

    Example:
        >>> SafetyStopRecord(
        ...     record_id="0" * 32,
        ...     seq=2,
        ...     ts_ns=0,
        ...     clock_source="ntp",
        ...     trigger_source="human",
        ...     latched=True,
        ... ).retention_class
        <RetentionClass.MR_SAFETY_DECISION_1Y: 'mr_safety_decision_1y'>
    """

    _retention = RetentionClass.MR_SAFETY_DECISION_1Y

    kind: Literal["safety_stop"] = "safety_stop"
    trigger_source: Literal["kernel", "human", "hardware", "deadman", "watchdog", "supervisor"]
    drop_reason: int | None = Field(default=None, ge=0, le=255)
    detail: str = ""
    evidence: FailureEvidence | None = Field(default=None, discriminator="kind")
    stop_cmd_ts_ns: int | None = Field(default=None, ge=0, le=_INT64_MAX)
    halt_ts_ns: int | None = Field(default=None, ge=0, le=_INT64_MAX)
    latched: bool
    rskill_id: str | None = None
    risk_ref: str | None = None


class SafetyDecisionRecord(_ComplianceRecordBase):
    """One safety-kernel verdict on an action chunk.

    Every ``scale`` and ``drop`` is recorded; ``pass`` verdicts are sampled at 1 Hz.

    Attributes:
        kind: Discriminator (always ``"safety_decision"``).
        decision: The verdict.
        check_name: The check that decided (``"collision"``, ``"workspace"``…).
        rskill_id: The rSkill whose chunk was checked.
        chunk_index: Index of the checked chunk within the goal.
        inputs_digest: SHA-256 hex over the verdict's inputs, when recorded.

    Example:
        >>> SafetyDecisionRecord(
        ...     record_id="0" * 32,
        ...     seq=3,
        ...     ts_ns=0,
        ...     clock_source="ptp",
        ...     decision="drop",
        ...     check_name="collision",
        ... ).decision
        'drop'
    """

    _retention = RetentionClass.MR_SAFETY_DECISION_1Y

    kind: Literal["safety_decision"] = "safety_decision"
    decision: Literal["pass", "scale", "drop"]
    check_name: str = Field(min_length=1)
    rskill_id: str | None = None
    chunk_index: int | None = Field(default=None, ge=0)
    inputs_digest: str | None = Field(default=None, pattern=_HEX64)


class PlanDecisionRecord(_ComplianceRecordBase):
    """A reasoner tool call that led, or could lead, to motion.

    Attributes:
        kind: Discriminator (always ``"plan_decision"``).
        model: Reasoner model id as served (``reasoner.model``).
        tool: Tool name called.
        rskill_id: rSkill the call dispatched, when it dispatched one.
        ladder_rung: Replanning-ladder rung the call came from.
        prompt_digest: SHA-256 hex of the prompt; the prompt itself stays in the trace.
        mission_task_id: Mission task the call served.

    Example:
        >>> PlanDecisionRecord(
        ...     record_id="0" * 32,
        ...     seq=4,
        ...     ts_ns=0,
        ...     clock_source="ntp",
        ...     model="claude-opus-4-8",
        ...     tool="execute_rskill",
        ...     ladder_rung="initial",
        ... ).tool
        'execute_rskill'
    """

    _retention = RetentionClass.MR_SAFETY_DECISION_1Y

    kind: Literal["plan_decision"] = "plan_decision"
    model: str = Field(min_length=1)
    tool: str = Field(min_length=1)
    rskill_id: str | None = None
    ladder_rung: Literal[
        "initial", "retry", "param_tweak", "substitute_skill", "goal_replan", "human_handoff"
    ]
    prompt_digest: str | None = Field(default=None, pattern=_HEX64)
    mission_task_id: str | None = None


class InterventionRecord(_ComplianceRecordBase):
    """A software, configuration or operator intervention (MR Annex III §1.1.9).

    Attributes:
        kind: Discriminator (always ``"intervention"``).
        intervention_kind: What was done.
        actor: Who did it, pseudonymously.
        channel: The path it came through; ``"unknown"`` when nothing announced it.
        legitimate: Whether the intervention was authorised; ``None`` when the
            path cannot tell (a reset through a channel without identity).
        before_digest: SHA-256 hex of the changed artefact before.
        after_digest: SHA-256 hex after.
        diff_ref: Where the full diff is kept, when it is kept elsewhere.

    Example:
        >>> InterventionRecord(
        ...     record_id="0" * 32,
        ...     seq=5,
        ...     ts_ns=0,
        ...     clock_source="ntp",
        ...     intervention_kind="estop_reset",
        ...     actor=Actor(channel_label="pendant"),
        ...     channel="pendant",
        ...     legitimate=None,
        ... ).retention_class
        <RetentionClass.MR_TRACE_5Y: 'mr_trace_5y'>
    """

    _retention = RetentionClass.MR_TRACE_5Y

    kind: Literal["intervention"] = "intervention"
    intervention_kind: Literal[
        "estop_reset",
        "override",
        "reject_plan",
        "config_change",
        "software_update",
        "weights_update",
        "param_set",
        "retention_delete",
    ]
    actor: Actor
    channel: Literal[
        "local", "remote", "ota", "dashboard", "pendant", "chatops", "system", "cli", "unknown"
    ]
    legitimate: bool | None
    before_digest: str | None = Field(default=None, pattern=_HEX64)
    after_digest: str | None = Field(default=None, pattern=_HEX64)
    diff_ref: str | None = None


class SoftwareInventoryRecord(_ComplianceRecordBase):
    """The software installed on the unit, written at bringup and on any change.

    Attributes:
        kind: Discriminator (always ``"software_inventory"``).
        components: Every installed component.

    Example:
        >>> SoftwareInventoryRecord(
        ...     record_id="0" * 32,
        ...     seq=6,
        ...     ts_ns=0,
        ...     clock_source="ntp",
        ...     components=[
        ...         SoftwareComponent(
        ...             name="openral_safety_kernel", version="0.9.0", safety_relevant=True
        ...         )
        ...     ],
        ... ).components[0].safety_relevant
        True
    """

    _retention = RetentionClass.MR_TRACE_5Y

    kind: Literal["software_inventory"] = "software_inventory"
    components: list[SoftwareComponent] = Field(min_length=1)


class SessionRecord(_ComplianceRecordBase):
    """One period of use of the unit.

    Attributes:
        kind: Discriminator (always ``"session"``).
        start_ts_ns: Session start.
        end_ts_ns: Session end; ``None`` while open.
        run_mode: ``openral.run.mode``.
        site_id: Deployer site, when configured.
        shift: Deployer shift label, when configured.

    Example:
        >>> SessionRecord(
        ...     record_id="0" * 32,
        ...     seq=0,
        ...     ts_ns=0,
        ...     clock_source="ntp",
        ...     start_ts_ns=0,
        ...     run_mode="hardware",
        ... ).end_ts_ns is None
        True
    """

    _retention = RetentionClass.AI_LOG_6M

    kind: Literal["session"] = "session"
    start_ts_ns: int = Field(ge=0, le=_INT64_MAX)
    end_ts_ns: int | None = Field(default=None, ge=0, le=_INT64_MAX)
    run_mode: Literal["sim", "hardware"]
    site_id: str | None = None
    shift: str | None = None


class SecurityIncidentRecord(_ComplianceRecordBase):
    """A security incident or exploited vulnerability (CRA Art. 14).

    Attributes:
        kind: Discriminator (always ``"security_incident"``).
        actively_exploited: The vulnerability is known to be exploited.
        malicious_suspected: The incident is suspected to be malicious.
        summary: What happened, without personal data.

    Example:
        >>> SecurityIncidentRecord(
        ...     record_id="0" * 32,
        ...     seq=7,
        ...     ts_ns=0,
        ...     clock_source="ntp",
        ...     actively_exploited=False,
        ...     malicious_suspected=True,
        ...     summary="unexpected login on the dashboard",
        ... ).retention_class
        <RetentionClass.INCIDENT_10Y: 'incident_10y'>
    """

    _retention = RetentionClass.INCIDENT_10Y

    kind: Literal["security_incident"] = "security_incident"
    actively_exploited: bool
    malicious_suspected: bool
    summary: str = Field(min_length=1)


ComplianceRecord: TypeAlias = Annotated[
    FailureRecord
    | SafetyStopRecord
    | SafetyDecisionRecord
    | PlanDecisionRecord
    | InterventionRecord
    | SoftwareInventoryRecord
    | SessionRecord
    | SecurityIncidentRecord,
    Field(discriminator="kind"),
]
"""Discriminated union of every compliance record kind, on ``kind``.

Decode one line of the on-robot log or one OTLP log body with::

    from pydantic import TypeAdapter
    from openral_core import ComplianceRecord

    record = TypeAdapter(ComplianceRecord).validate_json(line)

Example:
    >>> from pydantic import TypeAdapter
    >>> r = TypeAdapter(ComplianceRecord).validate_python({
    ...     "kind": "session", "record_id": "0" * 32, "seq": 0, "ts_ns": 0,
    ...     "clock_source": "ntp", "start_ts_ns": 0, "run_mode": "sim"})
    >>> r.retention_class
    <RetentionClass.AI_LOG_6M: 'ai_log_6m'>
"""


# ─── Perception event metadata ───────────────────────────────────


class _PerceptionEventBase(BaseModel):
    """Common base for every ``PerceptionEventMetadata`` variant.

    Each variant declares ``kind: Literal["..."] = "..."`` as the
    discriminator field. The discriminator is identical to the
    ``/openral/perception/<kind>`` ROS 2 topic suffix the
    ``openral_runner.backends.gstreamer.perception_tee.PerceptionEventPublisher``
    publishes onto ("Topology of /openral/perception/events").
    Producers serialise via ``model_dump_json()`` and stuff the result
    into ``PromptStamped.metadata_json``; consumers decode with
    ``TypeAdapter(PerceptionEventMetadata).validate_json(...)``.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    sensor_id: str
    """``SensorSpec.name`` of the camera that emitted the event."""


class ObjectDetection2D(BaseModel):
    """A single 2D detection inside an ``ObjectsMetadata`` event.

    The 3D ``DetectedObject`` lives in ``WorldState``; the 2D
    form here is what a per-camera detector (``nvinfer``, ``tflite``,
    ``cv2``-CPU) emits before any pose lift / fusion.

    Attributes:
        label: Semantic class label as produced by the model.
        confidence: Detection confidence in ``[0, 1]``.
        bbox_xyxy: Axis-aligned bounding box in pixels
            ``(x_min, y_min, x_max, y_max)``; image origin top-left.
        det_id: Stable per-detector, per-camera identity, assigned by
            a 2D-IoU tracker at detection time so an object can be referred to and
            de-duplicated even when the 3D lift cannot run (RGB-only / no depth).
            ``-1`` means untracked (legacy detectors / single-shot). Propagated
            into ``DetectedObject.track_id`` by the lift so a physical object
            carries one id whether it appears in the camera-space ``in_view`` line
            (no depth) or the 3D ``scene_objects`` line (depth).
        contour: Optional instance outline as ``(x, y)`` pixel points, in the
            same image frame as ``bbox_xyxy`` (the metadata's ``frame_width`` x
            ``frame_height``, origin top-left), at most 64 points. Filled by
            mask-producing detectors (SAM 3) for display; ``None`` for box-only
            detectors (RT-DETR, OmDet-Turbo).
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    label: str
    confidence: float = Field(ge=0.0, le=1.0)
    bbox_xyxy: tuple[int, int, int, int]
    det_id: int = -1
    contour: list[tuple[float, float]] | None = Field(default=None, max_length=64)


class MotionMetadata(_PerceptionEventBase):
    """Perception event for ``/openral/perception/motion``.

    Emitted when a frame-difference detector measures sub-frame motion
    above a configured threshold. ``region_bbox`` is set when the
    detector localises the moving pixels (top-left origin in pixels);
    ``None`` means "motion magnitude only, no localisation."

    Attributes:
        kind: Discriminator (always ``"motion"``).
        magnitude: Mean absolute per-pixel difference, normalised to
            ``[0, 1]`` against the encoding's full-scale range.
        threshold: Magnitude threshold that fired the event.
        region_bbox: Optional bounding box ``(x_min, y_min, x_max, y_max)``
            of the moving region in pixels.
    """

    kind: Literal["motion"] = "motion"
    magnitude: float = Field(ge=0.0, le=1.0)
    threshold: float = Field(ge=0.0, le=1.0)
    region_bbox: tuple[int, int, int, int] | None = None


class ObjectsMetadata(_PerceptionEventBase):
    """Perception event for ``/openral/perception/objects``.

    Emitted by the event leg's detector element (``nvinfer`` on Jetson,
    ``tflite`` on CPU, etc.) when one or more objects are detected.

    Attributes:
        kind: Discriminator (always ``"objects"``).
        detections: Per-object 2D detections, ordered by descending
            ``confidence``.
        model_id: Identifier of the detector that fired (e.g.
            ``"yolov8n"``, ``"nvinfer:resnet50"``).
        frame_width: Pixel width of the frame the detector ran on; the
            ``bbox_xyxy`` of each detection is in this pixel space (the
            cross-frame lift scales it to the sensor's intrinsics resolution).
        frame_height: Pixel height of that frame.
        camera_frame_id: tf2 frame the source image's pixels live in (the camera's
            optical frame), from the driver's ``CameraInfo`` header. Set together with
            ``camera_intrinsics``; ``None`` (no ``CameraInfo`` reached the detector)
            means a consumer falls back to the ``SensorSpec`` named by ``sensor_id``,
            whose frame and intrinsics may be a sim stand-in on real hardware.
        camera_intrinsics: The driver's live pinhole ``K`` for that frame, at the
            ``CameraInfo``'s own resolution (the lift rescales the box to it).

    Example:
        >>> md = ObjectsMetadata(
        ...     sensor_id="top",
        ...     detections=[],
        ...     model_id="rtdetr",
        ...     frame_width=1920,
        ...     frame_height=1080,
        ...     camera_frame_id="zed_left_camera_frame_optical",
        ...     camera_intrinsics=IntrinsicsPinhole(
        ...         width=1920, height=1080, fx=1498.18, fy=1498.18, cx=936.11, cy=541.81
        ...     ),
        ... )
        >>> md.camera_frame_id
        'zed_left_camera_frame_optical'
    """

    kind: Literal["objects"] = "objects"
    detections: list[ObjectDetection2D]
    model_id: str
    frame_width: int = Field(gt=0)
    frame_height: int = Field(gt=0)
    camera_frame_id: str | None = Field(default=None, min_length=1)
    camera_intrinsics: IntrinsicsPinhole | None = None

    @model_validator(mode="after")
    def _frame_and_k_travel_together(self) -> Self:
        # A K without its frame (or the reverse) would be projected in the wrong frame.
        if (self.camera_frame_id is None) != (self.camera_intrinsics is None):
            raise ValueError("camera_frame_id and camera_intrinsics are set together or not at all")
        return self


class OcrMetadata(_PerceptionEventBase):
    """Perception event for ``/openral/perception/ocr``.

    Attributes:
        kind: Discriminator (always ``"ocr"``).
        text: Recognised text (already stripped of leading / trailing
            whitespace by the detector).
        confidence: Recogniser confidence in ``[0, 1]``.
        region_bbox: Optional bounding box ``(x_min, y_min, x_max, y_max)``
            of the recognised region in pixels.
    """

    kind: Literal["ocr"] = "ocr"
    text: str
    confidence: float = Field(ge=0.0, le=1.0)
    region_bbox: tuple[int, int, int, int] | None = None


class SceneChangeMetadata(_PerceptionEventBase):
    """Perception event for ``/openral/perception/scene_change``.

    Emitted when a histogram / structural-similarity detector measures a
    frame-to-frame distance above a configured threshold — typically
    used to wake the reasoner when the scene has changed enough to
    warrant a re-plan.

    Attributes:
        kind: Discriminator (always ``"scene_change"``).
        distance: Frame-to-frame distance in the detector's native
            metric (e.g. ``cv2.HISTCMP_CHISQR_ALT`` distance, ``1 - ssim``).
        threshold: Distance threshold that fired the event.
        metric: Identifier of the distance metric (e.g. ``"chisqr_alt"``,
            ``"1-ssim"``, ``"hellinger"``).
    """

    kind: Literal["scene_change"] = "scene_change"
    distance: float = Field(ge=0.0)
    threshold: float = Field(ge=0.0)
    metric: str


PerceptionEventMetadata: TypeAlias = (
    MotionMetadata | ObjectsMetadata | OcrMetadata | SceneChangeMetadata
)
"""Discriminated union for ``PromptStamped.metadata_json`` payloads on the
``/openral/perception/<kind>`` topics.

The discriminator field is ``kind`` (a string ``Literal`` on each
variant). Consumers decode an incoming ``metadata_json`` string with::

    from pydantic import TypeAdapter
    from openral_core import PerceptionEventMetadata

    metadata = TypeAdapter(PerceptionEventMetadata).validate_json(msg.metadata_json)

Producers serialise via ``metadata.model_dump_json()``.

The four variants map 1:1 onto the four per-kind topics fixed in
the perception-event contract (``motion``, ``objects``, ``ocr``, ``scene_change``).
Adding a new variant requires adding a new ``/openral/perception/<kind>``
topic to the contract — by design, new kinds get new topics, not a
schema bump, so subscribers can subscribe to exactly the kinds they
care about.
"""


# ─── Reasoner model registry ─────────────────────────────────────

ReasonerDialect = Literal["anthropic", "openai"]
"""Wire client an endpoint speaks — the only two the reasoner ships (ADR-0088)."""

ReasonerHosting = Literal["cloud", "managed_local", "byo_local"]
"""Where a reasoner model runs: a vendor's cloud, a server OpenRAL spawns and
manages locally, or a local server the operator brings up themselves."""

# The ``managed`` sentinel in ``ReasonerModel.default_endpoint`` means "OpenRAL
# spawns the server" rather than a fixed URL — resolved to the model's managed
# loopback endpoint (e.g. the Cosmos sidecar's ``:8901``) at client-build time.
REASONER_MANAGED_ENDPOINT: str = "managed"


class ReasonerModel(BaseModel):
    """A curated reasoner LLM — a member of ``REASONER_MODELS`` (ADR-0088).

    Membership in ``REASONER_MODELS`` with ``measured=True`` *is* the "tested for
    robotics tool calling" signal: every such entry has been validated to reliably
    emit the discriminated ``ReasonerToolCall`` union (per-skill ``execute_rskill__*``
    tools, nested ``GroundedSubtask``, ``tool_choice`` honoured). The ``*-openrouter``
    and ``*-cloud`` entries carry ``measured=False``: offered on their provider's
    declared tool and vision capability, not yet measured, and said so at runtime.
    Any other untested model is not in the registry, and is reachable only through
    the uncurated escape hatch with a warning.

    This model reorganises reasoner selection away from the location-leaking
    ``OPENRAL_REASONER_LLM_PROVIDER`` enum it replaced (ADR-0088; that spelling
    was removed in 0.3.0): the primary choice is the *model*; *where* it runs is
    the orthogonal, honest ``endpoint`` axis.

    Attributes:
        id: Catalog key (``"cosmos3-edge"``, ``"claude-opus-4-8"``). The value of
            ``OPENRAL_REASONER_MODEL``.
        display_name: Human-facing label.
        dialect: Which wire client speaks to this model (``anthropic`` uses the
            Messages API; ``openai`` uses Chat Completions — vLLM, OpenRouter,
            the Cosmos sidecar, etc. are all ``openai``).
        hosting: ``cloud`` (vendor-run), ``managed_local`` (OpenRAL spawns the
            server), or ``byo_local`` (operator-run local server).
        served_model_id: The id the *endpoint* expects, which may differ from
            ``id`` (``"openai/gpt-5.5"`` on OpenRouter, ``"nvidia/Cosmos3-Edge"``
            on the sidecar).
        default_endpoint: Vendor URL, loopback URL, the
            ``REASONER_MANAGED_ENDPOINT`` sentinel, or ``None`` (the
            dialect's vendor default — e.g. the Anthropic API).
        auth_required: Whether the resolved endpoint needs an API key.
        tool_choice: ``"required"`` forces one tool call per tick (the reasoner
            contract; Anthropic ``{"type": "any"}``); ``"auto"`` for models or
            endpoints that refuse forced tool use (the Claude 5 generation 400s
            on ``any``/``tool``). Under ``"auto"`` the client nudges once when
            the model answers in prose, then feeds a second prose reply back
            as an invalid plan. Either way a provider 400 refusing forced tool
            use downgrades the client to ``"auto"`` at runtime once an ``auto``
            retry succeeds, logged as ``reasoner.tool_choice_downgraded``.
        max_tokens_default: Optional completion-token cap applied when the
            operator sets none — bounds a metered gateway's up-front reservation
            for reasoning models (GPT-5.x), or a small local model's runaway
            tool call (Cosmos 3 Edge). ``None`` sends no cap.
        max_skill_tools: Offer at most this many skill tools per tick, ranked
            against the active mission task (``ReasonerCore.offered_palette``).
            For small models whose tool calls run away once they see many
            near-identical skill tools (Cosmos 3 Edge: 0/20 valid ticks with 14
            franka skills, 19/20 with 4; #494). ``None`` offers every
            capability-matched skill.
        min_gpu_vram_gb: VRAM floor for a comfortable local fit at the precision
            the model is served in (BF16 for ``cosmos3-edge``, the Q4_K_M tag
            for the Ollama entries). ``None`` for ``cloud`` models (not a
            local-compute question).
        required_dtype: Dtype the local runtime must support, matched against
            ``ComputeSpec.gpu_supported_dtypes``. ``None`` for cloud models and
            for a model on an operator-run server (Ollama) that picks its own.
        weights_license: Informational weights-license posture for local models
            (§1.9), e.g. ``"OpenMDW-1.1"``. ``None`` for cloud API models
            (OpenRAL never holds their weights).
        measured: ``False`` for an entry offered on its provider's declared tool
            and vision capability without a measured run against the reasoner
            bar (the ``*-openrouter`` and ``*-cloud`` sets). The client logs
            ``reasoner.model.unmeasured`` when it builds one, and ``openral doctor``
            warns.
        timeout_s: Per-call timeout for a model measured slower than its hosting
            default (10 s cloud); ``None`` keeps the default.
            ``OPENRAL_REASONER_TIMEOUT_S`` still wins.

    Example:
        >>> m = REASONER_MODELS["cosmos3-edge"]
        >>> m.dialect, m.hosting, m.auth_required
        ('openai', 'managed_local', False)
        >>> REASONER_MODELS["claude-opus-4-8"].dialect
        'anthropic'
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str = Field(min_length=1)
    display_name: str = Field(min_length=1)
    dialect: ReasonerDialect
    hosting: ReasonerHosting
    served_model_id: str = Field(min_length=1)
    default_endpoint: str | None = None
    auth_required: bool
    tool_choice: Literal["required", "auto"] = "required"
    max_tokens_default: int | None = None
    max_skill_tools: int | None = Field(default=None, ge=1)
    min_gpu_vram_gb: float | None = None
    required_dtype: QuantizationDtype | None = None
    weights_license: str | None = None
    measured: bool = True
    timeout_s: float | None = Field(default=None, gt=0)

    @property
    def is_local(self) -> bool:
        """True for ``managed_local`` / ``byo_local`` (needs local compute)."""
        return self.hosting != "cloud"


# A local ``ollama serve``: its OpenAI-compatible API on :11434, no auth. The
# default endpoint of the curated Ollama models below, and the ``ollama`` preset.
OLLAMA_BASE_URL: str = "http://localhost:11434/v1"

# Ollama Cloud (ollama.com): the same OpenAI-compatible API, hosted, with an
# ollama.com API key. The default endpoint of the ``*-cloud`` models below, and the
# ``ollama_cloud`` preset.
OLLAMA_CLOUD_BASE_URL: str = "https://ollama.com/v1"

# OpenRouter's OpenAI-compatible endpoint — the default gateway for the curated
# GPT-5.x entries and the OpenRouter-only cloud models (a metered router, hence the
# max_tokens caps below).
OPENROUTER_BASE_URL: str = "https://openrouter.ai/api/v1"

# The Claude 5 generation runs adaptive thinking by default (Opus 5.5 cannot
# turn it off), and thinking tokens count against ``max_tokens``: a 1024 cap can
# be spent before the tool call is written. 16000 is a ceiling, not a
# reservation — Anthropic bills the tokens actually generated.
_CLAUDE5_MAX_TOKENS: int = 16000

# Ollama Cloud models offered with an Ollama API key: (registry id, Ollama tag, label).
# NOT measured against the reasoner tool-calling bar, unlike every other entry: on
# 2026-11-16 the maintainer chose to offer every ollama.com model whose ``/api/show``
# declares both ``tools`` and ``vision`` (14 of the 24 hosted; ``deepseek-v4.1-flash:1017``,
# a dated copy of ``deepseek-v4.1-flash``, left out) while the account had no Ollama
# Cloud credit to run them. Two were measured through OpenRouter the day before
# (so101_follower: minimax-m3.1-flash 16/16 valid, deepseek-v4.1-flash 8/8). Measure
# each on Ollama Cloud (#494 bar: 17/20 on so101_follower and franka_panda) and
# drop those that miss it. Their latency against the 10 s cloud timeout is unknown.
_OLLAMA_CLOUD_MODELS: tuple[tuple[str, str, str], ...] = (
    ("deepseek-v4.1-flash-cloud", "deepseek-v4.1-flash", "DeepSeek V4.1 Flash"),
    ("gemma4-31b-cloud", "gemma4:31b", "Gemma 4 31B"),
    ("glm-5.3-flash-cloud", "glm-5.3-flash", "GLM-5.3 Flash"),
    ("inkling-2-small-cloud", "inkling-2-small", "Inkling 2 Small"),
    ("kimi-k2.6-cloud", "kimi-k2.6", "Kimi K2.6"),
    ("kimi-k2.7-code-cloud", "kimi-k2.7-code", "Kimi K2.7 Code"),
    ("kimi-k3-cloud", "kimi-k3", "Kimi K3"),
    ("kimi-k3.1-pro-cloud", "kimi-k3.1-pro", "Kimi K3.1 Pro"),
    ("mimo-v2.6-flash-cloud", "mimo-v2.6-flash", "MiMo V2.6 Flash"),
    ("mimo-v2.6-pro-cloud", "mimo-v2.6-pro", "MiMo V2.6 Pro"),
    ("minimax-m3-cloud", "minimax-m3", "MiniMax M3"),
    ("minimax-m3.1-flash-cloud", "minimax-m3.1-flash", "MiniMax M3.1 Flash"),
    ("mistral-large-4-cloud", "mistral-large-4", "Mistral Large 4"),
    ("muse-spark-open-cloud", "muse-spark-open", "Muse Spark Open"),
)

# OpenRouter models offered with an OpenRouter API key: (registry id, OpenRouter id,
# label, tool_choice). NOT measured against the reasoner tool-calling bar either: on
# 2026-11-16 the maintainer chose, of the 182 OpenRouter models whose catalog entry
# declares tools, tool_choice, image input and a >= 32K window (none expiring), the
# newest flagship and newest fast tier of each major vendor, while the account had no
# credit. Measured on so101_follower before the credit ran out (2026-11-15): MiniMax
# M3.1 Flash 16/16 valid (median 2.0 s), Muse Ember 12/12 (3.5 s), DeepSeek V4.1 Flash
# 8/8 (one tick 12.9 s), Mistral Small 23/23 (8 were ``wait``), Qwen 3.8 Flash 5/5 on
# ``auto`` with a median of 11.6 s, 2/5 under 10 s (it 400s on ``required``), GLM-5.3
# Flash 2/2 at 18-33 s.
# Measure each against the #494 bar and drop those that miss it.
_OPENROUTER_MODELS: tuple[tuple[str, str, str, Literal["required", "auto"]], ...] = (
    # ``~<vendor>/<family>-latest``: OpenRouter's aliases that always serve the newest
    # model of the family, used wherever one passes the filter above (checked
    # 2026-11-16). An alias can later point at a model without vision or tools
    # (``~deepseek/deepseek-v4-flash-latest`` already has no vision).
    ("gemini-pro-latest-openrouter", "~google/gemini-pro-latest", "Gemini Pro, latest", "required"),
    (
        "gemini-flash-latest-openrouter",
        "~google/gemini-flash-latest",
        "Gemini Flash, latest",
        "required",
    ),
    ("grok-latest-openrouter", "~x-ai/grok-latest", "Grok, latest", "required"),
    (
        "deepseek-flash-latest-openrouter",
        "~deepseek/deepseek-flash-latest",
        "DeepSeek Flash, latest",
        "required",
    ),
    ("kimi-latest-openrouter", "~moonshotai/kimi-latest", "Kimi, latest", "required"),
    ("glm-flash-latest-openrouter", "~z-ai/glm-flash-latest", "GLM Flash, latest", "required"),
    # No alias for these families: the newest model as of 2026-11-16.
    ("qwen3.8-max-prime-openrouter", "qwen/qwen3.8-max-prime", "Qwen 3.8 Max Prime", "required"),
    # Qwen 3.8 Flash 400s on a forced tool call (measured 2026-11-15).
    ("qwen3.8-flash-openrouter", "qwen/qwen3.8-flash", "Qwen 3.8 Flash", "auto"),
    ("glm-5.3-flashx-openrouter", "z-ai/glm-5.3-flashx", "GLM-5.3 FlashX", "required"),
    ("mistral-large-4-openrouter", "mistralai/mistral-large-4-0", "Mistral Large 4", "required"),
    ("mistral-small-4-openrouter", "mistralai/mistral-small-2603", "Mistral Small 4", "required"),
    ("muse-wonder-openrouter", "meta/muse-wonder", "Muse Wonder", "required"),
    ("muse-ember-openrouter", "meta/muse-ember", "Muse Ember", "required"),
    ("minimax-m3-openrouter", "minimax/minimax-m3", "MiniMax M3", "required"),
    (
        "minimax-m3.1-flash-openrouter",
        "minimax/minimax-m3.1-flash",
        "MiniMax M3.1 Flash",
        "required",
    ),
    (
        "nemotron-3.5-super-vl-openrouter",
        "nvidia/nemotron-3.5-super-vl",
        "Nemotron 3.5 Super VL",
        "required",
    ),
)

# Per-call timeouts for models measured slower than the 10 s cloud default
# (2026-11-15, so101_follower via OpenRouter): GLM-5.3 Flash 18-33 s (the same model
# on Ollama Cloud gets the same allowance), Qwen 3.8 Flash up to 16.5 s.
_SLOW_MODEL_TIMEOUT_S: dict[str, float] = {
    "glm-flash-latest-openrouter": 60.0,
    "glm-5.3-flash-cloud": 60.0,
    "qwen3.8-flash-openrouter": 30.0,
}


def _merge_registry(*parts: dict[str, ReasonerModel]) -> dict[str, ReasonerModel]:
    """``parts`` as one dict; an id in two parts is an error, never a silent override.

    Example:
        >>> m = ReasonerModel(
        ...     id="a",
        ...     display_name="A",
        ...     dialect="openai",
        ...     hosting="cloud",
        ...     served_model_id="a",
        ...     auth_required=True,
        ... )
        >>> list(_merge_registry({"a": m}))
        ['a']
        >>> _merge_registry({"a": m}, {"a": m})
        Traceback (most recent call last):
        ...
        ValueError: REASONER_MODELS ids defined twice: ['a']
    """
    out: dict[str, ReasonerModel] = {}
    for part in parts:
        twice = sorted(set(out) & set(part))
        if twice:
            raise ValueError(f"REASONER_MODELS ids defined twice: {twice}")
        out.update(part)
    return out


# The measured set. Adding a model = adding one entry here after it clears the
# reasoner tool-calling bar; curation lives in this one reviewable place. The
# OpenRouter and Ollama Cloud sets above join it unmeasured (``measured=False``).
_MEASURED_REASONER_MODELS: dict[str, ReasonerModel] = {
    "claude-opus-4-8": ReasonerModel(
        id="claude-opus-4-8",
        display_name="Claude Opus 4.8 (Anthropic)",
        dialect="anthropic",
        hosting="cloud",
        served_model_id="claude-opus-4-8",
        default_endpoint=None,  # Anthropic Messages API default
        auth_required=True,
    ),
    # Claude 5: forced tool use (``tool_choice`` ``any``/``tool``) is a 400 on
    # these models (#522), so they run ``auto``: the client nudges a prose reply
    # once, then raises a second one as an invalid plan.
    "claude-opus-5-5": ReasonerModel(
        id="claude-opus-5-5",
        display_name="Claude Opus 5.5 (Anthropic)",
        dialect="anthropic",
        hosting="cloud",
        served_model_id="claude-opus-5-5",
        default_endpoint=None,
        auth_required=True,
        tool_choice="auto",
        max_tokens_default=_CLAUDE5_MAX_TOKENS,
    ),
    "claude-sonnet-5-5": ReasonerModel(
        id="claude-sonnet-5-5",
        display_name="Claude Sonnet 5.5 (Anthropic)",
        dialect="anthropic",
        hosting="cloud",
        served_model_id="claude-sonnet-5-5",
        default_endpoint=None,
        auth_required=True,
        tool_choice="auto",
        max_tokens_default=_CLAUDE5_MAX_TOKENS,
    ),
    "claude-haiku-5-5": ReasonerModel(
        id="claude-haiku-5-5",
        display_name="Claude Haiku 5.5 (Anthropic)",
        dialect="anthropic",
        hosting="cloud",
        served_model_id="claude-haiku-5-5",
        default_endpoint=None,
        auth_required=True,
        # Thinking is on by default here too, and the API refuses forced tool
        # use while thinking is on.
        tool_choice="auto",
        max_tokens_default=_CLAUDE5_MAX_TOKENS,
    ),
    "gpt-5.5": ReasonerModel(
        id="gpt-5.5",
        display_name="GPT-5.5 (via OpenRouter)",
        dialect="openai",
        hosting="cloud",
        served_model_id="openai/gpt-5.5",
        default_endpoint=OPENROUTER_BASE_URL,
        auth_required=True,
        max_tokens_default=16384,
    ),
    "gpt-5.6": ReasonerModel(
        id="gpt-5.6",
        display_name="GPT-5.6 (via OpenRouter)",
        dialect="openai",
        hosting="cloud",
        served_model_id="openai/gpt-5.6",
        default_endpoint=OPENROUTER_BASE_URL,
        auth_required=True,
        max_tokens_default=16384,
    ),
    "cosmos3-edge": ReasonerModel(
        id="cosmos3-edge",
        display_name="NVIDIA Cosmos 3 Edge (4B, on-device)",
        dialect="openai",
        hosting="managed_local",
        served_model_id="nvidia/Cosmos3-Edge",
        default_endpoint=REASONER_MANAGED_ENDPOINT,
        auth_required=False,
        # A runaway tool call (whitespace or filler inside the grammar) otherwise
        # runs to the end of the window: ~120 s, the client timeout. At 512 it
        # costs 12-19 s on a Thor at BF16; the longest valid call measured was
        # 503 tokens.
        max_tokens_default=512,
        # Runaway tool calls track the number of near-identical skill tools, not
        # prompt tokens: on Thor franka_panda + query tools is 0/20 valid with its
        # 14 skills and 19/20 with 4 (#494). 4 is the measured-good point.
        max_skill_tools=4,
        min_gpu_vram_gb=12.0,
        required_dtype=QuantizationDtype.BF16,
        weights_license="OpenMDW-1.1",
    ),
    # Ollama on the robot (``ollama pull qwen3.5:4b``, the Q4_K_M tag; vision +
    # tools + thinking). Measured on an RTX 5070 Laptop (8 GB) through the real
    # client, Ollama 0.32.14, 32K window, thinking on: so101_follower 18/20 valid
    # ticks (median 9.2 s), franka_panda's full 14-skill palette (20.4K tokens)
    # 20/20 (9.7 s), the eraser-on-square frames 2/2. With thinking off
    # (``reasoning_effort="none"``) 16/20 at 1.9 s, under the #494 bar of 17/20.
    # The server must load a window that fits the prompt: Ollama's default on a
    # GPU under 24 GiB is 4096 tokens, which the client refuses as a truncation.
    "qwen3.5-4b": ReasonerModel(
        id="qwen3.5-4b",
        display_name="Qwen 3.5 4B (Ollama, on the robot)",
        dialect="openai",
        hosting="byo_local",
        served_model_id="qwen3.5:4b",
        default_endpoint=OLLAMA_BASE_URL,
        auth_required=False,
        # Ollama ignores tool_choice; the endpoint preset sends ``auto``.
        tool_choice="auto",
        min_gpu_vram_gb=8.0,
        weights_license="Apache-2.0",
    ),
    # The 9B of the same family (``ollama pull qwen3.5:9b``, Q4_K_M, 6.6 GB), same
    # rig on Ollama 0.40.16: so101_follower 20/20 (median 18.8 s, 12% of the model
    # offloaded to CPU), franka_panda's full palette 20/20 (16.3 s), frames 2/2.
    # On the bootstrap's pinned Ollama 0.32.14 (RTX 5090, #559): so101_follower
    # 18, 17 and 20 /20 over three runs (~3.2 s), franka_panda 20/20 (3.8 s); the
    # "eraser on the square" frame 7/10, as on 0.40.16 (7/10, 6/10).
    "qwen3.5-9b": ReasonerModel(
        id="qwen3.5-9b",
        display_name="Qwen 3.5 9B (Ollama, on the robot)",
        dialect="openai",
        hosting="byo_local",
        served_model_id="qwen3.5:9b",
        default_endpoint=OLLAMA_BASE_URL,
        auth_required=False,
        tool_choice="auto",
        min_gpu_vram_gb=12.0,
        weights_license="Apache-2.0",
    ),
}

REASONER_MODELS: dict[str, ReasonerModel] = _merge_registry(
    _MEASURED_REASONER_MODELS,
    {
        model_id: ReasonerModel(
            id=model_id,
            display_name=f"{name} (Ollama Cloud)",
            dialect="openai",
            hosting="cloud",
            served_model_id=tag,
            default_endpoint=OLLAMA_CLOUD_BASE_URL,
            auth_required=True,
            # Ollama ignores tool_choice (as the local ``ollama`` preset notes):
            # ``auto`` keeps the client's one nudge on a prose reply.
            tool_choice="auto",
            # Thinking models; thinking tokens count against the cap.
            max_tokens_default=16384,
            measured=False,
            timeout_s=_SLOW_MODEL_TIMEOUT_S.get(model_id),
        )
        for model_id, tag, name in _OLLAMA_CLOUD_MODELS
    },
    {
        model_id: ReasonerModel(
            id=model_id,
            display_name=f"{name} (OpenRouter)",
            dialect="openai",
            hosting="cloud",
            served_model_id=served,
            default_endpoint=OPENROUTER_BASE_URL,
            auth_required=True,
            tool_choice=tool_choice,
            # A metered router reserves the cap up front, as for the GPT entries.
            max_tokens_default=16384,
            measured=False,
            timeout_s=_SLOW_MODEL_TIMEOUT_S.get(model_id),
        )
        for model_id, served, name, tool_choice in _OPENROUTER_MODELS
    },
)


#: The account-setting key each provider's models need (openral.com's Account →
#: Settings and the robot console's settings pane hold these four).
ANTHROPIC_KEY_SETTING = "ANTHROPIC_API_KEY"
OPENAI_KEY_SETTING = "OPENAI_API_KEY"
OPENROUTER_KEY_SETTING = "OPENROUTER_API_KEY"
OLLAMA_KEY_SETTING = "OLLAMA_API_KEY"


class ReasonerModelOption(BaseModel):
    """One entry of a settings form's model drop-down (``reasoner_model_options``).

    The shape openral.com's ``server/reasoner-models.json`` and the robot console's
    ``GET /api/settings`` carry (as ``model_dump()``).

    Attributes:
        id: The ``REASONER_MODELS`` key, the value of ``OPENRAL_REASONER_MODEL``.
        label: Human label. The suffixes "(Anthropic)", "(OpenAI)" and "(via
            OpenRouter)" are dropped (the key names the provider); "(OpenRouter)",
            "(Ollama Cloud)" and "(Ollama, on the robot)" stay, because the same
            model family is offered on more than one of them.
        needs: The first of ``keys``, or ``None`` for a model that runs on the robot.
            Kept for consumers that predate ``keys``.
        keys: Every key setting that serves the model, in preference order; any one
            of them is enough. Empty for a model that runs on the robot (including
            on the robot's own Ollama, which needs no key).
        served: The id the model's default endpoint expects (``served_model_id``):
            openral.com calls the model itself for the fleet super reasoner (ADR-0135).
            ``None`` from an export that predates it.

    Example:
        >>> ReasonerModelOption(id="m", label="M", needs=None, keys=[]).model_dump()
        {'id': 'm', 'label': 'M', 'needs': None, 'keys': [], 'served': None}
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str = Field(min_length=1)
    label: str = Field(min_length=1)
    needs: str | None
    keys: list[str]
    served: str | None = None


def _model_keys(model: ReasonerModel) -> list[str] | None:
    """The key settings ``model`` runs on, in preference order; ``None``: none serves it."""
    if not model.auth_required:
        return []
    if model.dialect == "anthropic":
        return [ANTHROPIC_KEY_SETTING]
    if model.default_endpoint == OPENROUTER_BASE_URL:
        # OpenAI's own API serves an ``openai/`` model too, and wins when both are set.
        openai = [OPENAI_KEY_SETTING] if model.served_model_id.startswith("openai/") else []
        return [*openai, OPENROUTER_KEY_SETTING]
    if model.default_endpoint == OLLAMA_CLOUD_BASE_URL:
        return [OLLAMA_KEY_SETTING]
    return None


def reasoner_model_options() -> list[ReasonerModelOption]:
    """The curated models a settings form offers, in registry order.

    ``keys`` are the key settings a model can run on: ``ANTHROPIC_API_KEY`` for an
    Anthropic-dialect model; for a model on OpenRouter (its default endpoint)
    ``OPENROUTER_API_KEY``, preceded by ``OPENAI_API_KEY`` for an ``openai/`` model
    (OpenAI's own API serves it too, and wins when both are set); ``OLLAMA_API_KEY``
    for a model on Ollama Cloud; none for one that runs on the robot. A cloud model none
    of these keys serves is left out.

    Example:
        >>> opts = {o.id: o for o in reasoner_model_options()}
        >>> claude, gpt, cosmos = (opts[k] for k in ("claude-opus-4-8", "gpt-5.5", "cosmos3-edge"))
        >>> claude.keys, gpt.keys, gpt.label, cosmos.needs is None
        (['ANTHROPIC_API_KEY'], ['OPENAI_API_KEY', 'OPENROUTER_API_KEY'], 'GPT-5.5', True)
        >>> opts["kimi-k3-cloud"].keys, opts["kimi-k3-cloud"].label
        (['OLLAMA_API_KEY'], 'Kimi K3 (Ollama Cloud)')
    """
    out: list[ReasonerModelOption] = []
    for model in REASONER_MODELS.values():
        keys = _model_keys(model)
        if keys is None:
            continue
        label = re.sub(r"\s*\((?:Anthropic|via OpenRouter|OpenAI)\)$", "", model.display_name)
        needs = keys[0] if keys else None
        out.append(
            ReasonerModelOption(
                id=model.id, label=label, needs=needs, keys=keys, served=model.served_model_id
            )
        )
    return out


# Base URLs for the named endpoints ``OPENRAL_REASONER_ENDPOINT`` accepts.
# Exported so a deployment can reference the same constant the factory does
# instead of retyping a URL; the properties each one implies (dialect, auth,
# cold-start timeout, tool_choice) live in ``REASONER_ENDPOINT_PRESETS``.
# ``OPENROUTER_BASE_URL`` is defined above, next to the curated models it serves.
# OpenAI's own API. It takes bare model ids (``gpt-5.5``, not OpenRouter's
# ``openai/gpt-5.5``), and its reasoning models accept function tools only on
# the Responses API (``/v1/responses``): Chat Completions answers "Function
# tools with reasoning_effort are not supported", and some (``gpt-6-astra``,
# ``gpt-6.1-sol``) cannot turn reasoning off at all. The ``openai`` preset
# therefore speaks the Responses API.
OPENAI_BASE_URL: str = "https://api.openai.com/v1"
# Anthropic's own API host — the value the SDK defaults to when no base_url is
# passed. Spelled out so the ``anthropic`` endpoint preset can carry a real URL
# instead of ``None`` (see ``ReasonerEndpointPreset.url``).
ANTHROPIC_BASE_URL: str = "https://api.anthropic.com"
# vLLM, like Ollama (``OLLAMA_BASE_URL`` above), is a loopback daemon that enforces
# no auth unless fronted by a gateway or started with ``vllm serve --api-key``;
# ``vllm serve`` listens on :8000.
VLLM_BASE_URL: str = "http://localhost:8000/v1"
# Google / xAI / DeepSeek's own OpenAI-compatible endpoints. Gemini's
# OpenAI-compat shim lives under a ``/v1beta/openai/`` path.
GEMINI_BASE_URL: str = "https://generativelanguage.googleapis.com/v1beta/openai/"
XAI_BASE_URL: str = "https://api.x.ai/v1"
DEEPSEEK_BASE_URL: str = "https://api.deepseek.com"
# Hugging Face's OpenAI-compatible inference router (serverless / provider-routed
# models, e.g. ``Qwen/Qwen3-8B``). Auth via an HF access token.
HUGGINGFACE_BASE_URL: str = "https://router.huggingface.co/v1"


class ReasonerEndpointPreset(NamedTuple):
    """Everything a named endpoint implies beyond its URL.

    ``dialect`` makes ``OPENRAL_REASONER_DIALECT`` unnecessary for a named
    endpoint — a preset knows its own wire format, and the escape hatch only
    has to ask when the operator supplies a bare URL nobody can classify.

    Lives in ``openral_core`` next to ``REASONER_MODELS`` so the factory
    (``openral_reasoner.tool_use``) and ``openral doctor`` consume the SAME
    table — doctor used to hand-mirror it to avoid importing the optional
    reasoner package, and the mirror drifted twice.
    """

    #: Always a real URL, never ``None`` — ``None`` here would collide with
    #: the ``endpoint is None`` "no endpoint configured" sentinel (the
    #: ``anthropic`` preset once used ``None`` for "let the SDK pick its
    #: default host" and became unreachable as a result).
    url: str
    dialect: str
    auth_required: bool
    #: Cold-start allowance. A self-hosted daemon (Ollama/vLLM) or the HF
    #: serverless router can spend ~a minute materialising the model on the
    #: first call; a warm cloud endpoint should stay on the tight default.
    timeout_s: float
    tool_choice: str
    #: Vendor whose own API this is. A curated ``served_model_id`` spelled the
    #: OpenRouter way (``"<vendor>/<model>"``) loses the prefix on that vendor's
    #: endpoint, so ``gpt-5.5`` works on both ``openrouter`` and ``openai``.
    vendor: str | None = None
    #: Wire API on the ``openai`` dialect: ``"chat_completions"``
    #: (``/chat/completions``, every OpenAI-compatible server) or
    #: ``"responses"`` (``/responses``, OpenAI's own API, the only route by
    #: which its reasoning models take function tools).
    wire_api: str = "chat_completions"

    def served_model_id(self, model_id: str) -> str:
        """``model_id`` as this endpoint expects it.

        Example:
            >>> REASONER_ENDPOINT_PRESETS["openai"].served_model_id("openai/gpt-5.5")
            'gpt-5.5'
            >>> REASONER_ENDPOINT_PRESETS["openrouter"].served_model_id("openai/gpt-5.5")
            'openai/gpt-5.5'
        """
        prefix = f"{self.vendor}/" if self.vendor else None
        if prefix and model_id.startswith(prefix):
            return model_id[len(prefix) :]
        return model_id


# ``OPENRAL_REASONER_ENDPOINT`` accepts one of these NAMES as well as a URL.
#
# These carry everything the retired ``OPENRAL_REASONER_LLM_PROVIDER`` enum used
# to know — each vendor's base URL, dialect, auth posture, cold-start timeout and
# ``tool_choice`` quirk — so every provider that contract could reach is
# expressible model-first, without making the operator retype a URL and
# hand-declare a dialect for endpoints the codebase already has constants for.
REASONER_ENDPOINT_PRESETS: dict[str, ReasonerEndpointPreset] = {
    # ``required`` maps to Anthropic's ``any``; a Claude 5 model that refuses it
    # is downgraded to ``auto`` by the client on the first 400 (#522).
    "anthropic": ReasonerEndpointPreset(ANTHROPIC_BASE_URL, "anthropic", True, 10.0, "required"),
    "openai": ReasonerEndpointPreset(
        OPENAI_BASE_URL,
        "openai",
        True,
        10.0,
        "required",
        vendor="openai",
        wire_api="responses",
    ),
    "openrouter": ReasonerEndpointPreset(OPENROUTER_BASE_URL, "openai", True, 10.0, "required"),
    "gemini": ReasonerEndpointPreset(GEMINI_BASE_URL, "openai", True, 10.0, "required"),
    "xai": ReasonerEndpointPreset(XAI_BASE_URL, "openai", True, 10.0, "required"),
    "deepseek": ReasonerEndpointPreset(DEEPSEEK_BASE_URL, "openai", True, 10.0, "required"),
    # The HF router 400s on tool_choice="required" (INVALID_TOOL_CHOICE).
    "huggingface": ReasonerEndpointPreset(HUGGINGFACE_BASE_URL, "openai", True, 60.0, "auto"),
    # Loopback daemons enforce no auth unless fronted by a gateway, so an
    # API key stays optional rather than required. Ollama ignores ``tool_choice``
    # (docs.ollama.com/api/openai-compatibility), so ``required`` forced nothing
    # and only skipped the client's one nudge on a prose reply.
    "ollama": ReasonerEndpointPreset(OLLAMA_BASE_URL, "openai", False, 60.0, "auto"),
    # Ollama Cloud: the same API hosted at ollama.com, behind an API key; it ignores
    # ``tool_choice`` like the local daemon.
    "ollama_cloud": ReasonerEndpointPreset(OLLAMA_CLOUD_BASE_URL, "openai", True, 10.0, "auto"),
    "vllm": ReasonerEndpointPreset(VLLM_BASE_URL, "openai", False, 60.0, "required"),
}


REASONER_TOOL_CHOICES: tuple[str, ...] = ("auto", "required")
"""Values ``OPENRAL_REASONER_TOOL_CHOICE`` accepts (OpenAI ``tool_choice`` modes;
the Anthropic dialect sends ``required`` as ``{"type": "any"}``)."""


def parse_reasoner_tool_choice(raw: str | None) -> str | None:
    """Validate an ``OPENRAL_REASONER_TOOL_CHOICE`` value; ``None`` when unset.

    Shared by the reasoner's client factory and ``openral doctor`` so the two
    cannot drift. Case-insensitive, like ``OPENRAL_REASONER_DIALECT``.

    Raises:
        ROSConfigError: When set to anything but ``auto`` / ``required``.

    Example:
        >>> parse_reasoner_tool_choice(" AUTO ")
        'auto'
        >>> parse_reasoner_tool_choice("") is None
        True
    """
    value = (raw or "").strip().lower()
    if not value:
        return None
    if value not in REASONER_TOOL_CHOICES:
        raise ROSConfigError(
            f"OPENRAL_REASONER_TOOL_CHOICE={raw!r}; expected one of {list(REASONER_TOOL_CHOICES)}."
        )
    return value


# ─── Reasoner tool calls ─────────────────────────────────────────


class _ReasonerToolBase(BaseModel):
    """Common base for every ``ReasonerToolCall`` variant.

    Each variant declares ``tool: Literal["..."] = "..."`` as the
    discriminator field. The reasoner emits exactly one
    of these per tick via the LLM's structured-output / tool-use mode;
    the value is then dispatched onto the ROS graph (action client,
    service client, or publisher depending on the variant).

    Variants intentionally hold **no authority over actuation**: the
    reasoner never publishes ``ActionChunk`` itself.
    ``ExecuteRskillTool`` is
    indirect — it sends an action goal to ``rskill_runner_node`` which
    in turn produces the chunk and gates it through ``safety_node``.

    All variants are ``frozen=True`` and ``extra="forbid"`` so the LLM
    cannot smuggle ad-hoc fields onto the wire.

    **A field's ``Field(description=...)`` is the only text the LLM sees about
    it**: the reasoner sends tool schemas without class docstrings
    (``openral_reasoner.tool_use._llm_schema``), and a unit test fails any
    field without a description. Change a field's meaning there first; each
    variant's ``Attributes:`` section adds implementation detail (dispatch,
    validation, ROS wiring) for Python readers and must agree with it.
    """

    model_config = ConfigDict(extra="forbid", frozen=True, populate_by_name=True)

    rationale: str = Field(
        default="",
        validation_alias=AliasChoices("rationale", "rational"),
        description="Optional one line on why you chose this call; recorded on the trace.",
    )
    """Optional one-line LLM rationale recorded on the reasoner span and trace.

    Accepts both ``rationale`` (canonical) and ``rational`` (a common LLM
    mis-spelling — gemma/qwen tool-use models emit it often enough that
    rejecting the whole call as ``extra_forbidden`` would make the
    reasoner unusable). Both spellings populate the same field; the
    canonical name is used on the OTel span.
    """


class GraspTargetRef(BaseModel):
    """The object an ``ExecuteRskillTool`` goal grasps, as the reasoner names it.

    The reasoner **names**; perception **grounds**; the producer **measures**
    (real pick-and-place design §2.2). At dispatch the reasoner resolves this
    reference to a seed box in the robot base frame — a recalled spatial-memory
    node's 3D box when ``object_id`` is set, else the one live lifted detection
    whose label matches — and sends it as ``GraspDeclaration.search_box``. A
    reference that grounds to nothing, or to more than one instance with no
    ``object_id``, is refused and the goal is not sent. Naming arms nothing:
    the kernel only ever trusts the region the producer measured inside the
    seed.

    Attributes:
        label: Open-vocabulary object label, e.g. ``"box"``; matched
            case-insensitively against the live lifted detections' labels.
        object_id: A spatial-memory ``node_id`` from ``recall_object`` when the
            reasoner already knows the instance; ``None`` = ground by ``label``.
        contact_links: Gripper links the grasp declaration names, all ``child_link``s
            of ``role: gripper`` joints of ONE hand (the gripper joints hanging off one
            arm); empty = the hand of a single-hand robot. A robot with several hands
            refuses an empty list (the grounding would otherwise exempt every hand), and
            links of two hands, a non-gripper link, or only part of a hand's links (that
            would exempt one finger and the kernel would stop the grasp) are refused.

    Example:
        >>> GraspTargetRef(label="box").contact_links
        []
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    label: str = Field(
        min_length=1,
        description=(
            "Open-vocabulary label of the ONE object to grasp, as perception labels it "
            "(e.g. 'box'). Recall it first when memory has it, and pass its node_id."
        ),
    )
    object_id: str | None = Field(
        default=None,
        description=(
            "node_id from a recall_object match naming the exact instance; required when "
            "more than one object carries the label."
        ),
    )
    contact_links: list[str] = Field(
        default_factory=list,
        description=(
            "ALL gripper finger link(s) of the ONE hand that grasps. Leave empty only on a "
            "single-hand robot; with several hands, name every link of that hand."
        ),
    )


class PlaceTargetRef(BaseModel):
    """An OPTIONAL hint naming the surface an ``ExecuteRskillTool`` goal places onto.

    Where to set the payload down is the policy's job, and the real place producer
    measures the support directly under the carried payload without being told
    (real pick-and-place design §2.3), so a goal never needs this. Set, it restricts
    the place to one labelled surface ("shelf", "table"): perception **grounds** it at
    dispatch to a padded, gravity-aligned box in the robot base frame — a recalled
    spatial-memory node's 3D box when ``object_id`` / ``place_node_id`` is set, else
    the one live lifted detection whose label matches — sent as
    ``PlaceDeclaration.search_box``, and the producer refuses a patch measured outside
    it. Nothing about the cell is surveyed or predeclared. A reference that grounds to
    nothing, or to more than one instance with no node id, is refused and the goal is
    not sent. Naming arms nothing: the kernel only ever trusts the measured region.

    Attributes:
        label: Open-vocabulary label of the surface, e.g. ``"shelf"``; matched
            case-insensitively against the live lifted detections' labels.
        object_id: A spatial-memory ``node_id`` from ``recall_object`` naming the
            surface's instance; ``None`` = ground by ``label`` (or ``place_node_id``).
        place_node_id: A spatial-memory place node id, for a remembered place that
            carries a 3D box; ``None`` = ground by ``label`` (or ``object_id``). At
            most one of ``object_id`` / ``place_node_id``.

    Example:
        >>> PlaceTargetRef(label="shelf").object_id is None
        True
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    label: str = Field(
        min_length=1,
        description=(
            "Open-vocabulary label of the ONE surface to place onto, as perception labels "
            "it (e.g. 'shelf', 'table'). Recall it first when memory has it."
        ),
    )
    object_id: str | None = Field(
        default=None,
        description=(
            "node_id from a recall_object match naming the exact surface instance; required "
            "when more than one detection carries the label."
        ),
    )
    place_node_id: str | None = Field(
        default=None,
        description="node_id of a remembered place with a 3D box; alternative to object_id.",
    )

    @model_validator(mode="after")
    def _at_most_one_node(self) -> PlaceTargetRef:
        if self.object_id is not None and self.place_node_id is not None:
            raise ValueError("PlaceTargetRef takes at most one of object_id or place_node_id.")
        return self


class ExecuteRskillTool(_ReasonerToolBase):
    """Tool variant — invoke an installed, capability-matched rSkill.

    Dispatch: action goal on ``/openral/execute_rskill`` (the
    ``openral_msgs/action/ExecuteRskill`` action server in F1's
    ``rskill_runner_node``). The chunk path that follows is
    ``Skill → /openral/candidate_action → safety_node →
    /openral/safe_action → HAL``.

    Attributes:
        tool: Discriminator (always ``"execute_rskill"``).
        rskill_id: ``RSkillManifest.name`` of an installed, capable skill.
            Validated against the local registry by the reasoner at
            palette-build time; an unknown id raises
            ``ROSReasonerInvalidPlan``.
        prompt: Natural-language prompt forwarded to the skill's
            ``ExecuteRskill`` goal alongside the rskill_id. For VLA
            skills this is the policy's task-conditioning signal
            (SmolVLA writes it into ``observation["task"]``); for
            wrapped-ROS skills it's carried for trace / log context
            but the actual goal is built from ``goal_params_json``
            merged over the manifest's ``default_goal_json``.
        goal_params_json: Serialised JSON object carrying
            per-skill typed parameters the LLM produces against the
            skill's ``RSkillManifest.goal_params_schema``. Empty
            string disables the merge (today's behaviour). Wrapped-ROS
            skills (``kind: ros_action`` / ``ros_service``) deep-merge
            it over ``ros_integration.default_goal_json`` at
            configure-time; VLA skills accept the field and ignore it
            (their prompt is already the structured signal).
        deadline_s: Hard deadline in seconds for the action server to
            complete the goal. ``0`` means "use the skill manifest's
            default latency budget"; the runner caps a longer one at the
            manifest's ``latency_budget.max_execution_s``.
        patience_s: Task-adaptive execution ceiling override (short for a
            quick grab, long for a precise insertion). ``None`` → use the
            reward model's ``default_patience_s``.
        grasp_target: Optional pin on the object this goal grasps
            (``GraspTargetRef``); the reasoner grounds it to a
            ``GraspDeclaration`` search box at dispatch, or refuses the goal.
            ``None`` (the normal case: the policy picks the object) = no named
            target; with the HAL's approach-armed grasp target on, the runner's
            goal-scope declaration is measured where the gripper approaches.
        place_target: Optional hint naming the surface this goal places onto
            (``PlaceTargetRef``); the reasoner grounds it to a ``PlaceDeclaration``
            search box at dispatch, or refuses the goal. ``None`` (the normal case)
            = no dispatch place declaration; the real producer still measures the
            surface under the carried payload.
        final_step: ``False`` when this goal is only one step of the active
            mission task and more skills must follow (drive to the kitchen, then
            pick the cup there). A skill whose own success completes its task
            (``RosIntegration.completes_task_on_success``) then completes only
            this step: the task stays active. A judged success (the scene's
            grade, or a declared ``SuccessCondition``) completes the task only
            when the goal's prompt is the task's own text. Default
            ``True`` keeps the single-step task (``drive to x=4``) completing on
            that success.
        start_from_home: Move the arms to the robot's ``RobotDescription.arms_down_pose`` before
            the skill starts (the goal's ``ExecuteRskill.start_from_home``). For a
            manipulation skill whose view or reach the arms' current pose would spoil. A
            robot with no home pose refuses a goal that asks for it.
    """

    tool: Literal["execute_rskill"] = "execute_rskill"
    rskill_id: str = Field(min_length=1, description="Id of an installed skill.")
    prompt: str = Field(
        default="",
        description=(
            "Task instruction for the skill, e.g. 'put the red cube in the blue bowl'. A VLA "
            "skill conditions on it."
        ),
    )
    goal_params_json: str = Field(
        default="",
        description=(
            "JSON object of the skill's typed goal parameters, as a string. Leave empty for "
            "VLA skills, which ignore it."
        ),
    )
    deadline_s: float = Field(
        default=0.0,
        ge=0.0,
        description="Hard deadline in seconds, capped at the skill's own budget; 0 = its default.",
    )
    patience_s: float | None = Field(
        default=None,
        gt=0.0,
        description=(
            "Execution ceiling in seconds: short for a quick grab, long for a precise "
            "insertion. Null = the reward model's default."
        ),
    )
    grasp_target: GraspTargetRef | None = Field(
        default=None,
        description=(
            "Optional: the skill's policy picks what it grasps. Set only to pin one "
            "object: name it by label (recall it first when memory has it). Perception "
            "grounds it; naming it arms nothing by itself."
        ),
    )
    place_target: PlaceTargetRef | None = Field(
        default=None,
        description=(
            "Optional: the surface under the carried object is measured from the map "
            "anyway. Set only to restrict the place to one labelled surface (recall it first "
            "when memory has it); naming it arms nothing by itself, and a hint perception "
            "cannot ground REFUSES the goal rather than placing anywhere, so omit it unless "
            "you can name a surface perception sees."
        ),
    )
    final_step: bool = Field(
        default=True,
        description=(
            "False when this goal is only one step of the active task and other skills must "
            "still run after it (e.g. drive to the kitchen, then pick the cup there): its "
            "success then completes only this step, not the task. True when it finishes the task. "
            "A judged success (the scene's grade, or a declared success condition) completes the "
            "task only when this goal's prompt is the task's own text."
        ),
    )
    start_from_home: bool = Field(
        default=False,
        description=(
            "True moves the arms to the robot's home pose (clear of the cameras and the "
            "footprint) before the skill starts. Use it before a manipulation skill when the "
            "arms may still be where a previous skill left them. Only on a robot that declares "
            "a home pose."
        ),
    )

    @model_validator(mode="before")
    @classmethod
    def _refuse_progress_tolerance(cls, data: object) -> object:
        """Decode a call recorded while the field existed; refuse a value for it."""
        return _refuse_retired_keys(
            data, {"progress_tolerance": None}, "removed; the reasoner never read it."
        )


class ReloadGstPipelineTool(_ReasonerToolBase):
    """Tool variant — swap a sensor's GStreamer pipeline at runtime.

    Dispatch: service call on
    ``/openral/sensors/<sensor_id>/reload_pipeline`` with the
    pipeline YAML payload. Lets the reasoner tune perception (switch
    resolution, enable an ``nvinfer`` leg, swap an RTSP source) without
    redeploying the runtime.

    Attributes:
        tool: Discriminator (always ``"reload_gst_pipeline"``).
        sensor_id: ``SensorSpec.name`` of the camera whose pipeline is
            being reloaded. Validated against the active runtime's
            sensor catalog at dispatch time.
        pipeline_yaml: Full YAML body of the new
            ``SensorReaderConfig``. The sensor node validates this
            against the Pydantic schema before accepting the swap.
    """

    tool: Literal["reload_gst_pipeline"] = "reload_gst_pipeline"
    sensor_id: str = Field(min_length=1, description="Name of the camera to reconfigure.")
    pipeline_yaml: str = Field(
        min_length=1, description="Full YAML body of the new SensorReaderConfig."
    )


class LifecycleTransitionTool(_ReasonerToolBase):
    """Tool variant — drive a ROS 2 lifecycle transition on a peer node.

    Dispatch: service call on ``<node>/change_state`` with the matching
    ``Transition`` id (``configure`` / ``activate`` / ``deactivate`` /
    ``cleanup``). Used to bring a HAL back online, restart a faulted
    node, or stage a controlled shutdown.

    Attributes:
        tool: Discriminator (always ``"lifecycle_transition"``).
        node: Fully-qualified ROS node name; one of the palette's ``node_ids``.
        transition: One of ``"configure"``, ``"activate"``,
            ``"deactivate"``, ``"cleanup"``. Other transitions
            (``"shutdown"``, error-recovery) are deliberately omitted
            from the open-core palette per CLAUDE.md §6 Layer 6 —
            shutdown is owned by the safety supervisor, not the
            reasoner.
    """

    tool: Literal["lifecycle_transition"] = "lifecycle_transition"
    node: str = Field(
        min_length=1,
        description="Fully-qualified name of a lifecycle peer node (leading '/').",
    )
    transition: Literal["configure", "activate", "deactivate", "cleanup"] = Field(
        description="Lifecycle transition to request."
    )


EMIT_PROMPT_TOPICS: tuple[str, ...] = ("/openral/prompt", "/openral/prompt_in/auto")
"""The only topics an LLM-chosen ``EmitPromptTool`` may publish on.

``/openral/prompt`` (to the operator) and the prompt router's machine-priority
``auto`` input. Never a human-priority router input (``cli`` / ``dashboard``),
which would let the model impersonate the operator, and never an arbitrary
topic: the target is LLM output, and a ``PromptStamped`` publisher on any
other name is a write into whatever node listens there.
"""


class EmitPromptTool(_ReasonerToolBase):
    """Tool variant — republish a ``PromptStamped`` onto a prompt topic.

    Dispatch: publish on ``target_topic``, one of ``EMIT_PROMPT_TOPICS``
    (``/openral/prompt`` for self-cascading, or the prompt router's
    machine-priority ``/openral/prompt_in/auto``). Lets the reasoner stage
    multi-step plans without going through an ExecuteRskill goal.

    Attributes:
        tool: Discriminator (always ``"emit_prompt"``).
        target_topic: One of ``EMIT_PROMPT_TOPICS``; anything else fails
            validation, and the reasoner node refuses it again at dispatch.
            The reasoner's own subscription on ``/openral/prompt`` plus
            the prompt-router's FIFO queue handle the
            cascade.
        text: Human-readable prompt body forwarded as
            ``PromptStamped.text``.
        metadata_json: Free-form JSON forwarded as
            ``PromptStamped.metadata_json``. Empty string when no
            structured metadata is needed.
    """

    tool: Literal["emit_prompt"] = "emit_prompt"
    target_topic: Literal["/openral/prompt", "/openral/prompt_in/auto"] = Field(
        description="Prompt topic to publish on: '/openral/prompt' to say something to the "
        "operator (a question goes here, and the robot then waits for the reply), or "
        "'/openral/prompt_in/auto' to queue a follow-up instruction to yourself (the prompt "
        "router's machine-priority input).",
    )
    text: str = Field(min_length=1, description="Prompt text to publish.")
    metadata_json: str = Field(
        default="", description="Optional JSON object of metadata; empty when none."
    )


class RecallObjectTool(_ReasonerToolBase):
    """Tool variant (**read-only**) — recall a remembered object.

    Queries the scene-graph spatial memory and returns the object's
    ``map``-frame pose plus a camera-facing approach viewpoint and any occluding
    container to the reasoner's next reasoning step. Like every variant it
    **holds no authority over actuation** — it only *reads*
    memory. The dispatch that runs the query and feeds the result back to the
    LLM is wired separately (this is the typed contract).

    Attributes:
        tool: Discriminator (always ``"recall_object"``).
        query: Free-text or label naming the object to recall (e.g.
            ``"the red mug"``). Mapped to a ``RecallObjectQuery`` at dispatch.
        limit: Maximum number of ranked matches to return.
    """

    tool: Literal["recall_object"] = "recall_object"
    query: str = Field(
        min_length=1, description="Name or description of the object, e.g. 'the red mug'."
    )
    limit: int = Field(default=5, ge=1, le=100, description="Maximum ranked matches.")


class ResolvePlaceTool(_ReasonerToolBase):
    """Tool variant (**read-only**) — resolve a place/room/agent to a goal.

    Queries the scene-graph memory for a navigation goal pose plus a
    ``traversable_to`` path. Read-only; **holds no authority over actuation**.
    Dispatch + result-return are wired separately.

    Attributes:
        tool: Discriminator (always ``"resolve_place"``).
        reference: Free-text, id, or label of the target (e.g. ``"the kitchen"``,
            ``"where I was standing"``). Mapped to a ``ResolvePlaceQuery``.
    """

    tool: Literal["resolve_place"] = "resolve_place"
    reference: str = Field(
        min_length=1,
        description="Place, room or agent reference, e.g. 'the kitchen' or 'where I was standing'.",
    )


class LocateInViewTool(_ReasonerToolBase):
    """Tool variant (**read-only**) — check if an object is in a *live* camera view.

    The complement to ``RecallObjectTool``: where ``recall_object`` recalls a
    *remembered* object from the scene-graph memory, ``locate_in_view``
    asks a live camera-mounted VLM detector (e.g. LocateAnything) to
    look at the current frame *right now* and report whether the queried object is
    visible — and where. It runs the detector's open-vocabulary query on demand
    via the ``/openral/perception/locate_in_view`` ROS service and feeds the
    answer back to the LLM as a re-prompt (the prompt cascade). Like every variant
    it **holds no authority over actuation** — it only *reads* a
    frame; the dispatch never gates the safety kernel.

    Attributes:
        tool: Discriminator (always ``"locate_in_view"``).
        query: The object(s) to look for, as concrete object **noun(s)** — sent
            verbatim as the detector's open-vocabulary query. The fast default
            locator (``omdet-turbo-locator``) is a multi-label detector: it
            matches each comma-separated term as one object class, so query a
            single noun (``"mug"``) or a comma-separated list for several
            (``"cup, bowl, ketchup bottle"``). A collective/quantified PHRASE
            (``"the objects on the table"``, ``"everything"``, ``"all items"``)
            is treated as one literal class name and matches NOTHING — name the
            concrete objects instead. Referring expressions with relations
            (``"the mug behind the bowl"``) need the ``locateanything-3b``
            locator (set ``detector``); omdet ignores the relation.
        camera: Optional camera selector. Empty (default) uses the detector's
            primary camera; otherwise names one of the detector's configured
            cameras so the reasoner can pick a viewpoint. **Not a hardcoded
            name** — the detector is camera-agnostic and maps the id to a topic.
        detector: Optional on-demand locator selector. Empty (default)
            uses the deployment's default locator; otherwise an rSkill id / short
            alias of one of the on-demand locators in the graph (e.g.
            ``"omdet_turbo-any-locator"`` for fast simple "find X",
            ``"locateanything_3b-any-general"`` for complex referring
            expressions). The
            reasoner routes to ``/openral/perception/<detector>/locate_in_view``.
            Still **read-only** — choosing a model does not grant actuation.
    """

    tool: Literal["locate_in_view"] = "locate_in_view"
    query: str = Field(
        min_length=1,
        description=(
            "Concrete object noun(s), comma-separated for several ('cup, bowl'). A collective "
            "phrase such as 'everything' or 'the objects on the table' matches nothing."
        ),
    )
    camera: str = Field(
        default="", description="Camera name to look through; leave blank for the primary camera."
    )
    detector: str = Field(
        default="", description="Locator alias; leave blank for the deployment default."
    )


class QuerySceneTool(_ReasonerToolBase):
    """Tool variant (**read-only**) — ask a scene VLM a question about the live view.

    Backed by a ``kind: "vlm"`` rSkill (e.g. Qwen3.5-4B NF4) running in an
    out-of-process ZMQ sidecar. Where ``LocateInViewTool`` answers *where*
    an object is (open-vocabulary localization via the detector), ``query_scene``
    answers *open-ended questions about the scene's state* — task-progress and
    success/failure verification the reasoner needs for its replanning ladder:
    "has the robot grasped the mug?", "is the bowl on the shelf?", "did we drop
    the object?", "is the table clear?".

    It captures the current frame of the requested camera, sends it plus the
    question to the VLM over the ``/openral/perception/query_scene`` ROS service,
    and feeds the free-text answer back to the LLM as a re-prompt (the prompt
    cascade). Like every variant it **holds no authority over actuation**
     — it only *reads* a frame; the dispatch never gates the safety
    kernel. It is not a localizer: use ``LocateInViewTool`` to find objects.

    Attributes:
        tool: Discriminator (always ``"query_scene"``).
        question: Natural-language question about the current scene
            (e.g. ``"Has the robot grasped the red mug?"``). Sent verbatim to
            the VLM as the textual prompt alongside the frame.
        camera: Optional camera selector. Empty (default) uses the perception
            node's primary camera; otherwise names one of its configured cameras
            so the reasoner can pick a viewpoint. **Not a hardcoded name.**
    """

    tool: Literal["query_scene"] = "query_scene"
    question: str = Field(
        min_length=1,
        description="Question about the current view, e.g. 'Has the robot grasped the red mug?'.",
    )
    camera: str = Field(
        default="", description="Camera name to look through; leave blank for the primary camera."
    )


class ClearHoldTool(_ReasonerToolBase):
    """Tool variant — drop a stale hold the camera shows is not there.

    The object tracker drops the hold named ``object_id`` only if it is unconfirmed (a
    provisional, ambiguous or untracked bind: the safety kernel's payload is a stand-in,
    not a measured object); a tracked hold is refused. It moves nothing and changes no
    safety setting: the kernel then models the hand as empty, as the camera shows it.

    Attributes:
        tool: Discriminator (always ``"clear_hold"``).
        object_id: The held object's id as WORLD_STATE's ``holding:`` line names it.
        reason: What the camera showed (logged).
    """

    tool: Literal["clear_hold"] = "clear_hold"
    object_id: str = Field(min_length=1, description="Held object id from WORLD_STATE holding.")
    reason: str = Field(min_length=1, description="What query_scene showed about that hand.")


class QueryTaskProgressTool(_ReasonerToolBase):
    """Tool variant (**read-only**) — ask the reward monitor how the task is going.

    Backed by a ``kind: "reward"`` rSkill (Robometer-4B NF4) running in parallel
    with the active VLA in an out-of-process ZMQ sidecar. Where
    ``QuerySceneTool`` answers *open-ended* scene questions as free text,
    ``query_task_progress`` returns a **quantitative** windowed assessment of the
    *current task*: normalized progress and success over the last
    ``window_s`` seconds, plus their trends and a ``stalled`` flag.

    It calls the ``/openral/perception/query_task_progress`` ROS service, which
    scores the monitor's buffered camera frames against the task instruction and
    returns ``progress_now`` / ``success_now`` / ``progress_trend`` /
    ``success_trend`` / ``stalled`` / ``succeeded``. The reasoner uses it to
    decide whether to continue, escalate to ``QuerySceneTool``, advance, or
    enter the replanning ladder. Like every variant it **holds no authority over
    actuation** — the reward signal is advisory; the dispatch never
    gates the safety kernel.

    Attributes:
        tool: Discriminator (always ``"query_task_progress"``).
        window_s: How many seconds of recent frames to assess. Must be > 0;
            clamped to the monitor's configured ``frame_window_s``.
        task: Optional task-instruction override. Empty (default) reuses the
            instruction the monitor was co-activated with (the active VLA's goal).
    """

    tool: Literal["query_task_progress"] = "query_task_progress"
    window_s: float = Field(gt=0.0, default=8.0, description="Seconds of recent frames to assess.")
    task: str = Field(
        default="", description="Task to assess; leave blank for the active mission task."
    )


MemorySection: TypeAlias = Literal[
    "home_map", "preferences", "lessons", "object_locations", "open_tasks"
]
"""The fixed sections of the self-maintained ``MEMORY.md`` core.

* ``home_map`` — stable places / region-connectivity (EDIT in place).
* ``preferences`` — distilled user-preference *rules* (TidyBot; EDIT in place).
* ``lessons`` — distilled human corrections / hard-won lessons (DROC; APPEND).
* ``object_locations`` — timestamped object→place log (SUPERSEDE on re-observation).
* ``open_tasks`` — recurring commitments / open items (EDIT; remove on completion).
"""


class MemoryWriteTool(_ReasonerToolBase):
    """Tool variant (**write**) — edit the robot's self-maintained ``MEMORY.md``.

    The reasoner's **first write-capable tool**. It edits the persistent,
    human-readable *semantic* memory (preferences, corrections, lessons, durable
    home facts, object locations, open tasks) through an **explicit operation** —
    never a free-form rewrite (Mem0 ``ADD/UPDATE/DELETE`` + Zep temporal
    supersession). It writes ONLY to the advisory memory file and **holds no
    authority over actuation**: a wrong memory yields a bad plan the
    C++ kernel still vetoes (CLAUDE.md §1.1). The dispatch that applies the edit is
    wired in a later phase — this is the typed contract.

    Attributes:
        tool: Discriminator (always ``"memory_write"``).
        op: The edit operation — ``add`` / ``update`` / ``supersede`` / ``delete``.
        section: Which ``MemorySection`` to edit.
        content: The fact, as a distilled NL rule/line. Required for every op
            except ``delete`` (validated).
        importance: LLM-assigned salience in ``[0, 1]`` (Generative Agents), used
            by recency-importance-relevance retrieval when the section is capped.
        target: The existing entry this op acts on. Required for
            ``update`` / ``supersede`` / ``delete``; omitted for ``add`` (validated).
    """

    tool: Literal["memory_write"] = "memory_write"
    op: Literal["add", "update", "supersede", "delete"] = Field(
        description="'add' a new fact; 'update', 'supersede' or 'delete' act on 'target'."
    )
    section: MemorySection = Field(description="Memory section to edit.")
    content: str = Field(
        default="", description="The fact as one distilled line; required unless deleting."
    )
    importance: float = Field(default=0.5, ge=0.0, le=1.0, description="Salience, 0 to 1.")
    target: str | None = Field(
        default=None,
        description="Existing entry to act on; required for update, supersede and delete.",
    )

    @model_validator(mode="after")
    def _check_op_fields(self) -> MemoryWriteTool:
        """``content`` required unless deleting; ``target`` required unless adding."""
        if self.op != "delete" and not self.content:
            raise ValueError(f"MemoryWriteTool: op={self.op!r} requires non-empty `content`.")
        if self.op in ("update", "supersede", "delete") and not self.target:
            raise ValueError(f"MemoryWriteTool: op={self.op!r} requires a `target` entry.")
        return self


class MemorySearchTool(_ReasonerToolBase):
    """Tool variant (**read-only**) — search the archival memory log.

    Pages in entries evicted from the bounded ``MEMORY.md`` core into the archival
    JSONL (MemGPT recall), so the LLM can recall an older fact — e.g. a ``stale``
    object location used as a search prior — without loading the whole history.
    Read-only; no actuation.

    Attributes:
        tool: Discriminator (always ``"memory_search"``).
        query: Free-text query over archived memory.
        section: Optional ``MemorySection`` filter.
        limit: Maximum number of results to return.
    """

    tool: Literal["memory_search"] = "memory_search"
    query: str = Field(min_length=1, description="Keywords to search the archive for.")
    section: MemorySection | None = Field(default=None, description="Optional section filter.")
    limit: int = Field(default=5, ge=1, le=100, description="Maximum results.")


# The smallest actionable unit is a verb applied to exactly ONE
# specific object. A *collective* / *quantified* target ("all the objects", "the
# items") names a SET the agent has not yet bound to perception, so it is never
# directly actionable: it must be enumerated from the live scene and split into
# one grounded subtask per concrete object first. Deliberately narrow —
# quantifiers + bare generic plurals only — so a specific goal ("pick up the
# alphabet soup") never trips it. Shared source of truth for both the
# ``GroundedSubtask`` schema validator (below) and the reasoner node's
# runtime execute gate (``openral_reasoner_ros.reasoner_node``).
_COLLECTIVE_TARGET_RE: re.Pattern[str] = re.compile(
    r"\b(?:all|every|each|both|everything)\b|\b(?:objects|items|things)\b",
    re.IGNORECASE,
)


def is_collective_target(text: str) -> bool:
    """True when ``text`` targets a *set* rather than one specific object.

    A quantifier (``all``/``every``/``each``/``both``/``everything``) or a bare
    generic plural (``objects``/``items``/``things``). Narrow by design: a
    specific goal never trips it.

    Example:
        >>> is_collective_target("put all the objects in the basket")
        True
        >>> is_collective_target("pick up the alphabet soup and put it in the basket")
        False
    """
    return _COLLECTIVE_TARGET_RE.search(text) is not None


class GroundedSubtask(BaseModel):
    """One subtask bound to exactly ONE specific object.

    Makes the "smallest actionable unit" invariant a *type*: ``object_ref`` is
    the single concrete object (or place) this subtask acts on, and ``text`` is
    the instruction handed to the skill (the VLA prompt). The validator forbids a
    collective/quantified ``object_ref`` or ``text`` and requires ``text`` to name
    its ``object_ref`` — so an ungrounded "pick up the first batch of objects" is
    not a representable value and the provider's structured-output path re-prompts
    (the same mechanism that rejects a malformed ``ReasonerToolCall``).

    Attributes:
        object_ref: The single concrete object/place this subtask acts on
            (``"milk"``, ``"the fridge"``). Never a quantifier or generic plural.
        text: The instruction the skill receives, naming ``object_ref``
            (``"pick up the milk and put it in the basket"``).

    Example:
        >>> GroundedSubtask(object_ref="milk", text="pick up the milk and bag it").render()
        'pick up the milk and bag it'
        >>> is_collective_target(
        ...     GroundedSubtask(object_ref="milk", text="grab the milk").object_ref
        ... )
        False
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    object_ref: str = Field(
        min_length=1,
        description=(
            "The ONE specific object or place this subtask acts on, e.g. 'milk'. Never a "
            "quantifier or generic plural such as 'all objects'."
        ),
    )
    text: str = Field(
        min_length=1,
        description=(
            "Instruction the skill receives; must name object_ref, e.g. 'pick up the milk and "
            "put it in the basket'."
        ),
    )

    @model_validator(mode="after")
    def _check_grounded(self) -> GroundedSubtask:
        """Enforce the one-specific-object grounding invariant."""
        obj = self.object_ref.strip()
        text = self.text.strip()
        if not obj:
            raise ValueError("object_ref must name one concrete object")
        if not text:
            raise ValueError("subtask text must not be blank")
        if is_collective_target(obj):
            raise ValueError(
                f"object_ref {obj!r} is collective/quantified — name ONE specific object "
                "(enumerate the scene and emit one subtask per object instead)"
            )
        if is_collective_target(text):
            raise ValueError(
                f"subtask text {text!r} is collective — one specific object per subtask"
            )
        if obj.lower() not in text.lower():
            raise ValueError(
                f"subtask text {text!r} must name its object_ref {obj!r} (explicit grounding)"
            )
        return self

    def render(self) -> str:
        """The instruction string handed to ``MissionState`` / the skill."""
        return self.text.strip()


class DecomposeMissionTool(_ReasonerToolBase):
    """Tool variant — write the reasoner's typed task queue.

    The typed path for the ``decompose-mission`` playbook: the LLM
    emits an ordered list of finer subtasks and the node applies it to the
    deterministic ``MissionState``, replacing the free-form-JSON gap with
    structured output (CLAUDE.md §3). Two modes, selected by ``target_task_id``:

    * **populate** (``target_task_id`` empty) — build a fresh mission queue from
      ``subtasks``, refining the single-task seed when the operator goal needs a
      finer decomposition than a single prompt.
    * **subdivide** (``target_task_id`` set) — *flat-splice* the named blocked
      task in place with ``subtasks`` (``t2 → t2.1, t2.2``), bounded by
      ``DEFAULT_MAX_SUBDIVIDE_DEPTH``; past the
      bound the node hands off instead.

    Each subtask is a ``GroundedSubtask`` (one specific object),
    not a free string — so a collective "first batch of objects" cannot be
    emitted. The node renders them to ``MissionState`` task text via
    ``rendered_subtasks``.

    Like every ``ReasonerToolCall`` variant it **holds no authority over
    actuation** — it only edits the S2 task ledger; a bad
    decomposition yields a worse plan the safety kernel still vetoes.

    Attributes:
        tool: Discriminator (always ``"decompose_mission"``).
        subtasks: Ordered, non-empty list of ``GroundedSubtask`` — each acts
            on exactly one specific object and becomes a ``TaskState``.
        target_task_id: ``TaskState.task_id`` of the blocked task to subdivide
            (e.g. ``"t2"``); empty string populates/replaces the whole queue.
    """

    tool: Literal["decompose_mission"] = "decompose_mission"
    subtasks: list[GroundedSubtask] = Field(
        min_length=1, description="Ordered subtasks, one specific object each."
    )
    target_task_id: str = Field(
        default="",
        description="Active task id to subdivide, e.g. 't2'; empty replaces the whole queue.",
    )

    def rendered_subtasks(self) -> list[str]:
        """The ordered subtask instruction strings for ``MissionState``."""
        return [s.render() for s in self.subtasks]


class AbandonTaskTool(_ReasonerToolBase):
    """Tool variant — give up the mission's active task and move on to the next one.

    For a task the reasoner cannot finish from here (a retry would repeat a failure the
    scene shows is not recoverable, e.g. the object fell out of reach). The mission ledger
    records it abandoned with ``reason`` and activates the next task; the last task's
    abandon ends the mission. Refused while a skill is in flight. Moves nothing.

    Attributes:
        tool: Discriminator (always ``"abandon_task"``).
        reason: Why the task is given up (logged, and shown on the mission ledger).
    """

    tool: Literal["abandon_task"] = "abandon_task"
    reason: str = Field(min_length=1, description="Why this task cannot be finished from here.")


class WaitTool(_ReasonerToolBase):
    """Tool variant — deliberate no-op: observe and wait for the next tick.

    The reasoner's tool choice is forced where the model allows it
    (``tool_choice="any"`` / ``"required"``), so without this variant the LLM
    MUST act every tick even
    when the correct decision is "nothing to do yet" — e.g. a skill is mid-
    execution and progress is nominal, or the mission is finished and no new
    goal has arrived. Forcing an action in those states produces spurious
    read-only queries or operator-prompt spam. ``wait`` makes "do nothing this
    tick" an explicit, logged, traceable decision instead of a side effect.

    Dispatch: none. The node records the call (rationale included) on the
    reasoner span and returns — no ROS traffic, no actuation, no state change.
    Under ``tool_choice="auto"`` (models that refuse forced tool use) the
    model has to pick this variant itself: a prose reply is not decoded to it,
    because ``wait`` is exempt from the retry cap and a model stuck in prose
    would stall the mission silently.

    One ``wait`` covers a whole wait (issue #620): ``ReasonerCore`` holds the
    heartbeat until the ``until`` condition or ``timeout_s`` (always bounded —
    the deadline fallback, CLAUDE.md §3). Any event tick (safety, failure,
    operator prompt, skill result) breaks the hold early.

    Attributes:
        tool: Discriminator (always ``"wait"``).
        until: What ends the wait — ``next_event`` (any new context: perception,
            reward, failure, prompt), ``skill_result`` (the in-flight skill's
            terminal result; ignores perception churn), ``operator`` (only an
            operator prompt or another event tick), or ``timeout`` (only the
            timeout).
        timeout_s: Upper bound on the wait, seconds. The reasoner re-decides
            when it lapses.
    """

    tool: Literal["wait"] = "wait"
    until: Literal["next_event", "skill_result", "operator", "timeout"] = Field(
        default="next_event",
        description=(
            "What ends the wait: 'next_event' = any new information in the snapshot; "
            "'skill_result' = the in-flight skill finishing (ignores perception churn); "
            "'operator' = an operator reply; 'timeout' = only timeout_s. Safety stops, "
            "failures and operator prompts always end a wait early."
        ),
    )
    timeout_s: float = Field(
        default=30.0,
        gt=0.0,
        le=300.0,
        description="Re-decide after this many seconds even if nothing happened.",
    )


ReasonerToolCall: TypeAlias = Annotated[
    ExecuteRskillTool
    | ReloadGstPipelineTool
    | LifecycleTransitionTool
    | EmitPromptTool
    | WaitTool
    | AbandonTaskTool
    | RecallObjectTool
    | ResolvePlaceTool
    | LocateInViewTool
    | QuerySceneTool
    | ClearHoldTool
    | QueryTaskProgressTool
    | MemoryWriteTool
    | MemorySearchTool
    | DecomposeMissionTool,
    Field(discriminator="tool"),
]
"""Discriminated union over the reasoner tool variants.

The discriminator field is ``tool`` (a string ``Literal`` on each
variant), and it is declared as one: a malformed payload reports only
the errors of the variant it tagged itself as, instead of every
variant's. The caller always sets ``tool`` from the provider's function
name before validating (``openral_reasoner.tool_use``), so an untagged
payload is a bug in the caller, not a shape to guess at.

Consumers decode an LLM tool-use payload with::

    from pydantic import TypeAdapter
    from openral_core import ReasonerToolCall

    call = TypeAdapter(ReasonerToolCall).validate_json(payload)

Producers (LLM clients) serialise via ``call.model_dump_json()``.

Actuation/effect palette: ``ExecuteRskillTool``,
``ReloadGstPipelineTool``, ``LifecycleTransitionTool``,
``EmitPromptTool``, ``WaitTool``. Read-only query variants (no
actuation authority): ``RecallObjectTool``, ``ResolvePlaceTool``,
``LocateInViewTool``, ``QuerySceneTool``,
``QueryTaskProgressTool``, ``MemorySearchTool``. Write-to-memory:
``MemoryWriteTool``. S2-ledger-only: ``DecomposeMissionTool``
(populates/flat-splices ``MissionState``'s task queue, never actuation).

Extending the palette requires (a) a new variant here, (b) the corresponding
ROS-side dispatch in ``openral_reasoner_ros.reasoner_node``, (c) a CLAUDE.md
§3 amendment if the new tool shifts the reasoner's authority surface.
The query variants' dispatch + result-return path is wired separately; until
then they are a typed contract not yet exposed in the live provider palette.
"""
