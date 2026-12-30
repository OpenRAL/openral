"""``openral deploy sim`` — boot the full ROS graph against a digital-twin HAL.

Sibling of ``openral deploy run``, which boots the same graph on real hardware: both shell
``ros2 launch openral_rskill_ros deploy_e2e.launch.py`` so the operator gets
dashboard + C++ safety kernel + reasoner + prompt router + runtime
(world_state + skill_runner) + HAL in one command, against the HAL's
digital-twin (MuJoCo viewer) mode.

The launch graph is robot-agnostic — one ``deploy_e2e.launch.py`` for every
robot; the CLI resolves everything robot-specific from data: the manifest
(``$OPENRAL_ROBOTS_DIR/<robot_id>/robot.yaml`` or ``robots/<robot_id>/robot.yaml``)
and the DeployScene. There is no per-robot Python table — the HAL node spec
is derived by ``_derive_hal_spec`` (every robot runs the one manifest-driven
node in ``openral_hal_node``), and whether the sim HAL scene-attaches or builds a
bare twin is decided by the scene (``_scene_builds_bare_twin``).

No envelope YAML file on either side: the robot manifest is the single
source of truth for the safety kernel envelope.
``deploy_e2e.launch.py``'s ``compose_runtime_graph`` callback loads
``robot.yaml`` via Pydantic at launch time, calls
``openral_safety.envelope_loader.compute_intersection(robot, skill=None)``
+ ``kernel_params_from_envelope(...)``, and forwards each field of the
resulting ``EnvelopeIntersection`` as a ROS parameter on the kernel
node (``cpp/openral_safety_kernel/src/envelope.cpp`` — `n_dof`,
`joint_position_min/max`, `joint_velocity_max`, `joint_torque_max`, scalar
caps, deadman flag). The legacy ``envelope_file:=PATH`` path was removed.

The reasoner is NOT preselected: it walks ``rskills/`` and filters by the
robot's capabilities at on_configure, so ``deploy sim`` intentionally takes
no ``--rskill`` — switching skills is the reasoner's job, not the operator's
bring-up command.
"""

from __future__ import annotations

import contextlib
import errno
import hashlib
import importlib
import importlib.metadata
import importlib.util
import json
import os
import pwd
import re
import shlex
import shutil
import signal
import socket
import struct
import subprocess
import sys
import sysconfig
import tempfile
import threading
import time
import uuid
from collections.abc import Callable, Collection, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Final, Literal

import typer
import yaml
from openral_core import (
    POLICY_KINDS,
    ROS_WRAPPER_KINDS,
    EmbodimentKind,
    commercial_deployment_from_env,
)
from openral_core.code_refs import import_code_ref
from openral_core.dds_loopback import (
    FASTDDS_PROFILES_ENV,
    FASTDDS_SKIP_DEFAULT_ENV,
    own_cyclone_uri,
)
from openral_core.exceptions import (
    ROSCapabilityMismatch,
    ROSConfigError,
    ROSRuntimeError,
    ROSSafetyViolation,
)
from openral_core.gpu import detect_gpu_vram_gb
from openral_core.ros_graph_scope import (
    ALLOW_NETWORK_ROS_ENV,
    ROS_SCOPE_VARS,
    networked_ros_scope,
    ros_domain,
)
from rich.console import Console
from rich.markup import escape

from openral_cli._cyclone import (
    CYCLONE_CONFIG,
    CYCLONEDDS_URI_ENV,
    apply_cyclone_config,
    missing_cyclone_settings,
)
from openral_cli._launch_guard import _same, _stat
from openral_cli._load_errors import readable_load_errors

if TYPE_CHECKING:
    from openral_core import (
        DeployScene,
        PlaceZone,
        RobotDescription,
        RSkillManifest,
        SensorOverlay,
        SensorSpec,
        VisionAttachmentRuntime,
    )
    from openral_core.start_record import StartRecord

__all__ = [
    "LaunchInvocation",
    "assert_ros2_packages_discoverable",
    "deploy_sim_command",
    "resolve_launch_invocation",
]

_console = Console(soft_wrap=True)


@dataclass(frozen=True)
class _HalSpec:
    """HAL spawn descriptor, derived from the manifest + DeployScene (no per-robot table).

    Every robot runs the one manifest-driven HAL lifecycle node shipped by the
    ``openral_hal_node`` ROS package; robot identity comes from the
    ``robot_yaml`` parameter, never from the package. ``node_name`` is the ROS
    node NAME ``openral_hal_<robot_id>`` (the launch overrides the name), which
    namespaces the node's topics and services — it is not a package name.

    ``bare_twin_sim`` is a property of the SCENE, not the robot: see
    ``_scene_builds_bare_twin``.
    """

    package: str
    executable: str
    node_name: str
    bare_twin_sim: bool = False


_GENERIC_HAL_PACKAGE: Final = "openral_hal_node"
#: Kinds whose base never moves, so a base-frame box stays on the furniture it names.
_FIXED_BASE_KINDS: Final = frozenset({EmbodimentKind.MANIPULATOR, EmbodimentKind.BIMANUAL})


def _check_place_zone_frames(
    zones: Sequence[PlaceZone],
    description: RobotDescription,
    robot_id: str,
    *,
    map_published: bool,
) -> None:
    """Refuse a place zone in a frame its robot cannot hold it in (``PlaceZone``).

    A zone's ``region.frame_id`` is the robot base frame (the voxel grid's) — only on a
    fixed-base kind, where the base cannot carry the box away from the furniture — or the
    robot's ``map_frame``, when this deploy has a map (``map_published``: its SLAM, or the
    platform's own navigation), gravity-aligned so the tracker can re-express it yaw-only
    (``rebase_box``). The ``odom_frame`` is refused: odometry drifts while a mobile base
    drives, so an odom box slides off the furniture, and a fixed base publishes no odom.
    Any other frame is refused.

    Args:
        zones: The scene's declared place zones.
        description: The robot manifest.
        robot_id: The robot id, for messages.
        map_published: Something in this deploy publishes ``map_frame``.

    Raises:
        ROSConfigError: A zone in the base frame of a moving base, in the odom frame, in the
            map frame of a deploy without a map, in an unknown frame, a map-frame zone that
            is not gravity-aligned, or an alias repeated among base-frame zones.
    """
    from openral_core.geometry import is_gravity_aligned

    # A repeated alias names the same slot at several stations; only a map-frame zone can
    # be told apart by station (the tracker's reach choice). Among base-frame zones it is
    # ambiguous at every pose: refused, as before such repeats were allowed at all.
    base_aliases = [
        a for z in zones if z.region.frame_id == description.base_frame for a in z.aliases
    ]
    repeated = sorted({a for a in base_aliases if base_aliases.count(a) > 1})
    if repeated:
        raise ROSConfigError(
            f"place_zones of {robot_id!r} repeat the alias(es) {repeated} among zones in the "
            f"base frame {description.base_frame!r}; only map-frame zones may share one "
            "(PlaceZone)."
        )
    for zone in zones:
        frame = zone.region.frame_id
        if frame == description.base_frame:
            if description.embodiment_kind not in _FIXED_BASE_KINDS:
                raise ROSConfigError(
                    f"place_zones on a {description.embodiment_kind.value!r} robot "
                    f"({robot_id!r}): zone {zone.name!r} is a box fixed in the robot base "
                    f"frame {frame!r}, declared only for a fixed-base station; declare it in "
                    f"the map frame {description.map_frame!r} instead (PlaceZone)."
                )
        elif frame == description.map_frame:
            if not map_published:
                raise ROSConfigError(
                    f"place zone {zone.name!r} is in {robot_id!r}'s map frame {frame!r}, but "
                    "nothing in this deploy publishes it (SLAM off and the platform does not "
                    "own navigation): the zone would never resolve. Enable SLAM, or declare "
                    "it in the base frame of a fixed-base robot (PlaceZone)."
                )
            if not is_gravity_aligned(zone.region.pose.quat_xyzw):
                raise ROSConfigError(
                    f"place zone {zone.name!r} in {frame!r} must be gravity-aligned (a yaw-only "
                    "quaternion): it is re-expressed in the base frame yaw-only (PlaceZone)."
                )
        elif frame == description.odom_frame:
            raise ROSConfigError(
                f"place zone {zone.name!r} is in {robot_id!r}'s odom frame {frame!r}: odometry "
                "drifts while the base drives, so the box would slide off the furniture (and a "
                f"fixed base publishes no odom). Declare it in the map frame "
                f"{description.map_frame!r} (PlaceZone)."
            )
        else:
            raise ROSConfigError(
                f"place zone {zone.name!r} is in {frame!r}, which is neither {robot_id!r}'s "
                f"base frame {description.base_frame!r} nor its map frame "
                f"{description.map_frame!r} (PlaceZone)."
            )


def _scene_builds_bare_twin(deploy_scene: DeployScene | None) -> bool:
    """Whether ``deploy sim`` builds a bare MuJoCo twin instead of scene-attaching.

    Bare twin when the DeployScene composes its own arena (``composition``)
    or names a scene id that ``openral_sim.SCENES`` cannot build (nothing to
    attach to); otherwise the HAL scene-attaches (``SimAttachedHAL`` around
    the scene's ``SimRollout``). No scene at all (``--robot`` only) is a bare
    twin too. A bare twin is the ``MujocoArmHAL`` (``SimAttachedHAL``) built from
    the composition ``openral_hal.resolver.twin_scene_composition`` picks, with the
    same attachment API, ``reset_episode`` and per-goal grading (#683).
    """
    if deploy_scene is None or deploy_scene.composition is not None:
        return True
    try:
        from openral_sim import SCENES  # reason: defer optional dep
    except ImportError:
        return True
    return deploy_scene.scene.id not in SCENES


def _derive_hal_spec(robot_id: str, deploy_scene: DeployScene | None) -> _HalSpec:
    """Build the ``_HalSpec`` for ``robot_id`` — see ``_HalSpec`` for the rule."""
    from openral_cli._dds_scope import hal_node_name  # reason: deferred

    return _HalSpec(
        package=_GENERIC_HAL_PACKAGE,
        executable="lifecycle_node.py",
        node_name=hal_node_name(robot_id),
        bare_twin_sim=_scene_builds_bare_twin(deploy_scene),
    )


@dataclass(frozen=True)
class LaunchInvocation:
    """Resolved ``ros2 launch`` argv + the metadata that built it.

    Returned by ``resolve_launch_invocation`` so the dispatcher can
    pretty-print under ``--dry-run`` and the unit tests can assert on
    the resolved fields without touching ``subprocess``.
    """

    robot_id: str
    robot_yaml: Path
    robot_manifest_name: str
    sensors: tuple[SensorSpec, ...]
    """The sensors the launch gets: the robot manifest's plus the deploy scene's."""
    hal: _HalSpec
    hal_params: dict[str, object]
    hal_mode: str
    """``"sim"`` (``openral deploy sim``) or ``"real"``
    (``openral deploy run``). Forwarded into the launch as ``hal_mode:=…`` so
    the reasoner's action-mode palette gate matches the HAL this graph
    brings up (sim admits cartesian/OSC skills the scene's robosuite OSC
    controller can execute; real admits only the robot's declared
    ``supported_control_modes``)."""
    reset_to_pose_service: str
    """Deprecated and unused: no longer passed to the launch. Startup motion uses checked
    actions, and a real HAL serves no reset."""
    approach_skill_id: str
    """MoveIt approach rSkill id (e.g. ``OpenRAL/rskill-moveit-multi-motion``)
    forwarded into the launch as ``approach_skill_id:=…`` so the skill_runner
    plans a collision-free MoveGroup motion to the next skill's ``starting_pose``
    instead of the runner's kernel-checked joint ramp. Empty (the default) uses
    that ramp; opt in once a ``move_group`` is in the graph."""
    preload_rskill_id: str
    """``DeployRuntime.preload_rskill_id`` forwarded as ``preload_rskill_id:=…``
    so the skill_runner loads the scene's policy right after activation, outside
    any goal's watchdog window. Empty = no preload."""
    preload_rskill_revision: str
    """``DeployRuntime.preload_rskill_revision`` forwarded as
    ``preload_rskill_revision:=…`` with the preload id. Empty = unpinned."""
    preload_prompt: str
    """``DeployRuntime.preload_prompt`` forwarded as ``preload_prompt:=…``; the
    warm-up prompt only (the policy is resident per id + revision and takes
    each goal's prompt per step)."""
    enable_slam: bool
    """Opt-in. Set by ``openral deploy sim --enable-slam``;
    forwarded into the launch as ``enable_slam:=true``."""
    slam_backend: str
    """Which SLAM backend the launch composes when
    ``enable_slam`` is true: ``"lidar"`` (slam_toolbox, needs ``/scan``),
    ``"visual"`` (cuVSLAM + nvblox, camera-based, for lidar-less robots),
    or ``"none"`` (no SLAM). Resolved from capabilities — ``has_lidar``
    selects ``lidar`` (it wins when both flags are set, needing no AI depth
    model); else ``has_vision_slam`` selects ``visual``. Forwarded as
    ``slam_backend:=…``."""
    slam_visual_impl: str
    """Which cuVSLAM engine the ``visual`` backend composes:
    ``"isaac_ros"`` (composable ``isaac_ros_visual_slam`` C++ node, needs the
    Isaac ROS apt stack) or ``"pycuvslam"`` (in-process PyCuVSLAM wheel, stereo
    only). From ``DeployRuntime.slam_visual_impl``; defaults to ``"isaac_ros"``.
    Forwarded as ``slam_visual_impl:=…``; only consumed when ``slam_backend`` is
    ``"visual"``."""
    slam_stereo_cameras: tuple[str, str] | None
    """The ``(left, right)`` camera names for the visual SLAM stereo rig, from
    ``DeployRuntime.slam_stereo_cameras``. Each maps to
    ``/openral/cameras/<name>/image`` (+ ``/camera_info``). Forwarded as
    ``slam_stereo_cameras:=<left>,<right>`` only when set, so the launch overrides
    the visual impl's default ``left``/``right`` topics."""
    slam_mono_camera: str | None
    """The single RGB camera for the visual SLAM **mono RGBD** path, from
    ``DeployRuntime.slam_mono_camera`` (pycuvslam only). Auto-composes the DA3
    depth provider + nvblox so one camera yields pose + occupancy grid + voxels.
    Forwarded as ``slam_mono_camera:=<name>`` only when set; mutually exclusive
    with ``slam_stereo_cameras``."""
    slam_depth_sidecar_autostart: bool
    """Whether the launch spawns the DA3 depth sidecar for the mono RGBD path,
    from ``DeployRuntime.slam_depth_sidecar_autostart`` (default ``True``).
    Forwarded as ``slam_depth_sidecar_autostart:=false`` only when
    ``slam_mono_camera`` is set and the scene opts out (operator-run /
    shared sidecar)."""
    estimated_depth_camera: str | None
    """The RGB camera whose estimated depth feeds the world-collision map, from
    ``DeployRuntime.estimated_depth_camera``, or the one qualifying RGB camera when an
    explicit ``enable_octomap`` has no other cloud (``auto_estimated_depth_camera``).
    Forwarded as ``estimated_depth_camera:=<name>`` only when set; its cloud is octomap's
    input (``deploy_cloud_topic``)."""
    enable_nav2: bool
    """Opt-in for the Nav2 navigation stack. Set by
    ``openral deploy sim --enable-nav2``; forwarded into the launch as
    ``enable_nav2:=true``. Defaults to ``has_lidar`` — every robot
    that runs slam_toolbox needs a planner to consume the resulting
    map, so the two are auto-co-enabled."""
    enable_octomap: bool
    """Opt-in for the world-collision perception leg
    (octomap_server + openral_octomap_bridge + the kernel's
    capsule-vs-voxel check). Set by ``openral deploy sim --enable-octomap``;
    forwarded as ``enable_octomap:=true``. Defaults to "auto" = the robot
    manifest declares a depth SensorSpec (nothing to map otherwise)."""
    octomap_cloud_topic: str | None
    """The PointCloud2 ``octomap_server`` maps, from
    ``DeployRuntime.octomap_cloud_topic``. Forwarded as
    ``octomap_cloud_topic:=<topic>`` only when the scene pins it; ``None``
    lets the launch derive ``/openral/cameras/<depth sensor>/points`` from the
    manifest (the sim sensor bridge's back-projected depth), which no node
    publishes under ``hal_mode:=real``."""
    clock_origin: str
    """ClockAuthority origin forwarded as ``clock_origin:=…``. Derived from
    the deployment: simulator-owned elapsed time for sim backends that expose
    ``sim_time_ns``; host wall time for real deployments or clock-less scenes.
    Operators do not choose ROS ``use_sim_time`` directly."""
    enable_object_detector: bool
    """Object-detection perception leg
    (ros_image_detector_node → /openral/perception/objects → world-state
    object-lift → /openral/world_voxels). **On by default**; disabled with
    ``openral deploy sim --no-object-detector``. Forwarded as
    ``enable_object_detector:=true|false``. Auto-downgrades to ``false`` when no
    backend is available (omdet deps absent *and* the RT-DETR ONNX missing)."""
    object_detector_onnx: Path
    """Absolute path to the RT-DETR ONNX weights used by the legacy /
    fallback detector path. Forwarded as ``object_detector_onnx:=<path>``.
    Defaults to the in-tree ``rskills/rtdetr-coco-r18/model.onnx``; passing it
    explicitly selects the fixed-label RT-DETR path over the omdet default."""
    object_detector_manifest: str
    """Path to a kind:detector rSkill manifest. When set,
    the detector node builds its backend from the manifest (runtime:pytorch →
    the open-vocab LocateAnything VLM sidecar; runtime:onnx → RT-DETR ONNX).
    Forwarded as ``object_detector_manifest:=<path>``. Empty = the RT-DETR ONNX
    fallback. By default (no explicit override) this resolves to the
    ``omdet-turbo-indoor`` manifest when the omdet deps are importable. A token
    without a ``.yaml`` suffix is an alias for ``rskills/<alias>/rskill.yaml``
    (e.g. ``sam3-continuous``), as for ``object_detector_locators``."""
    object_detector_query: str
    """Initial open-vocabulary query for a VLM detector
    (e.g. 'red mug'). Forwarded as ``object_detector_query:=<text>``. Empty =
    the manifest's ``detector.labels`` default. Ignored by ONNX detectors."""
    object_detector_locators: tuple[str, ...]
    """Resolved manifest paths of the ``mode: on_demand`` open-vocab
    locators to bring up alongside the continuous detector. The launch builds one
    namespaced lifecycle node per entry (``/openral/perception/<alias>/locate_in_view``)
    so the reasoner can choose a model via ``LocateInViewTool.detector``. Forwarded
    as ``object_detector_locators:=<comma-joined paths>`` only when non-empty.
    Defaults to the omdet-turbo-locator manifest when the detector is on and the
    omdet deps are importable (LocateAnything is opt-in via an explicit path)."""
    spatial_memory_ingest: bool
    """Opt-in. Set by ``openral deploy sim --spatial-memory-ingest``;
    forwarded as ``spatial_memory_ingest:=true``. The reasoner then accumulates
    a durable SpatialMemory from the object-lift producer's
    ``WorldState.detected_objects`` so ``recall_object`` recalls what the robot
    has seen. Defaults to "auto" = enabled when the object detector is."""
    enable_foxglove: bool
    """On with the dashboard unless ``--no-foxglove`` (ADR-0129: the dashboard's 3D view
    proxies it at ``/ws``); forwarded as ``enable_foxglove:=…``. Spawns the read-only
    ``foxglove_bridge`` as part of the deploy-sim runtime graph so operators
    can view the live scene (cameras, /tf, joint states, nav map) in
    Foxglove Studio without an extra bring-up step. Cannot actuate the robot
    (view-only; ``clientPublish``/``services`` capabilities omitted)."""
    foxglove_port: int
    """Foxglove WebSocket port. Forwarded as ``foxglove_port:=…``.
    Default 8765 (the ``foxglove_bridge`` upstream default)."""
    unit_serial: str | None
    """The unit's serial (``resolve_unit_identity``); keys its start record."""
    initial_task_prompt: str
    """Operator goal delivered to the reasoner at startup (cli priority).

    Sourced only from ``--initial-task`` (or a later live ``/openral/prompt``);
    deploy never derives it from scene tasks. Forwarded as
    ``initial_task_prompt:=<text>`` to the launch file. Empty = the reasoner
    idles until an operator prompt arrives."""
    enable_reward_monitor: bool
    """Whether the Robometer reward monitor is brought up
    co-active with the VLA. When true the deploy preflight checks the VLA↔reward
    VRAM pairing (``_preflight_reward_vram_fit``) before bringing up ROS."""
    reward_monitor_manifest: str
    """The RESOLVED reward-monitor manifest path. Defaults from the
    capability-matched VLA palette's ``reward_rskill_name`` (the pairing the
    reasoner will honour) when ``--reward-monitor-manifest`` is not given; empty
    when no reward monitor is active. Forwarded as ``reward_monitor_manifest:=…``."""
    argv_template: list[str]
    """``argv_template`` carries ``HAL_PARAMS_FILE_PLACEHOLDER`` where
    the temp HAL-params YAML path goes. The dispatcher substitutes it
    once the file exists."""


def _is_rskill_alias(token: str) -> bool:
    """Whether a manifest token is an ``rskills/`` alias, not a path.

    An alias is a bare name: no path separator and no file suffix. Anything else is a
    path, resolved as paths always were.

    Example:
        >>> _is_rskill_alias("sam3-continuous")
        True
        >>> _is_rskill_alias("rskills/sam3-continuous/rskill.yaml"), _is_rskill_alias("det.yml")
        (False, False)
        >>> _is_rskill_alias("my/detector")
        False
    """
    path = Path(token)
    return bool(token) and path.name == token and not path.suffix


def repo_root_from(start: Path) -> Path:
    """Locate the repo root holding the ``robots/`` + ``rskills/`` manifest trees.

    Resolution order — first hit wins:

        1. ``$OPENRAL_REPO_ROOT`` when set (explicit override always wins).
        2. Walking up from ``start`` (normally this module's ``__file__``),
           which resolves a source checkout or an editable install.
        3. Walking up from the current working directory, which resolves a
           **wheel** install (``pip``/``uv tool install openral-cli``) invoked
           from inside a checkout.

    Step 3 is what makes this work off a published wheel at all. The manifest
    trees are repo data, not package data, so a site-packages ``__file__`` has
    no ``robots/`` ancestor and step 2 can never succeed there — without a cwd
    fallback ``openral deploy sim`` was unusable from any wheel install, with
    no flag or env var to point it at a checkout.

    Note this is a genuinely different problem from the one ``openral install
    ros`` solved by packaging its bootstrap scripts as wheel data: ``robots/``
    and ``rskills/`` are user-editable fixture trees that a deploy is expected
    to read (and that operators add their own robots to), not fixed assets we
    could vendor into the distribution.

    Args:
        start: Path to begin the upward walk from.

    Returns:
        The absolute repo root containing both ``robots/`` and ``rskills/``.

    Raises:
        ROSConfigError: When no candidate yields a directory holding both
            manifest trees.

    Example:
        >>> from pathlib import Path
        >>> root = repo_root_from(Path(__file__))
        >>> (root / "robots").is_dir() and (root / "rskills").is_dir()
        True
    """

    def _walk_up(origin: Path) -> Path | None:
        here = origin.resolve()
        for ancestor in (here, *here.parents):
            if (ancestor / "robots").is_dir() and (ancestor / "rskills").is_dir():
                return ancestor
        return None

    from openral_rskill.loader import REPO_ROOT_ENV, repo_root_override

    env_root = os.environ.get(REPO_ROOT_ENV)
    if env_root:
        override = repo_root_override()
        if override is not None:
            return override
        candidate = Path(env_root).expanduser().resolve()
        raise ROSConfigError(
            f"OPENRAL_REPO_ROOT={env_root} does not look like an OpenRAL checkout; "
            f"expected {candidate} to contain both robots/ and rskills/."
        )

    for origin in (start, Path.cwd()):
        found = _walk_up(origin)
        if found is not None:
            return found

    raise ROSConfigError(
        f"Could not locate the OpenRAL repo root (searched upward from {start} "
        f"and from the current directory {Path.cwd()}); expected an ancestor "
        "containing both robots/ and rskills/.\n"
        "The robots/ and rskills/ manifest trees ship with the git repo, not "
        "inside the installed package, so a wheel install needs to be pointed "
        "at a checkout:\n"
        "  git clone https://github.com/OpenRAL/openral.git\n"
        "  cd openral && openral deploy sim --config <scene.yaml>\n"
        "or set OPENRAL_REPO_ROOT=/path/to/openral."
    )


_repo_root_from = repo_root_from  # the old private name


def _load_scene_robot_id(
    config: Path, requested: str | None = None, *, sim: bool = True
) -> str | None:
    """Bind the deploy robot for a DeployScene YAML, or return None.

    Strict DeployScene loading: ``openral deploy sim --config``
    accepts a DeployScene YAML only (scene + optional robot, no task).
    SimScene / BenchmarkScene YAMLs are rejected with a redirect message.

    ``requested`` (``--robot``) wins over the YAML's ``robot_id:``. For a
    scene registered in ``openral_sim.SCENES`` the choice goes through
    ``SCENES.resolve_robot`` — the rule ``sim run`` / ``benchmark`` / the sim
    HAL share — so a robot the scene cannot build is refused and a fixed
    scene supplies its default. Unregistered (real-robot) scene ids pass the
    choice through unchanged, as does ``sim=False`` (``deploy run`` drives
    the real robot; the scene only describes its workcell). ``None`` means
    nothing named a robot.

    Raises:
        ROSConfigError: the YAML fails to load, or the robot is not one the
            registered scene can instantiate.
    """
    from openral_core import DeployScene, load_scene_strict  # reason: defer schema import

    try:
        env = load_scene_strict(str(config), DeployScene)
    except (ROSConfigError, FileNotFoundError) as exc:
        raise ROSConfigError(f"failed to load --config {config}: {exc}") from exc
    chosen = requested or env.robot_id
    if not sim:
        return chosen
    try:
        from openral_sim import SCENES  # reason: defer optional dep
    except ImportError:
        return chosen
    scene_id = env.scene.id
    if scene_id not in SCENES or (chosen is None and SCENES.allowed_robots(scene_id) is None):
        return chosen
    return SCENES.resolve_robot(scene_id, chosen)


def _scan_params_from_description(description: RobotDescription) -> dict[str, object]:
    """Map a robot's ``lidar_2d`` sensor to HAL ``scan_*`` ROS params.

    Single source of truth — ``openral deploy sim`` forwards these
    to the HAL instead of hardcoding a per-robot scan envelope. Returns
    an empty dict when the robot declares no LiDAR (non-mobile robots,
    no scan synthesis), so the call site is a no-op for them.
    """
    lidar = description.lidar_sensor
    if lidar is None:
        return {}
    params: dict[str, object] = {}
    if lidar.rate_hz:
        params["scan_publish_rate_hz"] = lidar.rate_hz
    if lidar.n_channels is not None:
        params["scan_n_beams"] = lidar.n_channels
    if lidar.range_max_m is not None:
        params["scan_max_range_m"] = lidar.range_max_m
    if lidar.range_min_m is not None:
        params["scan_min_range_m"] = lidar.range_min_m
    return params


def _vision_attachment_hal_params(leg: VisionAttachmentRuntime) -> dict[str, object]:
    """Map an enabled ``DeployRuntime.vision_attachment`` block to the HAL's ROS params.

    The HAL node's ``vision_attachment_*`` parameters (``openral_hal.lifecycle``) configure
    its attachment-evidence bridge. Every value is forwarded by name as declared; rclpy
    silently drops a name the HAL does not declare, so every name here must be one
    (``tests/integration/test_vision_attachment_hal_params_live.py`` pins it). The bridge
    back-projects the DEPTH stream, so its
    ``camera_info`` is the depth one; the RGB pair goes to the segmenter (launch args).

    Example:
        >>> from openral_core import VisionAttachmentRuntime
        >>> leg = VisionAttachmentRuntime(camera="head_zed", tf_frames={"l7": "ee"})
        >>> _vision_attachment_hal_params(leg)["vision_attachment_tf_frames"]
        ['l7=ee']
    """
    params: dict[str, object] = {
        "vision_attachment_enabled": True,
        "vision_attachment_camera": leg.camera,
        "vision_attachment_depth_topic": leg.depth_topic or "",
        "vision_attachment_camera_info_topic": leg.depth_camera_info_topic or "",
        "vision_attachment_deadline_s": leg.deadline_s,
        "vision_attachment_evidence_timeout_s": leg.evidence_timeout_s,
        "vision_attachment_grasp_target_enabled": leg.grasp_target_enabled,
        "vision_attachment_grasp_target_approach_m": leg.grasp_target_approach_m or 0.0,
        "vision_attachment_grasp_target_margin_m": leg.grasp_target_margin_m,
        "vision_attachment_grasp_target_premeasure": leg.grasp_target_premeasure,
        "vision_attachment_place_target_enabled": leg.place_target_enabled,
        "vision_attachment_release_timeout_s": leg.release_timeout_s,
    }
    # An empty YAML list has no ROS parameter type; the node's default is [""] = none.
    if leg.tf_frames:
        params["vision_attachment_tf_frames"] = [
            f"{link}={frame}" for link, frame in sorted(leg.tf_frames.items())
        ]
    return params


def _scene_backend_has_sim_clock(config: Path | None) -> bool:
    """Return whether the DeployScene's sim backend can be the OpenRAL clock authority.

    A bare MuJoCo twin always reports ``sim_time_ns``; a scene-attached HAL
    does when its scene is registered with ``SCENES.register(...,
    sim_clock=True)`` — not keyed on the YAML's ``scene.backend`` enum, which
    is descriptive and can be wrong.
    """
    if config is None:
        return False
    from openral_core import DeployScene, load_scene_strict

    scene = load_scene_strict(str(config), DeployScene)
    if _scene_builds_bare_twin(scene):
        return True
    from openral_sim import SCENES  # reason: defer optional dep; bare-twin check proved it imports

    return SCENES.meta(scene.scene.id).get("sim_clock") is True


def _scene_gripper_registration(config: Path | None) -> tuple[str, bool]:
    """The DeployScene's sim gripper registration: ``(gripper_convention, gripper_sign_only)``.

    Read from ``SCENES.register(..., gripper_convention=..., gripper_sign_only=...)``,
    where the backend that wraps the environment declares it. A bare MuJoCo twin and an
    unregistered scene have none (``("", False)``), so each end effector's own
    ``command_convention`` applies, linearly.
    """
    if config is None:
        return "", False
    from openral_core import DeployScene, load_scene_strict

    scene = load_scene_strict(str(config), DeployScene)
    if _scene_builds_bare_twin(scene):
        return "", False
    from openral_sim import SCENES  # reason: defer optional dep

    meta = SCENES.meta(scene.scene.id)
    value = meta.get("gripper_convention")
    return (str(value) if value else "", bool(meta.get("gripper_sign_only")))


def _resolve_clock_origin(
    *, hal_mode: str, config: Path | None, pinned: str | None = None, cloud_topic: str = ""
) -> str:
    """Resolve the OpenRAL clock authority origin for the launch graph.

    A scene's ``runtime.clock_origin`` (``pinned``) wins. Otherwise real
    deployments use host wall time, and sim deployments use simulator elapsed
    time when the deploy scene backend exposes a sim clock. Scene-attached HALs
    and bare MuJoCo twins both expose ``sim_time_ns``; clock-less scenes stay in
    host-wall time so ROS node clocks never pin at zero. A ``cloud_topic`` outside
    ``/openral/cameras/`` is a real driver stamping on wall-clock (a twin fed by a
    real camera), so it selects host wall time: under the sim clock octomap drops
    every such cloud as from the future.

    Raises:
        ROSConfigError: ``pinned`` is ``"simulation"`` on a real deploy, on a
            sim backend that exposes no clock, or with a real driver's cloud.
    """
    from openral_core import CAMERA_TOPIC_PREFIX

    external_cloud = bool(cloud_topic) and not cloud_topic.startswith(f"{CAMERA_TOPIC_PREFIX}/")
    has_sim_clock = hal_mode == "sim" and _scene_backend_has_sim_clock(config)
    if pinned == "simulation" and not has_sim_clock:
        where = "a real deploy" if hal_mode != "sim" else "a sim backend without a clock"
        raise ROSConfigError(
            f"runtime.clock_origin: simulation is pinned on {where}; nothing would "
            "publish /clock and every node's clock would stay at zero."
        )
    if pinned == "simulation" and external_cloud:
        raise ROSConfigError(
            f"runtime.clock_origin: simulation is pinned but octomap maps {cloud_topic!r}, a "
            "real driver stamping on wall-clock: octomap_server would drop every cloud as "
            "from the future. Pin clock_origin: host_wall or leave it unset."
        )
    if pinned is not None:
        return pinned
    return "simulation" if has_sim_clock and not external_cloud else "host_wall"


def _omdet_runtime_available() -> bool:
    """True when the OmDet-Turbo continuous detector's runtime deps are importable.

    The default object detector is omdet-turbo-indoor (open-vocabulary, grounds
    arbitrary indoor/kitchen objects rather than the fixed COCO-80 of RT-DETR).
    Its in-process zero-shot backend
    (``openral_runner.backends.gstreamer.omdet_turbo_detector.OmDetTurboDetector``)
    needs ``transformers`` + ``timm`` — the ``omdet`` dependency group. When they
    are absent (a checkout that only synced the base group),
    ``resolve_launch_invocation`` gracefully falls back to the in-tree
    RT-DETR COCO ONNX so ``deploy sim`` still brings up a detector instead of the
    node hard-failing at backend build.

    Patched in tests to exercise both branches without touching the environment.
    """
    # Local import: the probe is cheap and scoped to this one decision.
    import importlib.util

    return all(importlib.util.find_spec(mod) is not None for mod in ("transformers", "timm"))


def _object_detector_onnx_present(path: Path) -> bool:
    """True when the fallback RT-DETR COCO ONNX weights are on disk.

    The weights (``rskills/rtdetr-coco-r18/model.onnx``, ~2 MB) are gitignored, so
    they are present on a weights-fetched dev host but absent in a bare CI
    checkout. ``resolve_launch_invocation`` downgrades the detector leg off
    when neither omdet deps nor these weights can build a backend. Factored out so
    tests can exercise the fallback-selection logic without the gitignored binary.
    """
    return path.is_file()


def _resolve_slam_backend(*, has_lidar: bool, has_vision_slam: bool, enable_slam: bool) -> str:
    """Pick the SLAM backend the launch composes.

    Returns one of ``"lidar"`` (slam_toolbox; needs ``/scan``), ``"visual"``
    (cuVSLAM + nvblox; camera-based, for lidar-less robots), or ``"none"``.

    ``has_lidar`` wins when both flags are set: the 2D-lidar leg is the
    cheaper, proven path and needs no AI depth model. A resolved
    ``enable_slam`` of ``False`` (an explicit ``--no-enable-slam``) forces
    ``"none"`` so the forwarded ``slam_backend:=`` arg never contradicts the
    ``enable_slam:=false`` arg.

    Args:
        has_lidar: ``RobotCapabilities.has_lidar``.
        has_vision_slam: ``RobotCapabilities.has_vision_slam``.
        enable_slam: The resolved SLAM-on decision (manifest auto or flag).

    Returns:
        The backend identifier forwarded as the ``slam_backend`` launch arg.

    Example:
        >>> _resolve_slam_backend(has_lidar=False, has_vision_slam=True, enable_slam=True)
        'visual'
        >>> _resolve_slam_backend(has_lidar=True, has_vision_slam=True, enable_slam=True)
        'lidar'
        >>> _resolve_slam_backend(has_lidar=True, has_vision_slam=False, enable_slam=False)
        'none'
    """
    if not enable_slam:
        return "none"
    if has_lidar:
        return "lidar"
    if has_vision_slam:
        return "visual"
    return "none"


#: How far (m) a CONTEXT query's seed reaches past the target's seed box on every side: the
#: neighbours the hand may brush on the way in. *Calibration point.*
_CONTEXT_SEED_MARGIN_M = 0.15


def _object_queries_json(deploy_scene: DeployScene | None, prompt: str | None) -> str:
    """The prompt's standing ``ObjectQuery`` s as JSON, or ``""`` (issue #418).

    Only with ``runtime.object_tracking`` on and an Isaac ``placement_success`` task for
    ``prompt`` (verbatim): its objects and the destination object of each target region
    (``openral_reasoner.grounding.placement_queries``). A prompt the scene does not grade
    names nothing, and that is printed rather than guessed.

    The scene's own ``grasp_declaration.search_box`` (a sim-derived or reasoner seed box
    around one instance) becomes the ``seed`` of the TARGET query whose label its
    ``target_id`` names (``obj:orange_1`` → ``orange``, or that placement's ``label``): the
    tracker's map-seeded prompt inside it, so a class no open-vocabulary locator knows
    still grounds. A seed is a search hint only, never kernel geometry. A box whose
    ``evidence_ref`` is ``sim:`` (measured from the simulator's ground truth) never seeds:
    a real deploy has no such box, so the tracker is validated without it (logged at INFO
    as ``deploy.object_query_seed_dropped``).
    """
    runtime = deploy_scene.runtime if deploy_scene is not None else None
    if deploy_scene is None or runtime is None or runtime.object_tracking == "off" or not prompt:
        return ""
    raw = deploy_scene.scene.backend_options.get("placement_success")
    if raw is None:
        return ""
    from openral_core import ObjectQuery, ObjectRole
    from openral_reasoner.grounding import placement_queries
    from openral_sim.backends.isaac_sim import (  # reason: defer optional dep
        IsaacPlacementSuccess,
    )

    success = IsaacPlacementSuccess.model_validate(raw)
    placements = success.placements_for(prompt)
    if not placements:
        _console.print(
            f"[yellow]object tracking: the scene grades no task {prompt!r}; no object "
            "queries ride the declarations[/yellow]"
        )
        return ""
    queries = placement_queries(placements)
    decl = deploy_scene.grasp_declaration
    if (
        decl is not None
        and decl.search_box is not None
        and decl.search_box.evidence_ref.startswith("sim:")
    ):
        # A box measured from the simulator's ground truth is not a seed a real deploy
        # has: the tracker must ground the object from its own sensing, so it is validated
        # without one. The HAL still gets the declaration's search_box unchanged.
        import structlog

        structlog.get_logger(__name__).info(
            "deploy.object_query_seed_dropped",
            target_id=decl.target_id,
            evidence_ref=decl.search_box.evidence_ref,
            reason="sim ground truth is not a seed a real deploy has",
        )
        _console.print(
            f"[yellow]object tracking: not seeding {decl.target_id} from "
            f"{decl.search_box.evidence_ref!r} (sim ground truth)[/yellow]"
        )
    elif decl is not None and decl.search_box is not None:
        # The declared object's placement names its label (its detector label, else its
        # scene name), normalised as the queries' labels were.
        obj = decl.target_id.split(":", 1)[-1]
        named = [p.label or p.object for p in success.tasks.get(prompt, []) if p.object == obj]
        seeded = placement_queries([(named[0] if named else obj, None)])[0].label
        queries = tuple(
            q.model_copy(update={"seed": decl.search_box})
            if q.label == seeded and q.role is ObjectRole.TARGET and q.seed is None
            else q
            for q in queries
        )
    # The task's CONTEXT labels: neighbours the hand may brush (Spark R264/R265, 2026-10-22:
    # the fingers met an untracked tote neighbour, cells nothing explained).
    # Each waits for as many instances as the scene places objects named after it (the
    # runner waits for CONTEXT queries too, never requires them).
    context = dict.fromkeys(c for p in success.tasks.get(prompt, []) for c in p.context)
    objects = deploy_scene.scene.backend_options.get("objects", [])
    names = [
        str(o.get("name", ""))
        for o in (objects if isinstance(objects, list) else [])
        if isinstance(o, dict)
    ]
    # Seeded beside the target (its seed grown by `_CONTEXT_SEED_MARGIN_M`): the tracker's
    # map-seeded prompts land on the raised tops next to it first, not on the same class
    # elsewhere (Spark R282/R283, 2026-10-23: "carton" found shelf cartons, never the tote
    # neighbour the finger met). A sim ground-truth seed was dropped above; none here then.
    target_seed = next(
        (q.seed for q in queries if q.role is ObjectRole.TARGET and q.seed is not None), None
    )
    context_seed = (
        target_seed.model_copy(
            update={
                "half_extents": tuple(h + _CONTEXT_SEED_MARGIN_M for h in target_seed.half_extents)
            }
        )
        if target_seed is not None
        else None
    )
    queries += tuple(
        ObjectQuery(
            label=c,
            count="all",
            role=ObjectRole.CONTEXT,
            min_instances=max(1, sum(n.startswith(c.replace(" ", "_")) for n in names)),
            seed=context_seed,
        )
        for c in context
        if all(q.label != c for q in queries)
    )
    return json.dumps(
        [q.model_dump(mode="json", exclude_none=True) for q in queries], separators=(",", ":")
    )


def _require_groundable_targets(queries_json: str, locators: Sequence[str]) -> None:
    """Refuse a tracker that could never ground a TARGET query (issue #418).

    The tracker grounds a query through an on-demand locator (``locate_in_view``) or
    inside its seed box; a TARGET query with neither has nothing to find it with, and a
    tracker that cannot ground must never run silently.

    Raises:
        ROSConfigError: Tracking names a TARGET query with no seed and no locator is
            configured (``--object-detector-locator``).

    Example:
        >>> _require_groundable_targets('[{"label":"plate","role":"destination"}]', [])
        >>> _require_groundable_targets('[{"label":"orange","role":"target"}]', ["x.yaml"])
    """
    if not queries_json or locators:
        return
    blind = [
        q["label"]
        for q in json.loads(queries_json)
        if q.get("role") == "target" and q.get("seed") is None
    ]
    if blind:
        from openral_core.exceptions import ROSConfigError

        raise ROSConfigError(
            f"object tracking: TARGET quer{'y' if len(blind) == 1 else 'ies'} {blind} "
            "have no seed and no locator is configured, so the tracker could never ground "
            "them; pass --object-detector-locator (e.g. omdet-turbo-locator)."
        )


def _memory_bundle_launch_args(memory_dir: str) -> list[str]:
    """Derive the deploy_e2e.launch.py bundle args from a deploy memory-bundle dir.

    The bundle is a directory holding any of ``MEMORY.md`` (semantic memory),
    ``scene_graph.json`` (3D world-state graph), and ``map.yaml`` (2D occupancy grid).
    Each artifact is forwarded to its own consumer's launch arg. The dir must exist
    (the robot writes ``MEMORY.md`` into it); ``scene_graph.json`` / ``map.yaml`` are
    forwarded only when present, so a fresh bundle (empty dir) just starts the reasoner
    with empty memory and no preloaded scene/map. ``object_memory.json`` opts the
    world-state object memory into persistence (issue #636) the same way — when present
    (``{}`` to start empty) it is restored with every object uncertain and rewritten
    whenever the set of objects changes. Its poses are in the map frame, so opt in only
    where that frame is the same place every deploy (a fixed base, a saved map).
    """
    from openral_core.exceptions import ROSConfigError

    d = Path(memory_dir).expanduser()
    if not d.is_dir():
        raise ROSConfigError(
            f"--memory-dir {memory_dir!r} is not an existing directory. Create the bundle "
            "dir first (the robot writes MEMORY.md into it; place scene_graph.json / map.yaml "
            "there to preload the scene graph + occupancy grid)."
        )
    # memory_md_path may not exist yet — the reasoner creates it on the first memory_write.
    args = [f"memory_md_path:={d / 'MEMORY.md'}"]
    object_memory = d / "object_memory.json"
    if object_memory.is_file():
        args.append(f"object_memory_path:={object_memory}")
    scene_graph = d / "scene_graph.json"
    if scene_graph.is_file():
        args.append(f"spatial_memory_path:={scene_graph}")
    map_yaml = d / "map.yaml"
    if map_yaml.is_file():
        args.append(f"map_path:={map_yaml}")
    return args


# the in-tree directory of the default reward/progress-monitor rSkill
# the deploy pairs with a VLA when nothing names one. Mirrors the reasoner's
# launch default (``rskills/robometer-4b/rskill.yaml``, deploy_e2e.launch.py).
_DEFAULT_REWARD_RSKILL_DIR = "robometer-4b"
# The launch's own scene-VLM default (deploy_e2e.launch.py), when no manifest is named.
_DEFAULT_SCENE_VLM_DIR = "qwen35-4b-nf4"


def _detect_gpu_free_vram_gb() -> float:
    """Free VRAM (GB) of GPU 0 at launch — the real pre-load budget for the VLA+reward pair.

    The launch preflight runs before any OpenRAL model is loaded, so *free* VRAM
    (not total) is the honest headroom the VLA + reward pair must fit into. On a
    shared dev box a desktop compositor or a sibling worktree's process can hold
    GBs the pair will never see; budgeting against total would greenlight a pair
    that OOMs the moment both models load (the failure mode `--no-enable-reward-monitor`
    masks by dropping the reward model).
    """
    return detect_gpu_vram_gb("memory.free")


def _capability_matched_manifests(
    repo_root: Path,
    description: RobotDescription,
    *,
    commercial_deployment: bool | None = None,
) -> list[RSkillManifest]:
    """In-tree rSkill manifests that match this robot's reasoner palette.

    Loads every ``rskills/*/rskill.yaml`` and runs the same
    kind/capability/embodiment/license filter the reasoner seeds at ``on_configure``
    (``openral_reasoner.palette.build_tool_palette``), returning the matched
    manifests. ``openral deploy sim`` does not preselect a VLA — the reasoner picks
    one at runtime from exactly this set — so reward resolution + the VRAM
    preflight both reason over it (the "VLA known at launch" is the *palette*, not a
    single policy). Unloadable manifests are skipped (the reasoner skips them too).
    """
    from openral_core import RSkillManifest, allowed_rskills_from_env
    from openral_reasoner.palette import build_tool_palette

    manifests: list[RSkillManifest] = []
    for path in sorted((repo_root / "rskills").glob("*/rskill.yaml")):
        try:
            manifests.append(RSkillManifest.from_yaml(str(path)))
        except (OSError, ValueError):
            continue
    if not manifests:
        return []
    palette = build_tool_palette(
        installed_skills=manifests,
        robot_capabilities=description.capabilities,
        commercial_deployment=commercial_deployment,
        # The robot's rSkill list: the reasoner gets only these, so launch reasons over them.
        allowed_rskill_ids=allowed_rskills_from_env(),
    )
    matched = set(palette.execute_rskill_ids)
    return [m for m in manifests if m.name in matched]


def _refuse_unlicensed_perception(manifests: Iterable[str | Path]) -> None:
    """Refuse the launch when a perception rSkill's license bars this deployment.

    Each node checks the same license when it loads, but only once the graph is up: it
    would then run without its eyes or its reward while the operator reads the log.

    Args:
        manifests: The manifest of every detector, locator, segmenter, scene VLM and
            reward monitor the launch starts. A path that does not exist is left to the
            launch, which names it.

    Raises:
        ROSConfigError: A commercial deployment may not load one of the weights.
    """
    if not commercial_deployment_from_env():
        return
    from openral_rskill.loader import check_deployment_license, parse_rskill_manifest

    for path in manifests:
        if path and Path(path).is_file():
            check_deployment_license(parse_rskill_manifest(path))


def _resolve_reward_monitor_manifest(
    *,
    repo_root: Path,
    description: RobotDescription,
    explicit_manifest: str | None,
) -> str:
    """Resolve the reward-monitor manifest, defaulting from the VLA pairing.

    The pairing used to be implicit: the reward model was chosen by a flag
    (``--reward-monitor-manifest``) wholly decoupled from the VLA the reasoner
    picks. The pairing is recorded on the VLA manifest
    (``reward_rskill_name``); this honours it at launch. Because ``deploy sim``
    does not preselect a single VLA, we read the pairing across the
    capability-matched VLA palette:

    * An explicit ``--reward-monitor-manifest`` always wins (operator override).
    * Else, if the palette's VLAs agree on a single ``reward_rskill_name``, resolve
      that rSkill ``name`` to its in-tree manifest path.
    * Else (no VLA names a reward model, the named model is not in-tree, or the
      palette VLAs disagree) fall back to the deployment default
      (``robometer-4b``). A disagreement is warned — the reasoner additionally
      warns per-VLA at dispatch when a VLA's ``reward_rskill_name`` differs from
      the loaded reward model.

    Returns the resolved manifest path as a string (empty only when even the
    default is missing from the tree).
    """
    if explicit_manifest:
        return explicit_manifest

    from openral_core import RSkillManifest

    default_path = repo_root / "rskills" / _DEFAULT_REWARD_RSKILL_DIR / "rskill.yaml"
    default = str(default_path.resolve()) if default_path.is_file() else ""

    # name → manifest path for every in-tree kind:reward rSkill.
    reward_index: dict[str, Path] = {}
    for path in sorted((repo_root / "rskills").glob("*/rskill.yaml")):
        try:
            man = RSkillManifest.from_yaml(str(path))
        except (OSError, ValueError):
            continue
        if man.kind == "reward":
            reward_index[man.name] = path

    named = {
        m.reward_rskill_name
        for m in _capability_matched_manifests(repo_root, description)
        if m.kind in POLICY_KINDS and m.reward_rskill_name
    }
    if not named:
        return default
    if len(named) > 1:
        _console.print(
            "[yellow]warning:[/yellow] capability-matched VLAs name different reward "
            f"models {sorted(named)!r}; defaulting the reward monitor to "
            f"{_DEFAULT_REWARD_RSKILL_DIR!r}. The reasoner re-checks each VLA's pairing "
            "at dispatch."
        )
        return default
    (target_name,) = tuple(named)
    target_path = reward_index.get(target_name)
    if target_path is None:
        _console.print(
            f"[yellow]warning:[/yellow] VLA(s) pair with reward model {target_name!r} "
            " but no in-tree kind:reward rSkill declares that name; "
            f"defaulting the reward monitor to {_DEFAULT_REWARD_RSKILL_DIR!r}."
        )
        return default
    return str(target_path.resolve())


def _runnable_wrapped_ros_skills(matched: list[RSkillManifest]) -> list[RSkillManifest]:
    """Capability-matched wrapped-ROS rSkills that pass every reasoner check runnable pre-launch.

    Mirrors the reasoner's ``on_configure`` seed for ``kind: ros_action``/``ros_service``
    (``ReasonerNode._maybe_seed_palette_from_search_paths``): the capability / role /
    license palette (already applied to ``matched``), a ``ros_integration`` block and the
    import-deps probe. The state-contract and action-mode filters exempt wrapped-ROS
    kinds. The one check left — the server advertised on the ROS graph — needs the graph
    up (Nav2 comes up with this launch only under ``enable_nav2``; MoveIt's
    ``move_group`` and other backends are started by the operator), so the reasoner
    applies it at ``on_configure`` and logs any skill it drops; the preflight names
    each wrapper's interface so the operator knows what must be running.
    """
    from openral_sim.policy_deps import filter_importable_manifests

    return filter_importable_manifests(
        [m for m in matched if m.kind in ROS_WRAPPER_KINDS and m.ros_integration is not None]
    )


def _vram_refused_launch_args(refused: list[str]) -> list[str]:
    """``ros2 launch`` args handing the preflight's refused policies to the reasoner.

    Example:
        >>> _vram_refused_launch_args([])
        []
        >>> _vram_refused_launch_args(["OpenRAL/rskill-a", "OpenRAL/rskill-b"])
        ['vram_refused_rskill_ids:=OpenRAL/rskill-a,OpenRAL/rskill-b']
    """
    return [f"vram_refused_rskill_ids:={','.join(refused)}"] if refused else []


def _preflight_reward_vram_fit(  # noqa: PLR0912, PLR0915  # reason: linear per-policy classification (fit / oom / undeclared) + the notify branches read clearest inline
    *,
    repo_root: Path,
    description: RobotDescription,
    reward_manifest_path: str,
    gpu_budget_gb: float,
    commercial_deployment: bool | None = None,
) -> list[str]:
    """Fail fast before launch when the reward model would leave nothing runnable.

    A policy (``kind`` in ``POLICY_KINDS``: VLA or WAM) emits no success signal of its
    own, so it must run with its reward model resident alongside it. The reasoner
    enforces this per-policy at dispatch (``_refuse_unfittable_vla``) — but only *after*
    ROS is up. This is the pre-LAUNCH gate: build the same capability-matched palette
    the reasoner will, and run ``openral_core.schemas.assert_vla_reward_fits`` for each
    policy against the reward model + the GPU budget.

    The contract mirrors ``_preflight_palette_deps``: per-policy refusal is advisory
    (the reasoner refuses a non-fitting or undeclared policy at dispatch anyway). The
    HARD gate fires only when the *runnable* palette would be empty — **no** matched
    policy fits beside the reward model **and** no matched wrapped-ROS skill
    (``ros_action``/``ros_service``) survives the reasoner's eligibility checks
    (``_runnable_wrapped_ros_skills``). Wrapped-ROS skills need no VRAM and no reward model, so one
    runnable wrapper keeps the deploy able to act; with none, we notify and
    ``typer.Exit(1)`` before bringing up ROS instead of booting a graph that dispatches
    a policy blind or OOMs mid-run.

    ``gpu_budget_gb`` is *free* VRAM at launch (nothing of ours is loaded yet), not
    total — so a desktop compositor or a sibling worktree's process holding GBs is
    counted against the pair, which is the whole point (it's the difference between
    a preflight that greenlights an OOM and one that catches it).

    Returns the ids of the refused policies (too large or undeclared). The callers pass
    them to the reasoner as ``vram_refused_rskill_ids`` so it refuses them at dispatch:
    its own live free-VRAM probe is skipped while lifecycle peers are configured, and its
    static pair check budgets against the card's total, so neither enforces this
    launch-time verdict. Free VRAM at launch is measured before any OpenRAL model loads,
    so evicting peers can never bring it back above that.

    Skipped (returns ``[]``) when ``gpu_budget_gb <= 0.0`` (budget unreadable — defer to
    the reasoner's runtime check), when no reward model is active, or when the robot has
    no capability-matched policy to check.
    """
    if gpu_budget_gb <= 0.0 or not reward_manifest_path:
        return []
    from openral_core import RSkillManifest
    from openral_core.exceptions import ROSGPUMemoryError
    from openral_core.schemas import assert_vla_reward_fits
    from openral_rskill.quantization_gate import pro_quantization_installed
    from openral_sim._quantization import resolved_runtime_dtype

    # Under Pro, a manifest's quantization.pro_default is what loads.
    pro_installed = pro_quantization_installed()

    try:
        reward = RSkillManifest.from_yaml(reward_manifest_path)
    except (OSError, ValueError) as exc:
        _console.print(
            f"[red]config error:[/red] reward monitor manifest {reward_manifest_path!r} "
            f"failed to load (VLA+reward VRAM preflight): {exc}"
        )
        raise typer.Exit(code=1) from exc

    matched = _capability_matched_manifests(
        repo_root, description, commercial_deployment=commercial_deployment
    )
    vlas = [m for m in matched if m.kind in POLICY_KINDS]
    if not vlas:
        return []

    fits: list[str] = []
    oom: list[str] = []
    refused: list[str] = []
    undeclared: list[str] = []
    for vla in vlas:
        try:
            # Budget the dtype the runner will load ($OPENRAL_QUANTIZATION_DTYPE /
            # policy_extras override the manifest), not just the manifest's.
            combined = assert_vla_reward_fits(
                vla,
                reward,
                gpu_budget_gb,
                pro_installed=pro_installed,
                vla_dtype=resolved_runtime_dtype(vla),
            )
        except ROSGPUMemoryError as exc:
            oom.append(f"{vla.name}: {exc}")
            refused.append(vla.name)
        except ROSConfigError:
            # min_vram_gb undeclared for the resolved dtype (or the dtype is not
            # one the schema knows) — the pair cannot be
            # verified, so the reasoner will refuse this policy at dispatch too.
            undeclared.append(vla.name)
            refused.append(vla.name)
        else:
            fits.append(f"{vla.name} ({combined:.2f} GB)")

    wrappers = [] if fits else _runnable_wrapped_ros_skills(matched)

    if not fits and not wrappers:
        _console.print()
        _console.print(
            "[red]preflight failed:[/red] no capability-matched policy can co-reside with "
            f"the reward model {reward.name!r} on this GPU "
            f"({gpu_budget_gb:.2f} GB free at launch), and no runnable wrapped-ROS skill "
            "remains — every policy would be refused at dispatch, so the deploy could "
            "actuate nothing."
        )
        for line in oom:
            _console.print(f"  • too large: {line}")
        if undeclared:
            _console.print(
                "  • undeclared min_vram_gb (cannot verify the required co-residency): "
                f"{undeclared!r}"
            )
        _console.print(
            "  Remedies: use a smaller-footprint policy/reward pair or a larger GPU; "
            "declare min_vram_gb on the policy manifest(s); or run with "
            "--no-enable-reward-monitor (accepting the policy runs without a live reward "
            "signal)."
        )
        raise typer.Exit(code=1)

    if oom:
        _console.print(
            f"[yellow]preflight:[/yellow] {len(oom)} policy(ies) cannot fit beside the "
            f"reward model {reward.name!r} in {gpu_budget_gb:.2f} GB free and will be "
            "refused at dispatch:"
        )
        for line in oom:
            _console.print(f"  • {line}")
    if undeclared:
        _console.print(
            f"[yellow]preflight:[/yellow] {len(undeclared)} policy(ies) do not declare "
            "min_vram_gb for their active dtype, so the reward pairing cannot be "
            f"verified and the reasoner will refuse them while a reward model is active "
            f": {undeclared!r}"
        )
    if fits:
        _console.print(
            f"[green]preflight:[/green] {len(fits)} policy(ies) fit beside reward "
            f"{reward.name!r} in {gpu_budget_gb:.2f} GB free: {fits!r}"
        )
    else:
        _console.print(
            f"[yellow]preflight:[/yellow] no policy fits beside reward {reward.name!r} in "
            f"{gpu_budget_gb:.2f} GB free; launching with {len(wrappers)} wrapped-ROS "
            "skill(s) only. Each needs its server on the ROS graph, or the reasoner drops "
            "it at configure:"
        )
        for m in wrappers:
            assert m.ros_integration is not None  # filtered in _runnable_wrapped_ros_skills
            _console.print(f"  • {m.name} → {m.kind} {m.ros_integration.interface_name}")
    return refused


def _scene_hal_defaults(
    description: RobotDescription,
    scene: Mapping[str, object],
    hal: Mapping[str, object],
    *,
    hal_mode: str,
    written_for: str | None,
) -> dict[str, object]:
    """The scene's ``hal.defaults`` to use, once every driver setting is checked.

    ``written_for`` is the scene's own robot when ``--robot`` picked another one, else ``None``.
    A simulation then drops, with a warning, the defaults that the new robot does not take. A
    real run is refused. The manifest's own settings and ``--hal`` (``hal``) are always strict.
    """
    from openral_hal.resolver import refuse_unknown_hal_defaults

    mode: Literal["sim", "real"] = "real" if hal_mode == "real" else "sim"
    try:
        refuse_unknown_hal_defaults(description, {**scene, **hal}, mode=mode)
        return dict(scene)
    except ROSConfigError as exc:
        if written_for is None:
            raise
        refuse_unknown_hal_defaults(description, hal, mode=mode)  # its own file or --hal
        kept: dict[str, object] = {}
        foreign = []
        # `parts` first: on a composed robot they decide which other settings are taken.
        for key in sorted(scene.keys() - hal.keys(), key=lambda k: (k != "parts", k)):
            try:
                given = {**kept, key: scene[key], **hal}
                refuse_unknown_hal_defaults(description, given, mode=mode)
                kept[key] = scene[key]
            except ROSConfigError:
                foreign.append(key)
        if not foreign:
            raise
        named = ", ".join(f"`{key}`" for key in foreign)
        if mode == "real":
            raise ROSConfigError(
                f"{exc} {named} comes from the scene's hal.defaults, written for robot "
                f"{written_for!r}, not {description.name!r}: use a scene written for this robot."
            ) from exc
    usable = {key: value for key, value in scene.items() if key not in foreign}
    refuse_unknown_hal_defaults(description, {**usable, **hal}, mode=mode)
    _console.print(
        f"[yellow]warning:[/yellow] ignoring hal.defaults {named} of the scene, written for "
        f"{written_for!r}: the driver of {description.name!r} does not take it."
    )
    return usable


def resolve_launch_invocation(  # noqa: PLR0912, PLR0915  # reason: a flat resolve sequence (robot_id → manifest → per-feature slam/nav2/octomap + sim/real hal_mode gating); splitting hurts readability
    *,
    config: Path | None = None,
    robot_override: str | None,
    dashboard_port: int,
    reset_to_pose_service: str | None,
    approach_skill_id: str | None = None,
    dataset_out: str | None = None,
    dataset_repo_id: str | None = None,
    dataset_license: str | None = None,
    deploy_config: Path | None = None,
    hal_param_overrides: dict[str, object] | None = None,
    hal_mode: str = "sim",
    enable_reasoner: bool | None = None,
    enable_slam: bool | None = None,
    enable_nav2: bool | None = None,
    enable_octomap: bool | None = None,
    enable_octomap_kernel_check: bool | None = None,
    enable_object_detector: bool | None = None,
    object_detector_onnx: Path | None = None,
    object_detector_manifest: str | None = None,
    object_detector_query: str | None = None,
    enable_reward_monitor: bool | None = None,
    reward_monitor_manifest: str | None = None,
    reward_monitor_task: str | None = None,
    enable_critic: bool | None = None,
    enable_scene_vlm: bool | None = None,
    scene_vlm_manifest: str | None = None,
    object_detector_locators: list[str] | None = None,
    spatial_memory_ingest: bool | None = None,
    memory_dir: str | None = None,
    enable_dashboard: bool = True,
    enable_foxglove: bool | None = None,
    foxglove_port: int = 8765,
    initial_task_prompt: str | None = None,
    runtime_overrides: dict[str, object] | None = None,
    rskill_auto_install: bool = False,
) -> LaunchInvocation:
    """Resolve every input into the ``ros2 launch`` argv to execute.

    Shared by ``openral deploy sim`` (``hal_mode="sim"``) and ``openral deploy
    run`` (``hal_mode="real"``) from the same ``DeployScene`` config. In real
    mode the sim-twin / scene-attach injections are skipped so the HAL node
    builds the real hardware HAL via ``build_hal(mode="real")``.

    Returned ``argv_template`` carries a ``HAL_PARAMS_FILE_PLACEHOLDER``
    sentinel the caller substitutes after writing the ephemeral HAL params
    YAML. No envelope file is ever written — the launch reads ``robot_yaml``
    and feeds the kernel via ROS params.

    ``rskill_auto_install`` installs the robot's openral.com rSkill list right after
    the account settings apply (``openral_cli.rskill_install.auto_install_rskills``);
    ``deploy run`` / ``deploy sim`` pass it unless ``--no-rskill-install`` or
    ``--dry-run``. A scene with several robots is refused at load: it starts with
    ``openral deploy fleet`` (OpenRAL Pro).
    """
    from openral_core import (  # reason: defer schema import
        ROBOT_UNIT_ENV,
        DeployRuntime,
        DeployScene,
        RobotDescription,
        apply_sensor_overlays,
        check_scene_sensor_overrides,
        deploy_cloud_topic,
        merge_deploy_sensors,
        publishing_sensors,
        resolve_sensor_overlays,
        resolve_unit_identity,
        sim_scene_description,
    )

    if hal_mode not in ("sim", "real"):
        raise ROSConfigError(f"hal_mode must be 'sim' or 'real', got {hal_mode!r}.")
    # The 3D bridge follows the dashboard unless asked (ADR-0129: the UI proxies it at /ws).
    if enable_foxglove is None:
        enable_foxglove = enable_dashboard
    # The skip exists for parallel sim harnesses. On real hardware an abnormal
    # exit would leave a live HAL behind with no kernel, watchdog or E-stop
    # wiring. Safety-WG HZ-0390-5 option (b): refuse, no override.
    if hal_mode == "real" and os.environ.get("OPENRAL_SKIP_ORPHAN_REAP") == "1":
        raise ROSConfigError(
            "OPENRAL_SKIP_ORPHAN_REAP=1 is refused on a real deploy: an abnormal exit "
            "would leave the real HAL running unsupervised. Unset it; it is for "
            "parallel `openral deploy sim` harnesses only."
        )

    commercial_deployment_from_env()  # a value that is neither yes nor no stops here
    deploy_scene = None
    if config is not None:
        with readable_load_errors(config, what=f"--config {config}"):
            deploy_scene = DeployScene.from_yaml(str(config))
    if runtime_overrides:
        deploy_scene = _with_runtime_overrides(deploy_scene, runtime_overrides)
    # Before any confine_* fills a hashed domain: only an exported one is distinct from the peers'.
    from openral_core.scene_paths import (
        SCENE_PEERS_ENV,
        parse_scene_peers,
        refuse_peers_under_sros2,
        require_peer_domains,
    )

    try:
        peers = parse_scene_peers(os.environ.get(SCENE_PEERS_ENV))
    except ValueError as exc:
        raise ROSConfigError(str(exc)) from exc
    refuse_peers_under_sros2(peers, os.environ)
    require_peer_domains(peers, os.environ.get("ROS_DOMAIN_ID"))
    if hal_mode == "real" and peers:
        from openral_core.clock_sync import (  # reason: real-with-peers only
            chrony_tracking,
            require_synced_clock,
        )

        require_synced_clock(chrony_tracking())
    scene_robot_id = deploy_scene.robot_id if deploy_scene is not None else None
    robot_id = (
        _load_scene_robot_id(config, robot_override, sim=hal_mode == "sim")
        if config is not None
        else robot_override
    )
    if not robot_id:
        raise ROSConfigError(
            "robot_id is undefined: pass ``--robot <id>`` or (for ``deploy sim``) "
            "set ``robot_id:`` in the DeployScene YAML / use a fixed-robot scene."
        )

    # The deploy startup prompt comes ONLY from the operator (--initial-task /
    # a live /openral/prompt). Deploy never reads sim-predefined scene tasks —
    # that is `sim run`'s job (deploy ≠ benchmark).
    _resolved_initial_prompt: str = initial_task_prompt or ""

    # Visual-SLAM impl + stereo rig are scene-committed only (no CLI flag):
    # which cuVSLAM binary the host has and which cameras form the rig are
    # workcell properties. Seeded None so the scene runtime can pin them below.
    slam_visual_impl: str | None = None
    slam_stereo_cameras: tuple[str, str] | None = None
    slam_mono_camera: str | None = None
    slam_depth_sidecar_autostart: bool = True
    estimated_depth_camera: str | None = None
    # Scene-only for the same reason: which topic carries the depth cloud is a
    # property of the workcell's driver, not of this invocation.
    octomap_cloud_topic: str | None = None

    # DeployScene.runtime — the committed deploy posture. Field-by-field
    # precedence: explicit CLI flag > scene runtime > auto/built-in default
    # (the per-feature autos below). None on both = auto, as before.
    # Scene-only, no CLI flag: which policy a cell keeps warm is a property
    # of the workcell, not of one invocation.
    preload_rskill_id = ""
    preload_rskill_revision = ""
    preload_prompt = ""
    reward_score_window_s: float | None = None
    enable_completion_check = False
    completion_check_judge = "scene_vlm"
    rt = deploy_scene.runtime if deploy_scene is not None else None
    if rt is not None:
        scene_dir = config.parent if config is not None else None

        def _scene_path(value: str | None) -> str | None:
            # A relative path that exists next to the scene YAML resolves
            # against it (CWD-independent committed workcells); anything else
            # (alias, repo-relative default, hf:// URI) passes through verbatim.
            if value and scene_dir is not None and not Path(value).is_absolute():
                cand = (scene_dir / value).resolve()
                if cand.exists():
                    return str(cand)
            return value

        if enable_reasoner is None:
            enable_reasoner = rt.enable_reasoner
        enable_slam = enable_slam if enable_slam is not None else rt.enable_slam
        enable_nav2 = enable_nav2 if enable_nav2 is not None else rt.enable_nav2
        enable_octomap = enable_octomap if enable_octomap is not None else rt.enable_octomap
        if enable_octomap_kernel_check is None:
            enable_octomap_kernel_check = rt.enable_octomap_kernel_check
        if enable_object_detector is None:
            enable_object_detector = rt.enable_object_detector
        if object_detector_onnx is None and rt.object_detector_onnx:
            object_detector_onnx = Path(_scene_path(rt.object_detector_onnx) or "")
        object_detector_manifest = object_detector_manifest or _scene_path(
            rt.object_detector_manifest
        )
        object_detector_query = object_detector_query or rt.object_detector_query
        if object_detector_locators is None:
            object_detector_locators = rt.object_detector_locators
        if enable_reward_monitor is None:
            enable_reward_monitor = rt.enable_reward_monitor
        reward_monitor_manifest = reward_monitor_manifest or _scene_path(rt.reward_monitor_manifest)
        reward_monitor_task = reward_monitor_task or rt.reward_monitor_task
        reward_score_window_s = rt.reward_monitor_score_window_s
        enable_completion_check = bool(rt.enable_completion_check)
        completion_check_judge = rt.completion_check_judge or "scene_vlm"
        if enable_critic is None:
            enable_critic = rt.enable_critic
        if enable_scene_vlm is None:
            enable_scene_vlm = rt.enable_scene_vlm
        scene_vlm_manifest = scene_vlm_manifest or _scene_path(rt.scene_vlm_manifest)
        if spatial_memory_ingest is None:
            spatial_memory_ingest = rt.spatial_memory_ingest
        approach_skill_id = approach_skill_id or rt.approach_skill_id
        preload_rskill_id = rt.preload_rskill_id or ""
        preload_rskill_revision = rt.preload_rskill_revision or ""
        preload_prompt = rt.preload_prompt or ""
        if slam_visual_impl is None:
            slam_visual_impl = rt.slam_visual_impl
        if slam_stereo_cameras is None:
            slam_stereo_cameras = rt.slam_stereo_cameras
        if slam_mono_camera is None:
            slam_mono_camera = rt.slam_mono_camera
        slam_depth_sidecar_autostart = rt.slam_depth_sidecar_autostart
        estimated_depth_camera = rt.estimated_depth_camera
        if octomap_cloud_topic is None:
            octomap_cloud_topic = rt.octomap_cloud_topic
    # Built-in defaults for the tri-state flags nothing pinned.
    if enable_reasoner is None:
        enable_reasoner = True
    if enable_octomap_kernel_check is None:
        enable_octomap_kernel_check = True
    if enable_reward_monitor is None:
        enable_reward_monitor = False
    if enable_critic is None:
        enable_critic = False
    if enable_scene_vlm is None:
        enable_scene_vlm = False
    if not enable_reasoner and _resolved_initial_prompt:
        raise ROSConfigError(
            "an initial task requires runtime.enable_reasoner=true; "
            "submit a specific rSkill through /openral/execute_rskill when "
            "running a direct-rSkill deployment"
        )
    # Established default: the Isaac ROS composable node. Do NOT auto-pick
    # pycuvslam just because its wheel is importable (§1.4 — explicit).
    if slam_visual_impl is None:
        slam_visual_impl = "isaac_ros"

    # a --robot override that differs from the scene's declared robot
    # composes a different arm than the scene was authored for. The scene's cameras
    # + asset mounts (e.g. tabletop_push's wrist_camera_mount_body="gripper") are
    # tuned for the declared robot, so on the override they may be mis-mounted or
    # unmatched — some /openral/cameras/* topics will be empty. Warn loudly.
    written_for = scene_robot_id if robot_override and robot_override != scene_robot_id else None
    if written_for:
        _console.print(
            f"[yellow]warning:[/yellow] --robot {robot_override!r} overrides the scene's "
            f"declared robot_id {scene_robot_id!r}; the scene's cameras + asset mounts are "
            f"authored for {scene_robot_id!r} and may not match {robot_override!r} (expect "
            "empty camera topics for non-matching sensors). Override only with a "
            "kinematically-compatible arm on a free-axis scene."
        )

    from openral_sim.policies.robots import resolve_robot_manifest

    repo_root = repo_root_from(Path(__file__))
    # Same lookup as `sim run`: $OPENRAL_ROBOTS_DIR/<id>/robot.yaml first, then
    # <repo_root>/robots/<id>/robot.yaml. The directory name is the robot id —
    # e.g. ``--robot franka_panda`` (not ``--robot franka``).
    robot_yaml = resolve_robot_manifest(robot_id, repo_root=repo_root)

    # Validate the manifest carries the e2e fields (joint position /
    # velocity / effort limits).
    with readable_load_errors(robot_yaml):
        description = RobotDescription.from_yaml(str(robot_yaml))
    description.validate_for_e2e_pipeline()
    # The scene the launch will actually read (`deploy_config`, else `config`): parsed once,
    # used for the sensor-name check here and for the camera decisions below.
    launched_scene = (
        DeployScene.from_yaml(str(deploy_config)) if deploy_config is not None else deploy_scene
    )
    scene_yaml_path = deploy_config or config
    declared_object_catalog_json = ""
    if launched_scene is not None and launched_scene.object_catalog is not None:
        if rt is None or rt.object_tracking == "off":
            raise ROSConfigError(
                "DeployScene.object_catalog requires DeployRuntime.object_tracking to be "
                "enabled so its declarations reach the tracker"
            )
        if scene_yaml_path is None:
            raise ROSConfigError("object_catalog needs a DeployScene YAML path")
        from openral_core import load_usd_object_catalog

        catalog = load_usd_object_catalog(launched_scene, scene_path=scene_yaml_path)
        if catalog is None:  # pragma: no cover - guarded by object_catalog above
            raise ROSConfigError("object_catalog was declared but no catalog was loaded")
        declared_object_catalog_json = catalog.model_dump_json()
    # A robot sensor lives in its manifest only; refuse a scene that names one here,
    # before launch, so `deploy validate` sees it too (the launch's merge re-checks).
    if launched_scene is not None:
        check_scene_sensor_overrides(description.sensors, launched_scene.sensors)
    # This host's unit overlay (per-host bindings, per-unit calibration). Resolved here AND
    # by the launch + runtime node from the same inputs (scene `robot_unit`, inherited
    # $OPENRAL_ROBOT_UNIT), so every pre-launch decision below sees the sensors they publish.
    scene_unit = launched_scene.robot_unit if launched_scene is not None else None
    # `None` only for a robot without `units/` on a real deploy (it refuses otherwise). The
    # extrinsic preflight reads that unit's calibration.
    robot_unit = os.environ.get(ROBOT_UNIT_ENV) or scene_unit
    unit_yaml = robot_yaml.parent / "units" / f"{robot_unit}.yaml"
    with readable_load_errors(unit_yaml):
        overlays = resolve_sensor_overlays(robot_yaml, scene_unit, required=hal_mode == "real")
        try:
            sensors = apply_sensor_overlays(description.sensors, overlays)
        except ROSConfigError as exc:  # it knows only the overlays, not their file
            raise ROSConfigError(f"{unit_yaml}: {exc}") from exc
    # The launch refuses a hardware deploy whose records could not name the machine
    # (issue #467); refuse here first, before any pre-launch work.
    # A robot linked to openral.com picks up its account settings (e.g. the reasoner's API
    # key) before anything reads the environment; variables already set win.
    from openral_cli.robot import apply_account_settings

    apply_account_settings(echo=_console.print)
    if rskill_auto_install:
        # The robot's openral.com rSkill list, installed before the reasoner's palette is
        # built; a skipped or failed one never stops the deploy.
        from openral_cli.rskill_install import auto_install_rskills

        auto_install_rskills(echo=_console.print)
    unit_serial = resolve_unit_identity(robot_yaml, scene_unit, required=hal_mode == "real").serial
    if overlays:
        _console.print(
            f"robot unit [bold]{robot_unit}[/bold]: overlays "
            f"{', '.join(o.name for o in overlays)} ({robot_yaml.parent / 'units'})"
        )
        description = description.model_copy(update={"sensors": sensors})
    # No per-robot table: the HAL node + sim path derive from the manifest
    # and the scene (see `_derive_hal_spec`).
    hal = _derive_hal_spec(robot_id, deploy_scene)
    if hal_mode == "sim" and launched_scene is not None:
        # The robot as the scene runs it (`sim_scene_description`): the launch and the
        # scene-attached HAL apply the same backend_options, so every decision below
        # (the octomap cloud, the kernel's rates) sees what the graph will run.
        scene_description = sim_scene_description(description, launched_scene.scene.backend_options)
        if scene_description is not description:
            if hal.bare_twin_sim:
                raise ROSConfigError(
                    "backend_options.control_freq_hz / sim_sensors are honoured only by a "
                    "scene-attached sim (SimAttachedHAL); this scene builds the bare MuJoCo "
                    "twin, which derives its time base and cameras from the robot manifest."
                )
            manifest_names = {s.name for s in description.sensors}
            _console.print(
                f"[yellow]sim scene overrides robot {description.name!r}:[/yellow] "
                f"control rate {description.control_rate_hz} -> "
                f"{scene_description.control_rate_hz} Hz; simulated sensors "
                f"{[s.name for s in scene_description.sensors if s.name not in manifest_names]}"
            )
            description = scene_description
    if (
        hal_mode == "sim"
        and hal.bare_twin_sim
        and description.hal.sim is None
        and description.sim is None
    ):
        raise ROSCapabilityMismatch(
            f"robot {robot_id!r} cannot be simulated here: hal.sim is null, the manifest "
            "has no `sim:` block to derive a MuJoCo twin from, and the deploy scene "
            + (
                f"{deploy_scene.scene.id!r} is not a registered openral_sim scene to attach to."
                if deploy_scene is not None
                else "is missing (pass --config <scene.yaml>)."
            )
        )

    # fail fast before shelling the launch if real mode is asked of
    # a simulation-only robot (better UX than a graph that dies at HAL
    # configure with the same ROSCapabilityMismatch).
    if hal_mode == "real" and description.hal.real is None:
        raise ROSCapabilityMismatch(
            f"robot {robot_id!r} has no real-hardware HAL (hal.real is null); it is "
            "simulation-only. Use `openral deploy sim` instead of `openral deploy run`."
        )
    from openral_hal.resolver import refuse_unsupported_real_hal

    scene_hal = _scene_hal_defaults(
        description,
        deploy_scene.hal.defaults if deploy_scene is not None and deploy_scene.hal else {},
        hal_param_overrides or {},
        hal_mode=hal_mode,
        written_for=written_for,
    )
    # In the order `hal_params` is merged below; `None` leaves the manifest's.
    given = {**scene_hal, **(hal_param_overrides or {})}
    # The driver this mode runs must load here, not first when the HAL node is configured.
    if hal_mode == "real":
        refuse_unsupported_real_hal(
            description,
            description.hal.parameters.defaults
            | {key: value for key, value in given.items() if value is not None},
        )
    elif hal.bare_twin_sim and description.hal.sim is not None:
        import_code_ref(description.hal.sim, setting="hal.sim")

    # SLAM is ON BY DEFAULT for any robot that can localise/map: a lidar
    # (slam_toolbox) or camera-based visual SLAM (cuVSLAM+nvblox, for
    # lidar-less robots). A SLAM-capable robot always brings up the `map`
    # frame the object lift / spatial-memory ingest depend on, unless the
    # operator opts out with `--no-enable-slam`. Fixed-base arms with
    # neither stay off — no base to localise, nothing to map.
    # `enable_slam is None` means "auto": honour the manifest; an explicit
    # flag wins.
    # ADR-0127 Decision 1: on `deploy run` a mobile base's own platform owns navigation,
    # localization, odometry, TF and the final /cmd_vel. OpenRAL launches neither SLAM nor
    # Nav2, and sends the platform's server a navigate_to_pose goal only when its twist goes
    # through the safety kernel (base_motion_refusal, said here). There is no setting:
    # the deploy command decides, and a scene asking for OpenRAL's SLAM or Nav2 here is
    # refused rather than overridden.
    from openral_hal.mobile_base_bridge import (
        base_motion_refusal,
        platform_nav_routes,
        platform_owns_navigation,
    )

    if platform_owns_navigation(description, hal_mode=hal_mode):
        asked = [
            name
            for name, value in (("enable_slam", enable_slam), ("enable_nav2", enable_nav2))
            if value
        ]
        if asked:
            raise ROSConfigError(
                f"robot {description.name!r} on a real deploy: its platform owns navigation "
                f"(ADR-0127), so OpenRAL starts no SLAM or Nav2; drop {', '.join(asked)} "
                "(the scene's runtime or the --enable-slam / --enable-nav2 flag)."
            )
        enable_slam = enable_nav2 = False
        _console.print(
            f"navigation=platform_owned: robot {description.name!r} is navigated by its own "
            "platform (navigate_to_pose, /odom, odom TF and /cmd_vel are the platform's); "
            "OpenRAL launches no SLAM or Nav2."
        )
        if refusal := base_motion_refusal(description, hal_mode=hal_mode, enable_nav2=False):
            _console.print(f"[yellow]navigation goals are refused: {refusal}[/yellow]")
    slam_defaulted = enable_slam is None
    if enable_slam is None:
        enable_slam = bool(
            description.capabilities.has_lidar or description.capabilities.has_vision_slam
        )
    # backend selection (pure helper, unit-tested directly).
    slam_backend = _resolve_slam_backend(
        has_lidar=bool(description.capabilities.has_lidar),
        has_vision_slam=bool(description.capabilities.has_vision_slam),
        enable_slam=enable_slam,
    )
    # Visual SLAM tracks named cameras only: since ADR-0108 no impl guesses a
    # ``left``/``right`` pair. Decide here, before launch, rather than let the SLAM node
    # die at configure after the rest of the graph came up. Same policy as the detector:
    # the implicit (manifest-derived) default is downgraded with a warning; an explicit
    # --enable-slam / runtime.enable_slam: true fails loud.
    mono_usable = bool(slam_mono_camera) and slam_visual_impl == "pycuvslam"
    if slam_backend == "visual" and not slam_stereo_cameras and not mono_usable:
        missing = (
            "set runtime.slam_stereo_cameras (a left/right pair) or, with "
            "slam_visual_impl: pycuvslam, runtime.slam_mono_camera"
            + (
                f" — slam_mono_camera is only read by pycuvslam, not {slam_visual_impl!r}"
                if slam_mono_camera
                else ""
            )
        )
        if not slam_defaulted:
            raise ROSConfigError(
                f"visual SLAM is enabled for robot {description.name!r} but the scene names "
                f"no cameras: {missing}."
            )
        _console.print(
            f"[yellow]robot {description.name!r} supports visual SLAM but the scene names no "
            f"cameras ({missing}); disabling SLAM.[/yellow]"
        )
        enable_slam = False
        slam_backend = _resolve_slam_backend(
            has_lidar=bool(description.capabilities.has_lidar),
            has_vision_slam=bool(description.capabilities.has_vision_slam),
            enable_slam=False,
        )
    # Nav2 auto-enables alongside slam_toolbox: every
    # lidar-equipped mobile robot needs a planner to consume the map.
    # Operators that want the map alone (recording / inspection) pass
    # ``--no-enable-nav2``.
    nav2_defaulted = enable_nav2 is None
    if enable_nav2 is None:
        enable_nav2 = enable_slam
    # Stereo visual SLAM gives Nav2 a pose, not a map: nvblox builds the occupancy grid
    # from the robot's depth sensor (``_depth_camera`` in the launch). The mono path
    # brings its own DA3 depth. Without a depth sensor there is nothing to map, so decide
    # before launch — same implicit-downgrade / explicit-refusal policy as above.
    # The depth image nvblox reads (``camera_topic(<depth>, DEPTH_IMAGE)``) is published only
    # by the sim sensor bridge; on a real deploy nothing publishes it (ADR-0108 Decision 2,
    # remapping a driver's depth, is not implemented), so the real path has no source.
    nvblox_depth_source = hal_mode == "sim" and any(s.is_depth_camera for s in description.sensors)
    if enable_nav2 and slam_backend == "visual" and not mono_usable and not nvblox_depth_source:
        reason = "Nav2 over stereo visual SLAM needs nvblox depth, and " + (
            "no depth image reaches the canonical topics on a real deploy yet"
            if hal_mode != "sim"
            else f"robot {description.name!r} declares no depth sensor with intrinsics"
        )
        if not nav2_defaulted:
            raise ROSConfigError(f"{reason}.")
        _console.print(f"[yellow]{reason}; disabling Nav2.[/yellow]")
        enable_nav2 = False
    # The octomap world-collision leg auto-enables when the deploy has a cloud to map:
    # a pinned driver topic, the sim bridge's back-projected depth camera, or, on real
    # hardware, any depth / point-cloud sensor (whose driver topic must then be pinned).
    # ``--enable-octomap`` / ``--no-enable-octomap`` overrides.
    # The scene the launch reads (``deploy_config`` when given), as the launch resolves it.
    estimated_scene_sensors = launched_scene.sensors if launched_scene is not None else []
    estimated_sensors = merge_deploy_sensors(description.sensors, estimated_scene_sensors)
    estimated_scene_names = {s.name for s in estimated_scene_sensors}
    calibrated_intrinsics = {o.name for o in overlays or () if o.intrinsics is not None}
    from openral_core.depth_extrinsic import DEFAULT_ESTIMATED_DEPTH_RSKILL

    estimated_rskill_ref = (rt.estimated_depth_rskill if rt is not None else None) or (
        DEFAULT_ESTIMATED_DEPTH_RSKILL
    )
    # The estimated-depth skill's absolute manifest, checked here (license gate included)
    # rather than inside the running graph, where a refusal leaves the robot halted.
    estimated_depth_manifest: Path | None = None
    if (
        enable_octomap
        and not estimated_depth_camera
        and not deploy_cloud_topic(
            description.sensors, pinned=octomap_cloud_topic, hal_mode=hal_mode
        )
    ):
        # Octomap asked for explicitly, and nothing gives it a cloud: estimate one from the
        # one RGB camera that qualifies (refused when none or several do).
        from openral_core.depth_extrinsic import auto_estimated_depth_camera

        estimated_depth_camera = auto_estimated_depth_camera(
            estimated_sensors,
            hal_mode=hal_mode,
            scene_sensor_names=estimated_scene_names,
            calibrated_intrinsics=calibrated_intrinsics,
        )
        _console.print(
            f"[bold yellow]WARN: runtime.enable_octomap is true and nothing publishes a cloud: "
            f"the world map (the safety kernel's world voxels) is fed an ESTIMATED depth "
            f"cloud from camera {estimated_depth_camera!r} ({estimated_rskill_ref}), auto-picked "
            "as the one RGB camera that qualifies. Set runtime.estimated_depth_camera to make it "
            "explicit, or pin runtime.octomap_cloud_topic to a measured cloud.[/bold yellow]"
        )
    if estimated_depth_camera:
        from openral_core.depth_extrinsic import resolve_estimated_depth_camera

        problems = resolve_estimated_depth_camera(
            estimated_sensors,
            estimated_depth_camera,
            hal_mode=hal_mode,
            scene_sensor_names=estimated_scene_names,
            calibrated_intrinsics=calibrated_intrinsics,
        ).problems
        if problems:
            raise ROSConfigError(
                "runtime.estimated_depth_camera cannot feed the world map:\n  "
                + "\n  ".join(problems)
            )
        from openral_rskill.depth_estimator import depth_rskill_manifest, depth_skill

        estimated_depth_manifest = depth_rskill_manifest(
            estimated_rskill_ref, repo_root / "rskills"
        )
        depth_skill(estimated_depth_manifest, metric=True)  # what the provider checks
        _console.print(
            f"[yellow]World-collision depth for {estimated_depth_camera!r} is ESTIMATED "
            "(monocular depth_estimator rSkill), not measured: it can misplace or miss "
            "surfaces.[/yellow]"
        )
    cloud_topic = deploy_cloud_topic(
        description.sensors,
        pinned=octomap_cloud_topic,
        hal_mode=hal_mode,
        estimated_camera=estimated_depth_camera,
    )
    if enable_octomap is None:
        enable_octomap = bool(cloud_topic) or (
            hal_mode == "real"
            and any(
                s.is_cloud_source
                for s in merge_deploy_sensors(
                    description.sensors,
                    deploy_scene.sensors if deploy_scene is not None else [],
                )
            )
        )
    # Refuse before launch rather than run octomap_server against a topic nothing
    # publishes: the map stays empty and, with the kernel's world check on, every
    # chunk drops as DROP_VOXEL_UNAVAILABLE behind healthy nodes.
    if enable_octomap and not cloud_topic:
        raise ROSConfigError(
            "octomap is enabled but nothing publishes a cloud for it: "
            + (
                "on a real deploy no in-tree node publishes one, so pin "
                "runtime.octomap_cloud_topic to the depth driver's PointCloud2 topic "
                "(zed_wrapper: /<name>/point_cloud/cloud_registered, RealSense: "
                "/camera/depth/color/points) or set runtime.enable_octomap: false"
                if hal_mode == "real"
                else f"robot {description.name!r} declares no depth sensor with intrinsics "
                "and no runtime.octomap_cloud_topic is pinned"
            )
            + "."
        )
    # The vision attachment leg back-projects the payload through the same camera mount
    # the world map uses, so a real deploy with it on passes the same mount gate.
    vision_leg = rt.vision_attachment if rt is not None else None
    vision_enabled = vision_leg is not None and vision_leg.enabled
    if hal_mode == "real" and ((enable_octomap and enable_octomap_kernel_check) or vision_enabled):
        _preflight_depth_extrinsics(
            description,
            overlays,
            robot_unit,
            # The scene the launch reads, as the estimated camera was resolved against.
            launched_scene.sensors if launched_scene is not None else (),
            estimated_camera=estimated_depth_camera,
        )
    rig = rt if rt is not None else DeployRuntime()
    voxel_deadline_s, max_octree_age_s = rig.voxel_freshness_s
    clock_origin = _resolve_clock_origin(
        hal_mode=hal_mode,
        config=config,
        pinned=rt.clock_origin if rt is not None else None,
        cloud_topic=cloud_topic,
    )
    # A real robot's HAL consumes its end effectors' own encoding.
    gripper_convention, gripper_sign_only = (
        _scene_gripper_registration(config) if hal_mode == "sim" else ("", False)
    )

    # The object-detection leg is ON by default (deploy sim is a
    # perception-driven stack; ``--no-object-detector`` turns it off). The default
    # backend is the open-vocabulary ``omdet-turbo-indoor`` continuous detector,
    # which grounds arbitrary indoor/kitchen objects instead of the fixed COCO-80
    # of RT-DETR; when its runtime deps (transformers/timm — the ``omdet`` group)
    # are not importable we gracefully fall back to the in-tree RT-DETR COCO ONNX
    # so the graph still comes up. Explicit ``--object-detector-manifest`` /
    # ``--object-detector-onnx`` override the default selection.
    default_rtdetr_onnx = repo_root / "rskills" / "rtdetr-coco-r18" / "model.onnx"
    default_omdet_manifest = repo_root / "rskills" / "omdet-turbo-indoor" / "rskill.yaml"
    if object_detector_manifest:
        # A manifest path (``…/rskill.yaml``) or a short alias resolved to
        # ``rskills/<alias>/rskill.yaml``, as for the locators below.
        manifest_token = Path(object_detector_manifest)
        if _is_rskill_alias(object_detector_manifest):
            manifest_token = repo_root / "rskills" / object_detector_manifest / "rskill.yaml"
        resolved_object_detector_manifest = str(manifest_token.resolve())
        # An ONNX skill ships its model.onnx beside its manifest: use it, so a
        # manifest-only detector runs its own weights, not RT-DETR R18's.
        manifest_onnx = Path(resolved_object_detector_manifest).parent / "model.onnx"
        if object_detector_onnx is not None:
            resolved_object_detector_onnx = object_detector_onnx.resolve()
        elif manifest_onnx.is_file():
            resolved_object_detector_onnx = manifest_onnx
        else:
            resolved_object_detector_onnx = default_rtdetr_onnx
    elif object_detector_onnx is not None:
        # Explicit ONNX → the legacy fixed-label RT-DETR path (no manifest).
        resolved_object_detector_manifest = ""
        resolved_object_detector_onnx = object_detector_onnx.resolve()
    elif _omdet_runtime_available():
        resolved_object_detector_manifest = str(default_omdet_manifest.resolve())
        resolved_object_detector_onnx = default_rtdetr_onnx
    else:
        # Graceful fallback: omdet deps absent → in-tree RT-DETR COCO-80 ONNX.
        resolved_object_detector_manifest = ""
        resolved_object_detector_onnx = default_rtdetr_onnx

    detector_defaulted = enable_object_detector is None
    if enable_object_detector is None:
        enable_object_detector = True
    # The detector reads an RGB camera that actually publishes on this deploy (the
    # launch picks it from ``publishing_sensors`` and refuses when there is none): on a
    # real deploy that is a camera with a deploy_binding. Only the implicit default is
    # downgraded — an explicit --object-detector still fails loud in the launch.
    publishing_rgb = [
        s
        for s in publishing_sensors(
            description.sensors,
            launched_scene.sensors if launched_scene is not None else [],
            hal_mode,
        )
        if s.modality == "rgb"
    ]
    if detector_defaulted and not publishing_rgb:
        _console.print(
            f"[yellow]robot {description.name!r} has no RGB camera that publishes on this "
            f"{hal_mode} deploy; disabling the object detector leg.[/yellow]"
        )
        enable_object_detector = False
    # Downgrade to off (rather than let the node hard-fail at backend build) when
    # the detector is requested but no usable backend is present — a checkout that
    # has neither the omdet deps nor the gitignored RT-DETR ONNX weights.
    if (
        enable_object_detector
        and not resolved_object_detector_manifest
        and not _object_detector_onnx_present(resolved_object_detector_onnx)
    ):
        _console.print(
            "[yellow]object detector requested but no backend is available[/yellow] "
            "(omdet deps not importable and RT-DETR ONNX missing at "
            f"{resolved_object_detector_onnx}); disabling the detector leg. Run "
            "`just sync --group omdet --inexact` for the open-vocab default, fetch "
            "the RT-DETR weights, or pass --no-object-detector to silence."
        )
        enable_object_detector = False

    # When the leg is off (explicit --no-object-detector or the downgrade above),
    # do not forward a continuous-detector manifest: ros2 launch would otherwise
    # carry a manifest for a node that never starts (and, with omdet deps present,
    # a non-empty manifest:= for a disabled leg is simply wrong).
    if not enable_object_detector:
        resolved_object_detector_manifest = ""

    # on-demand open-vocab locators co-resident alongside the
    # continuous detector. Each token is a manifest path (``…/rskill.yaml``) or a
    # short alias resolved to ``rskills/<alias>/rskill.yaml``; the launch builds one
    # namespaced locate_in_view node per entry so the reasoner can pick a model.
    # Default = omdet-turbo-locator when the detector is on and the omdet deps are
    # importable (LocateAnything is opt-in — NVIDIA non-commercial, 5 GB VRAM).
    resolved_object_detector_locators: list[str] = []
    # An explicit ``--object-detector-locator`` is an independent grounding source —
    # honour it even with ``--no-object-detector`` (a lean deploy that grounds via
    # the on-demand locator alone, no always-on detector holding VRAM). The implicit
    # omdet-turbo-locator default only applies when the continuous detector is on.
    if object_detector_locators is not None:
        locator_tokens = object_detector_locators
    elif enable_object_detector and _omdet_runtime_available():
        locator_tokens = ["omdet-turbo-locator"]
    else:
        locator_tokens = []
    for token in locator_tokens:
        candidate = Path(token)
        manifest_path = (
            candidate
            if candidate.suffix == ".yaml"
            else repo_root / "rskills" / token / "rskill.yaml"
        )
        resolved_object_detector_locators.append(str(manifest_path.resolve()))

    # auto-enable durable spatial-memory ingest whenever the object
    # detector runs (the producer that feeds it); an explicit flag overrides.
    if spatial_memory_ingest is None:
        spatial_memory_ingest = enable_object_detector

    hal_params: dict[str, object] = {}
    # a DeployScene ``hal:`` binding carries the workcell's
    # host-specific HAL defaults (serial ``port`` + lerobot ``id`` /
    # ``calibration_dir`` + ``calibrate_on_connect``), the HAL analogue of a
    # sensor ``deploy_binding``, so ``deploy run --config <scene>`` is
    # self-contained (no ``--hal`` needed). Merged above the robot-manifest
    # defaults (which the HAL node reads from ``robot.yaml``) but below any
    # explicit ``--hal`` override. A relative ``calibration_dir`` resolves
    # against the scene file's dir — mirrors the ``--hal calibration_dir=``
    # handling in ``main.deploy_run`` so a committed calibration works from any CWD.
    if scene_hal and config is not None:
        # The launch owns which HAL runs and which manifest it loads: a scene
        # `hal.defaults` entry for either would outlive the setdefault below and run
        # the real HAL under a `deploy sim` launch that skipped every real-only gate.
        _launch_owned = sorted({"hal_mode", "robot_yaml"} & scene_hal.keys())
        if _launch_owned:
            raise ROSConfigError(
                f"{config}: hal.defaults sets {_launch_owned}; these are launch-owned "
                "(`deploy sim` / `deploy run` and the scene's robot pick them)."
            )
        _scene_cal_dir = scene_hal.get("calibration_dir")
        if (
            isinstance(_scene_cal_dir, str)
            and _scene_cal_dir
            and not Path(_scene_cal_dir).is_absolute()
        ):
            scene_hal["calibration_dir"] = str((config.parent / _scene_cal_dir).resolve())
        hal_params.update(scene_hal)
    if hal_param_overrides:
        # The kernel's limits and collision model come from `robot_yaml`; a HAL reading
        # another manifest would drive one robot under another's safety config.
        _hal_robot = hal_param_overrides.get("robot_yaml")
        if _hal_robot is not None and Path(str(_hal_robot)).resolve() != Path(robot_yaml).resolve():
            raise ROSConfigError(
                f"--hal robot_yaml={_hal_robot!r} differs from the launch's {str(robot_yaml)!r}: "
                "the safety kernel is configured from the launch's manifest. Pick the robot "
                "with `--robot` or the scene's `robot:` instead."
            )
        hal_params.update(hal_param_overrides)
    # Snapshot before the node-level knobs below are added: these are the HAL
    # constructor kwargs forwarded verbatim as `hal_transport_json`.
    hal_ctor_params = {k: v for k, v in hal_params.items() if v is not None}
    # The relay to the safety kernel, and whether navigation is offered at all, go by the
    # manifest (platform_nav_twist_topic). A HAL told otherwise, also by a `parts` that leaves
    # the route out, would not drive on what the kernel checked. Merged as build_hal does.
    manifest_params = description.hal.parameters.defaults
    if platform_nav_routes({**manifest_params, **hal_ctor_params}) != platform_nav_routes(
        manifest_params
    ):
        raise ROSConfigError(
            "nav_twist_topic cannot be set with --hal or the scene's hal.defaults, nor can its "
            "base part or its cmd_vel_topic be changed there: the relay to the safety kernel "
            "goes by the robot manifest. Set both topics in the params of the base part "
            "(hal.parameters.defaults.parts) of robot.yaml."
        )

    # derive the /scan envelope from robot.yaml's lidar_2d
    # sensor (single source of truth) instead of hardcoding it in the
    # HAL registry. ``setdefault`` so an explicit ``--hal scan_*=…``
    # operator override still wins.
    for _scan_key, _scan_value in _scan_params_from_description(description).items():
        hal_params.setdefault(_scan_key, _scan_value)

    # Every HAL node is manifest-driven: it builds its HAL via build_hal(mode).
    # `deploy sim` → hal_mode="sim"; `deploy run` → hal_mode="real". The node
    # raises ROSCapabilityMismatch for a sim-only-vs-real mismatch.
    hal_params.setdefault("robot_yaml", str(robot_yaml))
    if hal_params.setdefault("hal_mode", hal_mode) != hal_mode:
        raise ROSConfigError(
            f"--hal hal_mode={hal_params['hal_mode']!r} contradicts this {hal_mode!r} deploy: "
            f"every sim/real gate of this launch is judged for {hal_mode!r}. Pick the mode "
            "with `openral deploy sim` or `openral deploy run`."
        )
    if vision_leg is not None and vision_leg.enabled:
        # setdefault: an explicit ``--hal vision_attachment_*=`` still wins.
        for _va_key, _va_value in _vision_attachment_hal_params(vision_leg).items():
            hal_params.setdefault(_va_key, _va_value)
    # Manipulation-workspace contact (#349) is sim-only until Safety-WG review.
    if hal_mode == "real" and rt is not None and rt.workspace_contact_enabled:
        raise ROSConfigError(
            "runtime.workspace_contact_enabled is sim-only until Safety-WG review "
            "(docs/reference/manipulation-workspace-contact.md): deploy run refuses it."
        )
    # The #418 tracker (tracking | on) owns attachment_state and measures the regions the
    # kernel exempts: sim-only until Safety-WG review. A real deploy runs it off.
    if hal_mode == "real" and rt is not None and rt.object_tracking != "off":
        raise ROSConfigError(
            f"runtime.object_tracking={rt.object_tracking!r} is sim-only until Safety-WG "
            "review (issue #418): deploy run refuses it; use 'off'."
        )
    # The payload's octree clearing removes world occupancy: sim-only until Safety-WG review.
    if hal_mode == "real" and rt is not None and rt.payload_sweep_clear_enabled:
        raise ROSConfigError(
            "runtime.payload_sweep_clear_enabled is sim-only until Safety-WG review "
            "(packages/openral_octomap_bridge/README.md): deploy run refuses it."
        )
    if hal_mode == "real" and rt is not None and rt.payload_world_contact_refuses:
        raise ROSConfigError(
            "runtime.payload_world_contact_refuses is sim-only until Safety-WG review: "
            "deploy run refuses it."
        )
    # An exemption provider relaxes kernel rules (ADR-0121): sim-only.
    if hal_mode == "real" and rt is not None and rt.exemption_provider:
        raise ROSConfigError(
            f"runtime.exemption_provider={rt.exemption_provider!r} is sim-only (ADR-0121): "
            "deploy run refuses it."
        )
    # On real hardware the vision bridge's target leg is the only grasp-region producer (in
    # sim the HAL's MuJoCo evidence tracker measures it), so the exemption without it would
    # arm with nothing measuring the region. Judged on the EFFECTIVE HAL params (scene plus
    # `--hal`), so `--hal vision_attachment_grasp_target_enabled=false` cannot defeat it; the
    # scene leg must also be on, since it is what brings the segmenter up.
    if (
        hal_mode == "real"
        and rt is not None
        and rt.grasp_allowance_enabled
        and not (
            vision_enabled
            and hal_params.get("vision_attachment_enabled") is True
            and hal_params.get("vision_attachment_grasp_target_enabled") is True
        )
    ):
        raise ROSConfigError(
            "runtime.grasp_allowance_enabled on deploy run needs runtime.vision_attachment."
            "enabled and runtime.vision_attachment.grasp_target_enabled, with no --hal "
            "override turning vision_attachment_enabled / vision_attachment_grasp_target_enabled "
            "off: the kernel would arm the grasp-target exemption with no producer measuring "
            "its region."
        )
    if hal_mode == "sim" and config is not None and not hal.bare_twin_sim:
        # A registered scene with no own composition: scene-attach
        # (SimAttachedHAL around the scene's SimRollout). Real never attaches.
        hal_params.setdefault("sim_env_yaml", str(config.resolve()))
    if hal_mode == "sim" and deploy_scene is not None and hal.bare_twin_sim:
        # Bare twin: forward the MJCF composition the twin is built from (the
        # DeployScene's own arena, else the manifest's), by the HAL's one rule.
        from openral_hal.resolver import twin_scene_composition  # reason: deferred

        scene_composition = twin_scene_composition(description, deploy_scene.composition)
        if scene_composition is not None:
            hal_params.setdefault("scene_composition_json", scene_composition.model_dump_json())
    # Every constructor kwarg (DeployScene `hal.defaults` + `--hal`) also rides
    # as one JSON param, so a kwarg the node does not declare by name (galaxea
    # `host`, openarm `left_can_interface`, …) still reaches build_hal instead
    # of being dropped. build_hal filters by the HAL constructor's signature.
    if hal_ctor_params:
        hal_params["hal_transport_json"] = json.dumps(hal_ctor_params, sort_keys=True)

    service = reset_to_pose_service or f"/openral/{robot_id}/reset_to_pose"
    # Empty by default: the runner uses its checked joint ramp until a MoveIt
    # approach is wired into the graph.
    approach_skill = approach_skill_id or ""

    argv_template: list[str] = [
        *_ros2_argv_head(),
        "launch",
        "openral_rskill_ros",
        "deploy_e2e.launch.py",
        f"robot_yaml:={robot_yaml}",
        f"hal_package:={hal.package}",
        f"hal_executable:={hal.executable}",
        f"hal_node_name:={hal.node_name}",
        "hal_params_file:=HAL_PARAMS_FILE_PLACEHOLDER",
        f"dashboard_port:={dashboard_port}",
        # forward the deploy path so the reasoner's action-mode
        # palette gate matches the HAL this graph brings up. ``deploy sim``
        # → ``hal_mode="sim"`` (default; the scene's robosuite OSC controller
        # synthesises cartesian/OSC modes); ``deploy run`` → ``"real"``.
        f"hal_mode:={hal_mode}",
        f"enable_reasoner:={'true' if enable_reasoner else 'false'}",
        f"enable_slam:={'true' if enable_slam else 'false'}",
        f"slam_backend:={slam_backend}",
        f"slam_visual_impl:={slam_visual_impl}",
        f"enable_nav2:={'true' if enable_nav2 else 'false'}",
        f"enable_octomap:={'true' if enable_octomap else 'false'}",
        f"enable_octomap_kernel_check:={'true' if enable_octomap_kernel_check else 'false'}",
        # OpenRAL clock authority. The launch maps this to ROS
        # use_sim_time internally: simulation → use_sim_time=true + HAL /clock;
        # host_wall → system time and no OpenRAL /clock publisher.
        f"clock_origin:={clock_origin}",
        # The kernel's voxel deadline and the octomap bridge's octree-age bound, from
        # the scene (DeployRuntime validates age <= deadline) or the schema defaults.
        f"world_voxel_deadline_s:={voxel_deadline_s}",
        f"max_octree_age_s:={max_octree_age_s}",
        # How old the world behind a voxel grid may be at check time (per rig).
        f"world_voxel_data_age_budget_s:={rig.world_voxel_data_age_budget_s}",
        # Real camera path: how far past the collision model a return is the robot.
        f"robot_self_filter_padding_m:={rig.robot_self_filter_padding_m}",
        # ros2 launch rejects an empty `name:=`; the launch defaults to "".
        *([f"gripper_convention:={gripper_convention}"] if gripper_convention else []),
        f"gripper_sign_only:={'true' if gripper_sign_only else 'false'}",
        f"enable_object_detector:={'true' if enable_object_detector else 'false'}",
        f"object_detector_onnx:={resolved_object_detector_onnx}",
        # reward monitor co-active with the VLA; the reasoner polls
        # /openral/perception/query_task_progress when task_progress_available.
        f"enable_reward_monitor:={'true' if enable_reward_monitor else 'false'}",
        # Tier-C critic producer; emits FailureTrigger on
        # /openral/failure/critic when a reward model's score stalls.
        f"enable_critic:={'true' if enable_critic else 'false'}",
        f"enable_completion_check:={'true' if enable_completion_check else 'false'}",
        f"completion_check_judge:={completion_check_judge}",
        # scene VLM co-active with the VLA; the reasoner asks
        # /openral/perception/query_scene when scene_query_available.
        f"enable_scene_vlm:={'true' if enable_scene_vlm else 'false'}",
        f"spatial_memory_ingest:={'true' if spatial_memory_ingest else 'false'}",
        f"enable_dashboard:={'true' if enable_dashboard else 'false'}",
        # read-only Foxglove live-scene bridge. Off by default;
        # ``--foxglove`` opts in. The bridge starts after the topic producers
        # (HAL, SLAM, octomap, robot_state_publisher) via a TimerAction in the
        # launch to avoid the foxglove-sdk-cpp v0.18.0 stale-bridge bug.
        f"enable_foxglove:={'true' if enable_foxglove else 'false'}",
        f"foxglove_port:={foxglove_port}",
    ]
    # ``ros2 launch`` rejects an empty ``name:=`` argument, so only forward the
    # optional detector overrides when set; the launch file defaults both to "".
    if resolved_object_detector_manifest:
        argv_template.append(f"object_detector_manifest:={resolved_object_detector_manifest}")
    if object_detector_query:
        argv_template.append(f"object_detector_query:={object_detector_query}")
    # resolve the reward-monitor manifest from the VLA pairing when
    # the operator did not pin one. ``deploy sim`` does not preselect a VLA, so the
    # default is derived from the capability-matched VLA palette's
    # ``reward_rskill_name`` (the pairing the reasoner will honour) instead of an
    # independent flag. Only when the reward monitor is active; otherwise empty.
    resolved_reward_monitor_manifest = (
        _resolve_reward_monitor_manifest(
            repo_root=repo_root,
            description=description,
            explicit_manifest=reward_monitor_manifest,
        )
        if enable_reward_monitor
        else ""
    )
    # Forward the resolved reward manifest (ros2 launch rejects an empty ``name:=``
    # value; the launch file defaults it to "" and the reasoner/monitor fall back
    # to the robometer default when unset).
    if resolved_reward_monitor_manifest:
        argv_template.append(f"reward_monitor_manifest:={resolved_reward_monitor_manifest}")
    # Same empty-value rule for the scene-VLM manifest: the launch file defaults
    # it to "" and falls back to the in-tree qwen35-4b-nf4 rSkill.
    if enable_scene_vlm and scene_vlm_manifest:
        argv_template.append(f"scene_vlm_manifest:={scene_vlm_manifest}")
    # The reward monitor's always-on critic_score path scores against its
    # `task` param; an empty task makes `_publish_critic_score` silently skip
    # every tick. Default
    # it to the operator goal so a deploy with `--initial-task` gets a
    # background progress signal out of the box (an explicit
    # `--reward-monitor-task` still wins; the reasoner's `query_task_progress`
    # polls already carry the live subtask when it dispatches with a deadline).
    effective_reward_task = reward_monitor_task
    if not effective_reward_task and _resolved_initial_prompt:
        effective_reward_task = _resolved_initial_prompt.strip()
    if effective_reward_task:
        argv_template.append(f"reward_monitor_task:={effective_reward_task}")
    if enable_reward_monitor and reward_score_window_s is not None:
        argv_template.append(f"reward_monitor_score_window_s:={reward_score_window_s}")
    # only forward the locator list when non-empty (ros2 launch rejects
    # an empty ``name:=`` value; the launch file defaults it to "").
    if resolved_object_detector_locators:
        argv_template.append(
            "object_detector_locators:=" + ",".join(resolved_object_detector_locators)
        )
    # only forward the approach skill when opted in (empty default;
    # ros2 launch rejects an empty ``name:=`` value, and the launch file
    # defaults ``approach_skill_id`` to "").
    if approach_skill:
        argv_template.append(f"approach_skill_id:={approach_skill}")
    # Same rule for the preload pair: forwarded only when the scene sets it.
    if preload_rskill_id:
        argv_template.append(f"preload_rskill_id:={preload_rskill_id}")
        if preload_rskill_revision:
            argv_template.append(f"preload_rskill_revision:={preload_rskill_revision}")
        if preload_prompt:
            argv_template.append(f"preload_prompt:={preload_prompt}")
    # only forward the stereo rig when the scene pins it (empty default; the
    # launch file defaults the visual impl's own left/right topics otherwise).
    if slam_stereo_cameras is not None:
        argv_template.append(f"slam_stereo_cameras:={','.join(slam_stereo_cameras)}")
    if slam_mono_camera:
        argv_template.append(f"slam_mono_camera:={slam_mono_camera}")
        if not slam_depth_sidecar_autostart:
            argv_template.append("slam_depth_sidecar_autostart:=false")
    # only forward the cloud topic when the scene pins it; the launch file
    # carries the sim default and ros2 launch rejects an empty ``name:=``.
    if octomap_cloud_topic:
        argv_template.append(f"octomap_cloud_topic:={octomap_cloud_topic}")
    if estimated_depth_camera:
        argv_template.append(f"estimated_depth_camera:={estimated_depth_camera}")
    if estimated_depth_manifest is not None:
        argv_template.append(f"estimated_depth_rskill:={estimated_depth_manifest}")
    # Grasp-target exemption: forwarded only when enabled, so the off path's argv is
    # unchanged. The launch always passes the kernel the manifest's gripper links.
    if rt is not None and rt.grasp_allowance_enabled:
        argv_template.append("grasp_allowance_enabled:=true")
    # Manipulation-workspace contact (#349): forwarded only when enabled, with its speed
    # and lead bounds (the schema requires both). The launch derives the hand links and
    # the control period from the manifest.
    if rt is not None and rt.workspace_contact_enabled:
        argv_template.extend(
            [
                "workspace_contact_enabled:=true",
                f"workspace_contact_max_speed_mps:={rt.workspace_contact_max_speed_mps}",
                f"workspace_contact_max_lead_m:={rt.workspace_contact_max_lead_m}",
                f"workspace_contact_wrist_links:={rt.workspace_contact_wrist_links}",
            ]
        )
    # The payload's octree clearing: forwarded only when enabled (sim-only; refused above
    # on `deploy run`, and again by the launch on a non-sim HAL).
    if rt is not None and rt.payload_sweep_clear_enabled:
        argv_template.append("payload_sweep_clear_enabled:=true")
    if rt is not None and rt.payload_world_contact_refuses:
        argv_template.append("payload_world_contact_refuses:=true")
    if rt is not None and rt.operator_jog_enabled:
        argv_template.append("operator_jog_enabled:=true")
    if rt is not None and rt.exemption_provider:
        argv_template.append(f"exemption_provider:={rt.exemption_provider}")
    # The #418 object tracker: forwarded only when on, so the off path's argv is unchanged.
    # The launch adds the tracked cameras' robot masks and gates the HAL bridge's
    # attachment_state publisher. The tracker grounds the goal queries in both modes, so the
    # scene's `grounding_required` holds as committed.
    if rt is not None and rt.object_tracking != "off":
        argv_template.extend(
            [
                f"object_tracking:={rt.object_tracking}",
                f"grounding_wait_s:={rt.grounding_wait_s}",
                f"grounding_required:={str(rt.grounding_required).lower()}",
            ]
        )
    if rt is not None and rt.release_rskill_after_goal:
        argv_template.append("release_rskill_after_goal:=true")
    # EXPERIMENT (pro#51): forwarded whatever the tracking mode, so the launch refuses it with
    # tracking off instead of the flag being dropped silently.
    if rt is not None and rt.instance_cells:
        argv_template.append("instance_cells:=true")
    # Declared static geometry (#349, manipulation-workspace-contact.md §3.1): scene-relative,
    # else repo-relative, resolved absolute; a declared file that is missing is a config error
    # (never run without walls the scene declared).
    for field in ("static_geometry_file", "map_static_geometry_file"):
        declared = getattr(rt, field, None) if rt is not None else None
        if not declared:
            continue
        static_geometry = Path(declared)
        if not static_geometry.is_absolute():
            beside_scene = config.parent / static_geometry if config is not None else None
            static_geometry = (
                beside_scene
                if beside_scene is not None and beside_scene.exists()
                else repo_root / static_geometry
            )
        if not static_geometry.exists():
            raise ROSConfigError(
                f"runtime.{field}={declared!r} not found (looked beside the scene and under "
                "the repo root)."
            )
        argv_template.append(f"{field}:={static_geometry.resolve()}")
    # Vision attachment leg: forwarded only when enabled, so a scene without it composes
    # exactly as before. The launch couples it to the kernel's attached check.
    perception_manifests: list[str | Path] = [
        resolved_object_detector_manifest,
        *resolved_object_detector_locators,
        resolved_reward_monitor_manifest,
    ]
    if enable_scene_vlm:
        perception_manifests.append(
            scene_vlm_manifest or repo_root / "rskills" / _DEFAULT_SCENE_VLM_DIR / "rskill.yaml"
        )
    if vision_leg is not None and vision_leg.enabled:
        segmenter_manifest = Path(vision_leg.segmenter_manifest)
        if _is_rskill_alias(vision_leg.segmenter_manifest):
            # An rskills/ alias (``sam3-grasped-object-mask``), as for the locators.
            segmenter_manifest = repo_root / "rskills" / segmenter_manifest / "rskill.yaml"
        elif not segmenter_manifest.is_absolute():
            beside_scene = config.parent / segmenter_manifest if config is not None else None
            segmenter_manifest = (
                beside_scene
                if beside_scene is not None and beside_scene.exists()
                else repo_root / segmenter_manifest
            )
        perception_manifests.append(segmenter_manifest)
        argv_template.extend(
            [
                "enable_vision_attachment:=true",
                f"vision_attachment_camera:={vision_leg.camera}",
                f"vision_attachment_rgb_topic:={vision_leg.rgb_topic}",
                f"vision_attachment_rgb_camera_info_topic:={vision_leg.rgb_camera_info_topic}",
                f"vision_attachment_segmenter_manifest:={segmenter_manifest.resolve()}",
                f"vision_attachment_segmenter_device:={vision_leg.device}",
            ]
        )
        # The octomap bridge clears a held payload by looking its attach link up on TF, so it
        # needs the same manifest-link -> TF-frame renames as the HAL: the exact strings the
        # HAL gets (scene `tf_frames`, or a `--hal` override), never a second spelling.
        va_tf_frames = hal_params.get("vision_attachment_tf_frames")
        if isinstance(va_tf_frames, list) and va_tf_frames:
            argv_template.append(
                f"vision_attachment_tf_frames:={','.join(str(e) for e in va_tf_frames)}"
            )

    # only forward the dataset args when recording is opted in
    # (empty defaults; ros2 launch rejects an empty ``name:=`` value, and the
    # launch file defaults all three so omitting them disables recording).
    if dataset_out:
        argv_template.append(f"dataset_out:={dataset_out}")
        if dataset_repo_id:
            argv_template.append(f"dataset_repo_id:={dataset_repo_id}")
        if dataset_license:
            argv_template.append(f"dataset_license:={dataset_license}")

    if deploy_scene is not None and (
        deploy_scene.safety is not None or deploy_scene.extra_allowed_collision_pairs
    ):
        argv_template.append(f"workcell_json:={deploy_scene.model_dump_json(exclude_unset=True)}")

    # ADR-0097 — the scene's committed place-phase declaration, for a DIRECT
    # dispatch (no reasoner in the loop to ground the place target per goal).
    # Forwarded to the rSkill runner, which scopes it to each goal it
    # dispatches. Absent — every scene today — means no place witness can arm.
    if deploy_scene is not None and deploy_scene.place_declaration is not None:
        argv_template.append(
            f"place_declaration_json:={deploy_scene.place_declaration.model_dump_json()}"
        )
    # The station's declared place zones (shelf slots): the runner names the one a goal's
    # prompt names, the object tracker publishes its box as the place region. A base-frame
    # zone is sound only where the base cannot move; a fixed-frame (map / odom) one the
    # tracker re-expresses in the grid frame through tf2 every tick (`PlaceZone`).
    if deploy_scene is not None and deploy_scene.place_zones:
        from openral_hal.mobile_base_bridge import platform_owns_navigation

        _check_place_zone_frames(
            deploy_scene.place_zones,
            description,
            robot_id,
            map_published=enable_slam or platform_owns_navigation(description, hal_mode=hal_mode),
        )
        zones = "[" + ",".join(z.model_dump_json() for z in deploy_scene.place_zones) + "]"
        argv_template.append(f"place_zones_json:={zones}")
    # The cell's named navigation goals (ADR-0133): the reasoner seeds them as spatial-memory
    # places, so resolve_place and its context know them. Refused unless the robot drives, a
    # navigation stack is running (ours or the platform's) and the goals are in its map frame.
    if deploy_scene is not None and deploy_scene.nav_goals:
        from openral_core import NavGoal
        from openral_hal.mobile_base_bridge import describes_mobile_base, platform_owns_navigation
        from pydantic import TypeAdapter

        if not (
            describes_mobile_base(description)
            or EmbodimentKind.MOBILE_BASE.value in description.capabilities.embodiment_tags
        ):
            raise ROSConfigError(
                f"nav_goals on {robot_id!r}, which has no mobile base: a navigation goal is a "
                "pose the base drives to (NavGoal, ADR-0133)."
            )
        wrong = sorted(
            {g.name for g in deploy_scene.nav_goals if g.pose.frame_id != description.map_frame}
        )
        if wrong:
            raise ROSConfigError(
                f"nav_goals {wrong} are not in {robot_id!r}'s map frame "
                f"{description.map_frame!r}, the frame Nav2 plans in."
            )
        # The goals are scene knowledge for the reasoner's navigation: a deploy without
        # either (--no-enable-reasoner, Nav2 off or auto-disabled on a robot without depth)
        # still runs, without them -- said, never silently dropped.
        if not enable_reasoner:
            _console.print(
                "[yellow]nav_goals: the reasoner is off, which alone reads them; not "
                "forwarded.[/yellow]"
            )
        elif not (enable_nav2 or platform_owns_navigation(description, hal_mode=hal_mode)):
            _console.print(
                f"[yellow]nav_goals: no navigation stack on {robot_id!r} (Nav2 off and the "
                "platform does not own navigation), nothing could drive to them; not "
                "forwarded.[/yellow]"
            )
        else:
            goals = TypeAdapter(list[NavGoal]).dump_json(deploy_scene.nav_goals).decode()
            argv_template.append(f"nav_goals_json:={goals}")
    # The grasp-phase sibling (real pick-and-place design §2.1), same path.
    if deploy_scene is not None and deploy_scene.grasp_declaration is not None:
        argv_template.append(
            f"grasp_declaration_json:={deploy_scene.grasp_declaration.model_dump_json()}"
        )
    # Issue #635: what success means for the scene's tasks, by prompt; the runner judges a
    # goal that carries no condition of its own by the one its prompt names and reports
    # the TaskOutcome. Judged on the object tracker's tracks: without it, say so.
    if deploy_scene is not None and deploy_scene.success_conditions:
        from openral_core import SuccessCondition
        from pydantic import TypeAdapter

        conditions = TypeAdapter(dict[str, SuccessCondition]).dump_json(
            deploy_scene.success_conditions
        )
        argv_template.append(f"success_conditions_json:={conditions.decode()}")
        # An arms_at_home condition is judged on the joints, tracker or not.
        on_objects = [c for c in deploy_scene.success_conditions.values() if not c.arms_at_home]
        tracking_off = deploy_scene.runtime is None or deploy_scene.runtime.object_tracking == "off"
        if on_objects and tracking_off:
            _console.print(
                "[yellow]success_conditions: object tracking is off, so nothing tracks "
                "the objects they name; those runs' task outcome will be unknown.[/yellow]"
            )
    # Issue #418: the object classes the prompt's graded task names, for the tracker. A
    # direct-dispatch deploy (no reasoner, so no initial task) runs the cell's preload
    # prompt; that is the prompt whose task is graded, so it names the queries.
    queries_json = _object_queries_json(deploy_scene, _resolved_initial_prompt or preload_prompt)
    _require_groundable_targets(queries_json, resolved_object_detector_locators)
    if queries_json:
        argv_template.append(f"object_queries_json:={queries_json}")
    if declared_object_catalog_json:
        argv_template.append(f"declared_object_catalog_json:={declared_object_catalog_json}")
    if rt is not None and rt.object_surface_model is not None:
        argv_template.append(
            f"object_surface_model_json:={rt.object_surface_model.model_dump_json()}"
        )

    # The deploy memory bundle. ``--memory-dir`` (CLI) wins;
    # otherwise the DeployScene's own ``memory_dir`` field. Derive the per-modality
    # launch paths by convention and forward them (each to its consumer's arg).
    effective_memory_dir = memory_dir
    if effective_memory_dir is None and deploy_scene is not None:
        effective_memory_dir = deploy_scene.memory_dir
    if effective_memory_dir:
        argv_template.extend(_memory_bundle_launch_args(effective_memory_dir))

    # Forward the startup prompt only when non-empty. The launch
    # file defaults ``initial_task_prompt`` to "" (no prompt), so omitting it
    # leaves the reasoner in idle mode until an operator prompt arrives.
    if _resolved_initial_prompt:
        argv_template.append(f"initial_task_prompt:={_resolved_initial_prompt}")

    # Forward the DeployScene YAML on BOTH paths: the launch derives the HAL
    # autostart budget from its `backend_options.boot_timeout_s` (a sim Isaac /
    # BEHAVIOR scene boots past the 300 s floor) and merges its `sensors:` into
    # the WorldState camera set + mount TFs. The real-only camera leg (the
    # runtime node's physical SensorReaders) is gated on `hal_mode` inside the
    # launch, not on this arg's presence. `deploy sim` passes only `config`.
    scene_yaml = deploy_config if deploy_config is not None else config
    if scene_yaml is not None:
        argv_template.append(f"deploy_config:={Path(scene_yaml).resolve()}")

    _refuse_unlicensed_perception(perception_manifests)
    return LaunchInvocation(
        robot_id=robot_id,
        robot_yaml=robot_yaml,
        robot_manifest_name=description.name,
        sensors=tuple(estimated_sensors),
        hal=hal,
        enable_slam=enable_slam,
        slam_backend=slam_backend,
        slam_visual_impl=slam_visual_impl,
        slam_stereo_cameras=slam_stereo_cameras,
        slam_mono_camera=slam_mono_camera,
        slam_depth_sidecar_autostart=slam_depth_sidecar_autostart,
        estimated_depth_camera=estimated_depth_camera,
        enable_nav2=enable_nav2,
        enable_octomap=enable_octomap,
        octomap_cloud_topic=octomap_cloud_topic,
        clock_origin=clock_origin,
        enable_object_detector=enable_object_detector,
        object_detector_onnx=resolved_object_detector_onnx,
        object_detector_manifest=resolved_object_detector_manifest,
        object_detector_query=object_detector_query or "",
        object_detector_locators=tuple(resolved_object_detector_locators),
        spatial_memory_ingest=spatial_memory_ingest,
        hal_params=hal_params,
        hal_mode=hal_mode,
        reset_to_pose_service=service,
        approach_skill_id=approach_skill,
        preload_rskill_id=preload_rskill_id,
        preload_rskill_revision=preload_rskill_revision,
        preload_prompt=preload_prompt,
        enable_foxglove=enable_foxglove,
        foxglove_port=foxglove_port,
        unit_serial=unit_serial,
        initial_task_prompt=_resolved_initial_prompt,
        enable_reward_monitor=enable_reward_monitor,
        reward_monitor_manifest=resolved_reward_monitor_manifest,
        argv_template=argv_template,
    )


def _alloc_conf_var() -> str:
    """Return the allocator-config env var name this workspace's torch reads.

    torch renamed ``PYTORCH_CUDA_ALLOC_CONF`` to ``PYTORCH_ALLOC_CONF`` in
    2.9; the old name still works there but logs a deprecation warning at
    every process start. Resolved from installed metadata rather than by
    importing torch, which would add seconds to CLI startup for one string.

    Falls back to the old spelling when torch is absent or its version is
    unparseable: every torch that reads either name understands that one, so the
    worst case is the warning, never a lost allocator setting.
    """
    try:
        version = importlib.metadata.version("torch")
        major, minor = (int(part) for part in version.split(".")[:2])
    except (importlib.metadata.PackageNotFoundError, ValueError):
        return "PYTORCH_CUDA_ALLOC_CONF"
    return "PYTORCH_ALLOC_CONF" if (major, minor) >= (2, 9) else "PYTORCH_CUDA_ALLOC_CONF"


def _ros2_argv_head() -> list[str]:
    """Return the argv prefix that runs ``ros2`` under the **workspace venv** interpreter.

    ``/opt/ros/<distro>/bin/ros2`` has a ``#!/usr/bin/python3`` shebang, so a
    bare ``ros2 launch`` parses ``deploy_e2e.launch.py`` under the *system*
    interpreter. ``_prepare_launch_env`` puts the venv site dir on
    ``PYTHONPATH``, but ``PYTHONPATH`` only prepends — any distribution the
    venv does not carry still resolves out of ``/usr/lib/python3/dist-packages``,
    an ABI risk when mixing apt-compiled extensions with the venv's NumPy.

    Measured on a Jetson AGX Thor with ``python3-pandas`` installed:
    ``openral deploy run`` aborted with ``ValueError: numpy.dtype size
    changed, may indicate binary incompatibility. Expected 96 from C header,
    got 88 from PyObject`` via ``openral_hal.sim_bringup`` → ``lerobot`` →
    ``deepdiff`` → ``import pandas`` (apt build against NumPy 1.26, inside a
    process that had already imported the venv's NumPy 2.2); ``deepdiff``'s
    ``except ImportError`` guard does not catch the resulting ``ValueError``.

    Running the launch parser under ``sys.executable`` makes the venv's
    ``pyvenv.cfg`` (``include-system-site-packages = false``) actually apply,
    taking ``dist-packages`` off ``sys.path`` entirely. ROS's own Python
    packages are unaffected — they arrive via the ``/opt/ros/<distro>`` entry
    ``PYTHONPATH`` already carries.

    Wrapping requires both: (1) ``sys.executable`` can import ``ros2cli`` —
    true for a sourced deb ROS (``PYTHONPATH`` carries its site-packages);
    false for ROS from conda/RoboStack/pip elsewhere, where wrapping would
    raise ``PackageNotFoundError: ros2cli`` — checked via ``find_spec`` rather
    than assumed. (2) ``ros2`` is actually a Python script (a console-script
    entry point, not a shell wrapper) — verified by reading its shebang. Any
    check failing (no ``ros2`` on PATH, ``ros2cli`` not importable, unreadable
    file, non-Python shebang) falls back to the bare ``["ros2"]`` this
    function replaced.

    Returns:
        ``[sys.executable, "<abs path to ros2>"]`` when ``ros2`` is a Python
        script this interpreter can run, else ``["ros2"]``.

    Example:
        >>> head = _ros2_argv_head()
        >>> head == ["ros2"] or head[0] == sys.executable
        True
    """
    ros2_bin = shutil.which("ros2")
    if ros2_bin is None or importlib.util.find_spec("ros2cli") is None:
        return ["ros2"]
    try:
        with open(ros2_bin, "rb") as handle:
            shebang = handle.readline(256)
    except OSError:
        return ["ros2"]
    if not shebang.startswith(b"#!") or b"python" not in shebang:
        return ["ros2"]
    return [sys.executable, ros2_bin]


def _confine_launch_scope(env: dict[str, str], *, hal_mode: str, robot_id: str) -> None:
    """Apply the DDS scope for ``hal_mode`` to ``env`` (sim and real), in place.

    One place, so the orphan reap and the launch see the same domain. Under
    SROS2 (``ROS_SECURITY_ENABLE=true``) the keystore is checked against the
    final domain and the ``ros2 launch`` process is put in ``LAUNCH_ENCLAVE``
    (ADR-0130); the launch hands its children the default enclave.

    Raises:
        ROSConfigError: A real robot on a networked scope without the opt-in
            and SROS2 (``openral_cli._dds_scope.confine_real_scope``), or a
            secured graph whose keystore does not fit.
    """
    from openral_core.ros_security import (  # reason: deferred
        ENCLAVE_OVERRIDE_ENV,
        LAUNCH_ENCLAVE,
        require_secure_ros_graph,
        ros_security_enabled,
    )

    from openral_cli._dds_scope import (  # reason: deferred
        confine_real_scope,
        confine_sim_scope,
    )

    if hal_mode == "sim":
        confine_sim_scope(env)
    elif not robot_id:
        # The default domain is hashed from it: "" would reap / launch on another one.
        raise ROSConfigError(f"hal_mode={hal_mode!r} needs the robot id to scope its ROS graph")
    else:
        confine_real_scope(env, robot_id=robot_id)
    if ros_security_enabled(env):
        require_secure_ros_graph(env)
        env[ENCLAVE_OVERRIDE_ENV] = LAUNCH_ENCLAVE


def scope_exports(env: Mapping[str, str], shell: Collection[str] = ()) -> str:
    """The line that puts another shell on ``env``'s ROS graph (``openral deploy env``).

    The scope, the RMW and, for a graph that stays on this host, the DDS binding: a shell
    without the binding cannot reach the robot on Cyclone DDS. For a graph that reaches other
    hosts also the opt-in, without which an ``openral`` command there confines itself. Of these
    variables, one that ``shell`` names and ``env`` has not is unset: an old binding.

    Example:
        >>> scope_exports({"ROS_DOMAIN_ID": "77", "ROS_LOCALHOST_ONLY": "1", "HOME": "/root"})
        'export ROS_DOMAIN_ID=77 ROS_LOCALHOST_ONLY=1'
    """
    keys = (
        *ROS_SCOPE_VARS,
        CYCLONEDDS_URI_ENV,
        FASTDDS_PROFILES_ENV,
        FASTDDS_SKIP_DEFAULT_ENV,
    )
    pairs = [f"{k}={shlex.quote(env[k].strip())}" for k in keys if env.get(k, "").strip()]
    if networked_ros_scope(env) is not None:
        pairs.append(f"{ALLOW_NETWORK_ROS_ENV}=1")
    stale = " ".join(k for k in keys if k in shell and k not in env)
    return (f"unset {stale}; " if stale else "") + "export " + " ".join(pairs)


def _print_ros_scope(env: Mapping[str, str], *, hal_mode: str = "sim", robot_id: str = "") -> None:
    """Print the launch's ROS scope and what another terminal must export to join it.

    ``openral prompt`` / ``openral estop reset`` run ``rclpy`` on their own shell's
    environment, so on a confined graph they reach the robot only with the same
    ``ROS_DOMAIN_ID`` and discovery range; plain ``ros2`` also needs the DDS binding
    (``openral deploy env``). A real robot on its derived domain can
    be reached with ``--robot <robot_id>`` instead (#557); that hint is printed
    only then, since from a fresh shell ``--robot`` lands on the derived domain.
    """
    from openral_core.ros_security import ros_security_enabled  # reason: deferred

    from openral_cli._dds_scope import SIM_DOMAIN_ID, real_domain_id  # reason: deferred

    scope = {k: env[k].strip() for k in ROS_SCOPE_VARS if env.get(k, "").strip()}
    if (own := own_cyclone_uri(env.get(CYCLONEDDS_URI_ENV, ""))) not in ("", CYCLONE_CONFIG):
        scope[CYCLONEDDS_URI_ENV] = own  # OpenRAL's own is set by every ``openral`` command
    shown = {"ROS_DOMAIN_ID": "0 (unset)", **scope}
    if scope.get("ROS_LOCALHOST_ONLY") != "1":  # it overrides the range, as in rcl
        shown.setdefault("ROS_AUTOMATIC_DISCOVERY_RANGE", "SUBNET (unset)")
    _console.print(
        "  ros scope: " + " ".join(f"{k}={v}" for k, v in shown.items()), markup=False, emoji=False
    )
    networked = networked_ros_scope(env) is not None
    if networked:
        scope[ALLOW_NETWORK_ROS_ENV] = "1"  # without it a command there would confine itself
    if scope:
        exports = " ".join(f"{k}={shlex.quote(v)}" for k, v in scope.items())
        _console.print(
            f"  other terminals (openral prompt / estop reset): export {exports}",
            soft_wrap=True,
            markup=False,
            emoji=False,
        )
    real = hal_mode != "sim" and bool(robot_id)
    derived = real_domain_id(robot_id) if real else SIM_DOMAIN_ID
    # What `openral estop` cannot work out from a fresh terminal by itself.
    needed = {
        k: v
        for k, v in scope.items()
        if (k, v)
        not in (("ROS_DOMAIN_ID", derived), ("ROS_AUTOMATIC_DISCOVERY_RANGE", "LOCALHOST"))
    }
    if networked and not ros_security_enabled(env):
        # Simulations only: a real robot is refused before this.
        _console.print(
            "  [yellow]this simulation is open to the network without encryption: every host on "
            "it can drive the simulated robot. A real robot does not start like this.[/yellow]"
        )
    prefix = "".join(f"{k}={shlex.quote(v)} " for k, v in needed.items())
    stop = f"{prefix}openral estop"
    _console.print(
        f"  to stop the robot from a terminal: {stop}" + (f" --robot {robot_id}" if real else ""),
        soft_wrap=True,
        markup=False,
        emoji=False,  # a keystore path or DDS configuration may have [brackets]
    )
    if not networked:
        # Bound to loopback: on Cyclone DDS a shell without the binding reaches nobody.
        command = f"{prefix}openral deploy env" + (f" --robot {robot_id}" if real else "")
        _console.print(
            f'  before any `ros2` command there: eval "$({command})"',
            soft_wrap=True,
            markup=False,
            emoji=False,
        )
    if (
        hal_mode == "real"
        and robot_id
        and scope.get("ROS_DOMAIN_ID") == real_domain_id(robot_id)
        and scope.get("ROS_AUTOMATIC_DISCOVERY_RANGE") == "LOCALHOST"
    ):
        rmw = scope.get("RMW_IMPLEMENTATION")
        but = f", but export RMW_IMPLEMENTATION={rmw}" if rmw else ""
        _console.print(f"  or pass them --robot {robot_id} instead of exporting{but}")


#: Camera images and depth clouds need this much kernel socket buffer under Cyclone, which sends
#: them in pieces. Ubuntu's own limit is 212992 (``docs/reference/real-robot-middleware.md``).
_CAMERA_RMEM_MAX: Final = 4_194_304


def _warn_about_middleware(
    env: Mapping[str, str], sensors: Sequence[SensorSpec], *, rmem_max: int | None = None
) -> None:
    """Say before a real robot starts what its ROS middleware cannot be trusted with.

    Refuses and changes nothing. ``sensors`` are those of the robot and its deploy scene.
    ``rmem_max`` is the machine's ``net.core.rmem_max``, read when not given.
    """
    from openral_core import SensorModality

    rmw = env.get("RMW_IMPLEMENTATION", "")
    fast_dds = not rmw or "fastrtps" in rmw
    if not fast_dds and "cyclonedds" not in rmw:
        return
    warnings = []
    if fast_dds:
        warnings.append(
            "this real robot runs on Fast DDS. A program that is killed at the wrong moment can "
            "make the others wait for ever, the e-stop programs included. Cyclone DDS does not "
            "have this fault, but needs some settings: see the page. To switch, install it "
            "once:\n"
            "    sudo apt install ros-$ROS_DISTRO-rmw-cyclonedds-cpp\n"
            "  then in EVERY terminal that talks to the robot, before you start anything:\n"
            "    export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp"
        )
    elif env.get(CYCLONEDDS_URI_ENV, "").strip() and (missing := missing_cyclone_settings(env)):
        warnings.append(
            f"your CYCLONEDDS_URI does not set {' and '.join(missing)}. Without "
            "MaxAutoParticipantIndex only 32 ROS programs fit on this computer, and one of the "
            "next may be an e-stop program. Without SPDPInterval a stop pressed after a break of "
            "more than 10 s is heard up to 7 s late. Add to it, inside <Domain>:\n"
            "    <Discovery><MaxAutoParticipantIndex>99</MaxAutoParticipantIndex>"
            "<SPDPInterval>1s</SPDPInterval></Discovery>"
        )
    if rmem_max is None:
        with contextlib.suppress(OSError, ValueError):
            rmem_max = int(Path("/proc/sys/net/core/rmem_max").read_text())
    cameras = {
        SensorModality.RGB,
        SensorModality.DEPTH,
        SensorModality.STEREO,
        SensorModality.IR,
        SensorModality.POINT_CLOUD,
    }
    if (rmem_max or _CAMERA_RMEM_MAX) < _CAMERA_RMEM_MAX and any(
        s.modality in cameras for s in sensors
    ):
        warnings.append(
            ("Cyclone DDS also" if fast_dds else "this deploy has cameras, and Cyclone DDS")
            + f" needs a larger network buffer (net.core.rmem_max is {rmem_max}), or it loses "
            "most depth clouds and large images, and the safety kernel refuses motion that needs "
            "them. Until the next reboot:\n"
            f"    sudo sysctl -w net.core.rmem_max={_CAMERA_RMEM_MAX}"
        )
    for warning in warnings:
        _console.print(f"[yellow]warning:[/yellow] {warning}", soft_wrap=True, highlight=False)
    if warnings:
        _console.print("  more: docs/reference/real-robot-middleware.md", highlight=False)


def _prepare_launch_env(*, hal_mode: str = "sim", robot_id: str = "") -> dict[str, str]:
    """Build the environment for the ``ros2 launch`` subprocess (deploy sim + deploy run).

    Shared by both shelling paths so the wiring stays identical:

    * Export ``OPENRAL_VENV_SITE`` + prepend the venv site / bin so the launch
      parser and every spawned node import ``openral_core`` from the workspace
      venv (the editable ``.pth`` files are processed via ``site.py``).
    * Default the **expandable-segments CUDA allocator**. The
      ``runtime_node`` loads VLA weights (pi05 / molmoact2 …) onto the GPU; on a
      tight 8 GiB card the default allocator fragments and OOMs at the forward
      pass even for an NF4 model that otherwise fits (molmoact2-libero-nf4 peaks
      ~7.6 GiB; without this it dies on a small alloc with ~165 MiB stuck in
      reserved-but-unallocated). ``setdefault`` so an operator override wins.
      The name was renamed across torch releases
      (``PYTORCH_CUDA_ALLOC_CONF`` → ``PYTORCH_ALLOC_CONF`` in 2.9), so the
      spelling is chosen from the installed torch rather than setting both:
      the old name still works on 2.9 but logs a deprecation warning on every
      process start, which is noise on every launch.
    * Clean stale Fast-DDS SHM (``_apply_rmw_default``).
    * **Confine a sim to its own host and DDS domain** (``hal_mode="sim"``,
      ``confine_sim_scope``). A sim graph lives on
      one host; left on the default domain 0 with subnet discovery it joins
      whatever else is on the LAN, which on 2026-09-05 was a live OpenArm
      (#227). A **real robot is confined too** (``confine_real_scope``):
      LOCALHOST + a per-robot domain, because every host that can discover
      the graph can command the arm; spanning machines needs
      ``OPENRAL_ALLOW_NETWORK_ROS=1``.

    Args:
        hal_mode: ``"sim"`` or ``"real"``.
        robot_id: Seeds a real robot's default ``ROS_DOMAIN_ID``.

    Raises:
        ROSConfigError: A real robot on a networked scope without the opt-in.
    """
    env = os.environ.copy()
    _confine_launch_scope(env, hal_mode=hal_mode, robot_id=robot_id)
    venv_site = sysconfig.get_paths()["purelib"]
    env["OPENRAL_VENV_SITE"] = venv_site
    env[GRAPH_ROOT_ENV] = str(repo_root_from(Path(__file__)))
    env[DEPLOY_ROBOT_ENV] = f"{hal_mode}:{robot_id}"
    env.update(_plugin_launch_env())
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{venv_site}{os.pathsep}{existing}" if existing else venv_site
    venv_bin = os.path.dirname(sys.executable)
    existing_path = env.get("PATH", "")
    env["PATH"] = f"{venv_bin}{os.pathsep}{existing_path}" if existing_path else venv_bin
    # Not on Tegra. A Jetson's integrated GPU shares system RAM, so the
    # fragmentation headroom expandable segments buy on an 8 GiB discrete card
    # is moot there — and torch's expandable path queries NVML GPU-fabric info,
    # which the iGPU cannot answer: the first CUDA allocation in the
    # runtime_node raised ``Expected NVML_SUCCESS ==
    # DriverAPI::get()->nvmlDeviceGetGpuFabricInfoV_(...)`` (lab AGX Orin, torch
    # 2.13+cu130, 2026-09-22), 363 s into a policy load, while the identical
    # load in the same venv without the variable succeeded.
    # DGX Spark (GB10, DGX OS) is unified-memory too but is deliberately not
    # excluded: expandable segments are reported to work and help there
    # (vllm-project/vllm#55569; unslothai/unsloth-zoo#1235 carves GB10 out of
    # the same Tegra exclusion). Not verified on our hosts.
    from openral_sim._sidecar_common import (  # reason: defer optional dep
        default_expandable_segments,
    )

    default_expandable_segments(env, var=_alloc_conf_var())
    _apply_rmw_default(env)
    return env


def run_launch_invocation(invocation: LaunchInvocation, *, run_preflight: bool = True) -> int:
    """Write the HAL params YAML, set the venv env, and shell ``ros2 launch``.

    Returns the launch exit code. The shared shelling path used by both
    ``openral deploy sim`` and ``openral deploy run``
    . Exports ``OPENRAL_VENV_SITE`` + prepends the venv bin/PATH so
    the launch parser and spawned nodes import ``openral_core`` from the
    workspace venv (the editable ``.pth`` files are processed via ``site.py``).
    ``run_preflight`` probes the rSkill palette extras.
    """
    holds: list[socket.socket | None] = []
    try:
        return _launch_held(invocation, holds, run_preflight=run_preflight)
    finally:
        for hold in filter(None, holds):  # also of a start that was refused: a prompt lives on
            hold.close()


def _launch_held(
    invocation: LaunchInvocation, holds: list[socket.socket | None], *, run_preflight: bool
) -> int:
    """The body of ``run_launch_invocation``, which closes the ``holds`` that this takes."""
    vram_refused: list[str] = []
    if run_preflight:
        repo_root = repo_root_from(Path(__file__))
        # Same preflight sequence, and order, as ``deploy sim``: overlay
        # check → orphan reap → palette extras → VRAM pair. Runs here too
        # (not sim-only) because a crashed ``deploy run`` leaves orphaned
        # graph processes holding GPU memory + ``/dev/shm/fastrtps_*``
        # lockfiles, surfacing on the next launch as ``Failed init_port
        # fastrtps_port7000`` — real hardware is where a stale HAL matters
        # most.
        try:
            assert_ros2_packages_discoverable(_required_ros2_packages(invocation))
        except ROSConfigError as exc:
            _console.print(f"[red]config error:[/red] {escape(str(exc))}")
            raise typer.Exit(code=1) from exc

        try:
            holds.append(_reap_orphans_with_log(invocation.hal_mode, invocation.robot_id))
        except ROSConfigError as exc:
            _console.print(f"[red]refusing to launch:[/red] {escape(str(exc))}")
            raise typer.Exit(code=1) from exc

        _preflight_palette_deps(
            repo_root=repo_root,
            robot_yaml=Path(invocation.robot_yaml),
        )
        _preflight_preload_rskill(invocation.preload_rskill_id, invocation.preload_rskill_revision)
        # VLA↔reward VRAM pair preflight (deploy run path). No-op
        # unless a reward monitor is active and the GPU budget is readable.
        if invocation.enable_reward_monitor and invocation.reward_monitor_manifest:
            from openral_core import RobotDescription

            vram_refused = _preflight_reward_vram_fit(
                repo_root=repo_root,
                description=RobotDescription.from_yaml(str(invocation.robot_yaml)),
                reward_manifest_path=invocation.reward_monitor_manifest,
                gpu_budget_gb=_detect_gpu_free_vram_gb(),
            )
    hal_params_tmp = tempfile.NamedTemporaryFile(  # noqa: SIM115  # reason: HAL reads after this scope
        mode="w",
        prefix=f"openral-hal-params-{invocation.robot_id}-",
        suffix=".yaml",
        delete=False,
        encoding="utf-8",
    )
    try:
        yaml.safe_dump(
            {"/**": {"ros__parameters": invocation.hal_params}},
            hal_params_tmp,
            sort_keys=False,
        )
        hal_params_tmp.close()
        argv = [
            arg.replace("HAL_PARAMS_FILE_PLACEHOLDER", hal_params_tmp.name)
            for arg in invocation.argv_template
        ] + _vram_refused_launch_args(vram_refused)
        _console.print(f"  hal_params_tmp:{hal_params_tmp.name}")
        _console.print(f"  argv: {shlex.join(argv)}")
        try:
            venv_env = _prepare_launch_env(
                hal_mode=invocation.hal_mode, robot_id=invocation.robot_id
            )
        # A plugin's safety refusal ends the start too, said and not as a traceback.
        except (ROSConfigError, ROSSafetyViolation) as exc:
            _console.print(f"[red]refusing to launch:[/red] {escape(str(exc))}")
            raise typer.Exit(code=1) from exc
        holds.append(_claim_robot_or_exit(invocation))
        _print_ros_scope(venv_env, hal_mode=invocation.hal_mode, robot_id=invocation.robot_id)
        if invocation.hal_mode == "real":
            _warn_about_middleware(venv_env, invocation.sensors)
        # Both directions, one rule: a sim must not start beside a robot and a
        # robot must not start beside a sim (#227). Checked against the scope
        # actually about to be used, so a confined sim sees the empty graph it
        # just confined itself to — which is why it cannot live in the
        # ``run_preflight`` block above, where ``venv_env`` does not exist yet.
        # It is still a preflight check, so it honours the same flag: a caller
        # passing ``run_preflight=False`` means it.
        if run_preflight:
            _assert_graph_unoccupied_or_exit(venv_env, hal_mode=invocation.hal_mode)
        record = _begin_start_record(invocation) if invocation.hal_mode == "real" else None
        if record is not None:
            argv.append(f"start_record_file:={record.path}")
        end_note: Path | None = None
        if invocation.hal_mode == "real":
            from openral_core.start_record import UnplannedEndRecord

            end_note = UnplannedEndRecord(
                invocation.robot_manifest_name, invocation.unit_serial
            ).path
            argv.append(f"unplanned_end_file:={end_note}")
        return _run_launch(
            argv,
            venv_env,
            orphan_guard=invocation.hal_mode != "real",
            start_record=record,
            holds=holds,
            end_note=end_note,
        )
    finally:
        with contextlib.suppress(OSError):
            Path(hal_params_tmp.name).unlink(missing_ok=True)


def _claim_robot_or_exit(invocation: LaunchInvocation) -> socket.socket | None:
    """For a real robot: hold it (``_hold_robot``), and see that no graph of it runs."""
    if invocation.hal_mode != "real":
        return None
    hold = None
    try:
        hold = _hold_robot(invocation.robot_id, invocation.unit_serial)
        _refuse_second_graph_of_robot(invocation.robot_id, invocation.unit_serial)
    except ROSConfigError as exc:
        if hold is not None:
            hold.close()
        _console.print(f"[red]refusing to launch:[/red] {escape(str(exc))}")
        raise typer.Exit(code=1) from exc
    return hold


#: Entry points an installed package adds variables to a deploy's environment with: each is a
#: ``() -> dict[str, str]``, called once per deploy, before anything starts.
_LAUNCH_ENV_GROUP: Final[str] = "openral.launch_env"


#: What a plugin may set. The ROS scope, the import paths and every other ``OPENRAL_*`` setting
#: are the launcher's and the operator's, and were judged before a plugin is asked.
_PLUGIN_ENV_PREFIX: Final[str] = "OPENRAL_PRO_"


#: How long one plugin may take: a licence server that does not answer must not hold a start.
_PLUGIN_TIMEOUT_S: Final[float] = 30.0


def _ask_plugin(ep: importlib.metadata.EntryPoint) -> dict[str, str]:
    """What the plugin ``ep`` returns, or whatever it raises.

    Raises:
        TimeoutError: It did not answer in ``_PLUGIN_TIMEOUT_S``. Its thread is left behind, and
            ends with this process at the latest.
    """
    given: dict[str, str] = {}
    raised: list[BaseException] = []

    def ask() -> None:
        try:
            given.update(ep.load()())
        except BaseException as exc:  # reason: raised again below, in the caller's thread
            raised.append(exc)

    thread = threading.Thread(target=ask, name=f"launch-env-{ep.name}", daemon=True)
    thread.start()
    thread.join(_PLUGIN_TIMEOUT_S)
    late = thread.is_alive()  # looked at first: what it raises just now is not lost
    if raised:
        raise raised[0]
    if late:
        raise TimeoutError(f"no answer in {_PLUGIN_TIMEOUT_S:g} s")
    return given


def _plugin_launch_env() -> dict[str, str]:
    """What the installed ``openral.launch_env`` plugins want every process of the graph to know.

    For a check that belongs to a deploy's start: OpenRAL Pro asks for its licence here, so
    that a robot never has to ask in the middle of a run. A plugin that fails or does not
    answer, or that returns anything but text under ``_PLUGIN_ENV_PREFIX`` names, adds nothing
    and is named; the deploy goes on without it. So is one that returns a name that another
    plugin gave already. A name that is set in this process's environment is replaced, and the
    text says so: a deploy started by a process that was checked itself (a notebook, another
    deploy) inherits that answer, and each deploy is checked at its own start. Where a plugin
    failed, the inherited names that stay are named; an operator may have set them. Only a
    ``ROSSafetyViolation`` from one stops the start.
    """
    added: dict[str, str] = {}
    failed: list[str] = []
    for ep in importlib.metadata.entry_points(group=_LAUNCH_ENV_GROUP):
        try:
            given = _ask_plugin(ep)
            if wrong := [
                name
                for name, value in given.items()
                if not (isinstance(name, str) and isinstance(value, str))
                or not name.startswith(_PLUGIN_ENV_PREFIX)
                or "=" in name
                or "\0" in name + value
            ]:
                raise ROSConfigError(
                    f"refused, it may only set {_PLUGIN_ENV_PREFIX}* to text, not {wrong}"
                )
            if twice := sorted(given.keys() & added.keys()):
                raise ROSConfigError(f"refused, another plugin set: {', '.join(twice)}")
        except ROSSafetyViolation:
            raise
        # reason: a private package must not stop an open deploy, nor end it with sys.exit
        except (Exception, SystemExit) as exc:
            _console.print(
                f"[yellow]warning:[/yellow] {escape(f'{ep.name}: {exc}')}", soft_wrap=True
            )
            failed.append(ep.name)
            continue
        added.update(given)
        if given:
            names = (f"{n} (replaced)" if n in os.environ else n for n in sorted(given))
            _console.print(escape(f"  {ep.name} sets: {', '.join(names)}"), soft_wrap=True)
    kept = [n for n in sorted(os.environ) if n.startswith(_PLUGIN_ENV_PREFIX) and n not in added]
    if failed and kept:
        text = (
            f"{', '.join(kept)}: set where this deploy was started, and still in force. "
            f"{', '.join(failed)} did not check it for this deploy."
        )
        _console.print(f"[yellow]warning:[/yellow] {escape(text)}", soft_wrap=True)
    return added


def _begin_start_record(invocation: LaunchInvocation) -> StartRecord | None:
    """Record how this real deploy starts; ``None`` when that cannot be written.

    Decides whether the reasoner may act on ``--initial-task`` or must first ask an operator
    (``openral_core.start_record``), and says so when it must ask.
    """
    from openral_core.start_record import (
        StartRecord,
        kernel_ended_stopped,
        start_record_path,
        started_by_a_person,
    )

    record = StartRecord(start_record_path(invocation.robot_id, invocation.unit_serial))
    kept = True
    try:
        why = record.begin(
            by_person=started_by_a_person(),
            kernel_stopped=kernel_ended_stopped(
                invocation.robot_manifest_name, invocation.unit_serial
            ),
        )
    except OSError as exc:
        kept, why = False, f"how this run ends cannot be recorded ({exc})"
        if record.is_stale():
            _console.print(
                f"[red]{record.path} is out of date and cannot be changed:[/red] delete it "
                "before you restart this computer, or a later --initial-task may move the "
                "robot without asking."
            )
    if why and invocation.initial_task_prompt:
        _console.print(
            f"[yellow]--initial-task waits for an operator:[/yellow] {why}. The robot will ask, "
            'and moves once it is told "continue" (openral prompt, or the dashboard).'
        )
    return record if kept else None


def _assert_graph_unoccupied_or_exit(env: dict[str, str], *, hal_mode: str) -> None:
    """Refuse the launch when another robot is already on this ROS graph.

    Thin CLI wrapper: the rule and its wording live in
    ``openral_cli._dds_scope``; this turns the typed refusal into the exit
    code the operator sees. Kept out of ``run_preflight`` on purpose — it has to
    run against ``venv_env``, the scope actually about to be used, which does
    not exist until ``_prepare_launch_env`` has confined it.
    """
    from openral_cli._dds_scope import assert_graph_unoccupied  # reason: deferred

    try:
        assert_graph_unoccupied(env, hal_mode=hal_mode)
    except ROSConfigError as exc:
        _console.print(f"[red]refusing to launch:[/red] {escape(str(exc))}")
        raise typer.Exit(code=1) from exc


def _with_runtime_overrides(
    deploy_scene: DeployScene | None, overrides: dict[str, object]
) -> DeployScene:
    """``deploy_scene`` with ``--runtime key=value`` applied to its ``runtime`` block.

    The scene file is never edited; the merged block is re-validated whole, so an
    override cannot produce a posture the schema refuses (e.g. ``object_tracking=tracking``
    without ``grounding_wait_s``).

    Raises:
        ROSConfigError: No scene to override, or the merged runtime does not validate.

    Example:
        >>> from openral_core import DeployScene
        >>> scene = DeployScene.from_yaml("scenes/deploy/isaac_leisaac_pick_orange.yaml")
        >>> rt = _with_runtime_overrides(
        ...     scene, {"object_tracking": "off", "grounding_wait_s": 8}
        ... ).runtime
        >>> rt.object_tracking, rt.grounding_wait_s
        ('off', 8.0)
    """
    from openral_core import DeployRuntime
    from pydantic import ValidationError

    if deploy_scene is None:
        raise ROSConfigError("--runtime needs a --config DeployScene to override.")
    base = deploy_scene.runtime.model_dump() if deploy_scene.runtime is not None else {}
    try:
        runtime = DeployRuntime.model_validate({**base, **overrides})
    except ValidationError as exc:
        raise ROSConfigError(f"--runtime overrides do not validate: {exc}") from exc
    return deploy_scene.model_copy(update={"runtime": runtime})


def _parse_hal_overrides(raw: list[str] | None) -> dict[str, object]:
    """Parse ``--hal key=value`` flags into a typed override dict.

    Accepts bool / int / float / string. JSON-encoded values are tried
    first so ``--hal cameras='["top"]'`` works.
    """
    out: dict[str, object] = {}
    for entry in raw or []:
        if "=" not in entry:
            raise ROSConfigError(f"--hal {entry!r} is malformed; expected ``key=value``.")
        key, value = entry.split("=", 1)
        key = key.strip()
        value = value.strip()
        try:
            out[key] = json.loads(value)
        except json.JSONDecodeError:
            out[key] = value
    return out


def _ros2_pkg_prefix(pkg: str) -> str | None:
    """Return the install prefix for ``pkg`` per ``ros2 pkg prefix``, or None.

    Uses ``ros2 pkg prefix`` because it is the same lookup ``ros2 launch``
    performs internally. A package is "discoverable" iff this exits 0
    and prints a path.
    """
    try:
        completed = subprocess.run(
            ["ros2", "pkg", "prefix", pkg],
            check=False,
            capture_output=True,
            text=True,
            timeout=10,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if completed.returncode != 0:
        return None
    out = completed.stdout.strip()
    return out or None


#: Whoever ends a graph ends its driver, which then lets go of the robot.
_SUPPORT_FIRST: Final = "support the arm and its load first (they may drop)"


def _or_kill(pid: int, uid: int | None = None) -> str:
    """``", or `kill -INT <pid>`"`` where ``pid`` certainly is an ``openral deploy``, else ``""``.

    ``uid``: whose graph names it. A process can say anything of its owner; a deploy and its
    graph have one user.
    """
    try:
        ours = pid > 0 and uid in (None, os.stat(f"/proc/{pid}").st_uid)
    except OSError:
        return ""
    return f", or `kill -INT {pid}`" if ours and _is_deploy_command(pid) else ""


def _way_out(pid: int) -> str:
    """Ends a refusal because of deploy ``pid`` (0: not one that can be signalled from here)."""
    return (
        f"Nothing was stopped. If it is this robot's, end that deploy first: {_SUPPORT_FIRST}, "
        f"then Ctrl-C where it runs{_or_kill(pid)}. To run a second robot on this computer, give "
        "it a ROS domain of its own: set another ROS_DOMAIN_ID in its terminal, at least 2 away."
    )


def _hold_ros_domain(env: Mapping[str, str]) -> socket.socket | None:
    """Keep every other ``openral deploy`` off this host's ROS domain while the result is open.

    Two deploys started together both found no graph, and both started one. The hold is an
    abstract unix socket: the kernel gives it to one process at a time, whoever its user or
    checkout, and takes it back when that process ends in any way. Like the graph itself it is
    one per network namespace. ``None`` where there are none (not Linux).

    Raises:
        ROSConfigError: Another deploy holds the domain; its pid is named.
    """
    if sys.platform != "linux":
        return None
    domain = ros_domain(env)
    address = f"\0openral-deploy-domain-{domain}"
    hold = socket.socket(socket.AF_UNIX)
    try:
        hold.bind(address)
        hold.listen(1)  # so that a refused deploy can ask whose it is
    except OSError as exc:
        hold.close()
        if exc.errno != errno.EADDRINUSE:
            raise ROSConfigError(
                f"cannot keep other deploys off ROS domain {domain}: {exc}. Nothing was started."
            ) from exc
        who, pid = "unknown", 0
        with contextlib.suppress(OSError), socket.socket(socket.AF_UNIX) as asking:
            asking.setblocking(False)
            asking.connect(address)
            peer = asking.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, struct.calcsize("3i"))
            pid = struct.unpack("3i", peer)[0]
            who = str(pid or "in another container")
        raise ROSConfigError(
            f"another `openral deploy` starts or runs on ROS domain {domain} (its pid: {who}). "
            f"{_way_out(pid)}"
        ) from exc
    return hold


def _hold_robot(robot_id: str, serial: str | None) -> socket.socket | None:
    """Keep every other ``openral deploy run`` of this robot off this host, on any ROS domain.

    ``_refuse_second_graph_of_robot`` sees only a graph that runs. Two deploys of one robot
    started together on two domains both saw none. This is a hold like ``_hold_ros_domain``'s,
    named by robot and serial. A robot without a serial may be any of its model
    (``_refuse_second_graph_of_robot``'s rule), so the names are compared once this one is held:
    of two deploys at least one then sees the other.

    Raises:
        ROSConfigError: Another deploy holds this robot.
    """
    if sys.platform != "linux":
        return None

    def name(text: str) -> str:
        return hashlib.sha256(text.encode()).hexdigest()[:24]  # a socket's name has 107 bytes

    of_model = f"openral-deploy-robot-{name(robot_id)}-"
    mine = of_model + (name(serial) if serial else "any")
    refusal = (
        f"another `openral deploy` starts or runs this robot ({robot_id}, serial {serial}), "
        "perhaps on another ROS domain. Nothing was stopped. Two must not drive one robot: "
        f"end that deploy first: {_SUPPORT_FIRST}, then Ctrl-C where it runs. If it is a second "
        "robot of the same model, give each its own serial (OPENRAL_UNIT_SERIAL)."
    )
    hold = socket.socket(socket.AF_UNIX)
    try:
        hold.bind(f"\0{mine}")
        rows = Path("/proc/net/unix").read_text(errors="replace").splitlines()
    except OSError as exc:
        hold.close()
        if exc.errno == errno.EADDRINUSE:
            raise ROSConfigError(refusal) from exc
        raise ROSConfigError(
            f"cannot keep other deploys off this robot: {exc}. Nothing was started."
        ) from exc
    held = {row.rpartition("@")[2] for row in rows if f" @{of_model}" in row} - {mine}
    if held and (not serial or f"{of_model}any" in held):
        hold.close()
        raise ROSConfigError(refusal)
    return hold


def _reap_orphans_with_log(hal_mode: str = "sim", robot_id: str = "") -> socket.socket | None:
    """Kill orphan openral-graph processes and log the count; return ``_hold_ros_domain``'s hold.

    The hold is taken first, and is for ``_run_launch`` to release.

    Reap orphan graph processes from a prior crashed/Ctrl-C'd run.
    Without this, a stale HAL still holds the robocasa MJCF env +
    ``/dev/shm/fastrtps_*`` lockfiles, and the new launch surfaces
    as ``[RTPS_TRANSPORT_SHM Error] Failed init_port
    fastrtps_port7000`` on the safety_kernel, slam_toolbox,
    prompt_router, etc.

    Raises:
        ROSConfigError: Another deploy holds this ROS domain or runs this graph, or a leftover
            safety process did not end (``_stop_leftover_graph``).
    """
    # Only what `_graph_identity` reads (domain + checkout): `_prepare_launch_env` also
    # purges the DDS SHM and prints DDS_TRANSPORT_READY_MARKER, which must come once,
    # after this reap (#421 review).
    env = os.environ.copy()
    _confine_launch_scope(env, hal_mode=hal_mode, robot_id=robot_id)
    env[GRAPH_ROOT_ENV] = str(repo_root_from(Path(__file__)))
    hold = _hold_ros_domain(env)
    try:
        _sweep_with_log(env)
    except BaseException:  # reason: re-raised; a prompt lives on, and would keep the domain
        if hold is not None:
            hold.close()
        raise
    return hold


def _sweep_with_log(env: Mapping[str, str]) -> None:
    """``_stop_leftover_graph``, unless ``OPENRAL_SKIP_ORPHAN_REAP=1``; says what it ended."""
    if os.environ.get("OPENRAL_SKIP_ORPHAN_REAP") == "1":
        # Parallel workers (``tools/ceiling_battery.sh``) share a host and an
        # argv signature, so this sweep cannot tell a concurrent sibling from a
        # crash leftover — worker B's startup reap kills worker A's live graph.
        # The battery has exported this since it went parallel and the docs
        # describe it as load-bearing, but nothing read it until now, which is
        # why worker 1 "never got its action server" and idled 626 s to its
        # timeout. Opting out means opting into a teardown-side sweep that CAN
        # tell siblings apart: `_reap_domain` in ``tools/_ceiling_probe.py``,
        # scoped by ``ROS_DOMAIN_ID``.
        _console.print("[yellow]orphan reap skipped (OPENRAL_SKIP_ORPHAN_REAP=1)[/yellow]")
        return
    killed = _stop_leftover_graph(env)
    if killed:
        _console.print(
            f"[yellow]reaped {killed} orphan openral-graph process(es) from a prior run[/yellow]"
        )


# Argv substrings that identify a process as belonging to the openral
# deploy graph. Each entry must be specific enough that a coincidental
# unrelated invocation never matches — the reaper additionally scopes to
# the calling user's PIDs (the ``st_uid`` guard) so a shared host is safe.
#: A needle is either a substring, or a tuple of substrings that must ALL be
#: present (logical AND) — needed when the distinguishing evidence is split
#: across a cmdline, e.g. an executable path before ``--ros-args`` and the node
#: remap after it.
_ORPHAN_GRAPH_NEEDLES: tuple[str | tuple[str, ...], ...] = (
    "deploy_e2e.launch.py",
    "openral_rskill_ros/runtime_node",
    "openral_rskill_ros/rskill_runner_node",
    # Both of colcon's layouts and any folder name: with only `install/lib/...` a driver in
    # another one stayed, and held its arm up, while its kernel was ended.
    "/lib/openral_hal_node/",
    "openral_hal_node/lifecycle_node.py",
    "openral_reasoner_ros/reasoner_node.py",
    "openral_prompt_router/prompt_router_node.py",
    "openral_safety_kernel/safety_kernel_node",
    # An old watchdog or E-stop node beside the new graph's: two of one name, one of them stale.
    "openral_safety_watchdog/deadman_watchdog_node.py",
    "openral_safety_watchdog/hardware_estop_node.py",
    "openral_human_estop/forwarder_node.py",
    # A surviving recorder would stamp the next run's records with this run's identity.
    "openral_compliance/recorder_node.py",
    "openral dashboard",
    "async_slam_toolbox_node",
    # Nav2 sub-nodes spawned by openral_nav2_bringup's
    # IncludeLaunchDescription. The upstream binaries live under
    # ``/opt/ros/<distro>/lib/nav2_*``; matching the path keeps the
    # predicate specific (won't catch unrelated ``nav2_*`` python
    # imports). Without these, a previously-crashed Nav2 graph leaves
    # zombie controller_server / planner_server / collision_monitor /
    # bt_navigator / opennav_docking processes alive, and the next
    # ``openral deploy sim`` hangs in ``Configuring controller_server``
    # while multiple lifecycle_managers fight over the same nodes.
    "/lib/nav2_controller/",
    "/lib/nav2_smoother/",
    "/lib/nav2_planner/",
    "/lib/nav2_route/",
    "/lib/nav2_behaviors/",
    "/lib/nav2_bt_navigator/",
    "/lib/nav2_waypoint_follower/",
    "/lib/nav2_velocity_smoother/",
    "/lib/nav2_collision_monitor/",
    "/lib/opennav_docking/",
    "/lib/nav2_lifecycle_manager/",
    # TF chain spawned by ``deploy_e2e.launch.py``. A `static_transform_publisher`
    # orphaned before the URDF mount-z was zeroed kept publishing stale
    # `base_link → panda_link0 z=0.4` on TRANSIENT_LOCAL `/tf_static`; tf2
    # picks non-deterministically among same-name static frames, so the next
    # launch's `z=0.0` publisher couldn't override it (rldx-rc365 "arm
    # reaches 40cm high" bug). Reaping the renamed static publisher
    # (`static_<base>_to_<root>`) + `robot_state_publisher` closes the hole.
    #
    # TUPLES — every element required — because the executable path alone
    # isn't ours: `zed_wrapper` runs the same `robot_state_publisher` binary
    # for its own `zed_state_publisher`; reaping it broke ZED's optical
    # frames and silently emptied `octomap_server` (observed on hardware
    # 2026-09-07). Pairing executable + node name scopes the sweep to our TF chain.
    ("/lib/tf2_ros/static_transform_publisher", "__node:=static_"),
    (
        "/lib/robot_state_publisher/robot_state_publisher",
        "__node:=robot_state_publisher",
    ),
    # rldx out-of-process sidecar (ADR auto-spawn). It runs in its OWN
    # session (``start_new_session=True`` in ``openral_sim.policies.rldx``)
    # so the launch group's SIGINT never reaches it; if the runtime node
    # dies before its adapter ``close()`` runs, the sidecar keeps the
    # GR00T/RLDX weights resident and starves the GPU (~6.5 GiB) of the
    # next run. The cache dir is openral-specific, so this is unambiguous.
    "/.cache/openral/rldx-sidecar/",
    # Perception / critic graph nodes spawned by ``deploy_e2e.launch.py``. These
    # were absent from the sweep, so under a heavy graph whose graceful
    # shutdown doesn't finish within ``grace_s`` they orphaned (the reward
    # monitor holds the sidecar; the detector holds its model). Scoped to the
    # in-tree node entry points so we never touch an unrelated process.
    "openral_perception_ros/reward_monitor_node.py",
    "openral_perception_ros/ros_image_detector_node.py",
    "openral_reasoner_ros/critic_producer_node.py",
    # World-voxel nodes. These were the ONE graph member missing from the set,
    # and `ros2 launch` starts them in their own session, so neither this sweep
    # nor a caller's ``killpg`` reached them: every run leaked an
    # ``octomap_server_node`` + ``octomap_voxel_bridge`` pair that kept holding
    # ``/dev/shm/fastrtps_*`` and its ``fastrtps_port<N>_el`` lock file. The
    # next run on that domain then failed ``open_and_lock_file``, its policy
    # was handed 0 chunks, and it scored as an ordinary non-completion. 46 such
    # orphans, oldest 23.7 h, were found on a dev laptop on 2026-09-10 — every one
    # octomap, nothing else, which is what a single missing needle looks like.
    # The bridge is our own package binary, so the path alone is unambiguous.
    # ``octomap_server_node`` is upstream and shared — the same ZED lesson as
    # the TF publishers above — so it is scoped by our node name.
    "openral_octomap_bridge/octomap_voxel_bridge",
    ("/lib/octomap_server/octomap_server_node", "__node:=openral_octomap_server"),
)


#: The nodes that can stop the robot. Ended last, once no driver of this graph is left.
_STOP_SOURCE_NEEDLES: tuple[str, ...] = (
    "openral_safety_kernel/safety_kernel_node",
    "openral_safety_watchdog/deadman_watchdog_node.py",
    "openral_safety_watchdog/hardware_estop_node.py",
    "openral_human_estop/forwarder_node.py",
)
#: The node that runs the policy, in this version and in older ones.
_POLICY_NODES: Final = ("openral_rskill_ros/runtime_node", "openral_rskill_ros/rskill_runner_node")
#: How long the policy of an old deploy may take to end before a refused start reports it.
_POLICY_ENDS_S: Final[float] = 10.0
#: How long a killed process may take to be gone.
_KILLED_GONE_S: Final[float] = 2.0
#: How long a process that just started may show no environment yet.
_ENVIRON_THERE_S: Final[float] = 0.1


def _cmdline_is_openral_graph_process(cmdline: str) -> bool:
    """Return True when ``cmdline`` matches an openral deploy-graph process.

    Pure predicate over a space-joined ``/proc/<pid>/cmdline`` string so
    the needle set (``_ORPHAN_GRAPH_NEEDLES``) is unit-testable
    without spawning real processes.

    A tuple needle matches only when EVERY element is present, which is how
    the shared-executable cases (``robot_state_publisher``,
    ``static_transform_publisher``) stay scoped to this launch's own nodes
    instead of any co-running stack's.
    """
    return any(
        all(part in cmdline for part in needle) if isinstance(needle, tuple) else needle in cmdline
        for needle in _ORPHAN_GRAPH_NEEDLES
    )


#: Set on every launch env (``_prepare_launch_env``): the checkout a deploy graph runs from.
#: The orphan sweep reaps only processes carrying this CLI's value (and its domain).
GRAPH_ROOT_ENV: Final[str] = "OPENRAL_DEPLOY_GRAPH_ROOT"


#: Set by ``_run_launch`` on its launch's environment: ``<pid>:<start time>:<launch tag>`` of the
#: CLI. While that process runs this launch (``_holds_launch``), no other deploy takes the graph
#: for a crashed one's leftover.
DEPLOY_OWNER_ENV: Final[str] = "OPENRAL_DEPLOY_OWNER"


#: Set on every launch env (``_prepare_launch_env``): ``<hal mode>:<robot id>``, so that a
#: leftover without its launch and HAL still says whose it is.
DEPLOY_ROBOT_ENV: Final[str] = "OPENRAL_DEPLOY_ROBOT"


def _graph_identity(env: Mapping[str, str]) -> tuple[str, str]:
    """``(ROS_DOMAIN_ID, checkout)`` a graph launched with ``env`` runs under."""
    root = env.get(GRAPH_ROOT_ENV) or str(repo_root_from(Path(__file__)))
    return ros_domain(env), root


def _read_environ(entry: Path) -> dict[str, str] | None:
    """The environment ``/proc/<pid>`` started with; ``None`` if unreadable.

    For a moment after a program started, Linux shows its command line and an empty environment
    (1 of 200 looks, measured). Looked at once, it would pass for another graph's. One that
    stays empty tells nothing.
    """
    give_up = time.monotonic() + _ENVIRON_THERE_S
    try:
        while not (raw := (entry / "environ").read_bytes()):
            if time.monotonic() > give_up:
                return None
            time.sleep(0.001)
    except (FileNotFoundError, PermissionError, ProcessLookupError):
        return None
    return dict(kv.split("=", 1) for kv in raw.decode(errors="replace").split("\x00") if "=" in kv)


def _proc_identity(entry: Path) -> tuple[str, str | None] | None:
    """``(ROS_DOMAIN_ID, checkout tag)`` of ``/proc/<pid>``; ``None`` if unreadable."""
    env = _read_environ(entry)
    return None if env is None else (ros_domain(env), env.get(GRAPH_ROOT_ENV))


def _is_stop_source(argv: Sequence[str]) -> bool:
    """Whether ``argv`` is of a node that can stop the robot (``_STOP_SOURCE_NEEDLES``)."""
    return any(n in " ".join(argv) for n in _STOP_SOURCE_NEEDLES)


def _kill_orphan_openral_graph_processes(
    env: Mapping[str, str] | None = None,
    *,
    before_start: bool = False,
    robots: frozenset[str] | None = None,
) -> int:
    """SIGKILL orphaned openral-graph processes from a prior ``openral deploy sim``.

    A graceful ``Ctrl-C`` doesn't always propagate through ``ros2
    launch`` to every child — under load, the launch dispatcher
    exits before the HAL has finished tearing down its in-process
    robocasa env, and the HAL python process keeps running. On the
    next ``openral deploy sim``:

    * the prior dashboard still holds ``127.0.0.1:4318`` →
      ``[Errno 98] address already in use`` on the new dashboard;
    * the prior HAL still holds ``/dev/shm/fastrtps_*`` lockfiles →
      ``[RTPS_TRANSPORT_SHM Error] Failed init_port fastrtps_port7000``
      on the new safety_kernel/slam_toolbox/prompt_router;
    * the prior HAL still holds the MJCF env handle → the new HAL's
      configure step hangs waiting for the robocasa loader.

    Match orphans by argv signature so we never reach into other
    users' processes or unrelated python invocations, and only on this graph's own
    ``ROS_DOMAIN_ID`` and checkout (``GRAPH_ROOT_ENV``, read from each candidate's
    ``/proc/<pid>/environ``; ``env`` is the launch env, default the CLI's own): another
    session's graph on the same host, on another domain or from another worktree, is
    never touched (#418 Spark, 2026-10-17). A process without the tag is not ours. Best-effort:
    SIGKILL failures (permission denied, race) are silently
    skipped. Returns the count of processes killed for logging. A process that another running
    ``openral deploy`` started (``_live_owner``) is never ended.

    The safety kernel and the other nodes that can stop the robot (``_STOP_SOURCE_NEEDLES``) go
    last, once everything else is gone. While anything else of this graph is still there, or a
    robot driver that is not known to be of another graph, they stay. Beside such a driver
    (``_kept_for``) the graph's HAL stays too: on a ros2_control robot it is the HAL that makes a
    stop of an E-stop message.

    ``robots``: ``_robots`` of the graph from before a part of it was ended; default: as it is now.

    Raises:
        ROSConfigError: They had to stay and ``before_start`` is set: a new deploy must not
            start beside them. The check for ``/joint_states`` misses a driver that hangs.
    """
    killed, stays = _end_graph(env, robots)
    if stays and before_start:
        raise ROSConfigError(stays)
    _say(stays)
    return killed


def _end_graph(
    env: Mapping[str, str] | None, robots: frozenset[str] | None = None
) -> tuple[int, str]:
    """``_kill_orphan_openral_graph_processes``: how many it ended, and why the rest stays."""
    identity = _graph_identity(os.environ if env is None else env)
    robots = _robots(identity) if robots is None else robots

    def is_other(argv: Sequence[str]) -> bool:
        return _cmdline_is_openral_graph_process(" ".join(argv)) and not _is_stop_source(argv)

    def ours(matches: Callable[[Sequence[str]], bool]) -> list[int]:
        found = _graph_pids(matches, identity)
        return [pid for pid in found if not _live_owner(Path(f"/proc/{pid}"))]

    # Only the ones there now: a deploy that starts meanwhile keeps its own.
    old_sources = ours(_is_stop_source)
    others = ours(is_other)
    real = _may_be_real([*old_sources, *others])
    # The policy first, at once. A real robot's HAL waits until it is known whether another
    # driver stays.
    hals = _graph_pids(_is_driver, identity) if real else {}
    killed = _sigkill(pid for pid in others if pid not in hals)
    left = _kept_for(identity, [*old_sources, *others], robots, real=real)
    if left:
        return killed, _stay(left, identity, stopped=True)
    killed += _sigkill(pid for pid in others if pid in hals)
    if not old_sources:
        return killed, ""
    give_up = time.monotonic() + _KILLED_GONE_S
    while left := {**_graph_pids(is_other, identity), **_drivers(identity, robots, real=real)}:
        if time.monotonic() > give_up:
            break
        time.sleep(0.02)
    sources = sorted(set(old_sources) & _graph_pids(_is_stop_source, identity).keys())
    if left and sources:
        return killed, _stay(left, identity, stopped=True)
    if sources and real:
        # Before it is done: whoever drives the robot unseen loses this E-stop now.
        outside = "" if _in_initial_pid_namespace() else "outside this container or "
        arms = _graph_pids(
            lambda a: _program(a).endswith(_ARMS_DRIVER), identity, or_unknown=True, any_user=True
        )
        found = (
            "these keep the arms powered, and OpenRAL's E-stop does not reach them until the next "
            "deploy runs:\n" + "".join(f"  {text}\n" for text in arms.values()) + "Use"
            if arms
            else "no driver of the robot was found running. If one runs "
            f"{outside}under a name that OpenRAL does not know, OpenRAL's E-stop does not reach "
            "it until the next deploy runs: use"
        )
        _say(
            "ending the safety kernel and E-stop nodes of an old deploy "
            f"(pid {', '.join(map(str, sources))}): {found} the robot's own stop.",
            style="yellow",
        )
    return killed + _sigkill(sources), ""


def _say(text: str, *, style: str = "red") -> None:
    """Print ``text``, if any, in a clean-up, which must go on when nobody can read it any more.

    A closed terminal is an ``OSError``; of a closed pipe (``| tee``) rich makes ``SystemExit``.
    Then stderr gets it, which may still be the terminal. No line is cut: some are to be typed.
    """
    for console in (_console, Console(stderr=True, soft_wrap=True)) if text else ():
        with contextlib.suppress(OSError, SystemExit):
            console.print(text, style=style, markup=False)
            return


def _may_be_real(pids: Iterable[int]) -> bool:
    """Whether one of the graph processes ``pids`` runs and does not say that it is simulated.

    One that has just ended says nothing, and made a simulation count as a robot.
    """
    for pid in pids:
        mode = (_environ(pid) or {}).get(DEPLOY_ROBOT_ENV, "")
        with contextlib.suppress(OSError):  # gone
            if not mode.startswith("sim:") and _cmdline(Path(f"/proc/{pid}"))[1]:
                return True
    return False


def _robots(identity: tuple[str, str]) -> frozenset[str]:
    """The robots that the graph ``identity`` names, by HAL node name.

    Its kernel may name none, so ask before the HAL is ended.
    """
    found = map(_graph_process, _graph_pids(_is_graph_node, identity))
    return frozenset(p.whose[0] for p in found if p is not None) - {""}


def _drivers(identity: tuple[str, str], robots: frozenset[str], *, real: bool) -> dict[int, str]:
    """The drivers that may drive the robot of the graph ``identity``, its own included.

    ``real``: also those of other users, except a simulation or one that names another robot than
    ``robots``, those of the graph.
    """
    drivers = _graph_pids(_is_driver, identity, or_unknown=True)
    if not real:
        return drivers
    for pid, text in _graph_pids(_is_driver, identity, or_unknown=True, any_user=True).items():
        if pid in drivers or (process := _graph_process(pid)) is None:
            continue
        # Another user's environment cannot be read, but the launch that started it says it. No
        # other process does: a script may start the drivers of two robots.
        launch = _launch_above(pid) if process.env is None else None
        robot = process.whose[0] or (launch.whose[0] if launch else "")
        sim = process.sim or bool(launch and launch.sim)
        if not sim and not (robot and robots and robot not in robots):
            drivers[pid] = text
    return drivers


def _launch_above(pid: int) -> _GraphProcess | None:
    """The launch of a deploy graph that ``pid`` descends from."""
    while (stat := _stat(pid)) is not None and stat[0] > 0:
        pid = stat[0]
        if (process := _graph_process(pid)) is not None and process.launch:
            return process
    return None


def _is_graph_node(argv: Sequence[str]) -> bool:
    return _cmdline_is_openral_graph_process(" ".join(argv))


def _kept_for(
    identity: tuple[str, str], ending: Iterable[int], robots: frozenset[str], *, real: bool
) -> dict[int, str]:
    """The drivers for which an old graph stays: ending the processes ``ending`` leaves them.

    Empty once ``ending`` has no node any more that can stop the robot, and no real robot's HAL:
    nothing that such a driver could lose. A driver that is just ending gets a moment.
    """
    ending = set(ending)
    give_up = time.monotonic() + _KILLED_GONE_S
    while (
        ending
        & _graph_pids(
            lambda argv: _is_stop_source(argv) or (real and _is_driver(argv)), identity
        ).keys()
    ):
        left = {pid: text for pid, text in _drivers(identity, robots, real=real).items()
                if pid not in ending}  # fmt: skip
        if not left or time.monotonic() > give_up:
            return left
        time.sleep(0.02)
    return {}


def _is_policy(argv: Sequence[str]) -> bool:
    return any(program.endswith(_POLICY_NODES) for program in _debugged_args(argv)[0][:1])


def _is_navigation(argv: Sequence[str]) -> bool:
    """Nav2, or the relay that passes on what a platform's own navigation commands."""
    of_it = ("/nav2_", "/opennav_docking/", "/twist_to_action_relay_node")
    return any(part in program for program in _program_args(argv)[0][:1] for part in of_it)


def _stay(
    left: Mapping[int, str],
    identity: tuple[str, str],
    *,
    stopped: bool,
    policy: Mapping[int, int] | None = None,
) -> str:
    """Why what can stop the robot stays, and what a person does about it.

    ``left``: the processes that it stays for. ``stopped``: whether others were ended already.
    ``policy``: the policy nodes that alone were asked to end, with their start times.
    """
    policy = policy or {}
    going = [pid for pid, start in policy.items() if _same(pid, start)]
    nothing = "nothing else was stopped" if policy else "nothing was stopped"
    ended = ""
    if going:
        ended = (
            f"The policy of the old deploy (pid {_pids(going)}) got SIGINT and still runs: it may "
            f"still move the robot. To end it: kill -9 {_pids(going)}\n"
        )
    elif policy:
        ended = (
            f"The policy of the old deploy (pid {_pids(policy)}) was ended. The robot may still "
            "hold a pose under power.\n"
        )
    drives_on = {} if stopped else _graph_pids(_is_navigation, identity)
    if drives_on:
        ended += (
            f"The navigation of the old deploy (pid {_pids(drives_on)}) still runs: it may drive "
            "the robot on to its goal.\n"
        )
    launches = _graph_pids(lambda a: "deploy_e2e.launch.py" in " ".join(a), identity)
    hals = _graph_pids(lambda a: _is_driver(a) and _is_graph_node(a), identity)
    sources = _graph_pids(_is_stop_source, identity)
    if sources:
        reach = "may not reach them" if stopped or not hals else "may still reach them"
        reach += "" if stopped else f": {nothing}"
        who = "the safety kernel and E-stop nodes of an old deploy stay"
    else:
        reach = "does not work: its nodes are gone" + ("" if stopped else f"; {nothing}")
        who = "the driver of an old deploy stays"
    last = f"kill -9 {_pids({*sources, *launches, *hals})}"
    return (
        f"{who}, because these processes are still running and may drive the robot:\n"
        + "".join(f"  {text}\n" for _, text in sorted(left.items()))
        + ended
        + f"The E-stop of OpenRAL {reach}. Use the robot's own stop. Support the "
        "robot before you end one of them, it can fall. End a driver that you started "
        "yourself, too: the deploy does not start beside it. Only if none of them is of this "
        "robot, end the old deploy instead:\n"
        f"  {_end_by_hand(launches, hals, last)}\n"
        "Then start the deploy again."
    )


def _pids(pids: Iterable[int]) -> str:
    return " ".join(map(str, sorted(pids)))


def _end_by_hand(launches: Iterable[int], drivers: Iterable[int], last: str) -> str:
    """What to type to end an old graph as a new deploy does (``_stop_leftover_graph``).

    The safety kernel gets no SIGINT, which it records as a normal end, and the next start would
    be free. So the launch, which would pass one on, is halted before the ``drivers`` get theirs.
    ``last`` ends the rest once they are gone, and one that does not end. ``ps -L`` shows each
    thread: a driver can go on in one after its main thread, and so its process, is <defunct>.
    """
    if not drivers:
        return last
    halt = f"kill -STOP {_pids(launches)}; " if launches else ""
    return (
        f"{halt}kill -INT {_pids(drivers)}\nand once "
        f"`ps -L -o pid,stat,args -p {_pids(drivers).replace(' ', ',')}` shows no line, or only "
        "<defunct> ones (if not after 15 s, use the robot's hardware stop first):\n"
        f"  {last}"
    )


def _program_args(argv: Sequence[str]) -> tuple[list[str], bool]:
    """The program ``argv`` runs with its arguments, and whether Python runs it as a module.

    Python itself is left out. A module may run another program (``debugpy``): its arguments say
    which. Nothing at all for ``python -c``, whose words are no program.

    Example:
        >>> _program_args(["/usr/bin/python3", "-u", "/x/node.py", "--ros-args"])
        (['/x/node.py', '--ros-args'], False)
        >>> _program_args(["python3", "-X", "dev", "-um", "debugpy", "/x/node.py"])
        (['debugpy', '/x/node.py'], True)
        >>> _program_args(["python3", "-c", "print()", "/x/node.py"])
        ([], False)
    """
    args = list(argv)
    if not args or not re.fullmatch(r"python[\d.]*", Path(args[0]).name):
        return args, False
    at = 1
    while at < len(args) and args[at].startswith("-"):
        if given := re.fullmatch(r"-[bBdEiIOPqsSuvx]*([cm])(.*)", args[at], re.DOTALL):
            module = given[1] == "m"
            return ([given[2]] * bool(given[2]) + args[at + 1 :] if module else []), module
        at += 2 if args[at] in ("-W", "-X", "--check-hash-based-pycs") else 1
    return args[at:], False


def _debugged_args(argv: Sequence[str]) -> tuple[list[str], bool]:
    """``_program_args``, of the program that a debugger in ``argv`` runs.

    Example:
        >>> _debugged_args(["python3", "-m", "pdb", "-c", "c", "-m", "a.b", "x"])
        (['a.b', 'x'], True)
    """
    args, module = _program_args(argv)
    # Ubuntu's valgrind goes on as valgrind.bin.
    values = _RUN_ANOTHER.get(Path(args[0]).name.removesuffix(".bin")) if args else None
    if values is None:
        return args, module
    at = 1
    while args[at:] and args[at].startswith("-") and args[at] != "-m":
        with_value = args[at] in values or args[at].startswith("--configure-")
        at += 2 if with_value else 1
    if args[at : at + 1] == ["-m"]:
        return args[at + 1 :], True
    return _debugged_args(args[at:])


def _program(argv: Sequence[str]) -> str:
    """The program that ``argv`` runs: a path, or a module's name after ``python -m``.

    Nothing for ``python -c``, whose words are no program.

    Example:
        >>> _program(["/usr/bin/python3", "-u", "/x/node.py", "--ros-args"])
        '/x/node.py'
        >>> _program(["python3", "-X", "dev", "-um", "pytest", "/x/node.py"])
        'pytest'
        >>> _program(["vim", "/x/node.py"])
        'vim'
        >>> _program(["python3", "-c", "print()", "/x/node.py"])
        ''
    """
    return "".join(_program_args(argv)[0][:1])


#: Vendors' drivers that go on by themselves (``ur_ros2_control_node``, too): the end of a
#: program's name.
_VENDOR_DRIVERS: Final = ("ros2_control_node",)
#: ALOHA's arms need this one before each deploy, and drop when it ends. So a clean-up says that
#: it goes on, but does not wait for its end.
_ARMS_DRIVER: Final = "xs_sdk"
#: Programs that run another one in their own process, and their options that take the next
#: argument as the value (debugpy also ``--configure-*``).
_RUN_ANOTHER: Final[Mapping[str, tuple[str, ...]]] = {
    "debugpy": (
        "--listen", "--connect", "--log-to", "--adapter-access-token", "--parent-session-pid", "-c",
    ),
    "pdb": ("-c", "--command"),
    "cProfile": ("-o", "--outfile", "-s", "--sort"),
    "valgrind": (),
}  # fmt: skip


def _is_driver(argv: Sequence[str]) -> bool:
    """Whether ``argv`` runs a robot's driver, not only names its file as an editor does.

    That is a program or module of a package ``openral_hal_*``, or one of ``_VENDOR_DRIVERS``,
    which finishes a trajectory on its own. A driver with another name is not known here.
    """
    args, _module = _debugged_args(argv)
    return bool(args) and (_in_hal_package(Path(args[0])) or args[0].endswith(_VENDOR_DRIVERS))


def _in_hal_package(program: Path) -> bool:
    """Whether ``program`` is of a package ``openral_hal_*``, not only below a folder named so.

    Example:
        >>> _in_hal_package(Path("/ws/src/openral_hal_vendor/scripts/driver.py"))
        True
        >>> _in_hal_package(Path("/venv/bin/openral_hal_vendor"))
        True
        >>> _in_hal_package(Path("/ws/openral_hal_fix/lib/openral_human_estop/forwarder_node.py"))
        False
    """
    hal = "openral_hal_"
    if program.name.startswith(hal):
        return True
    folders = program.parts[:-1]
    packages = [i for i, folder in enumerate(folders) if folder.startswith(hal)]
    if not packages or program.name == "openral":  # the CLI, in a checkout's venv of any name
        return False
    # A checkout of OpenRAL, or another part of it. Any other program counts: a driver that is
    # missed loses its E-stop.
    at = packages[-1] + 1
    inside = "/".join([*folders[at:], program.name])
    if _cmdline_is_openral_graph_process(inside):
        return False
    try:
        return not Path(*folders[:at], "python/core/src/openral_core").is_dir()
    except OSError:  # another user's folder, closed to this one
        return True


def _sigkill(pids: Iterable[int]) -> int:
    killed = 0
    for pid in pids:
        with contextlib.suppress(OSError):  # it is gone, or not ours to kill
            os.kill(pid, signal.SIGKILL)
            killed += 1
    return killed


def _cmdline(entry: Path) -> tuple[Path, bytes]:
    """The raw command line of ``/proc/<pid>``, and the part of ``/proc`` that tells it.

    Linux shows none once the main thread has ended, also while other threads still run and
    drive a robot. Then one of those tells it. A dead process has none at all.
    """
    if raw := (entry / "cmdline").read_bytes():
        return entry, raw
    for thread in (entry / "task").iterdir():
        with contextlib.suppress(OSError):  # it ended meanwhile
            if raw := (thread / "cmdline").read_bytes():
                return thread, raw
    return entry, b""


def _graph_pids(
    matches: Callable[[Sequence[str]], bool],
    identity: tuple[str, str],
    *,
    or_unknown: bool = False,
    any_user: bool = False,
) -> dict[int, str]:
    """This user's running processes of the graph ``identity`` whose arguments ``matches``.

    Each pid comes with a text for the operator.

    ``or_unknown``: also one on the same ROS domain that no deploy tagged (a driver started by
    hand), and one whose environment cannot be read. ``any_user``: also other users'.
    """
    proc_root = Path("/proc")
    if not proc_root.is_dir():
        # No procfs (macOS dev hosts) — nothing to sweep. Deployment
        # targets are Linux; on Darwin the reap is a no-op rather than a
        # FileNotFoundError crash inside _run_launch.
        return {}
    me = os.getuid()
    found: dict[int, str] = {}
    for entry in proc_root.iterdir():
        if not entry.name.isdigit():
            continue
        pid = int(entry.name)
        if pid == os.getpid():
            continue
        try:
            st = entry.stat()
        except (FileNotFoundError, PermissionError):
            continue
        if st.st_uid != me and not any_user:
            continue  # other users' processes are not ours to kill
        try:
            alive, raw = _cmdline(entry)
        except OSError:
            continue
        argv = raw.decode(errors="replace").rstrip("\x00").split("\x00")
        if not matches(argv):  # a dead process nobody waited for has none
            continue
        found_identity = _proc_identity(alive)
        is_unknown = found_identity is None or found_identity == (identity[0], None)
        if found_identity != identity and not (or_unknown and is_unknown):
            continue  # another graph's (domain or checkout), or untagged
        command = _printable(" ".join(argv)[:600])
        unknown = " (its ROS domain cannot be read)" if found_identity is None else ""
        user = "" if st.st_uid == me else f" of user {_user(st.st_uid)}"
        found[pid] = f"pid {pid}{user}{unknown}: {command}"
    return found


def _is_deploy_command(pid: int) -> bool:
    """Whether ``pid`` is an ``openral deploy``, or an ``openral`` prompt, which deploys itself."""
    try:
        raw = Path(f"/proc/{pid}/cmdline").read_bytes()
    except OSError:
        return False
    return _runs_deploy(raw.decode(errors="replace").rstrip("\x00").split("\x00"))


def _runs_deploy(argv: Sequence[str]) -> bool:
    """``_is_deploy_command`` for a command line: by the program that runs.

    Example:
        >>> _runs_deploy(["python3", "/venv/bin/openral", "deploy", "run"])
        True
        >>> _runs_deploy(["vim", "openral"])  # an editor on a folder of that name
        False
    """
    if _deploys(*_debugged_args(argv)):
        return True
    # Under a wrapper that is not known here, what stands behind Python may be it, too. A mere
    # argument may also be a folder of that name.
    python = Path(argv[0]).name.startswith("python") if argv else False
    return any(
        _deploys(args, True)
        and ("deploy" in args or Path(args[0]).name != "openral" or _is_program(args[0]))
        for args in (argv[i:] for i in range(1, 6) if python)
    )


def _is_program(path: str) -> bool:
    try:
        return Path(path).is_file() and os.access(path, os.X_OK)
    except OSError:  # in another user's closed folder: it may be one
        return True


def _deploys(args: Sequence[str], module: bool) -> bool:
    """Whether ``args``, a program and its arguments, is an ``openral deploy`` or a prompt."""
    if not args:
        return False
    path = Path(args[0])
    ours = (
        path.name == "openral"
        or (path.parent.name == "openral_cli" and path.name in ("main.py", "__main__.py"))
        or (module and args[0].split(".")[0] == "openral_cli")
    )
    return ours and (not any(args[1:]) or "deploy" in args[1:])


def _deploy_above(pid: int) -> str:
    """The live ``openral deploy`` that ``pid`` descends from, or ``""``.

    For a graph that an older CLI started, which did not tag it (``DEPLOY_OWNER_ENV``): the
    launch is that command's child, and gets another parent when the command is gone. That can
    be process 1, which in a container may itself be the deploy.
    """
    while (stat := _stat(pid)) is not None and stat[0] > 0:
        pid = stat[0]
        if pid == os.getpid():
            return ""
        if _is_deploy_command(pid):
            return f"pid {pid}"
    return ""


def _live_owner(entry: Path) -> str:
    """The other live deploy that started ``/proc/<pid>``, or ``""``."""
    try:
        alive, _raw = _cmdline(entry)
        owner = (_read_environ(alive) or {}).get(DEPLOY_OWNER_ENV, "")
        # In another container the owner's pid means nothing here; its graph ends with it.
        if os.readlink(alive / "ns/pid") != os.readlink("/proc/self/ns/pid"):
            return f"in another container, with pid {entry.name} here in its graph"
        if not owner:
            return _deploy_above(int(entry.name))
        pid, start, *launch = owner.split(":")
        runs = int(pid) != os.getpid() and _same(int(pid), int(start))
    except (OSError, ValueError):
        return ""  # gone
    return f"pid {pid}" if runs and all(_holds_launch(pid, tag) for tag in launch) else ""


#: The abstract socket that ``_run_launch`` has while its launch runs, before the launch's tag.
_LAUNCH_HOLD: Final = "openral-deploy-launch-"


def _holds_launch(pid: str, tag: str) -> bool:
    """Whether ``pid`` still runs the launch ``tag``, or it cannot be seen.

    A prompt or a notebook lives on after a deploy that it ran.
    """
    table = Path(f"/proc/{pid}/net/unix")
    try:
        # Twice: one reading can miss a socket while others come and go.
        return any(
            f"@{_LAUNCH_HOLD}{tag}" in table.read_text(errors="replace") for _look in range(2)
        )
    except OSError:
        return True


#: The robot in a command line: the launch's argument, or the HAL's own node name.
_HAL_NODE_ARG: Final = re.compile(r"(?:hal_node_name|__node):=(openral_hal_\w+)")


def _printable(text: str) -> str:
    """``text`` of another process, without what would steer the terminal."""
    return "".join(c if c.isprintable() else "?" for c in text)


@dataclass(frozen=True)
class _GraphProcess:
    """A process that may be of a deploy graph, by the program it runs."""

    pid: int
    pgid: int
    uid: int
    name: str
    robot: str  # the HAL's node name in its arguments, or ""
    launch: bool
    stops: bool  # one of _STOP_SOURCE_NEEDLES
    hal: bool
    sim: bool
    env: Mapping[str, str] | None  # None: another user's, not readable
    module: bool  # run as ``python -m``, as no deploy starts anything

    @property
    def whose(self) -> tuple[str, str]:
        """The robot's HAL node name and its serial, as far as this process says them."""
        from openral_core import UNIT_SERIAL_ENV  # reason: deferred

        from openral_cli._dds_scope import hal_node_name  # reason: deferred

        env = self.env or {}
        robot_id = _printable(env.get(DEPLOY_ROBOT_ENV, "").partition(":")[2])
        serial = _attrs(env).get("openral.unit.serial") or env.get(UNIT_SERIAL_ENV, "")
        return self.robot or (hal_node_name(robot_id) if robot_id else ""), _printable(serial)

    @property
    def tagged(self) -> bool:
        return self.env is not None and GRAPH_ROOT_ENV in self.env

    @property
    def text(self) -> str:
        user = "" if self.uid == os.getuid() else f", user {_user(self.uid)}"
        return f"pid {self.pid} ({_printable(self.name)}{user})"


def _user(uid: int) -> str:
    try:
        return pwd.getpwuid(uid).pw_name
    except KeyError:
        return str(uid)


def _environ(pid: int) -> dict[str, str] | None:
    """The environment ``pid`` was started with; ``None`` where it cannot be read."""
    try:
        return _read_environ(_cmdline(Path(f"/proc/{pid}"))[0])
    except OSError:
        return None


def _attrs(env: Mapping[str, str] | None) -> dict[str, str]:
    """What the launch file says of the run to each node (``OTEL_RESOURCE_ATTRIBUTES``)."""
    pairs = (env or {}).get("OTEL_RESOURCE_ATTRIBUTES", "").split(",")
    return dict(kv.split("=", 1) for kv in pairs if "=" in kv)


def _graph_process(pid: int) -> _GraphProcess | None:
    """What ``pid`` is of a deploy graph, or ``None``.

    It is told by the program that runs, not by words in the command line: an editor, a ``grep``
    or a shell whose script names a node is none.
    """
    try:
        raw = _cmdline(Path(f"/proc/{pid}"))[1].decode(errors="replace")
        uid, pgid = os.stat(f"/proc/{pid}").st_uid, os.getpgid(pid)
    except OSError:
        return None  # gone
    argv = raw.rstrip("\x00").split("\x00")
    args, module = _debugged_args(argv)
    if not args or not args[0]:
        return None
    path = Path(args[0].replace(".", "/") + ".py" if module else args[0])
    paths = [path, *map(Path, args[1:])] if module else [path]
    launch = (module or path.name == "ros2") and any(
        Path(a).name == "deploy_e2e.launch.py" for a in args
    )
    robot = next((m[1] for a in args if (m := _HAL_NODE_ARG.fullmatch(a))), "")
    hal = (
        _is_driver(argv)
        or any(p.parent.name.startswith("openral_hal_") for p in paths)
        or bool(robot and "--ros-args" in args)
    )
    stops = any(f"{p.parent.name}/{p.name}" in _STOP_SOURCE_NEEDLES for p in paths)
    dashboard = path.name == "openral" and args[1:2] == ["dashboard"]
    names = [a for a in args[1:] if a.startswith("__node:=")]
    if not (launch or hal or stops or dashboard) and not _cmdline_is_openral_graph_process(
        " ".join([*map(str, paths), *names])
    ):
        return None
    env = _environ(pid)
    mode = (env or {}).get(DEPLOY_ROBOT_ENV, "").partition(":")[0]
    name = f"python -m {_printable(args[0])}" if module else path.name
    if launch:
        name = "ros2 launch deploy_e2e.launch.py"
    return _GraphProcess(
        pid=pid,
        pgid=pgid,
        uid=uid,
        name=name,
        robot=robot,
        launch=launch,
        stops=stops,
        hal=hal,
        sim=(launch and "hal_mode:=sim" in args)
        or "sim" in (mode, _attrs(env).get("openral.run.mode")),
        env=env,
        module=module,
    )


def _is_first(pid: int) -> bool:
    """Whether ``pid`` is process 1, of this system or of a container on it."""
    try:
        status = Path(f"/proc/{pid}/status").read_text(errors="replace")
    except OSError:
        return pid == 1
    inside = re.search(r"^NSpid:.*\b(\d+)$", status, re.M)  # the last is its own namespace's
    return pid == 1 or (inside is not None and inside[1] == "1")


@dataclass(frozen=True)
class _RunningGraph:
    """The processes of one deploy graph on this computer, whoever runs it on any domain."""

    processes: tuple[_GraphProcess, ...]
    robot: str = ""  # its HAL's node name (``_dds_scope.hal_node_name``); "" if nothing says it
    serial: str = ""
    domain: str = ""  # "" if not readable
    owner: str = ""  # the live ``openral deploy`` it belongs to, or ""
    alone: bool = True  # nothing in its process group is of another robot, or may be

    @property
    def sim(self) -> bool:
        return any(p.sim for p in self.processes)  # then all are of one (``_by_reality``)

    @property
    def text(self) -> str:
        first = self.processes[0]
        said = [self.robot or "its robot is not known"]
        said += [f"serial {self.serial}"] if self.serial else []
        said += [f"ROS_DOMAIN_ID={self.domain}"] if self.domain else []
        said += [f"user {_user(first.uid)}"] if first.uid != os.getuid() else []
        return f"process group {first.pgid} ({', '.join(said)})"

    @property
    def deployed(self) -> bool:
        """Whether a deploy started it, which puts its launch in a process group of its own.

        Then the whole group is the graph and can be ended. Else a script that has the tag from
        its shell may lead the group, and start more than this graph. Never process 1, also a
        container's seen from outside: its end ends the container before the HAL can let go. And
        never a group 0 or 1: 1 stands for every process.
        """
        pgid = self.processes[0].pgid
        led = any(p.pid == pgid for p in self.processes) or not Path(f"/proc/{pgid}").exists()
        whole = led and self.alone and all(p.tagged and not p.module for p in self.processes)
        return whole and pgid > 1 and not _is_first(pgid)

    @property
    def way_to_end(self) -> str:
        """What to type to end the graph and nothing else; ``""`` if there is no such thing.

        ``--`` before a group: without it procps' ``kill``, which ``sudo kill`` runs, takes the
        group's first digit for the whole, so that ``-12345`` signals every process. dash's own
        refuses the ``--`` and signals nothing, so the text names bash.
        """
        if not self.deployed:
            pids = [p.pid for p in self.processes if p.robot and not _is_first(p.pid)]
            if not pids:
                return ""
            normal = "\nIts safety kernel takes that for a normal end: check the robot, the next"
            normal += " start may be free."
            launched = any(p.launch for p in self.processes)
            return _end_by_hand([], pids, f"kill -9 {_pids(pids)}") + normal * launched
        pgid = self.processes[0].pgid
        launches = [p.pid for p in self.processes if p.launch]
        stay = {*launches, *(p.pid for p in self.processes if p.stops)}
        others = [pid for pid in _in_group(pgid) if pid not in stay]
        return _end_by_hand(launches, others, f"kill -9 -- -{pgid}")


def _in_group(pgid: int) -> list[int]:
    """Every process of the group ``pgid``."""
    found = []
    for entry in Path("/proc").iterdir():
        with contextlib.suppress(OSError, ValueError):  # gone, or no process
            if os.getpgid(pid := int(entry.name)) == pgid:
                found.append(pid)
    return found


def _by_reality(processes: list[_GraphProcess]) -> list[list[_GraphProcess]]:
    """``processes`` of one robot, those of a simulation apart from those that may be real.

    One script can start both. Beside a simulation, a process that is no driver, launch or stop
    node is taken for the simulation's, and so is one whose environment cannot be read, unless it
    is a launch or driver that no simulation's launch started.
    """
    if not any(p.sim for p in processes):
        return [processes]

    def may_be_real(p: _GraphProcess) -> bool:
        if p.sim or not (p.hal or p.launch or p.stops):
            return False
        if p.env is not None:
            return True
        above = _launch_above(p.pid)
        return (p.hal or p.launch) and not (above is not None and above.sim)

    real = [p for p in processes if may_be_real(p)]
    return [part for part in ([p for p in processes if p not in real], real) if part]


def _running_graphs() -> tuple[list[_RunningGraph], list[_GraphProcess]]:
    """Every deploy graph on this computer, and what may move a robot but does not say which.

    Any ROS domain, checkout and user. What a graph says of itself is spread over its processes:
    the launch and the HAL name the robot in their arguments, the launch the mode; each node has
    the serial and the mode in its environment. A process counts when it names a robot or carries
    a deploy's tag. Another user's environment cannot be read; there OpenRAL's own launch and stop
    nodes count, and a node that others run too (Nav2, ``robot_state_publisher``) does not.
    """
    proc_root = Path("/proc")
    if not proc_root.is_dir():
        return [], []
    pids = (int(e.name) for e in proc_root.iterdir() if e.name.isdigit())
    groups: dict[int, list[_GraphProcess]] = {}
    unsure: list[_GraphProcess] = []
    for pid in sorted(pids):
        if pid == os.getpid() or (p := _graph_process(pid)) is None:
            continue
        hidden = p.env is None
        if p.robot or p.tagged or (hidden and not p.module and (p.launch or p.stops)):
            groups.setdefault(p.pgid, []).append(p)
        elif (hidden or p.launch or p.stops or p.hal) and not p.sim:
            unsure.append(p)
    graphs = []
    for members in groups.values():
        said = [p.whose for p in members]
        robots, serials = ({w[k] for w in said if w[k]} for k in (0, 1))
        one = len(robots) <= 1 and len(serials) <= 1
        # Robots started from one script share its group: each is a graph of its own.
        split: dict[tuple[str, str], list[_GraphProcess]] = {}
        for p, whose in zip(members, said, strict=True):
            key = ("".join(robots), "".join(serials)) if one else whose
            split.setdefault(key, []).append(p)
        parts = [(k, part) for k, of_it in split.items() for part in _by_reality(of_it)]
        mixed = len(parts) > len(split)
        for (robot, serial), of_it in parts:
            envs = [p.env for p in of_it if p.env is not None]
            # A tag says it: a tagged graph below another deploy is not that deploy's.
            owners = (
                _live_owner(Path(f"/proc/{p.pid}"))
                or ("" if DEPLOY_OWNER_ENV in (p.env or {}) else _deploy_above(p.pid))
                for p in of_it
            )
            graphs.append(
                _RunningGraph(
                    processes=tuple(of_it),
                    robot=robot,
                    serial=serial,
                    domain=_printable(ros_domain(envs[0])) if envs else "",
                    owner=next(filter(None, owners), ""),
                    alone=one and not mixed and not any(p.hal and not p.whose[0] for p in members),
                )
            )
    # A driver beside a graph is said too: it may drive another robot than the graph's.
    return graphs, [p for p in unsure if p.pgid not in groups or p.hal]


def _refuse_second_graph_of_robot(robot_id: str, serial: str | None) -> None:
    """Refuse to start a real robot that a graph on this computer may still be driving.

    The sweep at a deploy's start and ``assert_graph_unoccupied`` see one ROS domain. A robot
    has one set of motors, whatever domain its graph is on. There is no way to skip this.

    Several robots on one computer stay possible: a graph is another robot's when it has
    another robot id (one enrolment gives every robot of a computer the same serial) or, for two
    of one model, when both serials are known and differ. Each such graph is printed. One that
    does not say whose it is counts as this robot's: it has neither launch nor HAL, so it is a
    leftover and no robot at work. Simulations are left out.
    A program that may move this robot, but that nothing ties to a deploy, is printed only.

    A command to end something is given only for what certainly is this robot's; for the rest
    the message says what to look at.

    Raises:
        ROSConfigError: Such a graph runs; its process groups are named, and what to do.
    """
    from openral_cli._dds_scope import hal_node_name  # reason: deferred

    robot = hal_node_name(robot_id)
    graphs, unsure = _running_graphs()
    if unsure:
        _console.print(
            "[yellow]these run on this computer too, and nothing says for which robot:[/yellow] "
            + escape(", ".join(p.text for p in unsure))
            + f". If one of them drives this robot ({robot}), stop now: two must not."
        )
    same: list[_RunningGraph] = []
    for graph in graphs:
        if graph.sim:
            continue
        other_serial = bool(graph.serial and serial and graph.serial != serial)
        if other_serial or (graph.robot and graph.robot != robot):
            _console.print(
                "[yellow]another robot's graph runs on this computer:[/yellow] "
                + escape(
                    f"{graph.text}. This is {robot}, serial {serial}. If both are one machine, "
                    "stop now."
                )
            )
        else:
            same.append(graph)
    if same:
        steps = " ".join(_how_to_end(g, robot, serial) for g in same)
        raise ROSConfigError(
            f"a graph of this robot ({robot}, serial {serial}) may still be driving it, and two "
            f"must not. Nothing was stopped. {steps} Then start again. If it is a second "
            "robot of the same model, give each its own serial "
            "(OPENRAL_UNIT_SERIAL, or `serial:` in its robots/<robot>/units/<unit>.yaml) and "
            "restart the one without."
        )


def _how_to_end(graph: _RunningGraph, robot: str, serial: str | None) -> str:
    """What a person does about a ``graph`` that may be ``robot``'s."""
    uid = graph.processes[0].uid
    certain = graph.robot == robot or bool(serial and graph.serial == serial)
    parts = ", ".join(p.text for p in graph.processes)
    if graph.owner:
        pid = int(graph.owner[4:]) if graph.owner.startswith("pid ") else 0
        whose = "" if certain else "It does not say its robot; if it is this one: "
        return (
            f"{graph.text}: its `openral deploy` still runs ({graph.owner}). {whose}"
            f"{_SUPPORT_FIRST}, then end that one: Ctrl-C where it runs{_or_kill(pid, uid)}."
        )
    by = (
        ""
        if uid == os.getuid() or os.getuid() == 0
        else f" (as {_user(uid)}, or with sudo before each kill)"
    )
    way = graph.way_to_end if certain else ""
    if not way:
        pids = ",".join(str(p.pid) for p in graph.processes)
        hidden = next((p.pid for p in graph.processes if p.env is None), 0)
        see = (
            f", and for its mode and robot `sudo cat /proc/{hidden}/environ | tr '\\0' '\\n' | "
            f"grep {DEPLOY_ROBOT_ENV}`"
            if hidden and not graph.robot
            else ""
        )
        who = "whoever started it" if uid == os.getuid() else f"user {_user(uid)}"
        return (
            f"{graph.text}: {parts}. It cannot be told from here whose it is or how to end it "
            f"alone. Look at it first: `ps -o pid,user,lstart,args -p {pids}`{see}. If it is this "
            f"robot's, {_SUPPORT_FIRST}, then end it, or the container it runs in{by}. If it is "
            f"not, ask {who} to end it: this robot does not start beside it."
        )
    return (
        f"{graph.text}: no `openral deploy` stops it any more. If it is this robot and not "
        f"another of its model, {_SUPPORT_FIRST}, then type in bash{by}:\n  {way}\n"
        "Now: later, or after a restart, the numbers may be another program's."
    )


def _signal(pids: Iterable[int], signum: signal.Signals) -> None:
    for pid in pids:
        with contextlib.suppress(OSError):
            os.kill(pid, signum)


@contextlib.contextmanager
def _interrupted_afterwards() -> Iterator[None]:
    """Let SIGINT, SIGTERM and SIGHUP end this program only once the block is done.

    Then the first of them is raised again. One that is ignored stays so (``nohup``).
    """
    held: list[int] = []

    def hold(signum: int, _frame: object) -> None:
        if not held:
            # Not by the console: this may interrupt a print of its own.
            with contextlib.suppress(OSError):
                os.write(2, b"\nfirst the old deploy is ended, in the safe order; then this ends\n")
        held.append(signum)

    previous = {s: signal.getsignal(s) for s in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)}
    previous = {s: handler for s, handler in previous.items() if handler is not signal.SIG_IGN}
    try:
        for signum in previous:
            signal.signal(signum, hold)
        yield
    except ROSConfigError as exc:
        if held:  # what is raised below hides it, and it says what still runs
            _say(str(exc))
        raise
    finally:
        for signum, handler in previous.items():
            signal.signal(signum, handler)
        if held:
            signal.raise_signal(held[0])


def _wait_gone(asked: Mapping[int, int], limit_s: float) -> None:
    """Wait until the processes ``asked`` (pid and start time) are gone, up to ``limit_s``."""
    give_up = time.monotonic() + limit_s
    while time.monotonic() < give_up and any(_same(p, start) for p, start in asked.items()):
        time.sleep(0.1)


def _stop_leftover_graph(env: Mapping[str, str], *, grace_s: float = 12.0) -> int:
    """End what a crashed deploy left of this graph, before a new one starts; return the count.

    A graph whose ``openral deploy`` still runs is no leftover: it is left alone and refused.

    The policy gets SIGINT at once, so that nothing commands the robot any more. Then it is seen
    whether a driver stays that this does not end. Beside one, all else of the graph goes on:
    the kernel, the HAL and the E-stop nodes, on which a stop of that driver may depend. The
    launch does not end with the policy.

    The robot's driver and the rest get SIGINT and ``grace_s`` to let go of the robot, then
    ``_kill_orphan_openral_graph_processes`` ends what is left, the nodes that can stop the
    robot last. Those never get SIGINT: a safety kernel takes that for a normal end and records
    one, and the robot would start freely after a crash. An old ``ros2 launch`` would pass a
    SIGINT on to them, and its own death would close the nodes' output, so it is halted
    (SIGSTOP) until it is killed.

    From then on an interruption (Ctrl-C) waits until all is ended. Left halted, the launch would
    read no output, and an old node could block on it while the driver holds the robot. Sent on
    (SIGCONT), it would see that nodes of its graph ended, and end the kernel with a SIGINT,
    perhaps before the driver.

    Raises:
        ROSConfigError: Another deploy runs this graph, or a driver is still there. Nothing may
            start beside it.
    """
    identity = _graph_identity(env)
    leftover = _graph_pids(lambda a: _cmdline_is_openral_graph_process(" ".join(a)), identity)
    if owner := next(filter(None, (_live_owner(Path(f"/proc/{p}")) for p in leftover)), ""):
        raise ROSConfigError(
            f"another `openral deploy` already runs this robot's graph ({owner}). "
            f"{_way_out(int(owner[4:]) if owner.startswith('pid ') else 0)}"
        )
    robots = _robots(identity)
    real = _may_be_real(leftover)
    policy = {
        pid: stat[1]
        for pid in _graph_pids(_is_policy, identity)
        if (stat := _stat(pid)) is not None
    }
    _signal(policy, signal.SIGINT)
    # Before more is ended: beside a driver that stays, the old graph may be what stops it.
    if kept_for := _kept_for(identity, leftover, robots, real=real):
        _wait_gone(policy, _POLICY_ENDS_S)
        raise ROSConfigError(_stay(kept_for, identity, stopped=False, policy=policy))
    launches = _graph_pids(lambda a: "deploy_e2e.launch.py" in " ".join(a), identity)
    sources = _graph_pids(_is_stop_source, identity)
    asked = {
        pid: stat[1]
        for pid in leftover
        if pid not in launches and pid not in sources and (stat := _stat(pid)) is not None
    }
    with _interrupted_afterwards():
        _signal(launches, signal.SIGSTOP)
        _signal([pid for pid in asked if pid not in policy], signal.SIGINT)
        asked |= policy
        _wait_gone(asked, grace_s)
        ended = sum(not _same(pid, start) for pid, start in asked.items())
        return ended + _kill_orphan_openral_graph_processes(env, before_start=True, robots=robots)


def _terminate_launch_group(proc: subprocess.Popen[bytes], *, grace_s: float = 12.0) -> None:
    """SIGINT the launch's session, then SIGKILL any straggler after a grace.

    ``proc`` was spawned with ``start_new_session=True`` so its PGID
    equals its PID and names the whole launch tree. SIGINT (not SIGTERM)
    is what ``ros2 launch`` translates into a graceful lifecycle
    shutdown; we give it ``grace_s`` to drain, then SIGKILL the group so
    no node — or the launch-spawned static_transform_publisher /
    robot_state_publisher — survives to orphan and poison the next run.
    """
    if proc.poll() is not None:
        return
    with contextlib.suppress(ProcessLookupError, OSError):
        os.killpg(proc.pid, signal.SIGINT)
    with contextlib.suppress(subprocess.TimeoutExpired):
        proc.wait(timeout=grace_s)
        return
    with contextlib.suppress(ProcessLookupError, OSError):
        os.killpg(proc.pid, signal.SIGKILL)
    with contextlib.suppress(subprocess.TimeoutExpired):
        proc.wait(timeout=5.0)


def _default_sigint() -> None:
    signal.signal(signal.SIGINT, signal.SIG_DFL)


def _spawn_launch(argv: list[str], env: dict[str, str]) -> subprocess.Popen[bytes]:
    """Start ``ros2 launch`` in its own session, with SIGINT at its default disposition.

    An ignored SIGINT survives ``exec``: a CLI started with it ignored (``cmd &`` in a
    non-interactive shell, ``nohup``) would hand the launch a SIGINT it ignores, and the
    graceful teardown below — SIGINT to the launch's session — then never reaches a
    node; everything died at the SIGKILL/orphan backstop instead (the Isaac HAL exited
    -15 on every scripted stop, 2026-10-04).
    """
    return subprocess.Popen(
        argv,
        env=env,
        start_new_session=True,
        # reason: only resets one signal disposition before exec; no locks, no imports
        preexec_fn=_default_sigint,  # noqa: PLW1509
    )


def _spawn_orphan_guard(launch_pid: int, launch_tag: str) -> subprocess.Popen[bytes]:
    """Start ``_launch_guard.py`` watching this CLI over the launch ``launch_pid``.

    Its own session, so a signal to the CLI's process group (``kill -INT -<pgid>``) does
    not take it down with the CLI; it reaps the launch tree once the CLI is gone, and
    every process carrying ``launch_tag`` in its environment (one reparented away).
    """
    return subprocess.Popen(
        [sys.executable, str(Path(__file__).with_name("_launch_guard.py")), str(os.getpid()),
         str(launch_pid), launch_tag],
        start_new_session=True,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
    )  # fmt: skip


#: A signal that ends a deploy although no person at the robot asked for it.
_UNPLANNED_SIGNALS: Final[Mapping[int, str]] = {
    signal.SIGHUP: "the terminal was closed or the connection lost",
    signal.SIGTERM: "the deploy was ended by SIGTERM: a service manager, docker or a shutdown",
}


def _keep_end_note(note: Path, reason: str) -> None:
    from openral_core.start_record import end_unplanned

    with contextlib.suppress(OSError):  # the graph must end all the same
        end_unplanned(note, reason)


def _run_launch(  # noqa: PLR0912, PLR0915  # reason: one lifetime (tag, signals, spawn, wait, reap); its closures share the state
    argv: list[str],
    env: dict[str, str],
    *,
    grace_s: float = 12.0,
    orphan_guard: bool = False,
    start_record: StartRecord | None = None,
    holds: Iterable[socket.socket | None] = (),
    end_note: Path | None = None,
) -> int:
    """Run ``ros2 launch`` in its own session, reaping the whole tree on exit.

    The legacy ``subprocess.run(argv)`` left the launch a sibling in the
    CLI's process group: a ``kill -INT`` of this CLI (or any non-terminal
    exit) signalled only the CLI, and ``ros2 launch`` plus every node it
    spawned — the HAL (holding the MuJoCo render context, ~1.2 GiB GPU),
    robot_state_publisher, the ``static_<base>_to_<root>`` static TF
    publisher — were reparented to init and kept running. Those orphans
    accumulated across dev iterations and poisoned the TRANSIENT_LOCAL
    ``/tf_static`` topic (see ``_kill_orphan_openral_graph_processes``).

    Teardown runs in three escalating stages so nothing survives,
    whatever the process-group topology:

    1. Forward SIGINT/SIGTERM/SIGHUP (a closed ssh session sends the last, and
       stops the graph rather than leaving it running; an ignored SIGHUP, as under
       ``nohup``, stays ignored) to the launch's session so ``ros2 launch``
       runs its graceful shutdown. Each node then unwinds its own
       ``main()``: rclpy's SIGINT handler shuts the context and raises out
       of ``spin``, and the ``finally`` runs the teardown — for the HAL
       that is ``shutdown_hal()``, which releases the MJCF env and emits
       the terminal ``sim.task_success_final`` verdict; the skill adapter's
       ``close()`` terminates the rldx sidecar. Note this is NOT the
       lifecycle ``shutdown`` transition — rclpy requests none on a signal,
       so ``on_shutdown`` does not fire.
    2. After ``grace_s`` escalate to SIGKILL on the launch's process
       group (``_terminate_launch_group``).
    3. Sweep by argv signature (``_kill_orphan_openral_graph_processes``),
       unless ``OPENRAL_SKIP_ORPHAN_REAP=1`` (a sibling's graph would match).
       This is the bulletproof backstop: ``ros2 launch`` spawns its nodes
       in their OWN process groups (and the rldx sidecar in its own
       session), so neither ``killpg`` reaches them directly — under a
       heavy graph the graceful shutdown often doesn't finish before the
       launch exits, and stage 1+2 alone leak nodes. The signature sweep
       matches every graph process regardless of parentage.

    4. ``orphan_guard``: a stdlib-only watcher (``_launch_guard.py``, own session)
       snapshots the launch's descendants every 0.5 s and reaps them once this CLI is
       gone, so a SIGKILLed or crashed CLI, whose ``finally`` never runs, leaves no
       node or sim sidecar on the ROS domain (#418 r4dr_shadow2). Sim deploys only for
       now: a real HAL's teardown on its CLI's death is a Safety-WG decision.

    Real deploys: only the first SIGINT (Ctrl+C) is a person who ends the run, and
    ``start_record`` learns of it. SIGTERM (a service manager, docker, a shutdown), SIGHUP (a
    dropped session) and an error of this CLI are not: ``end_note``, the note that the launch
    keeps (``openral_core.start_record.UnplannedEndRecord``), then outlasts the launch, and the
    next start is stopped.

    ``holds`` (``_hold_ros_domain``, ``_hold_robot``) are released once nothing of the graph is
    left.

    Returns the launch process's exit code (0 if it exited via signal
    with no recorded returncode), or 1 for a 0 if a part of the graph had to stay.
    """
    launch_tag = uuid.uuid4().hex
    if (me := _stat(os.getpid())) is not None:  # no /proc, no sweep
        owner = f"{os.getpid()}:{me[1]}"
        running = socket.socket(socket.AF_UNIX)
        holds = [*holds, running]
        with contextlib.suppress(OSError):  # then it counts as running while this process lives
            running.bind(f"\0{_LAUNCH_HOLD}{launch_tag}")
            owner += f":{launch_tag}"
        env = {**env, DEPLOY_OWNER_ENV: owner}
    if orphan_guard:
        env = {**env, "OPENRAL_LAUNCH_TAG": launch_tag}  # _launch_guard.LAUNCH_TAG_ENV
    proc: subprocess.Popen[bytes] | None = None
    pending = False
    stays = ""
    is_ending = False

    def _ends(reason: str | None) -> None:
        """Before the launch hears of it; ``None``: a person ends it. The first word counts."""
        nonlocal is_ending
        if is_ending:
            return
        is_ending = True
        if reason is None:
            if start_record is not None:
                start_record.stopping()
        elif end_note is not None:
            _keep_end_note(end_note, reason)

    def _forward(signum: int, _frame: object) -> None:
        nonlocal pending
        _ends(_UNPLANNED_SIGNALS.get(signum))
        if proc is None:  # before the spawn returned: forwarded right after it
            pending = True
            return
        with contextlib.suppress(ProcessLookupError, OSError):
            os.killpg(proc.pid, signal.SIGINT)

    # Installed before the spawn, so a signal in between cannot orphan the graph.
    previous = {s: signal.getsignal(s) for s in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)}
    if previous[signal.SIGHUP] is signal.SIG_IGN:  # `nohup`: a hang-up must not stop it
        del previous[signal.SIGHUP]
    for signum in previous:
        signal.signal(signum, _forward)  # SIGHUP: a closed ssh session
    try:
        proc = _spawn_launch(argv, env)
        if orphan_guard:
            _spawn_orphan_guard(proc.pid, launch_tag)
        if pending:
            _forward(signal.SIGINT, None)
        proc.wait()
    except BaseException as exc:
        if proc is not None and proc.poll() is None:
            _ends(f"openral deploy run failed: {type(exc).__name__}: {exc}")
        raise
    finally:
        for signum, handler in previous.items():
            signal.signal(signum, handler)
        if proc is not None:  # else the spawn raised: nothing was started
            _terminate_launch_group(proc, grace_s=grace_s)
            # ``ros2 launch`` spawns its nodes in their OWN process groups, so
            # ``killpg`` on the launch's group only reaps them via ros2
            # launch's *graceful* shutdown — which, under a heavy graph
            # (nav2 + slam + sidecar), routinely does not finish before the
            # launch process itself exits, leaving the nodes (and the
            # own-session rldx sidecar) orphaned. Sweep by argv signature as
            # the bulletproof backstop: it matches every graph process
            # regardless of parentage or process group. The sweep cannot tell
            # this run's survivors from a concurrent sibling's live graph, so
            # ``OPENRAL_SKIP_ORPHAN_REAP=1`` (parallel workers on one host, each
            # on its own ROS_DOMAIN_ID) skips it here too, exactly as at startup;
            # those harnesses reap by domain instead (``_reap_domain`` in
            # ``tools/_ceiling_probe.py``).
            if os.environ.get("OPENRAL_SKIP_ORPHAN_REAP") != "1":
                _killed, stays = _end_graph(env)
                _say(stays)
        if start_record is not None:
            with contextlib.suppress(OSError):  # then the next start asks
                start_record.finish()
        for hold in filter(None, holds):
            hold.close()
    return proc.returncode or int(bool(stays))


DDS_TRANSPORT_READY_MARKER: Final[str] = "dds_transport_ready:"
"""Printed once the DDS transport is settled and safe to join.

The orphan reap and the stale ``/dev/shm/fastrtps_*`` purge have run by the
time this line appears, and ``ros2 launch`` has not been spawned yet. The line
reads ``dds_transport_ready: rmw=<rmw> shm_purged=<N> shm_kept_live=<M>
fastdds_profile=<path> cyclonedds_uri=<openral|operator|n/a>`` (``n/a`` for both counts and
the profile when Cyclone/Zenoh is selected; the profile is
``apply_fastdds_large_data_profile``'s, or the operator's own; ``cyclonedds_uri`` says whose
Cyclone config is used, ``apply_cyclone_config``). The purge only
unlinks files no live process uses, so a participant that joined earlier keeps
working; the validation matrix's evidence monitor still waits for this line so
it attaches to the graph ``ros2 launch`` is about to build, not a leftover one.
"""


def _apply_rmw_default(env: dict[str, str]) -> None:
    """Clean stale Fast-DDS SHM files before spawning ``ros2 launch``.

    ROS 2 Jazzy defaults to Fast-DDS, whose per-participant SHM
    files live under ``/dev/shm/fastrtps_*``. When a prior launch
    exited uncleanly (Ctrl-C, OOM kill, ``pkill -9``), those
    lockfiles persist, and the next Fast-DDS participant fails to
    bind with ``[RTPS_TRANSPORT_SHM Error] Failed init_port
    fastrtps_port7000: open_and_lock_file failed`` — breaking every
    subsequent ``openral deploy sim`` until the operator manually
    cleans them. So its stale state is cleaned first (``_clean_stale_fastrtps_shm``).

    Only files **no live process uses** are unlinked, so a Fast-DDS
    participant already running on this host (a camera driver started
    first, the ``ros2`` CLI daemon) keeps its segments and keeps
    publishing. Liveness is only provable from the initial PID namespace,
    so inside a container nothing is unlinked (see
    ``_clean_stale_fastrtps_shm``). Operators that explicitly opt into
    Cyclone or Zenoh via ``RMW_IMPLEMENTATION``, or set
    ``OPENRAL_FASTDDS_SHM_CLEAN=0``, skip the clean entirely.
    ``DDS_TRANSPORT_READY_MARKER`` is printed on the line after the
    clean, on every RMW path — a waiter needs the signal either way.

    On Fast-DDS it also exports the large-data profile
    (``apply_fastdds_large_data_profile``) and names it on that line, so a run
    whose depth clouds crossed the graph under a different transport says so.
    On Cyclone it exports ``CYCLONE_CONFIG`` (``openral_cli._cyclone.apply_cyclone_config``).
    """
    rmw = env.get("RMW_IMPLEMENTATION", "")
    opted_out = "rmw_cyclonedds" in rmw or "rmw_zenoh" in rmw
    if opted_out or env.get(FASTDDS_SHM_CLEAN_ENV) == "0":
        counts = "shm_purged=n/a shm_kept_live=n/a"
    else:
        purged, kept = _clean_stale_fastrtps_shm()
        counts = f"shm_purged={purged} shm_kept_live={kept}"
    profile = "n/a" if opted_out else apply_fastdds_large_data_profile(env)
    cyclone = apply_cyclone_config(env)
    _console.print(
        f"  {DDS_TRANSPORT_READY_MARKER} rmw={rmw or 'default'} {counts} "
        f"fastdds_profile={profile} cyclonedds_uri={cyclone}"
    )
    # A waiter reads this line out of a redirected stdout, so it must not sit
    # in a block buffer while the graph comes up around it.
    sys.stdout.flush()


#: Set to ``0`` to skip the Fast-DDS shm clean on any RMW (never unlink anything).
FASTDDS_SHM_CLEAN_ENV: Final[str] = "OPENRAL_FASTDDS_SHM_CLEAN"

#: The deploy graph's Fast DDS profile: the builtin transports with a 16 MiB shared-memory
#: segment instead of 512 KiB (``docs/reference/dds-large-messages.md``).
FASTDDS_LARGE_DATA_PROFILE: Final[Path] = Path(__file__).with_name("fastdds_large_data.xml")


def apply_fastdds_large_data_profile(env: dict[str, str]) -> str:
    """Point Fast DDS at the shipped large-data profile, unless the operator chose one.

    Under the default 512 KiB shared-memory segment, a same-host ``BEST_EFFORT``
    sample above ~512 KB is lost almost every time (2.8 MB clouds: 0/40 delivered;
    480 KB: 40/40), so the depth clouds, depth and colour images the deploy graph
    moves were mostly dropped before any node saw them. The profile only enlarges
    that segment; transports stay SHM + UDPv4. Only the PUBLISHER's segment matters,
    so it reaches every graph process — camera drivers launched from a scene's
    ``drivers:`` block included — through the launch environment. A driver started
    outside the deploy needs ``FASTRTPS_DEFAULT_PROFILES_FILE`` set itself.

    On a graph that stays on this host the profile is already set, to the same one bound to
    loopback (``openral_core.dds_loopback.bind_host_only_graph``). An operator's own
    (non-empty) ``FASTRTPS_DEFAULT_PROFILES_FILE`` wins; an empty one
    is replaced, since Fast DDS logs an ``XMLPARSER Error`` for it. Fast DDS 3's
    ``FASTDDS_DEFAULT_PROFILES_FILE`` is not consulted: Jazzy ships Fast DDS 2.14, which
    reads only the former.

    Args:
        env: The launch environment, updated in place.

    Returns:
        The profile path the graph will load.

    Example:
        >>> env: dict[str, str] = {}
        >>> apply_fastdds_large_data_profile(env).endswith("fastdds_large_data.xml")
        True
        >>> apply_fastdds_large_data_profile({FASTDDS_PROFILES_ENV: "/etc/mine.xml"})
        '/etc/mine.xml'
    """
    if not env.get(FASTDDS_PROFILES_ENV):
        env[FASTDDS_PROFILES_ENV] = str(FASTDDS_LARGE_DATA_PROFILE)
    return env[FASTDDS_PROFILES_ENV]


#: Fast-DDS shm file prefixes: ``SHM_MANAGER_DOMAIN`` is ``"fastrtps"`` through 2.x and
#: ``"fastdds"`` from 3.0 (``src/cpp/rtps/transport/shared_mem/SharedMemTransport.cpp``).
_FASTDDS_SHM_PREFIXES: Final[tuple[str, ...]] = ("fastrtps_", "fastdds_")
#: ``PROC_PID_INIT_INO`` (``include/linux/proc_ns.h``): the initial PID namespace's inode.
_INIT_PID_NS_LINK: Final[str] = "pid:[4026531836]"


def _in_initial_pid_namespace(proc_root: Path = Path("/proc")) -> bool:
    """Whether this process sees every process on the host.

    ``/proc/locks`` omits a lock whose owner is not visible in the reader's PID namespace
    (``locks_show`` in ``fs/locks.c``), and ``/proc/<pid>`` lists only that namespace. So
    from inside a container, a Fast-DDS participant in another container or on the host
    that shares ``/dev/shm`` (``--ipc=host``) looks dead. ``False`` when unreadable.
    """
    try:
        return os.readlink(proc_root / "self" / "ns" / "pid") == _INIT_PID_NS_LINK
    except OSError:
        return False


def _fastrtps_group(name: str) -> str:
    """Group key tying a Fast-DDS lock file to the segment/port it guards.

    Fast-DDS names a participant segment ``<domain>_<hex>`` and a port
    ``<domain>_port<N>`` (``<domain>`` = ``fastrtps`` in 2.x, ``fastdds`` in 3.x); each
    is guarded by a lock file with the same name plus ``_el`` (exclusive,
    ``RobustExclusiveLock``) or ``_sl`` (shared, ``RobustSharedLock``). Stripping that
    suffix yields the group.
    """
    return name[:-3] if name.endswith(("_el", "_sl")) else name


#: ``/proc/<pid>/maps`` columns when the mapping names a file (the path is last).
_MAPS_FIELDS_WITH_PATH: Final[int] = 6
#: ``<major>:<minor>:<inode>`` — the file column of a ``/proc/locks`` line.
_LOCKS_FILE_ID_PARTS: Final[int] = 3


def _live_fastrtps_paths(proc_root: Path = Path("/proc")) -> set[str]:
    """Paths of Fast-DDS shm files some readable process has open or mapped.

    Scans ``<proc_root>/<pid>/fd`` symlinks and ``<proc_root>/<pid>/maps``.
    Processes that exit mid-scan or whose entries this user cannot read are
    skipped here; ``_locked_fastrtps_inodes`` covers the latter, because every
    live Fast-DDS participant holds a ``flock`` on each of its ``_el``/``_sl``
    files and ``/proc/locks`` lists those for every process.

    Returns:
        Absolute paths as the kernel reports them (``/dev/shm/fastrtps_...``).
    """
    live: set[str] = set()
    for pid_dir in proc_root.iterdir():
        if not pid_dir.name.isdigit():
            continue
        with contextlib.suppress(OSError):
            for fd in (pid_dir / "fd").iterdir():
                with contextlib.suppress(OSError):
                    target = os.readlink(fd)
                    if any(f"/{p}" in target for p in _FASTDDS_SHM_PREFIXES):
                        live.add(target)
        with contextlib.suppress(OSError):
            for line in (pid_dir / "maps").read_text(errors="replace").splitlines():
                fields = line.split(maxsplit=5)
                if len(fields) == _MAPS_FIELDS_WITH_PATH and any(
                    f"/{p}" in fields[5] for p in _FASTDDS_SHM_PREFIXES
                ):
                    live.add(fields[5])
    return live


def _locked_fastrtps_inodes(proc_root: Path = Path("/proc")) -> set[tuple[int, int, int]] | None:
    """``(major, minor, inode)`` of every file any process holds a lock on.

    Parsed from ``<proc_root>/locks`` (``N: FLOCK ADVISORY WRITE <pid>
    <maj>:<min>:<ino> ...``, major/minor in hex), which the kernel exposes
    for every process in this PID namespace regardless of owner.

    Returns:
        The locked-file set, or ``None`` when ``/proc/locks`` cannot be read —
        callers must then treat every file as live.
    """
    try:
        text = (proc_root / "locks").read_text()
    except OSError:
        return None
    locked: set[tuple[int, int, int]] = set()
    for line in text.splitlines():
        for field in line.split():
            parts = field.split(":")
            if len(parts) == _LOCKS_FILE_ID_PARTS and all(parts):
                with contextlib.suppress(ValueError):
                    locked.add((int(parts[0], 16), int(parts[1], 16), int(parts[2])))
                break
    return locked


def _clean_stale_fastrtps_shm(
    shm_dir: Path = Path("/dev/shm"), proc_root: Path = Path("/proc")
) -> tuple[int, int]:
    """Unlink the Fast-DDS shm files in ``shm_dir`` that no live process uses.

    A file is live when a process has it open or mapped
    (``_live_fastrtps_paths``) or holds a lock on it
    (``_locked_fastrtps_inodes``). Liveness is per group
    (``_fastrtps_group``): a segment or port and its ``_el``/``_sl`` lock
    files are kept or removed together. If ``/proc/locks`` is unreadable
    nothing is unlinked — never remove what could not be proven unused.
    Likewise outside the initial PID namespace (``_in_initial_pid_namespace``):
    there a containerised driver sharing ``/dev/shm`` is invisible, and
    unlinking its segments silences it.
    Files this user cannot unlink (another user's) are skipped, so this
    never escalates to ``sudo``. Cyclone/Zenoh deployments never call it.

    The directory is listed before ``/proc`` is scanned, so a file created
    during the scan is never a candidate. A process that opens an existing,
    otherwise-unused file between the scan and the unlink can still lose it.

    Args:
        shm_dir: Directory holding the Fast-DDS files.
        proc_root: procfs mount to read liveness from.

    Returns:
        ``(unlinked, kept_live)`` entry counts, for the readiness line.
    """
    if not shm_dir.is_dir():
        return 0, 0
    candidates = [e for e in shm_dir.iterdir() if e.name.startswith(_FASTDDS_SHM_PREFIXES)]
    if not candidates:
        return 0, 0
    if not _in_initial_pid_namespace(proc_root):
        return 0, len(candidates)
    locked = _locked_fastrtps_inodes(proc_root)
    if locked is None:
        return 0, len(candidates)
    real_dir = os.path.realpath(shm_dir)
    live_groups: set[str] = set()
    for entry in candidates:
        with contextlib.suppress(OSError):
            st = entry.stat()
            if (os.major(st.st_dev), os.minor(st.st_dev), st.st_ino) in locked:
                live_groups.add(_fastrtps_group(entry.name))
    # Every live participant flocks its lock files, so the cheap /proc/locks pass usually
    # proves every group live. Only when some group is still unproven is the full
    # /proc/*/fd + /proc/*/maps scan worth its cost (tens of thousands of maps lines on a
    # host running torch/CUDA jobs).
    if any(_fastrtps_group(e.name) not in live_groups for e in candidates):
        live_paths = _live_fastrtps_paths(proc_root)
        live_groups.update(
            _fastrtps_group(e.name)
            for e in candidates
            if os.path.join(real_dir, e.name) in live_paths
        )
    purged = kept = 0
    for entry in candidates:
        if _fastrtps_group(entry.name) in live_groups:
            kept += 1
            continue
        with contextlib.suppress(OSError):
            entry.unlink()
            purged += 1
    return purged, kept


def _preflight_depth_extrinsics(
    description: RobotDescription,
    overlays: Sequence[SensorOverlay],
    unit: str | None,
    scene_sensors: Sequence[SensorSpec] = (),
    *,
    estimated_camera: str | None = None,
) -> None:
    """Refuse a real world-voxel deploy whose depth camera mount nobody has declared.

    The kernel's world-voxel check places every obstacle through each cloud source's
    mount as the robot publishes it (``description`` already carries any unit
    ``SensorOverlay``), and OpenRAL does not measure that mount: the operator calibrates it
    and declares it in ``robots/<id>/robot.yaml`` with ``static_transform_calibrated: true``
    (or in a unit overlay) (``openral_core.depth_extrinsic.depth_extrinsic_problems``: a
    robot-mounted cloud source must have a measured pose, not a nominal one; a
    scene-mounted one must declare it in the scene). There is no override flag: the only
    other way past is an explicit ``--no-enable-octomap-kernel-check`` (no world check at
    all).

    Raises:
        ROSConfigError: a cloud source's mount is undeclared.
    """
    from openral_core import ROBOT_UNIT_ENV
    from openral_core.depth_extrinsic import (  # reason: keep numpy-free core import lazy
        depth_extrinsic_problems,
    )

    problems = depth_extrinsic_problems(
        description, overlays, scene_sensors, estimated_camera=estimated_camera
    )
    if problems:
        raise ROSConfigError(
            "the world-voxel check is on for a real deploy, but a depth camera's mount is not "
            "a measured calibration — every obstacle would be placed through a nominal "
            "pose:\n  "
            + "\n  ".join(problems)
            + "\nCalibrate it and set static_transform_xyz_rpy with "
            + "static_transform_calibrated: true under that sensor in "
            + (
                f"robots/<id>/units/{unit}.yaml"
                if unit
                else f"robots/<id>/robot.yaml (or a unit overlay selected with {ROBOT_UNIT_ENV} "
                "or the scene's robot_unit)"
            )
            + " (docs/tutorials/deploy/openarm-real-world-voxel-check.md, step 2)."
        )
    for spec in description.sensors:
        if spec.is_cloud_source:
            _console.print(
                f"  mount declared {'by unit ' + repr(unit) if unit else 'in the manifest'}: "
                f"{spec.name}"
            )


def _required_ros2_packages(invocation: LaunchInvocation) -> list[str]:
    """Build the package-list the preflight discovery check must validate.

    Pulled out of ``deploy_sim_command`` for line-count hygiene
    and so future opt-in bringup wrappers extend a single list.
    """
    pkgs = ["openral_rskill_ros", invocation.hal.package]
    if invocation.enable_slam:
        pkgs.append("openral_slam_bringup")
    if invocation.enable_nav2:
        pkgs.append("openral_nav2_bringup")
    if invocation.enable_foxglove:  # on with the dashboard: its 3D view proxies the bridge
        pkgs.append("foxglove_bridge")
    return pkgs


def assert_ros2_packages_discoverable(
    packages: Iterable[str],
    *,
    prefix_lookup: Callable[[str], str | None] = _ros2_pkg_prefix,
) -> None:
    """Raise ``ROSConfigError`` listing every ``pkg`` ``ros2`` cannot find.

    Catches the most common operator failure for ``openral deploy sim``:
    ``ros2`` itself is on PATH (so the system overlay is sourced) but
    the OpenRAL workspace overlay (``install/setup.bash``) is not, so
    ``ros2 launch`` can't find ``openral_rskill_ros`` or the
    ``openral_hal_node`` package. The same error fires for a stale build
    that simply hasn't included the requested HAL package yet.

    ``prefix_lookup`` is injectable so unit tests can drive the path
    with a deterministic fake without shelling out (CLAUDE.md §1.11
    process-boundary fake).
    """
    missing = [pkg for pkg in packages if prefix_lookup(pkg) is None]
    if not missing:
        return
    if missing == ["foxglove_bridge"]:  # a distro package, not the workspace overlay
        raise ROSConfigError(
            "ros2 cannot find 'foxglove_bridge', which the dashboard's 3D view needs. "
            "Install it (sudo apt install ros-$ROS_DISTRO-foxglove-bridge), or pass "
            "--no-foxglove to deploy without the 3D view."
        )
    quoted = ", ".join(repr(p) for p in missing)
    raise ROSConfigError(
        f"ros2 cannot find ROS package(s): {quoted}. The OpenRAL workspace "
        "overlay is not sourced (or the build is stale). From the repo root, "
        "run:\n"
        "  just ros2-build && source install/setup.bash\n"
        "then re-run ``openral deploy sim``. Note: the package is named "
        "``openral_rskill_ros`` (not ``rskill``) — the Python sub-package "
        "under ``python/rskill/`` is a different layer."
    )


def _preflight_scene_assets(config: Path | None) -> None:
    """Provision the scene's sim backend BEFORE ``ros2 launch``.

    Some backends do slow first-run setup (RoboCasa clones+downloads ~11 GB;
    Isaac Sim/RoboTwin build multi-GB sidecar venvs; RLBench/BEHAVIOR/VLABench
    need an externally-provisioned install). That work normally happens
    inside the scene factory, called from the HAL's ``on_configure`` —
    bounded at 300 s by ``tools/lifecycle_autostart.py``, while the nav2
    palette re-seed helper alongside it waits only 120 s for
    ``/navigate_to_pose``. On a fresh machine both helpers time out before a
    tens-of-minutes download finishes: the HAL never reaches ACTIVE and the
    reasoner's palette silently loses ``navigate_to_pose``, with no reported
    cause.

    Running it here, before the launch, makes it an ordinary foreground
    download against a TTY (so license banners / ``typer.confirm()`` are
    reachable) instead of hidden work on a lifecycle deadline.

    Which scenes need it is the backend's own declaration: each passes
    ``provision=`` to ``SCENES.register``, and the same callable runs on the
    build path, so preflight and build cannot drift. A scene with no hook
    (LIBERO, MetaWorld, ManiSkill3, native MuJoCo — pip installs, nothing to
    fetch) is a no-op. Idempotent and near-free once warm (each hook
    short-circuits on an install probe/readiness sentinel). Advisory: a
    provisioning failure is reported and the launch continues — the backend
    retries at ``on_configure`` and raises its own typed error there.

    Args:
        config: DeployScene YAML path, or None when the caller resolved the
            scene some other way (then this is a no-op).
    """
    if config is None:
        return
    try:
        from openral_core import DeployScene, load_scene_strict
    except ImportError:  # pragma: no cover - openral_core is a hard dep
        return
    try:
        scene_id = load_scene_strict(str(config), DeployScene).scene.id
    except (ROSConfigError, FileNotFoundError):
        # Scene errors are the launch resolver's to report, not ours.
        return

    try:
        # Importing the package fires `_register_backends()`, which is what
        # populates the provisioner table. Decoration-time imports are thin by
        # construction (the heavy backends load inside the factory bodies), so
        # this costs well under a second.
        from openral_sim import SCENES
    except ImportError:
        # No openral_sim in this env — the HAL will fail with its own
        # actionable error rather than us guessing at one.
        return

    provision = SCENES.provision(scene_id)
    if provision is None:
        return

    _console.print(
        f"[dim]preflight: provisioning the {scene_id!r} backend (a first run may "
        "clone repos and download several GB; cached afterwards)[/dim]"
    )
    try:
        provision()
    except Exception as exc:  # reason: advisory — the backend retries and raises typed
        _console.print(
            f"[yellow]preflight: could not provision {scene_id!r} ({exc}); "
            "continuing — the HAL will retry at on_configure[/yellow]"
        )


_HEAD_CAM_ENV = "OPENRAL_ROBOCASA_HEAD_CAM"
_HEAD_CAM_FEATURE_KEY = "observation.images.head"


def _apply_palette_head_cam(matched: Iterable[RSkillManifest]) -> bool:
    """Enable the synthetic RoboCasa ``head`` camera when the palette needs it.

    RoboCasa synthesises a forward egocentric ``head`` camera for navigation
    policies (``openral_sim.backends.robocasa.render_head_view``), gated on
    ``OPENRAL_ROBOCASA_HEAD_CAM`` because the robosuite scenes own no such
    camera and every manipulation run would otherwise pay for a second
    offscreen render — unset by default, which silently starved
    ``scenes/deploy/robocasa_navigate.yaml`` + InternVLA-N1 of
    ``observation.images.head`` (issue #91).

    Derived from the palette, not per-scene bookkeeping: if any
    capability-matched rSkill declares ``observation.images.head`` in
    ``sensors_required``, turn it on (setting ``os.environ`` here carries into
    the HAL via ``_prepare_launch_env``'s ``os.environ.copy()``). Matched
    against the capability-matched set rather than the post-drop dispatchable
    one — a nav skill blocked on missing extras costs one wasted render per
    step, cheaper than one that boots blind.

    An operator-set ``OPENRAL_ROBOCASA_HEAD_CAM`` always wins (including
    ``=0``, to force it off). Returns True iff this call turned it on.
    """
    if _HEAD_CAM_ENV in os.environ:
        return False
    if not any(
        sensor.vla_feature_key == _HEAD_CAM_FEATURE_KEY
        for manifest in matched
        for sensor in manifest.sensors_required
    ):
        return False
    os.environ[_HEAD_CAM_ENV] = "1"
    _console.print(
        f"[cyan]preflight:[/cyan] {_HEAD_CAM_ENV}=1 — a capability-matched rSkill "
        f"consumes {_HEAD_CAM_FEATURE_KEY} (RoboCasa renders the forward nav camera)."
    )
    return True


def _preflight_preload_rskill(
    preload_rskill_id: str,
    preload_rskill_revision: str = "",
    *,
    install_missing: bool = False,
) -> None:
    """Refuse the launch when the preloaded rSkill cannot load in this venv.

    The runner loads ``preload_rskill_id`` only after the graph is up, and on
    ``deploy run`` the graph coming up means the real HAL activating — the
    OpenArm steps both arms to zero. A venv missing the policy's packages then
    moves the arms for a deploy that rejects every goal (Thor, 2026-11-14:
    ``No module named 'accelerate'`` after a bare sync). Checked here, before
    bringup, with the same manifest resolve and import probe the runner and the
    palette preflight use.

    A manifest that does not resolve (Hub unreachable, gated repo) is a warning,
    not a refusal: the runner meets the same failure, logs ``preload_failed`` and
    stays up, so refusing here would take the dashboard down over a network blip.
    The resolve reads the Hub when online; set ``HF_HUB_OFFLINE=1`` on hosts whose
    Hub calls stall (Thor) to keep it cache-only.

    Args:
        preload_rskill_id: The scene's ``runtime.preload_rskill_id``; empty = no preload.
        preload_rskill_revision: The scene's ``runtime.preload_rskill_revision``;
            empty = the default branch.
        install_missing: Install the policy's groups and re-probe instead of
            refusing — ``deploy sim`` passes it when ``OPENRAL_AUTO_INSTALL_DEPS``
            allows, matching its palette preflight. ``deploy run`` never does.

    Raises:
        typer.Exit: The policy does not import (and was not installed), or its weights'
            license bars this commercial deployment.
    """
    if not preload_rskill_id:
        return
    from openral_rskill.loader import (
        check_deployment_license,
        intree_repo_root,
        load_rskill_manifest,
        manifest_paths_by_name,
        parse_rskill_manifest,
        resolve_rskill_local_dir,
        rSkill,
    )
    from openral_sim.policy_deps import (
        can_import_policy_manifest,
        manifest_install_groups,
        manifest_install_hint,
    )

    try:
        # Same order as the runner's resolver (deploy_e2e passes it the in-tree
        # rskills/ as search path): a manifest *named* the id under rskills/ wins,
        # whatever its directory; otherwise a pinned Hub id is read at that
        # revision; anything else (a path, an unpinned id) via load_rskill_manifest.
        repo_root = intree_repo_root()
        index = manifest_paths_by_name([repo_root / "rskills"]) if repo_root else {}
        if (local := index.get(preload_rskill_id)) is not None:
            manifest = parse_rskill_manifest(local, source=preload_rskill_id)
        elif preload_rskill_revision and resolve_rskill_local_dir(preload_rskill_id) is None:
            manifest, _ = rSkill.fetch_manifest(preload_rskill_id, revision=preload_rskill_revision)
        else:
            manifest = load_rskill_manifest(preload_rskill_id)
    except (ROSConfigError, ROSRuntimeError) as exc:  # a Hub outage: the runner says the same
        _console.print(
            f"[yellow]preflight:[/yellow] preload rSkill {preload_rskill_id!r} does not "
            f"resolve ({exc}); launching anyway — the runner will report the same failure."
        )
        return
    try:
        check_deployment_license(manifest)
    except ROSConfigError as exc:
        _console.print(f"[red]refusing to launch:[/red] preload rSkill: {exc}")
        raise typer.Exit(code=1) from exc
    ok, reason = can_import_policy_manifest(manifest)
    if ok:
        return
    groups = manifest_install_groups(manifest)
    if install_missing and groups and shutil.which("just") is not None:
        cmd = ["just", "sync", "--all-packages", "--inexact"]
        for group in groups:
            cmd += ["--group", group]
        _console.print(f"[cyan]running:[/cyan] {shlex.join(cmd)}")
        repo_root = repo_root_from(Path(__file__))
        if subprocess.run(cmd, check=False, cwd=str(repo_root)).returncode == 0:
            importlib.invalidate_caches()
            ok, reason = can_import_policy_manifest(manifest)
            if ok:
                return
    _console.print(
        f"[red]refusing to launch:[/red] preload rSkill {preload_rskill_id!r} "
        f"cannot load its policy: {reason}. "
        f"{manifest_install_hint(manifest)}"
    )
    raise typer.Exit(code=1)


def _preflight_palette_deps(  # noqa: PLR0912, PLR0915  # reason: linear flow — split would obscure the prompt → install → re-probe contract
    *,
    repo_root: Path,
    robot_yaml: Path,
    commercial_deployment: bool | None = None,
) -> None:
    """Prompt to install missing extras before the reasoner palette empties.

    Mirrors ``ReasonerNode._maybe_seed_palette_from_search_paths``:
    loads ``<repo_root>/rskills/*/rskill.yaml``, builds the
    capability-filtered ``ToolPalette``
    against the robot's ``RobotCapabilities``, then
    probes each capability-matching manifest's ``model_family`` for
    importability. Surfaces missing extras *before* the launch
    instead of letting the reasoner silently drop them at
    ``on_configure`` time (the operator only finds out via
    ``palette_empty`` ticks once everything is up).

    This is ADVISORY, not a gate. The reasoner ALREADY drops
    unimportable rSkills at ``on_configure``
    (``openral_sim.policy_deps.filter_importable_manifests``) and
    runs the importable remainder. The palette is robot-WIDE — a single
    franka config matches six model families (act / molmoact2 / pi05 /
    rldx / smolvla / xvla), so a partially-installed venv is the common
    case and demanding every family's extras to run ONE skill is the
    wrong contract. So we warn-and-drop, and hard-fail only when the
    palette would be left empty (nothing dispatchable).

    Behaviour (when ≥1 matching skill is blocked on missing extras):

    * default / ``OPENRAL_AUTO_INSTALL_DEPS=1`` → install the union of
      missing groups via ``just sync --all-packages --group …``
      (cwd=repo_root), re-probe, and continue. Same env var honoured by
      ``openral_sim._assets`` / ``openral_sim._deps``. A non-zero
      ``just sync`` is a real failure → ``typer.Exit``.
    * ``OPENRAL_AUTO_INSTALL_DEPS=0`` on a TTY → ``typer.confirm`` the
      same install; on yes install+re-probe; on no → drop blocked skills.
    * ``OPENRAL_AUTO_INSTALL_DEPS=0`` non-TTY → drop the blocked skills
      and proceed, printing the install command as a hint.
    * In every "proceed" path above: if EVERY matching skill is blocked
      (palette would be empty) → print the install command and
      ``typer.Exit(1)`` instead, since the graph could dispatch nothing.
    * No capability-matching skills are blocked → silent return.
    """
    from openral_core import RobotDescription, RSkillManifest, allowed_rskills_from_env
    from openral_reasoner.palette import build_tool_palette
    from openral_sim.policy_deps import (
        can_import_policy_manifest,
        manifest_install_groups,
        manifest_install_hint,
    )

    rskills_dir = repo_root / "rskills"
    manifest_paths = sorted(rskills_dir.glob("*/rskill.yaml"))
    if not manifest_paths:
        return

    try:
        description = RobotDescription.from_yaml(str(robot_yaml))
    except (OSError, ValueError):
        # Robot.yaml will fail loudly downstream — don't double-report here.
        return

    manifests: list[RSkillManifest] = []
    for path in manifest_paths:
        try:
            manifests.append(RSkillManifest.from_yaml(str(path)))
        except (OSError, ValueError):
            # Same "skip unloadable" behaviour as the reasoner seed.
            continue

    matching = build_tool_palette(
        installed_skills=manifests,
        robot_capabilities=description.capabilities,
        commercial_deployment=commercial_deployment,
        allowed_rskill_ids=allowed_rskills_from_env(),
    )
    matching_ids = matching.execute_rskill_ids
    if not matching_ids:
        # Palette would be empty for capability / role / license reasons,
        # not deps. Reasoner already logs this clearly at on_configure.
        return

    # Both entrypoints route their palette build through here, so this is the
    # one place that knows what the reasoner may dispatch before launch.
    matched_names = set(matching_ids)
    _apply_palette_head_cam(m for m in manifests if m.name in matched_names)

    blocked: list[tuple[str, str]] = []  # (manifest_name, model_family)
    install_groups: set[str] = set()
    for m in manifests:
        if m.name not in matching_ids:
            continue
        family = getattr(m, "model_family", None) or ""
        ok, _ = can_import_policy_manifest(m)
        if ok:
            continue
        blocked.append((m.name, family))
        install_groups.update(manifest_install_groups(m))

    if not blocked:
        return

    _console.print()
    _console.print(
        f"[yellow]preflight:[/yellow] {len(blocked)} of "
        f"{len(matching_ids)} capability-matched rSkill(s) are missing "
        "Python extras:"
    )
    for name, family in blocked:
        _console.print(f"  • {name}  (model_family={family!r})")
        manifest = next(item for item in manifests if item.name == name)
        _console.print(f"      {manifest_install_hint(manifest)}")

    install_cmd: list[str] | None = None
    if install_groups:
        groups_argv: list[str] = []
        for g in sorted(install_groups):
            groups_argv.extend(["--group", g])
        # Route through ``just sync`` (not bare ``uv sync``):
        #   1. ``--all-packages`` is required — without it ``uv sync --group
        #      <X>`` uninstalls the workspace members (openral-core, ...) and
        #      the next ROS launch fails with ``No module named
        #      'openral_core'`` (the exact symptom this preflight prevents).
        #   2. The libero/robocasa groups pull in ``hf-libero==0.1.3``, whose
        #      sdist installs both modern and legacy uninstall metadata;
        #      ``just sync`` repairs that via
        #      ``scripts/repair_hf_libero_install.py`` so the next
        #      ``uv sync --all-packages`` doesn't bail with ``Unable to
        #      uninstall hf-libero==0.1.3``.
        #   3. ``--inexact`` makes the install additive — without it, ``uv
        #      sync --group <X>`` exact-matches the group set and uninstalls
        #      run-critical packages from sibling groups (``timm``/omdet,
        #      ``robosuite``/robocasa, rldx's ``pyzmq``/``msgpack``). Observed:
        #      installing the rldx extras wiped ``timm``, breaking the OmDet
        #      detector every frame — ``/openral/perception/objects`` stayed
        #      empty (issue #12). ``openral_sim._deps._robocasa_kitchen_plan``
        #      already uses ``--inexact`` for the same reason.
        install_cmd = ["just", "sync", "--all-packages", "--inexact", *groups_argv]

    # Install by default; set OPENRAL_AUTO_INSTALL_DEPS=0 to prompt on a
    # TTY or skip on non-TTY (honoured by openral_sim._assets / _deps).
    auto_install = os.environ.get("OPENRAL_AUTO_INSTALL_DEPS", "1") == "1"
    is_interactive = sys.stdin.isatty() and sys.stdout.isatty()
    attempt_install = install_cmd is not None and (
        auto_install
        or (
            is_interactive
            and typer.confirm(
                f"Install missing extras now with `{shlex.join(install_cmd)}`?",
                default=True,
            )
        )
    )

    if attempt_install:
        assert install_cmd is not None  # narrowed by attempt_install guard
        # Checked only when installing (OPENRAL_AUTO_INSTALL_DEPS=0 skips the
        # install and so never needs it): `just` is a separate binary from the workspace's
        # `uv`, and a rig provisioned without it fails here with a bare
        # `FileNotFoundError: 'just'` from subprocess — a traceback that names
        # neither the missing tool's purpose nor how to get it. Observed on the
        # lab Thor, whose deploy died after a clean build for want of one
        # `uv tool install`.
        if shutil.which("just") is None:
            raise ROSConfigError(
                f"this deploy needs extras {sorted(install_groups)} installed, which "
                "goes through `just sync` — and `just` is not on PATH. Install it with "
                "`uv tool install rust-just` (then ensure ~/.local/bin is on PATH), or "
                "set OPENRAL_AUTO_INSTALL_DEPS=0 to skip the install and launch with "
                "whatever is already in the venv. Refusing rather than dropping to a "
                "bare `uv sync`, which without --all-packages uninstalls the workspace "
                "members and breaks the launch it was meant to enable."
            )
        # Propagate the operator's install-consent to the launched graph. The
        # scene backend's on_configure asset/dep install (openral_sim._assets,
        # gated on OPENRAL_AUTO_INSTALL_DEPS) must then proceed WITHOUT a second
        # prompt — otherwise the graph blocks before the MuJoCo viewer opens and
        # the operator is forced to set the env var by hand. run_launch_invocation
        # builds the launch env via os.environ.copy(), so setting it here carries
        # the single "yes, install" answer to every downstream group/asset install,
        # not just this rSkill-extras step.
        os.environ["OPENRAL_AUTO_INSTALL_DEPS"] = "1"
        _console.print(f"[cyan]running:[/cyan] {shlex.join(install_cmd)}")
        # cwd=repo_root so ``just`` resolves the workspace ``Justfile``
        # regardless of where the user invoked ``openral deploy sim`` from.
        completed = subprocess.run(install_cmd, check=False, cwd=str(repo_root))
        if completed.returncode != 0:
            # The operator explicitly asked to install (env var / confirm)
            # and it failed — surface it, don't silently drop and boot a
            # degraded graph.
            _console.print(
                f"[red]uv sync failed (exit {completed.returncode}).[/red] "
                "Fix the install and re-run ``openral deploy sim``."
            )
            raise typer.Exit(code=completed.returncode)
        # Flush importer caches so the freshly-installed packages are
        # discoverable on the re-probe (the .venv is the same one this
        # process runs from; new files on disk need an invalidate to
        # show up via PathFinder), then recompute the blocked set.
        importlib.invalidate_caches()
        blocked = [
            (name, family)
            for name, family in blocked
            if not can_import_policy_manifest(
                next(manifest for manifest in manifests if manifest.name == name)
            )[0]
        ]
        if not blocked:
            _console.print("[green]preflight:[/green] extras installed; continuing launch.")
            return
        # Partial success — fall through to the drop/empty decision with
        # the reduced ``blocked`` set.

    # We did NOT fully resolve the missing extras (declined / non-TTY /
    # no install command / partial install). Preflight is advisory: drop
    # the blocked skills and proceed so the reasoner runs the importable
    # remainder — UNLESS that remainder is empty, in which case the graph
    # could dispatch nothing and we fail fast with the install command.
    kept_count = len(matching_ids) - len(blocked)
    if kept_count <= 0:
        _console.print()
        if install_cmd is not None:
            _console.print(
                "[red]preflight failed:[/red] every capability-matched rSkill is "
                "blocked on missing extras — the reasoner palette would be empty. "
                f"Install them:\n  {shlex.join(install_cmd)}"
            )
        else:
            _console.print(
                "[red]preflight failed:[/red] every capability-matched rSkill is "
                "blocked — see per-skill hints above."
            )
        raise typer.Exit(code=1)

    _console.print()
    _console.print(
        f"[yellow]preflight:[/yellow] proceeding — {len(blocked)} skill(s) will be "
        f"dropped from the reasoner palette; {kept_count} remain dispatchable."
    )
    if install_cmd is not None:
        _console.print(f"  to enable the dropped skill(s): {shlex.join(install_cmd)}")


def deploy_sim_command(
    config: Path = typer.Option(  # reason: typer Option idiom
        ...,
        "--config",
        "-c",
        exists=True,
        readable=True,
        dir_okay=False,
        help=(
            "Path to a DeployScene YAML (scenes/deploy/, scene + optional "
            "robot, no task). Strict: SimScene / BenchmarkScene YAMLs are "
            "rejected with a redirect to `openral sim run` / "
            "`openral benchmark scene`."
        ),
    ),
    robot: str | None = typer.Option(
        None,
        "--robot",
        help=(
            "Override the DeployScene's ``robot_id``. Required when the YAML omits ``robot_id``."
        ),
    ),
    dashboard_port: int = typer.Option(
        4318,
        "--dashboard-port",
        help="OTLP/HTTP port passed through to the launch's dashboard child.",
    ),
    reset_to_pose_service: str | None = typer.Option(
        None,
        "--reset-to-pose-service",
        help=("Deprecated and ignored; startup motion uses kernel-checked actions."),
    ),
    approach_skill_id: str | None = typer.Option(
        None,
        "--approach-skill-id",
        help=(
            "MoveIt approach rSkill URI (e.g. "
            "``OpenRAL/rskill-moveit-multi-motion``). When set, the runner plans a "
            "collision-free MoveGroup motion to each skill's starting_pose "
            "instead of the checked joint ramp (needs a running move_group)."
        ),
    ),
    dataset_out: str | None = typer.Option(
        None,
        "--dataset-out",
        help=(
            "record the deploy session (proprio + action + camera "
            "frames + episode markers) to this rosbag2 mcap FILE (not a bag "
            "directory): its parent must exist and the file must not. "
            "Recording is segmented by episode markers, which only an "
            "EXECUTING rSkill emits — a session where every dispatch is "
            "rejected writes no file (reported as "
            "`dataset_recorder.nothing_recorded` at shutdown). Convert to a "
            "LeRobotDataset v3 offline with `openral dataset from-bag`. Empty "
            "disables recording."
        ),
    ),
    dataset_repo_id: str | None = typer.Option(
        None,
        "--dataset-repo-id",
        help="repo_id for the recorded dataset (default openral/dataset-<robot>).",
    ),
    dataset_license: str | None = typer.Option(
        None,
        "--dataset-license",
        help="SPDX license carried into `openral dataset from-bag` (default CC-BY-4.0).",
    ),
    hal: list[str] = typer.Option(  # reason: typer Option idiom
        None,
        "--hal",
        help=(
            "Per-robot HAL parameter override, ``key=value`` (repeatable). "
            "Value is parsed as JSON when possible (so ``--hal "
            "viewer_enabled=false`` works); otherwise treated as a string. "
            "Overrides the DeployScene's ``hal.defaults`` and the manifest's "
            "``hal.parameters.defaults``; every key also reaches the HAL "
            "constructor via ``hal_transport_json``."
        ),
    ),
    runtime: list[str] = typer.Option(  # reason: typer Option idiom
        None,
        "--runtime",
        help=(
            "Override a ``DeployRuntime`` field of the scene, ``key=value`` (repeatable, "
            "JSON-parsed like ``--hal``), re-validated whole; the scene file is untouched. "
            "E.g. ``--runtime object_tracking=tracking --runtime grounding_wait_s=8``."
        ),
    ),
    enable_slam: bool | None = typer.Option(
        None,
        "--enable-slam/--no-enable-slam",
        help=(
            "bring up slam_toolbox as a Reasoner-managed "
            "background service. **Auto by default**: enabled when the "
            "robot's manifest declares ``capabilities.has_lidar: true``. "
            "Pass ``--enable-slam`` / ``--no-enable-slam`` to override the "
            "manifest. The launcher auto-transitions slam_toolbox to "
            "INACTIVE; the Reasoner promotes to ACTIVE via "
            'LifecycleTransitionTool(node="/openral_slam_toolbox"). '
            "Requires ros-${ROS_DISTRO}-slam-toolbox apt-installed and "
            "the openral_slam_bringup package colcon-built in the "
            "workspace."
        ),
    ),
    enable_nav2: bool | None = typer.Option(
        None,
        "--enable-nav2/--no-enable-nav2",
        help=(
            "bring up the Nav2 navigation stack so the "
            "``OpenRAL/rskill-nav2-mobile_base-navigate_to_pose`` wrapped-action "
            "rSkill has a ``/navigate_to_pose`` server to dispatch to. "
            "**Auto by default**: tracks ``--enable-slam`` (lidar-"
            "equipped robots need a planner to consume the map). "
            "Requires ros-${ROS_DISTRO}-nav2-bringup apt-installed "
            "and the openral_nav2_bringup package colcon-built."
        ),
    ),
    object_detector_locator: list[str] | None = typer.Option(
        None,
        "--object-detector-locator",
        help=(
            "on-demand open-vocab locator to bring up alongside the "
            "continuous detector (repeatable). A manifest path or a short alias "
            "(e.g. 'omdet-turbo-locator', 'locateanything-3b-nf4'). Each becomes a "
            "namespaced locate_in_view node the reasoner picks via the tool's "
            "'detector' field. Default = omdet-turbo-locator when the detector is "
            "on and the omdet deps are present; LocateAnything is opt-in (NVIDIA "
            "non-commercial, 5 GB VRAM, needs the sidecar venv), as is "
            "'open-vision-banana-4b' (FLUX non-commercial, referring segmentation, "
            "seconds per query)."
        ),
    ),
    enable_octomap: bool | None = typer.Option(
        None,
        "--enable-octomap/--no-enable-octomap",
        help=(
            "bring up the world-collision perception leg: "
            "octomap_server (3-D OcTree from the HAL's depth PointCloud2) "
            "+ openral_octomap_bridge (octree → /openral/world_voxels) + "
            "the C++ safety kernel's capsule-vs-voxel check. **Auto by "
            "default**: enabled when the robot manifest declares a depth "
            "SensorSpec. Requires ros-${ROS_DISTRO}-octomap-server "
            "apt-installed and the openral_octomap_bridge package "
            "colcon-built."
        ),
    ),
    enable_octomap_kernel_check: bool | None = typer.Option(
        None,
        "--enable-octomap-kernel-check/--no-enable-octomap-kernel-check",
        help=(
            "When --no-enable-octomap-kernel-check, the octomap "
            "perception leg still publishes /openral/world_voxels (so the "
            "world-state object-lift works) but the C++ safety kernel's "
            "capsule-vs-voxel check stays OFF (its --no-enable-octomap posture: "
            "envelope + self-collision only). Use with --enable-octomap to let "
            "perception use the world map without the dense-scene false-positive "
            "E-stop. Unset = the scene's runtime block, else on (bundled "
            "world-collision-leg behaviour)."
        ),
    ),
    enable_object_detector: bool | None = typer.Option(
        None,
        "--object-detector/--no-object-detector",
        help=(
            "bring up the ROS-Image object detector "
            "(openral_perception_ros/ros_image_detector_node): publishes "
            "ObjectsMetadata to /openral/perception/objects, which the "
            "world-state node's object-lift raises into /openral/world_voxels. "
            "**On by default** (unset = the scene's runtime block, else on). "
            "The default backend is the open-vocabulary "
            "omdet-turbo-indoor continuous detector (falls back to the in-tree "
            "RT-DETR COCO ONNX when the omdet deps are absent). Pass "
            "--no-object-detector to turn the leg off. Requires the "
            "openral_perception_ros package colcon-built."
        ),
    ),
    object_detector_onnx: Path | None = typer.Option(
        None,
        "--object-detector-onnx",
        help=(
            "path to the RT-DETR ONNX weights for the legacy / "
            "fallback detector path. Defaults to the in-tree "
            "rskills/rtdetr-coco-r18/model.onnx. Passing a path explicitly "
            "selects the fixed-label RT-DETR backend over the omdet default."
        ),
    ),
    object_detector_manifest: str | None = typer.Option(
        None,
        "--object-detector-manifest",
        help=(
            "path to a kind:detector rSkill manifest "
            "(e.g. rskills/locateanything-3b-nf4/rskill.yaml) or an rskills/ alias "
            "(e.g. sam3-continuous). When set, the "
            "detector node is manifest-driven: runtime:pytorch brings up the "
            "open-vocabulary LocateAnything VLM sidecar; runtime:onnx uses "
            "RT-DETR. A manifest path auto-enables the detector leg (no ONNX "
            "file needed). The VLM sidecar needs an isolated transformers==4.57.1 "
            "venv (OPENRAL_LOCATEANYTHING_SIDECAR_VENV). Its weights are non-commercial: "
            "with OPENRAL_COMMERCIAL_DEPLOYMENT=1 it also needs "
            "OPENRAL_ALLOW_NONCOMMERCIAL=1."
        ),
    ),
    object_detector_query: str | None = typer.Option(
        None,
        "--object-detector-query",
        help=(
            "initial open-vocabulary query for a VLM "
            "detector (e.g. 'red mug'). Empty = the manifest's detector.labels "
            "default. Retarget live by publishing a std_msgs/String to "
            "/openral/perception/detector_query."
        ),
    ),
    enable_reward_monitor: bool | None = typer.Option(
        None,
        "--enable-reward-monitor/--no-enable-reward-monitor",
        help=(
            "bring up the Robometer reward monitor "
            "(openral_perception_ros/reward_monitor_node) PARALLEL to the VLA: it "
            "buffers the agentview RGB stream and serves "
            "/openral/perception/query_task_progress, and the reasoner is told "
            "task_progress_available=True so its LLM may poll per-frame "
            "progress/success whenever it sees fit. Advisory-only. Unset = the "
            "scene's runtime block, else off. "
            "Needs the openral_perception_ros package colcon-built and "
            "Robometer/TOPReward deps in the current env; "
            "co-resident with a VLA wants a small NF4 VLA on an 8 GB GPU (~3.3 GB)."
        ),
    ),
    enable_scene_vlm: bool | None = typer.Option(
        None,
        "--enable-scene-vlm/--no-enable-scene-vlm",
        help=(
            "bring up the scene-VLM query service "
            "(openral_perception_ros/scene_vlm_node) alongside the detectors: it "
            "caches every manifest RGB camera's latest frame and serves "
            "/openral/perception/query_scene, and the reasoner is told "
            "scene_query_available=True so its LLM may ask open-ended questions "
            "about the current view ('has the robot grasped the mug?'). Read-only. "
            "Unset = the scene's runtime block, else off. "
            "Needs the openral_perception_ros package colcon-built and the Qwen VLM "
            "sidecar provisionable (~3 GB VRAM co-resident)."
        ),
    ),
    enable_critic: bool | None = typer.Option(
        None,
        "--enable-critic/--no-enable-critic",
        help=(
            "bring up the Tier-C critic producer "
            "(openral_reasoner_ros/critic_producer_node). It watches the generic "
            "/openral/critic/score topic that reward models publish (Robometer, a "
            "future SARM, success classifiers) and emits a Tier-C FailureTrigger on "
            "/openral/failure/critic when a critic stalls — the reasoner already maps "
            "that to a forced Tier-C tick (replanning). Advisory-only. Unset = "
            "the scene's runtime block, else off."
        ),
    ),
    reward_monitor_manifest: str | None = typer.Option(
        None,
        "--reward-monitor-manifest",
        help=(
            "path to a kind:reward rSkill manifest. Empty defaults to "
            "the in-tree rskills/robometer-4b/rskill.yaml. weights_uri may be "
            "hf://org/repo or local:///abs/path (a pre-quantized NF4 checkpoint "
            "loaded directly as 4-bit). Ignored unless --enable-reward-monitor."
        ),
    ),
    reward_monitor_task: str | None = typer.Option(
        None,
        "--reward-monitor-task",
        help=(
            "default task instruction the reward monitor scores when a "
            "query leaves task empty. The reasoner normally passes the active task "
            "per query. Ignored unless --enable-reward-monitor."
        ),
    ),
    spatial_memory_ingest: bool | None = typer.Option(
        None,
        "--spatial-memory-ingest/--no-spatial-memory-ingest",
        help=(
            "have the reasoner accumulate a durable "
            "SpatialMemory from the object-lift producer's "
            "WorldState.detected_objects so recall_object recalls what the robot "
            "has seen, and the dashboard shows a scene-objects card + SLAM-map "
            "markers. **Auto by default**: enabled whenever the object "
            "detector is."
        ),
    ),
    memory_dir: str | None = typer.Option(
        None,
        "--memory-dir",
        help=(
            "path to a deploy memory bundle directory. The reasoner "
            "loads MEMORY.md (semantic memory + memory_write/search tools) from it; "
            "if the dir also holds scene_graph.json it preloads the 3D world-state "
            "graph (recall_object), and if it holds map.yaml a nav2 map_server seeds "
            "the 2D occupancy grid. The dir must exist (the robot writes MEMORY.md "
            "into it). Overrides the DeployScene's own memory_dir."
        ),
    ),
    dashboard: bool = typer.Option(
        True,
        "--dashboard/--no-dashboard",
        help=(
            "Auto-spawn the live observability dashboard alongside "
            "``ros2 launch`` and point OTLP exporters at it. Default: "
            "on. The dashboard binds to ``--dashboard-port`` (default "
            "4318) and serves the OpenRAL UI + OTLP/HTTP receiver. "
            "``--no-dashboard`` is a true headless mode: the dashboard "
            "child is skipped AND ``OTEL_EXPORTER_OTLP_ENDPOINT`` is "
            "omitted from every node's env, so the OTel SDK short-"
            "circuits to no-op (no BatchSpanProcessor → no shutdown "
            "stall on dead-port retries). Set ``OTEL_EXPORTER_OTLP_"
            "ENDPOINT`` in the parent shell to forward to an external "
            "collector instead."
        ),
    ),
    foxglove: bool | None = typer.Option(
        None,
        "--foxglove/--no-foxglove",
        help=(
            "spawn the read-only Foxglove WebSocket bridge "
            "as part of the deploy-sim runtime graph. Default: on whenever the "
            "dashboard is (its 3D view proxies the bridge at /ws). "
            "Foxglove Studio can also connect via "
            "``ws://127.0.0.1:<foxglove-port>`` to see live cameras, "
            "joint states, /tf, and the navigation map. **View-only** "
            "(cannot actuate the robot): ``clientPublish``, "
            "``services``, and ``parameters`` capabilities are omitted "
            "from the bridge. Only Bucket-1 topics are exposed "
            "(safety/e-stop/action topics are never forwarded). "
            "Requires ``foxglove_bridge`` installed in the workspace "
            "(ros-${ROS_DISTRO}-foxglove-bridge)."
        ),
    ),
    foxglove_port: int = typer.Option(
        8765,
        "--foxglove-port",
        help=(
            "Foxglove WebSocket port (ws://127.0.0.1:<port>). "
            "Default 8765 (the foxglove_bridge upstream default). "
            "Ignored when the bridge is off."
        ),
    ),
    initial_task: str | None = typer.Option(
        None,
        "--initial-task",
        help=(
            "Single natural-language goal the reasoner decomposes into ordered subtasks "
            "via ``decompose_mission``, e.g. ``--initial-task 'pick the bowl and place "
            "it on the plate, then push the mug back'``. Passed as "
            "``initial_task_prompt`` to the launch. When omitted, no startup prompt is "
            "set and the reasoner idles until a manual ``openral prompt`` or dashboard "
            "prompt arrives."
        ),
    ),
    dry_run: bool = typer.Option(
        False,
        "--dry-run",
        help=(
            "Print the resolved ``ros2 launch`` argv + HAL params and exit "
            "without writing the HAL params temp file or shelling out."
        ),
    ),
    rskill_install: bool = typer.Option(
        True,
        "--rskill-install/--no-rskill-install",
        help=(
            "Install the rSkills on this robot's openral.com list (OPENRAL_RSKILLS) that "
            "aren't installed yet, permissive licences only (default on; "
            "OPENRAL_RSKILL_AUTO_INSTALL=0 also turns it off)."
        ),
    ),
) -> None:
    r"""Boot the full ROS graph against a robot's digital-twin HAL.

    Example::

        openral deploy sim --config scenes/deploy/openarm_tabletop.yaml
        openral deploy sim --config scenes/deploy/openarm_tabletop.yaml \
                       --hal viewer_enabled=false
    """
    try:
        overrides = _parse_hal_overrides(hal)
        invocation = resolve_launch_invocation(
            config=config,
            runtime_overrides=_parse_hal_overrides(runtime),
            robot_override=robot,
            dashboard_port=dashboard_port,
            reset_to_pose_service=reset_to_pose_service,
            approach_skill_id=approach_skill_id,
            dataset_out=dataset_out,
            dataset_repo_id=dataset_repo_id,
            dataset_license=dataset_license,
            hal_param_overrides=overrides,
            enable_slam=enable_slam,
            enable_nav2=enable_nav2,
            enable_octomap=enable_octomap,
            enable_octomap_kernel_check=enable_octomap_kernel_check,
            enable_object_detector=enable_object_detector,
            object_detector_onnx=object_detector_onnx,
            object_detector_manifest=object_detector_manifest,
            object_detector_query=object_detector_query,
            enable_reward_monitor=enable_reward_monitor,
            reward_monitor_manifest=reward_monitor_manifest,
            reward_monitor_task=reward_monitor_task,
            enable_critic=enable_critic,
            enable_scene_vlm=enable_scene_vlm,
            object_detector_locators=object_detector_locator,
            spatial_memory_ingest=spatial_memory_ingest,
            memory_dir=memory_dir,
            enable_dashboard=dashboard,
            enable_foxglove=foxglove,
            foxglove_port=foxglove_port,
            initial_task_prompt=initial_task,
            rskill_auto_install=rskill_install and not dry_run,
        )
    except ROSConfigError as exc:
        _console.print(f"[red]config error:[/red] {escape(str(exc))}")
        raise typer.Exit(code=1) from exc

    _console.print(
        f"[cyan]deploy sim[/cyan] → robot=[bold]{invocation.robot_id}[/bold] "
        f"(manifest.name=[bold]{invocation.robot_manifest_name}[/bold]) "
        f"hal_package=[bold]{invocation.hal.package}[/bold] "
        f"hal_node_name=[bold]{invocation.hal.node_name}[/bold]"
    )
    _console.print(f"  robot_yaml:    {invocation.robot_yaml}")
    _console.print(f"  approach_skill:   {invocation.approach_skill_id or '(checked joint ramp)'}")
    _console.print(f"  hal_params:    {invocation.hal_params}")
    _console.print(
        "  slam:          "
        + (
            "[green]enabled[/green] (auto from robot.capabilities.has_lidar — "
            "Reasoner drives → ACTIVE via LifecycleTransitionTool)"
            if invocation.enable_slam
            else "[dim]disabled[/dim] (robot.capabilities.has_lidar=false; "
            "pass --enable-slam to force on)"
        )
    )
    _console.print(
        "  nav2:          "
        + (
            "[green]enabled[/green] (Nav2 advertises /navigate_to_pose; "
            "Reasoner dispatches OpenRAL/rskill-nav2-mobile_base-navigate_to_pose)"
            if invocation.enable_nav2
            else "[dim]disabled[/dim] (tracks --enable-slam; pass --enable-nav2 to force on)"
        )
    )
    _console.print(
        "  octomap:       "
        + (
            "[green]enabled[/green] (octomap_server + bridge → "
            "/openral/world_voxels; kernel voxel check on when the robot "
            "has collision capsules)"
            if invocation.enable_octomap
            else "[dim]disabled[/dim] (no depth SensorSpec; pass --enable-octomap to force on)"
        )
    )
    _console.print(
        "  detector:      "
        + (
            f"[green]enabled[/green] (ros_image_detector_node → "
            f"/openral/perception/objects → object-lift; onnx="
            f"{invocation.object_detector_onnx})"
            if invocation.enable_object_detector
            else "[dim]disabled[/dim] (onnx weights not found at "
            f"{invocation.object_detector_onnx}; pass --enable-object-detector "
            "to force on)"
        )
    )
    _console.print(
        "  dashboard:     "
        + (
            f"[green]auto-spawn[/green] at http://127.0.0.1:{dashboard_port}/"
            if dashboard
            else "[dim]disabled[/dim] (pass --dashboard to auto-spawn)"
        )
    )
    _console.print(
        "  foxglove:      "
        + (
            f"[green]enabled[/green] (view-only, cannot actuate) at ws://127.0.0.1:{foxglove_port}"
            if (dashboard if foxglove is None else foxglove)
            else "[dim]disabled[/dim] (pass --foxglove to enable read-only live scene view)"
        )
    )
    _console.print("  envelope:      synthesised at launch time from robot.yaml (no envelope file)")
    _console.print(
        "  startup_prompt: "
        + (
            f"[green]{invocation.initial_task_prompt!r}[/green] "
            "(from --initial-task; delivered to reasoner at activate)"
            if invocation.initial_task_prompt
            else "[dim](none — reasoner idles until openral prompt or dashboard)[/dim]"
        )
    )

    if dry_run:
        printed = [
            arg.replace("HAL_PARAMS_FILE_PLACEHOLDER", "<hal-params-tmp>")
            for arg in invocation.argv_template
        ]
        _console.print(f"  argv: {shlex.join(printed)}")
        return

    if shutil.which("ros2") is None:
        _console.print(
            "[red]ros2 not found on PATH.[/red] Source your ROS 2 install "
            "(e.g. ``source /opt/ros/jazzy/setup.bash``) and the OpenRAL "
            "workspace overlay (``source install/setup.bash``) before "
            "``openral deploy sim``."
        )
        raise typer.Exit(code=1)

    # Pre-flight: ``ros2`` is on PATH, but is the OpenRAL workspace
    # overlay sourced and current? ``ros2 launch`` would otherwise fail
    # with a terse "Package 'openral_rskill_ros' not found, searching:
    # ['/opt/ros/jazzy']" — the same wording for missing overlay AND
    # for a stale build that omits the HAL. Catch both up front.
    try:
        assert_ros2_packages_discoverable(_required_ros2_packages(invocation))
    except ROSConfigError as exc:
        _console.print(f"[red]config error:[/red] {escape(str(exc))}")
        raise typer.Exit(code=1) from exc

    # Provision the scene's sim backend now, not inside the HAL's
    # ``on_configure``. Deliberately AFTER the overlay check above, so a
    # missing ``openral_rskill_ros`` fails in a second instead of after an
    # 11 GB download. See ``_preflight_scene_assets``.
    _preflight_scene_assets(config)

    try:
        domain_hold = _reap_orphans_with_log()
    except ROSConfigError as exc:
        _console.print(f"[red]refusing to launch:[/red] {escape(str(exc))}")
        raise typer.Exit(code=1) from exc
    try:
        _launch_sim_held(invocation, domain_hold)
    finally:
        if domain_hold is not None:  # also of a start that was refused: a prompt lives on
            domain_hold.close()


def _launch_sim_held(invocation: LaunchInvocation, domain_hold: socket.socket | None) -> None:
    """The rest of ``deploy_sim_command``, which closes ``domain_hold`` whatever happens here."""
    # Probe the in-tree rSkill registry against this robot's
    # capabilities. If every capability-matching skill is blocked by a
    # missing extras group, prompt-and-install on a TTY, or fail with
    # the install command non-interactively. Without this the reasoner
    # silently degrades to ``palette_empty`` ticks once everything is
    # up — the user gets a running but useless deploy.
    _preflight_palette_deps(
        repo_root=repo_root_from(Path(__file__)),
        robot_yaml=Path(invocation.robot_yaml),
    )
    _preflight_preload_rskill(
        invocation.preload_rskill_id,
        invocation.preload_rskill_revision,
        install_missing=os.environ.get("OPENRAL_AUTO_INSTALL_DEPS", "1") == "1",
    )

    # VLA↔reward VRAM pair preflight. A VLA must run with its reward
    # model resident; verify the pair fits the GPU BEFORE bringing up
    # ROS. No-op unless the reward monitor is active and the GPU budget is readable;
    # hard-exits (before launch) when no capability-matched VLA can co-reside with
    # the reward model.
    vram_refused: list[str] = []
    if invocation.enable_reward_monitor and invocation.reward_monitor_manifest:
        from openral_core import RobotDescription

        vram_refused = _preflight_reward_vram_fit(
            repo_root=repo_root_from(Path(__file__)),
            description=RobotDescription.from_yaml(str(invocation.robot_yaml)),
            reward_manifest_path=invocation.reward_monitor_manifest,
            gpu_budget_gb=_detect_gpu_free_vram_gb(),
        )

    # Write the ephemeral HAL params YAML (lifetime = subprocess) and
    # substitute its path into argv. ROS 2 parameter YAML uses the
    # ``/**`` wildcard so the file binds against the HAL's node name
    # regardless of robot. SIM115's "use a context manager" doesn't
    # fit — the file must outlive the Python ``with`` block so the
    # spawned HAL process can open it.
    hal_params_tmp = tempfile.NamedTemporaryFile(  # noqa: SIM115  # reason: HAL reads after this scope
        mode="w",
        prefix=f"openral-hal-params-{invocation.robot_id}-",
        suffix=".yaml",
        delete=False,
        encoding="utf-8",
    )
    try:
        yaml.safe_dump(
            {"/**": {"ros__parameters": invocation.hal_params}},
            hal_params_tmp,
            sort_keys=False,
        )
        hal_params_tmp.close()

        argv = [
            arg.replace("HAL_PARAMS_FILE_PLACEHOLDER", hal_params_tmp.name)
            for arg in invocation.argv_template
        ] + _vram_refused_launch_args(vram_refused)
        _console.print(f"  hal_params_tmp:{hal_params_tmp.name}")
        _console.print(f"  argv: {shlex.join(argv)}")

        # `ros2 launch` runs under the system Python by default; deferred
        # imports (openral_core, openral_safety) live in the workspace venv.
        # Export `OPENRAL_VENV_SITE` (the launch file processes editable
        # .pth files via `site.addsitedir` keyed on it) alongside PYTHONPATH,
        # and prepend the venv's bin dir to PATH so `#!/usr/bin/env python3`
        # shebangs on spawned nodes resolve to the venv interpreter — the
        # only one that processes .pth files via site.py at startup
        # (PYTHONPATH alone does not trigger that).
        try:
            venv_env = _prepare_launch_env(
                hal_mode=invocation.hal_mode, robot_id=invocation.robot_id
            )
        # A plugin's safety refusal ends the start too, said and not as a traceback.
        except (ROSConfigError, ROSSafetyViolation) as exc:
            _console.print(f"[red]refusing to launch:[/red] {escape(str(exc))}")
            raise typer.Exit(code=1) from exc
        _print_ros_scope(venv_env, hal_mode=invocation.hal_mode, robot_id=invocation.robot_id)
        # Both directions, one rule — see the twin call in
        # ``run_launch_invocation``. Runs against ``venv_env`` because that is
        # the scope the launch will actually use (#227).
        _assert_graph_unoccupied_or_exit(venv_env, hal_mode=invocation.hal_mode)

        # The dashboard child is spawned by ``deploy_e2e.launch.py`` itself
        # (gated on ``enable_dashboard:=true`` forwarded from ``dashboard``
        # above) — do not also wrap this in ``attached_dashboard(...)``,
        # which double-spawns it and trips ``[Errno 98] address already in
        # use``.
        #
        # ``_run_launch`` (not a bare ``subprocess.run``) puts the launch
        # in its own session and forwards SIGINT/SIGTERM to the group so
        # every node — and the static_transform_publisher /
        # robot_state_publisher / HAL it spawns — is reaped on shutdown
        # instead of orphaning onto ``/tf_static`` + the GPU.
        returncode = _run_launch(
            argv,
            venv_env,
            orphan_guard=invocation.hal_mode != "real",
            holds=[domain_hold],
        )
        raise typer.Exit(code=returncode)
    finally:
        with contextlib.suppress(OSError):
            Path(hal_params_tmp.name).unlink(missing_ok=True)
