r"""Generic end-to-end ROS graph for ``openral deploy sim``.

One launch file for every robot. Every robot-specific bit is a launch argument resolved inside
an ``OpaqueFunction`` so concrete strings reach ``LifecycleNode(package=, executable=, name=)``:

* ``robot_yaml`` — RobotDescription manifest path, loaded via Pydantic at launch time; the
  safety kernel envelope is synthesised from it
  (``openral_safety.envelope_loader.compute_intersection``) and forwarded as ROS parameters on
  the kernel node. No envelope YAML file is written or read.
* ``hal_package`` / ``hal_executable`` / ``hal_node_name`` — HAL spawn, derived by
  ``openral deploy sim|run``: always the one manifest-driven ``openral_hal_node``
  package, run under the node NAME ``openral_hal_<robot_id>``.
* ``hal_params_file`` — ephemeral ROS parameter YAML the CLI writes with the HAL's per-robot
  knobs (``/**`` wildcard).
* ``dashboard_port``, ``reasoner_model``, ``reasoner_endpoint`` —
  shared knobs.

Spawned processes: dashboard + safety_kernel + the three independent E-stop sources
(deadman_watchdog + hardware_estop + human_estop forwarder) + runtime + reasoner +
prompt_router + HAL.
Lifecycle nodes auto-transition UNCONFIGURED → INACTIVE → ACTIVE.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import pathlib
import re
import signal
import site
import subprocess
import sys
import tempfile
import uuid

# `ros2 launch` runs under the system Python by default; the launch's
# deferred imports (openral_core, openral_safety) live in the OpenRAL
# workspace venv. ``openral deploy sim`` exports OPENRAL_VENV_SITE pointing
# at that venv's site-packages — process its ``.pth`` files via
# ``site.addsitedir`` so editable installs become importable. Setting
# PYTHONPATH alone is not enough: ``.pth`` files are only processed by
# the ``site`` module on registered site-dirs.
_VENV_SITE = os.environ.get("OPENRAL_VENV_SITE")
if _VENV_SITE and os.path.isdir(_VENV_SITE):
    site.addsitedir(_VENV_SITE)

from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING, Any, NamedTuple, cast

import numpy as np
import structlog
from launch import LaunchContext, LaunchDescription
from launch.actions import (
    DeclareLaunchArgument,
    EmitEvent,
    ExecuteProcess,
    GroupAction,
    LogInfo,
    OpaqueFunction,
    RegisterEventHandler,
    SetEnvironmentVariable,
    Shutdown,
    TimerAction,
)
from launch.event_handlers import OnProcessExit, OnProcessIO, OnProcessStart, OnShutdown
from launch.events import matches_action
from launch.events.process import SignalProcess
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import LifecycleNode, Node
from launch_ros.event_handlers import OnStateTransition
from launch_ros.events.lifecycle import ChangeState
from launch_ros.events.matchers import matches_node_name as _matches_node_name
from numpy.typing import NDArray

if TYPE_CHECKING:
    # openral_core stays a DEFERRED import at runtime (see the note above):
    # this file must import on a host without the OpenRAL workspace sourced.
    # `from __future__ import annotations` keeps the annotation a string.
    from launch import LaunchDescriptionEntity
    from launch.actions import IncludeLaunchDescription
    from openral_core import JointSpec, RobotDescription, SafetyEnvelope, SensorSpec
    from openral_hal.resolver import UrdfJointMap
from lifecycle_msgs.msg import Transition
from openral_core import (
    ROBOT_UNIT_ENV,
    CameraTopicKind,
    DeployRuntime,
    DeployScene,
    Pose6D,
    ScenePeer,
    UnitIdentity,
    apply_sensor_overlays,
    camera_topic,
    deploy_cloud_topic,
    merge_deploy_sensors,
    publishing_sensors,
    resolve_sensor_overlays,
    resolve_unit_identity,
)
from openral_core.depth_extrinsic import DEFAULT_ESTIMATED_DEPTH_RSKILL
from openral_core.ros_security import (
    HAL_ENCLAVE,
    KERNEL_ENCLAVE,
    OPERATOR_ENCLAVE,
    ROBOT_HAL_ENV,
)
from openral_core.start_record import (
    UnplannedEndRecord,
    other_stop_records,
    stop_record_path,
    unplanned_ends,
)
from openral_core.tracking_thresholds import DeployModeThresholds, load_tracking_thresholds
from openral_foxglove_bringup.topics import (
    ASSET_URI_ALLOWLIST,
    BUCKET1_TOPIC_WHITELIST,
    READ_ONLY_CAPABILITIES,
)
from openral_world_state.object_tracker.session import RELEASE_DWELL_S, RELEASED_CLEAR_TIMEOUT_S


def _resolve_repo_root() -> pathlib.Path:
    """Locate the repo root from wherever this launch file is running.

    ``parents[3]`` is correct only from the source tree
    (``<repo>/packages/openral_rskill_ros/launch/``). ``ros2 launch`` resolves
    the file through the ament index, so it normally runs from the *installed*
    copy at ``<repo>/install/share/openral_rskill_ros/launch/`` — where the same
    index lands on ``<repo>/install`` and every path built from it
    (``tools/lifecycle_autostart.py``, ``rskills/``, ``.venv/bin/openral``)
    points at a directory that does not exist. A `--symlink-install` layout
    resolves back through the symlink to the source tree and hides this, which
    is why it survived: it only bites on a copied install, i.e. after a clean
    build.

    The consequence was not a launch failure. The graph came up and the
    per-node autostart processes died individually with exit code 2 (python:
    no such file), leaving the safety kernel and the reasoner parked
    unconfigured while every other node reported healthy.

    Reuses ``openral_rskill.loader.find_repo_root_from`` — the repo already
    has this search (``pyproject.toml`` + ``rskills/``), and a second copy here
    would be a second thing to keep true. Falls back to the old arithmetic when
    no marked ancestor exists, which is the genuinely-installed-elsewhere case
    where none of these repo-relative paths are meaningful anyway.
    """
    here = pathlib.Path(__file__).resolve()
    try:
        from openral_rskill.loader import find_repo_root_from
    except ImportError:  # pragma: no cover  # reason: workspace not on the path
        return here.parents[3]
    return find_repo_root_from(here) or here.parents[3]


_REPO_ROOT = _resolve_repo_root()


def _resolve_rskills_dir() -> str:
    """The ``rskills/`` tree the reasoner palette and the skill runner are seeded from.

    Honours ``$OPENRAL_REPO_ROOT`` through ``openral_rskill.loader.repo_root_override``,
    the rule the CLI's ``repo_root_from`` and the loader's in-tree resolution share: the
    deploy preflights (palette deps, the reward VRAM gate) read that checkout's skills,
    and a reasoner seeded from another tree could lack the skill that let the gate pass.
    Only the skill tree moves; ``_REPO_ROOT`` stays this launch's checkout (its ``.venv``
    and lifecycle autostart). An invalid override is ignored here — the CLI refuses it
    before launch.
    """
    try:
        from openral_rskill.loader import repo_root_override
    except ImportError:  # pragma: no cover  # reason: workspace not on the path
        return str(_REPO_ROOT / "rskills")
    override = repo_root_override()
    return str((override or _REPO_ROOT) / "rskills")


_RSKILLS_DIR = _resolve_rskills_dir()

_VENV_RAL = _REPO_ROOT / ".venv" / "bin" / "openral"
_RAL_EXECUTABLE = str(_VENV_RAL) if _VENV_RAL.exists() else "openral"


def _resolve_git_sha() -> str:
    """Short git SHA for the ``openral.run.git_sha`` resource attribute.

    Prefers the CI/env spellings the rest of OpenRAL honours
    (``OPENRAL_GIT_SHA`` / ``GIT_SHA`` / ``GITHUB_SHA``), falling back to
    ``git rev-parse`` against the repo. Returns ``"unknown"`` when nothing
    resolves so the dashboard shows a value rather than a blank cell.
    """
    for env in ("OPENRAL_GIT_SHA", "GIT_SHA", "GITHUB_SHA"):
        value = os.environ.get(env)
        if value:
            return value[:12]
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short=12", "HEAD"],
            cwd=str(_REPO_ROOT),
            capture_output=True,
            text=True,
            timeout=2.0,
            check=False,
        )
        if out.returncode == 0 and out.stdout.strip():
            return out.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        pass
    return "unknown"


def _run_resource_attrs(hal_mode: str, identity: UnitIdentity) -> str:
    """Build the ``OTEL_RESOURCE_ATTRIBUTES`` value for every launched node.

    The dashboard's Identity card reads ``openral.run.{id,mode,git_sha}`` from
    OTLP **resource** attributes (TelemetryStore.ingest_spans). Setting them
    here — shared by every node in the graph via ``otel_env`` — makes the OTel
    SDK's ``OTELResourceDetector`` fold them into each node's Resource
    automatically (``Resource.create`` merges ``OTEL_RESOURCE_ATTRIBUTES``).
    ``hal_mode=="real"`` is the ``deploy run`` hardware path; everything else
    (``deploy sim``) is a simulation run. The unit identity (serial / org / site, issue
    #467) rides the same way, so every record names the machine it came from; the C++
    kernel's ``Resource::Create`` merges this env var too.
    """
    run_mode = "hardware" if hal_mode == "real" else "sim"
    attrs = {
        "openral.run.id": uuid.uuid4().hex,
        "openral.run.mode": run_mode,
        "openral.run.git_sha": _resolve_git_sha(),
    }
    for key, value in (
        ("openral.unit.serial", identity.serial),
        ("openral.org.id", identity.org_id),
        ("openral.site.id", identity.site_id),
    ):
        if value is not None:
            attrs[key] = value
    return ",".join(f"{k}={v}" for k, v in attrs.items())


def _stop_record_file(hal_mode: str, robot: str, serial: str | None) -> str:
    """Where the safety kernel of this unit remembers a stop across a restart (``""``: off).

    A real robot only: ``$XDG_STATE_HOME/openral/safety/<robot>[@<serial>].stop``
    (``~/.local/state`` by default). A new kernel comes up latched unless this file says the
    last one exited cleanly and unlatched. Every ``deploy sim`` starts a new world, so there
    only a restart of the node inside its process keeps the stop.

    Example:
        >>> _stop_record_file("sim", "so100_follower", None)
        ''
    """
    return str(stop_record_path(robot, serial)) if hal_mode == "real" else ""


_DEPLOY = load_tracking_thresholds().deploy


def _deploy_mode(hal_mode: str) -> DeployModeThresholds:
    """The launch values of this ``hal_mode`` (the tracking thresholds file, ``deploy``)."""
    return _DEPLOY.sim if hal_mode == "sim" else _DEPLOY.real


def _world_voxel_margin_m(hal_mode: str) -> float:
    """Return the calibrated world-voxel clearance for this boundary.

    The real value is owned by ``openral_core.depth_extrinsic``, whose extrinsic pass
    limits are derived from it: a margin change re-tightens the calibration gate.
    """
    return _deploy_mode(hal_mode).world_voxel_margin_m


def _cpuset_prefix(env: str) -> str:
    """A ``taskset`` launch prefix from a cpuset env var, or ``""`` for none.

    ``OPENRAL_PERCEPTION_CPUSET`` pins ``octomap_server`` and the voxel bridge;
    ``OPENRAL_RUNTIME_CPUSET`` pins the runtime node (inference and its 750 Hz
    joint-state ingest). Both are unset by default: nothing is pinned and the
    graph runs as before. The seam exists because a deploy host has no
    privilege to raise priorities (``ulimit -e`` 0, no ``sudo`` on Thor), while
    affinity needs none, and the octree stalls of 1.1-1.4 s measured on Thor
    (2026-09-24) came from CPU contention with the runtime, not from the
    camera. A value is a ``taskset -c`` list (``"12,13"``, ``"0-9"``); an
    unparseable one is refused loudly rather than pinning to a set nobody
    chose.
    """
    raw = os.environ.get(env, "").strip()
    if not raw:
        return ""
    if not re.fullmatch(r"[0-9]+(-[0-9]+)?(,[0-9]+(-[0-9]+)?)*", raw):
        raise RuntimeError(f"{env}={raw!r} is not a taskset cpu list (e.g. '12,13' or '0-9')")
    return f"taskset -c {raw} "


def _collision_scale_params() -> dict[str, float]:
    """Kernel overrides for distance-graded velocity scaling (#188), if asked.

    Returns ``{}`` — the kernel's own defaults, which disable the band and
    reproduce the pre-#188 republish exactly — unless
    ``OPENRAL_COLLISION_SCALE_PROXIMITY_M`` is set. That env var is the seam
    the A/B five-round battery flips, so the band can be swept across rounds
    without a rebuild and without editing this file mid-battery.

    An unparseable value yields no override and says so. It must never be read
    as some other band width: silently arming a safety mechanism at a number
    nobody chose is worse than not arming it.
    """
    band = os.environ.get("OPENRAL_COLLISION_SCALE_PROXIMITY_M")
    if not band:
        return {}
    params: dict[str, float] = {}
    for env, param in (
        ("OPENRAL_COLLISION_SCALE_PROXIMITY_M", "collision_scale_proximity_m"),
        ("OPENRAL_COLLISION_SCALE_K", "collision_scale_k"),
        ("OPENRAL_COLLISION_SCALE_MIN", "collision_scale_min"),
    ):
        raw = os.environ.get(env)
        if not raw:
            continue
        try:
            params[param] = float(raw)
        except ValueError:
            print(f"openral: ignoring unparseable {env}={raw!r}")
    return params


def _octomap_occupancy_threshold(hal_mode: str) -> float:
    """Require repeated simulated hits while preserving real-map behavior."""
    return _deploy_mode(hal_mode).occupancy_thres


def _self_filter_trailing_sweep_s(hal_mode: str) -> float:
    """How far back the robot's recent sweep pads the self-filter: 0.2 s in sim, off on real.

    Issue #418: two returns of the gripper's own finger edge, 15-21 mm outside its hull, landed
    0.13 s after the gripper left that cell; the map held them and the finger stopped on them
    2.4 s later. A return inside the padded volume the robot left within this window is
    dropped as the robot's own. The world there is blind for at most this long after the
    robot leaves, inside the 0.10 m padding cap. Sim-only until the Safety-WG reviews it
    (hazard row owed).

    Example:
        >>> _self_filter_trailing_sweep_s("sim"), _self_filter_trailing_sweep_s("real")
        (0.2, 0.0)
    """
    return _deploy_mode(hal_mode).self_filter_trailing_sweep_s


def _octomap_clamping_max(hal_mode: str) -> float:
    """Let one exact simulated clearing ray remove a confirmed hit."""
    return _deploy_mode(hal_mode).clamping_max


def _octomap_resolution(hal_mode: str) -> float:
    """Use manipulation-scale voxels: 15 mm in sim, 20 mm on real hardware.

    ``OPENRAL_OCTOMAP_RESOLUTION_M`` overrides it, for the resolution battery in
    the programme note §5 (``docs/reference/collision-validation-evidence.md``).
    Same mechanism as the #188 graded band's ``OPENRAL_COLLISION_SCALE_*``: an
    env var the launch reads and ``validation_matrix.py`` records, so a round
    that changed it can never be mistaken afterwards for one that did not.

    **A finer grid is LESS conservative**, not more: the cell half-diagonal is
    the kernel's quantisation term, so shrinking it makes the kernel stop later
    and nearer. Sim ships **15 mm** as of #253's ruling; real hardware ships
    20 mm (down from 50 mm, see below).

    The sim evidence: replayed on the real kernel over identical payload poses,
    `PickPlaceCounterToSink` (the DOP-only, field-typical payload) goes from
    **154** false stops of 182 genuinely-clear poses at 25 mm with a
    box-lowered payload to **15** at 15 mm with #266's refinement -- 90% fewer,
    with all 7 real contacts still caught. Neither lever alone is worth much
    (12% and 10%); the terms ADD, so both have to move. See
    `docs/reference/collision-validation-evidence.md` and hazard-log Entry 027.

    **Real hardware ships 20 mm on that same sim evidence, and nothing else.**
    No real map has been measured at any resolution. Sim rasterises a kitchen's
    own solid geometry; a real map comes from a depth camera and its octree
    holds whatever the sensor saw (decoration, noise, the robot's own
    unfiltered parts), and `docs/reference/world-map-fidelity.md` is explicit
    that the live map stops MORE often than the rasterised one, never less.
    (The octree->grid cube-overlap dilation that page also measured is gone
    since 2026-08-25: the grid is published on the octree's own lattice.) The
    quantisation term is also not the only thing between the payload and
    reality on hardware -- depth noise and extrinsics sit beside it, and
    50 -> 20 mm removes 25.98 mm of guaranteed margin while leaving those
    untouched. Recorded as a deliberate reduction in
    conservatism, gated on the safety-WG, in its own hazard-log entry. It
    should be re-measured on a real map before it is relied on.

    20 mm on hardware and 15 mm in sim, not one value, because the two maps
    have different error budgets and the sim one is the only one with numbers.

    Cell counts against `octree_to_grid.cpp`'s `kMaxCells` (4 000 000): sim
    15 mm is 141/axis = 2 803 221 (70% of the guard, and the finest value that
    ships without raising it -- 12.5 mm needs 4 826 809 and is refused); real
    20 mm is 106/axis = 1 191 016.
    """
    override = os.environ.get("OPENRAL_OCTOMAP_RESOLUTION_M", "").strip()
    if override:
        try:
            value = float(override)
        except ValueError:
            value = 0.0
        # A resolution the lattice cannot place is not an experiment, it is a
        # silently empty grid. Fall through to the shipped default.
        if 0.001 <= value <= 0.5:
            return value
    return _deploy_mode(hal_mode).octomap_resolution_m


def _static_points_file(
    static_geometry_file: str,
    resolution_m: float,
    *,
    kernel_cells: bool = False,
    thin: bool = False,
) -> str:
    """Sample the declared static geometry for the octomap bridge; returns the points file.

    With ``thin`` (the map-frame geometry, which the bridge moves into the base frame on every
    grid) the samples keep one per half-cell cube of the geometry's own frame: a dozen racks
    sample to ~10^8 points, too many to move at the grid rate (or to hold: each mesh is sampled
    and thinned on its own). Every surface point is then within ~0.9 of a cell of a kept
    sample (a quarter-cell spacing plus a half-cell cube's diagonal).

    With ``kernel_cells`` (issue #418 K7) the file instead holds one centre per grid cell the
    bridge marks from those points, for the safety kernel's explained cells: static geometry is
    declared for fixed-base robots only, whose octree accumulates in the base frame, so the
    bridge's cells are the base frame's ``resolution_m`` lattice, and the kernel uses the file
    only on that lattice. Thousands of times smaller than the bridge's file, which the kernel
    would otherwise have to hold in memory.

    Surfaces are sampled a quarter cell apart (``openral_safety.static_geometry``), into a file
    in the user's private cache (``$OPENRAL_CACHE_DIR`` or ``~/.cache/openral``, under
    ``static_geometry/``, mode 0700, so no other local user can plant a file there) named by the
    source and a digest of every input (the geometry YAML, each mesh it names, the sampling code,
    this file's cell reduction, the resolution and the mode): the same geometry reuses one
    file without sampling again (sampling + the cell reduction cost ~14 s per call on a
    15 M-point restock scene, three calls a launch), instead of leaving one per launch (each
    is hundreds of MB, and nothing can delete it at exit while the bridge may still be
    reading it). Written to a temporary name and moved into place, so a concurrent launch
    never reads a partial file. Raises ``ROSConfigError`` on a geometry that does not load
    or a mesh that is malformed.
    """
    import hashlib

    from openral_core.exceptions import ROSConfigError
    from openral_safety import static_geometry as sg

    geometry, base_dir = sg.load_static_geometry(static_geometry_file)
    key = hashlib.sha256(f"{resolution_m!r}:{kernel_cells}:{thin}".encode())
    key.update(pathlib.Path(static_geometry_file).read_bytes())
    key.update(pathlib.Path(sg.__file__).read_bytes())  # a sampling change is a new file
    key.update(pathlib.Path(__file__).read_bytes())  # so is a change to the cell reduction
    for entry in geometry.static_geometry:
        if isinstance(entry, sg.StaticMesh):
            mesh = base_dir / entry.file
            try:
                key.update(mesh.read_bytes())
            except OSError as exc:
                raise ROSConfigError(f"static mesh {mesh}: {exc}") from exc
    kind = "cells" if kernel_cells else "thinned" if thin else "points"
    cache = (
        pathlib.Path(os.environ.get("OPENRAL_CACHE_DIR") or pathlib.Path.home() / ".cache/openral")
        / "static_geometry"
    )
    cache.mkdir(mode=0o700, parents=True, exist_ok=True)
    out = cache / (
        f"openral_static_{kind}_{pathlib.Path(static_geometry_file).stem}_"
        f"{key.hexdigest()[:16]}.txt"
    )
    if out.exists():
        print(
            f"[deploy_e2e] declared static geometry: {len(geometry.static_geometry)} fixtures, "
            f"cached {kind} -> {out}",
            flush=True,
        )
        return str(out)
    if thin:
        # One mesh at a time: the whole aisle sampled at once does not fit in memory.
        chunks = []
        for entry in geometry.static_geometry:
            one = sg.surface_points(
                sg.StaticGeometry(static_geometry=[entry]), base_dir, resolution_m / 4.0
            )
            _, first = np.unique(
                np.floor(one / (resolution_m / 2.0)).astype(np.int64), axis=0, return_index=True
            )
            chunks.append(one[np.sort(first)])
        points = np.concatenate(chunks) if chunks else np.zeros((0, 3))
    else:
        points = sg.surface_points(geometry, base_dir, resolution_m / 4.0)
    if kernel_cells:
        # One centre per cell the bridge marks, as the bridge reads the points (5 decimals).
        keys = np.unique(np.floor(np.round(points, 5) / resolution_m).astype(np.int64), axis=0)
        points = np.asarray((keys + 0.5) * resolution_m, dtype=np.float64)
    partial = out.with_name(f"{out.name}.{os.getpid()}.partial")
    sg.write_points_file(points, partial)
    partial.replace(out)
    print(
        f"[deploy_e2e] declared static geometry: {len(geometry.static_geometry)} fixtures, "
        + (
            f"{len(points)} cell centres at {resolution_m * 1000:.2f} mm (kernel) -> {out}"
            if kernel_cells
            else f"{len(points)} surface points at {resolution_m / 4.0 * 1000:.2f} mm -> {out}"
        ),
        flush=True,
    )
    return str(out)


def _robot_unit(scene_unit: str | None) -> str | None:
    """The robot unit in force: ``$OPENRAL_ROBOT_UNIT``, else the scene's ``robot_unit``.

    The same selection ``resolve_sensor_overlays`` makes.
    """
    return os.environ.get(ROBOT_UNIT_ENV) or scene_unit


def _octomap_frames(description: RobotDescription, *, hal_mode: str) -> tuple[str, str]:
    """The ``(fixed_frame, base_frame)`` the octomap leg should map in.

    ``octomap_server`` accumulates its octree in a frame that must not move under the robot, and
    ``octomap_voxel_bridge`` / ``WorldCloudBridge`` express the result in the robot's own base
    frame. The MOBILE-BASE convention (``"odom"`` / ``"base_link"``) holds only while something
    publishes odometry — a fixed-base arm has no odometry and no ``odom`` frame, so its
    world-fixed ``base_frame`` is the correct accumulation frame instead. Getting this wrong is
    silent: every node comes up healthy and each cloud is dropped on a TF lookup, leaving an
    empty map and an empty dashboard card.

    Who publishes ``odom``: in sim, exactly the HAL's ``MobileBaseBridge``, on a manifest with
    ``base_joints`` (``describes_mobile_base``); any other sim robot is rooted by a static
    ``world -> base_frame`` (its base is fixed in the scene), so a robot that moves only on
    real (r1pro, the humanoids: ``capabilities.locomotion`` but no ``base_joints``) has no
    ``odom`` in sim and maps in its base frame. On real, such a robot's platform owns it.

    Returns the manifest's own frames, so a robot that names them differently (``pelvis``,
    ``panda_link0``, ``openarm_base``) is honoured rather than assumed.
    """
    from openral_hal.mobile_base_bridge import describes_mobile_base

    base_frame = description.base_frame
    if hal_mode == "sim":
        mobile = describes_mobile_base(description)
    else:
        locomotion = getattr(description.capabilities, "locomotion", None) or ["none"]
        mobile = any(kind != "none" for kind in locomotion)
    return (description.odom_frame if mobile else base_frame), base_frame


def _scene_carrier_params(
    description: RobotDescription, backend_options: Mapping[str, object]
) -> tuple[list[str], dict[str, object]]:
    """A sim scene's carriers (#773): kernel ``collision_carrier_links``, self-filter params.

    ``description`` is the robot as ``sim_scene_description`` returned it.

    "Is the base driving" is read from TF under the octree's fixed frame
    (``_octomap_frames``): ``odom`` on a mobile base, a fixed base's own frame (which never
    moves, so its parked contents stay mapped).
    """
    from openral_core import link_attachment_carrier_links, link_attachment_contents

    contents = link_attachment_contents(backend_options)
    if contents:
        contents["carrier_contents_motion_frame"] = _octomap_frames(description, hal_mode="sim")[0]
    return link_attachment_carrier_links(backend_options), contents


#: ADR-0137, hazard-log Entry 103 (Safety-WG, 2026-11-22): one bound for the peer grid. The
#: kernel refuses a grid received, or describing a world, more than this long ago; the producer
#: sweeps each peer over this long and publishes nothing from inputs older than it.
_PEER_BOUND_S = 0.3


def _peer_params(
    peers: list[ScenePeer], backend_options: Mapping[str, object] | None = None
) -> dict[str, object]:
    """``peer_voxels``' per-peer parameters (ADR-0137), under ``peer_<name>.``.

    Each peer's collision model, lowered from its own manifest (looked up from its ``robot_id``)
    as its kernel's is.

    ``backend_options`` is the sim scene's (``None`` on a real deploy): a ``link_attachments``
    entry with ``collision`` whose ``robot`` is the peer's name becomes a link of that peer, as
    ``sim_scene_description`` makes it one in the peer's own graph, so its carrier (an AMR's
    tote) is swept into the grid too (#793). Only adds links: an entry naming no robot is this
    robot's (two robots never carry one prim), and a peer whose manifest has no collision
    geometry keeps none, so ``peer_voxels`` still publishes nothing for it and the kernel
    refuses, rather than a grid holding only its tote.

    Raises:
        ROSConfigError: A peer with no manifest, or a carrier entry its robot refuses.

    Each is posed in its manifest ``base_frame``; a mobile base with its planar base dofs held
    at zero, as its own kernel holds them.

    Example:
        >>> p = _peer_params([ScenePeer(name="b", robot_id="openarm", domain=34)])
        >>> p["peer_names"], p["peer_domains"], p["peer_b.base_frame"]
        (['b'], [34], 'openarm_base')
    """
    from openral_core import RobotDescription, sim_scene_description
    from openral_core.exceptions import ROSConfigError
    from openral_safety.envelope_loader import collision_params_from_description
    from openral_sim.policies.robots import resolve_robot_manifest

    out: dict[str, object] = {
        "peer_names": [p.name for p in peers],
        "peer_domains": [p.domain for p in peers],
    }
    for peer in peers:
        name = peer.name
        # ponytail: the manifest's capsules, never the MJCF lowering the peer's own kernel may
        # prefer; those are hand-authored to contain the links. Lower the MJCF here too if a
        # robot's manifest geometry ever under-covers its MJCF.
        try:
            manifest = resolve_robot_manifest(peer.robot_id, repo_root=_REPO_ROOT)
        except Exception as exc:  # reason: any lookup failure names the peer
            raise ROSConfigError(
                f"peer {name!r} (robot_id {peer.robot_id!r}): no robot manifest ({exc})"
            ) from exc
        description = RobotDescription.from_yaml(str(manifest))
        attachments = (backend_options or {}).get("link_attachments")
        # The peer's entries with `robot` dropped: the lowering filters on this graph's
        # `$OPENRAL_SCENE_ROBOT`, which is never the peer.
        carriers = [
            {k: v for k, v in a.items() if k != "robot"}
            for a in (attachments if isinstance(attachments, list) else [])
            if isinstance(a, Mapping) and a.get("collision") and a.get("robot") == name
        ]
        if carriers:
            # Lowered, so a bad entry is refused, even for a peer it is not added to.
            try:
                carried = sim_scene_description(description, {"link_attachments": carriers})
            except ROSConfigError as exc:
                raise ROSConfigError(f"peer {name!r} (robot_id {peer.robot_id!r}): {exc}") from exc
            if description.collision_geometry:
                description = carried
        collision = collision_params_from_description(description)
        params = _posed_model_params(
            description, collision, _collision_base_dofs(description, collision)
        )
        # Boxes, not their tight hulls (a box contains its hull); no pairs (a peer has no self).
        skip = ("collision_allowed_pairs", "collision_box_hull", "collision_hull_")
        out.update(
            {
                f"peer_{name}.{k}": v
                for k, v in params.items()
                if not k.startswith(skip) and v != []  # launch_ros rejects an empty list
            }
        )
    return out


def _world_voxel_max_cells(radius_m: float, resolution_m: float) -> int:
    """Cells the published coverage ball of ``radius_m`` needs at ``resolution_m``.

    This was written out by hand as ``614125`` with a comment explaining it was
    ``85^3``, the worst case for a 1.05 m ball at 25 mm cells including the one
    cell per axis the lattice snap can add. A derived constant kept by hand is
    exactly what goes wrong when the resolution moves: at 15 mm the ball needs
    141^3 = 2 803 221 cells, and a kernel still reserving 614 125 rejects every
    grid it is sent -- which reads as "no world" and is a fail-*open* on the
    world check.

    The bridge (``octree_to_grid.cpp::build_lattice``) snaps the ball's bounding
    box onto the octree's cells: per axis it needs ``floor(2r/res + 1/2) + 1``
    cells at most (the half cell is the snap). Now that the radius is per robot
    and arbitrary, ``int(2r/res) + 1`` would undercount by one layer whenever the
    fraction is at least a half, so the snap term is explicit (plus a hair of
    float slack: over-reserving costs memory, under-reserving is fail-open).
    """
    per_axis = math.floor(2.0 * radius_m / resolution_m + 0.5 + 1e-9) + 1
    return per_axis**3


# The per-rig ``DeployRuntime`` fields ``openral deploy`` forwards as launch args.
_RIG_LAUNCH_ARGS = (
    "world_voxel_deadline_s",
    "max_octree_age_s",
    "world_voxel_data_age_budget_s",
    "robot_self_filter_padding_m",
)


def _rig_from_launch_args(raw: dict[str, str]) -> DeployRuntime:
    """The per-rig ``DeployRuntime`` values from their launch args (empty = schema default).

    The kernel's voxel deadline is how long it trusts the last ``/openral/world_voxels``
    grid; the bridge's bound is how long it republishes the last octree
    (``octomap_server`` publishes only when it inserts a cloud, so a dead camera is a
    silent octree). Past both, the kernel drops with ``DROP_VOXEL_UNAVAILABLE`` (hazard
    log Entry 033). The data-age budget bounds the age of the world behind a grid, from
    its ``source_stamp`` (Entry 034). Validated through ``DeployRuntime``, which refuses
    an octree age above the deadline, so the kernel -- not the bridge -- fails closed
    whoever launches this file.

    Example:
        >>> _rig_from_launch_args({}).voxel_freshness_s
        (1.0, 1.0)
        >>> rig = _rig_from_launch_args({"world_voxel_deadline_s": "2.0", "max_octree_age_s": ""})
        >>> rig.voxel_freshness_s, rig.world_voxel_data_age_budget_s
        ((2.0, 2.0), 1.5)
    """
    return DeployRuntime.model_validate({k: float(v) for k, v in raw.items() if v.strip()})


def _effective_self_collision_margin(
    description: RobotDescription, workcell_safety: SafetyEnvelope | None
) -> float:
    """The kernel's ``self_collision_margin_m``: the robot's, raised by a workcell's.

    A workcell may only tighten (a larger margin trips earlier); a smaller value
    it sets explicitly is ignored, loudly, like any other loosening attempt is
    refused. Both collision lowerings must receive this one value.

    Example:
        >>> from openral_core import RobotDescription, SafetyEnvelope
        >>> d = RobotDescription.from_yaml("robots/so101_follower/robot.yaml")
        >>> _effective_self_collision_margin(d, SafetyEnvelope(self_collision_margin_m=0.02))
        0.02
    """
    margin = float(description.safety.self_collision_margin_m)
    if workcell_safety is None or "self_collision_margin_m" not in workcell_safety.model_fields_set:
        return margin
    requested = float(workcell_safety.self_collision_margin_m)
    # ``not isfinite`` first: a NaN reads False on ``<`` and would pass as a tightening.
    if not math.isfinite(requested) or requested < margin:
        print(
            f"[deploy_e2e] workcell self_collision_margin_m={requested} is non-finite or looser "
            f"than the robot's {margin}; keeping the robot's",
            flush=True,
        )
        return margin
    return requested


# Where the filtered cloud is published for octomap_server. Not a camera topic
# (ADR-0108): it is not one camera's cloud, it is the world map's input.
_SELF_FILTERED_CLOUD_TOPIC = "/openral/world_cloud/self_filtered"
# The same robot-free cloud with every input field kept (a sim cloud's ``rgb``), for
# viewers only: the self filter publishes it while subscribed and strips octomap's
# input to x/y/z, so the map never carries colour.
_SELF_FILTERED_RGB_CLOUD_TOPIC = "/openral/world_cloud/self_filtered_rgb"


def _collision_base_dofs(
    description: object, collision_params: Mapping[str, object] | None = None
) -> list[int]:
    """Dof indices of the planar mobile-base joints (manifest ``base_joints``); empty on an arm.

    The kernel and the robot self-filter both hold these at zero, so the collision model is
    posed in ``base_frame`` and nothing above the base (``world``, a fleet map) is needed.
    That is only true when the collision model's chain from its root to ``base_frame`` is
    exactly the base: every link on it has a zero origin, is fixed or moves on a base dof
    (no mimic, no calibration curve), its dofs are exactly these, and no other link uses
    one. Given ``collision_params`` (the model both consumers get), anything else raises,
    so a bad manifest is refused at launch for the kernel and the filter alike (the filter
    holds the same rule at runtime).

    Raises:
        ROSConfigError: the base chain does not match the base dofs.

    Example:
        >>> from openral_core import RobotDescription
        >>> _collision_base_dofs(RobotDescription.from_yaml("robots/openamrobot_v2/robot.yaml"))
        [0, 1, 2]
        >>> _collision_base_dofs(RobotDescription.from_yaml("robots/openarm/robot.yaml"))
        []
    """
    base = set(getattr(description, "base_joints", None) or [])
    dofs = [i for i, j in enumerate(getattr(description, "joints", [])) if j.name in base]
    params = collision_params or {}
    names = list(cast("list[str]", params.get("collision_link_names", [])))
    if dofs and names:
        _check_base_chain(params, names, dofs, getattr(description, "base_frame", ""))
    return dofs


def _check_base_chain(
    params: Mapping[str, object], names: list[str], dofs: list[int], base_frame: str
) -> None:
    """Raise unless the root -> ``base_frame`` chain is exactly the planar base (see above)."""
    from openral_core.exceptions import ROSConfigError

    parent = cast("list[int]", params["collision_parent"])
    kind = cast("list[int]", params["collision_joint_kind"])
    dof = cast("list[int]", params["collision_dof_index"])
    origin = cast("list[float]", params["collision_origin_xyzrpy"])
    curve = cast("list[int]", params.get("collision_curve_point_first", []))
    if base_frame not in names:
        raise ROSConfigError(f"base_frame {base_frame!r} is not a collision-model link")
    chain: list[int] = []
    link = names.index(base_frame)
    while link >= 0:
        chain.append(link)
        link = parent[link]
    for link in chain:
        if (
            any(abs(v) > 1e-9 for v in origin[6 * link : 6 * link + 6])
            or kind[link] not in (0, 1, 2)
            or (link < len(curve) and curve[link] >= 0)
        ):
            raise ROSConfigError(
                f"collision link {names[link]!r} on the root -> {base_frame!r} chain has an "
                "offset, a mimic or a calibration curve: the model cannot be posed in "
                f"{base_frame!r} with the base dofs held at zero"
            )
    on_chain = sorted(dof[link] for link in chain if dof[link] >= 0)
    users = sorted(dof[i] for i in range(len(names)) if dof[i] in dofs)
    if on_chain != sorted(dofs) or users != on_chain:
        raise ROSConfigError(
            f"the root -> {base_frame!r} chain moves on dofs {on_chain}, but base_joints are "
            f"dofs {sorted(dofs)}: they must be the same, and used by no other link"
        )


def _vram_locator_peers(locator_specs: list[dict[str, str]], object_tracking: str) -> list[str]:
    """The on-demand locators the reasoner evicts before a skill dispatch, for VRAM.

    Every locator, except the object tracker's own (the first: its ``locate_service``) when
    tracking is on. The tracker grounds a goal's ``target_queries`` through that locator
    DURING the goal, after the reasoner has evicted its VRAM peers: evicted, every query
    failed ``detector_inactive`` and no carton was ever tracked (q5090, 2026-11-16).

    Example:
        >>> specs = [{"node": "locator_a"}, {"node": "locator_b"}]
        >>> _vram_locator_peers(specs, "off")
        ['locator_a', 'locator_b']
        >>> _vram_locator_peers(specs, "tracking")
        ['locator_b']
    """
    kept = 1 if object_tracking != "off" and locator_specs else 0
    if kept:
        # Co-resident with the policy during every goal: logged, so an OOM on a small GPU
        # names its cause (no VRAM budget is known here to gate on).
        structlog.get_logger("deploy_e2e").info(
            "deploy_e2e.locator_kept_resident",
            node=locator_specs[0]["node"],
            object_tracking=object_tracking,
            why="the object tracker grounds goal queries through it during the goal",
            hazard="its VRAM stays allocated beside the dispatched policy",
        )
    return [spec["node"] for spec in locator_specs[kept:]]


def _declared_grasp_contact_links(grasp_declaration_json: str) -> list[str]:
    """The deploy scene's grasp declaration ``contact_links``: the declared grasping hand.

    Example:
        >>> _declared_grasp_contact_links("")
        []
    """
    if not grasp_declaration_json:
        return []
    from openral_core import GraspDeclaration

    return list(GraspDeclaration.model_validate_json(grasp_declaration_json).contact_links)


#: The object tracker's station-perception switch (``std_srvs/SetBool``), which the skill
#: runner calls per skill in station mode; the tracker node serves it under this name.
_STATION_PERCEPTION_SERVICE = "/openral/object_tracker/station_perception"

#: Runner ``starting_pose_tolerance`` (rad) per robot in an Isaac Sim twin, where the arms run
#: position gains without gravity feed-forward (the stocking policies were trained on that
#: sag): a ramp to the stocking starting pose settles both elbows (joint4) 0.064-0.065 rad
#: short of it (q5090, 2026-11-16), past the manifests' 0.05, and the shoulders (joint2)
#: 0.083 rad short of the home pose (aisle, 2026-11-29). The runner's MoveIt moves arrive
#: within it too (``arrival_tolerance_rad``). Stiffening the twin's drives instead changes
#: the dynamics the policies were trained on: the restock policy then placed its carton one
#: slot over (aisle v13B-v22B). Sim only: real hardware and MuJoCo keep the manifest's
#: ``safety.starting_pose_tolerance_rad``.
_ISAAC_STARTING_POSE_TOLERANCE_RAD = {"openamrobot_v2": 0.10, "openarm_v2": 0.10}


def _runner_starting_pose_tolerance(robot: str, hal_mode: str, scene_backend: str | None) -> float:
    """The runner's ``starting_pose_tolerance`` arrival allowance; ``0`` = the manifest's.

    Example:
        >>> _runner_starting_pose_tolerance("openamrobot_v2", "sim", "isaacsim")
        0.1
        >>> _runner_starting_pose_tolerance("openamrobot_v2", "real", "isaacsim")
        0.0
        >>> _runner_starting_pose_tolerance("openamrobot_v2", "sim", "mujoco")
        0.0
    """
    if hal_mode != "sim" or scene_backend != "isaacsim":
        return 0.0
    return _ISAAC_STARTING_POSE_TOLERANCE_RAD.get(robot, 0.0)


def _station_perception_nodes(
    description: object, object_tracking: str, *, segmenter: bool
) -> list[str]:
    """The lifecycle nodes the skill runner toggles per skill (station mode); ``[]`` = none.

    On a mobile base with object tracking on, the tracker's tracks live in the base frame and
    hold only while the base stands still. The segmenter (VRAM, no output of its own while the
    tracker owns attachments) is launched configured but INACTIVE; the runner activates it
    before a skill that actuates an arm / gripper (``station_perception_wanted``) and keeps it
    active across the goals at that station, deactivating it before a base-only skill. The
    tracker is NOT among them: it stays ACTIVE so it keeps publishing the held payloads while
    the base drives, and the runner switches its station perception instead
    (``_station_mode``, ``_STATION_PERCEPTION_SERVICE``). A fixed-base robot,
    or tracking off, gets ``[]``: the nodes autostart ACTIVE exactly as before.

    Example:
        >>> from openral_core import RobotDescription
        >>> amr = RobotDescription.from_yaml("robots/openamrobot_v2/robot.yaml")
        >>> _station_perception_nodes(amr, "tracking", segmenter=True)
        ['openral_segmenter']
        >>> _station_perception_nodes(amr, "off", segmenter=True)
        []
        >>> arm = RobotDescription.from_yaml("robots/openarm/robot.yaml")
        >>> _station_perception_nodes(arm, "tracking", segmenter=True)
        []
    """
    return (
        ["openral_segmenter"] if segmenter and _station_mode(description, object_tracking) else []
    )


def _station_mode(description: object, object_tracking: str) -> bool:
    """Station mode: a mobile base (``base_joints``) with object tracking on.

    The tracker then starts with its station perception OFF (held payloads only) and the
    runner switches it per skill on ``_STATION_PERCEPTION_SERVICE``.

    Example:
        >>> from openral_core import RobotDescription
        >>> _station_mode(
        ...     RobotDescription.from_yaml("robots/openamrobot_v2/robot.yaml"), "tracking"
        ... )
        True
        >>> _station_mode(RobotDescription.from_yaml("robots/openarm/robot.yaml"), "tracking")
        False
    """
    return object_tracking != "off" and bool(_collision_base_dofs(description))


def _posed_model_params(
    description: object, collision_params: Mapping[str, object], base_dofs: list[int] | None
) -> dict[str, object]:
    """A robot's collision model as a node that poses it from ``/joint_states`` reads it.

    The kernel's ``collision_*`` arrays, the joint names each dof answers to (the manifest
    name and its ``sim_joint_name``), the ``base_frame`` the model is posed in and, on a
    mobile base, ``collision_base_dofs``. Shared by the robot self-filter (its own robot)
    and ``peer_voxels`` (each peer, ADR-0137).

    ``base_frame`` is the manifest's, on a fixed arm too: the kernel checks the model in
    ``base_frame``, and the model's root link carries its origin in it. An MJCF-lowered
    model names that root after the MJCF body (WidowX ``wx250s/base_link``, Panda
    ``link0``, SO-100 ``Base``), which no TF tree publishes, so posing in it found no
    transform and the self-filter dropped every cloud.

    Example:
        >>> from openral_core import RobotDescription
        >>> d = RobotDescription.from_yaml("robots/openamrobot_v2/robot.yaml")
        >>> p = _posed_model_params(d, {"collision_n_links": 1}, [0, 1, 2])
        >>> p["collision_base_dofs"], p["base_frame"], len(p["collision_joint_names"]) > 3
        ([0, 1, 2], 'base_footprint', True)
    """
    joints = list(getattr(description, "joints", []))
    params: dict[str, object] = {
        k: v for k, v in collision_params.items() if k.startswith("collision_")
    }
    params["collision_joint_names"] = [j.name for j in joints]
    params["collision_joint_aliases"] = [j.sim_joint_name or "" for j in joints]
    params["base_frame"] = getattr(description, "base_frame", "")
    if base_dofs:  # omitted when empty: launch_ros rejects an empty list (see the kernel's)
        params["collision_base_dofs"] = base_dofs
    return params


def _self_filter_params(
    collision_params: dict[str, object],
    description: object,
    joint_states_topic: str,
    padding_m: float,
    robot_mask_cameras: tuple[str, ...] = (),
    *,
    base_dofs: list[int] | None = None,
    runtime_period_from_hal: bool = False,
    kernel_link_name: Mapping[str, str] | None = None,
) -> dict[str, object]:
    """Parameters for ``openral_octomap_bridge``'s ``robot_self_filter``.

    The filter poses the SAME collision model the kernel checks (every
    ``collision_*`` key the kernel receives), indexed by the manifest's joint
    names, with each joint's ``sim_joint_name`` as an alias so a vendor
    ``/joint_states`` that spells joints the upstream way still matches.
    ``joint_states_topic`` is the one the runtime nodes read
    (``hal_joint_states_topic``: the scene's override, else a real
    ros2_control HAL's rate-limited ``~/joint_states``, else ``/joint_states``),
    so the filter poses the robot from the same stream the runner acts on.
    ``padding_m`` is the rig's ``DeployRuntime.robot_self_filter_padding_m``.
    On a mobile manipulator, ``base_dofs`` (``_collision_base_dofs``, the kernel's, computed
    once by the caller) become ``collision_base_dofs`` and, with the manifest ``base_frame``,
    make the filter hold the planar base dofs at zero, so TF needs nothing above the base;
    omitted on a fixed arm. Either is posed in the manifest ``base_frame``.
    ``joint_state_period_s`` is ``1 / action_spec.control_freq_hz`` when the manifest
    declares it (the filter interpolates joint states at the cloud stamp and refuses a
    gap of more than two periods), else the node's own default.

    ``robot_mask_cameras`` (issue #418, default none = off) names the depth cameras the
    filter also renders a robot mask for (``/openral/cameras/<cam>/robot_mask``, mono8:
    0 free, 128 uncertain, 255 robot, at the depth stamp); the hand links
    (``RobotDescription.hand_links()``) get the mask's unpadded 3-D backstop, every other
    link 10 mm.

    Example:
        >>> from openral_core import RobotDescription
        >>> d = RobotDescription.from_yaml("robots/openarm/robot.yaml")
        >>> p = _self_filter_params({}, d, "/joint_states", 0.02, ("top",))
        >>> round(p["joint_state_period_s"], 4), p["robot_mask_topics"]
        (0.0333, ['/openral/cameras/top/robot_mask'])
    """
    params = _posed_model_params(description, collision_params, base_dofs)
    params["joint_states_topic"] = joint_states_topic
    params["padding_m"] = padding_m
    rate_hz = getattr(description, "control_rate_hz", None)
    if isinstance(rate_hz, float) and rate_hz > 0.0:
        params["joint_state_period_s"] = 1.0 / rate_hz
    if runtime_period_from_hal:
        # Isaac's actual step can differ from the manifest cadence by a few
        # nanoseconds. Start fail-closed until the connected HAL admits it.
        params["joint_state_period_from_hal"] = True
        params["joint_state_period_s"] = 0.0
    hand_links = getattr(description, "hand_links", None)
    # In the collision model's naming (an MJCF-lowered model names links by body).
    rename = kernel_link_name or {}
    hands = [rename.get(h, h) for h in hand_links()] if callable(hand_links) else []
    if hands:  # omitted when empty: launch_ros rejects an empty list; the node defaults to none
        params["robot_mask_hand_links"] = hands
    if robot_mask_cameras:
        params["robot_mask_enabled"] = True
        params["robot_mask_cameras"] = list(robot_mask_cameras)
        params["robot_mask_depth_topics"] = [
            camera_topic(c, CameraTopicKind.DEPTH_IMAGE) for c in robot_mask_cameras
        ]
        params["robot_mask_camera_info_topics"] = [
            camera_topic(c, CameraTopicKind.DEPTH_CAMERA_INFO) for c in robot_mask_cameras
        ]
        params["robot_mask_topics"] = [
            camera_topic(c, CameraTopicKind.ROBOT_MASK) for c in robot_mask_cameras
        ]
    return params


def _bridge_self_clear_params(
    collision_params: Mapping[str, object],
    description: object,
    joint_states_topic: str,
    *,
    world_margin_m: float,
    unchecked_links: Sequence[str] = (),
    base_dofs: list[int] | None = None,
    sim_self_filtered: bool = True,
) -> dict[str, object]:
    """``octomap_voxel_bridge``'s self-body clear: the robot's own body is never world.

    MoveIt's occupancy-map convention. The self-filter removes the robot's own returns (a
    sim depth render shows none), so octomap never ray-clears the robot's own volume, and a
    cell marked there before the arm arrived stays and latches the kernel's world check
    against the arm itself (q5090 two-robot aisle: ~15 stale cells at the parked left hand).
    The bridge drops every occupied cell the kernel's world-voxel check would stop the body
    on (``self_cell_trips``: the cell's cube within ``world_margin_m``, the kernel's
    ``world_voxel_margin_m``, of a collision primitive, by the kernel's own distance per
    shape), posed from ``joint_states_topic`` with the model the self-filter poses
    (``_posed_model_params``). ``unchecked_links`` (the kernel's ``collision_carrier_links``)
    are never checked against the world, so they latch nothing and clear nothing. It fails
    closed (a missing or stale joint state clears nothing) and never clears a held payload's
    cells. Empty (off) for a robot with no collision model. Only in sim, and only where the
    self-filter runs (``sim_self_filtered``): elsewhere octomap already ray-clears the
    robot's volume, so the clear could only erase real world cells, and the real-hardware
    path waits on Safety-WG review and its hazard-log row.

    The kernel's trip and nothing else: a cell is cleared only once the kernel stops on it,
    and every cell it stops on is cleared. Wider (the self-filter's 20 mm padding around the
    cell centre) erased world the kernel had not reached yet (#868, #869: the floor and a
    bottle's near face under a slowly approaching hand, which then rested on them for up to
    70 ticks before any stop); a centre test capped at the margin + half a cell left the cells
    the body reaches only by an edge or corner, which still latch the kernel (#796). A cell
    is still cleared for a link the kernel exempts there (a grasp or workspace region, a
    provider's tolerance), and a checked link reaching it while that link is in it finds it
    gone.

    Example:
        >>> from openral_core import RobotDescription
        >>> d = RobotDescription.from_yaml("robots/openarm/robot.yaml")
        >>> _bridge_self_clear_params({}, d, "/joint_states", world_margin_m=0.0)
        {}
        >>> model = {"collision_n_links": 1}
        >>> p = _bridge_self_clear_params(model, d, "/joint_states", world_margin_m=0.0)
        >>> p["self_clear_enabled"], p["self_clear_margin_m"], p["base_frame"]
        (True, 0.0, 'openarm_base')
        >>> "self_clear_unchecked_links" in p
        False
        >>> p = _bridge_self_clear_params(
        ...     model, d, "/joint_states", world_margin_m=0.0, unchecked_links=["tote"]
        ... )
        >>> p["self_clear_unchecked_links"]
        ['tote']
        >>> _bridge_self_clear_params(
        ...     model, d, "/joint_states", world_margin_m=0.0, sim_self_filtered=False
        ... )
        {}
    """
    if not sim_self_filtered or int(cast("int", collision_params.get("collision_n_links", 0))) <= 0:
        return {}
    return {
        **_posed_model_params(description, collision_params, base_dofs),
        "self_clear_enabled": True,
        "self_clear_margin_m": world_margin_m,
        # An empty list has no ROS parameter type: omitted, the bridge's default is none.
        **({"self_clear_unchecked_links": list(unchecked_links)} if unchecked_links else {}),
        "joint_states_topic": joint_states_topic,
    }


# The octomap bridge's allocation guard (``octree_to_grid.cpp``, ``kMaxCells``): a ball
# needing more cells is REFUSED by the bridge, i.e. published as an empty grid -- every
# obstacle dropped. ``_coverage_ball`` refuses such a ball at launch instead.
_BRIDGE_MAX_CELLS = _DEPLOY.bridge_max_cells

#: Margin of the coverage ball over the measured reach: the kernel's real
#: ``world_voxel_margin_m`` (20 mm) plus half a 20 mm cell (the window it scans around
#: each link), plus 20 mm for the measured maximum falling short of the true one
#: (``test_deploy_e2e_coverage_ball.py`` bounds that shortfall well inside it).
_COVERAGE_MARGIN_M = _DEPLOY.coverage_margin_m
#: Reach measurement (``_ReachModel.maximise``): random joint-space samples, then the best
#: few refined by coordinate ascent, one exhaustive 1-D grid per joint per round.
_COVERAGE_SAMPLES = 4096
_COVERAGE_REFINE_SEEDS = 8
_COVERAGE_REFINE_ROUNDS = 3
_COVERAGE_REFINE_GRID = 49
_COVERAGE_SEED = 0
#: The ball for a robot with no collision model, whose map feeds no kernel check (the
#: kernel's voxel check needs the model): the pre-per-robot default.
_UNCHECKED_COVERAGE = ((0.0, 0.0, 0.5), 1.05)


class _CoverageBall(NamedTuple):
    """The world map's coverage, in ``base_frame``: a ball, and the octomap input clip.

    ``centre`` / ``radius`` is the ball the voxel bridge publishes and the kernel checks
    against; ``clip_lo`` / ``clip_hi`` is the measured reach box plus the margin, which
    lies inside the ball's bounding box: a return outside it can never be in any link's
    check window, so octomap does not integrate it.
    """

    centre: tuple[float, float, float]
    radius: float
    clip_lo: tuple[float, float, float]
    clip_hi: tuple[float, float, float]


def _xyzrpy_to_matrices(xyzrpy: NDArray[np.float64]) -> NDArray[np.float64]:
    """``(K, 6)`` xyz + URDF rpy (``Rz Ry Rx``, as the kernel composes it) -> ``(K, 4, 4)``."""
    x = np.asarray(xyzrpy, dtype=np.float64).reshape(-1, 6)
    cr, sr = np.cos(x[:, 3]), np.sin(x[:, 3])
    cp, sp = np.cos(x[:, 4]), np.sin(x[:, 4])
    cy, sy = np.cos(x[:, 5]), np.sin(x[:, 5])
    out = np.zeros((len(x), 4, 4))
    out[:, 0] = np.stack([cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr, x[:, 0]], 1)
    out[:, 1] = np.stack([sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr, x[:, 1]], 1)
    out[:, 2] = np.stack([-sp, cp * sr, cp * cr, x[:, 2]], 1)
    out[:, 3, 3] = 1.0
    return out


class _ReachModel:
    """The kernel's collision model, posed in batches: where its MOVING primitives can reach.

    The kernel's own forward kinematics over the collision params it is handed
    (``collision.cpp::forward_kinematics``: parent frame, joint origin, then the joint's
    motion), vectorised over configurations. A link is moving when a non-base joint lies
    between it and the root; a static link (pedestal, torso) cannot be driven into
    anything, and base dofs are held at zero as the kernel zeroes them (the grid rides
    the base). A capsule contributes its two segment ends with its radius, a box its
    eight corners with radius 0, so ``d . p + r`` / ``|p - c| + r`` are a primitive's
    exact farthest reach along ``d`` / from ``c`` in that configuration.
    """

    def __init__(
        self,
        params: dict[str, object],
        position_limits: list[tuple[float, float] | None],
        base_dofs: list[int],
    ) -> None:
        def ints(key: str) -> list[int]:
            return [int(v) for v in params.get(key, [])]

        def floats(key: str, width: int) -> NDArray[np.float64]:
            return np.asarray(params.get(key, []), dtype=np.float64).reshape(-1, width)

        self.parent, self.kind, self.dof = (
            ints("collision_parent"),
            ints("collision_joint_kind"),
            ints("collision_dof_index"),
        )
        self.origin = _xyzrpy_to_matrices(floats("collision_origin_xyzrpy", 6))
        self.axis = floats("collision_axis", 3)
        n_links = len(self.parent)
        # A mimic kind (3/4) reads its leader's column: multiplier * q + offset.
        self.mimic_mult = [float(v) for v in params.get("collision_mimic_multiplier", [])] or [
            1.0
        ] * n_links
        self.mimic_off = [float(v) for v in params.get("collision_mimic_offset", [])] or [
            0.0
        ] * n_links
        # A curved gripper link (`collision_curve_*`) reads its column through the curve.
        first = ints("collision_curve_point_first") or [-1] * n_links
        count = ints("collision_curve_point_count") or [0] * n_links
        pts = floats("collision_curve_points", 2) if first != [-1] * n_links else None
        self.curves: list[tuple[NDArray[np.float64], NDArray[np.float64]] | None] = [
            None if f < 0 or pts is None else (pts[f : f + c, 0], pts[f : f + c, 1])
            for f, c in zip(first, count, strict=True)
        ]
        self.base = set(base_dofs)
        n = len(self.parent)
        moving = [False] * n
        for i in range(n):  # topological order: a parent precedes its children
            driven = self.dof[i] >= 0 and self.kind[i] != 0 and self.dof[i] not in self.base
            moving[i] = driven or (self.parent[i] >= 0 and moving[self.parent[i]])
        corners = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)])
        # (link, local 4x4 of the primitive, local points (k, 3), radius) per moving primitive
        self.prims: list[tuple[int, NDArray[np.float64], NDArray[np.float64], float]] = []
        cap_xf = _xyzrpy_to_matrices(floats("collision_capsule_origin_xyzrpy", 6))
        half = floats("collision_capsule_half_length", 1)[:, 0]
        rad = floats("collision_capsule_radius", 1)[:, 0]
        for c, li in enumerate(ints("collision_capsule_link")):
            ends = np.array([[0.0, 0.0, -half[c]], [0.0, 0.0, half[c]]])
            self.prims += [(li, cap_xf[c], ends, float(rad[c]))] if moving[li] else []
        box_xf = _xyzrpy_to_matrices(floats("collision_box_origin_xyzrpy", 6))
        ext = floats("collision_box_half_extents", 3)
        for b, li in enumerate(ints("collision_box_link")):
            self.prims += [(li, box_xf[b], corners * ext[b], 0.0)] if moving[li] else []
        # An unbounded (continuous) joint sweeps one turn.
        limits = np.asarray(position_limits, dtype=np.float64).reshape(-1, 2)
        self.limits = np.where(np.isfinite(limits), limits, np.sign(limits) * np.pi)
        self.free = [
            j for j in range(len(self.limits)) if j not in self.base and j in set(self.dof)
        ]

    def extremes(self, q: NDArray[np.float64]) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """``(points (N, K, 3), radii (K,))``: every moving primitive's bounding points."""
        q = np.array(q, dtype=np.float64)
        q[:, sorted(self.base)] = 0.0
        count = len(q)
        world: list[NDArray[np.float64]] = []
        for i in range(len(self.parent)):
            motion = np.broadcast_to(np.eye(4), (count, 4, 4)).copy()
            if self.dof[i] >= 0 and self.kind[i] in (1, 2, 3, 4):
                qi = q[:, self.dof[i]]
                curve = self.curves[i]
                if curve is not None:  # the kernel's link_joint_value curve step
                    qi = np.interp(qi, curve[0], curve[1])
                if self.kind[i] in (3, 4):
                    qi = self.mimic_mult[i] * qi + self.mimic_off[i]
                a = self.axis[i] / np.linalg.norm(self.axis[i])
                if self.kind[i] in (1, 3):  # revolute: Rodrigues about the joint axis
                    k = np.array([[0.0, -a[2], a[1]], [a[2], 0.0, -a[0]], [-a[1], a[0], 0.0]])
                    motion[:, :3, :3] = (
                        np.eye(3)
                        + np.sin(qi)[:, None, None] * k
                        + (1.0 - np.cos(qi))[:, None, None] * (k @ k)
                    )
                else:  # prismatic
                    motion[:, :3, 3] = qi[:, None] * a
            local = self.origin[i] @ motion
            world.append(local if self.parent[i] < 0 else world[self.parent[i]] @ local)
        points: list[NDArray[np.float64]] = []
        radii: list[float] = []
        for li, xf, local_pts, r in self.prims:
            frame = world[li] @ xf
            points.append(frame[:, None, :3, :3] @ local_pts[None, :, :, None])
            points[-1] = points[-1][..., 0] + frame[:, None, :3, 3]
            radii += [r] * len(local_pts)
        if not points:
            return np.zeros((count, 0, 3)), np.zeros(0)
        return np.concatenate(points, axis=1), np.asarray(radii)

    def maximise(
        self,
        score: Callable[[NDArray[np.float64], NDArray[np.float64]], NDArray[np.float64]],
        *,
        seed: int,
    ) -> float:
        """The largest ``score(points, radii)`` (per config) over the joint limits.

        Random samples (each joint at its lower limit, its upper limit or uniform between,
        a third each), then the best few refined by coordinate ascent with an exhaustive
        1-D grid per joint: sampling alone stayed 20 mm short on panda_mobile at 4096
        configurations and was still climbing at 262 144.
        """
        if not self.prims:
            return -math.inf
        rng = np.random.default_rng(seed)
        lo, hi = self.limits[:, 0], self.limits[:, 1]
        pick = rng.integers(0, 3, size=(_COVERAGE_SAMPLES, len(lo)))
        q = np.where(pick == 0, lo, np.where(pick == 1, hi, rng.uniform(lo, hi, pick.shape)))
        values = score(*self.extremes(q))
        best = q[np.argsort(values)[-_COVERAGE_REFINE_SEEDS:]]
        for _ in range(_COVERAGE_REFINE_ROUNDS):
            for j in self.free:
                grid = np.linspace(lo[j], hi[j], _COVERAGE_REFINE_GRID)
                trial = np.repeat(best, len(grid), axis=0)
                trial[:, j] = np.tile(grid, len(best))
                v = score(*self.extremes(trial)).reshape(len(best), len(grid))
                keep = v.argmax(axis=1)
                best[:, j] = grid[keep]
        return float(max(values.max(), score(*self.extremes(best)).max()))


def _mjcf_kernel_link_names(
    description: RobotDescription,
    model: Any,  # reason: mujoco.MjModel has no type stubs
) -> dict[str, str]:
    """Manifest link -> its name in a kernel model lowered from this MJCF (its body name).

    ``lower_collision_params`` names each link after its MJCF body, so link-name
    parameters written in the manifest's naming (``grasp_contact_links``,
    ``tracked_grasp_extra_contact_links``) are refused by a kernel loaded from it: the
    SO-100's ``gripper_finger`` / ``gripper_base`` are ``Moving_Jaw`` / ``Fixed_Jaw`` there.
    Mapped as the collision lowering maps them (``_mjcf_link_bodies``).
    """
    from openral_safety.urdf_lowering import _mjcf_link_bodies

    return {
        link: str(model.body(body).name)
        for link, body in _mjcf_link_bodies(description, model).items()
    }


def _kernel_collision_model(
    description: RobotDescription,
    manifest_dir: pathlib.Path,
    margin_m: float,
    carrier_links: Sequence[str] = (),
) -> tuple[dict[str, object], RobotDescription, dict[str, str]]:
    """The kernel's collision model for ``description``: MJCF-lowered where usable, else manifest.

    ``carrier_links`` are the scene carriers ``sim_scene_description`` already made links of
    ``description`` (#773). The MJCF has no body for one, so:

    * a robot whose manifest has collision geometry of its own keeps the manifest model,
      which has the carrier;
    * a robot whose manifest has none (Sawyer, WidowX) gets its MJCF model with each
      carrier appended as a fixed link of the carrying link's body
      (``_mjcf_model_with_carriers``). Its manifest model would be the carrier alone.

    Returns ``(collision_params, curve_robot, kernel_link_name)``: the ``collision_*``
    parameters, the robot whose gripper curves ``with_joint_curves`` re-attaches, and the
    manifest link -> kernel link name map (empty unless the model is the MJCF's).

    Raises:
        ROSConfigError: A carrier on a robot left with no arm model to add it to (no
            manifest geometry and no usable MJCF lowering), or one that cannot be placed
            in the MJCF model. The kernel never starts on a carrier-only model.
    """
    from openral_core.exceptions import ROSConfigError
    from openral_safety.envelope_loader import collision_params_from_description

    collision_params: dict[str, object] = collision_params_from_description(
        description, margin_m=margin_m
    )
    curve_robot = description
    # Manifest link -> the kernel's link name. Identity unless the model is lowered from
    # the MJCF, whose links are its body names (SO-100's `gripper_base` is `Fixed_Jaw`):
    # link-name parameters handed to the kernel are translated through it.
    kernel_link_name: dict[str, str] = {}
    manifest_params = collision_params
    # Geometry the manifest gives the robot itself, not the carriers the scene added.
    own_geometry = any(g.link_name not in carrier_links for g in description.collision_geometry)
    mjcf_adopted = False
    if description.assets.mjcf and carrier_links and own_geometry:
        # The MJCF has no body for a scene carrier: the kernel would refuse
        # `collision_carrier_links` at configure. Keep the manifest model, which has it.
        print(
            f"[deploy_e2e] scene carriers {carrier_links}: keeping the manifest "
            "self-collision model (the MJCF has no carrier link)",
            flush=True,
        )
    elif description.assets.mjcf:
        try:
            import mujoco
            from openral_core.assets import resolve_asset
            from openral_safety.mjcf_lowering import lower_collision_params
            from openral_safety.urdf_lowering import with_twin_gripper_curves

            _mjcf_path = resolve_asset(description.assets.mjcf, "mjcf", manifest_dir=manifest_dir)
            model = mujoco.MjModel.from_xml_path(str(_mjcf_path))
            # Floor at 0.0, this branch's margin before it honoured the
            # workcell: a negative robot margin (so101's grazing exception) was
            # signed off for the manifest geometry, not for an MJCF lowering.
            mjcf_params = lower_collision_params(
                model, [j.name for j in description.joints], margin_m=max(margin_m, 0.0)
            )
            # Only override the manifest model when the MJCF actually yields a
            # self-collision model. MJCFs whose collision geoms are meshes (e.g.
            # bimanual openarm) lower to {"self_collision_enabled": False}; using
            # that would silently DISABLE self-collision, so keep the manifest's
            # hand-authored capsules + ACM instead.
            mismatches = (
                _mjcf_dof_mismatches(model, mjcf_params, list(description.joints))
                if mjcf_params.get("self_collision_enabled")
                else []
            )
            if mismatches:
                # A link reading another joint's angle is a wrong safety model, not a
                # coarser one: keep the manifest's, which indexes joints by name.
                print(
                    "[deploy_e2e] MJCF self-collision lowering REFUSED: its joint columns "
                    "disagree with the manifest; keeping the manifest self-collision model. "
                    + "; ".join(mismatches[:6])
                    + (f" (+{len(mismatches) - 6} more)" if len(mismatches) > 6 else ""),
                    flush=True,
                )
            elif mjcf_params.get("self_collision_enabled"):
                # A normalised twin gripper's [0, 1] column in the MJCF joint's units. Both
                # are computed before anything is adopted, so a refusal from either keeps
                # the manifest model whole.
                mjcf_curve_robot = with_twin_gripper_curves(description, model)
                mjcf_link_names = _mjcf_kernel_link_names(description, model)
                curve_robot, kernel_link_name = mjcf_curve_robot, mjcf_link_names
                collision_params = mjcf_params
                mjcf_adopted = True
            else:
                print(
                    "[deploy_e2e] MJCF has no primitive collision geometry; "
                    "keeping the manifest self-collision model.",
                    flush=True,
                )
        except Exception as exc:  # never let a geometry hiccup block the boot
            print(
                f"[deploy_e2e] MJCF self-collision lowering failed: {exc!r}; "
                "using manifest geometry",
                flush=True,
            )
            if not own_geometry:
                # ponytail: a fallback, not a refusal. Sawyer's shipped path is a real deploy
                # (`hal.real`), and mujoco / robot-descriptions are openral-hal's `arm-sim`
                # extra: a real host without them starts on the scalar envelope today.
                # Refusing here would stop that deploy; make it a refusal once such a
                # robot's manifest carries collision_geometry or its twin ships with the
                # base install.
                print(
                    f"[deploy_e2e] WARNING: {description.name} has no manifest "
                    "collision_geometry and its MJCF lowering failed (above), so the safety "
                    "kernel starts with NO collision model: no self-collision, world-voxel "
                    "or peer check on any link, the scalar joint envelope only.",
                    flush=True,
                )
    if carrier_links and not own_geometry:
        if not mjcf_adopted:
            missing = (
                "its MJCF lowered no usable model (the [deploy_e2e] line above says why)"
                if description.assets.mjcf
                else "the robot declares no MJCF"
            )
            raise ROSConfigError(
                f"{description.name}: scene carrier(s) {list(carrier_links)} would be the "
                "kernel's whole collision model: the manifest has no collision_geometry and "
                f"{missing}, so no robot link would be checked. Give the manifest "
                "collision_geometry (`openral collision lower`) or drop `collision` from the "
                "link_attachments entry."
            )
        base = set(description.base_joints or [])
        _refuse_a_carrier_beside_no_moving_geometry(
            collision_params,
            [i for i, j in enumerate(description.joints) if j.name in base],
            carrier_links,
            description.name,
        )
        collision_params = _mjcf_model_with_carriers(
            collision_params, manifest_params, carrier_links, kernel_link_name, description.name
        )
        print(
            f"[deploy_e2e] scene carriers {list(carrier_links)}: appended to the MJCF "
            "self-collision model (the manifest has no collision geometry)",
            flush=True,
        )
    return collision_params, curve_robot, kernel_link_name


def _links_a_joint_moves(params: Mapping[str, object], base_dofs: Sequence[int] = ()) -> set[int]:
    """The links the arm moves: it, or a link above it, is set by a joint column.

    A column in ``base_dofs`` does not count: the kernel holds the planar base at zero, so
    a link only the base moves is static in the model.

    Example:
        >>> model = {"collision_parent": [-1, 0, 1, 0], "collision_dof_index": [-1, 0, -1, -1]}
        >>> sorted(_links_a_joint_moves(model))
        [1, 2]
        >>> sorted(_links_a_joint_moves(model, base_dofs=[0]))
        []
    """
    parent = [int(v) for v in cast("list[int]", params.get("collision_parent", []))]
    dof = [int(v) for v in cast("list[int]", params.get("collision_dof_index", []))]
    moved: set[int] = set()
    for link in range(len(parent)):
        at = link
        for _ in range(len(parent)):  # a chain is at most every link long
            if at < 0:
                break
            if at < len(dof) and dof[at] >= 0 and dof[at] not in base_dofs:
                moved.add(link)
                break
            at = parent[at]
    return moved


def _refuse_a_carrier_beside_no_moving_geometry(
    params: Mapping[str, object], base_dofs: Sequence[int], carrier_links: Sequence[str], robot: str
) -> None:
    """Refuse a carrier on a model that has primitives, but none on a link a joint moves.

    An MJCF model is adopted when it has one primitive anywhere. With primitives on a fixed
    pedestal alone it is no arm model: no moving link would be checked against the carrier,
    the world or a peer (``_links_a_joint_moves`` says what moves).

    Raises:
        ROSConfigError: No link with a primitive is moved by a joint.
    """
    from openral_core.exceptions import ROSConfigError

    names = [str(n) for n in cast("list[str]", params.get("collision_link_names", []))]
    with_geometry = {
        int(i)
        for key, links in params.items()
        if key.startswith("collision_") and key.endswith("_link") and isinstance(links, list)
        for i in links
    }
    if with_geometry & _links_a_joint_moves(params, base_dofs):
        return
    static = sorted(names[i] for i in with_geometry if i < len(names))
    raise ROSConfigError(
        f"{robot}: scene carrier(s) {list(carrier_links)} cannot be appended to the MJCF kernel "
        f"model: its only collision primitives are on links no arm joint moves ({static}), so "
        "no moving link would be checked against the carrier, the world or a peer. Give the "
        "manifest collision_geometry (`openral collision lower`) or drop `collision` from the "
        "link_attachments entry."
    )


def _pairs_in_kernel_naming(
    pairs: Sequence[tuple[str, str]],
    collision_params: Mapping[str, object],
    kernel_link_name: Mapping[str, str],
) -> list[tuple[str, str]]:
    """Workcell allowed pairs, written in the manifest's link names, in the kernel model's.

    A name the model has is kept (a scene carrier, or a pair already written in the model's
    naming); any other is translated through ``kernel_link_name`` (identity unless the model
    is the MJCF's). An unknown name passes through, for ``merge_extra_allowed_pairs`` to
    refuse.

    Example:
        >>> _pairs_in_kernel_naming(
        ...     [("Tray", "upper_arm_link")],
        ...     {"collision_link_names": ["wx250s/upper_arm_link", "Tray"]},
        ...     {"upper_arm_link": "wx250s/upper_arm_link"},
        ... )
        [('Tray', 'wx250s/upper_arm_link')]
    """
    names = set(cast("list[str]", collision_params.get("collision_link_names", [])))

    def resolve(link: str) -> str:
        return link if link in names else kernel_link_name.get(link, link)

    return [(resolve(a), resolve(b)) for a, b in pairs]


def _links_rigid_with(link: int, parent: Sequence[int], joint_kind: Sequence[int]) -> list[int]:
    """``link`` and every link joined to it through fixed joints only (kind 0), sorted.

    Example:
        >>> _links_rigid_with(2, [-1, 0, 1, 2], [0, 1, 0, 0])
        [1, 2, 3]
    """
    rigid = {link}
    grown = True
    while grown:  # ponytail: a fixed chain is a handful of links; re-scan until stable
        grown = False
        for i, p in enumerate(parent):
            if joint_kind[i] == 0 and p >= 0 and (i in rigid) != (p in rigid):
                rigid |= {i, p}
                grown = True
    return sorted(rigid)


def _mjcf_model_with_carriers(
    mjcf_params: Mapping[str, object],
    manifest_params: Mapping[str, object],
    carrier_links: Sequence[str],
    kernel_link_name: Mapping[str, str],
    robot: str,
) -> dict[str, object]:
    """An MJCF-lowered kernel model with each scene carrier appended as a fixed link.

    ``manifest_params`` is the manifest lowering of the same robot, which has each carrier
    (``sim_scene_description``): its parent link and its primitives are read from there. In
    the result a carrier is a fixed child of the carrying link's MJCF body
    (``kernel_link_name``), with its primitives in that body's frame, and is allowed against
    the links rigid with that body only (the rule the manifest path applies), so it is
    checked against every link that moves relative to it. Every link, primitive and pair
    of ``mjcf_params`` is kept as it is.

    Raises:
        ROSConfigError: A carrier whose carrying link has no body in the MJCF model or is
            a stand-in for another body (the body is not named after the link), whose name
            an MJCF body already uses, or whose primitives carry a hull.

    Example:
        >>> mjcf = {
        ...     "collision_n_links": 2,
        ...     "collision_parent": [-1, 0],
        ...     "collision_joint_kind": [0, 1],
        ...     "collision_dof_index": [-1, 0],
        ...     "collision_origin_xyzrpy": [0.0] * 12,
        ...     "collision_axis": [0.0, 0.0, 1.0] * 2,
        ...     "collision_link_names": ["twin/base", "twin/arm"],
        ...     "collision_allowed_pairs": [0, 1],
        ...     "collision_capsule_link": [1],
        ...     "collision_capsule_radius": [0.02],
        ...     "collision_capsule_half_length": [0.1],
        ...     "collision_capsule_origin_xyzrpy": [0.0] * 6,
        ... }
        >>> manifest = {
        ...     "collision_n_links": 3,
        ...     "collision_parent": [-1, 0, 1],
        ...     "collision_origin_xyzrpy": [0.0] * 18,
        ...     "collision_axis": [0.0, 0.0, 1.0] * 3,
        ...     "collision_link_names": ["base", "arm", "Tote"],
        ...     "collision_box_link": [2],
        ...     "collision_box_half_extents": [0.1, 0.2, 0.01],
        ...     "collision_box_origin_xyzrpy": [0.3, 0.0, 0.0, 0.0, 0.0, 0.0],
        ... }
        >>> out = _mjcf_model_with_carriers(mjcf, manifest, ["Tote"], {"arm": "twin/arm"}, "r")
        >>> out["collision_link_names"], out["collision_parent"], out["collision_box_link"]
        (['twin/base', 'twin/arm', 'Tote'], [-1, 0, 1], [2])
        >>> out["collision_allowed_pairs"], out["collision_capsule_link"]
        ([0, 1, 2, 1], [1])
    """
    from openral_core.exceptions import ROSConfigError

    def ints(params: Mapping[str, object], key: str) -> list[int]:
        return [int(v) for v in cast("list[int]", params.get(key, []))]

    out: dict[str, object] = {
        k: list(v) if isinstance(v, list) else v for k, v in mjcf_params.items()
    }
    names = [str(n) for n in cast("list[str]", out["collision_link_names"])]
    parent = ints(out, "collision_parent")
    kind = ints(out, "collision_joint_kind")
    pairs = ints(out, "collision_allowed_pairs")
    manifest_names = [str(n) for n in cast("list[str]", manifest_params["collision_link_names"])]
    manifest_parent = ints(manifest_params, "collision_parent")
    if any(k.startswith("collision_hull_") or k == "collision_box_hull" for k in manifest_params):
        raise ROSConfigError(
            f"{robot}: scene carrier(s) {list(carrier_links)} cannot be appended to the MJCF "
            "kernel model: the manifest lowering carries box hulls, which index rows this "
            "merge does not renumber."
        )
    for carrier in carrier_links:
        if carrier not in manifest_names:
            raise ROSConfigError(
                f"{robot}: scene carrier {carrier!r} is not a link of the lowered manifest."
            )
        row = manifest_names.index(carrier)
        carrying = manifest_names[manifest_parent[row]] if manifest_parent[row] >= 0 else ""
        body = kernel_link_name.get(carrying, "")
        if carrier in names or body not in names:
            raise ROSConfigError(
                f"{robot}: scene carrier {carrier!r} cannot be appended to the MJCF kernel "
                f"model: "
                + (
                    f"an MJCF body is already named {carrier!r}."
                    if carrier in names
                    else f"its carrying link {carrying!r} has no body in the MJCF, so there "
                    "is no frame to place its collision in. Carry it on a link the MJCF "
                    "models, or give the manifest collision_geometry "
                    "(`openral collision lower`)."
                )
            )
        if body.rsplit("/", 1)[-1] != carrying:
            # `_mjcf_link_bodies` maps a manifest link through its joint, so a stand-in
            # (WidowX's `finger_pair`, one link for two fingers) lands on a body that is
            # not it (`wx250s/left_finger_link`). A real link's body carries the link's
            # own name, at most behind the twin's namespace (`wx250s/gripper_link`).
            raise ROSConfigError(
                f"{robot}: scene carrier {carrier!r} cannot be appended to the MJCF kernel "
                f"model: its carrying link {carrying!r} is a manifest stand-in, mapped to "
                f"the MJCF body {body!r}, which is not that link. The carrier would ride "
                "that body at an offset written for another frame. Carry it on a link the "
                "MJCF models under its own name, or give the manifest collision_geometry "
                "(`openral collision lower`)."
            )
        at = names.index(body)
        new = len(names)
        names.append(carrier)
        parent.append(at)
        kind.append(0)  # fixed
        cast("list[int]", out["collision_dof_index"]).append(-1)
        # The carrier's origin (identity) and its primitives' offsets are applied in the
        # MJCF body's frame: for these twins that body is the sim's link, the frame the
        # scene's `collision` is written in.
        for key in ("collision_origin_xyzrpy", "collision_axis"):
            values = cast("list[float]", manifest_params[key])
            stride = len(values) // len(manifest_names)
            cast("list[float]", out[key]).extend(values[row * stride : (row + 1) * stride])
        # Its primitives, family by family (capsule, box): each family's parallel arrays.
        for link_key, links in manifest_params.items():
            if not (link_key.startswith("collision_") and link_key.endswith("_link")):
                continue
            if not isinstance(links, list):
                continue
            prefix = link_key[: -len("link")]
            rows = [i for i, li in enumerate(links) if int(li) == row]
            for key, cells in manifest_params.items():
                if not key.startswith(prefix) or not isinstance(cells, list) or not rows:
                    continue
                stride = len(cells) // len(links)
                target = cast("list[object]", out.setdefault(key, []))
                for i in rows:
                    target.extend(
                        [new] if key == link_key else cells[i * stride : (i + 1) * stride]
                    )
        # Allowed against what is rigid with the carrying body: those distances never
        # change. Everything that moves relative to it stays checked, the hand included.
        for other in _links_rigid_with(at, parent[:new], kind):
            pairs.extend([new, other])
    out["collision_link_names"] = names
    out["collision_parent"] = parent
    out["collision_joint_kind"] = kind
    out["collision_allowed_pairs"] = pairs
    out["collision_n_links"] = len(names)
    return out


def _refuse_tracking_on_a_renamed_kernel(
    object_tracking: str, kernel_link_name: Mapping[str, str], robot: str
) -> None:
    """Refuse the object tracker beside a kernel that names the hand's links differently.

    The tracker publishes grasp declarations and payloads in the manifest's links and their
    URDF / TF frames. A kernel lowered from the MJCF names (and frames) them after its
    bodies: a renamed link is refused (``link_not_allowed``), and renaming alone would place
    each payload in the wrong frame (#754 review).

    Raises:
        ROSConfigError: tracking is on and ``kernel_link_name`` renames a link.

    Example:
        >>> _refuse_tracking_on_a_renamed_kernel("tracking", {"base": "base"}, "so101_follower")
        >>> _refuse_tracking_on_a_renamed_kernel("off", {"hand": "panda_hand"}, "franka_panda")
    """
    renamed = sorted(k for k, v in kernel_link_name.items() if k != v)
    if object_tracking != "off" and renamed:
        from openral_core.exceptions import ROSConfigError

        raise ROSConfigError(
            f"object_tracking={object_tracking} needs a kernel model in the manifest's link "
            f"naming, but {robot!r}'s is lowered from its MJCF, which renames {renamed[:4]}. "
            "Give the manifest collision_geometry (`openral collision lower`) or run with "
            "object_tracking off."
        )


def _refuse_twin_only_geometry_on_real(description: RobotDescription, hal_mode: str) -> None:
    """Refuse a real deploy whose kernel collision model was fitted to a sim twin alone.

    A manifest with ``collision_geometry`` but no ``assets.urdf`` has no vendor description
    of the real robot behind that geometry: it was lowered from the MJCF twin (ALOHA's from
    gym-aloha, whose arm placement and finger travel need not match a real cell). Sim may
    use it; a real cell must be measured first (a URDF of the rig, then
    ``openral collision lower``).

    Raises:
        ROSConfigError: ``hal_mode == "real"`` with such a manifest.

    Example:
        >>> from openral_core import RobotDescription
        >>> d = RobotDescription.from_yaml("robots/aloha_bimanual/robot.yaml")
        >>> _refuse_twin_only_geometry_on_real(d, "sim")
    """
    if hal_mode == "real" and description.collision_geometry and not description.assets.urdf:
        from openral_core.exceptions import ROSConfigError

        raise ROSConfigError(
            f"{description.name}: its collision_geometry was fitted to the sim twin only (no "
            "assets.urdf of the real robot), so the safety kernel would check a real cell "
            "against the twin's layout. Measure the rig (a URDF, then `openral collision "
            "lower`) before a real deploy."
        )


def _hand_links_in_kernel_naming(
    params: Mapping[str, object], kernel_link_name: Mapping[str, str]
) -> dict[str, object]:
    """``params`` with the workspace-contact and exemption-provider hand links renamed.

    Both rules name ``RobotDescription.hand_links()`` in the manifest's naming; a kernel
    model lowered from the MJCF knows those links by their body names
    (``_mjcf_kernel_link_names``) and refuses any other name.

    Example:
        >>> _hand_links_in_kernel_naming(
        ...     {"workspace_contact_links": ["gripper_finger"], "other": 1},
        ...     {"gripper_finger": "Moving_Jaw"},
        ... )
        {'workspace_contact_links': ['Moving_Jaw'], 'other': 1}
    """
    out = dict(params)
    for key in ("workspace_contact_links", "exemption_provider_links"):
        links = out.get(key)
        if isinstance(links, list):
            out[key] = [kernel_link_name.get(str(link), str(link)) for link in links]
    return out


def _mjcf_dof_mismatches(
    model: Any,  # reason: mujoco.MjModel has no type stubs
    lowered: dict[str, object],
    joints: list[JointSpec],
) -> list[str]:
    """Where an MJCF lowering's ``collision_dof_index`` disagrees with the manifest by name.

    ``lower_collision_params`` numbers links by movable-joint ordinal, one joint per body,
    because an MJCF's joint names need not match the manifest's (SO-101's ``Rotation`` vs
    ``shoulder_pan``). That ordinal drifts when a body carries several joints (a planar
    base: x, y, yaw on one body) or when a movable joint is not a commanded column (a
    mimic finger): every later link then reads another joint's angle in the kernel's FK.
    Where an MJCF joint IS named like a manifest joint (its ``sim_joint_name``, the
    manifest's own name for it in the MJCF, else its ``name``), its link must read that
    column; a body with several hinge/slide joints cannot be represented at all. Joints
    with no manifest namesake are not judged (the ordinal mapping is the contract there).

    Returns:
        One line per disagreement; empty when the lowering is consistent.
    """
    import mujoco as mj

    index = {j.sim_joint_name or j.name: i for i, j in enumerate(joints)}
    dof = cast("list[int]", lowered.get("collision_dof_index", []))
    movable = (int(mj.mjtJoint.mjJNT_HINGE), int(mj.mjtJoint.mjJNT_SLIDE))
    by_body: dict[int, list[str]] = {}
    for ji in range(int(model.njnt)):
        if int(model.jnt_type[ji]) in movable:
            name = mj.mj_id2name(model, mj.mjtObj.mjOBJ_JOINT, ji) or ""
            by_body.setdefault(int(model.jnt_bodyid[ji]), []).append(name)
    out: list[str] = []
    for body, names in sorted(by_body.items()):
        link = body - 1  # lower_collision_params skips the world body
        bname = mj.mj_id2name(model, mj.mjtObj.mjOBJ_BODY, body) or f"body_{body}"
        if len(names) > 1:
            out.append(f"{bname}: {len(names)} joints {names} on one body (one per link)")
        elif names[0] in index and 0 <= link < len(dof) and dof[link] != index[names[0]]:
            out.append(
                f"{bname}: joint {names[0]} is manifest column {index[names[0]]}, "
                f"lowered to column {dof[link]}"
            )
    return out


def _coverage_ball(
    collision_params: dict[str, object],
    position_limits: list[tuple[float, float] | None],
    base_dofs: list[int],
    resolution_m: float,
) -> _CoverageBall:
    """The world map's coverage for THIS robot: its moving links' reach, plus a margin.

    Sized by the robot, not by the cell cap. The fixed ball this replaced -- 1.05 m
    about ``(0, 0, 0.5)``, measured on panda_mobile -- left the OpenArm's arms, which
    hang from a torso-top ``base_frame``, reaching 108 mm below it: a bin the arm can
    reach was a kernel blind spot. Both the centre and the radius are now measured the
    way that radius was: over the joint limits, against the SAME collision model the
    kernel is handed (``_swept_surface_extremes``). The centre is the middle of the
    reach box, the radius the farthest reach from it plus ``_COVERAGE_MARGIN_M``.

    A radius, not a box, because the grid's lattice is the OctoMap's: its axes turn
    relative to ``base_frame`` as the robot does, and only a ball is invariant to that.
    Reach is a property of the arm, so this does not vary with ``hal_mode``.

    Raises:
        ROSConfigError: the ball needs more cells at ``resolution_m`` than the bridge
            will publish (``_BRIDGE_MAX_CELLS``), which it would turn into an empty grid.
    """
    from openral_core.exceptions import ROSConfigError

    if int(cast("int", collision_params.get("collision_n_links", 0))) <= 0:
        (cx, cy, cz), r = _UNCHECKED_COVERAGE
        print(
            f"[deploy_e2e] no collision model: world map covers the default ball "
            f"(centre {(cx, cy, cz)}, radius {r} m); no kernel voxel check reads it.",
            flush=True,
        )
        ball = _CoverageBall((cx, cy, cz), r, (cx - r, cy - r, cz - r), (cx + r, cy + r, cz + r))
    else:
        reach = _ReachModel(collision_params, position_limits, base_dofs)

        def along(
            d: NDArray[np.float64],
        ) -> Callable[[NDArray[np.float64], NDArray[np.float64]], NDArray[np.float64]]:
            return lambda p, r: (p @ d + r).max(axis=1)

        axes = np.eye(3)
        hi = np.array([reach.maximise(along(d), seed=_COVERAGE_SEED) for d in axes])
        lo = -np.array([reach.maximise(along(-d), seed=_COVERAGE_SEED) for d in axes])
        centre = np.round((lo + hi) / 2.0, 3)
        farthest = reach.maximise(
            lambda p, r: (np.linalg.norm(p - centre, axis=2) + r).max(axis=1),
            seed=_COVERAGE_SEED,
        )
        radius = math.ceil((farthest + _COVERAGE_MARGIN_M) * 1000.0) / 1000.0
        m = _COVERAGE_MARGIN_M
        ball = _CoverageBall(
            (float(centre[0]), float(centre[1]), float(centre[2])),
            radius,
            (float(lo[0] - m), float(lo[1] - m), float(lo[2] - m)),
            (float(hi[0] + m), float(hi[1] + m), float(hi[2] + m)),
        )
    cells = _world_voxel_max_cells(ball.radius, resolution_m)
    if cells > _BRIDGE_MAX_CELLS:
        raise ROSConfigError(
            f"the world map's coverage ball (radius {ball.radius} m about {ball.centre}) needs "
            f"{cells} cells at {resolution_m} m, more than the voxel bridge publishes "
            f"({_BRIDGE_MAX_CELLS}); it would publish an empty grid. Coarsen "
            "OPENRAL_OCTOMAP_RESOLUTION_M or run without the octomap leg."
        )
    return ball


def _octomap_input_bounds(
    ball: _CoverageBall, description: RobotDescription, *, hal_mode: str
) -> dict[str, float]:
    """``octomap_server``'s input-cloud clip: the robot's reach box plus the margin.

    Returns the ``point_cloud_{min,max}_{x,y,z}`` parameters, in the map frame
    (``base_frame``). A return outside it is outside every link's check window, so
    integrating it is pure cost: on Thor the floor 0.7 m below the base and the wall
    3 m out were most of the ZED cloud.

    Empty for a mobile robot: ``octomap_server`` clips in its ``frame_id``, which is
    then ``odom`` (``_octomap_frames``), so a box about the base would stay at the
    start pose and drop every return once the robot drove off it (an empty map, so
    no world voxels near the robot). ``sensor_model.max_range`` still bounds the rays.
    """
    fixed_frame, base_frame = _octomap_frames(description, hal_mode=hal_mode)
    if fixed_frame != base_frame:
        return {}
    return {
        f"point_cloud_{side}_{axis}": value
        for side, corner in (("min", ball.clip_lo), ("max", ball.clip_hi))
        for axis, value in zip("xyz", corner, strict=True)
    }


def _cloud_shows_the_robot(
    hal_mode: str, scene_backend: str | None, *, estimated_depth: bool = False
) -> bool:
    """Whether the octomap input cloud contains the robot's own body, so it needs the self filter.

    A real depth camera sees the arm. In sim it depends on who makes the cloud: the MuJoCo
    sensor bridge ray-casts with the robot's bodies transparent, but an Isaac Sim scene
    renders its depth camera with the robot in view (``read_depth_clouds``), and DA3's
    estimate from an RGB camera (``estimated_depth``: ``DeployRuntime.
    estimated_depth_camera``) sees the arm in any backend. Unfiltered, those returns become
    occupied voxels on the arm and the kernel's world-voxel check stops every motion as a
    collision with the robot itself.

    Example:
        >>> _cloud_shows_the_robot("sim", "isaacsim"), _cloud_shows_the_robot("sim", "mujoco")
        (True, False)
        >>> _cloud_shows_the_robot("sim", "mujoco", estimated_depth=True)
        True
    """
    return hal_mode == "real" or scene_backend == "isaacsim" or estimated_depth


#: Default ``kind: depth_estimator`` rSkill and sidecar port for
#: ``DeployRuntime.estimated_depth_camera`` (``estimated_depth_rskill`` overrides the skill):
#: DA3METRIC-LARGE, canonical focal-300 depth, Apache-2.0. Its own port so mono SLAM's
#: sidecar on 5771 can run beside it.
_ESTIMATED_DEPTH_RSKILL = DEFAULT_ESTIMATED_DEPTH_RSKILL
_ESTIMATED_DEPTH_PORT = 5772
#: The estimated-depth provider's lifecycle node: a reasoner lifecycle peer.
_ESTIMATED_DEPTH_PROVIDER = "openral_estimated_depth_provider"
#: The mono SLAM path's depth skill: DA3-SMALL, which predicts its own camera.
_SLAM_DEPTH_RSKILL = "rskill-da3_small-any-depth"
_SLAM_DEPTH_PORT = 5771


def _depth_rskill_manifest(ref: str) -> str:
    """The ``rskill.yaml`` a depth-skill reference names: a path to it, or a ``rskills/`` dir.

    ``openral_rskill.depth_estimator.depth_rskill_manifest`` over this launch's skill tree,
    the rule ``openral deploy`` applies before launch (it forwards an absolute path).

    Example:
        >>> _depth_rskill_manifest(_SLAM_DEPTH_RSKILL).endswith(
        ...     "rskills/rskill-da3_small-any-depth/rskill.yaml"
        ... )
        True
    """
    from openral_rskill.depth_estimator import depth_rskill_manifest

    return str(depth_rskill_manifest(ref, _RSKILLS_DIR))


def _depth_sidecar_process(manifest: str, port: int, name: str) -> object:
    """The sidecar ``tools/depth_estimator_sidecar.py`` boots for a depth_estimator rSkill.

    Its launcher needs an interpreter that imports ``openral_core`` / ``openral_rskill``
    (the manifest + license gate), hence the launch's own ``sys.executable``, plus ``uv``
    on PATH: it provisions the backend's venv on first boot (minutes). If an operator-run
    sidecar already holds the port this one fails to bind and exits without tearing the
    launch down, so the external one keeps serving.
    """
    from launch.actions import ExecuteProcess

    tool = str(_REPO_ROOT / "tools" / "depth_estimator_sidecar.py")
    cmd = [sys.executable, tool, "--manifest", manifest, "--port", str(port)]
    return ExecuteProcess(cmd=cmd, name=name, output="screen")


def _optical_mounts(sensors: Sequence[SensorSpec], hal_mode: str) -> dict[str, str]:
    """``{mount frame: optical child}`` the launch publishes for RGB cameras on a real deploy.

    The object lift looks an RGB camera up in
    ``openral_core.depth_extrinsic.image_frame_id``; where that is the REP-103 optical
    child of the camera's mount frame (its own body-convention mount, or the sensor it
    ``shares_mount_with``), this names ``{mount frame: that child}`` — a loop over
    ``openral_core.depth_extrinsic.optical_mount``, the rule ``image_frame_id`` itself
    reads, so the launch publishes exactly the frame the lift reads.
    In sim the sensor bridge publishes it; on hardware the launch must, or every
    detection from the camera is dropped. ``sensors`` must be the set the lift resolves
    over (the manifest's sensors and its ``sensor_bundles``'), plus the scene's.

    Example:
        >>> from openral_core import RobotDescription
        >>> metal = RobotDescription.from_yaml("robots/makermods_metal/robot.yaml").sensors
        >>> _optical_mounts(metal, "real")
        {'top_camera': 'top_camera_optical_frame'}
        >>> _optical_mounts(metal, "sim")
        {}
    """
    from openral_core.depth_extrinsic import optical_mount

    if hal_mode == "sim":
        return {}
    placed = (optical_mount(s, sensors) for s in sensors if s.modality == "rgb")
    return {m.frame: m.optical for m in placed if m is not None and m.optical != m.frame}


def _scene_robot_world_pose(scene: DeployScene | None) -> Pose6D | None:
    """Where this robot's map sits in its scene's shared ``world``; ``None`` for one robot.

    ``openral deploy fleet`` (OpenRAL Pro) starts each robot's graph with
    ``$OPENRAL_SCENE_ROBOT`` on a one-robot slice it writes of the shared scene: its
    ``base_pose`` is its start in ``world``, where its map's origin is.
    """
    from openral_core import SHARED_SCENE_FRAME
    from openral_core.scene_paths import SCENE_ROBOT_ENV

    if scene is None or not os.environ.get(SCENE_ROBOT_ENV) or scene.base_pose is None:
        return None
    return scene.base_pose if scene.base_pose.frame_id == SHARED_SCENE_FRAME else None


def _env_scene_peers() -> list[ScenePeer]:
    """``$OPENRAL_SCENE_PEERS`` parsed, as ``openral deploy run`` parses it.

    Raises:
        ROSConfigError: The variable is set but malformed.
    """
    from openral_core.exceptions import ROSConfigError
    from openral_core.scene_paths import SCENE_PEERS_ENV, parse_scene_peers

    try:
        return parse_scene_peers(os.environ.get(SCENE_PEERS_ENV))
    except ValueError as exc:
        raise ROSConfigError(str(exc)) from exc


def _scene_peers(world_pose: Pose6D | None, hal_mode: str) -> list[ScenePeer]:
    """``$OPENRAL_SCENE_PEERS``; peers need this robot to have a pose in the shared ``world``.

    A real robot with peers also needs a chrony-disciplined clock (HZ-0137-11), checked here
    as well as in ``openral deploy run`` so a direct ``ros2 launch`` is checked too.

    Raises:
        ROSConfigError: ``$OPENRAL_SCENE_PEERS`` is malformed, or peers are listed and the
            robot has no ``world`` pose, the graph runs
            under SROS2 (``refuse_peers_under_sros2``, #793), its domain is not distinct from
            theirs, or (``hal_mode == "real"``) its clock is not synchronised.
    """
    from openral_core.clock_sync import chrony_tracking, require_synced_clock
    from openral_core.exceptions import ROSConfigError
    from openral_core.scene_paths import (
        SCENE_PEERS_ENV,
        refuse_peers_under_sros2,
        require_peer_domains,
    )

    peers = _env_scene_peers()
    if peers and world_pose is None:
        raise ROSConfigError(
            f"{SCENE_PEERS_ENV} lists peers, but this robot has no base_pose in the shared "
            "world frame: a peer's goal could not be placed in its map."
        )
    refuse_peers_under_sros2(peers, os.environ)
    require_peer_domains(peers, os.environ.get("ROS_DOMAIN_ID"))
    if hal_mode == "real" and peers:
        require_synced_clock(chrony_tracking())
    return peers


def _world_map_tf_node(world_pose: Pose6D, map_frame: str) -> Node:
    """Static ``world -> map_frame`` TF: the robot's map origin in the scene's shared world.

    tf2's parent -> child transform is the child's pose in the parent, so it is the
    ``base_pose`` itself (``deploy fleet``'s slice re-expresses goals through its inverse).
    """
    x, y, z = (str(v) for v in world_pose.xyz)
    qx, qy, qz, qw = (str(v) for v in world_pose.quat_xyzw)
    return Node(
        package="tf2_ros",
        executable="static_transform_publisher",
        name=f"static_{world_pose.frame_id}_to_{map_frame}",
        arguments=[
            *("--x", x, "--y", y, "--z", z),
            *("--qx", qx, "--qy", qy, "--qz", qz, "--qw", qw),
            *("--frame-id", world_pose.frame_id, "--child-frame-id", map_frame),
        ],
        output="log",
    )


def _optical_tf_node(parent: str, optical: str) -> Node:
    """Static ``parent -> optical`` TF: REP-103 body (x fwd, z up) to optical (z fwd, y down).

    The quaternion is ``openral_hal.depth_cloud.BODY_TO_OPTICAL_QUAT_XYZW``, the sim
    bridge's ``_publish_optical_mount`` convention.
    """
    from openral_hal.depth_cloud import BODY_TO_OPTICAL_QUAT_XYZW

    qx, qy, qz, qw = (str(v) for v in BODY_TO_OPTICAL_QUAT_XYZW)
    return Node(
        package="tf2_ros",
        executable="static_transform_publisher",
        name=f"static_{parent}_to_{optical}",
        arguments=[
            *("--qx", qx, "--qy", qy, "--qz", qz, "--qw", qw),
            *("--frame-id", parent, "--child-frame-id", optical),
        ],
        output="log",
    )


def _build_estimated_depth_nodes(
    camera: str,
    *,
    manifest: str,
    rgb_camera_info_topic: str,
    rgb_image_rectified: bool,
    cloud_frame: str,
    optical_parent: str | None,
    use_sim_time: bool,
) -> list:  # type: ignore[type-arg]  # reason: launch actions, deferred import
    """The depth_estimator sidecar + depth provider that give ``camera`` a world-collision cloud.

    ``manifest`` is the ``kind: depth_estimator`` rSkill (default DA3METRIC-LARGE). The
    provider converts its output to metres through the camera's own
    ``CameraInfo`` focal (``rgb_camera_info_topic``: :func:`_live_camera_info_topic`,
    the driver's calibration on a real deploy; the frame is first rectified to a pinhole
    with that ``CameraInfo``'s lens model, or, ``rgb_image_rectified``, read through its
    ``p``) and publishes depth, that ``CameraInfo``
    and the back-projected cloud on the camera's canonical ``DEPTH_IMAGE`` /
    ``DEPTH_CAMERA_INFO`` / ``POINTS`` topics (``deploy_cloud_topic`` then maps the
    cloud), all stamped in ``cloud_frame``
    (``openral_core.depth_extrinsic.resolve_estimated_depth_camera``). A body-convention
    mount (``optical_parent``) gets ``cloud_frame`` as its REP-103 optical child on
    /tf_static, as the sim bridge does for a depth sensor's mount. The sidecar provisions
    its venv on first boot (minutes); until it answers the provider publishes nothing, so
    the kernel's world-voxel deadline stops motion rather than run on an empty map.

    The provider is a managed lifecycle node, autostarted ACTIVE (the camera is launched to
    feed octomap); the reasoner may deactivate / reactivate it
    (``_ESTIMATED_DEPTH_PROVIDER`` is one of its ``lifecycle_peer_node_ids``).
    """
    optical_tf = [] if optical_parent is None else [_optical_tf_node(optical_parent, cloud_frame)]
    return [
        *optical_tf,
        _depth_sidecar_process(manifest, _ESTIMATED_DEPTH_PORT, "estimated_depth_sidecar"),
        LifecycleNode(
            package="openral_perception_ros",
            executable="depth_provider_node.py",
            name=_ESTIMATED_DEPTH_PROVIDER,
            namespace="",
            parameters=[
                {
                    "use_sim_time": use_sim_time,
                    "image_topic": camera_topic(camera),
                    "rgb_camera_info_topic": rgb_camera_info_topic,
                    "rgb_image_rectified": rgb_image_rectified,
                    "depth_topic": camera_topic(camera, CameraTopicKind.DEPTH_IMAGE),
                    "camera_info_topic": camera_topic(camera, CameraTopicKind.DEPTH_CAMERA_INFO),
                    "points_topic": camera_topic(camera, CameraTopicKind.POINTS),
                    # The camera's placed optical frame, not its CameraInfo's frame_id
                    # (a top camera sharing a mount may stamp ``world``).
                    "depth_frame_id": cloud_frame,
                    "sidecar_port": _ESTIMATED_DEPTH_PORT,
                    "manifest_path": manifest,
                    # A large model's first frames (CUDA warm-up) can exceed 2 s.
                    "request_timeout_ms": 10000,
                }
            ],
            output="screen",
        ),
        _poll_autostart(_ESTIMATED_DEPTH_PROVIDER, 60.0),
    ]


#: Scene backends whose sim HAL exposes MuJoCo handles, so the HAL's contact tracker
#: measures every grasp (``SimAttachmentEvidenceTracker``). A deploy with no scene runs the
#: robot's MuJoCo twin.
_MUJOCO_SCENE_BACKENDS: frozenset[str | None] = frozenset({None, "", "mujoco", "mujoco_mjx"})


def _attached_collision_enabled(
    hal_mode: str,
    vision_attachment_enabled: bool,
    *,
    object_tracking: str = "off",
    scene_backend: str | None = None,
) -> bool:
    """Whether the kernel checks attached payloads: only where something measures them.

    Real: only with the vision attachment leg (``DeployRuntime.vision_attachment``), and
    then ALWAYS. The coupling rule is that the vision leg on real turns the kernel's
    attached check on with it, never the leg alone: the octomap bridge clears a published
    payload from the map and the robot self-filter removes it from the cloud regardless of
    this flag, so a leg without the kernel check would leave the payload checked by
    nothing (an invisible payload). Sim: with the vision leg, with object tracking (its
    tracker publishes the attachments; tracking requires the vision leg anyway), or on a
    MuJoCo scene, whose HAL measures grasps from contacts. An Isaac / SAPIEN / PyBullet /
    CoppeliaSim scene with neither has no grasp evidence: its HAL could only heartbeat
    "nothing carried", so the check stays off there, exactly as on real without the leg,
    rather than certify motion against a payload set nobody measured (#752). The rest of
    the kernel (self-collision, world voxels, envelope, E-stop) is unaffected.

    Example:
        >>> _attached_collision_enabled("sim", False)
        True
        >>> _attached_collision_enabled("sim", False, scene_backend="isaacsim")
        False
        >>> _attached_collision_enabled(
        ...     "sim", True, object_tracking="tracking", scene_backend="isaacsim"
        ... )
        True
        >>> _attached_collision_enabled("real", False)
        False
    """
    if vision_attachment_enabled:
        return True
    if hal_mode != "sim":
        return False
    return object_tracking != "off" or scene_backend in _MUJOCO_SCENE_BACKENDS


def _attached_collision_deadline_ms(hal_mode: str) -> float:
    """How long the kernel trusts the last attachment state.

    Sim keeps 5000 ms. Real is 1000 ms: the HAL's attachment heartbeat runs at 5 Hz, and a
    real payload must not stay trusted for seconds after its producer went silent.
    """
    return _deploy_mode(hal_mode).attached_collision_deadline_ms


def _hal_file_params(path: str, node_name: str) -> dict[str, object]:
    """The ROS params ``hal_params_file`` gives the HAL node (``/**``, then its own name).

    The launch's safety couplings judge the HAL's EFFECTIVE params, whatever wrote the file
    (``openral deploy``, a ``--hal`` override, or a hand-written file on a bare
    ``ros2 launch``). A missing or unreadable file reads as ``{}``: launch_ros refuses it
    when the HAL starts, and every check below treats an absent key as "off".
    """
    import yaml

    try:
        data = yaml.safe_load(pathlib.Path(path).read_text(encoding="utf-8"))
    except OSError:
        return {}
    params: dict[str, object] = {}
    if isinstance(data, dict):
        for key in ("/**", node_name, f"/{node_name}"):
            entry = data.get(key)
            if isinstance(entry, dict) and isinstance(entry.get("ros__parameters"), dict):
                params.update(entry["ros__parameters"])
    return params


def _autostart_lifecycle(node: LifecycleNode, node_name: str) -> list[LaunchDescriptionEntity]:
    """Event handlers that drive ``node`` UNCONFIGURED → INACTIVE → ACTIVE once.

    The activate handler is scoped to the **configure** transition
    (``start_state="configuring"``) so it fires exactly once at boot, after
    ``on_configure`` lands the node in ``inactive``. A bare ``goal_state=
    "inactive"`` matcher would also re-fire on a *runtime* deactivate
    (``active → deactivating → inactive``), which fights VRAM eviction:
    the reasoner deactivates the object detector to free its VRAM before a VLA,
    and an auto-reactivate immediately reloads the model and OOMs an 8 GB card.
    Other autostarted nodes (safety kernel, reasoner, prompt_router) are never
    runtime-deactivated, so this is behaviour-preserving for them.
    """
    matcher = _matches_node_name(node_name)
    return [
        RegisterEventHandler(
            OnProcessStart(
                target_action=node,
                on_start=[
                    EmitEvent(
                        event=ChangeState(
                            lifecycle_node_matcher=matcher,
                            transition_id=Transition.TRANSITION_CONFIGURE,
                        ),
                    ),
                ],
            ),
        ),
        RegisterEventHandler(
            OnStateTransition(
                target_lifecycle_node=node,
                start_state="configuring",
                goal_state="inactive",
                entities=[
                    EmitEvent(
                        event=ChangeState(
                            lifecycle_node_matcher=matcher,
                            transition_id=Transition.TRANSITION_ACTIVATE,
                        ),
                    ),
                ],
            ),
        ),
    ]


def _after_hal_active(
    hal_autostart: ExecuteProcess, entity: LaunchDescriptionEntity
) -> RegisterEventHandler:
    """Launch ``entity`` once the HAL's poll-based autostart exits 0 (HAL read ACTIVE).

    A process exit is a local launch event. An ``OnStateTransition`` on the HAL rides
    its ``transition_event`` topic instead, which a launch subscription that discovery
    has not matched yet misses: on 2026-11-05 a deploy left the HAL active and Nav2
    never launched. A non-zero exit (HAL never reached ACTIVE) launches nothing.
    """
    return RegisterEventHandler(
        OnProcessExit(
            target_action=hal_autostart,
            on_exit=lambda event, _ctx: [entity] if event.returncode == 0 else [],
        )
    )


class _StartGate:
    """Holds the robot's driver back until every node that must be able to stop it is ACTIVE.

    Then also until the safety kernel is not stopped (``tools/wait_for_free_kernel.py``): after a
    start that comes up stopped the driver waits for a person's reset, without a time limit.

    A node that does not get there ends the graph, with exit code 1 and one FATAL line that names
    it and repeats its own last error. So does one that dies before the driver is started. After
    that nothing here ends the graph: it could drop an arm that holds its pose.
    """

    def __init__(self, then: list[LaunchDescriptionEntity], robot_id: str) -> None:
        self._then = then  # may grow until the graph is launched
        self._waits_for: set[str] = set()
        self._is_open = False
        self._free_kernel = ExecuteProcess(
            cmd=[
                sys.executable,
                str(_REPO_ROOT / "tools" / "wait_for_free_kernel.py"),
                *(["--robot", robot_id] if robot_id else []),
            ],
            output="screen",
        )

    def opens(self) -> RegisterEventHandler:
        """Start the driver when the kernel is found free. To launch with the graph."""

        def ended(event: Any, context: LaunchContext) -> list[LaunchDescriptionEntity]:
            if context.is_shutdown:
                return []
            if event.returncode != 0:
                raise RuntimeError(
                    "FATAL: the check whether the safety kernel is stopped ended "
                    f"(exit code {event.returncode}), so the robot's driver cannot be started."
                )
            self._is_open = True
            return self._then

        return RegisterEventHandler(OnProcessExit(target_action=self._free_kernel, on_exit=ended))

    @property
    def is_open(self) -> bool:
        """The robot's driver was started."""
        return self._is_open

    def stop_source(
        self, process: LifecycleNode, name: str, deadman: LifecycleNode
    ) -> RegisterEventHandler:
        """Have ``deadman`` stop the robot when ``process``, a stop source, exits.

        A signal, because the launch cannot send a stop, and DDS shows the deadman a dead process
        only 10 to 20 s later. The deadman is ACTIVE once the gate is open, so it takes it.
        """

        def died(event: Any, context: LaunchContext) -> list[LaunchDescriptionEntity]:
            if context.is_shutdown or not self.is_open:
                return []
            return [
                LogInfo(
                    msg=f"ERROR: the stop source /{name} exited {event.returncode} while the "
                    "robot runs. The deadman watchdog stops the robot. Restart the deploy."
                ),
                EmitEvent(
                    event=SignalProcess(
                        signal_number=signal.SIGUSR1, process_matcher=matches_action(deadman)
                    )
                ),
            ]

        return RegisterEventHandler(OnProcessExit(target_action=process, on_exit=died))

    def node(
        self, process: LifecycleNode, name: str, what: str, *, transition_timeout_s: float
    ) -> list[LaunchDescriptionEntity]:
        """Bring ``process``, the node ``name``, to ACTIVE; the entities to launch for it."""
        self._waits_for.add(name)
        autostart = _poll_autostart(name, transition_timeout_s, required=True)
        errors: dict[object, str] = {}

        def note(event: Any) -> None:
            for line in event.text.decode(errors="replace").splitlines():
                if re.search(r"error|fatal|lifecycle-autostart", line, re.IGNORECASE):
                    errors[event.action] = line.strip()

        def ended(event: Any, context: LaunchContext) -> list[LaunchDescriptionEntity]:
            if context.is_shutdown or self.is_open:
                return []
            if event.action is autostart and event.returncode == 0:
                self._waits_for.discard(name)
                return [] if self._waits_for else [self._free_kernel]
            said = errors.get(process) or errors.get(autostart) or "it said nothing"
            raise RuntimeError(
                f"FATAL: {what} (/{name}) did not start or stay up "
                f"(exit code {event.returncode}): {said} "
                "-- without it the robot could not be stopped safely, so this deploy ends before "
                "the robot's driver is started."
            )

        watched = (process, autostart)
        return [
            autostart,
            *(
                RegisterEventHandler(OnProcessIO(target_action=p, on_stdout=note, on_stderr=note))
                for p in watched
            ),
            *(RegisterEventHandler(OnProcessExit(target_action=p, on_exit=ended)) for p in watched),
        ]


class _EndRecord:
    """Remembers a real deploy that did not end as a person asked, for the next safety kernel.

    Only the first word counts: Ctrl+C on the launch is a planned end, whatever a node does while
    it shuts down (``openral deploy run`` sends the same for SIGTERM and a closed terminal, and
    puts the note out of reach before: ``end_unplanned``). Every other end is not: a gate of this
    file, an error of the launch, SIGTERM or ``kill -9`` on ``ros2 launch`` itself.
    """

    def __init__(self, record: UnplannedEndRecord) -> None:
        self._record = record

    def entities(self, needed: Mapping[Any, str]) -> list[LaunchDescriptionEntity]:
        """To launch before everything else. ``needed``: processes whose exit alone counts too."""

        def died(event: Any, context: LaunchContext) -> None:
            if not context.is_shutdown:
                self._keep(f"{needed[event.action]} exited {event.returncode}")

        def vendor_died(event: Any, context: LaunchContext) -> None:
            # Of a vendor bringup, whose processes this file does not know before they run.
            # Some vendors ship one of their own (ur_ros2_control_node), or run it by a prefix.
            driver = any(pathlib.Path(arg).name.endswith("ros2_control_node") for arg in event.cmd)
            if driver and not context.is_shutdown:
                self._keep(f"the robot's driver (ros2_control_node) exited {event.returncode}")

        return [
            OpaqueFunction(function=self._begin),
            RegisterEventHandler(OnShutdown(on_shutdown=self._shutdown)),
            *(RegisterEventHandler(OnProcessExit(target_action=p, on_exit=died)) for p in needed),
            RegisterEventHandler(OnProcessExit(on_exit=vendor_died)),
        ]

    def _begin(self, _context: LaunchContext) -> None:
        from openral_core.exceptions import ROSConfigError

        try:
            self._record.begin()
        except OSError as exc:
            msg = (
                f"FATAL: {self._record.path} cannot be written ({exc}). The next start would not "
                "know whether this one crashed, so nothing is started. Repair the disk."
            )
            raise ROSConfigError(msg) from exc

    def _shutdown(self, event: Any, _context: LaunchContext) -> None:
        if not event.due_to_sigint:
            self._keep(event.reason.rpartition("(see debug for traceback): ")[2])
            return
        try:
            self._record.ended_as_asked()
        except OSError as exc:
            structlog.get_logger("deploy_e2e").error(
                "deploy.end_record_not_deleted",
                error=str(exc),
                effect="the next start is stopped although this one ended as asked",
            )

    def _keep(self, reason: str) -> None:
        try:
            self._record.note(reason)
        except OSError as exc:  # the record is there already, it only does not say why
            structlog.get_logger("deploy_e2e").error(
                "deploy.end_reason_not_written", error=str(exc)
            )


def _poll_autostart(
    node_name: str, transition_timeout_s: float, *, target: str = "active", required: bool = False
) -> ExecuteProcess:
    """Drive ``/<node_name>`` to ``target`` (ACTIVE, or INACTIVE = configured only) by polling.

    Uses the poll-based ``tools/lifecycle_autostart.py``.

    For nodes whose silent INACTIVE breaks a feature; exits after initial ACTIVE
    so later runtime deactivation remains possible. The event-driven
    ``_autostart_lifecycle`` loses the whole chain when the
    node's ``change_state`` reply is dropped (Jazzy ``failed to send response
    (timeout)``: the launch waits forever for the CONFIGURE reply and never sends
    ACTIVATE). Seen on Spark as a segmenter and an object tracker left INACTIVE for a
    whole #418 trial. The poll tool reads ``get_state`` instead of trusting the reply.
    ``output="screen"`` puts a failure in the deploy log rather than a hidden file.
    ``required``: a node that is not there at all is a failure too.
    """
    return ExecuteProcess(
        cmd=[
            sys.executable,
            str(_REPO_ROOT / "tools" / "lifecycle_autostart.py"),
            "--node",
            f"/{node_name}",
            "--target",
            target,
            *(["--required"] if required else []),
            "--service-timeout-s",
            "60.0",
            "--transition-timeout-s",
            str(transition_timeout_s),
        ],
        output="screen",
    )


def _resolve_clock_origin(value: str) -> str:
    """Resolve the OpenRAL clock authority origin forwarded by the CLI.

    ``simulation`` means the HAL publishes simulator elapsed time on ROS
    ``/clock`` and the whole graph runs with ``use_sim_time=true``. ``host_wall``
    means no OpenRAL ``/clock`` publisher and every node stays on ROS system
    time. Operators should not toggle ROS ``use_sim_time`` directly.
    """
    origin = value.strip().lower().replace("-", "_")
    if origin not in ("host_wall", "simulation"):
        raise ValueError(
            f"clock_origin must be 'host_wall' or 'simulation', got {value!r}. "
            "It is resolved by `openral deploy`, not a ROS use_sim_time toggle."
        )
    return origin


def _stereo_camera_topics(names_csv: str) -> tuple[str, str, str, str] | None:
    """Map a ``"<left>,<right>"`` camera-name CSV to the four stereo topics.

    Returns ``(left_image, left_camera_info, right_image, right_camera_info)`` built by
    ``openral_core.camera_topic``, or ``None`` when unset or not exactly two names — in
    which case the stereo visual SLAM impl gets no camera topics and refuses to start
    (its launch arguments carry no default, ADR-0108).

    Example:
        >>> t = _stereo_camera_topics("l, r")
        >>> t[0], t[2]
        ('/openral/cameras/l/image', '/openral/cameras/r/image')
        >>> _stereo_camera_topics("") is None
        True
    """
    parts = [p.strip() for p in names_csv.split(",") if p.strip()]
    if len(parts) != 2:
        return None
    left, right = parts
    return (
        camera_topic(left),
        camera_topic(left, CameraTopicKind.CAMERA_INFO),
        camera_topic(right),
        camera_topic(right, CameraTopicKind.CAMERA_INFO),
    )


def _primary_rgb_camera(sensors: list[SensorSpec]) -> str:
    """The RGB sensor the perception legs default to, or ``""`` when there is none.

    In order: the colour stream of the robot's depth camera — an RGB camera that
    ``shares_mount_with`` a depth camera (``modality: depth``; never a lidar, which also
    feeds the cloud but has no colour stream): it sees what the
    world map's depth sees, from that declared mount (the OpenAMRobot's
    and OpenArm's ``top`` on ``head_zed``; its ``frame_id: world`` is a sim stand-in, so
    the optical-frame rule alone fell through to a wrist camera); else an optical-framed
    RGB camera (its intrinsics/extrinsics resolve directly); else the first RGB sensor.
    Shared by the object detector's ``locate_in_view`` camera and the reasoner's
    completion camera so both watch the same view — a hard-coded name is a dead topic on
    every robot that spells its cameras differently. Pass ``publishing_sensors``, not the
    raw manifest: on a real deploy only bound cameras have a topic.

    Example:
        >>> from openral_core import RobotDescription
        >>> mobile = RobotDescription.from_yaml("robots/panda_mobile/robot.yaml")
        >>> _primary_rgb_camera(mobile.sensors)
        'shoulder_left'
        >>> so101 = RobotDescription.from_yaml("robots/so101_follower/robot.yaml")
        >>> _primary_rgb_camera(so101.sensors)
        'top'
        >>> amr = RobotDescription.from_yaml("robots/openamrobot_v2/robot.yaml")
        >>> _primary_rgb_camera(amr.sensors)
        'top'
    """
    rgb = [s for s in sensors if s.modality == "rgb"]
    depth = {s.name for s in sensors if s.modality == "depth"}
    return next(
        (s.name for s in rgb if s.shares_mount_with in depth),
        next(
            (s.name for s in rgb if s.frame_id.endswith("_optical_frame")),
            rgb[0].name if rgb else "",
        ),
    )


def _live_camera_info_topic(spec: SensorSpec, hal_mode: str) -> str:
    """The ``CameraInfo`` topic carrying ``spec``'s live calibration, or ``""`` when none does.

    Sim: the bridge's ``camera_topic(name, CAMERA_INFO)`` (K from the rendered camera). Real:
    the driver's own ``CameraInfo`` beside a ``ros2_image`` binding's topic — never
    ``/openral/cameras/<name>/camera_info``, which the sensor leg rebuilds from the manifest's
    (possibly sim stand-in) intrinsics and frame. Any other real backend has no driver
    calibration, so ``""``: consumers then fall back to the manifest, and log that they did.

    Example:
        >>> from openral_core import RobotDescription
        >>> arm = RobotDescription.from_yaml("robots/openarm/robot.yaml")
        >>> top = next(s for s in arm.sensors if s.name == "top")
        >>> _live_camera_info_topic(top, "real")
        '/zed/zed_node/rgb/color/rect/camera_info'
        >>> _live_camera_info_topic(top, "sim")
        '/openral/cameras/top/camera_info'
    """
    from openral_core import SensorReaderBackend
    from openral_sensors.ros_publisher import camera_info_topic_for

    if hal_mode != "real":
        return camera_topic(spec.name, CameraTopicKind.CAMERA_INFO)
    binding = spec.deploy_binding
    if binding is None or binding.backend != SensorReaderBackend.ROS2_IMAGE:
        return ""
    topic = binding.backend_params.get("topic")
    return camera_info_topic_for(topic) if isinstance(topic, str) and topic else ""


# Sim runner joint-state window: the former node default. A sim bridge's
# /joint_states is not the rig the manifest's window was measured on, so sim
# keeps it rather than the (possibly much tighter) real value. It is also the
# ceiling of a real runner window: the value every real deploy shipped with.
_SIM_JOINT_STATE_STALENESS_S = 0.5


def _runner_joint_state_staleness_s(
    description: RobotDescription, hal_mode: str, *, republished: bool
) -> float:
    """The runner's joint-state freshness window for this deploy.

    Real, raw ``/joint_states``: the manifest's
    ``safety.joint_state_staleness_limit_s`` — the same number ``build_hal``
    hands the real HAL, so the two cannot disagree.

    Real, HAL republish (``republished``: the runner reads the HAL node's
    rate-limited ``~/joint_states``, see ``hal_joint_states_topic``): source
    staleness plus two republish periods, ``limit + 2 / control_freq_hz``. The
    manifest window was measured on the raw stream; the republish timer adds up
    to one period of age per sample, and a window of ~3 periods (OpenArm: 0.1 s
    at 30 Hz) trips on two late timer ticks under GIL load. The HAL itself still
    checks its source at the manifest value. Capped at
    ``_SIM_JOINT_STATE_STALENESS_S`` so no real runner is looser than it shipped.

    Sim: ``_SIM_JOINT_STATE_STALENESS_S``.

    Raises:
        ROSConfigError: ``hal_mode == "real"`` and the manifest declares no
            window, or ``republished`` and it declares no
            ``action_spec.control_freq_hz`` (the republish rate).
    """
    if hal_mode != "real":
        return _SIM_JOINT_STATE_STALENESS_S
    from openral_core.exceptions import ROSConfigError

    declared = description.safety.joint_state_staleness_limit_s
    if declared is None:
        raise ROSConfigError(
            f"robot {description.name!r} declares no safety.joint_state_staleness_limit_s; "
            "a real deploy needs the measured window (tools/joint_state_staleness_probe.py)."
        )
    if not republished:
        return float(declared)
    rate_hz = description.control_rate_hz
    if rate_hz is None:
        raise ROSConfigError(
            f"robot {description.name!r} declares no action_spec.control_freq_hz; the "
            "runner reads the HAL's ~/joint_states republish at that rate and needs it "
            "to size its staleness window."
        )
    return min(float(declared) + 2.0 / rate_hz, _SIM_JOINT_STATE_STALENESS_S)


_TRACKING_MODES = ("off", "tracking", "on")


def _object_tracking(
    mode: str,
    *,
    hal_mode: str,
    vision_attachment_enabled: bool,
    enable_octomap: bool,
    self_filter_runs: bool,
    grounding_wait_s: str,
    cameras: str,
    depth_cameras: list[str],
    exemption_provider: str = "",
) -> tuple[str, tuple[str, ...]]:
    """``DeployRuntime.object_tracking`` (issue #418) checked, with the cameras it tracks.

    ``off`` composes nothing. Otherwise the tracker needs the octomap leg (its map
    confirmation), the robot self-filter (``self_filter_runs``: its robot masks; without
    one every depth frame is fed for ageing only and nothing is ever fitted), the vision
    attachment leg (its trigger publishes ``/openral/grasp_events``; it brings up the
    segmenter) and an explicit ``grounding_wait_s``; ``tracking`` / ``on`` are sim-only until
    Safety-WG review. ``on`` also needs an ``exemption_provider`` (ADR-0121 step 3): it keys
    the grasp exemption on tracked ids, a rule only the provider (OpenRAL Pro) supplies, and
    the tracker publishes no grasp region under it, so without one no grasp exemption is left.
    The removed ``shadow`` / ``bind`` are refused here (``DeployRuntime`` maps them to
    ``tracking`` before a scene reaches the launch). ``cameras`` (comma-separated) empty =
    every publishing depth camera.

    Example:
        >>> _object_tracking(
        ...     "tracking",
        ...     hal_mode="sim",
        ...     vision_attachment_enabled=True,
        ...     enable_octomap=True,
        ...     self_filter_runs=True,
        ...     grounding_wait_s="8",
        ...     cameras="",
        ...     depth_cameras=["top_depth"],
        ... )
        ('tracking', ('top_depth',))
    """
    from openral_core.exceptions import ROSConfigError

    if mode not in _TRACKING_MODES:
        raise ROSConfigError(f"object_tracking={mode!r}; expected one of {_TRACKING_MODES}.")
    if mode == "off":
        return mode, ()
    if hal_mode != "sim":
        raise ROSConfigError(
            f"object_tracking={mode!r} is sim-only until Safety-WG review (issue #418); "
            f"refused on hal_mode={hal_mode!r}. A real deploy runs object_tracking=off."
        )
    if mode == "on" and not exemption_provider:
        raise ROSConfigError(
            "object_tracking='on' needs an exemption_provider (ADR-0121): the tracked-object "
            "grasp exemption is a provider rule, and 'on' stands the HAL's grasp-region "
            "producer down, so the open kernel would have no grasp exemption at all. Use "
            "'tracking', or set exemption_provider."
        )
    if not grounding_wait_s:
        raise ROSConfigError(f"object_tracking={mode!r} needs an explicit grounding_wait_s.")
    if not (vision_attachment_enabled and enable_octomap):
        raise ROSConfigError(
            f"object_tracking={mode!r} needs the octomap leg (map confirmation) and the "
            "vision attachment leg (/openral/grasp_events and the segmenter)."
        )
    if not self_filter_runs:
        raise ROSConfigError(
            f"object_tracking={mode!r} needs the robot self-filter's robot masks, and this "
            "deploy's cloud does not show the robot, so no self-filter runs (a MuJoCo "
            "ray-cast; _cloud_shows_the_robot). Use an Isaac scene, a real camera or "
            "estimated_depth_camera, or object_tracking=off."
        )
    tracked = tuple(c.strip() for c in cameras.split(",") if c.strip()) or tuple(depth_cameras)
    if not tracked:
        raise ROSConfigError(f"object_tracking={mode!r}: no depth camera to track with.")
    return mode, tracked


def _tracked_camera_infos(
    tracked_cameras: tuple[str, ...], publishing: list[SensorSpec], hal_mode: str
) -> dict[str, str]:
    """Each tracked camera's ``CameraInfo`` topic: its live calibration where one exists.

    ``_live_camera_info_topic`` of the camera's publishing spec (on real, the driver's own
    ``CameraInfo``, never the one rebuilt from the manifest's possibly nominal intrinsics),
    else the bridge's ``camera_topic(name, CAMERA_INFO)``.

    Example:
        >>> _tracked_camera_infos(("top_depth",), [], "sim")
        {'top_depth': '/openral/cameras/top_depth/camera_info'}
    """
    specs = {s.name: s for s in publishing}
    return {
        c: (_live_camera_info_topic(specs[c], hal_mode) if c in specs else "")
        or camera_topic(c, CameraTopicKind.CAMERA_INFO)
        for c in tracked_cameras
    }


def _locator_cameras(
    det_camera: str,
    det_image_topic: str,
    det_camera_infos: list[str],
    tracked_infos: dict[str, str],
) -> tuple[list[str], list[str]]:
    """An on-demand locator's ``cameras`` / ``camera_infos`` (``id=topic`` entries).

    The detector camera first (the primary a request with no ``camera`` gets), then
    every object-tracker camera (issue #418; ``tracked_infos``: camera -> its
    ``_tracked_camera_infos`` topic) under its own name with its registered RGB stream:
    the tracker asks ``locate_in_view`` on the depth camera it fits with, and a locator
    that cached only the detector camera answers "no frame for camera".

    Example:
        >>> infos = {"top_depth": "/openral/cameras/top_depth/camera_info"}
        >>> cams, infos = _locator_cameras("top", "/cam/top", [""], infos)
        >>> cams
        ['top=/cam/top', 'top_depth=/openral/cameras/top_depth/image']
        >>> infos
        ['top_depth=/openral/cameras/top_depth/camera_info']
    """
    extra = [c for c in tracked_infos if c != det_camera]
    cameras = [f"{det_camera}={det_image_topic}"]
    cameras += [f"{c}={camera_topic(c, CameraTopicKind.IMAGE)}" for c in extra]
    infos = [i for i in det_camera_infos if i]
    infos += [f"{c}={tracked_infos[c]}" for c in extra]
    return cameras, infos or [""]


def _tracked_grasp_exemption(object_tracking: str, *, grasp_allowance_enabled: bool) -> bool:
    """Whether the exemption provider holds the grasp exemption (issue #418 K2): true iff ``on``.

    Computed here, never a kernel parameter (``on`` without a provider is refused by
    ``_object_tracking``). It selects the SOURCE of the grasp-target exemption, never disables a
    check:
    ``off`` keeps the HAL-measured region and ``tracking`` the tracker-measured one
    (``TrackerSession.grasp_region``); ``on`` replaces it with the provider's per-hand
    nearest eligible tracked object (the HAL's grasp target leg stands down in
    ``tracking`` / ``on``). ``on`` without the grasp exemption
    itself is refused here, as the kernel would refuse it at configure. ``on`` is
    already sim-only (``_object_tracking``).

    Example:
        >>> _tracked_grasp_exemption("on", grasp_allowance_enabled=True)
        True
        >>> _tracked_grasp_exemption("tracking", grasp_allowance_enabled=False)
        False

    Raises:
        ROSConfigError: ``on`` without ``grasp_allowance_enabled``.
    """
    if object_tracking != "on":
        return False
    if not grasp_allowance_enabled:
        from openral_core.exceptions import ROSConfigError

        raise ROSConfigError(
            "object_tracking='on' replaces the grasp-target exemption's source with the "
            "tracked objects (issue #418 K2) and needs grasp_allowance_enabled:=true."
        )
    return True


#: The deadman's goal-accepted -> first-chunk deadline (wall s), covering a cold policy load.
_FIRST_CHUNK_DEADLINE_S = 120.0
#: Wall seconds the runner's grounding wait leaves the policy for its first chunk.
#: *Calibration point.*
_FIRST_CHUNK_MARGIN_S = 30.0


#: The skill runner's ``ExecuteRskill`` action (``/openral/execute_rskill``, fixed for every
#: robot) status topic: live goals mean a skill is running.
_EXECUTE_RSKILL_STATUS_TOPIC = "/openral/execute_rskill/_action/status"

# Detector callback rate cap by ``DetectorEngine`` (unlisted engines, e.g. RT-DETR ONNX: 5 Hz).
_DETECTOR_MAX_RATE_HZ = {"vlm_sidecar": 0.5, "zeroshot_hf": 2.0, "sam3_hf": 2.0, "ovb_sidecar": 0.3}


class _Sam3Sharing(NamedTuple):
    """How the SAM 3 perception jobs share one model (``_sam3_sharing``)."""

    #: The object tracker's locator also runs the continuous leg; no separate
    #: ``openral_ros_image_detector`` node, and no VRAM peer the reasoner evicts.
    merge_detector: bool
    #: The vision-attachment segmenter runs in the locator's process
    #: (``sam3_perception_node.py``) on the same SAM 3 backbone.
    host_segmenter: bool


def _sam3_sharing(
    detector: Mapping[str, Any] | None,
    locator: Mapping[str, Any] | None,
    segmenter: Mapping[str, Any] | None,
    object_tracking: str,
) -> _Sam3Sharing:
    """Whether the SAM 3 jobs of one robot fold into the tracker's locator process.

    The arguments are the parsed manifests (``None`` = that leg is off): the continuous
    detector, the object tracker's locator (``locator_specs[0]``) and the vision-attachment
    segmenter. The locator stays resident during goals only with tracking on
    (``_vram_locator_peers``), so nothing folds into it otherwise. Folding needs the same
    pinned weights (the continuous leg also the same ``score_threshold``): one ``Sam3Model``
    is then shared by the locator, the continuous leg and (through ``Sam3TrackerModel``'s
    backbone) the segmenter, where separate processes held three CUDA contexts and OOMed two
    robots on one 32 GB GPU.

    Example:
        >>> w = "hf://facebook/sam3@3c879f3"
        >>> det = {"weights_uri": w, "detector": {"engine": "sam3_hf"}}
        >>> loc = {"weights_uri": w, "detector": {"engine": "sam3_hf"}}
        >>> seg = {"weights_uri": w, "segmenter": {"engine": "sam3_hf"}}
        >>> _sam3_sharing(det, loc, seg, "tracking")
        _Sam3Sharing(merge_detector=True, host_segmenter=True)
        >>> _sam3_sharing(det, loc, {"segmenter": {"engine": "sam2_hf"}}, "tracking")
        _Sam3Sharing(merge_detector=True, host_segmenter=False)
        >>> _sam3_sharing(det, loc, seg, "off")
        _Sam3Sharing(merge_detector=False, host_segmenter=False)
        >>> _sam3_sharing(
        ...     {"weights_uri": "hf://other", "detector": {"engine": "sam3_hf"}},
        ...     loc,
        ...     None,
        ...     "tracking",
        ... )
        _Sam3Sharing(merge_detector=False, host_segmenter=False)
        >>> strict = {"weights_uri": w, "detector": {"engine": "sam3_hf", "score_threshold": 0.9}}
        >>> _sam3_sharing(strict, loc, seg, "tracking")
        _Sam3Sharing(merge_detector=False, host_segmenter=True)
    """
    if object_tracking == "off" or locator is None:
        return _Sam3Sharing(merge_detector=False, host_segmenter=False)
    weights = locator.get("weights_uri")
    if (locator.get("detector") or {}).get("engine") != "sam3_hf" or not weights:
        return _Sam3Sharing(merge_detector=False, host_segmenter=False)

    def same(manifest: Mapping[str, Any] | None, block: str) -> bool:
        return (
            manifest is not None
            and (manifest.get(block) or {}).get("engine") == "sam3_hf"
            and manifest.get("weights_uri") == weights
        )

    def threshold(manifest: Mapping[str, Any] | None) -> Any:
        return ((manifest or {}).get("detector") or {}).get("score_threshold")

    return _Sam3Sharing(
        # The merged leg detects with the locator's floor, so it must be the continuous one's.
        merge_detector=same(detector, "detector") and threshold(detector) == threshold(locator),
        host_segmenter=same(segmenter, "segmenter"),
    )


def _write_node_params_file(params_by_node: Mapping[str, Mapping[str, Any]]) -> str:
    """A ROS params file with one section per node name (``/**/<name>``).

    For a process that hosts several nodes: ``Node(parameters=[{...}])`` would hand every
    one of them all of the parameters.
    """
    import yaml

    fd, path = tempfile.mkstemp(prefix="openral_node_params_", suffix=".yaml")
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        yaml.safe_dump(
            {f"/**/{name}": {"ros__parameters": dict(p)} for name, p in params_by_node.items()},
            fh,
        )
    return path


def _locate_contrast_labels(locator_specs: list[dict[str, str]]) -> bool:
    """Whether the tracker asks its locator for contrast labels beside the query.

    Only a ``zeroshot_hf`` (OmDet) locator names each box with one class of the prompt.
    LocateAnything names an unlabelled box with the whole query, which the tracker's label
    filter then drops. A ``sam3_hf`` locator names boxes per class too but scores each class
    alone, so contrast labels would only add a forward pass each. The tracker uses the first
    locator (its ``locate_service``).
    """
    return bool(locator_specs) and locator_specs[0].get("engine") == "zeroshot_hf"


def _tracked_clear_enabled(object_tracking: str) -> bool:
    """Whether a track may drive a map clear (bridge and self-filter ``tracked_clear_enabled``).

    The clears are the identity clear, the released-box window, the carry sweep / vacated
    box, and the self-filter's payload point drop.

    Every mode with the object tracker (``tracking`` and ``on``). The clears follow one
    unique ``tracked_object`` binding (an identity, not a geometry), and the tracker freezes
    a released payload where it was let go, so the released-box window clears what the
    kernel still checks. Without them the carried object's own re-observed cells stop the
    arm on itself (2026-11-02 audit). ``off`` has no tracker identity, so its HAL payload
    stays a mapped obstacle. Safety-WG review owed.

    Example:
        >>> [_tracked_clear_enabled(m) for m in ("off", "tracking", "on")]
        [False, True, True]
    """
    return object_tracking in ("tracking", "on")


def _tracker_carrier_support(backend_options: Mapping[str, object] | None) -> dict[str, object]:
    """The object tracker's ``carrier_support_*`` params: a carrier's boxes, by carrying link.

    A scene carrier that holds contents (``contents_above_m``, #773) is never mapped (issue
    #844), so the tracker marks its boxes back into its own copy of the grid
    (``with_carrier_boxes``): the cartons stand on the tote's floor. The carrier link rides
    its carrying ``link`` at identity (``sim_scene_description``), so the boxes are posed by
    that link's TF. ``{}`` with no such carrier.

    Example:
        >>> wall = {
        ...     "shape": {"shape": "box", "half_extents_m": [0.1, 0.2, 0.05]},
        ...     "origin_xyz_rpy": [0.3, 0.0, -0.4, 0.0, 0.0, 0.0],
        ... }
        >>> p = _tracker_carrier_support(
        ...     {
        ...         "link_attachments": [
        ...             {"prim": "T", "link": "lift", "collision": [wall], "contents_above_m": 0.05}
        ...         ]
        ...     }
        ... )
        >>> p["carrier_support_frames"], p["carrier_support_boxes"][:3]
        (['lift'], [0.3, 0.0, -0.4])
    """
    from openral_core import link_attachment_contents
    from openral_core.scene_paths import SCENE_ROBOT_ENV

    if not link_attachment_contents(backend_options):  # validates every carrying entry
        return {}
    me = os.environ.get(SCENE_ROBOT_ENV)
    frames: list[str] = []
    boxes: list[float] = []
    raw = (backend_options or {}).get("link_attachments")
    for entry in raw if isinstance(raw, list) else []:
        if (
            not isinstance(entry, Mapping)
            or entry.get("contents_above_m") is None
            or not entry.get("collision")
            # This robot's entries only, as `link_attachment_contents` reads them.
            or (entry.get("robot") is not None and me is not None and entry.get("robot") != me)
        ):
            continue
        for c in entry["collision"]:
            frames.append(str(entry["link"]))
            boxes.extend(float(v) for v in c.get("origin_xyz_rpy", [0.0] * 6))
            boxes.extend(float(v) for v in c["shape"]["half_extents_m"])
    return {"carrier_support_frames": frames, "carrier_support_boxes": boxes} if frames else {}


def _payload_sweep_clear_params(*, enabled: bool, hal_mode: str) -> dict[str, str]:
    """The octomap bridge's payload octree-clearing params (``payload_sweep_clear_enabled``).

    Off: ``{}`` — the bridge's own default (no service), so it never clears the octree.
    On: ``payload_sweep_clear_service`` = octomap_server's ``~/clear_bbox``, and the
    bridge clears only uniquely bound, valid tracked payloads with support, neighbor
    and static keep-outs. Per-cell ownership remains incomplete; this removes world
    occupancy and stays sim-only until Safety-WG review.

    Raises:
        ROSConfigError: Enabled on a non-sim HAL.

    Example:
        >>> _payload_sweep_clear_params(enabled=False, hal_mode="real")
        {}
        >>> _payload_sweep_clear_params(enabled=True, hal_mode="sim")
        {'payload_sweep_clear_service': '/openral_octomap_server/clear_bbox'}
    """
    if not enabled:
        return {}
    if hal_mode != "sim":
        from openral_core.exceptions import ROSConfigError

        raise ROSConfigError(
            "payload_sweep_clear_enabled is sim-only until Safety-WG review "
            "(packages/openral_octomap_bridge/README.md): it removes world occupancy from "
            f"the octree; refused on hal_mode={hal_mode!r}."
        )
    return {"payload_sweep_clear_service": "/openral_octomap_server/clear_bbox"}


def _exemption_provider_kernel_params(
    description: RobotDescription,
    *,
    provider: str,
    hal_mode: str,
    wrist_links: int = 1,
    operator_jog: bool = False,
) -> dict[str, object]:
    """The safety kernel's exemption-provider params (ADR-0121).

    Empty ``provider``: ``{}``, so the kernel runs exactly as with no provider. Otherwise the
    pluginlib class name, plus the kernel's own relaxable-link mask: the manifest's hand
    links (``RobotDescription.hand_links()``), never configured by name. The kernel refuses
    a provider off sim and any link it does not know; this refuses earlier, at launch.

    A robot with no hand links (no ``role: gripper`` joint: Galaxea A1, UR5e) has no hand
    to relax: with ``operator_jog`` on it gets the provider with no mask, so the provider is
    asked only about an operator jog's self and peer pairs (API v7), never a voxel cell;
    off, it is refused.

    Raises:
        ROSConfigError: A provider on a non-sim HAL, or for a robot with no hand links and
            no operator jog.
    """
    if not provider:
        return {}
    from openral_core.exceptions import ROSConfigError

    if hal_mode != "sim":
        raise ROSConfigError(
            f"exemption_provider {provider!r} is sim-only (ADR-0121); refused on hal_mode="
            f"{hal_mode!r}."
        )
    links = list(description.hand_links(wrist_links=wrist_links))
    if not links and operator_jog:
        return {"exemption_provider": provider}
    if not links:
        raise ROSConfigError(
            f"exemption_provider {provider!r} but robot {description.name!r} declares no "
            "role: gripper joint, so it has no hand links to relax."
        )
    return {"exemption_provider": provider, "exemption_provider_links": links}


#: Open-kernel rule switches a provider takes over (the #349 workspace contact rule and its
#: brake), and their "off" value (pinned by ``tests/unit/test_exemption_provider_launch.py``).
_PROVIDER_MOVED_RULES_OFF: dict[str, object] = {
    "workspace_contact_enabled": False,
    "workspace_contact_brake_enabled": False,
    "workspace_contact_hold_max_consecutive": 0,
}
#: Open-kernel inputs that only feed a provider: the kernel refuses
#: ``tracked_grasp_extra_contact_links`` without one and reads ``static_points_file`` only for
#: the provider's view. Emitted only with a provider.
_PROVIDER_INPUTS: tuple[str, ...] = ("tracked_grasp_extra_contact_links", "static_points_file")
#: Kernel parameter prefix the provider reads under ``contact_exemptions.`` (its #349 bounds and
#: brake).
_PROVIDER_MIRRORED_PREFIX = "workspace_contact_"


def _hand_rules_to_provider(kernel_params: dict[str, object]) -> dict[str, object]:
    """The #349 workspace rule goes to the exemption provider, or stays in the kernel (ADR-0121).

    Without a provider the inputs only a provider reads (``_PROVIDER_INPUTS``) are dropped and
    the box-based rules (ADR-0115 grasp allowance, #349 workspace contact) stay as they are.
    With one, the #349 parameters are mirrored under ``contact_exemptions.`` for the provider and
    the in-tree switches are turned off, so the provider decides, never both at once. The open
    kernel keeps measuring the hand (``workspace_contact_control_period_s``, ``..._jaw_joints``)
    and keeps its own release window.

    Example:
        >>> out = _hand_rules_to_provider(
        ...     {"exemption_provider": "p/P", "workspace_contact_enabled": True}
        ... )
        >>> out["workspace_contact_enabled"], out["contact_exemptions.workspace_contact_enabled"]
        (False, True)
        >>> _hand_rules_to_provider(
        ...     {"workspace_contact_enabled": True, "static_points_file": "/tmp/s.txt"}
        ... )
        {'workspace_contact_enabled': True}
    """
    if not kernel_params.get("exemption_provider"):
        return {k: v for k, v in kernel_params.items() if k not in _PROVIDER_INPUTS}
    out = dict(kernel_params)
    for key, value in kernel_params.items():
        if key.startswith(_PROVIDER_MIRRORED_PREFIX):
            out[f"contact_exemptions.{key}"] = value
    out.update(_PROVIDER_MOVED_RULES_OFF)
    # An empty list has no ROS parameter type (launch_ros refuses it); the kernel's default for
    # every list parameter here is empty, so leaving one out is its "off".
    return {k: v for k, v in out.items() if not (isinstance(v, list | tuple) and not v)}


def _workspace_contact_kernel_params(
    description: RobotDescription,
    *,
    enabled: bool,
    max_speed_mps: float | None,
    max_lead_m: float | None,
    grasp_allowance_enabled: bool,
    hal_mode: str,
    wrist_links: int = 1,
) -> dict[str, object]:
    """The safety kernel's manipulation-workspace contact params (issue #349).

    Off: ``{"workspace_contact_enabled": False}`` — the kernel exactly as without the
    rule. On: the hand links come from the manifest (``RobotDescription.hand_links()``,
    never configured by name) and the control period from its
    ``action_spec.control_freq_hz`` (the chunk row spacing the kernel measures the hand
    speed over); the speed and lead (push) bounds are the scene's calibration points.
    ``wrist_links`` is ``DeployRuntime.workspace_contact_wrist_links``.

    Raises:
        ROSConfigError: Enabled on a non-sim HAL (sim-only until Safety-WG review),
            without ``grasp_allowance_enabled``, without a positive speed bound, without a
            lead bound in (0, 0.10] m, or for a robot with no gripper or no
            ``action_spec.control_freq_hz``.
    """
    if not enabled:
        return {"workspace_contact_enabled": False}
    from openral_core.exceptions import ROSConfigError

    if hal_mode != "sim":
        raise ROSConfigError(
            "workspace_contact_enabled is sim-only until Safety-WG review "
            "(docs/reference/manipulation-workspace-contact.md); refused on hal_mode="
            f"{hal_mode!r}."
        )
    if not grasp_allowance_enabled:
        raise ROSConfigError(
            "workspace_contact_enabled requires grasp_allowance_enabled: the workspace "
            "rides the grasp declaration."
        )
    if max_speed_mps is None or not max_speed_mps > 0.0:
        raise ROSConfigError(
            f"workspace_contact_enabled needs workspace_contact_max_speed_mps > 0, got "
            f"{max_speed_mps!r}: the hand speed bound is a calibration point, never a default."
        )
    if max_lead_m is None or not 0.0 < max_lead_m <= 0.10:
        raise ROSConfigError(
            f"workspace_contact_enabled needs 0 < workspace_contact_max_lead_m <= 0.10, got "
            f"{max_lead_m!r}: the hand lead (push) bound is a calibration point, never a "
            "default."
        )
    links = list(description.hand_links(wrist_links=wrist_links))
    if not links:
        raise ROSConfigError(
            f"workspace_contact_enabled but robot {description.name!r} declares no "
            "role: gripper joint, so it has no hand links."
        )
    rate_hz = description.control_rate_hz
    if rate_hz is None or not rate_hz > 0.0:
        raise ROSConfigError(
            f"workspace_contact_enabled but robot {description.name!r} declares no "
            "action_spec.control_freq_hz: the kernel measures the hand speed over one "
            "control period."
        )
    return {
        "workspace_contact_enabled": True,
        "workspace_contact_links": links,
        "workspace_contact_max_speed_mps": float(max_speed_mps),
        "workspace_contact_max_lead_m": float(max_lead_m),
        # The lead is the arm's push: taken with the jaws at their measured value.
        "workspace_contact_jaw_joints": [j.name for j in description.joints if j.role == "gripper"],
        # A position chunk whose only reason to stop is the hand speed holds the measured pose.
        "workspace_contact_brake_enabled": True,
        # A refused command with a clear measured pose is held (never executed) for up
        # to 2 s of chunks in a row before the latched stop (MoveIt Servo's halt).
        "workspace_contact_hold_max_consecutive": round(2.0 * float(rate_hz)),
        "workspace_contact_control_period_s": 1.0 / float(rate_hz),
        # A measured joint velocity is corroborated over 0.1 s of its positions, not one
        # message: a twin slower than real time sends a stale position, then the whole step at
        # once (aisle m47-m49: a still wrist read 2-4 m/s at the hand). With the sim-only rule
        # only: off (0) the kernel keeps the stricter one-message check.
        "workspace_speed_window_s": 0.1,
    }


def _operator_jog_kernel_params(enabled: bool, description: RobotDescription) -> dict[str, object]:
    """The safety kernel's operator-jog params (#847, ``DeployRuntime.operator_jog_enabled``).

    Off: ``{"jog_enabled": False}``. On: the jog row period is the manifest's
    ``action_spec.control_freq_hz`` (the HAL plays one row per control period, so the
    kernel's per-row speed cap is a real speed), and every ``role: gripper`` joint is held at
    its last command rather than at measured (a jaw closed on an object measures open of its
    command). Step, speed and idle bounds keep the kernel's defaults. Sim and real: the open
    rule relaxes no check.

    Raises:
        ROSConfigError: Enabled for a robot with no ``action_spec.control_freq_hz``, or with
            ``base_joints`` (a jog row commands every joint; base and mobile-arm jog are a
            #847 follow-up).

    Example:
        >>> _operator_jog_kernel_params(False, None)
        {'jog_enabled': False}
    """
    if not enabled:
        return {"jog_enabled": False}
    from openral_core.exceptions import ROSConfigError

    if description.base_joints:
        raise ROSConfigError(
            f"operator_jog_enabled: robot {description.name!r} has base_joints; a jog row "
            "commands every joint and a base column is not a hold on every HAL, so mobile "
            "robots cannot be jogged yet (#847 follow-up)."
        )
    rate_hz = description.control_rate_hz
    if rate_hz is None or not rate_hz > 0.0:
        raise ROSConfigError(
            f"operator_jog_enabled: robot {description.name!r} declares no "
            "action_spec.control_freq_hz, so a jog step's row period is unknown."
        )
    params: dict[str, object] = {"jog_enabled": True, "jog_control_period_s": 1.0 / float(rate_hz)}
    grippers = [j.name for j in description.joints if j.role == "gripper"]
    if grippers:  # launch_ros refuses an empty list; the kernel's default is empty
        params["jog_hold_command_joints"] = grippers
    return params


def _depth_camera(description: RobotDescription) -> str:
    """Name of the manifest's first depth sensor with intrinsics, else ``""``.

    The sensors the sim bridge back-projects (``SensorSpec.is_depth_camera``) and
    publishes ``depth/image`` + ``depth/camera_info`` + ``points`` for.

    Example:
        >>> from openral_core import RobotDescription
        >>> _depth_camera(RobotDescription.from_yaml("robots/panda_mobile/robot.yaml"))
        'front_depth'
    """
    return next((s.name for s in description.sensors if s.is_depth_camera), "")


def _octomap_cloud_topic(
    pinned: str, description: RobotDescription, hal_mode: str, estimated_camera: str = ""
) -> str:
    """The cloud ``octomap_server`` maps (``openral_core.deploy_cloud_topic``), never silence.

    A scene-pinned ``octomap_cloud_topic`` wins (a real depth driver's topic); otherwise, in
    sim, the cloud the sim sensor bridge back-projects for the manifest's one depth sensor
    with intrinsics. ``openral deploy`` refuses the same cases before launch; this repeats
    the check for a direct ``ros2 launch``.

    Raises:
        ROSConfigError: nothing publishes a cloud (a real deploy with nothing pinned, or a
            robot with no depth sensor) or several depth sensors and nothing pinned --
            never spawn octomap_server against a topic nothing publishes.

    Example:
        >>> from openral_core import RobotDescription
        >>> _octomap_cloud_topic("", RobotDescription.from_yaml("robots/openarm/robot.yaml"), "sim")
        '/openral/cameras/head_zed/points'
    """
    topic = deploy_cloud_topic(
        description.sensors, pinned=pinned, hal_mode=hal_mode, estimated_camera=estimated_camera
    )
    if not topic:
        from openral_core.exceptions import ROSConfigError

        raise ROSConfigError(
            f"octomap enabled but nothing publishes a cloud for robot {description.name!r} "
            f"(hal_mode={hal_mode}): pin octomap_cloud_topic to the depth driver's "
            "PointCloud2 topic, or declare a depth sensor with intrinsics for sim"
        )
    return topic


def _build_driver_includes(scene_drivers: list, deploy_config: str) -> list:  # type: ignore[type-arg]  # reason: openral_core.LaunchInclude, imported lazily
    """Include the vendor sensor drivers a deploy scene declares.

    A ``deploy_binding`` with a ``ros2_*`` backend subscribes to a topic somebody
    else publishes; these launches are that somebody. Until the scene could name
    them, an operator started the driver by hand in a second terminal — and the
    failure when they forgot was a silently empty camera panel, never an error,
    because subscribing to an unpublished topic is perfectly legal.

    Resolved eagerly with ``get_package_share_directory`` rather than a lazy
    ``FindPackageShare`` substitution, so an unresolvable package fails here with
    a message naming the scene, the driver and the likely cause. A vendor driver
    is usually built into *its own* colcon workspace (``zed_wrapper`` lives in a
    ``zed_ws``, not in the OpenRAL overlay), and a package is only findable if
    that workspace is sourced — the substitution's own error says just "package
    not found", which does not point at the overlay you forgot.
    """
    from ament_index_python.packages import PackageNotFoundError, get_package_share_directory
    from launch.actions import IncludeLaunchDescription
    from launch.launch_description_sources import PythonLaunchDescriptionSource
    from openral_core.exceptions import ROSConfigError

    scene_dir = pathlib.Path(deploy_config).parent

    def _resolve(key: str, value: str) -> str:
        """Resolve a relative ``*_path`` argument against the scene's directory.

        A driver's config file belongs with the scene that needs it, not in an
        operator's home directory — a committed scene carrying
        ``/home/<someone>/...`` works on exactly one machine. Same rule the CLI
        already applies to ``calibration_dir``. Only ``*_path`` keys and only
        relative values, so an absolute path still wins.
        """
        if key.endswith("_path") and value and not pathlib.Path(value).is_absolute():
            return str((scene_dir / value).resolve())
        return value

    includes = []
    for d in scene_drivers:
        try:
            share = get_package_share_directory(d.package)
        except PackageNotFoundError as exc:
            raise ROSConfigError(
                f"{pathlib.Path(deploy_config).name} declares driver "
                f"{d.package!r}, which is not on the ament path. A vendor driver "
                f"is usually built into its own colcon workspace — source that "
                f"overlay before `openral deploy run` (e.g. "
                f"`source ~/<ws>/install/setup.bash`), or drop the driver from "
                f"the scene's `drivers:` if this cell does not have it. Refusing "
                f"rather than starting a graph whose sensors can never publish."
            ) from exc
        includes.append(
            IncludeLaunchDescription(
                PythonLaunchDescriptionSource(os.path.join(share, "launch", d.launch_file)),
                launch_arguments=tuple((k, _resolve(k, v)) for k, v in d.args.items()),
            )
        )
    return includes


def _write_robot_manifest(
    description: RobotDescription,
    runtime: DeployRuntime,
    *,
    bridge_on: bool,
    unit_serial: str | None,
) -> str:
    """Write this deploy's robot manifest (ADR-0129) for the dashboard's ``--manifest``.

    The dashboard serves it until the reasoner, when it runs, sends a fresher one; so a
    deploy with the reasoner off still has panels and actions. Skills come from the same
    search path the reasoner seeds from (``manifest_paths_by_name``); an unloadable
    rSkill is left out. The write-/remote-control flags are this launch's env, which the
    dashboard inherits. Returns the file.
    """
    from openral_core import (
        REMOTE_CONTROL_ENV,
        WRITE_CONTROLS_ENV,
        RSkillManifest,
        allowed_rskills_from_env,
        build_robot_manifest,
        robot_instance_id,
    )
    from openral_rskill.loader import manifest_paths_by_name

    installed = []
    for yaml_path in manifest_paths_by_name([_RSKILLS_DIR]).values():
        try:
            installed.append(RSkillManifest.from_yaml(str(yaml_path)))
        except (OSError, ValueError) as exc:
            print(f"[deploy_e2e] manifest: skipping rSkill {yaml_path}: {exc}", flush=True)
    manifest = build_robot_manifest(
        description,
        runtime,
        installed,
        bridge_on=bridge_on,
        write_controls=os.environ.get(WRITE_CONTROLS_ENV) == "1",
        remote_control=os.environ.get(REMOTE_CONTROL_ENV) == "1",
        unit_serial=unit_serial,
        instance_id=robot_instance_id(),
        # The robot's rSkill list: the console offers what the reasoner may use, nothing else.
        allowed_rskill_ids=allowed_rskills_from_env(),
    )
    fd, path = tempfile.mkstemp(prefix=f"openral_manifest_{description.name}_", suffix=".json")
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        fh.write(manifest.model_dump_json(by_alias=True))
    return path


def _write_foxglove_layout(cameras: list[str], robot_id: str, base_frame: str) -> str | None:
    """Generate a Foxglove layout for the cameras this deploy actually publishes.

    The shipped ``config/openral_layout.json`` is generated for
    ``layout.DEFAULT_CAMERAS``, which is a guess: camera slots are sensor names
    out of the robot manifest and the deploy scene, and they differ per robot
    (``top`` / ``context`` / ``wrist_left`` / ``camera1``…). A panel pointed at a
    slot this deploy has no publisher for renders "Image topic does not exist",
    which looks exactly like a dead camera. The 3D panels have the same
    problem one level up: they follow a TF frame, and Foxglove draws an empty
    scene — no robot, no point clouds, no markers — when that frame is not in
    the tree. The library default is the ROS-conventional ``base_link``, which
    OpenArm does not broadcast (its root is ``openarm_base``), so the robot's
    own ``base_frame`` is threaded through rather than guessed.

    A layout is imported client-side, so no launch argument can push one into
    the viewer — but the launch is the only place that knows the answer, so it
    writes the correct layout to a file and logs the path for the operator to
    import once. Returns that path, or ``None`` when there is nothing to
    generate or the write fails (a viz convenience must never take the graph
    down with it).
    """
    if not cameras:
        return None
    try:
        from openral_foxglove_bringup.layout import build_layout

        path = pathlib.Path(tempfile.gettempdir()) / f"openral_layout_{robot_id}.json"
        path.write_text(
            json.dumps(build_layout(cameras, follow_frame=base_frame), indent=2),
            encoding="utf-8",
        )
    except (ImportError, OSError, ValueError) as exc:
        print(f"[deploy_e2e] could not write a scene-matched Foxglove layout: {exc!r}", flush=True)
        return None
    return str(path)


def _foxglove_asset_env(
    robot_description_xml: str | None, local: dict[str, pathlib.Path] | None = None
) -> dict[str, str]:
    """``foxglove_bridge``'s env, so a viewer can fetch the URDF's ``package://`` meshes.

    The bridge serves a 3D panel's ``fetchAsset`` through ``resource_retriever``,
    which resolves ``package://<pkg>`` only through the ament index. A public
    description package OpenRAL fetches into its cache (OpenArm's
    ``openarm_description``) is on no workspace's index, so on Spark the bridge
    refused every mesh (``Package [openarm_description] does not exist``) and the
    panel drew TF axes with no robot. Prepend an overlay prefix that indexes it.
    Empty when no overlay is needed or it cannot be built — a viz convenience
    must never take the graph down, so that failure is printed, not raised.
    """
    if robot_description_xml is None:
        robot_description_xml = ""  # no URDF: the local packages (the sim scene) still need it
    from openral_core.exceptions import ROSConfigError
    from openral_hal.ros_package_overlay import public_package_overlay

    try:
        overlay = public_package_overlay(robot_description_xml, local)
    except (ROSConfigError, OSError) as exc:
        print(f"[deploy_e2e] foxglove: URDF meshes will not load: {exc!r}", flush=True)
        return {}
    if overlay is None:
        return {}
    print(f"[deploy_e2e] foxglove: serving package:// URDF meshes via {overlay}", flush=True)
    return {
        "AMENT_PREFIX_PATH": os.pathsep.join(
            p for p in (str(overlay), os.environ.get("AMENT_PREFIX_PATH", "")) if p
        )
    }


def _sim_scene_package(hal_mode: str) -> dict[str, pathlib.Path]:
    """The Sim scene GLB package for the bridge's overlay on a sim deploy, else nothing.

    The HAL's Isaac sidecar writes the console's static-scene GLB there after the
    bridge has started (platform#133), so the package is registered up front.
    """
    if hal_mode != "sim":
        return {}
    from openral_hal.ros_package_overlay import SIM_SCENE_PACKAGE, sim_scene_package_root

    try:
        root = sim_scene_package_root()
    except OSError as exc:  # a viz convenience must never take the graph down
        print(f"[deploy_e2e] sim scene layer is not served: {exc!r}", flush=True)
        return {}
    return {SIM_SCENE_PACKAGE: root}


# A local mesh path: relative, or absolute (an expanded `rd:` mesh); never a URI.
_LOCAL_MESH = re.compile(r'(filename=")(?![A-Za-z][\w+.-]*:)([^"]+)(")')
_PACKAGE_MESH = re.compile(r'(filename=")package://([^/"]+)/([^"]+)(")')


def _ancestor_package_file(m: re.Match[str], urdf_dir: pathlib.Path) -> str:
    """``m``'s ``package://<pkg>/<path>`` as an absolute file under an ancestor named ``<pkg>``.

    Left as it was when no ancestor of ``urdf_dir`` has that name or the file is absent.
    """
    try:
        for folder in (urdf_dir, *urdf_dir.parents):
            if folder.name == m[2] and (folder / m[3]).is_file():
                return f"{m[1]}{folder / m[3]}{m[4]}"
    except OSError:
        pass
    return m[0]


def _robot_mesh_package(
    urdf_xml: str, urdf_dir: pathlib.Path
) -> tuple[str, dict[str, pathlib.Path]]:
    """``urdf_xml`` with its local mesh paths as ``package://`` URIs; and that package.

    A manifest's own URDF names its meshes relative to itself (``assets/base.stl``,
    ``../meshes/link.stl``), or absolute once ``_portable_robot_description`` expanded its
    ``rd:`` refs. ``robot_state_publisher`` doesn't care, but a 3D viewer asks
    ``foxglove_bridge`` for each mesh by URI, and the bridge serves ``package://`` only,
    never with ``..`` (topics.py ``ASSET_URI_ALLOWLIST``): with relative paths Lichtblick
    drew TF axes, no robot. The package holds links to the referenced files only, under
    ``$OPENRAL_CACHE_DIR/robot_meshes``: every remote viewer can fetch whatever it holds,
    so never the URDF's whole folder. Named after the folder plus a hash of its path, so
    two robots in same-named folders don't share one. The bridge's ament overlay
    registers it (``_foxglove_asset_env``). Any failure leaves the URDF as it was.

    A ``package://<pkg>/<path>`` ref whose ``<pkg>`` is an ancestor folder of the URDF
    (the ROS package-root convention: ``rd:panda_description`` lives in an
    ``example-robot-data`` clone and names its meshes
    ``package://example-robot-data/...``, a package on no ament index) is resolved
    against that folder first, so those meshes join the same package.
    """
    urdf_xml = _PACKAGE_MESH.sub(lambda m: _ancestor_package_file(m, urdf_dir), urdf_xml)
    refs = {m[2] for m in _LOCAL_MESH.finditer(urdf_xml)}
    try:  # an unreadable parent raises from resolve()/is_file()
        files = {r: (urdf_dir / r).resolve() for r in refs}
        files = {r: f for r, f in files.items() if f.is_file()}
    except OSError as exc:
        print(f"[deploy_e2e] foxglove: URDF meshes will not load: {exc!r}", flush=True)
        return urdf_xml, {}
    if not files:
        return urdf_xml, {}
    digest = hashlib.sha256(str(urdf_dir.resolve()).encode()).hexdigest()[:8]
    name = re.sub(r"[^\w]", "_", urdf_dir.name)
    pkg = f"openral_robot_{name}_{digest}"
    base = pathlib.Path(
        os.environ.get("OPENRAL_CACHE_DIR") or pathlib.Path.home() / ".cache/openral"
    )
    root = base / "robot_meshes" / pkg
    common = pathlib.Path(os.path.commonpath([f.parent for f in files.values()]))
    uris: dict[str, str] = {}
    try:
        for ref, target in files.items():
            rel = target.relative_to(common)
            link = root / rel
            link.parent.mkdir(parents=True, exist_ok=True)
            # Swap the link in atomically: concurrent launches of one robot share it.
            tmp = link.with_name(f".{link.name}.{uuid.uuid4().hex}")
            tmp.symlink_to(target)
            tmp.replace(link)
            uris[ref] = f"package://{pkg}/{rel.as_posix()}"
    except OSError as exc:
        print(f"[deploy_e2e] foxglove: URDF meshes will not load: {exc!r}", flush=True)
        return urdf_xml, {}
    xml = _LOCAL_MESH.sub(lambda m: f"{m[1]}{uris.get(m[2], m[2])}{m[3]}", urdf_xml)
    return xml, {pkg: root}


def _portable_robot_description(urdf_xml: str) -> str:
    """``urdf_xml`` with its ``rd:<module>:<relpath>`` meshes as absolute paths.

    A vendored URDF names its meshes ``rd:`` (``openral_core.assets.expand_rd_mesh_refs``),
    a scheme no ROS tool knows. ``robot_state_publisher`` takes an absolute path, and
    ``_robot_mesh_package`` then serves it to the bridge as ``package://``: the bridge's
    ``ASSET_URI_ALLOWLIST`` admits ``package://`` only, so the ``file://`` URIs this used
    to write were refused and every ``rd:`` robot drew bare links. Only clones already in the
    ``robot_descriptions`` cache are read (``cached_only``): a launch never clones, so a
    viz convenience can neither hang nor take the graph down. Left as is, and printed,
    when a clone is not cached (any earlier use of the module on this host fills it).
    """
    from openral_core.assets import AssetRefError, expand_rd_mesh_refs

    try:
        return expand_rd_mesh_refs(urdf_xml, cached_only=True)
    except AssetRefError as exc:
        print(f"[deploy_e2e] foxglove: rd: URDF meshes will not load: {exc!r}", flush=True)
        return urdf_xml


def _require_host_confined_real_graph(hal_mode: str, env: Mapping[str, str]) -> None:
    """Refuse a real HAL on a ROS graph that reaches other hosts, unless opted in.

    ``openral deploy run`` confines its launch env first
    (``openral_cli._dds_scope.confine_real_scope``); a hand-run
    ``ros2 launch ... hal_mode:=real`` gets no such default, so this checks the
    environment the graph actually runs under with the same decision
    (``openral_core.ros_graph_scope``). Unset ``ROS_AUTOMATIC_DISCOVERY_RANGE``
    is SUBNET to ROS, and ``source /opt/ros/jazzy/setup.bash`` exports SUBNET when
    it is unset, so a freshly sourced shell is refused here unless it exports
    LOCALHOST or sets ``OPENRAL_ALLOW_NETWORK_ROS=1`` — and the opt-in holds only
    under SROS2 Enforce (ADR-0130). The launch only checks: its own ROS node and
    every child inherit the environment ``ros2 launch`` started with, so it refuses
    rather than re-scoping the way ``deploy run`` does.

    Raises:
        ROSConfigError: ``hal_mode != "sim"`` on a networked scope without the opt-in
            and SROS2, or with a keystore that does not fit.
    """
    # Fail closed: the rest of the launch treats every non-"sim" value as hardware.
    if hal_mode == "sim":
        return
    from openral_core.ros_graph_scope import require_host_confined_ros_scope

    scope = require_host_confined_ros_scope(env)
    if scope is not None:
        # The one emitter per deploy: `openral deploy run` scopes its env twice
        # (orphan reap + launch env) and logs neither time (#558).
        structlog.get_logger("deploy_e2e").warning(
            "deploy_e2e.real_robot_graph_networked",
            scope=scope,
            hal_mode=hal_mode,
            opt_in="OPENRAL_ALLOW_NETWORK_ROS",
            hazard="every host on this network can command the robot",
        )


def _hand_off_enclaves(context: LaunchContext) -> Callable[[str], dict[str, str]]:
    """Hand the launch's children their SROS2 enclaves (ADR-0130); ``{}`` per process when off.

    Under ``ROS_SECURITY_ENABLE=true`` the keystore is checked first
    (``require_secure_ros_graph``), in every ``hal_mode``. This process must be
    in ``LAUNCH_ENCLAVE`` (``openral deploy`` sets it): only that enclave may
    drive the kernel's and HAL's lifecycles. Its ROS node is created under it,
    then ``ROS_SECURITY_ENCLAVE_OVERRIDE`` is reset to ``DEFAULT_ENCLAVE``, so a
    child the launch does not name — a vendor driver, a perception node — runs
    in the default enclave.

    Returns:
        ``enclave -> additional_env`` for the processes the launch names.

    Raises:
        ROSConfigError: A keystore ``require_secure_ros_graph`` refuses, or this
            process is not in ``LAUNCH_ENCLAVE``.
    """
    from launch_ros.ros_adapters import get_ros_node
    from openral_core.exceptions import ROSConfigError
    from openral_core.ros_security import (
        DEFAULT_ENCLAVE,
        ENCLAVE_OVERRIDE_ENV,
        LAUNCH_ENCLAVE,
        require_secure_ros_graph,
        ros_security_enabled,
    )

    if not ros_security_enabled(os.environ):
        return lambda _enclave: {}
    require_secure_ros_graph(os.environ)
    if os.environ.get(ENCLAVE_OVERRIDE_ENV) != LAUNCH_ENCLAVE:
        raise ROSConfigError(
            f"a secured deploy launch must run in the {LAUNCH_ENCLAVE} enclave (got "
            f"{ENCLAVE_OVERRIDE_ENV}={os.environ.get(ENCLAVE_OVERRIDE_ENV, '(unset)')}); no other "
            f"enclave may drive the kernel's lifecycle. `openral deploy` sets it; a hand-run "
            f"`ros2 launch` needs `export {ENCLAVE_OVERRIDE_ENV}={LAUNCH_ENCLAVE}`."
        )
    get_ros_node(context)  # joins now, as LAUNCH_ENCLAVE, before the children inherit "/"
    os.environ[ENCLAVE_OVERRIDE_ENV] = DEFAULT_ENCLAVE
    print(f"[deploy_e2e] SROS2 Enforce: keystore {os.environ['ROS_SECURITY_KEYSTORE']}", flush=True)
    return lambda enclave: {ENCLAVE_OVERRIDE_ENV: enclave}


def _warn_open_base_twist(robot_yaml: str, env: Mapping[str, str]) -> None:
    """Say at start-up that the keystore is older than the rule for the base's command topic."""
    from pathlib import Path

    from openral_core import RobotDescription
    from openral_core.ros_security import (
        base_command_topics,
        ros_security_enabled,
        unprotected_command_topics,
    )

    if not ros_security_enabled(env):
        return
    topics = base_command_topics(RobotDescription.from_yaml(robot_yaml))
    if open_topics := unprotected_command_topics(env, topics):
        print(
            f"[deploy_e2e] WARNING: this robot's SROS2 keystore was made before OpenRAL "
            f"protected {', '.join(open_topics)}, on which its base drives. Make a new one: "
            f"`openral security init {Path(robot_yaml).parent.name} --force`, and copy it to "
            f"every host of this robot.",
            flush=True,
        )


def _build_real_bringup_include(real_bringup: str | None) -> IncludeLaunchDescription | None:
    """Include the robot's vendor ros2_control bringup, if its manifest declares one.

    ``real_bringup`` is the manifest's ``hal.real_bringup``
    (``"<pkg>:<file>.launch.py"``, e.g.
    ``"openral_hal_openarm:real_bringup.launch.py"``). A declared bringup that
    is not installed raises instead of silently running without controllers;
    ``None`` means the robot needs none.

    Every real-hardware HAL in this repo publishes to controllers it does not
    start: ``controller_manager`` is C++ at 400 Hz+ and belongs under a vendor
    bringup launch, not under a Python HAL (CLAUDE.md §1.5). Until this include
    existed, ``deploy run`` assumed that graph was already up, so an operator
    brought it up out-of-band from a second terminal — which put a *second*
    ``/joint_states`` publisher on the bus and tripped the shared-graph guard
    (``openral_cli._dds_scope``, #227) on the documented bring-up path. Starting
    it here keeps that guard meaningful: one graph, one publisher, and no
    escape hatch needed to deploy a real robot — the occupied-graph refusal is
    now unwaivable (``openral_cli._dds_scope``).

    Returns ``None`` when the manifest declares no bringup — the case for every
    HAL whose controller graph is started elsewhere (a vendor daemon, a
    robot-side controller) and for every sim-only HAL. Callers must only reach
    here on ``hal_mode == "real"``.

    No launch arguments are forwarded. The vendor launch's own defaults are
    required to agree with the HAL's constants already — that agreement is what
    ``tests/integration/test_openarm_bringup_agreement.py`` guards — so passing a second
    copy of the CAN interface names through here would create a way for the two
    to disagree without any test noticing.

    The include starts with the HAL's activation, not before it: both wait until everything
    that can stop the robot is ACTIVE (``_StartGate``), because the vendor's driver powers the arms.
    The HAL's ``connect()`` preflights the CAN links (up regardless of
    controllers) and does not block on ``/joint_states``, so for the few seconds
    the controllers take to spawn it logs ``read_state failed: Joint state is
    N s old`` and then recovers once the broadcaster is active. That is
    warn-only and self-healing; sequencing it behind a controller-active event
    handler would buy a quieter log and nothing else.

    A vendor bringup typically also spawns its own ``robot_state_publisher``,
    alongside the one this file derives from ``assets.urdf``. Both are kept: the
    manifest URDF is load-bearing (for OpenArm it carries ``openarm_base``, the
    ``world`` bridge and the sensor mounts, none of which the vendor xacro
    describes), so suppressing it loses frames something downstream reads.

    Their ``/tf`` output is additive only because both now spell joints and
    links the same way. It was not: the vendored OpenArm URDF used to strip the
    ``openarm_`` prefix, and two spellings of one robot on ``/robot_description``
    empty out ``joint_state_broadcaster`` (its ``use_urdf_to_filter`` publishes
    only joints the URDF also names) while freezing this node's tree at the rest
    pose, since none of its joint names match the arm's ``/joint_states``. Both
    failures are silent. The names are standardised upstream-side now, and the
    caller additionally keeps this node off ``/robot_description`` whenever a
    vendor bringup owns it — see the remapping at the node itself.
    """
    from ament_index_python.packages import (
        PackageNotFoundError,
        get_package_share_directory,
    )
    from launch.actions import IncludeLaunchDescription
    from launch.launch_description_sources import PythonLaunchDescriptionSource

    if real_bringup is None:
        return None
    pkg, _, launch_file = real_bringup.partition(":")
    try:
        bringup_path = os.path.join(get_package_share_directory(pkg), "launch", launch_file)
    except PackageNotFoundError as exc:
        raise RuntimeError(
            f"hal.real_bringup={real_bringup!r}: ROS package {pkg!r} is not installed."
        ) from exc
    if not os.path.isfile(bringup_path):
        raise RuntimeError(f"hal.real_bringup={real_bringup!r}: {bringup_path} does not exist.")
    return IncludeLaunchDescription(PythonLaunchDescriptionSource(bringup_path))


def _build_nav2_include(
    robot_yaml: str,
    *,
    use_sim_time: bool,
    slam_backend: str = "lidar",
    hal_mode: str = "sim",
    base_speeds: tuple[float, float] = (math.inf, math.inf),
) -> object:
    """Construct the IncludeLaunchDescription for upstream Nav2.

    ``base_speeds`` are the linear and angular bounds the safety kernel gets (the manifest's,
    or lower ones from the deploy scene): Nav2 slows to them instead of being stopped by them.

    On a real robot (``hal_mode="real"``) Nav2's ``/cmd_vel`` always goes through the relay
    and the safety kernel.

    Pulled out of ``compose_runtime_graph`` for line-count hygiene. Nav2 is always-on
    (unlike slam_toolbox, which idles until activate): its in-stack
    ``lifecycle_manager_navigation`` brings the planner / controller / behavior / smoother /
    velocity_smoother sub-nodes to ACTIVE automatically. The Reasoner triggers Nav2 by
    dispatching the ``OpenRAL/rskill-nav2-mobile_base-navigate_to_pose-none`` wrapped-action
    rSkill, not by lifecycle-transitioning the planner.

    ``use_sim_time`` is derived from the graph-wide clock authority (see
    ``_resolve_clock_origin``), never hardcoded: with no ``/clock`` on the bus it must be
    ``False`` so Nav2's controller loop and costmaps run on wall-clock, matching the HAL's
    wall-clock ``/scan`` + odom→base_link TF — ``true`` with no ``/clock`` pins every Nav2 node
    at t=0 ("loop rate inf Hz"), producing an empty costmap → collision.
    """
    from ament_index_python.packages import get_package_share_directory
    from launch.actions import IncludeLaunchDescription
    from launch.launch_description_sources import PythonLaunchDescriptionSource

    nav2_launch_path = os.path.join(
        get_package_share_directory("openral_nav2_bringup"),
        "launch",
        "nav2.launch.py",
    )
    return IncludeLaunchDescription(
        PythonLaunchDescriptionSource(nav2_launch_path),
        # ``robot_yaml`` lets nav2.launch.py rewrite the base params with
        # this robot's footprint_radius / base_kinematics —
        # generic across mobile bases, no hand-vendored per-robot file.
        launch_arguments={
            "use_sim_time": "true" if use_sim_time else "false",
            "robot_yaml": robot_yaml,
            # visual robots get the `/map`-consuming costmap profile
            # (nav2_visual.yaml); lidar robots keep the `/scan` base config.
            "slam_backend": slam_backend,
            "cmd_vel_relay": "true" if hal_mode == "real" else "false",
            **{
                name: str(bound) if math.isfinite(bound) else ""
                for name, bound in zip(
                    ("max_base_linear_speed_m_s", "max_base_angular_speed_rad_s"),
                    base_speeds,
                    strict=True,
                )
            },
        }.items(),
    )


def _platform_nav_relay(robot_yaml: str, nav_twist_topic: str) -> Node:
    """The relay that puts a real platform's own navigation twist under the safety kernel."""
    return Node(
        package="openral_nav2_bringup",
        executable="twist_to_action_relay_node.py",
        name="openral_nav2_twist_to_action_relay",
        output="screen",
        parameters=[
            {"robot_yaml": robot_yaml, "hal_mode": "real", "cmd_vel_topic": nav_twist_topic}
        ],
    )


def _build_visual_slam_includes(
    slam_share: str,
    *,
    visual_impl: str,
    use_sim_time: bool,
    stereo_cameras_csv: str,
    enable_nav2: bool,
    robot_yaml: str,
    mono_camera: str = "",
    mono_depth_frame: str = "",
    depth_sidecar_autostart: bool = True,
    depth_manifest: str = "",
    nav2_depth_camera: str = "",
) -> list[object]:
    """Build the cuVSLAM (+ optional nvblox) includes for the visual backend.

    Pulled out of ``compose_runtime_graph`` so the impl→launch-file selection and per-scene
    stereo-camera remaps are unit-testable (mirrors ``_build_nav2_include``).

    ``visual_impl`` picks the engine — ``"pycuvslam"`` composes the in-process PyCuVSLAM wheel
    node (``pycuvslam.launch.py``, rectified stereo, no Isaac ROS apt stack); anything else
    composes the composable ``isaac_ros_visual_slam`` C++ node (``cuvslam.launch.py``).
    ``stereo_cameras_csv`` (``"<left>,<right>"``) supplies the stereo camera topics, keyed to
    each impl's own arg names (the impls carry no default, ADR-0108). ``enable_nav2`` also
    composes nvblox (cuVSLAM gives pose, not an occupancy grid), fed ``nav2_depth_camera``'s
    depth stream (the manifest's depth sensor, ``_depth_camera``); empty leaves nvblox without
    an input, which its depth height filter refuses at startup.

    ``mono_camera`` (pycuvslam only) selects the mono RGBD path: one RGB camera + the depth
    provider running ``depth_manifest`` (default DA3-SMALL, ``_SLAM_DEPTH_RSKILL``).
    Auto-composes ``depth_provider_node`` (RGB → 32FC1 depth, framed at ``mono_depth_frame``
    so nvblox can place it via the HAL's ``base → <camera>_optical_frame`` TF) and nvblox —
    cuVSLAM gets depth for scale, nvblox for the occupancy grid + voxels. The
    depth sidecar (``tools/depth_estimator_sidecar.py``) spawns alongside by default
    (``depth_sidecar_autostart``); the depth provider retries until it answers (first boot
    provisions the sidecar venv). ``False`` = operator-run/shared.
    """
    from launch.actions import IncludeLaunchDescription
    from launch.launch_description_sources import PythonLaunchDescriptionSource

    sim_time_arg = "true" if use_sim_time else "false"
    mono_camera = mono_camera.strip()
    if visual_impl == "pycuvslam" and mono_camera:
        rgb_image = camera_topic(mono_camera)
        rgb_info = camera_topic(mono_camera, CameraTopicKind.CAMERA_INFO)
        depth_image = camera_topic(mono_camera, CameraTopicKind.DEPTH_IMAGE)
        depth_info = camera_topic(mono_camera, CameraTopicKind.DEPTH_CAMERA_INFO)
        depth_frame = mono_depth_frame or f"{mono_camera}_optical_frame"
        manifest = depth_manifest or _depth_rskill_manifest(_SLAM_DEPTH_RSKILL)
        actions: list[object] = []
        if depth_sidecar_autostart:
            # The depth provider retries until the sidecar answers (first boot provisions).
            actions.append(_depth_sidecar_process(manifest, _SLAM_DEPTH_PORT, "depth_sidecar"))
        return [
            *actions,
            # cuVSLAM in RGBD mode: track the single RGB camera fused with DA3 depth.
            IncludeLaunchDescription(
                PythonLaunchDescriptionSource(
                    os.path.join(slam_share, "launch", "pycuvslam.launch.py")
                ),
                launch_arguments={
                    "use_sim_time": sim_time_arg,
                    "left_image_topic": rgb_image,
                    "left_camera_info_topic": rgb_info,
                    "depth_image_topic": depth_image,
                }.items(),
            ),
            # DA3 metric-depth provider: RGB → 32FC1 depth for BOTH cuVSLAM (scale)
            # and nvblox (dense map). Depth is framed at the RGB camera's optical
            # frame so nvblox locates it via the HAL's live camera TF.
            LifecycleNode(
                package="openral_perception_ros",
                executable="depth_provider_node.py",
                name="openral_depth_provider",
                namespace="",
                parameters=[
                    {
                        "use_sim_time": use_sim_time,
                        "image_topic": rgb_image,
                        "depth_topic": depth_image,
                        "camera_info_topic": depth_info,
                        "depth_frame_id": depth_frame,
                        "sidecar_port": _SLAM_DEPTH_PORT,
                        "manifest_path": manifest,
                    }
                ],
                output="screen",
            ),
            # ACTIVE at boot and never a reasoner lifecycle peer: cuVSLAM's RGBD scale and
            # nvblox's map both stop without this depth, and no deadline turns a stalled
            # SLAM pose into a stop the way the world-voxel deadline does for octomap.
            _poll_autostart("openral_depth_provider", 60.0),
            # nvblox: cuVSLAM pose + DA3 depth → /map occupancy grid + voxels.
            # Always composed in mono mode (the map IS the point), not gated on nav2.
            IncludeLaunchDescription(
                PythonLaunchDescriptionSource(
                    os.path.join(slam_share, "launch", "nvblox.launch.py")
                ),
                launch_arguments={
                    "use_sim_time": sim_time_arg,
                    "robot_yaml": robot_yaml,
                    "depth_image_topic": depth_image,
                    "depth_camera_info_topic": depth_info,
                }.items(),
            ),
        ]

    stereo = _stereo_camera_topics(stereo_cameras_csv)
    # PyCuVSLAM gets robot_yaml so the node derives the rig frame from the
    # manifest base_frame → cuVSLAM multi-camera mode (per-camera extrinsics from
    # TF), which handles the sim's arbitrary (toed-in) camera rigs. The Isaac ROS
    # composable node has no such arg, so it is passed only for pycuvslam.
    if visual_impl == "pycuvslam":
        launch_file = "pycuvslam.launch.py"
        cam_arg_names = (
            "left_image_topic",
            "left_camera_info_topic",
            "right_image_topic",
            "right_camera_info_topic",
        )
        extra_args = {"robot_yaml": robot_yaml}
    else:
        launch_file = "cuvslam.launch.py"
        cam_arg_names = (
            "image_0_topic",
            "camera_info_0_topic",
            "image_1_topic",
            "camera_info_1_topic",
        )
        extra_args = {}
    cam_args = dict(zip(cam_arg_names, stereo, strict=True)) if stereo is not None else {}

    includes: list[object] = [
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(os.path.join(slam_share, "launch", launch_file)),
            launch_arguments={"use_sim_time": sim_time_arg, **cam_args, **extra_args}.items(),
        )
    ]
    # When navigating, fuse depth + cuVSLAM pose into the ESDF cost map Nav2
    # needs. The depth stream comes from the monocular metric-depth provider
    # (depth_provider_node + DA3 sidecar) or a real RGB-D sensor — operator-run
    # (the model sidecar provisions its own venv), so it is not auto-spawned.
    if enable_nav2:
        includes.append(
            IncludeLaunchDescription(
                PythonLaunchDescriptionSource(
                    os.path.join(slam_share, "launch", "nvblox.launch.py")
                ),
                launch_arguments={
                    "use_sim_time": sim_time_arg,
                    "robot_yaml": robot_yaml,
                    **(
                        {
                            "depth_image_topic": camera_topic(
                                nav2_depth_camera, CameraTopicKind.DEPTH_IMAGE
                            ),
                            "depth_camera_info_topic": camera_topic(
                                nav2_depth_camera, CameraTopicKind.DEPTH_CAMERA_INFO
                            ),
                        }
                        if nav2_depth_camera
                        else {}
                    ),
                }.items(),
            )
        )
    return includes


def _resolve_urdf_path(ref: str, manifest_dir: pathlib.Path) -> str | None:
    """Resolve a ``RobotDescription.assets.urdf.ref`` to a concrete URDF path.

    Thin wrapper over ``openral_core.assets.resolve_asset``. Returns
    ``None`` for the ``ros2://robot_description`` dynamic marker (the URDF is on
    the ``/robot_description`` topic at runtime — no file to read). ``file:`` refs
    resolve against the robot's manifest dir, then the repo root.
    """
    from openral_core.assets import AssetRefError, resolve_asset

    try:
        path = resolve_asset(ref, "urdf", manifest_dir=manifest_dir)
    except AssetRefError as exc:
        print(f"[deploy_e2e] could not resolve urdf ref {ref!r}: {exc}", flush=True)
        return None
    return None if path is None else str(path)


def _rsp_urdf_joint_map(
    description: RobotDescription, robot_yaml: str, hal_mode: str
) -> UrdfJointMap | None:
    """The HAL's ``urdf_joint_*`` map for robot_state_publisher, or ``None`` for none.

    A HAL with no ros2_control transport (every sim twin, a serial SO-101, ALOHA:
    ``ros_control_hal``, the condition the HAL node itself uses) publishes joint states
    under the manifest's logical names and units (what the kernel, the grasp trigger and
    the runner read). A URDF that names its joints differently (the OpenArm's vendored
    one) or takes a gripper in other units (the SO-101 jaw, the Robotiq finger_joint)
    needs a renamed, re-unit copy on ``~/urdf_joint_states`` that robot_state_publisher
    alone reads (``urdf_joint_map``), or no moving link reaches /tf, or the jaw sits at
    the wrong angle (the SO-101's was 21.5 deg off, PickOrange g19). A ros2_control arm's
    vendor broadcaster publishes the URDF's own names and units: ``None``. A composed
    HAL whose broadcaster covers only the arm (OpenAMRobot v2: no lift or base state there)
    gets the map, so the lift and everything on it reach /tf.
    """
    from openral_hal.resolver import urdf_joint_map, vendor_publishes_urdf_joint_states

    if description.assets.urdf is None or vendor_publishes_urdf_joint_states(
        description, mode="real" if hal_mode == "real" else "sim"
    ):
        return None
    urdf = _resolve_urdf_path(description.assets.urdf.ref, pathlib.Path(robot_yaml).parent)
    if urdf is None:
        return None
    return urdf_joint_map(description, pathlib.Path(urdf).read_text(encoding="utf-8"))


def _palette_reseed_cmd(
    *, lifecycle_node: str, timeout_s: float = 120.0, action: str = "/navigate_to_pose"
) -> list[str]:
    """The ``wait_for_action_and_signal_palette.py`` command for ``action``.

    Fires ``/openral/skill_registry_changed`` once the action is advertised (and, when
    ``lifecycle_node`` is given, that node is active), so the reasoner re-seeds its palette
    with the rSkill that wraps it (Nav2's ``/navigate_to_pose``, MoveIt's ``/move_action``).
    ``""`` waits on the action alone (a platform's own Nav2, whose start time OpenRAL does
    not control: give it a longer ``timeout_s``).
    """
    cmd = [
        sys.executable,
        str(_REPO_ROOT / "tools" / "wait_for_action_and_signal_palette.py"),
        "--action",
        action,
        "--timeout-s",
        str(timeout_s),
    ]
    if lifecycle_node:
        cmd += ["--lifecycle-node", lifecycle_node]
    return cmd


#: MoveIt's OMPL pipeline for the move home: the Jazzy defaults, plan-only. There is no
#: start-state fixer in Jazzy (CheckStartStateCollision refuses a colliding start), which is
#: why ``moveit_scene_node`` drops the voxels the robot itself occupies.
_MOVEIT_OMPL: dict[str, object] = {
    "planning_plugins": ["ompl_interface/OMPLPlanner"],
    "request_adapters": [
        "default_planning_request_adapters/ResolveConstraintFrames",
        "default_planning_request_adapters/ValidateWorkspaceBounds",
        "default_planning_request_adapters/CheckStartStateBounds",
        "default_planning_request_adapters/CheckStartStateCollision",
    ],
    "response_adapters": [
        "default_planning_response_adapters/AddTimeOptimalParameterization",
        "default_planning_response_adapters/ValidateSolution",
    ],
}


#: The one MoveIt rSkill (``rskills/rskill-moveit``), whose ``/move_action`` this launch
#: provides from the robot's generated model (``_moveit_home_nodes``).
_MOVEIT_SKILL_ID = "OpenRAL/rskill-moveit-multi-motion"


def _moveit_skill_runs_on(description: RobotDescription) -> bool:
    """Whether rskill-moveit, from the tree the runner dispatches from, runs on this robot.

    The dispatch tree (``_RSKILLS_DIR``, which honours ``OPENRAL_REPO_ROOT``) and the
    dispatch's own embodiment rule (``rSkill.check_embodiment_tags``): a deploy whose
    reasoner can send the skill gets its ``move_group``.
    """
    from openral_core.exceptions import ROSCapabilityMismatch
    from openral_rskill.loader import parse_rskill_manifest, rSkill

    path = pathlib.Path(_RSKILLS_DIR) / "rskill-moveit" / "rskill.yaml"
    if not path.is_file():
        return False
    try:
        rSkill.check_embodiment_tags(parse_rskill_manifest(path), description.capabilities)
    except ROSCapabilityMismatch:
        return False
    return True


def _ros_package_found(name: str) -> bool:
    """Whether ROS package ``name`` is installed (its share directory resolves)."""
    from ament_index_python.packages import (
        PackageNotFoundError,
        get_package_share_directory,
    )

    try:
        get_package_share_directory(name)
    except PackageNotFoundError:
        return False
    return True


def _moveit_home_nodes(
    description: RobotDescription,
    robot_yaml: str,
    joint_states_topic: str,
    use_sim_time: bool,
) -> list[Node]:
    """``move_group`` on the robot's generated MoveIt model, and the voxel scene feeding it.

    The arms' move home is planned, never ramped (``rskill_runner_node._plan_arms_home``):
    ``move_group`` (plan-only; the runner replays every waypoint through the kernel) loads
    ``openral_core.moveit_config``'s model of THIS robot (manifest joint names, the kernel's
    collision geometry and self-collision exemptions, the ``openral_home`` group), and
    ``moveit_scene_node`` gives it the kernel's own ``/openral/world_voxels``. Empty, with a
    warning, when MoveIt is not installed: the move home then fails, it does not ramp.

    Raises:
        ROSConfigError: The manifest's URDF (else MJCF) cannot be resolved.
    """
    from openral_core.assets import AssetRefError
    from openral_core.exceptions import ROSConfigError
    from openral_core.moveit_config import (
        moveit_collision_geometry,
        moveit_kinematics,
        moveit_ompl_groups,
        moveit_planning_params,
        moveit_source_urdf,
        moveit_srdf,
        moveit_urdf,
    )

    if not _ros_package_found("moveit_ros_move_group"):
        print(  # reason: launch-time operator notice, before any logger exists
            "[deploy_e2e] MoveIt (moveit_ros_move_group) is not installed: the arms' move "
            "home cannot be planned and will fail. Install ros-${ROS_DISTRO}-moveit."
        )
        return []
    try:
        urdf_text = moveit_source_urdf(description, pathlib.Path(robot_yaml).parent)
    except AssetRefError as exc:
        raise ROSConfigError(
            f"MoveIt: cannot resolve the description of {description.name!r}: {exc}"
        ) from exc
    mesh_dir = pathlib.Path(tempfile.mkdtemp(prefix="openral_moveit_"))
    remap = [("joint_states", joint_states_topic)] if joint_states_topic else []
    return [
        Node(
            package="moveit_ros_move_group",
            executable="move_group",
            name="move_group",
            output="log",
            parameters=[
                {
                    "robot_description": moveit_urdf(description, urdf_text, mesh_dir),
                    "robot_description_semantic": moveit_srdf(description, urdf_text),
                    "robot_description_planning": moveit_planning_params(description),
                    "planning_pipelines": ["ompl"],
                    "default_planning_pipeline": "ompl",
                    # KDL IK per arm / camera chain, for end-effector pose and look-at goals.
                    "robot_description_kinematics": moveit_kinematics(
                        description, urdf_text, pick_ik=_ros_package_found("pick_ik")
                    ),
                    "ompl": {**_MOVEIT_OMPL, **moveit_ompl_groups(description, urdf_text)},
                    "allow_trajectory_execution": False,
                    "moveit_manage_controllers": False,
                    "publish_robot_description_semantic": True,
                    "use_sim_time": use_sim_time,
                }
            ],
            remappings=remap,
        ),
        Node(
            package="openral_rskill_ros",
            executable="moveit_scene_node",
            name="openral_moveit_scene",
            output="log",
            parameters=[
                {
                    "robot_yaml": robot_yaml,
                    # The model's own links: a sim scene adds some (a carried tote).
                    # MoveIt's shapes (a carrier grown by the planning clearance), so the voxels
                    # inside the model it plans with are the ones dropped.
                    "geometry_json": json.dumps(
                        {
                            "collision_geometry": [
                                g.model_dump(mode="json")
                                for g in moveit_collision_geometry(description)
                            ],
                            **description.model_dump(mode="json", include={"fixed_attachments"}),
                        }
                    ),
                    "use_sim_time": use_sim_time,
                }
            ],
        ),
        # The reasoner seeds its palette at configure and drops a wrapped skill whose
        # action is not yet advertised: re-seed it once /move_action is, so rskill-moveit
        # (reach, look, home) joins the palette whenever move_group comes up.
        ExecuteProcess(
            cmd=_palette_reseed_cmd(lifecycle_node="", timeout_s=600.0, action="/move_action"),
            output="log",
        ),
    ]


def compose_runtime_graph(  # noqa: PLR0915  # reason: launch compose is naturally linear — arg resolution + node construction + autostart wiring in one place is the clearest expression of the boot order
    context: LaunchContext, *_args: object, **_kwargs: object
) -> list[LaunchDescriptionEntity]:
    """Resolve every launch arg, load ``robot.yaml``, build the graph.

    Bound to an ``OpaqueFunction`` in
    ``generate_launch_description`` so the launch args resolve to
    concrete strings before they reach
    ``launch_ros.actions.LifecycleNode`` (which doesn't accept
    ``LaunchConfiguration`` in every field).
    The name mirrors ``openral_rskill_ros.compose_runtime`` — same
    "build the runtime in one place" semantics, scoped to the launch
    layer instead of the in-process composer.
    """
    # Deferred import: launch files are imported by `ros2 launch` even
    # without a sourced workspace, so keep openral_core / openral_safety
    # off the module top.
    from openral_core import DeployScene, RobotDescription
    from openral_safety.envelope_loader import (
        compute_intersection,
        ee_link_index_from_collision_params,
        kernel_params_from_envelope,
        merge_extra_allowed_pairs,
        with_joint_curves,
    )

    robot_yaml = LaunchConfiguration("robot_yaml").perform(context)
    hal_package = LaunchConfiguration("hal_package").perform(context)
    hal_executable = LaunchConfiguration("hal_executable").perform(context)
    hal_node_name = LaunchConfiguration("hal_node_name").perform(context)
    hal_params_file = LaunchConfiguration("hal_params_file").perform(context)
    approach_skill_id = LaunchConfiguration("approach_skill_id").perform(context)
    preload_rskill_id = LaunchConfiguration("preload_rskill_id").perform(context)
    preload_rskill_revision = LaunchConfiguration("preload_rskill_revision").perform(context)
    preload_prompt = LaunchConfiguration("preload_prompt").perform(context)
    place_declaration_json = LaunchConfiguration("place_declaration_json").perform(context)
    grasp_declaration_json = LaunchConfiguration("grasp_declaration_json").perform(context)
    success_conditions_json = LaunchConfiguration("success_conditions_json").perform(context)
    object_queries_json = LaunchConfiguration("object_queries_json").perform(context)
    place_zones_json = LaunchConfiguration("place_zones_json").perform(context)
    nav_goals_json = LaunchConfiguration("nav_goals_json").perform(context)
    declared_object_catalog_json = LaunchConfiguration("declared_object_catalog_json").perform(
        context
    )
    object_surface_model_json = LaunchConfiguration("object_surface_model_json").perform(context)
    # Record the deploy session to a rosbag2 mcap.
    dataset_out = LaunchConfiguration("dataset_out").perform(context)
    dataset_repo_id = LaunchConfiguration("dataset_repo_id").perform(context)
    dataset_license = LaunchConfiguration("dataset_license").perform(context)
    # Real deploys — DeployScene YAML; the runtime node opens every
    # deploy-bound sensor (robot manifest ∪ scene `sensors:`) and
    # publishes each as /openral/cameras/<name>/image.
    deploy_config = LaunchConfiguration("deploy_config").perform(context)
    dashboard_port = LaunchConfiguration("dashboard_port").perform(context)
    reasoner_model = LaunchConfiguration("reasoner_model").perform(context)
    reasoner_endpoint = LaunchConfiguration("reasoner_endpoint").perform(context)
    spatial_memory_path = LaunchConfiguration("spatial_memory_path").perform(context)
    spatial_memory_ingest = LaunchConfiguration("spatial_memory_ingest").perform(
        context
    ).lower() in ("1", "true", "yes")
    # The deploy memory bundle. `memory_md_path` loads the
    # self-maintained MEMORY.md (+ enables the memory_write / memory_search tools);
    # `map_path` seeds a static 2D occupancy grid into nav2 map_server. Both are the
    # bundle's text/grid modalities alongside spatial_memory_path's scene graph.
    memory_md_path = LaunchConfiguration("memory_md_path").perform(context)
    map_path = LaunchConfiguration("map_path").perform(context)
    # Deploy-path selector for the reasoner's action-mode
    # palette gate. ``openral deploy sim`` shells this launch with
    # ``hal_mode:=sim`` (digital-twin path: the scene's robosuite OSC
    # controller synthesises cartesian/OSC action modes, so cartesian
    # skills are admissible); ``openral deploy run`` passes ``hal_mode:=real``
    # so the reasoner admits only skills whose action modes ∈ the robot's
    # ``supported_control_modes``. Default ``"sim"`` matches the launch's
    # digital-twin heritage.
    hal_mode = LaunchConfiguration("hal_mode").perform(context)
    # Peers under SROS2 are refused before any keystore check (the scope gate's and
    # `_hand_off_enclaves`'), so a direct `ros2 launch` gets the peer reason, not a keystore
    # one (#793); `_scene_peers` checks again.
    from openral_core.scene_paths import refuse_peers_under_sros2

    refuse_peers_under_sros2(_env_scene_peers(), os.environ)
    _require_host_confined_real_graph(hal_mode, os.environ)
    from openral_core.dds_loopback import bind_launch_graph, require_closed_launch_graph

    # Before any node: a hand run is not bound yet (`openral deploy` binds its launch env).
    bind_launch_graph(os.environ, launch="deploy_e2e")
    require_closed_launch_graph(os.environ)
    enclave_env = _hand_off_enclaves(context)
    _warn_open_base_twist(LaunchConfiguration("robot_yaml").perform(context), os.environ)
    hardware_estop_device = LaunchConfiguration("hardware_estop_device").perform(context)
    enable_slam = LaunchConfiguration("enable_slam").perform(context).lower() in (
        "1",
        "true",
        "yes",
    )
    # Which SLAM backend to compose when enable_slam: "lidar"
    # (slam_toolbox), "visual" (cuVSLAM, camera-based, lidar-less robots),
    # or "none". Resolved upstream in deploy_sim.py from capabilities;
    # default "lidar" preserves the legacy lidar-only behaviour for any caller
    # that sets enable_slam without forwarding slam_backend.
    slam_backend = LaunchConfiguration("slam_backend").perform(context).strip().lower()
    # Which cuVSLAM engine the visual backend composes: "isaac_ros" (composable
    # C++ node) or "pycuvslam" (in-process wheel). Ignored unless slam_backend
    # is "visual". Optional "<left>,<right>" stereo camera names override the
    # impl's default left/right topics (workcell rig binding from the scene).
    slam_visual_impl = LaunchConfiguration("slam_visual_impl").perform(context).strip().lower()
    slam_stereo_cameras = LaunchConfiguration("slam_stereo_cameras").perform(context).strip()
    slam_mono_camera = LaunchConfiguration("slam_mono_camera").perform(context).strip()
    estimated_depth_camera = LaunchConfiguration("estimated_depth_camera").perform(context).strip()
    slam_depth_sidecar_autostart = LaunchConfiguration("slam_depth_sidecar_autostart").perform(
        context
    ).strip().lower() in ("1", "true")
    enable_nav2 = LaunchConfiguration("enable_nav2").perform(context).lower() in (
        "1",
        "true",
        "yes",
    )
    enable_octomap = LaunchConfiguration("enable_octomap").perform(context).lower() in (
        "1",
        "true",
        "yes",
    )
    # Decouple the octomap PERCEPTION leg (publishing
    # /openral/world_voxels for the world-state object-lift) from the SAFETY
    # KERNEL's capsule-vs-voxel check. Default True preserves the bundled
    # world-collision-check behaviour; set False to publish the voxel map for object-lift
    # while keeping the kernel voxel check OFF (its posture under
    # --no-enable-octomap: envelope + self-collision only). Lets perception use
    # the world map without the kitchen false-positive E-stop. Never weakens the
    # kernel below the --no-enable-octomap baseline.
    enable_octomap_kernel_check = LaunchConfiguration("enable_octomap_kernel_check").perform(
        context
    ).lower() in ("1", "true", "yes")
    octomap_cloud_topic = LaunchConfiguration("octomap_cloud_topic").perform(context)
    static_geometry_file = LaunchConfiguration("static_geometry_file").perform(context)
    map_static_geometry_file = LaunchConfiguration("map_static_geometry_file").perform(context)
    for arg, declared in (
        ("static_geometry_file", static_geometry_file),
        ("map_static_geometry_file", map_static_geometry_file),
    ):
        if declared and not enable_octomap:
            # Declared walls must never be dropped silently: with the octomap leg off there
            # is no world grid to mark them in, and the kernel would run without them.
            from openral_core.exceptions import ROSConfigError

            raise ROSConfigError(
                f"{arg}={declared!r} needs enable_octomap: the declared static geometry is "
                "marked in the octomap bridge's world grid, and with the leg off it would be "
                "dropped silently."
            )
    rig = _rig_from_launch_args(
        {name: LaunchConfiguration(name).perform(context) for name in _RIG_LAUNCH_ARGS}
    )
    world_voxel_deadline_s, max_octree_age_s = rig.voxel_freshness_s
    # Object-detection perception leg. Off by default; when on,
    # the ROS-Image detector node runs RT-DETR over the agentview RGB tee and
    # publishes ObjectsMetadata to /openral/perception/objects, which the
    # world-state node's object-lift (enabled by default) raises into voxels.
    enable_object_detector = LaunchConfiguration("enable_object_detector").perform(
        context
    ).lower() in (
        "1",
        "true",
        "yes",
    )
    object_detector_onnx = LaunchConfiguration("object_detector_onnx").perform(context)
    object_detector_manifest = LaunchConfiguration("object_detector_manifest").perform(context)
    object_detector_query = LaunchConfiguration("object_detector_query").perform(context)
    # Vision attachment leg (DeployRuntime.vision_attachment): the SAM 2.1 segmenter the
    # HAL's attachment-evidence bridge asks at grasp events. Off by default; on, it also
    # turns the kernel's attached check on (_attached_collision_enabled).
    vision_attachment_enabled = LaunchConfiguration("enable_vision_attachment").perform(
        context
    ).lower() in ("1", "true", "yes")
    # The scene's manifest-link -> TF-frame renames ("link=frame", comma-joined), the same
    # strings the HAL gets as `vision_attachment_tf_frames`. The octomap bridge needs them
    # to find a held payload's attach link on TF; empty = every link is its own frame.
    attach_link_tf_frames = [
        e
        for e in LaunchConfiguration("vision_attachment_tf_frames").perform(context).split(",")
        if e
    ]
    # Grasp-target exemption (DeployRuntime.grasp_allowance_enabled). Default off.
    grasp_allowance_enabled = LaunchConfiguration("grasp_allowance_enabled").perform(
        context
    ).lower() in ("1", "true", "yes")
    # Manipulation-workspace contact (DeployRuntime.workspace_contact_enabled, #349).
    workspace_contact_enabled = LaunchConfiguration("workspace_contact_enabled").perform(
        context
    ).lower() in ("1", "true", "yes")
    _ws_speed = LaunchConfiguration("workspace_contact_max_speed_mps").perform(context)
    workspace_contact_max_speed_mps = float(_ws_speed) if _ws_speed else None
    _ws_lead = LaunchConfiguration("workspace_contact_max_lead_m").perform(context)
    workspace_contact_max_lead_m = float(_ws_lead) if _ws_lead else None
    _ws_wrist = LaunchConfiguration("workspace_contact_wrist_links").perform(context)
    workspace_contact_wrist_links = int(_ws_wrist) if _ws_wrist else 1
    # The kernel's exemption provider (ADR-0121); empty = none.
    exemption_provider = LaunchConfiguration("exemption_provider").perform(context).strip()
    # The octomap bridge's payload octree clearing (DeployRuntime.payload_sweep_clear_enabled).
    # Resolved here, so a non-sim HAL refuses it even with the octomap leg off.
    payload_sweep_clear_params = _payload_sweep_clear_params(
        enabled=LaunchConfiguration("payload_sweep_clear_enabled").perform(context).lower()
        in ("1", "true", "yes"),
        hal_mode=hal_mode,
    )
    # Reward-monitor leg. Off by default; when on, a reward_monitor_node
    # runs PARALLEL to the VLA, buffering the agentview RGB stream, and the reasoner
    # is told task_progress_available=True so its LLM may poll
    # /openral/perception/query_task_progress (the query_task_progress tool) whenever
    # it sees fit. Advisory-only — never actuates.
    enable_reward_monitor = LaunchConfiguration("enable_reward_monitor").perform(
        context
    ).lower() in ("1", "true", "yes")
    reward_monitor_manifest = LaunchConfiguration("reward_monitor_manifest").perform(context)
    # Comma-separated policy ids the CLI's reward VRAM preflight refused at launch (#475).
    vram_refused_rskill_ids = [
        rid
        for rid in LaunchConfiguration("vram_refused_rskill_ids").perform(context).split(",")
        if rid.strip()
    ]
    reward_monitor_task = LaunchConfiguration("reward_monitor_task").perform(context)
    reward_monitor_score_window_s = float(
        LaunchConfiguration("reward_monitor_score_window_s").perform(context)
    )
    # Scene-VLM leg. Off by default; when on, a scene_vlm_node caches every
    # manifest RGB camera's latest frame and serves
    # /openral/perception/query_scene, and the reasoner is told
    # scene_query_available=True so its LLM may ask open-ended questions about the
    # current view (the query_scene tool). Read-only — never actuates.
    enable_scene_vlm = LaunchConfiguration("enable_scene_vlm").perform(context).lower() in (
        "1",
        "true",
        "yes",
    )
    scene_vlm_manifest = LaunchConfiguration("scene_vlm_manifest").perform(context)
    # Tier-C critic-producer leg. Off by default; when on, a
    # critic_producer_node watches the generic /openral/critic/score topic and
    # turns a critic stall into a Tier-C FailureTrigger on /openral/failure/critic
    # (the reasoner already subscribes it). Advisory-only — never actuates.
    enable_critic = LaunchConfiguration("enable_critic").perform(context).lower() in (
        "1",
        "true",
        "yes",
    )
    critic_stall_patience = LaunchConfiguration("critic_stall_patience").perform(context)
    # Completion-check leg (2026-10-22). Off by default; when on, completion_check_node
    # holds the policy's commands on a reward success >= 0.6 or a release, asks the scene
    # VLM whether the task is done, then ends the goal as a success or resumes it.
    enable_completion_check = LaunchConfiguration("enable_completion_check").perform(
        context
    ).lower() in ("1", "true", "yes")
    completion_check_judge = LaunchConfiguration("completion_check_judge").perform(context)
    # Comma-separated on-demand locator manifest paths. Each becomes a
    # namespaced locate_in_view lifecycle node (/openral/perception/<alias>/...) so
    # the reasoner can choose a model via LocateInViewTool.detector. Alias/segment
    # derivation is the single source of truth in openral_reasoner.palette. The
    # yaml / palette imports stay local so the detector-off base graph keeps its
    # zero import-time cost (mirrors the detector node block below).
    object_detector_locators_raw = LaunchConfiguration("object_detector_locators").perform(context)
    locator_tokens = [p for p in object_detector_locators_raw.split(",") if p]
    locator_specs: list[dict[str, str]] = []
    if locator_tokens:
        import yaml
        from openral_reasoner.palette import detector_alias, detector_service_segment

        for _mpath in locator_tokens:
            with pathlib.Path(_mpath).open(encoding="utf-8") as _handle:
                _lman = yaml.safe_load(_handle) or {}
            _alias = detector_alias(str(_lman.get("name", _mpath)))
            _segment = detector_service_segment(_alias)
            locator_specs.append(
                {
                    "manifest": _mpath,
                    "alias": _alias,
                    "segment": _segment,
                    "node": f"openral_ros_image_detector_{_segment}",
                    "engine": str((_lman.get("detector") or {}).get("engine") or ""),
                }
            )
    enable_dashboard = LaunchConfiguration("enable_dashboard").perform(context).lower() in (
        "1",
        "true",
        "yes",
    )
    enable_reasoner = LaunchConfiguration("enable_reasoner").perform(context).lower() in (
        "1",
        "true",
        "yes",
    )
    # Read-only Foxglove live-scene bridge. On whenever the dashboard is (its 3D panel
    # reaches the bridge through the dashboard's /ws proxy, ADR-0129); an explicit
    # ``enable_foxglove:=true|false`` overrides.
    _foxglove_raw = LaunchConfiguration("enable_foxglove").perform(context).lower()
    enable_foxglove = (
        enable_dashboard if _foxglove_raw == "" else _foxglove_raw in ("1", "true", "yes")
    )
    foxglove_port = LaunchConfiguration("foxglove_port").perform(context)
    # Graph-wide clock domain (single source of truth). The CLI resolves the
    # OpenRAL ClockAuthority origin; this launch only maps it to ROS
    # use_sim_time. ``simulation`` is backed by the HAL's /clock publisher.
    # ``host_wall`` keeps every node on system time. There is no operator-facing
    # ROS time toggle to drift from the authority.
    clock_origin = _resolve_clock_origin(LaunchConfiguration("clock_origin").perform(context))
    use_sim_time = clock_origin == "simulation"
    # Startup operator prompt set by --initial-task or /openral/prompt. When
    # non-empty, prompt_router_node publishes it onto /openral/prompt at
    # on_activate so the reasoner's first tick sees the operator's goal without
    # a manual ``openral prompt`` call. Empty string = no startup prompt (idle).
    initial_task_prompt = LaunchConfiguration("initial_task_prompt").perform(context)
    workcell_json = LaunchConfiguration("workcell_json").perform(context)
    workcell = DeployScene.model_validate_json(workcell_json) if workcell_json else None

    # Synthesise the kernel envelope from the manifest. ``skill=None``
    # because ``openral deploy sim`` does not preselect an rSkill — the
    # reasoner picks dynamically. The robot ceiling is the right boot-
    # time envelope; future per-skill tightening will hot-swap via a
    # kernel reload, not by mounting a different envelope at boot.
    description = RobotDescription.from_yaml(robot_yaml)
    description.validate_for_e2e_pipeline()  # loud failure on missing fields
    manifest_rate_hz = description.control_rate_hz
    # The deploy scene's sensors and drivers, loaded once: the reasoner's completion camera,
    # the detector's camera, WorldState's subscriptions and the vendor driver includes all
    # need to know which cameras exist (and, on a real deploy, which are bound).
    scene_sensors: list[SensorSpec] = []
    scene_drivers: list = []  # type: ignore[type-arg]  # reason: openral_core.LaunchInclude, deferred import
    joint_states_override: str | None = None
    scene_unit: str | None = None
    scene_backend: str | None = None
    world_pose: Pose6D | None = None
    carrier_contents: dict[str, object] = {}
    carrier_links: list[str] = []
    reasoner_notes = ""
    operator_reply_timeout_s: float | None = None
    # The sim scene's options, for each peer's carriers (`_peer_params`); None on a real deploy.
    peer_backend_options: Mapping[str, object] | None = None
    if deploy_config:
        from openral_core import DeployScene

        _scene = DeployScene.from_yaml(deploy_config)
        reasoner_notes = _scene.reasoner_notes
        world_pose = _scene_robot_world_pose(_scene)
        scene_sensors = list(_scene.sensors)
        scene_drivers = list(_scene.drivers)
        scene_unit = _scene.robot_unit
        if _scene.runtime is not None:
            joint_states_override = _scene.runtime.joint_states_topic
            operator_reply_timeout_s = _scene.runtime.operator_reply_timeout_s
        if _scene.scene is not None:
            scene_backend = str(getattr(_scene.scene.backend, "value", _scene.scene.backend))
            if hal_mode == "sim":
                # The robot as the sim scene runs it: its control rate (kernel rates,
                # the runner's tick, recorder fps) and simulated sensors (the octomap
                # cloud). The scene-attached HAL applies the same (`build_hal`).
                from openral_core import sim_scene_description

                description = sim_scene_description(description, _scene.scene.backend_options)
                peer_backend_options = _scene.scene.backend_options
                carrier_links, carrier_contents = _scene_carrier_params(
                    description, _scene.scene.backend_options
                )
    # Checked with or without a deploy_config: a direct `ros2 launch` has peers too.
    scene_peers = _scene_peers(world_pose, hal_mode)
    # A rate the scene set, forwarded as the runner's `rate_hz` (0 = the manifest's).
    scene_rate_hz = (
        description.control_rate_hz if description.control_rate_hz != manifest_rate_hz else None
    ) or 0.0
    if scene_rate_hz:
        print(
            f"[deploy_e2e] sim scene control rate {scene_rate_hz:g} Hz overrides robot "
            f"{description.name!r}'s {manifest_rate_hz} Hz (backend_options.control_freq_hz)",
            flush=True,
        )
    from openral_hal.resolver import hal_joint_states_topic, hal_needs_whole_joint_rows

    # The Python nodes' JointState topic: the scene's override, else the HAL's
    # rate-limited `~/joint_states` on a real ros2_control arm (whose global
    # `/joint_states` is the broadcaster's full-rate stream), else "" = default.
    runtime_joint_states_topic = (
        hal_joint_states_topic(
            description,
            mode="real" if hal_mode == "real" else "sim",
            hal_node_name=hal_node_name,
            override=joint_states_override,
        )
        or ""
    )
    # This host's unit overlay (scene `robot_unit`, or $OPENRAL_ROBOT_UNIT which `openral
    # deploy` resolved identically before launching): per-host bindings and per-unit mount
    # calibration replace the manifest's nominal values for every consumer below.
    unit_overlays = resolve_sensor_overlays(robot_yaml, scene_unit, required=hal_mode == "real")
    # The machine's identity for every record it emits; a hardware deploy without a
    # serial is refused here, before any node starts (issue #467).
    unit_identity = resolve_unit_identity(robot_yaml, scene_unit, required=hal_mode == "real")
    description = description.model_copy(
        update={"sensors": apply_sensor_overlays(description.sensors, unit_overlays)}
    )
    if hal_mode == "real":
        # This unit's jaw calibration (`RobotUnit.gripper_joint_curve`): the kernel, the
        # self-filter and /tf pose the real finger where its servo puts it, not where a sim
        # twin's map would. A sim scene's own curve was applied above.
        from openral_core import unit_gripper_curves

        description = unit_gripper_curves(description, robot_yaml, scene_unit)
    if (
        enable_octomap
        and not estimated_depth_camera
        and not deploy_cloud_topic(
            description.sensors, pinned=octomap_cloud_topic, hal_mode=hal_mode
        )
    ):
        # A direct ``ros2 launch`` with octomap on and no cloud: the rule ``openral deploy``
        # applies before launch (which then forwards the camera it picked).
        from openral_core.depth_extrinsic import auto_estimated_depth_camera

        estimated_depth_camera = auto_estimated_depth_camera(
            merge_deploy_sensors(description.sensors, scene_sensors),
            hal_mode=hal_mode,
            scene_sensor_names={s.name for s in scene_sensors},
            calibrated_intrinsics={o.name for o in unit_overlays or () if o.intrinsics is not None},
        )
        print(
            f"[deploy_e2e] WARN: enable_octomap with no cloud: octomap maps an ESTIMATED depth "
            f"cloud from camera {estimated_depth_camera!r} (the one RGB camera that "
            "qualifies), not a measurement; set estimated_depth_camera to make it explicit",
            flush=True,
        )
    publishing = publishing_sensors(description.sensors, scene_sensors, hal_mode)
    # Issue #418: the Layer-2 object tracker (off by default; checked here once).
    object_tracking, tracked_cameras = _object_tracking(
        LaunchConfiguration("object_tracking").perform(context),
        hal_mode=hal_mode,
        vision_attachment_enabled=vision_attachment_enabled,
        enable_octomap=enable_octomap,
        self_filter_runs=_cloud_shows_the_robot(
            hal_mode, scene_backend, estimated_depth=bool(estimated_depth_camera)
        ),
        grounding_wait_s=LaunchConfiguration("grounding_wait_s").perform(context),
        cameras=LaunchConfiguration("object_tracking_cameras").perform(context),
        depth_cameras=[s.name for s in publishing if s.modality == "depth"],
        exemption_provider=exemption_provider,
    )
    # Station mode (mobile base + tracking): the runner toggles these per skill.
    station_nodes = _station_perception_nodes(
        description, object_tracking, segmenter=bool(vision_attachment_enabled)
    )
    station = _station_mode(description, object_tracking)
    # One SAM 3 per robot: the continuous detector and the segmenter fold into the tracker's
    # locator process when all are SAM 3 on the same weights (``_sam3_sharing``). Only a
    # SAM 3 tracker locator reads anything here: every other graph composes as on master.
    sam3 = _Sam3Sharing(merge_detector=False, host_segmenter=False)
    if locator_specs and locator_specs[0]["engine"] == "sam3_hf" and object_tracking != "off":
        import yaml

        def _read_manifest(path: str) -> dict[str, Any] | None:
            if not path:
                return None
            with pathlib.Path(path).open(encoding="utf-8") as handle:
                return cast("dict[str, Any]", yaml.safe_load(handle) or {})

        sam3 = _sam3_sharing(
            _read_manifest(object_detector_manifest if enable_object_detector else ""),
            _read_manifest(locator_specs[0]["manifest"]),
            _read_manifest(
                LaunchConfiguration("vision_attachment_segmenter_manifest").perform(context)
                if vision_attachment_enabled
                else ""
            ),
            object_tracking,
        )
    if object_surface_model_json and object_tracking == "off":
        from openral_core.exceptions import ROSConfigError

        raise ROSConfigError(
            "object_surface_model_json requires DeployRuntime.object_tracking to be enabled"
        )
    if declared_object_catalog_json and object_tracking == "off":
        from openral_core.exceptions import ROSConfigError

        raise ROSConfigError(
            "declared_object_catalog_json requires DeployRuntime.object_tracking to be enabled"
        )
    # One value for the kernel (K5), the voxel bridge (released-box clearing) and the
    # tracker (how long a released binding stays on attachment_state): they must agree.
    tracked_release_timeout_s = float(
        LaunchConfiguration("tracked_release_timeout_s").perform(context)
    )
    gripper_convention = LaunchConfiguration("gripper_convention").perform(context)
    gripper_sign_only = LaunchConfiguration("gripper_sign_only").perform(context).lower() in (
        "1",
        "true",
        "yes",
    )
    envelope = compute_intersection(
        description,
        skill=None,
        deploy=workcell.safety if workcell is not None else None,
        gripper_convention=gripper_convention or None,
    )
    # Self-collision model. Prefer lowering from the robot's MJCF
    # (the full kinematic tree, incl. fixed mounts + floating base, that the
    # manifest's actuated-only ``joints`` can't express); fall back to the
    # manifest geometry otherwise. Returns ``{"self_collision_enabled": False}``
    # when no geometry is available, so the kernel runs the scalar envelope
    # check exactly as before. A lowering error falls back loudly so a geometry
    # hiccup never blocks the boot.
    margin_m = _effective_self_collision_margin(
        description, workcell.safety if workcell is not None else None
    )
    _refuse_twin_only_geometry_on_real(description, hal_mode)
    from openral_hal.resolver import refuse_unknown_hal_defaults, refuse_unsupported_real_hal

    refuse_unknown_hal_defaults(description, mode="real" if hal_mode == "real" else "sim")
    if hal_mode == "real":
        refuse_unsupported_real_hal(description)
    collision_params, curve_robot, kernel_link_name = _kernel_collision_model(
        description, pathlib.Path(robot_yaml).parent, margin_m, carrier_links
    )
    # Either lowering numbers columns by `description.joints`: re-attach the gripper
    # calibration curves (`JointSpec.urdf_curve`) so an MJCF model poses a curved
    # finger at its URDF value too, as the manifest lowering does (issue #533).
    collision_params = with_joint_curves(collision_params, curve_robot)
    if workcell is not None and workcell.extra_allowed_collision_pairs:
        before = list(cast("list[object]", collision_params.get("collision_allowed_pairs", [])))
        # Written in the manifest's link names; an MJCF model names its links after bodies.
        extra_pairs = _pairs_in_kernel_naming(
            workcell.extra_allowed_collision_pairs, collision_params, kernel_link_name
        )
        collision_params = merge_extra_allowed_pairs(collision_params, extra_pairs)
        after = list(cast("list[object]", collision_params.get("collision_allowed_pairs", [])))
        if len(after) > len(before):
            for a, b in extra_pairs:
                print(f"[deploy_e2e] ACM +pair {a}<->{b} (deploy override)", flush=True)
    kernel_params = {**kernel_params_from_envelope(envelope), **collision_params}
    kernel_params["use_sim_time"] = use_sim_time
    kernel_params["tracked_release_timeout_s"] = tracked_release_timeout_s
    # The kernel refuses sim-only rules (workspace contact, #349) on anything but sim.
    kernel_params["hal_mode"] = hal_mode
    kernel_params["stop_record_file"] = _stop_record_file(
        hal_mode, description.name, unit_identity.serial
    )
    # Started with its serial once and without it now (or the other way round): two records.
    kernel_params["other_stop_records"] = (
        str(other_stop_records(description.name, unit_identity.serial))
        if hal_mode == "real"
        else ""
    )
    # Deploys of this robot that a crash ended: a person looks before it moves again.
    left_behind = (
        unplanned_ends(description.name, unit_identity.serial) if hal_mode == "real" else []
    )
    if left_behind:  # an empty list has no ROS type
        kernel_params["unplanned_end_records"] = [str(note) for note in left_behind]
    # Measurement only: each joint-position row's step against the joint's velocity limit
    # (/diagnostics `step_ratio_*`). A robot without a declared rate is not measured.
    if description.control_rate_hz:
        kernel_params["step_row_period_s"] = 1.0 / float(description.control_rate_hz)
    # Actuated joint order (length n_dof) so the kernel maps /joint_states (named) into q_meas
    # in the action's dof index space — same order as the per-joint envelope arrays +
    # collision_dof_index. `collision_seed_dt_s` is the velocity-integration look-ahead step;
    # 0.0 keeps the conservative reactive (measured-config) check only. Deliberate: the only
    # JOINT_VELOCITY emitter in-tree is the robocasa BASE chunk, whose dofs are listed in
    # collision_base_dofs and zeroed before FK, so integrating them is a no-op. dt>0 would help
    # only a future fixed-base velocity arm, and requires validating the chunk's velocity units
    # match this dt (wrong dt mispredicts and could under-report) — stays off (fail-safe) until
    # validated.
    kernel_params["collision_joint_names"] = [j.name for j in description.joints]
    kernel_params["collision_seed_dt_s"] = 0.0
    carrier_kernel_links = [kernel_link_name.get(n, n) for n in carrier_links]
    if carrier_links:  # a scene carrier holds its contents: checked, but not against the world
        kernel_params["collision_carrier_links"] = carrier_kernel_links
    # deploy-sim publishes /joint_states only as fast as the sim steps, which
    # slows to ~3 Hz under heavy VLA inference (the sim advances on the same host
    # the policy runs on). A 200 ms seed deadline would fail-closed on every
    # chunk; 1 s is a safe backstop here because when stepping is slow the arm
    # also moves slowly in sim-time, so a wall-stale seed is still spatially
    # accurate. Real hardware (30 Hz+ /joint_states) never approaches this bound.
    kernel_params["collision_state_deadline_ms"] = _DEPLOY.collision_state_deadline_ms
    # Dof indices of the planar mobile-base joints (manifest base_joints). The kernel zeroes
    # these before the base-relative collision FK so a mobile manipulator's arm is checked in
    # the base_link frame the world/voxel grid lives in. Empty for fixed-base arms.
    #
    # ``collision_base_dofs`` is omitted when empty: launch_ros's evaluate_parameter_dict
    # normalises a Python list to a typed array, and an EMPTY list collapses to ``()``, which
    # ensure_argument_type rejects ("got '()' of type tuple"). Empty for every fixed-base arm
    # (openarm, so101, franka_panda, ur5e, ur10e, …) — the majority of in-tree robots — so
    # passing it unconditionally crashed the whole launch before any node started. The kernel
    # declares its own ``[]`` default for this parameter, so omitting it means "no base dofs to
    # zero" (same semantics as the ``lifecycle_peer_node_ids`` guard 90 lines below).
    base_dofs = _collision_base_dofs(description, collision_params)
    if base_dofs:
        kernel_params["collision_base_dofs"] = base_dofs
    # Predictive Cartesian: the EE control link for the
    # Jacobian look-ahead (deepest collision link = wrist/tip). -1 (no collision
    # model) leaves predictive Cartesian off; the reactive measured-config check
    # is the floor regardless. Base dofs above are blocked from the arm Jacobian.
    # Never a scene carrier: it hangs one level below the link it rides, so it would win the
    # depth contest on an arm's last link and the look-ahead would steer the tote.
    kernel_params["collision_ee_link_index"] = ee_link_index_from_collision_params(
        collision_params, skip_links=carrier_kernel_links
    )
    # The world map's coverage, measured from the same collision model and base dofs the
    # kernel is handed (refused here when the bridge could not publish it).
    coverage = (
        _coverage_ball(
            collision_params,
            [j.position_limits for j in description.joints],
            base_dofs,
            _octomap_resolution(hal_mode),
        )
        if enable_octomap
        else None
    )
    if coverage is not None:
        print(
            f"[deploy_e2e] world map coverage: ball r={coverage.radius} m about "
            f"{coverage.centre} in {description.base_frame}; octomap input clip "
            f"{coverage.clip_lo}..{coverage.clip_hi}",
            flush=True,
        )
    # When octomap is enabled, turn on the kernel's allocation-free capsule-vs-voxel
    # world-collision check and subscribe /openral/world_voxels (published by the octomap
    # bridge below). max_cells covers the bridge's default 2×2×2 m @ 0.05 grid (64k cells) with
    # headroom; margin inflates obstacles conservatively. Fail-closed staleness/over-capacity
    # semantics are the kernel's.
    #
    # The check tests each robot link CAPSULE against the grid, so it needs a collision model
    # with links: the kernel hard-fails ``on_configure`` if a geometric check is enabled but
    # ``collision_n_links == 0``. Robots that declare a depth sensor but no collision geometry
    # (e.g. panda_mobile) still get the map produced (octomap_server + bridge launch below for
    # observability), but the kernel voxel check stays off so the kernel configures cleanly on
    # its scalar envelope.
    has_collision_capsules = int(cast("int", collision_params.get("collision_n_links", 0))) > 0
    self_filter_period_from_hal = (
        hal_mode == "sim"
        and scene_backend == "isaacsim"
        and enable_octomap
        and has_collision_capsules
        and _cloud_shows_the_robot(
            hal_mode, scene_backend, estimated_depth=bool(estimated_depth_camera)
        )
    )
    hal_file_params = _hal_file_params(hal_params_file, hal_node_name)
    # The vision leg runs if either the launch argument or the HAL params file turns it on, and
    # the coupling rule (never without the kernel's attached check) holds for both (#754 review).
    vision_leg_runs = bool(vision_attachment_enabled) or (
        hal_file_params.get("vision_attachment_enabled") is True
    )
    if vision_leg_runs and not has_collision_capsules:
        from openral_core.exceptions import ROSConfigError

        # Coupling rule: the vision leg never runs without the kernel's attached check, and
        # that check needs the robot's collision model.
        raise ROSConfigError(
            f"enable_vision_attachment is on but robot {description.name!r} declares no "
            "collision geometry, so the kernel could not check the payload the leg publishes."
        )
    kernel_checks_attachments = has_collision_capsules and _attached_collision_enabled(
        hal_mode,
        vision_leg_runs,
        object_tracking=object_tracking,
        scene_backend=scene_backend,
    )
    if has_collision_capsules and hal_mode == "sim" and not kernel_checks_attachments:
        print(
            f"[deploy_e2e] attached-payload check OFF: the {scene_backend} scene measures no "
            "grasps (no MuJoCo contacts, object_tracking off, no vision attachment leg), so "
            "a carried object is not collision-checked; enable object_tracking or the "
            "vision leg to check it. Self-collision and world-voxel checks stay on.",
            flush=True,
        )
    if kernel_checks_attachments:
        kernel_params = {
            **kernel_params,
            "attached_collision_enabled": True,
            "attached_collision_margin_m": 0.0,
            "attached_collision_deadline_ms": _attached_collision_deadline_ms(hal_mode),
            # No tolerance override (HZ-0095-2). This used to be raised to the
            # octomap resolution because a legitimate support contact read as
            # ~one voxel of penetration and there was nothing else to absorb it.
            # The support-contact witness (ADR-0092 D6) accounts for that
            # discretisation geometrically against the attested support plane,
            # so the parameter goes back to being what its name says — physical
            # slack — and keeps the honest 1 mm kernel default.
            "attached_max_objects": 8,
            "attached_max_primitives": 16,
            "attached_max_touch_links": 32,
        }
    # A carried payload's world contact refuses the chunk without latching
    # (DeployRuntime.payload_world_contact_refuses): sim-only until Safety-WG review.
    if LaunchConfiguration("payload_world_contact_refuses").perform(context).lower() == "true":
        if hal_mode != "sim":
            from openral_core.exceptions import ROSConfigError

            raise ROSConfigError(
                "payload_world_contact_refuses is sim-only until Safety-WG review; refused on "
                f"hal_mode={hal_mode!r}."
            )
        kernel_params = {**kernel_params, "payload_world_contact_refuses": True}
    # Operator jog recovery from a latched stop (#847). Sim and real; refusal-only. Resolved
    # once: the kernel and the robot manifest (the dashboard's jog actions) read the same flag.
    operator_jog_enabled = (
        LaunchConfiguration("operator_jog_enabled").perform(context).lower() == "true"
    )
    kernel_params = {
        **kernel_params,
        **_operator_jog_kernel_params(operator_jog_enabled, description),
    }
    # Grasp-target exemption (real pick-and-place design §2.1; ADR draft in
    # docs/reference/real-pick-place-adr-drafts.md). The allowlist is ALWAYS the manifest's
    # gripper links — every `role: gripper` jaw and its mimic follower jaw — on or off, so
    # the kernel resolves the same names either way and a GraspDeclaration can never name a
    # link the robot does not grip with. Omitted when empty (an empty list has no ROS
    # parameter type), and refused when the flag is on.
    grasp_contact_links = [
        kernel_link_name.get(link, link) for link in description.grasp_contact_links()
    ]
    if grasp_allowance_enabled and not grasp_contact_links:
        from openral_core.exceptions import ROSConfigError

        raise ROSConfigError(
            f"grasp_allowance_enabled is on but robot {description.name!r} declares no "
            "role: gripper joint, so there is no contact link the exemption could apply to."
        )
    # On real the HAL's vision target leg is the only grasp-region producer (in sim the HAL's
    # MuJoCo evidence tracker is), so the exemption must not arm without it — checked here as
    # well as in `openral deploy run`, so a bare `ros2 launch` cannot skip it.
    if (
        grasp_allowance_enabled
        and hal_mode != "sim"
        and not (
            vision_attachment_enabled
            and hal_file_params.get("vision_attachment_enabled") is True
            and hal_file_params.get("vision_attachment_grasp_target_enabled") is True
        )
    ):
        from openral_core.exceptions import ROSConfigError

        raise ROSConfigError(
            "grasp_allowance_enabled on the real path needs enable_vision_attachment:=true and "
            "the HAL's vision_attachment_enabled and vision_attachment_grasp_target_enabled "
            f"true in hal_params_file ({hal_params_file}): the kernel would arm the "
            "grasp-target exemption with no producer measuring its region."
        )
    kernel_params["grasp_allowance_enabled"] = grasp_allowance_enabled
    # `object_tracking: on` (which needs a provider) hands the grasp exemption to the provider;
    # it needs the box-based grasp exemption on (refused here otherwise). A fixed jaw that is a
    # body link (the SO-101's `gripper`) joins the provider's hands. Omitted when empty (no ROS
    # parameter type).
    tracked_hold = _tracked_grasp_exemption(
        object_tracking, grasp_allowance_enabled=grasp_allowance_enabled
    )
    if tracked_hold and description.fixed_jaw_links():
        kernel_params["tracked_grasp_extra_contact_links"] = [
            kernel_link_name.get(link, link) for link in description.fixed_jaw_links()
        ]
    # How old a producer-measured grasp/place region may be and still exempt anything. The
    # regions are measured off the voxel map, so the bound is derived from that map's own
    # freshness deadline: twice it (the kernel's own default, passed explicitly so the
    # launch record shows the value in force). The kernel refuses above 2 x its voxel cap.
    kernel_params["grasp_region_max_age_s"] = 2.0 * world_voxel_deadline_s
    kernel_params["place_region_max_age_s"] = 2.0 * world_voxel_deadline_s
    if grasp_contact_links:
        kernel_params["grasp_contact_links"] = grasp_contact_links
    kernel_params.update(
        _workspace_contact_kernel_params(
            description,
            enabled=workspace_contact_enabled,
            max_speed_mps=workspace_contact_max_speed_mps,
            max_lead_m=workspace_contact_max_lead_m,
            grasp_allowance_enabled=grasp_allowance_enabled,
            hal_mode=hal_mode,
            wrist_links=workspace_contact_wrist_links,
        )
    )
    kernel_params.update(
        _exemption_provider_kernel_params(
            description,
            provider=exemption_provider,
            hal_mode=hal_mode,
            wrist_links=workspace_contact_wrist_links,
            operator_jog=operator_jog_enabled,
        )
    )
    kernel_params = _hand_links_in_kernel_naming(kernel_params, kernel_link_name)
    _refuse_tracking_on_a_renamed_kernel(object_tracking, kernel_link_name, description.name)
    # The declared static cells keep the provider's ownership honest: "a declared static
    # collider's cell is never the held object's" (Spark R374). Only ever removes tolerance. The
    # kernel reads it only for the provider's view, so it is dropped without one
    # (`_PROVIDER_INPUTS`).
    if static_geometry_file and tracked_hold:
        kernel_params["static_points_file"] = _static_points_file(
            static_geometry_file, _octomap_resolution(hal_mode), kernel_cells=True
        )
    if enable_octomap and has_collision_capsules and enable_octomap_kernel_check:
        assert coverage is not None  # reason: computed whenever enable_octomap
        kernel_params = {
            **kernel_params,
            "world_voxel_enabled": True,
            # Sim uses exact digital-twin OBBs plus conservative occupied cubes;
            # No additional sim margin avoids vetoing trained close-contact
            # manipulation; exact OBB-vs-cube overlap still E-stops. Real
            # deploy keeps 2 cm.
            "world_voxel_margin_m": _world_voxel_margin_m(hal_mode),
            # Derived from the robot's coverage ball and the octree resolution rather
            # than pinned. See `_world_voxel_max_cells` for why a hand-kept derived
            # constant is the wrong shape here.
            "world_voxel_max_cells": _world_voxel_max_cells(
                coverage.radius, _octomap_resolution(hal_mode)
            ),
            "world_voxel_deadline_ms": world_voxel_deadline_s * 1000.0,
            # How old the world behind a grid may be at check time (Entry 034).
            "world_voxel_data_age_budget_ms": rig.world_voxel_data_age_budget_s * 1000.0,
        }
        if scene_peers:
            # ADR-0137: the other robots, from their own geometry, checked with no exemption.
            # One bound for the grid's receipt and data age, and the producer's sweep below.
            kernel_params["peer_voxel_enabled"] = True
            kernel_params["peer_voxel_deadline_ms"] = _PEER_BOUND_S * 1000.0
            kernel_params["peer_voxel_data_age_budget_ms"] = _PEER_BOUND_S * 1000.0
    if scene_peers and not kernel_params.get("peer_voxel_enabled"):
        from openral_core.exceptions import ROSConfigError

        raise ROSConfigError(
            "this robot shares its scene with other robots "
            f"({', '.join(p.name for p in scene_peers)}) but its kernel has no world-voxel "
            "check, so it could not check its moves against them (ADR-0137). Enable the octomap "
            "leg and its kernel check for every robot of a several-robot scene."
        )

    kernel_params = {**kernel_params, **_collision_scale_params()}
    # ADR-0121: a provider takes over the moved in-tree rules (never both at once).
    kernel_params = _hand_rules_to_provider(kernel_params)

    # Run identity for the dashboard's Identity card. These
    # ride as OTLP resource attributes on every node so run mode / id /
    # git sha populate regardless of which span family the operator is
    # looking at.
    otel_env: dict[str, str] = {
        "OTEL_RESOURCE_ATTRIBUTES": _run_resource_attrs(hal_mode, unit_identity),
    }
    # The on-robot compliance log (issue #469): always on for real hardware (the machine
    # keeps its own evidence, network or not), opt-in for sim via $OPENRAL_COMPLIANCE_DIR.
    from openral_observability.compliance_log import COMPLIANCE_DIR_ENV, default_compliance_dir

    if hal_mode == "real" or os.environ.get(COMPLIANCE_DIR_ENV):
        otel_env[COMPLIANCE_DIR_ENV] = str(default_compliance_dir())
    # ``--no-dashboard`` is a true headless mode: don't forward an OTLP
    # endpoint nobody is listening on. ``openral_observability._sdk``
    # treats an absent ``OTEL_EXPORTER_OTLP_ENDPOINT`` as a no-op and
    # skips installing the BatchSpanProcessor / PeriodicExportingMetricReader
    # / BatchLogRecordProcessor — so SIGINT teardown is near-instant.
    # When the dashboard IS running (default), point every node at it on
    # ``dashboard_port`` over OTLP/HTTP-protobuf. Without this guard
    # ``--no-dashboard`` left every node blocked for ~30s on connection
    # retries to a port nothing was listening on, stalling every
    # headless caller (CI runs, audit tools, batch scripts).
    from openral_observability.otlp import (
        clear_text_to_others,
        credential_variables,
        without_password,
        without_user,
    )

    no_credentials = dict.fromkeys(credential_variables(), "")
    kernel_env = dict(otel_env)
    if enable_dashboard:
        otel_env["OTEL_EXPORTER_OTLP_ENDPOINT"] = f"http://127.0.0.1:{dashboard_port}"
        otel_env["OTEL_EXPORTER_OTLP_PROTOCOL"] = "http/protobuf"
        # A token is for the collector that was set, not for the dashboard. The launch can
        # only add variables; the exporters take an empty one for none.
        otel_env |= no_credentials
        kernel_env = dict(otel_env)
    else:
        # The kernel posts to this over HTTP, or to localhost if it is not set.
        collector = os.environ.get("OTEL_EXPORTER_OTLP_ENDPOINT", "")
        if clear_text_to_others(collector, "traces", "http/protobuf"):
            kernel_env |= no_credentials
            has_user = without_user(collector) != collector
            if has_user:
                kernel_env["OTEL_EXPORTER_OTLP_ENDPOINT"] = without_user(collector)
            if has_user or any(name.endswith("_HEADERS") for name in no_credentials):
                structlog.get_logger("deploy_e2e").warning(
                    "telemetry.headers_withheld",
                    node="openral_safety_kernel",
                    endpoint=without_password(collector) or "not set",
                    hint="set OTEL_EXPORTER_OTLP_ENDPOINT to an https:// address",
                )
    reasoner_env = {**otel_env, "OPENRAL_REASONER_MODEL": reasoner_model}
    max_tokens = os.environ.get("OPENRAL_REASONER_MAX_TOKENS")
    if max_tokens or reasoner_model in {"gpt-5.5", "gpt-5.6"}:
        reasoner_env["OPENRAL_REASONER_MAX_TOKENS"] = max_tokens or "16384"
    if reasoner_endpoint:
        reasoner_env["OPENRAL_REASONER_ENDPOINT"] = reasoner_endpoint

    # ADR-0129 — this deploy's resolved toggles (never "auto") for the robot manifest:
    # the launch writes one for the dashboard (so a deploy without the reasoner has one),
    # and the reasoner re-emits it on every registry change when it runs.
    manifest_runtime = DeployRuntime(
        enable_reasoner=enable_reasoner,
        enable_slam=enable_slam,
        enable_octomap=enable_octomap,
        enable_reward_monitor=enable_reward_monitor,
        enable_object_detector=enable_object_detector,
        operator_jog_enabled=operator_jog_enabled,
    )
    dashboard_cmd = [
        _RAL_EXECUTABLE,
        "dashboard",
        "--port",
        dashboard_port,
        "--bridge-port",
        foxglove_port,
    ]
    if enable_dashboard:
        dashboard_cmd += [
            "--manifest",
            _write_robot_manifest(
                description,
                manifest_runtime,
                bridge_on=enable_foxglove,
                unit_serial=unit_identity.serial,
            ),
        ]
    if world_pose is not None:
        from openral_core.geometry import quat_xyzw_to_yaw

        dashboard_cmd += [
            "--world-pose",
            f"{world_pose.xyz[0]!r},{world_pose.xyz[1]!r},"
            f"{quat_xyzw_to_yaw(*world_pose.quat_xyzw)!r}",
        ]
    dashboard = ExecuteProcess(
        cmd=dashboard_cmd,
        name="openral_dashboard",
        output="screen",
        # Off is said: unset, `openral dashboard` takes the keys of a secured robot that has the
        # same domain, and then does not reach this one. So is the domain: unset is 0 to these
        # nodes and the simulation's to an `openral` command, whose E-STOP would reach nobody.
        additional_env={
            **(enclave_env(OPERATOR_ENCLAVE) or {"ROS_SECURITY_ENABLE": "false"}),
            "ROS_DOMAIN_ID": os.environ.get("ROS_DOMAIN_ID", "").strip() or "0",
        },
    )

    safety_kernel = LifecycleNode(
        package="openral_safety_kernel",
        executable="safety_kernel_node",
        name="openral_safety_kernel",
        namespace="",
        parameters=[kernel_params],
        # The kernel folds measured state by `collision_joint_names` (the manifest's
        # names). A real ros2_control arm's global /joint_states is the broadcaster's,
        # spelled the vendor way (OpenArm: `openarm_left_joint1` for `left_joint1`), so
        # no name matched, the measured state never filled, and every slot row was
        # refused `state_unavailable`. Read the stream the runner acts on instead: the
        # HAL's manifest-named `~/joint_states` (or the scene's override).
        remappings=(
            [("/joint_states", runtime_joint_states_topic)] if runtime_joint_states_topic else []
        ),
        additional_env={
            **kernel_env,
            **enclave_env(KERNEL_ENCLAVE),
            ROBOT_HAL_ENV: hal_node_name,
        },
        output="screen",
    )

    # -- Defense-in-depth E-stop sources (CLAUDE.md section 3 "Safety") -------
    # Three nodes, each its own process, each an independent producer of
    # /openral/estop, so a crash in the in-band path (openral_safety, the C++
    # kernel, the runner) cannot leave motors energised. Both hal_modes get all
    # three: a sim graph is where the wiring is exercised before a real arm.
    deadman_watchdog = LifecycleNode(
        package="openral_safety_watchdog",
        executable="deadman_watchdog_node.py",
        name="openral_deadman_watchdog",
        namespace="",
        parameters=[
            {
                # The runner's own action-status topic, NOT an advisory task
                # string: a dead runner cannot publish a terminal status, so
                # the window stays open and the silence still fires. The
                # advisory /openral/reward/active_task has two publishers, and
                # the reasoner's dispatch watchdog clears it exactly when the
                # runner dies — which would silence this node's headline case.
                "arm_status_topic": _EXECUTE_RSKILL_STATUS_TOPIC,
                # One that dies while the deploy runs stops the robot.
                "stop_sources": ",".join(
                    [
                        "openral_human_estop_forwarder",
                        *(["openral_hardware_estop"] if hardware_estop_device else []),
                    ]
                ),
                # Gap between two consecutive chunks is one VLA inference, not
                # the node's 0.2 s standalone default. Reuses the horizon the
                # actuation path already applies to this stream
                # (action_applied_timeout_s). Conservative first value;
                # tightening it toward the chunk cadence is a safety-WG call
                # backed by measured per-policy gaps.
                "safe_action_deadline_s": _deploy_mode(hal_mode).safe_action_deadline_s,
                # Bound on goal-accepted -> first chunk, covering a cold policy
                # load. Unbounded, a runner that dies before its first chunk
                # holds the window open and is never braked.
                "first_chunk_deadline_s": _FIRST_CHUNK_DEADLINE_S,
                # For the HZ-0096-1 staleness check on /openral/safety_status.
                # The deadlines themselves stay on wall time: a watchdog must
                # measure real elapsed time, and sim time can pause.
                "use_sim_time": use_sim_time,
            }
        ],
        additional_env=otel_env,
        output="screen",
    )
    # Pendant bridge. ``hardware_estop_device`` is empty by default; the node
    # then refuses to configure and stays UNCONFIGURED (see
    # HardwareEstopNode._resolve_read_source). It is still spawned so the
    # refusal is visible on every deploy and ``ros2 lifecycle get`` tells the
    # truth. This repo ships no pendant driver, so a declared device also needs
    # a vendor subclass.
    hardware_estop = LifecycleNode(
        package="openral_safety_watchdog",
        executable="hardware_estop_node.py",
        name="openral_hardware_estop",
        namespace="",
        parameters=[{"device": hardware_estop_device, "use_sim_time": use_sim_time}],
        additional_env=otel_env,
        output="screen",
    )
    # channel_label stays at the node's "unknown_human_channel" default: no
    # in-repo node publishes /openral/human_estop (the dashboard stop button
    # publishes /openral/estop directly), so naming a channel would assert a
    # producer that does not exist. Brought up anyway so an external adapter
    # can attach to a running graph.
    human_estop_forwarder = LifecycleNode(
        package="openral_human_estop",
        executable="forwarder_node.py",
        name="openral_human_estop_forwarder",
        namespace="",
        parameters=[{"use_sim_time": use_sim_time}],
        additional_env=otel_env,
        output="screen",
    )
    # Compliance recorder (issue #467): the failure bus and safety-status latches as
    # typed compliance records over OTLP. Listens only, so it is not on the actuation
    # path and does not gate the graph.
    compliance_recorder = LifecycleNode(
        package="openral_compliance",
        executable="recorder_node.py",
        name="openral_compliance_recorder",
        namespace="",
        parameters=[
            {
                "run_mode": "hardware" if hal_mode == "real" else "sim",
                # Real hardware: deactivating the recorder stops the machine (Entry 070).
                "stop_when_inactive": hal_mode == "real",
                "use_sim_time": use_sim_time,
            }
        ],
        additional_env=otel_env,
        output="screen",
    )
    # Lifecycle peer node ids the Reasoner should surface to the LLM via
    # `LifecycleTransitionTool`: slam_toolbox, the detector + its locators, and the
    # estimated-depth provider, each under its own enable flag.
    lifecycle_peer_node_ids: list[str] = []
    # GPU peers the reasoner AUTO-deactivates before a VLA dispatch
    # and reactivates after (distinct from the LLM-facing palette peers above).
    vram_lifecycle_peers: list[str] = []
    if enable_slam:
        lifecycle_peer_node_ids.append("openral_slam_toolbox")
    if enable_object_detector:
        # Expose the detector as a lifecycle peer so the reasoner can
        # DEACTIVATE it (freeing the detector's VRAM) before dispatching a
        # co-resident grab policy on a memory-constrained GPU.
        # …and AUTO-free it: the reasoner deactivates the detector before each
        # execute_rskill and reactivates it on completion, so an 8 GB card does
        # not OOM with the detector (~1.3 GB) co-resident with the VLA (~4.5 GB).
        # Folded into the resident locator (``sam3.merge_detector``), there is no
        # such node: the continuous leg shares the locator's model and stays up.
        if not sam3.merge_detector:
            lifecycle_peer_node_ids.append("openral_ros_image_detector")
            vram_lifecycle_peers.append("openral_ros_image_detector")
        # Each on-demand locator is its own lifecycle node, so it is an
        # independent LLM-facing peer (toggle) and VRAM peer (evict before a VLA;
        # LocateAnything is 5 GB so this matters on an 8 GB card).
        for _spec in locator_specs:
            lifecycle_peer_node_ids.append(_spec["node"])
        vram_lifecycle_peers.extend(_vram_locator_peers(locator_specs, object_tracking))
    if estimated_depth_camera:
        # The LLM may pause / resume the estimated world-collision cloud. Fail-safe: with the
        # provider INACTIVE no cloud reaches octomap, the octree ages past max_octree_age_s,
        # the voxel bridge stops republishing /openral/world_voxels and the kernel's
        # world_voxel_deadline_ms stops motion until it is reactivated (with
        # enable_octomap_kernel_check; without it, only the perception map goes stale).
        # NOT a VRAM peer: the model lives in the sidecar process, which keeps its weights
        # resident whatever the provider's state, so deactivating frees no VRAM.
        lifecycle_peer_node_ids.append(_ESTIMATED_DEPTH_PROVIDER)
    # ``lifecycle_peer_node_ids`` is omitted when empty: launch_ros's
    # evaluate_parameter_dict normalises a Python list to a typed array and
    # an EMPTY list collapses to ``()``, which ensure_argument_type rejects
    # ("got '()' of type tuple"). The list is empty whenever no opt-in peer
    # service (slam_toolbox) is enabled — e.g. every panda_mobile boot — so
    # passing it unconditionally crashed the whole launch before any node
    # started. The reasoner declares its own ``[]`` default, so omitting the
    # param is equivalent to "no peers".
    from openral_hal.mobile_base_bridge import base_motion_refusal

    # A real base moves only on a twist the safety kernel checked.
    base_motion_refused = base_motion_refusal(
        description, hal_mode=hal_mode, enable_nav2=enable_nav2
    )
    reasoner_params: dict[str, object] = {
        "robot_yaml": robot_yaml,
        "rskill_search_paths": [_RSKILLS_DIR],
        # Tell the reasoner which deploy path it is on so its
        # action-mode palette gate matches the HAL this launch brings up.
        "hal_mode": hal_mode,
        "base_motion_refusal": base_motion_refused,
        # A grounded grasp object's / place surface's search box is padded by one cell of the
        # map the producer searches: this launch's octree resolution, the same value
        # octomap_server gets.
        "grasp_target_voxel_m": _octomap_resolution(hal_mode),
        # The graph's clock, as every other node: its goal budgets and record ages are
        # measured against the runner's and the world state's (sim time in a sim).
        "use_sim_time": use_sim_time,
    }
    # ADR-0129 — the robot manifest the reasoner emits to the dashboard: the same
    # resolved toggles, whether the 3D bridge runs, and the unit's serial.
    reasoner_params["manifest_runtime_json"] = manifest_runtime.model_dump_json(exclude_none=True)
    reasoner_params["manifest_bridge_on"] = enable_foxglove
    reasoner_params["manifest_unit_serial"] = unit_identity.serial or ""
    reasoner_params["start_record_file"] = LaunchConfiguration("start_record_file").perform(context)
    if lifecycle_peer_node_ids:
        reasoner_params["lifecycle_peer_node_ids"] = lifecycle_peer_node_ids
    # Same empty-list-omission rule as lifecycle_peer_node_ids
    # (launch_ros rejects an empty typed array); the reasoner defaults to [].
    if vram_lifecycle_peers:
        reasoner_params["vram_lifecycle_peers"] = vram_lifecycle_peers
    # The policy the runner preloads is resident before the reasoner's first dispatch. A
    # runner that unloads its policy after every goal holds none between goals: the
    # reasoner then assumes no residency and every dispatch meets the free-VRAM probe.
    runner_releases = (
        LaunchConfiguration("release_rskill_after_goal").perform(context).lower() == "true"
    )
    if runner_releases:
        reasoner_params["runner_releases_rskill"] = True
    elif preload_rskill_id:
        reasoner_params["preloaded_rskill_id"] = preload_rskill_id
    # Same empty-array rule; the reasoner refuses these at dispatch (#475).
    if vram_refused_rskill_ids:
        reasoner_params["vram_refused_rskill_ids"] = [r.strip() for r in vram_refused_rskill_ids]
    # Preload a persisted scene graph as the reasoner's read-only
    # spatial-memory query backend when a path is provided.
    if spatial_memory_path:
        reasoner_params["spatial_memory_path"] = spatial_memory_path
    # Load the self-maintained MEMORY.md (read path) and enable the
    # memory_write / memory_search tools when a bundle path is provided.
    if memory_md_path:
        reasoner_params["memory_md_path"] = memory_md_path
    # Accumulate the durable scene graph live from the object-detection
    # producer's WorldState.detected_objects (auto-creates an empty backend when
    # no path is preloaded).
    reasoner_params["spatial_memory_ingest"] = spatial_memory_ingest
    # The cell's named navigation goals (ADR-0133), seeded as spatial-memory places.
    if nav_goals_json:
        reasoner_params["nav_goals_json"] = nav_goals_json
    if reasoner_notes:  # the scene's standing instructions (DeployScene.reasoner_notes)
        reasoner_params["reasoner_notes"] = reasoner_notes
    if operator_reply_timeout_s is not None:  # DeployRuntime.operator_reply_timeout_s
        reasoner_params["operator_reply_timeout_s"] = float(operator_reply_timeout_s)
    reasoner_params["object_tracking"] = object_tracking
    # The deployment's declared grasping hand: a grasp_target naming no contact_links takes it,
    # so the reasoner never guesses which hand a learned policy grasps with (empty arrays are
    # rejected by launch_ros; the reasoner defaults to none).
    grasp_links = _declared_grasp_contact_links(grasp_declaration_json)
    if grasp_links:
        reasoner_params["grasp_contact_links"] = grasp_links
    # Offer the read-only locate_in_view tool to the LLM only when an on-demand
    # locator (``--object-detector-locator``) is actually in the graph.
    # ``detector_node_wiring`` (detector_factory.py) makes the two detector
    # modes mutually exclusive at the node: a continuous detector
    # (``--object-detector``; the always-on RT-DETR/omdet background producer
    # feeding WorldState) runs with ``serve_on_demand=False`` and never
    # constructs the LocateInView service at all — it streams
    # ``/openral/perception/objects`` and nothing else, on any path, under any
    # alias. Only ``on_demand`` mode (an ``--object-detector-locator`` entry)
    # sets ``serve_on_demand=True`` and advertises
    # /openral/perception/<alias>/locate_in_view.
    #
    # This composite used to be `enable_object_detector or bool(locator_specs)`
    # on the false claim (this comment, pre-fix) that both modes served the
    # service. `--object-detector` alone surfaced the tool to the LLM with no
    # backing service and no `default_on_demand_detector` to route to:
    # reproduced live (openral deploy sim --config scenes/deploy/libero_pnp.yaml
    # --object-detector --initial-task "..."), the reasoner correctly called
    # locate_in_view per its own system prompt, got
    # "/openral/perception/default/locate_in_view not on graph; skipping" on
    # every tick, and the mission stalled — a phantom capability, not a live
    # one. A lean ``--no-object-detector`` deploy with a locator still grounds
    # fine; only the composite with the continuous leg was ever wrong.
    reasoner_params["detector_available"] = bool(locator_specs)
    # Offer the read-only query_task_progress tool only when a reward
    # monitor is co-active (otherwise the tool would dispatch to a dead service).
    reasoner_params["task_progress_available"] = enable_reward_monitor
    # Offer the read-only query_scene tool only when the scene VLM is co-active
    # (otherwise the tool would dispatch to a dead service). The reasoner's own
    # default is False, so a deploy without this leg never sees the tool.
    reasoner_params["scene_query_available"] = enable_scene_vlm
    # Give the reasoner the SAME reward-model manifest the
    # monitor loads (incl. the robometer default when the arg is empty — mirrors
    # the monitor's resolution below) so it reads the active RewardContract
    # calibration (three-tier band edges + default patience) instead of the
    # module-level system defaults.
    if enable_reward_monitor:
        reasoner_params["reward_manifest_path"] = reward_monitor_manifest or str(
            pathlib.Path(_RSKILLS_DIR) / "robometer-4b" / "rskill.yaml"
        )
    # The default on-demand locator the reasoner routes to when a
    # locate_in_view call leaves ``detector`` empty (the first locator brought up).
    if locator_specs:
        reasoner_params["default_on_demand_detector"] = locator_specs[0]["alias"]
    # The completion-camera topic is raw (bottom-up for LIBERO/MuJoCo);
    # mirror OPENRAL_DASHBOARD_FLIP_180 so the VLM judges an upright frame (the topic
    # itself is not flipped — sim_sensor_bridge flips only the dashboard thumbnail).
    # The node's own default names a ``top`` camera that most robots do not declare; derive
    # the view from the cameras that actually publish on this deploy (same rule as the
    # detector) so the VLM completion check gets frames on every robot — on a real cell that
    # means a bound camera. Empty disables the subscription when there is none.
    _completion_camera = _primary_rgb_camera(publishing)
    reasoner_params["completion_camera_topic"] = (
        camera_topic(_completion_camera) if _completion_camera else ""
    )
    # No scene VLM, but a camera: the reasoner's own model answers query_scene on it.
    if not enable_scene_vlm and _completion_camera:
        reasoner_params["scene_query_available"] = True
        reasoner_params["query_scene_by_reasoner"] = True
    reasoner_params["completion_camera_flip_180"] = os.environ.get(
        "OPENRAL_DASHBOARD_FLIP_180", ""
    ) not in ("", "0", "false", "False")
    reasoner = LifecycleNode(
        package="openral_reasoner_ros",
        executable="reasoner_node.py",
        name="openral_reasoner",
        namespace="",
        parameters=[reasoner_params],
        additional_env=reasoner_env,
        output="screen",
    )
    prompt_router = LifecycleNode(
        package="openral_prompt_router",
        executable="prompt_router_node.py",
        name="openral_prompt_router",
        namespace="",
        parameters=[{"startup_prompt": initial_task_prompt}],
        additional_env=otel_env,
        output="screen",
    )
    # The vision bridge reads the same voxel path the kernel checks, so its bounds derive from
    # this launch's single sources: a grid is usable no longer than the kernel's voxel
    # deadline, and a released payload is clear at the one release clearance the tracker and
    # kernel use (the tracking thresholds file, `release.clear_m`; it used to be derived here as
    # margin + one cell, 1.5 cm in sim against the others' 4 cm). The floor check below still
    # refuses a clearance under margin + one cell. First in the list, so `--hal` still wins.
    hal_derived_params: list[dict[str, float | str]] = (
        [
            {
                "vision_attachment_grid_max_age_s": world_voxel_deadline_s,
                "vision_attachment_release_clear_m": load_tracking_thresholds().release.clear_m,
                # The self-filter's output for the camera octomap maps: the grasp target
                # fit drops the robot's own points as the map does (empty: no filter).
                "vision_attachment_self_filtered_cloud_topic": _SELF_FILTERED_CLOUD_TOPIC
                if enable_octomap
                and _cloud_shows_the_robot(
                    hal_mode, scene_backend, estimated_depth=bool(estimated_depth_camera)
                )
                and has_collision_capsules
                else "",
            }
        ]
        if vision_attachment_enabled
        else []
    )
    # A real HAL checks that position-commanded joints follow their applied targets and
    # raises /openral/estop when one does not (drives not producing torque, a blocked
    # joint): `openral_hal._tracking_watch`. A params-file value may retune the window,
    # never turn the watch off on a real arm.
    if hal_mode == "real":
        if not hal_derived_params:
            hal_derived_params = [{}]
        hal_derived_params[0]["tracking_fault_window_s"] = 1.0
        file_window_s = hal_file_params.get("tracking_fault_window_s", 1.0)
        if not (
            isinstance(file_window_s, int | float)
            and not isinstance(file_window_s, bool)
            and 0 < file_window_s < float("inf")
        ):
            from openral_core.exceptions import ROSConfigError

            raise ROSConfigError(
                f"tracking_fault_window_s={file_window_s!r} in {hal_params_file}: a real HAL "
                "runs the tracking watch (openral_hal._tracking_watch); the window must be a "
                "positive finite number of seconds."
            )
    # Whatever the source (derived above, or a params-file value that wins over it), the
    # vision leg may never trust a grid the kernel would refuse as stale, nor drop a released
    # payload's record nearer than the kernel's margin plus one cell.
    if vision_attachment_enabled or hal_file_params.get("vision_attachment_enabled") is True:
        effective = {**(hal_derived_params[0] if hal_derived_params else {}), **hal_file_params}
        clear_floor_m = _world_voxel_margin_m(hal_mode) + _octomap_resolution(hal_mode)
        grid_max_age_s = effective.get("vision_attachment_grid_max_age_s")
        release_clear_m = effective.get("vision_attachment_release_clear_m")
        if isinstance(grid_max_age_s, int | float) and grid_max_age_s > world_voxel_deadline_s:
            from openral_core.exceptions import ROSConfigError

            raise ROSConfigError(
                f"vision_attachment_grid_max_age_s={grid_max_age_s} exceeds the kernel's "
                f"world_voxel_deadline_s={world_voxel_deadline_s}: the vision leg would vouch "
                "for a region from a grid the kernel itself refuses as stale."
            )
        if isinstance(release_clear_m, int | float) and release_clear_m < clear_floor_m - 1e-9:
            from openral_core.exceptions import ROSConfigError

            raise ROSConfigError(
                f"vision_attachment_release_clear_m={release_clear_m} is below the kernel's "
                f"world_voxel_margin_m + octomap resolution ({clear_floor_m}): a released "
                "payload's record would drop while the kernel still measures it inside its margin."
            )
    # The renamed, re-unit joint states robot_state_publisher reads (`_rsp_urdf_joint_map`).
    _rsp_map = _rsp_urdf_joint_map(description, robot_yaml, hal_mode)
    rsp_urdf_joint_names: list[str] = list(_rsp_map.names) if _rsp_map is not None else []
    rsp_urdf_joint_units: dict[str, list[float]] = (
        {"urdf_joint_scales": list(_rsp_map.scales), "urdf_joint_offsets": list(_rsp_map.offsets)}
        if _rsp_map is not None
        else {}
    )
    if _rsp_map is not None and _rsp_map.curves_param():
        # A curved gripper (`JointSpec.urdf_curve`, issue #533): /tf poses its finger
        # where the kernel and the sim do. Omitted otherwise (an empty list has no type).
        rsp_urdf_joint_units["urdf_joint_curves"] = _rsp_map.curves_param()
    hal = LifecycleNode(
        package=hal_package,
        executable=hal_executable,
        name=hal_node_name,
        namespace="",
        # Clock domain via the graph-wide flag. The HAL is the clock
        # authority — it stamps /scan, odom→base_link TF and joint_states.
        # Host-wall origin is unchanged; a simulation clock origin makes those
        # stamps sim-time, coherent with the HAL's /clock publisher.
        parameters=[
            *hal_derived_params,
            *(
                [{"urdf_joint_names": rsp_urdf_joint_names, **rsp_urdf_joint_units}]
                if rsp_urdf_joint_names
                else []
            ),
            hal_params_file,
            {
                # Keep the handoff target launch-owned even if the params file
                # contains a stale or overly broad target.
                "self_filter_period_target": (
                    "openral_robot_self_filter" if self_filter_period_from_hal else ""
                )
            },
            {"use_sim_time": use_sim_time},
            # The kernel's attached check, as configured above: the sim HAL arms its MuJoCo
            # attachment evidence only when the kernel will acknowledge it, and only with
            # attach/touch links the kernel's collision model resolves (it rejects, and never
            # acknowledges, a set naming any other link).
            {
                "attachment_kernel_checked": kernel_checks_attachments,
                "attachment_kernel_link_names": [
                    str(name)
                    for name in cast(
                        "list[object]", collision_params.get("collision_link_names", [])
                    )
                ]
                or ["*"],
            },
            # After the params file: with tracking on the tracker owns /openral/attachment_state
            # (two publishers on that latched topic would interleave revisions), so the HAL's
            # vision bridge runs only its grasp trigger (/openral/grasp_events): no legs, no
            # segmentation; an ATTACH holds the ack until the tracker's next revision.
            *(
                [{"vision_attachment_publish_attachment_state": False}]
                if object_tracking != "off"
                else []
            ),
        ],
        # The unit this launch resolved (scene `robot_unit`, else the inherited env), so a
        # sim HAL that renders the robot's cameras (the Isaac scene) places them at the
        # same per-unit mounts the TF and kernel above use.
        additional_env={
            **otel_env,
            **({ROBOT_UNIT_ENV: robot_unit} if (robot_unit := _robot_unit(scene_unit)) else {}),
            **enclave_env(HAL_ENCLAVE),
        },
        output="screen",
    )
    # Derive ``camera_names`` from the robot manifest's RGB sensors so the WorldState aggregator
    # subscribes to the topics the HAL actually publishes. Hard-coding
    # ``[top, left_wrist, right_wrist]`` broke panda_mobile / robocasa-kitchen: that robot
    # declares ``camera1/camera2/camera3`` (robocasa renders ``robot0_agentview_left_image``
    # etc., remapped to ``cameraN``), so WorldState subscribed to topics nothing publishes and
    # the rldx adapter's ``observation.images['camera1']`` lookup raised
    # ``ROSConfigError: rldx adapter expects observation.images['camera1']; got []``. A robot
    # declaring no RGB sensors (pure-base robots) subscribes to none — a guessed fallback name
    # would subscribe to a topic nothing publishes.
    rgb_camera_names = [s.name for s in description.sensors if s.modality == "rgb"]
    # Workcell-mounted cameras (DeployScene.sensors) publish on the same
    # `/openral/cameras/<name>/image` prefix via the real-deploy sensor
    # leg — WorldState must subscribe to them too, but only on `hal_mode:=real`:
    # in sim, SimSensorBridge renders the manifest's cameras only, so a
    # scene-only camera would be a subscription with no publisher (a stale
    # diagnostic forever).
    if deploy_config and hal_mode == "real":
        scene_rgb = [
            s.name for s in scene_sensors if s.modality == "rgb" and s.name not in rgb_camera_names
        ]
        rgb_camera_names = [*rgb_camera_names, *scene_rgb]

    # Cameras that will actually publish on a real deploy: a declared RGB sensor
    # only gets a reader (and therefore a topic) when it carries a
    # `deploy_binding`. A sim-only sensor (a MuJoCo render the manifest never
    # bound to hardware) has none — so on a real cell that slot has zero
    # publishers while the Foxglove bridge still advertises the channel (its
    # allowlist is the pattern `/openral/cameras/.*/image`), and the panel reads
    # "Image topic does not exist", indistinguishable from a broken camera. The
    # robot manifest fixes that by binding the slot to real hardware. The
    # Foxglove layout is generated from this list rather than a hardcoded
    # default, which cannot know the scene (see `_write_foxglove_layout`).
    # In sim the publishers are SimSensorBridge's renders of the manifest's RGB
    # sensors (deploy_binding or not) — exactly `rgb_camera_names`, which already
    # leaves out scene-only hardware cameras there.
    # On real, read the merged list: the manifest's bound cameras plus the
    # scene's bound workcell cameras (`merge_deploy_sensors` refuses a name clash).
    bound_rgb_camera_names = (
        [s.name for s in publishing if s.modality == "rgb"]
        if hal_mode == "real"
        else list(rgb_camera_names)
    )
    runtime = Node(
        package="openral_rskill_ros",
        executable="runtime_node",
        prefix=_cpuset_prefix("OPENRAL_RUNTIME_CPUSET"),
        parameters=[
            {
                "robot_yaml": robot_yaml,
                # `[""]` is the node's own "no cameras" default: launch_ros cannot
                # type an empty list and refuses it when the node starts.
                "camera_names": rgb_camera_names or [""],
                # World-state object-lift depth fallback: the same cloud octomap maps — the
                # scene-pinned driver cloud when there is one (a real ZED publishes on its
                # own topic, not the sim bridge's), else in sim the manifest depth
                # sensor's; "" (a real deploy with nothing pinned) disables the fallback.
                "object_depth_points_topic": deploy_cloud_topic(
                    description.sensors,
                    pinned=octomap_cloud_topic,
                    hal_mode=hal_mode,
                    estimated_camera=estimated_depth_camera,
                ),
                # The runner refuses every goal until it hears a live kernel, in sim too.
                "hal_mode": hal_mode,
                # `deadman_watchdog` above always runs: no Nav2 goal before it has heard of it.
                "needs_deadman": True,
                "graph_has_kernel": True,
                # Opt-in object-memory persistence (issue #636); "" = off.
                "object_memory_path": LaunchConfiguration("object_memory_path").perform(context),
                # 512 px RoboCasa renders can arrive at ~0.6 Hz wall time while
                # idle. Keep joint/EE diagnostics at 0.5 s, but give simulated
                # cameras enough room for one slow frame without stale flapping.
                "image_staleness_limit_s": 5.0 if hal_mode == "sim" else 0.5,
                # Joint state older than this aborts the blocking wait as a
                # perception fault. The node has no default. Real: the manifest's
                # safety.joint_state_staleness_limit_s (the HAL's window too), plus
                # two republish periods when the runner reads the HAL's
                # ~/joint_states; sim: the former node default (audit C F3).
                "joint_state_staleness_limit_s": _runner_joint_state_staleness_s(
                    description,
                    hal_mode,
                    republished=runtime_joint_states_topic == f"/{hal_node_name}/joint_states",
                ),
                # The runner's tick (and the recorder's fps): a sim scene's
                # backend_options.control_freq_hz, else 0 = the manifest's rate.
                "rate_hz": scene_rate_hz,
                # One grouped action may synchronously attach a payload, then
                # wait for a transparent depth frame + the next OctoMap raster
                # before acknowledging application. Real HALs keep the 5 s
                # transport watchdog; sim gets a bounded 8 s transaction.
                "action_applied_timeout_s": 8.0 if hal_mode == "sim" else 5.0,
                # An Isaac twin's arrival allowance for the starting pose (0 = manifest).
                "starting_pose_tolerance": _runner_starting_pose_tolerance(
                    description.name, hal_mode, scene_backend
                ),
                "gripper_convention": gripper_convention,
                "rskill_search_paths": [_RSKILLS_DIR],
                "approach_skill_id": approach_skill_id,
                # Load the scene's policy before any goal exists, so the
                # deadman watchdog's first-chunk window (armed on goal accept)
                # never has to cover a multi-minute cold load. Empty = the
                # first goal loads its own skill, as before.
                "preload_rskill_id": preload_rskill_id,
                "preload_rskill_revision": preload_rskill_revision,
                "preload_prompt": preload_prompt,
                # Applied by runtime_node to both composed nodes (world_state
                # ingest + the runner's joint-state cache); "" = /joint_states.
                "joint_states_topic": runtime_joint_states_topic,
                # A real HAL that cannot hold an unnamed joint: the runner completes the
                # row before the kernel checks it.
                "hold_unnamed_joints": hal_needs_whole_joint_rows(
                    description, mode="real" if hal_mode == "real" else "sim"
                ),
                # ADR-0097 — the scene's committed place-phase declaration for a
                # direct dispatch. Empty (every scene today) = no declaration, so
                # no place witness can arm and payload contact mid-carry stops.
                "place_declaration_json": place_declaration_json,
                # Grasp-phase sibling (real pick-and-place design §2.1).
                "grasp_declaration_json": grasp_declaration_json,
                # Issue #635: the scene's SuccessCondition s by prompt; "" = none.
                "success_conditions_json": success_conditions_json,
                # Issue #418: the scene task's standing ObjectQuery s; inert while the
                # runner's object_tracking is "off".
                "object_queries_json": object_queries_json,
                # The station's declared place zones: the goal-scope place declaration
                # names the one the prompt names (`zone:<name>`).
                "place_zones_json": place_zones_json,
                # A sim scene's carriers as robot links: the runner's MoveIt goals name
                # them as MoveIt's model does (a move home's allow_hand_contacts).
                "scene_links_json": json.dumps(
                    description.model_dump(
                        mode="json",
                        include={
                            "fixed_attachments",
                            "collision_geometry",
                            "allowed_collision_pairs",
                        },
                    )
                )
                if carrier_links
                else "",
                "object_tracking": object_tracking,
                # Station mode: the perception nodes the runner toggles per skill (empty on a
                # fixed base / tracking off; launch_ros refuses an empty list, hence [""]).
                "station_perception_nodes": station_nodes or [""],
                # ... and the tracker's station switch (empty = none: a fixed base).
                "station_perception_service": _STATION_PERCEPTION_SERVICE if station else "",
                # ... and the arms go to the manifest's arms_down_pose (if any) as each manipulation
                # goal ends, and are checked there before each drive.
                "home_arms": station,
                "base_motion_refusal": base_motion_refused,
                # Issue #418 step 1.4: the runner waits for its TARGET queries to ground
                # and, under grounding_required, refuses the goal. Checked present above
                # (`_object_tracking`) whenever tracking is on.
                "grounding_wait_s": (
                    float(LaunchConfiguration("grounding_wait_s").perform(context))
                    if object_tracking != "off"
                    else 0.0
                ),
                # ... and stops waiting in wall time before the deadman's first-chunk
                # deadline, leaving the policy its first chunk (a 60 s cap ended the wait at
                # 8.4 s of a 7x-slow sim, before the target grounded).
                "grounding_wait_wall_s": _FIRST_CHUNK_DEADLINE_S - _FIRST_CHUNK_MARGIN_S,
                "release_rskill_after_goal": LaunchConfiguration("release_rskill_after_goal")
                .perform(context)
                .lower()
                == "true",
                "grounding_required": LaunchConfiguration("grounding_required")
                .perform(context)
                .lower()
                in ("1", "true", "yes"),
                # Approach-armed grasp target (§2.2): a goal-scope declaration per
                # goal, only when the exemption is on AND the HAL's grasp-target
                # leg measures around an approaching hand.
                "grasp_approach_enabled": grasp_allowance_enabled
                and float(
                    cast("float", hal_file_params.get("vision_attachment_grasp_target_approach_m"))
                    or 0.0
                )
                > 0.0,
                # Place mirror (§2.3): a goal-scope place declaration per goal, when a
                # producer measures its region. Off: the HAL's place-target leg, which
                # attaches its measured region to that declaration and never declares on
                # its own (no goal, no allowance). `tracking` / `on`: that leg is not built;
                # the tracker measures the region (`TrackerSession.place_region`) and the
                # kernel applies its ADR-0097/0098 place allowance over it -- a NON-MONOTONE
                # relaxation (the region is the destination track's containing box),
                # SIM-ONLY (`deploy run` refuses tracking); Safety-WG review and a
                # hazard-log row are owed (#418). Spark A/B R388 (off: the banana dropped
                # on the table) vs R389 (on: the banana in the bowl). In `tracking` the
                # tracker's `place_region()` is declaration-only (the destination track's
                # box is never used), so this arms only with a declared place zone; with
                # none, the declaration carries no region and no allowance is granted.
                "place_approach_enabled": object_tracking != "off"
                or (
                    vision_attachment_enabled
                    and hal_file_params.get("vision_attachment_enabled") is True
                    and hal_file_params.get("vision_attachment_place_target_enabled") is True
                ),
                # Attach the WorldCloudBridge → dashboard world.pointcloud when a
                # voxel cloud exists: octomap's centers, or (mono visual SLAM)
                # nvblox's ESDF cloud so the card shows the vision-built voxels.
                # Dashboard-only (PNG + `world.pointcloud` span per cloud): with the
                # dashboard off it still cost the runner's executor a Python
                # deserialize of every octomap cloud, so it is gated on it.
                "enable_world_cloud_bridge": (enable_octomap or bool(slam_mono_camera))
                and enable_dashboard,
                "world_cloud_topic": (
                    "/openral_nvblox/static_esdf_pointcloud"
                    if (slam_mono_camera and not enable_octomap)
                    else ""
                ),
                # Credit the dashboard SLAM card to the node that builds /map:
                # nvblox on the visual backend (composed for mono RGBD always,
                # and for stereo when nav2 needs a cost map); empty keeps the
                # slam_toolbox default of the lidar backend.
                "slam_source_node": (
                    "openral_nvblox"
                    if (slam_backend == "visual" and (slam_mono_camera or enable_nav2))
                    else ""
                ),
                # The runtime node (WorldState aggregator +
                # the GStreamer/runner sensor readers + skill_runner) must share
                # the graph-wide clock domain. Under a simulation clock origin the HAL
                # stamps camera/state data on sim time; a wall-clock runtime
                # would see it as ~1.78e9 s stale and drop every frame at the
                # WorldState staleness gate. Default false keeps it wall-clock.
                "use_sim_time": use_sim_time,
                # When set, compose_runtime attaches the
                # DatasetRecorderBridge and records the session to this mcap.
                "dataset_out": dataset_out,
                "dataset_repo_id": dataset_repo_id,
                "dataset_license": dataset_license,
                # Real deploys — when set, the runtime opens the deploy
                # config's camera readers (sensor_leg.py) and publishes
                # them onto the WorldState image topics. Gated on hal_mode,
                # not on the arg: `deploy sim` forwards deploy_config too (for
                # the scene's boot timeout + sensor mounts), but a sim's
                # cameras come from the HAL bridge, never physical readers.
                "deploy_config": deploy_config if hal_mode == "real" else "",
                # The RESOLVED consumer flags, not the scene's raw (tri-state)
                # ones. The scene YAML may leave enable_object_detector /
                # enable_slam as None ("auto") and the deploy CLI resolves
                # those to on/off at launch time — but the runtime node
                # re-reads the original YAML, so without this forward it
                # would treat an auto-enabled detector/SLAM leg as OFF and
                # rate-cap + downscale the very cameras those nodes consume
                # (sensor_leg.apply_launch_overrides). These launch values
                # gate the actual detector/SLAM nodes above, so they are the
                # ground truth of which subscribers exist in this graph.
                "resolved_enable_object_detector": "true" if enable_object_detector else "false",
                "resolved_enable_slam": "true" if enable_slam else "false",
                "resolved_slam_stereo_cameras": slam_stereo_cameras,
                "resolved_slam_mono_camera": slam_mono_camera,
            }
        ],
        additional_env=otel_env,
        output="screen",
    )

    autostart: list[LaunchDescriptionEntity] = []
    # Nothing may drive the robot before everything that can stop it is ACTIVE: the kernel (without
    # it no command and no stop passes), the deadman, a declared pendant, and on a real robot the
    # human forwarder. Then the kernel must not be stopped (``_StartGate``). They wait for nothing
    # of the HAL's, and a reset needs no HAL, so this closes no circle.
    #
    # The poll-based path, not launch_ros's ``OnStateTransition``: that one hits the Jazzy race
    # documented for the HAL below and drops the ACTIVATE on slow first boots now and then.
    _kernel_autostart_path = str(_REPO_ROOT / "tools" / "lifecycle_autostart.py")
    from openral_hal.sim_bringup import hal_transition_timeout_s

    # HAL autostart goes through ``tools/lifecycle_autostart.py`` rather than
    # ``_autostart_lifecycle`` because launch_ros's ``lifecycle_event_manager`` race on Jazzy
    # (same one as slam_toolbox below) silently swallows ACTIVATE on robocasa-kitchen
    # first-boots: HAL's ``on_configure`` takes ~6 s (MuJoCo + robosuite import + env.reset),
    # and by the time the FSM publishes ``transition_event(inactive)``, the
    # ``OnStateTransition(goal_state="inactive")`` handler's ``EmitEvent(ChangeState=ACTIVATE)``
    # is dropped. End-state: HAL stuck in INACTIVE, no ``on_activate``, no /joint_states, no
    # /odom, no /openral/cameras/*/image publishers — Nav2 + dashboard cameras can't come up.
    # Mirrors the slam_toolbox workaround.
    hal_autostart = ExecuteProcess(
        cmd=[
            sys.executable,
            _kernel_autostart_path,
            "--node",
            f"/{hal_node_name}",
            "--target",
            "active",
            "--service-timeout-s",
            "60.0",
            # Derived from the scene, not fixed: a sidecar backend boots
            # inside ``on_configure`` and a measured cold Isaac Sim boot
            # runs past the old 300 s literal. See
            # ``openral_hal.sim_bringup.hal_transition_timeout_s``.
            "--transition-timeout-s",
            hal_transition_timeout_s(deploy_config),
            # An absent HAL must exit non-zero: a zero exit releases the Nav2 gate
            # (_after_hal_active), which needs an ACTIVE HAL and its odom TF.
            "--required",
        ],
        # On screen: why the HAL never reached ACTIVE (a transition that timed out, a
        # service that never appeared) is printed by the autostart, not the HAL.
        output="screen",
    )
    # What the gate starts. A vendor's ros2_control bringup, which powers the arms, joins it below.
    driver: list[LaunchDescriptionEntity] = [hal_autostart]
    # On a real robot the reset command needs the robot's id, to find its ROS domain.
    gate = _StartGate(
        driver, hal_node_name.removeprefix("openral_hal_") if hal_mode == "real" else ""
    )
    autostart.append(gate.opens())
    autostart += gate.node(
        safety_kernel, "openral_safety_kernel", "the safety kernel", transition_timeout_s=120.0
    )
    autostart += gate.node(
        deadman_watchdog,
        "openral_deadman_watchdog",
        "the deadman watchdog",
        transition_timeout_s=30.0,
    )
    no_deadman = (
        "This graph has no independent E-stop source, so it is shutting down instead "
        "of running unprotected (CLAUDE.md section 3)."
    )

    def _shutdown_on_exit(what: str, why: str, *, clean_exit_ok: bool) -> object:
        """OnProcessExit callback: an exit of ``what`` ends the graph.

        ``clean_exit_ok`` is for a one-shot helper, which is done when it returns 0. A
        node the graph needs has no clean exit while the graph runs: one SIGINT'd on its
        own returns 0 too, and nothing may keep moving without it.
        """

        def _on_exit(event: object, context: LaunchContext) -> list[LaunchDescriptionEntity]:
            returncode = getattr(event, "returncode", None)
            if (returncode == 0 and clean_exit_ok) or context.is_shutdown:
                return []
            return [
                LogInfo(msg=f"FATAL: {what} exited {returncode}. {why}"),
                Shutdown(reason=f"{what} exited {returncode}"),
            ]

        return _on_exit

    # The deadman must also STAY ALIVE: a watchdog that crashed or was stopped at t+60 s left
    # the graph running unprotected and silent.
    autostart.append(
        RegisterEventHandler(
            OnProcessExit(
                target_action=deadman_watchdog,
                on_exit=_shutdown_on_exit(
                    "the deadman watchdog node", no_deadman, clean_exit_ok=False
                ),
            )
        )
    )
    # The human forwarder. While the deploy runs the deadman stops the robot when it dies.
    autostart.append(
        gate.stop_source(human_estop_forwarder, "openral_human_estop_forwarder", deadman_watchdog)
    )
    if hal_mode == "real":
        autostart += gate.node(
            human_estop_forwarder,
            "openral_human_estop_forwarder",
            "the human E-stop forwarder",
            transition_timeout_s=30.0,
        )
    else:
        forwarder_autostart = _poll_autostart("openral_human_estop_forwarder", 30.0, required=True)

        said_missing: list[bool] = []

        def _no_forwarder(event: Any, context: LaunchContext) -> None:
            # Its autostart failed, or it was up and is gone before the deadman watches it.
            if event.action is forwarder_autostart:
                missing = event.returncode != 0
            else:
                missing = not gate.is_open
            if missing and not said_missing and not context.is_shutdown:
                said_missing.append(True)
                structlog.get_logger("deploy_e2e").error(
                    "deploy.human_estop_forwarder_missing",
                    effect="presses on /openral/human_estop do nothing; a real robot would not "
                    "start. If it was up before, the deadman watchdog may stop the simulated robot "
                    "for it, again after each reset, until the deploy is restarted",
                )

        autostart += [
            forwarder_autostart,
            *(
                RegisterEventHandler(OnProcessExit(target_action=p, on_exit=_no_forwarder))
                for p in (forwarder_autostart, human_estop_forwarder)
            ),
        ]
    # The compliance recorder (issue #467/#468). On real hardware it is REQUIRED, like the
    # deadman: a machine whose recorder cannot arm, or dies, keeps no evidence of its stops
    # and resets and cannot latch when its log fails, so the graph refuses to run without it
    # (hazard-log Entry 070). In sim it is autostarted but not gated.
    recorder_required = hal_mode == "real"
    recorder_autostart = ExecuteProcess(
        cmd=[
            sys.executable,
            _kernel_autostart_path,
            "--node",
            "/openral_compliance_recorder",
            "--target",
            "active",
            *(["--required"] if recorder_required else []),
            "--service-timeout-s",
            "60.0",
            "--transition-timeout-s",
            "30.0",
        ],
        output="log",
    )
    autostart.append(recorder_autostart)
    if recorder_required:
        no_recorder = (
            "A real deploy without its compliance recorder keeps no evidence of its stops and "
            "resets, so it is shutting down (hazard-log Entry 070)."
        )
        autostart.append(
            RegisterEventHandler(
                OnProcessExit(
                    target_action=recorder_autostart,
                    on_exit=_shutdown_on_exit(
                        "the compliance recorder autostart", no_recorder, clean_exit_ok=True
                    ),
                )
            )
        )
        autostart.append(
            RegisterEventHandler(
                OnProcessExit(
                    target_action=compliance_recorder,
                    on_exit=_shutdown_on_exit(
                        "the compliance recorder node", no_recorder, clean_exit_ok=False
                    ),
                )
            )
        )
    # The pendant is only autostarted when a device is actually declared.
    # Driving it otherwise produces an expected configure FAILURE on every
    # deploy, and that routine traceback is exactly the noise a REAL E-stop
    # source failure would hide behind.
    if hardware_estop_device:
        autostart += gate.node(
            hardware_estop,
            "openral_hardware_estop",
            "the declared hardware E-stop",
            transition_timeout_s=30.0,
        )
        autostart.append(
            gate.stop_source(hardware_estop, "openral_hardware_estop", deadman_watchdog)
        )

    # Reasoner AND prompt_router both use the robust script-based autostart
    # (tools/lifecycle_autostart.py), not _autostart_lifecycle's launch_ros
    # event handlers — same Jazzy race as HAL/slam_toolbox below. Under a
    # heavy graph (reward monitor + critic loading concurrently with the
    # reasoner's configure) the OnStateTransition(configuring → inactive)
    # handler can miss the transition_event, silently dropping ACTIVATE so
    # the node sits in INACTIVE forever (launch_ros logs "Abandoning wait
    # for /<node>/change_state"; the deploy never reaches the tick loop /
    # the startup prompt never publishes). The script polls the node's
    # state and drives CONFIGURE→ACTIVATE with a generous timeout, immune
    # to the race. Neither node is ever runtime-deactivated, so a one-shot
    # drive to active is behaviour-preserving — same as the HAL block below.
    #
    # prompt_router was on the racy path until a live `--object-detector`
    # deploy (heavier graph than the reasoner-only case the race was first
    # caught on) reproduced it: the reasoner reached ACTIVE via its poll
    # script, but prompt_router's OnStateTransition handler silently missed
    # its own transition_event and stuck in INACTIVE, so `--initial-task`
    # was accepted by the CLI, threaded through `initial_task_prompt`, and
    # then never published — the reasoner ticked at 0.2 Hz with an empty
    # mission and no diagnostic anywhere named the stall.
    _reasoner_autostart_path = str(_REPO_ROOT / "tools" / "lifecycle_autostart.py")
    if enable_reasoner:
        autostart.append(
            ExecuteProcess(
                cmd=[
                    sys.executable,
                    _reasoner_autostart_path,
                    "--node",
                    "/openral_reasoner",
                    "--target",
                    "active",
                    "--service-timeout-s",
                    "60.0",
                    "--transition-timeout-s",
                    "300.0",
                ],
                output="log",
            )
        )
        autostart.append(
            ExecuteProcess(
                cmd=[
                    sys.executable,
                    _reasoner_autostart_path,
                    "--node",
                    "/openral_prompt_router",
                    "--target",
                    "active",
                    "--service-timeout-s",
                    "60.0",
                    "--transition-timeout-s",
                    "120.0",
                ],
                output="log",
            )
        )
    if hal_mode == "sim":
        # A sim HAL that never reaches ACTIVE (its configure refused, e.g. the Isaac
        # reset-hold guard refusing a robot jammed at spawn), or whose node dies, ends the
        # graph: left up, it ran half-started with the error only in its log, and a fleet
        # launcher saw nothing wrong. Sim only: on a real robot the vendor bringup in this
        # graph may be holding the arm, and ending it is a Safety-WG decision.
        no_robot = "This graph has no robot to command, so it is shutting down."

        def _end_graph(
            context: LaunchContext, what: str, returncode: object, why: str
        ) -> list[LaunchDescriptionEntity]:
            """End the graph because ``what`` exited, with exit code 1.

            Raises, so launch logs the FATAL line at ERROR, shuts every process down and exits 1
            (a ``Shutdown`` action exits 0, and a fleet launcher or script reading the exit code
            saw a clean run). The E-stop and recorder gates above keep their ``Shutdown``.
            Nothing once the graph is already shutting down: a process that shutdown stopped is
            not its cause.
            """
            if context.is_shutdown:
                return []
            raise RuntimeError(f"FATAL: {what} exited {returncode}. {why}")

        autostart.append(
            RegisterEventHandler(
                OnProcessExit(
                    target_action=hal_autostart,
                    on_exit=lambda event, context: (
                        []
                        if event.returncode == 0
                        else _end_graph(
                            context,
                            "the HAL autostart",
                            event.returncode,
                            "The HAL never reached ACTIVE (the autostart's and the HAL's "
                            f"errors are above). {no_robot}",
                        )
                    ),
                )
            )
        )
        autostart.append(
            RegisterEventHandler(
                OnProcessExit(
                    target_action=hal,
                    on_exit=lambda event, context: _end_graph(
                        context, "the HAL node", event.returncode, no_robot
                    ),
                )
            )
        )
    else:

        def _hal_died(event: Any, context: LaunchContext) -> list[LaunchDescriptionEntity]:
            if context.is_shutdown or gate.is_open:
                return []  # the vendor's driver may be holding the arm
            raise RuntimeError(
                f"FATAL: the HAL node (/{hal_node_name}) exited {event.returncode} before the "
                "robot's driver was started. Without it no reset can free the robot, and the "
                "driver would power the arms for nothing. Its own error is above."
            )

        autostart.append(RegisterEventHandler(OnProcessExit(target_action=hal, on_exit=_hal_died)))

    # robot_state_publisher: when robot.yaml carries an ``assets.urdf`` ref, launch
    # ``robot_state_publisher`` so the per-link arm + sensor TF chain lands on ``/tf``
    # (consumed by the ``openral_state_adapter`` registry at step time; also by
    # Nav2 / MoveIt / RViz when present). The ref is either:
    #
    # * ``file:<relpath>`` (vendored URDF, resolved against the manifest dir then repo root) or
    #   ``rd:<module>`` (pulled from the ``robot_descriptions`` package, no large file checked
    #   in-tree);
    # * ``ros2://robot_description`` — declared by the detection assembler when the robot
    #   publishes its own URDF on ``/robot_description``. ``resolve_asset`` returns ``None`` for
    #   it, so RSP is skipped (the URDF is already on the bus).
    extra_nodes: list[LaunchDescriptionEntity] = []
    # A robot of a scene with several robots: its map's place in the shared world, so a
    # consumer holding every robot's TF (the fleet console) draws them in one frame.
    if world_pose is not None:
        extra_nodes.append(_world_map_tf_node(world_pose, description.map_frame))

    # Vendor ros2_control bringup, on the real path only — see
    # ``_build_real_bringup_include``. This is what keeps ``deploy run`` a
    # single graph with a single /joint_states publisher.
    vendor_owns_robot_description = False
    if hal_mode == "real":

        def _as_the_hal(side: list[LaunchDescriptionEntity]) -> list[LaunchDescriptionEntity]:
            # Under SROS2 the vendor stack joins as the HAL (ADR-0130): its broadcaster
            # publishes /joint_states and its spawners call /controller_manager/*. The
            # scope covers what starts while the include is visited; a bringup that
            # defers a process must pin ROS_SECURITY_ENCLAVE_OVERRIDE on it itself
            # (openral_hal_unitree's switch_controllers step does).
            # Without SROS2 the includes go in unwrapped, exactly as before.
            if side and (hal_env := enclave_env(HAL_ENCLAVE)):
                set_env = [SetEnvironmentVariable(name, value) for name, value in hal_env.items()]
                return [GroupAction([*set_env, *side], scoped=True)]
            return side

        # Vendor sensor drivers the scene declares (a ZED wrapper, a RealSense
        # node…). Real path only: on the sim path cameras are rendered, not
        # driven. These publish the topics the scene's `ros2_*` sensor bindings
        # read, so they go up with the graph.
        if scene_drivers:
            extra_nodes += _as_the_hal(list(_build_driver_includes(scene_drivers, deploy_config)))
        # The vendor's driver powers the arms, so the gate starts it, just before the HAL.
        # Built here, so that a missing package is refused before anything runs.
        real_bringup = _build_real_bringup_include(description.hal.real_bringup)
        if real_bringup is not None:
            driver[:0] = _as_the_hal([real_bringup])
            vendor_owns_robot_description = True

    robot_description_xml: str | None = None
    robot_mesh_packages: dict[str, pathlib.Path] = {}
    urdf_asset = description.assets.urdf
    if urdf_asset is not None:
        urdf_path = _resolve_urdf_path(urdf_asset.ref, pathlib.Path(robot_yaml).parent)
        if urdf_path is not None:
            with open(urdf_path, encoding="utf-8") as fh:
                robot_description_xml, robot_mesh_packages = _robot_mesh_package(
                    _portable_robot_description(fh.read()), pathlib.Path(urdf_path).parent
                )
            extra_nodes.append(
                Node(
                    package="robot_state_publisher",
                    executable="robot_state_publisher",
                    name="robot_state_publisher",
                    namespace="",
                    output="log",
                    # When a vendor bringup is in the graph it publishes its own
                    # `/robot_description`, and `controller_manager` reads that
                    # topic on Jazzy. Ours describes the same robot under the
                    # same names but declares `mock_components/GenericSystem`
                    # where the vendor declares the real hardware plugin — so a
                    # controller_manager that latched ours would come up with
                    # mock hardware: controllers active, `/joint_states`
                    # plausible, and the arm never moving. Step off the topic
                    # rather than race for it. `/tf` is unaffected (that is this
                    # node's actual job here) and the manifest URDF stays
                    # readable at the `/openral/` name.
                    remappings=[
                        *(
                            [("robot_description", "/openral/robot_description")]
                            if vendor_owns_robot_description
                            else []
                        ),
                        *(
                            [("joint_states", f"/{hal_node_name}/urdf_joint_states")]
                            if rsp_urdf_joint_names
                            else []
                        ),
                    ],
                    parameters=[
                        {
                            "robot_description": robot_description_xml,
                            # Graph-wide clock domain (see _resolve_clock_origin).
                            # Must match the HAL: with no /clock, sim-time would
                            # pin RSP's TF stamps at 0 while the HAL publishes
                            # odom→base_link on wall-clock — the split that
                            # broke Nav2's TF lookups into the costmap frame.
                            "use_sim_time": use_sim_time,
                            # publish_frequency at 30 Hz matches
                            # the runner's tick rate. Higher rates are
                            # wasted (TF buffer interpolates); lower rates
                            # add latency to the state-vector assembly.
                            "publish_frequency": 30.0,
                        }
                    ],
                    additional_env=otel_env,
                ),
            )
            # Some robots (mobile manipulators, multi-arm setups) need
            # a static transform between the HAL-published ``base_link``
            # and the URDF root (e.g. ``base_link → panda_link0`` when
            # the Franka URDF's root differs from the robot.yaml's
            # ``base_frame``). When ``assets.urdf`` declares
            # ``base_to_root_xyz_rpy`` + ``root_frame``, spawn a
            # ``static_transform_publisher`` to bridge.
            static_xform = urdf_asset.base_to_root_xyz_rpy
            static_root_frame = urdf_asset.root_frame
            if static_xform is not None and static_root_frame is not None:
                x, y, z, roll, pitch, yaw = static_xform
                extra_nodes.append(
                    Node(
                        package="tf2_ros",
                        executable="static_transform_publisher",
                        name=f"static_{description.base_frame}_to_{static_root_frame}",
                        arguments=[
                            "--x",
                            str(x),
                            "--y",
                            str(y),
                            "--z",
                            str(z),
                            "--roll",
                            str(roll),
                            "--pitch",
                            str(pitch),
                            "--yaw",
                            str(yaw),
                            "--frame-id",
                            description.base_frame,
                            "--child-frame-id",
                            static_root_frame,
                        ],
                        output="log",
                    ),
                )

    # Sensor mount poses. A sensor whose manifest entry declares both ``parent_frame`` and
    # ``static_transform_xyz_rpy`` gets that transform on /tf_static, so its readings are
    # located by TF rather than mislabelled into an existing frame. panda_mobile's
    # ``base_scan`` is why this exists: it declared ``frame_id: base_link`` and silently lost
    # its 0.40 m mount offset, handing Nav2 and slam_toolbox every return 0.40 m above where the
    # ray was cast. Same shape and reason as the URDF-root bridge above — the manifest owns the
    # geometry, not the launch file.
    #
    # Manifest sensors then DeployScene sensors (`merge_deploy_sensors`): a scene never names
    # a robot sensor, so a robot sensor's pose is always the manifest's; iterating only the
    # manifest would silently drop the mount publish for a workcell-mounted camera declared
    # entirely at scene level. Sensor-bundle sensors too: the object lift resolves cameras
    # over the manifest's sensors and its bundles' (`image_frame_id` below).
    deploy_sensors = merge_deploy_sensors(
        [*description.sensors, *(s for b in description.sensor_bundles for s in b.sensors)],
        scene_sensors,
    )
    for sensor in deploy_sensors:
        if sensor.parent_frame is None or sensor.static_transform_xyz_rpy is None:
            continue
        sx, sy, sz, sroll, spitch, syaw = sensor.static_transform_xyz_rpy
        extra_nodes.append(
            Node(
                package="tf2_ros",
                executable="static_transform_publisher",
                name=f"static_{sensor.parent_frame}_to_{sensor.frame_id}",
                arguments=[
                    "--x",
                    str(sx),
                    "--y",
                    str(sy),
                    "--z",
                    str(sz),
                    "--roll",
                    str(sroll),
                    "--pitch",
                    str(spitch),
                    "--yaw",
                    str(syaw),
                    "--frame-id",
                    sensor.parent_frame,
                    "--child-frame-id",
                    sensor.frame_id,
                ],
                output="log",
            ),
        )
    # Each body-convention camera mount's REP-103 optical child, which the object lift
    # looks a camera up in (``image_frame_id``). The sim bridge publishes it in sim.
    optical_mounts = _optical_mounts(deploy_sensors, hal_mode)
    extra_nodes.extend(
        _optical_tf_node(parent, optical) for parent, optical in optical_mounts.items()
    )

    # Opt-in SLAM. The backend is selected by
    # ``slam_backend`` (resolved from capabilities in deploy_sim.py):
    # ``visual`` composes cuVSLAM (camera-based, lidar-less robots);
    # anything else composes slam_toolbox (2D lidar). ``enable_slam`` is
    # the on/off gate; the two are kept consistent upstream.
    if enable_slam:
        # Deferred share-dir lookup so deployments without the
        # openral_slam_bringup package built still launch successfully
        # when enable_slam is left at its default (false).
        from ament_index_python.packages import get_package_share_directory

        if slam_backend == "visual":
            # cuVSLAM is the camera-based backend for lidar-less robots; it
            # fills the same ``map→odom`` TF edge slam_toolbox fills on lidar
            # robots. The engine impl (composable Isaac ROS C++ node vs the
            # in-process PyCuVSLAM wheel) is chosen by ``slam_visual_impl`` — a
            # host property, not a capability. Both single-source the node spec
            # from the openral_slam_bringup launch files; see
            # ``_build_visual_slam_includes``.
            slam_share = get_package_share_directory("openral_slam_bringup")
            # Mono RGBD frames its DA3 depth at the camera's TF frame so nvblox
            # can place it via the HAL's live camera TF; resolve that frame from
            # the already-loaded manifest sensor (fallback to the
            # <name>_optical_frame convention if the sensor is unlisted).
            mono_depth_frame = ""
            if slam_mono_camera:
                mono_depth_frame = next(
                    (
                        str(s.frame_id)
                        for s in description.sensors
                        if s.name == slam_mono_camera and s.frame_id
                    ),
                    f"{slam_mono_camera}_optical_frame",
                )
            extra_nodes.extend(
                _build_visual_slam_includes(
                    slam_share,
                    visual_impl=slam_visual_impl,
                    use_sim_time=use_sim_time,
                    stereo_cameras_csv=slam_stereo_cameras,
                    enable_nav2=enable_nav2,
                    robot_yaml=robot_yaml,
                    mono_camera=slam_mono_camera,
                    mono_depth_frame=mono_depth_frame,
                    depth_sidecar_autostart=slam_depth_sidecar_autostart,
                    nav2_depth_camera=_depth_camera(description),
                )
            )
        else:
            # slam_toolbox lidar backend, Reasoner-managed
            # background service. Auto-transitions UNCONFIGURED → INACTIVE
            # only; activation is the Reasoner's job (LifecycleTransitionTool).
            slam_params_path = os.path.join(
                get_package_share_directory("openral_slam_bringup"),
                "config",
                "slam_toolbox_2d.yaml",
            )
            slam_node = LifecycleNode(
                package="slam_toolbox",
                executable="async_slam_toolbox_node",
                name="openral_slam_toolbox",
                namespace="",
                # Graph-wide clock domain (see _resolve_clock_origin); overrides the
                # yaml's use_sim_time so slam_toolbox shares the HAL's wall-clock
                # /scan + odom TF. Sim-time without a /clock pins its pose-graph at
                # 0 → empty map → Nav2 plans through obstacles.
                parameters=[slam_params_path, {"use_sim_time": use_sim_time}],
                additional_env=otel_env,
                output="screen",
            )
            extra_nodes.append(slam_node)
            # Auto-CONFIGURE + ACTIVATE slam_toolbox externally via a tiny in-process Python
            # helper (rclpy.lifecycle, with retries). Direct ``ros2 lifecycle set`` was racey on
            # robocasa-kitchen boots: the kitchen install subprocess prints ~60 lines to stdout
            # before slam_toolbox's service is fully advertised, so a fixed-delay TimerAction
            # fired ``ros2 lifecycle set`` while the node was still "Node not found", exiting 1
            # and surfacing as ``[ERROR] [ros2-9]: process has died, exit code 1``. The rclpy
            # helper waits for the service, retries, and never logs at ERROR on transient
            # absence.
            #
            # Also avoids launch_ros's ``lifecycle_event_manager``, which on Jazzy logs a
            # spurious ``[ERROR] Failed to make transition 'TRANSITION_CONFIGURE'`` even when
            # slam_toolbox's ``on_configure`` returns SUCCESS (the change_state response arrives
            # with ``success=false`` on the first call due to a service-responder race
            # upstream).
            lifecycle_autostart_path = str(_REPO_ROOT / "tools" / "lifecycle_autostart.py")
            slam_autostart = ExecuteProcess(
                cmd=[
                    sys.executable,
                    lifecycle_autostart_path,
                    "--node",
                    "/openral_slam_toolbox",
                    "--target",
                    "active",
                    "--service-timeout-s",
                    "60.0",
                ],
                output="log",
            )
            extra_nodes.append(slam_autostart)

    from openral_core.exceptions import ROSConfigError
    from openral_hal.mobile_base_bridge import (
        platform_nav_twist_topic,
        platform_owns_navigation,
    )

    platform_owned_nav = platform_owns_navigation(description, hal_mode=hal_mode)
    if platform_owned_nav and (enable_nav2 or enable_slam):
        # Same refusal as the CLI, for a direct `ros2 launch`: OpenRAL's Nav2 would be a
        # second /navigate_to_pose server publishing the platform's final /cmd_vel.
        raise ROSConfigError(
            f"robot {description.name!r} with hal_mode:=real: its platform owns navigation "
            "(ADR-0127), so enable_slam / enable_nav2 must be false."
        )
    if enable_nav2:
        # Nav2's local_costmap needs ``odom -> base_link`` TF to be
        # already on the bus when its ``lifecycle_manager_navigation``
        # transitions the costmap sub-nodes to ACTIVE — otherwise the
        # costmap throws "Timed out waiting for transform from
        # base_link to odom" and the lifecycle bond fails. The HAL
        # publishes that TF only after ``on_activate``, which on a
        # robocasa-kitchen boot lags Nav2's autostart by ~10–20 s.
        # Gate the Nav2 include on the HAL reaching ACTIVE so TF is
        # already streaming when Nav2 sub-nodes wake up. The gate is the HAL
        # autostart helper's clean exit (it exits 0 once get_state reads
        # active), a local process event. An ``OnStateTransition`` on the HAL
        # rides its ``transition_event`` topic, which a not-yet-discovered
        # launch subscription misses: on 2026-11-05 a walled-room deploy left
        # the HAL active and Nav2 never launched.
        extra_nodes.append(
            _after_hal_active(
                hal_autostart,
                _build_nav2_include(
                    robot_yaml,
                    use_sim_time=use_sim_time,
                    slam_backend=slam_backend,
                    hal_mode=hal_mode,
                    base_speeds=(
                        envelope.max_base_linear_speed_m_s,
                        envelope.max_base_angular_speed_rad_s,
                    ),
                ),
            )
        )
        # reasoner_node seeds its rSkill palette at on_configure (~5 s after launch), long
        # before Nav2 finishes its 15-30 s lifecycle bringup. The graph-availability filter
        # drops the ``OpenRAL/rskill-nav2-mobile_base-navigate_to_pose-none`` rSkill because
        # ``/navigate_to_pose`` isn't yet advertised, so the LLM never sees the Nav2 tool and
        # replies "I do not have a tool available to perform base movement". Spawn a small
        # helper that polls the ROS graph for ``/navigate_to_pose`` and fires Empty on
        # ``/openral/skill_registry_changed`` once it appears; the reasoner re-seeds the palette
        # and the Nav2 rSkill becomes dispatchable.
        # After the HAL, as Nav2 is: the helper gives up after 120 s, and a driver that waits for a
        # person's reset can take longer.
        extra_nodes.append(
            _after_hal_active(
                hal_autostart,
                ExecuteProcess(
                    cmd=_palette_reseed_cmd(lifecycle_node="/bt_navigator"), output="log"
                ),
            )
        )
    elif (nav_twist_topic := platform_nav_twist_topic(description)) and platform_owned_nav:
        extra_nodes.append(
            _after_hal_active(hal_autostart, _platform_nav_relay(robot_yaml, nav_twist_topic))
        )
        # The platform's own Nav2 serves /navigate_to_pose here. Same reseed as above,
        # so the Nav2 rSkill reaches the palette once that server is advertised; the
        # platform's node names are not ours to assume, so the helper waits on the
        # action alone.
        extra_nodes.append(
            ExecuteProcess(
                cmd=_palette_reseed_cmd(lifecycle_node="", timeout_s=600.0), output="log"
            )
        )

    # Manifest-derived, never the mobile-base literals: see _octomap_frames.
    # Resolved unconditionally so the runtime node's world-cloud bridge gets the
    # same base frame whether or not the octomap leg itself is spawned.
    octomap_fixed_frame, octomap_base_frame = _octomap_frames(description, hal_mode=hal_mode)

    if estimated_depth_camera:
        # DA3 depth from an RGB camera (DeployRuntime.estimated_depth_camera): a cloud for
        # the world map on a robot with no depth sensor. Refused here too for a direct
        # ``ros2 launch``: a camera that cannot be placed would feed a misplaced map.
        from openral_core.depth_extrinsic import resolve_estimated_depth_camera
        from openral_core.exceptions import ROSConfigError

        estimated_sensors = deploy_sensors
        mount = resolve_estimated_depth_camera(
            estimated_sensors,
            estimated_depth_camera,
            hal_mode=hal_mode,
            scene_sensor_names={s.name for s in scene_sensors},
            calibrated_intrinsics={o.name for o in unit_overlays or () if o.intrinsics is not None},
        )
        if mount.problems:
            raise ROSConfigError("estimated_depth_camera: " + "; ".join(mount.problems))
        # The resolver passed: on a real deploy the driver's own CameraInfo, else the
        # sensor leg's, built from this unit's calibrated intrinsics (lens model included).
        # The binding says whether a driver image is already rectified (image_rect).
        estimated_spec = next(s for s in estimated_sensors if s.name == estimated_depth_camera)
        estimated_info_topic = _live_camera_info_topic(estimated_spec, hal_mode) or camera_topic(
            estimated_depth_camera, CameraTopicKind.CAMERA_INFO
        )
        estimated_binding = estimated_spec.deploy_binding
        estimated_rectified = (
            hal_mode == "real"
            and estimated_binding is not None
            and estimated_binding.backend_params.get("rectified") is True
        )
        extra_nodes.extend(
            _build_estimated_depth_nodes(
                estimated_depth_camera,
                manifest=_depth_rskill_manifest(
                    LaunchConfiguration("estimated_depth_rskill").perform(context).strip()
                    or _ESTIMATED_DEPTH_RSKILL
                ),
                rgb_camera_info_topic=estimated_info_topic,
                rgb_image_rectified=estimated_rectified,
                cloud_frame=mount.cloud_frame,
                # Already published with the sensor mounts above (real deploys).
                optical_parent=None
                if optical_mounts.get(mount.optical_parent or "") == mount.cloud_frame
                else mount.optical_parent,
                use_sim_time=use_sim_time,
            )
        )

    self_filter_rgb = False  # the robot self filter runs: its colour cloud goes to viewers
    if enable_octomap:
        assert coverage is not None  # reason: computed whenever enable_octomap
        octomap_cloud_topic = _octomap_cloud_topic(
            octomap_cloud_topic, description, hal_mode, estimated_depth_camera
        )
        # The world-collision perception leg. octomap_server builds a 3-D OcTree from the
        # HAL's depth PointCloud2 (``synthesize_depth_image`` back-projected by
        # ``points_from_depth_grid`` → ``octomap_cloud_topic``), and openral_octomap_bridge
        # lowers that octree into the dense ``/openral/world_voxels`` grid the kernel rasterizes
        # capsules against — keeps the octomap dependency OUT of the real-time kernel.
        # ``frame_id`` is the fixed tree frame (odom, already on /tf via the HAL's
        # odom→base_link broadcast); ``cloud_in`` is remapped to the robot's depth topic.
        # Requires ros-${ROS_DISTRO}-octomap-server + the openral_octomap_bridge package built —
        # opt-in, default off, like slam/nav2.
        perception_prefix = _cpuset_prefix("OPENRAL_PERCEPTION_CPUSET")
        # A camera that sees the robot (real, or a rendered sim depth camera): remove the
        # robot's (and a held payload's) own returns before octomap inserts the cloud, as
        # the MuJoCo sensor bridge does by making those bodies transparent
        # (_cloud_shows_the_robot); a robot with no collision model has nothing to filter
        # against.
        octomap_input_topic = octomap_cloud_topic
        self_filter_nodes: list = []  # type: ignore[type-arg]  # reason: launch_ros.actions.Node, deferred import
        if (
            _cloud_shows_the_robot(
                hal_mode, scene_backend, estimated_depth=bool(estimated_depth_camera)
            )
            and has_collision_capsules
        ):
            octomap_input_topic = _SELF_FILTERED_CLOUD_TOPIC
            self_filter_rgb = True
            self_filter_nodes.append(
                Node(
                    package="openral_octomap_bridge",
                    executable="robot_self_filter",
                    name="openral_robot_self_filter",
                    namespace="",
                    prefix=perception_prefix,
                    parameters=[
                        {
                            **_self_filter_params(
                                collision_params,
                                description,
                                runtime_joint_states_topic or "/joint_states",
                                rig.robot_self_filter_padding_m,
                                tuple(
                                    dict.fromkeys(
                                        [
                                            *(
                                                c.strip()
                                                for c in LaunchConfiguration("robot_mask_cameras")
                                                .perform(context)
                                                .split(",")
                                                if c.strip()
                                            ),
                                            *tracked_cameras,  # the tracker's robot masks
                                        ]
                                    )
                                ),
                                base_dofs=base_dofs,
                                runtime_period_from_hal=self_filter_period_from_hal,
                                kernel_link_name=kernel_link_name,
                            ),
                            "trailing_sweep_s": _self_filter_trailing_sweep_s(hal_mode),
                            # A tracked payload's points are dropped whenever the tracker runs.
                            "tracked_clear_enabled": _tracked_clear_enabled(object_tracking),
                            "use_sim_time": use_sim_time,
                            **carrier_contents,
                        }
                    ],
                    remappings=[
                        ("cloud_in", octomap_cloud_topic),
                        ("cloud_out", _SELF_FILTERED_CLOUD_TOPIC),
                        ("cloud_out_rgb", _SELF_FILTERED_RGB_CLOUD_TOPIC),
                    ],
                    additional_env=otel_env,
                    output="screen",
                )
            )
        octomap_server = Node(
            package="octomap_server",
            executable="octomap_server_node",
            name="openral_octomap_server",
            namespace="",
            prefix=perception_prefix,
            parameters=[
                {
                    "resolution": _octomap_resolution(hal_mode),
                    "frame_id": octomap_fixed_frame,
                    "base_frame_id": octomap_base_frame,
                    # Only the coverage ball reaches the kernel, so octomap only
                    # integrates returns a link could reach: the input cloud is clipped
                    # to the robot's reach box plus margin (inside the ball's bounding
                    # box, in ``frame_id`` == the ball's frame) and a ray
                    # from any camera inside the ball ends within one diameter. On Thor
                    # the unclipped ZED cloud (4 m rays, floor and far wall) held
                    # octomap_server at ~2 Hz with multi-second gaps, i.e. a stale map
                    # (2026-10-02).
                    "sensor_model.max_range": 2.0 * coverage.radius,
                    **_octomap_input_bounds(coverage, description, hal_mode=hal_mode),
                    # Keep the map fresh for manipulation: octomap ray-clears
                    # free space, so a grasped/moved object's old cells decay
                    # back to free once re-observed. A slightly higher
                    # occupancy threshold + speckle filter clears transient /
                    # isolated noise voxels faster so they don't linger as
                    # phantom obstacles in front of the arm.
                    # One default 0.7-probability hit exceeds a 0.6 threshold;
                    # sim uses 0.8 so a transient self/floating point cannot
                    # become a safety voxel until a second frame confirms it.
                    "occupancy_thres": _octomap_occupancy_threshold(hal_mode),
                    "sensor_model.miss": _DEPLOY.sensor_model_miss,
                    # Exact sim depth makes robot/attached bodies transparent,
                    # so a background return is a trustworthy miss through the
                    # old object cell. Real maps keep OctoMap's 0.97 saturation
                    # because sensor masking/completion remains uncertain.
                    "sensor_model.max": _octomap_clamping_max(hal_mode),
                    "filter_speckles": True,
                    # Graph-wide clock domain (see _resolve_clock_origin). With no
                    # /clock publisher this is wall-clock: use_sim_time=True
                    # would pin octomap_server's clock at 0 while the HAL stamps
                    # the depth cloud + base_link->optical TF on wall-clock — the
                    # cloud then looks "in the future", every insert is dropped,
                    # and the octree (hence /openral/world_voxels and the
                    # kernel's world-collision check) stays empty so the arm
                    # crashes into the table uncaught. Same flag drives Nav2.
                    "use_sim_time": use_sim_time,
                }
            ],
            remappings=[("cloud_in", octomap_input_topic)],
            additional_env=otel_env,
            output="screen",
        )
        octomap_bridge = Node(
            package="openral_octomap_bridge",
            executable="octomap_voxel_bridge",
            name="openral_octomap_voxel_bridge",
            namespace="",
            prefix=perception_prefix,
            parameters=[
                {
                    # The robot's own body is never world (_bridge_self_clear_params).
                    **_bridge_self_clear_params(
                        collision_params,
                        description,
                        runtime_joint_states_topic or "/joint_states",
                        world_margin_m=_world_voxel_margin_m(hal_mode),
                        unchecked_links=carrier_kernel_links,
                        base_dofs=base_dofs,
                        sim_self_filtered=hal_mode == "sim" and bool(self_filter_nodes),
                    ),
                    # A scene carrier's contents boxes (sim only, #773): the cells they map
                    # while parked are cleared from the octree once the base moves them away
                    # (issue #844; the bridge's `setup_carrier_strand_clear`).
                    **(
                        {
                            "carrier_contents_links": carrier_contents["carrier_contents_links"],
                            "carrier_contents_boxes": carrier_contents["carrier_contents_boxes"],
                            "carrier_contents_above_m": carrier_contents[
                                "carrier_contents_above_m"
                            ],
                            "carrier_strand_clear_service": "/openral_octomap_server/clear_bbox",
                        }
                        if carrier_contents
                        else {}
                    ),
                    "base_frame": octomap_base_frame,
                    "octomap_topic": "/octomap_binary",
                    "output_topic": "/openral/world_voxels",
                    "resolution": _octomap_resolution(hal_mode),
                    "coverage_radius_m": coverage.radius,
                    "coverage_center_x": coverage.centre[0],
                    "coverage_center_y": coverage.centre[1],
                    "coverage_center_z": coverage.centre[2],
                    # Stop republishing an octree that stopped arriving, so the
                    # kernel's voxel deadline can fail closed (Entry 033).
                    "max_octree_age_s": max_octree_age_s,
                    "released_clear_timeout_s": tracked_release_timeout_s,
                    # Track-driven map clears (identity, released box, sweep): `tracking` and `on`.
                    "tracked_clear_enabled": _tracked_clear_enabled(object_tracking),
                    # Graph-wide clock domain — matches octomap_server above
                    # (sim-time without a /clock pins its TF lookups at 0).
                    "use_sim_time": use_sim_time,
                    # The carried payload's own posed boxes cleared from the octree
                    # through octomap_server's own service (`SweptBox`,
                    # payload_clearing.hpp). Off unless the scene opts in, and sim-only
                    # until Safety-WG review + its hazard-log row.
                    **payload_sweep_clear_params,
                    # Declared static geometry (manipulation-workspace-contact.md §3.1):
                    # surface points the bridge marks occupied in every grid. Omitted
                    # (off) when the scene declares none.
                    **(
                        {
                            "static_points_file": _static_points_file(
                                static_geometry_file, _octomap_resolution(hal_mode)
                            )
                        }
                        if static_geometry_file
                        else {}
                    ),
                    # The same, fixed in the SLAM map (a mobile robot's racks): the bridge
                    # places them at the base's map pose on every grid.
                    **(
                        {
                            "map_static_points_file": _static_points_file(
                                map_static_geometry_file, _octomap_resolution(hal_mode), thin=True
                            ),
                            "map_static_frame": description.map_frame,
                        }
                        if map_static_geometry_file
                        else {}
                    ),
                    # A held payload is cleared by looking its (manifest) attach link up
                    # on TF; a cell that names that body differently needs the rename.
                    # Omitted when there is none (an empty list has no ROS param type).
                    **(
                        {"attach_link_tf_frames": attach_link_tf_frames}
                        if attach_link_tf_frames
                        else {}
                    ),
                }
            ],
            additional_env=otel_env,
            output="screen",
        )
        extra_nodes.extend([*self_filter_nodes, octomap_server, octomap_bridge])
        if scene_peers:
            assert coverage is not None  # reason: computed whenever enable_octomap
            extra_nodes.append(
                Node(
                    package="openral_octomap_bridge",
                    executable="peer_voxels",
                    name="openral_peer_voxels",
                    namespace="",
                    parameters=[
                        {
                            "base_frame": octomap_base_frame,
                            "world_frame": world_pose.frame_id if world_pose else "world",
                            "resolution": _octomap_resolution(hal_mode),
                            "coverage_radius_m": coverage.radius,
                            "coverage_center_x": coverage.centre[0],
                            "coverage_center_y": coverage.centre[1],
                            "coverage_center_z": coverage.centre[2],
                            "use_sim_time": use_sim_time,
                            "sweep_horizon_s": _PEER_BOUND_S,
                            "max_input_age_s": _PEER_BOUND_S,
                            **_peer_params(scene_peers, peer_backend_options),
                        }
                    ],
                    additional_env=otel_env,
                    output="screen",
                )
            )

    sam3_locator_params: dict[str, Any] = {}  # locator 0's, when the segmenter joins it
    if enable_object_detector or locator_specs:
        # The perception leg runs when EITHER the continuous detector is on OR an on-demand
        # locator was requested (a lean ``--no-object-detector`` deploy grounds via the locator
        # alone). The continuous-detector node itself stays gated on ``enable_object_detector``
        # below; camera resolution and the locator loop run for both.
        #
        # The object-detection perception leg: the ROS-Image detector runs RT-DETR over the
        # agentview RGB tee and publishes ObjectsMetadata to /openral/perception/objects. The
        # world-state node's object-lift (object_lift_enabled defaults True) subscribes that
        # topic, resolves the detection camera from the robot description via ``sensor_id``,
        # and raises 2-D boxes into the /openral/world_voxels grid in the ``map`` frame. Purely
        # additive: the detector emits no Action chunks and the safety kernel never sees its
        # output. The COCO-80 label map is read from the rtdetr-coco-r18 rSkill manifest at
        # launch-build time so the node's class indices map to the same names the model was
        # exported with. ``yaml`` is imported locally on purpose: a default (detector-off)
        # launch must never import yaml or read rskill.yaml, so the base graph stays
        # byte-for-byte unchanged. Do NOT hoist this import to the module top.
        import yaml

        # Cross-frame lift: detect on (and stamp the detection with) ``_primary_rgb_camera``:
        # the depth camera's colour stream, else an RGB camera whose frame_id is a dedicated
        # ``*_optical_frame`` (the SimSensorBridge broadcasts its live extrinsics, so the
        # world-state lifter can project the world voxel map into it), else the first RGB
        # camera so the detector still gets frames. The detection's ``sensor_id`` MUST be
        # that camera, not a depth sensor, so the lifter resolves the right
        # intrinsics/extrinsics. (franka_panda publishes ``top``/``wrist``,
        # neither optical-framed; the old hardcoded ``agentview_left`` fallback was a dead
        # topic — no cached frame, every ``locate_in_view`` returned found=False, looping the
        # reasoner.)
        from openral_core.exceptions import ROSConfigError

        det_camera = _primary_rgb_camera(publishing)
        if not det_camera:
            raise ROSConfigError(
                f"object detector enabled but robot {description.name!r} has no RGB camera "
                f"that publishes on this deploy (hal_mode={hal_mode})"
            )
        det_image_topic = camera_topic(det_camera)
        # The lift projects through the camera's live frame + K (the detector stamps them
        # on each batch), not the manifest SensorSpec — on a real OpenArm `top` is a sim
        # stand-in (frame "world", fx 640) for a 1920x1080 ZED image at fx 1498.
        det_info_topic = _live_camera_info_topic(
            next(s for s in publishing if s.name == det_camera), hal_mode
        )
        det_camera_infos = [f"{det_camera}={det_info_topic}"] if det_info_topic else [""]

        # Shared QoS / clock note: clock domain follows the graph-wide flag
        # (see _resolve_clock_origin). The node stamps its output from the input
        # Image's header.stamp; its ONLY use of self.get_clock() is the
        # max_rate_hz publish throttle. With no live /clock this stays
        # wall-clock — use_sim_time=True would pin get_clock().now() at 0 and
        # every frame is dropped at the rate gate → the detector never publishes.
        if object_detector_manifest:
            # 2026-06-09 — manifest-driven backend (RT-DETR ONNX or the
            # open-vocab LocateAnything VLM sidecar). The node loads labels /
            # model_id / contract from the manifest; we only forward the manifest
            # path, the (VLM-ignored) onnx override, and the query.
            with pathlib.Path(object_detector_manifest).open(encoding="utf-8") as handle:
                man = yaml.safe_load(handle) or {}
            # Throttle by the detector engine so the single-threaded callback never
            # backs up: the VLM sidecar (LocateAnything) is slow (~1-2 s / frame),
            # the in-process OmDet-Turbo zero-shot backend is ~hundreds of ms, the
            # RT-DETR ONNX path is fast, and the OVB diffusion sidecar is slowest
            # (~2 s / query at its 1-step 224 px default on Orin). See DetectorEngine.
            engine: str = (man.get("detector") or {}).get("engine") or ""
            max_rate_hz = _DETECTOR_MAX_RATE_HZ.get(engine, 5.0)
            det_params = {
                "image_topic": det_image_topic,
                "sensor_id": det_camera,
                "manifest_path": object_detector_manifest,
                "onnx_path": object_detector_onnx,
                "query": object_detector_query,
                "max_rate_hz": max_rate_hz,
            }
        else:
            rskill_yaml = pathlib.Path(_RSKILLS_DIR) / "rtdetr-coco-r18" / "rskill.yaml"
            with rskill_yaml.open("r", encoding="utf-8") as handle:
                rskill_manifest = yaml.safe_load(handle)
            # Read via .get so a missing/renamed detector.labels key fails with the
            # same legible message as the empty case (a bare KeyError would be
            # cryptic at launch time). Still fail-fast — never an empty label map.
            coco80_labels = (rskill_manifest or {}).get("detector", {}).get("labels")
            if not coco80_labels:
                raise ValueError(
                    f"{rskill_yaml}: detector.labels is missing or empty; the "
                    "detector cannot label any detection without a "
                    "class-index → name map."
                )
            det_params = {
                "image_topic": det_image_topic,
                "sensor_id": det_camera,
                # --object-detector-onnx only relocates THIS model's weights:
                # model_id + the COCO-80 labels are fixed to rtdetr-coco-r18.
                "onnx_path": object_detector_onnx,
                "model_id": "rtdetr-coco-r18",
                # Keep weak/uncertain detections out of the world model: only
                # objects with sigmoid score ≥ 0.5 are published.
                "score_threshold": 0.5,
                "input_size": 640,
                "max_rate_hz": 5.0,
                "labels": coco80_labels,
            }

        det_params["use_sim_time"] = use_sim_time
        # Register the cached frame under the REAL camera name, not the node's
        # "default" fallback. The reasoner reads live camera names from
        # PERCEPTION (e.g. "top") and passes them to locate_in_view; without
        # this the frame caches under "default" and every locate misses with
        # "no frame for camera 'top'" (found=False) regardless of the query.
        det_params["primary_camera"] = det_camera
        det_params["camera_infos"] = det_camera_infos
        # Managed lifecycle node: autostarted to ACTIVE (detector
        # loaded) like the rest of the graph, but the reasoner can DEACTIVATE it
        # via LifecycleTransitionTool to free the detector's VRAM before a
        # co-resident grab policy loads on an 8 GB GPU.
        # The continuous detector node is the VRAM-heavy always-on leg — only
        # create it when explicitly enabled. The on-demand locators below come up
        # regardless (they load per-query and evict), so a lean deploy still grounds.
        if enable_object_detector and not sam3.merge_detector:
            object_detector = LifecycleNode(
                package="openral_perception_ros",
                executable="ros_image_detector_node.py",
                name="openral_ros_image_detector",
                namespace="",
                parameters=[det_params],
                additional_env=otel_env,
                output="screen",
            )
            extra_nodes.append(object_detector)
            autostart += _autostart_lifecycle(object_detector, "openral_ros_image_detector")

        # On-demand locator nodes: one per --object-detector-locator,
        # each serving its own namespaced /openral/perception/<alias>/locate_in_view
        # (the reasoner picks one via LocateInViewTool.detector). They share the
        # continuous detector's camera/topic; the node's mode wiring (detector
        # invocation mode)
        # makes them serve-only (no continuous publish leg). Throttle by engine.
        locator_cameras, locator_infos = _locator_cameras(
            det_camera,
            det_image_topic,
            det_camera_infos,
            _tracked_camera_infos(tracked_cameras, publishing, hal_mode),
        )
        for spec in locator_specs:
            locator_rate_hz = _DETECTOR_MAX_RATE_HZ.get(spec["engine"], 5.0)
            locator_params = {
                "image_topic": det_image_topic,
                "sensor_id": det_camera,
                # Cache under the real camera name so locate_in_view(camera="top")
                # hits — see the continuous detector's primary_camera note above.
                "primary_camera": det_camera,
                "cameras": locator_cameras,
                "camera_infos": locator_infos,
                "manifest_path": spec["manifest"],
                "onnx_path": object_detector_onnx,
                "query": object_detector_query,
                "max_rate_hz": locator_rate_hz,
                "locate_in_view_service": f"/openral/perception/{spec['segment']}/locate_in_view",
                "query_topic": f"/openral/perception/{spec['segment']}/detector_query",
                "detector_id": spec["alias"],
                "use_sim_time": use_sim_time,
            }
            if spec is locator_specs[0] and sam3.merge_detector:
                # The tracker's locator also runs the continuous detector's leg on the same
                # SAM 3: `query` is that leg's vocabulary (the continuous manifest's labels
                # unless the operator overrode it), locate_in_view stays one-shot.
                locator_params["continuous_leg"] = "on"
                locator_params["query"] = object_detector_query or ",".join(
                    str(label) for label in (man.get("detector") or {}).get("labels") or []
                )
                locator_params["max_rate_hz"] = max_rate_hz
                # Paused while a skill runs, as the reasoner paused the separate detector:
                # SAM 3 on every TOP frame beside a drive or a policy jitters the sim.
                locator_params["pause_continuous_on_action_status"] = _EXECUTE_RSKILL_STATUS_TOPIC
            autostart.append(_poll_autostart(spec["node"], 120.0))
            if spec is locator_specs[0] and sam3.host_segmenter:
                sam3_locator_params = locator_params  # launched with the segmenter below
                continue
            locator_node = LifecycleNode(
                package="openral_perception_ros",
                executable="ros_image_detector_node.py",
                name=spec["node"],
                namespace="",
                parameters=[locator_params],
                additional_env=otel_env,
                output="screen",
            )
            extra_nodes.append(locator_node)

    if vision_attachment_enabled:
        # The segmenter the HAL's vision attachment bridge calls at grasp events
        # (/openral/perception/segment_in_view). It projects through the driver's live
        # CameraInfo (camera_infos), never the manifest's nominal intrinsics.
        va_camera = LaunchConfiguration("vision_attachment_camera").perform(context)
        # Each tracked depth camera's registered RGB stream (the #418 tracker's cameras).
        seg_cameras = {c: camera_topic(c, CameraTopicKind.IMAGE) for c in tracked_cameras}
        seg_infos = _tracked_camera_infos(tracked_cameras, publishing, hal_mode)
        # With tracking on the HAL bridge runs only its grasp trigger and never calls the
        # segmenter, so caching its camera there would decode frames nothing reads.
        if object_tracking == "off":
            seg_cameras = {
                va_camera: LaunchConfiguration("vision_attachment_rgb_topic").perform(context),
                **{c: t for c, t in seg_cameras.items() if c != va_camera},
            }
            seg_infos = {
                va_camera: LaunchConfiguration("vision_attachment_rgb_camera_info_topic").perform(
                    context
                ),
                **{c: t for c, t in seg_infos.items() if c != va_camera},
            }
        segmenter_params = {
            "robot_yaml": robot_yaml,
            "manifest_path": LaunchConfiguration("vision_attachment_segmenter_manifest").perform(
                context
            ),
            "cameras": [f"{c}={t}" for c, t in seg_cameras.items()],
            "camera_infos": [f"{c}={t}" for c, t in seg_infos.items()],
            "primary_camera": next(iter(seg_cameras)),
            "device": LaunchConfiguration("vision_attachment_segmenter_device").perform(context),
            # The HAL drops a reply past this; the segmenter bounds its frame
            # wait by it (``segmenter_node.frame_wait_budget_s``).
            "request_deadline_s": float(
                cast("float", hal_file_params.get("vision_attachment_deadline_s", 0.25))
            ),
            # The tracker's cameras wait for a trailing RGB frame on the tracker's
            # budget, not the HAL's. The tracker itself asks for the exact frame
            # (``exact_stamp``); any other request on them accepts one two 0.1 s ticks off:
            # a 1080p BEST_EFFORT stream loses frames under load. A camera the HAL shares too
            # (restock's head camera) takes them as well: the HAL still drops a reply past
            # its own deadline and re-checks the mask-depth skew itself. *Calibration
            # points.*
            "camera_request_deadlines": [
                f"{c}={_DEPLOY.segmenter_camera_deadline_s}" for c in tracked_cameras
            ]
            or [""],
            "camera_max_frame_skews": [
                f"{c}={_DEPLOY.segmenter_max_frame_skew_s}" for c in tracked_cameras
            ]
            or [""],
            "use_sim_time": use_sim_time,
        }
        if sam3.host_segmenter:
            # The tracker's SAM 3 locator and this segmenter in one process, on one SAM 3
            # (`sam3_perception_node.py`): each node keeps its name, parameters (one params
            # file section each) and lifecycle; the segmenter's backbone is the locator's.
            segmenter: Node = Node(
                package="openral_perception_ros",
                executable="sam3_perception_node.py",
                arguments=[
                    "--detector-node",
                    locator_specs[0]["node"],
                    "--segmenter-node",
                    "openral_segmenter",
                ],
                parameters=[
                    _write_node_params_file(
                        {
                            locator_specs[0]["node"]: sam3_locator_params,
                            "openral_segmenter": segmenter_params,
                        }
                    )
                ],
                additional_env=otel_env,
                output="screen",
            )
        else:
            segmenter = LifecycleNode(
                package="openral_perception_ros",
                executable="segmenter_node.py",
                name="openral_segmenter",
                namespace="",
                parameters=[segmenter_params],
                additional_env=otel_env,
                output="screen",
            )
        extra_nodes.append(segmenter)
        # Station mode: configured only on a mobile base with tracking on; the runner
        # activates it per manipulation skill (`station_perception_nodes`).
        autostart.append(
            _poll_autostart(
                "openral_segmenter",
                120.0,
                target="inactive" if "openral_segmenter" in station_nodes else "active",
            )
        )

    instance_cells = LaunchConfiguration("instance_cells").perform(context).lower() in (
        "1",
        "true",
        "yes",
    )
    if instance_cells and object_tracking == "off":
        from openral_core.exceptions import ROSConfigError

        raise ROSConfigError(
            "instance_cells=true needs the object tracker (object_tracking tracking | on); "
            "it is sim-only like the tracker (pro#51, Safety-WG review owed)."
        )
    if object_tracking != "off":
        # Issue #418: the Layer-2 object tracker (packages/world_state/README.md).
        tracker = LifecycleNode(
            package="openral_world_state",
            executable="object_tracker_node",
            name="openral_object_tracker",
            namespace="",
            parameters=[
                {
                    "robot_yaml": robot_yaml,
                    "mode": object_tracking,
                    # Station mode: start with the station perception off (held payloads
                    # only); the runner switches it on per manipulation skill.
                    "station_perception_initially_on": not station,
                    "hal_mode": hal_mode,
                    "cameras": list(tracked_cameras),
                    "cell_m": _octomap_resolution(hal_mode),
                    "grounding_wait_s": float(
                        LaunchConfiguration("grounding_wait_s").perform(context)
                    ),
                    "grounding_required": LaunchConfiguration("grounding_required")
                    .perform(context)
                    .lower()
                    in ("1", "true", "yes"),
                    "released_clear_timeout_s": tracked_release_timeout_s,
                    "release_dwell_s": RELEASE_DWELL_S,
                    # The kernel's hand-link set: one wrist definition for both.
                    "wrist_links": workspace_contact_wrist_links,
                    # The scene's jaw conversion, the HAL's (`jaw_position_maps`).
                    "gripper_convention": gripper_convention,
                    "gripper_sign_only": gripper_sign_only,
                    "object_queries_json": object_queries_json,
                    # The station's declared place zones: the region of a place
                    # declaration naming one (`TrackerSession.place_region`).
                    "place_zones_json": place_zones_json,
                    # ... and the reach a same-slot candidate set is chosen in: the world
                    # map's coverage ball (tracking always composes the octomap leg).
                    "zone_reach_center": list(coverage.centre) if coverage else [0.0, 0.0, 0.0],
                    "zone_reach_radius_m": coverage.radius if coverage else 0.0,
                    "declared_object_catalog_json": declared_object_catalog_json,
                    "object_surface_model_json": object_surface_model_json,
                    # The declared static geometry (the kernel's cells file): a body wholly
                    # inside it is the declared wall, not a foreign object, in the SPLIT test.
                    "static_cells_file": (
                        _static_points_file(
                            static_geometry_file, _octomap_resolution(hal_mode), kernel_cells=True
                        )
                        if static_geometry_file
                        else ""
                    ),
                    # The first on-demand locator, if any; none = seeds and refreshes only.
                    "locate_service": (
                        f"/openral/perception/{locator_specs[0]['segment']}/locate_in_view"
                        if locator_specs
                        else ""
                    ),
                    # The scene carrier's boxes, never in the map (#844): the support under
                    # what it carries.
                    **_tracker_carrier_support(peer_backend_options),
                    "joint_states_topic": runtime_joint_states_topic or "/joint_states",
                    "locate_contrast_labels": _locate_contrast_labels(locator_specs),
                    "instance_cells": instance_cells,
                    "use_sim_time": use_sim_time,
                }
            ],
            additional_env=otel_env,
            output="screen",
        )
        extra_nodes.append(tracker)
        autostart.append(_poll_autostart("openral_object_tracker", 60.0))
        if instance_cells:
            # EXPERIMENT (pro#51, sim-only): SAM2.1 video masks of the tracker's TARGET /
            # DESTINATION tracks lifted to voxel cells on /openral/instance_cells.
            # ponytail: one camera (the first tracked); fuse per camera if a scene needs two.
            extra_nodes.append(
                LifecycleNode(
                    package="openral_world_state",
                    executable="instance_mask_propagator_node",
                    name="openral_instance_mask_propagator",
                    namespace="",
                    arguments=["--camera", tracked_cameras[0]],
                    parameters=[{"use_sim_time": use_sim_time}],
                    additional_env=otel_env,
                    output="screen",
                )
            )
            # configure loads SAM2.1 (two models, a cold HF cache downloads them).
            autostart.append(_poll_autostart("openral_instance_mask_propagator", 300.0))

    if enable_reward_monitor:
        # Reward monitor runs PARALLEL to the VLA (not a lifecycle/VRAM
        # peer the reasoner frees before a policy; it stays co-active). Plain Node:
        # subscribes the agentview RGB stream, buffers a rolling window, loads
        # the reward backend from the manifest, and serves
        # /openral/perception/query_task_progress for the reasoner to poll.
        reward_manifest = reward_monitor_manifest or str(
            pathlib.Path(_RSKILLS_DIR) / "robometer-4b" / "rskill.yaml"
        )
        # Resolve the camera the monitor scores: the first RGB camera that publishes on
        # this deploy (manifest order; on a real cell only bound cameras), so Robometer
        # follows the same default view order as the deploy graph; do not special-case wrist.
        from openral_core.exceptions import ROSConfigError

        # From the cameras that publish on this deploy (a bound camera on a real cell).
        reward_camera = next((s.name for s in publishing if s.modality == "rgb"), "")
        if not reward_camera:
            raise ROSConfigError(
                f"reward monitor enabled but robot {description.name!r} has no RGB camera "
                f"that publishes on this deploy (hal_mode={hal_mode})"
            )
        reward_image_topic = camera_topic(reward_camera)
        reward_monitor = Node(
            package="openral_perception_ros",
            executable="reward_monitor_node.py",
            name="openral_reward_monitor",
            namespace="",
            parameters=[
                {
                    "manifest_path": reward_manifest,
                    "image_topic": reward_image_topic,
                    "task": reward_monitor_task,
                    "score_window_s": reward_monitor_score_window_s,
                    # When the critic producer is also up, feed it real
                    # Robometer progress as a CriticScore stream (else stay query-only).
                    "enable_critic_score": enable_critic,
                    # 2026-06-29 — only score while a VLA is executing (the reasoner
                    # publishes /openral/reward/active around each execute_rskill), so
                    # the reward VLM doesn't grind on an idle scene and the Tier-C
                    # watchdog isn't fed idle noise.
                    "gate_scoring_on_execution": True,
                    "use_sim_time": use_sim_time,
                }
            ],
            additional_env=otel_env,
            output="screen",
        )
        extra_nodes.append(reward_monitor)

    if enable_scene_vlm:
        # Scene VLM runs PARALLEL to the VLA, like the reward monitor: it is a
        # read-only reasoning aid that publishes nothing continuously and answers
        # only on demand, so it is NOT a lifecycle/VRAM peer the reasoner frees
        # before dispatching a policy.
        #
        # Every publishing RGB camera is offered, not just the first: the reasoner
        # picks a viewpoint by camera id per query ("is the bowl on the shelf?"
        # wants a different view than "did the gripper close?"), and the node
        # caches each stream's latest frame precisely so it can answer about any
        # of them. The detector leg above resolves cameras the same way.
        scene_vlm_cameras = [
            f"{s.name}={camera_topic(s.name)}" for s in publishing if s.modality == "rgb"
        ]
        if not scene_vlm_cameras:
            from openral_core.exceptions import ROSConfigError

            # The node has no default camera (ADR-0108); refuse here, at launch, rather
            # than let it die at start-up behind a graph that otherwise came up.
            raise ROSConfigError(
                f"scene VLM enabled but robot {description.name!r} has no RGB camera that "
                f"publishes on this deploy (hal_mode={hal_mode})"
            )
        scene_vlm_params: dict[str, object] = {
            "manifest_path": scene_vlm_manifest
            or str(pathlib.Path(_RSKILLS_DIR) / "qwen35-4b-nf4" / "rskill.yaml"),
            "use_sim_time": use_sim_time,
        }
        scene_vlm_params["cameras"] = scene_vlm_cameras
        scene_vlm_params["primary_camera"] = scene_vlm_cameras[0].split("=", 1)[0]
        extra_nodes.append(
            Node(
                package="openral_perception_ros",
                executable="scene_vlm_node.py",
                name="openral_scene_vlm",
                namespace="",
                parameters=[scene_vlm_params],
                additional_env=otel_env,
                output="screen",
            )
        )

    if enable_completion_check:
        needs_vlm = completion_check_judge != "reasoner"
        if not (enable_reward_monitor and enable_critic and (enable_scene_vlm or not needs_vlm)):
            from openral_core.exceptions import ROSConfigError

            # Its trigger is the reward monitor's success stream (published only with the
            # critic leg); a scene_vlm judge needs the scene VLM: without them it never checks.
            raise ROSConfigError(
                "enable_completion_check requires enable_reward_monitor, enable_critic and, "
                "for completion_check_judge=scene_vlm, enable_scene_vlm"
            )
        extra_nodes.append(
            Node(
                package="openral_reasoner_ros",
                executable="completion_check_node.py",
                name="openral_completion_check",
                namespace="",
                parameters=[
                    {
                        # Every camera the scene VLM answers about must say yes.
                        "cameras": [s.name for s in publishing if s.modality == "rgb"],
                        "judge": completion_check_judge,
                        # Same rule as the reasoner's completion_camera_flip_180.
                        "flip_180": os.environ.get("OPENRAL_DASHBOARD_FLIP_180", "")
                        not in ("", "0", "false", "False"),
                        "use_sim_time": use_sim_time,
                    }
                ],
                additional_env=otel_env,
                output="screen",
            )
        )

    if enable_critic:
        # Tier-C critic producer. Plain Node co-active with the graph:
        # subscribes /openral/critic/score (any reward model — Robometer, a future
        # SARM — publishes there), routes each sample through a CriticWatchdogGroup,
        # and emits a Tier-C FailureTrigger on /openral/failure/critic on a stall.
        critic_producer = Node(
            package="openral_reasoner_ros",
            executable="critic_producer_node.py",
            name="openral_critic_producer",
            namespace="",
            parameters=[
                {
                    "stall_patience": int(critic_stall_patience),
                    "use_sim_time": use_sim_time,
                }
            ],
            additional_env=otel_env,
            output="screen",
        )
        extra_nodes.append(critic_producer)

    # Deploy memory bundle: seed the saved 2D occupancy grid.
    # When ``map_path`` points at a nav2 ``map.yaml`` AND live SLAM isn't already
    # owning ``/map``, bring up a standalone nav2 ``map_server`` that latches ``/map``
    # (TRANSIENT_LOCAL) from the first tick, so the nav costmap + the reasoner's
    # occupancy-grid-refined approach-pose grid have the saved prior immediately. With
    # SLAM on, slam_toolbox / cuVSLAM owns ``/map`` and we skip the seed to avoid two
    # publishers. The grid stays advisory: the C++ kernel keeps its own ephemeral
    # collision grid; this map never feeds it.
    # A platform that owns navigation owns /map too (ADR-0127): no OpenRAL map_server.
    if map_path and not enable_slam and not platform_owned_nav:
        map_server = LifecycleNode(
            package="nav2_map_server",
            executable="map_server",
            name="openral_map_server",
            namespace="",
            parameters=[
                {
                    "yaml_filename": map_path,
                    "topic_name": "map",
                    "frame_id": "map",
                    "use_sim_time": use_sim_time,
                }
            ],
            output="screen",
        )
        extra_nodes.append(map_server)
        autostart += _autostart_lifecycle(map_server, "openral_map_server")

    nodes: list[LaunchDescriptionEntity] = [
        safety_kernel,
        # Independent E-stop producers; never conditional on an opt-in flag,
        # on hal_mode, or on the dashboard being up (CLAUDE.md section 3).
        deadman_watchdog,
        hardware_estop,
        human_estop_forwarder,
        compliance_recorder,
        runtime,
        hal,
        *extra_nodes,
    ]
    if enable_reasoner:
        nodes[2:2] = [reasoner, prompt_router]
    # Dashboard is opt-out (default on). ``openral deploy sim --no-dashboard``
    # threads ``enable_dashboard:=false`` to skip the spawn entirely —
    # useful for headless CI and avoids the
    # ``[Errno 98] address already in use`` collision that would occur
    # if a previous run's dashboard still holds the port.
    if enable_dashboard:
        nodes.insert(0, dashboard)

    # Read-only Foxglove live-scene bridge. Off by default;
    # ``openral deploy sim --foxglove`` opts in.
    #
    # STALE-BRIDGE ORDERING (VERIFICATION.md "Stale-bridge
    # gotcha"): foxglove-sdk-cpp v0.18.0 advertises channels when a topic is
    # first seen, but if the publisher disappears and reappears (e.g. because the
    # bridge starts before the topic producer) the channel is re-advertised but
    # no data flows. Wrapping the bridge in a TimerAction(period=5.0) ensures it
    # starts AFTER the topic producers (HAL, SLAM, octomap, robot_state_publisher)
    # have had time to advertise their topics on the ROS graph.
    if enable_foxglove:
        foxglove_bridge_node = Node(
            package="foxglove_bridge",
            executable="foxglove_bridge",
            name="openral_foxglove_bridge",
            output="screen",
            parameters=[
                {
                    "address": "127.0.0.1",
                    "port": int(foxglove_port),
                    "tls": False,
                    "capabilities": READ_ONLY_CAPABILITIES,
                    # What a viewer may fetch to draw the URDF. Upstream's
                    # default refuses a dot in a directory segment, which
                    # rejects every versioned asset path — see topics.py.
                    "asset_uri_allowlist": ASSET_URI_ALLOWLIST,
                    "topic_whitelist": BUCKET1_TOPIC_WHITELIST,
                    # Keep the upstream 10 MB send buffer for camera frames.
                    "send_buffer_limit": 10_000_000,
                    "max_qos_depth": 10,
                    "include_hidden": False,
                    # Graph-wide clock domain (see _resolve_clock_origin).
                    "use_sim_time": use_sim_time,
                }
            ],
            additional_env=_foxglove_asset_env(
                robot_description_xml, {**robot_mesh_packages, **_sim_scene_package(hal_mode)}
            ),
        )
        nodes.append(TimerAction(period=5.0, actions=[foxglove_bridge_node]))

        layout_path = _write_foxglove_layout(
            bound_rgb_camera_names, description.name, description.base_frame
        )
        if layout_path is not None:
            print(
                f"[deploy_e2e] foxglove: ws://127.0.0.1:{foxglove_port} — import the "
                f"scene-matched layout from {layout_path} "
                f"(cameras: {', '.join(bound_rgb_camera_names)})",
                flush=True,
            )

        from openral_hal.depth_cloud import is_depth_sensor

        # Every cloud a viewer may draw, each re-published thinned: the sim depth cameras',
        # the deploy's own cloud (an estimated-depth RGB camera's, or a pinned driver
        # topic; octomap_cloud_topic is resolved by now when octomap runs), and the self
        # filter's colour cloud.
        camera_cloud_topics = list(
            dict.fromkeys(
                [
                    *(
                        camera_topic(sensor.name, CameraTopicKind.POINTS)
                        for sensor in description.sensors
                        if is_depth_sensor(sensor)
                    ),
                    *(
                        [camera_topic(estimated_depth_camera, CameraTopicKind.POINTS)]
                        if estimated_depth_camera
                        else []
                    ),
                    *([octomap_cloud_topic] if octomap_cloud_topic else []),
                    *([_SELF_FILTERED_RGB_CLOUD_TOPIC] if self_filter_rgb else []),
                ]
            )
        )
        # Bucket-2 converter. The layout's voxel panels read
        # `/openral/world_voxels_cloud`, a `sensor_msgs` re-publication of the
        # custom `openral_msgs/OccupancyVoxels` — Foxglove renders the standard
        # type natively and the custom one not at all. Nothing else in the
        # graph produces it, so without this the panels sit empty on every
        # deploy while the underlying world state is perfectly healthy.
        # It also draws `/openral/attachment_state` (held payload primitives,
        # grasp/place regions) on `/openral/viz/attachments`, posed on the attach
        # link's TF frame — so it gets the octomap bridge's `attach_link_tf_frames`
        # renames (omitted when empty: an empty list has no ROS param type).
        # Read-only viz: it subscribes and publishes viz topics, and actuates
        # nothing.
        nodes.append(
            Node(
                package="openral_foxglove_bringup",
                executable="bucket2_markers",
                name="openral_bucket2_markers",
                output="log",
                parameters=[
                    {
                        "use_sim_time": use_sim_time,
                        **(
                            {"attach_link_tf_frames": attach_link_tf_frames}
                            if attach_link_tf_frames
                            else {}
                        ),
                        # Each cloud above, re-published thinned for viewers on its
                        # viz_cloud_topic (a 1080p ZED is 33 MB a frame).
                        **(
                            {"camera_cloud_topics": camera_cloud_topics}
                            if camera_cloud_topics
                            else {}
                        ),
                        # Declared static geometry, drawn on /openral/viz/static_geometry
                        # in the manifest base frame it is declared in (#349).
                        **(
                            {
                                "static_geometry_file": static_geometry_file,
                                "base_frame": description.base_frame,
                            }
                            if static_geometry_file
                            else {}
                        ),
                    }
                ],
                additional_env=otel_env,
            )
        )

    if (
        (station and description.arms_down_pose)
        or approach_skill_id == _MOVEIT_SKILL_ID
        or _moveit_skill_runs_on(description)
    ):
        # The arms' move home, a MoveIt approach and the reasoner's rskill-moveit goals are
        # planned by MoveIt around the kernel's voxels: every deploy that may send one.
        nodes.extend(
            _moveit_home_nodes(description, robot_yaml, runtime_joint_states_topic, use_sim_time)
        )

    if hal_mode == "real":
        ended = _EndRecord(
            UnplannedEndRecord(
                description.name,
                unit_identity.serial,
                path=LaunchConfiguration("unplanned_end_file").perform(context) or None,
            )
        )
        # The graph outlives these on a real robot (ending it could drop an arm), and then a
        # person's Ctrl+C is not a planned end any more.
        needed = {
            safety_kernel: "the safety kernel",
            hal: "the robot's driver",
            runtime: "the skill runner",
        }
        return [*ended.entities(needed), *nodes, *autostart]
    return [*nodes, *autostart]


def generate_launch_description() -> LaunchDescription:
    """Robot-agnostic deploy-sim launch graph; resolves args via OpaqueFunction."""
    args = [
        DeclareLaunchArgument(
            "robot_yaml",
            description="Absolute path to robots/<robot_id>/robot.yaml.",
        ),
        DeclareLaunchArgument(
            "hal_package",
            description="ament package providing the HAL lifecycle node.",
        ),
        DeclareLaunchArgument(
            "hal_executable",
            description="Executable name inside ``hal_package``.",
        ),
        DeclareLaunchArgument(
            "hal_node_name",
            description=(
                "Fully-qualified node name the HAL registers under; drives lifecycle transitions."
            ),
        ),
        DeclareLaunchArgument(
            "hal_params_file",
            description=(
                "YAML parameter file for the HAL (``/**`` wildcard); the CLI "
                "always writes one, even when empty."
            ),
        ),
        DeclareLaunchArgument(
            "workcell_json",
            default_value="",
            description="DeployScene JSON carrying deploy-time safety/ACM overrides.",
        ),
        DeclareLaunchArgument(
            "place_declaration_json",
            default_value="",
            description=(
                "Serialized openral_core.PlaceDeclaration (ADR-0097) the "
                "skill_runner scopes to each goal it dispatches, for a direct "
                "dispatch with no reasoner in the loop. Empty = no "
                "declaration; no place-phase support-contact witness can arm."
            ),
        ),
        DeclareLaunchArgument(
            "grasp_declaration_json",
            default_value="",
            description=(
                "Serialized openral_core.GraspDeclaration (real pick-and-place "
                "design §2.1) the skill_runner scopes to each goal it "
                "dispatches. Empty = no declaration, no grasp exemption."
            ),
        ),
        DeclareLaunchArgument(
            "success_conditions_json",
            default_value="",
            description=(
                "Serialized {prompt: openral_core.SuccessCondition} (issue #635): the "
                "skill_runner judges a goal by the one its prompt names, unless the goal "
                "carries its own. Empty = none: a policy run's task outcome is unknown."
            ),
        ),
        DeclareLaunchArgument(
            "instance_cells",
            default_value="false",
            description=(
                "DeployRuntime.instance_cells (EXPERIMENT, pro#51): run the instance mask "
                "propagator beside the object tracker, which fits its target / destination "
                "boxes to the SAM2 video masks' voxel cells. Needs object_tracking not off; "
                "sim-only, Safety-WG review owed."
            ),
        ),
        DeclareLaunchArgument(
            "object_tracking",
            default_value="off",
            description=(
                "DeployRuntime.object_tracking (issue #418): off | tracking | on. Not off: "
                "the Layer-2 object tracker runs (needs octomap, the vision attachment leg "
                "and grounding_wait_s), owns /openral/attachment_state and measures the "
                "grasp (tracking only), place and workspace regions; sim-only until "
                "Safety-WG review; on also needs exemption_provider (ADR-0121). Also passed "
                "to the skill runner and the reasoner."
            ),
        ),
        DeclareLaunchArgument(
            "release_rskill_after_goal",
            default_value="false",
            description="DeployRuntime.release_rskill_after_goal: unload the policy after a goal.",
        ),
        DeclareLaunchArgument(
            "grounding_wait_s",
            default_value="",
            description="DeployRuntime.grounding_wait_s; required when object_tracking is on.",
        ),
        DeclareLaunchArgument(
            "grounding_required",
            default_value="false",
            description="DeployRuntime.grounding_required (issue #418).",
        ),
        DeclareLaunchArgument(
            "object_tracking_cameras",
            default_value="",
            description=(
                "Comma-separated depth cameras the object tracker uses (each also gets a "
                "robot mask). Empty = every publishing depth camera."
            ),
        ),
        DeclareLaunchArgument(
            "tracked_release_timeout_s",
            default_value=str(RELEASED_CLEAR_TIMEOUT_S),
            description=(
                "One value for the kernel's tracked_release_timeout_s, the voxel bridge's "
                "released_clear_timeout_s and the object tracker's: how long a released "
                "tracked binding stays frozen on the wire (issue #418)."
            ),
        ),
        DeclareLaunchArgument(
            "object_queries_json",
            default_value="",
            description=(
                "JSON list of openral_core.ObjectQuery (issue #418) the skill_runner "
                "attaches to each goal's grasp (TARGET/CONTEXT) and place (DESTINATION) "
                "declaration when object tracking is on. Empty = none."
            ),
        ),
        DeclareLaunchArgument(
            "nav_goals_json",
            default_value="",
            description=(
                "JSON list of openral_core.NavGoal (DeployScene.nav_goals, ADR-0133): the "
                "cell's named navigation goals in the map frame. The reasoner seeds each as a "
                "spatial-memory place (resolve_place, its context). Empty = none."
            ),
        ),
        DeclareLaunchArgument(
            "place_zones_json",
            default_value="",
            description=(
                "JSON list of openral_core.PlaceZone (DeployScene.place_zones): named place "
                "zones on fixed station furniture. The skill_runner's goal-scope place "
                "declaration names the one the prompt names; the object tracker publishes its "
                "box as the place region while a payload is held. Empty = none."
            ),
        ),
        DeclareLaunchArgument(
            "declared_object_catalog_json",
            default_value="",
            description=(
                "Validated authored USD object/workspace catalog JSON forwarded to the object "
                "tracker; empty = no external declarations."
            ),
        ),
        DeclareLaunchArgument(
            "object_surface_model_json",
            default_value="",
            description=(
                "Validated ObjectSurfaceModelConfig JSON for observation-only surface "
                "registration; empty = disabled."
            ),
        ),
        DeclareLaunchArgument(
            "approach_skill_id",
            default_value="",
            description=(
                "MoveIt approach rSkill URI (e.g. "
                "OpenRAL/rskill-moveit-multi-motion) the skill_runner dispatches to "
                "plan a collision-free motion to each skill's starting_pose. "
                "Empty = kernel-checked joint ramp."
            ),
        ),
        DeclareLaunchArgument(
            "preload_rskill_id",
            default_value="",
            description=(
                "rSkill the skill_runner resolves and loads right after "
                "activation (worker thread), so the first goal finds it "
                "GPU-resident instead of paying a multi-minute cold load "
                "inside the deadman watchdog's first-chunk window. Goals "
                "are rejected until rskill_runner.preload_done is logged. "
                "Empty = no preload."
            ),
        ),
        DeclareLaunchArgument(
            "preload_rskill_revision",
            default_value="",
            description=(
                "Hub revision pinned for preload_rskill_id; part of the "
                "resident key, so it must equal the revision later goals "
                "send. Empty = the unpinned default revision."
            ),
        ),
        DeclareLaunchArgument(
            "preload_prompt",
            default_value="",
            description=(
                "Prompt the preload warms the policy with. The skill stays "
                "resident per (rskill_id, revision); each goal's own prompt "
                "is passed to it per step, so a different goal prompt does "
                "not reload it."
            ),
        ),
        DeclareLaunchArgument(
            "dataset_out",
            default_value="",
            description=(
                "When set, record the deploy session (proprio + "
                "action + camera frames + episode markers) to this rosbag2 "
                "mcap path. Convert offline with `openral dataset from-bag`. "
                "Empty disables recording."
            ),
        ),
        DeclareLaunchArgument(
            "deploy_config",
            default_value="",
            description=(
                "Path to the DeployScene YAML (`openral deploy sim` and "
                "`openral deploy run` both forward it). Sets the HAL "
                "autostart budget from `backend_options.boot_timeout_s` "
                "and merges scene `sensors:` into the camera set. On "
                "hal_mode:=real only, the runtime node also opens one "
                "SensorReader per deploy-bound SensorSpec (robot "
                "manifest + scene `sensors:`) and publishes each "
                "camera onto its openral_core.camera_topic(<name>) (the "
                "real-hardware counterpart of the sim HAL's "
                "SimSensorBridge); in sim the HAL bridge stays the only "
                "camera source."
            ),
        ),
        DeclareLaunchArgument(
            "dataset_repo_id",
            default_value="",
            description="repo_id for the recorded dataset.",
        ),
        DeclareLaunchArgument(
            "dataset_license",
            default_value="CC-BY-4.0",
            description="SPDX license carried into `openral dataset from-bag`.",
        ),
        DeclareLaunchArgument(
            "dashboard_port",
            default_value="4318",
            description="OTLP/HTTP port for the dashboard child.",
        ),
        DeclareLaunchArgument(
            "reasoner_model",
            # Default to the curated gpt-5.5 registry entry: in live deploy testing it
            # was the most reliable at decomposing a collective operator goal into
            # grounded subtasks (glm-5.2 over-located and never decomposed). Needs
            # OPENRAL_REASONER_API_KEY in the environment; an explicit model-first env
            # still wins.
            default_value=os.environ.get("OPENRAL_REASONER_MODEL") or "gpt-5.5",
            description="OPENRAL_REASONER_MODEL registry key for the reasoner node.",
        ),
        DeclareLaunchArgument(
            "reasoner_endpoint",
            default_value=os.environ.get("OPENRAL_REASONER_ENDPOINT") or "",
            description=(
                "Optional OPENRAL_REASONER_ENDPOINT override — a named endpoint "
                "(openrouter / ollama / ollama_cloud / vllm / gemini / xai / deepseek / "
                "huggingface / anthropic) or a URL. Empty uses the curated model's registry "
                "default."
            ),
        ),
        DeclareLaunchArgument(
            "spatial_memory_path",
            default_value="",
            description=(
                "Absolute path to a persisted, hierarchical scene graph "
                "(SceneGraph JSON). When set, the reasoner loads it into a "
                "SpatialMemory and offers the read-only recall_object / "
                "resolve_place query tools against the preloaded map. Empty = "
                "disabled."
            ),
        ),
        DeclareLaunchArgument(
            "object_memory_path",
            default_value="",
            description=(
                "Absolute path the world-state object memory is saved to and "
                "restored from (SceneGraph JSON, map frame). On start every "
                "restored object is uncertain until a fresh observation confirms "
                "or removes it. Empty = no persistence."
            ),
        ),
        DeclareLaunchArgument(
            "spatial_memory_ingest",
            default_value="false",
            description=(
                "When true, the reasoner accumulates a durable "
                "SpatialMemory live from the object-detection producer's "
                "WorldState.detected_objects (auto-creating an empty backend "
                "if no spatial_memory_path was preloaded), so recall_object "
                "recalls what the robot has actually seen. Default false."
            ),
        ),
        DeclareLaunchArgument(
            "memory_md_path",
            default_value="",
            description=(
                "Absolute path to the self-maintained MEMORY.md "
                "(the deploy memory bundle's narrative/semantic modality). When "
                "set, the reasoner loads it as the ## MEMORY context block and "
                "offers the memory_write / memory_search tools. Empty = disabled."
            ),
        ),
        DeclareLaunchArgument(
            "map_path",
            default_value="",
            description=(
                "Absolute path to a saved nav2 map.yaml "
                "(the bundle's 2D occupancy-grid modality). When set and SLAM is "
                "off, a standalone nav2 map_server latches /map from the saved "
                "map so the costmap + the occupancy-grid-refined approach grid have the prior at "
                "boot. With SLAM on it is ignored (SLAM owns /map). Empty = "
                "disabled."
            ),
        ),
        DeclareLaunchArgument(
            "hal_mode",
            default_value="sim",
            description=(
                "Deploy path the reasoner's action-mode palette "
                "gate matches against: ``sim`` (digital-twin; the scene's "
                "robosuite OSC controller synthesises cartesian/OSC modes) "
                "admits cartesian skills, ``real`` admits only the robot's "
                "declared ``supported_control_modes``. ``openral deploy sim`` "
                "passes ``sim``; ``openral deploy run`` passes ``real``."
            ),
        ),
        DeclareLaunchArgument(
            "hardware_estop_device",
            default_value="",
            description=(
                "Device path of the hardware E-stop this host owns -- a GPIO "
                "chip (``/dev/gpiochip0``) or a USB-HID pendant. NOTE: this tree "
                "ships no vendor pendant driver and the launch always spawns the "
                "base hardware_estop_node, so today ANY non-empty value fails "
                "configure; the argument exists for a vendor overlay. "
                "(``/dev/input/by-id/...``). Empty (the default) declares "
                "that there is NO hardware E-stop here: the node is still "
                "spawned, refuses to configure, and logs that fact, so the "
                "absence is visible instead of assumed. Declaring a path that "
                "is not present on the host fails the same way. Note that a "
                "present path is still not enough on its own -- the base "
                "``HardwareEstopNode`` is not a driver, so a vendor subclass "
                "must supply the device read."
            ),
        ),
        DeclareLaunchArgument(
            "gripper_convention",
            default_value="",
            description=(
                "Gripper encoding the simulated scene's environment consumes, "
                "resolved by the CLI from the scene registry. The safety kernel "
                "bounds GRIPPER_* chunks by this convention's range and the runner "
                "refuses a skill that emits another one. Empty: each end "
                "effector's own command_convention (real robots, bare twins)."
            ),
        ),
        DeclareLaunchArgument(
            "gripper_sign_only",
            default_value="false",
            description=(
                "Whether the simulated scene's gripper follows only its command's sign "
                "(SCENES.register gripper_sign_only: RoboCasa, LIBERO), resolved by the CLI. "
                "The object tracker then derives no ATTACH from commands (the HAL's trigger does)."
            ),
        ),
        DeclareLaunchArgument(
            "clock_origin",
            default_value="host_wall",
            description=(
                "OpenRAL ClockAuthority origin resolved by the CLI: "
                "``simulation`` means the HAL publishes sim elapsed time on "
                "ROS ``/clock`` and the launch maps the graph to "
                "``use_sim_time=true``; ``host_wall`` means ROS system time "
                "and no OpenRAL ``/clock`` publisher. Operators should not "
                "toggle ROS ``use_sim_time`` directly."
            ),
        ),
        DeclareLaunchArgument(
            "enable_slam",
            default_value="false",
            description=(
                "Bring up SLAM as a background service. The "
                "backend is chosen by ``slam_backend``. Auto-transitions to "
                "INACTIVE (lidar backend); the Reasoner promotes to ACTIVE "
                "via LifecycleTransitionTool. Requires the openral_slam_bringup "
                "package built in the workspace (+ ros-${ROS_DISTRO}-slam-toolbox "
                "for the lidar backend / the operator's Isaac ROS install for "
                "the visual backend)."
            ),
        ),
        DeclareLaunchArgument(
            "slam_backend",
            default_value="lidar",
            description=(
                "SLAM backend composed when ``enable_slam`` is "
                "true: ``lidar`` (slam_toolbox, needs /scan), ``visual`` "
                "(cuVSLAM, camera-based, for lidar-less robots), or ``none``. "
                "Normally resolved upstream by deploy_sim.py from "
                "``RobotCapabilities`` (``has_lidar`` / ``has_vision_slam``); "
                "defaults to ``lidar`` to preserve the legacy lidar-only behaviour."
            ),
        ),
        DeclareLaunchArgument(
            "slam_visual_impl",
            default_value="isaac_ros",
            description=(
                "Which cuVSLAM engine the ``visual`` backend composes: "
                "``isaac_ros`` (composable isaac_ros_visual_slam C++ node, needs "
                "the Isaac ROS apt stack) or ``pycuvslam`` (in-process PyCuVSLAM "
                "wheel, rectified stereo only). Ignored unless ``slam_backend`` is "
                "``visual``. From DeployRuntime.slam_visual_impl; defaults to "
                "``isaac_ros``."
            ),
        ),
        DeclareLaunchArgument(
            "slam_stereo_cameras",
            default_value="",
            description=(
                "Optional ``<left>,<right>`` camera names for the visual SLAM "
                "stereo rig; each maps to openral_core.camera_topic(<name>) "
                "(+ camera_info). Required by the stereo visual impls, whose "
                "camera topics carry no default."
            ),
        ),
        DeclareLaunchArgument(
            "slam_mono_camera",
            default_value="",
            description=(
                "Optional single RGB camera name for the visual SLAM **mono "
                "RGBD** path (pycuvslam only): auto-composes the DA3 depth "
                "provider + nvblox so one camera yields pose + occupancy grid + "
                "voxels. From DeployRuntime.slam_mono_camera; mutually exclusive "
                "with slam_stereo_cameras. Empty → stereo/multi-camera."
            ),
        ),
        DeclareLaunchArgument(
            "estimated_depth_camera",
            default_value="",
            description=(
                "RGB camera whose estimated depth feeds the world-collision map "
                "(sidecar on ZMQ :5772 + depth provider; its cloud becomes octomap's "
                "input). From DeployRuntime.estimated_depth_camera. Empty = off. "
                "REFUSED whenever the robot or the scene has any measured depth or "
                "point-cloud sensor, sim and real, no override: an estimate never "
                "replaces a measurement."
            ),
        ),
        DeclareLaunchArgument(
            "estimated_depth_rskill",
            default_value="",
            description=(
                "kind: depth_estimator rSkill for estimated_depth_camera: a rskills/ "
                "directory name or an rskill.yaml path. From "
                "DeployRuntime.estimated_depth_rskill. Empty = "
                f"{_ESTIMATED_DEPTH_RSKILL} (DA3METRIC-LARGE)."
            ),
        ),
        DeclareLaunchArgument(
            "slam_depth_sidecar_autostart",
            default_value="true",
            description=(
                "Spawn the depth sidecar (DA3-SMALL rSkill, ZMQ :5771) alongside the mono "
                "RGBD graph. From DeployRuntime.slam_depth_sidecar_autostart; "
                "false = operator-run/shared sidecar. Ignored without "
                "slam_mono_camera."
            ),
        ),
        DeclareLaunchArgument(
            "enable_nav2",
            default_value="false",
            description=(
                "Bring up the Nav2 navigation stack so the "
                "``OpenRAL/rskill-nav2-mobile_base-navigate_to_pose-none`` wrapped-action "
                "rSkill has a ``/navigate_to_pose`` server to dispatch "
                "to. Nav2 auto-activates (lifecycle_manager_navigation "
                "drives its sub-nodes to ACTIVE); the Reasoner triggers "
                "it by dispatching the rSkill, not by lifecycle "
                "transition. Requires ros-${ROS_DISTRO}-nav2-bringup "
                "+ the openral_nav2_bringup package."
            ),
        ),
        DeclareLaunchArgument(
            "enable_octomap",
            default_value="false",
            description=(
                "Bring up the world-collision perception leg: "
                "octomap_server (3-D OcTree from the HAL's depth "
                "PointCloud2) + the openral_octomap_bridge "
                "(octree → /openral/world_voxels), and enable the C++ "
                "safety kernel's capsule-vs-voxel world-collision check. "
                "Requires ros-${ROS_DISTRO}-octomap-server + the "
                "openral_octomap_bridge package built, and a robot whose "
                "manifest declares a depth SensorSpec."
            ),
        ),
        DeclareLaunchArgument(
            "enable_octomap_kernel_check",
            default_value="true",
            description=(
                "When False, the octomap perception leg still "
                "publishes /openral/world_voxels (so the world-state object-lift "
                "works), but the C++ safety kernel's capsule-vs-voxel check stays "
                "OFF (its --no-enable-octomap posture: envelope + self-collision "
                "only). Lets perception use the world map without the dense-scene "
                "false-positive E-stop. Default True preserves the bundled behaviour. "
                "Never weakens the kernel below the --no-enable-octomap baseline."
            ),
        ),
        DeclareLaunchArgument(
            "static_geometry_file",
            default_value="",
            description=(
                "Declared static geometry (StaticGeometry YAML, absolute path): walls, shelf "
                "frame, table, tote shell in base_frame. Sampled a quarter cell apart and "
                "marked occupied in every published world grid by the octomap bridge, so a "
                "fixture the camera has not seen still stops an arm. Needs enable_octomap. "
                "Empty (default) = off."
            ),
        ),
        DeclareLaunchArgument(
            "map_static_geometry_file",
            default_value="",
            description=(
                "Declared static geometry fixed in the SLAM map frame (StaticGeometry YAML, "
                "absolute path): the racks a mobile robot drives between. Sampled as "
                "static_geometry_file; the octomap bridge moves the points into base_frame "
                "through TF on every grid and publishes no grid while map -> base is "
                "unavailable. Needs enable_octomap. Empty (default) = off."
            ),
        ),
        DeclareLaunchArgument(
            "octomap_cloud_topic",
            default_value="",
            description=(
                "Depth PointCloud2 topic octomap_server consumes "
                "(``cloud_in`` remap). Empty (default) derives, in sim, "
                "the ``points`` camera topic of the manifest's one depth "
                "sensor with intrinsics — the sim sensor bridge's cloud. "
                "Required on real hardware (the depth driver's topic): "
                "octomap refuses to start without it."
            ),
        ),
        DeclareLaunchArgument(
            "world_voxel_deadline_s",
            default_value="",
            description=(
                "How long the safety kernel trusts the last /openral/world_voxels grid "
                "(DeployRuntime.world_voxel_deadline_s). Empty = the schema default, 1.0 s; "
                "hard cap 2.0 s."
            ),
        ),
        DeclareLaunchArgument(
            "max_octree_age_s",
            default_value="",
            description=(
                "How long the octomap bridge republishes the last octree "
                "(DeployRuntime.max_octree_age_s). Empty = the deadline; a value "
                "above the deadline is refused."
            ),
        ),
        DeclareLaunchArgument(
            "world_voxel_data_age_budget_s",
            default_value="",
            description=(
                "How old the sensor data behind a voxel grid may be when the kernel "
                "checks a chunk (DeployRuntime.world_voxel_data_age_budget_s). "
                "Empty = the schema default, 1.5 s; hard cap 3.0 s."
            ),
        ),
        DeclareLaunchArgument(
            "robot_self_filter_padding_m",
            default_value="",
            description=(
                "Real camera path: how far past the collision model a depth return is "
                "removed as the robot (DeployRuntime.robot_self_filter_padding_m). "
                "Empty = the schema default, 0.02 m (measured at rest); hard cap 0.10 m."
            ),
        ),
        DeclareLaunchArgument(
            "robot_mask_cameras",
            default_value="",
            description=(
                "Comma-separated depth cameras the robot self-filter also renders a robot "
                f"mask for ({camera_topic('<cam>', CameraTopicKind.ROBOT_MASK)}, mono8: 0 "
                "free, 128 uncertain, 255 robot, at the depth stamp; issue #418). Empty = off. "
                "Only where the self-filter runs (a camera that sees the robot)."
            ),
        ),
        DeclareLaunchArgument(
            "enable_object_detector",
            default_value="false",
            description=(
                "Bring up the ROS-Image object detector "
                "(openral_perception_ros/ros_image_detector_node): runs "
                "RT-DETR over the agentview RGB tee and publishes "
                "ObjectsMetadata to /openral/perception/objects, which the "
                "world-state node's object-lift raises into the "
                "/openral/world_voxels grid. Default off; ``openral deploy sim`` "
                "auto-enables it when the --object-detector-onnx weights "
                "exist. Requires the openral_perception_ros package built "
                "and the rtdetr-coco-r18 rSkill ONNX present."
            ),
        ),
        DeclareLaunchArgument(
            "enable_vision_attachment",
            default_value="false",
            description=(
                "Bring up the vision attachment leg (DeployRuntime.vision_attachment): the "
                "SAM 2.1 segmenter lifecycle node the HAL's attachment-evidence bridge calls. "
                "Always turns the safety kernel's attached-payload check on with it "
                "(1000 ms deadline on real). Default off."
            ),
        ),
        DeclareLaunchArgument(
            "grasp_allowance_enabled",
            default_value="false",
            description=(
                "Safety kernel grasp-target exemption (DeployRuntime.grasp_allowance_enabled): "
                "world-voxel cells inside a live GraspDeclaration's producer-measured region "
                "do not trip the manifest's gripper contact links. Default off."
            ),
        ),
        DeclareLaunchArgument(
            "payload_world_contact_refuses",
            default_value="false",
            description=(
                "Safety kernel: a carried payload touching the world refuses the chunk "
                "without latching; the robot's own links still e-stop (DeployRuntime."
                "payload_world_contact_refuses; sim-only until Safety-WG review). Default off."
            ),
        ),
        DeclareLaunchArgument(
            "operator_jog_enabled",
            default_value="false",
            description=(
                "Safety kernel: an operator may recover a latched stop by jogging one joint "
                "at a time through every open check (/openral/jog_start, /openral/jog_step; "
                "DeployRuntime.operator_jog_enabled, #847). Sim and real. Default off."
            ),
        ),
        DeclareLaunchArgument(
            "payload_sweep_clear_enabled",
            default_value="false",
            description=(
                "Octomap bridge payload clearing in the octree (DeployRuntime."
                "payload_sweep_clear_enabled; sim-only until Safety-WG review): the carried "
                "payload needs a unique valid tracked binding and support/neighbor/static "
                "keep-outs. Per-cell ownership remains incomplete. Uses octomap_server's "
                "~/clear_bbox. Default off."
            ),
        ),
        DeclareLaunchArgument(
            "workspace_contact_enabled",
            default_value="false",
            description=(
                "Safety kernel manipulation-workspace contact (DeployRuntime."
                "workspace_contact_enabled, issue #349; sim-only until Safety-WG review): "
                "the manifest's hand links may touch cells inside a live GraspDeclaration's "
                "producer-confirmed workspace while the hand is slow and close to its "
                "measured pose. Default off."
            ),
        ),
        DeclareLaunchArgument(
            "workspace_contact_max_speed_mps",
            default_value="",
            description=(
                "Hand speed bound (m/s) of the workspace contact rule; required when it is "
                "enabled (DeployRuntime.workspace_contact_max_speed_mps)."
            ),
        ),
        DeclareLaunchArgument(
            "workspace_contact_max_lead_m",
            default_value="",
            description=(
                "Hand lead (push) bound (m) of the workspace contact rule: commanded vs "
                "measured hand displacement; required when it is enabled "
                "(DeployRuntime.workspace_contact_max_lead_m)."
            ),
        ),
        DeclareLaunchArgument(
            "exemption_provider",
            default_value="",
            description=(
                "Safety-kernel exemption provider, a pluginlib class deriving "
                "openral_safety_kernel::ExemptionProvider (ADR-0121). Empty = none; sim only. "
                "Its relaxable links are the manifest's hand links."
            ),
        ),
        DeclareLaunchArgument(
            "workspace_contact_wrist_links",
            default_value="1",
            description=(
                "Actuated links behind the gripper's carrier the workspace contact rule takes "
                "as the wrist, 1 or 2 (DeployRuntime.workspace_contact_wrist_links)."
            ),
        ),
        DeclareLaunchArgument(
            "vision_attachment_camera",
            default_value="",
            description="Manifest sensor name the segmenter serves (e.g. head_zed).",
        ),
        DeclareLaunchArgument(
            "vision_attachment_rgb_topic",
            default_value="",
            description="The camera driver's RGB Image topic the segmenter caches.",
        ),
        DeclareLaunchArgument(
            "vision_attachment_rgb_camera_info_topic",
            default_value="",
            description="The driver's CameraInfo for that RGB stream (live K).",
        ),
        DeclareLaunchArgument(
            "vision_attachment_segmenter_manifest",
            default_value="",
            description="kind: segmenter rSkill manifest (absolute path).",
        ),
        DeclareLaunchArgument(
            "vision_attachment_segmenter_device",
            default_value="auto",
            description="Segmenter torch device: auto, cuda or cpu.",
        ),
        DeclareLaunchArgument(
            "vision_attachment_tf_frames",
            default_value="",
            description=(
                "Comma-joined 'link=frame' renames (the scene's vision_attachment.tf_frames, "
                "as the HAL gets them): the octomap bridge's attach_link_tf_frames."
            ),
        ),
        DeclareLaunchArgument(
            "object_detector_onnx",
            default_value=str(pathlib.Path(_RSKILLS_DIR) / "rtdetr-coco-r18" / "model.onnx"),
            description=(
                "Absolute path to the RT-DETR ONNX weights the "
                "object detector loads. Defaults to the in-tree "
                "rskills/rtdetr-coco-r18/model.onnx. Ignored unless "
                "enable_object_detector is true."
            ),
        ),
        DeclareLaunchArgument(
            "object_detector_manifest",
            default_value="",
            description=(
                "Path to a kind:detector rSkill manifest. "
                "When set, the detector node builds its backend from the manifest "
                "(runtime:onnx -> RT-DETR ONNX; runtime:pytorch -> the open-vocab "
                "LocateAnything VLM sidecar) instead of the hardcoded RT-DETR path. "
                "Ignored unless enable_object_detector is true."
            ),
        ),
        DeclareLaunchArgument(
            "object_detector_query",
            default_value="",
            description=(
                "Initial open-vocabulary query for a VLM "
                "detector (e.g. 'red mug'). Empty = the manifest's detector.labels "
                "default. Retarget live by publishing a std_msgs/String to "
                "/openral/perception/detector_query. Ignored by ONNX detectors."
            ),
        ),
        DeclareLaunchArgument(
            "enable_reward_monitor",
            default_value="false",
            description=(
                "Bring up the Robometer reward monitor "
                "(openral_perception_ros/reward_monitor_node) PARALLEL to the VLA. "
                "It buffers the agentview RGB stream and serves "
                "/openral/perception/query_task_progress; the reasoner is told "
                "task_progress_available=True so its LLM may poll per-frame "
                "progress/success whenever it sees fit. Advisory-only — never "
                "actuates. Default off. Requires the openral_perception_ros package "
                "built and Robometer/TOPReward deps in the current env; "
                "co-resident with a VLA needs ~3.3 GB "
                "free VRAM (use a small NF4 VLA on an 8 GB GPU)."
            ),
        ),
        DeclareLaunchArgument(
            "enable_scene_vlm",
            default_value="false",
            description=(
                "Bring up the scene-VLM query service "
                "(openral_perception_ros/scene_vlm_node) alongside the detectors. "
                "It caches every manifest RGB camera's latest frame and serves "
                "/openral/perception/query_scene; the reasoner is told "
                "scene_query_available=True so its LLM may ask open-ended questions "
                "about the current view ('has the robot grasped the mug?'). "
                "Read-only — never actuates. Default off. Needs the "
                "openral_perception_ros package built and the Qwen VLM sidecar "
                "provisionable; ~3 GB VRAM co-resident."
            ),
        ),
        DeclareLaunchArgument(
            "scene_vlm_manifest",
            default_value="",
            description=(
                "Path to a kind:vlm rSkill manifest backing query_scene. "
                "Empty defaults to the in-tree rskills/qwen35-4b-nf4/rskill.yaml. "
                "Ignored unless enable_scene_vlm."
            ),
        ),
        DeclareLaunchArgument(
            "enable_completion_check",
            default_value="false",
            description=(
                "Bring up openral_reasoner_ros/completion_check_node: on a reward "
                "success >= 0.6 or a released grasp it holds the policy's commands "
                "(/openral/rskill/hold), asks the scene VLM whether the task is done on "
                "every RGB camera, then ends the goal as a success "
                "(/openral/rskill/complete) or resumes. Requires enable_reward_monitor, "
                "enable_critic and enable_scene_vlm. Default off."
            ),
        ),
        DeclareLaunchArgument(
            "completion_check_judge",
            default_value="scene_vlm",
            description=(
                "Who answers the completion check: scene_vlm (the scene VLM, once per "
                "camera) or reasoner (the reasoner's model from the OPENRAL_REASONER_* env, "
                "once on the cameras tiled side by side). "
                "DeployRuntime.completion_check_judge."
            ),
        ),
        DeclareLaunchArgument(
            "enable_critic",
            default_value="false",
            description=(
                "Bring up the Tier-C critic producer "
                "(openral_reasoner_ros/critic_producer_node). It watches the generic "
                "/openral/critic/score topic that reward models publish (Robometer, "
                "a future SARM, success classifiers), and emits a Tier-C "
                "FailureTrigger on /openral/failure/critic when a critic stalls — the "
                "reasoner already maps that to a forced Tier-C tick. Advisory-only — "
                "never actuates. Default off."
            ),
        ),
        DeclareLaunchArgument(
            "critic_stall_patience",
            default_value="5",
            description=(
                "Consecutive below-threshold, non-improving critic-score "
                "samples (per critic_id) before the producer fires. Ignored unless "
                "enable_critic."
            ),
        ),
        DeclareLaunchArgument(
            "reward_monitor_manifest",
            default_value="",
            description=(
                "Path to a kind:reward rSkill manifest. Empty defaults to "
                "the in-tree rskills/robometer-4b/rskill.yaml. weights_uri may be "
                "hf://org/repo or local:///abs/path (a pre-quantized NF4 checkpoint "
                "loaded directly as 4-bit). Ignored unless enable_reward_monitor."
            ),
        ),
        DeclareLaunchArgument(
            "vram_refused_rskill_ids",
            default_value="",
            description=(
                "Comma-separated policy rSkill ids the deploy CLI's reward VRAM preflight "
                "refused (policy + reward model exceed the free VRAM at launch). The "
                "reasoner refuses them at dispatch. Set by openral deploy sim/run; "
                "empty = none."
            ),
        ),
        DeclareLaunchArgument(
            "reward_monitor_score_window_s",
            default_value="2.0",
            description=(
                "Seconds of recent footage each reward heartbeat scores "
                "(DeployRuntime.reward_monitor_score_window_s). Ignored unless "
                "enable_reward_monitor."
            ),
        ),
        DeclareLaunchArgument(
            "reward_monitor_task",
            default_value="",
            description=(
                "Default task instruction the reward monitor scores when "
                "a query leaves task empty (e.g. the operator's task goal). The "
                "reasoner normally passes the active task per query. Ignored unless "
                "enable_reward_monitor."
            ),
        ),
        DeclareLaunchArgument(
            "object_detector_locators",
            default_value="",
            description=(
                "Comma-separated kind:detector manifest paths for the "
                "on-demand open-vocab locators to bring up alongside the continuous "
                "detector. Each becomes a namespaced lifecycle node serving "
                "/openral/perception/<alias>/locate_in_view, selectable by the "
                "reasoner via LocateInViewTool.detector. Empty = no on-demand "
                "locator. Ignored unless enable_object_detector is true."
            ),
        ),
        DeclareLaunchArgument(
            "enable_reasoner",
            default_value="true",
            description=(
                "Spawn the reasoner and prompt-router lifecycle nodes. Disable "
                "for direct-rSkill deployments that submit an explicit "
                "/openral/execute_rskill goal and do not require LLM planning."
            ),
        ),
        DeclareLaunchArgument(
            "enable_dashboard",
            default_value="true",
            description=(
                "Spawn the live observability dashboard child as part of "
                "the launch graph. Pass false for headless CI runs or "
                "when the operator brings up `openral dashboard` "
                "manually in a separate terminal."
            ),
        ),
        DeclareLaunchArgument(
            "enable_foxglove",
            default_value="",
            description=(
                "Spawn the read-only foxglove_bridge as part of "
                "the deploy-sim runtime graph. Default (empty): on whenever the "
                "dashboard is, which proxies it at /ws. The bridge binds "
                "to 127.0.0.1:<foxglove_port> and exposes only the Bucket-1 "
                "topic allowlist (no safety/e-stop/action topics). View-only: "
                "clientPublish, services, and parameters capabilities are "
                "omitted. Pass true to enable."
            ),
        ),
        DeclareLaunchArgument(
            "foxglove_port",
            default_value="8765",
            description=(
                "Foxglove WebSocket port "
                "(ws://127.0.0.1:<foxglove_port>). Default 8765. "
                "Ignored unless enable_foxglove is true."
            ),
        ),
        DeclareLaunchArgument(
            "start_record_file",
            default_value="",
            description=(
                "openral deploy run's record of how this start came about "
                "(openral_core.start_record). Without it, initial_task_prompt waits for an "
                "operator on a real robot."
            ),
        ),
        DeclareLaunchArgument(
            "unplanned_end_file",
            default_value="",
            description=(
                "Where a real deploy keeps its note that no person ended it "
                "(openral_core.start_record.UnplannedEndRecord). Empty = a name of its own."
            ),
        ),
        DeclareLaunchArgument(
            "initial_task_prompt",
            default_value="",
            description=(
                "Single operator goal published to /openral/prompt at startup "
                "(cli-level priority 100). Set by ``--initial-task`` on the CLI; "
                "the prompt_router_node forwards it to the reasoner at on_activate "
                "time so the first tick sees the operator's goal without a manual "
                "``openral prompt`` call. Empty (default) = no startup prompt; "
                "the reasoner idles until a manual ``openral prompt`` or dashboard "
                "prompt arrives."
            ),
        ),
    ]
    return LaunchDescription([*args, OpaqueFunction(function=compose_runtime_graph)])
