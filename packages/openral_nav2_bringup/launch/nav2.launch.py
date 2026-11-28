#!/usr/bin/env python3
"""Stand-alone launch for the Nav2 stack.

Includes upstream ``nav2_bringup/launch/navigation_launch.py`` — brings up ``bt_navigator``,
``planner_server``, ``controller_server``, ``smoother_server``, ``behavior_server``,
``velocity_smoother`` and ``lifecycle_manager_navigation`` (drives them to ``ACTIVE``). Params come
from ``config/nav2_panda_mobile.yaml`` (a copy of upstream ``nav2_params.yaml``). With a
``robot_yaml`` arg, ``RewrittenYaml`` substitutes ``robot_radius`` (from ``footprint_radius``),
costmap ``inflation_radius`` (circumscribed footprint + clearance) and MPPI ``motion_model`` (from
``base_kinematics``) via ``RobotDescription.nav2_param_overrides()``, so one base file serves any
mobile base. Base ships panda_mobile's values (``robot_radius: 0.35``, ``inflation_radius: 0.48``,
``motion_model: Omni``, ``vy_min: -0.5``) — a no-op rewrite for panda. Velocity limits stay Nav2
tuning in the base file, but are clamped to the manifest's kernel ``BODY_TWIST`` bounds
(``_cap_speeds``) so Nav2 never commands a twist the safety kernel would E-stop. A
``base_kinematics: differential`` base also gets ``_dock_differential`` (rotation shim around MPPI,
tight goal checker) so it ends on the goal pose.

Unlike slam_toolbox (idles until the Reasoner activates it), Nav2 is always-on: each sub-node is a
``LifecycleNode`` driven by ``lifecycle_manager_navigation`` (``autostart=true``). The Reasoner
triggers navigation by dispatching the ``OpenRAL/rskill-nav2-mobile_base-navigate_to_pose``
wrapped-action rSkill (``NavigateToPose`` goal to ``/navigate_to_pose``), not by
lifecycle-transitioning the planner.

Composed into ``packages/openral_rskill_ros/launch/deploy_e2e.launch.py`` when ``enable_nav2=true``.
"""

from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Any

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument,
    GroupAction,
    IncludeLaunchDescription,
    OpaqueFunction,
)
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration

#: How long ``lifecycle_manager_navigation`` waits for a managed server's bond
#: heartbeat before declaring it dead and tearing down the whole Nav2 stack.
#:
#: Nav2's default is 4.0 s, and on a loaded host that is short enough to be
#: missed by a scheduling hiccup rather than by a real fault. The cascade is
#: silent and total: the manager deactivates every server, the graph stays up
#: doing nothing, and the run burns its deadline with no error printed. In the
#: 2026-09-06 ceiling battery this killed 31 of 89 valid runs, every one of
#: which the harness then scored as a policy failure (`deadline-no-grasp`) —
#: see ``docs/reference/collision-validation-evidence.md`` and issue #256.
#: Twenty-five of the 31 named ``controller_server``.
#:
#: This is a liveness timeout on the navigation stack, NOT a safety check: the
#: E-stop path is ``openral_safety_kernel``, which is unaffected. Raising it
#: trades a slower reaction to a genuinely hung server for not mistaking a
#: descheduled one for a dead one. It is not disabled (``0.0``), so a server
#: that really dies is still caught.
BOND_TIMEOUT_S = 30.0


def _params_path_for_backend(backend: str) -> str:
    """Pick the Nav2 base params for the SLAM backend.

    ``visual`` (cuVSLAM + nvblox) uses ``nav2_visual.yaml`` — global+local
    costmaps consume the backend-agnostic ``/map`` via ``static_layer``.
    Anything else (``lidar``/``none``) uses the ``/scan``-based base config.
    """
    share = get_package_share_directory("openral_nav2_bringup")
    fname = "nav2_visual.yaml" if backend.strip().lower() == "visual" else "nav2_panda_mobile.yaml"
    return os.path.join(share, "config", fname)


def _default_params_path() -> str:
    return _params_path_for_backend("lidar")


def _upstream_navigation_launch() -> str:
    share = get_package_share_directory("nav2_bringup")
    return os.path.join(share, "launch", "navigation_launch.py")


def generate_launch_description() -> LaunchDescription:
    """Stand-alone bring-up for the upstream Nav2 navigation stack."""
    args = [
        DeclareLaunchArgument(
            "params_file",
            default_value="",
            description=(
                "YAML parameter file for Nav2. Empty (default) selects the "
                "base config by `slam_backend`: nav2_panda_mobile.yaml (lidar) "
                "or nav2_visual.yaml (visual). Set explicitly to override."
            ),
        ),
        DeclareLaunchArgument(
            "slam_backend",
            default_value="lidar",
            description=(
                "Which SLAM backend feeds the costmap: `visual` "
                "(cuVSLAM+nvblox; costmaps consume `/map` via static_layer) or "
                "`lidar`/`none` (costmaps ray-cast `/scan`). Selects the base "
                "params file when `params_file` is empty."
            ),
        ),
        DeclareLaunchArgument(
            "use_sim_time",
            default_value="true",
            description="Pass-through to Nav2's `use_sim_time`.",
        ),
        DeclareLaunchArgument(
            "autostart",
            default_value="true",
            description=(
                "Drive Nav2's lifecycle_manager_navigation to ACTIVE "
                "automatically. Nav2 sits idle until a NavigateToPose "
                "goal arrives, so always-on is the right default — "
                "the Reasoner triggers navigation by dispatching the "
                "wrapped-action rSkill, not by lifecycle-transition."
            ),
        ),
        DeclareLaunchArgument(
            "use_composition",
            default_value="False",
            description=(
                "When True, run all Nav2 components in a single "
                "process. Off by default — composition makes "
                "per-component lifecycle introspection harder."
            ),
        ),
        DeclareLaunchArgument(
            "robot_yaml",
            default_value="",
            description=(
                "Path to the robot's robot.yaml. When set, the base "
                "params_file is rewritten with the robot's "
                "`RobotDescription.nav2_param_overrides()` (robot_radius + "
                "inflation_radius from the footprint, motion_model from "
                "base_kinematics) so one shared base file serves any mobile "
                "base; a differential base also gets the rotation-shim "
                "docking rewrite (controller plugin, goal/progress checkers). "
                "Empty string uses params_file verbatim."
            ),
        ),
        DeclareLaunchArgument(
            "payload_scan_filter",
            default_value="true",
            description=(
                "Run the payload scan filter alongside Nav2: it removes the "
                "robot's OWN returns, and any carried object's, from the scan "
                "the costmaps and the collision monitor read. `robot_yaml` "
                "enables its self half (the manifest's bare chassis outline); "
                "without one only the payload half runs. Lidar backend only — "
                "the base params point every observation source at its output, "
                "so turning this off means re-pointing them at `/scan`. "
                "There is no footprint publisher: Nav2 is base-only and takes "
                "its polygon statically from the manifest (see the README)."
            ),
        ),
        DeclareLaunchArgument(
            "cmd_vel_relay",
            default_value="false",
            description=(
                "Opt-in: run `twist_to_action_relay_node.py`, which republishes Nav2's "
                "`/cmd_vel` as BODY_TWIST chunks on `/openral/candidate_action` so the safety "
                "kernel bounds them. Only for a manifest WITHOUT `base_joints` that supports "
                "`body_twist` (the node refuses otherwise; `MobileBaseBridge` owns `/cmd_vel` "
                "for base_joints robots, ADR-0040/0099). Requires `robot_yaml`."
            ),
        ),
    ]

    # ``OpaqueFunction`` (upstream ``launch.actions``) defers the callback
    # to launch-execution time, where the ``robot_yaml`` / ``params_file``
    # LaunchConfiguration values are finally resolved — we need them to
    # build the per-robot RewrittenYaml, which can't happen at parse time.
    return LaunchDescription([*args, OpaqueFunction(function=_nav2_include_with_robot_overrides)])


def _payload_scan_filter_nodes(
    *, robot_yaml: str, slam_backend: str, use_sim_time: object
) -> list[object]:
    """The scan filter that rides with Nav2.

    ``openral_nav2_payload_scan_filter`` removes the robot's own returns and any carried object's
    from the scan the costmaps and collision monitor consume. Reads the attachment set off
    ``/openral/world_state_fast`` (the safety kernel's own source) and takes the chassis outline
    from ``robot_yaml``.

    No footprint publisher: Nav2 is base-only, and the costmaps' ``footprint`` comes statically
    from the manifest via ``RobotDescription.nav2_param_overrides()`` (see README, "Nav2 is
    base-only").

    ``robot_yaml`` is optional: without it only the payload half runs (the node warns). Skipped on
    the ``visual`` backend, which has no ``/scan``.
    """
    from launch_ros.actions import Node  # reason: launch-time only

    nodes: list[object] = []
    if slam_backend.strip().lower() == "visual":
        return nodes
    params: dict[str, object] = {"use_sim_time": use_sim_time}
    if robot_yaml:
        params["robot_yaml"] = robot_yaml
    nodes.append(
        Node(
            package="openral_nav2_bringup",
            executable="payload_scan_filter_node.py",
            name="openral_nav2_payload_scan_filter",
            output="screen",
            parameters=[params],
        )
    )
    return nodes


def _cmd_vel_relay_nodes(*, robot_yaml: str) -> list[object]:
    """The opt-in ``/cmd_vel`` -> ``/openral/candidate_action`` relay.

    ``robot_yaml`` is required: the relay reads the base limits and frame from it. Without one
    the launch fails here, rather than starting Nav2 with a relay that exits on its first line
    and leaves ``/cmd_vel`` unconsumed.

    Raises:
        ROSConfigError: ``robot_yaml`` is empty.
    """
    if not robot_yaml:
        from openral_core.exceptions import (
            ROSConfigError,  # reason: defer schema import to launch time
        )

        raise ROSConfigError("cmd_vel_relay:=true requires robot_yaml:=<path to robot.yaml>")
    from launch_ros.actions import Node  # reason: launch-time only

    # Wall clock on purpose: its staleness timer is a transport watchdog.
    return [
        Node(
            package="openral_nav2_bringup",
            executable="twist_to_action_relay_node.py",
            name="openral_nav2_twist_to_action_relay",
            output="screen",
            parameters=[{"robot_yaml": robot_yaml}],
        )
    ]


def _cap_speeds(
    params: dict[str, Any], max_linear_m_s: float | None, max_angular_rad_s: float | None
) -> None:
    """Clamp Nav2's velocity limits in ``params`` (in place) to the kernel ``BODY_TWIST`` bounds.

    The kernel vetoes + E-stops a twist with ``‖(vx, vy)‖`` or ``|wz|`` over the manifest's
    ``max_base_*`` bound (issue #405), so Nav2 must not command one. Only ever lowers a limit.

    ``velocity_smoother`` is the gate: controller_server and behavior_server both publish into it
    (``cmd_vel_nav``) and it is the only producer upstream of ``collision_monitor`` → ``/cmd_vel``.
    It clamps each axis independently, so the reachable ``(vx, vy)`` set is the box spanned by
    ``min_velocity``/``max_velocity``; one common scale puts all four corners of that box (mixed
    signs included) on or inside the bound's disk. MPPI's ``vx_max`` / ``wz_max`` are clamped too,
    so the controller does not plan what the smoother then cuts.

    Raises:
        ROSConfigError: a bound is set but ``params`` lacks the MPPI ``FollowPath`` or
            ``velocity_smoother`` limits it must cap — never launch without a verified cap.
    """
    from openral_core.exceptions import ROSConfigError  # reason: launch-time only

    try:
        follow_path = params["controller_server"]["ros__parameters"]["FollowPath"]
        smoother = params["velocity_smoother"]["ros__parameters"]
        vx_max, wz_max = float(follow_path["vx_max"]), float(follow_path["wz_max"])
        hi = [float(v) for v in smoother["max_velocity"]]
        lo = [float(v) for v in smoother["min_velocity"]]
    except (KeyError, TypeError, ValueError) as exc:
        raise ROSConfigError(
            "nav2.launch: cannot cap Nav2 speeds to the manifest's max_base_* bounds; the params "
            "file needs controller_server FollowPath.vx_max / wz_max (MPPI) and velocity_smoother "
            f"max_velocity / min_velocity [vx, vy, wz] (missing or malformed: {exc})"
        ) from exc
    if max_linear_m_s is not None:
        follow_path["vx_max"] = min(vx_max, max_linear_m_s)
        corner = math.hypot(max(abs(hi[0]), abs(lo[0])), max(abs(hi[1]), abs(lo[1])))
        if corner > max_linear_m_s:
            scale = max_linear_m_s / corner
            hi[:2] = [v * scale for v in hi[:2]]
            lo[:2] = [v * scale for v in lo[:2]]
    if max_angular_rad_s is not None:
        follow_path["wz_max"] = min(wz_max, max_angular_rad_s)
        hi[2] = math.copysign(min(abs(hi[2]), max_angular_rad_s), hi[2])
        lo[2] = math.copysign(min(abs(lo[2]), max_angular_rad_s), lo[2])
    smoother["max_velocity"], smoother["min_velocity"] = hi, lo


#: Differential-base docking (``_dock_differential``). Measured on the two-robot AMR restock aisle
#: (q5090, true pose vs goal, 8 docks): MPPI alone with the base file's 0.25 m / 0.05 rad tolerance
#: stopped 7-13 cm along the aisle and 2.4-2.6 deg off; with these, 2-10 cm (the rest is SLAM
#: map-vs-truth) and <= 1.3 deg.
DIFF_DOCK_XY_TOLERANCE_M = 0.03
DIFF_DOCK_YAW_TOLERANCE_RAD = 0.02


def _dock_differential(params: dict[str, Any]) -> None:
    """Make a differential base finish on the goal pose (in place), not merely near it.

    A differential base cannot strafe the last centimetres, and MPPI's ``GoalAngleCritic`` starts
    turning it to the goal heading 0.5 m out, so it stalls short and the loose goal checker accepts
    that. Instead: MPPI drives to the goal position with the goal-angle critic confined to the
    dock tolerance (a fallback for a blocked shim turn), and

    ``RotationShimController`` (wrapping MPPI, same ``FollowPath`` params) turns in place to the
    goal heading at the end (``rotate_to_goal_heading``) and onto the path at the start. The goal
    checker tightens to ``DIFF_DOCK_*``; the progress checker allows the slow final approach and
    counts the in-place turn as progress (``PoseProgressChecker``).


    Raises:
        ROSConfigError: ``params`` lacks the MPPI ``FollowPath`` / goal / progress checkers.
    """
    from openral_core.exceptions import ROSConfigError  # reason: launch-time only

    try:
        server = params["controller_server"]["ros__parameters"]
        follow_path = server["FollowPath"]
        goal = server["general_goal_checker"]
        progress = server["progress_checker"]
        goal_angle = follow_path["GoalAngleCritic"]
    except (KeyError, TypeError) as exc:
        raise ROSConfigError(
            "nav2.launch: cannot set differential-base docking; the params file needs "
            "controller_server FollowPath (MPPI, with GoalAngleCritic), general_goal_checker and "
            f"progress_checker (missing: {exc})"
        ) from exc
    # A file that already wraps MPPI in the shim names MPPI as its primary_controller.
    controller = follow_path.get("primary_controller", follow_path.get("plugin"))
    if controller != "nav2_mppi_controller::MPPIController":
        raise ROSConfigError(
            "nav2.launch: differential-base docking wraps MPPI in RotationShimController; "
            f"FollowPath controller is {controller!r}"
        )
    follow_path.update(
        plugin="nav2_rotation_shim_controller::RotationShimController",
        primary_controller="nav2_mppi_controller::MPPIController",
        angular_dist_threshold=0.785,
        forward_sampling_distance=0.5,
        # Never turn faster than MPPI may (``wz_max``, already capped by ``_cap_speeds``).
        rotate_to_heading_angular_vel=min(0.4, float(follow_path.get("wz_max", 0.4))),
        max_angular_accel=1.0,
        simulate_ahead_time=1.0,
        rotate_to_goal_heading=True,
    )
    # Off for the approach; only inside the dock tolerance, where the shim normally owns the turn.
    # If the shim's in-place turn is blocked (rotational collision), it falls back to MPPI, which
    # then still steers the heading.
    goal_angle["threshold_to_consider"] = DIFF_DOCK_XY_TOLERANCE_M
    goal["xy_goal_tolerance"] = DIFF_DOCK_XY_TOLERANCE_M
    goal["yaw_goal_tolerance"] = DIFF_DOCK_YAW_TOLERANCE_RAD
    # Pose-aware: the shim's terminal in-place turn moves no XY, so it must count as progress.
    progress["plugin"] = "nav2_controller::PoseProgressChecker"
    progress["required_movement_radius"] = 0.05
    progress["required_movement_angle"] = 0.2
    progress["movement_time_allowance"] = 20.0


#: Nav2's costmap ``footprint_padding`` default (neither shipped config overrides it).
NAV2_FOOTPRINT_PADDING_M = 0.01
#: The backup-recovery tree's reverse speed (m/s), capped by the robot's own
#: ``max_base_linear_speed_m_s``: slow, since the base backs up beside an obstacle.
BACKUP_SPEED_M_S = 0.10


def backup_distance_m(
    footprint_polygon: list[tuple[float, float]] | None, padding_m: float
) -> float | None:
    """How far a base backs up before it can turn in place, from its footprint.

    A base whose edge touches an obstacle can turn in place once nothing is within its
    circumscribed radius. An obstacle dead ahead is at least the inscribed radius away (the
    nearest edge to the base origin), so backing straight off by ``circumscribed -
    inscribed``, plus the costmap's footprint padding, clears it (a docked base facing its
    shelf). An obstacle beside the base is not cleared by backing straight: that needs
    ``sqrt(circumscribed**2 - inscribed**2)``, and one behind it stops BackUp's collision
    check. A round base (or
    one that declares only ``footprint_radius``) turns in place anywhere: ``None``.

    Args:
        footprint_polygon: The manifest's base-frame ``(x, y)`` outline, the base origin
            inside it.
        padding_m: The costmap's ``footprint_padding``.

    Returns:
        The distance in metres, or ``None`` when there is no polygon or it is round
        enough that the difference is under a centimetre.

    Example:
        >>> round(backup_distance_m([(0.4, 0.3), (-0.4, 0.3), (-0.4, -0.3), (0.4, -0.3)], 0.01), 3)
        0.21
        >>> backup_distance_m(None, 0.01) is None
        True
    """
    if not footprint_polygon:
        return None
    pts = [(float(x), float(y)) for x, y in footprint_polygon]
    circumscribed = max(math.hypot(x, y) for x, y in pts)
    inscribed = min(_origin_to_segment(a, b) for a, b in zip(pts, pts[1:] + pts[:1], strict=True))
    gap = circumscribed - inscribed
    if gap < 0.01:  # reason: under a centimetre is round
        return None
    return round(gap + padding_m, 3)


def _origin_to_segment(a: tuple[float, float], b: tuple[float, float]) -> float:
    """Distance from the base origin ``(0, 0)`` to the segment ``a``-``b``."""
    dx, dy = b[0] - a[0], b[1] - a[1]
    length2 = dx * dx + dy * dy
    t = 0.0 if length2 == 0.0 else max(0.0, min(1.0, -(a[0] * dx + a[1] * dy) / length2))
    return math.hypot(a[0] + t * dx, a[1] + t * dy)


def _backup_recovery_bt_file(backup_m: float, speed_m_s: float) -> str:
    """``BACKUP_RECOVERY_BT_XML`` with its FollowPath recovery's BackUp sized for this base.

    Written to a temp file: Nav2 reads the tree by path.
    """
    import tempfile
    import xml.etree.ElementTree as ET

    tree = ET.parse(BACKUP_RECOVERY_BT_XML)
    backup = tree.find(".//RecoveryNode[@name='FollowPath']/Sequence/BackUp")
    if backup is None:
        from openral_core.exceptions import ROSConfigError  # reason: launch-time only

        raise ROSConfigError(f"{BACKUP_RECOVERY_BT_XML}: no BackUp in the FollowPath recovery")
    backup.set("backup_dist", f"{backup_m:g}")
    backup.set("backup_speed", f"{speed_m_s:g}")
    with tempfile.NamedTemporaryFile(
        "wb", prefix="nav2_backup_recovery_", suffix=".xml", delete=False
    ) as out:
        tree.write(out, encoding="utf-8", xml_declaration=False)
    return out.name


def _leaves_nav_bt_empty(params_file: str) -> bool:
    """Whether ``params_file`` names ``bt_navigator``'s ``default_nav_to_pose_bt_xml`` as ``""``.

    Only then does the launch fill in the backup-recovery tree: an operator's own tree in a
    custom params file is not replaced.
    """
    import yaml  # reason: launch-time only

    params = yaml.safe_load(Path(params_file).read_text()) or {}
    navigator = (params.get("bt_navigator") or {}).get("ros__parameters") or {}
    return bool(navigator.get("default_nav_to_pose_bt_xml") == "")


def _speed_capped_params_file(
    params_file: str,
    max_linear_m_s: float | None,
    max_angular_rad_s: float | None,
    *,
    differential: bool = False,
) -> str:
    """Return ``params_file``, or a temp copy with ``_cap_speeds`` / ``_dock_differential`` applied.

    A copy, not ``RewrittenYaml`` keys: Jazzy's ``RewrittenYaml`` cannot set a list element
    (``velocity_smoother.max_velocity``) and stringifies a whole-list value; nor can it tell
    ``FollowPath.plugin`` from every other ``plugin`` key.
    """
    if max_linear_m_s is None and max_angular_rad_s is None and not differential:
        return params_file
    import tempfile  # reason: launch-time only

    import yaml  # reason: launch-time only

    params = yaml.safe_load(Path(params_file).read_text())
    if max_linear_m_s is not None or max_angular_rad_s is not None:
        _cap_speeds(params, max_linear_m_s, max_angular_rad_s)
    if differential:
        _dock_differential(params)
    with tempfile.NamedTemporaryFile(
        "w", prefix="nav2_params_", suffix=".yaml", delete=False
    ) as out:
        yaml.safe_dump(params, out)
    return out.name


def _nav2_include_with_robot_overrides(context: object) -> list[object]:
    """Rewrite the base Nav2 params with per-robot overrides, then include.

    Runs at launch time (via ``OpaqueFunction``) so it can read the
    resolved ``robot_yaml`` / ``params_file`` launch args off the
    ``context``.

    Keeps the bringup generic: ``robot.yaml`` is the single
    source for the per-robot Nav2 geometry/kinematics. ``RewrittenYaml``
    substitutes the matching keys in the shared base param file; an empty
    ``robot_yaml`` (or a fixed-base arm) yields no rewrites and the base
    file is used verbatim.
    """
    from nav2_common.launch import (
        RewrittenYaml,  # reason: nav2 dep, launch-time only
    )

    params_file = LaunchConfiguration("params_file").perform(context)
    robot_yaml = LaunchConfiguration("robot_yaml").perform(context)
    slam_backend = LaunchConfiguration("slam_backend").perform(context)
    # An empty params_file selects the base config by SLAM backend
    # (visual → nav2_visual.yaml consuming `/map`; lidar → the /scan base).
    if not params_file:
        params_file = _params_path_for_backend(slam_backend)

    rewrites: dict[str, str] = {}
    if robot_yaml:
        from openral_core import (
            RobotDescription,  # reason: defer schema import to launch time
        )

        description = RobotDescription.from_yaml(robot_yaml)
        rewrites = description.nav2_param_overrides()
        params_file = _speed_capped_params_file(
            params_file,
            description.safety.max_base_linear_speed_m_s,
            description.safety.max_base_angular_speed_rad_s,
            differential=description.base_kinematics == "differential",
        )

        # The backup-recovery tree, sized for this base, where the params file leaves the key
        # empty (both shipped configs; see the XML's header). A params file naming its own
        # tree, or a base whose footprint needs no backing off, keeps Nav2's stock tree.
        if _leaves_nav_bt_empty(params_file):
            backup_m = backup_distance_m(description.footprint_polygon, NAV2_FOOTPRINT_PADDING_M)
            if backup_m is not None:
                speed = min(
                    BACKUP_SPEED_M_S,
                    description.safety.max_base_linear_speed_m_s or BACKUP_SPEED_M_S,
                )
                rewrites["default_nav_to_pose_bt_xml"] = _backup_recovery_bt_file(backup_m, speed)
    resolved_params = RewrittenYaml(
        source_file=params_file,
        param_rewrites=rewrites,
        convert_types=True,
    )
    from launch_ros.actions import SetParameter  # reason: launch-time only

    actions: list[object] = [
        # `bond_timeout` cannot go in the params file: upstream
        # `navigation_launch.py` hands `lifecycle_manager_navigation` only
        # `{autostart, node_names}` and never the params file, so a
        # `lifecycle_manager_navigation:` block there is silently ignored. Set
        # as a scoped override instead; the servers that do not declare it
        # ignore the override.
        GroupAction(
            scoped=True,
            actions=[
                SetParameter(name="bond_timeout", value=BOND_TIMEOUT_S),
                IncludeLaunchDescription(
                    PythonLaunchDescriptionSource(_upstream_navigation_launch()),
                    launch_arguments={
                        "params_file": resolved_params,
                        "use_sim_time": LaunchConfiguration("use_sim_time"),
                        "autostart": LaunchConfiguration("autostart"),
                        "use_composition": LaunchConfiguration("use_composition"),
                    }.items(),
                ),
            ],
        )
    ]
    payload_scan_filter = LaunchConfiguration("payload_scan_filter").perform(context)
    if payload_scan_filter.strip().lower() in ("true", "1", "yes"):
        use_sim_time = LaunchConfiguration("use_sim_time").perform(context)
        actions.extend(
            _payload_scan_filter_nodes(
                robot_yaml=robot_yaml,
                slam_backend=slam_backend,
                use_sim_time=use_sim_time.strip().lower() in ("true", "1", "yes"),
            )
        )
    cmd_vel_relay = LaunchConfiguration("cmd_vel_relay").perform(context)
    if cmd_vel_relay.strip().lower() in ("true", "1", "yes"):
        actions.extend(_cmd_vel_relay_nodes(robot_yaml=robot_yaml))
    return actions


# Used by ``test/test_nav2_launch.py`` for hermetic argument validation
# without spawning a real ROS 2 graph.
DEFAULT_PARAMS_PATH = Path(__file__).resolve().parent.parent / "config" / "nav2_panda_mobile.yaml"
# Backs the base up on the controller's first failure (a docked AMR leaving its shelf).
_BT_DIR = Path(__file__).resolve().parent.parent / "behavior_trees"
BACKUP_RECOVERY_BT_XML = str(_BT_DIR / "navigate_to_pose_backup_recovery.xml")
