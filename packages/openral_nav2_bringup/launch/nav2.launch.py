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
tight goal checker) so it ends on the goal pose. ``robot_yaml`` also sizes the backup-recovery
navigate-to-pose tree (``nav_to_pose_tree``: a stuck controller backs the base up first); without
it Nav2's stock tree runs.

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
from typing import TYPE_CHECKING, Any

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

if TYPE_CHECKING:
    from openral_core import RobotDescription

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
                "docking rewrite (controller plugin, goal/progress checkers), and "
                "bt_navigator gets the backup-recovery tree sized from its "
                "footprint_polygon. Empty string uses params_file verbatim and "
                "Nav2's stock navigate_to_pose tree."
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
#: (q5090, true pose vs goal): MPPI alone with the base file's 0.25 m / 0.05 rad tolerance stopped
#: 7-13 cm along the aisle and 2.4-2.6 deg off; the shim with a 3 cm / 0.02 rad tolerance (#774)
#: 1.3-6.3 cm and 1.1-3.5 deg, the base still turning at the shim's 0.4 rad/s when the goal was
#: accepted, then coasting 4-5 deg on its drive's 1.0 rad/s^2 ramp. Now the goal is accepted only
#: on a stopped base (``DockGoalChecker``) inside these tolerances, re-checked after a settle.
#: The xy tolerance stays #774's 3 cm, by measurement (q5090 t3, t4): the in-place turn to the
#: heading itself moves the base ~2 cm (it does not turn about base_footprint), and the shim
#: drops its position latch on every 1 Hz replan. At 1 cm and at 2 cm a base left just outside
#: laterally (a differential base cannot strafe) swung +-15-50 deg for minutes between turning
#: onto the few-cm path and back to the heading. The rest of the true-pose error is SLAM (#782).
#: At 3 cm 2 of 24 docks still hung that way (#846, q5090 master ``aa9279c25``), so the goal
#: checker is ``DockGoalChecker``: the position latch survives the replan, see below.
DIFF_DOCK_XY_TOLERANCE_M = 0.03
#: Once inside the xy tolerance the base keeps "position reached" for its turn
#: (``DockGoalChecker``, and through its tolerances the shim) until it is this much further out:
#: the ~2 cm the in-place turn itself moves the base. The dock is still accepted only inside
#: the tolerance.
DIFF_DOCK_LATCH_RELEASE_MARGIN_M = 0.02
#: The latch ends after this long without a goal check (``DockGoalChecker.latch_idle_expiry``):
#: longer than the settle tree's waits between its FollowPaths, so one navigation keeps it and
#: a later navigation to the same pose checks the position again.
DIFF_DOCK_LATCH_IDLE_EXPIRY_S = 3.0
#: A dock not reached this long (s, Nav2's clock) after the base first came within
#: ``DIFF_DOCK_FINAL_APPROACH_RADIUS_M`` of the goal fails its FollowPath with
#: FAILED_TO_MAKE_PROGRESS (``DockGoalChecker``) into the tree's recovery, instead of hanging
#: (#846: two docks still turning at 240 s). 30 s: a dock whose first turn ended outside the
#: tolerance and was corrected once took 13.5 s (live, fake base with a pivot offset), so there
#: is room for a second correction; the longest in-place turn (180 deg at 0.4 rad/s, ramped at
#: 0.5 rad/s^2) takes 8.7 s. A base that turns slower gets three of its own longest turns
#: (``dock_final_approach_budget_s``). On the q5090 aisle a dock without a correction took
#: 0.4-7.0 s (24 docks, 2026-12-14); ``DockGoalChecker`` logs each dock's time.
DIFF_DOCK_FINAL_APPROACH_BUDGET_S = 30.0
#: The latch is never set closer than this (``DockGoalChecker.min_latch_radius``): a
#: differential base cannot strafe, and at 1 cm of tolerance it could not get in (q5090 t3).
DIFF_DOCK_MIN_LATCH_RADIUS_M = 0.01
DIFF_DOCK_FINAL_APPROACH_RADIUS_M = 0.10
DIFF_DOCK_YAW_TOLERANCE_RAD = 0.0087  # 0.5 deg
#: The base counts as stopped below these (``DockGoalChecker``): measured odometry twist.
DIFF_DOCK_STOPPED_M_S = 0.01
DIFF_DOCK_STOPPED_RAD_S = 0.02
#: The shim's turn deceleration (rad/s^2): it slows as sqrt(2 * a * remaining angle). Half the
#: OpenAMRobot drive's own 1.0 rad/s^2 ramp, so the base can follow the profile with the
#: command pipeline's latency to spare instead of arriving at speed.
DIFF_DOCK_TURN_ACCEL_RAD_S2 = 0.5
#: How long the base stands still before each settle check (``settle_tree``): longer than a
#: 0.4 rad/s turn takes to ramp out at 1.0 rad/s^2, plus latency.
DOCK_SETTLE_S = 1.0
#: Settle attempts (``settle_tree``): each corrects, stands still, then verifies. After this many
#: failed verifications the navigation fails into the tree's recovery; it never succeeds.
DOCK_SETTLE_ATTEMPTS = 3
#: The verification is a ``FollowPath`` that must succeed at once (wall clock, ms): on a still
#: base inside the tolerance the controller succeeds on its first cycle (under 50 ms on the q5090
#: aisle). Any correction takes longer: the smallest one, a turn just past the 0.5 deg tolerance,
#: needs 2*sqrt(0.0087 / 0.5) = 0.26 s at ``DIFF_DOCK_TURN_ACCEL_RAD_S2``. 1 s let a 3 deg
#: correction finish (0.65 s) and the base coast on after the success (live test, 3 stops).
#: Two rounds that each could correct left a base turning 0.07-0.53 deg after success when the
#: last round corrected (q5090 #788 rerun).
DOCK_VERIFY_TIMEOUT_MS = 200


def dock_final_approach_budget_s(turn_rad_s: float, accel_rad_s2: float) -> float:
    """The final-approach budget for a base whose in-place turn is this fast.

    ``DIFF_DOCK_FINAL_APPROACH_BUDGET_S``, or three half turns (to the goal heading, back onto
    the path for a correction, to the heading again) when the base needs longer: a turn of pi
    at ``turn_rad_s``, ramped up and down at ``accel_rad_s2``, takes
    ``pi / turn_rad_s + turn_rad_s / accel_rad_s2``.

    Example:
        >>> dock_final_approach_budget_s(0.4, 0.5)
        30.0
        >>> round(dock_final_approach_budget_s(0.15, 0.5), 1)
        63.7
    """
    half_turn_s = math.pi / turn_rad_s + turn_rad_s / accel_rad_s2
    return max(DIFF_DOCK_FINAL_APPROACH_BUDGET_S, 3.0 * half_turn_s)


def _dock_differential(params: dict[str, Any]) -> None:
    """Make a differential base finish on the goal pose (in place), not merely near it.

    A differential base cannot strafe the last centimetres, and MPPI's ``GoalAngleCritic`` starts
    turning it to the goal heading 0.5 m out, so it stalls short and the loose goal checker accepts
    that. Instead: MPPI drives to the goal position with the goal-angle critic confined to the
    dock tolerance (a fallback for a blocked shim turn), and

    ``RotationShimController`` (wrapping MPPI, same ``FollowPath`` params) turns in place to the
    goal heading at the end (``rotate_to_goal_heading``) and onto the path at the start, slowing
    down into the heading (``DIFF_DOCK_TURN_ACCEL_RAD_S2``). The goal checker tightens to
    ``DIFF_DOCK_*`` and accepts only a stopped base (``DockGoalChecker``, this package's
    ``StoppedGoalChecker`` on the measured odometry twist); the progress checker allows the slow
    final approach and counts the in-place turn as progress (``PoseProgressChecker``).
    ``settle_tree`` re-checks the goal once the base has stood still.

    ``DockGoalChecker`` keeps "position reached" across the tree's 1 Hz replan to an unchanged
    goal, so the turn is not interrupted (upstream's checker and the shim both drop it on every
    new path, which handed a base at the edge of the xy tolerance back to MPPI once a second).
    It accepts the dock only inside ``DIFF_DOCK_XY_TOLERANCE_M``: a turn that ends outside is
    corrected by the path follower, the latch set closer in next time. And it fails a
    ``FollowPath`` whose goal is not reached ``dock_final_approach_budget_s`` after the base came
    within ``DIFF_DOCK_FINAL_APPROACH_RADIUS_M`` of it (#846).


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
        max_angular_accel=DIFF_DOCK_TURN_ACCEL_RAD_S2,
        # Ramp from the shim's own last command, not the measured twist: with the drive's
        # latency a closed-loop ramp sees ~0 and keeps commanding one 0.025 rad/s step (q5090
        # aisle: the in-place turn starved and every goal failed to make progress).
        closed_loop=False,
        simulate_ahead_time=1.0,
        rotate_to_goal_heading=True,
    )
    # Off for the approach; only inside the dock tolerance, where the shim normally owns the turn.
    # If the shim's in-place turn is blocked (rotational collision), it falls back to MPPI, which
    # then still steers the heading.
    goal_angle["threshold_to_consider"] = DIFF_DOCK_XY_TOLERANCE_M
    # StoppedGoalChecker whose position latch survives the tree's 1 Hz replan, and whose final
    # approach is bounded (src/dock_goal_checker.cpp, #846).
    goal["plugin"] = "openral_nav2_bringup::DockGoalChecker"
    goal["stateful"] = True  # the latch is the point; the plugin refuses false
    goal["latch_release_margin"] = DIFF_DOCK_LATCH_RELEASE_MARGIN_M
    goal["latch_idle_expiry"] = DIFF_DOCK_LATCH_IDLE_EXPIRY_S
    goal["min_latch_radius"] = DIFF_DOCK_MIN_LATCH_RADIUS_M
    # The goal arrives in odom and steps with every map -> odom correction: only a step the
    # size of the tolerance is another goal.
    goal["goal_changed_xy"] = DIFF_DOCK_XY_TOLERANCE_M
    goal["final_approach_radius"] = DIFF_DOCK_FINAL_APPROACH_RADIUS_M
    goal["final_approach_budget"] = dock_final_approach_budget_s(
        follow_path["rotate_to_heading_angular_vel"], DIFF_DOCK_TURN_ACCEL_RAD_S2
    )
    goal["xy_goal_tolerance"] = DIFF_DOCK_XY_TOLERANCE_M
    goal["yaw_goal_tolerance"] = DIFF_DOCK_YAW_TOLERANCE_RAD
    goal["trans_stopped_velocity"] = DIFF_DOCK_STOPPED_M_S
    goal["rot_stopped_velocity"] = DIFF_DOCK_STOPPED_RAD_S
    # Pose-aware: the shim's terminal in-place turn moves no XY, so it must count as progress.
    progress["plugin"] = "nav2_controller::PoseProgressChecker"
    progress["required_movement_radius"] = 0.05
    progress["required_movement_angle"] = 0.2
    progress["movement_time_allowance"] = 20.0


#: Nav2's costmap defaults, used where the params file does not set them.
NAV2_FOOTPRINT_PADDING_M = 0.01
NAV2_COSTMAP_RESOLUTION_M = 0.05
#: The backup's reverse speed (m/s), capped by the robot's own ``max_base_linear_speed_m_s``:
#: slow, since the base backs up beside an obstacle.
BACKUP_SPEED_M_S = 0.10
#: Under this a base's front already reaches its turning circle: no backup.
_MIN_BACKUP_M = 0.01


def _padded(
    footprint_polygon: list[tuple[float, float]], padding_m: float
) -> list[tuple[float, float]]:
    """The outline as Nav2's ``padFootprint`` pads it: each vertex pushed out in x and y."""

    def out(v: float) -> float:
        return v + math.copysign(padding_m, v) if v != 0.0 else v

    return [(out(float(x)), out(float(y))) for x, y in footprint_polygon]


def backup_distance_m(
    footprint_polygon: list[tuple[float, float]] | None, padding_m: float, margin_m: float
) -> float | None:
    """How far a base backs straight off an obstacle dead ahead before it can turn in place.

    Turning in place sweeps the padded outline's circumscribed circle. An obstacle dead ahead
    is no nearer than where the +x ray leaves the padded outline, so backing off
    ``circumscribed - front`` clears it; ``margin_m`` (one costmap cell) covers the cell the
    obstacle is marked in. An obstacle beside the base is not cleared by backing straight, and
    one behind it stops BackUp's collision check.

    Args:
        footprint_polygon: The manifest's base-frame ``(x, y)`` outline, the base origin inside.
        padding_m: The costmap's ``footprint_padding``.
        margin_m: Added once (the local costmap's resolution).

    Returns:
        The distance in metres; ``None`` without a polygon, when the +x ray does not leave it
        (origin outside), or when the front already reaches the turning circle.

    Example:
        >>> backup_distance_m([(0.4, 0.3), (-0.4, 0.3), (-0.4, -0.3), (0.4, -0.3)], 0.01, 0.05)
        0.154
        >>> backup_distance_m(None, 0.01, 0.05) is None
        True
    """
    if not footprint_polygon:
        return None
    pts = _padded(footprint_polygon, padding_m)
    circumscribed = max(math.hypot(x, y) for x, y in pts)
    crossings = [
        ax + (bx - ax) * (-ay) / (by - ay)
        for (ax, ay), (bx, by) in zip(pts, pts[1:] + pts[:1], strict=True)
        if ay != by and min(ay, by) <= 0.0 <= max(ay, by)
    ]
    front = min((x for x in crossings if x > 0.0), default=None)
    if front is None or circumscribed - front < _MIN_BACKUP_M:
        return None
    return round(circumscribed - front + margin_m, 3)


def nav_to_pose_tree(
    params: dict[str, Any], description: RobotDescription | None
) -> tuple[float, float] | str:
    """The backup tree's ``(backup_dist, backup_speed)`` for this base, or why the stock one stays.

    Args:
        params: The Nav2 params file, loaded.
        description: The robot manifest (``robot_yaml``), ``None`` without one.

    Returns:
        The BackUp sizing, or the reason Nav2's stock tree is kept: the params file names its
        own tree, there is no ``robot_yaml`` or ``footprint_polygon``, or the base needs no
        backup (``backup_distance_m``).
    """
    navigator = (params.get("bt_navigator") or {}).get("ros__parameters") or {}
    if navigator.get("default_nav_to_pose_bt_xml"):
        return "the params file names its own default_nav_to_pose_bt_xml"
    if description is None:
        return "no robot_yaml"
    if not description.footprint_polygon:
        return f"{description.name} has no footprint_polygon"
    local = ((params.get("local_costmap") or {}).get("local_costmap") or {}).get(
        "ros__parameters"
    ) or {}
    backup_m = backup_distance_m(
        description.footprint_polygon,
        float(local.get("footprint_padding", NAV2_FOOTPRINT_PADDING_M)),
        float(local.get("resolution", NAV2_COSTMAP_RESOLUTION_M)),
    )
    if backup_m is None:
        return f"{description.name}'s footprint turns in place beside an obstacle ahead"
    linear_cap = description.safety.max_base_linear_speed_m_s
    return backup_m, min(BACKUP_SPEED_M_S, linear_cap or BACKUP_SPEED_M_S)


def _stock_nav_to_pose_tree() -> str:
    """Nav2's installed ``navigate_to_pose_w_replanning_and_recovery.xml``."""
    share = get_package_share_directory("nav2_bt_navigator")
    return os.path.join(share, "behavior_trees", "navigate_to_pose_w_replanning_and_recovery.xml")


def backup_recovery_tree(stock_xml: str, backup_m: float, speed_m_s: float) -> str:
    """Nav2's stock navigate-to-pose tree whose controller recovery first backs the base up.

    In the inner ``FollowPath`` recovery, ``ForceSuccess(BackUp)`` goes before the local
    costmap clear: BackUp collision-checks the reverse path on the costmap that still holds
    what was marked behind the base, and a backup that fails (blocked, out of time) still
    leaves the stock clear-and-retry. The stock tree reaches BackUp only as its fourth
    round-robin recovery, which a reasoner that re-sends a stuck goal never reaches (aisle t58).

    Args:
        stock_xml: Path of the stock tree.
        backup_m: ``backup_dist``.
        speed_m_s: ``backup_speed``.

    Returns:
        The XML text.

    Raises:
        ROSConfigError: The stock tree has no FollowPath recovery that clears a costmap.
    """
    import xml.etree.ElementTree as ET  # reason: launch-time only

    tree = ET.parse(stock_xml)
    sequence = tree.find(".//RecoveryNode[@name='FollowPath']/Sequence")
    clear = sequence.find("ClearEntireCostmap") if sequence is not None else None
    if sequence is None or clear is None:
        from openral_core.exceptions import ROSConfigError  # reason: launch-time only

        raise ROSConfigError(f"{stock_xml}: no ClearEntireCostmap in the FollowPath recovery")
    force = ET.Element("ForceSuccess")
    ET.SubElement(
        force,
        "BackUp",
        backup_dist=f"{backup_m:g}",
        backup_speed=f"{speed_m_s:g}",
        error_code_id="{backup_code_id}",
    )
    sequence.insert(list(sequence).index(clear), force)
    return ET.tostring(tree.getroot(), encoding="unicode")


def settle_tree(tree_xml: str, settle_s: float, attempts: int = DOCK_SETTLE_ATTEMPTS) -> str:
    """A navigate-to-pose tree that succeeds only on a base that stands still on the goal.

    The controller's success ends the drive with the base possibly still moving (a drive ramps
    to a stop after the zero command). The navigation sequence ``NavigateWithReplanning`` is
    followed by up to ``attempts`` (``RetryUntilSuccessful``) of: a ``Wait`` of ``settle_s``, a
    check that may correct (a fresh ``ComputePathToPose`` to the goal into ``{settle_path}`` and a
    ``FollowPath`` on it), another ``Wait``, and a verification: the same check under a
    ``Timeout`` of ``DOCK_VERIFY_TIMEOUT_MS``. On a still base inside the goal checker's tolerance
    the controller succeeds before computing any command, so the verification passes at once; a
    base that is still moving, or settled outside the tolerance, makes it drive, the timeout
    halts it (zero velocity) and the next attempt corrects again. ``NavigateToPose`` succeeds only
    after a verification that commanded nothing; after ``attempts`` failed ones the navigation
    fails into the tree's recovery. It never succeeds on a pose the base is still leaving.

    Each check follows the live goal, as the navigation does: its ``ComputePathToPose`` replans
    to ``{goal}`` at the navigation's ``RateController`` rate (``PipelineSequence``), so a goal
    that replaces this one during the checks is driven to, not a check's path to the old one; a
    replacement during a verification makes it drive, so it fails and the next attempt goes to
    the new goal. Nav2's ``GoalUpdated``
    cannot guard the checks: a ``ReactiveFallback`` halts it on every tick they run, and a halted
    ``GoalUpdated`` only re-reads the goal (review of #826).

    The checks plan their own path because the navigation's ``{path}`` can be empty by then:
    when the controller succeeds while a 1 Hz replan is in flight, ``PipelineSequence`` halts
    ``ComputePathToPose``, whose ``halt()`` writes an empty path, and a ``FollowPath`` on it
    aborts with INVALID_PATH on a base already at the goal (1 of 5 drives, Spark aisle t2).

    Args:
        tree_xml: The tree's XML text (Nav2's stock tree, or ``backup_recovery_tree``'s).
        settle_s: Each ``Wait``'s ``wait_duration``.
        attempts: ``RetryUntilSuccessful num_attempts``.

    Returns:
        The XML text.

    Raises:
        ROSConfigError: The tree has no ``NavigateWithReplanning`` sequence with a
            ``RateController``, a ``ComputePathToPose`` and a ``FollowPath``.
    """
    import xml.etree.ElementTree as ET  # reason: launch-time only

    root = ET.fromstring(tree_xml)
    parent = navigate = plan = follow = rate = None
    for el in root.iter():
        for i, child in enumerate(el):
            if child.get("name") == "NavigateWithReplanning":
                parent, navigate, index = el, child, i
    if navigate is not None:
        plan = navigate.find(".//ComputePathToPose")
        follow = navigate.find(".//FollowPath")
        rate = navigate.find(".//RateController")
    if parent is None or navigate is None or plan is None or follow is None or rate is None:
        from openral_core.exceptions import ROSConfigError  # reason: launch-time only

        raise ROSConfigError(
            "navigate_to_pose tree: no NavigateWithReplanning with a RateController, a "
            "ComputePathToPose and a FollowPath"
        )

    def check(name: str) -> Any:
        node = ET.Element("PipelineSequence", name=name)
        replanning = ET.SubElement(node, "RateController", dict(rate.attrib))
        replanning.set("name", f"{name}Replanning")
        replan = ET.SubElement(replanning, "ComputePathToPose", dict(plan.attrib))
        replan.set("name", f"{name}Path")
        replan.set("path", "{settle_path}")
        recheck = ET.SubElement(node, "FollowPath", dict(follow.attrib))
        recheck.set("name", f"{name}Follow")
        recheck.set("path", "{settle_path}")
        return node

    sequence = ET.Element("Sequence", name="NavigateAndSettle")
    parent.remove(navigate)
    parent.insert(index, sequence)
    sequence.append(navigate)
    retry = ET.SubElement(
        sequence, "RetryUntilSuccessful", name="SettleAttempts", num_attempts=str(attempts)
    )
    attempt = ET.SubElement(retry, "Sequence", name="SettleAndVerify")
    ET.SubElement(attempt, "Wait", name="Settle", wait_duration=f"{settle_s:g}")
    attempt.append(check("SettledGoalCheck"))
    ET.SubElement(attempt, "Wait", name="StandStill", wait_duration=f"{settle_s:g}")
    verify = ET.SubElement(attempt, "Timeout", name="VerifyStill", msec=str(DOCK_VERIFY_TIMEOUT_MS))
    verify.append(check("StillGoalCheck"))
    return ET.tostring(root, encoding="unicode")


def _nav_to_pose_tree_text(
    params: dict[str, Any], description: RobotDescription | None
) -> tuple[str | None, str]:
    """The navigate-to-pose tree to write for this base (``None``: Nav2's stock one), and its log.

    The backup-recovery tree when ``nav_to_pose_tree`` sizes one; a differential base's tree also
    gets ``settle_tree``, unless the params file names its own tree.
    """
    navigator = (params.get("bt_navigator") or {}).get("ros__parameters") or {}
    choice = nav_to_pose_tree(params, description)
    tree_text: str | None = None
    if isinstance(choice, str):
        tree_log = f"nav2: Nav2's stock navigate_to_pose tree ({choice})"
    else:
        backup_m, speed = choice
        tree_text = backup_recovery_tree(_stock_nav_to_pose_tree(), backup_m, speed)
        tree_log = (
            f"nav2: backup-recovery navigate_to_pose tree "
            f"(backup_dist={backup_m:g} m, backup_speed={speed:g} m/s)"
        )
    if (
        description is not None
        and description.base_kinematics == "differential"
        and not navigator.get("default_nav_to_pose_bt_xml")
    ):
        if tree_text is None:
            tree_text = Path(_stock_nav_to_pose_tree()).read_text()
            tree_log = f"nav2: Nav2's navigate_to_pose tree ({choice})"
        tree_text = settle_tree(tree_text, DOCK_SETTLE_S)
        tree_log += (
            f" with a settled goal check after {DOCK_SETTLE_S:g} s, verified still"
            f" (up to {DOCK_SETTLE_ATTEMPTS} attempts)"
        )
    return tree_text, tree_log


def _temp_file(prefix: str, suffix: str, text: str) -> str:
    """Write ``text`` to a new temp file (removed on launch shutdown) and return its path."""
    import tempfile  # reason: launch-time only

    with tempfile.NamedTemporaryFile("w", prefix=prefix, suffix=suffix, delete=False) as out:
        out.write(text)
    return out.name


def _unlink(paths: list[str]) -> None:
    """Remove the launch's temp files; one already gone is skipped."""
    for path in paths:
        Path(path).unlink(missing_ok=True)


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


def _require_dock_goal_checker() -> None:
    """Refuse the launch when this package's overlay was built without ``DockGoalChecker``.

    The plugin is skipped where ``nav2_controller`` is missing at build time, and an overlay
    built before the plugin existed has none either. controller_server would then fail to
    configure with the cause only in its own log, and Nav2 would never activate.

    Raises:
        ROSConfigError: ``openral_nav2_bringup`` exports no ``nav2_core`` plugin.
    """
    from ament_index_python import has_resource  # reason: launch-time only

    if not has_resource("nav2_core__pluginlib__plugin", "openral_nav2_bringup"):
        from openral_core.exceptions import ROSConfigError  # reason: launch-time only

        raise ROSConfigError(
            "nav2.launch: a differential base docks with openral_nav2_bringup::DockGoalChecker, "
            "which this openral_nav2_bringup overlay does not export. Rebuild the package with "
            "nav2_controller installed (`just ros2-build`)."
        )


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

    import yaml  # reason: launch-time only
    from launch.actions import LogInfo, RegisterEventHandler  # reason: launch-time only
    from launch.event_handlers import OnShutdown  # reason: launch-time only

    rewrites: dict[str, str] = {}
    description = None
    temp_files: list[str] = []
    if robot_yaml:
        from openral_core import (
            RobotDescription,  # reason: defer schema import to launch time
        )

        description = RobotDescription.from_yaml(robot_yaml)
        rewrites = description.nav2_param_overrides()
        if description.base_kinematics == "differential":
            _require_dock_goal_checker()
        capped = _speed_capped_params_file(
            params_file,
            description.safety.max_base_linear_speed_m_s,
            description.safety.max_base_angular_speed_rad_s,
            differential=description.base_kinematics == "differential",
        )
        if capped != params_file:
            temp_files.append(capped)
        params_file = capped

    # The backup-recovery and/or settle tree (``_nav_to_pose_tree_text``), set by full path in
    # a params copy (``RewrittenYaml`` adds no key). Otherwise the key stays unset and Nav2
    # loads its stock tree: an empty string would be taken as the tree's file name.
    params = yaml.safe_load(Path(params_file).read_text()) or {}
    tree_text, tree_log = _nav_to_pose_tree_text(params, description)
    if tree_text is not None:
        tree = _temp_file("nav2_nav_to_pose_", ".xml", tree_text)
        # A params file may name the key with no children (YAML null).
        node = params["bt_navigator"] = params.get("bt_navigator") or {}
        navigator = node["ros__parameters"] = node.get("ros__parameters") or {}
        navigator["default_nav_to_pose_bt_xml"] = tree
        params_file = _temp_file("nav2_params_", ".yaml", yaml.safe_dump(params))
        temp_files += [tree, params_file]
        tree_log += f": {tree}"
    resolved_params = RewrittenYaml(
        source_file=params_file,
        param_rewrites=rewrites,
        convert_types=True,
    )
    from launch_ros.actions import SetParameter  # reason: launch-time only

    actions: list[object] = [
        LogInfo(msg=tree_log),
        # The temp params copies and tree live as long as the launch.
        RegisterEventHandler(OnShutdown(on_shutdown=lambda _event, _context: _unlink(temp_files))),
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
        ),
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
