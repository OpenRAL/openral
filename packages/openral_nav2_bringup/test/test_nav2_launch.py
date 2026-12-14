"""Hermetic checks on ``nav2.launch.py``.

These do NOT spawn a real Nav2 graph (that's the integration tier).
They assert the launch file's structural pieces remain intact and
that the panda_mobile-tuned config keeps its critical knobs.
"""

from __future__ import annotations

import ast
import copy
import importlib.util
import math
import os
import re
import shutil
import subprocess
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
import yaml

_PKG_NAME = "openral_nav2_bringup"
_PKG_DIR = Path(__file__).resolve().parent.parent
_LAUNCH_DIR = _PKG_DIR / "launch"
_CMAKELISTS = _PKG_DIR / "CMakeLists.txt"
_LAUNCH_FILE = _LAUNCH_DIR / "nav2.launch.py"
_CONFIG_PATH = _PKG_DIR / "config" / "nav2_panda_mobile.yaml"
_VISUAL_CONFIG_PATH = _PKG_DIR / "config" / "nav2_visual.yaml"


def _import_launch_module() -> ModuleType:
    """Import ``nav2.launch.py`` by file path.

    Mirrors the slam_toolbox test pattern: bypass the ROS 2 Python
    package shadowing by loading via ``spec_from_file_location``.
    """
    pytest.importorskip("launch")
    pytest.importorskip("launch_ros")
    pytest.importorskip("ament_index_python")
    if not os.environ.get("ROS_DISTRO"):
        pytest.skip("ROS_DISTRO not set — launch_ros requires a sourced ROS 2 install.")

    spec = importlib.util.spec_from_file_location(
        "openral_nav2_bringup_launch_under_test", _LAUNCH_FILE
    )
    if spec is None or spec.loader is None:
        pytest.fail(f"failed to build module spec for {_LAUNCH_FILE}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_default_params_file_exists_and_parses() -> None:
    """The panda_mobile-tuned YAML ships in-tree and is valid."""
    assert _CONFIG_PATH.is_file(), _CONFIG_PATH
    data = yaml.safe_load(_CONFIG_PATH.read_text())
    assert isinstance(data, dict)
    # MPPI uses Omni motion model — required for the holonomic base.
    controller_params = data["controller_server"]["ros__parameters"]
    follow_path = controller_params["FollowPath"]
    assert follow_path["motion_model"] == "Omni", (
        "panda_mobile is holonomic — MPPI motion_model must be 'Omni' "
        "(DiffDrive ignores lateral velocity commands and the base "
        "won't strafe). See nav2_panda_mobile.yaml."
    )
    # Symmetric lateral velocity bound — DiffDrive default is 0.0.
    assert follow_path.get("vy_min", 0.0) < 0.0, (
        "holonomic base needs symmetric vy bounds (vy_min < 0); "
        "see nav2_panda_mobile.yaml FollowPath.vy_min."
    )
    # Robot radius widened to panda_mobile's chassis envelope.
    global_costmap = data["global_costmap"]["global_costmap"]["ros__parameters"]
    local_costmap = data["local_costmap"]["local_costmap"]["ros__parameters"]
    assert global_costmap["robot_radius"] >= 0.30, global_costmap["robot_radius"]
    assert local_costmap["robot_radius"] >= 0.30, local_costmap["robot_radius"]


def test_launch_module_includes_upstream_navigation_launch() -> None:
    """The launch description includes the upstream Nav2 navigation_launch.py."""
    mod = _import_launch_module()
    from ament_index_python.packages import PackageNotFoundError
    from launch.actions import DeclareLaunchArgument, OpaqueFunction

    try:
        desc = mod.generate_launch_description()
    except PackageNotFoundError as exc:
        # ``openral_nav2_bringup`` or upstream ``nav2_bringup`` not on
        # the ament index — legitimate skip path per CLAUDE.md §1.11
        # (the operator hasn't ``source install/setup.bash`` or
        # apt-installed Nav2). No fakes; just skip.
        pytest.skip(f"ament package missing (overlay not sourced?): {exc}")
    actions = desc.describe_sub_entities()
    # The upstream nav2 IncludeLaunchDescription is built at
    # launch time inside an OpaqueFunction (it RewrittenYaml-rewrites the
    # base params with this robot's `nav2_param_overrides()`), so it is
    # NOT a static top-level entity. Assert the single deferred function
    # plus the `robot_yaml` arg that drives the per-robot override.
    opaque = [a for a in actions if isinstance(a, OpaqueFunction)]
    assert len(opaque) == 1, f"expected exactly 1 deferred OpaqueFunction; got {len(opaque)}"
    arg_names = {a.name for a in actions if isinstance(a, DeclareLaunchArgument)}
    assert "robot_yaml" in arg_names, arg_names
    # The SLAM-backend selector arg drives the costmap profile.
    assert "slam_backend" in arg_names, arg_names
    default_path = getattr(mod, "DEFAULT_PARAMS_PATH")  # noqa: B009
    assert Path(default_path).is_file(), default_path


def test_slam_backend_selects_costmap_profile() -> None:
    """`_params_path_for_backend` maps the backend to the right config."""
    mod = _import_launch_module()
    visual = Path(mod._params_path_for_backend("visual"))
    lidar = Path(mod._params_path_for_backend("lidar"))
    assert visual.name == "nav2_visual.yaml", visual
    assert lidar.name == "nav2_panda_mobile.yaml", lidar
    # default / unknown backends fall back to the lidar (base) profile.
    assert Path(mod._params_path_for_backend("none")).name == "nav2_panda_mobile.yaml"
    # case-insensitive
    assert Path(mod._params_path_for_backend("VISUAL")).name == "nav2_visual.yaml"


def test_visual_profile_consumes_map_not_scan() -> None:
    """The visual profile's costmaps read `/map` via static_layer (no /scan).

    This is what makes Nav2 backend-agnostic: a lidar-less robot (cuVSLAM+nvblox)
    plans off the same `/map` interface slam_toolbox publishes, with no `/scan`.
    """
    assert _VISUAL_CONFIG_PATH.is_file(), _VISUAL_CONFIG_PATH
    data = yaml.safe_load(_VISUAL_CONFIG_PATH.read_text())
    for scope in ("global_costmap", "local_costmap"):
        cm = data[scope][scope]["ros__parameters"]
        assert "static_layer" in cm["plugins"], (scope, cm["plugins"])
        assert "obstacle_layer" not in cm["plugins"], (scope, cm["plugins"])
        assert "voxel_layer" not in cm["plugins"], (scope, cm["plugins"])
        sl = cm["static_layer"]
        assert sl["map_topic"] == "/map", sl
        # nvblox publishes /map RELIABLE+VOLATILE (not latched) — the static_layer
        # must NOT request transient_local or the QoS mismatches.
        assert sl["map_subscribe_transient_local"] is False, sl
    # collision_monitor must not depend on /scan (lidar-less): scan source disabled.
    cm = data["collision_monitor"]["ros__parameters"]
    assert cm["scan"]["enabled"] is False, cm["scan"]
    # geometry/planner still mirror the base (planner threads unknown space).
    assert data["planner_server"]["ros__parameters"]["GridBased"]["allow_unknown"] is True


def test_costmaps_declare_a_polygon_footprint_not_only_a_radius() -> None:
    """A circle is the wrong shape for this chassis.

    panda_mobile is a 0.70 x 0.50 m rectangle, and `robot_radius` alone would
    have MPPI score a 0.444 m circle that overlaps counters the rectangle
    clears — the difference `CostCritic.consider_footprint: true` exists to
    read. Both profiles must ship a polygon.
    """
    for path in (_CONFIG_PATH, _VISUAL_CONFIG_PATH):
        data = yaml.safe_load(path.read_text())
        for scope in ("global_costmap", "local_costmap"):
            footprint = data[scope][scope]["ros__parameters"].get("footprint", "")
            assert footprint not in ("", "[]"), (
                f"{path.name}:{scope} has no polygon footprint — Nav2 reads "
                f'"" and "[]" as "use robot_radius", which no payload can grow.'
            )


def test_mppi_considers_the_full_footprint() -> None:
    """`consider_footprint` is `true`, and pinned so it stays a decision.

    MPPI scores the robot's OUTLINE, not its centre cell — a 0.70 x 0.50 m
    rectangle can corner-clip inside its own circumscribed radius against a
    counter, which a centre-cell check cannot see. Live-loop cost measured on
    `scenes/deploy/robocasa_deliver_straw.yaml` (full stack, `controller_server`
    CPU/cycle, 8 runs): 9.58 ms/cycle off, 10.11 ms/cycle on, vs. a 50 ms
    budget; 500-501 cycles/25 s window in every arm (20 Hz, none dropped). See
    `docs/reference/robocasa-carry-survey.md`.

    Scores the BARE chassis (Nav2 is base-only); the payload-growing
    publisher was removed (its 2-D projection forbade required place poses
    while protecting against nothing). Flip this test and
    `config/nav2_panda_mobile.yaml`'s comment together, never separately.
    """
    for path in (_CONFIG_PATH, _VISUAL_CONFIG_PATH):
        data = yaml.safe_load(path.read_text())
        cost_critic = data["controller_server"]["ros__parameters"]["FollowPath"]["CostCritic"]
        assert cost_critic["consider_footprint"] is True, path.name


def test_scan_filter_rides_with_nav2_only_where_there_is_a_scan() -> None:
    """The scan filter needs a `/scan`; a manifest only enables its self half.

    On the `visual` backend there is no scan to filter at all. Without a
    `robot_yaml` the node still runs — the payload half needs no manifest — and
    only the self half goes dark.

    There is no footprint publisher to launch: Nav2 is base-only and takes its
    polygon statically from the manifest.
    """
    mod = _import_launch_module()

    lidar = mod._payload_scan_filter_nodes(
        robot_yaml="robots/panda_mobile/robot.yaml", slam_backend="lidar", use_sim_time=True
    )
    visual = mod._payload_scan_filter_nodes(
        robot_yaml="robots/panda_mobile/robot.yaml", slam_backend="visual", use_sim_time=True
    )
    no_manifest = mod._payload_scan_filter_nodes(
        robot_yaml="", slam_backend="lidar", use_sim_time=True
    )

    assert len(lidar) == 1, lidar
    assert len(visual) == 0, "visual has no /scan to filter"
    assert len(no_manifest) == 1, "the payload half needs no manifest"
    assert not hasattr(mod, "_payload_footprint_nodes"), (
        "the footprint publisher was removed — Nav2 is base-only"
    )


def test_peer_zones_reach_the_scan_filter_or_the_launch_refuses() -> None:
    """#768: the peers' keep-out zones go to the scan filter as one string parameter.

    Where no scan filter runs (the `visual` backend) nothing could apply them, so the
    launch refuses instead of starting a Nav2 that would park inside a peer's arm reach.
    """
    from launch_ros.parameter_descriptions import ParameterValue
    from openral_core.exceptions import ROSConfigError

    mod = _import_launch_module()
    zones = '[{"name": "b", "domain": 34, "base_frame": "base_footprint", "radius_m": 0.898}]'

    (node,) = mod._payload_scan_filter_nodes(
        robot_yaml="robots/openamrobot_v2/robot.yaml",
        slam_backend="lidar",
        use_sim_time=True,
        peer_zones=zones,
        peer_world_frame="world",
    )
    (params,) = node._Node__parameters
    by_name = {key[0].text: value for key, value in params.items()}
    # launch_ros would YAML-parse a bare JSON string into a list of dicts and refuse it.
    assert isinstance(by_name["peer_zones"], ParameterValue)
    assert by_name["peer_zones"].value_type is str
    assert by_name["world_frame"][0].text.split() == ["world", "..."]  # launch_ros's YAML dump

    (plain,) = mod._payload_scan_filter_nodes(
        robot_yaml="", slam_backend="lidar", use_sim_time=True
    )
    (plain_params,) = plain._Node__parameters
    assert "peer_zones" not in {key[0].text for key in plain_params}

    with pytest.raises(ROSConfigError, match="visual Nav2 profile has no scan"):
        mod._payload_scan_filter_nodes(
            robot_yaml="", slam_backend="visual", use_sim_time=True, peer_zones=zones
        )
    # The zone is held off the chassis outline, which only the manifest gives.
    with pytest.raises(ROSConfigError, match="peer_zones needs robot_yaml"):
        mod._payload_scan_filter_nodes(
            robot_yaml="", slam_backend="lidar", use_sim_time=True, peer_zones=zones
        )


def _launch_referenced_executables() -> set[str]:
    """Every ``executable=`` this package's launch files ask of *this* package.

    Read with ``ast`` instead of by importing the launch files: the executable
    bit has to be checkable on a bare checkout — no ROS 2 overlay, no
    ``launch_ros``, nothing built. Discovery is by parse, not by name, so a
    node added tomorrow is covered without touching this test.
    """
    found: set[str] = set()
    for launch_file in sorted(_LAUNCH_DIR.glob("*.launch.py")):
        tree = ast.parse(launch_file.read_text(encoding="utf-8"), str(launch_file))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            kwargs = {kw.arg: kw.value for kw in node.keywords if kw.arg is not None}
            package, executable = kwargs.get("package"), kwargs.get("executable")
            if not isinstance(package, ast.Constant) or not isinstance(executable, ast.Constant):
                continue  # a computed package/executable — nothing to resolve statically
            if package.value == _PKG_NAME:
                found.add(str(executable.value))
    return found


def _installed_programs() -> dict[str, Path]:
    """``install(PROGRAMS …)`` sources, keyed by the name launch resolves.

    ``install(PROGRAMS a/b.py DESTINATION lib/<pkg>)`` lands the file at
    ``lib/<pkg>/b.py``, so the source basename *is* the ``executable=`` name.
    """
    # Strip comments first — the block below is preceded by prose explaining
    # the pattern, and an unstripped scan would pick words out of it.
    body = re.sub(r"(?m)#.*$", "", _CMAKELISTS.read_text(encoding="utf-8"))
    programs: dict[str, Path] = {}
    for block in re.finditer(r"install\s*\(\s*PROGRAMS(.*?)DESTINATION", body, re.DOTALL):
        for token in block.group(1).split():
            src = _PKG_DIR / token.replace("${PROJECT_NAME}", _PKG_NAME)
            programs[src.name] = src
    return programs


def test_every_launch_referenced_node_is_installed_and_executable() -> None:
    """A launch-referenced node that is not +x kills the WHOLE launch description.

    ``just ros2-build`` runs colcon with ``--symlink-install``, so
    ``install(PROGRAMS …)`` *symlinks* the source file into
    ``lib/openral_nav2_bringup/`` rather than copying it — and CMake's
    "add +x on install" never happens, because there is no copy to chmod.
    ``launch_ros`` then resolves the executable with ``shutil.which()`` over
    that libexec dir, gets ``None`` for a 0644 file, and raises. launch does
    not skip the one node: it abandons the entire launch description, which is
    how a mode bit took ``openral deploy sim`` (and with it
    ``/openral/execute_rskill``) down completely.

    The bit therefore has to be on the *source* file, and this test asserts it
    for every node the launch files reference — by parse, not by name.
    """
    referenced = _launch_referenced_executables()
    assert referenced, f"no first-party executable= found under {_LAUNCH_DIR} — did they move?"
    programs = _installed_programs()
    for name in sorted(referenced):
        source = programs.get(name)
        assert source is not None, (
            f"launch asks for executable={name!r} from {_PKG_NAME}, but no "
            f"install(PROGRAMS …) in CMakeLists.txt puts it in lib/{_PKG_NAME}/. "
            f"Installed: {sorted(programs)}"
        )
        assert source.is_file(), source
        assert os.access(source, os.X_OK), (
            f"{source.relative_to(_PKG_DIR)} is not executable, so with "
            f"--symlink-install lib/{_PKG_NAME}/{name} is a symlink to a 0644 file "
            f"and launch_ros aborts with \"executable '{name}' not found on the "
            f'libexec directory". Fix with: git update-index --chmod=+x '
            f"packages/{_PKG_NAME}/{source.relative_to(_PKG_DIR)}"
        )


def test_launch_referenced_nodes_are_committed_executable() -> None:
    """+x in the working tree is not enough — the mode has to reach the index.

    A bare ``chmod +x`` fixes the developer's own build and still commits a
    100644 blob, so every fresh clone and every CI runner walks straight back
    into the same launch abort. Assert the committed mode, not just the
    on-disk one.
    """
    if shutil.which("git") is None:
        pytest.skip("git not on PATH — cannot read the committed file mode")
    proc = subprocess.run(
        ["git", "ls-files", "-s", "--", str(_PKG_DIR)],
        capture_output=True,
        text=True,
        cwd=_PKG_DIR,
        check=False,  # a non-git checkout is a skip, not a failure
    )
    if proc.returncode != 0:
        pytest.skip(f"not a git work tree (installed copy?): {proc.stderr.strip()}")
    modes = {
        Path(line.split("\t", 1)[1]).name: line.split(" ", 1)[0]
        for line in proc.stdout.splitlines()
        if "\t" in line
    }
    programs = _installed_programs()
    for name in sorted(_launch_referenced_executables()):
        source = programs[name]
        mode = modes.get(source.name)
        assert mode is not None, f"{source} is not tracked by git"
        assert mode == "100755", (
            f"{source.name} is committed {mode}, not 100755 — a local chmod +x "
            f"will not survive a fresh clone. Fix with: git update-index --chmod=+x "
            f"packages/{_PKG_NAME}/{source.relative_to(_PKG_DIR)}"
        )


def test_launch_ros_resolves_every_node_in_the_built_overlay() -> None:
    """The real resolution path: ``ExecutableInPackage`` over the built libexec dir.

    This is the exact substitution ``launch_ros.actions.Node`` performs at
    launch time, so it sees the ``--symlink-install`` tree as launch does —
    the source-level tests above are the ones that run everywhere, this one
    is the end-to-end confirmation when an overlay happens to be sourced.
    """
    pytest.importorskip("launch")
    pytest.importorskip("launch_ros")
    from ament_index_python.packages import PackageNotFoundError, get_package_prefix
    from launch import LaunchContext
    from launch.substitutions.substitution_failure import SubstitutionFailure
    from launch_ros.substitutions import ExecutableInPackage

    try:
        get_package_prefix(_PKG_NAME)
    except PackageNotFoundError as exc:
        pytest.skip(f"overlay not sourced ({exc}) — `source install/setup.bash` to run this")

    context = LaunchContext()
    for name in sorted(_launch_referenced_executables()):
        try:
            resolved = ExecutableInPackage(package=_PKG_NAME, executable=name).perform(context)
        except SubstitutionFailure as exc:  # pragma: no cover - the bug this guards
            pytest.fail(
                f"launch_ros cannot resolve executable={name!r}: {exc}. With "
                "--symlink-install the libexec entry is a symlink to the source "
                "file, so the source file itself must be mode 100755."
            )
        assert os.access(resolved, os.X_OK), resolved


def test_the_scan_filter_leg_can_be_turned_off() -> None:
    """`payload_scan_filter` is a declared launch arg, not a hardcoded leg."""
    mod = _import_launch_module()
    from ament_index_python.packages import PackageNotFoundError
    from launch.actions import DeclareLaunchArgument

    try:
        desc = mod.generate_launch_description()
    except PackageNotFoundError as exc:
        pytest.skip(f"ament package missing (overlay not sourced?): {exc}")
    arg_names = {
        a.name for a in desc.describe_sub_entities() if isinstance(a, DeclareLaunchArgument)
    }
    assert "payload_scan_filter" in arg_names, arg_names
    assert "payload_footprint" not in arg_names, (
        "the footprint publisher was removed — Nav2 is base-only"
    )


def test_cmd_vel_relay_is_opt_in() -> None:
    """The kernel-supervised `/cmd_vel` relay never starts unless asked (ADR-0040/0099)."""
    mod = _import_launch_module()
    from ament_index_python.packages import PackageNotFoundError
    from launch.actions import DeclareLaunchArgument

    try:
        desc = mod.generate_launch_description()
    except PackageNotFoundError as exc:
        pytest.skip(f"ament package missing (overlay not sourced?): {exc}")
    defaults = {
        a.name: a.default_value
        for a in desc.describe_sub_entities()
        if isinstance(a, DeclareLaunchArgument)
    }
    assert "cmd_vel_relay" in defaults, defaults
    (default,) = defaults["cmd_vel_relay"]
    assert default.text == "false"


def test_cmd_vel_relay_without_a_manifest_fails_the_launch() -> None:
    """Asking for the relay without `robot_yaml` fails at launch, not silently in the node."""
    mod = _import_launch_module()
    from openral_core.exceptions import ROSConfigError

    with pytest.raises(ROSConfigError, match="robot_yaml"):
        mod._cmd_vel_relay_nodes(robot_yaml="")
    (node,) = mod._cmd_vel_relay_nodes(robot_yaml="robots/r1pro/robot.yaml")
    assert node.node_executable == "twist_to_action_relay_node.py"


_REPO_ROOT = _PKG_DIR.parents[1]


@pytest.mark.parametrize("config", [_CONFIG_PATH, _VISUAL_CONFIG_PATH], ids=["lidar", "visual"])
@pytest.mark.parametrize("robot", ["g1", "r1pro", "panda_mobile"])
def test_nav2_never_commands_a_twist_the_kernel_would_estop(robot: str, config: Path) -> None:
    """Rewritten Nav2 limits sit inside the manifest's ``max_base_*`` bounds (issue #405).

    Runs on the shipped base files. The smoother's per-axis box must
    fit the kernel's ``‖(vx, vy)‖`` disk; a limit already inside the bound must not be raised.
    """
    mod = _import_launch_module()
    import math

    from openral_core import RobotDescription

    safety = RobotDescription.from_yaml(str(_REPO_ROOT / "robots" / robot / "robot.yaml")).safety
    linear, angular = safety.max_base_linear_speed_m_s, safety.max_base_angular_speed_rad_s
    assert linear is not None and angular is not None
    capped = mod._speed_capped_params_file(str(config), linear, angular)
    base = yaml.safe_load(config.read_text())
    out = yaml.safe_load(Path(capped).read_text())
    Path(capped).unlink()

    def mppi(d: dict[str, Any]) -> dict[str, Any]:
        section: dict[str, Any] = d["controller_server"]["ros__parameters"]["FollowPath"]
        return section

    def smoother(d: dict[str, Any]) -> dict[str, Any]:
        section: dict[str, Any] = d["velocity_smoother"]["ros__parameters"]
        return section

    assert mppi(out)["vx_max"] == pytest.approx(min(mppi(base)["vx_max"], linear))
    assert mppi(out)["wz_max"] == pytest.approx(min(mppi(base)["wz_max"], angular))
    for key in ("max_velocity", "min_velocity"):
        vx, vy, wz = smoother(out)[key]
        # Doubles, or velocity_smoother rejects the parameter type.
        assert all(isinstance(v, float) for v in (vx, vy, wz)), smoother(out)[key]
        assert math.hypot(vx, vy) <= linear + 1e-9
        assert abs(wz) <= angular + 1e-9
        bvx, bvy, bwz = smoother(base)[key]
        assert abs(vx) <= abs(bvx) and abs(vy) <= abs(bvy) and abs(wz) <= abs(bwz)
    # Everything but the clamped keys survives the copy.
    for d in (base, out):
        del mppi(d)["vx_max"], mppi(d)["wz_max"]
        del smoother(d)["max_velocity"], smoother(d)["min_velocity"]
    assert out == base


def test_speed_cap_bounds_every_corner_of_an_asymmetric_smoother_box() -> None:
    """Mixed-sign corners (max vx with min vy) must sit inside the ‖v‖ disk too."""
    import math

    mod = _import_launch_module()
    params: dict[str, Any] = {
        "controller_server": {"ros__parameters": {"FollowPath": {"vx_max": 1.0, "wz_max": 2.0}}},
        "velocity_smoother": {
            "ros__parameters": {
                "max_velocity": [0.5, 0.1, 2.0],
                "min_velocity": [-0.1, -0.5, -2.0],
            }
        },
    }
    mod._cap_speeds(params, 0.5, 1.0)
    smoother = params["velocity_smoother"]["ros__parameters"]
    hi, lo = smoother["max_velocity"], smoother["min_velocity"]
    for vx in (hi[0], lo[0]):
        for vy in (hi[1], lo[1]):
            assert math.hypot(vx, vy) <= 0.5 + 1e-9, (vx, vy)
    assert (hi[2], lo[2]) == (1.0, -1.0)


def test_speed_cap_refuses_a_params_file_without_the_limits_it_must_cap() -> None:
    """A custom params file without MPPI/smoother limits fails loudly, never launches uncapped."""
    mod = _import_launch_module()
    from openral_core.exceptions import ROSConfigError

    params: dict[str, Any] = {"controller_server": {"ros__parameters": {"FollowPath": {}}}}
    with pytest.raises(ROSConfigError, match="vx_max"):
        mod._cap_speeds(params, 0.5, 1.0)


@pytest.mark.parametrize("config", [_CONFIG_PATH, _VISUAL_CONFIG_PATH], ids=["lidar", "visual"])
def test_a_differential_base_docks_through_the_rotation_shim(config: Path) -> None:
    """``base_kinematics: differential`` wraps MPPI in the shim and tightens the goal checker."""
    mod = _import_launch_module()
    out_path = mod._speed_capped_params_file(str(config), None, None, differential=True)
    out = yaml.safe_load(Path(out_path).read_text())["controller_server"]["ros__parameters"]
    Path(out_path).unlink()
    follow_path = out["FollowPath"]
    assert follow_path["plugin"] == "nav2_rotation_shim_controller::RotationShimController"
    assert follow_path["primary_controller"] == "nav2_mppi_controller::MPPIController"
    assert follow_path["rotate_to_goal_heading"] is True
    assert follow_path["GoalAngleCritic"]["threshold_to_consider"] == mod.DIFF_DOCK_XY_TOLERANCE_M
    assert follow_path["rotate_to_heading_angular_vel"] <= follow_path["wz_max"]
    assert follow_path["vx_max"] > 0  # MPPI's own params stay under FollowPath for the primary
    assert out["general_goal_checker"]["xy_goal_tolerance"] == mod.DIFF_DOCK_XY_TOLERANCE_M
    assert out["general_goal_checker"]["yaw_goal_tolerance"] == mod.DIFF_DOCK_YAW_TOLERANCE_RAD
    # Accepted only on a stopped base, and the shim slows into the heading.
    assert out["general_goal_checker"]["plugin"] == "nav2_controller::StoppedGoalChecker"
    assert out["general_goal_checker"]["rot_stopped_velocity"] == mod.DIFF_DOCK_STOPPED_RAD_S
    assert out["general_goal_checker"]["trans_stopped_velocity"] == mod.DIFF_DOCK_STOPPED_M_S
    assert follow_path["max_angular_accel"] == mod.DIFF_DOCK_TURN_ACCEL_RAD_S2
    # The shim's terminal in-place turn must count as progress.
    assert out["progress_checker"]["plugin"] == "nav2_controller::PoseProgressChecker"
    assert out["progress_checker"]["required_movement_angle"] > 0

    # Omni bases keep the base file untouched.
    assert mod._speed_capped_params_file(str(config), None, None) == str(config)


def test_differential_docking_refuses_a_non_mppi_controller() -> None:
    mod = _import_launch_module()
    from openral_core.exceptions import ROSConfigError

    server = {
        "FollowPath": {"plugin": "dwb_core::DWBLocalPlanner", "GoalAngleCritic": {}},
        "general_goal_checker": {},
        "progress_checker": {},
    }
    with pytest.raises(ROSConfigError, match="MPPI"):
        mod._dock_differential({"controller_server": {"ros__parameters": server}})


def test_differential_docking_caps_the_shim_turn_and_accepts_a_wrapped_mppi() -> None:
    """The shim never turns faster than ``wz_max``; an already-shimmed MPPI file is accepted."""
    mod = _import_launch_module()
    params = yaml.safe_load(_CONFIG_PATH.read_text())
    mod._cap_speeds(params, None, 0.3)
    mod._dock_differential(params)
    mod._dock_differential(params)  # idempotent: the shim-wrapped file is accepted again
    follow_path = params["controller_server"]["ros__parameters"]["FollowPath"]
    assert follow_path["rotate_to_heading_angular_vel"] == pytest.approx(0.3)


def test_controller_failure_backs_the_base_up_first_then_clears() -> None:
    """The tree is Nav2's installed stock tree plus one ``ForceSuccess(BackUp)``, before the clear.

    A docked AMR that MPPI leaves stuck must back out on the controller's FIRST failure: the
    reasoner re-sends a stuck goal after one failure, so the stock round robin never reaches
    BackUp (aisle t58). Backing up before the clear checks the reverse path on the costmap that
    still remembers what is behind the base; ``ForceSuccess`` keeps the stock clear-and-retry
    when the backup fails.
    """
    import xml.etree.ElementTree as ET

    mod = _import_launch_module()
    stock = mod._stock_nav_to_pose_tree()
    built = ET.fromstring(mod.backup_recovery_tree(stock, 0.095, 0.05))
    sequence = built.find(".//RecoveryNode[@name='FollowPath']/Sequence")
    assert sequence is not None
    assert [el.tag for el in sequence] == [
        "WouldAControllerRecoveryHelp",
        "ForceSuccess",
        "ClearEntireCostmap",
    ]
    (backup,) = list(sequence[1])
    assert backup.tag == "BackUp"
    assert float(backup.get("backup_dist", "nan")) == pytest.approx(0.095)
    assert float(backup.get("backup_speed", "nan")) == pytest.approx(0.05)
    # Nothing else differs from the installed stock tree.
    sequence.remove(sequence[1])
    assert ET.tostring(built) == ET.tostring(ET.parse(stock).getroot())


def test_the_settle_tree_verifies_a_still_base_before_success() -> None:
    """Navigation, then up to N x (Wait, check, Wait, Timeout(check)): nothing else."""
    import xml.etree.ElementTree as ET

    mod = _import_launch_module()
    stock = mod._stock_nav_to_pose_tree()
    for base in (Path(stock).read_text(), mod.backup_recovery_tree(stock, 0.095, 0.05)):
        built = ET.fromstring(mod.settle_tree(base, 1.5, 4))
        settle = built.find(".//Sequence[@name='NavigateAndSettle']")
        assert settle is not None
        navigate, retry = list(settle)
        assert navigate.get("name") == "NavigateWithReplanning"
        # No GoalUpdated guard: a ReactiveFallback halts it on every tick the checks run.
        assert built.find(".//Sequence[@name='NavigateAndSettle']//GoalUpdated") is None
        assert retry.tag == "RetryUntilSuccessful"
        assert retry.get("num_attempts") == "4"
        (attempt,) = list(retry)
        settle_wait, correct, stand_wait, verify = list(attempt)
        for wait in (settle_wait, stand_wait):
            assert wait.tag == "Wait"
            assert float(wait.get("wait_duration", "nan")) == pytest.approx(1.5)
        # The verification must succeed at once: a check that drives a correction times out.
        assert verify.tag == "Timeout"
        assert int(verify.get("msec", "0")) == mod.DOCK_VERIFY_TIMEOUT_MS
        (still,) = list(verify)
        rate = navigate.find("RateController")
        plan = navigate.find(".//ComputePathToPose")
        follow = navigate.find(".//FollowPath")
        assert rate is not None and plan is not None and follow is not None
        for check in (correct, still):
            # Each check replans to the live {goal} at the navigation's rate while it follows,
            # into its own path, as the navigation's {path} is emptied when the controller
            # succeeds while a replan is in flight (ComputePathToPose.halt).
            assert check.tag == "PipelineSequence"
            replanning, recheck = list(check)
            assert replanning.tag == "RateController"
            assert replanning.get("hz") == rate.get("hz")
            (replan,) = list(replanning)
            assert replan.tag == "ComputePathToPose"
            assert replan.get("goal") == "{goal}"
            assert replan.get("path") == "{settle_path}"
            assert {k: v for k, v in replan.attrib.items() if k not in ("name", "path")} == {
                k: v for k, v in plan.attrib.items() if k != "path"
            }
            assert recheck.tag == "FollowPath"
            assert recheck.get("path") == "{settle_path}"
            assert {k: v for k, v in recheck.attrib.items() if k not in ("name", "path")} == {
                k: v for k, v in follow.attrib.items() if k != "path"
            }
        # Still the first child of the outer recovery: a failed settle gets its recovery.
        recovery = built.find(".//RecoveryNode[@name='NavigateRecovery']")
        assert recovery is not None
        assert next(iter(recovery)) is settle
        # Unwrapped, it is the tree it was built from.
        recovery.remove(settle)
        recovery.insert(0, navigate)
        assert ET.tostring(built) == ET.tostring(ET.fromstring(base))
    default = mod.settle_tree(Path(stock).read_text(), 1.0)
    assert f'num_attempts="{mod.DOCK_SETTLE_ATTEMPTS}"' in default


def test_settle_tree_refuses_a_tree_without_the_navigation_sequence() -> None:
    from openral_core.exceptions import ROSConfigError

    mod = _import_launch_module()
    with pytest.raises(ROSConfigError, match="NavigateWithReplanning"):
        mod.settle_tree('<root><BehaviorTree ID="MainTree"><Wait/></BehaviorTree></root>', 1.0)


def test_shipped_configs_leave_the_tree_key_unset() -> None:
    """An empty ``default_nav_to_pose_bt_xml`` is a file name to Nav2: every goal aborts.

    nav2 1.3.14, reproduced: ``Behavior tree threw exception: Empty Tree``. The launch sets the
    key by full path or not at all.
    """
    for name in ("nav2_panda_mobile.yaml", "nav2_visual.yaml"):
        cfg = yaml.safe_load((_PKG_DIR / "config" / name).read_text())
        assert "default_nav_to_pose_bt_xml" not in cfg["bt_navigator"]["ros__parameters"]


def test_the_tree_choice_per_launch() -> None:
    """Sized for a base with a footprint polygon; Nav2's stock tree, with the reason, otherwise."""
    from openral_core import RobotDescription

    mod = _import_launch_module()
    cfg = yaml.safe_load(_CONFIG_PATH.read_text())
    amr = RobotDescription.from_yaml(str(_PKG_DIR.parents[1] / "robots/openamrobot_v2/robot.yaml"))
    backup_m, speed = mod.nav_to_pose_tree(cfg, amr)
    assert backup_m == pytest.approx(0.095, abs=1e-3)
    assert speed == pytest.approx(min(0.10, amr.safety.max_base_linear_speed_m_s or 0.10))
    assert mod.nav_to_pose_tree(cfg, None) == "no robot_yaml"
    assert "no footprint_polygon" in mod.nav_to_pose_tree(
        cfg, amr.model_copy(update={"footprint_polygon": None})
    )
    circle = [
        (0.3 * math.cos(k * math.pi / 32), 0.3 * math.sin(k * math.pi / 32)) for k in range(64)
    ]
    assert "turns in place" in mod.nav_to_pose_tree(
        cfg, amr.model_copy(update={"footprint_polygon": circle})
    )
    own = copy.deepcopy(cfg)
    own["bt_navigator"]["ros__parameters"]["default_nav_to_pose_bt_xml"] = "/opt/site/tree.xml"
    assert "names its own" in mod.nav_to_pose_tree(own, amr)
    # Padding and resolution come from the params file when it sets them.
    local = cfg["local_costmap"]["local_costmap"]["ros__parameters"]
    local.update(footprint_padding=0.0, resolution=0.1)
    assert mod.nav_to_pose_tree(cfg, amr)[0] == pytest.approx(
        math.hypot(0.415, 0.19) - 0.415 + 0.1, abs=1e-3
    )


def test_the_backup_distance_clears_an_obstacle_dead_ahead() -> None:
    """Back off ``circumscribed - front`` of the padded outline, plus one costmap cell: enough
    to turn in place by an obstacle dead ahead. Not enough for one beside the base."""
    mod = _import_launch_module()
    rect = [(0.4, 0.3), (-0.4, 0.3), (-0.4, -0.3), (0.4, -0.3)]
    # Padded to 0.41 x 0.31: circumscribed hypot(0.41, 0.31), front 0.41, + 0.05.
    assert mod.backup_distance_m(rect, 0.01, 0.05) == pytest.approx(
        math.hypot(0.41, 0.31) - 0.41 + 0.05, abs=1e-3
    )
    # Origin off-centre towards the back: the front is nearer the turning circle's edge.
    shifted = [(x - 0.2, y) for x, y in rect]
    assert mod.backup_distance_m(shifted, 0.0, 0.0) == pytest.approx(
        math.hypot(0.6, 0.3) - 0.2, abs=1e-3
    )
    # A concave outline (a notch in the front): the nearer +x crossing counts.
    notched = [
        (0.4, 0.3),
        (-0.4, 0.3),
        (-0.4, -0.3),
        (0.4, -0.3),
        (0.4, -0.1),
        (0.2, 0.0),
        (0.4, 0.1),
    ]
    assert mod.backup_distance_m(notched, 0.0, 0.0) == pytest.approx(0.5 - 0.2, abs=1e-3)
    circle = [
        (0.3 * math.cos(k * math.pi / 32), 0.3 * math.sin(k * math.pi / 32)) for k in range(64)
    ]
    assert mod.backup_distance_m(circle, 0.01, 0.05) is None
    assert mod.backup_distance_m(None, 0.01, 0.05) is None
    outside = [(1.0, 1.0), (2.0, 1.0), (2.0, 2.0)]  # origin outside the outline
    assert mod.backup_distance_m(outside, 0.0, 0.0) is None


def test_only_a_differential_base_gets_the_settle_tree() -> None:
    """``settle_tree`` applies to ``base_kinematics: differential`` only, never to a named tree."""
    from openral_core import RobotDescription

    mod = _import_launch_module()
    params = yaml.safe_load(_CONFIG_PATH.read_text())

    def tree(robot: str, p: dict[str, Any]) -> str:
        desc = RobotDescription.from_yaml(str(_REPO_ROOT / "robots" / robot / "robot.yaml"))
        text, _log = mod._nav_to_pose_tree_text(p, desc)
        return text or Path(mod._stock_nav_to_pose_tree()).read_text()

    assert "SettleAttempts" not in tree("panda_mobile", params)  # omni
    assert "SettleAttempts" in tree("openamrobot_v2", params)  # differential
    named = yaml.safe_load(_CONFIG_PATH.read_text())
    named["bt_navigator"]["ros__parameters"]["default_nav_to_pose_bt_xml"] = "/own/tree.xml"
    assert "SettleAttempts" not in tree("openamrobot_v2", named)
