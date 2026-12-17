"""The world-voxel resolution knob, and the cap that has to move with it.

``deploy_e2e.launch.py`` pinned the kernel's ``world_voxel_max_cells`` to the
literal ``614125`` with a comment saying it was ``85^3``, the worst case for
the then-fixed 1.05 m coverage ball at 25 mm cells. That is a *derived* quantity kept
by hand, and the failure mode when it drifts is the wrong direction: a kernel
reserving too few cells rejects every grid it is sent, which reads as an empty
world and is a fail-**open** on the world check.

These pin the derivation against the constant it replaced, and pin the override
that the programme note §5's resolution battery runs behind
(``docs/reference/collision-validation-evidence.md``).
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
LAUNCH = REPO_ROOT / "packages/openral_rskill_ros/launch/deploy_e2e.launch.py"


@pytest.fixture(scope="module")
def launch_module() -> ModuleType:
    """The real launch file, loaded by path — it is not an importable package."""
    for dep in ("launch", "launch_ros", "lifecycle_msgs", "openral_foxglove_bringup"):
        pytest.importorskip(dep, reason=f"{dep} is a module-level import of the launch file")
    spec = importlib.util.spec_from_file_location("deploy_e2e_launch", LAUNCH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["deploy_e2e_launch"] = module
    spec.loader.exec_module(module)
    return module


def test_self_filter_poses_the_kernels_model_with_manifest_and_upstream_joint_names(
    launch_module: ModuleType,
) -> None:
    """The real-path self-filter gets exactly the kernel's collision model, on the real fixture.

    Every ``collision_*`` key the kernel is handed goes to the filter unchanged,
    so the two can never pose different geometry; joints are indexed by the
    manifest names with the upstream ``sim_joint_name`` as an alias, which is
    what a vendor ``/joint_states`` spells.
    """
    pytest.importorskip("openral_safety", reason="the collision lowering lives in openral_safety")
    from openral_core import RobotDescription
    from openral_safety.envelope_loader import collision_params_from_description

    description = RobotDescription.from_yaml(str(REPO_ROOT / "robots/openarm/robot.yaml"))
    collision = collision_params_from_description(description)
    params = launch_module._self_filter_params(
        collision, description, "/openral_hal_openarm/joint_states", 0.03
    )
    for key, value in collision.items():
        if key.startswith("collision_"):
            assert params[key] == value, key
    assert params["collision_link_names"][0] == description.base_frame
    names = params["collision_joint_names"]
    aliases = params["collision_joint_aliases"]
    assert names == [j.name for j in description.joints]
    assert len(aliases) == len(names)
    assert aliases[names.index("left_joint1")] == "openarm_left_joint1"
    assert params["joint_states_topic"] == "/openral_hal_openarm/joint_states"
    assert params["padding_m"] == 0.03
    assert params["joint_state_period_s"] == pytest.approx(1.0 / 30.0)
    runtime_period = launch_module._self_filter_params(
        collision,
        description,
        "/joint_states",
        0.03,
        runtime_period_from_hal=True,
    )
    assert runtime_period["joint_state_period_from_hal"] is True
    assert runtime_period["joint_state_period_s"] == 0.0
    assert "joint_state_period_from_hal" not in params
    assert params["robot_mask_hand_links"] == list(description.hand_links())
    assert "robot_mask_enabled" not in params, "the robot mask is off unless cameras are named"
    masked = launch_module._self_filter_params(
        collision, description, "/joint_states", 0.03, ("top", "wrist")
    )
    assert masked["robot_mask_enabled"] is True
    assert masked["robot_mask_depth_topics"] == [
        "/openral/cameras/top/depth/image",
        "/openral/cameras/wrist/depth/image",
    ]
    assert masked["robot_mask_camera_info_topics"][0] == "/openral/cameras/top/depth/camera_info"
    assert masked["robot_mask_topics"][1] == "/openral/cameras/wrist/robot_mask"
    # The filtered cloud is the world map's input, never a camera topic (ADR-0108).
    assert not launch_module._SELF_FILTERED_CLOUD_TOPIC.startswith("/openral/cameras/")


def test_cpuset_prefix_is_off_by_default_and_refuses_garbage(
    launch_module: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    prefix = launch_module._cpuset_prefix
    monkeypatch.delenv("OPENRAL_PERCEPTION_CPUSET", raising=False)
    assert prefix("OPENRAL_PERCEPTION_CPUSET") == ""
    monkeypatch.setenv("OPENRAL_PERCEPTION_CPUSET", "12,13")
    assert prefix("OPENRAL_PERCEPTION_CPUSET") == "taskset -c 12,13 "
    monkeypatch.setenv("OPENRAL_PERCEPTION_CPUSET", "0-9")
    assert prefix("OPENRAL_PERCEPTION_CPUSET") == "taskset -c 0-9 "
    monkeypatch.setenv("OPENRAL_PERCEPTION_CPUSET", "12; rm -rf /")
    with pytest.raises(RuntimeError, match="not a taskset cpu list"):
        prefix("OPENRAL_PERCEPTION_CPUSET")


def test_the_cap_reproduces_the_constant_it_replaced(launch_module: ModuleType) -> None:
    """25 mm must still give exactly 614 125, or this refactor changed the shipped graph."""
    assert launch_module._world_voxel_max_cells(1.05, 0.025) == 614125


def test_the_cap_grows_with_a_finer_grid(launch_module: ModuleType) -> None:
    """A 15 mm ball needs 141^3 cells; a kernel still reserving 85^3 would reject every grid.

    That rejection is a fail-*open* on the world check — the kernel would carry
    on with no world obstacles at all — which is why the cap is derived here
    rather than left for someone to remember.
    """
    assert launch_module._world_voxel_max_cells(1.05, 0.015) == 141**3 == 2803221
    assert launch_module._world_voxel_max_cells(1.05, 0.0125) == 169**3


def test_the_cap_counts_the_lattice_snap_for_any_radius(launch_module: ModuleType) -> None:
    """The bridge's snapped lattice needs ``floor(2r/res + 1/2) + 1`` cells per axis.

    With a per-robot radius the fraction of ``2r/res`` is arbitrary; ``int(2r/res) + 1``
    undercounts by one layer whenever it is at least a half, and a kernel reserving
    too few cells rejects every grid (fail-open). Replays ``build_lattice``'s arithmetic
    for ball centres across a cell to find the worst case and checks the cap covers it.
    """
    import math

    for radius, res in ((0.871, 0.015), (1.04, 0.015), (1.089, 0.02), (0.5075, 0.015)):
        worst = 0
        for k in range(200):
            lo = -radius + k * res / 200.0  # every offset of the ball's minimum within a cell
            c0 = (math.floor(lo / res) + 0.5) * res
            worst = max(worst, math.floor((lo + 2.0 * radius - c0) / res) + 1)
        assert launch_module._world_voxel_max_cells(radius, res) >= worst**3, (radius, res)


def test_the_resolution_override_is_honoured_within_its_range(
    launch_module: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENRAL_OCTOMAP_RESOLUTION_M", "0.015")
    assert launch_module._octomap_resolution("sim") == 0.015
    assert launch_module._octomap_resolution("real") == 0.015


def test_an_unusable_resolution_falls_back_to_the_shipped_default(
    launch_module: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Anything the lattice cannot place must not become a silently empty grid.

    ``build_lattice`` refuses a non-positive resolution and
    ``kMaxCellsPerAxis`` refuses one too fine, and both refusals publish an
    *empty* grid — every obstacle dropped. Falling back to the shipped default
    is the safe reading of a typo.
    """
    for bad in ("", "   ", "not-a-number", "0", "-0.015", "1.5"):
        monkeypatch.setenv("OPENRAL_OCTOMAP_RESOLUTION_M", bad)
        assert launch_module._octomap_resolution("sim") == 0.015, bad
        assert launch_module._octomap_resolution("real") == 0.02, bad


def test_the_trailing_sweep_is_sim_only_and_within_the_filters_cap(
    launch_module: ModuleType,
) -> None:
    """#418 (Spark R16): sim pads the self-filter by the robot's last 0.2 s; real stays off.

    The node refuses a value past its own `kMaxTrailingSweepS` (0.5 s) and forwards nothing.
    """
    assert launch_module._self_filter_trailing_sweep_s("sim") == 0.2
    assert launch_module._self_filter_trailing_sweep_s("real") == 0.0
    assert 0.0 < launch_module._self_filter_trailing_sweep_s("sim") <= 0.5


def test_the_shipped_defaults_are_15_mm_in_sim_and_20_mm_on_hardware(
    launch_module: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """#253's ruling, and the half of it that deliberately did NOT move.

    Sim ships 15 mm: replayed on the real kernel over identical payload poses,
    the DOP-only field-typical payload goes from 154 false stops of 182
    genuinely-clear poses (box @ 25 mm) to 15 (refined @ 15 mm), every real
    contact still caught. The terms ADD, so this only pays alongside #266 --
    15 mm alone was 10%.

    Real hardware ships 20 mm -- finer than the 50 mm it replaces, coarser than
    sim's 15 mm, and on sim evidence alone. No real map has been measured at
    any resolution: sim rasterises a kitchen's own solid geometry, a real map
    is depth-camera derived and dilated by the octree->grid bridge, and its
    error budget is larger, with depth noise and extrinsics sitting beside the
    quantisation term this shrinks.

    The two values stay DIFFERENT on purpose, which is the point of this test:
    a later edit that collapses them to one number would be asserting the two
    maps have the same error budget, and nothing has shown that.
    """
    monkeypatch.delenv("OPENRAL_OCTOMAP_RESOLUTION_M", raising=False)
    assert launch_module._octomap_resolution("sim") == 0.015
    assert launch_module._octomap_resolution("real") == 0.02
    assert launch_module._octomap_resolution("sim") != launch_module._octomap_resolution("real")
    # Both inside `kMaxCells` (4 000 000), with the real grid the roomier one.
    assert launch_module._world_voxel_max_cells(1.05, 0.02) == 1191016
    # 15 mm is the finest value that ships without touching `kMaxCells`:
    # 141/axis is 2 803 221 against the 4 000 000 guard, where 12.5 mm needs
    # 4 826 809 and is refused outright.
    assert launch_module._world_voxel_max_cells(1.05, 0.015) == 2803221
    assert launch_module._world_voxel_max_cells(1.05, 0.015) < 4_000_000


def _load_tool(name: str) -> ModuleType:
    """``tools/`` is not an installed package — load by path, as the other tool tests do."""
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / "tools" / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def test_the_transport_probe_sizes_the_grid_the_kernel_reserves(launch_module: ModuleType) -> None:
    """The probe's cell derivation is a hand-copy of the launch file's; pin them together.

    ``voxel_transport_probe`` re-derives the grid from its own ``RADIUS_M``
    literal rather than importing the launch file, which is not importable as a
    package. If the derivation ever moves, the probe would keep timing a message
    of the *old* size while the kernel reserved the new one — and the wire latency
    it reports is the term the whole 25 -> 15 mm trade is settled on. A
    wrong-sized message would not fail; it would quietly measure the wrong lever.
    The radius itself is per robot now; the probe's is the largest in-tree arm's
    order of magnitude (franka_panda's ball is 1.089 m).
    """
    pytest.importorskip("openral_msgs", reason="the probe imports openral_msgs at module level")
    probe = _load_tool("voxel_transport_probe")

    for resolution in (0.025, 0.015, 0.0125):
        assert probe.per_axis(resolution) ** 3 == launch_module._world_voxel_max_cells(
            probe.RADIUS_M, resolution
        )


def test_the_quantisation_gain_matches_the_matrix_budget_it_is_derived_from() -> None:
    """8.66 mm is the difference of two half body-diagonals, not a typed-in constant.

    ``stop_ee_speed.QUANTISATION_GAIN_M`` is what every staleness figure in
    the programme note §5 (``docs/reference/collision-validation-evidence.md``) is
    weighed against, and ``validation_matrix.quantization_budget_m``
    is the canonical form of the same derivation. They are written out
    separately, so they can drift apart silently.
    """
    stop_ee_speed = _load_tool("stop_ee_speed")
    validation_matrix = _load_tool("validation_matrix")

    expected = validation_matrix.quantization_budget_m(
        0.025
    ) - validation_matrix.quantization_budget_m(0.015)
    assert pytest.approx(expected) == stop_ee_speed.QUANTISATION_GAIN_M
    assert pytest.approx(8.66, abs=0.01) == stop_ee_speed.QUANTISATION_GAIN_M * 1e3


def test_voxel_freshness_is_the_declared_rig_value_and_never_exceeds_the_deadline(
    launch_module: ModuleType,
) -> None:
    """The bridge's ``max_octree_age_s`` never exceeds the kernel's voxel deadline (Entry 033).

    Both are ``DeployRuntime`` fields now, not Thor-tuned constants: the launch takes the
    scene's pair, defaults the age to the deadline, and refuses a bound above it, so a
    silent octree still ends in the kernel's ``DROP_VOXEL_UNAVAILABLE`` within bound +
    deadline whoever launches it. And the launch must pass the pair to the right nodes.
    """
    from openral_core import DeployRuntime
    from pydantic import ValidationError

    rig_from = launch_module._rig_from_launch_args

    def freshness(deadline: str, age: str) -> tuple[float, float]:
        rig = rig_from({"world_voxel_deadline_s": deadline, "max_octree_age_s": age})
        d, a = rig.voxel_freshness_s
        return d * 1000.0, a

    default_deadline, default_age = DeployRuntime().voxel_freshness_s
    assert freshness("", "") == (default_deadline * 1000.0, default_age)
    assert default_age <= default_deadline
    for deadline, age in (("2.0", ""), ("2.0", "2.0"), ("2.0", "0.8"), ("0.4", "")):
        deadline_ms, bound = freshness(deadline, age)
        assert deadline_ms == float(deadline) * 1000.0
        assert bound == (float(age) if age else float(deadline))
        assert bound <= deadline_ms / 1000.0
    with pytest.raises(ValidationError, match="must not exceed"):
        freshness("1.0", "1.5")
    with pytest.raises(ValidationError, match="must not exceed"):
        freshness("", str(default_deadline + 0.5))

    source = LAUNCH.read_text()
    assert '"max_octree_age_s": max_octree_age_s' in source
    assert '"world_voxel_deadline_ms": world_voxel_deadline_s * 1000.0' in source


def test_octomap_only_integrates_the_reach_box(launch_module: ModuleType) -> None:
    """The input clip is the ball's reach box, inside the ball's bounding box.

    Thor, 2026-10-02: with 4 m rays and no clip, octomap_server integrated the floor
    0.7 m below the base and the wall 3 m out — most of the ZED cloud — and ran at
    ~2 Hz with multi-second gaps, i.e. a map the kernel's deadline kept failing closed on.
    """
    ball = launch_module._CoverageBall(
        (0.0, 0.0, 0.0), 0.871, (-0.7, -0.86, -0.717), (0.7, 0.82, 0.7)
    )
    from openral_core import RobotDescription

    openarm = RobotDescription.from_yaml(str(REPO_ROOT / "robots" / "openarm" / "robot.yaml"))
    bounds = launch_module._octomap_input_bounds(ball, openarm)
    assert bounds == {
        "point_cloud_min_x": -0.7,
        "point_cloud_min_y": -0.86,
        "point_cloud_min_z": -0.717,
        "point_cloud_max_x": 0.7,
        "point_cloud_max_y": 0.82,
        "point_cloud_max_z": 0.7,
    }


def test_a_mobile_robot_keeps_every_return_near_it(launch_module: ModuleType) -> None:
    """No input clip on a mobile base: octomap_server clips in its frame_id (odom).

    A box about the base, applied in odom, stays at the start pose: once OpenAMRobot 2.0
    drove off it in the Isaac warehouse, every head ZED return was dropped and the map
    near the robot stayed empty (measured on octomap_server, Jazzy: a return 0.5 m ahead
    of a base 10 m from the odom origin is dropped by a +-1 m clip).
    """
    from openral_core import RobotDescription

    ball = launch_module._CoverageBall((0.0, 0.0, 1.0), 1.2, (-1.0, -1.0, 0.0), (1.0, 1.0, 2.0))
    amr = RobotDescription.from_yaml(str(REPO_ROOT / "robots" / "openamrobot_v2" / "robot.yaml"))
    assert launch_module._octomap_frames(amr) == (amr.odom_frame, amr.base_frame)
    assert launch_module._octomap_input_bounds(ball, amr) == {}


def test_workcell_self_collision_margin_tightens_but_never_loosens(
    launch_module: ModuleType,
) -> None:
    """The kernel's self-collision margin honours an explicit workcell clearance.

    It used to come from the robot manifest alone (and the MJCF lowering got
    0.0), so a workcell's requested clearance never reached the kernel.
    """
    from openral_core import RobotDescription, SafetyEnvelope

    description = RobotDescription.from_yaml(str(REPO_ROOT / "robots/so101_follower/robot.yaml"))
    robot_margin = description.safety.self_collision_margin_m
    effective = launch_module._effective_self_collision_margin
    assert effective(description, None) == robot_margin
    assert effective(description, SafetyEnvelope()) == robot_margin  # nothing set explicitly
    assert effective(description, SafetyEnvelope(self_collision_margin_m=0.02)) == 0.02
    looser = SafetyEnvelope(self_collision_margin_m=robot_margin - 0.01)
    assert effective(description, looser) == robot_margin
    # A NaN reads False on ``<``; it (and inf) must not pass as a tightening.
    for bad in (float("nan"), float("inf"), float("-inf")):
        assert effective(description, SafetyEnvelope(self_collision_margin_m=bad)) == robot_margin


def test_a_robot_without_hands_sends_no_empty_hand_list(launch_module: ModuleType) -> None:
    """launch_ros turns an empty list into () and refuses it, killing the whole launch."""
    pytest.importorskip("openral_safety", reason="the collision lowering lives in openral_safety")
    from openral_core import RobotDescription
    from openral_safety.envelope_loader import collision_params_from_description

    description = RobotDescription.from_yaml(str(REPO_ROOT / "robots/ur5e/robot.yaml"))
    assert not description.hand_links()
    collision = collision_params_from_description(description)
    params = launch_module._self_filter_params(collision, description, "/joint_states", 0.02)
    assert "robot_mask_hand_links" not in params


def test_a_mobile_manipulator_filter_poses_the_model_in_its_base_frame(
    launch_module: ModuleType,
) -> None:
    """The filter gets the kernel's base dofs and the manifest base_frame on a mobile base, so it
    holds the planar joints at zero and needs no `world` in TF; a fixed arm gets neither."""
    pytest.importorskip("openral_safety", reason="the collision lowering lives in openral_safety")
    from openral_core import RobotDescription
    from openral_safety.envelope_loader import collision_params_from_description

    amr = RobotDescription.from_yaml(str(REPO_ROOT / "robots/openamrobot_v2/robot.yaml"))
    collision = collision_params_from_description(amr)
    base_dofs = launch_module._collision_base_dofs(amr, collision)
    params = launch_module._self_filter_params(
        collision, amr, "/joint_states", 0.02, base_dofs=base_dofs
    )
    assert params["collision_base_dofs"] == base_dofs == [0, 1, 2]
    assert params["base_frame"] == amr.base_frame == "base_footprint"
    arm = RobotDescription.from_yaml(str(REPO_ROOT / "robots/openarm/robot.yaml"))
    fixed = launch_module._self_filter_params(
        collision_params_from_description(arm), arm, "/joint_states", 0.02
    )
    # A fixed arm has no base dofs but is posed in its base_frame too (as the kernel checks it).
    assert "collision_base_dofs" not in fixed
    assert fixed["base_frame"] == arm.base_frame == "openarm_base"


def test_the_bridge_clears_the_body_the_self_filter_poses(
    launch_module: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The voxel bridge's self-body clear gets exactly the self-filter's model, joint-state
    stream and base frame (the two-robot aisle's AMR), and is off without a model. Its padding
    is the self-filter's, capped at the kernel's stop band (#868, #869)."""
    monkeypatch.delenv("OPENRAL_OCTOMAP_RESOLUTION_M", raising=False)
    pytest.importorskip("openral_safety", reason="the collision lowering lives in openral_safety")
    from openral_core import RobotDescription
    from openral_safety.envelope_loader import collision_params_from_description

    amr = RobotDescription.from_yaml(str(REPO_ROOT / "robots/openamrobot_v2/robot.yaml"))
    collision = collision_params_from_description(amr)
    base_dofs = launch_module._collision_base_dofs(amr, collision)
    topic = "/openral_hal/joint_states"
    sim = {
        "world_margin_m": launch_module._world_voxel_margin_m("sim"),
        "resolution_m": launch_module._octomap_resolution("sim"),
    }
    filt = launch_module._self_filter_params(collision, amr, topic, 0.03, base_dofs=base_dofs)
    clear = launch_module._bridge_self_clear_params(
        collision, amr, topic, 0.03, base_dofs=base_dofs, **sim
    )
    for key, value in filt.items():
        if key.startswith("collision_") or key in ("base_frame", "joint_states_topic"):
            assert clear[key] == value, key
    assert clear["self_clear_enabled"] is True
    assert filt["padding_m"] == 0.03
    band = sim["world_margin_m"] + 0.5 * sim["resolution_m"]
    assert band < 0.03
    assert clear["self_clear_padding_m"] == pytest.approx(band)
    assert launch_module._bridge_self_clear_params({}, amr, topic, 0.03, **sim) == {}


def test_the_self_clear_never_reaches_past_the_kernels_stop_band(
    launch_module: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A cell the clear removes lies inside the kernel's stop band: its centre is at most the
    world margin + half a cell from the body, so face-on its cube is within the margin
    (#868, #869)."""
    from openral_core import RobotDescription

    monkeypatch.delenv("OPENRAL_OCTOMAP_RESOLUTION_M", raising=False)

    d = RobotDescription.from_yaml(str(REPO_ROOT / "robots/panda_mobile/robot.yaml"))
    for mode in ("sim", "real"):
        margin = launch_module._world_voxel_margin_m(mode)
        res = launch_module._octomap_resolution(mode)
        for padding in (0.0, 0.004, 0.02, 0.1):
            got = launch_module._bridge_self_clear_params(
                {"collision_n_links": 1},
                d,
                "/joint_states",
                padding,
                world_margin_m=margin,
                resolution_m=res,
            )["self_clear_padding_m"]
            assert got == min(padding, margin + 0.5 * res), (mode, padding)


def test_the_sim_graph_hands_the_bridge_the_capped_padding(
    launch_module: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The composed deploy graph, not just the helper: the Isaac panda_mobile scene (#868,
    #869) runs the self-filter at its own padding and gives the voxel bridge that padding
    capped at the sim kernel's stop band."""
    from launch_ros.utilities import evaluate_parameters

    from tests.unit.test_deploy_e2e_camera_wiring import _compose_actions

    monkeypatch.delenv("OPENRAL_OCTOMAP_RESOLUTION_M", raising=False)
    actions, context = _compose_actions(
        launch_module,
        monkeypatch,
        robot_yaml=str(REPO_ROOT / "robots/panda_mobile/robot.yaml"),
        deploy_config=str(REPO_ROOT / "scenes/deploy/isaac_panda_mobile_warehouse.yaml"),
        hal_mode="sim",
        enable_octomap="true",
    )
    nodes = {n: a for a in actions if (n := getattr(a, "_Node__node_name", None))}

    def params(node: str) -> dict[str, object]:
        out: dict[str, object] = {}
        for p in evaluate_parameters(context, nodes[node]._Node__parameters):  # type: ignore[attr-defined]  # reason: launch_ros keeps a Node's parameters private
            if isinstance(p, dict):
                out.update(p)
        return out

    bridge = params("openral_octomap_voxel_bridge")
    band = launch_module._world_voxel_margin_m("sim") + 0.5 * launch_module._octomap_resolution(
        "sim"
    )
    assert bridge["self_clear_enabled"] is True
    assert bridge["self_clear_padding_m"] == pytest.approx(band)
    assert params("openral_robot_self_filter")["padding_m"] > band


@pytest.mark.parametrize("robot", ["openamrobot_v2", "panda_mobile", "panda_mobile_vslam"])
def test_every_mobile_manifest_has_a_base_chain_the_kernel_and_filter_can_pose(
    launch_module: ModuleType, robot: str
) -> None:
    """Root -> base_frame is exactly the planar base, with zero offsets, on each mobile fixture."""
    pytest.importorskip("openral_safety", reason="the collision lowering lives in openral_safety")
    from openral_core import RobotDescription
    from openral_safety.envelope_loader import collision_params_from_description

    d = RobotDescription.from_yaml(str(REPO_ROOT / f"robots/{robot}/robot.yaml"))
    assert launch_module._collision_base_dofs(d, collision_params_from_description(d)) == [0, 1, 2]


def test_a_base_chain_that_is_not_the_base_dofs_is_refused_at_launch(
    launch_module: ModuleType,
) -> None:
    """Posing the model in a base_frame the base dofs do not end at would misplace the filter's
    blind shell (and the kernel's model), so the launch refuses it for both consumers."""
    pytest.importorskip("openral_safety", reason="the collision lowering lives in openral_safety")
    from openral_core import RobotDescription
    from openral_core.exceptions import ROSConfigError
    from openral_safety.envelope_loader import collision_params_from_description

    amr = RobotDescription.from_yaml(str(REPO_ROOT / "robots/openamrobot_v2/robot.yaml"))
    collision = collision_params_from_description(amr)
    base_joints = list(amr.base_joints or [])
    refused = [
        amr.model_copy(update={"base_frame": "world"}),  # the root: no base dof on its chain
        amr.model_copy(update={"base_frame": "base_link"}),  # 0.098 m above base_footprint
        amr.model_copy(update={"base_frame": "lift_carriage_link"}),  # under the lift's dof
        amr.model_copy(update={"base_frame": "no_such_link"}),
        amr.model_copy(update={"base_joints": [*base_joints, "lift_joint"]}),  # extra dof
        amr.model_copy(update={"base_joints": base_joints[:2]}),  # yaw left out
    ]
    for description in refused:
        with pytest.raises(ROSConfigError):
            launch_module._collision_base_dofs(description, collision)
    offset = dict(collision)
    origins = list(offset["collision_origin_xyzrpy"])
    origins[6 * 1] = 0.1  # base_x_link sits 0.1 m off the root
    offset["collision_origin_xyzrpy"] = origins
    with pytest.raises(ROSConfigError):
        launch_module._collision_base_dofs(amr, offset)
