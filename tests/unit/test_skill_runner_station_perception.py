"""Station mode in the rSkill runner: per-skill perception activation (mobile base).

The decision comes from the manifest's ``actuators_required`` (real in-tree manifests here),
and the transitions drive a real rclpy lifecycle node over its real ``get_state`` /
``change_state`` services on a private context (no global ``rclpy.shutdown``; see
``test_skill_runner_deadline``). The runner method under test is bound to a plain rclpy node
carrying the two parameters and the callback group it reads.
"""

from __future__ import annotations

import importlib.util
import threading
from collections.abc import Iterator
from pathlib import Path
from types import MethodType, ModuleType
from typing import Any

import pytest

from tests.sim.safety._kernel_subprocess import isolated_domain_id

_REPO = Path(__file__).resolve().parents[2]


def _load_runner() -> ModuleType:
    src = _REPO / "packages/openral_rskill_ros/openral_rskill_ros/rskill_runner_node.py"
    spec = importlib.util.spec_from_file_location("_test_rskill_runner_station", src)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


pytestmark = pytest.mark.skipif(
    importlib.util.find_spec("rclpy") is None,
    reason="rclpy not on PYTHONPATH; source a ROS 2 install to run runner-node tests",
)


@pytest.mark.parametrize(
    ("skill", "wanted"),
    [
        ("rskill-nav2-navigate-to-pose", False),  # body_twist only: Nav2
        ("rskill-internvla_n1-mobile_base-vln", False),  # body_twist only: a VLN policy
        ("pi05-metal-pick-place", True),  # joint_position + gripper_position: pi0.5
        ("pi05-droid-jointpos-arena", True),
        ("rskill-moveit", True),  # an arm motion through MoveIt
        ("stage-for-manipulation", None),  # actuates nothing: perception left as it is
    ],
)
def test_the_manifest_decides_whether_a_skill_needs_the_station_perception(
    skill: str, wanted: bool | None
) -> None:
    from openral_rskill.loader import parse_rskill_manifest

    runner = _load_runner()
    manifest = parse_rskill_manifest(_REPO / "rskills" / skill / "rskill.yaml")
    assert runner.station_perception_wanted(manifest) is wanted


@pytest.fixture
def graph() -> Iterator[tuple[Any, Any, Any]]:
    """A runner-shaped node and a real lifecycle peer ``station_peer``, spinning."""
    import rclpy
    from rclpy.callback_groups import ReentrantCallbackGroup
    from rclpy.executors import MultiThreadedExecutor
    from rclpy.lifecycle import LifecycleNode, TransitionCallbackReturn

    ctx = rclpy.Context()
    rclpy.init(context=ctx)

    class Peer(LifecycleNode):  # type: ignore[misc]  # reason: rclpy untyped
        refuse_activate = False

        def on_activate(self, state: Any) -> Any:
            if self.refuse_activate:
                return TransitionCallbackReturn.FAILURE
            return super().on_activate(state)

    peer = Peer("station_peer", context=ctx)
    peer.trigger_configure()
    runner = rclpy.create_node("station_runner", context=ctx)
    runner.declare_parameter("station_perception_timeout_s", 5.0)
    runner._action_cb_group = ReentrantCallbackGroup()
    runner._station_clients = {}
    mod = _load_runner()
    for name in ("_station_transition", "_station_switch", "_station_call", "_station_service"):
        setattr(runner, name, MethodType(getattr(mod.RskillRunnerNode, name), runner))
    runner.declare_parameter("station_perception_service", "/station_peer/switch")
    from std_srvs.srv import SetBool

    peer.station_on = None

    def switch(req: Any, res: Any) -> Any:
        peer.station_on = bool(req.data)
        res.success = True
        return res

    peer.create_service(SetBool, "/station_peer/switch", switch)
    executor = MultiThreadedExecutor(context=ctx)
    executor.add_node(peer)
    executor.add_node(runner)
    spin = threading.Thread(target=executor.spin, daemon=True)
    spin.start()
    try:
        yield runner, peer, executor
    finally:
        executor.shutdown()
        runner.destroy_node()
        peer.destroy_node()
        rclpy.shutdown(context=ctx)
        spin.join(timeout=5.0)


def _state(peer: Any) -> str:
    return str(peer._state_machine.current_state[1])


def test_activate_then_deactivate_a_real_lifecycle_peer(graph: tuple[Any, Any, Any]) -> None:
    runner, peer, _ = graph
    assert _state(peer) == "inactive"
    runner._station_transition("station_peer", active=True, raise_on_failure=True)
    assert _state(peer) == "active"
    runner._station_transition("station_peer", active=True, raise_on_failure=True)  # unchanged
    assert _state(peer) == "active"
    runner._station_transition("station_peer", active=False, raise_on_failure=True)
    assert _state(peer) == "inactive"


def test_an_activation_raced_by_another_activator_is_accepted(
    graph: tuple[Any, Any, Any],
) -> None:
    """Another activator wins between the runner's state read and its ACTIVATE: no failure.

    The peer answers ``get_state`` with ``inactive`` and then activates (standing in for a
    reasoner ``lifecycle_transition`` or a launch handler), so the runner's ACTIVATE is
    redundant. rclpy refuses it (``success: false``); the runner re-reads the state, finds
    the goal reached and returns instead of raising ``ROSPerceptionStale``.
    """
    runner, peer, _ = graph
    serve = peer._service_get_state.callback
    raced: list[bool] = []

    def get_state_then_activate(req: Any, resp: Any) -> Any:
        resp = serve(req, resp)
        if not raced:
            raced.append(True)
            peer.trigger_activate()
        return resp

    peer._service_get_state.callback = get_state_then_activate
    runner._station_transition("station_peer", active=True, raise_on_failure=True)
    assert raced == [True]
    assert _state(peer) == "active"


def test_a_failed_activation_refuses_the_goal_naming_the_node(
    graph: tuple[Any, Any, Any],
) -> None:
    from openral_core.exceptions import ROSPerceptionStale

    runner, peer, _ = graph
    peer.refuse_activate = True
    with pytest.raises(ROSPerceptionStale, match="station_peer"):
        runner._station_transition("station_peer", active=True, raise_on_failure=True)
    # After the goal ends the deactivation is best effort: logged, never raised.
    runner._station_transition("station_peer", active=False, raise_on_failure=False)


def test_a_node_that_is_not_on_the_graph_refuses_the_goal(graph: tuple[Any, Any, Any]) -> None:
    from openral_core.exceptions import ROSPerceptionStale

    runner, _, _ = graph
    runner.set_parameters(
        [__import__("rclpy").parameter.Parameter("station_perception_timeout_s", value=0.5)]
    )
    with pytest.raises(ROSPerceptionStale, match="no_such_tracker"):
        runner._station_transition("no_such_tracker", active=True, raise_on_failure=True)


@pytest.fixture(scope="module")
def launch_module() -> Any:
    """The real launch file, loaded by path (``test_exemption_provider_launch``'s pattern)."""
    import sys

    for dep in ("launch", "launch_ros", "lifecycle_msgs", "openral_foxglove_bringup"):
        pytest.importorskip(dep, reason=f"{dep} is a module-level import of the launch file")
    src = _REPO / "packages/openral_rskill_ros/launch/deploy_e2e.launch.py"
    spec = importlib.util.spec_from_file_location("deploy_e2e_launch_station", src)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["deploy_e2e_launch_station"] = module
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize(
    ("robot", "tracking", "segmenter", "nodes", "station"),
    [
        # The tracker is never among the lifecycle-toggled nodes: it stays ACTIVE so its held
        # payloads reach the kernel while the base drives (station mode switches it instead).
        ("openamrobot_v2", "tracking", True, ["openral_segmenter"], True),
        ("openamrobot_v2", "on", False, [], True),
        ("openamrobot_v2", "off", True, [], False),
        ("openarm", "tracking", True, [], False),  # a fixed-base cell: always on, as before
    ],
)
def test_only_a_mobile_base_with_tracking_launches_its_perception_inactive(
    launch_module: Any, robot: str, tracking: str, segmenter: bool, nodes: list[str], station: bool
) -> None:
    from openral_core import RobotDescription

    description = RobotDescription.from_yaml(str(_REPO / "robots" / robot / "robot.yaml"))
    got = launch_module._station_perception_nodes(description, tracking, segmenter=segmenter)
    assert got == nodes
    assert launch_module._station_mode(description, tracking) is station


def test_the_poll_autostart_can_stop_at_configured(launch_module: Any) -> None:
    cmd = launch_module._poll_autostart("openral_object_tracker", 60.0, target="inactive").cmd
    flat = ["".join(str(getattr(p, "text", p)) for p in part) for part in cmd]
    assert flat[flat.index("--target") + 1] == "inactive"
    cmd = launch_module._poll_autostart("openral_object_tracker", 60.0).cmd
    flat = ["".join(str(getattr(p, "text", p)) for p in part) for part in cmd]
    assert flat[flat.index("--target") + 1] == "active"


def test_the_tracker_switch_is_a_real_service_round_trip(graph: tuple[Any, Any, Any]) -> None:
    runner, peer, _ = graph
    runner._station_switch(True, raise_on_failure=True)
    assert peer.station_on is True
    runner._station_switch(False, raise_on_failure=True)
    assert peer.station_on is False


def test_a_missing_tracker_switch_refuses_the_goal(graph: tuple[Any, Any, Any]) -> None:
    import rclpy
    from openral_core.exceptions import ROSPerceptionStale

    runner, _, _ = graph
    runner.set_parameters(
        [
            rclpy.parameter.Parameter("station_perception_service", value="/no/such/switch"),
            rclpy.parameter.Parameter("station_perception_timeout_s", value=0.5),
        ]
    )
    with pytest.raises(ROSPerceptionStale, match="/no/such/switch"):
        runner._station_switch(True, raise_on_failure=True)
    runner._station_switch(False, raise_on_failure=False)  # after a goal: logged, not raised


def _zone(name: str, aliases: tuple[str, ...], frame: str, x: float) -> Any:
    from openral_core import PlaceRegion, PlaceZone, Pose6D

    pose = Pose6D(xyz=(x, 0.0, 0.5), quat_xyzw=(0, 0, 0, 1), frame_id=frame)
    box = PlaceRegion(frame_id=frame, pose=pose, half_extents=(0.1, 0.06, 0.06))
    return PlaceZone(name=name, aliases=aliases, region=box)


def _shelf_zones() -> list[Any]:
    """The committed OpenArm shelf zones (``upper_slot_0..3``)."""
    import yaml
    from openral_core import PlaceZone
    from pydantic import TypeAdapter

    path = Path(__file__).resolve().parents[2] / (
        "scenes/deploy/place_zones/openarm_restock_shelf.yaml"
    )
    raw = yaml.safe_load(path.read_text())["place_zones"]
    return list(TypeAdapter(list[PlaceZone]).validate_python(raw))


# ponytail: the AMR aisle (six shelves) lives in the private Pro scene; three of its slots are
# built inline so CI keeps the candidate-set case instead of skipping it.
_AISLE = [_zone(f"s{k}_lower_slot_1", ("lower_slot_1",), "map", 2.0 * k) for k in (1, 2, 3)]
_AISLE_CANDIDATES = "zone:s1_lower_slot_1|s2_lower_slot_1|s3_lower_slot_1"
#: The fixed-cell twin's deploy-level placement queries: a DESTINATION from its graded task.
_WITH_DESTINATION = (
    '[{"label": "box", "count": "one", "role": "target"},'
    ' {"label": "shelf", "count": "one", "role": "destination"}]'
)


@pytest.mark.parametrize(
    ("robot", "zones", "prompt", "target", "mode", "queries"),
    [
        # The same slot at three map-frame shelves: every match, as a candidate set.
        (
            "openamrobot_v2",
            _AISLE,
            "put box x1 into lower slot 1",
            _AISLE_CANDIDATES,
            "tracking",
            "",
        ),
        # Pro `on`, reasoner-driven: no DESTINATION query anywhere, so the zone is named as
        # under `tracking` (AMR aisle 2026-11-16: no place allowance, the place stopped).
        ("openamrobot_v2", _AISLE, "put box x1 into lower slot 1", _AISLE_CANDIDATES, "on", ""),
        # `on` with a standing DESTINATION query: the tracked destination, no zone (as before).
        (
            "openamrobot_v2",
            _AISLE,
            "put box x1 into lower slot 1",
            "surface",
            "on",
            _WITH_DESTINATION,
        ),
        # `tracking` names the zone whatever the queries (unchanged).
        (
            "openamrobot_v2",
            _AISLE,
            "put box x1 into lower slot 1",
            _AISLE_CANDIDATES,
            "tracking",
            _WITH_DESTINATION,
        ),
        # A fixed-base cell with unique names: exactly as before.
        (
            "openarm",
            _shelf_zones(),
            "put box x3 into upper slot 2",
            "zone:upper_slot_2",
            "tracking",
            "",
        ),
        (
            "openarm",
            _shelf_zones(),
            "put box x3 onto the shelf",
            "surface",
            "tracking",
            "",
        ),
    ],
)
def test_the_runner_names_one_zone_or_the_station_candidates(
    robot: str, zones: list[Any], prompt: str, target: str, mode: str, queries: str
) -> None:
    import rclpy
    from openral_core import RobotDescription
    from pydantic import TypeAdapter

    ctx = rclpy.Context()
    rclpy.init(context=ctx)
    node = rclpy.create_node("zone_runner", context=ctx)
    try:
        from openral_core import PlaceZone

        node.declare_parameter(
            "place_zones_json", TypeAdapter(list[PlaceZone]).dump_json(zones).decode()
        )
        node.declare_parameter("object_tracking", mode)
        node.declare_parameter("object_queries_json", queries)
        node._description = RobotDescription.from_yaml(str(_REPO / "robots" / robot / "robot.yaml"))
        mod = _load_runner()
        for name in ("_tracking_queries", "_object_tracking_mode"):
            setattr(node, name, MethodType(getattr(mod.RskillRunnerNode, name), node))
        decide = MethodType(mod.RskillRunnerNode._goal_scope_place_declaration, node)
        assert decide(60.0, prompt=prompt).target_id == target
    finally:
        node.destroy_node()
        rclpy.shutdown(context=ctx)


@pytest.mark.parametrize(
    ("tracking", "evicted"),
    [
        ("off", ["omdet_locator", "second_locator"]),  # no tracker: every locator is evictable
        ("tracking", ["second_locator"]),
        ("on", ["second_locator"]),
    ],
)
def test_the_trackers_locator_is_not_evicted_for_vram_while_tracking(
    launch_module: Any, tracking: str, evicted: list[str]
) -> None:
    """The tracker grounds a goal's object queries through its locator DURING the goal, after
    the reasoner evicted its VRAM peers: evicted, every query failed ``detector_inactive``
    (q5090, 2026-11-16)."""
    specs = [{"node": "omdet_locator"}, {"node": "second_locator"}]
    assert launch_module._vram_locator_peers(specs, tracking) == evicted


def test_the_launch_gives_the_reasoner_the_scenes_declared_grasping_hand(
    launch_module: Any,
) -> None:
    """``grasp_contact_links`` is the deploy scene's grasp declaration's hand (a real scene),
    and nothing without a scene declaration (the reasoner then refuses an unnamed hand on a
    multi-hand robot, as before)."""
    from openral_core import DeployScene

    scene = DeployScene.from_yaml(str(_REPO / "scenes/deploy/isaac_leisaac_pick_orange.yaml"))
    assert scene.grasp_declaration is not None
    raw = scene.grasp_declaration.model_dump_json()
    assert launch_module._declared_grasp_contact_links(raw) == ["moving_jaw"]
    assert launch_module._declared_grasp_contact_links("") == []


_TWO_SLOTS = [
    _zone(f"s{k}_{slot}", (slot,), "map", 2.0 * k)
    for k in (1, 2)
    for slot in ("lower_slot_1", "upper_slot_2")
]


@pytest.mark.parametrize(
    ("prompt", "base_frame", "names"),
    [
        # One slot at two map-frame stations: the candidate set.
        (
            "put box x1 into lower slot 1",
            "base_footprint",
            ["s1_lower_slot_1", "s2_lower_slot_1"],
        ),
        # A zone named by its own name wins over the alias every station shares.
        ("put box x1 into s2 lower slot 1", "base_footprint", ["s2_lower_slot_1"]),
        # Two slots named: ambiguous, never both.
        ("box into upper slot 2 and lower slot 1", "base_footprint", []),
        # Two zones named by name: ambiguous.
        ("s1 lower slot 1 or s2 lower slot 1", "base_footprint", []),
        # No robot description (no base frame): no candidate set.
        ("put box x1 into lower slot 1", "", []),
        # Several matches in the base frame are not stations: ambiguous.
        ("put box x1 into lower slot 1", "map", []),
    ],
)
def test_the_prompt_names_one_zone_one_slots_stations_or_nothing(
    prompt: str, base_frame: str, names: list[str]
) -> None:
    mod = _load_runner()
    got = mod.place_zones_for_prompt(prompt, _TWO_SLOTS, base_frame=base_frame)
    assert [z.name for z in got] == names


def test_a_base_only_skill_turns_the_perception_off_best_effort(
    graph: tuple[Any, Any, Any],
) -> None:
    """A crashed segmenter or a missing switch must not refuse every Nav2 goal: turning the
    perception off before a base-only skill is logged, never raised."""
    import rclpy
    from openral_rskill.loader import parse_rskill_manifest

    runner, _, _ = graph
    mod = _load_runner()
    runner.declare_parameter("station_perception_nodes", ["no_such_segmenter"])
    runner.set_parameters(
        [
            rclpy.parameter.Parameter("station_perception_service", value="/no/such/switch"),
            rclpy.parameter.Parameter("station_perception_timeout_s", value=0.3),
        ]
    )
    for name in ("_station_perception_for", "_station_nodes"):
        setattr(runner, name, MethodType(getattr(mod.RskillRunnerNode, name), runner))
    nav2 = parse_rskill_manifest(_REPO / "rskills/rskill-nav2-navigate-to-pose/rskill.yaml")
    runner._station_perception_for(rskill_id="nav2", manifest=nav2)  # no raise


@pytest.mark.parametrize(
    ("robot", "hal_mode", "backend", "tolerance"),
    [
        ("openamrobot_v2", "sim", "isaacsim", 0.10),
        ("openarm", "sim", "isaacsim", 0.10),
        ("openamrobot_v2", "sim", "mujoco", 0.0),
        ("openamrobot_v2", "real", None, 0.0),
        ("so101_follower", "sim", "isaacsim", 0.0),
    ],
)
def test_only_an_isaac_twin_widens_the_starting_pose_arrival(
    launch_module: Any, robot: str, hal_mode: str, backend: str | None, tolerance: float
) -> None:
    from openral_core import RobotDescription

    name = RobotDescription.from_yaml(str(_REPO / "robots" / robot / "robot.yaml")).name
    got = launch_module._runner_starting_pose_tolerance(name, hal_mode, backend)
    assert got == tolerance


def test_a_wider_arrival_tolerance_never_skips_the_ramp() -> None:
    """``starting_pose_tolerance`` (an Isaac twin's arrival allowance) widens the arrival
    check only: a joint off by more than the manifest's tolerance is still ramped, then
    accepted where its gains let it settle."""
    import rclpy
    from openral_core import RobotDescription

    ctx = rclpy.Context()
    rclpy.init(context=ctx)
    node = rclpy.create_node("ramp_runner", context=ctx)
    try:
        node.declare_parameter("starting_pose_max_delta_per_s", 0.0)
        node.declare_parameter("starting_pose_tolerance", 0.12)
        node._description = RobotDescription.from_yaml(
            str(_REPO / "robots/openamrobot_v2/robot.yaml")
        )
        mod = _load_runner()
        bounds = MethodType(mod.RskillRunnerNode._starting_pose_bounds, node)
        names = [j.name for j in node._description.joints]
        target = [0.0] * len(names)
        current = list(target)
        current[names.index("left_joint4")] = -0.1
        assert mod.starting_pose_ramp_steps(current, target, bounds(arrival=False), 30.0) > 0
        assert mod.starting_pose_reached(current, target, bounds())
    finally:
        node.destroy_node()
        rclpy.shutdown(context=ctx)


def test_the_arms_move_to_the_manifests_arms_down_pose_and_wait_for_arrival() -> None:
    """Home: MoveIt plans the named joints to ``arms_down_pose`` and arrival is waited for; nothing
    is planned when every joint is held (the base, grippers, joints at home, out-of-range
    joints); no home pose is a no-op unless the reasoner asked for it (aisle t60-t63)."""
    from types import SimpleNamespace

    from openral_core.exceptions import ROSConfigError, ROSPlanningError, ROSRuntimeError

    runner = _load_runner()
    joints = [
        SimpleNamespace(name=n, role=role, position_limits=lim)
        for n, role, lim in (
            ("base_x", "base", None),
            ("base_y", "base", None),
            ("base_yaw", "base", None),
            ("lift", "torso", (0.0, 0.35)),
            ("arm_2", "arm", (-1.0, 1.0)),
            ("jaw", "gripper", (0.0, 0.8)),
        )
    ]
    names = [j.name for j in joints]
    description = SimpleNamespace(
        name="amr",
        joints=joints,
        base_joints=names[:3],
        arms_down_pose={"lift": 0.0, "arm_2": -0.45, "jaw": 0.76},  # a gripper named: still held
    )
    measured = {"q": [1.5, -2.0, 0.7, 0.2, 0.3, 0.1]}  # drove; a restock left the arm out
    plans: list[list[float]] = []
    arrives = {"on": True}
    arms_down_pose = description.arms_down_pose

    def plan(_gh: Any, *, cancellable: bool) -> None:
        q = list(measured["q"])
        plans.append(q)
        if arrives["on"]:  # MoveIt's plan brings the planned (non-gripper) joints home
            for i, j in enumerate(joints):
                if j.name in arms_down_pose and j.role != "gripper":
                    q[i] = arms_down_pose[j.name]
            measured["q"] = q

    log = SimpleNamespace(info=lambda *_a, **_k: None)
    clock = {"t": 0.0}
    params = {"action_applied_timeout_s": 0.1, "arms_home_radius_m": 0.05}
    # Hands off the trained home ("m"; None: no trained home, planned from anywhere) and
    # off the down pose.
    off: dict[str, float | None] = {"m": None, "down": 0.3}

    def now() -> SimpleNamespace:
        clock["t"] += 0.05  # the graph clock advances per read
        return SimpleNamespace(nanoseconds=int(clock["t"] * 1e9))

    node = SimpleNamespace(
        _description=description,
        _hal=SimpleNamespace(
            read_state=lambda: SimpleNamespace(name=names, position=list(measured["q"]))
        ),
        _cancel_requested=False,
        _arms_down_pose_missing_logged=False,
        get_logger=lambda: log,
        get_parameter=lambda name: SimpleNamespace(value=params[name]),
        get_clock=lambda: SimpleNamespace(now=now),
        _plan_arms_home=plan,
        _hands_off_home=lambda pose=None: off["down" if pose else "m"],
        _raise_if_safety_aborted=lambda _where: None,
        _starting_pose_bounds=lambda: [(1.0, 0.01)] * len(joints),
    )
    cls: Any = next(
        v for v in vars(runner).values() if isinstance(v, type) and hasattr(v, "_move_arms_home")
    )
    node._joint_positions_in_manifest_order = cls._joint_positions_in_manifest_order
    node._wait_arms_stowed = MethodType(cls._wait_arms_stowed, node)
    home = MethodType(cls._move_arms_home, node)
    goal = SimpleNamespace(is_cancel_requested=False)

    home(goal, "nav", required=False)
    # Planned and arrived: lift and arm home, the jaw (a carton it still grips) untouched.
    assert len(plans) == 1 and measured["q"] == [1.5, -2.0, 0.7, 0.0, -0.45, 0.1]
    # The lift measured out of range (2 mm below 0) is not taken as home: it is planned
    # home too (MoveIt clamps the start state into its limits).
    measured["q"] = [1.5, -2.0, 0.7, -0.002, -0.45, 0.1]
    home(goal, "nav", required=False)
    assert len(plans) == 2 and measured["q"][3] == 0.0
    # A robot with a trained home is planned down only from it (a hand within the radius).
    measured["q"] = [1.5, -2.0, 0.7, 0.0, 0.3, 0.1]
    off["m"] = 0.2
    with pytest.raises(ROSPlanningError, match=r"0\.20 m from arms_home_pose"):
        home(goal, "nav", required=False)
    off["down"] = None  # the distance to the down pose could not be read: not "near it"
    with pytest.raises(ROSPlanningError, match=r"0\.20 m from arms_home_pose"):
        home(goal, "nav", required=False)
    off["m"], off["down"] = 0.2, 0.01  # already all but down (a hair off): planned
    home(goal, "nav", required=False)
    assert len(plans) == 3
    off["m"], off["down"] = 0.03, 0.3
    measured["q"] = [1.5, -2.0, 0.7, 0.0, 0.3, 0.1]
    home(goal, "nav", required=False)
    assert len(plans) == 4
    off["m"] = None
    measured["q"] = [1.5, -2.0, 0.7, 0.0, -0.45, 0.1]  # already home: nothing to plan
    home(goal, "nav", required=False)
    assert len(plans) == 4
    # The arms never arrive: the goal fails before the skill (or the drive) starts.
    measured["q"] = [1.5, -2.0, 0.7, 0.0, 0.3, 0.1]
    arrives["on"] = False
    with pytest.raises(ROSRuntimeError, match="not at the home pose"):
        home(goal, "restock", required=True)
    params["action_applied_timeout_s"] = 0.0  # still sampled once: a typed error, not a crash
    with pytest.raises(ROSRuntimeError, match=r"\('arm_2', -0\.75\)"):
        home(goal, "restock", required=True)
    # No home pose: a drive goes as it is; a goal that asked for home is refused.
    description.arms_down_pose = None
    home(goal, "nav", required=False)
    assert len(plans) == 6
    with pytest.raises(ROSConfigError, match="declares no arms_down_pose"):
        home(goal, "restock", required=True)


def test_a_manipulation_goal_ends_with_the_arms_home_while_its_declarations_live() -> None:
    """At a manipulation goal's end (cancel included) the arms go home BEFORE the declarations
    are retracted; never after a safety stop; a failed move is logged, not raised (q5090 h5)."""
    from types import SimpleNamespace

    from openral_core import GraspDeclaration
    from openral_core.exceptions import ROSEStopRequested, ROSRuntimeError

    runner = _load_runner()
    cls: Any = next(
        v for v in vars(runner).values() if isinstance(v, type) and hasattr(v, "_home_at_goal_end")
    )
    events: list[str] = []
    warnings: list[str] = []
    off_home: dict[str, float | None] = {"m": None}

    def move(_gh: Any, _skill: str, *, required: bool, cancellable: bool) -> None:
        assert required is False and cancellable is False  # the goal's cancel is not the move's
        events.append("home")

    node: Any = SimpleNamespace(
        _home_after_goal=SimpleNamespace(is_cancel_requested=True),
        _estop_latched=False,
        _goal_stopped=lambda: node._estop_latched,
        _cancel_requested=True,
        _goal_lock=threading.Lock(),
        _active_skill_id="restock",
        _move_arms_home=move,
        # The hand holds the object: its allowance is kept for the move, before it starts.
        _held_object_ids=["carton_3"],
        _extend_grasp_declaration=lambda budget_s: events.append(f"extend_grasp:{budget_s:g}"),
        _retract_place_declaration=lambda: events.append("retract_place"),
        _retract_grasp_declaration=lambda: events.append("retract_grasp"),
        _hands_off_home=lambda: off_home["m"],
        _publish_active_task=lambda _t: None,
        get_logger=lambda: SimpleNamespace(warning=warnings.append, info=lambda _m: None),
    )
    node._home_at_goal_end = MethodType(cls._home_at_goal_end, node)
    node._clear_goal_state = MethodType(cls._clear_goal_state, node)
    reset = MethodType(cls._reset_active_goal, node)

    reset()
    # Home first, its grasp allowance extended to the cap; then the allowances go.
    cap = f"extend_grasp:{GraspDeclaration.MAX_TIMEOUT_S:g}"
    assert events == [cap, "home", "retract_place", "retract_grasp"]
    reset()  # the handle was consumed: a second reset moves nothing
    assert events[4:] == ["retract_place", "retract_grasp"]
    # A trained home: the arms stay where the goal ends (lowered before the next drive).
    node._home_after_goal, off_home["m"] = object(), 0.01
    events.clear()
    reset()
    assert "home" not in events and events[0] == "retract_place"
    off_home["m"] = None

    node._home_after_goal, node._estop_latched = object(), True  # a safety stop: never move
    events.clear()
    reset()
    assert "home" not in events

    def fails(_gh: Any, _skill: str, *, required: bool, cancellable: bool) -> None:
        raise ROSRuntimeError("arms not at the home pose")

    node._home_after_goal, node._estop_latched, node._move_arms_home = object(), False, fails
    reset()  # logged; the goal's own result stands
    assert any("arms_home_failed" in w for w in warnings)

    def stopped(_gh: Any, _skill: str, *, required: bool, cancellable: bool) -> None:
        raise ROSEStopRequested("safety stop latched while moving the arms home")

    node._home_after_goal, node._move_arms_home = object(), stopped
    node._active_goal = object()
    events.clear()
    with pytest.raises(ROSEStopRequested):  # never silenced (CLAUDE.md §1) ...
        reset()
    assert events[-2:] == ["retract_place", "retract_grasp"]  # ... and the goal is still cleared
    assert node._active_goal is None


def test_a_skill_trained_without_gravity_feed_forward_gets_it_back_before_the_move_home() -> None:
    """The switch ends before the goal-end home on every path (aisle m6, 2026-12-06).

    ``_finalize_goal`` homes before ``_reset_active_goal`` runs: the home ran with the twin's
    feed-forward still off, sagged ~0.1 rad short of a MoveIt waypoint and stalled.
    """
    from types import SimpleNamespace

    runner = _load_runner()
    cls: Any = next(
        v for v in vars(runner).values() if isinstance(v, type) and hasattr(v, "_home_at_goal_end")
    )
    events: list[str] = []
    published: list[bool] = []
    node: Any = SimpleNamespace(
        _gravity_off=True,
        _gravity_msg_cls=lambda: SimpleNamespace(data=None),
        _gravity_pub=SimpleNamespace(publish=lambda m: published.append(m.data)),
        _home_after_goal=object(),
        _estop_latched=False,
        _goal_stopped=lambda: node._estop_latched,
        _cancel_requested=False,
        _goal_lock=threading.Lock(),
        _active_skill_id="restock",
        _move_arms_home=lambda *_a, **_k: events.append(f"home gravity_off={node._gravity_off}"),
        _held_object_ids=["carton_3"],
        _extend_grasp_declaration=lambda budget_s: None,
        _hands_off_home=lambda: None,
        get_logger=lambda: SimpleNamespace(info=lambda _m: None, warning=lambda _m: None),
    )
    node._switch_gravity_compensation = MethodType(cls._switch_gravity_compensation, node)
    home = MethodType(cls._home_at_goal_end, node)
    home()  # `_finalize_goal`'s call
    assert published == [True]
    assert events == ["home gravity_off=False"]
    home()  # `_reset_active_goal`'s call: nothing left to switch
    assert published == [True]


def test_a_manipulation_skill_is_refused_on_a_base_that_never_settles() -> None:
    """The settle wait returns once the base holds still, and refuses the goal if it never does:
    an arm skill on a creeping base loses its station allowances mid-reach (aisle t53, t62)."""
    from types import SimpleNamespace

    from openral_core.exceptions import ROSEStopRequested, ROSRuntimeError

    runner = _load_runner()
    base = ["base_x", "base_y", "base_yaw"]
    sim = {"t": 0.0, "yaw": 0.0, "rate": 0.0, "frame": 0, "frames": 1, "estop": 0}

    def read_state() -> SimpleNamespace:
        sim["frame"] += sim["frames"]  # 0: the HAL's cached frame, re-read
        return SimpleNamespace(name=base, position=[0.0, 0.0, sim["yaw"]], stamp_ns=sim["frame"])

    def safety(where: str) -> None:
        if sim["estop"]:
            raise ROSEStopRequested(f"safety stop latched while {where}")

    def now() -> SimpleNamespace:
        sim["t"] += 0.05  # the graph clock advances per read
        sim["yaw"] += sim["rate"] * 0.05
        return SimpleNamespace(nanoseconds=int(sim["t"] * 1e9))

    logs: list[str] = []
    log = SimpleNamespace(info=logs.append, warning=logs.append, debug=logs.append)
    params = {
        "base_settle_timeout_s": 2.0,
        "base_settle_window_s": 0.5,
        "base_settle_tolerance_m": 0.002,
        "base_settle_tolerance_rad": 0.002,
    }
    node = SimpleNamespace(
        _description=SimpleNamespace(base_joints=base),
        _hal=SimpleNamespace(read_state=read_state),
        _raise_if_safety_aborted=safety,
        _cancel_requested=False,
        get_clock=lambda: SimpleNamespace(now=now),
        get_logger=lambda: log,
        get_parameter=lambda name: SimpleNamespace(value=params[name]),
    )
    cls: Any = next(
        v for v in vars(runner).values() if isinstance(v, type) and hasattr(v, "_wait_base_settled")
    )
    wait = MethodType(cls._wait_base_settled, node)

    wait("restock")  # still: returns
    assert any("rskill_runner.base_settled" in line for line in logs)
    sim["rate"] = 0.02  # 0.02 rad/s creep: 0.01 rad over the window, five times the tolerance
    with pytest.raises(ROSRuntimeError, match="did not hold still"):
        wait("restock")
    assert any("rskill_runner.base_not_settled" in line for line in logs)
    # Re-reading the HAL's cached frame is one observation, not a still window.
    sim.update(rate=0.0, frames=0)
    with pytest.raises(ROSRuntimeError, match="did not hold still"):
        wait("restock")
    # A safety stop ends the wait as the stop, not as a settle timeout.
    sim.update(frames=1, estop=1)
    with pytest.raises(ROSEStopRequested):
        wait("restock")


_TOTE = "Tote"


@pytest.fixture
def state_validity() -> Iterator[tuple[Any, Any, Any]]:
    """A ``/check_state_validity`` fake on a live rclpy graph, the runner's client on it,
    and the OpenAMR v2 with a Tote on its lift carriage (the restock station's scene).

    Yields ``(fake, client, description)``; the fake answers the hand inside the Tote.
    """
    if importlib.util.find_spec("moveit_msgs") is None:
        pytest.skip("moveit_msgs not on PYTHONPATH; install ros-jazzy-moveit-msgs")

    import rclpy
    from moveit_msgs.srv import GetStateValidity
    from openral_core import sim_scene_description
    from openral_core.moveit_config import moveit_hand_contact_pairs
    from openral_core.schemas import RobotDescription
    from rclpy.executors import MultiThreadedExecutor

    from tests.unit.fakes.fake_state_validity_service import FakeStateValidityService

    tote = {
        "prim": _TOTE,
        "link": "lift_carriage_link",
        "collision": [
            {
                "shape": {"shape": "box", "half_extents_m": [0.015] * 3},
                "origin_xyz_rpy": [0.3, 0.2, 0.1, 0.0, 0.0, 0.0],
            }
        ],
    }
    desc = sim_scene_description(
        RobotDescription.from_yaml(str(_REPO / "robots/openamrobot_v2/robot.yaml")),
        {"link_attachments": [tote]},
    )
    context = rclpy.Context()
    # A domain of this run's own: another test's move_group must not answer.
    rclpy.init(context=context, domain_id=isolated_domain_id())
    executor = MultiThreadedExecutor(context=context)
    nodes = [rclpy.create_node(n, context=context) for n in ("fake_move_group", "runner")]
    try:
        fake = FakeStateValidityService(nodes[0])
        fake.answer(valid=False, contacts=moveit_hand_contact_pairs(desc)[:2])
        client = nodes[1].create_client(GetStateValidity, "/check_state_validity")
        for node in nodes:
            executor.add_node(node)
        spin = threading.Thread(target=executor.spin, daemon=True)
        spin.start()
        yield fake, client, desc
    finally:
        executor.shutdown()
        for node in nodes:
            node.destroy_node()
        context.try_shutdown()


def test_the_move_home_is_planned_by_moveit_in_the_home_group_and_never_falls_back(
    state_validity: tuple[Any, Any, Any],
) -> None:
    """The move home builds the MoveIt rSkill with the ``home`` named pose (planned in the
    ``openral_home`` group, grippers excluded), replays it, and turns any planning failure
    (no move_group, a colliding start) into ``ROSPlanningError``; a safety stop passes through
    unchanged and a cancel is reported, never a fallback ramp (aisle h10). A refused plan is
    retried once with the fingers allowed to touch the robot's carrier (a skill stopped
    mid-pick, v13B); a plan that ran and stalled is not."""
    import json as _json
    from types import SimpleNamespace

    from openral_core.exceptions import (
        ROSCollisionImminent,
        ROSDeadlineMissed,
        ROSEStopRequested,
        ROSPlanningError,
        ROSRuntimeError,
    )

    runner = _load_runner()
    cls: Any = next(
        v for v in vars(runner).values() if isinstance(v, type) and hasattr(v, "_plan_arms_home")
    )
    built: list[str] = []
    shut: list[bool] = []
    outcome: dict[str, Any] = {"run": True}

    def build(**kw: Any) -> Any:
        built.append(kw["goal_params_json"])
        return SimpleNamespace(shutdown=lambda: shut.append(True))

    def run(_skill: Any, _gh: Any, *, cancellable: bool) -> bool:
        if isinstance(outcome["run"], Exception):
            raise outcome["run"]
        return bool(outcome["run"])

    fake, client, desc = state_validity
    hand_in_tote = [(_TOTE, "openarm_left_ee_link1"), (_TOTE, "openarm_left_ee_link2")]

    node = SimpleNamespace(
        _moveit_arrival=lambda: {"arrival_tolerance_rad": 0.1},
        _description=desc,
        _skill_resolver=lambda **_kw: None,  # an opaque resolver: built, then checked
        get_parameter=lambda _n: SimpleNamespace(value="OpenRAL/rskill-moveit-multi-motion"),
        _build_and_check=build,
        _run_approach_skill=run,
        _approach_actions_sent=0,
        # move_group (the fake) calls the start in collision by the hand in the Tote,
        # whatever MoveIt's failure.
        _state_validity_client=client,
        _safety_abort_reason=lambda: latch["reason"],
        get_logger=lambda: SimpleNamespace(
            info=infos.append, warning=warnings.append, error=warnings.append
        ),
    )
    infos: list[str] = []
    latch: dict[str, str | None] = {"reason": None}
    warnings: list[str] = []
    node._raise_if_safety_aborted = MethodType(cls._raise_if_safety_aborted, node)
    node._plan_arms_home_once = MethodType(cls._plan_arms_home_once, node)
    node._station_call = MethodType(cls._station_call, node)
    node._hand_in_carrier_clearance = MethodType(cls._hand_in_carrier_clearance, node)
    plan = MethodType(cls._plan_arms_home, node)
    goal = SimpleNamespace(is_cancel_requested=False)

    assert plan(goal, cancellable=False) is None
    # The unified MoveIt rSkill lowers this per robot (openral_rskill.moveit_goal).
    # The runner's own arrival allowance rides along (a sagging Isaac twin's shoulder).
    assert _json.loads(built[-1]) == {
        "target": "named_pose",
        "named_pose": "home",
        "arrival_tolerance_rad": 0.1,
    }
    assert shut  # the planning skill is shut down after the move
    outcome["run"] = False
    assert plan(goal, cancellable=True)[1] == "cancelled"
    outcome["run"] = ROSRuntimeError("MoveGroup action server /move_action not available")
    built.clear()
    with pytest.raises(ROSPlanningError, match="move home with MoveIt"):
        plan(goal, cancellable=False)
    # Review of #792: no server, a timeout, an unconfirmed cancel or a goal in collision is
    # not a start in collision; the hand's clearance is not waived for it, even with the hand
    # in the tote, and move_group is not asked.
    assert [_json.loads(b).get("allow_hand_contacts") for b in built] == [None]
    outcome["run"] = ROSRuntimeError(
        "ROSActionRskill: wrapped goal not confirmed terminated after cancel; may still be running"
    )
    built.clear()
    with pytest.raises(ROSPlanningError):
        plan(goal, cancellable=False)
    assert [_json.loads(b).get("allow_hand_contacts") for b in built] == [None]
    # Nor a goal the server rejected, a result that never came, a goal in collision
    # (GOAL_IN_COLLISION, -12) or a lost link (COMMUNICATION_FAILURE, -25), whatever
    # move_group says of the start.
    for refused in (
        ROSRuntimeError("ROSActionRskill('moveit'): wrapped server rejected the goal."),
        ROSDeadlineMissed("ROSActionRskill('moveit'): no result within 30 s"),
        ROSRuntimeError("wrapped server returned status=STATUS_ABORTED result{error_code=-12}"),
        ROSRuntimeError("wrapped trajectory is empty (error_code=-25, ...)"),
    ):
        outcome["run"] = refused
        built.clear()
        with pytest.raises(ROSPlanningError):
            plan(goal, cancellable=False)
        assert [_json.loads(b).get("allow_hand_contacts") for b in built] == [None], refused
    assert not fake.requests
    outcome["run"] = ROSRuntimeError("status=STATUS_ABORTED result{error_code.val=-10}")
    built.clear()
    with pytest.raises(ROSPlanningError, match="move home with MoveIt"):
        plan(goal, cancellable=False)
    assert [_json.loads(b).get("allow_hand_contacts") for b in built] == [None, True]
    assert any("allow_hand_contacts=true" in w for w in warnings)
    # MoveIt 2.12 reports a start in collision on a plan-only goal as FAILURE (99999), the
    # message Spark's aisle t1 logged: the retry follows move_group's own validity check,
    # and only when that names the hand against a carrier and nothing else.
    # The line is ROSActionRskill's own summary of the real MoveGroup result, so a change
    # to that format cannot leave the runner's match behind.
    from moveit_msgs.action import MoveGroup
    from openral_rskill.ros_action_rskill import _summarize_wrapped_outcome

    aborted = MoveGroup.Result()
    aborted.error_code.val = 99999
    jazzy = "wrapped server returned " + _summarize_wrapped_outcome("STATUS_ABORTED", aborted, {})
    assert runner._PLAN_FAILURE.search(jazzy), jazzy
    outcome["run"] = ROSRuntimeError(jazzy)
    # Not waived: a valid start, a contact beyond the hand (the forearm in the Tote), or
    # one that is not with a carrier (the two hands), whatever move_group answers.
    for valid, contacts in (
        (True, []),
        (False, [*hand_in_tote, (_TOTE, "openarm_left_link7")]),
        (False, [("openarm_left_ee_link1", "openarm_right_ee_link1")]),
    ):
        fake.answer(valid=valid, contacts=contacts)
        built.clear()
        with pytest.raises(ROSPlanningError):
            plan(goal, cancellable=False)
        assert [_json.loads(b).get("allow_hand_contacts") for b in built] == [None], contacts
    asked = len(fake.requests)
    assert asked == 3
    assert "valid=True contacts=[]" in infos[-3]
    fake.answer(valid=False, contacts=hand_in_tote)
    built.clear()
    with pytest.raises(ROSPlanningError):
        plan(goal, cancellable=False)
    assert [_json.loads(b).get("allow_hand_contacts") for b in built] == [None, True]
    assert len(fake.requests) == asked + 1
    # The runner asks for the monitored state (an empty diff) in the home group.
    assert fake.requests[-1].robot_state.is_diff is True
    assert fake.requests[-1].group_name == "openral_home"
    # An e-stop during the state check is the goal's failure, not the refused plan: no
    # retry, though move_group still answers the hand in the Tote.
    latch["reason"] = "estop"
    built.clear()
    with pytest.raises(ROSEStopRequested, match="start state"):
        plan(goal, cancellable=False)
    assert [_json.loads(b).get("allow_hand_contacts") for b in built] == [None]
    # A stop latched over a plan refused for another reason is not blamed on a state check
    # that never ran: the planning failure stands.
    outcome["run"] = ROSRuntimeError("MoveGroup action server /move_action not available")
    with pytest.raises(ROSPlanningError, match="not available"):
        plan(goal, cancellable=False)
    latch["reason"] = None
    fake.answer(valid=True)
    # The retry plans out of the carrier: the move home succeeds.
    calls = iter([ROSRuntimeError("wrapped trajectory is empty (error_code=-10, ...)"), True])

    def refused_then_runs(_skill: Any, _gh: Any, *, cancellable: bool) -> bool:
        step = next(calls)
        if isinstance(step, Exception):
            raise step
        return bool(step)

    node._run_approach_skill = refused_then_runs
    assert plan(goal, cancellable=False) is None
    node._run_approach_skill = run
    # A plan that ran and stalled is not retried with the fingers relaxed.
    outcome["run"] = ROSDeadlineMissed("final waypoint not reached")
    built.clear()
    with pytest.raises(ROSPlanningError):
        plan(goal, cancellable=False)
    assert len(built) == 1
    # Review of #792: a replay that moved, then stopped on a lapsing grasp declaration
    # (a ROSRuntimeError too), is not a refused plan: no second move with contacts relaxed.
    outcome["run"] = ROSRuntimeError("the goal's grasp declaration is about to lapse")
    node._approach_actions_sent = 12
    built.clear()
    with pytest.raises(ROSPlanningError):
        plan(goal, cancellable=False)
    assert len(built) == 1
    node._approach_actions_sent = 0
    outcome["run"] = ROSEStopRequested("safety stop latched")
    with pytest.raises(ROSEStopRequested):
        plan(goal, cancellable=False)
    # Any other safety violation is never a planning failure either: it reaches the supervisor.
    outcome["run"] = ROSCollisionImminent("arm link within the margin of a voxel")
    with pytest.raises(ROSCollisionImminent):
        plan(goal, cancellable=False)


def test_a_safety_stop_in_the_goal_end_move_home_aborts_the_goal_with_its_cause() -> None:
    """The goal-end move home runs before the goal's terminal transition: a safety stop in it
    becomes the goal's result (safety_estop, abort), not an exception after a success."""
    from types import SimpleNamespace

    from openral_core.exceptions import ROSCollisionImminent, ROSEStopRequested

    runner = _load_runner()
    cls: Any = next(
        v for v in vars(runner).values() if isinstance(v, type) and hasattr(v, "_finalize_goal")
    )
    calls: list[str] = []
    errors: list[str] = []

    def stopped() -> None:
        calls.append("home")
        raise ROSEStopRequested("safety stop latched while moving the arms home")

    node = SimpleNamespace(
        _home_at_goal_end=stopped,
        _held_object_ids=[],
        _home_after_goal=None,
        get_logger=lambda: SimpleNamespace(error=errors.append, warning=errors.append),
    )
    node._home_before_final = MethodType(cls._home_before_final, node)
    finalize = MethodType(cls._finalize_goal, node)
    goal = SimpleNamespace(
        succeed=lambda: calls.append("succeed"),
        abort=lambda: calls.append("abort"),
        canceled=lambda: calls.append("canceled"),
        is_cancel_requested=False,
    )
    result = SimpleNamespace(success=True, failure_reason="", failure_kind=0)

    finalize(goal, "succeed", result)
    assert calls == ["home", "abort"]  # the move ran first; the goal aborted, never succeeded
    assert result.success is False and result.failure_reason.startswith("safety_estop:")
    assert result.failure_kind != 0

    # Any other safety violation propagates to the safety supervisor, before any transition.
    def collides() -> None:
        calls.append("home")
        raise ROSCollisionImminent("arm link within the margin of a voxel")

    node._home_at_goal_end = collides
    calls.clear()
    with pytest.raises(ROSCollisionImminent):
        finalize(goal, "succeed", SimpleNamespace(success=True, failure_reason="", failure_kind=0))
    assert calls == ["home"]

    # A cancel the server accepted while the goal-end home ran is answered as cancelled.
    node._home_at_goal_end = lambda: calls.append("home")
    goal.is_cancel_requested = True
    calls.clear()
    result = SimpleNamespace(success=True, failure_reason="", failure_kind=0)
    finalize(goal, "succeed", result)
    assert calls == ["home", "canceled"]
    assert result.success is False and result.failure_reason == "cancelled"

    # A goal that failed with something still in a hand leaves the arms where they are and
    # says so: the reasoner decides (retry, or release). A goal that succeeded holding (a
    # pick) still moves home with it.
    goal.is_cancel_requested = False
    node._held_object_ids = ["carton_3"]
    node._home_after_goal = goal
    calls.clear()
    result = SimpleNamespace(success=False, failure_reason="deadline_exceeded", failure_kind=7)
    finalize(goal, "abort", result)
    assert calls == ["abort"] and node._home_after_goal is None
    assert result.failure_reason == (
        "deadline_exceeded; holding carton_3: the arms were not moved home"
    )
    node._home_after_goal = goal
    calls.clear()
    finalize(goal, "succeed", SimpleNamespace(success=True, failure_reason="", failure_kind=0))
    assert calls == ["home", "succeed"]


def test_the_moveit_approach_sets_the_grippers_through_the_checked_ramp() -> None:
    """MoveIt plans the starting pose's arm joints (the unified joints goal, no base, no
    gripper); the gripper targets then go through the kernel-checked ramp with every other
    joint held, so verification finds the whole pose established."""
    import json as _json
    from types import SimpleNamespace

    runner = _load_runner()
    cls: Any = next(
        v
        for v in vars(runner).values()
        if isinstance(v, type) and hasattr(v, "_dispatch_moveit_approach")
    )
    built: list[str] = []
    ramps: list[tuple[list[float], frozenset[str]]] = []
    joints = [
        SimpleNamespace(name="base_x", role="base"),
        SimpleNamespace(name="j1", role="arm"),
        SimpleNamespace(name="jaw", role="gripper"),
    ]

    def resolve(**kw: Any) -> Any:
        built.append(kw["goal_params_json"])
        return SimpleNamespace(shutdown=lambda: None)

    def ramp(pose: list[float], _gh: Any, *, held_joints: frozenset[str]) -> None:
        ramps.append((pose, held_joints))

    param = SimpleNamespace(
        get_parameter_value=lambda: SimpleNamespace(
            string_value="OpenRAL/rskill-moveit-multi-motion"
        )
    )
    node = SimpleNamespace(
        _moveit_arrival=lambda: {},
        _description=SimpleNamespace(joints=joints, base_joints=["base_x"]),
        get_parameter=lambda _n: param,
        get_logger=lambda: SimpleNamespace(info=lambda *_a: None),
        _resolve_and_check_skill=resolve,
        _run_approach_skill=lambda _s, _g: True,
        _interpolate_starting_pose=ramp,
    )
    approach = MethodType(cls._dispatch_moveit_approach, node)

    assert approach([0.0, 0.4, 0.8], SimpleNamespace(is_cancel_requested=False)) is None
    assert _json.loads(built[-1]) == {"target": "joints", "joints": {"j1": 0.4}}
    assert ramps == [([0.0, 0.4, 0.8], frozenset({"base_x", "j1"}))]


def test_only_a_plan_only_moveit_wrapper_may_serve_the_move_home() -> None:
    """`home_skill_id` skips the embodiment gate (the model is this robot's own), so it must
    name a MoveGroup wrapper that replays its plan; a learned policy there is refused."""
    from openral_core.exceptions import ROSConfigError
    from openral_rskill.loader import parse_rskill_manifest

    runner = _load_runner()
    moveit = parse_rskill_manifest(Path("rskills/rskill-moveit/rskill.yaml"))
    runner._check_home_skill(moveit, False)  # the shipped home skill passes
    policy = parse_rskill_manifest(Path("rskills/pi05-metal-pick-place/rskill.yaml"))
    with pytest.raises(ROSConfigError, match="not a plan-only MoveIt"):
        runner._check_home_skill(policy, False)


def test_move_group_comes_up_for_every_robot_rskill_moveit_runs_on(launch_module: Any) -> None:
    """Provisioned by the dispatch tree and the dispatch's own embodiment rule, and the
    reasoner's palette is re-seeded once /move_action is advertised."""
    from openral_core.schemas import RobotDescription

    amr = RobotDescription.from_yaml("robots/openamrobot_v2/robot.yaml")
    assert launch_module._moveit_skill_runs_on(amr)
    pusht = RobotDescription.from_yaml("robots/pusht_2d/robot.yaml")
    assert not launch_module._moveit_skill_runs_on(pusht)
    cmd = launch_module._palette_reseed_cmd(lifecycle_node="", action="/move_action")
    assert cmd[cmd.index("--action") + 1] == "/move_action"


def test_the_release_wait_ends_the_goal_without_claiming_a_scene_completion() -> None:
    """No release was seen: the held-partial guard (``_stamp_task_outcome``) must still run,
    and it skips goals completed by the scene."""
    from types import SimpleNamespace

    runner = _load_runner()
    cls: Any = next(
        v for v in vars(runner).values() if isinstance(v, type) and hasattr(v, "_release_wait_over")
    )
    now = {"ns": 10_000_000_000}
    node: Any = SimpleNamespace(
        _placed_hold={"j": 0.0},
        _release_by_ns=now["ns"] + 1,
        _goal_completed_by="",
        _active_skill_id="restock",
        get_clock=lambda: SimpleNamespace(now=lambda: SimpleNamespace(nanoseconds=now["ns"])),
        get_logger=lambda: SimpleNamespace(info=lambda _m: None, warning=lambda _m: None),
    )
    over = MethodType(cls._release_wait_over, node)
    assert over() is False
    now["ns"] += 2
    assert over() is True
    assert node._goal_completed_by != "scene"


_PROMPT = "restock box x4 into lower slot 6"
_HOME = "go to home position"
_S = 1_000_000_000


class _JointStateHAL:
    """The HAL's joint-state read, the process boundary the runner reads hands through.

    Returns a real ``sensor_msgs/JointState``; ``stale`` makes the read raise as a HAL with
    an aged joint state does.
    """

    def __init__(self, q: dict[str, float]) -> None:
        self.q = q
        self.stale = False

    def read_state(self) -> Any:
        from openral_core.exceptions import ROSPerceptionStale
        from sensor_msgs.msg import JointState

        if self.stale:
            raise ROSPerceptionStale("joint state 0.4 s old")
        return JointState(name=list(self.q), position=[float(v) for v in self.q.values()])


class _PromptRecorder:
    """The policy's prompt input: the one call the retreat makes on the resident rSkill."""

    def __init__(self) -> None:
        self.prompts: list[str] = []

    def set_goal_prompt(self, prompt: str) -> None:
        self.prompts.append(prompt)


class _Retreat:
    """A real ``RskillRunnerNode`` whose goal's placement was just graded, hand in the box."""

    def __init__(self, node: Any, hal: _JointStateHAL) -> None:
        self.node, self.hal, self.skill = node, hal, _PromptRecorder()

    def at(self, ns: int) -> None:
        """Set the node's ROS clock (as ``/clock`` does under ``use_sim_time``)."""
        from rclpy.time import Time

        self.node.get_clock().set_ros_time_override(Time(nanoseconds=ns))

    @property
    def now_ns(self) -> int:
        return int(self.node.get_clock().now().nanoseconds)

    def grade(self, grade: str, score: float) -> None:
        """The HAL's ``/openral/sim/placement_grade`` for the goal's prompt."""
        import json

        from std_msgs.msg import String

        body = {"prompt": _PROMPT, "grade": grade, "score": score, "require_released": True}
        self.node._on_scene_grade(String(data=json.dumps(body)))

    def declare(self, *, armed_s_ago: float, timeout_s: float) -> None:
        """Arm the goal's grasp declaration, published on the real topic."""
        from openral_core import GraspDeclaration

        decl = GraspDeclaration(
            target_id="obj:box",
            contact_links=list(self.node._description.hand_links()),
            rskill_id="OpenRAL/rskill-pi05-openarm-restock_subtasks-bf16",
            trace_id="4bf92f3577b34da6a3ce929d0e0e4736",
            timeout_s=timeout_s,
            stamp_ns=self.now_ns - int(armed_s_ago * _S),
        )
        assert self.node._publish_grasp_declaration(decl)

    def done(self) -> bool:
        return bool(self.node._goal_done(None, self.skill))


@pytest.fixture
def retreat() -> Iterator[Any]:
    """A real runner node for the openamrobot_v2, mid-goal: placement graded complete and let
    go, the right hand at the centre of a 10 cm placement box, the scene's home prompt known.
    Its ROS clock is driven by hand, as ``/clock`` drives it in sim.

    The rest is real: node, parameters, the declaration publisher and model, the scene-grade
    callback, the joint-state message. Only the HAL read and the policy's prompt input are
    stood in for (``_JointStateHAL``, ``_PromptRecorder``): both are process boundaries.
    """
    import rclpy
    from openral_core import RobotDescription
    from openral_core.kinematics import hand_positions
    from rclpy.parameter import Parameter
    from rclpy.qos import QoSDurabilityPolicy, QoSProfile, QoSReliabilityPolicy

    mod = _load_runner()
    # The runner builds its node on the default context (it takes no `context`): owned here
    # only when no other test holds it.
    owned = not rclpy.ok()
    if owned:
        rclpy.init()
    desc = RobotDescription.from_yaml(str(_REPO / "robots/openamrobot_v2/robot.yaml"))
    node = mod.RskillRunnerNode(node_name="retreat_runner", robot_description=desc)
    try:
        node.set_parameters(
            [Parameter("success_conditions_json", value=f'{{"{_HOME}": {{"arms_at_home": true}}}}')]
        )
        from openral_msgs.msg import GraspDeclaration as GraspDeclarationMsg
        from openral_msgs.msg import ObjectQuery

        node._grasp_declaration_msg_cls, node._object_query_msg_cls = (
            GraspDeclarationMsg,
            ObjectQuery,
        )
        node._grasp_declaration_pub = node.create_publisher(
            GraspDeclarationMsg,
            "/openral/grasp_declaration",
            QoSProfile(
                reliability=QoSReliabilityPolicy.RELIABLE,
                durability=QoSDurabilityPolicy.TRANSIENT_LOCAL,
                depth=1,
            ),
        )
        node.get_clock()._set_ros_time_is_active(True)
        hal = _JointStateHAL({j.name: 0.0 for j in desc.joints})
        node._hal = hal
        hand = next(iter(hand_positions(desc, hal.q).values()))
        node._place_box = (tuple(float(v) for v in hand), (0.0, 0.0, 0.0, 1.0), (0.05, 0.05, 0.05))
        node._active_goal = object()  # only ever compared with None by the code under test
        node._goal_prompt = _PROMPT
        node._held_object_ids = []
        node._placed_hold = dict.fromkeys(hal.q, 0.0)  # frozen at the placement
        r = _Retreat(node, hal)
        r.at(1000 * _S)  # past every `armed_s_ago` below
        r.declare(armed_s_ago=10.0, timeout_s=70.0)
        r.grade("complete", 1.0)
        yield r
    finally:
        node.destroy_node()
        if owned:
            rclpy.shutdown()


def test_a_released_placement_ends_once_the_policy_has_backed_out_of_the_slot(
    retreat: Any,
) -> None:
    """Issue #866: graded and let go with a hand in the placement box, the goal keeps running
    on the scene's home prompt, arms free, until no hand volume overlaps the box."""
    assert retreat.done() is False  # the retreat starts, the goal goes on
    assert retreat.skill.prompts == [_HOME] and retreat.node._placed_hold is None
    assert retreat.done() is False  # still inside
    retreat.hal.q["lift_joint"] = 0.3  # the hands rise 30 cm, out of the 10 cm box
    assert retreat.node._hands_in_place_box() == []
    assert retreat.done() is True
    assert retreat.node._goal_outcome_summary.startswith("retreat: hands out")


def test_a_retreat_that_never_leaves_the_slot_ends_the_goal_and_says_so(retreat: Any) -> None:
    assert retreat.done() is False
    retreat.at(retreat.now_ns + 15 * _S + 1)
    assert retreat.done() is True
    assert retreat.node._goal_outcome_summary.startswith("retreat_timeout")


def test_no_retreat_with_something_held(retreat: Any) -> None:
    """A goal that ends still holding (the reasoner decides) ends at once, as before."""
    retreat.node._held_object_ids = ["trk:1"]
    assert retreat.done() is True and retreat.node._retreat_by_ns is None


def test_no_retreat_with_no_hand_in_the_box(retreat: Any) -> None:
    retreat.node._place_box = ((9.0, 9.0, 9.0), (0.0, 0.0, 0.0, 1.0), (0.05, 0.05, 0.05))
    assert retreat.done() is True and retreat.node._retreat_by_ns is None


def test_a_policy_that_cannot_be_reset_ends_the_retreat_but_a_safety_stop_goes_through(
    retreat: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The graded goal ends without a retreat; a safety violation is never such a note (§1)."""
    from openral_core.exceptions import ROSEStopRequested, ROSRuntimeError

    failure: list[Exception] = [ROSEStopRequested("e-stop while the policy was reset")]

    def _raise(_prompt: str) -> None:
        raise failure[0]

    monkeypatch.setattr(retreat.skill, "set_goal_prompt", _raise)
    with pytest.raises(ROSEStopRequested, match="while the policy was reset"):
        retreat.done()
    assert not retreat.node._goal_outcome_summary and retreat.node._retreat_by_ns is None

    failure[0] = ROSRuntimeError("sidecar did not answer 'reset'")
    assert retreat.done() is True and retreat.node._retreat_by_ns is None
    assert retreat.node._goal_outcome_summary.startswith("retreat_not_started: ROSRuntimeError")


def test_a_hand_volume_offset_from_its_origin_keeps_the_retreat_going(retreat: Any) -> None:
    """CodeRabbit on #875: a hand's origin can leave the box while its collision volume, posed
    off that origin, is still inside. A box clear of every hand origin but around the right
    hand's fingertip volumes still counts the hand in."""
    from openral_core.kinematics import hand_link_boxes, hand_positions

    desc = retreat.node._description
    origins = list(hand_positions(desc, retreat.hal.q).values())
    far = max(
        (box for _, box in hand_link_boxes(desc, retreat.hal.q)),
        key=lambda b: min(float(((b[0] - o) ** 2).sum()) for o in origins),
    )
    gap = min(float(((far[0] - o) ** 2).sum()) ** 0.5 for o in origins)
    assert gap > 0.02, "the fixture needs a hand volume posed away from every hand origin"
    retreat.node._place_box = (tuple(float(v) for v in far[0]), (0.0, 0.0, 0.0, 1.0), (0.01,) * 3)
    assert retreat.node._hands_in_place_box()  # the origins are all outside it
    assert retreat.done() is False and retreat.node._retreat_by_ns is not None


def test_the_retreat_ends_before_the_grasp_declaration_lapses(retreat: Any) -> None:
    """Review of #875: the goal's deadline is off during a retreat, so the retreat ends
    ``DECLARATION_EXPIRY_MARGIN_S`` before the declaration would lapse. Starting it extends
    the declaration to ``GraspDeclaration.MAX_TIMEOUT_S`` (the real republish), so a goal
    armed 110 s ago gets 120 - 2 - 110 = 8 s of retreat, not the 15 s wait."""
    from openral_core import GraspDeclaration
    from openral_rskill.execution_budget import DECLARATION_EXPIRY_MARGIN_S

    retreat.declare(armed_s_ago=110.0, timeout_s=115.0)
    armed = retreat.now_ns - 110 * _S
    assert retreat.done() is False
    assert retreat.node._active_grasp_declaration.timeout_s == GraspDeclaration.MAX_TIMEOUT_S
    lapse = armed + int((GraspDeclaration.MAX_TIMEOUT_S - DECLARATION_EXPIRY_MARGIN_S) * _S)
    assert retreat.node._retreat_by_ns == lapse
    retreat.at(lapse)
    assert retreat.done() is True
    assert retreat.node._goal_outcome_summary.startswith("retreat_timeout")


def test_no_retreat_once_the_declaration_is_lapsing_even_at_its_cap(retreat: Any) -> None:
    """At the cap the republish cannot buy time: a declaration already inside its margin
    starts no retreat, and the goal ends exactly as before."""
    from openral_core import GraspDeclaration
    from openral_rskill.execution_budget import DECLARATION_EXPIRY_MARGIN_S

    cap = GraspDeclaration.MAX_TIMEOUT_S
    retreat.declare(armed_s_ago=cap - DECLARATION_EXPIRY_MARGIN_S, timeout_s=cap)
    assert retreat.done() is True and retreat.node._retreat_by_ns is None
    assert retreat.node._placed_hold is not None  # nothing changed


def test_the_retreat_ends_before_the_place_declaration_lapses(retreat: Any) -> None:
    """CodeRabbit on #875: the tracker grows the workspace over the slot only while the place
    declaration is live, so the retreat ends before that one lapses too."""
    from openral_core import PlaceDeclaration
    from openral_rskill.execution_budget import DECLARATION_EXPIRY_MARGIN_S

    armed = retreat.now_ns - 50 * _S
    retreat.node._active_place_declaration = PlaceDeclaration(
        target_id="zone:lower_slot_6", timeout_s=60.0, stamp_ns=armed
    )
    assert retreat.done() is False
    lapse = armed + int((60.0 - DECLARATION_EXPIRY_MARGIN_S) * _S)
    assert retreat.node._retreat_by_ns == lapse  # 8 s, not the 15 s wait
    retreat.node._active_place_declaration = PlaceDeclaration(
        target_id="zone:lower_slot_6", timeout_s=60.0, stamp_ns=retreat.now_ns - 59 * _S
    )
    retreat.node._retreat_by_ns = None
    retreat.node._placed_hold = {}
    assert retreat.done() is True and retreat.node._retreat_by_ns is None


def test_a_stale_joint_state_never_ends_the_retreat_early(retreat: Any) -> None:
    """Review of #875: a stale read says nothing about where the hands are. It neither ends a
    retreat nor starts one; a retreat that only ever reads stale times out and says so."""
    assert retreat.done() is False  # started on a good read
    retreat.hal.stale = True
    assert retreat.node._hands_in_place_box() is None
    assert retreat.done() is False  # unknown: keep waiting
    retreat.at(retreat.now_ns + 15 * _S + 1)
    assert retreat.done() is True
    assert "no joint state" in retreat.node._goal_outcome_summary


def test_a_stale_joint_state_starts_no_retreat(retreat: Any) -> None:
    retreat.hal.stale = True
    assert retreat.done() is True and retreat.node._retreat_by_ns is None


def test_a_regrade_during_the_retreat_does_not_rewrite_the_outcome(retreat: Any) -> None:
    """Review of #875 (aisle r4): graded complete, then regraded fail while the hand backed
    out. The grade the goal ended on is the outcome; the newest grade is still kept."""
    assert retreat.done() is False  # the retreat starts on "complete"
    retreat.grade("fail", 0.0)
    assert retreat.node._goal_scene_grade["grade"] == "complete"
    assert retreat.node._scene_grade["grade"] == "fail"


def test_the_grade_is_frozen_once_the_goal_decides_on_it(retreat: Any) -> None:
    """CodeRabbit on #875: a regrade landing after the grade was judged but before the retreat
    starts must not become the outcome either. Frozen in the same step as the decision, even
    when no retreat follows (no hand in the box)."""
    retreat.node._place_box = ((9.0, 9.0, 9.0), (0.0, 0.0, 0.0, 1.0), (0.05, 0.05, 0.05))
    assert retreat.done() is True and retreat.node._retreat_by_ns is None
    retreat.grade("fail", 0.0)
    assert retreat.node._goal_scene_grade["grade"] == "complete"


# ── Issue #790: the kernel's station exit ends a watched arm goal ──────────────


def _evidence(node: Any) -> Any:
    """The ``ControllerEvidence`` a station exit recorded on ``node``."""
    from openral_core import ControllerEvidence, FailureEvidence
    from pydantic import TypeAdapter

    evidence: Any = TypeAdapter(FailureEvidence).validate_json(node._goal_evidence[1])
    assert isinstance(evidence, ControllerEvidence)
    return evidence


def _status(epoch: int, detail: str = "") -> Any:
    """A real ``SafetyStatus`` as the kernel publishes it after ``leave_station``."""
    msg_mod = pytest.importorskip("openral_msgs.msg")
    msg = msg_mod.SafetyStatus()
    msg.drop_reason = msg_mod.SafetyStatus.DROP_NONE
    msg.station_epoch = epoch
    msg.station_detail = detail
    return msg


def _epoch_node(runner: ModuleType) -> Any:
    """The runner's goal state and the three methods under test, bound to a plain object."""
    from types import SimpleNamespace

    cls: Any = runner.RskillRunnerNode
    logs: list[str] = []
    log = SimpleNamespace(info=logs.append, warning=logs.append, debug=logs.append,
                          error=logs.append)  # fmt: skip
    node: Any = SimpleNamespace(
        _goal_lock=threading.Lock(),
        _station_epoch_seen=None,
        _base_watch_epoch=None,
        _base_moved=None,
        _goal_evidence=None,
        _cancel_requested=False,
        _active_goal=object(),
        _active_skill_id="restock",
        _description=None,
        _object_not_found=None,
        _active_grasp_declaration=None,
        _active_place_declaration=None,
        _home_after_goal=None,
        _placed_hold=None,
        _safety_abort_reason=lambda: None,
        logs=logs,
        get_logger=lambda: log,
    )
    names = (
        "_watch_base_motion",
        "_note_station_epoch",
        "_end_cancelled",
        "_home_at_goal_end",
        "_close_base_watch",
        "_on_world_state_failure",
    )
    for name in names:
        setattr(node, name, MethodType(getattr(cls, name), node))
    return node


def _manifest(skill: str) -> Any:
    from openral_rskill.loader import parse_rskill_manifest

    return parse_rskill_manifest(_REPO / "rskills" / skill / "rskill.yaml")


_EXIT = (
    "reason=base_moving dof=2 delta=0.0206 limit=0.02 grasp=1 place=0 workspace=1 tracked=0 "
    "release=0"
)


def test_a_base_move_that_retires_the_allowances_ends_an_arm_goal_as_a_typed_failure() -> None:
    """t53a / t56a / t62b (openral-pro#109): the base turned 0.02 rad under a restock and the
    kernel retired its allowances; the skill ran on until a finger step latched. Now the
    published exit ends the goal at once, typed, with the kernel's own line as evidence."""
    from types import SimpleNamespace

    from openral_core import ControllerEvidence, FailureEvidence
    from openral_msgs.action import ExecuteRskill
    from pydantic import TypeAdapter

    runner = _load_runner()
    node = _epoch_node(runner)
    node._note_station_epoch(_status(3))  # an exit before this goal (an earlier station)
    node._watch_base_motion("restock", _manifest("pi05-metal-pick-place"))
    assert node._base_watch_epoch == 3
    node._note_station_epoch(_status(3, _EXIT))  # the 1 Hz republish: no change, no event
    assert node._base_moved is None and not node._cancel_requested

    node._note_station_epoch(_status(4, _EXIT))
    assert node._cancel_requested, "the goal ends along the cancel path"
    kind, payload = node._goal_evidence
    assert kind == int(ExecuteRskill.Result.FAILURE_RUNTIME_ERROR)
    evidence: Any = TypeAdapter(FailureEvidence).validate_json(payload)
    assert isinstance(evidence, ControllerEvidence)
    assert evidence.state == "base_moved"
    assert evidence.detail == _EXIT
    assert any("rskill_runner.base_moved" in line for line in node.logs)

    finalized: list[tuple[str, Any]] = []
    node._finalize_goal = lambda _gh, how, res: finalized.append((how, res))
    node._reset_active_goal = lambda: None
    spans: list[BaseException] = []
    result = ExecuteRskill.Result()
    node._end_cancelled(object(), result, SimpleNamespace(record_exception=spans.append))
    assert finalized == [("abort", result)], "aborted, not cancelled: the reasoner replans"
    assert result.failure_kind == ExecuteRskill.Result.FAILURE_RUNTIME_ERROR
    assert "mobile base moved during restock" in result.failure_reason
    assert "grasp=1" in result.failure_reason
    assert len(spans) == 1

    node._note_station_epoch(_status(5, _EXIT))  # once per goal
    assert sum("rskill_runner.base_moved" in line for line in node.logs) == 1


@pytest.mark.parametrize(
    "skill",
    [
        "rskill-nav2-navigate-to-pose",  # base only: declares nothing to retire
        "gr00t-n17-b1k-turning-on-radio",  # whole-body: drives its base on purpose
    ],
)
def test_a_skill_that_drives_the_base_is_never_ended_by_a_station_exit(skill: str) -> None:
    runner = _load_runner()
    node = _epoch_node(runner)
    node._watch_base_motion(skill, _manifest(skill))
    assert node._base_watch_epoch is None
    node._note_station_epoch(_status(1, _EXIT))
    assert node._base_moved is None and not node._cancel_requested


def test_a_policy_driving_the_base_joints_through_a_joint_slot_is_not_watched() -> None:
    """Issue #790 review: RLDX RoboCasa declares only arm and gripper actuators but drives
    ``base_x``/``base_y``/``base_yaw`` through a ``joint_velocity`` slot: on a robot whose
    ``base_joints`` those are it moves its base on purpose. An arm-only skill stays watched."""
    from openral_core import RobotDescription

    runner = _load_runner()
    node = _epoch_node(runner)
    node._description = RobotDescription.from_yaml(str(_REPO / "robots/panda_mobile/robot.yaml"))
    node._watch_base_motion("rldx", _manifest("rldx1-ft-rc365-nf4"))
    assert node._base_watch_epoch is None
    node._watch_base_motion("restock", _manifest("pi05-metal-pick-place"))
    assert node._base_watch_epoch is not None


def test_a_goal_whose_manifest_was_not_read_keeps_the_old_behaviour() -> None:
    runner = _load_runner()
    node = _epoch_node(runner)
    node._watch_base_motion("opaque", None)
    node._note_station_epoch(_status(1, _EXIT))
    assert node._base_moved is None and not node._cancel_requested


def test_a_station_exit_after_the_goal_ended_ends_nothing() -> None:
    """The goal-end home move can twist the base too; the next goal starts clean."""
    runner = _load_runner()
    node = _epoch_node(runner)
    node._watch_base_motion("restock", _manifest("pi05-metal-pick-place"))
    node._active_goal = None  # the result is decided
    node._note_station_epoch(_status(1, _EXIT))
    assert node._base_moved is None and not node._cancel_requested


def test_the_goal_end_home_move_ends_the_watch() -> None:
    """The goal-end move home runs in ``_finalize_goal`` while the goal is still active: an
    exit then must not relabel a result already made (``_goal_evidence``)."""
    runner = _load_runner()
    node = _epoch_node(runner)
    node._watch_base_motion("restock", _manifest("pi05-metal-pick-place"))
    node._home_at_goal_end()
    node._note_station_epoch(_status(1, _EXIT))
    assert node._base_moved is None and node._goal_evidence is None


def test_a_goal_watched_before_any_status_takes_the_first_one_as_its_baseline() -> None:
    """A runner that has seen no status yet: the kernel's running count is not an exit."""
    runner = _load_runner()
    node = _epoch_node(runner)
    node._watch_base_motion("restock", _manifest("pi05-metal-pick-place"))
    node._note_station_epoch(_status(5, _EXIT))  # earlier stations' exits
    assert node._base_moved is None and not node._cancel_requested
    node._note_station_epoch(_status(6, _EXIT))
    assert node._cancel_requested


def test_a_kernel_reset_is_not_reported_as_a_base_move() -> None:
    runner = _load_runner()
    node = _epoch_node(runner)
    node._note_station_epoch(_status(3))
    node._watch_base_motion("restock", _manifest("pi05-metal-pick-place"))
    node._note_station_epoch(_status(0))  # on_cleanup resets the status
    assert node._cancel_requested
    assert "station state was reset" in str(node._base_moved)
    assert "base moved" not in str(node._base_moved)
    assert _evidence(node).state == "station_reset"


def test_a_clock_reset_is_not_reported_as_a_base_move() -> None:
    """A sim reset (the clock ran backwards) retires the allowances too; the reasoner is told
    it was a reset, not that the base cannot hold still."""
    runner = _load_runner()
    node = _epoch_node(runner)
    node._note_station_epoch(_status(0))
    node._watch_base_motion("restock", _manifest("pi05-metal-pick-place"))
    node._note_station_epoch(_status(1, _EXIT.replace("reason=base_moving", "reason=clock_reset")))
    assert node._cancel_requested
    assert "clock ran backwards" in str(node._base_moved)
    assert _evidence(node).state == "station_reset"


def test_an_exit_recorded_before_the_result_is_decided_stands() -> None:
    """The result is decided with the watch closed: an exit already recorded keeps its cancel
    (no success over it); one after the close ends nothing."""
    runner = _load_runner()
    node = _epoch_node(runner)
    node._note_station_epoch(_status(0))
    node._watch_base_motion("restock", _manifest("pi05-metal-pick-place"))
    node._note_station_epoch(_status(1, _EXIT))
    node._close_base_watch()
    assert node._cancel_requested and node._base_moved is not None
    late = _epoch_node(runner)
    late._note_station_epoch(_status(0))
    late._watch_base_motion("restock", _manifest("pi05-metal-pick-place"))
    late._close_base_watch()
    late._note_station_epoch(_status(1, _EXIT))
    assert not late._cancel_requested and late._base_moved is None


def test_an_exhausted_query_after_the_exit_keeps_the_station_evidence() -> None:
    """The station exit wins in ``_end_cancelled``, so its evidence must survive a later
    exhausted object query of the same goal (the reasoner's recovery hint reads it)."""
    from types import SimpleNamespace

    from openral_core import ObjectQueryEvidence, ObjectRole
    from openral_msgs.msg import FailureTrigger
    from openral_observability.failure_bus import KIND_OBJECT_QUERY

    runner = _load_runner()
    node = _epoch_node(runner)
    node._active_grasp_declaration = SimpleNamespace(target_id="obj:box", stamp_ns=7)
    node._note_station_epoch(_status(0))
    node._watch_base_motion("restock", _manifest("pi05-metal-pick-place"))
    node._note_station_epoch(_status(1, _EXIT))
    trigger = FailureTrigger()
    trigger.kind = KIND_OBJECT_QUERY
    trigger.evidence_json = ObjectQueryEvidence(
        escalation="exhausted",
        goal_id="grasp:obj:box@7",
        query_id="0",
        label="box",
        role=ObjectRole.TARGET,
        waited_s=1.5,
        attempts=3,
    ).model_dump_json()
    node._on_world_state_failure(trigger)
    assert node._object_not_found is None
    assert _evidence(node).state == "base_moved"


def test_a_stop_latched_after_the_exit_is_the_result() -> None:
    """The kernel latched a collision a millisecond after the exit (Spark S_A): the goal ends
    as the safety stop, never as a base move with nothing latched."""
    from types import SimpleNamespace

    from openral_msgs.action import ExecuteRskill

    runner = _load_runner()
    node = _epoch_node(runner)
    node._note_station_epoch(_status(0))
    node._watch_base_motion("restock", _manifest("pi05-metal-pick-place"))
    node._note_station_epoch(_status(1, _EXIT))
    stopped: list[BaseException] = []
    node._safety_abort_reason = lambda: "kind_collision (world)"
    node._end_safety_stopped = lambda _gh, _res, _span, exc: stopped.append(exc)
    node._finalize_goal = lambda *_a: pytest.fail("ended as a base move")
    node._end_cancelled(object(), ExecuteRskill.Result(), SimpleNamespace(record_exception=id))
    assert len(stopped) == 1 and "kind_collision" in str(stopped[0])
