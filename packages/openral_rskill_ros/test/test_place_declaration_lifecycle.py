"""The place-phase declaration's goal lifecycle (ADR-0097, HZ-0097-3).

The declaration is the only thing that lifts the pick witness's mid-carry
anti-scope, so a declaration that outlives the goal that justified it would arm
an exemption for a later, unrelated execution. `rskill_runner_node` is the goal
lifecycle authority — it accepts, succeeds, aborts, cancels, and hears
`/openral/estop` — so it is where the declaration is scoped, and these tests
drive the real node through `rclpy` and read the real
`/openral/place_declaration` topic.

Per CLAUDE.md §1.11: the runtime, the action server, the skill and the topic
are all real; nothing here is a double.
"""

from __future__ import annotations

import os
import time
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import pytest

_ROS2_AVAILABLE = bool(os.environ.get("ROS_DISTRO"))

pytestmark = pytest.mark.skipif(
    not _ROS2_AVAILABLE,
    reason="ROS_DISTRO not set — these tests require a sourced ROS 2 installation.",
)

_TARGET = "sim:cab_1_left_group_main"


def _constant_skill_resolver() -> Any:
    """A real one-chunk rSkill, resolved for any id."""
    from openral_core.schemas import Action, ControlMode
    from openral_rskill.base import rSkillBase

    class _ConstantSkill(rSkillBase):
        def __init__(self) -> None:
            super().__init__(
                name="openral/test-place-declaration-skill",
                version="0.1.0",
                role="s1",
                embodiment_tags=["so100_follower"],
            )

        def _configure_impl(self) -> None:
            pass

        def _activate_impl(self) -> None:
            pass

        def _deactivate_impl(self) -> None:
            pass

        def _shutdown_impl(self) -> None:
            pass

        def _step_impl(self, _world_state: Any) -> Action:
            return Action(
                control_mode=ControlMode.JOINT_POSITION,
                horizon=1,
                joint_targets=[[0.0, 0.0, 0.0, 0.0, 0.0, 0.0]],
            )

    def _resolver(*_args: Any, **_kwargs: Any) -> Any:
        skill = _ConstantSkill()
        skill.configure()
        skill.activate()
        return skill

    return _resolver


@contextmanager
def _harness(
    place_declaration_json: str,
    *,
    approach: bool = False,
    params: dict[str, Any] | None = None,
    skill_resolver: Any = None,
) -> Iterator[tuple[Any, Any, list[Any]]]:
    """Compose the real runtime with a scene-committed declaration installed."""
    import rclpy
    from openral_msgs.msg import ActionChunk
    from openral_msgs.msg import PlaceDeclaration as PlaceDeclarationMsg
    from openral_rskill_ros.compose import compose_so100_runtime
    from rclpy.lifecycle import TransitionCallbackReturn
    from rclpy.qos import QoSDurabilityPolicy, QoSProfile, QoSReliabilityPolicy
    from std_msgs.msg import UInt64

    rclpy.init()
    runtime = compose_so100_runtime(skill_resolver=skill_resolver or _constant_skill_resolver())
    # The runner has no staleness window of its own (issue #303); deploy_e2e.launch.py
    # declares it in production, so this harness plays the launch's role.
    runtime.skill_runner_node.set_parameters(
        [
            rclpy.parameter.Parameter("place_declaration_json", value=place_declaration_json),
            rclpy.parameter.Parameter("joint_state_staleness_limit_s", value=0.5),
            # No safety kernel in this graph: only "sim" may run without one.
            rclpy.parameter.Parameter("hal_mode", value="sim"),
            rclpy.parameter.Parameter("place_approach_enabled", value=approach),
            *(rclpy.parameter.Parameter(k, value=v) for k, v in (params or {}).items()),
        ]
    )

    executor = rclpy.executors.MultiThreadedExecutor(num_threads=4)
    executor.add_node(runtime.world_state_node)
    executor.add_node(runtime.skill_runner_node)
    helper = rclpy.create_node("openral_place_declaration_test_helper")
    executor.add_node(helper)

    # Stand in for the HAL at the wire: the publishing HAL blocks each tick until
    # ``/openral/action_applied`` reports it (startup liveness), and this harness
    # composes no HAL node, so echo every published tick back as applied.
    chunk_qos = QoSProfile(
        reliability=QoSReliabilityPolicy.RELIABLE,
        durability=QoSDurabilityPolicy.VOLATILE,
        depth=10,
    )
    applied_pub = helper.create_publisher(UInt64, "/openral/action_applied", chunk_qos)
    helper.create_subscription(
        ActionChunk,
        "/openral/candidate_action",
        lambda msg: applied_pub.publish(UInt64(data=int(msg.tick_index))),
        chunk_qos,
    )

    seen: list[Any] = []
    helper.create_subscription(
        PlaceDeclarationMsg,
        "/openral/place_declaration",
        seen.append,
        QoSProfile(
            reliability=QoSReliabilityPolicy.RELIABLE,
            durability=QoSDurabilityPolicy.TRANSIENT_LOCAL,
            depth=10,
        ),
    )
    try:
        for node in (runtime.world_state_node, runtime.skill_runner_node):
            assert node.trigger_configure() == TransitionCallbackReturn.SUCCESS
            assert node.trigger_activate() == TransitionCallbackReturn.SUCCESS
        yield executor, runtime, seen
    finally:
        for node in (runtime.skill_runner_node, runtime.world_state_node):
            try:
                node.trigger_deactivate()
                node.trigger_cleanup()
                node.trigger_shutdown()
            except RuntimeError:
                # RCLError/InvalidHandle from a transition attempted after
                # an earlier failure — best-effort teardown.
                pass
        executor.shutdown()
        helper.destroy_node()
        runtime.skill_runner_node.destroy_node()
        runtime.world_state_node.destroy_node()
        rclpy.shutdown()


def _spin_for(executor: Any, duration_s: float) -> None:
    deadline = time.monotonic() + duration_s
    while time.monotonic() < deadline:
        executor.spin_once(timeout_sec=0.02)


def _scene_declaration_json(*, timeout_s: float = 60.0, object_id: str = "") -> str:
    from openral_core import PlaceDeclaration

    return PlaceDeclaration(
        target_id=_TARGET,
        object_id=object_id,
        timeout_s=timeout_s,
        stamp_ns=0,
    ).model_dump_json()


def _run_goal(
    executor: Any,
    node: Any,
    *,
    deadline_s: float = 0.4,
    cancel: bool = False,
    fill_goal: Any = None,
    result_timeout_s: float = 5.0,
) -> Any:
    """Dispatch one real ExecuteRskill goal and let it resolve (or cancel it).

    ``fill_goal(goal)``, when given, adds goal-carried fields (e.g. a declaration).
    Returns the goal's ``get_result`` response (``.status``, ``.result``).
    """
    from openral_msgs.action import ExecuteRskill
    from rclpy.action import ActionClient

    client = ActionClient(node, ExecuteRskill, "/openral/execute_rskill")
    _spin_for(executor, 0.2)
    assert client.wait_for_server(timeout_sec=2.0), "ExecuteRskill action server not ready"
    goal = ExecuteRskill.Goal()
    goal.rskill_id = "openral/test-place-declaration-skill"
    goal.revision = ""
    goal.prompt = "put the baguette in the cabinet"
    goal.prompt_metadata_json = ""
    goal.deadline_s = deadline_s
    if fill_goal is not None:
        fill_goal(goal)
    send_future = client.send_goal_async(goal)
    deadline = time.monotonic() + 3.0
    while not send_future.done() and time.monotonic() < deadline:
        executor.spin_once(timeout_sec=0.02)
    goal_handle = send_future.result()
    assert goal_handle is not None and goal_handle.accepted, "goal rejected"
    if cancel:
        _spin_for(executor, 0.1)
        goal_handle.cancel_goal_async()
    result_future = goal_handle.get_result_async()
    deadline = time.monotonic() + result_timeout_s
    while not result_future.done() and time.monotonic() < deadline:
        executor.spin_once(timeout_sec=0.02)
    assert result_future.done(), "goal result timed out"
    return result_future.result()


def test_approach_mode_arms_a_goal_scope_place_declaration_naming_nothing() -> None:
    """No goal or scene declaration, place approach on: ``surface``, no object, no box,
    stamped at goal start, the goal deadline as backstop, retracted at goal end."""
    with _harness("", approach=True) as (executor, runtime, seen):
        _run_goal(executor, runtime.skill_runner_node, deadline_s=3.0)
        _spin_for(executor, 0.3)

    active = [msg for msg in seen if msg.active]
    assert len(active) == 1
    assert active[0].target_id == "surface"
    assert active[0].object_id == ""
    assert not active[0].search_box_valid and not active[0].region_valid
    assert active[0].rskill_id == "openral/test-place-declaration-skill"
    assert active[0].stamp_ns > 0
    assert active[0].timeout_s == pytest.approx(3.0), "the backstop is the goal deadline"
    assert not seen[-1].active, "the goal ended without retracting its goal-scope declaration"


def test_approach_mode_goal_scope_declaration_dies_on_cancel_and_estop() -> None:
    from std_msgs.msg import Empty

    with _harness("", approach=True) as (executor, runtime, seen):
        _run_goal(executor, runtime.skill_runner_node, deadline_s=5.0, cancel=True)
        _spin_for(executor, 0.3)
        assert [m.active for m in seen] == [True, False], "cancel retracts"
        seen.clear()
        runtime.skill_runner_node._arm_place_declaration(
            _no_goal_declaration(),
            rskill_id="openral/x",
            trace_id="t",
            invocation_id="11111111111111111111111111111111",
        )
        _spin_for(executor, 0.2)
        assert [m.target_id for m in seen if m.active] == ["surface"]
        runtime.skill_runner_node._on_estop(Empty())
        _spin_for(executor, 0.3)
    assert not seen[-1].active, "the E-stop left the goal-scope declaration live"


def test_a_scene_declaration_wins_over_place_approach_mode() -> None:
    with _harness(_scene_declaration_json(), approach=True) as (executor, runtime, seen):
        _run_goal(executor, runtime.skill_runner_node)
        _spin_for(executor, 0.3)
    assert [msg.target_id for msg in seen if msg.active] == [_TARGET]


def test_no_declaration_configured_puts_nothing_on_the_wire() -> None:
    """Today's every scene. No declaration means the anti-scope stands."""
    with _harness("") as (executor, runtime, seen):
        _run_goal(executor, runtime.skill_runner_node)
        _spin_for(executor, 0.3)
    assert seen == []


def test_a_goal_arms_then_retracts_the_scene_declaration() -> None:
    """Arm on start, retract on end — and the retraction is not optional."""
    with _harness(_scene_declaration_json()) as (executor, runtime, seen):
        _run_goal(executor, runtime.skill_runner_node)
        _spin_for(executor, 0.3)

    active = [msg for msg in seen if msg.active]
    retracted = [msg for msg in seen if not msg.active]
    assert len(active) == 1, "exactly one declaration should have been armed"
    assert len(retracted) == 1, "the goal ended without retracting its declaration"
    assert active[0].target_id == _TARGET
    # Attributability (HZ-0097-2): stamped by the dispatcher, at dispatch, and
    # carrying the ids an incident review would look the goal up by.
    assert active[0].rskill_id == "openral/test-place-declaration-skill"
    assert active[0].stamp_ns > 0
    assert active[0].timeout_s == pytest.approx(60.0)


def test_cancelling_a_goal_retracts_its_declaration() -> None:
    """Cancel is one of HZ-0097-3's three required expiry transitions."""
    with _harness(_scene_declaration_json()) as (executor, runtime, seen):
        _run_goal(executor, runtime.skill_runner_node, deadline_s=3.0, cancel=True)
        _spin_for(executor, 0.3)

    assert any(msg.active for msg in seen), "the declaration never armed"
    assert any(not msg.active for msg in seen), "a cancelled goal left its declaration live"


def test_an_estop_retracts_the_declaration_immediately() -> None:
    """E-stop is the transition where a lingering exemption is least defensible."""
    from std_msgs.msg import Empty

    with _harness(_scene_declaration_json()) as (executor, runtime, seen):
        _run_goal(executor, runtime.skill_runner_node, deadline_s=3.0, cancel=True)
        _spin_for(executor, 0.2)
        seen.clear()
        # Re-arm, then stop.
        runtime.skill_runner_node._arm_place_declaration(
            _no_goal_declaration(),
            rskill_id="openral/x",
            trace_id="t",
            invocation_id="11111111111111111111111111111111",
        )
        _spin_for(executor, 0.2)
        assert any(msg.active for msg in seen)
        runtime.skill_runner_node._on_estop(Empty())
        _spin_for(executor, 0.3)

    assert not seen[-1].active, "the E-stop left the declaration live"


def _no_goal_declaration() -> Any:
    """A real goal carrying no place declaration of its own (the scene's is used)."""
    from openral_msgs.action import ExecuteRskill

    return ExecuteRskill.Goal()


def test_the_goals_own_declaration_wins_over_the_scenes() -> None:
    """A reasoner grounds the target per goal; the scene is the direct-dispatch
    fallback, never an override of what the goal itself declared."""
    from openral_core import PlaceDeclaration
    from openral_msgs.action import ExecuteRskill

    with _harness(_scene_declaration_json()) as (executor, runtime, seen):
        _spin_for(executor, 0.2)
        request = ExecuteRskill.Goal()
        request.place_declaration_valid = True
        PlaceDeclaration(
            target_id="sim:sink_main",
            timeout_s=30.0,
            stamp_ns=0,
        ).fill_idl(request.place_declaration)
        runtime.skill_runner_node._arm_place_declaration(
            request,
            rskill_id="openral/y",
            trace_id="t2",
            invocation_id="22222222222222222222222222222222",
        )
        _spin_for(executor, 0.3)

    active = [msg for msg in seen if msg.active]
    assert active, "no declaration was armed"
    assert active[-1].target_id == "sim:sink_main"
    assert active[-1].timeout_s == pytest.approx(30.0)


def test_a_dispatch_supplied_region_never_leaves_this_node() -> None:
    """Dispatch names a target; it never measures one (HZ-0097-2/4).

    The region buys the payload a reduced world-collision margin, so it is only
    sound as a *producer measurement* in the frame the occupancy grid uses. This
    node is dispatch: whatever region arrives — on the goal, or in the scene's
    ``place_declaration_json``, which is parsed as a bare ``PlaceDeclaration``
    and so is not covered by ``DeployScene``'s own refusal — is dropped before
    publication. The legitimate region is attached downstream by the evidence
    producer that resolves the target, on the attachment snapshot the kernel
    actually reads (``tests/unit/test_sim_place_phase_witness.py``).
    """
    from openral_core import PlaceDeclaration, PlaceRegion, Pose6D
    from openral_msgs.action import ExecuteRskill

    claimed = PlaceRegion(
        frame_id="base_link",
        pose=Pose6D(xyz=(0.5, 0.0, 0.4), quat_xyzw=(0.0, 0.0, 0.0, 1.0), frame_id="base_link"),
        half_extents=(0.20, 0.25, 0.45),
        evidence_ref="dispatch_claim:not_a_measurement",
    )
    with _harness("") as (executor, runtime, seen):
        _spin_for(executor, 0.2)
        request = ExecuteRskill.Goal()
        request.place_declaration_valid = True
        PlaceDeclaration(
            target_id=_TARGET,
            timeout_s=30.0,
            stamp_ns=0,
            region=claimed,
            search_box=claimed,
        ).fill_idl(request.place_declaration)
        assert request.place_declaration.region_valid, "the goal must really carry a region"
        runtime.skill_runner_node._arm_place_declaration(
            request,
            rskill_id="openral/z",
            trace_id="t3",
            invocation_id="33333333333333333333333333333333",
        )
        _spin_for(executor, 0.3)

    active = [msg for msg in seen if msg.active]
    assert active, "no declaration was armed"
    assert active[-1].target_id == _TARGET, "the target itself must survive"
    assert not active[-1].region_valid, "a dispatch-supplied region reached the kernel's path"
    assert active[-1].search_box_valid, "the search box is only a hint; it must pass"
    assert active[-1].search_box.evidence_ref == "dispatch_claim:not_a_measurement"


def test_an_exception_escaping_the_executor_still_retracts() -> None:
    """A goal that dies without unwinding the node's per-goal state.

    An exception escaping the execute callback makes rclpy abort the goal
    without `_reset_active_goal` ever running. Found while writing this suite,
    with a real resolver failure: the declaration survived the dead goal and
    would have armed an exemption for whatever ran next.
    """
    import rclpy
    from openral_msgs.msg import ActionChunk
    from openral_msgs.msg import PlaceDeclaration as PlaceDeclarationMsg
    from openral_rskill_ros.compose import compose_so100_runtime
    from rclpy.lifecycle import TransitionCallbackReturn
    from rclpy.qos import QoSDurabilityPolicy, QoSProfile, QoSReliabilityPolicy
    from std_msgs.msg import UInt64

    def _exploding_resolver(*_args: Any, **_kwargs: Any) -> Any:
        raise TypeError("resolver blew up")

    rclpy.init()
    runtime = compose_so100_runtime(skill_resolver=_exploding_resolver)
    # The runner has no staleness window of its own (issue #303); deploy_e2e.launch.py
    # declares it in production, so this harness plays the launch's role.
    runtime.skill_runner_node.set_parameters(
        [
            rclpy.parameter.Parameter("place_declaration_json", value=_scene_declaration_json()),
            rclpy.parameter.Parameter("joint_state_staleness_limit_s", value=0.5),
            # No safety kernel in this graph: only "sim" may run without one.
            rclpy.parameter.Parameter("hal_mode", value="sim"),
        ]
    )
    executor = rclpy.executors.MultiThreadedExecutor(num_threads=4)
    executor.add_node(runtime.world_state_node)
    executor.add_node(runtime.skill_runner_node)
    helper = rclpy.create_node("openral_place_declaration_explode_helper")
    executor.add_node(helper)
    # Stand in for the HAL at the wire: the publishing HAL blocks each tick until
    # ``/openral/action_applied`` reports it (startup liveness), and this harness
    # composes no HAL node, so echo every published tick back as applied.
    chunk_qos = QoSProfile(
        reliability=QoSReliabilityPolicy.RELIABLE,
        durability=QoSDurabilityPolicy.VOLATILE,
        depth=10,
    )
    applied_pub = helper.create_publisher(UInt64, "/openral/action_applied", chunk_qos)
    helper.create_subscription(
        ActionChunk,
        "/openral/candidate_action",
        lambda msg: applied_pub.publish(UInt64(data=int(msg.tick_index))),
        chunk_qos,
    )

    seen: list[Any] = []
    helper.create_subscription(
        PlaceDeclarationMsg,
        "/openral/place_declaration",
        seen.append,
        QoSProfile(
            reliability=QoSReliabilityPolicy.RELIABLE,
            durability=QoSDurabilityPolicy.TRANSIENT_LOCAL,
            depth=10,
        ),
    )
    try:
        for node in (runtime.world_state_node, runtime.skill_runner_node):
            assert node.trigger_configure() == TransitionCallbackReturn.SUCCESS
            assert node.trigger_activate() == TransitionCallbackReturn.SUCCESS
        _run_goal(executor, runtime.skill_runner_node)
        _spin_for(executor, 0.3)
    finally:
        for node in (runtime.skill_runner_node, runtime.world_state_node):
            try:
                node.trigger_deactivate()
                node.trigger_cleanup()
                node.trigger_shutdown()
            except RuntimeError:
                # RCLError/InvalidHandle from a transition attempted after
                # an earlier failure — best-effort teardown.
                pass
        executor.shutdown()
        helper.destroy_node()
        runtime.skill_runner_node.destroy_node()
        runtime.world_state_node.destroy_node()
        rclpy.shutdown()

    assert any(msg.active for msg in seen), "the declaration never armed"
    assert not seen[-1].active, "a goal that died mid-executor left its declaration live"


@pytest.mark.parametrize("approach", [False, True])
def test_a_malformed_scene_declaration_refuses_the_goal_not_guessed(approach: bool) -> None:
    """Option A: a supplied place hint that does not validate refuses the goal up front.
    It arms nothing, never falls back to the goal-scope "measure under the payload"
    declaration (even with ``place_approach_enabled``), and the skill never runs."""
    from action_msgs.msg import GoalStatus

    with _harness(
        '{"target_id": "sim:x", "timeout_s": -1.0, "stamp_ns": 0}', approach=approach
    ) as (executor, runtime, seen):
        response = _run_goal(executor, runtime.skill_runner_node)
        _spin_for(executor, 0.3)
        chunks = runtime.skill_runner_node._chunks_published
    assert seen == []
    assert response.status == GoalStatus.STATUS_ABORTED
    assert not response.result.success
    assert "place declaration does not validate" in response.result.failure_reason
    assert chunks == 0, "the skill ran despite the refused place hint"


@pytest.mark.parametrize(("deadline_s", "expected_s"), [(0.0, 120.0), (500.0, 120.0), (30.0, 30.0)])
def test_the_goal_scope_place_backstop_never_exceeds_120_s(
    deadline_s: float, expected_s: float
) -> None:
    """``min(goal deadline, 120 s)``, 120 s unset — the grasp side's bound, not the
    schema's 600 s ceiling (design note: ``timeout_s`` = the goal deadline, ≤ 120 s)."""
    with _harness("", approach=True) as (_, runtime, _seen):
        declaration = runtime.skill_runner_node._goal_scope_place_declaration(deadline_s)
    assert declaration.timeout_s == pytest.approx(expected_s)


_SHELF_DESTINATION = (
    '[{"label": "box", "count": "one", "role": "target"},'
    ' {"label": "shelf", "count": "one", "role": "destination"}]'
)


@pytest.mark.parametrize(
    ("prompt", "mode", "queries", "target_id"),
    [
        ("put box x3 into upper slot 2", "tracking", "", "zone:upper_slot_2"),
        ("put box x3 onto the shelf", "tracking", "", "surface"),  # names no zone
        # `on` with no DESTINATION query (a reasoner-driven goal): the zone, as `tracking`.
        ("put box x3 into upper slot 2", "on", "", "zone:upper_slot_2"),
        # `on` with one: the tracked destination; a zone would shadow it in the tracker.
        ("put box x3 into upper slot 2", "on", _SHELF_DESTINATION, "surface"),
        ("put box x3 into upper slot 2", "off", "", "surface"),
    ],
)
def test_the_goal_scope_place_declaration_names_the_zone_its_prompt_names(
    prompt: str, mode: str, queries: str, target_id: str
) -> None:
    """The station's declared zones (the committed OpenArm shelf fixture): under ``tracking``, and
    under ``on`` with no DESTINATION query, the prompt's slot becomes the goal-scope
    declaration's ``zone:<name>`` target, which the tracker resolves; ``off`` names none."""
    import json
    from pathlib import Path

    import yaml

    fixture = Path(__file__).parents[3] / "scenes/deploy/place_zones/openarm_restock_shelf.yaml"
    zones = json.dumps(yaml.safe_load(fixture.read_text())["place_zones"])
    params = {
        "place_zones_json": zones,
        "object_tracking": mode,
        "object_queries_json": queries,
        "grounding_wait_s": 0.2,
    }
    with _harness("", approach=True, params=params) as (_, runtime, _seen):
        declaration = runtime.skill_runner_node._goal_scope_place_declaration(30.0, prompt=prompt)
    assert declaration.target_id == target_id
    assert declaration.region is None, "dispatch never publishes a region"


# ── Object tracking (issue #418): the destination query rides the place declaration ──

_BANANA_QUERIES = (
    '[{"label": "banana", "count": "one", "role": "target"},'
    ' {"label": "bowl", "count": "one", "role": "destination"}]'
)


def test_tracking_on_attaches_the_destination_query() -> None:
    from openral_core import ObjectQuery

    # The grasp side needs a declaration for the TARGET query to ride, or the goal is
    # refused before anything is armed (it would name no object to grasp).
    with _harness(
        _scene_declaration_json(),
        params={
            "object_tracking": "on",
            "object_queries_json": _BANANA_QUERIES,
            "grounding_wait_s": 0.2,
            "grasp_approach_enabled": True,
        },
    ) as (executor, runtime, seen):
        _run_goal(executor, runtime.skill_runner_node)
        _spin_for(executor, 0.3)
    active = [msg for msg in seen if msg.active]
    assert len(active) == 1
    assert active[0].destination_query_valid
    assert ObjectQuery.from_idl(active[0].destination_query) == ObjectQuery(
        label="bowl", count="one", role="destination"
    )
    assert not seen[-1].active


def test_tracking_never_arms_a_place_declaration_on_its_own() -> None:
    """No scene declaration, no place approach: the destination query cannot ride, and
    no place declaration (which would let the sim attest a place witness) is armed."""
    with _harness(
        "",
        params={
            "object_tracking": "on",
            "object_queries_json": _BANANA_QUERIES,
            "grounding_wait_s": 0.2,
        },
    ) as (
        executor,
        runtime,
        seen,
    ):
        _run_goal(executor, runtime.skill_runner_node)
        _spin_for(executor, 0.3)
    assert seen == []


def _ungroundable_banana_params() -> dict[str, Any]:
    """A grasp declaration whose TARGET query never grounds (no tracker runs)."""
    from openral_core import GraspDeclaration, ObjectQuery, ObjectRole

    decl = GraspDeclaration(
        target_id="obj:banana", contact_links=("gripper",), timeout_s=60.0, stamp_ns=0
    )
    query = ObjectQuery(label="banana", count="one", role=ObjectRole.TARGET)
    return {
        "grasp_declaration_json": decl.model_dump_json(),
        "object_tracking": "tracking",
        "object_queries_json": f"[{query.model_dump_json()}]",
        "grounding_wait_s": 30.0,
        "grounding_wait_wall_s": 30.0,
    }


def _counting_resolver() -> tuple[Any, list[int]]:
    calls: list[int] = []
    inner = _constant_skill_resolver()

    def _resolver(*args: Any, **kwargs: Any) -> Any:
        calls.append(1)
        return inner(*args, **kwargs)

    return _resolver, calls


def test_a_cancel_during_the_grounding_wait_ends_the_goal_before_the_skill_loads() -> None:
    """#421 review: the wait broke on the cancel, then the skill loaded (minutes for a
    VLA) before the cancel was honoured."""
    from openral_msgs.action import ExecuteRskill

    resolver, calls = _counting_resolver()
    with _harness("", params=_ungroundable_banana_params(), skill_resolver=resolver) as (
        executor,
        runtime,
        _seen,
    ):
        t0 = time.monotonic()
        res = _run_goal(executor, runtime.skill_runner_node, deadline_s=20.0, cancel=True)
        elapsed = time.monotonic() - t0
    assert res.result.failure_kind == ExecuteRskill.Result.FAILURE_CANCELLED
    assert calls == [], "the skill was loaded for a goal cancelled while grounding"
    assert elapsed < 5.0


def test_an_exhausted_object_query_during_the_grounding_wait_is_object_not_found() -> None:
    """The tracker's exhausted query ends the goal as FAILURE_OBJECT_NOT_FOUND straight
    from the grounding wait, with no skill loaded (#421 review)."""
    from openral_core import ObjectQueryEvidence, ObjectRole
    from openral_msgs.action import ExecuteRskill
    from openral_msgs.msg import FailureTrigger
    from openral_observability.failure_bus import KIND_OBJECT_QUERY
    from rclpy.action import ActionClient

    resolver, calls = _counting_resolver()
    with _harness("", params=_ungroundable_banana_params(), skill_resolver=resolver) as (
        executor,
        runtime,
        _seen,
    ):
        node = runtime.skill_runner_node
        client = ActionClient(node, ExecuteRskill, "/openral/execute_rskill")
        _spin_for(executor, 0.2)
        assert client.wait_for_server(timeout_sec=2.0)
        goal = ExecuteRskill.Goal()
        goal.rskill_id = "openral/test-place-declaration-skill"
        goal.prompt = "pick the banana"
        goal.deadline_s = 20.0
        send = client.send_goal_async(goal)
        end = time.monotonic() + 3.0
        while not send.done() and time.monotonic() < end:
            executor.spin_once(timeout_sec=0.02)
        handle = send.result()
        assert handle is not None and handle.accepted
        end = time.monotonic() + 3.0
        while node._active_grasp_declaration is None and time.monotonic() < end:
            executor.spin_once(timeout_sec=0.02)
        decl = node._active_grasp_declaration
        assert decl is not None, "the grasp declaration never armed"
        trigger = FailureTrigger()
        trigger.kind = KIND_OBJECT_QUERY
        trigger.evidence_json = ObjectQueryEvidence(
            escalation="exhausted",
            goal_id=f"grasp:{decl.target_id}@{decl.stamp_ns}",
            query_id="0",
            label="banana",
            role=ObjectRole.TARGET,
            waited_s=1.5,
            attempts=3,
        ).model_dump_json()
        node._on_world_state_failure(trigger)
        result = handle.get_result_async()
        end = time.monotonic() + 5.0
        while not result.done() and time.monotonic() < end:
            executor.spin_once(timeout_sec=0.02)
        assert result.done(), "goal result timed out"
        res = result.result()
    assert res.result.failure_kind == ExecuteRskill.Result.FAILURE_OBJECT_NOT_FOUND
    assert "ROSObjectNotInMemory" in res.result.failure_reason
    assert calls == [], "the skill was loaded for a goal whose object was not found"
