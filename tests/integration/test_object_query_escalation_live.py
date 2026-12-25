# SPDX-License-Identifier: Apache-2.0
"""Live-ROS: an object query the tracker cannot resolve reaches the reasoner's ladder.

Issue #418 Addendum G, end to end: real ``object_tracker_node`` (tracking) → real
``FailureTrigger`` on ``/openral/failure/world_state`` → real ``ReasonerNode`` (real
``ReasonerCore`` behind it). The grasp declaration names a ``banana`` the SO-101
PickOrange ``top`` camera never sees (the ray-cast scene holds one orange), with a short
search budget (``search_start_s`` 0.3 s, ``search_max_s`` 1.5 s, source time).

Asserts, for both escalations:

* the trigger is typed — ``KIND_OBJECT_QUERY``, ``ObjectQueryEvidence`` (label, TARGET
  role, waited source seconds, detection attempts), whose typed failure is
  ``ROSObjectNotInMemory`` — and carries the declaration's ``rskill_id`` and its
  ``traceparent`` (the skill-execution trace it is recorded under);
* both escalations carry typed tracker evidence;
* object-query failures do not publish a human handoff prompt.

The LLM (``FakeToolUseClient``) and a service peer at the detector process boundary are the
doubles. The peer returns the real bounded ``LocateInView.failure_reason`` contract for the
missing-``timm`` failure. The test stops at the reasoner's typed input and ladder decision.
Gated on ``OPENRAL_TEST_ROS_LIVE=1``.
"""

from __future__ import annotations

import os
import threading
import time
from pathlib import Path
from typing import Any, cast

import pytest

pytestmark = pytest.mark.skipif(
    not os.getenv("OPENRAL_TEST_ROS_LIVE"),
    reason="live rclpy nodes + colcon openral_msgs overlay — set OPENRAL_TEST_ROS_LIVE=1.",
)

_ROBOT = "robots/so101_follower/robot.yaml"
_OPTICAL = "top_depth_optical"
_SKILL = "openral/test-object-query"


@pytest.fixture
def spans() -> Any:
    """A real OTel SDK provider recording to memory (the exporter is the only double)."""
    from opentelemetry import trace
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    trace._TRACER_PROVIDER_SET_ONCE._done = False  # test-only reset
    trace._TRACER_PROVIDER = None  # test-only reset
    trace.set_tracer_provider(provider)
    yield exporter
    exporter.clear()


def _wait(predicate: Any, tick: Any, timeout_s: float = 20.0) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        tick()
        if predicate():
            return True
        time.sleep(0.15)
    return False


def test_unresolved_then_exhausted_queries_reach_the_reasoner_ladder(spans: Any) -> None:
    rclpy = pytest.importorskip("rclpy")
    pytest.importorskip("openral_msgs")
    pytest.importorskip("pxr.Usd")
    from geometry_msgs.msg import TransformStamped
    from openral_core import (
        CameraTopicKind,
        DeployScene,
        FailureEvidence,
        GraspDeclaration,
        ObjectQuery,
        ObjectQueryEvidence,
        ObjectRole,
        PhysicsBackend,
        RobotDescription,
        SceneSpec,
        USDObjectCatalogRef,
        WaitTool,
        camera_topic,
        load_usd_object_catalog,
    )
    from openral_core.exceptions import ROSObjectNotInMemory
    from openral_core.geometry import rotation_to_quat_wxyz
    from openral_msgs.msg import FailureTrigger, OccupancyVoxels, PromptStamped
    from openral_msgs.msg import GraspDeclaration as GraspDeclarationMsg
    from openral_msgs.msg import ObjectQuery as ObjectQueryMsg
    from openral_msgs.srv import LocateInView
    from openral_observability import propagation, rskill_span
    from openral_reasoner import ToolPalette
    from openral_reasoner_ros import ReasonerNode
    from openral_world_state_ros.object_tracker_node import make_object_tracker_node
    from pydantic import TypeAdapter
    from rclpy.executors import MultiThreadedExecutor
    from rclpy.parameter import Parameter
    from rclpy.qos import QoSDurabilityPolicy, QoSProfile, QoSReliabilityPolicy
    from sensor_msgs.msg import CameraInfo, Image
    from tf2_ros import StaticTransformBroadcaster

    from tests.integration.fakes.fake_llm import FakeToolUseClient
    from tests.unit._tracker_scenes import grid_from_depth, render, so101_top, sphere

    adapter: TypeAdapter[FailureEvidence] = TypeAdapter(FailureEvidence)

    rig = so101_top()
    depth, _labels = render([sphere((rig.centre_xy[0], rig.centre_xy[1], 0.024), 0.024)], rig)
    grid = grid_from_depth(depth, rig)
    k = rig.k
    with rskill_span("rskill.execute", rskill_id=_SKILL):
        traceparent = propagation.current_traceparent() or ""
    assert traceparent, "no recording tracer: the trace assertions would be vacuous"

    latched = QoSProfile(
        reliability=QoSReliabilityPolicy.RELIABLE,
        durability=QoSDurabilityPolicy.TRANSIENT_LOCAL,
        depth=1,
    )
    reliable = QoSProfile(
        reliability=QoSReliabilityPolicy.RELIABLE, durability=QoSDurabilityPolicy.VOLATILE, depth=1
    )
    sensor = QoSProfile(
        reliability=QoSReliabilityPolicy.BEST_EFFORT,
        durability=QoSDurabilityPolicy.VOLATILE,
        depth=5,
    )
    rclpy.init()
    executor = MultiThreadedExecutor(num_threads=4)
    helper = rclpy.create_node("object_query_live_helper")
    triggers: list[Any] = []
    prompts: list[Any] = []
    locate_requests: list[str] = []
    helper.create_subscription(
        FailureTrigger,
        "/openral/failure/world_state",
        triggers.append,
        QoSProfile(
            reliability=QoSReliabilityPolicy.RELIABLE,
            durability=QoSDurabilityPolicy.VOLATILE,
            depth=50,
        ),
    )
    helper.create_subscription(PromptStamped, "/openral/prompt", prompts.append, 10)
    tf = TransformStamped()
    tf.header.frame_id, tf.child_frame_id = "base", _OPTICAL
    tf.transform.translation.x, tf.transform.translation.y, tf.transform.translation.z = (
        float(v) for v in rig.t[:3, 3]
    )
    w, x, y, z = rotation_to_quat_wxyz(rig.t[:3, :3])
    tf.transform.rotation.x, tf.transform.rotation.y = x, y
    tf.transform.rotation.z, tf.transform.rotation.w = z, w
    StaticTransformBroadcaster(helper).sendTransform(tf)
    pub_depth = helper.create_publisher(
        Image, camera_topic("top", CameraTopicKind.DEPTH_IMAGE), sensor
    )
    pub_info = helper.create_publisher(
        CameraInfo, camera_topic("top", CameraTopicKind.DEPTH_CAMERA_INFO), sensor
    )
    pub_mask = helper.create_publisher(
        Image, camera_topic("top", CameraTopicKind.ROBOT_MASK), sensor
    )
    pub_grid = helper.create_publisher(OccupancyVoxels, "/openral/world_voxels", reliable)
    pub_decl = helper.create_publisher(GraspDeclarationMsg, "/openral/grasp_declaration", latched)

    def locate_failure(req: Any, resp: Any) -> Any:
        locate_requests.append(req.query)
        resp.found = False
        resp.camera = req.camera
        resp.detector = req.detector
        resp.source_stamp_ns = req.source_stamp_ns
        resp.metadata_json = ""
        resp.failure_reason = "detector_exception:ModuleNotFoundError:No module named 'timm'"
        return resp

    helper.create_service(LocateInView, "/openral/perception/locate_in_view", locate_failure)

    def frame() -> None:
        now = helper.get_clock().now().to_msg()
        info = CameraInfo(width=k.width, height=k.height)
        info.header.frame_id = _OPTICAL
        info.k = [k.fx, 0.0, k.cx, 0.0, k.fy, k.cy, 0.0, 0.0, 1.0]
        pub_info.publish(info)
        img = Image(height=k.height, width=k.width, encoding="32FC1", step=4 * k.width)
        img.header.stamp, img.header.frame_id = now, _OPTICAL
        img.data = depth.astype("<f4").tobytes()
        mask = Image(height=k.height, width=k.width, encoding="mono8", step=k.width)
        mask.header.stamp, mask.header.frame_id = now, _OPTICAL
        mask.data = bytes(k.width * k.height)
        g = OccupancyVoxels()
        g.header.frame_id, g.header.stamp, g.source_stamp = grid.frame_id, now, now
        g.origin.x, g.origin.y, g.origin.z = grid.origin
        g.orientation.w = 1.0
        g.resolution = grid.resolution
        g.size_x, g.size_y, g.size_z = grid.size
        g.occupancy = grid.occupancy.tolist()
        pub_grid.publish(g)
        pub_mask.publish(mask)
        pub_depth.publish(img)

    client = FakeToolUseClient(responses=[WaitTool() for _ in range(64)])
    reasoner = ReasonerNode(
        client=client,
        palette=ToolPalette(execute_rskill_ids=frozenset({_SKILL})),
        tick_hz=0.2,
    )
    reasoner.set_parameters(
        [
            Parameter("robot_yaml", value=_ROBOT),
            Parameter("grasp_target_voxel_m", value=float(grid.resolution)),
        ]
    )
    tracker = make_object_tracker_node()
    catalog_path = (
        Path(__file__).resolve().parents[2]
        / "docs/tutorials/deploy/usd-object-catalog-example.usda"
    )
    catalog = load_usd_object_catalog(
        DeployScene(
            scene=SceneSpec(id="object-query-live-catalog", backend=PhysicsBackend.ISAACSIM),
            object_catalog=USDObjectCatalogRef(
                usd=str(catalog_path), prim_path="/Cell/Catalog", expected_revision="tutorial-v1"
            ),
        ),
        scene_path=catalog_path,
    )
    assert catalog is not None
    tracker.set_parameters(
        [
            Parameter("robot_yaml", value=_ROBOT),
            Parameter("mode", value="tracking"),
            Parameter("hal_mode", value="sim"),
            Parameter("cameras", value=["top"]),
            Parameter("grounding_wait_s", value=5.0),
            Parameter("cell_m", value=float(grid.resolution)),
            Parameter("search_start_s", value=0.3),
            Parameter("search_max_s", value=1.5),
            Parameter("locate_service", value="/openral/perception/locate_in_view"),
            Parameter("declared_object_catalog_json", value=catalog.model_dump_json()),
        ]
    )
    for node in (helper, reasoner, tracker):
        executor.add_node(node)
    spin = threading.Thread(target=executor.spin, daemon=True)
    spin.start()
    try:
        reasoner.trigger_configure()
        reasoner.trigger_activate()
        tracker.trigger_configure()
        tracker.trigger_activate()
        assert tracker.declared_object_catalog is not None
        assert tracker.declared_object_catalog.source_revision == "tutorial-v1"
        decl = GraspDeclaration(
            target_id="obj:banana",
            contact_links=RobotDescription.from_yaml(_ROBOT).grasp_contact_links(),
            timeout_s=120.0,
            stamp_ns=helper.get_clock().now().nanoseconds,
            rskill_id=_SKILL,
            trace_id=traceparent,
            target_queries=(ObjectQuery(label="banana", count="one", role=ObjectRole.TARGET),),
        )
        msg = GraspDeclarationMsg()
        decl.fill_idl(msg, query_factory=ObjectQueryMsg)
        pub_decl.publish(msg)

        def kinds() -> list[str]:
            out: list[str] = []
            for t in triggers:
                ev = adapter.validate_json(t.evidence_json)
                assert isinstance(ev, ObjectQueryEvidence)
                out.append(ev.escalation)
            return out

        assert _wait(lambda: "exhausted" in kinds(), frame), kinds()
        time.sleep(0.5)
        assert not prompts, [p.text for p in prompts]
    finally:
        executor.shutdown()
        tracker.destroy_node()
        reasoner.destroy_node()
        helper.destroy_node()
        rclpy.shutdown()
        spin.join(timeout=5.0)

    by_kind: dict[str, Any] = {}
    for t in triggers:
        decoded = adapter.validate_json(t.evidence_json)
        assert isinstance(decoded, ObjectQueryEvidence)
        by_kind[decoded.escalation] = t
    assert set(by_kind) == {"unresolved", "exhausted"}
    assert locate_requests and all(query == "banana" for query in locate_requests)
    for kind, severity in (
        ("unresolved", FailureTrigger.SEVERITY_WARN),
        ("exhausted", FailureTrigger.SEVERITY_FAIL),
    ):
        t = by_kind[kind]
        assert t.kind == FailureTrigger.KIND_OBJECT_QUERY and t.severity == severity
        assert t.rskill_id == _SKILL and t.trace_id == traceparent, "not on the skill's trace"
        ev = adapter.validate_json(t.evidence_json)
        assert isinstance(ev, ObjectQueryEvidence)
        assert ev.label == "banana" and ev.role is ObjectRole.TARGET
        assert ev.reason == "detector_exception:ModuleNotFoundError:No module named 'timm'"
        assert ev.goal_id == f"grasp:obj:banana@{decl.stamp_ns}"
        assert isinstance(ev.to_exception(), ROSObjectNotInMemory)
    assert by_kind["unresolved"].evidence_json != by_kind["exhausted"].evidence_json
    exhausted = adapter.validate_json(by_kind["exhausted"].evidence_json)
    assert isinstance(exhausted, ObjectQueryEvidence)
    assert exhausted.waited_s >= 1.5, "exhausted before the search budget"
    assert exhausted.attempts >= 1, "the tracker never searched for it"

    # The reasoner's failure buffer records tracker evidence without a prompt.
    failures = [f for f in reasoner._renderer.failures if f.source == "world_state"]
    assert len(failures) >= 2
    assert not [e for e in reasoner._renderer.executions if e.rskill_id == "(object-query)"]
    assert not prompts


@pytest.mark.parametrize(
    ("prior_failures", "blocked"),
    [
        (2, True),  # two earlier dispatches failed: this one spends the three-try budget
        (0, False),  # #562 class: two earlier dispatches succeeded (drive, look-at): recover
    ],
    ids=["prior-failures-block", "prior-successes-recover"],
)
def test_unresolved_grounded_query_cancels_and_blocks_at_budget_without_handoff(
    spans: Any, prior_failures: int, blocked: bool
) -> None:
    """The reasoner dispatches a real goal to the real runner; its target is never found.

    The reasoner grounds a ``banana`` target into the action goal, the runner restamps and
    arms that declaration, the real tracker exhausts its query, and the runner ends the goal along
    its cancel path with ``FAILURE_OBJECT_NOT_FOUND`` / ``ROSObjectNotInMemory`` instead
    of running to the 30 s deadline. The reasoner records the typed result without handoff.

    The task's third dispatch: the recovery budget counts its *failed* dispatches, so two
    earlier successes leave recovery open while two earlier failures block the task.
    """
    rclpy = pytest.importorskip("rclpy")
    pytest.importorskip("openral_msgs")
    import sys
    from pathlib import Path

    from geometry_msgs.msg import Point, TransformStamped
    from openral_core import (
        CameraTopicKind,
        ExecuteRskillTool,
        FailureEvidence,
        GraspDeclaration,
        GraspTargetRef,
        ObjectQueryEvidence,
        WaitTool,
        camera_topic,
    )
    from openral_core.geometry import rotation_to_quat_wxyz
    from openral_msgs.msg import (
        ActionChunk,
        FailureTrigger,
        OccupancyVoxels,
        PromptStamped,
        WorldStateStamped,
    )
    from openral_msgs.msg import (
        GraspDeclaration as GraspDeclarationMsg,
    )
    from openral_reasoner import MissionState, ToolPalette
    from openral_reasoner_ros import ReasonerNode
    from openral_rskill_ros.compose import compose_so100_runtime
    from openral_world_state_ros.object_tracker_node import make_object_tracker_node
    from pydantic import TypeAdapter
    from rclpy.executors import MultiThreadedExecutor
    from rclpy.parameter import Parameter
    from rclpy.qos import QoSDurabilityPolicy, QoSProfile, QoSReliabilityPolicy
    from sensor_msgs.msg import CameraInfo, Image
    from std_msgs.msg import UInt64
    from tf2_ros import StaticTransformBroadcaster

    from tests.integration.fakes.fake_llm import FakeToolUseClient
    from tests.unit._tracker_scenes import grid_from_depth, render, so101_top, sphere

    sys.path.insert(
        0, str(Path(__file__).resolve().parents[2] / "packages/openral_rskill_ros/test")
    )
    from test_place_declaration_lifecycle import (  # type: ignore[import-not-found]  # reason: sibling test module put on sys.path above
        _constant_skill_resolver,
    )

    skill = "openral/test-place-declaration-skill"
    adapter: TypeAdapter[FailureEvidence] = TypeAdapter(FailureEvidence)
    rig = so101_top()
    depth, _labels = render([sphere((rig.centre_xy[0], rig.centre_xy[1], 0.024), 0.024)], rig)
    grid = grid_from_depth(depth, rig)
    k = rig.k
    reliable = QoSProfile(
        reliability=QoSReliabilityPolicy.RELIABLE, durability=QoSDurabilityPolicy.VOLATILE, depth=1
    )
    sensor = QoSProfile(
        reliability=QoSReliabilityPolicy.BEST_EFFORT,
        durability=QoSDurabilityPolicy.VOLATILE,
        depth=5,
    )
    rclpy.init()
    executor = MultiThreadedExecutor(num_threads=6)
    helper = rclpy.create_node("object_query_goal_helper")
    triggers: list[Any] = []
    prompts: list[Any] = []
    armed_declarations: list[Any] = []
    helper.create_subscription(
        FailureTrigger,
        "/openral/failure/world_state",
        triggers.append,
        QoSProfile(
            reliability=QoSReliabilityPolicy.RELIABLE,
            durability=QoSDurabilityPolicy.VOLATILE,
            depth=50,
        ),
    )
    helper.create_subscription(PromptStamped, "/openral/prompt", prompts.append, 10)
    helper.create_subscription(
        GraspDeclarationMsg,
        "/openral/grasp_declaration",
        armed_declarations.append,
        QoSProfile(
            reliability=QoSReliabilityPolicy.RELIABLE,
            durability=QoSDurabilityPolicy.TRANSIENT_LOCAL,
            depth=1,
        ),
    )
    chunk_qos = QoSProfile(
        reliability=QoSReliabilityPolicy.RELIABLE,
        durability=QoSDurabilityPolicy.VOLATILE,
        depth=10,
    )
    applied = helper.create_publisher(UInt64, "/openral/action_applied", chunk_qos)
    helper.create_subscription(
        ActionChunk,
        "/openral/candidate_action",
        lambda m: applied.publish(UInt64(data=int(m.tick_index))),
        chunk_qos,
    )
    tf = TransformStamped()
    tf.header.frame_id, tf.child_frame_id = "base", _OPTICAL
    tf.transform.translation.x, tf.transform.translation.y, tf.transform.translation.z = (
        float(v) for v in rig.t[:3, 3]
    )
    w, x, y, z = rotation_to_quat_wxyz(rig.t[:3, :3])
    tf.transform.rotation.x, tf.transform.rotation.y = x, y
    tf.transform.rotation.z, tf.transform.rotation.w = z, w
    StaticTransformBroadcaster(helper).sendTransform(tf)
    pub_depth = helper.create_publisher(
        Image, camera_topic("top", CameraTopicKind.DEPTH_IMAGE), sensor
    )
    pub_info = helper.create_publisher(
        CameraInfo, camera_topic("top", CameraTopicKind.DEPTH_CAMERA_INFO), sensor
    )
    pub_mask = helper.create_publisher(
        Image, camera_topic("top", CameraTopicKind.ROBOT_MASK), sensor
    )
    pub_grid = helper.create_publisher(OccupancyVoxels, "/openral/world_voxels", reliable)

    def frame() -> None:
        now = helper.get_clock().now().to_msg()
        info = CameraInfo(width=k.width, height=k.height)
        info.header.frame_id = _OPTICAL
        info.k = [k.fx, 0.0, k.cx, 0.0, k.fy, k.cy, 0.0, 0.0, 1.0]
        pub_info.publish(info)
        img = Image(height=k.height, width=k.width, encoding="32FC1", step=4 * k.width)
        img.header.stamp, img.header.frame_id = now, _OPTICAL
        img.data = depth.astype("<f4").tobytes()
        mask = Image(height=k.height, width=k.width, encoding="mono8", step=k.width)
        mask.header.stamp, mask.header.frame_id = now, _OPTICAL
        mask.data = bytes(k.width * k.height)
        g = OccupancyVoxels()
        g.header.frame_id, g.header.stamp, g.source_stamp = grid.frame_id, now, now
        g.origin.x, g.origin.y, g.origin.z = grid.origin
        g.orientation.w = 1.0
        g.resolution = grid.resolution
        g.size_x, g.size_y, g.size_z = grid.size
        g.occupancy = grid.occupancy.tolist()
        pub_grid.publish(g)
        pub_mask.publish(mask)
        pub_depth.publish(img)

    runtime = compose_so100_runtime(skill_resolver=_constant_skill_resolver())
    scene_decl = GraspDeclaration(
        target_id="obj:banana", contact_links=("gripper_finger",), timeout_s=70.0, stamp_ns=0
    )
    runtime.skill_runner_node.set_parameters(
        [
            Parameter("grasp_declaration_json", value=scene_decl.model_dump_json()),
            Parameter("joint_state_staleness_limit_s", value=0.5),
            # No safety kernel in this graph: only "sim" may run without one.
            Parameter("hal_mode", value="sim"),
            Parameter("object_tracking", value="tracking"),
            Parameter("grounding_wait_s", value=0.2),
        ]
    )
    client = FakeToolUseClient(responses=[WaitTool() for _ in range(64)])
    reasoner = ReasonerNode(
        client=client, palette=ToolPalette(execute_rskill_ids=frozenset({skill})), tick_hz=0.2
    )
    mission = MissionState.from_prompt("pick the banana")
    active = mission.active()
    assert active is not None
    active.attempts = 2  # this goal is the task's third dispatch
    active.failures = prior_failures
    reasoner._renderer.set_mission(mission)
    reasoner.set_parameters(
        [
            Parameter("robot_yaml", value=_ROBOT),
            Parameter("grasp_target_voxel_m", value=float(grid.resolution)),
            Parameter("object_tracking", value="tracking"),
        ]
    )
    tracker = make_object_tracker_node()
    tracker.set_parameters(
        [
            Parameter("robot_yaml", value=_ROBOT),
            Parameter("mode", value="tracking"),
            Parameter("hal_mode", value="sim"),
            Parameter("cameras", value=["top"]),
            Parameter("grounding_wait_s", value=5.0),
            Parameter("cell_m", value=float(grid.resolution)),
            Parameter("search_start_s", value=0.3),
            Parameter("search_max_s", value=1.5),
        ]
    )
    nodes = (helper, runtime.world_state_node, runtime.skill_runner_node, reasoner, tracker)
    for node in nodes:
        executor.add_node(node)
    spin = threading.Thread(target=executor.spin, daemon=True)
    spin.start()
    try:
        for node in nodes[1:]:
            node.trigger_configure()
            node.trigger_activate()
        t0 = time.monotonic()
        # A real typed world-state observation grounds the reasoner's target reference.
        # The runner must preserve the action UUID when it restamps this goal-supplied
        # declaration, so the query failure can be joined to the dispatch exactly.
        world = WorldStateStamped()
        world.detected_object_labels = ["banana"]
        world.detected_object_confidences = [0.9]
        world.detected_object_positions = [Point(x=0.35, y=0.0, z=0.1)]
        world.detected_object_track_ids = [17]
        world.detected_object_frame = "base"
        world.detected_object_bbox_valid = [True]
        world.detected_object_bbox_min = [Point(x=0.30, y=-0.05, z=0.05)]
        world.detected_object_bbox_max = [Point(x=0.40, y=0.05, z=0.15)]
        reasoner._world_state_msg = world
        reasoner._dispatch_execute_rskill(
            ExecuteRskillTool(
                rskill_id=skill,
                prompt="pick the banana",
                patience_s=30.0,
                grasp_target=GraspTargetRef(label="banana"),
            ),
            traceparent=None,
        )

        def ended() -> bool:
            # At the budget the mission-complete prompt follows the record: wait for it too.
            done = any(e.rskill_id == skill for e in reasoner._renderer.executions)
            return done and (not blocked or bool(prompts))

        assert _wait(ended, frame, 25.0), [e.summary for e in reasoner._renderer.executions]
        elapsed = time.monotonic() - t0
    finally:
        executor.shutdown()
        for node in reversed(nodes):
            node.destroy_node()
        rclpy.shutdown()
        spin.join(timeout=5.0)

    [record] = [e for e in reasoner._renderer.executions if e.rskill_id == skill]
    assert record.outcome == "failed"
    assert "object query failed" in (record.reflection or ""), record
    # No operator handoff: the only prompt is the mission-complete notice of the abandoned
    # last task, and only at the budget.
    complete = [p for p in prompts if '"mission": "complete"' in p.metadata_json]
    assert len(complete) == len(prompts)
    assert (len(complete) == 1) is blocked, f"{len(complete)} mission-complete notice(s)"
    [active] = reasoner._renderer.mission.tasks
    assert active.attempts == 3
    # At the budget the task is abandoned and the mission moves on: idling it blocked would
    # stall every later task with nobody asked. Below it the task stays active to recover.
    assert (active.status == "abandoned") is blocked, (
        f"status={active.status} after {prior_failures} earlier failed dispatch(es)"
    )
    assert active.failures == prior_failures + 1, "the failed goal is a failed dispatch"
    assert reasoner._object_query_blocked_task_id is None
    assert elapsed < 20.0, f"the goal ran {elapsed:.1f} s, toward its 30 s deadline"
    object_query_records = [
        e for e in reasoner._renderer.executions if e.rskill_id == "(object-query)"
    ]
    assert object_query_records
    budget = f"Recovery budget is {prior_failures + 1}/3 failed dispatches"
    assert budget in (object_query_records[-1].reflection or "")
    query_failures = [
        t
        for t in triggers
        if isinstance(adapter.validate_json(t.evidence_json), ObjectQueryEvidence)
    ]
    assert query_failures and query_failures[0].rskill_id == skill and query_failures[0].trace_id, (
        "the query failure is not on the goal's skill trace"
    )
    active_declarations = [m for m in armed_declarations if m.active]
    assert active_declarations, "the runner did not arm the goal-supplied grasp declaration"
    armed = active_declarations[0]
    assert armed.search_box_valid and armed.target_queries, (
        "the runner used the scene fallback instead of the reasoner's grounded goal declaration"
    )
    invocation_id = armed.invocation_id
    assert len(invocation_id) == 32
    assert all(
        cast(ObjectQueryEvidence, adapter.validate_json(t.evidence_json)).invocation_id
        == invocation_id
        for t in query_failures
    ), "object-query evidence lost the action goal UUID during declaration restamping"
    # The tracker records the typed refusal on its span. The reasoner then cancels the
    # action at the unresolved rung, so the runner span is attributed to the same trace
    # but correctly records cancellation rather than inventing a thrown failure.
    finished = spans.get_finished_spans()
    goal_trace = int(query_failures[0].trace_id.split("-")[1], 16)  # W3C traceparent
    in_goal = [s for s in finished if s.context.trace_id == goal_trace]

    def typed(span: Any) -> bool:
        return any(
            str(e.attributes.get("exception.type")).endswith(".ROSObjectNotInMemory")
            for e in span.events
        )

    goal_spans = [s for s in in_goal if s.name == "rskill.execute"]
    assert goal_spans, "the canceled runner goal is not attributed to the query trace"
    assert not typed(goal_spans[-1]), "a reasoner-requested cancel was misreported as thrown"
    assert any(
        s.name == "world_state.object_query"
        and s.attributes.get("world_state.escalation") in {"unresolved", "exhausted"}
        and typed(s)
        for s in in_goal
    ), "the tracker's escalation span is not in the goal's trace"


def _query_reasoner() -> Any:  # reason: ReasonerNode imports only with ROS sourced
    """A configured, active reasoner whose palette holds the object-query test skill."""
    from openral_core import WaitTool
    from openral_reasoner import ToolPalette
    from openral_reasoner_ros import ReasonerNode

    from tests.integration.fakes.fake_llm import FakeToolUseClient

    reasoner = ReasonerNode(
        client=FakeToolUseClient(responses=[WaitTool() for _ in range(64)]),
        palette=ToolPalette(execute_rskill_ids=frozenset({_SKILL})),
        tick_hz=0.2,
    )
    _LIVE_NODES.append(reasoner)
    reasoner.trigger_configure()
    reasoner.trigger_activate()
    return reasoner


_LIVE_NODES: list[Any] = []


def _shutdown(rclpy: Any) -> None:  # reason: rclpy imports only with ROS sourced
    """Destroy the reasoners these tests built (worker pools, inbox guard), then rclpy."""
    while _LIVE_NODES:
        _LIVE_NODES.pop().destroy_node()
    rclpy.try_shutdown()


_INVOCATION = "ab" * 16


def _escalate(reasoner: Any, task_id: str) -> None:  # reason: ReasonerNode needs ROS
    """The tracker's escalation for the in-flight goal dispatched for ``task_id``."""
    from openral_core import ObjectQueryEvidence, ObjectRole
    from openral_reasoner.context import FailureEventRecord

    reasoner._rskill_inflight = True
    reasoner._active_object_query_invocation_id = _INVOCATION
    evidence = ObjectQueryEvidence(
        escalation="exhausted",
        goal_id="grasp:obj:banana@1",
        query_id="0",
        label="banana",
        role=ObjectRole.TARGET,
        waited_s=1.5,
        attempts=3,
        invocation_id=_INVOCATION,
    )
    reasoner._on_object_query(
        FailureEventRecord(
            source="world_state",
            kind=0,
            severity=0,
            evidence_json=evidence.model_dump_json(),
            rskill_id=_SKILL,
            trace_id="",
            stamp_ns=1,
        )
    )


def _query_record(reasoner: Any) -> Any:  # reason: ReasonerNode needs ROS
    [record] = [e for e in reasoner._renderer.executions if e.rskill_id == "(object-query)"]
    return record


def test_a_replaced_tasks_object_query_does_not_tell_the_new_goal_to_stop() -> None:
    """An escalation for a goal whose task a new operator goal replaced has no budget to read
    (#586 review). Its record must not carry the blocked reflection ("Stop this task …") into
    the new goal's context: nothing blocked the new task."""
    rclpy = pytest.importorskip("rclpy")
    pytest.importorskip("openral_msgs")
    from openral_msgs.msg import PromptStamped
    from openral_reasoner import MissionState

    rclpy.init()
    try:
        reasoner = _query_reasoner()
        first = MissionState.from_prompt("pick the banana")
        reasoner._renderer.set_mission(first)
        first.record_attempt(rskill_id=_SKILL)
        active = first.active()
        assert active is not None
        # The pick is in flight for the first goal's task ...
        reasoner._active_dispatch_task_id = active.task_id
        reasoner._active_dispatch_mission_generation = reasoner._mission_generation
        # ... when the operator starts over.
        prompt = PromptStamped()
        prompt.header.frame_id = "dashboard"
        prompt.text = "pick the orange"
        prompt.metadata_json = '{"new_goal": true}'
        reasoner._on_prompt(prompt)
        assert reasoner._renderer.mission is not first
        _escalate(reasoner, active.task_id)
        record = _query_record(reasoner)
        assert "Stop this task" not in (record.reflection or ""), record.reflection
        assert reasoner._rskill_cancel_reason == "object_query_old_task"
        assert reasoner._object_query_blocked_task_id is None
    finally:
        _shutdown(rclpy)


@pytest.mark.parametrize(
    ("scored", "failures_after", "blocked_after"),
    [
        (True, 2, True),  # scored not done: the predicted failure came true, the block stays
        (False, 1, False),  # no score: no failure, so the block it predicted is lifted
    ],
    ids=["scored-not-done-keeps-block", "unscored-lifts-block"],
)
def test_a_pending_reward_verdict_counts_against_the_object_query_budget(
    scored: bool, failures_after: int, blocked_after: bool
) -> None:
    """#586 review: with a reward monitor a success's verdict lands asynchronously, and until
    it does it may still be a failure. One failed dispatch, one success whose verdict is in
    flight, then this goal's object query fails: that is the third failure, so the task
    blocks instead of recovering past the cap. The verdict landing releases the hold, and
    the block stays only if the verdict counted the failure it predicted (CodeRabbit)."""
    rclpy = pytest.importorskip("rclpy")
    pytest.importorskip("openral_msgs")
    from openral_msgs.srv import QueryTaskProgress
    from openral_reasoner import MissionState
    from rclpy.task import Future

    rclpy.init()
    try:
        reasoner = _query_reasoner()
        reasoner._task_progress_available = True
        mission = MissionState.from_prompt("pick the banana")
        reasoner._renderer.set_mission(mission)
        active = mission.active()
        assert active is not None
        mission.record_attempt(rskill_id=_SKILL)  # failed, counted on return
        active.failures = 1
        mission.record_attempt(rskill_id=_SKILL)  # succeeded; its reward query was sent
        mission.mark_verifying()
        pending = (reasoner._mission_generation, active.task_id)
        reasoner._pending_success_verdicts[pending] += 1
        mission.record_attempt(rskill_id=_SKILL)  # the goal in flight now
        reasoner._active_dispatch_task_id = active.task_id
        reasoner._active_dispatch_mission_generation = reasoner._mission_generation
        _escalate(reasoner, active.task_id)
        record = _query_record(reasoner)
        assert "Recovery budget is 3/3 failed dispatches" in (record.reflection or "")
        assert reasoner._object_query_blocked_task_id == active.task_id
        response = QueryTaskProgress.Response()
        response.ok = scored
        response.stale = not scored
        response.progress_now = 0.2 if scored else 0.0
        response.success_now = 0.2 if scored else 0.0
        response.frames_seen = 30 if scored else 0
        future = Future()
        future.set_result(response)
        reasoner._on_mission_verify_response(
            active.task_id,
            active.text,
            future,
            mission=mission,
            traceparent=None,
            succeeded=True,
            pending=pending,
        )
        assert reasoner._pending_success_verdicts[pending] == 0
        assert active.failures == failures_after
        assert (reasoner._object_query_blocked_task_id == active.task_id) is blocked_after
    finally:
        _shutdown(rclpy)


@pytest.mark.parametrize(
    ("cancel_reason", "prior_failures"),
    [
        ("object_query_recovery", 0),
        # At the cap the escalation blocked the task, predicting this goal's failure.
        ("object_query_blocked", 2),
    ],
)
def test_a_goal_that_succeeds_before_the_object_query_cancel_lands_is_a_success(
    cancel_reason: str, prior_failures: int
) -> None:
    """#586 review: the tracker escalates as the runner finishes the goal, and the result
    comes back SUCCEEDED despite the cancel. That dispatch worked: it is not a failure, the
    recovery wait it armed is released, and a block that predicted its failure is lifted, so
    the task is not left idle until a new goal (CodeRabbit)."""
    rclpy = pytest.importorskip("rclpy")
    pytest.importorskip("openral_msgs")
    from openral_core import ExecuteRskillTool
    from openral_msgs.action import ExecuteRskill
    from openral_reasoner import MissionState
    from rclpy.task import Future

    rclpy.init()
    try:
        reasoner = _query_reasoner()
        mission = MissionState.from_prompt("pick the banana")
        reasoner._renderer.set_mission(mission)
        mission.record_attempt(rskill_id=_SKILL)
        active = mission.active()
        assert active is not None
        active.failures = prior_failures
        reasoner._active_dispatch_generation = 4
        reasoner._active_dispatch_task_id = active.task_id
        reasoner._active_dispatch_mission_generation = reasoner._mission_generation
        reasoner._rskill_cancel_reason = cancel_reason
        reasoner._object_query_recovery_pending = True
        if cancel_reason == "object_query_blocked":
            reasoner._object_query_blocked_task_id = active.task_id
        wrapped = ExecuteRskill.Impl.GetResultService.Response()
        wrapped.status = 4  # STATUS_SUCCEEDED
        wrapped.result.success = True
        future = Future()
        future.set_result(wrapped)
        reasoner._on_execute_rskill_result(
            ExecuteRskillTool(rskill_id=_SKILL), 4, b"\x00" * 16, future, None
        )
        assert active.failures == prior_failures
        assert reasoner._renderer.executions[-1].outcome == "ok"
        assert not reasoner._object_query_recovery_pending
        assert reasoner._object_query_blocked_task_id is None
    finally:
        _shutdown(rclpy)


def test_a_verdict_dropped_by_deactivation_releases_its_hold() -> None:
    """CodeRabbit on #586: a success's verdict in the ambiguous band goes to the VLM
    continuation, which a lifecycle transition drops. Its pending-verdict hold must not leak:
    it is released, counts no failure, and a block it alone held up is lifted."""
    rclpy = pytest.importorskip("rclpy")
    pytest.importorskip("openral_msgs")
    from openral_msgs.srv import QueryTaskProgress
    from openral_reasoner import MissionState
    from rclpy.executors import SingleThreadedExecutor
    from rclpy.task import Future

    rclpy.init()
    try:
        reasoner = _query_reasoner()
        reasoner._task_progress_available = True
        mission = MissionState.from_prompt("pick the banana")
        reasoner._renderer.set_mission(mission)
        active = mission.active()
        assert active is not None
        mission.record_attempt(rskill_id=_SKILL)
        mission.record_attempt(rskill_id=_SKILL)
        active.failures = 2  # the failed dispatch and the counted object-query goal
        pending = (reasoner._mission_generation, active.task_id)
        reasoner._pending_success_verdicts[pending] += 1  # the success's query was sent
        reasoner._object_query_blocked_task_id = active.task_id  # 2 + its pending verdict
        response = QueryTaskProgress.Response()
        response.ok = True
        response.progress_now = 0.65  # the ambiguous band: the VLM adjudicates
        response.success_now = 0.65
        response.frames_seen = 30
        future = Future()
        future.set_result(response)
        reasoner._on_mission_verify_response(
            active.task_id,
            active.text,
            future,
            mission=mission,
            traceparent=None,
            succeeded=True,
            pending=pending,
        )
        assert reasoner._pending_success_verdicts[pending] == 1, "held through the VLM"
        reasoner.trigger_deactivate()  # the continuation is dropped on delivery
        executor = SingleThreadedExecutor()
        executor.add_node(reasoner)
        deadline = time.monotonic() + 10.0
        while reasoner._pending_success_verdicts[pending] and time.monotonic() < deadline:
            executor.spin_once(timeout_sec=0.05)
        assert reasoner._pending_success_verdicts[pending] == 0, "the dropped verdict leaked"
        assert active.failures == 2
        assert reasoner._object_query_blocked_task_id is None
        executor.shutdown()
    finally:
        _shutdown(rclpy)


def test_a_failed_verdict_under_an_object_query_block_abandons_the_task() -> None:
    """A block resting on a success's pending verdict stays while the verdict is out. When
    the verdict then says not done, the task is at its budget with its target never
    located: it is abandoned, not offered subdivision. Re-armed under the block, every tick
    (the subdivision invite's included) returns early and the mission stalls."""
    rclpy = pytest.importorskip("rclpy")
    pytest.importorskip("openral_msgs")
    from openral_msgs.srv import QueryTaskProgress
    from openral_reasoner import MissionState
    from rclpy.task import Future

    rclpy.init()
    try:
        reasoner = _query_reasoner()
        reasoner._task_progress_available = True
        mission = MissionState.from_prompt("pick the banana")
        reasoner._renderer.set_mission(mission)
        active = mission.active()
        assert active is not None
        mission.record_attempt(rskill_id=_SKILL)
        mission.record_attempt(rskill_id=_SKILL)
        mission.record_attempt(rskill_id=_SKILL)
        active.failures = 2  # the failed dispatch and the counted object-query goal
        pending = (reasoner._mission_generation, active.task_id)
        reasoner._pending_success_verdicts[pending] += 1  # the success's query was sent
        reasoner._object_query_blocked_task_id = active.task_id  # 2 + its pending verdict
        response = QueryTaskProgress.Response()
        response.ok = True
        response.progress_now = 0.05  # well below the band: not done, no VLM
        response.success_now = 0.05
        response.frames_seen = 30
        future = Future()
        future.set_result(response)
        reasoner._on_mission_verify_response(
            active.task_id,
            active.text,
            future,
            mission=mission,
            traceparent=None,
            succeeded=True,
            pending=pending,
        )
        assert reasoner._pending_success_verdicts[pending] == 0
        assert active.failures == 3
        assert active.status == "abandoned", f"status={active.status}: re-armed under a block"
        assert reasoner._object_query_blocked_task_id is None
        assert active.task_id not in reasoner._subdivide_offered
    finally:
        _shutdown(rclpy)


def test_a_retry_verdict_under_an_object_query_block_lifts_it() -> None:
    """The block was kept for a success's pending verdict. It says not done, but the task
    is still below its budget (the blocked goal itself ended uncounted): the retry lifts
    the block, else the retry's own tick returns early on the blocked task and the mission
    idles until a new operator goal."""
    rclpy = pytest.importorskip("rclpy")
    pytest.importorskip("openral_msgs")
    from openral_msgs.srv import QueryTaskProgress
    from openral_reasoner import MissionState
    from rclpy.task import Future

    rclpy.init()
    try:
        reasoner = _query_reasoner()
        reasoner._task_progress_available = True
        mission = MissionState.from_prompt("pick the banana")
        reasoner._renderer.set_mission(mission)
        active = mission.active()
        assert active is not None
        mission.record_attempt(rskill_id=_SKILL)
        mission.record_attempt(rskill_id=_SKILL)
        active.failures = 1
        pending = (reasoner._mission_generation, active.task_id)
        reasoner._pending_success_verdicts[pending] += 1
        reasoner._object_query_blocked_task_id = active.task_id
        response = QueryTaskProgress.Response()
        response.ok = True
        response.progress_now = 0.05  # not done, no VLM
        response.success_now = 0.05
        response.frames_seen = 30
        future = Future()
        future.set_result(response)
        reasoner._on_mission_verify_response(
            active.task_id,
            active.text,
            future,
            mission=mission,
            traceparent=None,
            succeeded=True,
            pending=pending,
        )
        assert active.failures == 2
        assert active.status == "active"
        assert reasoner._object_query_blocked_task_id is None, "kept: the mission idles"
    finally:
        _shutdown(rclpy)


def test_a_block_whose_predicted_failure_was_never_counted_is_lifted() -> None:
    """The dispatch watchdog, a rejected goal and an unreadable result end a blocked goal
    without counting its failure. Below the budget with no verdict pending, nothing would
    ever settle that block: it is lifted and the task stays active to recover."""
    rclpy = pytest.importorskip("rclpy")
    pytest.importorskip("openral_msgs")
    from openral_reasoner import MissionState

    rclpy.init()
    try:
        reasoner = _query_reasoner()
        mission = MissionState.from_prompt("pick the banana")
        reasoner._renderer.set_mission(mission)
        active = mission.active()
        assert active is not None
        mission.record_attempt(rskill_id=_SKILL)
        active.failures = 2  # the escalation predicted this goal as the third
        reasoner._object_query_blocked_task_id = active.task_id
        reasoner._object_query_recovery_pending = True
        reasoner._finish_object_query_cancel(
            "object_query_blocked", active.task_id, reasoner._mission_generation
        )
        assert reasoner._object_query_blocked_task_id is None
        assert active.status == "active"
        assert active.failures == 2
    finally:
        _shutdown(rclpy)


@pytest.mark.parametrize(("failures", "abandoned"), [(3, True), (2, False)])
def test_a_restored_object_query_block_is_settled_on_configure(
    tmp_path: Any, failures: int, abandoned: bool
) -> None:
    """A crash mid-block restores the block, but not the verdicts it may rest on: on
    configure the task is abandoned at its budget, else the block is lifted. Left as is,
    every tick for the task returns early and the mission idles until a new goal."""
    rclpy = pytest.importorskip("rclpy")
    pytest.importorskip("openral_msgs")
    from openral_core import WaitTool
    from openral_reasoner import MissionState, ToolPalette
    from openral_reasoner_ros import ReasonerNode
    from rclpy.parameter import Parameter

    from tests.integration.fakes.fake_llm import FakeToolUseClient

    state_path = tmp_path / "ladder.json"

    def _node(name: str) -> Any:  # reason: ReasonerNode imports only with ROS sourced
        node = ReasonerNode(
            node_name=name,
            client=FakeToolUseClient(responses=[WaitTool() for _ in range(8)]),
            palette=ToolPalette(execute_rskill_ids=frozenset({_SKILL})),
        )
        node.set_parameters(
            [Parameter("ladder_state_path", Parameter.Type.STRING, str(state_path))]
        )
        _LIVE_NODES.append(node)
        node.trigger_configure()
        return node

    rclpy.init()
    try:
        before = _node("openral_reasoner_before_crash")
        mission = MissionState.from_prompt("pick the banana")
        before._renderer.set_mission(mission)
        active = mission.active()
        assert active is not None
        mission.record_attempt(rskill_id=_SKILL)
        active.failures = failures
        before._object_query_blocked_task_id = active.task_id
        before._persist_ladder_state()

        after = _node("openral_reasoner_after_crash")
        [task] = after._renderer.mission.tasks
        assert (task.status == "abandoned") is abandoned, f"status={task.status}"
        assert after._object_query_blocked_task_id is None
    finally:
        _shutdown(rclpy)


def test_a_load_oom_under_an_object_query_cancel_retires_the_skill() -> None:
    """#777 review: the object query cancels the goal while its policy loads, and the load
    OOMs. The OOM still retires the skill (the query routing returns early), and a plan
    decoded against the older palette is refused instead of re-sending the same load."""
    rclpy = pytest.importorskip("rclpy")
    pytest.importorskip("openral_msgs")
    from openral_core import ControllerEvidence, ExecuteRskillTool
    from openral_msgs.action import ExecuteRskill
    from openral_reasoner import MissionState
    from rclpy.task import Future

    rclpy.init()
    reasoner = None
    try:
        reasoner = _query_reasoner()
        mission = MissionState.from_prompt("pick the banana")
        reasoner._renderer.set_mission(mission)
        mission.record_attempt(rskill_id=_SKILL)
        active = mission.active()
        assert active is not None
        reasoner._active_dispatch_generation = 4
        reasoner._active_dispatch_task_id = active.task_id
        reasoner._active_dispatch_mission_generation = reasoner._mission_generation
        reasoner._rskill_cancel_reason = "object_query_recovery"
        wrapped = ExecuteRskill.Impl.GetResultService.Response()
        wrapped.status = 6  # STATUS_ABORTED
        wrapped.result.success = False
        wrapped.result.failure_reason = "ROSGPUMemoryError: CUDA out of memory"
        wrapped.result.failure_kind = ExecuteRskill.Result.FAILURE_RUNTIME_ERROR
        wrapped.result.evidence_json = ControllerEvidence(
            controller_name="rskill_runner", state="gpu_out_of_memory"
        ).model_dump_json()
        future = Future()
        future.set_result(wrapped)
        reasoner._on_execute_rskill_result(
            ExecuteRskillTool(rskill_id=_SKILL), 4, b"\x00" * 16, future, None
        )
        assert _SKILL not in reasoner._palette.execute_rskill_ids

        reasoner._rskill_inflight = False
        sent = len(reasoner._renderer.executions)
        reasoner._dispatch_execute_rskill(ExecuteRskillTool(rskill_id=_SKILL), traceparent=None)
        assert not reasoner._rskill_inflight  # no goal sent
        [refusal] = reasoner._renderer.executions[sent:]
        assert refusal.summary.startswith("refused:") and "retired" in refusal.summary
    finally:
        if reasoner is not None:
            reasoner.destroy_node()
        rclpy.try_shutdown()
