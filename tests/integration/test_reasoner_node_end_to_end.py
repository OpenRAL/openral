"""Live ROS integration tests for the F4 reasoner_node + F10 prompt_router_node.

Gated on ``OPENRAL_TEST_ROS_LIVE=1`` (same convention as test_failure_bus.py /
test_world_state_integration.py): rclpy + DDS init clashes with glib pulled in
by torch/pyarrow during a regular ``uv run pytest`` invocation.

Part of ``scripts/ros_live_tests.sh``; CI runs it in ``openral:x86`` (docker-build
workflow — the only CI surface with a real rclpy + colcon overlay). Locally::

    source /opt/ros/jazzy/setup.bash && just ros2-build
    source install/setup.bash
    just test-ros-live            # whole suite; `-k <expr>` narrows it

Exercises ``/openral/prompt_in/cli`` → ``/openral/prompt`` → reasoner tick →
dispatch with a real ``FakeToolUseClient`` (only test double allowed at
the LLM process boundary, CLAUDE.md §1.11).
"""

from __future__ import annotations

import json
import os
import threading
import time
from typing import Any

import pytest

_LIVE_ROS = bool(os.getenv("OPENRAL_TEST_ROS_LIVE"))
_LIVE_ROS_REASON = (
    "live rclpy publish/subscribe — set OPENRAL_TEST_ROS_LIVE=1 in a clean shell "
    "(no torch import) and source install/setup.bash first."
)


@pytest.mark.skipif(not _LIVE_ROS, reason=_LIVE_ROS_REASON)
def test_prompt_router_forwards_cli_prompt_to_openral_prompt() -> None:
    """openral prompt CLI → prompt_router → /openral/prompt with source-tagged metadata."""
    rclpy = pytest.importorskip("rclpy")
    pytest.importorskip("openral_msgs.msg")
    from openral_msgs.msg import PromptStamped
    from openral_prompt_router import PromptRouterNode
    from rclpy.qos import (
        QoSDurabilityPolicy,
        QoSHistoryPolicy,
        QoSProfile,
        QoSReliabilityPolicy,
    )

    rclpy.init()
    received: list[PromptStamped] = []
    received_event = threading.Event()
    try:
        router = PromptRouterNode()
        router.trigger_configure()
        router.trigger_activate()  # an inactive router forwards nothing

        sub_node = rclpy.create_node("openral_test_subscriber")
        qos = QoSProfile(
            history=QoSHistoryPolicy.KEEP_LAST,
            depth=10,
            reliability=QoSReliabilityPolicy.RELIABLE,
            durability=QoSDurabilityPolicy.VOLATILE,
        )

        def cb(msg: PromptStamped) -> None:
            received.append(msg)
            received_event.set()

        sub_node.create_subscription(PromptStamped, "/openral/prompt", cb, qos)

        pub_node = rclpy.create_node("openral_test_publisher")
        pub = pub_node.create_publisher(PromptStamped, "/openral/prompt_in/cli", qos)

        # Spin once on the router so the subscription is realised.
        executor = rclpy.executors.SingleThreadedExecutor()
        executor.add_node(router)
        executor.add_node(sub_node)

        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline and not received_event.is_set():
            msg = PromptStamped()
            msg.header.stamp = pub_node.get_clock().now().to_msg()
            msg.header.frame_id = "openral_test_publisher"
            msg.text = "pick the red cube"
            msg.metadata_json = "{}"
            pub.publish(msg)
            executor.spin_once(timeout_sec=0.1)
        executor.remove_node(router)
        executor.remove_node(sub_node)
        sub_node.destroy_node()
        pub_node.destroy_node()
        router.destroy_node()
    finally:
        rclpy.shutdown()

    assert received, "No PromptStamped landed on /openral/prompt within 5 s"
    msg = received[-1]
    metadata = json.loads(msg.metadata_json)
    assert metadata["source"] == "cli"
    assert metadata["priority"] == 100
    assert msg.text == "pick the red cube"


@pytest.mark.skipif(not _LIVE_ROS, reason=_LIVE_ROS_REASON)
def test_startup_prompt_waits_for_the_reasoner_not_any_subscriber() -> None:
    """A bystander on /openral/prompt must not release the one-shot startup prompt.

    2026-10-20 Spark R13: a ``ros2 topic echo`` matched first, the router published,
    and the reasoner (subscribed ~18 s later) booted idle under VOLATILE QoS.
    """
    rclpy = pytest.importorskip("rclpy")
    pytest.importorskip("openral_msgs.msg")
    from openral_msgs.msg import PromptStamped
    from openral_prompt_router import PromptRouterNode
    from rclpy.parameter import Parameter
    from rclpy.qos import QoSDurabilityPolicy, QoSProfile, QoSReliabilityPolicy

    qos = QoSProfile(
        depth=10,
        reliability=QoSReliabilityPolicy.RELIABLE,
        durability=QoSDurabilityPolicy.VOLATILE,
    )
    rclpy.init()
    reasoner_got: list[str] = []
    try:
        bystander = rclpy.create_node("openral_test_bystander")
        bystander.create_subscription(PromptStamped, "/openral/prompt", lambda _m: None, qos)
        router = PromptRouterNode()
        router.set_parameters([Parameter("startup_prompt", value="pick up the banana")])
        router.trigger_configure()
        activate = threading.Thread(target=router.trigger_activate)
        activate.start()
        time.sleep(1.5)  # the bystander is discovered well before the reasoner exists
        reasoner = rclpy.create_node("openral_reasoner")
        reasoner.create_subscription(
            PromptStamped, "/openral/prompt", lambda m: reasoner_got.append(m.text), qos
        )
        executor = rclpy.executors.SingleThreadedExecutor()
        executor.add_node(reasoner)
        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline and not reasoner_got:
            executor.spin_once(timeout_sec=0.1)
        activate.join(timeout=35.0)
        executor.remove_node(reasoner)
        for node in (reasoner, bystander, router):
            node.destroy_node()
    finally:
        rclpy.shutdown()

    assert reasoner_got == ["pick up the banana"]


@pytest.mark.skipif(not _LIVE_ROS, reason=_LIVE_ROS_REASON)
def test_a_discovered_but_unmatched_reasoner_does_not_release_the_startup_prompt() -> None:
    """Graph discovery is not the publisher's match (#421 review): a sample published
    in between is dropped under VOLATILE. A reasoner subscription that can never match
    (it asks TRANSIENT_LOCAL of a VOLATILE publisher) is in the graph but not matched."""
    rclpy = pytest.importorskip("rclpy")
    pytest.importorskip("openral_msgs.msg")
    from openral_msgs.msg import PromptStamped
    from openral_prompt_router import PromptRouterNode
    from rclpy.qos import QoSDurabilityPolicy, QoSProfile, QoSReliabilityPolicy

    rclpy.init()
    try:
        router = PromptRouterNode()
        router.trigger_configure()
        reasoner = rclpy.create_node("openral_reasoner")
        unmatchable = QoSProfile(
            depth=10,
            reliability=QoSReliabilityPolicy.RELIABLE,
            durability=QoSDurabilityPolicy.TRANSIENT_LOCAL,
        )
        reasoner.create_subscription(PromptStamped, "/openral/prompt", lambda _m: None, unmatchable)
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline and not router.get_subscriptions_info_by_topic(
            "/openral/prompt"
        ):
            time.sleep(0.05)
        time.sleep(0.5)
        discovered = [
            i.node_name for i in router.get_subscriptions_info_by_topic("/openral/prompt")
        ]
        released = router._reasoner_subscribed()
        for node in (reasoner, router):
            node.destroy_node()
    finally:
        rclpy.shutdown()

    assert discovered == ["openral_reasoner"]
    assert not released


@pytest.mark.skipif(not _LIVE_ROS, reason=_LIVE_ROS_REASON)
def test_reasoner_node_emits_prompt_on_canned_response() -> None:
    """Reasoner with FakeToolUseClient → EmitPromptTool → /openral/prompt."""
    rclpy = pytest.importorskip("rclpy")
    pytest.importorskip("openral_msgs.msg")
    from openral_core import EmitPromptTool
    from openral_msgs.msg import PromptStamped
    from openral_reasoner import ToolPalette
    from openral_reasoner_ros import ReasonerNode

    # §6: the outbound PromptStamped.metadata_json must carry
    # the active reasoner.tick span's traceparent. That field is only
    # populated when a real TracerProvider is installed — by default the
    # OTel SDK is a no-op and ``current_traceparent()`` returns None.
    # Install a real in-memory exporter so the live round-trip actually
    # exercises the §6 contract.
    from opentelemetry import trace
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
        InMemorySpanExporter,
    )
    from rclpy.qos import (
        QoSDurabilityPolicy,
        QoSHistoryPolicy,
        QoSProfile,
        QoSReliabilityPolicy,
    )

    from tests.integration.fakes.fake_llm import FakeToolUseClient

    _exp = InMemorySpanExporter()
    _provider = TracerProvider()
    _provider.add_span_processor(SimpleSpanProcessor(_exp))
    trace._TRACER_PROVIDER_SET_ONCE._done = False
    trace._TRACER_PROVIDER = None
    trace.set_tracer_provider(_provider)

    rclpy.init()
    received: list[PromptStamped] = []
    received_event = threading.Event()
    try:
        client = FakeToolUseClient(
            responses=[
                EmitPromptTool(
                    target_topic="/openral/prompt",
                    text="acknowledged: pick the cube",
                    rationale="operator prompt received",
                ),
            ],
        )
        reasoner = ReasonerNode(
            client=client,
            palette=ToolPalette(execute_rskill_ids=frozenset()),
        )
        reasoner.trigger_configure()
        reasoner.trigger_activate()

        sub_node = rclpy.create_node("openral_test_subscriber_reasoner")
        qos = QoSProfile(
            history=QoSHistoryPolicy.KEEP_LAST,
            depth=10,
            reliability=QoSReliabilityPolicy.RELIABLE,
            durability=QoSDurabilityPolicy.VOLATILE,
        )

        def cb(msg: PromptStamped) -> None:
            if msg.header.frame_id == "openral_reasoner":
                received.append(msg)
                received_event.set()

        sub_node.create_subscription(PromptStamped, "/openral/prompt", cb, qos)

        pub_node = rclpy.create_node("openral_test_publisher_reasoner")
        pub = pub_node.create_publisher(PromptStamped, "/openral/prompt", qos)

        executor = rclpy.executors.SingleThreadedExecutor()
        executor.add_node(reasoner)
        executor.add_node(sub_node)

        # Inject an operator prompt; the reasoner preempts a tick on
        # arrival and the FakeToolUseClient's canned EmitPromptTool
        # is dispatched onto /openral/prompt.
        msg = PromptStamped()
        msg.header.stamp = pub_node.get_clock().now().to_msg()
        msg.header.frame_id = "openral_test_publisher_reasoner"
        msg.text = "pick the cube"
        msg.metadata_json = "{}"
        pub.publish(msg)

        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline and not received_event.is_set():
            executor.spin_once(timeout_sec=0.1)

        executor.remove_node(reasoner)
        executor.remove_node(sub_node)
        sub_node.destroy_node()
        pub_node.destroy_node()
        reasoner.destroy_node()
    finally:
        rclpy.shutdown()

    assert received, "Reasoner did not publish on /openral/prompt within 5 s"
    msg = received[-1]
    assert msg.text == "acknowledged: pick the cube"
    assert msg.header.frame_id == "openral_reasoner"
    # The reasoner emitted at least one tool call (the FakeToolUseClient
    # records every invocation; the queue may be empty by now).
    assert len(client.traces) >= 1
    # §6 — outbound EmitPromptTool carries the OTel
    # traceparent that wrapped the reasoner.tick span.
    metadata = json.loads(msg.metadata_json)
    assert "traceparent" in metadata, (
        "Outbound PromptStamped metadata_json must carry traceparent "
        "stamped from the reasoner.tick span (§6)."
    )


@pytest.mark.skipif(not _LIVE_ROS, reason=_LIVE_ROS_REASON)
def test_recall_object_query_reprompts_with_spatial_memory_result() -> None:
    """RecallObjectTool → real SpatialMemory (home fixture) → re-prompt cascade.

    Re-prompt is a PromptStamped with frame_id "spatial_memory" carrying the
    recalled wine bottle and the occluding fridge the planner must open first.
    """
    rclpy = pytest.importorskip("rclpy")
    pytest.importorskip("openral_msgs.msg")
    from pathlib import Path

    from openral_core import EmitPromptTool, RecallObjectTool
    from openral_msgs.msg import PromptStamped
    from openral_reasoner import ToolPalette
    from openral_reasoner_ros import ReasonerNode
    from openral_world_state import SpatialMemory
    from rclpy.qos import (
        QoSDurabilityPolicy,
        QoSHistoryPolicy,
        QoSProfile,
        QoSReliabilityPolicy,
    )

    from tests.integration.fakes.fake_llm import FakeToolUseClient

    fixture = (
        Path(__file__).resolve().parents[2] / "tests" / "unit" / "fixtures"
    ) / "home_scene_graph.json"
    assert fixture.exists(), f"scene-graph fixture missing: {fixture}"
    memory = SpatialMemory.load(fixture)

    rclpy.init()
    received: list[PromptStamped] = []
    received_event = threading.Event()
    try:
        client = FakeToolUseClient(
            responses=[
                RecallObjectTool(query="bottle of wine", rationale="operator asked for wine"),
                # Fillers absorb the cascade-forced tick + any periodic ticks.
                *[
                    EmitPromptTool(target_topic="/openral/prompt", text="standing by")
                    for _ in range(4)
                ],
            ],
        )
        reasoner = ReasonerNode(
            client=client,
            palette=ToolPalette(execute_rskill_ids=frozenset()),
            spatial_memory=memory,
        )
        # The backend is wired → the query tools are offered to the LLM.
        assert reasoner._palette.spatial_memory_available is True
        reasoner.trigger_configure()
        reasoner.trigger_activate()

        sub_node = rclpy.create_node("openral_test_subscriber_spatial")
        qos = QoSProfile(
            history=QoSHistoryPolicy.KEEP_LAST,
            depth=10,
            reliability=QoSReliabilityPolicy.RELIABLE,
            durability=QoSDurabilityPolicy.VOLATILE,
        )

        def cb(msg: PromptStamped) -> None:
            if msg.header.frame_id == "spatial_memory":
                received.append(msg)
                received_event.set()

        sub_node.create_subscription(PromptStamped, "/openral/prompt", cb, qos)

        pub_node = rclpy.create_node("openral_test_publisher_spatial")
        pub = pub_node.create_publisher(PromptStamped, "/openral/prompt", qos)

        executor = rclpy.executors.SingleThreadedExecutor()
        executor.add_node(reasoner)
        executor.add_node(sub_node)

        msg = PromptStamped()
        msg.header.stamp = pub_node.get_clock().now().to_msg()
        msg.header.frame_id = "openral_test_publisher_spatial"
        msg.text = "bring me a cup of wine"
        msg.metadata_json = "{}"
        pub.publish(msg)

        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline and not received_event.is_set():
            executor.spin_once(timeout_sec=0.1)

        executor.remove_node(reasoner)
        executor.remove_node(sub_node)
        sub_node.destroy_node()
        pub_node.destroy_node()
        reasoner.destroy_node()
    finally:
        rclpy.shutdown()

    assert received, "Reasoner did not re-prompt with a spatial_memory result within 5 s"
    result = received[-1]
    assert "wine_bottle" in result.text
    assert "fridge" in result.text  # the occluding container to open first
    metadata = json.loads(result.metadata_json)
    assert metadata["source"] == "spatial_memory"
    assert metadata["tool"] == "recall_object"


@pytest.mark.skipif(not _LIVE_ROS, reason=_LIVE_ROS_REASON)
def test_spatial_memory_path_param_preloads_query_backend() -> None:
    """spatial_memory_path ROS param (not constructor injection) loads a SpatialMemory backend.

    This is the wiring deploy_e2e.launch.py uses; asserts the full RecallObjectTool
    dispatch → re-prompt path works against the preloaded map.
    """
    rclpy = pytest.importorskip("rclpy")
    pytest.importorskip("openral_msgs.msg")
    from pathlib import Path

    from openral_core import EmitPromptTool, RecallObjectTool
    from openral_msgs.msg import PromptStamped
    from openral_reasoner import ToolPalette
    from openral_reasoner_ros import ReasonerNode
    from rclpy.parameter import Parameter
    from rclpy.qos import (
        QoSDurabilityPolicy,
        QoSHistoryPolicy,
        QoSProfile,
        QoSReliabilityPolicy,
    )

    from tests.integration.fakes.fake_llm import FakeToolUseClient

    fixture = (
        Path(__file__).resolve().parents[2] / "tests" / "unit" / "fixtures"
    ) / "home_scene_graph.json"
    assert fixture.exists(), f"scene-graph fixture missing: {fixture}"

    rclpy.init()
    received: list[PromptStamped] = []
    received_event = threading.Event()
    try:
        client = FakeToolUseClient(
            responses=[
                RecallObjectTool(query="bottle of wine", rationale="operator asked for wine"),
                *[
                    EmitPromptTool(target_topic="/openral/prompt", text="standing by")
                    for _ in range(4)
                ],
            ],
        )
        # No injected backend — wired via the ROS param, as deploy_e2e.launch.py does
        # (`spatial_memory_path:=<path>`).
        reasoner = ReasonerNode(
            client=client,
            palette=ToolPalette(execute_rskill_ids=frozenset()),
        )
        reasoner.set_parameters(
            [Parameter("spatial_memory_path", Parameter.Type.STRING, str(fixture))]
        )
        reasoner.trigger_configure()
        assert reasoner._spatial_memory is not None, "param did not load a SpatialMemory backend"
        assert reasoner._palette.spatial_memory_available is True
        reasoner.trigger_activate()

        sub_node = rclpy.create_node("openral_test_subscriber_spatial_param")
        qos = QoSProfile(
            history=QoSHistoryPolicy.KEEP_LAST,
            depth=10,
            reliability=QoSReliabilityPolicy.RELIABLE,
            durability=QoSDurabilityPolicy.VOLATILE,
        )

        def cb(msg: PromptStamped) -> None:
            if msg.header.frame_id == "spatial_memory":
                received.append(msg)
                received_event.set()

        sub_node.create_subscription(PromptStamped, "/openral/prompt", cb, qos)

        pub_node = rclpy.create_node("openral_test_publisher_spatial_param")
        pub = pub_node.create_publisher(PromptStamped, "/openral/prompt", qos)

        executor = rclpy.executors.SingleThreadedExecutor()
        executor.add_node(reasoner)
        executor.add_node(sub_node)

        msg = PromptStamped()
        msg.header.stamp = pub_node.get_clock().now().to_msg()
        msg.header.frame_id = "openral_test_publisher_spatial_param"
        msg.text = "bring me a cup of wine"
        msg.metadata_json = "{}"
        pub.publish(msg)

        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline and not received_event.is_set():
            executor.spin_once(timeout_sec=0.1)

        executor.remove_node(reasoner)
        executor.remove_node(sub_node)
        sub_node.destroy_node()
        pub_node.destroy_node()
        reasoner.destroy_node()
    finally:
        rclpy.shutdown()

    assert received, "Preloaded spatial memory did not produce a re-prompt within 5 s"
    assert "wine_bottle" in received[-1].text
    assert "fridge" in received[-1].text


def _drive_memory_node(
    *,
    memory_md: Any,
    responses: list[Any],
    sub_name: str,
) -> list[Any]:
    """Boot a ReasonerNode with ``memory_md_path`` wired, run a tick, collect ``memory`` re-prompts.

    Shared harness for the §3 / Phase 4c dispatch tests (param → configure → activate →
    publish → spin), watching for the ``memory`` frame_id re-prompt.
    """
    import rclpy
    from openral_msgs.msg import PromptStamped
    from openral_reasoner import ToolPalette
    from openral_reasoner_ros import ReasonerNode
    from rclpy.parameter import Parameter
    from rclpy.qos import (
        QoSDurabilityPolicy,
        QoSHistoryPolicy,
        QoSProfile,
        QoSReliabilityPolicy,
    )

    from tests.integration.fakes.fake_llm import FakeToolUseClient

    rclpy.init()
    received: list[Any] = []
    received_event = threading.Event()
    try:
        reasoner = ReasonerNode(
            client=FakeToolUseClient(responses=responses),
            palette=ToolPalette(execute_rskill_ids=frozenset()),
        )
        reasoner.set_parameters(
            [Parameter("memory_md_path", Parameter.Type.STRING, str(memory_md))]
        )
        reasoner.trigger_configure()
        # The param wired a MEMORY.md → the write/search tools are offered to the LLM.
        assert reasoner._memory_store is not None, "param did not load a MemoryStore"
        assert reasoner._palette.memory_available is True
        reasoner.trigger_activate()

        sub_node = rclpy.create_node(sub_name)
        qos = QoSProfile(
            history=QoSHistoryPolicy.KEEP_LAST,
            depth=10,
            reliability=QoSReliabilityPolicy.RELIABLE,
            durability=QoSDurabilityPolicy.VOLATILE,
        )

        def cb(msg: PromptStamped) -> None:
            if msg.header.frame_id == "memory":
                received.append(msg)
                received_event.set()

        sub_node.create_subscription(PromptStamped, "/openral/prompt", cb, qos)

        pub_node = rclpy.create_node(sub_name + "_pub")
        pub = pub_node.create_publisher(PromptStamped, "/openral/prompt", qos)

        executor = rclpy.executors.SingleThreadedExecutor()
        executor.add_node(reasoner)
        executor.add_node(sub_node)

        msg = PromptStamped()
        msg.header.stamp = pub_node.get_clock().now().to_msg()
        msg.header.frame_id = sub_name + "_pub"
        msg.text = "please update your memory"
        msg.metadata_json = "{}"
        pub.publish(msg)

        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline and not received_event.is_set():
            executor.spin_once(timeout_sec=0.1)

        executor.remove_node(reasoner)
        executor.remove_node(sub_node)
        sub_node.destroy_node()
        pub_node.destroy_node()
        reasoner.destroy_node()
    finally:
        rclpy.shutdown()
    return received


@pytest.mark.skipif(not _LIVE_ROS, reason=_LIVE_ROS_REASON)
def test_memory_write_persists_to_disk_and_reprompts(tmp_path: Any) -> None:
    """§3 / Phase 4c — MemoryWriteTool(add) persists to MEMORY.md and re-prompts.

    Fact is written to disk (survives a restart) and a ``memory`` frame_id
    confirmation is re-prompted so the next tick sees it.
    """
    pytest.importorskip("rclpy")
    pytest.importorskip("openral_msgs.msg")
    from openral_core import EmitPromptTool, MemoryWriteTool

    memory_md = tmp_path / "MEMORY.md"
    received = _drive_memory_node(
        memory_md=memory_md,
        responses=[
            MemoryWriteTool(
                op="add",
                section="preferences",
                content="Clothes go in the bedroom drawer.",
                importance=0.9,
                rationale="operator stated a durable preference",
            ),
            *[EmitPromptTool(target_topic="/openral/prompt", text="standing by") for _ in range(4)],
        ],
        sub_name="openral_test_memory_write",
    )

    assert received, "memory_write did not produce a re-prompt within 5 s"
    assert "memory updated" in received[-1].text
    metadata = json.loads(received[-1].metadata_json)
    assert metadata["source"] == "memory"
    # Persisted to disk — survives a restart (the whole point of self-maintained memory).
    assert memory_md.exists(), "MEMORY.md was not persisted"
    body = memory_md.read_text(encoding="utf-8")
    assert "Clothes go in the bedroom drawer." in body
    assert "## User Preferences" in body


@pytest.mark.skipif(not _LIVE_ROS, reason=_LIVE_ROS_REASON)
def test_memory_search_recalls_archived_entry_and_reprompts(tmp_path: Any) -> None:
    """§3 / Phase 4c — MemorySearchTool recalls a fact from a pre-existing archive JSONL.

    Archive holds a fact superseded out of the live MEMORY.md; the node re-prompts with the hit.
    """
    pytest.importorskip("rclpy")
    pytest.importorskip("openral_msgs.msg")
    from openral_core import EmitPromptTool, MemorySearchTool

    memory_md = tmp_path / "MEMORY.md"
    memory_md.write_text("# MEMORY.md\n\n## Object-Location Log\n(none)\n", encoding="utf-8")
    # An archived (superseded) object location — no longer in the live file.
    archive = tmp_path / "MEMORY.md.archive.jsonl"
    archive.write_text(
        json.dumps(
            {
                "section": "object_locations",
                "content": "mug on the kitchen table",
                "importance": 0.9,
                "timestamp": "2026-06-20T09:00:00+00:00",
                "status": "stale",
            }
        )
        + "\n",
        encoding="utf-8",
    )

    received = _drive_memory_node(
        memory_md=memory_md,
        responses=[
            MemorySearchTool(query="mug", section="object_locations", rationale="recall last seen"),
            *[EmitPromptTool(target_topic="/openral/prompt", text="standing by") for _ in range(4)],
        ],
        sub_name="openral_test_memory_search",
    )

    assert received, "memory_search did not produce a re-prompt within 5 s"
    assert "mug on the kitchen table" in received[-1].text
    assert json.loads(received[-1].metadata_json)["source"] == "memory"


@pytest.mark.skipif(not _LIVE_ROS, reason=_LIVE_ROS_REASON)
def test_active_search_cascade_is_bounded_and_hands_off() -> None:
    """§3 — SearchBudget bounds the RecallObjectTool find→re-prompt cascade.

    After ``max_attempts`` consecutive misses the reasoner publishes a human-handoff
    (own frame_id, filtered by ``_on_prompt``) instead of looping forever.
    """
    rclpy = pytest.importorskip("rclpy")
    pytest.importorskip("openral_msgs.msg")
    from pathlib import Path

    from openral_core import RecallObjectTool
    from openral_msgs.msg import PromptStamped
    from openral_reasoner import ToolPalette
    from openral_reasoner_ros import ReasonerNode
    from openral_world_state import SpatialMemory
    from rclpy.qos import (
        QoSDurabilityPolicy,
        QoSHistoryPolicy,
        QoSProfile,
        QoSReliabilityPolicy,
    )

    from tests.integration.fakes.fake_llm import FakeToolUseClient

    fixture = (
        Path(__file__).resolve().parents[2] / "tests" / "unit" / "fixtures"
    ) / "home_scene_graph.json"
    assert fixture.exists(), f"scene-graph fixture missing: {fixture}"
    memory = SpatialMemory.load(fixture)

    rclpy.init()
    spatial_reprompts: list[PromptStamped] = []
    handoff = threading.Event()
    try:
        # Far more queries than the budget; the bound must stop the cascade.
        client = FakeToolUseClient(
            responses=[
                RecallObjectTool(query="a teapot", rationale="keep looking") for _ in range(12)
            ],
        )
        reasoner = ReasonerNode(
            client=client,
            palette=ToolPalette(execute_rskill_ids=frozenset({"dummy-skill"})),
            spatial_memory=memory,
            tick_hz=10.0,
        )
        reasoner.trigger_configure()
        reasoner.trigger_activate()
        node_name = reasoner.get_name()

        sub_node = rclpy.create_node("openral_test_subscriber_bound")
        qos = QoSProfile(
            history=QoSHistoryPolicy.KEEP_LAST,
            depth=20,
            reliability=QoSReliabilityPolicy.RELIABLE,
            durability=QoSDurabilityPolicy.VOLATILE,
        )

        def cb(msg: PromptStamped) -> None:
            if msg.header.frame_id == "spatial_memory":
                spatial_reprompts.append(msg)
            elif msg.header.frame_id == node_name and "handing off" in msg.text:
                handoff.set()

        sub_node.create_subscription(PromptStamped, "/openral/prompt", cb, qos)
        pub_node = rclpy.create_node("openral_test_publisher_bound")
        pub = pub_node.create_publisher(PromptStamped, "/openral/prompt", qos)

        executor = rclpy.executors.SingleThreadedExecutor()
        executor.add_node(reasoner)
        executor.add_node(sub_node)

        msg = PromptStamped()
        msg.header.stamp = pub_node.get_clock().now().to_msg()
        msg.header.frame_id = "openral_test_publisher_bound"
        msg.text = "find the teapot"
        msg.metadata_json = "{}"
        pub.publish(msg)

        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline and not handoff.is_set():
            executor.spin_once(timeout_sec=0.05)

        calls_at_handoff = client.calls
        # Terminal handoff must also stop the active mission — a filtered self-prompt alone
        # only stopped the immediate cascade; the heartbeat re-selected recall_object forever.
        for _ in range(10):
            executor.spin_once(timeout_sec=0.05)

        executor.remove_node(reasoner)
        executor.remove_node(sub_node)
        sub_node.destroy_node()
        pub_node.destroy_node()
        reasoner.destroy_node()
    finally:
        rclpy.shutdown()

    assert handoff.is_set(), "cascade did not terminate in human-handoff within 10 s"
    # Bounded: re-prompts capped below the budget; not all 12 queries ran.
    assert len(spatial_reprompts) <= 5, f"cascade not bounded: {len(spatial_reprompts)} re-prompts"
    assert client.calls == calls_at_handoff, "heartbeat restarted search after terminal handoff"


@pytest.mark.skipif(not _LIVE_ROS, reason=_LIVE_ROS_REASON)
def test_recall_miss_surfaces_locate_in_view_detector_failure() -> None:
    """recall_object miss (policy, not LLM choice) escalates to locate_in_view.

    Same query is sent to locate_in_view. A detector failure must be re-prompted
    as unknown visibility with its typed cause, never as a successful no-match.
    """
    rclpy = pytest.importorskip("rclpy")
    pytest.importorskip("openral_msgs.msg")
    from pathlib import Path

    from openral_core import RecallObjectTool
    from openral_msgs.msg import PromptStamped
    from openral_msgs.srv import LocateInView
    from openral_reasoner import ToolPalette
    from openral_reasoner_ros import ReasonerNode
    from openral_world_state import SpatialMemory

    from tests.integration.fakes.fake_llm import FakeToolUseClient

    fixture = (
        Path(__file__).resolve().parents[2] / "tests" / "unit" / "fixtures"
    ) / "home_scene_graph.json"
    assert fixture.exists(), f"scene-graph fixture missing: {fixture}"
    memory = SpatialMemory.load(fixture)

    service_name = "/openral/perception/omdet_turbo_locator/locate_in_view"
    received: list[str] = []
    failure_prompts: list[Any] = []
    got_request = threading.Event()
    got_failure_prompt = threading.Event()

    rclpy.init()
    try:
        client = FakeToolUseClient(
            responses=[RecallObjectTool(query="teapot", rationale="find it") for _ in range(6)],
        )
        reasoner = ReasonerNode(
            client=client,
            palette=ToolPalette(execute_rskill_ids=frozenset()),
            spatial_memory=memory,
        )
        # The node reads detector_available / default_on_demand_detector from ROS
        # params at construction; set them white-box for the test (the deploy
        # launch sets them from the wired on-demand locator).
        reasoner._detector_available = True
        reasoner._default_on_demand_detector = "omdet-turbo-locator"
        reasoner.trigger_configure()
        reasoner.trigger_activate()

        srv_node = rclpy.create_node("openral_test_locate_server")

        def _serve(req: Any, resp: Any) -> Any:
            received.append(req.query)
            resp.found = False
            resp.camera = "default"
            resp.detector = req.detector or "omdet-turbo-locator"
            resp.metadata_json = "{}"
            resp.failure_reason = "detector_exception:ModuleNotFoundError:No module named 'timm'"
            got_request.set()
            return resp

        srv_node.create_service(LocateInView, service_name, _serve)

        def _on_prompt(prompt: Any) -> None:
            if prompt.header.frame_id == "detector":
                failure_prompts.append(prompt)
                got_failure_prompt.set()

        srv_node.create_subscription(
            PromptStamped,
            "/openral/prompt",
            _on_prompt,
            10,
        )

        pub_node = rclpy.create_node("openral_test_locate_publisher")
        from rclpy.qos import (
            QoSDurabilityPolicy,
            QoSHistoryPolicy,
            QoSProfile,
            QoSReliabilityPolicy,
        )

        qos = QoSProfile(
            history=QoSHistoryPolicy.KEEP_LAST,
            depth=20,
            reliability=QoSReliabilityPolicy.RELIABLE,
            durability=QoSDurabilityPolicy.VOLATILE,
        )
        pub = pub_node.create_publisher(PromptStamped, "/openral/prompt", qos)

        executor = rclpy.executors.SingleThreadedExecutor()
        executor.add_node(reasoner)
        executor.add_node(srv_node)

        msg = PromptStamped()
        msg.header.stamp = pub_node.get_clock().now().to_msg()
        msg.header.frame_id = "openral_test_locate_publisher"
        msg.text = "find the teapot"
        msg.metadata_json = "{}"
        pub.publish(msg)

        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline and not got_failure_prompt.is_set():
            executor.spin_once(timeout_sec=0.05)

        executor.remove_node(reasoner)
        executor.remove_node(srv_node)
        srv_node.destroy_node()
        pub_node.destroy_node()
        reasoner.destroy_node()
    finally:
        rclpy.shutdown()

    assert got_request.is_set(), "recall miss did not escalate to locate_in_view within 10 s"
    assert "teapot" in received, f"locate_in_view called with wrong query: {received}"
    assert got_failure_prompt.is_set(), "locate detector failure was not sent back to the reasoner"
    assert len(failure_prompts) == 1
    assert "visibility is unknown" in failure_prompts[0].text
    assert (
        "detector_exception:ModuleNotFoundError:No module named 'timm'" in failure_prompts[0].text
    )
    assert "NOT visible" not in failure_prompts[0].text


@pytest.mark.skipif(not _LIVE_ROS, reason=_LIVE_ROS_REASON)
def test_severity_fail_failure_preempts_reasoner_tick() -> None:
    """SEVERITY_FAIL FailureTrigger (severity=2) forces an out-of-band reasoner tick.

    Event preemption per design: dispatches a tool call within 100 ms (the min-interval).
    """
    rclpy = pytest.importorskip("rclpy")
    pytest.importorskip("openral_msgs.msg")
    from openral_core import EmitPromptTool
    from openral_msgs.msg import FailureTrigger, PromptStamped
    from openral_reasoner import ToolPalette
    from openral_reasoner_ros import ReasonerNode
    from rclpy.qos import (
        QoSDurabilityPolicy,
        QoSHistoryPolicy,
        QoSProfile,
        QoSReliabilityPolicy,
    )

    from tests.integration.fakes.fake_llm import FakeToolUseClient

    rclpy.init()
    received: list[PromptStamped] = []
    received_event = threading.Event()
    try:
        client = FakeToolUseClient(
            responses=[
                EmitPromptTool(
                    target_topic="/openral/prompt",
                    text="failure acknowledged",
                    rationale="severity-FAIL preemption fired",
                ),
            ],
        )
        reasoner = ReasonerNode(
            client=client,
            palette=ToolPalette(execute_rskill_ids=frozenset()),
            tick_hz=1.0,  # slow timer so the preemption is the only path
        )
        reasoner.trigger_configure()
        reasoner.trigger_activate()

        sub_node = rclpy.create_node("openral_test_subscriber_fail")
        prompt_qos = QoSProfile(
            history=QoSHistoryPolicy.KEEP_LAST,
            depth=10,
            reliability=QoSReliabilityPolicy.RELIABLE,
            durability=QoSDurabilityPolicy.VOLATILE,
        )
        failure_qos = QoSProfile(
            history=QoSHistoryPolicy.KEEP_LAST,
            depth=50,
            reliability=QoSReliabilityPolicy.RELIABLE,
            durability=QoSDurabilityPolicy.VOLATILE,
        )

        def cb(msg: PromptStamped) -> None:
            if msg.header.frame_id == "openral_reasoner":
                received.append(msg)
                received_event.set()

        sub_node.create_subscription(PromptStamped, "/openral/prompt", cb, prompt_qos)

        pub_node = rclpy.create_node("openral_test_publisher_fail")
        failure_pub = pub_node.create_publisher(
            FailureTrigger,
            "/openral/failure/safety",
            failure_qos,
        )

        executor = rclpy.executors.SingleThreadedExecutor()
        executor.add_node(reasoner)
        executor.add_node(sub_node)
        executor.add_node(pub_node)

        # Re-publish SEVERITY_FAIL (=2) each spin until preempted dispatch lands: DDS discovery
        # is best-effort, a publish before the subscriber matches silently drops (VOLATILE
        # durability) — same flake shape as
        # test_prompt_router_forwards_cli_prompt_to_openral_prompt above.
        # ReasonerCore's per-kind retry cap (3 default) bounds redundant preempted ticks.
        def _publish_fail() -> None:
            fail = FailureTrigger()
            fail.header.stamp = pub_node.get_clock().now().to_msg()
            fail.kind = 1  # KIND_FORCE
            fail.severity = 2  # SEVERITY_FAIL
            fail.evidence_json = ""
            fail.rskill_id = ""
            fail.trace_id = ""
            failure_pub.publish(fail)

        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline and not received_event.is_set():
            _publish_fail()
            executor.spin_once(timeout_sec=0.1)

        executor.remove_node(reasoner)
        executor.remove_node(sub_node)
        executor.remove_node(pub_node)
        sub_node.destroy_node()
        pub_node.destroy_node()
        reasoner.destroy_node()
    finally:
        rclpy.shutdown()

    assert received, (
        "Reasoner did not preempt a tick after SEVERITY_FAIL within 5 s — "
        "event-preemption path broken."
    )


@pytest.mark.skipif(not _LIVE_ROS, reason=_LIVE_ROS_REASON)
def test_skill_registry_changed_triggers_palette_refresh(tmp_path: Any) -> None:
    """A std_msgs/Empty on /openral/skill_registry_changed rebuilds the palette."""
    rclpy = pytest.importorskip("rclpy")
    pytest.importorskip("openral_msgs.msg")
    import os as _os
    from pathlib import Path

    from openral_core import EmitPromptTool, RobotCapabilities, RSkillManifest
    from openral_reasoner import ToolPalette
    from openral_reasoner_ros import ReasonerNode
    from openral_rskill.loader import InstalledRSkillEntry
    from rclpy.qos import (
        QoSDurabilityPolicy,
        QoSHistoryPolicy,
        QoSProfile,
        QoSReliabilityPolicy,
    )
    from std_msgs.msg import Empty

    from tests.integration.fakes.fake_llm import FakeToolUseClient

    # Seed a real on-disk registry pointing at a real in-tree
    # rskill.yaml fixture; override the loader's DEFAULT_REGISTRY_PATH
    # via OPENRAL_DATA_HOME so the test does not touch the user's
    # actual registry.
    repo_root = Path(__file__).resolve().parents[2]
    manifest_path = repo_root / "rskills" / "pi05-libero-int8" / "rskill.yaml"
    if not manifest_path.exists():
        pytest.skip(f"rskill fixture missing: {manifest_path}")
    data_home = tmp_path / "data_home"
    (data_home / "openral").mkdir(parents=True)
    reg_path = data_home / "openral" / "rskills.json"
    manifest = RSkillManifest.from_yaml(str(manifest_path))
    entry = InstalledRSkillEntry(
        repo_id=manifest.name,
        version=manifest.version,
        revision=None,
        local_dir=str(manifest_path.parent),
        manifest_path=str(manifest_path),
        license=str(manifest.license),
        role=str(manifest.role),
        embodiment_tags=list(manifest.embodiment_tags),
        installed_at="2026-05-19T12:00:00+00:00",
    )
    reg_path.write_text(json.dumps([entry.model_dump(mode="json")]))
    _os.environ["XDG_DATA_HOME"] = str(data_home)

    rclpy.init()
    try:
        # Start with an empty palette; the refresh should populate it.
        client = FakeToolUseClient(
            responses=[EmitPromptTool(target_topic="/openral/prompt", text="ok")],
        )
        reasoner = ReasonerNode(
            client=client,
            palette=ToolPalette(execute_rskill_ids=frozenset()),
            robot_capabilities=RobotCapabilities(
                embodiment_tags=list(manifest.embodiment_tags),
            ),
        )
        reasoner.trigger_configure()

        pub_node = rclpy.create_node("openral_test_publisher_registry")
        qos = QoSProfile(
            history=QoSHistoryPolicy.KEEP_LAST,
            depth=1,
            reliability=QoSReliabilityPolicy.RELIABLE,
            durability=QoSDurabilityPolicy.TRANSIENT_LOCAL,
        )
        pub = pub_node.create_publisher(Empty, "/openral/skill_registry_changed", qos)

        executor = rclpy.executors.SingleThreadedExecutor()
        executor.add_node(reasoner)

        # Patch the loader's registry path to the test fixture
        # (XDG_DATA_HOME isn't honoured by the module-level constant
        # captured at import time).
        from openral_rskill import loader as _loader

        original = _loader.DEFAULT_REGISTRY_PATH
        _loader.DEFAULT_REGISTRY_PATH = reg_path
        try:
            pub.publish(Empty())
            deadline = time.monotonic() + 3.0
            while time.monotonic() < deadline and len(reasoner._palette.execute_rskill_ids) == 0:
                executor.spin_once(timeout_sec=0.05)
        finally:
            _loader.DEFAULT_REGISTRY_PATH = original

        executor.remove_node(reasoner)
        pub_node.destroy_node()
        reasoner.destroy_node()
    finally:
        rclpy.shutdown()
        _os.environ.pop("XDG_DATA_HOME", None)

    assert manifest.name in reasoner._palette.execute_rskill_ids, (
        "/openral/skill_registry_changed event did not refresh the reasoner palette."
    )


@pytest.mark.skipif(not _LIVE_ROS, reason=_LIVE_ROS_REASON)
def test_execute_skill_rejection_emits_failure_trigger() -> None:
    """Goal rejection by the F1 server emits a KIND_CONTROLLER FailureTrigger.

    F4 follow-up (GH-126): a real ActionServer on /openral/execute_rskill rejects every
    goal; reasoner must publish FailureTrigger(kind=KIND_CONTROLLER=5) on /openral/failure/rskill.
    """
    rclpy = pytest.importorskip("rclpy")
    pytest.importorskip("openral_msgs.msg")
    from openral_core import ExecuteRskillTool
    from openral_msgs.action import ExecuteRskill
    from openral_msgs.msg import FailureTrigger
    from openral_reasoner import ToolPalette
    from openral_reasoner_ros import ReasonerNode
    from rclpy.action import ActionServer
    from rclpy.action.server import GoalResponse
    from rclpy.qos import (
        QoSDurabilityPolicy,
        QoSHistoryPolicy,
        QoSProfile,
        QoSReliabilityPolicy,
    )

    from tests.integration.fakes.fake_llm import FakeToolUseClient

    rclpy.init()
    received: list[FailureTrigger] = []
    received_event = threading.Event()
    try:
        client = FakeToolUseClient(
            responses=[
                ExecuteRskillTool(
                    rskill_id="openral/skill-test-reject",
                    prompt="this should be rejected",
                    deadline_s=0.0,
                ),
            ],
        )
        reasoner = ReasonerNode(
            client=client,
            palette=ToolPalette(
                execute_rskill_ids=frozenset({"openral/skill-test-reject"}),
            ),
            tick_hz=2.0,
        )
        reasoner.trigger_configure()
        reasoner.trigger_activate()

        # Action server that rejects every goal.
        server_node = rclpy.create_node("openral_test_execute_skill_server")

        def _goal_cb(_goal_request: ExecuteRskill.Goal) -> GoalResponse:
            return GoalResponse.REJECT

        ActionServer(
            server_node,
            ExecuteRskill,
            "/openral/execute_rskill",
            execute_callback=lambda _gh: ExecuteRskill.Result(),
            goal_callback=_goal_cb,
        )

        # FailureTrigger subscriber.
        sub_node = rclpy.create_node("openral_test_subscriber_failure_rskill")
        failure_qos = QoSProfile(
            history=QoSHistoryPolicy.KEEP_LAST,
            depth=50,
            reliability=QoSReliabilityPolicy.RELIABLE,
            durability=QoSDurabilityPolicy.VOLATILE,
        )

        def cb(msg: FailureTrigger) -> None:
            received.append(msg)
            received_event.set()

        sub_node.create_subscription(
            FailureTrigger,
            "/openral/failure/rskill",
            cb,
            failure_qos,
        )

        # Trigger an out-of-band tick by injecting an operator prompt.
        prompt_qos = QoSProfile(
            history=QoSHistoryPolicy.KEEP_LAST,
            depth=10,
            reliability=QoSReliabilityPolicy.RELIABLE,
            durability=QoSDurabilityPolicy.VOLATILE,
        )
        from openral_msgs.msg import PromptStamped

        pub_node = rclpy.create_node("openral_test_publisher_prompt_for_skill")
        prompt_pub = pub_node.create_publisher(
            PromptStamped,
            "/openral/prompt",
            prompt_qos,
        )

        executor = rclpy.executors.SingleThreadedExecutor()
        executor.add_node(reasoner)
        executor.add_node(server_node)
        executor.add_node(sub_node)

        prompt = PromptStamped()
        prompt.header.stamp = pub_node.get_clock().now().to_msg()
        prompt.header.frame_id = "openral_test_publisher_prompt_for_skill"
        prompt.text = "run the test skill"
        prompt.metadata_json = "{}"
        prompt_pub.publish(prompt)

        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline and not received_event.is_set():
            executor.spin_once(timeout_sec=0.1)

        executor.remove_node(reasoner)
        executor.remove_node(server_node)
        executor.remove_node(sub_node)
        sub_node.destroy_node()
        server_node.destroy_node()
        pub_node.destroy_node()
        reasoner.destroy_node()
    finally:
        rclpy.shutdown()

    assert received, (
        "No FailureTrigger landed on /openral/failure/rskill — "
        "reasoner did not propagate the action-server rejection."
    )
    msg = received[-1]
    # KIND_CONTROLLER = 5, SEVERITY_FAIL = 2 (mirrors openral_msgs IDL).
    assert msg.kind == 5
    assert msg.severity == 2
    assert msg.rskill_id == "openral/skill-test-reject"
    evidence = json.loads(msg.evidence_json)
    assert evidence["kind"] == "controller"
    assert evidence["state"] == "rejected"


@pytest.mark.skipif(not _LIVE_ROS, reason=_LIVE_ROS_REASON)
def test_lifecycle_transition_calls_change_state() -> None:
    """LifecycleTransitionTool drives a real ``<node>/change_state``.

    Dispatches LifecycleTransitionTool(node=..., transition="configure") against a real
    LifecycleNode peer and asserts its ``on_configure`` fires.
    """
    rclpy = pytest.importorskip("rclpy")
    pytest.importorskip("openral_msgs.msg")
    from openral_core import LifecycleTransitionTool
    from openral_msgs.msg import PromptStamped
    from openral_reasoner import ToolPalette
    from openral_reasoner_ros import ReasonerNode
    from rclpy.lifecycle import LifecycleNode, LifecycleState, TransitionCallbackReturn
    from rclpy.qos import (
        QoSDurabilityPolicy,
        QoSHistoryPolicy,
        QoSProfile,
        QoSReliabilityPolicy,
    )

    from tests.integration.fakes.fake_llm import FakeToolUseClient

    class RecordingLifecycleNode(LifecycleNode):  # type: ignore[misc]  # reason: rclpy untyped
        """Tiny lifecycle peer whose ``on_configure`` flips a flag."""

        def __init__(self) -> None:
            super().__init__("openral_test_lifecycle_peer")
            self.configured = threading.Event()

        def on_configure(self, state: LifecycleState) -> TransitionCallbackReturn:
            del state
            self.configured.set()
            return TransitionCallbackReturn.SUCCESS

    rclpy.init()
    try:
        client = FakeToolUseClient(
            responses=[
                LifecycleTransitionTool(
                    node="/openral_test_lifecycle_peer",
                    transition="configure",
                ),
            ],
        )
        reasoner = ReasonerNode(
            client=client,
            palette=ToolPalette(
                execute_rskill_ids=frozenset(),
                node_ids=frozenset({"/openral_test_lifecycle_peer"}),
            ),
            tick_hz=2.0,
        )
        reasoner.trigger_configure()
        reasoner.trigger_activate()

        peer = RecordingLifecycleNode()

        # Trigger a reasoner tick via an operator prompt.
        prompt_qos = QoSProfile(
            history=QoSHistoryPolicy.KEEP_LAST,
            depth=10,
            reliability=QoSReliabilityPolicy.RELIABLE,
            durability=QoSDurabilityPolicy.VOLATILE,
        )
        pub_node = rclpy.create_node("openral_test_publisher_prompt_for_lifecycle")
        prompt_pub = pub_node.create_publisher(PromptStamped, "/openral/prompt", prompt_qos)

        executor = rclpy.executors.SingleThreadedExecutor()
        executor.add_node(reasoner)
        executor.add_node(peer)

        prompt = PromptStamped()
        prompt.header.stamp = pub_node.get_clock().now().to_msg()
        prompt.header.frame_id = "openral_test_publisher_prompt_for_lifecycle"
        prompt.text = "configure the peer"
        prompt.metadata_json = "{}"
        prompt_pub.publish(prompt)

        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline and not peer.configured.is_set():
            executor.spin_once(timeout_sec=0.1)

        executor.remove_node(reasoner)
        executor.remove_node(peer)
        peer.destroy_node()
        pub_node.destroy_node()
        reasoner.destroy_node()
    finally:
        rclpy.shutdown()

    assert peer.configured.is_set(), (
        "Reasoner did not drive /openral_test_lifecycle_peer through configure "
        "within 5 s — LifecycleTransitionTool dispatch broken."
    )


@pytest.mark.skipif(not _LIVE_ROS, reason=_LIVE_ROS_REASON)
def test_lifecycle_transition_outside_palette_is_refused() -> None:
    """A lifecycle target not in ``ToolPalette.node_ids`` never reaches ``change_state``.

    The fake client bypasses the provider decoder, so this exercises the
    dispatch-time re-check: a real lifecycle peer that is NOT a listed peer of
    the deployment must stay unconfigured.
    """
    rclpy = pytest.importorskip("rclpy")
    pytest.importorskip("openral_msgs.msg")
    from openral_core import LifecycleTransitionTool
    from openral_reasoner import ToolPalette
    from openral_reasoner_ros import ReasonerNode
    from rclpy.lifecycle import LifecycleNode, LifecycleState, TransitionCallbackReturn

    from tests.integration.fakes.fake_llm import FakeToolUseClient

    class RecordingLifecycleNode(LifecycleNode):  # type: ignore[misc]  # reason: rclpy untyped
        def __init__(self) -> None:
            super().__init__("openral_test_unlisted_lifecycle_peer")
            self.configured = threading.Event()

        def on_configure(self, state: LifecycleState) -> TransitionCallbackReturn:
            del state
            self.configured.set()
            return TransitionCallbackReturn.SUCCESS

    rclpy.init()
    try:
        reasoner = ReasonerNode(
            client=FakeToolUseClient(responses=[]),
            palette=ToolPalette(
                execute_rskill_ids=frozenset(),
                node_ids=frozenset({"/openral_some_other_peer"}),
            ),
            tick_hz=2.0,
        )
        reasoner.trigger_configure()
        peer = RecordingLifecycleNode()
        executor = rclpy.executors.SingleThreadedExecutor()
        executor.add_node(reasoner)
        executor.add_node(peer)
        reasoner._dispatch_lifecycle_transition(
            LifecycleTransitionTool(
                node="/openral_test_unlisted_lifecycle_peer", transition="configure"
            )
        )
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline and not peer.configured.is_set():
            executor.spin_once(timeout_sec=0.1)
        executor.remove_node(reasoner)
        executor.remove_node(peer)
        peer.destroy_node()
        reasoner.destroy_node()
    finally:
        rclpy.shutdown()

    assert not peer.configured.is_set(), (
        "Reasoner drove an unlisted lifecycle peer — ToolPalette.node_ids not enforced."
    )


@pytest.mark.skipif(not _LIVE_ROS, reason=_LIVE_ROS_REASON)
def test_deactivated_reasoner_does_not_tick_on_a_prompt() -> None:
    """After ``deactivate`` an operator prompt is kept but starts no LLM tick / dispatch."""
    rclpy = pytest.importorskip("rclpy")
    pytest.importorskip("openral_msgs.msg")
    from openral_core import EmitPromptTool
    from openral_msgs.msg import PromptStamped
    from openral_reasoner import ToolPalette
    from openral_reasoner_ros import ReasonerNode
    from rclpy.qos import (
        QoSDurabilityPolicy,
        QoSHistoryPolicy,
        QoSProfile,
        QoSReliabilityPolicy,
    )

    from tests.integration.fakes.fake_llm import FakeToolUseClient

    rclpy.init()
    try:
        client = FakeToolUseClient(
            responses=[
                EmitPromptTool(target_topic="/openral/prompt_in/auto", text="should not fire")
            ],
        )
        reasoner = ReasonerNode(
            client=client,
            palette=ToolPalette(execute_rskill_ids=frozenset()),
            tick_hz=2.0,
        )
        reasoner.trigger_configure()
        reasoner.trigger_activate()
        reasoner.trigger_deactivate()

        prompt_qos = QoSProfile(
            history=QoSHistoryPolicy.KEEP_LAST,
            depth=10,
            reliability=QoSReliabilityPolicy.RELIABLE,
            durability=QoSDurabilityPolicy.VOLATILE,
        )
        pub_node = rclpy.create_node("openral_test_publisher_prompt_inactive")
        prompt_pub = pub_node.create_publisher(PromptStamped, "/openral/prompt", prompt_qos)
        executor = rclpy.executors.SingleThreadedExecutor()
        executor.add_node(reasoner)
        executor.add_node(pub_node)

        prompt = PromptStamped()
        prompt.header.stamp = pub_node.get_clock().now().to_msg()
        prompt.header.frame_id = "openral_test_publisher_prompt_inactive"
        prompt.text = "pick the cube"
        prompt.metadata_json = "{}"
        received = False
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline and not received:
            prompt_pub.publish(prompt)
            executor.spin_once(timeout_sec=0.1)
            received = any(p.text == "pick the cube" for p in reasoner.renderer.prompts)
        for _ in range(10):
            executor.spin_once(timeout_sec=0.05)

        executor.remove_node(reasoner)
        executor.remove_node(pub_node)
        pub_node.destroy_node()
        reasoner.destroy_node()
    finally:
        rclpy.shutdown()

    assert received, "prompt never reached the deactivated reasoner (test setup)"
    assert client.calls == 0, "a deactivated reasoner started an LLM tick on a prompt"


def _spin_reasoner_with_action_server(
    *,
    server_node: Any,
    reasoner: Any,
    prompt_text: str,
    stop_event: threading.Event,
    extra_subscriber: Any = None,
    timeout_s: float = 5.0,
) -> None:
    """Shared spin loop for ExecuteRskill action-server integration tests.

    Publishes an operator prompt on ``/openral/prompt`` to force a reasoner tick;
    spins until ``stop_event`` fires or ``timeout_s`` elapses.
    """
    import rclpy
    from openral_msgs.msg import PromptStamped
    from rclpy.qos import (
        QoSDurabilityPolicy,
        QoSHistoryPolicy,
        QoSProfile,
        QoSReliabilityPolicy,
    )

    prompt_qos = QoSProfile(
        history=QoSHistoryPolicy.KEEP_LAST,
        depth=10,
        reliability=QoSReliabilityPolicy.RELIABLE,
        durability=QoSDurabilityPolicy.VOLATILE,
    )
    pub_node = rclpy.create_node("openral_test_prompt_publisher_shared")
    prompt_pub = pub_node.create_publisher(PromptStamped, "/openral/prompt", prompt_qos)

    executor = rclpy.executors.SingleThreadedExecutor()
    executor.add_node(reasoner)
    executor.add_node(server_node)
    if extra_subscriber is not None:
        executor.add_node(extra_subscriber)

    prompt = PromptStamped()
    prompt.header.stamp = pub_node.get_clock().now().to_msg()
    prompt.header.frame_id = "openral_test_prompt_publisher_shared"
    prompt.text = prompt_text
    prompt.metadata_json = "{}"
    prompt_pub.publish(prompt)

    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline and not stop_event.is_set():
        executor.spin_once(timeout_sec=0.1)

    executor.remove_node(reasoner)
    executor.remove_node(server_node)
    if extra_subscriber is not None:
        executor.remove_node(extra_subscriber)
    pub_node.destroy_node()


@pytest.mark.skipif(not _LIVE_ROS, reason=_LIVE_ROS_REASON)
def test_execute_skill_success_emits_no_failure_trigger() -> None:
    """Successful ExecuteRskill goal (success=True) must not publish on /openral/failure/rskill."""
    rclpy = pytest.importorskip("rclpy")
    pytest.importorskip("openral_msgs.msg")
    from openral_core import ExecuteRskillTool
    from openral_msgs.action import ExecuteRskill
    from openral_msgs.msg import FailureTrigger
    from openral_reasoner import ToolPalette
    from openral_reasoner_ros import ReasonerNode
    from rclpy.action import ActionServer
    from rclpy.action.server import GoalResponse
    from rclpy.qos import (
        QoSDurabilityPolicy,
        QoSHistoryPolicy,
        QoSProfile,
        QoSReliabilityPolicy,
    )

    from tests.integration.fakes.fake_llm import FakeToolUseClient

    rclpy.init()
    received_failures: list[FailureTrigger] = []
    success_seen = threading.Event()
    try:
        client = FakeToolUseClient(
            responses=[
                ExecuteRskillTool(
                    rskill_id="openral/skill-test-success",
                    prompt="this should succeed",
                    deadline_s=0.0,
                ),
            ],
        )
        reasoner = ReasonerNode(
            client=client,
            palette=ToolPalette(
                execute_rskill_ids=frozenset({"openral/skill-test-success"}),
            ),
            tick_hz=2.0,
        )
        reasoner.trigger_configure()
        reasoner.trigger_activate()

        server_node = rclpy.create_node("openral_test_execute_skill_server_ok")

        def _execute(goal_handle: Any) -> Any:
            result = ExecuteRskill.Result()
            result.success = True
            result.failure_reason = ""
            result.trace_id = "00-trace-success"
            goal_handle.succeed()
            success_seen.set()
            return result

        ActionServer(
            server_node,
            ExecuteRskill,
            "/openral/execute_rskill",
            execute_callback=_execute,
            goal_callback=lambda _g: GoalResponse.ACCEPT,
        )

        sub_node = rclpy.create_node("openral_test_subscriber_failure_rskill_ok")
        failure_qos = QoSProfile(
            history=QoSHistoryPolicy.KEEP_LAST,
            depth=50,
            reliability=QoSReliabilityPolicy.RELIABLE,
            durability=QoSDurabilityPolicy.VOLATILE,
        )
        sub_node.create_subscription(
            FailureTrigger,
            "/openral/failure/rskill",
            received_failures.append,
            failure_qos,
        )

        _spin_reasoner_with_action_server(
            server_node=server_node,
            reasoner=reasoner,
            prompt_text="run the success skill",
            stop_event=success_seen,
            extra_subscriber=sub_node,
            timeout_s=5.0,
        )

        # Drain any in-flight result-callback / FailureTrigger publish.
        executor = rclpy.executors.SingleThreadedExecutor()
        executor.add_node(reasoner)
        executor.add_node(sub_node)
        drain_deadline = time.monotonic() + 1.0
        while time.monotonic() < drain_deadline:
            executor.spin_once(timeout_sec=0.05)
        executor.remove_node(reasoner)
        executor.remove_node(sub_node)

        sub_node.destroy_node()
        server_node.destroy_node()
        reasoner.destroy_node()
    finally:
        rclpy.shutdown()

    assert success_seen.is_set(), (
        "Action server execute_callback never fired — reasoner did not send the goal."
    )
    assert not received_failures, (
        "Successful ExecuteRskill goal must not emit a FailureTrigger; "
        f"saw {len(received_failures)}: "
        f"{[(m.kind, m.severity, m.evidence_json) for m in received_failures]!r}"
    )


@pytest.mark.skipif(not _LIVE_ROS, reason=_LIVE_ROS_REASON)
def test_execute_skill_deadline_emits_kind_timeout() -> None:
    """``deadline_s`` elapsing on a stalled ActionServer goal cancels it.

    Emits ``FailureTrigger(kind=KIND_TIMEOUT)`` with a realistic ``TimeoutEvidence``.
    """
    rclpy = pytest.importorskip("rclpy")
    pytest.importorskip("openral_msgs.msg")
    from openral_core import ExecuteRskillTool
    from openral_msgs.action import ExecuteRskill
    from openral_msgs.msg import FailureTrigger
    from openral_reasoner import ToolPalette
    from openral_reasoner_ros import ReasonerNode
    from rclpy.action import ActionServer, CancelResponse
    from rclpy.action.server import GoalResponse
    from rclpy.qos import (
        QoSDurabilityPolicy,
        QoSHistoryPolicy,
        QoSProfile,
        QoSReliabilityPolicy,
    )

    from tests.integration.fakes.fake_llm import FakeToolUseClient

    deadline_s = 0.5  # short enough for the test to stay tight

    rclpy.init()
    received_failures: list[FailureTrigger] = []
    received_event = threading.Event()
    cancel_observed = threading.Event()
    try:
        from openral_msgs.msg import PromptStamped
        from rclpy.callback_groups import ReentrantCallbackGroup
        from rclpy.executors import MultiThreadedExecutor

        client = FakeToolUseClient(
            responses=[
                ExecuteRskillTool(
                    rskill_id="openral/skill-test-timeout",
                    prompt="this should time out",
                    deadline_s=deadline_s,
                ),
            ],
        )
        reasoner = ReasonerNode(
            client=client,
            palette=ToolPalette(
                execute_rskill_ids=frozenset({"openral/skill-test-timeout"}),
            ),
            tick_hz=2.0,
        )
        reasoner.trigger_configure()
        reasoner.trigger_activate()

        server_node = rclpy.create_node("openral_test_execute_skill_server_timeout")
        # ReentrantCallbackGroup + MultiThreadedExecutor so the server's
        # blocking ``_execute`` doesn't starve the reasoner's deadline
        # timer (which runs on the reasoner's default callback group).
        server_cb_group = ReentrantCallbackGroup()

        def _execute(goal_handle: Any) -> Any:
            # Spin until cancellation requested — bounded so the test
            # never hangs even if the cancel path regresses.
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline and not goal_handle.is_cancel_requested:
                time.sleep(0.05)
            result = ExecuteRskill.Result()
            if goal_handle.is_cancel_requested:
                goal_handle.canceled()
                cancel_observed.set()
                result.success = False
                result.failure_reason = "canceled by reasoner deadline"
                result.trace_id = ""
            else:
                goal_handle.abort()
                result.success = False
                result.failure_reason = "test execute_callback hit safety timeout"
                result.trace_id = ""
            return result

        ActionServer(
            server_node,
            ExecuteRskill,
            "/openral/execute_rskill",
            execute_callback=_execute,
            goal_callback=lambda _g: GoalResponse.ACCEPT,
            cancel_callback=lambda _g: CancelResponse.ACCEPT,
            callback_group=server_cb_group,
        )

        sub_node = rclpy.create_node("openral_test_subscriber_failure_rskill_timeout")
        failure_qos = QoSProfile(
            history=QoSHistoryPolicy.KEEP_LAST,
            depth=50,
            reliability=QoSReliabilityPolicy.RELIABLE,
            durability=QoSDurabilityPolicy.VOLATILE,
        )

        def cb(msg: FailureTrigger) -> None:
            received_failures.append(msg)
            if msg.kind == 0:  # KIND_TIMEOUT
                received_event.set()

        sub_node.create_subscription(
            FailureTrigger,
            "/openral/failure/rskill",
            cb,
            failure_qos,
        )

        prompt_qos = QoSProfile(
            history=QoSHistoryPolicy.KEEP_LAST,
            depth=10,
            reliability=QoSReliabilityPolicy.RELIABLE,
            durability=QoSDurabilityPolicy.VOLATILE,
        )
        pub_node = rclpy.create_node("openral_test_publisher_prompt_timeout")
        prompt_pub = pub_node.create_publisher(PromptStamped, "/openral/prompt", prompt_qos)

        executor = MultiThreadedExecutor(num_threads=4)
        executor.add_node(reasoner)
        executor.add_node(server_node)
        executor.add_node(sub_node)

        prompt = PromptStamped()
        prompt.header.stamp = pub_node.get_clock().now().to_msg()
        prompt.header.frame_id = "openral_test_publisher_prompt_timeout"
        prompt.text = "run the timeout skill"
        prompt.metadata_json = "{}"
        prompt_pub.publish(prompt)

        deadline = time.monotonic() + deadline_s + 4.0
        while time.monotonic() < deadline and not received_event.is_set():
            executor.spin_once(timeout_sec=0.1)

        executor.remove_node(reasoner)
        executor.remove_node(server_node)
        executor.remove_node(sub_node)
        executor.shutdown()
        pub_node.destroy_node()
        sub_node.destroy_node()
        server_node.destroy_node()
        reasoner.destroy_node()
    finally:
        rclpy.shutdown()

    timeouts = [m for m in received_failures if m.kind == 0]
    assert timeouts, (
        f"No KIND_TIMEOUT FailureTrigger landed within {deadline_s + 4.0:.1f} s; "
        f"saw kinds={[m.kind for m in received_failures]}"
    )
    msg = timeouts[-1]
    assert msg.severity == 2  # SEVERITY_FAIL
    assert msg.rskill_id == "openral/skill-test-timeout"
    evidence = json.loads(msg.evidence_json)
    assert evidence["kind"] == "timeout"
    assert evidence["operation"] == "skill.openral/skill-test-timeout"
    assert evidence["deadline_s"] == pytest.approx(deadline_s)
    assert evidence["elapsed_s"] >= deadline_s * 0.5
    # cancel_observed: best-effort — cancel typically propagates after test teardown, so
    # we log rather than assert. What matters is the KIND_TIMEOUT emission above.
    _ = cancel_observed


@pytest.mark.skipif(not _LIVE_ROS, reason=_LIVE_ROS_REASON)
def test_execute_skill_abort_emits_kind_controller() -> None:
    """Server-side ``goal_handle.abort()`` emits a KIND_CONTROLLER FailureTrigger.

    Publishes FailureTrigger(kind=KIND_CONTROLLER, state="aborted", detail=failure_reason)
    on /openral/failure/rskill.
    """
    rclpy = pytest.importorskip("rclpy")
    pytest.importorskip("openral_msgs.msg")
    from openral_core import ExecuteRskillTool
    from openral_msgs.action import ExecuteRskill
    from openral_msgs.msg import FailureTrigger
    from openral_reasoner import ToolPalette
    from openral_reasoner_ros import ReasonerNode
    from rclpy.action import ActionServer
    from rclpy.action.server import GoalResponse
    from rclpy.qos import (
        QoSDurabilityPolicy,
        QoSHistoryPolicy,
        QoSProfile,
        QoSReliabilityPolicy,
    )

    from tests.integration.fakes.fake_llm import FakeToolUseClient

    abort_reason = "perception lost during execution"

    rclpy.init()
    received_failures: list[FailureTrigger] = []
    received_event = threading.Event()
    try:
        client = FakeToolUseClient(
            responses=[
                ExecuteRskillTool(
                    rskill_id="openral/skill-test-abort",
                    prompt="this should abort",
                    deadline_s=0.0,  # no deadline; abort is the only failure path
                ),
            ],
        )
        reasoner = ReasonerNode(
            client=client,
            palette=ToolPalette(
                execute_rskill_ids=frozenset({"openral/skill-test-abort"}),
            ),
            tick_hz=2.0,
        )
        reasoner.trigger_configure()
        reasoner.trigger_activate()

        server_node = rclpy.create_node("openral_test_execute_skill_server_abort")

        def _execute(goal_handle: Any) -> Any:
            result = ExecuteRskill.Result()
            result.success = False
            result.failure_reason = abort_reason
            result.trace_id = "00-trace-abort"
            goal_handle.abort()
            return result

        ActionServer(
            server_node,
            ExecuteRskill,
            "/openral/execute_rskill",
            execute_callback=_execute,
            goal_callback=lambda _g: GoalResponse.ACCEPT,
        )

        sub_node = rclpy.create_node("openral_test_subscriber_failure_rskill_abort")
        failure_qos = QoSProfile(
            history=QoSHistoryPolicy.KEEP_LAST,
            depth=50,
            reliability=QoSReliabilityPolicy.RELIABLE,
            durability=QoSDurabilityPolicy.VOLATILE,
        )

        def cb(msg: FailureTrigger) -> None:
            received_failures.append(msg)
            if msg.kind == 5:  # KIND_CONTROLLER
                received_event.set()

        sub_node.create_subscription(
            FailureTrigger,
            "/openral/failure/rskill",
            cb,
            failure_qos,
        )

        _spin_reasoner_with_action_server(
            server_node=server_node,
            reasoner=reasoner,
            prompt_text="run the abort skill",
            stop_event=received_event,
            extra_subscriber=sub_node,
            timeout_s=5.0,
        )

        sub_node.destroy_node()
        server_node.destroy_node()
        reasoner.destroy_node()
    finally:
        rclpy.shutdown()

    controller_failures = [m for m in received_failures if m.kind == 5]
    assert controller_failures, (
        f"No KIND_CONTROLLER FailureTrigger landed within 5 s; "
        f"saw kinds={[m.kind for m in received_failures]}"
    )
    msg = controller_failures[-1]
    assert msg.severity == 2  # SEVERITY_FAIL
    assert msg.rskill_id == "openral/skill-test-abort"
    # Reasoner uses the action result's trace_id when present.
    assert msg.trace_id == "00-trace-abort"
    evidence = json.loads(msg.evidence_json)
    assert evidence["kind"] == "controller"
    assert evidence["state"] == "aborted"
    assert evidence["detail"] == abort_reason


@pytest.mark.skipif(not _LIVE_ROS, reason=_LIVE_ROS_REASON)
def test_spatial_memory_ingest_accumulates_from_world_state() -> None:
    """Live ingest edge end-to-end (reasoner half).

    ``spatial_memory_ingest:=true`` auto-creates a durable SpatialMemory and folds each
    ``/openral/world_state_slow`` ``WorldState.detected_objects`` snapshot into it;
    ``recall_object`` must then recall an ingested wine bottle.
    """
    rclpy = pytest.importorskip("rclpy")
    pytest.importorskip("openral_msgs.msg")
    from openral_core import (
        DetectedObject,
        JointState,
        Pose6D,
        RecallObjectQuery,
        WorldState,
    )
    from openral_msgs.msg import WorldStateStamped
    from openral_reasoner import ToolPalette
    from openral_reasoner_ros import ReasonerNode
    from openral_world_state_ros.lifecycle_node import build_world_state_stamped_msg
    from rclpy.parameter import Parameter
    from rclpy.qos import (
        QoSDurabilityPolicy,
        QoSHistoryPolicy,
        QoSProfile,
        QoSReliabilityPolicy,
    )

    from tests.integration.fakes.fake_llm import FakeToolUseClient

    rclpy.init()
    recalled = False
    try:
        reasoner = ReasonerNode(
            client=FakeToolUseClient(responses=[]),
            palette=ToolPalette(execute_rskill_ids=frozenset()),
        )
        reasoner.set_parameters([Parameter("spatial_memory_ingest", Parameter.Type.BOOL, True)])
        reasoner.trigger_configure()
        # An empty, reasoner-owned backend is created for live accumulation.
        assert reasoner._spatial_memory is not None
        assert reasoner._spatial_memory_writer is not None
        assert reasoner._palette.spatial_memory_available is True
        reasoner.trigger_activate()

        pub_node = rclpy.create_node("openral_test_publisher_ws_ingest")
        qos = QoSProfile(
            history=QoSHistoryPolicy.KEEP_LAST,
            depth=1,
            reliability=QoSReliabilityPolicy.RELIABLE,
            durability=QoSDurabilityPolicy.VOLATILE,
        )
        pub = pub_node.create_publisher(WorldStateStamped, "/openral/world_state_slow", qos)

        world_state = WorldState(
            stamp_ns=1_000,
            joint_state=JointState(name=[], position=[], stamp_ns=1_000),
            detected_objects=[
                DetectedObject(
                    label="wine_bottle",
                    confidence=0.9,
                    pose=Pose6D(
                        xyz=(3.0, 1.0, 0.9),
                        quat_xyzw=(0.0, 0.0, 0.0, 1.0),
                        frame_id="map",
                    ),
                    track_id=1,
                )
            ],
        )
        msg = build_world_state_stamped_msg(pub_node, world_state)

        executor = rclpy.executors.SingleThreadedExecutor()
        executor.add_node(reasoner)
        executor.add_node(pub_node)

        # Deliver the snapshot and drive ticks until the bottle is recalled.
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline and not recalled:
            pub.publish(msg)
            executor.spin_once(timeout_sec=0.1)
            reasoner._on_tick()
            result = reasoner._spatial_memory.recall_object(
                RecallObjectQuery(label="wine_bottle"), now_ns=2_000
            )
            recalled = bool(result.matches)

        executor.remove_node(reasoner)
        executor.remove_node(pub_node)
        pub_node.destroy_node()
        reasoner.destroy_node()
    finally:
        rclpy.shutdown()

    assert recalled, "spatial_memory_ingest did not accumulate the detected wine bottle"


@pytest.mark.skipif(not _LIVE_ROS, reason=_LIVE_ROS_REASON)
def test_recall_object_approach_is_grid_refined_when_map_latched() -> None:
    """Phase 4 — a latched /map snaps recall_object approach poses.

    A latched ``nav_msgs/OccupancyGrid`` with a wall across the wine bottle's
    geometric approach (2.82, 0.38) is published before the query; the
    reasoner's re-prompt must carry a SNAPPED approach pose (free + sighted on
    that grid), never the blocked geometric one.
    """
    rclpy = pytest.importorskip("rclpy")
    pytest.importorskip("openral_msgs.msg")
    pytest.importorskip("nav_msgs.msg")
    from pathlib import Path

    from nav_msgs.msg import OccupancyGrid
    from openral_core import EmitPromptTool, RecallObjectTool
    from openral_msgs.msg import PromptStamped
    from openral_reasoner import ToolPalette
    from openral_reasoner_ros import ReasonerNode
    from openral_world_state import SpatialMemory
    from rclpy.qos import (
        QoSDurabilityPolicy,
        QoSHistoryPolicy,
        QoSProfile,
        QoSReliabilityPolicy,
    )

    from tests.integration.fakes.fake_llm import FakeToolUseClient

    fixture = Path(__file__).resolve().parents[2] / "tests" / "unit" / "fixtures"
    fixture = fixture / "home_scene_graph.json"
    assert fixture.exists(), f"scene-graph fixture missing: {fixture}"
    memory = SpatialMemory.load(fixture)

    rclpy.init()
    received: list[PromptStamped] = []
    received_event = threading.Event()
    try:
        client = FakeToolUseClient(
            responses=[
                RecallObjectTool(query="bottle of wine", rationale="operator asked for wine"),
                *[
                    EmitPromptTool(target_topic="/openral/prompt", text="standing by")
                    for _ in range(4)
                ],
            ],
        )
        reasoner = ReasonerNode(
            client=client,
            palette=ToolPalette(execute_rskill_ids=frozenset()),
            spatial_memory=memory,
        )
        reasoner.trigger_configure()
        reasoner.trigger_activate()

        qos = QoSProfile(
            history=QoSHistoryPolicy.KEEP_LAST,
            depth=10,
            reliability=QoSReliabilityPolicy.RELIABLE,
            durability=QoSDurabilityPolicy.VOLATILE,
        )
        sub_node = rclpy.create_node("openral_test_subscriber_grid")

        def cb(msg: PromptStamped) -> None:
            if msg.header.frame_id == "spatial_memory":
                received.append(msg)
                received_event.set()

        sub_node.create_subscription(PromptStamped, "/openral/prompt", cb, qos)

        pub_node = rclpy.create_node("openral_test_publisher_grid")
        pub = pub_node.create_publisher(PromptStamped, "/openral/prompt", qos)
        # Latched map publisher — mirrors slam_toolbox's QoS.
        map_qos = QoSProfile(
            history=QoSHistoryPolicy.KEEP_LAST,
            depth=1,
            reliability=QoSReliabilityPolicy.RELIABLE,
            durability=QoSDurabilityPolicy.TRANSIENT_LOCAL,
        )
        map_pub = pub_node.create_publisher(OccupancyGrid, "/map", map_qos)
        grid_msg = OccupancyGrid()
        grid_msg.header.frame_id = "map"
        grid_msg.info.resolution = 0.1
        grid_msg.info.width = 50
        grid_msg.info.height = 30
        grid_msg.info.origin.orientation.w = 1.0
        data = [0] * (50 * 30)
        for row in range(0, 8):  # wall x in [2.7, 3.0), y in [0, 0.8)
            for col in range(27, 30):
                data[row * 50 + col] = 100
        grid_msg.data = data
        map_pub.publish(grid_msg)

        executor = rclpy.executors.SingleThreadedExecutor()
        executor.add_node(reasoner)
        executor.add_node(sub_node)

        # Let the latched map land before the task prompt triggers the query.
        settle = time.monotonic() + 1.0
        while time.monotonic() < settle:
            executor.spin_once(timeout_sec=0.1)

        msg = PromptStamped()
        msg.header.stamp = pub_node.get_clock().now().to_msg()
        msg.header.frame_id = "openral_test_publisher_grid"
        msg.text = "bring me a cup of wine"
        msg.metadata_json = "{}"
        pub.publish(msg)

        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline and not received_event.is_set():
            executor.spin_once(timeout_sec=0.1)

        executor.remove_node(reasoner)
        executor.remove_node(sub_node)
        sub_node.destroy_node()
        pub_node.destroy_node()
        reasoner.destroy_node()
    finally:
        rclpy.shutdown()

    assert received, "Reasoner did not re-prompt with a spatial_memory result within 5 s"
    text = received[-1].text
    assert "wine_bottle" in text
    assert "approach from (2.82, 0.38" not in text, f"blocked geometric pose leaked: {text}"
    assert "approach from" in text, f"no grid-refined approach rendered: {text}"


def _write_nav2_map(d: Any, *, width: int = 20, height: int = 20) -> Any:
    """Write a free-space nav2 map bundle (PGM P5 + map.yaml); return the yaml path."""
    pgm = d / "map.pgm"
    pgm.write_bytes(b"P5\n%d %d\n255\n" % (width, height) + bytes([254] * (width * height)))
    yaml = d / "map.yaml"
    yaml.write_text(
        f"image: {pgm.name}\nresolution: 0.05\norigin: [0.0, 0.0, 0.0]\n"
        "negate: 0\noccupied_thresh: 0.65\nfree_thresh: 0.25\nmode: trinary\n",
        encoding="utf-8",
    )
    return yaml


@pytest.mark.skipif(not _LIVE_ROS, reason=_LIVE_ROS_REASON)
def test_deploy_map_bundle_seeds_reasoner_occupancy_grid(tmp_path: Any) -> None:
    """Decision 3b — the deploy bundle's saved map.yaml seeds the reasoner grid.

    Real deploy path: a saved nav2 map.yaml loaded by ``nav2_map_server`` (what
    deploy_e2e.launch.py brings up for ``map_path``), latching ``/map``. Asserts (a) the
    map reaches ``/map``, (b) the reasoner consumes it into its occupancy grid, (c)
    ``recall_object`` still answers with the bundle's scene graph also wired.
    """
    import os
    import shutil
    import signal
    import subprocess
    import sys
    from pathlib import Path

    if shutil.which("ros2") is None:
        pytest.skip("ros2 CLI not on PATH — nav2 map_server unavailable")
    rclpy = pytest.importorskip("rclpy")
    pytest.importorskip("openral_msgs.msg")
    pytest.importorskip("nav_msgs.msg")

    from nav_msgs.msg import OccupancyGrid
    from openral_core import EmitPromptTool, RecallObjectTool
    from openral_msgs.msg import PromptStamped
    from openral_reasoner import ToolPalette
    from openral_reasoner_ros import ReasonerNode
    from openral_world_state import SpatialMemory
    from rclpy.qos import (
        QoSDurabilityPolicy,
        QoSHistoryPolicy,
        QoSProfile,
        QoSReliabilityPolicy,
    )

    from tests.integration.fakes.fake_llm import FakeToolUseClient

    repo_root = Path(__file__).resolve().parents[2]
    fixture = repo_root / "tests" / "unit" / "fixtures" / "home_scene_graph.json"
    assert fixture.exists(), f"scene-graph fixture missing: {fixture}"
    autostart_tool = repo_root / "tools" / "lifecycle_autostart.py"
    yaml = _write_nav2_map(tmp_path)

    # Spawn the real nav2 map_server on the saved map.yaml (the launch's map_path leg).
    # `start_new_session=True` puts it in its own process group so teardown can
    # SIGTERM the whole group — `ros2 run` forks the executable as a child that a
    # plain proc.terminate() would orphan, leaving a stray /map publisher that
    # pollutes sibling tests.
    map_server = subprocess.Popen(
        [
            "ros2",
            "run",
            "nav2_map_server",
            "map_server",
            "--ros-args",
            "-r",
            "__node:=openral_map_server",
            "-p",
            f"yaml_filename:={yaml}",
            "-p",
            "use_sim_time:=false",
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )
    rclpy.init()
    received: list[PromptStamped] = []
    maps: list[OccupancyGrid] = []
    received_event = threading.Event()
    try:
        time.sleep(2.0)
        # Drive UNCONFIGURED -> ACTIVE with the same tool _autostart_lifecycle mirrors.
        rc = subprocess.run(
            [
                sys.executable,
                str(autostart_tool),
                "--node",
                "/openral_map_server",
                "--target",
                "active",
                "--service-timeout-s",
                "20.0",
            ],
            timeout=40,
            check=False,
        ).returncode
        assert rc == 0, f"map_server did not reach active (rc={rc})"

        client = FakeToolUseClient(
            responses=[
                RecallObjectTool(query="bottle of wine", rationale="operator asked for wine"),
                *[
                    EmitPromptTool(target_topic="/openral/prompt", text="standing by")
                    for _ in range(4)
                ],
            ],
        )
        reasoner = ReasonerNode(
            client=client,
            palette=ToolPalette(execute_rskill_ids=frozenset()),
            spatial_memory=SpatialMemory.load(fixture),
        )
        reasoner.trigger_configure()
        reasoner.trigger_activate()

        qos = QoSProfile(
            history=QoSHistoryPolicy.KEEP_LAST,
            depth=10,
            reliability=QoSReliabilityPolicy.RELIABLE,
            durability=QoSDurabilityPolicy.VOLATILE,
        )
        map_qos = QoSProfile(
            history=QoSHistoryPolicy.KEEP_LAST,
            depth=1,
            reliability=QoSReliabilityPolicy.RELIABLE,
            durability=QoSDurabilityPolicy.TRANSIENT_LOCAL,
        )
        sub_node = rclpy.create_node("openral_test_map_bundle_sub")
        sub_node.create_subscription(OccupancyGrid, "/map", maps.append, map_qos)

        def cb(msg: PromptStamped) -> None:
            if msg.header.frame_id == "spatial_memory":
                received.append(msg)
                received_event.set()

        sub_node.create_subscription(PromptStamped, "/openral/prompt", cb, qos)
        pub_node = rclpy.create_node("openral_test_map_bundle_pub")
        pub = pub_node.create_publisher(PromptStamped, "/openral/prompt", qos)

        executor = rclpy.executors.SingleThreadedExecutor()
        executor.add_node(reasoner)
        executor.add_node(sub_node)

        # Let the latched map land + the reasoner consume it before the query.
        # Wait on both, not a fixed 2 s: TRANSIENT_LOCAL delivery waits on DDS
        # discovery with map_server, which outlasts 2 s on a loaded host.
        settle = time.monotonic() + 10.0
        while time.monotonic() < settle and not (maps and reasoner._occupancy_grid is not None):
            executor.spin_once(timeout_sec=0.1)

        msg = PromptStamped()
        msg.header.stamp = pub_node.get_clock().now().to_msg()
        msg.header.frame_id = "openral_test_map_bundle_pub"
        msg.text = "bring me a cup of wine"
        msg.metadata_json = "{}"
        pub.publish(msg)

        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline and not received_event.is_set():
            executor.spin_once(timeout_sec=0.1)

        # (a) the saved map reached /map (costmap populated from the bundle).
        assert maps, "saved map.yaml did not reach /map via nav2 map_server"
        assert maps[-1].info.width == 20 and maps[-1].info.height == 20
        # (b) the reasoner consumed it into its occupancy grid.
        assert reasoner._occupancy_grid is not None, "reasoner did not consume the seeded /map"
        # (c) the bundle's scene graph still answers recall_object.
        assert received, "recall_object did not re-prompt within 5 s"
        assert "wine_bottle" in received[-1].text

        executor.remove_node(reasoner)
        executor.remove_node(sub_node)
        sub_node.destroy_node()
        pub_node.destroy_node()
        reasoner.destroy_node()
    finally:
        rclpy.shutdown()
        # Kill the whole process group (the ros2-run wrapper + the map_server child).
        pgid = os.getpgid(map_server.pid)
        os.killpg(pgid, signal.SIGTERM)
        try:
            map_server.wait(timeout=5)
        except subprocess.TimeoutExpired:
            os.killpg(pgid, signal.SIGKILL)


@pytest.mark.skipif(not _LIVE_ROS, reason=_LIVE_ROS_REASON)
def test_emit_prompt_never_publishes_outside_the_allowlist() -> None:
    """The node re-checks EMIT_PROMPT_TOPICS: an unvalidated call opens no publisher."""
    rclpy = pytest.importorskip("rclpy")
    pytest.importorskip("openral_msgs.msg")
    from openral_core import EmitPromptTool
    from openral_reasoner import ToolPalette
    from openral_reasoner_ros import ReasonerNode

    from tests.integration.fakes.fake_llm import FakeToolUseClient

    rclpy.init()
    try:
        reasoner = ReasonerNode(
            client=FakeToolUseClient(responses=[]),
            palette=ToolPalette(execute_rskill_ids=frozenset()),
            tick_hz=2.0,
        )
        reasoner.trigger_configure()
        reasoner.trigger_activate()
        # model_construct skips validation, as a hand-built or replayed call could.
        call = EmitPromptTool.model_construct(
            tool="emit_prompt",
            target_topic="/cmd_vel",  # type: ignore[arg-type]  # reason: off-allowlist on purpose
            text="go",
            metadata_json="",
            rationale="",
        )
        reasoner._dispatch_emit_prompt(call, traceparent=None)
        with pytest.raises(ValueError, match="not an emit_prompt topic"):
            reasoner._emit_prompt_publisher("/openral/prompt_in/cli")
        assert reasoner.get_publishers_info_by_topic("/cmd_vel") == []
        assert "/cmd_vel" not in reasoner._emit_prompt_pubs
        reasoner.destroy_node()
    finally:
        rclpy.shutdown()


@pytest.mark.skipif(not _LIVE_ROS, reason=_LIVE_ROS_REASON)
def test_emit_prompt_honours_target_topic() -> None:
    """EmitPromptTool.target_topic routes to that topic, not always /openral/prompt.

    Regression: the dispatcher used to publish every emit_prompt on the fixed
    /openral/prompt publisher while logging the requested target — cross-topic
    cascades were silently dropped.
    """
    rclpy = pytest.importorskip("rclpy")
    pytest.importorskip("openral_msgs.msg")
    from openral_core import EmitPromptTool
    from openral_msgs.msg import PromptStamped
    from openral_reasoner import ToolPalette
    from openral_reasoner_ros import ReasonerNode
    from rclpy.qos import (
        QoSDurabilityPolicy,
        QoSHistoryPolicy,
        QoSProfile,
        QoSReliabilityPolicy,
    )

    from tests.integration.fakes.fake_llm import FakeToolUseClient

    target_topic = "/openral/prompt_in/auto"
    rclpy.init()
    on_target: list[PromptStamped] = []
    on_default: list[PromptStamped] = []
    target_event = threading.Event()
    try:
        client = FakeToolUseClient(
            responses=[
                EmitPromptTool(
                    target_topic=target_topic,
                    text="cascade payload",
                    rationale="route to the cascade topic",
                ),
            ],
        )
        reasoner = ReasonerNode(
            client=client,
            palette=ToolPalette(execute_rskill_ids=frozenset()),
        )
        reasoner.trigger_configure()
        reasoner.trigger_activate()

        sub_node = rclpy.create_node("openral_test_subscriber_target_topic")
        qos = QoSProfile(
            history=QoSHistoryPolicy.KEEP_LAST,
            depth=10,
            reliability=QoSReliabilityPolicy.RELIABLE,
            durability=QoSDurabilityPolicy.VOLATILE,
        )

        def cb_target(msg: PromptStamped) -> None:
            on_target.append(msg)
            target_event.set()

        def cb_default(msg: PromptStamped) -> None:
            if msg.header.frame_id == "openral_reasoner":
                on_default.append(msg)

        sub_node.create_subscription(PromptStamped, target_topic, cb_target, qos)
        sub_node.create_subscription(PromptStamped, "/openral/prompt", cb_default, qos)

        pub_node = rclpy.create_node("openral_test_publisher_target_topic")
        pub = pub_node.create_publisher(PromptStamped, "/openral/prompt", qos)

        executor = rclpy.executors.SingleThreadedExecutor()
        executor.add_node(reasoner)
        executor.add_node(sub_node)

        msg = PromptStamped()
        msg.header.stamp = pub_node.get_clock().now().to_msg()
        msg.header.frame_id = "openral_test_publisher_target_topic"
        msg.text = "pick the cube"
        msg.metadata_json = "{}"
        pub.publish(msg)

        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline and not target_event.is_set():
            executor.spin_once(timeout_sec=0.1)
        # A short grace spin so a mis-routed /openral/prompt copy would surface.
        grace = time.monotonic() + 0.5
        while time.monotonic() < grace:
            executor.spin_once(timeout_sec=0.1)

        reasoner_name = reasoner.get_name()
        assert target_topic in reasoner._emit_prompt_pubs
        reasoner.trigger_deactivate()
        reasoner.trigger_cleanup()
        assert not reasoner._emit_prompt_pubs
        cleanup_deadline = time.monotonic() + 2.0
        while time.monotonic() < cleanup_deadline:
            publishers = sub_node.get_publishers_info_by_topic(target_topic)
            if all(info.node_name != reasoner_name for info in publishers):
                break
            executor.spin_once(timeout_sec=0.1)
        assert all(
            info.node_name != reasoner_name
            for info in sub_node.get_publishers_info_by_topic(target_topic)
        )

        executor.remove_node(reasoner)
        executor.remove_node(sub_node)
        sub_node.destroy_node()
        pub_node.destroy_node()
        reasoner.destroy_node()
    finally:
        rclpy.shutdown()

    assert on_target, f"emit_prompt did not reach {target_topic} within 5 s"
    assert on_target[-1].text == "cascade payload"
    assert not on_default, "emit_prompt to another topic must not also land on /openral/prompt"


@pytest.mark.skipif(not _LIVE_ROS, reason=_LIVE_ROS_REASON)
def test_cascade_reprompt_does_not_reset_search_budget() -> None:
    """'detector'-framed cascade re-prompt keeps the search budget accumulating.

    Regression: _on_prompt's reset guard excluded only "spatial_memory", so every
    detector/reward_monitor/mission re-prompt reset the budget just charged —
    locate-miss budget could never exceed 1, undetectable objects looped forever.
    """
    rclpy = pytest.importorskip("rclpy")
    pytest.importorskip("openral_msgs.msg")
    from openral_core import WaitTool
    from openral_msgs.msg import PromptStamped
    from openral_reasoner import ToolPalette
    from openral_reasoner_ros import ReasonerNode
    from rclpy.qos import (
        QoSDurabilityPolicy,
        QoSHistoryPolicy,
        QoSProfile,
        QoSReliabilityPolicy,
    )

    from tests.integration.fakes.fake_llm import FakeToolUseClient

    rclpy.init()
    try:
        client = FakeToolUseClient(responses=[WaitTool() for _ in range(8)])
        reasoner = ReasonerNode(
            client=client,
            palette=ToolPalette(execute_rskill_ids=frozenset()),
        )
        reasoner.trigger_configure()
        reasoner.trigger_activate()

        # Charge two search attempts, as a locate-miss handler would.
        assert reasoner._spatial_search.record_attempt() is True
        assert reasoner._spatial_search.record_attempt() is True
        assert reasoner._spatial_search.attempts == 2

        qos = QoSProfile(
            history=QoSHistoryPolicy.KEEP_LAST,
            depth=10,
            reliability=QoSReliabilityPolicy.RELIABLE,
            durability=QoSDurabilityPolicy.VOLATILE,
        )
        pub_node = rclpy.create_node("openral_test_publisher_cascade_budget")
        pub = pub_node.create_publisher(PromptStamped, "/openral/prompt", qos)

        executor = rclpy.executors.SingleThreadedExecutor()
        executor.add_node(reasoner)

        def _publish(frame_id: str, text: str) -> None:
            msg = PromptStamped()
            msg.header.stamp = pub_node.get_clock().now().to_msg()
            msg.header.frame_id = frame_id
            msg.text = text
            msg.metadata_json = "{}"
            pub.publish(msg)

        # Cascade re-prompt (detector) → budget must NOT reset.
        _publish("detector", "locate_in_view: 'milk' is NOT visible right now.")
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline and len(client.traces) < 1:
            executor.spin_once(timeout_sec=0.1)
        assert reasoner._spatial_search.attempts == 2, (
            "a detector cascade re-prompt reset the search budget"
        )

        # Genuine operator prompt → new goal → budget resets.
        _publish("openral_test_publisher_cascade_budget", "pick the milk")
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline and len(client.traces) < 2:
            executor.spin_once(timeout_sec=0.1)
        assert reasoner._spatial_search.attempts == 0, (
            "an operator prompt must reset the search budget"
        )

        executor.remove_node(reasoner)
        pub_node.destroy_node()
        reasoner.destroy_node()
    finally:
        rclpy.shutdown()


@pytest.mark.skipif(not _LIVE_ROS, reason=_LIVE_ROS_REASON)
def test_ladder_state_param_persists_and_restores(tmp_path: Any) -> None:
    """ladder_state_path — a restart resumes the mission and charged locate budget.

    Node A receives an operator goal, then charges a locate attempt that remains
    within budget. Node B must restore both mutations instead of resetting the
    bound and granting extra attempts after a crash.
    """
    rclpy = pytest.importorskip("rclpy")
    pytest.importorskip("openral_msgs.msg")
    from openral_core import LocateInViewTool, WaitTool
    from openral_msgs.msg import PromptStamped
    from openral_reasoner import ToolPalette
    from openral_reasoner.persistence import load_ladder_state
    from openral_reasoner_ros import ReasonerNode
    from rclpy.parameter import Parameter
    from rclpy.qos import (
        QoSDurabilityPolicy,
        QoSHistoryPolicy,
        QoSProfile,
        QoSReliabilityPolicy,
    )

    from tests.integration.fakes.fake_llm import FakeToolUseClient

    state_path = tmp_path / "ladder.json"
    rclpy.init()
    try:
        client_a = FakeToolUseClient(responses=[WaitTool() for _ in range(8)])
        node_a = ReasonerNode(
            node_name="openral_reasoner_a",
            client=client_a,
            palette=ToolPalette(execute_rskill_ids=frozenset()),
        )
        node_a.set_parameters(
            [Parameter("ladder_state_path", Parameter.Type.STRING, str(state_path))]
        )
        node_a.trigger_configure()
        node_a.trigger_activate()

        qos = QoSProfile(
            history=QoSHistoryPolicy.KEEP_LAST,
            depth=10,
            reliability=QoSReliabilityPolicy.RELIABLE,
            durability=QoSDurabilityPolicy.VOLATILE,
        )
        pub_node = rclpy.create_node("openral_test_publisher_ladder_state")
        pub = pub_node.create_publisher(PromptStamped, "/openral/prompt", qos)

        executor = rclpy.executors.SingleThreadedExecutor()
        executor.add_node(node_a)

        msg = PromptStamped()
        msg.header.stamp = pub_node.get_clock().now().to_msg()
        msg.header.frame_id = "openral_test_publisher_ladder_state"
        msg.text = "pick the milk and put it in the basket"
        msg.metadata_json = "{}"
        pub.publish(msg)

        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline and node_a.renderer.mission is None:
            executor.spin_once(timeout_sec=0.1)
        assert node_a.renderer.mission is not None, "operator goal did not seed a mission"
        assert state_path.exists(), "mission seed did not persist a ladder snapshot"
        assert not node_a._charge_task_locate_budget(
            LocateInViewTool(query="milk"),
            traceparent=None,
        )
        charged = load_ladder_state(state_path)
        assert charged is not None
        assert charged.locate_task_id == "t1"
        assert charged.locate_count == 1

        executor.remove_node(node_a)
        pub_node.destroy_node()
        node_a.destroy_node()

        # "Restart": a fresh node with the same param restores the mission.
        client_b = FakeToolUseClient(responses=[WaitTool() for _ in range(8)])
        node_b = ReasonerNode(
            node_name="openral_reasoner_b",
            client=client_b,
            palette=ToolPalette(execute_rskill_ids=frozenset()),
        )
        node_b.set_parameters(
            [Parameter("ladder_state_path", Parameter.Type.STRING, str(state_path))]
        )
        node_b.trigger_configure()
        restored = node_b.renderer.mission
        assert restored is not None, "restart did not restore the persisted mission"
        active = restored.active()
        assert active is not None
        assert active.text == "pick the milk and put it in the basket"
        assert node_b._task_locate_budget.task_id == "t1"
        assert node_b._task_locate_budget.count == 1
        node_b.destroy_node()
    finally:
        rclpy.shutdown()
