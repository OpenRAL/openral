"""A stopped reasoner shows as stopped on the dashboard.

The console disables Send and the mic while ``topics.lifecycle.openral_reasoner`` names a
stopping transition. That slot is filled only from ``deploy.bringup`` spans, which
``log_lifecycle_errors`` emits — and only ``on_configure``/``on_activate`` carried it, so a
``ros2 lifecycle set /openral_reasoner deactivate`` left the console showing an active
reasoner (seen live in the #519 sim run).

Real ``ReasonerNode`` driven through its lifecycle, real OTel SDK spans encoded to OTLP and
ingested by the real ``TelemetryStore``; the only double is ``FakeToolUseClient`` at the LLM
boundary (CLAUDE.md §1.11). Gated on ``OPENRAL_TEST_ROS_LIVE=1`` like the other live
reasoner tests (``just test-ros-live``).
"""

from __future__ import annotations

import os

import pytest

pytestmark = pytest.mark.skipif(
    not os.getenv("OPENRAL_TEST_ROS_LIVE"),
    reason="live rclpy lifecycle — set OPENRAL_TEST_ROS_LIVE=1 and source install/setup.bash",
)


def test_each_stopping_transition_reaches_the_dashboard(monkeypatch: pytest.MonkeyPatch) -> None:
    rclpy = pytest.importorskip("rclpy")
    from openral_core import WaitTool
    from openral_observability.dashboard import TelemetryStore
    from openral_reasoner import ToolPalette
    from openral_reasoner_ros import ReasonerNode
    from opentelemetry import trace
    from opentelemetry.exporter.otlp.proto.common.trace_encoder import encode_spans
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

    from tests.integration.fakes.fake_llm import FakeToolUseClient

    monkeypatch.setenv("ROS_DOMAIN_ID", str(110 + (os.getpid() % 40) * 3))
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    previous = trace._TRACER_PROVIDER  # restored below: later tests keep their exporter
    trace._TRACER_PROVIDER_SET_ONCE._done = False  # test-only reset
    trace._TRACER_PROVIDER = None  # test-only reset
    trace.set_tracer_provider(provider)

    store = TelemetryStore()

    def lifecycle() -> dict[str, object]:
        store.ingest_spans(list(encode_spans(exporter.get_finished_spans()).resource_spans))
        exporter.clear()
        entry = store.snapshot()["topics"]["lifecycle"]["openral_reasoner"]
        assert isinstance(entry, dict)
        return entry

    rclpy.init()
    reasoner = None
    try:
        reasoner = ReasonerNode(
            client=FakeToolUseClient(responses=[WaitTool() for _ in range(8)]),
            palette=ToolPalette(),
            tick_hz=0.2,
        )
        steps = [
            (reasoner.trigger_configure, "on_configure"),
            (reasoner.trigger_activate, "on_activate"),
            (reasoner.trigger_deactivate, "on_deactivate"),
            (reasoner.trigger_activate, "on_activate"),
            (reasoner.trigger_deactivate, "on_deactivate"),
            (reasoner.trigger_cleanup, "on_cleanup"),
            (reasoner.trigger_shutdown, "on_shutdown"),
        ]
        for trigger, name in steps:
            trigger()
            entry = lifecycle()
            assert (entry["transition"], entry["result"]) == (name, "SUCCESS")
    finally:
        if reasoner is not None:
            reasoner.destroy_node()
        rclpy.shutdown()
        trace._TRACER_PROVIDER = previous  # test-only restore
