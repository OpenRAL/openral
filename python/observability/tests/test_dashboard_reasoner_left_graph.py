"""A reasoner that crashes or is killed stops being shown as running.

It emits no lifecycle span on the way out, so the dashboard's ROS reader watches the
graph and ``TelemetryStore.record_node_left`` overwrites its last ``on_activate``.
Real store, real OTel spans through OTLP encoding, and (live tier) a real rclpy graph;
no mocks (CLAUDE.md §1.11).
"""

from __future__ import annotations

import os
import time

import pytest
from openral_observability import semconv
from openral_observability.dashboard import TelemetryStore
from opentelemetry.exporter.otlp.proto.common.trace_encoder import encode_spans
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter


def _bringup(store: TelemetryStore, transition: str, at_ns: int) -> None:
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    attrs = {
        semconv.BRINGUP_NODE: "openral_reasoner",
        semconv.BRINGUP_TRANSITION: transition,
        semconv.BRINGUP_RESULT: "SUCCESS",
    }
    span = provider.get_tracer("t").start_span(
        semconv.SPAN_DEPLOY_BRINGUP, attributes=attrs, start_time=at_ns
    )
    span.end(end_time=at_ns + 1)
    store.ingest_spans(list(encode_spans(exporter.get_finished_spans()).resource_spans))


def _entry(store: TelemetryStore) -> tuple[object, object]:
    e = store.snapshot()["topics"]["lifecycle"]["openral_reasoner"]
    return e["transition"], e["result"]


def test_leaving_the_graph_replaces_the_last_activate_until_a_restart() -> None:
    store = TelemetryStore()
    now_ns = time.time_ns()
    _bringup(store, "on_activate", now_ns - 10_000_000_000)
    store.record_node_left("openral_reasoner")
    assert _entry(store) == ("left_graph", "GONE")
    # The old activate delivered late (OTLP batching) must not bring it back.
    _bringup(store, "on_activate", now_ns - 5_000_000_000)
    assert _entry(store) == ("left_graph", "GONE")
    # A restarted reasoner's own transition does.
    _bringup(store, "on_activate", time.time_ns() + 1_000_000)
    assert _entry(store) == ("on_activate", "SUCCESS")


@pytest.mark.skipif(
    not os.getenv("OPENRAL_TEST_ROS_LIVE"),
    reason="live rclpy graph — set OPENRAL_TEST_ROS_LIVE=1 and source install/setup.bash",
)
def test_the_dashboard_notices_the_reasoner_node_vanish(monkeypatch: pytest.MonkeyPatch) -> None:
    rclpy = pytest.importorskip("rclpy")
    pytest.importorskip("openral_msgs")
    from openral_observability.dashboard.safety_status_subscriber import (
        REASONER_NODE,
        SafetyStatusSubscriber,
    )

    monkeypatch.setenv("ROS_DOMAIN_ID", str(111 + (os.getpid() % 40) * 3))
    store = TelemetryStore()
    rclpy.init()
    subscriber = SafetyStatusSubscriber(store)
    try:
        assert subscriber.available
        reasoner = rclpy.create_node(REASONER_NODE)  # stands in for the process that dies
        deadline = time.monotonic() + 10
        while not subscriber._reasoner_seen and time.monotonic() < deadline:
            time.sleep(0.1)
        assert subscriber._reasoner_seen, "the watcher never saw the reasoner"
        assert "openral_reasoner" not in store.snapshot()["topics"]["lifecycle"]
        reasoner.destroy_node()
        deadline = time.monotonic() + 10
        while "openral_reasoner" not in store.snapshot()["topics"]["lifecycle"]:
            assert time.monotonic() < deadline, "the reasoner leaving was never recorded"
            time.sleep(0.1)
        assert _entry(store) == ("left_graph", "GONE")
    finally:
        subscriber.close()
        rclpy.shutdown()
