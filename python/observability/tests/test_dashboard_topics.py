"""Topic-bucket tests for ``openral_observability.dashboard.store``.

These tests verify the per-topic dynamic aggregation added on top of the
latest-wins span cards: hal.read_state populates `topics.robot_state`,
hal.send_action populates `topics.commands`, world_state.snapshot
populates `topics.world_state` (ee poses + diagnostics), sensors.read_latest
populates `topics.perception` (per-camera entries), and the system metric
gauges populate `topics.system`.

Real-component end-to-end per CLAUDE.md §1.11: protobuf payloads are
built directly from ``opentelemetry-proto``, no mocks.
"""

from __future__ import annotations

import time

from openral_observability.dashboard import TelemetryStore
from opentelemetry.proto.common.v1.common_pb2 import AnyValue, ArrayValue, KeyValue
from opentelemetry.proto.metrics.v1.metrics_pb2 import (
    AggregationTemporality,
    Metric,
    NumberDataPoint,
    ResourceMetrics,
    ScopeMetrics,
)
from opentelemetry.proto.metrics.v1.metrics_pb2 import Sum as SumProto
from opentelemetry.proto.resource.v1.resource_pb2 import Resource
from opentelemetry.proto.trace.v1.trace_pb2 import (
    ResourceSpans,
    ScopeSpans,
    Span,
    Status,
)


def _av(value: object) -> AnyValue:
    if isinstance(value, bool):
        return AnyValue(bool_value=value)
    if isinstance(value, int):
        return AnyValue(int_value=value)
    if isinstance(value, float):
        return AnyValue(double_value=value)
    if isinstance(value, list):
        values = []
        for v in value:
            if isinstance(v, str):
                values.append(AnyValue(string_value=v))
            elif isinstance(v, bool):
                values.append(AnyValue(bool_value=v))
            elif isinstance(v, int):
                values.append(AnyValue(int_value=v))
            elif isinstance(v, float):
                values.append(AnyValue(double_value=v))
        return AnyValue(array_value=ArrayValue(values=values))
    return AnyValue(string_value=str(value))


def _attrs(d: dict[str, object]) -> list[KeyValue]:
    return [KeyValue(key=k, value=_av(v)) for k, v in d.items()]


def _resource(d: dict[str, object]) -> Resource:
    return Resource(attributes=_attrs(d))


def _make_span(
    name: str,
    *,
    duration_ms: float = 5.0,
    attrs: dict[str, object] | None = None,
) -> Span:
    start = time.time_ns()
    return Span(
        trace_id=b"\x07" * 16,
        span_id=b"\x07" * 8,
        name=name,
        start_time_unix_nano=start,
        end_time_unix_nano=start + int(duration_ms * 1_000_000),
        attributes=_attrs(attrs or {}),
        status=Status(code=Status.STATUS_CODE_UNSET),
    )


def _wrap(
    spans: list[Span], resource_attrs: dict[str, object] | None = None
) -> list[ResourceSpans]:
    return [
        ResourceSpans(
            resource=_resource(resource_attrs or {"service.name": "ral"}),
            scope_spans=[ScopeSpans(spans=spans)],
        )
    ]


def test_hal_read_state_populates_robot_state_topic() -> None:
    store = TelemetryStore()
    span = _make_span(
        "hal.read_state",
        attrs={
            "openral.hal.adapter": "so100",
            "openral.hal.robot.model": "so100_follower",
            "openral.hal.joint.names": ["j0", "j1", "j2"],
            "openral.hal.joint.positions": [0.0, 0.5, -0.25],
            "openral.hal.joint.velocities": [0.1, 0.0, -0.02],
            "openral.hal.joint.efforts": [0.0, 1.2, 0.0],
            "openral.hal.joint.position_limits_lo": [-1.0, -1.5, -2.0],
            "openral.hal.joint.position_limits_hi": [1.0, 1.5, 2.0],
        },
    )
    store.ingest_spans(_wrap([span]))
    snap = store.snapshot()

    rs = snap["topics"]["robot_state"]
    assert rs["names"] == ["j0", "j1", "j2"]
    assert rs["positions"] == [0.0, 0.5, -0.25]
    assert rs["limits_lo"] == [-1.0, -1.5, -2.0]
    assert rs["limits_hi"] == [1.0, 1.5, 2.0]

    # Identity card latches the slow-changing hal attrs.
    assert snap["identity"]["openral.hal.adapter"] == "so100"
    assert snap["identity"]["openral.hal.robot.model"] == "so100_follower"


def test_hal_read_state_error_span_does_not_clear_joint_state() -> None:
    """An error-path hal.read_state span must not blank previously stored joint state.

    When read_state() raises inside the lifecycle node the span closes before
    record_joint_state() runs — so it carries no joint attributes.  A plain
    dict.update() with None values would overwrite good names/positions and the
    dashboard card would revert to "waiting for hal.read_state".
    """
    store = TelemetryStore()
    # First span: successful read — populates the joint card.
    store.ingest_spans(
        _wrap(
            [
                _make_span(
                    "hal.read_state",
                    attrs={
                        "openral.hal.adapter": "so100",
                        "openral.hal.joint.names": ["j0", "j1", "j2"],
                        "openral.hal.joint.positions": [0.1, 0.2, 0.3],
                        "openral.hal.joint.velocities": [0.0, 0.0, 0.0],
                    },
                )
            ]
        )
    )
    before = store.snapshot()["topics"]["robot_state"]
    assert before["names"] == ["j0", "j1", "j2"]
    assert before["positions"] == [0.1, 0.2, 0.3]

    # Second span: error path — no joint attributes (read_state raised).
    store.ingest_spans(
        _wrap(
            [
                _make_span(
                    "hal.read_state",
                    attrs={"openral.hal.adapter": "so100"},
                )
            ]
        )
    )
    after = store.snapshot()["topics"]["robot_state"]
    # Joint data must be preserved — not overwritten with None.
    assert after["names"] == ["j0", "j1", "j2"], after
    assert after["positions"] == [0.1, 0.2, 0.3], after


def test_hal_send_action_populates_commands_topic() -> None:
    store = TelemetryStore()
    span = _make_span(
        "hal.send_action",
        attrs={
            "openral.hal.adapter": "so100",
            "openral.hal.control_mode": "joint_position",
            "openral.hal.action.next": [0.1, 0.4, -0.2],
            "openral.hal.action.dim": 3,
            "openral.hal.action.horizon": 50,
            "openral.hal.action.applied": True,
            "openral.hal.gripper.position": 0.65,
        },
    )
    store.ingest_spans(_wrap([span]))
    cmd = store.snapshot()["topics"]["commands"]
    assert cmd["next_row"] == [0.1, 0.4, -0.2]
    assert cmd["dim"] == 3
    assert cmd["horizon"] == 50
    assert cmd["applied"] is True
    assert cmd["gripper_position"] == 0.65


def test_world_state_snapshot_populates_world_state_topic() -> None:
    store = TelemetryStore()
    span = _make_span(
        "world_state.snapshot",
        attrs={
            "openral.world_state.components_stale": 0,
            "openral.world_state.has_latched_error": False,
            "openral.world_state.battery_pct": 87.5,
            "openral.world_state.diagnostics_keys": ["joint_state", "cam_top"],
            "openral.world_state.diagnostics_values": ["ok", "stale"],
            "openral.hal.ee.pose.gripper": [0.3, 0.0, 0.45, 0.0, 0.0, 0.0, 1.0],
            "openral.hal.ee.names": ["gripper"],
        },
    )
    store.ingest_spans(_wrap([span]))
    ws = store.snapshot()["topics"]["world_state"]
    assert ws["components_stale"] == 0
    assert ws["has_latched_error"] is False
    assert ws["battery_pct"] == 87.5
    assert ws["diagnostics"] == {"joint_state": "ok", "cam_top": "stale"}
    assert ws["ee_poses"]["gripper"] == [0.3, 0.0, 0.45, 0.0, 0.0, 0.0, 1.0]


def test_sensors_read_latest_per_camera_entries_and_thumb_persistence() -> None:
    store = TelemetryStore()
    span_with_thumb = _make_span(
        "sensors.read_latest",
        attrs={
            "openral.sensors.source": "cam_top",
            "openral.sensors.modality": "rgb",
            "openral.sensors.encoding": "rgb8",
            "openral.sensors.width": 128,
            "openral.sensors.height": 96,
            "openral.sensors.channels": 3,
            "openral.sensors.age_ms": 12.4,
            "openral.sensors.thumbnail_jpeg_b64": "AAA",
        },
    )
    span_without_thumb = _make_span(
        "sensors.read_latest",
        attrs={
            "openral.sensors.source": "cam_top",
            "openral.sensors.modality": "rgb",
            "openral.sensors.encoding": "rgb8",
            "openral.sensors.age_ms": 8.1,
        },
    )
    store.ingest_spans(_wrap([span_with_thumb, span_without_thumb]))
    cam = store.snapshot()["topics"]["perception"]["cameras"]["cam_top"]
    # Thumbnail persisted across the no-thumb update
    assert cam["thumbnail_jpeg_b64"] == "AAA"
    # Most-recent age wins
    assert cam["age_ms"] == 8.1
    assert cam["modality"] == "rgb"


def test_safety_check_ledger_keeps_one_entry_per_check() -> None:
    store = TelemetryStore()
    s1 = _make_span(
        "safety.check",
        attrs={"safety.check_name": "ee_speed", "safety.severity": "info"},
    )
    s2 = _make_span(
        "safety.check",
        attrs={"safety.check_name": "workspace_box", "safety.severity": "warn"},
    )
    s3 = _make_span(
        "safety.check",
        attrs={"safety.check_name": "ee_speed", "safety.severity": "warn"},
    )
    store.ingest_spans(_wrap([s1, s2, s3]))
    ledger = store.snapshot()["topics"]["safety"]["checks"]
    assert set(ledger.keys()) == {"ee_speed", "workspace_box"}
    # Latest-wins for ee_speed
    assert ledger["ee_speed"]["severity"] == "warn"
    assert ledger["workspace_box"]["severity"] == "warn"


def test_system_gauges_populate_system_topic() -> None:
    store = TelemetryStore()
    rm = ResourceMetrics(
        resource=_resource({"service.name": "ral"}),
        scope_metrics=[
            ScopeMetrics(
                metrics=[
                    Metric(
                        name="openral.system.cpu.utilization_pct",
                        unit="%",
                        sum=SumProto(
                            aggregation_temporality=AggregationTemporality.AGGREGATION_TEMPORALITY_CUMULATIVE,
                            is_monotonic=False,
                            data_points=[NumberDataPoint(as_double=42.0)],
                        ),
                    ),
                    Metric(
                        name="openral.system.gpu.utilization_pct",
                        unit="%",
                        sum=SumProto(
                            aggregation_temporality=AggregationTemporality.AGGREGATION_TEMPORALITY_CUMULATIVE,
                            is_monotonic=False,
                            data_points=[
                                NumberDataPoint(
                                    as_double=88.0,
                                    attributes=_attrs(
                                        {
                                            "openral.system.gpu.index": 0,
                                            "openral.system.gpu.name": "RTX 4090",
                                        }
                                    ),
                                )
                            ],
                        ),
                    ),
                    Metric(
                        name="openral.system.gpu.memory_used_mb",
                        unit="MBy",
                        sum=SumProto(
                            aggregation_temporality=AggregationTemporality.AGGREGATION_TEMPORALITY_CUMULATIVE,
                            is_monotonic=False,
                            data_points=[
                                NumberDataPoint(
                                    as_double=18432.0,
                                    attributes=_attrs(
                                        {
                                            "openral.system.gpu.index": 0,
                                            "openral.system.gpu.name": "RTX 4090",
                                        }
                                    ),
                                )
                            ],
                        ),
                    ),
                ]
            )
        ],
    )
    store.ingest_metrics([rm])
    sys = store.snapshot()["topics"]["system"]
    assert sys["cpu_util_pct"] == 42.0
    assert sys["gpus"][0]["util_pct"] == 88.0
    assert sys["gpus"][0]["memory_used_mb"] == 18432.0
    assert sys["gpus"][0]["name"] == "RTX 4090"


def test_trace_anchor_carries_latest_trace_id() -> None:
    store = TelemetryStore()
    store.ingest_spans(_wrap([_make_span("rskill.execute")]))
    snap = store.snapshot()
    assert snap["topics"]["trace"]["latest_trace_id"] == "07" * 16


def test_rskill_chunk_inference_populates_inference_card_and_engine_identity() -> None:
    """The Inference card and the engine·device Identity field both wire off
    ``rskill.chunk_inference`` (semconv.SPAN_RSKILL_CHUNK_INFERENCE) — the
    name the ``inference_span`` helper emits. Routing the card off the older
    ``skill.chunk_inference`` name left it stuck on "waiting…".
    """
    store = TelemetryStore()
    span = _make_span(
        "rskill.chunk_inference",
        attrs={
            "inference.kind": "foreground",
            "inference.chunk_index": 0,
            "inference.chunk_size": 50,
            "inference.engine": "torch",
            "inference.device": "cuda:0",
        },
    )
    store.ingest_spans(_wrap([span]))
    snap = store.snapshot()

    # Headline Inference card is populated (not None / "waiting").
    inf_card = snap["cards"]["inference"]
    assert inf_card["attrs"]["inference.chunk_size"] == 50
    # Topic bucket carries the engine/device for the card detail.
    inf_topic = snap["topics"]["inference"]
    assert inf_topic["engine"] == "torch"
    assert inf_topic["device"] == "cuda:0"
    # engine·device Identity field latches regardless of span family.
    assert snap["identity"]["inference.engine"] == "torch"
    assert snap["identity"]["inference.device"] == "cuda:0"


def test_action_horizon_latches_into_identity_from_send_action() -> None:
    """The Identity card's "action horizon" field latches
    ``openral.hal.action.horizon`` (semconv.HAL_ACTION_HORIZON), which rides
    in on every ``hal.send_action`` span — the value the dashboard previously
    looked for under the never-emitted ``openral.skill.action_horizon`` key.
    """
    store = TelemetryStore()
    store.ingest_spans(
        _wrap(
            [
                _make_span(
                    "hal.send_action",
                    attrs={
                        "openral.hal.control_mode": "joint_position",
                        "openral.hal.action.next": [0.1, 0.2],
                        "openral.hal.action.dim": 2,
                        "openral.hal.action.horizon": 50,
                        "openral.hal.action.applied": True,
                    },
                )
            ]
        )
    )
    assert store.snapshot()["identity"]["openral.hal.action.horizon"] == 50


def test_safety_kernel_latches_into_identity_from_safety_check() -> None:
    """The Identity card's "safety kernel" field latches ``safety.kernel``
    (semconv.SAFETY_KERNEL) off ``safety.check`` spans — emitted by the
    Python passthrough node as "passthrough" and by the C++ kernel as "cpp". The dashboard
    previously read the never-emitted ``openral.safety.kernel`` key.
    """
    store = TelemetryStore()
    store.ingest_spans(
        _wrap(
            [
                _make_span(
                    "safety.check",
                    attrs={
                        "safety.check_name": "null",
                        "safety.severity": "info",
                        "safety.kernel": "null",
                    },
                )
            ]
        )
    )
    assert store.snapshot()["identity"]["safety.kernel"] == "null"


def test_reasoner_tick_populates_reasoner_topic_with_mission() -> None:
    """A reasoner.tick span feeds the Reasoner/Mission card, including the
    mission ``reasoner.mission_json`` task queue (decoded to a dict)."""
    import json

    from openral_reasoner.mission import MissionState

    mission = MissionState(["pick the bowl", "place the butter"])
    mission.record_attempt(rskill_id="smolvla-libero")
    mission.complete_active("success=0.91")  # t1 done, t2 now active

    store = TelemetryStore()
    span = _make_span(
        "reasoner.tick",
        attrs={
            "reasoner.tick.idx": 7,
            "reasoner.tool": "execute_rskill",
            "reasoner.rskill_id": "smolvla-libero",
            "reasoner.model": "claude-opus-4-8",
            "reasoner.mission_json": json.dumps(mission.to_summary()),
        },
    )
    store.ingest_spans(_wrap([span]))

    reasoner = store.snapshot()["topics"]["reasoner"]
    assert reasoner["tool"] == "execute_rskill"
    assert reasoner["tick_idx"] == 7
    mission_snap = reasoner["mission"]
    assert mission_snap["max_attempts"] == 3
    assert mission_snap["max_dispatches"] == 10
    assert [t["status"] for t in mission_snap["tasks"]] == ["done", "active"]
    # The card's per-task budget is failures of max_attempts, not dispatches (#562).
    assert [(t["attempts"], t["failures"]) for t in mission_snap["tasks"]] == [(1, 0), (0, 0)]
    assert mission_snap["tasks"][0]["verdict"] == "success=0.91"


def test_reasoner_tick_without_mission_leaves_mission_none() -> None:
    """A bare-goal deploy emits no ``reasoner.mission_json``; the slot stays None
    rather than raising."""
    store = TelemetryStore()
    store.ingest_spans(_wrap([_make_span("reasoner.tick", attrs={"reasoner.tick.idx": 1})]))
    assert store.snapshot()["topics"]["reasoner"]["mission"] is None


# ── event-log severity banding ────────────────────────────────────────────────


def test_per_tick_spans_land_in_the_debug_band() -> None:
    """30 Hz spans must not drown the Event Log's INFO view.

    Before this banding every span appended at `info`, so on a real 30 Hz arm
    `hal.read_state` was ~99% of the rows and every lifecycle line scrolled
    past in well under a second.
    """
    store = TelemetryStore()
    store.ingest_spans(
        _wrap(
            [
                _make_span("hal.read_state", attrs={"openral.hal.adapter": "so100"}),
                _make_span("hal.send_action", attrs={"openral.hal.adapter": "so100"}),
                _make_span("sensors.read_latest", attrs={"openral.sensors.sensor_id": "top"}),
            ]
        )
    )
    events = store.snapshot()["events"]
    per_tick = [
        e
        for e in events
        if e["kind"] in {"hal.read_state", "hal.send_action", "sensors.read_latest"}
    ]
    assert len(per_tick) == 3
    assert {e["severity"] for e in per_tick} == {"debug"}


def test_non_per_tick_spans_stay_info() -> None:
    """Only the per-tick stream is demoted; lifecycle spans keep their INFO band."""
    store = TelemetryStore()
    store.ingest_spans(_wrap([_make_span("rskill.configure", attrs={"openral.rskill.id": "x/y"})]))
    events = [e for e in store.snapshot()["events"] if e["kind"] == "rskill.configure"]
    assert events and events[0]["severity"] == "info"


def test_rskill_execute_is_debug_because_the_name_is_per_tick_too() -> None:
    """One name, two rates — so it cannot be a headline.

    `rskill_runner_node` opens a `rskill.execute` per dispatched goal, but
    `rSkillBase.step()` opens one per *tick*. Measured on a live deploy sim:
    promoting it put 60 rows into a 20 s window, reproducing the exact flood
    the allow-list exists to prevent.
    """
    store = TelemetryStore()
    store.ingest_spans(_wrap([_make_span("rskill.execute", attrs={"openral.rskill.id": "x/y"})]))
    events = [e for e in store.snapshot()["events"] if e["kind"] == "rskill.execute"]
    assert events and events[0]["severity"] == "debug"


def test_the_thirty_hz_spans_the_deny_list_missed_are_also_debug() -> None:
    """Four more span families tick at the control rate, and all were `info`.

    The original deny-list named only `hal.read_state` / `hal.send_action` /
    `sensors.read_latest`. These four tick just as fast — `world_state.snapshot`
    once per runner tick, `safety.check` once per candidate action chunk from
    three separate emitters — so the Event Log's INFO view was still ~120
    rows/s and the 200-slot ring still cycled in under two seconds.
    """
    store = TelemetryStore()
    missed = [
        "world_state.snapshot",
        "rskill.tick",
        "safety.check",
        "rskill.chunk_inference",
    ]
    store.ingest_spans(_wrap([_make_span(name) for name in missed]))

    events = {e["kind"]: e for e in store.snapshot()["events"] if e["kind"] in set(missed)}

    assert set(events) == set(missed)
    assert {e["severity"] for e in events.values()} == {"debug"}


def test_an_unrecognised_span_defaults_to_debug() -> None:
    """New spans are quiet until deliberately promoted.

    This is the point of inverting the rule: a deny-list makes "noisy" the
    thing you have to remember to declare, and that memory failed four times.
    """
    store = TelemetryStore()
    store.ingest_spans(_wrap([_make_span("some.brand.new.span")]))
    events = [e for e in store.snapshot()["events"] if e["kind"] == "some.brand.new.span"]
    assert events and events[0]["severity"] == "debug"


def test_bringup_spans_stay_info() -> None:
    """Lifecycle transitions are rare and are the point of the bringup trace.

    A `deploy.bringup` row per node is exactly what an operator needs when a
    deploy is slow to come up — the case that previously had no telemetry at
    all, only launch-file comments claiming "~6 s, or ~27 s on a cold
    robocasa kitchen".
    """
    store = TelemetryStore()
    store.ingest_spans(_wrap([_make_span("deploy.bringup")]))
    events = [e for e in store.snapshot()["events"] if e["kind"] == "deploy.bringup"]
    assert events and events[0]["severity"] == "info"


def test_bringup_row_names_the_node_that_held_the_graph_up() -> None:
    """The row must answer "which node", not just "something took 6 s".

    This is why there is no separate bringup panel: the Event Log row is
    already the whole answer.
    """
    store = TelemetryStore()
    store.ingest_spans(
        _wrap(
            [
                _make_span(
                    "deploy.bringup",
                    duration_ms=6203.4,
                    attrs={
                        "openral.bringup.node": "openral_hal_so100",
                        "openral.bringup.transition": "on_configure",
                        "openral.bringup.result": "SUCCESS",
                    },
                )
            ]
        )
    )
    title = next(e for e in store.snapshot()["events"] if e["kind"] == "deploy.bringup")["title"]
    assert "openral_hal_so100" in title
    assert "on_configure" in title
    assert "6203.4ms" in title


def test_bringup_spans_keep_each_nodes_last_transition() -> None:
    """`topics.lifecycle` holds the newest transition per node for the prompt bar.

    The console disables its prompt bar when the reasoner's last transition failed
    (e.g. on_configure without an API key), instead of accepting a prompt that
    nothing will read.
    """

    def bringup(node: str, transition: str, result: str) -> Span:
        return _make_span(
            "deploy.bringup",
            attrs={
                "openral.bringup.node": node,
                "openral.bringup.transition": transition,
                "openral.bringup.result": result,
            },
        )

    store = TelemetryStore()
    store.ingest_spans(
        _wrap(
            [
                bringup("openral_reasoner", "on_configure", "SUCCESS"),
                bringup("openral_reasoner", "on_activate", "FAILURE"),
                bringup("openral_hal_openarm", "on_configure", "SUCCESS"),
            ]
        )
    )
    lifecycle = store.snapshot()["topics"]["lifecycle"]
    assert lifecycle["openral_reasoner"]["transition"] == "on_activate"
    assert lifecycle["openral_reasoner"]["result"] == "FAILURE"
    assert lifecycle["openral_hal_openarm"]["result"] == "SUCCESS"


def test_an_older_bringup_span_arriving_late_never_replaces_a_newer_one() -> None:
    """Spans can arrive out of order; the newest transition by time is the one kept."""

    def bringup(result: str, end_ns: int) -> Span:
        span = _make_span(
            "deploy.bringup",
            attrs={
                "openral.bringup.node": "openral_reasoner",
                "openral.bringup.transition": "on_activate",
                "openral.bringup.result": result,
            },
        )
        span.start_time_unix_nano = end_ns - 1_000_000
        span.end_time_unix_nano = end_ns
        return span

    now = time.time_ns()
    store = TelemetryStore()
    store.ingest_spans(_wrap([bringup("FAILURE", now)]))
    store.ingest_spans(_wrap([bringup("SUCCESS", now - 5_000_000_000)]))
    assert store.snapshot()["topics"]["lifecycle"]["openral_reasoner"]["result"] == "FAILURE"


def test_detect_probe_spans_stay_info() -> None:
    """`detect.probe.*` is a handful of one-shot rows, not a stream."""
    store = TelemetryStore()
    store.ingest_spans(_wrap([_make_span("detect.probe.gpu")]))
    events = [e for e in store.snapshot()["events"] if e["kind"] == "detect.probe.gpu"]
    assert events and events[0]["severity"] == "info"


def test_errored_per_tick_span_still_reports_error() -> None:
    """A failing read_state must NOT be hidden in the debug band."""
    store = TelemetryStore()
    span = _make_span("hal.read_state", attrs={"openral.hal.adapter": "so100"})
    span.status.code = Status.STATUS_CODE_ERROR
    store.ingest_spans(_wrap([span]))
    events = [e for e in store.snapshot()["events"] if e["kind"] == "hal.read_state"]
    assert events and events[0]["severity"] == "error"


def test_a_rare_info_row_survives_the_debug_flood() -> None:
    """Demoting the per-tick spans is not enough on its own.

    Measured on a live `deploy sim`: the 200-slot main ring held 193
    `hal.read_state` rows — ~7 s of history at 30 Hz — so a `deploy.bringup`
    or `rskill.execute` row was evicted within seconds of being emitted.
    Only the ERROR bringup row survived, because errors were the only thing
    mirrored into the protected lane. An info row that cannot outlive the
    flood is no more useful than one that was never emitted.
    """
    store = TelemetryStore()
    store.ingest_spans(
        _wrap(
            [
                _make_span(
                    "deploy.bringup",
                    attrs={
                        "openral.bringup.node": "openral_hal_so100",
                        "openral.bringup.transition": "on_activate",
                    },
                )
            ]
        )
    )

    # Two full main rings of per-tick debug traffic.
    for _ in range(4):
        store.ingest_spans(_wrap([_make_span("hal.read_state") for _ in range(100)]))

    kinds = [e["kind"] for e in store.snapshot()["events"]]
    assert "deploy.bringup" in kinds, (
        "the bringup row was evicted by routine debug traffic — an operator "
        "debugging a slow start would never see which node held the graph up"
    )
