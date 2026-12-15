"""Unit tests for ``openral_reasoner.ContextRenderer``.

Real Pydantic schemas + real ContextRenderer — no mocks. Tests assert
deterministic rendering, rolling-buffer behaviour, and the drain-once
contract for the prompt buffer.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from openral_core import (
    CollisionEvidence,
    JointState,
    ObjectDetection2D,
    ObjectsMetadata,
    Pose6D,
    RobotDescription,
    TimeoutEvidence,
    WorldState,
)
from openral_observability.failure_bus import KIND_COLLISION
from openral_reasoner import (
    ContextRenderer,
    FailureEventRecord,
    MissionState,
    PerceptionEventRecord,
    PromptRecord,
)
from openral_reasoner.context import ExecutionEventRecord, _summarise_evidence_json

#: A real ``FailureTrigger.evidence_json`` captured from the C++ safety kernel's
#: REACTIVE (measured-state) collision check — see the sibling ``.SOURCE.txt``.
_KERNEL_REACTIVE_EVIDENCE = (
    Path(__file__).parent / "fixtures" / "kernel_reactive_collision_evidence.json"
)


def _world_state() -> WorldState:
    """Build a realistic WorldState for rendering tests."""
    return WorldState(
        stamp_ns=1_700_000_000_000_000_000,
        joint_state=JointState(
            name=["j1", "j2", "j3"],
            position=[0.1, -0.2, 0.3],
            stamp_ns=1_700_000_000_000_000_000,
        ),
        ee_poses={
            "gripper": Pose6D(
                xyz=(0.3, 0.0, 0.2),
                quat_xyzw=(0.0, 0.0, 0.0, 1.0),
                frame_id="base_link",
            ),
        },
        diagnostics={"hal": "ok", "sensors": "warn"},
        battery_pct=87.5,
    )


def test_renders_empty_when_no_state() -> None:
    """An empty renderer produces the five section headers + '(none)' filler."""
    text = ContextRenderer().render(world_state=None)
    for header in ("## WORLD_STATE", "## EXECUTION", "## FAILURES", "## PERCEPTION", "## PROMPTS"):
        assert header in text
    assert "(no snapshot yet)" in text
    assert text.count("(none)") == 4  # executions, failures, perception, prompts


def test_clear_failures_drops_failure_context_and_bumps_seq() -> None:
    """E-stop reset clears stale failure/execution context before the next prompt."""
    r = ContextRenderer()
    r.append_failure(
        FailureEventRecord(
            source="safety",
            kind=4,
            severity=2,
            evidence_json='{"reason":"e-stop aborted the motion"}',
            rskill_id="OpenRAL/rskill-smolvla-so101-eraser_place",
            trace_id="0123456789abcdef",
            stamp_ns=1,
        )
    )
    r.append_execution(
        ExecutionEventRecord(
            rskill_id="OpenRAL/rskill-smolvla-so101-eraser_place",
            outcome="failed",
            summary="aborted by e-stop",
            reflection=None,
            stamp_ns=2,
        )
    )
    seq_before = r.seq
    assert "e-stop aborted the motion" in r.render(world_state=None)
    assert "aborted by e-stop" in r.render(world_state=None)

    r.clear_failures()

    text = r.render(world_state=None)
    assert "e-stop aborted the motion" not in text
    assert "aborted by e-stop" not in text
    assert r.seq == seq_before + 1


def test_renders_world_state_joint_positions() -> None:
    """Joint state lands as ``name=±value`` pairs in sorted order."""
    r = ContextRenderer()
    text = r.render(world_state=_world_state())
    assert "joint_state:" in text
    assert "j1=+0.100" in text
    assert "j2=-0.200" in text
    assert "j3=+0.300" in text


def test_renders_diagnostics_and_battery() -> None:
    """diagnostics and battery_pct land in the WorldState block."""
    text = ContextRenderer().render(world_state=_world_state())
    assert "battery_pct: 87.5" in text
    assert "diagnostics:" in text
    assert "hal=ok" in text and "sensors=warn" in text


def test_renders_ee_pose() -> None:
    """End-effector pose lands as ``ee_pose[<name>]: xyz=... rpy=...``."""
    text = ContextRenderer().render(world_state=_world_state())
    assert "ee_pose[gripper]:" in text
    assert "xyz=(+0.300,+0.000,+0.200)" in text
    assert "frame=base_link" in text


def test_renders_detected_scene_objects() -> None:
    """Lifted scene objects surface one entry per instance in ``scene_objects[<frame>]``.

    Lets the LLM map a goal noun ("baguette") onto a detected label ("bread")
    instead of only learning "not in memory" (#14). Never deduped by label: two
    breads must read as two, flagged under ``repeated_labels`` so the LLM names
    each by its memory id.
    """
    from openral_core import DetectedObject

    ws = WorldState(
        stamp_ns=1_700_000_000_000_000_000,
        joint_state=JointState(name=["j1"], position=[0.0], stamp_ns=1_700_000_000_000_000_000),
        detected_objects=[
            DetectedObject(
                label="bread",
                confidence=0.81,
                pose=Pose6D(
                    xyz=(4.83, -1.00, 0.94), quat_xyzw=(0.0, 0.0, 0.0, 1.0), frame_id="map"
                ),
                bbox_3d=(4.78, -1.05, 0.90, 4.88, -0.95, 0.98),
                track_id=7,
            ),
            DetectedObject(
                label="banana",
                confidence=0.74,
                pose=Pose6D(
                    xyz=(4.92, -1.13, 1.42), quat_xyzw=(0.0, 0.0, 0.0, 1.0), frame_id="map"
                ),
            ),
            DetectedObject(
                label="bread",
                confidence=0.66,
                pose=Pose6D(
                    xyz=(4.50, -0.70, 0.93), quat_xyzw=(0.0, 0.0, 0.0, 1.0), frame_id="map"
                ),
            ),
        ],
    )
    text = ContextRenderer().render(world_state=ws)
    scene_line = next(line for line in text.splitlines() if line.startswith("scene_objects[map]:"))
    assert scene_line == (
        "scene_objects[map]: banana@(+4.92,-1.13,+1.42), bread@(+4.50,-0.70,+0.93), "
        "bread@(+4.83,-1.00,+0.94) size=(0.10,0.10,0.08) track=7"
    )
    assert "repeated_labels: bread" in text
    assert "repeated_labels: bread —" in text  # the unique banana is not flagged


def test_renders_spatial_memory_instance_ids() -> None:
    """Two same-label memory nodes render with their ids — what object_id takes."""
    from openral_core import DetectedObject, SceneGraph, SpatialNode, SpatialNodeKind

    def node(node_id: str, x: float) -> SpatialNode:
        return SpatialNode(
            node_id=node_id,
            kind=SpatialNodeKind.OBJECT,
            label="box",
            pose=Pose6D(xyz=(x, 0.1, 0.05), quat_xyzw=(0.0, 0.0, 0.0, 1.0), frame_id="map"),
            bbox_3d=(x - 0.05, 0.05, 0.0, x + 0.05, 0.15, 0.1),
            first_seen_ns=1,
            last_seen_ns=2,
        )

    place = SpatialNode(
        node_id="kitchen",
        kind=SpatialNodeKind.PLACE,
        label="kitchen",
        pose=Pose6D(xyz=(0.0, 0.0, 0.0), quat_xyzw=(0.0, 0.0, 0.0, 1.0), frame_id="map"),
        first_seen_ns=1,
        last_seen_ns=1,
    )
    r = ContextRenderer()
    seq = r.seq
    r.set_spatial_memory(SceneGraph(nodes=[node("obj_box_2", 0.5), node("obj_box_1", 0.3), place]))
    assert r.seq == seq  # advisory snapshot; ingest jitter must not wake the LLM
    ws = WorldState(
        stamp_ns=1,
        joint_state=JointState(name=["j1"], position=[0.0], stamp_ns=1),
        detected_objects=[
            DetectedObject(
                label="box",
                confidence=0.9,
                pose=Pose6D(xyz=(x, 0.1, 0.05), quat_xyzw=(0.0, 0.0, 0.0, 1.0), frame_id="map"),
            )
            for x in (0.3, 0.5)
        ],
    )
    text = r.render(world_state=ws)
    assert (
        "memory_objects[map]: box id=obj_box_1@(+0.30,+0.10,+0.05) size=(0.10,0.10,0.10), "
        "box id=obj_box_2@(+0.50,+0.10,+0.05) size=(0.10,0.10,0.10)"
    ) in text
    assert "kitchen" not in text  # only OBJECT nodes are graspable instances
    assert "repeated_labels: box" in text
    # A node not believed present says so (issue #636); a present one renders as before.
    from openral_core import ObjectBeliefState

    gone = node("obj_box_2", 0.5).model_copy(update={"state": ObjectBeliefState.ABSENT})
    r.set_spatial_memory(SceneGraph(nodes=[gone, node("obj_box_1", 0.3)]))
    text = r.render(world_state=ws)
    assert "id=obj_box_1@(+0.30,+0.10,+0.05) size=(0.10,0.10,0.10)," in text
    assert "id=obj_box_2@(+0.50,+0.10,+0.05) size=(0.10,0.10,0.10) [absent]" in text
    r.set_spatial_memory(None)
    assert "memory_objects[" not in r.render(world_state=ws)
    # A live-list object the memory has not confirmed (restored) is marked too.
    restored = ws.model_copy(
        update={
            "detected_objects": [
                ws.detected_objects[0].model_copy(update={"existence": 0.5}),
                ws.detected_objects[1].model_copy(update={"existence": 0.9}),
            ]
        }
    )
    line = next(
        ln for ln in r.render(world_state=restored).splitlines() if ln.startswith("scene_objects")
    )
    assert (
        line == "scene_objects[map]: box@(+0.30,+0.10,+0.05) [uncertain], box@(+0.50,+0.10,+0.05)"
    )


def test_failure_buffer_rolls_at_capacity() -> None:
    """Buffer capacity drops the oldest entries; render shows only the latest N."""
    r = ContextRenderer(buffer_size=2)
    for i in range(5):
        r.append_failure(
            FailureEventRecord(
                source="hal",
                kind=0,
                severity=1,
                evidence_json="",
                rskill_id=f"skill_{i}",
                trace_id="0123456789abcdef",
                stamp_ns=i,
            ),
        )
    assert len(r.failures) == 2
    text = r.render(world_state=None)
    assert "skill_3" in text
    assert "skill_4" in text
    assert "skill_0" not in text


def test_failure_render_summarises_evidence() -> None:
    """A real TimeoutEvidence evidence_json is summarised inline."""
    evidence = TimeoutEvidence(operation="skill.step", deadline_s=0.1, elapsed_s=0.2)
    r = ContextRenderer()
    r.append_failure(
        FailureEventRecord(
            source="rskill",
            kind=0,
            severity=2,
            evidence_json=evidence.model_dump_json(),
            rskill_id="pick_cube",
            trace_id="cafe1234deadbeef",
            stamp_ns=0,
        ),
    )
    text = r.render(world_state=None)
    assert "skill.step" in text
    assert "deadline_s" in text


def test_failure_render_summarises_kernel_reactive_collision_evidence() -> None:
    """A REAL kernel reactive-collision payload takes the STRUCTURED path.

    ``_summarise_evidence_json`` falls back to ``evidence=<raw-json-truncated>``
    when the payload doesn't decode against the ``FailureEvidence`` discriminator.
    The kernel's reactive check reports ``horizon_step: -1``, which the schema
    used to reject, so the reasoner saw a raw dump instead of decoded fields.
    Pins the structured path: sorted ``model_dump()`` (no ``kind`` key), not the
    verbatim publisher JSON.
    """
    payload = _KERNEL_REACTIVE_EVIDENCE.read_text(encoding="utf-8").strip()
    # Sanity: the fixture really is the kernel's reactive shape.
    assert json.loads(payload)["horizon_step"] == CollisionEvidence.REACTIVE_HORIZON_STEP

    summary = _summarise_evidence_json(payload)
    # Collision actors, signed distance and phase survive the prompt budget.
    assert '"link_a": "ee"' in summary
    assert '"link_b_or_object": "voxel_189"' in summary
    assert '"min_distance_m": -0.05' in summary
    assert '"check": "measured"' in summary
    assert "+joint_positions_rad[0]" in summary
    # The structured path drops the discriminator; the raw fallback would keep it.
    assert '"kind"' not in summary
    assert '"horizon_step": -1' in summary

    r = ContextRenderer()
    r.append_failure(
        FailureEventRecord(
            source="safety",
            kind=KIND_COLLISION,
            severity=3,
            evidence_json=payload,
            rskill_id="reactive_evidence_skill",
            trace_id="0af7651916cd43dd8448eb211c80319c",
            stamp_ns=0,
        ),
    )
    rendered = r.render(world_state=None)
    assert '"link_a": "ee"' in rendered
    assert '"horizon_step": -1' in rendered


def test_failure_summary_keeps_identities_for_the_shipped_predictive_fixture() -> None:
    """The REAL kernel payload in ``tests/unit/fixtures/`` keeps its identities.

    Regression: an earlier fix dropped the joint vector only past a 48-char
    budget (a proxy for the wrong property). This fixture's 2-dof predictive
    payload renders at 41 chars, under that threshold, yet still evicted
    ``link_a`` — the exclusion is by role, not by length.
    """
    payload = (
        Path(__file__).parent / "fixtures" / "kernel_predictive_collision_evidence.json"
    ).read_text(encoding="utf-8")

    summary = _summarise_evidence_json(payload)
    assert '"link_a": "ee"' in summary
    assert '"link_b_or_object": "voxel_269"' in summary
    assert "0.29982877677088093" not in summary
    assert summary.endswith(" +joint_positions_rad[2]")


def test_failure_summary_discloses_an_empty_joint_vector_rather_than_hiding_it() -> None:
    """``[0]`` is disclosed like any other count (CLAUDE.md §1.4).

    "Present but empty" is what a record predating #187 looks like, and a
    reader has to be able to tell that from "the schema never had this field".
    """
    ev = CollisionEvidence(
        collision_kind="world",
        link_a="ee",
        link_b_or_object="voxel_189",
        horizon_step=-1,
        min_distance_m=-0.05,
    )
    assert _summarise_evidence_json(ev.model_dump_json()).endswith(" +joint_positions_rad[0]")


def test_failure_summary_keeps_identities_when_evidence_carries_a_joint_vector() -> None:
    """A 7-dof adjudication vector must not push the identities off the line.

    ``joint_positions_rad`` sorts before ``link_a`` and at ``max_digits10``
    renders ~130 chars on its own, the entire 120-char truncation budget —
    rendered inline it would take ``link_a``/``link_b_or_object``/
    ``min_distance_m`` with it, leaving the replanning ladder (``ReasonerCore``)
    a joint vector and no idea what collided. Disclosed as a count after the
    truncation instead, never inside it.
    """
    payload = CollisionEvidence(
        collision_kind="self",
        link_a="panda_link2",
        link_b_or_object="panda_link5",
        horizon_step=5,
        min_distance_m=-0.00534,
        joint_positions_rad=[
            0.29982877677088093,
            -1.2524345104800854,
            0.1234567890123456,
            -2.3456789012345678,
            0.0987654321098765,
            1.8765432109876543,
            0.5432109876543210,
        ],
    ).model_dump_json()

    summary = _summarise_evidence_json(payload)
    assert '"link_a": "panda_link2"' in summary
    assert '"link_b_or_object": "panda_link5"' in summary
    assert '"collision_kind": "self"' in summary
    assert '"horizon_step": 5' in summary
    # Dropped from the object, disclosed as a shape after it.
    assert "0.29982877677088093" not in summary
    assert summary.endswith(" +joint_positions_rad[7]")


def test_prompts_drain_once() -> None:
    """drain_prompts() empties the prompt buffer (pull-once semantics)."""
    r = ContextRenderer()
    r.append_prompt(PromptRecord(text="pick", metadata_json="", stamp_ns=0))
    r.append_prompt(PromptRecord(text="place", metadata_json="", stamp_ns=1))
    assert len(r.prompts) == 2
    drained = r.drain_prompts()
    assert [p.text for p in drained] == ["pick", "place"]
    assert len(r.prompts) == 0


def test_perception_buffer_renders_per_kind() -> None:
    """Each perception event renders as ``[kind] text`` on its own line."""
    r = ContextRenderer()
    r.append_perception(
        PerceptionEventRecord(
            kind="motion",
            text="motion magnitude=0.030 on cam0",
            metadata_json="",
            stamp_ns=0,
        ),
    )
    r.append_perception(
        PerceptionEventRecord(
            kind="scene_change",
            text="scene_change distance=0.700 on cam0",
            metadata_json="",
            stamp_ns=1,
        ),
    )
    text = r.render(world_state=None)
    assert "[motion] motion magnitude=0.030" in text
    assert "[scene_change] scene_change distance=0.700" in text


def test_high_priority_prompt_overtakes_queued_auto_prompts() -> None:
    """A human-source prompt drains before queued auto-prompts."""
    r = ContextRenderer()
    # Auto cascade priority 10 (the reasoner's own EmitPromptTool cascade).
    r.append_prompt(
        PromptRecord(
            text="auto: keep going",
            metadata_json='{"source": "auto", "priority": 10}',
            stamp_ns=0,
        ),
    )
    r.append_prompt(
        PromptRecord(
            text="auto: second cascade",
            metadata_json='{"source": "auto", "priority": 10}',
            stamp_ns=1,
        ),
    )
    # Human source priority 100 — should drain first even though it
    # arrived after the two auto prompts.
    r.append_prompt(
        PromptRecord(
            text="operator: STOP and pick the blue cube",
            metadata_json='{"source": "cli", "priority": 100}',
            stamp_ns=2,
        ),
    )
    drained = [p.text for p in r.drain_prompts()]
    assert drained == [
        "operator: STOP and pick the blue cube",
        "auto: keep going",
        "auto: second cascade",
    ]


def test_priority_extracted_from_metadata_json_when_default_on_record() -> None:
    """When PromptRecord.priority is left at the default, metadata_json wins."""
    r = ContextRenderer()
    r.append_prompt(
        PromptRecord(
            text="cli: priority via metadata",
            metadata_json='{"source": "cli", "priority": 100}',
            stamp_ns=0,
        ),
    )
    drained = r.drain_prompts()
    assert drained[0].priority == 100


def test_explicit_priority_on_record_wins_over_metadata_json() -> None:
    """An explicit ``priority`` field on the record overrides metadata_json."""
    r = ContextRenderer()
    r.append_prompt(
        PromptRecord(
            text="explicit",
            metadata_json='{"priority": 1}',  # ignored
            stamp_ns=0,
            priority=42,  # honoured
        ),
    )
    drained = r.drain_prompts()
    assert drained[0].priority == 42


def test_buffer_eviction_drops_lowest_priority_first() -> None:
    """A high-priority prompt never gets dropped to make room for a low-priority one."""
    r = ContextRenderer(buffer_size=2)
    r.append_prompt(
        PromptRecord(
            text="critical",
            metadata_json='{"priority": 100}',
            stamp_ns=0,
        ),
    )
    r.append_prompt(
        PromptRecord(
            text="low-1",
            metadata_json='{"priority": 10}',
            stamp_ns=1,
        ),
    )
    r.append_prompt(
        PromptRecord(
            text="low-2",
            metadata_json='{"priority": 10}',
            stamp_ns=2,
        ),
    )
    texts = [p.text for p in r.drain_prompts()]
    # The critical prompt stays; one of the low-priority prompts is
    # evicted to enforce buffer_size=2.
    assert "critical" in texts
    assert len(texts) == 2


def test_render_is_deterministic_for_identical_input() -> None:
    """Same input → byte-identical output (no clock leaks, no dict iter order)."""
    r1 = ContextRenderer()
    r2 = ContextRenderer()
    for r in (r1, r2):
        r.append_prompt(PromptRecord(text="hello", metadata_json="", stamp_ns=0))
        r.append_failure(
            FailureEventRecord(
                source="rskill",
                kind=4,
                severity=2,
                evidence_json="",
                rskill_id="x",
                trace_id="0123456789abcdef",
                stamp_ns=0,
            ),
        )
    assert r1.render(world_state=_world_state()) == r2.render(world_state=_world_state())


# ── seq counter for heartbeat_idle suppression ────────────────────────────────


def test_seq_increments_on_every_append() -> None:
    """Every successful append_* bumps the seq counter.

    ReasonerCore reads ``seq`` to decide whether a heartbeat tick can
    be suppressed (no event since last tick → byte-identical context
    → wasted LLM call).
    """
    r = ContextRenderer()
    assert r.seq == 0
    r.append_prompt(PromptRecord(text="a", metadata_json="", stamp_ns=0))
    assert r.seq == 1
    r.append_failure(
        FailureEventRecord(
            source="rskill",
            kind=0,
            severity=2,
            evidence_json="",
            rskill_id="x",
            trace_id="",
            stamp_ns=0,
        ),
    )
    assert r.seq == 2
    r.append_perception(
        PerceptionEventRecord(kind="motion", text="moved", metadata_json="", stamp_ns=0),
    )
    assert r.seq == 3


def test_seq_is_not_reset_by_drain_prompts() -> None:
    """drain_prompts() clears the buffer but the renderer has still 'seen' the prompt.

    The seq counter is monotonic: it represents *what the renderer
    has observed*, not *what is in the buffer*. ReasonerCore relies
    on that invariant to keep the heartbeat-idle gate from firing
    after a successful tick has drained the prompt that arrived
    between the previous tick and this one.
    """
    r = ContextRenderer()
    r.append_prompt(PromptRecord(text="a", metadata_json="", stamp_ns=0))
    seq_before = r.seq
    r.drain_prompts()
    assert r.seq == seq_before


# ── mission (## MISSION) rendering ────────────────────────────────────────────


def test_no_mission_omits_section() -> None:
    r = ContextRenderer()
    assert "## MISSION" not in r.render(world_state=None)


def test_empty_mission_omits_section() -> None:
    r = ContextRenderer()
    r.set_mission(MissionState.from_prompt("   "))  # no tasks
    assert "## MISSION" not in r.render(world_state=None)


def test_set_mission_renders_active_task_and_bumps_seq() -> None:
    r = ContextRenderer()
    seq_before = r.seq
    r.set_mission(MissionState(["pick the bowl", "place the butter"]))
    # A new goal is an event — it must wake an idle heartbeat.
    assert r.seq == seq_before + 1
    out = r.render(world_state=None)
    assert "## MISSION" in out
    assert "▶ t1: pick the bowl" in out
    assert "1 pending task(s)" in out  # t2 still pending


def test_advance_mission_completes_and_activates_next_and_bumps_seq() -> None:
    r = ContextRenderer()
    r.set_mission(MissionState(["pick the bowl", "place the butter"]))
    seq_before = r.seq
    nxt = r.advance_mission(done=True, verdict="success=0.92")
    # Advancing the queue is an event — the new active task wakes the reasoner.
    assert r.seq == seq_before + 1
    assert nxt is not None and nxt.text == "place the butter"
    out = r.render(world_state=None)
    assert "✓ t1: pick the bowl [success=0.92]" in out
    assert "▶ t2: place the butter" in out


def test_advance_mission_abandons_on_done_false() -> None:
    r = ContextRenderer()
    r.set_mission(MissionState(["hard task", "easy task"]))
    r.advance_mission(done=False, verdict="ladder exhausted: stalled@0.73")
    out = r.render(world_state=None)
    assert "✗ t1: hard task" in out
    assert "▶ t2: easy task" in out


def test_advance_mission_with_no_mission_is_noop() -> None:
    r = ContextRenderer()
    seq_before = r.seq
    assert r.advance_mission(done=True, verdict="x") is None
    assert r.seq == seq_before  # no mission → no bump


def test_mission_property_exposes_state_for_in_place_bookkeeping() -> None:
    r = ContextRenderer()
    r.set_mission(MissionState(["a", "b"]))
    # The node records attempts in place (non-waking bookkeeping).
    mission = r.mission
    assert mission is not None
    mission.record_attempt(rskill_id="OpenRAL/rskill-smolvla-franka_panda-libero_spatial")
    active = mission.active()
    assert active is not None and active.attempts == 1
    assert "attempts=1" in r.render(world_state=None)


def test_mission_finishes_when_last_task_completed() -> None:
    r = ContextRenderer()
    r.set_mission(MissionState.from_prompt("only task"))
    assert r.advance_mission(done=True, verdict="success=0.95") is None
    assert r.mission is not None and r.mission.is_complete()
    out = r.render(world_state=None)
    assert "✓ t1: only task" in out


def _in_view() -> ObjectsMetadata:
    """A camera-space ObjectsMetadata with stable det_ids."""
    return ObjectsMetadata(
        sensor_id="top",
        model_id="omdet-turbo-indoor",
        frame_width=640,
        frame_height=480,
        detections=[
            ObjectDetection2D(
                label="milk", confidence=0.9, bbox_xyxy=(402, 211, 432, 261), det_id=0
            ),
            ObjectDetection2D(
                label="ketchup", confidence=0.8, bbox_xyxy=(370, 230, 406, 272), det_id=1
            ),
        ],
    )


def test_in_view_line_rendered_in_world_state() -> None:
    """set_in_view surfaces a camera-space `in_view[<cam>]` line with ids+px."""
    r = ContextRenderer()
    r.set_in_view(_in_view())
    out = r.render(world_state=_world_state())
    assert "in_view[top]: #0 milk @px(417,236), #1 ketchup @px(388,251)" in out


def test_in_view_renders_before_first_world_state_snapshot() -> None:
    """The enumeration is depth-free and may arrive before any WorldState."""
    r = ContextRenderer()
    r.set_in_view(_in_view())
    out = r.render(world_state=None)
    assert "(no snapshot yet)" in out
    assert "in_view[top]: #0 milk" in out


def test_set_in_view_bumps_seq_and_clears() -> None:
    """A new detection snapshot is an event (wakes a heartbeat); None clears the line."""
    r = ContextRenderer()
    seq0 = r.seq
    r.set_in_view(_in_view())
    assert r.seq > seq0
    r.set_in_view(None)
    assert "in_view" not in r.render(world_state=_world_state())


def _located_basket() -> ObjectsMetadata:
    """An open-vocab locate hit for the goal noun the fixed indoor vocab misses."""
    return ObjectsMetadata(
        sensor_id="top",
        model_id="omdet-turbo-locator",
        frame_width=640,
        frame_height=480,
        detections=[
            ObjectDetection2D(label="basket", confidence=0.6, bbox_xyxy=(100, 300, 200, 400)),
        ],
    )


def test_note_located_survives_continuous_in_view_clobber() -> None:
    """A goal noun confirmed via open-vocab locate_in_view (``basket``) must persist
    on the ``located`` line even after the fixed-vocab continuous detector
    overwrites ``in_view`` (which never carries ``basket``), so the LLM can
    decompose/dispatch instead of re-locating."""
    r = ContextRenderer()
    r.note_located(_located_basket())
    assert "located[top]: basket @px(150,350)" in r.render(world_state=_world_state())
    # Continuous detector clobbers in_view with its clutter — basket NOT in it.
    r.set_in_view(_in_view())
    out = r.render(world_state=_world_state())
    assert "in_view[top]: #0 milk" in out  # continuous line present
    assert "located[top]: basket @px(150,350)" in out  # sticky hit survives the clobber


def test_note_located_latest_wins_and_bumps_seq() -> None:
    """A re-confirmed label updates its bbox (latest wins); a hit wakes a heartbeat."""
    r = ContextRenderer()
    seq0 = r.seq
    r.note_located(_located_basket())
    assert r.seq > seq0
    moved = ObjectsMetadata(
        sensor_id="top",
        model_id="omdet-turbo-locator",
        frame_width=640,
        frame_height=480,
        detections=[
            ObjectDetection2D(label="basket", confidence=0.7, bbox_xyxy=(0, 0, 100, 100)),
        ],
    )
    r.note_located(moved)
    out = r.render(world_state=_world_state())
    assert "located[top]: basket @px(50,50)" in out
    assert out.count("basket @px") == 1  # one entry, not two
    # None / empty is a no-op.
    seq1 = r.seq
    r.note_located(None)
    assert r.seq == seq1


def test_collision_summary_preserves_long_actor_and_obstacle_names() -> None:
    """Long payload IDs must not evict the other actor or predicted phase."""
    robot = RobotDescription.from_yaml(str(Path(__file__).parents[2] / "robots/openarm/robot.yaml"))
    joint = next(j for j in robot.joints if j.name == "left_joint7")
    payload = json.loads(_KERNEL_REACTIVE_EVIDENCE.read_text(encoding="utf-8"))
    payload.update(
        link_a=joint.child_link,
        link_b_or_object="voxel_285076" + "_" * 300,
        horizon_step=5,
    )
    summary = _summarise_evidence_json(json.dumps(payload))
    assert joint.child_link in summary
    assert "voxel_285076" in summary
    assert "..." in summary
    assert '"check": "predicted"' in summary
    assert '"min_distance_m": -0.05' in summary


def test_collision_summary_never_shows_the_not_evaluated_sentinel_as_a_depth() -> None:
    """A contact-force-gate stop measured no distance: the kernel writes its sentinel."""
    payload = json.loads(_KERNEL_REACTIVE_EVIDENCE.read_text(encoding="utf-8"))
    payload.update(
        link_a="attached:sim:obj_main",
        link_b_or_object="force:sim:cab_1_left_group_main",
        min_distance_m=-sys.float_info.max,
    )
    summary = _summarise_evidence_json(json.dumps(payload))
    assert '"min_distance_m": "not_evaluated"' in summary
    assert "e+308" not in summary
    assert "force:sim:cab_1_left_group_main" in summary


def test_collision_summary_retains_workspace_and_payload_denial_details() -> None:
    """Replanning gets the actual denial and ambiguity, not just a voxel number."""
    payload = json.loads(_KERNEL_REACTIVE_EVIDENCE.read_text(encoding="utf-8"))
    payload.update(
        link_a="openarm_left_link7",
        workspace_denial_reason="cell_unexplained",
        workspace_contact_active=True,
        grasp_exemption_active=False,
        sweep_min_distance_m=-0.00761643,
        payload_evidence_kind="pinch_fallback",
        payload_evidence_ref="ambiguous:trk:3,trk:4",
    )
    summary = _summarise_evidence_json(json.dumps(payload))
    assert '"workspace_denial_reason": "cell_unexplained"' in summary
    assert '"payload_evidence_ref": "ambiguous:trk:3,trk:4"' in summary
    assert '"link_a": "openarm_left_link7"' in summary
    assert '"link_b_or_object": "voxel_189"' in summary
    assert '"sweep_min_distance_m": -0.00761643' in summary


def test_collision_summary_labels_voxel_coordinates_with_the_robot_base_frame() -> None:
    """The kernel's voxel grid is the manifest's ``base_frame``; the prompt names it.

    The schema keeps its ``world_`` wire names; only the rendered keys change, and they
    carry the robot's actual ``base_frame`` in the prompt's ``[<frame>]`` convention, so
    a reasoner cannot read a cell 0.61 m ahead of an OpenArm as map position
    (0.61, 0.07, 0.73), nor as a ``base_footprint`` point the robot does not have.
    """
    robot = RobotDescription.from_yaml(str(Path(__file__).parents[2] / "robots/openarm/robot.yaml"))
    payload = json.loads(_KERNEL_REACTIVE_EVIDENCE.read_text(encoding="utf-8"))
    payload.update(
        world_grid_origin_m=[-0.825, -0.825, -0.825],
        world_cell_center_m=[0.6096, 0.0721, 0.7275],
    )
    r = ContextRenderer()
    r.set_robot_model("openarm", base_frame=robot.base_frame)
    r.append_failure(
        FailureEventRecord(
            source="safety",
            kind=KIND_COLLISION,
            severity=2,
            evidence_json=json.dumps(payload),
            rskill_id="",
            trace_id="",
            stamp_ns=1,
        )
    )
    line = next(x for x in r.render(world_state=None).splitlines() if "voxel_189" in x)
    fields, _ = json.JSONDecoder().raw_decode(line.split("evidence=", 1)[1])
    assert fields["cell_center_m[openarm_base]"] == [0.6096, 0.0721, 0.7275]
    assert fields["grid_origin_m[openarm_base]"] == [-0.825, -0.825, -0.825]
    assert not any(k.startswith("world_") or "base_footprint" in k for k in fields)
    # No manifest loaded: still not a world/map key, and no invented frame name.
    bare = _summarise_evidence_json(json.dumps(payload))
    assert "cell_center_m[robot base frame]" in bare
