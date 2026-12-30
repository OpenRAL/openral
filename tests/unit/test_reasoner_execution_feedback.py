"""Tests for reasoner execution feedback + reflection.

Covers:
- ``reflect_on_failure`` /
  ``reflect_on_retry_cap`` (deterministic hints).
- ``ContextRenderer`` ``## EXECUTION`` section:
  success + failure feedback, the Reflexion hint on failures, ``seq`` bump, and
  section ordering.
- Issue #353: ``reflect_on_grasp_miss`` and the per-hand ``[grasp_miss]`` line a
  ``KIND_GRASP_OUTCOME`` miss opens and an ``attach`` for that hand closes, on the real
  bimanual OpenArm manifest's hands.

Run with:
    uv run pytest tests/unit/test_reasoner_execution_feedback.py -v
"""

from __future__ import annotations

from typing import Literal

from openral_core import (
    CollisionEvidence,
    ControllerEvidence,
    GraspOutcomeEvidence,
    HumanEvidence,
    PerceptionStaleEvidence,
    RobotDescription,
    RSkillAction,
    TimeoutEvidence,
)
from openral_observability.failure_bus import (
    KIND_GRASP_OUTCOME,
    SEVERITY_FAIL,
    SEVERITY_INFO,
    SEVERITY_WARN,
)
from openral_reasoner.context import (
    ContextRenderer,
    ExecutionEventRecord,
    FailureEventRecord,
    reflect_on_failure,
    reflect_on_grasp_miss,
    reflect_on_retry_cap,
    reflect_on_reward_plateau,
)
from openral_reasoner.mission import MissionState
from openral_reasoner.palette import RSkillToolEntry, ToolPalette


def test_reflect_on_failure_branches() -> None:
    assert "infeasible" in reflect_on_failure("aborted", "joint limit hit")
    assert "re-check" in reflect_on_failure("canceled", "operator cancel")
    assert "timed out" in reflect_on_failure("failed", "deadline exceeded after 5s")
    assert "timed out" in reflect_on_failure("error", "inference TIMEOUT")
    # Generic failure → "don't repeat the same call".
    assert "different skill" in reflect_on_failure("failed", "grasp slipped")


def test_reflect_on_failure_prefers_the_typed_timed_out_flag() -> None:
    """``timed_out`` (from the typed failure_kind) overrides the prose probe.

    The default ``None`` keeps the deprecated substring path for callers with no
    typed kind; an explicit flag wins in BOTH directions, so a reason that merely
    mentions a deadline no longer forces the timeout hint.
    """
    # Explicit True on prose that says nothing about time.
    assert "timed out" in reflect_on_failure("aborted", "joint limit hit", timed_out=True)
    # Explicit False on prose that would have tripped the substring probe.
    hint = reflect_on_failure("aborted", "deadline for the grasp was tight", timed_out=False)
    assert "timed out" not in hint
    assert "infeasible" in hint


def test_reflect_on_failure_picks_the_hint_from_the_typed_kind_and_evidence() -> None:
    """The typed ``failure_kind`` (and, for a stop, its evidence) decides the next step.

    A stale-perception abort is transient: retry the same skill, not "infeasible here".
    A collision stop says change the approach; a stop with no kernel report is an
    operator e-stop, which a human must reset.
    """
    stale = reflect_on_failure(
        "aborted", "tick 441 was not applied", failure_kind="FAILURE_PERCEPTION_STALE"
    )
    assert "retry the same skill" in stale and "infeasible" not in stale
    collision = CollisionEvidence(
        collision_kind="world",
        link_a="openarm_left_finger_pair",
        link_b_or_object="voxel_285184",
        min_distance_m=-0.0167,
        horizon_step=0,
    ).model_dump_json()
    stop = reflect_on_failure(
        "aborted", "safety_estop:...", failure_kind="FAILURE_SAFETY_ESTOP", evidence_json=collision
    )
    assert "collision" in stop and "change the approach" in stop
    # A kernel latch is sticky: nothing runs until an operator resets it.
    assert "until an operator resets it" in stop
    # No voxel coordinates in the evidence: no hint about how to read them.
    assert "map position" not in stop
    located = reflect_on_failure(
        "aborted",
        "safety_estop:...",
        failure_kind="FAILURE_SAFETY_ESTOP",
        evidence_json=CollisionEvidence.model_validate_json(collision)
        .model_copy(update={"world_cell_center_m": (0.61, 0.07, 0.73)})
        .model_dump_json(),
    )
    # The kernel's voxel coordinates are robot-frame (named in the brackets), never map.
    assert "cell_center_m[<frame>]" in located and "not a map position" in located
    assert "robot base" not in located
    operator = reflect_on_failure(
        "aborted", "safety_estop:...", failure_kind="FAILURE_SAFETY_ESTOP"
    )
    assert "human resets it" in operator
    assert "different skill" in reflect_on_failure(
        "aborted", "bad manifest", failure_kind="FAILURE_CONFIG_ERROR"
    )
    # A kind with no hint of its own keeps the outcome-state default.
    assert "re-check" in reflect_on_failure(
        "canceled", "operator cancel", failure_kind="FAILURE_CANCELLED"
    )


def test_a_stop_by_a_human_or_the_deadman_asks_for_a_human_not_a_new_motion() -> None:
    """Operator, hardware e-stop and deadman reports also arrive on /openral/failure/safety.

    Their stops are not the commanded motion's fault: the hint must not say "change
    what was commanded", and a self-collision must not say "clear the obstacle".
    """

    def stop(evidence: str) -> str:
        return reflect_on_failure(
            "aborted",
            "safety_estop:...",
            failure_kind="FAILURE_SAFETY_ESTOP",
            evidence_json=evidence,
        )

    human = stop(HumanEvidence(actor="hardware_estop", reason="button").model_dump_json())
    assert "human resets it" in human and "change what was commanded" not in human
    deadman = stop(
        TimeoutEvidence(
            operation="deadman.heartbeat", deadline_s=0.5, elapsed_s=0.9
        ).model_dump_json()
    )
    assert "re-arm" in deadman and "change what was commanded" not in deadman
    own = stop(
        CollisionEvidence(
            collision_kind="self",
            link_a="openarm_left_link5",
            link_b_or_object="openarm_body_link0",
            min_distance_m=-0.004,
            horizon_step=0,
        ).model_dump_json()
    )
    assert "self-collision" in own and "clear the obstacle" not in own


def test_a_stop_against_an_unmeasured_payload_says_the_bound_may_be_the_cause() -> None:
    """Spark restock (pro#51): an ATTACH with no tracked object carries the jaw-stroke box
    (``pinch_fallback``); it hit the robot's own base while the real carton cleared it. The
    hint must not read as a motion that hits the robot or a world obstacle."""
    hint = reflect_on_failure(
        "aborted",
        "safety_estop:...",
        failure_kind="FAILURE_SAFETY_ESTOP",
        evidence_json=CollisionEvidence(
            collision_kind="self",
            link_a="attached:pinch:right_gripper@12083333964",
            link_b_or_object="openarm_body_link0",
            min_distance_m=-0.0001,
            horizon_step=0,
            payload_evidence_kind="pinch_fallback",
            payload_evidence_ref="untracked_grasp",
        ).model_dump_json(),
    )
    assert "never measured" in hint and "re-grasp" in hint
    assert "until an operator resets it" in hint
    assert "self-collision" not in hint and "clear the obstacle" not in hint


def test_a_stop_against_a_peer_robot_names_the_other_robot() -> None:
    """#767: a hit on another robot's grid (ADR-0137) is not a world obstacle to clear; the
    hint says wait for the other robot, and still that the stop stays latched."""
    hint = reflect_on_failure(
        "aborted",
        "safety_estop:...",
        failure_kind="FAILURE_SAFETY_ESTOP",
        evidence_json=CollisionEvidence(
            collision_kind="peer",
            link_a="openarm_left_ee_base_link",
            link_b_or_object="peer_voxel_303044",
            min_distance_m=-0.0424,
            horizon_step=0,
        ).model_dump_json(),
    )
    assert "another robot" in hint and "until an operator resets it" in hint
    assert "clear the obstacle" not in hint and "self-collision" not in hint


def test_an_unmeasured_payload_against_a_peer_robot_still_says_wait_for_it() -> None:
    """#767 review: a carried stand-in hitting a peer cell must not get only the re-grasp
    hint; the wait-for-the-other-robot guidance stays, and the stand-in is named."""
    hint = reflect_on_failure(
        "aborted",
        "safety_estop:...",
        failure_kind="FAILURE_SAFETY_ESTOP",
        evidence_json=CollisionEvidence(
            collision_kind="peer",
            link_a="attached:pinch:right_gripper@12083333964",
            link_b_or_object="peer_voxel_303044",
            min_distance_m=-0.01,
            horizon_step=0,
            payload_evidence_kind="pinch_fallback",
            payload_evidence_ref="untracked_grasp",
        ).model_dump_json(),
    )
    assert "another robot" in hint and "wait for the other robot" in hint
    assert "stand-in" in hint and "until an operator resets it" in hint
    assert "re-grasp" not in hint and "clear the obstacle" not in hint


def test_a_stalled_clock_is_not_reported_as_a_stuck_skill() -> None:
    """A ``clock_stalled`` deadline miss means the stack stopped, not the skill."""
    stalled = TimeoutEvidence(
        operation="rskill.execute:clock_stalled", deadline_s=120.0, elapsed_s=31.0
    ).model_dump_json()
    hint = reflect_on_failure(
        "aborted", "clock_stalled: ...", timed_out=True, evidence_json=stalled
    )
    assert "clock stopped" in hint and "different skill" not in hint
    exceeded = TimeoutEvidence(
        operation="rskill.execute:deadline_exceeded", deadline_s=120.0, elapsed_s=121.0
    ).model_dump_json()
    assert "timed out" in reflect_on_failure(
        "aborted", "deadline_exceeded: ...", timed_out=True, evidence_json=exceeded
    )


def test_a_timeout_held_up_by_a_refused_payload_names_the_payload() -> None:
    """The runner's ``command_refused``: a deadline miss whose evidence names its cause."""
    evidence = ControllerEvidence(controller_name="safety_kernel", state="drop_payload_world")
    hint = reflect_on_failure(
        "aborted",
        "command_refused: ...",
        timed_out=True,
        evidence_json=evidence.model_dump_json(),
    )
    assert "place or release it" in hint and "clock stopped" not in hint


def test_a_runtime_fault_with_a_known_cause_does_not_say_retry() -> None:
    """``ControllerEvidence.state`` names a cause no retry fixes: OOM, a kernel overflow, ..."""

    def runtime(state: str) -> str:
        evidence = ControllerEvidence(controller_name="safety_kernel", state=state)
        return reflect_on_failure(
            "aborted",
            "...",
            failure_kind="FAILURE_RUNTIME_ERROR",
            evidence_json=evidence.model_dump_json(),
        )

    assert "ran out of memory" in runtime("gpu_out_of_memory")
    assert "not armed" in runtime("drop_envelope_unconfigured")
    assert "capacity" in runtime("drop_voxel_overflow")
    assert "a few seconds" in runtime("deadman_absent")
    for state in ("gpu_out_of_memory", "drop_envelope_unconfigured", "drop_voxel_overflow"):
        assert "retry once" not in runtime(state), state
    # An unknown state, or no evidence, keeps the kind's own hint.
    assert "retry once" in runtime("some_new_state")
    assert "retry once" in reflect_on_failure(
        "aborted", "...", failure_kind="FAILURE_RUNTIME_ERROR"
    )


def test_a_failed_skill_line_shows_its_evidence() -> None:
    """``ExecutionEventRecord.evidence_json`` renders as an ``evidence=…`` summary."""
    evidence = PerceptionStaleEvidence(
        sensor_id="/openral/world_state_fast", staleness_ms=7012.0, threshold_ms=500.0
    ).model_dump_json()
    r = ContextRenderer()
    r.append_execution(
        ExecutionEventRecord(
            rskill_id="openral/restock",
            outcome="failed",
            summary="ROSPerceptionStale: tick 441 was not applied within 8 s",
            reflection="retry",
            stamp_ns=1,
            evidence_json=evidence,
        )
    )
    out = r.render(world_state=None)
    assert '"sensor_id": "/openral/world_state_fast"' in out and '"staleness_ms": 7012.0' in out


def test_reflect_on_reward_plateau_says_change_approach_not_shorten() -> None:
    """A reward-plateau (policy ran, reward says not done) must nudge a
    DIFFERENT approach, not a shorter-horizon subdivide (the timeout hint) or a
    blind repeat. A direct replanning probe showed those two wrong signals produce
    repeat/subdivide; this one produces a genuine replan."""
    hint = reflect_on_reward_plateau(0.48)
    assert "0.48" in hint  # carries the evidence
    assert "different approach" in hint.lower()
    assert "do not" in hint.lower() and "same instruction" in hint.lower()
    # must NOT recommend the wrong moves for a clean-execution reward failure
    assert "shorter-horizon" not in hint.lower()
    assert "subdivide" not in hint.lower() or "not " in hint.lower()


def test_reflect_on_retry_cap_names_tool_and_cap() -> None:
    hint = reflect_on_retry_cap("execute_rskill__grasp", 3)
    assert "execute_rskill__grasp" in hint
    assert "3+" in hint
    assert "exhausted" in hint


def _openarm_hands() -> list[tuple[str, str, str]]:
    """``(gripper joint, jaw link, attach link)`` per hand of the real bimanual OpenArm."""
    description = RobotDescription.from_yaml("robots/openarm/robot.yaml")
    hands = [
        (joint.name, joint.child_link, joint.parent_link)
        for joint in description.joints
        if joint.role == "gripper"
    ]
    assert len(hands) == 2, hands
    return hands


def _grasp_outcome(
    hand: tuple[str, str, str],
    outcome: Literal["miss", "attach"],
    *,
    misses: int,
    target_id: str = "cell:pick_box",
    severity: int = SEVERITY_FAIL,
    stamp_ns: int = 1,
) -> FailureEventRecord:
    """The ``FailureTrigger`` the HAL bridge publishes, as ``_on_failure`` records it."""
    joint, jaw, attach = hand
    evidence = GraspOutcomeEvidence(
        outcome=outcome,
        gripper_joint=joint,
        jaw_link=jaw,
        hand_link=attach,
        consecutive_misses=misses,
        target_id=target_id,
        short_of_command=0.031,
        settle_spread=0.0004,
    )
    return FailureEventRecord(
        source="hal",
        kind=KIND_GRASP_OUTCOME,
        severity=severity,
        evidence_json=evidence.model_dump_json(),
        rskill_id="restock_pick",
        trace_id="",
        stamp_ns=stamp_ns,
    )


def test_reflect_on_grasp_miss_names_hand_target_and_the_levers() -> None:
    """The hint carries the evidence and points at what execute_rskill can change."""
    hint = reflect_on_grasp_miss("openarm_left_finger_pair", "cell:pick_box", 0.031)
    for part in ("openarm_left_finger_pair", "'cell:pick_box'", "0.031", "nothing was attached"):
        assert part in hint
    for lever in ("grasp_target.object_id", "grasp_target.contact_links", "different skill"):
        assert lever in hint
    assert "identical execute_rskill" in hint  # not a blind repeat
    assert "in a row" not in hint  # a first miss is not called a pattern
    repeated = reflect_on_grasp_miss("openarm_left_finger_pair", "", None, consecutive_misses=3)
    assert "3 misses in a row on this hand for this target" in repeated
    assert "keep missing this target, abandon it" in hint
    assert "an undeclared target" in repeated and "unknown" in repeated


def test_a_grasp_miss_opens_a_reflection_line_for_that_hand() -> None:
    """Issue #353: one ``[grasp_miss]`` line per hand, naming its jaw link and target."""
    left, _right = _openarm_hands()
    r = ContextRenderer()
    seq0 = r.seq
    r.append_failure(_grasp_outcome(left, "miss", misses=1))
    assert r.seq == seq0 + 1
    out = r.render(world_state=None)
    execution = out[out.index("## EXECUTION") : out.index("## FAILURES")]
    assert (
        f"[grasp_miss] hand={left[1]} target=cell:pick_box misses=1 — reflect: "
        f"{reflect_on_grasp_miss(left[1], 'cell:pick_box', 0.031)}"
    ) in execution
    # The event itself is still on the failure buffer, like every other kind.
    assert "[hal] kind=GRASP_OUTCOME severity=FAIL" in out


def test_the_next_miss_on_a_hand_replaces_its_line() -> None:
    """A hand has one open miss: the latest, with its running count."""
    left, _right = _openarm_hands()
    r = ContextRenderer()
    r.append_failure(_grasp_outcome(left, "miss", misses=1, stamp_ns=1))
    r.append_failure(_grasp_outcome(left, "miss", misses=2, stamp_ns=2))
    out = r.render(world_state=None)
    assert out.count("[grasp_miss]") == 1
    assert "misses=2" in out and "2 misses in a row" in out


def test_an_attach_closes_only_that_hands_miss() -> None:
    """The recovery ATTACH (``outcome="attach"``) drops its own hand's line, not the other's."""
    left, right = _openarm_hands()
    r = ContextRenderer()
    r.append_failure(_grasp_outcome(left, "miss", misses=1))
    r.append_failure(_grasp_outcome(right, "miss", misses=1, target_id="", severity=SEVERITY_WARN))
    out = r.render(world_state=None)
    assert f"hand={left[1]}" in out and f"hand={right[1]} target=-" in out
    r.append_failure(_grasp_outcome(left, "attach", misses=1, severity=SEVERITY_INFO))
    out = r.render(world_state=None)
    assert f"[grasp_miss] hand={left[1]}" not in out
    assert f"[grasp_miss] hand={right[1]}" in out


def test_open_grasp_misses_drop_on_an_estop_clear_and_a_task_change() -> None:
    """A miss is about the active task: an e-stop clear or a new task makes it stale."""
    left, right = _openarm_hands()
    r = ContextRenderer()
    r.append_failure(_grasp_outcome(left, "miss", misses=1))
    r.clear_failures()
    assert "[grasp_miss]" not in r.render(world_state=None)

    r.set_mission(MissionState(["pick the carton", "place it in the tote"]))
    r.append_failure(_grasp_outcome(right, "miss", misses=1))
    assert "[grasp_miss]" in r.render(world_state=None)
    r.advance_mission(done=False, verdict="abandoned after misses")
    assert "[grasp_miss]" not in r.render(world_state=None)

    r.append_failure(_grasp_outcome(right, "miss", misses=1))
    r.set_mission(MissionState(["restock the shelf"]))
    assert "[grasp_miss]" not in r.render(world_state=None)


def test_re_setting_the_same_mission_keeps_open_grasp_misses() -> None:
    """``decompose_mission``'s subdivide path re-sets the same mission to bump ``seq``."""
    left, _right = _openarm_hands()
    r = ContextRenderer()
    mission = MissionState(["pick the carton"])
    r.set_mission(mission)
    r.append_failure(_grasp_outcome(left, "miss", misses=1))
    seq = r.seq
    r.set_mission(mission)
    assert r.seq == seq + 1
    assert f"[grasp_miss] hand={left[1]}" in r.render(world_state=None)


def test_a_malformed_grasp_outcome_only_buffers() -> None:
    """A payload the union rejects opens nothing; it still shows raw on the failure line."""
    r = ContextRenderer()
    r.append_failure(
        FailureEventRecord(
            source="hal",
            kind=KIND_GRASP_OUTCOME,
            severity=SEVERITY_FAIL,
            evidence_json='{"kind": "grasp_outcome", "outcome": "miss"}',
            rskill_id="",
            trace_id="",
            stamp_ns=1,
        )
    )
    out = r.render(world_state=None)
    assert "[grasp_miss]" not in out
    assert "evidence=" in out


def test_execution_section_renders_success_and_failure() -> None:
    r = ContextRenderer()
    seq0 = r.seq
    r.append_execution(ExecutionEventRecord("grasp", "ok", "trace=abc12345", None, stamp_ns=1))
    r.append_execution(
        ExecutionEventRecord(
            "grasp",
            "failed",
            "object not in gripper",
            reflection=reflect_on_failure("failed", "object not in gripper"),
            stamp_ns=2,
        )
    )
    assert r.seq == seq0 + 2  # each completed skill is an event
    out = r.render(world_state=None)
    assert "## EXECUTION" in out
    assert "[ok] skill=grasp: trace=abc12345" in out
    assert "[failed] skill=grasp: object not in gripper — reflect:" in out
    # Snapshot accessor.
    assert len(r.executions) == 2 and r.executions[0].outcome == "ok"


def test_execution_section_ordered_after_world_state_before_failures() -> None:
    r = ContextRenderer()
    out = r.render(world_state=None)
    assert "## EXECUTION" in out
    assert out.index("## WORLD_STATE") < out.index("## EXECUTION") < out.index("## FAILURES")
    # Empty buffer renders the explicit placeholder.
    assert "## EXECUTION\n(none)" in out


def _two_skill_palette() -> ToolPalette:
    """A real two-entry palette: one skill that will break, one that won't."""
    return ToolPalette(
        skills=(
            RSkillToolEntry(
                rskill_id="broken",
                description="broken sidecar",
                actions=(RSkillAction.PICK,),
            ),
            RSkillToolEntry(
                rskill_id="healthy",
                description="healthy policy",
                actions=(RSkillAction.PICK,),
            ),
        )
    )


def test_permanent_skill_failure_removes_only_that_skill() -> None:
    """A broken sidecar is not offered again, but runtime failures remain retryable.

    Classification is on the typed ``failure_kind`` uint8 now, not the prose.
    """
    import pytest

    pytest.importorskip("rclpy")
    msgs = pytest.importorskip("openral_msgs.action")
    from openral_reasoner_ros.reasoner_node import _palette_without, _permanent_failure_reason

    result_cls = msgs.ExecuteRskill.Result
    palette = _two_skill_palette()

    for permanent in (result_cls.FAILURE_CONFIG_ERROR, result_cls.FAILURE_CAPABILITY_MISMATCH):
        assert _permanent_failure_reason(permanent) is not None
        filtered = _palette_without(palette, {"broken"})
        assert filtered.execute_rskill_ids == frozenset({"healthy"})
        assert tuple(skill.rskill_id for skill in filtered.skills) == ("healthy",)

    # Retryable kinds — and the "unclassified" FAILURE_NONE — leave the palette alone.
    for retryable in (
        result_cls.FAILURE_RUNTIME_ERROR,
        result_cls.FAILURE_DEADLINE_MISSED,
        result_cls.FAILURE_SAFETY_ESTOP,
        result_cls.FAILURE_PERCEPTION_STALE,
        result_cls.FAILURE_PLANNING_ERROR,
        result_cls.FAILURE_CANCELLED,
        result_cls.FAILURE_OBJECT_NOT_FOUND,
        result_cls.FAILURE_UNKNOWN,
        result_cls.FAILURE_NONE,
    ):
        assert _permanent_failure_reason(retryable) is None


def test_gpu_out_of_memory_retires_the_skill() -> None:
    """A load/forward OOM is not retried: the skill leaves the palette like a config error.

    Any other runtime fault (or no evidence, or malformed evidence) stays retryable.
    """
    import pytest

    pytest.importorskip("rclpy")
    msgs = pytest.importorskip("openral_msgs.action")
    from openral_core import ControllerEvidence
    from openral_reasoner_ros.reasoner_node import _permanent_failure_reason

    runtime = msgs.ExecuteRskill.Result.FAILURE_RUNTIME_ERROR

    def evidence(state: str) -> str:
        return ControllerEvidence(controller_name="rskill_runner", state=state).model_dump_json()

    assert _permanent_failure_reason(runtime, evidence("gpu_out_of_memory")) == "gpu_out_of_memory"
    for retryable in (
        evidence("quantization_mismatch"),
        "",
        "not json",
        "[1]",
        '{"state": []}',
        '{"state": {}}',
    ):
        assert _permanent_failure_reason(runtime, retryable) is None


def test_rskill_failure_kind_reads_the_typed_field() -> None:
    """A real ``ExecuteRskill.Result`` is classified by its uint8, not its prose."""
    import pytest

    pytest.importorskip("rclpy")
    msgs = pytest.importorskip("openral_msgs.action")
    from openral_reasoner_ros.reasoner_node import _rskill_failure_kind

    result_cls = msgs.ExecuteRskill.Result
    result = result_cls()
    result.success = False
    result.failure_kind = result_cls.FAILURE_CAPABILITY_MISMATCH
    # Prose that would have been classified differently by the old prefix match.
    result.failure_reason = "ROSConfigError: this string must not win"
    assert _rskill_failure_kind(result) == result_cls.FAILURE_CAPABILITY_MISMATCH


def test_rskill_failure_kind_falls_back_to_prose_for_old_results() -> None:
    """A pre-``failure_kind`` producer (uint8 left at 0) is still classified.

    Deprecated-in-place path: a runner built against the older IDL sends
    ``failure_kind == FAILURE_NONE`` on a failed result, so the reasoner reads
    the typed prefix the runner has always written onto ``failure_reason``.
    """
    import pytest

    pytest.importorskip("rclpy")
    msgs = pytest.importorskip("openral_msgs.action")
    from openral_reasoner_ros.reasoner_node import _rskill_failure_kind

    result_cls = msgs.ExecuteRskill.Result
    cases = {
        "ROSConfigError: rskill.yaml missing": result_cls.FAILURE_CONFIG_ERROR,
        "ROSCapabilityMismatch: embodiment_tags disjoint": (result_cls.FAILURE_CAPABILITY_MISMATCH),
        "safety_estop:/openral/estop received during goal": result_cls.FAILURE_SAFETY_ESTOP,
        "deadline_exceeded: elapsed=144.5s budget=45.0s": result_cls.FAILURE_DEADLINE_MISSED,
        "cancelled": result_cls.FAILURE_CANCELLED,
        "ROSPerceptionStale: policy_state is stale": result_cls.FAILURE_PERCEPTION_STALE,
        "ROSPlanningError: MoveIt approach failed": result_cls.FAILURE_PLANNING_ERROR,
        "ROSGPUMemoryError: CUDA out of memory": result_cls.FAILURE_RUNTIME_ERROR,
        "ValueError: policy head returned nothing": result_cls.FAILURE_UNKNOWN,
    }
    for reason, expected in cases.items():
        result = result_cls()
        result.success = False
        result.failure_reason = reason
        assert _rskill_failure_kind(result) == expected, reason

    # A terminal result with neither a kind nor a reason (rclpy's default abort)
    # stays unclassified rather than being invented into a kind.
    empty = result_cls()
    empty.success = False
    assert _rskill_failure_kind(empty) == result_cls.FAILURE_NONE


def test_a_goal_refused_for_naming_no_grasp_object_is_replanned_not_handed_off() -> None:
    """The runner's object-tracking refusal (``ROSReasonerInvalidPlan``) is a plan to fix.

    It maps to ``FAILURE_PLANNING_ERROR``: the skill stays in the palette (not a permanent
    config failure), it is not the object-not-found handoff, and the hint tells the LLM to
    fix what the reason names and re-send.
    """
    import pytest

    pytest.importorskip("rclpy")
    msgs = pytest.importorskip("openral_msgs.action")
    runner = pytest.importorskip("openral_rskill_ros.rskill_runner_node")
    from openral_core.exceptions import ROSReasonerInvalidPlan
    from openral_reasoner_ros.reasoner_node import (
        _failure_kind_name,
        _permanent_failure_reason,
        _rskill_failure_kind,
    )

    result_cls = msgs.ExecuteRskill.Result
    exc = ROSReasonerInvalidPlan("object tracking is on ... Re-send with grasp_target set")
    result = result_cls()
    result.success = False
    result.failure_kind = runner._failure_kind_for_exception(exc)
    result.failure_reason = f"{type(exc).__name__}: {exc!s}"
    kind = _rskill_failure_kind(result)
    assert kind == result_cls.FAILURE_PLANNING_ERROR
    assert kind != result_cls.FAILURE_OBJECT_NOT_FOUND
    assert _permanent_failure_reason(kind) is None
    hint = reflect_on_failure(
        "aborted", result.failure_reason, timed_out=False, failure_kind=_failure_kind_name(kind)
    )
    assert "fix what the reason names and re-send" in hint


def test_a_base_move_under_an_arm_skill_reads_as_retry_once_not_a_fault() -> None:
    """Issue #790: the runner ends an arm goal whose allowances the kernel retired for base
    motion (FAILURE_RUNTIME_ERROR, ControllerEvidence ``base_moved``). The reasoner gets the
    kernel's own line and a hint that names the cause; the skill stays in the palette."""
    import pytest

    pytest.importorskip("rclpy")
    msgs = pytest.importorskip("openral_msgs.action")
    from openral_core import ControllerEvidence
    from openral_reasoner.context import reflect_on_failure
    from openral_reasoner_ros.reasoner_node import _permanent_failure_reason

    evidence = ControllerEvidence(
        controller_name="safety_kernel.station",
        state="base_moved",
        detail="reason=base_moving dof=2 delta=0.0206 limit=0.02 grasp=1 place=0 workspace=1 "
        "tracked=0 release=0",
    ).model_dump_json()
    kind = msgs.ExecuteRskill.Result.FAILURE_RUNTIME_ERROR
    hint = reflect_on_failure(
        "aborted",
        "ROSRuntimeError: the mobile base moved during restock",
        timed_out=False,
        failure_kind="FAILURE_RUNTIME_ERROR",
        evidence_json=evidence,
    )
    assert "mobile base moved" in hint
    assert "retry the same skill once" in hint
    assert _permanent_failure_reason(kind, evidence) is None


def test_a_station_reset_is_not_read_as_a_base_that_cannot_hold_still() -> None:
    """Issue #790 review: a kernel cleanup or a sim clock reset retires the allowances too
    (ControllerEvidence ``station_reset``); the hint names a reset, never base motion."""
    from openral_core import ControllerEvidence
    from openral_reasoner.context import reflect_on_failure

    evidence = ControllerEvidence(
        controller_name="safety_kernel.station",
        state="station_reset",
        detail="reason=clock_reset dof=-1 delta=0 limit=0 grasp=1 place=0 workspace=0 "
        "tracked=0 release=0",
    ).model_dump_json()
    hint = reflect_on_failure(
        "aborted",
        "ROSRuntimeError: the clock ran backwards (a simulation reset) during restock",
        timed_out=False,
        failure_kind="FAILURE_RUNTIME_ERROR",
        evidence_json=evidence,
    )
    assert "station was reset" in hint
    assert "not holding still" not in hint
    assert "retry the same skill once" in hint
