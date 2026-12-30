"""``ContextRenderer`` — renders the reasoner's per-tick prompt context.

Builds the structured **text** context the reasoner LLM consumes each
tick. No pixels in v1: the context is a rolling text
digest of

* the latest ``WorldState`` snapshot (joint state,
  EE pose, staleness, control mode);
* the recent ``FailureTrigger`` events received per source bus
  (FIFO buffers, one per ``/openral/failure/<source>``), plus the open grasp
  misses (``KIND_GRASP_OUTCOME``, one per hand, until an ``attach`` ends that hand's run);
* the recent ``/openral/perception/<kind>`` events;
* any pending operator prompts.

Output is deterministic, byte-stable for a given input, and bounded in
size — every section is capped (rolling buffers, the memory context cap,
the located store cap) so a long-running robot's context cannot grow
without bound.
"""

from __future__ import annotations

import dataclasses
import json
import math
import sys
from collections import Counter, deque
from collections.abc import Callable, Mapping
from types import MappingProxyType
from typing import Final

from openral_core import (
    CollisionEvidence,
    ControllerEvidence,
    FailureEvidence,
    GraspOutcomeEvidence,
    ObjectBeliefState,
    ObjectDetection2D,
    ObjectsMetadata,
    PerceptionEventMetadata,
    RobotDescription,
    SceneGraph,
    SpatialNodeKind,
    TaskOutcome,
    TaskVerdict,
    TimeoutEvidence,
    WorldState,
    belief_state,
)
from openral_core.geometry import quat_xyzw_to_yaw
from openral_observability import failure_bus
from pydantic import BaseModel, ConfigDict, TypeAdapter, ValidationError

from openral_reasoner.mission import MissionState, TaskState
from openral_reasoner.operator_hold import OperatorHold

__all__ = [
    "DEFAULT_BUFFER_SIZE",
    "DEFAULT_PROMPT_PRIORITY",
    "SAFETY_STATUS_LIVENESS_S",
    "ContextRenderer",
    "ExecutionEventRecord",
    "FailureEventRecord",
    "PerceptionEventRecord",
    "PromptRecord",
    "RewardStateRecord",
    "SafetyStateRecord",
    "failure_kind_name",
    "reflect_on_failure",
    "reflect_on_grasp_miss",
    "reflect_on_invalid_plan",
    "reflect_on_retry_cap",
    "render_playbooks_block",
    "render_robot_self_model",
    "task_outcome_judged",
    "task_outcome_judged_success",
    "task_outcome_text",
]

# Each rolling buffer is sized so an entire window fits in ~1 KB of
# text — the LLM context budget is dominated by the WorldState fields,
# not these buffers.
DEFAULT_BUFFER_SIZE: int = 8

# Default operator-prompt priority — matches the auto-cascade priority
# in ``openral_prompt_router.DEFAULT_SOURCES``. Human
# sources (CLI, dashboard) get 100; cascades stay at 10.
DEFAULT_PROMPT_PRIORITY: int = 10

#: ``/openral/safety_status`` is refreshed at 1 Hz (``SafetyStatus.msg``); a stamp
#: older than this renders UNKNOWN, never "clear" (HZ-0096-1 mitigation 2/4).
SAFETY_STATUS_LIVENESS_S: float = 3.0

# Rendered event ages above this (or negative) mean the stamp is on another
# clock base; the age is then left out (``ContextRenderer._age``).
_MAX_PLAUSIBLE_AGE_S: float = 86_400.0

# FailureTrigger KIND_* / SEVERITY_* numbers -> names, so the LLM reads
# ``kind=COLLISION severity=ABORT`` instead of ``kind=10 severity=3``. Built from
# the IDL mirror in ``openral_observability.failure_bus`` (pinned to the IDL by
# tests/unit/test_failure_bus_idl_mirror.py).
_KIND_NAMES: dict[int, str] = {
    getattr(failure_bus, n): n.removeprefix("KIND_")
    for n in failure_bus.__all__
    if n.startswith("KIND_")
}
_SEVERITY_NAMES: dict[int, str] = {
    getattr(failure_bus, n): n.removeprefix("SEVERITY_")
    for n in failure_bus.__all__
    if n.startswith("SEVERITY_")
}


def failure_kind_name(kind: int) -> str:
    """Name of a FailureTrigger / SafetyStatus ``KIND_*`` number (``"KIND_<n>"`` if unknown).

    Example:
        >>> failure_kind_name(10), failure_kind_name(77)
        ('COLLISION', 'KIND_77')
    """
    return _KIND_NAMES.get(kind, f"KIND_{kind}")


_FAILURE_ADAPTER: TypeAdapter[FailureEvidence] = TypeAdapter(FailureEvidence)
_PERCEPTION_ADAPTER: TypeAdapter[PerceptionEventMetadata] = TypeAdapter(PerceptionEventMetadata)


@dataclasses.dataclass(frozen=True, slots=True)
class FailureEventRecord:
    """One entry in the reasoner's rolling failure buffer.

    Constructed by the reasoner_node on each
    ``openral_msgs/FailureTrigger`` arrival.
    """

    source: str  # /openral/failure/<source>
    kind: int  # uint8 KIND_* from openral_msgs/FailureTrigger
    severity: int  # uint8 SEVERITY_*
    evidence_json: str
    rskill_id: str
    trace_id: str
    stamp_ns: int


@dataclasses.dataclass(frozen=True, slots=True)
class PerceptionEventRecord:
    """One entry in the reasoner's rolling perception event buffer."""

    kind: str  # /openral/perception/<kind>
    text: str  # PromptStamped.text
    metadata_json: str  # PromptStamped.metadata_json (Pydantic PerceptionEventMetadata)
    stamp_ns: int


@dataclasses.dataclass(frozen=True, slots=True)
class PromptRecord:
    """One entry in the reasoner's rolling operator-prompt buffer.

    Attributes:
        text: ``PromptStamped.text``.
        metadata_json: ``PromptStamped.metadata_json``. The F10
            ``prompt_router_node`` stamps a ``{"source": "...",
            "priority": <int>}`` field into this JSON; the reasoner's
            ``ContextRenderer.append_prompt`` reads ``priority`` to
            order the drain (human-source prompts override queued
            auto-prompts).
        stamp_ns: Arrival timestamp in nanoseconds.
        priority: Drain priority (higher = drained first). Default
            ``10`` matches the auto-cascade priority documented on
            ``PromptRouterNode.DEFAULT_SOURCES``; the router fills
            ``100`` for human-source prompts. Tests construct
            ``PromptRecord`` directly with the desired priority;
            production code paths leave the default and let
            ``append_prompt`` parse it from ``metadata_json``.
    """

    text: str
    metadata_json: str
    stamp_ns: int
    priority: int = DEFAULT_PROMPT_PRIORITY


@dataclasses.dataclass(frozen=True, slots=True)
class ExecutionEventRecord:
    """One entry in the reasoner's rolling **execution-feedback** buffer.

    Inner Monologue: a typed one-line outcome appended
    after every dispatched skill — on *success as well as failure*, so the LLM
    reasons on what actually happened (closed loop) instead of only seeing
    failures. On failure it also carries a ``reflection`` strategy hint
    (Decision 2.3, Reflexion).
    """

    rskill_id: str
    outcome: str  # "ok" | "failed"
    summary: str  # short NL outcome ("trace=abc12345", "object not in gripper")
    reflection: str | None  # Decision 2.3 strategy hint (failures only)
    stamp_ns: int
    # ExecuteRskill.Result.evidence_json — one FailureEvidence variant, rendered as an
    # ``evidence=…`` summary after the outcome ("" = none).
    evidence_json: str = ""


class SafetyStateRecord(BaseModel):
    """Latest ``/openral/safety_status`` (latched topic, ADR-0096), as the LLM sees it.

    A frozen Pydantic model: it crosses from the ROS node into
    ``ContextRenderer.set_safety_status`` (CLAUDE.md §2, boundary types).

    Example:
        >>> SafetyStateRecord(latched=True, reason="drop_external_estop", stamp_ns=1).latched
        True

    Attributes:
        latched: A fault is latched; only an operator ``/openral/estop_reset``
            clears it, so no skill can move the robot until then (``drop_output_gone``:
            only a new deploy).
        reason: ``drop_reason`` name (``openral_observability.failure_bus.drop_reason_label``),
            ``""`` when clear.
        stamp_ns: When the reasoner received it, on the renderer's own clock
            (``now_ns``) — liveness is judged on receipt, not on the publisher's
            ``header.stamp``, whose clock base may differ (sim vs wall).
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    latched: bool
    reason: str
    stamp_ns: int


@dataclasses.dataclass(frozen=True, slots=True)
class RewardStateRecord:
    """Latest reward-model assessment surfaced to the LLM.

    Robometer-4B emits **two distinct heads** with different meanings, and the
    LLM must use each for the right decision:

    * ``progress`` — task *closeness* (0=untouched, 1=done). This is the
        head the verdict gates on (it reaches ~0.80-0.86 on a genuine success);
        the LLM should weigh it for *persist-vs-replan*.
    * ``success`` — done-*confidence* (a separate probability that is
        empirically compressed, ~0.56-0.79 even on a real success); the LLM
        should weigh it for *done-ness*, not as the primary completion bar.

    Rendered as the ``## REWARD`` section so both heads are labelled and never
    blurred. Set by the node from each ``query_task_progress`` / mission-verify
    response; ``None`` omits the section.

    Attributes:
        progress: Latest progress (closeness) score in [0, 1].
        success: Latest success (done-confidence) score in [0, 1].
        progress_trend: Per-frame progress slope (+rising / -falling).
        success_trend: Per-frame success slope.
        task: The task text the assessment was scored against.
        stamp_ns: Arrival timestamp in nanoseconds.
    """

    progress: float
    success: float
    progress_trend: float
    success_trend: float
    task: str
    stamp_ns: int


# Strategy hint per ExecuteRskill.Result.failure_kind name, for the kinds whose right
# next step differs from the outcome-state default ("aborted → infeasible here").
_FAILURE_KIND_REFLECTIONS: dict[str, str] = {
    "FAILURE_PERCEPTION_STALE": (
        "a perception input was missing or too old to act on (a stale sensor or world "
        "model, or a target not grounded yet) — usually transient; look at the target or "
        "wait, then retry the same skill rather than substituting it."
    ),
    "FAILURE_OBJECT_NOT_FOUND": (
        "the object was not found — locate it (look around, recall, or ask the operator) "
        "before dispatching a skill that needs it."
    ),
    "FAILURE_RUNTIME_ERROR": (
        "a runtime fault in the skill or the stack — retry once; if it repeats, substitute "
        "a different skill."
    ),
    "FAILURE_CONFIG_ERROR": (
        "this skill cannot run here as configured — use a different skill; retrying will not help."
    ),
    "FAILURE_CAPABILITY_MISMATCH": (
        "this robot lacks a capability the skill needs — use a different skill."
    ),
    "FAILURE_PLANNING_ERROR": (
        "the goal could not be planned as sent (no motion plan, or the runner refused the "
        "call for what it lacks, named in the reason) — fix what the reason names and "
        "re-send, else reposition or choose a different approach."
    ),
}


# Strategy hint per ControllerEvidence.state, for a runtime fault (or a dispatch refusal)
# whose cause is known. None of them is fixed by retrying the same skill.
_CONTROLLER_STATE_REFLECTIONS: dict[str, str] = {
    "gpu_out_of_memory": (
        "the GPU ran out of memory running this skill — it is withdrawn until the operator "
        "frees VRAM and re-admits it; tell the operator, and use a smaller or "
        "quantized skill if one fits."
    ),
    "vram_insufficient": (
        "not enough free GPU memory to load this skill — re-dispatching it will be refused "
        "again; pick a smaller skill or wait for VRAM to free."
    ),
    "quantization_mismatch": (
        "the skill's weights and runtime disagree (dtype / quantization) — a configuration "
        "fault; use a different skill, retrying will not help."
    ),
    "unavailable": (
        "the skill runner is not up yet — the stack is not ready; wait and retry, a "
        "different skill will fail the same way."
    ),
    "dispatch_timeout": (
        "the skill runner stopped answering (it, or a model sharing its GPU, likely died) "
        "— wait for it to come back before dispatching again."
    ),
    "rejected": ("the skill runner refused the goal (busy or not active) — wait, then retry."),
    "error": (
        "a transport error talking to the skill runner — retry once; if it repeats, the "
        "runner is down."
    ),
    "drop_envelope_unconfigured": (
        "the safety kernel is not armed (no envelope loaded), so nothing can move — report "
        "it to the operator; retrying or substituting skills will not help."
    ),
    "safety_kernel_absent": (
        "the safety kernel is not running, so this robot runs no skill at all — report it to "
        "the operator; retrying or substituting skills will not help until it is up."
    ),
    "deadman_absent": (
        "the deadman watchdog has not heard of this goal, so the robot does not drive — retry "
        "once after a few seconds; if it repeats, report it to the operator."
    ),
    "drop_voxel_overflow": (
        "the scene exceeds the safety kernel's capacity (too many occupied voxels), so it "
        "refuses every motion here — report it to the operator; retrying will not help."
    ),
    "drop_place_advisory": (
        "the safety kernel refused the set-down a few millimetres past the place allowance, "
        "without a stop — retry the place once from a slightly higher approach; after three "
        "refusals in a row the next one is a latched stop."
    ),
    "drop_workspace_hold_exhausted": (
        "the safety kernel held the arm still because the skill kept commanding the hand into "
        "something outside the task's work area (see detail: which link, against what), and "
        "ended the goal without a stop — nothing is latched. Do not re-dispatch the same "
        "skill unchanged from this pose. If the failure says the hand is holding an object, "
        "release it or place it somewhere else; otherwise home the arms first, then retry or "
        "choose another target."
    ),
    "drop_payload_world": (
        "the safety kernel refused the motion because the object the robot is taken to carry "
        "touches the scene outside a place allowance; nothing is latched. First check with "
        "query_scene whether the hand really holds it. If it does, place or release it before "
        "anything else: never send the arms home or drive while holding it. If the hand is "
        "empty, the hold is stale: drop it with clear_hold (tell the operator if refused)."
    ),
    "drop_jog_active": (
        "an operator is jogging the robot by hand out of a safety stop (#847); the safety "
        "kernel refuses every skill until they end the jog — do not dispatch or retry, wait "
        "for the operator."
    ),
    "drop_jog_refused": (
        "an operator's jog step was refused by the safety kernel; the operator is still "
        "jogging — do not dispatch, wait for the operator."
    ),
    "drop_jog_idle": (
        "an operator jog session was left idle and the safety kernel latched the stop again; "
        "report it to the operator: they must reset or jog again."
    ),
    "drop_attached_overflow": (
        "the safety kernel cannot track what the robot is carrying (attachment over "
        "capacity), so it refuses every motion — report it to the operator; retrying will "
        "not help."
    ),
    # Issue #790: the runner ends an arm goal when the kernel retires its allowances for
    # base motion, before the next finger step would latch a collision stop.
    "base_moved": (
        "the mobile base moved while the arm skill ran (a slip, a push or a creep after the "
        "drive), so the safety kernel withdrew the skill's contact allowances and the skill "
        "was stopped before a collision stop; nothing is latched and the skill did not fault. "
        "Ask query_scene where the object is now, then retry the same skill once from where "
        "the base stands. If it happens again, the base is not holding still: report it to "
        "the operator instead of retrying."
    ),
    "station_reset": (
        "the safety kernel's station was reset (a simulation reset or a kernel restart), not "
        "a base move, so it withdrew the arm skill's contact allowances and the skill was "
        "stopped; nothing is latched and the skill did not fault. Ask query_scene where the "
        "object is now, then retry the same skill once. If it happens again, report it to the "
        "operator instead of retrying."
    ),
}


#: The one latch no reset releases (``SafetyStatus.DROP_OUTPUT_GONE``, as ``drop_reason_label``
#: names it): the kernel outlived its launch and refuses every reset.
_LAUNCH_GONE = "drop_output_gone"


#: Payload sources that are a conservative stand-in, not a measured shape
#: (``AttachmentEvidenceKind``): a stop against one may be the bound, not the object.
_UNMEASURED_PAYLOAD_KINDS = frozenset({"pinch_fallback", "gripper_closure"})


def _reflect_on_kind(failure_kind: str | None, evidence_json: str) -> str | None:
    """The hint a typed ``failure_kind`` (and its evidence) decides, or ``None``."""
    if failure_kind == "FAILURE_SAFETY_ESTOP":
        return _reflect_on_safety_stop(evidence_json)
    evidence = _decode_evidence(evidence_json)
    if isinstance(evidence, ControllerEvidence) and evidence.state in _CONTROLLER_STATE_REFLECTIONS:
        return _CONTROLLER_STATE_REFLECTIONS[evidence.state]
    return _FAILURE_KIND_REFLECTIONS.get(failure_kind or "")


def _is_clock_stall(evidence_json: str) -> bool:
    """Whether a deadline miss is the runner's ``clock_stalled`` (the graph clock stopped)."""
    evidence = _decode_evidence(evidence_json)
    return isinstance(evidence, TimeoutEvidence) and evidence.operation.endswith(":clock_stalled")


def _reflect_on_timeout(evidence_json: str) -> str:
    """The hint for a goal that ran out of time: what held it up, when the evidence knows."""
    evidence = _decode_evidence(evidence_json)
    if isinstance(evidence, ControllerEvidence) and evidence.state in _CONTROLLER_STATE_REFLECTIONS:
        return _CONTROLLER_STATE_REFLECTIONS[evidence.state]
    return (
        "the robot / simulation clock stopped advancing — the stack is stalled, not "
        "the skill; do not substitute skills, report it and wait for the clock to resume."
        if _is_clock_stall(evidence_json)
        else "the skill timed out on its time budget (a learned policy never ends by itself, "
        "so this is its usual end; task_outcome, if any, is the verdict). Before "
        "retrying, look at why: ask query_scene where the object is now (where it "
        "started, in the hand, fallen, misplaced). Retry the same prompt only if the "
        "scene is back to where the skill can start; otherwise fix that first or move on."
    )


def _reflect_on_safety_stop(evidence_json: str) -> str:
    """Strategy hint for a ``FAILURE_SAFETY_ESTOP``, picked by the stop's evidence."""
    evidence = _decode_evidence(evidence_json)
    if evidence is None:
        return (
            "an e-stop with no kernel report behind it (operator or external) — do not "
            "retry anything until a human resets it."
        )
    # Every /openral/failure/safety publisher lands here, not only the kernel: the
    # operator / hardware e-stop (HumanEvidence) and the deadman watchdog
    # (TimeoutEvidence) need a human, not a different motion.
    if evidence.kind == "human":
        return (
            "an operator or hardware e-stop stopped the robot (see evidence) — do not retry "
            "anything until a human resets it."
        )
    if evidence.kind == "timeout":
        return (
            "the deadman watchdog stopped the robot: a heartbeat or operator-presence "
            "signal lapsed (see evidence) — wait for the operator to re-arm it; a "
            "different skill will stop the same way."
        )
    if isinstance(evidence, CollisionEvidence):
        return _reflect_on_collision(evidence)
    return (
        "the safety kernel stopped the robot (see evidence) — the stop stays latched until "
        "an operator resets it, so no goal runs before that; then change what is commanded."
    )


def _reflect_on_collision(evidence: CollisionEvidence) -> str:
    """Strategy hint for a kernel collision stop: a carried stand-in, the robot, the world."""
    # Peer first (#767): an unmeasured stand-in against another robot still needs the
    # wait-for-the-robot guidance, not only the re-grasp one.
    if evidence.collision_kind == "peer":
        stand_in = (
            " (what the hand carries was checked as a conservative stand-in, see evidence: "
            "payload_evidence_kind)"
            if evidence.payload_evidence_kind in _UNMEASURED_PAYLOAD_KINDS
            else ""
        )
        return (
            "the safety kernel stopped a collision with another robot of this workcell (see "
            f"evidence: which link, against which peer cell){stand_in} — the stop stays latched "
            "until an operator resets it, so no goal runs before that; then wait for the other "
            "robot to move away or ask the operator, repeating the same motion beside it will "
            "stop again."
        )
    if evidence.payload_evidence_kind in _UNMEASURED_PAYLOAD_KINDS:
        return (
            "the safety kernel stopped what the hand carries, but perception never measured "
            "it: the kernel checked a conservative stand-in (see evidence: "
            "payload_evidence_kind), so the real object may have touched nothing — the stop "
            "stays latched until an operator resets it; then release and re-grasp so the "
            "object is tracked, or carry it with more clearance, since repeating the same "
            "carry will stop again."
        )
    if evidence.collision_kind == "self":
        return (
            "the safety kernel stopped a self-collision (see evidence: which links) — the "
            "stop stays latched until an operator resets it, so no goal runs before that; "
            "then change the approach or start pose, the commanded arm configuration hits "
            "the robot itself and repeating it will stop again."
        )
    where = (
        ""
        if evidence.world_cell_center_m is None
        else f"; its {_COLLISION_BASE_FRAME_KEYS['world_cell_center_m']}[<frame>] is a "
        "point in the bracketed robot frame, not a map position"
    )
    return (
        f"the safety kernel stopped a collision (see evidence: which link, against what{where}) "
        "— the stop stays latched until an operator resets it, so no goal runs before "
        "that; then change the approach or clear the obstacle, repeating the same motion "
        "will stop again."
    )


def reflect_on_failure(
    outcome_state: str,
    detail: str,
    *,
    timed_out: bool | None = None,
    failure_kind: str | None = None,
    evidence_json: str = "",
) -> str:
    """One-line strategy hint from a terminal skill outcome.

    Reflexion-style: convert a raw failure into a *next-step* hint so the
    replanning ladder advances instead of blindly retrying. Deterministic — no
    LLM call.

    Args:
        outcome_state: The terminal state — ``"aborted"`` / ``"canceled"`` /
            ``"failed"`` / ``"error"``.
        detail: Free-text failure reason, rendered into the LLM's execution
            buffer verbatim.
        timed_out: Whether the attempt ran out of time, decided by the caller
            from the typed ``ExecuteRskill.Result.failure_kind``
            (``FAILURE_DEADLINE_MISSED``). ``None`` — the default — keeps the
            **deprecated** substring probe over ``detail`` for callers that
            hold no typed kind (the ``FailureTrigger``/critic legs, and a
            result from a pre-``failure_kind`` runner).
        failure_kind: The ``ExecuteRskill.Result`` ``FAILURE_*`` constant name. When it
            has its own hint (``_FAILURE_KIND_REFLECTIONS``) that hint is returned
            instead of the outcome-state default; a safety stop picks its hint from
            ``evidence_json``, and so does any ``ControllerEvidence`` whose state has one
            (``_CONTROLLER_STATE_REFLECTIONS``: out of GPU memory, a kernel overflow, ...).
        evidence_json: ``ExecuteRskill.Result.evidence_json`` (one ``FailureEvidence``).

    Example:
        >>> "infeasible" in reflect_on_failure("aborted", "joint limit")
        True
        >>> "timed out" in reflect_on_failure("aborted", "joint limit", timed_out=True)
        True
        >>> "transient" in reflect_on_failure(
        ...     "aborted", "not applied", failure_kind="FAILURE_PERCEPTION_STALE"
        ... )
        True
    """
    state = outcome_state.lower()
    if timed_out is None:
        timed_out = "timeout" in detail.lower() or "deadline" in detail.lower()
    if timed_out:
        return _reflect_on_timeout(evidence_json)
    if failure_kind == "FAILURE_SAFETY_ESTOP" and _LAUNCH_GONE in detail:
        return (
            "the launch that started the robot is gone, so the safety kernel stopped it and "
            "refuses every reset — do not retry anything; tell the operator to end the deploy "
            "and start it again."
        )
    typed = _reflect_on_kind(failure_kind, evidence_json)
    if typed is not None:
        return typed
    if state == "aborted":
        return (
            "the controller aborted mid-execution — the action is likely infeasible from "
            "here; reposition or substitute a different skill rather than retrying."
        )
    if state == "canceled":
        return (
            "the action was canceled — re-check the goal and preconditions before re-dispatching."
        )
    return (
        "the skill failed — don't repeat the same call; try a different skill "
        "or replan the subgoal."
    )


def task_outcome_judged_success(task_outcome_json: str) -> bool:
    """True when the run's ``TaskOutcome`` is a *judged* success, full or partial.

    A ``partial`` verdict (a scene graded the placement above zero, short of its success
    grade) completes the task too: the mission moves on, and the grade is in the outcome
    text. Judged by the scene's own success condition (``scene``) or a declared
    ``SuccessCondition`` (``success_condition``). A skill's or a completion check's
    own "done" is not a judgement of the task, and an unreadable payload never reads
    as a success.

    Example:
        >>> from openral_core import TaskOutcome, TaskVerdict
        >>> ok = TaskOutcome(verdict=TaskVerdict.SUCCEEDED, source="scene", reason="graded")
        >>> task_outcome_judged_success(ok.model_dump_json())
        True
        >>> part = TaskOutcome(verdict=TaskVerdict.PARTIAL, source="scene", reason="'partial'")
        >>> task_outcome_judged_success(part.model_dump_json())
        True
        >>> said = TaskOutcome(verdict=TaskVerdict.SUCCEEDED, source="skill", reason="done")
        >>> task_outcome_judged_success(said.model_dump_json()), task_outcome_judged_success("{")
        (False, False)
    """
    try:
        outcome = TaskOutcome.model_validate_json(task_outcome_json or "")
    except ValidationError:
        return False
    return outcome.verdict in {TaskVerdict.SUCCEEDED, TaskVerdict.PARTIAL} and outcome.source in {
        "scene",
        "success_condition",
    }


def task_outcome_judged(task_outcome_json: str) -> bool:
    """True when something judged the run's task: the scene's grade or a declared condition.

    ``source`` ``scene`` or ``success_condition``, whatever the verdict (an undecided
    condition was still declared). A skill's or a completion check's own word, ``none``,
    an empty or unreadable payload are not a judgement.

    Example:
        >>> from openral_core import TaskOutcome, TaskVerdict
        >>> none = TaskOutcome(verdict=TaskVerdict.UNKNOWN, reason="no success condition")
        >>> task_outcome_judged(none.model_dump_json()), task_outcome_judged("")
        (False, False)
        >>> failed = TaskOutcome(verdict=TaskVerdict.FAILED, source="scene", reason="partial")
        >>> task_outcome_judged(failed.model_dump_json())
        True
    """
    try:
        outcome = TaskOutcome.model_validate_json(task_outcome_json or "")
    except ValidationError:
        return False
    return outcome.source in {"scene", "success_condition"}


def task_outcome_text(task_outcome_json: str) -> str:
    """One ``## EXECUTION`` phrase for ``ExecuteRskill.Result.task_outcome_json`` (issue #635).

    ``""`` when the runner reported none (an older producer) or nothing judged the run
    and the result has no verdict to add. A payload that does not decode reads as
    ``unknown``, never as a success.

    Example:
        >>> from openral_core import TaskOutcome, TaskVerdict
        >>> failed = TaskOutcome(
        ...     verdict=TaskVerdict.FAILED,
        ...     source="success_condition",
        ...     reason="'cube' trk:1 is outside the region",
        ... )
        >>> task_outcome_text(failed.model_dump_json())
        "task_outcome=failed (success_condition): 'cube' trk:1 is outside the region"
        >>> task_outcome_text("{")
        'task_outcome=unknown (unreadable task_outcome_json)'
        >>> task_outcome_text("")
        ''
    """
    if not task_outcome_json:
        return ""
    try:
        outcome = TaskOutcome.model_validate_json(task_outcome_json)
    except ValidationError:
        return "task_outcome=unknown (unreadable task_outcome_json)"
    if outcome.source == "none":
        return ""
    return f"task_outcome={outcome.verdict.value} ({outcome.source}): {outcome.reason}"


def reflect_on_reward_plateau(progress_now: float) -> str:
    """One-line strategy hint for a reward-plateau failure.

    Distinct from ``reflect_on_failure``: there the *controller* faulted
    (timeout / abort) so "shorten the horizon or substitute a skill" is right.
    Here the skill executed **without a fault** — it just didn't accomplish the
    task (the reward signal says the object was not picked / placed). The wrong
    move is to subdivide the same action or re-issue the identical instruction
    (a direct LLM probe showed both: the timeout hint → subdivide; no signal →
    blind repeat). The right move is to change *tactic*.

    Args:
        progress_now: The reward model's **progress** (closeness) score for the
            attempt — the gated head, below the contract's
            ``check_floor`` (a genuine failure).

    Example:
        >>> "different approach" in reflect_on_reward_plateau(0.48)
        True
    """
    return (
        f"the policy executed but the reward says the task was NOT completed "
        f"(progress={progress_now:.2f}) — this exact approach is not working. Do NOT "
        "re-issue the same instruction or subdivide it into the same action: "
        "re-dispatch with a DIFFERENT approach (a different grasp / angle / "
        "strategy). If several different approaches keep failing, this object is "
        "abandoned and the mission moves on to the next one."
    )


def reflect_on_grasp_miss(
    hand: str,
    target_id: str,
    short_of_command: float | None,
    *,
    consecutive_misses: int = 1,
) -> str:
    """One-line strategy hint for a grasp that closed on nothing (issue #353).

    Keyed on the HAL's ``KIND_GRASP_OUTCOME`` miss: the gripper trigger saw a close end
    without an ATTACH. Unlike ``reflect_on_reward_plateau`` (slow, and it fires for
    occlusion or slow progress too), this is a crisp mechanical event naming the hand and
    the declared target, so the hint can point at the levers ``execute_rskill`` already
    has: a re-grounded ``grasp_target`` (a different ``object_id``), the other hand
    (``grasp_target.contact_links``), or a different skill. Deterministic — no LLM call.
    It decides nothing itself: the replanning ladder's caps still bound what follows.

    Args:
        hand: The jaw link of the hand that missed (a ``contact_links`` name).
        target_id: The grasp declaration's target id, or ``""`` when the close was
            undeclared.
        short_of_command: How far the jaw stopped short of its command, in the gripper
            joint's units, or ``None`` when unknown.
        consecutive_misses: The HAL's run of misses on this hand for this target (a miss
            on another target starts a new run; an ATTACH of the target by any hand
            ends it).

    Example:
        >>> hint = reflect_on_grasp_miss("openarm_left_finger_pair", "cell:pick_box", 0.031)
        >>> "openarm_left_finger_pair" in hint and "cell:pick_box" in hint
        True
        >>> "the other hand" in hint
        True
    """
    target = f"declared target {target_id!r}" if target_id else "an undeclared target"
    short = "unknown" if short_of_command is None else f"{short_of_command:.3f}"
    repeat = (
        f"; that is {consecutive_misses} misses in a row on this hand for this target, so "
        "the recent approaches are not working"
        if consecutive_misses > 1
        else ""
    )
    return (
        f"hand {hand} closed for {target} but nothing was attached — the grasp missed "
        f"(jaw short of command by {short}){repeat}. When the current attempt returns, do "
        "NOT re-issue the identical execute_rskill: re-ground the target (recall_object / "
        "locate_in_view, then pass grasp_target.object_id), try the other hand "
        "(grasp_target.contact_links), or substitute a different skill. If several "
        "different approaches keep missing this target, abandon it."
    )


def reflect_on_invalid_plan(detail: str) -> str:
    """Strategy hint when the model's own tool call was malformed.

    The previous tick produced a tool call the reasoner could not decode —
    malformed JSON arguments, a non-object payload, a wrong/missing field, or an
    rskill_id outside the palette. Feed it straight back so the *next* tick fixes
    the call instead of re-emitting the same broken one. Deterministic — no LLM
    call.

    Args:
        detail: The decode/validation error text (carried verbatim so the model
            sees exactly what was wrong).

    Example:
        >>> "valid tool call" in reflect_on_invalid_plan("malformed JSON arguments")
        True
    """
    return (
        "your previous tool call could not be decoded — emit one valid tool call with a "
        "single well-formed JSON arguments object, using only fields and rskill_ids the "
        f"palette allows. Decode error: {detail}"
    )


def reflect_on_retry_cap(tool: str, cap: int) -> str:
    """Strategy hint when the per-kind retry ladder is exhausted.

    Upgrades the bare retry counter into an explicit "stop repeating, change
    approach" reflection the next tick can act on.
    """
    return (
        f"'{tool}' was selected {cap}+ ticks in a row with no progress — the retry ladder "
        "is exhausted; substitute a different skill, adjust parameters, or replan the goal."
    )


def render_playbooks_block(entries: list[tuple[str, str]]) -> str:
    r"""Render the ``## PLAYBOOKS`` system-prompt block.

    Each entry is ``(header, body_markdown)`` — the playbook's ``name — trigger``
    header and its hand-authored ``PLAYBOOK.md`` SOP. The reasoner appends this to
    its system prompt at configure time so the LLM follows an installed decision
    procedure when its trigger matches the goal. The playbook guides *decisions*
    only — every motion still goes through ``execute_rskill`` and the C++ safety
    kernel (CLAUDE.md §1.1).

    Returns ``""`` when no playbooks are installed, so appending it to a system
    prompt is a no-op (the block is omitted entirely).

    Example:
        >>> render_playbooks_block([])
        ''
        >>> block = render_playbooks_block([("find-object — locate X", "## Steps\\n1. ...")])
        >>> "## PLAYBOOKS" in block
        True
    """
    if not entries:
        return ""
    parts = [
        "## PLAYBOOKS",
        (
            "Installed decision procedures (SOPs). When a goal matches a playbook's "
            "trigger, follow its steps, verify its done predicate, and use its "
            "fallbacks. Playbooks guide your decisions; every motion still goes "
            "through execute_rskill and the safety kernel. A playbook is NOT a "
            "skill: never pass a playbook name to execute_rskill. The only "
            "executable skills are the ones in your tool list; a playbook only "
            "tells you which of those to dispatch and in what order."
        ),
    ]
    for header, body in entries:
        parts.append(f"\n--- playbook: {header} ---\n{body.strip()}")
    return "\n".join(parts)


READMIT_RSKILLS_SERVICE: Final = "/openral/readmit_rskills"


def render_rskills_block(
    declared: frozenset[str] | None,
    admitted: frozenset[str],
    retired: Mapping[str, str],
) -> str | None:
    """Render the ``## RSKILLS`` block: the robot's rSkill set, the admitted, the retired.

    ``declared`` is the robot's rSkill set (``OPENRAL_RSKILLS``, casefolded by
    ``allowed_rskills_from_env``); each id is shown in its manifest spelling when it is
    admitted or retired. ``admitted`` is the palette (a per-tick tool cap may offer fewer of
    them). ``retired`` maps each rSkill withdrawn after a permanent failure to its reason
    (a re-seed keeps it out until the operator calls ``/openral/readmit_rskills``).
    ``None`` when there is no set and nothing is retired, so a robot without a set sees
    the same context as before.

    Example:
        >>> render_rskills_block(None, frozenset({"a"}), {}) is None
        True
        >>> print(render_rskills_block(None, frozenset({"a"}), {"b": "gpu_out_of_memory"}))
        robot's rSkill set: not declared (every installed rSkill that fits this robot)
        admitted: a
        retired (not offered until the operator re-admits them): b (gpu_out_of_memory)
        >>> print(render_rskills_block(frozenset({"org/a", "org/c"}), frozenset({"Org/A"}), {}))
        robot's rSkill set: Org/A, org/c
        admitted: Org/A
    """
    if declared is None and not retired:
        return None
    spelled = {i.casefold(): i for i in (*admitted, *retired)}
    lines = [
        "robot's rSkill set: "
        + (
            ", ".join(sorted(spelled.get(i.casefold(), i) for i in declared)) or "(empty)"
            if declared is not None
            else "not declared (every installed rSkill that fits this robot)"
        ),
        "admitted: " + (", ".join(sorted(admitted)) or "(none)"),
    ]
    if retired:
        lines.append(
            "retired (not offered until the operator re-admits them): "
            + ", ".join(f"{i} ({why})" for i, why in sorted(retired.items()))
        )
    return "\n".join(lines)


def render_robot_self_model(description: RobotDescription) -> str:
    """Render the static **robot self-model** ("robot resume") text block.

    A one-time, deterministic summary of what the robot *is and can do* —
    embodiment, DOF, end-effectors, locomotion, payload, capability flags, and
    cameras (with field-of-view) — derived from the ``RobotDescription``.
    The reasoner injects this as the ``## ROBOT`` context section (computed once
    at configure time) so the LLM can judge feasibility — "is the target in
    reach / in view?" — before dispatching a skill, instead of guessing (the
    EMOS "Robot Resume" idea). Pixel-free.

    Args:
        description: The robot manifest loaded from ``robots/<id>/robot.yaml``.

    Returns:
        A deterministic multi-line block (no trailing newline).

    Example:
        >>> from openral_core import RobotDescription
        >>> d = RobotDescription.from_yaml("robots/so100_follower/robot.yaml")
        >>> "name: so100_follower" in render_robot_self_model(d)
        True
    """
    caps = description.capabilities
    lines: list[str] = [
        f"name: {description.name} (embodiment={description.embodiment_kind.value})",
        f"dof: {len(description.joints)} joints",
    ]
    # Keep manifest names and graph relationships; do not guess anatomical labels.
    for joint in description.joints:
        alias = f" (sim={joint.sim_joint_name})" if joint.sim_joint_name else ""
        lines.append(
            f"joint: {joint.name}{alias}; links: {joint.parent_link} -> {joint.child_link}"
        )
    if description.end_effectors:
        ees = ", ".join(f"{e.name}({e.kind})" for e in description.end_effectors)
        lines.append(f"end_effectors: {ees}")
    if caps.locomotion:
        # LocomotionKind is a Literal[str], so the items are already strings.
        lines.append(f"locomotion: {', '.join(sorted(caps.locomotion))}")
    if caps.can_lift_kg > 0.0:
        lines.append(f"payload_kg: {caps.can_lift_kg:.1f}")
    flags = [
        name
        for name, present in (
            ("vision", caps.has_vision),
            ("force_control", caps.has_force_control),
            ("tactile", caps.has_tactile),
            ("dexterous_hands", caps.has_dexterous_hands),
            ("lidar", caps.has_lidar),
            ("audio", caps.has_audio),
            ("bimanual", caps.bimanual),
        )
        if present
    ]
    if flags:
        lines.append(f"capabilities: {', '.join(flags)}")
    # Cameras = sensors carrying pinhole intrinsics or a declared FOV. The FOV
    # (frustum) is the LLM's "what can I see and how wide" cue for view feasibility.
    cameras: list[str] = []
    for sensor in description.sensors:
        if sensor.intrinsics is None and sensor.fov_h_deg is None:
            continue
        if sensor.fov_h_deg is not None and sensor.fov_v_deg is not None:
            cameras.append(f"{sensor.name}(fov {sensor.fov_h_deg:.0f}x{sensor.fov_v_deg:.0f}deg)")
        else:
            cameras.append(sensor.name)
    if cameras:
        lines.append(f"cameras: {', '.join(cameras)}")
    if caps.supported_control_modes:
        lines.append(f"control_modes: {', '.join(m.value for m in caps.supported_control_modes)}")
    return "\n".join(lines)


class ContextRenderer:
    """Stateful structured-text builder for the reasoner LLM.

    Rolling buffers retain the most recent
    ``DEFAULT_BUFFER_SIZE`` items per category by default; older
    events fall off. The ``render`` method produces a deterministic
    text block given the current world state plus the buffer contents.

    Args:
        buffer_size: Per-category retention. Smaller values keep the
            prompt cheap; larger values give the LLM more history.
            Default ``DEFAULT_BUFFER_SIZE``.

    Example:
        >>> r = ContextRenderer()
        >>> _ = r.append_prompt(PromptRecord(text="pick the cube", metadata_json="", stamp_ns=0))
        >>> "pick the cube" in r.render(world_state=None)
        True
    """

    def __init__(
        self,
        *,
        buffer_size: int = DEFAULT_BUFFER_SIZE,
        robot_model: str | None = None,
        now_ns: Callable[[], int] | None = None,
    ) -> None:
        """Stash buffer capacity, the static robot self-model, and arm empty FIFOs.

        Args:
            buffer_size: Per-category rolling-buffer retention.
            robot_model: Pre-rendered robot self-model text (from
                ``render_robot_self_model``), rendered as the
                ``## ROBOT`` section. ``None`` omits the section (e.g. before the
                robot description is loaded).
            now_ns: Clock (same time base as the records' ``stamp_ns``, i.e. the
                node's graph clock). When set, every event line carries its
                ``age=…s`` and the world-state snapshot its age, so the LLM can
                tell a fresh failure from an old one. ``None`` renders no ages.
        """
        if buffer_size < 1:
            raise ValueError(
                f"ContextRenderer.buffer_size must be >= 1; got {buffer_size!r}",
            )
        self._buffer_size = buffer_size
        self._robot_model = robot_model
        # The robot manifest's base_frame (the kernel voxel grid's frame), set via
        # `set_robot_model`; labels a collision's voxel coordinates. None = unknown.
        self._base_frame: str | None = None
        self._now_ns = now_ns
        # Latest /openral/safety_status; None until one arrives (no section).
        self._safety: SafetyStateRecord | None = None
        # Whether that status was within SAFETY_STATUS_LIVENESS_S at the last
        # ``refresh_clock_state`` (or its arrival). ``## SAFETY`` renders from this
        # stored value, so what the model is shown and what ``seq`` tracks come
        # from one evaluation; crossing the boundary either way is an event.
        self._safety_was_fresh: bool | None = None
        # Latest ExecuteRskill feedback of the in-flight goal, rendered on the
        # in_flight line. Not an event: it never bumps ``seq``.
        self._inflight_feedback: str = ""
        # The rendered `## MEMORY` block (the self-
        # maintained MEMORY.md), set via `set_memory_block`. None omits the section.
        self._memory_block: str | None = None
        # The `## RSKILLS` block (`render_rskills_block`), set via `set_rskills_block`.
        self._rskills_block: str | None = None
        # The active mission (ordered task queue). Set via
        # `set_mission`, advanced via `advance_mission`; rendered as `## MISSION`.
        # None (or an empty mission) omits the section.
        self._mission: MissionState | None = None
        # Latest continuous-detector enumeration (camera-space 2D
        # detections with stable det_ids). Set via `set_in_view`; rendered as the
        # `in_view[<camera>]` line in WORLD_STATE. None omits it. Depth-free, so it
        # populates even when the 3D lift / `scene_objects` cannot.
        self._in_view: ObjectsMetadata | None = None
        # Sticky open-vocab locate hits, keyed by lowercased label
        # (latest bbox wins, insertion-ordered, capped). The continuous detector
        # overwrites `_in_view` every frame with its fixed vocabulary; a goal noun
        # the reasoner confirmed via `locate_in_view` (open-vocab) would otherwise
        # vanish on the next clobber. Persisting it here keeps the grounded object
        # in the `located[<cam>]` line so the LLM can decompose / dispatch instead
        # of re-locating it every tick. Fed via `note_located`.
        self._located: dict[str, ObjectDetection2D] = {}
        self._located_sensor: str | None = None
        # The spatial-memory snapshot, set via `set_spatial_memory`; its OBJECT
        # nodes render as the `memory_objects[<frame>]` line so the LLM can name
        # one instance of a repeated label by `node_id` (grasp_target.object_id).
        self._spatial_memory: SceneGraph | None = None
        # Latest reward-model assessment (both heads). Set
        # via `set_reward_state`; rendered as the `## REWARD` section. None omits
        # it. Kept as a single latest snapshot (not a buffer): the reward is a
        # current-state readout, not an event stream.
        self._reward_state: RewardStateRecord | None = None
        # The execute_rskill goal currently running on the action server
        # (rskill_id, dispatch stamp_ns), or None. Set/cleared by the node on
        # goal accept / terminal result; rendered as the first ## EXECUTION
        # line so the LLM KNOWS a skill is running (and since when) instead
        # of double-dispatching into a busy runner. Also read by
        # ReasonerCore's heartbeat-idle gate: while a skill is in flight the
        # heartbeat stays live so the reasoner can poll the reward monitor.
        self._inflight: tuple[str, int, str] | None = None
        self._failures: deque[FailureEventRecord] = deque(maxlen=buffer_size)
        # Issue #353: the open grasp misses, latest ``KIND_GRASP_OUTCOME`` miss per hand
        # (jaw link), insertion-ordered. Opened by a miss, closed by an ``attach`` for that
        # hand (its own ATTACH, or another hand attaching the same target), an e-stop
        # clear, or a mission (task) change.
        # Rendered in ## EXECUTION with ``reflect_on_grasp_miss``. Bounded by the
        # robot's hand count, and capped at ``buffer_size`` regardless.
        self._grasp_misses: dict[str, GraspOutcomeEvidence] = {}
        self._executions: deque[ExecutionEventRecord] = deque(maxlen=buffer_size)
        self._perception: deque[PerceptionEventRecord] = deque(maxlen=buffer_size)
        # Prompt buffer is a list (not a deque) because we order it by
        # priority on insert (human-source prompts
        # override queued auto-prompts). Capacity is enforced by
        # ``append_prompt`` evicting the oldest lowest-priority entry.
        self._prompts: list[PromptRecord] = []
        # Monotonic mutation counter — increments on every successful
        # append_*. ReasonerCore reads ``seq`` to decide whether a
        # heartbeat tick can be suppressed: if nothing has arrived
        # since the last successful tick the LLM call is wasted
        # ("heartbeat_idle").
        self._seq: int = 0
        # What the reasoner last said to its operator that no operator prompt has answered
        # yet (a question, a hand-off); ``None`` when it is not waiting on them. Set and
        # cleared by the reasoner node; stamped on each tick span (#660).
        self.awaiting_operator: str | None = None
        # Armed by a stop, released by the operator's next prompt after its reset. Fed by
        # the reasoner node, read by ReasonerCore.
        self.operator_hold = OperatorHold()

    # ── static robot self-model ─────────────────────────────────────────────

    def set_robot_model(self, robot_model: str | None, *, base_frame: str | None = None) -> None:
        """Set (or clear) the static robot self-model rendered as ``## ROBOT``.

        Called once after the ``RobotDescription`` is loaded. Static config, not
        an event: it does not touch the rolling buffers or bump ``seq``, so
        it is safe to call on a live renderer.

        Args:
            robot_model: Pre-rendered self-model text, or ``None`` to clear it.
            base_frame: The manifest's ``base_frame``; a collision's voxel
                coordinates render as ``cell_center_m[<base_frame>]``.
        """
        self._robot_model = robot_model
        self._base_frame = base_frame

    def set_memory_block(self, memory_block: str | None) -> None:
        """Set (or clear) the ``## MEMORY`` block — the self-maintained MEMORY.md.

        Re-set after each ``memory_write`` so the LLM sees
        the updated memory next tick. Static config — does not bump ``seq``.
        """
        self._memory_block = memory_block

    def set_rskills_block(self, block: str | None) -> None:
        """Set (or clear) the ``## RSKILLS`` block (``render_rskills_block``).

        Re-set on every palette change. Static config — does not bump ``seq``.
        """
        self._rskills_block = block

    def set_spatial_memory(self, graph: SceneGraph | None) -> None:
        """Set (or clear) the spatial-memory snapshot behind ``memory_objects``.

        Re-set every heartbeat after detector ingest. Static config — does not
        bump ``seq``: ingest jitters poses every snapshot, and waking the LLM on
        that would defeat the heartbeat-idle gate.

        Example:
            >>> from openral_core import Pose6D, SceneGraph, SpatialNode, SpatialNodeKind
            >>> r = ContextRenderer()
            >>> r.set_spatial_memory(
            ...     SceneGraph(
            ...         nodes=[
            ...             SpatialNode(
            ...                 node_id="box_2",
            ...                 kind=SpatialNodeKind.OBJECT,
            ...                 label="box",
            ...                 pose=Pose6D(
            ...                     xyz=(0.4, 0.1, 0.0), quat_xyzw=(0, 0, 0, 1), frame_id="map"
            ...                 ),
            ...                 first_seen_ns=1,
            ...                 last_seen_ns=1,
            ...             )
            ...         ]
            ...     )
            ... )
            >>> "box id=box_2@(+0.40,+0.10,+0.00)" in r.render(world_state=None)
            True
        """
        self._spatial_memory = graph

    # ── mission (sequential task queue) ───────────────────────

    def set_mission(self, mission: MissionState | None) -> None:
        """Set (or clear) the active mission rendered as ``## MISSION``.

        A new mission is a new goal — an **event** — so this bumps ``seq``
        to wake an otherwise-idle heartbeat (unlike the static
        ``set_robot_model`` / ``set_memory_block``). The active task's
        text is the goal the reasoner pursues until it is verified and the queue
        advances. A different mission object drops the open grasp misses (they were
        about the previous goal); re-setting the same one (``decompose_mission``'s
        subdivide path, which only bumps ``seq``) keeps them.
        """
        if mission is not self._mission:
            self._grasp_misses.clear()
        self._mission = mission
        self._seq += 1

    def set_in_view(self, objects: ObjectsMetadata | None) -> None:
        """Set (or clear) the camera-space ``in_view`` enumeration.

        The latest continuous-detector ``ObjectsMetadata`` — 2D detections
        with stable ``det_id``s — rendered as the ``in_view[<camera>]`` line in
        WORLD_STATE. Depth-free: it grounds a goal noun onto a concrete object
        even when the 3D ``scene_objects`` line is empty (RGB-only / no lift).

        ``seq`` bumps only when the *rendered enumeration changes* (an
        object appears, disappears, changes label, or its pixel centre moves).
        A continuous detector republishes every frame; bumping unconditionally
        made the heartbeat-idle gate permanently ineffective — the LLM was
        woken every heartbeat forever just because frames kept arriving with
        the same content.
        """
        before = self._render_in_view()
        self._in_view = objects
        if self._render_in_view() != before:
            self._seq += 1

    def set_inflight_skill(
        self, rskill_id: str | None, *, stamp_ns: int = 0, state: str = "running"
    ) -> None:
        """Record (or clear) the ``execute_rskill`` goal currently in flight.

        Called by the node at dispatch (``state="dispatching"`` — sent but
        not yet accepted; weights may be cold-loading), on goal accept
        (``state="running"``), and on the terminal result (``None``).
        Surfacing the phase matters: a cold load can otherwise read as a
        stalled task and spuriously escalate to the operator (observed
        live, 2026-07-20). Every transition bumps ``seq``; re-asserting
        the same state is a no-op.
        """
        new = None if rskill_id is None else (rskill_id, stamp_ns, state)
        if new != self._inflight:
            if new is None or self._inflight is None or new[0] != self._inflight[0]:
                self._inflight_feedback = ""
            self._inflight = new
            self._seq += 1

    def set_inflight_feedback(self, text: str) -> None:
        """Latest progress of the in-flight goal (``ExecuteRskill`` feedback).

        Rendered on the ``in_flight:`` line. A progress tick is not an event —
        it never bumps ``seq`` (the in-flight backstop decides when the LLM
        looks at it).
        """
        self._inflight_feedback = text

    def set_safety_status(self, status: SafetyStateRecord | None) -> None:
        """Set the latest ``/openral/safety_status``, rendered as ``## SAFETY``.

        Bumps ``seq`` when the latched flag or the reason changes, or when a
        status arrives after the last one had gone stale (UNKNOWN → live); the
        1 Hz liveness refresh of an unchanged, live state is not an event.
        """
        before = self._safety
        self._safety = status
        if status is None:
            self._safety_was_fresh = None
            self._seq += 1
            return
        changed = before is None or (before.latched, before.reason) != (
            status.latched,
            status.reason,
        )
        if not self._note_safety_freshness(self._safety_fresh()) and changed:
            self._seq += 1

    def refresh_clock_state(self) -> None:
        """Fold time-dependent context into ``seq``: a safety status going stale.

        No message announces that nothing arrived, so ``ReasonerCore.prepare_tick``
        calls this once per tick, before its gates read ``seq`` and before the
        render. ``## SAFETY`` then renders the freshness evaluated here, and
        reading ``seq`` or rendering never changes the renderer.
        """
        if self._safety is not None:
            self._note_safety_freshness(self._safety_fresh())

    def _note_safety_freshness(self, fresh: bool) -> bool:
        """Record the safety status's freshness; bump ``seq`` when it changed.

        Called on a status's arrival and from ``refresh_clock_state``. Returns
        whether it bumped.
        """
        if fresh == self._safety_was_fresh:
            return False
        self._safety_was_fresh = fresh
        self._seq += 1
        return True

    def _safety_fresh(self) -> bool:
        """Whether the last safety status is recent enough to trust.

        ``False`` without a clock: freshness cannot be shown, and a status that
        cannot be shown current is never rendered as "clear".
        """
        st = self._safety
        if st is None or self._now_ns is None:
            return False
        # A negative age (the graph clock jumped back, e.g. a sim reset) proves
        # nothing about freshness: UNKNOWN until the next status arrives.
        return 0.0 <= (self._now_ns() - st.stamp_ns) / 1e9 <= SAFETY_STATUS_LIVENESS_S

    @property
    def safety_latched(self) -> bool:
        """True while the last ``/openral/safety_status`` reported a latched fault."""
        return self._safety is not None and self._safety.latched

    @property
    def safety_needs_restart(self) -> bool:
        """True while the latched stop is one the kernel never resets: its launch is gone."""
        st = self._safety
        return st is not None and st.latched and st.reason.startswith(_LAUNCH_GONE)

    @property
    def inflight_skill(self) -> str | None:
        """rskill_id of the goal currently in flight on the action server, or None."""
        return self._inflight[0] if self._inflight is not None else None

    @property
    def inflight_state(self) -> str | None:
        """Phase of the in-flight goal (``"dispatching"`` / ``"running"``), or None."""
        return self._inflight[2] if self._inflight is not None else None

    #: Max distinct labels retained in the sticky ``located`` store.
    _LOCATED_CAP = 12

    def note_located(self, objects: ObjectsMetadata | None) -> None:
        """Persist open-vocab ``locate_in_view`` hits into the sticky ``located`` line.

        Complements ``set_in_view`` (the continuous detector's
        fixed-vocab frame, overwritten every tick): when the reasoner
        confirms a goal noun via the open-vocab ``locate_in_view`` detector
        (e.g. ``basket``, ``ketchup`` — labels the fixed indoor vocabulary
        mislabels as ``tray``/``bottle``), the hit is kept here keyed by
        lowercased label (latest bbox wins, capped at ``_LOCATED_CAP``)
        so it survives the next clobber. A confirmed detection is an
        event, so this bumps ``seq``. ``None``/empty is a no-op.

        Example:
            >>> from openral_core import ObjectDetection2D, ObjectsMetadata
            >>> r = ContextRenderer()
            >>> r.note_located(
            ...     ObjectsMetadata(
            ...         sensor_id="top",
            ...         model_id="omdet",
            ...         frame_width=256,
            ...         frame_height=256,
            ...         detections=[
            ...             ObjectDetection2D(
            ...                 label="basket", confidence=0.6, bbox_xyxy=(10, 20, 30, 40)
            ...             )
            ...         ],
            ...     )
            ... )
            >>> "located[top]: basket" in r.render(world_state=None)
            True
        """
        if objects is None or not objects.detections:
            return
        self._located_sensor = objects.sensor_id or self._located_sensor
        for det in objects.detections:
            key = det.label.strip().lower()
            if not key:
                continue
            self._located.pop(key, None)  # re-insert so newest sorts last / evicts last
            self._located[key] = det
        while len(self._located) > self._LOCATED_CAP:
            self._located.pop(next(iter(self._located)))  # evict oldest
        self._seq += 1

    def clear_located(self) -> None:
        """Drop the sticky open-vocab ``located`` store (new operator goal).

        The ``located`` line is documented to the LLM as the *authoritative*
        grounding, but its hits describe where objects were when they were
        confirmed — a fresh operator goal (often after the robot has moved
        things) must not inherit stale authority. Bumps ``seq`` when
        anything was actually dropped.
        """
        if self._located:
            self._located.clear()
            self._located_sensor = None
            self._seq += 1

    def set_reward_state(self, reward: RewardStateRecord | None) -> None:
        """Set (or clear) the latest reward assessment rendered as ``## REWARD``.

        Surfaces **both** reward heads (progress closeness +
        success done-confidence), distinctly labelled, so the LLM uses progress
        for persist-vs-replan and success for done-ness. A fresh assessment is an
        **event**, so this bumps ``seq`` to wake an otherwise-idle heartbeat.

        Example:
            >>> r = ContextRenderer()
            >>> r.set_reward_state(
            ...     RewardStateRecord(
            ...         progress=0.81,
            ...         success=0.45,
            ...         progress_trend=0.04,
            ...         success_trend=0.01,
            ...         task="pick the bowl",
            ...         stamp_ns=0,
            ...     )
            ... )
            >>> "progress=0.81 (closeness" in r.render(world_state=None)
            True
            >>> "success=0.45 (done-confidence" in r.render(world_state=None)
            True
        """
        self._reward_state = reward
        self._seq += 1

    @property
    def mission(self) -> MissionState | None:
        """The active ``MissionState``, or ``None``.

        The node mutates it in place for non-waking bookkeeping
        (``MissionState.record_attempt`` / ``MissionState.mark_verifying``);
        completion/abandonment go through ``advance_mission`` so the next
        active task wakes the reasoner.
        """
        return self._mission

    def advance_mission(self, *, done: bool, verdict: str) -> TaskState | None:
        """Terminate the active task and activate the next, bumping ``seq``.

        ``done=True`` marks the active task ``done`` (verified complete);
        ``done=False`` marks it ``abandoned`` (ladder exhausted / unverifiable).
        Advancing the queue is an event — the new active task must wake the
        reasoner to dispatch it — so this bumps ``seq`` whenever a mission is
        present. Returns the newly-active ``TaskState``, or ``None`` when the
        mission is finished. A no-op (no mission / no active task) does not bump.
        Drops the open grasp misses: they were about the task that just ended.
        """
        if self._mission is None:
            return None
        nxt = (
            self._mission.complete_active(verdict)
            if done
            else self._mission.abandon_active(verdict)
        )
        self._grasp_misses.clear()
        self._seq += 1
        return nxt

    # ── rolling buffer mutators ─────────────────────────────────────────────

    def append_failure(self, record: FailureEventRecord) -> None:
        """Push a failure event onto the rolling buffer.

        A ``GraspOutcomeEvidence`` payload (issue #353, ``KIND_GRASP_OUTCOME``) also
        opens (``miss``) or closes (``attach``) that hand's grasp-miss reflection; the
        event itself is buffered like any other. An undecodable payload only buffers.
        """
        self._failures.append(record)
        evidence = _decode_evidence(record.evidence_json)
        if isinstance(evidence, GraspOutcomeEvidence):
            if evidence.outcome == "miss":
                self._grasp_misses.pop(evidence.jaw_link, None)
                self._grasp_misses[evidence.jaw_link] = evidence
                while len(self._grasp_misses) > self._buffer_size:
                    del self._grasp_misses[next(iter(self._grasp_misses))]
            else:
                self._grasp_misses.pop(evidence.jaw_link, None)
        self._seq += 1

    def append_execution(self, record: ExecutionEventRecord, *, wake: bool = True) -> None:
        """Push a skill execution outcome onto the rolling buffer.

        A completed skill is a meaningful event, so this bumps ``seq`` —
        the success/failure feedback should wake an otherwise-idle heartbeat.
        ``wake=False`` records something the model already knows (what it just
        said to the operator) without bumping ``seq``: it is in the next
        snapshot, but does not by itself buy another LLM call.
        """
        self._executions.append(record)
        if wake:
            self._seq += 1

    def append_perception(self, record: PerceptionEventRecord) -> None:
        """Push a perception event onto the rolling buffer.

        A record whose text repeats the newest one of the same ``kind`` is
        dropped — no append, no ``seq`` bump. The continuous detector publishes
        ``"N objects"`` every period; appending each copy filled the buffer with
        duplicates and woke the LLM every heartbeat on unchanged content (the
        same rule ``set_in_view`` applies to its frames).
        """
        for prev in reversed(self._perception):
            if prev.kind == record.kind:
                if prev.text == record.text:
                    return
                break
        self._perception.append(record)
        self._seq += 1

    def forget_conversation(self, *, keep: PromptRecord | None = None) -> None:
        """Drop the previous goal's operator exchange when a new goal replaces it (#661).

        Removes every queued prompt but ``keep`` (the new goal's own), what the reasoner
        said to its operator (``(emit_prompt)`` lines in ``## EXECUTION``), and the
        unanswered question (``awaiting_operator``). Skill outcomes and failures stay: they
        describe the robot and the scene, not the old goal's words. In the fleet spike a
        robot given "pick up the orange" asked about "the left block or the right block",
        the previous goal's words.

        Example:
            >>> r = ContextRenderer()
            >>> old = PromptRecord(text="pick the block", metadata_json="", stamp_ns=0)
            >>> new = PromptRecord(text="pick the orange", metadata_json="", stamp_ns=1)
            >>> _ = r.append_prompt(old)
            >>> new = r.append_prompt(new)
            >>> r.awaiting_operator = "Which block?"
            >>> r.forget_conversation(keep=new)
            >>> [p.text for p in r.prompts], r.awaiting_operator
            (['pick the orange'], None)
        """
        # Just the new goal's own prompt, even when a full buffer evicted it on arrival.
        self._prompts = [keep] if keep is not None else []
        kept = [rec for rec in self._executions if rec.rskill_id != "(emit_prompt)"]
        if len(kept) != len(self._executions):
            self._executions.clear()
            self._executions.extend(kept)
        self.awaiting_operator = None

    def clear_failures(self) -> None:
        """Drop accumulated failure + skill-execution records.

        Also drops the open grasp misses. Called when the operator clears a safety
        e-stop: the e-stop aborts
        the in-flight skill (recorded as a ``safety_estop`` failure + failed
        execution), and once safety state is reset those records are stale
        — left in context they make the LLM keep refusing to retry. Bumps
        ``seq`` so an otherwise-idle heartbeat re-evaluates.
        """
        if self._failures or self._executions or self._grasp_misses:
            self._failures.clear()
            self._executions.clear()
            self._grasp_misses.clear()
            self._seq += 1

    def append_prompt(self, record: PromptRecord) -> PromptRecord:
        """Push an operator prompt onto the rolling buffer; return the record as stored.

        Priority resolution:

        * If ``record.priority`` is anything other than the
          default sentinel (10), it wins verbatim.
        * Otherwise, ``metadata_json`` is parsed and its
          top-level ``priority`` field (if present and ``int``) is
          honoured — that's the field the F10
          ``prompt_router_node`` writes on every fan-out.
        * Otherwise the default of 10 is kept.

        After resolution, the record is inserted so the buffer stays
        ordered by priority descending then arrival ascending. When
        the buffer would exceed ``_buffer_size``, the oldest entry
        in the **lowest-priority** band is evicted (high-priority
        prompts never get dropped to make room for a low-priority
        arrival).
        """
        resolved = record
        if record.priority == DEFAULT_PROMPT_PRIORITY:
            parsed = _extract_priority(record.metadata_json)
            if parsed != DEFAULT_PROMPT_PRIORITY:
                resolved = dataclasses.replace(record, priority=parsed)
        # Find the insertion point: keep the list ordered by
        # ``-priority`` (descending) and stable arrival order.
        insert_at = len(self._prompts)
        for i, existing in enumerate(self._prompts):
            if existing.priority < resolved.priority:
                insert_at = i
                break
        self._prompts.insert(insert_at, resolved)
        # Over capacity: evict the oldest of the lowest priority present, so an operator's
        # latest correction is never the one dropped. The list is ordered by priority, then
        # arrival: that is the first entry of the last band. A lone lowest-priority arrival
        # is itself that entry.
        while len(self._prompts) > self._buffer_size:
            lowest = self._prompts[-1].priority
            del self._prompts[next(i for i, p in enumerate(self._prompts) if p.priority == lowest)]
        self._seq += 1
        return resolved

    # ── rendering ───────────────────────────────────────────────────────────

    def render(self, *, world_state: WorldState | None) -> str:
        """Return the deterministic text snapshot for an LLM tick.

        Args:
            world_state: Latest WorldState snapshot, or ``None`` when
                the aggregator has not yet produced one.

        Returns:
            A multi-section text block: optional ``## ROBOT`` self-model,
            ``## MEMORY``, ``## RSKILLS`` (the robot's rSkill set and the retired ones),
            ``## MISSION`` (the active task queue, when a non-empty mission is set),
            ``## SAFETY`` (the latched safety state, once one arrived), and ``## REWARD``
            (the latest two-head reward assessment, when set) followed by ``## WORLD_STATE``,
            ``## EXECUTION``, ``## FAILURES``, ``## PERCEPTION``, ``## PROMPTS``.
        """
        sections: list[str] = []
        if self._robot_model is not None:
            sections += ["## ROBOT", self._robot_model, ""]
        if self._memory_block is not None:
            sections += [self._memory_block, ""]
        if self._rskills_block is not None:
            sections += ["## RSKILLS", self._rskills_block, ""]
        if self._mission is not None and not self._mission.is_empty():
            sections += ["## MISSION", self._mission.render(), ""]
        if self._safety is not None:
            sections += ["## SAFETY", self._render_safety(), ""]
        if self._reward_state is not None:
            sections += ["## REWARD", self._render_reward(), ""]
        sections += [
            "## WORLD_STATE",
            self._render_world_state(world_state),
            "",
            "## EXECUTION",
            self._render_executions(),
            "",
            "## FAILURES",
            self._render_failures(),
            "",
            "## PERCEPTION",
            self._render_perception(),
            "",
            "## PROMPTS",
            self._render_prompts(),
        ]
        return "\n".join(sections).rstrip() + "\n"

    def _age(self, stamp_ns: int) -> str:
        """`` age=<s>s`` for an event stamped ``stamp_ns``; ``""`` without a clock/stamp.

        Also ``""`` when the age is negative or over a day: the stamp then comes
        from another clock base (a sim-time publisher read by a wall-clock
        reasoner — ``deploy_e2e`` gives the kernel ``use_sim_time`` but not the
        reasoner), and a wrong age is worse than none.
        """
        if self._now_ns is None or stamp_ns <= 0:
            return ""
        age_s = (self._now_ns() - stamp_ns) / 1e9
        # ponytail: plausibility window, not a clock-base check; exact once the
        # reasoner shares the graph clock.
        if not 0.0 <= age_s <= _MAX_PLAUSIBLE_AGE_S:
            return ""
        return f" age={age_s:.1f}s"

    def _render_safety(self) -> str:
        """One line: latched / dropping / clear, or UNKNOWN when the topic went quiet."""
        st = self._safety
        assert st is not None  # render() guards `is not None` before calling
        # The freshness ``seq`` tracks (last arrival / ``refresh_clock_state``),
        # not a fresh evaluation: what the model is shown matches what was seen.
        if not self._safety_was_fresh:
            quiet = (
                "no clock to tell whether the last safety status is current"
                if self._now_ns is None
                else f"no safety status for {(self._now_ns() - st.stamp_ns) / 1e9:.0f}s"
            )
            return (
                f"UNKNOWN — {quiet}; treat the robot as stopped and tell the operator "
                "rather than dispatching motion."
            )
        if self.safety_needs_restart:
            return (
                f"LATCHED reason={st.reason}{self._age(st.stamp_ns)} — the launch that started "
                "the robot is gone; the safety kernel refuses every motion and every reset. Do "
                "not dispatch skills and do not ask for a reset; tell the operator to end the "
                "deploy and start it again, and wait(until='operator')."
            )
        if st.latched:
            return (
                f"LATCHED reason={st.reason or '?'}{self._age(st.stamp_ns)} — every motion is "
                "refused until the operator resets the e-stop. Do not dispatch skills; tell "
                "the operator what stopped and wait(until='operator'). If nobody resets it in "
                "the operator reply budget, the mission ends as blocked on its own."
            )
        if st.reason.startswith("hold_"):
            return (
                f"holding the arm reason={st.reason} (not latched) — the running skill keeps "
                "commanding the hand into something outside its work area; the kernel is "
                "holding the arm clear and will end the goal if it continues."
            )
        if st.reason:
            return (
                f"dropping motion reason={st.reason} (not latched) — the next motion may be "
                "refused again until the cause clears."
            )
        return "clear"

    def _render_reward(self) -> str:
        """Render the two-head reward assessment.

        Both heads carry distinct meanings, so they are labelled in line: progress
        is *closeness* (the gated head, drives persist-vs-replan), success is
        *done-confidence* (compressed; secondary). Trends are per-frame slopes so a
        rising progress (``+``) says "persist", a flat/falling one says "replan".
        """
        r = self._reward_state
        assert r is not None  # render() guards `is not None` before calling
        return (
            f"reward[{r.task}]: progress={r.progress:.2f} (closeness, "
            f"trend {r.progress_trend:+.3f}/frame), "
            f"success={r.success:.2f} (done-confidence, trend {r.success_trend:+.3f}/frame). "
            "Gate on progress for persist-vs-replan; success is a secondary done-ness cue."
            f"{self._age(r.stamp_ns)}"
        )

    def _render_world_state(self, world_state: WorldState | None) -> str:
        """Render the WorldState block — deterministic key order, no pixels."""
        if world_state is None:
            # The camera-space in_view enumeration is depth-free and may
            # arrive before the first WorldState snapshot — surface it regardless.
            parts = (
                self._render_nav_goals(),
                self._render_memory_objects(),
                self._render_in_view(),
            )
            extra = "\n".join(x for x in parts if x)
            return f"(no snapshot yet)\n{extra}" if extra else "(no snapshot yet)"
        lines: list[str] = [f"stamp_ns: {world_state.stamp_ns}{self._age(world_state.stamp_ns)}"]
        lines += _render_base_pose(world_state)
        if world_state.joint_state is not None:
            js = world_state.joint_state
            joints = ", ".join(
                f"{name}={pos:+.3f}"
                for name, pos in sorted(zip(js.name, js.position, strict=False))
            )
            lines.append(f"joint_state: {joints}")
        if world_state.ee_poses:
            for ee_name, pose in sorted(world_state.ee_poses.items()):
                x, y, z = pose.xyz
                qx, qy, qz, qw = pose.quat_xyzw
                lines.append(
                    f"ee_pose[{ee_name}]: xyz=({x:+.3f},{y:+.3f},{z:+.3f}) "
                    f"quat_xyzw=({qx:+.3f},{qy:+.3f},{qz:+.3f},{qw:+.3f}) "
                    f"frame={pose.frame_id}",
                )
        lines += _render_holding(world_state)
        if world_state.battery_pct is not None:
            lines.append(f"battery_pct: {world_state.battery_pct:.1f}")
        if world_state.diagnostics:
            diag = ", ".join(
                f"{name}={status}" for name, status in sorted(world_state.diagnostics.items())
            )
            lines.append(f"diagnostics: {diag}")
        if world_state.detected_objects:
            # #14 — surface the lifted scene objects so the LLM can map a goal
            # noun onto a detected label with its own semantics (a "baguette"
            # goal onto the detected "bread"). One entry PER INSTANCE (label +
            # centre + size + track) — never deduped by label: two boxes must
            # read as two so the LLM loops over them, and grounding refuses a
            # bare label that matches several live detections.
            lines += _render_instances(
                "scene_objects",
                [
                    (
                        o.pose.frame_id,
                        o.label,
                        o.pose.xyz,
                        o.bbox_3d,
                        ("" if o.track_id is None else f" track={o.track_id}")
                        # Remembered but not confirmed (restored, or its evidence decayed).
                        + (
                            " [uncertain]"
                            if belief_state(o.existence) is ObjectBeliefState.UNCERTAIN
                            else ""
                        ),
                    )
                    for o in world_state.detected_objects
                ],
            )
            counts = Counter(o.label.strip().casefold() for o in world_state.detected_objects)
            repeated = sorted(label for label, n in counts.items() if n > 1)
            if repeated:
                lines.append(
                    f"repeated_labels: {', '.join(repeated)} — a bare label is ambiguous; "
                    "to pin one as grasp_target, name the instance's memory_objects id as "
                    "grasp_target.object_id (recall_object it when it is not listed)."
                )
        nav_goals = self._render_nav_goals()
        if nav_goals:
            lines.append(nav_goals)
        memory = self._render_memory_objects()
        if memory:
            lines.append(memory)
        in_view = self._render_in_view()
        if in_view:
            lines.append(in_view)
        return "\n".join(lines)

    def _render_memory_objects(self) -> str:
        """Render spatial-memory OBJECT nodes as ``memory_objects[<frame>]``, or ``""``.

        ``<label> id=<node_id>@(x,y,z) size=(dx,dy,dz)`` per node — the id is
        what ``grasp_target.object_id`` takes to pick one instance of a label. A
        node not believed present is marked ``[uncertain]`` or ``[absent]``.
        """
        graph = self._spatial_memory
        if graph is None:
            return ""
        return "\n".join(
            _render_instances(
                "memory_objects",
                [
                    (
                        n.pose.frame_id,
                        f"{n.label or '?'} id={n.node_id}",
                        n.pose.xyz,
                        n.bbox_3d,
                        "" if n.state is ObjectBeliefState.PRESENT else f" [{n.state.value}]",
                    )
                    for n in graph.nodes
                    if n.kind is SpatialNodeKind.OBJECT
                ],
            )
        )

    def _render_nav_goals(self) -> str:
        """Render the cell's declared navigation goals, one per line, or ``""`` (ADR-0133).

        A header that says how to use them, then per goal its name, aliases, frame, position,
        heading (yaw and the exact quaternion the navigation skill takes) and description.
        Only declared places (``SpatialNode.declared``), never perceived ones.
        """
        graph = self._spatial_memory
        if graph is None:
            return ""
        goals = sorted(
            (n for n in graph.nodes if n.kind is SpatialNodeKind.PLACE and n.declared),
            key=lambda n: n.node_id,
        )
        if not goals:
            return ""
        lines = [
            "nav_goals (declared stations, not perceived; to go to one, dispatch the "
            "navigation skill with its exact position and quat_xyzw):"
        ]
        for n in goals:
            q = n.pose.quat_xyzw
            aliases = f" aliases={','.join(n.aliases)}" if n.aliases else ""
            # One line per goal: a multi-line YAML description must not break the format.
            description = " ".join(n.description.split())
            note = f' "{description}"' if description else ""
            lines.append(
                f"- {n.label} id={n.node_id}{aliases} {n.pose.frame_id}"
                f"@({n.pose.xyz[0]:+.3f},{n.pose.xyz[1]:+.3f}) "
                f"yaw={math.degrees(quat_xyzw_to_yaw(*q)):.0f}deg "
                f"quat_xyzw=({q[0]:.4f},{q[1]:.4f},{q[2]:.4f},{q[3]:.4f}){note}"
            )
        return "\n".join(lines)

    def _render_in_view(self) -> str:
        """Render the camera-space ``in_view`` enumeration, or ``""``.

        ``in_view[<camera>]: #<det_id> <label> @px(<cx>,<cy>), …`` — one entry per
        live 2D detection, ``@px`` the pixel centre in the detector's frame
        (image space, **not** a 3D pose). Ordered by ``det_id`` for a stable
        context. Distinct from the 3D ``scene_objects[<map>]:@(x,y,z)`` line so the
        two coordinate spaces never blur; it populates without the 3D lift.
        """
        lines: list[str] = []
        md = self._in_view
        if md is not None and md.detections:
            items = ", ".join(
                f"#{d.det_id} {d.label} @px({(d.bbox_xyxy[0] + d.bbox_xyxy[2]) // 2},"
                f"{(d.bbox_xyxy[1] + d.bbox_xyxy[3]) // 2})"
                for d in sorted(md.detections, key=lambda d: d.det_id)
            )
            lines.append(f"in_view[{md.sensor_id}]: {items}")
        # Sticky open-vocab locate hits. These carry the goal nouns the
        # fixed-vocabulary in_view line mislabels, so they are the authoritative
        # grounding for decomposing / dispatching against the mission objects.
        if self._located:
            loc = ", ".join(
                f"{d.label} @px({(d.bbox_xyxy[0] + d.bbox_xyxy[2]) // 2},"
                f"{(d.bbox_xyxy[1] + d.bbox_xyxy[3]) // 2})"
                for d in self._located.values()
            )
            lines.append(f"located[{self._located_sensor or 'view'}]: {loc}")
        return "\n".join(lines)

    def _render_failures(self) -> str:
        """Render the failure buffer; one line per event, oldest first."""
        if not self._failures:
            return "(none)"
        lines: list[str] = []
        for rec in self._failures:
            evidence_summary = _summarise_evidence_json(
                rec.evidence_json, base_frame=self._base_frame
            )
            lines.append(
                f"[{rec.source}] kind={failure_kind_name(rec.kind)} "
                f"severity={_SEVERITY_NAMES.get(rec.severity, rec.severity)}"
                f"{self._age(rec.stamp_ns)} "
                f"skill={rec.rskill_id or '-'} trace={rec.trace_id[:8] or '-'} {evidence_summary}",
            )
        return "\n".join(lines)

    def _render_executions(self) -> str:
        """Render the execution-feedback buffer; one line per outcome, oldest first.

        A leading ``in_flight:`` line (when a skill is currently running) so
        the LLM never double-dispatches into a busy runner blind. Then
        ``[ok] skill=<id>: <summary>`` for successes; failures append the
        Reflexion strategy hint: ``[failed] skill=<id>: <summary> — reflect: <hint>``.
        Last, one ``[grasp_miss] hand=<jaw link>`` line per open grasp miss (issue #353)
        with its ``reflect_on_grasp_miss`` hint.
        """
        lines: list[str] = []
        if self._inflight is not None:
            rskill_id, stamp_ns, state = self._inflight
            phase = (
                "was just dispatched and is being accepted / loading its policy "
                "(cold weight loads can take tens of seconds)"
                if state == "dispatching"
                else "is RUNNING right now"
            )
            elapsed = self._age(stamp_ns).replace(" age=", ", running for ")
            feedback = (
                f"; latest feedback: {self._inflight_feedback}" if self._inflight_feedback else ""
            )
            lines.append(
                f"in_flight: skill={rskill_id} {phase} "
                f"(state={state}, dispatched at stamp_ns={stamp_ns}{elapsed}{feedback}). "
                "Do not dispatch another execute_rskill until it returns, and do not "
                "escalate to the operator just because it has not finished; poll "
                "query_task_progress, or wait(until='skill_result') — its result wakes you."
            )
        for rec in self._executions:
            line = (
                f"[{rec.outcome}] skill={rec.rskill_id or '-'}{self._age(rec.stamp_ns)}: "
                f"{rec.summary}"
            )
            if rec.evidence_json:
                line += (
                    f" {_summarise_evidence_json(rec.evidence_json, base_frame=self._base_frame)}"
                )
            if rec.reflection:
                line += f" — reflect: {rec.reflection}"
            lines.append(line)
        for hand, miss in self._grasp_misses.items():
            hint = reflect_on_grasp_miss(
                hand,
                miss.target_id,
                miss.short_of_command,
                consecutive_misses=miss.consecutive_misses,
            )
            lines.append(
                f"[grasp_miss] hand={hand} target={miss.target_id or '-'} "
                f"misses={miss.consecutive_misses} — reflect: {hint}"
            )
        return "\n".join(lines) if lines else "(none)"

    def _render_perception(self) -> str:
        """Render the perception buffer; one line per event, oldest first."""
        if not self._perception:
            return "(none)"
        return "\n".join(
            f"[{rec.kind}]{self._age(rec.stamp_ns)} {rec.text}" for rec in self._perception
        )

    def _render_prompts(self) -> str:
        """Render the pending-prompt buffer; one line per prompt.

        The buffer is kept ordered by priority descending (then arrival
        ascending), so high-priority operator prompts render first.
        """
        if not self._prompts:
            return "(none)"
        return "\n".join(rec.text for rec in self._prompts)

    # ── readers used by tests and the action dispatcher ────────────────────

    @property
    def failures(self) -> tuple[FailureEventRecord, ...]:
        """Return a snapshot of the failure buffer (oldest first)."""
        return tuple(self._failures)

    @property
    def executions(self) -> tuple[ExecutionEventRecord, ...]:
        """Return a snapshot of the execution-feedback buffer (oldest first)."""
        return tuple(self._executions)

    @property
    def perception_events(self) -> tuple[PerceptionEventRecord, ...]:
        """Return a snapshot of the perception buffer (oldest first)."""
        return tuple(self._perception)

    @property
    def prompts(self) -> tuple[PromptRecord, ...]:
        """Return a snapshot of the prompt buffer (oldest first)."""
        return tuple(self._prompts)

    @property
    def seq(self) -> int:
        """Monotonic mutation counter.

        Increments on every successful ``append_failure``,
        ``append_perception``, or ``append_prompt``. Used by
        ``ReasonerCore`` to short-circuit a
        heartbeat tick when no event has arrived since the last
        successful tick ("heartbeat_idle").

        Not reset by ``drain_prompts`` — the buffer is empty
        afterwards but the renderer has still "seen" the prompt.

        A safety status going stale bumps it via ``refresh_clock_state``, not
        here: reading ``seq`` never changes the renderer.
        """
        return self._seq

    def drain_prompts(
        self, *, seen: tuple[PromptRecord, ...] | None = None
    ) -> tuple[PromptRecord, ...]:
        """Return and clear the prompt buffer.

        Prompts are pull-once events — once the reasoner has seen one
        on a tick it should not see the same one again, so the
        reasoner_node calls ``drain_prompts`` after each
        successful ``render``. Records come back ordered by
        priority descending (then arrival ascending).

        Args:
            seen: When given, drain **only** these records (matched by
                identity) and keep the rest. Used by the phased tick
                (``ReasonerCore.finish_tick``): a
                prompt that arrived while the LLM call was in flight was
                never rendered into the model's context, so it must
                survive for the next tick. ``None`` (default) drains
                everything — the pre-async behavior.
        """
        if seen is None:
            drained = tuple(self._prompts)
            self._prompts.clear()
            return drained
        seen_ids = {id(rec) for rec in seen}
        drained = tuple(rec for rec in self._prompts if id(rec) in seen_ids)
        self._prompts = [rec for rec in self._prompts if id(rec) not in seen_ids]
        return drained


def _extract_priority(metadata_json: str) -> int:
    """Pull a top-level ``priority`` field out of ``metadata_json``.

    Returns ``10`` (the default auto-cascade priority) when the JSON
    is empty / malformed / does not contain a top-level integer
    ``priority`` field. Mirrors the field
    ``PromptRouterNode._on_inbound`` writes on every fan-out.
    """
    if not metadata_json:
        return DEFAULT_PROMPT_PRIORITY
    try:
        parsed = json.loads(metadata_json)
    except json.JSONDecodeError:
        return DEFAULT_PROMPT_PRIORITY
    if not isinstance(parsed, dict):
        return DEFAULT_PROMPT_PRIORITY
    value = parsed.get("priority")
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    return DEFAULT_PROMPT_PRIORITY


#: Evidence fields that never belong in the one-line prompt summary.
#:
#: Non-collision summaries truncate at 120 chars; the reactive collision
#: line alone renders 121 chars for just ``collision_kind``/``horizon_step``/
#: ``link_a``/``link_b_or_object``/``min_distance_m``, so any extra field
#: sorting before ``link_a`` formerly evicted what the reasoner needs. Collision
#: summaries now preserve all scalar fields with bounded individual identifiers.
#:
#: ``joint_positions_rad`` exists so a stop can be replayed offline (issue
#: #187) but is useless to the planner; excluded **by role**, not by
#: rendered length (a 2-dof vector renders only 41 chars and still evicted
#: ``link_a``).
_PROMPT_EXCLUDED_FIELDS = frozenset({"joint_positions_rad", "joint_names"})

#: Backstop for a future bulk field nobody remembered to name above: a list
#: that renders longer than this is dropped too. Short arrays stay inline,
#: because for ``SuppressedSummaryEvidence`` the parallel arrays *are* the
#: roll-up.
_PROMPT_FIELD_BUDGET = 48
_COLLISION_IDENTIFIER_BUDGET = 256

#: Prompt keys for the collision evidence's voxel coordinates, rendered as
#: ``<key>[<frame>]`` like every other framed prompt line. The wire names say
#: ``world_`` (a world-collision voxel) but the kernel's grid is the robot manifest's
#: ``base_frame`` (``base_footprint``, ``openarm_base``, ``pelvis``, ``world``...),
#: never the map frame.
_COLLISION_BASE_FRAME_KEYS: Final[Mapping[str, str]] = MappingProxyType(
    {
        "world_cell_center_m": "cell_center_m",
        "world_grid_origin_m": "grid_origin_m",
    }
)

#: Frame label for the voxel keys when no robot manifest is loaded (the frame is the
#: robot's ``base_frame``, but which one is unknown).
_UNKNOWN_BASE_FRAME = "robot base frame"


def _render_instances(
    key: str,
    items: list[
        tuple[
            str,
            str,
            tuple[float, float, float],
            tuple[float, float, float, float, float, float] | None,
            str,
        ]
    ],
) -> list[str]:
    """One ``<key>[<frame>]: name@(x,y,z) size=(dx,dy,dz)…`` line per frame.

    ``items`` are ``(frame, name, xyz, bbox_3d, suffix)``; entries sort by
    ``(name, xyz)`` and frames sort by name, so the context is deterministic.
    """
    by_frame: dict[str, list[str]] = {}
    for frame, name, xyz, bbox, suffix in sorted(items, key=lambda t: (t[0], t[1], t[2])):
        size = (
            ""
            if bbox is None
            else f" size=({bbox[3] - bbox[0]:.2f},{bbox[4] - bbox[1]:.2f},{bbox[5] - bbox[2]:.2f})"
        )
        by_frame.setdefault(frame, []).append(
            f"{name}@({xyz[0]:+.2f},{xyz[1]:+.2f},{xyz[2]:+.2f}){size}{suffix}"
        )
    return [f"{key}[{frame}]: {', '.join(entries)}" for frame, entries in by_frame.items()]


def _render_base_pose(world_state: WorldState) -> list[str]:
    """The ``base_pose:`` line, or nothing when the snapshot has no base pose."""
    if world_state.base_pose is None:
        return []
    bx, by, bz = world_state.base_pose.xyz
    return [
        f"base_pose: xyz=({bx:+.3f},{by:+.3f},{bz:+.3f}) frame={world_state.base_pose.frame_id}"
    ]


def _render_holding(world_state: WorldState) -> list[str]:
    """The ``holding:`` line: what the robot carries now (the kernel's attachment set).

    The ground truth for "is the object in hand". A released object kept as a
    frozen obstacle (``released_by_link`` set) is not carried.
    """
    carried = [a for a in world_state.attached_objects if a.released_by_link is None]
    if not carried:
        return []
    held = ", ".join(
        f"{a.object_id} on {a.attach_link} (confidence {a.confidence:.2f})" for a in carried
    )
    return [f"holding: {held}"]


def _decode_evidence(payload: str) -> FailureEvidence | None:
    """Decode a ``FailureTrigger.evidence_json`` payload, or ``None`` when it does not.

    ``None`` for an empty payload and for one the discriminated union rejects; the
    rendered failure line still shows such a payload raw (``_summarise_evidence_json``).
    """
    if not payload:
        return None
    try:
        return _FAILURE_ADAPTER.validate_json(payload)
    except ValidationError:
        return None


def _summarise_evidence_json(payload: str, *, base_frame: str | None = None) -> str:
    """Return a one-line summary of a FailureEvidence payload.

    ``base_frame`` is the robot manifest's ``base_frame``, the frame a collision's
    voxel coordinates are in; ``None`` labels them with a generic robot-frame name.

    Falls back to ``"evidence=<raw-truncated>"`` when the payload does
    not decode against the discriminator (a malformed publisher should
    be visible in the prompt, not silently swallowed).
    """
    if not payload:
        return ""
    evidence = _decode_evidence(payload)
    if evidence is None:  # a malformed publisher: show the payload raw
        try:
            return f"evidence={json.dumps(json.loads(payload), sort_keys=True)[:120]}"
        except ValueError:
            return f"evidence={payload[:120]!r}"
    dumped = {k: v for k, v in evidence.model_dump().items() if k != "kind"}
    omitted = {
        k: len(v)
        for k, v in dumped.items()
        if isinstance(v, list)
        and (k in _PROMPT_EXCLUDED_FIELDS or len(json.dumps(v)) > _PROMPT_FIELD_BUDGET)
    }
    summary_fields = {k: v for k, v in dumped.items() if k not in omitted}
    if evidence.kind == "collision":
        # Bound individual identifiers, never truncate the other actor or denial cause.
        summary_fields = {
            k: (
                v[:_COLLISION_IDENTIFIER_BUDGET] + "..."
                if isinstance(v, str) and len(v) > _COLLISION_IDENTIFIER_BUDGET
                else v
            )
            for k, v in summary_fields.items()
            if v is not None
        }
        # The kernel's not-evaluated sentinel (collision.cpp `fold_pair`; the contact-force
        # gate, which has no geometric pair) is not a depth: never show it as one.
        if summary_fields.get("min_distance_m") == -sys.float_info.max:
            summary_fields["min_distance_m"] = "not_evaluated"
        # The kernel's voxel grid is in the robot base frame, not the map: rename the
        # schema's `world_*` keys so the planner cannot read them as map coordinates.
        frame = base_frame or _UNKNOWN_BASE_FRAME
        summary_fields = {
            (
                f"{_COLLISION_BASE_FRAME_KEYS[k]}[{frame}]"
                if k in _COLLISION_BASE_FRAME_KEYS
                else k
            ): v
            for k, v in summary_fields.items()
        }
        summary_fields["check"] = "measured" if evidence.horizon_step == -1 else "predicted"
        summary = f"evidence={json.dumps(summary_fields, sort_keys=True)}"
    else:
        summary = f"evidence={json.dumps(summary_fields, sort_keys=True)[:120]}"
    # Disclosed after the truncation, never inside it (CLAUDE.md §1.4): a
    # dropped field must be visible as dropped, but it must not be what pushes
    # the identities out of the line. `[0]` is disclosed like any other count —
    # "present but empty" is what a record predating #187 looks like, and it is
    # worth being able to tell that from "the schema never had this field".
    return summary + "".join(f" +{k}[{n}]" for k, n in sorted(omitted.items()))


# Suppress unused-import — TypeAdapter import for PerceptionEventMetadata is
# reserved for the next iteration that will summarise perception payloads
# alongside their text. For now the text field carries enough; the adapter
# is left exposed so downstream consumers can decode metadata_json themselves.
_ = _PERCEPTION_ADAPTER
