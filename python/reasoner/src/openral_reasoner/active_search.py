"""Bounded active object search over the scene graph.

When a spatial-memory recall misses (``ROSObjectNotInMemory`` / empty
``RecallObjectResult``), this turns a ``SceneGraph``
into a **bounded, ranked frontier** of places to check, so the S2
Reasoner can drive a search loop that terminates.

Two responsibilities, both pure-Python (``openral_core`` only):

- **Candidate frontier** — ``plan_active_search`` ranks places by a
  generic heuristic (occluding containers first, then standable places).
  Semantic prioritization among candidates is the LLM's job via its
  commonsense priors; this supplies the bounded set it chooses from.
- **The bound** — ``SearchBudget`` caps the frontier and, via
  ``SearchProgress``, the attempt count. Exhaustion is the terminal
  *human-handoff* rung of the replanning ladder.
"""

from __future__ import annotations

from typing import Literal

from openral_core import (
    ObjectQueryEvidence,
    Pose6D,
    SceneGraph,
    SpatialNodeKind,
    SpatialRelationKind,
)
from pydantic import BaseModel, ConfigDict, Field

from openral_reasoner.mission import DEFAULT_MAX_ATTEMPTS


class SearchBudget(BaseModel):
    """Bounds an active object search.

    Attributes:
        max_candidates: Max places offered in the frontier per search.
        max_attempts: Max places actually visited before human-handoff.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    max_candidates: int = Field(default=5, ge=1, le=50)
    max_attempts: int = Field(default=5, ge=1, le=50)


class SearchCandidate(BaseModel):
    """One place worth checking for a missing object.

    Attributes:
        place_node_id: The place/container node to go to.
        goal: Navigation goal pose (map frame) — where to stand to look.
        open_container_id: Set when the candidate is an occluding container the
            planner must open before it can see inside; ``None`` for open places.
        reason: Short human/LLM-readable rationale.
        rank: Heuristic priority in [0, 1] (higher = check first).
    """

    model_config = ConfigDict(extra="forbid")

    place_node_id: str
    goal: Pose6D
    open_container_id: str | None = None
    reason: str
    rank: float = Field(ge=0.0, le=1.0)


def plan_active_search(
    graph: SceneGraph, *, target_text: str, budget: SearchBudget
) -> list[SearchCandidate]:
    """Build a bounded, ranked frontier of places to search for ``target_text``.

    Occluding containers rank first (objects hide inside them), then other
    containers, then standable ``place`` nodes. The list is truncated to
    ``budget.max_candidates``. Returns ``[]`` when the graph has nowhere to
    search — the caller then escalates to human-handoff.

    Args:
        graph: The current scene graph.
        target_text: What is being searched for (carried into each ``reason``).
        budget: The search bound.

    Returns:
        Ranked candidates, at most ``budget.max_candidates``.
    """
    nodes = {n.node_id: n for n in graph.nodes}
    # place a node is reached from: object/container -> at_place -> place.
    at_place = {e.src: e.dst for e in graph.edges if e.kind is SpatialRelationKind.AT_PLACE}

    candidates: list[SearchCandidate] = []
    for node in graph.nodes:
        if node.kind is SpatialNodeKind.OBJECT and node.is_container:
            # A container: go to its standoff place (if any) and open it to look.
            place_id = at_place.get(node.node_id)
            # SceneGraph guarantees edge targets exist; fall back to the node itself.
            goal_node = nodes.get(place_id, node) if place_id is not None else node
            rank = 0.9 if node.occludes_contents else 0.6
            candidates.append(
                SearchCandidate(
                    place_node_id=goal_node.node_id,
                    goal=goal_node.pose,
                    open_container_id=node.node_id,
                    reason=f"open {node.label or node.node_id!r} and look for {target_text!r}",
                    rank=rank,
                )
            )
        elif node.kind is SpatialNodeKind.PLACE:
            candidates.append(
                SearchCandidate(
                    place_node_id=node.node_id,
                    goal=node.pose,
                    reason=f"go to {node.label or node.node_id!r} and look for {target_text!r}",
                    rank=0.3,
                )
            )

    # Stable: rank desc, then node id for determinism.
    candidates.sort(key=lambda c: (-c.rank, c.place_node_id))
    return candidates[: budget.max_candidates]


class SearchProgress:
    """Tracks attempts against a ``SearchBudget`` (the runaway bound).

    The reasoner increments this on each search step; once attempts reach
    ``budget.max_attempts`` the search is **exhausted** and the caller hands off
    to a human (replanning-ladder terminal rung) instead of looping forever.
    """

    def __init__(self, budget: SearchBudget) -> None:
        """Start a fresh search against ``budget``."""
        self._budget = budget
        self._attempts = 0

    @property
    def attempts(self) -> int:
        """Number of search steps consumed so far."""
        return self._attempts

    @property
    def exhausted(self) -> bool:
        """True once the attempt budget is spent (→ human-handoff)."""
        return self._attempts >= self._budget.max_attempts

    def record_attempt(self) -> bool:
        """Consume one attempt; return ``True`` while budget remains, else ``False``."""
        self._attempts += 1
        return not self.exhausted

    def reset(self) -> None:
        """Reset the counter (e.g. on a fresh operator goal)."""
        self._attempts = 0


def format_search_frontier(candidates: list[SearchCandidate], target_text: str) -> str:
    """Render the bounded frontier as an LLM-readable text block for the cascade."""
    if not candidates:
        return (
            f"active_search: {target_text!r} is not in memory and there are no known "
            "places to search — hand off to a human."
        )
    lines = [
        f"active_search: {target_text!r} not in memory. "
        f"Candidate places to search (bounded to {len(candidates)}, highest priority first):"
    ]
    lines.extend(f"- {c.reason} [place {c.place_node_id}]" for c in candidates)
    return "\n".join(lines)


class ObjectQueryStep(BaseModel):
    """The bounded recovery decision for a failed object query.

    Attributes:
        rung: ``"recover"`` while the task's failure budget remains, else ``"blocked"``.
        label: The object the goal names.
        reason: The tracker's last refusal reason.
        reflection: Bounded recovery instructions for the reasoner's context.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    rung: Literal["recover", "blocked"]
    label: str
    reason: str
    reflection: str


def object_query_step(
    evidence: ObjectQueryEvidence,
    *,
    failures: int | None,
    max_attempts: int = DEFAULT_MAX_ATTEMPTS,
) -> ObjectQueryStep:
    """Map tracker refusal evidence onto bounded task recovery or a stopped state.

    The recovery budget is the task's persisted *failed* dispatch count (``failures``,
    counting the goal this query fails): earlier dispatches that succeeded, an approach
    drive or a look-at, spend none of it (#562). A spent budget stops the task: the
    reasoner abandons it and the mission moves on to its next task. An absent mission
    blocks automatic dispatch until a new operator goal. While
    recovery remains, re-observe and re-ground the named object and workspace before
    another manipulation attempt; query resolution by itself does not authorize contact.

    Example:
        >>> from openral_core import ObjectRole
        >>> ev = ObjectQueryEvidence(
        ...     escalation="exhausted",
        ...     goal_id="grasp:obj:orange@1",
        ...     query_id="0",
        ...     label="orange",
        ...     role=ObjectRole.TARGET,
        ...     waited_s=60.0,
        ...     attempts=9,
        ... )
        >>> object_query_step(ev, failures=1).rung
        'recover'
        >>> object_query_step(ev, failures=3).rung
        'blocked'
    """
    observed = (
        "; ".join(
            f"{item.camera}@{item.stamp_ns}:{item.reason}" for item in evidence.observations[-8:]
        )
        or "none recorded"
    )
    workspace = ""
    if evidence.workspace is not None:
        workspace = (
            f" Workspace {evidence.workspace.frame_id} bounds "
            f"{evidence.workspace.pose.xyz} ± {evidence.workspace.half_extents}."
        )
    spent = "unknown" if failures is None else str(failures)
    budget = f"{spent}/{max_attempts} failed dispatches"
    recover = failures is not None and failures < max_attempts
    visibility_unknown = evidence.reason in {
        "no_camera_pose",
        "no_robot_mask",
        "no_usable_observation",
    }
    observation_context = (
        " No usable observation was available; visibility is unknown and absence is unverified."
        if visibility_unknown
        else ""
    )
    if recover:
        rung: Literal["recover", "blocked"] = "recover"
        ending = (
            f"Recovery budget is {budget}. Re-observe and re-ground the object and "
            "workspace, then replan; do not manipulate until geometry and contact are validated."
        )
    else:
        rung = "blocked"
        ending = (
            f"Recovery budget is {budget}. Stop this task; automatic dispatch remains "
            "blocked until a new operator goal."
            if failures is None
            else f"Recovery budget is {budget}. Stop this task: at this budget it is abandoned "
            "and the mission moves on to its next task."
        )
    return ObjectQueryStep(
        rung=rung,
        label=evidence.label,
        reason=evidence.reason,
        reflection=(
            f"Object query for {evidence.label!r} failed ({evidence.reason})."
            f"{observation_context} "
            f"tracker escalation={evidence.escalation}, waited={evidence.waited_s:.1f}s, "
            f"tracker observations: {observed}.{workspace} {ending}"
        ),
    )


def object_query_matches_invocation(
    evidence: ObjectQueryEvidence,
    *,
    active_invocation_id: str | None,
) -> bool:
    """Accept only a failure carrying the exact action goal UUID in the live dispatch."""
    return bool(active_invocation_id and evidence.invocation_id == active_invocation_id)


def object_query_task_is_current(
    *,
    dispatch_task_id: str | None,
    dispatch_mission_generation: int | None,
    current_task_id: str | None,
    current_mission_generation: int,
) -> bool:
    """Task ids can repeat across prompts, so compare the mission generation too."""
    return (
        dispatch_task_id == current_task_id
        and dispatch_mission_generation == current_mission_generation
    )
