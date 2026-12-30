"""Standing queries: grounding never takes a first-frame snapshot (issue #418, Addendum G).

Each ``ObjectQuery`` of a goal lives as long as the goal, keyed ``(goal_id, query_id)``,
with its own ``ObjectQueryStatus``:

* ``UNRESOLVED`` — no track matches yet;
* ``RESOLVING`` — ≥ 1 TENTATIVE match, none counted yet (a RELEASED one counts for
  nothing: it is retired, and the object is found afresh);
* ``RESOLVED`` — ≥ ``min_instances`` CONFIRMED / OCCLUDED / BOUND matches. When every one
  is lost again the query goes back to ``UNRESOLVED`` and its search timer restarts;
* ``EXHAUSTED`` — the search budget is spent; terminal for the goal.

A track matches a query by label and role. A query that stays unresolved for
``search_start_s`` of **source** time emits one ``QueryEscalation("unresolved")`` — the data
the reasoner turns into ``ObjectQueryUnresolved`` and the ``find-object`` playbook. It is
emitted, never executed here. After ``search_max_s`` the query is ``EXHAUSTED`` and a
``QueryEscalation("exhausted")`` hands the goal to the replanning ladder (#353). The last
LOST match's box rides along as ``last_seen``: a search prior, never kernel geometry.

``due`` is the passive-search order (G.2): every query not yet resolved, least recently
served first (fair: no query is starved by another, nor by the hand), then resolved
``count: "all"`` queries (they keep detecting more instances) and every other resolved query
whose last locate is ``continuous_s`` of source time old: detection runs
for the whole goal, so an object that only becomes visible later (one the arm hid at goal
start) is still picked up, at a modest rate.

Queries that ask the locator the same question (``StandingQuery.same_search``: a deploy's
standing query and the goal's copy of it) are ``twins``: one request serves them all
(openral-pro#130). Each keeps its own status, timers and scope; only the search is shared.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
import structlog
from openral_core import (
    ObjectQuery,
    ObjectQueryObservation,
    ObjectQueryStatus,
    ObjectRole,
    PlaceRegion,
    TrackedObject,
    TrackStatus,
)
from openral_core.geometry import homogeneous_from_quat_xyz

__all__ = ["QueryBook", "QueryEscalation", "StandingQuery", "centre_within", "in_scope"]

log = structlog.get_logger(__name__)

_NS = 1_000_000_000
_SIGNS = np.array([[i, j, k] for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)], float)
#: The kind (a goal id is ``kind:declaration``) of the deploy's standing queries; any other goal
#: is a live grasp or place.
DEPLOY_GOAL = "deploy"
COUNTED = frozenset({TrackStatus.CONFIRMED, TrackStatus.OCCLUDED, TrackStatus.BOUND})
_PENDING = frozenset({TrackStatus.TENTATIVE})


@dataclass
class StandingQuery:
    """One goal's query, as the tracker holds it.

    Attributes:
        goal_id: The goal the query lives for.
        query_id: Its key within the goal.
        query: The prompt's query.
        declaration_key: ``"<target_id>@<stamp_ns>"`` minted tracks carry.
        status: Query status.
        since_ns: Source time the current search started (goal start or last loss).
        last_served_ns: Source time a detection was last spent on it.
        escalated: The ``unresolved`` escalation was emitted for this search.
        prior: Where a released match was let go (its last box), retired with it; the
            search's seed in place of ``query.seed`` until every raised top in it was tried.
        within: The grasp declaration's ``search_box`` (grid frame) for a TARGET query of
            its goal: only a track whose box centre lies in it is an instance, so a
            same-label object elsewhere (a carton on the shelf while the declared one is in
            the tote) neither resolves the query nor ends its search. A seeded TARGET query
            (a recalled memory node, #631) is scoped by its seed instead, re-expressed in the
            grid frame on every grid (``TrackerSession._rescope``). ``None``: label and role.
            A BOUND or RELEASED track is exempt (``in_scope``): the box says where the
            object was to be grasped, not where the hand carries or lets it go.
    """

    goal_id: str
    query_id: str
    query: ObjectQuery
    declaration_key: str
    status: ObjectQueryStatus
    since_ns: int
    last_served_ns: int = -1
    escalated: bool = False
    invocation_id: str = ""
    observations: list[ObjectQueryObservation] = field(default_factory=list)
    prior: PlaceRegion | None = None
    within: PlaceRegion | None = None

    @property
    def key(self) -> tuple[str, str]:
        """``(goal_id, query_id)``."""
        return self.goal_id, self.query_id

    def matches(self, track: TrackedObject) -> bool:
        """Whether ``track`` is an instance of this query (label, role, and ``within``)."""
        return (
            track.label == self.query.label
            and track.role is self.query.role
            and in_scope(track, self.within)
        )

    def search_box(self, frame_id: str) -> PlaceRegion | None:
        """Where to look first, in the grid frame ``frame_id``; ``None``: everywhere.

        The spot a released match was let go (``prior``), else the query's ``seed``. A seed in
        a fixed frame (a recalled memory node in ``map``, #631) is searched where the session
        re-expressed it (``within``), else not at all: an off-frame box would crop nothing and
        lose the workspace crop. An unresolved scope is logged once by the session
        (``object_tracker.goal_scope resolved=False``).
        """
        box = self.prior if self.prior is not None else self.query.seed
        if box is not None and box.frame_id != frame_id:
            box = self.within
        return box if box is not None and box.frame_id == frame_id else None

    def same_search(self, other: StandingQuery, frame_id: str) -> bool:
        """Whether one detection answers both: same label, role, prompt words and search box.

        ``count``, ``min_instances``, ``hand``, ``within`` and the goal only decide what the
        found tracks mean to each query.
        """
        a, b = self.query, other.query
        return (
            (a.label, a.role, a.synonyms) == (b.label, b.role, b.synonyms)
            and (self.prior is None) == (other.prior is None)
            and self.search_box(frame_id) == other.search_box(frame_id)
        )


def in_scope(track: TrackedObject, within: PlaceRegion | None) -> bool:
    """Whether ``track`` passes a goal's ``within`` gate (``StandingQuery.within``).

    A BOUND or RELEASED track always does: once grasped, the declared search box no longer
    locates it (a lifted carton leaves the tote's box; gating it there would unresolve the
    query mid-carry and leave its release unrecorded).
    """
    return (
        within is None
        or track.status in (TrackStatus.BOUND, TrackStatus.RELEASED)
        or centre_within(track.box, within)
    )


def centre_within(box: PlaceRegion, region: PlaceRegion) -> bool:
    """Whether ``box``'s centre lies in the oriented ``region`` (same frame; else ``False``).

    Example:
        >>> from openral_core import Pose6D
        >>> def at(x: float, h: float) -> PlaceRegion:
        ...     p = Pose6D(xyz=(x, 0.0, 0.0), quat_xyzw=(0, 0, 0, 1), frame_id="b")
        ...     return PlaceRegion(frame_id="b", pose=p, half_extents=(h, h, h))
        >>> centre_within(at(0.05, 0.02), at(0.0, 0.1)), centre_within(at(0.3, 0.02), at(0.0, 0.1))
        (True, False)
    """
    if box.frame_id != region.frame_id:
        return False
    t = homogeneous_from_quat_xyz(region.pose.xyz, region.pose.quat_xyzw)
    local = t[:3, :3].T @ (np.asarray(box.pose.xyz, dtype=np.float64) - t[:3, 3])
    return bool(np.all(np.abs(local) <= np.asarray(region.half_extents, dtype=np.float64)))


@dataclass(frozen=True)
class QueryEscalation:
    """Active-search data for the reasoner (G.3), never acted on by the tracker.

    Attributes:
        kind: ``"unresolved"`` (start ``find-object``) or ``"exhausted"`` (budget spent).
        goal_id: The goal.
        query_id: The query.
        label: Its label.
        last_seen: The last lost match's box, a search prior; ``None`` if never seen.
        stamp_ns: Source time of the escalation.
    """

    kind: Literal["unresolved", "exhausted"]
    goal_id: str
    query_id: str
    label: str
    last_seen: PlaceRegion | None
    stamp_ns: int


class QueryBook:
    """The standing queries of every live goal.

    Args:
        search_start_s: Unresolved source time before active search is requested.
        search_max_s: Unresolved source time before the query is ``EXHAUSTED``.
        continuous_s: Source seconds between locates of a RESOLVED query. *Calibration point.*

    Example:
        >>> from openral_core import ObjectRole
        >>> book = QueryBook(search_start_s=5.0, search_max_s=60.0)
        >>> q = ObjectQuery(label="orange", count="all", role=ObjectRole.TARGET)
        >>> book.open("g1", "q0", q, "obj:orange@0", stamp_ns=0)
        >>> [e.kind for e in book.update([], now_ns=6 * 10**9)]
        ['unresolved']
        >>> [e.kind for e in book.update([], now_ns=61 * 10**9)], book.get("g1", "q0").status.value
        (['exhausted'], 'exhausted')
    """

    def __init__(
        self, *, search_start_s: float, search_max_s: float, continuous_s: float = 2.0
    ) -> None:
        """Start with no queries."""
        self._start_ns = int(search_start_s * _NS)
        self._max_ns = int(search_max_s * _NS)
        self._continuous_ns = int(continuous_s * _NS)
        self._queries: dict[tuple[str, str], StandingQuery] = {}

    @property
    def queries(self) -> list[StandingQuery]:
        """Every standing query."""
        return list(self._queries.values())

    def get(self, goal_id: str, query_id: str) -> StandingQuery | None:
        """The query ``(goal_id, query_id)``, or ``None``."""
        return self._queries.get((goal_id, query_id))

    def twins(self, query: StandingQuery, frame_id: str) -> list[StandingQuery]:
        """``query`` and every live query one search serves with it, first opened first.

        An ``EXHAUSTED`` query is done searching and is nobody's twin.
        """
        return [
            q
            for q in self._queries.values()
            if q is query
            or (q.status is not ObjectQueryStatus.EXHAUSTED and q.same_search(query, frame_id))
        ]

    def record_observation(
        self, goal_id: str, query_id: str, observation: ObjectQueryObservation
    ) -> None:
        """Keep only the last eight refused observations for a standing query."""
        query = self.get(goal_id, query_id)
        if query is None:
            return
        query.observations.append(observation)
        del query.observations[:-8]

    def open(
        self,
        goal_id: str,
        query_id: str,
        query: ObjectQuery,
        declaration_key: str,
        *,
        stamp_ns: int,
        invocation_id: str = "",
        within: PlaceRegion | None = None,
    ) -> None:
        """Start a standing query at goal dispatch (source time ``stamp_ns``)."""
        self._queries[(goal_id, query_id)] = StandingQuery(
            goal_id,
            query_id,
            query,
            declaration_key,
            ObjectQueryStatus.UNRESOLVED,
            stamp_ns,
            invocation_id=invocation_id,
            within=within,
        )
        log.info("object_tracker.query_open", goal_id=goal_id, query_id=query_id, label=query.label)

    def close_goal(self, goal_id: str) -> None:
        """Drop every query of ``goal_id`` (success, cancel or the terminal rung)."""
        for key in [k for k in self._queries if k[0] == goal_id]:
            del self._queries[key]

    def ready(self, goal_id: str) -> bool:
        """``grounding_ready``: every query of the goal is ``RESOLVED``."""
        mine = [q for q in self._queries.values() if q.goal_id == goal_id]
        return bool(mine) and all(q.status is ObjectQueryStatus.RESOLVED for q in mine)

    def update(
        self,
        tracks: Sequence[TrackedObject],
        *,
        now_ns: int,
        blocked_ids: frozenset[str] = frozenset(),
    ) -> list[QueryEscalation]:
        """Re-derive every query's status from the tracks; return new escalations."""
        out: list[QueryEscalation] = []
        for q in self._queries.values():
            if q.status is ObjectQueryStatus.EXHAUSTED:
                continue
            mine = [t for t in tracks if q.matches(t)]
            blocked = any(t.object_id in blocked_ids for t in mine)
            eligible = [] if blocked else mine
            counted = sum(t.status in COUNTED for t in eligible)
            if counted >= q.query.min_instances:
                status = ObjectQueryStatus.RESOLVED
            elif any(t.status in _PENDING for t in eligible):
                status = ObjectQueryStatus.RESOLVING
            else:
                status = ObjectQueryStatus.UNRESOLVED
            if q.status is ObjectQueryStatus.RESOLVED and status is not q.status:
                q.since_ns, q.escalated = now_ns, False  # lost again: the search restarts
            if status is not q.status:
                log.info("object_tracker.query", key=q.key, status=status.value)
                q.status = status
            if status is ObjectQueryStatus.RESOLVED or q.query.role is ObjectRole.CONTEXT:
                continue  # a neighbour never found is no reason to search or hand off
            lost = [t for t in mine if t.status is TrackStatus.LOST]
            last = max(lost, key=lambda t: t.last_fit_stamp_ns).box if lost else None
            waited = now_ns - q.since_ns
            if blocked and not q.escalated:
                q.escalated = True
                out.append(QueryEscalation("unresolved", *q.key, q.query.label, last, now_ns))
            elif waited >= self._max_ns:
                q.status = ObjectQueryStatus.EXHAUSTED
                out.append(QueryEscalation("exhausted", *q.key, q.query.label, last, now_ns))
            elif waited >= self._start_ns and not q.escalated:
                q.escalated = True
                out.append(QueryEscalation("unresolved", *q.key, q.query.label, last, now_ns))
        for e in out:
            log.info("object_tracker.escalation", kind=e.kind, goal_id=e.goal_id, label=e.label)
        return out

    def note_released(self, track: TrackedObject) -> None:
        """Seed every query ``track`` matches with where it was let go: retired, found afresh.

        The prior is the gravity-aligned column over the released box's footprint, from its
        measured support up to its top: a raised top needs the support in the column (Spark
        R268, 2026-10-23: the bare in-hand box held no support, and the prior was spent
        without one prompt).
        """
        box = track.box
        corners = (
            homogeneous_from_quat_xyz(box.pose.xyz, box.pose.quat_xyzw)
            @ np.c_[_SIGNS * np.asarray(box.half_extents), np.ones(8)].T
        )[:3]
        lo, hi = corners.min(axis=1), corners.max(axis=1)
        lo[2] = min(lo[2], track.support_z)
        column = box.model_copy(
            update={
                "half_extents": tuple(float(h) for h in 0.5 * (hi - lo)),
                "pose": box.pose.model_copy(
                    update={
                        "xyz": tuple(float(c) for c in 0.5 * (hi + lo)),
                        "quat_xyzw": (0.0, 0.0, 0.0, 1.0),
                    }
                ),
            }
        )
        for q in self._queries.values():
            if q.matches(track):
                q.prior = column
                log.info("object_tracker.query_prior", key=q.key, object_id=track.object_id)

    def due(self, *, now_ns: int) -> list[StandingQuery]:
        """Queries owed a detection at source time ``now_ns``, in fair order (module docstring)."""
        open_ = [
            q
            for q in self._queries.values()
            if q.status in (ObjectQueryStatus.UNRESOLVED, ObjectQueryStatus.RESOLVING)
        ]
        more = [
            q
            for q in self._queries.values()
            if q.status is ObjectQueryStatus.RESOLVED
            and (q.query.count == "all" or now_ns - q.last_served_ns >= self._continuous_ns)
        ]
        return sorted(open_, key=lambda q: q.last_served_ns) + sorted(
            more, key=lambda q: q.last_served_ns
        )
