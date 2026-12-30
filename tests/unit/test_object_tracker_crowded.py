"""More objects in view than the tracker can serve at once (openral-pro#130).

Rendered cartons on the DROID table (``_tracker_scenes``), the real tracker and scheduler, and
a detector that returns its boxes in the same order every search, as a real one nearly does.
The wall clock runs at source speed, so only ``segment_hz`` requests go out per second.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field, replace

import numpy as np
import pytest
from openral_core import (
    ObjectQuery,
    ObjectQueryStatus,
    ObjectRole,
    PlaceRegion,
    Pose6D,
    TrackedObject,
    TrackedObjectSet,
    TrackStatus,
)
from openral_world_state.object_tracker import (
    CameraFrame,
    ObjectTracker,
    TrackerRequest,
    TrackerResult,
)
from openral_world_state.object_tracker.prompt_turns import PromptTurns

from tests.unit._tracker_scenes import (
    Solid,
    answer,
    box,
    droid_exterior,
    grid_from_depth,
    render,
    step,
)

_RIG = droid_exterior(0.5)
_NS = 1_000_000_000


def _query(label: str = "carton") -> ObjectQuery:
    return ObjectQuery(label=label, count="one", role=ObjectRole.TARGET)


def _cartons(n: int) -> list[Solid]:
    """``n`` 4 x 4 x 5 cm cartons in rows of four, 10 cm apart, all in the camera's view."""
    x, y = _RIG.centre_xy
    return [
        box(
            (x - 0.12 + 0.10 * (i % 4), y - 0.05 + 0.10 * (i // 4), _RIG.support_z + 0.025),
            (0.02, 0.02, 0.025),
            0.0,
        )
        for i in range(n)
    ]


def _fill(tr: ObjectTracker, rows: int) -> None:
    """Grow the table to ``rows`` live tracks: copies of its first, a metre and more away."""
    first = tr.store.all()[0]
    fields = {
        k: getattr(first, k)
        for k in type(first).model_fields
        if k not in ("object_id", "epoch", "status")
    }
    while len(tr.store.all()) < rows:
        x = 1.0 + 0.2 * len(tr.store.all())
        pose = Pose6D(xyz=(x, 1.0, 0.1), quat_xyzw=(0, 0, 0, 1), frame_id=_RIG.frame)
        fields["box"] = PlaceRegion(
            frame_id=_RIG.frame, pose=pose, half_extents=(0.02, 0.02, 0.025)
        )
        fields["tight"] = ()
        tr.store.mint(**fields)


def test_a_full_track_table_refuses_a_new_object_and_keeps_running() -> None:
    """A 33rd live object is a counted refusal, never an exception in the camera callback; a
    LOST row makes way for it."""
    tr = ObjectTracker(_RIG.frame)
    needs_all = _query().model_copy(
        update={"count": "all", "min_instances": TrackedObjectSet.MAX_OBJECTS}
    )
    tr.open_query("g", "q0", needs_all, "obj:carton@0", stamp_ns=0)
    _, wall = step(tr, _RIG, _cartons(1), stamp_ns=0, wall_s=0.0)
    _fill(tr, TrackedObjectSet.MAX_OBJECTS)
    assert tr.store.free == 0

    tr.open_query("g", "q1", _query("tin"), "obj:tin@0", stamp_ns=0)
    out, wall = step(tr, _RIG, _cartons(1), stamp_ns=_NS // 10, wall_s=wall + 1.0)
    assert len(out.tracked.objects) == TrackedObjectSet.MAX_OBJECTS
    assert tr.refusal_counts[(f"tin@{_RIG.name}", "track_table_full")] >= 1

    last = tr.store.all()[-1]
    tr.store.replace(last.model_copy(update={"status": TrackStatus.LOST}))
    assert tr.store.free == 1
    out, _ = step(tr, _RIG, _cartons(1), stamp_ns=2 * _NS // 10, wall_s=wall + 1.0)
    assert "tin" in {t.label for t in out.tracked.objects}


def test_a_goal_still_missing_its_object_displaces_clutter_from_a_full_table() -> None:
    """All 32 rows hold a class the deploy already found. A goal for another class, and one for
    the same class in its own ``within`` (served by the deploy's request: a twin), both get
    their object; more clutter does not get a row."""
    cartons = _cartons(4)
    tr = ObjectTracker(_RIG.frame)
    tr.open_query("deploy", "q0", _query(), "obj:carton@0", stamp_ns=0)
    _, wall = step(tr, _RIG, cartons[:1], stamp_ns=0, wall_s=0.0)
    _fill(tr, TrackedObjectSet.MAX_OBJECTS)

    x, y, z = cartons[3][1][:3]
    pose = Pose6D(xyz=(x, y, z), quat_xyzw=(0, 0, 0, 1), frame_id=_RIG.frame)
    within = PlaceRegion(frame_id=_RIG.frame, pose=pose, half_extents=(0.04, 0.04, 0.06))
    tr.open_query("goal", "q0", _query(), "obj:carton@1", stamp_ns=3 * _NS, within=within)
    out, wall = step(tr, _RIG, cartons, stamp_ns=3 * _NS, wall_s=wall + 1.0)
    assert _status(tr, "goal", "q0") is ObjectQueryStatus.RESOLVED
    assert len(out.tracked.objects) == TrackedObjectSet.MAX_OBJECTS
    assert tr.refusal_counts[(f"carton@{_RIG.name}", "track_table_full")] >= 1, "more clutter"

    tr.open_query("goal", "q1", _query("tin"), "obj:tin@0", stamp_ns=31 * _NS // 10)
    step(tr, _RIG, cartons, stamp_ns=31 * _NS // 10, wall_s=wall + 1.0)
    assert "tin" in {t.label for t in tr.store.all()}
    assert _status(tr, "goal", "q0") is ObjectQueryStatus.RESOLVED, "its only match stayed"


def test_a_table_every_query_needs_refuses_and_drops_nothing() -> None:
    """A row a query needs, or one that is held, never makes way."""
    tr = ObjectTracker(_RIG.frame)
    needs_all = _query().model_copy(
        update={"count": "all", "min_instances": TrackedObjectSet.MAX_OBJECTS}
    )
    tr.open_query("deploy", "q0", needs_all, "obj:carton@0", stamp_ns=0)
    _, wall = step(tr, _RIG, _cartons(1), stamp_ns=0, wall_s=0.0)
    _fill(tr, TrackedObjectSet.MAX_OBJECTS)
    before = {t.object_id for t in tr.store.all()}
    tr.open_query("goal", "q0", _query("tin"), "obj:tin@0", stamp_ns=_NS // 10)
    step(tr, _RIG, _cartons(1), stamp_ns=_NS // 10, wall_s=wall + 1.0)
    assert {t.object_id for t in tr.store.all()} == before
    assert tr.refusal_counts[(f"tin@{_RIG.name}", "track_table_full")] >= 1

    tr.close_goal("deploy")
    tr.held_ids = frozenset(before)
    step(tr, _RIG, _cartons(1), stamp_ns=2 * _NS // 10, wall_s=wall + 9.0)
    assert {t.object_id for t in tr.store.all()} == before


def _status(tr: ObjectTracker, goal: str, query: str) -> ObjectQueryStatus:
    q = tr.queries.get(goal, query)
    assert q is not None
    return q.status


@dataclass
class _Watch:
    """The tracker watching ``n`` still cartons at 10 fps, wall clock at source speed.

    ``jitter_px``: noise on every detector box. ``false_boxes``: extra boxes per search at new
    places on the bare table. ``fails_until_s``: the segmenter fails until then. ``hand_from_s``:
    a hand stands at the first carton from then on. ``wanted``: a goal scoped to that carton.
    """

    n: int
    jitter_px: float = 0.0
    false_boxes: int = 0
    fails_until_s: float = 0.0
    hand_from_s: float = float("inf")
    wanted: int | None = None
    sent: Counter[int] = field(default_factory=Counter)
    ages: list[float] = field(default_factory=list)
    resolved_s: float | None = None

    def __post_init__(self) -> None:
        self.cartons = _cartons(self.n)
        self.depth, self.labels = render(self.cartons, _RIG)
        seen = [int((self.labels == i).sum()) for i in range(1, self.n + 1)]
        assert min(seen) >= 10, "every carton is in view"
        self.grid = grid_from_depth(self.depth, _RIG)
        self.rng = np.random.default_rng(0)
        self.tr = ObjectTracker(_RIG.frame)
        within = None if self.wanted is None else self.region(self.wanted, 0.0, (0.04, 0.04, 0.06))
        self.tr.open_query("g", "q0", _query(), "obj:carton@0", stamp_ns=0, within=within)
        self.f = 0

    def region(self, i: int, up: float, half: tuple[float, float, float]) -> PlaceRegion:
        x, y, z = self.cartons[i - 1][1][:3]
        pose = Pose6D(xyz=(x, y, z + up), quat_xyzw=(0, 0, 0, 1), frame_id=_RIG.frame)
        return PlaceRegion(frame_id=_RIG.frame, pose=pose, half_extents=half)

    def track(self, i: int) -> TrackedObject | None:
        x, y = self.cartons[i - 1][1][:2]
        near = (t for t in self.tr.store.all() if _gap(t, x, y) < 0.03)
        return next(near, None)

    def _answer(self, req: TrackerRequest, now_s: float) -> TrackerResult:
        res = answer(req, self.labels)
        if req.service == "segment_in_view":
            if now_s < self.fails_until_s:
                return TrackerResult(req.request_id, failure_reason="segmenter_unavailable")
            if res.mask is not None:
                self.sent[int(self.labels[res.mask][0])] += 1
            return res
        boxes = [
            tuple((np.asarray(b) + self.rng.normal(0.0, self.jitter_px, 4)).tolist())
            for b in res.boxes_xyxy
        ]
        for _ in range(self.false_boxes):
            u, v = self.rng.uniform((0, 0), (_RIG.k.width - 10, _RIG.k.height - 10)).tolist()
            boxes.append((u, v, u + 9.0, v + 9.0))
        return replace(res, boxes_xyxy=tuple(boxes))

    def run(self, until_s: float) -> _Watch:
        while self.f < round(until_s * 10):
            self.f += 1
            now, now_s = self.f * _NS // 10, self.f / 10
            robot = np.zeros(self.depth.shape, np.uint8)
            frame = CameraFrame(_RIG.name, now, self.depth, _RIG.k, _RIG.t, robot)
            hand = [self.region(1, 0.03, (0.04, 0.04, 0.05))] if now_s >= self.hand_from_s else []
            results: list[TrackerResult] = []
            while True:
                out = self.tr.feed(
                    frame, grid=self.grid, grid_stamp_ns=now, wall_s=now_s,
                    results=results, hand_spaces=hand,
                )  # fmt: skip
                if not out.requests:
                    break
                results = [self._answer(out.requests[0], now_s)]
            first = self.track(1)
            self.ages.append(
                float("inf") if first is None else (now - first.last_fit_stamp_ns) / _NS
            )
            if self.resolved_s is None and _status(self.tr, "g", "q0") is _RESOLVED:
                self.resolved_s = now_s
        return self


_RESOLVED = ObjectQueryStatus.RESOLVED


def _gap(t: TrackedObject, x: float, y: float) -> float:
    return float(np.hypot(t.box.pose.xyz[0] - x, t.box.pose.xyz[1] - y))


@pytest.mark.parametrize(("n", "jitter_px"), [(8, 0.0), (8, 3.0)], ids=["steady", "jittery"])
def test_every_object_in_a_crowded_view_gets_its_turn(n: int, jitter_px: float) -> None:
    """Every search began again with the detector's first few boxes and the rest expired
    unsent: all but four were never segmented, however long the tracker looked."""
    watch = _Watch(n, jitter_px=jitter_px).run(22.0)
    assert set(watch.sent) == set(range(1, n + 1))


def test_an_object_past_the_grids_edge_does_not_take_every_request() -> None:
    """The map can never confirm it, so it was refuted, refitted and refuted again at a
    priority above every refresh, and the object at the hand went stale."""
    watch = _Watch(4, hand_from_s=16.0)
    x, y = watch.cartons[3][1][:2]
    grid = watch.grid
    ijk = np.indices(grid.size[::-1])[::-1].reshape(3, -1).T
    centres = np.asarray(grid.origin) + (ijk + 0.5) * grid.resolution
    off = np.hypot(centres[:, 0] - x, centres[:, 1] - y) < 0.05
    occupied = np.array(grid.occupancy, copy=True)
    occupied[off] = 0  # carton 4: seen by the camera, never in the map
    watch.grid = replace(grid, occupancy=occupied)
    watch.run(16.0)
    assert min(watch.sent[i] for i in (1, 2, 3)) >= 3
    assert watch.sent[4] >= 1
    watch.run(21.0)
    assert max(watch.ages[170:]) <= 1.0


@pytest.mark.parametrize("arrives_s", [8.0, 10.3])
def test_the_object_at_the_hand_is_refitted_before_the_crowd(arrives_s: float) -> None:
    """Also when the hand arrives in the middle of a search, and once it hides the object from
    the map: the grasp binder needs a fit younger than ``max_age_s`` (2 s)."""
    watch = _Watch(12, hand_from_s=arrives_s).run(arrives_s + 4.0)
    assert max(watch.ages[round(arrives_s * 10) + 5 :]) <= 1.5


def test_new_false_boxes_never_overtake_an_object_that_waits() -> None:
    """The segmenter fails for 3 s while every search adds eight false boxes at new places."""
    watch = _Watch(1, false_boxes=8, fails_until_s=3.0).run(8.0)
    assert watch.resolved_s is not None and watch.resolved_s <= 5.0


def test_a_failed_request_is_not_a_turn() -> None:
    watch = _Watch(12, wanted=1, fails_until_s=0.4).run(6.0)
    assert watch.resolved_s is not None and watch.resolved_s <= 5.0


def test_a_lost_object_is_found_again_soon() -> None:
    """Its box was segmented a moment ago; it keeps its place in the detector's order."""
    watch = _Watch(12, wanted=1).run(4.0)
    track = watch.track(1)
    assert track is not None
    watch.tr.store.drop(track.object_id)
    watch.run(4.1)
    watch.resolved_s = None
    watch.run(9.0)
    assert watch.resolved_s is not None and watch.resolved_s <= 8.0


def test_two_overlapping_detections_keep_a_place_each() -> None:
    turns = PromptTurns(iou=0.3, pad_px=4.0, capacity=8)
    key, a, b = ("g", "q0"), (0.0, 0.0, 10.0, 10.0), (3.0, 0.0, 13.0, 10.0)
    assert turns.seen(key, "top", [a, b], 1) == [1, 1]
    turns.served(key, "top", a, 2)
    assert turns.seen(key, "top", [a, b], 3) == [2, 1]


def test_a_moved_station_and_a_closed_goal_forget_the_turns() -> None:
    """A turn is a place in one camera pose's image, for one goal's query."""
    tr = ObjectTracker(_RIG.frame)
    tr.open_query("g", "q0", _query(), "obj:carton@0", stamp_ns=0)
    _, wall = step(tr, _RIG, _cartons(2), stamp_ns=0, wall_s=0.0)
    assert len(tr.turns) == 2
    tr.drop_requests()
    assert len(tr.turns) == 0
    step(tr, _RIG, _cartons(2), stamp_ns=3 * _NS, wall_s=wall + 1.0)
    assert len(tr.turns) == 2
    tr.close_goal("g")
    assert len(tr.turns) == 0
