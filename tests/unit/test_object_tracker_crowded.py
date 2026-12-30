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
    RobotDescription,
    TrackedObject,
    TrackedObjectSet,
    TrackStatus,
)
from openral_core.perception_geometry import VoxelLattice
from openral_world_state.object_tracker import (
    CameraFrame,
    ObjectTracker,
    TrackerParams,
    TrackerRequest,
    TrackerResult,
)
from openral_world_state.object_tracker.prompt_turns import PromptTurns
from openral_world_state.object_tracker.session import TrackerSession

from tests.unit._tracker_scenes import (
    RES,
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

    ``unsegmentable``: cartons whose every request fails; ``hangs``: the one whose requests are
    never answered. ``jitter_px``: noise on every detector box. ``false_boxes``: extra boxes per
    search at new places on the bare table. ``fails_until_s``: the segmenter fails until then.
    ``hand_from_s``: a hand stands at the first carton from then on. ``wanted``: a goal scoped to
    that carton.
    """

    n: int
    unsegmentable: frozenset[int] = frozenset()
    hangs: int = 0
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

    def _answer(self, req: TrackerRequest, now_s: float) -> TrackerResult | None:
        res = answer(req, self.labels)
        if req.service == "segment_in_view":
            if now_s < self.fails_until_s:
                return TrackerResult(req.request_id, failure_reason="segmenter_unavailable")
            carton = 0 if res.mask is None else int(self.labels[res.mask][0])
            if carton == self.hangs != 0:
                return None
            if carton in self.unsegmentable:
                return TrackerResult(req.request_id, failure_reason="segment_prompt_unprojectable")
            if carton:
                self.sent[carton] += 1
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
                res = self._answer(out.requests[0], now_s)
                if res is None:
                    break
                results = [res]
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
    turns = PromptTurns(iou=0.3, pad_px=4.0, capacity=8, free_failures=2)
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


def test_boxes_that_always_fail_do_not_hold_the_turn() -> None:
    """Two cartons can never be segmented; the six behind them still are."""
    watch = _Watch(8, unsegmentable=frozenset({5, 6})).run(40.0)
    assert set(watch.sent) == {1, 2, 3, 4, 7, 8}


def test_the_memory_of_one_search_never_drops_anothers() -> None:
    """The limit is per query and camera."""
    turns = PromptTurns(iou=0.3, pad_px=4.0, capacity=2, free_failures=2)
    boxes = [(0.0, 0.0, 10.0, 10.0), (50.0, 0.0, 60.0, 10.0)]
    for n, camera in enumerate(("head", "wrist", "top"), start=1):
        assert turns.seen(("g", "q0"), camera, boxes, n) == [n, n]
    assert turns.seen(("g", "q0"), "head", boxes, 9) == [1, 1]
    assert len(turns) == 6


def test_every_camera_reaches_every_object_it_sees() -> None:
    """Two cameras take turns frame by frame; each alternates for itself."""
    watch = _Watch(6)
    searching = _query().model_copy(update={"count": "all", "min_instances": 9})
    watch.tr.open_query("g", "q0", searching, "obj:carton@0", stamp_ns=0)
    sent: dict[str, Counter[int]] = {"left": Counter(), "right": Counter()}
    for f in range(1, 601):
        now, camera = f * _NS // 10, ("left", "right")[(f // 10) % 2]
        robot = np.zeros(watch.depth.shape, np.uint8)
        frame = CameraFrame(camera, now, watch.depth, _RIG.k, _RIG.t, robot)
        out = watch.tr.feed(frame, grid=watch.grid, grid_stamp_ns=now, wall_s=f / 10)
        while out.requests:
            res = answer(out.requests[0], watch.labels)
            if res.mask is not None and out.requests[0].query_key is not None:
                sent[camera][int(watch.labels[res.mask][0])] += 1
            out = watch.tr.feed(
                frame, grid=watch.grid, grid_stamp_ns=now, wall_s=f / 10, results=[res]
            )
    assert set(sent["left"]) == set(sent["right"]) == set(range(1, 7))


def test_the_first_of_many_queries_is_not_kept_waiting() -> None:
    """Its search's boxes go before the other queries' first searches, or they expire unsent."""
    watch = _Watch(1)
    for i in range(1, 6):
        watch.tr.open_query("g", f"q{i}", _query(f"thing {i}"), "obj:thing@0", stamp_ns=0)
    watch.run(2.0)
    assert watch.resolved_s is not None and watch.resolved_s <= 1.0


def test_two_failed_requests_do_not_delay_a_pushed_objects_refit() -> None:
    watch = _Watch(4).run(8.0)
    track = watch.track(1)
    assert track is not None
    x, y, z, *rest = watch.cartons[0][1]
    watch.cartons[0] = ("box", (x, y - 0.07, z, *rest))
    watch.depth, watch.labels = render(watch.cartons, _RIG)
    watch.grid = grid_from_depth(watch.depth, _RIG)
    watch.fails_until_s = 9.0
    watch.run(11.5)
    moved = watch.track(1)
    assert moved is not None and moved.status is TrackStatus.CONFIRMED


def _full_table(n_confirmed: int) -> tuple[_Watch, VoxelLattice]:
    """32 rows: carton 1 with the oldest evidence, ``n_confirmed`` CONFIRMED in all."""
    watch = _Watch(1).run(3.0)
    _fill(watch.tr, TrackedObjectSet.MAX_OBJECTS)
    for i, t in enumerate(watch.tr.store.all()):
        status = TrackStatus.CONFIRMED if i < n_confirmed else TrackStatus.TENTATIVE
        stamps = {"last_fit_stamp_ns": i + 1, "last_confirmed_stamp_ns": i + 1}
        watch.tr.store.replace(t.model_copy(update={"status": status, **stamps}))
    return watch, watch.grid


def test_the_object_at_the_hand_is_never_displaced() -> None:
    watch, grid = _full_table(TrackedObjectSet.MAX_OBJECTS)
    assert watch.tr._make_room(grid, [watch.region(1, 0.03, (0.04, 0.04, 0.05))])
    assert watch.track(1) is not None
    assert watch.tr._make_room(grid, []), "without the hand it is the oldest"
    assert watch.track(1) is None


def test_a_querys_only_confirmed_object_is_never_displaced() -> None:
    watch, grid = _full_table(1)
    assert watch.tr._make_room(grid, [])
    assert watch.track(1) is not None


def test_a_refused_fit_displaces_nothing() -> None:
    """Room is made for a track that is minted, after every other refusal.

    A second tin is wanted and the only one known is 1 cm wide: a 4 cm "tin" is implausible.
    """
    watch, _ = _full_table(TrackedObjectSet.MAX_OBJECTS)
    last = watch.tr.store.all()[-1]
    small = last.box.model_copy(update={"half_extents": (0.005, 0.005, 0.01)})
    seen = {"last_fit_stamp_ns": 3 * _NS, "last_confirmed_stamp_ns": 3 * _NS}
    watch.tr.store.replace(last.model_copy(update={"label": "tin", "box": small, **seen}))
    before = {t.object_id for t in watch.tr.store.all()}
    two = _query("tin").model_copy(update={"count": "all", "min_instances": 2})
    watch.tr.open_query("goal", "q1", two, "obj:tin@0", stamp_ns=3 * _NS)
    step(watch.tr, _RIG, watch.cartons, stamp_ns=31 * _NS // 10, wall_s=9.0)
    assert watch.tr.refusal_counts[(f"tin@{_RIG.name}", "oversize_mint")] >= 1
    assert {t.object_id for t in watch.tr.store.all()} == before


def test_a_late_answer_leaves_no_memory_of_a_closed_goal() -> None:
    watch = _Watch(2)
    robot = np.zeros(watch.depth.shape, np.uint8)
    frame = CameraFrame(_RIG.name, _NS, watch.depth, _RIG.k, _RIG.t, robot)
    out = watch.tr.feed(frame, grid=watch.grid, grid_stamp_ns=_NS, wall_s=1.0)
    [req] = out.requests
    assert req.service == "locate_in_view" and req.query_key is not None
    watch.tr.close_goal(req.query_key[0])
    late = [answer(req, watch.labels)]
    watch.tr.feed(frame, grid=watch.grid, grid_stamp_ns=_NS, wall_s=1.1, results=late)
    assert len(watch.tr.turns) == 0


def test_a_request_that_never_answers_was_a_turn_too() -> None:
    """Each one blocks the slot for the whole budget, so the others need every turn left."""
    watch = _Watch(6, hangs=5).run(75.0)
    assert set(watch.sent) == {1, 2, 3, 4, 6}


def test_an_approached_object_is_displaced_last() -> None:
    """The hand is 12 cm above carton 1, whose evidence is the oldest."""
    watch, grid = _full_table(TrackedObjectSet.MAX_OBJECTS)
    for _ in range(20):
        assert watch.tr._make_room(grid, [watch.region(1, 0.12, (0.02, 0.02, 0.02))])
    assert watch.track(1) is not None


def test_what_no_goal_asks_for_is_displaced_first() -> None:
    """The deploy's own standing query, as the session opens it, is no goal's ask."""
    watch, grid = _full_table(TrackedObjectSet.MAX_OBJECTS)
    droid = RobotDescription.from_yaml("robots/droid_franka_robotiq/robot.yaml")
    session = TrackerSession(
        droid, cell_m=RES, grounding_wait_s=3.0, params=TrackerParams(), require_hands=True
    )
    session.open_standing_queries([_query("tin")])
    session.on_grid(watch.grid, 3 * _NS)
    [standing] = session.tracker.queries.queries
    watch.tr.close_goal("deploy")
    watch.tr.open_query(standing.goal_id, "q0", _query("tin"), "deploy@0", stamp_ns=3 * _NS)
    watch.tr.open_query("grasp:carton@0", "q0", _query(), "carton@0", stamp_ns=3 * _NS)
    tins = [t.model_copy(update={"label": "tin"}) for t in watch.tr.store.all()[-2:]]
    for tin in tins:
        watch.tr.store.replace(tin)
    assert watch.tr._make_room(grid, [])
    assert watch.tr.store.get(tins[0].object_id) is None


def test_a_candidate_in_another_goals_region_keeps_its_row() -> None:
    watch, grid = _full_table(TrackedObjectSet.MAX_OBJECTS)
    tin = watch.tr.store.all()[-1].model_copy(
        update={"label": "tin", "status": TrackStatus.TENTATIVE}
    )
    watch.tr.store.replace(tin)
    region = tin.box.model_copy(update={"half_extents": (0.1, 0.1, 0.1)})
    watch.tr.open_query("goal", "q1", _query("tin"), "obj:tin@0", stamp_ns=3 * _NS)
    watch.tr.open_query("place", "q0", _query("tin"), "obj:tin@1", stamp_ns=3 * _NS, within=region)
    req = TrackerRequest(
        "segment_in_view", _RIG.name, 3 * _NS, 1, 0, "tin", query_key=("goal", "q1")
    )
    assert watch.tr._room_for(req, tin.box, grid, [])
    assert watch.tr.store.get(tin.object_id) is not None


def test_unconfirmed_candidates_cost_a_full_table_one_row() -> None:
    """One tin wanted, one minted and not confirmed yet: the next tin takes that tin's row."""
    watch, grid = _full_table(TrackedObjectSet.MAX_OBJECTS)
    cartons = {t.object_id for t in watch.tr.store.all()[:-1]}
    tin = watch.tr.store.all()[-1].model_copy(
        update={"label": "tin", "status": TrackStatus.TENTATIVE}
    )
    watch.tr.store.replace(tin)
    watch.tr.open_query("goal", "q1", _query("tin"), "obj:tin@0", stamp_ns=3 * _NS)
    req = TrackerRequest(
        "segment_in_view", _RIG.name, 3 * _NS, 1, 0, "tin", query_key=("goal", "q1")
    )
    assert watch.tr._room_for(req, tin.box, grid, [])
    assert {t.object_id for t in watch.tr.store.all()} == cartons
    # With no tin of its own to give up, the query takes a surplus carton's row.
    assert watch.tr._room_for(req, tin.box, grid, [])
    assert len(watch.tr.store.all()) == len(cartons) - 1


def test_an_object_that_keeps_moving_is_refitted_every_time() -> None:
    """Pushed 5 cm/s for 2.5 s with no hand at it: each refit the map confirms earns the next."""
    watch = _Watch(4).run(8.0)
    x, y, z, *rest = watch.cartons[0][1]
    for k in range(1, 26):
        watch.cartons[0] = ("box", (x, y - 0.005 * k, z, *rest))
        watch.depth, watch.labels = render(watch.cartons, _RIG)
        watch.grid = grid_from_depth(watch.depth, _RIG)
        watch.run(8.0 + k / 10)
        track = watch.track(1)
        if track is not None and not watch.tr._disagree.get(track.object_id):
            assert track.object_id not in watch.tr._urgent_ns, "confirmed: urgent again"
    watch.run(11.3)
    moved = watch.track(1)
    assert moved is not None and moved.status is TrackStatus.CONFIRMED
