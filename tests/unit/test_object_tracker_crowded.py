"""More objects in view than the tracker can serve at once (openral-pro#130).

Rendered cartons on the DROID table (``_tracker_scenes``), the real tracker and scheduler, and
a detector that returns its boxes in the same order every search, as a real one nearly does.
The wall clock runs at source speed, so only ``segment_hz`` requests go out per second.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import replace

import numpy as np
import pytest
from openral_core import (
    GraspDeclaration,
    ObjectQuery,
    ObjectQueryStatus,
    ObjectRole,
    PlaceRegion,
    Pose6D,
    TrackedObjectSet,
    TrackStatus,
)
from openral_world_state.object_tracker import CameraFrame, ObjectTracker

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
    tr.open_query("g", "q0", _query(), "obj:carton@0", stamp_ns=0)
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


def test_more_of_a_found_class_leaves_room_for_the_next_goals_object() -> None:
    """Clutter of a class already found stops short of filling the table, so a query with
    nothing found yet can still track its object."""
    tr = ObjectTracker(_RIG.frame)
    tr.open_query("deploy", "q0", _query(), "obj:carton@0", stamp_ns=0)
    _, wall = step(tr, _RIG, _cartons(1), stamp_ns=0, wall_s=0.0)
    assert tr.queries.get("deploy", "q0").status is ObjectQueryStatus.RESOLVED  # type: ignore[union-attr]  # reason: just opened
    full = TrackedObjectSet.MAX_OBJECTS - GraspDeclaration.MAX_TARGET_QUERIES
    _fill(tr, full)

    out, wall = step(tr, _RIG, _cartons(4), stamp_ns=3 * _NS, wall_s=wall + 1.0)
    assert len(out.tracked.objects) == full
    assert tr.refusal_counts[(f"carton@{_RIG.name}", "track_table_full")] >= 1

    tr.open_query("goal", "q0", _query("tin"), "obj:tin@0", stamp_ns=3 * _NS)
    out, _ = step(tr, _RIG, _cartons(4), stamp_ns=31 * _NS // 10, wall_s=wall + 1.0)
    assert "tin" in {t.label for t in out.tracked.objects}


def _watch(
    n: int, seconds: float, *, hand: bool = False, jitter_px: float = 0.0
) -> tuple[Counter[int], list[float]]:
    """``n`` cartons for ``seconds`` at 10 fps: times each was segmented, and the age (s) of the
    first carton's newest fit on every frame past 6 s."""
    cartons = _cartons(n)
    depth, labels = render(cartons, _RIG)
    assert all((labels == i).sum() >= 10 for i in range(1, n + 1)), "every carton is in view"
    grid = grid_from_depth(depth, _RIG)
    x, y, z = cartons[0][1][:3]
    pose = Pose6D(xyz=(x, y, z + 0.03), quat_xyzw=(0, 0, 0, 1), frame_id=_RIG.frame)
    hands = [PlaceRegion(frame_id=_RIG.frame, pose=pose, half_extents=(0.04, 0.04, 0.05))]
    rng = np.random.default_rng(0)
    tr = ObjectTracker(_RIG.frame)
    tr.open_query("g", "q0", _query(), "obj:carton@0", stamp_ns=0)
    sent: Counter[int] = Counter()
    ages: list[float] = []
    for f in range(1, round(seconds * 10) + 1):
        now = f * _NS // 10
        frame = CameraFrame(_RIG.name, now, depth, _RIG.k, _RIG.t, np.zeros(depth.shape, np.uint8))
        results = []
        while True:
            out = tr.feed(
                frame,
                grid=grid,
                grid_stamp_ns=now,
                wall_s=f / 10,
                results=results,
                hand_spaces=hands if hand else (),
            )
            if not out.requests:
                break
            res = answer(out.requests[0], labels)
            if res.mask is not None:
                sent[int(labels[res.mask][0])] += 1
            noisy = tuple(
                (a + d[0], b + d[1], c + d[2], e + d[3])
                for a, b, c, e in res.boxes_xyxy
                for d in [rng.normal(0.0, jitter_px, 4).tolist()]
            )
            results = [replace(res, boxes_xyxy=noisy)]
        near = [
            t
            for t in tr.store.all()
            if np.hypot(t.box.pose.xyz[0] - x, t.box.pose.xyz[1] - y) < 0.03
        ]
        if near and f > 60:
            ages.append((now - near[0].last_fit_stamp_ns) / _NS)
    return sent, ages


@pytest.mark.parametrize("jitter_px", [0.0, 1.0], ids=["steady", "jittery"])
def test_every_object_in_a_crowded_view_gets_its_turn(jitter_px: float) -> None:
    """Every search began again with the detector's first few boxes and the rest expired
    unsent: 8 of these 12 cartons were never segmented, however long the tracker looked."""
    sent, _ = _watch(12, 20.0, jitter_px=jitter_px)
    assert set(sent) == set(range(1, 13))


def test_a_crowd_does_not_delay_the_refresh_of_the_object_at_the_hand() -> None:
    """The turns of a crowd cost each track refreshes, but not the one being grasped: the
    binder needs its fit fresh."""
    _, ages = _watch(12, 12.0, hand=True)
    assert ages and max(ages) <= 1.0


def test_a_moved_station_and_a_closed_goal_forget_the_turns() -> None:
    """A turn is a place in one camera pose's image, for one goal's query."""
    tr = ObjectTracker(_RIG.frame)
    tr.open_query("g", "q0", _query(), "obj:carton@0", stamp_ns=0)
    _, wall = step(tr, _RIG, _cartons(2), stamp_ns=0, wall_s=0.0)
    assert tr._turns
    tr.drop_requests()
    assert not tr._turns
    step(tr, _RIG, _cartons(2), stamp_ns=3 * _NS, wall_s=wall + 1.0)
    assert tr._turns
    tr.close_goal("g")
    assert not tr._turns
