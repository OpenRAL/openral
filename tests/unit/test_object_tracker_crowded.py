"""More objects in view than the tracker can serve at once (openral-pro#130).

Rendered cartons on the DROID table (``_tracker_scenes``), the real tracker and scheduler, and
a detector that returns its boxes in the same order every search, as a real one nearly does.
The wall clock runs at source speed, so only ``segment_hz`` requests go out per second.
"""

from __future__ import annotations

from openral_core import (
    ObjectQuery,
    ObjectRole,
    PlaceRegion,
    Pose6D,
    TrackedObjectSet,
    TrackStatus,
)
from openral_world_state.object_tracker import ObjectTracker

from tests.unit._tracker_scenes import (
    Solid,
    box,
    droid_exterior,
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
