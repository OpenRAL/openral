"""``TrackStore.replace`` keeps the row when its schema refuses an update (openral-pro#109)."""

from __future__ import annotations

from openral_core import FitKind, ObjectRole, PlaceRegion, Pose6D, TrackStatus
from openral_world_state.object_tracker.tracks import TrackStore


def _box(half: float) -> PlaceRegion:
    return PlaceRegion(
        frame_id="base",
        half_extents=(half, half, half),
        pose=Pose6D(xyz=(0.5, 0.0, 0.3), quat_xyzw=(0, 0, 0, 1), frame_id="base"),
    )


def _store() -> TrackStore:
    s = TrackStore("base")
    s.mint(
        label="box",
        role=ObjectRole.TARGET,
        declaration_key="obj:box@0",
        box=_box(0.05),
        fit_kind=FitKind.SILHOUETTE_CONE,
        support_z=0.0,
        support_ref="map",
        floor_z=0.01,
        visible_cells=5,
        occupied_cells=0,
        last_fit_stamp_ns=7,
        last_confirmed_stamp_ns=0,
    )
    return s


def test_an_update_past_the_volume_cap_is_refused_and_the_row_kept() -> None:
    s = _store()
    old = s.get("trk:1")
    assert old is not None
    revision = s.snapshot(stamp_ns=8).revision
    # 0.35 m cube: 0.043 m^3, past the 0.03 m^3 cap. model_copy skips the validators.
    s.replace(old.model_copy(update={"box": _box(0.175)}))
    kept = s.get("trk:1")
    assert kept is not None and kept.box.half_extents == (0.05, 0.05, 0.05)
    # The set still builds and still carries the track (a keep-out for the octomap bridge).
    snap = s.snapshot(stamp_ns=9)
    assert [o.object_id for o in snap.objects] == ["trk:1"] and snap.revision == revision


def test_a_valid_update_still_lands() -> None:
    s = _store()
    old = s.get("trk:1")
    assert old is not None
    s.replace(old.model_copy(update={"status": TrackStatus.CONFIRMED, "box": _box(0.06)}))
    row = s.get("trk:1")
    assert row is not None and row.status is TrackStatus.CONFIRMED
    assert row.box.half_extents == (0.06, 0.06, 0.06)
    assert [o.object_id for o in s.snapshot(stamp_ns=9).objects] == ["trk:1"]
