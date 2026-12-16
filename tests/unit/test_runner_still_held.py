"""Issue #866: a payload the tracker reports released no longer blocks the move home."""

from __future__ import annotations

import pytest
from openral_core import (
    FitKind,
    ObjectRole,
    PlaceRegion,
    Pose6D,
    TrackedObject,
    TrackedObjectSet,
    TrackStatus,
)

pytest.importorskip("rclpy", reason="the runner node module imports rclpy")


def _track(n: int, status: TrackStatus) -> TrackedObject:
    bound = status is TrackStatus.BOUND
    frame = "openarm_base"
    return TrackedObject(
        object_id=f"trk:{n}",
        epoch=0,
        label="carton",
        role=ObjectRole.TARGET,
        declaration_key="obj:box@0",
        status=status,
        box=PlaceRegion(
            frame_id=frame,
            pose=Pose6D(xyz=(0.6, 0.14, 0.75), quat_xyzw=(0.0, 0.0, 0.0, 1.0), frame_id=frame),
            half_extents=(0.03, 0.03, 0.055),
        ),
        fit_kind=FitKind.SILHOUETTE_CONE,
        support_z=0.7,
        support_ref="map",
        floor_z=0.73,
        visible_cells=4,
        occupied_cells=4,
        last_fit_stamp_ns=1,
        last_confirmed_stamp_ns=1,
        bound_hand="left_gripper" if bound else None,
        attach_link="openarm_left_ee_link2" if bound else None,
        pose_in_link=(
            Pose6D(
                xyz=(0.0, 0.0, 0.1),
                quat_xyzw=(0.0, 0.0, 0.0, 1.0),
                frame_id="openarm_left_ee_link2",
            )
            if bound
            else None
        ),
    )


def test_a_released_track_is_not_held_but_a_bound_one_is() -> None:
    from openral_rskill_ros.rskill_runner_node import still_held

    tracks = TrackedObjectSet(
        frame_id="openarm_base",
        stamp_ns=1,
        revision=1,
        objects=(_track(1, TrackStatus.RELEASED), _track(2, TrackStatus.BOUND)),
    )
    # dn4 (#845): `on` mode keeps trk:1's attachment record after release.
    assert still_held(["trk:1", "trk:2"], tracks) == ["trk:2"]
    # No tracker set yet: the attachment state is all there is.
    assert still_held(["trk:1"], None) == ["trk:1"]
