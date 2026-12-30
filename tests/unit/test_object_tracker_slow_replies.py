"""A slow detector / segmenter never pins the tracker to one old frame (#887).

Replays the node's loop (``object_tracker_node._process``: the answer is fed on the frame it was
issued on, then the new frame) with every reply ``latency_s`` late, against how long the
segmenter keeps a frame. Spark GB10, 2026-12-20 (#867 trial t8): each reply took longer than
the 2 Hz request period, so the next request went out on the answered frame again, up to 21 in a
row, until the segmenter had dropped it (``segment_mask_stamp_mismatch`` /
``ROSPerceptionStale``).
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, field, replace

import numpy as np
import pytest
from openral_core import ObjectQuery, ObjectQueryStatus, ObjectRole
from openral_core.tracking_thresholds import load_tracking_thresholds
from openral_perception_ros.segmenter_node import FRAME_HISTORY
from openral_world_state.object_tracker import (
    CameraFrame,
    ObjectTracker,
    TrackerParams,
    TrackerResult,
)
from openral_world_state.object_tracker.scheduler import TrackerRequest

from tests.unit._tracker_scenes import (
    Solid,
    answer,
    banana,
    droid_exterior,
    grid_from_depth,
    render,
)

_RIG = droid_exterior()
_BANANA = banana(_RIG.centre_xy, _RIG.support_z, 0.08, 0.018, 1.2, math.pi / 2)
_S = 1_000_000_000
_LAG_S = 0.4  # depth waiting for its robot mask and tf trails the segmenter's RGB by this


@dataclass
class _Run:
    status: ObjectQueryStatus
    issued: list[tuple[TrackerRequest, float]] = field(default_factory=list)  # (request, wall)
    evicted: int = 0  # segment requests whose exact frame the segmenter no longer had


def _run(
    solids: list[Solid],
    *,
    latency_s: float,
    seconds: float = 20.0,
    camera_hz: float = 10.0,
    lag_s: float = 0.0,
    lost_label: str = "",
) -> _Run:
    """Drive the real tracker at 10 Hz with every reply ``latency_s`` late.

    The segmenter holds ``FRAME_HISTORY`` frames of a ``camera_hz`` camera and refuses any
    other. The tracker's frames trail the camera by ``lag_s``. ``lost_label`` adds a second
    query from 5 s on, whose boxes the segmenter never finds an object in.
    """
    tr = ObjectTracker(_RIG.frame, TrackerParams())
    tr.open_query(
        "g", "q0", ObjectQuery(label="banana", count="one", role=ObjectRole.TARGET),
        "obj:banana@0", stamp_ns=0,
    )  # fmt: skip
    depth, labels = render(solids, _RIG)
    grid = grid_from_depth(depth, _RIG)
    mask = np.zeros(depth.shape, np.uint8)
    held_s = (FRAME_HISTORY - 1) / camera_hz
    run = _Run(ObjectQueryStatus.UNRESOLVED)
    # (request, its frame, due wall time, its answer)
    in_flight: tuple[TrackerRequest, CameraFrame, float, TrackerResult] | None = None
    for n in range(1, round(seconds * 10) + 1):
        stamp, wall = n * _S // 10, n / 10 + lag_s
        if lost_label and n == 50:
            lost = ObjectQuery(label=lost_label, count="one", role=ObjectRole.TARGET)
            tr.open_query("g", "q1", lost, "obj:lost@0", stamp_ns=stamp)
        feeds: list[tuple[CameraFrame, list[TrackerResult]]] = [
            (CameraFrame(_RIG.name, stamp, depth, _RIG.k, _RIG.t, mask), [])
        ]
        if in_flight is not None and wall >= in_flight[2]:
            feeds.insert(0, (in_flight[1], [in_flight[3]]))
            in_flight = None
        for frame, results in feeds:
            out = tr.feed(frame, grid=grid, grid_stamp_ns=stamp, wall_s=wall, results=results)
            for req in out.requests:
                assert req.stamp_ns == frame.stamp_ns
                reply = answer(req, labels)
                if req.service == "segment_in_view":
                    if wall - req.stamp_ns / _S > held_s:
                        run.evicted += 1
                        reply = TrackerResult(req.request_id, failure_reason="ROSPerceptionStale")
                    elif req.label == lost_label:
                        reply = replace(reply, mask=None)
                in_flight = (req, frame, wall + latency_s, reply)
                run.issued.append((req, wall))
    query = tr.queries.get("g", "q0")
    assert query is not None
    run.status = query.status
    return run


@pytest.mark.parametrize("latency_s", [0.7, 1.5])
def test_slow_replies_do_not_pin_requests_to_one_frame(latency_s: float) -> None:
    """Nothing in view: every locate comes back empty, and the next one looks at a new frame."""
    run = _run([], latency_s=latency_s)
    assert len(run.issued) >= 10
    assert max(Counter(req.stamp_ns for req, _ in run.issued).values()) <= 2


@pytest.mark.parametrize(
    ("latency_s", "camera_hz", "lag_s"),
    [
        (0.7, 10.0, 0.0), (1.5, 10.0, 0.0),
        (2.5, 10.0, 0.0),  # past max_age_s: the boxes can only go out on their own frame
        (1.2, 30.0, 0.0), (1.5, 30.0, 0.0), (1.9, 30.0, 0.0),  # the frame is gone: a newer one
        (0.7, 30.0, _LAG_S), (0.9, 30.0, 0.2),
    ],
)  # fmt: skip
def test_the_boxes_of_a_slow_locate_reach_a_frame_the_segmenter_still_holds(
    latency_s: float, camera_hz: float, lag_s: float
) -> None:
    """Prompted on the newest frame, or on their own when only that one may still serve them."""
    run = _run([_BANANA], latency_s=latency_s, camera_hz=camera_hz, lag_s=lag_s)
    assert run.status is ObjectQueryStatus.RESOLVED
    assert run.evicted == 0


@pytest.mark.parametrize("latency_s", [0.7, 1.2, 1.5])
def test_a_found_track_keeps_its_turn_beside_a_query_that_finds_nothing(latency_s: float) -> None:
    """The refresh the tracker withholds from an old frame is still owed on the next new one."""
    run = _run([_BANANA], latency_s=latency_s, seconds=30.0, lost_label="plate")
    refreshes = [wall for req, wall in run.issued if req.object_id is not None and wall > 6.0]
    assert len(refreshes) >= 4, refreshes
    assert max(np.diff([6.0, *refreshes, 30.0])) <= 6 * latency_s + 1.0


def test_the_segmenter_keeps_a_frame_for_as_long_as_the_tracker_may_follow_up_on_it() -> None:
    """One contract at 30 Hz. The tracker measures the age against its own newest frame, so the
    time that frame trails the camera by comes off the segmenter's history."""
    follow_up_s = load_tracking_thresholds().tracker.follow_up_max_age_s
    assert follow_up_s + _LAG_S <= (FRAME_HISTORY - 1) / 30.0
