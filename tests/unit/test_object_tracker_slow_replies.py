"""A slow detector / segmenter never pins the tracker to one old frame (issue #887).

Replays the node's loop (``object_tracker_node._process``: the answer is fed on the frame it was
issued on, then the new frame) with every reply ``latency_s`` late, against the segmenter's own
frame cache. Spark GB10, 2026-12-20 (#867 trial t8): each reply took longer than the 2 Hz request
period, so the next request went out on the answered frame again, up to 21 in a row, until the
segmenter had dropped it (``segment_mask_stamp_mismatch`` / ``ROSPerceptionStale``).
"""

from __future__ import annotations

import math
from collections import Counter, deque
from dataclasses import dataclass, field

import numpy as np
import pytest
from openral_core import ObjectQuery, ObjectQueryStatus, ObjectRole
from openral_core.tracking_thresholds import load_tracking_thresholds
from openral_perception_ros.segmenter_node import FRAME_HISTORY, frame_nearest_stamp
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
_TICK_NS = _S // 10  # the 10 Hz camera of the measured run


@dataclass
class _Run:
    status: ObjectQueryStatus
    issued: list[tuple[str, int]] = field(default_factory=list)  # (service, source stamp)
    evicted: int = 0  # segment requests whose exact frame the segmenter no longer had


def _run(solids: list[Solid], *, latency_s: float, seconds: float) -> _Run:
    """Drive the real tracker at 10 Hz with every reply ``latency_s`` late."""
    tr = ObjectTracker(_RIG.frame, TrackerParams())
    tr.open_query(
        "g", "q0", ObjectQuery(label="banana", count="one", role=ObjectRole.TARGET),
        "obj:banana@0", stamp_ns=0,
    )  # fmt: skip
    depth, labels = render(solids, _RIG)
    grid = grid_from_depth(depth, _RIG)
    mask = np.zeros(depth.shape, np.uint8)
    cache: deque[tuple[int, int]] = deque(maxlen=FRAME_HISTORY)
    run = _Run(ObjectQueryStatus.UNRESOLVED)
    # (request, its frame, due wall time)
    in_flight: tuple[TrackerRequest, CameraFrame, float] | None = None
    for n in range(1, round(seconds * 10) + 1):
        stamp, wall = n * _TICK_NS, n / 10
        cache.append((stamp, stamp))
        feeds: list[tuple[CameraFrame, list[TrackerResult]]] = [
            (CameraFrame(_RIG.name, stamp, depth, _RIG.k, _RIG.t, mask), [])
        ]
        if in_flight is not None and wall >= in_flight[2]:
            feeds.insert(0, (in_flight[1], [answer(in_flight[0], labels)]))
            in_flight = None
        for frame, results in feeds:
            out = tr.feed(frame, grid=grid, grid_stamp_ns=stamp, wall_s=wall, results=results)
            for req in out.requests:
                assert req.stamp_ns == frame.stamp_ns
                in_flight = (req, frame, wall + latency_s)
                run.issued.append((req.service, req.stamp_ns))
                if req.service == "segment_in_view":
                    served, _ = frame_nearest_stamp(list(cache), req.stamp_ns, max_skew_s=0.0)
                    run.evicted += served is None
    query = tr.queries.get("g", "q0")
    assert query is not None
    run.status = query.status
    return run


@pytest.mark.parametrize("latency_s", [0.7, 1.5])
def test_slow_replies_do_not_pin_requests_to_one_frame(latency_s: float) -> None:
    """Nothing in view: every locate comes back empty, and the next one looks at a new frame."""
    run = _run([], latency_s=latency_s, seconds=20.0)
    assert len(run.issued) >= 10
    assert max(Counter(stamp for _, stamp in run.issued).values()) <= 2


@pytest.mark.parametrize("latency_s", [0.7, 1.5, 2.5])
def test_a_slow_locate_still_reaches_the_segmenter_on_its_own_frame(latency_s: float) -> None:
    """The boxes of a locate slower than ``max_age_s`` are prompted, not aged out unasked."""
    run = _run([_BANANA], latency_s=latency_s, seconds=20.0)
    assert run.status is ObjectQueryStatus.RESOLVED
    assert run.evicted == 0


def test_the_segmenter_keeps_a_frame_for_as_long_as_the_tracker_may_follow_up_on_it() -> None:
    """The two constants are one contract, at the fastest camera we track (30 Hz)."""
    follow_up_s = load_tracking_thresholds().tracker.follow_up_max_age_s
    assert follow_up_s <= (FRAME_HISTORY - 1) / 30.0
