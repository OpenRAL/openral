"""Standing queries (issue #418 Addendum G): keep looking, escalate, never fail silently."""

from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np
import pytest
from openral_core import (
    ObjectQuery,
    ObjectQueryStatus,
    ObjectRole,
    TrackStatus,
)
from openral_world_state.object_tracker import (
    CameraFrame,
    ObjectTracker,
    QueryEscalation,
    TrackerParams,
    TrackerResult,
)

from tests.unit._tracker_scenes import answer, banana, droid_exterior, grid_from_depth, render, step

_RIG = droid_exterior()
_BANANA = banana(_RIG.centre_xy, _RIG.support_z, 0.08, 0.018, 1.2, math.pi / 2)
_QUERY = ObjectQuery(label="banana", count="one", role=ObjectRole.TARGET)
_S = 1_000_000_000


def _status(tr: ObjectTracker) -> ObjectQueryStatus:
    query = tr.queries.get("g", "q0")
    assert query is not None
    return query.status


def _tracker() -> ObjectTracker:
    tr = ObjectTracker(_RIG.frame, TrackerParams(search_start_s=5.0, search_max_s=60.0))
    tr.open_query("g", "q0", _QUERY, "obj:banana@0", stamp_ns=0)
    return tr


def test_late_appearance_resolves_without_failing_the_goal() -> None:
    """Hidden at goal start, in view 5 s later: the passive search finds it."""
    tr, wall = _tracker(), 0.0
    escalations: list[QueryEscalation] = []
    for n in range(10):  # 0 .. 4.5 s: nothing to see; the detector keeps being asked
        out, wall = step(tr, _RIG, [], stamp_ns=n * _S // 2, wall_s=wall + 1)
        escalations += out.escalations
        assert _status(tr) is ObjectQueryStatus.UNRESOLVED
    for n in range(10, 13):  # 5 s on: the banana is in view
        out, wall = step(tr, _RIG, [_BANANA], stamp_ns=n * _S // 2, wall_s=wall + 1)
        escalations += out.escalations
    assert _status(tr) is ObjectQueryStatus.RESOLVED
    assert tr.queries.ready("g")
    [track] = out.tracked.objects
    assert track.label == "banana" and track.status is TrackStatus.CONFIRMED
    assert track.declaration_key == "obj:banana@0"
    assert all(e.kind != "exhausted" for e in escalations)


def test_never_appears_escalates_then_exhausts() -> None:
    tr, wall, kinds = _tracker(), 0.0, []
    for n in range(0, 62):  # one frame per source second
        out, wall = step(tr, _RIG, [], stamp_ns=n * _S, wall_s=wall + 1)
        kinds += [(n, e.kind, e.label) for e in out.escalations]
    assert kinds == [(5, "unresolved", "banana"), (60, "exhausted", "banana")]
    assert _status(tr) is ObjectQueryStatus.EXHAUSTED
    assert not tr.queries.ready("g")


def test_tracker_keeps_only_bounded_query_scoped_refusal_observations() -> None:
    from openral_world_state.object_tracker.scheduler import TrackerRequest

    tr = _tracker()
    frame = CameraFrame(
        _RIG.name,
        11,
        np.zeros((1, 1), dtype=np.float32),
        _RIG.k,
        _RIG.t,
        np.zeros((1, 1), dtype=np.uint8),
    )
    req = TrackerRequest("segment_in_view", _RIG.name, 11, 1, -1, "banana", ("g", "q0"))
    for i in range(10):
        tr.record_query_refusal(req, f"reason-{i}", frame)
    query = tr.queries.get("g", "q0")
    assert query is not None
    assert len(query.observations) == 8
    assert [obs.reason for obs in query.observations] == [f"reason-{i}" for i in range(2, 10)]

    unscoped = TrackerRequest("segment_in_view", _RIG.name, 12, 1, -1, "banana")
    before = list(query.observations)
    tr.record_query_refusal(unscoped, "not_query_scoped", frame)
    assert query.observations == before


def test_locate_service_failure_is_preserved_as_cause_not_a_no_match() -> None:
    """A failed detector call records its cause; only a completed empty result is a miss."""
    tr = _tracker()
    depth, _ = render([], _RIG)
    grid = grid_from_depth(depth, _RIG)
    frame = CameraFrame(
        _RIG.name,
        1,
        depth,
        _RIG.k,
        _RIG.t,
        np.zeros(depth.shape, dtype=np.uint8),
    )
    out = tr.feed(frame, grid=grid, grid_stamp_ns=1, wall_s=0.0)
    (req,) = out.requests
    assert req.service == "locate_in_view"

    failure = "detector_exception:ModuleNotFoundError:No module named 'timm'"
    tr.feed(
        frame,
        grid=grid,
        grid_stamp_ns=1,
        wall_s=0.1,
        results=[TrackerResult(req.request_id, failure_reason=failure)],
    )
    query = tr.queries.get("g", "q0")
    assert query is not None
    assert query.observations[-1].reason == failure
    assert not any(obs.reason == "locate_found_nothing" for obs in query.observations)


def test_segment_service_failure_is_preserved_as_query_refusal() -> None:
    from tests.unit._tracker_scenes import RES, sphere

    x, y = _RIG.centre_xy
    bowl = [
        sphere(
            (x + 0.06 * math.cos(a), y + 0.06 * math.sin(a), _RIG.support_z + 0.015),
            0.015,
        )
        for a in np.linspace(0, 2 * math.pi, 14, endpoint=False)
    ]
    depth, labels = render(bowl, _RIG)
    grid = grid_from_depth(depth, _RIG, shift_z=0.5 * RES)
    frame = CameraFrame(_RIG.name, 1, depth, _RIG.k, _RIG.t, np.zeros(depth.shape, np.uint8))
    tr = ObjectTracker(_RIG.frame)
    query = ObjectQuery(label="bowl", count="one", role=ObjectRole.DESTINATION)
    tr.open_query("g", "q0", query, "obj:bowl@0", stamp_ns=0)
    (locate,) = tr.feed(frame, grid=grid, grid_stamp_ns=1, wall_s=0.0).requests
    rows, cols = np.nonzero(labels > 0)
    box = (float(cols.min()), float(rows.min()), float(cols.max() + 1), float(rows.max() + 1))
    (segment,) = tr.feed(
        frame,
        grid=grid,
        grid_stamp_ns=1,
        wall_s=1.0,
        results=[TrackerResult(locate.request_id, boxes_xyxy=(box,))],
    ).requests

    failure = "segment_mask_stamp_mismatch"
    tr.feed(
        frame,
        grid=grid,
        grid_stamp_ns=1,
        wall_s=1.1,
        results=[TrackerResult(segment.request_id, failure_reason=failure)],
    )

    standing = tr.queries.get("g", "q0")
    assert standing is not None
    assert standing.observations[-1].reason == failure
    assert not any(obs.reason == "no_mask" for obs in standing.observations)


@pytest.mark.parametrize(
    ("pose_present", "mask_present", "reason"),
    [
        (False, True, "no_camera_pose"),
        (True, False, "no_robot_mask"),
    ],
)
def test_unusable_frame_is_query_evidence_not_a_negative_locate(
    pose_present: bool, mask_present: bool, reason: str
) -> None:
    escalation_evidence = pytest.importorskip(
        "openral_world_state_ros.object_tracker_node",
        reason="the tracker node's package (packages/world_state) is not on the path",
    ).escalation_evidence

    tr = _tracker()
    depth, _ = render([], _RIG)
    frame = CameraFrame(
        _RIG.name,
        5 * _S,
        depth,
        _RIG.k,
        _RIG.t if pose_present else None,
        np.zeros(depth.shape, dtype=np.uint8) if mask_present else None,
    )

    out = tr.feed(frame, grid=grid_from_depth(depth, _RIG), grid_stamp_ns=5 * _S, wall_s=0.0)

    assert out.requests == ()
    query = tr.queries.get("g", "q0")
    assert query is not None
    assert query.observations[-1].model_dump() == {
        "camera": _RIG.name,
        "stamp_ns": 5 * _S,
        "reason": reason,
    }
    escalation = QueryEscalation("unresolved", "g", "q0", "banana", None, 5 * _S)
    evidence = escalation_evidence(escalation, query, attempts=0)
    assert evidence.reason == reason
    assert evidence.reason != "object_not_found"


def test_zero_attempts_without_observations_reports_unavailable() -> None:
    escalation_evidence = pytest.importorskip(
        "openral_world_state_ros.object_tracker_node",
        reason="the tracker node's package (packages/world_state) is not on the path",
    ).escalation_evidence

    tr = _tracker()
    query = tr.queries.get("g", "q0")
    assert query is not None
    escalation = QueryEscalation("unresolved", "g", "q0", "banana", None, 5 * _S)

    assert escalation_evidence(escalation, query, attempts=0).reason == "no_usable_observation"


def test_completed_empty_locate_remains_object_not_found() -> None:
    escalation_evidence = pytest.importorskip(
        "openral_world_state_ros.object_tracker_node",
        reason="the tracker node's package (packages/world_state) is not on the path",
    ).escalation_evidence

    tr = _tracker()
    depth, _ = render([], _RIG)
    grid = grid_from_depth(depth, _RIG)
    frame = CameraFrame(
        _RIG.name,
        5 * _S,
        depth,
        _RIG.k,
        _RIG.t,
        np.zeros(depth.shape, dtype=np.uint8),
    )
    out = tr.feed(frame, grid=grid, grid_stamp_ns=5 * _S, wall_s=0.0)
    (request,) = out.requests
    assert request.service == "locate_in_view"

    tr.feed(
        frame,
        grid=grid,
        grid_stamp_ns=5 * _S,
        wall_s=0.1,
        results=[TrackerResult(request.request_id)],
    )
    query = tr.queries.get("g", "q0")
    assert query is not None
    assert query.observations[-1].reason == "locate_found_nothing"
    escalation = QueryEscalation("unresolved", "g", "q0", "banana", None, 5 * _S)
    assert escalation_evidence(escalation, query, attempts=1).reason == "object_not_found"


def test_unusable_frame_does_not_append_to_resolved_query() -> None:
    tr = _tracker()
    _, wall = step(tr, _RIG, [_BANANA], stamp_ns=5 * _S, wall_s=0.0)
    query = tr.queries.get("g", "q0")
    assert query is not None and query.status is ObjectQueryStatus.RESOLVED
    before = list(query.observations)
    depth, _ = render([], _RIG)
    frame = CameraFrame(_RIG.name, 6 * _S, depth, _RIG.k, None, np.zeros(depth.shape, np.uint8))

    tr.feed(frame, grid=None, grid_stamp_ns=0, wall_s=wall + 1.0)

    assert query.observations == before


def test_action_invocation_id_separates_reused_target_and_paused_clock_goals() -> None:
    from openral_core import GraspDeclaration, RobotDescription
    from openral_world_state.object_tracker import TrackerSession

    session = TrackerSession(
        RobotDescription.from_yaml("robots/so101_follower/robot.yaml"),
        cell_m=0.015,
        grounding_wait_s=5.0,
    )
    session._now_ns = 7  # same source-clock stamp for both invocations (paused sim clock)
    first_id = "0123456789abcdef0123456789abcdef"
    second_id = "fedcba9876543210fedcba9876543210"
    common = {
        "target_id": "obj:banana",
        "contact_links": ("gripper_finger",),
        "timeout_s": 60.0,
        "stamp_ns": 7,
        "target_queries": (_QUERY,),
    }
    session.on_grasp_declaration(GraspDeclaration(**common, invocation_id=first_id))
    first = session.tracker.queries.queries[0]
    assert first.invocation_id == first_id
    session.on_grasp_declaration(GraspDeclaration(**common, invocation_id=second_id))
    [second] = session.tracker.queries.queries
    assert first.goal_id != second.goal_id
    assert second.goal_id.endswith(f"#{second_id}")
    assert second.invocation_id == second_id


def test_scheduler_serves_unresolved_queries_fairly() -> None:
    """Two unresolved queries share the detector turn by turn (G.2), never one starved."""
    tr = _tracker()
    plate = ObjectQuery(label="bowl", count="one", role=ObjectRole.DESTINATION)
    tr.open_query("g", "q1", plate, "obj:banana@0", stamp_ns=0)
    depth, _ = render([], _RIG)
    grid = grid_from_depth(depth, _RIG)
    labels, wall = [], 0.0
    for n in range(6):
        frame = CameraFrame(_RIG.name, n, depth, _RIG.k, _RIG.t, np.zeros(depth.shape, np.uint8))
        out = tr.feed(frame, grid=grid, grid_stamp_ns=n, wall_s=wall)
        req = out.requests[0]
        labels.append(req.label)
        done = [TrackerResult(req.request_id)]  # nothing detected
        tr.feed(frame, grid=grid, grid_stamp_ns=n, wall_s=wall, results=done)
        wall += 1.0
    assert labels == ["banana", "bowl"] * 3


def test_tf_or_mask_missing_ages_only() -> None:
    tr = _tracker()
    depth, _ = render([_BANANA], _RIG)
    frame = CameraFrame(_RIG.name, 0, depth, _RIG.k, None, np.zeros(depth.shape, np.uint8))
    out = tr.feed(frame, grid=grid_from_depth(depth, _RIG), grid_stamp_ns=0, wall_s=0.0)
    assert out.requests == () and out.tracked.objects == []


def test_a_seeded_prompt_is_bounded_by_the_seed_rectangle() -> None:
    """A map-seeded point prompt carries its seed's image rectangle, so the mask pick keeps
    only candidates inside it (SAM's "whole" of a packed carton is the tote's contents)."""
    from openral_core import PlaceRegion, Pose6D
    from openral_world_state.object_tracker.fit import project_box

    x, y = _RIG.centre_xy
    seed = PlaceRegion(
        frame_id=_RIG.frame,
        pose=Pose6D(xyz=(x, y, _RIG.support_z + 0.05), quat_xyzw=(0, 0, 0, 1), frame_id=_RIG.frame),
        half_extents=(0.12, 0.12, 0.07),
    )
    tr = ObjectTracker(_RIG.frame)
    tr.open_query("g", "q0", _QUERY.model_copy(update={"seed": seed}), "obj:banana@0", stamp_ns=0)
    depth, _ = render([_BANANA], _RIG)
    frame = CameraFrame(_RIG.name, 1, depth, _RIG.k, _RIG.t, np.zeros(depth.shape, np.uint8))
    out = tr.feed(frame, grid=grid_from_depth(depth, _RIG), grid_stamp_ns=1, wall_s=0.0)
    (req,) = out.requests
    rect = project_box(seed, _RIG.k, _RIG.t)
    assert req.service == "segment_in_view" and req.point_uv is not None and rect is not None
    assert req.box_xyxy is None  # a bound on the pick, never SAM's box prompt
    assert req.within_xyxy == tuple(float(v) for v in rect[0])
    x0, y0, x1, y1 = req.within_xyxy
    assert x0 <= req.point_uv[0] <= x1 and y0 <= req.point_uv[1] <= y1


def test_a_low_body_grounds_when_the_support_tops_out_mid_cell() -> None:
    """A bowl on a table whose top face lies mid-cell: the object's bottom shares the table's
    top layer, and that layer must still count as its support (DROID, 2026-10-17)."""
    from tests.unit._tracker_scenes import RES, cylinder

    x, y = _RIG.centre_xy
    bowl = cylinder((x, y), 0.08, _RIG.support_z, _RIG.support_z + 0.05)
    q = ObjectQuery(label="bowl", count="one", role=ObjectRole.DESTINATION)
    for shift in (0.0, 0.25 * RES, 0.5 * RES, 0.75 * RES):
        tr = ObjectTracker(_RIG.frame)
        tr.open_query("g", "q0", q, "obj:bowl@0", stamp_ns=0)
        out, _ = step(tr, _RIG, [bowl], stamp_ns=0, wall_s=0.0, shift_z=shift)
        assert [o.label for o in out.tracked.objects] == ["bowl"], shift


def test_a_hollow_body_grounds_on_the_support_around_it() -> None:
    """A bowl seen from above is a ring: the table shows through its middle, so the support
    search is anchored on the body's highest seen point, not its centroid (DROID bowl)."""
    from tests.unit._tracker_scenes import RES, sphere

    x, y = _RIG.centre_xy
    ring = [
        sphere((x + 0.06 * math.cos(a), y + 0.06 * math.sin(a), _RIG.support_z + 0.015), 0.015)
        for a in np.linspace(0, 2 * math.pi, 14, endpoint=False)
    ]
    depth, labels = render(ring, _RIG)
    frame = CameraFrame(_RIG.name, 1, depth, _RIG.k, _RIG.t, np.zeros(depth.shape, np.uint8))
    grid = grid_from_depth(depth, _RIG, shift_z=0.5 * RES)
    tr = ObjectTracker(_RIG.frame)
    q = ObjectQuery(label="bowl", count="one", role=ObjectRole.DESTINATION)
    tr.open_query("g", "q0", q, "obj:bowl@0", stamp_ns=0)
    (locate,) = tr.feed(frame, grid=grid, grid_stamp_ns=1, wall_s=0.0).requests
    rows, cols = np.nonzero(labels > 0)
    box = (float(cols.min()), float(rows.min()), float(cols.max() + 1), float(rows.max() + 1))
    out = tr.feed(
        frame, grid=grid, grid_stamp_ns=1, wall_s=1.0,
        results=[TrackerResult(locate.request_id, boxes_xyxy=(box,))],
    )  # fmt: skip
    (seg,) = out.requests
    out = tr.feed(
        frame, grid=grid, grid_stamp_ns=1, wall_s=1.1,
        results=[TrackerResult(seg.request_id, mask=labels > 0)],
    )  # fmt: skip
    assert [o.label for o in out.tracked.objects] == ["bowl"]


def test_a_count_all_query_keeps_its_turn_while_another_stays_unresolved() -> None:
    """Three oranges and a plate: one orange resolves "all", but within the search window
    the oranges still get detector turns beside the unresolved plate (PickOrange)."""
    from tests.unit._tracker_scenes import sphere

    x, y = _RIG.centre_xy
    orange = sphere((x, y, _RIG.support_z + 0.024), 0.024)
    tr = ObjectTracker(_RIG.frame, TrackerParams(search_start_s=5.0, search_max_s=60.0))
    q_all = ObjectQuery(label="orange", count="all", role=ObjectRole.TARGET)
    tr.open_query("g", "q0", q_all, "k@0", stamp_ns=0)
    _, wall = step(tr, _RIG, [orange], stamp_ns=0, wall_s=0.0)
    assert _status(tr) is ObjectQueryStatus.RESOLVED
    plate = ObjectQuery(label="plate", count="one", role=ObjectRole.DESTINATION)
    tr.open_query("g", "q1", plate, "k@0", stamp_ns=0)
    depth, _ = render([orange], _RIG)
    grid = grid_from_depth(depth, _RIG)
    labels = []
    for n in range(1, 7):
        wall += 1.0
        frame = CameraFrame(_RIG.name, n, depth, _RIG.k, _RIG.t, np.zeros(depth.shape, np.uint8))
        req = tr.feed(frame, grid=grid, grid_stamp_ns=n, wall_s=wall).requests[0]
        labels.append(req.label)
        tr.feed(frame, grid=grid, grid_stamp_ns=n, wall_s=wall,
                results=[TrackerResult(req.request_id)])  # fmt: skip
    assert labels.count("orange") >= 2 and labels.count("plate") >= 2, labels


def test_a_served_seed_prompt_moves_on_to_the_next_raised_top() -> None:
    """A map-seeded prompt that does not ground (here: answered empty) is not re-issued on
    the same cell; the next raised top in the seed gets it, then the detector (PickOrange:
    one seed cell monopolised every turn)."""
    from openral_core import PlaceRegion, Pose6D

    from tests.unit._tracker_scenes import sphere

    x, y = _RIG.centre_xy
    solids = [sphere((x + d, y, _RIG.support_z + 0.024), 0.024) for d in (-0.06, 0.06)]
    seed = PlaceRegion(
        frame_id=_RIG.frame,
        pose=Pose6D(xyz=(x, y, _RIG.support_z + 0.05), quat_xyzw=(0, 0, 0, 1), frame_id=_RIG.frame),
        half_extents=(0.12, 0.08, 0.07),
    )
    tr = ObjectTracker(_RIG.frame)
    q = ObjectQuery(label="orange", count="all", role=ObjectRole.TARGET, seed=seed)
    tr.open_query("g", "q0", q, "k@0", stamp_ns=0)
    depth, _ = render(solids, _RIG)
    frame = CameraFrame(_RIG.name, 1, depth, _RIG.k, _RIG.t, np.zeros(depth.shape, np.uint8))
    grid = grid_from_depth(depth, _RIG, shift_z=0.5 * 0.015)
    served = []
    for n in range(60):
        out = tr.feed(frame, grid=grid, grid_stamp_ns=1, wall_s=float(n))
        req = out.requests[0]
        served.append(req.seed_cell if req.service == "segment_in_view" else "locate")
        tr.feed(frame, grid=grid, grid_stamp_ns=1, wall_s=float(n),
                results=[TrackerResult(req.request_id)])  # fmt: skip
    assert "locate" in served, served
    first = served[: served.index("locate")]
    assert first and len(first) == len(set(first)), served  # no seed cell twice in a round


def _recorded(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, object]]:
    """Record the tracker module's log calls, whatever logging the process configured."""
    from openral_world_state.object_tracker import tracker as tracker_mod

    events: list[dict[str, object]] = []

    class _Rec:
        def __getattr__(self, level: str) -> Callable[..., None]:
            def emit(event: str, **kw: object) -> None:
                events.append({"event": event, "log_level": level, **kw})

            return emit

    monkeypatch.setattr(tracker_mod, "log", _Rec())
    return events


def test_a_refusal_is_an_info_event_rate_limited_and_counted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """#418 r4 restock: zero fits and no reason anywhere at INFO. Every refusal is now an
    ``object_tracker.refused`` INFO event (key, reason, numbers), at most once per 5 source
    seconds per (key, reason), with a running count the node can publish."""
    logs = _recorded(monkeypatch)
    tr = _tracker()
    depth, _ = render([_BANANA], _RIG)
    for k in range(12):  # 12 frames 1 s apart with no camera pose: ageing only
        frame = CameraFrame(_RIG.name, k * _S, depth, _RIG.k, None, np.zeros(depth.shape, np.uint8))
        tr.feed(frame, grid=None, grid_stamp_ns=0, wall_s=float(k))
    events = [e for e in logs if e["event"] == "object_tracker.refused"]
    assert all(e["log_level"] == "info" for e in events)
    assert [(e["key"], e["why"], e["count"]) for e in events] == [
        (f"camera:{_RIG.name}", "no_camera_pose", 1),
        (f"camera:{_RIG.name}", "no_camera_pose", 6),
        (f"camera:{_RIG.name}", "no_camera_pose", 11),
    ]
    assert tr.refusal_counts[(f"camera:{_RIG.name}", "no_camera_pose")] == 12


def test_a_mask_with_too_few_points_says_so_with_its_numbers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from openral_world_state.object_tracker.scheduler import TrackerRequest

    logs = _recorded(monkeypatch)
    tr = _tracker()
    depth, _ = render([_BANANA], _RIG)
    frame = CameraFrame(_RIG.name, 1, depth, _RIG.k, _RIG.t, np.zeros(depth.shape, np.uint8))
    mask = np.zeros(depth.shape, bool)
    mask[0, 0] = True  # one pixel
    req = TrackerRequest("segment_in_view", _RIG.name, 1, 1, 0, "banana")
    assert tr._fit(req, mask, frame, grid_from_depth(depth, _RIG)) is None
    (event,) = [e for e in logs if e["event"] == "object_tracker.refused"]
    assert event["why"] == "too_few_points" and event["key"] == f"banana@{_RIG.name}"
    assert isinstance(event["points"], int) and event["points"] <= 1
    assert event["min_points"] == tr.params.fit.min_points


def test_a_locate_is_cropped_to_the_declared_workspace_or_the_seed() -> None:
    """#418 restock: the whole 1920x1080 head frame squashed to 640x640 left a carton ~40
    px wide and omdet found it in ~24 % of locates. A locate now carries the projected
    search region (the query's seed, else the grasp declaration's workspace box) padded by
    ``LOCATE_ROI_PAD``, normalised to the image, so the locator detects on that crop."""
    from openral_core import PlaceRegion, Pose6D
    from openral_world_state.object_tracker.fit import project_box
    from openral_world_state.object_tracker.tracker import LOCATE_ROI_PAD

    x, y = _RIG.centre_xy
    region = PlaceRegion(
        frame_id=_RIG.frame,
        pose=Pose6D(xyz=(x, y, _RIG.support_z + 0.05), quat_xyzw=(0, 0, 0, 1), frame_id=_RIG.frame),
        half_extents=(0.15, 0.12, 0.08),
    )
    depth, _ = render([_BANANA], _RIG)
    frame = CameraFrame(_RIG.name, 1, depth, _RIG.k, _RIG.t, np.zeros(depth.shape, np.uint8))

    tr = _tracker()  # no seed, no region: the whole frame
    (req,) = tr.feed(frame, grid=None, grid_stamp_ns=1, wall_s=0.0).requests
    assert req.service == "locate_in_view" and req.roi_norm_xyxy is None

    tr = _tracker()
    tr.search_region = region
    (req,) = tr.feed(frame, grid=None, grid_stamp_ns=1, wall_s=0.0).requests
    rect = project_box(region, _RIG.k, _RIG.t)
    assert rect is not None and req.roi_norm_xyxy is not None
    (c0, r0, c1, r1), _ = rect
    pw, ph = LOCATE_ROI_PAD * (c1 - c0), LOCATE_ROI_PAD * (r1 - r0)
    w, h = _RIG.k.width, _RIG.k.height
    expected = (max(c0 - pw, 0) / w, max(r0 - ph, 0) / h, min(c1 + pw, w) / w, min(r1 + ph, h) / h)
    assert np.allclose(req.roi_norm_xyxy, expected)
    assert 0.0 <= req.roi_norm_xyxy[0] < req.roi_norm_xyxy[2] <= 1.0


def test_a_fixed_frame_seed_searches_where_it_was_re_expressed_or_in_the_workspace() -> None:
    """#631: a recalled memory node's seed is in ``map``. The locate crops to the query's
    grid-frame ``within`` (the session's re-expressed seed); with none it keeps the workspace
    crop, never losing every crop to a box in another frame."""
    from openral_core import PlaceRegion, Pose6D

    x, y = _RIG.centre_xy

    def box(frame: str, half: float) -> PlaceRegion:
        p = Pose6D(xyz=(x, y, _RIG.support_z + 0.05), quat_xyzw=(0, 0, 0, 1), frame_id=frame)
        return PlaceRegion(frame_id=frame, pose=p, half_extents=(half, half, 0.08))

    depth, _ = render([_BANANA], _RIG)
    frame = CameraFrame(_RIG.name, 1, depth, _RIG.k, _RIG.t, np.zeros(depth.shape, np.uint8))
    seeded = _QUERY.model_copy(update={"seed": box("map", 0.05)})

    def roi(within: PlaceRegion | None) -> tuple[float, float, float, float] | None:
        tr = ObjectTracker(_RIG.frame, TrackerParams(search_start_s=5.0, search_max_s=60.0))
        tr.open_query("g", "q0", seeded, "obj:banana@0", stamp_ns=0, within=within)
        tr.search_region = box(_RIG.frame, 0.15)
        (req,) = tr.feed(frame, grid=None, grid_stamp_ns=1, wall_s=0.0).requests
        return req.roi_norm_xyxy

    scoped, workspace = roi(box(_RIG.frame, 0.05)), roi(None)
    assert scoped is not None and workspace is not None
    assert scoped[2] - scoped[0] < workspace[2] - workspace[0], "the scope's tighter crop"
    assert roi(box("map", 0.05)) == workspace, "an unresolved scope keeps the workspace crop"


def test_a_querys_locate_region_crops_its_own_locate_and_no_other() -> None:
    """``ObjectQuery.locate_region`` (the tote the targets start in) is that query's crop,
    tighter than the workspace; a query without one keeps the workspace crop, and a region in
    another frame than the grid's crops nothing (the workspace crop stands)."""
    from openral_core import PlaceRegion, Pose6D

    x, y = _RIG.centre_xy

    def box(frame: str, half: float) -> PlaceRegion:
        p = Pose6D(xyz=(x, y, _RIG.support_z + 0.05), quat_xyzw=(0, 0, 0, 1), frame_id=frame)
        return PlaceRegion(frame_id=frame, pose=p, half_extents=(half, half, 0.08))

    depth, _ = render([_BANANA], _RIG)
    frame = CameraFrame(_RIG.name, 1, depth, _RIG.k, _RIG.t, np.zeros(depth.shape, np.uint8))

    def roi(region: PlaceRegion | None) -> tuple[float, float, float, float] | None:
        tr = ObjectTracker(_RIG.frame, TrackerParams(search_start_s=5.0, search_max_s=60.0))
        query = _QUERY.model_copy(update={"locate_region": region})
        tr.open_query("g", "q0", query, "obj:banana@0", stamp_ns=0)
        tr.search_region = box(_RIG.frame, 0.15)
        (req,) = tr.feed(frame, grid=None, grid_stamp_ns=1, wall_s=0.0).requests
        return req.roi_norm_xyxy

    tote, workspace = roi(box(_RIG.frame, 0.05)), roi(None)
    assert tote is not None and workspace is not None
    assert tote[2] - tote[0] < workspace[2] - workspace[0], "the tote's tighter crop"
    assert roi(box("map", 0.05)) == workspace, "an off-frame region keeps the workspace crop"


def test_a_locate_asks_for_the_label_and_its_synonyms() -> None:
    """``ObjectQuery.synonyms`` ride the locate as one comma-separated class list (OmDet
    splits on commas), the label first; without synonyms the prompt is the label."""
    tr = ObjectTracker(_RIG.frame)
    q = _QUERY.model_copy(update={"synonyms": ("plantain", "yellow fruit")})
    tr.open_query("g", "q0", q, "obj:banana@0", stamp_ns=0)
    depth, _ = render([_BANANA], _RIG)
    frame = CameraFrame(_RIG.name, 1, depth, _RIG.k, _RIG.t, np.zeros(depth.shape, np.uint8))
    (req,) = tr.feed(frame, grid=None, grid_stamp_ns=1, wall_s=0.0).requests
    assert req.prompt == "banana, plantain, yellow fruit" and req.label == "banana"
    (plain,) = _tracker().feed(frame, grid=None, grid_stamp_ns=1, wall_s=0.0).requests
    assert plain.prompt == "banana"


def test_every_resolved_query_keeps_locating_at_a_modest_rate() -> None:
    """#418 (user, 2026-10-17): detection runs for the whole goal, so an object that only
    becomes visible later (orange_3 once the arm moves) is still picked up. A RESOLVED query
    is due again once ``continuous_locate_s`` of source time has passed since it was last
    served (a count-all one keeps its every-turn detection); an open query is always due."""
    from openral_core import ObjectQueryStatus
    from openral_world_state.object_tracker.grounding import QueryBook

    book = QueryBook(search_start_s=5.0, search_max_s=60.0, continuous_s=2.0)
    one = ObjectQuery(label="plate", count="one", role=ObjectRole.DESTINATION)
    book.open("g", "q0", one, "obj:plate@0", stamp_ns=0)
    book.open("g", "q1", _QUERY, "obj:banana@0", stamp_ns=0)
    plate = book.get("g", "q0")
    assert plate is not None
    plate.status, plate.last_served_ns = ObjectQueryStatus.RESOLVED, 10 * _S
    assert [q.query.label for q in book.due(now_ns=11 * _S)] == ["banana"]
    assert [q.query.label for q in book.due(now_ns=12 * _S)] == ["banana", "plate"]


def test_a_locate_asks_down_to_the_tracker_threshold_and_low_score_prompts_are_logged(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """#418 restock: OmDet scored every carton 0.15-0.29 at head_zed's raster, under the
    locator's own 0.30, so nothing grounded. A locate box is only a prompt (SAM, the
    containing fit and map confirmation are the filters), so the tracker asks the locator
    down to ``TrackerParams.locate_min_score`` (0.15), and a track a prompt under
    ``LOW_PROMPT_SCORE`` (0.30) grounded says so at INFO, with its score, when confirmed."""
    logs = _recorded(monkeypatch)
    tr = _tracker()
    depth, labels = render([_BANANA], _RIG)
    frame = CameraFrame(_RIG.name, 1, depth, _RIG.k, _RIG.t, np.zeros(depth.shape, np.uint8))
    grid = grid_from_depth(depth, _RIG)
    (req,) = tr.feed(frame, grid=grid, grid_stamp_ns=1, wall_s=0.0).requests
    assert req.service == "locate_in_view" and req.min_score == 0.15
    # Answer the locate with the banana's box at 0.2 and let the rest run.
    box = answer(req, labels).boxes_xyxy
    res = TrackerResult(req.request_id, boxes_xyxy=box, box_scores=(0.2,) * len(box))
    out = tr.feed(frame, grid=grid, grid_stamp_ns=1, wall_s=0.6, results=[res])
    wall = 0.6
    for _ in range(6):
        if not out.requests:
            break
        wall += 0.6
        out = tr.feed(frame, grid=grid, grid_stamp_ns=1, wall_s=wall,
                      results=[answer(out.requests[0], labels)])  # fmt: skip
    (track,) = tr.store.all()
    assert track.status is TrackStatus.TENTATIVE, "a low-score prompt: one grid is not enough"
    for stamp in (2, 3):  # fresh grids: the run reaches low_score_confirm_grids (3)
        wall += 0.6
        out = tr.feed(frame, grid=grid, grid_stamp_ns=stamp, wall_s=wall,
                      results=[answer(r, labels) for r in out.requests])  # fmt: skip
    (track,) = tr.store.all()
    assert track.status is TrackStatus.CONFIRMED
    (event,) = [e for e in logs if e["event"] == "object_tracker.low_score_prompt_confirmed"]
    assert event["log_level"] == "info" and event["score"] == 0.2 and event["grids"] == 3
    assert event["object_id"] == track.object_id


def test_catalog_block_invalidates_resolved_query_and_escalates_immediately() -> None:
    tr, wall = _tracker(), 0.0
    for n in range(3):
        out, wall = step(tr, _RIG, [_BANANA], stamp_ns=(n + 1) * _S // 2, wall_s=wall + 1)
    assert tr.queries.ready("g")
    [track] = out.tracked.objects
    blocked = frozenset({track.object_id})
    events = tr.queries.update(out.tracked.objects, now_ns=2 * _S, blocked_ids=blocked)
    assert [event.kind for event in events] == ["unresolved"]
    assert not tr.queries.ready("g")
    assert tr.queries.update(out.tracked.objects, now_ns=2 * _S + 1, blocked_ids=blocked) == []
    tr.queries.update(out.tracked.objects, now_ns=3 * _S)
    assert tr.queries.ready("g")


def test_a_context_query_never_found_never_escalates() -> None:
    """A neighbour never found is no reason to search, nor to end the goal (an exhausted
    escalation does): CONTEXT queries ground what they can and stay quiet."""
    tr = ObjectTracker(_RIG.frame, TrackerParams(search_start_s=5.0, search_max_s=60.0))
    tr.open_query("g", "c0", ObjectQuery(label="carton", count="all", role=ObjectRole.CONTEXT),
                  "obj:banana@0", stamp_ns=0)  # fmt: skip
    wall, kinds = 0.0, []
    for n in range(0, 62):
        out, wall = step(tr, _RIG, [], stamp_ns=n * _S, wall_s=wall + 1)
        kinds += [e.kind for e in out.escalations]
    assert kinds == []
    query = tr.queries.get("g", "c0")
    assert query is not None and query.status is ObjectQueryStatus.UNRESOLVED


def test_a_seeded_context_query_is_located_in_its_seed_not_point_prompted() -> None:
    """Spark R288/R289 (2026-10-23): point prompts on a tote's raised tops masked its walls
    as "carton"; a CONTEXT query's seed crops the detector, whose box is the class evidence."""
    from openral_core import PlaceRegion, Pose6D

    tr = ObjectTracker(_RIG.frame, TrackerParams(search_start_s=5.0, search_max_s=60.0))
    x, y = _RIG.centre_xy
    seed = PlaceRegion(
        frame_id=_RIG.frame,
        half_extents=(0.15, 0.15, 0.10),
        pose=Pose6D(xyz=(x, y, _RIG.support_z + 0.05), quat_xyzw=(0, 0, 0, 1), frame_id=_RIG.frame),
    )
    q = ObjectQuery(label="carton", count="all", role=ObjectRole.CONTEXT, seed=seed)
    tr.open_query("g", "c0", q, "obj:banana@0", stamp_ns=0)
    depth, _ = render([_BANANA], _RIG)
    frame = CameraFrame(_RIG.name, 1, depth, _RIG.k, _RIG.t, np.zeros(depth.shape, np.uint8))
    out = tr.feed(frame, grid=grid_from_depth(depth, _RIG), grid_stamp_ns=1, wall_s=1.0)
    [req] = out.requests
    assert req.service == "locate_in_view" and req.seed_cell is None
    assert req.roi_norm_xyxy is not None, "cropped to the seed"


def test_a_target_query_prompts_through_a_context_track_and_retires_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A context track never hides the target from its named query (pro#51 restock, arms out
    of view, q5090 2026-11-10): the "carton" query boxed the target first, every "stock
    object" prompt skipped its cells, masked the tote wall behind it, and the grasp found the
    carton's box stale. The target query's prompt lands on the carton; its fit retires the
    context track."""
    from openral_core import PlaceRegion, Pose6D, TrackStatus

    from tests.unit._tracker_scenes import box

    x, y = _RIG.centre_xy
    z0 = _RIG.support_z
    carton = box((x, y, z0 + 0.04), (0.04, 0.025, 0.04), 0.0)
    wall = box((x + 0.075, y, z0 + 0.06), (0.006, 0.06, 0.06), 0.0)  # inside the target's seed
    tr = ObjectTracker(_RIG.frame)
    ctx = ObjectQuery(label="carton", count="all", role=ObjectRole.CONTEXT)
    tr.open_query("g", "c0", ctx, "obj:carton@0", stamp_ns=0)
    wall_s = 0.0
    for n in range(1, 4):
        _, wall_s = step(tr, _RIG, [carton], stamp_ns=n, wall_s=wall_s + 1.0)
    (context,) = [o for o in tr.store.all() if o.status is not TrackStatus.LOST]
    assert context.role is ObjectRole.CONTEXT
    seed = PlaceRegion(
        frame_id=_RIG.frame,
        pose=Pose6D(xyz=(x, y, z0 + 0.04), quat_xyzw=(0, 0, 0, 1), frame_id=_RIG.frame),
        half_extents=(0.086, 0.069, 0.085),
    )
    target = ObjectQuery(label="stock object", count="one", role=ObjectRole.TARGET, seed=seed)
    tr.open_query("g", "q0", target, "obj:stock_object@0", stamp_ns=0)
    logs = _recorded(monkeypatch)
    depth, labels = render([carton, wall], _RIG)
    frame = CameraFrame(_RIG.name, 10, depth, _RIG.k, _RIG.t, np.zeros(depth.shape, np.uint8))
    grid = grid_from_depth(depth, _RIG, shift_z=0.5 * 0.015)
    req = None
    for _ in range(8):  # the first request may be the context track's refresh: answer it
        wall_s += 1.0
        out = tr.feed(frame, grid=grid, grid_stamp_ns=10, wall_s=wall_s)
        req = next((r for r in out.requests if r.label == "stock object"), None)
        if req is not None:
            break
        tr.feed(frame, grid=grid, grid_stamp_ns=10, wall_s=wall_s,
                results=[answer(r, labels) for r in out.requests[:1]])  # fmt: skip
    assert req is not None
    assert req.service == "segment_in_view" and req.point_uv is not None
    assert labels[int(req.point_uv[1]), int(req.point_uv[0])] == 1, "prompted on the carton"
    tr.feed(frame, grid=grid, grid_stamp_ns=10, wall_s=wall_s, results=[answer(req, labels)])
    for n in range(11, 15):
        _, wall_s = step(tr, _RIG, [carton, wall], stamp_ns=n, wall_s=wall_s + 1.0,
                         shift_z=0.5 * 0.015)  # fmt: skip
    tracks = {o.object_id: o for o in tr.store.all()}
    (named,) = [o for o in tracks.values() if o.label == "stock object"]
    assert named.status is TrackStatus.CONFIRMED, tracks
    assert abs(named.box.pose.xyz[0] - x) < 0.02 and abs(named.box.pose.xyz[1] - y) < 0.02
    assert tracks[context.object_id].status is TrackStatus.LOST
    retired = [e for e in logs if e["event"] == "object_tracker.context_duplicate_retired"]
    assert len(retired) == 1, "retired once: a context refit never revives it"


def test_a_grasped_track_stays_an_instance_outside_the_search_box() -> None:
    """``within`` scopes which object is grasped, not where it is carried (review of #621):
    a lifted carton leaving the tote's box keeps its query RESOLVED, and its release outside
    the box still seeds the search prior."""
    from openral_core import PlaceRegion, Pose6D
    from openral_world_state.object_tracker.grounding import QueryBook

    from tests.unit._object_tracker_fixtures import track

    box = PlaceRegion(
        frame_id="b",
        pose=Pose6D(xyz=(0.5, 0.0, 0.4), quat_xyzw=(0, 0, 0, 1), frame_id="b"),
        half_extents=(0.08, 0.08, 0.08),
    )
    book = QueryBook(search_start_s=5.0, search_max_s=60.0)
    query = ObjectQuery(label="orange", count="one", role=ObjectRole.TARGET)
    book.open("g", "q0", query, "obj:orange@1", stamp_ns=0, within=box)
    lifted = np.array([0.5, 0.0, 0.7])  # 30 cm above the tote: outside the box
    elsewhere = track("o2", "b", lifted, (0.03, 0.03, 0.03))
    book.update([elsewhere], now_ns=_S)
    q = book.get("g", "q0")
    assert q is not None
    assert q.status.value == "unresolved", "unbound: gated"
    held = elsewhere.model_copy(update={"object_id": "o1", "status": TrackStatus.BOUND})
    book.update([held], now_ns=2 * _S)
    assert q.status.value == "resolved"
    book.note_released(held.model_copy(update={"status": TrackStatus.RELEASED}))
    assert q.prior is not None and q.prior.pose.xyz[2] > 0.5
