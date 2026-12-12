"""A late ATTACH binds the track at the hand pose of the hold's start (#418, WP C).

The policy lifts within a fraction of a second of the jaw settling; the ATTACH (the HAL's
trigger or the stalled-jaw dwell) lands after the object has begun to move and its track has
been split or lost. Real manifests, the real tracker core, the SO-101 hold configuration.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray
from openral_core import ObjectRole, TrackStatus
from openral_world_state.object_tracker.binding import BindOutcome, GraspBinder, _t
from openral_world_state.object_tracker.session import TrackerSession, TrackingMode

from tests.unit._object_tracker_fixtures import ROBOTS, arm_at_hold
from tests.unit.test_object_tracker_binding import _grid, _hand_step
from tests.unit.test_object_tracker_session import _derived_session, _mint

# The session logs through structlog; ``cap`` (tests/unit/conftest.py) pins the module logger to
# the capture pipeline so a later test that asserts on those logs still sees them.
pytestmark = pytest.mark.usefixtures("cap")

_S = 1_000_000_000
_HZ = 15


def _cube(
    centre: NDArray[np.float64], half: float = 0.024, step: float = 0.005
) -> NDArray[np.float64]:
    g = np.arange(-half, half + 1e-9, step)
    return np.stack(np.meshgrid(g, g, g), -1).reshape(-1, 3) + centre


def _run(
    robot: str,
    *,
    lift_m: float,
    follows: bool,
    status: TrackStatus = TrackStatus.SPLIT,
    confirmed_ago_s: float = 0.0,
    fit_ago_s: float = 0.0,
    provisional: bool = False,
    max_age_s: float = 2.0,
    lift_at: int = 6,
    box_half: tuple[float, float, float] | None = None,
    role: ObjectRole = ObjectRole.TARGET,
) -> tuple[TrackerSession, GraspBinder, NDArray[np.float64], dict[str, float]]:
    """Hold, lift by ``lift_m`` from sample ``lift_at``, keep the jaw stalled until the read."""
    binder, q, centre = arm_at_hold(robot)
    joint, _, jaw = ROBOTS[robot]
    s = _derived_session(robot, max_age_s=max_age_s)
    oid = _mint(s, centre)
    t0 = 10 * _S
    track = s.tracker.store.get(oid)
    assert track is not None
    box = track.box.model_copy(update={"half_extents": box_half}) if box_half else track.box
    s.tracker.store.replace(
        track.model_copy(
            update={
                "box": box,
                "role": role,
                "status": status,
                "provisional": provisional,
                "last_fit_stamp_ns": t0 - int(fit_ago_s * _S),
                "last_confirmed_stamp_ns": t0 - int(confirmed_ago_s * _S),
            }
        )
    )
    q_up = _hand_step(binder, robot, q, lift_m) if lift_m > 0 else q
    t_hold = binder.hand.t_frame_from_attach(binder.frame_id, q)
    t_now = binder.hand.t_frame_from_attach(binder.frame_id, q_up)
    carried = (t_now @ np.linalg.inv(t_hold))[:3, :3] @ centre + (t_now @ np.linalg.inv(t_hold))[
        :3, 3
    ]
    where = carried if follows else centre
    lo = np.floor((centre - 0.3) / 0.015) * 0.015
    s.on_grid(_grid(binder.frame_id, _cube(where), lo, 60), t0)
    s.on_jaw_command(joint, 0.10, t0)
    closed = s._stall[joint].closed
    opened = jaw + (0.5 if jaw >= closed else -0.5)  # the jaw closes into the hold
    s.on_joint_state({**q, joint: opened}, t0 - int(_S / _HZ))
    for i in range(14):
        wobble = 0.02 * (1 if i % 2 else -1)
        s.on_joint_state(
            {**(q if i < lift_at else q_up), joint: jaw + wobble}, t0 + int(i * _S / _HZ)
        )
    return s, s.binders[joint], carried, q_up


@pytest.mark.parametrize("status", [TrackStatus.SPLIT, TrackStatus.LOST, TrackStatus.OCCLUDED])
def test_a_late_attach_binds_the_track_at_the_hold_pose_and_carries_it(status: TrackStatus) -> None:
    s, binder, carried, q_up = _run("so101_follower", lift_m=0.05, follows=True, status=status)
    assert binder.held is not None and binder.held.outcome is BindOutcome.TRACKED
    pose = binder.object_pose(q_up)  # the payload follows the hand to where the object went
    assert np.allclose(pose.xyz, carried, atol=1e-6), (pose.xyz, carried)
    [oid] = binder.held.candidates
    assert s.tracker.store.get(oid).status is TrackStatus.BOUND  # type: ignore[union-attr]


def test_a_lift_before_the_jaw_settles_binds_from_the_last_pose_in_the_box(cap: Any) -> None:
    """2026-10-22, Spark R117 / R121: the policy lifts while the jaw still settles, so at the
    stall the pinch is above the box; the grasp pose is the newest one before it in the box.
    The hold dates from where the jaw entered it (restock bench 2026-10-31), the grasp pose."""
    s, binder, carried, q_up = _run("so101_follower", lift_m=0.05, follows=True, lift_at=2)
    hold_ns = s._stall[ROBOTS["so101_follower"][0]].hold_since_ns
    assert hold_ns == 10 * _S  # the first held sample, before the lift
    assert binder.held is not None and binder.held.outcome is BindOutcome.TRACKED
    assert not cap.named("object_tracker.late_attach_skipped")
    np.testing.assert_allclose(binder.object_pose(q_up).xyz, carried, atol=1e-6)


def test_a_loose_containing_box_binds_on_the_objects_own_cells() -> None:
    """2026-10-22, Spark R129-R146: a banana's 28 x 18 cm containing box needs 113 occupied
    cells under a footprint rule, a carried banana shows ~30; the carried box is checked
    against the cells the track's last fit saw, above its support."""
    _, binder, carried, q_up = _run(
        "so101_follower", lift_m=0.05, follows=True, box_half=(0.12, 0.08, 0.024)
    )
    assert binder.held is not None and binder.held.outcome is BindOutcome.TRACKED
    np.testing.assert_allclose(binder.object_pose(q_up).xyz, carried, atol=1e-6)


def test_a_late_bind_does_not_wait_on_the_map() -> None:
    """2026-10-22, Spark R129-R156: the self-filter hides a held object and the map clears its
    old cells late, so the map is no evidence either way at the bind; the camera's in-hand fits
    release a wrong one (``test_two_in_hand_fits_away_from_the_hand_release_the_payload``)."""
    _, binder, _, _ = _run("so101_follower", lift_m=0.05, follows=False)
    assert binder.held is not None and binder.held.outcome is BindOutcome.TRACKED


def test_a_hand_that_travelled_far_since_the_hold_binds_nothing_late() -> None:
    _, binder, _, _ = _run("so101_follower", lift_m=0.3, follows=True, lift_at=2)
    assert (
        binder.held is not None and binder.held.outcome is not BindOutcome.TRACKED
    )  # a fallback bind


def test_an_ordinary_lift_before_a_late_attach_still_binds_late() -> None:
    """Spark R302 (2026-10-23): a 15 cm lift before the ATTACH skipped the late bind at the
    old 12 cm cap and bound the pinch fallback."""
    _, binder, _, _ = _run("so101_follower", lift_m=0.11, follows=True)  # ~0.14 m of pinch
    assert binder.held is not None and binder.held.outcome is BindOutcome.TRACKED


def test_a_fast_lift_before_the_stall_read_still_binds_late() -> None:
    """Restock scene 08 (2026-11-01): the policy lifted 21 cm in 1 s while the jaw still crept
    closed on the carton, the stall read fired after the lift and the old 18 cm cap bound the
    pinch fallback."""
    _, binder, _, _ = _run("so101_follower", lift_m=0.165, follows=True, lift_at=2)
    assert binder.held is not None and binder.held.outcome is BindOutcome.TRACKED


def test_fresh_fit_can_late_bind_even_when_map_confirmation_is_old() -> None:
    s, binder, carried, q_up = _run(
        "so101_follower",
        lift_m=0.05,
        follows=True,
        confirmed_ago_s=5.0,
        fit_ago_s=0.0,
    )
    [track] = s.tracker.store.all()
    assert track.last_confirmed_stamp_ns < 10 * _S
    assert binder.held is not None and binder.held.outcome is BindOutcome.TRACKED
    np.testing.assert_allclose(binder.object_pose(q_up).xyz, carried, atol=1e-6)


def test_fresh_map_confirmation_does_not_make_an_old_fit_eligible_for_late_binding(
    cap: Any,
) -> None:
    _, binder, _, _ = _run(
        "droid_franka_robotiq",
        lift_m=0.05,
        follows=True,
        status=TrackStatus.SPLIT,
        confirmed_ago_s=0.0,
        fit_ago_s=5.0,
    )
    assert binder.held is not None and binder.held.outcome is not BindOutcome.TRACKED
    [event] = cap.named("object_tracker.late_attach_skipped")
    assert event["why"] == "stale_fit"


def test_an_occluded_target_confirmed_by_the_map_late_binds_on_an_old_fit() -> None:
    """Restock bench 2026-10-31: under the hand the camera cannot refit the target, so its fit
    was 2.6-11 s old at the late bind while the map confirmed its cells 0.0-0.17 s before; the
    late bind refused (``stale_fit``) and the payload fell back to the pinch box, 4 of 4 times.
    The late bind reads freshness as the bind does: an OCCLUDED target counts the map."""
    _, binder, carried, q_up = _run(
        "droid_franka_robotiq",
        lift_m=0.05,
        follows=True,
        status=TrackStatus.OCCLUDED,
        confirmed_ago_s=0.1,
        fit_ago_s=5.0,
    )
    assert binder.held is not None and binder.held.outcome is BindOutcome.TRACKED, binder.held
    np.testing.assert_allclose(binder.object_pose(q_up).xyz, carried, atol=1e-6)


def test_an_occluded_context_track_needs_a_fresh_fit_to_late_bind(cap: Any) -> None:
    _, binder, _, _ = _run(
        "droid_franka_robotiq",
        lift_m=0.05,
        follows=True,
        status=TrackStatus.OCCLUDED,
        confirmed_ago_s=0.1,
        fit_ago_s=5.0,
        role=ObjectRole.CONTEXT,
    )
    assert binder.held is not None and binder.held.outcome is not BindOutcome.TRACKED
    [event] = cap.named("object_tracker.late_attach_skipped")
    assert event["why"] == "stale_fit"


def test_a_lost_track_that_never_confirmed_is_not_revived_by_a_late_attach() -> None:
    """Restock bench_fix_08 (2026-10-31): a generic "carton" query minted over the target,
    never confirmed (``cover_already_tracked``), went LOST; the late bind revived it OCCLUDED
    and it tied with the target (bound ambiguous). Never confirmed: never its own cells."""
    s, binder, _, _ = _run(
        "so101_follower", lift_m=0.05, follows=True, status=TrackStatus.LOST, confirmed_ago_s=10.0
    )
    [track] = s.tracker.store.all()
    assert track.last_confirmed_stamp_ns == 0
    assert track.status is TrackStatus.LOST
    assert binder.held is not None and binder.held.outcome is not BindOutcome.TRACKED


def test_stale_late_fit_is_excluded_from_normal_attach_fallback(cap: Any) -> None:
    _, binder, _, _ = _run(
        "droid_franka_robotiq",
        lift_m=0.0,
        follows=True,
        status=TrackStatus.SPLIT,
        fit_ago_s=1.6,
        max_age_s=5.0,
    )
    assert binder.held is not None and binder.held.outcome is not BindOutcome.TRACKED
    [event] = cap.named("object_tracker.late_attach_skipped")
    assert event["why"] == "stale_fit"


def test_a_provisional_track_binds_late_as_a_provisional_payload_carried_with_the_hand() -> None:
    """Restock tracks are fitted through the robot (provisional): the late bind keeps that rule."""
    s, binder, carried, q_up = _run("so101_follower", lift_m=0.05, follows=True, provisional=True)
    assert binder.held is not None and binder.held.outcome is BindOutcome.PROVISIONAL
    assert set(binder.held.candidates) <= s._held_ids()  # never aged
    t_obj = binder.hand.t_frame_from_attach(binder.frame_id, q_up) @ _t(
        binder.held.attachment.pose_in_link
    )
    near = min(
        np.linalg.norm((t_obj @ _t(p.pose_in_object))[:3, 3] - carried)
        for p in binder.held.attachment.primitives
    )
    assert near < 0.05, (
        near
    )  # the measured box rides with the hand: a primitive sits at the carried object


def test_a_chattering_command_does_not_rebind_the_held_payload(cap: Any) -> None:
    """2026-10-22, Spark R157: an opening command unlatched the stall detector, the same hold
    read again as a derived ATTACH, and each one released and rebound the payload (~2 s)."""
    s, binder, _, q_up = _run("so101_follower", lift_m=0.05, follows=True)
    joint, _, jaw = ROBOTS["so101_follower"]
    held = binder.held
    assert held is not None and held.outcome is BindOutcome.TRACKED
    t = 12 * _S
    s.on_jaw_command(joint, 1.5, t)  # the policy's chatter: open ...
    s.on_jaw_command(joint, 0.10, t + 1)  # ... and closed again, the jaw never moved
    for i in range(20):
        wobble = 0.02 * (1 if i % 2 else -1)
        s.on_joint_state({**q_up, joint: jaw + wobble}, t + int(i * _S / _HZ))
    assert binder.held is held, "the same hold, not a rebind"
    assert not cap.named("object_tracker.released")


def test_the_squeeze_shadow_logs_once_per_hold(cap: Any) -> None:
    """Review of #792: a jaw that closes onto its command (the object slipped) leaves the
    binding held with the let-go read standing; the shadow logs that hold once, not per
    sample, or the A/B counts every frame as a release."""
    s, binder, _, q_up = _run("so101_follower", lift_m=0.05, follows=True)
    joint, _, jaw = ROBOTS["so101_follower"]
    assert binder.held is not None
    t = 12 * _S
    s.on_jaw_command(joint, jaw, t)  # the command meets the jaw: the pads no longer squeeze
    for i in range(40):
        s.on_joint_state({**q_up, joint: jaw}, t + int(i * _S / _HZ))
    assert s._stall[joint].let_go_ns is not None and binder.held is not None
    assert len(cap.named("object_tracker.squeeze_release")) == 1


def test_the_place_region_is_the_one_grounded_destination_while_a_payload_is_held() -> None:
    """2026-10-22, Spark R148-R156: the HAL's flat-support producer never armed over a bowl;
    in tracking the tracker publishes the declaration, so its region is the DESTINATION
    track's box, stamped with its last confirmation, failing closed on doubt."""
    from openral_core import (
        FitKind,
        ObjectQuery,
        ObjectRole,
        PlaceDeclaration,
        PlaceRegion,
        Pose6D,
    )

    s, binder, carried, _ = _run("so101_follower", lift_m=0.05, follows=True)
    s.mode = TrackingMode.ON  # the destination-track path is `on` only
    joint = ROBOTS["so101_follower"][0]

    def bowl(dx: float) -> str:
        frame = s.frame_id
        pose = Pose6D(xyz=(float(carried[0]) + dx, float(carried[1]), 0.05), quat_xyzw=(0, 0, 0, 1),
                      frame_id=frame)  # fmt: skip
        t = s.tracker.store.mint(
            label="bowl", role=ObjectRole.DESTINATION, declaration_key="plate@1",
            box=PlaceRegion(frame_id=frame, pose=pose, half_extents=(0.08, 0.08, 0.04)),
            tight=(), fit_kind=FitKind.SILHOUETTE_CONE, support_z=0.01, support_ref="map",
            floor_z=0.01, visible_cells=20, occupied_cells=18, last_fit_stamp_ns=5,
            last_confirmed_stamp_ns=11 * _S,
        )  # fmt: skip
        s.tracker.store.replace(t.model_copy(update={"status": TrackStatus.CONFIRMED}))
        return t.object_id

    query = ObjectQuery(label="bowl", count="one", role=ObjectRole.DESTINATION)
    s.on_place_declaration(
        PlaceDeclaration(
            target_id="obj:bowl", timeout_s=60.0, stamp_ns=10 * _S, destination_query=query
        )
    )
    oid = bowl(0.3)
    region = s.place_region()
    assert region is not None and region.stamp_ns == 11 * _S
    assert region.pose == s.tracker.store.get(oid).box.pose  # type: ignore[union-attr]
    assert region.evidence_ref.startswith(f"tracked:{oid}|")
    bowl(0.6)
    assert s.place_region() is None, "two bowls, the payload over neither: not the tracker's guess"
    # Review of afff4f9be: a spurious second DESTINATION left no region at all; the one the
    # carried payload is over is where it is being placed.
    under = bowl(0.0)
    region = s.place_region()
    assert region is not None and region.evidence_ref.startswith(f"tracked:{under}|")
    s.tracker.store.drop(under)
    s.tracker.store.drop(oid)
    assert s.place_region() is not None
    s._release(joint, 12 * _S)
    assert binder.held is None and s.place_region() is None, "no payload, no place"


def test_a_prompt_attach_after_the_lift_binds_from_the_grasp_pose() -> None:
    """2026-10-22, Spark R167: the HAL's ATTACH came 0.067 s after the hold read, the hand
    already lifted; the plain bind found no box at the pinch and bound the pinch fallback."""
    from openral_world_state.object_tracker.session import GraspEventKind

    binder, q, centre = arm_at_hold("so101_follower")
    joint, _, jaw = ROBOTS["so101_follower"]
    s = _derived_session("so101_follower", max_age_s=2.0)
    oid = _mint(s, centre)
    t0 = 10 * _S
    track = s.tracker.store.get(oid)
    assert track is not None
    s.tracker.store.replace(track.model_copy(update={"last_fit_stamp_ns": t0}))
    q_up = _hand_step(binder, "so101_follower", q, 0.05)
    lo = np.floor((centre - 0.3) / 0.015) * 0.015
    s.on_grid(_grid(binder.frame_id, _cube(centre), lo, 60), t0)
    s.on_jaw_command(joint, 0.10, t0)
    detector = s._stall[joint]
    i = 0
    while detector.hold_since_ns is None and i < 14:
        wobble = 0.02 * (1 if i % 2 else -1)
        s.on_joint_state({**(q if i < 2 else q_up), joint: jaw + wobble}, t0 + int(i * _S / _HZ))
        i += 1
    hold_ns = detector.hold_since_ns
    assert hold_ns is not None
    s.on_grasp_event(
        GraspEventKind.ATTACH, joint, jaw=jaw, hold=jaw, stamp_ns=hold_ns + int(_S / _HZ)
    )
    held = s.binders[joint].held
    assert held is not None and held.outcome is BindOutcome.TRACKED


def test_an_attach_with_no_hold_read_still_binds_where_the_pinch_held_the_track() -> None:
    """Spark banana R347 (2026-10-23): the HAL's ATTACH came with no stalled-jaw hold read
    (``no_hold_read``), so the bind read the pinch where the hand already was, 9.6 cm up, above
    the banana's 5 cm box: an untracked pinch payload the kernel then stopped on the banana's
    own cells. With no hold read, the ATTACH's own time is the hold: the lookback finds the
    pose of the last second whose pinch the fresh track holds, under the same travel guard."""
    from openral_world_state.object_tracker.session import GraspEventKind

    robot = "droid_franka_robotiq"
    binder, q, centre = arm_at_hold(robot)
    joint, _, jaw = ROBOTS[robot]
    s = _derived_session(robot, derive=False)  # no stall detector: no hold read
    oid = _mint(s, centre, "banana")
    t0 = 10 * _S
    track = s.tracker.store.get(oid)
    assert track is not None
    s.tracker.store.replace(track.model_copy(update={"last_fit_stamp_ns": t0}))
    q_up = _hand_step(binder, robot, q, 0.08)
    lo = np.floor((centre - 0.3) / 0.015) * 0.015
    s.on_grid(_grid(binder.frame_id, _cube(centre), lo, 60), t0)
    for i in range(12):  # 0.5 s at the hold, then lifted 8 cm
        s.on_joint_state({**(q if i < 8 else q_up), joint: jaw}, t0 + int(i * _S / _HZ))
    s.on_grasp_event(
        GraspEventKind.ATTACH, joint, jaw=jaw, hold=jaw, stamp_ns=t0 + int(11 * _S / _HZ)
    )
    held = s.binders[joint].held
    assert held is not None and held.outcome is BindOutcome.TRACKED, held
    assert held.candidates == (oid,)


def test_an_attach_stamped_just_before_the_hold_read_still_binds_from_the_lookback() -> None:
    """Spark banana R352 (2026-10-23): the stalled-jaw hold was read 67 ms after the HAL's
    ATTACH stamp, so the lag came out negative (``lag_out_of_range``) and the bind read the
    pinch where the hand already was, 12.9 cm up: untracked. A hold read after the ATTACH
    means the ATTACH is not late; its own stamp stands in, and the lookback finds the pose
    whose pinch the fresh track holds."""
    from openral_world_state.object_tracker.session import GraspEventKind

    robot = "droid_franka_robotiq"
    binder, q, centre = arm_at_hold(robot)
    joint, _, jaw = ROBOTS[robot]
    s = _derived_session(robot)
    oid = _mint(s, centre, "banana")
    t0 = 10 * _S
    track = s.tracker.store.get(oid)
    assert track is not None
    # Fitted before the grasp: the hold now dates from its first sample, t0, so an ATTACH
    # stamped one sample before it would otherwise predate the fit (``future_fit``).
    s.tracker.store.replace(track.model_copy(update={"last_fit_stamp_ns": t0 - int(0.2 * _S)}))
    q_up = _hand_step(binder, robot, q, 0.08)
    lo = np.floor((centre - 0.3) / 0.015) * 0.015
    s.on_grid(_grid(binder.frame_id, _cube(centre), lo, 60), t0)
    s.on_jaw_command(joint, 0.10, t0)
    closed = s._stall[joint].closed
    s.on_joint_state({**q, joint: jaw + (0.5 if jaw >= closed else -0.5)}, t0 - int(_S / _HZ))
    since = None
    i = 0
    while since is None:
        s.on_joint_state({**q, joint: jaw}, t0 + int(i * _S / _HZ))
        since = s._stall[joint].hold_since_ns
        i += 1
        assert i < 15
    # Lifted, before the dwell (0.3 s from the hold's first sample; the read needs 5 samples).
    s.on_joint_state({**q_up, joint: jaw}, t0 + int(0.29 * _S))
    assert s.binders[joint].held is None, "the stall has not fired yet"
    s.on_grasp_event(
        GraspEventKind.ATTACH, joint, jaw=jaw, hold=jaw, stamp_ns=since - int(_S / _HZ)
    )
    held = s.binders[joint].held
    assert held is not None and held.outcome is BindOutcome.TRACKED, held
    assert held.candidates == (oid,)


def _restock_zones() -> list[Any]:
    """The OpenArm restock shelf's declared zones (the in-tree fixture)."""
    from pathlib import Path

    import yaml
    from openral_core import PlaceZone
    from pydantic import TypeAdapter

    path = Path(__file__).parents[2] / "scenes/deploy/place_zones/openarm_restock_shelf.yaml"
    return TypeAdapter(list[PlaceZone]).validate_python(
        yaml.safe_load(path.read_text())["place_zones"]
    )


def test_a_declared_place_zone_is_the_place_region_only_while_a_payload_is_held() -> None:
    """A shelf slot no detector grounds: a declaration naming ``zone:<name>`` gets the declared
    box, stamped with the newest grid, while a payload is held; an unknown zone, a zone in
    another frame than the grid, or no payload is ``None`` (fail closed)."""
    from openral_core import PlaceDeclaration, place_zone_for_prompt

    s, binder, _, _ = _run("so101_follower", lift_m=0.05, follows=True)
    joint = ROBOTS["so101_follower"][0]
    zones = _restock_zones()
    zone = place_zone_for_prompt("restock box x3 into upper slot 2", zones)
    assert zone is not None and zone.target_id == "zone:upper_slot_2"

    def declare(target_id: str) -> None:
        s.on_place_declaration(
            PlaceDeclaration(target_id=target_id, timeout_s=60.0, stamp_ns=10 * _S)
        )

    # The fixture is in openarm_base; this session's grid is not: never applied elsewhere.
    s.place_zones = {z.target_id: z for z in zones}
    declare(zone.target_id)
    assert binder.held is not None and s.place_region() is None, "frame mismatch"
    # The same box declared in the grid's frame arms.
    frame = s.frame_id
    local = zone.model_copy(
        update={
            "region": zone.region.model_copy(
                update={
                    "frame_id": frame,
                    "pose": zone.region.pose.model_copy(update={"frame_id": frame}),
                }
            )
        }
    )
    s.place_zones = {local.target_id: local}
    region = s.place_region()
    assert region is not None
    assert region.stamp_ns == s.grid_stamp_ns > 0
    assert (region.pose, region.half_extents) == (local.region.pose, local.region.half_extents)
    assert region.evidence_ref == "declared:upper_slot_2"
    declare("zone:upper_slot_9")
    assert s.place_region() is None, "unknown zone"
    declare("surface")
    assert s.place_region() is None, "no zone, no destination query: nothing"
    declare(local.target_id)
    assert s.place_region() is not None
    s._release(joint, 12 * _S)
    assert binder.held is None and s.place_region() is None, "no payload, no place"


def test_a_map_frame_place_zone_is_re_expressed_in_the_grid_frame_at_the_grids_stamp() -> None:
    """Station mode: a shelf slot declared in ``map`` stays on the shelf while the base moves.

    The tracker re-expresses it through ``grid <- map`` at the newest grid's ``source_stamp``
    (``rebase_box``): two different base poses (translation + yaw) put the same map box at
    two different grid-frame poses, each the exact inverse-pose image. No transform at that
    stamp, or a tilted one, is no region (fail closed).
    """
    import math

    from openral_core import PlaceDeclaration, Pose6D
    from openral_core.geometry import homogeneous_from_quat_xyz

    s, binder, _, _ = _run("so101_follower", lift_m=0.05, follows=True)
    zone = _restock_zones()[0]
    slot_xyz, slot_yaw = (4.2, -1.5, 0.62), 0.4
    shelf = zone.model_copy(
        update={
            "region": zone.region.model_copy(
                update={
                    "frame_id": "map",
                    "pose": Pose6D(
                        xyz=slot_xyz,
                        quat_xyzw=(0.0, 0.0, math.sin(slot_yaw / 2), math.cos(slot_yaw / 2)),
                        frame_id="map",
                    ),
                }
            )
        }
    )
    s.place_zones = {shelf.target_id: shelf}
    s.on_place_declaration(
        PlaceDeclaration(target_id=shelf.target_id, timeout_s=60.0, stamp_ns=10 * _S)
    )
    assert binder.held is not None
    assert s.place_region() is None, "no tf2 lookup wired: never applied in another frame"

    asked: list[tuple[str, int]] = []
    base_in_map: NDArray[np.float64] = np.eye(4)

    def grid_from(frame: str, stamp_ns: int) -> NDArray[np.float64] | None:
        asked.append((frame, stamp_ns))
        return np.asarray(np.linalg.inv(base_in_map), dtype=np.float64)

    s.zone_transform = grid_from
    for xy, yaw in (((1.0, -0.5), 0.0), ((3.7, -0.9), math.pi / 2 + 0.2)):
        base_in_map = homogeneous_from_quat_xyz(
            (xy[0], xy[1], 0.0), (0.0, 0.0, math.sin(yaw / 2), math.cos(yaw / 2))
        )
        s.grid_stamp_ns += 1  # the base moved: a new grid (one region per grid stamp)
        region = s.place_region()
        assert region is not None
        assert asked[-1] == ("map", s.grid_stamp_ns), "tf2 at the grid's source stamp"
        assert region.frame_id == region.pose.frame_id == s.frame_id
        assert region.stamp_ns == s.grid_stamp_ns
        assert region.half_extents == shelf.region.half_extents
        expected = np.linalg.inv(base_in_map) @ np.array([*slot_xyz, 1.0])
        assert region.pose.xyz == pytest.approx(tuple(expected[:3]), abs=1e-9)
        qz, qw = region.pose.quat_xyzw[2], region.pose.quat_xyzw[3]
        got = 2 * math.atan2(qz, qw)
        assert math.remainder(got - (slot_yaw - yaw), 2 * math.pi) == pytest.approx(0, abs=1e-9)

    s.zone_transform = lambda frame, stamp_ns: None  # tf2 has nothing at the grid's stamp
    s.grid_stamp_ns += 1
    assert s.place_region() is None, "no transform: no region"
    tilt = 0.02  # ~1.1 deg, past the 0.5 deg bound
    s.zone_transform = lambda frame, stamp_ns: homogeneous_from_quat_xyz(
        (0.0, 0.0, 0.0), (math.sin(tilt / 2), 0.0, 0.0, math.cos(tilt / 2))
    )
    assert s.place_region() is None, "a tilted base: no region"


def test_an_unconfirmed_hold_can_be_cleared_but_a_tracked_one_cannot() -> None:
    """The reasoner's stale-hold exit (aisle m19): only a stand-in payload is dropped."""
    s, binder, _, _ = _run("so101_follower", lift_m=0.05, follows=True, provisional=True)
    assert binder.held is not None and binder.held.outcome is BindOutcome.PROVISIONAL
    oid = binder.held.attachment.object_id
    assert s.clear_unconfirmed_hold("pinch:nobody@0", 10**12) == "not held"
    assert s.clear_unconfirmed_hold(oid, 10**12) == "released"
    assert binder.held is None
    s, binder, _, _ = _run("droid_franka_robotiq", lift_m=0.05, follows=True)
    assert binder.held is not None and binder.held.outcome is BindOutcome.TRACKED
    oid = binder.held.attachment.object_id
    assert s.clear_unconfirmed_hold(oid, 10**12).startswith("refused")
    assert binder.held is not None
