"""Contract tests for the geometric-safety schemas.

Covers the typed surface added for self/world-collision checking: the
``CollisionShape`` discriminated union, ``LinkCollisionGeometry`` /
``OccupancyGridRef``, the ``CollisionEvidence``
``FailureEvidence`` variant, and the real ``robots/openarm/robot.yaml``
fixture carrying capsule/sphere link geometry + an allowed-collision matrix.

CLAUDE.md §1.11 — real schemas, real fixture under ``robots/openarm/``, no
mocks.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from openral_core import (
    BoxShape,
    CapsuleShape,
    CollisionEvidence,
    FailureEvidence,
    LinkCollisionGeometry,
    OccupancyGridRef,
    Pose6D,
    RobotDescription,
    SphereShape,
    WorldState,
)
from openral_core.schemas import JointState
from pydantic import TypeAdapter, ValidationError

_OPENARM_YAML = "robots/openarm/robot.yaml"

#: A real ``FailureTrigger.evidence_json`` captured from the C++ safety kernel's
#: REACTIVE (measured-state) collision check. Provenance + reproduction command
#: in the sibling ``.SOURCE.txt``.
_KERNEL_REACTIVE_EVIDENCE = (
    Path(__file__).parent / "fixtures" / "kernel_reactive_collision_evidence.json"
)

#: A real ``FailureTrigger.evidence_json`` captured from the same kernel's
#: PREDICTIVE (Jacobian look-ahead) check. Provenance + reproduction command in
#: the sibling ``.SOURCE.txt``.
_KERNEL_PREDICTIVE_EVIDENCE = (
    Path(__file__).parent / "fixtures" / "kernel_predictive_collision_evidence.json"
)

#: A real attached-payload collision carrying bounded producer provenance.
_KERNEL_ATTACHED_EVIDENCE = (
    Path(__file__).parent / "fixtures" / "kernel_attached_collision_evidence.json"
)


# ── CollisionShape discriminated union ────────────────────────────────────────


def test_collision_shape_discriminates_capsule_vs_sphere() -> None:
    """The ``shape`` discriminator routes embedded dicts to the right model."""
    capsule = LinkCollisionGeometry.model_validate(
        {"link_name": "link_1", "shape": {"shape": "capsule", "radius_m": 0.04, "length_m": 0.3}}
    )
    sphere = LinkCollisionGeometry.model_validate(
        {"link_name": "finger", "shape": {"shape": "sphere", "radius_m": 0.05}}
    )
    assert isinstance(capsule.shape, CapsuleShape)
    assert isinstance(sphere.shape, SphereShape)
    assert capsule.origin_xyz_rpy == (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)


def test_collision_shape_refuses_an_untagged_mapping() -> None:
    """A shape mapping without the ``shape`` tag is refused, not guessed.

    Before the discriminator, pydantic's smart union silently matched an untagged
    mapping to ``SphereShape`` — a manifest that omitted the tag got a real
    primitive nobody wrote down.
    """
    try:
        LinkCollisionGeometry.model_validate({"link_name": "link_1", "shape": {"radius_m": 0.05}})
    except ValidationError as exc:
        errors = exc.errors()
        assert len(errors) == 1, f"expected one precise error, got {len(errors)}: {errors}"
        assert errors[0]["type"] == "union_tag_not_found"
        assert errors[0]["loc"] == ("shape",)
    else:
        raise AssertionError("an untagged collision shape must not validate")


def test_collision_shape_unknown_tag_reports_one_error_naming_the_valid_tags() -> None:
    """An unknown tag yields a single error that enumerates the real tags.

    The bare union produced *six* errors here — one per (variant, field)
    mismatch — none of which said "cylinder is not a shape". The discriminator
    turns that into one error against one field.
    """
    try:
        LinkCollisionGeometry.model_validate(
            {"link_name": "link_1", "shape": {"shape": "cylinder", "radius_m": 0.05}}
        )
    except ValidationError as exc:
        errors = exc.errors()
        assert len(errors) == 1, f"expected one precise error, got {len(errors)}: {errors}"
        assert errors[0]["type"] == "union_tag_invalid"
        message = errors[0]["msg"]
        assert "cylinder" in message
        for tag in ("capsule", "sphere", "box"):
            assert tag in message, f"error should enumerate {tag!r}: {message}"
    else:
        raise AssertionError("an unknown collision shape tag must not validate")


def test_every_real_manifest_round_trips_through_the_tagged_union() -> None:
    """Every committed manifest's collision geometry survives dump → re-validate.

    The discriminator narrows what validates, so the guard that it narrowed
    onto the *published* contract and not past it is that all 11 real
    ``robots/*/robot.yaml`` manifests still load, and that each primitive
    re-validates to the very same variant after a serialization round-trip
    (CLAUDE.md §1.11 — real fixtures, no placeholders).
    """
    manifests = sorted(Path("robots").glob("*/robot.yaml"))
    assert manifests, "no robot manifests found"

    seen: set[str] = set()
    checked = 0
    for path in manifests:
        desc = RobotDescription.from_yaml(str(path))
        for geometry in desc.collision_geometry:
            reloaded = LinkCollisionGeometry.model_validate_json(geometry.model_dump_json())
            assert reloaded == geometry, f"{path}:{geometry.link_name} did not round-trip"
            assert type(reloaded.shape) is type(geometry.shape), (
                f"{path}:{geometry.link_name} re-validated to a different variant"
            )
            seen.add(geometry.shape.shape)
            checked += 1

    assert checked > 0, "no collision geometry exercised"
    # Both variants the lowering emits are represented in the committed corpus.
    # No committed manifest carries a sphere since the OpenArm's hand-written
    # finger sphere was replaced by a fitted primitive (hazard-log Entry 045);
    # the sphere variant's round-trip is pinned by the hypothesis fuzz in
    # tests/unit/test_schemas_fuzz.py (test_fuzz_sphere_shape).
    assert {"capsule", "box"} <= seen <= {"capsule", "sphere", "box"}, seen


def test_capsule_rejects_nonpositive_radius() -> None:
    """``radius_m`` is constrained ``> 0`` (CLAUDE.md §1.3 — types are the contract)."""
    try:
        CapsuleShape(radius_m=0.0, length_m=0.1)
    except ValidationError:
        pass
    else:  # pragma: no cover - the constraint must fire
        raise AssertionError("CapsuleShape accepted radius_m=0.0")


# ── CollisionEvidence through the FailureEvidence union ───────────────────────


def test_collision_evidence_dispatches_through_failure_union() -> None:
    """A ``kind="collision"`` payload decodes to ``CollisionEvidence``."""
    ev = CollisionEvidence(
        collision_kind="self",
        link_a="openarm_left_link3",
        link_b_or_object="openarm_right_link3",
        horizon_step=2,
        min_distance_m=-0.01,
    )
    decoded: FailureEvidence = TypeAdapter(FailureEvidence).validate_json(ev.model_dump_json())
    assert isinstance(decoded, CollisionEvidence)
    assert decoded.collision_kind == "self"
    assert decoded.min_distance_m == -0.01
    assert not decoded.is_reactive  # horizon_step=2 is a predicted step


def test_kernel_reactive_collision_evidence_validates() -> None:
    """A REAL kernel-emitted reactive payload (``horizon_step: -1``) validates.

    Regression: the field used to be ``Field(ge=0)``, rejecting every reactive
    (measured-state) hit — every Cartesian control mode reaches the reactive
    check first, so this always fired, and the reasoner fell back to raw-JSON
    truncation instead of a structured summary.
    """
    payload = _KERNEL_REACTIVE_EVIDENCE.read_text(encoding="utf-8").strip()
    decoded: FailureEvidence = TypeAdapter(FailureEvidence).validate_json(payload)
    assert isinstance(decoded, CollisionEvidence)
    assert decoded.collision_kind == "world"
    assert decoded.link_a == "ee"
    assert decoded.link_b_or_object == "voxel_189"
    assert decoded.horizon_step == CollisionEvidence.REACTIVE_HORIZON_STEP == -1
    assert decoded.is_reactive
    assert decoded.min_distance_m == -0.05
    # Recorded before the kernel carried its configuration: the field is a
    # backward-compatible addition, so an old payload still validates and says
    # so by being empty rather than by failing to decode.
    assert decoded.joint_positions_rad == []


def test_kernel_predictive_evidence_carries_the_configuration_it_adjudicated() -> None:
    """A REAL predictive payload carries the *predicted* configuration, exactly.

    That configuration exists nowhere else (the kernel's own damped-least-squares
    integration at its lambda/seed dt): the motivating drawer-opening run reported
    panda_link2 vs panda_link5 at -5.34 mm predicted vs +53 mm at the measured
    joints. Precision pin: the kernel serializes at ``max_digits10``; the default
    6 significant digits would round to ~1e-6 rad, i.e. mm-scale error at 1 m reach.
    """
    payload = _KERNEL_PREDICTIVE_EVIDENCE.read_text(encoding="utf-8").strip()
    decoded: FailureEvidence = TypeAdapter(FailureEvidence).validate_json(payload)
    assert isinstance(decoded, CollisionEvidence)
    assert decoded.horizon_step == 5
    assert not decoded.is_reactive
    assert decoded.joint_positions_rad == [0.29982877677088093, 1.2524345104800854]
    assert decoded.joint_names == ["j0", "j1"]
    assert decoded.sweep_min_distance_m == decoded.min_distance_m
    assert decoded.workspace_denial_reason == "not_applicable_or_exempt"
    assert decoded.workspace_contact_active is False
    assert decoded.grasp_exemption_active is False
    assert decoded.depth_is_box_bound is False
    # Not the measured seed the chunk started from — that config passed.
    assert decoded.joint_positions_rad[1] != 1.57079632679
    # Comparing parsed payload to parsed model would be a tautology (same
    # strtod rounding both sides); this asserts the recorded text differs from
    # its own 6-sig-digit rounding, proving max_digits10 precision survives.
    for value in [*decoded.joint_positions_rad, decoded.min_distance_m]:
        assert float(f"{value:.6g}") != value, (
            f"{value!r} survives a 6-significant-digit round trip, so this "
            "fixture cannot distinguish max_digits10 from the old default"
        )


def test_collision_evidence_accepts_bounded_kernel_diagnostics_and_old_records() -> None:
    """The additional kernel fields stay optional and preserve their exact semantics."""
    # Older records remain decodable with optional diagnostics absent.
    old: FailureEvidence = TypeAdapter(FailureEvidence).validate_json(
        _KERNEL_REACTIVE_EVIDENCE.read_text(encoding="utf-8").strip()
    )
    assert isinstance(old, CollisionEvidence)
    assert old.depth_is_box_bound is None
    assert old.payload_evidence_kind is None

    attached: FailureEvidence = TypeAdapter(FailureEvidence).validate_json(
        _KERNEL_ATTACHED_EVIDENCE.read_text(encoding="utf-8").strip()
    )
    assert isinstance(attached, CollisionEvidence)
    assert attached.payload_evidence_kind == "pinch_fallback"
    assert attached.payload_evidence_ref == "ambiguous:trk3,trk4"
    assert attached.joint_names == ["j0"]
    assert attached.depth_is_box_bound is False

    for invalid in (
        {"joint_names": ["j0"]},
        {"payload_evidence_kind": "pinch_fallback"},
        {"payload_evidence_ref": "missing-kind"},
        {"workspace_denial_reason": "guessed_reason"},
        # A place target is disclosed only while the place allowance is active.
        {"place_target": "shelf_2"},
        {"place_target": "shelf_2", "place_allowance_active": False},
    ):
        fields = {
            "collision_kind": "world",
            "link_a": "hand",
            "link_b_or_object": "voxel_0",
            "horizon_step": -1,
            "min_distance_m": -0.01,
            "joint_positions_rad": [0.0, 1.0],
        }
        fields.update(invalid)
        try:
            CollisionEvidence(**fields)
        except ValidationError:
            continue
        raise AssertionError(f"invalid collision diagnostics must fail validation: {invalid}")


def test_collision_evidence_rejects_below_reactive_sentinel() -> None:
    """``-1`` is the only negative ``horizon_step``; ``-2`` is still garbage."""
    try:
        CollisionEvidence(
            collision_kind="world",
            link_a="ee",
            link_b_or_object="voxel_189",
            horizon_step=-2,
            min_distance_m=-0.05,
        )
    except ValidationError:
        pass
    else:  # pragma: no cover - the constraint must fire
        raise AssertionError("CollisionEvidence accepted horizon_step=-2")


# ── WorldState world surface defaults ─────────────────────────────────────────


def test_world_state_world_surface_defaults_empty() -> None:
    """A WorldState with no obstacles has an absent world surface."""
    ws = WorldState(stamp_ns=0, joint_state=JointState(name=["j1"], position=[0.0], stamp_ns=0))
    assert ws.occupancy_grid is None


def test_occupancy_grid_validates() -> None:
    """An occupancy-grid reference validates against schema."""
    origin = Pose6D(xyz=(0.0, 0.0, 0.0), quat_xyzw=(0.0, 0.0, 0.0, 1.0), frame_id="map")
    grid = OccupancyGridRef(
        frame_id="map",
        resolution_m=0.05,
        width=200,
        height=200,
        origin=origin,
        data_topic="/map",
    )
    assert grid.width == 200


# ── Real openarm fixture ──────────────────────────────────────────────────────


def test_openarm_fixture_loads_collision_geometry() -> None:
    """``robots/openarm/robot.yaml`` parses its mesh-fitted, hull-refined link geometry."""
    desc = RobotDescription.from_yaml(_OPENARM_YAML)

    by_link = {g.link_name: g.shape for g in desc.collision_geometry}
    # Every collision-geometry link names a real link of the collision tree:
    # the kinematic chain, or a rigid link `fixed_attachments` hangs on it (the
    # torso, issue #356) — the lowering tool / authoring contract: no orphan geometry.
    chain_links = (
        {j.parent_link for j in desc.joints}
        | {j.child_link for j in desc.joints}
        | {a.child_link for a in desc.fixed_attachments}
        | {m.child_link for m in desc.mimic_joints}
    )
    assert set(by_link).issubset(chain_links)

    # Every OpenArm link is lowered as a box refined by its exact hull
    # (docs/reference/collision-geometry-review.md §8.2), the finger pair included.
    assert all(isinstance(shape, BoxShape) for shape in by_link.values())
    assert min(by_link["openarm_left_finger_pair"].half_extents_m) > 0.0  # type: ignore[union-attr]  # reason: asserted a BoxShape above
    assert all(
        g.tight_geometry is not None and g.tight_geometry.hull_vertices_m
        for g in desc.collision_geometry
    )


def test_openarm_allowed_collision_matrix_excludes_adjacent_not_cross_arm() -> None:
    """Adjacent links are allowed to touch; the two arms are not."""
    desc = RobotDescription.from_yaml(_OPENARM_YAML)
    pairs = {frozenset(p) for p in desc.allowed_collision_pairs}

    # Adjacent within an arm → excluded from self-collision.
    assert frozenset({"openarm_left_link1", "openarm_left_link2"}) in pairs
    # Cross-arm → deliberately NOT excluded, so a left-vs-right collision is caught.
    assert frozenset({"openarm_left_link3", "openarm_right_link3"}) not in pairs


# The authoritative Franka SRDF `disable_collisions` among arm links 1-7, from
# moveit_resources_panda_moveit_config/config/panda.srdf. Stable, canonical spec
# (Adjacent = directly connected; Never = proven not-in-collision across MoveIt's
# random-pose sweep). Embedded rather than parsed from /opt/ros so the test is
# self-contained — it's a known robot specification, not a fixture under test.
_PANDA_SRDF_ARM_DISABLES = frozenset(
    frozenset(p)
    for p in (
        ("panda_link1", "panda_link2"),  # Adjacent
        ("panda_link2", "panda_link3"),  # Adjacent
        ("panda_link3", "panda_link4"),  # Adjacent
        ("panda_link4", "panda_link5"),  # Adjacent
        ("panda_link5", "panda_link6"),  # Adjacent
        ("panda_link6", "panda_link7"),  # Adjacent
        ("panda_link1", "panda_link3"),  # Never
        ("panda_link1", "panda_link4"),  # Never
        ("panda_link2", "panda_link4"),  # Never
        ("panda_link2", "panda_link6"),  # Never
        ("panda_link3", "panda_link5"),  # Never
        ("panda_link3", "panda_link6"),  # Never
        ("panda_link3", "panda_link7"),  # Never
        ("panda_link4", "panda_link6"),  # Never
        ("panda_link4", "panda_link7"),  # Never
    )
)
# Pairs our model allows that the SRDF mesh model does NOT disable. Empty since
# issue #191: the one entry was `panda_link5`↔`panda_link7`, exempted because
# neither the old capsules nor the shipped boxes could separate it from an
# artifact at any margin. Both links now ship `tight_geometry` and the kernel
# re-asks that pair of the exact hulls, so it is CHECKED and the SRDF is matched
# exactly. Any divergence from the SRDF is now a bug.
_PANDA_CAPSULE_JUNCTION_EXTRAS: frozenset[frozenset[str]] = frozenset()


def test_panda_mobile_collision_fk_starts_at_the_arm_mount() -> None:
    """Both PandaMobile manifests measure joint 1 from the arm-mount ``base_link``.

    ADR-0095. ``base_link`` = RoboCasa's ``mobilebase0_support``, top of the 0.70 m
    pedestal; joint 1 is the plain Franka URDF transform. PR #103 briefly folded the
    pedestal in here too (working around a now-fixed producer-side frame bug); doing
    so again would double-count it and put capsules 0.70 m above their obstacles
    (hazard HZ-0095-1).
    """
    desc = RobotDescription.from_yaml("robots/panda_mobile/robot.yaml")
    vslam_desc = RobotDescription.from_yaml("robots/panda_mobile_vslam/robot.yaml")
    joint1 = next(joint for joint in desc.joints if joint.name == "panda_joint1")
    vslam_joint1 = next(joint for joint in vslam_desc.joints if joint.name == "panda_joint1")

    assert joint1.origin_xyz == vslam_joint1.origin_xyz == (0.0, 0.0, 0.333)


def test_panda_mobile_arms_use_matching_mesh_enclosing_obbs() -> None:
    """Both mobile Panda manifests use the same measured arm mesh bounds."""
    descriptions = [
        RobotDescription.from_yaml(path)
        for path in (
            "robots/panda_mobile/robot.yaml",
            "robots/panda_mobile_vslam/robot.yaml",
        )
    ]
    arm_geometry = [
        {
            geometry.link_name: geometry
            for geometry in desc.collision_geometry
            if geometry.link_name.startswith("panda_link")
        }
        for desc in descriptions
    ]

    assert arm_geometry[1] == arm_geometry[0]
    assert set(arm_geometry[0]) == {f"panda_link{i}" for i in range(1, 8)}
    assert all(isinstance(geometry.shape, BoxShape) for geometry in arm_geometry[0].values())


def test_panda_mobile_acm_matches_franka_srdf() -> None:
    """panda_mobile's self-collision ACM mirrors the Franka SRDF.

    Regression guard: the ACM was once re-derived independently and dropped the
    SRDF ``Never`` pairs (notably link1↔link4), which false-E-stopped a live
    robocasa pi05 episode. The allowed set among arm links must equal the SRDF
    Adjacent+Never disables, plus only the documented capsule-junction extras.
    """
    desc = RobotDescription.from_yaml("robots/panda_mobile/robot.yaml")
    arm_pairs = {
        frozenset(p)
        for p in desc.allowed_collision_pairs
        if all(link.startswith("panda_link") for link in p)
    }
    expected = _PANDA_SRDF_ARM_DISABLES | _PANDA_CAPSULE_JUNCTION_EXTRAS
    missing = expected - arm_pairs
    extra = arm_pairs - expected
    assert not missing, f"ACM is missing SRDF-disabled pairs (would false-E-stop): {missing}"
    assert not extra, f"ACM allows pairs the SRDF checks (undocumented over-permissive): {extra}"
    # The specific pair that regressed must be present.
    assert frozenset({"panda_link1", "panda_link4"}) in arm_pairs


def test_robot_description_without_collision_geometry_still_loads() -> None:
    """The new fields default empty, so a minimal manifest is unchanged (§1.6)."""
    desc = RobotDescription.from_yaml(_OPENARM_YAML)
    minimal = RobotDescription(
        name=desc.name,
        embodiment_kind=desc.embodiment_kind,
        joints=desc.joints,
        capabilities=desc.capabilities,
        safety=desc.safety,
    )
    assert minimal.collision_geometry == []
    assert minimal.allowed_collision_pairs == []
    assert minimal.assets.srdf is None


def test_collision_evidence_without_a_grid_origin_is_still_valid() -> None:
    """The disclosure is optional, and every pre-#275 producer stays valid.

    `world_grid_origin_m` names the occupancy grid a world-voxel check ran
    against, so a consumer can decode the cell index against that grid and no
    other. It is additive: a kernel that predates it emits nothing, and the
    checked-in fixtures — real captured payloads from before the field existed
    — must keep validating unchanged. A required field here would have
    invalidated every recorded stop in the ledger at a stroke.
    """
    from openral_core import CollisionEvidence

    older = CollisionEvidence(
        collision_kind="world",
        link_a="ee",
        link_b_or_object="voxel_189",
        horizon_step=-1,
        min_distance_m=-0.05,
        joint_positions_rad=[0.0, 0.0],
    )
    assert older.world_grid_origin_m is None

    disclosed = older.model_copy(update={"world_grid_origin_m": (0.0, 0.0, -0.15)})
    assert disclosed.world_grid_origin_m == (0.0, 0.0, -0.15)
    # Round-trips through the wire form the kernel actually emits.
    assert CollisionEvidence.model_validate_json(
        disclosed.model_dump_json()
    ).world_grid_origin_m == (0.0, 0.0, -0.15)


def test_a_world_voxel_stop_says_where_the_cell_is() -> None:
    """The kernel's `voxel_<n>` names no place without the grid's dimensions, which the
    evidence does not carry; `world_cell_center_m` is that cell in base_frame. Optional,
    like the origin: a kernel that predates it still decodes."""
    from openral_core import CollisionEvidence

    wire = (
        '{"kind":"collision","collision_kind":"world","link_a":"attached:pinch:left_gripper@1",'
        '"link_b_or_object":"voxel_467357","horizon_step":0,"min_distance_m":-0.01,'
        '"world_grid_origin_m":[-0.825,-0.825,-0.825],"world_cell_center_m":[0.33,0.2,-0.25],'
        '"workspace_contact_active":false,"workspace_declaration_live":true}'
    )
    decoded = CollisionEvidence.model_validate_json(wire)
    assert decoded.world_cell_center_m == (0.33, 0.2, -0.25)
    assert decoded.workspace_declaration_live is True
    older = CollisionEvidence(
        collision_kind="world",
        link_a="ee",
        link_b_or_object="voxel_189",
        horizon_step=-1,
        min_distance_m=-0.05,
    )
    assert older.world_cell_center_m is None
    assert older.workspace_declaration_live is None


def test_a_peer_stop_says_where_its_cell_is_in_either_grid() -> None:
    """#793: a peer the cameras see trips the world phase, reported as `peer` on the world
    cell (`voxel_<n>`); a peer-phase stop names `peer_voxel_<n>`. Both carry the cell's
    base-frame centre, and the reasoner gets the wait-for-the-robot hint for both."""
    from openral_core import CollisionEvidence
    from openral_reasoner.context import _reflect_on_collision

    for other in ("voxel_467357", "peer_voxel_303044"):
        wire = (
            '{"kind":"collision","collision_kind":"peer","link_a":"openarm_left_link5",'
            f'"link_b_or_object":"{other}","horizon_step":0,"min_distance_m":-0.042,'
            '"world_grid_origin_m":[-1.05,-1.05,-0.55],"world_cell_center_m":[0.41,0.62,0.9]}'
        )
        decoded = CollisionEvidence.model_validate_json(wire)
        assert decoded.world_cell_center_m == (0.41, 0.62, 0.9)
        hint = _reflect_on_collision(decoded)
        assert "another robot of this workcell" in hint
        assert "not a map position" in hint  # the cell is in the robot's base frame


def test_a_provider_stop_still_decodes_with_its_exemption_source() -> None:
    """Spark r4 (02d54f9d7): the kernel added grasp_exemption_source / _provider and the HAL's
    extra-forbidding decode dropped every provider stop's evidence (pro review)."""
    import json

    payload = json.loads(_KERNEL_PREDICTIVE_EVIDENCE.read_text(encoding="utf-8"))
    payload["grasp_exemption_source"] = "provider"
    payload["grasp_exemption_provider"] = "openral-pro-contact-exemptions/0.1.0"
    decoded: FailureEvidence = TypeAdapter(FailureEvidence).validate_json(json.dumps(payload))
    assert isinstance(decoded, CollisionEvidence)
    assert decoded.grasp_exemption_source == "provider"
    assert decoded.grasp_exemption_provider == "openral-pro-contact-exemptions/0.1.0"
    payload["grasp_exemption_source"] = "somewhere"
    with pytest.raises(ValidationError):
        TypeAdapter(FailureEvidence).validate_json(json.dumps(payload))


def test_a_provider_source_needs_its_provider_name_and_only_then() -> None:
    """``grasp_exemption_provider`` pairs with ``grasp_exemption_source="provider"`` (the
    kernel always writes both; CodeRabbit #432). Records with neither still decode."""
    import json

    payload = json.loads(_KERNEL_PREDICTIVE_EVIDENCE.read_text(encoding="utf-8"))
    adapter: TypeAdapter[FailureEvidence] = TypeAdapter(FailureEvidence)
    adapter.validate_json(json.dumps(payload))
    with pytest.raises(ValidationError):
        adapter.validate_json(json.dumps({**payload, "grasp_exemption_source": "provider"}))
    with pytest.raises(ValidationError):
        adapter.validate_json(
            json.dumps(
                {**payload, "grasp_exemption_source": "region", "grasp_exemption_provider": "p/1"}
            )
        )
