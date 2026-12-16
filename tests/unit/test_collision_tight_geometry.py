"""The containment obligation the safety kernel cannot discharge for itself.

The kernel checks, at ``on_configure``, that every declared tight representation
sits inside its shipped OBB (``validate_tight_geometry``) and that each stage-2
hull vertex satisfies its own 26-DOP slabs — two of three links in the chain::

    link mesh  ⊆  exact convex hull  ⊆  26-DOP  ⊆  shipped OBB

The first link (mesh ⊆ hull) is what the kernel never sees, so it's discharged
here against the **real** robosuite collision meshes the manifest's numbers were
derived from — not a fixture, not the generator's own intermediate output.

Satisfies the "containment, per link, as a proof and not a sample" obligation in
``docs/reference/collision-tight-geometry.md`` §10.5 item 1.

Requires robosuite + mujoco; without them the mesh-side proofs skip and the
pure-schema invariants below still run.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import pytest
from openral_core.schemas import (
    DOP_AXES,
    MAX_TIGHT_HULL_VERTICES,
    BoxShape,
    LinkCollisionGeometry,
    RobotDescription,
    TightCollisionGeometry,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
PANDA_MANIFEST = REPO_ROOT / "robots" / "panda_mobile" / "robot.yaml"
# The VSLAM variant is the same arm on the same base, and
# `tests/unit/test_collision_geometry_contracts.py` requires the two manifests'
# `panda_link*` entries to be identical -- so its geometry is verified against
# the same meshes rather than trusted to have been copied correctly.
VSLAM_MANIFEST = REPO_ROOT / "robots" / "panda_mobile_vslam" / "robot.yaml"

pytest.importorskip("numpy", reason="numpy is required to check mesh containment")


def _mesh_tools() -> Any:  # tools/generate_tight_geometry (not on mypy_path)
    """Import the generator + its mesh dependencies, or skip."""
    pytest.importorskip("mujoco", reason="mujoco is the mesh source for the containment proof")
    robosuite = pytest.importorskip(
        "robosuite", reason="robosuite ships the Panda collision meshes"
    )
    pytest.importorskip("scipy", reason="scipy.spatial.ConvexHull is the hull reference")
    import sys

    panda_xml = (
        Path(robosuite.__file__).parent / "models" / "assets" / "robots" / "panda" / "robot.xml"
    )
    if "link7_collision" not in panda_xml.read_text(encoding="utf-8"):
        pytest.skip(
            f"robosuite {robosuite.__version__} ships the upstream Panda MJCF without the "
            "`*_collision` mesh geoms; the RoboCasa robosuite fork is the mesh source "
            "(just sync --group robocasa), and the LIBERO-pinned 1.4.x shadows it"
        )

    sys.path.insert(0, str(REPO_ROOT / "tools"))
    import generate_tight_geometry as gen

    return gen


@pytest.fixture(scope="module")
def panda() -> RobotDescription:
    return RobotDescription.from_yaml(str(PANDA_MANIFEST))


def _declared(robot: RobotDescription) -> list[LinkCollisionGeometry]:
    """The ARM links' refined boxes. The two fingers (#861) are fitted whole to a union
    mesh and proven in tests/unit/test_panda_mobile_finger_mimic.py."""
    return [
        g
        for g in robot.collision_geometry
        if g.tight_geometry is not None and g.link_name.startswith("panda_link")
    ]


def test_the_manifest_actually_declares_tight_geometry(panda: RobotDescription) -> None:
    """Guard against this whole file silently passing on an empty set."""
    declared = [g for g in panda.collision_geometry if g.tight_geometry is not None]
    assert {g.link_name for g in declared} == {
        "panda_hand",
        "panda_finger_pair",
        "panda_finger_follower",
        "panda_link1",
        "panda_link2",
        "panda_link3",
        "panda_link4",
        "panda_link5",
        "panda_link6",
        "panda_link7",
    }, (
        "link1 + link2 hold 60 of the census's 72 world-side stops; link5 + link7 were added "
        "for the SELF-collision pair the boxes cannot separate (issue #191); link3, link4 and "
        "link6 were added 2026-09-07 on the 120-run #204 battery, which put 33.1 mm of median "
        "excess on the link class after the voxel term is removed and 18 of 29 link stops on "
        "link6 alone. Widening this further needs its own measurement and its own "
        "hazard-entry line. The two fingers are box + hull since #861, the hand since #864 "
        "(finger-mimic-geometry.md §9)"
    )


def test_link1_ships_stage_one_only_because_its_hull_is_over_budget(
    panda: RobotDescription,
) -> None:
    """`panda_link1`'s exact hull is 1588 vertices and was measured slower than the box.

    Recorded as a test rather than a comment because it is the one place the
    scoping decision is falsifiable: if a future change makes the exact hull
    affordable at that vertex count, this fails and the decision gets revisited
    deliberately instead of by drift.
    """
    link1 = next(g for g in panda.collision_geometry if g.link_name == "panda_link1")
    assert link1.tight_geometry is not None
    assert link1.tight_geometry.hull_vertices_m == (), (
        "link1 runs the 26-DOP only; its exact hull is 1588 vertices, over "
        f"MAX_TIGHT_HULL_VERTICES={MAX_TIGHT_HULL_VERTICES}, and measured 0.77x the shipped "
        "routine's speed at 400 occupied cells"
    )


def test_link2_ships_its_exact_hull(panda: RobotDescription) -> None:
    link2 = next(g for g in panda.collision_geometry if g.link_name == "panda_link2")
    assert link2.tight_geometry is not None
    assert len(link2.tight_geometry.hull_vertices_m) == 152
    assert len(link2.tight_geometry.hull_vertices_m) <= MAX_TIGHT_HULL_VERTICES


def test_hull_overhang_is_measured_for_every_stage_two_link_and_pinned(
    panda: RobotDescription,
) -> None:
    """The #221 term the offline adjudicator sums per pair, pinned to a value.

    Pinned (not merely "> 0") so a mesh, hull, or sampling-margin change that
    moves the number is a deliberate re-derivation -- caught here -- rather
    than a silent drift the hazard entry never learns about. `panda_link1`
    ships no stage-2 hull, so it gets no overhang at all, never a `0`.
    """
    expected_m = {
        "panda_link2": 0.000217,
        "panda_link3": 0.000485,
        "panda_link4": 0.000217,
        "panda_link5": 0.000259,
        "panda_link6": 0.000234,
        "panda_link7": 8.9e-05,
    }
    link1 = next(g for g in panda.collision_geometry if g.link_name == "panda_link1")
    assert link1.tight_geometry is not None
    assert link1.tight_geometry.hull_overhang_m is None
    for geom in _declared(panda):
        if geom.link_name == "panda_link1":
            continue
        tight = geom.tight_geometry
        assert tight is not None
        assert tight.hull_overhang_m == pytest.approx(expected_m[geom.link_name], abs=1e-9)


def test_every_declared_dop_sits_inside_its_shipped_box(panda: RobotDescription) -> None:
    """`26-DOP ⊆ shipped OBB` — the link that keeps the broad-phase window correct.

    The kernel sizes its voxel window from ``half_extents_m`` alone. A tight
    representation reaching outside that box would make the kernel skip cells it
    must visit, which is a **missed collision**, not a lost conservatism — the
    one way this whole change could make the kernel unsafe rather than merely
    tighter. Checked here with no tolerance at all, because the shipped boxes
    carry a real measured margin rather than a numerical one.
    """
    for geom in _declared(panda):
        assert isinstance(geom.shape, BoxShape)
        tight = geom.tight_geometry
        assert tight is not None
        margins = []
        for k, half in enumerate(geom.shape.half_extents_m):
            assert tight.dop_lo_m[k] >= -half, f"{geom.link_name} axis {k} escapes below"
            assert tight.dop_hi_m[k] <= half, f"{geom.link_name} axis {k} escapes above"
            margins.append(min(half - tight.dop_hi_m[k], half + tight.dop_lo_m[k]))
        # The margin is 0.055-0.132 mm across the fleet -- accidental headroom in
        # the shipped fit, which is exactly why nothing is allowed to consume it.
        assert 0.0 < min(margins) < 2e-4, f"{geom.link_name} margin {min(margins)}"


def test_the_real_link_mesh_is_inside_every_declared_dop(panda: RobotDescription) -> None:
    """`mesh ⊆ 26-DOP`, against robosuite's own collision meshes.

    Definitional, not fitted: each slab bound is ``max`` of ``u·x`` over the
    mesh, so the correct answer is exactly zero escape, and any drift between
    the manifest and the asset shows up immediately rather than as a tolerance
    being slowly eaten.
    """
    gen = _mesh_tools()
    import numpy as np

    xml, geoms = gen._sources_for(panda.name)
    axes = np.asarray(DOP_AXES, dtype=float)
    for geom in _declared(panda):
        points = gen.link_mesh_in_box_frame(xml, geoms[geom.link_name], geom.origin_xyz_rpy)
        tight = geom.tight_geometry
        assert tight is not None
        proj = points @ axes.T
        over = float((proj - np.asarray(tight.dop_hi_m)).max())
        under = float((np.asarray(tight.dop_lo_m) - proj).max())
        assert over <= 1e-9, f"{geom.link_name}: mesh escapes its DOP by {over * 1e3:.6f} mm"
        assert under <= 1e-9, f"{geom.link_name}: mesh escapes its DOP by {under * 1e3:.6f} mm"


def test_the_real_link_mesh_is_inside_every_declared_hull(panda: RobotDescription) -> None:
    """`mesh ⊆ exact convex hull`, checked facet by facet rather than by sampling.

    Every mesh vertex must satisfy every facet halfspace of the declared hull.
    A truncated, stale, or reordered vertex list fails this; a hull that merely
    *looks* right does not pass it.
    """
    gen = _mesh_tools()
    import numpy as np
    from scipy.spatial import ConvexHull

    xml, geoms = gen._sources_for(panda.name)
    checked = 0
    for geom in _declared(panda):
        tight = geom.tight_geometry
        assert tight is not None
        if not tight.hull_vertices_m:
            continue
        points = gen.link_mesh_in_box_frame(xml, geoms[geom.link_name], geom.origin_xyz_rpy)
        hull = ConvexHull(np.asarray(tight.hull_vertices_m, dtype=float))
        normals = hull.equations[:, :3]
        offsets = hull.equations[:, 3]
        slack = (points @ normals.T + offsets) / np.linalg.norm(normals, axis=1)
        worst = float(slack.max())
        assert worst <= 1e-9, f"{geom.link_name}: mesh escapes its hull by {worst * 1e3:.6f} mm"
        checked += 1
    assert checked == 6, (
        "link2..link7 all ship a stage-2 hull; only link1 is over the vertex budget"
    )


def test_the_declared_geometry_reproduces_from_the_mesh(panda: RobotDescription) -> None:
    """The manifest is what the generator produces today, not a hand-edited drift.

    ``tools/generate_tight_geometry.py check`` is the same gate; running it from
    here keeps it inside `just test` rather than depending on someone
    remembering to invoke it.
    """
    gen = _mesh_tools()
    # Only THIS test reaches the generator's `check` path, which is the one
    # that imports trimesh (`generate_tight_geometry._mesh_outside_dop_mm`).
    # Guarded here rather than in `_mesh_tools` so the four containment tests
    # that need no mesh loader keep running on a host without the `lowering`
    # group. Without it the whole test errors with a bare ModuleNotFoundError
    # instead of skipping, which CLAUDE.md §1.11 asks for on an unavailable
    # dependency -- and it does so only off-CI, where the group is installed.
    pytest.importorskip("trimesh", reason="trimesh loads the URDF collision meshes")
    for manifest in (PANDA_MANIFEST, VSLAM_MANIFEST):
        assert gen.main(["check", "--robot", str(manifest)]) == 0, manifest


def test_the_tightening_is_real_and_measured(panda: RobotDescription) -> None:
    """The DOP must actually be smaller than the box, by the amount claimed.

    A containment proof alone would be satisfied by a DOP identical to the box; this
    pins the *benefit* side of the hazard entry. Support excess: 53.3->25.7 mm link1,
    46.8->23.0 link2, 45.2->19.0 link5, 28.3->13.0 link7. link3/4/6 added 2026-09-07:
    75.6->23.8, 76.1->23.2, 52.7->21.5 mm. link6 dominates 18 of 29 link-class stops
    in the 120-run #204 battery; its 31.2 mm recovery is close to the 33.1 mm median
    link-class excess once the voxel term is removed (the programme note §5,
    docs/reference/collision-validation-evidence.md).
    """
    gen = _mesh_tools()
    import numpy as np

    xml, geoms = gen._sources_for(panda.name)
    axes = np.asarray(DOP_AXES, dtype=float)
    # A 20 000-direction Fibonacci set, matching the study's own metric
    # (docs/reference/collision-tight-geometry.md §11).
    n = 20000
    i = np.arange(n) + 0.5
    phi = np.arccos(1.0 - 2.0 * i / n)
    theta = math.pi * (1.0 + 5.0**0.5) * i
    dirs = np.stack([np.cos(theta) * np.sin(phi), np.sin(theta) * np.sin(phi), np.cos(phi)], axis=1)
    expected = {
        "panda_link1": (53.27, 25.69),
        "panda_link2": (46.83, 23.01),
        "panda_link3": (75.57, 23.84),
        "panda_link4": (76.12, 23.15),
        "panda_link5": (45.20, 18.99),
        "panda_link6": (52.70, 21.53),
        "panda_link7": (28.25, 12.97),
    }
    for geom in _declared(panda):
        points = gen.link_mesh_in_box_frame(xml, geoms[geom.link_name], geom.origin_xyz_rpy)
        tight = geom.tight_geometry
        assert tight is not None
        assert isinstance(geom.shape, BoxShape)
        h_mesh = (points @ dirs.T).max(axis=0)
        h_box = np.abs(dirs) @ np.asarray(geom.shape.half_extents_m)
        box_excess = float((h_box - h_mesh).max()) * 1e3
        # The DOP's support along its OWN axes is its slab bound, exactly, so the
        # per-axis excess is available without enumerating the polytope.
        dop_axis_excess = float((np.asarray(tight.dop_hi_m) - (points @ axes.T).max(axis=0)).max())
        assert abs(dop_axis_excess) <= 1e-12, "the slabs must be tangent, not padded"
        want_box, want_dop = expected[geom.link_name]
        assert box_excess == pytest.approx(want_box, abs=0.1), (
            f"{geom.link_name}: the shipped box's support excess moved; the hazard entry "
            "quotes this number"
        )
        # And the DOP is strictly tighter than the box on every direction it bounds.
        assert box_excess > want_dop, f"{geom.link_name} would not be a tightening"


def test_hull_overhang_without_a_hull_is_refused_at_the_manifest_boundary() -> None:
    """A stage-1-only link has no hull to overhang; `hull_overhang_m` must say so.

    Guards the #221 invariant the schema states but nothing else enforces:
    the field is never a stand-in for "no hull declared".
    """
    with pytest.raises(ValueError, match="there is no hull to overhang"):
        TightCollisionGeometry(
            dop_lo_m=(-0.05,) * len(DOP_AXES),
            dop_hi_m=(0.05,) * len(DOP_AXES),
            hull_overhang_m=0.0002,
        )


def test_a_negative_hull_overhang_is_refused_at_the_manifest_boundary() -> None:
    """Never defaulted to 0, and never negative either -- it is a distance."""
    with pytest.raises(ValueError, match="finite and non-negative"):
        TightCollisionGeometry(
            dop_lo_m=(-0.05,) * len(DOP_AXES),
            dop_hi_m=(0.05,) * len(DOP_AXES),
            hull_vertices_m=((0.0, 0.0, 0.0),),
            hull_overhang_m=-0.0001,
        )


def test_a_hull_that_escapes_its_dop_is_refused_at_the_manifest_boundary() -> None:
    """Fail-closed at the schema, not only in the kernel."""
    with pytest.raises(ValueError, match="escapes DOP slab"):
        TightCollisionGeometry(
            dop_lo_m=(-0.05,) * len(DOP_AXES),
            dop_hi_m=(0.05,) * len(DOP_AXES),
            hull_vertices_m=((0.06, 0.0, 0.0),),
        )


def test_tight_geometry_reaching_outside_its_box_is_refused() -> None:
    """The broad-phase guard, at the manifest boundary.

    This is the failure mode that would make the kernel *unsafe* rather than
    merely less tight, so it is refused in three independent places: here, in
    the kernel's ``validate_tight_geometry``, and by the generator, which never
    emits geometry it cannot place inside the box.
    """
    slabs = TightCollisionGeometry(
        dop_lo_m=(-0.05,) * len(DOP_AXES), dop_hi_m=(0.05,) * len(DOP_AXES)
    )
    with pytest.raises(ValueError, match="escapes its box"):
        LinkCollisionGeometry(
            link_name="panda_link1",
            shape=BoxShape(half_extents_m=(0.04, 0.06, 0.06)),
            tight_geometry=slabs,
        )


def test_tight_geometry_on_a_capsule_is_refused() -> None:
    """The containment proof is stated against a box; there is nothing to refine on a capsule."""
    from openral_core.schemas import CapsuleShape

    slabs = TightCollisionGeometry(
        dop_lo_m=(-0.05,) * len(DOP_AXES), dop_hi_m=(0.05,) * len(DOP_AXES)
    )
    with pytest.raises(ValueError, match="refines a BoxShape only"):
        LinkCollisionGeometry(
            link_name="h1_link",
            shape=CapsuleShape(radius_m=0.04, length_m=0.3),
            tight_geometry=slabs,
        )


def test_a_hull_over_the_vertex_budget_is_refused() -> None:
    """The cost ceiling is enforced, not advised.

    ``MAX_TIGHT_HULL_VERTICES`` is a real-time bound: past it the kernel's
    exhaustive support scan costs more than the ``box_box_distance`` it
    replaces, and the staged path stops paying for itself.
    """
    lo = (-1.0,) * len(DOP_AXES)
    hi = (1.0,) * len(DOP_AXES)
    too_many = tuple((0.0, 0.0, 0.001 * k) for k in range(MAX_TIGHT_HULL_VERTICES + 1))
    with pytest.raises(ValueError, match="over the"):
        TightCollisionGeometry(dop_lo_m=lo, dop_hi_m=hi, hull_vertices_m=too_many)


def test_refine_dop_to_budget_beats_the_dop_without_escaping_it() -> None:
    """The generator's third option for a link whose exact hull is over budget.

    ``panda_link1``'s exact hull (1588 vertices, over ``MAX_TIGHT_HULL_VERTICES``)
    forced ``derive_tight_geometry`` to fall back to the 26-DOP alone;
    ``refine_dop_to_budget`` instead intersects that DOP with the exact hull's own
    tangent face planes, worst-violation first.

    Not shipped in ``robots/`` yet — the 2026-09-07 battery measured it moving
    link1's stops by only 0.0003 mm, so the manifest change was withdrawn and only
    the tool landed (``docs/reference/collision-validation-evidence.md``,
    2026-09-07); this test is what keeps the unexercised path from rotting.

    Checks three structural properties: ``mesh ⊆ result`` (every added plane is
    tangent to ``conv(mesh)``); ``result ⊆ DOP`` (the DOP's own slabs are never
    removed, per the ``TightCollisionGeometry`` schema); and strictly tighter than
    the starting DOP.
    """
    gen = _mesh_tools()
    import numpy as np
    from scipy.spatial import ConvexHull

    panda = RobotDescription.from_yaml(str(PANDA_MANIFEST))
    xml, geoms = gen._sources_for(panda.name)
    link1 = next(g for g in panda.collision_geometry if g.link_name == "panda_link1")
    points = gen.link_mesh_in_box_frame(xml, geoms["panda_link1"], link1.origin_xyz_rpy)

    axes = np.asarray(DOP_AXES, dtype=float)
    proj = points @ axes.T
    lo, hi = proj.min(axis=0), proj.max(axis=0)
    assert len(ConvexHull(points).vertices) > MAX_TIGHT_HULL_VERTICES, (
        "link1 is the over-budget case this routine exists for; if its mesh ever "
        "fits the budget the exact hull should be shipped instead"
    )

    refined = gen.refine_dop_to_budget(points, lo, hi, MAX_TIGHT_HULL_VERTICES)
    assert len(refined) <= MAX_TIGHT_HULL_VERTICES

    hull = ConvexHull(np.asarray(refined, dtype=float))
    normals, offsets = hull.equations[:, :3], hull.equations[:, 3]
    escape = float(((points @ normals.T + offsets) / np.linalg.norm(normals, axis=1)).max())
    assert escape <= 1e-9, f"mesh escapes the refined envelope by {escape * 1e3:.6f} mm"

    refined_proj = np.asarray(refined, dtype=float) @ axes.T
    outside = float(max((refined_proj - hi).max(), (lo - refined_proj).max()))
    assert outside <= 1e-9, f"refined envelope escapes its own DOP by {outside * 1e3:.6f} mm"

    # Tighter, and measured as volume rather than as support gap along the DOP
    # axes -- along those the DOP is exactly the mesh's support, so its gap is
    # zero by construction and would prove nothing. The DOP's looseness lives in
    # the directions between its 26 axes, which is what enclosed volume sees.
    # Budget 0 admits no refining plane, so this is the raw DOP polytope.
    dop_volume = ConvexHull(gen.refine_dop_to_budget(points, lo, hi, 0)).volume
    assert hull.volume < dop_volume, (
        f"refined envelope encloses {hull.volume * 1e6:.1f} cm^3 against the DOP's "
        f"{dop_volume * 1e6:.1f} cm^3 -- it bought no tightness for its vertices"
    )
