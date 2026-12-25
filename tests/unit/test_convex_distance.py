"""The replacement distance instrument is exact, certified, and refuses when it cannot be.

``openral_hal.convex_distance`` exists because ``mujoco.mj_geomDistance`` is
unreliable for RoboCasa-fixture-vs-panda-mesh pairs under mujoco 3.8.0 (measurements
in that module's docstring). This file pins three things: **accuracy** against
analytically-known distances (boxes at a stated offset, spheres, capsules,
cylinders, the penetrating branch) rather than another implementation;
**the certificate** — every separated answer closes its own separating-axis
duality gap, a bracketed round type reports a bracket containing the truth, and
an uncertifiable answer says so instead of being emitted (CLAUDE.md §1.4); and
**the witness validator**, the contradiction detector that exposed the original
defect (a nearest-point segment whose endpoints lie outside both geoms can't be
a nearest pair).

No mocks (CLAUDE.md §1.11): real compiled ``MjModel``s, and the mesh case is the
*real* panda link-7 collision mesh from the robot's own MJCF description.
"""

from __future__ import annotations

import math
import time

import pytest

mujoco = pytest.importorskip("mujoco")
np = pytest.importorskip("numpy")

from openral_hal.convex_distance import (  # noqa: E402
    ConvexBody,
    convex_geom_distance,
    mesh_hull,
    separating_axis_bound,
    witness_clearance_m,
)

_PRIMITIVES = """<mujoco>
 <worldbody>
  <body pos="0 0 0"><geom name="box_a" type="box" size="0.1 0.1 0.1"/></body>
  <body pos="0.35 0 0"><geom name="box_far" type="box" size="0.1 0.1 0.1"/></body>
  <body pos="0.5 0.5 0.5"><geom name="box_corner" type="box" size="0.1 0.1 0.1"/></body>
  <body pos="0.15 0 0"><geom name="box_overlap" type="box" size="0.1 0.1 0.1"/></body>
  <body pos="0 2 0"><geom name="sphere_a" type="sphere" size="0.05"/></body>
  <body pos="0 2 0.3"><geom name="sphere_b" type="sphere" size="0.07"/></body>
  <body pos="0 4 0"><geom name="capsule_a" type="capsule" size="0.03 0.1"/></body>
  <body pos="0 4.25 0"><geom name="capsule_b" type="capsule" size="0.04 0.1"/></body>
  <body pos="0 6 0"><geom name="cylinder_a" type="cylinder" size="0.05 0.1"/></body>
  <body pos="0 6.3 0"><geom name="cylinder_b" type="cylinder" size="0.06 0.1"/></body>
  <body pos="0 10 0"><geom name="ledge" type="box" size="0.02 0.02 0.02"/></body>
  <body pos="0.3 10 0.0399"><geom name="slab" type="box" size="0.4 0.4 0.02"/></body>
  <body pos="0 8 0"><geom name="plane_a" type="plane" size="1 1 0.1"/></body>
  <body pos="0 8 0.4"><geom name="box_over_plane" type="box" size="0.1 0.1 0.1"/></body>
 </worldbody>
</mujoco>"""


@pytest.fixture(scope="module")
def primitives() -> tuple[object, object]:
    model = mujoco.MjModel.from_xml_string(_PRIMITIVES)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    return model, data


def _geom(model: object, name: str) -> int:
    return int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name))


@pytest.mark.parametrize(
    ("name_a", "name_b", "truth_m"),
    [
        ("box_a", "box_far", 0.15),
        ("box_a", "box_corner", math.sqrt(3.0) * 0.3),
        ("box_a", "box_overlap", -0.05),
        ("sphere_a", "sphere_b", 0.3 - 0.05 - 0.07),
        ("capsule_a", "capsule_b", 0.25 - 0.03 - 0.04),
        ("cylinder_a", "cylinder_b", 0.3 - 0.05 - 0.06),
    ],
)
def test_distance_matches_the_analytic_truth(
    primitives: tuple[object, object], name_a: str, name_b: str, truth_m: float
) -> None:
    """Each answer is right to a tolerance the instrument itself declares.

    The tolerance is the reported bracket, not a number chosen here: a box or
    a sphere brackets exactly (width 0.0) and must match to floating point,
    while a cylinder is polygonised and must match to its own stated width.
    """
    model, data = primitives
    result = convex_geom_distance(model, data, _geom(model, name_a), _geom(model, name_b))

    assert result.certified, result.uncertified_reason
    assert result.lower_m <= result.upper_m
    tolerance = max(result.upper_m - result.lower_m, 1e-12)
    assert result.distance_m == pytest.approx(truth_m, abs=tolerance)
    assert result.lower_m - tolerance <= truth_m <= result.upper_m + tolerance


def test_the_separating_axis_certificate_closes(primitives: tuple[object, object]) -> None:
    """A separated answer is *proved*, not merely produced.

    ``min_B u·b - max_A u·a`` is a lower bound on the distance along any unit
    ``u``, and ``||p_b - p_a||`` is an upper bound. When the two meet, no other
    direction can do better — which is the whole reason this instrument can be
    trusted where ``mj_geomDistance`` could not.
    """
    model, data = primitives
    result = convex_geom_distance(model, data, _geom(model, "box_a"), _geom(model, "box_corner"))

    assert result.duality_gap_m < 1e-9
    assert result.witness_a is not None and result.witness_b is not None
    segment = float(np.linalg.norm(np.array(result.witness_b) - np.array(result.witness_a)))
    assert segment == pytest.approx(result.distance_m, abs=1e-12)


def test_a_penetrating_pair_reports_where_the_overlap_is(
    primitives: tuple[object, object],
) -> None:
    """The SAT branch reports where the overlap is, not only how deep.

    The support-contact witness (#190) needs a contact point for a payload
    resting *into* its counter, which is exactly the overlapping branch. The
    ``a`` witness is the centroid of ``a``'s buried face and the ``b`` witness
    is that point lifted onto ``b``'s supporting plane, so their difference is
    the penetration depth along the minimum-translation axis.
    """
    model, data = primitives
    a, b = _geom(model, "box_a"), _geom(model, "box_overlap")
    result = convex_geom_distance(model, data, a, b)

    assert result.method == "sat" and result.certified
    assert result.witness_a is not None and result.witness_b is not None
    assert np.allclose(result.witness_a, (0.1, 0.0, 0.0), atol=1e-12)
    assert np.allclose(result.witness_b, (0.05, 0.0, 0.0), atol=1e-12)
    assert np.allclose(result.direction, (-1.0, 0.0, 0.0), atol=1e-12)
    assert witness_clearance_m(model, data, a, result.witness_a) < 1e-9
    assert "witness_a_xyz" in result.as_record()


def test_the_overlapping_witness_is_a_plane_point_and_the_direction_is_separate(
    primitives: tuple[object, object],
) -> None:
    """``witness_b`` is on ``b``'s supporting PLANE, which is not ``b``'s surface.

    A wide slab resting 0.1 mm into a small ledge is the case that separates
    the two: ``a``'s buried face is the whole slab underside, so its centroid
    lifts onto the ledge's top plane far outside the ledge itself, and
    ``witness_clearance_m`` correctly refutes it as a point on ``b``. That is
    why ``ConvexDistance.direction`` exists and why nothing may recover a
    contact direction by differencing the two witnesses — at a flush contact
    they coincide and carry no direction at all. #190: the support probe read
    a *lateral* box face normal at exactly such a point and tilted an attested
    support plane by 45 degrees.
    """
    model, data = primitives
    slab, ledge = _geom(model, "slab"), _geom(model, "ledge")
    result = convex_geom_distance(model, data, slab, ledge)

    assert result.method == "sat" and result.certified
    assert result.distance_m == pytest.approx(-1e-4, abs=1e-9)
    # The depth is right along the axis...
    assert np.allclose(result.direction, (0.0, 0.0, 1.0), atol=1e-12)
    offset = np.array(result.witness_a) - np.array(result.witness_b)
    assert np.allclose(offset, np.array(result.direction) * result.distance_m, atol=1e-12)
    # ...and the point is nowhere near the ledge's surface. Stated, not hidden.
    assert witness_clearance_m(model, data, ledge, result.witness_b) > 0.2


def test_a_witness_on_its_own_geom_has_no_clearance(primitives: tuple[object, object]) -> None:
    """Both endpoints of the reported segment lie on their own geoms.

    This is the property ``mj_geomDistance``'s native-CCD failure violated by
    half a metre while reporting ``+0.000000``.
    """
    model, data = primitives
    a, b = _geom(model, "box_a"), _geom(model, "box_far")
    result = convex_geom_distance(model, data, a, b)

    assert witness_clearance_m(model, data, a, result.witness_a) < 1e-9
    assert witness_clearance_m(model, data, b, result.witness_b) < 1e-9


def test_the_witness_validator_refutes_a_point_outside_the_geom(
    primitives: tuple[object, object],
) -> None:
    """A positive clearance is a *proof* the point is not on the geom.

    ``box_a`` is a 0.2 m cube at the origin; a point 0.5 m out along +x is
    0.4 m clear of it, and the validator must not under-report that — a
    contradiction detector that hedges detects nothing.
    """
    model, data = primitives
    clearance = witness_clearance_m(model, data, _geom(model, "box_a"), np.array([0.5, 0.0, 0.0]))

    assert clearance == pytest.approx(0.4, abs=1e-9)


def test_a_plane_is_refused_rather_than_guessed(primitives: tuple[object, object]) -> None:
    """A geom with no bounded convex hull yields no number at all.

    Fail closed (CLAUDE.md §1.4): the caller gets an uncertified result naming
    the geom type, not a plausible distance it cannot defend.
    """
    model, data = primitives
    result = convex_geom_distance(
        model, data, _geom(model, "box_over_plane"), _geom(model, "plane_a")
    )

    assert not result.certified
    assert result.method == "unsupported-geom-type"
    assert "mjGEOM_PLANE" in result.uncertified_reason
    assert "distance_bracket_m" in result.as_record()


def test_the_window_rejection_is_a_proof_not_a_heuristic(
    primitives: tuple[object, object],
) -> None:
    """A pair dropped for being outside ``distmax_m`` is provably outside it.

    The early-out is what makes an exact instrument affordable on a few
    hundred candidate pairs; it is only admissible because the bound it uses
    is valid for every direction, so it can never discard a pair that was
    actually inside the window.
    """
    model, data = primitives
    a, b = _geom(model, "box_a"), _geom(model, "box_corner")
    rejected = convex_geom_distance(model, data, a, b, distmax_m=0.1)
    solved = convex_geom_distance(model, data, a, b)

    assert rejected.method == "beyond-window"
    assert rejected.certified
    assert rejected.lower_m > 0.1
    assert rejected.lower_m <= solved.distance_m
    # And a pair genuinely inside the window is still solved.
    inside = convex_geom_distance(model, data, a, _geom(model, "box_far"), distmax_m=0.3)
    assert inside.method == "gjk"
    assert inside.distance_m == pytest.approx(0.15, abs=1e-12)


def test_the_record_is_strict_json_even_with_an_unbounded_side(
    primitives: tuple[object, object],
) -> None:
    """No bound is ever serialised as ``Infinity``.

    A stop record is read back as strict JSON; a bound that cannot be written
    is reported as ``None``, which is the same claim honestly made.
    """
    import json

    model, data = primitives
    record = convex_geom_distance(
        model, data, _geom(model, "box_over_plane"), _geom(model, "plane_a")
    ).as_record()

    assert json.loads(json.dumps(record))["distance_bracket_m"] == [None, None]


def test_the_bound_holds_for_every_direction_not_just_the_witness(
    primitives: tuple[object, object],
) -> None:
    """Weak duality, checked on directions the instrument did not choose.

    If some other direction beat the reported distance, the certificate would
    be worthless — so this samples the sphere and asserts none of them do.
    """
    model, data = primitives
    a, b = _geom(model, "box_a"), _geom(model, "box_corner")
    from openral_hal.convex_distance import geom_convex_bracket

    hull_a = geom_convex_bracket(model, data, a)
    hull_b = geom_convex_bracket(model, data, b)
    assert hull_a is not None and hull_b is not None
    result = convex_geom_distance(model, data, a, b)

    rng = np.random.default_rng(20260825)
    directions = rng.normal(size=(512, 3))
    for direction in directions:
        bound = separating_axis_bound(hull_a[1].core, hull_b[1].core, direction)
        assert bound <= result.distance_m + 1e-12


def test_a_large_hull_overlap_is_measured_in_bounded_memory() -> None:
    """The so100's base vs ``Rotation_Pitch`` hulls (the live E-stop test, #860): exact, cheap.

    At the arm's reset pose these two mesh hulls (400 and 150 vertices) overlap
    by 33.8 mm, so the E-stop ground-truth snapshot takes the SAT branch on
    them. Listing every hull edge once per adjacent face, then projecting all
    2388 x 888 edge-pair axes at once, allocated ~7 GB and took 10-40 s inside
    the HAL's single-threaded executor, so ``/openral/estop_cleared`` queued
    behind a diagnostics record and the live E-stop test timed out. Pinned
    here: each undirected edge is one axis source, the projection peak stays
    small, and the depth is unchanged.
    """
    import os
    import tracemalloc
    from pathlib import Path

    from openral_hal.convex_distance import _sat_axes, geom_convex_bracket

    descriptions = pytest.importorskip("robot_descriptions.loaders.mujoco")
    # A unit test must not clone menagerie (~90 s cold); CI pre-warms this cache.
    cache = Path(os.environ.get("ROBOT_DESCRIPTIONS_CACHE", "~/.cache/robot_descriptions"))
    if not (cache.expanduser() / "mujoco_menagerie" / "trs_so_arm100").is_dir():
        pytest.skip("mujoco_menagerie is not in the robot_descriptions cache")
    model = descriptions.load_robot_description("so_arm100_mj_description")
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)

    def mesh_geom(body: str) -> int:
        body_id = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body))
        return next(
            g
            for g in range(model.ngeom)
            if int(model.geom_bodyid[g]) == body_id
            and int(model.geom_type[g]) == int(mujoco.mjtGeom.mjGEOM_MESH)
            and (model.geom_contype[g] or model.geom_conaffinity[g])
        )

    base, pitch = mesh_geom("Base"), mesh_geom("Rotation_Pitch")
    for geom in (base, pitch):
        bracket = geom_convex_bracket(model, data, geom)
        assert bracket is not None and bracket[1].faces is not None
        axes = _sat_axes(bracket[1])
        assert axes is not None
        # A closed triangle hull has 3F/2 undirected edges.
        assert len(axes[1]) == 3 * len(bracket[1].faces) // 2

    # Another tracer (PYTHONTRACEMALLOC, a fixture) may already be running: reset its
    # peak instead of stopping it, and leave it running afterwards.
    already_tracing = tracemalloc.is_tracing()
    if not already_tracing:
        tracemalloc.start()
    tracemalloc.reset_peak()
    try:
        result = convex_geom_distance(model, data, base, pitch)
        _current, peak = tracemalloc.get_traced_memory()
    finally:
        if not already_tracing:
            tracemalloc.stop()

    assert result.method == "sat" and result.certified, result.uncertified_reason
    # 33.8 mm at the menagerie mesh; a looser bound than the pinned mesh's last digit.
    assert result.distance_m == pytest.approx(-0.0338, abs=2e-4)
    assert peak < 512 * 1024 * 1024, f"SAT peak {peak / 2**20:.0f} MiB"


def _octahedron(scale: float, shift: tuple[float, float, float], turn: float) -> ConvexBody:
    """A closed triangulated octahedron, rotated about z by ``turn`` and shifted."""
    core = np.array(
        [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]], dtype=np.float64
    )
    c, s = math.cos(turn), math.sin(turn)
    rot = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    faces = np.array(
        [
            [0, 2, 4],
            [2, 1, 4],
            [1, 3, 4],
            [3, 0, 4],
            [2, 0, 5],
            [1, 2, 5],
            [3, 1, 5],
            [0, 3, 5],
        ],
        dtype=np.int64,
    )
    return ConvexBody(core=(core * scale) @ rot.T + np.array(shift), radius=0.0, faces=faces)


def test_the_blocked_axis_projection_equals_the_single_block_result(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Depth, axis and witnesses do not depend on how the axes are blocked.

    Two overlapping octahedra give 160 axes; a block of 1 puts the winning axis in
    a late block, so the cross-block minimum and the orientation sign are both
    exercised.
    """
    import openral_hal.convex_distance as cd

    body_a = _octahedron(1.0, (0.0, 0.0, 0.0), 0.3)
    body_b = _octahedron(0.8, (0.9, 0.2, 0.1), 1.1)
    whole = cd._sat_penetration_depth(body_a, body_b)
    assert whole is not None
    monkeypatch.setattr(cd, "_SAT_AXIS_BLOCK", 1)
    blocked = cd._sat_penetration_depth(body_a, body_b)
    assert blocked is not None
    assert blocked[0] == pytest.approx(whole[0], abs=1e-12)
    assert whole[0] < 0.0
    for left, right in zip(blocked[1:], whole[1:], strict=True):
        assert np.allclose(left, right, atol=1e-12, rtol=0.0)


def test_a_non_finite_hull_is_not_measured(primitives: tuple[object, object]) -> None:
    """A diverged sim must not come back as a certified depth or a proved overlap."""
    model, _data = primitives
    broken = mujoco.MjData(model)
    mujoco.mj_forward(model, broken)
    a = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "box_a"))
    b = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "box_overlap"))
    broken.geom_xpos[b] = float("nan")
    result = convex_geom_distance(model, broken, a, b)
    assert result.method == "non-finite-core"
    assert not result.certified
    assert result.witness_a is None and result.direction is None


def test_a_spent_budget_skips_the_solve_but_keeps_the_window_proof(
    primitives: tuple[object, object],
) -> None:
    """``exact=False`` still rejects what the window proves far, and flags the rest."""
    model, data = primitives

    def geom(name: str) -> int:
        return int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name))

    far = convex_geom_distance(
        model, data, geom("box_a"), geom("box_far"), distmax_m=0.01, exact=False
    )
    assert far.method == "beyond-window" and far.certified
    near = convex_geom_distance(
        model, data, geom("box_a"), geom("box_overlap"), distmax_m=0.1, exact=False
    )
    assert near.method == "solve-skipped" and not near.certified
    assert near.lower_m == near.distance_m < 0.0 and near.upper_m == math.inf
    exact = convex_geom_distance(model, data, geom("box_a"), geom("box_overlap"), distmax_m=0.1)
    assert exact.method == "sat" and exact.certified


def test_a_deadline_gives_up_a_long_overlap_solve_and_says_so() -> None:
    """Two dense overlapping hulls take seconds to solve exactly. At the deadline the pair
    is still reported overlapping, and never with a depth from a part of the axes."""

    def points(n: int, seed: int) -> str:
        p = np.random.default_rng(seed).normal(size=(n, 3))
        p *= 0.1 / np.linalg.norm(p, axis=1)[:, None]
        return " ".join(f"{v:.6f}" for v in p.ravel())

    model = mujoco.MjModel.from_xml_string(
        f"""<mujoco><asset><mesh name="a" vertex="{points(420, 1)}"/>
        <mesh name="b" vertex="{points(300, 2)}"/></asset><worldbody>
        <body><geom type="mesh" mesh="a"/></body>
        <body pos="0.15 0 0"><geom type="mesh" mesh="b"/></body></worldbody></mujoco>"""
    )
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    given_up = convex_geom_distance(model, data, 0, 1, deadline=time.monotonic() + 0.05)
    assert given_up.method == "gjk-overlap" and not given_up.certified
    assert "not finished in time" in given_up.uncertified_reason
    assert given_up.lower_m == -math.inf and given_up.upper_m == 0.0


def test_a_gap_whose_prisms_overlap_keeps_its_upper_bound_at_the_deadline() -> None:
    """Two cylinders 1 um apart, of which only the circumscribed prisms overlap: giving up the
    depth of those proves no overlap of the cylinders."""
    model = mujoco.MjModel.from_xml_string(
        """<mujoco><worldbody>
        <body><geom type="cylinder" size="0.05 0.05"/></body>
        <body pos="0.100001 0 0"><geom type="cylinder" size="0.05 0.05"/></body>
        </worldbody></mujoco>"""
    )
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    given_up = convex_geom_distance(model, data, 0, 1, deadline=time.monotonic() - 1.0)
    assert given_up.method == "gjk-overlap" and not given_up.certified
    assert given_up.lower_m == -math.inf and 1e-6 <= given_up.upper_m < 1e-4
    assert given_up.distance_m == 0.0  # what callers decide on: the closest it can be


def test_the_mesh_hull_is_the_hull_mujoco_itself_collides() -> None:
    """The panda meshes, read through MuJoCo's own compiled hull graph.

    MuJoCo collides a mesh's convex hull, never its triangles, so measuring
    anything else would answer a different question than the one the safety
    kernel's own contacts answer. The graph is decoded rather than a hull
    recomputed — no computational-geometry dependency is added to the HAL —
    and this pins that the decode is right: the hull's vertices come from the
    mesh, and the hull *encloses* every raw vertex of it.
    """
    descriptions = pytest.importorskip("robot_descriptions.loaders.mujoco")
    try:
        model = descriptions.load_robot_description("panda_mj_description")
    except Exception as exc:  # reason: description fetch is a network dependency
        pytest.skip(f"panda_mj_description unavailable: {exc}")

    meshes = [
        m
        for m in range(model.nmesh)
        if int(model.mesh_graphadr[m]) >= 0 and int(model.mesh_vertnum[m]) > 4
    ]
    assert meshes, "the panda description carries no meshes with a compiled hull graph"

    for mesh_id in meshes:
        hull, faces = mesh_hull(model, mesh_id)
        assert faces is not None
        adr = int(model.mesh_vertadr[mesh_id])
        count = int(model.mesh_vertnum[mesh_id])
        raw = np.asarray(model.mesh_vert[adr : adr + count], dtype=np.float64).reshape(count, 3)

        assert len(hull) <= count
        assert {tuple(np.round(v, 12)) for v in hull} <= {tuple(np.round(v, 12)) for v in raw}

        # Orient each hull face outward against the hull's own centroid, then
        # assert containment: no raw vertex escapes any supporting halfspace.
        centroid = hull.mean(axis=0)
        tri = hull[faces]
        normals = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        lengths = np.linalg.norm(normals, axis=1)
        keep = lengths > 1e-12
        normals = normals[keep] / lengths[keep][:, None]
        offsets = np.einsum("fk,fk->f", normals, tri[keep][:, 0])
        outward = np.where(normals @ centroid - offsets > 0.0, -1.0, 1.0)
        normals, offsets = normals * outward[:, None], offsets * outward
        assert float((raw @ normals.T - offsets).max()) < 1e-6
