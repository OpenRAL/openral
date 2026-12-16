#!/usr/bin/env python3
"""Derive a robot manifest's ``tight_geometry`` blocks from its real collision meshes.

The safety kernel's arm-link-vs-world-voxel check runs a staged 26-DOP → exact
convex hull narrow phase for links that declare ``tight_geometry`` (see
``docs/reference/collision-hull-narrow-phase.md``); this tool derives that
geometry, not fits it: the 26-DOP is the intersection of 26 tangent halfspaces
``u·x <= h_mesh(u)`` (mesh inside by construction, no optimiser tolerance) and
the hull is ``conv(mesh vertices)`` (containment definitional); both are in the
manifest box's own frame, and the tool refuses to emit anything outside that box.

The derivation itself (DOP, hull, budget refinement, overhang) lives in
``openral_safety.tight_geometry``, which the collision lowering also uses; this
tool keeps the panda_mobile mesh sources and the ``check`` gate.

Mesh placement follows ``docs/reference/collision-tight-geometry.md`` §11:
MuJoCo folds mesh recentring into the geom frame, so vertices are placed by the
GEOM transform only — applying ``mesh_pos`` too double-counts it (PR #158).

Usage::

    # print the YAML fragment to paste into robots/<name>/robot.yaml
    python tools/generate_tight_geometry.py emit --robot robots/panda_mobile/robot.yaml

    # re-derive from the mesh and verify the manifest still matches (CI / tests)
    python tools/generate_tight_geometry.py check --robot robots/panda_mobile/robot.yaml

``check`` exits 0 when every declared block is reproduced and contains its mesh,
and 3 otherwise — the same fail-closed exit ``openral collision lower --write``
uses when it refuses to loosen a shipped envelope.
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:  # pragma: no cover - typing only
    import numpy.typing as npt

    Points = npt.NDArray[Any]

REPO_ROOT = Path(__file__).resolve().parent.parent
# `openral_safety` is a ROS package, not a workspace member: the pytest root
# conftest puts it on the path for the tests; a standalone run needs the same.
if str(REPO_ROOT / "packages" / "openral_safety") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "packages" / "openral_safety"))

# Re-exported under their historical names: the tests and tools/stop_ee_speed.py
# reach them through this module.
from openral_safety.tight_geometry import (  # noqa: E402
    HULL_OVERHANG_SAFETY_MARGIN as _HULL_OVERHANG_SAFETY_MARGIN,
)
from openral_safety.tight_geometry import (  # noqa: E402
    _dop_axes,
    derive_tight_geometry,
    hull_overhang_m,
    refine_dop_to_budget,
)
from openral_safety.tight_geometry import round_up_m as _round_up_m  # noqa: E402

__all__ = [
    "PANDA_GEOM_OF_LINK",
    "PANDA_GRIPPER_SOURCES",
    "ROBOT_MESH_SOURCES",
    "declared_gripper_links",
    "derive_tight_geometry",
    "gripper_mesh_in_link_frame",
    "hull_overhang_m",
    "link_mesh_faces",
    "link_mesh_in_box_frame",
    "main",
    "refine_dop_to_budget",
]

# The MuJoCo geom that carries each manifest link's collision mesh. Manifest
# link names are the URDF/TF names; robosuite's MJCF uses bare `linkN`.
#: The `check` re-sample's total budget: 4x the generator's, so a 320-vertex hull (the
#: panda_hand's ~636 facets) is checked on a finer grid than it was fitted on, not on the
#: same 4-division grid both would collapse to under the shared cap (CodeRabbit 4945161366).
CHECK_MAX_SAMPLES = 48_000

PANDA_GEOM_OF_LINK = {f"panda_link{i}": f"link{i}_collision" for i in range(1, 8)}

_PANDA_XML = "robosuite/models/assets/robots/panda/robot.xml"

_PANDA_GRIPPER_XML = "robosuite/models/assets/grippers/panda_gripper.xml"

# The gripper links (openral#861; docs/reference/finger-mimic-geometry.md): manifest
# link -> (its MJCF bodies in robosuite's panda_gripper.xml, its URDF link). Unlike
# the arm links, these entries are fitted here whole (`emit` prints box + 26-DOP +
# exact hull): each is one box + hull in the manifest link's frame, holding the union
# of the MJCF part (RoboCasa's twin) and the URDF part (the Isaac twin's import). The
# URDF finger sits 6.5 mm further out along the approach, the URDF hand 0.5 mm.
PANDA_GRIPPER_SOURCES: dict[str, tuple[tuple[str, ...], str]] = {
    "panda_hand": (("right_gripper",), "panda_hand"),
    "panda_finger_pair": (("leftfinger", "finger_joint1_tip"), "panda_leftfinger"),
    "panda_finger_follower": (("rightfinger", "finger_joint2_tip"), "panda_rightfinger"),
}

ROBOT_MESH_SOURCES: dict[str, tuple[str, dict[str, str]]] = {
    "panda_mobile": (_PANDA_XML, PANDA_GEOM_OF_LINK),
    # Same arm, same links, same geometry -- and it must stay that way.
    # `tests/unit/test_collision_geometry_contracts.py` asserts the two
    # manifests' `panda_link*` entries are equal, so a mesh or fit change has to
    # land on both or fail.
    "panda_mobile_vslam": (_PANDA_XML, PANDA_GEOM_OF_LINK),
}


def _rpy_to_matrix(roll: float, pitch: float, yaw: float) -> Points:
    """``R = Rz(yaw) @ Ry(pitch) @ Rx(roll)`` -- the kernel's ``transform_from_xyz_rpy``."""
    import numpy as np

    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]])
    ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]])
    rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]])
    rot: Points = rz @ ry @ rx
    return rot


def _robosuite_asset_root() -> Path:
    import robosuite

    return Path(robosuite.__file__).resolve().parent.parent


def link_mesh_in_box_frame(
    xml_path: Path, geom_name: str, origin_xyz_rpy: tuple[float, ...]
) -> Points:
    """Collision-mesh vertices of ``geom_name``, expressed in the manifest box's frame."""
    import mujoco
    import numpy as np

    model = mujoco.MjModel.from_xml_path(str(xml_path))
    gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, geom_name)
    if gid < 0:
        msg = f"geom {geom_name!r} not found in {xml_path}"
        raise ValueError(msg)
    if model.geom_type[gid] != mujoco.mjtGeom.mjGEOM_MESH:
        msg = f"geom {geom_name!r} is not a mesh geom"
        raise ValueError(msg)
    mesh_id = model.geom_dataid[gid]
    start = model.mesh_vertadr[mesh_id]
    count = model.mesh_vertnum[mesh_id]
    verts = model.mesh_vert[start : start + count].astype(float)
    # MuJoCo folds mesh recentring into the geom frame; applying both would
    # double-count it. Assert the premise rather than trusting it.
    if not np.allclose(model.mesh_pos[mesh_id], model.geom_pos[gid], atol=1e-9):
        msg = (
            f"{geom_name}: mesh_pos != geom_pos, so the geom-only placement this tool "
            "relies on does not hold for this asset"
        )
        raise ValueError(msg)
    rot = np.zeros(9)
    mujoco.mju_quat2Mat(rot, model.geom_quat[gid])
    in_link = verts @ rot.reshape(3, 3).T + model.geom_pos[gid]
    translation = np.asarray(origin_xyz_rpy[:3], dtype=float)
    rotation = _rpy_to_matrix(*origin_xyz_rpy[3:6])
    in_box: Points = (in_link - translation) @ rotation
    return in_box


def link_mesh_faces(xml_path: Path, geom_name: str) -> Points:
    """Triangle indices for ``geom_name``'s mesh, local to its own vertex block.

    Indexes the same vertex order ``link_mesh_in_box_frame`` returns, so
    ``faces`` from this function and ``points`` from that one describe one
    consistent triangle mesh.
    """
    import mujoco

    model = mujoco.MjModel.from_xml_path(str(xml_path))
    gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, geom_name)
    mesh_id = model.geom_dataid[gid]
    start = model.mesh_faceadr[mesh_id]
    count = model.mesh_facenum[mesh_id]
    faces: Points = model.mesh_face[start : start + count].copy()
    return faces


def gripper_mesh_in_link_frame(robot: Any, link: str, manifest_dir: Path) -> Any:
    """A panda gripper link (``PANDA_GRIPPER_SOURCES``) as one ``trimesh.Trimesh`` in its frame.

    The link frame is the manifest's, from ``panda_link7`` at q = 0: the ``panda_hand``
    fixed attachment, the gripper joint (``panda_finger_pair``) or the mimic row
    (``panda_finger_follower``). The MJCF part is the named bodies (collision and visual
    geoms, ``urdf_lowering._body_mesh``), placed by panda_gripper.xml's own FK from its
    root, which RoboCasa mounts on ``panda_link7`` at ``right_hand`` (found through the
    gripper joint's origin, the MJCF left finger's frame); it is unioned with the URDF
    link (collision and visual), placed by the URDF's own FK from ``panda_link7``. Both
    twins' parts ride the same frames, so the union holds either at every opening.
    """
    import mujoco
    import numpy as np
    import trimesh
    from openral_core.assets import resolve_asset
    from openral_core.kinematics import transform_from_xyz_rpy
    from openral_safety.urdf_lowering import (
        _body_mesh,
        _collision_local_mesh,
        _load_urdf,
        _origin_matrix,
    )

    bodies, urdf_link = PANDA_GRIPPER_SOURCES[link]
    edges = {
        e.child_link: e for e in (*robot.joints, *robot.mimic_joints, *robot.fixed_attachments)
    }
    for name in (link, "panda_finger_pair"):
        if name not in edges or edges[name].parent_link != "panda_link7":
            msg = f"{name}: expected to hang off panda_link7"
            raise ValueError(msg)
    t_l7_link = transform_from_xyz_rpy(edges[link].origin_xyz, edges[link].origin_rpy)

    model = mujoco.MjModel.from_xml_path(str(_robosuite_asset_root() / _PANDA_GRIPPER_XML))
    data = mujoco.MjData(model)
    mujoco.mj_kinematics(model, data)

    def root_tf(name: str) -> Points:
        b = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
        tf = np.eye(4)
        tf[:3, :3] = data.xmat[b].reshape(3, 3)
        tf[:3, 3] = data.xpos[b]
        return tf

    # Where RoboCasa mounts panda_gripper.xml on panda_link7: the gripper joint's origin is
    # the MJCF left finger's body frame, so the xml's root sits at that frame times the
    # inverse of the finger body's pose in the xml (PandaOmron `right_hand`: z 0.1065,
    # -45 deg). The hand's manifest frame is the URDF's (0.5 mm further out).
    lead = edges["panda_finger_pair"]
    t_l7_root = transform_from_xyz_rpy(lead.origin_xyz, lead.origin_rpy) @ np.linalg.inv(
        root_tf(PANDA_GRIPPER_SOURCES["panda_finger_pair"][0][0])
    )
    t_link_root = np.linalg.inv(t_l7_link) @ t_l7_root

    parts = []
    for name in bodies:
        b = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
        mesh = _body_mesh(model, data, b)
        if mesh is None:
            msg = f"{name!r} in {_PANDA_GRIPPER_XML} carries no mesh"
            raise ValueError(msg)
        parts.append(mesh.apply_transform(t_link_root @ root_tf(name)))

    urdf_path = str(resolve_asset(robot.assets.urdf.ref, "urdf", manifest_dir=manifest_dir))
    urdf: Any = _load_urdf(urdf_path)
    t_link_urdf = np.linalg.inv(t_l7_link) @ urdf.get_transform(urdf_link, "panda_link7")
    handler = urdf._filename_handler
    ulink = urdf.link_map[urdf_link]
    if not ulink.collisions and not ulink.visuals:
        msg = f"{link}: URDF link {urdf_link!r} has no collision or visual geometry"
        raise ValueError(msg)
    for el in [*ulink.collisions, *ulink.visuals]:
        part = _collision_local_mesh(el, handler)
        if part is None or len(part.vertices) == 0:
            msg = f"{link}: URDF geometry of {urdf_link!r} did not load"
            raise ValueError(msg)
        parts.append(part.apply_transform(t_link_urdf @ _origin_matrix(el.origin)))
    return trimesh.util.concatenate(parts)


def declared_gripper_links(robot: Any) -> list[str]:
    """The ``PANDA_GRIPPER_SOURCES`` links ``robot`` declares (a joint, mimic or fixed child).

    ``emit`` fits only these: a panda manifest from before #861 has no follower row.
    """
    children = {
        e.child_link for e in (*robot.joints, *robot.mimic_joints, *robot.fixed_attachments)
    }
    return [link for link in PANDA_GRIPPER_SOURCES if link in children]


def _gripper_points(robot: Any, geom: Any, manifest_dir: Path) -> tuple[Points, Points]:
    """``(vertices in the box frame, faces)`` of a gripper entry's union mesh."""
    import numpy as np

    mesh = gripper_mesh_in_link_frame(robot, geom.link_name, manifest_dir)
    translation = np.asarray(geom.origin_xyz_rpy[:3], dtype=float)
    rotation = _rpy_to_matrix(*geom.origin_xyz_rpy[3:6])
    pts: Points = (np.asarray(mesh.vertices) - translation) @ rotation
    faces: Points = np.asarray(mesh.faces)
    return pts, faces


def _load_robot(path: Path) -> Any:
    from openral_core.schemas import RobotDescription

    return RobotDescription.from_yaml(str(path))


def _sources_for(robot_name: str) -> tuple[Path, dict[str, str]]:
    if robot_name not in ROBOT_MESH_SOURCES:
        msg = (
            f"no mesh source registered for robot {robot_name!r}; add one to "
            "ROBOT_MESH_SOURCES with the MJCF path and the per-link geom names"
        )
        raise KeyError(msg)
    rel, geoms = ROBOT_MESH_SOURCES[robot_name]
    return _robosuite_asset_root() / rel, geoms


def _emit(robot_path: Path) -> int:
    robot = _load_robot(robot_path)
    xml, geoms = _sources_for(robot.name)
    print(f"# tight_geometry for {robot.name}, derived from {xml}")
    print("# GENERATED by tools/generate_tight_geometry.py -- do not hand-edit.")
    if robot.name in ROBOT_MESH_SOURCES:
        # The gripper links' whole entries: box + 26-DOP + exact hull, fitted to the union mesh.
        from openral_cli.collision import render_blocks
        from openral_safety.urdf_lowering import LoweredCollisionModel, fit_link_with_tight_geometry

        fitted = [
            fit_link_with_tight_geometry(
                link, gripper_mesh_in_link_frame(robot, link, robot_path.parent)
            )
            for link in declared_gripper_links(robot)
        ]
        block, _ = render_blocks(LoweredCollisionModel(collision_geometry=fitted))
        print("\n# --- gripper links (whole entries) ---")
        print(block.split("collision_geometry:\n", 1)[1], end="")
    for geom in robot.collision_geometry:
        geom_name = geoms.get(geom.link_name)
        if geom_name is None or geom.shape.shape != "box":
            continue
        pts = link_mesh_in_box_frame(xml, geom_name, geom.origin_xyz_rpy)
        derived = derive_tight_geometry(pts, geom.shape.half_extents_m)
        overhang = None
        if derived["hull_vertices_m"]:
            import numpy as np

            faces = link_mesh_faces(xml, geom_name)
            hull_pts = np.asarray(derived["hull_vertices_m"], dtype=float)
            sampled = hull_overhang_m(hull_pts, pts, faces)
            overhang = _round_up_m(sampled * _HULL_OVERHANG_SAFETY_MARGIN)
        print(f"\n# --- {geom.link_name} ---")
        print(
            f"#   mesh vertices {len(pts)}, hull vertices {derived['_hull_vertex_count']}, "
            f"stage 2 {'on' if derived['_stage2'] else 'OFF (over the vertex budget)'}, "
            f"DOP inward margin {derived['_dop_inward_margin_m'] * 1e3:.4f} mm"
            + (f", hull overhang {overhang * 1e3:.4f} mm" if overhang is not None else "")
        )
        print("    tight_geometry:")
        print("      dop_lo_m: [" + ", ".join(repr(v) for v in derived["dop_lo_m"]) + "]")
        print("      dop_hi_m: [" + ", ".join(repr(v) for v in derived["dop_hi_m"]) + "]")
        if derived["hull_vertices_m"]:
            print("      hull_vertices_m:")
            for v in derived["hull_vertices_m"]:
                print("        - [" + ", ".join(repr(c) for c in v) + "]")
            print(f"      hull_overhang_m: {overhang!r}")
        else:
            print("      hull_vertices_m: []")
    return 0


def _check(robot_path: Path) -> int:
    import numpy as np

    robot = _load_robot(robot_path)
    xml, geoms = _sources_for(robot.name)
    axes = _dop_axes()
    failures: list[str] = []
    checked = 0
    for geom in robot.collision_geometry:
        if geom.tight_geometry is None:
            continue
        geom_name = geoms.get(geom.link_name)
        if geom.link_name in PANDA_GRIPPER_SOURCES:
            pts, faces = _gripper_points(robot, geom, robot_path.parent)
        elif geom_name is None:
            failures.append(f"{geom.link_name}: declares tight_geometry but has no mesh source")
            continue
        else:
            pts = link_mesh_in_box_frame(xml, geom_name, geom.origin_xyz_rpy)
            faces = link_mesh_faces(xml, geom_name)
        checked += 1
        tight = geom.tight_geometry
        # The obligation the kernel cannot check: the true mesh is inside the DOP.
        proj = pts @ axes.T
        over = float((proj - np.asarray(tight.dop_hi_m)).max())
        under = float((np.asarray(tight.dop_lo_m) - proj).max())
        worst = max(over, under)
        if worst > 1e-9:
            failures.append(
                f"{geom.link_name}: mesh escapes its declared DOP by {worst * 1e3:.6f} mm"
            )
        if tight.hull_vertices_m:
            hull_pts = np.asarray(tight.hull_vertices_m, dtype=float)
            # And the mesh is inside the declared hull -- checked against every
            # facet, so a stale or truncated vertex list cannot pass.
            # reason: scipy ships no type stubs and scipy-stubs is not a workspace dependency.
            from scipy.spatial import ConvexHull

            hull = ConvexHull(hull_pts)
            normals = hull.equations[:, :3]
            offsets = hull.equations[:, 3]
            slack = float(((pts @ normals.T + offsets) / np.linalg.norm(normals, axis=1)).max())
            if slack > 1e-9:
                failures.append(
                    f"{geom.link_name}: mesh escapes its declared hull by {slack * 1e3:.6f} mm"
                )
            # The other direction: re-sample the hull's overhang past the real
            # mesh, at a FINER grid than generation used, and refuse a shipped
            # number a denser sample would exceed. A generator checking its own
            # output at the same resolution would just reproduce it -- the
            # margin in `_emit` is what makes this independent re-sample a
            # real check rather than a coin flip against grid placement.
            fresh = hull_overhang_m(
                hull_pts, pts, faces, samples_per_edge=32, max_samples=CHECK_MAX_SAMPLES
            )
            declared = tight.hull_overhang_m
            if declared is None:
                failures.append(f"{geom.link_name}: ships a hull but no hull_overhang_m")
            elif fresh > declared + 1e-6:
                failures.append(
                    f"{geom.link_name}: hull_overhang_m={declared * 1e3:.4f} mm understates the "
                    f"resampled overhang of {fresh * 1e3:.4f} mm"
                )
        elif tight.hull_overhang_m is not None:
            failures.append(
                f"{geom.link_name}: hull_overhang_m is set but hull_vertices_m is empty"
            )
        print(
            f"{geom.link_name}: mesh {len(pts)} vtx, declared hull "
            f"{len(tight.hull_vertices_m)} vtx, mesh-outside-DOP {worst * 1e3:+.9f} mm"
        )
    if checked == 0:
        print(f"{robot.name}: no link declares tight_geometry")
    for line in failures:
        print(f"FAIL {line}", file=sys.stderr)
    return 3 if failures else 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("emit", "check"))
    parser.add_argument(
        "--robot",
        type=Path,
        default=REPO_ROOT / "robots" / "panda_mobile" / "robot.yaml",
        help="path to the robot manifest",
    )
    args = parser.parse_args(argv)
    if args.mode == "emit":
        return _emit(args.robot)
    return _check(args.robot)


if __name__ == "__main__":
    raise SystemExit(main())
