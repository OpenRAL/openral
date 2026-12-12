"""ROS-free maths behind the MoveIt world-octomap bridge (numpy only).

The safety kernel checks an oriented voxel lattice (``openral_msgs/OccupancyVoxels``);
MoveIt plans against an octomap. These functions decode the lattice, drop the cells the
robot already touches (MoveIt 2.12 refuses a start state in collision) and encode the rest
as an OcTree binary stream (octomap ``OccupancyOcTreeBase::writeBinaryNode`` format), so
``move_group`` plans around the voxels the kernel checks.

Where the two worlds differ: MoveIt's octomap lacks the cells next to the robot's pose when
the grid arrived (``cells_clear_of_robot``). MoveIt has no contact allowance: a start state
touching any cell is refused outright, so a robot resting against an object, or one whose
own body leaks into the grid, could never plan. The kernel keeps every cell and checks each
waypoint against it; the contact it tolerates is its own declared allowances (the grasp
region's contact links, workspace contact), not a hole in the grid. So a plan through a
dropped cell is not refused by MoveIt but is still refused by the kernel unless one of its
allowances covers the contact.

Octree convention (octomap 1.10, depth 16): the key of coordinate ``c`` is
``floor(c / res) + 32768`` and a key's cell centre is ``(key - 32768 + 0.5) * res``. So grid
cell ``(ix, iy, iz)`` is key ``(ix, iy, iz) + 32768`` and its centre is at
``((i + 0.5) * res)`` in the lattice's OWN frame: the octomap pose is exactly the grid pose,
no shift.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
from numpy.typing import NDArray

from openral_core.exceptions import ROSConfigError
from openral_core.kinematics import transform_from_xyz_rpy
from openral_core.schemas import (
    BoxShape,
    CapsuleShape,
    LinkCollisionGeometry,
    SphereShape,
)

OCTREE_KEY_OFFSET = 32768
"""``tree_max_val`` of octomap's depth-16 tree; added to a signed cell index to get its key."""

_OCTREE_DEPTH = 16
_UNIT_QUAT_TOL = 1e-3


def occupied_cell_indices(
    occupancy: Sequence[int] | NDArray[np.uint8], size_x: int, size_y: int, size_z: int
) -> NDArray[np.int64]:
    """``(N, 3)`` ``(ix, iy, iz)`` of every non-zero cell of a row-major, x-fastest grid.

    Args:
        occupancy: Flat cells, ``idx = x + size_x * (y + size_y * z)``; non-zero is occupied.
        size_x: Cells along x.
        size_y: Cells along y.
        size_z: Cells along z.

    Raises:
        ROSConfigError: ``len(occupancy) != size_x * size_y * size_z``.

    Example:
        >>> occupied_cell_indices([0, 1, 0, 0, 0, 0, 0, 1], 2, 2, 2).tolist()
        [[1, 0, 0], [1, 1, 1]]
    """
    flat = np.asarray(occupancy)
    if flat.size != size_x * size_y * size_z:
        raise ROSConfigError(
            f"occupancy has {flat.size} cells, expected {size_x}*{size_y}*{size_z}."
        )
    idx = np.flatnonzero(flat)
    ix = idx % size_x
    iy = (idx // size_x) % size_y
    iz = idx // (size_x * size_y)
    return np.stack([ix, iy, iz], axis=1).astype(np.int64)


def quat_to_matrix(q_xyzw: Sequence[float]) -> NDArray[np.float64]:
    """``(3, 3)`` rotation of a unit quaternion ``(x, y, z, w)``.

    Raises:
        ROSConfigError: The quaternion is not unit length (the all-zero unset default
            included): a silently assumed identity would misplace the whole world.

    Example:
        >>> quat_to_matrix((0.0, 0.0, 0.0, 1.0)).tolist()
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    """
    x, y, z, w = (float(v) for v in q_xyzw)
    n = float(np.sqrt(x * x + y * y + z * z + w * w))
    if not np.isfinite(n) or abs(n - 1.0) > _UNIT_QUAT_TOL:
        raise ROSConfigError(f"grid orientation {tuple(q_xyzw)} is not a unit quaternion.")
    x, y, z, w = x / n, y / n, z / n, w / n
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def grid_pose(origin: Sequence[float], q_xyzw: Sequence[float]) -> NDArray[np.float64]:
    """``(4, 4)`` pose of the lattice (voxel (0,0,0)'s min corner) in the message frame.

    Example:
        >>> grid_pose((1.0, 2.0, 3.0), (0.0, 0.0, 0.0, 1.0))[:3, 3].tolist()
        [1.0, 2.0, 3.0]
    """
    t = np.eye(4, dtype=np.float64)
    t[:3, :3] = quat_to_matrix(q_xyzw)
    t[:3, 3] = [float(v) for v in origin]
    return t


def _distance_to_shape(
    p: NDArray[np.float64],
    shape: CapsuleShape | SphereShape | BoxShape,
) -> NDArray[np.float64]:
    """Distance from points ``(N, 3)`` in the primitive frame to its surface (0 inside)."""
    if isinstance(shape, SphereShape):
        return np.asarray(np.maximum(np.linalg.norm(p, axis=1) - shape.radius_m, 0.0), np.float64)
    if isinstance(shape, CapsuleShape):
        q = p.copy()
        q[:, 2] -= np.clip(p[:, 2], -shape.length_m / 2.0, shape.length_m / 2.0)
        return np.asarray(np.maximum(np.linalg.norm(q, axis=1) - shape.radius_m, 0.0), np.float64)
    out = np.abs(p) - np.asarray(shape.half_extents_m, dtype=np.float64)
    return np.asarray(np.linalg.norm(np.maximum(out, 0.0), axis=1), np.float64)


def cells_clear_of_robot(
    indices: NDArray[np.int64],
    resolution: float,
    t_frame_grid: NDArray[np.float64],
    geometry: Sequence[LinkCollisionGeometry],
    link_poses: Mapping[str, NDArray[np.float64]],
    padding_m: float,
) -> NDArray[np.int64]:
    """The cells of ``indices`` whose centre is more than ``padding_m`` from every link volume.

    MoveIt's octomap only (see the module docstring): the dropped cells stay in the grid the
    kernel checks. ``moveit_scene_node``'s default ``padding_m``, half the cell diagonal plus
    5 mm, drops every cell any part of which can touch a link volume (a cell reaches half its
    diagonal from its centre), with 5 mm for the TF and primitive-fit error.

    Args:
        indices: ``(N, 3)`` occupied cell indices.
        resolution: Cell edge in metres.
        t_frame_grid: ``(4, 4)`` lattice pose in the common frame (see ``grid_pose``).
        geometry: The manifest's ``collision_geometry`` primitives.
        link_poses: ``link_name -> (4, 4)`` link pose in the same common frame. A geometry
            whose link has no pose is skipped.
        padding_m: A cell is dropped when its centre is within this distance of a primitive.

    Example:
        >>> geo = [LinkCollisionGeometry(link_name="hand", shape=SphereShape(radius_m=0.05))]
        >>> cells = np.array([[0, 0, 0], [10, 0, 0]])
        >>> cells_clear_of_robot(cells, 0.1, np.eye(4), geo, {"hand": np.eye(4)}, 0.05).tolist()
        [[10, 0, 0]]
    """
    if len(indices) == 0:
        return indices
    centres = (indices + 0.5) * resolution @ t_frame_grid[:3, :3].T + t_frame_grid[:3, 3]
    near = np.zeros(len(indices), dtype=bool)
    for g in geometry:
        t_link = link_poses.get(g.link_name)
        if t_link is None:
            continue
        t_prim = t_link @ transform_from_xyz_rpy(g.origin_xyz_rpy[:3], g.origin_xyz_rpy[3:])
        local = (centres - t_prim[:3, 3]) @ t_prim[:3, :3]  # R^T (c - t)
        near |= _distance_to_shape(local, g.shape) <= padding_m
    return np.asarray(indices[~near], np.int64)


def octree_binary(keys: NDArray[np.integer] | Sequence[Sequence[int]]) -> bytes:
    """OcTree binary stream (octomap ``writeBinaryData``) with the given occupied leaf keys.

    Depth-first, 2 bytes per inner node: child ``i`` (``i = bx + 2*by + 4*bz`` from the key
    bits at that level, MSB first from bit 15) owns bits ``2i, 2i+1`` of a little-endian
    16-bit word, as a 2-bit value: 1 free leaf, 2 occupied leaf, 3 inner node, 0 unknown
    (octomap's bit pair ``child[2i]=0, child[2i+1]=1`` is an occupied leaf). Only occupied
    leaves are written; the tree is not pruned. An empty ``keys`` gives ``b""``.

    Args:
        keys: ``(N, 3)`` octree keys in ``[0, 65536)``, i.e. cell index + ``OCTREE_KEY_OFFSET``.

    Raises:
        ROSConfigError: A key is outside ``[0, 65536)``.

    Example:
        >>> octree_binary([(32768, 32768, 32768)]).hex()[:8]
        '00c00300'
    """
    k = np.unique(np.asarray(keys, dtype=np.int64).reshape(-1, 3), axis=0)
    if len(k) == 0:
        return b""
    if k.min() < 0 or k.max() >= 2 * OCTREE_KEY_OFFSET:
        raise ROSConfigError("octree key outside the depth-16 tree (|cell index| >= 32768).")
    out = bytearray()

    def node(sub: NDArray[np.int64], bit: int) -> None:
        child = (
            ((sub[:, 0] >> bit) & 1)
            | (((sub[:, 1] >> bit) & 1) << 1)
            | (((sub[:, 2] >> bit) & 1) << 2)
        )
        word = 0
        for i in np.unique(child):
            word |= (2 if bit == 0 else 3) << (2 * int(i))
        out.extend(word.to_bytes(2, "little"))
        if bit:
            for i in np.unique(child):
                node(sub[child == i], bit - 1)

    node(k, _OCTREE_DEPTH - 1)
    return bytes(out)
