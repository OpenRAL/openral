"""moveit_scene: oriented-grid decode, robot-volume clearing, OcTree binary encoder."""

from __future__ import annotations

import numpy as np
import pytest
from openral_core.exceptions import ROSConfigError
from openral_core.moveit_scene import (
    OCTREE_KEY_OFFSET,
    cells_clear_of_robot,
    grid_pose,
    occupied_cell_indices,
    octree_binary,
)
from openral_core.schemas import BoxShape, CapsuleShape, LinkCollisionGeometry, SphereShape

_S = np.sqrt(0.5)
_RZ90 = (0.0, 0.0, _S, _S)  # +90 deg about z, xyzw


def _decode(data: bytes) -> set[tuple[int, int, int]]:
    """Reference decoder mirroring octomap's readBinaryNode (occupied leaves only)."""
    pos = 0
    out: set[tuple[int, int, int]] = set()

    def node(prefix: tuple[int, int, int], bit: int) -> None:
        nonlocal pos
        word = int.from_bytes(data[pos : pos + 2], "little")
        pos += 2
        for i in range(8):
            v = (word >> (2 * i)) & 3
            key = (
                prefix[0] | ((i & 1) << bit),
                prefix[1] | (((i >> 1) & 1) << bit),
                prefix[2] | (((i >> 2) & 1) << bit),
            )
            if v == 2:
                out.add(key)
            elif v == 3:
                node(key, bit - 1)

    node((0, 0, 0), 15)
    assert pos == len(data)
    return out


def test_indices_x_fastest() -> None:
    occ = np.zeros(2 * 3 * 4, np.uint8)
    occ[1 + 2 * (2 + 3 * 3)] = 100  # (1, 2, 3)
    occ[0] = 1
    assert occupied_cell_indices(occ, 2, 3, 4).tolist() == [[0, 0, 0], [1, 2, 3]]
    with pytest.raises(ROSConfigError):
        occupied_cell_indices(occ, 2, 3, 5)


def test_grid_pose_oriented_and_refuses_non_unit() -> None:
    t = grid_pose((1.0, 0.0, 0.0), _RZ90)
    assert np.allclose(t @ [1, 0, 0, 1], [1, 1, 0, 1])  # lattice x axis -> frame +y
    for bad in ((0, 0, 0, 0), (0, 0, 0, 2.0)):
        with pytest.raises(ROSConfigError):
            grid_pose((0, 0, 0), bad)


def _geo(
    shape: SphereShape | CapsuleShape | BoxShape, rpy_z: float = 0.0
) -> list[LinkCollisionGeometry]:
    return [
        LinkCollisionGeometry(link_name="l", shape=shape, origin_xyz_rpy=(0, 0, 0, 0, 0, rpy_z))
    ]


def _keep(cells: list[list[int]], geo: list[LinkCollisionGeometry], pad: float, t_link=None):  # type: ignore[no-untyped-def]
    t_link = np.eye(4) if t_link is None else t_link
    res = cells_clear_of_robot(np.array(cells), 1.0, np.eye(4), geo, {"l": t_link}, pad)
    return res.tolist()


def test_clear_sphere_padding() -> None:
    geo = _geo(SphereShape(radius_m=1.0))
    cells = [[0, 0, 0], [2, 0, 0], [5, 0, 0]]  # centres at x = 0.5, 2.5, 5.5 (+0.5 in y, z)
    assert _keep(cells, geo, 0.0) == [[2, 0, 0], [5, 0, 0]]
    assert _keep(cells, geo, 1.6) == [[5, 0, 0]]  # padding grows the volume


def test_clear_capsule_along_local_z_and_link_pose() -> None:
    geo = _geo(CapsuleShape(radius_m=0.1, length_m=4.0))  # segment z in [-2, 2]
    near, far = [0, 0, 1], [0, 0, 10]  # near is 0.707 off the axis, inside the segment span
    assert _keep([near, far], geo, 0.7) == [far]
    assert _keep([near, far], geo, 0.5) == [near, far]
    t = np.eye(4)
    t[:3, 3] = [0, 0, 8]  # link moved up: the far cell is now beside the capsule
    assert _keep([near, far], geo, 0.8, t) == [near]


def test_clear_box_and_missing_link_skipped() -> None:
    geo = _geo(BoxShape(half_extents_m=(1.0, 0.2, 0.2)), rpy_z=float(np.pi / 2))  # long axis -> y
    assert _keep([[0, 0, 0], [3, 0, 0]], geo, 0.5) == [[3, 0, 0]]
    cells = np.array([[0, 0, 0]])
    assert cells_clear_of_robot(cells, 1.0, np.eye(4), geo, {}, 9.0).tolist() == [[0, 0, 0]]


def test_clear_uses_oriented_lattice() -> None:
    geo = _geo(SphereShape(radius_m=0.2))
    t_grid = grid_pose((0.0, 0.0, 0.0), _RZ90)  # lattice x -> frame y
    # cell (3,0,0) centre is at frame (-0.5, 3.5, 0.5); put the sphere there
    t_link = np.eye(4)
    t_link[:3, 3] = [-0.5, 3.5, 0.5]
    got = cells_clear_of_robot(np.array([[3, 0, 0], [0, 3, 0]]), 1.0, t_grid, geo, {"l": t_link}, 0)
    assert got.tolist() == [[0, 3, 0]]


def test_encoder_matches_octomap_bytes() -> None:
    # bytes of OcTree(0.05).updateNode(key (32768,)*3, true) -> writeBinaryData (octomap 1.10)
    expected = bytes.fromhex("00c0" + "0300" * 14 + "0200")
    assert octree_binary([(OCTREE_KEY_OFFSET,) * 3]) == expected
    assert octree_binary([]) == b""


def test_encoder_round_trip_and_range() -> None:
    rng = np.random.default_rng(1)
    keys = rng.integers(0, 65536, (300, 3))
    keys[:50] = rng.integers(32700, 32800, (50, 3))
    assert _decode(octree_binary(keys)) == {tuple(int(v) for v in k) for k in keys}
    with pytest.raises(ROSConfigError):
        octree_binary([(65536, 0, 0)])
