"""The tracker marks a scene carrier back into its grid copy (issue #844, ``cover.py``)."""

from __future__ import annotations

import numpy as np
import pytest
from openral_core.exceptions import ROSConfigError
from openral_core.perception_geometry import VoxelLattice
from openral_world_state.object_tracker import carrier_boxes_by_frame, with_carrier_boxes

# The AMR aisle tote's floor slab on `lift_carriage_link` (openral-pro amr_shelf_aisle).
FLOOR = [0.37, 0.0, -0.42, 0.0, 0.0, 0.0, 0.12, 0.18, 0.005]


def test_params_group_by_frame_and_refuse_bad_shapes() -> None:
    boxes = carrier_boxes_by_frame(["lift", "lift"], FLOOR + FLOOR)
    assert list(boxes) == ["lift"] and boxes["lift"].shape == (2, 9)
    assert carrier_boxes_by_frame([""], [0.0]) == {}
    with pytest.raises(ROSConfigError):
        carrier_boxes_by_frame(["lift"], FLOOR[:8])
    with pytest.raises(ROSConfigError):
        carrier_boxes_by_frame(["lift", ""], FLOOR + FLOOR)
    with pytest.raises(ROSConfigError):
        carrier_boxes_by_frame(["lift"], [*FLOOR[:8], float("nan")])


def test_the_floor_is_marked_where_the_link_puts_it_and_nothing_is_cleared() -> None:
    res = 0.015
    occupancy = np.zeros(60**3, np.uint8)
    occupancy[0] = 1  # a world cell far from the tote
    grid = VoxelLattice(
        "base_footprint", (-0.45, -0.45, 0.0), (0, 0, 0, 1.0), res, (60, 60, 60), occupancy
    )
    t_link = np.eye(4)
    t_link[2, 3] = 0.83  # lift carriage height: the floor lands at z 0.41
    out = with_carrier_boxes(grid, np.asarray([FLOOR]), t_link)
    centres = out.occupied_centers()
    floor = centres[np.abs(centres[:, 2] - 0.41) < res]
    assert len(floor) > 100
    assert np.all(np.abs(floor[:, 0] - 0.37) <= 0.12 + res)
    assert out.occupancy[0] == 1, "nothing is cleared"
    assert grid.occupancy.sum() == 1, "the input grid is not modified"
