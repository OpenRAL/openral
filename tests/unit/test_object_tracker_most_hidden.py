"""``_most_hidden`` on crops narrower than its beside band (openral-pro#109: the tracker died)."""

import numpy as np
import pytest
from openral_world_state.object_tracker.tracker import _BESIDE_MIN_PX, _BESIDE_PX, _most_hidden


@pytest.mark.parametrize("shape", [(6, 2), (2, 6), (1, 1), (0, 1), (1, 0), (0, 0)])
def test_a_crop_narrower_than_the_band_does_not_raise(shape: tuple[int, int]) -> None:
    region = np.ones(shape, dtype=bool)
    robot = np.zeros(shape, dtype=bool)
    if region.size:
        robot[0, 0] = True
    _most_hidden(region, robot)  # the bound: no ValueError from the shifted slices


def test_a_narrow_crop_still_finds_the_component_beside_the_robot() -> None:
    h = max(_BESIDE_MIN_PX, 2 * _BESIDE_PX + 2)
    region = np.ones((h, 2), dtype=bool)
    robot = np.zeros((h, 2), dtype=bool)
    robot[:, 0] = True
    hidden = _most_hidden(region, robot)
    assert hidden is not None and hidden.all()
