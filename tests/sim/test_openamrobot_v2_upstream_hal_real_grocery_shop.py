"""Real Grocery Shop around the OpenAMRobot 2.0 twin: the seed picks products, all of them rest."""

from __future__ import annotations

import numpy as np
import pytest
from openral_core.assets import AssetFetchError
from openral_core.exceptions import ROSConfigError
from openral_hal._real_grocery_shop_assets import compose_real_grocery_shop_mjcf

mujoco = pytest.importorskip("mujoco")


def _compose(seed: int = 0, front_fill: float = 0.6) -> str:
    try:
        return compose_real_grocery_shop_mjcf(seed=seed, front_fill=front_fill)[0]
    except ROSConfigError as exc:
        if not isinstance(exc.__cause__, AssetFetchError):
            raise  # a broken scene fails; only an unreachable mesh clone skips
        pytest.skip(f"openamrobot_v2_upstream twin unavailable: {exc}")


def _free_items(xml: str) -> set[str]:
    m = mujoco.MjModel.from_xml_string(xml)
    return {m.body(b).name for b in range(m.nbody) if m.body(b).name.startswith("item_")}


def test_the_seed_and_the_fill_pick_the_front_row() -> None:
    assert _free_items(_compose(seed=0)) != _free_items(_compose(seed=1))
    assert not _free_items(_compose(front_fill=0.0))


def test_free_products_and_the_tote_rest_where_they_start() -> None:
    m = mujoco.MjModel.from_xml_string(_compose())
    d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, 0)
    mujoco.mj_forward(m, d)
    bodies = [
        b for b in range(m.nbody) if m.body(b).name.startswith("item_") or m.body(b).name == "tote"
    ]
    start = d.xpos[bodies].copy()
    for _ in range(500):  # 1 s
        mujoco.mj_step(m, d)
    assert np.linalg.norm(d.xpos[bodies] - start, axis=1).max() < 0.005
