"""Real Grocery Shop: the exported layout, its deploy zones and the composed MuJoCo scene."""

from __future__ import annotations

import itertools
import json
from pathlib import Path

import numpy as np
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
ASSETS = ROOT / "scenes/deploy/assets/real_grocery_shop"
DEPLOY = ROOT / "scenes/deploy/openamrobot_v2_upstream_real_grocery_shop.yaml"


@pytest.fixture(scope="module")
def layout() -> dict:
    return json.loads((ASSETS / "layout.json").read_text())


def test_graspable_products_keep_the_grasp_gap(layout: dict) -> None:
    items = layout["items"]
    for a, b in itertools.combinations(items, 2):
        if not (a["graspable"] or b["graspable"]):
            continue
        if (a["aisle"], a["side"], a["level"]) != (b["aisle"], b["side"], b["level"]):
            continue
        dx = abs(a["xy"][0] - b["xy"][0]) - (a["fx"] + b["fx"]) / 2
        dy = abs(a["xy"][1] - b["xy"][1]) - (a["d"] + b["d"]) / 2
        assert max(dx, dy) >= layout["grasp_gap_m"] - 1e-6, (a["group"], b["group"])


def test_only_graspable_front_rows_are_free(layout: dict) -> None:
    items = layout["items"]
    assert all(i["free"] == (i["graspable"] and i["row"] == 0) for i in items)
    assert any(i["free"] for i in items) and any(not i["graspable"] for i in items)


def test_every_graspable_group_has_a_map_zone_around_it(layout: dict) -> None:
    from openral_core.schemas import DeployScene

    scene = DeployScene.from_yaml(str(DEPLOY))
    zones = {z.name: z.region for z in scene.place_zones}
    assert "packing_tote" in zones
    sx, sy = layout["spawn_xy"]
    for it in layout["items"]:
        if not it["graspable"]:
            continue
        r = zones[it["group"]]
        assert r.frame_id == "map"
        c, h = np.array(r.pose.xyz), np.array(r.half_extents)
        centre = np.array([it["xy"][0] - sx, it["xy"][1] - sy, it["z"] + it["h"] / 2])
        half = np.array([it["fx"] / 2, it["d"] / 2, it["h"] / 2])
        assert np.all(centre - half >= c - h - 1e-3) and np.all(centre + half <= c + h + 1e-3), it[
            "group"
        ]


def test_deploy_scene_publishes_the_map_its_zones_use() -> None:
    doc = yaml.safe_load(DEPLOY.read_text())
    assert doc["runtime"]["enable_slam"] and doc["runtime"]["enable_nav2"]


def test_compose_seeds_the_front_row_and_settles() -> None:
    mujoco = pytest.importorskip("mujoco")
    from openral_hal._real_grocery_shop_assets import compose_real_grocery_shop_mjcf

    def free_items(xml: str) -> set[str]:
        m = mujoco.MjModel.from_xml_string(xml)
        return {m.body(b).name for b in range(m.nbody) if m.body(b).name.startswith("item_")}

    xml0, _ = compose_real_grocery_shop_mjcf(seed=0)
    assert free_items(xml0) != free_items(compose_real_grocery_shop_mjcf(seed=1)[0])
    assert not free_items(compose_real_grocery_shop_mjcf(front_fill=0.0)[0])

    m = mujoco.MjModel.from_xml_string(xml0)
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


def test_swaps_move_their_groups_to_the_new_product(layout: dict) -> None:
    swaps = json.loads((ASSETS / "swaps.json").read_text())
    groups = {i["group"] for i in layout["items"]}
    for old, new in swaps.items():
        assert old not in groups
        assert f"{old.rsplit('_', 1)[0]}_{new}" in groups
