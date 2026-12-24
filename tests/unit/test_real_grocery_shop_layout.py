"""Real Grocery Shop: the exported layout, its deploy zones and the tools that write them.

The composed MuJoCo scene is tested in
``tests/sim/test_openamrobot_v2_upstream_hal_real_grocery_shop.py``.
"""

from __future__ import annotations

import importlib.util
import itertools
import json
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml
from openral_core.exceptions import ROSConfigError
from openral_hal._real_grocery_shop_assets import compose_real_grocery_shop_mjcf

ROOT = Path(__file__).resolve().parents[2]
ASSETS = ROOT / "scenes/deploy/assets/real_grocery_shop"
DEPLOY = ROOT / "scenes/deploy/openamrobot_v2_upstream_real_grocery_shop.yaml"

_spec = importlib.util.spec_from_file_location(
    "export_real_grocery_shop", ROOT / "tools/export_real_grocery_shop.py"
)
assert _spec is not None and _spec.loader is not None
tool = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(tool)


@pytest.fixture(scope="module")
def layout() -> dict[str, Any]:
    doc: dict[str, Any] = json.loads((ASSETS / "layout.json").read_text())
    return doc


def test_graspable_products_keep_the_grasp_gap(layout: dict[str, Any]) -> None:
    items = layout["items"]
    for a, b in itertools.combinations(items, 2):
        if not (a["graspable"] or b["graspable"]):
            continue
        if (a["aisle"], a["side"], a["level"]) != (b["aisle"], b["side"], b["level"]):
            continue
        dx = abs(a["xy"][0] - b["xy"][0]) - (a["fx"] + b["fx"]) / 2
        dy = abs(a["xy"][1] - b["xy"][1]) - (a["d"] + b["d"]) / 2
        assert max(dx, dy) >= layout["grasp_gap_m"] - 1e-6, (a["group"], b["group"])


def test_only_graspable_front_rows_are_free(layout: dict[str, Any]) -> None:
    items = layout["items"]
    assert all(i["free"] == (i["graspable"] and i["row"] == 0) for i in items)
    assert any(i["free"] for i in items) and any(not i["graspable"] for i in items)


def test_every_graspable_group_has_a_map_zone_around_it(layout: dict[str, Any]) -> None:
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


def test_swaps_move_their_groups_to_the_new_product(layout: dict[str, Any]) -> None:
    swaps = json.loads((ASSETS / "swaps.json").read_text())
    groups = {i["group"] for i in layout["items"]}
    for old, new in swaps.items():
        assert old not in groups
        assert f"{old.rsplit('_', 1)[0]}_{new}" in groups


def test_the_committed_layout_and_deploy_scene_are_the_tools_output() -> None:
    assert tool.main(["--check"]) == 0


def test_check_reports_a_stale_file_and_another_out_leaves_the_repo_alone(tmp_path: Path) -> None:
    for name in ("store.json", "plan.json", "swaps.json"):
        shutil.copy(ASSETS / name, tmp_path / name)
    before = DEPLOY.stat().st_mtime_ns
    assert tool.main(["--out", str(tmp_path), "--check"]) == 1  # nothing written there yet
    assert tool.main(["--out", str(tmp_path)]) == 0
    assert (tmp_path / DEPLOY.name).read_text() == DEPLOY.read_text()
    assert DEPLOY.stat().st_mtime_ns == before
    assert tool.main(["--out", str(tmp_path), "--check"]) == 0
    (tmp_path / "layout.json").write_text("{}")
    assert tool.main(["--out", str(tmp_path), "--check"]) == 1


def test_the_store_names_every_asset_file_once() -> None:
    """No file is missing, unused or a copy of another (``dedupe``)."""
    store = json.loads((ASSETS / "store.json").read_text())
    holders = [*store["static_repeated"], *store["products"].values()]
    meshes = {p["mesh"] for p in store["static_visuals"]}
    meshes |= {p["mesh"] for h in holders for p in h["parts"]}
    meshes |= {p["hull"] for p in store["products"].values()}
    textures = {m["texture"] for m in store["materials"].values()} - {None}
    assert meshes == {p.name for p in (ASSETS / "meshes").iterdir()}
    assert textures == {p.name for p in (ASSETS / "textures").iterdir()}


def test_dedupe_keeps_one_file_per_content_but_hulls_apart(tmp_path: Path) -> None:
    (tmp_path / "meshes").mkdir()
    (tmp_path / "textures").mkdir()
    for name in ("a_0.obj", "b_0.obj", "a_hull.obj", "b_hull.obj"):
        (tmp_path / "meshes" / name).write_text("v 0 0 0\n")
    (tmp_path / "meshes" / "c_0.obj").write_text("v 1 0 0\n")
    (tmp_path / "textures" / "t.png").write_bytes(b"png")
    store: dict[str, Any] = {
        "materials": {"m": {"texture": "t.png"}, "n": {"texture": None}},
        "static_visuals": [{"mesh": "c_0.obj", "material": "n"}],
        "static_repeated": [],
        "products": {
            v: {"parts": [{"mesh": f"{v}_0.obj", "material": "m"}], "hull": f"{v}_hull.obj"}
            for v in ("a", "b")
        },
    }
    assert tool.dedupe(store, tmp_path) == 2
    assert store["products"]["b"] == {
        "parts": [{"mesh": "a_0.obj", "material": "m"}],
        "hull": "a_hull.obj",
    }
    assert {p.name for p in (tmp_path / "meshes").iterdir()} == {"a_0.obj", "a_hull.obj", "c_0.obj"}


@pytest.mark.parametrize("params", [{"seed": -1}, {"seed": 1.5}, {"front_fill": 1.5}])
def test_bad_composition_params_are_config_errors(params: dict[str, Any]) -> None:
    with pytest.raises(ROSConfigError, match=next(iter(params))):
        compose_real_grocery_shop_mjcf(**params)
