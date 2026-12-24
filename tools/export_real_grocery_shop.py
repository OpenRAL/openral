#!/usr/bin/env python3
"""Export the OpenAMRobot roadmap store into ``scenes/deploy/assets/real_grocery_shop/`` (Real Grocery Shop).

Source: the 3D dark store of ``docs.openamrobot.ai/assets/roadmap/robot.html``
(``openAMRobot/openamrobot-docs``, ``docs/assets/roadmap/robot.html``, CC-BY-4.0). The page
builds its store procedurally in three.js: two aisles of shelf runs filled from a
planogram, a product catalogue of 20 product types (42 colour variants), a packing
table, a chiller wall, a roll cage, a pallet and floor tape. Its geometry exists only in
the running page, so the export has two steps.

1. Dump the live scene. Serve a copy of the page (``robot.html`` plus its ``model/*.js``)
   from a local server that stores POST bodies, open it in a browser and run
   ``DUMP_JS`` (below) in the page. It posts ``store.json`` (every mesh under the
   ``store`` group: geometry, materials, world matrix, instance matrices) and
   ``textures.json`` (every texture as a PNG data URL) to the server.
2. Convert: ``python tools/export_real_grocery_shop.py --dump <dir with the two files> --page
   robot.html``. This writes the MuJoCo assets:

   * ``meshes/static_*.obj``: the store's fixed visuals (shelving, walls, signs, floor
     tape, table, cage, chillers), merged per material, in the page's store frame;
   * ``meshes/<variant>_<part>.obj``: one product variant's visual parts, one per
     material, in the item frame (base centre at the origin, front facing -y);
   * ``textures/*.png``: label, sign and tile images;
   * ``store.json``: materials, static visuals, static collision boxes, the page's own
     product placements (for checking the layout port) and the dock and table poses;
   * ``plan.json``: the shelf constants, the two aisles' planograms and the product
     catalogue (size, mass, grasp), parsed from the page source.

   Files that would be byte-identical are written once (``dedupe``).

A run without arguments rebuilds ``layout.json`` and the deploy scene from the committed
``store.json``, ``plan.json`` and ``swaps.json``; ``--check`` compares them instead and
writes nothing.

The page's store frame: z up, aisle 3 centred on y = 0, aisle 4 on y = -2.1, shelf runs
from x = 0 to 3 m, the dock at (-1.25, -2.15). ``openral_hal._real_grocery_shop_assets`` places it.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

Arr = npt.NDArray[Any]

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "scenes/deploy/assets/real_grocery_shop"

DUMP_JS = r"""
const S = window.__sim; const store = S.scene.getObjectByName('store'); store.updateMatrixWorld(true);
const geoms = {}, mats = {}, texs = {}, meshes = [];
function tex(t) {
  if (!t) return null; if (texs[t.uuid]) return t.uuid;
  const img = t.image, c = document.createElement('canvas'), w = img.width, h = img.height;
  if (!w || !h) return null; c.width = w; c.height = h; const x = c.getContext('2d');
  if (img.data) { const d = x.createImageData(w, h); d.data.set(img.data); x.putImageData(d, 0, 0); }
  else x.drawImage(img, 0, 0);
  texs[t.uuid] = {w, h, repeat: [t.repeat.x, t.repeat.y], offset: [t.offset.x, t.offset.y],
                  flipY: t.flipY, url: c.toDataURL('image/png')};
  return t.uuid;
}
function mat(m) {
  if (!mats[m.uuid]) mats[m.uuid] = {type: m.type, color: m.color ? m.color.getHexString() : null,
    opacity: m.opacity, transparent: m.transparent, rough: m.roughness, metal: m.metalness,
    map: tex(m.map), visible: m.visible};
  return m.uuid;
}
function geom(g) {
  if (geoms[g.uuid]) return g.uuid; const a = g.attributes, r = (v) => Math.round(v * 1e5) / 1e5;
  geoms[g.uuid] = {pos: Array.from(a.position.array).map(r), pos_isize: a.position.itemSize,
    uv: a.uv ? Array.from(a.uv.array).map(r) : null,
    index: g.index ? Array.from(g.index.array) : null, groups: g.groups};
  return g.uuid;
}
store.traverse(o => {
  if (!o.isMesh) return;
  const ms = Array.isArray(o.material) ? o.material.map(mat) : [mat(o.material)];
  const e = {name: o.name, parent: o.parent ? o.parent.name : '', visible: o.visible,
             geom: geom(o.geometry), mats: ms, world: Array.from(o.matrixWorld.elements)};
  if (o.isInstancedMesh)
    e.inst = Array.from(o.instanceMatrix.array).slice(0, o.count * 16).map(v => Math.round(v * 1e6) / 1e6);
  meshes.push(e);
});
await fetch('/out?name=store.json', {method: 'POST', body: JSON.stringify({meshes, mats, geoms})});
await fetch('/out?name=textures.json', {method: 'POST', body: JSON.stringify(texs)});
"""

# A plane this large is a wall: it gets a 5 cm collision slab behind its face (lidar, SLAM).
_WALL_MIN_AREA_M2 = 1.0
_WALL_SLAB_M = 0.05


def _js_object(src: str, start: str) -> str:
    """The bracketed JS literal that begins at ``start`` (``Ve={``) in the page source."""
    i = src.index(start) + len(start) - 1
    open_, close, depth = src[i], {"{": "}", "[": "]"}[src[i]], 0
    for k in range(i, len(src)):
        depth += (src[k] == open_) - (src[k] == close)
        if depth == 0:
            return src[i : k + 1]
    raise ValueError(f"unbalanced literal after {start!r}")


def _js_to_json(lit: str) -> Any:  # reason: parsed JSON
    lit = re.sub(r"build:\w+,", "", lit)  # the mesh builder function, not data
    lit = re.sub(r"(?<=[{,])(\w+):", r'"\1":', lit)
    lit = re.sub(r"(?<![\w.])\.(\d)", r"0.\1", lit)
    return json.loads(lit.replace("\\xB7", "·").replace("\\xD7", "×"))


def parse_plan(page: Path) -> dict[str, Any]:
    """Shelf constants, aisle planograms and the product catalogue from the page source."""
    src = page.read_text()
    catalogue = _js_to_json(_js_object(src, "Ve={"))
    for extra in re.finditer(r"Object\.assign\(Ve,\{", src):  # the page adds types in batches
        catalogue.update(_js_to_json(_js_object(src[extra.start() :], "Object.assign(Ve,{")))
    return {
        "source": "docs.openamrobot.ai/assets/roadmap/robot.html (openamrobot-docs, CC-BY-4.0)",
        "shelf": _js_to_json(_js_object(src, "j0={")),
        "aisle_width_m": 1.1,
        "aisles": _js_to_json(_js_object(src, "_2=[")),
        "catalogue": catalogue,
        # The page's own OpenAMRobot gripper and payload figures (its grasp checker's).
        "robot": _js_to_json(_js_object(src, "we={")),
    }


def _mat4(elements: list[float]) -> Arr:
    return np.array(elements, dtype=float).reshape(4, 4).T  # three.js is column-major


def _triangles(g: dict[str, Any]) -> tuple[Arr, Arr, Arr, list[dict[str, Any]]]:
    pos = np.array(g["pos"], dtype=float).reshape(-1, g["pos_isize"])[:, :3]
    uv = np.array(g["uv"], dtype=float).reshape(-1, 2)
    index = np.array(g["index"] if g["index"] is not None else range(len(pos)), dtype=int)
    groups = g["groups"] or [{"start": 0, "count": len(index), "materialIndex": 0}]
    return pos, uv, index, groups


class _Obj:
    """One OBJ file being written: vertices, texcoords and triangles."""

    def __init__(self) -> None:
        self.v: list[Arr] = []
        self.vt: list[Arr] = []
        self.f: list[Arr] = []
        self.n = 0

    def add(self, pos: Arr, uv: Arr, tri: Arr) -> None:
        used, inv = np.unique(tri, return_inverse=True)
        self.v.append(pos[used])
        self.vt.append(uv[used])
        self.f.append(inv.reshape(-1, 3) + self.n)
        self.n += len(used)

    def write(self, path: Path) -> None:
        v, vt, f = np.vstack(self.v), np.vstack(self.vt), np.vstack(self.f) + 1
        lines = [f"v {a:.5f} {b:.5f} {c:.5f}" for a, b, c in v]
        lines += [f"vt {a:.5f} {b:.5f}" for a, b in vt]
        lines += [f"f {a}/{a} {b}/{b} {c}/{c}" for a, b, c in f]
        path.write_text("\n".join(lines) + "\n")


def _uv(uv: Arr, tex: dict[str, Any] | None) -> Arr:
    if tex is None:
        return uv
    out: Arr = uv * np.array(tex["repeat"]) + np.array(tex["offset"])
    return out


def _quat(world: Arr) -> list[float]:
    """``world``'s rotation as a MuJoCo quaternion (w, x, y, z), scale removed."""
    rot = world[:3, :3] / np.linalg.norm(world[:3, :3], axis=0)
    w = np.sqrt(max(0.0, 1 + rot[0, 0] + rot[1, 1] + rot[2, 2])) / 2
    if w > 1e-6:
        q = [
            w,
            (rot[2, 1] - rot[1, 2]) / (4 * w),
            (rot[0, 2] - rot[2, 0]) / (4 * w),
            (rot[1, 0] - rot[0, 1]) / (4 * w),
        ]
    else:  # a half turn: only axis-aligned half turns occur in the store
        q = [0.0, 0.0, 0.0, 0.0]
        q[1 + int(np.argmax(np.diag(rot)))] = 1.0
    return [round(float(v), 6) for v in q]


def _box(pos: Arr, world: Arr) -> dict[str, Any]:
    """The oriented box of a mesh's vertices under ``world`` (centre, half sizes, quat)."""
    lo, hi = pos.min(0), pos.max(0)
    centre = world[:3, :3] @ ((lo + hi) / 2) + world[:3, 3]
    half = (hi - lo) / 2 * np.linalg.norm(world[:3, :3], axis=0)
    return {
        "pos": np.round(centre, 5).tolist(),
        "half": np.round(half, 5).tolist(),
        "quat": _quat(world),
    }


def convert(dump: Path, page: Path, out: Path = OUT) -> dict[str, Any]:
    data = json.loads((dump / "store.json").read_text())
    textures = json.loads((dump / "textures.json").read_text())
    geoms, mats = data["geoms"], data["mats"]
    (out / "meshes").mkdir(parents=True, exist_ok=True)
    (out / "textures").mkdir(parents=True, exist_ok=True)

    tex_name: dict[str, str] = {}
    for i, (uid, tex) in enumerate(textures.items()):
        tex_name[uid] = f"tex_{i:03d}.png"
        (out / "textures" / tex_name[uid]).write_bytes(
            base64.b64decode(tex["url"].split(",", 1)[1])
        )

    mat_name: dict[str, str] = {}
    materials: dict[str, dict[str, Any]] = {}
    for i, (uid, m) in enumerate(mats.items()):
        mat_name[uid] = f"mat_{i:03d}"
        rgb = [int(m["color"][k : k + 2], 16) / 255 for k in (0, 2, 4)] if m["color"] else [1, 1, 1]
        alpha = m["opacity"] if m["transparent"] else 1.0
        materials[mat_name[uid]] = {
            "rgba": [round(c, 4) for c in rgb] + [round(alpha, 3)],
            "texture": tex_name.get(m["map"] or ""),
            "visible": m["visible"],
        }

    static: dict[str, _Obj] = {}
    colliders: list[dict[str, Any]] = []
    products: dict[str, dict[str, Any]] = {}
    repeated: list[dict[str, Any]] = []

    def parts_of(
        e: dict[str, Any], stem: str, pos: Arr, uv: Arr, index: Arr, groups: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        """One OBJ per material group of a shape, in its own frame."""
        out_parts = []
        for gi, grp in enumerate(groups):
            uid = e["mats"][min(grp["materialIndex"], len(e["mats"]) - 1)]
            tri = index[grp["start"] : grp["start"] + grp["count"]]
            if not len(tri) or not materials[mat_name[uid]]["visible"]:
                continue
            obj = _Obj()
            obj.add(pos, _uv(uv, textures.get(mats[uid]["map"] or "")), tri)
            obj.write(out / "meshes" / f"{stem}_{gi}.obj")
            out_parts.append({"mesh": f"{stem}_{gi}.obj", "material": mat_name[uid]})
        return out_parts

    for e in data["meshes"]:
        if not e["visible"]:
            continue
        pos, uv, index, groups = _triangles(geoms[e["geom"]])
        world = _mat4(e["world"])
        placed = (
            [
                world @ m
                for m in np.array(e["inst"], dtype=float).reshape(-1, 4, 4).transpose(0, 2, 1)
            ]
            if "inst" in e
            else [world]
        )
        if e["name"].startswith("products_"):  # a product variant: shape once, placements kept
            variant = e["name"][len("products_") :]
            parts = parts_of(e, variant, pos, uv, index, groups)
            hull = _Obj()  # all parts at once: MuJoCo collides with its convex hull
            hull.add(pos, uv, index)
            hull.write(out / "meshes" / f"{variant}_hull.obj")
            products[variant] = {
                "type": re.sub(r"\d+$", "", variant),
                "parts": parts,
                "hull": f"{variant}_hull.obj",
                "size": np.round(pos.max(0) - pos.min(0), 4).tolist(),
                "page_placements": [
                    [
                        round(float(m[0, 3]), 4),
                        round(float(m[1, 3]), 4),
                        round(float(m[2, 3]), 4),
                        round(float(np.arctan2(m[1, 0], m[0, 0])), 4),
                    ]
                    for m in placed
                ],
            }
            continue
        if "inst" in e:  # repeated furniture (the pallet's packs): shape once, placements kept
            stem = f"repeat{len(repeated)}"
            repeated.append(
                {
                    "parts": parts_of(e, stem, pos, uv, index, groups),
                    "placements": [
                        {"pos": np.round(w[:3, 3], 5).tolist(), "quat": _quat(w)} for w in placed
                    ],
                }
            )
            colliders += [_box(pos, w) for w in placed]
            continue
        for w in placed:
            wpos = pos @ w[:3, :3].T + w[:3, 3]
            for grp in groups:
                uid = e["mats"][min(grp["materialIndex"], len(e["mats"]) - 1)]
                if not materials[mat_name[uid]]["visible"]:
                    continue
                tri = index[grp["start"] : grp["start"] + grp["count"]]
                static.setdefault(mat_name[uid], _Obj()).add(
                    wpos, _uv(uv, textures.get(mats[uid]["map"] or "")), tri
                )
            ext = pos.max(0) - pos.min(0)
            if len(pos) == 24 or (len(pos) > 24 and min(ext) > 0.005):  # boxes, posts, wheels
                colliders.append(_box(pos, w))
            elif len(pos) == 4:  # a plane: walls get a slab behind their face
                lo, hi = wpos.min(0), wpos.max(0)
                d = hi - lo
                thin = int(np.argmin(d))
                if thin != 2 and np.prod(np.delete(d, thin)) >= _WALL_MIN_AREA_M2:
                    centre = (lo + hi) / 2
                    outward = 1.0 if centre[thin] > 0 else -1.0
                    centre[thin] += outward * _WALL_SLAB_M / 2
                    half = d / 2
                    half[thin] = _WALL_SLAB_M / 2
                    colliders.append(
                        {
                            "pos": np.round(centre, 5).tolist(),
                            "half": np.round(half, 5).tolist(),
                            "quat": [1, 0, 0, 0],
                        }
                    )

    visuals = []
    for name, obj in static.items():
        obj.write(out / "meshes" / f"static_{name}.obj")
        visuals.append({"mesh": f"static_{name}.obj", "material": name})
    store = {
        "source": "docs.openamrobot.ai/assets/roadmap/robot.html (openamrobot-docs, CC-BY-4.0)",
        "frame": "the page's store frame: z up, metres",
        "dock": {"xy": [-1.25, -2.15], "yaw": 0.0},
        "materials": {k: v for k, v in materials.items() if v["visible"]},
        "static_visuals": visuals,
        "static_colliders": colliders,
        "static_repeated": repeated,
        "products": products,
    }
    dedupe(store, out)
    (out / "store.json").write_text(json.dumps(store, indent=1) + "\n")
    (out / "plan.json").write_text(
        json.dumps(parse_plan(page), indent=1, ensure_ascii=False) + "\n"
    )
    return store


def dedupe(store: dict[str, Any], out: Path) -> int:
    """Point ``store`` at one file per content under ``out`` and delete the others.

    The page repeats shapes: colour variants of a product share their geometry. A hull and
    a visual part are never merged, because the composer gives the two different inertia
    settings. Returns the number of files deleted.
    """
    first: dict[tuple[str, bool, str], str] = {}
    keep: dict[str, str] = {}
    for path in sorted([*(out / "meshes").glob("*.obj"), *(out / "textures").glob("*.png")]):
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        key = (path.suffix, path.stem.endswith("_hull"), digest)
        keep[path.name] = first.setdefault(key, path.name)
    parts = [*store["static_visuals"]]
    for holder in [*store["static_repeated"], *store["products"].values()]:
        parts += holder["parts"]
    for part in parts:
        part["mesh"] = keep[part["mesh"]]
    for product in store["products"].values():
        product["hull"] = keep[product["hull"]]
    for material in store["materials"].values():
        if material["texture"]:
            material["texture"] = keep[material["texture"]]
    spare = [name for name, kept in keep.items() if name != kept]
    for name in spare:
        (out / ("meshes" if name.endswith(".obj") else "textures") / name).unlink()
    return len(spare)


# ---------------------------------------------------------------------------------------
# Layout: the page's placements, thinned to a grasp gap, split into fixed and free items.

#: The free gap kept around every graspable product (the page packs them 4-12 mm apart).
GRASP_GAP_M = 0.10
#: The deploy's map frame starts at the robot's spawn: the charging dock at the head of
#: aisle 4 (the page's ``Dock``), facing down the aisle (+x).
SPAWN_XY = (-1.25, -2.15)
#: The packing station: the page's packing table, its clear stretch between the printer
#: and the parcel box, and a tote on it (the grocery store scene's, ``GROCERY_STORE_LAYOUT``).
TABLE_TOP_Z = 0.9
TOTE_XY = (-2.92, -1.06)
#: Where the robot stands to work a shelf bay or the table: this far off its front face.
STANDOFF_M = 0.45


ROBOT_YAML = ROOT / "robots/openamrobot_v2_upstream/robot.yaml"


def _manifest_payload(robot_yaml: Path) -> float:
    import yaml  # reason: tool-only dependency

    effectors = yaml.safe_load(robot_yaml.read_text())["end_effectors"]
    return min(float(e["max_payload_kg"]) for e in effectors)


def _graspable(item: dict[str, Any], robot: dict[str, Any], payload_kg: float) -> bool:
    """One gripper can lift it: its grip width fits the open jaw and its mass the payload."""
    fits = item["grasp"]["w"] + robot["JAW_CLEAR"] <= robot["JAW_MAX"]
    return bool(fits and item["mass"] <= payload_kg)


def _gap(a: dict[str, Any], b: dict[str, Any]) -> float:
    """The free gap between two items' footprints (axis-aligned; the page's yaw is < 2 deg)."""
    dx = abs(a["xy"][0] - b["xy"][0]) - (a["fx"] + b["fx"]) / 2
    dy = abs(a["xy"][1] - b["xy"][1]) - (a["d"] + b["d"]) / 2
    return float(max(dx, dy))


def _board(it: dict[str, Any]) -> tuple[Any, ...]:
    return it["aisle"], it["side"], it["level"]


def _group(it: dict[str, Any]) -> str:
    return f"a{it['aisle']}_{it['side']}_b{it['bay'] + 1}_s{it['level'] + 1}_{it['variant']}"


def build_layout(
    assets: Path, robot_yaml: Path = ROBOT_YAML, swaps: dict[str, str] | None = None
) -> dict[str, Any]:
    """``layout.json``'s document: every kept product with its slot, row, group and role.

    Each page placement is assigned its aisle, side, bay, level and depth row (the page's
    ``fill()`` geometry inverted). Products the robot cannot lift (``_graspable``) stay as
    the page placed them, fixed decoration. Graspable ones are thinned, front row first,
    to ``GRASP_GAP_M`` from every kept neighbour on their shelf board. Of those, the front
    row is free (the composer drops each in or leaves its slot empty from the seed), the
    rows behind it are fixed.

    ``swaps`` (default: ``swaps.json``, by ``tools/real_grocery_shop_swaps.py``) maps a product
    group to another variant: every item of that group takes the new product, keeping its
    slot, and records the page's variant in ``swapped_from``; its rows behind that lose the
    ``GRASP_GAP_M`` to a neighbour are dropped. It moves products the robot cannot reach
    (top boards) onto reachable boards.
    """
    store = json.loads((assets / "store.json").read_text())
    plan = json.loads((assets / "plan.json").read_text())
    shelf, cat, robot = plan["shelf"], plan["catalogue"], plan["robot"]
    payload = _manifest_payload(robot_yaml)
    aisle_cy = [
        -a * (plan["aisle_width_m"] + 2 * shelf["DEPTH"]) for a in range(len(plan["aisles"]))
    ]
    face = plan["aisle_width_m"] / 2 + 0.018  # the page's shelf-front offset from the aisle centre

    items = []
    for variant, prod in store["products"].items():
        kind = cat[prod["type"]]
        for x, y, z, yaw in prod["page_placements"]:
            a = int(np.argmin([abs(y - cy) for cy in aisle_cy]))
            side = "l" if y > aisle_cy[a] else "r"
            depth = abs(y - aisle_cy[a]) - face
            items.append(
                {
                    "variant": variant,
                    "type": prod["type"],
                    "xy": [x, y],
                    "z": z,
                    "yaw": yaw,
                    "fx": kind["fx"],
                    "d": kind["d"],
                    "h": kind["h"],
                    "aisle": plan["aisles"][a]["id"],
                    "side": side,
                    "bay": int(x // shelf["BAY_W"]),
                    "level": int(np.argmin([abs(z - lv) for lv in shelf["LEVELS"]])),
                    "row": round((depth - kind["d"] / 2) / (kind["d"] + 0.006)),
                    "graspable": _graspable(kind, robot, payload),
                }
            )
    kept: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
    for it in sorted(items, key=lambda i: (i["graspable"], i["row"], i["xy"][0])):
        board = kept.setdefault((it["aisle"], it["side"], it["level"]), [])
        if not it["graspable"] or all(_gap(it, k) >= GRASP_GAP_M for k in board):
            board.append(it)
    if swaps is None:
        swaps = json.loads((assets / "swaps.json").read_text())
    layout: list[dict[str, Any]] = []
    for board in kept.values():
        for it in board:
            it["free"] = it["graspable"] and it["row"] == 0
            it["group"] = _group(it)
            if it["group"] in swaps:
                new = swaps[it["group"]]
                kind = cat[store["products"][new]["type"]]
                it["swapped_from"] = it["variant"]
                it.update(variant=new, type=store["products"][new]["type"], fx=kind["fx"])
                it.update(d=kind["d"], h=kind["h"], group=_group(it))
            layout.append({k: (round(v, 4) if isinstance(v, float) else v) for k, v in it.items()})
    # A swapped product is a different size: drop the rows behind it that lose the gap.
    for it in sorted(layout, key=lambda i: i["row"]):
        if it.get("swapped_from") and it["row"] > 0:
            board = [o for o in layout if o is not it and _board(o) == _board(it)]
            if any(_gap(it, o) < GRASP_GAP_M - 1e-6 for o in board):
                layout.remove(it)
    layout.sort(key=lambda i: (i["group"], i["row"], i["xy"][0]))
    return {
        "source": plan["source"],
        "grasp_gap_m": GRASP_GAP_M,
        "payload_kg": payload,
        "page_items": len(items),
        "spawn_xy": list(SPAWN_XY),
        "tote_xy": list(TOTE_XY),
        "table_top_z": TABLE_TOP_Z,
        "items": layout,
    }


def layout_json(layout: dict[str, Any]) -> str:
    """``layout`` as ``layout.json``'s text."""
    return json.dumps(layout, indent=0) + "\n"


def _map(x: float, y: float) -> list[float]:
    return [round(x - SPAWN_XY[0], 4), round(y - SPAWN_XY[1], 4)]


def _yaw_quat(yaw: float) -> list[float]:
    return [0.0, 0.0, round(float(np.sin(yaw / 2)), 7), round(float(np.cos(yaw / 2)), 7)]


def zones_and_goals(
    layout: dict[str, Any], plan: dict[str, Any], tote: dict[str, Any]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """A map-frame place zone per product group on a shelf, and one on the tote; nav goals."""
    groups: dict[str, list[dict[str, Any]]] = {}
    for it in layout["items"]:
        if it["graspable"]:
            groups.setdefault(it["group"], []).append(it)
    zones = []
    for name, its in sorted(groups.items()):
        lo = np.min([[i["xy"][0] - i["fx"] / 2, i["xy"][1] - i["d"] / 2] for i in its], axis=0)
        hi = np.max([[i["xy"][0] + i["fx"] / 2, i["xy"][1] + i["d"] / 2] for i in its], axis=0)
        z0, top = its[0]["z"], max(i["h"] for i in its) + 0.03
        c = (lo + hi) / 2
        zones.append(
            {
                "name": name,
                "region": {
                    "frame_id": "map",
                    "pose": {
                        "xyz": [*_map(*c), round(z0 + top / 2, 4)],
                        "quat_xyzw": [0.0, 0.0, 0.0, 1.0],
                        "frame_id": "map",
                    },
                    "half_extents": [round(float(v), 4) for v in (hi - lo) / 2]
                    + [round(top / 2, 4)],
                    "evidence_ref": f"declared:real_grocery_shop {its[0]['type']} facings, aisle {its[0]['aisle']} side {its[0]['side']}",
                },
            }
        )
    sx, sy, sz = tote["size"]
    zones.append(
        {
            "name": "packing_tote",
            "aliases": ["tote"],
            "region": {
                "frame_id": "map",
                "pose": {
                    "xyz": [*_map(*TOTE_XY), round(TABLE_TOP_Z + sz / 2 + 0.05, 4)],
                    "quat_xyzw": [0.0, 0.0, 0.0, 1.0],
                    "frame_id": "map",
                },
                "half_extents": [
                    round(sx / 2 - 0.01, 4),
                    round(sy / 2 - 0.01, 4),
                    round(sz / 2 + 0.05, 4),
                ],
                "evidence_ref": "declared:real_grocery_shop packing table tote",
            },
        }
    )
    shelf = plan["shelf"]
    goals = [
        {
            "name": "dock",
            "pose": {"xyz": [0.0, 0.0, 0.0], "quat_xyzw": [0.0, 0.0, 0.0, 1.0], "frame_id": "map"},
            "description": "the charging dock at the head of aisle 4, the spawn",
        }
    ]
    for a, aisle in enumerate(plan["aisles"]):
        cy = -a * (plan["aisle_width_m"] + 2 * shelf["DEPTH"])
        for side, yaw in (("l", np.pi / 2), ("r", -np.pi / 2)):
            for b in range(shelf["BAYS"]):
                goals.append(
                    {
                        "name": f"a{aisle['id']}_{side}_b{b + 1}",
                        "pose": {
                            "xyz": [*_map((b + 0.5) * shelf["BAY_W"], cy), 0.0],
                            "quat_xyzw": _yaw_quat(yaw),
                            "frame_id": "map",
                        },
                        "description": f"aisle {aisle['id']} centre, facing bay {b + 1} of its {side} shelf",
                    }
                )
    goals.append(
        {
            "name": "packing_station",
            "aliases": ["packing_table"],
            "pose": {
                "xyz": [*_map(-2.62 + STANDOFF_M, TOTE_XY[1]), 0.0],
                "quat_xyzw": _yaw_quat(np.pi),
                "frame_id": "map",
            },
            "description": "facing the packing table and its tote",
        }
    )
    return zones, goals


DEPLOY_YAML = ROOT / "scenes/deploy/openamrobot_v2_upstream_real_grocery_shop.yaml"
_DEPLOY_HEADER = """\
# Real Grocery Shop: OpenAMRobot 2.0 (upstream twin) in the OpenAMRobot roadmap's dark store, in MuJoCo.
# GENERATED by tools/export_real_grocery_shop.py from scenes/deploy/assets/real_grocery_shop/: edit the tool.
#
#   openral deploy sim --config scenes/deploy/openamrobot_v2_upstream_real_grocery_shop.yaml
#
# Two aisles (3: drinks and dairy, 4: snacks and pantry) of 3 x 1 m shelf bays, five boards
# each, and a packing table with a tote at the west wall. Graspable products keep a 10 cm gap
# to their neighbours; their front row is free and present or absent by `seed`, the rows
# behind and everything too wide or heavy for the gripper are fixed. The robot spawns on
# the dock at the head of aisle 4 facing down it; the map frame starts there, so SLAM is on.
# Every place zone is one product group on one board (`a<aisle>_<l|r>_b<bay>_s<board>_<variant>`,
# boards counted from the floor), plus `packing_tote`.
"""


def deploy_yaml(layout: dict[str, Any], plan: dict[str, Any]) -> str:
    """The deploy scene's text: the composer, the walled room's runtime, goals and zones."""
    import yaml  # reason: tool-only dependency

    tote = json.loads((ROOT / "scenes/deploy/assets/grocery_store/layout.json").read_text())["tote"]
    zones, goals = zones_and_goals(layout, plan, tote)
    walls = yaml.safe_load((ROOT / "scenes/deploy/openamrobot_v2_walls.yaml").read_text())
    doc = {
        "scene": {"id": "real_grocery_shop"},
        "robot_id": "openamrobot_v2_upstream",
        "composition": {
            "composer": "openral_hal._real_grocery_shop_assets:compose_real_grocery_shop_mjcf",
            "params": {"seed": 0},
        },
        "runtime": walls["runtime"],  # SLAM and Nav2 on: the zones are in the map frame
        "nav_goals": goals,
        "place_zones": zones,
    }
    doc = json.loads(json.dumps(doc, default=float))  # numpy scalars to plain floats
    body: str = yaml.safe_dump(doc, sort_keys=False, width=120, default_flow_style=None)
    return _DEPLOY_HEADER + body


def main(argv: list[str] | None = None) -> int:
    """CLI entry: rebuild the layout and the deploy scene, ``--check`` or ``--dump`` first."""
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--dump", type=Path, help="directory with store.json and textures.json (re-export)"
    )
    ap.add_argument("--page", type=Path, help="the page's robot.html (re-export)")
    ap.add_argument("--out", type=Path, default=OUT, help="the asset directory")
    ap.add_argument(
        "--deploy",
        type=Path,
        help="the deploy scene to write (default: the committed one, or with another --out "
        "a file of its name in there)",
    )
    ap.add_argument(
        "--check",
        action="store_true",
        help="write nothing; exit 1 if layout.json or the deploy scene is stale",
    )
    a = ap.parse_args(argv)
    if bool(a.dump) != bool(a.page):
        ap.error("a re-export needs both --dump and --page")
    if a.dump and a.check:
        ap.error("--check compares the committed files; it does not go with --dump")
    own = a.out.resolve() == OUT.resolve()
    deploy = a.deploy or (DEPLOY_YAML if own else a.out / DEPLOY_YAML.name)
    if a.dump:
        s = convert(a.dump, a.page, a.out)
        print(
            f"{len(s['static_visuals'])} static visuals, {len(s['static_colliders'])} colliders, "
            f"{len(s['products'])} product variants -> {a.out}"
        )
        if not (a.out / "swaps.json").is_file():
            (a.out / "swaps.json").write_text("{}\n")  # until the swaps tool has run on it
    layout = build_layout(a.out)
    plan = json.loads((a.out / "plan.json").read_text())
    texts = {a.out / "layout.json": layout_json(layout), deploy: deploy_yaml(layout, plan)}
    if a.check:
        stale = [p for p, text in texts.items() if not p.is_file() or p.read_text() != text]
        for path in stale:
            print(f"{path} is stale: run python tools/{Path(__file__).name}", file=sys.stderr)
        return 1 if stale else 0
    for path, text in texts.items():
        path.write_text(text)
    items = layout["items"]
    print(
        f"{len(items)} of {layout['page_items']} products kept, "
        f"{sum(i['free'] for i in items)} free"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
