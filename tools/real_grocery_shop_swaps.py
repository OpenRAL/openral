#!/usr/bin/env python3
"""Move the Real Grocery Shop's unreachable products onto reachable boards: ``swaps.json``.

The roadmap page stocks its snacks (chips, gummies, nuts, pretzels) on the top boards,
out of ``openamrobot_v2_upstream``'s reach: the lift tops out at 0.35 m. This tool finds
which free front-row products the robot can pick, gives the product types it cannot
reach any of some product groups of types it can reach in more than one group, and
writes the result to ``scenes/deploy/assets/real_grocery_shop/swaps.json``, which
``tools/export_real_grocery_shop.py`` applies.

A product is reachable when one arm, from a base pose facing its bay (the bay's nav
goal, moved up to 8 cm toward the shelf and 20 cm along it), puts its grasp frame at the
product's grasp point (catalogue ``grasp.z`` above the board), approaching from the
aisle with the gripper level or tilted (``PITCHES_DEG``), and at 6 and 12 cm short of
it, with no robot geom touching the store or another product. Inverse kinematics is
damped least squares over the lift and the arm's seven joints in the composed scene
(every front-row product present).

A swap is a candidate when the new product fits under the board above and, in every
front-row slot of the group, stays within its bay, keeps ``GRASP_GAP_M`` to every other
product on its board and is reachable. Rows behind it that the new product no longer
leaves the gap for are dropped by the export (they are fixed decoration). Candidates are taken greedily: the unreachable type with the fewest reachable
products takes a group from the type with the most, while that type keeps at least one
group and more products than the taker.

Run from the repository root (needs mujoco; ~5 min on 16 cores)::

    python tools/real_grocery_shop_swaps.py && python tools/export_real_grocery_shop.py
"""

from __future__ import annotations

import argparse
import collections
import json
import math
import sys
import tempfile
from multiprocessing import Pool
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
import numpy.typing as npt
import yaml

Arr = npt.NDArray[np.float64]
ROOT = Path(__file__).resolve().parents[1]
# Run as `python tools/...`, sys.path[0] is `tools/`: put the repo root on the path for
# the `tools.` package form of the export tool (the module name mypy resolves too).
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.export_real_grocery_shop import (  # noqa: E402
    DEPLOY_YAML,
    GRASP_GAP_M,
    OUT,
    _gap,
    build_layout,
    layout_json,
)

#: Approach tilts tried, degrees: 0 level, negative points down (low boards), positive up.
PITCHES_DEG = (0.0, -25.0, -50.0, 20.0)
#: Base offsets tried from a bay's nav goal: toward the shelf, and along it (m).
SHIFTS_M = (0.0, 0.05, 0.08)
LATERALS_M = (0.0, 0.2, -0.2)
POS_TOL_M, ROT_TOL = 0.01, 0.08
APPROACH_M = (0.06, 0.12)

_STATE: dict[str, Any] = {}


def _use(assets: Path) -> None:
    """Work on the store in ``assets`` (each pool worker calls it once)."""
    from openral_hal import _real_grocery_shop_assets as shop

    shop.REAL_GROCERY_SHOP = assets
    _STATE.clear()


def _load() -> dict[str, Any]:
    """Per-process scene, layout and catalogue (composed once per worker)."""
    if not _STATE:
        from openral_hal import _real_grocery_shop_assets as shop

        assets = shop.REAL_GROCERY_SHOP
        layout = json.loads((assets / "layout.json").read_text())
        for i, it in enumerate(layout["items"]):
            it["index"] = i  # the composer names its body after it
        m = mujoco.MjModel.from_xml_string(shop.compose_real_grocery_shop_mjcf(front_fill=1.0)[0])
        robot = np.zeros(m.nbody, bool)
        for b in range(1, m.nbody):
            p = b
            while p and m.body(p).name != "base_link":
                p = m.body_parentid[p]
            robot[b] = bool(p)
        goals = yaml.safe_load(DEPLOY_YAML.read_text())["nav_goals"]
        _STATE.update(
            m=m,
            d=mujoco.MjData(m),
            robot=robot,
            layout=layout,
            plan=json.loads((assets / "plan.json").read_text()),
            products=json.loads((assets / "store.json").read_text())["products"],
            off=-np.array(layout["spawn_xy"]),
            goals={g["name"]: g["pose"] for g in goals},
        )
    return _STATE


def _goal(it: dict[str, Any]) -> tuple[Arr, float]:
    p = _load()["goals"][f"a{it['aisle']}_{it['side']}_b{it['bay'] + 1}"]
    x, y, z, w = p["quat_xyzw"]
    return np.array(p["xyz"][:2]), math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def _target_rot(yaw: float, pitch_deg: float) -> Arr:
    """Grasp frame: +x the approach (yaw, tilted by pitch), +y horizontal (finger travel)."""
    p = math.radians(pitch_deg)
    x = np.array([math.cos(yaw) * math.cos(p), math.sin(yaw) * math.cos(p), math.sin(p)])
    y = np.array([-math.sin(yaw), math.cos(yaw), 0.0])
    return np.column_stack([x, y, np.cross(x, y)])


def _set_base(xy: Arr, yaw: float) -> None:
    s = _load()
    mujoco.mj_resetDataKeyframe(s["m"], s["d"], 0)
    for name, v in (("base_x", xy[0]), ("base_y", xy[1]), ("base_yaw", yaw)):
        s["d"].joint(name).qpos = v


def _ik(side: str, pos: Arr, rot: Arr, q0: Arr) -> tuple[Arr, bool]:
    """Damped least squares over the lift and one arm's 7 joints."""
    s = _load()
    m, d = s["m"], s["d"]
    names = ["lift_joint", *(f"openarm_{side}_joint{i}" for i in range(1, 8))]
    qa = [m.joint(n).qposadr[0] for n in names]
    da = [m.joint(n).dofadr[0] for n in names]
    lim = np.array([m.joint(n).range for n in names])
    bid = m.body(f"openarm_{side}_grasp_frame").id
    d.qpos[qa] = q0
    jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
    for _ in range(150):
        mujoco.mj_kinematics(m, d)
        mujoco.mj_comPos(m, d)
        ep = pos - d.xpos[bid]
        cur = d.xmat[bid].reshape(3, 3)
        er = 0.5 * sum(np.cross(cur[:, k], rot[:, k]) for k in range(3))
        if np.linalg.norm(ep) < POS_TOL_M and np.linalg.norm(er) < ROT_TOL:
            return d.qpos[qa].copy(), True
        mujoco.mj_jacBody(m, d, jp, jr, bid)
        jac = np.vstack([jp[:, da], 0.3 * jr[:, da]])
        dq = jac.T @ np.linalg.solve(jac @ jac.T + 1e-3 * np.eye(6), np.r_[ep, 0.3 * er])
        d.qpos[qa] = np.clip(d.qpos[qa] + np.clip(dq, -0.2, 0.2), lim[:, 0], lim[:, 1])
    return d.qpos[qa].copy(), False


def _collides(ignore: int = -1) -> bool:
    """A robot geom penetrates the store or a product other than ``ignore`` (a body id)."""
    s = _load()
    m, d, robot = s["m"], s["d"], s["robot"]
    mujoco.mj_forward(m, d)
    for c in d.contact[: d.ncon]:
        b1, b2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
        if c.dist > -0.002 or robot[b1] == robot[b2]:
            continue
        if (b2 if robot[b1] else b1) != ignore:
            return True
    return False


def _body(it: dict[str, Any]) -> int:
    """The composed scene's body in ``it``'s front-row slot."""
    return int(_load()["m"].body(f"item_{it['index']}_{it['group']}").id)


def reach(it: dict[str, Any]) -> dict[str, Any] | None:
    """How one arm picks ``it`` (arm, tilt, lift, base offset), or None."""
    s = _load()
    grasp = s["plan"]["catalogue"][it["type"]]["grasp"]
    gp = np.array([*(np.array(it["xy"]) + s["off"]), it["z"] + grasp["z"]])
    goal, yaw = _goal(it)
    fwd = np.array([math.cos(yaw), math.sin(yaw)])
    left = np.array([-fwd[1], fwd[0]])
    along = float((gp[:2] - goal) @ left)
    target = _body(it)
    rng = np.random.default_rng(0)
    for shift in SHIFTS_M:
        for lat in LATERALS_M:
            base = goal + left * (along - lat) + fwd * shift
            _set_base(base, yaw)
            if _collides():
                continue
            for pitch in PITCHES_DEG:
                rot = _target_rot(yaw, pitch)
                for side in ("left", "right"):
                    for k in range(4):
                        _set_base(base, yaw)
                        names = ["lift_joint", *(f"openarm_{side}_joint{i}" for i in range(1, 8))]
                        q0 = np.array([s["d"].joint(n).qpos[0] for n in names])
                        q0[0] = np.clip(gp[2] - 1.15, 0.0, 0.35)  # shoulder ~0.15 m above
                        if k:
                            q0[1:] += rng.normal(0, 0.4, 7)
                        q, ok = _ik(side, gp, rot, q0)
                        for back in APPROACH_M:
                            if not ok or _collides(target):
                                ok = False
                                break
                            q, ok = _ik(side, gp - back * rot[:, 0], rot, q)
                        if ok and not _collides(target):
                            return {
                                "arm": side,
                                "pitch_deg": pitch,
                                "lift_m": round(float(q[0]), 3),
                                "shift_m": shift,
                                "lateral_m": lat,
                            }
    return None


def _check(job: tuple[str, str]) -> tuple[str, str, str]:
    """Can every item of ``group`` become ``variant``: fit, then reach of its free slots."""
    group, variant = job
    s = _load()
    shelf, cat = s["plan"]["shelf"], s["plan"]["catalogue"]
    kind_t = s["products"][variant]["type"]
    kind = cat[kind_t]
    items = s["layout"]["items"]
    members = [i for i in items if i["group"] == group]
    m0 = members[0]
    pitch = shelf["LEVELS"][1] - shelf["LEVELS"][0]
    if kind["h"] > pitch - shelf["SHELF_T"] - 0.02:
        return group, variant, "too_tall"
    board = [
        o
        for o in items
        if o["group"] != group
        and (o["aisle"], o["side"], o["level"]) == (m0["aisle"], m0["side"], m0["level"])
    ]
    new = [
        dict(i, type=kind_t, variant=variant, fx=kind["fx"], d=kind["d"], h=kind["h"])
        for i in members
    ]
    lo = m0["bay"] * shelf["BAY_W"] + shelf["UPRIGHT"] / 2
    hi = (m0["bay"] + 1) * shelf["BAY_W"] - shelf["UPRIGHT"] / 2
    front = [n for n in new if n["row"] == 0]  # rows behind that no longer fit are dropped
    for k, n in enumerate(front):
        if n["xy"][0] - n["fx"] / 2 < lo or n["xy"][0] + n["fx"] / 2 > hi:
            return group, variant, "no_fit"
        if any(_gap(n, o) < GRASP_GAP_M - 1e-6 for o in [*board, *front[k + 1 :]]):
            return group, variant, "no_fit"
    if any(n["free"] and reach(n) is None for n in new):
        return group, variant, "unreachable"
    return group, variant, "ok"


def _reach_job(idx: int) -> tuple[int, dict[str, Any] | None]:
    return idx, reach(_load()["layout"]["items"][idx])


def choose(
    layout: dict[str, Any], reachable: set[str], ok: dict[str, list[str]], products: dict[str, Any]
) -> dict[str, str]:
    """Greedy, balancing reachable free products per type (see the module docstring)."""
    free = [i for i in layout["items"] if i["free"]]
    size = collections.Counter(i["group"] for i in free)
    gtype = {i["group"]: i["type"] for i in free}
    glevel = {i["group"]: i["level"] for i in free}
    count: collections.Counter[str] = collections.Counter()
    groups: dict[str, set[str]] = collections.defaultdict(set)
    for g in reachable:
        count[gtype[g]] += size[g]
        groups[gtype[g]].add(g)
    lost = sorted({i["type"] for i in free} - set(count))
    swaps: dict[str, str] = {}
    used: collections.Counter[str] = collections.Counter()
    levels: dict[str, collections.Counter[int]] = collections.defaultdict(collections.Counter)
    open_types = set(lost)
    while open_types:
        t = min(sorted(open_types), key=lambda x: count[x])
        best: tuple[tuple[int, int, str], str, list[str]] | None = None
        for g in sorted(reachable - set(swaps)):
            dt = gtype[g]
            vs = [v for v in ok.get(g, []) if products[v]["type"] == t]
            if dt in lost or len(groups[dt]) < 2 or not vs:
                continue
            if count[dt] - size[g] < count[t] + size[g]:
                continue
            key = (count[dt], -levels[t][glevel[g]], g)
            if best is None or key > best[0]:
                best = (key, g, vs)
        if best is None:  # nothing left for this type; the others may still take groups
            open_types.discard(t)
            continue
        _, g, vs = best
        v = min(vs, key=lambda x: (used[x], x))
        used[v] += 1
        swaps[g] = v
        dt = gtype[g]
        count[dt] -= size[g]
        count[t] += size[g]
        groups[dt].discard(g)
        groups[t].add(g)
        levels[t][glevel[g]] += 1
    return swaps


def main() -> None:
    """CLI entry: judge reach on the page's own layout and write ``swaps.json``."""
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--out", type=Path, default=OUT / "swaps.json", help="the file to write")
    a = ap.parse_args()
    # Reach is judged on the page's own layout, in a copy of the store: the committed
    # files change only once there is a result.
    with tempfile.TemporaryDirectory(prefix="real_grocery_shop_") as tmp:
        store = Path(tmp)
        for path in OUT.iterdir():
            if path.name not in ("layout.json", "swaps.json"):
                (store / path.name).symlink_to(path)
        layout = build_layout(OUT, swaps={})
        (store / "layout.json").write_text(layout_json(layout))
        swaps = _choose_swaps(layout, store, a.workers)
    a.out.write_text(json.dumps(swaps, indent=1, sort_keys=True) + "\n")


def _choose_swaps(layout: dict[str, Any], store: Path, workers: int) -> dict[str, str]:
    products = json.loads((store / "store.json").read_text())["products"]
    free = [i for i, it in enumerate(layout["items"]) if it["free"]]
    with Pool(workers, initializer=_use, initargs=(store,)) as pool:
        hit = dict(pool.map(_reach_job, free))
        by_group: dict[str, list[bool]] = collections.defaultdict(list)
        for i in free:
            by_group[layout["items"][i]["group"]].append(hit[i] is not None)
        reachable = {g for g, v in by_group.items() if all(v)}
        reach_types = {layout["items"][i]["type"] for i in free if hit[i] is not None}
        lost = {layout["items"][i]["type"] for i in free} - reach_types
        variants = sorted(v for v, p in products.items() if p["type"] in lost)
        checks = pool.map(_check, [(g, v) for g in sorted(reachable) for v in variants])
    ok: dict[str, list[str]] = collections.defaultdict(list)
    for g, v, r in checks:
        if r == "ok":
            ok[g].append(v)
    print(collections.Counter((products[v]["type"], r) for _, v, r in checks))
    swaps = choose(layout, reachable, ok, products)
    print(
        f"{len(hit)} free products, {sum(r is not None for r in hit.values())} reachable; "
        f"unreachable types {sorted(lost)}; {len(swaps)} swaps"
    )
    return swaps


if __name__ == "__main__":
    main()
