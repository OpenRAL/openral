"""Real Grocery Shop: the OpenAMRobot roadmap's dark store as a MuJoCo scene (``composition`` hook).

The store is ``scenes/deploy/assets/real_grocery_shop/`` (``tools/export_real_grocery_shop.py``,
from the three.js store of ``docs.openamrobot.ai/assets/roadmap/robot.html``,
openamrobot-docs, CC-BY-4.0): its shelving, walls, signs, table and props as textured
meshes, 42 product variants of 20 product types as textured meshes, and ``layout.json``,
every product the scene keeps with its board, depth row, group and role.

Graspable products stand at least ``layout.json``'s ``grasp_gap_m`` apart. Their front row
is free: each is in its slot or not by ``seed``, so a scene has gaps to restock and items
to pick. The rows behind, and every product too wide for the gripper or too heavy for
its payload, are fixed. The robot spawns on the dock at the head of aisle 4, facing down
it; a free tote stands on the packing table at the west wall.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from openral_core.exceptions import ROSConfigError

from openral_hal._openamrobot_v2_assets import (
    _OBJECT_CONTACT,
    _STORE_CONTACT,
    _UPSTREAM_HOME,
    GROCERY_STORE_LAYOUT,
    _set_home_key,
    ensure_openamrobot_v2_upstream_mjcf,
)

#: The exported store (``tools/export_real_grocery_shop.py``).
REAL_GROCERY_SHOP: Path = (
    Path(__file__).resolve().parents[4] / "scenes/deploy/assets/real_grocery_shop"
)
_PRODUCT_FRICTION = 0.9
_DROP_M = 0.002  # free products start this far above their board
# Ceiling lights: two rows along each aisle and one over the packing table (store frame).
_LIGHTS = [(x, y) for y in (0.0, -2.1) for x in (0.5, 2.5)] + [(-2.6, -1.05)]
_CEILING_Z = 3.0


def _yaw_quat(yaw: float) -> list[float]:
    return [math.cos(yaw / 2.0), 0.0, 0.0, math.sin(yaw / 2.0)]


def _add_look(spec: Any, off: list[float]) -> None:  # noqa: ANN401  # reason: mujoco.MjSpec
    """Grasp options, headlight and ceiling lights."""
    import mujoco  # noqa: PLC0415  # reason: optional sim-only dep

    # The grocery scene's grasp options: elliptic cones, impratio 10, 5 noslip passes.
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    spec.option.impratio = 10.0
    spec.option.noslip_iterations = 5
    # ~100 free products rest on the boards: let resting islands sleep (they wake when
    # touched). 0.92 -> 0.30 ms a step, which keeps the 30 Hz HAL near real time.
    spec.option.enableflags |= mujoco.mjtEnableBit.mjENBL_SLEEP
    head = spec.visual.headlight
    head.ambient, head.diffuse, head.specular = [0.35] * 3, [0.3] * 3, [0.05] * 3
    spec.visual.quality.shadowsize, spec.visual.map.zfar = 4096, 20.0
    spec.geom("floor").group = 3  # the store's own floor is the visible one
    for k, (x, y) in enumerate(_LIGHTS):
        spec.worldbody.add_light(
            name=f"shop_light{k}",
            pos=[x + off[0], y + off[1], _CEILING_Z],
            dir=[0, 0, -1],
            diffuse=[0.32] * 3,
            specular=[0.05] * 3,
            castshadow=k == 0,
            cutoff=80,
            exponent=1,
        )


def _add_tote(spec: Any, pos: list[float]) -> None:  # noqa: ANN401  # reason: mujoco.MjSpec
    """A free tote, the grocery store scene's (``GROCERY_STORE_LAYOUT``), standing at ``pos``."""
    import mujoco  # noqa: PLC0415  # reason: optional sim-only dep

    tote = json.loads(GROCERY_STORE_LAYOUT.read_text())["tote"]
    sx, sy, sz = tote["size"]
    body = spec.worldbody.add_body(name="tote", pos=pos)
    body.add_freejoint(name="tote_free")
    body.ipos, body.mass, body.explicitinertial = [0.0, 0.0, sz / 3.0], tote["mass"], True
    body.inertia = [
        tote["mass"] * (b * b + c * c) / 12.0 for b, c in ((sy, sz), (sx, sz), (sx, sy))
    ]
    for part in tote["parts"]:
        body.add_geom(
            name=f"tote_{part['name']}",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=[s / 2.0 for s in part["size"]],
            pos=part["pos"],
            rgba=[0.12, 0.38, 0.72, 1.0],
            friction=[tote["friction"], 0.005, 0.0001],
            **_STORE_CONTACT,
            **_OBJECT_CONTACT,
        )


def _add_materials(spec: Any, materials: dict[str, dict[str, Any]]) -> None:  # noqa: ANN401  # reason: mujoco.MjSpec
    """The store's materials, ``shop_<name>``, each with its PNG texture if it has one."""
    import mujoco  # noqa: PLC0415  # reason: optional sim-only dep

    for name, m in materials.items():
        mat = spec.add_material(name=f"shop_{name}", rgba=m["rgba"], specular=0.2, shininess=0.3)
        if m["texture"]:
            spec.add_texture(
                name=f"shop_{name}",
                type=mujoco.mjtTexture.mjTEXTURE_2D,
                file=str(REAL_GROCERY_SHOP / "textures" / m["texture"]),
            )
            mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = f"shop_{name}"


def _check_params(seed: int, front_fill: float) -> None:
    """Refuse a ``seed`` or ``front_fill`` (scene YAML values) that numpy would fail on."""
    if not isinstance(seed, int) or isinstance(seed, bool) or seed < 0:
        raise ROSConfigError(f"seed must be an integer >= 0, got {seed!r}")
    if not 0.0 <= front_fill <= 1.0:
        raise ROSConfigError(f"front_fill must be within [0, 1], got {front_fill}")


def compose_real_grocery_shop_mjcf(seed: int = 0, front_fill: float = 0.6) -> tuple[str, Path]:
    """The upstream twin in the Real Grocery Shop (``composition`` hook).

    Args:
        seed: Picks which free front-row products are in their slots.
        front_fill: The chance that a free front-row slot holds its product.

    Returns:
        ``(xml, meshdir)``: the scene MJCF and the twin's mesh-alias dir. The store's
        meshes and textures are referenced by absolute path.

    Raises:
        ROSConfigError: the exported store is missing (no repo checkout), ``seed`` is not
            an integer >= 0, or ``front_fill`` is not within [0, 1].

    Example:
        >>> compose_real_grocery_shop_mjcf(front_fill=1.5)
        Traceback (most recent call last):
        ...
        openral_core.exceptions.ROSConfigError: front_fill must be within [0, 1], got 1.5
    """
    _check_params(seed, front_fill)
    if not (REAL_GROCERY_SHOP / "layout.json").is_file():
        raise ROSConfigError(f"Real Grocery Shop assets not found: {REAL_GROCERY_SHOP}")
    import mujoco  # noqa: PLC0415  # reason: optional sim-only dep

    store = json.loads((REAL_GROCERY_SHOP / "store.json").read_text())
    layout = json.loads((REAL_GROCERY_SHOP / "layout.json").read_text())
    twin = Path(ensure_openamrobot_v2_upstream_mjcf())
    spec = mujoco.MjSpec.from_file(str(twin))
    world = spec.worldbody
    # The store frame shifted by the spawn (``layout.json``'s ``spawn_xy``, the dock):
    # world and the deploy's map frame both start where the robot does.
    off = [-layout["spawn_xy"][0], -layout["spawn_xy"][1], 0.0]
    tote_xy, table_z = layout["tote_xy"], layout["table_top_z"]

    _add_look(spec, off)

    _add_materials(spec, store["materials"])
    meshes: set[str] = set()

    def mesh(file: str) -> str:
        name = f"shop_{Path(file).stem}"
        if name not in meshes:
            m = spec.add_mesh(name=name, file=str(REAL_GROCERY_SHOP / "meshes" / file))
            if not file.endswith("_hull.obj"):  # visual surfaces, open or flat: no volume
                m.inertia = mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL
            meshes.add(name)
        return name

    def visual(parent: Any, part: dict[str, str], **kw: Any) -> None:  # noqa: ANN401  # reason: mujoco.MjsBody
        parent.add_geom(
            type=mujoco.mjtGeom.mjGEOM_MESH,
            meshname=mesh(part["mesh"]),
            material=f"shop_{part['material']}",
            contype=0,
            conaffinity=0,
            group=2,
            **kw,
        )

    def box(parent: Any, pos: list[float], half: list[float], quat: list[float], **kw: Any) -> None:  # noqa: ANN401  # reason: mujoco.MjsBody
        parent.add_geom(
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=pos,
            size=half,
            quat=quat,
            group=3,
            **_STORE_CONTACT,
            **kw,
        )

    for part in store["static_visuals"]:
        visual(world, part, pos=off, density=0)
    for rep in store["static_repeated"]:
        for pl in rep["placements"]:
            for part in rep["parts"]:
                visual(world, part, pos=list(np.add(pl["pos"], off)), quat=pl["quat"], density=0)
    for c in store["static_colliders"]:
        box(world, list(np.add(c["pos"], off)), c["half"], c["quat"])

    products, catalogue = (
        store["products"],
        json.loads((REAL_GROCERY_SHOP / "plan.json").read_text())["catalogue"],
    )
    free = [it for it in layout["items"] if it["free"]]
    present = np.random.default_rng(seed).random(len(free)) < front_fill
    keep = {id(it) for it, p in zip(free, present, strict=True) if p}
    for i, it in enumerate(layout["items"]):
        prod = products[it["variant"]]
        pos = [it["xy"][0] + off[0], it["xy"][1] + off[1], it["z"]]
        quat = _yaw_quat(it["yaw"])
        if not it["free"]:
            for part in prod["parts"]:
                visual(world, part, pos=pos, quat=quat, density=0)
            box(
                world,
                [pos[0], pos[1], pos[2] + it["h"] / 2],
                [it["fx"] / 2, it["d"] / 2, it["h"] / 2],
                quat,
            )
            continue
        if id(it) not in keep:
            continue
        body = world.add_body(
            name=f"item_{i}_{it['group']}", pos=[pos[0], pos[1], pos[2] + _DROP_M], quat=quat
        )
        body.add_freejoint(name=f"item_{i}_free")
        for part in prod["parts"]:
            visual(body, part, density=0)
        # The convex hull of the product's mesh: a bag's pillow, a bottle's taper.
        body.add_geom(
            name=f"item_{i}_hull",
            type=mujoco.mjtGeom.mjGEOM_MESH,
            meshname=mesh(prod["hull"]),
            mass=catalogue[it["type"]]["mass"],
            friction=[_PRODUCT_FRICTION, 0.005, 0.0001],
            condim=4,
            group=3,
            rgba=[1, 1, 1, 0],
            **_STORE_CONTACT,
            **_OBJECT_CONTACT,
        )

    _add_tote(spec, [tote_xy[0] + off[0], tote_xy[1] + off[1], table_z + _DROP_M])
    _set_home_key(spec, _UPSTREAM_HOME)  # the twin's, rebuilt over the store's bodies
    spec.compile()
    return str(spec.to_xml()), twin.parent / "meshes"
