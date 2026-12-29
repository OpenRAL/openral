"""Isaac sidecar: per-scene port derivation + identity-checked ping handshake.

Regression guard for the shared-port bug where all Isaac scenes defaulted to ZMQ
port 5757, so ``SidecarClient`` could silently adopt a *lingering* sidecar from a
different scene and serve its wrong layout (wrong action_dim / camera count /
frame size). Two defences, both exercised here without booting Isaac:

1. ``_scene_default_port`` gives each scene its own stable default port.
2. ``require_sidecar_identity`` rejects a reply of a sidecar whose identity is
   not the requested scene's.

All three Isaac scenes used to default to ZMQ port 5757, so a lingering
sidecar from a prior test file's scene would get silently reused and serve
its wrong layout to the next scene (fixed in PR #323).
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml
from openral_core import Pose6D
from openral_core.exceptions import ROSConfigError
from openral_core.sidecar_identity import require_sidecar_identity
from openral_sim import SCENES
from openral_sim.backends.isaac_sim import (
    _SIDECAR_PORT_MAX,
    _SIDECAR_PORT_MIN,
    _objects_json,
    _resolve_environment_usd,
    _scene_default_port,
    _world_key,
)

_REPO_ROOT = Path(__file__).resolve().parents[2]

# ─── per-scene port derivation ───────────────────────────────────────────────

# Isaac scenes that differ only by robot (all three used to share 5757).
_LIFT = ("isaac_sim/_hal_deploy_noop", "franka_panda", "manifest")
_BOWL = ("isaac_sim/_hal_deploy_noop", "openarm", "manifest")
_MANIFEST = ("isaac_sim/manifest", "panda_mobile", "manifest")


def test_scene_port_is_in_band() -> None:
    for scene in (_LIFT, _BOWL, _MANIFEST):
        port = _scene_default_port(*scene)
        assert _SIDECAR_PORT_MIN <= port < _SIDECAR_PORT_MAX


def test_scene_ports_stay_below_the_ephemeral_range() -> None:
    """Spark restock R332 (2026-10-23): the scene's port 37806 lay in Linux's ephemeral range
    (32768-60999 by default), an outgoing connection held it, and the sidecar died at boot on
    EADDRINUSE. No scene port may be one the kernel hands out to outgoing sockets."""
    assert _SIDECAR_PORT_MAX <= 32_768
    for scene in (_LIFT, _BOWL, _MANIFEST):
        assert _scene_default_port(*scene) < 32_768


def test_scene_port_is_deterministic_across_calls() -> None:
    # Stable across processes (hashlib, not the PYTHONHASHSEED-salted builtin
    # hash) — the spawn process and a later client process must agree.
    assert _scene_default_port(*_MANIFEST) == _scene_default_port(*_MANIFEST)


def test_unplaced_scene_keeps_its_pre_environment_port() -> None:
    # An empty world key must not move any existing scene's port.
    assert _scene_default_port(*_MANIFEST, "") == _scene_default_port(*_MANIFEST)


def test_same_scene_in_another_stage_or_spawn_gets_another_port() -> None:
    a = _scene_default_port(*_MANIFEST, "isaac:Isaac/a.usd|[0.0, 0.0, 0.0, 0.0]")
    b = _scene_default_port(*_MANIFEST, "isaac:Isaac/b.usd|[0.0, 0.0, 0.0, 0.0]")
    c = _scene_default_port(*_MANIFEST, "isaac:Isaac/a.usd|[1.0, 0.0, 0.0, 0.0]")
    assert len({a, b, c, _scene_default_port(*_MANIFEST)}) == 4


def test_distinct_scenes_get_distinct_ports() -> None:
    ports = {_scene_default_port(*s) for s in (_LIFT, _BOWL, _MANIFEST)}
    assert len(ports) == 3, f"scenes collided on a shared port: {ports}"
    # And none falls back to the legacy shared default.
    assert 5757 not in ports


# ─── shipped scene YAMLs must not re-pin a shared port ───────────────────────


def _shipped_isaac_scenes() -> list[Path]:
    """Every in-tree scene YAML whose backend is the Isaac sidecar."""
    found: list[Path] = []
    for path in sorted((_REPO_ROOT / "scenes").rglob("*.yaml")):
        doc = yaml.safe_load(path.read_text())
        if isinstance(doc, dict) and doc.get("scene", {}).get("backend") == "isaacsim":
            found.append(path)
    return found


def test_shipped_isaac_scenes_exist() -> None:
    # Sanity: the glob actually finds the Isaac scenes (else the guards below
    # would vacuously pass).
    assert _shipped_isaac_scenes(), "no isaacsim scenes found — glob/layout changed"


def test_no_shipped_isaac_scene_pins_a_port() -> None:
    """The original bug: every Isaac scene hard-coded ``port: 5757`` in
    backend_options, which *overrides* ``_scene_default_port`` and made all
    scenes share one endpoint. Ship scenes must leave ``port`` unset so each gets
    its own derived port; an operator can still override per-invocation.
    """
    offenders = [
        str(p.relative_to(_REPO_ROOT))
        for p in _shipped_isaac_scenes()
        if "port" in (yaml.safe_load(p.read_text())["scene"].get("backend_options") or {})
    ]
    assert not offenders, f"Isaac scenes re-pin a shared port (regression): {offenders}"


def test_shipped_isaac_scenes_derive_distinct_ports() -> None:
    """The real shipped scenes (with deploy task-id synthesis applied) must map to
    distinct sidecar ports so two concurrent Isaac scenes never collide.
    """
    from openral_hal.sim_bringup import _synthesise_deploy_task_id

    ports: dict[int, str] = {}
    for path in _shipped_isaac_scenes():
        doc = yaml.safe_load(path.read_text())
        scene = doc["scene"]
        opts = scene.get("backend_options") or {}
        layout = str(opts.get("layout", "manifest"))
        robot = doc.get("robot_id") or "franka_panda"
        # deploy scenes (no task:) get a synthesised noop task id, matching the
        # runtime path; sim scenes carry their own task.id.
        task = doc.get("task")
        task_id = task["id"] if task else _synthesise_deploy_task_id(scene["id"])
        # Same derivation as the factory: environment + spawn key the port too,
        # so two deploy scenes differing only in stage/spawn stay distinct.
        base_pose = doc.get("base_pose")
        objects = (
            SCENES.validate_options("isaac_sim", opts).objects  # type: ignore[union-attr]
            if scene["id"] == "isaac_sim"
            else []
        )
        world = _world_key(
            _resolve_environment_usd(scene.get("assets_uri")),
            Pose6D(**base_pose) if base_pose else None,
            _objects_json(objects) if objects else "",
        )
        port = _scene_default_port(task_id, robot, layout, world)
        assert port not in ports, f"port {port} collides: {path.name} vs {ports[port]}"
        ports[port] = path.name


# ─── the identity in each reply ──────────────────────────────────────────────

_EXPECTED = {"task": "isaac_sim/manifest", "layout": "manifest"}


def _require(identity: object, instance: str | None = None) -> str:
    return require_sidecar_identity(
        {"ok": True, "identity": identity},
        _EXPECTED,
        what="isaac",
        endpoint="tcp://127.0.0.1:1",
        instance=instance,
    )


def test_the_identity_may_say_more_than_is_asked() -> None:
    assert _require({**_EXPECTED, "action_dim": 11, "instance": "a"}) == "a"


def test_the_same_scene_of_another_process_is_refused() -> None:
    assert _require({**_EXPECTED, "instance": "a"}, instance="a") == "a"
    with pytest.raises(ROSConfigError, match=r"isaac sidecar at .* is another process"):
        _require({**_EXPECTED, "instance": "b"}, instance="a")


def test_a_foreign_scene_is_refused() -> None:
    # A lingering lift_cube sidecar answering on our port.
    with pytest.raises(ROSConfigError, match=r"isaac sidecar at tcp://127.0.0.1:1 serves .*lift"):
        _require({"task": "isaac_sim/lift_cube", "layout": "lift_cube", "instance": "a"})


@pytest.mark.parametrize("identity", [None, "isaac_sim/manifest", {}, _EXPECTED])
def test_a_sidecar_that_does_not_say_what_it_loaded_is_refused(identity: object) -> None:
    """An older one was adopted, whatever it served."""
    with pytest.raises(ROSConfigError, match="does not say what it loaded"):
        _require(identity)


def test_what_a_sidecar_leaves_out_is_not_what_was_asked_for() -> None:
    with pytest.raises(ROSConfigError, match=r"'layout': '\(not named\)'"):
        _require({"task": _EXPECTED["task"], "instance": "a"})


def test_a_client_that_expects_nothing_takes_any_sidecar() -> None:
    reply = {"ok": True, "identity": {"task": "whatever", "instance": "a"}}
    require_sidecar_identity(reply, {}, what="isaac", endpoint="")
    assert reply == {"ok": True}  # the caller sees the reply without the identity
