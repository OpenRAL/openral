"""A scene carrier never costs a robot its modelled arm (#793, deploy_e2e).

A sim scene's carrier (``link_attachments`` with ``collision``, #773) is a link of the
robot in the safety kernel's collision model. The launch picks that model in
``_kernel_collision_model``: lowered from the MJCF where that is usable, else from the
manifest's ``collision_geometry``. With a carrier it used to keep the manifest model
whenever the robot had an MJCF, and for a robot whose manifest has no geometry of its own
(Sawyer, WidowX) that model was the carrier alone: no arm link was checked against the
world, the robot itself or a peer.

Real manifests, the real MJCF twins, the launch's own helper. No mocks.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any, NamedTuple

import pytest
from openral_core import RobotDescription, sim_scene_description
from openral_core.exceptions import ROSConfigError

REPO_ROOT = Path(__file__).resolve().parents[2]
LAUNCH = REPO_ROOT / "packages/openral_rskill_ros/launch/deploy_e2e.launch.py"
ROBOTS = sorted(p.parent.name for p in (REPO_ROOT / "robots").glob("*/robot.yaml"))
CARRIER = "Carrier"
FLOOR = {
    "shape": {"shape": "box", "half_extents_m": [0.12, 0.18, 0.005]},
    "origin_xyz_rpy": [0.37, 0.0, -0.42, 0.0, 0.0, 0.0],
}


@pytest.fixture(scope="module")
def launch_module() -> Any:
    """The real launch file, loaded by path — it is not an importable package."""
    for dep in ("launch", "launch_ros", "lifecycle_msgs", "openral_foxglove_bringup"):
        pytest.importorskip(dep, reason=f"{dep} is a module-level import of the launch file")
    spec = importlib.util.spec_from_file_location("deploy_e2e_launch_carrier_model", LAUNCH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["deploy_e2e_launch_carrier_model"] = module
    spec.loader.exec_module(module)
    return module


def _geometry_links(params: dict[str, Any]) -> set[str]:
    """Names of the links that carry at least one collision primitive."""
    names = list(params.get("collision_link_names") or [])
    carrying: set[int] = set()
    for key, value in params.items():
        if key.startswith("collision_") and key.endswith("_link") and isinstance(value, list):
            carrying |= {int(i) for i in value}
    return {names[i] for i in carrying}


def _primitives(params: dict[str, Any], link: str) -> list[tuple[object, ...]]:
    """Every primitive on ``link``: ``(family, *its row of each of the family's arrays)``."""
    names = list(params["collision_link_names"])
    out: list[tuple[object, ...]] = []
    for family in ("box", "capsule"):
        links = params.get(f"collision_{family}_link")
        if not isinstance(links, list):
            continue
        arrays = sorted(
            k
            for k, v in params.items()
            if k.startswith(f"collision_{family}_")
            and isinstance(v, list)
            and not k.endswith("_link")
        )
        for row, li in enumerate(links):
            if names[li] != link:
                continue
            cells: list[object] = [family]
            for key in arrays:
                stride = len(params[key]) // len(links)
                cells.extend(params[key][row * stride : (row + 1) * stride])
            out.append(tuple(cells))
    return sorted(out, key=repr)


class _Models(NamedTuple):
    """One robot's kernel model without a carrier, and with one on ``link``."""

    description: RobotDescription
    link: str
    bare: dict[str, Any]
    bare_is_mjcf: bool
    #: ``(collision_params, curve_robot, kernel_link_name)``, or the launch's refusal.
    carried: Any


def _twin_resolves(description: RobotDescription, manifest_dir: Path) -> bool:
    """Whether the MJCF the manifest declares loads here (an ``rd:`` twin needs its cache)."""
    if description.assets.mjcf is None:
        return False
    try:
        import mujoco
        from openral_core.assets import resolve_asset

        path = resolve_asset(description.assets.mjcf, "mjcf", manifest_dir=manifest_dir)
        mujoco.MjModel.from_xml_path(str(path))
    except Exception:  # reason: any failure to load is "does not resolve here"
        return False
    return True


def _models(mod: Any, robot: str, link: str | None = None) -> _Models:
    manifest = REPO_ROOT / "robots" / robot / "robot.yaml"
    description = RobotDescription.from_yaml(str(manifest))
    if description.assets.mjcf and not _twin_resolves(description, manifest.parent):
        # Without its twin the launch falls back to the manifest model: not the model a
        # deploy of this robot runs, so nothing here would be measuring the right thing.
        pytest.skip(f"{robot} declares an MJCF twin ({description.assets.mjcf}) that does not load")
    if link is None:
        if not description.joints:
            pytest.skip(f"{robot} has no joint, so no link to carry a carrier")
        link = description.joints[0].child_link
    bare, _, bare_names = mod._kernel_collision_model(description, manifest.parent, 0.0)
    carried = sim_scene_description(
        description,
        {"link_attachments": [{"prim": CARRIER, "link": link, "collision": [FLOOR]}]},
    )
    result: Any
    try:
        result = mod._kernel_collision_model(carried, manifest.parent, 0.0, [CARRIER])
    except ROSConfigError as exc:
        result = exc
    return _Models(description, link, bare, bool(bare_names), result)


@pytest.mark.parametrize("robot", ROBOTS)
def test_a_carrier_keeps_every_modelled_link(launch_module: Any, robot: str) -> None:
    """With a carrier, the kernel's model keeps the links the no-carrier model checks."""
    m = _models(launch_module, robot)
    before = _geometry_links(m.bare)
    if not before:
        # No arm model to keep: the carrier alone is not a model, the launch refuses.
        assert isinstance(m.carried, ROSConfigError), "a carrier-only kernel model"
        assert m.description.name in str(m.carried) and CARRIER in str(m.carried)
        return
    assert not isinstance(m.carried, ROSConfigError), m.carried
    params, _, carried_names = m.carried
    after = _geometry_links(params)
    assert CARRIER in after, "the carrier is a link with its primitive"
    assert {p[0] for p in _primitives(params, CARRIER)} == {"box"}
    robot_links = after - {CARRIER}
    if m.bare_is_mjcf == bool(carried_names):
        # One model, one naming: every link that had geometry still has it.
        assert before <= robot_links, (
            f"{robot}: {sorted(before - robot_links)} lost their geometry with a carrier"
        )
    else:
        # The no-carrier model is the MJCF's and the carrier one the manifest's, which name
        # links differently (SO-100's `gripper_base` is the MJCF's `Fixed_Jaw`). The model
        # selected is the manifest's: every link its collision_geometry covers has it.
        from openral_safety.envelope_loader import collision_params_from_description

        expected = _geometry_links(collision_params_from_description(m.description))
        assert expected, f"{robot} keeps the manifest model, which has geometry of its own"
        assert expected <= robot_links, (
            f"{robot}: {sorted(expected - robot_links)} lost their geometry with a carrier"
        )


@pytest.mark.parametrize(("robot", "link"), [("sawyer", "right_l6"), ("widowx", "gripper_link")])
def test_a_manifest_without_geometry_keeps_its_mjcf_arm(
    launch_module: Any, robot: str, link: str
) -> None:
    """Sawyer and WidowX: the MJCF arm, unchanged, plus the carrier, checked against it."""
    pytest.importorskip("mujoco")
    m = _models(launch_module, robot, link)
    bare = m.bare
    assert _geometry_links(bare), f"{robot}'s kernel model is its MJCF arm"
    assert not isinstance(m.carried, ROSConfigError), m.carried
    params, _, kernel_link_name = m.carried
    names = list(params["collision_link_names"])
    # The arm: every link the MJCF model has, in place, with identical primitives.
    n = int(bare["collision_n_links"])
    assert names[:n] == list(bare["collision_link_names"])
    assert int(params["collision_n_links"]) == n + 1 and names[n] == CARRIER
    for key in ("collision_parent", "collision_joint_kind", "collision_dof_index"):
        assert list(params[key])[:n] == list(bare[key]), key
    for arm_link in _geometry_links(bare):
        assert _primitives(params, arm_link) == _primitives(bare, arm_link), arm_link
    # The carrier: a fixed child of the carrying link's MJCF body, its box in that frame.
    carrying = kernel_link_name.get(link, link)
    assert names[params["collision_parent"][n]] == carrying
    assert params["collision_joint_kind"][n] == 0 and params["collision_dof_index"][n] == -1
    assert _primitives(params, CARRIER) == [
        ("box", 0.12, 0.18, 0.005, 0.37, 0.0, -0.42, 0.0, 0.0, 0.0)
    ]
    # Checked against the arm: allowed only with links rigid with the carrying one.
    pairs = list(params["collision_allowed_pairs"])
    allowed = {
        names[b if a == n else a]
        for a, b in zip(pairs[::2], pairs[1::2], strict=True)
        if n in (a, b)
    }
    # Worked out here from the bare model alone: two links are rigid with each other when
    # walking up through fixed joints (kind 0) ends on the same link.
    bare_kind = list(bare["collision_joint_kind"])
    bare_parent = list(bare["collision_parent"])

    def anchor(i: int) -> int:
        while bare_kind[i] == 0 and bare_parent[i] >= 0:
            i = bare_parent[i]
        return i

    at = names.index(carrying)
    rigid = {names[i] for i in range(n) if anchor(i) == anchor(at)}
    assert allowed == rigid, "exactly the links rigid with the carrying body, no other"
    assert set(names[:n]) - rigid, "some arm link moves against the carrier and is checked"
    # Every pair the arm had is still there: nothing the MJCF model checked is now allowed.
    bare_pairs = list(bare["collision_allowed_pairs"])
    assert pairs[: len(bare_pairs)] == bare_pairs


@pytest.mark.parametrize(
    ("robot", "link", "why"),
    [
        # No MJCF body at all: there is no frame to place the carrier's collision in.
        ("sawyer", "right_finger_pair", "has no body"),
        # A stand-in for two fingers that maps to the LEFT finger's body: the carrier would
        # ride one finger, at an offset written for another frame.
        ("widowx", "finger_pair", "stand-in"),
    ],
)
def test_a_carrier_on_a_link_the_mjcf_does_not_model_refuses_the_launch(
    launch_module: Any, robot: str, link: str, why: str
) -> None:
    pytest.importorskip("mujoco")
    m = _models(launch_module, robot, link)
    assert isinstance(m.carried, ROSConfigError), m.carried
    message = str(m.carried)
    assert m.description.name in message and CARRIER in message and link in message
    assert why in message


def test_a_carrier_only_model_says_whether_the_robot_declares_an_mjcf(
    launch_module: Any,
) -> None:
    """The refusal names what is missing: no MJCF at all, or one that lowered no model."""
    none = _models(launch_module, "pusht_2d")
    assert none.description.assets.mjcf is None
    assert isinstance(none.carried, ROSConfigError)
    assert "declares no MJCF" in str(none.carried)
    assert "see above" not in str(none.carried)


# ── The predictive-Cartesian EE link is never a carrier ─────────────────────
#
# `ee_link_index_from_collision_params` picks the deepest link. A carrier is a fixed
# child one level below the link it rides, so on the last link of an arm it won the
# contest: the kernel's Cartesian look-ahead would have steered a tote, not the wrist.


def _ee_name(params: dict[str, Any], skip: list[str]) -> str:
    from openral_safety.envelope_loader import ee_link_index_from_collision_params

    index = ee_link_index_from_collision_params(params, skip_links=skip)
    return str(params["collision_link_names"][index]) if index >= 0 else ""


def test_the_ee_link_of_an_mjcf_model_is_not_its_carrier(launch_module: Any) -> None:
    pytest.importorskip("mujoco")
    m = _models(launch_module, "sawyer", "right_l6")
    assert not isinstance(m.carried, ROSConfigError), m.carried
    params = m.carried[0]
    assert _ee_name(m.bare, []) == "right_l6", "the no-carrier EE this test rides on"
    assert _ee_name(params, []) == CARRIER, "unskipped, the carrier is the deepest link"
    assert _ee_name(params, [CARRIER]) == "right_l6"
    # No carrier: unchanged, whatever is named.
    assert _ee_name(m.bare, [CARRIER]) == _ee_name(m.bare, [])


@pytest.mark.parametrize("robot", ["openamrobot_v2", "openarm"])
def test_the_ee_link_of_a_manifest_model_is_not_its_carrier(launch_module: Any, robot: str) -> None:
    """A carrier on the very link the kernel steers: the EE stays that link."""
    manifest = REPO_ROOT / "robots" / robot / "robot.yaml"
    description = RobotDescription.from_yaml(str(manifest))
    # The model a carrier scene gets is the manifest's; its no-carrier EE is the link to ride.
    from openral_safety.envelope_loader import collision_params_from_description

    ee = _ee_name(collision_params_from_description(description), [])
    assert ee, f"{robot} has a manifest collision model"
    carried = sim_scene_description(
        description, {"link_attachments": [{"prim": CARRIER, "link": ee, "collision": [FLOOR]}]}
    )
    params, _, names = launch_module._kernel_collision_model(
        carried, manifest.parent, 0.0, [CARRIER]
    )
    assert not names, "a robot with manifest geometry keeps the manifest model"
    assert _ee_name(params, []) == CARRIER, "unskipped, the carrier is the deepest link"
    assert _ee_name(params, [CARRIER]) == ee


# ── A model whose only primitives no joint moves is not an arm model ────────
#
# The MJCF model is adopted when it has one primitive anywhere. With a primitive on a fixed
# pedestal alone, the carrier would be appended to a model that checks no moving link.


def _two_link_model(primitive_on: int, dof_index: list[int]) -> dict[str, Any]:
    """base (fixed) -> arm (revolute): one capsule on link ``primitive_on``."""
    return {
        "collision_n_links": 2,
        "collision_parent": [-1, 0],
        "collision_joint_kind": [0, 1],
        "collision_dof_index": dof_index,
        "collision_link_names": ["pedestal", "arm"],
        "collision_capsule_link": [primitive_on],
        "collision_capsule_radius": [0.05],
        "collision_capsule_half_length": [0.2],
        "collision_capsule_origin_xyzrpy": [0.0] * 6,
    }


def test_a_model_with_primitives_on_no_moving_link_refuses_a_carrier(launch_module: Any) -> None:
    refuse = launch_module._refuse_a_carrier_beside_no_moving_geometry
    # The arm link (set by joint column 0) carries the primitive: an arm model.
    refuse(_two_link_model(1, [-1, 0]), (), [CARRIER], "twolink")
    # Only the fixed pedestal does: nothing that moves would be checked.
    with pytest.raises(ROSConfigError, match=r"twolink.*Carrier.*pedestal"):
        refuse(_two_link_model(0, [-1, 0]), (), [CARRIER], "twolink")
    # A link only a base dof moves is held at zero by the kernel: it does not count either.
    with pytest.raises(ROSConfigError, match=r"twolink.*Carrier"):
        refuse(_two_link_model(1, [-1, 0]), (0,), [CARRIER], "twolink")


# ── Workcell allowed pairs are written in the manifest's link names ─────────


def test_workcell_pairs_resolve_in_the_mjcf_model(launch_module: Any) -> None:
    """`[Carrier, upper_arm_link]` composed against the manifest model before; the MJCF
    model names that link `wx250s/upper_arm_link`."""
    pytest.importorskip("mujoco")
    from openral_safety.envelope_loader import merge_extra_allowed_pairs

    m = _models(launch_module, "widowx", "gripper_link")
    assert not isinstance(m.carried, ROSConfigError), m.carried
    params, _, kernel_link_name = m.carried
    names = list(params["collision_link_names"])
    pairs = launch_module._pairs_in_kernel_naming(
        [(CARRIER, "upper_arm_link"), ("wx250s/wrist_link", "shoulder_link")],
        params,
        kernel_link_name,
    )
    assert pairs == [
        (CARRIER, "wx250s/upper_arm_link"),
        ("wx250s/wrist_link", "wx250s/shoulder_link"),  # a name the model has is kept
    ]
    merged = list(merge_extra_allowed_pairs(params, pairs)["collision_allowed_pairs"])
    added = {
        frozenset((names[a], names[b])) for a, b in zip(merged[::2], merged[1::2], strict=True)
    } - {
        frozenset((names[a], names[b]))
        for a, b in zip(
            params["collision_allowed_pairs"][::2],
            params["collision_allowed_pairs"][1::2],
            strict=True,
        )
    }
    assert frozenset((CARRIER, "wx250s/upper_arm_link")) in added
    # An unknown name is still refused, by the merge.
    unknown = launch_module._pairs_in_kernel_naming(
        [(CARRIER, "no_such_link")], params, kernel_link_name
    )
    with pytest.raises(ROSConfigError, match="no_such_link"):
        merge_extra_allowed_pairs(params, unknown)
