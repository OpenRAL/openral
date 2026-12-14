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
from typing import Any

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


def _models(mod: Any, robot: str, link: str | None = None) -> tuple[Any, Any, str]:
    """``(no-carrier model, with-carrier model or the refusal, carrying link)``."""
    manifest = REPO_ROOT / "robots" / robot / "robot.yaml"
    description = RobotDescription.from_yaml(str(manifest))
    if link is None:
        if not description.joints:
            pytest.skip(f"{robot} has no joint, so no link to carry a carrier")
        link = description.joints[0].child_link
    bare, _, _ = mod._kernel_collision_model(description, manifest.parent, 0.0)
    carried = sim_scene_description(
        description,
        {"link_attachments": [{"prim": CARRIER, "link": link, "collision": [FLOOR]}]},
    )
    try:
        model = mod._kernel_collision_model(carried, manifest.parent, 0.0, [CARRIER])
    except ROSConfigError as exc:
        return bare, exc, link
    return bare, model, link


@pytest.mark.parametrize("robot", ROBOTS)
def test_a_carrier_keeps_every_modelled_link(launch_module: Any, robot: str) -> None:
    """With a carrier, the kernel's model keeps the links the no-carrier model checks."""
    bare, result, _ = _models(launch_module, robot)
    before = _geometry_links(bare)
    if not before:
        # No arm model to keep: the carrier alone is not a model, the launch refuses.
        assert isinstance(result, ROSConfigError), "a carrier-only kernel model"
        assert robot in str(result) or RobotDescription.from_yaml(
            str(REPO_ROOT / "robots" / robot / "robot.yaml")
        ).name in str(result)
        assert CARRIER in str(result)
        return
    assert not isinstance(result, ROSConfigError), result
    params, _, _ = result
    after = _geometry_links(params)
    assert CARRIER in after, "the carrier is a link with its primitive"
    assert {p[0] for p in _primitives(params, CARRIER)} == {"box"}
    robot_links = after - {CARRIER}
    # The MJCF and the manifest name links differently (SO-100's `gripper_base` is the
    # MJCF's `Fixed_Jaw`): the same names where the model is the same, never fewer links.
    assert before <= robot_links or len(robot_links) >= len(before), (
        f"{robot}: {sorted(before - robot_links)} lost their geometry with a carrier"
    )


@pytest.mark.parametrize(("robot", "link"), [("sawyer", "right_l6"), ("widowx", "gripper_link")])
def test_a_manifest_without_geometry_keeps_its_mjcf_arm(
    launch_module: Any, robot: str, link: str
) -> None:
    """Sawyer and WidowX: the MJCF arm, unchanged, plus the carrier, checked against it."""
    pytest.importorskip("mujoco")
    bare, result, _ = _models(launch_module, robot, link)
    if not _geometry_links(bare):
        pytest.skip(f"{robot}'s MJCF twin does not resolve here")
    assert not isinstance(result, ROSConfigError), result
    params, _, kernel_link_name = result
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
    assert carrying in allowed
    kind = list(params["collision_joint_kind"])
    parent = list(params["collision_parent"])
    moving = {
        name
        for i, name in enumerate(names[:n])
        if name not in allowed and i != parent[n] and kind[i] != 0
    }
    assert moving, "some arm link moves against the carrier and is checked against it"
    assert allowed.isdisjoint(moving)
    # Every pair the arm had is still there: nothing the MJCF model checked is now allowed.
    bare_pairs = list(bare["collision_allowed_pairs"])
    assert pairs[: len(bare_pairs)] == bare_pairs


def test_a_carrier_on_a_link_with_no_mjcf_body_refuses_the_launch(launch_module: Any) -> None:
    """Sawyer's `right_finger_pair` is a manifest stand-in: the MJCF has no such body, so
    there is no frame to place the carrier's collision in."""
    pytest.importorskip("mujoco")
    bare, result, _ = _models(launch_module, "sawyer", "right_finger_pair")
    if not _geometry_links(bare):
        pytest.skip("sawyer's MJCF twin does not resolve here")
    assert isinstance(result, ROSConfigError)
    assert "sawyer" in str(result) and CARRIER in str(result)
    assert "right_finger_pair" in str(result)
