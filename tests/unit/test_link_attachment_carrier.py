"""A carried prim with ``collision`` becomes a rigid link of the robot (sim_scene_description)."""

from __future__ import annotations

import pytest
from openral_core import RobotDescription, link_attachment_contents, sim_scene_description
from openral_core.exceptions import ROSConfigError
from openral_safety.envelope_loader import collision_params_from_description

AMR = "robots/openamrobot_v2/robot.yaml"
FLOOR = {
    "shape": {"shape": "box", "half_extents_m": [0.12, 0.18, 0.005]},
    "origin_xyz_rpy": [0.37, 0.0, -0.42, 0.0, 0.0, 0.0],
}


def _tote(robot: str | None = None, **extra: object) -> dict[str, object]:
    return {
        "prim": "Tote",
        "link": "lift_carriage_link",
        "robot": robot,
        "collision": [FLOOR],
        **extra,
    }


def test_carrier_is_a_rigid_link_of_the_carrying_link_with_its_rigid_pairs_allowed() -> None:
    desc = sim_scene_description(RobotDescription.from_yaml(AMR), {"link_attachments": [_tote()]})
    params = collision_params_from_description(desc)
    names = list(params["collision_link_names"])
    tote = names.index("Tote")
    assert names[params["collision_parent"][tote]] == "lift_carriage_link"
    assert sum(1 for b in params["collision_box_link"] if b == tote) == 1
    pairs = set(desc.allowed_collision_pairs)
    # Rigid with the carriage (no joint between them): allowed. The arms move: checked.
    assert ("Tote", "lift_carriage_link") in pairs
    assert ("Tote", "adapter_plate_link") in pairs
    assert ("Tote", "openarm_left_base_link") in pairs  # the arm's pedestal is bolted on
    # The hand reaching in is a contact phase (the kernel's provider), never a static pair.
    assert ("Tote", "openarm_left_ee_link1") not in pairs
    assert ("Tote", "openarm_left_ee_base_link") not in pairs
    assert ("Tote", "openarm_left_link5") not in pairs  # the forearm is checked
    assert ("Tote", "lift_column_base_link") not in pairs  # the lift moves the carriage


def test_moveit_checks_exactly_the_pairs_the_kernel_checks() -> None:
    import xml.etree.ElementTree as ET
    from pathlib import Path

    from openral_core.moveit_config import moveit_hand_contact_pairs, moveit_srdf

    desc = sim_scene_description(RobotDescription.from_yaml(AMR), {"link_attachments": [_tote()]})
    urdf = (Path(AMR).parent / "openamrobot_v2.urdf").read_text(encoding="utf-8")
    srdf = ET.fromstring(moveit_srdf(desc, urdf))
    off = {frozenset((d.get("link1"), d.get("link2"))) for d in srdf.iter("disable_collisions")}
    # One matrix: a plan goes around the tote (v9B pushed a finger into its wall), as the
    # kernel refuses the contact outside a contact phase.
    assert frozenset(("Tote", "openarm_left_ee_link1")) not in off
    assert frozenset(("Tote", "lift_carriage_link")) in off  # rigid: never checked
    # The phase's pairs: every hand link against the carrier, and nothing else.
    contact = moveit_hand_contact_pairs(desc)
    assert ("Tote", "openarm_left_ee_link1") in contact
    assert {a for a, _ in contact} == {"Tote"} and {b for _, b in contact} == set(desc.hand_links())


def test_moveit_keeps_one_clearance_from_the_world_and_from_what_the_robot_carries(
    tmp_path: object,
) -> None:
    import xml.etree.ElementTree as ET
    from pathlib import Path

    from openral_core.moveit_config import MOVEIT_CLEARANCE_M, moveit_planning_params, moveit_urdf

    desc = sim_scene_description(RobotDescription.from_yaml(AMR), {"link_attachments": [_tote()]})
    urdf = (Path(AMR).parent / "openamrobot_v2.urdf").read_text(encoding="utf-8")
    out = ET.fromstring(moveit_urdf(desc, urdf, Path(str(tmp_path))))
    box = out.find("link[@name='Tote']/collision/geometry/box")
    assert box is not None
    # v14B: a plan skimmed the rim by ~1 mm; the arm, ~1 cm behind, hooked a finger on it.
    # A carrier is world that rides the robot: MoveIt's padding does not reach it, so its
    # shapes are grown by the same clearance.
    grown = [2 * (h + MOVEIT_CLEARANCE_M) for h in FLOOR["shape"]["half_extents_m"]]  # type: ignore[index]
    assert [float(v) for v in box.get("size", "").split()] == pytest.approx(grown)
    assert moveit_planning_params(desc)["default_robot_padding"] == MOVEIT_CLEARANCE_M
    # Its exact shapes ride a twin link, checked against nothing until a goal asks.
    exact = out.find("link[@name='Tote_exact']/collision/geometry/box")
    assert exact is not None
    kernel = [2 * h for h in FLOOR["shape"]["half_extents_m"]]  # type: ignore[index]
    assert [float(v) for v in exact.get("size", "").split()] == pytest.approx(kernel)
    from openral_core.moveit_config import moveit_srdf

    srdf = ET.fromstring(moveit_srdf(desc, urdf))
    assert [d.get("link") for d in srdf.iter("disable_default_collisions")] == ["Tote_exact"]
    # The kernel's own geometry is unchanged.
    tote = next(g for g in desc.collision_geometry if g.link_name == "Tote")
    assert list(tote.shape.half_extents_m) == FLOOR["shape"]["half_extents_m"]  # type: ignore[union-attr,index]


def test_only_this_scene_robots_carrier_applies(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENRAL_SCENE_ROBOT", "a")
    base = RobotDescription.from_yaml(AMR)
    other = sim_scene_description(base, {"link_attachments": [_tote("b")]})
    assert other is base
    mine = sim_scene_description(base, {"link_attachments": [_tote("a")]})
    assert "Tote" in {f.child_link for f in mine.fixed_attachments}


def test_no_collision_changes_nothing_and_a_bad_carrier_is_refused() -> None:
    base = RobotDescription.from_yaml(AMR)
    plain = {"prim": "Tote", "link": "lift_carriage_link"}
    assert sim_scene_description(base, {"link_attachments": [plain]}) is base
    with pytest.raises(ROSConfigError, match="not a link"):
        sim_scene_description(base, {"link_attachments": [_tote(link="nope")]})
    with pytest.raises(ROSConfigError, match="already has"):
        sim_scene_description(base, {"link_attachments": [_tote(prim="base_link")]})


def test_a_carrier_may_ride_a_mimic_link() -> None:
    # openarm_left_ee_link2 is posed only by a mimic joint (the second finger).
    desc = sim_scene_description(
        RobotDescription.from_yaml(AMR),
        {"link_attachments": [_tote(link="openarm_left_ee_link2")]},
    )
    carrier = next(f for f in desc.fixed_attachments if f.child_link == "Tote")
    assert carrier.parent_link == "openarm_left_ee_link2"


@pytest.mark.parametrize("above", [-0.01, float("nan"), float("inf"), True, "0.05"])
def test_a_bad_contents_height_is_refused(above: object) -> None:
    from openral_core import link_attachment_contents

    with pytest.raises(ROSConfigError, match="contents_above_m"):
        link_attachment_contents({"link_attachments": [_tote(contents_above_m=above)]})


def test_a_carrier_without_a_prim_is_refused() -> None:
    entry = _tote()
    del entry["prim"]
    with pytest.raises(ROSConfigError, match="names no prim"):
        sim_scene_description(RobotDescription.from_yaml(AMR), {"link_attachments": [entry]})


def _box(half: list[float], origin: list[float]) -> dict[str, object]:
    return {"shape": {"shape": "box", "half_extents_m": half}, "origin_xyz_rpy": origin}


# The tote on lift_carriage_link as openral-pro's scenes/deploy/amr_shelf_aisle.yaml declares
# it: rims, a floor, and four walls sloped by pitch (x walls) or roll (y walls).
PRO_TOTE = [
    _box([0.003, 0.20335, 0.004], [0.2296, -0.00595, -0.28535, 0.0, 0.0, 0.0]),
    _box([0.002, 0.20135, 0.068489], [0.241626, -0.00595, -0.349271, 0.0, -0.161308, 0.0]),
    _box([0.003, 0.20335, 0.004], [0.5178, -0.00595, -0.28535, 0.0, 0.0, 0.0]),
    _box([0.1471, 0.003, 0.004], [0.3737, 0.1944, -0.28535, 0.0, 0.0, 0.0]),
    _box([0.1471, 0.003, 0.004], [0.3737, -0.2063, -0.28535, 0.0, 0.0, 0.0]),
    _box([0.002, 0.20135, 0.068489], [0.505774, -0.00595, -0.349271, 0.0, 0.161308, 0.0]),
    _box([0.1191, 0.1759, 0.0045], [0.3737, -0.0059, -0.42105, 0.0, 0.0, 0.0]),
    _box([0.1451, 0.002, 0.068442], [0.3737, 0.182675, -0.349263, -0.156982, 0.0, 0.0]),
    _box([0.1451, 0.002, 0.068449], [0.3737, -0.194525, -0.349264, 0.157703, 0.0, 0.0]),
]


def test_the_collision_box_bounds_rotate_each_box() -> None:
    from openral_core import collision_boxes_aabb

    # Sloped, the walls' tops stay level with the rims (z -0.28135); with the rpy dropped
    # they stand 0.6 mm higher (top -0.28078, centre z -0.35317), and with pitch and roll
    # swapped the box grows on every axis: either fails this.
    aabb = collision_boxes_aabb(PRO_TOTE)
    assert aabb is not None
    lo, hi = aabb
    assert lo == pytest.approx([0.2266, -0.2093, -0.42555], abs=1e-6)
    assert hi == pytest.approx([0.5208, 0.1974, -0.28135], abs=1e-6)
    assert [(a + b) / 2 for a, b in zip(lo, hi, strict=True)] == pytest.approx(
        [0.3737, -0.00595, -0.35345], abs=1e-6
    )


def test_collision_with_a_non_box_has_no_box_bounds() -> None:
    from openral_core import collision_boxes_aabb

    sphere = {"shape": {"shape": "sphere", "radius_m": 0.1}, "origin_xyz_rpy": [0.0] * 6}
    assert collision_boxes_aabb([]) is None
    assert collision_boxes_aabb(None) is None
    assert collision_boxes_aabb([*PRO_TOTE, sphere]) is None
    with pytest.raises(ROSConfigError, match="all of it boxes"):
        link_attachment_contents(
            {"link_attachments": [_tote(collision=[FLOOR, sphere], contents_above_m=0.0)]}
        )
