"""Graded placement success for the Isaac manifest scene (``IsaacSimOptions.placement_success``).

Host side: the options model validates against a real scene fixture
(``scenes/deploy/isaac_openarm_warehouse.yaml``) and resolves the scene's prompt
into the sidecar's grading spec. Sidecar side: the scene module's pure grading
helpers (imported without Isaac, like ``test_isaac_manifest_scene``).
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml
from hypothesis import given
from hypothesis import strategies as st
from openral_core.exceptions import ROSConfigError
from openral_sim.backends.isaac_sim import (
    DEFAULT_PLACEMENT_GRADES,
    IsaacPlacement,
    IsaacPlacementGrade,
    IsaacPlacementRegion,
    IsaacPlacementSuccess,
    IsaacSimOptions,
    _placement_success_robot_spec,
    _placement_success_spec,
)
from pydantic import ValidationError

_REPO = Path(__file__).resolve().parents[2]
_WAREHOUSE = _REPO / "scenes/deploy/isaac_openarm_warehouse.yaml"
_PROMPT = "put the cracker box on the shelf"


def _warehouse_options(placement_success: dict[str, Any]) -> dict[str, Any]:
    opts = dict(yaml.safe_load(_WAREHOUSE.read_text())["scene"]["backend_options"])
    opts["placement_success"] = placement_success
    return opts


def _shelf_success(**overrides: Any) -> dict[str, Any]:
    spec: dict[str, Any] = {
        "regions": {
            "shelf_1": {"min_xyz": [-0.7, 4.75, 0.2], "max_xyz": [-0.4, 4.95, 0.5]},
            "shelf_2": {"min_xyz": [-0.7, 4.95, 0.2], "max_xyz": [-0.4, 5.25, 0.5]},
        },
        "tasks": {
            _PROMPT: [{"object": "cracker_box", "target": "shelf_1", "adjacent": ["shelf_2"]}]
        },
    }
    spec.update(overrides)
    return spec


def test_warehouse_scene_validates_with_a_placement_success_block() -> None:
    opts = IsaacSimOptions.model_validate(_warehouse_options(_shelf_success()))
    assert opts.placement_success is not None
    assert opts.placement_success.tasks[_PROMPT][0].adjacent == ["shelf_2"]


def test_placement_of_an_object_the_scene_does_not_have_is_refused() -> None:
    bad = _shelf_success(tasks={_PROMPT: [{"object": "tomato_can", "target": "shelf_1"}]})
    with pytest.raises(ValidationError, match="tomato_can"):
        IsaacSimOptions.model_validate(_warehouse_options(bad))


def test_placement_naming_an_unknown_region_is_refused() -> None:
    bad = _shelf_success(tasks={_PROMPT: [{"object": "cracker_box", "target": "shelf_9"}]})
    with pytest.raises(ValidationError, match="shelf_9"):
        IsaacSimOptions.model_validate(_warehouse_options(bad))


def test_placing_the_same_object_twice_in_one_task_is_refused() -> None:
    twice = [
        {"object": "cracker_box", "target": "shelf_1"},
        {"object": "cracker_box", "target": "shelf_2"},
    ]
    with pytest.raises(ValidationError, match="twice"):
        IsaacSimOptions.model_validate(_warehouse_options(_shelf_success(tasks={_PROMPT: twice})))


def test_a_static_object_cannot_be_graded() -> None:
    opts = _warehouse_options(_shelf_success())
    opts["objects"] = [
        {**o, "dynamic": False} if o["name"] == "cracker_box" else o for o in opts["objects"]
    ]
    with pytest.raises(ValidationError, match="static"):
        IsaacSimOptions.model_validate(opts)


@pytest.mark.parametrize("bad", [float("inf"), float("nan")])
def test_a_non_finite_yaw_offset_is_refused(bad: float) -> None:
    from openral_sim.backends.isaac_sim import IsaacObjectPoseNoise

    with pytest.raises(ValidationError, match="finite"):
        IsaacObjectPoseNoise(yaw_offsets_deg=(0.0, bad))
    assert IsaacObjectPoseNoise(yaw_offsets_deg=(0.0, 90.0)).yaw_offsets_deg == (0.0, 90.0)


def test_rubric_names_must_be_unique_and_the_first_grade_scores_full_credit() -> None:
    level = {"name": "in", "score": 1.0, "region": "target"}
    with pytest.raises(ValidationError, match="unique names"):
        IsaacSimOptions.model_validate(_warehouse_options(_shelf_success(grades=[level, level])))
    with pytest.raises(ValidationError, match="unique names"):
        IsaacSimOptions.model_validate(
            _warehouse_options(_shelf_success(grades=[{**level, "name": "fail"}]))
        )
    with pytest.raises(ValidationError, match=r"must score 1\.0"):
        IsaacSimOptions.model_validate(
            _warehouse_options(_shelf_success(grades=[{**level, "score": 0.5}]))
        )
    # A second full-credit level would tie the success grade in worst_grade.
    with pytest.raises(ValidationError, match="only the success grade"):
        IsaacSimOptions.model_validate(
            _warehouse_options(_shelf_success(grades=[level, {**level, "name": "also"}]))
        )


def test_inverted_region_is_refused() -> None:
    bad = _shelf_success()
    bad["regions"]["shelf_1"] = {"min_xyz": [0.0, 0.0, 1.0], "max_xyz": [1.0, 1.0, 0.5]}
    with pytest.raises(ValidationError, match="min < max"):
        IsaacSimOptions.model_validate(_warehouse_options(bad))


def test_spec_resolves_the_scene_prompt_into_boxes() -> None:
    opts = IsaacSimOptions.model_validate(_warehouse_options(_shelf_success()))
    spec = _placement_success_spec(opts.placement_success, _PROMPT)
    assert spec is not None
    (placement,) = spec["placements"]
    assert placement["object"] == "cracker_box"
    assert placement["target"] == {"min": [-0.7, 4.75, 0.2], "max": [-0.4, 4.95, 0.5]}
    assert placement["adjacent"] == [{"min": [-0.7, 4.95, 0.2], "max": [-0.4, 5.25, 0.5]}]
    assert (spec["settle_s"], spec["upright_tol_deg"], spec["rest_turn_deg_s"]) == (1.0, 20.0, 10.0)
    assert [g["name"] for g in spec["grades"]] == ["complete", "partial", "semi"]
    assert spec["grades"][0] == {
        "name": "complete",
        "score": 1.0,
        "region": "target",
        "requires_upright": True,
    }


def test_spec_refuses_a_prompt_it_does_not_grade() -> None:
    opts = IsaacSimOptions.model_validate(_warehouse_options(_shelf_success()))
    with pytest.raises(ROSConfigError, match="put the cracker box on the shelf"):
        _placement_success_spec(opts.placement_success, "put the sugar box on the shelf")


def _deploy_task() -> Any:
    """The task `openral deploy sim` builds the warehouse with: `_hal_deploy_noop`, no prompt."""
    from openral_hal.sim_bringup import _load_scene_for_hal

    task = _load_scene_for_hal(str(_WAREHOUSE)).task
    assert task.id.endswith("/_hal_deploy_noop") and task.instruction == ""
    return task


def test_deploy_sim_boots_with_no_active_rubric_and_one_per_prompt() -> None:
    """Regression: deploy sim's empty instruction raised ``placement_success has no entry
    for the scene's instruction ''`` and the HAL never connected. Now no rubric is active
    at boot and every prompt's rubric ships for the sidecar's ``set_task``."""
    sugar = "put the sugar box on the shelf"
    tasks = {
        _PROMPT: [{"object": "cracker_box", "target": "shelf_1", "adjacent": ["shelf_2"]}],
        sugar: [{"object": "sugar_box", "target": "shelf_2"}],
    }
    opts = IsaacSimOptions.model_validate(_warehouse_options(_shelf_success(tasks=tasks)))
    spec = _placement_success_robot_spec(opts.placement_success, _deploy_task())
    assert spec["placement_success"] is None
    by_prompt = spec["placement_success_by_prompt"]
    assert list(by_prompt) == sorted(tasks)  # sorted: the spec bytes (its hash) are stable
    # A dispatched prompt activates exactly the rubric `sim run` would resolve for it.
    for prompt in tasks:
        assert by_prompt[prompt] == _placement_success_spec(opts.placement_success, prompt)
    # A prompt without an entry has none: that goal is not graded.
    assert by_prompt.get("wave hello") is None


def test_sim_run_still_resolves_and_refuses_the_scene_prompt_at_build() -> None:
    from openral_core import TaskSpec

    opts = IsaacSimOptions.model_validate(_warehouse_options(_shelf_success()))
    run = TaskSpec(id="isaac_sim/shelf", scene_id="isaac_sim", instruction=_PROMPT)
    spec = _placement_success_robot_spec(opts.placement_success, run)
    assert spec == {
        "placement_success": _placement_success_spec(opts.placement_success, _PROMPT),
        "placement_success_by_prompt": None,
    }
    other = run.model_copy(update={"instruction": "put the sugar box on the shelf"})
    with pytest.raises(ROSConfigError, match="has no entry"):
        _placement_success_robot_spec(opts.placement_success, other)


def test_a_deploy_scene_without_placement_success_grades_nothing() -> None:
    assert _placement_success_robot_spec(None, _deploy_task()) == {
        "placement_success": None,
        "placement_success_by_prompt": None,
    }


@pytest.fixture(scope="module")
def scene_mod() -> Any:
    tools = str(_REPO / "tools")
    if tools not in sys.path:
        sys.path.insert(0, tools)
    import isaac_manifest_scene

    return isaac_manifest_scene


_SLOT = {
    "target": {"min": [0.0, 0.2, 0.5], "max": [0.5, 0.4, 0.62]},
    "adjacent": [{"min": [0.0, 0.0, 0.5], "max": [0.5, 0.2, 0.62]}],
}
_LEVEL = np.array([1.0, 0.0, 0.0, 0.0])
_UP = np.array([0.0, 0.0, 1.0])
_RUBRIC = [g.model_dump() for g in DEFAULT_PLACEMENT_GRADES]
_SCORES = {"complete": 1.0, "partial": 0.5, "semi": 0.25, "fail": 0.0}


@pytest.mark.parametrize(
    ("where", "fallen", "grade"),
    [
        ((0.2, 0.3, 0.55), False, "complete"),
        ((0.2, 0.3, 0.53), True, "partial"),
        ((0.2, 0.1, 0.55), False, "semi"),
        ((0.2, 0.1, 0.53), True, "semi"),  # next slot, fallen: still the neighbour
        ((0.2, -0.1, 0.55), False, "fail"),  # two slots over
        ((0.2, 0.3, 0.25), False, "fail"),  # the right slot's column, wrong shelf
    ],
)
def test_placement_grade(
    scene_mod: Any, where: tuple[float, float, float], fallen: bool, grade: str
) -> None:
    quat = scene_mod._rpy_quat(np.pi / 2, 0.0, 0.3) if fallen else scene_mod._yaw_quat(0.3)
    assert scene_mod.placement_grade(np.array(where), quat, _UP, _SLOT, 20.0, _RUBRIC) == grade


def test_the_scene_rubric_is_evaluated_in_order(scene_mod: Any) -> None:
    anywhere_in_target = [
        {"name": "in", "score": 1.0, "region": "target", "requires_upright": False}
    ]
    fallen = scene_mod._rpy_quat(np.pi / 2, 0.0, 0.3)
    assert (
        scene_mod.placement_grade(
            np.array([0.2, 0.3, 0.53]), fallen, _UP, _SLOT, 20.0, anywhere_in_target
        )
        == "in"
    )
    assert (
        scene_mod.placement_grade(
            np.array([0.2, 0.1, 0.55]), _LEVEL, _UP, _SLOT, 20.0, anywhere_in_target
        )
        == "fail"
    )
    assert scene_mod.grade_scores(anywhere_in_target) == {"in": 1.0, "fail": 0.0}


def test_upright_follows_the_declared_up_axis(scene_mod: Any) -> None:
    # An asset authored lying down, stood up by a quarter roll: standing is upright.
    up = scene_mod.object_up_axis(np.pi / 2, 0.0)
    standing = scene_mod._rpy_quat(np.pi / 2, 0.0, 1.0)
    where = np.array([0.2, 0.3, 0.55])
    assert scene_mod.placement_grade(where, standing, up, _SLOT, 20.0, _RUBRIC) == "complete"
    assert scene_mod.placement_grade(where, _LEVEL, up, _SLOT, 20.0, _RUBRIC) == "partial"


def test_tilt_tolerance(scene_mod: Any) -> None:
    where = np.array([0.2, 0.3, 0.55])
    tilted = scene_mod._rpy_quat(np.radians(15.0), 0.0, 0.0)
    assert scene_mod.placement_grade(where, tilted, _UP, _SLOT, 20.0, _RUBRIC) == "complete"
    assert scene_mod.placement_grade(where, tilted, _UP, _SLOT, 10.0, _RUBRIC) == "partial"


def test_episode_grade_is_the_worst_placement(scene_mod: Any) -> None:
    assert scene_mod.worst_grade(["complete", "complete"], _SCORES) == "complete"
    assert scene_mod.worst_grade(["complete", "partial", "semi"], _SCORES) == "semi"
    assert scene_mod.worst_grade(["complete", "fail"], _SCORES) == "fail"


def test_rest_is_judged_over_the_settle_window(scene_mod: Any) -> None:
    dt, settle, speed, turn = 1 / 30, 1.0, 0.02, np.radians(10.0)
    q = scene_mod._yaw_quat(0.0)

    def window(step_m: float, n: int = 31, yaw_step: float = 0.0) -> list[Any]:
        return [
            (i * dt, np.array([i * step_m, 0.0, 0.0]), scene_mod._yaw_quat(i * yaw_step))
            for i in range(n)
        ]

    assert scene_mod.settled(window(0.0002), settle, speed, turn)  # 6 mm/s for 1 s
    assert not scene_mod.settled(window(0.0002, n=30), settle, speed, turn)  # not 1 s yet
    assert not scene_mod.settled(window(0.001), settle, speed, turn)  # 30 mm/s: still moving
    assert not scene_mod.settled(window(0.0, yaw_step=np.radians(1.0)), settle, speed, turn)
    assert scene_mod.settled(window(0.0, yaw_step=np.radians(0.1)), settle, speed, turn)
    # Spark ev_tracking_rs_10 (2026-11-02): a carton resting in its slot jittered 0.5 mm per
    # 30 Hz tick (16 mm/s apparent, 14 % of ticks over 20 mm/s) yet stayed within 0.7 mm over
    # every second; the per-tick timer never reached 1 s and the placement never graded.
    jitter = [(i * dt, np.array([0.0007 if i % 2 else 0.0, 0.0, 0.0]), q) for i in range(31)]
    assert scene_mod.settled(jitter, settle, speed, turn)
    assert not scene_mod.settled([], settle, speed, turn)
    assert scene_mod._quat_angle(
        scene_mod._yaw_quat(0.0), scene_mod._yaw_quat(0.2)
    ) == pytest.approx(0.2)


def test_reward_ends_the_episode_only_on_complete(scene_mod: Any) -> None:
    reward = scene_mod.placement_reward
    assert reward("complete", False, _SCORES, "complete") == (1.0, True)
    assert reward("partial", False, _SCORES, "complete") == (0.0, False)
    assert reward("partial", True, _SCORES, "complete") == (0.5, False)
    assert reward("semi", True, _SCORES, "complete") == (0.25, False)
    assert reward("fail", True, _SCORES, "complete") == (0.0, False)
    assert reward("in", False, {"in": 1.0, "fail": 0.0}, "in") == (1.0, True)  # a one-level rubric


def test_a_reset_returns_the_scene_to_its_boot_rubric(scene_mod: Any) -> None:
    """A kept-alive sidecar serves one episode after another: the rubric a goal's `set_task`
    switched on must not outlive its episode (the next episode boots ungraded, like a fresh
    sidecar). The real `_on_reset` / `set_task` on a scene built without Isaac."""
    scene = object.__new__(scene_mod.IsaacManifestScene)
    scene._objects = []  # no pose_noise object to redraw
    scene._attachments = []  # no link attachment carries anything
    scene._boot_placement_success = None
    scene._placement_by_prompt = {"put it there": {"placements": [], "grades": _RUBRIC}}
    scene._rest_window = {}
    scene._grade_clock_s = 0.0
    scene._activate_placement_success(None)
    assert scene.set_task("put it there")["graded"] is True
    scene._placement_grade = "complete"
    scene._on_reset(np.random.default_rng(0))
    assert scene._placement_success is None
    assert scene._placement_grade == "fail"
    assert scene.set_task("not graded")["graded"] is False


# ── Schema fuzz: round-trip + JSON Schema for every placement model ──────────────────

_coord = st.floats(min_value=-10.0, max_value=10.0, allow_nan=False, allow_infinity=False)
_span = st.floats(min_value=1e-3, max_value=5.0, allow_nan=False, allow_infinity=False)
_name = st.text(alphabet="abcdefghijklmnopqrstuvwxyz_0123456789", min_size=1, max_size=12)


@st.composite
def _regions(draw: st.DrawFn) -> IsaacPlacementRegion:
    lo = draw(st.tuples(_coord, _coord, _coord))
    span = draw(st.tuples(_span, _span, _span))
    hi = tuple(a + b for a, b in zip(lo, span, strict=True))
    return IsaacPlacementRegion(min_xyz=lo, max_xyz=hi)


@st.composite
def _placements(draw: st.DrawFn, region_names: list[str]) -> IsaacPlacement:
    return IsaacPlacement(
        object=draw(_name),
        target=draw(st.sampled_from(region_names)),
        adjacent=draw(st.lists(st.sampled_from(region_names), max_size=3)),
    )


@st.composite
def _rubrics(draw: st.DrawFn) -> list[IsaacPlacementGrade]:
    names = draw(st.lists(_name.filter(lambda n: n != "fail"), min_size=1, max_size=4, unique=True))
    levels = [
        IsaacPlacementGrade(
            name=n,
            score=1.0
            if i == 0
            else draw(st.floats(min_value=0.0, max_value=1.0, exclude_max=True, allow_nan=False)),
            region=draw(st.sampled_from(["target", "adjacent"])),
            requires_upright=draw(st.booleans()),
        )
        for i, n in enumerate(names)
    ]
    return levels


@st.composite
def _successes(draw: st.DrawFn) -> IsaacPlacementSuccess:
    names = draw(st.lists(_name, min_size=1, max_size=4, unique=True))
    prompts = draw(st.lists(st.text(min_size=1, max_size=24), min_size=1, max_size=3, unique=True))
    return IsaacPlacementSuccess(
        regions={n: draw(_regions()) for n in names},
        tasks={
            p: draw(
                st.lists(_placements(names), min_size=1, max_size=2, unique_by=lambda x: x.object)
            )
            for p in prompts
        },
        grades=draw(_rubrics()),
        upright_tol_deg=draw(st.floats(min_value=0.1, max_value=89.9, allow_nan=False)),
        settle_s=draw(st.floats(min_value=0.0, max_value=10.0, allow_nan=False)),
        rest_speed_m_s=draw(st.floats(min_value=1e-4, max_value=1.0, allow_nan=False)),
    )


@given(region=_regions())
def test_placement_region_round_trips(region: IsaacPlacementRegion) -> None:
    assert IsaacPlacementRegion.model_validate(region.model_dump()) == region
    assert IsaacPlacementRegion.model_validate_json(region.model_dump_json()) == region


@given(success=_successes())
def test_placement_success_round_trips(success: IsaacPlacementSuccess) -> None:
    assert IsaacPlacementSuccess.model_validate(success.model_dump()) == success
    assert IsaacPlacementSuccess.model_validate_json(success.model_dump_json()) == success
    for placements in success.tasks.values():
        for placement in placements:
            assert IsaacPlacement.model_validate_json(placement.model_dump_json()) == placement


@pytest.mark.parametrize(
    "model", [IsaacPlacementRegion, IsaacPlacement, IsaacPlacementGrade, IsaacPlacementSuccess]
)
def test_placement_models_export_a_json_schema(model: type[Any]) -> None:
    schema = model.model_json_schema()
    assert schema["title"] == model.__name__
    assert set(model.model_fields) <= set(schema["properties"])


def test_one_or_two_of_three_oranges_placed_is_the_some_placed_grade(scene_mod: Any) -> None:
    """2026-10-23 request: PickOrange earns partial credit for one or two oranges on the
    plate and its success grade only for all three; the worst placement alone said fail."""
    scores = {"complete": 1.0, "fail": 0.0, "partial": 0.5}
    some = {"name": "partial", "score": 0.5}
    grade = scene_mod.episode_grade
    assert grade(["fail", "fail", "fail"], scores, some) == "fail"
    assert grade(["complete", "fail", "fail"], scores, some) == "partial"
    assert grade(["complete", "complete", "fail"], scores, some) == "partial"
    assert grade(["complete", "complete", "complete"], scores, some) == "complete"
    assert grade(["complete", "fail"], scores, None) == "fail", "unset: the worst, as before"


def test_the_pick_orange_scene_sends_its_some_placed_grade_to_the_sidecar() -> None:
    from openral_core import TaskSpec

    raw = yaml.safe_load(
        (
            Path(__file__).resolve().parents[2] / "scenes/deploy/isaac_leisaac_pick_orange.yaml"
        ).read_text()
    )
    ps = IsaacPlacementSuccess.model_validate(raw["scene"]["backend_options"]["placement_success"])
    assert ps.some_placed is not None and ps.some_placed.name == "partial"
    deploy = TaskSpec(id="isaac_sim/_hal_deploy_noop", scene_id="isaac_sim")
    spec = _placement_success_robot_spec(ps, deploy)["placement_success_by_prompt"]
    assert spec["Grab orange and place into plate"]["some_placed"] == {
        "name": "partial",
        "score": 0.5,
    }


def test_some_placed_must_not_reuse_a_rubric_grade_name() -> None:
    box = IsaacPlacementRegion(min_xyz=(0, 0, 0), max_xyz=(1, 1, 1))
    with pytest.raises(ValidationError, match="episode grade of its own"):
        IsaacPlacementSuccess(
            regions={"a": box},
            tasks={"t": [IsaacPlacement(object="o", target="a")]},
            some_placed={"name": "complete", "score": 0.5},
        )


def test_also_targets_resolve_and_grade_as_the_target(scene_mod: Any) -> None:
    # An aisle: the prompt names the slot, the dock picks the shelf, so the same slot on
    # another shelf (shelf_2 here) counts as the target too.
    task = [{"object": "cracker_box", "target": "shelf_1", "also_targets": ["shelf_2"]}]
    opts = IsaacSimOptions.model_validate(_warehouse_options(_shelf_success(tasks={_PROMPT: task})))
    spec = _placement_success_spec(opts.placement_success, _PROMPT)
    assert spec is not None
    (placement,) = spec["placements"]
    assert placement["also_targets"] == [{"min": [-0.7, 4.95, 0.2], "max": [-0.4, 5.25, 0.5]}]
    up = scene_mod._yaw_quat(0.0)
    assert (
        scene_mod.placement_grade(np.array([-0.5, 5.1, 0.3]), up, _UP, placement, 20.0, _RUBRIC)
        == "complete"
    )
    assert (
        scene_mod.placement_grade(np.array([-0.5, 5.5, 0.3]), up, _UP, placement, 20.0, _RUBRIC)
        == "fail"
    )


def test_an_unknown_also_target_is_refused() -> None:
    task = [{"object": "cracker_box", "target": "shelf_1", "also_targets": ["shelf_9"]}]
    with pytest.raises(ValidationError, match="shelf_9"):
        IsaacSimOptions.model_validate(_warehouse_options(_shelf_success(tasks={_PROMPT: task})))


def test_any_of_names_interchangeable_objects_and_each_must_exist() -> None:
    """A tote of interchangeable cartons: whichever the policy places fills the slot."""
    ok = _shelf_success(
        tasks={
            _PROMPT: [{"object": "cracker_box", "any_of": ["mustard_bottle"], "target": "shelf_1"}]
        }
    )
    opts = IsaacSimOptions.model_validate(_warehouse_options(ok))
    assert opts.placement_success is not None
    spec = _placement_success_spec(opts.placement_success, _PROMPT)
    assert spec is not None and spec["placements"][0]["any_of"] == ["mustard_bottle"]
    bad = _shelf_success(
        tasks={_PROMPT: [{"object": "cracker_box", "any_of": ["tomato_can"], "target": "shelf_1"}]}
    )
    with pytest.raises(ValidationError, match="tomato_can"):
        IsaacSimOptions.model_validate(_warehouse_options(bad))


# ── Interchangeable objects (`any_of`): candidates, goal-start snapshot, shared world ──

_ELSEWHERE = np.array([5.0, 5.0, 0.0])
_IN_SLOT = np.array([0.25, 0.3, 0.55])
_IN_ADJACENT = np.array([0.25, 0.1, 0.55])
_ON_SIDE = np.array([np.cos(np.pi / 4), np.sin(np.pi / 4), 0.0, 0.0])  # rolled 90 deg


def test_a_peers_carried_copy_is_never_a_candidate(scene_mod: Any) -> None:
    """Robots a and b run one rubric: ``carton`` (a's tote) with ``any_of`` b's copy. Each is
    graded on its own copy, and a loose interchangeable object counts for both."""
    slot = {"object": "carton", "any_of": ["carton_b", "loose"]}
    assert scene_mod.placement_candidates(slot, {"carton_b"}, set()) == ["carton", "loose"]
    assert scene_mod.placement_candidates(slot, {"carton"}, set()) == ["carton_b", "loose"]


def test_without_any_of_a_placement_grades_its_object_as_ever(scene_mod: Any) -> None:
    """No pool: neither a peer's tote (an arm unloading another robot's tote) nor an object
    already in place at goal start changes what is graded."""
    assert scene_mod.placement_candidates({"object": "carton"}, {"carton"}, {"carton"}) == [
        "carton"
    ]


def test_an_object_scoring_at_goal_start_leaves_the_pool(scene_mod: Any) -> None:
    """An earlier goal's carton in this prompt's target or adjacent region is scoring; one
    elsewhere is not. A pool whose every object is scoring has nothing left to grade."""
    slot = {**_SLOT, "object": "c1", "any_of": ["c2", "c3"]}
    poses = {"c1": (_IN_ADJACENT, _LEVEL), "c2": (_IN_SLOT, _ON_SIDE), "c3": (_ELSEWHERE, _LEVEL)}
    ups = dict.fromkeys(poses, _UP)
    scoring = scene_mod.scoring_objects(slot, poses, ups, 20.0, _RUBRIC)
    assert scoring == {"c1", "c2"}
    assert scene_mod.placement_candidates(slot, set(), scoring) == ["c3"]
    assert scene_mod.placement_candidates(slot, set(), {"c1", "c2", "c3"}) == []


def test_a_name_in_two_placements_of_a_task_is_refused() -> None:
    """One object fills one placement: one orange must not count for two."""
    twice = [
        {"object": "cracker_box", "any_of": ["mustard_bottle"], "target": "shelf_1"},
        {"object": "mustard_bottle", "target": "shelf_2"},
    ]
    with pytest.raises(ValidationError, match="twice"):
        IsaacSimOptions.model_validate(_warehouse_options(_shelf_success(tasks={_PROMPT: twice})))


def test_an_any_of_object_a_region_is_relative_to_is_refused() -> None:
    """A pool object that is its own region's reference always sits in it."""
    spec = _shelf_success(
        regions={
            "on_box": {"min_xyz": [-0.1, -0.1, -0.1], "max_xyz": [0.1, 0.1, 0.1]}
            | {"relative_to": "mustard_bottle"},
        },
        tasks={
            _PROMPT: [{"object": "cracker_box", "any_of": ["mustard_bottle"], "target": "on_box"}]
        },
    )
    with pytest.raises(ValidationError, match=r"mustard_bottle.*relative_to itself"):
        IsaacSimOptions.model_validate(_warehouse_options(spec))


def _robot(scene_mod: Any, name: str, carries: tuple[str, ...], prims: dict[str, Any]) -> Any:
    """One robot's real scene grading ``_PROMPT`` on ``prims``, built without Isaac."""
    from tests.unit.fakes.fake_isaac_prim import FakeIsaacPrim

    assert all(isinstance(p, FakeIsaacPrim) for p in prims.values())

    class _Scene(scene_mod.IsaacManifestScene):  # type: ignore[misc]  # reason: module loaded at runtime
        sim_dt_per_tick_s = 1.0  # one grading tick = settle_s: a still object rests at once

    scene = object.__new__(_Scene)
    scene.name = name
    scene._peers = {name: scene}
    scene._objects = []
    scene._object_prims = prims
    scene._attachments = [
        scene_mod.LinkAttachment(
            prim="/World/environment/Tote",
            link="lift_carriage_link",
            xform_op=None,
            parent_from_world=np.eye(4),
            link_from_prim=np.eye(4),
            root_from_link=np.eye(4),
            carries=carries,
        )
    ]
    placement = {**_SLOT, "object": "carton", "any_of": [n for n in prims if n != "carton"]}
    scene._placement_by_prompt = {
        _PROMPT: {
            "placements": [placement],
            "grades": _RUBRIC,
            "settle_s": 1.0,
            "rest_speed_m_s": 0.02,
            "upright_tol_deg": 20.0,
        }
    }
    scene._rest_window = {}
    scene._grade_clock_s = 0.0
    scene._activate_placement_success(None)
    return scene


def _grade(scene: Any) -> str:
    scene._grade_placements()  # the first pose opens the rest window
    return str(scene._grade_placements())


def _prims(*names: str) -> dict[str, Any]:
    from tests.unit.fakes.fake_isaac_prim import FakeIsaacPrim

    return {n: FakeIsaacPrim(n) for n in names}


def test_a_peers_copy_in_the_slot_does_not_grade_this_robot(scene_mod: Any) -> None:
    """Two robots in one world: b places its copy; a's task stays ungraded, b's completes."""
    prims = _prims("carton", "carton_b")
    a = _robot(scene_mod, "a", ("carton",), prims)
    b = _robot(scene_mod, "b", ("carton_b",), prims)
    a._peers = b._peers = {"a": a, "b": b}
    assert a.set_task(_PROMPT)["graded"] and b.set_task(_PROMPT)["graded"]
    prims["carton_b"].pose = (_IN_SLOT, _LEVEL)
    assert _grade(a) == "fail"
    assert _grade(b) == "complete"


def test_a_retry_keeps_the_goal_start_snapshot(scene_mod: Any) -> None:
    """The first attempt left the carton on its side in the slot (partial); the same prompt
    dispatched again is a retry, so righting that carton completes the goal."""
    prims = _prims("carton", "carton_2")
    scene = _robot(scene_mod, "a", ("carton", "carton_2"), prims)
    scene.set_task(_PROMPT)
    prims["carton"].pose = (_IN_SLOT, _ON_SIDE)
    assert _grade(scene) == "partial"
    scene.set_task(_PROMPT)
    prims["carton"].pose = (_IN_SLOT, _LEVEL)
    assert _grade(scene) == "complete"


def test_a_goal_with_no_object_left_is_ungraded(scene_mod: Any) -> None:
    """Every pool object was already in place when this goal started: the reply says the
    prompt is ungraded and why, rather than grading it complete or fail."""
    prims = _prims("carton", "carton_2")
    scene = _robot(scene_mod, "a", ("carton", "carton_2"), prims)
    prims["carton"].pose = (_IN_SLOT, _LEVEL)
    prims["carton_2"].pose = (_IN_ADJACENT, _LEVEL)
    reply = scene.set_task(_PROMPT)
    assert reply["graded"] is False and "carton" in reply["ungraded"]
    assert scene._placement_success is None


def test_a_retry_of_an_ungraded_goal_stays_ungraded(scene_mod: Any) -> None:
    """Every pool object was in place when the goal started; one is taken out before the
    same prompt is dispatched again. The retry keeps the goal's snapshot: still ungraded."""
    prims = _prims("carton", "carton_2")
    scene = _robot(scene_mod, "a", ("carton", "carton_2"), prims)
    prims["carton"].pose = (_IN_SLOT, _LEVEL)
    prims["carton_2"].pose = (_IN_ADJACENT, _LEVEL)
    assert scene.set_task(_PROMPT)["graded"] is False
    prims["carton_2"].pose = (_ELSEWHERE, _LEVEL)
    assert scene.set_task(_PROMPT)["graded"] is False


def test_a_sim_run_rubric_snapshots_the_pool_at_its_first_tick(scene_mod: Any) -> None:
    """``sim run`` boots with its rubric and never calls ``set_task``: a pool object resting
    in the slot when the episode starts does not complete it; the one the robot places does."""
    prims = _prims("carton", "carton_2")
    scene = _robot(scene_mod, "a", ("carton", "carton_2"), prims)
    spec = scene._placement_by_prompt[_PROMPT]
    scene._placement_by_prompt = None
    scene._activate_placement_success(spec)
    prims["carton_2"].pose = (_IN_SLOT, _LEVEL)
    assert _grade(scene) == "fail"
    prims["carton"].pose = (_IN_SLOT + np.array([0.1, 0.0, 0.0]), _LEVEL)
    assert _grade(scene) == "complete"
