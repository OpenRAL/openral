"""The scene's success condition reaches the rSkill runner (2026-11-26, AMR aisle t22).

The sim graded the restock ``complete`` while the runner, judging by the tracker alone,
reported "no success condition judged" and the reasoner retried a finished task. The HAL
now hands each grade of the graded goal to its listeners (the HAL node publishes it on
``/openral/sim/placement_grade``); the runner's ``scene_grade_outcome`` turns it into the
goal's ``TaskOutcome``.
"""

from __future__ import annotations

from typing import Any

import pytest
from openral_core import TaskVerdict
from openral_hal.sim_attached import SimAttachedHAL


class _Env:
    def __init__(self, graded: bool = True, require_released: bool = False) -> None:
        self._graded = graded
        self._require_released = require_released

    def set_task(self, prompt: str) -> dict[str, Any]:
        if not self._graded:  # Isaac's reply for a goal with no candidate object left (#786)
            return {"graded": False, "grade_scores": {}, "ungraded": "no carton left"}
        return {
            "graded": True,
            "grade_scores": {"fail": 0.0, "partial": 0.5, "complete": 1.0},
            "require_released": self._require_released,
        }


def _hal(graded: bool = True, require_released: bool = False) -> SimAttachedHAL:
    hal = SimAttachedHAL.__new__(SimAttachedHAL)  # the grading state only, no env boot
    hal._env = _Env(graded, require_released)  # type: ignore[assignment]  # reason: set_task-only
    hal._step_count = 0
    hal._active_task = hal._placement_prompt = ""
    hal._placement_scores = None
    hal._placement_require_released = False
    hal._placement_grade_listeners = []
    hal._placement_grade = hal._placement_best = "fail"
    hal._set_task_failed = False
    hal.sim_time_ns = lambda: 0  # type: ignore[method-assign]
    return hal


def test_listeners_get_the_starting_grade_and_each_change() -> None:
    hal = _hal()
    seen: list[dict[str, object]] = []
    hal.add_placement_grade_listener(seen.append)
    hal.set_active_task("restock box x1 into lower slot 3")
    hal._observe_placement_grade("complete")
    hal._observe_placement_grade("complete")  # unchanged: no new grade
    assert [(g["grade"], g["score"]) for g in seen] == [("fail", 0.0), ("complete", 1.0)]
    assert {g["prompt"] for g in seen} == {"restock box x1 into lower slot 3"}


def test_a_grade_after_the_goal_ends_reaches_no_listener() -> None:
    """The rubric keeps grading after the goal ends (for its final log), but a late grade
    is no goal's: published, the next goal reusing the prompt would read it as its own."""
    hal = _hal()
    seen: list[dict[str, object]] = []
    hal.add_placement_grade_listener(seen.append)
    hal.set_active_task("p")
    hal.set_active_task("")
    hal._observe_placement_grade("complete")
    assert [g["grade"] for g in seen] == ["fail"]


@pytest.mark.parametrize("require_released", [False, True])
def test_each_grade_says_whether_it_already_means_released(require_released: bool) -> None:
    """Without the rubric's ``require_released`` a held object in the target grades placed:
    the runner waits for the release before ending the goal on such a grade."""
    hal = _hal(require_released=require_released)
    seen: list[dict[str, object]] = []
    hal.add_placement_grade_listener(seen.append)
    hal.set_active_task("p")
    hal._observe_placement_grade("complete")
    assert [g["require_released"] for g in seen] == [require_released, require_released]


def test_an_ungraded_goal_reaches_no_listener() -> None:
    """A goal the scene leaves ungraded (#786: no candidate object) has no scene outcome:
    no grade is published, so the runner never reports it as a failed scene grade."""
    hal = _hal(graded=False)
    seen: list[dict[str, object]] = []
    hal.add_placement_grade_listener(seen.append)
    hal.set_active_task("restock box x1 into lower slot 3")
    hal._observe_placement_grade("fail")
    assert seen == []


def test_a_raising_listener_never_breaks_the_step() -> None:
    hal = _hal()
    seen: list[dict[str, object]] = []

    def boom(_: dict[str, object]) -> None:
        raise RuntimeError("publisher gone")

    hal.add_placement_grade_listener(boom)
    hal.add_placement_grade_listener(seen.append)
    hal.set_active_task("p")
    hal._observe_placement_grade("partial")
    assert [g["grade"] for g in seen] == ["fail", "partial"]


@pytest.mark.parametrize(
    ("grade", "score", "verdict"),
    [
        ("complete", 1.0, TaskVerdict.SUCCEEDED),
        ("placed", 1.0, TaskVerdict.SUCCEEDED),  # a scene names its success grade freely
        ("partial", 0.5, TaskVerdict.PARTIAL),
        ("semi", 0.25, TaskVerdict.FAILED),  # lifted, never at the target: not placed
        ("fail", 0.0, TaskVerdict.FAILED),
    ],
)
def test_the_scene_grade_is_the_goal_outcome(
    grade: str, score: float, verdict: TaskVerdict
) -> None:
    runner = pytest.importorskip("openral_rskill_ros.rskill_runner_node")
    outcome = runner.scene_grade_outcome({"prompt": "p", "grade": grade, "score": score})
    assert outcome.verdict is verdict and outcome.source == "scene"
