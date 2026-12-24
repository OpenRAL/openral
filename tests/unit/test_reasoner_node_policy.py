"""Unit tests for the pure prompt-handling policy (``openral_reasoner.node_policy``).

Covers the two ``_on_prompt`` decisions that used to live inline in the ROS
callback (and diverged — the search-bound reset excluded only
``"spatial_memory"`` while the cascade spans six sources, so every
``detector`` re-prompt reset the locate-miss budget it had just charged):

1. ``CASCADE_PROMPT_SOURCES`` — the single source of truth for "this prompt is
   the reasoner's own cascade, reset nothing".
2. ``should_rebuild_mission`` — new-goal vs mid-mission-reply discrimination.
"""

from __future__ import annotations

import pytest
from openral_reasoner import MissionState
from openral_reasoner.mission import DEFAULT_MAX_ATTEMPTS, DEFAULT_MAX_TASK_DISPATCHES
from openral_reasoner.node_policy import (
    CASCADE_PROMPT_SOURCES,
    asks_completion_after_budget,
    forgets_conversation,
    is_operator_prompt,
    judged_prompt_is_task,
    prompt_correlation_id,
    reply_after_stop,
    should_rebuild_mission,
    task_step_without_verifier,
)

# ── reply_after_stop ────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("text", "want"),
    [
        ("continue", "continue"),
        ("Yes, continue the mission please!", "continue"),
        ("Carry on with your task.", "continue"),
        ("OK resume", "continue"),
        # Goals, but not marked as one.
        ("put everything down and go home", "unclear"),
        ("pick the red cube", "unclear"),
        ("there is no new goal", "unclear"),
        ("no new goal: wait", "unclear"),
        ("new goal", "unclear"),
        ("new goal: ", "unclear"),
        ("new goal: ?!", "unclear"),
        # Marked.
        ("new goal: put everything down", "new_goal"),
        ("New goal. Wave.", "new_goal"),
        ("  NEW GOAL - go home\n", "new_goal"),
        # Refusals, warnings, questions, stop words.
        ("don't move", "unclear"),
        ("wait, my hand is in there", "unclear"),
        ("not safe yet", "unclear"),
        ("what happened?", "unclear"),
        ("hold still", "unclear"),
        ("stop the robot", "unclear"),
        ("I'm still in the cell", "unclear"),
        ("do not continue", "unclear"),
        ("don\u2019t resume yet", "unclear"),
        ("shall we continue?", "unclear"),
        ("continue but slower", "unclear"),
        ("yes please", "unclear"),
        ("go", "unclear"),
        ("", "unclear"),
        ("?!", "unclear"),
        ("nicht bewegen, meine Hand steckt noch drin", "unclear"),
        ("weiter", "unclear"),
        ("no te muevas todav\u00eda", "unclear"),
        ("ne bouge pas", "unclear"),
        ("n\u00e3o se mexa", "unclear"),
        ("\u4e0d\u8981\u52a8", "unclear"),
        ("\u52d5\u304b\u306a\u3044\u3067", "unclear"),
        ("\u043d\u0435 \u0434\u0432\u0438\u0433\u0430\u0439\u0441\u044f", "unclear"),
        ("\u0644\u0627 \u062a\u062a\u062d\u0631\u0643", "unclear"),
    ],
)
def test_only_a_plain_go_on_or_a_marked_goal_ends_a_hold(text: str, want: str) -> None:
    assert reply_after_stop(text, "") == want
    assert reply_after_stop(text, '{"new_goal": true}') == "new_goal"


# ── CASCADE_PROMPT_SOURCES ──────────────────────────────────────────────────


@pytest.mark.parametrize(
    "source",
    sorted(CASCADE_PROMPT_SOURCES),
)
def test_every_cascade_source_is_recognised(source: str) -> None:
    """Every cascade frame_id — including detector/reward_monitor/mission — is
    classified as cascade (the pre-fix reset guard matched only ``spatial_memory``)."""
    assert source in CASCADE_PROMPT_SOURCES


@pytest.mark.parametrize("source", ["cli", "dashboard", "auto", "", "operator"])
def test_external_sources_are_not_cascade(source: str) -> None:
    assert source not in CASCADE_PROMPT_SOURCES


def test_detector_is_a_cascade_source_regression() -> None:
    """Regression for the locate-miss budget reset: a ``detector`` re-prompt is
    cascade, so the node must NOT reset ``_spatial_search`` on it — otherwise
    the miss budget can never exceed 1 and an undetectable object loops
    locate→miss→reset forever."""
    assert "detector" in CASCADE_PROMPT_SOURCES


# ── should_rebuild_mission ───────────────────────────────────────────────────


def _in_progress_mission() -> MissionState:
    mission = MissionState(["pick the bowl", "place the butter"])
    mission.record_attempt(rskill_id="openral/rskill-x")
    return mission


def test_external_prompt_with_no_mission_rebuilds() -> None:
    assert should_rebuild_mission("cli", "", None)


def test_external_prompt_with_empty_mission_rebuilds() -> None:
    assert should_rebuild_mission("cli", "", MissionState([]))


def test_external_prompt_with_finished_mission_rebuilds() -> None:
    mission = MissionState(["pick the bowl"])
    mission.complete_active("progress=0.91")
    assert mission.is_complete()
    assert should_rebuild_mission("dashboard", "", mission)


def test_resend_before_any_work_started_rebuilds() -> None:
    """An operator correcting/re-sending a goal before the robot begins must
    still replace the seed mission (the pre-work resend flow)."""
    mission = MissionState(["pick the bowl"])
    assert not mission.has_started()
    assert should_rebuild_mission("cli", "", mission)


def test_reply_mid_mission_keeps_the_queue() -> None:
    """An operator *reply* ("the red one") mid-mission must not clobber the
    in-flight task queue — the pre-fix behaviour replaced the whole mission
    with the reply text as a single task."""
    assert not should_rebuild_mission("cli", "", _in_progress_mission())


def test_explicit_new_goal_metadata_replaces_mid_mission() -> None:
    assert should_rebuild_mission("cli", '{"new_goal": true}', _in_progress_mission())


@pytest.mark.parametrize(
    "metadata",
    ['{"new_goal": false}', '{"new_goal": "yes"}', "not json", "[1,2]", ""],
)
def test_non_true_new_goal_metadata_does_not_replace(metadata: str) -> None:
    assert not should_rebuild_mission("cli", metadata, _in_progress_mission())


@pytest.mark.parametrize("source", sorted(CASCADE_PROMPT_SOURCES))
def test_cascade_prompts_never_rebuild(source: str) -> None:
    assert not should_rebuild_mission(source, '{"new_goal": true}', None)
    assert not should_rebuild_mission(source, "", _in_progress_mission())


# ── finished-but-unverified tasks (2026-11-11 Nav2 run) ──────────────────────


def test_prompt_after_an_unverified_success_starts_a_new_goal() -> None:
    """ "drive back to start" after a Nav2 drive that succeeded with no verifier is a
    new goal, not an aside the first task resumes after; a reply after a FAILED
    attempt still keeps the queue."""
    mission = MissionState(["drive to x=4,y=0 in map"])
    mission.record_attempt(rskill_id="openral/rskill-x")
    assert should_rebuild_mission("dashboard", "", mission, active_succeeded_unverified=True)
    assert not should_rebuild_mission("dashboard", "", mission, active_succeeded_unverified=False)
    # Cascade prompts never rebuild, whatever the task's state.
    assert not should_rebuild_mission("mission", "", mission, active_succeeded_unverified=True)


def test_an_unverified_success_never_drops_queued_tasks() -> None:
    """t1 succeeded unverified, t2 is queued: a prompt is an aside, not a new mission."""
    mission = _in_progress_mission()  # "pick the bowl" active, "place the butter" queued
    assert not should_rebuild_mission("dashboard", "", mission, active_succeeded_unverified=True)
    assert should_rebuild_mission("dashboard", '{"new_goal": true}', mission)


def test_a_task_completed_on_action_success_is_rebuilt_by_the_next_prompt() -> None:
    """Once ``completes_task_on_success`` completed the only task, the mission is
    finished, so the operator's next prompt replaces it."""
    mission = MissionState(["drive to x=4,y=0 in map"])
    mission.record_attempt(rskill_id="OpenRAL/rskill-nav2-mobile_base-navigate_to_pose")
    step = task_step_without_verifier(
        succeeded=True,
        completes_task_on_success=True,
        reward_available=False,
        attempts=1,
        failures=0,
    )
    assert step is not None and step[0] == "complete"
    mission.complete_active(step[1])
    assert mission.is_complete()
    assert should_rebuild_mission("dashboard", "", mission)


@pytest.mark.parametrize("reward_available", [False, True])
def test_opted_in_success_completes_with_or_without_a_reward_monitor(
    reward_available: bool,
) -> None:
    step = task_step_without_verifier(
        succeeded=True,
        completes_task_on_success=True,
        reward_available=reward_available,
        attempts=1,
        failures=0,
    )
    assert step is not None
    assert step[0] == "complete"
    assert "completes_task_on_success" in step[1]


def test_success_without_the_opt_in_is_not_completed() -> None:
    assert (
        task_step_without_verifier(
            succeeded=True,
            completes_task_on_success=False,
            reward_available=False,
            attempts=1,
            failures=0,
        )
        is None
    )


def test_attempt_cap_counts_failures_without_a_reward_monitor() -> None:
    """The per-task cap binds even when no reward gate runs, on failed attempts."""
    below = task_step_without_verifier(
        succeeded=False,
        completes_task_on_success=False,
        reward_available=False,
        attempts=DEFAULT_MAX_ATTEMPTS,
        failures=DEFAULT_MAX_ATTEMPTS - 1,
    )
    assert below is None
    at_cap = task_step_without_verifier(
        succeeded=False,
        completes_task_on_success=False,
        reward_available=False,
        attempts=DEFAULT_MAX_ATTEMPTS,
        failures=DEFAULT_MAX_ATTEMPTS,
    )
    assert at_cap is not None
    assert at_cap[0] == "abandon"
    assert f"{DEFAULT_MAX_ATTEMPTS} of {DEFAULT_MAX_ATTEMPTS} attempt(s) failed" in at_cap[1]


def test_successes_do_not_trip_the_attempt_cap_regression_562() -> None:
    """#562: three successful dispatches of a multi-skill task (no reward monitor)
    used to abandon it. A success nobody can judge is not a failed attempt."""
    assert (
        task_step_without_verifier(
            succeeded=True,
            completes_task_on_success=False,
            reward_available=False,
            attempts=DEFAULT_MAX_ATTEMPTS,
            failures=0,
        )
        is None
    )


@pytest.mark.parametrize(
    ("completes_task_on_success", "final_step", "reward_available"),
    [(False, True, False), (True, False, False), (True, False, True)],
)
def test_an_endlessly_succeeding_task_still_terminates(
    completes_task_on_success: bool, final_step: bool, reward_available: bool
) -> None:
    """The ladder stays bounded when every dispatch succeeds and none completes the
    task (unverifiable VLA successes, or a step skill re-sent forever)."""
    mission = MissionState(["pick the cup and put it in the bin"])
    for _ in range(10 * DEFAULT_MAX_TASK_DISPATCHES):
        mission.record_attempt(rskill_id="x")
        active = mission.active()
        assert active is not None
        step = task_step_without_verifier(
            succeeded=True,
            completes_task_on_success=completes_task_on_success,
            reward_available=reward_available,
            attempts=active.attempts,
            failures=active.failures,
            final_step=final_step,
        )
        if step is not None and step[0] == "abandon":
            mission.abandon_active(step[1])
            break
    assert mission.is_complete()
    assert mission.tasks[0].status == "abandoned"
    assert mission.tasks[0].attempts == DEFAULT_MAX_TASK_DISPATCHES


@pytest.mark.parametrize("reward_available", [False, True])
def test_a_step_success_completes_only_its_step_regression_562(reward_available: bool) -> None:
    """#562: a Nav2 success that is one step of a longer task does not complete it."""
    step = task_step_without_verifier(
        succeeded=True,
        completes_task_on_success=True,
        reward_available=reward_available,
        attempts=1,
        failures=0,
        final_step=False,
    )
    assert step is not None
    assert step[0] == "step"


def test_a_failed_opted_in_skill_settles_nothing() -> None:
    """An aborted Nav2 goal is neither a completed task nor a completed step."""
    assert (
        task_step_without_verifier(
            succeeded=False,
            completes_task_on_success=True,
            reward_available=False,
            attempts=1,
            failures=1,
        )
        is None
    )


def test_the_dispatch_bound_leaves_a_reward_gated_result_to_the_reward_gate() -> None:
    """With a reward monitor, a VLA result at the bound is still judged by the reward
    gate (its tier-1 complete wins); only a step, which no gate judges, is bounded here."""
    assert (
        task_step_without_verifier(
            succeeded=True,
            completes_task_on_success=False,
            reward_available=True,
            attempts=DEFAULT_MAX_TASK_DISPATCHES,
            failures=0,
        )
        is None
    )


def test_attempt_cap_is_left_to_the_reward_gate_when_one_is_available() -> None:
    assert (
        task_step_without_verifier(
            succeeded=False,
            completes_task_on_success=False,
            reward_available=True,
            attempts=DEFAULT_MAX_ATTEMPTS + 5,
            failures=0,
        )
        is None
    )


# ── prompt_correlation_id (#658) ─────────────────────────────────────────────


@pytest.mark.parametrize(
    ("metadata", "expected"),
    [
        ('{"correlation_id": "fleet-7:step-2", "source": "dashboard"}', "fleet-7:step-2"),
        ('{"correlation_id": "' + "a" * 128 + '"}', "a" * 128),
        ('{"correlation_id": "' + "a" * 129 + '"}', None),
        ('{"correlation_id": "has space"}', None),
        ('{"correlation_id": "--new-goal"}', None),
        ('{"correlation_id": "line\\nbreak"}', None),
        ('{"correlation_id": "ok\\n"}', None),  # fullmatch: no trailing newline
        ('{"correlation_id": ""}', None),
        ('{"correlation_id": 7}', None),
        ('{"source": "cli"}', None),
        ("[1]", None),
        ("not json", None),
        ("", None),
    ],
)
def test_prompt_correlation_id_takes_only_a_well_formed_id(
    metadata: str, expected: str | None
) -> None:
    assert prompt_correlation_id(metadata) == expected


def test_a_mission_keeps_its_correlation_id_through_summary_and_resume() -> None:
    mission = MissionState.from_prompt("pick the bowl", correlation_id="c-1")
    assert mission.to_summary()["correlation_id"] == "c-1"
    assert MissionState.from_state_dict(mission.to_state_dict()).correlation_id == "c-1"
    # A mission saved before the id existed, or started with none, has none.
    assert MissionState.from_state_dict({"goal": "x", "tasks": []}).correlation_id is None
    assert MissionState.from_prompt("pick").to_summary()["correlation_id"] is None


# ── is_operator_prompt (#660) ────────────────────────────────────────────────


@pytest.mark.parametrize("source", ["cli", "dashboard", "voice", ""])
def test_a_persons_prompt_answers_the_reasoners_question(source: str) -> None:
    assert is_operator_prompt(source)


@pytest.mark.parametrize("source", [*sorted(CASCADE_PROMPT_SOURCES), "auto"])
def test_the_reasoners_own_cascade_does_not_answer_its_question(source: str) -> None:
    assert not is_operator_prompt(source)


# ── forgets_conversation (#661) ──────────────────────────────────────────────


@pytest.mark.parametrize(
    ("asked", "metadata", "expected"),
    [
        (False, "", True),  # a new goal after the old one
        (True, "", False),  # the reply to the robot's question
        (True, '{"new_goal": true}', True),  # the operator says it is a new goal
        (True, '{"new_goal": "yes"}', False),
        (True, "not json", False),
    ],
)
def test_a_new_goal_forgets_the_old_conversation_but_a_reply_keeps_it(
    asked: bool, metadata: str, expected: bool
) -> None:
    previous = MissionState(["pick the block"])
    assert forgets_conversation(previous=previous, asked=asked, metadata_json=metadata) is expected


def test_the_first_goal_has_no_conversation_to_forget() -> None:
    for previous in (None, MissionState([])):
        assert not forgets_conversation(previous=previous, asked=False, metadata_json="")


def test_a_reply_to_the_reasoners_question_keeps_an_unstarted_mission() -> None:
    """#661: "use the sponge" answered "which item?" and must not replace "wipe the table"."""
    fresh = MissionState(["wipe the table"])
    assert should_rebuild_mission("dashboard", "", fresh)  # no question: a resend wins
    assert not should_rebuild_mission("dashboard", "", fresh, answers_question=True)
    assert should_rebuild_mission("dashboard", '{"new_goal": true}', fresh, answers_question=True)
    done = MissionState(["wipe the table"])
    done.complete_active("ok")
    assert should_rebuild_mission("dashboard", "", done, answers_question=True)  # finished
    assert not should_rebuild_mission("detector", "", None, answers_question=True)  # cascade


def test_a_judged_success_completes_the_task_without_a_reward_monitor() -> None:
    """t25 (2026-11-26, AMR aisle): the scene graded the restock complete and the runner
    reported it, but with no reward monitor and no ``completes_task_on_success`` the task
    stayed active. A judged success on the final step completes it; on a step, it does not."""
    kw = {"succeeded": True, "completes_task_on_success": False, "reward_available": False}
    done = task_step_without_verifier(**kw, attempts=1, failures=0, judged_success=True)
    assert done is not None and done[0] == "complete"
    step = task_step_without_verifier(
        **kw, attempts=1, failures=0, judged_success=True, final_step=False
    )
    assert step is None
    assert task_step_without_verifier(**kw, attempts=1, failures=0) is None


def test_a_judged_success_is_the_tasks_only_when_its_prompt_is_the_task() -> None:
    """A sub-step's judged success (one box of a three-box restock) never closes the task."""
    assert judged_prompt_is_task("Restock the three  boxes", "restock the three boxes")
    assert not judged_prompt_is_task("restock box x1 into lower slot 3", "restock the three boxes")
    assert not judged_prompt_is_task("", "restock the three boxes")


def test_only_an_unjudged_unverified_final_goal_asks_after_its_budget() -> None:
    kw = {"budget_ended": True, "judged": False, "reward_available": False, "final_step": True}
    assert asks_completion_after_budget(**kw)
    for flip in ("budget_ended", "final_step"):
        assert not asks_completion_after_budget(**{**kw, flip: False})
    for flip in ("judged", "reward_available"):
        assert not asks_completion_after_budget(**{**kw, flip: True})


@pytest.mark.parametrize("text", ["continue", "Yes, carry on please."])
def test_a_plain_go_on_never_starts_or_replaces_a_mission(text: str) -> None:
    """It arrived twice, or after somebody else had answered."""
    done = MissionState(["wave"])
    done.complete_active("ok")
    for mission in (None, MissionState([]), MissionState(["wave"]), done, _in_progress_mission()):
        for succeeded in (False, True):
            assert not should_rebuild_mission(
                "dashboard", "", mission, text=text, active_succeeded_unverified=succeeded
            )
        assert should_rebuild_mission("dashboard", '{"new_goal": true}', mission, text=text)
    assert should_rebuild_mission("dashboard", "", None, text="continue the row of cubes")
