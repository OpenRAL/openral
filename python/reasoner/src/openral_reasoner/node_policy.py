"""Pure prompt-handling policy for the reasoner node (no rclpy).

``openral_reasoner_ros.reasoner_node._on_prompt`` decides, per inbound
``PromptStamped``, whether the prompt is a *new operator goal* (rebuild
the mission queue, reset the search bounds and call streak) or a
*cascade response* the reasoner's own tools produced (feed it to the
next tick, keep every bound accumulating). The cascade spans six
sources (``CASCADE_PROMPT_SOURCES``). This module makes the policy
pure, single-sourced, and unit-testable without a ROS install.
"""

from __future__ import annotations

import json
import re
from typing import Literal

from openral_core.robot_ui import CORRELATION_ID_PATTERN

from openral_reasoner.mission import (
    DEFAULT_MAX_ATTEMPTS,
    DEFAULT_MAX_TASK_DISPATCHES,
    MissionState,
)

__all__ = [
    "CASCADE_PROMPT_SOURCES",
    "OPERATOR_PROMPT_TOPIC",
    "asks_completion_after_budget",
    "forgets_conversation",
    "is_operator_prompt",
    "is_plain_go_on",
    "is_startup_prompt",
    "judged_prompt_is_task",
    "mark_new_goal",
    "prompt_correlation_id",
    "reply_after_stop",
    "should_rebuild_mission",
    "task_step_without_verifier",
    "typed_new_goal",
]

# Prompt frame_ids the reasoner re-publishes onto /openral/prompt for its OWN
# cascade (advisory query responses + spatial-memory re-prompts + mission
# invites). These are not new operator goals: they must not (re)build the
# mission queue, must not reset the active-search bounds, and must not reset
# the retry-cap call streak. Self-emits (frame_id == the node name) are
# dropped before this policy runs.
CASCADE_PROMPT_SOURCES: frozenset[str] = frozenset(
    {"spatial_memory", "detector", "scene_vlm", "reward_monitor", "memory", "mission"}
)


# Where the reasoner speaks to its operator (``EmitPromptTool``, the hand-off). Its other
# prompt topic, the router's ``/openral/prompt_in/auto``, is the machine cascade.
OPERATOR_PROMPT_TOPIC = "/openral/prompt"


def is_operator_prompt(source: str) -> bool:
    """Whether a prompt from ``source`` is a person's, or their program's.

    Such a prompt answers whatever the reasoner last said to its operator.
    Not the reasoner's own query results (``CASCADE_PROMPT_SOURCES``) and not the machine
    cascade (``auto``). An unnamed source counts: it came from outside.

    Example:
        >>> is_operator_prompt("dashboard"), is_operator_prompt("cli"), is_operator_prompt("")
        (True, True, True)
        >>> is_operator_prompt("detector"), is_operator_prompt("auto")
        (False, False)
    """
    return source not in CASCADE_PROMPT_SOURCES and source != "auto"


def is_startup_prompt(metadata_json: str) -> bool:
    """Whether a prompt is the one ``openral deploy --initial-task`` was started with.

    The prompt router marks it. Its words are an operator's, but nobody need be there when
    it is sent: a supervisor relaunches the same command line.

    Example:
        >>> is_startup_prompt('{"source": "cli", "startup": true}'), is_startup_prompt("")
        (True, False)
    """
    return _marked(metadata_json, "startup")


CORRELATION_ID_RE = re.compile(CORRELATION_ID_PATTERN)


def prompt_correlation_id(metadata_json: str) -> str | None:
    """The caller's correlation id in a prompt's ``metadata_json``, or ``None``.

    A program that sends a prompt (``openral prompt --correlation-id``, the dashboard
    ``prompt`` action) names it with an id; the mission that prompt starts carries the
    id (``MissionState.correlation_id``), so the program can tell its mission from an
    earlier one with the same text. Only a well-formed id counts (``CORRELATION_ID_RE``):
    it is echoed into telemetry and the dashboard.

    Example:
        >>> prompt_correlation_id('{"correlation_id": "fleet-7:step-2"}')
        'fleet-7:step-2'
        >>> prompt_correlation_id('{"correlation_id": "has space"}') is None
        True
        >>> prompt_correlation_id("") is None
        True
    """
    if not metadata_json:
        return None
    try:
        parsed = json.loads(metadata_json)
    except json.JSONDecodeError:
        return None
    value = parsed.get("correlation_id") if isinstance(parsed, dict) else None
    return value if isinstance(value, str) and CORRELATION_ID_RE.fullmatch(value) else None


# The whole reply, not a part of it: "don't continue" and "continue with the red one" are not
# a plain go-on. ponytail: English only; any other word for it is asked about again.
_CONTINUE_RE = re.compile(
    r"(?:(?:yes|ok|okay|please|now) )*"
    r"(?:continue|resume|proceed|carry on|go on|keep going)"
    r"(?: (?:with )?(?:the|your) (?:mission|task))?"
    r"(?: (?:please|now))*"
)
# "New goal: wave". The words must open the text and a mark must follow them: "is there a new
# goal?" and "new goals are fine" are not one.
_NEW_GOAL_RE = re.compile(r"\s*new goal\s*[:,.;\u2013\u2014-]\s*(?=.*\w)(.*\S)", re.I | re.S)


def mark_new_goal(metadata_json: str) -> str:
    """A prompt's ``metadata_json`` with ``"new_goal": true`` in it, the rest kept.

    Example:
        >>> mark_new_goal('{"source": "cli"}'), mark_new_goal("")
        ('{"new_goal": true, "source": "cli"}', '{"new_goal": true}')
    """
    try:
        parsed = json.loads(metadata_json)
    except json.JSONDecodeError:
        parsed = None
    kept = parsed if isinstance(parsed, dict) else {}
    return json.dumps({**kept, "new_goal": True}, sort_keys=True)


def typed_new_goal(text: str) -> str | None:
    """The goal in a text that opens with "new goal:", or ``None``.

    The typed or spoken form of the ``new_goal`` mark, for a person at a text box that has no
    such button.

    Example:
        >>> typed_new_goal("New goal: put the cup down"), typed_new_goal("new goal, wave")
        ('put the cup down', 'wave')
        >>> typed_new_goal("no new goal: wait"), typed_new_goal("new goal:"), typed_new_goal("wave")
        (None, None, None)
    """
    match = _NEW_GOAL_RE.fullmatch(text.rstrip())
    return match.group(1) if match else None


def is_plain_go_on(text: str, metadata_json: str) -> bool:
    """Whether a prompt says "continue" (or "carry on", "resume", ...) and nothing more.

    It is about a mission the robot has, never a task of its own. Marked ``new_goal`` it is
    a goal like any other text.

    Example:
        >>> is_plain_go_on("Continue, please.", ""), is_plain_go_on("continue with the red one", "")
        (True, False)
        >>> is_plain_go_on("continue", '{"new_goal": true}')
        False
    """
    if _marks_new_goal(metadata_json):
        return False
    return _CONTINUE_RE.fullmatch(" ".join(re.findall(r"\w+", text.casefold()))) is not None


def reply_after_stop(text: str, metadata_json: str) -> Literal["continue", "new_goal", "unclear"]:
    """What an operator's prompt says to a robot that waits for its operator after a stop.

    ``new_goal`` only when marked so (``new_goal`` in the metadata, or ``typed_new_goal``);
    ``continue`` only when that is all it says. Every other text is ``unclear`` and moves
    nothing: no list of words tells a warning ("my hand is in there") from a goal.

    Example:
        >>> reply_after_stop("Continue, please.", ""), reply_after_stop("carry on", "")
        ('continue', 'continue')
        >>> reply_after_stop("don't move", ""), reply_after_stop("go home", "")
        ('unclear', 'unclear')
        >>> (
        ...     reply_after_stop("go home", '{"new_goal": true}'),
        ...     reply_after_stop("New goal: wave", ""),
        ... )
        ('new_goal', 'new_goal')
    """
    if _marks_new_goal(metadata_json) or typed_new_goal(text) is not None:
        return "new_goal"
    return "continue" if is_plain_go_on(text, metadata_json) else "unclear"


def forgets_conversation(*, previous: MissionState | None, asked: bool, metadata_json: str) -> bool:
    """Whether a prompt that starts a new mission also drops the old goal's conversation.

    Called only once ``should_rebuild_mission`` said yes (#661). Yes when there was a
    previous goal, unless the reasoner had asked its operator something and this prompt
    is not marked ``new_goal``: a mission that has not started is replaced by any prompt,
    and a reply to "which block?" means nothing without the question.

    Example:
        >>> m = MissionState(["pick the block"])
        >>> forgets_conversation(previous=m, asked=False, metadata_json="")
        True
        >>> forgets_conversation(previous=m, asked=True, metadata_json="")  # the reply
        False
        >>> forgets_conversation(previous=m, asked=True, metadata_json='{"new_goal": true}')
        True
        >>> forgets_conversation(previous=None, asked=False, metadata_json="")
        False
    """
    if previous is None or previous.is_empty():
        return False
    return not asked or _marks_new_goal(metadata_json)


def should_rebuild_mission(
    source: str,
    metadata_json: str,
    mission: MissionState | None,
    *,
    text: str = "",
    active_succeeded_unverified: bool = False,
    answers_question: bool = False,
) -> bool:
    """Whether an inbound prompt replaces the mission queue.

    A cascade prompt never does. A genuine external prompt does when no
    mission is *in progress*: none set, empty, finished (every task
    terminal), or **not yet started** (no attempt made, nothing terminal —
    the operator re-sending / correcting a goal before the robot begins is
    the normal flow and must keep working). While a mission is genuinely in
    progress, an external prompt only replaces it when its ``metadata_json``
    carries a top-level ``"new_goal": true`` (stamped by the CLI / dashboard
    when the human explicitly starts over): an operator *reply* to a
    reasoner question ("the red one") must not silently discard the
    in-flight task queue — it reaches the LLM through the PROMPTS section
    instead. Exception: ``active_succeeded_unverified`` (the active task's
    last dispatch succeeded and no reward monitor can judge it) with no task
    queued after it — the mission is as done as the reasoner can know, so the
    operator's next prompt is a new goal, not an aside the finished task resumes
    after. Queued tasks are never dropped this way, and the node clears the flag
    once the reasoner prompts the operator, so a reply to its question stays a
    reply. ``answers_question``: the reasoner had asked its operator something
    (``ContextRenderer.awaiting_operator``); then a prompt without ``new_goal`` is
    the answer and keeps an unfinished mission, started or not ("use the sponge"
    must not replace "wipe the table", #661). ``text``: a plain go-on (``is_plain_go_on``)
    never starts or replaces a mission, so a "continue" that arrives twice or late does not
    become one.

    Example:
        >>> should_rebuild_mission("cli", "", None)
        True
        >>> m = MissionState(["pick the bowl", "place it"])
        >>> should_rebuild_mission("cli", "", m)  # not started yet: resend wins
        True
        >>> should_rebuild_mission("cli", "", m, answers_question=True)  # but not a reply
        False
        >>> should_rebuild_mission("cli", "", m, text="continue")  # nor a go-on
        False
        >>> m.record_attempt(rskill_id="x")
        >>> should_rebuild_mission("cli", "", m)  # reply mid-mission: keep queue
        False
        >>> should_rebuild_mission("cli", '{"new_goal": true}', m)
        True
        >>> should_rebuild_mission("cli", "", m, active_succeeded_unverified=True)  # queued
        False
        >>> _ = m.abandon_active("x")
        >>> _ = m.abandon_active("x")
        >>> should_rebuild_mission("cli", "", m)  # mission finished: next goal
        True
        >>> should_rebuild_mission("detector", "", None)  # cascade: never
        False
    """
    if source in CASCADE_PROMPT_SOURCES or is_plain_go_on(text, metadata_json):
        return False
    if mission is None or mission.is_empty() or mission.is_complete():
        return True
    if answers_question:
        return _marks_new_goal(metadata_json)
    if not mission.has_started():
        return True
    if active_succeeded_unverified and not any(t.status == "pending" for t in mission.tasks):
        return True
    return _marks_new_goal(metadata_json)


def _marks_new_goal(metadata_json: str) -> bool:
    """Whether a prompt's metadata carries a top-level ``"new_goal": true``."""
    return _marked(metadata_json, "new_goal")


def _marked(metadata_json: str, key: str) -> bool:
    """Whether a prompt's metadata carries a top-level ``"<key>": true``."""
    if not metadata_json:
        return False
    try:
        parsed = json.loads(metadata_json)
    except json.JSONDecodeError:
        return False
    return isinstance(parsed, dict) and parsed.get(key) is True


def judged_prompt_is_task(prompt: str, task_text: str) -> bool:
    """Whether a goal's ``prompt`` is the mission task's own text (case and spacing aside).

    A judged success (the scene's grade, a declared ``SuccessCondition``) judges the goal's
    prompt. It completes the task only when that prompt IS the task: a sub-step's success
    (one box of a several-box restock) never closes the task.

    Example:
        >>> judged_prompt_is_task(
        ...     "Restock box x1  into lower slot 3", "restock box x1 into lower slot 3"
        ... )
        True
        >>> judged_prompt_is_task("restock box x1 into lower slot 3", "restock the three boxes")
        False
        >>> judged_prompt_is_task("", "restock the three boxes")
        False
    """
    norm = " ".join(prompt.split()).casefold()
    return bool(norm) and norm == " ".join(task_text.split()).casefold()


def asks_completion_after_budget(
    *,
    budget_ended: bool,
    judged: bool,
    reward_available: bool,
    final_step: bool,
) -> bool:
    """Whether a returning goal asks the reasoner's model if the task is done.

    A goal that ran out its budget with nothing to judge it (no scene grade, no declared
    ``SuccessCondition``: ``judged`` False) and no reward monitor to verify the task leaves
    the task's state unknown, so the model is asked once, on the camera frame, whether it
    was completed: yes completes the task, anything else retries it. A judged run, or one a
    reward monitor verifies, is decided elsewhere; a sub-step (``final_step`` False) is not
    the task.

    Example:
        >>> asks_completion_after_budget(
        ...     budget_ended=True, judged=False, reward_available=False, final_step=True
        ... )
        True
        >>> asks_completion_after_budget(
        ...     budget_ended=True, judged=True, reward_available=False, final_step=True
        ... )
        False
    """
    return budget_ended and not judged and not reward_available and final_step


def task_step_without_verifier(
    *,
    succeeded: bool,
    completes_task_on_success: bool,
    reward_available: bool,
    attempts: int,
    failures: int,
    final_step: bool = True,
    judged_success: bool = False,
    max_attempts: int = DEFAULT_MAX_ATTEMPTS,
    max_dispatches: int = DEFAULT_MAX_TASK_DISPATCHES,
) -> tuple[Literal["complete", "step", "abandon"], str] | None:
    """Settle the active task after a dispatch returns, where no reward verdict decides it.

    * ``complete`` — the run's task outcome is a judged success (``judged_success``: the
      scene's own success condition, or a declared ``SuccessCondition``) on the task's
      ``final_step``; or the skill succeeded, its manifest opts in
      (``RosIntegration.completes_task_on_success``) and the goal was the task's
      ``final_step``: the action's own success is the task's success, reward
      monitor or not.
    * ``abandon`` — the task used ``max_dispatches`` dispatches of any outcome
      while no reward gate will judge this result (no reward monitor, or a step):
      the hard bound, so a task that keeps succeeding but never completes still
      terminates; or no reward monitor is available and ``failures`` reached
      ``max_attempts``. A success nobody can judge is not a failure, so a
      multi-skill task whose steps all succeed is not abandoned by the attempt
      cap (#562). The node's abandon path offers subdivision first, then hands off.
    * ``step`` — an opted-in skill succeeded as one step of a longer task
      (``final_step=False``): the step is done, the task stays active and no
      reward verdict is asked of a half-done task.
    * ``None`` — the reward gate (when available) or the LLM decides.

    Example:
        >>> task_step_without_verifier(
        ...     succeeded=True,
        ...     completes_task_on_success=True,
        ...     reward_available=True,
        ...     attempts=1,
        ...     failures=0,
        ... )[0]
        'complete'
        >>> task_step_without_verifier(
        ...     succeeded=True,
        ...     completes_task_on_success=True,
        ...     reward_available=False,
        ...     attempts=1,
        ...     failures=0,
        ...     final_step=False,
        ... )[0]
        'step'
        >>> task_step_without_verifier(  # three successes: not three failures
        ...     succeeded=True,
        ...     completes_task_on_success=False,
        ...     reward_available=False,
        ...     attempts=3,
        ...     failures=0,
        ... ) is None
        True
        >>> task_step_without_verifier(
        ...     succeeded=False,
        ...     completes_task_on_success=False,
        ...     reward_available=False,
        ...     attempts=3,
        ...     failures=3,
        ... )[0]
        'abandon'
        >>> task_step_without_verifier(
        ...     succeeded=True,
        ...     completes_task_on_success=False,
        ...     reward_available=False,
        ...     attempts=10,
        ...     failures=0,
        ... )[0]
        'abandon'
    """
    if succeeded and judged_success and final_step:
        return "complete", "the run's success condition judged the task done"
    if succeeded and completes_task_on_success and final_step:
        return "complete", "the skill's own success completes the task (completes_task_on_success)"
    is_step = succeeded and completes_task_on_success
    # With a reward monitor, any other result goes to the reward gate, whose own cap binds.
    if (is_step or not reward_available) and attempts >= max_dispatches:
        return "abandon", (
            f"not complete after {attempts} dispatch(es), the per-task bound ({failures} failed)"
        )
    if not reward_available and failures >= max_attempts:
        return "abandon", (
            f"{failures} of {attempts} attempt(s) failed; no reward monitor can judge the task"
        )
    if is_step:
        return "step", (
            "the skill's own success completes only this step (final_step=false); "
            "the task stays active"
        )
    return None
