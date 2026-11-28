"""Live ROS test: a wrapped action's own success settles the reasoner's mission task.

Reproduces the 2026-11-11 OpenAMRobot run (Isaac, claude-sonnet-5-5): "drive to x=4,y=0
in map" dispatched the Nav2 ``navigate_to_pose`` rSkill, Nav2 SUCCEEDED at x=3.79 (inside
its 0.25 m goal tolerance), and the reasoner, seeing only ``trace=…`` and with no reward
monitor to complete the task, re-issued the goal twice and never marked the task done; a
second prompt ran as an aside after which the first task resumed. Covers:

1. The success's ``ExecuteRskill.Result.outcome_summary`` reaches the ``## EXECUTION`` line,
   and the Nav2 skill's ``completes_task_on_success`` completes the task.
2. With no reward monitor, the per-task attempt cap counts *failed* attempts (after its one
   subdivision offer it abandons); successes do not trip it, and the hard dispatch bound
   still terminates a task that keeps succeeding without ever completing (#562).
3. A success nobody can verify lets the next operator prompt replace the mission.
4. A Nav2 success that is one step of a longer task (``final_step=False``) completes only
   its step (#562).
5. With a reward monitor, the reward gate's 3-attempt ladder counts only the dispatches it
   judges not done: approach steps it never judges do not spend it, and a task fed
   successes forever still terminates. The mission summary the dashboard reads carries
   that failure count next to the dispatch count.

Real reasoner node, real ``openral_msgs`` result types, the real in-tree Nav2 / VLA
manifests and ``panda_mobile`` robot manifest (CLAUDE.md §1.11); the only double is the
scripted LLM client ``on_configure`` needs. A reward verdict is the real
``QueryTaskProgress.Response`` handed to the node's real response callback, as an action
result is handed to ``_on_execute_rskill_result``. Gated on ``OPENRAL_TEST_ROS_LIVE=1``
(``scripts/ros_live_tests.sh``); locally, after ``just ros2-build && source
install/setup.bash``, run ``just test-ros-live -k action_completes``.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from openral_core import ExecuteRskillTool
    from openral_reasoner.mission import MissionState

import pytest

_LIVE_ROS = bool(os.getenv("OPENRAL_TEST_ROS_LIVE"))

pytestmark = pytest.mark.skipif(
    not _LIVE_ROS,
    reason="live rclpy test — set OPENRAL_TEST_ROS_LIVE=1 and source install/setup.bash first.",
)

_REPO = Path(__file__).resolve().parents[2]
_NAV = "OpenRAL/rskill-nav2-mobile_base-navigate_to_pose"


def _reasoner(describe_answer: str = "no") -> Any:  # reason: ReasonerNode needs ROS sourced
    from openral_core import RobotDescription, RSkillManifest, WaitTool
    from openral_reasoner import build_tool_palette
    from openral_reasoner_ros import ReasonerNode

    from tests.integration.fakes.fake_llm import FakeToolUseClient

    robot = RobotDescription.from_yaml(str(_REPO / "robots" / "panda_mobile" / "robot.yaml"))
    manifests = [
        RSkillManifest.from_yaml(str(p)) for p in (_REPO / "rskills").glob("*/rskill.yaml")
    ]
    palette = build_tool_palette(installed_skills=manifests, robot_capabilities=robot.capabilities)
    node = ReasonerNode(
        client=FakeToolUseClient(
            responses=[WaitTool() for _ in range(64)], describe_answer=describe_answer
        ),
        palette=palette,
        tick_hz=0.2,
    )
    node.trigger_configure()
    node.trigger_activate()
    assert not node._task_progress_available, "fixture drift: no reward monitor here"
    return node


def test_nav2_success_reports_its_outcome_and_completes_the_task() -> None:
    rclpy = pytest.importorskip("rclpy")
    from openral_core import ExecuteRskillTool
    from openral_msgs.action import ExecuteRskill
    from openral_reasoner.mission import MissionState
    from rclpy.task import Future

    summary = (
        "wrapped result-only action completed: status=STATUS_SUCCEEDED result{error_code=0} "
        "goal{pose.header.frame_id=map pose.pose.position.x=4 pose.pose.position.y=0}"
    )
    rclpy.init()
    try:
        reasoner = _reasoner()
        mission = MissionState.from_prompt("drive to x=4,y=0 in map")
        reasoner._renderer.set_mission(mission)
        mission.record_attempt(rskill_id=_NAV)
        reasoner._active_dispatch_generation = 7
        wrapped = ExecuteRskill.Impl.GetResultService.Response()
        wrapped.status = 4  # STATUS_SUCCEEDED
        wrapped.result.success = True
        wrapped.result.trace_id = "1a2b3c4d5e6f"
        wrapped.result.outcome_summary = summary
        future = Future()
        future.set_result(wrapped)
        reasoner._on_execute_rskill_result(
            ExecuteRskillTool(rskill_id=_NAV), 7, b"\x00" * 16, future, None
        )
        assert reasoner._renderer.executions[-1].summary == f"{summary} trace=1a2b3c4d"
        assert mission.is_complete(), "Nav2 success must complete the task"
        assert mission.tasks[0].status == "done"
    finally:
        rclpy.try_shutdown()


def _settle(
    reasoner: Any,  # reason: ReasonerNode imports only with ROS sourced
    call: ExecuteRskillTool,
    *,
    succeeded: bool,
) -> None:
    mission = reasoner._renderer.mission
    mission.record_attempt(rskill_id=call.rskill_id)
    reasoner._maybe_verify_active_mission_task(call, traceparent=None, succeeded=succeeded)


def _status(mission: MissionState) -> str:
    # Read through the summary: mypy keeps the attribute narrowed to "active".
    summary = mission.to_summary()["tasks"]
    assert isinstance(summary, list)
    return str(summary[0]["status"])


def test_attempt_cap_abandons_a_task_no_reward_monitor_can_verify() -> None:
    rclpy = pytest.importorskip("rclpy")
    from openral_core import ExecuteRskillTool
    from openral_reasoner.mission import DEFAULT_MAX_ATTEMPTS, MissionState

    rclpy.init()
    try:
        reasoner = _reasoner()
        vla = next(s.rskill_id for s in reasoner._palette.skills if s.rskill_id != _NAV)
        call = ExecuteRskillTool(rskill_id=vla)
        mission = MissionState.from_prompt("pick up the cube")
        reasoner._renderer.set_mission(mission)
        for _ in range(DEFAULT_MAX_ATTEMPTS - 1):
            _settle(reasoner, call, succeeded=False)
            assert mission.tasks[0].status == "active", "below the cap the LLM decides"
        _settle(reasoner, call, succeeded=False)
        # At the cap: one subdivision offer first (the existing abandon path) ...
        assert mission.tasks[0].task_id in reasoner._subdivide_offered
        assert mission.tasks[0].status == "active"
        # ... then the next failed attempt abandons it.
        _settle(reasoner, call, succeeded=False)
        assert _status(mission) == "abandoned"
        assert mission.is_complete()
    finally:
        rclpy.try_shutdown()


def test_successful_steps_do_not_abandon_a_multi_skill_task_regression_562() -> None:
    """#562: with no reward monitor, three successful dispatches (pick, carry, place)
    used to hit the attempt cap: subdivision offer, then abandonment of a task whose
    every step had worked. The task now stays active for the LLM."""
    rclpy = pytest.importorskip("rclpy")
    from openral_core import ExecuteRskillTool
    from openral_reasoner.mission import DEFAULT_MAX_ATTEMPTS, MissionState

    rclpy.init()
    try:
        reasoner = _reasoner()
        vla = next(s.rskill_id for s in reasoner._palette.skills if s.rskill_id != _NAV)
        call = ExecuteRskillTool(rskill_id=vla)
        mission = MissionState.from_prompt("pick up the cube and put it in the bin")
        reasoner._renderer.set_mission(mission)
        for _ in range(DEFAULT_MAX_ATTEMPTS + 1):
            _settle(reasoner, call, succeeded=True)
        assert reasoner._subdivide_offered == set(), "a success is not a failed attempt"
        assert _status(mission) == "active"
        assert reasoner._unverified_success is not None, "the operator's next prompt is a goal"
    finally:
        rclpy.try_shutdown()


def test_a_task_that_keeps_succeeding_still_terminates_regression_562() -> None:
    """The ladder stays bounded: successes nobody can judge, sent forever, end in the
    abandon path at ``DEFAULT_MAX_TASK_DISPATCHES`` (one subdivision offer first)."""
    rclpy = pytest.importorskip("rclpy")
    from openral_core import ExecuteRskillTool
    from openral_reasoner.mission import DEFAULT_MAX_TASK_DISPATCHES, MissionState

    rclpy.init()
    try:
        reasoner = _reasoner()
        vla = next(s.rskill_id for s in reasoner._palette.skills if s.rskill_id != _NAV)
        call = ExecuteRskillTool(rskill_id=vla)
        mission = MissionState.from_prompt("pick up the cube and put it in the bin")
        reasoner._renderer.set_mission(mission)
        dispatches = 0
        while not mission.is_complete():
            assert dispatches < 4 * DEFAULT_MAX_TASK_DISPATCHES, "unbounded success loop"
            _settle(reasoner, call, succeeded=True)
            dispatches += 1
            if dispatches < DEFAULT_MAX_TASK_DISPATCHES:
                assert reasoner._subdivide_offered == set()
        assert dispatches == DEFAULT_MAX_TASK_DISPATCHES + 1  # bound → offer, then abandon
        assert _status(mission) == "abandoned"
    finally:
        rclpy.try_shutdown()


def test_the_dispatch_bound_holds_when_the_reward_monitor_is_off_the_graph() -> None:
    """A configured reward monitor whose service never comes up gives no verdict; the
    dispatch bound still ends the task instead of leaving it active forever."""
    rclpy = pytest.importorskip("rclpy")
    from openral_core import ExecuteRskillTool
    from openral_reasoner.mission import DEFAULT_MAX_TASK_DISPATCHES, MissionState

    rclpy.init()
    try:
        reasoner = _reasoner()
        reasoner._task_progress_available = True  # configured, but nothing serves it
        vla = next(s.rskill_id for s in reasoner._palette.skills if s.rskill_id != _NAV)
        call = ExecuteRskillTool(rskill_id=vla)
        mission = MissionState.from_prompt("pick up the cube and put it in the bin")
        reasoner._renderer.set_mission(mission)
        dispatches = 0
        while not mission.is_complete():
            assert dispatches < 2 * DEFAULT_MAX_TASK_DISPATCHES, "unbounded without a verdict"
            _settle(reasoner, call, succeeded=True)
            dispatches += 1
        assert dispatches == DEFAULT_MAX_TASK_DISPATCHES + 1  # bound → offer, then abandon
        assert _status(mission) == "abandoned"
        assert mission.tasks[0].failures == 0, "a success with no verdict is not a failure"
    finally:
        rclpy.try_shutdown()


def test_nav2_success_as_one_step_completes_only_that_step_regression_562() -> None:
    """#562: "drive to the kitchen and pick the cup" — Nav2's success used to complete the
    whole task, so the pick never ran. Sent as a step (``final_step=False``) it completes
    only its step; the task stays active for the pick, the operator's next prompt is not
    taken for a new goal, and the final step's success still completes the task."""
    rclpy = pytest.importorskip("rclpy")
    from openral_core import ExecuteRskillTool
    from openral_msgs.action import ExecuteRskill
    from openral_reasoner.mission import MissionState
    from rclpy.task import Future

    rclpy.init()
    try:
        reasoner = _reasoner()
        mission = MissionState.from_prompt("drive to the kitchen and pick up the cup")
        reasoner._renderer.set_mission(mission)
        mission.record_attempt(rskill_id=_NAV)
        reasoner._active_dispatch_generation = 9
        reasoner._active_dispatch_completes_task = True  # captured from the manifest
        wrapped = ExecuteRskill.Impl.GetResultService.Response()
        wrapped.status = 4  # STATUS_SUCCEEDED
        wrapped.result.success = True
        future = Future()
        future.set_result(wrapped)
        reasoner._on_execute_rskill_result(
            ExecuteRskillTool(rskill_id=_NAV, final_step=False), 9, b"\x00" * 16, future, None
        )
        assert _status(mission) == "active", "a navigation step completed the whole task"
        assert reasoner._unverified_success is None
        assert reasoner._renderer.executions[-1].outcome == "ok"
        # The task's last step (here another drive, the only skill this robot has with an
        # own-success opt-in) still completes it.
        _settle(reasoner, ExecuteRskillTool(rskill_id=_NAV), succeeded=True)
        assert mission.is_complete()
    finally:
        rclpy.try_shutdown()


def test_prompt_after_an_unverified_success_replaces_the_mission() -> None:
    rclpy = pytest.importorskip("rclpy")
    from openral_core import ExecuteRskillTool
    from openral_msgs.msg import PromptStamped
    from openral_reasoner.mission import MissionState

    rclpy.init()
    try:
        reasoner = _reasoner()
        vla = next(s.rskill_id for s in reasoner._palette.skills if s.rskill_id != _NAV)
        mission = MissionState.from_prompt("pick up the cube")
        reasoner._renderer.set_mission(mission)
        mission.record_attempt(rskill_id=vla)
        prompt = PromptStamped()
        prompt.header.frame_id = "dashboard"
        prompt.text = "drive back to start"
        # Control: after a FAILED attempt a prompt is guidance, the queue is kept.
        reasoner._maybe_verify_active_mission_task(
            ExecuteRskillTool(rskill_id=vla), traceparent=None, succeeded=False
        )
        reasoner._on_prompt(prompt)
        assert reasoner._renderer.mission is mission
        reasoner._maybe_verify_active_mission_task(
            ExecuteRskillTool(rskill_id=vla), traceparent=None, succeeded=True
        )
        assert mission.tasks[0].status == "active", "no verifier: the task is not completed"
        reasoner._on_prompt(prompt)
        replaced = reasoner._renderer.mission
        assert replaced is not mission
        assert replaced is not None and replaced.tasks[0].text == "drive back to start"
    finally:
        rclpy.try_shutdown()


def test_a_stale_success_does_not_complete_the_goal_that_replaced_its_mission() -> None:
    """A Nav2 success that lands after a new operator goal rebuilt the mission settles
    nothing: the new goal's first task (no attempt yet) is not completed by it."""
    rclpy = pytest.importorskip("rclpy")
    from openral_core import ExecuteRskillTool
    from openral_msgs.action import ExecuteRskill
    from openral_msgs.msg import PromptStamped
    from openral_reasoner.mission import MissionState
    from rclpy.task import Future

    rclpy.init()
    try:
        reasoner = _reasoner()
        first = MissionState.from_prompt("drive to x=4,y=0 in map")
        reasoner._renderer.set_mission(first)
        first.record_attempt(rskill_id=_NAV)
        active = first.active()
        assert active is not None
        # The goal is in flight for the first mission's task ...
        reasoner._active_dispatch_generation = 3
        reasoner._active_dispatch_task_id = active.task_id
        reasoner._active_dispatch_mission_generation = reasoner._mission_generation
        # ... when the operator starts over.
        prompt = PromptStamped()
        prompt.header.frame_id = "dashboard"
        prompt.text = "drive to the kitchen"
        prompt.metadata_json = '{"new_goal": true}'
        reasoner._on_prompt(prompt)
        second = reasoner._renderer.mission
        assert second is not None and second is not first
        wrapped = ExecuteRskill.Impl.GetResultService.Response()
        wrapped.status = 4
        wrapped.result.success = True
        future = Future()
        future.set_result(wrapped)
        reasoner._on_execute_rskill_result(
            ExecuteRskillTool(rskill_id=_NAV), 3, b"\x00" * 16, future, None
        )
        assert not second.is_complete(), "a stale success completed the new goal's task"
        assert reasoner._unverified_success is None
    finally:
        rclpy.try_shutdown()


def _judge(
    reasoner: Any,  # reason: ReasonerNode imports only with ROS sourced
    call: ExecuteRskillTool,
    *,
    progress: float,
    succeeded: bool = True,
    scored: bool = True,
) -> None:
    """One dispatch the reward gate judges: it returns, then the monitor's
    ``QueryTaskProgress`` reply reaches the node's response callback.

    A failed dispatch returns through ``_maybe_verify_active_mission_task``, which counts it.
    No monitor serves the query here, so the node then takes its off-graph branch, which
    settles nothing below the dispatch bound. A successful one only marks the task verifying
    on return. ``scored=False`` is the monitor's no-score reply (stale frames, no task, a
    backend error)."""
    from openral_msgs.srv import QueryTaskProgress
    from rclpy.task import Future

    mission = reasoner._renderer.mission
    mission.record_attempt(rskill_id=call.rskill_id)
    if succeeded:
        mission.mark_verifying()
    else:
        reasoner._maybe_verify_active_mission_task(call, traceparent=None, succeeded=False)
    active = mission.active()
    response = QueryTaskProgress.Response()
    response.ok = scored
    response.stale = not scored
    response.progress_now = progress if scored else 0.0
    response.success_now = progress if scored else 0.0
    response.frames_seen = 30 if scored else 0
    future = Future()
    future.set_result(response)
    reasoner._on_mission_verify_response(
        active.task_id,
        active.text,
        future,
        mission=mission,
        traceparent=None,
        succeeded=succeeded,
    )


_NOT_DONE = 0.2  # below the reward gate's check floor: the ladder, no VLM adjudication


def test_approach_steps_do_not_spend_the_reward_gates_failure_budget() -> None:
    """#562 class, reward gate: "drive to the kitchen and pick up the cup" with a reward
    monitor. Two approach drives (``final_step=False``) succeed without the gate judging
    them; they must not use up the gate's three tries of the pick."""
    rclpy = pytest.importorskip("rclpy")
    from openral_core import ExecuteRskillTool
    from openral_reasoner.mission import DEFAULT_MAX_ATTEMPTS, MissionState

    rclpy.init()
    try:
        reasoner = _reasoner()
        reasoner._task_progress_available = True  # a reward monitor judges the task
        pick = ExecuteRskillTool(
            rskill_id=next(s.rskill_id for s in reasoner._palette.skills if s.rskill_id != _NAV)
        )
        mission = MissionState.from_prompt("drive to the kitchen and pick up the cup")
        reasoner._renderer.set_mission(mission)
        for _ in range(2):
            _settle(reasoner, ExecuteRskillTool(rskill_id=_NAV, final_step=False), succeeded=True)
        assert _status(mission) == "active"
        picks = 0
        while not reasoner._subdivide_offered:
            assert picks < 2 * DEFAULT_MAX_ATTEMPTS, "the gate never ended the pick"
            _judge(reasoner, pick, progress=_NOT_DONE)
            picks += 1
            if picks == 1:  # the retry record counts failures, not dispatches (3 here)
                summary = reasoner._renderer.executions[-1].summary
                assert f"failed attempt 1/{DEFAULT_MAX_ATTEMPTS}" in summary, summary
        assert picks == DEFAULT_MAX_ATTEMPTS, f"the pick got {picks} of its 3 tries"
        active = mission.active()
        assert active is not None and active.failures == DEFAULT_MAX_ATTEMPTS
    finally:
        rclpy.try_shutdown()


@pytest.mark.parametrize(
    ("pattern", "dispatches"),
    [
        # Steps alone: the dispatch bound (10), its one subdivision offer, then abandon.
        (("step",), 11),
        # Every result judged not done: three failures, the offer, then abandon.
        (("judged",), 4),
        # Interleaved: the steps spend no failure budget, the judged results still end it.
        (("step", "judged"), 8),
    ],
)
def test_successes_fed_forever_terminate_under_the_reward_gate(
    pattern: tuple[str, ...], dispatches: int
) -> None:
    """The ladder stays bounded with a reward monitor: dispatches that keep succeeding
    (approach steps, or VLA runs the gate judges not done) end in the abandon path."""
    rclpy = pytest.importorskip("rclpy")
    from openral_core import ExecuteRskillTool
    from openral_reasoner.mission import DEFAULT_MAX_TASK_DISPATCHES, MissionState

    rclpy.init()
    try:
        reasoner = _reasoner()
        reasoner._task_progress_available = True
        pick = ExecuteRskillTool(
            rskill_id=next(s.rskill_id for s in reasoner._palette.skills if s.rskill_id != _NAV)
        )
        drive = ExecuteRskillTool(rskill_id=_NAV, final_step=False)
        mission = MissionState.from_prompt("drive to the kitchen and pick up the cup")
        reasoner._renderer.set_mission(mission)
        sent = 0
        while not mission.is_complete():
            assert sent < 4 * DEFAULT_MAX_TASK_DISPATCHES, "unbounded success loop"
            if pattern[sent % len(pattern)] == "step":
                _settle(reasoner, drive, succeeded=True)
            else:
                _judge(reasoner, pick, progress=_NOT_DONE)
            sent += 1
        assert _status(mission) == "abandoned"
        assert sent == dispatches
    finally:
        rclpy.try_shutdown()


def test_mission_summary_counts_failures_not_dispatches() -> None:
    """The dashboard's per-task "n/3" reads the summary: a healthy task with five
    successful dispatches and one failure is 1 failure of 3, not "6/3"."""
    rclpy = pytest.importorskip("rclpy")
    from openral_core import ExecuteRskillTool
    from openral_reasoner.mission import (
        DEFAULT_MAX_ATTEMPTS,
        DEFAULT_MAX_TASK_DISPATCHES,
        MissionState,
    )

    rclpy.init()
    try:
        reasoner = _reasoner()
        vla = next(s.rskill_id for s in reasoner._palette.skills if s.rskill_id != _NAV)
        call = ExecuteRskillTool(rskill_id=vla)
        mission = MissionState.from_prompt("pick up the cube and put it in the bin")
        reasoner._renderer.set_mission(mission)
        for succeeded in (True, True, False, True, True, True):
            _settle(reasoner, call, succeeded=succeeded)
        summary = mission.to_summary()
        assert summary["max_attempts"] == DEFAULT_MAX_ATTEMPTS
        assert summary["max_dispatches"] == DEFAULT_MAX_TASK_DISPATCHES
        tasks = summary["tasks"]
        assert isinstance(tasks, list)
        assert (tasks[0]["attempts"], tasks[0]["failures"]) == (6, 1)
        assert tasks[0]["status"] == "active"
    finally:
        rclpy.try_shutdown()


def test_mission_summary_carries_pending_verdicts_and_reward_gate() -> None:
    """#587 review: the Mission card shows the budget the node acts on: failures plus the
    successes whose reward verdict is pending (they count against ``max_attempts``), and
    whether a reward monitor judges results (``max_dispatches`` then binds only steps).
    Only the current mission generation's holds are copied."""
    rclpy = pytest.importorskip("rclpy")
    pytest.importorskip("openral_msgs")
    from openral_reasoner import MissionState

    rclpy.init()
    try:
        reasoner = _reasoner()
        reasoner._task_progress_available = True
        mission = MissionState.from_prompt("pick up the cube and put it in the bin")
        reasoner._renderer.set_mission(mission)
        active = mission.active()
        assert active is not None
        reasoner._pending_success_verdicts[(reasoner._mission_generation, active.task_id)] += 1
        reasoner._pending_success_verdicts[(reasoner._mission_generation - 1, "t9")] += 1
        reasoner._sync_mission_budget()
        summary = mission.to_summary()
        assert summary["reward_gated"] is True
        tasks = summary["tasks"]
        assert isinstance(tasks, list)
        assert [t["pending"] for t in tasks] == [1]
    finally:
        rclpy.try_shutdown()


def test_a_failed_dispatch_spends_one_try_of_the_reward_gate() -> None:
    """#586 review: a failed pick is counted once, when it returns, not again when the gate
    judges it: three failed picks reach the subdivision offer, not two."""
    rclpy = pytest.importorskip("rclpy")
    from openral_core import ExecuteRskillTool
    from openral_reasoner.mission import DEFAULT_MAX_ATTEMPTS, MissionState

    rclpy.init()
    try:
        reasoner = _reasoner()
        reasoner._task_progress_available = True
        pick = ExecuteRskillTool(
            rskill_id=next(s.rskill_id for s in reasoner._palette.skills if s.rskill_id != _NAV)
        )
        mission = MissionState.from_prompt("pick up the cup")
        reasoner._renderer.set_mission(mission)
        picks = 0
        while not reasoner._subdivide_offered:
            assert picks < 2 * DEFAULT_MAX_ATTEMPTS, "the gate never ended the pick"
            _judge(reasoner, pick, progress=_NOT_DONE, succeeded=False)
            picks += 1
            active = mission.active()
            assert active is not None and active.failures == picks
        assert picks == DEFAULT_MAX_ATTEMPTS
    finally:
        rclpy.try_shutdown()


def test_a_success_the_reward_monitor_could_not_score_is_not_a_failure() -> None:
    """#586 review: ``ok=False`` (stale frames, no task, a backend error) is no verdict. A
    successful dispatch it could not score spends no try, as with no reward monitor (#562),
    and the dispatch bound still ends a task fed such successes forever."""
    rclpy = pytest.importorskip("rclpy")
    from openral_core import ExecuteRskillTool
    from openral_reasoner.mission import DEFAULT_MAX_TASK_DISPATCHES, MissionState

    rclpy.init()
    try:
        reasoner = _reasoner()
        reasoner._task_progress_available = True
        look = ExecuteRskillTool(
            rskill_id=next(s.rskill_id for s in reasoner._palette.skills if s.rskill_id != _NAV)
        )
        mission = MissionState.from_prompt("look at the shelf and pick up the cup")
        reasoner._renderer.set_mission(mission)
        sent = 0
        while not mission.is_complete():
            assert sent < 4 * DEFAULT_MAX_TASK_DISPATCHES, "unbounded unscored successes"
            _judge(reasoner, look, progress=_NOT_DONE, scored=False)
            sent += 1
            if sent < DEFAULT_MAX_TASK_DISPATCHES:
                assert reasoner._subdivide_offered == set(), f"offered after {sent} successes"
        assert sent == DEFAULT_MAX_TASK_DISPATCHES + 1  # bound → offer, then abandon
        assert mission.tasks[0].failures == 0
        assert _status(mission) == "abandoned"
    finally:
        rclpy.try_shutdown()


def test_the_dispatch_bound_holds_when_no_reward_verdict_ever_comes() -> None:
    """#586 review: a reward query that raises leaves no verdict, so nothing on the result
    path bounds the task. The bound holds where a goal would be sent: past it no goal is
    sent and the abandon path ends the task (subdivision offer, then hand-off)."""
    rclpy = pytest.importorskip("rclpy")
    from openral_core import ExecuteRskillTool
    from openral_reasoner.mission import DEFAULT_MAX_TASK_DISPATCHES, MissionState
    from rclpy.task import Future

    rclpy.init()
    try:
        reasoner = _reasoner()
        reasoner._task_progress_available = True
        pick = ExecuteRskillTool(
            rskill_id=next(s.rskill_id for s in reasoner._palette.skills if s.rskill_id != _NAV)
        )
        mission = MissionState.from_prompt("pick up the cup")
        reasoner._renderer.set_mission(mission)
        for _ in range(DEFAULT_MAX_TASK_DISPATCHES):
            mission.record_attempt(rskill_id=pick.rskill_id)
            mission.mark_verifying()
            active = mission.active()
            assert active is not None
            future = Future()
            future.set_exception(RuntimeError("reward service died"))
            reasoner._on_mission_verify_response(
                active.task_id,
                active.text,
                future,
                mission=mission,
                traceparent=None,
                succeeded=True,
            )
        assert reasoner._subdivide_offered == set(), "no verdict came: nothing settled yet"
        reasoner._dispatch_execute_rskill(pick, traceparent=None)  # the 11th: not sent
        assert mission.tasks[0].task_id in reasoner._subdivide_offered
        assert mission.tasks[0].attempts == DEFAULT_MAX_TASK_DISPATCHES
        assert not reasoner._rskill_inflight, "a goal past the bound was sent or held"
        reasoner._dispatch_execute_rskill(pick, traceparent=None)  # after the offer: hand-off
        assert _status(mission) == "abandoned"
        assert mission.tasks[0].attempts == DEFAULT_MAX_TASK_DISPATCHES
    finally:
        rclpy.try_shutdown()


def _with_frame(reasoner: Any) -> None:  # reason: ReasonerNode imports only with ROS sourced
    """A fresh completion-camera frame, adjudicated on the executor thread (no pool)."""
    reasoner._latest_completion_frame = b"\xff\xd8 a frame"
    reasoner._latest_completion_frame_time = reasoner.get_clock().now()
    reasoner._vlm_pool = None


@pytest.mark.parametrize(("answer", "status"), [("yes", "done"), ("no", "active")])
def test_a_budget_ended_unjudged_goal_asks_the_model_whether_the_task_is_done(
    answer: str, status: str
) -> None:
    """No scene grade, no declared condition, no reward monitor: a goal that ran out its
    budget leaves the task unknown, so the model is asked once. Yes completes the task;
    no leaves it active for a retry, its failed attempt counted."""
    rclpy = pytest.importorskip("rclpy")
    from openral_core import ExecuteRskillTool
    from openral_reasoner.mission import MissionState

    rclpy.init()
    try:
        reasoner = _reasoner(describe_answer=answer)
        _with_frame(reasoner)
        vla = next(s.rskill_id for s in reasoner._palette.skills if s.rskill_id != _NAV)
        call = ExecuteRskillTool(rskill_id=vla, prompt="pick up the cube")
        mission = MissionState.from_prompt("pick up the cube")
        reasoner._renderer.set_mission(mission)
        mission.record_attempt(rskill_id=vla)
        reasoner._maybe_verify_active_mission_task(
            call, traceparent=None, succeeded=False, judged=False, budget_ended=True
        )
        assert reasoner._tool_use_client.describe_calls == 1
        assert _status(mission) == status
        assert mission.tasks[0].failures == 1
    finally:
        rclpy.try_shutdown()


def test_a_budget_ended_goal_the_scene_judged_asks_nothing() -> None:
    """A scene grade (or a declared condition) decided the run: its verdict stands, the
    model is not asked."""
    rclpy = pytest.importorskip("rclpy")
    from openral_core import ExecuteRskillTool
    from openral_reasoner.mission import MissionState

    rclpy.init()
    try:
        reasoner = _reasoner(describe_answer="yes")
        _with_frame(reasoner)
        vla = next(s.rskill_id for s in reasoner._palette.skills if s.rskill_id != _NAV)
        call = ExecuteRskillTool(rskill_id=vla, prompt="pick up the cube")
        mission = MissionState.from_prompt("pick up the cube")
        reasoner._renderer.set_mission(mission)
        mission.record_attempt(rskill_id=vla)
        reasoner._maybe_verify_active_mission_task(
            call, traceparent=None, succeeded=False, judged=True, budget_ended=True
        )
        assert reasoner._tool_use_client.describe_calls == 0
        assert _status(mission) == "active"
    finally:
        rclpy.try_shutdown()


@pytest.mark.parametrize(
    ("prompt", "status"),
    [("restock the three boxes", "done"), ("restock box x1 into lower slot 3", "active")],
)
def test_a_judged_success_completes_only_the_task_its_prompt_is(prompt: str, status: str) -> None:
    """The scene graded the goal's prompt complete. That completes the mission task only
    when the prompt is the task's own text: one box of a three-box restock does not."""
    rclpy = pytest.importorskip("rclpy")
    from openral_core import ExecuteRskillTool
    from openral_reasoner.mission import MissionState

    rclpy.init()
    try:
        reasoner = _reasoner()
        vla = next(s.rskill_id for s in reasoner._palette.skills if s.rskill_id != _NAV)
        mission = MissionState.from_prompt("restock the three boxes")
        reasoner._renderer.set_mission(mission)
        mission.record_attempt(rskill_id=vla)
        reasoner._maybe_verify_active_mission_task(
            ExecuteRskillTool(rskill_id=vla, prompt=prompt),
            traceparent=None,
            succeeded=True,
            judged_success=True,
        )
        assert _status(mission) == status
    finally:
        rclpy.try_shutdown()
