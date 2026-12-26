"""A real ``ReasonerNode`` holds its mission after an e-stop until the operator prompts.

Real node, real ``openral_msgs`` messages handed to its subscription callbacks; the LLM is
the ``FakeToolUseClient`` (CLAUDE.md 1.11). ``tests/unit/test_reasoner_operator_hold.py``
covers the core. Gated like the rest of the live tier::

    source /opt/ros/jazzy/setup.bash && source install/setup.bash
    OPENRAL_TEST_ROS_LIVE=1 pytest tests/integration/test_reasoner_operator_hold_live.py
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import threading
import time
import uuid
from collections.abc import Callable, Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

pytestmark = [
    pytest.mark.skipif(
        not os.getenv("OPENRAL_TEST_ROS_LIVE"),
        reason="live rclpy node: set OPENRAL_TEST_ROS_LIVE=1 and source install/setup.bash",
    ),
    # A domain of this file's own, on this host only: another test's kernel must not speak here.
    # Never the range alone: Cyclone holds one discovery range per domain and process, so with a
    # participant of an earlier test still in the domain, "error creating node" is all one gets.
    pytest.mark.usefixtures("ros_domain"),
]

_SKILL = "openral/skill-test-hold"
_EPOCH = 1_765_000_000_000_000


@pytest.fixture
def node() -> Iterator[Any]:
    rclpy = pytest.importorskip("rclpy")
    pytest.importorskip("openral_msgs.msg")
    from openral_core import WaitTool
    from openral_msgs.msg import SafetyStatus
    from openral_reasoner import MissionState, ToolPalette
    from openral_reasoner_ros import ReasonerNode

    from tests.integration.fakes.fake_llm import FakeToolUseClient

    rclpy.init()
    try:
        reasoner = ReasonerNode(
            client=FakeToolUseClient(responses=[WaitTool()] * 8),
            palette=ToolPalette(execute_rskill_ids=frozenset({_SKILL})),
            tick_hz=0.1,
        )
        reasoner.trigger_configure()
        reasoner.trigger_activate()
        reasoner._renderer.set_mission(MissionState.from_prompt("pick the cube. then wave"))
        reasoner._on_safety_status(
            SafetyStatus(drop_reason=SafetyStatus.DROP_NONE, stop_epoch=_EPOCH, never_stopped=True)
        )
        yield reasoner
        reasoner.destroy_node()
    finally:
        rclpy.shutdown()


def _status(node: Any, *, latched: bool, drop: str, epoch: int) -> None:
    from openral_msgs.msg import SafetyStatus

    node._on_safety_status(
        SafetyStatus(
            latched=latched,
            drop_reason=getattr(SafetyStatus, drop),
            stop_epoch=epoch,
            never_stopped=not latched and epoch == _EPOCH,
        )
    )


def _cleared(node: Any, reason: str, epoch: int) -> None:
    from openral_msgs.msg import EstopCleared

    node._on_estop_cleared(EstopCleared(stop_epoch=epoch, reason=reason))


def _prompt(node: Any, text: str, source: str = "dashboard", metadata: str = "") -> None:
    from openral_msgs.msg import PromptStamped

    msg = PromptStamped(text=text, metadata_json=metadata)
    msg.header.frame_id = source
    node._on_prompt(msg)


def test_a_reset_asks_the_operator_and_keeps_the_mission(node: Any) -> None:
    hold = node._renderer.operator_hold
    _status(node, latched=True, drop="DROP_EXTERNAL_ESTOP", epoch=_EPOCH + 1)
    assert hold.held and node._renderer.awaiting_operator is None
    _status(node, latched=False, drop="DROP_NONE", epoch=_EPOCH + 1)
    _cleared(node, "estop_reset", _EPOCH + 1)
    assert "I will not move until you tell me to" in (node._renderer.awaiting_operator or "")
    _prompt(node, "found the cube", source="detector")
    assert hold.held, "the reasoner's own query result is not the operator"
    _prompt(node, "carry on")
    assert not hold.held
    assert node._renderer.mission.active().text.startswith("pick the cube")


def _stop_and_reset(node: Any) -> None:
    _status(node, latched=True, drop="DROP_EXTERNAL_ESTOP", epoch=_EPOCH + 1)
    _status(node, latched=False, drop="DROP_NONE", epoch=_EPOCH + 1)
    _cleared(node, "estop_reset", _EPOCH + 1)


@pytest.mark.parametrize(
    ("said", "metadata"),
    [
        ("put everything down and go home", '{"new_goal": true}'),
        ("New goal: put everything down and go home", ""),
    ],
    ids=["marked-by-the-sender", "typed"],
)
def test_a_marked_goal_after_a_stop_replaces_the_mission(
    node: Any, said: str, metadata: str
) -> None:
    node._renderer.mission.record_attempt(rskill_id=_SKILL)
    _status(node, latched=True, drop="DROP_EXTERNAL_ESTOP", epoch=_EPOCH + 1)
    _prompt(node, "then stack the plates")  # said while stopped
    _status(node, latched=False, drop="DROP_NONE", epoch=_EPOCH + 1)
    assert '"pick the cube' in (node._renderer.awaiting_operator or ""), "say what continue means"
    _prompt(node, said, metadata=metadata)
    assert not node._renderer.operator_hold.held
    [task] = node._renderer.mission.tasks
    assert task.text == "put everything down and go home"
    assert [p.text for p in node._renderer.prompts] == ["put everything down and go home"]


def test_a_continue_that_comes_twice_or_late_changes_no_mission(node: Any) -> None:
    from openral_reasoner import MissionState

    said: list[str] = []
    node._prompt_pub = SimpleNamespace(publish=lambda m: said.append(m.text))
    node._renderer.set_mission(MissionState.from_prompt("pick the cube"))  # no attempt yet
    _stop_and_reset(node)
    for _ in range(2):  # at the robot's console, then on the fleet page
        _prompt(node, "continue")
        assert [t.text for t in node._renderer.mission.tasks] == ["pick the cube"]
    node._renderer.advance_mission(done=True, verdict="ok")
    for mission in (node._renderer.mission, None):
        node._renderer.set_mission(mission)
        node._renderer.forget_conversation()
        said.clear()
        _prompt(node, "continue")
        assert said == ["Nothing to continue: tell me the task."]
        assert node._renderer.mission is mission
        assert not node._renderer.prompts, "the model must not act on it either"
        assert node._renderer.awaiting_operator is None, "a fleet program may send a task"
    _prompt(node, "wave")
    assert [t.text for t in node._renderer.mission.tasks] == ["wave"]


@pytest.mark.parametrize(
    "text",
    [
        "ok",
        "don't move",
        "wait, my hand is in there",
        "what happened?",
        "continue with the red one",
        "put everything down and go home",
        "nicht bewegen, meine Hand steckt noch drin",
    ],
)
def test_an_unclear_reply_after_a_stop_moves_nothing_and_asks_again(node: Any, text: str) -> None:
    _stop_and_reset(node)
    _prompt(node, text)
    assert "I will not move until you tell me to" in (node._renderer.awaiting_operator or "")
    assert node._renderer.operator_hold.held
    assert node._renderer.mission.active().text.startswith("pick the cube")
    assert text in (node._renderer.awaiting_operator or "")
    _prompt(node, "Continue.")
    assert not node._renderer.operator_hold.held
    assert node._renderer.mission.active().text.startswith("pick the cube")


def test_a_continue_to_an_old_question_does_not_outlive_a_newer_stop(node: Any) -> None:
    _stop_and_reset(node)
    _status(node, latched=True, drop="DROP_EXTERNAL_ESTOP", epoch=_EPOCH + 2)
    _prompt(node, "continue")
    _status(node, latched=False, drop="DROP_NONE", epoch=_EPOCH + 2)
    _cleared(node, "estop_reset", _EPOCH + 2)
    assert node._renderer.operator_hold.held
    assert '"pick the cube' in (node._renderer.awaiting_operator or "")


def test_an_idle_robot_that_was_stopped_starts_only_a_marked_goal(node: Any) -> None:
    """No mission to go on with, and a warning is still not a goal."""
    node._renderer.set_mission(None)
    _stop_and_reset(node)
    for text in ("wait, my hand is in there", "continue"):
        _prompt(node, text)
        assert node._renderer.operator_hold.held and node._renderer.mission is None
        assert "new goal:" in (node._renderer.awaiting_operator or "")
    _prompt(node, "new goal: wave")
    assert not node._renderer.operator_hold.held
    assert [t.text for t in node._renderer.mission.tasks] == ["wave"]


@pytest.mark.parametrize("text", ["don't move", "stack the plates"])
def test_text_said_while_stopped_does_not_become_the_mission(node: Any, text: str) -> None:
    _status(node, latched=True, drop="DROP_EXTERNAL_ESTOP", epoch=_EPOCH + 1)
    _prompt(node, text)
    assert node._renderer.mission.active().text.startswith("pick the cube")


@pytest.mark.parametrize("tool", ["abandon_task", "decompose_mission"])
def test_the_model_cannot_end_the_mission_of_a_stopped_robot(node: Any, tool: str) -> None:
    from openral_core import (
        AbandonTaskTool,
        DecomposeMissionTool,
        GroundedSubtask,
        ReasonerToolCall,
        WaitTool,
    )

    from tests.integration.fakes.fake_llm import FakeToolUseClient

    calls: dict[str, ReasonerToolCall] = {
        "abandon_task": AbandonTaskTool(reason="the robot was stopped"),
        "decompose_mission": DecomposeMissionTool(
            subtasks=[GroundedSubtask(object_ref="cube", text="lift the cube")]
        ),
    }
    client = FakeToolUseClient(responses=[calls[tool], *[WaitTool()] * 8])
    node._core._client = client
    before = [(t.text, t.status) for t in node._renderer.mission.tasks]
    _status(node, latched=True, drop="DROP_EXTERNAL_ESTOP", epoch=_EPOCH + 1)
    _spin_until(node, lambda: client.calls > 0 and not node._tick_in_flight)
    assert [(t.text, t.status) for t in node._renderer.mission.tasks] == before
    _status(node, latched=False, drop="DROP_NONE", epoch=_EPOCH + 1)
    _cleared(node, "estop_reset", _EPOCH + 1)
    assert '"pick the cube' in (node._renderer.awaiting_operator or ""), "the operator is asked"


def _spin_until(node: Any, done: Callable[[], bool], timeout_s: float = 10.0) -> None:
    from rclpy.executors import SingleThreadedExecutor

    executor = SingleThreadedExecutor()
    executor.add_node(node)
    until = time.monotonic() + timeout_s
    while not done():
        assert time.monotonic() < until, "timed out"
        executor.spin_once(timeout_sec=0.05)
    executor.remove_node(node)


def test_the_machine_cascade_cannot_swap_the_mission_the_operator_is_asked_about(
    node: Any,
) -> None:
    from openral_msgs.msg import PromptStamped

    _stop_and_reset(node)
    msg = PromptStamped(text="stack the plates", metadata_json='{"new_goal": true}')
    msg.header.frame_id = "auto"
    node._on_prompt(msg)
    assert node._renderer.operator_hold.held
    assert node._renderer.mission.active().text.startswith("pick the cube")


def test_the_operator_is_asked_after_jog_done_not_during_the_jog(node: Any) -> None:
    _status(node, latched=True, drop="DROP_EXTERNAL_ESTOP", epoch=_EPOCH + 1)
    _cleared(node, "jog_start", _EPOCH + 1)
    _status(node, latched=False, drop="DROP_JOG_ACTIVE", epoch=_EPOCH + 1)
    _status(node, latched=False, drop="DROP_JOG_REFUSED", epoch=_EPOCH + 1)
    assert node._renderer.awaiting_operator is None
    _prompt(node, "go")
    assert node._renderer.operator_hold.held
    _status(node, latched=False, drop="DROP_NONE", epoch=_EPOCH + 1)
    assert "I will not move until you tell me to" in (node._renderer.awaiting_operator or "")


def test_a_stop_drops_a_dispatch_that_has_not_reached_the_runner(node: Any) -> None:
    """Waiting for the action server, waiting for GPU peers, or accepted after the stop."""
    from openral_core import ExecuteRskillTool

    call = ExecuteRskillTool(rskill_id=_SKILL, prompt="pick the cube")
    assert node._defer_until_execute_server(call, None)
    _status(node, latched=True, drop="DROP_EXTERNAL_ESTOP", epoch=_EPOCH + 1)
    assert node._execute_server_retry_timer is None and not node._rskill_inflight

    sent: list[Any] = []
    real_client = node._execute_rskill_client
    node._execute_rskill_client = SimpleNamespace(
        send_goal_async=lambda *a, **_k: sent.append(a), destroy=real_client.destroy
    )
    node._active_dispatch_generation = 1
    node._active_dispatch_hold = node._renderer.operator_hold.generation - 1
    node._rskill_inflight = True
    node._send_execute_rskill_goal(call, 1, None)
    assert sent == [] and not node._rskill_inflight

    cancelled: list[bool] = []
    handle = SimpleNamespace(
        accepted=True,
        goal_id=SimpleNamespace(uuid=[1] * 16),
        get_result_async=lambda: SimpleNamespace(add_done_callback=lambda _cb: None),
        cancel_goal_async=lambda: cancelled.append(True),
    )
    node._active_dispatch_generation = 2
    node._on_execute_rskill_goal_response(
        call, 2, 0.0, SimpleNamespace(result=lambda: handle), None
    )
    assert cancelled == [True]


@pytest.mark.parametrize("older", [False, True], ids=["this-version", "older-snapshot"])
def test_a_restored_mission_waits_for_the_operator(tmp_path: Path, older: bool) -> None:
    """The stop, its reset and a kernel restart may all have happened while it was down."""
    rclpy = pytest.importorskip("rclpy")
    pytest.importorskip("openral_msgs.msg")
    from openral_core import ExecuteRskillTool
    from openral_msgs.msg import SafetyStatus
    from openral_reasoner import MissionState, ToolPalette
    from openral_reasoner.persistence import ReasonerLadderState, save_ladder_state
    from openral_reasoner_ros import ReasonerNode
    from rclpy.parameter import Parameter

    from tests.integration.fakes.fake_llm import FakeToolUseClient

    path = tmp_path / "ladder.json"
    save_ladder_state(path, ReasonerLadderState(mission=MissionState(["pick the cube", "wave"])))
    if older:  # 0.1 as first shipped: only the mission
        kept = json.loads(path.read_text())
        path.write_text(json.dumps({k: kept[k] for k in ("schema_version", "mission")}))
    client = FakeToolUseClient(
        responses=[ExecuteRskillTool(rskill_id=_SKILL, prompt="pick the cube")] * 8
    )
    rclpy.init()
    try:
        node = ReasonerNode(
            client=client,
            palette=ToolPalette(execute_rskill_ids=frozenset({_SKILL})),
            tick_hz=0.1,
        )
        node.set_parameters([Parameter("ladder_state_path", Parameter.Type.STRING, str(path))])
        node.trigger_configure()
        node.trigger_activate()
        # Already reset, by a kernel whose count this process never saw.
        node._on_safety_status(SafetyStatus(drop_reason=SafetyStatus.DROP_NONE, stop_epoch=_EPOCH))
        node._on_tick()
        node._on_tick(force=True, tier="B", trigger="failure")
        assert node._renderer.operator_hold.held
        assert not node._tick_in_flight and client.calls == 0
        assert "I will not move until you tell me to" in (node._renderer.awaiting_operator or "")
        assert node._renderer.mission.active().text == "pick the cube"
        node.destroy_node()
    finally:
        rclpy.shutdown()


def test_switching_the_reasoner_off_and_on_waits_for_the_operator(node: Any) -> None:
    node.trigger_deactivate()
    node.trigger_activate()
    assert node._renderer.operator_hold.held
    assert '"pick the cube' in (node._renderer.awaiting_operator or "")
    node._on_tick(force=True, tier="B", trigger="failure")
    assert not node._tick_in_flight
    _prompt(node, "continue")
    assert not node._renderer.operator_hold.held


_TASK = "pick the cube and put it in the box"


def _started(node: Any, *, latched: bool = False) -> None:
    """The kernel is heard, then the router delivers ``--initial-task``."""
    drop = "DROP_EXTERNAL_ESTOP" if latched else "DROP_NONE"
    _status(node, latched=latched, drop=drop, epoch=_EPOCH)
    _start_prompt(node)


def _start_prompt(node: Any) -> None:
    from openral_msgs.msg import PromptStamped

    msg = PromptStamped(text=_TASK, metadata_json='{"source": "cli", "startup": true}')
    msg.header.frame_id = "openral_prompt_router"
    node._on_prompt(msg)


@pytest.fixture
def start(tmp_path: Path) -> Iterator[Any]:
    """Start a real robot's reasoner whose start record holds the given word."""
    rclpy = pytest.importorskip("rclpy")
    pytest.importorskip("openral_msgs.msg")
    from openral_core import WaitTool
    from openral_reasoner import ToolPalette
    from openral_reasoner_ros import ReasonerNode
    from rclpy.parameter import Parameter

    from tests.integration.fakes.fake_llm import FakeToolUseClient

    record = tmp_path / "robot.start"
    nodes: list[Any] = []

    def _start(
        word: str | None, *, hal_mode: str | None = "real", keep_record: bool = False
    ) -> Any:
        if word is not None:
            record.write_text(word)
        node = ReasonerNode(
            client=FakeToolUseClient(responses=[WaitTool()] * 8),
            palette=ToolPalette(execute_rskill_ids=frozenset({_SKILL})),
            tick_hz=0.1,
        )
        nodes.append(node)
        params = {
            "hal_mode": hal_mode,
            "start_record_file": str(record) if word or keep_record else "",
        }
        for name, value in params.items():
            if value is not None and node.has_parameter(name):
                node.set_parameters([Parameter(name, Parameter.Type.STRING, value)])
        node.trigger_configure()
        node.trigger_activate()
        node.record = record
        return node

    rclpy.init()
    try:
        yield _start
        for node in nodes:
            node.destroy_node()
    finally:
        rclpy.shutdown()


@pytest.mark.parametrize("word", [None, "wait", "running", "clear"])
def test_an_unattended_start_asks_before_it_acts(start: Any, word: str | None) -> None:
    node = start(word)
    _started(node)
    assert node._renderer.operator_hold.held
    said = node._renderer.awaiting_operator or ""
    assert "I will not move until you tell me to" in said and _TASK in said
    node._on_tick(force=True, tier="B", trigger="failure")
    assert not node._tick_in_flight
    _prompt(node, "ok")
    assert node._renderer.operator_hold.held
    _prompt(node, "continue")
    assert not node._renderer.operator_hold.held
    assert node._renderer.mission.active().text == _TASK


def test_a_go_starts_the_robot_once(start: Any) -> None:
    node = start("go")
    _started(node)
    assert not node._renderer.operator_hold.held
    assert node._renderer.mission.active().text == _TASK
    _started(node)  # the router alone restarts: the mission is under way
    assert not node._renderer.operator_hold.held
    again = start("running")  # the reasoner and the router restart
    _started(again)
    assert again._renderer.operator_hold.held


def _asked_first(node: Any) -> bool:
    said = node._renderer.awaiting_operator or ""
    return (
        node._renderer.operator_hold.held
        and "I will not move until you tell me to" in said
        and _TASK in said
    )


def test_a_go_does_not_count_when_the_kernel_may_have_been_stopped_before(start: Any) -> None:
    """Stopped and reset before the reasoner came up; an older kernel reads the same."""
    from openral_msgs.msg import SafetyStatus

    node = start("go")
    node._on_safety_status(SafetyStatus(drop_reason=SafetyStatus.DROP_NONE, stop_epoch=_EPOCH))
    _start_prompt(node)
    assert _asked_first(node)


@pytest.mark.parametrize("words", ["continue", "yes, go on", "sure, the red one"])
@pytest.mark.parametrize("stopped", [False, True])
def test_the_answer_to_a_question_after_the_mission_reaches_the_model(
    node: Any, words: str, stopped: bool
) -> None:
    """Never as a mission; and after a stop a go-on is about the stopped robot, not about this."""
    node._renderer.set_mission(None)
    node._renderer.awaiting_operator = "The table is clear. Shall I go on with the second one?"
    if stopped:
        _stop_and_reset(node)
    model = node._tool_use_client
    before = model.calls
    said: list[str] = []
    node._prompt_pub = SimpleNamespace(publish=lambda m: said.append(m.text))
    _prompt(node, words)
    if stopped:
        assert node._renderer.mission is None and node._renderer.operator_hold.held
        until = time.monotonic() + 0.5
        _spin_until(node, lambda: time.monotonic() > until)
        assert model.calls == before
        return
    assert (node._renderer.mission is None) is (words != "sure, the red one")
    _spin_until(node, lambda: model.calls > before)
    assert words in model.traces[before].context_text
    if node._renderer.mission is None:
        _prompt(node, "continue")  # nothing is asked any more
        assert said == ["Nothing to continue: tell me the task."]


@pytest.mark.parametrize("words", ["wave", "new goal: wave"])
@pytest.mark.parametrize("never_stopped", [True, False])
def test_a_task_sent_before_the_kernel_is_heard_is_held_after_an_unheard_stop(
    start: Any, words: str, never_stopped: bool
) -> None:
    """The first status says free, but stopped before: the task may be older than that stop."""
    from openral_msgs.msg import SafetyStatus

    node = start("running")
    _prompt(node, words)
    status = SafetyStatus(drop_reason=SafetyStatus.DROP_NONE, stop_epoch=_EPOCH)
    status.never_stopped = never_stopped
    node._on_safety_status(status)
    assert node._renderer.operator_hold.held is not never_stopped
    asked = node._renderer.awaiting_operator or ""
    assert ('reply "continue" to go on with "wave"' in asked) is not never_stopped
    _prompt(node, "continue")
    node._on_safety_status(status)
    assert not node._renderer.operator_hold.held, "only the first status tells of the past"
    assert node._renderer.mission.active().text == "wave"


def test_a_skill_already_running_at_that_status_is_cancelled(start: Any) -> None:
    from openral_core import ExecuteRskillTool
    from openral_msgs.msg import SafetyStatus

    node = start("running")
    _prompt(node, "wave")
    cancelled: list[bool] = []
    handle = SimpleNamespace(
        goal_id=SimpleNamespace(uuid=uuid.uuid4().bytes),
        cancel_goal_async=lambda: cancelled.append(True),
    )
    call = ExecuteRskillTool(rskill_id=_SKILL, prompt="wave", rationale="asked")
    node._active_rskill_goal = (handle, call, None)
    node._on_safety_status(SafetyStatus(drop_reason=SafetyStatus.DROP_NONE, stop_epoch=_EPOCH))
    assert cancelled


def test_a_start_prompt_waits_for_the_kernel(start: Any) -> None:
    """Until the kernel is heard, nobody knows whether the robot was stopped."""
    node = start("go")
    _start_prompt(node)
    before: Any = node._renderer.mission  # Any: it changes below, which mypy can't see
    assert before is None and not node._tick_in_flight
    assert node.record.read_text().strip() == "go"
    _status(node, latched=False, drop="DROP_NONE", epoch=_EPOCH)
    assert not node._renderer.operator_hold.held
    assert node._renderer.mission.active().text == _TASK

    stopped = start("go")
    _start_prompt(stopped)
    _status(stopped, latched=True, drop="DROP_EXTERNAL_ESTOP", epoch=_EPOCH)
    _status(stopped, latched=False, drop="DROP_NONE", epoch=_EPOCH)
    assert _asked_first(stopped)


@pytest.mark.parametrize("by", ["deactivated", "told-otherwise"])
def test_a_waiting_start_prompt_can_be_overtaken(start: Any, by: str) -> None:
    node = start("go")
    _start_prompt(node)
    if by == "deactivated":
        node.trigger_deactivate()
        node.trigger_activate()
    else:
        _prompt(node, "wave at me")
    _status(node, latched=False, drop="DROP_NONE", epoch=_EPOCH)
    mission = node._renderer.mission
    assert mission is None if by == "deactivated" else mission.active().text == "wave at me"


def test_an_operator_who_overtakes_a_waiting_start_prompt_is_told(start: Any) -> None:
    node = start("go")
    said: list[str] = []
    node._prompt_pub = SimpleNamespace(publish=lambda m: said.append(m.text))
    node._renderer.awaiting_operator = "Is the table clear?"
    _start_prompt(node)
    _prompt(node, "continue")  # answers the question; it starts no mission
    _status(node, latched=False, drop="DROP_NONE", epoch=_EPOCH)
    assert node._renderer.mission is None
    assert said == ["I dropped the task this run started with. Send it again to start it."]


@pytest.mark.parametrize(
    "seen", ["latched-from-the-start", "latched", "only-the-count", "only-the-release"]
)
def test_a_go_does_not_outlive_a_stop_before_its_prompt(start: Any, seen: str) -> None:
    """The person typed the task before the stop; its reset is not a new go."""
    node = start("go")
    if seen != "latched-from-the-start":
        _status(node, latched=False, drop="DROP_NONE", epoch=_EPOCH)
    if seen.startswith("latched"):
        _status(node, latched=True, drop="DROP_EXTERNAL_ESTOP", epoch=_EPOCH + 1)
    if seen != "only-the-count":
        _cleared(node, "estop_reset", _EPOCH + 1)
    if seen != "only-the-release":
        _status(node, latched=False, drop="DROP_NONE", epoch=_EPOCH + 1)
    _start_prompt(node)
    assert _asked_first(node)
    _prompt(node, "continue")
    assert not node._renderer.operator_hold.held
    assert node._renderer.mission.active().text == _TASK


def test_a_go_does_not_replace_what_a_person_said_after_the_stop(start: Any) -> None:
    node = start("go")
    _stop_and_reset(node)
    _prompt(node, "new goal: wave")
    _start_prompt(node)
    assert [t.text for t in node._renderer.mission.tasks] == ["wave"]


def test_a_reasoner_restarted_after_the_stop_does_not_find_the_go(start: Any) -> None:
    """It is a new process that saw no stop; only the record on disk can tell it."""
    _stop_and_reset(start("go"))
    again = start(None, keep_record=True)
    _started(again)
    assert _asked_first(again)


def test_a_typed_start_replaces_the_mission_an_earlier_clean_run_left(start: Any) -> None:
    from openral_reasoner import MissionState

    node = start("go")
    node._renderer.set_mission(MissionState.from_prompt("stack the plates"))
    node._renderer.operator_hold.arm()  # as a restored mission is
    _started(node)
    assert not node._renderer.operator_hold.held
    assert node._renderer.mission.active().text == _TASK


def test_an_unattended_start_does_not_replace_a_mission_being_asked_about(start: Any) -> None:
    from openral_reasoner import MissionState

    node = start("wait")
    node._renderer.set_mission(MissionState.from_prompt("stack the plates"))
    node._renderer.operator_hold.arm()
    _started(node)
    assert node._renderer.mission.active().text == "stack the plates"
    assert node._renderer.operator_hold.held


def test_a_go_on_a_latched_robot_waits_for_the_operator(start: Any) -> None:
    node = start("go")
    _started(node, latched=True)
    _status(node, latched=False, drop="DROP_NONE", epoch=_EPOCH)
    assert node._renderer.operator_hold.held
    assert _TASK in (node._renderer.awaiting_operator or "")


def test_a_sim_starts_on_its_prompt_as_before(start: Any) -> None:
    node = start(None, hal_mode="sim")
    _started(node)
    assert not node._renderer.operator_hold.held


@pytest.mark.parametrize("hal_mode", [None, "", "Sim"])
def test_a_reasoner_that_is_not_told_it_is_a_sim_takes_the_robot_for_real(
    start: Any, hal_mode: str | None
) -> None:
    """``ros2 run openral_reasoner_ros reasoner_node`` beside a real robot."""
    node = start(None, hal_mode=hal_mode)
    _started(node)
    assert _asked_first(node)
    _status(node, latched=False, drop="DROP_NONE", epoch=_EPOCH + 1)  # not `never_stopped`
    assert node._renderer.operator_hold.held


class _Kernel:
    """The kernel's status topic, spoken by the test: a real publisher in a context of its own."""

    def __init__(self, topic: str = "/openral/safety_status") -> None:
        import rclpy
        from openral_msgs.msg import SafetyStatus
        from rclpy.qos import DurabilityPolicy, QoSProfile

        self._context = rclpy.context.Context()
        rclpy.init(context=self._context)
        self.node = rclpy.create_node("test_kernel", context=self._context)
        qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self._pub = self.node.create_publisher(SafetyStatus, topic, qos)

    def say(self, *, latched: bool = False, drop: str = "", epoch: int = _EPOCH) -> None:
        from openral_msgs.msg import SafetyStatus

        drop = drop or ("DROP_EXTERNAL_ESTOP" if latched else "DROP_NONE")
        code = getattr(SafetyStatus, drop)
        self._pub.publish(SafetyStatus(latched=latched, drop_reason=code, stop_epoch=epoch))

    def arrived(self) -> None:
        """Wait until every reader has what was said."""
        from rclpy.duration import Duration

        assert self._pub.wait_for_all_acked(Duration(seconds=10)), "a status is still on its way"

    def heard_by(self, reasoner: Any) -> None:
        """Wait until ``reasoner``'s subscription has this publisher."""
        until = time.monotonic() + 10.0
        while not (
            self._pub.get_subscription_count() and reasoner._safety_status_sub.get_publisher_count()
        ):
            assert time.monotonic() < until, "the reasoner never found the kernel"
            time.sleep(0.02)

    def leave(self) -> None:
        import rclpy

        if self._context.ok():
            self.node.destroy_node()
            rclpy.shutdown(context=self._context)


@pytest.fixture
def kernel() -> Iterator[_Kernel]:
    pytest.importorskip("openral_msgs.msg")
    kernel = _Kernel()
    yield kernel
    kernel.leave()


#: Does something after so many seconds.
_Later = Callable[[float, Callable[[], None]], None]


@pytest.fixture
def later(kernel: _Kernel) -> Iterator[_Later]:
    """Do something with the ``kernel`` after a delay, unless the test has ended by then."""
    timers: list[threading.Timer] = []

    def _later(delay_s: float, act: Callable[[], None]) -> None:
        timers.append(threading.Timer(delay_s, act))
        timers[-1].start()

    yield _later
    for timer in timers:
        timer.cancel()
        timer.join()  # it may be in the middle of it


@pytest.mark.parametrize(
    ("latched", "drop", "word"),
    [
        (False, "DROP_NONE", "ended"),
        (True, "DROP_EXTERNAL_ESTOP", "running"),
        (False, "DROP_JOG_ACTIVE", "running"),
    ],
)
def test_the_record_says_ended_only_on_a_robot_that_is_not_stopped(
    kernel: _Kernel, later: _Later, start: Any, latched: bool, drop: str, word: str
) -> None:
    node = start("running")
    kernel.heard_by(node)
    later(0.2, lambda: kernel.say(latched=latched, drop=drop))
    node.note_clean_end()
    assert node.record.read_text().strip() == word


def test_a_kernel_that_leaves_in_good_order_has_said_its_last_word(
    kernel: _Kernel, later: _Later, start: Any
) -> None:
    """Ctrl-C ends both at once: the free kernel's last status is all there will be."""
    node = start("running")
    kernel.heard_by(node)
    kernel.say()
    later(0.2, kernel.leave)
    node.note_clean_end()
    assert node.record.read_text().strip() == "ended"


@pytest.mark.parametrize("stopped_after_s", [None, 0.8])
def test_silence_after_the_request_is_no_proof_of_a_clean_end(
    kernel: _Kernel, later: _Later, start: Any, stopped_after_s: float | None
) -> None:
    """The kernel was free when last heard; a stop since then is late, or never arrives."""
    node = start("running")
    kernel.heard_by(node)
    kernel.say()
    kernel.arrived()
    if stopped_after_s:
        later(stopped_after_s, lambda: kernel.say(latched=True, epoch=_EPOCH + 1))
    node.note_clean_end()
    assert node.record.read_text().strip() == "running"


@pytest.fixture
def press() -> Iterator[Callable[..., None]]:
    """Send one stop as an operator does, from a ROS context of its own.

    ``press(reader=node)`` first waits until both sides have found each other: the publisher can
    find the reader before the reader finds it, and the middleware then drops the message.
    A real E-STOP is repeated for that reason; this one is sent once.
    """
    import rclpy
    from rclpy.duration import Duration
    from rclpy.qos import QoSProfile
    from std_msgs.msg import Empty

    context = rclpy.context.Context()
    rclpy.init(context=context)
    node = rclpy.create_node("test_operator", context=context)
    pub = node.create_publisher(Empty, "/openral/estop", QoSProfile(depth=10))

    def _press(*, reader: Any = None, send: bool = True) -> None:
        until = time.monotonic() + 10.0
        while reader is not None and not (
            pub.get_subscription_count() and reader._estop_sub.get_publisher_count()
        ):
            assert time.monotonic() < until, "the reasoner never found the operator"
            time.sleep(0.02)
        if send:
            pub.publish(Empty())
            assert pub.wait_for_all_acked(Duration(seconds=10)), "the stop is still on its way"

    yield _press
    node.destroy_node()
    rclpy.shutdown(context=context)


@pytest.mark.parametrize("when", ["just before", "during", "after the record", "long before"])
def test_a_stop_an_ending_kernel_never_read_is_no_clean_end(
    kernel: _Kernel, start: Any, press: Any, when: str
) -> None:
    """The kernel says free and leaves in good order: it exits with the stop in its queue."""
    node = start("running")
    kernel.heard_by(node)
    press(reader=node, send=False)
    if when == "long before":  # it was read, reset and answered since
        press()
        _spin_until(node, lambda: node._estop_heard_at_s is not None)
        node._estop_heard_at_s -= 60.0
    kernel.say()
    kernel.arrived()
    kernel.leave()
    if when == "just before":
        press()
    elif when == "during":
        press_at = threading.Timer(0.2, press)
        press_at.start()
    node.note_clean_end()
    if when == "after the record":
        assert node.record.read_text().strip() == "ended"
        press()
    node.destroy_node()
    assert node.record.read_text().strip() == ("ended" if when == "long before" else "running")


def test_no_kernel_heard_is_no_clean_end(start: Any) -> None:
    node = start("running")
    node.note_clean_end()
    assert node.record.read_text().strip() == "running"


@pytest.mark.parametrize("doing", ["a skill runs", "stopped and reset, nobody answered"])
def test_an_end_in_the_middle_of_something_is_not_clean(
    kernel: _Kernel, later: _Later, start: Any, doing: str
) -> None:
    node = start("running")
    kernel.heard_by(node)
    if doing == "a skill runs":
        node._rskill_inflight = True
    else:
        _stop_and_reset(node)
    later(0.2, lambda: kernel.say(epoch=_EPOCH + 1))
    node.note_clean_end()
    assert node.record.read_text().strip() == "running"


@pytest.mark.parametrize(
    ("latched", "then_stopped", "word"),
    [(False, False, "ended"), (True, False, "running"), (False, True, "running")],
    ids=["free", "stopped", "stopped-as-it-is-asked-to-end"],
)
def test_a_reasoner_process_asked_to_end_records_how_it_left_the_robot(
    tmp_path: Path, latched: bool, then_stopped: bool, word: str
) -> None:
    rclpy = pytest.importorskip("rclpy")
    pytest.importorskip("openral_msgs.msg")
    from lifecycle_msgs.srv import ChangeState
    from openral_msgs.msg import SafetyStatus
    from rclpy.duration import Duration
    from rclpy.executors import SingleThreadedExecutor
    from rclpy.qos import DurabilityPolicy, QoSProfile

    # Names of its own: another test on this host and domain must not answer for the reasoner,
    # nor its kernel be heard.
    name = f"reasoner_{uuid.uuid4().hex}"
    topic = f"/{name}/safety_status"
    record = tmp_path / "robot.start"
    record.write_text("running")
    log = tmp_path / "reasoner.log"
    # Before the process: a failure here would leave it running for good.
    rclpy.init()
    kernel = rclpy.create_node("test_kernel")
    reasoner = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "openral_reasoner_ros.reasoner_node",
            "--ros-args",
            *("-r", f"__node:={name}"),
            *("-r", f"/openral/safety_status:={topic}"),
            *("-p", f"start_record_file:={record}"),
        ],
        env={**os.environ, "OPENRAL_REASONER_MODEL": "qwen3.5-4b"},  # local: needs no key
        stdout=log.open("w"),
        stderr=subprocess.STDOUT,
    )
    try:
        qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        status = kernel.create_publisher(SafetyStatus, topic, qos)
        change = kernel.create_client(ChangeState, f"/{name}/change_state")
        assert change.wait_for_service(timeout_sec=60.0)
        request = ChangeState.Request()
        request.transition.id = 1  # configure
        done = change.call_async(request)
        # Not rclpy's global executor: it can keep an earlier test's context.
        executor = SingleThreadedExecutor()
        executor.add_node(kernel)
        executor.spin_until_future_complete(done, timeout_sec=60.0)
        assert done.result() is not None and done.result().success
        deadline = time.monotonic() + 30.0
        while status.get_subscription_count() == 0 and time.monotonic() < deadline:
            time.sleep(0.05)

        def _say(latched: bool, epoch: int) -> None:
            drop = SafetyStatus.DROP_EXTERNAL_ESTOP if latched else SafetyStatus.DROP_NONE
            status.publish(SafetyStatus(latched=latched, drop_reason=drop, stop_epoch=epoch))

        for _ in range(3):
            _say(latched, _EPOCH)
            time.sleep(0.3)
        assert status.wait_for_all_acked(Duration(seconds=30)), "the reasoner has every status"
        if then_stopped:  # the stop is sent, but not handled, when the request arrives
            reasoner.send_signal(signal.SIGSTOP)
            _say(True, _EPOCH + 1)
            time.sleep(0.2)
        reasoner.send_signal(signal.SIGINT)
        reasoner.send_signal(signal.SIGCONT)
        time.sleep(0.1)
        reasoner.send_signal(signal.SIGINT)  # Ctrl-C, and the launch passing it on
        while not latched and not then_stopped and reasoner.poll() is None:
            _say(False, _EPOCH)  # as the kernel does, once a second
            time.sleep(0.3)
        ended = (reasoner.wait(timeout=30.0), record.read_text().strip())
        assert ended == (0, word), log.read_text()[-4000:]
    finally:
        reasoner.kill()
        reasoner.wait()
        kernel.destroy_node()
        rclpy.shutdown()


def test_the_go_check_reads_what_the_real_kernel_writes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ros_domain: int
) -> None:
    """A kernel that starts latched never meets a go; one that ended reset and clean may."""
    import rclpy
    from openral_core.start_record import kernel_ended_stopped
    from std_srvs.srv import Trigger

    from tests.sim.safety._kernel_subprocess import (
        activate_kernel_node,
        start_kernel,
        terminate_kernel,
    )

    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path))
    record = tmp_path / "openral" / "safety" / "ur5e@unit-7.stop"
    params = {
        "n_dof": 1,
        "joint_position_min": [-0.5],
        "joint_position_max": [0.5],
        "joint_velocity_max": [3.0],
        "joint_torque_max": [5.0],
        "deadman_required": False,
        "stop_record_file": str(record),
    }
    rclpy.init()
    helper = rclpy.create_node("stop_record_reader")
    try:
        for reset in (False, True):  # a first start comes up latched, and so does the next
            name = f"kernel_{uuid.uuid4().hex[:8]}"
            kernel = start_kernel(params, name, ros_domain)
            try:
                assert activate_kernel_node(name, helper)
                assert kernel_ended_stopped("ur5e", "unit-7"), "running: a crash now is a stop"
                if reset:
                    time.sleep(0.2)  # past the cooldown
                    client = helper.create_client(Trigger, "/openral/estop_reset")
                    assert client.wait_for_service(timeout_sec=10.0)
                    done = client.call_async(Trigger.Request())
                    rclpy.spin_until_future_complete(helper, done, timeout_sec=10.0)
                    assert done.result().success
            finally:
                terminate_kernel(kernel, sigint_grace_s=10.0)
            time.sleep(0.5)  # `ros2 run` may go first
            assert kernel_ended_stopped("ur5e", "unit-7") is not reset, record.read_text()
    finally:
        helper.destroy_node()
        rclpy.shutdown()
