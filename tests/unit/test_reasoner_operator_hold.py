"""After a stop, nothing is dispatched until the operator speaks again.

The real ``ReasonerCore`` and ``ContextRenderer`` on a real palette (Franka and SmolVLA
LIBERO manifests); only the LLM is scripted (the process boundary, CLAUDE.md 1.11). The
node's half (topics to ``OperatorHold``) is
``tests/integration/test_reasoner_operator_hold_live.py``.
"""

from __future__ import annotations

from pathlib import Path
from typing import cast, get_args

import pytest
from openral_core import (
    ClearHoldTool,
    EmitPromptTool,
    ExecuteRskillTool,
    LifecycleTransitionTool,
    ReasonerToolCall,
    RobotDescription,
    RSkillManifest,
    WaitTool,
)
from openral_reasoner.context import (
    ContextRenderer,
    PromptRecord,
    SafetyStateRecord,
)
from openral_reasoner.core import PreparedTick, ReasonerCore, ReasonerTickResult
from openral_reasoner.mission import MissionState
from openral_reasoner.operator_hold import OperatorHold
from openral_reasoner.palette import build_tool_palette
from pydantic import BaseModel

from tests.integration.fakes.fake_llm import FakeToolUseClient

_ROOT = Path(__file__).resolve().parents[2]
_EPOCH = 1_765_000_000_000_000


class _Rig:
    """A core and a renderer fed the way ``ReasonerNode`` feeds them."""

    def __init__(self) -> None:
        self.now = 100.0
        self.epoch = _EPOCH
        robot = RobotDescription.from_yaml(str(_ROOT / "robots/franka_panda/robot.yaml"))
        skill = RSkillManifest.from_yaml(str(_ROOT / "rskills/smolvla-libero/rskill.yaml"))
        self.palette = build_tool_palette(
            installed_skills=[skill], robot_capabilities=robot.capabilities
        )
        self.act: ReasonerToolCall = ExecuteRskillTool(rskill_id=skill.name, prompt="pick the cube")
        self.client = FakeToolUseClient(selector=lambda *_a, **_k: self.act)
        self.core = ReasonerCore(client=self.client, min_interval_s=0.0, clock=lambda: self.now)
        self.renderer = ContextRenderer(now_ns=lambda: int(self.now * 1e9))
        self.renderer.set_mission(MissionState.from_prompt("pick the cube. then wave"))
        self.status(latched=False)

    def status(self, *, latched: bool, jogging: bool = False) -> None:
        self.renderer.operator_hold.note_status(
            latched=latched, jogging=jogging, stop_epoch=self.epoch
        )
        self.renderer.set_safety_status(
            SafetyStateRecord(
                latched=latched,
                reason="kind_collision" if latched else "",
                stamp_ns=int(self.now * 1e9),
            )
        )

    def stop(self) -> None:
        self.epoch += 1
        self.status(latched=True)

    def cleared(self, reason: str = "estop_reset") -> None:
        self.renderer.operator_hold.note_release(stop_epoch=self.epoch, reason=reason)
        self.renderer.clear_failures()
        self.core.reset_kind_streak()

    def reset(self) -> None:
        self.status(latched=False)
        self.cleared()

    def prompt(self, text: str = "carry on") -> bool:
        released = self.renderer.operator_hold.release()
        self.renderer.append_prompt(PromptRecord(text=text, metadata_json="", stamp_ns=1))
        return released

    def prepare(self, *, force: bool = False) -> PreparedTick | ReasonerTickResult:
        self.now += 5.0
        return self.core.prepare_tick(
            world_state=None, renderer=self.renderer, palette=self.palette, force=force
        )

    def tick(self, *, force: bool = False) -> ReasonerTickResult:
        self.now += 5.0
        return self.core.tick(
            world_state=None, renderer=self.renderer, palette=self.palette, force=force
        )


@pytest.mark.parametrize("force", [False, True], ids=["timer", "event"])
def test_a_reset_resumes_nothing_until_the_operator_prompts(force: bool) -> None:
    rig = _Rig()
    rig.stop()
    rig.reset()
    for _ in range(3):
        result = rig.tick(force=force)
        assert result.tool_call is None
        assert result.suppressed_reason == "operator_hold"
    assert rig.client.calls == 0
    mission = rig.renderer.mission
    assert mission is not None and mission.active() is not None, "the mission must be kept"

    assert rig.prompt()
    assert rig.tick(force=True).tool_call == rig.act


def test_a_plan_made_before_the_stop_is_dropped() -> None:
    """The call returns while latched, after the reset, and after the operator's prompt."""
    for until in ("stop", "reset", "prompt"):
        rig = _Rig()
        prep = rig.prepare(force=True)
        assert isinstance(prep, PreparedTick)
        rig.stop()
        if until != "stop":
            rig.reset()
        if until == "prompt":
            assert rig.prompt()
        result = rig.core.finish_tick(prep, call=rig.act)
        assert result.tool_call is None, until
        assert result.suppressed_reason == "stopped_in_flight", until


def test_a_plan_made_on_a_latched_stop_is_dropped_after_the_operator_resumes() -> None:
    rig = _Rig()
    rig.stop()
    prep = rig.prepare(force=True)  # the Tier-A tick that tells the model of the stop
    assert isinstance(prep, PreparedTick)
    rig.reset()
    assert rig.prompt()
    assert rig.core.finish_tick(prep, call=rig.act).tool_call is None
    assert rig.renderer.prompts, "the operator's prompt must still be pending"


def test_on_a_latched_stop_the_model_may_speak_but_not_move() -> None:
    rig = _Rig()
    rig.stop()
    assert rig.tick(force=True).suppressed_reason == "operator_hold"
    say = EmitPromptTool(target_topic="/openral/prompt", text="Stopped: please check the arm.")
    rig.act = say
    assert rig.tick(force=True).tool_call == say


_MAY_WHILE_HELD = {
    "emit_prompt",
    "wait",
    "query_scene",
    "query_task_progress",
    "memory_search",
    "memory_write",
}


@pytest.mark.parametrize("tool", get_args(get_args(ReasonerToolCall)[0]), ids=lambda t: t.__name__)
def test_a_held_robot_takes_only_the_named_tools(tool: type[BaseModel]) -> None:
    """Every variant of the union, so a new tool is refused until someone names it."""
    name = tool.model_fields["tool"].default
    rig = _Rig()
    rig.stop()
    prep = rig.prepare(force=True)
    assert isinstance(prep, PreparedTick)
    # Only the tag decides; the other fields differ per tool.
    call = _say() if name == "emit_prompt" else tool.model_construct(tool=name)
    call = cast(ReasonerToolCall, call)
    result = rig.core.finish_tick(prep, call=call)
    if name in _MAY_WHILE_HELD:
        assert not result.suppressed_reason and result.tool_call == call
    else:
        assert result.suppressed_reason == "operator_hold" and result.tool_call is None


def _say(text: str = "Stopped: please check the arm.") -> EmitPromptTool:
    return EmitPromptTool(target_topic="/openral/prompt", text=text)


def test_the_first_answer_about_a_stop_reaches_the_operator() -> None:
    """The failure trigger opens the tick; the status that arms the hold lands during it."""
    rig = _Rig()
    prep = rig.prepare(force=True)
    assert isinstance(prep, PreparedTick)
    rig.stop()
    assert rig.core.finish_tick(prep, call=_say()).tool_call == _say()
    assert rig.tick(force=True).suppressed_reason == "operator_hold", "still no motion"


@pytest.mark.parametrize(
    "call",
    [
        LifecycleTransitionTool(node="nav", transition="activate"),
        ClearHoldTool(object_id="cube", reason="the hand is empty"),
        WaitTool(until="timeout", timeout_s=300.0),  # would mute the model about the stop
    ],
    ids=lambda c: c.tool,
)
def test_what_a_stop_in_flight_still_drops(call: ReasonerToolCall) -> None:
    rig = _Rig()
    prep = rig.prepare(force=True)
    assert isinstance(prep, PreparedTick)
    rig.stop()
    assert rig.core.finish_tick(prep, call=call).suppressed_reason == "stopped_in_flight"


@pytest.mark.parametrize("later", ["reset", "prompt", "second stop", "stop after the prompt"])
def test_words_about_an_older_situation_are_dropped(later: str) -> None:
    rig = _Rig()
    prep = rig.prepare(force=True)
    assert isinstance(prep, PreparedTick)
    rig.stop()
    rig.reset()
    if later == "second stop":
        rig.stop()
    elif later != "reset":
        assert rig.prompt()
        if later == "stop after the prompt":
            rig.stop()
    assert rig.core.finish_tick(prep, call=_say()).suppressed_reason == "stopped_in_flight"


def test_a_prompt_during_the_latch_does_not_pre_authorise_motion() -> None:
    rig = _Rig()
    rig.stop()
    assert not rig.prompt("go")
    rig.reset()
    assert rig.tick(force=True).suppressed_reason == "operator_hold"
    assert rig.prompt("now go")
    assert rig.tick(force=True).tool_call == rig.act


def test_jog_start_and_done_keep_the_hold() -> None:
    rig = _Rig()
    rig.stop()
    rig.cleared(reason="jog_start")
    rig.status(latched=False, jogging=True)
    assert rig.tick().suppressed_reason == "operator_hold"
    assert not rig.prompt("go"), "a prompt while the operator jogs must not resume"
    rig.status(latched=False)  # Done
    assert rig.tick(force=True).suppressed_reason == "operator_hold"
    assert rig.prompt()
    assert rig.tick(force=True).tool_call == rig.act


def test_a_pending_wait_or_llm_retry_does_not_get_through_the_hold() -> None:
    rig = _Rig()
    rig.act = WaitTool(until="timeout", timeout_s=10.0)
    assert rig.tick(force=True).tool_call == rig.act
    rig.stop()
    rig.reset()
    rig.now += 60.0
    assert rig.tick().suppressed_reason == "operator_hold"


def test_a_stop_seen_only_through_its_release_or_count_still_holds() -> None:
    rig = _Rig()
    rig.epoch += 1  # stopped and reset between two statuses
    rig.status(latched=False)
    assert rig.renderer.operator_hold.held

    rig = _Rig()
    rig.epoch += 1  # the release overtakes the status
    rig.cleared()
    assert rig.renderer.operator_hold.held


def test_the_topics_may_arrive_in_any_order_around_the_prompt() -> None:
    rig = _Rig()
    rig.stop()
    rig.status(latched=False)
    assert rig.prompt()
    rig.cleared()  # late: this stop is already released
    assert not rig.renderer.operator_hold.held


def test_a_reasoner_started_during_a_jog_holds() -> None:
    """A jog only opens from a stop, which this process did not see."""
    hold = OperatorHold()
    assert hold.note_status(latched=False, jogging=True, stop_epoch=_EPOCH)
    assert not hold.release()
    assert not hold.note_status(latched=False, jogging=False, stop_epoch=_EPOCH)  # Done
    assert hold.releasable


def test_a_reset_with_nothing_latched_holds_nothing() -> None:
    hold = OperatorHold()
    hold.note_release(stop_epoch=_EPOCH, reason="not_latched")  # before any status
    assert not hold.held
    rig = _Rig()
    rig.cleared(reason="not_latched")
    assert not rig.renderer.operator_hold.held
