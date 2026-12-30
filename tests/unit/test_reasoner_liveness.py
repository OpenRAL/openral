"""The reasoner never waits forever (aisle m25-m27, 2026-12-07).

``ReasonerNode._check_liveness`` on a stand-in node: a goal whose runner left the graph
fails as lost, an unanswered operator question abandons the active task, and a latch
nobody resets ends the mission as blocked. ``abandon_task`` advances the mission.
"""

from __future__ import annotations

from types import MethodType, SimpleNamespace
from typing import Any

import pytest

pytest.importorskip("rclpy")
pytest.importorskip("openral_msgs.msg")

from openral_core import AbandonTaskTool
from openral_reasoner.mission import MissionState
from openral_reasoner.operator_hold import OperatorHold
from openral_reasoner_ros.reasoner_node import ReasonerNode


def _node(
    tasks: list[str], *, reply_s: float = 60.0, graph_clock: dict[str, float] | None = None
) -> Any:
    graph = graph_clock if graph_clock is not None else {"t": 0.0}
    mission = MissionState(tasks)
    advanced: list[str] = []
    notes: list[str] = []

    def advance_mission(*, done: bool, verdict: str) -> Any:
        assert not done
        advanced.append(verdict)
        mission.abandon_active(verdict)
        return mission.active()

    renderer = SimpleNamespace(
        mission=mission,
        awaiting_operator=None,
        safety_latched=False,
        safety_needs_restart=False,
        operator_hold=OperatorHold(),
        advance_mission=advance_mission,
    )
    params = {
        "operator_reply_timeout_s": reply_s,
        "inflight_grace_s": 120.0,
        "use_sim_time": graph_clock is not None,
    }
    log = SimpleNamespace(warning=notes.append, error=notes.append, info=notes.append)
    node: Any = SimpleNamespace(
        _renderer=renderer,
        _active_rskill_goal=None,
        _rskill_inflight=False,
        _query_scene_call=None,
        _active_dispatch_generation=None,
        _execute_rskill_client=None,
        _liveness_goal=None,
        _runner_gone_since=None,
        _operator_wait_since=None,
        _latched_since=None,
        _core=None,
        get_parameter=lambda name: SimpleNamespace(value=params[name]),
        get_logger=lambda: log,
        get_clock=lambda: SimpleNamespace(
            now=lambda: SimpleNamespace(nanoseconds=int(graph["t"] * 1e9))
        ),
        _persist_ladder_state=lambda: None,
        _emit_mission_complete=lambda *_a, **_k: notes.append("mission_complete"),
        _on_tick=lambda **_k: None,
        _note_outcome=lambda tool, summary, **_k: notes.append(f"{tool}: {summary}"),
    )
    for name in (
        "_check_liveness",
        "_check_inflight_goal",
        "_abandon_and_advance",
        "_dispatch_abandon_task",
    ):
        setattr(node, name, MethodType(getattr(ReasonerNode, name), node))
    node.advanced, node.notes = advanced, notes
    return node


def test_an_unanswered_operator_question_abandons_the_active_task(monkeypatch: Any) -> None:
    clock = {"t": 100.0}
    monkeypatch.setattr("time.monotonic", lambda: clock["t"])
    node = _node(["restock x1", "restock x2"])
    node._renderer.awaiting_operator = "straighten the carton?"
    node._check_liveness()
    clock["t"] += 59.0
    node._check_liveness()
    assert node.advanced == []  # inside the budget
    clock["t"] += 2.0
    node._check_liveness()
    assert len(node.advanced) == 1 and "no operator reply" in node.advanced[0]
    assert node._renderer.awaiting_operator is None
    assert node._renderer.mission.active().text == "restock x2"


def test_a_latch_nobody_resets_ends_the_mission_as_blocked(monkeypatch: Any) -> None:
    clock = {"t": 0.0}
    monkeypatch.setattr("time.monotonic", lambda: clock["t"])
    node = _node(["a", "b", "c"])
    node._renderer.safety_latched = True
    node._check_liveness()
    clock["t"] += 61.0
    node._check_liveness()
    assert len(node.advanced) == 3 and all(v.startswith("blocked") for v in node.advanced)
    assert node._renderer.mission.active() is None


def test_a_mission_ended_by_a_dead_launch_names_the_restart(monkeypatch: Any) -> None:
    clock = {"t": 0.0}
    monkeypatch.setattr("time.monotonic", lambda: clock["t"])
    node = _node(["a"])
    node._renderer.safety_latched = node._renderer.safety_needs_restart = True
    node._check_liveness()
    clock["t"] += 61.0
    node._check_liveness()
    (verdict,) = node.advanced
    assert verdict.startswith("blocked") and "start it again" in verdict
    assert "resets" not in verdict


def test_a_reset_no_operator_follows_up_ends_the_mission_as_blocked(monkeypatch: Any) -> None:
    clock = {"t": 0.0}
    monkeypatch.setattr("time.monotonic", lambda: clock["t"])
    node = _node(["a", "b"])
    hold = node._renderer.operator_hold
    hold.note_status(latched=True, jogging=False, stop_epoch=7)
    hold.note_status(latched=False, jogging=False, stop_epoch=7)
    node._renderer.awaiting_operator = "send a prompt to continue"
    node._check_liveness()
    clock["t"] += 59.0
    node._check_liveness()
    assert node.advanced == []  # still held, still in memory
    clock["t"] += 2.0
    node._check_liveness()
    assert len(node.advanced) == 2
    assert all("no operator prompt" in v for v in node.advanced), node.advanced
    assert hold.held, "a timeout must not release the hold"


def test_zero_budget_waits_forever(monkeypatch: Any) -> None:
    clock = {"t": 0.0}
    monkeypatch.setattr("time.monotonic", lambda: clock["t"])
    node = _node(["a"], reply_s=0.0)
    node._renderer.safety_latched = True
    node._renderer.awaiting_operator = "?"
    node._check_liveness()
    clock["t"] += 1e6
    node._check_liveness()
    assert node.advanced == []


def test_a_goal_whose_runner_left_the_graph_fails_as_lost(monkeypatch: Any) -> None:
    clock = {"t": 0.0}
    monkeypatch.setattr("time.monotonic", lambda: clock["t"])
    node = _node(["drive"])
    lost: list[str] = []
    node._fail_inflight_goal = lost.append
    node._active_rskill_goal = (
        SimpleNamespace(goal_id=SimpleNamespace(uuid=b"g1")),
        SimpleNamespace(rskill_id="nav"),
        None,
    )
    node._execute_rskill_client = SimpleNamespace(server_is_ready=lambda: False)
    node._check_liveness()
    clock["t"] += 4.0
    node._check_liveness()
    assert lost == []
    clock["t"] += 2.0
    node._check_liveness()
    assert len(lost) == 1 and "left the graph" in lost[0]


def test_abandon_task_advances_and_is_refused_mid_skill() -> None:
    node = _node(["a", "b"])
    node._active_rskill_goal = object()
    node._dispatch_abandon_task(AbandonTaskTool(reason="fell out of reach"), traceparent=None)
    assert node.advanced == [] and "still running" in node.notes[-1]
    node._active_rskill_goal = None
    node._dispatch_abandon_task(AbandonTaskTool(reason="fell out of reach"), traceparent=None)
    assert node.advanced == ["abandoned by the reasoner: fell out of reach"]
    assert node._renderer.mission.active().text == "b"


def test_the_operator_wait_counts_only_idle_time(monkeypatch: Any) -> None:
    """A statement followed by a skill is not a question left hanging."""
    clock = {"t": 0.0}
    monkeypatch.setattr("time.monotonic", lambda: clock["t"])
    node = _node(["a", "b"])
    node._renderer.awaiting_operator = "starting the restock"
    node._check_liveness()
    node._active_rskill_goal = (
        SimpleNamespace(goal_id=SimpleNamespace(uuid=b"g1")),
        SimpleNamespace(rskill_id="nav", patience_s=0.0),
        None,
    )
    node._palette = SimpleNamespace(skill=lambda _id: None)
    node._effective_patience_s = lambda _call: 0.0
    clock["t"] += 120.0
    node._check_liveness()  # a skill ran the whole time
    node._active_rskill_goal = None
    node._check_liveness()
    clock["t"] += 59.0
    node._check_liveness()
    assert node.advanced == []
    node._renderer.awaiting_operator = "which carton next?"  # a new question: a new wait
    clock["t"] += 30.0
    node._check_liveness()
    assert node.advanced == []
    clock["t"] += 61.0
    node._check_liveness()
    assert len(node.advanced) == 1 and "which carton next?" in node.advanced[0]


def test_a_goal_budget_is_spent_on_the_graph_clock(monkeypatch: Any) -> None:
    """A sim slower than real time does not fail a healthy goal as lost."""
    wall = {"t": 0.0}
    graph = {"t": 0.0}
    monkeypatch.setattr("time.monotonic", lambda: wall["t"])
    node = _node(["pick"], graph_clock=graph)
    lost: list[str] = []
    node._fail_inflight_goal = lost.append
    node._active_rskill_goal = (
        SimpleNamespace(goal_id=SimpleNamespace(uuid=b"g1")),
        SimpleNamespace(rskill_id="pick"),
        None,
    )
    node._execute_rskill_client = SimpleNamespace(server_is_ready=lambda: True)
    node._effective_patience_s = lambda _call: 60.0
    node._palette = SimpleNamespace(skill=lambda _id: None)
    node._check_liveness()
    wall["t"] += 1000.0  # the sim at a tenth of real time
    graph["t"] += 100.0
    node._check_liveness()
    assert lost == []
    graph["t"] += 81.0  # 60 s budget + 120 s grace on the graph clock
    node._check_liveness()
    assert len(lost) == 1 and "budget 60s" in lost[0]


def test_a_latch_blocks_each_mission_after_its_own_full_wait(monkeypatch: Any) -> None:
    clock = {"t": 0.0}
    monkeypatch.setattr("time.monotonic", lambda: clock["t"])
    node = _node(["a"])
    node._renderer.safety_latched = True
    node._check_liveness()
    clock["t"] += 61.0
    node._check_liveness()
    assert node._renderer.mission.active() is None
    node._renderer.mission = MissionState(["next"])
    clock["t"] += 1.0
    node._check_liveness()
    assert node._renderer.mission.active() is not None, "a new mission waits its own budget"


def test_a_query_scene_answer_that_never_comes_back_does_not_block_the_next(
    monkeypatch: Any,
) -> None:
    from openral_core import QuerySceneTool

    clock = {"t": 0.0}
    monkeypatch.setattr("time.monotonic", lambda: clock["t"])
    node = _node(["a"])
    asked: list[str] = []
    node._query_scene_pending = "is the carton on the shelf?"
    node._query_scene_asked_at = 0.0
    node._query_scene_by_reasoner = True
    node._answer_query_scene_self = lambda call, **_k: asked.append(call.question)
    node._dispatch_query_scene = MethodType(ReasonerNode._dispatch_query_scene, node)
    call = QuerySceneTool(question="where is carton 2?", camera="head")
    node._dispatch_query_scene(call, traceparent=None)
    assert asked == [] and "still on its way" in node.notes[-1]
    clock["t"] += 121.0
    node._dispatch_query_scene(call, traceparent=None)
    assert asked == ["where is carton 2?"]


def test_off_sim_time_a_goal_budget_runs_on_the_monotonic_clock(monkeypatch: Any) -> None:
    """A real robot: the node clock is the NTP-stepped system clock and times nothing."""
    wall = {"t": 0.0}
    monkeypatch.setattr("time.monotonic", lambda: wall["t"])
    node = _node(["pick"])  # use_sim_time false; the stub's node clock stays at 0
    lost: list[str] = []
    node._fail_inflight_goal = lost.append
    node._active_rskill_goal = (
        SimpleNamespace(goal_id=SimpleNamespace(uuid=b"g1")),
        SimpleNamespace(rskill_id="pick"),
        None,
    )
    node._execute_rskill_client = SimpleNamespace(server_is_ready=lambda: True)
    node._effective_patience_s = lambda _call: 60.0
    node._palette = SimpleNamespace(skill=lambda _id: None)
    node._check_liveness()
    wall["t"] += 181.0
    node._check_liveness()
    assert len(lost) == 1


def test_a_late_answer_to_an_expired_question_keeps_the_newer_one_pending() -> None:
    """Question A expired and was asked again, word for word: the first A's late answer must
    not open the second's gate (the gate is held by the call, not its text)."""
    from openral_core import QuerySceneTool

    node = _node(["a"])
    node._settle_query_scene = MethodType(ReasonerNode._settle_query_scene, node)
    first = QuerySceneTool(question="is the carton on the shelf?")
    second = QuerySceneTool(question="is the carton on the shelf?")
    node._query_scene_pending, node._query_scene_call = second.question, second
    node._settle_query_scene(first)  # late
    assert node._query_scene_pending == "is the carton on the shelf?"
    node._settle_query_scene(second)
    assert node._query_scene_pending is None and node._query_scene_call is None


def test_abandon_task_is_refused_while_a_dispatch_is_still_being_sent() -> None:
    """Server discovery or peer eviction: in flight with no goal handle yet. Abandoning then
    would leave the pending dispatch to go out for the next task."""
    node = _node(["a", "b"])
    node._rskill_inflight = True
    node._dispatch_abandon_task(AbandonTaskTool(reason="stuck"), traceparent=None)
    assert node.advanced == [] and "still running" in node.notes[-1]


def test_a_long_jog_does_not_use_up_the_operators_wait(monkeypatch: Any) -> None:
    """The wait runs from when a prompt can end the hold, not from the stop."""
    clock = {"t": 0.0}
    monkeypatch.setattr("time.monotonic", lambda: clock["t"])
    node = _node(["a", "b"])
    hold = node._renderer.operator_hold
    hold.note_status(latched=True, jogging=False, stop_epoch=7)
    node._renderer.safety_latched = True
    node._check_liveness()
    clock["t"] += 50.0
    hold.note_status(latched=False, jogging=True, stop_epoch=7)
    node._renderer.safety_latched = False
    for _ in range(4):
        node._check_liveness()
        clock["t"] += 50.0
    assert node.advanced == [], "no prompt could have released the hold during the jog"
    hold.note_status(latched=False, jogging=False, stop_epoch=7)  # Done
    node._check_liveness()
    clock["t"] += 59.0
    node._check_liveness()
    assert node.advanced == []
    clock["t"] += 2.0
    node._check_liveness()
    assert len(node.advanced) == 2
