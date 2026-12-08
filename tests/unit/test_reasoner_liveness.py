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
from openral_reasoner_ros.reasoner_node import ReasonerNode


def _node(tasks: list[str], *, reply_s: float = 60.0) -> Any:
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
        advance_mission=advance_mission,
    )
    params = {"operator_reply_timeout_s": reply_s, "inflight_grace_s": 120.0}
    log = SimpleNamespace(warning=notes.append, error=notes.append, info=notes.append)
    node: Any = SimpleNamespace(
        _renderer=renderer,
        _active_rskill_goal=None,
        _active_dispatch_generation=None,
        _execute_rskill_client=None,
        _liveness_goal=None,
        _runner_gone_since=None,
        _operator_wait_since=None,
        _latched_since=None,
        _core=None,
        get_parameter=lambda name: SimpleNamespace(value=params[name]),
        get_logger=lambda: log,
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
