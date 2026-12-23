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
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

pytestmark = pytest.mark.skipif(
    not os.getenv("OPENRAL_TEST_ROS_LIVE"),
    reason="live rclpy node: set OPENRAL_TEST_ROS_LIVE=1 and source install/setup.bash",
)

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
            SafetyStatus(drop_reason=SafetyStatus.DROP_NONE, stop_epoch=_EPOCH)
        )
        yield reasoner
        reasoner.destroy_node()
    finally:
        rclpy.shutdown()


def _status(node: Any, *, latched: bool, drop: str, epoch: int) -> None:
    from openral_msgs.msg import SafetyStatus

    node._on_safety_status(
        SafetyStatus(latched=latched, drop_reason=getattr(SafetyStatus, drop), stop_epoch=epoch)
    )


def _cleared(node: Any, reason: str, epoch: int) -> None:
    from openral_msgs.msg import EstopCleared

    node._on_estop_cleared(EstopCleared(stop_epoch=epoch, reason=reason))


def _prompt(node: Any, text: str, source: str = "dashboard") -> None:
    from openral_msgs.msg import PromptStamped

    msg = PromptStamped(text=text)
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


def test_a_plain_new_goal_after_a_stop_replaces_the_mission(node: Any) -> None:
    node._renderer.mission.record_attempt(rskill_id=_SKILL)
    _status(node, latched=True, drop="DROP_EXTERNAL_ESTOP", epoch=_EPOCH + 1)
    _prompt(node, "then stack the plates")  # said while stopped
    _status(node, latched=False, drop="DROP_NONE", epoch=_EPOCH + 1)
    assert '"pick the cube' in (node._renderer.awaiting_operator or ""), "say what continue means"
    _prompt(node, "put everything down and go home")
    assert not node._renderer.operator_hold.held
    [task] = node._renderer.mission.tasks
    assert task.text == "put everything down and go home"
    assert [p.text for p in node._renderer.prompts] == ["put everything down and go home"]


@pytest.mark.parametrize("text", ["ok", "no", "don't continue", "continue with the red one"])
def test_an_unclear_reply_after_a_stop_moves_nothing_and_asks_again(node: Any, text: str) -> None:
    _stop_and_reset(node)
    _prompt(node, text)
    assert node._renderer.operator_hold.held
    assert node._renderer.mission.active().text.startswith("pick the cube")
    assert text in (node._renderer.awaiting_operator or "")
    _prompt(node, "Continue.")
    assert not node._renderer.operator_hold.held
    assert node._renderer.mission.active().text.startswith("pick the cube")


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
