"""A retired rSkill stays retired across every palette re-seed until the operator re-admits it.

Issue #787. #777 retires an rSkill that ran out of GPU memory, but each re-seed rebuilt the
palette from the installed rSkills and brought it back. The reasoner now keeps a retired set
(id → reason) that every palette build leaves out. One test per re-seed trigger —
``/openral/policy_state`` gaining and losing its publisher (a HAL deactivate/activate),
``/openral/skill_registry_changed``, and a lifecycle re-configure — then the operator's
``/openral/readmit_rskills`` brings it back, and ``## RSKILLS`` in the LLM context follows.

Real fixtures (CLAUDE.md §1.11): the in-tree GR00T N1.7 BEHAVIOR-1K radio skill on the real
R1Pro, and a real ``ExecuteRskill.Result`` carrying the runner's ``gpu_out_of_memory``
evidence. Gated on ``OPENRAL_TEST_ROS_LIVE=1`` like
``test_reasoner_palette_policy_state_gate.py``::

    just ros2-build
    source install/setup.bash
    OPENRAL_TEST_ROS_LIVE=1 uv run pytest tests/integration/test_reasoner_retired_rskills.py \\
        -v -p no:launch_testing -p no:launch_ros
"""

from __future__ import annotations

import os
import pathlib
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest
from openral_core import ControllerEvidence, RSkillManifest

_LIVE_ROS = bool(os.getenv("OPENRAL_TEST_ROS_LIVE"))
_LIVE_ROS_REASON = (
    "live rclpy node construction — set OPENRAL_TEST_ROS_LIVE=1 in a clean shell "
    "and source install/setup.bash first."
)

_REPO_ROOT = pathlib.Path(__file__).parent.parent.parent
_RSKILLS = _REPO_ROOT / "rskills"
_RADIO = _RSKILLS / "gr00t-n17-b1k-turning-on-radio"
_ROBOT_YAML = _REPO_ROOT / "robots" / "r1pro" / "robot.yaml"
_SKILL_ID = "OpenRAL/rskill-gr00t_n17-r1pro-turning_on_radio"

pytestmark = pytest.mark.skipif(not _LIVE_ROS, reason=_LIVE_ROS_REASON)


class _Live:
    """A configured reasoner, the policy-state publisher's stand-in, and a helper node."""

    def __init__(self, rclpy: Any, reasoner: Any, client: Any) -> None:
        self.rclpy = rclpy
        self.reasoner = reasoner
        self.client = client  # the fake LLM: answers every tick with `wait until=operator`
        self.helper = rclpy.create_node("openral_retired_rskills_helper")
        self.hal: Any = None
        self.robot_yaml = _ROBOT_YAML

    def spin_until(self, done: Callable[[], bool], what: str, timeout_s: float = 10.0) -> None:
        deadline = time.monotonic() + timeout_s
        while not done() and time.monotonic() < deadline:
            self.rclpy.spin_once(self.reasoner, timeout_sec=0.05)
            self.rclpy.spin_once(self.helper, timeout_sec=0.05)
        assert done(), f"timed out waiting for {what}"

    def hal_up(self) -> None:
        from std_msgs.msg import Float32MultiArray

        self.hal = self.rclpy.create_node("openral_policy_state_hal_stand_in")
        self.hal.create_publisher(Float32MultiArray, "/openral/policy_state", 10)
        self.spin_until(lambda: self.reasoner._policy_state_published_at_seed, "the re-seed")

    def hal_down(self) -> None:
        self.hal.destroy_node()
        self.hal = None
        self.spin_until(lambda: not self.reasoner._policy_state_published_at_seed, "the re-seed")

    @property
    def palette(self) -> frozenset[str]:
        ids: frozenset[str] = self.reasoner._palette.execute_rskill_ids
        return ids

    def context(self) -> str:
        text: str = self.reasoner._renderer.render(world_state=None)
        return text

    def readmit(self) -> Any:
        from std_srvs.srv import Trigger

        client = self.helper.create_client(Trigger, "/openral/readmit_rskills")
        assert client.wait_for_service(timeout_sec=5.0)
        future = client.call_async(Trigger.Request())
        self.spin_until(future.done, "the re-admit reply")
        return future.result()


def _config_error_result() -> Any:
    """The runner's reply for a wrapped-ROS server not up in time (a restarting Nav2)."""
    from openral_msgs.action import ExecuteRskill

    result = ExecuteRskill.Result()
    result.success = False
    result.failure_kind = ExecuteRskill.Result.FAILURE_CONFIG_ERROR
    result.failure_reason = "ROSConfigError: action server not available after 15.0 s"
    return result


def _oom_result() -> Any:
    from openral_msgs.action import ExecuteRskill

    result = ExecuteRskill.Result()
    result.success = False
    result.failure_kind = ExecuteRskill.Result.FAILURE_RUNTIME_ERROR
    result.failure_reason = "ROSGPUMemoryError: CUDA out of memory loading the policy"
    result.evidence_json = ControllerEvidence(
        controller_name="rskill_runner", state="gpu_out_of_memory"
    ).model_dump_json()
    return result


@pytest.fixture
def live(
    require_policy_runtime: Callable[[RSkillManifest], None],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> Iterator[_Live]:
    """The radio skill admitted (policy state published), then retired for a GPU OOM."""
    monkeypatch.delenv("OPENRAL_RSKILLS", raising=False)  # no declared set: every match
    require_policy_runtime(RSkillManifest.from_yaml(str(_RADIO / "rskill.yaml")))
    rclpy = pytest.importorskip("rclpy")
    pytest.importorskip("openral_msgs.msg")
    pytest.importorskip("std_srvs.srv")
    from openral_core import WaitTool
    from openral_reasoner_ros import ReasonerNode

    from tests.integration.fakes.fake_llm import FakeToolUseClient

    robot_yaml = tmp_path / "robot.yaml"  # a link, so a test can take the manifest away
    robot_yaml.symlink_to(_ROBOT_YAML)
    rclpy.init(
        args=[
            "--ros-args",
            "-p",
            f"robot_yaml:={robot_yaml}",
            "-p",
            "grasp_target_voxel_m:=0.05",
            "-p",
            f"rskill_search_paths:=[{_RSKILLS}]",
        ],
    )
    env = None
    try:
        client = FakeToolUseClient(
            selector=lambda _context, _palette: WaitTool(until="operator", timeout_s=120.0)
        )
        reasoner = ReasonerNode(tick_hz=2.0, client=client)
        reasoner.trigger_configure()
        env = _Live(rclpy, reasoner, client)
        env.robot_yaml = robot_yaml
        env.hal_up()
        assert _SKILL_ID in env.palette, "the radio skill must be admitted before it is retired"
        assert "## RSKILLS" not in env.context(), "no set, nothing retired: context unchanged"

        reasoner._retire_if_unavailable(_SKILL_ID, _oom_result())
        assert _SKILL_ID not in env.palette
        assert f"{_SKILL_ID} (gpu_out_of_memory)" in env.context()
        yield env
    finally:
        if env is not None:
            if env.hal is not None:
                env.hal.destroy_node()
            env.helper.destroy_node()
            env.reasoner.destroy_node()
        rclpy.shutdown()


def test_policy_state_publisher_toggle_keeps_it_retired(live: _Live) -> None:
    live.hal_down()
    live.hal_up()  # without the retired set this re-seed re-admits it
    assert _SKILL_ID not in live.palette
    assert f"{_SKILL_ID} (gpu_out_of_memory)" in live.context()


def test_skill_registry_changed_keeps_it_retired(live: _Live) -> None:
    from std_msgs.msg import Empty

    live.reasoner._on_skill_registry_changed(Empty())  # the topic's subscription callback
    assert _SKILL_ID not in live.palette
    assert f"{_SKILL_ID} (gpu_out_of_memory)" in live.context()


def test_reconfigure_keeps_it_retired(live: _Live) -> None:
    live.reasoner.trigger_cleanup()
    live.reasoner.trigger_configure()
    assert _SKILL_ID not in live.palette
    assert f"{_SKILL_ID} (gpu_out_of_memory)" in live.context()


def test_operator_readmit_brings_it_back(live: _Live) -> None:
    reply = live.readmit()
    assert reply.success and _SKILL_ID in reply.message
    assert _SKILL_ID in live.palette
    assert "## RSKILLS" not in live.context(), "nothing retired and no set: section gone"
    # The re-admitted skill is retirable again, and a second re-admit is a no-op.
    live.reasoner._retire_if_unavailable(_SKILL_ID, _oom_result())
    assert _SKILL_ID not in live.palette
    live.readmit()
    assert live.readmit().message == "re-admitted: (none retired)"


def test_a_skill_already_dropped_by_a_reseed_is_still_retired(live: _Live) -> None:
    """A re-seed drops the skill mid-goal, then its result is an OOM: it is retired anyway."""
    assert live.readmit().success
    live.hal_down()
    assert _SKILL_ID not in live.palette
    live.reasoner._retire_if_unavailable(_SKILL_ID, _oom_result())
    live.hal_up()
    assert _SKILL_ID not in live.palette
    assert f"{_SKILL_ID} (gpu_out_of_memory)" in live.context()


def test_readmit_keeps_the_retirement_when_the_palette_cannot_be_rebuilt(live: _Live) -> None:
    live.robot_yaml.unlink()
    reply = live.readmit()
    assert not reply.success and "still retired" in reply.message
    assert f"{_SKILL_ID} (gpu_out_of_memory)" in live.context()
    live.robot_yaml.symlink_to(_ROBOT_YAML)
    assert live.readmit().success
    assert _SKILL_ID in live.palette


def test_readmit_wakes_the_reasoner(live: _Live) -> None:
    """A re-admit reaches the LLM through a `wait until=operator` (seen live, #825)."""
    from openral_msgs.msg import PromptStamped

    live.reasoner.trigger_activate()
    prompts = live.helper.create_publisher(PromptStamped, "/openral/prompt", 10)
    prompt = PromptStamped(text="turn on the radio", metadata_json='{"priority": 100}')

    def asked() -> bool:  # re-published until discovery delivers it
        if live.client.calls == 0:
            prompts.publish(prompt)
        return bool(live.client.calls >= 1)

    live.spin_until(asked, "the prompt's tick")
    waiting = live.client.calls
    deadline = time.monotonic() + 2.0  # four 2 Hz periods: the wait holds every one
    while time.monotonic() < deadline:
        live.rclpy.spin_once(live.reasoner, timeout_sec=0.05)
    assert live.client.calls == waiting, "the model waits for the operator"
    assert live.readmit().success
    live.spin_until(lambda: live.client.calls > waiting, "the re-admit tick")
    assert "(readmit_rskills)" in live.client.traces[-1].context_text


def test_skill_registry_changed_lifts_a_config_error_retirement(live: _Live) -> None:
    """A config error (Nav2 restarting, weights fixed) clears on a registry change; OOM stays."""
    from std_msgs.msg import Empty

    assert live.readmit().success
    live.reasoner._retire_if_unavailable(_SKILL_ID, _config_error_result())
    assert f"{_SKILL_ID} (FAILURE_CONFIG_ERROR)" in live.context()
    live.hal_down()
    live.hal_up()  # an incidental re-seed keeps it retired
    assert _SKILL_ID not in live.palette
    live.reasoner._on_skill_registry_changed(Empty())
    assert _SKILL_ID in live.palette
    assert "## RSKILLS" not in live.context()


def test_readmit_of_a_skill_a_filter_drops_says_none(live: _Live) -> None:
    live.hal_down()  # its policy-state publisher is gone: the re-seed cannot admit it
    reply = live.readmit()
    assert reply.success
    assert reply.message.startswith("re-admitted: (none); not in the palette now")
    assert _SKILL_ID in reply.message


def test_rskills_block_lists_only_the_actuating_declared_skills(live: _Live) -> None:
    """A listed detector is never a tool, so ## RSKILLS does not show it as declared."""
    from std_msgs.msg import Empty

    locator = "OpenRAL/rskill-omdet_turbo-any-locator"
    live.reasoner._allowed_rskill_ids = frozenset({_SKILL_ID.casefold(), locator.casefold()})
    live.reasoner._on_skill_registry_changed(Empty())
    context = live.context()
    assert f"robot's rSkill set: {_SKILL_ID}\n" in context
    assert locator.casefold() not in context.casefold()


def test_a_refused_dispatch_says_retired_only_for_a_retired_skill(live: _Live) -> None:
    """A stale plan naming a skill outside the palette: retired, or merely not up now."""
    from openral_core import ExecuteRskillTool

    live.reasoner._dispatch_execute_rskill(ExecuteRskillTool(rskill_id=_SKILL_ID), traceparent=None)
    assert f"refused: skill {_SKILL_ID} was retired (gpu_out_of_memory)" in live.context()
    assert live.readmit().success
    live.hal_down()  # a runtime filter drops it; nothing retired it
    live.reasoner._dispatch_execute_rskill(ExecuteRskillTool(rskill_id=_SKILL_ID), traceparent=None)
    assert f"refused: skill {_SKILL_ID} is not available now" in live.context()
