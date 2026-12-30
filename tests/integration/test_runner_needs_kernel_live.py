"""On a real robot the skill runner refuses every goal until a live, unstopped kernel is heard.

Real ``rskill_runner_node`` and world state (``compose_so100_runtime``), the real
``safety_kernel_node`` process, a real ``NavigateToPose`` action server, real topics. A
wrapped Nav2 goal matters most: its velocity never passes the kernel, so without this check
nothing at all stood between a goal and a robot whose kernel was not running.

Gated like the rest of the live tier::

    source /opt/ros/jazzy/setup.bash && source install/setup.bash
    OPENRAL_TEST_ROS_LIVE=1 pytest tests/integration/test_runner_needs_kernel_live.py
"""

from __future__ import annotations

import importlib.util
import json
import os
import signal
import time
import uuid
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from itertools import pairwise
from pathlib import Path
from typing import Any

import pytest

pytestmark = pytest.mark.skipif(
    not os.getenv("OPENRAL_TEST_ROS_LIVE"),
    reason="live rclpy nodes: set OPENRAL_TEST_ROS_LIVE=1 and source install/setup.bash",
)

_NAV2_MANIFEST = (
    Path(__file__).resolve().parents[2] / "rskills" / "rskill-nav2-navigate-to-pose" / "rskill.yaml"
)
_ARM_SKILL = "openral/test-constant-skill"
_NAV2_SKILL = "OpenRAL/rskill-nav2-mobile_base-navigate_to_pose"
_KERNEL_PARAMS: dict[str, object] = {
    "n_dof": 6,
    "joint_position_min": [-3.0] * 6,
    "joint_position_max": [3.0] * 6,
    "joint_velocity_max": [100.0] * 6,
    "joint_torque_max": [50.0] * 6,
    "max_ee_speed_m_s": 5.0,
    "max_ee_accel_m_s2": 20.0,
    "max_force_n": 10.0,
    "max_torque_nm": 3.0,
    "contact_force_threshold_n": 5.0,
    "deadman_required": False,
}


def _constant_skill() -> Any:
    from openral_core.schemas import Action, ControlMode
    from openral_rskill.base import rSkillBase

    class _ConstantSkill(rSkillBase):
        """Holds one in-envelope joint pose."""

        def _configure_impl(self) -> None: ...
        def _activate_impl(self) -> None: ...
        def _deactivate_impl(self) -> None: ...
        def _shutdown_impl(self) -> None: ...

        def _step_impl(self, _world_state: Any) -> Action:
            return Action(
                control_mode=ControlMode.JOINT_POSITION,
                horizon=1,
                joint_targets=[[0.1, 0.2, 0.3, 0.4, 0.5, 0.6]],
            )

    skill = _ConstantSkill(
        name=_ARM_SKILL, version="0.1.0", role="s1", embodiment_tags=["so100_follower"]
    )
    skill.configure()
    skill.activate()
    return skill


def _nav2_skill(ros_node: Any, goal_params_json: str) -> Any:
    from openral_core import RSkillManifest
    from openral_rskill.ros_action_rskill import ROSActionRskill

    # The harness robot is an SO-100; only the tag is swapped, for the embodiment gate.
    manifest = RSkillManifest.from_yaml(str(_NAV2_MANIFEST)).model_copy(
        update={"embodiment_tags": ["so100_follower"]}
    )
    skill = ROSActionRskill(
        manifest=manifest,
        ros_node=ros_node,
        robot_description=None,
        prompt="",
        prompt_metadata_json="",
        goal_params_json=goal_params_json,
    )
    skill.configure()
    skill.activate()
    return skill


class _Rig:
    """The composed runner, a kernel the test starts and kills, and a Nav2 server."""

    def __init__(self, tmp_path: Path, hal_mode: str | None, **params: Any) -> None:
        import rclpy
        from openral_msgs.action import ExecuteRskill
        from openral_msgs.msg import ActionChunk
        from openral_rskill_ros.compose import compose_so100_runtime
        from rclpy.action import ActionClient
        from rclpy.lifecycle import TransitionCallbackReturn
        from std_msgs.msg import UInt64

        from tests.integration.fakes.action_servers import held_navigate_to_pose_server

        self._tmp = tmp_path
        self._kernel: Any = None
        self.loads: list[str] = []
        self.reached_robot: list[Any] = []
        self.drives: list[str] = []
        #: Whose statuses the runner handled, in its order: the kernel's, or the pass-through's.
        self.handled: list[str] = []
        self.after_a_kernel_status: Callable[[], None] = lambda: None
        self.runtime = compose_so100_runtime(skill_resolver=self._resolve)
        params |= {"joint_state_staleness_limit_s": 0.5, "base_motion_refusal": ""}
        if hal_mode is not None:
            params["hal_mode"] = hal_mode
        self.runner = self.runtime.skill_runner_node
        self.runner.set_parameters(
            [rclpy.parameter.Parameter(k, value=v) for k, v in params.items()]
        )
        self._executor = rclpy.executors.MultiThreadedExecutor(num_threads=6)
        self._helper = rclpy.create_node("runner_needs_kernel_helper")
        self._kernel_helper = rclpy.create_node("runner_needs_kernel_lifecycle")
        for node in (self.runtime.world_state_node, self.runner, self._helper):
            self._executor.add_node(node)
        applied = self._helper.create_publisher(UInt64, "/openral/action_applied", 10)

        def _on_safe(msg: Any) -> None:
            self.reached_robot.append(msg)
            applied.publish(UInt64(data=int(msg.tick_index)))

        self._helper.create_subscription(ActionChunk, "/openral/safe_action", _on_safe, 10)
        # Without nav2_msgs the arm half still runs; the drive tests skip.
        self._nav2: Any = None
        self.skills: tuple[str, ...] = (_ARM_SKILL,)
        if importlib.util.find_spec("nav2_msgs"):
            self._nav2 = held_navigate_to_pose_server(self._helper, self.drives)
            self.skills = (_ARM_SKILL, _NAV2_SKILL)
        for node in (self.runtime.world_state_node, self.runner):
            assert node.trigger_configure() == TransitionCallbackReturn.SUCCESS
            assert node.trigger_activate() == TransitionCallbackReturn.SUCCESS
        self._note_what_the_runner_handles()
        self._client = ActionClient(self._helper, ExecuteRskill, "/openral/execute_rskill")
        assert self._client.wait_for_server(10.0)

    def _note_what_the_runner_handles(self) -> None:
        from openral_core.stop_epoch import PASSTHROUGH_FRAME_ID

        self.handled.clear()
        subscription = self.runner._safety_status_sub
        handle = subscription.callback

        def note(msg: Any, info: Any) -> None:
            handle(msg, info)
            passthrough = msg.header.frame_id == PASSTHROUGH_FRAME_ID
            self.handled.append("pass-through" if passthrough else "kernel")
            if not passthrough:
                self.after_a_kernel_status()

        subscription.callback = note

    def answered_kernel_status(self) -> int:
        """Wait for one more kernel status and the pass-through's after it; the kernel's so far."""
        known = self.handled.count("kernel")
        self.spin_until(
            lambda: self.handled.count("kernel") > known and self.handled[-1] == "pass-through"
        )
        return self.handled.count("kernel")

    def _resolve(self, *, rskill_id: str, ros_node: Any = None, **kwargs: Any) -> Any:
        self.loads.append(rskill_id)
        if rskill_id == _NAV2_SKILL:
            return _nav2_skill(ros_node or self.runner, kwargs.get("goal_params_json", ""))
        return _constant_skill()

    def spin(self, seconds: float) -> None:
        self.spin_until(lambda: False, seconds, required=False)

    def spin_until(
        self, done: Callable[[], bool], timeout_s: float = 20.0, *, required: bool = True
    ) -> None:
        deadline = time.monotonic() + timeout_s
        while not done() and time.monotonic() < deadline:
            self._executor.spin_once(timeout_sec=0.02)
        assert done() or not required, "timed out"

    def start_kernel(self, **more: Any) -> None:
        """A kernel comes up on this robot's stop record (none yet: it comes up latched)."""
        from tests.sim.safety._kernel_subprocess import activate_kernel_node, start_kernel

        name = f"runner_needs_kernel_{uuid.uuid4().hex[:8]}"
        log = self._tmp / "kernel.log"
        params = {**_KERNEL_PARAMS, "stop_record_file": str(self._tmp / "robot.stop"), **more}
        self._kernel = start_kernel(params, name, log_path=log)
        assert activate_kernel_node(
            name, self._kernel_helper, service_timeout_s=30.0, transition_timeout_s=30.0
        ), log.read_text()[-3000:]
        self._kernel_name = name
        # No record, or that of a killed kernel: it comes up latched, whatever the last one said.
        known = self.runner._kernel_alive_monotonic
        self.spin_until(
            lambda: self.runner._kernel_alive_monotonic != known and self.runner._estop_latched
        )

    def kill_kernel(self) -> None:
        os.killpg(self._kernel.pid, signal.SIGKILL)
        self._kernel.wait(timeout=10.0)

    def reset(self) -> None:
        from std_srvs.srv import Trigger

        self.spin(0.3)  # past the kernel's reset cooldown
        client = self._helper.create_client(Trigger, "/openral/estop_reset")
        assert client.wait_for_service(timeout_sec=10.0)
        answer = client.call_async(Trigger.Request())
        self.spin_until(answer.done)
        assert answer.result().success, answer.result().message
        self.spin_until(
            lambda: not self.runner._estop_latched and not self.runner._safety_status.latched
        )

    def deactivate_kernel(self) -> None:
        import rclpy
        from lifecycle_msgs.msg import Transition
        from lifecycle_msgs.srv import ChangeState

        client = self._kernel_helper.create_client(
            ChangeState, f"/{self._kernel_name}/change_state"
        )
        request = ChangeState.Request(transition=Transition(id=Transition.TRANSITION_DEACTIVATE))
        answer = client.call_async(request)
        rclpy.spin_until_future_complete(self._kernel_helper, answer, timeout_sec=10.0)
        assert answer.result().success

    def restart_runner(self) -> None:
        for transition in ("deactivate", "cleanup", "configure", "activate"):
            getattr(self.runner, f"trigger_{transition}")()
        self._note_what_the_runner_handles()
        self.spin_until(lambda: self.runner._safety_status is not None)

    def send(self, skill: str, deadline_s: float = 3.0) -> Any:
        """Send a goal; returns its result future, or ``None`` when the runner rejected it."""
        from openral_msgs.action import ExecuteRskill

        goal = ExecuteRskill.Goal()
        goal.rskill_id = skill
        goal.prompt = "go"
        goal.deadline_s = deadline_s
        if skill == _NAV2_SKILL:
            goal.goal_params_json = json.dumps({"pose": {"pose": {"position": {"x": 2.0}}}})
        sent = self._client.send_goal_async(goal)
        self.spin_until(sent.done)
        return sent.result().get_result_async() if sent.result().accepted else None

    def run(self, skill: str) -> Any:
        """Send a goal the runner accepts; returns its result."""
        pending = self.send(skill)
        assert pending is not None, "the runner rejected the goal"
        self.spin_until(pending.done, 30.0)
        return pending.result().result

    def close(self) -> None:
        from tests.sim.safety._kernel_subprocess import terminate_kernel

        if self._nav2 is not None:
            self._nav2.release()
            self.spin(0.3)
        for node in (self.runner, self.runtime.world_state_node):
            node.trigger_deactivate()
            node.trigger_cleanup()
        self._executor.shutdown()
        if self._nav2 is not None:
            self._nav2.destroy()
        for node in (
            self._helper,
            self._kernel_helper,
            self.runner,
            self.runtime.world_state_node,
        ):
            node.destroy_node()
        if self._kernel is not None:
            terminate_kernel(self._kernel)


@pytest.fixture
def rig(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Callable[..., _Rig]]:
    """Builds one rig on its own ROS domain; ``hal_mode=None`` leaves the parameter unset."""
    rclpy = pytest.importorskip("rclpy")
    from tests.sim.safety._kernel_subprocess import isolated_domain_id

    monkeypatch.setenv("ROS_DOMAIN_ID", str(isolated_domain_id()))
    rclpy.init()
    rigs: list[_Rig] = []

    def _build(hal_mode: str | None = "real", **params: Any) -> _Rig:
        rigs.append(_Rig(tmp_path, hal_mode, **params))
        return rigs[-1]

    yield _build
    for built in rigs:
        built.close()
    rclpy.shutdown()


def _assert_refused_for_no_kernel(result: Any) -> None:
    from openral_core import ControllerEvidence
    from openral_msgs.action import ExecuteRskill

    assert not result.success
    assert int(result.failure_kind) == ExecuteRskill.Result.FAILURE_RUNTIME_ERROR
    assert "safety kernel" in result.failure_reason
    assert "openral deploy run" in result.failure_reason  # what to start
    evidence = ControllerEvidence.model_validate_json(result.evidence_json)
    assert evidence.state == "safety_kernel_absent"


@pytest.mark.parametrize("hal_mode", ["real", None], ids=["real", "unset"])
def test_no_kernel_refuses_every_goal(rig: Callable[..., _Rig], hal_mode: str | None) -> None:
    """Neither an arm skill nor a drive starts, and nothing is loaded for one."""
    r = rig(None) if hal_mode is None else rig(hal_mode)
    for skill in r.skills:
        _assert_refused_for_no_kernel(r.run(skill))
    assert (r.loads, r.reached_robot, r.drives) == ([], [], [])


@contextmanager
def _pass_through(r: _Rig, settle_s: float = 2.5) -> Iterator[Any]:
    """The Python pass-through beside whatever runs, by default for two of its 1 Hz statuses.

    It also repeats its status after each one of a kernel's that the runner has handled, so no two
    of the kernel's follow each other, and the pass-through has the last word for about a second.
    """
    pytest.importorskip("openral_safety")
    from openral_safety.supervisor_node import SafetyPassthroughNode
    from rclpy.lifecycle import TransitionCallbackReturn

    safety = SafetyPassthroughNode(node_name="runner_needs_kernel_passthrough")
    try:
        r._executor.add_node(safety)
        assert safety.trigger_configure() == TransitionCallbackReturn.SUCCESS
        assert safety.trigger_activate() == TransitionCallbackReturn.SUCCESS
        r.after_a_kernel_status = safety._publish_safety_status_now
        r.spin(settle_s)
        yield safety
    finally:
        r.after_a_kernel_status = lambda: None
        r._executor.remove_node(safety)
        safety.trigger_deactivate()
        safety.trigger_cleanup()
        safety.destroy_node()


def test_the_python_pass_through_is_no_kernel(rig: Callable[..., _Rig]) -> None:
    """It answers on the kernel's topics, and lets through what the kernel would stop."""
    r = rig()
    with _pass_through(r):
        assert r.runner._safety_status is not None
        for skill in r.skills:
            _assert_refused_for_no_kernel(r.run(skill))
        assert (r.loads, r.reached_robot, r.drives) == ([], [], [])


def test_the_pass_through_does_not_hide_a_running_kernel(rig: Callable[..., _Rig]) -> None:
    """Both publish the status in turn, so no two of the kernel's follow each other."""
    r = rig()
    r.start_kernel()
    r.reset()
    with _pass_through(r):
        r.restart_runner()  # it has to find the kernel alive with the pass-through there
        r.spin_until(lambda: r.handled.count("kernel") >= 7)
        # The last six span 5 s: longer than an earlier sign of life would count (3 s).
        turns = r.handled[[i for i, who in enumerate(r.handled) if who == "kernel"][-6] :]
        assert ("kernel", "kernel") not in pairwise(turns), turns
        r.run(_ARM_SKILL)
    assert r.reached_robot


def test_the_pass_through_does_not_cover_the_kernels_latch(rig: Callable[..., _Rig]) -> None:
    """Its "clear" and its release are not the kernel's: nothing runs until that is reset.

    The goal comes right after the pass-through's "clear" that followed the kernel's latch, before
    the kernel says "latched" again, and while the kernel still counts as alive."""
    r = rig()
    r.start_kernel()  # latched
    with _pass_through(r, settle_s=0.0) as safety:
        safety._publish_estop_cleared("not_latched")  # what it answers to a reset
        r.spin_until(lambda: not r.runner._estop_latched)
        for skill in r.skills:
            for _ in range(10):  # a loaded machine may need longer than the second in between
                known = r.answered_kernel_status()
                assert not safety._estopped
                pending = r.send(skill)
                assert pending is not None, "the runner rejected the goal"
                r.spin(0.2)  # the runner looks for a kernel as soon as it has accepted the goal
                in_time = r.handled.count("kernel") == known
                r.spin_until(pending.done, 30.0)
                result = pending.result().result
                assert r.reached_robot == []
                assert not result.success
                assert "the safety kernel is latched" in result.failure_reason
                if in_time:
                    break
            else:
                pytest.fail("the kernel said that it is latched before every goal")
        assert (r.loads, r.reached_robot, r.drives) == ([], [], [])


def test_a_late_kernel_never_moves_an_earlier_goal(rig: Callable[..., _Rig]) -> None:
    """The refused goal stays refused; once the kernel is up and reset, a new one runs."""
    r = rig()
    _assert_refused_for_no_kernel(r.run(_ARM_SKILL))
    r.start_kernel()  # no stop record: latched
    r.reset()
    assert r.reached_robot == []
    r.run(_ARM_SKILL)
    assert r.reached_robot


def test_a_latched_kernel_refuses_until_the_reset(rig: Callable[..., _Rig]) -> None:
    r = rig()
    r.start_kernel()
    assert [r.send(skill) for skill in r.skills] == [None] * len(r.skills)
    assert (r.loads, r.reached_robot, r.drives) == ([], [], [])
    r.reset()
    r.run(_ARM_SKILL)
    assert r.reached_robot


def test_a_restarted_kernel_is_heard_afresh(rig: Callable[..., _Rig]) -> None:
    """Dead kernel: its old "clear" counts for nothing. Its successor comes up latched."""
    r = rig()
    r.start_kernel()
    r.reset()
    r.run(_ARM_SKILL)
    assert r.reached_robot
    r.kill_kernel()
    r.spin(3.5)
    loads = list(r.loads)
    for skill in r.skills:
        _assert_refused_for_no_kernel(r.run(skill))
    assert (r.loads, r.drives) == (loads, [])
    r.start_kernel()
    assert r.send(_ARM_SKILL) is None
    r.reset()
    r.reached_robot.clear()
    r.run(_ARM_SKILL)
    assert r.reached_robot


def test_the_last_word_of_a_deactivated_kernel_is_no_kernel(rig: Callable[..., _Rig]) -> None:
    """DDS hands it to every new reader, so a restarted runner gets a fresh-looking "clear"."""
    r = rig()
    r.start_kernel()
    r.reset()
    r.deactivate_kernel()
    r.restart_runner()
    assert not r.runner._safety_status.latched
    for skill in r.skills:
        _assert_refused_for_no_kernel(r.run(skill))
    assert (r.loads, r.reached_robot, r.drives) == ([], [], [])


def test_a_restarted_runner_waits_for_a_live_kernel(rig: Callable[..., _Rig]) -> None:
    """A goal right after the first status is not refused: the second one is under way."""
    r = rig()
    r.start_kernel()
    r.reset()
    r.restart_runner()
    r.run(_ARM_SKILL)
    assert r.reached_robot


def test_a_kernel_that_dies_mid_drive_ends_the_drive(rig: Callable[..., _Rig]) -> None:
    pytest.importorskip("nav2_msgs")
    r = rig()
    r.start_kernel()
    r.reset()
    pending = r.send(_NAV2_SKILL, deadline_s=60.0)
    assert pending is not None
    r.spin_until(lambda: r.drives == ["executing"])
    r.kill_kernel()
    r.spin_until(lambda: r.drives == ["executing", "canceled"], 10.0)
    r.spin_until(pending.done)
    assert not pending.result().result.success


def test_a_simulation_that_has_a_kernel_needs_it_too(rig: Callable[..., _Rig]) -> None:
    """Every simulated deploy has one; without it the policy would run on a frozen picture."""
    r = rig("sim", graph_has_kernel=True)
    for skill in r.skills:
        _assert_refused_for_no_kernel(r.run(skill))
    assert (r.loads, r.reached_robot, r.drives) == ([], [], [])


def test_a_simulated_kernel_is_heard_while_its_clock_stands_still(rig: Callable[..., _Rig]) -> None:
    """``/clock`` stops with the physics, so also while the robot is stopped (here: none at all)."""
    from openral_core.exceptions import ROSRuntimeError

    r = rig("sim", graph_has_kernel=True)
    r.start_kernel(use_sim_time=True)
    r.reset()
    r.spin(4.0)  # longer than a kernel counts as alive after its last word
    stamp = r.runner._safety_status.header.stamp
    assert (stamp.sec, stamp.nanosec) == (0, 0)
    r.runner._require_kernel()
    r.kill_kernel()
    r.spin(4.0)
    with pytest.raises(ROSRuntimeError, match="safety kernel"):
        r.runner._require_kernel()


def test_a_simulation_composed_without_a_kernel_needs_none(rig: Callable[..., _Rig]) -> None:
    pytest.importorskip("nav2_msgs")
    r = rig("sim")
    pending = r.send(_NAV2_SKILL, deadline_s=60.0)
    assert pending is not None
    r.spin_until(lambda: r.drives == ["executing"])
