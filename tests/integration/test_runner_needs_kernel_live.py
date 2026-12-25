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

    def __init__(self, tmp_path: Path, hal_mode: str | None) -> None:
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
        self.runtime = compose_so100_runtime(skill_resolver=self._resolve)
        params: dict[str, Any] = {"joint_state_staleness_limit_s": 0.5, "base_motion_refusal": ""}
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
        self._client = ActionClient(self._helper, ExecuteRskill, "/openral/execute_rskill")
        assert self._client.wait_for_server(10.0)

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

    def start_kernel(self) -> None:
        """A kernel comes up on this robot's stop record (none yet: it comes up latched)."""
        from tests.sim.safety._kernel_subprocess import activate_kernel_node, start_kernel

        name = f"runner_needs_kernel_{uuid.uuid4().hex[:8]}"
        log = self._tmp / "kernel.log"
        params = {**_KERNEL_PARAMS, "stop_record_file": str(self._tmp / "robot.stop")}
        self._kernel = start_kernel(params, name, log_path=log)
        assert activate_kernel_node(
            name, self._kernel_helper, service_timeout_s=30.0, transition_timeout_s=30.0
        ), log.read_text()[-3000:]
        self.spin(1.5)  # one status refresh

    def kill_kernel(self) -> None:
        os.killpg(self._kernel.pid, signal.SIGKILL)
        self._kernel.wait(timeout=10.0)

    def reset(self) -> None:
        from std_srvs.srv import Trigger

        client = self._helper.create_client(Trigger, "/openral/estop_reset")
        assert client.wait_for_service(timeout_sec=10.0)
        answer = client.call_async(Trigger.Request())
        self.spin_until(answer.done)
        assert answer.result().success, answer.result().message
        self.spin_until(lambda: not self.runner._estop_latched)
        self.spin(1.5)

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

    def _build(hal_mode: str | None = "real") -> _Rig:
        rigs.append(_Rig(tmp_path, hal_mode))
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


def test_a_simulation_needs_no_kernel(rig: Callable[..., _Rig]) -> None:
    pytest.importorskip("nav2_msgs")
    r = rig("sim")
    pending = r.send(_NAV2_SKILL, deadline_s=60.0)
    assert pending is not None
    r.spin_until(lambda: r.drives == ["executing"])
