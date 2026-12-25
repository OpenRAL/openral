"""End-to-end HIL (digital-twin) verification for the F1+F5+F8 graph rollout, step 1.

Brings up the full F1 + F5 + F8 graph in one process against a real ``SO100DigitalTwin`` (no
USB hardware required) and asserts the action chunk reaches the twin's motors — the topic
contract closes the loop:

    ExecuteRskill goal
        → rskill_runner_node.execute_cb
        → in-process loop (skill.step + ROSPublishingHAL.send_action)
        → /openral/candidate_action
        → safety_node pass-through
        → /openral/safe_action
        → ad-hoc HAL bridge node ._on_safe_action
        → SO100FollowerHAL(robot=SO100DigitalTwin).send_action
        → twin internal joint state advances
        → bridge publishes /joint_states (from twin.read_state)
        → world_state aggregator updates

Per CLAUDE.md §1.11 / §2: real ``rclpy``, real ``openral_msgs/ActionChunk``, real
``SO100DigitalTwin`` from lerobot, real ``rSkillBase`` subclass producing real joint-position
targets. Skipped when ROS 2 is not sourced.

The ad-hoc HAL bridge node mirrors the relevant subset of
``packages/openral_hal_node/openral_hal_node/lifecycle_node.py`` but bypasses the
production lifecycle ``on_configure`` (which opens a USB serial port to ``/dev/ttyUSB0``). It
is a real ROS node, not a mock; the production HAL lifecycle node's contract
(``/joint_states`` publication, ``/openral/safe_action`` consumption, ``/openral/estop``
latch) is exercised on the same topic surface.
"""

from __future__ import annotations

import importlib.util
import os
import time
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from typing import Any

import pytest

_ROS2_AVAILABLE = bool(os.environ.get("ROS_DISTRO")) and (
    importlib.util.find_spec("openral_msgs") is not None
)  # custom IDL must be colcon-built, not just ROS sourced (skip cleanly otherwise)

pytestmark = pytest.mark.skipif(
    not _ROS2_AVAILABLE,
    reason="ROS_DISTRO not set — these tests require a sourced ROS 2 installation.",
)


def _lerobot_available() -> bool:
    """True iff lerobot is importable (SO100DigitalTwin needs it)."""
    try:
        import lerobot  # noqa: F401
    except ImportError:
        return False
    return True


_TARGET = [0.25, 0.25, 0.25, 0.25, 0.25, 0.5]


def _make_constant_skill() -> Any:
    """Real rSkillBase subclass — six-DoF constant joint-position target."""
    from openral_core.schemas import Action, ControlMode
    from openral_rskill.base import rSkillBase

    class _ConstantSkill(rSkillBase):
        """Constant target — simplest exerciser of the topic contract."""

        def __init__(self) -> None:
            super().__init__(
                name="openral/test-so100-constant",
                version="0.1.0",
                role="s1",
                embodiment_tags=["so100_follower"],
            )

        def _configure_impl(self) -> None:
            pass

        def _activate_impl(self) -> None:
            pass

        def _deactivate_impl(self) -> None:
            pass

        def _shutdown_impl(self) -> None:
            pass

        def _step_impl(self, _world_state: Any) -> Action:
            return Action(
                control_mode=ControlMode.JOINT_POSITION,
                horizon=1,
                joint_targets=[list(_TARGET)],
            )

    skill = _ConstantSkill()
    skill.configure()
    skill.activate()
    return skill


def _local_skill_resolver(*_args: Any, **_kwargs: Any) -> Any:
    """Test-local resolver — returns the in-tree constant skill."""
    return _make_constant_skill()


def _starting_pose_skill() -> Any:
    """Constant real skill carrying the in-tree SO-101 starting pose.

    The manifest's embodiment tag is retargeted from ``so101_follower`` to this
    harness's ``so100_follower``: the runner gates a borrowed manifest's tags
    against the robot, and every other gate passes unchanged.
    """
    from pathlib import Path

    from openral_rskill.loader import load_rskill_manifest

    skill = _make_constant_skill()
    skill.manifest = load_rskill_manifest(
        str(Path(__file__).resolve().parents[2] / "rskills" / "rskill-smolvla-so101-eraser_place")
    ).model_copy(update={"embodiment_tags": ["so100_follower"]})
    return skill


def _make_hal_bridge_node(hal_adapter: Any) -> Any:
    """Build a tiny ``rclpy.Node`` that bridges the SO-100 HAL onto ROS.

    Subscribes to ``/openral/safe_action`` and forwards the first chunk row to
    ``hal_adapter.send_action``; publishes ``/joint_states`` at 30 Hz from
    ``hal_adapter.read_state``; subscribes to ``/openral/estop`` to latch a brake state.
    Mirrors the production ``packages/openral_hal_node/openral_hal_node/lifecycle_node.py``
    topic surface (the parts F1/F5 exercise) without opening a USB port.
    """
    from openral_core.schemas import Action, ControlMode
    from openral_msgs.msg import ActionChunk
    from rclpy.node import Node
    from rclpy.qos import QoSDurabilityPolicy, QoSProfile, QoSReliabilityPolicy
    from sensor_msgs.msg import JointState as RosJointState
    from std_msgs.msg import Empty, UInt64

    class _HALBridge(Node):  # type: ignore[misc]
        """Ad-hoc HAL bridge — production analog without USB."""

        def __init__(self) -> None:
            super().__init__("openral_hal_so100_bridge")
            self._hal = hal_adapter
            self._estopped: bool = False

            chunk_qos = QoSProfile(
                reliability=QoSReliabilityPolicy.RELIABLE,
                durability=QoSDurabilityPolicy.VOLATILE,
                depth=1,
            )
            estop_qos = QoSProfile(
                reliability=QoSReliabilityPolicy.RELIABLE,
                durability=QoSDurabilityPolicy.VOLATILE,
                depth=10,
            )
            control_qos = QoSProfile(
                reliability=QoSReliabilityPolicy.RELIABLE,
                durability=QoSDurabilityPolicy.VOLATILE,
                depth=10,
            )

            self._joint_state_pub = self.create_publisher(
                RosJointState, "/joint_states", control_qos
            )
            self._action_applied_pub = self.create_publisher(
                UInt64, "/openral/action_applied", control_qos
            )
            self._safe_sub = self.create_subscription(
                ActionChunk,
                "/openral/safe_action",
                self._on_safe_action,
                chunk_qos,
            )
            self._estop_sub = self.create_subscription(
                Empty, "/openral/estop", self._on_estop, estop_qos
            )
            self._timer = self.create_timer(1.0 / 30.0, self._publish_joint_state)
            self.chunks_consumed: int = 0
            self.estop_latched: bool = False

        def _on_safe_action(self, msg: object) -> None:
            if self._estopped:
                return
            flat = list(getattr(msg, "flat", []) or [])
            n_dof = int(getattr(msg, "n_dof", 0) or 0)
            if n_dof <= 0 or not flat:
                return
            action = Action(
                control_mode=ControlMode.JOINT_POSITION,
                horizon=1,
                joint_targets=[flat[:n_dof]],
            )
            try:
                self._hal.send_action(action)
                self.chunks_consumed += 1
                applied = UInt64()
                applied.data = int(getattr(msg, "tick_index", 0))
                self._action_applied_pub.publish(applied)
            except Exception as exc:  # reason: log + survive
                self.get_logger().warn(f"send_action failed: {exc}")

        def _on_estop(self, _msg: object) -> None:
            self._estopped = True
            self.estop_latched = True

        def _publish_joint_state(self) -> None:
            try:
                state = self._hal.read_state()
            except Exception as exc:  # reason: best-effort read
                self.get_logger().debug(f"read_state: {exc}")
                return
            msg = RosJointState()
            msg.header.stamp = self.get_clock().now().to_msg()
            msg.name = list(state.name)
            msg.position = list(state.position)
            msg.velocity = list(state.velocity) if state.velocity else []
            msg.effort = list(state.effort) if state.effort else []
            self._joint_state_pub.publish(msg)

    return _HALBridge()


@contextmanager
def _digital_twin_harness(
    resolver: Any = _local_skill_resolver,
    *,
    runner_parameters: dict[str, float] | None = None,
) -> Iterator[tuple[Any, Any, Any, Any, Any, list[Any], list[Any]]]:
    """Compose every F1/F5/F8 node + an SO-100 HAL bridge wrapping the twin.

    Yields ``(executor, runtime, safety, hal_bridge, twin,
    observed_safe, observed_joint_states)``.
    """
    import rclpy
    from openral_hal.so100_follower import SO100FollowerHAL
    from openral_hal.so100_sim import SO100DigitalTwin, SO100DigitalTwinConfig
    from openral_msgs.msg import ActionChunk
    from openral_rskill_ros.compose import compose_so100_runtime
    from openral_safety.supervisor_node import SafetyPassthroughNode
    from rclpy.lifecycle import TransitionCallbackReturn
    from sensor_msgs.msg import JointState as RosJointState

    rclpy.init()
    twin = SO100DigitalTwin(SO100DigitalTwinConfig())
    hal_adapter = SO100FollowerHAL(robot=twin)
    hal_adapter.connect()

    runtime = compose_so100_runtime(skill_resolver=resolver)
    safety = SafetyPassthroughNode(node_name="openral_safety_e2e")
    safety.set_parameters([rclpy.parameter.Parameter("n_dof", value=6)])
    hal_bridge = _make_hal_bridge_node(hal_adapter)

    executor = rclpy.executors.MultiThreadedExecutor(num_threads=6)
    executor.add_node(runtime.world_state_node)
    executor.add_node(runtime.skill_runner_node)
    executor.add_node(safety)
    executor.add_node(hal_bridge)

    helper = rclpy.create_node("openral_so100_e2e_helper")
    executor.add_node(helper)
    observed_safe: list[Any] = []
    observed_joint_states: list[Any] = []
    helper.create_subscription(ActionChunk, "/openral/safe_action", observed_safe.append, 10)

    def _observe_so100_joint_state(msg: Any) -> None:
        if len(list(msg.name)) == 6:
            observed_joint_states.append(msg)

    helper.create_subscription(RosJointState, "/joint_states", _observe_so100_joint_state, 10)

    # The runner declares no staleness window of its own (issue #303: a
    # default nobody measured is refused at configure); deploy_e2e.launch.py is
    # where production declares it. This harness plays the launch's role.
    runtime.skill_runner_node.set_parameters(
        [
            rclpy.parameter.Parameter(name, value=value)
            for name, value in {
                "joint_state_staleness_limit_s": 0.5,
                "hal_mode": "sim",  # the pass-through is no kernel for a real robot
                **(runner_parameters or {}),
            }.items()
        ]
    )
    try:
        for node in (
            runtime.world_state_node,
            runtime.skill_runner_node,
            safety,
        ):
            assert node.trigger_configure() == TransitionCallbackReturn.SUCCESS
            assert node.trigger_activate() == TransitionCallbackReturn.SUCCESS
        yield (
            executor,
            runtime,
            safety,
            hal_bridge,
            twin,
            observed_safe,
            observed_joint_states,
        )
    finally:
        for node in (runtime.skill_runner_node, runtime.world_state_node, safety):
            try:
                node.trigger_deactivate()
                node.trigger_cleanup()
                node.trigger_shutdown()
            except RuntimeError:
                # RCLError/InvalidHandle from a transition attempted after an
                # earlier failure — both subclass RuntimeError; best-effort teardown.
                pass
        with suppress(Exception):
            hal_adapter.disconnect()
        executor.shutdown()
        helper.destroy_node()
        hal_bridge.destroy_node()
        runtime.skill_runner_node.destroy_node()
        runtime.world_state_node.destroy_node()
        safety.destroy_node()
        rclpy.shutdown()


@pytest.mark.skipif(
    not _lerobot_available(),
    reason="lerobot not installed — SO100DigitalTwin needs it. "
    "Run `just sync --all-packages --group hardware` to install.",
)
def test_so100_digital_twin_end_to_end_action_chunk_moves_twin() -> None:
    """Send an ExecuteRskill goal; assert the chunk reaches the twin."""
    from openral_msgs.action import ExecuteRskill
    from rclpy.action import ActionClient

    with _digital_twin_harness() as (
        executor,
        runtime,
        _safety,
        hal_bridge,
        _twin,
        observed_safe,
        observed_joint_states,
    ):
        client = ActionClient(
            runtime.skill_runner_node,
            ExecuteRskill,
            "/openral/execute_rskill",
        )
        deadline = time.monotonic() + 1.0
        while time.monotonic() < deadline:
            executor.spin_once(timeout_sec=0.02)
        assert client.wait_for_server(timeout_sec=2.0)

        goal = ExecuteRskill.Goal()
        goal.rskill_id = "openral/test-so100-constant"
        goal.revision = ""
        goal.prompt = "drive constant target"
        goal.prompt_metadata_json = ""
        goal.deadline_s = 1.0

        send_future = client.send_goal_async(goal)
        deadline = time.monotonic() + 3.0
        while not send_future.done() and time.monotonic() < deadline:
            executor.spin_once(timeout_sec=0.02)
        goal_handle = send_future.result()
        assert goal_handle is not None and goal_handle.accepted

        result_future = goal_handle.get_result_async()
        deadline = time.monotonic() + 5.0
        while not result_future.done() and time.monotonic() < deadline:
            executor.spin_once(timeout_sec=0.02)
        assert result_future.done()

        # Drain a little more so the HAL bridge's /joint_states timer
        # publishes at least one snapshot after the chunks landed.
        end = time.monotonic() + 0.5
        while time.monotonic() < end:
            executor.spin_once(timeout_sec=0.02)

        bridge_chunks_consumed = hal_bridge.chunks_consumed

    # ── Assertions (outside the harness) ──────────────────────────────────────
    assert observed_safe, "no ActionChunk landed on /openral/safe_action"
    first = observed_safe[0]
    assert int(first.n_dof) == 6
    assert list(first.flat[:6]) == pytest.approx(_TARGET)
    assert first.rskill_id == "openral/test-so100-constant"

    # The HAL bridge must have consumed at least one chunk and forwarded
    # it to the twin — that's the F1+F5 end-to-end loop closing.
    assert bridge_chunks_consumed >= 1, "HAL bridge never consumed a /openral/safe_action chunk"

    # /joint_states should have published the twin's state (HAL bridge
    # publishes from twin.read_state at 30 Hz).
    assert observed_joint_states, "no /joint_states published from HAL bridge"
    last_state = observed_joint_states[-1]
    assert len(list(last_state.name)) == 6
    assert len(list(last_state.position)) == 6


@pytest.mark.skipif(
    not _lerobot_available(),
    reason="lerobot not installed — SO100DigitalTwin needs it. "
    "Run `just sync --all-packages --group hardware` to install.",
)
def test_starting_pose_ramp_is_kernel_checked_and_verified() -> None:
    """The SO-101 start pose reaches the twin only through safe_action waypoints."""
    from openral_msgs.action import ExecuteRskill
    from rclpy.action import ActionClient

    with _digital_twin_harness(
        resolver=lambda *_a, **_k: _starting_pose_skill(),
        runner_parameters={"starting_pose_max_delta_per_s": 4.0},
    ) as (
        executor,
        runtime,
        _safety,
        hal_bridge,
        _twin,
        observed_safe,
        observed_joint_states,
    ):
        client = ActionClient(runtime.skill_runner_node, ExecuteRskill, "/openral/execute_rskill")
        deadline = time.monotonic() + 1.0
        while time.monotonic() < deadline:
            executor.spin_once(timeout_sec=0.02)
        assert client.wait_for_server(timeout_sec=2.0)

        goal = ExecuteRskill.Goal()
        goal.rskill_id = "openral/test-so100-constant"
        goal.prompt = "reach the eraser skill starting pose"
        goal.deadline_s = 0.2
        send = client.send_goal_async(goal)
        deadline = time.monotonic() + 3.0
        while not send.done() and time.monotonic() < deadline:
            executor.spin_once(timeout_sec=0.02)
        handle = send.result()
        assert handle is not None and handle.accepted

        result = handle.get_result_async()
        deadline = time.monotonic() + 10.0
        while not result.done() and time.monotonic() < deadline:
            executor.spin_once(timeout_sec=0.02)
        assert result.done(), "starting-pose goal did not finish"
        result_msg = result.result()
        assert result_msg is not None

        target = list(runtime.skill_runner_node._resident_skill.manifest.starting_pose)
        ticks = [int(chunk.tick_index) for chunk in observed_safe]
        states = [list(state.position) for state in observed_joint_states]
        consumed = hal_bridge.chunks_consumed

    assert consumed >= 2, "starting pose was not interpolated"
    assert ticks and all(tick > 0 for tick in ticks)
    assert ticks == sorted(set(ticks)), ticks
    assert list(observed_safe[0].flat) != pytest.approx(target)
    reached = next(
        i for i, chunk in enumerate(observed_safe) if list(chunk.flat) == pytest.approx(target)
    )
    assert reached > 0
    assert any(position == pytest.approx(target, abs=0.05) for position in states)
    assert any(list(chunk.flat) == pytest.approx(_TARGET) for chunk in observed_safe[reached + 1 :])


@pytest.mark.skipif(
    not _lerobot_available(),
    reason="lerobot not installed — SO100DigitalTwin needs it. "
    "Run `just sync --all-packages --group hardware` to install.",
)
def test_starting_pose_ramp_honors_action_cancel() -> None:
    """Cancellation stops a long starting-pose ramp before the policy begins."""
    from action_msgs.msg import GoalStatus
    from openral_msgs.action import ExecuteRskill
    from rclpy.action import ActionClient

    with _digital_twin_harness(
        resolver=lambda *_a, **_k: _starting_pose_skill(),
        runner_parameters={"starting_pose_max_delta_per_s": 0.1},
    ) as (
        executor,
        runtime,
        _safety,
        _hal_bridge,
        _twin,
        observed_safe,
        _observed_joint_states,
    ):
        client = ActionClient(runtime.skill_runner_node, ExecuteRskill, "/openral/execute_rskill")
        deadline = time.monotonic() + 1.0
        while time.monotonic() < deadline:
            executor.spin_once(timeout_sec=0.02)
        assert client.wait_for_server(timeout_sec=2.0)

        goal = ExecuteRskill.Goal()
        goal.rskill_id = "openral/test-so100-constant"
        goal.prompt = "cancel the starting pose move"
        goal.deadline_s = 30.0
        send = client.send_goal_async(goal)
        deadline = time.monotonic() + 3.0
        while not send.done() and time.monotonic() < deadline:
            executor.spin_once(timeout_sec=0.02)
        handle = send.result()
        assert handle is not None and handle.accepted

        deadline = time.monotonic() + 5.0
        while len(observed_safe) < 3 and time.monotonic() < deadline:
            executor.spin_once(timeout_sec=0.02)
        assert len(observed_safe) >= 3
        cancel = handle.cancel_goal_async()
        while not cancel.done() and time.monotonic() < deadline:
            executor.spin_once(timeout_sec=0.02)
        assert cancel.done()

        result = handle.get_result_async()
        deadline = time.monotonic() + 5.0
        while not result.done() and time.monotonic() < deadline:
            executor.spin_once(timeout_sec=0.02)
        assert result.done()
        result_msg = result.result()
        assert result_msg is not None
        count_at_result = len(observed_safe)
        end = time.monotonic() + 0.2
        while time.monotonic() < end:
            executor.spin_once(timeout_sec=0.02)

    assert result_msg.status == GoalStatus.STATUS_CANCELED
    assert not result_msg.result.success
    assert result_msg.result.failure_reason == "cancelled"
    assert result_msg.result.failure_kind == ExecuteRskill.Result.FAILURE_CANCELLED
    assert len(observed_safe) == count_at_result
