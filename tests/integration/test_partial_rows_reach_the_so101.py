"""A partial row reaches the real SO-101 HAL completed, with the arm held.

The runner's ``ROSPublishingHAL`` and the real ``SO100FollowerHAL`` (on its digital twin at the
serial boundary) inside the real HAL node, joined by real DDS topics. The kernel's place on
``/openral/candidate_action`` is taken by the test, which records what the kernel would judge
and hands it to the HAL node unchanged.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any, cast

import pytest

rclpy = pytest.importorskip("rclpy")
pytest.importorskip("openral_msgs.msg")

from openral_core import Action, ControlMode, RobotDescription  # noqa: E402
from openral_hal.lifecycle import ManifestHALLifecycleNode  # noqa: E402
from openral_hal.protocol import HAL  # noqa: E402
from openral_hal.resolver import hal_needs_whole_joint_rows  # noqa: E402
from openral_hal.so100_follower import SO100FollowerHAL  # noqa: E402
from openral_hal.so100_sim import SO100DigitalTwin, SO100DigitalTwinConfig  # noqa: E402
from openral_msgs.msg import ActionChunk  # noqa: E402
from openral_runner import ROSPublishingHAL  # noqa: E402
from rclpy.executors import SingleThreadedExecutor  # noqa: E402
from rclpy.lifecycle import LifecycleNode  # noqa: E402
from sensor_msgs.msg import JointState  # noqa: E402
from std_msgs.msg import UInt64  # noqa: E402

SO101 = RobotDescription.from_yaml(
    str(Path(__file__).resolve().parents[2] / "robots/so101_follower/robot.yaml")
)
NAMES = [j.name for j in SO101.joints]


class _Rig:
    def __init__(self) -> None:
        self.arm = SO100FollowerHAL(
            robot=SO100DigitalTwin(SO100DigitalTwinConfig()), description=SO101
        )
        self.arm.connect()
        self.hal_node = ManifestHALLifecycleNode("t_partial_row_hal")
        self.hal_node._hal = cast(HAL, self.arm)
        self.hal_node._action_applied_pub = self.hal_node.create_publisher(
            UInt64, "/openral/action_applied", 10
        )
        self.states = self.hal_node.create_publisher(JointState, "/joint_states", 5)
        self.hal_node.create_timer(0.02, self._publish_state)
        self.judged: list[ActionChunk] = []
        self.hal_node.create_subscription(
            ActionChunk, "/openral/candidate_action", self._as_kernel, 50
        )
        self.host = LifecycleNode("t_partial_row_runner")
        self.tick = 0
        self.runner = ROSPublishingHAL(
            node=self.host,
            description=SO101,
            tick_index_getter=lambda: self.tick,
            runner_session_id=1,
            action_applied_timeout_s=2.0,
            hold_unnamed_joints=hal_needs_whole_joint_rows(SO101, mode="real"),
        )
        self.runner.connect()
        self.executor = SingleThreadedExecutor()
        self.executor.add_node(self.hal_node)
        self.executor.add_node(self.host)
        self.spin = threading.Thread(target=self.executor.spin, daemon=True)
        self.spin.start()
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline and (
            self.runner._last_state is None
            or self.runner._publisher.get_subscription_count() == 0
            or self.hal_node._action_applied_pub.get_subscription_count() == 0
        ):
            time.sleep(0.02)
        self.runner.begin_goal()

    def _publish_state(self) -> None:
        state = self.arm.read_state()
        self.states.publish(JointState(name=list(state.name), position=list(state.position)))

    def _as_kernel(self, chunk: ActionChunk) -> None:
        self.judged.append(chunk)
        self.hal_node._on_safe_action(chunk)

    def send(self, values: list[float], named: list[str] | None = None) -> None:
        self.tick += 1
        self.runner.send_action(
            Action(
                control_mode=ControlMode.JOINT_POSITION, joint_targets=[values], joint_names=named
            )
        )

    def close(self) -> None:
        self.executor.shutdown()
        self.spin.join(timeout=2.0)
        self.arm.disconnect()
        self.host.destroy_node()
        self.hal_node.destroy_node()


@pytest.fixture
def rig() -> Iterator[Any]:
    rclpy.init()
    rig = _Rig()
    try:
        yield rig
    finally:
        rig.close()
        rclpy.try_shutdown()


def test_a_gripper_only_row_moves_the_jaw_and_holds_the_arm(rig: _Rig) -> None:
    pose = [0.2, -0.3, 0.4, 0.1, -0.2]
    rig.send([*pose, 0.0])
    rig.send([0.0] * 5 + [0.6], [NAMES[-1]])

    judged = rig.judged[-1]
    assert list(judged.joint_names) == [], "the kernel must be told every joint is commanded"
    assert list(judged.flat) == pytest.approx([*pose, 0.6])
    assert list(rig.arm.read_state().position) == pytest.approx([*pose, 0.6], abs=0.02)


def test_an_arm_only_row_keeps_the_jaw(rig: _Rig) -> None:
    rig.send([0.0] * 5 + [0.7])
    rig.send([0.1] * 5 + [0.0], NAMES[:-1])
    assert list(rig.judged[-1].flat) == pytest.approx([0.1] * 5 + [0.7])
    assert list(rig.arm.read_state().position) == pytest.approx([0.1] * 5 + [0.7], abs=0.02)


def test_a_hal_that_goes_away_takes_the_remembered_command_with_it(rig: _Rig) -> None:
    rig.send([0.2] * 5 + [0.7])
    assert rig.runner._held is not None and rig.runner._held._commanded
    rig.hal_node.destroy_publisher(rig.hal_node._action_applied_pub)
    deadline = time.monotonic() + 5.0
    while rig.runner._held._commanded and time.monotonic() < deadline:
        time.sleep(0.02)
    assert not rig.runner._held._commanded
