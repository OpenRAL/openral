"""Integration smoke tests for the HIL transport bridges.

Exercises the round-trip publish + state-cache contract the real-HW HIL tests rely on,
without vendor hardware. Brings up in-process ``rclpy`` nodes, drives the bridge end-to-end,
and asserts:

1. ``RosControlHILTransport`` caches incoming ``sensor_msgs/JointState`` so ``state()``
   reflects the latest message.
2. The same bridge publishes ``trajectory_msgs/JointTrajectory`` on the command topic when
   ``publish()`` is called.
3. The production ``InterbotixXSTransport`` (what the lifecycle node attaches to a real
   ``AlohaHAL``, and what the ALOHA HIL test drives) turns ``AlohaHAL``'s ``{name, cmd}``
   payloads into ``interbotix_xs_msgs`` ``JointGroupCommand`` / ``JointSingleCommand``
   messages, and merges the two per-namespace ``xs_sdk`` joint-state streams into manifest
   order (skips without ``interbotix_xs_msgs``).

These guard against regressions in the bridge wiring itself; per-robot HIL tests assume the
bridge already works. Skips if ``ROS_DISTRO`` is not set (matches
``test_world_state_integration.py``'s gating pattern).
"""

from __future__ import annotations

import importlib.util
import os
import time
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import pytest

_ROS2_AVAILABLE = bool(os.environ.get("ROS_DISTRO")) and (
    importlib.util.find_spec("openral_msgs") is not None
)  # custom IDL must be colcon-built, not just ROS sourced (skip cleanly otherwise)

pytestmark = pytest.mark.skipif(
    not _ROS2_AVAILABLE,
    reason="ROS_DISTRO not set — these tests require a sourced ROS 2 installation.",
)


@contextmanager
def _rclpy_session() -> Iterator[Any]:
    """Initialise rclpy for the test and shut down cleanly."""
    import rclpy

    rclpy.init()
    try:
        yield rclpy
    finally:
        if rclpy.ok():
            rclpy.shutdown()


def test_ros_control_bridge_caches_published_joint_state() -> None:
    """A ``JointState`` published on the bridge's topic must surface in ``state()``."""
    from sensor_msgs.msg import JointState as RosJointState

    from tests.hil._ros_control_transport import RosControlHILTransport

    with _rclpy_session() as rclpy:
        node = rclpy.create_node("openral_hil_bridge_test_state")
        helper = rclpy.create_node("openral_hil_bridge_test_state_helper")
        try:
            transport = RosControlHILTransport(
                node,
                joint_names=["a", "b"],
                command_topic="/test/cmd",
                joint_state_topic="/test/states",
            )
            from rclpy.qos import QoSProfile, QoSReliabilityPolicy

            qos = QoSProfile(reliability=QoSReliabilityPolicy.RELIABLE, depth=10)
            publisher = helper.create_publisher(RosJointState, "/test/states", qos)

            # Publish until the bridge sees it (publishers + subscribers may
            # take a tick to discover each other under DDS).
            deadline = time.monotonic() + 2.0
            saw_state = False
            while time.monotonic() < deadline:
                msg = RosJointState()
                msg.name = ["a", "b"]
                msg.position = [0.1, 0.2]
                msg.velocity = [0.0, 0.0]
                msg.effort = [0.0, 0.0]
                publisher.publish(msg)
                rclpy.spin_once(helper, timeout_sec=0.05)
                transport.spin_once(timeout_sec=0.05)
                if transport.state()["position"] == [0.1, 0.2]:
                    saw_state = True
                    break
            assert saw_state, "RosControlHILTransport.state() never reflected the published message"
        finally:
            helper.destroy_node()
            node.destroy_node()


def test_ros_control_bridge_publishes_joint_trajectory() -> None:
    """``transport.publish`` must emit a ``JointTrajectory`` on the command topic."""
    from trajectory_msgs.msg import JointTrajectory

    from tests.hil._ros_control_transport import RosControlHILTransport

    with _rclpy_session() as rclpy:
        node = rclpy.create_node("openral_hil_bridge_test_pub")
        helper = rclpy.create_node("openral_hil_bridge_test_pub_helper")
        try:
            transport = RosControlHILTransport(
                node,
                joint_names=["a", "b"],
                command_topic="/test/cmd",
                joint_state_topic="/test/states",
            )
            from rclpy.qos import QoSProfile, QoSReliabilityPolicy

            qos = QoSProfile(reliability=QoSReliabilityPolicy.RELIABLE, depth=10)
            received: list[Any] = []
            helper.create_subscription(
                JointTrajectory,
                "/test/cmd",
                received.append,
                qos,
            )

            deadline = time.monotonic() + 2.0
            while time.monotonic() < deadline and not received:
                transport.publish("/test/cmd", {"joint_targets": [[1.0, 2.0]]})
                rclpy.spin_once(helper, timeout_sec=0.05)
                transport.spin_once(timeout_sec=0.05)

            assert received, "JointTrajectory publish never reached the helper subscriber"
            traj = received[-1]
            assert list(traj.joint_names) == ["a", "b"]
            assert len(traj.points) == 1
            assert list(traj.points[0].positions) == [1.0, 2.0]
        finally:
            helper.destroy_node()
            node.destroy_node()


_needs_interbotix = pytest.mark.skipif(
    importlib.util.find_spec("interbotix_xs_msgs") is None,
    reason="interbotix_xs_msgs not installed — the ALOHA transport speaks the xs_sdk messages.",
)

_ALOHA_JOINTS = [
    f"{side}_{j}"
    for side in ("left", "right")
    for j in (
        "waist",
        "shoulder",
        "elbow",
        "forearm_roll",
        "wrist_angle",
        "wrist_rotate",
        "gripper",
    )
]


@_needs_interbotix
def test_aloha_bridge_publishes_xs_sdk_messages_and_merges_state() -> None:
    """Arm -> ``JointGroupCommand``, gripper -> ``JointSingleCommand``; state merged by side."""
    from interbotix_xs_msgs.msg import JointGroupCommand, JointSingleCommand
    from openral_hal.interbotix_transport import InterbotixXSTransport
    from rclpy.qos import QoSProfile, QoSReliabilityPolicy
    from sensor_msgs.msg import JointState as RosJointState

    with _rclpy_session() as rclpy:
        node = rclpy.create_node("openral_hil_aloha_bridge_test")
        helper = rclpy.create_node("openral_hil_aloha_bridge_test_helper")
        try:
            transport = InterbotixXSTransport(
                node,
                arm_namespaces=("t_left", "t_right"),
                joint_names=_ALOHA_JOINTS,
                gripper_name="gripper",
                gripper_position_range=(1.0, 2.0),
            )
            qos = QoSProfile(reliability=QoSReliabilityPolicy.RELIABLE, depth=10)
            groups: list[Any] = []
            singles: list[Any] = []
            helper.create_subscription(
                JointGroupCommand, "/t_left/commands/joint_group", groups.append, qos
            )
            helper.create_subscription(
                JointSingleCommand, "/t_left/commands/joint_single", singles.append, qos
            )
            state_pubs = {
                ns: helper.create_publisher(RosJointState, f"/{ns}/joint_states", qos)
                for ns in ("t_left", "t_right")
            }
            arm = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
            deadline = time.monotonic() + 2.0
            while time.monotonic() < deadline and not (
                groups and singles and {"left_gripper", "right_gripper"} <= transport._latest.keys()
            ):
                transport.publish("/t_left/commands/joint_group", {"name": "arm", "cmd": arm})
                transport.publish("/t_left/commands/joint_single", {"name": "gripper", "cmd": 1.5})
                for offset, pub in enumerate(state_pubs.values()):
                    msg = RosJointState()
                    msg.name = ["waist", "gripper", "left_finger"]
                    msg.position = [float(offset), 9.0, 1.25 + offset * 0.5]
                    msg.effort = [0.0, 40.0 + offset, 0.0]
                    pub.publish(msg)
                rclpy.spin_once(helper, timeout_sec=0.05)
                rclpy.spin_once(node, timeout_sec=0.05)
                rclpy.spin_once(node, timeout_sec=0.05)

            assert groups and singles, "xs_sdk command messages never received"
            assert groups[-1].name == "arm"
            assert list(groups[-1].cmd) == pytest.approx(arm)
            assert singles[-1].name == "gripper"
            assert singles[-1].cmd == pytest.approx(1.5)

            position = transport.state()["position"]
            assert isinstance(position, list)
            by_name = dict(zip(_ALOHA_JOINTS, position, strict=True))
            assert by_name["right_waist"] == pytest.approx(1.0)
            # The gripper is the finger position (as upstream get_qpos), not the
            # motor angle (9.0), which gripper_motor_positions reports instead.
            assert by_name["left_gripper"] == pytest.approx(0.25)  # (1.25 - 1) / (2 - 1)
            assert by_name["right_gripper"] == pytest.approx(0.75)
            assert transport.gripper_motor_positions() == {"left": 9.0, "right": 9.0}
            # xs_sdk effort is motor current (mA), not N·m: reported as not measured.
            assert transport.state()["effort"] == []
            # Only waist + gripper arrived per side: still infinitely stale.
            assert transport.last_arrival() == 0.0
        finally:
            helper.destroy_node()
            node.destroy_node()


@_needs_interbotix
def test_aloha_bridge_one_silent_arm_is_stale_and_missing() -> None:
    """Only the left ``xs_sdk`` streams: no freshness stamp, right joints listed missing.

    ``state`` zero-fills the right arm, so a hold built now would command it to
    the zero pose; ``last_arrival`` stays ``0.0`` (``AlohaHAL`` reads that as
    infinitely stale) and ``missing_joints`` names the silent arm. The gripper
    velocity is scaled onto the normalised range like its position.
    """
    from openral_hal.interbotix_transport import InterbotixXSTransport
    from rclpy.qos import QoSProfile, QoSReliabilityPolicy
    from sensor_msgs.msg import JointState as RosJointState

    with _rclpy_session() as rclpy:
        node = rclpy.create_node("openral_hil_aloha_bridge_silent_arm")
        helper = rclpy.create_node("openral_hil_aloha_bridge_silent_arm_helper")
        try:
            transport = InterbotixXSTransport(
                node,
                arm_namespaces=("s_left", "s_right"),
                joint_names=_ALOHA_JOINTS,
                gripper_name="gripper",
                gripper_position_range=(1.0, 3.0),
            )
            qos = QoSProfile(reliability=QoSReliabilityPolicy.RELIABLE, depth=10)
            left = helper.create_publisher(RosJointState, "/s_left/joint_states", qos)
            msg = RosJointState()
            msg.name = [n.removeprefix("left_") for n in _ALOHA_JOINTS[:7]] + ["left_finger"]
            msg.position = [0.0] * 7 + [2.0]
            msg.velocity = [0.0] * 7 + [1.0]
            deadline = time.monotonic() + 2.0
            while time.monotonic() < deadline and "left_gripper" not in transport._latest:
                left.publish(msg)
                rclpy.spin_once(node, timeout_sec=0.05)

            assert transport.missing_joints() == _ALOHA_JOINTS[7:]
            assert transport.last_arrival() == 0.0
            velocity = transport.state()["velocity"]
            assert isinstance(velocity, list)
            assert velocity[6] == pytest.approx(0.5)  # 1 m/s over a 2 m finger span
        finally:
            helper.destroy_node()
            node.destroy_node()


@_needs_interbotix
def test_aloha_bridge_never_freshens_a_joint_without_a_position() -> None:
    """Names without positions are not a measurement; an omitted joint ages.

    Both arms first send names with an empty ``position`` (nothing is cached), then
    full frames (fresh), then frames that omit ``shoulder``: the stream still
    arrives, but ``last_arrival`` stays at the last frame that carried it.
    """
    from openral_hal.interbotix_transport import InterbotixXSTransport
    from rclpy.qos import QoSProfile, QoSReliabilityPolicy
    from sensor_msgs.msg import JointState as RosJointState

    names = [n.removeprefix("left_") for n in _ALOHA_JOINTS[:7]] + ["left_finger"]

    with _rclpy_session() as rclpy:
        node = rclpy.create_node("openral_hil_aloha_bridge_positions")
        helper = rclpy.create_node("openral_hil_aloha_bridge_positions_helper")
        try:
            transport = InterbotixXSTransport(
                node,
                arm_namespaces=("p_left", "p_right"),
                joint_names=_ALOHA_JOINTS,
                gripper_name="gripper",
                gripper_position_range=(1.0, 3.0),
            )
            qos = QoSProfile(reliability=QoSReliabilityPolicy.RELIABLE, depth=10)
            pubs = [
                helper.create_publisher(RosJointState, f"/{ns}/joint_states", qos)
                for ns in ("p_left", "p_right")
            ]

            def pump(msg: Any, until: Any) -> None:  # reason: rclpy message + predicate
                deadline = time.monotonic() + 2.0
                while time.monotonic() < deadline and not until():
                    for pub in pubs:
                        pub.publish(msg)
                    rclpy.spin_once(node, timeout_sec=0.05)

            empty = RosJointState()
            empty.name = names
            sent = [0]

            def count_empty() -> bool:
                sent[0] += 1
                return sent[0] > 10

            pump(empty, count_empty)
            assert transport.missing_joints() == _ALOHA_JOINTS
            assert transport.last_arrival() == 0.0

            full = RosJointState()
            full.name = names
            full.position = [0.1] * 7 + [2.0]
            pump(full, lambda: transport.last_arrival() > 0.0)
            for _ in range(60):  # drain full frames still queued (depth 10 per arm)
                rclpy.spin_once(node, timeout_sec=0.02)
            partial_from = time.monotonic()
            assert 0.0 < transport.last_arrival() <= partial_from

            partial = RosJointState()
            partial.name = [n for n in names if n != "shoulder"]
            partial.position = [0.2] * 6 + [2.0]
            later = time.monotonic() + 0.3
            pump(partial, lambda: time.monotonic() > later)
            assert transport.last_arrival() <= partial_from  # shoulder never refreshed
        finally:
            helper.destroy_node()
            node.destroy_node()


@_needs_interbotix
def test_aloha_bridge_rejects_unknown_topic() -> None:
    """An unknown topic must raise ``ROSConfigError`` so HAL drift fails loudly."""
    from openral_core.exceptions import ROSConfigError
    from openral_hal.interbotix_transport import InterbotixXSTransport

    with _rclpy_session() as rclpy:
        node = rclpy.create_node("openral_hil_aloha_bridge_unknown_topic")
        try:
            transport = InterbotixXSTransport(
                node,
                arm_namespaces=("t_left", "t_right"),
                joint_names=_ALOHA_JOINTS,
                gripper_name="gripper",
                gripper_position_range=(1.0, 2.0),
            )
            with pytest.raises(ROSConfigError, match="no command publisher"):
                transport.publish("/t_left/commands/joint_trajectory", {"name": "arm", "cmd": []})
        finally:
            node.destroy_node()
