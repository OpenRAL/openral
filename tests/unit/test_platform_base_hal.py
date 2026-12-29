"""``PlatformBaseHAL`` against live ROS topics.

The platform stack is outside OpenRAL, so the test node plays it at the process
boundary: it publishes ``nav_msgs/Odometry`` and listens on the twist topic. The HAL
under test is real, on a real ``rclpy`` node. Skipped when rclpy or the message
packages are not importable.
"""

from __future__ import annotations

import math
import signal
import subprocess
import sys
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest
from openral_core import Action, ControlMode, RobotDescription, ROSConfigError
from openral_core.exceptions import (
    ROSCapabilityMismatch,
    ROSEStopRequested,
    ROSPerceptionStale,
)

rclpy = pytest.importorskip("rclpy")
pytest.importorskip("nav_msgs.msg")
pytest.importorskip("geometry_msgs.msg")

from geometry_msgs.msg import Twist  # noqa: E402
from nav_msgs.msg import Odometry  # noqa: E402
from openral_hal.platform_base import PlatformBaseHAL  # noqa: E402
from rclpy.exceptions import InvalidHandle, InvalidTopicNameException  # noqa: E402

_MANIFEST = Path(__file__).resolve().parents[2] / "robots" / "openamrobot_v2" / "robot.yaml"


def _base_description() -> RobotDescription:
    robot = RobotDescription.from_yaml(str(_MANIFEST))
    base = [j for j in robot.joints if j.name in (robot.base_joints or [])]
    return robot.model_copy(update={"joints": base, "end_effectors": []})


@pytest.fixture
def rig(ros_init: None) -> Iterator[tuple[Any, PlatformBaseHAL, Any, list[Any]]]:
    node = rclpy.create_node("platform_base_hal_test")
    hal = PlatformBaseHAL(
        description=_base_description(),
        odom_topic="/test_platform/odom",
        cmd_vel_topic="/test_platform/cmd_vel",
        staleness_limit_s=0.5,
    )
    hal.attach_ros_node(node)
    hal.connect()
    odom_pub = node.create_publisher(Odometry, "/test_platform/odom", 10)
    got: list[Any] = []
    node.create_subscription(Twist, "/test_platform/cmd_vel", got.append, 10)
    _spin_until(node, lambda: hal._pub.get_subscription_count() == 1)  # else a twist gets lost
    yield node, hal, odom_pub, got
    hal.disconnect()
    node.destroy_node()


def _spin(node: object, seconds: float) -> None:
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        rclpy.spin_once(node, timeout_sec=0.02)


def _spin_until(node: object, done: Callable[[], bool], timeout_s: float = 10.0) -> None:
    end = time.monotonic() + timeout_s
    while not done() and time.monotonic() < end:
        rclpy.spin_once(node, timeout_sec=0.02)
    assert done(), "timed out"


def _odom(x: float, y: float, yaw: float, vx: float, wz: float) -> Odometry:
    msg = Odometry()
    msg.pose.pose.position.x, msg.pose.pose.position.y = x, y
    msg.pose.pose.orientation.z, msg.pose.pose.orientation.w = math.sin(yaw / 2), math.cos(yaw / 2)
    msg.twist.twist.linear.x, msg.twist.twist.angular.z = vx, wz
    return msg


def _twist(vx: float, vy: float, wz: float) -> Action:
    return Action(
        control_mode=ControlMode.BODY_TWIST, horizon=1, body_twist=[(vx, vy, 0.0, 0.0, 0.0, wz)]
    )


def test_another_publisher_on_the_drive_topic_stops_the_base(
    rig: tuple[Any, PlatformBaseHAL, Any, list[Any]],
) -> None:
    """A second publisher (the platform's own Nav2, left on its old topic) skips the kernel."""
    node, hal, _, got = rig
    _another_publisher_stops_the_base(node, hal, got, "/test_platform/cmd_vel")


def _another_publisher_stops_the_base(
    node: Any, hal: PlatformBaseHAL, got: list[Any], topic: str
) -> None:
    drivers = node.get_publishers_info_by_topic
    _spin_until(node, lambda: hal._pub.get_subscription_count() == 1 and len(drivers(topic)) == 1)
    hal.send_action(_twist(0.1, 0.0, 0.0))
    _spin_until(node, lambda: [m.linear.x for m in got] == [0.1])
    platform_nav = node.create_publisher(Twist, topic, 1)
    _spin_until(node, lambda: len(drivers(topic)) == 2)
    with pytest.raises(ROSCapabilityMismatch, match="around the safety kernel"):
        hal.send_action(_twist(0.1, 0.0, 0.0))
    _spin_until(node, lambda: len(got) == 2)
    assert [m.linear.x for m in got] == [0.1, 0.0], "the last twist must not stand"
    node.destroy_publisher(platform_nav)
    _spin_until(node, lambda: len(drivers(topic)) == 1)
    hal.send_action(_twist(0.1, 0.0, 0.0))


def test_another_publisher_is_found_on_a_remapped_drive_topic(ros_init: None) -> None:
    node = rclpy.create_node(
        "platform_base_hal_remapped",
        cli_args=["--ros-args", "-r", "/test_platform/cmd_vel:=/robot_7/cmd_vel"],
    )
    hal = PlatformBaseHAL(description=_base_description(), cmd_vel_topic="/test_platform/cmd_vel")
    got: list[Any] = []
    try:
        hal.attach_ros_node(node)
        hal.connect()
        node.create_subscription(Twist, "/robot_7/cmd_vel", got.append, 10)
        _another_publisher_stops_the_base(node, hal, got, "/robot_7/cmd_vel")
    finally:
        hal.disconnect()
        node.destroy_node()


@pytest.mark.parametrize("cmd_vel_topic", [None, "/platform/nav_twist", "platform/nav_twist"])
def test_the_platforms_twist_needs_a_separate_topic_for_the_checked_one(
    cmd_vel_topic: str | None,
) -> None:
    with pytest.raises(ROSConfigError, match="needs a different cmd_vel_topic"):
        PlatformBaseHAL(
            description=_base_description(),
            cmd_vel_topic=cmd_vel_topic,
            nav_twist_topic="/platform/nav_twist",
        )


def test_state_is_the_odometry_pose(rig: tuple[Any, PlatformBaseHAL, Any, list[Any]]) -> None:
    node, hal, odom_pub, _ = rig
    with pytest.raises(ROSPerceptionStale):
        hal.read_state()  # nothing received yet
    for _ in range(5):
        odom_pub.publish(_odom(1.5, -0.5, 0.7, 0.2, 0.1))
        _spin(node, 0.05)
    state = hal.read_state()
    assert state.name == ["base_x", "base_y", "base_yaw"]
    assert state.position == pytest.approx([1.5, -0.5, 0.7])
    assert hal.base_twist[0] == pytest.approx(0.2)
    assert hal.base_twist[5] == pytest.approx(0.1)
    # Joint rates are odom-frame: body vx=0.2 at yaw 0.7 splits across base_x/base_y.
    assert state.velocity == pytest.approx([0.2 * math.cos(0.7), 0.2 * math.sin(0.7), 0.1])
    # Wall-clock stamp (the lifecycle republisher's domain), within a second of now.
    assert abs(state.stamp_ns - time.time_ns()) < 1_000_000_000
    _spin(node, 0.6)
    with pytest.raises(ROSPerceptionStale):
        hal.read_state()  # odometry stopped: stale, never the last value forever


def test_body_twist_reaches_the_platform_and_vy_is_refused(
    rig: tuple[Any, PlatformBaseHAL, Any, list[Any]],
) -> None:
    node, hal, _, got = rig
    _spin(node, 0.2)  # discovery
    hal.send_action(_twist(0.25, 0.0, 0.4))
    _spin(node, 0.3)
    assert got, "no Twist reached the platform topic"
    assert (got[-1].linear.x, got[-1].angular.z) == pytest.approx((0.25, 0.4))
    with pytest.raises(ROSConfigError, match="differential"):
        hal.send_action(_twist(0.0, 0.1, 0.0))


def test_estop_commands_zero_twist_and_raises(
    rig: tuple[Any, PlatformBaseHAL, Any, list[Any]],
) -> None:
    node, hal, _, got = rig
    _spin(node, 0.2)
    hal.send_action(_twist(0.3, 0.0, 0.0))
    with pytest.raises(ROSEStopRequested):
        hal.estop()
    _spin(node, 0.3)
    assert (got[-1].linear.x, got[-1].angular.z) == (0.0, 0.0)


def _composite(node: Any) -> Any:  # reason: ComposedHAL, imported lazily
    """Base + held lift, composed over the openamrobot_v2 manifest narrowed to those joints."""
    from openral_hal.composed import ComposedHAL

    robot = RobotDescription.from_yaml(str(_MANIFEST))
    keep = {*(robot.base_joints or []), "lift_joint"}
    description = robot.model_copy(
        update={"joints": [j for j in robot.joints if j.name in keep], "end_effectors": []}
    )
    hal = ComposedHAL(
        description=description,
        parts=[
            {
                "entry": "openral_hal.platform_base:PlatformBaseHAL",
                "joints": list(robot.base_joints or []),
                "params": {
                    "odom_topic": "/test_platform/odom",
                    "cmd_vel_topic": "/test_platform/cmd_vel",
                },
            },
            {
                "entry": "openral_hal.composed:HeldJointsHAL",
                "joints": ["lift_joint"],
                "params": {"positions": {"lift_joint": 0.1}},
            },
        ],
        staleness_limit_s=0.2,
    )
    hal.attach_ros_node(node)
    hal.connect()
    return hal


def test_a_failed_base_stop_is_not_reported_as_a_clean_stop(ros_init: None) -> None:
    """The base's zero-twist publish fails: that error propagates, not ROSEStopRequested.

    Raising the success-shaped ROSEStopRequested over it sent the lifecycle node down its
    "hardware estop completed" path with the base never told to stop.
    """
    node = rclpy.create_node("composed_estop_test")
    try:
        hal = _composite(node)
        base = hal._parts[0]
        node.destroy_publisher(base._pub)  # the platform publisher is gone
        with pytest.raises(Exception) as caught:  # reason: rclpy's own error type
            hal.estop()
        assert not isinstance(caught.value, ROSEStopRequested)
        assert any("PlatformBaseHAL" in note for note in caught.value.__notes__)
    finally:
        node.destroy_node()


def test_a_tick_that_leaves_the_base_alone_does_not_need_fresh_odometry(
    ros_init: None,
) -> None:
    """``last_applied_action`` fills uncommanded joints from the last read, not a new one.

    Re-reading every part on each slot tick tied the arms to base odometry: one EKF
    pause past the staleness window failed every arm tick.
    """
    from openral_core import Action

    node = rclpy.create_node("composed_tick_test")
    try:
        hal = _composite(node)
        odom_pub = node.create_publisher(Odometry, "/test_platform/odom", 10)
        for _ in range(5):
            odom_pub.publish(_odom(2.0, 1.0, 0.5, 0.0, 0.0))
            _spin(node, 0.05)
        hal.read_state()
        time.sleep(0.3)  # odometry is now past the 0.2 s window
        with pytest.raises(ROSPerceptionStale):
            hal.read_state()
        common = {"horizon": 1, "tick_index": 1, "tick_group_size": 2, "runner_session_id": 3}
        hal.send_action(  # a held-lift slot and a zero twist: no base joint target
            Action(
                control_mode=ControlMode.JOINT_POSITION,
                joint_targets=[[0.0, 0.0, 0.0, 0.1]],
                joint_names=["lift_joint"],
                **common,
            )
        )
        hal.send_action(_twist(0.0, 0.0, 0.0).model_copy(update=common))
        applied = hal.last_applied_action
        assert applied is not None and applied.joint_targets is not None
        assert applied.joint_targets[-1] == pytest.approx([2.0, 1.0, 0.5, 0.1])
    finally:
        node.destroy_node()


def test_the_odom_timer_survives_missing_odometry(
    rig: tuple[Any, PlatformBaseHAL, Any, list[Any]],
) -> None:
    """No platform odometry yet: the bridge skips /odom instead of killing the executor.

    ``base_pose`` raises ``ROSPerceptionStale``; out of an rclpy timer callback that ended
    ``spin`` and the HAL node, with the base on its last twist.
    """
    from openral_hal.mobile_base_bridge import MobileBaseBridge

    node, hal, _, _ = rig
    seen: list[Any] = []
    node.create_subscription(Odometry, "/odom", seen.append, 10)
    bridge = MobileBaseBridge(node, hal, _base_description())
    bridge.setup()
    try:
        with pytest.raises(ROSPerceptionStale):
            _ = hal.base_pose
        bridge._publish_odom()  # the timer's body; must not raise
        _spin(node, 0.2)
        assert seen == []
    finally:
        bridge.teardown()


def test_effort_is_unmeasured_never_zero(ros_init: None) -> None:
    """Odometry and a held lift measure no effort: empty, never 0.0 (a torque observer
    reads 0.0 as an unloaded joint), and the composite keeps that absence."""
    node = rclpy.create_node("composed_effort_test")
    try:
        hal = _composite(node)
        odom_pub = node.create_publisher(Odometry, "/test_platform/odom", 10)
        for _ in range(5):
            odom_pub.publish(_odom(0.0, 0.0, 0.0, 0.0, 0.0))
            _spin(node, 0.05)
        assert hal._parts[0].read_state().effort == []
        assert hal.read_state().effort == []
    finally:
        node.destroy_node()


def test_a_twist_that_nothing_follows_ends(
    rig: tuple[Any, PlatformBaseHAL, Any, list[Any]],
) -> None:
    """The kernel hangs, or the relay is gone: the platform would drive on its last twist."""
    node, hal, _, got = rig
    for _ in range(2):  # it ends every time, not only once
        got.clear()
        hal.send_action(_twist(0.1, 0.0, 0.0))
        time.sleep(0.8)  # nothing spins the node: a stuck arm driver blocks it like this
        _spin(node, 0.3)
        assert [m.linear.x for m in got][:2] == [0.1, 0.0]
        assert not any(m.linear.x for m in got[1:])
    got.clear()
    _spin(node, 0.8)
    assert not got, "it stands: nothing more to say, the platform may take another input"


def test_a_stop_that_could_not_be_sent_is_sent_again(
    rig: tuple[Any, PlatformBaseHAL, Any, list[Any]],
) -> None:
    """The one zero of an E-stop fails: the base must not keep its last twist."""
    node, hal, _, got = rig
    works = hal._pub
    gone = node.create_publisher(Twist, "/test_platform/cmd_vel", 1)
    node.destroy_publisher(gone)
    _spin_until(node, lambda: node.count_publishers("/test_platform/cmd_vel") == 1)
    took = []
    for _ in range(3):  # the best of three: a busy computer delays one
        got.clear()
        hal.send_action(_twist(0.1, 0.0, 0.0))
        _spin_until(node, lambda: [m.linear.x for m in got] == [0.1])
        hal._pub = gone  # publishing on it raises, as rclpy does for a publisher it cannot use
        try:
            with pytest.raises(InvalidHandle):
                hal.estop()
        finally:
            hal._pub = works
        failed_at = time.monotonic()
        _spin_until(node, lambda: len(got) > 1, 5.0)
        took.append(time.monotonic() - failed_at)
        _spin(node, 0.5)  # its repeats
        assert not any(m.linear.x for m in got[1:])
    assert min(took) < 0.3, "sent again only once the hold is over"


def test_the_last_stop_goes_on_after_a_zero_that_fails(
    rig: tuple[Any, PlatformBaseHAL, Any, list[Any]],
) -> None:
    """Ctrl+C: the first zero failed, no other was sent, and the publisher was destroyed."""
    node, hal, _, got = rig
    works = hal._pub
    gone = node.create_publisher(Twist, "/test_platform/cmd_vel", 1)
    node.destroy_publisher(gone)
    hal.send_action(_twist(0.1, 0.0, 0.0))
    _spin_until(node, lambda: [m.linear.x for m in got] == [0.1])
    hal._pub = gone  # publishing on it raises
    drive, failed = hal._drive, []

    def works_again_after_a_failure(vx: float, vy: float, wz: float) -> None:
        try:
            drive(vx, vy, wz)
        except InvalidHandle:
            failed.append(vx)
            hal._pub = works
            raise

    hal._drive = works_again_after_a_failure  # type: ignore[method-assign]  # reason: observes it
    try:
        hal.disconnect()
    finally:
        hal._pub = works  # the fixture releases it
    assert failed == [0.0]
    _spin(node, 0.3)
    assert len(got) > 1 and not any(m.linear.x for m in got[1:])


def test_a_finished_estop_keeps_to_its_time_and_disconnect_repeats_it(
    rig: tuple[Any, PlatformBaseHAL, Any, list[Any]],
) -> None:
    """The repeats alone took 0.25 s, whatever was left before the process is killed."""
    node, hal, _, got = rig
    hal.send_action(_twist(0.1, 0.0, 0.0))
    _spin_until(node, lambda: [m.linear.x for m in got] == [0.1])
    for timeout_s in (0.0, 0.1):
        got.clear()
        asked = time.monotonic()
        with pytest.raises(ROSEStopRequested):
            hal.finish_estop(timeout_s=timeout_s)
        assert time.monotonic() - asked < timeout_s + 0.1
        _spin_until(node, lambda: bool(got))
        assert not any(m.linear.x for m in got)
    _spin(node, 0.2)
    got.clear()
    asked = time.monotonic()
    pub = hal._pub
    hal.disconnect()  # nothing hurries it: all its zeros, one per check
    assert pub is not None and hal._pub is None
    assert time.monotonic() - asked >= 0.25
    _spin_until(node, lambda: len(got) == 5)


_PLATFORM = """
import rclpy
from geometry_msgs.msg import Twist
rclpy.init()
node = rclpy.create_node("test_platform")
node.create_subscription(
    Twist, "/test_platform/cmd_vel", lambda m: print(m.linear.x, flush=True), 10
)
rclpy.spin(node)
"""


def test_a_finished_estop_that_nobody_confirmed_is_left_to_disconnect(
    rig: tuple[Any, PlatformBaseHAL, Any, list[Any]], tmp_path: Path
) -> None:
    """The link to the platform is down for a moment: ``disconnect`` must say it again."""
    node, hal, _, _ = rig
    heard = tmp_path / "heard"
    with heard.open("w") as out:
        platform = subprocess.Popen([sys.executable, "-c", _PLATFORM], stdout=out)
    try:
        _spin_until(node, lambda: hal._pub.get_subscription_count() == 2, 30.0)

        def drives() -> bool:
            hal.send_action(_twist(0.1, 0.0, 0.0))
            return "0.1" in heard.read_text()

        _spin_until(node, drives)
        platform.send_signal(signal.SIGSTOP)
        with pytest.raises(ROSEStopRequested):
            hal.finish_estop(timeout_s=0.83)
        assert hal._stop_owed
        platform.send_signal(signal.SIGCONT)
        hal.disconnect()
        assert not hal._stop_owed
        _spin_until(node, lambda: heard.read_text().split()[-5:] == ["0.0"] * 5)
    finally:
        platform.kill()
        platform.wait()


def test_a_last_stop_that_never_got_out_is_not_a_clean_disconnect(
    rig: tuple[Any, PlatformBaseHAL, Any, list[Any]],
) -> None:
    """The lifecycle node's cleanup, and a ``ComposedHAL``, go by what ``disconnect`` raises."""
    node, hal, _, _ = rig
    works = hal._pub
    gone = node.create_publisher(Twist, "/test_platform/cmd_vel", 1)
    node.destroy_publisher(gone)
    hal._pub = gone  # publishing on it raises
    try:
        with pytest.raises(InvalidHandle):
            hal.disconnect()
        assert hal._pub is None  # its endpoints are released all the same
    finally:
        node.destroy_publisher(works)


def test_pauses_of_normal_driving_do_not_stop_the_base(
    rig: tuple[Any, PlatformBaseHAL, Any, list[Any]],
) -> None:
    node, hal, _, got = rig
    for pause in (0.05, 0.1, 0.3, 0.05, 0.4, 0.05):
        hal.send_action(_twist(0.1, 0.0, 0.0))
        _spin(node, pause)
    assert [m.linear.x for m in got] == [0.1] * 6


def test_a_failed_attach_leaves_no_endpoint_behind(ros_init: None) -> None:
    """The node may be configured again: what the failed HAL left would count beside the new one."""
    node = rclpy.create_node("platform_base_hal_retried")
    hal = PlatformBaseHAL(description=_base_description(), cmd_vel_topic="/not a topic")
    before = len(list(node.publishers)), len(list(node.subscriptions))
    try:
        with pytest.raises(InvalidTopicNameException):
            hal.attach_ros_node(node)
        assert (len(list(node.publishers)), len(list(node.subscriptions))) == before
    finally:
        node.destroy_node()


def test_disconnect_releases_the_ros_endpoints(
    rig: tuple[Any, PlatformBaseHAL, Any, list[Any]],
) -> None:
    """The lifecycle node outlives the HAL; a kept subscription would feed a dead one."""
    node, hal, _, _ = rig
    # The graph shows an endpoint of this process some milliseconds after it was created.
    _spin_until(node, lambda: node.count_subscribers("/test_platform/odom") == 1)
    assert node.count_publishers("/test_platform/cmd_vel") == 1  # attach waited for this one
    hal.disconnect()
    _spin_until(node, lambda: node.count_publishers("/test_platform/cmd_vel") == 0)
    _spin_until(node, lambda: node.count_subscribers("/test_platform/odom") == 0)
    hal.disconnect()  # idempotent


def test_without_a_command_topic_the_base_is_odometry_only(ros_init: None) -> None:
    """No ``cmd_vel_topic``: no publisher, a zero twist is a no-op, motion is refused."""
    node = rclpy.create_node("platform_base_odom_only_test")
    hal = PlatformBaseHAL(description=_base_description(), odom_topic="/odom_only/odom")
    try:
        hal.attach_ros_node(node)
        hal.connect()
        assert hal._pub is None
        assert not [
            n
            for n, _ in node.get_publisher_names_and_types_by_node(
                node.get_name(), node.get_namespace()
            )
            if n.endswith("cmd_vel")
        ]
        hal.send_action(_twist(0.0, 0.0, 0.0))
        with pytest.raises(ROSCapabilityMismatch, match="odometry-only"):
            hal.send_action(_twist(0.2, 0.0, 0.0))
        with pytest.raises(ROSEStopRequested):
            hal.estop()
    finally:
        hal.disconnect()
        node.destroy_node()


def test_attach_returns_once_its_own_publisher_counts(ros_init: None) -> None:
    """``check_action`` takes this part's publisher off the count: uncounted, it hides another."""
    node = rclpy.create_node("platform_base_own_publisher_test")
    parts = []
    try:
        for i in range(100):  # Cyclone DDS shows some of them late
            hal = PlatformBaseHAL(description=_base_description(), cmd_vel_topic=f"/own_{i}/twist")
            hal.attach_ros_node(node)
            parts.append(hal)
            assert node.count_publishers(f"/own_{i}/twist") == 1, i
    finally:
        for hal in parts:
            hal.disconnect()
        node.destroy_node()
