"""``twist_to_action_relay_node`` puts Nav2's ``/cmd_vel`` under the real safety kernel.

Real components (CLAUDE.md §1.11): the production relay process, the production
``safety_kernel_node`` booted from ``robots/r1pro/robot.yaml`` and ``robots/g1/robot.yaml``
(``body_twist``, no ``base_joints`` — the case the relay exists for), and real DDS on an isolated
``ROS_DOMAIN_ID``. The test plays Nav2: it publishes ``geometry_msgs/Twist`` on ``/cmd_vel``.

Pins: the candidate chunk's wire content; in-bound twists reach ``/openral/safe_action``;
silence after motion yields exactly one zero twist; an over-speed twist is vetoed + E-stops;
a ``base_joints`` manifest is refused (no double actuation with ``MobileBaseBridge``), and so is
a manifest without ``max_base_*`` bounds (the kernel would skip them; issue #405).

Gated on ``OPENRAL_TEST_ROS_LIVE=1``, listed in ``scripts/ros_live_tests.sh``. Locally::

    source /opt/ros/jazzy/setup.bash && just ros2-build && source install/setup.bash
    OPENRAL_TEST_ROS_LIVE=1 uv run pytest tests/integration/test_twist_to_action_relay_live.py
"""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import time
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from tests.sim.safety._kernel_subprocess import (
    activate_kernel_node,
    isolated_domain_id,
    start_kernel,
    terminate_kernel,
)

# Own DDS domain before any rclpy import; the subprocesses inherit it.
os.environ.setdefault("ROS_DOMAIN_ID", str(isolated_domain_id()))

pytestmark = pytest.mark.skipif(
    not os.getenv("OPENRAL_TEST_ROS_LIVE"),
    reason="live rclpy + real safety kernel — set OPENRAL_TEST_ROS_LIVE=1 and source "
    "install/setup.bash first.",
)

_REPO_ROOT = Path(__file__).resolve().parents[2]
_RELAY = (
    _REPO_ROOT
    / "packages"
    / "openral_nav2_bringup"
    / "openral_nav2_bringup"
    / "twist_to_action_relay_node.py"
)
_R1PRO = _REPO_ROOT / "robots" / "r1pro" / "robot.yaml"
_G1 = _REPO_ROOT / "robots" / "g1" / "robot.yaml"
_AMR = _REPO_ROOT / "robots" / "openamrobot_v2" / "robot.yaml"
_PANDA_MOBILE = _REPO_ROOT / "robots" / "panda_mobile" / "robot.yaml"
_BODY_TWIST = 7  # openral_core.CONTROL_MODE_TO_UINT8[BODY_TWIST]
_TIMEOUT_S = 0.3


def _relay(
    robot_yaml: Path, log_path: Path, *, cmd_vel_topic: str = "/cmd_vel", hal_mode: str = "sim"
) -> subprocess.Popen[bytes]:
    return subprocess.Popen(
        [
            sys.executable,
            str(_RELAY),
            "--ros-args",
            "-p",
            f"robot_yaml:={robot_yaml}",
            "-p",
            f"cmd_vel_timeout_s:={_TIMEOUT_S}",
            "-p",
            f"cmd_vel_topic:={cmd_vel_topic}",
            "-p",
            f"hal_mode:={hal_mode}",
        ],
        stdout=log_path.open("wb"),
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )


def _twist(vx: float, vy: float, wz: float) -> Any:
    from geometry_msgs.msg import Twist

    msg = Twist()
    msg.linear.x, msg.linear.y, msg.angular.z = vx, vy, wz
    return msg


# (manifest, base_frame, in-bound twist, over-bound twist). r1pro: 0.7 m/s, 0.3 rad/s;
# g1: 0.5 m/s, 1.0 rad/s; openamrobot_v2: 0.2 m/s, 0.5 rad/s. The last one declares
# base_joints: on real hardware it has no MobileBaseBridge, and its platform's own navigation
# twist comes in on a topic of its own (PlatformBaseHAL nav_twist_topic).
_CASES = [
    pytest.param(
        _R1PRO, "base_link", (0.4, 0.3, 0.2), (0.6, 0.6, 0.0), "sim", "/cmd_vel", id="r1pro"
    ),
    pytest.param(_G1, "pelvis", (0.3, 0.2, 0.8), (0.4, 0.4, 0.0), "sim", "/cmd_vel", id="g1"),
    pytest.param(
        _AMR,
        "base_footprint",
        (0.15, 0.0, 0.3),
        (0.3, 0.0, 0.0),
        "real",
        "/platform/nav_twist",
        id="openamrobot_v2_real",
    ),
]


@pytest.mark.parametrize(
    ("manifest", "base_frame", "in_bound", "over_bound", "hal_mode", "topic"), _CASES
)
def test_relay_routes_cmd_vel_through_the_kernel(
    tmp_path: Path,
    manifest: Path,
    base_frame: str,
    in_bound: tuple[float, float, float],
    over_bound: tuple[float, float, float],
    hal_mode: str,
    topic: str,
) -> None:
    pytest.importorskip("openral_msgs")
    import rclpy
    from openral_core import RobotDescription
    from openral_msgs.msg import ActionChunk
    from rclpy.executors import SingleThreadedExecutor
    from rclpy.qos import QoSDurabilityPolicy, QoSProfile, QoSReliabilityPolicy
    from std_msgs.msg import Empty

    kernel_name = f"relay_kernel_{uuid.uuid4().hex[:8]}"
    kernel = start_kernel(
        RobotDescription.from_yaml(str(manifest)), kernel_name, log_path=tmp_path / "kernel.log"
    )
    relay = _relay(manifest, tmp_path / "relay.log", cmd_vel_topic=topic, hal_mode=hal_mode)
    rclpy.init()
    try:
        helper = rclpy.create_node(f"relay_helper_{uuid.uuid4().hex[:6]}")
        assert activate_kernel_node(kernel_name, helper, service_timeout_s=20.0), (
            tmp_path / "kernel.log"
        ).read_text(errors="replace")
        qos = QoSProfile(
            reliability=QoSReliabilityPolicy.RELIABLE,
            durability=QoSDurabilityPolicy.VOLATILE,
            depth=50,
        )
        candidates: list[Any] = []
        safe: list[Any] = []
        estops: list[Any] = []
        cand_sub = helper.create_subscription(
            ActionChunk, "/openral/candidate_action", candidates.append, qos
        )
        safe_sub = helper.create_subscription(ActionChunk, "/openral/safe_action", safe.append, qos)
        helper.create_subscription(Empty, "/openral/estop", estops.append, 10)
        from geometry_msgs.msg import Twist

        cmd_vel = helper.create_publisher(Twist, topic, 10)
        executor = SingleThreadedExecutor()
        executor.add_node(helper)

        def spin(seconds: float) -> None:
            end = time.monotonic() + seconds
            while time.monotonic() < end:
                executor.spin_once(timeout_sec=0.02)

        def spin_until(done: Callable[[], bool], timeout_s: float) -> None:
            end = time.monotonic() + timeout_s
            while time.monotonic() < end and not done():
                executor.spin_once(timeout_sec=0.02)

        spin_until(
            lambda: (
                cmd_vel.get_subscription_count() >= 1
                and cand_sub.get_publisher_count() >= 1
                and safe_sub.get_publisher_count() >= 1
                and helper.count_subscribers("/openral/candidate_action") >= 2
            ),
            20.0,
        )
        spin(1.0)  # the relay and the kernel match each other on their own time
        assert relay.poll() is None, (tmp_path / "relay.log").read_text(errors="replace")
        assert cmd_vel.get_subscription_count() >= 1, "relay never subscribed"

        # In-bound: Nav2-style 10 Hz stream.
        vx, vy, wz = in_bound
        # The counts above are this side's. On Fast DDS the relay or the kernel may find us later,
        # and the first twist is then lost (3 of 28): count once one has come through both. These
        # are slower, so that one still on its way is not taken for one of the five.
        connecting = [vx / 2, vy / 2, 0.0, 0.0, 0.0, wz / 2]
        deadline = time.monotonic() + 20.0
        while not (candidates and safe) and time.monotonic() < deadline:
            cmd_vel.publish(_twist(vx / 2, vy / 2, wz / 2))
            spin(0.1)
        assert candidates and safe, "no twist came through the relay and the kernel"
        candidates.clear()
        safe.clear()
        for _ in range(5):
            cmd_vel.publish(_twist(vx, vy, wz))
            spin(0.1)

        def moving_chunks() -> list[Any]:
            return [
                c for c in candidates if any(c.flat) and list(c.flat) != pytest.approx(connecting)
            ]

        spin_until(lambda: len(moving_chunks()) >= 5 and bool(safe), 5.0)
        moving = moving_chunks()
        assert len(moving) == 5, [list(c.flat) for c in candidates]
        chunk = moving[0]
        assert chunk.control_mode == _BODY_TWIST
        assert (chunk.horizon, chunk.n_dof) == (1, 6)
        assert list(chunk.flat) == pytest.approx([vx, vy, 0.0, 0.0, 0.0, wz])
        assert chunk.frame_id == base_frame
        assert any(list(c.flat) == pytest.approx(list(chunk.flat)) for c in safe), (
            "in-bound twist must reach safe_action"
        )
        assert not estops

        # Nav2 goes silent: exactly one zero, and it too passes the kernel. After the last of the
        # five: a slow machine may have paused between two of them, which brings a zero too.
        spin(_TIMEOUT_S * 5)
        last = max(i for i, c in enumerate(candidates) if any(c.flat))
        zeros = candidates[last + 1 :]
        assert len(zeros) == 1, [list(c.flat) for c in zeros]
        assert list(zeros[0].flat) == [0.0] * 6
        assert list(safe[-1].flat) == [0.0] * 6, "stale zero must reach safe_action"

        # Over-speed (‖v‖ above the manifest bound): reaches the kernel, never the HAL.
        n_safe = len(safe)
        ox, oy, owz = over_bound
        cmd_vel.publish(_twist(ox, oy, owz))
        spin_until(lambda: bool(estops), 5.0)
        spin(0.2)
        assert any(list(c.flat)[:2] == pytest.approx([ox, oy]) for c in candidates)
        assert all(list(c.flat)[:2] != pytest.approx([ox, oy]) for c in safe[n_safe:])
        assert estops, "kernel must E-stop on an over-speed /cmd_vel"
    finally:
        rclpy.shutdown()
        try:
            # An early-exited relay is already reaped; killpg would raise and mask the failure.
            if relay.poll() is None:
                # SIGTERM is what `ros2 launch` escalates to; Jazzy rclpy handles it.
                os.killpg(relay.pid, signal.SIGTERM)
                try:
                    relay.wait(timeout=10)
                finally:
                    if relay.poll() is None:
                        os.killpg(relay.pid, signal.SIGKILL)
        finally:
            terminate_kernel(kernel)
    assert relay.returncode is not None and relay.returncode >= 0, "relay ignored SIGTERM"


def test_relay_refuses_a_base_joints_manifest_in_sim(tmp_path: Path) -> None:
    """``panda_mobile``'s ``/cmd_vel`` belongs to ``MobileBaseBridge`` (ADR-0040/0099)."""
    pytest.importorskip("openral_msgs")
    log = tmp_path / "relay.log"
    relay = _relay(_PANDA_MOBILE, log)
    try:
        code = relay.wait(timeout=30)
    finally:
        if relay.poll() is None:
            relay.kill()
    assert code != 0
    assert "declares base_joints" in log.read_text(errors="replace")


def test_relay_refuses_a_manifest_without_base_bounds(tmp_path: Path) -> None:
    """Without ``max_base_*`` the kernel skips the BODY_TWIST bound (issue #405)."""
    pytest.importorskip("openral_msgs")
    import yaml

    data = yaml.safe_load(_G1.read_text())
    del data["safety"]["max_base_linear_speed_m_s"]
    unbounded = tmp_path / "robot.yaml"
    unbounded.write_text(yaml.safe_dump(data))
    log = tmp_path / "relay.log"
    relay = _relay(unbounded, log)
    try:
        code = relay.wait(timeout=30)
    finally:
        if relay.poll() is None:
            relay.kill()
    assert code != 0
    assert "does not declare both" in log.read_text(errors="replace")
