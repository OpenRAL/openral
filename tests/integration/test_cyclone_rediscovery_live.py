"""Under ``openral deploy`` a Cyclone node announces itself every second, not every 8 s.

Two Cyclone processes that lose each other for longer than the 10 s lease (a cable out, a frozen
process) find each other again with the next announcement. Until then an E-STOP pressed on one
side is not heard on the other: measured up to 7 s after everything was running again.

On a graph that stays on this host, Cyclone announces a participant to every other participant's
port on the loopback interface. The test listens on one of those ports. Asserted: with the
environment of ``openral deploy`` a real node is heard about once a second; without it, it is not,
so the setting is what does it.
"""

from __future__ import annotations

import os
import socket
import subprocess
import sys
import time

import pytest

_LIVE = os.environ.get("OPENRAL_TEST_ROS_LIVE") == "1" and bool(os.environ.get("ROS_DISTRO"))
pytestmark = pytest.mark.skipif(
    not _LIVE,
    reason="live-ROS test — set OPENRAL_TEST_ROS_LIVE=1 with ROS 2 sourced "
    "(scripts/ros_live_tests.sh does both).",
)
if _LIVE:
    pytest.importorskip("rclpy")

from openral_cli.deploy_sim import CYCLONEDDS_URI_ENV, _apply_rmw_default  # noqa: E402

from tests.integration._ros_pkg import ros_pkg_available  # noqa: E402
from tests.sim.safety._kernel_subprocess import isolated_domain_id  # noqa: E402

#: RTPS well-known ports: participant ``i`` of a domain listens on 7410 + 250 * domain + 2 * i.
#: A high ``i`` within the range Cyclone announces to, which no other process takes.
_FREE_PARTICIPANT = 25
_NODE = """
import time, rclpy
rclpy.init(); node = rclpy.create_node("openral_announcing"); print("up", flush=True)
time.sleep(60)
"""
#: Past the extra announcements at start-up.
_SETTLE_S = 3.0
_LISTEN_S = 5.0


def _announcements(env: dict[str, str]) -> int:
    """How often a node started with ``env`` announces itself to one port within 5 s."""
    port = 7410 + 250 * int(env["ROS_DOMAIN_ID"]) + 2 * _FREE_PARTICIPANT
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as listener:
        listener.bind(("127.0.0.1", port))
        node = subprocess.Popen(
            [sys.executable, "-c", _NODE], env=env, stdout=subprocess.PIPE, text=True
        )
        try:
            assert node.stdout is not None and node.stdout.readline() == "up\n"
            heard = 0
            begin = time.monotonic() + _SETTLE_S
            while (now := time.monotonic()) < begin + _LISTEN_S:
                listener.settimeout(begin + _LISTEN_S - now)
                try:
                    packet = listener.recv(65535)
                except TimeoutError:
                    break
                heard += time.monotonic() >= begin and packet.startswith(b"RTPS")
        finally:
            node.kill()
            node.wait()
    return heard


def test_a_deploy_node_on_cyclone_announces_itself_every_second() -> None:
    if not ros_pkg_available("rmw_cyclonedds_cpp"):
        pytest.skip("rmw_cyclonedds_cpp is not installed")
    env = {
        **os.environ,
        "ROS_DOMAIN_ID": str(isolated_domain_id()),
        "ROS_AUTOMATIC_DISCOVERY_RANGE": "LOCALHOST",
        "RMW_IMPLEMENTATION": "rmw_cyclonedds_cpp",
    }
    env.pop(CYCLONEDDS_URI_ENV, None)
    assert _announcements(env) <= 2, "Cyclone announces itself often without the setting too"
    _apply_rmw_default(env)
    assert _announcements(env) >= 4
