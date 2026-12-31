"""Under ``openral deploy`` a Cyclone node announces itself every second, not every 8 s.

Two Cyclone processes that lose each other for longer than the 10 s lease (a cable out, a frozen
process) find each other again with the next announcement. Until then an E-STOP pressed on one
side is not heard on the other: measured up to 7 s after everything was running again.

On a graph that stays on this host, Cyclone announces a participant to every other participant's
port on the loopback interface. The test listens on one of those ports. Asserted: with the
environment of ``openral deploy`` a real node is heard about once a second; without it, it is not,
so the setting is what does it.

Cyclone also gives only 32 programs of a computer a node; a deploy with Nav2 is larger. Asserted
with 40 real nodes: 32 start without the settings and all with them, then ``openral estop reset``
gets its node too, and so does a program started by hand with the line of the documentation.
"""

from __future__ import annotations

import os
import socket
import subprocess
import sys
import time
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager, suppress
from pathlib import Path

import pytest

_LIVE = os.environ.get("OPENRAL_TEST_ROS_LIVE") == "1" and bool(os.environ.get("ROS_DISTRO"))
pytestmark = pytest.mark.skipif(
    not _LIVE,
    reason="live-ROS test — set OPENRAL_TEST_ROS_LIVE=1 with ROS 2 sourced "
    "(scripts/ros_live_tests.sh does both).",
)
if _LIVE:
    pytest.importorskip("rclpy")

from openral_cli._cyclone import CYCLONE_CONFIG, CYCLONEDDS_URI_ENV  # noqa: E402
from openral_cli.deploy_sim import _apply_rmw_default  # noqa: E402
from openral_core.dds_loopback import bind_host_only_graph  # noqa: E402

from tests.integration._ros_pkg import ros_pkg_available  # noqa: E402
from tests.sim.safety._kernel_subprocess import isolated_domain_id  # noqa: E402

#: RTPS well-known ports: participant ``i`` of a domain listens on 7410 + 250 * domain + 2 * i.
#: A high ``i`` within the range Cyclone announces to, which no other process takes.
_FREE_PARTICIPANT = 25
_DEFAULT_PLACES = 32
_NODE = """
import time, rclpy
rclpy.init(); node = rclpy.create_node("openral_announcing"); print("up", flush=True)
time.sleep(60)
"""
_BUFFERS = """
import os, socket, rclpy
rclpy.init(); node = rclpy.create_node("openral_buffers")
for fd in os.listdir("/proc/self/fd"):
    try:
        s = socket.socket(fileno=os.dup(int(fd)))
    except OSError:
        continue
    if s.type == socket.SOCK_DGRAM and s.family == socket.AF_INET:
        print(s.getsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF))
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


def _domain_with_every_place_free() -> int:
    """A domain on which no port of the 32 places that Cyclone tries by default is taken.

    The domain of the tests before this one in the same process can still hold a node. Below 100
    the ports are also outside the range from which Linux gives every node its sending port.
    """
    for domain in map(isolated_domain_id, range(50)):
        with ExitStack() as held:
            try:
                for port in range(7410 + 250 * domain, 7410 + 250 * domain + 2 * _DEFAULT_PLACES):
                    held.enter_context(socket.socket(socket.AF_INET, socket.SOCK_DGRAM)).bind(
                        ("", port)
                    )
            except OSError:
                continue
        return domain
    raise AssertionError("every ROS domain from 50 to 99 is in use on this computer")


def _cyclone_env() -> dict[str, str]:
    if not ros_pkg_available("rmw_cyclonedds_cpp"):
        pytest.skip("rmw_cyclonedds_cpp is not installed")
    env = {
        **os.environ,
        "ROS_DOMAIN_ID": str(_domain_with_every_place_free()),
        "ROS_AUTOMATIC_DISCOVERY_RANGE": "LOCALHOST",
        "RMW_IMPLEMENTATION": "rmw_cyclonedds_cpp",
    }
    env.pop(CYCLONEDDS_URI_ENV, None)
    return env


@contextmanager
def _nodes(env: dict[str, str], count: int) -> Iterator[int]:
    """Starts ``count`` processes with one node each; yields how many got it."""
    nodes: list[subprocess.Popen[str]] = []
    try:
        for _ in range(count):
            nodes.append(
                subprocess.Popen(
                    [sys.executable, "-c", _NODE],
                    env=env,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.DEVNULL,
                    text=True,
                )
            )
        yield sum(node.stdout is not None and node.stdout.readline() == "up\n" for node in nodes)
    finally:
        for node in nodes:
            node.kill()
            node.wait()


def _reset(env: dict[str, str]) -> subprocess.CompletedProcess[str]:
    argv = [sys.executable, "-m", "openral_cli.main", "estop", "reset"]
    argv += ["--service-timeout-s", "1", "--discovery-wait-s", "1"]
    return subprocess.run(argv, env=env, capture_output=True, text=True, check=False, timeout=60)


def test_forty_nodes_fit_on_one_computer_and_a_reset_beside_them() -> None:
    # As a node left behind by an earlier test does: this made 31 places of the 32.
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as left_behind:
        with suppress(OSError):  # taken by a real one
            left_behind.bind(("", 7410 + 250 * isolated_domain_id()))
        env = _cyclone_env()
        _forty_nodes_fit(env)


def _forty_nodes_fit(env: dict[str, str]) -> None:
    # Two that start at the same moment can leave a place free, which the second round takes.
    with _nodes(env, 40) as first, _nodes(env, 5) as more:
        assert first + more == _DEFAULT_PLACES
        by_hand = subprocess.run(
            [sys.executable, "-c", _NODE], env=env, capture_output=True, text=True, check=False
        )
        assert by_hand.returncode == 1 and "error creating node" in by_hand.stderr
        # Every `openral` command sets it itself, whatever the graph beside it runs with.
        reset = _reset(env)
        assert reset.returncode == 3, reset.stderr  # no kernel here answers it
        assert "error creating node" not in reset.stderr

        # The documented line; tests/unit/test_real_robot_middleware.py keeps the page equal to it.
        command = f"export {CYCLONEDDS_URI_ENV}='{CYCLONE_CONFIG}'\n" + 'exec "$0" -c "$1"'
        shown = subprocess.run(
            ["bash", "-c", command, sys.executable, _NODE.replace("60", "1")],
            env=env,
            capture_output=True,
            text=True,
            check=False,
            timeout=60,
        )
        assert (shown.returncode, shown.stdout) == (0, "up\n"), shown.stderr
    bind_host_only_graph(env)  # as a deploy does: the two share CYCLONEDDS_URI
    _apply_rmw_default(env)
    with _nodes(env, 40) as with_setting:
        assert with_setting == 40


def test_a_deploy_node_takes_the_receive_buffer_the_computer_allows() -> None:
    """Cyclone asked for 1 MiB whatever the operator had allowed, and lost large clouds."""
    allowed = int(Path("/proc/sys/net/core/rmem_max").read_text())
    if allowed <= 2 * 1024 * 1024:
        pytest.skip(f"net.core.rmem_max is {allowed}: this computer allows Cyclone no more")
    env = _cyclone_env()
    _apply_rmw_default(env)
    sizes = subprocess.run(
        [sys.executable, "-c", _BUFFERS],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    # The kernel reports twice what it was asked for.
    want = 2 * min(allowed, 4 * 1024 * 1024)
    assert sizes.stdout.split() and set(sizes.stdout.split()) == {str(want)}, sizes


def test_a_deploy_node_on_cyclone_announces_itself_every_second() -> None:
    env = _cyclone_env()
    assert _announcements(env) <= 2, "Cyclone announces itself often without the setting too"
    bind_host_only_graph(env)  # as a deploy does
    _apply_rmw_default(env)
    assert _announcements(env) >= 4
