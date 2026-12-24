"""The dashboard's E-STOP publisher on a real ROS graph: who receives a stop."""

from __future__ import annotations

import asyncio
import json
import os
import re
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest


def test_only_a_kernel_or_hal_on_the_graph_counts_as_a_receiver() -> None:
    rclpy = pytest.importorskip("rclpy")
    from openral_observability.dashboard.estop_publisher import EstopPublisher
    from std_msgs.msg import Empty

    publisher = EstopPublisher()
    if not publisher.available:
        publisher.close()
        pytest.skip("no ROS graph for the E-STOP publisher")
    recorder = rclpy.create_node("rosbag2_recorder")
    hal = rclpy.create_node("openral_hal_so101_follower")
    heard: list[object] = []
    try:
        recorder.create_subscription(Empty, EstopPublisher.ESTOP_TOPIC, lambda _m: None, 10)
        deadline = time.monotonic() + 5.0
        while (
            not publisher._node.count_subscribers(EstopPublisher.ESTOP_TOPIC)
            and time.monotonic() < deadline
        ):
            time.sleep(0.05)
        assert publisher.stop_receivers() == []
        hal.create_subscription(Empty, EstopPublisher.ESTOP_TOPIC, heard.append, 10)
        deadline = time.monotonic() + 5.0
        while not publisher.stop_receivers() and time.monotonic() < deadline:
            time.sleep(0.05)
        assert publisher.stop_receivers() == ["openral_hal_so101_follower"]
        assert publisher.hal_nodes() == ["openral_hal_so101_follower"]
        assert publisher.trigger() is True
        while not heard and time.monotonic() < deadline:
            rclpy.spin_once(hal, timeout_sec=0.1)
        assert heard
    finally:
        recorder.destroy_node()
        hal.destroy_node()
        publisher.close()


def test_a_real_kernel_status_acknowledges_a_first_and_a_repeated_stop() -> None:
    """Over DDS: a node that latches and counts like the kernel, and the dashboard's own nodes."""
    rclpy = pytest.importorskip("rclpy")
    pytest.importorskip("openral_msgs.msg")
    supervisor = pytest.importorskip("openral_safety.supervisor_node")
    from openral_observability.dashboard import TelemetryStore
    from openral_observability.dashboard.app import _send_estop
    from openral_observability.dashboard.estop_publisher import EstopPublisher
    from openral_observability.dashboard.safety_status_subscriber import SafetyStatusSubscriber
    from rclpy.executors import SingleThreadedExecutor

    publisher = EstopPublisher()
    store = TelemetryStore()
    status = SafetyStatusSubscriber(store)
    if not (publisher.available and status.available):
        status.close()
        publisher.close()
        pytest.skip("no ROS graph for the E-STOP publisher")
    kernel = supervisor.SafetyPassthroughNode(node_name="openral_safety_kernel")
    kernel.set_parameters([rclpy.parameter.Parameter("n_dof", value=1)])
    executor = SingleThreadedExecutor()
    executor.add_node(kernel)
    spinner = threading.Thread(target=executor.spin, daemon=True)
    spinner.start()
    try:
        assert store.safety_status_feed is True
        kernel.trigger_configure()
        kernel.trigger_activate()
        deadline = time.monotonic() + 10.0
        while store.kernel_status.received == 0 and time.monotonic() < deadline:
            time.sleep(0.05)
        for _press in ("first", "already latched"):
            counted = store.kernel_status.stop_epoch
            answer = asyncio.run(_send_estop(publisher, None, store))
            body = json.loads(bytes(answer.body))
            assert (answer.status_code, body.get("acknowledged")) == (200, True), body
            assert store.kernel_status.latched
            assert store.kernel_status.stop_epoch > counted
    finally:
        executor.shutdown()
        spinner.join(timeout=5.0)
        kernel.destroy_node()
        status.close()
        assert store.safety_status_feed is False
        publisher.close()


_PRESS = """
import asyncio, os, sys
from openral_observability import configure_observability
from openral_observability.dashboard import app

configure_observability(service_name="openral")

class Broken:
    available = True
    def trigger(self):
        raise RuntimeError("rcl_publish failed")

if {no_memory} and hasattr(os, "memfd_create"):
    del os.memfd_create
app._ESTOP_SHELL_CONFIRM_S = 1.0
resp = asyncio.run(app._send_estop(Broken()))
os.write(2, b"%d %s" % (resp.status_code, resp.body))
"""


@pytest.mark.parametrize("no_memory", [False, True], ids=["memory", "no-memory-file"])
def test_an_estop_goes_out_with_every_disk_unusable(tmp_path: Path, no_memory: bool) -> None:
    """A full disk under stdout, and no folder for a temporary file or for ROS's logs."""
    sent, blocked = tmp_path / "sent", tmp_path / "blocked"
    blocked.touch()  # a file where a folder is needed: refused to root as well
    ros2 = tmp_path / "ros2"
    ros2.write_text(
        f"#!{sys.executable}\nimport os, sys, time\n"
        "if sys.argv[1:3] == ['topic', 'info']:\n"
        "    print('Subscription count: 1\\n\\nNode name: openral_safety_kernel'); sys.exit()\n"
        "assert not os.environ.get('ROS_LOG_DIR', '').startswith(" + repr(str(blocked)) + ")\n"
        "print('publishing #1', flush=True)\n"
        f"open({str(sent)!r}, 'a').write(' '.join(sys.argv[1:]))\ntime.sleep(5)\n"
    )
    ros2.chmod(0o755)
    env = {
        **os.environ,
        "PATH": f"{tmp_path}{os.pathsep}{os.environ['PATH']}",
        "TMPDIR": str(blocked / "tmp"),
        "ROS_LOG_DIR": str(blocked / "log"),
    }
    env.pop("OTEL_EXPORTER_OTLP_ENDPOINT", None)
    # The current folder is where tempfile looks last: full as well, as memory is on request.
    code = (
        "import tempfile\n_real = tempfile.TemporaryFile\n"
        "def _full(*args, dir=None, **kwargs):\n"
        f"    if dir and not {no_memory}:\n"
        "        return _real(*args, dir=dir, **kwargs)\n"
        "    raise OSError(28, 'No space left on device')\n"
        "tempfile.TemporaryFile = _full\n" + _PRESS.format(no_memory=no_memory)
    )
    with open("/dev/full", "w") as full:
        done = subprocess.run(
            [sys.executable, "-c", code],
            env=env,
            stdout=full,
            stderr=subprocess.PIPE,
            timeout=60,
            check=False,
        )
    said = done.stderr.decode()
    assert sent.exists() and "/openral/estop" in sent.read_text(), said
    # Nobody saw it published without a log: then it is never called confirmed.
    # Python may add that it could not flush the full stdout as it exits.
    assert re.findall(r"^(\d{3}) \{", said, re.MULTILINE) == ["503" if no_memory else "200"], said


def test_the_estop_publisher_starts_without_a_folder_for_ros_logs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("rclpy")
    from openral_observability.dashboard.estop_publisher import EstopPublisher

    (tmp_path / "blocked").touch()
    monkeypatch.setenv("ROS_LOG_DIR", str(tmp_path / "blocked" / "log"))
    publisher = EstopPublisher()
    try:
        assert publisher.available
    finally:
        publisher.close()


def test_an_estop_that_can_start_no_process_leaves_no_file_open(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from openral_observability.dashboard.app import _estop_trigger_response

    ros2 = tmp_path / "ros2"
    ros2.write_text("no program")  # found on PATH, but the system can't start it
    ros2.chmod(0o755)
    monkeypatch.setenv("PATH", str(tmp_path))
    asyncio.run(_estop_trigger_response())  # opens what stays open for good
    before = len(os.listdir("/proc/self/fd"))
    for _ in range(5):
        assert asyncio.run(_estop_trigger_response()).status_code == 503
    assert len(os.listdir("/proc/self/fd")) == before
