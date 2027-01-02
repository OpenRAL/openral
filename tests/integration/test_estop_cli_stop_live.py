"""``openral estop``: stopping a robot from a fresh terminal, with the real C++ kernel.

The deploy side is a real kernel and a node with the HAL's name, on the robot's derived domain and
bound as a deploy binds them. The command runs as a subprocess whose shell exported nothing.
Gated on ``OPENRAL_TEST_ROS_LIVE=1``, listed in ``scripts/ros_live_tests.sh``.
"""

from __future__ import annotations

import json
import os
import shlex
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

import pytest
from openral_cli._dds_scope import SIM_DOMAIN_ID, confine_real_scope, hal_node_name
from openral_cli.security import generate_keystore
from openral_core.dds_loopback import bind_host_only_graph, bind_robot_graph
from openral_core.ros_security import (
    ENCLAVE_OVERRIDE_ENV,
    KERNEL_ENCLAVE,
    LAUNCH_ENCLAVE,
    render_sros2_policy,
)

from tests.integration._ros_pkg import ros_pkg_available
from tests.integration.test_estop_repeats_until_confirmed_live import _kernel_command
from tests.integration.test_operator_cli_robot_domain_live import (
    _ROBOT_ID,
    _nodes_on,
    _openral,
    _terminal_env,
)
from tests.integration.test_unread_output_stop_sources_live import _FULL_OUTPUT

pytestmark = pytest.mark.skipif(
    not os.getenv("OPENRAL_TEST_ROS_LIVE"),
    reason="live rclpy graph — set OPENRAL_TEST_ROS_LIVE=1 and source install/setup.bash first.",
)

#: Activates the kernel, then says each status it hears. Its node is the HAL when named so.
_PEER = """
import sys, threading, rclpy
from lifecycle_msgs.srv import ChangeState
from openral_msgs.msg import SafetyStatus
from rclpy.qos import DurabilityPolicy, QoSProfile
from std_msgs.msg import Empty
rclpy.init(); node = rclpy.create_node(sys.argv[1])
node.create_subscription(Empty, "/openral/estop", lambda m: None, 10)  # as a HAL does
change = node.create_client(ChangeState, "/openral_safety_kernel/change_state")
assert change.wait_for_service(20.0)
for transition in (1, 3) if sys.argv[2] == "activate" else ():
    request = ChangeState.Request(); request.transition.id = transition
    future = change.call_async(request)
    rclpy.spin_until_future_complete(node, future, timeout_sec=10.0)
    assert future.result().success
node.create_subscription(SafetyStatus, "/openral/safety_status",
    lambda m: print("LATCHED" if m.latched else "FREE", flush=True),
    QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
threading.Timer(60.0, rclpy.try_shutdown).start()  # a test that waits for a word ends
rclpy.spin(node)
"""


def _until_says(peer: subprocess.Popen[str], word: str, within_s: float = 90.0) -> None:
    """Fails at the deadline too; the caller then ends ``peer``, and with it the reader."""
    output, said = peer.stdout, threading.Event()
    assert output is not None

    def read() -> None:
        for line in output:
            if line.strip() == word:
                said.set()
                return

    reader = threading.Thread(target=read, daemon=True)
    reader.start()
    reader.join(within_s)
    if not said.is_set():
        pytest.fail(f"the kernel never reported {word} (within {within_s:g} s)")


def test_openral_estop_stops_the_named_robot_or_says_it_did_not() -> None:
    kernel_command = _kernel_command()
    deploy = _terminal_env(None)
    confine_real_scope(deploy, robot_id=_ROBOT_ID)
    if _nodes_on(deploy["ROS_DOMAIN_ID"]):
        pytest.skip(f"ROS_DOMAIN_ID={deploy['ROS_DOMAIN_ID']} is in use on this host")

    nobody = _openral("estop", "--robot", _ROBOT_ID, "--wait-s", "3")
    assert nobody.returncode == 3, nobody.stdout + nobody.stderr
    assert "STOP NOT CONFIRMED" in nobody.stderr and "hardware E-stop" in nobody.stderr
    assert "OPENRAL_ALLOW_NETWORK_ROS: 1 for a robot you opened to the network" in nobody.stderr

    def start(*command: str) -> subprocess.Popen[str]:
        children.append(subprocess.Popen(command, env=deploy, stdout=subprocess.PIPE, text=True))
        return children[-1]

    children: list[subprocess.Popen[str]] = []
    try:
        subprocess_kernel = subprocess.Popen(
            kernel_command,
            env=deploy,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            text=True,
        )
        children.append(subprocess_kernel)
        peer = start(sys.executable, "-c", _PEER, "openral_estop_test_peer", "activate")
        _until_says(peer, "FREE")

        # A kernel, but not this robot's HAL: the domain may be another robot's.
        other = _openral("estop", "--robot", _ROBOT_ID)
        _until_says(peer, "LATCHED")  # it is stopped all the same
        assert other.returncode == 3, other.stdout + other.stderr
        assert f"{hal_node_name(_ROBOT_ID)} is not on its graph" in other.stderr

        hal = start(sys.executable, "-c", _PEER, hal_node_name(_ROBOT_ID), "")
        _until_says(hal, "LATCHED")
        stopped = _openral("estop", "--robot", _ROBOT_ID)
        assert stopped.returncode == 0, stopped.stdout + stopped.stderr
        assert "the kernel reports the stop" in stopped.stdout
    finally:
        for child in children:
            child.kill()
            child.wait()


_RMWS = ["rmw_cyclonedds_cpp", "rmw_fastrtps_cpp"]


def _estop(rmw: str, *args: str, **env: str) -> subprocess.CompletedProcess[str]:
    if rmw != "rmw_cyclonedds_cpp" and not ros_pkg_available(rmw):
        pytest.skip(f"{rmw} is not installed")
    return subprocess.run(
        [sys.executable, "-c", "from openral_cli.main import app; app()", "estop", *args],
        env={**_terminal_env(None), "RMW_IMPLEMENTATION": rmw, **env},
        capture_output=True, text=True, timeout=90, check=False,
    )  # fmt: skip


_BROKEN = {
    "domain-text": {"ROS_DOMAIN_ID": "abc"},
    "domain-400": {"ROS_DOMAIN_ID": "400"},
    "no-keystore": {
        "ROS_SECURITY_ENABLE": "true",
        "ROS_SECURITY_STRATEGY": "Enforce",
        "ROS_SECURITY_KEYSTORE": "/nowhere",
    },
}
_BAD_CYCLONE_CONFIG = {"CYCLONEDDS_URI": "<CycloneDDS><Bogus/></CycloneDDS>"}


@pytest.mark.parametrize(
    ("broken", "rmw"),
    [
        *(
            pytest.param(broken, rmw, id=f"{name}-{rmw}")
            for name, broken in _BROKEN.items()
            for rmw in _RMWS
        ),
        pytest.param(_BAD_CYCLONE_CONFIG, "rmw_cyclonedds_cpp", id="bad-cyclone-config"),
    ],
)
def test_a_stop_that_cannot_go_out_says_so(broken: dict[str, str], rmw: str) -> None:
    """Never a traceback and exit 1, which reads as a crash and not as "still moving"."""
    done = _estop(rmw, "--wait-s", "3", **broken)
    said = done.stdout + done.stderr
    assert done.returncode == 2, said
    assert "STOP NOT SENT" in said and "Use the hardware E-stop" in said
    assert "Traceback" not in said


@pytest.mark.parametrize("rmw", _RMWS)
def test_a_terminal_without_openral_msgs_still_stops_the_robot(rmw: str) -> None:
    """Only ROS is sourced there. It cannot hear the kernel, so it says NOT CONFIRMED."""
    deploy = {**_terminal_env(str(50 + (os.getpid() + 13) % 50)), "RMW_IMPLEMENTATION": rmw}
    bind_host_only_graph(deploy)
    kernel = subprocess.Popen(
        _kernel_command(), env=deploy, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
    )
    peer = subprocess.Popen(
        [sys.executable, "-c", _PEER, "openral_estop_test_peer", "activate"],
        env=deploy, stdout=subprocess.PIPE, text=True,
    )  # fmt: skip
    try:
        _until_says(peer, "FREE")
        block = "import sys; sys.modules['openral_msgs'] = None; "  # as when it is not sourced
        done = subprocess.run(
            [sys.executable, "-c", block + "from openral_cli.main import app; app()", "estop"],
            env={**_terminal_env(deploy["ROS_DOMAIN_ID"]), "RMW_IMPLEMENTATION": rmw},
            capture_output=True, text=True, timeout=90, check=False,
        )  # fmt: skip
        assert done.returncode == 3, done.stdout + done.stderr
        _until_says(peer, "LATCHED")
        assert "cannot hear the kernel's answer" in done.stderr
        assert "Use the hardware E-stop" in done.stderr
    finally:
        for child in (kernel, peer):
            child.kill()
            child.wait()


#: The command in a terminal that somebody froze with Ctrl+S, or behind a full pipe.
_FROZEN = """
import os, pty, sys, termios
_, terminal = pty.openpty()
termios.tcflow(terminal, termios.TCOOFF)
os.dup2(terminal, 1); os.dup2(terminal, 2)
"""


@pytest.mark.parametrize("output", [_FROZEN, _FULL_OUTPUT], ids=["frozen-terminal", "full-pipe"])
@pytest.mark.parametrize("rmw", _RMWS)
def test_a_stop_goes_out_when_nobody_reads_what_it_says(rmw: str, output: str) -> None:
    if rmw != "rmw_cyclonedds_cpp" and not ros_pkg_available(rmw):
        pytest.skip(f"{rmw} is not installed")
    deploy = {**_terminal_env(str(50 + (os.getpid() + 19) % 27)), "RMW_IMPLEMENTATION": rmw}
    bind_robot_graph(deploy)
    kernel = subprocess.Popen(
        _kernel_command(), env=deploy, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
    )
    peer = subprocess.Popen(
        [sys.executable, "-c", _PEER, "openral_estop_test_peer", "activate"],
        env=deploy, stdout=subprocess.PIPE, text=True,
    )  # fmt: skip
    try:
        _until_says(peer, "FREE")
        done = subprocess.run(
            [sys.executable, "-c", output + "from openral_cli.main import app; app()", "estop"],
            env={**_terminal_env(deploy["ROS_DOMAIN_ID"]), "RMW_IMPLEMENTATION": rmw},
            timeout=40, check=False,
        )  # fmt: skip
        assert done.returncode == 0
        _until_says(peer, "LATCHED")
    finally:
        for child in (kernel, peer):
            child.kill()
            child.wait()


def test_a_robot_under_sros2_is_stopped_and_released_as_printed(tmp_path: Path) -> None:
    """From a terminal with the exports `openral security init` prints, on Cyclone DDS."""
    if not ros_pkg_available("sros2"):
        pytest.skip("this ROS 2 install has no `ros2 security` (sros2 not installed)")
    domain = str(50 + (os.getpid() + 7) % 27)
    generate_keystore(render_sros2_policy({}), tmp_path / "ks", domain=domain)
    terminal = {
        "ROS_DOMAIN_ID": domain,
        "ROS_SECURITY_ENABLE": "true",
        "ROS_SECURITY_STRATEGY": "Enforce",
        "ROS_SECURITY_KEYSTORE": str(tmp_path / "ks"),
    }
    deploy = {**_terminal_env(domain), "RMW_IMPLEMENTATION": "rmw_cyclonedds_cpp", **terminal}
    deploy["ROS_AUTOMATIC_DISCOVERY_RANGE"] = "LOCALHOST"
    bind_host_only_graph(deploy)
    kernel = subprocess.Popen(
        _kernel_command(), env={**deploy, ENCLAVE_OVERRIDE_ENV: KERNEL_ENCLAVE},
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )  # fmt: skip
    peer = subprocess.Popen(
        [sys.executable, "-c", _PEER, "openral_estop_test_peer", "activate"],
        env={**deploy, ENCLAVE_OVERRIDE_ENV: LAUNCH_ENCLAVE}, stdout=subprocess.PIPE, text=True,
    )  # fmt: skip
    try:
        _until_says(peer, "FREE")
        stopped = _estop("rmw_cyclonedds_cpp", **terminal)
        assert stopped.returncode == 0, stopped.stdout + stopped.stderr
        _until_says(peer, "LATCHED")
        time.sleep(0.6)  # the kernel's reset cooldown
        reset = _run_release(stopped.stdout)
        assert reset.returncode == 0, reset.stdout + reset.stderr
        _until_says(peer, "FREE")
    finally:
        for child in (kernel, peer):
            child.kill()
            child.wait()


def _run_release(said: str) -> subprocess.CompletedProcess[str]:
    """The release ``openral estop`` printed, from another freshly sourced terminal."""
    release = said.partition("Release: ")[2].strip()
    assert " openral estop reset" in release, said
    cli = f"{sys.executable} -c 'from openral_cli.main import app; app()'"
    return subprocess.run(
        ["bash", "-c", release.replace("openral estop", f"{cli} estop", 1)],
        env=_terminal_env(None), capture_output=True, text=True, timeout=90, check=False,
    )  # fmt: skip


#: Two robots of one site, told apart by Cyclone's tag.
_OWN_TAG = "<CycloneDDS><Domain><Discovery><Tag>robot a</Tag></Discovery></Domain></CycloneDDS>"


_OWN_DOMAIN = str(50 + (os.getpid() + 31) % 27)


@pytest.mark.parametrize(
    ("rmw", "domain", "own"),
    [
        *(pytest.param(rmw, None, "", id=f"simulation-{rmw}") for rmw in _RMWS),
        *(pytest.param(rmw, _OWN_DOMAIN, "", id=f"own-domain-{rmw}") for rmw in _RMWS),
        pytest.param("rmw_cyclonedds_cpp", None, _OWN_TAG, id="own-tag"),
    ],
)
def test_the_printed_release_clears_what_the_stop_latched(
    rmw: str, domain: str | None, own: str
) -> None:
    """From another freshly sourced terminal, for a simulation on its own or a chosen domain."""
    if rmw != "rmw_cyclonedds_cpp" and not ros_pkg_available(rmw):
        pytest.skip(f"{rmw} is not installed")
    on = domain or SIM_DOMAIN_ID
    if _nodes_on(on):
        pytest.skip(f"ROS_DOMAIN_ID={on} is in use on this host")
    deploy = {**_terminal_env(on), "RMW_IMPLEMENTATION": rmw, "CYCLONEDDS_URI": own}
    deploy["ROS_AUTOMATIC_DISCOVERY_RANGE"] = "LOCALHOST"
    bind_host_only_graph(deploy)
    kernel = subprocess.Popen(
        _kernel_command(), env=deploy, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
    )
    peer = subprocess.Popen(
        [sys.executable, "-c", _PEER, "openral_estop_test_peer", "activate"],
        env=deploy, stdout=subprocess.PIPE, text=True,
    )  # fmt: skip
    try:
        _until_says(peer, "FREE")
        chosen = {"ROS_DOMAIN_ID": domain} if domain else {}
        stopped = _estop(rmw, CYCLONEDDS_URI=own, **chosen)
        assert stopped.returncode == 0, stopped.stdout + stopped.stderr
        _until_says(peer, "LATCHED")
        time.sleep(0.6)  # the kernel's reset cooldown
        reset = _run_release(stopped.stdout)
        assert reset.returncode == 0, reset.stdout + reset.stderr
        _until_says(peer, "FREE")
    finally:
        for child in (kernel, peer):
            child.kill()
            child.wait()


#: Starts the kernel as `openral deploy run` for a robot does, in what the dashboard gave it.
_DEPLOY = """
import json, os, subprocess, sys
from openral_cli._dds_scope import confine_real_scope
kernel, peer, robot, hal = json.loads(sys.argv[1])
confine_real_scope(os.environ, robot_id=robot)
children = [subprocess.Popen(kernel, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL),
            subprocess.Popen([sys.executable, "-c", peer, hal, "activate"])]
try:
    children[1].wait()
finally:
    for child in children:
        child.kill()
"""


@pytest.mark.parametrize("rmw", _RMWS)
def test_a_robot_that_a_dashboard_started_is_stopped_by_it_and_by_the_cli(
    rmw: str, tmp_path: Path
) -> None:
    """``openral dashboard --robot ID --inprocess "openral deploy run ..."``."""
    if rmw != "rmw_cyclonedds_cpp" and not ros_pkg_available(rmw):
        pytest.skip(f"{rmw} is not installed")
    hal = hal_node_name(_ROBOT_ID)
    case = json.dumps([_kernel_command(), _PEER, _ROBOT_ID, hal])
    deploy = shlex.join([sys.executable, "-c", _DEPLOY, case, "deploy run"])
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = str(probe.getsockname()[1])
    home = {"HOME": str(tmp_path), "OPENRAL_CACHE_DIR": str(tmp_path)}  # not this host's enrolment
    dashboard = subprocess.Popen(
        [
            sys.executable, "-c", "from openral_cli.main import app; app()", "dashboard",
            "--robot", _ROBOT_ID, "--port", port, "--inprocess", deploy,
        ],
        env={**_terminal_env(None), "RMW_IMPLEMENTATION": rmw, **home},
        stdout=subprocess.PIPE, text=True, start_new_session=True,
    )  # fmt: skip
    try:
        _until_says(dashboard, "FREE")
        request = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/actions/estop",
            data=b'{"args": {}}', headers={"Content-Type": "application/json"},
        )  # fmt: skip
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(request, timeout=30) as answer:
            assert json.load(answer)["acknowledged"] is True
        _until_says(dashboard, "LATCHED")
        stopped = _estop(rmw, "--robot", _ROBOT_ID)
        assert stopped.returncode == 0, stopped.stdout + stopped.stderr
    finally:
        os.killpg(dashboard.pid, signal.SIGKILL)
        dashboard.wait()


def test_a_stop_without_a_robot_names_what_it_stops_and_the_real_robot_it_does_not() -> None:
    # Its command line is all the command reads of a deploy.
    launch = ("deploy_e2e.launch.py", "hal_mode:=real", "hal_node_name:=openral_hal_openarm")
    real = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(60)", *launch],
        env={**os.environ, "ROS_DOMAIN_ID": "43"},
    )
    try:
        done = _estop("rmw_cyclonedds_cpp", "--wait-s", "3")
    finally:
        real.kill()
        real.wait()
    said = " ".join(done.stderr.split())
    assert f"ROS_DOMAIN_ID={SIM_DOMAIN_ID} (the domain of `openral deploy sim`)" in said
    assert "exported" not in said
    assert "the real robot openarm runs on this computer on ROS_DOMAIN_ID=43" in said
    assert "NOT stopped" in said and "openral estop --robot openarm" in said
