# SPDX-License-Identifier: Apache-2.0
"""A robot set to this host only is closed to the network and still open to every stop.

The robot side runs bound to loopback (``openral_core.dds_loopback``), as every deploy does. The
E-STOP sources run from a terminal that exports only the domain and the range, as operators do.
Real nodes in their own processes, the real C++ kernel, on both RMWs.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest
from openral_core.dds_loopback import (
    CYCLONE_CONFIG,
    FASTDDS_HOST_ONLY_PROFILE,
    bind_host_only_graph,
    require_closed_launch_graph,
)
from openral_core.exceptions import ROSConfigError
from openral_core.ros_security import ENCLAVE_OVERRIDE_ENV, HAL_ENCLAVE, LAUNCH_ENCLAVE

from tests.integration._ros_pkg import ros_pkg_available
from tests.integration.test_estop_repeats_until_confirmed_live import (
    _DRIVER,
    _SOURCES,
    _kernel_command,
    _source_command,
)

pytestmark = pytest.mark.skipif(
    not os.getenv("OPENRAL_TEST_ROS_LIVE"),
    reason="live rclpy graph — set OPENRAL_TEST_ROS_LIVE=1 and source install/setup.bash first.",
)

#: A per-PID test domain (50–99 is reserved for tests, `RESERVED_DOMAINS`).
_DOMAIN = str(50 + (os.getpid() + 25) % 50)
_RMWS = ["rmw_cyclonedds_cpp", "rmw_fastrtps_cpp"]

#: Prints the local addresses its DDS receives on, then the messages that came in.
_ROBOT = """
import json, os, time, rclpy
from std_msgs.msg import String
rclpy.init(); node = rclpy.create_node("openral_hal_openarm"); got = []
node.create_subscription(String, "/graph_probe", got.append, 1)
inodes = set()
for fd in os.listdir("/proc/self/fd"):
    try:
        inodes.add(os.readlink("/proc/self/fd/" + fd))
    except OSError:
        pass
base = 7400 + 250 * int(os.environ["ROS_DOMAIN_ID"]); listening = set()
for line in open("/proc/net/udp").read().splitlines()[1:]:
    fields = line.split(); address, port = fields[1].split(":")
    if f"socket:[{fields[9]}]" in inodes and base <= int(port, 16) < base + 250:
        listening.add(".".join(str(b) for b in bytes.fromhex(address)[::-1]))
print("ROBOT_UP", flush=True)
end = time.monotonic() + 9.0
while time.monotonic() < end:
    rclpy.spin_once(node, timeout_sec=0.1)
print("ROBOT_RESULT " + json.dumps([sorted(listening), len(got)]), flush=True)
"""

_OUTSIDER = """
import time, rclpy
from std_msgs.msg import String
rclpy.init(); node = rclpy.create_node("outsider")
pub = node.create_publisher(String, "/graph_probe", 1)
end = time.monotonic() + 7.0
while time.monotonic() < end:
    pub.publish(String()); time.sleep(0.05)
"""


def _terminal(rmw: str, *, discovery: str = "LOCALHOST") -> dict[str, str]:
    """A terminal with the domain and the range, and nothing about DDS.

    ``SUBNET`` is what ``setup.bash`` exports into every sourced one.
    """
    if rmw != "rmw_cyclonedds_cpp" and not ros_pkg_available(rmw):
        pytest.skip(f"{rmw} is not installed")
    drop = ("ROS_SECURITY_", "ROS_STATIC", "ROS_LOCALHOST", "CYCLONEDDS_URI", "FASTRTPS_DEFAULT",
            "SKIP_DEFAULT_XML")  # fmt: skip
    env = {k: v for k, v in os.environ.items() if not k.startswith(drop)}
    env.update(
        RMW_IMPLEMENTATION=rmw, ROS_DOMAIN_ID=_DOMAIN, ROS_AUTOMATIC_DISCOVERY_RANGE=discovery
    )
    return env


def _in_a_sourced_terminal(bound: dict[str, str]) -> list[str]:
    """The ``env`` prefix that turns ``bound``'s child into a process of another terminal."""
    plain = _terminal(bound["RMW_IMPLEMENTATION"])
    added = [arg for key in bound if key not in plain for arg in ("-u", key)]
    return ["env", *added, "ROS_AUTOMATIC_DISCOVERY_RANGE=SUBNET"]


#: A profiles file that Fast DDS reads from the working directory by itself.
_OPEN_PROFILE = """<?xml version="1.0" encoding="UTF-8" ?>
<profiles xmlns="http://www.eprosima.com/XMLSchemas/fastRTPS_Profiles">
  <participant profile_name="site" is_default_profile="true"><rtps/></participant>
</profiles>"""


def _listening(env: dict[str, str], cwd: Path) -> list[str]:
    done = subprocess.run(
        [sys.executable, "-c", _ROBOT.replace("+ 9.0", "+ 0.5")],
        env=env, cwd=cwd, capture_output=True, text=True, timeout=60, check=True,
    )  # fmt: skip
    addresses, _heard = json.loads(done.stdout.partition("ROBOT_RESULT ")[2])
    return [str(address) for address in addresses]


def test_a_profiles_file_in_the_working_directory_does_not_reopen_the_robot(tmp_path: Path) -> None:
    (tmp_path / "DEFAULT_FASTRTPS_PROFILES.xml").write_text(_OPEN_PROFILE)
    env = _terminal("rmw_fastrtps_cpp")
    bind_host_only_graph(env)
    assert _listening(env, tmp_path) == ["127.0.0.1"]
    del env["SKIP_DEFAULT_XML_FILE"]  # the file does open it when it is read
    assert "0.0.0.0" in _listening(env, tmp_path)


def test_a_white_list_with_only_the_loopback_interface_is_bound(tmp_path: Path) -> None:
    profile = tmp_path / "site.xml"
    profile.write_text(
        FASTDDS_HOST_ONLY_PROFILE.read_text().replace(
            "<address>127.0.0.1</address>", "<interface>lo</interface>"
        )
    )
    env = {**_terminal("rmw_fastrtps_cpp"), "FASTRTPS_DEFAULT_PROFILES_FILE": str(profile)}
    bind_host_only_graph(env)
    assert env["FASTRTPS_DEFAULT_PROFILES_FILE"] == str(profile)
    assert _listening(env, tmp_path) == ["127.0.0.1"]


_HAL = """
import sys, rclpy
from openral_hal.lifecycle import ManifestHALLifecycleNode
from rclpy.parameter import Parameter
rclpy.init()
robot, kind, port = sys.argv[1:]
if kind == "factory":  # `make_lifecycle_main`: the node has no `hal_mode`
    from openral_core import RobotDescription
    from openral_hal.lifecycle import _FactoryHALLifecycleNode
    from openral_hal.resolver import build_hal
    description = RobotDescription.from_yaml(f"robots/{robot}/robot.yaml")
    node = _FactoryHALLifecycleNode(
        "openral_hal_" + robot,
        lambda: build_hal(description, mode="real", transport={"port": port}))
else:
    node = ManifestHALLifecycleNode("openral_hal_" + robot, parameter_overrides=[
        Parameter("robot_yaml", value=f"robots/{robot}/robot.yaml"),
        Parameter("hal_mode", value=kind),
        Parameter("port", value=port)])
print("CONFIGURED", node.trigger_configure())
"""


def _no_arm(tmp_path: Path) -> str:
    """A serial port that does not exist.

    The manifest's own is ``/dev/ttyUSB0``: with an arm there, a HAL that passes the graph checks
    would open it and can power its servos.
    """
    return str(tmp_path / "no-arm")


def _configure_hal(env: dict[str, str], robot: str, kind: str, port: str = "") -> str:
    assert port or kind == "sim", "a real HAL without a port here opens the manifest's"
    done = subprocess.run(
        [sys.executable, "-c", _HAL, robot, kind, port],
        env=env, cwd=_REPO, capture_output=True, text=True, timeout=90, check=False,
    )  # fmt: skip
    assert "CONFIGURED" in done.stdout, done.stdout + done.stderr
    return done.stdout + done.stderr


@pytest.mark.parametrize("kind", ["real", "factory"])
@pytest.mark.parametrize("rmw", _RMWS)
def test_a_real_hal_checks_its_own_graph_before_it_opens_the_motors(
    rmw: str, kind: str, tmp_path: Path
) -> None:
    """However the binding was lost, the robot does not start: not even as ROS sets a shell up."""
    robot, port = "so101_follower", _no_arm(tmp_path)
    networked = _configure_hal(_terminal(rmw, discovery="SUBNET"), robot, kind, port)
    assert "reaches other hosts" in networked and port not in networked
    env = _terminal(rmw)
    unbound = _configure_hal(env, robot, kind, port)
    assert "its DDS is open to the network" in unbound and port not in unbound
    bind_host_only_graph(env)
    said = _configure_hal(env, robot, kind, port)
    assert "reaches other hosts" not in said and "open to the network" not in said
    assert port in said, said  # it went on to the (absent) motors


def test_a_vendor_link_on_loopback_does_not_hide_an_open_hal(tmp_path: Path) -> None:
    """Both are in the HAL's process: its Cyclone DDS, and an SDK that talks to a local bridge."""
    link = "import socket; s = socket.socket(2, 2); s.bind(('127.0.0.1', 0))\n"
    env = _terminal("rmw_cyclonedds_cpp")
    port = _no_arm(tmp_path)
    code = [sys.executable, "-c", link + _HAL, "so101_follower", "real", port]
    for closed in (False, True):
        if closed:
            bind_host_only_graph(env)
        done = subprocess.run(
            code, env=env, cwd=_REPO, capture_output=True, text=True, timeout=90, check=False
        )
        said = done.stdout + done.stderr
        assert "CONFIGURED" in said, said
        assert ("its DDS is open to the network" in said) is not closed, said
        assert (port in said) is closed, said


@pytest.mark.parametrize("rmw", _RMWS)
def test_a_simulated_hal_is_closed_too_unless_the_operator_opened_the_graph(rmw: str) -> None:
    assert "its DDS is open to the network" in _configure_hal(_terminal(rmw), "panda_mobile", "sim")
    env = {**_terminal(rmw, discovery="SUBNET"), "OPENRAL_ALLOW_NETWORK_ROS": "1"}
    said = _configure_hal(env, "panda_mobile", "sim")
    assert "its DDS is open" not in said and "open to the network without encryption" in said


_HAND_RUN_HAL = """
import os, sys, rclpy, openral_hal.lifecycle as hal
sys.argv = ["hal", "--ros-args", "-p", "robot_yaml:=robots/so101_follower/robot.yaml",
            "-p", "hal_mode:=real", "-p", "port:=" + sys.argv[1]]
hal.spin_until_shutdown = lambda node, ended: print(
    "RANGE", os.environ["ROS_AUTOMATIC_DISCOVERY_RANGE"], node.trigger_configure())
hal.make_lifecycle_main_from_manifest("openral_hal_so101_follower")()
"""


@pytest.mark.parametrize("rmw", _RMWS)
def test_a_real_hal_run_by_hand_in_a_sourced_terminal_is_bound(rmw: str, tmp_path: Path) -> None:
    """Through its real entry point; only the endless spin is one configure here."""
    port = _no_arm(tmp_path)
    done = subprocess.run(
        [sys.executable, "-c", _HAND_RUN_HAL, port], env=_terminal(rmw, discovery="SUBNET"),
        cwd=_REPO, capture_output=True, text=True, timeout=90, check=False,
    )  # fmt: skip
    said = done.stdout + done.stderr
    assert "RANGE LOCALHOST" in said, said
    assert "reaches other hosts" not in said and "open to the network" not in said
    assert port in said, said


@pytest.mark.parametrize("rmw", _RMWS)
def test_a_launch_checks_the_sockets_before_a_vendor_bringup_opens_the_motors(rmw: str) -> None:
    bound = _terminal(rmw)
    bind_host_only_graph(bound)
    require_closed_launch_graph(bound)
    with pytest.raises(ROSConfigError, match="its DDS is open to the network"):
        require_closed_launch_graph(_terminal(rmw))
    broken = {**bound, "RMW_IMPLEMENTATION": rmw, "ROS_DOMAIN_ID": "400"}
    with pytest.raises(ROSConfigError, match="nothing is started"):
        require_closed_launch_graph(broken)


_LATE_LAUNCH = """
import os, sys, traceback
from launch import LaunchContext
from launch_ros.ros_adapters import get_ros_node
from openral_core.dds_loopback import bind_launch_graph
if sys.argv[1] == "node first":
    get_ros_node(LaunchContext())  # as an earlier launch file's node action does
try:
    bind_launch_graph(os.environ, launch="demo")
    print("BOUND", flush=True)
    get_ros_node(LaunchContext())
    bind_launch_graph(os.environ, launch="demo")  # the next launch file of the same launch
    print("BOUND AGAIN", flush=True)
except Exception:
    traceback.print_exc()
sys.stderr.flush(); os._exit(0)  # launch_ros still spins its node
"""


@pytest.mark.parametrize("rmw", _RMWS)
def test_a_launch_whose_node_already_runs_unbound_is_refused(rmw: str) -> None:
    """It could reach none of the bound nodes, so it would never activate the kernel."""

    def launch(order: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, "-c", _LATE_LAUNCH, order], env=_terminal(rmw),
            capture_output=True, text=True, timeout=60, check=False,
        )  # fmt: skip

    late = launch("node first")
    assert "a ROS node already runs in this launch" in late.stderr, late.stdout + late.stderr
    assert "BOUND" not in late.stdout
    usual = launch("binding first")
    assert "BOUND AGAIN" in usual.stdout, usual.stdout + usual.stderr


_PROBE_FROM_A_LAUNCH = """
import json, os, sys
sys.path[:] = json.loads(sys.argv[1])  # as deploy_e2e adds the OpenRAL venv
from openral_core.dds_loopback import require_closed_launch_graph
require_closed_launch_graph(os.environ)
print("CLOSED")
"""


@pytest.mark.parametrize("rmw", _RMWS)
def test_a_bringup_inside_a_secured_deploy_does_not_check_again(
    rmw: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """It starts once nothing stops the robot: a second check gives a stop time to be missed."""
    env = {**_terminal(rmw), ENCLAVE_OVERRIDE_ENV: LAUNCH_ENCLAVE}
    bind_host_only_graph(env)
    require_closed_launch_graph(env)
    monkeypatch.setattr(sys, "executable", "/nonexistent")  # whatever starts now, fails
    require_closed_launch_graph({**env, ENCLAVE_OVERRIDE_ENV: HAL_ENCLAVE})
    with pytest.raises(ROSConfigError, match="nothing is started"):
        require_closed_launch_graph({**env, "ROS_DOMAIN_ID": "59"})


@pytest.mark.parametrize("rmw", _RMWS)
def test_the_socket_check_finds_what_the_launch_put_on_its_path(rmw: str) -> None:
    """In a new Python that lacks it, the check would fail and no real robot could start."""
    env = _terminal(rmw)
    bind_host_only_graph(env)
    env.pop("PYTHONPATH", None)
    done = subprocess.run(
        [sys.executable, "-c", _PROBE_FROM_A_LAUNCH, json.dumps(sys.path)],
        env=env, capture_output=True, text=True, timeout=90, check=False,
    )  # fmt: skip
    assert "CLOSED" in done.stdout, done.stdout + done.stderr


_REPO = Path(__file__).resolve().parents[2]
_LAUNCH = """
import os, runpy, sys
generate = runpy.run_path(sys.argv[1])["generate_launch_description"]
try:
    generate()
except Exception as exc:  # a package this host does not have, after the binding
    print("not installed:", exc)
print("BOUND" if "127.0.0.1" in os.environ.get("CYCLONEDDS_URI", "") else "UNBOUND")
"""


@pytest.mark.parametrize(
    "launch",
    sorted(
        path.relative_to(_REPO).as_posix()
        for path in _REPO.glob("packages/openral_*bringup/launch/*.launch.py")
    ),
)
def test_a_hand_run_companion_launch_joins_the_bound_robot(launch: str) -> None:
    """Without the binding its nodes find nothing on Cyclone DDS."""
    done = subprocess.run(
        [sys.executable, "-c", _LAUNCH, str(_REPO / launch)],
        env=_terminal("rmw_cyclonedds_cpp", discovery="SUBNET"),
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert done.stdout.splitlines()[-1:] == ["BOUND"], done.stdout + done.stderr


@pytest.mark.parametrize("rmw", _RMWS)
def test_a_participant_without_the_binding_cannot_command_a_host_only_robot(rmw: str) -> None:
    """Stands in for another computer, which one machine cannot be.

    On Cyclone DDS a process without this host's tag is ignored, here as from elsewhere. On Fast
    DDS shared memory would carry one that runs here, so there the proof is that no DDS socket is
    open on a network address.
    """
    robot_env = _terminal(rmw)
    bind_host_only_graph(robot_env)
    robot = subprocess.Popen(
        [sys.executable, "-c", _ROBOT], env=robot_env, stdout=subprocess.PIPE, text=True
    )
    try:
        assert robot.stdout is not None
        assert robot.stdout.readline().strip() == "ROBOT_UP"
        outsider_env = _terminal(rmw)
        subprocess.run([sys.executable, "-c", _OUTSIDER], env=outsider_env, timeout=60, check=True)
        out, _ = robot.communicate(timeout=60)
    finally:
        robot.kill()
        robot.wait()
    listening, heard = json.loads(out.partition("ROBOT_RESULT ")[2])
    if rmw == "rmw_cyclonedds_cpp":
        assert heard == 0
    else:
        assert listening == ["127.0.0.1"]


@pytest.mark.parametrize("rmw", _RMWS)
@pytest.mark.parametrize("source", sorted(_SOURCES))
def test_a_stop_source_started_in_a_plain_terminal_stops_a_bound_robot(
    source: str, rmw: str
) -> None:
    """Through its own ``main``: the kernel latches on it, and a person's reset holds."""
    bound = _terminal(rmw)
    bind_host_only_graph(bound)
    source_command = [*_in_a_sourced_terminal(bound), *_source_command(source)]
    case = json.dumps([source_command, _kernel_command(), None, ""])
    done = subprocess.run(
        [sys.executable, "-c", _DRIVER, case],
        env=bound, capture_output=True, text=True, timeout=120, check=False,
    )  # fmt: skip
    said = [line for line in done.stdout.splitlines() if "ESTOP_REPEAT_RESULT" in line]
    assert said, done.stdout + done.stderr
    seen = json.loads(said[0].partition("ESTOP_REPEAT_RESULT ")[2])
    assert (seen["alone"], seen["latched"], seen["still_reset"]) == (True, True, True), done.stderr


@pytest.mark.parametrize("rmw", _RMWS)
def test_a_stop_source_with_an_old_binding_stops_a_robot_opened_to_the_network(rmw: str) -> None:
    """Its terminal ran an earlier `deploy env`; the operator has opened the graph since."""
    robot = _terminal(rmw)
    old = dict(robot)
    bind_host_only_graph(old)
    binding = [f"{name}={value}" for name, value in old.items() if name not in robot]
    del robot["ROS_AUTOMATIC_DISCOVERY_RANGE"]
    robot.update(ROS_STATIC_PEERS="10.77.0.2", OPENRAL_ALLOW_NETWORK_ROS="1")
    source = _source_command("human e-stop forwarder")
    case = json.dumps([["env", *binding, *source], _kernel_command(), None, ""])
    done = subprocess.run(
        [sys.executable, "-c", _DRIVER, case],
        env=robot, capture_output=True, text=True, timeout=120, check=False,
    )  # fmt: skip
    said = [line for line in done.stdout.splitlines() if "ESTOP_REPEAT_RESULT" in line]
    assert said, done.stdout + done.stderr
    seen = json.loads(said[0].partition("ESTOP_REPEAT_RESULT ")[2])
    assert (seen["alone"], seen["latched"], seen["still_reset"]) == (True, True, True), done.stderr


_OBSERVER = """
import faulthandler, json, os, signal, subprocess, sys, time, rclpy
env_u, mains, others = json.loads(sys.argv[1])
deploy = []
for number in range(others):  # processes: Cyclone counts those, not nodes
    deploy.append(os.fork())
    if not deploy[-1]:
        rclpy.init(); one = rclpy.create_node(f"other_{number}"); time.sleep(100); os._exit(0)
faulthandler.dump_traceback_later(100, exit=True)  # it hung once in CI, after SEEN: say where
rclpy.init(); node = rclpy.create_node("robot_side")
end = time.monotonic() + 30.0
while time.monotonic() < end and len(set(node.get_node_names())) <= others:
    rclpy.spin_once(node, timeout_sec=0.1)
assert len(set(node.get_node_names())) == others + 1
children = [subprocess.Popen(env_u + [sys.executable, "-c",
    f"import sys; from {m} import main; sys.exit(main())"]) for m in mains]
want = {"openral_deadman_watchdog", "openral_hardware_estop", "openral_human_estop_forwarder",
        "openral_compliance_recorder"}
end = time.monotonic() + 40.0
while time.monotonic() < end and len(set(node.get_node_names()) & want) < len(mains):
    rclpy.spin_once(node, timeout_sec=0.1)
seen = set(node.get_node_names()) - {"robot_side"}
print("SEEN " + json.dumps(sorted(seen)), flush=True)
for one in deploy:
    os.kill(one, signal.SIGKILL)
for child in children:
    child.kill(); child.wait()
"""


@pytest.mark.parametrize("others", [0, 34])
@pytest.mark.parametrize("rmw", _RMWS)
def test_every_stop_node_run_by_hand_joins_the_bound_robot(rmw: str, others: int) -> None:
    """Their real entry points, from a terminal without the binding.

    Also beside a deploy with Nav2, which has more programs than the 32 of Cyclone's default.
    """
    mains = {
        "openral_safety_watchdog.deadman_watchdog_node": "openral_deadman_watchdog",
        "openral_safety_watchdog.hardware_estop_node": "openral_hardware_estop",
        "openral_human_estop.forwarder_node": "openral_human_estop_forwarder",
        "openral_compliance.recorder_node": "openral_compliance_recorder",
    }
    bound = {**_terminal(rmw), "CYCLONEDDS_URI": CYCLONE_CONFIG}
    bind_host_only_graph(bound)
    unbound = _in_a_sourced_terminal(bound)
    done = subprocess.run(
        [sys.executable, "-c", _OBSERVER, json.dumps([unbound, list(mains), others])],
        env=bound, capture_output=True, text=True, timeout=120, check=False,
    )  # fmt: skip
    seen = json.loads(done.stdout.partition("SEEN ")[2] or "[]")
    assert set(mains.values()) <= set(seen), (seen, done.stderr[-2000:])
    assert done.returncode == 0, done.stderr[-4000:]


_CLOCK = """
import rclpy
from rosgraph_msgs.msg import Clock
rclpy.init(); node = rclpy.create_node("simulation")
clock = node.create_publisher(Clock, "/clock", 10); now = [0]
def tick():
    now[0] += 1; clock.publish(Clock(clock=rclpy.time.Time(seconds=now[0]).to_msg()))
node.create_timer(0.1, tick); rclpy.spin(node)
"""
_GRADER = """
import os, sys; sys.path.insert(0, "tools")
import deploy_sim_batch
env, _domain = deploy_sim_batch.batch_env(os.environ)
graph = deploy_sim_batch._SimGraph(env)
graph.spin(8.0); print("NOW", graph.now_s > 0)
"""


@pytest.mark.parametrize("rmw", _RMWS)
def test_the_batch_grader_hears_the_simulation_it_grades(rmw: str) -> None:
    bound = _terminal(rmw)
    bind_host_only_graph(bound)
    simulation = subprocess.Popen([sys.executable, "-c", _CLOCK], env=bound)
    try:
        done = subprocess.run(
            [sys.executable, "-c", _GRADER],
            env=_terminal(rmw, discovery="SUBNET"),
            cwd=_REPO, capture_output=True, text=True, timeout=90, check=False,
        )  # fmt: skip
    finally:
        simulation.kill()
        simulation.wait()
    assert "NOW True" in done.stdout, done.stdout + done.stderr


@pytest.mark.parametrize("rmw", _RMWS)
def test_openral_record_records_a_bound_deploy(rmw: str, tmp_path: Path) -> None:
    if not ros_pkg_available("rosbag2_storage_mcap") or not ros_pkg_available("ros2bag"):
        pytest.skip("needs rosbag2 with its mcap storage")
    bound = _terminal(rmw)
    bind_host_only_graph(bound)
    simulation = subprocess.Popen([sys.executable, "-c", _CLOCK], env=bound)
    code = "from openral_cli.main import app; app()"
    bag = tmp_path / "bag"
    recorder = subprocess.Popen(
        [sys.executable, "-c", code, "record", "-o", str(bag), "--extra-topic", "/clock"],
        env=_terminal(rmw, discovery="SUBNET"),
    )
    try:
        time.sleep(12.0)
        recorder.send_signal(signal.SIGINT)
        recorder.wait(timeout=30)
    finally:
        for child in (recorder, simulation):
            child.kill()
            child.wait()
    assert "/clock" in (bag / "metadata.yaml").read_text()


@pytest.mark.parametrize("rmw", _RMWS)
def test_a_deploy_still_sees_a_same_host_robot_that_is_not_bound(rmw: str) -> None:
    """A vendor driver started by hand drives the same arm, whatever its DDS sockets."""
    from openral_cli._dds_scope import assert_graph_unoccupied

    publisher = (
        "import time, rclpy; from sensor_msgs.msg import JointState; rclpy.init(); "
        "n = rclpy.create_node('joint_state_broadcaster'); "
        "p = n.create_publisher(JointState, '/joint_states', 1); time.sleep(60)"
    )
    plain = _terminal(rmw)
    bound = dict(plain)
    bind_host_only_graph(bound)
    vendor = subprocess.Popen([sys.executable, "-c", publisher], env=plain)
    try:
        with pytest.raises(ROSConfigError, match="already carries real hardware"):
            assert_graph_unoccupied(bound, hal_mode="real")
    finally:
        vendor.kill()
        vendor.wait()
