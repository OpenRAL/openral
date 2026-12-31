"""An E-STOP sent before the safety kernel can hear it still stops the robot (ADR-0140).

The deadman watchdog, the hardware pendant bridge, the human forwarder and the compliance
recorder each stop while no kernel runs. The real C++ kernel is started seconds later and must
latch, without a second press. A person's reset after that must hold: no old repeat may undo it.
The same when the source is cleaned up meanwhile, and when Ctrl+C or a closed terminal ends it: it
finishes the stop first.
Real nodes in their own processes, run by their own ``main``, on both RMWs.
"""

from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import sys
import textwrap
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import pytest
from openral_core.dds_loopback import bind_host_only_graph

from tests.integration._ros_pkg import ros_pkg_available

pytestmark = [
    pytest.mark.skipif(
        not os.getenv("OPENRAL_TEST_ROS_LIVE"),
        reason="live rclpy graph: set OPENRAL_TEST_ROS_LIVE=1 and source install/setup.bash first",
    ),
    pytest.mark.usefixtures("ros_domain"),  # a graph of its own for each test
]

#: Each source's module, node class and set-up: it stops as soon as it is active, with nobody
#: there to hear it.
_SOURCES = {
    "deadman watchdog": (
        "openral_safety_watchdog.deadman_watchdog_node",
        "DeadmanWatchdogNode",
        """
from rclpy.parameter import Parameter
from action_msgs.msg import GoalStatus, GoalStatusArray
# As a deploy runs it: a goal is live and its chunks never come. It ends once the watchdog has
# stopped, or the watchdog would rightly stop again after the reset.
node.set_parameters([Parameter("arm_status_topic", value="/goal_status"),
                     Parameter("first_chunk_deadline_s", value=0.2)])
node.trigger_configure(); node.trigger_activate()
goal = node.create_publisher(GoalStatusArray, "/goal_status", node._arm_sub.qos_profile)
ended = []
def announce():
    if node._triggered:
        ended.append(True)
    live = [] if ended else [GoalStatus(status=GoalStatus.STATUS_EXECUTING)]
    goal.publish(GoalStatusArray(status_list=live))
node.create_timer(0.1, announce)
""",
    ),
    "hardware pendant": (
        "openral_safety_watchdog.hardware_estop_node",
        "HardwareEstopNode",
        """
from rclpy.parameter import Parameter
node.read_pressed_hook = lambda: True
node.set_parameters([Parameter("device", value="/dev/null")])
node.trigger_configure(); node.trigger_activate()
""",
    ),
    "human e-stop forwarder": (
        "openral_human_estop.forwarder_node",
        "HumanEstopForwarderNode",
        """
from std_msgs.msg import Empty
node.trigger_configure(); node.trigger_activate()
button = node.create_publisher(Empty, "/openral/human_estop", 10)
presses = []
def press():
    if not presses and button.get_subscription_count():
        presses.append(button.publish(Empty()))
node.create_timer(0.05, press)
""",
    ),
    "compliance recorder": (
        "openral_compliance.recorder_node",
        "ComplianceRecorderNode",
        """
import os, tempfile
from rclpy.parameter import Parameter
os.environ["OPENRAL_COMPLIANCE_DIR"] = tempfile.mkdtemp()
node.set_parameters([Parameter("stop_when_inactive", value=True)])
node.trigger_configure(); node.trigger_activate()
def deactivate():  # inside spin, as when a person or a launch asks for it
    once.cancel(); node.trigger_deactivate()
once = node.create_timer(0.1, deactivate)
""",
    ),
}


#: Added to a source's set-up: a cleanup, by a person or a launch, right after its stop.
_CLEANED_UP = """
def clean():
    if node._stop is not None and node._stop.pending:
        cleaner.cancel()
        if node._state_machine.current_state[1] == "active":
            node.trigger_deactivate()
        assert node.trigger_cleanup() == TransitionCallbackReturn.SUCCESS
        print("SOURCE CLEANED UP", flush=True)
from rclpy.lifecycle import TransitionCallbackReturn
cleaner = node.create_timer(0.05, clean)
"""


#: Printed when a source's ``main`` has ended. The process can outlive that: with Fast DDS 2.14 the
#: interpreter's end can deadlock in ``destroy_participant`` while other participants disappear.
_MAIN_ENDED = "SOURCE MAIN ENDED"


def _source_command(source: str, before_main: str = "", set_up: str | None = None) -> list[str]:
    """The source's own ``main``, on a node that sets itself up as ``_SOURCES`` says."""
    module, node_class, usual = _SOURCES[source]
    set_up = usual if set_up is None else set_up
    code = (
        f"import {module} as source\n"
        f"Node = source.{node_class}\n"
        "def make():\n"
        "    node = Node()\n"
        f"{textwrap.indent(set_up, '    ')}"
        "    return node\n"
        f"{before_main}\n"
        f"source.{node_class} = make\n"
        "try:\n"
        "    code = source.main()\n"
        "finally:\n"
        f"    print({_MAIN_ENDED!r}, flush=True)\n"
        "raise SystemExit(code)\n"
    )
    return [sys.executable, "-c", code]


def _env(rmw: str) -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if not k.startswith(("ROS_SECURITY_", "ROS_STATIC"))}
    env["RMW_IMPLEMENTATION"] = rmw
    bind_host_only_graph(env)  # as a deploy does
    return env


#: Drives one case and prints what it saw as JSON.
_DRIVER = """
import json, signal, subprocess, sys, threading, time, rclpy
from lifecycle_msgs.srv import ChangeState
from openral_msgs.msg import SafetyStatus
from rclpy.qos import DurabilityPolicy, QoSProfile
from std_msgs.msg import Empty
from std_srvs.srv import Trigger
source, kernel, ended_by, set_up_says = json.loads(sys.argv[1])
rclpy.init(); node = rclpy.create_node("openral_estop_repeat_driver")
stops, statuses, seen = [], [], {}
node.create_subscription(Empty, "/openral/estop", lambda m: stops.append(time.monotonic()), 100)
node.create_subscription(SafetyStatus, "/openral/safety_status",
    lambda m: statuses.append((m.latched, m.stop_epoch)),
    QoSProfile(depth=10, durability=DurabilityPolicy.TRANSIENT_LOCAL))
change = node.create_client(ChangeState, "/openral_safety_kernel/change_state")
reset = node.create_client(Trigger, "/openral/estop_reset")
def until(ready, seconds):
    end = time.monotonic() + seconds
    while not ready() and time.monotonic() < end:
        rclpy.spin_once(node, timeout_sec=0.05)
    return bool(ready())
def call(client, request):
    assert client.wait_for_service(20.0)
    future = client.call_async(request)
    rclpy.spin_until_future_complete(node, future, timeout_sec=10.0)
    return future.result()
children = [subprocess.Popen(source, stdout=subprocess.PIPE, text=True)]
said = []
def relay():
    for line in children[0].stdout:
        said.append(line); sys.stdout.write(line)
threading.Thread(target=relay, daemon=True).start()
try:
    seen["alone"] = until(lambda: stops, 20.0)
    until(lambda: False, 2.5)
    assert until(lambda: set_up_says in "".join(said), 20.0), set_up_says
    children.append(subprocess.Popen(kernel, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL))
    assert change.wait_for_service(20.0)  # up, but it hears no stop until it is configured
    if ended_by:
        for _ in range(2):  # Ctrl+C, and the launch passing it on
            children[0].send_signal(ended_by)
            until(lambda: False, 0.05)
    for transition in (1, 3):
        request = ChangeState.Request(); request.transition.id = transition
        assert call(change, request).success
    seen["latched"] = until(lambda: statuses and statuses[-1][0], 15.0)
    told = len(statuses)  # the kernel counts a stop it already holds with its 1 Hz status
    assert until(lambda: len(statuses) >= told + 2, 15.0)
    until(lambda: False, 0.5)
    settled = len(stops)
    until(lambda: False, 1.5)
    seen["ended"] = len(stops) == settled
    if ended_by:
        # Not its exit code: a callback raises when the signal closes its ROS context meanwhile.
        seen["source_ended"] = children[0].wait(10.0) is not None
    seen["reset"] = call(reset, Trigger.Request()).message
    until(lambda: not statuses[-1][0], 10.0)
    epoch = statuses[-1][1]
    until(lambda: False, 3.0)
    seen["still_reset"] = not any(l for l, e in statuses if e > epoch) and not statuses[-1][0]
finally:
    for child in children:
        child.kill(); child.wait()
# One write: under PYTHONUNBUFFERED=1 print() makes two, and a DDS log line gets between them.
sys.stdout.write("ESTOP_REPEAT_RESULT " + json.dumps(seen) + "\\n"); sys.stdout.flush()
"""


def _skip_without(rmw: str) -> None:
    pytest.importorskip("rclpy")
    pytest.importorskip("openral_msgs.msg")
    # Cyclone is OpenRAL's RMW: its lane fails, never skips, when the RMW is missing.
    if rmw != "rmw_cyclonedds_cpp" and not ros_pkg_available(rmw):
        pytest.skip(f"{rmw} is not installed")


def _kernel_command() -> list[str]:
    ros2 = shutil.which("ros2")
    if ros2 is None or not ros_pkg_available("openral_safety_kernel"):
        pytest.skip("needs a sourced ROS 2 with a built openral_safety_kernel")
    prefix = subprocess.run(
        [ros2, "pkg", "prefix", "openral_safety_kernel"], capture_output=True, text=True, check=True
    ).stdout.strip()
    limits = {
        "n_dof": "1",
        "joint_position_min": "[-1.0]",
        "joint_position_max": "[1.0]",
        "joint_velocity_max": "[1.0]",
        "joint_torque_max": "[1.0]",
        "workspace_box_min_xyz": "[-1.0,-1.0,-1.0]",
        "workspace_box_max_xyz": "[1.0,1.0,1.0]",
    }
    return [
        str(Path(prefix) / "lib/openral_safety_kernel/safety_kernel_node"),
        "--ros-args",
        *(arg for name, value in limits.items() for arg in ("-p", f"{name}:={value}")),
    ]


@pytest.mark.parametrize("rmw", ["rmw_cyclonedds_cpp", "rmw_fastrtps_cpp"])
@pytest.mark.parametrize(
    "ended_by",
    [None, signal.SIGINT, signal.SIGHUP],
    ids=["running", "ended-by-a-signal", "ended-by-a-closed-terminal"],
)
@pytest.mark.parametrize("cleaned_up", [False, True], ids=["configured", "cleaned-up"])
@pytest.mark.parametrize("source", sorted(_SOURCES))
def test_a_stop_sent_before_the_kernel_runs_latches_it_and_a_reset_holds(
    source: str, cleaned_up: bool, ended_by: signal.Signals | None, rmw: str
) -> None:
    _skip_without(rmw)
    set_up = _SOURCES[source][2] + _CLEANED_UP if cleaned_up else None
    says = "SOURCE CLEANED UP" if cleaned_up else ""
    case = json.dumps([_source_command(source, set_up=set_up), _kernel_command(), ended_by, says])
    done = subprocess.run(
        [sys.executable, "-c", _DRIVER, case],
        env=_env(rmw), capture_output=True, text=True, timeout=120, check=False,
    )  # fmt: skip
    said = [line for line in done.stdout.splitlines() if "ESTOP_REPEAT_RESULT" in line]
    assert said, done.stdout + done.stderr
    assert ("SOURCE CLEANED UP" in done.stdout) is cleaned_up, done.stdout + done.stderr
    assert json.loads(said[0].partition("ESTOP_REPEAT_RESULT ")[2]) == {
        "alone": True,
        "latched": True,
        "ended": True,
        "reset": "estop cleared",
        "still_reset": True,
        **({"source_ended": True} if ended_by else {}),
    }, done.stderr


@pytest.mark.wall_clock  # how soon it ends: the quiet lane, after the shards
def test_a_stop_that_no_kernel_confirms_does_not_hold_the_process_for_long() -> None:
    """``ros2 launch`` sends SIGTERM 5 s after its SIGINT, and SIGKILL 5 s later: the node says
    before that what is left open."""
    pytest.importorskip("rclpy")
    pytest.importorskip("openral_msgs.msg")
    from openral_safety_watchdog.stop_repeater import FINISH_BY_S

    source = _start(_source_command("hardware pendant"), 0, "rmw_cyclonedds_cpp")
    with _killed_after([source], 90.0):
        said = _read_until(source, "safety.stop_unconfirmed")  # it is stopping, nobody answers
        assert "safety.stop_unconfirmed" in said, said
        ended_at = time.monotonic()
        source.send_signal(signal.SIGINT)
        rest, _ = source.communicate(timeout=30)
        assert FINISH_BY_S - 0.5 < time.monotonic() - ended_at < 10.0
        assert "safety.stop_abandoned" in rest


def _start(command: list[str], i: int, rmw: str) -> subprocess.Popen[str]:
    """A source with a goal and a stop of its own: a deadman that hears a stop does not fire."""
    names = ("/goal_status", "/openral/estop", "/openral/human_estop")
    remaps = [arg for name in names for arg in ("-r", f"{name}:={name}_{i}")]
    return subprocess.Popen(
        [*command, "--ros-args", *remaps],
        env=_env(rmw), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
    )  # fmt: skip


def _read_until(child: subprocess.Popen[str], what: str) -> str:
    """The child's output up to and with ``what``, or all of it when that never comes."""
    assert child.stdout is not None
    said = ""
    while what not in said and (line := child.stdout.readline()):
        said += line
    return said


@contextmanager
def _killed_after(children: list[subprocess.Popen[str]], seconds: float) -> Iterator[None]:
    """Kill the children at the end, or after ``seconds``, which ends every read of them."""
    guards = [threading.Timer(seconds, child.kill) for child in children]
    try:
        for guard in guards:
            guard.start()
        yield
    finally:
        for guard in guards:
            guard.cancel()
        for child in children:
            child.kill()
            child.wait()


#: Hears who stopped the robot, as the recorder and the reasoner do, and the stop itself.
_WITNESS = """
import rclpy
from openral_msgs.msg import FailureTrigger
from openral_safety_watchdog._qos import estop_qos, failure_qos
from std_msgs.msg import Empty
rclpy.init(); node = rclpy.create_node("openral_witness")
def heard(m): print("EVIDENCE", m.kind == m.KIND_HUMAN, m.evidence_json, flush=True)
node.create_subscription(FailureTrigger, "/openral/failure/safety", heard, failure_qos())
node.create_subscription(Empty, "/openral/estop", lambda _: print("STOP", flush=True), estop_qos())
print("WITNESS READY", flush=True)
rclpy.spin(node)
"""


class _Heard(list[str]):
    """The lines, and the witness that hears them."""

    process: subprocess.Popen[str]
    stops = 0  # how often it heard ``/openral/estop``


@contextmanager
def _evidence(rmw: str) -> Iterator[_Heard]:
    """What a witness heard on ``/openral/failure/safety``: complete when the block has ended.

    For a test that expects something there: it waits for the first line, then for one too many."""
    heard = _Heard()
    witness = heard.process = _start([sys.executable, "-c", _WITNESS], 0, rmw)
    with _killed_after([witness], 120.0):
        ready = _read_until(witness, "WITNESS READY")
        assert "WITNESS READY" in ready, ready
        yield heard
        with _killed_after([witness], 20.0):
            said = _read_until(witness, "EVIDENCE")
            time.sleep(0.5)
        assert witness.stdout is not None
        said += witness.stdout.read()
        heard += [line for line in said.splitlines() if "EVIDENCE" in line]
        heard.stops = said.splitlines().count("STOP")


def _say(commands: list[list[str]], rmw: str) -> list[str]:
    """What the sources print until their ``main`` ends, side by side and with no kernel."""
    _skip_without(rmw)
    children = [_start(command, i, rmw) for i, command in enumerate(commands)]
    with _killed_after(children, 90.0):
        said = [_read_until(child, _MAIN_ENDED) for child in children]
    for output in said:
        assert _MAIN_ENDED in output, output
    return said


@pytest.mark.parametrize("rmw", ["rmw_cyclonedds_cpp", "rmw_fastrtps_cpp"])
@pytest.mark.parametrize("source", sorted(_SOURCES))
def test_a_signal_inside_the_callback_that_stops_does_not_lose_the_stop(
    source: str, rmw: str
) -> None:
    """The press is taken, and the node has not noted its stop yet: an interrupt raised there
    leaves nothing that could be sent."""
    in_the_callback = """
import os, signal, time
make_node = make
def make():
    node = make_node()
    send = node._stop.stop
    def stop(*press):
        signal.raise_signal({signum})
        until = time.monotonic() + 20.0
        while node.context.ok():  # rclpy closes it on a thread of its own
            if time.monotonic() > until:
                print("THE SIGNAL NEVER CLOSED THE CONTEXT", flush=True); os._exit(1)
            time.sleep(0.01)
        send(*press)
    node._stop.stop = stop
    return node
"""
    signals = (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)
    said = _say(
        [_source_command(source, in_the_callback.format(signum=int(s))) for s in signals], rmw
    )
    for signum, output in zip(signals, said, strict=True):
        assert "safety.stop_abandoned" in output, f"{signum.name}\n{output}"
        if source == "compliance recorder":  # its log names the reason too
            assert "compliance.estop_published (inactive)" in output, f"{signum.name}\n{output}"


@pytest.mark.parametrize("rmw", ["rmw_cyclonedds_cpp", "rmw_fastrtps_cpp"])
@pytest.mark.parametrize("comes", ["before the stop", "before the report", "after the report"])
@pytest.mark.parametrize("source", sorted(_SOURCES))
def test_a_signal_inside_the_callback_that_stops_does_not_lose_who_stopped(
    source: str, comes: str, rmw: str
) -> None:
    """The signal closes the ROS context, and the running callback can publish nothing more. The
    stop goes on elsewhere; so must the report, and no reader may get it twice."""
    _skip_without(rmw)
    signal_comes = f"""
import os, signal, time
make_node = make
def make():
    node = make_node()
    def end():
        signal.raise_signal(signal.SIGTERM)
        until = time.monotonic() + 20.0
        while node.context.ok():  # rclpy closes it on a thread of its own
            if time.monotonic() > until:
                print("THE SIGNAL NEVER CLOSED THE CONTEXT", flush=True); os._exit(1)
            time.sleep(0.01)
    def ending(publish, first):
        def both(*args):
            while not node._failure_pub.get_subscription_count(): time.sleep(0.01)
            time.sleep(0.3)  # the witness must have found this node too
            if first: end()
            publish(*args)
            if not first: end()
        return both
    if {comes == "before the stop"}:
        node._stop.stop = ending(node._stop.stop, True)
    else:
        first = {comes == "before the report"}
        node._failure_pub.publish = ending(node._failure_pub.publish, first)
    return node
"""
    set_up = None
    if source == "compliance recorder":
        # Once it has found its readers, the witness and itself: it reads that topic too.
        # Stopped 0.1 s after its start it may not know them yet, and nobody waits for those.
        set_up = _SOURCES[source][2].replace(
            "def deactivate():",
            """import time
begun = time.monotonic()
def deactivate():
    if time.monotonic() < begun + 1.0 or len(node._stop._evidence_readers) < 2: return
    stop_recording()
def stop_recording():""",
        )
    with _evidence(rmw) as heard:
        said = _say([_source_command(source, signal_comes, set_up)], rmw)[0]
    assert "safety.stop_abandoned" in said, said
    assert "safety.stop_evidence_lost" not in said, said
    assert len(heard) == 1, (heard, said)
    who = json.loads(heard[0].split(maxsplit=2)[2])
    if source == "deadman watchdog":
        assert (who["kind"], who["operation"]) == ("timeout", "first_chunk"), who
    elif source == "compliance recorder":
        assert (who["kind"], who["state"]) == ("controller", "inactive"), who
    else:
        assert who == _WHO_PRESSED[source]


#: Sources that are pressed inside a callback of their own, which then holds the node up until
#: the signal has closed its ROS context: the press is there, its callback never starts.
_PRESSED_AT_THE_END = {
    "hardware pendant": """
import signal, time
from rclpy.parameter import Parameter
pressed = []
node.read_pressed_hook = lambda: bool(pressed)
node.set_parameters([Parameter("device", value="/dev/null")])
node.trigger_configure(); node.trigger_activate()
def end():
    if {pressed}: pressed.append(True)
    signal.raise_signal(signal.SIGTERM); time.sleep(0.3)
node.create_timer(1.0, end)
""",
    "human e-stop forwarder": """
import signal, time
from std_msgs.msg import Empty
node.trigger_configure(); node.trigger_activate()
button = node.create_publisher(Empty, "/openral/human_estop", 10)
def end():
    if button.get_subscription_count():
        if {pressed}: button.publish(Empty())
        signal.raise_signal(signal.SIGTERM); time.sleep(0.3)
node.create_timer(0.5, end)
""",
}


def _once_known(set_up: str, witnesses: int) -> str:
    """``set_up``, but its press and signal wait until the source knows so many witnesses.

    As in a deploy, where a source has run for a while. One that ends within about a second of
    its start may not have found a slow reader yet, and its finisher does not wait for that one.
    """
    return set_up.replace(
        "def end():",
        f"""
import os
known = []
begun = time.monotonic()
def end():
    readers = sorted(node._stop._evidence_readers.values())
    if time.monotonic() > begun + 60.0:
        print("NEVER KNEW THE WITNESSES, ONLY", readers, flush=True); os._exit(1)
    known.append(readers.count("/openral_witness") == {witnesses})
    if not all(known[-3:]) or len(known) < 3: return
    print("SOURCE ENDS", flush=True); time.sleep(0.3)""",
    )


_WHO_PRESSED = {
    "hardware pendant": {"kind": "human", "actor": "hardware_pendant", "reason": "pressed"},
    "human e-stop forwarder": {
        "kind": "human",
        "actor": "unknown_human_channel",
        "reason": "human_estop",
    },
}


@pytest.mark.parametrize("rmw", ["rmw_cyclonedds_cpp", "rmw_fastrtps_cpp"])
@pytest.mark.parametrize("source", sorted(_PRESSED_AT_THE_END))
def test_a_press_that_had_arrived_when_the_signal_came_still_stops(source: str, rmw: str) -> None:
    set_ups = [
        _once_known(_PRESSED_AT_THE_END[source].format(pressed=p), witnesses=1)
        for p in (True, False)
    ]
    _skip_without(rmw)
    with _evidence(rmw) as heard:
        pressed, untouched = _say([_source_command(source, set_up=s) for s in set_ups], rmw)
    assert "while ending" in pressed and "safety.stop_abandoned" in pressed, pressed
    assert "openral_stop_finisher" not in untouched, untouched
    assert len(heard) == 1 and heard[0].startswith("EVIDENCE True"), f"{heard}\n{pressed}"
    who = json.loads(heard[0].removeprefix("EVIDENCE True "))
    assert who == _WHO_PRESSED[source]


@pytest.mark.parametrize("rmw", ["rmw_cyclonedds_cpp", "rmw_fastrtps_cpp"])
@pytest.mark.parametrize("source", sorted(_WHO_PRESSED))
def test_who_pressed_reaches_a_reader_that_is_found_after_the_others(source: str, rmw: str) -> None:
    """A deploy has several readers, and DDS finds one of them later: the finisher sent to those
    it had. Here that one is held up as the source ends, for longer than the others take.

    Only Fast DDS lost it: Cyclone has one domain per process, so its finisher knows at once whom
    the ended node knew. A finisher that does not wait for those sent after 0.65 to 1.5 s, and this
    test failed in 14 of 16 runs on Fast DDS (a busy machine can delay it past the 2 s)."""
    _skip_without(rmw)
    set_up = _once_known(_PRESSED_AT_THE_END[source].format(pressed=True), witnesses=3)
    others = [_start([sys.executable, "-c", _WITNESS], 0, rmw) for _ in range(2)]
    with _killed_after(others, 120.0):
        for other in others:
            _read_until(other, "WITNESS READY")
        with _evidence(rmw) as heard:
            late = heard.process
            child = _start(_source_command(source, set_up=set_up), 0, rmw)
            with _killed_after([child], 90.0):
                said = _read_until(child, "SOURCE ENDS")
                assert "SOURCE ENDS" in said, said
                late.send_signal(signal.SIGSTOP)
                said += _read_until(child, "while ending")
                time.sleep(2.0)
                late.send_signal(signal.SIGCONT)
                said += _read_until(child, _MAIN_ENDED)
    assert "while ending" in said and "safety.stop_evidence_lost" not in said, said
    assert [json.loads(line.split(maxsplit=2)[2]) for line in heard] == [_WHO_PRESSED[source]], said


#: A person's button in a process of its own; SIGUSR1 presses it.
_BUTTON = """
import signal, time, rclpy
from std_msgs.msg import Empty
rclpy.init()
button = rclpy.create_node("button").create_publisher(Empty, "/openral/human_estop", 10)
signal.signal(signal.SIGUSR1, lambda *_: button.publish(Empty()))
while not button.get_subscription_count(): time.sleep(0.02)
time.sleep(1.0)  # both sides have matched
print("BUTTON READY", flush=True)
while True: time.sleep(0.1)
"""


@pytest.mark.wall_clock  # when it ends: the quiet lane, after the shards
@pytest.mark.parametrize("rmw", ["rmw_cyclonedds_cpp", "rmw_fastrtps_cpp"])
def test_further_signals_neither_end_the_last_look_nor_lose_a_press_found_in_it(rmw: str) -> None:
    """Ctrl+C twice, a press that arrives 3 s later, then the SIGTERM of ``ros2 launch`` while the
    stop still goes out. No kernel answers, and yet it ends before launch or docker kills (10 s)."""
    _skip_without(rmw)
    source = "human e-stop forwarder"
    set_up = "node.trigger_configure(); node.trigger_activate()\n"
    with _evidence(rmw) as heard:
        forwarder = _start(_source_command(source, set_up=set_up), 0, rmw)
        button = _start([sys.executable, "-c", _BUTTON], 0, rmw)
        with _killed_after([forwarder, button], 60.0):
            assert "BUTTON READY" in _read_until(button, "BUTTON READY")
            begun = time.monotonic()
            for at, child, signum in (
                (0.0, forwarder, signal.SIGINT),
                (0.5, forwarder, signal.SIGINT),
                (3.0, button, signal.SIGUSR1),
                (5.0, forwarder, signal.SIGTERM),
            ):
                time.sleep(max(0.0, begun + at - time.monotonic()))
                child.send_signal(signum)
            said = _read_until(forwarder, _MAIN_ENDED)
            took = time.monotonic() - begun
    assert "safety.human_estop_forwarded while ending" in said, said
    assert "safety.stop_abandoned" in said, said  # sent to the end, not cut off by SIGTERM
    assert _MAIN_ENDED in said and took < 10.0, (took, said)
    assert [json.loads(line.split(maxsplit=2)[2]) for line in heard] == [_WHO_PRESSED[source]], said


@pytest.mark.parametrize("rmw", ["rmw_cyclonedds_cpp", "rmw_fastrtps_cpp"])
def test_a_forwarder_whose_last_look_is_cut_off_does_not_claim_a_press(rmw: str) -> None:
    """A signal more than 10 s (here 1 s) after the first ends the last look (3.5 s, here 60 s).
    It may have taken a press, so the robot stops, but nobody saw one."""
    _skip_without(rmw)
    long_look = """
look = node.last_look
def last_look():
    print("LOOKING", flush=True)
    return look()
node.last_look = last_look
"""
    before_main = "from openral_core import ros_signals\nros_signals._HUNG_S = 1.0\n"
    before_main += "source._LAST_LOOK_S = 60.0"
    source = "human e-stop forwarder"
    set_up = _PRESSED_AT_THE_END[source].format(pressed=False) + long_look
    with _evidence(rmw) as heard:
        forwarder = _start(_source_command(source, before_main, set_up), 0, rmw)
        with _killed_after([forwarder], 50.0):
            said = _read_until(forwarder, "LOOKING")
            assert "LOOKING" in said, said
            time.sleep(1.5)
            forwarder.send_signal(signal.SIGINT)
            said += _read_until(forwarder, _MAIN_ENDED)
    assert "safety.stop_abandoned" in said, said
    assert len(heard) == 1, f"{heard}\n{said}"
    who = json.loads(heard[0].removeprefix("EVIDENCE True "))
    assert who == {**_WHO_PRESSED[source], "reason": "read_interrupted"}


#: The recorder's disk fails right before it ends, so its last record cannot be written.
_ENDS_ON_A_BROKEN_DISK = """
import os, pathlib, shutil, signal, tempfile, time
os.environ["OPENRAL_COMPLIANCE_DIR"] = tempfile.mkdtemp()
node.trigger_configure(); node.trigger_activate()
def end():
    log = pathlib.Path(os.environ["OPENRAL_COMPLIANCE_DIR"])
    shutil.rmtree(log); log.write_text("no directory any more")
    {ends}
node.create_timer(0.5, end)
"""


@pytest.mark.parametrize("rmw", ["rmw_cyclonedds_cpp", "rmw_fastrtps_cpp"])
def test_a_recorder_that_ends_on_a_broken_disk_claims_no_stop_it_cannot_send(rmw: str) -> None:
    """After a signal ROS is closed and nothing can go out: the log says what was not written,
    and no more."""
    says_how_it_ended = """
main = source.main
def source_main():
    print("ENDED WITH", main())
source.main = source_main
"""
    set_up = _ENDS_ON_A_BROKEN_DISK.format(
        ends="signal.raise_signal(signal.SIGTERM); time.sleep(0.3)"
    )
    (said,) = _say([_source_command("compliance recorder", says_how_it_ended, set_up)], rmw)
    assert "compliance.log_write_failed session" in said, said
    assert "compliance.estop_" not in said, said
    assert "ENDED WITH 0" in said, said


@pytest.mark.parametrize("rmw", ["rmw_cyclonedds_cpp", "rmw_fastrtps_cpp"])
def test_a_recorder_that_crashes_on_a_broken_disk_stops_the_robot(rmw: str) -> None:
    """After a crash ROS is still open: a reader on ``/openral/estop`` gets the stop, and why."""
    _skip_without(rmw)
    set_up = _once_known(_ENDS_ON_A_BROKEN_DISK.format(ends="raise RuntimeError('a bug')"), 1)
    with _evidence(rmw) as heard:
        recorder = _start(_source_command("compliance recorder", set_up=set_up), 0, rmw)
        with _killed_after([recorder], 90.0):
            said = _read_until(recorder, _MAIN_ENDED)
    assert "compliance.log_write_failed session" in said, said
    assert heard.stops, said
    assert [json.loads(line.split(maxsplit=2)[2])["state"] for line in heard] == [
        "log_write_failed"
    ], said
    assert "compliance.estop_published (log_write_failed)" in said, said


@pytest.mark.parametrize("rmw", ["rmw_cyclonedds_cpp", "rmw_fastrtps_cpp"])
@pytest.mark.parametrize("source", sorted(_SOURCES))
def test_a_signal_during_the_start_ends_a_source(source: str, rmw: str) -> None:
    """Before rclpy handles signals, and before ``spin``: it ends by itself, or ``_say`` fails."""
    before_rclpy = """
import rclpy, signal
init = rclpy.init
def late_init(**kwargs):
    signal.raise_signal(signal.SIGTERM); init(**kwargs)
rclpy.init = late_init
"""
    before_spin = """
import signal, time
make_node = make
def make():
    signal.raise_signal(signal.SIGTERM); time.sleep(0.3)
    return make_node()
"""
    for output in _say([_source_command(source, s) for s in (before_rclpy, before_spin)], rmw):
        assert "openral_stop_finisher" not in output, output


@pytest.mark.parametrize("rmw", ["rmw_cyclonedds_cpp", "rmw_fastrtps_cpp"])
@pytest.mark.parametrize("hangs_in", ["a-poll", "a-poll-that-asks-ros", "the-last-look"])
def test_ending_a_pendant_whose_driver_hangs_in_a_read_stops_the_robot(
    hangs_in: str, rmw: str
) -> None:
    """One signal is enough: a hung read may hide a press.

    So it stops, as for a read that raises, and does not read the driver again. `docker stop` sends
    only one signal and `ros2 launch` its second after 5 s; both kill after 10 s. The bridge waited
    for one that came more than 10 s after the first.
    """
    _skip_without(rmw)
    hangs = f"""
def read():
    if {hangs_in == "the-last-look"} and node.context.ok():
        print("POLLED", flush=True)
        return False
    print("READING", flush=True)
    while {hangs_in == "a-poll-that-asks-ros"}:  # rclpy takes a lock for it
        node.context.ok()
    time.sleep(600)
node._read_pressed = read
"""
    set_up = _PRESSED_AT_THE_END["hardware pendant"].format(pressed=False) + hangs
    pendant = _start(_source_command("hardware pendant", "import time", set_up), 0, rmw)
    with _killed_after([pendant], 30.0):
        first = "POLLED" if hangs_in == "the-last-look" else "READING"
        said = _read_until(pendant, first)
        assert first in said, said
        signalled_at = time.monotonic()
        pendant.send_signal(signal.SIGTERM)
        if hangs_in == "the-last-look":
            said = _read_until(pendant, "READING")
            assert "READING" in said, said
        said = _read_until(pendant, _MAIN_ENDED)
        took_s = time.monotonic() - signalled_at
    assert _MAIN_ENDED in said, said
    assert took_s < 10.0, "killed before it could say so"
    assert "reason='read_hung'" in said and "safety.stop_abandoned" in said, said
    assert "READING" not in said, said


_READS = {
    "times out by the alarm signal": (
        """
import signal
def too_late(*_):
    raise TimeoutError("the driver's own")
signal.signal(signal.SIGALRM, too_late)
def read():
    signal.setitimer(signal.ITIMER_REAL, 0.3); time.sleep(600)
""",
        "the driver's own",
    ),
    "waits 3 s in C code": (
        """
import ctypes
libc = ctypes.CDLL(None, use_errno=True)
def read():
    if libc.poll(None, 0, 3000):
        raise OSError(ctypes.get_errno(), "interrupted")
    print("ANSWERED", flush=True)
    return False
""",
        "ANSWERED",
    ),
}


@pytest.mark.parametrize("rmw", ["rmw_cyclonedds_cpp", "rmw_fastrtps_cpp"])
@pytest.mark.parametrize("read", sorted(_READS))
def test_no_signal_of_the_bridge_disturbs_a_drivers_read(read: str, rmw: str) -> None:
    """The bridge took the alarm signal: a driver that uses it hung with no stop, and one that
    waits in C code failed, which stopped the robot."""
    _skip_without(rmw)
    driver, expected = _READS[read]
    set_up = _PRESSED_AT_THE_END["hardware pendant"].format(pressed=False) + driver
    set_up += "\nnode._read_pressed = read\n"
    pendant = _start(_source_command("hardware pendant", "import time", set_up), 0, rmw)
    with _killed_after([pendant], 30.0):
        said = _read_until(pendant, expected)
    assert expected in said, said
    assert "interrupted" not in said, said


#: Seconds between the two signals, around the moments at which a stop was lost: most between
#: 1.5 and 3 ms, some up to 20 ms (measured on a busy machine).
_GAPS_S = (0.0005, 0.001, 0.0015, 0.002, 0.0025, 0.003, 0.006, 0.013)


@pytest.mark.parametrize("rmw", ["rmw_cyclonedds_cpp", "rmw_fastrtps_cpp"])
@pytest.mark.parametrize("second", [signal.SIGINT, signal.SIGTERM], ids=lambda s: s.name)
@pytest.mark.parametrize("source", sorted(_SOURCES))
def test_a_second_signal_right_behind_the_first_does_not_lose_the_stop(
    source: str, second: signal.Signals, rmw: str
) -> None:
    """A launch that passes Ctrl+C on next to the terminal sends two within a millisecond. The
    second one landed between the end of ``rclpy.spin`` and the finisher, and ended the process
    there. No kernel runs, so a source that goes on with its stop says at the end that nobody
    confirmed it."""
    _skip_without(rmw)
    children = [_start(_source_command(source), i, rmw) for i in range(len(_GAPS_S))]
    lost = {}
    with _killed_after(children, 90.0):
        for child in children:  # it is stopping, and nobody answers
            said = _read_until(child, "safety.stop_unconfirmed")
            assert "safety.stop_unconfirmed" in said, said
        for child, gap_s in zip(children, _GAPS_S, strict=True):
            child.send_signal(signal.SIGINT)
            due = time.perf_counter() + gap_s
            while time.perf_counter() < due:  # sleep() is not this exact
                pass
            child.send_signal(second)
        for child, gap_s in zip(children, _GAPS_S, strict=True):
            rest = _read_until(child, _MAIN_ENDED)
            if "safety.stop_abandoned" not in rest:
                lost[gap_s] = f"after {gap_s} s, exit code {child.poll()}:\n{rest}"
    assert not lost, "\n".join(lost.values())


#: ``openral estop`` hangs right after a stop that the kernel took; meanwhile a person resets it.
_HELD_UP = """
import json, subprocess, sys, time, rclpy
from lifecycle_msgs.srv import ChangeState
from openral_cli.estop import _stop_until_confirmed
from openral_msgs.msg import SafetyStatus
from rclpy.executors import SingleThreadedExecutor
from rclpy.qos import DurabilityPolicy, QoSProfile
from std_srvs.srv import Trigger
kernel = subprocess.Popen(json.loads(sys.argv[1]), stdout=subprocess.DEVNULL)
try:
    rclpy.init()
    person = rclpy.create_node("openral_estop_test_person")
    executor = SingleThreadedExecutor(); executor.add_node(person)
    latched = []
    person.create_subscription(SafetyStatus, "/openral/safety_status",
        lambda m: latched.append(bool(m.latched)),
        QoSProfile(depth=10, durability=DurabilityPolicy.TRANSIENT_LOCAL))
    change = person.create_client(ChangeState, "/openral_safety_kernel/change_state")
    reset = person.create_client(Trigger, "/openral/estop_reset")
    spin_once = SingleThreadedExecutor.spin_once
    def until(ready, seconds):
        end = time.monotonic() + seconds
        while not ready() and time.monotonic() < end:
            spin_once(executor, timeout_sec=0.05)
        return ready()
    def call(client, request):
        assert client.wait_for_service(20.0)
        future = client.call_async(request)
        assert until(future.done, 10.0)
        return future.result()
    for transition in (1, 3):
        request = ChangeState.Request(); request.transition.id = transition
        assert call(change, request).success
    assert until(lambda: latched and not latched[-1], 10.0)
    answers = []
    def held_up(self, timeout_sec=None):
        # Each time: a command that hears the kernel only after its stop rightly goes on.
        if timeout_sec and until(lambda: latched[-1], 1.0):
            until(lambda: False, 0.8)  # the kernel's cooldown
            answers.append(call(reset, Trigger.Request()).message)
            assert until(lambda: not latched[-1], 5.0)
            until(lambda: False, 0.5)
        spin_once(self, timeout_sec=timeout_sec)
    SingleThreadedExecutor.spin_once = held_up
    _used, why = _stop_until_confirmed(rclpy.create_node("openral_cli_estop"), 60.0)
    since = len(latched)
    until(lambda: False, 3.0)
    print("HELD_UP_RESULT " + json.dumps([answers, why, any(latched[since - 1:])]), flush=True)
finally:
    kernel.kill(); kernel.wait()
"""


@pytest.mark.parametrize("rmw", ["rmw_cyclonedds_cpp", "rmw_fastrtps_cpp"])
def test_openral_estop_held_up_after_its_stop_does_not_undo_a_reset(rmw: str) -> None:
    _skip_without(rmw)
    done = subprocess.run(
        [sys.executable, "-c", _HELD_UP, json.dumps(_kernel_command())],
        env=_env(rmw), capture_output=True, text=True, timeout=110, check=False,
    )  # fmt: skip
    said = [line for line in done.stdout.splitlines() if "HELD_UP_RESULT" in line]
    assert said, done.stdout + done.stderr
    answers, why, stopped_again = json.loads(said[0].partition("HELD_UP_RESULT ")[2])
    assert answers and set(answers) == {"estop cleared"}
    assert "a reset has released it since" in why  # not "stopped": it can move
    assert not stopped_again
