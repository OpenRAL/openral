"""#847 operator jog: the deploy switch, the launch's kernel params, and the reasoner's hints.

The kernel rule itself is pinned in
``cpp/openral_safety_kernel/test/test_lifecycle_kernel.cpp`` (the ``*Jog*`` tests); the
dashboard actions in ``python/observability/tests/test_dashboard_actions.py``.
"""

from __future__ import annotations

import importlib.util
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from openral_core import DeployRuntime, RobotDescription
from openral_core.exceptions import ROSConfigError

_REPO = Path(__file__).resolve().parents[2]
_LAUNCH = _REPO / "packages/openral_rskill_ros/launch/deploy_e2e.launch.py"


@pytest.fixture(scope="module")
def launch_module() -> Any:
    """The real launch file, loaded by path — it is not an importable package."""
    for dep in ("launch", "launch_ros", "lifecycle_msgs", "openral_foxglove_bringup"):
        pytest.importorskip(dep, reason=f"{dep} is a module-level import of the launch file")
    spec = importlib.util.spec_from_file_location("deploy_e2e_launch_jog", _LAUNCH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["deploy_e2e_launch_jog"] = module
    spec.loader.exec_module(module)
    return module


def test_the_jog_is_off_unless_the_scene_turns_it_on() -> None:
    assert DeployRuntime().operator_jog_enabled is False
    assert DeployRuntime(operator_jog_enabled=True).operator_jog_enabled is True


def test_the_launch_takes_the_jog_row_period_from_the_manifest(launch_module: Any) -> None:
    robot = RobotDescription.from_yaml(str(_REPO / "robots/openarm/robot.yaml"))
    derive = launch_module._operator_jog_kernel_params
    assert derive(False, robot) == {"jog_enabled": False}
    params = derive(True, robot)
    assert params["jog_enabled"] is True
    assert robot.control_rate_hz is not None
    assert params["jog_control_period_s"] == pytest.approx(1.0 / robot.control_rate_hz)
    grippers = [j.name for j in robot.joints if j.role == "gripper"]
    assert grippers, "the OpenArm manifest names its grippers"
    assert params["jog_hold_command_joints"] == grippers


def test_the_launch_omits_an_empty_gripper_hold_list(launch_module: Any) -> None:
    """launch_ros refuses an empty list param: a robot without grippers passes none."""
    robot = RobotDescription.from_yaml(str(_REPO / "robots/openarm/robot.yaml"))
    gripperless = robot.model_copy(
        update={
            "joints": [
                j.model_copy(update={"role": None}) if j.role == "gripper" else j
                for j in robot.joints
            ]
        }
    )
    params = launch_module._operator_jog_kernel_params(True, gripperless)
    assert params["jog_enabled"] is True
    assert "jog_hold_command_joints" not in params


def test_the_launch_refuses_a_jog_on_a_mobile_robot(launch_module: Any) -> None:
    robot = RobotDescription.from_yaml(str(_REPO / "robots/openamrobot_v2/robot.yaml"))
    assert robot.base_joints
    with pytest.raises(ROSConfigError, match="base_joints"):
        launch_module._operator_jog_kernel_params(True, robot)


def test_the_launch_refuses_a_jog_without_a_control_rate(launch_module: Any) -> None:
    robot = RobotDescription.from_yaml(str(_REPO / "robots/openarm/robot.yaml"))
    rateless = robot.model_copy(update={"action_spec": None})
    with pytest.raises(ROSConfigError, match="control_freq_hz"):
        launch_module._operator_jog_kernel_params(True, rateless)


def test_the_reasoner_waits_for_an_operator_who_is_jogging() -> None:
    from openral_reasoner.context import _CONTROLLER_STATE_REFLECTIONS

    for state in ("drop_jog_active", "drop_jog_refused"):
        assert "wait for the operator" in _CONTROLLER_STATE_REFLECTIONS[state]
    assert "reset" in _CONTROLLER_STATE_REFLECTIONS["drop_jog_idle"]


@pytest.mark.parametrize(("kernel_up", "hung"), [(True, False), (True, True), (False, False)])
def test_a_cli_start_nobody_will_hold_stops_the_robot_again(
    ros_init: None, capsys: pytest.CaptureFixture[str], kernel_up: bool, hung: bool
) -> None:
    """#847 review: a jog start whose id never reaches the operator (no answer in time, or
    the release refused) publishes /openral/estop, so the kernel latches again rather than
    stay unlatched in a session nobody holds. Real nodes, the real topics. The HAL is matched
    first: it never stands for the kernel, and without the kernel the stop is not claimed. Nor
    when the kernel is subscribed but ``hung``: only its own status acknowledges a stop."""
    rclpy = pytest.importorskip("rclpy")
    from openral_cli.estop import _ESTOP_TOPIC, _relatch
    from openral_msgs.msg import SafetyStatus
    from rclpy.executors import SingleThreadedExecutor
    from rclpy.qos import QoSDurabilityPolicy, QoSProfile, QoSReliabilityPolicy
    from std_msgs.msg import Empty

    hal = rclpy.create_node("openral_hal_jog_test")
    cli = rclpy.create_node("jog_test_cli_relatch")
    kernel = None
    spinner = SingleThreadedExecutor()
    got: list[Empty] = []
    try:
        qos = QoSProfile(
            reliability=QoSReliabilityPolicy.RELIABLE,
            durability=QoSDurabilityPolicy.VOLATILE,
            depth=10,
        )
        heard_by_hal: list[Empty] = []
        hal.create_subscription(Empty, _ESTOP_TOPIC, heard_by_hal.append, qos)
        late = None
        if kernel_up:

            def start_kernel() -> None:
                nonlocal kernel
                kernel = rclpy.create_node("openral_safety_kernel")
                status_pub = kernel.create_publisher(
                    SafetyStatus,
                    "/openral/safety_status",
                    QoSProfile(depth=1, durability=QoSDurabilityPolicy.TRANSIENT_LOCAL),
                )

                def report() -> None:  # at the latch, then at 1 Hz, with its stop count
                    status_pub.publish(SafetyStatus(latched=bool(got), stop_epoch=100 + len(got)))

                def on_stop(msg: Empty) -> None:
                    got.append(msg)
                    if len(got) == 1:
                        report()

                if hung:
                    kernel.create_subscription(Empty, _ESTOP_TOPIC, lambda _m: None, qos)
                    return
                kernel.create_subscription(Empty, _ESTOP_TOPIC, on_stop, qos)
                kernel.create_timer(1.0, report)
                spinner.add_node(kernel)
                threading.Thread(target=spinner.spin, daemon=True).start()

            late = threading.Timer(1.0, start_kernel)
            late.start()
        _relatch(cli, 5.0 if kernel_up else 1.0, "test")
        if late is not None:
            late.join()
        heard = got if kernel_up and not hung else heard_by_hal
        deadline = time.monotonic() + 2.0
        while not heard and time.monotonic() < deadline:
            rclpy.spin_once(hal, timeout_sec=0.05)
        assert heard, "/openral/estop arrived"
        said = capsys.readouterr().err
        assert ("the robot stays stopped" in said) is (kernel_up and not hung)
        assert ("NOT confirmed, press the independent E-STOP" in said) is (hung or not kernel_up)
        assert ("is subscribed but did not report the stop" in said) is hung
    finally:
        spinner.shutdown()
        for node in (cli, hal, kernel):
            if node is not None:
                node.destroy_node()


@pytest.mark.parametrize("again", [False, True], ids=["once", "twice"])
@pytest.mark.parametrize("signum", [signal.SIGINT, signal.SIGTERM, signal.SIGHUP])
def test_an_interrupted_start_still_stops_the_robot_again(
    ros_init: None, signum: signal.Signals, again: bool
) -> None:
    """Ctrl+C while the kernel has not answered: rclpy's own handler shuts the command's
    context down, yet the stop must go out, and a second Ctrl+C while it does must not end it.
    The real command, over the real topics."""
    rclpy = pytest.importorskip("rclpy")
    from openral_msgs.msg import SafetyStatus
    from openral_msgs.srv import JogSession
    from rclpy.executors import MultiThreadedExecutor
    from rclpy.qos import QoSDurabilityPolicy, QoSProfile
    from std_msgs.msg import Empty

    kernel = rclpy.create_node("openral_safety_kernel")
    opener = rclpy.create_node("jog_test_opener")
    asked, done = threading.Event(), threading.Event()
    got: list[Empty] = []
    status_pub = kernel.create_publisher(
        SafetyStatus,
        "/openral/safety_status",
        QoSProfile(depth=1, durability=QoSDurabilityPolicy.TRANSIENT_LOCAL),
    )

    def report() -> None:
        status_pub.publish(SafetyStatus(latched=bool(got), stop_epoch=100 + len(got)))

    def on_stop(msg: Empty) -> None:
        got.append(msg)
        if again and len(got) == 1:  # before the kernel's answer: the command is still at it
            command.send_signal(signum)
            time.sleep(0.5)
        report()

    def never_answers(_req: object, response: object) -> object:
        asked.set()
        done.wait(30)
        return response

    kernel.create_subscription(Empty, "/openral/estop", on_stop, 10)
    opener.create_service(JogSession, "/openral/jog_start", never_answers)
    report()
    executor = MultiThreadedExecutor(num_threads=3)
    executor.add_node(kernel)
    executor.add_node(opener)
    threading.Thread(target=executor.spin, daemon=True).start()
    command = subprocess.Popen(
        [
            sys.executable, "-c", "from openral_cli.main import app; app()",
            "jog", "start", "--wait-s", "20",
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True,
    )  # fmt: skip
    try:
        assert asked.wait(30), "the start reached the kernel"
        command.send_signal(signum)
        _, said = command.communicate(timeout=15)  # less than --wait-s: at the signal, not after
        assert got, said
        assert "the robot stays stopped" in said
        assert command.returncode != 0
    finally:
        done.set()
        if command.poll() is None:
            command.kill()
            command.wait()
        executor.shutdown()
        kernel.destroy_node()
        opener.destroy_node()


def test_no_ros_context_closes_while_a_stop_goes_out() -> None:
    """rclpy closes the contexts from a thread of its own, after the ``KeyboardInterrupt``: what
    a stop reads as usable must stay so. Real signals, in a process of its own."""
    pytest.importorskip("rclpy")
    code = """
import os, signal, time, rclpy
from openral_core.ros_signals import stop_through_signals
def stop():
    usable = context.ok()
    os.kill(os.getpid(), signal.SIGINT)
    os.kill(os.getpid(), signal.SIGTERM)
    time.sleep(0.1)
    assert context.ok() is usable, "the context closed in the middle of the stop"
    stops.append(1)
stops = []
for _ in range(20):
    rclpy.init(); context = rclpy.get_default_context()
    try:
        os.kill(os.getpid(), signal.SIGINT); time.sleep(5)
    except KeyboardInterrupt:
        stop_through_signals(stop)
    assert signal.getsignal(signal.SIGINT) is signal.default_int_handler
    rclpy.try_shutdown()
assert len(stops) == 20
"""
    done = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=60, check=False
    )
    assert done.returncode == 0, done.stderr


def test_no_signal_kills_a_process_on_its_way_to_the_stop() -> None:
    """rclpy's removal of its handlers sets the default, which kills, for a moment, also when
    it has none. The HAL runs without them. Real signals, from another process."""
    pytest.importorskip("rclpy")
    code = """
import os, signal, subprocess, sys, time, rclpy
from openral_core.ros_signals import stop_through_signals
from rclpy.signals import SignalHandlerOptions
heard = []
signal.signal(signal.SIGINT, lambda *_: heard.append(1))
rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
send = "import os, sys; me = int(sys.argv[1])\\nwhile os.getppid() == me: os.kill(me, 2)"
sender = subprocess.Popen([sys.executable, "-c", send, str(os.getpid())])
while not heard:
    signal.pause()  # the sender is running
heard.clear()
asked, stops = 0, []
until = time.monotonic() + 45  # a busy computer gives the sender little time
while asked < 20000 or (len(heard) <= 100 and time.monotonic() < until):
    asked += 1
    stop_through_signals(lambda: stops.append(1))
sender.kill(); sender.wait()
rclpy.try_shutdown()
assert len(stops) == asked
assert len(heard) > 100, f"only {len(heard)} signals between the stops"
"""
    done = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=60, check=False
    )
    assert done.returncode == 0, (done.returncode, done.stderr)


def test_signals_of_one_burst_interrupt_once_and_the_next_burst_again() -> None:
    """A second Ctrl+C right behind the first must not land on the way to the stop, one a second
    later must still end the command, and rclpy must give the handlers back, not the default
    SIGTERM that kills. Real signals, in a process of its own."""
    pytest.importorskip("rclpy")
    code = """
import os, signal, time, rclpy
from openral_core.ros_signals import SIGNAL_BURST_S, one_interrupt_per_burst
from rclpy.signals import uninstall_signal_handlers
ALL = (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)
def interrupted(*signals):
    count = 0
    for signum in signals:
        try:
            os.kill(os.getpid(), signum); time.sleep(0.01)
        except KeyboardInterrupt:
            count += 1
    return count
signal.signal(signal.SIGHUP, signal.SIG_IGN)
with one_interrupt_per_burst():
    assert interrupted(signal.SIGHUP) == 0, "nohup"
signal.signal(signal.SIGHUP, signal.SIG_DFL)
before = [signal.getsignal(s) for s in ALL]
with one_interrupt_per_burst() as as_before:
    rclpy.init()
    assert interrupted(*ALL, *ALL) == 1
    uninstall_signal_handlers()
    assert interrupted(*ALL) == 0
    time.sleep(SIGNAL_BURST_S)
    assert interrupted(signal.SIGTERM, signal.SIGINT) == 1
    as_before()
    assert [signal.getsignal(s) for s in ALL] == before
    assert interrupted(signal.SIGINT) == 1
    rclpy.try_shutdown()
assert [signal.getsignal(s) for s in ALL] == before
"""
    done = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=60, check=False
    )
    assert done.returncode == 0, done.stderr


def test_a_failed_relatch_never_replaces_the_original_error(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """#877 review: stopping again while an error unwinds reports its own failure (press the
    independent E-STOP) and leaves the original error to propagate."""
    pytest.importorskip("rclpy")
    from openral_cli.jog import _relatch_keeping_error

    tried: list[bool] = []
    # No ROS node: the stop cannot be sent.
    _relatch_keeping_error(object(), 0.1, "test", lambda _used: tried.append(True))
    assert tried == [True]
    assert "press the independent E-STOP" in capsys.readouterr().err


def test_a_signal_right_after_the_stop_does_not_cause_a_second_one(
    ros_init: None, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Ctrl+C with the request out, and once more when the stop has just gone out: the stop, 3 s
    here since no kernel runs, must not start over. A real node; the interrupts come on cue."""
    rclpy = pytest.importorskip("rclpy")
    pytest.importorskip("openral_msgs.msg")
    from openral_cli import jog

    def interrupted_call(*_: object, progress: set[str]) -> None:
        progress.add("dispatched")
        raise KeyboardInterrupt

    stop_again = jog._relatch_keeping_error

    def interrupted_after_it(
        node: object, wait_s: float, cmd: str, on_done: Callable[[object], None]
    ) -> None:
        stop_again(node, wait_s, cmd, on_done)
        raise KeyboardInterrupt

    monkeypatch.setattr(jog, "_node", lambda *_: rclpy.create_node("openral_cli_jog"))
    monkeypatch.setattr(jog, "announce_operator_action", lambda *_, **__: None)
    monkeypatch.setattr(jog, "_session_call", interrupted_call)
    monkeypatch.setattr(jog, "_relatch_keeping_error", interrupted_after_it)
    monkeypatch.setattr(rclpy, "try_shutdown", lambda: None)  # the context is this module's
    before = signal.getsignal(signal.SIGINT)
    try:
        with pytest.raises(KeyboardInterrupt):
            jog.jog_start_command(operator="test", robot=None, wait_s=0.1)
    finally:
        signal.signal(signal.SIGINT, before)
    assert capsys.readouterr().err.count("Ctrl+C is ignored until then") == 1


def test_a_start_stops_again_only_if_it_may_have_opened_a_session() -> None:
    """#877 review: no stop before the request went out (discovery timed out or was
    interrupted) nor after the kernel refused it (Ctrl+C during the refusal message)."""
    pytest.importorskip("rclpy")
    from openral_cli.jog import _start_may_have_opened

    assert not _start_may_have_opened(set())
    assert not _start_may_have_opened({"dispatched", "refused"})
    assert not _start_may_have_opened({"dispatched", "printed"})
    assert not _start_may_have_opened({"dispatched", "stopped"})
    assert _start_may_have_opened({"dispatched"})


def test_the_dashboard_opens_and_ends_a_jog_on_its_own_node(ros_init: None) -> None:
    """#847: jog start / Done go through the dashboard's persistent node (a fresh
    ``ros2 service call`` waited 5-10 s on discovery), and the session id stays server-side.
    A node serving the kernel's JogSession over DDS stands in for the kernel."""
    import asyncio

    rclpy = pytest.importorskip("rclpy")
    from openral_msgs.srv import JogSession
    from openral_observability.dashboard.app import _jog_service_response
    from openral_observability.dashboard.estop_publisher import EstopPublisher
    from rclpy.executors import SingleThreadedExecutor

    calls: list[tuple[str, str]] = []

    def serve(name: str, new_id: str) -> object:
        def handle(req: Any, res: Any) -> Any:
            calls.append((name, req.session_id))
            res.success, res.message, res.session_id = True, f"{name} ok", new_id
            return res

        return handle

    kernel = rclpy.create_node("jog_test_kernel_services")
    kernel.create_service(JogSession, "/openral/jog_start", serve("start", "ab" * 16))
    kernel.create_service(JogSession, "/openral/jog_stop", serve("stop", ""))
    executor = SingleThreadedExecutor()
    executor.add_node(kernel)
    estop = EstopPublisher()
    try:
        assert estop.jog_session("/openral/not_a_jog_service", "", 1.0) is None
        deadline = time.monotonic() + 5.0
        while not all(c.service_is_ready() for c in estop._jog_clients.values()):
            executor.spin_once(timeout_sec=0.05)
            assert time.monotonic() < deadline, "the dashboard never discovered the service"

        async def call(service: str, sid: str) -> Any:
            task = asyncio.create_task(_jog_service_response(service, estop, session_id=sid))
            while not task.done():
                executor.spin_once(timeout_sec=0.01)
                await asyncio.sleep(0)
            return task.result()

        calls.clear()
        started = time.monotonic()
        resp, new_id = asyncio.run(call("/openral/jog_start", ""))
        assert resp.status_code == 200 and new_id == "ab" * 16
        assert "ab" * 16 not in resp.body.decode(), "the id never reaches the browser"
        resp, _ = asyncio.run(call("/openral/jog_stop", new_id))
        assert resp.status_code == 200
        assert calls == [("start", ""), ("stop", "ab" * 16)]
        assert time.monotonic() - started < 2.0
    finally:
        estop.close()
        executor.shutdown()
        kernel.destroy_node()
