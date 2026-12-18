"""#847 operator jog: the deploy switch, the launch's kernel params, and the reasoner's hints.

The kernel rule itself is pinned in
``cpp/openral_safety_kernel/test/test_lifecycle_kernel.cpp`` (the ``*Jog*`` tests); the
dashboard actions in ``python/observability/tests/test_dashboard_actions.py``.
"""

from __future__ import annotations

import importlib.util
import sys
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


@pytest.mark.parametrize("latched", [True, False])
def test_the_cli_release_reads_the_kernel_status_before_broadcasting(
    ros_init: None, latched: bool
) -> None:
    """#847 review: a stop landing between the kernel's answer and the CLI's estop_cleared
    broadcast keeps the HAL latched. The real latched status topic, a real node."""
    rclpy = pytest.importorskip("rclpy")
    msgs = pytest.importorskip("openral_msgs.msg")
    import typer
    from openral_cli.estop import broadcast_estop_cleared
    from rclpy.qos import QoSDurabilityPolicy, QoSProfile, QoSReliabilityPolicy

    kernel = rclpy.create_node("jog_test_kernel_status")
    cli = rclpy.create_node("jog_test_cli")
    try:
        qos = QoSProfile(
            reliability=QoSReliabilityPolicy.RELIABLE,
            durability=QoSDurabilityPolicy.TRANSIENT_LOCAL,
            depth=1,
        )
        pub = kernel.create_publisher(msgs.SafetyStatus, "/openral/safety_status", qos)
        status = msgs.SafetyStatus()
        status.latched = latched
        status.drop_reason = 4 if latched else msgs.SafetyStatus.DROP_JOG_ACTIVE
        pub.publish(status)
        if latched:
            with pytest.raises(typer.Exit) as exc:
                broadcast_estop_cleared(cli, 2.0, "test")
            assert exc.value.exit_code == 1
        else:
            assert broadcast_estop_cleared(cli, 0.5, "test") >= 0
    finally:
        cli.destroy_node()
        kernel.destroy_node()


def test_a_stop_during_the_cli_release_wait_is_not_released(ros_init: None) -> None:
    """#847 review: the kernel latches while the CLI waits for estop_cleared subscribers; the
    CLI re-reads the status and exits 1 without broadcasting. Real nodes, real topics."""
    import threading

    rclpy = pytest.importorskip("rclpy")
    msgs = pytest.importorskip("openral_msgs.msg")
    import typer
    from openral_cli.estop import broadcast_estop_cleared
    from rclpy.qos import QoSDurabilityPolicy, QoSProfile, QoSReliabilityPolicy

    kernel = rclpy.create_node("jog_test_kernel_status_late")
    cli = rclpy.create_node("jog_test_cli_late")
    try:
        qos = QoSProfile(
            reliability=QoSReliabilityPolicy.RELIABLE,
            durability=QoSDurabilityPolicy.TRANSIENT_LOCAL,
            depth=1,
        )
        pub = kernel.create_publisher(msgs.SafetyStatus, "/openral/safety_status", qos)
        clear = msgs.SafetyStatus()
        clear.drop_reason = msgs.SafetyStatus.DROP_JOG_ACTIVE
        pub.publish(clear)
        latched = msgs.SafetyStatus()
        latched.latched = True
        latched.drop_reason = 4
        # No estop_cleared subscriber exists, so the CLI waits the whole discovery window.
        stop = threading.Timer(0.5, pub.publish, args=(latched,))
        stop.start()
        try:
            with pytest.raises(typer.Exit) as exc:
                broadcast_estop_cleared(cli, 3.0, "test")
        finally:
            stop.cancel()
        assert exc.value.exit_code == 1
    finally:
        cli.destroy_node()
        kernel.destroy_node()


def test_a_cli_start_nobody_will_hold_stops_the_robot_again(ros_init: None) -> None:
    """#847 review: a jog start whose id never reaches the operator (no answer in time, or
    the release refused) publishes /openral/estop, so the kernel latches again rather than
    stay unlatched in a session nobody holds. Real nodes, the real topic."""
    import time

    rclpy = pytest.importorskip("rclpy")
    from openral_cli.estop import _ESTOP_TOPIC, _relatch
    from rclpy.qos import QoSDurabilityPolicy, QoSProfile, QoSReliabilityPolicy
    from std_msgs.msg import Empty

    kernel = rclpy.create_node("jog_test_kernel_estop")
    cli = rclpy.create_node("jog_test_cli_relatch")
    got: list[Empty] = []
    try:
        qos = QoSProfile(
            reliability=QoSReliabilityPolicy.RELIABLE,
            durability=QoSDurabilityPolicy.VOLATILE,
            depth=10,
        )
        kernel.create_subscription(Empty, _ESTOP_TOPIC, got.append, qos)
        _relatch(cli, 3.0, "test")
        deadline = time.monotonic() + 2.0
        while not got and time.monotonic() < deadline:
            rclpy.spin_once(kernel, timeout_sec=0.05)
        assert got, "the kernel saw /openral/estop"
    finally:
        cli.destroy_node()
        kernel.destroy_node()


def test_a_failed_relatch_never_replaces_the_original_error(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """#877 review: stopping again while an error unwinds reports its own failure (press the
    independent E-STOP) and leaves the original error to propagate."""
    pytest.importorskip("rclpy")
    from openral_cli.jog import _relatch_keeping_error

    _relatch_keeping_error(object(), 0.1, "test")  # no ROS node: the stop cannot be sent
    assert "press the independent E-STOP" in capsys.readouterr().err


def test_a_start_stops_again_only_if_it_may_have_opened_a_session() -> None:
    """#877 review: no stop before the request went out (discovery timed out or was
    interrupted) nor after the kernel refused it (Ctrl+C during the refusal message)."""
    pytest.importorskip("rclpy")
    from openral_cli.jog import _start_may_have_opened

    assert not _start_may_have_opened(set())
    assert not _start_may_have_opened({"dispatched", "refused"})
    assert _start_may_have_opened({"dispatched"})


def test_the_dashboard_opens_and_ends_a_jog_on_its_own_node(ros_init: None) -> None:
    """#847: jog start / Done go through the dashboard's persistent node (a fresh
    ``ros2 service call`` waited 5-10 s on discovery), and the session id stays server-side.
    A node serving the kernel's JogSession over DDS stands in for the kernel."""
    import asyncio
    import time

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
