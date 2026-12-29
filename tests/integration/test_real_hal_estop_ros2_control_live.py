# SPDX-License-Identifier: Apache-2.0
"""`/openral/estop` must stop a real `ros2_control` controller — proven for every such HAL.

Issue #295: the lifecycle e-stop used to end at `RosControlHAL.estop()` flipping a flag. The
controller that already held a trajectory was never told anything, so for every ros2_control
robot the *physical* stop was unproven. This file runs each adapter's **production lifecycle
node** (`ManifestHALLifecycleNode`, `hal_mode:=real`, the robot's own `robot.yaml`) against
the real stack with only the motors left out — real `controller_manager`, a real
`JointTrajectoryController` per controller the HAL commands, a real `joint_state_broadcaster`,
`mock_components/GenericSystem` as the hardware — and asserts the issue's five points:

1. the downstream stop is emitted **and acknowledged**: `controller_manager` reports the
   HAL's controllers `inactive` after `/openral/estop`, and the HAL's `DownstreamStopReport`
   says `stopped`;
2. the active trajectory cannot continue receiving commands: a `/openral/safe_action` chunk
   published after the stop does not move the (echoing) hardware;
3. `/openral/estop_cleared` follows the declared recovery policy;
4. `RESTART_REQUIRED` adapters (UR5e, UR10e, Franka, Sawyer) stay latched, controllers stay
   inactive, and a later chunk still moves nothing;
5. the `RESETTABLE` adapter (OpenArm) resumes only after `reset_estop` re-activated all four
   controllers — confirmed by the manager — and then a chunk moves the arm again.

The UR vendor stop (`/dashboard_client/stop`) is served by `tests/integration/fakes/
fake_ur_dashboard.py`, a double at the vendor-process boundary CLAUDE.md §1.11 allows; the
Sawyer super-stop is observed on `/robot/set_super_stop` by a real subscriber. What this
cannot prove is the pendant program / FCI reflex / intera state actually stopping — that is
the attended HIL tier (`tests/hil/test_{ur5e,ur10e,franka_panda,sawyer}.py`).

Gates: `ros2` CLI + `rclpy` + ros2_control packages + `openral_msgs` (the node's
`/openral/safe_action` subscriber is the real IDL). Missing any → skips cleanly.
"""

from __future__ import annotations

import importlib.util
import os
import re
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager, suppress
from pathlib import Path
from typing import Any

import pytest
import yaml

from tests.integration._ros2_control_stack import (
    bring_up,
    unavailable,
    write_controller_config,
    write_generic_system_urdf,
)
from tests.sim.safety._kernel_subprocess import isolated_domain_id

# Confine this graph to its own DDS domain before any rclpy import — the stack's children
# inherit it, and the point is to stay off any real robot's domain. `setdefault` keeps an
# operator's own export authoritative.
os.environ.setdefault("ROS_DOMAIN_ID", str(isolated_domain_id()))

_REPO_ROOT = Path(__file__).resolve().parents[2]

_SKIP_REASON = unavailable() or (
    "openral_msgs not importable — colcon-build the workspace"
    if importlib.util.find_spec("openral_msgs") is None
    else None
)
pytestmark = pytest.mark.skipif(_SKIP_REASON is not None, reason=str(_SKIP_REASON))

_STOP_TIMEOUT_S = 10.0

# `build_hal(mode="real")` refuses these, so no lifecycle node can drive one; their stop is
# covered on the adapters themselves in `tests/unit/test_hal_protocol_conformance.py`.
_SIM_ONLY = ("franka_panda", "sawyer")


def _real_hal(robot: str) -> Any:
    """Build the manifest's real HAL off-robot, just to read its wiring."""
    from openral_core import RobotDescription
    from openral_hal.resolver import build_hal

    desc = RobotDescription.from_yaml(str(_REPO_ROOT / "robots" / robot / "robot.yaml"))
    return build_hal(desc, mode="real", transport={"require_can_links": False})


def _ros2_control_adapters() -> list[str]:
    """Every ros2_control `hal.real` adapter, by manifest directory — derived, never hand-kept.

    Same discovery as `tests/unit/test_real_hal_estop_fleet_conformance.py`: each
    `robots/*/robot.yaml` with `hal.real` set is built through the production `build_hal`
    seam, and the ones the lifecycle node would drive over ros2_control (`RosControlDrivable`)
    are the ones this file must prove. A new ros2_control robot lands here by existing.

    A ``ComposedHAL`` is not one of them: it is driven by whole-robot or slot-group chunks
    across non-ros2_control parts (a twist-only base, a held lift), not the flat
    ros2_control-order chunk this file publishes. Its ros2_control parts are covered on
    their own (openamrobot_v2's arm part is ``OpenArmRealHAL``, the ``openarm`` case here),
    and its merged stop by ``tests/sim/test_openamrobot_v2_lift_ros2_control.py`` against a
    real ``controller_manager``.

    Nor is ``UnitreeHgRealHAL`` (g1, h2): it streams to NVIDIA's S0 chain, not to
    trajectory controllers, and its stop swaps that chain for ``freeze_controller``
    instead of leaving everything inactive.
    ``tests/integration/test_unitree_real_hal_ros2_control_live.py`` proves that stop on
    the real chain, which needs isaac_ros_deploy built.
    """
    from openral_core import RobotDescription
    from openral_hal.composed import ComposedHAL
    from openral_hal.ros_control_transport import RosControlDrivable
    from openral_hal.unitree_real import UnitreeHgRealHAL

    out: list[str] = []
    for path in sorted(_REPO_ROOT.glob("robots/*/robot.yaml")):
        if not RobotDescription.from_yaml(str(path)).hal.real or path.parent.name in _SIM_ONLY:
            continue
        hal = _real_hal(path.parent.name)
        if isinstance(hal, RosControlDrivable) and not isinstance(
            hal, ComposedHAL | UnitreeHgRealHAL
        ):
            out.append(path.parent.name)
    return out


_ADAPTERS = _ros2_control_adapters()


def _controller_joints(hal: Any) -> dict[str, list[str]]:
    """Which ros2_control joints each of the HAL's controllers commands."""
    names = hal.controller_names()
    joints = hal.ros2_control_joint_names()
    if len(names) == 1:
        return {names[0]: list(joints)}
    # The bimanual OpenArm splits its 16 joints 7/1/7/1 across four controllers; the HAL
    # publishes each slice under its own topic, so the split is read off its groups.
    groups = hal._command_groups
    return {topic.strip("/").split("/")[0]: list(jn) for topic, _, jn in groups}


def _manifest_for(robot: str, tmp: Path) -> Path:
    """The robot's own manifest, with off-robot construction defaults where needed."""
    src = _REPO_ROOT / "robots" / robot / "robot.yaml"
    if robot != "openarm":
        return src
    # OpenArm's real HAL refuses to connect unless both CAN links are up (a preflight, not a
    # transport). There are no CAN buses here, so the manifest copy declares the preflight
    # off; everything else — controllers, joint names, recovery policy — is untouched.
    data = yaml.safe_load(src.read_text())
    data.setdefault("hal", {}).setdefault("parameters", {}).setdefault("defaults", {})[
        "require_can_links"
    ] = False
    dst = tmp / "robot.yaml"
    dst.write_text(yaml.safe_dump(data, sort_keys=False))
    return dst


@pytest.fixture(params=_ADAPTERS)
def adapter(request: pytest.FixtureRequest, tmp_path: Path) -> Iterator[dict[str, Any]]:
    """Bring up the real stack shaped like `request.param`'s controllers, then the node."""
    robot = str(request.param)
    hal = _real_hal(robot)
    controllers = _controller_joints(hal)
    urdf = write_generic_system_urdf(
        tmp_path / f"{robot}.urdf", name=robot, joints=hal.ros2_control_joint_names()
    )
    config = write_controller_config(tmp_path / "controllers.yaml", controllers)
    with bring_up(tmp_path, urdf=urdf, config=config, controllers=list(controllers)):
        yield {
            "robot": robot,
            "controllers": list(controllers),
            "joints": hal.ros2_control_joint_names(),
            "recovery": hal.estop_recovery,
            "vendor_services": hal.vendor_stop_services(),
            "vendor_topics": hal.vendor_stop_topics(),
            "manifest": _manifest_for(robot, tmp_path),
        }


class _Harness:
    """The production node plus the observer / publisher side, on one spinning executor."""

    def __init__(self, robot: str, manifest: Path) -> None:
        """Build the production node, the observer node and their shared executor."""
        import rclpy
        from controller_manager_msgs.srv import ListControllers
        from openral_hal.lifecycle import ManifestHALLifecycleNode
        from openral_msgs.msg import ActionChunk
        from rclpy.executors import SingleThreadedExecutor
        from rclpy.parameter import Parameter
        from rclpy.qos import QoSDurabilityPolicy, QoSProfile, QoSReliabilityPolicy
        from sensor_msgs.msg import JointState as RosJointState
        from std_msgs.msg import Empty

        rclpy.init()
        self.node: Any = ManifestHALLifecycleNode(
            f"openral_hal_{robot}_estop_live",
            parameter_overrides=[
                Parameter("robot_yaml", value=str(manifest)),
                Parameter("hal_mode", value="real"),
                Parameter("publish_rate_hz", value=30.0),
                Parameter("viewer_enabled", value=False),
            ],
        )
        self.helper: Any = rclpy.create_node(f"openral_hal_{robot}_estop_observer")
        self.joint_states: list[Any] = []
        self.super_stops = 0
        state_qos = QoSProfile(
            reliability=QoSReliabilityPolicy.BEST_EFFORT,
            durability=QoSDurabilityPolicy.VOLATILE,
            depth=10,
        )
        safety_qos = QoSProfile(
            reliability=QoSReliabilityPolicy.RELIABLE,
            durability=QoSDurabilityPolicy.VOLATILE,
            depth=10,
        )
        chunk_qos = QoSProfile(
            reliability=QoSReliabilityPolicy.RELIABLE,
            durability=QoSDurabilityPolicy.VOLATILE,
            depth=50,
        )
        self.helper.create_subscription(
            RosJointState, "/joint_states", self.joint_states.append, state_qos
        )
        self.helper.create_subscription(
            Empty, "/robot/set_super_stop", lambda _m: self._count_super_stop(), safety_qos
        )
        self._estop_pub = self.helper.create_publisher(Empty, "/openral/estop", safety_qos)
        from openral_msgs.msg import EstopCleared

        self._cleared_pub = self.helper.create_publisher(
            EstopCleared, "/openral/estop_cleared", safety_qos
        )
        self._cleared = EstopCleared
        self._chunk_pub = self.helper.create_publisher(
            ActionChunk, "/openral/safe_action", chunk_qos
        )
        self._list = self.helper.create_client(
            ListControllers, "/controller_manager/list_controllers"
        )
        self._empty = Empty
        self._chunk = ActionChunk
        self._list_type = ListControllers
        self._rclpy = rclpy

        self.executor = SingleThreadedExecutor()
        self.executor.add_node(self.node)
        self.executor.add_node(self.helper)
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._spin, daemon=True)

    def _count_super_stop(self) -> None:
        """Count one intera super-stop publish."""
        self.super_stops += 1

    def _spin(self) -> None:
        """Executor loop for both nodes until ``close``."""
        while not self._stop.is_set():
            self.executor.spin_once(timeout_sec=0.05)

    def start(self) -> None:
        """Start spinning, then configure + activate the production node."""
        self._thread.start()
        assert str(self.node.trigger_configure()).endswith("SUCCESS"), "configure failed"
        assert str(self.node.trigger_activate()).endswith("SUCCESS"), "activate failed"

    def close(self) -> None:
        """Deactivate + cleanup the node, stop spinning, tear rclpy down."""
        with suppress(Exception):
            self.node.trigger_deactivate()
            self.node.trigger_cleanup()
        self._stop.set()
        self._thread.join(timeout=5.0)
        with suppress(Exception):
            self.executor.shutdown()
        self.helper.destroy_node()
        self.node.destroy_node()
        self._rclpy.shutdown()

    # ── stimuli ────────────────────────────────────────────────────────────

    def publish_chunk(self, targets: list[float]) -> None:
        """Publish one ``ActionChunk`` with ``targets`` on ``/openral/safe_action``."""
        chunk = self._chunk()
        chunk.n_dof = len(targets)
        chunk.horizon = 1
        chunk.flat = [float(v) for v in targets]
        chunk.rskill_id = "openral/test-estop-live"
        self._chunk_pub.publish(chunk)

    def estop(self) -> None:
        """Publish ``/openral/estop``, once the HAL listens to it."""
        assert self.wait(lambda: self._estop_pub.get_subscription_count() > 0, 10.0)
        self._estop_pub.publish(self._empty())

    def estop_cleared(self) -> None:
        """Publish the kernel's release, covering every stop the HAL holds (ADR-0140)."""
        self._cleared_pub.publish(self._cleared(stop_epoch=self.node._stop_gate.floor))

    # ── observations ───────────────────────────────────────────────────────

    def positions(self, joints: list[str]) -> dict[str, float] | None:
        """Latest ``/joint_states`` positions for ``joints``; ``None`` before the first message."""
        if not self.joint_states:
            return None
        msg = self.joint_states[-1]
        by_name = dict(zip(msg.name, msg.position, strict=False))
        return {j: float(by_name[j]) for j in joints if j in by_name}

    def controller_states(self) -> dict[str, str]:
        """Ask the manager directly, from the observer side, not through the HAL."""
        assert self._list.wait_for_service(timeout_sec=5.0), "list_controllers unavailable"
        future = self._list.call_async(self._list_type.Request())
        deadline = time.monotonic() + 5.0
        while not future.done() and time.monotonic() < deadline:
            time.sleep(0.05)
        assert future.done(), "list_controllers did not answer"
        return {str(c.name): str(c.state) for c in future.result().controller}

    def wait(self, predicate: Callable[[], bool], timeout_s: float) -> bool:
        """Poll ``predicate`` until true or ``timeout_s`` elapses."""
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            if predicate():
                return True
            time.sleep(0.05)
        return predicate()


def _reached(h: _Harness, joints: list[str], target: list[float]) -> bool:
    """True once every joint reads within 1e-3 rad of ``target``."""
    got = h.positions(joints)
    if got is None or len(got) != len(joints):
        return False
    return max(abs(got[j] - t) for j, t in zip(joints, target, strict=True)) < 1e-3


def _hal_report(h: _Harness) -> Any:
    """The node's HAL's ``last_stop_report`` (the evidence under test)."""
    hal = h.node._hal
    return hal.last_stop_report


def test_estop_reaches_and_stops_the_downstream_controller(
    adapter: dict[str, Any], tmp_path: Path
) -> None:
    """Points 1-5 of issue #295's reproduction, on the adapter's production node."""
    from openral_hal.protocol import EStopRecovery

    from tests.integration.fakes.fake_ur_dashboard import FakeURDashboard

    joints: list[str] = adapter["joints"]
    controllers: list[str] = adapter["controllers"]
    h = _Harness(adapter["robot"], adapter["manifest"])
    # Own node + executor thread, like the separate driver process it stands in for: the
    # e-stop callback blocks the harness executor while waiting for this Trigger.
    dashboard = (
        FakeURDashboard() if "/dashboard_client/stop" in adapter["vendor_services"] else None
    )
    try:
        h.start()
        # The real transport reads the broadcaster; the node must see fresh state before
        # any command is meaningful.
        assert h.wait(
            lambda: (got := h.positions(joints)) is not None and len(got) == len(joints),
            15.0,
        ), f"joint_state_broadcaster never reported all of {joints}"
        for name in controllers:
            assert h.controller_states().get(name) == "active", h.controller_states()

        # A nontrivial trajectory, and proof it is being executed: the mock echoes commands
        # into state, so the controller reaching the target means it accepted the chunk.
        moving = [0.25 + 0.03 * i for i in range(len(joints))]

        def arrives() -> bool:
            # A rSkill sends chunk after chunk; the HAL's first can find no controller connected
            # yet (Fast DDS: its publisher had no subscriber), and is then lost.
            h.publish_chunk(moving)
            return h.wait(lambda: _reached(h, joints, moving), 2.0)

        assert any(arrives() for _ in range(5)), (
            f"the chunk never reached the controller: {h.positions(joints)}"
        )

        # ── 1. stop emitted and acknowledged ─────────────────────────────────
        h.estop()
        assert h.wait(lambda: h.node._estopped, 5.0), "node never latched /openral/estop"
        assert h.wait(lambda: _hal_report(h) is not None, _STOP_TIMEOUT_S), (
            "the HAL produced no DownstreamStopReport"
        )
        report = _hal_report(h)
        assert report.stopped, f"downstream stop NOT acknowledged: {report}"
        assert set(report.controllers) == set(controllers)
        states = h.controller_states()
        for name in controllers:
            assert states.get(name) == "inactive", f"{name}: {states}"
        if dashboard is not None:
            assert dashboard.stop_calls == 1, "UR dashboard stop was not called"
            assert not dashboard.program_running
            assert report.vendor_stop == "/dashboard_client/stop"
        if "/robot/set_super_stop" in adapter["vendor_topics"]:
            assert h.wait(lambda: h.super_stops >= 1, 5.0), "super stop never published"
            assert report.vendor_stop == "/robot/set_super_stop"
        # The diagnostics heartbeat carries the acknowledgement too.
        _level, message, fields = h.node._heartbeat_status(adapter["robot"])
        assert message == "estop latched" and fields["downstream_stop"] == "acknowledged"

        # ── 2. the trajectory cannot continue receiving commands ─────────────
        held = h.positions(joints)
        assert held is not None
        after_stop = [v - 0.2 for v in moving]
        h.publish_chunk(after_stop)
        time.sleep(1.5)
        now = h.positions(joints)
        assert now == held, f"joints moved after the stop: {held} -> {now}"
        assert not _reached(h, joints, after_stop)

        # ── 3-5. recovery follows the declared policy ────────────────────────
        h.estop_cleared()
        if adapter["recovery"] is EStopRecovery.RESTART_REQUIRED:
            time.sleep(1.0)
            assert h.node._estopped, "RESTART_REQUIRED node cleared its latch in process"
            states = h.controller_states()
            for name in controllers:
                assert states.get(name) == "inactive", f"{name} re-activated: {states}"
            h.publish_chunk(after_stop)
            time.sleep(1.0)
            assert h.positions(joints) == held, "a latched node let a chunk through"
        else:
            assert adapter["recovery"] is EStopRecovery.RESETTABLE
            assert h.wait(lambda: not h.node._estopped, _STOP_TIMEOUT_S), (
                "RESETTABLE node did not clear after reset_estop"
            )
            assert _hal_report(h) is None, "the stop report outlived the reset"
            states = h.controller_states()
            for name in controllers:
                assert states.get(name) == "active", f"{name} not re-activated: {states}"
            resumed = [v + 0.1 for v in moving]
            h.publish_chunk(resumed)
            assert h.wait(lambda: _reached(h, joints, resumed), 10.0), (
                f"after reset the chunk never reached the controller: {h.positions(joints)}"
            )
    finally:
        if dashboard is not None:
            dashboard.close()
        h.close()


def test_a_refused_vendor_stop_is_reported_unacknowledged_and_still_latches(
    tmp_path: Path,
) -> None:
    """UR only: the controller is still deactivated, but the report says the stop failed."""
    from tests.integration.fakes.fake_ur_dashboard import FakeURDashboard

    hal = _real_hal("ur5e")
    controllers = _controller_joints(hal)
    urdf = write_generic_system_urdf(
        tmp_path / "ur5e.urdf", name="ur5e", joints=hal.ros2_control_joint_names()
    )
    config = write_controller_config(tmp_path / "controllers.yaml", controllers)
    with bring_up(tmp_path, urdf=urdf, config=config, controllers=list(controllers)):
        h = _Harness("ur5e_refused", _manifest_for("ur5e", tmp_path))
        dashboard = FakeURDashboard(refuse=True, name="fake_ur_dashboard_refusing")
        try:
            h.start()
            joints = hal.ros2_control_joint_names()
            assert h.wait(lambda: h.positions(joints) is not None, 15.0)
            h.estop()
            assert h.wait(lambda: _hal_report(h) is not None, _STOP_TIMEOUT_S)
            report = _hal_report(h)
            assert not report.stopped
            assert "not connected" in report.detail
            assert dashboard.stop_calls == 1
            assert h.controller_states().get("scaled_joint_trajectory_controller") == "inactive"
            assert h.node._estopped
            _level, message, fields = h.node._heartbeat_status("ur5e")
            assert message == "estop latched"
            assert fields["downstream_stop"] == "unacknowledged"
        finally:
            dashboard.close()
            h.close()


@pytest.mark.parametrize("arrives_as", [KeyboardInterrupt, RuntimeError])
def test_a_signal_during_the_estop_still_stops_the_controllers(
    tmp_path: Path, arrives_as: type[BaseException]
) -> None:
    """Ctrl+C or SIGTERM broke off the wait for the controllers, and ``disconnect`` stops none.

    ``one_interrupt_per_burst`` raises ``KeyboardInterrupt``. In the middle of a take, rclpy turns
    it into a ``RuntimeError``, which the HAL reports as a stop that was not acknowledged.
    """
    hal = _real_hal("ur5e")
    controllers = _controller_joints(hal)
    urdf = write_generic_system_urdf(
        tmp_path / "ur5e.urdf", name="ur5e", joints=hal.ros2_control_joint_names()
    )
    config = write_controller_config(tmp_path / "controllers.yaml", controllers)
    with bring_up(tmp_path, urdf=urdf, config=config, controllers=list(controllers)):
        h = _Harness("ur5e_signal", _manifest_for("ur5e", tmp_path))
        try:
            h.start()
            seam = h.node._hal._stop_seam
            waits = seam.deactivate_controllers

            def interrupted(*_args: Any, **_kwargs: Any) -> Any:
                seam.deactivate_controllers = waits
                raise arrives_as

            seam.deactivate_controllers = interrupted
            with suppress(KeyboardInterrupt):
                h.node._on_estop(h._empty())
            assert all(h.controller_states().get(name) == "active" for name in controllers)
            h.node.shutdown_hal()
            states = h.controller_states()
            assert all(states.get(name) == "inactive" for name in controllers), states
        finally:
            h.close()


# It says when it looks for a service and when a request has gone out: a signal must come after.
_HAL_PROCESS = """
from openral_hal.lifecycle import make_lifecycle_main_from_manifest
from rclpy.client import Client

wait_for_service, call_async = Client.wait_for_service, Client.call_async

def says_it_waits(self, timeout_sec=None):
    print("looks for", self.srv_name, flush=True)
    return wait_for_service(self, timeout_sec)

def says_it_sent(self, request):
    future = call_async(self, request)
    print("request sent to", self.srv_name, flush=True)
    return future

Client.wait_for_service, Client.call_async = says_it_waits, says_it_sent
make_lifecycle_main_from_manifest("openral_hal_estop_exit")()
"""


class _HalProcess:
    """The production HAL node in a process of its own, which gets real signals."""

    def __init__(self, tmp: Path, manifest: Path) -> None:
        import rclpy
        from lifecycle_msgs.msg import Transition
        from lifecycle_msgs.srv import ChangeState

        self._log = tmp / "hal.log"
        params = ["-p", f"robot_yaml:={manifest}", "-p", "hal_mode:=real"]
        with self._log.open("wb") as out:
            self.process = subprocess.Popen(
                [sys.executable, "-c", _HAL_PROCESS, "--ros-args", *params],
                stdout=out,
                stderr=out,
                env={k: v for k, v in os.environ.items() if not k.startswith("OTEL_")},
            )
        self._rclpy = rclpy
        rclpy.init()
        self.node = rclpy.create_node("estop_exit_observer")
        try:
            change = self.node.create_client(ChangeState, "/openral_hal_estop_exit/change_state")
            assert change.wait_for_service(120), self.said()
            for step in (Transition.TRANSITION_CONFIGURE, Transition.TRANSITION_ACTIVATE):
                done = change.call_async(ChangeState.Request(transition=Transition(id=step)))
                rclpy.spin_until_future_complete(self.node, done, timeout_sec=60)
                assert done.done() and done.result().success, self.said()
        except BaseException:
            self.close()
            raise

    def said(self) -> str:
        return self._log.read_text()

    def wait(self, reached: Callable[[], bool], timeout_s: float) -> bool:
        deadline = time.monotonic() + timeout_s
        while not reached() and time.monotonic() < deadline:
            self._rclpy.spin_once(self.node, timeout_sec=0.01)
        return reached()

    def ended(self) -> bool:
        return self.process.poll() is not None

    def estop_cut_off(self, *, once: str = "request sent to") -> float:
        """SIGTERM ``once`` the HAL got that far with the controllers' stop; when it was sent."""
        from std_msgs.msg import Empty

        estop = self.node.create_publisher(Empty, "/openral/estop", 10)
        assert self.wait(lambda: estop.get_subscription_count() > 0, 10)
        estop.publish(Empty())
        reached = re.compile(rf"estop_received.*{once} \S*switch_controller\n", re.DOTALL)
        assert self.wait(lambda: reached.search(self.said()) is not None, 5), self.said()
        self.process.send_signal(signal.SIGTERM)
        return time.monotonic()

    def assert_ended_within_the_limit(self, asked: float) -> None:
        """The last stop gave its verdict in time, and the process was not killed at the limit."""
        verdict = "estop NOT acknowledged downstream — only the local latch"
        assert self.wait(lambda: verdict in self.said(), 5), self.said()
        assert time.monotonic() - asked < 4, self.said()
        # Cyclone itself may take some seconds more to exit, after the HAL's disconnect.
        assert self.wait(self.ended, 20), self.said()
        assert self.process.returncode == 0, self.said()

    def close(self) -> None:
        self.process.kill()
        self.process.wait()
        self.node.destroy_node()
        self._rclpy.try_shutdown()


@contextmanager
def _ur5e_process(tmp_path: Path) -> Iterator[tuple[_HalProcess, subprocess.Popen[bytes], Any]]:
    from tests.integration.fakes.fake_ur_dashboard import FakeURDashboard

    hal = _real_hal("ur5e")
    controllers = _controller_joints(hal)
    urdf = write_generic_system_urdf(
        tmp_path / "ur5e.urdf", name="ur5e", joints=hal.ros2_control_joint_names()
    )
    config = write_controller_config(tmp_path / "controllers.yaml", controllers)
    with bring_up(tmp_path, urdf=urdf, config=config, controllers=list(controllers)) as manager:
        process = _HalProcess(tmp_path, _manifest_for("ur5e", tmp_path))
        dashboard = FakeURDashboard()
        try:
            yield process, manager, dashboard
        finally:
            dashboard.close()
            process.close()
            with suppress(ProcessLookupError):
                os.killpg(manager.pid, signal.SIGCONT)


def test_a_stop_that_took_effect_before_the_signal_is_acknowledged(tmp_path: Path) -> None:
    """The switch was sent already: asked again, STRICT refuses the inactive controllers."""
    with _ur5e_process(tmp_path) as (hal, manager, dashboard):
        os.killpg(manager.pid, signal.SIGSTOP)
        hal.estop_cut_off()
        os.killpg(manager.pid, signal.SIGCONT)
        assert hal.wait(hal.ended, 10), hal.said()
        assert hal.process.returncode == 0, hal.said()
        assert "hardware estop completed" in hal.said(), hal.said()
        assert "scaled_joint_trajectory_controller': 'inactive'" in hal.said(), hal.said()
        assert dashboard.stop_calls == 1


@pytest.mark.parametrize("ended_by", [signal.SIGINT, signal.SIGKILL])
def test_a_controller_manager_that_ended_too_does_not_keep_the_vendor_stop(
    tmp_path: Path, ended_by: signal.Signals
) -> None:
    """The deploy's own Ctrl+C ends both. The HAL waited out its whole exit limit for it.

    Killed, the manager stays in the ROS graph for a while: the HAL's request goes out and is
    never answered, and that wait must not hold the signal back either.
    """
    with _ur5e_process(tmp_path) as (hal, manager, dashboard):
        os.killpg(manager.pid, ended_by)
        manager.wait(20)
        gone = ended_by == signal.SIGINT
        asked = hal.estop_cut_off(once="looks for" if gone else "request sent to")
        assert hal.wait(lambda: dashboard.stop_calls == 1, 1.5), hal.said()
        hal.assert_ended_within_the_limit(asked)


def test_an_arm_whose_controller_manager_is_gone_does_not_keep_the_bases_stop(
    tmp_path: Path,
) -> None:
    """The arm comes first in the manifest; the base's zeros must not wait for it."""
    from geometry_msgs.msg import Twist
    from openral_core.schemas import CONTROL_MODE_TO_UINT8, ControlMode
    from openral_msgs.msg import ActionChunk

    data = yaml.safe_load((_REPO_ROOT / "robots/openamrobot_v2/robot.yaml").read_text())
    arm, base, _lift = data["hal"]["parameters"]["defaults"]["parts"]
    arm["params"]["require_can_links"] = False
    base["params"]["cmd_vel_topic"] = "/exit_platform/twist"
    (tmp_path / "openarm").symlink_to(_REPO_ROOT / "robots/openarm")  # the arm part's manifest
    manifest = tmp_path / "openamrobot_v2/robot.yaml"
    manifest.parent.mkdir()
    manifest.write_text(yaml.safe_dump(data, sort_keys=False))
    hal = _HalProcess(tmp_path, manifest)  # no controller_manager at all
    try:
        heard: list[float] = []
        hal.node.create_subscription(
            Twist, "/exit_platform/twist", lambda m: heard.append(m.linear.x), 10
        )
        drive = hal.node.create_publisher(ActionChunk, "/openral/safe_action", 50)
        chunk = ActionChunk(n_dof=6, horizon=1)
        chunk.control_mode = CONTROL_MODE_TO_UINT8[ControlMode.BODY_TWIST]
        chunk.flat = [0.1, 0.0, 0.0, 0.0, 0.0, 0.0]

        def drives() -> bool:
            drive.publish(chunk)
            hal.wait(lambda: False, 0.05)
            return bool(heard) and heard[-1] == pytest.approx(0.1)

        assert hal.wait(drives, 10), hal.said()
        asked = hal.estop_cut_off(once="looks for")
        before = len(heard)
        assert hal.wait(lambda: heard[before:].count(0.0) >= 5, 1.5), (heard, hal.said())
        hal.assert_ended_within_the_limit(asked)
        assert "stop_not_delivered" not in hal.said()
    finally:
        hal.close()
