"""Lifecycle integration test for the OpenArm HAL node (``packages/openral_hal_node``).

Exercises the real production lifecycle node end-to-end:

* construct → trigger_configure (loads MJCF, builds MjData)
* trigger_activate (timer + /openral/safe_action sub + /openral/estop sub)
* publish a real ``openral_msgs/ActionChunk`` on ``/openral/safe_action``
  and assert the OpenArm twin's joint state advances toward the target
* publish ``std_msgs/Empty`` on ``/openral/estop`` and assert the latch
  blocks subsequent safe_action commands
* trigger_deactivate + trigger_cleanup

Per CLAUDE.md §1.11 / §2: real ``rclpy``, real ``openral_msgs``, real
``OpenArmMujocoHAL`` against the upstream v2 bimanual MJCF. Skipped
when ROS 2 is not sourced or ``mujoco`` is not installed.
"""

from __future__ import annotations

import importlib.util
import os
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager, suppress
from pathlib import Path
from typing import Any

import pytest
from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

_OPENARM_YAML = Path(__file__).resolve().parents[2] / "robots" / "openarm" / "robot.yaml"
_OPENARM_SCENE = Path(__file__).resolve().parents[2] / "scenes" / "deploy" / "openarm_tabletop.yaml"

_ROS2_AVAILABLE = bool(os.environ.get("ROS_DISTRO")) and (
    importlib.util.find_spec("openral_msgs") is not None
)  # custom IDL must be colcon-built, not just ROS sourced (skip cleanly otherwise)

pytestmark = pytest.mark.skipif(
    not _ROS2_AVAILABLE,
    reason="ROS_DISTRO not set — these tests require a sourced ROS 2 installation.",
)

# Gate on mujoco so hosts without the sim group skip cleanly rather
# than crashing on the MJCF load inside on_configure.
pytest.importorskip("mujoco")

# Headless MuJoCo for CI hosts that lack a display server.
os.environ.setdefault("MUJOCO_GL", "egl")


@pytest.fixture
def captured_spans() -> Iterator[InMemorySpanExporter]:
    """Install an in-memory OTel tracer and yield the exporter."""
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    # opentelemetry-api guards against re-setting the global provider once it
    # has been set; bypass that for the test by zeroing the set-once flag.
    trace._TRACER_PROVIDER_SET_ONCE._done = False
    trace._TRACER_PROVIDER = None
    trace.set_tracer_provider(provider)
    yield exporter
    exporter.clear()


@contextmanager
def _lifecycle_harness() -> Iterator[tuple[Any, Any, dict[str, list[Any]]]]:
    """Bring up the generic manifest node for openarm + a helper observer."""
    import rclpy
    from openral_core import DeployScene
    from openral_hal.lifecycle import ManifestHALLifecycleNode
    from rclpy.lifecycle import TransitionCallbackReturn
    from rclpy.qos import QoSDurabilityPolicy, QoSProfile, QoSReliabilityPolicy
    from sensor_msgs.msg import JointState as RosJointState

    rclpy.init()

    # issue #191 Phase 3b — openarm runs on the generic node now. Scene
    # composition + HAL kwargs (gravity_enabled=False, settle_steps=4 so a single
    # safe_action moves qpos visibly) come from the manifest; cameras render via
    # SimSensorBridge + OpenArmMujocoHAL.read_images. viewer off (headless).
    composition = DeployScene.from_yaml(str(_OPENARM_SCENE)).composition
    assert composition is not None
    node = ManifestHALLifecycleNode(
        "openral_hal_openarm",
        parameter_overrides=[
            rclpy.parameter.Parameter("robot_yaml", value=str(_OPENARM_YAML)),
            rclpy.parameter.Parameter("hal_mode", value="sim"),
            rclpy.parameter.Parameter("publish_rate_hz", value=60.0),
            rclpy.parameter.Parameter("viewer_enabled", value=False),
            rclpy.parameter.Parameter(
                "scene_composition_json", value=composition.model_dump_json()
            ),
        ],
    )

    helper = rclpy.create_node("openral_hal_openarm_test_helper")
    observed: dict[str, list[Any]] = {"joint_states": []}
    control_qos = QoSProfile(
        reliability=QoSReliabilityPolicy.RELIABLE,
        durability=QoSDurabilityPolicy.VOLATILE,
        depth=10,
    )
    helper.create_subscription(
        RosJointState,
        "/openral_hal_openarm/joint_states",
        observed["joint_states"].append,
        control_qos,
    )

    # SingleThreadedExecutor mirrors production (`make_lifecycle_main*` → `rclpy.spin(node)`
    # is single-threaded); it also keeps the OpenArm node's offscreen MuJoCo renderer
    # thread-correct: the `mujoco.Renderer` (EGL context) is created on this thread in
    # `on_configure`, and `_spin_for` below runs the camera-render timer on the SAME thread
    # via `spin_once`. A MultiThreadedExecutor would dispatch that callback to a worker
    # thread, and the thread-affine `eglMakeCurrent` would raise EGL_BAD_ACCESS and abort.
    executor = rclpy.executors.SingleThreadedExecutor()
    executor.add_node(node)
    executor.add_node(helper)

    try:
        assert node.trigger_configure() == TransitionCallbackReturn.SUCCESS
        assert node.trigger_activate() == TransitionCallbackReturn.SUCCESS
        yield executor, node, observed
    finally:
        with suppress(Exception):
            node.trigger_deactivate()
            node.trigger_cleanup()
            node.trigger_shutdown()
        executor.shutdown()
        helper.destroy_node()
        node.destroy_node()
        rclpy.shutdown()


def _spin_until(executor: Any, ready: Callable[[], object], timeout_s: float = 60.0) -> bool:
    """Spin ``executor`` until ``ready()`` holds; False when it never did.

    The camera and depth timers share this single-threaded executor, so on a loaded host
    one tick outlasts any short fixed spin. The limit is for something that never comes.
    """
    deadline = time.monotonic() + timeout_s
    while not ready():
        if time.monotonic() > deadline:
            return False
        executor.spin_once(timeout_sec=0.02)
    return True


def test_activate_publishes_sixteen_dof_joint_states() -> None:
    """The HAL's read_state → /joint_states wiring publishes 16-DoF samples after activate."""
    with _lifecycle_harness() as (executor, _node, observed):
        _spin_until(executor, lambda: observed["joint_states"])

    assert observed["joint_states"], "no /joint_states message was published after activate"
    msg = observed["joint_states"][0]
    assert len(msg.name) == 16, f"expected 16 joint names, got {len(msg.name)}"
    assert len(msg.position) == 16, f"expected 16 positions, got {len(msg.position)}"


def test_cameras_publish_rgb_frames() -> None:
    """SimSensorBridge + OpenArmMujocoHAL.read_images publish the manifest cameras.

    Issue #191 Phase 3b: the composed scene's MJCF camera "top" renders the "top" RGB sensor
    (MJCF and sensor names match); frame published on ``/openral/cameras/top/image`` headless
    (EGL on the executor thread).
    """
    import rclpy
    from rclpy.qos import QoSDurabilityPolicy, QoSProfile, QoSReliabilityPolicy
    from sensor_msgs.msg import Image as RosImage

    with _lifecycle_harness() as (executor, _node, _observed):
        sub_node = rclpy.create_node("openarm_camera_test_sub")
        frames: list[Any] = []
        qos = QoSProfile(
            reliability=QoSReliabilityPolicy.RELIABLE,
            durability=QoSDurabilityPolicy.VOLATILE,
            depth=1,
        )
        sub_node.create_subscription(RosImage, "/openral/cameras/top/image", frames.append, qos)
        executor.add_node(sub_node)
        _spin_until(executor, lambda: frames)
        sub_node.destroy_node()

    assert frames, "no frame published on /openral/cameras/top/image"
    img = frames[0]
    assert img.encoding == "rgb8", img.encoding
    # The frame is rendered at the manifest's declared raster (672x376, the ZED-M view).
    from openral_core import RobotDescription

    (top,) = [s for s in RobotDescription.from_yaml(str(_OPENARM_YAML)).sensors if s.name == "top"]
    assert top.intrinsics is not None
    assert (img.width, img.height) == (top.intrinsics.width, top.intrinsics.height)


def test_safe_action_drives_hal_send_action() -> None:
    """An ActionChunk on /openral/safe_action moves the digital twin's joints."""
    import rclpy
    from openral_msgs.msg import ActionChunk
    from rclpy.qos import QoSDurabilityPolicy, QoSProfile, QoSReliabilityPolicy

    with _lifecycle_harness() as (executor, _node, observed):
        assert _spin_until(executor, lambda: observed["joint_states"]), (
            "no baseline /joint_states message"
        )
        baseline = list(observed["joint_states"][-1].position)

        pub_node = rclpy.create_node("openral_hal_openarm_test_publisher")
        executor.add_node(pub_node)
        chunk_qos = QoSProfile(
            reliability=QoSReliabilityPolicy.RELIABLE,
            durability=QoSDurabilityPolicy.VOLATILE,
            depth=1,
        )
        pub = pub_node.create_publisher(ActionChunk, "/openral/safe_action", chunk_qos)
        # VOLATILE: a chunk sent before the HAL's subscription is matched is lost.
        assert _spin_until(executor, lambda: pub.get_subscription_count() >= 1)

        # Drive every joint to baseline + 0.2 rad and let the v2 position
        # actuators converge for a couple of HAL settle steps.
        target = [float(v) + 0.2 for v in baseline]
        chunk = ActionChunk()
        chunk.n_dof = 16
        chunk.horizon = 1
        chunk.flat = target
        chunk.rskill_id = "openral/test-openarm-lifecycle"
        pub.publish(chunk)

        def moved() -> list[float]:
            post = list(observed["joint_states"][-1].position)
            return [abs(p - b) for p, b in zip(post, baseline, strict=True)]

        _spin_until(executor, lambda: max(moved()) > 0.02)
        deltas = moved()
        # The contract under test is "safe_action reaches the HAL and the
        # twin actuates"; per-joint convergence speed depends on each
        # actuator's PD class (DM8009 / DM4340 / DM4310 / fingers) and is
        # not what this test is gating. Assert that at least one big arm
        # joint clearly moved past the noise floor.
        max_delta = max(deltas)
        assert max_delta > 0.02, (
            f"safe_action did not advance the HAL (max joint delta={max_delta:.4f}, "
            f"deltas={deltas})"
        )


def test_publish_joint_state_emits_hal_read_state_span(
    captured_spans: InMemorySpanExporter,
) -> None:
    """Each timer tick emits an OTel ``hal.read_state`` span with joint reality attrs."""
    with _lifecycle_harness() as (executor, _node, _observed):
        _spin_until(
            executor,
            lambda: any(s.name == "hal.read_state" for s in captured_spans.get_finished_spans()),
        )
    spans = [s for s in captured_spans.get_finished_spans() if s.name == "hal.read_state"]
    assert spans, "no hal.read_state span emitted by openral_hal_openarm timer"
    attrs: dict[str, Any] = dict(spans[0].attributes or {})
    assert attrs.get("openral.hal.adapter") == "mujocoarmhal"
    assert attrs.get("openral.hal.robot.model"), "openral.hal.robot.model must be set"
    assert attrs.get("openral.tick.idx") == 0
    names = list(attrs.get("openral.hal.joint.names") or [])
    positions = list(attrs.get("openral.hal.joint.positions") or [])
    assert len(names) == 16 and len(positions) == 16, (
        f"hal.read_state span must carry 16-DoF joint vectors (names={len(names)}, "
        f"positions={len(positions)})"
    )


def test_on_safe_action_emits_hal_send_action_span(
    captured_spans: InMemorySpanExporter,
) -> None:
    """A safe_action publication produces an OTel ``hal.send_action`` span."""
    import rclpy
    from openral_msgs.msg import ActionChunk
    from rclpy.qos import QoSDurabilityPolicy, QoSProfile, QoSReliabilityPolicy

    with _lifecycle_harness() as (executor, _node, observed):
        assert _spin_until(executor, lambda: observed["joint_states"])
        baseline = list(observed["joint_states"][-1].position)
        pub_node = rclpy.create_node("openral_hal_openarm_test_span_pub")
        executor.add_node(pub_node)
        chunk_qos = QoSProfile(
            reliability=QoSReliabilityPolicy.RELIABLE,
            durability=QoSDurabilityPolicy.VOLATILE,
            depth=1,
        )
        pub = pub_node.create_publisher(ActionChunk, "/openral/safe_action", chunk_qos)
        # Wait for the HAL's /openral/safe_action subscriber to discover this
        # publisher before publishing; VOLATILE durability drops messages sent
        # before the DDS match completes (observed flake on loaded CI hosts).
        assert _spin_until(executor, lambda: pub.get_subscription_count() >= 1)
        chunk = ActionChunk()
        chunk.n_dof = 16
        chunk.horizon = 1
        chunk.flat = [float(v) + 0.1 for v in baseline]
        chunk.rskill_id = "openral/test-openarm-spans"
        pub.publish(chunk)
        _spin_until(
            executor,
            lambda: any(s.name == "hal.send_action" for s in captured_spans.get_finished_spans()),
        )

    spans = [s for s in captured_spans.get_finished_spans() if s.name == "hal.send_action"]
    assert spans, "no hal.send_action span emitted after /openral/safe_action publish"
    attrs: dict[str, Any] = dict(spans[0].attributes or {})
    assert attrs.get("openral.hal.adapter") == "mujocoarmhal"
    assert attrs.get("openral.hal.control_mode") == "joint_position"
    next_row = list(attrs.get("openral.hal.action.next") or [])
    assert len(next_row) == 16, f"action.next must carry the 16-DoF row, got {len(next_row)}"
    assert attrs.get("openral.hal.action.dim") == 16
    assert attrs.get("openral.hal.action.applied") is True


def test_estop_latch_blocks_subsequent_safe_action(
    captured_spans: InMemorySpanExporter,
) -> None:
    """An /openral/estop publication latches the HAL against further safe_action."""
    import rclpy
    from openral_msgs.msg import ActionChunk
    from rclpy.qos import QoSDurabilityPolicy, QoSProfile, QoSReliabilityPolicy
    from std_msgs.msg import Empty

    with _lifecycle_harness() as (executor, node, observed):
        assert _spin_until(executor, lambda: observed["joint_states"]), (
            "no baseline /joint_states message"
        )

        pub_node = rclpy.create_node("openral_hal_openarm_test_estop_publisher")
        executor.add_node(pub_node)
        estop_qos = QoSProfile(
            reliability=QoSReliabilityPolicy.RELIABLE,
            durability=QoSDurabilityPolicy.VOLATILE,
            depth=10,
        )
        chunk_qos = QoSProfile(
            reliability=QoSReliabilityPolicy.RELIABLE,
            durability=QoSDurabilityPolicy.VOLATILE,
            depth=1,
        )
        estop_pub = pub_node.create_publisher(Empty, "/openral/estop", estop_qos)
        action_pub = pub_node.create_publisher(ActionChunk, "/openral/safe_action", chunk_qos)

        # Wait for DDS discovery before publishing; VOLATILE durability drops
        # messages sent before the subscriber match completes.
        assert _spin_until(
            executor,
            lambda: (
                estop_pub.get_subscription_count() >= 1 and action_pub.get_subscription_count() >= 1
            ),
        )

        estop_pub.publish(Empty())
        _spin_until(executor, lambda: node._estopped)
        assert node._estopped is True, "estop latch did not engage"

        baseline = list(observed["joint_states"][-1].position)
        captured_spans.clear()
        chunk = ActionChunk()
        chunk.n_dof = 16
        chunk.horizon = 1
        chunk.flat = [float(v) + 0.3 for v in baseline]
        chunk.rskill_id = "openral/test-openarm-lifecycle"
        # Nothing is sent, so the event is the HAL's own callback, run to its end.
        (safe_action,) = [s for s in node.subscriptions if s.topic_name == "/openral/safe_action"]
        handle, handled = safe_action.callback, []

        def handle_and_note(msg: Any) -> None:
            handle(msg)
            handled.append(msg)

        safe_action.callback = handle_and_note
        action_pub.publish(chunk)
        assert _spin_until(executor, lambda: handled), "the chunk never reached the HAL"

    send_spans = [s for s in captured_spans.get_finished_spans() if s.name == "hal.send_action"]
    assert not send_spans, "estop latch let /openral/safe_action reach HAL send_action"


def _openarm_slot_chunks(left_jaw: float, right_jaw: float, *, tick: int) -> list[Any]:
    """The four ``ActionChunk`` s the real runner puts on the wire for one bimanual tick.

    Built by the runner's own ``_dispatch_slots`` against the real manifest (arm slots
    zero-padded to 16 dof, gripper slots ``GRIPPER_POSITION`` naming their ``ee``) and
    encoded field-for-field as ``ROSPublishingHAL._action_to_chunk`` encodes them.
    """
    import numpy as np
    from openral_core import CONTROL_MODE_TO_UINT8, ActionSlot, ControlMode, RobotDescription
    from openral_msgs.msg import ActionChunk
    from openral_runner.ros_publishing_hal import ROSPublishingHAL

    src = (
        Path(__file__).resolve().parents[2]
        / "packages/openral_rskill_ros/openral_rskill_ros/rskill_runner_node.py"
    )
    spec = importlib.util.spec_from_file_location("_lifecycle_test_rskill_runner_node", src)
    assert spec is not None and spec.loader is not None
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    slots = [
        ActionSlot(
            range=(0, 6),
            control_mode=ControlMode.JOINT_POSITION,
            joint_names=[f"left_joint{i}" for i in range(1, 8)],
        ),
        ActionSlot(range=(7, 7), control_mode=ControlMode.GRIPPER_POSITION, ee="left_gripper"),
        ActionSlot(
            range=(8, 14),
            control_mode=ControlMode.JOINT_POSITION,
            joint_names=[f"right_joint{i}" for i in range(1, 8)],
        ),
        ActionSlot(range=(15, 15), control_mode=ControlMode.GRIPPER_POSITION, ee="right_gripper"),
    ]
    vector = np.array([0.05] * 7 + [left_jaw] + [-0.05] * 7 + [right_jaw], dtype=np.float32)
    group = runner._dispatch_slots(
        slots, vector, description=RobotDescription.from_yaml(str(_OPENARM_YAML))
    )
    chunks = []
    for action in group:
        flat, n_dof, horizon = ROSPublishingHAL._flatten_action_payload(action)
        chunk = ActionChunk()
        chunk.control_mode = CONTROL_MODE_TO_UINT8[action.control_mode]
        chunk.horizon, chunk.flat, chunk.n_dof = int(horizon), flat, int(n_dof)
        chunk.ee_name = action.ee_name or ""
        chunk.confidence = float(action.confidence)
        chunk.tick_index = tick
        chunk.tick_group_size = int(action.tick_group_size)
        chunk.runner_session_id = 0xA11CE
        chunk.joint_names = list(action.joint_names or ())
        chunks.append(chunk)
    return chunks


def test_the_grasp_trigger_sees_the_command_the_hal_applied_after_a_rejected_slot() -> None:
    """``_on_safe_action`` folds the HAL's applied (composed) command, not re-staged slots.

    Tick 1 loses its right-gripper slot to the kernel, so the HAL never applies it. Tick 2's
    first slot exposes the incomplete tick: the HAL raises (``_send_action_traced`` returns
    False, nothing is observed) and opens tick 2 with it; the rest of tick 2 completes and is
    applied — a close of both jaws. A bridge staging its own copy of the slots never saw that
    first slot, so it held three of four forever and missed the close; folding in the HAL's
    ``last_applied_action`` sees exactly what the jaws were told.
    """
    from openral_hal.vision_attachment_bridge import (
        VisionAttachmentBridge,
        VisionAttachmentConfig,
    )

    with _lifecycle_harness() as (_executor, node, _observed):
        hal = node._hal
        bridge = VisionAttachmentBridge(
            None, hal.description, config=VisionAttachmentConfig(camera="head_zed")
        )
        left, right = bridge._legs
        node._vision_attachment = bridge  # the real wiring under test, no ROS side
        try:
            for chunk in _openarm_slot_chunks(0.7, -0.7, tick=1)[:3]:
                node._on_safe_action(chunk)
            assert hal.last_committed_tick == 0, "tick 1 was never whole"
            assert left.trigger.last_command is None, "a staged slot commands nothing"
            for chunk in _openarm_slot_chunks(0.0, 0.0, tick=2):
                node._on_safe_action(chunk)
        finally:
            node._vision_attachment = None
        assert hal.last_committed_tick == 2
        names = [joint.name for joint in hal.description.joints]
        applied = hal.last_applied_action.joint_targets[-1]
        assert left.trigger.last_command == pytest.approx(applied[names.index("left_gripper")])
        assert right.trigger.last_command == pytest.approx(applied[names.index("right_gripper")])
        assert (left.trigger.last_command, right.trigger.last_command) == pytest.approx((0.0, 0.0))
