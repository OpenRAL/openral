# SPDX-License-Identifier: Apache-2.0
"""Live ROS: a slow sim depth cast never holds the sim step, so ``/joint_states`` stays fresh.

Issue #883: on the OpenArm MuJoCo twin the ``head_zed`` depth cast (1920x1080 declared,
per-pixel ``mj_ray``) ran on the HAL node's single executor thread, the thread that also
steps the env. A frame held it for about a second on an Orin, so the sim stood still and
every joint-state sample (taken after a step, stamped with its sample time under
``host_wall``) was that old; the kernel's peer check refused it as stale.

What this pins, on the real OpenArm manifest, the real tabletop composition, the real
``MujocoArmHAL`` and the real ``SimSensorBridge`` spun by a real single-threaded executor:

* with the cast forced slow (``depth_pixel_stride=2``: about half a million rays a frame,
  seconds of work) the idle stepper still steps at its rate: the longest gap between two
  ``on_step`` calls (the HAL node's proprio snapshot, which ``/joint_states`` publishes)
  stays far under the kernel's 0.3 s freshness bound while a cast is in flight;
* at the default (``depth_pixel_stride=0``) the stride is sized from the sensor's declared
  1920x1080: ``depth_cast_stride``'s 23, rounded up to 24 so the depth raster (80x45) is
  every 6th pixel of the colour, which keeps the 480x270 raster it had before (only the
  ray-cast is budgeted) and the same aspect, so the segmenter's masks still align.

Gated on ``OPENRAL_TEST_ROS_LIVE=1`` like its neighbours. Locally::

    source /opt/ros/jazzy/setup.bash && just ros2-build && source install/setup.bash
    OPENRAL_TEST_ROS_LIVE=1 pytest \
        tests/integration/test_sim_depth_cast_never_starves_proprio_live.py
"""

from __future__ import annotations

import itertools
import os
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

os.environ.setdefault("MUJOCO_GL", "egl")

_LIVE_ROS = bool(os.getenv("OPENRAL_TEST_ROS_LIVE"))
pytestmark = pytest.mark.skipif(
    not _LIVE_ROS,
    reason="live rclpy node — set OPENRAL_TEST_ROS_LIVE=1 and source install/setup.bash first.",
)

_REPO_ROOT = Path(__file__).resolve().parents[2]
_ROBOT_YAML = _REPO_ROOT / "robots" / "openarm" / "robot.yaml"
_SCENE_YAML = _REPO_ROOT / "scenes" / "deploy" / "openarm_tabletop.yaml"
_CAMERA = "head_zed"
_STEP_RATE_HZ = 20.0
# The safety kernel's peer-check freshness bound (``max_input_age_s``) the issue measured
# against; a step gap must stay well inside it.
_MAX_STEP_GAP_S = 0.25


@pytest.fixture
def openarm_twin(tmp_path: Path) -> Iterator[tuple[Any, Any]]:
    """The real OpenArm manifest + MuJoCo tabletop twin HAL, connected; rclpy initialised."""
    import importlib

    rclpy = pytest.importorskip("rclpy")
    pytest.importorskip("mujoco")
    from openral_core import DeployScene, RobotDescription
    from openral_hal.resolver import build_hal

    scene = DeployScene.from_yaml(str(_SCENE_YAML))
    assert scene.composition is not None
    module, _, fn = scene.composition.composer.partition(":")
    xml, meshdir = getattr(importlib.import_module(module), fn)(**scene.composition.params)
    mjcf = meshdir.parent / f"test_depth_cast_starve_{os.getpid()}.xml"
    mjcf.write_text(xml)
    description = RobotDescription.from_yaml(str(_ROBOT_YAML))
    # Only the depth camera: every other camera renders on the executor thread too, and
    # under software GL (CI) those renders alone fill the step-gap bound.
    description = description.model_copy(
        update={"sensors": [s for s in description.sensors if s.name == _CAMERA]}
    )
    hal = build_hal(description, mode="sim", transport={"mjcf_path": str(mjcf)})
    hal.connect()
    rclpy.init()
    try:
        yield description, hal
    finally:
        rclpy.try_shutdown()
        hal.disconnect()
        mjcf.unlink(missing_ok=True)


def _spin(node: Any, until: Any, timeout_s: float) -> None:
    """Spin ``node`` on a real single-threaded executor until ``until()`` or the timeout."""
    from rclpy.executors import SingleThreadedExecutor

    executor = SingleThreadedExecutor()
    executor.add_node(node)
    spin = threading.Thread(target=executor.spin, daemon=True)
    spin.start()
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline and not until():
        time.sleep(0.02)
    executor.shutdown()
    spin.join(timeout=10.0)


@pytest.mark.wall_clock  # a 250 ms step-gap bound: the quiet lane, after the shards
def test_slow_depth_cast_never_delays_the_sim_step(openarm_twin: tuple[Any, Any]) -> None:
    from openral_hal.sim_sensor_bridge import SimSensorBridge
    from rclpy.node import Node

    description, hal = openarm_twin
    steps: list[float] = []
    in_flight: list[float] = []

    def on_step() -> None:
        now = time.monotonic()
        if bridge._depth_cast_pending is not None:
            in_flight.append(now)
        # From the first cast on: the first render builds the GL context on this thread,
        # a one-off that says nothing about the cast.
        if in_flight:
            steps.append(now)

    node = Node("test_depth_cast_never_starves_proprio")
    bridge = SimSensorBridge(
        node,
        hal,
        description,
        viewer_enabled=False,
        camera_rate_hz=_STEP_RATE_HZ,
        depth_pixel_stride=2,
        on_step=on_step,
    )
    try:
        bridge.setup()
        _spin(node, lambda: len(in_flight) >= 3 * _STEP_RATE_HZ, timeout_s=30.0)
    finally:
        bridge.teardown()
        node.destroy_node()

    assert len(in_flight) >= 3 * _STEP_RATE_HZ, (
        f"only {len(in_flight)} steps ran while a depth cast was in flight "
        f"({len(steps)} in all): the cast holds the executor thread"
    )
    gaps = [b - a for a, b in itertools.pairwise(steps)]
    assert max(gaps) < _MAX_STEP_GAP_S, (
        f"the sim stood still {max(gaps) * 1e3:.0f} ms between two steps "
        f"(bound {_MAX_STEP_GAP_S * 1e3:.0f} ms): joint states would be that stale"
    )


def test_default_stride_is_sized_from_the_declared_sensor(openarm_twin: tuple[Any, Any]) -> None:
    from openral_core import CameraTopicKind, camera_topic
    from openral_hal.depth_cloud import depth_cast_stride
    from openral_hal.sim_sensor_bridge import SimSensorBridge
    from rclpy.node import Node
    from rclpy.qos import QoSDurabilityPolicy, QoSProfile, QoSReliabilityPolicy
    from sensor_msgs.msg import Image

    description, hal = openarm_twin
    spec = next(s for s in description.sensors if s.name == _CAMERA)
    assert spec.intrinsics is not None
    stride = depth_cast_stride(spec.intrinsics.width, spec.intrinsics.height)
    got: list[Any] = []
    colour: list[Any] = []
    node = Node("test_depth_cast_default_stride")
    node.create_subscription(
        Image,
        camera_topic(_CAMERA),
        colour.append,
        QoSProfile(
            reliability=QoSReliabilityPolicy.BEST_EFFORT,
            durability=QoSDurabilityPolicy.VOLATILE,
            depth=5,
        ),
    )
    node.create_subscription(
        Image,
        camera_topic(_CAMERA, CameraTopicKind.DEPTH_IMAGE),
        got.append,
        QoSProfile(
            reliability=QoSReliabilityPolicy.BEST_EFFORT,
            durability=QoSDurabilityPolicy.VOLATILE,
            depth=5,
        ),
    )
    bridge = SimSensorBridge(node, hal, description, viewer_enabled=False)
    try:
        bridge.setup()
        _spin(node, lambda: bool(got) and bool(colour), timeout_s=30.0)
    finally:
        bridge.teardown()
        node.destroy_node()

    assert got, "no depth image published"
    assert stride == 23  # the budget rule; the bridge rounds it to the colour's multiple
    assert (got[0].width, got[0].height) == (80, 45)
    # Only the ray-cast is budgeted: the colour keeps its pre-#883 480x270 raster, and
    # the depth is exactly every 6th colour pixel (same aspect: masks align).
    assert colour, "no colour image published"
    assert (colour[0].width, colour[0].height) == (480, 270)
    assert colour[0].width * got[0].height == colour[0].height * got[0].width
