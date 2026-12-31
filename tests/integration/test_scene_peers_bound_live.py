# SPDX-License-Identifier: Apache-2.0
"""Two robots of one scene still see each other when each graph is bound to this computer.

Each robot runs on its own ROS domain, with the environment `openral deploy sim` gives it, and the
real ``peer_voxels`` binary joins the other robot's domain. Without that grid the safety kernel
refuses every chunk. Gated on ``OPENRAL_TEST_ROS_LIVE=1``, listed in ``scripts/ros_live_tests.sh``.
"""

from __future__ import annotations

import contextlib
import json
import math
import os
import signal
import subprocess
import sys
from pathlib import Path

import pytest
from openral_cli._dds_scope import confine_sim_scope

from tests.integration._ros_pkg import ros_pkg_available

pytestmark = pytest.mark.skipif(
    not os.getenv("OPENRAL_TEST_ROS_LIVE"),
    reason="live rclpy graph — set OPENRAL_TEST_ROS_LIVE=1 and source install/setup.bash first.",
)

#: One robot: its base pose, its joint states, its peer producer, and the kernel's subscription.
#: It says where each grid it received holds the peer: the centre of the occupied cells.
_ROBOT = """
import json, subprocess, sys, time, rclpy
import numpy as np
from geometry_msgs.msg import TransformStamped
from openral_msgs.msg import OccupancyVoxels
from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
from sensor_msgs.msg import JointState
from tf2_msgs.msg import TFMessage
rclpy.init(); node = rclpy.create_node("scene_robot"); held = []
tf = TransformStamped(); tf.header.frame_id = "world"; tf.child_frame_id = "base"
tf.transform.rotation.w = 1.0
latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
node.create_publisher(TFMessage, "/tf_static", latched).publish(TFMessage(transforms=[tf]))
joints = node.create_publisher(JointState, "/joint_states", qos_profile_sensor_data)
def centre(m):
    q = m.orientation
    assert (q.x, q.y, q.z, abs(q.w)) == (0.0, 0.0, 0.0, 1.0)
    cells = np.nonzero(np.asarray(m.occupancy).reshape(m.size_z, m.size_y, m.size_x))
    if not len(cells[0]):
        return None
    z, y, x = (float(axis.mean() + 0.5) * m.resolution for axis in cells)
    return [m.origin.x + x, m.origin.y + y, m.origin.z + z]
node.create_subscription(OccupancyVoxels, "/openral/peer_voxels",
                         lambda m: held.append(centre(m)), 1)
def tick():
    joints.publish(JointState(name=["j"], position=[float(sys.argv[3])], velocity=[0.0],
                              header=type(tf.header)(stamp=node.get_clock().now().to_msg())))
node.create_timer(0.1, tick)
subprocess.Popen(["ros2", "run", "openral_octomap_bridge", "peer_voxels", "--ros-args",
                  "--params-file", sys.argv[1]], stdout=sys.stderr)  # the test ends it
end = time.monotonic() + float(sys.argv[2])
while time.monotonic() < end:
    rclpy.spin_once(node, timeout_sec=0.05)
print("HELD " + json.dumps(held), flush=True)
"""


def peer_params(path: Path, peer_domain: int) -> Path:
    """The producer's parameters for one peer: a sphere 0.5 m out on a turning link."""
    params = {
        "base_frame": "base",
        "world_frame": "world",
        "coverage_center_z": 0.0,
        "coverage_radius_m": 1.0,
        "resolution": 0.025,
        "pad_m": 0.0,
        "peer_names": ["b"],
        "peer_domains": [peer_domain],
        "peer_b.base_frame": "base",
        "peer_b.collision_n_links": 1,
        "peer_b.collision_parent": [-1],
        "peer_b.collision_joint_kind": [1],
        "peer_b.collision_dof_index": [0],
        "peer_b.collision_origin_xyzrpy": [0.0] * 6,
        "peer_b.collision_axis": [0.0, 0.0, 1.0],
        "peer_b.collision_link_names": ["link"],
        "peer_b.collision_capsule_link": [0],
        "peer_b.collision_capsule_radius": [0.05],
        "peer_b.collision_capsule_half_length": [0.0],
        "peer_b.collision_capsule_origin_xyzrpy": [0.5, 0.0, 0.0, 0.0, 0.0, 0.0],
        "peer_b.collision_joint_names": ["j"],
    }
    path.write_text(json.dumps({"/**": {"ros__parameters": params}}))  # JSON is YAML
    return path


@pytest.mark.parametrize("rmw", ["rmw_cyclonedds_cpp", "rmw_fastrtps_cpp"])
def test_two_bound_robots_on_one_computer_see_each_other(rmw: str, tmp_path: Path) -> None:
    for package in (rmw, "openral_octomap_bridge"):
        if not ros_pkg_available(package):
            pytest.skip(f"{package} is not installed")
    own = 50 + (os.getpid() + 31) % 45
    drop = ("CYCLONEDDS_URI", "FASTRTPS_", "SKIP_DEFAULT_XML", "ROS_STATIC", "ROS_LOCALHOST")
    # Each turns its link another way, so a grid shows whose joint states it was made from.
    turned = {own: 0.0, own + 4: math.pi / 2}
    robots: dict[int, subprocess.Popen[str]] = {}
    try:
        for domain, peer in ((own, own + 4), (own + 4, own)):
            env = {k: v for k, v in os.environ.items() if not k.startswith(drop)}
            env.update(ROS_DOMAIN_ID=str(domain), RMW_IMPLEMENTATION=rmw)
            env["ROS_AUTOMATIC_DISCOVERY_RANGE"] = "SUBNET"  # what setup.bash exports
            confine_sim_scope(env)
            params = peer_params(tmp_path / f"{domain}.yaml", peer)
            robots[peer] = subprocess.Popen(
                [sys.executable, "-c", _ROBOT, str(params), "15", str(turned[domain])],
                env=env,
                stdout=subprocess.PIPE,
                text=True,
                start_new_session=True,  # one process group with its producer
            )
        for peer, robot in robots.items():
            out, _ = robot.communicate(timeout=60)
            grids = json.loads(out.partition("HELD ")[2])
            assert len(grids) >= 40, "the peer grid did not arrive"
            sphere = [0.5 * math.cos(turned[peer]), 0.5 * math.sin(turned[peer]), 0.0]
            for grid in grids:
                assert grid == pytest.approx(sphere, abs=0.03), "not where the other robot is"
    finally:
        for robot in robots.values():
            with contextlib.suppress(ProcessLookupError):
                os.killpg(robot.pid, signal.SIGKILL)
            robot.wait()
