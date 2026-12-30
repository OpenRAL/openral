# SPDX-License-Identifier: Apache-2.0
"""Two robots of one scene still see each other when each graph is bound to this computer.

Each robot runs on its own ROS domain, with the environment `openral deploy sim` gives it, and the
real ``peer_voxels`` binary joins the other robot's domain. Without that grid the safety kernel
refuses every chunk. Gated on ``OPENRAL_TEST_ROS_LIVE=1``, listed in ``scripts/ros_live_tests.sh``.
"""

from __future__ import annotations

import json
import os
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
_ROBOT = """
import json, subprocess, sys, time, rclpy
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
node.create_subscription(OccupancyVoxels, "/openral/peer_voxels",
                         lambda m: held.append(any(m.occupancy)), 1)
def tick():
    joints.publish(JointState(name=["j"], position=[0.0], velocity=[0.0],
                              header=type(tf.header)(stamp=node.get_clock().now().to_msg())))
node.create_timer(0.1, tick)
producer = subprocess.Popen(["ros2", "run", "openral_octomap_bridge", "peer_voxels", "--ros-args",
                             "--params-file", sys.argv[1]], start_new_session=True)
end = time.monotonic() + float(sys.argv[2])
while time.monotonic() < end:
    rclpy.spin_once(node, timeout_sec=0.05)
import os, signal; os.killpg(producer.pid, signal.SIGKILL)
print("HELD " + json.dumps([len(held), sum(held)]), flush=True)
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
    robots = []
    for domain, peer in ((own, own + 4), (own + 4, own)):
        env = {k: v for k, v in os.environ.items() if not k.startswith(drop)}
        env.update(ROS_DOMAIN_ID=str(domain), RMW_IMPLEMENTATION=rmw)
        env["ROS_AUTOMATIC_DISCOVERY_RANGE"] = "SUBNET"  # what setup.bash exports
        confine_sim_scope(env)
        params = peer_params(tmp_path / f"{domain}.yaml", peer)
        robots.append(
            subprocess.Popen(
                [sys.executable, "-c", _ROBOT, str(params), "15"],
                env=env,
                stdout=subprocess.PIPE,
                text=True,
            )
        )
    for robot in robots:
        out, _ = robot.communicate(timeout=60)
        grids, holding = json.loads(out.partition("HELD ")[2])
        assert grids >= 40, "the peer grid did not arrive"
        assert holding == grids
