"""``moveit_scene_node`` clears around the links of the model ``move_group`` plans with.

q5090 aisle h16: a sim scene adds a carried ``Tote`` (``sim_scene_description``) that the
robot's ``robot.yaml`` lacks and TF never names. The node loaded ``robot.yaml`` only, kept
the tote's own voxels, and ``CheckStartStateCollision`` refused every move home
("<octomap> - Tote"). The launch now hands it the model's geometry (``geometry_json``) and
it poses a ``fixed_attachments`` child without a TF frame from its parent's.

Gates: ROS 2 sourced with ``moveit_msgs`` / ``octomap_msgs`` importable; otherwise skips.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

_REPO = Path(__file__).resolve().parents[2]
_ROBOT = _REPO / "robots/openamrobot_v2/robot.yaml"


def test_a_scene_carrier_without_a_tf_frame_is_posed_from_its_parent(tmp_path: Path) -> None:
    rclpy = pytest.importorskip("rclpy")
    pytest.importorskip("moveit_msgs.msg")
    pytest.importorskip("octomap_msgs.msg")
    from geometry_msgs.msg import TransformStamped
    from openral_core.schemas import RobotDescription
    from openral_rskill_ros.moveit_scene_node import make_moveit_scene_node

    desc = RobotDescription.from_yaml(str(_ROBOT))
    tote = desc.collision_geometry[0].model_copy(update={"link_name": "Tote"})
    geometry = {
        "collision_geometry": [tote.model_dump(mode="json")],
        "fixed_attachments": [
            {
                "name": "Tote_carrier_joint",
                "parent_link": desc.base_frame,
                "child_link": "Tote",
                "origin_xyz": [0.5, 0.0, 0.3],
                "origin_rpy": [0.0, 0.0, 0.0],
            }
        ],
    }
    params = tmp_path / "params.yaml"
    params.write_text(
        json.dumps(
            {
                "openral_moveit_scene": {
                    "ros__parameters": {
                        "robot_yaml": str(_ROBOT),
                        "geometry_json": json.dumps(geometry),
                    }
                }
            }
        )
    )
    rclpy.init(args=["--ros-args", "--params-file", str(params)])
    try:
        node = make_moveit_scene_node()
        tf = TransformStamped()
        tf.header.frame_id, tf.child_frame_id = "map", desc.base_frame
        tf.transform.translation.x = 2.0
        tf.transform.rotation.w = 1.0
        node._tf.set_transform_static(tf, "test")
        poses = node._link_poses("map")
        node.destroy_node()
    finally:
        rclpy.try_shutdown()
    assert set(poses) == {"Tote"}
    assert poses["Tote"][:3, 3].tolist() == pytest.approx([2.5, 0.0, 0.3])
