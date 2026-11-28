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
from typing import Any

import pytest

from tests.integration.test_moveit_all_robots import ros_domain

__all__ = ["ros_domain"]  # the fixture: a private DDS domain on localhost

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


def test_a_voxel_update_keeps_movegroups_other_world_objects(
    tmp_path: Path, ros_domain: int
) -> None:
    """The node's octomap is a PlanningScene diff: a collision object another node added
    survives every voxel update (``/planning_scene_world`` cleared it), and an empty grid
    clears the octomap. Live ``move_group`` on the AMR's generated model."""
    rclpy = pytest.importorskip("rclpy")
    pytest.importorskip("moveit_msgs.msg")
    import time

    from moveit_msgs.msg import CollisionObject, PlanningScene, PlanningSceneComponents
    from moveit_msgs.srv import GetPlanningScene
    from openral_msgs.msg import OccupancyVoxels
    from openral_rskill_ros.moveit_scene_node import make_moveit_scene_node
    from shape_msgs.msg import SolidPrimitive

    from tests.integration import test_moveit_all_robots as live
    from tests.integration._ros_pkg import ros_pkg_available

    if not ros_pkg_available("moveit_ros_move_group"):
        pytest.skip("needs MoveIt (moveit_ros_move_group)")
    domain = ros_domain
    model, params = live._model("openamrobot_v2", tmp_path)
    proc = live._move_group(params, tmp_path)
    client = live._Client(model, domain)
    client.state = dict.fromkeys(model.joints, 0.0)
    scene_pub = client.node.create_publisher(PlanningScene, "planning_scene", 10)
    get_scene = client.node.create_client(GetPlanningScene, "get_planning_scene")
    rclpy.init(args=["--ros-args", "-p", f"robot_yaml:={_ROBOT}"], domain_id=domain)
    try:
        node = make_moveit_scene_node()
        assert get_scene.wait_for_service(timeout_sec=60.0), "no get_planning_scene"

        def world() -> tuple[list[str], int]:
            req = GetPlanningScene.Request()
            req.components.components = (
                PlanningSceneComponents.WORLD_OBJECT_NAMES | PlanningSceneComponents.OCTOMAP
            )
            res = client._wait(get_scene.call_async(req), 10.0)
            names = [o.id for o in res.scene.world.collision_objects]
            return names, len(res.scene.world.octomap.octomap.data)

        def until(cond: Any, what: str) -> tuple[list[str], int]:
            end = time.monotonic() + 15.0
            while time.monotonic() < end:
                got = world()
                if cond(*got):
                    return got
                time.sleep(0.2)
            raise AssertionError(f"{what}: last {got}")

        box = CollisionObject(id="keep_me", operation=CollisionObject.ADD)
        box.header.frame_id = model.desc.base_frame
        box.primitives = [SolidPrimitive(type=SolidPrimitive.BOX, dimensions=[0.1, 0.1, 0.1])]
        box.primitive_poses = [box.pose]
        box.primitive_poses[0].position.x = 3.0
        added = PlanningScene(is_diff=True)
        added.world.collision_objects = [box]
        end = time.monotonic() + 15.0
        while "keep_me" not in world()[0] and time.monotonic() < end:
            scene_pub.publish(added)
            time.sleep(0.3)

        def grid(occupied: bool) -> OccupancyVoxels:
            msg = OccupancyVoxels()
            msg.header.frame_id = model.desc.base_frame
            msg.origin.x = 2.0  # clear of the robot
            msg.orientation.w = 1.0
            msg.resolution = 0.1
            msg.size_x = msg.size_y = msg.size_z = 4
            msg.occupancy = [0] * 64
            if occupied:
                msg.occupancy[21] = 1
            return msg

        node._publish(grid(occupied=True))
        until(lambda names, size: "keep_me" in names and size > 0, "octomap set, object kept")
        node._publish(grid(occupied=False))
        until(lambda names, size: "keep_me" in names and size == 0, "octomap cleared, object kept")
        node.destroy_node()
    finally:
        rclpy.try_shutdown()
        client.close()
        live._kill(proc)
