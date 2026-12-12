"""``ros2 run openral_rskill_ros moveit_scene_node`` — kernel voxels as a MoveIt world octomap.

Subscribes ``/openral/world_voxels`` (``OccupancyVoxels``, the grid the safety kernel
checks) and publishes ``/planning_scene`` (a ``moveit_msgs/PlanningScene`` diff) with
one octomap, so ``move_group`` plans around the same voxels. MoveIt 2.12 refuses a start
state in collision, so every occupied cell whose centre lies within ``padding_m`` of the
robot's current manifest collision volume (``RobotDescription.collision_geometry``, link
poses from TF; a ``fixed_attachments`` child without a TF frame is posed from its parent's)
is dropped first. The maths is ROS-free in ``openral_core.moveit_scene``.

Parameters:
    robot_yaml: ``robots/<id>/robot.yaml`` (``RobotDescription.from_yaml``). Required.
    geometry_json: ``{"collision_geometry": [...], "fixed_attachments": [...]}`` of the
        description ``move_group``'s model is built from, overriding ``robot_yaml``'s: a sim
        scene adds links (a carried tote) the manifest lacks. Default ``""``.
    input_topic: default ``/openral/world_voxels``.
    output_topic: default ``/planning_scene``. A diff whose world carries only the octomap
        replaces the octomap and nothing else (MoveIt's ``/planning_scene_world`` callback
        clears every world object first); an empty grid clears it.
    rate_hz: publish rate, default 2.0: the newest grid, filtered at the robot's pose then.
    padding_m: drop radius around the robot; ``< 0`` (default) means half the cell
        diagonal plus 5 mm plus the corner reach of MoveIt's own padding
        (``sqrt(3) * MOVEIT_CLEARANCE_M``).
"""

from __future__ import annotations

import array
import json
import math
from typing import Any


def main() -> int:
    """Entry point."""
    import rclpy
    from rclpy.executors import ExternalShutdownException

    rclpy.init()
    node = make_moveit_scene_node()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
    return 0


def make_moveit_scene_node() -> Any:  # reason: rclpy node, untyped
    """Build the node (class defined here so the module imports without rclpy)."""
    import numpy as np
    import rclpy.duration
    import tf2_ros
    from moveit_msgs.msg import PlanningScene
    from octomap_msgs.msg import Octomap
    from openral_core.exceptions import ROSConfigError
    from openral_core.kinematics import transform_from_xyz_rpy
    from openral_core.moveit_config import MOVEIT_CLEARANCE_M
    from openral_core.moveit_scene import (
        OCTREE_KEY_OFFSET,
        cells_clear_of_robot,
        grid_pose,
        occupied_cell_indices,
        octree_binary,
    )
    from openral_core.schemas import FixedAttachment, LinkCollisionGeometry, RobotDescription
    from openral_msgs.msg import OccupancyVoxels
    from pydantic import TypeAdapter
    from rclpy.node import Node
    from rclpy.qos import QoSProfile, QoSReliabilityPolicy

    class MoveitSceneNode(Node):  # type: ignore[misc]  # reason: rclpy untyped
        def __init__(self) -> None:
            super().__init__("openral_moveit_scene")
            self.declare_parameter("robot_yaml", "")
            self.declare_parameter("input_topic", "/openral/world_voxels")
            self.declare_parameter("output_topic", "/planning_scene")
            self.declare_parameter("rate_hz", 2.0)
            self.declare_parameter("padding_m", -1.0)
            self.declare_parameter("geometry_json", "")
            path = str(self.get_parameter("robot_yaml").value)
            if not path:
                raise ROSConfigError("moveit_scene_node needs the robot_yaml parameter.")
            desc = RobotDescription.from_yaml(path)
            self._geometry = list(desc.collision_geometry)
            self._attached = {a.child_link: a for a in desc.fixed_attachments}
            given = str(self.get_parameter("geometry_json").value)
            if given:
                data = json.loads(given)
                self._geometry = TypeAdapter(list[LinkCollisionGeometry]).validate_python(
                    data["collision_geometry"]
                )
                self._attached = {
                    a.child_link: a
                    for a in TypeAdapter(list[FixedAttachment]).validate_python(
                        data["fixed_attachments"]
                    )
                }
            self._tf = tf2_ros.Buffer()
            self._listener = tf2_ros.TransformListener(self._tf, self)
            self._missing: set[str] = set()
            self._latest: Any = None
            qos = QoSProfile(depth=1, reliability=QoSReliabilityPolicy.RELIABLE)
            self.create_subscription(
                OccupancyVoxels, str(self.get_parameter("input_topic").value), self._on_grid, qos
            )
            self._pub = self.create_publisher(
                PlanningScene, str(self.get_parameter("output_topic").value), qos
            )
            rate = max(float(self.get_parameter("rate_hz").value), 1e-3)
            self.create_timer(1.0 / rate, self._tick)

        def _on_grid(self, msg: Any) -> None:
            self._latest = msg

        def _tf_pose(self, frame: str, link: str) -> Any:
            try:
                tf = self._tf.lookup_transform(
                    frame, link, rclpy.time.Time(), rclpy.duration.Duration(seconds=0.05)
                ).transform
            except Exception:  # reason: any tf2 failure means no pose from TF
                return None
            q, t = tf.rotation, tf.translation
            return grid_pose((t.x, t.y, t.z), (q.x, q.y, q.z, q.w))

        def _pose(self, frame: str, link: str, depth: int = 0) -> Any:
            """``link`` in ``frame``: from TF, else its ``fixed_attachments`` parent's."""
            pose = self._tf_pose(frame, link)
            row = self._attached.get(link)
            if pose is None and row is not None and depth < len(self._attached):
                parent = self._pose(frame, row.parent_link, depth + 1)
                if parent is not None:
                    pose = parent @ transform_from_xyz_rpy(row.origin_xyz, row.origin_rpy)
            return pose

        def _link_poses(self, frame: str) -> dict[str, Any]:
            poses: dict[str, Any] = {}
            for link in {g.link_name for g in self._geometry}:
                pose = self._pose(frame, link)
                if pose is None:
                    if link not in self._missing:
                        self._missing.add(link)
                        self.get_logger().warning(
                            f"no TF {frame}<-{link}; link skipped when clearing start state"
                        )
                    continue
                poses[link] = pose
            return poses

        def _tick(self) -> None:
            # Every tick, also without a new grid: the cells to drop follow the robot, and a
            # grid filtered where the arm was half a second ago starts a plan in collision.
            msg = self._latest
            if msg is None:
                return
            try:
                self._publish(msg)
            except ROSConfigError as exc:
                self.get_logger().error(f"grid refused: {exc}")

        def _publish(self, msg: Any) -> None:
            o, q = msg.origin, msg.orientation
            t_grid = grid_pose((o.x, o.y, o.z), (q.x, q.y, q.z, q.w))  # refuses non-unit q
            res = float(msg.resolution)
            if not (math.isfinite(res) and res > 0.0):
                raise ROSConfigError(f"grid resolution {res} is not positive.")
            cells = occupied_cell_indices(
                np.asarray(msg.occupancy, dtype=np.uint8), msg.size_x, msg.size_y, msg.size_z
            )
            padding = float(self.get_parameter("padding_m").value)
            if padding < 0.0:
                # Also MoveIt's own padding of the robot: a cell inside it starts in collision.
                # MoveIt pads a box into a larger box, so its corner reaches sqrt(3) times
                # the padding (aisle v18B: every move home refused on `<octomap> - Tote`).
                padding = (res / 2.0 + MOVEIT_CLEARANCE_M) * math.sqrt(3.0) + 0.005
            cells = cells_clear_of_robot(
                cells, res, t_grid, self._geometry, self._link_poses(msg.header.frame_id), padding
            )
            scene = PlanningScene(is_diff=True)
            out = scene.world
            out.octomap.header = msg.header
            out.octomap.origin.position.x, out.octomap.origin.position.y = o.x, o.y
            out.octomap.origin.position.z = o.z
            out.octomap.origin.orientation = q
            oc = Octomap()
            oc.header = msg.header
            oc.binary, oc.id, oc.resolution = True, "OcTree", res
            # sequence<int8>: array("b") reinterprets each byte as signed (0xFF -> -1).
            oc.data = array.array("b", octree_binary(cells + OCTREE_KEY_OFFSET))
            out.octomap.octomap = oc
            self._pub.publish(scene)

    return MoveitSceneNode()
