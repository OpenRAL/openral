"""Stand-in differential base for live Nav2 tests: integrates ``/cmd_vel``, publishes odometry.

A process-boundary double (CLAUDE.md §1.11) for the robot under Nav2: it takes ``/cmd_vel``
(ramped by a drive's acceleration limits, as ``diff_drive_controller`` and the OpenAMRobot drive
do) and publishes ``/odom`` (measured twist), ``odom -> base_link`` / ``base_footprint`` TF, a
static ``map -> odom``, an empty ``/map`` and an empty scan. ``--coast-rad`` makes the first stop
(the first ``--coast-stops``) coast that far past where the command went to zero (a drive
running on after its zero command),
so a test can check what Nav2 reports for a base that settles off its goal. Every tick it
writes ``{"t", "x", "y", "yaw", "coasted"}`` to ``--pose-file``.

``--scan-range R`` makes every beam return at ``R`` metres (walls that ride with the base: past
the costmaps' ``obstacle_max_range`` they mark nothing and still clear), and ``--raw-scan-only``
publishes ``/scan`` alone, for a test that runs the real scan filter. ``--world-frame F`` adds a
static ``F -> map``: the scene frame a robot with peers has. ``--amr-lidar`` scans as the
OpenAMRobot 2.0 does in Isaac: frame ``base_scan``, 0.33 m ahead of the base and turned by yaw
pi (its ``lidar_joint``), 0.05-40 m.

usage: python fake_diff_base.py --pose-file <path> [--coast-rad R] [--coast-stops N]
           [--scan-range R] [--raw-scan-only] [--world-frame F] [--amr-lidar]
"""

from __future__ import annotations

import argparse
import json
import math
import os
import tempfile

import rclpy
from geometry_msgs.msg import TransformStamped, Twist
from nav_msgs.msg import OccupancyGrid, Odometry
from rclpy.qos import DurabilityPolicy, QoSProfile
from sensor_msgs.msg import LaserScan
from tf2_ros import StaticTransformBroadcaster, TransformBroadcaster

_RATE_HZ = 50.0
_ACCEL = (0.5, 1.0)  # m/s^2, rad/s^2: the OpenAMRobot drive's DiffDrive limits
_CMD_TIMEOUT_S = 0.5
_COAST_S = 0.5  # the coast runs out over this long


def _toward(value: float, target: float, step: float) -> float:
    return value + max(-step, min(step, target - value))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pose-file", required=True)
    ap.add_argument("--coast-rad", type=float, default=0.0)
    ap.add_argument("--coast-stops", type=int, default=1)
    ap.add_argument("--scan-range", type=float, default=math.inf)
    ap.add_argument("--raw-scan-only", action="store_true")
    ap.add_argument("--world-frame", default="")
    ap.add_argument("--amr-lidar", action="store_true")
    args = ap.parse_args()

    rclpy.init()
    node = rclpy.create_node("fake_diff_base")
    tf = TransformBroadcaster(node)
    static = StaticTransformBroadcaster(node)
    odom_pub = node.create_publisher(Odometry, "/odom", 10)
    scan_topics = ("/scan",) if args.raw_scan_only else ("/scan", "/openral/nav2/scan")
    scan_pubs = [node.create_publisher(LaserScan, t, 10) for t in scan_topics]
    latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
    map_pub = node.create_publisher(OccupancyGrid, "/map", latched)

    state = {"x": 0.0, "y": 0.0, "yaw": 0.0, "v": 0.0, "w": 0.0}
    cmd = {"v": 0.0, "w": 0.0, "t": -1e9}
    coast = {"left": 0.0, "rate": 0.0, "done": False, "moved": False}
    stops_left = [args.coast_stops if args.coast_rad else 0]

    def on_cmd(msg: Twist) -> None:
        now = node.get_clock().now().nanoseconds * 1e-9
        stopped = msg.linear.x == 0.0 and msg.angular.z == 0.0
        if stopped and coast["moved"] and stops_left[0] > 0 and abs(state["w"]) > 0.0:
            # A stop after turning: the base runs on by --coast-rad, in its turn direction.
            stops_left[0] -= 1
            coast["done"] = True
            coast["moved"] = False  # the next coast needs a new drive
            coast["left"] = abs(args.coast_rad)
            coast["rate"] = math.copysign(abs(args.coast_rad) / _COAST_S, state["w"])
        if not stopped:
            coast["moved"] = True
        cmd.update(v=msg.linear.x, w=msg.angular.z, t=now)

    node.create_subscription(Twist, "/cmd_vel", on_cmd, 10)

    def tfm(parent: str, child: str, x: float, y: float, yaw: float) -> TransformStamped:
        t = TransformStamped()
        t.header.stamp = node.get_clock().now().to_msg()
        t.header.frame_id, t.child_frame_id = parent, child
        t.transform.translation.x, t.transform.translation.y = x, y
        t.transform.rotation.z, t.transform.rotation.w = math.sin(yaw / 2), math.cos(yaw / 2)
        return t

    frames = [tfm("map", "odom", 0.0, 0.0, 0.0)]
    if args.world_frame:
        frames.append(tfm(args.world_frame, "map", 0.0, 0.0, 0.0))
    if args.amr_lidar:
        frames.append(tfm("base_link", "base_scan", 0.33, 0.0, math.pi))
    static.sendTransform(frames)
    grid = OccupancyGrid()
    grid.header.frame_id = "map"
    grid.info.resolution = 0.05
    grid.info.width = grid.info.height = 200
    grid.info.origin.position.x = grid.info.origin.position.y = -5.0
    grid.info.origin.orientation.w = 1.0
    grid.data = [0] * (200 * 200)
    map_pub.publish(grid)

    dt = 1.0 / _RATE_HZ

    def tick() -> None:
        now = node.get_clock().now().nanoseconds * 1e-9
        v_cmd, w_cmd = (cmd["v"], cmd["w"]) if now - cmd["t"] < _CMD_TIMEOUT_S else (0.0, 0.0)
        state["v"] = _toward(state["v"], v_cmd, _ACCEL[0] * dt)
        state["w"] = _toward(state["w"], w_cmd, _ACCEL[1] * dt)
        w = state["w"]
        if coast["left"] > 0.0:
            step = min(coast["left"], abs(coast["rate"]) * dt)
            coast["left"] -= step
            w += math.copysign(step / dt, coast["rate"])
        state["x"] += state["v"] * math.cos(state["yaw"]) * dt
        state["y"] += state["v"] * math.sin(state["yaw"]) * dt
        state["yaw"] = math.atan2(math.sin(state["yaw"] + w * dt), math.cos(state["yaw"] + w * dt))
        x, y, yaw = state["x"], state["y"], state["yaw"]
        tf.sendTransform([tfm("odom", f, x, y, yaw) for f in ("base_link", "base_footprint")])
        odom = Odometry()
        odom.header.stamp = node.get_clock().now().to_msg()
        odom.header.frame_id, odom.child_frame_id = "odom", "base_link"
        odom.pose.pose.position.x, odom.pose.pose.position.y = x, y
        odom.pose.pose.orientation.z = math.sin(yaw / 2)
        odom.pose.pose.orientation.w = math.cos(yaw / 2)
        odom.twist.twist.linear.x, odom.twist.twist.angular.z = state["v"], w  # measured
        odom_pub.publish(odom)
        row = {"t": now, "x": x, "y": y, "yaw": yaw, "coasted": coast["done"]}
        fd, tmp = tempfile.mkstemp(dir=os.path.dirname(args.pose_file))
        with os.fdopen(fd, "w") as out:
            json.dump(row, out)
        os.replace(tmp, args.pose_file)

    def scan() -> None:
        msg = LaserScan()
        msg.header.stamp = node.get_clock().now().to_msg()
        msg.header.frame_id = "base_scan" if args.amr_lidar else "base_link"
        msg.angle_min, msg.angle_max, msg.angle_increment = -math.pi, math.pi, math.pi / 180
        msg.range_min, msg.range_max = (0.05, 40.0) if args.amr_lidar else (0.1, 10.0)
        msg.ranges = [args.scan_range] * 360
        for pub in scan_pubs:
            pub.publish(msg)

    node.create_timer(dt, tick)
    node.create_timer(0.1, scan)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
