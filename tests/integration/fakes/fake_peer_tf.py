"""Stand-in peer robot for live tests: its base pose on its own ROS domain.

A process-boundary double (CLAUDE.md §1.11) for another robot of the scene, as this robot's
graph sees it: a ``world -> <base-frame>`` TF on the peer's ``ROS_DOMAIN_ID``, at 20 Hz. The
pose is re-read from ``--pose-file`` (``{"x", "y"}``) on every tick, so a test moves the peer
by rewriting the file and takes it off the air by ending this process. ``--wander-m W`` makes
the reported pose swing ``W`` metres either side of the file's along x, every 4 s: a peer that
stands still while its localisation does not (a SLAM pose dragged by a robot driving past).

usage: python fake_peer_tf.py --domain D --pose-file <path> [--base-frame F] [--world-frame F]
           [--wander-m W]
"""

from __future__ import annotations

import argparse
import json
import math
import time

import rclpy
from geometry_msgs.msg import TransformStamped
from tf2_ros import TransformBroadcaster


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--domain", type=int, required=True)
    ap.add_argument("--pose-file", required=True)
    ap.add_argument("--base-frame", default="base_footprint")
    ap.add_argument("--world-frame", default="world")
    ap.add_argument("--wander-m", type=float, default=0.0)
    args = ap.parse_args()

    rclpy.init(domain_id=args.domain)
    node = rclpy.create_node("fake_peer_tf")
    tf = TransformBroadcaster(node)
    pose = {"x": 0.0, "y": 0.0}

    def tick() -> None:
        try:
            with open(args.pose_file) as src:
                pose.update(json.load(src))
        except (OSError, ValueError):
            pass  # mid-rewrite: keep the last pose
        t = TransformStamped()
        t.header.stamp = node.get_clock().now().to_msg()
        t.header.frame_id, t.child_frame_id = args.world_frame, args.base_frame
        wander = args.wander_m * math.sin(2.0 * math.pi * time.monotonic() / 4.0)
        t.transform.translation.x = float(pose["x"]) + wander
        t.transform.translation.y = float(pose["y"])
        t.transform.rotation.w = 1.0
        tf.sendTransform(t)

    node.create_timer(0.05, tick)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
