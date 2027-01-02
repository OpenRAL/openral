"""Does a large best-effort ``PointCloud2`` arrive? Delivery ratio and latency, measured.

The deploy graph's depth clouds are megabytes (an Isaac 512x384 depth camera
back-projects to ~2.4-2.8 MB of xyz float32 per frame) on ``BEST_EFFORT`` topics.
Under Jazzy's default Fast DDS a best-effort sample larger than the 512 KiB
shared-memory segment of its publisher's participant is lost almost every time
(``docs/reference/dds-large-messages.md``). This probe measures exactly that, over
real DDS and real ``sensor_msgs/PointCloud2``, so a transport change is judged on
numbers rather than on reasoning.

Three roles, run as separate processes (the transport under test is the one
between processes; Fast DDS reads its XML profile once per process)::

    # terminal 1
    python tools/cloud_transport_probe.py sub --topic /probe/cloud --count 60
    # terminal 2
    python tools/cloud_transport_probe.py pub --topic /probe/cloud --count 60 --hz 4

``pub --warmup-s 6`` first sends uncounted clouds for 6 s and reports their slowest ``publish()``
on its own (``warmup_publish_ms_max``). Fast DDS can hold every send of a process for 333 ms the
first time it opens another process's shared-memory port, whatever the message's size
(``docs/reference/dds-large-messages.md``, "First contact"). A warm-up cloud has one point fewer,
so ``sub --points`` leaves it out.

``pub`` and ``sub`` print one JSON line each. ``pub`` reports the ``publish()`` call cost (a
producer must never block on a cloud), without the time its thread waited for a CPU; ``sub``
reports how many distinct clouds arrived and their publish-to-receive latency. Put a node
between them (the robot self-filter) to measure a chain; a third process, ``joints``, streams
the joint states such a node needs. ``tests/integration/test_large_cloud_transport_live.py``
runs this through the real ``robot_self_filter``.

Needs a sourced ROS 2 overlay. The result is RMW- and profile-specific; the
``pub`` line names both.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from typing import Any

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSDurabilityPolicy, QoSProfile, QoSReliabilityPolicy
from sensor_msgs.msg import JointState, PointCloud2, PointField


def _percentile(values: list[float], q: float) -> float:
    return float(np.percentile(values, q)) if values else float("nan")


def _cpu_wait_s() -> float:
    """How long this thread has been ready to run without a CPU; 0 where Linux does not say."""
    try:
        with open("/proc/thread-self/schedstat", encoding="ascii") as stat:
            return int(stat.read().split()[1]) / 1e9
    except (OSError, IndexError):
        return 0.0


def _cloud(n_points: int, frame: str) -> PointCloud2:
    """``n_points`` xyz float32 in a 1 m box 1.5 m ahead of ``frame`` (clear of any arm)."""
    rng = np.random.default_rng(0)
    pts = rng.uniform((1.5, -0.5, 0.0), (2.5, 0.5, 1.0), size=(n_points, 3)).astype("<f4")
    msg = PointCloud2()
    msg.header.frame_id = frame
    msg.height = 1
    msg.width = n_points
    msg.fields = [
        PointField(name=axis, offset=4 * i, datatype=PointField.FLOAT32, count=1)
        for i, axis in enumerate("xyz")
    ]
    msg.point_step = 12
    msg.row_step = 12 * n_points
    msg.is_dense = True
    msg.data = pts.tobytes()
    return msg


def _wait_matched(node: Node, pub: Any, timeout_s: float) -> bool:
    deadline = time.monotonic() + timeout_s
    while pub.get_subscription_count() == 0 and time.monotonic() < deadline:
        rclpy.spin_once(node, timeout_sec=0.05)
    return bool(pub.get_subscription_count())


def run_joints(args: argparse.Namespace) -> None:
    """Stream the named joints at ~100 Hz until ended.

    In a process of its own, as on a robot: the thread that publishes a megabyte cloud can be
    held up, and a self-filter refuses a cloud whose joint samples are too far apart.
    """
    node = Node("cloud_transport_probe_joints")
    pub = node.create_publisher(JointState, args.joint_topic, 50)
    joints = JointState(name=list(args.joint), position=[0.0] * len(args.joint))
    matched = _wait_matched(node, pub, args.discovery_s)
    print(json.dumps({"role": "joints", "matched": matched}), flush=True)
    while True:
        joints.header.stamp = node.get_clock().now().to_msg()
        pub.publish(joints)
        time.sleep(0.01)


def _publish_clouds(
    node: Node, pub: Any, msg: PointCloud2, count: int, hz: float
) -> tuple[list[float], list[float]]:
    """Publish ``msg`` ``count`` times at ``hz``: each call's own ms, and its ms without a CPU."""
    period = 1.0 / hz
    calls_ms: list[float] = []
    cpu_wait_ms: list[float] = []
    next_t = time.monotonic()
    for _ in range(count):
        msg.header.stamp = node.get_clock().now().to_msg()
        t0 = time.monotonic()
        waited = _cpu_wait_s()
        pub.publish(msg)
        waited = _cpu_wait_s() - waited
        calls_ms.append((time.monotonic() - t0 - waited) * 1e3)
        cpu_wait_ms.append(waited * 1e3)
        next_t += period
        time.sleep(max(0.0, next_t - time.monotonic()))
    return calls_ms, cpu_wait_ms


def run_pub(args: argparse.Namespace) -> dict[str, Any]:
    """Publish ``count`` clouds at ``hz``, after ``warmup_s`` of uncounted ones."""
    node = Node("cloud_transport_probe_pub")
    reliability = (
        QoSReliabilityPolicy.RELIABLE if args.reliable else QoSReliabilityPolicy.BEST_EFFORT
    )
    # The sim sensor bridge's depth-cloud profile (sim_sensor_bridge.py, depth_qos).
    qos = QoSProfile(reliability=reliability, durability=QoSDurabilityPolicy.VOLATILE, depth=5)
    pub = node.create_publisher(PointCloud2, args.topic, qos)
    msg = _cloud(args.points, args.frame)
    _wait_matched(node, pub, args.discovery_s)
    time.sleep(0.2)
    warmup_ms, _ = _publish_clouds(
        node, pub, _cloud(args.points - 1, args.frame), round(args.warmup_s * args.hz), args.hz
    )
    calls_ms, cpu_wait_ms = _publish_clouds(node, pub, msg, args.count, args.hz)
    time.sleep(1.0)  # let a chain node finish its last cloud
    node.destroy_node()
    return {
        "role": "pub",
        "rmw": os.environ.get("RMW_IMPLEMENTATION", "(jazzy default: Fast-DDS)"),
        "fastdds_profile": os.environ.get("FASTRTPS_DEFAULT_PROFILES_FILE", ""),
        "sent": args.count,
        "bytes": len(msg.data),
        "hz": args.hz,
        "warmup_publish_ms_max": max(warmup_ms, default=0.0),
        "publish_ms_p50": _percentile(calls_ms, 50),
        "publish_ms_p99": _percentile(calls_ms, 99),
        "publish_ms_max": max(calls_ms),
        "cpu_wait_ms_max": max(cpu_wait_ms),
    }


def run_sub(args: argparse.Namespace) -> dict[str, Any]:
    """Count distinct clouds (by capture stamp) until ``count`` arrive or ``timeout_s``."""
    node = Node("cloud_transport_probe_sub")
    reliability = (
        QoSReliabilityPolicy.RELIABLE if args.reliable else QoSReliabilityPolicy.BEST_EFFORT
    )
    qos = QoSProfile(
        reliability=reliability, durability=QoSDurabilityPolicy.VOLATILE, depth=args.depth
    )
    stamps: set[int] = set()
    latency_ms: list[float] = []
    sizes: list[int] = []

    def on_cloud(msg: PointCloud2) -> None:
        if args.points is not None and msg.width != args.points:
            return  # a warm-up cloud
        stamp_ns = msg.header.stamp.sec * 1_000_000_000 + msg.header.stamp.nanosec
        stamps.add(stamp_ns)
        latency_ms.append((node.get_clock().now().nanoseconds - stamp_ns) / 1e6)
        sizes.append(len(msg.data))

    subscription = node.create_subscription(PointCloud2, args.topic, on_cloud, qos)
    print(json.dumps({"role": "sub", "ready": True}), flush=True)
    matched = False
    deadline = time.monotonic() + args.timeout_s
    while len(stamps) < args.count and time.monotonic() < deadline:
        if not matched and subscription.get_publisher_count():
            matched = True  # what a publisher sends before this is lost, whatever the transport
            print(json.dumps({"role": "sub", "matched": True}), flush=True)
        rclpy.spin_once(node, timeout_sec=0.05)
    node.destroy_node()
    return {
        "role": "sub",
        "received": len(stamps),
        "expected": args.count,
        "ratio": len(stamps) / args.count,
        "bytes_max": max(sizes, default=0),
        "latency_ms_p50": _percentile(latency_ms, 50),
        "latency_ms_p95": _percentile(latency_ms, 95),
        "latency_ms_max": max(latency_ms, default=float("nan")),
    }


def main() -> None:
    """CLI entry: ``pub`` or ``sub`` (one JSON result line on stdout), or ``joints``."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("role", choices=("pub", "sub", "joints"))
    parser.add_argument("--topic", default="/probe/cloud")
    parser.add_argument("--count", type=int, default=60)
    parser.add_argument("--reliable", action="store_true", help="RELIABLE instead of BEST_EFFORT")
    parser.add_argument(
        "--points", type=int, help="pub: default 233000, ~2.8 MB of xyz; sub: count only this size"
    )
    parser.add_argument("--warmup-s", type=float, default=0.0, help="pub: uncounted clouds first")
    parser.add_argument("--hz", type=float, default=4.0, help="pub: cloud rate")
    parser.add_argument("--frame", default="base_link", help="pub: the cloud's frame_id")
    parser.add_argument("--joint", nargs="*", default=[], help="joints: the names to stream")
    parser.add_argument("--joint-topic", default="/joint_states")
    parser.add_argument("--discovery-s", type=float, default=10.0)
    parser.add_argument("--depth", type=int, default=1, help="sub: KEEP_LAST depth")
    parser.add_argument("--timeout-s", type=float, default=60.0, help="sub: give up after")
    args = parser.parse_args()
    if args.role == "pub" and args.points is None:
        args.points = 233_000
    rclpy.init()
    try:
        if args.role == "joints":
            run_joints(args)
        result = run_pub(args) if args.role == "pub" else run_sub(args)
    finally:
        rclpy.try_shutdown()
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
