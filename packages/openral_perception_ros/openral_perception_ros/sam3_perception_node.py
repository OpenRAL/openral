#!/usr/bin/env python3
"""One process, one SAM 3: the detector node and the segmenter node side by side.

Hosts a ``ros_image_detector_node`` (the SAM 3 locator, optionally with its
continuous leg on) and, when asked, a ``segmenter_node`` (the SAM 3 point
segmenter) on one ``MultiThreadedExecutor``. Both backends take their model from
the process-wide SAM 3 cache (``openral_runner...sam3_shared``), so the robot
holds one CUDA context and one copy of the SAM 3 backbone instead of three
processes' worth. ``deploy_e2e`` launches it in place of the separate detector,
locator and segmenter processes when all three are SAM 3 on the same weights.

Each node keeps its own lifecycle (the segmenter still starts INACTIVE in station
mode); a segmenter deactivate only drops its reference on the shared model.

Usage::

    sam3_perception_node.py --detector-node <name> [--segmenter-node <name>]
        --ros-args --params-file <yaml keyed by node name>
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence

__all__ = ["main", "parse_node_names"]


def parse_node_names(argv: Sequence[str]) -> argparse.Namespace:
    """The node names this process hosts, from its non-ROS arguments.

    Example:
        >>> ns = parse_node_names(["--detector-node", "loc", "--segmenter-node", "seg"])
        >>> ns.detector_node, ns.segmenter_node
        ('loc', 'seg')
        >>> parse_node_names(["--detector-node", "loc"]).segmenter_node is None
        True
    """
    parser = argparse.ArgumentParser(prog="sam3_perception_node.py")
    parser.add_argument("--detector-node", required=True)
    parser.add_argument("--segmenter-node", default=None)
    return parser.parse_args(list(argv))


def main(args: Sequence[str] | None = None) -> None:
    """Entry point: init ROS, spin both nodes on one executor, shut down cleanly."""
    import sys

    import rclpy
    from openral_observability.rclpy_spin import spin_executor_until_shutdown
    from rclpy.executors import MultiThreadedExecutor
    from rclpy.utilities import remove_ros_args

    from openral_perception_ros.ros_image_detector_node import make_detector_node
    from openral_perception_ros.segmenter_node import make_segmenter_node

    argv = list(sys.argv if args is None else args)
    names = parse_node_names(remove_ros_args(argv)[1:])
    rclpy.init(args=argv)
    nodes = [make_detector_node(names.detector_node)]
    if names.segmenter_node:
        nodes.append(make_segmenter_node(names.segmenter_node))
    # Three threads: the segmenter's service waits on a Condition for a frame its
    # image callbacks (their own group) deliver, while the detector keeps serving.
    executor = MultiThreadedExecutor(num_threads=3)
    for node in nodes:
        executor.add_node(node)
    try:
        try:
            spin_executor_until_shutdown(executor)  # quiet on the SIGINT shutdown race
        finally:
            executor.shutdown()
            for node in nodes:
                node.destroy_node()
    finally:
        rclpy.try_shutdown()  # idempotent — no-op if context already shut down


if __name__ == "__main__":
    main()
