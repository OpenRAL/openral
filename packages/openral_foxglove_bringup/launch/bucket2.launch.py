#!/usr/bin/env python3
"""Launch file for the Bucket-2 converter node.

Spawns ``bucket2_markers`` — a read-only converter that re-publishes
``openral_msgs/OccupancyVoxels`` as a standard ROS visualization type so
Foxglove renders it natively without any TypeScript extension.

Output topic (added to the Bucket-1 allowlist in ``topics.py``):
  /openral/world_voxels_cloud        — sensor_msgs/PointCloud2

This launch pairs with ``foxglove.launch.py`` but does not include it;
compose them with ``IncludeLaunchDescription`` or run them together
with ``ros2 launch`` as separate processes.

Run:
    uv run python "$(which ros2)" launch openral_foxglove_bringup bucket2.launch.py
"""

from __future__ import annotations

import os

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from openral_core.dds_loopback import bind_launch_graph


def generate_launch_description() -> LaunchDescription:
    """Bucket-2 converter node launch."""
    bind_launch_graph(os.environ, launch="bucket2")
    args = [
        DeclareLaunchArgument(
            "use_sim_time",
            default_value="false",
            description=(
                "Set true when a /clock is published (deploy-sim) "
                "so marker/cloud timestamps align with sim time."
            ),
        ),
    ]

    use_sim_time = LaunchConfiguration("use_sim_time")

    converter = Node(
        package="openral_foxglove_bringup",
        executable="bucket2_markers",
        name="openral_bucket2_markers",
        output="screen",
        parameters=[{"use_sim_time": use_sim_time}],
    )

    return LaunchDescription([*args, converter])
