#!/usr/bin/env python3
"""Opt-in MCAP bag recorder scoped to the Bucket-1 topic allowlist.

Records only the topics that the read-only Foxglove bridge exposes, so a
recorded session can be replayed offline in Foxglove (File > Open Local File
→ ``*.mcap``).

Usage::

    ros2 launch openral_foxglove_bringup record.launch.py
    ros2 launch openral_foxglove_bringup record.launch.py output_dir:=my_session
    ros2 launch openral_foxglove_bringup record.launch.py use_sim_time:=true

Read-only — publishes/commands nothing. Scope mirrors the Bucket-1 allowlist:
safety/e-stop/action topics (``/openral/estop``, ``/openral/safe_action``,
``/openral/candidate_action``, ``/openral/failure/*``) are absent and never
recorded.

Regex semantics: ``ros2 bag record -e`` uses Python ``re.search`` (partial
match), while ``foxglove_bridge``'s ``topic_whitelist`` uses
``std::regex_match`` (full-string). A pattern like ``r"/map"`` can therefore
also match ``/something/map_thing`` under ``-e`` — verify the recorded bag
captures no unexpected topics. Patterns avoid wildcards on security-sensitive
prefixes.
"""

from __future__ import annotations

import os
import time

from launch import Condition, LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess
from launch.conditions import IfCondition, UnlessCondition
from launch.substitutions import LaunchConfiguration
from openral_core.dds_loopback import bind_launch_graph
from openral_foxglove_bringup.topics import BUCKET1_TOPIC_WHITELIST


def generate_launch_description() -> LaunchDescription:
    """Opt-in MCAP recorder for the Bucket-1 allowlist."""
    bind_launch_graph(os.environ, launch="record")
    args = [
        DeclareLaunchArgument(
            "output_dir",
            default_value=f"openral_foxglove_mcap_{time.strftime('%Y%m%dT%H%M%S')}",
            description=(
                "Output directory for the MCAP bag; the default carries the start time. "
                "A path given here is used as it is, and ros2 bag record refuses one "
                "that already exists."
            ),
        ),
        DeclareLaunchArgument(
            "use_sim_time",
            default_value="false",
            description=(
                "Set true when a /clock is published (deploy-sim) so "
                "bag timestamps align with sim time and the replay scrubber "
                "matches the original session. Nothing is recorded until the first /clock."
            ),
        ),
    ]

    output_dir = LaunchConfiguration("output_dir")

    # ``ros2 bag record -e`` expects one OR-ed pattern; patterns come from the
    # single source of truth in ``topics.py``, never edited here.
    _regex_alternation = "|".join(BUCKET1_TOPIC_WHITELIST)

    def recorder(clock: list[str], condition: Condition) -> ExecuteProcess:
        return ExecuteProcess(
            cmd=[
                "ros2",
                "bag",
                "record",
                "--storage",
                "mcap",  # -s mcap: Foxglove's native format for offline replay
                "--output",
                output_dir,
                "--regex",
                _regex_alternation,
                *clock,
            ],
            output="screen",
            name="openral_mcap_recorder",
            condition=condition,
        )

    use_sim_time = LaunchConfiguration("use_sim_time")
    return LaunchDescription(
        [
            *args,
            recorder([], UnlessCondition(use_sim_time)),
            recorder(["--use-sim-time"], IfCondition(use_sim_time)),
        ]
    )
