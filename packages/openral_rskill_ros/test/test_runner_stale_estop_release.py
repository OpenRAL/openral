"""The real ``RskillRunnerNode`` refuses an ``/openral/estop_cleared`` that predates a stop.

#847 review: a release sent before a newer ``/openral/estop`` and delivered after it must not
let the runner accept goals again. A release sooner than ``estop_reset_cooldown_s`` after the
runner's own last stop is refused; one after the cooldown is honoured.
"""

from __future__ import annotations

import os
import time

import pytest

pytestmark = pytest.mark.skipif(
    not os.environ.get("ROS_DISTRO"),
    reason="ROS_DISTRO not set — these tests require a sourced ROS 2 installation.",
)


def test_the_runner_refuses_a_release_inside_the_reset_cooldown() -> None:
    import rclpy
    from openral_rskill_ros.compose import compose_so100_runtime
    from std_msgs.msg import Empty

    rclpy.init()
    runtime = compose_so100_runtime()
    runner = runtime.skill_runner_node
    try:
        runner.set_parameters([rclpy.parameter.Parameter("estop_reset_cooldown_s", value=0.3)])
        runner._on_estop(Empty())
        runner._on_estop_cleared(Empty())
        assert runner._estop_latched, "a release right behind the stop un-latched the runner"
        time.sleep(0.35)
        runner._on_estop_cleared(Empty())
        assert not runner._estop_latched
    finally:
        runner.destroy_node()
        runtime.world_state_node.destroy_node()
        rclpy.shutdown()
