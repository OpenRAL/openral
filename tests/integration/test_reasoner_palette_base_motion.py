"""The reasoner does not offer navigation on a real base whose twist skips the safety kernel.

Gated on ``OPENRAL_TEST_ROS_LIVE=1`` like ``test_reasoner_palette_slot_state_subset.py``.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[2]
_NAV2 = "OpenRAL/rskill-nav2-mobile_base-navigate_to_pose"


@pytest.mark.skipif(
    not os.getenv("OPENRAL_TEST_ROS_LIVE"),
    reason="live rclpy node construction — set OPENRAL_TEST_ROS_LIVE=1 and source "
    "install/setup.bash first.",
)
@pytest.mark.parametrize(
    ("hal_mode", "refusal", "opened_later", "offered"),
    [
        ("real", "", False, True),
        ("real", "the kernel would not see it", False, False),
        ("real", "the kernel would not see it", True, False),
        ("real", None, False, False),  # nothing said that the twist is routed
        ("sim", None, False, True),
    ],
)
def test_navigation_is_offered_only_when_the_deploy_allows_it(
    tmp_path: Path, hal_mode: str, refusal: str | None, opened_later: bool, offered: bool
) -> None:
    rclpy = pytest.importorskip("rclpy")
    pytest.importorskip("openral_msgs.msg")
    from geometry_msgs.msg import Twist
    from openral_reasoner_ros import ReasonerNode
    from std_msgs.msg import Empty

    from tests.integration.fakes.fake_llm import FakeToolUseClient

    (tmp_path / "nav2").symlink_to(_REPO_ROOT / "rskills" / "rskill-nav2-navigate-to-pose")
    params = {
        "robot_yaml": _REPO_ROOT / "robots" / "openamrobot_v2" / "robot.yaml",
        "grasp_target_voxel_m": 0.05,
        "rskill_search_paths": f"[{tmp_path}]",
        "hal_mode": hal_mode,
    }
    if refusal is not None:
        params["base_motion_refusal"] = f"'{refusal}'"
    args = ["--ros-args", *(a for k, v in params.items() for a in ("-p", f"{k}:={v}"))]
    rclpy.init(args=args)
    try:
        # The palette takes any topic under the action's name as "the server is advertised".
        platform = rclpy.create_node("platform_nav2")
        platform.create_publisher(Twist, "/navigate_to_pose/_action/feedback", 1)
        reasoner = ReasonerNode(tick_hz=2.0, client=FakeToolUseClient(responses=[]))
        rclpy.spin_once(reasoner, timeout_sec=1.0)
        reasoner.trigger_configure()
        if opened_later:
            reasoner.set_parameters([rclpy.parameter.Parameter("base_motion_refusal", value="")])
            reasoner._on_skill_registry_changed(Empty())
        ids = set(reasoner._palette.execute_rskill_ids)
        reasoner.trigger_cleanup()
        reasoner.destroy_node()
        platform.destroy_node()
    finally:
        rclpy.shutdown()
    assert (_NAV2 in ids) is offered
