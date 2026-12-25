"""The reasoner does not offer navigation on a real base whose twist skips the safety kernel.

Gated on ``OPENRAL_TEST_ROS_LIVE=1`` like ``test_reasoner_palette_slot_state_subset.py``.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[2]
_NAV2 = "OpenRAL/rskill-nav2-mobile_base-navigate_to_pose"


@pytest.mark.skipif(
    not os.getenv("OPENRAL_TEST_ROS_LIVE"),
    reason="live rclpy node construction — set OPENRAL_TEST_ROS_LIVE=1 and source "
    "install/setup.bash first.",
)
@pytest.mark.parametrize("found_in", ["search paths", "installed skills"])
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
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    hal_mode: str,
    refusal: str | None,
    opened_later: bool,
    offered: bool,
    found_in: str,
    capfd: pytest.CaptureFixture[str],
) -> None:
    rclpy = pytest.importorskip("rclpy")
    pytest.importorskip("openral_msgs.msg")
    from geometry_msgs.msg import Twist
    from openral_core import RobotDescription, RSkillManifest
    from openral_reasoner_ros import ReasonerNode
    from openral_rskill import loader
    from std_msgs.msg import Empty

    from tests.integration.fakes.fake_llm import FakeToolUseClient

    robot_yaml = _REPO_ROOT / "robots" / "openamrobot_v2" / "robot.yaml"
    params = {"robot_yaml": robot_yaml, "grasp_target_voxel_m": 0.05, "hal_mode": hal_mode}
    skill = _REPO_ROOT / "rskills" / "rskill-nav2-navigate-to-pose"
    registry = tmp_path / "rskills.json"
    monkeypatch.setattr(loader, "DEFAULT_REGISTRY_PATH", registry)
    monkeypatch.setenv("OPENRAL_RSKILLS", _NAV2)
    if found_in == "search paths":
        (tmp_path / "nav2").symlink_to(skill)
        params["rskill_search_paths"] = f"[{tmp_path}]"
    else:
        manifest = RSkillManifest.from_yaml(str(skill / "rskill.yaml"))
        entry = loader.InstalledRSkillEntry(
            repo_id=manifest.name,
            version=manifest.version,
            revision=None,
            local_dir=str(skill),
            manifest_path=str(skill / "rskill.yaml"),
            license=str(manifest.license),
            role=str(manifest.role),
            embodiment_tags=list(manifest.embodiment_tags),
            installed_at="2026-12-01T00:00:00+00:00",
        )
        registry.write_text(json.dumps([entry.model_dump(mode="json")]))
    if refusal is not None:
        params["base_motion_refusal"] = f"'{refusal}'"
    args = ["--ros-args", *(a for k, v in params.items() for a in ("-p", f"{k}:={v}"))]
    rclpy.init(args=args)
    try:
        # The palette takes any topic under the action's name as "the server is advertised".
        platform = rclpy.create_node("platform_nav2")
        platform.create_publisher(Twist, "/navigate_to_pose/_action/feedback", 1)
        reasoner = ReasonerNode(
            tick_hz=2.0,
            client=FakeToolUseClient(responses=[]),
            robot_capabilities=RobotDescription.from_yaml(str(robot_yaml)).capabilities,
        )
        advertised = "/navigate_to_pose/_action/feedback"
        deadline = time.monotonic() + 20.0
        while advertised not in dict(reasoner.get_topic_names_and_types()):
            assert time.monotonic() < deadline, "the reasoner does not see the Nav2 topic"
            rclpy.spin_once(reasoner, timeout_sec=0.05)
        reasoner.trigger_configure()
        if opened_later:
            reasoner.set_parameters([rclpy.parameter.Parameter("base_motion_refusal", value="")])
        if opened_later or found_in == "installed skills":
            reasoner._on_skill_registry_changed(Empty())
        ids = set(reasoner._palette.execute_rskill_ids)
        reasoner.trigger_cleanup()
        reasoner.destroy_node()
        platform.destroy_node()
    finally:
        rclpy.shutdown()
    assert (_NAV2 in ids) is offered
    logged = "".join(capfd.readouterr())
    assert (f"{_NAV2!r}: {refusal}" in logged or not refusal) and "is not installed" not in logged
