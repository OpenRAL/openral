"""A sim scene's carriers reach the kernel and the self-filter (#773, deploy_e2e).

``_scene_carrier_params`` turns a scene's ``link_attachments`` into the kernel's
``collision_carrier_links`` and the self-filter's ``carrier_contents_*`` params. The
contents gate reads base motion from TF under the octree's fixed frame: ``odom`` on a
mobile base, the base frame on a fixed one (which has no odom; a lookup there would fail
and drop the parked contents on every scan). Real manifests.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any

import pytest
from openral_core import RobotDescription, sim_scene_description

REPO_ROOT = Path(__file__).resolve().parents[2]
LAUNCH = REPO_ROOT / "packages/openral_rskill_ros/launch/deploy_e2e.launch.py"
FLOOR = {
    "shape": {"shape": "box", "half_extents_m": [0.12, 0.18, 0.005]},
    "origin_xyz_rpy": [0.37, 0.0, -0.42, 0.0, 0.0, 0.0],
}


@pytest.fixture(scope="module")
def launch_module() -> Any:
    """The real launch file, loaded by path — it is not an importable package."""
    for dep in ("launch", "launch_ros", "lifecycle_msgs", "openral_foxglove_bringup"):
        pytest.importorskip(dep, reason=f"{dep} is a module-level import of the launch file")
    spec = importlib.util.spec_from_file_location("deploy_e2e_launch_carriers", LAUNCH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["deploy_e2e_launch_carriers"] = module
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize(
    ("robot", "link", "frame"),
    [
        ("openamrobot_v2", "lift_carriage_link", "odom"),  # mobile: TF under odom
        ("openarm", "openarm_left_link1", "openarm_base"),  # fixed: its own base frame
    ],
)
def test_carriers_reach_the_kernel_and_the_self_filter(
    launch_module: Any, robot: str, link: str, frame: str
) -> None:
    options = {
        "link_attachments": [
            {"prim": "Tote", "link": link, "collision": [FLOOR], "contents_above_m": 0.1}
        ]
    }
    description = sim_scene_description(
        RobotDescription.from_yaml(str(REPO_ROOT / "robots" / robot / "robot.yaml")), options
    )
    links, contents = launch_module._scene_carrier_params(description, options)
    assert links == ["Tote"]
    assert contents["carrier_contents_links"] == ["Tote"]
    assert contents["carrier_contents_motion_frame"] == frame


def test_no_carrier_sets_nothing(launch_module: Any) -> None:
    description = RobotDescription.from_yaml(str(REPO_ROOT / "robots/openamrobot_v2/robot.yaml"))
    plain = {"link_attachments": [{"prim": "Tote", "link": "lift_carriage_link"}]}
    assert launch_module._scene_carrier_params(description, plain) == ([], {})


def test_the_tracker_gets_only_this_robots_carrier_boxes(
    launch_module: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Issue #844: the tracker's ``carrier_support_*`` honour each entry's ``robot``."""
    mine = {"prim": "Tote", "link": "lift_carriage_link", "collision": [FLOOR]}
    options = {
        "link_attachments": [
            {**mine, "robot": "amr_a", "contents_above_m": 0.05},
            {**mine, "robot": "amr_b", "link": "other_link", "contents_above_m": 0.05},
        ]
    }
    monkeypatch.setenv("OPENRAL_SCENE_ROBOT", "amr_a")
    params = launch_module._tracker_carrier_support(options)
    assert params["carrier_support_frames"] == ["lift_carriage_link"]
    assert params["carrier_support_boxes"] == [0.37, 0.0, -0.42, 0.0, 0.0, 0.0, 0.12, 0.18, 0.005]
    # The bridge learns where the rim is, per carrier link.
    assert launch_module._scene_carrier_params(
        sim_scene_description(
            RobotDescription.from_yaml(str(REPO_ROOT / "robots/openamrobot_v2/robot.yaml")),
            options,
        ),
        options,
    )[1]["carrier_contents_above_m"] == [0.05]
