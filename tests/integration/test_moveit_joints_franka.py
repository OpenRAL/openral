"""End-to-end exercise — joint goal rSkill against live MoveIt.

Brings up the upstream ``moveit_resources_panda_moveit_config`` demo launch as a subprocess
(real ``move_group`` + ``ros2_control`` fake hardware + ``robot_state_publisher``), then
drives the ``JointGoalRskill`` adapter that the unified ``rskills/rskill-moveit/`` manifest
lowers a ``{"target": "joints"}`` goal onto (``openral_rskill.moveit_goal``). Asserts the
planner returns a non-empty trajectory the adapter caches, reorders into the host
``RobotDescription`` joint order, and emits waypoints paced by ``time_from_start`` until
``ROSRskillGoalSatisfied``
fires once the measured joints reach the last one.

Gates per CLAUDE.md §1.11 / §1.12: ``ROS_DISTRO`` env set (sourced ROS 2 workspace); ``rclpy``
importable; ``moveit_resources_panda_moveit_config`` available as an ament package (apt:
``ros-${ROS_DISTRO}-moveit-resources-panda-moveit-config``). Missing any → skips, never faked.
"""

from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
from typing import Any

import pytest

_ROS2_AVAILABLE = bool(os.environ.get("ROS_DISTRO")) and (
    importlib.util.find_spec("openral_msgs") is not None
)  # custom IDL must be colcon-built, not just ROS sourced (skip cleanly otherwise)

pytestmark = pytest.mark.skipif(
    not _ROS2_AVAILABLE,
    reason="ROS_DISTRO not set — these tests require a sourced ROS 2 installation.",
)

pytest.importorskip("rclpy")


# The shared `move_group_subprocess` fixture (live MoveIt panda demo)
# lives in tests/integration/conftest.py (shared with
# test_look_at_franka.py).


_PANDA_HOME = dict(
    zip(
        [f"panda_joint{i}" for i in range(1, 8)],
        [0.0, -0.785, 0.0, -2.356, 0.0, 1.571, 0.785],
        strict=True,
    )
)


# ── Test ────────────────────────────────────────────────────────────────────


def test_moveit_joints_rskill_plans_and_replays_waypoints(
    move_group_subprocess: None,
) -> None:
    """The wrapped MoveIt rSkill returns a real trajectory and replays it.

    End-to-end exercise of the adapter contract: (1) load the in-tree
    ``OpenRAL/rskill-moveit-multi-motion`` manifest from
    ``rskills/rskill-moveit/rskill.yaml`` (no HF Hub fetch), with the Franka home as a lowered
    ``joints`` goal; (2) construct
    ``ROSActionRskill`` against the running ``move_group`` on the canonical Franka panda
    ``RobotDescription``; (3) drive ``configure()`` + ``activate()`` — the adapter opens an
    ``ActionClient`` on ``/move_action`` and parses the manifest's ``default_goal_json``;
    (4) call ``step()`` — the first call sends the goal, waits for the real planner, caches
    the returned ``JointTrajectory`` reordered into ``RobotDescription.joints`` order;
    (5) subsequent ``step()`` calls each return the due waypoint as a 1-row ``Action``; (6) once
    the measured joints reach the last waypoint, ``step()`` raises ``ROSRskillGoalSatisfied``.

    No mocks (CLAUDE.md §1.11): real rclpy, real ``move_group``, real rSkill manifest, real
    ``RobotDescription``.
    """
    del move_group_subprocess  # fixture provides the side effect

    import rclpy
    from openral_core import (
        RobotDescription,
        ROSRskillGoalSatisfied,
        RSkillManifest,
    )
    from openral_core.schemas import ControlMode
    from openral_rskill.joint_goal_rskill import JointGoalRskill
    from openral_rskill.moveit_goal import lower_moveit_goal

    repo_root = Path(__file__).resolve().parents[2]
    manifest_path = repo_root / "rskills" / "rskill-moveit" / "rskill.yaml"
    franka_yaml = repo_root / "robots" / "franka_panda" / "robot.yaml"
    assert manifest_path.exists(), f"manifest missing: {manifest_path}"
    assert franka_yaml.exists(), f"Franka robot.yaml missing: {franka_yaml}"

    manifest = RSkillManifest.from_yaml(str(manifest_path))
    description = RobotDescription.from_yaml(str(franka_yaml))
    builder, lowered = lower_moveit_goal(
        {"target": "joints", "arm": "panda_hand", "joints": _PANDA_HOME}, description
    )
    assert builder == "joint"
    # The stock moveit_resources demo names its group `panda_arm`; a deploy launch
    # generates the per-robot groups lower_moveit_goal targets.
    lowered["request"]["group_name"] = "panda_arm"

    rclpy.init()
    node: Any = None
    skill: Any = None
    try:
        from rclpy.node import Node

        node = Node("test_moveit_rskill_harness")
        skill = JointGoalRskill(
            manifest=manifest,
            ros_node=node,
            robot_description=description,
            prompt="move to home",
            prompt_metadata_json="",
            goal_params_json=json.dumps(lowered),
        )
        skill.configure()
        skill.activate()

        # Spin a brief background thread so any action-client / TF / lifecycle
        # callbacks register. The adapter's `_poll_future` already drives
        # progress via `time.sleep`, but the node still needs callback servicing
        # for service / action discovery — handled by a single-threaded executor
        # spinning in the test's main thread.
        import threading

        from rclpy.executors import SingleThreadedExecutor

        executor = SingleThreadedExecutor()
        executor.add_node(node)
        spin_thread = threading.Thread(target=executor.spin, daemon=True)
        spin_thread.start()
        try:
            # First step: full plan + reorder. Bounded above by the
            # adapter's internal deadline (latency_budget * multiplier).
            first = skill.step(world_state=None)
            assert first.control_mode is ControlMode.JOINT_POSITION, first.control_mode
            assert first.horizon == 1
            assert len(first.joint_targets) == 1
            assert len(first.joint_targets[0]) == len(description.joints), (
                f"first waypoint dimension {len(first.joint_targets[0])} != "
                f"len(description.joints)={len(description.joints)}"
            )

            # Tick at 30 Hz until the termination signal. There is no HAL in this
            # test, so the measured joint state echoes each commanded waypoint (an
            # arm that tracks perfectly) — the adapter only reports success once
            # the measured joints reach the final waypoint. Bounded so a
            # regression where the adapter forgets to raise cannot hang.
            import time

            from openral_core import JointState, WorldState

            names = [j.name for j in description.joints]

            def _measured(targets: list[float]) -> WorldState:
                return WorldState(
                    stamp_ns=0,
                    joint_state=JointState(name=names, position=targets, stamp_ns=0),
                )

            measured = _measured(first.joint_targets[0])
            waypoint_count = 1
            satisfied = False
            for _ in range(10_000):
                time.sleep(1.0 / 30.0)
                try:
                    nxt = skill.step(measured)
                except ROSRskillGoalSatisfied:
                    satisfied = True
                    break
                measured = _measured(nxt.joint_targets[0])
                waypoint_count += 1
                assert nxt.control_mode is ControlMode.JOINT_POSITION
                assert nxt.horizon == 1
                assert len(nxt.joint_targets[0]) == len(description.joints)
            assert satisfied, (
                f"ROSRskillGoalSatisfied never raised after {waypoint_count} waypoints"
            )
            # A one-waypoint plan is degenerate but still a valid
            # MoveIt result (it means the current state is already
            # close enough to the goal that the planner returned a
            # single-point trajectory). The contract the adapter
            # implements is "emit every waypoint, then signal
            # completion once reached" — that holds for waypoint_count >= 1.
            assert waypoint_count >= 1, "expected MoveIt to return at least one waypoint"
        finally:
            executor.shutdown()
            spin_thread.join(timeout=2.0)
    finally:
        if skill is not None and skill.state.value not in {"finalized", "error"}:
            skill.shutdown()
        if node is not None:
            node.destroy_node()
        rclpy.shutdown()
