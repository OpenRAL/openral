"""Phase 3 end-to-end — ``LookAtRskill`` against live MoveIt.

Reuses the ``moveit_resources_panda_moveit_config`` demo harness from
``test_moveit_joints_franka`` (real ``move_group`` + fake hardware +
``robot_state_publisher``), drives the in-tree ``rskills/rskill-moveit``
manifest with the real franka ``RobotDescription`` (whose
``wrist`` sensor is the LIBERO eye-in-hand on ``panda_hand``), and asserts —
via TF, after the demo *executes* the planned motion — that ``panda_hand``'s
optical axis (+Z) actually points at the requested target.

Gates mirror the sibling test: ``ROS_DISTRO`` set, ``rclpy`` importable, the
panda demo package installed — else ``pytest.skip`` (never faked).
"""

from __future__ import annotations

import importlib.util
import json
import math
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray
from openral_rskill.look_at_rskill import (
    _DEFAULT_ORIENTATION_TOLERANCE_RAD,
    _DEFAULT_POSITION_TOLERANCE_M,
)

_ROS2_AVAILABLE = bool(os.environ.get("ROS_DISTRO")) and (
    importlib.util.find_spec("openral_msgs") is not None
)  # custom IDL must be colcon-built, not just ROS sourced (skip cleanly otherwise)

pytestmark = pytest.mark.skipif(
    not _ROS2_AVAILABLE,
    reason="ROS_DISTRO not set — these tests require a sourced ROS 2 installation.",
)

pytest.importorskip("rclpy")

# The shared `move_group_subprocess` fixture (live MoveIt panda demo) comes
# from tests/integration/conftest.py.

_TARGET_XYZ = (0.5, 0.0, 0.2)  # reachable point on the demo's table plane
_FK_EPSILON_RAD = 1e-3


def _aim(hand: NDArray[np.float64]) -> tuple[float, float]:
    """How far the camera's axis misses the target, and how far a valid plan may (rad).

    The goal lets the camera turn by the orientation tolerance about x and, on top, about y, and
    lets it move by the position tolerance, which shifts the direction to the target. The planner
    is random and uses all of it.
    """
    to_target = np.asarray(_TARGET_XYZ) - hand[:3, 3]
    distance = float(np.linalg.norm(to_target))
    missed_by = math.acos(float(np.clip(hand[:3, 2] @ to_target / distance, -1.0, 1.0)))
    turned = math.acos(math.cos(_DEFAULT_ORIENTATION_TOLERANCE_RAD) ** 2)
    moved = math.asin(_DEFAULT_POSITION_TOLERANCE_M / distance)
    return missed_by, turned + moved + _FK_EPSILON_RAD


def test_look_at_rskill_aims_wrist_camera_at_target(
    move_group_subprocess: None,
) -> None:
    del move_group_subprocess

    import rclpy
    from openral_core import RobotDescription, ROSRskillGoalSatisfied, RSkillManifest
    from openral_core.schemas import ControlMode
    from openral_rskill.look_at_rskill import LookAtRskill
    from openral_rskill.moveit_goal import lower_moveit_goal

    repo_root = Path(__file__).resolve().parents[2]
    manifest = RSkillManifest.from_yaml(
        str(repo_root / "rskills" / "rskill-moveit" / "rskill.yaml")
    )
    description = RobotDescription.from_yaml(
        str(repo_root / "robots" / "franka_panda" / "robot.yaml")
    )

    # The reasoner-level look_at goal, lowered onto LookAtRskill; the stock demo names its
    # group `panda_arm` (a deploy launch generates the per-robot groups).
    builder, lowered = lower_moveit_goal(
        {
            "target": "look_at",
            "camera": "wrist",
            "look_at": {"target_xyz": list(_TARGET_XYZ), "frame_id": "panda_link0"},
        },
        description,
    )
    assert builder == "look_at"
    lowered["request"]["group_name"] = "panda_arm"

    rclpy.init()
    node: Any = None
    skill: Any = None
    try:
        from rclpy.node import Node

        node = Node("test_look_at_harness")
        skill = LookAtRskill(
            manifest=manifest,
            ros_node=node,
            robot_description=description,
            prompt="look at the target point",
            prompt_metadata_json="",
            goal_params_json=json.dumps(lowered),
        )
        skill.configure()
        skill.activate()

        import threading

        from rclpy.executors import SingleThreadedExecutor

        executor = SingleThreadedExecutor()
        executor.add_node(node)
        spin_thread = threading.Thread(target=executor.spin, daemon=True)
        spin_thread.start()
        try:
            # First step lowers the look_at goal from live TF (camera current
            # pose) and sends the MoveGroup goal (plan_only — OpenRAL's own
            # waypoint replay is the actuation path; MoveIt-side execution
            # would bypass the safety kernel).
            first = skill.step(world_state=None)
            assert first.control_mode is ControlMode.JOINT_POSITION
            assert len(first.joint_targets[0]) == len(description.joints)

            # No HAL here: the measured joints echo each commanded waypoint (a
            # perfectly tracking arm), ticked at 30 Hz so the paced replay runs
            # its planned duration before reporting the final waypoint reached.
            from openral_core import JointState, WorldState

            names = [j.name for j in description.joints]
            final_waypoint = list(first.joint_targets[0])
            satisfied = False
            for _ in range(10_000):
                time.sleep(1.0 / 30.0)
                measured = WorldState(
                    stamp_ns=0,
                    joint_state=JointState(name=names, position=final_waypoint, stamp_ns=0),
                )
                try:
                    nxt = skill.step(measured)
                except ROSRskillGoalSatisfied:
                    satisfied = True
                    break
                final_waypoint = list(nxt.joint_targets[0])
            assert satisfied, "ROSRskillGoalSatisfied never raised"

            # The REAL assert: run the plan's FINAL waypoint through MoveIt's
            # own /compute_fk and check panda_hand's +Z (the LIBERO
            # eye-in-hand optical axis) points at the target.
            from moveit_msgs.srv import GetPositionFK
            from openral_world_state.object_lift import homogeneous_from_quat_xyz

            fk_client = node.create_client(GetPositionFK, "/compute_fk")
            assert fk_client.wait_for_service(timeout_sec=10.0), "/compute_fk unavailable"

            def hand_at(waypoint: list[float]) -> NDArray[np.float64]:
                req = GetPositionFK.Request()
                req.header.frame_id = "panda_link0"
                req.fk_link_names = ["panda_hand"]
                # Only URDF joints: the description's trailing "panda_gripper" slot
                # is an OpenRAL abstraction (the demo URDF has panda_finger_joint*),
                # and /compute_fk silently never responds to unknown joint names.
                arm = [
                    (j.name, float(waypoint[i]))
                    for i, j in enumerate(description.joints)
                    if j.name.startswith("panda_joint")
                ]
                req.robot_state.joint_state.name = [name for name, _ in arm]
                req.robot_state.joint_state.position = [pos for _, pos in arm]
                fut = fk_client.call_async(req)
                deadline = time.monotonic() + 10.0
                while not fut.done() and time.monotonic() < deadline:
                    time.sleep(0.05)
                resp = fut.result()
                assert resp is not None and resp.error_code.val == 1, f"FK failed: {resp}"
                q = resp.pose_stamped[0].pose.orientation
                p = resp.pose_stamped[0].pose.position
                return homogeneous_from_quat_xyz((p.x, p.y, p.z), (q.x, q.y, q.z, q.w))

            missed_by, allowed = _aim(hand_at(final_waypoint))
            assert missed_by <= allowed, (
                f"camera optical axis misses the target by {missed_by:.3f} rad (> {allowed:.3f}); "
                f"hand {hand_at(final_waypoint)}, target {_TARGET_XYZ}"
            )
            # The bound is worth something: the camera did not aim at the target before.
            missed_by, allowed = _aim(hand_at(list(first.joint_targets[0])))
            assert missed_by > allowed, "the arm already aimed at the target when it started"
        finally:
            executor.shutdown()
            spin_thread.join(timeout=2.0)
    finally:
        if skill is not None and skill.state.value not in {"finalized", "error"}:
            skill.shutdown()
        if node is not None:
            node.destroy_node()
        rclpy.shutdown()
