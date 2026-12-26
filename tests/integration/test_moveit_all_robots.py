"""Every robot plans with a real ``move_group`` on the model generated from its own manifest.

No per-robot MoveIt package: ``openral_core.moveit_config`` builds the URDF, SRDF,
kinematics and joint limits; this test starts ``move_group`` on them (OMPL, the deploy
launch's adapters, plan-only), publishes ``/joint_states`` at a collision-free start state
and sends plan-only ``MoveGroup`` goals per planning group:

- every chain group: a joint goal to a random valid configuration of its joints;
- every end-effector group: also a pose goal for its tip link at the FK pose
  (``/compute_fk``) of another one (position only under six DoF, as its KDL solver is).
  A camera group gets no pose goal: a camera's goal is a look-at, not its mount's pose;
- every camera group that can aim (two joints or more): a look-at tilting its view. A camera
  whose mount the skill reads from TF at run time is planned with an identity mount (the
  camera on its parent link): planning is checked, not the live skill's TF-based goal;
- ``openral_home``: a joint goal to ``arms_down_pose``; ``openral_all``: a joint goal over all of
  its joints, through the skill when they lower to it, else sent to it directly.

Goals go through rskill-moveit's lowering (``lower_moveit_goal``), and the group it picks
must be the one under test. A camera group's joint goal is sent directly (the skill sends
cameras look-ats only).

Each goal's MoveIt error code and the seconds it took are printed as a table (``pytest -s``).
Robots with no model are ``tests/unit/test_moveit_config.py::EXPECTED_NO_MODEL``.

Gates: ROS 2 sourced, ``rclpy`` / ``moveit_msgs`` importable and ``moveit_ros_move_group``
installed; otherwise it skips. Runs ``move_group`` in its own process group on a private
``ROS_DOMAIN_ID`` with ``ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST`` and kills it after.
"""

from __future__ import annotations

import contextlib
import functools
import json
import math
import os
import random
import signal
import subprocess
import threading
import time
import xml.etree.ElementTree as ET
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
import yaml

from tests.integration._ros_pkg import ros_pkg_available
from tests.unit.test_moveit_config import _ROBOTS, EXPECTED_NO_MODEL, _all_robots

pytestmark = pytest.mark.skipif(
    not os.environ.get("ROS_DISTRO") or not ros_pkg_available("moveit_ros_move_group"),
    reason="needs a sourced ROS 2 with MoveIt (moveit_ros_move_group)",
)
pytest.importorskip("rclpy")
pytest.importorskip("moveit_msgs")

#: Seconds OMPL may plan one goal. This test asks whether a goal can be planned, not how fast
#: the machine is: with the skill's 5 s, R1 Pro's ``head`` (its four torso joints, which swing
#: both arms) timed out on a busy runner. OMPL stops at its first path, so only a slow plan
#: uses more. Measured on a loaded 4-core machine: median 2-3 s, up to 12 s.
PLANNING_TIME_S = 30.0
#: Random configurations tried before a group is declared to have no valid one.
SAMPLE_TRIES = 200
#: Goals tried per group and goal type before it counts as failed (OMPL is randomized).
GOAL_TRIES = 2
#: OMPL's motion-check resolution, a fraction of the group's joint-space extent (MoveIt's
#: default 0.005). A torso joint swings a whole arm: at the default, R1 Pro's plans pass
#: OMPL and then fail ``ValidateSolution`` (finger through torso between checked states).
LONGEST_VALID_SEGMENT_FRACTION = 0.0005
#: ``MoveItErrorCodes.SUCCESS``.
SUCCESS = 1

_OMPL: dict[str, object] = {
    "planning_plugins": ["ompl_interface/OMPLPlanner"],
    "request_adapters": [
        f"default_planning_request_adapters/{a}"
        for a in (
            "ResolveConstraintFrames",
            "ValidateWorkspaceBounds",
            "CheckStartStateBounds",
            "CheckStartStateCollision",
        )
    ],
    "response_adapters": [
        f"default_planning_response_adapters/{a}"
        for a in ("AddTimeOptimalParameterization", "ValidateSolution")
    ],
}


@dataclass
class _Joint:
    name: str
    lower: float
    upper: float


@dataclass
class _Model:
    root: str
    joints: dict[str, _Joint]  # every movable, non-mimic URDF joint (what /joint_states carries)
    groups: dict[str, list[str]]  # SRDF group -> its movable joints
    tips: dict[str, str]  # end-effector chain group -> tip link (camera groups: no pose goal)
    position_only: set[str]
    home: dict[str, float]
    desc: Any  # the RobotDescription the model was generated from


def _model(name: str, mesh_dir: Path) -> tuple[_Model, dict[str, Any]]:
    """The generated model of robot ``name`` and ``move_group``'s parameters for it."""
    from openral_core.moveit_config import (
        MOVEIT_HOME_GROUP,
        moveit_kinematics,
        moveit_planning_params,
    )
    from openral_core.urdf_joints import parse_urdf_joints

    from tests.unit.test_moveit_config import _generate

    try:
        desc, urdf, srdf = _generate(name, mesh_dir)
    except pytest.skip.Exception:
        # Only a remote (fetched) description may be unavailable; a local one must resolve.
        from openral_core.schemas import RobotDescription

        manifest = RobotDescription.from_yaml(str(_ROBOTS / name / "robot.yaml"))
        ref = manifest.assets.urdf.ref if manifest.assets.urdf else manifest.assets.mjcf
        if str(ref or "").startswith("file:"):
            pytest.fail(f"{name}: its local description {ref} does not resolve")
        raise
    parsed = parse_urdf_joints(urdf)
    joints = {
        n: _Joint(
            n,
            -math.pi if j.lower is None or j.joint_type == "continuous" else j.lower,
            math.pi if j.upper is None or j.joint_type == "continuous" else j.upper,
        )
        for n, j in parsed.items()
        if j.joint_type not in ("fixed", "floating", "planar") and j.mimic is None
    }
    by_child = {j.child: j for j in parsed.values()}
    kin = moveit_kinematics(desc, urdf, pick_ik=ros_pkg_available("pick_ik"))
    groups: dict[str, list[str]] = {}
    tips: dict[str, str] = {}
    for g in ET.fromstring(srdf).findall("group"):
        gname = g.attrib["name"]
        chain = g.find("chain")
        if chain is None:
            groups[gname] = [j.attrib["name"] for j in g.iter("joint")]
            continue
        if gname in {e.name for e in desc.end_effectors}:
            tips[gname] = chain.attrib["tip_link"]
        walked: list[str] = []
        link = chain.attrib["tip_link"]
        while link != chain.attrib["base_link"]:
            walked.append(by_child[link].name)
            link = by_child[link].parent
        groups[gname] = [j for j in reversed(walked) if j in joints]
    home = {j: float(v) for j, v in (desc.arms_down_pose or {}).items()}
    params = {
        "robot_description": urdf,
        "robot_description_semantic": srdf,
        "robot_description_kinematics": kin,
        "robot_description_planning": moveit_planning_params(desc),
        "planning_pipelines": ["ompl"],
        "default_planning_pipeline": "ompl",
        "ompl": {
            **_OMPL,
            **{
                g: {"longest_valid_segment_fraction": LONGEST_VALID_SEGMENT_FRACTION}
                for g in groups
            },
        },
        "allow_trajectory_execution": False,
        "moveit_manage_controllers": False,
    }
    model = _Model(
        root=_root(urdf),
        joints=joints,
        groups=groups,
        tips=tips,
        position_only={g for g, k in kin.items() if k.get("position_only_ik")},
        home={j: v for j, v in home.items() if j in groups.get(MOVEIT_HOME_GROUP, [])},
        desc=desc,
    )
    return model, params


def _root(urdf: str) -> str:
    tree = ET.fromstring(urdf)
    children = {c.attrib["link"] for c in tree.iter("child")}
    return next(
        el.attrib["name"] for el in tree.findall("link") if el.attrib["name"] not in children
    )


class _Client:
    """``/joint_states`` publisher and the ``move_group`` services and action, spun in a thread."""

    def __init__(self, model: _Model, domain: int) -> None:
        import rclpy
        from moveit_msgs.action import MoveGroup
        from moveit_msgs.srv import GetPositionFK, GetStateValidity
        from rclpy.action import ActionClient
        from rclpy.executors import SingleThreadedExecutor
        from sensor_msgs.msg import JointState

        self.model = model
        self.ctx = rclpy.Context()
        rclpy.init(context=self.ctx, domain_id=domain)
        self.node = rclpy.create_node("moveit_all_robots_probe", context=self.ctx)
        self.state: dict[str, float] = {}
        self._pub = self.node.create_publisher(JointState, "joint_states", 10)
        self._msg = JointState
        self.node.create_timer(0.05, self._publish)
        self.validity = self.node.create_client(GetStateValidity, "check_state_validity")
        self.fk = self.node.create_client(GetPositionFK, "compute_fk")
        self.move = ActionClient(self.node, MoveGroup, "move_action")
        self._exec = SingleThreadedExecutor(context=self.ctx)
        self._exec.add_node(self.node)
        self._thread = threading.Thread(target=self._exec.spin, daemon=True)
        self._thread.start()

    def _publish(self) -> None:
        msg = self._msg()
        msg.header.stamp = self.node.get_clock().now().to_msg()
        msg.name = list(self.state)
        msg.position = list(self.state.values())
        self._pub.publish(msg)

    def close(self) -> None:
        self._exec.shutdown()
        self.node.destroy_node()
        self.ctx.try_shutdown()

    def _wait(self, future: Any, timeout: float) -> Any:
        end = time.monotonic() + timeout
        while not future.done():
            if time.monotonic() > end:
                raise TimeoutError("move_group did not answer")
            time.sleep(0.01)
        return future.result()

    def robot_state(self, positions: dict[str, float]) -> Any:
        from moveit_msgs.msg import RobotState

        rs = RobotState()
        rs.joint_state.name = list(positions)
        rs.joint_state.position = list(positions.values())
        return rs

    def valid(self, positions: dict[str, float], group: str) -> bool:
        from moveit_msgs.srv import GetStateValidity

        req = GetStateValidity.Request()
        req.robot_state = self.robot_state(positions)
        req.group_name = group
        return bool(self._wait(self.validity.call_async(req), 10.0).valid)

    def fk_pose(self, positions: dict[str, float], link: str) -> Any:
        from moveit_msgs.srv import GetPositionFK

        req = GetPositionFK.Request()
        req.header.frame_id = self.model.root
        req.fk_link_names = [link]
        req.robot_state = self.robot_state(positions)
        res = self._wait(self.fk.call_async(req), 10.0)
        assert res.error_code.val == SUCCESS, f"compute_fk({link}): {res.error_code.val}"
        return res.pose_stamped[0].pose

    def plan(
        self, group: str, constraints: Any, start: dict[str, Any] | None = None
    ) -> tuple[int, float]:
        """MoveIt's error code for the goal and the seconds until it answered.

        Not ``result.planning_time``: that stays 0 when the planner itself gives up.
        """
        from moveit_msgs.action import MoveGroup

        goal = MoveGroup.Goal()
        req = goal.request
        req.group_name = group
        req.num_planning_attempts = 1
        req.allowed_planning_time = PLANNING_TIME_S
        req.max_velocity_scaling_factor = 1.0
        req.max_acceleration_scaling_factor = 1.0
        req.start_state.is_diff = True
        if start is not None:
            req.start_state.joint_state.name = start["joint_state"]["name"]
            req.start_state.joint_state.position = start["joint_state"]["position"]
        req.goal_constraints = [constraints]
        goal.planning_options.plan_only = True
        sent = time.monotonic()
        handle = self._wait(self.move.send_goal_async(goal), 10.0)
        assert handle.accepted, f"{group}: goal rejected"
        result = self._wait(handle.get_result_async(), PLANNING_TIME_S + 20.0).result
        return int(result.error_code.val), time.monotonic() - sent


def _joint_goal(positions: dict[str, float]) -> Any:
    from moveit_msgs.msg import Constraints, JointConstraint

    c = Constraints()
    for name, value in positions.items():
        c.joint_constraints.append(
            JointConstraint(
                joint_name=name,
                position=value,
                tolerance_above=1e-3,
                tolerance_below=1e-3,
                weight=1.0,
            )
        )
    return c


def _pose_goal(frame: str, link: str, pose: Any, position_only: bool) -> Any:
    from geometry_msgs.msg import Pose
    from moveit_msgs.msg import Constraints, OrientationConstraint, PositionConstraint
    from shape_msgs.msg import SolidPrimitive

    c = Constraints()
    pc = PositionConstraint(link_name=link, weight=1.0)
    pc.header.frame_id = frame
    pc.constraint_region.primitives = [
        SolidPrimitive(type=SolidPrimitive.SPHERE, dimensions=[5e-3])
    ]
    pc.constraint_region.primitive_poses = [Pose(position=pose.position)]
    c.position_constraints.append(pc)
    if not position_only:
        oc = OrientationConstraint(link_name=link, orientation=pose.orientation, weight=1.0)
        oc.header.frame_id = frame
        oc.absolute_x_axis_tolerance = oc.absolute_y_axis_tolerance = 0.02
        oc.absolute_z_axis_tolerance = 0.02
        c.orientation_constraints.append(oc)
    return c


def _sample(
    client: _Client, base: dict[str, float], group: str, rng: random.Random
) -> dict[str, float] | None:
    """A collision-free configuration of ``group``'s joints, the rest held at ``base``."""
    for _ in range(SAMPLE_TRIES):
        trial = dict(base)
        for name in client.model.groups[group]:
            j = client.model.joints[name]
            trial[name] = rng.uniform(j.lower, j.upper)
        if client.valid(trial, group):
            return trial
    return None


def _start_state(client: _Client, rng: random.Random) -> tuple[dict[str, float], str]:
    """A collision-free whole-robot start: zero clamped into limits, else home, else sampled.

    Validated for the whole robot (an empty group name), not one group: every group's goals
    start from it.
    """
    model = client.model
    group = ""
    zero = {n: min(max(0.0, j.lower), j.upper) for n, j in model.joints.items()}
    if client.valid(zero, group):
        return zero, "zero"
    home = {**zero, **{n: v for n, v in model.home.items() if n in model.joints}}
    if model.home and client.valid(home, group):
        return home, "arms_down_pose"
    for _ in range(SAMPLE_TRIES):
        trial = {n: rng.uniform(j.lower, j.upper) for n, j in model.joints.items()}
        if client.valid(trial, group):
            return trial, "sampled"
    pytest.fail(f"no collision-free start state in {SAMPLE_TRIES} samples")


#: The reasoner's home goal.
_HOME = {"target": "named_pose", "named_pose": "home"}
#: A camera chain needs two joints to aim (a lift alone only raises it).
LOOK_AT_MIN_JOINTS = 2
#: Look-at goals this test cannot stand in for, and why (each is a known gap to close).
KNOWN_LOOK_AT_GAPS: dict[tuple[str, str], str] = {
    ("so101_follower", "wrist"): (
        "its manifest declares no wrist-camera mount transform: the skill reads it from TF at "
        "run time, this test assumes the camera on the gripper link, whose +z a 5-joint "
        "wrist cannot tilt in place. Declare the mount (static_transform_xyz_rpy) to close."
    ),
    ("g1", "head"): (
        "its manifest declares no head-camera mount transform either: this test then aims "
        "torso_link's own +z, which points up, not along the camera, and no waist pose "
        "tilts it in place. Declare the mount (static_transform_xyz_rpy) to close."
    ),
}
#: How far a look-at goal tilts the camera's current view (rad): "look a little down".
LOOK_AT_TURN_RAD = 0.25


def _arm(arm: str | None) -> dict[str, str]:
    return {} if arm is None else {"arm": arm}


def _constraints(entry: dict[str, Any]) -> Any:
    from moveit_msgs.msg import Constraints
    from openral_rskill.ros_action_rskill import _set_message_fields

    c = Constraints()
    _set_message_fields(c, entry)
    return c


def _via_skill(desc: Any, goal: dict[str, Any]) -> tuple[str, Any]:
    """``goal`` as rskill-moveit sends it: lowered for the robot, built by its adapter."""
    from openral_rskill.joint_goal_rskill import joint_constraints_from_block
    from openral_rskill.moveit_goal import lower_moveit_goal
    from openral_rskill.pose_goal_rskill import build_pose_constraints, pose_from_block

    builder, lowered = lower_moveit_goal(goal, desc)
    group = lowered["request"]["group_name"]
    if builder == "joint":
        return group, _constraints(joint_constraints_from_block(lowered["joint"]))
    assert builder == "pose", builder
    pose, link, _tool, pos_tol, orient_tol = pose_from_block(lowered["pose"])
    entry = build_pose_constraints(
        pose=pose,
        link_name=link,
        position_tolerance_m=pos_tol,
        orientation_axis_tolerances_rad=(orient_tol, orient_tol, orient_tol),
    )
    return group, _constraints(entry)


def _matrix(pose: Any) -> Any:
    import numpy as np

    q, p = pose.orientation, pose.position
    x, y, z, w = q.x, q.y, q.z, q.w
    m = np.eye(4)
    m[:3, :3] = [
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ]
    m[:3, 3] = [p.x, p.y, p.z]
    return m


def _look_at_via_skill(desc: Any, client: Any, root: str, camera: str) -> tuple[str, Any]:
    """A look-at as rskill-moveit sends it: tilt the camera's current view a little.

    Lowered by ``lower_moveit_goal`` (``direction``), then built as ``LookAtRskill`` does:
    the aimed-at point along the direction from the camera's current position, the gaze
    pose there (``compute_gaze_pose``), constraints on the camera's mount link.

    An approximation for a camera whose mount the skill reads from TF at run time (a
    ``parent_frame`` without ``static_transform_xyz_rpy``): with no TF here it is given an
    identity mount (the camera on its parent link). That checks MoveIt plans a look-at for
    the group, not the goal the live skill would build from TF.
    """
    import numpy as np
    from openral_core.geometry import compute_gaze_pose
    from openral_rskill.look_at_rskill import (
        _DIRECTION_REACH_M,
        _camera_mount,
        build_look_at_constraints,
        resolve_camera_sensor,
    )
    from openral_rskill.moveit_goal import lower_moveit_goal

    sensor = resolve_camera_sensor(desc, camera)
    mount, link_t_cam = _camera_mount(sensor)
    if sensor.parent_frame and sensor.static_transform_xyz_rpy is None:
        # The skill reads parent←camera from TF; no TF here, so the camera sits on its parent.
        mount, link_t_cam = sensor.parent_frame, None
    cam = _matrix(client.fk_pose(client.state, mount))
    if link_t_cam is not None:
        cam = cam @ link_t_cam
    # Tilt the view about the camera's own horizontal axis (an optical frame looks along +z,
    # x to the right): every wrist and head can tilt near in place, while turning left can
    # take a base joint that swings the camera away (so101's shoulder pan).
    view, right = cam[:3, 2], cam[:3, 0]
    c, s = math.cos(LOOK_AT_TURN_RAD), math.sin(LOOK_AT_TURN_RAD)
    direction = list(c * view + s * np.cross(right, view))
    builder, lowered = lower_moveit_goal(
        {
            "target": "look_at",
            "camera": camera,
            "look_at": {"direction": direction, "frame_id": root},
        },
        desc,
    )
    assert builder == "look_at", builder
    here = (float(cam[0, 3]), float(cam[1, 3]), float(cam[2, 3]))
    unit = np.asarray(direction) / np.linalg.norm(direction)
    aim = np.asarray(here) + unit * _DIRECTION_REACH_M
    target = (float(aim[0]), float(aim[1]), float(aim[2]))
    gaze = compute_gaze_pose(here, target, frame_id=root, view_axis="+z")
    entry = build_look_at_constraints(camera_goal=gaze, link_name=mount, link_t_cam=link_t_cam)
    return lowered["request"]["group_name"], _constraints(entry)


_MOVE_GROUP = ("ros2", "run", "moveit_ros_move_group", "move_group", "--ros-args")


def _move_group(params: dict[str, Any], workdir: Path) -> subprocess.Popen[bytes]:
    """``move_group`` on ``params``, in its own process group, logging to ``workdir``."""
    params_file = workdir / "move_group.yaml"
    params_file.write_text(yaml.safe_dump({"move_group": {"ros__parameters": params}}))
    log = (workdir / "move_group.log").open("wb")
    return subprocess.Popen(
        [*_MOVE_GROUP, "--params-file", str(params_file)],
        stdout=log,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )


def _why(workdir: Path) -> str:
    """What ``move_group`` logged about failed plans: a plan-only goal's result says only 99999."""
    lines = (workdir / "move_group.log").read_text(errors="replace").splitlines()
    return "\n".join(ln for ln in lines if "failed" in ln or "timed out" in ln)


def _kill(proc: subprocess.Popen[bytes]) -> None:
    for sig in (signal.SIGINT, signal.SIGKILL):
        if proc.poll() is not None:
            return
        os.killpg(proc.pid, sig)
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            continue


#: Robots whose model generates (the unit test proves it); one live ``move_group`` each.
_PLANNABLE = [r for r in _all_robots() if r not in EXPECTED_NO_MODEL]


@pytest.mark.parametrize("name", _PLANNABLE)
def test_every_group_of_every_robot_plans(name: str, tmp_path: Path, ros_domain: int) -> None:
    from openral_core.moveit_config import MOVEIT_ALL_GROUP, MOVEIT_HOME_GROUP

    model, params = _model(name, tmp_path)
    rows: list[tuple[str, str, list[int], float]] = []
    # Unwound in reverse even if one step raises: the client closes, move_group is killed.
    with contextlib.ExitStack() as cleanup:
        proc = _move_group(params, tmp_path)
        cleanup.callback(_kill, proc)
        client = _Client(model, ros_domain)
        cleanup.callback(client.close)
        for ready in (client.validity, client.fk):
            assert ready.wait_for_service(timeout_sec=60.0), (
                tmp_path / "move_group.log"
            ).read_text()
        assert client.move.wait_for_server(timeout_sec=30.0), "no /move_action"
        rng = random.Random(name)
        start, how = _start_state(client, rng)
        client.state = start
        time.sleep(1.0)  # move_group's state monitor takes the first /joint_states

        def attempt(group: str, kind: str, goal: Callable[[], Any]) -> None:
            """Plan ``goal()`` in ``group``; a failure gets one fresh goal (OMPL is random).

            ``goal()`` returns the (planning group, constraints) sent, as the skill lowered
            them: the group must be ``group``, the one under test.
            """
            errs: list[int] = []
            took = 0.0
            for _ in range(GOAL_TRIES):
                lowered = goal()
                if lowered is not None:
                    assert lowered[0] == group, f"{kind} goal lowered to {lowered[0]}, not {group}"
                err, took = (-1, 0.0) if lowered is None else client.plan(*lowered)
                errs.append(err)
                if err == SUCCESS:
                    break
            rows.append((group, kind, errs, took))

        # One generator per group: a group added to the model never shifts another's goals.
        group_rng = {g: random.Random(f"{name}/{g}") for g in model.groups}
        desc = model.desc

        def sample(group: str) -> dict[str, float] | None:
            target = _sample(client, start, group, group_rng[group])
            return None if target is None else {j: target[j] for j in model.groups[group]}

        def joints_goal(group: str, arm: str | None) -> Any:
            target = sample(group)
            if target is None:
                return None
            return _via_skill(desc, {"target": "joints", "joints": target, **_arm(arm)})

        def pose_goal(arm: str) -> Any:
            other = sample(arm)
            if other is None:
                return None
            pose = client.fk_pose(other, model.tips[arm])
            p, q = pose.position, pose.orientation
            block: dict[str, Any] = {
                "position": [p.x, p.y, p.z],
                "orientation_xyzw": [q.x, q.y, q.z, q.w],
                "frame_id": model.root,
            }
            if arm in model.position_only:  # a chain under six joints reaches positions only
                block["orientation_tolerance_rad"] = math.pi
            return _via_skill(desc, {"target": "pose", "arm": arm, "pose": block})

        def all_goal() -> Any:
            target = sample(MOVEIT_ALL_GROUP)
            if target is None:
                return None
            if model.home and set(target) <= set(model.home):
                # Every joint is a home joint: the skill would lower it to openral_home.
                return MOVEIT_ALL_GROUP, _joint_goal(target)
            return _via_skill(desc, {"target": "joints", "joints": target})

        def camera_joints_goal(camera: str) -> Any:
            target = sample(camera)  # the skill sends a camera look-ats only: sent directly
            return None if target is None else (camera, _joint_goal(target))

        def look_goal(camera: str) -> Any:
            return _look_at_via_skill(desc, client, model.root, camera)

        if model.home:
            attempt(MOVEIT_HOME_GROUP, "named_pose", lambda: _via_skill(desc, _HOME))
        if MOVEIT_ALL_GROUP in model.groups:
            attempt(MOVEIT_ALL_GROUP, "joints", all_goal)
        arms = [e.name for e in desc.end_effectors if e.name in model.tips]
        for arm in arms:
            attempt(arm, "joints", functools.partial(joints_goal, arm, arm))
            kind = "position" if arm in model.position_only else "pose"
            attempt(arm, kind, functools.partial(pose_goal, arm))
        cameras = [s.name for s in desc.sensors if s.name in model.groups and s.name not in arms]
        for camera in cameras:
            attempt(camera, "joints", functools.partial(camera_joints_goal, camera))
            if len(model.groups[camera]) < LOOK_AT_MIN_JOINTS:  # a lift cannot aim a camera
                rows.append((camera, "look_at", [], 0.0))
                continue
            if (name, camera) in KNOWN_LOOK_AT_GAPS:
                print(f"\n{name}/{camera} look_at skipped: {KNOWN_LOOK_AT_GAPS[(name, camera)]}")
                rows.append((camera, "look_at", [], 0.0))
                continue
            attempt(camera, "look_at", functools.partial(look_goal, camera))
    table = "\n".join(
        f"{name:23} {g:15} {kind:9} start={how:7} err={','.join(map(str, errs)):11} {t:6.3f}s"
        for g, kind, errs, t in rows
    )
    print("\n" + table)
    failed = [r for r in rows if r[2] and r[2][-1] != SUCCESS]
    assert not failed, f"{name}: goals that did not plan:\n{table}\n{_why(tmp_path)}"


@pytest.mark.skipif(not ros_pkg_available("moveit_ros_move_group"), reason="MoveIt not installed")
def test_a_start_a_hair_outside_a_limit_still_plans_home(tmp_path: Path, ros_domain: int) -> None:
    """q5090 aisle h15: the AMR's lift measured 1e-6 m below its lower limit, and
    CheckStartStateBounds refused every move home. The skill clamps the start instead."""
    from openral_rskill.ros_action_rskill import clamped_start_state

    model, params = _model("openamrobot_v2", tmp_path)
    with contextlib.ExitStack() as cleanup:
        proc = _move_group(params, tmp_path)
        cleanup.callback(_kill, proc)
        client = _Client(model, ros_domain)
        cleanup.callback(client.close)
        assert client.move.wait_for_server(timeout_sec=60.0), "no /move_action"
        start = {j: 0.0 for j in model.joints} | {"left_joint4": 1.2, "right_joint4": 1.2}
        start["lift_joint"] = -1e-6  # the lift's lower limit is 0.0
        client.state = start
        time.sleep(1.0)
        group, constraints = _via_skill(model.desc, _HOME)
        clamp = clamped_start_state(model.desc, start)
        assert clamp is not None
        err, _took = client.plan(group, constraints, clamp)
    assert err == SUCCESS, (tmp_path / "move_group.log").read_text()[-3000:]


@pytest.mark.skipif(not ros_pkg_available("moveit_ros_move_group"), reason="MoveIt not installed")
def test_a_stop_while_planning_ends_at_once_and_moveit_lives(
    tmp_path: Path, ros_domain: int
) -> None:
    """A stop, a cancel or a missed deadline during a plan cancelled the MoveGroup goal, and
    MoveIt 2.12's move_group crashed on it: no more MoveIt plans, and the runner refused every
    later goal. The plan is now left to run out, and the next one is answered."""
    from openral_core import RSkillManifest
    from openral_core.exceptions import ROSEStopRequested, ROSRuntimeError
    from openral_rskill.moveit_goal import lower_moveit_goal
    from openral_rskill.pose_goal_rskill import PoseGoalRskill

    model, params = _model("franka_panda", tmp_path)
    skill_yaml = Path(__file__).parents[2] / "rskills" / "rskill-moveit" / "rskill.yaml"
    out_of_reach = {
        "target": "pose",
        "pose": {"position": [3.0, 0.0, 0.5], "orientation_xyzw": [0.0, 1.0, 0.0, 0.0]},
    }
    _builder, lowered = lower_moveit_goal(out_of_reach, model.desc)

    def plan(stop: Callable[[], str | None]) -> tuple[BaseException, float]:
        skill = PoseGoalRskill(
            manifest=RSkillManifest.from_yaml(str(skill_yaml)),
            ros_node=client.node,
            robot_description=model.desc,
            prompt="",
            prompt_metadata_json="",
            goal_params_json=json.dumps(lowered),
        )
        skill.configure()
        skill.activate()
        skill.stop_check = stop
        skill._lower_constraints()
        began = time.monotonic()
        try:
            with pytest.raises((ROSEStopRequested, ROSRuntimeError)) as err:
                skill._dispatch_and_cache_result()
        finally:
            skill.shutdown()
        return err.value, time.monotonic() - began

    with contextlib.ExitStack() as cleanup:
        proc = _move_group(params, tmp_path)
        cleanup.callback(_kill, proc)
        client = _Client(model, ros_domain)
        cleanup.callback(client.close)
        assert client.move.wait_for_server(timeout_sec=60.0), "no /move_action"
        assert client.validity.wait_for_service(timeout_sec=60.0)
        client.state, _how = _start_state(client, random.Random("franka_panda"))
        time.sleep(1.0)
        stop_at = time.monotonic() + 1.5

        def stop() -> None:
            if time.monotonic() > stop_at:
                raise ROSEStopRequested("the operator's stop")

        stopped, took = plan(stop)
        assert isinstance(stopped, ROSEStopRequested), stopped
        assert took < 3.0, took
        failed, _took = plan(lambda: None)
        assert "planning timed out: no path found in 5 s" in str(failed), failed
        assert proc.poll() is None, _why(tmp_path)


#: The aisle's carrier mount and a finger of the left hand (``hand_links``) it may rest in.
_CARRIAGE = "lift_carriage_link"
_FINGER = "openarm_left_ee_link1"
_TOTE_HALF_M = 0.015


def _cross(a: Sequence[float], b: Sequence[float]) -> tuple[float, float, float]:
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


@pytest.mark.skipif(not ros_pkg_available("moveit_ros_move_group"), reason="MoveIt not installed")
def test_a_start_in_collision_is_found_by_the_runner_though_moveit_says_failure(
    tmp_path: Path, ros_domain: int
) -> None:
    """Spark aisle t1: after a restock the left hand rested in the tote, and every move home
    was refused. MoveIt 2.12 answers a plan-only goal from a colliding start with FAILURE
    (99999), never START_STATE_IN_COLLISION (-10), so the runner's hand-contact retry never
    ran. The runner now asks ``/check_state_validity`` (``_hand_in_carrier_clearance``) and
    waives the clearance only when every contact is the hand against a scene carrier: a
    collision on the bare model (no carrier) is never waived; a finger inside a Tote the
    lift carries is."""
    from types import MethodType, SimpleNamespace

    from geometry_msgs.msg import Pose
    from moveit_msgs.msg import AttachedCollisionObject, CollisionObject, PlanningScene
    from moveit_msgs.srv import ApplyPlanningScene, GetStateValidity
    from openral_core import sim_scene_description
    from openral_core.moveit_config import MOVEIT_HOME_GROUP
    from shape_msgs.msg import SolidPrimitive

    from tests.unit.test_skill_runner_station_perception import _load_runner

    runner = _load_runner()
    cls: Any = next(
        v
        for v in vars(runner).values()
        if isinstance(v, type) and hasattr(v, "_hand_in_carrier_clearance")
    )
    model, params = _model("openamrobot_v2", tmp_path)
    with contextlib.ExitStack() as cleanup:
        proc = _move_group(params, tmp_path)
        cleanup.callback(_kill, proc)
        client = _Client(model, ros_domain)
        cleanup.callback(client.close)
        assert client.move.wait_for_server(timeout_sec=60.0), "no /move_action"
        logs: list[str] = []
        log = SimpleNamespace(info=logs.append, warning=logs.append)
        node = SimpleNamespace(
            _action_cb_group=None,
            # As the runner's on_configure makes it.
            _state_validity_client=client.node.create_client(
                GetStateValidity, "/check_state_validity"
            ),
            _description=model.desc,
            get_logger=lambda: log,
        )
        node._station_call = MethodType(cls._station_call, node)
        waivable = MethodType(cls._hand_in_carrier_clearance, node)

        rng = random.Random(788)
        free, _how = _start_state(client, rng)
        client.state = free
        time.sleep(1.0)
        assert waivable() is False, logs
        assert "valid=True" in logs[-1], logs
        colliding = None
        for _ in range(SAMPLE_TRIES):
            trial = dict(free)
            for name in model.groups[MOVEIT_HOME_GROUP]:
                j = model.joints[name]
                trial[name] = rng.uniform(j.lower, j.upper)
            if not client.valid(trial, MOVEIT_HOME_GROUP):
                colliding = trial
                break
        assert colliding is not None, "no colliding home-group state sampled"
        client.state = colliding
        time.sleep(1.0)
        group, constraints = _via_skill(model.desc, _HOME)
        err, _took = client.plan(group, constraints)
        assert waivable() is False, logs
        # MoveIt 2.12's plan-only path rewrites START_STATE_IN_COLLISION (-10) as FAILURE
        # (99999); the runner retries on either.
        assert err in (99999, -10), err
        assert "valid=False" in logs[-1], logs
        print(f"plan-only home from a colliding start: error_code={err}; {logs[-1]}")

        # The hand in a carrier: a Tote on the lift carriage around the left finger, in the
        # runner's description as a scene adds it and attached in move_group's scene alike.
        client.state = free
        time.sleep(1.0)
        # compute_fk answers in the model root whatever frame is asked; the carriage only
        # translates there (no lift tilt), so the carriage frame is the root shifted.
        at = client.fk_pose(free, _FINGER)
        carriage = client.fk_pose(free, _CARRIAGE)
        assert abs(carriage.orientation.w) > 1.0 - 1e-6, carriage
        # Around the finger's collision shape, not its joint frame (4 cm up the jaw).
        link = next(
            el
            for el in ET.fromstring(params["robot_description"]).findall("link")
            if el.attrib["name"] == _FINGER
        )
        origin = link.find("collision/origin")
        assert origin is not None, f"{_FINGER} has no collision shape"
        local = [float(v) for v in origin.attrib["xyz"].split()]
        # The shape's centre: the link origin plus ``local`` rotated by the link's quaternion.
        q = at.orientation
        t = [2 * c for c in _cross((q.x, q.y, q.z), local)]
        u = _cross((q.x, q.y, q.z), t)
        o = tuple(getattr(at.position, k) - getattr(carriage.position, k) for k in ("x", "y", "z"))
        px, py, pz = (o[k] + local[k] + q.w * t[k] + u[k] for k in range(3))
        tote = {
            "prim": "Tote",
            "link": _CARRIAGE,
            "collision": [
                {
                    "shape": {"shape": "box", "half_extents_m": [_TOTE_HALF_M] * 3},
                    "origin_xyz_rpy": [px, py, pz, 0.0, 0.0, 0.0],
                }
            ],
        }
        node._description = sim_scene_description(model.desc, {"link_attachments": [tote]})
        box = CollisionObject(id="Tote", operation=CollisionObject.ADD)
        box.header.frame_id = _CARRIAGE
        box.primitives = [
            SolidPrimitive(type=SolidPrimitive.BOX, dimensions=[2 * _TOTE_HALF_M] * 3)
        ]
        box.primitive_poses = [Pose()]
        box.primitive_poses[0].position.x = px
        box.primitive_poses[0].position.y = py
        box.primitive_poses[0].position.z = pz
        scene = PlanningScene(is_diff=True)
        scene.robot_state.is_diff = True
        scene.robot_state.attached_collision_objects = [
            AttachedCollisionObject(link_name=_CARRIAGE, object=box)
        ]
        apply = client.node.create_client(ApplyPlanningScene, "apply_planning_scene")
        assert apply.wait_for_service(timeout_sec=10.0), "no apply_planning_scene"
        applied = client._wait(apply.call_async(ApplyPlanningScene.Request(scene=scene)), 10.0)
        assert applied.success
        assert waivable() is True, logs
        assert "valid=False" in logs[-1] and "Tote" in logs[-1], logs
        print(f"hand in a carrier: {logs[-1]}")
