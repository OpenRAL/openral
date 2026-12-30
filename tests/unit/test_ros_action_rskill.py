"""``ROSActionRskill`` adapter behaviour.

The hot-path tests use the adapter's existing fallback-setter and
dotted-accessor implementations against synthetic message-shaped
objects so we don't depend on a sourced ROS 2 workspace just to verify
the trajectory-replay + termination logic. The end-to-end ROS path
(real ``rclpy.action.ActionClient`` against a real ``ActionServer``)
is gated on rclpy + example_interfaces being importable and skips
cleanly when they aren't, per CLAUDE.md §1.11.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from itertools import pairwise as pairs
from pathlib import Path
from typing import Any, ClassVar

import pytest
from openral_core import (
    Action,
    ActuatorRequirement,
    ControlMode,
    ControlModeSemantics,
    JointSpec,
    JointState,
    JointType,
    RobotCapabilities,
    RobotDescription,
    ROSConfigError,
    ROSDeadlineMissed,
    RosIntegration,
    ROSRskillGoalSatisfied,
    RSkillAction,
    RSkillLatencyBudget,
    RSkillLicensePosture,
    RSkillManifest,
    RSkillState,
    SafetyEnvelope,
    WorldState,
)
from openral_rskill.ros_action_rskill import (
    ROSActionRskill,
    _merge_nested,
    _resolve_dotted,
    _set_message_fields,
    build_joint_permutation_from_names,
)

# ── build_joint_permutation_from_names ───────────────────────────────────────


def test_joint_permutation_identity() -> None:
    perm, unmoved = build_joint_permutation_from_names(
        source_names=["a", "b", "c"],
        target_names=["a", "b", "c"],
    )
    assert perm == [0, 1, 2]
    assert unmoved == []


def test_joint_permutation_reorders() -> None:
    perm, unmoved = build_joint_permutation_from_names(
        source_names=["c", "a", "b"],
        target_names=["a", "b", "c"],
    )
    # target[0] == "a" == source[1] → perm[0] = 1
    assert perm == [1, 2, 0]
    assert unmoved == []


def test_joint_permutation_subset_marks_unmoved_slots() -> None:
    """MoveIt's panda_arm group (7 joints) is a STRICT subset of
    franka_panda's RobotDescription (7 arm + 1 gripper). Slots not in the
    source come back as unmoved indices, with perm[i] == -1.
    """
    perm, unmoved = build_joint_permutation_from_names(
        source_names=["panda_joint1", "panda_joint2", "panda_joint3"],
        target_names=["panda_joint1", "panda_joint2", "panda_joint3", "panda_gripper"],
    )
    assert perm == [0, 1, 2, -1]
    assert unmoved == [3]


def test_joint_permutation_rejects_source_extra() -> None:
    """The wrapped planner commanding a joint the host doesn't know about
    is a real misconfiguration, not silently swappable bytes."""
    with pytest.raises(ROSConfigError, match="extra_in_source"):
        build_joint_permutation_from_names(
            source_names=["a", "b", "c"],
            target_names=["a", "b", "d"],
        )


# ── _resolve_dotted ──────────────────────────────────────────────────────────


def test_resolve_dotted_walks_attributes() -> None:
    @dataclass
    class _Inner:
        joints: list[str] = field(default_factory=lambda: ["x", "y"])

    @dataclass
    class _Outer:
        inner: _Inner = field(default_factory=_Inner)

    obj = _Outer()
    assert _resolve_dotted(obj, "inner.joints") == ["x", "y"]


# ── ROSActionRskill — trajectory mode, synthetic IDL ────────────────────────


@dataclass
class _FakeJointTrajectoryPoint:
    positions: list[float]


@dataclass
class _FakeJointTrajectory:
    joint_names: list[str]
    points: list[_FakeJointTrajectoryPoint]


@dataclass
class _FakeMoveGroupResult:
    planned_trajectory: Any  # carries .joint_trajectory


@dataclass
class _FakeMoveGroupResultWrapper:
    result: _FakeMoveGroupResult


@dataclass
class _FakePlannedTrajectory:
    joint_trajectory: _FakeJointTrajectory


def _two_dof_robot() -> RobotDescription:
    """Two-joint canonical embodiment for joint-permutation tests."""
    return RobotDescription(
        name="custom_2dof",
        embodiment_kind="manipulator",
        joints=[
            JointSpec(
                name="j_a",
                joint_type=JointType.REVOLUTE,
                parent_link="base",
                child_link="link_a",
            ),
            JointSpec(
                name="j_b",
                joint_type=JointType.REVOLUTE,
                parent_link="link_a",
                child_link="link_b",
            ),
        ],
        capabilities=RobotCapabilities(
            supported_control_modes=[ControlMode.JOINT_POSITION],
            embodiment_tags=["custom"],
        ),
        safety=SafetyEnvelope(),
    )


def _trajectory_manifest() -> RSkillManifest:
    return RSkillManifest(
        name="openral/rskill-test-traj",
        version="0.1.0",
        license=RSkillLicensePosture.APACHE_2_0,
        role="s1",
        kind="ros_action",
        embodiment_tags=["franka_panda"],
        actuators_required=[
            ActuatorRequirement(
                kind=ControlMode.JOINT_POSITION,
                control_mode_semantics=ControlModeSemantics(mode="absolute"),
            ),
        ],
        chunk_size=1,
        latency_budget=RSkillLatencyBudget(per_chunk_ms=100.0),
        description="Test wrapped trajectory.",
        actions=[RSkillAction.REACH],
        ros_integration=RosIntegration(
            package="moveit_msgs",
            interface_type="MoveGroup",
            interface_name="/move_action",
            result_trajectory_field="planned_trajectory.joint_trajectory",
            default_goal_json=json.dumps({"request": {"group_name": "panda_arm"}}),
        ),
    )


def _result_only_manifest() -> RSkillManifest:
    return RSkillManifest(
        name="openral/rskill-test-result-only",
        version="0.1.0",
        license=RSkillLicensePosture.APACHE_2_0,
        role="s1",
        kind="ros_action",
        embodiment_tags=["panda_mobile"],
        actuators_required=[
            ActuatorRequirement(
                kind=ControlMode.BODY_TWIST,
                control_mode_semantics=ControlModeSemantics(mode="absolute"),
            ),
        ],
        chunk_size=1,
        latency_budget=RSkillLatencyBudget(per_chunk_ms=100.0),
        description="Test wrapped result-only.",
        actions=[RSkillAction.NAVIGATE],
        ros_integration=RosIntegration(
            package="nav2_msgs",
            interface_type="NavigateToPose",
            interface_name="/navigate_to_pose",
            result_trajectory_field=None,
            default_goal_json='{"pose": {"header": {"frame_id": "map"}}}',
        ),
    )


def _one(step: Action | list[Action]) -> Action:
    assert isinstance(step, Action)
    return step


def _make_skill(manifest: RSkillManifest, description: RobotDescription | None) -> ROSActionRskill:
    """Construct the adapter without driving its lifecycle."""
    return ROSActionRskill(
        manifest=manifest,
        ros_node=None,  # unused on the synthetic paths below
        robot_description=description,
        prompt="test",
        prompt_metadata_json="",
    )


def test_trajectory_mode_replays_waypoints_then_signals_completion() -> None:
    """Untimed three-point trajectory → one waypoint per call, then success once reached."""
    skill = _make_skill(_trajectory_manifest(), _two_dof_robot())
    # Inject the wrapped trajectory we'd otherwise obtain from
    # ActionClient.get_result_async() so the test stays hermetic.
    skill._result_consumed = True
    skill._waypoints = [
        [0.1, 0.2],
        [0.3, 0.4],
        [0.5, 0.6],
    ]
    skill._planned_joints = [(0, "j_a"), (1, "j_b")]
    # Drive into ACTIVE state so step() doesn't reject the call.
    skill._info = skill._info.model_copy(update={"state": RSkillState.ACTIVE})

    def at(position: list[float]) -> WorldState:
        return WorldState(
            stamp_ns=0, joint_state=JointState(name=["j_a", "j_b"], position=position, stamp_ns=0)
        )

    at_final = at([0.5, 0.6])

    a0 = _one(skill.step(at([0.1, 0.2])))
    assert a0.control_mode is ControlMode.JOINT_POSITION
    assert a0.horizon == 1
    assert a0.joint_targets == [[0.1, 0.2]]

    a1 = _one(skill.step(at([0.1, 0.2])))  # the arm follows each command
    assert a1.joint_targets == [[0.3, 0.4]]

    a2 = _one(skill.step(at([0.3, 0.4])))
    assert a2.joint_targets == [[0.5, 0.6]]

    # No measured joint state: never "reached", the final waypoint is held.
    assert _one(skill.step(world_state=None)).joint_targets == [[0.5, 0.6]]  # type: ignore[arg-type]

    with pytest.raises(ROSRskillGoalSatisfied, match="reached the final of 3 waypoints"):
        skill.step(at_final)


def test_dispatch_and_cache_reorders_joints_into_robot_order() -> None:
    """Wrapped server returns joints in [j_b, j_a]; adapter reorders to [j_a, j_b]."""
    skill = _make_skill(_trajectory_manifest(), _two_dof_robot())
    # Patch the ActionClient interaction with a synthetic result.
    fake_result = _FakeMoveGroupResult(
        planned_trajectory=_FakePlannedTrajectory(
            joint_trajectory=_FakeJointTrajectory(
                joint_names=["j_b", "j_a"],  # reversed vs robot order
                points=[
                    _FakeJointTrajectoryPoint(positions=[0.8, 0.1]),  # j_b=0.8, j_a=0.1
                    _FakeJointTrajectoryPoint(positions=[0.9, 0.2]),
                ],
            )
        )
    )
    skill._interface_kind = "action"

    def _stub_send() -> Any:
        return fake_result

    skill._send_action_goal_and_await_result = _stub_send  # type: ignore[method-assign]
    skill._dispatch_and_cache_result()

    # Robot order is [j_a, j_b]; positions must be [j_a_val, j_b_val] post-reorder.
    assert skill._waypoints == [[0.1, 0.8], [0.2, 0.9]]


def test_result_only_mode_signals_completion_on_first_step() -> None:
    """Nav2 shape: no trajectory → first step() raises ``ROSRskillGoalSatisfied``."""
    skill = _make_skill(_result_only_manifest(), description=None)
    # Pretend the dispatch finished cleanly without producing a trajectory.
    called = {"n": 0}

    def _stub_dispatch() -> None:
        called["n"] += 1

    skill._dispatch_and_cache_result = _stub_dispatch  # type: ignore[method-assign]
    skill._info = skill._info.model_copy(update={"state": RSkillState.ACTIVE})

    with pytest.raises(ROSRskillGoalSatisfied, match="result-only action completed"):
        skill.step(world_state=None)  # type: ignore[arg-type]
    assert called["n"] == 1


@dataclass
class _FakeResultWrapper:
    """Minimal stand-in for ``GetResult_Response``.

    The real rclpy wrapper carries both ``status`` (action_msgs/GoalStatus
    int) and ``result`` (the per-action IDL result). The adapter's
    ``_send_action_goal_and_await_result`` checks status and either
    returns ``result`` or raises ``ROSRuntimeError``.
    """

    status: int
    result: Any


@dataclass
class _FakeGoalHandle:
    accepted: bool = True

    def get_result_async(self) -> Any:
        return _DoneFuture(self._wrapper)

    def __init__(self, wrapper: _FakeResultWrapper) -> None:
        self._wrapper = wrapper
        self.accepted = True


@dataclass
class _DoneFuture:
    _value: Any

    def done(self) -> bool:
        return True

    def result(self) -> Any:
        return self._value


@dataclass
class _FakeActionClient:
    """Minimal stand-in for ``rclpy.action.ActionClient``."""

    wrapper: _FakeResultWrapper
    sent_goal: Any = None

    def send_goal_async(self, goal: Any) -> Any:
        self.sent_goal = goal
        return _DoneFuture(_FakeGoalHandle(self.wrapper))


def _make_skill_with_fake_action(
    manifest: RSkillManifest,
    wrapper: _FakeResultWrapper,
) -> ROSActionRskill:
    """Build the adapter with a faked ActionClient that returns ``wrapper``.

    Bypasses the live rclpy wiring so we can drive the status-check
    code path against synthetic SUCCEEDED / ABORTED / CANCELED inputs.
    """
    skill = _make_skill(manifest, description=None)
    skill._interface_kind = "action"
    skill._interface_type = type(
        "_FakeIDL", (), {"Goal": dataclass(type("Goal", (), {})), "Result": dict}
    )
    skill._client = _FakeActionClient(wrapper)
    skill._goal_dict = {}
    skill._result_deadline_s = 1.0
    return skill


@dataclass
class _FakeServiceClient:
    """Minimal stand-in for ``rclpy`` ``Client``: answers every call with ``response``."""

    response: Any

    def call_async(self, request: Any) -> Any:
        del request
        return _DoneFuture(self.response)


@pytest.mark.parametrize(("success", "fails"), [(False, True), (True, False)])
def test_a_result_only_service_answering_success_false_is_a_failure(
    success: bool, fails: bool
) -> None:
    """std_srvs/Trigger-shaped ``success: false`` must never read as a completed goal."""
    from types import SimpleNamespace

    from openral_core.exceptions import ROSRuntimeError

    skill = _make_skill(_result_only_manifest(), description=None)
    skill._interface_kind = "service"
    skill._interface_type = type("_FakeSrv", (), {"Request": dict})
    skill._client = _FakeServiceClient(SimpleNamespace(success=success, message="busy"))
    skill._goal_dict = {}
    skill._result_deadline_s = 1.0
    if fails:
        with pytest.raises(ROSRuntimeError, match="wrapped service reported failure"):
            skill._dispatch_and_cache_result()
    else:
        skill._dispatch_and_cache_result()
        assert "success=True" in skill._outcome_summary


def test_result_only_mode_raises_on_action_aborted() -> None:
    """Nav2 ABORTED must surface as a runtime failure.

    Before this check, ``_send_action_goal_and_await_result`` returned
    ``wrapper.result`` regardless of ``wrapper.status``, so a Nav2 goal
    aborted at status=STATUS_ABORTED=6 read as success in the reasoner log.
    """
    from openral_core.exceptions import ROSRuntimeError

    # Mirror the Nav2 result shape (``error_code``, ``error_msg``).
    @dataclass
    class _NavResult:
        error_code: int = 0
        error_msg: str = "Goal Coordinates of(0.0, 0.0) was outside bounds"

    wrapper = _FakeResultWrapper(status=6, result=_NavResult())  # STATUS_ABORTED
    skill = _make_skill_with_fake_action(_result_only_manifest(), wrapper)

    with pytest.raises(ROSRuntimeError, match="STATUS_ABORTED"):
        skill._send_action_goal_and_await_result()


@pytest.mark.parametrize("valid", [False, True])
def test_a_moveit_failure_names_a_start_state_in_collision(valid: bool) -> None:
    """MoveIt 2.12 refuses a start in collision with a bare FAILURE (99999), no message.

    The adapter asks move_group's ``check_state_validity`` about the goal's start state and
    reports an invalid one as START_STATE_IN_COLLISION (-10) with the contacts, the code the
    runner's move home answers by waiving the hand's clearance.
    """
    pytest.importorskip("moveit_msgs.srv")
    from types import SimpleNamespace

    from openral_core.exceptions import ROSRuntimeError

    asked: list[Any] = []
    contact = SimpleNamespace(contact_body_1="Tote", contact_body_2="left_ee_link2")
    response = SimpleNamespace(valid=valid, contacts=[] if valid else [contact])

    class _Client:
        def wait_for_service(self, timeout_sec: float) -> bool:
            return True

        def call_async(self, request: Any) -> Any:
            asked.append(request)
            return _DoneFuture(response)

    clients: list[str] = []

    def create_client(_t: Any, name: str) -> Any:
        clients.append(name)
        return _Client()

    node = SimpleNamespace(
        create_client=create_client,
        destroy_client=lambda _c: None,
    )
    result = SimpleNamespace(error_code=SimpleNamespace(val=99999))
    skill = _make_skill_with_fake_action(
        _trajectory_manifest(), _FakeResultWrapper(status=6, result=result)
    )
    skill._node = node
    skill._interface_type = pytest.importorskip("moveit_msgs.action").MoveGroup
    skill._goal_dict = {
        "request": {
            "group_name": "panda_arm",
            "start_state": {"is_diff": True, "joint_state": {"name": ["lift"], "position": [0.0]}},
        }
    }
    with pytest.raises(ROSRuntimeError) as err:
        skill._send_action_goal_and_await_result()
    assert clients == ["/check_state_validity"]
    assert asked[0].group_name == "panda_arm"
    assert list(asked[0].robot_state.joint_state.name) == ["lift"]
    if valid:
        assert "error_code=-10" not in str(err.value)
    else:
        assert "error_code=-10; contacts: Tote - left_ee_link2" in str(err.value)


def _moveit_manifest() -> RSkillManifest:
    return RSkillManifest.from_yaml(str(_REPO_ROOT / "rskills" / "rskill-moveit" / "rskill.yaml"))


def test_the_result_deadline_leaves_moveit_its_planning_time() -> None:
    """The wait for a plan was 10 s; a plan with the skill's own 5 s took up to 10.2 s."""
    import json

    manifest = _moveit_manifest()
    assert manifest.ros_integration is not None
    skill = _make_skill(manifest, description=None)
    skill._goal_dict = json.loads(manifest.ros_integration.default_goal_json)
    allowed = skill._goal_dict["request"]["allowed_planning_time"]
    assert skill._result_wait_s() == allowed + 10.0
    # The deadman's 30 s grace covers that overhead: it is no reason to brake later.
    assert skill.dispatch_wall_bound_s == 15.0 + 10.0
    skill._goal_dict["request"]["allowed_planning_time"] = 0.0
    assert skill._result_wait_s() == skill._result_deadline_s


def test_a_plan_is_abandoned_not_cancelled(monkeypatch: pytest.MonkeyPatch) -> None:
    """MoveIt's move_group crashes on a cancel; a plan-only goal moves nothing and ends alone."""
    from openral_core.exceptions import ROSEStopRequested
    from openral_rskill import ros_action_rskill as mod

    skill = _make_skill_with_fake_action(
        _moveit_manifest(), _FakeResultWrapper(status=6, result=None)
    )
    skill._interface_type = type("_FakeIDL", (), {"Goal": dict})

    def poll(_future: Any, *, what: str, **_k: Any) -> None:
        if what == "result":
            raise ROSEStopRequested("stop")

    monkeypatch.setattr(skill, "_poll_future", poll)
    # _FakeGoalHandle has no cancel_goal_async: a cancel would raise AttributeError.
    monkeypatch.setattr(mod, "_ABANDONED_PLANS", [])
    with pytest.raises(ROSEStopRequested):
        skill._send_action_goal_and_await_result()
    assert skill.unterminated_result_future is None
    ((node, client, _future, until_s),) = mod._ABANDONED_PLANS
    assert (node, client) == (skill._node, skill._client)
    # The next plan waits for this one, at most that long. No reason for the deadman to brake later.
    assert until_s - time.monotonic() == pytest.approx(skill._result_wait_s(), abs=1)
    assert skill.dispatch_wall_bound_s == 15.0 + skill._result_deadline_s


@pytest.mark.parametrize("ends", ["plan ends", "time runs out", "stop"])
def test_a_plan_waits_for_the_abandoned_one(monkeypatch: pytest.MonkeyPatch, ends: str) -> None:
    """Two searches at once share the CPU, and in MoveIt one unlocked goal: one at a time."""
    from types import SimpleNamespace

    from openral_core.exceptions import ROSEStopRequested
    from openral_rskill import ros_action_rskill as mod

    skill = _make_skill(_moveit_manifest(), description=None)
    polls = [0]

    def ended() -> bool:
        polls[0] += 1
        return ends == "plan ends" and polls[0] > 3

    def stop() -> str | None:
        if ends == "stop":
            raise ROSEStopRequested("stop")
        return None

    until_s = time.monotonic() + (0.1 if ends == "time runs out" else 30.0)
    plan = mod._AbandonedPlan(skill._node, object(), SimpleNamespace(done=ended), until_s)
    monkeypatch.setattr(mod, "_ABANDONED_PLANS", [plan])
    skill.stop_check = stop
    began = time.monotonic()
    if ends == "stop":
        with pytest.raises(ROSEStopRequested):
            skill.let_abandoned_plans_end()
    else:
        assert skill.let_abandoned_plans_end() is True
        assert skill.let_abandoned_plans_end() is False, "it had ended"
    assert time.monotonic() - began < 5.0


def test_the_client_of_an_abandoned_plan_is_retired_once_it_ended(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """In the wait set while the plan may run, or its end is never seen; and not for ever."""
    import threading
    from types import SimpleNamespace

    from openral_rskill import ros_action_rskill as mod

    removed: list[object] = []
    node = SimpleNamespace(remove_waitable=removed.append)

    def shut_down(client: object) -> None:
        fake = SimpleNamespace(
            _client=client,
            _client_lock=threading.Lock(),
            _client_waits=False,
            _interface_kind="action",
            _node=node,
            unterminated_result_future=None,
        )
        mod.ROSActionRskill._shutdown_impl(fake)  # type: ignore[arg-type]  # duck-typed self

    never = SimpleNamespace(done=lambda: False)  # MoveIt crashed or hangs: no result ever comes
    clients = [SimpleNamespace(destroy=lambda: None) for _ in range(3)]
    monkeypatch.setattr(mod, "_RETIRED_ACTION_CLIENTS", [])
    plan = mod._AbandonedPlan(node, clients[0], never, time.monotonic() + 30.0)
    monkeypatch.setattr(mod, "_ABANDONED_PLANS", [plan])
    shut_down(clients[0])
    shut_down(clients[1])
    assert removed == [clients[1]]
    assert [plan] == mod._ABANDONED_PLANS
    mod._ABANDONED_PLANS[:] = [plan._replace(until_s=time.monotonic())]
    shut_down(clients[2])
    assert removed == [clients[1], clients[2], clients[0]]
    assert mod._ABANDONED_PLANS == []
    assert [clients[2], clients[0]] == mod._RETIRED_ACTION_CLIENTS


@pytest.mark.parametrize(("planned_s", "timed_out"), [(5.3, True), (0.4, False)])
def test_a_plan_that_ran_out_of_time_says_so(
    monkeypatch: pytest.MonkeyPatch, planned_s: float, timed_out: bool
) -> None:
    """MoveIt answers with a bare 99999 whether it searched for 5 s or refused at once."""
    from types import SimpleNamespace

    from openral_core.exceptions import ROSRuntimeError
    from openral_rskill import ros_action_rskill as mod

    result = SimpleNamespace(error_code=SimpleNamespace(val=99999))
    skill = _make_skill_with_fake_action(
        _moveit_manifest(), _FakeResultWrapper(status=6, result=result)
    )
    skill._interface_type = type("_FakeIDL", (), {"Goal": dict})
    monkeypatch.setattr(mod, "_set_message_fields", lambda _msg, _fields: None)
    monkeypatch.setattr(skill, "_start_state_collision_hint", lambda: "")
    skill._goal_dict = {"request": {"allowed_planning_time": 5.0}}
    now = [100.0]
    waits = {"goal-accept": 0.0, "result": planned_s}

    def poll(_future: Any, *, what: str, **_k: Any) -> None:
        now[0] += waits[what]

    monkeypatch.setattr(skill, "_poll_future", poll)
    monkeypatch.setattr(mod, "time", SimpleNamespace(monotonic=lambda: now[0]))
    with pytest.raises(ROSRuntimeError, match="error_code") as err:
        skill._send_action_goal_and_await_result()
    # Also when a path was found and then refused: "no path found" would be a guess.
    assert ("no plan within the 5 s allowed" in str(err.value)) is timed_out
    assert "no path found" not in str(err.value)


def test_the_planning_clock_starts_before_the_goal_is_sent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """MoveIt searches from the moment it accepts, which the client notices a little later.

    Started at the notice, a full 5 s search read as 4.99 s, and the bare 99999 was back.
    """
    from types import SimpleNamespace

    from openral_core.exceptions import ROSRuntimeError
    from openral_rskill import ros_action_rskill as mod

    result = SimpleNamespace(error_code=SimpleNamespace(val=99999))
    skill = _make_skill_with_fake_action(
        _moveit_manifest(), _FakeResultWrapper(status=6, result=result)
    )
    skill._interface_type = type("_FakeIDL", (), {"Goal": dict})
    monkeypatch.setattr(mod, "_set_message_fields", lambda _msg, _fields: None)
    monkeypatch.setattr(skill, "_start_state_collision_hint", lambda: "")
    skill._goal_dict = {"request": {"allowed_planning_time": 5.0}}
    now = [100.0]
    waits = {"goal-accept": 0.02, "result": 4.99}

    def poll(_future: Any, *, what: str, **_k: Any) -> None:
        now[0] += waits[what]

    monkeypatch.setattr(skill, "_poll_future", poll)
    monkeypatch.setattr(mod, "time", SimpleNamespace(monotonic=lambda: now[0]))
    with pytest.raises(ROSRuntimeError, match="no plan within the 5 s allowed"):
        skill._send_action_goal_and_await_result()


def test_result_only_mode_raises_on_action_canceled() -> None:
    """STATUS_CANCELED (5) also fails — the operator cancelled the goal."""
    from openral_core.exceptions import ROSRuntimeError

    @dataclass
    class _NavResult:
        error_code: int = 0
        error_msg: str = ""

    wrapper = _FakeResultWrapper(status=5, result=_NavResult())  # STATUS_CANCELED
    skill = _make_skill_with_fake_action(_result_only_manifest(), wrapper)

    with pytest.raises(ROSRuntimeError, match="STATUS_CANCELED"):
        skill._send_action_goal_and_await_result()


def test_result_only_mode_returns_result_on_action_succeeded() -> None:
    """STATUS_SUCCEEDED (4) → return the result; happy path stays unchanged."""

    @dataclass
    class _NavResult:
        error_code: int = 0
        error_msg: str = ""

    wrapper = _FakeResultWrapper(status=4, result=_NavResult())  # STATUS_SUCCEEDED
    skill = _make_skill_with_fake_action(_result_only_manifest(), wrapper)

    result = skill._send_action_goal_and_await_result()
    assert isinstance(result, _NavResult)


_NAV_GOAL: dict[str, Any] = {
    "pose": {
        "header": {"frame_id": "map"},
        "pose": {
            "position": {"x": 4.0, "y": 0.0, "z": 0.0},
            "orientation": {"x": 0.0, "y": 0.0, "z": 0.0, "w": 1.0},
        },
    },
    "behavior_tree": "",
}


def _nav_skill(status: int, error_code: int, error_msg: str) -> ROSActionRskill:
    """Result-only adapter over a faked client returning a NavigateToPose-shaped result.

    With ROS sourced the goal is applied to the real ``nav2_msgs`` Goal (via
    ``rosidl_runtime_py``) and the result is the real IDL Result, so the summary walks
    real rosidl slots; without ROS, synthetic stand-ins with the same fields.
    """

    @dataclass
    class _NavResult:
        error_code: int = 0
        error_msg: str = ""

    result: Any = _NavResult(error_code, error_msg)
    nav_idl: Any = None
    try:
        from nav2_msgs.action import NavigateToPose  # reason: ROS-only IDL, absent on bare hosts

        nav_idl = NavigateToPose
        result = NavigateToPose.Result(error_code=error_code, error_msg=error_msg)
    except ImportError:
        pass
    skill = _make_skill_with_fake_action(
        _result_only_manifest(), _FakeResultWrapper(status=status, result=result)
    )
    if nav_idl is not None:
        skill._interface_type = nav_idl
    else:  # the fallback setter writes nested dicts onto a plain object
        skill._interface_type = type("_FakeIDL", (), {"Goal": type("Goal", (), {})})
    skill._goal_dict = _NAV_GOAL
    return skill


def test_result_only_success_reports_the_goal_and_the_result() -> None:
    """A Nav2 success says what was sent and what came back, not just "completed".

    2026-11-11: the reasoner saw only ``trace=…`` for a SUCCEEDED drive that stopped
    0.2 m short (inside Nav2's goal tolerance) and re-issued the same goal twice.
    """

    skill = _nav_skill(status=4, error_code=0, error_msg="")
    skill._info = skill._info.model_copy(update={"state": RSkillState.ACTIVE})
    with pytest.raises(ROSRskillGoalSatisfied) as done:
        skill.step(world_state=None)  # type: ignore[arg-type]
    assert str(done.value) == (
        "wrapped result-only action completed: status=STATUS_SUCCEEDED "
        "result{error_code=0} goal{pose.header.frame_id=map pose.pose.position.x=4 "
        "pose.pose.position.y=0 pose.pose.position.z=0 pose.pose.orientation.x=0 "
        "pose.pose.orientation.y=0 pose.pose.orientation.z=0 pose.pose.orientation.w=1}"
    )


def test_result_only_failure_reports_the_goal_with_its_reason() -> None:
    """A failure carries the same status/result/goal line, so a replan sees the target."""
    from openral_core.exceptions import ROSRuntimeError

    skill = _nav_skill(status=6, error_code=104, error_msg="Goal was outside the costmap")
    with pytest.raises(ROSRuntimeError) as failed:
        skill._send_action_goal_and_await_result()
    message = str(failed.value)
    assert "status=STATUS_ABORTED result{error_code=104 error_msg=Goal was outside" in message
    assert "goal{pose.header.frame_id=map pose.pose.position.x=4" in message


def test_outcome_summary_stays_on_one_line() -> None:
    """A multi-line server message cannot split the reasoner's one-line EXECUTION record."""
    from openral_rskill.ros_action_rskill import _summarize_wrapped_outcome

    line = _summarize_wrapped_outcome(
        "STATUS_ABORTED", {"error_code": 104, "error_msg": "no path\n\tcostmap blocked"}, {}
    )
    assert (
        line
        == "status=STATUS_ABORTED result{error_code=104 error_msg=no path costmap blocked} goal{}"
    )


def test_outcome_summary_leads_with_the_error_and_drops_result_headers() -> None:
    """A MoveIt abort is mostly zero-filled headers: the error code must survive the bound."""
    from types import SimpleNamespace

    from openral_rskill.ros_action_rskill import _summarize_wrapped_outcome

    header = {"stamp": {"sec": 0, "nanosec": 0}, "frame_id": "world"}
    result = {
        "trajectory_start": {"joint_state": {"header": header}},
        "planned_trajectory": {"joint_trajectory": {"header": header}},
        "planning_time": 0.5,
        "error_code": SimpleNamespace(val=-1),  # MoveItErrorCodes reads as its .val
    }
    line = _summarize_wrapped_outcome("STATUS_ABORTED", result, {})
    assert line == "status=STATUS_ABORTED result{error_code=-1 planning_time=0.5} goal{}"


def test_outcome_summary_is_bounded() -> None:
    """A large result (or goal) never floods the reasoner's EXECUTION line."""
    from openral_rskill.ros_action_rskill import (
        _OUTCOME_SUMMARY_MAX_CHARS,
        _summarize_wrapped_outcome,
    )

    line = _summarize_wrapped_outcome(
        "STATUS_SUCCEEDED", {f"f{i}": "x" * 40 for i in range(50)}, _NAV_GOAL
    )
    assert len(line) == _OUTCOME_SUMMARY_MAX_CHARS
    assert line.endswith("…")


# ── _merge_nested + goal_params_json merge ──────────────────────────────────


def test_merge_nested_leaves_replace() -> None:
    """Scalar leaves: overrides win."""
    base = {"a": 1, "b": 2, "c": 3}
    overrides = {"b": 99}
    assert _merge_nested(base, overrides) == {"a": 1, "b": 99, "c": 3}
    # Original inputs untouched.
    assert base == {"a": 1, "b": 2, "c": 3}


def test_merge_nested_recurses_dicts() -> None:
    """Dict-vs-dict at the same key recurses; sibling keys preserved."""
    base = {"pose": {"position": {"x": 0.0, "y": 0.0, "z": 0.0}, "frame_id": "map"}}
    overrides = {"pose": {"position": {"x": 1.5}}}
    out = _merge_nested(base, overrides)
    assert out == {
        "pose": {
            "position": {"x": 1.5, "y": 0.0, "z": 0.0},  # y/z from base
            "frame_id": "map",  # frame_id from base
        }
    }


def test_merge_nested_arrays_replace_verbatim() -> None:
    """Arrays don't element-wise merge — overrides win whole."""
    base = {"joint_targets": [0.1, 0.2, 0.3], "speed": 1.0}
    overrides = {"joint_targets": [0.5, 0.6]}
    assert _merge_nested(base, overrides) == {
        "joint_targets": [0.5, 0.6],  # length-2 wins; no padding from base
        "speed": 1.0,
    }


def test_merge_nested_override_only_keys_get_added() -> None:
    """Keys present only in overrides land in the output."""
    base = {"a": 1}
    overrides = {"b": 2, "nested": {"x": 10}}
    assert _merge_nested(base, overrides) == {"a": 1, "b": 2, "nested": {"x": 10}}


def test_merge_nested_dict_replaces_scalar_in_base() -> None:
    """If base has a scalar but override has a dict, override wins."""
    base = {"k": 5}
    overrides = {"k": {"nested": True}}
    assert _merge_nested(base, overrides) == {"k": {"nested": True}}


def test_rosaction_rskill_constructor_accepts_goal_params_json() -> None:
    """Adapter accepts the new kwarg + stores it on self."""
    skill = ROSActionRskill(
        manifest=_result_only_manifest(),
        ros_node=None,
        robot_description=None,
        prompt="navigate",
        prompt_metadata_json="",
        goal_params_json='{"pose": {"position": {"x": 1.5}}}',
    )
    assert skill._goal_params_json == '{"pose": {"position": {"x": 1.5}}}'


def test_rosaction_rskill_default_goal_params_json_is_empty() -> None:
    """Backward-compat: omitting the kwarg keeps today's empty default."""
    skill = ROSActionRskill(
        manifest=_result_only_manifest(),
        ros_node=None,
        robot_description=None,
        prompt="navigate",
        prompt_metadata_json="",
    )
    assert skill._goal_params_json == ""


def test_constructor_rejects_manifest_without_ros_integration() -> None:
    """Defence-in-depth: even if a synthetic manifest sneaks past the
    schema-side validator, the adapter rejects it."""
    bad_manifest = _trajectory_manifest().model_copy(update={"ros_integration": None})
    with pytest.raises(ROSConfigError, match="ros_integration"):
        _make_skill(bad_manifest, _two_dof_robot())


# ── #nav goal-build: nested IDL application + flattened-params rejection ───────


def test_set_message_fields_applies_correct_nesting() -> None:
    # The manifest's nested default_goal_json shape must apply cleanly to a real
    # geometry_msgs/PoseStamped (the rosidl_runtime_py production path).
    geometry_msgs = pytest.importorskip("geometry_msgs.msg")
    ps = geometry_msgs.PoseStamped()
    _set_message_fields(
        ps, {"header": {"frame_id": "map"}, "pose": {"position": {"x": 3.5, "y": 2.1}}}
    )
    assert ps.header.frame_id == "map"
    assert ps.pose.position.x == 3.5
    assert ps.pose.position.y == 2.1


def test_set_message_fields_rejects_flattened_pose() -> None:
    # The exact LLM mistake that broke nav2-navigate-to-pose: position/orientation
    # hoisted to the PoseStamped level (instead of under pose.pose). PoseStamped has
    # no such field, so application must raise — this is what the adapter wraps into
    # an actionable ROSConfigError the reasoner can replan on.
    geometry_msgs = pytest.importorskip("geometry_msgs.msg")
    ps = geometry_msgs.PoseStamped()
    flattened = {
        "header": {"frame_id": "map"},
        "pose": {"position": {"x": 0.0}},
        "position": {"x": 3.5},  # misplaced
        "orientation": {"w": 1.0},  # misplaced
    }
    with pytest.raises((AttributeError, TypeError, ValueError)):
        _set_message_fields(ps, flattened)


def test_merge_nested_flattened_override_surfaces_bad_keys() -> None:
    # A flattened override deep-merges into extra top-level keys on the PoseStamped
    # (header, pose, position, orientation) — the structural smell the goal-build
    # then rejects.
    default = {"pose": {"header": {"frame_id": "base_link"}, "pose": {"position": {"x": 0.0}}}}
    override = {"pose": {"position": {"x": 3.5}, "orientation": {"w": 1.0}}}
    merged = _merge_nested(default, override)
    assert sorted(merged["pose"]) == ["header", "orientation", "pose", "position"]


# ── Trajectory replay: paced by time_from_start, done only once reached ──────
#
# Regression for the MoveIt replay reporting success as soon as the last
# waypoint was *sent*: the runner ticks ``step()`` at its control rate, the
# adapter advanced one waypoint per call regardless of the plan's
# ``time_from_start`` or the measured joints, and raised
# ``ROSRskillGoalSatisfied`` one tick after the last waypoint went out — with the
# arm nowhere near it (DsslRobot/openral 1d5b739a7: tool 0.6 m from the goal).
# Real in-tree manifest + robot, real ``trajectory_msgs`` / ``builtin_interfaces``
# IDL for the planned trajectory; the MoveGroup result envelope arrives through
# the ``_FakeActionClient`` graph-boundary double above (``moveit_msgs`` is not
# required).

_REPO_ROOT = Path(__file__).resolve().parents[2]
_PANDA_ARM = [f"panda_joint{i}" for i in range(1, 8)]
#: the Franka home pose the planned trajectory ends at.
_PANDA_HOME = [0.0, -0.785, 0.0, -2.356, 0.0, 1.571, 0.785]
_TICK_S = 1.0 / 30.0  # the runner's default control rate


def _panda_world_state(robot: RobotDescription, positions: list[float]) -> WorldState:
    """A measured snapshot in ``robot.joints`` order (what the runner hands ``step``)."""
    return WorldState(
        stamp_ns=0,
        joint_state=JointState(
            name=[j.name for j in robot.joints], position=list(positions), stamp_ns=0
        ),
    )


@dataclass
class _FakeMoveGroupGoal:
    """``MoveGroup.Goal``'s ``request``, as the dict ``set_message_fields`` copies in."""

    request: dict[str, Any] = field(default_factory=dict)
    SLOT_TYPES: ClassVar[tuple[None]] = (None,)  # rosidl reads it: not a nested-message array

    @staticmethod
    def get_fields_and_field_types() -> dict[str, str]:
        return {"request": "dict"}


def _moveit_replay_skill(times_s: list[float]) -> tuple[ROSActionRskill, RobotDescription]:
    """``rskill-moveit`` on the Franka, the wrapped server answering a timed plan.

    The plan moves the 7 arm joints linearly from all-zero to ``_PANDA_HOME``,
    waypoint ``k`` at ``times_s[k]`` — the shape MoveIt's time parameterisation
    returns.
    """
    trajectory_msgs = pytest.importorskip("trajectory_msgs.msg")
    builtin_interfaces = pytest.importorskip("builtin_interfaces.msg")
    manifest = RSkillManifest.from_yaml(str(_REPO_ROOT / "rskills/rskill-moveit/rskill.yaml"))
    robot = RobotDescription.from_yaml(str(_REPO_ROOT / "robots/franka_panda/robot.yaml"))
    jt = trajectory_msgs.JointTrajectory(joint_names=_PANDA_ARM)
    for k, t in enumerate(times_s):
        frac = k / (len(times_s) - 1)
        point = trajectory_msgs.JointTrajectoryPoint(positions=[frac * g for g in _PANDA_HOME])
        point.time_from_start = builtin_interfaces.Duration(
            sec=int(t), nanosec=round((t - int(t)) * 1e9)
        )
        jt.points.append(point)
    result = _FakeMoveGroupResult(planned_trajectory=_FakePlannedTrajectory(joint_trajectory=jt))
    skill = ROSActionRskill(
        manifest=manifest,
        ros_node=None,  # no node → the replay is timed on time.monotonic()
        robot_description=robot,
        prompt="move to home",
        prompt_metadata_json="",
    )
    skill._interface_kind = "action"
    skill._interface_type = type("_FakeIDL", (), {"Goal": _FakeMoveGroupGoal})
    skill._client = _FakeActionClient(_FakeResultWrapper(status=4, result=result))
    skill._goal_dict = {}
    skill._info = skill._info.model_copy(update={"state": RSkillState.ACTIVE})
    return skill, robot


def test_replay_never_reports_goal_satisfied_while_the_arm_has_not_moved(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Drives that never follow → a typed deadline failure, never ``GoalSatisfied``.

    On the pre-fix adapter the fourth ``step()`` of a three-waypoint plan raised
    ``ROSRskillGoalSatisfied("emitted all 3 waypoints")`` while every measured
    joint still sat at the start, up to 2.356 rad from the final waypoint.
    """
    from openral_rskill import ros_action_rskill

    monkeypatch.setattr(ros_action_rskill, "_REPLAY_SETTLE_TIMEOUT_S", 0.3, raising=False)
    skill, robot = _moveit_replay_skill([0.0, 0.2, 0.4])
    stuck = _panda_world_state(robot, [0.0] * len(robot.joints))  # the arm never moves
    t0 = time.monotonic()
    with pytest.raises(ROSDeadlineMissed, match="final waypoint"):
        for tick in range(300):
            try:
                skill.step(stuck)
            except ROSRskillGoalSatisfied as exc:
                pytest.fail(
                    f"goal satisfied on tick {tick} with every arm joint still at 0.0 "
                    f"(final waypoint up to 2.356 rad away): {exc}"
                )
            time.sleep(_TICK_S)
    # Not before the 0.2 s step to the next waypoint plus the 0.3 s settle bound.
    assert time.monotonic() - t0 >= 0.5


def test_a_blocked_replay_fails_after_one_step_not_after_the_whole_plan(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Aisle v14B: a finger hooked on a tote rim held a 35 s plan's goal for 45 s. The
    replay commands at most the next waypoint, so the arm not reaching it within that step
    plus the settle bound is the failure; the rest of the plan is never waited out."""
    from openral_rskill import ros_action_rskill

    monkeypatch.setattr(ros_action_rskill, "_REPLAY_SETTLE_TIMEOUT_S", 0.3, raising=False)
    skill, robot = _moveit_replay_skill([0.0, 0.1, 30.0])
    stuck = _panda_world_state(robot, [0.0] * len(robot.joints))
    t0 = time.monotonic()
    with pytest.raises(ROSDeadlineMissed, match="past the next waypoint"):
        for _ in range(1000):
            skill.step(stuck)
            time.sleep(_TICK_S)
    assert time.monotonic() - t0 < 5.0


def test_a_goal_s_arrival_tolerance_counts_a_sagging_arm_as_arrived() -> None:
    """Aisle v23B: an Isaac twin's shoulder settles 0.083 rad short of home under gravity.
    The default 0.05 never counted it arrived; the goal's ``arrival_tolerance_rad`` does,
    and is never sent to MoveGroup as a goal field."""
    from openral_rskill.ros_action_rskill import take_arrival_tolerance

    goal = {"arrival_tolerance_rad": 0.1, "request": {"group_name": "openral_home"}}
    assert take_arrival_tolerance(goal) == 0.1 and "arrival_tolerance_rad" not in goal
    with pytest.raises(ROSConfigError, match="arrival_tolerance_rad"):
        take_arrival_tolerance({"arrival_tolerance_rad": 2.0})
    for tolerance, arrives in ((0.1, True), (take_arrival_tolerance({}), False)):
        skill, robot = _moveit_replay_skill([0.0, 0.1])
        skill._arrival_tol = tolerance
        skill.step(_panda_world_state(robot, [0.0] * len(robot.joints)))  # plans
        final = skill._waypoints[-1]
        sagged = [v - 0.083 if i == 1 else v for i, v in enumerate(final)]
        try:
            for _ in range(int(1.0 / _TICK_S)):
                skill.step(_panda_world_state(robot, sagged))
                time.sleep(_TICK_S)
        except ROSRskillGoalSatisfied:
            assert arrives
        else:
            assert not arrives


def test_the_arrival_allowance_never_reaches_a_prismatic_joint() -> None:
    """Review of #802: the allowance is radians; the AMR's lift (prismatic, metres) keeps the
    default, or it would count as arrived 10 cm off its target."""
    manifest = RSkillManifest.from_yaml(str(_REPO_ROOT / "rskills/rskill-moveit/rskill.yaml"))
    amr = RobotDescription.from_yaml(str(_REPO_ROOT / "robots/openamrobot_v2/robot.yaml"))
    skill = ROSActionRskill(
        manifest=manifest,
        ros_node=None,
        robot_description=amr,
        prompt="move home",
        prompt_metadata_json="",
    )
    skill._arrival_tol = 0.1
    assert "lift_joint" in skill._prismatic
    assert skill._joint_tol("lift_joint") == 0.05
    assert skill._joint_tol("left_joint2") == 0.1
    from openral_rskill.ros_action_rskill import MAX_ARRIVAL_TOLERANCE_RAD, take_arrival_tolerance

    with pytest.raises(ROSConfigError, match="arrival_tolerance_rad"):
        take_arrival_tolerance({"arrival_tolerance_rad": MAX_ARRIVAL_TOLERANCE_RAD + 0.01})


def test_replay_paces_by_time_from_start_and_completes_once_reached() -> None:
    """An arm that tracks every command: waypoints go out on schedule, then success."""
    times_s = [0.0, 0.3, 0.6]
    skill, robot = _moveit_replay_skill(times_s)
    measured = _panda_world_state(robot, [0.0] * len(robot.joints))
    emitted: list[tuple[float, list[float]]] = []
    t0 = time.monotonic()
    with pytest.raises(ROSRskillGoalSatisfied, match="reached the final of 3 waypoints"):
        for _ in range(300):
            action = _one(skill.step(measured))
            assert action.joint_targets is not None
            emitted.append((time.monotonic() - t0, action.joint_targets[0]))
            measured = _panda_world_state(robot, action.joint_targets[0])  # drives follow
            time.sleep(_TICK_S)
    waypoints = skill._waypoints
    moving = next(i for i, v in enumerate(waypoints[-1]) if v != waypoints[0][i])
    path = [target[moving] for _, target in emitted]
    span = waypoints[-1][moving] - waypoints[0][moving]
    steps = [(b - a) / span for a, b in pairs(path)]
    assert all(step >= 0.0 for step in steps), "replay went backwards"
    # Small steps along the plan, never a whole waypoint at once (aisle v20B: a waypoint
    # jump led the hand by 10.1 cm and the kernel's brake held the arm).
    assert max(steps) < 0.25
    assert emitted[-1][1] == waypoints[-1], "the final waypoint must reach the drives"
    for elapsed, target in emitted:
        due = times_s[0] + (target[moving] - waypoints[0][moving]) / span * times_s[-1]
        assert elapsed >= due - 0.05, "commanded ahead of the plan's clock"
    # Held, not streamed: ~0.6 s of plan at 30 Hz is far more than 3 ticks.
    assert len(emitted) >= 10


# ── unmoved-joint padding is read by joint name ──────────────────────────────


def test_unmoved_joint_padding_is_read_by_name_not_index() -> None:
    """``/joint_states`` order is the publisher's, not ``RobotDescription.joints``.

    The planner moves only ``j_a``; ``j_b`` must be held at *its* measured value
    even when the measurement lists the joints in another order.
    """
    skill = _make_skill(_trajectory_manifest(), _two_dof_robot())
    skill._interface_kind = "action"
    reordered = WorldState(
        stamp_ns=0, joint_state=JointState(name=["j_b", "j_a"], position=[0.7, 0.1], stamp_ns=0)
    )
    skill._capture_unmoved_joint_padding(reordered)
    plan = _FakeMoveGroupResult(
        planned_trajectory=_FakePlannedTrajectory(
            joint_trajectory=_FakeJointTrajectory(
                joint_names=["j_a"], points=[_FakeJointTrajectoryPoint(positions=[0.3])]
            )
        )
    )
    skill._send_action_goal_and_await_result = lambda: plan  # type: ignore[method-assign]
    skill._dispatch_and_cache_result()
    assert skill._waypoints == [[0.3, 0.7]]


def test_unmeasured_unmoved_joint_is_refused_not_zero_filled() -> None:
    """A held joint with no measurement must not be commanded to a made-up 0.0."""
    from openral_core import ROSPerceptionStale

    skill = _make_skill(_trajectory_manifest(), _two_dof_robot())
    skill._interface_kind = "action"
    skill._capture_unmoved_joint_padding(
        WorldState(stamp_ns=0, joint_state=JointState(name=["j_a"], position=[0.1], stamp_ns=0))
    )
    plan = _FakeMoveGroupResult(
        planned_trajectory=_FakePlannedTrajectory(
            joint_trajectory=_FakeJointTrajectory(
                joint_names=["j_a"], points=[_FakeJointTrajectoryPoint(positions=[0.3])]
            )
        )
    )
    skill._send_action_goal_and_await_result = lambda: plan  # type: ignore[method-assign]
    with pytest.raises(ROSPerceptionStale, match="j_b"):
        skill._dispatch_and_cache_result()


@pytest.mark.parametrize("status", ["stale", "error"])
def test_stale_joint_state_snapshot_is_refused(status: str) -> None:
    """The aggregator zero-fills a missing joint_state and flags it; never replay on it."""
    from openral_core import ROSPerceptionStale

    skill = _make_skill(_trajectory_manifest(), _two_dof_robot())
    stale = WorldState(
        stamp_ns=0,
        joint_state=JointState(name=["j_a", "j_b"], position=[0.0, 0.0], stamp_ns=0),
        diagnostics={"joint_state": status},
    )
    with pytest.raises(ROSPerceptionStale, match=status):
        skill._capture_unmoved_joint_padding(stale)


@pytest.mark.parametrize("allowed", [600, float("inf"), float("nan"), "5", True, None])
def test_goal_params_cannot_ask_for_an_endless_plan(allowed: Any) -> None:
    """A plan that is given up on is not cancelled: it keeps MoveIt busy for all its time.

    An invalid plan, not a configuration error: that would retire the skill for one bad goal.
    """
    from openral_core.exceptions import ROSReasonerInvalidPlan

    skill = ROSActionRskill(
        manifest=_moveit_manifest(),
        ros_node=None,
        robot_description=None,
        prompt="move",
        prompt_metadata_json="",
        goal_params_json=json.dumps({"request": {"allowed_planning_time": allowed}}),
    )
    with pytest.raises(ROSReasonerInvalidPlan, match=r"allowed_planning_time must be .* up to 15"):
        skill._configure_impl()


# ── a MoveGroup replay goal stays plan_only ──────────────────────────────────


@pytest.mark.parametrize(
    "override",
    [
        {"planning_options": {"plan_only": False}},
        {"planning_options": {"plan_only": 0}},
        {"planning_options": None},
    ],
)
def test_goal_params_cannot_turn_off_plan_only(override: dict[str, Any]) -> None:
    """``goal_params_json`` must not let move_group execute a plan OpenRAL replays."""
    manifest = RSkillManifest.from_yaml(str(_REPO_ROOT / "rskills/rskill-moveit/rskill.yaml"))
    skill = ROSActionRskill(
        manifest=manifest,
        ros_node=None,
        robot_description=None,
        prompt="move",
        prompt_metadata_json="",
        goal_params_json=json.dumps(override),
    )
    with pytest.raises(ROSConfigError, match="plan_only"):
        skill._configure_impl()


# ── a blocking wrapped wait sees the enclosing goal's cancel / deadline ──────


_CancelPolicy = str  # "accept" | "reject" | "ignore"


@pytest.fixture
def fibonacci_server() -> Any:
    """A real ``rclpy`` Fibonacci ``ActionServer`` whose goals run until cancelled.

    Yields ``start(policy) -> (node, action_name, terminal)``; ``terminal`` records
    the status the server finalized each goal with. Skips when ROS is not sourced.
    """
    rclpy = pytest.importorskip("rclpy")
    fibonacci = pytest.importorskip("example_interfaces.action").Fibonacci
    import threading
    import uuid

    from rclpy.action import ActionServer, CancelResponse
    from rclpy.callback_groups import ReentrantCallbackGroup
    from rclpy.context import Context
    from rclpy.executors import MultiThreadedExecutor

    ctx = Context()
    rclpy.init(context=ctx)
    node = rclpy.create_node(f"cancel_test_{uuid.uuid4().hex[:8]}", context=ctx)
    executor = MultiThreadedExecutor(context=ctx)
    executor.add_node(node)
    stop = threading.Event()
    terminal: list[str] = []
    servers: list[Any] = []

    def start(policy: _CancelPolicy) -> tuple[Any, str, list[str]]:
        name = f"fib_{uuid.uuid4().hex[:8]}"

        def execute(goal_handle: Any) -> Any:
            while not stop.is_set():
                if goal_handle.is_cancel_requested and policy == "accept":
                    goal_handle.canceled()
                    terminal.append("canceled")
                    return fibonacci.Result()
                time.sleep(0.01)
            goal_handle.abort()
            terminal.append("aborted")
            return fibonacci.Result()

        def on_cancel(_req: Any) -> Any:
            return CancelResponse.REJECT if policy == "reject" else CancelResponse.ACCEPT

        servers.append(
            ActionServer(
                node,
                fibonacci,
                name,
                execute_callback=execute,
                cancel_callback=on_cancel,
                callback_group=ReentrantCallbackGroup(),
            )
        )
        return node, name, terminal

    start.stop = stop  # type: ignore[attr-defined]  # reason: lets a test end the held goals
    spin = threading.Thread(target=executor.spin, daemon=True)
    spin.start()
    try:
        yield start
    finally:
        stop.set()
        executor.shutdown(timeout_sec=2.0)
        spin.join(timeout=2.0)
        for server in servers:
            server.destroy()
        node.destroy_node()
        rclpy.shutdown(context=ctx)


def _skill_on_real_server(node: Any, name: str) -> ROSActionRskill:
    fibonacci = pytest.importorskip("example_interfaces.action").Fibonacci
    from rclpy.action import ActionClient

    skill = _make_skill(_result_only_manifest(), description=None)
    skill._interface_kind = "action"
    skill._interface_type = fibonacci
    skill._client = ActionClient(node, fibonacci, name)
    assert skill._client.wait_for_server(timeout_sec=5.0)
    skill._goal_dict = {"order": 3}
    skill._result_deadline_s = 30.0
    skill.stop_check = lambda: "cancel requested"
    return skill


def test_result_wait_stops_and_cancels_when_the_enclosing_goal_ends(
    fibonacci_server: Any,
) -> None:
    """The runner cannot interrupt a blocking ``step()``; the adapter must poll ``stop_check``.

    Without it a cancelled / timed-out ``ExecuteRskill`` left Nav2 driving until the
    adapter's own result deadline. The adapter keeps the goal until the wrapped server
    reports it terminal, so the runner never accepts a new goal over a running one.
    """
    node, name, terminal = fibonacci_server("accept")
    skill = _skill_on_real_server(node, name)
    t0 = time.monotonic()
    with pytest.raises(ROSDeadlineMissed, match="cancel requested"):
        skill._send_action_goal_and_await_result()
    assert time.monotonic() - t0 < 5.0
    assert terminal == ["canceled"], "the wrapped goal must have ended before we returned"


def test_every_wait_for_the_wrapped_goal_shows_that_it_waits(fibonacci_server: Any) -> None:
    """The deadman stops the robot when ``while_waiting`` falls silent, so no wait may leave it
    out: neither the result's nor the cancel's, which cannot be stopped."""
    node, name, terminal = fibonacci_server("accept")
    skill = _skill_on_real_server(node, name)
    waits: list[float] = []
    stopping: list[int] = []

    def stop() -> str | None:
        if len(waits) > 20:
            stopping.append(len(waits))
        return "cancel requested" if stopping else None

    skill.stop_check = stop
    skill.while_waiting = lambda: waits.append(time.monotonic())
    with pytest.raises(ROSDeadlineMissed, match="cancel requested"):
        skill._send_action_goal_and_await_result()
    assert terminal == ["canceled"]
    assert stopping[0] < len(waits), "the wait for the cancel showed nothing"


def test_rejected_cancel_fails_the_goal_loudly(fibonacci_server: Any) -> None:
    from openral_core.exceptions import ROSRuntimeError

    node, name, terminal = fibonacci_server("reject")
    skill = _skill_on_real_server(node, name)
    with pytest.raises(ROSRuntimeError, match="rejected the cancel"):
        skill._send_action_goal_and_await_result()
    assert terminal == []


def test_cancel_without_a_terminal_result_is_bounded(
    fibonacci_server: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A server that accepts the cancel but keeps running fails the goal within the bound."""
    from openral_core.exceptions import ROSRuntimeError
    from openral_rskill import ros_action_rskill

    monkeypatch.setattr(ros_action_rskill, "_CANCEL_CONFIRM_TIMEOUT_S", 0.5)
    node, name, _terminal = fibonacci_server("ignore")
    skill = _skill_on_real_server(node, name)
    t0 = time.monotonic()
    with pytest.raises(ROSRuntimeError, match="not confirmed terminated"):
        skill._send_action_goal_and_await_result()
    assert time.monotonic() - t0 < 3.0


@pytest.mark.parametrize(
    ("policy", "after_s"),
    [("accept", None), ("reject", 0.5), ("ignore", 0.5)],
    ids=["confirmed", "refused", "no-end-reported"],
)
def test_an_unconfirmed_cancel_is_reported_until_the_server_ends_the_goal(
    fibonacci_server: Any,
    monkeypatch: pytest.MonkeyPatch,
    policy: _CancelPolicy,
    after_s: float | None,
) -> None:
    """The server may still drive the robot. The runner has it stopped long before the wait for
    the confirmation is over, and it stays reported until the server says that the goal ended."""
    from openral_core.exceptions import ROSRuntimeError
    from openral_rskill import ros_action_rskill

    monkeypatch.setattr(ros_action_rskill, "_CANCEL_UNCONFIRMED_S", 0.5)
    monkeypatch.setattr(ros_action_rskill, "_CANCEL_CONFIRM_TIMEOUT_S", 1.5)
    node, name, terminal = fibonacci_server(policy)
    skill = _skill_on_real_server(node, name)
    asked: list[float] = []
    reports: list[tuple[bool, float]] = []

    def stop() -> str:
        asked.append(time.monotonic())
        return "cancel requested"

    skill.stop_check = stop
    skill.report_unconfirmed_cancel = lambda open_: reports.append((open_, time.monotonic()))
    with pytest.raises(ROSDeadlineMissed if after_s is None else ROSRuntimeError):
        skill._send_action_goal_and_await_result()
    if after_s is None:
        assert reports == []
        return
    assert [open_ for open_, _ in reports] == [True], "reported once, and not as ended"
    assert after_s <= reports[0][1] - asked[0] < after_s + 0.7
    fibonacci_server.stop.set()  # the server ends the goal at last
    deadline = time.monotonic() + 5.0
    while len(reports) < 2 and time.monotonic() < deadline:
        time.sleep(0.01)
    assert [open_ for open_, _ in reports] == [True, False]
    assert terminal == ["aborted"]


def test_a_refused_cancel_of_a_goal_that_ends_at_that_moment_is_not_reported(
    fibonacci_server: Any,
) -> None:
    """A server refuses the cancel of a goal that has just ended, and its result comes a moment
    later. The robot was stopped for it, and a person had to reset it."""
    import threading

    node, name, terminal = fibonacci_server("reject")
    skill = _skill_on_real_server(node, name)
    reports: list[bool] = []

    def stop() -> str:
        threading.Timer(0.2, fibonacci_server.stop.set).start()
        return "cancel requested"

    skill.stop_check = stop
    skill.report_unconfirmed_cancel = reports.append
    with pytest.raises(ROSDeadlineMissed, match="cancel requested"):
        skill._send_action_goal_and_await_result()
    assert terminal == ["aborted"]
    assert reports == []
    assert skill.unterminated_result_future is None, "the runner would refuse the next goal"


# ── rejected goals name the server's lifecycle state ─────────────────────────


@pytest.mark.parametrize(
    ("server", "namespace", "expect"),
    [
        ("inactive", "", "lifecycle state 'inactive'"),
        ("active", "", "reported 'active' after the rejection"),
        ("plain", "", "is not a lifecycle node"),
        ("unspun", "", "did not report its lifecycle state"),
        # A relative interface name resolves in the client node's namespace, as the
        # ActionClient's does.
        ("inactive", "/robot1", "lifecycle state 'inactive'"),
    ],
)
def test_a_rejected_goal_names_its_servers_lifecycle_state(
    server: str, namespace: str, expect: str
) -> None:
    """Nav2's bt_navigator after an aborted bring-up (Spark, 2026-11-16) is a lifecycle node
    left inactive: it rejects every goal. The reasoner must read that, not a bare rejection;
    and a server that is slow to answer must not read as "not a lifecycle node"."""
    import threading

    rclpy = pytest.importorskip("rclpy")
    lifecycle = pytest.importorskip("rclpy.lifecycle")
    nav2_action = pytest.importorskip("nav2_msgs.action")
    from rclpy.action import ActionServer, GoalResponse
    from rclpy.executors import MultiThreadedExecutor

    context = rclpy.Context()
    rclpy.init(context=context, domain_id=93)
    ns = namespace or None
    host_name = f"rejection_probe_{server}"  # unique: a destroyed node lingers in the graph
    if server == "plain":
        host = rclpy.create_node(host_name, namespace=ns, context=context)
    else:
        host = lifecycle.LifecycleNode(host_name, namespace=ns, context=context)
    client = rclpy.create_node("rejection_probe_client", namespace=ns, context=context)
    # Unique per case: a destroyed node lingers in this process's graph cache.
    action_name = f"navigate_to_pose_{server}"
    action_name = action_name if namespace else f"/{action_name}"
    ActionServer(
        host,
        nav2_action.NavigateToPose,
        action_name,
        execute_callback=lambda handle: nav2_action.NavigateToPose.Result(),
        goal_callback=lambda goal: GoalResponse.REJECT,
    )
    if server != "plain":
        host.trigger_configure()
    if server == "active":
        host.trigger_activate()
    executor = MultiThreadedExecutor(context=context)
    if server != "unspun":  # on the graph, but nothing answers its services
        executor.add_node(host)
    executor.add_node(client)
    spin = threading.Thread(target=executor.spin, daemon=True)
    spin.start()
    manifest = _result_only_manifest()
    assert manifest.ros_integration is not None
    manifest = manifest.model_copy(
        update={
            "ros_integration": manifest.ros_integration.model_copy(
                update={"interface_name": action_name}
            )
        }
    )
    try:
        skill = ROSActionRskill(
            manifest=manifest,
            ros_node=client,
            robot_description=None,
            prompt="test",
            prompt_metadata_json="",
        )
        deadline = time.monotonic() + 5.0
        reason = ""
        while not reason and time.monotonic() < deadline:  # graph discovery
            reason = skill._rejection_reason()
        assert f"{namespace}/{host_name}" in reason
        assert expect in reason
        assert "restart" not in reason
    finally:
        executor.shutdown()
        host.destroy_node()
        client.destroy_node()
        rclpy.shutdown(context=context)


def test_a_moveit_start_measured_past_a_limit_is_sent_clamped() -> None:
    """q5090 h15: CheckStartStateBounds refuses a start a hair outside the limits.

    The Franka's joint4 range is [-3.0718, -0.0698]; at all-zero the skill sends
    MoveIt a start_state diff with joint4 clamped to its upper limit, nothing else.
    """
    skill, robot = _moveit_replay_skill([0.0, 0.2, 0.4])
    action = _one(skill.step(_panda_world_state(robot, [0.0] * len(robot.joints))))
    # The arm the plan moves owns the waypoint; the unplanned fingers are not commanded.
    assert action.joint_names == list(_PANDA_ARM)
    start = skill._client.sent_goal.request["start_state"]
    (limits,) = [j.position_limits for j in robot.joints if j.name == "panda_joint4"]
    assert limits is not None
    upper = limits[1]
    assert start == {
        "is_diff": True,
        "joint_state": {"name": ["panda_joint4"], "position": [upper]},
    }


def test_a_replay_never_runs_ahead_of_an_arm_the_kernel_holds() -> None:
    """q5090 aisle h17: the kernel's workspace brake held the hand at its last accepted
    command once the replay led it by `max_lead_m`; a replay paced by the clock alone kept
    leading further, every later chunk was held too, and the arm never moved. The replay
    commands at most the waypoint after the one the arm reached, and resumes when it follows."""
    times_s = [0.0, 0.05, 0.1, 0.15, 0.2]
    skill, robot = _moveit_replay_skill(times_s)
    start = [0.0] * len(robot.joints)
    held = _panda_world_state(robot, start)  # the arm stays at waypoint 0
    first = _one(skill.step(held)).joint_targets
    assert first is not None
    targets: list[float] = []
    for _ in range(int(0.4 / _TICK_S)):  # twice the plan's length on the clock
        action = _one(skill.step(held))
        assert action.joint_targets is not None
        targets = action.joint_targets[0]
        lo, hi = skill._waypoints[0], skill._waypoints[1]
        assert all(min(a, b) <= t <= max(a, b) for t, a, b in zip(targets, lo, hi, strict=True))
        time.sleep(_TICK_S)
    assert targets == skill._waypoints[1]  # and it is due by now
    # The hold lifts: the arm follows every command, and the plan completes.
    with pytest.raises(ROSRskillGoalSatisfied, match="reached the final of 5 waypoints"):
        command = skill._waypoints[1]
        for _ in range(300):
            command = _one(skill.step(_panda_world_state(robot, command))).joint_targets[0]  # type: ignore[index]
            time.sleep(_TICK_S)


def test_a_waypoint_not_yet_commanded_is_never_taken_as_reached() -> None:
    """A path that detours and comes back: the start lies within tolerance of waypoint 3,
    but the arm has not followed the detour. The replay still commands 1, 2, 3 in order."""
    skill = _make_skill(_trajectory_manifest(), _two_dof_robot())
    skill._result_consumed = True
    skill._waypoints = [[0.0, 0.0], [0.0, 1.0], [0.04, 1.0], [0.04, 0.0], [1.0, 0.0]]
    skill._planned_joints = [(0, "j_a"), (1, "j_b")]
    skill._info = skill._info.model_copy(update={"state": RSkillState.ACTIVE})
    start = WorldState(
        stamp_ns=0, joint_state=JointState(name=["j_a", "j_b"], position=[0.0, 0.0], stamp_ns=0)
    )
    sent = [_one(skill.step(start)).joint_targets for _ in range(4)]
    assert sent == [[[0.0, 0.0]], [[0.0, 1.0]], [[0.0, 1.0]], [[0.0, 1.0]]]  # waits at the detour


def test_a_retired_action_client_is_destroyed_despite_jazzys_second_removal(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Jazzy's ``ActionClient.destroy`` removes the waitable we already removed: ValueError."""
    import threading
    from types import SimpleNamespace

    from openral_rskill import ros_action_rskill as mod

    destroyed: list[str] = []

    class _JazzyClient:
        def destroy(self) -> None:
            destroyed.append("handle")
            raise ValueError("list.remove(x): x not in list")

    removed: list[object] = []
    fresh = object()
    fake = SimpleNamespace(
        _client=fresh,
        _interface_kind="action",
        _client_lock=threading.Lock(),
        _client_waits=False,
        _node=SimpleNamespace(remove_waitable=removed.append),
        unterminated_result_future=None,
    )
    monkeypatch.setattr(mod, "_ABANDONED_PLANS", [])
    mod._RETIRED_ACTION_CLIENTS[:] = [_JazzyClient()]
    try:
        mod.ROSActionRskill._shutdown_impl(fake)  # type: ignore[arg-type]  # duck-typed self
        assert destroyed == ["handle"]
        assert removed == [fresh]
        assert [fresh] == mod._RETIRED_ACTION_CLIENTS
        assert fake._client is None
    finally:
        mod._RETIRED_ACTION_CLIENTS.clear()


def test_a_client_whose_goal_never_confirmed_ended_stays_in_the_wait_set(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The runner refuses goals until that result future completes: it must be able to."""
    import threading
    from types import SimpleNamespace

    from openral_rskill import ros_action_rskill as mod

    removed: list[object] = []
    fake = SimpleNamespace(
        _client=object(),
        _interface_kind="action",
        _client_lock=threading.Lock(),
        _client_waits=False,
        _node=SimpleNamespace(remove_waitable=removed.append),
        unterminated_result_future=SimpleNamespace(done=lambda: False),
    )
    monkeypatch.setattr(mod, "_ABANDONED_PLANS", [])
    before = list(mod._RETIRED_ACTION_CLIENTS)
    monkeypatch.setattr(mod, "_UNTERMINATED_ACTION_CLIENTS", [])  # earlier tests' leftovers
    client = fake._client
    done = {"v": False}
    fake.unterminated_result_future = SimpleNamespace(done=lambda: done["v"])
    mod.ROSActionRskill._shutdown_impl(fake)  # type: ignore[arg-type]  # duck-typed self
    assert removed == [] and before == mod._RETIRED_ACTION_CLIENTS
    assert fake._client is None
    # Once its goal ends, the next action shutdown takes it out of the wait set and retires it.
    done["v"] = True
    nxt = SimpleNamespace(
        _client=object(),
        _interface_kind="action",
        _client_lock=threading.Lock(),
        _client_waits=False,
        _node=SimpleNamespace(remove_waitable=removed.append),
        unterminated_result_future=None,
    )
    mod._RETIRED_ACTION_CLIENTS.clear()
    mod.ROSActionRskill._shutdown_impl(nxt)  # type: ignore[arg-type]  # duck-typed self
    assert client in removed and client in mod._RETIRED_ACTION_CLIENTS
    assert not mod._UNTERMINATED_ACTION_CLIENTS
    mod._RETIRED_ACTION_CLIENTS.clear()
