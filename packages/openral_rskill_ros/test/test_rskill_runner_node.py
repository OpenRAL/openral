"""Integration tests for the ROS 2 reasoner/supervisor graph's ``rskill_runner_node``.

Drives the real ``RskillRunnerNode`` + the colocated ``_WorldStateLifecycleNode``
+ a real ``SafetyPassthroughNode`` through ``rclpy`` (in-process equivalent of
``launch_testing`` per the existing repo convention) and asserts the end-to-end topic flow
that the ROS 2 reasoner/supervisor graph's step 1 locks:

1. An ``ExecuteRskill`` goal accepted by ``rskill_runner_node``.
2. ``ActionChunk`` lands on ``/openral/candidate_action``.
3. ``safety_node`` republishes on ``/openral/safe_action`` (valid
   chunks pass through).
4. ``/diagnostics`` carries 1 Hz heartbeats from both nodes.
5. Every terminal ``ExecuteRskill.Result`` carries the typed
   ``failure_kind`` uint8 matching the CLAUDE.md §5 exception the
   dispatch path actually raised (``FAILURE_NONE`` on success).

Per CLAUDE.md §1.11 / §2: no mocks. The skill is a real
``rSkillBase`` subclass (``_ConstantSkill``) that emits a constant
six-DoF joint-position chunk — not a `MagicMock`. The
`WorldStateAggregator` is the production class; the skill_runner_node
calls ``aggregator.snapshot()`` in-process via the shared instance the
``compose_so100_runtime`` factory hands it.
"""

from __future__ import annotations

import itertools
import json
import os
import shutil
import subprocess
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest
import yaml
from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

if TYPE_CHECKING:
    from rclpy.executors import Executor
    from rclpy.publisher import Publisher

_ROS2_AVAILABLE = bool(os.environ.get("ROS_DISTRO"))

pytestmark = pytest.mark.skipif(
    not _ROS2_AVAILABLE,
    reason="ROS_DISTRO not set — these tests require a sourced ROS 2 installation.",
)


@pytest.mark.parametrize("checkout", [True, False], ids=["checkout", "no-checkout"])
def test_an_installed_copy_composes_from_the_checkouts_manifest(
    tmp_path: Path, checkout: bool
) -> None:
    """A colcon install copies the package out of the source tree, so nothing may be looked up
    relative to it: the SO-100 manifest comes from the checkout, or the error says that there
    is none (then the rSkill loader is a copy as well)."""
    site = tmp_path / "install/lib/python3.12/site-packages"
    shutil.copytree(
        _REPO / "packages/openral_rskill_ros/openral_rskill_ros", site / "openral_rskill_ros"
    )
    if not checkout:
        shutil.copytree(_REPO / "python/rskill/src/openral_rskill", site / "openral_rskill")
    code = (
        "import openral_rskill_ros.compose as compose, rclpy\n"
        "from openral_core.exceptions import ROSConfigError\n"
        "print(compose.__file__)\n"
        "rclpy.init()\n"
        "try: print('composed', compose.compose_so100_runtime().description.name)\n"
        "except ROSConfigError as exc: print('refused', exc)\n"
        "rclpy.shutdown()\n"
    )
    env = {k: v for k, v in os.environ.items() if k != "OPENRAL_REPO_ROOT"}
    env["PYTHONPATH"] = os.pathsep.join([str(site), env.get("PYTHONPATH", "")])
    done = subprocess.run(
        [sys.executable, "-c", code],
        cwd=tmp_path, env=env, capture_output=True, text=True, timeout=120, check=False,
    )  # fmt: skip
    assert done.returncode == 0, done.stdout + done.stderr
    assert str(site) in done.stdout, done.stderr
    assert ("composed so100_follower" if checkout else "OPENRAL_REPO_ROOT") in done.stdout, (
        done.stdout + done.stderr
    )


# ── Test fixtures ───────────────────────────────────────────────────────────


_REPO = Path(__file__).resolve().parents[3]


def _make_constant_skill() -> Any:
    """Return a real ``rSkillBase`` subclass — no mocks."""
    from openral_core.schemas import Action, ControlMode
    from openral_rskill.base import rSkillBase

    class _ConstantSkill(rSkillBase):
        """Six-DoF constant-joint-position skill for the F1 contract test."""

        def __init__(self) -> None:
            super().__init__(
                name="openral/test-constant-skill",
                version="0.1.0",
                role="s1",
                embodiment_tags=["so100_follower"],
            )

        def _configure_impl(self) -> None:
            pass

        def _activate_impl(self) -> None:
            pass

        def _deactivate_impl(self) -> None:
            pass

        def _shutdown_impl(self) -> None:
            pass

        def _step_impl(self, _world_state: Any) -> Action:
            return Action(
                control_mode=ControlMode.JOINT_POSITION,
                horizon=1,
                joint_targets=[[0.1, 0.2, 0.3, 0.4, 0.5, 0.6]],
            )

    skill = _ConstantSkill()
    skill.configure()
    skill.activate()
    return skill


def _local_skill_resolver(*_args: Any, **_kwargs: Any) -> Any:
    """Skill resolver that returns the in-tree constant skill — no HF Hub."""
    return _make_constant_skill()


def _make_named_skill(name: str) -> Any:
    """A real configured+activated 6-DoF so100 skill with a caller-chosen id."""
    from openral_core.schemas import Action, ControlMode
    from openral_rskill.base import rSkillBase

    class _NamedSkill(rSkillBase):
        def __init__(self) -> None:
            super().__init__(
                name=name, version="0.1.0", role="s1", embodiment_tags=["so100_follower"]
            )

        def _configure_impl(self) -> None:
            pass

        def _activate_impl(self) -> None:
            pass

        def _deactivate_impl(self) -> None:
            pass

        def _shutdown_impl(self) -> None:
            pass

        def _step_impl(self, _world_state: Any) -> Action:
            return Action(
                control_mode=ControlMode.JOINT_POSITION,
                horizon=1,
                joint_targets=[[0.0, 0.0, 0.0, 0.0, 0.0, 0.0]],
            )

    skill = _NamedSkill()
    skill.configure()
    skill.activate()
    return skill


@contextmanager
def _compose_harness(
    resolver: Any = None,
    *,
    runner_parameters: dict[str, Any] | None = None,
) -> Iterator[tuple[Any, Any, Any, dict[str, list[Any]]]]:
    """Compose world_state + skill_runner in one process; bring up safety_node.

    Yields ``(executor, runtime, safety_node, observed)`` where
    ``observed`` is a dict of typed message lists subscribed by the
    helper node. ``resolver`` overrides the default constant-skill resolver;
    ``runner_parameters`` are set on the skill_runner node before it is configured
    (e.g. the ``preload_*`` parameters read at on_activate).
    """
    import rclpy
    from openral_msgs.msg import ActionChunk
    from openral_rskill_ros.compose import compose_so100_runtime
    from openral_safety.supervisor_node import SafetyPassthroughNode
    from rclpy.lifecycle import TransitionCallbackReturn
    from rclpy.qos import QoSDurabilityPolicy, QoSProfile, QoSReliabilityPolicy
    from std_msgs.msg import UInt64

    rclpy.init()
    runtime = compose_so100_runtime(skill_resolver=resolver or _local_skill_resolver)
    # The runner has no staleness window of its own (issue #303): production
    # declares it in deploy_e2e.launch.py; this harness plays the launch's role. A ``None``
    # leaves the parameter unset. A sim: the pass-through is no kernel for a real robot.
    parameters = {
        "hal_mode": "sim",
        "joint_state_staleness_limit_s": 0.5,
        "base_motion_refusal": "",
        **(runner_parameters or {}),
    }
    runtime.skill_runner_node.set_parameters(
        [
            rclpy.parameter.Parameter(name, value=value)
            for name, value in parameters.items()
            if value is not None
        ]
    )
    safety = SafetyPassthroughNode(node_name="openral_safety_test")
    safety.set_parameters(
        [rclpy.parameter.Parameter("n_dof", value=6)],
    )

    executor = rclpy.executors.MultiThreadedExecutor(num_threads=4)
    executor.add_node(runtime.world_state_node)
    executor.add_node(runtime.skill_runner_node)
    executor.add_node(safety)

    helper = rclpy.create_node("openral_skill_runner_test_helper")
    executor.add_node(helper)

    observed: dict[str, list[Any]] = {"candidate": [], "safe": [], "diag": []}
    chunk_qos = QoSProfile(
        reliability=QoSReliabilityPolicy.RELIABLE,
        durability=QoSDurabilityPolicy.VOLATILE,
        depth=10,
    )
    helper.create_subscription(
        ActionChunk,
        "/openral/candidate_action",
        observed["candidate"].append,
        chunk_qos,
    )
    applied_pub = helper.create_publisher(UInt64, "/openral/action_applied", chunk_qos)

    def _on_safe_action(msg: Any) -> None:
        observed["safe"].append(msg)
        applied_pub.publish(UInt64(data=int(msg.tick_index)))

    helper.create_subscription(ActionChunk, "/openral/safe_action", _on_safe_action, chunk_qos)
    from diagnostic_msgs.msg import DiagnosticArray

    helper.create_subscription(DiagnosticArray, "/diagnostics", observed["diag"].append, 20)

    try:
        for node in (
            runtime.world_state_node,
            runtime.skill_runner_node,
            safety,
        ):
            assert node.trigger_configure() == TransitionCallbackReturn.SUCCESS
            assert node.trigger_activate() == TransitionCallbackReturn.SUCCESS

        yield executor, runtime, safety, observed
    finally:
        for node in (
            runtime.skill_runner_node,
            runtime.world_state_node,
            safety,
        ):
            try:
                node.trigger_deactivate()
                node.trigger_cleanup()
                node.trigger_shutdown()
            except RuntimeError:
                # RCLError/InvalidHandle from a transition attempted after
                # an earlier failure — best-effort teardown.
                pass
        executor.shutdown()
        helper.destroy_node()
        runtime.skill_runner_node.destroy_node()
        runtime.world_state_node.destroy_node()
        safety.destroy_node()
        rclpy.shutdown()


def _spin_for(executor: Any, duration_s: float) -> None:
    """Spin ``executor`` for ``duration_s`` seconds."""
    deadline = time.monotonic() + duration_s
    while time.monotonic() < deadline:
        executor.spin_once(timeout_sec=0.02)


def _until_heard(executor: Executor, estop_pub: Publisher) -> None:
    """Spin until the runner and the safety node both listen to ``estop_pub``."""
    deadline = time.monotonic() + 5.0
    while estop_pub.get_subscription_count() < 2:
        assert time.monotonic() < deadline, "nobody listens to /openral/estop"
        executor.spin_once(timeout_sec=0.02)


# ── Tests ───────────────────────────────────────────────────────────────────


def test_compose_factory_shares_one_aggregator() -> None:
    """Single-aggregator contract: world_state + skill_runner share **one** aggregator."""
    import rclpy
    from openral_rskill_ros.compose import compose_so100_runtime

    rclpy.init()
    try:
        runtime = compose_so100_runtime()
        # Same Python object by identity — not two equal-but-distinct
        # aggregators (the assertion that the single-aggregator contract actually mandates).
        assert runtime.aggregator is runtime.world_state_node._aggregator
        assert runtime.aggregator is runtime.skill_runner_node._aggregator
        # Destroy to clean shutdown.
        runtime.world_state_node.destroy_node()
        runtime.skill_runner_node.destroy_node()
    finally:
        rclpy.shutdown()


def test_runner_forwards_joint_state_staleness_limit() -> None:
    with _compose_harness(runner_parameters={"joint_state_staleness_limit_s": 1.25}) as (
        _executor,
        runtime,
        _safety,
        _observed,
    ):
        assert runtime.skill_runner_node._hal._joint_state_staleness_limit_s == 1.25


def test_moveit_starting_pose_rejects_robot_joint_count_mismatch() -> None:
    import rclpy
    from openral_core.exceptions import ROSConfigError
    from openral_rskill_ros.compose import compose_so100_runtime

    rclpy.init()
    runtime = compose_so100_runtime()
    try:
        runner = runtime.skill_runner_node
        runner.set_parameters(
            [rclpy.parameter.Parameter("approach_skill_id", value="openral/test-approach")]
        )
        skill = _make_starting_pose_skill()
        skill.manifest = skill.manifest.model_copy(update={"starting_pose": [0.0]})

        with pytest.raises(ROSConfigError, match=r"has 1 values.*has 6 joints"):
            runner._apply_starting_pose(skill, object())
    finally:
        runtime.world_state_node.destroy_node()
        runtime.skill_runner_node.destroy_node()
        rclpy.shutdown()


def test_execute_skill_goal_publishes_chunks_through_safety_passthrough() -> None:
    """End-to-end: ExecuteRskill goal → candidate_action → safety → safe_action."""
    from openral_msgs.action import ExecuteRskill
    from rclpy.action import ActionClient

    with _compose_harness() as (executor, runtime, _safety, observed):
        session = runtime.skill_runner_node._runner_session_id
        client = ActionClient(
            runtime.skill_runner_node,
            ExecuteRskill,
            "/openral/execute_rskill",
        )
        # Discovery + ready check.
        _spin_for(executor, 0.3)
        assert client.wait_for_server(timeout_sec=2.0), "ExecuteRskill action server not ready"

        goal = ExecuteRskill.Goal()
        goal.rskill_id = "openral/test-constant-skill"
        goal.revision = ""
        goal.prompt = "publish constant chunks"
        goal.prompt_metadata_json = ""
        goal.deadline_s = 0.8

        send_future = client.send_goal_async(goal)
        # Drive both threads to discovery + acceptance.
        deadline = time.monotonic() + 3.0
        while not send_future.done() and time.monotonic() < deadline:
            executor.spin_once(timeout_sec=0.02)
        assert send_future.done(), "send_goal_async timed out"
        goal_handle = send_future.result()
        assert goal_handle is not None
        assert goal_handle.accepted, "skill_runner refused the goal"

        result_future = goal_handle.get_result_async()
        deadline = time.monotonic() + 5.0
        while not result_future.done() and time.monotonic() < deadline:
            executor.spin_once(timeout_sec=0.02)
        assert result_future.done(), "result future timed out"
        result_msg = result_future.result()
        assert result_msg is not None
        # success=True OR success=False with empty failure_reason (the
        # deadline branch). Either way we expect chunks to have been
        # published in the meantime.
        _ = result_msg

    # Outside the harness — assertions on the captured observations.
    assert observed["candidate"], "no ActionChunk landed on /openral/candidate_action"
    first_candidate = observed["candidate"][0]
    assert int(first_candidate.n_dof) == 6
    assert list(first_candidate.flat) == pytest.approx([0.1, 0.2, 0.3, 0.4, 0.5, 0.6])
    assert first_candidate.rskill_id == "openral/test-constant-skill"

    # safety_node should have passed the chunks through.
    assert observed["safe"], "no ActionChunk landed on /openral/safe_action"
    assert observed["safe"][0].rskill_id == "openral/test-constant-skill"
    # Every chunk carries this runner process's random session id, unchanged
    # across the safety hop — the HAL keys its replay watermark on it.
    assert session != 0
    assert {int(c.runner_session_id) for c in observed["candidate"]} == {session}
    assert {int(c.runner_session_id) for c in observed["safe"]} == {session}

    # Diagnostics: at least one heartbeat from each of the three
    # lifecycle nodes (world_state, skill_runner, safety).
    sources = {status.hardware_id for arr in observed["diag"] for status in arr.status}
    expected = {
        "openral_world_state:so100_follower",
        "openral_rskill_runner:so100_follower",
        "openral_safety:robot",
    }
    missing = expected - sources
    assert not missing, f"missing /diagnostics from {sorted(missing)}"


# ── Single-resident-skill VRAM eviction ─────────────────────────────────────


def _run_goal(
    executor: Any,
    node: Any,
    rskill_id: str,
    deadline_s: float = 0.4,
    *,
    prompt: str = "drive",
    revision: str = "",
    goal_params_json: str = "",
) -> None:
    """Send one ExecuteRskill goal for ``rskill_id`` and spin until it resolves."""
    from openral_msgs.action import ExecuteRskill
    from rclpy.action import ActionClient

    client = ActionClient(node, ExecuteRskill, "/openral/execute_rskill")
    _spin_for(executor, 0.2)
    assert client.wait_for_server(timeout_sec=2.0), "ExecuteRskill action server not ready"
    goal = ExecuteRskill.Goal()
    goal.rskill_id = rskill_id
    goal.revision = revision
    goal.prompt = prompt
    goal.prompt_metadata_json = ""
    goal.goal_params_json = goal_params_json
    goal.deadline_s = deadline_s
    send_future = client.send_goal_async(goal)
    deadline = time.monotonic() + 3.0
    while not send_future.done() and time.monotonic() < deadline:
        executor.spin_once(timeout_sec=0.02)
    goal_handle = send_future.result()
    assert goal_handle is not None and goal_handle.accepted, f"goal {rskill_id} rejected"
    result_future = goal_handle.get_result_async()
    deadline = time.monotonic() + 5.0
    while not result_future.done() and time.monotonic() < deadline:
        executor.spin_once(timeout_sec=0.02)
    assert result_future.done(), f"goal {rskill_id} result timed out"


def _tracking_resolver(built: list[Any]) -> Any:
    """Resolver that builds one real named skill per call and records each."""

    def _resolver(*_args: Any, **kwargs: Any) -> Any:
        skill = _make_named_skill(kwargs.get("rskill_id", "openral/unknown"))
        built.append(skill)
        return skill

    return _resolver


def test_switching_rskill_id_evicts_prior_resident_skill() -> None:
    """Single-resident-skill eviction: dispatching a different rskill_id shuts down
    (unloads) the prior resident skill.
    """
    from openral_core.schemas import RSkillState

    built: list[Any] = []
    with _compose_harness(resolver=_tracking_resolver(built)) as (executor, runtime, _s, _o):
        _run_goal(executor, runtime.skill_runner_node, "openral/skill-a")
        _run_goal(executor, runtime.skill_runner_node, "openral/skill-b")
        # Assert inside the harness — teardown finalizes the resident skill.
        assert len(built) == 2, "resolver should build one skill per distinct id"
        assert built[0].state is RSkillState.FINALIZED, "skill-a was not evicted on switch"
        assert built[1].state is not RSkillState.FINALIZED, "skill-b should remain resident"


def test_redispatching_same_rskill_id_reuses_resident_skill() -> None:
    """Single-resident-skill eviction: re-dispatching the same (id, revision) reuses
    the resident skill — no reload.
    """
    built: list[Any] = []
    with _compose_harness(resolver=_tracking_resolver(built)) as (executor, runtime, _s, _o):
        _run_goal(executor, runtime.skill_runner_node, "openral/skill-a")
        _run_goal(executor, runtime.skill_runner_node, "openral/skill-a")
        assert len(built) == 1, "same id should resolve once and be reused"


def test_changed_goal_params_rebuild_a_skill_that_bakes_them_in() -> None:
    """A skill built from the goal's params is rebuilt when they change, never replayed.

    A wrapped-ROS skill lowers ``goal_params_json`` into its action goal at
    construction. Keyed without the params, a second dispatch of the same id
    with new params reused the first skill and re-sent the first goal.
    """
    built: list[Any] = []
    with _compose_harness(resolver=_tracking_resolver(built)) as (executor, runtime, _s, _o):
        node = runtime.skill_runner_node
        _run_goal(executor, node, "openral/skill-a", goal_params_json='{"x": 1}')
        _run_goal(executor, node, "openral/skill-a", goal_params_json='{"x": 2}')
        assert len(built) == 2, "changed goal params must rebuild the skill"


def _prompted_resolver(built: list[Any], seen: list[str]) -> Any:
    """Resolver for a policy-like skill that reads its prompt per step.

    Like the VLA shim it exposes ``set_goal_prompt``, so the runner may keep it
    resident across goal prompts. Every step appends the prompt it was
    conditioned on to ``seen``.
    """
    from openral_core.schemas import Action, ControlMode
    from openral_rskill.base import rSkillBase

    class _PromptedSkill(rSkillBase):
        def __init__(self, name: str, prompt: str) -> None:
            super().__init__(
                name=name, version="0.1.0", role="s1", embodiment_tags=["so100_follower"]
            )
            self._prompt = prompt

        def set_goal_prompt(self, prompt: str) -> None:
            self._prompt = prompt

        def _configure_impl(self) -> None:
            pass

        def _activate_impl(self) -> None:
            pass

        def _deactivate_impl(self) -> None:
            pass

        def _shutdown_impl(self) -> None:
            pass

        def _step_impl(self, _world_state: Any) -> Action:
            seen.append(self._prompt)
            return Action(
                control_mode=ControlMode.JOINT_POSITION,
                horizon=1,
                joint_targets=[[0.0, 0.0, 0.0, 0.0, 0.0, 0.0]],
            )

    def _resolver(*_args: Any, **kwargs: Any) -> Any:
        skill = _PromptedSkill(kwargs["rskill_id"], kwargs["prompt"])
        skill.configure()
        skill.activate()
        built.append(skill)
        return skill

    return _resolver


def test_policy_stays_resident_across_goal_prompts() -> None:
    """Two goals with different prompts on one rSkill: one load, each goal its own prompt.

    A subtask policy switches prompts every goal; keyed on the prompt, each
    switch evicted and reloaded the whole model inside the deadman window.
    """
    built: list[Any] = []
    seen: list[str] = []
    resolver = _prompted_resolver(built, seen)
    with _compose_harness(resolver=resolver) as (executor, runtime, _s, _o):
        node = runtime.skill_runner_node
        _run_goal(executor, node, "openral/skill-a", prompt="place box x1 into lower slot 2")
        n_first = len(seen)
        _run_goal(executor, node, "openral/skill-a", prompt="place box x2 into upper slot 1")
        assert len(built) == 1, "a prompt change must not reload the policy"
        assert n_first > 0 and len(seen) > n_first, "both goals must step the policy"
        assert set(seen[:n_first]) == {"place box x1 into lower slot 2"}
        assert set(seen[n_first:]) == {"place box x2 into upper slot 1"}


def test_revision_change_reloads_a_resident_policy() -> None:
    """A different revision is different weights: evict and load, prompt or not."""
    from openral_core.schemas import RSkillState

    built: list[Any] = []
    with _compose_harness(resolver=_prompted_resolver(built, [])) as (executor, runtime, _s, _o):
        node = runtime.skill_runner_node
        _run_goal(executor, node, "openral/skill-a", revision="r1")
        _run_goal(executor, node, "openral/skill-a", revision="r2")
        assert len(built) == 2, "a revision change must reload"
        assert built[0].state is RSkillState.FINALIZED, "old revision was not evicted"


def test_prompt_change_rebuilds_a_skill_that_bakes_the_prompt_in() -> None:
    """A skill without ``set_goal_prompt`` keeps the prompt in its key (wrapped-ROS skills)."""
    built: list[Any] = []
    with _compose_harness(resolver=_tracking_resolver(built)) as (executor, runtime, _s, _o):
        node = runtime.skill_runner_node
        _run_goal(executor, node, "openral/skill-a", prompt="one")
        _run_goal(executor, node, "openral/skill-a", prompt="two")
        assert len(built) == 2, "a skill that cannot retarget must be rebuilt"


class _LingBotSidecar:
    """The LingBot sidecar at its process boundary (``SidecarClient``); its reset can fail."""

    reset_error: Exception | None = None

    def call(self, endpoint: str, _data: dict[str, Any] | None = None) -> dict[str, Any]:
        assert endpoint == "reset"
        if self.reset_error is not None:
            raise self.reset_error
        return {"ok": True}

    def shutdown(self) -> None: ...


def _lingbot_resolver(sidecar: _LingBotSidecar, built: list[Any], on_step: Any) -> Any:
    """The real LingBot policy skill on ``sidecar``; ``on_step`` gets the prompt of each step."""
    import numpy as np
    from openral_core import RobotDescription, VLASpec
    from openral_rskill.loader import load_rskill_manifest
    from openral_rskill_ros.rskill_runner_node import _make_policy_adapter_skill
    from openral_sim.policies.lingbot_vla2 import _LingBotVla2Adapter

    class _SixJoints(_LingBotVla2Adapter):
        """The real adapter, but for its two-arm step: the composed robot has one arm."""

        def step(self, observation: Any, instruction: str) -> Any:
            on_step(instruction)
            return np.zeros(6, dtype=np.float32)

    def _resolver(**kwargs: Any) -> Any:
        manifest = load_rskill_manifest(str(_REPO / "rskills" / "molmoact2-so101-nf4"))
        built.append(
            _make_policy_adapter_skill(
                # The composed robot has no cameras; the policy here needs none.
                manifest=manifest.model_copy(update={"sensors_required": []}),
                adapter=_SixJoints(
                    VLASpec(id="lingbot_vla", weights_uri=manifest.name),
                    "cpu",
                    sidecar,  # type: ignore[arg-type]  # reason: the double at its boundary
                    _camera_keys=(),
                ),
                prompt=kwargs["prompt"],
                description=RobotDescription.from_yaml(
                    str(_REPO / "robots" / "so100_follower" / "robot.yaml")
                ),
            )
        )
        return built[-1]

    return _resolver


def test_a_goal_whose_policy_cannot_be_reset_is_aborted_before_it_moves() -> None:
    """The LingBot adapter swallowed the error: the goal ran on from the last one's state."""
    from openral_core.exceptions import ROSRuntimeError
    from openral_msgs.action import ExecuteRskill
    from rclpy.action import ActionClient

    prompts: list[str] = []
    sidecar = _LingBotSidecar()
    built: list[Any] = []
    resolver = _lingbot_resolver(sidecar, built, prompts.append)
    with _compose_harness(resolver=resolver) as (executor, runtime, _safety, observed):
        client = ActionClient(runtime.skill_runner_node, ExecuteRskill, "/openral/execute_rskill")
        _spin_for(executor, 0.3)
        assert client.wait_for_server(timeout_sec=5.0)

        def _run(prompt: str) -> tuple[Any, int]:
            """The goal's result and how many actions it published."""
            before = len(observed["candidate"])
            handle = _send_goal(client, executor, prompt=prompt, deadline_s=0.5)
            result = _await_result(handle, executor).result
            _spin_for(executor, 0.3)  # what is still on its way
            return result, len(observed["candidate"]) - before

        first, actions = _run("first")
        assert first.failure_kind == ExecuteRskill.Result.FAILURE_DEADLINE_MISSED, first
        assert actions > 0  # it ran for its whole budget: a policy never ends by itself

        sidecar.reset_error = ROSRuntimeError("sidecar did not answer 'reset' within 120 s")
        refused, actions = _run("second")
        assert not refused.success
        assert refused.failure_reason == f"ROSRuntimeError: {sidecar.reset_error}"
        assert refused.failure_kind == ExecuteRskill.Result.FAILURE_RUNTIME_ERROR
        assert actions == 0 and "second" not in prompts

        sidecar.reset_error = None
        third, actions = _run("third")
        assert third.failure_kind == ExecuteRskill.Result.FAILURE_DEADLINE_MISSED, third
        assert actions > 0 and prompts[-1] == "third"
        assert len(built) == 1  # the loaded policy went on, without a reload


def test_a_graded_placement_stays_a_success_when_the_retreat_cannot_reset_the_policy() -> None:
    """The failed goal had the reasoner place again what was placed."""
    import rclpy
    from openral_core.exceptions import ROSRuntimeError
    from openral_core.kinematics import hand_positions
    from openral_msgs.action import ExecuteRskill
    from rclpy.action import ActionClient
    from sensor_msgs.msg import JointState
    from std_msgs.msg import String

    prompts: list[str] = []
    sidecar = _LingBotSidecar()
    steps = 4  # of the goal, until the scene grades it
    in_all = steps + 1  # with the warm-up, which sends nothing
    params = {"success_conditions_json": '{"arms home": {"arms_at_home": true}}'}

    def _on_step(prompt: str) -> None:
        prompts.append(prompt)
        if len(prompts) != in_all:
            return
        # The scene grades the placement while the hand is in its box and the sidecar is gone.
        node = runtime.skill_runner_node
        hand = next(iter(hand_positions(node._description, dict.fromkeys(names, 0.0)).values()))
        node._place_box = (tuple(map(float, hand)), (0.0, 0.0, 0.0, 1.0), (0.05, 0.05, 0.05))
        sidecar.reset_error = ROSRuntimeError("sidecar did not answer 'reset' within 120 s")
        grade = {"prompt": "place it", "grade": "complete", "score": 1.0, "require_released": True}
        node._on_scene_grade(String(data=json.dumps(grade)))

    resolver = _lingbot_resolver(sidecar, [], _on_step)
    with _compose_harness(resolver=resolver, runner_parameters=params) as (
        executor,
        runtime,
        _safety,
        observed,
    ):
        names = [joint.name for joint in runtime.description.joints]
        arm = rclpy.create_node("openral_retreat_test_arm")
        states = arm.create_publisher(JointState, "/joint_states", 10)
        clock = arm.get_clock()

        def _at_zero() -> None:
            msg = JointState(name=names, position=[0.0] * len(names))
            msg.header.stamp = clock.now().to_msg()
            states.publish(msg)

        arm.create_timer(0.02, _at_zero)
        executor.add_node(arm)
        try:
            client = ActionClient(
                runtime.skill_runner_node, ExecuteRskill, "/openral/execute_rskill"
            )
            _spin_for(executor, 0.5)
            assert client.wait_for_server(timeout_sec=5.0)
            handle = _send_goal(client, executor, prompt="place it", deadline_s=20.0)
            result = _await_result(handle, executor, timeout_s=30.0).result
            _spin_for(executor, 0.3)  # what is still on its way
        finally:
            executor.remove_node(arm)
            arm.destroy_node()

    assert result.success, result.failure_reason
    assert result.failure_kind == ExecuteRskill.Result.FAILURE_NONE
    assert result.outcome_summary == f"retreat_not_started: ROSRuntimeError: {sidecar.reset_error}"
    # No step after the grade, so no action from the policy that was not reset: the arm stays
    # at the last one.
    assert prompts == ["place it"] * in_all
    assert len(observed["candidate"]) == steps


def test_preload_prompt_is_only_a_warm_up_prompt() -> None:
    """A goal whose prompt differs from ``preload_prompt`` reuses the preloaded policy."""
    built: list[Any] = []
    seen: list[str] = []
    params = {"preload_rskill_id": "openral/skill-a", "preload_prompt": "warm up"}
    with _compose_harness(resolver=_prompted_resolver(built, seen), runner_parameters=params) as (
        executor,
        runtime,
        _s,
        _o,
    ):
        node = runtime.skill_runner_node
        deadline = time.monotonic() + 5.0
        while node._preload_in_flight.is_set() and time.monotonic() < deadline:
            executor.spin_once(timeout_sec=0.02)
        assert len(built) == 1, "preload did not load the policy"
        _run_goal(executor, node, "openral/skill-a", prompt="place box x1 into lower slot 2")
        assert len(built) == 1, "a goal prompt differing from preload_prompt must not reload"
        assert set(seen) == {"place box x1 into lower slot 2"}


@pytest.fixture
def captured_spans() -> Iterator[InMemorySpanExporter]:
    """Install an in-memory OTel tracer + exporter and return the exporter."""
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    trace._TRACER_PROVIDER_SET_ONCE._done = False
    trace._TRACER_PROVIDER = None
    trace.set_tracer_provider(provider)
    yield exporter
    exporter.clear()


def test_execute_skill_emits_inference_and_hal_spans(
    captured_spans: InMemorySpanExporter,
) -> None:
    """Each tick of the skill loop emits a rskill.chunk_inference span.

    Dashboard contract: store._HEADLINE_FAMILIES routes
    ``rskill.chunk_inference`` (semconv.SPAN_RSKILL_CHUNK_INFERENCE) to the
    Inference card and latches ``rskill.id`` / ``rskill.role`` into the
    Identity row.
    """
    from openral_msgs.action import ExecuteRskill
    from rclpy.action import ActionClient

    with _compose_harness() as (executor, runtime, _safety, _observed):
        client = ActionClient(
            runtime.skill_runner_node,
            ExecuteRskill,
            "/openral/execute_rskill",
        )
        _spin_for(executor, 0.3)
        assert client.wait_for_server(timeout_sec=2.0)

        goal = ExecuteRskill.Goal()
        goal.rskill_id = "openral/test-constant-skill"
        goal.revision = ""
        goal.prompt = "span-coverage test"
        goal.prompt_metadata_json = ""
        goal.deadline_s = 0.5

        send_future = client.send_goal_async(goal)
        deadline = time.monotonic() + 3.0
        while not send_future.done() and time.monotonic() < deadline:
            executor.spin_once(timeout_sec=0.02)
        goal_handle = send_future.result()
        assert goal_handle is not None and goal_handle.accepted

        result_future = goal_handle.get_result_async()
        deadline = time.monotonic() + 4.0
        while not result_future.done() and time.monotonic() < deadline:
            executor.spin_once(timeout_sec=0.02)

    inference_spans = [
        s for s in captured_spans.get_finished_spans() if s.name == "rskill.chunk_inference"
    ]
    assert inference_spans, "no rskill.chunk_inference span emitted across the skill_runner loop"
    attrs = dict(inference_spans[0].attributes or {})
    assert attrs.get("inference.kind") == "foreground"
    assert attrs.get("inference.chunk_index") == 0
    assert attrs.get("inference.chunk_size") == 1
    assert attrs.get("rskill.id") == "openral/test-constant-skill"
    assert attrs.get("rskill.role") == "s1"


def test_execute_skill_estop_aborts_goal() -> None:
    """A /openral/estop publication during execution aborts the in-flight goal."""
    import rclpy
    from openral_msgs.action import ExecuteRskill
    from rclpy.action import ActionClient
    from rclpy.qos import QoSProfile, QoSReliabilityPolicy
    from std_msgs.msg import Empty

    with _compose_harness() as (executor, runtime, _safety, observed):
        client = ActionClient(
            runtime.skill_runner_node,
            ExecuteRskill,
            "/openral/execute_rskill",
        )
        _spin_for(executor, 0.3)
        assert client.wait_for_server(timeout_sec=2.0)

        # Heard before the goal starts: finding the listeners must not use up its deadline.
        helper = rclpy.create_node("openral_skill_runner_estop_test")
        executor.add_node(helper)
        estop_qos = QoSProfile(
            reliability=QoSReliabilityPolicy.RELIABLE,
            depth=10,
        )
        estop_pub = helper.create_publisher(Empty, "/openral/estop", estop_qos)
        _until_heard(executor, estop_pub)

        # Long deadline so the estop arrives well before completion.
        goal = ExecuteRskill.Goal()
        goal.rskill_id = "openral/test-constant-skill"
        goal.revision = ""
        goal.prompt = "estop test"
        goal.prompt_metadata_json = ""
        goal.deadline_s = 5.0

        send_future = client.send_goal_async(goal)
        deadline = time.monotonic() + 3.0
        while not send_future.done() and time.monotonic() < deadline:
            executor.spin_once(timeout_sec=0.02)
        goal_handle = send_future.result()
        assert goal_handle is not None and goal_handle.accepted

        # The skill must be running: an e-stop before its first step ends the goal just the same.
        deadline = time.monotonic() + 3.0
        while not observed["candidate"] and time.monotonic() < deadline:
            executor.spin_once(timeout_sec=0.02)
        assert observed["candidate"], "the skill never ran a step"
        estop_pub.publish(Empty())

        result_future = goal_handle.get_result_async()
        deadline = time.monotonic() + 3.0
        while not result_future.done() and time.monotonic() < deadline:
            executor.spin_once(timeout_sec=0.02)
        helper.destroy_node()
        assert result_future.done(), "result future timed out after estop"
        result_msg = result_future.result()
        assert result_msg is not None
        assert not result_msg.result.success
        assert "safety_estop" in result_msg.result.failure_reason
        # Typed cause travels with the prose: ROSEStopRequested → FAILURE_SAFETY_ESTOP.
        assert result_msg.result.failure_kind == ExecuteRskill.Result.FAILURE_SAFETY_ESTOP, (
            result_msg.result.failure_kind
        )


def _make_grouped_violating_skill() -> Any:
    """A real 2-slot rSkill whose second slot breaches the joint envelope.

    Models the shape of a mobile-manipulator tick: every ``step()`` emits an
    atomic **group** of slot actions (``tick_group_size=2``), so
    ``ROSPublishingHAL`` applies backpressure after the last slot and blocks
    until ``/openral/action_applied`` reports the tick. The second slot is
    outside the supervisor's ``min_joint``/``max_joint`` envelope, so the
    real safety node latches on it — exactly the production sequence the
    Spark validation hit.
    """
    from openral_core.schemas import Action, ControlMode
    from openral_rskill.base import rSkillBase

    class _GroupedViolatingSkill(rSkillBase):
        def __init__(self) -> None:
            super().__init__(
                name="openral/test-grouped-violating-skill",
                version="0.1.0",
                role="s1",
                embodiment_tags=["so100_follower"],
            )

        def _configure_impl(self) -> None:
            pass

        def _activate_impl(self) -> None:
            pass

        def _deactivate_impl(self) -> None:
            pass

        def _shutdown_impl(self) -> None:
            pass

        def _step_impl(self, _world_state: Any) -> list[Action]:
            return [
                Action(
                    control_mode=ControlMode.JOINT_POSITION,
                    horizon=1,
                    joint_targets=[[0.1, 0.1, 0.1, 0.1, 0.1, 0.1]],
                    tick_group_size=2,
                ),
                # Slot 2: 4.0 rad is outside the ±1.0 rad envelope the test
                # sets on the safety node → drop + latch + /openral/estop.
                Action(
                    control_mode=ControlMode.JOINT_POSITION,
                    horizon=1,
                    joint_targets=[[4.0, 0.1, 0.1, 0.1, 0.1, 0.1]],
                    tick_group_size=2,
                ),
            ]

    skill = _GroupedViolatingSkill()
    skill.configure()
    skill.activate()
    return skill


def test_safety_latch_during_apply_wait_is_named_in_the_result() -> None:
    """A kernel latch mid-tick yields ``safety_estop``, not an apply-timeout.

    The observability gap this pins (real Spark validation, RoboCasa sink scene): when the
    safety layer latches while ``ROSPublishingHAL`` is blocked waiting for an atomic action
    group to be applied, ``/openral/action_applied`` simply goes silent — a latched supervisor
    drops the chunk instead of republishing on ``/openral/safe_action``. The wait would run out
    its full timeout and abort with ``ROSRuntimeError: ... was not applied within 5.0 s``, so
    the true cause never reached the dispatcher, the reasoner's replanning ladder, or the
    operator (CLAUDE.md §1.4).

    Real components throughout: the production ``SafetyPassthroughNode`` decides the
    violation and publishes ``/openral/estop`` itself, the real ``RskillRunnerNode`` latches it
    through its existing subscription, and the real ``ROSPublishingHAL`` blocks on the real
    topic. Nothing publishes ``/openral/action_applied`` here because nothing applies the
    action — which is precisely what a latched safety layer looks like.
    """
    import rclpy
    from openral_msgs.action import ExecuteRskill
    from rclpy.action import ActionClient

    def _resolver(*_args: Any, **_kwargs: Any) -> Any:
        return _make_grouped_violating_skill()

    with _compose_harness(resolver=_resolver) as (executor, runtime, safety, _observed):
        safety.set_parameters(
            [
                rclpy.parameter.Parameter("min_joint", value=[-1.0] * 6),
                rclpy.parameter.Parameter("max_joint", value=[1.0] * 6),
            ]
        )
        client = ActionClient(runtime.skill_runner_node, ExecuteRskill, "/openral/execute_rskill")
        _spin_for(executor, 0.3)
        assert client.wait_for_server(timeout_sec=2.0)

        goal = ExecuteRskill.Goal()
        goal.rskill_id = "openral/test-grouped-violating-skill"
        goal.revision = ""
        goal.prompt = "grouped tick that trips the joint envelope"
        goal.prompt_metadata_json = ""
        # Long enough that the deadline branch cannot be what ends the goal.
        goal.deadline_s = 20.0

        send_future = client.send_goal_async(goal)
        deadline = time.monotonic() + 5.0
        while not send_future.done() and time.monotonic() < deadline:
            executor.spin_once(timeout_sec=0.02)
        handle = send_future.result()
        assert handle is not None and handle.accepted

        t0 = time.monotonic()
        result_msg = _await_result(handle, executor, timeout_s=15.0)
        elapsed = time.monotonic() - t0

    assert result_msg is not None
    reason = result_msg.result.failure_reason
    assert not result_msg.result.success
    # The safety stop is named — not buried behind the apply-timeout.
    assert reason.startswith("safety_estop:"), reason
    assert "/openral/estop" in reason, reason
    assert "was not applied within" not in reason, reason
    # ADR-0096 — and the fault itself is named, not just the topic: the
    # latched /openral/safety_status carries the typed drop_reason plus the
    # supervisor's own detail string, so the operator reads WHICH bound the
    # chunk broke rather than "something published /openral/estop".
    assert "/openral/safety_status:kind_workspace" in reason, reason
    assert "joint[0]" in reason, reason
    # ...and it names the tick whose group was left unapplied, so an
    # operator can line the abort up against the trace.
    assert "action group tick 1" in reason, reason
    # The typed field agrees with the prose: the blocked apply-wait raises
    # ROSEStopRequested, so the machine-readable cause is SAFETY_ESTOP and NOT
    # the FAILURE_RUNTIME_ERROR the apply-timeout would have produced.
    assert result_msg.result.failure_kind == ExecuteRskill.Result.FAILURE_SAFETY_ESTOP
    # The abort is prompt: it does not sit out the 5 s apply-timeout first.
    assert elapsed < 4.0, f"safety abort took {elapsed:.2f}s — the apply-wait ran to its timeout"


def test_a_status_that_arrives_after_the_estop_still_names_the_cause() -> None:
    """``/openral/estop`` can be delivered first and end the goal before its status is heard.

    Separate topics have no order, so the result waits for the status; the evidence it picks
    is that status' kind, not whatever other stop report came last.
    """
    import threading

    from openral_msgs.action import ExecuteRskill
    from openral_msgs.msg import FailureTrigger, SafetyStatus

    def _report(kind: int, payload: str) -> FailureTrigger:
        msg = FailureTrigger()
        msg.kind, msg.evidence_json = kind, payload
        return msg

    workspace = (
        '{"kind":"workspace","ee_name":"gripper","measured_xyz":[0.0,0.0,2.0],'
        '"box_min":[-1.0,-1.0,0.0],"box_max":[1.0,1.0,1.0]}'
    )
    human = '{"kind":"human","actor":"dashboard"}'
    with _compose_harness(resolver=lambda **_k: _make_constant_skill()) as (_e, runtime, _s, _o):
        node = runtime.skill_runner_node
        node._on_safety_status(SafetyStatus(drop_reason=SafetyStatus.DROP_NONE))
        node._goal_started_monotonic = time.monotonic()
        node._on_safety_failure(_report(FailureTrigger.KIND_WORKSPACE, workspace))
        node._on_safety_failure(_report(FailureTrigger.KIND_HUMAN, human))
        late = SafetyStatus(
            latched=True, drop_reason=SafetyStatus.KIND_WORKSPACE, detail="joint[0]=9"
        )
        timer = threading.Timer(0.2, node._on_safety_status, args=(late,))
        timer.start()
        result = ExecuteRskill.Result()
        result.failure_kind = ExecuteRskill.Result.FAILURE_SAFETY_ESTOP
        result.failure_reason = "safety_estop:stopped (/openral/estop)"
        node._attach_failure_evidence(result)
        timer.join()

    assert "/openral/safety_status:kind_workspace (joint[0]=9)" in result.failure_reason
    assert '"kind":"workspace"' in result.evidence_json, result.evidence_json


def test_an_accepted_chunk_does_not_mask_the_drop_that_stalled_the_apply_wait() -> None:
    """A later ``DROP_NONE`` ("chunk accepted") must not replace a fail-closed drop's cause.

    Spark restock seed 16 (2026-10-28): the kernel dropped one slot on
    ``attached_unavailable``, accepted the other, and the timeout named ``drop_none``.
    """
    import time

    from openral_msgs.msg import SafetyStatus

    def _status(code: int, detail: str) -> SafetyStatus:
        msg = SafetyStatus()
        msg.drop_reason = code
        msg.detail = detail
        msg.latched = False
        return msg

    with _compose_harness(resolver=lambda **_k: _make_constant_skill()) as (_e, runtime, _s, _o):
        runner = runtime.skill_runner_node
        since = time.monotonic()
        runner._on_safety_status(_status(SafetyStatus.DROP_ATTACHED_UNAVAILABLE, "stale"))
        runner._on_safety_status(_status(SafetyStatus.DROP_NONE, "chunk accepted"))
        reason = runner._safety_drop_reason(since, 1)

    assert reason is not None and "drop_attached_unavailable" in reason[0], reason
    from openral_core.exceptions import ROSPerceptionStale

    assert reason[1] is ROSPerceptionStale, reason


def test_a_payload_world_refusal_skips_only_its_own_tick() -> None:
    """The refusal is non-fatal (type ``None``) on its status transition, followed at once by
    the other slot's ``DROP_NONE`` (a slot group, aisle r13). Neither the status left standing
    nor a collision report says a later tick was refused: those ticks wait for their ack
    (restock rs1/rs4/rs6: read as refused, they flooded the HAL and the sim stopped)."""
    import time

    from openral_msgs.msg import FailureTrigger, SafetyStatus

    def _status(code: int) -> SafetyStatus:
        msg = SafetyStatus()
        msg.drop_reason = code
        msg.detail = "payload_world_contact"
        msg.latched = False
        return msg

    report = FailureTrigger()
    report.kind = FailureTrigger.KIND_COLLISION
    report.evidence_json = '{"kind":"collision","collision_kind":"world"}'
    with _compose_harness(resolver=lambda **_k: _make_constant_skill()) as (_e, runtime, _s, _o):
        runner = runtime.skill_runner_node
        since = time.monotonic()
        runner._on_safety_status(_status(SafetyStatus.DROP_PAYLOAD_WORLD))
        runner._on_safety_status(_status(SafetyStatus.DROP_NONE))  # the other arm's slot
        grouped = runner._safety_drop_reason(since, 1)
        runner._on_safety_status(_status(SafetyStatus.DROP_PAYLOAD_WORLD))
        later = time.monotonic()
        runner._on_safety_failure(report)  # a held arm's brake report, status standing
        standing = runner._safety_drop_reason(later, 1)

    assert grouped is not None and "payload_world" in grouped[0] and grouped[1] is None
    assert standing is None


def test_every_refused_tick_is_seen_and_only_that_tick() -> None:
    """openral-pro#131: the kernel names the tick it refused, so a second refusal in a row, which
    changes neither ``drop_reason`` nor ``latched``, no longer waits out the apply timeout. The
    1 Hz repeat, a late report of the tick before, another runner's tick and an accepted tick
    under a standing status are not refusals of the tick in flight (restock rs1/rs4/rs6)."""
    import time

    from openral_msgs.msg import SafetyStatus

    with _compose_harness(resolver=lambda **_k: _make_constant_skill()) as (_e, runtime, _s, _o):
        runner = runtime.skill_runner_node

        def _refused(tick: int, code: int, *, status: int | None = None, session: int = 0) -> None:
            msg = SafetyStatus()
            msg.drop_reason = code if status is None else status
            msg.detail = "payload_world_contact"
            msg.refused_tick_index = tick
            msg.refused_runner_session_id = session or runner._runner_session_id
            msg.refused_reason = code
            runner._on_safety_status(msg)

        payload = SafetyStatus.DROP_PAYLOAD_WORLD
        since = time.monotonic()
        _refused(1, payload)
        first = runner._safety_drop_reason(since, 1)
        late = runner._safety_drop_reason(since, 2)  # tick 1's report, read during tick 2
        _refused(1, payload)  # the 1 Hz repeat
        repeat = runner._safety_drop_reason(since, 2)
        _refused(2, payload)
        second = runner._safety_drop_reason(since, 2)
        _refused(3, payload, session=runner._runner_session_id ^ 1)
        other_runner = runner._safety_drop_reason(since, 3)
        # The next slot was accepted, and its DROP_NONE replaced the drop's own status.
        _refused(4, SafetyStatus.DROP_VOXEL_UNAVAILABLE, status=SafetyStatus.DROP_NONE)
        overwritten = runner._safety_drop_reason(since, 4)

    assert first is not None and "payload_world" in first[0] and first[1] is None
    assert late is None and repeat is None, (late, repeat)
    assert second == first
    assert other_runner is None
    from openral_core.exceptions import ROSPerceptionStale

    assert overwritten is not None and overwritten[1] is ROSPerceptionStale, overwritten
    assert overwritten[0].endswith("drop_voxel_unavailable"), "no detail of the other slot"


@pytest.mark.parametrize("grouped", [True, False])
def test_a_clock_stopped_by_refused_slots_names_the_refusal(grouped: bool) -> None:
    """openral-pro#131: a simulated HAL that gets one slot of a group waits for the other, and
    its clock stands still. Such a goal names the refusal. An ungrouped refusal reaches no HAL,
    which idles on, so a stopped clock is then the simulator's own fault: ``clock_stalled``.

    A node plays the simulator and the safety kernel over their real topics: it moves /clock
    only when it applies a tick, applies two, then refuses each tick's last slot."""
    from openral_core import ControllerEvidence
    from openral_msgs.action import ExecuteRskill
    from openral_msgs.msg import ActionChunk, SafetyStatus
    from openral_reasoner.context import reflect_on_failure
    from rclpy.action import ActionClient
    from rosgraph_msgs.msg import Clock
    from std_msgs.msg import UInt64

    parameters = {"use_sim_time": True, "graph_clock_stall_s": 3.0}
    make_skill = _make_grouped_violating_skill if grouped else _make_constant_skill
    with _compose_harness(resolver=lambda **_k: make_skill(), runner_parameters=parameters) as (
        executor,
        runtime,
        safety,
        _seen,
    ):
        import rclpy

        runner = runtime.skill_runner_node
        safety.trigger_deactivate()
        safety.trigger_cleanup()  # deactivated only, it still forwards every tick
        cell = rclpy.create_node("openral_test_sim_and_kernel")
        executor.add_node(cell)
        clock_pub = cell.create_publisher(Clock, "/clock", 10)
        applied_pub = cell.create_publisher(UInt64, "/openral/action_applied", 10)
        status_pub = cell.create_publisher(
            SafetyStatus, "/openral/safety_status", runner._safety_status_sub.qos_profile
        )
        clock, status = Clock(), SafetyStatus()
        slots: dict[int, int] = {}
        clock.clock.sec = 100
        status.drop_reason = SafetyStatus.DROP_NONE
        status.header.frame_id = "openral_safety_kernel"

        def _publish_state() -> None:
            clock_pub.publish(clock)
            status.header.stamp = cell.get_clock().now().to_msg()
            status_pub.publish(status)

        def _on_candidate(msg: ActionChunk) -> None:
            slots[msg.tick_index] = slots.get(msg.tick_index, 0) + 1
            if slots[msg.tick_index] < max(1, msg.tick_group_size):
                return
            if len(slots) <= 2:
                clock.clock.nanosec += 33_000_000
                clock_pub.publish(clock)
                applied_pub.publish(UInt64(data=msg.tick_index))
                return
            status.drop_reason = status.refused_reason = SafetyStatus.DROP_PAYLOAD_WORLD
            status.detail = "payload_world_contact"
            status.refused_tick_index = msg.tick_index
            status.refused_runner_session_id = msg.runner_session_id
            _publish_state()

        cell.create_subscription(ActionChunk, "/openral/candidate_action", _on_candidate, 10)
        cell.create_timer(0.1, _publish_state)
        client = ActionClient(runner, ExecuteRskill, "/openral/execute_rskill")
        _spin_for(executor, 0.5)
        assert client.wait_for_server(timeout_sec=2.0)
        handle = _send_goal(client, executor, prompt="place the box", deadline_s=30.0)
        result = _await_result(handle, executor, timeout_s=30.0).result
        executor.remove_node(cell)
        cell.destroy_node()

    assert len(slots) > 3 and not result.success, "the goal outlives each refusal"
    # Still a goal that ran out of time: the reasoner asks whether the task was done.
    assert result.failure_kind == ExecuteRskill.Result.FAILURE_DEADLINE_MISSED
    hint = reflect_on_failure(
        "aborted", result.failure_reason, timed_out=True, evidence_json=result.evidence_json
    )
    if not grouped:
        assert result.failure_reason.startswith("clock_stalled:"), result.failure_reason
        assert "clock stopped" in hint
        return
    assert result.failure_reason.startswith("command_refused:"), result.failure_reason
    assert "drop_payload_world" in result.failure_reason
    assert "clock_stalled" in result.failure_reason, "what was seen is still quoted"
    evidence = ControllerEvidence.model_validate_json(result.evidence_json)
    assert evidence.state == "drop_payload_world"
    assert "nothing is latched" in hint and "place or release it" in hint


def test_a_refusal_that_cannot_have_stopped_the_clock_does_not_explain_it() -> None:
    """The clock stood still long before the first refusal or never ran, or a stop is latched."""
    from openral_msgs.action import ExecuteRskill
    from openral_msgs.msg import SafetyStatus

    with _compose_harness(resolver=lambda **_k: _make_constant_skill()) as (_e, runtime, _s, _o):
        runner = runtime.skill_runner_node
        msg = SafetyStatus()
        msg.drop_reason = msg.refused_reason = SafetyStatus.DROP_PAYLOAD_WORLD
        msg.refused_tick_index = 5
        msg.refused_runner_session_id = runner._runner_session_id
        runner._on_safety_status(msg)
        assert runner._safety_drop_reason(0.0, 5) is not None  # as the apply-wait asks
        msg.drop_reason = msg.refused_reason = SafetyStatus.DROP_VOXEL_UNAVAILABLE
        msg.refused_tick_index = 6
        runner._on_safety_status(msg)  # another command's drop, after the last one skipped

        def _reason(refused_for_s: float, stalled_s: float = 10.0) -> str:
            runner._hal._refused_run = (time.monotonic() - refused_for_s, 5)
            result = ExecuteRskill.Result()
            result.failure_reason = "clock_stalled: x"
            result.failure_kind = ExecuteRskill.Result.FAILURE_DEADLINE_MISSED
            runner._name_refused_stall(result, stalled_s)
            return str(result.failure_reason)

        since_the_stall = _reason(9.5)
        late = _reason(0.1)
        late_in_a_short_stall = _reason(0.1, 2.0)
        after_a_pause = _reason(1.25, 3.05)  # the idle hold waits 2 s after the last slot
        clock_never_started = _reason(9.5, 0.0)
        runner._latch_for_stop()
        stopped = _reason(9.5)

    assert since_the_stall.startswith("command_refused:"), since_the_stall
    assert after_a_pause.startswith("command_refused:"), after_a_pause
    assert "payload_world" in since_the_stall and "voxel" not in since_the_stall
    assert late == late_in_a_short_stall == clock_never_started == stopped == "clock_stalled: x"


def test_the_safety_status_subscription_keeps_every_transition() -> None:
    """A slot group's refused slot and the next slot's DROP_NONE arrive back to back: at
    depth 1 the drop was overwritten before the callback ran (aisle m56)."""
    with _compose_harness(resolver=lambda **_k: _make_constant_skill()) as (_e, runtime, _s, _o):
        assert runtime.skill_runner_node._safety_status_sub.qos_profile.depth >= 8


def test_a_republished_standing_drop_is_not_a_new_drop() -> None:
    """The kernel republishes its standing status every second: a repeat of a drop that began
    before the tick was published must not end that tick's apply-wait (review of #487)."""
    import time

    from openral_msgs.msg import SafetyStatus

    def _status(code: int) -> SafetyStatus:
        msg = SafetyStatus()
        msg.drop_reason = code
        msg.detail = "collision_advisory"
        msg.latched = False
        return msg

    with _compose_harness(resolver=lambda **_k: _make_constant_skill()) as (_e, runtime, _s, _o):
        runner = runtime.skill_runner_node
        runner._on_safety_status(_status(SafetyStatus.DROP_PLACE_ADVISORY))
        published = time.monotonic()  # the retry's first tick goes out after the drop
        runner._on_safety_status(_status(SafetyStatus.DROP_PLACE_ADVISORY))  # 1 Hz repeat
        assert runner._safety_drop_reason(published, 1) is None
        runner._on_safety_status(_status(SafetyStatus.DROP_NONE))
        runner._on_safety_status(_status(SafetyStatus.DROP_PLACE_ADVISORY))  # a new refusal
        reason = runner._safety_drop_reason(published, 1)

    assert reason is not None and "drop_place_advisory" in reason[0], reason


def test_a_failed_goal_carries_the_kernel_evidence_that_explains_it() -> None:
    """``Result.evidence_json`` carries the kernel report matching the failure, and only it.

    A stale-input stall gets the kernel's ``PerceptionStaleEvidence``; a safety stop gets
    its stop report; a runtime fault, a report from before the goal, and a success get
    nothing; the goal's own ``TimeoutEvidence`` explains a missed deadline and nothing else.
    """
    import time

    from openral_core import ForceEvidence, PerceptionStaleEvidence, TimeoutEvidence
    from openral_msgs.action import ExecuteRskill
    from openral_msgs.msg import FailureTrigger

    stale = PerceptionStaleEvidence(
        sensor_id="/openral/world_state_fast", staleness_ms=7000.0, threshold_ms=500.0
    ).model_dump_json()
    stop = ForceEvidence(
        joint_or_ee="left_joint4", measured_n=40.0, limit_n=30.0, unit="Nm"
    ).model_dump_json()
    r = ExecuteRskill.Result

    def _trigger(evidence_json: str) -> FailureTrigger:
        msg = FailureTrigger()
        msg.kind = (
            FailureTrigger.KIND_PERCEPTION if evidence_json == stale else FailureTrigger.KIND_FORCE
        )
        msg.evidence_json = evidence_json
        return msg

    def _failed(kind: int) -> Any:
        result = ExecuteRskill.Result()
        result.success = False
        result.failure_kind = kind
        return result

    with _compose_harness(resolver=lambda **_k: _make_constant_skill()) as (_e, runtime, _s, _o):
        runner = runtime.skill_runner_node
        runner._on_safety_failure(_trigger(stale))  # before the goal: never attached
        runner._goal_started_monotonic = time.monotonic()
        runner._goal_evidence = None
        assert (
            runner._attach_failure_evidence(_failed(r.FAILURE_PERCEPTION_STALE)).evidence_json == ""
        )

        runner._on_safety_failure(_trigger(stale))
        assert (
            runner._attach_failure_evidence(_failed(r.FAILURE_PERCEPTION_STALE)).evidence_json
            == stale
        )
        assert runner._attach_failure_evidence(_failed(r.FAILURE_RUNTIME_ERROR)).evidence_json == ""
        assert runner._attach_failure_evidence(_failed(r.FAILURE_SAFETY_ESTOP)).evidence_json == ""

        runner._on_safety_failure(_trigger(stop))
        assert (
            runner._attach_failure_evidence(_failed(r.FAILURE_SAFETY_ESTOP)).evidence_json == stop
        )
        # Kept per kind: a later stop report does not erase the perception report.
        assert (
            runner._attach_failure_evidence(_failed(r.FAILURE_PERCEPTION_STALE)).evidence_json
            == stale
        )

        ok = ExecuteRskill.Result()
        ok.success = True
        assert runner._attach_failure_evidence(ok).evidence_json == ""

        # A runtime fault with a known cause carries it as ControllerEvidence: the
        # skill's own typed GPU OOM, or the non-stale kernel drop the apply-wait raised on.
        oom = _failed(r.FAILURE_RUNTIME_ERROR)
        oom.failure_reason = "ROSGPUMemoryError: CUDA out of memory"
        assert '"state":"gpu_out_of_memory"' in runner._attach_failure_evidence(oom).evidence_json
        from openral_msgs.msg import SafetyStatus

        since = time.monotonic()
        overflow = SafetyStatus()
        overflow.drop_reason = SafetyStatus.DROP_VOXEL_OVERFLOW
        overflow.latched = False
        runner._on_safety_status(overflow)
        assert runner._safety_drop_reason(since, 1) is not None
        dropped = _failed(r.FAILURE_RUNTIME_ERROR)
        dropped.failure_reason = "ROSRuntimeError: tick 3 was not applied within 5 s"
        assert '"state":"drop_voxel_overflow"' in (
            runner._attach_failure_evidence(dropped).evidence_json
        )

        timeout = TimeoutEvidence(
            operation="rskill.execute:deadline_exceeded", deadline_s=30.0, elapsed_s=30.0
        ).model_dump_json()
        runner._goal_evidence = (int(r.FAILURE_DEADLINE_MISSED), timeout)
        assert (
            runner._attach_failure_evidence(_failed(r.FAILURE_DEADLINE_MISSED)).evidence_json
            == timeout
        )
        assert (
            runner._attach_failure_evidence(_failed(r.FAILURE_SAFETY_ESTOP)).evidence_json == stop
        )


def test_a_collision_stop_keeps_its_evidence_when_the_report_arrives_after_the_latch() -> None:
    """The kernel publishes the report, then the latch, on two topics: either can land first.

    The latch (or ``/openral/estop``) waking the goal first used to build the Result before
    the report's callback ran, dropping the ``CollisionEvidence`` (1 stop in 15 on an idle
    host). Here the report is published 0.3 s AFTER the latch and the estop, over the wire:
    the Result must still carry it, and a later report of another kind (the deadman firing
    after the stop) must not replace the one the latched status names.
    """
    import rclpy
    from openral_core import CollisionEvidence, TimeoutEvidence
    from openral_msgs.action import ExecuteRskill
    from openral_msgs.msg import FailureTrigger, SafetyStatus
    from rclpy.action import ActionClient
    from rclpy.qos import QoSDurabilityPolicy, QoSProfile, QoSReliabilityPolicy
    from std_msgs.msg import Empty

    collision = CollisionEvidence(
        collision_kind="world",
        link_a="openarm_left_finger_pair",
        link_b_or_object="voxel_285184",
        min_distance_m=-0.0167,
        horizon_step=0,
    ).model_dump_json()
    deadman = TimeoutEvidence(
        operation="deadman.heartbeat", deadline_s=0.5, elapsed_s=0.9
    ).model_dump_json()

    with _compose_harness() as (executor, runtime, safety, _observed):
        runner = runtime.skill_runner_node
        # The passthrough node would re-latch on /openral/estop with its own status; the
        # C++ kernel it stands in for here publishes the status below and nothing else.
        executor.remove_node(safety)
        helper = rclpy.create_node("openral_skill_runner_late_report_test")
        executor.add_node(helper)
        reliable = QoSProfile(reliability=QoSReliabilityPolicy.RELIABLE, depth=10)
        latched = QoSProfile(
            reliability=QoSReliabilityPolicy.RELIABLE,
            durability=QoSDurabilityPolicy.TRANSIENT_LOCAL,
            depth=1,
        )
        report_pub = helper.create_publisher(FailureTrigger, "/openral/failure/safety", reliable)
        status_pub = helper.create_publisher(SafetyStatus, "/openral/safety_status", latched)
        estop_pub = helper.create_publisher(Empty, "/openral/estop", reliable)
        client = ActionClient(runner, ExecuteRskill, "/openral/execute_rskill")
        _spin_for(executor, 0.3)
        _until_heard(executor, estop_pub)
        assert client.wait_for_server(timeout_sec=2.0)
        handle = _send_goal(client, executor, prompt="late report", deadline_s=10.0)
        _spin_for(executor, 0.4)

        status = SafetyStatus()
        status.latched = True
        status.drop_reason = SafetyStatus.KIND_COLLISION
        status.detail = "world"
        status_pub.publish(status)
        estop_pub.publish(Empty())
        _spin_for(executor, 0.3)
        report = FailureTrigger()
        report.kind = FailureTrigger.KIND_COLLISION
        report.severity = FailureTrigger.SEVERITY_ABORT
        report.evidence_json = collision
        report_pub.publish(report)
        late = FailureTrigger()
        late.kind = FailureTrigger.KIND_TIMEOUT
        late.severity = FailureTrigger.SEVERITY_ABORT
        late.evidence_json = deadman
        report_pub.publish(late)
        result = _await_result(handle, executor).result
        helper.destroy_node()

    assert result.failure_kind == ExecuteRskill.Result.FAILURE_SAFETY_ESTOP, result.failure_reason
    assert result.evidence_json == collision, result.evidence_json


def _send_goal(client: Any, executor: Any, *, prompt: str, deadline_s: float) -> Any:
    """Send an ExecuteRskill goal and spin until accepted; return the goal handle."""
    from openral_msgs.action import ExecuteRskill

    goal = ExecuteRskill.Goal()
    goal.rskill_id = "openral/test-constant-skill"
    goal.revision = ""
    goal.prompt = prompt
    goal.prompt_metadata_json = ""
    goal.deadline_s = deadline_s
    send_future = client.send_goal_async(goal)
    deadline = time.monotonic() + 5.0
    while not send_future.done() and time.monotonic() < deadline:
        executor.spin_once(timeout_sec=0.02)
    assert send_future.done(), "send_goal_async timed out"
    handle = send_future.result()
    assert handle is not None and handle.accepted
    return handle


def _await_result(handle: Any, executor: Any, *, timeout_s: float = 8.0) -> Any:
    """Spin until the goal's result future resolves; return the result message."""
    result_future = handle.get_result_async()
    deadline = time.monotonic() + timeout_s
    while not result_future.done() and time.monotonic() < deadline:
        executor.spin_once(timeout_sec=0.02)
    assert result_future.done(), "result future timed out"
    return result_future.result()


def _drop_the_safety_publisher(executor: Any, safety: Any, *, settle_s: float) -> None:
    """Take the safety supervisor down and let its ``SafetyStatus`` go stale.

    The real hazard behind ADR-0096's liveness rule (hazard log HZ-0096-1): the node that
    decides whether a chunk may actuate stops proving it is alive while a goal is in flight.
    Driven through the supervisor's OWN lifecycle transition — a real ``deactivate``, which
    tears down its ``/openral/estop`` and ``/openral/safety_status`` publishers exactly as a
    crashed or deliberately-stopped supervisor does.

    Nothing republishes ``/openral/safe_action`` afterwards, so every chunk the policy emits
    is silently unactuated from here on. Note: no ``/openral/estop`` is ever published, so the
    runner's estop latch stays ``False`` — which is why the pre-existing latch checks alone
    cannot see this.

    Args:
        executor: The harness executor to spin while the status ages.
        safety: The real ``SafetyPassthroughNode``.
        settle_s: How long to spin after the transition. Pass more than
            ``_SAFETY_STATUS_LIVENESS_S`` (3.0) to arm the staleness rule
            before the next dispatch; pass ~0 to let it arm mid-goal.
    """
    from rclpy.lifecycle import TransitionCallbackReturn

    assert safety.trigger_deactivate() == TransitionCallbackReturn.SUCCESS
    _spin_for(executor, settle_s)


def test_safety_loss_aborts_ungrouped_dispatch_instead_of_the_deadline() -> None:
    """A single-slot policy names the safety stop from its bounded apply-wait.

    Every single-surface policy in the tree (SmolVLA, ACT, diffusion) emits one ``Action`` per
    tick. ``ROSPublishingHAL`` now waits for the same HAL application acknowledgement used by
    atomic groups, so a dead safety/HAL path aborts at that tick instead of at the goal budget.

    Real components throughout: the real ``SafetyPassthroughNode`` is taken down by its own
    lifecycle transition, and the real ``RskillRunnerNode`` notices through the
    ``/openral/safety_status`` liveness rule it already owns.
    """
    from openral_msgs.action import ExecuteRskill
    from rclpy.action import ActionClient

    with _compose_harness() as (executor, runtime, safety, _observed):
        client = ActionClient(runtime.skill_runner_node, ExecuteRskill, "/openral/execute_rskill")
        _spin_for(executor, 0.5)
        assert client.wait_for_server(timeout_sec=2.0)

        # Long enough that the deadline branch is what the un-instrumented loop
        # would have reported, short enough to bound the test.
        handle = _send_goal(client, executor, prompt="single-slot pick", deadline_s=12.0)
        # Let the goal reach its rollout loop with a fresh SafetyStatus cached.
        _spin_for(executor, 0.5)

        t0 = time.monotonic()
        _drop_the_safety_publisher(executor, safety, settle_s=0.0)
        result_msg = _await_result(handle, executor, timeout_s=20.0)
        elapsed = time.monotonic() - t0

    assert result_msg is not None
    reason = result_msg.result.failure_reason
    assert not result_msg.result.success
    # The safety layer is named, and named as the CAUSE.
    assert reason.startswith("safety_estop:"), reason
    assert "/openral/safety_status:stale" in reason, reason
    # Noticed before the next tick is sent, or, when the HAL is slow, while this one is applied.
    assert "inference tick" in reason or "waiting for action tick" in reason, reason
    # The budget is emphatically not the story any more.
    assert "deadline_exceeded" not in reason, reason
    assert result_msg.result.failure_kind == ExecuteRskill.Result.FAILURE_SAFETY_ESTOP, (
        result_msg.result.failure_kind
    )
    # Prompt: one liveness window, not the 12 s budget.
    assert elapsed < 9.0, f"safety abort took {elapsed:.2f}s — the goal ran out its budget instead"


def _make_starting_pose_skill() -> Any:
    """The constant skill carrying a REAL rSkill manifest with a ``starting_pose``.

    ``rskills/rskill-smolvla-so101-eraser_place`` is an in-tree manifest
    whose 6-D ``starting_pose`` matches the harness's so100 6-DoF description,
    which is what makes the runner run its starting-pose preamble at all. Real fixture, real
    ``RSkillManifest`` — no hand-built placeholder (CLAUDE.md §1.11). Its embodiment tag is
    retargeted from ``so101_follower`` to the harness's ``so100_follower``: the runner gates
    the manifest's tags, and every other gate passes unchanged.
    """
    from openral_rskill.loader import load_rskill_manifest

    skill = _make_constant_skill()
    skill.manifest = load_rskill_manifest(
        str(_REPO / "rskills" / "rskill-smolvla-so101-eraser_place")
    ).model_copy(update={"embodiment_tags": ["so100_follower"]})
    return skill


@pytest.mark.parametrize("event", ["estop", "released", "latched_status"])
def test_a_stop_or_its_release_forgets_the_last_command(event: str) -> None:
    """A stopped arm goes limp or is jogged, so its last command is no longer a hold."""
    from types import SimpleNamespace

    from openral_core import Action, ControlMode
    from openral_msgs.msg import SafetyStatus

    parameters = {"hold_unnamed_joints": True}
    with _compose_harness(runner_parameters=parameters) as (_executor, runtime, _safety, _seen):
        node = runtime.skill_runner_node
        held = node._hal._held
        held.applied(
            [Action(control_mode=ControlMode.JOINT_POSITION, joint_targets=[[0.2] * 6])],
            held.epoch,
        )
        assert held._commanded
        if event == "estop":
            node._on_estop(object())
        elif event == "released":
            node._on_estop_cleared(SimpleNamespace(stop_epoch=node._stop_gate.floor))
        else:
            node._on_safety_status(SafetyStatus(latched=True))
        assert not held._commanded


def test_safety_loss_aborts_the_starting_pose_move() -> None:
    """The starting-pose preamble names an already-latched safety stop.

    With a safety stop in effect the runner must refuse both the startup move and policy
    inference. The real fixture ensures the preamble is entered without hand-built schema data.
    """
    from openral_msgs.action import ExecuteRskill
    from rclpy.action import ActionClient

    def _resolver(*_args: Any, **_kwargs: Any) -> Any:
        return _make_starting_pose_skill()

    # On "real" the runner refuses this goal earlier (test_runner_needs_kernel_live.py);
    # in simulation the preamble's own check is the one that must hold.
    with _compose_harness(resolver=_resolver, runner_parameters={"hal_mode": "sim"}) as (
        executor,
        runtime,
        safety,
        _observed,
    ):
        client = ActionClient(runtime.skill_runner_node, ExecuteRskill, "/openral/execute_rskill")
        _spin_for(executor, 0.5)
        assert client.wait_for_server(timeout_sec=2.0)

        # Supervisor down and already stale BEFORE the goal — the shape of a
        # dispatch that lands after the safety layer has gone.
        _drop_the_safety_publisher(executor, safety, settle_s=3.5)

        handle = _send_goal(client, executor, prompt="pen pick from starting pose", deadline_s=12.0)
        result_msg = _await_result(handle, executor, timeout_s=20.0)

    assert result_msg is not None
    reason = result_msg.result.failure_reason
    assert not result_msg.result.success
    assert reason.startswith("safety_estop:"), reason
    assert "/openral/safety_status:stale" in reason, reason
    assert "moving to starting_pose" in reason, reason
    assert result_msg.result.failure_kind == ExecuteRskill.Result.FAILURE_SAFETY_ESTOP, (
        result_msg.result.failure_kind
    )


@pytest.mark.parametrize(
    ("latched", "kind"), [(False, "FAILURE_RUNTIME_ERROR"), (True, "FAILURE_SAFETY_ESTOP")]
)
def test_a_fault_beside_an_old_kernel_status_is_no_latched_stop(latched: bool, kind: str) -> None:
    """A step that takes long lets the status grow old; nobody has to reset anything then."""
    from openral_core.exceptions import ROSGPUMemoryError
    from openral_msgs.action import ExecuteRskill
    from openral_msgs.msg import SafetyStatus
    from rclpy.action import ActionClient

    skill = _make_constant_skill()
    with _compose_harness(resolver=lambda *_a, **_k: skill) as (executor, runtime, _safety, _seen):
        node = runtime.skill_runner_node

        def _slow_and_out_of_memory(_world_state: Any) -> Any:
            node._safety_status = SafetyStatus(latched=latched)
            node._safety_status_recv_monotonic = time.monotonic() - 10.0
            raise ROSGPUMemoryError("CUDA out of memory")

        skill._step_impl = _slow_and_out_of_memory
        client = ActionClient(node, ExecuteRskill, "/openral/execute_rskill")
        _spin_for(executor, 0.5)
        assert client.wait_for_server(timeout_sec=2.0)
        handle = _send_goal(client, executor, prompt="slow step", deadline_s=12.0)
        result_msg = _await_result(handle, executor, timeout_s=20.0)

    assert result_msg is not None
    result = result_msg.result
    assert result.failure_kind == getattr(ExecuteRskill.Result, kind), result.failure_reason
    assert "CUDA out of memory" in result.failure_reason


def test_the_starting_pose_wait_tells_a_missed_pose_from_no_measurement() -> None:
    """``ROSPerceptionStale`` unless a fresh post-move frame misses; then a named miss.

    ``smolvla-so101-leisaac-pick-orange``'s all-zero ``starting_pose`` is the case the
    aggregator's never-received zeros used to "verify". No joint state ever, and a frame
    stamped before the move ended (a stream that stalled mid-ramp), are stale; a fresh
    frame with one joint 0.2 rad short is a ``ROSRuntimeError`` naming it, with the
    residuals in the goal's ``ControllerEvidence``; the same frame on the pose verifies.
    """
    import threading
    from types import SimpleNamespace

    from openral_core import ControllerEvidence
    from openral_core.exceptions import ROSPerceptionStale, ROSRuntimeError
    from openral_core.schemas import JointState
    from openral_rskill.loader import load_rskill_manifest

    skill = _make_constant_skill()
    skill.manifest = load_rskill_manifest(
        str(_REPO / "rskills" / "smolvla-so101-leisaac-pick-orange")
    )
    assert skill.manifest.starting_pose == [0.0] * 6
    goal = SimpleNamespace(is_cancel_requested=False)  # the wait reads only this flag

    with _compose_harness(runner_parameters={"action_applied_timeout_s": 0.3}) as (
        executor,
        runtime,
        _safety,
        _observed,
    ):
        runner = runtime.skill_runner_node
        names = [joint.name for joint in runtime.description.joints]
        _spin_for(executor, 0.5)  # a fresh safety status for _raise_if_safety_aborted

        def _frame(positions: list[float]) -> JointState:
            return JointState(name=names, position=positions, stamp_ns=time.time_ns())

        ramp_start = time.time_ns()
        with pytest.raises(ROSPerceptionStale, match="no fresh joint state"):
            runner._wait_for_starting_pose(skill, goal, ramp_start)

        short = [0.0] * 6
        short[3] = 0.2
        runtime.aggregator.update_joint_state(_frame(short))  # before the move ended
        with pytest.raises(ROSPerceptionStale, match="no fresh joint state"):
            runner._wait_for_starting_pose(skill, goal, ramp_start)

        def _stream(positions: list[float], stop: threading.Event) -> None:
            while not stop.is_set():
                runtime.aggregator.update_joint_state(_frame(positions))
                time.sleep(0.01)

        for positions in (short, [0.0] * 6):
            stop = threading.Event()
            feeder = threading.Thread(target=_stream, args=(positions, stop))
            feeder.start()
            try:
                runner._goal_evidence = None
                if positions is short:
                    with pytest.raises(ROSRuntimeError, match=names[3]):
                        runner._wait_for_starting_pose(skill, goal, ramp_start)
                    assert runner._goal_evidence is not None
                    evidence = ControllerEvidence.model_validate_json(runner._goal_evidence[1])
                    assert evidence.state == "starting_pose_not_reached"
                    assert json.loads(evidence.detail)[0]["joint"] == names[3]
                    assert json.loads(evidence.detail)[0]["residual"] == -0.2
                else:
                    assert runner._wait_for_starting_pose(skill, goal, ramp_start)
            finally:
                stop.set()
                feeder.join()


def test_stale_finalized_resident_is_reloaded_on_redispatch() -> None:
    """A key-matching resident left non-ACTIVE is evicted + re-resolved, not stepped.

    #21 deploy validation: a re-dispatch ~1 s after the previous goal hit a
    resident skill in state 'finalized' → every step() raised "must be
    'active' to call step()" (the pre-async ~76 s reaction gap masked this).
    """
    from openral_msgs.action import ExecuteRskill
    from rclpy.action import ActionClient

    with _compose_harness() as (executor, runtime, _safety, _observed):
        client = ActionClient(runtime.skill_runner_node, ExecuteRskill, "/openral/execute_rskill")
        _spin_for(executor, 0.3)
        assert client.wait_for_server(timeout_sec=2.0)

        handle = _send_goal(client, executor, prompt="same prompt", deadline_s=0.4)
        _await_result(handle, executor)

        runner = runtime.skill_runner_node
        assert runner._resident_skill is not None
        # Finalize the resident in place (what a lifecycle deactivate /
        # estop teardown does) while its cache key stays valid.
        runner._resident_skill.shutdown()

        handle2 = _send_goal(client, executor, prompt="same prompt", deadline_s=0.4)
        result2 = _await_result(handle2, executor)
        assert "must be 'active'" not in result2.result.failure_reason, (
            f"stale finalized resident was stepped: {result2.result.failure_reason!r}"
        )
        assert "finalized" not in result2.result.failure_reason


def test_goal_accept_served_while_execute_runs() -> None:
    """Goal-2's accept lands < 1 s while goal-1's execute is still running.

    With the action server in the node-default mutually-exclusive group,
    accept/result/cancel queued behind a long execute callback — observed
    live as 50–100 s goal-accept latency under model-load thrash (#21
    deploy validation). The reentrant group + execute serialization lock
    keeps the protocol responsive while goals still run one at a time.
    """
    from openral_msgs.action import ExecuteRskill
    from rclpy.action import ActionClient

    with _compose_harness() as (executor, runtime, _safety, _observed):
        client = ActionClient(runtime.skill_runner_node, ExecuteRskill, "/openral/execute_rskill")
        _spin_for(executor, 0.3)
        assert client.wait_for_server(timeout_sec=2.0)

        handle1 = _send_goal(client, executor, prompt="long goal", deadline_s=2.5)
        # Let goal-1's execute callback actually start its rollout.
        _spin_for(executor, 0.3)

        goal2 = ExecuteRskill.Goal()
        goal2.rskill_id = "openral/test-constant-skill"
        goal2.revision = ""
        goal2.prompt = "queued goal"
        goal2.prompt_metadata_json = ""
        goal2.deadline_s = 0.4
        t0 = time.monotonic()
        send2 = client.send_goal_async(goal2)
        deadline = time.monotonic() + 5.0
        while not send2.done() and time.monotonic() < deadline:
            executor.spin_once(timeout_sec=0.02)
        accept_latency = time.monotonic() - t0
        assert send2.done() and send2.result() is not None and send2.result().accepted
        assert accept_latency < 1.0, (
            f"goal-2 accept took {accept_latency:.2f}s — action protocol queued "
            "behind the in-flight execute callback"
        )

        # Both goals must still terminate (goal-2 executes after goal-1's
        # rollout releases the serialization lock). The constant skill never
        # ends on its own, so BOTH goals exit via their execution budget —
        # which is a typed ABORT (deadline_exceeded), not a quiet success:
        # CLAUDE.md §3 deadline fallback is mandatory, and the runner stopped
        # folding a lapsed budget into success=True on this branch. What this
        # test guards is the accept latency above and that termination is
        # orderly + labelled, not the verdict.
        result1 = _await_result(handle1, executor)
        result2 = _await_result(send2.result(), executor)
        assert not result1.result.success
        assert result1.result.failure_reason.startswith("deadline_exceeded"), (
            result1.result.failure_reason
        )
        assert result1.result.failure_kind == ExecuteRskill.Result.FAILURE_DEADLINE_MISSED
        assert not result2.result.success
        assert result2.result.failure_reason.startswith("deadline_exceeded"), (
            result2.result.failure_reason
        )
        assert result2.result.failure_kind == ExecuteRskill.Result.FAILURE_DEADLINE_MISSED


# ── Typed failure_kind on the dispatch path ─────────────────────────────────


def _make_skill_raising(exc: BaseException) -> Any:
    """A real activated so100 rSkill whose ``step`` raises ``exc``."""
    from openral_rskill.base import rSkillBase

    class _RaisingSkill(rSkillBase):
        def __init__(self) -> None:
            super().__init__(
                name="openral/test-raising-skill",
                version="0.1.0",
                role="s1",
                embodiment_tags=["so100_follower"],
            )

        def _configure_impl(self) -> None:
            pass

        def _activate_impl(self) -> None:
            pass

        def _deactivate_impl(self) -> None:
            pass

        def _shutdown_impl(self) -> None:
            pass

        def _step_impl(self, _world_state: Any) -> Any:
            raise exc

    skill = _RaisingSkill()
    skill.configure()
    skill.activate()
    return skill


def _dispatch_and_get_result(resolver: Any, *, deadline_s: float = 2.0) -> Any:
    """Compose the real graph, dispatch one goal through ``resolver``, return the Result."""
    from openral_msgs.action import ExecuteRskill
    from rclpy.action import ActionClient

    with _compose_harness(resolver=resolver) as (executor, runtime, _safety, _observed):
        client = ActionClient(runtime.skill_runner_node, ExecuteRskill, "/openral/execute_rskill")
        _spin_for(executor, 0.3)
        assert client.wait_for_server(timeout_sec=2.0)
        handle = _send_goal(client, executor, prompt="failure kind", deadline_s=deadline_s)
        return _await_result(handle, executor).result


def test_capability_mismatch_carries_failure_kind() -> None:
    """A skill whose embodiment tags miss the robot's → FAILURE_CAPABILITY_MISMATCH.

    Exercises the real embodiment gate in ``_resolve_and_check_skill`` (the
    resolver hands back a genuinely activated rSkill; only its tags are wrong),
    so the ``ROSCapabilityMismatch`` the runner raises is the real one.
    """
    from openral_msgs.action import ExecuteRskill

    result = _dispatch_and_get_result(
        lambda *_a, **_k: _make_named_skill_for_embodiment("franka_panda"),
    )
    assert not result.success
    assert result.failure_reason.startswith("ROSCapabilityMismatch:"), result.failure_reason
    assert result.failure_kind == ExecuteRskill.Result.FAILURE_CAPABILITY_MISMATCH


def _make_named_skill_for_embodiment(tag: str) -> Any:
    """A real configured+activated rSkill declaring a single embodiment ``tag``."""
    from openral_core.schemas import Action, ControlMode
    from openral_rskill.base import rSkillBase

    class _OtherEmbodimentSkill(rSkillBase):
        def __init__(self) -> None:
            super().__init__(
                name="openral/test-other-embodiment",
                version="0.1.0",
                role="s1",
                embodiment_tags=[tag],
            )

        def _configure_impl(self) -> None:
            pass

        def _activate_impl(self) -> None:
            pass

        def _deactivate_impl(self) -> None:
            pass

        def _shutdown_impl(self) -> None:
            pass

        def _step_impl(self, _world_state: Any) -> Action:
            return Action(
                control_mode=ControlMode.JOINT_POSITION,
                horizon=1,
                joint_targets=[[0.0] * 6],
            )

    skill = _OtherEmbodimentSkill()
    skill.configure()
    skill.activate()
    return skill


def test_non_active_resolver_result_carries_config_error_kind() -> None:
    """A resolver returning a configured-but-not-activated skill → FAILURE_CONFIG_ERROR.

    ``_resolve_and_check_skill`` treats a non-ACTIVE skill as a resolver contract
    violation and raises ``ROSConfigError``; the Result must say so in the uint8.
    """
    from openral_msgs.action import ExecuteRskill

    def _configured_only(*_a: Any, **_k: Any) -> Any:
        from openral_core.schemas import Action, ControlMode
        from openral_rskill.base import rSkillBase

        class _ConfiguredOnlySkill(rSkillBase):
            def __init__(self) -> None:
                super().__init__(
                    name="openral/test-configured-only",
                    version="0.1.0",
                    role="s1",
                    embodiment_tags=["so100_follower"],
                )

            def _configure_impl(self) -> None:
                pass

            def _activate_impl(self) -> None:
                pass

            def _deactivate_impl(self) -> None:
                pass

            def _shutdown_impl(self) -> None:
                pass

            def _step_impl(self, _world_state: Any) -> Action:
                return Action(
                    control_mode=ControlMode.JOINT_POSITION,
                    horizon=1,
                    joint_targets=[[0.0] * 6],
                )

        skill = _ConfiguredOnlySkill()
        skill.configure()  # deliberately NOT activated
        return skill

    result = _dispatch_and_get_result(_configured_only)
    assert not result.success
    assert result.failure_reason.startswith("ROSConfigError:"), result.failure_reason
    assert result.failure_kind == ExecuteRskill.Result.FAILURE_CONFIG_ERROR


@pytest.mark.parametrize(
    ("exc_name", "kind_name", "reason_prefix"),
    [
        ("ROSRuntimeError", "FAILURE_RUNTIME_ERROR", "ROSRuntimeError:"),
        ("ROSGPUMemoryError", "FAILURE_RUNTIME_ERROR", "ROSGPUMemoryError:"),
        ("ROSPerceptionStale", "FAILURE_PERCEPTION_STALE", "ROSPerceptionStale:"),
        ("ROSPlanningError", "FAILURE_PLANNING_ERROR", "ROSPlanningError:"),
    ],
)
def test_typed_step_failures_carry_matching_failure_kind(
    exc_name: str, kind_name: str, reason_prefix: str
) -> None:
    """Each §5 exception raised inside ``skill.step`` maps to its own uint8 kind."""
    import openral_core.exceptions as exc_mod
    from openral_msgs.action import ExecuteRskill

    exc = getattr(exc_mod, exc_name)("raised from the rSkill step")
    result = _dispatch_and_get_result(lambda *_a, **_k: _make_skill_raising(exc))
    assert not result.success
    assert result.failure_reason.startswith(reason_prefix), result.failure_reason
    assert result.failure_kind == getattr(ExecuteRskill.Result, kind_name)


def test_untyped_step_failure_carries_unknown_kind() -> None:
    """A raw non-``ROSError`` escape is FAILURE_UNKNOWN, not a typed kind.

    The distinction is load-bearing for the reasoner: "typed but unclassified"
    and "never entered the OpenRAL exception surface" want different next steps.
    """
    from openral_msgs.action import ExecuteRskill

    result = _dispatch_and_get_result(
        lambda *_a, **_k: _make_skill_raising(ValueError("policy head returned nothing")),
    )
    assert not result.success
    assert result.failure_reason.startswith("ValueError:"), result.failure_reason
    assert result.failure_kind == ExecuteRskill.Result.FAILURE_UNKNOWN


@pytest.mark.parametrize(
    "message",
    [
        "CUDA out of memory. Tried to allocate 64.00 MiB.",
        "CUDA error: CUBLAS_STATUS_ALLOC_FAILED when calling `cublasCreate(handle)`",
    ],
)
def test_out_of_memory_while_loading_carries_a_typed_reason(
    message: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A CUDA OOM while the policy loads ends typed, never as an empty-reason abort.

    Observed live (two-robot restock aisle): ``to_empty`` OOMed inside the resolver, the
    raw torch error escaped the execute callback, and the reasoner saw ``failure_kind=0
    reason=''`` and kept re-dispatching the same load.
    """
    from openral_msgs.action import ExecuteRskill
    from openral_rskill_ros import rskill_runner_node

    released: list[BaseException] = []
    monkeypatch.setattr(rskill_runner_node, "_release_after_load_oom", released.append)

    def _oom(*_a: Any, **_k: Any) -> Any:
        raise RuntimeError(message)

    result = _dispatch_and_get_result(_oom)
    assert len(released) == 1  # the half-loaded policy's VRAM is handed back
    assert not result.success
    assert result.failure_reason.startswith("ROSGPUMemoryError:"), result.failure_reason
    assert result.failure_kind == ExecuteRskill.Result.FAILURE_RUNTIME_ERROR
    assert '"gpu_out_of_memory"' in result.evidence_json, result.evidence_json


def test_typed_runtime_error_while_loading_keeps_its_kind() -> None:
    """A resolver's own ``ROSGPUMemoryError`` keeps its typed kind, not FAILURE_UNKNOWN."""
    from openral_core.exceptions import ROSGPUMemoryError
    from openral_msgs.action import ExecuteRskill

    def _typed(*_a: Any, **_k: Any) -> Any:
        raise ROSGPUMemoryError("weights need 9 GiB, 4 GiB free")

    result = _dispatch_and_get_result(_typed)
    assert not result.success
    assert result.failure_reason.startswith("ROSGPUMemoryError:"), result.failure_reason
    assert result.failure_kind == ExecuteRskill.Result.FAILURE_RUNTIME_ERROR
    assert '"gpu_out_of_memory"' in result.evidence_json, result.evidence_json


_CONFIG = "ROSConfigError: "


def _rewrapped(cause: BaseException) -> FileNotFoundError:
    """lerobot's rewrap: ``raise FileNotFoundError(...) from <the download error>``."""
    exc = FileNotFoundError("config.json not found on the HuggingFace Hub in OpenRAL/zz")
    exc.__cause__ = cause
    return exc


def _oom_after_a_404() -> BaseException:
    """A CUDA OOM raised by a fallback load inside the handler of a Hub 404."""
    from tests.unit.fakes.fake_hf_hub_responses import hub_error

    try:
        raise hub_error("entry_not_found")
    except Exception:
        try:
            raise RuntimeError("CUDA out of memory. Tried to allocate 64.00 MiB.") from None
        except RuntimeError as oom:
            return oom


def _cyclic() -> BaseException:
    a, b = FileNotFoundError("a"), FileNotFoundError("b")
    a.__cause__, b.__cause__ = b, a
    return a


@pytest.mark.parametrize(
    ("case", "prefix", "kind"),
    [
        # Observed live (#825 proof): an unpublished repo ended FAILURE_UNKNOWN and was retried.
        (
            "repo_not_found",
            "ROSConfigError: missing on the Hub: RepositoryNotFoundError",
            "CONFIG_ERROR",
        ),
        (
            "revision_not_found",
            "ROSConfigError: missing on the Hub: RevisionNotFound",
            "CONFIG_ERROR",
        ),
        (
            "entry_not_found",
            "ROSConfigError: missing on the Hub: RemoteEntryNotFound",
            "CONFIG_ERROR",
        ),
        (
            "gated",
            "ROSConfigError: OpenRAL Pro rSkill 'meta-llama/Llama-3.1-8B' is gated",
            "CONFIG_ERROR",
        ),
        ("token_rejected", _CONFIG + "the Hub rejected this machine's token", "CONFIG_ERROR"),
        (
            "local_file",
            "ROSConfigError: a file the rSkill needs is missing: /opt/w/x",
            "CONFIG_ERROR",
        ),
        # May clear by itself: never retire on these.
        ("unavailable", "FileNotFoundError:", "UNKNOWN"),
        ("timeout", "FileNotFoundError:", "UNKNOWN"),
        ("offline_online", "LocalEntryNotFoundError:", "UNKNOWN"),
        ("cycle", "FileNotFoundError:", "UNKNOWN"),
        # Raised while a 404 was handled: still an OOM, and its VRAM is still released.
        ("oom_after_404", "ROSGPUMemoryError:", "RUNTIME_ERROR"),
    ],
)
def test_a_missing_resource_while_loading_is_a_config_error(
    case: str, prefix: str, kind: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A load that can never succeed ends ``FAILURE_CONFIG_ERROR``, so the reasoner retires it.

    The Hub errors come from recorded Hub replies (``tests/unit/fakes``) through
    ``huggingface_hub``'s own status mapping.
    """
    pytest.importorskip("httpx", reason="the recorded Hub replies are httpx responses")
    pytest.importorskip("huggingface_hub.errors", reason="classifies Hub download errors")
    from huggingface_hub.errors import LocalEntryNotFoundError
    from openral_msgs.action import ExecuteRskill
    from openral_rskill_ros import rskill_runner_node

    from tests.unit.fakes.fake_hf_hub_responses import HUB_RESPONSES, hub_error

    monkeypatch.setattr(rskill_runner_node, "_release_after_load_oom", lambda _exc: None)
    exc: BaseException
    if case in HUB_RESPONSES:
        exc = _rewrapped(hub_error(case))
    elif case == "local_file":
        exc = FileNotFoundError(2, "No such file or directory", "/opt/w/x")
    elif case == "timeout":
        exc = _rewrapped(TimeoutError("read timed out"))
    elif case == "offline_online":
        exc = LocalEntryNotFoundError("cannot reach the Hub and the file is not cached")
    elif case == "cycle":
        exc = _cyclic()
    else:
        exc = _oom_after_a_404()

    def _load(*_a: Any, **_k: Any) -> Any:
        raise exc

    result = _dispatch_and_get_result(_load)
    assert not result.success
    assert result.failure_reason.startswith(prefix), result.failure_reason
    assert result.failure_kind == getattr(ExecuteRskill.Result, f"FAILURE_{kind}")


@pytest.mark.parametrize(
    ("reply", "kind", "prefix"),
    [
        # A Hub outage: typed, but never a config error, so the reasoner keeps the skill.
        ("unavailable", "RUNTIME_ERROR", "ROSRuntimeError: Failed to download rskill.yaml"),
        ("repo_not_found", "CONFIG_ERROR", _CONFIG + "missing on the Hub: RepositoryNotFound"),
    ],
)
def test_a_hub_skill_download_error_is_typed_by_the_shared_classifier(
    reply: str, kind: str, prefix: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A Hub-only skill through the real ``ManifestSkillResolver``: the loader types the failure.

    The Hub reply is recorded (``tests/unit/fakes``); ``hf_hub_download`` raises the
    exception ``huggingface_hub`` itself maps it to.
    """
    pytest.importorskip("httpx", reason="the recorded Hub replies are httpx responses")
    import huggingface_hub
    from openral_msgs.action import ExecuteRskill
    from openral_rskill_ros.rskill_runner_node import ManifestSkillResolver

    from tests.unit.fakes.fake_hf_hub_responses import hub_error

    exc = hub_error(reply)

    def _download(**_k: Any) -> str:
        raise exc

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", _download)
    resolver = ManifestSkillResolver(search_paths=[tmp_path], hub_fallback=True)
    result = _dispatch_and_get_result(resolver)
    assert not result.success
    assert result.failure_reason.startswith(prefix), result.failure_reason
    assert result.failure_kind == getattr(ExecuteRskill.Result, f"FAILURE_{kind}")
    assert "gpu_out_of_memory" not in result.evidence_json  # nothing retires a runtime error


def test_offline_and_uncached_is_a_config_error(monkeypatch: pytest.MonkeyPatch) -> None:
    """Under ``HF_HUB_OFFLINE=1`` an uncached file never arrives, so the skill retires."""
    pytest.importorskip("huggingface_hub.errors", reason="classifies Hub download errors")
    from huggingface_hub import constants
    from huggingface_hub.errors import LocalEntryNotFoundError
    from openral_msgs.action import ExecuteRskill

    monkeypatch.setattr(constants, "HF_HUB_OFFLINE", True)
    exc = LocalEntryNotFoundError("offline mode is on and the file is not cached")

    def _load(*_a: Any, **_k: Any) -> Any:
        raise exc

    result = _dispatch_and_get_result(_load)
    assert result.failure_kind == ExecuteRskill.Result.FAILURE_CONFIG_ERROR, result.failure_reason


def test_successful_goal_reports_failure_kind_none() -> None:
    """A skill that signals completion closes success=True with FAILURE_NONE."""
    from openral_core.exceptions import ROSRskillGoalSatisfied
    from openral_core.schemas import Action, ControlMode
    from openral_msgs.action import ExecuteRskill
    from openral_rskill.base import rSkillBase

    class _CompletingSkill(rSkillBase):
        """Emits two chunks, then raises the typed completion signal."""

        def __init__(self) -> None:
            super().__init__(
                name="openral/test-completing-skill",
                version="0.1.0",
                role="s1",
                embodiment_tags=["so100_follower"],
            )
            self._ticks = 0

        def _configure_impl(self) -> None:
            pass

        def _activate_impl(self) -> None:
            pass

        def _deactivate_impl(self) -> None:
            pass

        def _shutdown_impl(self) -> None:
            pass

        def _step_impl(self, _world_state: Any) -> Action:
            self._ticks += 1
            if self._ticks > 2:
                raise ROSRskillGoalSatisfied("reached the commanded pose")
            return Action(
                control_mode=ControlMode.JOINT_POSITION,
                horizon=1,
                joint_targets=[[0.0] * 6],
            )

    def _resolver(*_a: Any, **_k: Any) -> Any:
        skill = _CompletingSkill()
        skill.configure()
        skill.activate()
        return skill

    result = _dispatch_and_get_result(_resolver, deadline_s=5.0)
    assert result.success, result.failure_reason
    assert result.failure_reason == ""
    assert result.failure_kind == ExecuteRskill.Result.FAILURE_NONE
    # Issue #635: the skill's own completion signal is the source of the task verdict.
    from openral_core import TaskOutcome

    assert result.task_outcome == ExecuteRskill.Result.TASK_SUCCEEDED
    assert TaskOutcome.model_validate_json(result.task_outcome_json).source == "skill"


def test_non_skill_resolver_result_carries_config_error_kind() -> None:
    """A resolver returning something that is not an rSkillBase → FAILURE_CONFIG_ERROR.

    This is what the production Hub resolver did until it bound the fetched
    weights to a runtime skill: it handed back the ``rSkill`` packaging handle.
    The embodiment gate then dereferenced ``getattr(skill, "info", None)`` and
    the goal came back ABORTED with an EMPTY failure_reason and failure_kind 0.
    The contract violation must be a typed, named failure.
    """
    from openral_msgs.action import ExecuteRskill

    class _NotASkill:
        """Has neither .info nor .step — the shape of the packaging handle."""

    result = _dispatch_and_get_result(lambda *_a, **_k: _NotASkill())
    assert not result.success
    assert result.failure_reason.startswith("ROSConfigError:"), result.failure_reason
    assert "not an rSkillBase" in result.failure_reason
    assert result.failure_kind == ExecuteRskill.Result.FAILURE_CONFIG_ERROR


def test_preload_loads_the_skill_before_the_first_goal_and_rejects_goals_meanwhile() -> None:
    """``preload_rskill_id`` resolves at on_activate; goals during it are REJECTED, not queued.

    The deadman watchdog opens its first-chunk window on goal ACCEPT, so a
    goal parked behind a multi-minute cold load would be braked for producing
    nothing. The preload has to happen with no goal in existence, and a goal
    that arrives mid-load must be refused outright. Once resident, the goal
    with the same (id, revision, prompt) reuses it — the resolver runs once.
    """
    from openral_msgs.action import ExecuteRskill
    from rclpy.action import ActionClient

    built: list[Any] = []

    def _slow_resolver(*_args: Any, **kwargs: Any) -> Any:
        time.sleep(1.5)  # stands in for the cold load
        skill = _make_named_skill(kwargs.get("rskill_id", "openral/unknown"))
        built.append(skill)
        return skill

    params = {"preload_rskill_id": "openral/skill-a", "preload_prompt": "drive"}
    with _compose_harness(resolver=_slow_resolver, runner_parameters=params) as (
        executor,
        runtime,
        _s,
        _o,
    ):
        node = runtime.skill_runner_node
        client = ActionClient(node, ExecuteRskill, "/openral/execute_rskill")
        _spin_for(executor, 0.2)
        assert client.wait_for_server(timeout_sec=2.0)

        # Mid-preload: the goal is refused at goal_callback, so it never
        # reaches ACCEPTED and never arms the watchdog.
        goal = ExecuteRskill.Goal()
        goal.rskill_id = "openral/skill-a"
        goal.prompt = "drive"
        goal.deadline_s = 0.4
        send_future = client.send_goal_async(goal)
        deadline = time.monotonic() + 3.0
        while not send_future.done() and time.monotonic() < deadline:
            executor.spin_once(timeout_sec=0.02)
        handle = send_future.result()
        assert handle is not None and not handle.accepted, "goal was accepted mid-preload"

        # Let the preload finish; the resolver has now run exactly once.
        _spin_for(executor, 2.5)
        assert len(built) == 1, "preload should have resolved the skill once"

        # Same key → resident skill reused; no second resolve.
        _run_goal(executor, node, "openral/skill-a")
        assert len(built) == 1, "a goal matching the preload key must not reload"


def test_a_releasing_runner_preloads_nothing_and_keeps_the_pin_after_eviction() -> None:
    """``release_rskill_after_goal``: no preload (robots sharing a GPU would each hold a copy),
    and every unpinned goal for the preload id loads its pinned revision, the first and the
    one after the eviction alike, never the Hub head."""
    revisions: list[str] = []

    def _resolver(*_args: Any, **kwargs: Any) -> Any:
        revisions.append(kwargs.get("revision", ""))
        return _make_named_skill(kwargs.get("rskill_id", "openral/unknown"))

    params = {
        "preload_rskill_id": "openral/skill-a",
        "preload_rskill_revision": "db46511",
        "release_rskill_after_goal": True,
    }
    with _compose_harness(resolver=_resolver, runner_parameters=params) as (
        executor,
        runtime,
        _s,
        _o,
    ):
        node = runtime.skill_runner_node
        _spin_for(executor, 1.0)
        assert revisions == [], "nothing loads before the first goal"
        _run_goal(executor, node, "openral/skill-a")
        _run_goal(executor, node, "openral/skill-a")
        assert revisions == ["db46511", "db46511"]


def test_preload_hands_a_safety_violation_to_the_executor() -> None:
    """A ``ROSSafetyViolation`` raised while preloading escapes ``spin()`` (CLAUDE.md §5).

    The preload runs on a worker thread. A bare re-raise there ends only that
    thread, with a traceback on stderr and the node still accepting goals, which
    is a silenced safety violation. The goal path lets the violation escape the
    executor; the preload must reach the same boundary.
    """
    from openral_core.exceptions import ROSSafetyViolation

    def _violating_resolver(*_args: Any, **_kwargs: Any) -> Any:
        raise ROSSafetyViolation("preload tripped a safety check")

    params = {"preload_rskill_id": "openral/skill-a", "preload_prompt": "drive"}
    with _compose_harness(resolver=_violating_resolver, runner_parameters=params) as (
        executor,
        runtime,
        _s,
        _o,
    ):
        with pytest.raises(ROSSafetyViolation, match="preload tripped"):
            _spin_for(executor, 3.0)
        assert not runtime.skill_runner_node._preload_in_flight.is_set()


def test_reactivating_mid_preload_does_not_start_a_second_worker() -> None:
    """A deactivate/activate cycle during a preload keeps the one worker and the goal gate.

    A second worker would clear ``_preload_in_flight`` when the first finished,
    letting a goal through while the second still loads: the goal would then
    block behind the load inside the deadman's first-chunk window.
    """
    built: list[Any] = []

    def _slow_resolver(*_args: Any, **kwargs: Any) -> Any:
        time.sleep(1.5)
        skill = _make_named_skill(kwargs.get("rskill_id", "openral/unknown"))
        built.append(skill)
        return skill

    params = {"preload_rskill_id": "openral/skill-a", "preload_prompt": "drive"}
    with _compose_harness(resolver=_slow_resolver, runner_parameters=params) as (
        executor,
        runtime,
        _s,
        _o,
    ):
        node = runtime.skill_runner_node
        _spin_for(executor, 0.2)
        assert node._preload_in_flight.is_set()
        node.trigger_deactivate()
        node.trigger_activate()
        _spin_for(executor, 0.2)
        assert node._preload_in_flight.is_set(), "the gate dropped while the load still ran"
        _spin_for(executor, 2.5)
        assert len(built) == 1, "a second preload worker ran"
        assert not node._preload_in_flight.is_set()


_NAV2_MANIFEST = (
    Path(__file__).resolve().parents[3] / "rskills" / "rskill-nav2-navigate-to-pose" / "rskill.yaml"
)


def _nav2_goal_params(x: float) -> str:
    return json.dumps({"pose": {"pose": {"position": {"x": x, "y": 0.0, "z": 0.0}}}})


def test_wrapped_ros_skill_is_never_reused() -> None:
    """A ``ROSActionRskill`` is rebuilt for every dispatch, identical or not.

    It merges goal_params_json at configure() (a reuse would send the old
    target) and is single-shot (a reused one reports success without sending
    a goal). Uses the in-tree Nav2 manifest; its embodiment tag is swapped for
    the harness robot's so the runner's embodiment gate admits it.
    """
    pytest.importorskip("nav2_msgs")
    import rclpy
    from openral_core import RSkillManifest
    from openral_rskill.ros_action_rskill import ROSActionRskill

    from tests.integration.fakes.action_servers import navigate_to_pose_server

    manifest = RSkillManifest.from_yaml(str(_NAV2_MANIFEST)).model_copy(
        update={"embodiment_tags": ["so100_follower"]}
    )
    built: list[Any] = []

    def _nav2_resolver(*, goal_params_json: str = "", ros_node: Any = None, **_k: Any) -> Any:
        skill = ROSActionRskill(
            manifest=manifest,
            ros_node=ros_node,
            robot_description=None,
            prompt="",
            prompt_metadata_json="",
            goal_params_json=goal_params_json,
        )
        skill.configure()
        skill.activate()
        built.append(skill)
        return skill

    with _compose_harness(resolver=_nav2_resolver) as (executor, runtime, _safety, _observed):
        # configure() waits for the wrapped server; host one at the graph boundary.
        nav2_side = rclpy.create_node("openral_test_nav2_side")
        server = navigate_to_pose_server(nav2_side)
        executor.add_node(nav2_side)
        try:
            _spin_for(executor, 0.3)
            runner = runtime.skill_runner_node
            kwargs = {
                "rskill_id": manifest.name,
                "revision": "",
                "prompt": "go",
                "prompt_metadata_json": "",
            }
            first = runner._acquire_skill(**kwargs, goal_params_json=_nav2_goal_params(1.0))
            again = runner._acquire_skill(**kwargs, goal_params_json=_nav2_goal_params(1.0))
            moved = runner._acquire_skill(**kwargs, goal_params_json=_nav2_goal_params(2.0))
        finally:
            server.destroy()
            executor.remove_node(nav2_side)
            nav2_side.destroy_node()

    assert len({id(first), id(again), id(moved)}) == 3, "a wrapped skill was reused"
    assert len(built) == 3
    assert moved._goal_dict["pose"]["pose"]["position"]["x"] == 2.0


def test_vla_style_skill_stays_resident_across_goal_params() -> None:
    """A policy skill (``set_goal_prompt``, every VLA) must not reload when goal params vary.

    Its weights are keyed by ``(rskill_id, revision)`` alone; any other skill bakes the
    per-goal inputs in when it is built, so for it they stay in the key.
    """
    built: list[Any] = []
    prompts: list[str] = []

    def _resolver(**_k: Any) -> Any:
        skill = _make_constant_skill()
        skill.set_goal_prompt = prompts.append
        built.append(skill)
        return skill

    with _compose_harness(resolver=_resolver) as (_executor, runtime, _safety, _observed):
        runner = runtime.skill_runner_node
        kwargs = {"rskill_id": "openral/test-constant-skill", "revision": "", "prompt": "go"}
        first = runner._acquire_skill(**kwargs, prompt_metadata_json="", goal_params_json="")
        second = runner._acquire_skill(
            **kwargs, prompt_metadata_json="", goal_params_json='{"speed": "slow"}'
        )

    assert second is first
    assert len(built) == 1


def test_unpinned_goal_reuses_a_pinned_preload() -> None:
    """A goal with no revision must not evict the same skill preloaded at a pinned revision.

    Deploy profiles pin ``preload_rskill_revision`` while dispatchers send an empty revision;
    a reload there cost ~7 s (8 GB pi0.5) inside the goal's watchdog window. A goal pinning a
    different revision still reloads.
    """
    built: list[Any] = []

    def _resolver(**_k: Any) -> Any:
        skill = _make_constant_skill()
        skill.set_goal_prompt = lambda _p: None
        built.append(skill)
        return skill

    with _compose_harness(resolver=_resolver) as (_executor, runtime, _safety, _observed):
        runner = runtime.skill_runner_node
        kwargs = {
            "rskill_id": "openral/test-constant-skill",
            "prompt": "go",
            "prompt_metadata_json": "",
            "goal_params_json": "",
        }
        preloaded = runner._acquire_skill(**kwargs, revision="c3d195e")
        unpinned = runner._acquire_skill(**kwargs, revision="")
        assert runner._resident_key[1] == "c3d195e"
        other = runner._acquire_skill(**kwargs, revision="v2")

    assert unpinned is preloaded
    assert other is not preloaded
    assert len(built) == 2


def test_unpinned_goal_on_a_pinned_preload_stamps_the_pinned_revision() -> None:
    """Chunks of an unpinned goal that reuses a pinned preload carry the preload's revision."""
    from openral_msgs.action import ExecuteRskill
    from rclpy.action import ActionClient

    def _resolver(**_k: Any) -> Any:
        skill = _make_constant_skill()
        skill.set_goal_prompt = lambda _p: None
        return skill

    with _compose_harness(resolver=_resolver) as (executor, runtime, _safety, observed):
        runner = runtime.skill_runner_node
        runner._acquire_skill(
            rskill_id="openral/test-constant-skill",
            revision="c3d195e",
            prompt="go",
            prompt_metadata_json="",
            goal_params_json="",
        )
        client = ActionClient(runner, ExecuteRskill, "/openral/execute_rskill")
        _spin_for(executor, 0.5)
        assert client.wait_for_server(timeout_sec=2.0)
        _await_result(_send_goal(client, executor, prompt="go", deadline_s=1.0), executor)

    assert observed["candidate"], "no ActionChunk landed on /openral/candidate_action"
    assert {c.rskill_revision for c in observed["candidate"]} == {"c3d195e"}


def test_runner_refuses_a_skill_whose_gripper_encoding_does_not_fit_the_robot() -> None:
    """The runner runs ``rSkill.check_gripper_conventions`` when it resolves a skill.

    The harness robot is the SO-100 (gripper ``normalized_open_unit``, end
    effector ``gripper``); the RoboCasa skill sends ``normalized_close_symmetric``
    to ``panda_gripper``, so resolving it must fail before any chunk is sent. Its
    embodiment tags are retargeted to the SO-100 and its camera requirements
    dropped, so the gripper gate, not the embodiment or sensor gate, is the one
    that refuses it.
    """
    from openral_core import RSkillManifest
    from openral_core.exceptions import ROSCapabilityMismatch
    from openral_core.schemas import RSkillState

    manifest = RSkillManifest.from_yaml(
        str(_REPO / "rskills" / "xr1-robocasa365" / "rskill.yaml")
    ).model_copy(update={"embodiment_tags": ["so100_follower"], "sensors_required": []})
    resolved: list[Any] = []

    def _resolver(**_k: Any) -> Any:
        skill = _make_constant_skill()
        skill.manifest = manifest
        resolved.append(skill)
        return skill

    with (
        _compose_harness(resolver=_resolver) as (_executor, runtime, _safety, _observed),
        pytest.raises(ROSCapabilityMismatch, match="panda_gripper"),
    ):
        runtime.skill_runner_node._acquire_skill(
            rskill_id=manifest.name,
            revision="",
            prompt="go",
            prompt_metadata_json="",
            goal_params_json="",
        )
    # An opaque resolver hands back a loaded skill that is never made resident:
    # the runner shuts the refused one down itself.
    assert resolved[0].info.state is RSkillState.FINALIZED


@pytest.mark.parametrize(
    ("skill_dir", "match"),
    [
        # An S2 scene-query VLM: not an ExecuteRskill kind.
        ("qwen35-4b-nf4", "kind='vlm'"),
        # A RoboCasa policy on the SO-100 harness: the embodiment gate's message,
        # which no build-time check produces.
        ("xr1-robocasa365", r"requires embodiment tag\(s\) \['panda_mobile'\]"),
    ],
)
def test_a_refused_dispatch_leaves_the_resident_skill_loaded(skill_dir: str, match: str) -> None:
    """The production resolver is gated before eviction: a refusal loads and unloads nothing.

    A resident (preloaded) skill must survive a goal the gates refuse. Eviction
    happens only after the gate and before ``build()``, so the resident still
    being loaded and ACTIVE afterwards proves the refusal came from the manifest
    gate, before any eviction or weight load.
    """
    from openral_core import RSkillManifest
    from openral_core.exceptions import ROSCapabilityMismatch
    from openral_core.schemas import RSkillState
    from openral_rskill_ros.rskill_runner_node import ManifestSkillResolver

    resolver = ManifestSkillResolver(search_paths=[_REPO / "rskills"], hub_fallback=False)
    rskill_id = RSkillManifest.from_yaml(str(_REPO / "rskills" / skill_dir / "rskill.yaml")).name
    with _compose_harness(resolver=resolver) as (_executor, runtime, _safety, _observed):
        node = runtime.skill_runner_node
        resident = _make_constant_skill()
        node._resident_skill = resident
        node._resident_key = ("openral/test-constant-skill", "", "go", "", "")
        with pytest.raises(ROSCapabilityMismatch, match=match):
            node._acquire_skill(
                rskill_id=rskill_id,
                revision="",
                prompt="go",
                prompt_metadata_json="",
                goal_params_json="",
            )
        assert node._resident_skill is resident
        assert resident.info.state is RSkillState.ACTIVE


def test_runner_refuses_a_manifestless_s2_skill_and_releases_it() -> None:
    """A code-built skill with no manifest has only ``info.role``: ``s2`` is refused, then freed."""
    from openral_core.exceptions import ROSCapabilityMismatch
    from openral_core.schemas import RSkillState

    resolved: list[Any] = []

    def _resolver(**_k: Any) -> Any:
        skill = _make_constant_skill()
        skill._update(role="s2")
        resolved.append(skill)
        return skill

    with (
        _compose_harness(resolver=_resolver) as (_executor, runtime, _safety, _observed),
        pytest.raises(ROSCapabilityMismatch, match="role='s2'"),
    ):
        runtime.skill_runner_node._acquire_skill(
            rskill_id="openral/test-constant-skill",
            revision="",
            prompt="go",
            prompt_metadata_json="",
            goal_params_json="",
        )
    assert resolved[0].info.state is RSkillState.FINALIZED


class _EstopRig:
    """An ExecuteRskill client plus an e-stop publisher already matched to the runner."""

    def __init__(self, executor: Any, runtime: Any) -> None:
        import rclpy
        from openral_msgs.action import ExecuteRskill
        from openral_msgs.msg import EstopCleared
        from rclpy.action import ActionClient
        from rclpy.qos import QoSProfile, QoSReliabilityPolicy
        from std_msgs.msg import Empty

        self.executor = executor
        self.runner = runtime.skill_runner_node
        self._cleared = EstopCleared
        self.client = ActionClient(
            runtime.skill_runner_node, ExecuteRskill, "/openral/execute_rskill"
        )
        self.helper = rclpy.create_node("openral_skill_runner_wrapped_estop_test")
        executor.add_node(self.helper)
        qos = QoSProfile(reliability=QoSReliabilityPolicy.RELIABLE, depth=10)
        self._empty = Empty
        self.estop_pub = self.helper.create_publisher(Empty, "/openral/estop", qos)
        self.cleared_pub = self.helper.create_publisher(EstopCleared, "/openral/estop_cleared", qos)
        self.spin_until(
            lambda: (
                self.estop_pub.get_subscription_count() > 0
                and self.cleared_pub.get_subscription_count() > 0
            ),
            5.0,
            "the runner's e-stop subscriptions",
        )
        assert self.client.wait_for_server(timeout_sec=2.0)

    def spin_until(self, cond: Any, within_s: float, what: str) -> None:
        deadline = time.monotonic() + within_s
        while not cond() and time.monotonic() < deadline:
            self.executor.spin_once(timeout_sec=0.02)
        assert cond(), f"timed out after {within_s} s waiting for {what}"

    def send(self, goal: Any) -> Any:
        """Send ``goal``; return its handle (``accepted`` may be False)."""
        future = self.client.send_goal_async(goal)
        self.spin_until(future.done, 15.0, "the goal response")
        return future.result()

    def result(self, handle: Any, within_s: float) -> Any:
        future = handle.get_result_async()
        self.spin_until(future.done, within_s, "the goal result")
        return future.result().result

    def estop(self) -> None:
        self.estop_pub.publish(self._empty())

    def estop_cleared(self) -> None:
        """The kernel's release, covering every stop the runner holds (ADR-0140)."""
        self.cleared_pub.publish(self._cleared(stop_epoch=self.runner._stop_gate.floor))

    def close(self) -> None:
        self.executor.remove_node(self.helper)
        self.helper.destroy_node()


def _nav2_skill_resolver() -> Any:
    from openral_core import RSkillManifest
    from openral_rskill.ros_action_rskill import ROSActionRskill

    manifest = RSkillManifest.from_yaml(str(_NAV2_MANIFEST)).model_copy(
        update={"embodiment_tags": ["so100_follower"]}
    )

    def _resolver(*, goal_params_json: str = "", ros_node: Any = None, **_k: Any) -> Any:
        skill = ROSActionRskill(
            manifest=manifest,
            ros_node=ros_node,
            robot_description=None,
            prompt="",
            prompt_metadata_json="",
            goal_params_json=goal_params_json,
        )
        skill.configure()
        skill.activate()
        return skill

    return _resolver


def _nav2_goal(deadline_s: float) -> Any:
    from openral_msgs.action import ExecuteRskill

    goal = ExecuteRskill.Goal()
    goal.rskill_id = "OpenRAL/rskill-nav2-mobile_base-navigate_to_pose"
    goal.prompt = "drive"
    goal.goal_params_json = _nav2_goal_params(2.0)
    goal.deadline_s = deadline_s
    return goal


_ROUTE_REFUSED = "robot 'openamrobot_v2': its navigation would drive the real base"


@pytest.mark.parametrize(
    ("parameters", "opened_later", "reason"),
    [
        ({"base_motion_refusal": _ROUTE_REFUSED}, False, _ROUTE_REFUSED),
        # Nothing said that the twist is routed: a runner started without the deploy launch.
        ({"hal_mode": "real", "base_motion_refusal": None}, False, "base_motion_refusal"),
        # `ros2 param set` on the active node opens nothing.
        ({"hal_mode": "real", "base_motion_refusal": None}, True, "base_motion_refusal"),
        ({"base_motion_refusal": _ROUTE_REFUSED}, True, _ROUTE_REFUSED),
    ],
    ids=["refused", "never_set", "never_set_opened_later", "refused_opened_later"],
)
def test_a_navigation_goal_the_kernel_would_not_see_is_refused(
    tmp_path: Path, parameters: dict[str, str], opened_later: bool, reason: str
) -> None:
    """On a real base whose twist skips the kernel, the goal ends before the skill is built."""
    from openral_msgs.action import ExecuteRskill
    from openral_rskill_ros.rskill_runner_node import ManifestSkillResolver
    from rclpy.parameter import Parameter

    raw = yaml.safe_load(_NAV2_MANIFEST.read_text())
    raw["embodiment_tags"] = ["so100_follower"]
    (tmp_path / "nav2").mkdir()
    (tmp_path / "nav2" / "rskill.yaml").write_text(yaml.safe_dump(raw))
    # Without a node it cannot build a wrapped skill: past the check, the goal ends as another kind.
    resolver = ManifestSkillResolver(search_paths=[tmp_path], hub_fallback=False)

    with _compose_harness(resolver=resolver, runner_parameters=parameters) as (
        executor,
        runtime,
        _s,
        _o,
    ):
        rig = _EstopRig(executor, runtime)
        runner = runtime.skill_runner_node
        runner._needs_kernel = False  # this harness has none; see test_runner_needs_kernel_live
        if opened_later:
            runner.set_parameters([Parameter("base_motion_refusal", value="")])
            runner.set_parameters([Parameter("hal_mode", value="sim")])
        try:
            result = rig.result(rig.send(_nav2_goal(60.0)), 15.0)
        finally:
            rig.close()

    assert not result.success
    assert result.failure_kind == ExecuteRskill.Result.FAILURE_CAPABILITY_MISMATCH
    assert reason in result.failure_reason


@pytest.mark.parametrize("accept_cancel", [True, False], ids=["cancelled", "cancel_rejected"])
def test_an_estop_ends_an_in_flight_wrapped_nav2_goal(accept_cancel: bool) -> None:
    """``/openral/estop`` mid-goal cancels the wrapped Nav2 goal, and the goal is an e-stop.

    Before this, the runner only latched: the wrapped wait polled cancel and its budget,
    never the e-stop, so Nav2 kept its goal and a goal finishing later read as success.
    A server that refuses the cancel still ends the goal as FAILURE_SAFETY_ESTOP, naming
    that the wrapped goal may still be running, and the runner then refuses new goals,
    even after an e-stop reset, until that goal has ended.
    """
    pytest.importorskip("nav2_msgs")
    import rclpy
    from openral_msgs.action import ExecuteRskill
    from openral_msgs.msg import ResultOnlyGoal
    from rclpy.qos import QoSDurabilityPolicy, QoSProfile

    from tests.integration.fakes.action_servers import held_navigate_to_pose_server

    outcomes: list[str] = []
    told: list[bool] = []  # the deadman, about an unconfirmed cancel
    with _compose_harness(resolver=_nav2_skill_resolver()) as (executor, runtime, _s, _o):
        nav2_side = rclpy.create_node("openral_test_nav2_held")
        nav2_side.create_subscription(
            ResultOnlyGoal,
            "/openral/result_only_goal",
            lambda msg: told.append(msg.cancel_unconfirmed),
            QoSProfile(depth=10, durability=QoSDurabilityPolicy.TRANSIENT_LOCAL),
        )
        server = held_navigate_to_pose_server(
            nav2_side, outcomes, accept_cancel=accept_cancel, hold_s=30.0
        )
        executor.add_node(nav2_side)
        rig = _EstopRig(executor, runtime)
        try:
            handle = rig.send(_nav2_goal(60.0))
            assert handle.accepted
            rig.spin_until(lambda: "executing" in outcomes, 15.0, "Nav2 to start the goal")
            rig.estop()
            result = rig.result(handle, 11.0)
            ended_when_reported = list(outcomes)
            rig.spin_until(lambda: any(told) is not accept_cancel, 3.0, "the deadman to be told")
            if not accept_cancel:
                assert told[-1], "the deadman must hold the robot: Nav2 may still drive it"
                # The stopped goal may still be driving: a reset must not let a new one in.
                rig.estop_cleared()
                rig.spin_until(
                    lambda: not runtime.skill_runner_node._estop_latched, 3.0, "the reset"
                )
                assert not rig.send(_nav2_goal(60.0)).accepted
                server.release()  # the held goal ends at its server
                rig.spin_until(lambda: "succeeded" in outcomes, 3.0, "the held goal to end")
                rig.spin_until(lambda: not told[-1], 3.0, "the deadman to be told of the end")
                _spin_for(executor, 0.3)  # its result reaches the runner's client
                assert rig.send(_nav2_goal(60.0)).accepted
        finally:
            server.release()
            rig.close()
            server.destroy()
            executor.remove_node(nav2_side)
            nav2_side.destroy_node()

    assert not result.success
    assert result.failure_kind == ExecuteRskill.Result.FAILURE_SAFETY_ESTOP, result.failure_reason
    assert result.failure_reason.startswith("safety_estop:"), result.failure_reason
    if accept_cancel:
        assert ended_when_reported == ["executing", "canceled"], ended_when_reported
    else:
        assert "may still be running" in result.failure_reason
        assert ended_when_reported == ["executing"], "the held goal should still be running"


@contextmanager
def _listener(executor: Any, kind: str) -> Iterator[Any]:
    """Who reads the announcements: an ``active`` or ``inactive`` deadman, a ``recorder``, or
    ``nobody``. Yields the node."""
    import rclpy
    from openral_msgs.msg import ResultOnlyGoal
    from openral_safety_watchdog.deadman_watchdog_node import DeadmanWatchdogNode
    from rclpy.qos import QoSDurabilityPolicy, QoSProfile

    if kind == "recorder":  # as `ros2 bag record -a` subscribes
        node: Any = rclpy.create_node("openral_test_recorder")
        latest = QoSProfile(depth=1, durability=QoSDurabilityPolicy.TRANSIENT_LOCAL)
        node.create_subscription(
            ResultOnlyGoal, "/openral/result_only_goal", lambda _: None, latest
        )
    elif kind == "nobody":
        yield None
        return
    else:
        node = DeadmanWatchdogNode()
        status = "/openral/execute_rskill/_action/status"  # as the deploy sets it
        node.set_parameters([rclpy.parameter.Parameter("arm_status_topic", value=status)])
        node.trigger_configure()
        if kind == "active":
            node.trigger_activate()
    executor.add_node(node)
    try:
        yield node
    finally:
        executor.remove_node(node)
        node.destroy_node()


@pytest.mark.parametrize("listener", ["active", "stop lost", "inactive", "recorder", "nobody"])
def test_an_unconfirmed_cancel_does_not_claim_a_stop_that_nobody_makes(
    listener: str, capfd: pytest.CaptureFixture[str]
) -> None:
    import threading

    from openral_msgs.msg import ResultOnlyGoal

    with (
        _compose_harness() as (executor, runtime, _s, _o),
        _listener(executor, "active" if listener == "stop lost" else listener),
    ):
        runner = runtime.skill_runner_node
        if listener == "stop lost":
            runner.destroy_subscription(runner._estop_sub)
            runner.destroy_subscription(runner._safety_status_sub)
        deadline = time.monotonic() + 10.0
        while listener != "nobody" and not runner._result_only_pub.get_subscription_count():
            assert time.monotonic() < deadline
            executor.spin_once(timeout_sec=0.05)
        _spin_for(executor, 1.0)  # the answer's topic has connected too
        capfd.readouterr()
        report = threading.Thread(
            target=runner._report_unconfirmed_cancel, args=(ResultOnlyGoal(rskill_id="nav"), True)
        )
        report.start()
        while report.is_alive():
            executor.spin_once(timeout_sec=0.02)
        said = capfd.readouterr().err
    assert "rskill_runner.cancel_unconfirmed" in said
    assert ("the deadman stops it" in said) == (listener == "active"), said
    assert ("NO STOP HAS BEEN SEEN" in said) == (listener == "stop lost"), said
    assert ("NOTHING STOPS IT" in said) == (listener not in ("active", "stop lost")), said


@pytest.mark.parametrize(
    ("needs", "listener"),
    [
        (True, "active"),
        (True, "inactive"),
        (True, "recorder"),
        (True, "nobody"),
        (False, "nobody"),
    ],
)
def test_nav2_gets_no_goal_that_no_active_deadman_watches(needs: bool, listener: str) -> None:
    """Otherwise nothing stops the robot when the runner dies in the first seconds."""
    pytest.importorskip("nav2_msgs")
    import rclpy
    from openral_core import ControllerEvidence
    from openral_msgs.action import ExecuteRskill

    from tests.integration.fakes.action_servers import held_navigate_to_pose_server

    drives: list[str] = []
    with (
        _compose_harness(
            resolver=_nav2_skill_resolver(), runner_parameters={"needs_deadman": needs}
        ) as (executor, runtime, _s, _o),
        _listener(executor, listener),
    ):
        nav2_side = rclpy.create_node("openral_test_nav2_deadman")
        server = held_navigate_to_pose_server(nav2_side, drives, hold_s=0.2)
        executor.add_node(nav2_side)
        rig = _EstopRig(executor, runtime)
        try:
            result = rig.result(rig.send(_nav2_goal(60.0)), 15.0)
        finally:
            rig.close()
            server.destroy()
            executor.remove_node(nav2_side)
            nav2_side.destroy_node()

    if needs and listener != "active":
        assert result.failure_kind == ExecuteRskill.Result.FAILURE_RUNTIME_ERROR
        evidence = ControllerEvidence.model_validate_json(result.evidence_json)
        assert (evidence.controller_name, evidence.state) == ("deadman_watchdog", "deadman_absent")
        assert "send the goal again" in result.failure_reason
        assert drives == []
    else:
        assert result.success, result.failure_reason
        assert "succeeded" in drives


def test_a_stop_while_a_nav2_goal_waits_for_the_deadman_ends_it_as_stopped() -> None:
    """Not as a fault that the reasoner tries again."""
    pytest.importorskip("nav2_msgs")
    import rclpy
    from openral_msgs.action import ExecuteRskill

    from tests.integration.fakes.action_servers import held_navigate_to_pose_server

    drives: list[str] = []
    with _compose_harness(
        resolver=_nav2_skill_resolver(), runner_parameters={"needs_deadman": True}
    ) as (executor, runtime, _s, _o):
        nav2_side = rclpy.create_node("openral_test_nav2_waiting")
        server = held_navigate_to_pose_server(nav2_side, drives, hold_s=0.2)
        executor.add_node(nav2_side)
        rig = _EstopRig(executor, runtime)
        runner = runtime.skill_runner_node
        asked: list[float] = []
        ask = runner._publish_unless_shut_down

        def _ask(publisher: Any, msg: Any, what: str) -> bool:
            if publisher is runner._result_only_pub:
                asked.append(time.monotonic())
            return bool(ask(publisher, msg, what))

        runner._publish_unless_shut_down = _ask
        try:
            handle = rig.send(_nav2_goal(60.0))
            rig.spin_until(lambda: len(asked) >= 2, 15.0, "the runner to wait for the deadman")
            rig.estop()
            result = rig.result(handle, 10.0)
        finally:
            rig.close()
            server.destroy()
            executor.remove_node(nav2_side)
            nav2_side.destroy_node()
    assert result.failure_kind == ExecuteRskill.Result.FAILURE_SAFETY_ESTOP, result.failure_reason
    assert drives == []


def test_a_cancel_that_nav2_refuses_ends_as_the_deadmans_stop_and_is_settled_after_a_cleanup() -> (
    None
):
    """A person has to reset the robot: "cancelled" would have the reasoner send the next goal.

    The runner is cleaned up while Nav2 still drives. When Nav2 ends, the deadman hears it, and the
    next reset holds.
    """
    pytest.importorskip("nav2_msgs")
    import rclpy
    from openral_msgs.action import ExecuteRskill

    from tests.integration.fakes.action_servers import held_navigate_to_pose_server

    drives: list[str] = []
    with (
        _compose_harness(
            resolver=_nav2_skill_resolver(), runner_parameters={"needs_deadman": True}
        ) as (executor, runtime, _s, _o),
        _listener(executor, "active") as deadman,
    ):
        nav2_side = rclpy.create_node("openral_test_nav2_refuses")
        server = held_navigate_to_pose_server(nav2_side, drives, accept_cancel=False, hold_s=30.0)
        executor.add_node(nav2_side)
        rig = _EstopRig(executor, runtime)
        try:
            handle = rig.send(_nav2_goal(60.0))
            rig.spin_until(lambda: "executing" in drives, 15.0, "Nav2 to start the goal")
            handle.cancel_goal_async()
            result = rig.result(handle, 11.0)
            assert deadman._cancel_unconfirmed
            runner = runtime.skill_runner_node
            runner.trigger_deactivate()
            runner.trigger_cleanup()
            _spin_for(executor, 0.3)
            assert deadman._cancel_unconfirmed, "Nav2 still drives"
            server.release()
            rig.spin_until(
                lambda: not deadman._cancel_unconfirmed, 5.0, "the deadman to hear of the end"
            )
        finally:
            server.release()
            rig.close()
            server.destroy()
            executor.remove_node(nav2_side)
            nav2_side.destroy_node()
    assert result.failure_kind == ExecuteRskill.Result.FAILURE_SAFETY_ESTOP, result.failure_reason
    assert "may still be running" in result.failure_reason


def _hears_a_reset(deadman: Any) -> None:
    """The kernel stops, and a person resets it."""
    from openral_msgs.msg import SafetyStatus

    for latched in (True, False):
        status = SafetyStatus(latched=latched)
        status.header.stamp = deadman.get_clock().now().to_msg()
        deadman._on_safety_status(status)


@contextmanager
def _driving(executor: Any, runtime: Any, **server: Any) -> Iterator[tuple[_EstopRig, Any, Any]]:
    """Nav2 drives for the runner, and refuses a cancel; yields the rig, its goal and Nav2."""
    import rclpy

    from tests.integration.fakes.action_servers import held_navigate_to_pose_server

    drives: list[str] = []
    nav2_side = rclpy.create_node("openral_test_nav2_drives")
    nav2 = held_navigate_to_pose_server(nav2_side, drives, accept_cancel=False, **server)
    executor.add_node(nav2_side)
    rig = _EstopRig(executor, runtime)
    try:
        handle = rig.send(_nav2_goal(60.0))
        rig.spin_until(lambda: "executing" in drives, 15.0, "Nav2 to start the goal")
        yield rig, handle, nav2
    finally:
        nav2.release()
        rig.close()
        nav2.destroy()
        executor.remove_node(nav2_side)
        nav2_side.destroy_node()


def test_a_cleanup_during_the_cancel_does_not_lose_the_goals_end() -> None:
    """The cleanup took the wrapped client away while its goal was open: the deadman was told that
    the cancel is unconfirmed, and never that the goal has ended."""
    pytest.importorskip("nav2_msgs")
    with (
        _compose_harness(
            resolver=_nav2_skill_resolver(), runner_parameters={"needs_deadman": True}
        ) as (executor, runtime, _s, _o),
        _listener(executor, "active") as deadman,
        _driving(executor, runtime) as (rig, _handle, nav2),
    ):
        runner = runtime.skill_runner_node
        runner.trigger_deactivate()
        runner.trigger_cleanup()
        rig.spin_until(lambda: deadman._cancel_unconfirmed, 5.0, "the deadman to be told")
        nav2.release()
        rig.spin_until(lambda: not deadman._cancel_unconfirmed, 5.0, "it to hear of the end")
        rig.spin_until(lambda: runner._active_goal is None, 10.0, "the runner's goal to end")
        with _listener(executor, "active") as later:
            rig.spin_until(
                lambda: later._result_only_sub.get_publisher_count() > 0, 10.0, "the runner"
            )
            _spin_for(executor, 1.0)
            assert not later._live_goal_ids and not later._cancel_unconfirmed
        _hears_a_reset(deadman)
        assert not deadman._triggered
        _spin_for(executor, 7.0)  # longer than the 5 s after which a silent runner is dead
        assert not deadman._triggered, "the reset does not hold"


def test_shutting_the_runner_down_while_it_drives_cancels_nav2s_goal() -> None:
    """It heard no stop any more, and its repeats kept the deadman from stopping the robot."""
    pytest.importorskip("nav2_msgs")
    with (
        _compose_harness(
            resolver=_nav2_skill_resolver(), runner_parameters={"needs_deadman": True}
        ) as (executor, runtime, _s, _o),
        _listener(executor, "active") as deadman,
        _driving(executor, runtime) as (rig, _handle, _nav2),
    ):
        runtime.skill_runner_node.trigger_shutdown()
        rig.spin_until(lambda: deadman._cancel_unconfirmed, 5.0, "the cancel, which is refused")


def test_a_deadman_that_starts_after_the_runners_cleanup_watches_no_old_goal() -> None:
    """DDS keeps the last announcement for it, and no status says any more that the goal ended:
    it stopped the robot after 5 s, and again after every reset."""
    pytest.importorskip("nav2_msgs")
    with (
        _compose_harness(resolver=_nav2_skill_resolver()) as (executor, runtime, _s, _o),
        _driving(executor, runtime, hold_s=0.2) as (rig, handle, _nav2),
    ):
        assert rig.result(handle, 15.0).success
        runtime.skill_runner_node.trigger_deactivate()
        runtime.skill_runner_node.trigger_cleanup()
        with _listener(executor, "active") as deadman:
            rig.spin_until(
                lambda: deadman._result_only_sub.get_publisher_count() > 0, 10.0, "the runner"
            )
            _spin_for(executor, 1.0)
            assert not deadman._live_goal_ids


def test_a_deadman_that_missed_the_end_of_a_goal_hears_it_after_its_next_stop() -> None:
    """The end is sent once, and the next goal's announcement replaces it for a deadman that was
    frozen: it stopped the robot after every reset, until the deploy was restarted."""
    pytest.importorskip("nav2_msgs")
    from openral_msgs.msg import ResultOnlyGoal

    with (
        _compose_harness(
            resolver=_nav2_skill_resolver(), runner_parameters={"needs_deadman": True}
        ) as (executor, runtime, _s, _o),
        _listener(executor, "active") as deadman,
        _driving(executor, runtime) as (rig, handle, nav2),
    ):
        handle.cancel_goal_async()
        rig.result(handle, 11.0)
        assert deadman._cancel_unconfirmed
        executor.remove_node(deadman)  # it is frozen
        nav2.release()
        runner = runtime.skill_runner_node
        _spin_for(executor, 2.0)  # the runner hears of the end, and says so
        runner._result_only_pub.publish(ResultOnlyGoal(goal_uuid=[7] * 16, rskill_id="next"))
        _spin_for(executor, 0.5)
        executor.add_node(deadman)
        _spin_for(executor, 0.5)
        assert deadman._cancel_unconfirmed, "the premise: it has missed the end"
        _hears_a_reset(deadman)
        rig.spin_until(lambda: not deadman._cancel_unconfirmed, 5.0, "it to hear of the end")


def test_a_goal_that_completes_under_a_latched_estop_is_not_a_success() -> None:
    """A skill whose completion lands after ``/openral/estop`` ends as an e-stop, not success.

    The per-tick guard runs before each step, so a step already running when the stop
    latches (a wrapped wait, a slow policy) used to fall through to ``success=True``.
    """
    import threading

    from openral_core.exceptions import ROSRskillGoalSatisfied
    from openral_core.schemas import Action
    from openral_msgs.action import ExecuteRskill
    from openral_rskill.base import rSkillBase

    in_step, release = threading.Event(), threading.Event()

    class _HeldCompletingSkill(rSkillBase):
        """Its first step blocks until released, then signals completion."""

        def __init__(self) -> None:
            super().__init__(
                name="openral/test-held-completing-skill",
                version="0.1.0",
                role="s1",
                embodiment_tags=["so100_follower"],
            )

        def _configure_impl(self) -> None:
            pass

        def _activate_impl(self) -> None:
            pass

        def _deactivate_impl(self) -> None:
            pass

        def _shutdown_impl(self) -> None:
            pass

        def _step_impl(self, _world_state: Any) -> Action:
            in_step.set()
            release.wait(timeout=10.0)
            raise ROSRskillGoalSatisfied("reached the target")

    def _resolver(*_a: Any, **_k: Any) -> Any:
        skill = _HeldCompletingSkill()
        skill.configure()
        skill.activate()
        return skill

    goal = ExecuteRskill.Goal()
    goal.rskill_id = "openral/test-held-completing-skill"
    goal.prompt = "go"
    goal.deadline_s = 20.0
    with _compose_harness(resolver=_resolver) as (executor, runtime, _s, _o):
        rig = _EstopRig(executor, runtime)
        try:
            handle = rig.send(goal)
            assert handle.accepted
            rig.spin_until(in_step.is_set, 10.0, "the skill's step")
            rig.estop()
            rig.spin_until(
                lambda: runtime.skill_runner_node._estop_latched, 3.0, "the runner's latch"
            )
            release.set()  # the step completes with the stop latched
            result = rig.result(handle, 5.0)
        finally:
            release.set()
            rig.close()

    assert not result.success
    assert result.failure_kind == ExecuteRskill.Result.FAILURE_SAFETY_ESTOP, result.failure_reason
    assert "while a safety stop was latched" in result.failure_reason, result.failure_reason


def test_the_runner_lists_an_ended_goal_as_long_as_the_deadman_counts_on(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The deadman takes a goal that is missing sooner for one whose runner was replaced."""
    import openral_rskill_ros.rskill_runner_node as runner_module
    from action_msgs.msg import GoalStatusArray
    from openral_core.exceptions import ROSConfigError
    from openral_core.stop_epoch import ENDED_GOAL_LISTED_S
    from openral_msgs.action import ExecuteRskill
    from openral_safety_watchdog import deadman_watchdog_node
    from rclpy.qos import qos_profile_action_status_default

    assert deadman_watchdog_node.ENDED_GOAL_LISTED_S == ENDED_GOAL_LISTED_S
    assert runner_module.ENDED_GOAL_LISTED_S == ENDED_GOAL_LISTED_S
    listed_s = 2.0  # the same, but short enough to see its end
    monkeypatch.setattr(runner_module, "ENDED_GOAL_LISTED_S", listed_s)

    def _resolver(*_a: Any, **_k: Any) -> Any:
        raise ROSConfigError("every goal ends at once")

    goal = ExecuteRskill.Goal(rskill_id="openral/test-none", prompt="go")
    listed: list[int] = []
    with _compose_harness(resolver=_resolver) as (executor, runtime, _s, _o):
        rig = _EstopRig(executor, runtime)
        try:
            rig.helper.create_subscription(
                GoalStatusArray,
                "/openral/execute_rskill/_action/status",
                lambda m: listed.append(len(m.status_list)),
                qos_profile_action_status_default,
            )
            for goals in (1, 2):
                rig.result(rig.send(goal), 10.0)
                rig.spin_until(lambda n=goals: listed and listed[-1] == n, 1.5, f"{goals} listed")
            waited = time.monotonic() + listed_s + 0.5
            rig.spin_until(lambda: time.monotonic() > waited, listed_s + 2.0, "their end")
            rig.result(rig.send(goal), 10.0)
            rig.spin_until(lambda: listed[-1] == 1, 1.5, "only the new goal to be listed")
        finally:
            rig.close()


@pytest.mark.parametrize("busy", ["queued", "loading", "stepping"])
def test_a_goal_that_was_stopped_never_moves_after_the_reset(
    busy: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A stop and its reset both land while the goal waits to start, loads, or steps.

    Queued: accepted, but the executor is too busy to start it before both.

    The guards only read whether a stop is in effect now, so the goal went on after the
    reset and commanded the robot although nobody had asked for motion since the stop.
    """
    import threading

    from openral_core.schemas import Action, ControlMode
    from openral_msgs.action import ExecuteRskill
    from openral_rskill.base import rSkillBase
    from std_srvs.srv import Trigger

    started, release = threading.Event(), threading.Event()

    def _hold(at: str) -> None:
        if busy == at and not started.is_set():
            started.set()
            release.wait(timeout=10.0)

    class _SlowSkill(rSkillBase):
        """Slow to load or slow in its first step, then moves on every step."""

        def __init__(self) -> None:
            super().__init__(
                name="openral/test-slow-skill",
                version="0.1.0",
                role="s1",
                embodiment_tags=["so100_follower"],
            )

        def _configure_impl(self) -> None:
            _hold("loading")

        def _activate_impl(self) -> None:
            pass

        def _deactivate_impl(self) -> None:
            pass

        def _shutdown_impl(self) -> None:
            pass

        def _step_impl(self, _world_state: Any) -> Action:
            _hold("stepping")
            return Action(
                control_mode=ControlMode.JOINT_POSITION,
                horizon=1,
                joint_targets=[[0.1, 0.2, 0.3, 0.4, 0.5, 0.6]],
            )

    def _resolver(*_a: Any, **_k: Any) -> Any:
        skill = _SlowSkill()
        skill.configure()
        skill.activate()
        return skill

    goal = ExecuteRskill.Goal()
    goal.rskill_id = "openral/test-slow-skill"
    goal.prompt = "go"
    goal.deadline_s = 3.0
    waiting: list[Any] = []
    if busy == "queued":
        from rclpy.action.server import ServerGoalHandle

        start = ServerGoalHandle.execute

        def _start_later(handle: Any, callback: Any = None) -> None:
            if started.is_set():
                start(handle, callback)
            else:
                waiting.append(lambda: start(handle, callback))
                started.set()

        monkeypatch.setattr(ServerGoalHandle, "execute", _start_later)

    with _compose_harness(resolver=_resolver) as (executor, runtime, _s, observed):
        rig = _EstopRig(executor, runtime)
        runner = runtime.skill_runner_node
        try:
            handle = rig.send(goal)
            assert handle.accepted
            rig.spin_until(started.is_set, 10.0, "the skill to be busy")
            rig.estop()
            rig.spin_until(lambda: runner._estop_latched, 3.0, "the runner's latch")
            reset = rig.helper.create_client(Trigger, "/openral/estop_reset")
            assert reset.wait_for_service(timeout_sec=5.0)
            _spin_for(executor, 0.6)  # the safety node's reset cooldown
            reset.call_async(Trigger.Request())
            rig.spin_until(
                lambda: not (runner._estop_latched or runner._safety_status.latched),
                3.0,
                "the reset",
            )
            release.set()
            for start_now in waiting:
                start_now()
            result = rig.result(handle, 10.0)
            assert not observed["candidate"], "the stopped goal commanded the robot"
            again = rig.send(goal)  # a new goal, after the reset, is a new word
            assert again.accepted
            rig.spin_until(lambda: bool(observed["candidate"]), 5.0, "the new goal to move")
            rig.result(again, 10.0)
        finally:
            release.set()
            rig.close()

    assert not result.success
    assert result.failure_kind == ExecuteRskill.Result.FAILURE_SAFETY_ESTOP, result.failure_reason
    said = {"queued": "e-stop latched before the skill loaded"}
    assert said.get(busy, "stopped while this goal was running") in result.failure_reason


@pytest.mark.parametrize("heard", ["the release", "nothing"])
def test_a_goal_ends_for_a_stop_and_reset_the_runner_never_heard(heard: str) -> None:
    """The runner is cut off while the robot is stopped and reset; the goal must not go on.

    The skill is busy in a long step meanwhile, so no dropped action ends the goal.

    Only the kernel's stop count tells it afterwards, on the release or the next status. It
    must not latch for it either: the kernel is not latched, so no release would free it.
    """
    import threading

    from openral_core.schemas import Action, ControlMode
    from openral_msgs.action import ExecuteRskill
    from openral_msgs.msg import EstopCleared, SafetyStatus
    from openral_rskill.base import rSkillBase
    from rclpy.qos import QoSDurabilityPolicy, QoSProfile, QoSReliabilityPolicy
    from std_msgs.msg import Empty
    from std_srvs.srv import Trigger

    busy, go_on = threading.Event(), threading.Event()

    class _EndlessSkill(rSkillBase):
        def __init__(self) -> None:
            super().__init__(
                name="openral/test-endless-skill",
                version="0.1.0",
                role="s1",
                embodiment_tags=["so100_follower"],
            )

        def _configure_impl(self) -> None:
            pass

        def _activate_impl(self) -> None:
            pass

        def _deactivate_impl(self) -> None:
            pass

        def _shutdown_impl(self) -> None:
            pass

        def _step_impl(self, _world_state: Any) -> Action:
            busy.set()
            go_on.wait(timeout=10.0)
            return Action(
                control_mode=ControlMode.JOINT_POSITION,
                horizon=1,
                joint_targets=[[0.1, 0.2, 0.3, 0.4, 0.5, 0.6]],
            )

    def _resolver(*_a: Any, **_k: Any) -> Any:
        skill = _EndlessSkill()
        skill.configure()
        skill.activate()
        return skill

    goal = ExecuteRskill.Goal()
    goal.rskill_id = "openral/test-endless-skill"
    goal.prompt = "go"
    goal.deadline_s = 20.0
    reliable = QoSProfile(reliability=QoSReliabilityPolicy.RELIABLE, depth=10)
    latest = QoSProfile(
        reliability=QoSReliabilityPolicy.RELIABLE,
        durability=QoSDurabilityPolicy.TRANSIENT_LOCAL,
        depth=1,
    )
    with _compose_harness(resolver=_resolver) as (executor, runtime, safety, observed):
        rig = _EstopRig(executor, runtime)
        runner = runtime.skill_runner_node
        try:
            handle = rig.send(goal)
            assert handle.accepted
            rig.spin_until(busy.is_set, 5.0, "the skill to be busy")
            rig.spin_until(lambda: runner._safety_status is not None, 3.0, "the first status")
            assert runner._stop_gate.floor > 0, "the kernel's count before the stop"

            # The cut: a subscription that is gone hears nothing, and no copy waits for it.
            runner.destroy_subscription(runner._estop_sub)
            runner.destroy_subscription(runner._safety_status_sub)
            if heard == "nothing":
                runner.destroy_subscription(runner._estop_reset_sub)
            rig.estop()
            rig.spin_until(lambda: safety._status_latched, 3.0, "the safety node's latch")
            reset = rig.helper.create_client(Trigger, "/openral/estop_reset")
            assert reset.wait_for_service(timeout_sec=5.0)
            _spin_for(executor, 0.6)  # the safety node's reset cooldown
            reset.call_async(Trigger.Request())
            rig.spin_until(lambda: not safety._status_latched, 3.0, "the reset")
            assert not runner._estop_latched, "the runner heard the stop"
            _spin_for(executor, 0.3)
            if heard == "nothing":  # connected again after the release
                runner._estop_reset_sub = runner.create_subscription(
                    EstopCleared, "/openral/estop_cleared", runner._on_estop_cleared, reliable
                )
            runner._safety_status_sub = runner.create_subscription(
                SafetyStatus, "/openral/safety_status", runner._on_safety_status, latest
            )
            runner._estop_sub = runner.create_subscription(
                Empty, "/openral/estop", runner._on_estop, reliable
            )
            _spin_for(executor, 0.3)  # the kernel's standing status
            go_on.set()
            result = rig.result(handle, 5.0)
            assert not observed["candidate"], "the stopped goal commanded the robot"
            assert not runner._estop_latched, "nothing would release this latch"
            again = rig.send(goal)  # a new goal, after the reset, is a new word
            assert again.accepted
            rig.spin_until(lambda: bool(observed["candidate"]), 5.0, "the new goal to move")
            again.cancel_goal_async()
            rig.result(again, 10.0)
        finally:
            go_on.set()
            rig.close()

    assert not result.success
    assert result.failure_kind == ExecuteRskill.Result.FAILURE_SAFETY_ESTOP, result.failure_reason
    assert "stopped while this goal was running" in result.failure_reason


@pytest.mark.parametrize("over", [True, False], ids=["the next goal's", "its own"])
def test_a_missed_stop_withdraws_only_the_declarations_of_the_goal_it_ends(over: bool) -> None:
    """CodeRabbit on #926: the runner notes the stop, and before it withdraws the declarations
    that goal can be over and the next one, accepted after the stop, have armed its own."""
    import threading

    from openral_core import GraspDeclaration, PlaceDeclaration

    with _compose_harness() as (_executor, runtime, _safety, _seen):
        node = runtime.skill_runner_node
        links = list(node._description.hand_links())

        def arm(goal: str) -> None:
            armed: Any = {"target_id": goal, "timeout_s": 60.0, "stamp_ns": time.time_ns()}
            node._publish_place_declaration(PlaceDeclaration(**armed))
            node._publish_grasp_declaration(GraspDeclaration(contact_links=links, **armed))

        epoch = node._stop_gate.floor + 100
        node._stop_gate.note_status(latched=False, stop_epoch=epoch)
        node._goal_stops_known = known = node._stops_latched
        arm("zone:first")
        missed = threading.Thread(target=node._end_goal_for_missed_stop, args=(epoch + 1,))
        with node._declaration_lock:  # holds it up between the two
            missed.start()
            until = time.monotonic() + 5.0
            while node._stops_latched == known and time.monotonic() < until:
                time.sleep(0.005)
            assert node._stops_latched == known + 1
            if over:
                node._goal_stops_known = None
                node._retract_place_declaration()
                node._retract_grasp_declaration()
                node._goal_stops_known = node._stops_latched
                arm("zone:next")
        missed.join(5.0)
        assert not missed.is_alive()
        in_force = [node._active_place_declaration, node._active_grasp_declaration]
        assert [d and d.target_id for d in in_force] == (["zone:next"] * 2 if over else [None] * 2)
        node._retract_place_declaration()
        node._retract_grasp_declaration()
        node._goal_stops_known = None


def _lapsing_grasp(runner: Any) -> Any:
    """A grasp declaration of the running goal, within its expiry margin already."""
    from openral_core import GraspDeclaration

    return GraspDeclaration(
        target_id="cell:box",
        contact_links=["panda_leftfinger"],
        stamp_ns=runner.get_clock().now().nanoseconds,
        timeout_s=0.1,
    )


@pytest.mark.parametrize("ends", ["estop", "cancel", "grasp"])
def test_a_stop_does_not_wait_for_a_moveit_plan(ends: str) -> None:
    """The runner's own MoveIt move (to a starting pose, or home) blocks while MoveIt plans.

    A stop, a cancel or the end of the grasp allowance in that time ends the move at once.
    Before, it was read only when the plan came back or its deadline passed. The plan itself is
    left to run out: a cancel crashes MoveIt's move_group. The real
    ``_run_approach_skill`` against a held ``/move_action``.
    """
    pytest.importorskip("moveit_msgs")
    import threading
    from types import SimpleNamespace

    import rclpy
    from openral_core import RSkillManifest
    from openral_core.exceptions import ROSEStopRequested
    from openral_rskill.ros_action_rskill import ROSActionRskill

    from tests.integration.fakes.action_servers import held_move_group_server

    manifest = RSkillManifest.from_yaml(str(_REPO / "rskills" / "rskill-moveit" / "rskill.yaml"))
    outcomes: list[str] = []
    ended: list[Any] = []
    with _compose_harness(resolver=_nav2_skill_resolver()) as (executor, runtime, _s, observed):
        runner = runtime.skill_runner_node
        side = rclpy.create_node("openral_test_move_group")
        server = held_move_group_server(side, outcomes)
        executor.add_node(side)
        rig = _EstopRig(executor, runtime)
        goal = SimpleNamespace(is_cancel_requested=False, goal_id=SimpleNamespace(uuid=[7] * 16))

        def _approach() -> None:
            skill = ROSActionRskill(
                manifest=manifest,
                ros_node=runner,
                robot_description=None,
                prompt="",
                prompt_metadata_json="",
            )
            try:
                skill.configure()
                skill.activate()
                ended.append(runner._run_approach_skill(skill, goal))
            except Exception as exc:
                ended.append(exc)
            finally:
                skill.shutdown()

        thread = threading.Thread(target=_approach, daemon=True)
        thread.start()
        try:
            rig.spin_until(lambda: bool(outcomes) or bool(ended), 10.0, "MoveIt to be planning")
            assert outcomes == ["executing"], ended
            if ends == "estop":
                rig.estop()
            elif ends == "cancel":
                goal.is_cancel_requested = True
            else:
                runner._active_grasp_declaration = _lapsing_grasp(runner)
            rig.spin_until(lambda: bool(ended), 3.0, "the approach to end")
        finally:
            runner._active_grasp_declaration = None
            server.release()
            rig.spin_until(lambda: not thread.is_alive(), 20.0, "the approach's thread")
            rig.close()
            server.destroy()
            executor.remove_node(side)
            side.destroy_node()

    assert "canceled" not in outcomes
    assert not observed["candidate"], "a stopped plan commanded the robot"
    if ends == "estop":
        assert isinstance(ended[0], ROSEStopRequested), ended
    elif ends == "cancel":
        assert ended == [False]
    else:
        assert "grasp declaration is about to lapse" in str(ended[0])


@pytest.mark.parametrize(
    ("ends", "plan", "move"),
    [
        *itertools.product(
            ["estop", "cancel", "grasp"], ["found", "failed"], ["runner's own", "goal"]
        ),
        ("backing out", "found", "goal"),
        ("old status", "failed", "runner's own"),
        ("old status", "found", "runner's own"),
        ("old status", "failed", "goal"),
    ],
)
def test_no_waypoint_goes_out_when_the_goal_ended_with_the_plan(
    monkeypatch: pytest.MonkeyPatch,
    capfd: pytest.CaptureFixture[str],
    ends: str,
    plan: str,
    move: str,
) -> None:
    """A goal that ends just as its plan comes back sends no waypoint of that plan.

    The checks ran before the step that plans, which takes up to 15 s, and not after it. Nor is
    a plan that failed then the reason the goal ended: the reasoner would plan around a pose that
    nothing blocks. The runner's own move and a goal of the reasoner; the step returns once the
    goal has ended. A kernel status that is merely old is no stop: the failed plan stays the reason.
    """
    import threading
    from types import SimpleNamespace

    from openral_core import Action, ControlMode, RSkillManifest
    from openral_core.exceptions import ROSEStopRequested, ROSRuntimeError
    from openral_msgs.action import ExecuteRskill
    from openral_rskill.ros_action_rskill import ROSActionRskill

    manifest = RSkillManifest.from_yaml(
        str(_REPO / "rskills" / "rskill-moveit" / "rskill.yaml")
    ).model_copy(update={"embodiment_tags": ["so100_follower"]})
    planned, may_return = threading.Event(), threading.Event()

    class _Planned(ROSActionRskill):
        def _configure_impl(self) -> None:
            """No move_group here: the step is the seam that blocks."""

        def step(self, world_state: Any) -> Any:  # type: ignore[misc]  # reason: the seam that blocks
            planned.set()
            assert may_return.wait(10.0)
            if ends == "old status" and move != "goal":
                assert self.stop_check is not None
                assert self.stop_check() is None, "nothing moves while MoveIt plans"
            if plan == "failed":
                raise ROSRuntimeError("wrapped server returned status=STATUS_ABORTED")
            n_dof = len(runner._description.joints)
            return Action(
                control_mode=ControlMode.JOINT_POSITION,
                horizon=1,
                joint_targets=[[0.0] * n_dof],
            )

    def _resolver(*, ros_node: Any = None, **_k: Any) -> Any:
        skill = _Planned(
            manifest=manifest,
            ros_node=ros_node,
            robot_description=None,
            prompt="",
            prompt_metadata_json="",
        )
        skill.configure()
        skill.activate()
        return skill

    ended: list[Any] = []
    with _compose_harness(resolver=_resolver) as (executor, runtime, _s, observed):
        runner = runtime.skill_runner_node
        rig = _EstopRig(executor, runtime)
        own = SimpleNamespace(is_cancel_requested=False, goal_id=SimpleNamespace(uuid=[7] * 16))

        def _approach() -> None:
            try:
                ended.append(runner._run_approach_skill(_resolver(ros_node=runner), own))
            except Exception as exc:
                ended.append(exc)

        thread = threading.Thread(target=_approach, daemon=True)
        try:
            if move == "goal":
                goal = _nav2_goal(30.0)
                goal.rskill_id, goal.goal_params_json = "OpenRAL/rskill-moveit", ""
                handle = rig.send(goal)
                assert handle.accepted
                handle.get_result_async().add_done_callback(
                    lambda future: ended.append(future.result().result)
                )
            else:
                thread.start()
            rig.spin_until(planned.is_set, 10.0, "the planning step")
            if ends == "estop":
                rig.estop()
                rig.spin_until(
                    lambda: runner._safety_abort_reason() is not None, 5.0, "the stop to latch"
                )
            elif ends == "cancel":
                own.is_cancel_requested = True
                if move == "goal":
                    cancel = handle.cancel_goal_async()
                    rig.spin_until(cancel.done, 5.0, "the cancel")
            elif ends == "old status":
                monkeypatch.setattr(runner, "_safety_abort_reason", lambda: "status is old")
            else:
                runner._active_grasp_declaration = _lapsing_grasp(runner)
            if ends == "backing out":  # the cube is placed: the retreat has its own window
                now_ns = runner.get_clock().now().nanoseconds
                runner._retreat_started_ns, runner._retreat_by_ns = now_ns, now_ns + 10**9
            may_return.set()
            rig.spin_until(lambda: bool(ended) or bool(observed["candidate"]), 5.0, "an end")
            if ends == "backing out":
                assert observed["candidate"], "a placed goal is past its grasp allowance"
                return
        finally:
            own.is_cancel_requested = True
            may_return.set()
            rig.spin_until(lambda: not thread.is_alive(), 10.0, "the approach's thread")
            runner._active_grasp_declaration = None
            rig.close()

    assert not observed["candidate"], "a waypoint went out after the goal had ended"
    if plan == "failed" and ends in ("cancel", "grasp"):
        assert "STATUS_ABORTED" in capfd.readouterr().err, "the plan's own failure is lost"
    if move == "goal":
        kinds = {
            "estop": ExecuteRskill.Result.FAILURE_SAFETY_ESTOP,
            "cancel": ExecuteRskill.Result.FAILURE_CANCELLED,
            "grasp": ExecuteRskill.Result.FAILURE_DEADLINE_MISSED,
            "old status": ExecuteRskill.Result.FAILURE_RUNTIME_ERROR,
        }
        assert not ended[0].success
        assert ended[0].failure_kind == kinds[ends], ended[0].failure_reason
        assert ends != "grasp" or "grasp declaration" in ended[0].failure_reason
        return
    assert runner._approach_actions_sent == 0
    if ends == "cancel":
        assert ended == [False]
    elif ends == "estop" or (ends, plan) == ("old status", "found"):
        assert isinstance(ended[0], ROSEStopRequested), ended
    elif ends == "old status":
        assert "STATUS_ABORTED" in str(ended[0])
    else:
        assert isinstance(ended[0], ROSRuntimeError), ended
        assert "grasp declaration is about to lapse" in str(ended[0])


def test_a_policys_own_failure_stays_the_reason_as_its_grasp_allowance_ends() -> None:
    """Only a MoveIt plan that fails then is reported as the end of the allowance."""
    from openral_core.exceptions import ROSPerceptionStale
    from openral_msgs.action import ExecuteRskill
    from openral_rskill import rSkillBase

    class _Stale(rSkillBase):
        def _configure_impl(self) -> None: ...
        def _activate_impl(self) -> None: ...
        def _deactivate_impl(self) -> None: ...
        def _shutdown_impl(self) -> None: ...

        def _step_impl(self, _world_state: Any) -> Any:
            runner._active_grasp_declaration = _lapsing_grasp(runner)
            raise ROSPerceptionStale("the wrist camera is 3 s old")

    def _resolver(**_k: Any) -> Any:
        skill = _Stale(
            name="openral/test-stale", version="0.1.0", role="s1",
            embodiment_tags=["so100_follower"],
        )  # fmt: skip
        skill.configure()
        skill.activate()
        return skill

    with _compose_harness(resolver=_resolver) as (executor, runtime, _s, observed):
        runner = runtime.skill_runner_node
        rig = _EstopRig(executor, runtime)
        goal = ExecuteRskill.Goal(rskill_id="openral/test-stale", prompt="go", deadline_s=30.0)
        try:
            result = rig.result(rig.send(goal), 10.0)
        finally:
            runner._active_grasp_declaration = None
            rig.close()

    assert not observed["candidate"]
    assert "the wrist camera is 3 s old" in result.failure_reason
    assert result.failure_kind != ExecuteRskill.Result.FAILURE_DEADLINE_MISSED


@pytest.mark.parametrize("move", ["runner's own", "goal"])
def test_a_plan_after_an_abandoned_one_starts_from_the_state_of_then(
    monkeypatch: pytest.MonkeyPatch, move: str
) -> None:
    """It waits for MoveIt to end the abandoned plan, up to 15 s: the arm may have sagged.

    A goal does not pay for that wait: here it is longer than the goal's deadline. Its
    deadman window is the first-chunk window, and no announcement moves the end of that.
    """
    from types import SimpleNamespace

    from openral_core import RSkillManifest
    from openral_core.exceptions import ROSRskillGoalSatisfied
    from openral_rskill import ros_action_rskill as mod

    manifest = RSkillManifest.from_yaml(
        str(_REPO / "rskills" / "rskill-moveit" / "rskill.yaml")
    ).model_copy(update={"embodiment_tags": ["so100_follower"]})
    seen: list[str] = []
    ends_at: list[float] = []

    class _Plans(mod.ROSActionRskill):
        def _configure_impl(self) -> None:
            """No move_group here: only the order counts."""

        def step(self, world_state: Any) -> Any:  # type: ignore[misc]  # reason: only the order counts
            seen.append("plan")
            raise ROSRskillGoalSatisfied("done")

    def done() -> bool:
        ends_at[:] = ends_at or [time.monotonic() + 1.2]
        if time.monotonic() < ends_at[0]:
            seen.append("abandoned plan runs")
            return False
        return True

    def plans(*, ros_node: Any = None, **_k: Any) -> Any:
        skill = _Plans(
            manifest=manifest,
            ros_node=ros_node,
            robot_description=None,
            prompt="",
            prompt_metadata_json="",
        )
        skill.configure()
        skill.activate()
        return skill

    with _compose_harness(resolver=plans) as (executor, runtime, _s, _observed):
        runner = runtime.skill_runner_node
        snapshot, announce = runner._aggregator.snapshot, runner._result_only_pub.publish
        announced: list[Any] = []

        def state() -> Any:
            seen.append("state")
            return snapshot()

        def heard(msg: Any) -> None:
            if any(msg.goal_uuid):  # a runner that is cleaned up says that it has no goal
                announced.append(msg)
            announce(msg)

        monkeypatch.setattr(runner._aggregator, "snapshot", state)
        monkeypatch.setattr(runner._result_only_pub, "publish", heard)
        until_s = time.monotonic() + 30.0
        plan = mod._AbandonedPlan(runner, object(), SimpleNamespace(done=done), until_s)
        monkeypatch.setattr(mod, "_ABANDONED_PLANS", [plan])
        if move == "goal":
            goal = _nav2_goal(1.0)
            goal.rskill_id, goal.goal_params_json = "OpenRAL/rskill-moveit", ""
            rig = _EstopRig(executor, runtime)
            try:
                result = rig.result(rig.send(goal), 10.0)
            finally:
                rig.close()
            assert result.success, result.failure_reason
        else:
            uuid = SimpleNamespace(uuid=[7] * 16)
            handle = SimpleNamespace(is_cancel_requested=False, goal_id=uuid)
            assert runner._run_approach_skill(plans(ros_node=runner), handle) is True
    after = seen[len(seen) - seen[::-1].index("abandoned plan runs") :]
    assert after[0] == "state" and "plan" in after, after
    if move == "goal":
        assert announced == []
        return
    assert [m.ends_at_next_chunk for m in announced] == [True]
    # The wait is no reason to brake later.
    assert announced[0].wall_bound_s == mod._WAIT_FOR_SERVER_TIMEOUT_S + 10.0


def test_a_wait_before_the_starting_pose_makes_no_grasp_allowance_longer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The grasp declaration is extended after the starting pose, from that moment on.

    A wait for an abandoned plan before that move is taken out again: a 1 s budget gives 11 s,
    not 11 s and the wait. The move's own plan keeps its old limit while the declaration is armed.
    """
    from types import SimpleNamespace

    from openral_core import GraspDeclaration, RSkillManifest
    from openral_core.exceptions import ROSRskillGoalSatisfied
    from openral_msgs.msg import ObjectQuery
    from openral_rskill import ros_action_rskill as mod

    manifest = RSkillManifest.from_yaml(
        str(_REPO / "rskills" / "rskill-moveit" / "rskill.yaml")
    ).model_copy(update={"embodiment_tags": ["so100_follower"]})
    waited_s = 6.0  # past half the 10 s margin, or nothing is extended
    ends_at: list[float] = []
    plan_limits: list[tuple[float, float]] = []

    class _Plans(mod.ROSActionRskill):
        def _configure_impl(self) -> None:
            self._goal_dict = {"request": {"allowed_planning_time": 5.0}}

        def step(self, world_state: Any) -> Any:  # type: ignore[misc]  # reason: no move_group here
            plan_limits.append((self._result_wait_s(), self._result_deadline_s))
            raise ROSRskillGoalSatisfied("there")

    def resolve(*, rskill_id: str = "", ros_node: Any = None, **_k: Any) -> Any:
        if "approach" not in rskill_id:
            return _make_starting_pose_skill()
        skill = _Plans(
            manifest=manifest,
            ros_node=ros_node,
            robot_description=None,
            prompt="",
            prompt_metadata_json="",
        )
        skill.configure()
        skill.activate()
        return skill

    def done() -> bool:
        ends_at[:] = ends_at or [time.monotonic() + waited_s]
        return time.monotonic() >= ends_at[0]

    with _compose_harness(
        resolver=resolve, runner_parameters={"approach_skill_id": "openral/test-approach"}
    ) as (executor, runtime, _s, _observed):
        runner = runtime.skill_runner_node
        # No move_group moved the arm: its arrival and the gripper ramp are not what is tested.
        monkeypatch.setattr(runner, "_wait_for_starting_pose", lambda *_a, **_k: True)
        monkeypatch.setattr(runner, "_interpolate_starting_pose", lambda *_a, **_k: None)
        allowed: list[float] = []
        publish = runner._publish_grasp_declaration

        def heard(declaration: Any) -> bool:
            if declaration.active:
                allowed.append(declaration.timeout_s)
            return bool(publish(declaration))

        monkeypatch.setattr(runner, "_publish_grasp_declaration", heard)
        plan = mod._AbandonedPlan(
            runner, object(), SimpleNamespace(done=done), time.monotonic() + 60.0
        )
        monkeypatch.setattr(mod, "_ABANDONED_PLANS", [plan])
        goal = _nav2_goal(1.0)
        goal.rskill_id, goal.goal_params_json = "openral/test-constant-skill", ""
        goal.grasp_declaration_valid = True
        GraspDeclaration(
            target_id="obj:box",
            contact_links=["gripper"],
            stamp_ns=runner.get_clock().now().nanoseconds,
            timeout_s=10.0,
        ).fill_idl(goal.grasp_declaration, query_factory=ObjectQuery)
        rig = _EstopRig(executor, runtime)
        try:
            rig.result(rig.send(goal), 25.0)
        finally:
            rig.close()
    assert ends_at and time.monotonic() >= ends_at[0], "the move waited for the abandoned plan"
    assert allowed == [pytest.approx(11.0)]
    assert plan_limits == [(10.0, 10.0)]


def test_a_nav2_goal_longer_than_the_first_chunk_window_is_not_braked() -> None:
    """The runner announces a result-only goal; the deadman bounds it by that, not 0.8 s.

    Real runner + real ``DeadmanWatchdogNode`` gated on the runner's goal status, with a
    0.8 s first-chunk window and a Nav2 goal that drives for 2.5 s. Before ADR-0127
    Decision 5 the watchdog e-stopped it at 0.8 s (it publishes no chunks).
    """
    pytest.importorskip("nav2_msgs")
    import rclpy
    from openral_msgs.msg import ResultOnlyGoal
    from openral_safety_watchdog.deadman_watchdog_node import DeadmanWatchdogNode
    from rclpy.lifecycle import TransitionCallbackReturn
    from rclpy.parameter import Parameter
    from rclpy.qos import QoSDurabilityPolicy, QoSProfile, QoSReliabilityPolicy
    from std_msgs.msg import Empty

    from tests.integration.fakes.action_servers import held_navigate_to_pose_server

    outcomes: list[str] = []
    estops: list[Any] = []
    announced: list[Any] = []
    with _compose_harness(resolver=_nav2_skill_resolver()) as (executor, runtime, _s, _o):
        watchdog = DeadmanWatchdogNode(node_name="openral_test_deadman_nav2")
        watchdog.set_parameters(
            [
                Parameter("arm_status_topic", value="/openral/execute_rskill/_action/status"),
                Parameter("first_chunk_deadline_s", value=0.8),
                Parameter("result_only_grace_s", value=1.0),
                Parameter("check_period_s", value=0.02),
            ]
        )
        nav2_side = rclpy.create_node("openral_test_nav2_long")
        server = held_navigate_to_pose_server(nav2_side, outcomes, hold_s=2.5)
        nav2_side.create_subscription(Empty, "/openral/estop", estops.append, 10)
        nav2_side.create_subscription(
            ResultOnlyGoal,
            "/openral/result_only_goal",
            announced.append,
            QoSProfile(
                reliability=QoSReliabilityPolicy.RELIABLE,
                durability=QoSDurabilityPolicy.TRANSIENT_LOCAL,
                depth=1,
            ),
        )
        executor.add_node(nav2_side)
        executor.add_node(watchdog)
        assert watchdog.trigger_configure() == TransitionCallbackReturn.SUCCESS
        assert watchdog.trigger_activate() == TransitionCallbackReturn.SUCCESS
        rig = _EstopRig(executor, runtime)
        try:
            handle = rig.send(_nav2_goal(10.0))
            assert handle.accepted
            result = rig.result(handle, 10.0)
        finally:
            server.release()
            rig.close()
            executor.remove_node(watchdog)
            watchdog.destroy_node()
            server.destroy()
            executor.remove_node(nav2_side)
            nav2_side.destroy_node()

    assert estops == [], "the deadman braked a Nav2 goal that was still driving"
    assert result.success, result.failure_reason
    assert outcomes == ["executing", "succeeded"]
    # Repeated unchanged while the runner waits, every 0.5 s, for the deadman's silence limit.
    assert 4 <= len(announced) <= 8
    assert all(msg == announced[0] for msg in announced)
    assert bytes(announced[0].goal_uuid) == bytes(handle.goal_id.uuid)
    assert announced[0].wall_bound_s == pytest.approx(10.0)


# ── Issue #635: the task outcome of a run ───────────────────────────────────

_CUBE_PROMPT = "Pick up the cube and place it at the marked location"


def _scene_success_conditions() -> Any:
    """The ``{prompt: SuccessCondition}`` the metal pick-place scene declares."""
    from openral_core import SimScene

    scene = SimScene.from_yaml(str(_REPO / "scenes" / "sim" / "makermods_metal_pick_place.yaml"))
    assert _CUBE_PROMPT in scene.success_conditions
    return scene.success_conditions


def _tracked_cube_msg(xyz: tuple[float, float, float], frame: str) -> Any:
    """A real ``openral_msgs/TrackedObjectSet``: one confirmed cube centred at ``xyz``, now."""
    from openral_core import (
        FitKind,
        ObjectRole,
        PlaceRegion,
        Pose6D,
        TrackedObject,
        TrackedObjectSet,
        TrackStatus,
    )
    from openral_msgs import msg as msgs

    stamp = time.time_ns()
    track = TrackedObject(
        object_id="trk:1",
        epoch=0,
        label="cube",
        role=ObjectRole.TARGET,
        declaration_key="obj:cube@0",
        status=TrackStatus.CONFIRMED,
        box=PlaceRegion(
            frame_id=frame,
            pose=Pose6D(xyz=xyz, quat_xyzw=(0.0, 0.0, 0.0, 1.0), frame_id=frame),
            half_extents=(0.0125, 0.0125, 0.0125),
        ),
        fit_kind=FitKind.SILHOUETTE_CONE,
        support_z=0.003,
        support_ref="map",
        floor_z=0.03,
        visible_cells=4,
        occupied_cells=4,
        last_fit_stamp_ns=stamp,
        last_confirmed_stamp_ns=stamp,
    )
    out = msgs.TrackedObjectSet()
    TrackedObjectSet(frame_id=frame, stamp_ns=stamp, revision=stamp, objects=[track]).fill_idl(
        out, object_factory=msgs.TrackedObject, primitive_factory=msgs.AttachedCollisionPrimitive
    )
    return out


def _judged_run(
    *,
    deadline_s: float,
    on_goal: bool = False,
    on_scene: bool = False,
    cube_xyz: tuple[float, float, float] | None = None,
    prompt: str = _CUBE_PROMPT,
    label: str = "cube",
    complete_after_s: float | None = None,
    end_on_success: bool = True,
    scene_grades: tuple[tuple[float, dict[str, Any]], ...] = (),
) -> tuple[Any, float]:
    """Run the constant policy under a success condition; return (Result, seconds it ran).

    The scene fixture's condition rides the goal (``on_goal``, with ``label`` as its
    ``object_label``) or the runner's ``success_conditions_json`` (``on_scene``, keyed by
    the scene's prompt). ``cube_xyz`` is where a tracker peer on
    ``/openral/tracked_objects`` reports the cube, at 10 Hz from 0.3 s into the run,
    through the real World State node; ``None`` publishes no tracked-object set at all.
    ``complete_after_s`` calls ``/openral/rskill/complete`` (the completion check's service)
    that long into the run. ``scene_grades`` are ``(seconds, grade)`` the HAL node's
    ``/openral/sim/placement_grade`` publishes that long into the run; a negative time
    publishes it before the goal is sent (the reasoner set the active task first).
    """
    from openral_core import SuccessCondition
    from openral_msgs.action import ExecuteRskill
    from openral_msgs.msg import TrackedObjectSet
    from pydantic import TypeAdapter
    from rclpy.action import ActionClient
    from rclpy.qos import QoSDurabilityPolicy, QoSProfile, QoSReliabilityPolicy
    from std_msgs.msg import String
    from std_srvs.srv import Trigger

    declared = _scene_success_conditions()
    condition = declared[_CUBE_PROMPT]
    params = None
    if on_scene:
        raw = TypeAdapter(dict[str, SuccessCondition]).dump_json(declared).decode()
        params = {"success_conditions_json": raw}
    with _compose_harness(runner_parameters=params) as (executor, runtime, _safety, _observed):
        pub = runtime.world_state_node.create_publisher(
            TrackedObjectSet,
            "/openral/tracked_objects",
            QoSProfile(
                reliability=QoSReliabilityPolicy.RELIABLE,
                durability=QoSDurabilityPolicy.VOLATILE,
                depth=1,
            ),
        )
        grade_pub = runtime.world_state_node.create_publisher(
            String,
            "/openral/sim/placement_grade",
            QoSProfile(
                reliability=QoSReliabilityPolicy.RELIABLE,
                durability=QoSDurabilityPolicy.TRANSIENT_LOCAL,
                depth=1,
            ),
        )
        grades = sorted(scene_grades, key=lambda g: g[0])
        client = ActionClient(runtime.skill_runner_node, ExecuteRskill, "/openral/execute_rskill")
        _spin_for(executor, 0.3)
        assert client.wait_for_server(timeout_sec=2.0)
        while grades and grades[0][0] < 0.0:
            grade_pub.publish(String(data=json.dumps(grades.pop(0)[1])))
            _spin_for(executor, 0.2)
        goal = ExecuteRskill.Goal()
        goal.rskill_id = "openral/test-constant-skill"
        goal.prompt = prompt
        goal.deadline_s = deadline_s
        if on_goal:
            goal.success_condition_valid = True
            condition.fill_idl(goal.success_condition)
            # After the fill: an invalid label must reach the runner to be refused.
            goal.success_condition.object_label = label
            goal.success_condition.end_on_success = end_on_success
        send = client.send_goal_async(goal)
        t0 = time.monotonic()
        while not send.done() and time.monotonic() - t0 < 5.0:
            executor.spin_once(timeout_sec=0.02)
        handle = send.result()
        assert handle is not None and handle.accepted
        result_future = handle.get_result_async()
        next_pub = t0 + 0.3
        complete = runtime.world_state_node.create_client(Trigger, "/openral/rskill/complete")
        while not result_future.done() and time.monotonic() - t0 < deadline_s + 10.0:
            executor.spin_once(timeout_sec=0.02)
            if complete_after_s is not None and time.monotonic() - t0 >= complete_after_s:
                complete.call_async(Trigger.Request())
                complete_after_s = None
            while grades and time.monotonic() - t0 >= grades[0][0]:
                grade_pub.publish(String(data=json.dumps(grades.pop(0)[1])))
            if cube_xyz is not None and time.monotonic() >= next_pub:
                pub.publish(_tracked_cube_msg(cube_xyz, condition.region.frame_id))
                next_pub += 0.1
        assert result_future.done(), "result future timed out"
        return result_future.result().result, time.monotonic() - t0


def test_a_goal_whose_success_condition_settles_ends_early_as_succeeded(
    captured_spans: InMemorySpanExporter,
) -> None:
    """The cube rests over the marker: the run ends on the condition, not on its budget."""
    from openral_core import TaskOutcome, TaskVerdict
    from openral_msgs.action import ExecuteRskill

    marker = _scene_success_conditions()[_CUBE_PROMPT].region.pose.xyz
    result, ran_s = _judged_run(deadline_s=20.0, on_goal=True, cube_xyz=marker)

    assert result.success, result.failure_reason
    assert result.task_outcome == ExecuteRskill.Result.TASK_SUCCEEDED
    outcome = TaskOutcome.model_validate_json(result.task_outcome_json)
    assert (outcome.verdict, outcome.source) == (TaskVerdict.SUCCEEDED, "success_condition")
    assert outcome.object_ids == ("trk:1",) and (outcome.resting, outcome.required) == (1, 1)
    assert outcome.held_s >= 1.0  # the fixture's settle_s, on the tracker's own stamps
    assert 1.0 < ran_s < 10.0, f"ran {ran_s:.1f} s of a 20 s budget"
    execute = [s for s in captured_spans.get_finished_spans() if s.name == "rskill.execute"]
    assert execute and execute[-1].attributes is not None
    assert execute[-1].attributes["rskill.task_outcome"] == "succeeded"
    assert execute[-1].attributes["rskill.task_outcome.source"] == "success_condition"


def test_a_run_that_ends_on_its_budget_with_the_object_elsewhere_is_failed() -> None:
    """The scene's condition, the cube still at its start: a deadline miss AND a failed task."""
    from openral_core import TaskOutcome, TaskVerdict
    from openral_msgs.action import ExecuteRskill

    result, _ = _judged_run(deadline_s=1.5, on_scene=True, cube_xyz=(0.267, -0.069, 0.0155))

    assert not result.success
    assert result.failure_kind == ExecuteRskill.Result.FAILURE_DEADLINE_MISSED
    assert result.task_outcome == ExecuteRskill.Result.TASK_FAILED
    outcome = TaskOutcome.model_validate_json(result.task_outcome_json)
    assert outcome.verdict is TaskVerdict.FAILED and "trk:1 is outside it" in outcome.reason
    assert outcome.source == "success_condition" and outcome.object_ids == ("trk:1",)


def test_a_run_perception_cannot_judge_is_unknown_never_succeeded() -> None:
    """No tracked-object set arrives: the declared condition reads unknown, with the reason."""
    from openral_core import TaskOutcome, TaskVerdict
    from openral_msgs.action import ExecuteRskill

    result, _ = _judged_run(deadline_s=1.0, on_scene=True)

    assert not result.success
    assert result.task_outcome == ExecuteRskill.Result.TASK_UNKNOWN
    outcome = TaskOutcome.model_validate_json(result.task_outcome_json)
    assert outcome.verdict is TaskVerdict.UNKNOWN and outcome.source == "success_condition"
    assert "no tracked-object set" in outcome.reason


@pytest.mark.parametrize("on_scene", [False, True], ids=["none_declared", "another_prompt"])
def test_a_run_no_success_condition_names_is_unknown(on_scene: bool) -> None:
    """Nothing declared what success is for this goal: unknown, source ``none``.

    Also with the scene's conditions loaded and the cube tracked on the marker, when the
    goal's prompt is not one of theirs (a move, another task): it is neither judged by
    them nor ended early.
    """
    from openral_core import TaskOutcome, TaskVerdict
    from openral_msgs.action import ExecuteRskill

    result, ran_s = _judged_run(
        deadline_s=2.0, on_scene=on_scene, cube_xyz=(0.278, 0.076, 0.0155), prompt="go home"
    )

    assert not result.success and ran_s >= 2.0
    assert result.failure_kind == ExecuteRskill.Result.FAILURE_DEADLINE_MISSED
    assert result.task_outcome == ExecuteRskill.Result.TASK_UNKNOWN
    outcome = TaskOutcome.model_validate_json(result.task_outcome_json)
    assert (outcome.verdict, outcome.source) == (TaskVerdict.UNKNOWN, "none")


def _grade(
    name: str, score: float, prompt: str = _CUBE_PROMPT, *, require_released: bool = True
) -> dict[str, Any]:
    return {"prompt": prompt, "grade": name, "score": score, "require_released": require_released}


def test_a_success_grade_that_may_count_a_held_object_waits_for_the_release() -> None:
    """The rubric does not require release, so its success grade may count an object the
    gripper still holds in the target. Nothing shows the hand empty (no tracked set): the
    goal runs on to its budget, and its outcome is still the scene's success."""
    from openral_core import TaskOutcome, TaskVerdict

    result, ran_s = _judged_run(
        deadline_s=2.0, scene_grades=((0.2, _grade("complete", 1.0, require_released=False)),)
    )

    assert ran_s >= 2.0, "a success grade ended the goal before anything showed the release"
    outcome = TaskOutcome.model_validate_json(result.task_outcome_json)
    assert (outcome.verdict, outcome.source) == (TaskVerdict.SUCCEEDED, "scene")


def test_a_success_grade_ends_the_goal_once_the_tracker_shows_the_hand_empty() -> None:
    """The same grade, with the tracker reporting the cube resting (not BOUND): let go."""
    from openral_core import TaskOutcome, TaskVerdict

    marker = _scene_success_conditions()[_CUBE_PROMPT].region.pose.xyz
    result, ran_s = _judged_run(
        deadline_s=20.0,
        cube_xyz=marker,
        scene_grades=((0.2, _grade("complete", 1.0, require_released=False)),),
    )

    assert result.success, result.failure_reason
    assert ran_s < 10.0, f"ran {ran_s:.1f} s of a 20 s budget"
    outcome = TaskOutcome.model_validate_json(result.task_outcome_json)
    assert (outcome.verdict, outcome.source) == (TaskVerdict.SUCCEEDED, "scene")


def test_a_scene_grade_published_before_the_goal_decides_it() -> None:
    """The reasoner sets the active task before it sends the goal, so the HAL grades the
    prompt (here already ``complete``) before the runner accepts it; the goal still ends
    on that grade, as succeeded by the scene."""
    from openral_core import TaskOutcome, TaskVerdict

    result, ran_s = _judged_run(deadline_s=20.0, scene_grades=((-1.0, _grade("complete", 1.0)),))

    assert result.success, result.failure_reason
    outcome = TaskOutcome.model_validate_json(result.task_outcome_json)
    assert (outcome.verdict, outcome.source) == (TaskVerdict.SUCCEEDED, "scene")
    assert ran_s < 10.0, f"ran {ran_s:.1f} s of a 20 s budget"


def test_a_scene_success_grade_of_any_name_succeeds() -> None:
    """A scene names its success grade (``grades[0]``, the only one scoring 1.0) freely."""
    from openral_core import TaskOutcome, TaskVerdict

    result, _ = _judged_run(deadline_s=20.0, scene_grades=((0.5, _grade("placed", 1.0)),))

    assert result.success, result.failure_reason
    outcome = TaskOutcome.model_validate_json(result.task_outcome_json)
    assert (outcome.verdict, outcome.source) == (TaskVerdict.SUCCEEDED, "scene")


def test_a_partial_scene_grade_ends_the_goal_and_says_so() -> None:
    """The scene grades the placement ``partial``: the scene decides, and a grade above zero
    ends the goal as ``partial`` (the reasoner moves on) instead of running to its budget."""
    from openral_core import TaskOutcome, TaskVerdict
    from openral_msgs.action import ExecuteRskill

    marker = _scene_success_conditions()[_CUBE_PROMPT].region.pose.xyz
    result, ran_s = _judged_run(
        deadline_s=3.0,
        on_goal=True,
        cube_xyz=marker,
        scene_grades=((0.1, _grade("partial", 0.5)),),
    )

    assert ran_s < 3.0, "a partial grade must end the goal"
    outcome = TaskOutcome.model_validate_json(result.task_outcome_json)
    assert (outcome.verdict, outcome.source) == (TaskVerdict.PARTIAL, "scene")
    assert result.task_outcome == ExecuteRskill.Result.TASK_PARTIAL


def test_another_prompts_scene_grade_never_decides_the_goal() -> None:
    """A grade of a different prompt (a previous goal's, published late) is not this goal's."""
    from openral_core import TaskOutcome, TaskVerdict

    result, ran_s = _judged_run(
        deadline_s=1.5, scene_grades=((0.2, _grade("complete", 1.0, prompt="restock x")),)
    )

    assert ran_s >= 1.5
    outcome = TaskOutcome.model_validate_json(result.task_outcome_json)
    assert outcome.verdict is TaskVerdict.UNKNOWN and outcome.source == "none"


def test_a_goal_with_an_invalid_success_condition_is_refused() -> None:
    """A condition that does not validate refuses the goal; it is never dropped in silence."""
    from openral_msgs.action import ExecuteRskill

    result, _ = _judged_run(deadline_s=5.0, on_goal=True, label="")

    assert not result.success
    assert result.failure_kind == ExecuteRskill.Result.FAILURE_CONFIG_ERROR
    assert "success condition does not validate" in result.failure_reason
    assert result.task_outcome == ExecuteRskill.Result.TASK_UNKNOWN


def test_a_completion_check_decides_a_run_its_condition_could_not() -> None:
    """A checker ends the goal while perception has nothing to judge the condition on: the
    task succeeded by the checker's word, and the undecided condition is named."""
    from openral_core import TaskOutcome, TaskVerdict
    from openral_msgs.action import ExecuteRskill

    result, _ = _judged_run(deadline_s=20.0, on_scene=True, complete_after_s=1.0)

    assert result.success, result.failure_reason
    assert result.task_outcome == ExecuteRskill.Result.TASK_SUCCEEDED
    outcome = TaskOutcome.model_validate_json(result.task_outcome_json)
    assert (outcome.verdict, outcome.source) == (TaskVerdict.SUCCEEDED, "checker")
    assert "its success condition was undecided: no tracked-object set" in outcome.reason


def test_a_completion_check_does_not_overrule_a_condition_that_says_failed() -> None:
    """The checker ends the goal, the tracker sees the cube still at its start: the goal
    ended cleanly (``success``) and the task is reported failed, not succeeded."""
    from openral_core import TaskOutcome, TaskVerdict
    from openral_msgs.action import ExecuteRskill

    result, _ = _judged_run(
        deadline_s=20.0, on_scene=True, cube_xyz=(0.267, -0.069, 0.0155), complete_after_s=1.5
    )

    assert result.success, result.failure_reason
    assert result.task_outcome == ExecuteRskill.Result.TASK_FAILED
    outcome = TaskOutcome.model_validate_json(result.task_outcome_json)
    assert (outcome.verdict, outcome.source) == (TaskVerdict.FAILED, "success_condition")


def test_a_condition_that_only_labels_does_not_end_the_run() -> None:
    """Without ``end_on_success`` the settled condition is the Result's verdict, not its end:
    the run goes to its budget, and reads as a deadline miss with the task done."""
    from openral_core import TaskOutcome, TaskVerdict
    from openral_msgs.action import ExecuteRskill

    marker = _scene_success_conditions()[_CUBE_PROMPT].region.pose.xyz
    result, ran_s = _judged_run(deadline_s=3.0, on_goal=True, cube_xyz=marker, end_on_success=False)

    assert not result.success and ran_s >= 3.0
    assert result.failure_kind == ExecuteRskill.Result.FAILURE_DEADLINE_MISSED
    assert result.task_outcome == ExecuteRskill.Result.TASK_SUCCEEDED
    outcome = TaskOutcome.model_validate_json(result.task_outcome_json)
    assert (outcome.verdict, outcome.source) == (TaskVerdict.SUCCEEDED, "success_condition")


@pytest.mark.parametrize("armed", ["grasp", "place", "nothing"])
def test_the_move_home_with_a_contact_allowance_waits_for_no_abandoned_plan(
    monkeypatch: pytest.MonkeyPatch, armed: str
) -> None:
    """The allowance is withdrawn after that move: a wait or a longer plan would hold it longer."""
    from types import SimpleNamespace

    from openral_core import RSkillManifest
    from openral_core.exceptions import ROSRskillGoalSatisfied
    from openral_rskill import ros_action_rskill as mod

    manifest = RSkillManifest.from_yaml(
        str(_REPO / "rskills" / "rskill-moveit" / "rskill.yaml")
    ).model_copy(update={"embodiment_tags": ["so100_follower"]})
    ends_at = [0.0]
    planned: list[tuple[bool, bool]] = []

    class _Plans(mod.ROSActionRskill):
        def _configure_impl(self) -> None:
            """No move_group here: only the order counts."""

        def step(self, world_state: Any) -> Any:  # type: ignore[misc]  # reason: only the order counts
            planned.append((time.monotonic() >= ends_at[0], self.keep_result_deadline))
            raise ROSRskillGoalSatisfied("home")

    with _compose_harness() as (_executor, runtime, _s, _observed):
        runner = runtime.skill_runner_node
        home = _Plans(
            manifest=manifest,
            ros_node=runner,
            robot_description=None,
            prompt="",
            prompt_metadata_json="",
        )
        home.configure()
        home.activate()
        if armed != "nothing":
            # Fresh, for the 120 s that the move home gets.
            now_ns = runner.get_clock().now().nanoseconds
            declaration = SimpleNamespace(target_id="obj:box", stamp_ns=now_ns, timeout_s=120.0)
            monkeypatch.setattr(runner, f"_active_{armed}_declaration", declaration)
        ends_at[0] = time.monotonic() + 1.0
        ended = SimpleNamespace(done=lambda: time.monotonic() >= ends_at[0])
        plan = mod._AbandonedPlan(runner, object(), ended, time.monotonic() + 30.0)
        monkeypatch.setattr(mod, "_ABANDONED_PLANS", [plan])
        handle = SimpleNamespace(is_cancel_requested=False, goal_id=SimpleNamespace(uuid=[7] * 16))
        assert runner._run_approach_skill(home, handle, cancellable=False) is True
        monkeypatch.undo()  # the harness retracts what is really armed
    assert planned == [(True, False) if armed == "nothing" else (False, True)]
