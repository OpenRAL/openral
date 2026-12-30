#!/usr/bin/env python3
"""ROS 2 reasoner + supervisor graph — ``reasoner_node`` lifecycle wrapper.

Subscribes: ``/openral/world_state_slow`` (``WorldStateStamped``, 5 Hz),
``/openral/failure/{hal,sensor,rskill,safety,wam,critic}`` (``FailureTrigger``),
``/openral/perception/{motion,objects,ocr,scene_change}`` (``PromptStamped``),
``/openral/prompt`` (``PromptStamped``, operator).

Heartbeat tick at ``tick_hz`` (default 0.2 Hz). Out-of-band tick on a
``FailureTrigger`` with ``severity>=SEVERITY_FAIL`` (``>=SEVERITY_WARN`` on
``/openral/failure/safety``, Tier A) or a new ``/openral/prompt``, subject to
``ReasonerCore``'s 100 ms min-interval (reasoner+supervisor
design §4). Idle heartbeats short-circuit with ``suppressed_reason="heartbeat_idle"``.

Dispatches ``ReasonerToolCall``:

* ``ExecuteRskillTool`` → action goal on ``/openral/execute_rskill`` (F1
  ``rskill_runner_node``); ``FailureTrigger`` on ``/openral/failure/rskill``
  (``KIND_CONTROLLER`` on reject/abort/unavailable, ``KIND_TIMEOUT`` past
  ``deadline_s``).
* ``LifecycleTransitionTool`` → ``<node>/change_state``
  (``lifecycle_msgs/srv/ChangeState``); ``"shutdown"`` is deliberately absent
  from the palette (CLAUDE.md §6 Layer 6).
* ``ReloadGstPipelineTool`` → ``/openral/sensors/<sensor_id>/reload_pipeline``.
  **Deferred**: F6 sensor-package IDL not yet on disk; logs a warning and acks.
* ``EmitPromptTool`` → republish on the target ``PromptStamped`` topic.

Never publishes ``openral_msgs/ActionChunk`` (reasoner+supervisor design §4:
"Holds no authority over actuation").
"""

from __future__ import annotations

import contextlib
import dataclasses
import datetime
import json
import os
import pathlib
import signal
import sys
import threading
import time
from collections import Counter, deque
from collections.abc import Callable, Collection
from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING, Any, Literal
from uuid import uuid4

if TYPE_CHECKING:
    from openral_world_state import SpatialMemory

import rclpy
import structlog
from openral_core import (
    EMIT_PROMPT_TOPICS,
    EXECUTE_RSKILL_KINDS,
    POLICY_KINDS,
    ROS_WRAPPER_KINDS,
    SIM_EXECUTABLE_CONTROL_MODES,
    AbandonTaskTool,
    ClearHoldTool,
    ControllerEvidence,
    ControlMode,
    DecomposeMissionTool,
    EmitPromptTool,
    ExecuteRskillTool,
    LifecycleTransitionTool,
    LocateInViewTool,
    MemorySearchTool,
    MemoryWriteTool,
    NavGoal,
    ObjectQueryEvidence,
    ObjectsMetadata,
    QuerySceneTool,
    QueryTaskProgressTool,
    RecallObjectTool,
    ReloadGstPipelineTool,
    ResolvePlaceTool,
    RewardContract,
    RobotCapabilities,
    RobotDescription,
    RSkillManifest,
    SpatialNodeKind,
    TimeoutEvidence,
    WaitTool,
    allowed_rskills_from_env,
    assert_vla_reward_fits,
    commercial_deployment_from_env,
    control_modes_for_representation,
    detect_gpu_vram_gb,
    is_collective_target,
    repeated_nav_goal_names,
)
from openral_core.depth_extrinsic import MAX_PLANAR_ERR_M
from openral_core.exceptions import ROSConfigError, ROSGPUMemoryError, ROSReasonerInvalidPlan
from openral_core.schemas import BASE_MOTION_NOT_STATED
from openral_core.start_record import StartRecord
from openral_observability import log_lifecycle_errors
from openral_observability.failure_bus import drop_reason_label
from openral_reasoner.active_search import (
    SearchBudget,
    SearchProgress,
    object_query_matches_invocation,
    object_query_step,
    object_query_task_is_current,
)
from openral_reasoner.completion import (
    COMPLETION_QUESTION as _COMPLETION_QUESTION,
)
from openral_reasoner.completion import (
    image_msg_to_jpeg as _image_msg_to_jpeg,
)
from openral_reasoner.completion import (
    is_frame_fresh as _is_frame_fresh,
)
from openral_reasoner.completion import (
    is_reward_wake as _is_reward_wake,
)
from openral_reasoner.completion import (
    parse_yes_no as _parse_yes_no,
)
from openral_reasoner.completion import (
    resolve_band_edges as _resolve_band_edges,
)
from openral_reasoner.completion import (
    resolve_patience_s as _resolve_patience_s,
)
from openral_reasoner.context import (
    READMIT_RSKILLS_SERVICE,
    ContextRenderer,
    ExecutionEventRecord,
    FailureEventRecord,
    PerceptionEventRecord,
    PromptRecord,
    RewardStateRecord,
    SafetyStateRecord,
    reflect_on_failure,
    reflect_on_invalid_plan,
    reflect_on_retry_cap,
    reflect_on_reward_plateau,
    render_playbooks_block,
    render_robot_self_model,
    render_rskills_block,
    task_outcome_judged,
    task_outcome_judged_success,
    task_outcome_text,
)
from openral_reasoner.core import (
    LLM_ERROR_BACKOFF_S,
    QUIET_SUPPRESSIONS,
    PreparedTick,
    ReasonerCore,
    ReasonerTickResult,
)
from openral_reasoner.grounding import (
    gripper_hands,
    ground_grasp_target,
    ground_place_target,
    hand_joint,
)
from openral_reasoner.memory import MemoryEntry, MemoryStore
from openral_reasoner.mission import (
    DEFAULT_MAX_ATTEMPTS,
    DEFAULT_MAX_SUBDIVIDE_DEPTH,
    DEFAULT_MAX_TASK_DISPATCHES,
    MissionState,
    StepOutcome,
    TaskLocateBudget,
    TaskState,
    evaluate_task_verdict,
)
from openral_reasoner.node_policy import (
    CASCADE_PROMPT_SOURCES,
    OPERATOR_PROMPT_TOPIC,
    asks_completion_after_budget,
    forgets_conversation,
    is_operator_prompt,
    is_plain_go_on,
    is_startup_prompt,
    judged_prompt_is_task,
    mark_new_goal,
    prompt_correlation_id,
    reply_after_stop,
    should_rebuild_mission,
    task_step_without_verifier,
    typed_new_goal,
)
from openral_reasoner.palette import (
    ToolPalette,
    build_tool_palette,
    locate_in_view_service,
    resolve_locate_in_view_detector,
    task_space_disagreement,
)
from openral_reasoner.persistence import (
    ReasonerLadderState,
    load_ladder_state,
    save_ladder_state,
)
from openral_reasoner.spatial_query import (
    SpatialMemoryQuerier,
    nav_goal_places,
    run_spatial_query_detailed,
)
from openral_reasoner.tool_use import (
    ToolUseClient,
    build_tool_use_client_from_env,
    resolve_max_skill_tools,
    resolve_reasoner_system_prompt,
)
from pydantic import TypeAdapter, ValidationError
from rcl_interfaces.msg import ParameterDescriptor
from rclpy.clock import Clock, ClockType
from rclpy.executors import ExternalShutdownException, SingleThreadedExecutor
from rclpy.lifecycle import LifecycleNode, LifecycleState, TransitionCallbackReturn
from rclpy.qos import (
    QoSDurabilityPolicy,
    QoSHistoryPolicy,
    QoSProfile,
    QoSReliabilityPolicy,
)
from rclpy.signals import SignalHandlerOptions
from rclpy.time import Time

log = structlog.get_logger(__name__)

# Imports below are pinned because the ROS-generated IDL is a runtime
# dep — the openral_msgs Python module only exists after a colcon
# build. Tests construct ``ReasonerNode`` after sourcing ``install/``.
try:  # pragma: no cover — gated by colcon-built artifact
    # The action was renamed ExecuteSkill → ExecuteRskill in the skill→rskill
    # rename (#262); the runner serves it as `/openral/execute_rskill`. Import
    # the current name so on_configure does not abort with a misleading
    # "openral_msgs not on PYTHONPATH" when only this symbol moved.
    from openral_msgs.action import ExecuteRskill as IDLExecuteRskill
    from openral_msgs.msg import EstopCleared as IDLEstopCleared
    from openral_msgs.msg import FailureTrigger as IDLFailureTrigger
    from openral_msgs.msg import ObjectQuery as IDLObjectQuery
    from openral_msgs.msg import PromptStamped as IDLPromptStamped
    from openral_msgs.msg import SafetyStatus as IDLSafetyStatus
    from openral_msgs.msg import WorldStateStamped as IDLWorldStateStamped
except ImportError:  # pragma: no cover — only firing when openral_msgs absent
    IDLExecuteRskill = None
    IDLEstopCleared = None
    IDLSafetyStatus = None
    IDLFailureTrigger = None
    IDLObjectQuery = None
    IDLPromptStamped = None
    IDLWorldStateStamped = None

# lifecycle_msgs ships with ROS 2; the LifecycleTransitionTool dispatcher
# uses srv/ChangeState + Transition.TRANSITION_* constants.
try:  # pragma: no cover — gated by sourced ROS install
    from lifecycle_msgs.msg import Transition as IDLTransition
    from lifecycle_msgs.srv import ChangeState as IDLChangeState
except ImportError:  # pragma: no cover
    IDLChangeState = None
    IDLTransition = None

# std_msgs ships with ROS 2 Jazzy; this is the empty payload the
# deploy launch (tools/wait_for_action_and_signal_palette.py) fires on
# ``/openral/skill_registry_changed`` to make the reasoner rebuild its
# palette.
try:  # pragma: no cover — gated by sourced ROS install
    from std_msgs.msg import Empty as IDLEmpty
except ImportError:  # pragma: no cover
    IDLEmpty = None

# std_srvs/Trigger — the operator's /openral/readmit_rskills (issue #787). Gated like IDLEmpty.
try:  # pragma: no cover — gated by sourced ROS install
    from std_srvs.srv import Trigger as IDLTrigger
except ImportError:  # pragma: no cover
    IDLTrigger = None

# std_msgs/String — the reward monitor's active-task signal (2026-06-29). The
# reasoner publishes the EXACT instruction the VLA is running (the active subtask)
# so the reward model scores the same question the policy is acting on, not the
# collective mission goal; empty = no VLA acting (gates continuous scoring off).
# Gated like IDLEmpty above.
try:  # pragma: no cover — gated by sourced ROS install
    from std_msgs.msg import String as IDLString
except ImportError:  # pragma: no cover
    IDLString = None


__all__ = ["ReasonerNode"]

# QoS profiles per the reasoner+supervisor design §1 + CLAUDE.md §2
_QOS_WORLD_STATE = QoSProfile(
    history=QoSHistoryPolicy.KEEP_LAST,
    depth=1,
    reliability=QoSReliabilityPolicy.RELIABLE,
    durability=QoSDurabilityPolicy.VOLATILE,
)
_QOS_FAILURE = QoSProfile(
    history=QoSHistoryPolicy.KEEP_LAST,
    depth=50,
    reliability=QoSReliabilityPolicy.RELIABLE,
    durability=QoSDurabilityPolicy.VOLATILE,
)
_QOS_PERCEPTION = QoSProfile(
    history=QoSHistoryPolicy.KEEP_LAST,
    depth=10,
    reliability=QoSReliabilityPolicy.BEST_EFFORT,
    durability=QoSDurabilityPolicy.VOLATILE,
)
_QOS_PROMPT = QoSProfile(
    history=QoSHistoryPolicy.KEEP_LAST,
    depth=10,
    reliability=QoSReliabilityPolicy.RELIABLE,
    durability=QoSDurabilityPolicy.VOLATILE,
)
# /openral/skill_registry_changed is a rare event (the deploy launch fires it
# once a late action server is up; no CLI command publishes it):
# RELIABLE+TRANSIENT_LOCAL so a late-subscribing
# reasoner doesn't miss the most recent invalidation.
_QOS_REGISTRY_CHANGED = QoSProfile(
    history=QoSHistoryPolicy.KEEP_LAST,
    depth=1,
    reliability=QoSReliabilityPolicy.RELIABLE,
    durability=QoSDurabilityPolicy.TRANSIENT_LOCAL,
)
# The occupancy-grid-refined approach phase — the slam_toolbox map is latched (description/static
# QoS class): RELIABLE + TRANSIENT_LOCAL so a late-joining reasoner still receives the current grid
# snapshot.
# /openral/safety_status is latched: the "description/static" profile its
# publishers use (SafetyStatus.msg), so a late-starting reasoner still gets the
# current state.
# A SafetyStatus latch within this long of a safety FailureTrigger's forced tick is
# the same stop: it does not force a second LLM call (``_on_safety_status``).
_SAFETY_TICK_DEDUP_S: float = 2.0
# The kernel repeats SafetyStatus at 1 Hz: older than this, its state is not known
# (``note_clean_end``).
_KERNEL_HEARD_S: float = 2.0
# How long a reasoner asked to end still listens for a stop at least: the kernel may latch
# while the robot comes to rest.
_LAST_LOOK_S: float = 0.5
# How long it waits at most for proof of what the kernel said last (two of its 1 Hz statuses).
_LAST_WORD_S: float = 2.5
# A repeated request to end within this is the same one (Ctrl-C reaches the terminal's whole
# process group, and the launch may pass it on); a later one ends the process by force.
_HUNG_S: float = 3.0

_QOS_SAFETY_STATUS = QoSProfile(
    history=QoSHistoryPolicy.KEEP_LAST,
    depth=1,
    reliability=QoSReliabilityPolicy.RELIABLE,
    durability=QoSDurabilityPolicy.TRANSIENT_LOCAL,
)

_QOS_MAP = QoSProfile(
    history=QoSHistoryPolicy.KEEP_LAST,
    depth=1,
    reliability=QoSReliabilityPolicy.RELIABLE,
    durability=QoSDurabilityPolicy.TRANSIENT_LOCAL,
)

# VLM-adjudicated completion (§5) — BEST_EFFORT sensor QoS for the completion-camera frame cache.
# One-frame keep-last: the adjudicator always sees the most recent frame; older
# frames are dropped rather than queued. VOLATILE means no history replay (the
# verification window is the present moment, not a historical one).
_QOS_COMPLETION_CAMERA = QoSProfile(
    history=QoSHistoryPolicy.KEEP_LAST,
    depth=1,
    reliability=QoSReliabilityPolicy.BEST_EFFORT,
    durability=QoSDurabilityPolicy.VOLATILE,
)

# Closed sets from the reasoner+supervisor design §3 / capability review §3.
# `rskill` was renamed from `skill` on 2026-05-25 (reasoner+supervisor design amendment §5)
# for consistency with the carried `rskill_id` field.
_FAILURE_SOURCES: tuple[str, ...] = (
    "hal",
    "sensor",
    "rskill",
    "safety",
    "wam",
    "critic",
    "world_state",
)
_PERCEPTION_KINDS: tuple[str, ...] = ("motion", "objects", "ocr", "scene_change")

# Reward-gated task verification §2 / VLM-adjudicated completion amendment — reward window (s) for
# the automatic post-skill task verification. Robometer scores a trajectory from its START, so the
# verify must request the WHOLE attempt (start→now), not a trailing slice: an 8 s tail missed the
# completion arc and under-scored progress to ~0.70 (vlm_check/ladder) on real successes whose
# full-attempt progress was ~0.85. The request uses the active reward model's ``frame_window_s``
# (the buffer retention = the attempt horizon) when a contract is wired; this constant is the
# fallback when none is. Sized to span the default 30 s patience ceiling + margin.
_MISSION_VERIFY_WINDOW_S: float = 40.0

# VLM-adjudicated completion, Decision 5 — three-tier verdict band edges + the patience ceiling.
# These are the SYSTEM FALLBACK in the authority stack (system < reward-model
# calibrated default < LLM per-task override): used only when no reward manifest
# is wired (``reward_manifest_path`` unset). When a reward model is active the
# node reads the live ``RewardContract`` (``_reward_contract``) instead — see
# ``_band_edges`` / ``_effective_patience_s``. The values mirror the robometer
# rskill.yaml reward block so a fallback matches today's deploy default.
_DEFAULT_SUCCESS_THRESHOLD: float = 0.8
_DEFAULT_CHECK_FLOOR: float = 0.5

# FailureTrigger constants — IDL-mirror per openral_observability.failure_bus
# (kept inline rather than importing the helper so the reasoner_node can
# emit a FailureTrigger without dragging the rate-limiter into the
# dispatch path; the reasoner publishes O(1) events per skill goal, not
# a stream).
_KIND_TIMEOUT: int = 0
_KIND_CONTROLLER: int = 5
_KIND_OBJECT_QUERY: int = 11  # issue #418: the object tracker's query escalations
_SEVERITY_WARN: int = 1
# ControllerEvidence states of an ExecuteRskill goal that never ran: refused before
# dispatch (VRAM, runner not on the graph), lost (dispatch watchdog), rejected, or a
# transport error. ``_publish_skill_failure`` gives each an execution line + hint.
_DISPATCH_FAILURE_STATES = frozenset(
    {"vram_insufficient", "unavailable", "dispatch_timeout", "rejected", "error"}
)
_SEVERITY_FAIL: int = 2

# Fallback failure-state names for the dashboard EVENT_SKILL_FAILURE event when
# the evidence carries no ``state`` field (e.g. KIND_TIMEOUT's TimeoutEvidence).
# ControllerEvidence already names its state (``vram_insufficient`` /
# ``unavailable`` / ``aborted``), so this only covers the kinds without one.
_SKILL_FAILURE_KIND_NAMES: dict[int, str] = {
    _KIND_TIMEOUT: "timeout",
    _KIND_CONTROLLER: "controller",
}

# Brief, non-blocking probe used before sending an ExecuteSkill goal. When
# the F1 server isn't on the graph yet (the runner creates it in its own
# on_configure, which can finish after the first prompt lands) the dispatch
# waits, re-probing every _EXECUTE_SKILL_SERVER_RETRY_S, for up to the
# `execute_server_wait_s` parameter before emitting KIND_CONTROLLER — never
# blocking the executor thread.
_EXECUTE_SKILL_SERVER_PROBE_S: float = 0.1
#: The skill runner off the graph this long (s) with a goal in flight: the goal is lost
#: (aisle m26: the runner process died after the drive succeeded, before its result).
_RUNNER_GONE_S: float = 5.0
# A query_scene answer not back this long after the question is lost (a service that died
# mid-call never completes its future): the next query_scene is asked, not refused.
_QUERY_SCENE_LOST_S: float = 120.0
# The clock of the reasoner's own ticks and liveness checks: never the graph's sim time.
_STEADY_CLOCK = Clock(clock_type=ClockType.STEADY_TIME)
_EXECUTE_SKILL_SERVER_RETRY_S: float = 0.25
_LIFECYCLE_SERVER_PROBE_S: float = 0.1
# The HAL advertises this topic only once its backend produces a policy state; a
# `use_world_state_policy_state` skill enters the palette only while it has a publisher.
# While such a skill is capability-matched, the publisher's presence is re-checked every
# _POLICY_STATE_WATCH_S and the palette re-seeded when it appears or goes (#474).
_POLICY_STATE_TOPIC = "/openral/policy_state"
_POLICY_STATE_WATCH_S: float = 1.0
_LOCATE_FAILURE_REASON_MAX = 128

# Reasoner+supervisor design, 2026-05-25 amendment — trigger taxonomy. Maps each failure
# source to its tier so the reasoner_node stamps a ``reasoner.tier``
# attribute on the OTel span (observability only — the preemption
# threshold per source is decided inline in ``_on_failure``). Tier
# labels: A=safety, B=replan-class (hal/sensor/rskill/wam), C=critic,
# D=operator/perception (handled in their own callbacks).
_FAILURE_TIER_FOR_SOURCE: dict[str, str] = {
    "safety": "A",
    "hal": "B",
    "sensor": "B",
    "rskill": "B",
    "wam": "B",
    "critic": "C",
    "world_state": "B",
}

# Wrapped task-space layouts (eef pose / base pose / gripper qpos, composed by a sim
# adapter, not derivable from raw JointState): a dim mismatch under ``deploy sim`` is
# informational, not a WARN. Joint-space layouts (``smolvla_9d``, ``libero``, etc.) ARE
# joint-count contracts, so a mismatch there IS a real incompatibility (amendment 2026-05-27).
# Canonical source: ``openral_core.WRAPPED_TASK_SPACE_LAYOUTS`` (kept in lockstep with the
# schema validator).
from openral_core import WRAPPED_TASK_SPACE_LAYOUTS as _WRAPPED_TASK_SPACE_LAYOUTS  # noqa: E402

# Deploy-path-aware action-mode palette gate (amended 2026-06-04). The state-contract filter
# above gates a VLA's *input* (state dim vs joint count); this gates its *output* (the
# ControlModes its action vector drives). Under ``hal_mode == "sim"`` a robosuite OSC/composite
# controller synthesises joint commands from a cartesian goal, so a cartesian skill (e.g.
# pi05/smolvla LIBERO, delta-EEF) is admissible even though the physical robot only advertises
# ``joint_position``; under ``real`` only the robot's declared ``supported_control_modes`` are.
# Canonical set: ``openral_core.SIM_EXECUTABLE_CONTROL_MODES``, pinned to the sim HAL action
# packers (``python/hal/src/openral_hal/sim_attached.py``) by the lockstep test
# ``tests/unit/test_sim_executable_modes_match_packers.py`` — importing rather than
# re-declaring stops a mode the gate admits but no packer executes from boot-passing then
# E-stopping mid-run.


def _detect_gpu_total_vram_gb() -> float:
    """Total VRAM (GB) of GPU 0, or ``0.0`` when unavailable.

    Used by the VLA/reward VRAM-fit pre-dispatch pair check when the
    ``gpu_total_vram_gb`` param is unset.
    """
    return detect_gpu_vram_gb("memory.total")


def _detect_gpu_free_vram_gb() -> float:
    """*Free* VRAM (GB) on GPU 0 right now, or ``0.0`` when unavailable.

    The static pair check above budgets against the card's TOTAL, which is
    blind to what other processes hold at dispatch time — observed live
    (2026-07-20): an external vLLM server held 4.7 GB of an 8 GB card, the
    palette's molmoact2 (declared 4.0 GB) passed every static gate, and the
    dispatch burned ~30 s in a CUDA OOM abort. Probed per dispatch (the
    dispatch path is slow-path; one nvidia-smi call is ~100 ms).
    """
    return detect_gpu_vram_gb("memory.free")


def _required_control_modes(manifest: RSkillManifest) -> set[ControlMode]:
    """The ``ControlMode`` s a skill's ``action_contract`` demands.

    Pure helper (no ROS spin). Read in order of specificity: no
    ``action_contract`` → empty set (admitted by ``_action_executable``);
    ``representation`` set → ``control_modes_for_representation``; ``slots``
    set → each slot's ``control_mode`` (``None`` slots skipped); bare ``dim``
    only (legacy rosbag2↔LeRobotDataset bridge contract) → ``{JOINT_POSITION}``.

    Args:
        manifest: The rSkill manifest to inspect.

    Returns:
        The set of control modes the skill's action vector drives.
    """
    contract = manifest.action_contract
    if contract is None:
        return set()
    if contract.representation is not None:
        return control_modes_for_representation(contract.representation)
    if contract.slots is not None:
        return {slot.control_mode for slot in contract.slots if slot.control_mode is not None}
    return {ControlMode.JOINT_POSITION}


def _action_executable(
    manifest: RSkillManifest,
    description: RobotDescription,
    hal_mode: str,
) -> bool:
    """Whether the deploy path can execute a skill's action modes.

    Pure helper (no ROS spin). ``hal_mode == "sim"`` uses
    ``openral_core.SIM_EXECUTABLE_CONTROL_MODES`` (a robosuite OSC/composite
    controller synthesises cartesian+gripper+base goals into joint commands);
    otherwise the robot's declared ``RobotCapabilities.supported_control_modes``.
    Both sides are coerced to ``ControlMode`` (``RobotCapabilities`` doesn't
    set ``use_enum_values``, so a hand-built description may carry raw strings).

    Args:
        manifest: The rSkill manifest.
        description: The target robot description.
        hal_mode: ``"sim"`` or ``"real"``.

    Returns:
        ``True`` when every required mode is executable on the deploy
        path (or the skill declares no action constraint).
    """
    required = _required_control_modes(manifest)
    if not required:
        return True
    if hal_mode == "sim":
        executable: set[ControlMode] = set(SIM_EXECUTABLE_CONTROL_MODES)
    else:
        executable = {ControlMode(m) for m in description.capabilities.supported_control_modes}
    return {ControlMode(m) for m in required} <= executable


_StateContractVerdict = Literal[
    "admit", "assembler", "policy_state", "no_policy_state", "no_assembler", "dim_mismatch"
]


def _state_contract_verdict(
    manifest: RSkillManifest, n_joints: int, *, policy_state_published: bool
) -> _StateContractVerdict:
    """How the palette's state-contract filter treats a skill on an ``n_joints`` robot.

    Pure helper (no ROS spin). Mirrors the skill runner's ``obs["state"]`` selection in
    ``_make_policy_adapter_skill``. A ``reads_world_state_policy_state`` skill has
    ``WorldState.policy_state`` read and validated on every step (missing, stale or not
    ``state_contract.dim`` wide all raise), even when a registered wrapped-layout
    assembler then overwrites ``obs["state"]``; so it needs a live
    ``/openral/policy_state`` publisher whatever its layout, and its ``dim`` is never
    compared with the joint count. A wrapped layout always needs a registered assembler
    unless the policy state feeds it instead (the runner assembles only for a registered
    layout, with the ``tf_lookup`` it wires at configure). Any other skill reads the
    joint vector, so a declared ``dim`` must match ``n_joints``; an unset ``dim`` means
    "the joint vector", as the runner's warm-up path defaults it.

    Args:
        manifest: The rSkill manifest.
        n_joints: The target robot's joint count.
        policy_state_published: Whether ``/openral/policy_state`` has a publisher.

    Returns:
        ``"admit"``, ``"assembler"`` or ``"policy_state"`` admit the skill (no
        constraint or a matching joint vector; a registered assembler builds the state;
        the runner feeds ``WorldState.policy_state``). ``"no_policy_state"``,
        ``"no_assembler"`` and ``"dim_mismatch"`` drop it.
    """
    if manifest.kind not in POLICY_KINDS:
        return "admit"
    sc = manifest.state_contract
    layout = sc.layout if sc is not None else None
    reads_policy_state = manifest.reads_world_state_policy_state
    if reads_policy_state and not policy_state_published:
        return "no_policy_state"
    if layout in _WRAPPED_TASK_SPACE_LAYOUTS:
        # Deferred import keeps the module-load path off the openral_state_adapter tree.
        from openral_state_adapter import registered_layouts

        if layout in registered_layouts():
            return "assembler"
        return "policy_state" if reads_policy_state else "no_assembler"
    if reads_policy_state:
        return "policy_state"
    joint_vector_fits = sc is None or sc.dim is None or sc.dim == n_joints
    return "admit" if joint_vector_fits else "dim_mismatch"


# Minimum seconds between operator-visible (WARNING) execute_rskill feedback
# log lines; the raw per-chunk stream continues at DEBUG.
_FEEDBACK_LOG_PERIOD_S: float = 1.0


def _resets_search_episode(call: Any) -> bool:
    """True when dispatching ``call`` should end the active-search episode.

    The cascade bound (active object search §3) counts only *consecutive*
    spatial-search queries, so any
    non-search dispatch resets ``_spatial_search`` + ``_locate_escalated``. The
    search actions that must NOT reset are ``recall_object`` / ``resolve_place``
    (remembered objects) and ``locate_in_view`` (live detector) — the latter is
    the regression this guards: if a directly-emitted ``locate_in_view`` reset
    the budget, a ``recall → locate → recall`` loop against an undetectable
    object would zero the counter every cycle and never hand off. ``wait`` is
    exempt for the same reason: a deliberate no-op makes no progress on the
    search, so a ``locate → wait → locate`` alternation must keep charging the
    budget rather than zeroing it every other tick (caught live by
    ``test_cascade_reprompt_does_not_reset_search_budget``).
    """
    return not isinstance(call, RecallObjectTool | ResolvePlaceTool | LocateInViewTool | WaitTool)


def _search_term(call: RecallObjectTool | ResolvePlaceTool) -> str:
    """Return the term a spatial-search miss should escalate to the detector on.

    The two search variants name it differently: ``recall_object`` carries
    ``query``, ``resolve_place`` carries ``reference``. Without both branches, a
    ``resolve_place`` miss falls through to a re-prompt with no escalation and
    loops until the search budget hands off to a human.

    Example:
        >>> _search_term(RecallObjectTool(query="baguette"))
        'baguette'
        >>> _search_term(ResolvePlaceTool(reference="the counter"))
        'the counter'
    """
    return call.query if isinstance(call, RecallObjectTool) else call.reference


# ── ExecuteRskill failure classification ─────────────────────────────────────
# DEPRECATED-IN-PLACE: prose prefixes `failure_reason` carried before
# `ExecuteRskill.Result.failure_kind` existed. Used by `_rskill_failure_kind`
# only when a failed result still carries FAILURE_NONE (a runner predating
# `failure_kind`). Delete this table + the fallback branch once no such runner
# can be on the bus. Ordered, first matching prefix wins, matched against the
# strings `rskill_runner_node` produced then: "<ROSErrorSubclass>: <msg>",
# "safety_estop:<msg>", "deadline_exceeded: …", "cancelled".
_LEGACY_FAILURE_REASON_PREFIXES: tuple[tuple[str, str], ...] = (
    ("safety_estop", "FAILURE_SAFETY_ESTOP"),
    ("deadline_exceeded", "FAILURE_DEADLINE_MISSED"),
    ("cancelled", "FAILURE_CANCELLED"),
    ("ROSCapabilityMismatch:", "FAILURE_CAPABILITY_MISMATCH"),
    ("ROSConfigError:", "FAILURE_CONFIG_ERROR"),
    ("ROSObjectNotInMemory:", "FAILURE_PERCEPTION_STALE"),
    ("ROSPerceptionStale:", "FAILURE_PERCEPTION_STALE"),
    ("ROSReasonerInvalidPlan:", "FAILURE_PLANNING_ERROR"),
    ("ROSPlanningError:", "FAILURE_PLANNING_ERROR"),
    ("ROSDeadlineMissed:", "FAILURE_DEADLINE_MISSED"),
    ("ROSQuantizationError:", "FAILURE_RUNTIME_ERROR"),
    ("ROSGPUMemoryError:", "FAILURE_RUNTIME_ERROR"),
    ("ROSRuntimeError:", "FAILURE_RUNTIME_ERROR"),
)

# Kinds that mean "this skill is not going to work in this session" — a bad
# manifest / missing weights / an embodiment the robot does not have. Retrying
# or re-substituting cannot fix either, so the skill is retired from the palette
# until the operator re-admits it (/openral/readmit_rskills). Everything else stays
# retryable.
_PERMANENT_FAILURE_KIND_NAMES: frozenset[str] = frozenset(
    {"FAILURE_CONFIG_ERROR", "FAILURE_CAPABILITY_MISMATCH"}
)

# ControllerEvidence states of a runtime fault that re-dispatching reproduces: the GPU
# cannot hold the skill (the runner's ``gpu_out_of_memory``, a load or forward-pass OOM).
# Observed live (two-robot restock aisle): retrying the same OOMing load looped for
# minutes. Retired like a permanent kind; the operator frees VRAM and re-admits it
# (/openral/readmit_rskills).
_PERMANENT_FAILURE_EVIDENCE_STATES: frozenset[str] = frozenset({"gpu_out_of_memory"})

# Retirement reasons a /openral/skill_registry_changed re-seed lifts: that event says the
# installed rSkills or their weights changed (an install, a fix), which is what a config
# error waits for. The runner also reports a wrapped-ROS server that is not up yet as a
# config error. An OOM or a capability mismatch waits for the operator's re-admit.
_REGISTRY_CHANGE_LIFTS: frozenset[str] = frozenset({"FAILURE_CONFIG_ERROR"})

# Kinds that mean "the attempt ran out of time" rather than "the controller
# faulted" — the Reflexion hint differs (shorten the horizon vs. reposition).
_TIMED_OUT_FAILURE_KIND_NAMES: frozenset[str] = frozenset({"FAILURE_DEADLINE_MISSED"})


def _failure_kind_value(name: str) -> int:
    """Resolve an ``ExecuteRskill.Result`` uint8 constant by name.

    Reads the value off the colcon-generated IDL rather than re-declaring it
    here, so the reasoner cannot drift from ``packages/msgs``. Returns
    ``FAILURE_NONE``'s 0 when the IDL is unavailable (no colcon overlay), which
    is the same "unclassified" verdict the fallback path already handles.
    """
    if IDLExecuteRskill is None:  # pragma: no cover — no colcon overlay
        return 0
    return int(getattr(IDLExecuteRskill.Result, name))


def _failure_kind_name(value: int) -> str | None:
    """The ``ExecuteRskill.Result`` ``FAILURE_*`` constant name for ``value``, or ``None``."""
    if IDLExecuteRskill is None:  # pragma: no cover — no colcon overlay
        return None
    return next(
        (
            name
            for name in dir(IDLExecuteRskill.Result)
            if name.startswith("FAILURE_") and getattr(IDLExecuteRskill.Result, name) == value
        ),
        None,
    )


def _rskill_failure_kind(result: Any) -> int:
    """Typed failure kind for a terminal ``ExecuteRskill`` result.

    The uint8 ``failure_kind`` is authoritative: ``rskill_runner_node`` sets it
    on every branch of ``_execute_locked`` straight from the caught exception
    type (CLAUDE.md §5). Falls back to ``_LEGACY_FAILURE_REASON_PREFIXES``
    only when a failed result still carries ``FAILURE_NONE`` (the IDL default,
    from a runner predating the field); see that table's note.

    Args:
        result: The ``ExecuteRskill.Result`` carried by the terminal goal.

    Returns:
        One of the ``ExecuteRskill.Result.FAILURE_*`` uint8 constants.
    """
    kind = int(getattr(result, "failure_kind", 0))
    if kind != 0:
        return kind
    reason = str(getattr(result, "failure_reason", "") or "")
    for prefix, name in _LEGACY_FAILURE_REASON_PREFIXES:
        if reason.startswith(prefix):
            return _failure_kind_value(name)
    return _failure_kind_value("FAILURE_UNKNOWN") if reason else 0


def _permanent_failure_reason(failure_kind: int, evidence_json: str = "") -> str | None:
    """Why a failure retires its skill (an evidence state or ``FAILURE_*`` name), else ``None``.

    Classifies on the ``failure_kind`` uint8 (see ``_rskill_failure_kind``),
    not on the ``failure_reason`` prose it used to prefix-match, or on a
    ``ControllerEvidence`` state in ``_PERMANENT_FAILURE_EVIDENCE_STATES``.
    """
    if failure_kind == 0:  # FAILURE_NONE — unclassified, never "permanently broken"
        return None
    try:
        state = json.loads(evidence_json).get("state") if evidence_json else None
    except (ValueError, AttributeError):
        state = None
    if isinstance(state, str) and state in _PERMANENT_FAILURE_EVIDENCE_STATES:
        return state
    name = _failure_kind_name(failure_kind)
    return name if name in _PERMANENT_FAILURE_KIND_NAMES else None


def _palette_without(palette: ToolPalette, rskill_ids: Collection[str]) -> ToolPalette:
    """``palette`` without the skills in ``rskill_ids`` (``palette`` itself if none are in it)."""
    if not palette.execute_rskill_ids & set(rskill_ids):
        return palette
    return palette.model_copy(
        update={
            "skills": tuple(s for s in palette.skills if s.rskill_id not in rskill_ids),
            "execute_rskill_ids": palette.execute_rskill_ids - set(rskill_ids),
        }
    )


def _should_offer_subdivision(
    active: TaskState,
    offered: set[str],
    max_depth: int,
) -> bool:
    """True when a blocked task may be offered subdivision before abandonment (#123).

    Bounded two ways so a task that refuses to decompose still terminates in
    human-handoff rather than looping: **once per task id** (the ``offered`` set —
    a second abandon of the same task falls through to the normal abandon/advance
    ladder) and only while the task is **below** the re-decomposition depth bound
    (a task already split to ``max_depth`` is handed off, not split again).
    """
    return active.depth < max_depth and active.task_id not in offered


def _resolve_execute_prompt(call_prompt: str, active_text: str | None) -> str:
    """Fall back to the active mission task's text when the LLM omits the prompt.

    A VLA conditions on this string (SmolVLA writes it into ``observation["task"]``),
    so an empty ``ExecuteRskillTool.prompt`` (the field defaults to ``""`` with no
    ``min_length``) gives the policy no instruction — it cannot know which object to
    manipulate. The active mission task *is* the instruction, so use it whenever the
    LLM leaves the prompt empty/whitespace; otherwise pass the LLM prompt through.
    Returns ``""`` when neither is available (the runner/manifest default applies).
    ``query_task_progress`` resolves a blank ``task`` the same way.
    """
    if call_prompt.strip():
        return call_prompt
    return active_text or ""


def _camera_label(camera: str) -> str:
    """How a tool-result re-prompt names the camera a query looked through.

    A blank id is the node's primary camera; it is never rendered as ``'default'``,
    which a model copies back as a literal ``camera="default"`` that no multi-camera
    deployment serves ("no frame for camera").

    >>> _camera_label("wrist")
    "camera 'wrist'"
    >>> _camera_label("")
    'the primary camera'
    """
    return f"camera {camera!r}" if camera else "the primary camera"


# The "collective target" predicate (grounded task decomposition) is the single source of truth in
# ``openral_core`` (`is_collective_target`) — shared by the `GroundedSubtask`
# schema validator and this node's runtime execute gate so a skill never acts on
# a quantified/plural set ("all the objects"); it must be enumerated from the live
# ``scene_objects`` context and decomposed into one grounded subtask per object.


@dataclasses.dataclass(frozen=True)
class SpatialMemoryBuild:
    """What ``build_spatial_memory`` set up: the memory (or none), and how to use it."""

    memory: SpatialMemory | None
    writable: bool
    places_only: bool
    origin: str
    warnings: tuple[str, ...] = ()


def build_spatial_memory(
    path: str, ingest: bool, goals_json: str, *, now_ns: int = 0
) -> SpatialMemoryBuild:
    """The reasoner's spatial memory from its three sources (ADR-0133 for the goals).

    ``path`` loads a persisted scene graph; a load failure is a warning and the memory starts
    empty (never a fabricated map, CLAUDE.md §1.2) so declared goals are still seeded.
    ``ingest`` starts an empty memory that detections are folded into. ``goals_json`` (a JSON
    list of ``NavGoal``) seeds one declared ``PLACE`` node per goal; a malformed list or a
    repeated name raises before anything is loaded, since the CLI validated it as
    ``DeployScene.nav_goals`` and a bad value here is a wiring fault. Writable (detections
    ingested) only with a loaded path or ingest; ``places_only`` when the goals are the only
    source.

    Raises:
        ROSConfigError: ``goals_json`` is not a list of ``NavGoal``, or two goals share a
            name or alias.
    """
    goals: list[NavGoal] = []
    if goals_json:
        try:
            goals = TypeAdapter(list[NavGoal]).validate_json(goals_json)
        except ValidationError as exc:
            raise ROSConfigError(f"nav_goals_json is not a list of NavGoal: {exc}") from exc
        if repeated := repeated_nav_goal_names(goals):
            raise ROSConfigError(f"nav_goals_json repeats names/aliases {repeated}")
    if not path and not ingest and not goals:
        return SpatialMemoryBuild(None, False, False, "no spatial memory")
    # Layer-2 import deferred: the node module stays importable without world_state.
    from openral_world_state import SpatialMemory

    warnings: list[str] = []
    memory: SpatialMemory | None = None
    if path:
        try:
            # What an earlier run or a scene file remembered is not yet seen (#636).
            memory = SpatialMemory.load(path, restored_uncertain=True)
        except (OSError, ValueError) as exc:
            warnings.append(f"spatial_memory_path={path!r} failed to load: {exc}")
            if not ingest and not goals:
                return SpatialMemoryBuild(None, False, False, "", tuple(warnings))
    loaded = memory is not None
    if memory is None:
        memory = SpatialMemory()
        origin = "started empty spatial memory" + (" for live ingest" if ingest else "")
    else:
        origin = f"loaded spatial memory from {path!r}"
    for place in nav_goal_places(goals, now_ns):
        memory.upsert_node(place)
    if goals:
        origin += f", {len(goals)} declared navigation goals"
    writable = loaded or ingest
    return SpatialMemoryBuild(
        memory, writable, not writable and bool(goals), origin, tuple(warnings)
    )


# action_msgs/GoalStatus of a finished ExecuteRskill goal → its Mission card step outcome
# (STATUS_CANCELED=5, the rest, reads "cancelled").
_STEP_OUTCOME_BY_STATUS: dict[int, StepOutcome] = {4: "ok", 6: "failed"}


class ReasonerNode(LifecycleNode):  # type: ignore[misc]  # reason: rclpy untyped
    """ROS 2 lifecycle wrapper around ``ReasonerCore`` (reasoner + supervisor graph F4).

    Args:
        node_name: ROS node name. Default ``openral_reasoner``.
        tick_hz: Heartbeat tick rate in Hz. Default 0.2 (one every 5 s). The
            reasoner is event-driven (reasoner+supervisor design amendment
            2026-05-25): failure/prompt arrivals preempt with ``force=True``;
            the timer is the safety net for "no progress, nothing fired".
            Idle heartbeats short-circuit inside ``ReasonerCore`` with
            ``suppressed_reason="heartbeat_idle"``.
        client: Optional pre-built ``ToolUseClient``. When ``None``,
            ``on_configure`` builds one from ``OPENRAL_REASONER_*`` env vars
            via ``build_tool_use_client_from_env``. Tests pass a
            ``FakeToolUseClient``.
        palette: Optional pre-built ``ToolPalette``. When ``None``,
            ``on_configure`` builds an empty one (populated later via
            ``skill_registry_changed``). Tests inject a palette directly.
        robot_capabilities: The active robot's capabilities, required for the
            ``/openral/skill_registry_changed`` refresh path to rebuild the
            palette; ``None`` leaves the palette fixed and logs a warning on
            each refresh event.
        commercial_deployment: Forwarded to ``build_tool_palette`` on every
            refresh: ``True`` drops the skills the runner would refuse for
            their license. ``None`` reads ``OPENRAL_COMMERCIAL_DEPLOYMENT``.
    """

    def __init__(  # noqa: PLR0915  # reason: lifecycle node wires many subsystems in one ctor; one attr over the 50-statement threshold
        self,
        *,
        node_name: str = "openral_reasoner",
        tick_hz: float = 0.2,
        client: ToolUseClient | None = None,
        palette: ToolPalette | None = None,
        robot_capabilities: RobotCapabilities | None = None,
        commercial_deployment: bool | None = None,
        spatial_memory: SpatialMemoryQuerier | None = None,
    ) -> None:
        """Initialise without rclpy I/O; resources opened in on_configure.

        ``spatial_memory`` (active object search, Phase 2b) is an optional read-only
        scene-graph query backend (a persistent-spatial-memory ``SpatialMemory``). When
        provided, the ``recall_object`` / ``resolve_place`` tools are offered to
        the LLM and dispatched against it; the result is republished as a
        ``PromptStamped`` so the next tick sees it (the prompt cascade). When
        ``None`` the query tools are never offered.
        """
        super().__init__(node_name)
        from openral_observability import (
            install_parameter_guard,
            refuse_unavailable_transitions,
        )

        # A change_state the current state lacks (a repeated deactivate) is refused,
        # not raised out of the executor (rclpy kills the node on an unknown id).
        refuse_unavailable_transitions(self)
        # Fixed from the first configure on, as the runner's: a re-configure or a palette
        # refresh would otherwise read a changed gate (hal_mode, base_motion_refusal).
        self._parameters_fixed = False
        install_parameter_guard(self, lambda: self._parameters_fixed)
        if tick_hz <= 0:
            raise ValueError(f"ReasonerNode.tick_hz must be > 0; got {tick_hz!r}")
        self._tick_hz = tick_hz
        self._injected_client = client
        self._injected_palette = palette
        self._robot_capabilities = robot_capabilities
        self._commercial_deployment = commercial_deployment
        self._spatial_memory = spatial_memory
        # The constructor-injected backend; `on_cleanup` restores it (and drops one the
        # node built itself, so a re-configure rebuilds it from its parameters).
        self._injected_spatial_memory = spatial_memory
        # The owned memory holds only declared places (nav goals): `recall_object` is
        # withheld on every palette rebuild, not just the first.
        self._spatial_places_only = False
        # Persistent spatial memory, live dynamic memory — when the reasoner *owns* the backend
        # (preloaded from disk, or auto-created for `spatial_memory_ingest`),
        # this concrete handle lets `_on_tick` fold each WorldState.detected_objects
        # snapshot into it. Stays None for an externally-injected read-only
        # querier (we don't mutate a backend we don't own).
        self._spatial_memory_writer: SpatialMemory | None = None
        # Last emitted semantic scene key and keepalive anchor.
        self._scene_objects_key: tuple[object, ...] | None = None
        self._scene_objects_emitted_monotonic: float = 0.0
        # Stamp of the last detection batch folded into spatial memory; drives
        # the dashboard's per-object ``in_latest_batch`` ("seen now") flag.
        self._latest_batch_ns: int | None = None
        # Occupancy-grid-refined approach phase — latest decoded occupancy grid (an
        # ``openral_world_state.grid.OccupancyGridIndex``), from the latched
        # ``occupancy_map_topic`` subscription. ``None`` until a map arrives;
        # ``_dispatch_spatial_query`` then refines every recall_object approach
        # viewpoint through it (grid absent → geometric viewpoints pass
        # through unchanged).
        self._occupancy_grid: Any = None
        # Active object search §3 — bound the find→re-prompt cascade so a query that keeps
        # missing terminates in human-handoff instead of looping forever.
        self._spatial_search = SearchProgress(SearchBudget())
        # locate_in_view / on-demand detectors — recall_object queries already escalated to a live
        # locate_in_view this search streak (one escalation per query term, so a
        # repeated miss doesn't re-fire the detector every tick). Reset whenever
        # the active-search bound resets (new operator goal / non-search action).
        self._locate_escalated: set[str] = set()
        # #123 — task ids already offered one subdivision before being abandoned.
        # One offer per task so a task that declines to decompose still terminates
        # in human-handoff; cleared when a new operator goal rebuilds the mission.
        self._subdivide_offered: set[str] = set()
        # VLM-adjudicated completion amendment — PER-TASK locate budget. The ``_spatial_search``
        # bound only counts locate MISSES and resets on a HIT, so a live
        # locate-loop where ``locate_in_view`` keeps HITTING (found=True) but the
        # reasoner never dispatches an ``execute_rskill`` never terminates. This
        # counts locate cycles spent on the *active mission task* (regardless of
        # hit/miss); once exhausted the active subtask is abandoned via the
        # mission ladder with a displayed reason so the next pick proceeds. Reset
        # on task advance and on a successful execute dispatch.
        self._task_locate_budget = TaskLocateBudget()
        # VLM-adjudicated completion amendment 2026-06-29 — locate-budget × ground-before-decompose:
        # on a COLLECTIVE goal, locating to confirm objects IS the legitimate path to
        # `decompose_mission` (which is not a skill dispatch), so a budget-hit there
        # must NOT abandon the mission — it nudges decompose and resets the budget.
        # Bounded by this per-task nudge cap so a goal that genuinely can't be
        # grounded still terminates (abandon) instead of looping nudge↔locate.
        self._collective_decompose_nudges: dict[str, int] = {}
        self._max_collective_decompose_nudges = 2

        # ROS parameters: when both are set, on_configure walks
        # `rskill_search_paths` for `*/rskill.yaml`, loads the
        # `RobotCapabilities` from `robot_yaml`, and seeds the palette
        # via `build_tool_palette`. Either parameter being empty leaves
        # the palette at the constructor-supplied value (or empty),
        # preserving the existing `/openral/skill_registry_changed`
        # refresh path for HF-Hub-installed skills.
        self.declare_parameter("robot_yaml", "")
        self.declare_parameter("rskill_search_paths", [""])
        # ADR-0129 — what the robot manifest needs beyond the robot and the registry: the
        # deploy's resolved DeployRuntime toggles (JSON; "" = no manifest is emitted), whether
        # foxglove_bridge runs (the 3D panel), and the unit's serial. The launch sets them.
        self.declare_parameter("manifest_runtime_json", "")
        self.declare_parameter("manifest_bridge_on", False)
        self.declare_parameter("manifest_unit_serial", "")
        # Reasoner-managed background services — additional lifecycle peer node names to surface in
        # the LLM tool palette's `node_ids` slot so the Reasoner can
        # emit `LifecycleTransitionTool(node=..., transition=...)` against
        # background services like `/openral_slam_toolbox`. Defaults to
        # empty; deploy launches set this via `reasoner_lifecycle_peers:=
        # [openral_slam_toolbox]` when the corresponding `--enable-<svc>`
        # CLI flag was passed.
        self.declare_parameter("lifecycle_peer_node_ids", [""])
        # Single-resident-skill VRAM eviction — GPU lifecycle peers (the object-detector
        # LifecycleNode is the canonical one) to DEACTIVATE before dispatching a GPU-heavy
        # ``execute_rskill`` and REACTIVATE once it finishes, so their VRAM is freed for the policy.
        # Without this the detector (~1.3 GB) co-resident with a VLA (~4.5 GB) OOMs an 8 GB card at
        # load. Default empty; the deploy launch sets it to the detector node id when
        # ``--enable-object-detector``. Distinct from ``lifecycle_peer_node_ids`` (which only
        # surfaces peers to the LLM tool palette, not auto-managed).
        self.declare_parameter("vram_lifecycle_peers", [""])
        # Policies the deploy CLI's reward VRAM preflight refused at launch: the pair (policy +
        # reward model) exceeds the GPU's FREE VRAM measured before any OpenRAL model loaded,
        # so evicting lifecycle peers can never make room. Refused here at dispatch even when
        # the live probe below is skipped (peers configured) and the pair fits the card's
        # total (#475). Default empty; set by ``deploy sim`` / ``deploy run``.
        self.declare_parameter("vram_refused_rskill_ids", [""])
        # The policy the runner preloads at launch (the scene's preload_rskill_id): resident
        # before the first dispatch, so the live free-VRAM probe must not count it as new load.
        self.declare_parameter("preloaded_rskill_id", "")
        # The runner unloads its policy after every goal (release_rskill_after_goal): no
        # skill is ever assumed resident between goals.
        self.declare_parameter("runner_releases_rskill", False)
        # Active object search, Phase 2b deployment wiring — absolute path to a persisted
        # persistent-spatial-memory scene graph (``SceneGraph`` JSON written by
        # ``SpatialMemory.save``). When set (and no ``spatial_memory`` backend
        # was injected), ``on_configure`` loads it into a ``SpatialMemory`` and
        # wires it as the read-only query backend, enabling the
        # ``recall_object`` / ``resolve_place`` tools against a preloaded map.
        # Empty = disabled.
        self.declare_parameter("spatial_memory_path", "")
        # Reasoner playbooks + self-maintained memory §3 / Phase 4b — path to the self-maintained
        # MEMORY.md (read at configure into the `## MEMORY` context block). Empty omits the section.
        self.declare_parameter("memory_md_path", "")
        # DeployScene.reasoner_notes: the operator's standing instructions for this cell,
        # appended to the system prompt as `## OPERATOR NOTES`. Empty omits the block.
        self.declare_parameter("reasoner_notes", "")
        # DeployRuntime.operator_reply_timeout_s: how long an unanswered question to the
        # operator, or a safety latch nobody resets, holds the mission (``_check_liveness``).
        # 0 waits forever. *Calibration point.*
        self.declare_parameter("operator_reply_timeout_s", 600.0)
        # Past a goal's own budget (its patience, else the skill's max_execution_s) plus
        # this, a goal with no result is given up: the runner's own deadline lost.
        self.declare_parameter("inflight_grace_s", 120.0)
        # Reasoner playbooks + self-maintained memory §3 / Phase 5 — retrieval-under-cap: render at
        # most this many memory entries in the always-on `## MEMORY` block (top by importance then
        # recency; the tail stays searchable via memory_search). 0 = no cap.
        self.declare_parameter("memory_context_cap", 0)
        # Crash-safe ladder resume — absolute path where the mission ledger +
        # every replanning-ladder bound (subdivision offers, decompose nudges,
        # the per-task locate budget) is snapshotted after each mutation and
        # reloaded at configure, so a reasoner restart RESUMES the ladder
        # instead of resetting every cap mid-mission (CLAUDE.md §1.8
        # replayability). Empty disables persistence (previous behaviour).
        self.declare_parameter("ladder_state_path", "")
        # `openral deploy run`'s start record (``openral_core.start_record``): whether the
        # start prompt may move a real robot. Empty = nobody vouches for this start.
        self.declare_parameter("start_record_file", "")
        # Dispatch-phase watchdog ceiling (s) for the send→goal-response
        # window (see `_dispatch_watchdog`). Generous vs. the ~1 s accept
        # latency observed live so executor starvation (issue #21) cannot
        # produce false wedge verdicts; <= 0 disables the watchdog.
        self.declare_parameter("dispatch_watchdog_s", 30.0)
        # Timer beat rate. Since issue #620 the beat only evaluates gates (context
        # moved with nothing in flight, in-flight backstop due, a wait lapsed, an
        # LLM retry due) — every event forces its own tick — so it sets how soon
        # those are noticed, not how often the LLM is called.
        # dynamic_typing: a YAML / launch override written as an integer (`tick_hz: 1`)
        # must not fail the node's construction on rclpy's strict DOUBLE type.
        self.declare_parameter("tick_hz", tick_hz, ParameterDescriptor(dynamic_typing=True))
        # Bound on waiting for /openral/execute_rskill to appear before a
        # dispatch fails with KIND_CONTROLLER (see _EXECUTE_SKILL_SERVER_PROBE_S).
        # 0 = fail on the first missed probe.
        self.declare_parameter("execute_server_wait_s", 30.0)
        # Persistent spatial memory, live dynamic memory — when true, ``on_configure`` ensures a
        # ``SpatialMemory`` backend exists (auto-creating an empty one if no
        # ``spatial_memory_path`` was loaded and none injected) and ``_on_tick``
        # folds each ``/openral/world_state_slow`` ``WorldState.detected_objects``
        # snapshot into it — accumulating the durable scene graph from the
        # perception → spatial-memory object-lift producer so ``recall_object`` recalls
        # what the robot has actually seen. Default false (preloaded-map only).
        self.declare_parameter("spatial_memory_ingest", False)
        # The cell's named navigation goals (ADR-0133): JSON list of openral_core.NavGoal,
        # seeded as spatial-memory places. "" = none.
        self.declare_parameter("nav_goals_json", "")
        # Occupancy-grid-refined approach phase — occupancy-grid refinement of recall approach
        # poses. The reasoner subscribes the latched slam_toolbox map on this
        # topic and validates/snaps every ``recall_object`` approach viewpoint
        # (free under ``approach_inflation_m`` + line-of-sight) before the LLM
        # sees it. Empty string disables the subscription; no map received →
        # geometric viewpoints pass through unchanged.
        self.declare_parameter("occupancy_map_topic", "/map")
        self.declare_parameter("approach_inflation_m", 0.25)
        # Deploy-path-aware action-mode palette gate — deploy-path selector for the palette gate.
        # ``"sim"`` admits skills whose action modes a robosuite OSC / composite
        # controller can synthesise; ``"real"`` admits only the robot's declared
        # ``supported_control_modes``. The deploy launch sets this explicitly to match
        # the HAL it brings up. Anything but "sim" is a real robot, unset included: a
        # start prompt then waits for a person (``_may_start``).
        self.declare_parameter("hal_mode", "real")
        # Why this deploy refuses a wrapped server that drives the base itself; "" = offered.
        # The runner gets the same text and refuses the goal. Read at configure; never set, it
        # refuses on a real robot.
        self.declare_parameter("base_motion_refusal", BASE_MOTION_NOT_STATED)
        self._base_motion_refusal = BASE_MOTION_NOT_STATED
        # Grasp/place targets named by the LLM (real pick-and-place design §2.2/§2.3): the
        # seed-box padding a grounded grasp object or place surface gets — one octomap cell
        # plus the depth extrinsic's planar accuracy bound. The cell is the
        # deploy's octree resolution, which deploy_e2e passes (`_octomap_resolution`); there is
        # no standalone default (0.0 = unset), so a node launched without it on a manifest with
        # a gripper fails configure instead of padding by some other cell's size. Calibration
        # knobs: the
        # producer re-measures inside the seed, so a looser pad only widens its search, never
        # the exemption.
        self.declare_parameter("grasp_target_voxel_m", 0.0)
        self.declare_parameter("grasp_target_extrinsic_error_m", MAX_PLANAR_ERR_M)
        # Issue #418: the deploy's DeployRuntime.object_tracking (off | tracking | on).
        # Not "off": grounded declarations also carry ObjectQuery s for the Layer-2 tracker,
        # and a label several live detections carry grounds (count "all") instead of refusing.
        self.declare_parameter("object_tracking", "off")
        # The deployment's declared grasping hand: the deploy scene's grasp declaration
        # `contact_links` (`deploy_e2e` derives it from `grasp_declaration_json`). A grasp_target
        # naming no contact_links takes this hand, so the LLM never guesses which hand a learned
        # policy grasps with; unset on a multi-hand robot, such a call is refused as before.
        self.declare_parameter("grasp_contact_links", [""])
        self._robot_description: RobotDescription | None = None
        # (dispatch generation, grasp declaration, place declaration) grounded for the goal
        # about to be sent; read once by ``_send_execute_rskill_goal``.
        self._grounded_declarations: tuple[int, Any, Any] | None = None
        # locate_in_view: on-demand live-detector query — when true, offer the read-only
        # ``locate_in_view`` tool (ask a live VLM detector if an object is in the current frame, via
        # the ``/openral/perception/locate_in_view`` service). The deploy launch sets this when it
        # brings up an object detector. Default false (no hidden tool).
        self.declare_parameter("detector_available", False)
        self._detector_available: bool = (
            self.get_parameter("detector_available").get_parameter_value().bool_value
        )
        # On-demand detectors as prompt-able reasoner tools — the default on-demand locator alias
        # used when a locate_in_view call leaves ``detector`` empty
        # (e.g. "omdet_turbo-any-locator").
        # Empty = the legacy single-detector service /openral/perception/locate_in_view. Set by the
        # deploy launch to the default locator it brings up.
        self.declare_parameter("default_on_demand_detector", "")
        self._default_on_demand_detector: str = (
            self.get_parameter("default_on_demand_detector").get_parameter_value().string_value
        )
        # On-demand detectors as prompt-able reasoner tools — locate_in_view clients cached per
        # resolved service name (one per on-demand locator the reasoner has routed to), created
        # lazily.
        self._locate_in_view_clients: dict[str, Any] = {}
        # vlm rSkill kind — when true, offer the read-only ``query_scene`` tool (ask a
        # scene VLM an open-ended question about the current view, via the
        # ``/openral/perception/query_scene`` service). The deploy launch sets
        # this when it brings up a scene VLM. Default false (no hidden tool).
        self.declare_parameter("scene_query_available", False)
        self._scene_query_available: bool = (
            self.get_parameter("scene_query_available").get_parameter_value().bool_value
        )
        # Answer ``query_scene`` with the reasoner's own model on the completion camera's
        # latest frame (``describe_image``) instead of the scene-VLM service: the deploy
        # launch sets it when no scene VLM runs and the reasoner has a camera.
        self.declare_parameter("query_scene_by_reasoner", False)
        self._query_scene_by_reasoner: bool = (
            self.get_parameter("query_scene_by_reasoner").get_parameter_value().bool_value
        )
        # Cached client for the query_scene service; created lazily on first use.
        self._query_scene_client: Any = None
        # The question awaiting its answer: a tick that asks again before it lands is
        # refused (aisle m19: a heartbeat tick re-asked each question, ~12 s each).
        self._query_scene_pending: str | None = None
        # The call that holds the gate (identity: the same question can be asked again).
        self._query_scene_call: QuerySceneTool | None = None
        self._query_scene_asked_at: float = 0.0  # monotonic s of the pending question
        self._clear_hold_pub: Any = None
        # kind: reward rSkills — when true, offer the read-only ``query_task_progress`` tool
        # (ask the Robometer reward monitor for a windowed progress/success
        # assessment of the current task, via the
        # ``/openral/perception/query_task_progress`` service). The deploy launch
        # sets this when it brings up a reward monitor. Default false.
        self.declare_parameter("task_progress_available", False)
        self._task_progress_available: bool = (
            self.get_parameter("task_progress_available").get_parameter_value().bool_value
        )
        # Cached client for the query_task_progress service; created lazily.
        self._query_task_progress_client: Any = None

        # VLM-adjudicated completion §1/§3 — the active reward model's manifest (same path the
        # reward_monitor_node loads). When set, the node reads its
        # ``RewardContract`` calibration (band edges + default patience) and uses
        # it in place of the module-level system fallbacks. A bad path degrades
        # to the fallbacks (logged) rather than failing node construction.
        self._reward_contract: RewardContract | None = None
        # VLA/reward VRAM-fit pairing — the full reward manifest (not just its contract) so the
        # pre-dispatch VLA+reward VRAM check has the reward model's `min_vram_gb`.
        self._reward_manifest: RSkillManifest | None = None
        # VLA/reward VRAM-fit pairing — VLA manifests keyed by rskill_id, loaded lazily on first
        # dispatch (the palette path discards them); used for the pair fit check.
        self._manifests_by_id: dict[str, RSkillManifest] = {}
        # VLA/reward VRAM-fit pairing — total GPU VRAM (GB) for the pair fit check. The deploy may
        # pin it via the `gpu_total_vram_gb` param; else probe nvidia-smi once.
        # 0.0 = unknown → the check is skipped (cannot verify what we can't read).
        self.declare_parameter("gpu_total_vram_gb", 0.0)
        self._gpu_total_vram_gb = float(
            self.get_parameter("gpu_total_vram_gb").get_parameter_value().double_value
        )
        if self._gpu_total_vram_gb <= 0.0:
            self._gpu_total_vram_gb = _detect_gpu_total_vram_gb()
        self.declare_parameter("reward_manifest_path", "")
        reward_manifest_path = (
            self.get_parameter("reward_manifest_path").get_parameter_value().string_value
        )
        if reward_manifest_path:
            try:
                self._reward_manifest = RSkillManifest.from_yaml(reward_manifest_path)
                self._reward_contract = self._reward_manifest.reward
            except Exception as exc:  # reason: bad manifest must not block startup
                self.get_logger().warning(
                    f"reward_manifest_path={reward_manifest_path!r} failed to load "
                    f"({type(exc).__name__}: {exc}); using system-default band edges + patience",
                )
            else:
                if self._reward_contract is not None:
                    self.get_logger().info(
                        "reward calibration: success_threshold="
                        f"{self._reward_contract.success_threshold:.2f} "
                        f"check_floor={self._reward_contract.check_floor:.2f} "
                        f"default_patience_s={self._reward_contract.default_patience_s:.0f}",
                    )

        # With OpenRAL Pro installed a manifest's quantization.pro_default is what
        # loads, so the VRAM checks budget that footprint (logged below, §1.4).
        from openral_rskill.quantization_gate import pro_quantization_installed

        self._pro_quantization = pro_quantization_installed()
        # Make the pair fit check's state explicit in the logs (§1.4):
        # armed only when a reward model is active AND the GPU total is known.
        if self._reward_manifest is not None and self._gpu_total_vram_gb > 0.0:
            self.get_logger().info(
                f"VLA+reward VRAM fit check ARMED — reward="
                f"{self._reward_manifest.name!r} "
                f"({self._reward_manifest.active_min_vram_gb(pro_installed=self._pro_quantization)}"
                f" GB), pro_quantization={self._pro_quantization}, "
                f"gpu_total={self._gpu_total_vram_gb:.2f} GB",
            )
        else:
            why = (
                "no reward model active"
                if self._reward_manifest is None
                else "GPU total unreadable"
            )
            self.get_logger().info(f"VLA+reward VRAM fit check SKIPPED ({why})")

        # VLM-adjudicated completion §5 — completion-camera topic for VLM adjudication.
        # When set to a non-empty string, on_configure subscribes sensor_msgs/Image
        # on this topic (BEST_EFFORT, VOLATILE, depth=1) and caches the latest frame
        # as JPEG bytes in `_latest_completion_frame` for `_adjudicate_completion`.
        # Empty string (the default) disables the subscription (no hidden camera
        # subscription); deploy_e2e passes the manifest's primary RGB camera through
        # ``openral_core.camera_topic`` (ADR-0108).
        self.declare_parameter("completion_camera_topic", "")
        # VLM-adjudicated completion §5 — the HAL publishes LIBERO/MuJoCo frames bottom-up (the
        # topic is raw; OPENRAL_DASHBOARD_FLIP_180 flips only the dashboard thumbnail —
        # sim_sensor_bridge). Rotate the cached completion frame 180° so the VLM judges an upright
        # scene (the dashboard and the VLA apply the same flip).
        self.declare_parameter("completion_camera_flip_180", False)
        # VLM-adjudicated completion §5 — reject a completion frame older than this many seconds (a
        # stale frame from a prior attempt would make the VLM judge the wrong
        # scene → false verdict). 0 disables the guard. Frames stream continuously
        # on real hardware; in deploy-sim the sim-clock is frozen during verify so
        # the end-of-execution frame reads age≈0.
        self.declare_parameter("completion_frame_max_age_s", 2.0)

        # VLM-adjudicated completion §5 — tool-use client handle (mirrors the one held by
        # ReasonerCore) so the completion gate can call describe_image without reaching into the
        # core. Set in on_configure; cleared in on_cleanup.
        self._tool_use_client: ToolUseClient | None = None
        # Latest completion frame as JPEG bytes; None until the first camera message.
        self._latest_completion_frame: bytes | None = None
        # ROS-clock receipt time of the cached frame (for the freshness guard).
        self._latest_completion_frame_time: Time | None = None
        # Cached at on_configure from the params above.
        self._completion_flip_180: bool = False
        self._completion_frame_max_age_s: float = 0.0

        # Populated by on_configure.
        self._renderer: ContextRenderer = ContextRenderer(now_ns=self._now_ns)
        self._world_state_msg: Any = None
        self._core: ReasonerCore | None = None
        # Log a `retry_cap` suppression only ONCE per streak — without this it
        # re-warns every heartbeat tick and floods the log. Cleared the moment a
        # non-retry_cap tick happens (a different tool, a dispatch, an error, or
        # a new operator prompt that resets the streak).
        self._retry_cap_warned: bool = False
        # Reasoner playbooks + self-maintained memory, Phase 3 — the rendered `## PLAYBOOKS`
        # system-prompt block, collected from installed capability-matched playbook rSkills at seed
        # time.
        self._playbooks_block: str = ""
        # Reasoner playbooks + self-maintained memory §3 — the self-maintained MEMORY.md store
        # (Phase 4b read path: loaded at configure + rendered as the `## MEMORY` context block;
        # Phase 4c write path: `memory_write` edits + `memory_search` archival recall). The archive
        # is the append-only log of superseded/deleted entries that left the live file (MemGPT
        # recall storage); persisted as `<MEMORY.md>.archive.jsonl`.
        self._memory_store: MemoryStore | None = None
        self._memory_md_path: pathlib.Path | None = None
        self._memory_archive: list[MemoryEntry] = []
        self._palette: ToolPalette = palette or ToolPalette(execute_rskill_ids=frozenset())
        # Active object search — offer the read-only query tools only when a backend is wired.
        if spatial_memory is not None and not self._palette.spatial_memory_available:
            self._palette = self._palette.model_copy(update={"spatial_memory_available": True})
        self._tick_timer: Any = None
        self._liveness_timer: Any = None
        # _check_liveness's clocks (monotonic s): the in-flight goal it times, when it saw
        # the runner leave, and when the operator wait and the safety latch began.
        self._liveness_goal: tuple[bytes, float] | None = None
        self._runner_gone_since: float | None = None
        # (what was said to the operator, monotonic s the wait on it started)
        self._operator_wait_since: tuple[str, float] | None = None
        self._latched_since: float | None = None
        self._prompt_pub: Any = None
        # EmitPromptTool publishers keyed by target topic (beyond the standing
        # /openral/prompt cascade publisher), created lazily per topic.
        self._emit_prompt_pubs: dict[str, Any] = {}
        self._failure_pub: Any = None  # /openral/failure/rskill
        # Single-flight tick trampoline — several dispatch/verify handlers
        # force a follow-up tick synchronously; running it *nested* inside the
        # in-flight tick stacks blocking LLM calls on the executor thread and
        # recurses _on_tick → _dispatch → _on_tick. The trampoline queues the
        # strongest requested (force, tier) instead and replays it after the
        # outer tick returns — same semantics, flat stack, one LLM call at a
        # time.
        self._tick_in_flight: bool = False
        # (force, tier, triggers) of the tick coalesced while one is in flight.
        self._queued_tick: tuple[bool, str, tuple[str, ...]] | None = None
        # Every _on_tick request, and every reward-verify query issued: the
        # execute_rskill result handler forces a tick only when neither moved.
        self._tick_requests: int = 0
        self._verify_queries: int = 0
        # One operator hand-off per run of LLM failures (cleared on the next good call).
        self._llm_handoff_sent: bool = False
        # Monotonic time of the last Tier-A tick a safety FailureTrigger forced
        # (pairs a kernel stop with its SafetyStatus latch, ``_on_safety_status``).
        self._last_safety_failure_tick_s: float = -float("inf")
        # ADR-0140: the kernel's stop count, so a release the HAL and runner refuse (granted
        # before a newer latched stop) does not clear the reasoner's e-stop context either.
        from openral_core.stop_epoch import StopEpochGate

        self._stop_gate = StopEpochGate()
        # Consecutive queued-tick replays (backstop counter for the
        # trampoline; reset whenever a tick finishes with nothing queued).
        self._tick_replays: int = 0
        # Async LLM phase (#21): the blocking select_tool / describe_image
        # round-trips run on this single worker so the rclpy executor stays
        # free for goal results, patience timers, and Tier-A preemptions.
        # One worker = one outstanding LLM call, preserving the trampoline's
        # single-flight semantics. Built in on_configure, torn down in
        # on_cleanup / on_shutdown / destroy_node.
        self._llm_pool: ThreadPoolExecutor | None = None
        # Separate single worker for the VLM completion gate (describe_image)
        # so a Tier-A tick's select_tool is never queued behind an in-flight
        # adjudication call (both can run for the full LLM timeout budget).
        self._vlm_pool: ThreadPoolExecutor | None = None
        # Marshals worker completions back onto the executor thread: the
        # worker appends a callable and triggers the guard condition, whose
        # callback drains the inbox on the next executor spin.
        self._executor_inbox: deque[Callable[[], None]] = deque()
        self._inbox_guard: Any = None
        # Serializes a worker's read-then-trigger of ``_inbox_guard`` against
        # teardown dropping it, so a worker can never trigger a guard whose
        # destruction was already requested (rclpy ``InvalidHandle``, #381).
        self._inbox_guard_lock = threading.Lock()
        # Bumped on deactivate/cleanup so an LLM round-trip that lands after
        # a lifecycle transition is dropped instead of dispatching onto a
        # stopped node.
        self._llm_generation: int = 0
        # True only between on_activate and on_deactivate/shutdown. Prompt and
        # failure callbacks stay subscribed while inactive, so `_on_tick` checks
        # this before starting any pass that could dispatch.
        self._is_active: bool = False
        # An execute_rskill goal is being dispatched or is running (covers the
        # send→accept window `_active_rskill_goal` cannot). Gates a second
        # dispatch: the runner serves one goal at a time, and a forced tick
        # mid-execution would otherwise double-dispatch blind.
        self._rskill_inflight: bool = False
        self._active_dispatch_identity: tuple[str, str | None] | None = None
        self._active_dispatch_task_id: str | None = None
        self._active_dispatch_mission_generation: int | None = None
        self._mission_generation: int = 0
        # Set while a dispatch waits for /openral/execute_rskill (monotonic s),
        # and the one-shot timer that re-probes for it.
        self._execute_server_wait_deadline: float | None = None
        self._execute_server_retry_timer: Any = None
        # Re-seeds the palette when /openral/policy_state gains or loses its publisher, armed
        # while a `use_world_state_policy_state` skill is capability-matched (#474). The
        # flag is the presence the last seed decided on.
        self._policy_state_watch: Any = None
        self._policy_state_published_at_seed = False
        # Dispatch-phase watchdog: bounds the send→goal-response window the
        # busy latch opens. rclpy futures never time out on their own, so a
        # runner (or VRAM peer) that dies AFTER the readiness probe but before
        # its response leaves the latch set forever — wedging all future
        # dispatches. One-shot timer armed with the latch, cancelled when the
        # goal response arrives (any outcome); its callback releases the latch
        # and emits a KIND_CONTROLLER FailureTrigger so the ladder handles it.
        self._dispatch_watchdog: Any = None  # rclpy Timer
        # The send_goal_async future of the current dispatch (None during the
        # peer-eviction phase / when idle). The watchdog checks .done() before
        # declaring a wedge so a merely-starved executor (issue #21: callbacks
        # observed ~70 s late) is not misread as a dead runner.
        self._dispatch_send_future: Any = None
        # A watchdog expiry invalidates its generation before releasing the
        # busy latch, so late callbacks cannot mutate a newer dispatch.
        self._dispatch_generation: int = 0
        self._active_dispatch_generation: int | None = None
        # ``OperatorHold.generation`` when the active dispatch was decided.
        self._active_dispatch_hold: int = 0
        # rskill_id of the VLA the runner most recently ACCEPTED (and keeps
        # warm after the goal ends). The live free-VRAM probe skips a
        # re-dispatch of this exact skill: the resident policy's own VRAM is
        # why free is low, and re-dispatching it needs ~0 new VRAM — probing
        # would falsely refuse every large-VLA dispatch after the first.
        # The runner's preload is taken as resident (its weights are why free VRAM reads
        # low) until the runner's heartbeat reports that preload failed
        # (`_on_runner_diagnostics`): then the next dispatch pays a cold load the probe
        # must judge.
        self._preloaded_rskill_id: str | None = (
            str(self.get_parameter("preloaded_rskill_id").value).strip() or None
        )
        self._preload_failed = False
        self._resident_vla_id: str | None = self._preloaded_rskill_id
        # Whether an accepted goal (not the launch-time preload) made it resident.
        self._resident_by_dispatch = False
        # monotonic() of the last operator-visible feedback WARNING (throttle).
        self._last_feedback_warn_s: float = -float("inf")
        # Crash-safe ladder persistence (`ladder_state_path` param): the
        # snapshot file, or None when persistence is disabled.
        self._ladder_state_path: pathlib.Path | None = None
        self._start_record: StartRecord | None = None
        self._safety_status_at_s: float | None = None  # monotonic; None: none seen
        # A real robot's start prompt that came before the kernel's first status.
        self._early_start_prompt: Any = None
        self._safety_status_sub: Any = None  # rclpy Subscription, untyped
        self._estop_sub: Any = None  # rclpy Subscription, untyped
        self._estop_heard_at_s: float | None = None  # time.monotonic()
        self._ended_clean_at_s: float | None = None  # ``note_clean_end`` said so, and when
        # A spent object-query recovery budget stays stopped across ticks and restarts
        # until a genuine operator goal replaces the mission.
        self._object_query_blocked_task_id: str | None = None
        # (mission generation, task id) whose last dispatch SUCCEEDED with no reward
        # monitor to judge it: an operator prompt then starts a new goal instead of
        # being an aside the finished task resumes after. Cleared by the next dispatch.
        self._unverified_success: tuple[int, str] | None = None
        # The dispatched skill's completes_task_on_success, captured at dispatch so a
        # palette refresh while the goal runs cannot change how its result settles.
        self._active_dispatch_completes_task: bool | None = None
        self._object_query_recovery_pending: bool = False
        self._active_object_query_invocation_id: str | None = None
        # Reward verdicts still pending for successful dispatches, per (mission generation,
        # task id): until one lands it may still be a failure, so the object-query budget
        # counts it.
        self._pending_success_verdicts: Counter[tuple[int, str]] = Counter()
        self._execute_rskill_client: Any = None  # rclpy.action.ActionClient
        # Lifecycle clients are cached per target node — one
        # ``<node>/change_state`` client per peer.
        self._lifecycle_clients: dict[str, Any] = {}
        # Single-resident-skill VRAM eviction — GPU lifecycle peers to free before a VLA dispatch
        # (read from ``vram_lifecycle_peers`` at configure) and the subset actually deactivated for
        # the in-flight skill (reactivated on its result).
        self._vram_lifecycle_peers: list[str] = []
        self._vram_refused_rskill_ids: frozenset[str] = frozenset()
        # The robot's curated rSkill list (OPENRAL_RSKILLS, an openral.com account setting):
        # every palette build admits only these actuating skills. None: no restriction.
        self._allowed_rskill_ids: frozenset[str] | None = allowed_rskills_from_env()
        # Its actuating ids (``_log_allowed_rskills``), the set ``## RSKILLS`` shows.
        self._declared_actuating: frozenset[str] | None = self._allowed_rskill_ids
        # rSkills retired after a permanent failure (id → reason, e.g. gpu_out_of_memory).
        # Every palette build leaves them out (``set_palette``), so a re-seed — configure,
        # /openral/skill_registry_changed, a policy-state publisher change — does not bring
        # them back; only the operator's /openral/readmit_rskills (or a new deploy) does,
        # except that a registry change lifts a config-error one (``_REGISTRY_CHANGE_LIFTS``).
        self._retired_rskills: dict[str, str] = {}
        # The last seed's robot description and admitted manifests, for the dashboard
        # manifest re-emitted on a retire or a re-admit. None until a seed ran.
        self._manifest_inputs: tuple[RobotDescription, list[RSkillManifest]] | None = None
        # Bumped by every ``set_palette``: a re-admit checks a re-seed really ran.
        self._palette_builds = 0
        self._rskills_block_logged: str | None = None
        self._readmit_srv: Any = None  # reason: rclpy.service.Service is untyped
        self._deactivated_vram_peers: list[str] = []
        # Pending skill-goal deadline timers, keyed by goal-uuid bytes so
        # the result callback can cancel the deadline timer when the
        # action server returns before deadline_s elapses.
        self._pending_skill_deadlines: dict[bytes, Any] = {}
        # VLM-adjudicated completion §2 — the in-flight execute_rskill goal so a reward-watcher
        # wake can cancel it (stop the VLA now, verify on the reward signal,
        # not at the deadline clock). Tuple of (goal_handle, call, traceparent);
        # set on goal-accept, cleared on the terminal result. ``cancel_reason``
        # is ``"reward"`` while a reward-driven cancel is in flight so the
        # canceled result re-enters the verify gate (vs an operator/estop
        # cancel, which stays a no-op).
        self._active_rskill_goal: tuple[Any, ExecuteRskillTool, str | None] | None = None
        self._rskill_cancel_reason: str | None = None
        self._dispatched_calls: list[Any] = []  # for tests/observability

    # ── lifecycle transitions ───────────────────────────────────────────────

    @log_lifecycle_errors
    def on_configure(  # noqa: PLR0912, PLR0915  # reason: linear lifecycle setup — declare params, build the tool-use client, and open each gated subscriber in sequence; splitting hurts readability
        self, state: LifecycleState
    ) -> TransitionCallbackReturn:
        """Build the tool-use client + subscribers; no ticking yet."""
        del state
        self._parameters_fixed = True
        commercial_deployment_from_env()  # neither yes nor no: refused, not an empty palette
        if (
            IDLPromptStamped is None
            or IDLFailureTrigger is None
            or IDLWorldStateStamped is None
            or IDLExecuteRskill is None
        ):
            self.get_logger().error(
                "openral_msgs not on PYTHONPATH — colcon-build openral_msgs and source install/",
            )
            return TransitionCallbackReturn.FAILURE
        if IDLChangeState is None or IDLTransition is None:
            self.get_logger().error(
                "lifecycle_msgs not on PYTHONPATH — source the ROS 2 install first",
            )
            return TransitionCallbackReturn.FAILURE

        # Load the grasp/place grounding context first: a deploy that can ground a grasp
        # target but lacks the voxel resolution fails here, once, before any resource is
        # opened -- not per tool call, where it would burn the LLM's replanning ladder.
        # Its ROSConfigError reaches ``log_lifecycle_errors``: logged, configure FAILURE.
        self._load_grounding_context()
        self._base_motion_refusal = str(self.get_parameter("base_motion_refusal").value)
        if self._base_motion_refusal == BASE_MOTION_NOT_STATED and (
            self.get_parameter("hal_mode").value == "sim"
        ):
            self._base_motion_refusal = ""
        # The spatial memory too: a malformed nav_goals_json raises ROSConfigError here,
        # before any subscription or client exists, so a retried configure duplicates none.
        self._maybe_load_spatial_memory()

        try:
            client = self._injected_client or build_tool_use_client_from_env()
            # Small models get a mission-ranked top-k of the skills per tick (#494).
            # Resolved here, before any pool / subscription / sidecar boot exists, so
            # a bad OPENRAL_REASONER_MAX_SKILL_TOOLS fails configure without leaking.
            max_skill_tools = resolve_max_skill_tools(client)
        except ROSConfigError as exc:
            self.get_logger().error(f"on_configure: {exc}")
            return TransitionCallbackReturn.FAILURE

        # VLM-adjudicated completion §5 — hold the client on the node so the VLM adjudication gate
        # can call describe_image without reaching into ReasonerCore internals.
        self._tool_use_client = client

        # Async LLM phase (#21) — single worker for the blocking LLM/VLM
        # round-trips + guard condition to marshal completions back onto the
        # executor thread.
        self._llm_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="reasoner-llm")
        self._vlm_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="reasoner-vlm")
        self._inbox_guard = self.create_guard_condition(self._drain_executor_inbox)

        # Start a managed LLM sidecar NOW rather than lazily on the first tick, so a Cosmos 3
        # Edge local vLLM boot (venv provision + ~9 GB download on a cold host) overlaps with
        # the minutes of unrelated bringup work (HAL on_configure, MuJoCo, camera first-frame
        # gating) instead of blocking the first operator decision. Runs on the LLM pool so
        # on_configure still returns promptly; cloud clients expose no ``warm`` and are
        # untouched. Failure is non-fatal — the lazy path in ``select_tool`` is still the
        # source of truth and reports the real error when it matters.
        self._submit_client_warmup(client)

        # NOTE: ``self._core`` is built *after* the palette seed below, so the
        # robot-context system prompt (option B) reflects the capabilities
        # loaded from ``robot_yaml``. Nothing between here and then dispatches
        # a tick (callbacks only run once the executor spins, after configure
        # returns), so the late construction is safe.

        self.create_subscription(
            IDLWorldStateStamped,
            "/openral/world_state_slow",
            self._on_world_state,
            _QOS_WORLD_STATE,
        )
        for source in _FAILURE_SOURCES:
            topic = f"/openral/failure/{source}"
            self.create_subscription(
                IDLFailureTrigger,
                topic,
                lambda msg, _source=source: self._on_failure(_source, msg),
                _QOS_FAILURE,
            )
        for kind in _PERCEPTION_KINDS:
            topic = f"/openral/perception/{kind}"
            self.create_subscription(
                IDLPromptStamped,
                topic,
                lambda msg, _kind=kind: self._on_perception(_kind, msg),
                _QOS_PERCEPTION,
            )
        self.create_subscription(
            IDLPromptStamped,
            "/openral/prompt",
            self._on_prompt,
            _QOS_PROMPT,
        )
        # Recovery signal: the operator cleared the safety e-stop (published by
        # the kernel on a reset it accepts, ADR-0140; the topic the HAL + runner un-latch on). The
        # reasoner is otherwise BLIND to the clear — the e-stop abort stays in its
        # failure context, so after a reset it keeps refusing to retry ("please
        # clear the e-stop") instead of re-dispatching. On clear, drop that stale
        # failure context so the next operator prompt starts fresh. QoS matches
        # the estop publishers (RELIABLE / VOLATILE / depth 10).
        _estop_qos = QoSProfile(
            reliability=QoSReliabilityPolicy.RELIABLE,
            durability=QoSDurabilityPolicy.VOLATILE,
            depth=10,
        )
        # Only for the start record: the kernel says when the robot is stopped, but one that is
        # ending exits with a stop still in its queue (``note_clean_end``).
        if IDLEmpty is not None:
            self._estop_sub = self.create_subscription(
                IDLEmpty,
                "/openral/estop",
                lambda _msg: self._note_estop(),
                _estop_qos,
            )
        self.create_subscription(
            IDLEstopCleared,
            "/openral/estop_cleared",
            self._on_estop_cleared,
            _estop_qos,
        )

        # VLM-adjudicated completion §5 — completion-camera subscription (BEST_EFFORT sensor QoS).
        # sensor_msgs/Image ships with every ROS 2 install but is gated like
        # nav_msgs above so a stripped environment degrades to "no frame cache"
        # instead of failing configure. An empty topic param disables the sub.
        completion_camera_topic = (
            self.get_parameter("completion_camera_topic").get_parameter_value().string_value
        )
        self._completion_flip_180 = (
            self.get_parameter("completion_camera_flip_180").get_parameter_value().bool_value
        )
        self._completion_frame_max_age_s = (
            self.get_parameter("completion_frame_max_age_s").get_parameter_value().double_value
        )
        if completion_camera_topic:
            try:
                from sensor_msgs.msg import (
                    Image as _IDLImage,  # reason: ROS IDL import gated like the others above
                )
            except ImportError:
                self.get_logger().warning(
                    "sensor_msgs is unavailable; completion-camera adjudication disabled"
                )
            else:
                self.create_subscription(
                    _IDLImage,
                    completion_camera_topic,
                    self._on_completion_camera,
                    _QOS_COMPLETION_CAMERA,
                )
                self.get_logger().info(
                    f"on_configure: completion-camera subscribed on {completion_camera_topic!r}"
                )

        # Occupancy-grid-refined approach phase — latched occupancy grid for approach refinement.
        # nav_msgs ships with every ROS 2 base install, but gate like the
        # other IDL imports so a stripped environment degrades to "no grid"
        # instead of failing configure.
        map_topic = self.get_parameter("occupancy_map_topic").get_parameter_value().string_value
        if map_topic:
            try:
                from nav_msgs.msg import (
                    OccupancyGrid,  # reason: ROS IDL import gated like the others above
                )
            except ImportError:
                self.get_logger().warning(
                    "nav_msgs is unavailable; occupancy-grid approach refinement disabled"
                )
            else:
                self.create_subscription(OccupancyGrid, map_topic, self._on_map, _QOS_MAP)

        # Latched safety state (ADR-0096). Read-only: the reasoner never clears or
        # weakens a stop; it only needs to know one is latched so it stops
        # planning motion and hands the situation to the operator.
        if IDLSafetyStatus is not None:
            self._safety_status_sub = self.create_subscription(
                IDLSafetyStatus,
                "/openral/safety_status",
                self._on_safety_status,
                _QOS_SAFETY_STATUS,
            )

        # The runner's heartbeat reports a failed preload (see `_on_runner_diagnostics`).
        if self._preloaded_rskill_id is not None:
            try:
                from diagnostic_msgs.msg import DiagnosticArray
            except ImportError:
                self.get_logger().warning(
                    "diagnostic_msgs is unavailable; a failed runner preload is not detected"
                )
            else:
                self.create_subscription(
                    DiagnosticArray, "/diagnostics", self._on_runner_diagnostics, 10
                )

        # Palette is rebuilt on every
        # /openral/skill_registry_changed event (fired by the
        # deploy launch, not by the CLI). Empty payload — the topic is
        # the signal. std_msgs/Empty may be absent on hosts without
        # a sourced ROS install; that's the same gate as the IDL
        # imports above, so we re-check here.
        if IDLEmpty is not None:
            self.create_subscription(
                IDLEmpty,
                "/openral/skill_registry_changed",
                self._on_skill_registry_changed,
                _QOS_REGISTRY_CHANGED,
            )
        # The operator's "GPU memory freed, re-admit": lifts every retirement and re-seeds.
        if IDLTrigger is not None and self._readmit_srv is None:
            self._readmit_srv = self.create_service(
                IDLTrigger, READMIT_RSKILLS_SERVICE, self._on_readmit_rskills
            )

        # Publisher for EmitPromptTool dispatch.
        self._prompt_pub = self.create_publisher(
            IDLPromptStamped,
            "/openral/prompt",
            _QOS_PROMPT,
        )
        # ClearHoldTool's, made now: one made on first use drops that first message
        # (VOLATILE, the tracker not yet matched).
        if self._clear_hold_pub is None and IDLString is not None:
            self._clear_hold_pub = self.create_publisher(
                IDLString, "/openral/object_tracker/clear_hold", 10
            )

        # FailureTrigger publisher on /openral/failure/rskill — the
        # reasoner is the consumer of skill outcomes, so failed
        # ExecuteSkill goals are reported under the rskill-source bus
        # (kind=KIND_CONTROLLER for rejection/abort, kind=KIND_TIMEOUT
        # for deadline_s expiry). QoS matches the failure-bus profile.
        # The `rskill` suffix replaced `skill` on 2026-05-25 (reasoner+supervisor
        # design amendment §5).
        self._failure_pub = self.create_publisher(
            IDLFailureTrigger,
            "/openral/failure/rskill",
            _QOS_FAILURE,
        )

        # 2026-06-29 — reward monitor's active-task signal. Published with the exact
        # instruction the VLA is running on each execute_rskill dispatch, and empty
        # on its result. The reward leg only scores while non-empty (the user's
        # "reward only runs when the VLA runs") AND scores against THAT instruction,
        # not the collective mission goal (so a single-object pick is judged as the
        # single-object task the policy is actually doing). RELIABLE +
        # TRANSIENT_LOCAL so a late-joining monitor sees the latest state. None when
        # std_msgs is unavailable (degrades to no gate / monitor's default task).
        self._reward_active_pub = (
            self.create_publisher(
                IDLString,
                "/openral/reward/active_task",
                QoSProfile(
                    history=QoSHistoryPolicy.KEEP_LAST,
                    depth=1,
                    reliability=QoSReliabilityPolicy.RELIABLE,
                    durability=QoSDurabilityPolicy.TRANSIENT_LOCAL,
                ),
            )
            if IDLString is not None
            else None
        )

        # ExecuteRskill action client (F1 rskill_runner_node server). The
        # client is opened in on_configure so wait_for_server can pre-
        # negotiate without paying connect cost on the dispatch path. The
        # type + topic were renamed skill→rskill in #262; the runner serves
        # `/openral/execute_rskill`.
        from rclpy.action import ActionClient

        self._execute_rskill_client = ActionClient(
            self,
            IDLExecuteRskill,
            "/openral/execute_rskill",
        )

        self._maybe_load_memory()
        self._maybe_restore_ladder_state()
        record = self.get_parameter("start_record_file").get_parameter_value().string_value
        self._start_record = StartRecord(record) if record else None
        if self._start_record is not None:
            try:
                self._start_record.reopen()
            except OSError as exc:
                self.get_logger().warning(f"start record: {exc}; a start prompt will wait")
                self._start_record = None

        # Single-resident-skill VRAM eviction — GPU lifecycle peers to deactivate before a VLA
        # dispatch and reactivate after (the object detector is the canonical one). Read
        # unconditionally so it is honoured regardless of whether the palette seed path runs. Empty
        # entries skipped.
        self._vram_lifecycle_peers = [
            p
            for p in self.get_parameter("vram_lifecycle_peers")
            .get_parameter_value()
            .string_array_value
            if p
        ]
        self._vram_refused_rskill_ids = frozenset(
            p
            for p in self.get_parameter("vram_refused_rskill_ids")
            .get_parameter_value()
            .string_array_value
            if p
        )

        # Seed the palette from the `rskills/` search paths + the
        # robot's manifest if both ROS parameters are set. This lets a
        # demo launch ship with a populated palette out of the box;
        # without it the palette stays empty until
        # `/openral/skill_registry_changed` fires.
        self._maybe_seed_palette_from_search_paths()

        # Option B (reasoner+supervisor design F4): give the reasoner LLM standing knowledge of
        # the body it drives. ``self._robot_capabilities`` is now finalised
        # (from the constructor or the ``robot_yaml`` loaded during the seed),
        # so the system prompt carries a ``## THIS ROBOT`` block; ``None``
        # leaves the robot-agnostic brief unchanged. The base brief honours
        # the ``OPENRAL_REASONER_SYSTEM_PROMPT`` deployment override.
        base_prompt = resolve_reasoner_system_prompt(self._robot_capabilities)
        # Reasoner playbooks, Phase 3 — append installed playbooks (empty block = no-op).
        system_prompt = (
            f"{base_prompt}\n\n{self._playbooks_block}" if self._playbooks_block else base_prompt
        )
        notes = str(self.get_parameter("reasoner_notes").value).strip()
        if notes:
            system_prompt = f"{system_prompt}\n\n## OPERATOR NOTES\n{notes}"
        self._core = ReasonerCore(
            client=client,
            system_prompt=system_prompt,
            max_skill_tools=max_skill_tools,
        )

        # Re-applies ## RSKILLS to the renderer on_cleanup recreated, also on the paths
        # that never re-seed (no search paths).
        self.set_palette(self._palette)
        self.get_logger().info(
            f"on_configure: reasoner ready at {self._tick_hz} Hz "
            f"({len(self._palette.execute_rskill_ids)} skills in palette; "
            f"offered per tick: {max_skill_tools or 'all'})",
        )
        return TransitionCallbackReturn.SUCCESS

    def _load_grounding_context(self) -> None:
        """Load the robot manifest that grasp/place target grounding reads.

        Failure is non-fatal and logged: an ``ExecuteRskillTool`` that names a target is
        then refused at dispatch.

        Raises:
            ROSConfigError: The manifest loaded and declares a gripper, so the LLM can name
                a ``grasp_target`` (every ``ExecuteRskillTool`` offers it), but
                ``grasp_target_voxel_m`` is unset -- grounding would refuse every call.
        """
        robot_yaml = self.get_parameter("robot_yaml").get_parameter_value().string_value
        if not robot_yaml:
            return
        try:
            self._robot_description = RobotDescription.from_yaml(robot_yaml)
        except (OSError, ValueError, ROSConfigError) as exc:
            self.get_logger().warning(f"grasp/place target grounding unavailable: {exc!s}")
            return
        self._renderer.set_robot_model(
            render_robot_self_model(self._robot_description),
            base_frame=self._robot_description.base_frame,
        )
        declared = self._declared_grasp_hand()
        hands = gripper_hands(self._robot_description)
        if declared and not any(
            set(declared) == ({h} if isinstance(h, str) else set(h)) for h in hands
        ):
            raise ROSConfigError(
                f"grasp_contact_links {list(declared)} are not all the gripper links of one "
                f"hand of robot {self._robot_description.name!r} (hands: {list(hands)}); the "
                "deploy scene's grasp declaration names another robot's hand."
            )
        voxel_m = self.get_parameter("grasp_target_voxel_m").get_parameter_value().double_value
        if voxel_m <= 0.0 and gripper_hands(self._robot_description):
            raise ROSConfigError(
                f"robot {self._robot_description.name!r} has a gripper, so the reasoner can "
                "ground grasp targets, but grasp_target_voxel_m is unset; pass the deploy's "
                "octree resolution (deploy_e2e does)."
            )

    def _ground_targets(self, call: ExecuteRskillTool) -> tuple[Any, Any]:
        """Ground the call's named grasp/place targets into goal declarations.

        The reasoner names, perception grounds, the producer measures (real pick-and-place
        design §2.2/§2.3): each seed box comes from the recalled memory node (``object_id`` /
        ``place_node_id``) or the one live lifted detection on ``/openral/world_state_slow``
        (``WorldState.detected_objects``) carrying the label. Neither declaration carries a
        ``region``; nothing about the cell is predeclared.

        Raises:
            ROSReasonerInvalidPlan: A named target does not ground (see
                ``openral_reasoner.grounding``).
        """
        grasp: Any = None
        place: Any = None
        if call.grasp_target is None and call.place_target is None:
            return grasp, place
        if self._robot_description is None:
            raise ROSReasonerInvalidPlan(
                "grasp_target / place_target need the robot manifest (robot_yaml), which is "
                "not loaded."
            )
        patience_s = self._effective_patience_s(call)
        live: list[Any] = []
        if self._world_state_msg is not None:
            from openral_world_state_ros.lifecycle_node import world_state_from_idl

            try:
                live = list(world_state_from_idl(self._world_state_msg).detected_objects)
            except (ValueError, TypeError) as exc:
                raise ROSReasonerInvalidPlan(
                    f"the latest world state does not decode: {exc!s}"
                ) from exc
        voxel_m = self.get_parameter("grasp_target_voxel_m").get_parameter_value().double_value
        if voxel_m <= 0.0:
            # on_configure refuses a gripper manifest without it; a gripperless one may
            # still name a place surface, which needs the cell too.
            raise ROSReasonerInvalidPlan(
                "target grounding needs grasp_target_voxel_m (the deploy's octree resolution)."
            )
        pad_m = (
            voxel_m
            + self.get_parameter("grasp_target_extrinsic_error_m")
            .get_parameter_value()
            .double_value
        )
        scene_graph = (
            self._spatial_memory.to_scene_graph() if self._spatial_memory is not None else None
        )
        base_frame = self._robot_description.base_frame
        tracking = self._object_tracking_on()
        if call.grasp_target is not None:
            grasp = ground_grasp_target(
                call.grasp_target,
                live_objects=live,
                scene_graph=scene_graph,
                base_frame=base_frame,
                default_contact_links=gripper_hands(self._robot_description),
                patience_s=patience_s,
                pad_m=pad_m,
                object_tracking=tracking,
                declared_hand=self._declared_grasp_hand(),
            )
            if tracking:
                hand = hand_joint(self._robot_description, grasp.contact_links)
                grasp = grasp.model_copy(
                    update={
                        "target_queries": tuple(
                            q.model_copy(update={"hand": hand}) for q in grasp.target_queries
                        )
                    }
                )
        if call.place_target is not None:
            place = ground_place_target(
                call.place_target,
                live_objects=live,
                scene_graph=scene_graph,
                base_frame=base_frame,
                patience_s=patience_s,
                pad_m=pad_m,
                object_tracking=tracking,
            )
        return grasp, place

    def _submit_client_warmup(self, client: object) -> None:
        """Kick a managed LLM sidecar's boot onto the LLM pool, if it has one.

        No-op for clients without a ``warm()`` — every cloud provider.
        Runs off the executor thread so ``on_configure`` returns promptly
        and the lifecycle transition is not held open by a model load.

        A failure here is not the deploy's problem: the lazy path in
        ``select_tool`` still owns whether the server is usable and
        surfaces the real error where an operator can act on it. Logging at
        warning keeps a silent sidecar failure visible during bringup
        rather than only at the first tick.
        """
        warm = getattr(client, "warm", None)
        if not callable(warm):
            return

        def _run() -> None:
            try:
                warm()
            except Exception as exc:  # reason: pre-warm is an optimisation, never a gate
                self.get_logger().warning(f"on_configure: LLM sidecar pre-warm failed: {exc!s}")

        assert self._llm_pool is not None  # built just before, in on_configure
        self._llm_pool.submit(_run)

    @log_lifecycle_errors
    def on_activate(self, state: LifecycleState) -> TransitionCallbackReturn:
        """Arm the periodic tick timer."""
        del state
        tick_hz = float(self.get_parameter("tick_hz").value)
        if tick_hz <= 0:
            self.get_logger().error(f"on_activate: tick_hz must be > 0; got {tick_hz!r}")
            return TransitionCallbackReturn.FAILURE
        self._tick_hz = tick_hz
        # On the steady clock, not the node's (sim time in a sim): a /clock that stops (the
        # sim or its HAL died) must not stop the ticks and the checks that notice it.
        self._tick_timer = self.create_timer(1.0 / tick_hz, self._on_tick, clock=_STEADY_CLOCK)
        self._liveness_timer = self.create_timer(1.0, self._check_liveness, clock=_STEADY_CLOCK)
        self._is_active = True
        if self._renderer.operator_hold.releasable:
            self._ask_operator_to_resume("I was switched on with an unfinished mission.")
        self.get_logger().info("on_activate: ticking")
        return TransitionCallbackReturn.SUCCESS

    @log_lifecycle_errors
    def on_deactivate(self, state: LifecycleState) -> TransitionCallbackReturn:
        """Stop the tick timer (subscriptions remain attached)."""
        del state
        # First: a prompt/failure callback landing after this point must not
        # start a fresh tick (it would capture the bumped generation below).
        self._is_active = False
        self._early_start_prompt = None
        if self._tick_timer is not None:
            self._tick_timer.cancel()
            self._tick_timer = None
        if self._liveness_timer is not None:
            self._liveness_timer.cancel()
            self._liveness_timer = None
        # Drop any in-flight async LLM round-trip: its completion callback
        # compares generations and discards itself instead of dispatching
        # onto a deactivated node (the pre-async design could not be
        # mid-tick across a lifecycle transition; this preserves that).
        self._llm_generation += 1
        self._query_scene_pending = None  # its answer is discarded with the generation
        self._query_scene_call = None
        self._tick_in_flight = False
        self._queued_tick = None
        self._tick_replays = 0
        # A dispatch waiting for the runner must not fire on a deactivated node.
        self._abandon_execute_server_wait()
        # Whoever switched it off did not say to go on with the mission on the next activate.
        mission = self._renderer.mission
        if mission is not None and mission.active() is not None:
            self._renderer.operator_hold.arm()
        self.get_logger().info("on_deactivate: stopped")
        return TransitionCallbackReturn.SUCCESS

    @log_lifecycle_errors
    def on_cleanup(self, state: LifecycleState) -> TransitionCallbackReturn:
        """Drop state; subscriptions are auto-cleaned by rclpy."""
        del state
        self._core = None
        self._occupancy_grid = None
        self._safety_status_at_s = None
        self._early_start_prompt = None
        self._renderer = ContextRenderer(now_ns=self._now_ns)
        # Drop the spatial memory this node built; a re-configure rebuilds it from the
        # parameters instead of mistaking it for an injected backend.
        self._spatial_memory = self._injected_spatial_memory
        self._spatial_memory_writer = None
        self._spatial_places_only = False
        # The batch stamp belongs to the memory session just dropped.
        self._latest_batch_ns = None
        self._palette = self._palette.model_copy(
            update={
                "spatial_memory_available": self._spatial_memory is not None,
                "places_only": False,
            }
        )
        # VLM-adjudicated completion §5 — clear the VLM client handle and frame cache on cleanup.
        self._tool_use_client = None
        self._latest_completion_frame = None
        for timer in list(self._pending_skill_deadlines.values()):
            with contextlib.suppress(Exception):
                timer.cancel()
        self._pending_skill_deadlines.clear()
        self._abandon_execute_server_wait()
        self._cancel_policy_state_watch()
        if self._readmit_srv is not None:
            self.destroy_service(self._readmit_srv)
            self._readmit_srv = None
        if self._execute_rskill_client is not None:
            self._execute_rskill_client.destroy()
            self._execute_rskill_client = None
        self._lifecycle_clients.clear()
        for publisher in self._emit_prompt_pubs.values():
            self.destroy_publisher(publisher)
        self._emit_prompt_pubs.clear()
        self._locate_in_view_clients.clear()
        self._query_scene_client = None
        self._query_task_progress_client = None
        self._active_rskill_goal = None
        self._active_object_query_invocation_id = None
        self._rskill_cancel_reason = None
        self._rskill_inflight = False
        self._active_dispatch_identity = None
        self._active_dispatch_task_id = None
        self._active_dispatch_mission_generation = None
        self._active_dispatch_generation = None
        self._cancel_dispatch_watchdog()
        # The runner keeps what it holds across our lifecycle (its preload, or the policy a
        # later goal replaced it with): `_resident_vla_id` stands.
        self._tick_in_flight = False
        self._queued_tick = None
        self._tick_replays = 0
        # Async LLM phase (#21) teardown — a still-running worker call is not
        # interruptible (provider SDKs have their own timeouts); shutdown
        # without waiting and let the generation bump drop its completion.
        self._shutdown_worker_pools()
        self._release_inbox_guard()
        self.get_logger().info("on_cleanup: state cleared")
        return TransitionCallbackReturn.SUCCESS

    def _shutdown_worker_pools(self) -> None:
        """Drop the LLM / VLM worker pools and abandon any in-flight call.

        A still-running worker call is not interruptible (provider SDKs own
        their timeouts), so shut down without waiting and let the generation
        bump drop its completion.

        Called from ``on_cleanup``, ``on_shutdown`` and ``destroy_node``
        (idempotent: a dropped pool is ``None``). ``on_cleanup``
        alone is not enough: ``_submit_client_warmup`` starts the managed vLLM
        sidecar early in ``on_configure``, and ``@log_lifecycle_errors`` turns a
        later raise in that same transition into ``FAILURE`` — which leaves the
        node ``unconfigured``, a state ``on_cleanup`` is never entered from. The
        pool's non-daemon thread and the child it spawned would then outlive the
        node with nothing left to reap them.
        """
        self._llm_generation += 1
        if self._llm_pool is not None:
            self._llm_pool.shutdown(wait=False, cancel_futures=True)
            self._llm_pool = None
        if self._vlm_pool is not None:
            self._vlm_pool.shutdown(wait=False, cancel_futures=True)
            self._vlm_pool = None

    def _release_inbox_guard(self) -> None:
        """Detach and destroy the executor-inbox guard condition. Idempotent.

        The guard is detached under ``_inbox_guard_lock`` before it is
        destroyed, so a worker completion racing teardown sees ``None`` and is
        dropped by ``_post_to_executor`` rather than triggering a guard whose
        destruction was requested. Pending marshaled callables are discarded.
        """
        with self._inbox_guard_lock:
            guard = self._inbox_guard
            self._inbox_guard = None
            self._executor_inbox.clear()
        if guard is not None:
            self.destroy_guard_condition(guard)

    def note_clean_end(self) -> None:
        """Tell the start record this node ended normally, if that is proven.

        ``main`` calls it when the node is asked to end, never on a crash, and before the ROS
        context goes. Proven means: no skill was running or being sent, no stop waits for its
        operator, the kernel's last word is known (``_heard_the_last_word``), and no stop was
        sent around the end: a kernel that is ending exits without reading it. A stop on
        its way here can be late, so silence proves nothing: the next start then asks.
        ``destroy_node`` looks for a stop once more.
        """
        if self._start_record is None:
            return
        asked = time.monotonic()
        why = None
        if self._rskill_inflight or self._active_rskill_goal is not None:
            why = "a skill was running"
        elif not self._heard_the_last_word():
            why = "the safety kernel's last state is not known"
        elif self._estop_heard_since(asked - _KERNEL_HEARD_S):
            why = "a stop was sent as the robot was asked to end"
        elif self._renderer.operator_hold.held or self._renderer.operator_hold.blocked:
            why = "the robot was stopped, or waits for its operator"
        if why:
            self.get_logger().warning(f"not a clean end: {why}; the next start will ask")
            return
        try:
            self._start_record.ended()
            self._ended_clean_at_s = asked
        except OSError as exc:
            self.get_logger().warning(f"start record: {exc}; the next start will ask")

    def _heard_the_last_word(self) -> bool:
        """Listen on, without the executor; ``True`` once no earlier stop can be missing.

        Either the kernel published a status after this call began (statuses arrive in order,
        so it covers every stop before it), or it was heard just before and has now left the
        graph in good order: a middleware that ends normally has delivered what it published.
        A kernel that was killed stays on the graph for seconds, which is no proof.
        """
        sub = self._safety_status_sub
        if sub is None or self._estop_sub is None:
            return False
        asked_ns, asked = time.time_ns(), time.monotonic()
        heard = self._safety_status_at_s
        proven = False
        while self.context.ok():
            gone = sub.get_publisher_count() == 0  # before the queue: what it sent is in there
            if self._estop_heard_since(asked):
                return proven  # it is not a clean end, so there is no more to wait for
            newest_ns = self._take_waiting_safety_status()
            if newest_ns:
                heard = time.monotonic()
            recent = heard is not None and time.monotonic() - heard <= _KERNEL_HEARD_S
            proven = proven or newest_ns > asked_ns or (gone and recent)
            waited = time.monotonic() - asked
            if waited >= (_LAST_LOOK_S if proven else _LAST_WORD_S):
                return proven
            time.sleep(0.02)
        return False

    def _take_waiting_safety_status(self) -> int:
        """Note the statuses in the subscription's queue; for a node that spins no more.

        Returns when the newest was published (system clock, ns); 0 when there was none.
        """
        newest_ns = 0
        for msg, info in _take_waiting(self._safety_status_sub):
            newest_ns = max(newest_ns, int(info["source_timestamp"]))
            self._note_kernel_state(msg)
        return newest_ns

    def _note_estop(self) -> None:
        self._estop_heard_at_s = time.monotonic()

    def _estop_heard_since(self, since_s: float) -> bool:
        """Whether a stop was sent after ``since_s``; for a node that spins no more."""
        if self._estop_sub is not None and _take_waiting(self._estop_sub):
            self._note_estop()
        return self._estop_heard_at_s is not None and self._estop_heard_at_s >= since_s

    def destroy_node(self) -> None:
        """Reap the LLM / VLM workers' hand-back path, then destroy the node.

        ``destroy_node()`` without a prior ``cleanup``/``shutdown`` transition
        (the usual test and ``main()`` teardown) otherwise leaves the worker
        pools alive and ``_inbox_guard`` pointing at a guard condition the base
        class destroys, so a worker finishing later (an LLM call still in
        flight) would trigger it and raise rclpy's ``cannot use Destroyable
        because destruction was requested`` (#381). Pools are shut down
        without waiting (an in-flight provider call is not interruptible);
        the call that is still running finishes on its own and its completion
        is dropped at the detached guard.
        """
        self._shutdown_worker_pools()
        self._release_inbox_guard()
        self._take_back_clean_end()
        super().destroy_node()

    def _take_back_clean_end(self) -> None:
        """The last thing this node hears: a stop since ``note_clean_end`` was not a clean end."""
        since, self._ended_clean_at_s = self._ended_clean_at_s, None
        if self._start_record is None or since is None or not self.context.ok():
            return
        if self._estop_heard_since(since):
            self.get_logger().warning("not a clean end: a stop was sent; the next start will ask")
            try:
                self._start_record.reopen()
            except OSError as exc:
                self.get_logger().warning(f"start record: {exc}; the next start will ask")

    @log_lifecycle_errors
    def on_shutdown(self, state: LifecycleState) -> TransitionCallbackReturn:
        """Final shutdown.

        Reaps the worker pools unconditionally — this is the only teardown hook
        a node that failed ``on_configure`` will ever reach.
        """
        del state
        self._is_active = False
        self._shutdown_worker_pools()
        self.get_logger().info("on_shutdown")
        return TransitionCallbackReturn.SUCCESS

    # ── topic callbacks ─────────────────────────────────────────────────────

    def _on_world_state(self, msg: Any) -> None:
        """Cache the latest WorldStateStamped snapshot."""
        self._world_state_msg = msg

    def _on_map(self, msg: Any) -> None:
        """Decode the latched occupancy grid for approach refinement.

        Keeps only the latest snapshot; slam_toolbox republishes the latched
        map as it grows, so the refiner always sees the current grid.
        """
        # Layer-2 import deferred like SpatialMemory in _maybe_load_spatial_memory.
        from openral_world_state.grid import OccupancyGridIndex

        first = self._occupancy_grid is None
        try:
            self._occupancy_grid = OccupancyGridIndex.from_msg(msg)
        except (ValueError, AttributeError) as exc:
            self.get_logger().warning(f"occupancy map decode failed: {exc}")
            return
        if first:
            self.get_logger().info(
                f"occupancy grid online ({msg.info.width}x{msg.info.height} @ "
                f"{msg.info.resolution:.3f} m) — recall_object approaches are now grid-refined"
            )

    def _on_completion_camera(self, msg: Any) -> None:
        """Cache the latest camera frame as JPEG bytes for VLM adjudication (§5).

        Converts ``sensor_msgs/Image`` to JPEG using numpy + PIL (no cv_bridge).
        Supports ``"rgb8"`` and ``"bgr8"`` encodings. On any decode failure the
        cache is left unchanged so the next successful frame recovers silently —
        a decode error must not raise into the rclpy executor.
        """
        try:
            jpeg = _image_msg_to_jpeg(
                data=bytes(msg.data),
                height=int(msg.height),
                width=int(msg.width),
                encoding=str(msg.encoding),
                flip_180=self._completion_flip_180,
            )
        except Exception as exc:  # reason: never raise in a topic callback
            self.get_logger().debug(f"completion-camera: decode failed, cache unchanged: {exc}")
            return
        self._latest_completion_frame = jpeg
        self._latest_completion_frame_time = self.get_clock().now()

    def _adjudicate_completion(self, task_text: str) -> bool | None:
        """Ask the VLM whether ``task_text`` is complete in the latest camera frame.

        Returns ``True`` (complete), ``False`` (not complete), or ``None``
        (could not adjudicate — no frame cached or no multimodal client).
        ``None`` degrades to the ladder (§6 no-VLM path). A provider
        or transport error is logged and returns ``None`` — never a false ``True``.

        Args:
            task_text: The active task description shown to the VLM.
        """
        if self._latest_completion_frame is None:
            self.get_logger().debug(
                "adjudicate_completion: no frame cached — cannot adjudicate; treating as no"
            )
            return None
        if self._latest_completion_frame_time is not None:
            age_s = (self.get_clock().now() - self._latest_completion_frame_time).nanoseconds / 1e9
            if not _is_frame_fresh(age_s=age_s, max_age_s=self._completion_frame_max_age_s):
                self.get_logger().info(
                    f"adjudicate_completion: frame is stale ({age_s:.1f}s > "
                    f"{self._completion_frame_max_age_s:.1f}s) — cannot adjudicate; treating as no"
                )
                return None
        if self._tool_use_client is None:
            self.get_logger().debug(
                "adjudicate_completion: no VLM client — cannot adjudicate; treating as no"
            )
            return None
        question = _COMPLETION_QUESTION.format(task=task_text)
        try:
            answer = self._tool_use_client.describe_image(
                image_jpeg=self._latest_completion_frame,
                question=question,
            )
        except Exception as exc:  # reason: provider errors must not block the loop
            self.get_logger().warning(
                f"adjudicate_completion: describe_image raised — treating as no: {exc}"
            )
            return None
        result = _parse_yes_no(answer)
        self.get_logger().debug(
            f"adjudicate_completion: answer={answer!r} → {'yes' if result else 'no'}"
        )
        return result

    def _adjudicate_completion_async(
        self,
        task_text: str,
        done: Callable[[bool | None], None],
        dropped: Callable[[], None] | None = None,
    ) -> None:
        """Run ``_adjudicate_completion`` off-executor; deliver the verdict back (#21).

        ``describe_image`` shares the LLM timeout budget (10 s cloud / 60 s
        local, longer while a local model loads) and used to run inside a
        service done-callback, starving the
        executor exactly like ``select_tool``. The whole sync helper is safe
        on the worker: it only reads immutable snapshot refs (frame bytes,
        client handle) and the network call. ``done(verdict)`` runs on the
        executor thread; it is dropped when a lifecycle transition landed
        first (generation mismatch), and ``dropped()`` runs instead. With no
        pool (pre-configure), degrades to the synchronous call. Runs on its OWN
        single worker (not the tick pool) so a Tier-A tick's select_tool is never
        queued behind an in-flight adjudication call.
        """
        if self._vlm_pool is None:
            done(self._adjudicate_completion(task_text))
            return
        generation = self._llm_generation

        def _worker() -> None:
            try:
                verdict = self._adjudicate_completion(task_text)
            except Exception as exc:  # reason: a worker crash must not vanish silently
                self.get_logger().warning(f"adjudicate_completion (async) raised: {exc}")
                verdict = None

            def _deliver() -> None:
                if generation != self._llm_generation:
                    if dropped is not None:
                        dropped()
                    return  # lifecycle transitioned mid-flight — stale verdict
                done(verdict)

            self._post_to_executor(_deliver)

        self._vlm_pool.submit(_worker)

    def _complete_active_and_advance(
        self,
        active: TaskState,
        verdict: str,
        *,
        traceparent: str | None,
    ) -> None:
        """Mark the active task done and advance the mission queue (DRY helper).

        Shared by the native ``"complete"`` verdict branch and the
        VLM-confirmed ``"vlm_check"`` branch of
        ``_on_mission_verify_response``. Calls
        ``advance_mission(done=True)``, resets the per-kind tick streak when
        a next task is activated, emits the mission-complete summary when the
        queue drains, and forces a Tier-C tick.
        """
        mission = self._renderer.mission
        if mission is None:
            return
        nxt = self._renderer.advance_mission(done=True, verdict=verdict)
        self._persist_ladder_state()
        if nxt is not None:
            if self._core is not None:
                self._core.reset_kind_streak()
            self.get_logger().info(
                f"mission: task {active.task_id} done ✓ ({verdict}); "
                f"advancing → {nxt.task_id}={nxt.text[:60]!r}",
            )
        else:
            self.get_logger().info(
                f"mission: task {active.task_id} done ✓ ({verdict}); MISSION COMPLETE",
            )
            self._emit_mission_complete(mission, traceparent=traceparent)
        self._on_tick(force=True, tier="C", trigger="mission_advance")

    def _on_failure(self, source: str, msg: Any) -> None:
        """Append a failure event; preempt per the reasoner+supervisor design trigger taxonomy.

        Tier A (``source == "safety"``) preempts on
        ``severity >= SEVERITY_WARN`` (=1) — a safety WARN means the
        C++ kernel (or F5 pass-through) saw a near-miss and the LLM
        needs to be in the loop before the next chunk lands.

        Tier B (``hal`` / ``sensor`` / ``rskill`` / ``wam``) and Tier C
        (``critic``) preempt on ``severity >= SEVERITY_FAIL`` (=2);
        WARN/INFO are buffered without preemption.

        See the reasoner+supervisor design amendment 2026-05-25 §3 for the full taxonomy.

        A trigger this node published itself (``_publish_skill_failure``,
        ``header.frame_id`` = the node name) is dropped: its outcome is already
        in ``## EXECUTION`` and the publisher forced the tick, so the echo only
        duplicated the line and paid for a second LLM call.
        """
        if str(getattr(msg.header, "frame_id", "") or "") == self.get_name():
            return
        record = FailureEventRecord(
            source=source,
            kind=int(msg.kind),
            severity=int(msg.severity),
            evidence_json=msg.evidence_json,
            rskill_id=msg.rskill_id,
            trace_id=msg.trace_id,
            stamp_ns=int(msg.header.stamp.sec) * 1_000_000_000 + int(msg.header.stamp.nanosec),
        )
        self._renderer.append_failure(record)
        if source == "world_state" and record.kind == _KIND_OBJECT_QUERY:
            self._on_object_query(record)
            return
        # VLM-adjudicated completion §2 — a reward-watcher wake (critic FAIL) while a VLA is in
        # flight is the *primary* stop: cancel the attempt now so the verify
        # gate runs on the reward signal rather than burning the rest of the
        # deadline clock. The canceled result re-enters
        # ``_maybe_verify_active_mission_task`` (the three-tier / VLM gate),
        # which forces the next full-palette tick. When no goal is in flight
        # (e.g. between tasks) the wake falls through to the ordinary preempt.
        if (
            _is_reward_wake(source=source, severity=record.severity, severity_fail=_SEVERITY_FAIL)
            and self._active_rskill_goal is not None
            and self._rskill_cancel_reason != "reward"
        ):
            self._cancel_inflight_rskill_for_reward()
            return
        preempt_threshold = _SEVERITY_WARN if source == "safety" else _SEVERITY_FAIL
        if record.severity >= preempt_threshold:
            if source == "safety":
                self._last_safety_failure_tick_s = time.monotonic()
            self._on_tick(
                force=True,
                tier=_FAILURE_TIER_FOR_SOURCE.get(source, "B"),
                trigger=f"failure:{source}",
            )

    def _on_object_query(self, record: FailureEventRecord) -> None:
        """Cancel unsafe manipulation, then recover within the persisted task budget."""
        from openral_core import FailureEvidence
        from pydantic import TypeAdapter, ValidationError

        adapter: TypeAdapter[FailureEvidence] = TypeAdapter(FailureEvidence)
        try:
            evidence = adapter.validate_json(record.evidence_json)
        except ValidationError as exc:
            self.get_logger().error(f"object_query: undecodable evidence: {exc}")
            return
        if not isinstance(evidence, ObjectQueryEvidence):
            self.get_logger().error(f"object_query: unexpected evidence kind {evidence.kind!r}")
            return
        if not self._rskill_inflight or not object_query_matches_invocation(
            evidence,
            active_invocation_id=self._active_object_query_invocation_id,
        ):
            self.get_logger().info(
                f"object_query: ignoring stale failure goal={evidence.goal_id!r} "
                f"invocation={evidence.invocation_id!r}"
            )
            return
        mission = self._renderer.mission
        active = mission.active() if mission is not None else None
        invocation_task_changed = not object_query_task_is_current(
            dispatch_task_id=self._active_dispatch_task_id,
            dispatch_mission_generation=self._active_dispatch_mission_generation,
            current_task_id=active.task_id if active is not None else None,
            current_mission_generation=self._mission_generation,
        )
        # The budget counts failed dispatches, this goal included, and any earlier success
        # whose reward verdict is still pending; a judged success spends none of it (#562).
        # A goal for a task no longer active has no budget to read.
        failures = (
            None
            if active is None or invocation_task_changed
            else active.failures + 1 + self._pending_success_verdicts_for(active)
        )
        step = object_query_step(evidence, failures=failures)
        self.get_logger().warning(
            f"object_query: {evidence.escalation} label={evidence.label!r} "
            f"reason={evidence.reason!r} goal={evidence.goal_id} → "
            f"{'stale (task replaced)' if invocation_task_changed else step.rung}"
        )
        self._renderer.append_execution(
            ExecutionEventRecord(
                rskill_id="(object-query)",
                outcome="failed",
                summary=str(evidence.to_exception()),
                # A replaced task's goal: its "blocked, stop this task" verdict would reach
                # the new goal's context, which nothing blocked.
                reflection=None if invocation_task_changed else step.reflection,
                stamp_ns=record.stamp_ns,
            )
        )
        if invocation_task_changed:
            self._rskill_cancel_reason = "object_query_old_task"
            self._object_query_recovery_pending = True
            if self._active_rskill_goal is not None:
                self._active_rskill_goal[0].cancel_goal_async()
            return
        if step.rung == "blocked" and active is not None:
            self._object_query_blocked_task_id = active.task_id
            self._persist_ladder_state()
        if self._rskill_inflight:
            # The current geometry is no longer safe to act on. Wait for the result callback
            # before starting another reasoner pass.
            self._rskill_cancel_reason = (
                "object_query_recovery" if step.rung == "recover" else "object_query_blocked"
            )
            self._object_query_recovery_pending = True
            if self._active_rskill_goal is None:
                return  # accepted handle arrives later; its callback issues the cancel
            goal_handle, _call, _tp = self._active_rskill_goal
            try:
                goal_handle.cancel_goal_async()
            except Exception as exc:  # reason: cancel is best-effort; the runner ends it too
                self.get_logger().error(
                    f"object_query cancel_goal_async failed: {type(exc).__name__}: {exc}",
                )
            return
        if step.rung == "recover":
            self._on_tick(
                force=True, tier=_FAILURE_TIER_FOR_SOURCE["world_state"], trigger="object_query"
            )

    def _on_runner_diagnostics(self, msg: Any) -> None:  # reason: diagnostic_msgs is untyped
        """Drop the preload's assumed residency once the runner reports the preload failed.

        The runner stays up after a failed preload and cold-loads the skill on its first
        goal, so that dispatch must meet the free-VRAM probe. Only the first report acts:
        the runner repeats it every beat, and a later accepted dispatch makes the skill
        resident on its own.
        """
        if self._preload_failed or self._preloaded_rskill_id is None:
            return
        for status in msg.status:
            if not status.hardware_id.startswith("openral_rskill_runner:"):
                continue
            if any(
                kv.key == "preload_failed" and kv.value == self._preloaded_rskill_id
                for kv in status.values
            ):
                self._preload_failed = True
                # Only the residency assumed from the preload: a goal accepted since made
                # the skill resident on its own.
                if (
                    self._resident_vla_id == self._preloaded_rskill_id
                    and not self._resident_by_dispatch
                ):
                    self._resident_vla_id = None
                self.get_logger().warning(
                    f"dispatch: the runner's preload of {self._preloaded_rskill_id!r} failed; "
                    "its first dispatch meets the live free-VRAM probe",
                )
                return

    def _finish_object_query_cancel(
        self,
        cancel_reason: str | None,
        task_id: str | None = None,
        mission_generation: int | None = None,
        traceparent: str | None = None,
    ) -> None:
        """Resume only after the failed goal is terminal; settle a blocked task.

        A block its counted failures justify abandons the task; any other is kept or lifted
        by ``_abandon_object_query_blocked``.
        """
        self._object_query_recovery_pending = False
        mission = self._renderer.mission
        active = mission.active() if mission is not None else None
        if (
            cancel_reason == "object_query_blocked"
            and mission is not None
            and active is not None
            and active.task_id == self._object_query_blocked_task_id
        ):
            self._abandon_object_query_blocked(mission, active, traceparent=traceparent)
            return
        if (
            cancel_reason == "object_query_recovery"
            and task_id is not None
            and active is not None
            and object_query_task_is_current(
                dispatch_task_id=task_id,
                dispatch_mission_generation=mission_generation,
                current_task_id=active.task_id,
                current_mission_generation=self._mission_generation,
            )
        ):
            self._on_tick(
                force=True, tier=_FAILURE_TIER_FOR_SOURCE["world_state"], trigger="object_query"
            )

    def _band_edges(self) -> tuple[float, float]:
        """Three-tier verdict band edges from the active reward calibration (§1/§5).

        Thin adapter over ``openral_reasoner.completion.resolve_band_edges``
        — the live ``RewardContract`` when wired, else the system fallback.
        """
        c = self._reward_contract
        return _resolve_band_edges(
            contract_threshold=c.success_threshold if c is not None else None,
            contract_floor=c.check_floor if c is not None else None,
            fallback_threshold=_DEFAULT_SUCCESS_THRESHOLD,
            fallback_floor=_DEFAULT_CHECK_FLOOR,
        )

    def _effective_patience_s(self, call: ExecuteRskillTool) -> float:
        """Patience ceiling for a dispatch (§2/§3).

        Thin adapter over ``openral_reasoner.completion.resolve_patience_s``
        (LLM ``patience_s`` override > reward-model ``default_patience_s`` >
        legacy ``deadline_s``). The result is sent as the goal's ``deadline_s``
        (the runner's backstop) and arms the reasoner-side timer; the
        reward-watcher is the usual stop.
        """
        c = self._reward_contract
        return _resolve_patience_s(
            override=call.patience_s,
            contract_default=c.default_patience_s if c is not None else None,
            legacy_deadline_s=call.deadline_s,
        )

    def _cancel_inflight_rskill_for_reward(self) -> None:
        """Cancel the in-flight execute_rskill goal on a reward-watcher wake (§2).

        Sets ``_rskill_cancel_reason = "reward"`` so the canceled result runs
        the verify gate (a reward-ended attempt), then requests the cancel. A
        failed cancel request is non-fatal — the deadline timer is still the
        backstop and the result callback fires regardless, with the reason
        already latched.
        """
        assert self._active_rskill_goal is not None
        goal_handle, call, _traceparent = self._active_rskill_goal
        self._rskill_cancel_reason = "reward"
        self.get_logger().info(
            f"reward wake: cancelling in-flight execute_rskill {call.rskill_id!r} "
            "to verify on the reward signal",
        )
        try:
            goal_handle.cancel_goal_async()
        except Exception as exc:  # reason: cancel is best-effort; deadline backstops it
            self.get_logger().error(
                f"reward-cancel cancel_goal_async failed: {type(exc).__name__}: {exc}",
            )

    def _on_perception(self, kind: str, msg: Any) -> None:
        """Append a perception event; no preemption — perception is informational.

        Detection-time object identity + camera-space enumeration: an ``objects``
        event also refreshes the reasoner's camera-space
        ``in_view`` enumeration (the continuous detector's 2D detections with stable
        det_ids), so the LLM can ground a goal noun / decompose a collective task
        even when the 3D lift (``scene_objects``) cannot run (RGB-only / no depth).
        """
        self._renderer.append_perception(
            PerceptionEventRecord(
                kind=kind,
                text=msg.text,
                metadata_json=msg.metadata_json,
                stamp_ns=int(msg.header.stamp.sec) * 1_000_000_000 + int(msg.header.stamp.nanosec),
            ),
        )
        if kind == "objects":
            try:
                self._renderer.set_in_view(ObjectsMetadata.model_validate_json(msg.metadata_json))
            except ValidationError as exc:
                self.get_logger().debug(f"in_view: dropping malformed objects metadata: {exc!s}")

    def _on_prompt(self, msg: Any) -> None:
        """Append an operator prompt; preempt the tick to handle it quickly.

        Drops self-emitted prompts (``frame_id == "openral_reasoner"``, stamped
        by the EmitPromptTool dispatcher on the same ``/openral/prompt`` this
        method subscribes to) to avoid an infinite feedback loop. A genuine
        external prompt also resets the core's consecutive-call streak and the
        active-search bounds before forcing the tick; cascade re-prompts reset
        nothing (they are responses the bounds are counting).

        While the robot is held after a stop, ``reply_after_stop`` reads the prompt: only a
        plain "continue" resumes an unfinished mission and only a marked new goal starts
        another. Anything else moves nothing and the operator is asked again.

        The start prompt of ``openral deploy`` on a real robot is an operator's word only
        when a person started this run after a clean one (``StartRecord``), and only once.
        Otherwise it is the mission the operator is asked about. It waits for the kernel's
        first status: only that says whether the robot was stopped since the person typed it.
        """
        # frame_id is the canonical "who sent this"; prompt_router rewrites it to
        # the source name (cli/dashboard/auto) for external sources and preserves
        # it when fanning out, so the self-emit filter is robust against routing.
        if str(getattr(msg.header, "frame_id", "") or "") == self.get_name():
            return
        source = str(getattr(msg.header, "frame_id", "") or "")
        # Asked before this prompt arrived: then a prompt without ``new_goal`` is the reply.
        asked = self._renderer.awaiting_operator is not None
        if is_startup_prompt(msg.metadata_json) and self._start_prompt_waits(msg):
            return
        operator = is_operator_prompt(source)
        hold = self._renderer.operator_hold
        reply = self._read_operator_words(msg) if operator else None
        if operator:
            self._note_operator_spoke(may_release=reply != "unclear")
        if not (asked and operator) and self._has_nothing_to_continue(msg, source):
            return
        # Replaced by what the operator says now.
        dropped = operator and self._early_start_prompt is not None
        self._early_start_prompt = None if operator else self._early_start_prompt
        record = self._append_prompt(msg)
        if reply == "unclear" and hold.releasable:
            self._ask_operator_to_resume(
                f'"{msg.text[:80]}" starts nothing while I wait.', always=True
            )
            return
        # Reward-gated task verification §1 — a genuine operator goal (re)builds the mission
        # queue so it survives the pull-once prompt drain. Cascade re-prompts (advisory query
        # responses, spatial-memory) are NOT new goals. While a mission is IN PROGRESS, an
        # external prompt replaces it only when its metadata carries `"new_goal": true` (a
        # reply to a reasoner question must not discard the in-flight queue; it reaches the
        # LLM via the PROMPTS section instead). Policy is pure + single-sourced in
        # `openral_reasoner.node_policy` (unit-tested without rclpy).
        current = self._renderer.mission
        current_active = current.active() if current is not None else None
        succeeded_unverified = current_active is not None and self._unverified_success == (
            self._mission_generation,
            current_active.task_id,
        )
        rebuild = should_rebuild_mission(
            source,
            msg.metadata_json,
            current,
            text=msg.text,
            active_succeeded_unverified=succeeded_unverified,
            answers_question=asked and operator,
        )
        if reply is not None:
            rebuild = reply == "new_goal"
        elif hold.held and not operator:
            rebuild = False  # the operator is asked about the mission as it stands
        if dropped and not rebuild:
            self._tell_operator(
                "I dropped the task this run started with. Send it again to start it."
            )
        if rebuild:
            if succeeded_unverified and current_active is not None:
                self.get_logger().info(
                    f"mission: task {current_active.task_id} succeeded with no verifier; "
                    "the new operator prompt replaces the mission",
                )
            self._start_mission(record, asked=asked and reply is None)
        # A fresh *operator* prompt is a new situation — reset the retry-cap
        # call streak and the active-search bounds. The reasoner's own cascade
        # re-prompts (detector / spatial_memory / reward_monitor / mission /
        # memory / scene_vlm) must reset NEITHER: a locate-miss re-prompt that
        # reset the search budget it had just charged could never exhaust it
        # (the pre-fix bug: only "spatial_memory" was excluded here), and a
        # cascade response resetting the call streak disabled the retry cap
        # for every query loop.
        if source not in CASCADE_PROMPT_SOURCES:
            if self._core is not None:
                self._core.reset_kind_streak()
            self._spatial_search.reset()
            self._locate_escalated.clear()
        self._on_tick(
            force=True,
            tier="D",
            # A cascade re-prompt is the result of the model's own query tool.
            trigger=f"tool_result:{source}" if source in CASCADE_PROMPT_SOURCES else "prompt",
        )

    def _note_operator_spoke(self, *, may_release: bool) -> None:
        """Whatever the reasoner asked is answered (#660); ``may_release``: a stop's hold too."""
        self._renderer.awaiting_operator = None
        self._operator_wait_since = None  # the same question asked again waits anew
        if may_release and self._renderer.operator_hold.release():
            self.get_logger().info("reasoner.operator_hold released by an operator prompt")
            self._persist_ladder_state()

    def _read_operator_words(self, msg: Any) -> Literal["continue", "new_goal", "unclear"] | None:
        """What the operator's prompt says to a held robot; ``None`` when nothing is held.

        Turns a typed "new goal:" into the ``new_goal`` mark on ``msg``, held or not.
        """
        held = self._renderer.operator_hold.held
        if (goal := typed_new_goal(msg.text)) is not None:
            msg.text, msg.metadata_json = goal, mark_new_goal(msg.metadata_json)
        elif held and is_startup_prompt(msg.metadata_json):
            # Typed for this very start. On a real robot no stop caused this hold: a stop voids
            # the go (``_on_stop_held``), and without one ``_on_prompt`` does not get here.
            msg.metadata_json = mark_new_goal(msg.metadata_json)
        if not held:
            return None
        reply = reply_after_stop(msg.text, msg.metadata_json)
        mission = self._renderer.mission
        if reply == "continue" and (mission is None or mission.active() is None):
            return "unclear"  # nothing to go on with
        return reply

    def _has_nothing_to_continue(self, msg: Any, source: str) -> bool:
        """Refuse a plain go-on to a robot with no unfinished mission, and tell the operator.

        Not called when the reasoner had asked the operator something: the model reads the
        answer then, and it still becomes no mission (``should_rebuild_mission``).
        Not while held: the hold asks its own question. Nothing waits for the answer, so
        ``awaiting_operator`` stays empty: a fleet program would take the robot for blocked.
        """
        mission = self._renderer.mission
        if (
            source in CASCADE_PROMPT_SOURCES
            or self._renderer.operator_hold.held
            or (mission is not None and mission.active() is not None)
            or not is_plain_go_on(msg.text, msg.metadata_json)
        ):
            return False
        self.get_logger().info(f"{msg.text[:80]!r} from {source!r}: no mission to continue")
        if is_operator_prompt(source):
            self._tell_operator(
                "Nothing to continue: tell me the task."
                if self._early_start_prompt is None
                else "Your task waits for the safety kernel."
            )
        return True

    def _append_prompt(self, msg: Any) -> PromptRecord:
        """Queue a ``PromptStamped`` for the model; the record as stored, priority resolved."""
        stamp = msg.header.stamp
        return self._renderer.append_prompt(
            PromptRecord(
                text=msg.text,
                metadata_json=msg.metadata_json,
                stamp_ns=int(stamp.sec) * 1_000_000_000 + int(stamp.nanosec),
            )
        )

    def _start_mission(self, record: PromptRecord, *, asked: bool) -> None:
        """Make ``record`` the mission, with fresh bounds; a blank one changes nothing."""
        # The caller's id for this prompt (a fleet program, the dashboard): the mission
        # carries it, so the caller can tell this mission is its command's (#658).
        mission = MissionState.from_prompt(
            record.text, correlation_id=prompt_correlation_id(record.metadata_json)
        )
        if mission.is_empty():
            return
        self._mission_generation += 1
        self._object_query_blocked_task_id = None
        if forgets_conversation(
            previous=self._renderer.mission, asked=asked, metadata_json=record.metadata_json
        ):
            # A new goal: the old goal's words must not reach the model (#661).
            self._renderer.forget_conversation(keep=record)
        self._renderer.set_mission(mission)
        self._subdivide_offered.clear()  # #123 — fresh goal, fresh offers
        self._reset_task_locate_budget()  # fresh goal, fresh budget
        self._collective_decompose_nudges.clear()  # fresh goal, fresh nudge cap
        # Sticky open-vocab grounding from the previous goal is stale
        # authority for a new one (objects may have been moved).
        self._renderer.clear_located()
        self._persist_ladder_state()
        self.get_logger().info(
            f"mission: {len(mission)} task(s) — "
            f"active={getattr(mission.active(), 'text', '')[:80]!r}",
        )

    def _on_unattended_start(self, msg: Any) -> None:
        """A start prompt nobody vouches for: the operator is asked about it, nothing moves."""
        mission = self._renderer.mission
        if mission is not None and mission.active() is not None:
            self.get_logger().warning(
                f"start prompt ignored, a mission is unfinished: {msg.text[:80]!r}"
            )
            return
        self._renderer.operator_hold.arm()
        self._start_mission(self._append_prompt(msg), asked=False)
        if self._renderer.operator_hold.releasable:  # else the release of the stop asks
            self._ask_operator_to_resume(
                "I was started with a goal, but I cannot tell that a person is here."
            )

    def _start_prompt_waits(self, msg: Any) -> bool:
        """Whether the start prompt waits, for the kernel or for the operator (then asked)."""
        if self._safety_status_at_s is None and not self._in_sim():
            self._early_start_prompt = msg
            self.get_logger().info("start prompt kept until the safety kernel is heard")
            return True
        if self._may_start():
            return False
        self._on_unattended_start(msg)
        return True

    def _may_start(self) -> bool:
        """Whether a start prompt may move the robot: always in sim, else on a person's go."""
        if self._in_sim():
            return True
        return self._start_record is not None and self._start_record.take_go()

    def _in_sim(self) -> bool:
        return bool(self.get_parameter("hal_mode").get_parameter_value().string_value == "sim")

    def _note_kernel_state(self, msg: Any) -> bool:
        """Feed a kernel status to the operator hold; ``True`` when it reports a new stop.

        The first status may tell of a stop that came and went before this node could hear it.
        A mission a person sent by then may be older than that stop, so it is held as well.
        """
        first, self._safety_status_at_s = self._safety_status_at_s is None, time.monotonic()
        unseen = False
        if not getattr(msg, "never_stopped", False):
            self._revoke_go()  # stopped before this node could hear it, or not known
            mission = self._renderer.mission
            if first and mission is not None and mission.active() is not None:
                unseen = not self._in_sim()  # a sim may have nobody to ask
        if unseen:
            self._renderer.operator_hold.arm()
            if self._active_rskill_goal is not None:  # no runner aborts it for a stop long over
                self._cancel_accepted_goal(self._active_rskill_goal[0])
        return unseen | self._renderer.operator_hold.note_status(
            latched=bool(msg.latched),
            jogging=int(msg.drop_reason)
            in (int(IDLSafetyStatus.DROP_JOG_ACTIVE), int(IDLSafetyStatus.DROP_JOG_REFUSED)),
            stop_epoch=int(getattr(msg, "stop_epoch", 0)),
        )

    def _on_safety_status(self, msg: Any) -> None:
        """Track ``/openral/safety_status``; a new latch forces a Tier-A tick.

        A latch with no FailureTrigger behind it (dashboard E-STOP, the
        passthrough supervisor, an unconfigured envelope) used to be invisible
        to the reasoner unless a skill happened to be running. The 1 Hz
        liveness refresh of an unchanged state is not an event.
        """
        code = int(msg.drop_reason)
        reason = ""
        if code != int(IDLSafetyStatus.DROP_NONE):
            reason = drop_reason_label(code, IDLSafetyStatus)
            if msg.detail:
                reason += f" ({str(msg.detail)[:160]})"
        self._stop_gate.note_status(
            latched=bool(msg.latched), stop_epoch=int(getattr(msg, "stop_epoch", 0))
        )
        was_latched = self._renderer.safety_latched
        hold = self._renderer.operator_hold
        was_releasable = hold.releasable
        stopped = self._note_kernel_state(msg)
        if stopped:
            self._on_stop_held()
        self._renderer.set_safety_status(
            SafetyStateRecord(
                latched=bool(msg.latched),
                reason=reason,
                # Receipt time, not header.stamp: the kernel may run on sim time
                # while this node runs on wall time.
                stamp_ns=self._now_ns(),
            )
        )
        # A kernel stop also publishes a FailureTrigger on /openral/failure/safety,
        # which already forced a Tier-A tick: skip a second full call for the same
        # stop. The latch still moved ``seq``, and ``ReasonerCore``'s
        # ``safety_latched`` gate lets one beat through to show it if that tick
        # rendered before the status landed.
        # ponytail: time window, not a stop id; SafetyStatus carries no id to pair on.
        recent_safety_tick = (
            time.monotonic() - self._last_safety_failure_tick_s < _SAFETY_TICK_DEDUP_S
        )
        if msg.latched and not was_latched and not recent_safety_tick:
            self._on_tick(force=True, tier="A", trigger="safety_latched")
        if hold.releasable and (stopped or not was_releasable):
            self._ask_operator_to_resume()
        early, self._early_start_prompt = self._early_start_prompt, None
        if early is not None:
            self._on_prompt(early)

    def _on_stop_held(self) -> None:
        """A stop armed the operator hold: drop what has not reached the runner yet.

        A goal already sent is the runner's to abort (it latches on the same stop); one
        accepted late is cancelled in ``_on_execute_rskill_goal_response``. The go a person
        gave this start is void: their start prompt, arriving later, was typed before the stop.
        """
        self._revoke_go()
        self._abandon_execute_server_wait()
        self._persist_ladder_state()

    def _revoke_go(self) -> None:
        """Void the go a person gave this start; their start prompt then asks."""
        if self._start_record is None:
            return
        try:
            self._start_record.revoke()
        except OSError as exc:
            self.get_logger().warning(f"start record: {exc}; the go is void in memory only")

    def _ask_operator_to_resume(
        self, why: str = "The stop is released.", *, always: bool = False
    ) -> None:
        """The robot can move again and the reasoner waits: tell the operator what it needs.

        Only when something would have run (a mission task or a queued prompt), or
        ``always``: they said something it did not act on. The forced
        tick is refused by the hold; it records the span the dashboard reads the wait from.
        """
        self._latched_since = None  # the operator gets a full wait from here
        mission = self._renderer.mission
        idle = mission is None or mission.active() is None
        if idle and not self._renderer.prompts and not always:
            return
        active = mission.active() if mission is not None else None
        go_on = f'reply "continue" to go on with "{active.text[:120]}", or ' if active else ""
        # "continue" is always about the held mission: text that was not marked as a goal is
        # never offered as one, so an old "continue" cannot start it.
        # A remote console knows a held robot by "I will not move until you tell me to".
        self._handoff_to_operator(
            f"{why} I will not move until you tell me to: {go_on}begin your message with "
            f'"new goal:" to give me {"another" if active else "one"}.',
        )
        self._on_tick(force=True, tier="A", trigger="operator_hold")

    def _on_estop_cleared(self, msg: Any) -> None:
        """Operator cleared the safety e-stop — drop stale failure context.

        The e-stop aborts the in-flight skill and records a ``safety_estop``
        failure + a failed execution. Those are stale the moment the operator
        resets, but the reasoner otherwise keeps them in context and refuses to
        retry ("the e-stop aborted the motion / please clear the e-stop") even
        after the HAL + runner have un-latched. Clearing them (and the retry-cap
        streak) lets the NEXT operator prompt dispatch cleanly. We deliberately
        do NOT auto-dispatch: ``OperatorHold`` keeps every tick from the model until the
        operator re-prompts (they may want to reposition the arm or the object first).
        """
        stop_epoch = int(getattr(msg, "stop_epoch", 0))
        if not self._stop_gate.accept_release(stop_epoch):
            self.get_logger().warning(
                f"reasoner.estop_clear_refused stop_epoch={stop_epoch}: granted before a "
                "newer latched stop; keeping the e-stop failure context."
            )
            return
        hold = self._renderer.operator_hold
        unseen_stop = hold.note_release(
            stop_epoch=stop_epoch, reason=str(getattr(msg, "reason", ""))
        )
        if unseen_stop:
            self._on_stop_held()
        self._renderer.clear_failures()
        if self._core is not None:
            self._core.reset_kind_streak()
        self.get_logger().info(
            "reasoner.estop_cleared; dropped stale e-stop failure context "
            "— ready to retry on the next prompt.",
        )
        if unseen_stop and hold.releasable:
            self._ask_operator_to_resume()

    def _on_skill_registry_changed(self, msg: Any) -> None:
        """Rebuild the tool palette from the local rSkill registry.

        Fired by the deploy launch once a late action server is up; the CLI's
        ``rskill install`` does not publish it. Walks the on-disk registry,
        loads each ``RSkillManifest``, and runs
        ``build_tool_palette`` against the active
        ``robot_capabilities``, then calls ``set_palette``.

        Without ``robot_capabilities`` set on the constructor, logs a warning
        and leaves the palette alone (no embodiment tags to match against).

        The topic (``msg`` not ``None``) first re-admits the rSkills retired for a config
        error (``_REGISTRY_CHANGE_LIFTS``); the re-admit service's re-seed passes ``None``.
        """
        if msg is not None:  # the topic itself, not the re-admit's re-seed
            lifted = sorted(
                i for i, why in self._retired_rskills.items() if why in _REGISTRY_CHANGE_LIFTS
            )
            for rskill_id in lifted:
                del self._retired_rskills[rskill_id]
            if lifted:
                self.get_logger().info(
                    "rSkill registry changed: re-admitting the rSkill(s) retired for a config "
                    "error: " + ", ".join(lifted),
                )
        del msg  # Empty payload; the topic is the signal.
        # Published by tools/wait_for_action_and_signal_palette.py once a wrapped action server
        # is up, or by hand; ``openral rskill install`` publishes nothing. Two refresh sources:
        # (a) ``rskill_search_paths`` set on the constructor (deploy_sim path) → re-run the full
        # seed pipeline so in-tree manifests + the wrapped-ROS graph-availability filter
        # re-evaluate; (b) no search paths: only the installed-skills registry exists → fall back
        # to ``_rebuild_palette_from_registry``. Without (a), wrapped-ROS rSkills never re-enter
        # the palette when Nav2/MoveIt finish bringing up, since ``rSkill.list_installed()`` only
        # sees globally-installed skills.
        search_paths: list[str] = list(
            self.get_parameter("rskill_search_paths").get_parameter_value().string_array_value,
        )
        old_count = len(self._palette.execute_rskill_ids)
        if any(p for p in search_paths):
            try:
                self._maybe_seed_palette_from_search_paths()
            except Exception as exc:  # reason: surface seed pipeline issues
                self.get_logger().error(
                    f"palette refresh (search-paths) failed: {type(exc).__name__}: {exc}",
                )
                return
            new_count = len(self._palette.execute_rskill_ids)
            self.get_logger().info(
                f"palette refreshed (search-paths): {old_count} → {new_count} skills",
            )
            return
        if self._robot_capabilities is None:
            self.get_logger().warning(
                "/openral/skill_registry_changed fired but robot_capabilities is None — "
                "palette refresh skipped. Pass robot_capabilities to the ReasonerNode "
                "constructor to enable refreshes.",
            )
            return
        try:
            new_palette = self._rebuild_palette_from_registry()
        except Exception as exc:  # reason: surface registry load issues
            self.get_logger().error(
                f"palette refresh failed: {type(exc).__name__}: {exc}",
            )
            return
        self.set_palette(new_palette)
        new_count = len(self._palette.execute_rskill_ids)
        self.get_logger().info(
            f"palette refreshed: {old_count} → {new_count} skills",
        )

    def _rebuild_palette_from_registry(self) -> ToolPalette:
        """Load the installed rSkill manifests and run ``build_tool_palette``.

        ``openral_rskill`` is a heavy dep (pulls torch); lazy-imported
        here so the reasoner_node module stays cheap to import.
        """
        from openral_core import RSkillManifest
        from openral_rskill.loader import rSkill

        installed = rSkill.list_installed()
        manifests: list[RSkillManifest] = []
        for entry in installed:
            try:
                manifests.append(RSkillManifest.from_yaml(entry.manifest_path))
            except (OSError, ValueError) as exc:
                self.get_logger().warning(
                    f"skipping unloadable rSkill {entry.repo_id!r}: {exc}",
                )
        assert self._robot_capabilities is not None  # caller-guarded
        palette = build_tool_palette(
            installed_skills=self._without_refused_base_motion(manifests),
            robot_capabilities=self._robot_capabilities,
            sensor_ids=self._palette.sensor_ids,
            node_ids=self._palette.node_ids,
            commercial_deployment=self._commercial_deployment,
            allowed_rskill_ids=self._allowed_rskill_ids,
            spatial_memory_available=self._spatial_memory is not None,
            places_only=self._spatial_places_only,
            detector_available=self._detector_available,
            scene_query_available=self._scene_query_available,
            task_progress_available=self._task_progress_available,
            # A rebuild must not silently drop the memory tools a wired
            # MEMORY.md enabled (the pre-fix bug: this flag was omitted, so
            # every registry refresh removed memory_write / memory_search).
            memory_available=self._memory_store is not None,
            object_tracking=self._object_tracking_on(),
            grasp_hand_required=self._grasp_hand_required(),
        )
        self._log_allowed_rskills(manifests, _palette_without(palette, self._retired_rskills))
        return palette

    def _without_refused_base_motion(self, manifests: list[RSkillManifest]) -> list[RSkillManifest]:
        """The skills this deploy may run: none whose server drives a base it may not drive."""
        if not self._base_motion_refusal:
            return manifests
        kept: list[RSkillManifest] = []
        for m in manifests:
            if m.ros_integration is not None and m.ros_integration.moves_base_itself:
                self.get_logger().warning(
                    f"palette: dropping rSkill {m.name!r}: {self._base_motion_refusal}"
                )
            else:
                kept.append(m)
        return kept

    def _declared_grasp_hand(self) -> tuple[str, ...]:
        """The deployment's declared grasping hand (``grasp_contact_links``), ``()`` unset."""
        raw = self.get_parameter("grasp_contact_links").get_parameter_value().string_array_value
        return tuple(link for link in raw if link)

    def _grasp_hand_required(self) -> bool:
        """A grasp_target must name its hand: several hands and none declared."""
        if self._robot_description is None:
            return False
        return len(gripper_hands(self._robot_description)) > 1 and not self._declared_grasp_hand()

    def _object_tracking_on(self) -> bool:
        """The deploy runs the object tracker (``object_tracking`` is not ``off``)."""
        mode = self.get_parameter("object_tracking").get_parameter_value().string_value
        return (mode or "off") != "off"

    def _persist_ladder_state(self) -> None:
        """Snapshot the mission ledger + ladder bounds to ``ladder_state_path``.

        Called after every ledger mutation (mission set/advance/subdivide,
        attempt recorded, subdivision offered, nudge charged). Best-effort:
        a write failure logs and never disturbs the loop. No-op when the
        param is unset.
        """
        if self._ladder_state_path is None:
            return
        try:
            save_ladder_state(
                self._ladder_state_path,
                ReasonerLadderState(
                    mission=self._renderer.mission,
                    subdivide_offered=set(self._subdivide_offered),
                    collective_nudges=dict(self._collective_decompose_nudges),
                    locate_task_id=self._task_locate_budget.task_id,
                    locate_count=self._task_locate_budget.count,
                    object_query_blocked_task_id=self._object_query_blocked_task_id,
                ),
            )
        except OSError as exc:
            self.get_logger().warning(
                f"ladder persistence: failed to write {self._ladder_state_path}: {exc}",
            )

    def _maybe_restore_ladder_state(self) -> None:
        """Restore a persisted mission + ladder bounds at configure (crash resume).

        A missing/corrupt/finished snapshot starts fresh (logged). A restored
        mission is held (``OperatorHold``): the robot may have been stopped and
        reset while this process was down, so only an operator prompt resumes it.
        """
        path = self.get_parameter("ladder_state_path").get_parameter_value().string_value
        self._ladder_state_path = pathlib.Path(path) if path else None
        if self._ladder_state_path is None:
            return
        restored = load_ladder_state(self._ladder_state_path)
        if restored is None:
            self.get_logger().info(
                f"ladder persistence: no usable snapshot at {path!r}; starting fresh",
            )
            return
        self._subdivide_offered = set(restored.subdivide_offered)
        self._collective_decompose_nudges = dict(restored.collective_nudges)
        self._task_locate_budget.restore(restored.locate_task_id, restored.locate_count)
        self._object_query_blocked_task_id = restored.object_query_blocked_task_id
        if (
            restored.mission is not None
            and not restored.mission.is_empty()
            and not restored.mission.is_complete()
        ):
            self._renderer.set_mission(restored.mission)
            self._renderer.operator_hold.arm()
            active = restored.mission.active()
            if active is not None and active.task_id == self._object_query_blocked_task_id:
                # Its pending verdicts did not survive the restart: abandon the task at its
                # budget or lift the block, never leave it idle with no event to settle it.
                self._abandon_object_query_blocked(restored.mission, active)
                active = restored.mission.active()
            active_txt = active.text[:60] if active is not None else "(no active task)"
            self.get_logger().info(
                f"ladder persistence: restored mission ({len(restored.mission)} task(s), "
                f"active={active_txt!r}); waiting for an operator prompt",
            )
        elif restored.mission is not None and restored.mission.is_complete():
            # A finished mission restarts fresh (per the docstring contract) —
            # restoring it would idle the reasoner on a completed queue.
            self.get_logger().info(
                "ladder persistence: snapshot mission is complete; starting fresh",
            )

    def _maybe_load_memory(self) -> None:
        """Load the self-maintained ``MEMORY.md`` into the ``## MEMORY`` block (§3).

        Read path (Phase 4b): when the ``memory_md_path`` ROS parameter is set, parse
        the file (or start empty if absent) and render it as the reasoner's persistent
        ``## MEMORY`` context section. Write path (Phase 4c): record the path + load the
        ``<MEMORY.md>.archive.jsonl`` recall log, and advertise the ``memory_write`` /
        ``memory_search`` tools by flipping ``memory_available`` on the palette.
        Advisory only — never gates the safety kernel.
        """
        path = self.get_parameter("memory_md_path").get_parameter_value().string_value
        if not path:
            return
        p = pathlib.Path(path)
        try:
            text = p.read_text(encoding="utf-8") if p.exists() else ""
        except OSError as exc:
            self.get_logger().warning(f"memory: failed to read {path!r}: {exc}; starting empty")
            text = ""
        self._memory_store = MemoryStore.from_markdown(text)
        self._memory_md_path = p
        self._memory_archive = self._load_memory_archive(p)
        self._renderer.set_memory_block(self._render_memory_block())
        if not self._palette.memory_available:
            self._palette = self._palette.model_copy(update={"memory_available": True})
        self.get_logger().info(
            f"memory: loaded {len(self._memory_store.entries)} entries "
            f"(+{len(self._memory_archive)} archived) from {path!r}; write tools enabled",
        )

    def _render_memory_block(self) -> str:
        """Render the ``## MEMORY`` block under the ``memory_context_cap`` param (Phase 5)."""
        assert self._memory_store is not None
        cap = self.get_parameter("memory_context_cap").get_parameter_value().integer_value
        return self._memory_store.to_context_block(cap=cap if cap > 0 else None)

    @staticmethod
    def _memory_archive_path(memory_md_path: pathlib.Path) -> pathlib.Path:
        """The append-only recall log beside the ``MEMORY.md`` (MemGPT archival store)."""
        return memory_md_path.with_name(memory_md_path.name + ".archive.jsonl")

    def _load_memory_archive(self, memory_md_path: pathlib.Path) -> list[MemoryEntry]:
        """Parse the archival JSONL recall log (one entry per line); ``[]`` if absent/bad."""
        archive_path = self._memory_archive_path(memory_md_path)
        if not archive_path.exists():
            return []
        entries: list[MemoryEntry] = []
        try:
            for line in archive_path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                rec = json.loads(line)
                entries.append(
                    MemoryEntry(
                        section=rec["section"],
                        content=rec["content"],
                        importance=float(rec.get("importance", 0.5)),
                        timestamp=rec.get("timestamp", ""),
                        status=rec.get("status", "stale"),
                    )
                )
        except (OSError, ValueError, KeyError) as exc:
            self.get_logger().warning(
                f"memory: failed to read archive {archive_path!r}: {exc}; starting empty",
            )
            return []
        return entries

    def _maybe_load_spatial_memory(self) -> None:
        """Wire the spatial-memory backend at ``on_configure`` (``build_spatial_memory``).

        No-op when a ``spatial_memory`` backend was injected at construction (declared
        ``nav_goals_json`` is then not seeded, and that is logged). When the reasoner owns
        the backend it keeps a ``_spatial_memory_writer`` only if a path or live ingest
        asked for one, so the tick folds detections in exactly then.
        """
        path = self.get_parameter("spatial_memory_path").get_parameter_value().string_value
        ingest = self.get_parameter("spatial_memory_ingest").get_parameter_value().bool_value
        goals_json = self.get_parameter("nav_goals_json").get_parameter_value().string_value
        if self._injected_spatial_memory is not None:
            if goals_json:
                log.warning(
                    "reasoner.spatial_memory.nav_goals_not_seeded",
                    reason="nav_goals_json is set but a spatial_memory backend was injected: "
                    "the declared navigation goals are NOT seeded into it",
                )
            return
        # A backend kept from a configure that failed later is this node's own: rebuild it
        # from the current parameters (a station pose may have changed since).
        self._spatial_memory = None
        self._spatial_memory_writer = None
        self._spatial_places_only = False
        # A rebuilt memory has seen no batch yet; an old stamp would mark loaded
        # objects "seen now".
        self._latest_batch_ns = None
        self._palette = self._palette.model_copy(
            update={"spatial_memory_available": False, "places_only": False}
        )
        built = build_spatial_memory(
            path, ingest, goals_json, now_ns=self.get_clock().now().nanoseconds
        )
        for warning in built.warnings:
            log.warning("reasoner.spatial_memory.build_warning", detail=warning)
        if built.memory is None:
            return
        self._spatial_memory = built.memory
        self._spatial_memory_writer = built.memory if built.writable else None
        self._spatial_places_only = built.places_only
        self._palette = self._palette.model_copy(
            update={"spatial_memory_available": True, "places_only": built.places_only}
        )
        node_count = len(built.memory.to_scene_graph().nodes)
        tools = "resolve_place" if built.places_only else "recall_object / resolve_place"
        self.get_logger().info(
            f"on_configure: {built.origin} ({node_count} nodes; ingest={ingest}); "
            f"{tools} tools enabled",
        )
        # Publish the (possibly empty) map once now so the dashboard shows it
        # before the first heartbeat tick (which re-emits on the 0.2 Hz cadence).
        self._emit_scene_objects_span()

    # Repopulates collectors that restart while the scene stays unchanged.
    _SCENE_OBJECTS_KEEPALIVE_S: float = 60.0

    def _emit_scene_objects_span(self) -> None:
        """Publish the remembered objects as a ``world.scene_objects`` span.

        Advisory dashboard telemetry only (never a safety input). No-op without a
        spatial-memory backend; failures are swallowed at DEBUG. Backend today is
        the preloaded ``spatial_memory_path`` map; post PR #229 (perception →
        spatial-memory object lift) World-State becomes the canonical emitter.

        Emit-on-change: called every 0.2 Hz heartbeat, but an unchanged scene
        re-emits only every ``_SCENE_OBJECTS_KEEPALIVE_S``. The change key is
        SEMANTIC (id/label/pose to 1 cm/is_container) since detector ingest bumps
        ``last_seen_ns``/``observation_count`` and jitters ``pose`` every snapshot,
        so an exact-payload hash would never suppress anything.
        """
        if self._spatial_memory is None:
            return
        try:
            import time as _time

            from openral_world_state import emit_scene_objects_span

            graph = self._spatial_memory.to_scene_graph()
            # Which objects the latest batch saw ("seen now" on the dashboard): part
            # of the key, so a visibility change re-emits but a new stamp alone not.
            seen_now = frozenset(
                node.node_id
                for node in graph.nodes
                if node.kind is SpatialNodeKind.OBJECT
                and node.last_seen_ns == self._latest_batch_ns
            )
            key: tuple[object, ...] = (
                seen_now,
                *sorted(
                    (
                        node.node_id,
                        node.label,
                        *(round(value, 2) for value in node.pose.xyz),
                        node.is_container,
                        node.state.value,
                    )
                    for node in graph.nodes
                    if node.kind is SpatialNodeKind.OBJECT
                ),
            )
            now = _time.monotonic()
            if (
                key == self._scene_objects_key
                and now - self._scene_objects_emitted_monotonic < self._SCENE_OBJECTS_KEEPALIVE_S
            ):
                return
            emit_scene_objects_span(
                graph, source_node=self.get_name(), latest_batch_ns=self._latest_batch_ns
            )
            self._scene_objects_key = key
            self._scene_objects_emitted_monotonic = now
        except Exception as exc:  # reason: telemetry must never break the tick
            self.get_logger().debug(f"scene-objects span emit failed: {exc!s}")

    def _ingest_detected_objects(self, world_state: Any) -> None:
        """Fold a snapshot's ``detected_objects`` into the owned SpatialMemory.

        No-op unless the reasoner owns a writable backend (``spatial_memory_ingest``
        or a preloaded map) and the snapshot carries a detection list. The list is
        the world-state object memory's whole remembered set, so a node it no
        longer carries was evicted there and is marked absent (issue #636) — an
        empty list included. Accrual is
        advisory: failures degrade at DEBUG so a hiccup never disturbs the tick.
        Uses the snapshot's ``stamp_ns`` for recency (deterministic in sim),
        falling back to wall-clock.
        """
        writer = self._spatial_memory_writer
        if writer is None or world_state is None:
            return
        objects = getattr(world_state, "detected_objects", None)
        if objects is None:
            return
        try:
            now_ns = int(getattr(world_state, "stamp_ns", 0)) or time.time_ns()
            touched = writer.ingest_detected_objects(objects, now_ns=now_ns, follow_eviction=True)
            self._latest_batch_ns = now_ns
            if not objects:
                return  # an empty batch saw nothing: no object is "seen now" any more
            self.get_logger().debug(
                f"spatial-memory ingest: {len(touched)} node(s) from {len(objects)} detection(s)",
            )
        except Exception as exc:  # reason: memory accrual must never break the tick
            self.get_logger().debug(f"spatial-memory ingest failed: {exc!s}")

    def _collect_playbooks_block(
        self, manifests: list[RSkillManifest], paths: list[pathlib.Path]
    ) -> str:
        """Render the ``## PLAYBOOKS`` block from installed, matched playbook rSkills.

        Reasoner playbooks, Phase 3: for each ``kind: playbook`` manifest this robot satisfies
        (embodiment + capability flags), read its ``PLAYBOOK.md`` body and render it
        for the system prompt. Returns ``""`` when none match.
        """
        from openral_core.exceptions import ROSCapabilityMismatch
        from openral_rskill.loader import rSkill

        entries: list[tuple[str, str]] = []
        for manifest, path in zip(manifests, paths, strict=True):
            if manifest.kind != "playbook" or manifest.playbook is None:
                continue
            if self._robot_capabilities is not None:
                try:
                    rSkill.check_capabilities(manifest, self._robot_capabilities)
                except ROSCapabilityMismatch as exc:
                    self.get_logger().info(f"playbook {manifest.name!r} not installed: {exc}")
                    continue
            body_path = (path.parent / manifest.playbook.body_uri).resolve()
            try:
                body = body_path.read_text(encoding="utf-8")
            except OSError as exc:
                self.get_logger().warning(
                    f"playbook {manifest.name!r}: cannot read body {body_path}: {exc}",
                )
                continue
            # Label with the bare playbook name (strip the ``<org>/rskill-`` prefix):
            # the full machine id reads like an executable skill id and tempts the
            # LLM to call ``execute_rskill`` on the playbook itself (a
            # playbook is an SOP to follow, never a dispatch target).
            label = manifest.name.split("/")[-1].removeprefix("rskill-")
            entries.append((f"{label} — {manifest.playbook.trigger}", body))
        if entries:
            self.get_logger().info(f"playbooks: injected {len(entries)} into the system prompt")
        return render_playbooks_block(entries)

    def _emit_robot_manifest(
        self, description: RobotDescription, installed: list[RSkillManifest]
    ) -> None:
        """Send the robot manifest to the dashboard (ADR-0129 Interface A).

        Runs on every palette seed — at configure and on ``/openral/skill_registry_changed``
        — so the dashboard's actions follow the installed rSkills. Skills ride on the same
        ``rskill_matches_robot`` predicate as the palette; the write-controls and
        remote-control flags are read from the env the dashboard also inherits. Skipped
        when the launch set no ``manifest_runtime_json`` (no deploy runtime to describe).
        """
        from openral_core import (
            REMOTE_CONTROL_ENV,
            UNIT_SERIAL_ENV,
            WRITE_CONTROLS_ENV,
            DeployRuntime,
            build_robot_manifest,
            robot_instance_id,
        )
        from openral_observability.producer import emit_robot_manifest

        raw = self.get_parameter("manifest_runtime_json").get_parameter_value().string_value
        if not raw:
            return
        serial = self.get_parameter("manifest_unit_serial").get_parameter_value().string_value
        try:  # advisory telemetry: a bad manifest never takes the reasoner down
            manifest = build_robot_manifest(
                description,
                DeployRuntime.model_validate_json(raw),
                installed,
                bridge_on=self.get_parameter("manifest_bridge_on").get_parameter_value().bool_value,
                write_controls=os.environ.get(WRITE_CONTROLS_ENV) == "1",
                remote_control=os.environ.get(REMOTE_CONTROL_ENV) == "1",
                commercial_deployment=self._commercial_deployment,
                unit_serial=serial or os.environ.get(UNIT_SERIAL_ENV) or None,
                instance_id=robot_instance_id(),
            )
            emit_robot_manifest(manifest)
        except ValueError as exc:  # pydantic's ValidationError is a ValueError
            self.get_logger().warning(f"robot manifest not emitted: {exc}")
            return
        self.get_logger().info(
            f"robot manifest emitted: {len(manifest.panels)} panels, "
            f"{len(manifest.actions)} actions"
        )

    def _maybe_seed_palette_from_search_paths(self) -> None:  # noqa: PLR0912, PLR0915  # reason: linear palette-seed pipeline (load → capability filter → ros-server probe → state-contract probe → import-deps probe → build); splitting hides the filter order
        """Populate the palette from in-tree ``rskills/<id>/rskill.yaml`` files.

        Triggered once at lifecycle ``on_configure``. Reads two ROS parameters
        set by the launch: ``robot_yaml`` (absolute path to
        ``robots/<id>/robot.yaml``, loaded via ``RobotDescription.from_yaml``;
        its ``capabilities`` becomes the filter basis for
        ``build_tool_palette``, replacing a ``None`` constructor-supplied
        ``_robot_capabilities``) and ``rskill_search_paths`` (glob roots for
        ``*/rskill.yaml``; empty/unset skips the seed step). Failure of either
        path is non-fatal (falls back to the ``/openral/skill_registry_changed``
        refresh path); per-file errors are warned, not raised.
        """
        from openral_core import RobotDescription, RSkillManifest

        robot_yaml: str = self.get_parameter("robot_yaml").get_parameter_value().string_value
        search_paths_raw: list[str] = list(
            self.get_parameter("rskill_search_paths").get_parameter_value().string_array_value,
        )
        search_paths = [p for p in search_paths_raw if p]

        # Reasoner-managed background services — merge any deploy-time lifecycle peer node ids
        # (e.g. /openral_slam_toolbox when --enable-slam was passed) into
        # the palette's `node_ids` set so the Reasoner's LLM can target
        # them via LifecycleTransitionTool. The seed list comes from the
        # `lifecycle_peer_node_ids` ROS parameter; empty entries skipped. Merged BEFORE the
        # skill-seed early returns: `_dispatch_lifecycle_transition` and the decoder both
        # refuse a node outside `node_ids`, so a deploy without `robot_yaml` /
        # `rskill_search_paths` must still be able to transition its configured peers.
        peer_ids: list[str] = list(
            self.get_parameter("lifecycle_peer_node_ids").get_parameter_value().string_array_value
        )
        self._palette = self._palette.model_copy(
            update={"node_ids": self._palette.node_ids | frozenset(p for p in peer_ids if p)},
        )

        if not robot_yaml or not search_paths:
            return

        try:
            description = RobotDescription.from_yaml(robot_yaml)
        except (OSError, ValueError) as exc:
            self.get_logger().warning(
                f"palette seed skipped: failed to load robot_yaml={robot_yaml!r}: {exc}",
            )
            return
        self._robot_capabilities = description.capabilities
        # Reasoner playbooks, Decision 2.1 — render the static robot self-model once and
        # surface it as the reasoner's `## ROBOT` context section so the LLM can
        # judge reach/view feasibility before dispatching a skill.
        self._renderer.set_robot_model(
            render_robot_self_model(description), base_frame=description.base_frame
        )

        manifests: list[RSkillManifest] = []
        manifest_paths: list[pathlib.Path] = []
        for root_str in search_paths:
            root = pathlib.Path(root_str)
            if not root.exists():
                self.get_logger().warning(
                    f"palette seed: rskill_search_path {root_str!r} does not exist; skipping",
                )
                continue
            manifest_paths.extend(sorted(root.glob("*/rskill.yaml")))

        loaded_paths: list[pathlib.Path] = []
        for path in manifest_paths:
            try:
                manifest = RSkillManifest.from_yaml(str(path))
            except (OSError, ValueError) as exc:
                self.get_logger().warning(
                    f"palette seed: skipping unloadable rskill {path!s}: {exc}",
                )
                continue
            manifests.append(manifest)
            loaded_paths.append(path)
            # Feed the pre-dispatch VRAM gate from the SAME manifests the LLM is offered.
            # `_manifest_for_rskill` otherwise falls back to the install registry
            # (`~/.local/share/openral/rskills.json`), which a search-path-seeded palette
            # never populates — `_refuse_unfittable_vla` then early-returns `False` for
            # every VLA. Observed live 2026-08-04: `molmoact2-multi-so101` (4.0 GB +
            # 5.5 GB reward on an 8 GB card) was flagged "will be refused" by the CLI
            # preflight, then dispatched and cancelled as KIND_TIMEOUT after burning the
            # full 20 s patience ceiling — a VRAM refusal reported as a timeout.
            self._manifests_by_id.setdefault(manifest.name, manifest)

        # Reasoner playbooks, Phase 3 — collect installed, capability-matched `kind: playbook`
        # rSkills and render their PLAYBOOK.md bodies into the `## PLAYBOOKS`
        # system-prompt block. Playbooks are role:s2 (excluded from the ExecuteSkill
        # palette); they reach the LLM as authored decision-procedure *content*.
        self._playbooks_block = self._collect_playbooks_block(manifests, loaded_paths)

        merged_node_ids = self._palette.node_ids

        # Capability-filter FIRST: drop manifests whose embodiment_tags / sensors_required /
        # actuators_required / kind / license don't match this robot; only then probe
        # import-deps on the survivors. Deps-first would generate noisy warnings for
        # manifests never in the palette anyway — e.g. on ``panda_mobile``, ``xvla-libero``
        # targets ``franka_panda`` (filtered by embodiment) but deps-first would still emit
        # "dropping rSkill 'xvla-libero': No module named 'xvla'".
        capability_palette = build_tool_palette(
            installed_skills=manifests,
            robot_capabilities=self._robot_capabilities,
            sensor_ids=self._palette.sensor_ids,
            node_ids=merged_node_ids,
            commercial_deployment=self._commercial_deployment,
            allowed_rskill_ids=self._allowed_rskill_ids,
        )
        capability_matched_ids = capability_palette.execute_rskill_ids
        capability_matched = self._without_refused_base_motion(
            [m for m in manifests if m.name in capability_matched_ids]
        )

        # Wrapped-ROS server availability filter: drop ``ros_action``/``ros_service`` rSkills
        # whose ``ros_integration.interface_name`` isn't advertised on the ROS graph. Without
        # this the reasoner LLM dispatches nav2/moveit/look-at wrapper skills against absent
        # backends and the adapter raises ``ROSConfigError: action server X did not come up
        # within 15.0s`` per dispatch (a 15s ERROR per autonomous tick); the operator has to
        # bring up MoveIt/Nav2/gripper controllers separately, so we filter at boot. Best-effort:
        # servers that come up later don't auto-re-enter the palette until the next
        # ``/openral/skill_registry_changed`` refresh (fine for deploy-sim; mid-run additions
        # are rare).
        topic_names_and_types = self.get_topic_names_and_types()
        graph_topics = {name for name, _ in topic_names_and_types}
        ros_server_available: list[RSkillManifest] = []
        for m in capability_matched:
            if m.kind not in ROS_WRAPPER_KINDS:
                ros_server_available.append(m)
                continue
            integration = m.ros_integration
            if integration is None:
                # Manifest declares wrapped-ROS but no integration —
                # the schema enforces this, so this is defensive.
                self.get_logger().warning(
                    f"palette: dropping rSkill {m.name!r} (kind={m.kind!r}): "
                    f"manifest is missing required ros_integration block."
                )
                continue
            interface_name = integration.interface_name
            # Action servers advertise ``<name>/_action/feedback``,
            # ``..goal``, etc. Services advertise ``<name>`` as a service
            # not a topic, so check ``get_service_names_and_types`` too.
            action_present = any(t.startswith(f"{interface_name}/_action/") for t in graph_topics)
            service_present = False
            if m.kind == "ros_service":
                service_names = {s for s, _ in self.get_service_names_and_types()}
                service_present = interface_name in service_names
            if not (action_present or service_present):
                self.get_logger().warning(
                    f"palette: dropping rSkill {m.name!r} (kind={m.kind!r}): "
                    f"interface {interface_name!r} is not advertised on the "
                    f"ROS graph. The wrapped server isn't running in this "
                    f"deployment — bring it up (e.g. via the matching "
                    f"controller / Nav2 / MoveIt launch include) and "
                    f"retrigger the palette via "
                    f"/openral/skill_registry_changed, or pick a different "
                    f"rSkill."
                )
                continue
            ros_server_available.append(m)
        capability_matched = ros_server_available

        # State-contract compatibility filter: drop VLA rSkills whose ``state_contract.dim``
        # is incompatible with the robot's joint count. The deploy_sim observation pipeline
        # feeds the HAL's raw ``JointState`` (one float per joint); wrapped-state-layout VLAs
        # (``rc365``/``human300_16d``/``libero``/``gr1``) expect the SIM ADAPTER's composed
        # shape instead, and dispatching one mid-run raises ``ROSConfigError: expects a 16-D
        # state for state_layout=..., got 10-D``. Pre-filtering at palette seed turns that 5 Hz
        # dispatch failure into a single boot-time warning. Wrapped-ROS skills
        # (``kind: ros_action``/``ros_service``) bypass this — they don't consume
        # ``observation.state``, so any state_contract on them is informational. A skill
        # whose manifest sets ``policy_extras.use_world_state_policy_state`` is fed
        # ``WorldState.policy_state`` instead of the joint vector: it is gated on a live
        # ``/openral/policy_state`` publisher, not on the joint count (issue #474). The HAL
        # and the reasoner autostart independently, so a skill dropped for a missing
        # publisher is re-admitted by ``_watch_for_policy_state`` once one appears, and an
        # admitted one dropped again if the HAL deactivates and takes its publisher down.
        n_joints = len(description.joints)
        policy_state_published = self.count_publishers(_POLICY_STATE_TOPIC) > 0
        state_compatible: list[RSkillManifest] = []
        for m in capability_matched:
            verdict = _state_contract_verdict(
                m, n_joints, policy_state_published=policy_state_published
            )
            sc_dim = m.state_contract.dim if m.state_contract is not None else None
            sc_layout = m.state_contract.layout if m.state_contract is not None else None
            if verdict == "admit":
                state_compatible.append(m)
            elif verdict == "assembler":
                # The skill_runner injects a live TF lookup at step time so the
                # manifest-declared bindings resolve against the real /tf graph.
                self.get_logger().info(
                    f"palette: admitting rSkill {m.name!r} "
                    f"(model_family={m.model_family!r}): "
                    f"wrapped task-space layout {sc_layout!r} "
                    f"(dim={sc_dim}) has a registered assembler "
                    "in openral_state_adapter. "
                    "The skill_runner will assemble observation."
                    "state from live /tf at step time."
                )
                state_compatible.append(m)
            elif verdict == "policy_state":
                self.get_logger().info(
                    f"palette: admitting rSkill {m.name!r} "
                    f"(model_family={m.model_family!r}): "
                    "policy_extras.use_world_state_policy_state feeds it "
                    f"WorldState.policy_state from {_POLICY_STATE_TOPIC} instead of this "
                    f"robot's {n_joints}-joint vector; the skill_runner checks that "
                    f"vector against state_contract.dim={sc_dim} at step time."
                )
                state_compatible.append(m)
            elif verdict == "no_policy_state":
                self.get_logger().warning(
                    f"palette: dropping rSkill {m.name!r} "
                    f"(model_family={m.model_family!r}): "
                    "policy_extras.use_world_state_policy_state needs "
                    f"WorldState.policy_state, but {_POLICY_STATE_TOPIC} has no "
                    "publisher (this deployment's HAL backend produces none, or has "
                    "not published yet). Re-checking every "
                    f"{_POLICY_STATE_WATCH_S:g} s."
                )
            elif verdict == "no_assembler":
                # Informational drop: the layout is a task-space composite the in-tree
                # deploy_sim path doesn't synthesise. Register an assembler under
                # python/state_adapter/src/openral_state_adapter/layouts/<layout>.py
                # to admit this rSkill.
                self.get_logger().info(
                    f"palette: skipping rSkill {m.name!r} "
                    f"(model_family={m.model_family!r}): targets "
                    f"wrapped task-space layout {sc_layout!r} "
                    f"(dim={sc_dim}); no assembler registered "
                    "in openral_state_adapter for this layout. "
                    "Add one or run via "
                    "``openral sim run --rskill ...``."
                )
            else:
                # A slot contract naming a strict subset of the robot's joints
                # (an OpenArm skill on the OpenAMRobot v2's base + lift + OpenArm):
                # the runner's codec gathers exactly those joints by name.
                from openral_rskill._policy_io import slot_state_joint_names

                try:
                    slot_names = slot_state_joint_names(m, description)
                except ROSConfigError as exc:
                    slot_names = None
                    self.get_logger().warning(f"palette: rSkill {m.name!r}: {exc}")
                if slot_names is not None:
                    self.get_logger().info(
                        f"palette: admitting rSkill {m.name!r}: its action_contract "
                        f"slots name {len(slot_names)} of this robot's {n_joints} "
                        "joints; the runner feeds the policy those joints by name."
                    )
                    state_compatible.append(m)
                    continue
                self.get_logger().warning(
                    f"palette: dropping rSkill {m.name!r} "
                    f"(model_family={m.model_family!r}): "
                    f"state_contract.dim={sc_dim} (layout={sc_layout!r}) "
                    f"is incompatible with this robot's joint count "
                    f"({n_joints}). Pick a state-compatible rSkill "
                    f"for ``deploy sim``."
                )
        if any(m.reads_world_state_policy_state for m in capability_matched):
            self._policy_state_published_at_seed = policy_state_published
            self._arm_policy_state_watch()
        else:
            self._cancel_policy_state_watch()

        # Action-mode executability filter (deploy-path-aware action-mode palette gate): drop VLA
        # rSkills whose action vector drives a ControlMode the deploy path can't execute. The
        # state-contract filter above gates the *input* (state dim vs joint count); this gates the
        # *output*. Without it a cartesian/OSC skill gets offered to the LLM on a joint-only robot
        # and fails at runtime — the n_dof / control-mode mismatch surfaces as a mid-run estop
        # instead of a single boot-time warning. ``hal_mode`` selects the executable set: ``"sim"``
        # admits the robosuite-OSC default set even on a joint-only physical robot; ``"real"``
        # admits only the robot's declared ``supported_control_modes``. Non-vla skills
        # (``ros_action`` / ``ros_service``) pass through — they don't emit an ``ActionChunk`` from
        # a learned action vector.
        hal_mode = self.get_parameter("hal_mode").get_parameter_value().string_value
        if hal_mode == "sim":
            executable_modes = set(SIM_EXECUTABLE_CONTROL_MODES)
        else:
            executable_modes = {
                ControlMode(x) for x in description.capabilities.supported_control_modes
            }
        executable_repr = sorted(c.value for c in executable_modes)
        action_executable: list[RSkillManifest] = []
        for m in state_compatible:
            if m.kind in POLICY_KINDS:
                legacy_ok = _action_executable(m, description, hal_mode)
                # Shared TaskSpace action-space contract, Phase 2 — shadow the canonical TaskSpace
                # gate alongside the legacy mode check (warn-only; the legacy verdict still decides
                # the drop). Surfaces cross-layer mismatches the ``_action_executable`` mode-set
                # check misses — an EE-addressed slot naming an end-effector the robot does not
                # declare, or a joint segment wider than the robot's joint count. Phase 4 makes
                # ``task_space_compatible`` authoritative.
                ts_warning = task_space_disagreement(m, description, hal_mode, legacy_ok)
                if ts_warning is not None:
                    self.get_logger().warning(ts_warning)
                if not legacy_ok:
                    required_repr = sorted(c.value for c in _required_control_modes(m))
                    self.get_logger().warning(
                        f"palette: dropping rSkill {m.name!r} "
                        f"(model_family={m.model_family!r}): requires control modes "
                        f"{required_repr} which are not executable on this deployment "
                        f"(hal_mode={hal_mode!r}; executable={executable_repr}). "
                        f"Pick an action-compatible rSkill or bring up a controller "
                        f"that executes these modes."
                    )
                    continue
            action_executable.append(m)

        # Import-deps filter on capability-matched survivors only.
        # Skills whose family is unknown to
        # ``policy_deps._FAMILY_REQUIRED_IMPORTS`` survive the filter —
        # better to surface a clearer factory-side error at dispatch
        # time than to silently drop a skill an out-of-tree family
        # registered. We probe ONCE at on_configure so the operator
        # sees a single warning per dropped skill with the actionable
        # install command instead of every ``execute_rskill`` dispatch
        # failing at goal-execute time with a confusing stack trace
        # through three layers of lerobot imports.
        from openral_sim.policy_deps import filter_importable_manifests

        importable = filter_importable_manifests(
            action_executable,
            log_fn=self.get_logger().warning,
        )
        n_dropped = len(capability_matched) - len(importable)

        new_palette = build_tool_palette(
            installed_skills=importable,
            robot_capabilities=self._robot_capabilities,
            sensor_ids=self._palette.sensor_ids,
            node_ids=merged_node_ids,
            commercial_deployment=self._commercial_deployment,
            allowed_rskill_ids=self._allowed_rskill_ids,
            # Active object search — preserve the read-only query tools when a spatial-memory
            # backend is wired; `_maybe_load_spatial_memory` runs before this seed
            # and a rebuild without the flag would silently drop recall_object /
            # resolve_place.
            spatial_memory_available=self._spatial_memory is not None,
            places_only=self._spatial_places_only,
            detector_available=self._detector_available,
            scene_query_available=self._scene_query_available,
            task_progress_available=self._task_progress_available,
            # Same preservation for the memory tools: `_maybe_load_memory`
            # runs before this seed, and a rebuild omitting the flag silently
            # dropped memory_write / memory_search in every deploy that set
            # both `memory_md_path` and `rskill_search_paths`.
            memory_available=self._memory_store is not None,
            object_tracking=self._object_tracking_on(),
            grasp_hand_required=self._grasp_hand_required(),
        )
        # ``importable`` descends from ``capability_matched_ids``
        # (``capability_palette.execute_rskill_ids``), which by design never contains a
        # ``kind: detector``/``segmenter`` manifest — they are perception producers, not
        # ExecuteRskill-dispatchable (``build_tool_palette`` docstring). So the ``new_palette``
        # just built from ``importable`` always has EMPTY ``continuous_detectors`` /
        # ``on_demand_detectors``, regardless of what is actually on this robot's manifest set:
        # the correctly embodiment-filtered versions were computed above, on the full
        # ``manifests`` list, purely to derive ``capability_matched_ids`` — then discarded.
        #
        # Observed live: with `--object-detector-locator rskills/omdet-turbo-locator/rskill.yaml`
        # on a franka_panda deploy, `detector_available` (a separate bool, correctly threaded
        # through above) offered the `locate_in_view` tool, but its `known_aliases` was always
        # empty — the LLM had a real, active locator to route to and no way to name it, and
        # `locate_in_view(detector="")` still worked only because there happened to be exactly
        # one locator for `resolve_locate_in_view_detector`'s empty-string default path to land
        # on; a second locator would have been permanently unreachable.
        new_palette = new_palette.model_copy(
            update={
                "continuous_detectors": capability_palette.continuous_detectors,
                "on_demand_detectors": capability_palette.on_demand_detectors,
            }
        )
        self._log_allowed_rskills(manifests, _palette_without(new_palette, self._retired_rskills))
        self.set_palette(new_palette)
        # The dashboard offers the skills the palette admits, after every filter above
        # (servers up, state contract, action mode, import deps) and minus the retired
        # ones, never more. Kept so a retire re-emits it.
        self._manifest_inputs = (description, importable)
        self._emit_admitted_robot_manifest()
        self.get_logger().info(
            f"palette seeded from {len(manifest_paths)} manifest(s) "
            f"across {len(search_paths)} path(s): "
            f"{len(self._palette.execute_rskill_ids)} match robot capabilities"
            + (
                f" ({n_dropped} dropped by import-deps filter — see warnings above)"
                if n_dropped
                else ""
            ),
        )

    def _log_allowed_rskills(self, manifests: list[Any], palette: ToolPalette) -> None:
        """Say what the robot's curated rSkill list (``OPENRAL_RSKILLS``) left out.

        At seed and after every registry refresh. A listed rSkill that isn't installed is
        named with the command that installs it; a listed actuating rSkill that is installed
        but out of the palette is named; a list that admits none of them leaves the reasoner
        with no skill to run, which is said plainly (never widened back to every installed
        skill). Listed detectors, playbooks and other non-actuating rSkills aren't tools, so
        they are neither counted nor warned about.
        """
        allowed = self._allowed_rskill_ids
        if allowed is None:
            return
        installed = {m.name.casefold(): m for m in manifests}
        in_palette = {i.casefold() for i in palette.execute_rskill_ids}
        retired = {i.casefold(): why for i, why in self._retired_rskills.items()}
        actuating = [
            i
            for i in sorted(allowed)
            if i not in installed or installed[i].kind in EXECUTE_RSKILL_KINDS
        ]
        # ## RSKILLS shows only these: a listed detector is never admitted as a tool.
        self._declared_actuating = frozenset(actuating)
        for rskill_id in actuating:
            if rskill_id not in installed:
                self.get_logger().warning(
                    f"rSkill list: {rskill_id} is not installed on this robot; "
                    f"install it with: openral rskill install {rskill_id}",
                )
            elif rskill_id in retired:
                self.get_logger().warning(
                    f"rSkill list: {installed[rskill_id].name} is retired "
                    f"({retired[rskill_id]}) until the operator re-admits it "
                    f"({READMIT_RSKILLS_SERVICE})",
                )
            elif rskill_id not in in_palette:
                self.get_logger().warning(
                    f"rSkill list: {installed[rskill_id].name} is installed but can't run on "
                    "this robot now (its embodiment or capabilities, an 'envelope' in its "
                    "manifest, its ROS server, or its import dependencies; see the "
                    "warnings above)",
                )
        self.get_logger().info(
            f"rSkill list: {len(palette.execute_rskill_ids)} of "
            f"{len(actuating)} listed rSkill(s) in the palette",
        )
        if not palette.execute_rskill_ids:
            self.get_logger().error(
                "rSkill list: none of the listed rSkills can run on this robot, so the "
                "reasoner has no skill to dispatch. Change the list on the robot's settings "
                "page on openral.com, or install the listed rSkills.",
            )

    # ── tick + dispatch ─────────────────────────────────────────────────────

    def _handle_suppressed_tick(self, result: Any) -> None:
        """Log a suppressed tick and reflect on an exhausted retry streak.

        The timer-beat gates (``openral_reasoner.core.QUIET_SUPPRESSIONS``: `min_interval`,
        `heartbeat_idle`, `backstop_not_due`, `wait_hold`, …) fire on most beats
        of a healthy run and stay at DEBUG. Everything else is rare and
        operationally important — `retry_cap` in particular used to be silent
        and left operators wondering why their prompt did nothing.
        """
        if result.suppressed_reason in QUIET_SUPPRESSIONS:
            # retry_cap_hold is the steady-state after a capped streak whose
            # context has not moved (the LLM call is skipped entirely) —
            # debug-level like the other quiet suppressions. None of these
            # three touch the streak (no LLM call ran), so the one-shot
            # retry_cap warn latch must survive them: falling through to the
            # clear below re-warned (and re-appended a duplicate ladder
            # reflection) for the SAME unbroken streak after every hold.
            self.get_logger().debug(f"tick suppressed: {result.suppressed_reason}")
            return
        elif result.suppressed_reason == "retry_cap":
            # Warn once per streak, not every heartbeat — otherwise this
            # floods the log while the model keeps re-picking the same call.
            if not self._retry_cap_warned:
                self._retry_cap_warned = True
                cap = self._core.retry_cap if self._core is not None else "N"
                self.get_logger().warning(
                    f"tick suppressed: retry_cap — the identical tool call {cap}+ ticks in "
                    "a row. A new operator prompt resets the streak; otherwise it "
                    "self-clears when the model changes its call. (Repeats logged at debug.)",
                )
                # Reasoner playbooks §2.3 — inject a Reflexion strategy hint into context
                # (once per streak) so the NEXT tick changes approach instead of
                # looping. Appending bumps `seq`, so the next heartbeat runs
                # rather than being suppressed as idle (and releases the
                # pre-call retry_cap_hold, which holds on the capped seq).
                if self._core is not None:
                    tool = self._core.streak_tool
                    self._renderer.append_execution(
                        ExecutionEventRecord(
                            rskill_id="(ladder)",
                            outcome="failed",
                            summary=f"retry ladder exhausted for {tool!r}",
                            reflection=reflect_on_retry_cap(tool, self._core.retry_cap),
                            stamp_ns=self.get_clock().now().nanoseconds,
                        )
                    )
            else:
                self.get_logger().debug("tick suppressed: retry_cap (ongoing streak)")
            # An ongoing retry_cap streak keeps the one-shot latch set.
            return
        else:
            self.get_logger().info(f"tick suppressed: {result.suppressed_reason}")
        # Loud suppressions (palette_empty, …) reach the LLM-facing flow, so a
        # later cap is a fresh event worth re-warning about. Quiet suppressions
        # return above with the latch intact — the streak they interleave with
        # is unbroken. Unsuppressed ticks clear it at the _on_tick call site.
        self._retry_cap_warned = False

    #: Max queued-tick replays one trampoline entry will run. The caps
    #: (retry-cap identity streak, invite/nudge bounds) terminate the
    #: dispatch→tick ping-pong well before this; the constant is a backstop
    #: so a future bug degrades to a logged skip, not an unbounded loop.
    _MAX_TICK_REPLAYS: int = 4

    def _on_tick(
        self,
        *,
        force: bool = False,
        tier: str = "heartbeat",
        trigger: str = "heartbeat",
        coalesced: tuple[str, ...] = (),
    ) -> None:
        """Start one orchestrator pass (single-flight, queued-replay trampoline).

        Several dispatch/verify handlers force a follow-up tick synchronously
        from inside a tick's own dispatch; nesting them would recurse
        ``_on_tick → _dispatch → _on_tick`` with stacked blocking LLM calls on
        the executor thread. Instead, a request arriving while a tick is in
        flight is coalesced (``force`` wins) and replayed after the in-flight
        pass finishes — flat stack, one LLM call at a time. Since #21 the
        blocking LLM phase runs on a worker thread: ``_tick_in_flight`` spans
        prepare → worker round-trip → ``_finish_llm_tick``, and the
        executor stays free in between for goal results, patience timers, and
        Tier-A preemptions.

        Args:
            force: Bypasses ``ReasonerCore``'s ``min_interval`` and
                ``heartbeat_idle`` gates. Set by callbacks that preempt
                (Tier A safety + operator prompts).
            tier: Trigger tier driving this call — ``"A"``/``"B"``/``"C"``/``"D"``
                for the four event tiers, or ``"heartbeat"`` (default) for the
                periodic timer. Recorded on the OTel span as ``reasoner.tier``.
            trigger: The event this tick is for (``prompt``, ``skill_result``,
                ``failure:<source>``, …), recorded as ``reasoner.tick.trigger``.
                A timer beat passes ``"heartbeat"`` and the core names the gate
                that let it through. Requests arriving while a tick is in flight
                are merged; their triggers ride on the replay as
                ``reasoner.tick.coalesced_triggers``.
            coalesced: Triggers merged into this (replayed) request.
        """
        self._tick_requests += 1
        if not self._is_active:
            # Inactive: subscriptions still deliver prompts/failures (they are
            # kept in the renderer for the next activation) but nothing ticks.
            return
        mission = self._renderer.mission
        active = mission.active() if mission is not None else None
        if self._object_query_recovery_pending:
            return
        if active is not None and active.task_id == self._object_query_blocked_task_id:
            return
        if self._tick_in_flight:
            # Coalesce: one replay after the in-flight tick, forced if any request
            # was, carrying every trigger so none is lost from the trace (the
            # events themselves are already in the renderer buffers).
            prev = self._queued_tick
            if prev is None:
                self._queued_tick = (force, tier, (trigger, *coalesced))
            else:
                p_force, p_tier, p_triggers = prev
                keep_new = force and not p_force
                self._queued_tick = (
                    p_force or force,
                    tier if keep_new else p_tier,
                    (*p_triggers, trigger, *coalesced),
                )
            return
        self._tick_in_flight = True
        try:
            llm_in_flight = self._start_tick(
                force=force, tier=tier, trigger=trigger, coalesced=coalesced
            )
        except BaseException:
            self._tick_in_flight = False
            self._queued_tick = None
            self._tick_replays = 0
            raise
        if not llm_in_flight:
            self._release_tick_and_maybe_replay()

    def _release_tick_and_maybe_replay(self) -> None:
        """End the single-flight window; replay the coalesced queued tick, bounded.

        The replay counter accumulates across *consecutive* chained replays
        (the async analog of the old in-loop counter) and resets whenever a
        tick finishes with nothing queued, so the ``_MAX_TICK_REPLAYS``
        backstop still degrades a future ping-pong bug to a logged skip.
        """
        self._tick_in_flight = False
        queued = self._queued_tick
        self._queued_tick = None
        if queued is None:
            self._tick_replays = 0
            return
        self._tick_replays += 1
        if self._tick_replays > self._MAX_TICK_REPLAYS:
            self.get_logger().warning(
                f"tick trampoline: dropped a queued tick after "
                f"{self._MAX_TICK_REPLAYS} replays (tier={queued[1]})",
            )
            self._tick_replays = 0
            return
        q_force, q_tier, q_triggers = queued
        self._on_tick(force=q_force, tier=q_tier, trigger=q_triggers[0], coalesced=q_triggers[1:])

    def _post_to_executor(self, fn: Callable[[], None]) -> None:
        """Marshal ``fn`` onto the rclpy executor thread. Thread-safe.

        Appends to the inbox and wakes the executor via the guard
        condition; ``_drain_executor_inbox`` runs ``fn`` on the next
        spin. After cleanup or ``destroy_node`` (guard detached) the
        callable is dropped and logged at debug — a completion for a torn
        down node has nowhere to run. The read-then-trigger holds
        ``_inbox_guard_lock`` so it cannot interleave with teardown.
        """
        with self._inbox_guard_lock:
            guard = self._inbox_guard
            if guard is None:
                self.get_logger().debug(
                    "post_to_executor: inbox guard released (cleanup/destroy); "
                    "dropping a late worker completion"
                )
                return
            self._executor_inbox.append(fn)
            guard.trigger()

    def _drain_executor_inbox(self) -> None:
        """Guard-condition callback: run every marshaled callable in order."""
        while True:
            try:
                fn = self._executor_inbox.popleft()
            except IndexError:
                return
            try:
                fn()
            except BaseException:
                # Preserve crash semantics (an unexpected error still raises
                # into the executor) but don't strand the remaining inbox.
                with self._inbox_guard_lock:
                    if self._executor_inbox and self._inbox_guard is not None:
                        self._inbox_guard.trigger()
                raise

    def _start_tick(
        self, *, force: bool, tier: str, trigger: str, coalesced: tuple[str, ...]
    ) -> bool:
        """One orchestrator pass: render context → hand the LLM phase to the worker.

        Returns ``True`` when the blocking LLM phase went to the worker
        thread (finish + single-flight release deferred to
        ``_finish_llm_tick``); ``False`` when the tick completed
        synchronously (suppressed by a gate, or no core yet).
        """
        # Decode the latest /openral/world_state_slow IDL message into a
        # Pydantic `WorldState` once — used both for live spatial-memory ingest
        # (below) and, when the core is ready, the LLM context. Without it the
        # WORLD_STATE block in the LLM context just reads "(no snapshot yet)"
        # and the model keeps asking for state instead of dispatching a skill.
        world_state: Any = None
        if self._world_state_msg is not None:
            try:
                from openral_world_state_ros.lifecycle_node import (
                    world_state_from_idl,
                )

                world_state = world_state_from_idl(self._world_state_msg)
            except Exception as exc:  # reason: decode failures stay non-fatal
                self.get_logger().warning(
                    f"world_state_from_idl failed; ticking without snapshot: {exc!s}",
                )
                world_state = None
        # Persistent spatial memory — fold the snapshot's detected_objects into the durable memory
        # we own, then refresh the dashboard's scene-objects view. Both run on
        # every heartbeat, independent of LLM readiness (a preloaded/accumulating
        # map is worth maintaining even before the tool-use client is built).
        self._ingest_detected_objects(world_state)
        self._emit_scene_objects_span()
        # Per-instance memory ids in the context, so a repeated label is nameable.
        self._renderer.set_spatial_memory(
            self._spatial_memory.to_scene_graph() if self._spatial_memory is not None else None
        )
        if self._core is None:
            return False
        self._sync_mission_budget()
        prep = self._core.prepare_tick(
            world_state=world_state,
            renderer=self._renderer,
            palette=self._palette,
            force=force,
            tier=tier,
            trigger=trigger,
            coalesced=coalesced,
        )
        if isinstance(prep, ReasonerTickResult):
            # A suppression gate fired — no LLM call, finish synchronously.
            self._handle_tick_result(prep)
            return False
        if self._llm_pool is None:  # unreachable: pool is built with _core in on_configure
            raise ROSConfigError("reasoner tick with no LLM worker pool — configure first")
        core = self._core
        generation = self._llm_generation
        task_key = self._task_key()

        def _llm_worker() -> None:
            # Worker thread: ONLY the blocking client round-trip. Everything
            # stateful (retry-cap, renderer drain, dispatch) is marshaled
            # back onto the executor thread.
            call: Any = None
            error: BaseException | None = None
            try:
                call = core.run_prepared_llm(prep)
            except Exception as exc:  # reason: marshaled to finish_tick, the single handler
                error = exc
            self._post_to_executor(
                lambda: self._finish_llm_tick(
                    prep, call=call, error=error, generation=generation, task_key=task_key
                )
            )

        self._llm_pool.submit(_llm_worker)
        return True

    def _finish_llm_tick(
        self,
        prep: PreparedTick,
        *,
        call: Any,
        error: BaseException | None,
        generation: int,
        task_key: tuple[int, str | None] | None = None,
    ) -> None:
        """Executor-thread continuation of ``_start_tick`` (worker done).

        Runs ``ReasonerCore.finish_tick`` (bookkeeping + span close),
        handles the result exactly as the synchronous path did, then
        releases the single-flight window and replays the coalesced queued
        tick, if any. A round-trip that lands after deactivate/cleanup
        (generation mismatch) is dropped — the span is closed, nothing
        dispatches. So is a plan for a mission task that ended while the call
        was in flight (``task_key`` mismatch: a verdict completed or abandoned
        it, a new goal replaced it): an ``execute_rskill`` or
        ``decompose_mission`` decided against that task would act on the next
        one blind. The discard is recorded in ``## EXECUTION``.
        """
        if generation != self._llm_generation or self._core is None:
            prep.span.end()
            self.get_logger().info("tick: dropping stale LLM result (lifecycle transitioned)")
            return
        try:
            result = self._core.finish_tick(prep, call=call, error=error)
            if (
                task_key is not None
                and isinstance(
                    result.tool_call, ExecuteRskillTool | DecomposeMissionTool | AbandonTaskTool
                )
                and task_key != self._task_key()
            ):
                self._discard_stale_plan(result.tool_call, task_key)
            else:
                self._handle_tick_result(result)
        except BaseException:
            self._tick_in_flight = False
            self._queued_tick = None
            self._tick_replays = 0
            raise
        self._release_tick_and_maybe_replay()

    def _handle_tick_result(self, result: ReasonerTickResult) -> None:
        """Shared post-tick handling: suppression, error feedback, dispatch."""
        if result.suppressed_reason:
            self._handle_suppressed_tick(result)
            return
        # A tick that was not suppressed (dispatch, error, or no-op) breaks any
        # retry_cap streak — clear the latch so a future streak warns again.
        self._retry_cap_warned = False
        if result.error is not None:
            self.get_logger().warning(f"tick error: {result.error!s}")
            # Reasoner playbooks §2.2/§2.3 — an invalid plan is the model's *own* mistake
            # (malformed JSON args, a non-object payload, a field/rskill_id the
            # palette rejects). Feed it back into the `## EXECUTION` section with
            # a Reflexion hint so the NEXT tick emits a valid call instead of
            # re-issuing the same broken one. (Provider/transport errors —
            # timeout, 403 — are not the model's fault, so they only log.)
            # Appending bumps `seq`, so the next heartbeat runs rather than being
            # suppressed as idle.
            if isinstance(result.error, ROSReasonerInvalidPlan):
                self._renderer.append_execution(
                    ExecutionEventRecord(
                        rskill_id="(invalid-plan)",
                        outcome="failed",
                        summary=f"undecodable tool call: {result.error!s}",
                        reflection=reflect_on_invalid_plan(str(result.error)),
                        stamp_ns=self.get_clock().now().nanoseconds,
                    )
                )
            elif self._core is not None and self._core.llm_gave_up and not self._llm_handoff_sent:
                # Deadline fallback (CLAUDE.md §3): every bounded retry failed, so the
                # reasoner stops re-sending and hands the situation to the operator.
                self._llm_handoff_sent = True
                self._handoff_to_operator(
                    f"The planner model failed {len(LLM_ERROR_BACKOFF_S) + 1} calls in a row "
                    f"(last: {result.error!s:.200}). I stopped retrying; send a prompt to "
                    "try again.",
                )
            return
        self._llm_handoff_sent = False
        if result.tool_call is None:
            return
        self._dispatched_calls.append(result.tool_call)
        self._dispatch(result.tool_call, traceparent=result.traceparent)

    def _dispatch(self, call: Any, *, traceparent: str | None = None) -> None:  # noqa: PLR0911, PLR0912  # reason: one return/branch per tool variant — a flat dispatch table is clearer than collapsing the isinstance branches
        """Route a typed tool call onto the ROS graph.

        ``EmitPromptTool`` publishes inline. ``ExecuteRskillTool``
        sends an action goal on ``/openral/execute_rskill`` and wires
        feedback/result/timeout into ``/openral/failure/rskill``.
        ``LifecycleTransitionTool`` calls ``<node>/change_state``.
        ``ReloadGstPipelineTool`` remains a log-and-acknowledge
        stub pending the F6 sensor-package service IDL.
        """
        # Active object search §3 — any non-search dispatch ends the search episode, so the
        # cascade bound counts only *consecutive* spatial queries (incl. the live
        # locate_in_view — see _resets_search_episode).
        if _resets_search_episode(call):
            self._spatial_search.reset()
            self._locate_escalated.clear()
        if isinstance(call, EmitPromptTool):
            self._dispatch_emit_prompt(call, traceparent=traceparent)
            return
        if isinstance(call, ExecuteRskillTool):
            self._dispatch_execute_rskill(call, traceparent=traceparent)
            return
        if isinstance(call, LifecycleTransitionTool):
            self._dispatch_lifecycle_transition(call)
            return
        if isinstance(call, RecallObjectTool | ResolvePlaceTool):
            self._dispatch_spatial_query(call, traceparent=traceparent)
            return
        if isinstance(call, LocateInViewTool):
            self._dispatch_locate_in_view(call, traceparent=traceparent)
            return
        if isinstance(call, QuerySceneTool):
            self._dispatch_query_scene(call, traceparent=traceparent)
            return
        if isinstance(call, ClearHoldTool):
            self._dispatch_clear_hold(call)
            return
        if isinstance(call, QueryTaskProgressTool):
            self._dispatch_query_task_progress(call, traceparent=traceparent)
            return
        if isinstance(call, MemoryWriteTool):
            self._dispatch_memory_write(call, traceparent=traceparent)
            return
        if isinstance(call, MemorySearchTool):
            self._dispatch_memory_search(call, traceparent=traceparent)
            return
        if isinstance(call, DecomposeMissionTool):
            self._dispatch_decompose_mission(call)
            return
        if isinstance(call, AbandonTaskTool):
            self._dispatch_abandon_task(call, traceparent=traceparent)
            return
        if isinstance(call, WaitTool):
            # Deliberate no-op: the LLM chose to observe. The rationale is
            # already on the reasoner span (ReasonerCore logs it); nothing to
            # dispatch, no state change, no re-prompt.
            self.get_logger().debug(f"dispatch: wait — {call.rationale or 'no rationale'}")
            return
        if isinstance(call, ReloadGstPipelineTool):
            # F6 sensor-package service IDL (e.g.
            # openral_sensor_msgs/srv/ReloadGstPipeline) is not yet on
            # disk; the client harness is a one-liner once the schema
            # lands. Logged at warning so it surfaces in operator logs
            # without spamming when the reasoner picks the tool
            # repeatedly.
            self.get_logger().warning(
                f"dispatch: reload_gst_pipeline sensor_id={call.sensor_id!r} ignored — "
                "F6 sensor-package service IDL not yet on disk (see GH-126).",
            )
            self._note_outcome(
                "reload_gst_pipeline",
                f"{call.sensor_id}: not supported on this stack yet; nothing changed",
                ok=False,
                reflection="do not retry it; carry on with the sensors as they are.",
            )
            return
        self.get_logger().warning(f"dispatch: unhandled tool call {type(call).__name__}")

    def _emit_prompt_publisher(self, target_topic: str) -> Any:
        """The ``PromptStamped`` publisher for ``target_topic`` (cached per topic).

        Raises ``ValueError`` for a topic outside ``EMIT_PROMPT_TOPICS``: the
        schema already refuses one, and this re-check holds even for a call
        built without validation (``model_construct``) — the target is LLM
        output, and a publisher is never created on a name it picked freely.
        ``/openral/prompt`` reuses the standing cascade publisher; the other
        allowlisted topic gets its own publisher created on first use and
        cached (silently rerouting every call to ``/openral/prompt``, the
        pre-fix behaviour, dropped cross-topic cascades while the log claimed
        delivery).
        """
        if target_topic not in EMIT_PROMPT_TOPICS:
            raise ValueError(f"not an emit_prompt topic (allowed: {EMIT_PROMPT_TOPICS})")
        if target_topic == "/openral/prompt":
            return self._prompt_pub
        pub = self._emit_prompt_pubs.get(target_topic)
        if pub is None:
            pub = self.create_publisher(IDLPromptStamped, target_topic, _QOS_PROMPT)
            self._emit_prompt_pubs[target_topic] = pub
        return pub

    def _dispatch_emit_prompt(
        self,
        call: EmitPromptTool,
        *,
        traceparent: str | None,
    ) -> None:
        """Publish a ``PromptStamped`` on ``call.target_topic``.

        The active OTel traceparent (captured by
        ``ReasonerCore.tick`` while the ``reasoner.tick`` span is
        open) is stamped into ``metadata_json`` so the F7 bag↔OTel
        correlator can join the published prompt back to the reasoner
        span that produced it.
        """
        assert self._prompt_pub is not None
        # Once the reasoner speaks to the operator, the next operator prompt is a reply
        # (e.g. to a clarification question), not a new goal replacing the mission.
        self._unverified_success = None
        msg = IDLPromptStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = "openral_reasoner"
        msg.text = call.text
        try:
            base_metadata = json.loads(call.metadata_json) if call.metadata_json else {}
            if not isinstance(base_metadata, dict):
                base_metadata = {"_inbound": base_metadata}
        except json.JSONDecodeError:
            base_metadata = {"_inbound_raw": call.metadata_json}
        base_metadata.setdefault("source", "openral_reasoner")
        base_metadata.setdefault("rationale", call.rationale)
        if traceparent is not None:
            base_metadata["traceparent"] = traceparent
        msg.metadata_json = json.dumps(base_metadata, sort_keys=True)
        try:
            publisher = self._emit_prompt_publisher(call.target_topic)
        except Exception as exc:  # reason: an invalid LLM-supplied topic must not kill the tick
            self.get_logger().warning(
                f"dispatch: emit_prompt target_topic={call.target_topic!r} rejected "
                f"({type(exc).__name__}: {exc}); dropping the prompt",
            )
            return
        publisher.publish(msg)
        self.get_logger().info(
            f"dispatch: emit_prompt → {call.target_topic} text={call.text!r}",
        )
        # The operator's reply arrives as a bare PROMPTS line; keep what was said
        # to them in context so the reply reads as an answer to it.
        if call.target_topic == OPERATOR_PROMPT_TOPIC:
            self._renderer.awaiting_operator = call.text
            self._note_outcome(
                "emit_prompt", f"said to the operator: {call.text[:300]}", ok=True, wake=False
            )

    def _dispatch_spatial_query(
        self,
        call: RecallObjectTool | ResolvePlaceTool,
        *,
        traceparent: str | None,
    ) -> None:
        """Run a read-only spatial-memory query and re-prompt with the result.

        The query runs against the injected persistent-spatial-memory ``SpatialMemory`` backend and
        the rendered result is republished as a ``PromptStamped`` with frame_id
        ``"spatial_memory"`` (so ``_on_prompt`` consumes it rather than filtering
        it as a reasoner self-emit), feeding the answer into the next tick — the
        prompt cascade. Read-only: no actuation, no ``FailureTrigger``.

        Active object search §3 bound: consecutive queries are counted against a
        ``SearchBudget``; once exhausted the result is published with the
        reasoner's own frame_id (so ``_on_prompt`` filters it — no further tick),
        terminating the search in human-handoff instead of looping forever.
        """
        if self._spatial_memory is None:
            self.get_logger().warning(
                f"dispatch: {call.tool} received but no SpatialMemory backend is wired",
            )
            return
        assert self._prompt_pub is not None
        now_ns = self.get_clock().now().nanoseconds
        # Occupancy-grid-refined approach phase — when a slam map is online, every recall_object
        # approach viewpoint is validated/snapped against it (free under the
        # robot footprint + line-of-sight) before the LLM sees it; a match
        # with no reachable viewpoint is rendered BLOCKED, never fabricated.
        refiner = None
        if self._occupancy_grid is not None:
            # Layer-2 import deferred like SpatialMemory in _maybe_load_spatial_memory.
            from openral_world_state.grid import refine_approach_pose

            grid = self._occupancy_grid
            inflation_m = (
                self.get_parameter("approach_inflation_m").get_parameter_value().double_value
            )

            # ApproachRefiner protocol; openral_core types resolved at the call site.
            def refiner(viewpoint: Any, target_xyz: tuple[float, float, float]) -> Any:
                return refine_approach_pose(grid, viewpoint, target_xyz, inflation_m=inflation_m)

        outcome = run_spatial_query_detailed(
            call, self._spatial_memory, now_ns=now_ns, refine_approach=refiner
        )
        result_text = outcome.text

        # locate_in_view / on-demand detectors — a recall_object MISS escalates to a live
        # locate_in_view (open-vocab, same query) BEFORE the search budget runs out and we hand off.
        # The on-demand detector grounds objects the spatial map never ingested, and matches the
        # goal term verbatim even when the stored label differs (e.g. recall "baguette" vs ingested
        # "bread"). This is policy — it does not depend on the LLM choosing locate_in_view. One
        # escalation per query term per search streak so a repeated miss can't spam the detector; if
        # locate also misses, the normal budget/handoff path resumes.
        #
        # ``resolve_place`` escalates on the same policy — see ``_search_term``
        # for why it used to be excluded and what that cost.
        search_term = _search_term(call)
        if (
            not outcome.found
            and not outcome.ambiguous  # a question for the LLM, not an absence
            and self._detector_available
            and search_term not in self._locate_escalated
        ):
            self._locate_escalated.add(search_term)
            self.get_logger().info(
                f"dispatch: {call.tool} miss for {search_term!r} → escalating to "
                "locate_in_view (live detector) before handoff",
            )
            self._dispatch_locate_in_view(
                LocateInViewTool(query=search_term, detector=self._default_on_demand_detector),
                traceparent=traceparent,
            )
            return

        within_budget = self._spatial_search.record_attempt()
        handoff_reason: str | None = None
        msg = IDLPromptStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        if within_budget:
            # Re-prompt so the next tick sees the answer (cascade continues).
            msg.header.frame_id = "spatial_memory"
            msg.text = result_text
        else:
            # Budget exhausted → hand off. Use the reasoner's own frame_id so
            # _on_prompt filters it (no further tick): the loop stops here.
            msg.header.frame_id = self.get_name()
            msg.text = (
                f"{result_text}\nactive_search: query budget exhausted after "
                f"{self._spatial_search.attempts} consecutive lookups — handing off to a human."
            )
            handoff_reason = (
                f"active search for {search_term!r} exhausted after "
                f"{self._spatial_search.attempts} consecutive lookups"
            )
            self.get_logger().warning(
                f"dispatch: {call.tool} search budget exhausted "
                f"({self._spatial_search.attempts} queries) — handing off",
            )
        metadata: dict[str, Any] = {"source": "spatial_memory", "tool": call.tool}
        if traceparent is not None:
            metadata["traceparent"] = traceparent
        msg.metadata_json = json.dumps(metadata, sort_keys=True)
        self._prompt_pub.publish(msg)
        if within_budget:
            self.get_logger().info(
                f"dispatch: {call.tool} → re-prompt ({len(result_text)} chars)",
            )
        elif handoff_reason is not None:
            self._finish_active_search_handoff(handoff_reason, traceparent=traceparent)

    def _finish_active_search_handoff(
        self,
        reason: str,
        *,
        traceparent: str | None,
    ) -> None:
        """Abandon the active task when the search ladder reaches human handoff."""
        mission = self._renderer.mission
        if mission is None:
            return
        active = mission.active()
        if active is None:
            return
        self._renderer.append_execution(
            ExecutionEventRecord(
                rskill_id="(active-search)",
                outcome="failed",
                summary=reason,
                reflection="Human input or a new goal is required; do not repeat the same search.",
                stamp_ns=self.get_clock().now().nanoseconds,
            )
        )
        nxt = self._renderer.advance_mission(done=False, verdict=reason)
        self._persist_ladder_state()
        if self._core is not None:
            self._core.reset_kind_streak()
        if nxt is None:
            self.get_logger().warning(
                f"mission: task {active.task_id} abandoned ✗ ({reason}); MISSION COMPLETE",
            )
            self._emit_mission_complete(mission, traceparent=traceparent)
            return
        self._spatial_search.reset()
        self._locate_escalated.clear()
        self.get_logger().warning(
            f"mission: task {active.task_id} abandoned ✗ ({reason}); "
            f"advancing to {nxt.task_id}={nxt.text[:60]!r}",
        )
        self._on_tick(force=True, tier="C", trigger="active_search")

    def _reset_task_locate_budget(self) -> None:
        """Reset the per-task locate budget (VLM-adjudicated completion amendment).

        Called when the active task makes real progress (an ``execute_rskill``
        dispatch) so locate cycles only count toward abandonment while the task
        has produced no skill dispatch.
        """
        self._task_locate_budget.reset()

    def _charge_task_locate_budget(
        self, call: LocateInViewTool, *, traceparent: str | None
    ) -> bool:
        """Charge a locate cycle against the active task; abandon it if exhausted.

        Returns ``True`` when the active subtask was abandoned on the budget — the
        caller must then NOT dispatch the locate. Without an active mission task
        there is no per-task budget (a standalone ``locate_in_view`` is unbounded
        here; the ``SearchProgress`` miss budget still applies in the
        response handler), so this is a no-op returning ``False``.

        On exhaustion: append the displayed reason to ``## EXECUTION`` (so the
        *why* is explicit), abandon the active task via the mission ladder (the
        reason becomes its ``✗`` ledger verdict), reset the budget + per-kind
        streak, and force a tick so the next pick proceeds on the new active task.
        """
        mission = self._renderer.mission
        if mission is None:
            return False
        active = mission.active()
        if active is None:
            return False
        exhausted = self._task_locate_budget.charge(active.task_id)
        self._persist_ladder_state()
        if not exhausted:
            return False
        # VLM-adjudicated completion amendment — a COLLECTIVE goal locating to confirm objects is on
        # the path to `decompose_mission`, not stuck. On a budget-hit, nudge it to
        # decompose NOW (objects are confirmed in `located` by this point) and reset
        # the budget, rather than abandoning the whole mission mid-grounding. Bounded
        # by `_max_collective_decompose_nudges`: if it still won't decompose after
        # the cap, fall through to abandon (genuinely ungroundable).
        if is_collective_target(active.text):
            nudges = self._collective_decompose_nudges.get(active.task_id, 0)
            if nudges < self._max_collective_decompose_nudges:
                self._collective_decompose_nudges[active.task_id] = nudges + 1
                self._reset_task_locate_budget()
                self._persist_ladder_state()
                self.get_logger().info(
                    f"mission: locate budget hit on collective task {active.task_id} — "
                    f"nudging decompose ({nudges + 1}/{self._max_collective_decompose_nudges}) "
                    "instead of abandoning; resetting locate budget",
                )
                # The invite prompt forces its own tick when it arrives via
                # _on_prompt — forcing one HERE raced the DDS delivery and ran
                # the LLM against a context that did not contain the invite yet.
                self._emit_enumeration_invite(active, traceparent=traceparent)
                return True  # skip this locate; the next tick should decompose
            self.get_logger().warning(
                f"mission: collective task {active.task_id} could not be decomposed after "
                f"{nudges} nudge(s) — abandoning",
            )
        reason = self._task_locate_budget.reason(call.query)
        self.get_logger().warning(
            f"mission: task {active.task_id} abandoned on locate budget — {reason}",
        )
        # Surface the reason in ## EXECUTION (the ledger carries it as the task's
        # ✗ verdict; this makes the *why* explicit for the next reasoner pick).
        self._renderer.append_execution(
            ExecutionEventRecord(
                rskill_id="",
                outcome="failed",
                summary=reason,
                reflection=(
                    "repeated locate attempts confirmed nothing actionable — do NOT keep "
                    "locating this object; move on to the next mission object."
                ),
                stamp_ns=self.get_clock().now().nanoseconds,
            )
        )
        nxt = self._renderer.advance_mission(done=False, verdict=reason)
        self._reset_task_locate_budget()
        self._persist_ladder_state()
        if self._core is not None:
            self._core.reset_kind_streak()
        if nxt is not None:
            self.get_logger().info(
                f"mission: locate-budget abandon ✗ → advancing to {nxt.task_id}={nxt.text[:60]!r}",
            )
        else:
            self._emit_mission_complete(mission, traceparent=traceparent)
        self._on_tick(force=True, tier="C", trigger="active_search")
        return True

    def _dispatch_locate_in_view(
        self,
        call: LocateInViewTool,
        *,
        traceparent: str | None,
    ) -> None:
        """Ask a live VLM detector if an object is in view; re-prompt with the answer.

        Complement to ``_dispatch_spatial_query`` (remembered objects): calls
        the detector node's ``/openral/perception/locate_in_view`` service on the
        CURRENT frame. Async (``call_async`` + done-callback) so the ~1-2 s VLM
        inference never blocks the executor; the answer is republished as a
        ``PromptStamped`` with frame_id ``"detector"`` (consumed by ``_on_prompt``,
        the prompt cascade). Read-only: no actuation, no ``FailureTrigger``.

        Before dispatching, charges this cycle against the per-task locate budget
        (``TaskLocateBudget``, VLM-adjudicated completion amendment); once
        spent without an ``execute_rskill`` dispatch, the subtask is abandoned
        instead of locating again, since a live locate-loop otherwise persists
        (``locate_in_view`` keeps HITTING and never consumes the miss budget).
        """
        if self._charge_task_locate_budget(call, traceparent=traceparent):
            return  # active subtask abandoned on the locate budget; do not locate
        try:
            from openral_msgs.srv import LocateInView
        except ImportError:
            self.get_logger().warning(
                "dispatch: locate_in_view — openral_msgs/srv/LocateInView not built; skipping",
            )
            self._publish_locate_in_view_failure(
                call, "locate_service_type_unavailable", traceparent=traceparent
            )
            return
        # On-demand detectors as prompt-able reasoner tools — route to the chosen on-demand
        # locator's namespaced service; empty ``detector`` falls back to the deployment default (or
        # the legacy single-detector service). One cached client per resolved service name.
        #
        # ``call.detector`` is LLM-supplied and not schema-constrained to the known aliases
        # (``LocateInViewTool.detector`` is a bare ``str``), so a value that names no configured
        # on-demand locator is treated the same as empty rather than forwarded verbatim. Observed
        # live with an uncurated model (gpt-oss:120b): the tool description's "empty = default"
        # phrasing (tool_use.py) reads as an instruction to type the word "default", and
        # ``locate_in_view_service("default", default=<real alias>)`` resolves to
        # ``/openral/perception/default/locate_in_view`` — a service that has never existed on any
        # graph — because ``or`` only falls back on an empty string, not an unrecognised one. Every
        # tick then hit "not on graph; skipping" and the mission stalled on a tool the reasoner
        # believed it had just used correctly. Read-only dispatch, so the safe failure mode is a
        # graceful substitution, not a hard reject that would burn the model's tool-call budget.
        known_aliases = {d.alias for d in self._palette.on_demand_detectors}
        detector = resolve_locate_in_view_detector(call.detector, known_aliases=known_aliases)
        if call.detector and not detector:
            self.get_logger().warning(
                f"dispatch: locate_in_view — detector={call.detector!r} is not a configured "
                f"on-demand locator (known: {sorted(known_aliases)!r}); falling back to the "
                "deployment default instead of dispatching to a service that isn't on the graph.",
            )
        service = locate_in_view_service(detector, default=self._default_on_demand_detector)
        client = self._locate_in_view_clients.get(service)
        if client is None:
            client = self.create_client(LocateInView, service)
            self._locate_in_view_clients[service] = client
        if not client.service_is_ready() and not client.wait_for_service(
            timeout_sec=_LIFECYCLE_SERVER_PROBE_S,
        ):
            self.get_logger().warning(
                f"dispatch: locate_in_view query={call.query!r} camera={call.camera!r} "
                f"detector={detector!r} — {service} not on graph; skipping",
            )
            self._publish_locate_in_view_failure(
                call, "locate_service_unavailable", traceparent=traceparent
            )
            return
        req = LocateInView.Request()
        req.query = call.query
        req.camera = call.camera
        req.detector = detector
        future = client.call_async(req)
        future.add_done_callback(
            lambda fut: self._on_locate_in_view_response(call, fut, traceparent=traceparent),
        )
        self.get_logger().info(
            f"dispatch: locate_in_view query={call.query!r} camera={call.camera!r} "
            f"detector={call.detector!r} → {service}",
        )

    def _publish_locate_in_view_failure(
        self,
        call: LocateInViewTool,
        failure_reason: str,
        *,
        traceparent: str | None,
    ) -> None:
        """Prompt with a bounded service cause without claiming object absence."""
        if self._prompt_pub is None:
            self.get_logger().warning(
                f"dispatch: locate_in_view failed before prompt publisher was active: "
                f"{failure_reason[:_LOCATE_FAILURE_REASON_MAX]}"
            )
            return
        reason = " ".join(str(failure_reason).split())[:_LOCATE_FAILURE_REASON_MAX]
        within_budget = self._spatial_search.record_attempt()
        if within_budget:
            self._locate_escalated.discard(call.query)
        msg = IDLPromptStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = "detector" if within_budget else self.get_name()
        msg.text = (
            f"locate_in_view could not check {call.query!r} in {_camera_label(call.camera)}; "
            f"visibility is unknown. failure_reason={reason}. Do not treat this as evidence "
            "that the object is absent."
        )
        handoff_reason: str | None = None
        if not within_budget:
            msg.text += (
                f"\nactive_search: query budget exhausted after "
                f"{self._spatial_search.attempts} attempts — handing off to a human."
            )
            handoff_reason = (
                f"active search for {call.query!r} exhausted after "
                f"{self._spatial_search.attempts} attempts; last locate failure: {reason}"
            )
        metadata: dict[str, Any] = {
            "failure_reason": reason,
            "source": "detector",
            "tool": call.tool,
        }
        if traceparent is not None:
            metadata["traceparent"] = traceparent
        msg.metadata_json = json.dumps(metadata, sort_keys=True)
        self._prompt_pub.publish(msg)
        if handoff_reason is not None:
            self._finish_active_search_handoff(handoff_reason, traceparent=traceparent)

    def _on_locate_in_view_response(
        self,
        call: LocateInViewTool,
        future: Any,
        *,
        traceparent: str | None,
    ) -> None:
        """Render a ``LocateInView`` response as a re-prompt (prompt cascade)."""
        try:
            resp = future.result()
        except Exception as exc:  # best-effort; a failed lookup must not kill the tick
            self.get_logger().warning(f"dispatch: locate_in_view response failed: {exc}")
            reason = f"locate_service_exception:{type(exc).__name__}:{exc}"
            self._publish_locate_in_view_failure(call, reason, traceparent=traceparent)
            return
        if resp is None:
            self._publish_locate_in_view_failure(
                call, "locate_service_empty_response", traceparent=traceparent
            )
            return
        assert self._prompt_pub is not None
        cam = _camera_label(resp.camera or call.camera)
        failure_reason = " ".join(str(getattr(resp, "failure_reason", "") or "").split())[
            :_LOCATE_FAILURE_REASON_MAX
        ]
        if failure_reason:
            self._publish_locate_in_view_failure(call, failure_reason, traceparent=traceparent)
            return
        # A live locate counts as one spatial-search step (active object search §3): a miss
        # consumes budget so a repeated "not visible" terminates in handoff
        # instead of looping; a hit ends the search streak so the next find
        # starts fresh.
        frame_id = "detector"  # consumed by _on_prompt → feeds the next tick
        handoff_reason: str | None = None
        if resp.found:
            self._spatial_search.reset()
            self._locate_escalated.clear()
            # Detection-time object identity + camera-space enumeration — fold the open-vocab hit
            # into the sticky ``located`` line so the goal noun (which the fixed-vocab continuous
            # in_view mislabels) survives the next clobber and the LLM grounds / decomposes against
            # it instead of re-locating it every tick (the deploy locate-loop).
            try:
                self._renderer.note_located(ObjectsMetadata.model_validate_json(resp.metadata_json))
            except ValidationError as exc:
                self.get_logger().debug(f"located: dropping malformed locate metadata: {exc!s}")
            text = (
                f"locate_in_view: {call.query!r} IS visible in {cam} right now. "
                f"detections={resp.metadata_json}"
            )
        elif self._spatial_search.record_attempt():
            # A miss can be transient (the service may be up before its first
            # camera frame). Let the next recall retry the detector; the shared
            # SearchProgress budget still bounds the total attempts.
            self._locate_escalated.discard(call.query)
            text = f"locate_in_view: {call.query!r} is NOT visible in {cam} right now."
        else:
            # Budget exhausted → hand off. The reasoner's own frame_id makes
            # _on_prompt filter it (no further tick): the cascade stops here.
            frame_id = self.get_name()
            text = (
                f"locate_in_view: {call.query!r} is NOT visible in {cam} right now.\n"
                f"active_search: query budget exhausted after {self._spatial_search.attempts} "
                "consecutive lookups — handing off to a human."
            )
            handoff_reason = (
                f"active search for {call.query!r} exhausted after "
                f"{self._spatial_search.attempts} consecutive lookups"
            )
            self.get_logger().warning(
                f"dispatch: locate_in_view {call.query!r} budget exhausted "
                f"({self._spatial_search.attempts} lookups) — handing off",
            )
        msg = IDLPromptStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = frame_id
        msg.text = text
        metadata: dict[str, Any] = {"source": "detector", "tool": call.tool}
        if traceparent is not None:
            metadata["traceparent"] = traceparent
        msg.metadata_json = json.dumps(metadata, sort_keys=True)
        self._prompt_pub.publish(msg)
        self.get_logger().info(
            f"dispatch: locate_in_view → re-prompt found={resp.found} ({len(text)} chars)",
        )
        if handoff_reason is not None:
            self._finish_active_search_handoff(handoff_reason, traceparent=traceparent)

    def _dispatch_query_scene(
        self,
        call: QuerySceneTool,
        *,
        traceparent: str | None,
    ) -> None:
        """Ask a scene VLM an open-ended question; re-prompt with the answer.

        The complement to ``_dispatch_locate_in_view`` (object localization): this
        calls the perception node's ``/openral/perception/query_scene`` service to ask
        the scene VLM about the CURRENT frame's state ("has the robot grasped the
        mug?", "is the task complete?"). The call is async (``call_async`` +
        done-callback) so the multi-second VLM inference never blocks the reasoner's
        executor; the answer is republished as a ``PromptStamped`` with frame_id
        ``"scene_vlm"`` (consumed by ``_on_prompt``, feeding the next tick — the
        prompt cascade). Read-only: no actuation, no ``FailureTrigger``.

        With ``query_scene_by_reasoner`` the reasoner's own model answers instead, on the
        completion camera's latest frame (``_answer_query_scene_self``).
        """
        lost = time.monotonic() - self._query_scene_asked_at >= _QUERY_SCENE_LOST_S
        if self._query_scene_pending is not None and lost:
            self.get_logger().warning(
                f"dispatch: query_scene answer to {self._query_scene_pending!r} never came "
                f"back in {_QUERY_SCENE_LOST_S:.0f}s; asking anew"
            )
            self._query_scene_pending = None
            self._query_scene_call = None
        if self._query_scene_pending is not None:
            self._note_outcome(
                "query_scene",
                f"not asked: the answer to {self._query_scene_pending!r} is still on its way",
                ok=False,
                reflection="wait for that answer; it arrives as the next prompt.",
                wake=False,
            )
            return
        if self._query_scene_by_reasoner:
            self._query_scene_pending = call.question
            self._query_scene_call = call
            self._query_scene_asked_at = time.monotonic()
            self._answer_query_scene_self(call, traceparent=traceparent)
            return
        try:
            from openral_msgs.srv import QueryScene
        except ImportError:
            self.get_logger().warning(
                "dispatch: query_scene — openral_msgs/srv/QueryScene not built; skipping",
            )
            return
        if self._query_scene_client is None:
            self._query_scene_client = self.create_client(
                QueryScene, "/openral/perception/query_scene"
            )
        client = self._query_scene_client
        if not client.service_is_ready() and not client.wait_for_service(
            timeout_sec=_LIFECYCLE_SERVER_PROBE_S,
        ):
            self.get_logger().warning(
                f"dispatch: query_scene question={call.question!r} camera={call.camera!r} — "
                "/openral/perception/query_scene not on graph; skipping",
            )
            self._note_outcome(
                "query_scene",
                "no answer: the scene VLM service is not running",
                ok=False,
                reflection="do not ask again; decide from the snapshot.",
            )
            return
        req = QueryScene.Request()
        req.question = call.question
        req.camera = call.camera
        self._query_scene_pending = call.question
        self._query_scene_call = call
        self._query_scene_asked_at = time.monotonic()
        future = client.call_async(req)
        future.add_done_callback(
            lambda fut: self._on_query_scene_response(call, fut, traceparent=traceparent),
        )
        self.get_logger().info(
            f"dispatch: query_scene question={call.question!r} camera={call.camera!r}",
        )

    def _on_query_scene_response(
        self,
        call: QuerySceneTool,
        future: Any,
        *,
        traceparent: str | None,
    ) -> None:
        """Render a ``QueryScene`` response as a re-prompt (prompt cascade)."""
        try:
            resp = future.result()
        except Exception as exc:  # best-effort; a failed query must not kill the tick
            self._settle_query_scene(call)
            self.get_logger().warning(f"dispatch: query_scene response failed: {exc}")
            self._note_outcome(
                "query_scene", f"no answer: the call failed ({exc!s:.120})", ok=False
            )
            return
        self._publish_scene_answer(
            call, resp.camera or call.camera, resp.answer if resp.ok else None, traceparent
        )

    def _dispatch_clear_hold(self, call: ClearHoldTool) -> None:
        """Ask the object tracker to drop an unconfirmed hold (it refuses a tracked one)."""
        if self._clear_hold_pub is None:
            self._clear_hold_pub = self.create_publisher(
                IDLString, "/openral/object_tracker/clear_hold", 10
            )
        msg = IDLString()
        msg.data = call.object_id
        self._clear_hold_pub.publish(msg)
        self.get_logger().warning(
            f"dispatch: clear_hold object_id={call.object_id!r} reason={call.reason!r}"
        )
        self._note_outcome(
            "clear_hold",
            f"asked the tracker to drop {call.object_id!r}",
            ok=True,
            reflection="WORLD_STATE shows whether it was dropped; if it still holds, tell the "
            "operator.",
        )

    def _answer_query_scene_self(self, call: QuerySceneTool, *, traceparent: str | None) -> None:
        """Answer ``call`` with the reasoner's own model on the latest camera frame.

        Off the executor on the VLM worker (``describe_image`` is a network call), like
        ``_adjudicate_completion_async``. Only the completion camera is cached: a question
        naming another camera is answered from it, and the answer says which.
        """
        frame, client = self._latest_completion_frame, self._tool_use_client
        camera = self.get_parameter("completion_camera_topic").get_parameter_value().string_value
        taken = self._latest_completion_frame_time
        if frame is not None and taken is not None:
            age_s = (self.get_clock().now() - taken).nanoseconds / 1e9
            if not _is_frame_fresh(age_s=age_s, max_age_s=self._completion_frame_max_age_s):
                # As for the completion check: a frame from before the scene changed is no answer.
                self.get_logger().info(
                    f"dispatch: query_scene (reasoner) frame is {age_s:.1f}s old"
                )
                frame = None
        if frame is None or client is None:
            self._publish_scene_answer(call, camera, None, traceparent)
            return
        generation = self._llm_generation

        def _worker() -> None:
            try:
                answer: str | None = client.describe_image(image_jpeg=frame, question=call.question)
            except Exception as exc:  # reason: provider errors must not block the loop
                self.get_logger().warning(f"dispatch: query_scene (reasoner) failed: {exc}")
                answer = None

            def _deliver() -> None:
                if generation == self._llm_generation:
                    self._publish_scene_answer(call, camera, answer, traceparent)
                else:  # a lifecycle transition landed first: the answer is stale
                    self._settle_query_scene(call)

            self._post_to_executor(_deliver)

        self.get_logger().info(f"dispatch: query_scene (reasoner) question={call.question!r}")
        if self._vlm_pool is None:
            _worker()
        else:
            self._vlm_pool.submit(_worker)

    def _settle_query_scene(self, call: QuerySceneTool) -> None:
        """``call``'s answer is in: the one-at-a-time gate opens, if ``call`` still holds it.

        A question that expired (``_QUERY_SCENE_LOST_S``) and was asked anew holds no gate:
        its late answer must not open the newer question's.
        """
        if self._query_scene_call is call:
            self._query_scene_pending = None
            self._query_scene_call = None

    def _publish_scene_answer(
        self, call: QuerySceneTool, camera: str, answer: str | None, traceparent: str | None
    ) -> None:
        """Re-prompt with a ``query_scene`` answer (``None``: no answer)."""
        self._settle_query_scene(call)
        assert self._prompt_pub is not None
        cam = _camera_label(camera)
        if answer is not None:
            text = f"query_scene[{call.question!r} | {cam}]: {answer}"
        else:
            text = (
                f"query_scene[{call.question!r} | {cam}]: no answer "
                "(no frame available or the scene VLM errored)."
            )
        ok = answer is not None
        msg = IDLPromptStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = "scene_vlm"  # consumed by _on_prompt → feeds the next tick
        msg.text = text
        metadata: dict[str, Any] = {"source": "scene_vlm", "tool": call.tool}
        if traceparent is not None:
            metadata["traceparent"] = traceparent
        msg.metadata_json = json.dumps(metadata, sort_keys=True)
        self._prompt_pub.publish(msg)
        self.get_logger().info(
            f"dispatch: query_scene → re-prompt ok={ok} ({len(text)} chars)",
        )

    def _dispatch_query_task_progress(
        self,
        call: QueryTaskProgressTool,
        *,
        traceparent: str | None,
    ) -> None:
        """Ask the reward monitor for a windowed progress/success assessment.

        Calls ``/openral/perception/query_task_progress`` (served by the
        reward_monitor_node, backed by the Robometer NF4 scorer). Async
        (``call_async`` + done-callback) so the multi-hundred-ms reward inference
        never blocks the reasoner executor; the quantitative result is republished
        as a ``PromptStamped`` (frame_id ``"reward_monitor"``) feeding the next
        tick — the prompt cascade that drives the replanning ladder. Read-only:
        the reward signal is advisory, no actuation, no ``FailureTrigger``.
        """
        try:
            from openral_msgs.srv import QueryTaskProgress
        except ImportError:
            self.get_logger().warning(
                "dispatch: query_task_progress — openral_msgs/srv/QueryTaskProgress "
                "not built; skipping",
            )
            return
        if self._query_task_progress_client is None:
            self._query_task_progress_client = self.create_client(
                QueryTaskProgress, "/openral/perception/query_task_progress"
            )
        client = self._query_task_progress_client
        if not client.service_is_ready() and not client.wait_for_service(
            timeout_sec=_LIFECYCLE_SERVER_PROBE_S,
        ):
            self.get_logger().warning(
                f"dispatch: query_task_progress window_s={call.window_s} — "
                "/openral/perception/query_task_progress not on graph; skipping",
            )
            self._note_outcome(
                "query_task_progress",
                "no answer: the reward monitor is not running",
                ok=False,
                reflection="do not ask again; judge progress from the snapshot or query_scene.",
            )
            return
        # Blank = the active mission task, as the tool's ``task`` field promises. Sent
        # blank, the reward monitor would score its launch-time ``task`` parameter instead
        # (or refuse when that is empty). Resolved on ``call`` so the log line and the
        # ``## REWARD`` record name the task that was actually scored.
        mission = self._renderer.mission
        active = mission.active() if mission is not None else None
        call = call.model_copy(
            update={"task": _resolve_execute_prompt(call.task, active.text if active else None)}
        )
        req = QueryTaskProgress.Request()
        req.window_s = call.window_s
        req.task = call.task
        future = client.call_async(req)
        # The task instance asked about (``None``: no active mission task). A reply that
        # lands after a new goal or a queue advance describes a task that is no longer
        # active and is dropped, as ``_on_mission_verify_response`` does. The mission
        # object is part of the identity: a re-sent identical goal builds a new mission
        # whose first task has the same ``t1`` id and text.
        asked_task = (active.task_id, active.text) if active is not None else None
        future.add_done_callback(
            lambda fut: self._on_query_task_progress_response(
                call, fut, asked=(mission, asked_task), traceparent=traceparent
            ),
        )
        self.get_logger().info(
            f"dispatch: query_task_progress window_s={call.window_s} task={call.task!r}",
        )

    def _on_query_task_progress_response(
        self,
        call: QueryTaskProgressTool,
        future: Any,
        *,
        asked: tuple[MissionState | None, tuple[str, str] | None],
        traceparent: str | None,
    ) -> None:
        """Render a ``QueryTaskProgress`` response as a re-prompt (cascade).

        Surfaces the quantitative assessment in plain language so the LLM can act
        on it — continue, escalate to ``query_scene``, advance, or replan when the
        task has ``stalled`` or success is low.
        """
        try:
            resp = future.result()
        except Exception as exc:  # best-effort; a failed query must not kill the tick
            self.get_logger().warning(f"dispatch: query_task_progress response failed: {exc}")
            self._note_outcome(
                "query_task_progress", f"no answer: the call failed ({exc!s:.120})", ok=False
            )
            return
        mission = self._renderer.mission
        active = mission.active() if mission is not None else None
        asked_mission, asked_task = asked
        if mission is not asked_mission or asked_task != (
            (active.task_id, active.text) if active is not None else None
        ):
            self.get_logger().info(
                f"dispatch: query_task_progress for {call.task!r} answered after the active "
                "task changed; dropped as stale",
            )
            return
        assert self._prompt_pub is not None
        if not resp.ok:
            reason = "no fresh camera frames" if resp.stale else "the reward monitor errored"
            text = f"query_task_progress[window {call.window_s:.0f}s]: no assessment ({reason})."
        else:
            verdict = (
                "SUCCEEDED"
                if resp.succeeded
                else ("STALLED — consider replanning" if resp.stalled else "in progress")
            )
            text = (
                f"query_task_progress[window {call.window_s:.0f}s, {resp.frames_seen} frames]: "
                f"progress={resp.progress_now:.2f} (trend {resp.progress_trend:+.3f}/frame), "
                f"success={resp.success_now:.2f} (trend {resp.success_trend:+.3f}/frame) — "
                f"{verdict}."
            )
            # VLM-adjudicated completion amendment — surface BOTH heads in the persistent `##
            # REWARD` context section (the re-prompt above is a one-shot; this keeps the latest
            # assessment visible to every subsequent tick, labelled).
            self._renderer.set_reward_state(
                RewardStateRecord(
                    progress=float(resp.progress_now),
                    success=float(resp.success_now),
                    progress_trend=float(resp.progress_trend),
                    success_trend=float(resp.success_trend),
                    task=call.task,
                    stamp_ns=self.get_clock().now().nanoseconds,
                )
            )
        msg = IDLPromptStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = "reward_monitor"  # consumed by _on_prompt → next tick
        msg.text = text
        metadata: dict[str, Any] = {"source": "reward_monitor", "tool": call.tool}
        if traceparent is not None:
            metadata["traceparent"] = traceparent
        msg.metadata_json = json.dumps(metadata, sort_keys=True)
        self._prompt_pub.publish(msg)
        self.get_logger().info(
            f"dispatch: query_task_progress → re-prompt ok={resp.ok} ({len(text)} chars)",
        )

    # ── §2 — automatic reward-gated task verification ──────────────

    def _maybe_verify_active_mission_task(  # noqa: PLR0911, PLR0912  # reason: linear guard clauses before the reward query
        self,
        call: ExecuteRskillTool,
        *,
        traceparent: str | None,
        succeeded: bool = False,
        dispatch_task_id: str | None = None,
        dispatch_mission_generation: int | None = None,
        dispatch_completes_task: bool | None = None,
        judged_success: bool = False,
        judged: bool = False,
        budget_ended: bool = False,
    ) -> None:
        """Verify the active mission task against the reward signal after a skill returns.

        Only acts when a reward monitor is available (``task_progress_available``):
        a VLA never self-terminates, so its runner "success" cannot confirm the
        task. Without a reward monitor the task stays active and the LLM/playbook
        drives — never an auto-complete on deadline alone (no fake success). Issues
        a windowed ``query_task_progress`` for the active task; the gate runs in
        ``_on_mission_verify_response``.

        Before that, ``task_step_without_verifier`` settles what no reward verdict
        has to: a judged success (``judged_success``: the run's ``TaskOutcome`` came
        from the scene's grade or a declared ``SuccessCondition``) of a goal whose
        prompt is the task's own text (``judged_prompt_is_task``) on the task's
        ``final_step`` completes the task, reward monitor or not; a goal that ran out
        its budget (``budget_ended``) with nothing to judge it (``judged`` False) and no
        reward monitor asks the model once whether the task is done
        (``asks_completion_after_budget``, ``_adjudicate_completion_async``): yes
        completes it, anything else settles it as below; a ``succeeded``
        skill whose manifest sets
        ``completes_task_on_success`` completes the task (only its step when the
        goal was not the task's ``final_step``), a task past its dispatch bound is
        abandoned, and with no reward monitor so is one whose *failed* attempts
        reach the cap (a success is not a failure, #562). A failed dispatch is counted
        here (``_count_failure``), reward monitor or not; the gate counts a success only
        when it scores it not done, so a step it never sees, or a success it could not
        score, spends none of its tries.

        ``dispatch_task_id`` / ``dispatch_mission_generation`` name the task the
        returning goal was dispatched for; when given and no longer the active task
        (a new goal rebuilt the mission, or a decompose replaced the task, while the
        goal ran) the result is stale and settles nothing.
        """
        mission = self._renderer.mission
        if mission is None:
            return
        active = mission.active()
        if active is None:
            return
        # Only verify the skill that was dispatched for this task.
        if active.last_rskill_id is not None and active.last_rskill_id != call.rskill_id:
            return
        if dispatch_mission_generation is not None and not object_query_task_is_current(
            dispatch_task_id=dispatch_task_id,
            dispatch_mission_generation=dispatch_mission_generation,
            current_task_id=active.task_id,
            current_mission_generation=self._mission_generation,
        ):
            self.get_logger().info(
                f"mission: stale {call.rskill_id!r} result for task {dispatch_task_id} "
                f"(generation {dispatch_mission_generation}) does not settle active task "
                f"{active.task_id} (generation {self._mission_generation})",
            )
            return
        if dispatch_completes_task is None:  # no dispatch-time capture: read the palette
            entry = self._palette.skill(call.rskill_id)
            dispatch_completes_task = entry is not None and entry.completes_task_on_success
        if not succeeded:  # counted once, here; the reward gate never counts it again
            self._count_failure(active)
        # A judged success judges the goal's prompt: it is the task's only when it IS the task.
        judged_success = judged_success and judged_prompt_is_task(call.prompt, active.text)
        if asks_completion_after_budget(
            budget_ended=budget_ended,
            judged=judged,
            reward_available=self._task_progress_available,
            final_step=call.final_step,
        ):
            self.get_logger().info(
                f"mission: {call.rskill_id!r} ran out its budget with nothing judging task "
                f"{active.task_id}; asking whether it is done",
            )

            def _asked(done: bool | None) -> None:
                if self._renderer.mission is not mission:
                    return  # a new goal replaced the mission under us
                now = mission.active()
                if now is None or now.task_id != active.task_id or now.text != active.text:
                    return  # the mission advanced under us
                if done is True:
                    self._complete_active_and_advance(
                        now,
                        "the model judged the task done after its budget",
                        traceparent=traceparent,
                    )
                    return
                self.get_logger().info(
                    f"mission: task {now.task_id} not judged done after its budget ({done})",
                )
                self._settle_task_without_verifier(
                    call, now, mission=mission, succeeded=succeeded,
                    completes_task=dispatch_completes_task, judged_success=False,
                    traceparent=traceparent,
                )  # fmt: skip

            self._adjudicate_completion_async(active.text, _asked)
            return
        if self._settle_task_without_verifier(
            call, active, mission=mission, succeeded=succeeded,
            completes_task=dispatch_completes_task, judged_success=judged_success,
            traceparent=traceparent,
        ):  # fmt: skip
            return
        if not self._task_progress_available:
            if succeeded:
                self._unverified_success = (self._mission_generation, active.task_id)
                self.get_logger().info(
                    f"mission: task {active.task_id} attempt {active.attempts} succeeded but "
                    "no reward monitor can verify it; it stays active for the LLM",
                )
            return
        mission.mark_verifying()
        try:
            from openral_msgs.srv import QueryTaskProgress
        except ImportError:
            return
        if self._query_task_progress_client is None:
            self._query_task_progress_client = self.create_client(
                QueryTaskProgress, "/openral/perception/query_task_progress"
            )
        client = self._query_task_progress_client
        if not client.service_is_ready() and not client.wait_for_service(
            timeout_sec=_LIFECYCLE_SERVER_PROBE_S,
        ):
            self.get_logger().warning(
                "mission verify: query_task_progress not on graph; active task stays active",
            )
            self._bound_unjudged_dispatch(
                active,
                mission=mission,
                why="the reward monitor is not on the graph",
                traceparent=traceparent,
            )
            return
        req = QueryTaskProgress.Request()
        # VLM-adjudicated completion amendment — score the whole attempt (start→now), not a trailing
        # slice. Request the reward model's full buffer span (``frame_window_s``)
        # when a contract is wired; the monitor clamps to its retained horizon.
        req.window_s = (
            self._reward_contract.frame_window_s
            if self._reward_contract is not None
            else _MISSION_VERIFY_WINDOW_S
        )
        req.task = active.text
        pending = (self._mission_generation, active.task_id) if succeeded else None
        if pending is not None:
            self._pending_success_verdicts[pending] += 1
        self._verify_queries += 1
        future = client.call_async(req)
        # Carry BOTH the task id and text into the response guard: two tasks
        # frequently share text after a decompose ("pick up the milk…" twice),
        # so a text-only staleness check could apply an old verdict to the
        # wrong task instance. The mission object too: a re-sent identical goal builds a
        # new mission whose first task has the same ``t1`` id and text.
        future.add_done_callback(
            lambda fut: self._on_mission_verify_response(
                active.task_id,
                active.text,
                fut,
                mission=mission,
                traceparent=traceparent,
                succeeded=succeeded,
                pending=pending,
            ),
        )
        self.get_logger().info(
            f"mission verify: querying reward for active task {active.text[:60]!r} "
            f"(attempt {active.attempts})",
        )

    def _settle_task_without_verifier(
        self,
        call: ExecuteRskillTool,
        active: TaskState,
        *,
        mission: MissionState,
        succeeded: bool,
        completes_task: bool,
        judged_success: bool,
        traceparent: str | None,
    ) -> bool:
        """Apply ``task_step_without_verifier``'s verdict, if it has one; True when it did."""
        step = task_step_without_verifier(
            succeeded=succeeded,
            completes_task_on_success=completes_task,
            reward_available=self._task_progress_available,
            attempts=active.attempts,
            failures=active.failures,
            final_step=call.final_step,
            judged_success=judged_success,
        )
        if step is None:
            return False
        action, verdict = step
        self.get_logger().info(
            f"mission: {action} task {active.task_id} after {call.rskill_id!r} "
            f"(attempt {active.attempts}) — {verdict}",
        )
        if action == "step":
            self._on_tick(force=True, tier="C", trigger="mission_advance")  # next step
            return True
        self._apply_mission_verdict(
            action,
            verdict,
            mission=mission,
            active=active,
            progress_now=0.0,
            success_now=0.0,
            traceparent=traceparent,
        )
        return True

    def _on_mission_verify_response(
        self,
        task_id: str,
        task_text: str,
        future: Any,
        *,
        mission: MissionState,
        traceparent: str | None,
        succeeded: bool,
        pending: tuple[int, str] | None = None,
    ) -> None:
        """Apply the reward gate (§2): complete / abandon / retry.

        Runs ``evaluate_task_verdict`` on the reward response and the active task's
        failure count, then advances the deterministic queue. A failed dispatch was
        counted when it returned; a ``succeeded`` one counts only if the gate scores it
        not done. A success the monitor could not score (``ok=False``: stale frames, no
        task, a backend error) is no verdict and counts nothing (#562); the dispatch bound
        ends a task fed such successes forever. ``complete`` →
        advance to the next task; ``abandon`` (ladder exhausted) → mark abandoned,
        advance, and on mission end emit an honest handoff; ``retry`` → keep the
        task active. A forced tick wakes the reasoner to act on the new state.
        ``pending`` is the success's pending-verdict hold, released here (or by the VLM
        continuation when the band is ambiguous).
        """
        self._release_pending_verdict(pending)
        try:
            resp = future.result()
        except Exception as exc:  # best-effort; a failed verify must not kill the loop
            self.get_logger().warning(f"mission verify: query failed: {exc}")
            self._reconcile_object_query_block(tick=True)  # no verdict: no failure counted
            return
        if self._renderer.mission is not mission:
            return  # a new goal replaced the mission under us; stale verdict
        active = mission.active()
        if active is None or active.task_id != task_id or active.text != task_text:
            return  # the mission advanced under us; stale verdict
        # VLM-adjudicated completion §1/§5 — band edges from the active reward model's calibration
        # (or the system fallback when none is wired).
        success_threshold, check_floor = self._band_edges()
        # VLM-adjudicated completion amendment — gate the band on the PROGRESS head (task closeness,
        # reaches ~0.80–0.86 on a real success and separates well); the bars
        # (0.8/0.5) were calibrated against progress, not the compressed success
        # head (~0.56–0.79 even on a genuine success). ``success_now`` is threaded
        # as a secondary corroborating signal surfaced in the verdict + the
        # vlm_check tier (it never overrides the progress band).
        progress_now = float(resp.progress_now)
        success_now = float(resp.success_now)
        if resp.ok:
            # VLM-adjudicated completion amendment — keep both heads visible in `## REWARD` for the
            # next tick's persist-vs-replan decision (the verify gate is internal).
            self._renderer.set_reward_state(
                RewardStateRecord(
                    progress=progress_now,
                    success=success_now,
                    progress_trend=float(resp.progress_trend),
                    success_trend=float(resp.success_trend),
                    task=active.text,
                    stamp_ns=self.get_clock().now().nanoseconds,
                )
            )
        if succeeded and not resp.ok:
            self.get_logger().info(
                f"mission verify: no reward score for task {active.task_id} "
                f"(attempt {active.attempts}); a success nobody judged is not a failure",
            )
            self._bound_unjudged_dispatch(
                active,
                mission=mission,
                why="the reward monitor could not score it",
                traceparent=traceparent,
            )
            self._reconcile_object_query_block(tick=True)
            return
        action, verdict = self._gate_ladder(
            active,
            ok=bool(resp.ok),
            progress_now=progress_now,
            success_now=success_now,
            success_threshold=success_threshold,
            check_floor=check_floor,
            succeeded=succeeded,
        )
        if action == "vlm_check":
            # VLM-adjudicated completion §5 — ambiguous reward band: ask the VLM whether the task is
            # visually complete. True → advance as if "complete"; False/None → degrade
            # to the ladder (same code path as action == "retry"). Never false-complete:
            # None (no frame / no client) is treated as "not done". The VLM is the
            # primary adjudicator here; the success head (``success_now``) is the
            # secondary corroborating cue already folded into ``verdict``.
            # The describe_image round-trip runs off-executor (#21); the
            # continuation re-checks staleness before acting. The success's verdict is
            # still pending until it answers.
            if pending is not None:
                self._pending_success_verdicts[pending] += 1
            self._adjudicate_completion_async(
                active.text,
                lambda verdict_vlm: self._on_vlm_completion_verdict(
                    mission=mission,
                    task_id=task_id,
                    task_text=task_text,
                    verdict=verdict,
                    verdict_vlm=verdict_vlm,
                    progress_now=progress_now,
                    success_now=success_now,
                    success_threshold=success_threshold,
                    check_floor=check_floor,
                    traceparent=traceparent,
                    succeeded=succeeded,
                    pending=pending,
                ),
                # A dropped verdict never counts a failure: release its hold.
                dropped=lambda: self._release_pending_verdict(pending, unjudged=True),
            )
            return
        self._apply_mission_verdict(
            action,
            verdict,
            mission=mission,
            active=active,
            progress_now=progress_now,
            success_now=success_now,
            traceparent=traceparent,
        )

    def _on_vlm_completion_verdict(
        self,
        *,
        mission: MissionState,
        task_id: str,
        task_text: str,
        verdict: str,
        verdict_vlm: bool | None,
        progress_now: float,
        success_now: float,
        success_threshold: float,
        check_floor: float,
        traceparent: str | None,
        succeeded: bool,
        pending: tuple[int, str] | None = None,
    ) -> None:
        """Executor-thread continuation of the ``vlm_check`` branch (#21).

        Re-fetches the active task (the mission may have advanced while the
        VLM call was in flight — same stale-verdict guard as the verify
        response itself), then applies the pre-async semantics: True →
        complete; False/None → degrade to the attempts ladder. Releases the success's
        pending-verdict hold.
        """
        self._release_pending_verdict(pending)
        if self._renderer.mission is not mission:
            return  # a new goal replaced the mission under us; stale verdict
        active = mission.active()
        if active is None or active.task_id != task_id or active.text != task_text:
            return  # the mission advanced under us; stale verdict
        if verdict_vlm is True:
            self.get_logger().info(
                "mission verify: VLM confirmed complete "
                f"(progress={progress_now:.2f}, success={success_now:.2f})"
            )
            self._complete_active_and_advance(active, verdict, traceparent=traceparent)
            return
        if verdict_vlm is False:
            self.get_logger().info(
                f"mission verify: VLM says not complete ({verdict}) — falling to ladder"
            )
        else:
            self.get_logger().info(
                f"mission verify: could not adjudicate ({verdict}) — falling to ladder"
            )
        # Degrade to the failure ladder. A reward stuck in the ambiguous band
        # that the VLM cannot confirm complete must still be *bounded*: re-run
        # the verdict with ok=False to skip tiers 1/2 and apply the failure
        # ladder (abandon once failures >= max). Without this an ambiguous-band
        # task retries forever — never abandons, never hands off (CLAUDE.md §3
        # bounded ladder). Each such verdict counts a failure (a failed dispatch was
        # counted on return) and ``failures`` never decreases, so this terminates.
        action, verdict = self._gate_ladder(
            active,
            ok=False,
            progress_now=progress_now,
            success_now=success_now,
            success_threshold=success_threshold,
            check_floor=check_floor,
            succeeded=succeeded,
        )
        self._apply_mission_verdict(
            action,
            verdict,
            mission=mission,
            active=active,
            progress_now=progress_now,
            success_now=success_now,
            traceparent=traceparent,
        )

    def _settle_dispatch_step(self, outcome: StepOutcome, *, task_id: str | None = None) -> None:
        """Close the running step of the task a goal was dispatched for (default: in flight)."""
        mission = self._renderer.mission
        task_id = task_id or self._active_dispatch_task_id
        if mission is not None and task_id is not None:
            mission.settle_step(outcome, task_id=task_id)

    def _count_failure(self, active: TaskState, *, persist: bool = True) -> None:
        """Count one failed dispatch against the active task (``TaskState.failures``).

        Every per-task ladder caps failures, not dispatches (#562). A failure is a
        dispatch that came back failed (counted on return, reward monitor or not), a
        success the reward gate scored not done, or a goal whose object query failed. A
        success nobody judged (no reward monitor, an ``ok=False`` reply, a
        ``final_step=False`` step the gate never sees) counts nothing;
        ``DEFAULT_MAX_TASK_DISPATCHES`` bounds those. ``persist=False`` when the caller
        writes the ladder state itself right after.
        """
        active.failures += 1
        active.settle_step("failed", overwrite=True)  # the Mission card's step row agrees
        if persist:
            self._persist_ladder_state()

    def _gate_ladder(
        self,
        active: TaskState,
        *,
        ok: bool,
        progress_now: float,
        success_now: float,
        success_threshold: float,
        check_floor: float,
        succeeded: bool,
    ) -> tuple[str, str]:
        """The reward gate's verdict for this dispatch, counting it when it failed.

        A failed dispatch was counted when it returned; a ``succeeded`` one counts here
        when the verdict is ``retry`` / ``abandon`` (``vlm_check`` defers it to the VLM).
        """
        action, verdict = evaluate_task_verdict(
            ok=ok,
            progress_now=progress_now,
            success_now=success_now,
            success_threshold=success_threshold,
            check_floor=check_floor,
            failures=active.failures + int(succeeded),
        )
        if succeeded and action in ("retry", "abandon"):
            # The abandon path writes the ladder state itself.
            self._count_failure(active, persist=action == "retry")
        return action, verdict

    def _sync_mission_budget(self) -> None:
        """Copy the budget context the Mission card reads onto the mission, before a tick.

        ``reward_gated`` and, per task of the current mission, the successes whose reward
        verdict is still pending (already counted against ``DEFAULT_MAX_ATTEMPTS``), so
        ``MissionState.to_summary`` shows the budget the node acts on.
        """
        mission = self._renderer.mission
        if mission is None:
            return
        mission.reward_gated = self._task_progress_available
        mission.pending_verdicts = {
            task_id: n
            for (generation, task_id), n in self._pending_success_verdicts.items()
            if generation == self._mission_generation
        }

    def _pending_success_verdicts_for(self, active: TaskState) -> int:
        """Reward verdicts still pending for the active task's successful dispatches."""
        return self._pending_success_verdicts[(self._mission_generation, active.task_id)]

    def _release_pending_verdict(
        self, pending: tuple[int, str] | None, *, unjudged: bool = False
    ) -> None:
        """Drop one pending-verdict hold taken when a success's reward query was sent.

        ``unjudged``: the verdict will never come (its continuation was dropped), so no
        failure is counted for it and any object-query block it caused is re-checked.
        """
        if pending is None:
            return
        self._pending_success_verdicts[pending] -= 1
        if self._pending_success_verdicts[pending] <= 0:
            del self._pending_success_verdicts[pending]
        if unjudged:
            self._reconcile_object_query_block(tick=True)

    def _reconcile_object_query_block(self, *, tick: bool) -> None:
        """Lift an object-query block whose predicted failures did not come true.

        ``_on_object_query`` blocks the active task once its failed dispatches, the
        failing goal and any success still awaiting its reward verdict would reach
        ``DEFAULT_MAX_ATTEMPTS``. When such a verdict resolves without a failure (no
        score, the query raised, the VLM continuation was dropped) or the canceled goal
        comes back SUCCEEDED, the task may be below the cap again: the block is lifted
        so the task is not left idle until a new operator goal. A block its confirmed
        failures justify stays. ``tick`` forces the recovery the block held back, once
        the canceled goal's result is in.
        """
        mission = self._renderer.mission
        active = mission.active() if mission is not None else None
        if active is None or active.task_id != self._object_query_blocked_task_id:
            return
        outstanding = int(self._object_query_recovery_pending)  # canceled goal, not yet counted
        spent = active.failures + outstanding + self._pending_success_verdicts_for(active)
        if spent >= DEFAULT_MAX_ATTEMPTS:
            return
        self._object_query_blocked_task_id = None
        self._persist_ladder_state()
        self.get_logger().info(
            f"object_query: task {active.task_id} is below its failure cap again "
            f"({spent}/{DEFAULT_MAX_ATTEMPTS}); block lifted",
        )
        if tick and not outstanding:
            self._on_tick(
                force=True, tier=_FAILURE_TIER_FOR_SOURCE["world_state"], trigger="object_query"
            )

    def _bound_unjudged_dispatch(
        self,
        active: TaskState,
        *,
        mission: MissionState,
        why: str,
        traceparent: str | None,
    ) -> None:
        """Abandon at the dispatch bound a task whose dispatch got no reward verdict.

        Below ``DEFAULT_MAX_TASK_DISPATCHES`` the task stays active for the LLM; at it, the
        usual abandon path (one subdivision offer, then hand-off) ends a task whose
        results nobody can judge.
        """
        if active.attempts >= DEFAULT_MAX_TASK_DISPATCHES:
            self._apply_mission_verdict(
                "abandon",
                f"not complete after {active.attempts} dispatch(es), the per-task bound ({why})",
                mission=mission,
                active=active,
                progress_now=0.0,
                success_now=0.0,
                traceparent=traceparent,
            )

    def _apply_mission_verdict(
        self,
        action: str,
        verdict: str,
        *,
        mission: MissionState,
        active: TaskState,
        progress_now: float,
        success_now: float,
        traceparent: str | None,
    ) -> None:
        """Apply a resolved verify verdict: retry / complete / abandon (±subdivision).

        Shared tail of ``_on_mission_verify_response`` and its async VLM
        continuation ``_on_vlm_completion_verdict``.
        """
        if action == "retry":
            self.get_logger().info(f"mission verify: {verdict} — retrying active task")
            # VLM-adjudicated completion — surface the reward-plateau FAILURE to the LLM. The reward
            # verify path otherwise records nothing on a retry, so the LLM only sees
            # "task still active" and blindly re-issues the identical instruction (a
            # direct replanning probe confirmed: no signal → repeat; the timeout hint
            # → subdivide; a reward-plateau hint → replan with a different approach).
            # Append a failed execution outcome with a reward-plateau-specific
            # Reflexion hint so the next (forced) tick replans tactic instead of
            # repeating. last_rskill_id is set by MissionState.record_attempt.
            self._renderer.append_execution(
                ExecutionEventRecord(
                    rskill_id=active.last_rskill_id or "",
                    outcome="failed",
                    summary=(
                        f"reward says NOT done: progress={progress_now:.2f} below the "
                        f"progress bar (success={success_now:.2f}, failed attempt "
                        f"{active.failures}/{DEFAULT_MAX_ATTEMPTS}); "
                        "the policy executed without a fault but did not accomplish the task"
                    ),
                    reflection=reflect_on_reward_plateau(progress_now),
                    stamp_ns=self.get_clock().now().nanoseconds,
                )
            )
            # A block kept for this verdict is judged now that it is in: below the cap it
            # is lifted, or the tick below returns early on the blocked task and the
            # mission idles.
            self._reconcile_object_query_block(tick=False)
            self._on_tick(force=True, tier="C", trigger="verdict")
            return
        if action == "complete":
            self._complete_active_and_advance(active, verdict, traceparent=traceparent)
            return
        if action == "abandon" and active.task_id == self._object_query_blocked_task_id:
            # Its target was never located: finer subtasks need it too, and re-armed under
            # the block every tick (a subdivision invite's included) returns early.
            self._object_query_blocked_task_id = None
            self._abandon_and_advance(mission, active, verdict, traceparent=traceparent)
            return
        if action == "abandon" and _should_offer_subdivision(
            active, self._subdivide_offered, DEFAULT_MAX_SUBDIVIDE_DEPTH
        ):
            # #123 — before abandoning a blocked task, give the LLM ONE chance to
            # decompose it into finer subtasks (depth-bounded; one offer per task
            # id via `_subdivide_offered` so a task that declines to decompose
            # still terminates in human-handoff rather than looping). Re-arm the
            # task to `active` so the normal dispatch / decompose_mission cycle
            # resumes, then nudge the reasoner with an explicit invite tick.
            self._subdivide_offered.add(active.task_id)
            mission.rearm_active()
            if self._core is not None:
                self._core.reset_kind_streak()
            self.get_logger().info(
                f"mission: task {active.task_id} blocked ({verdict}); offering subdivision "
                f"(depth {active.depth} < {DEFAULT_MAX_SUBDIVIDE_DEPTH})",
            )
            # No inline forced tick: the invite's own arrival forces one with
            # the invite actually present in context (see _on_prompt).
            self._emit_subdivision_invite(active, verdict, traceparent=traceparent)
            self._persist_ladder_state()
            return
        # action == "abandon" (no subdivision offer): advance with done=False.
        self._abandon_and_advance(mission, active, verdict, traceparent=traceparent)

    def _abandon_object_query_blocked(
        self, mission: MissionState, active: TaskState, *, traceparent: str | None = None
    ) -> None:
        """Abandon a task whose object query stayed unresolved through its failure budget.

        Idling it instead stalls the whole mission with nobody told: the later tasks never
        run and the operator is never asked. Only a block its counted failures justify is
        abandoned. One resting on a success still awaiting its verdict stays, for that
        verdict to settle. One whose predicted failure was never counted (the dispatch
        watchdog, a rejected goal, an unreadable result) is lifted, so the task recovers.
        """
        if active.failures < DEFAULT_MAX_ATTEMPTS:
            if not self._pending_success_verdicts_for(active):
                self._reconcile_object_query_block(tick=True)
            return
        self._object_query_blocked_task_id = None
        self._abandon_and_advance(
            mission,
            active,
            f"its object query failed at the failure budget "
            f"({active.failures}/{DEFAULT_MAX_ATTEMPTS} failed attempts)",
            traceparent=traceparent,
            trigger="object_query",
        )

    def _abandon_and_advance(
        self,
        mission: MissionState,
        active: TaskState,
        verdict: str,
        *,
        traceparent: str | None,
        tick: bool = True,
        trigger: str = "verdict",
    ) -> None:
        """Abandon ``active`` with ``verdict`` and activate the next task (or finish)."""
        nxt = self._renderer.advance_mission(done=False, verdict=verdict)
        self._persist_ladder_state()
        if nxt is not None:
            # A new active task is a fresh goal — clear the per-kind tick streak so
            # the next task isn't suppressed by `retry_cap` for re-using the same
            # tool kind (e.g. execute_rskill) the just-finished task ended on.
            # Mirrors the reset on a new operator prompt (see _on_prompt).
            if self._core is not None:
                self._core.reset_kind_streak()
            self.get_logger().info(
                f"mission: task {active.task_id} abandoned ✗ ({verdict}); "
                f"advancing → {nxt.task_id}={nxt.text[:60]!r}",
            )
        else:
            self.get_logger().info(
                f"mission: task {active.task_id} abandoned ✗ ({verdict}); MISSION COMPLETE",
            )
            self._emit_mission_complete(mission, traceparent=traceparent)
        if tick:
            self._on_tick(force=True, tier="C", trigger=trigger)

    def _dispatch_abandon_task(self, call: AbandonTaskTool, *, traceparent: str | None) -> None:
        """The model gives up the active task (``AbandonTaskTool``); refused mid-skill."""
        mission = self._renderer.mission
        active = mission.active() if mission is not None else None
        if mission is None or active is None:
            self._note_outcome("abandon_task", "refused: no active mission task", ok=False)
            return
        if self._active_rskill_goal is not None or self._rskill_inflight:
            # In flight covers the dispatch window too (server discovery, peer eviction):
            # an abandoned task's pending dispatch would still be sent.
            self._note_outcome(
                "abandon_task",
                "refused: a skill is still running; wait for its result",
                ok=False,
            )
            return
        self.get_logger().warning(f"mission: abandon_task {active.task_id}: {call.reason}")
        self._abandon_and_advance(
            mission, active, f"abandoned by the reasoner: {call.reason}", traceparent=traceparent
        )

    def _check_liveness(self) -> None:
        """1 Hz: never wait forever on a goal, an operator or a latch nobody resets.

        * A goal in flight whose runner left the graph for ``_RUNNER_GONE_S``, or with no
          result past its budget (patience, else the skill's ``max_execution_s``) plus
          ``inflight_grace_s``, fails as lost (``_fail_inflight_goal``).
        * A question to the operator unanswered for ``operator_reply_timeout_s`` abandons
          the active task: the mission moves on. Only idle time counts: the wait restarts
          on each new thing said and while a skill runs (the reasoner acting, not waiting).
        * A safety latch nobody reset for ``operator_reply_timeout_s``, or a reset no
          operator prompt followed for as long, ends the mission: every remaining task is
          abandoned as blocked (the reasoner never resets a latch, nor resumes after one).
          An operator jog counts towards neither.
        """
        now = time.monotonic()
        self._check_inflight_goal(now)
        reply_s = float(self.get_parameter("operator_reply_timeout_s").value)
        mission = self._renderer.mission
        active = mission.active() if mission is not None else None
        asked = self._renderer.awaiting_operator
        held = self._renderer.operator_hold.held
        if (
            asked is None
            or held  # the hold's own wait, below, ends the whole mission
            or self._active_rskill_goal is not None
            or self._rskill_inflight
        ):
            self._operator_wait_since = None
        else:
            if self._operator_wait_since is None or self._operator_wait_since[0] != asked:
                self._operator_wait_since = (asked, now)
            since = self._operator_wait_since[1]
            if reply_s > 0 and now - since >= reply_s:
                self._renderer.awaiting_operator = None
                self._operator_wait_since = None
                self.get_logger().warning(
                    f"reasoner.operator_reply_timeout after {reply_s:.0f}s: {asked!r}"
                )
                if mission is not None and active is not None:
                    self._abandon_and_advance(
                        mission,
                        active,
                        f"no operator reply in {reply_s:.0f}s to: {asked}",
                        traceparent=None,
                    )
        latched = self._renderer.safety_latched
        if not latched and not self._renderer.operator_hold.releasable:
            # Free, or an operator is jogging: no prompt could end the hold yet, so the
            # wait for one starts when the jog does end.
            self._latched_since = None
            return
        if self._latched_since is None:
            self._latched_since = now
        since = self._latched_since
        if not (reply_s > 0 and now - since >= reply_s) or mission is None or active is None:
            return
        way_out = (
            "no reset releases it: end the deploy and start it again"
            if self._renderer.safety_needs_restart
            else "only an operator resets it"
        )
        verdict = (
            f"blocked: the safety stop stayed latched {reply_s:.0f}s; {way_out}"
            if latched
            else f"blocked: no operator prompt in {reply_s:.0f}s after the safety stop"
        )
        self.get_logger().error(f"reasoner.mission_blocked {verdict}")
        while (task := mission.active()) is not None:
            self._abandon_and_advance(mission, task, verdict, traceparent=None, tick=False)
        self._latched_since = None  # the next mission gets its own full wait
        if held and not latched:
            self._renderer.awaiting_operator = None  # the mission it asked about is over

    def _check_inflight_goal(self, now: float) -> None:
        """``_check_liveness``'s goal leg: a lost runner, or no result past the budget."""
        inflight = self._active_rskill_goal
        if inflight is None:
            self._liveness_goal = None
            self._runner_gone_since = None
            return
        goal_handle, call, _traceparent = inflight
        goal_id = bytes(goal_handle.goal_id.uuid)
        # The budget is the skill's, on the graph clock the runner spends it on (sim time
        # in a sim slower than real time); the runner-gone leg stays on the wall clock.
        # Off sim time the node clock is the NTP-stepped system clock: the monotonic one
        # times the budget there, as in the runner (``graph_clock_fn``).
        on_sim_time = bool(self.get_parameter("use_sim_time").value)
        graph_now = self.get_clock().now().nanoseconds * 1e-9 if on_sim_time else now
        if self._liveness_goal is None or self._liveness_goal[0] != goal_id:
            self._liveness_goal = (goal_id, graph_now)
            self._runner_gone_since = None
        client = self._execute_rskill_client
        if client is not None and not client.server_is_ready():
            if self._runner_gone_since is None:
                self._runner_gone_since = now
            gone = self._runner_gone_since
            if now - gone >= _RUNNER_GONE_S:
                self._fail_inflight_goal(
                    f"the skill runner left the graph {now - gone:.0f}s ago mid-goal; its "
                    "result is lost"
                )
            return
        self._runner_gone_since = None
        patience = self._effective_patience_s(call)
        entry = self._palette.skill(call.rskill_id)
        budget = patience if patience > 0 else (entry.max_execution_s if entry else None)
        if budget is None:
            return
        elapsed = graph_now - self._liveness_goal[1]
        if elapsed > budget + float(self.get_parameter("inflight_grace_s").value):
            self._fail_inflight_goal(
                f"no result {elapsed:.0f}s after dispatch (budget {budget:.0f}s); the goal is lost"
            )

    def _fail_inflight_goal(self, reason: str) -> None:
        """End the in-flight goal as failed with ``reason`` (the result path, no result)."""
        inflight = self._active_rskill_goal
        generation = self._active_dispatch_generation
        if inflight is None or generation is None:
            return
        goal_handle, call, traceparent = inflight
        self.get_logger().error(f"execute_rskill lost rskill_id={call.rskill_id!r}: {reason}")
        with contextlib.suppress(Exception):  # reason: best-effort; the runner may be gone
            goal_handle.cancel_goal_async()

        from openral_core.exceptions import ROSRuntimeError

        class _Lost:
            def result(self) -> Any:
                raise ROSRuntimeError(reason)

        self._on_execute_rskill_result(
            call, generation, bytes(goal_handle.goal_id.uuid), _Lost(), traceparent
        )

    def _emit_mission_complete(self, mission: MissionState, *, traceparent: str | None) -> None:
        """Emit an honest operator-facing mission summary (self-prompt, §2).

        Frame_id ``openral_reasoner`` so it reaches operator surfaces but the
        reasoner's own subscriber filters it (no feedback loop). A new operator
        goal supersedes the finished mission via ``_on_prompt``.
        """
        if self._prompt_pub is None:
            return
        done = sum(1 for t in mission.tasks if t.status == "done")
        abandoned = sum(1 for t in mission.tasks if t.status == "abandoned")
        ledger = "; ".join(
            f"{t.task_id} {t.status}" + (f" [{t.last_verdict}]" if t.last_verdict else "")
            for t in mission.tasks
        )
        text = (
            f"Mission finished: {done} completed, {abandoned} abandoned. {ledger}. "
            "Awaiting the next goal."
        )
        msg = IDLPromptStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = "openral_reasoner"
        metadata: dict[str, Any] = {"source": "openral_reasoner", "mission": "complete"}
        if traceparent is not None:
            metadata["traceparent"] = traceparent
        msg.text = text
        msg.metadata_json = json.dumps(metadata, sort_keys=True)
        self._prompt_pub.publish(msg)
        self.get_logger().info(f"mission: {text}")

    def _dispatch_decompose_mission(self, call: DecomposeMissionTool) -> None:
        """Apply an LLM mission decomposition to the typed task queue (#123).

        Two modes by ``target_task_id`` (reward-gated task verification /
        reasoner playbooks ``decompose-mission``):

        * **subdivide** (id set) — flat-splice the named *active* blocked task in
          place with finer children via ``MissionState.subdivide_active``
          (depth-bounded). Only the active task may be subdivided; a stale /
          non-active id is logged and ignored.
        * **populate** (id empty) — replace the whole queue with a better
          decomposition of the operator goal, but only before any task has been
          attempted (``MissionState.has_started``) so a refinement never
          discards in-flight progress.

        Edits the S2 ledger only — no actuation. A forced Tier-C tick wakes the
        reasoner to act on the new active task.
        """
        mission = self._renderer.mission
        if call.target_task_id:
            if mission is None:
                self.get_logger().warning(
                    f"decompose_mission: target {call.target_task_id!r} but no active mission",
                )
                self._note_outcome("decompose_mission", "ignored: there is no mission", ok=False)
                return
            active = mission.active()
            if active is None or active.task_id != call.target_task_id:
                self.get_logger().warning(
                    f"decompose_mission: target {call.target_task_id!r} is not the active task "
                    f"(active={active.task_id if active else None!r}) — ignored",
                )
                self._note_outcome(
                    "decompose_mission",
                    f"ignored: {call.target_task_id!r} is not the active task "
                    f"({active.task_id if active else 'none'} is)",
                    ok=False,
                )
                return
            child = mission.subdivide_active(call.rendered_subtasks())
            if child is None:
                # Depth bound reached (or empty) — fall through to the existing
                # attempt-cap → abandon → human-handoff ladder; do not loop.
                self.get_logger().info(
                    f"decompose_mission: refused to subdivide {call.target_task_id!r} "
                    f"(depth {active.depth} ≥ {DEFAULT_MAX_SUBDIVIDE_DEPTH}) — will hand off",
                )
                self._note_outcome(
                    "decompose_mission",
                    f"refused: {call.target_task_id!r} is already split as finely as allowed",
                    ok=False,
                    reflection="do not split it again; try another skill or hand off.",
                )
                return
            self._renderer.set_mission(mission)  # bump seq so the new active task wakes a tick
            self._persist_ladder_state()
            self.get_logger().info(
                f"decompose_mission: subdivided {call.target_task_id!r} into "
                f"{len(call.subtasks)} subtask(s) → active {child.task_id}={child.text[:60]!r}",
            )
        else:
            if mission is not None and mission.has_started():
                self.get_logger().warning(
                    "decompose_mission: populate ignored — the mission has already started "
                    "(use target_task_id to subdivide the active task instead)",
                )
                self._note_outcome(
                    "decompose_mission",
                    "ignored: the mission has started; only the active task can be split "
                    "(set target_task_id)",
                    ok=False,
                )
                return
            # Keep the operator goal the subtasks serve: the Mission card shows it above them.
            new_mission = MissionState(
                call.rendered_subtasks(),
                goal=mission.goal if mission is not None else None,
                correlation_id=mission.correlation_id if mission is not None else None,
            )
            if new_mission.is_empty():
                return
            self._renderer.set_mission(new_mission)
            self._subdivide_offered.clear()
            self._persist_ladder_state()
            self.get_logger().info(
                f"decompose_mission: populated mission with {len(new_mission)} task(s) — "
                f"active={getattr(new_mission.active(), 'text', '')[:60]!r}",
            )
        if self._core is not None:
            self._core.reset_kind_streak()
        self._on_tick(force=True, tier="C", trigger="decompose")

    def _emit_subdivision_invite(
        self,
        task: TaskState,
        verdict: str,
        *,
        traceparent: str | None,
    ) -> None:
        """Self-prompt inviting the LLM to subdivide a blocked task (#123).

        frame_id ``mission`` so the reasoner *consumes* it on the next tick (it is
        a cascade source, unlike ``openral_reasoner`` operator summaries) without
        rebuilding the deterministic mission queue.
        """
        if self._prompt_pub is None:
            return
        text = (
            f"Task {task.task_id} ({task.text!r}) is blocked: {verdict}. It is too coarse "
            "for one skill — call decompose_mission with target_task_id="
            f"{task.task_id!r} and an ordered list of finer subtasks to break it down and "
            "continue, or it will be handed off to the operator."
        )
        msg = IDLPromptStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = "mission"
        metadata: dict[str, Any] = {"source": "mission", "task_id": task.task_id}
        if traceparent is not None:
            metadata["traceparent"] = traceparent
        msg.text = text
        msg.metadata_json = json.dumps(metadata, sort_keys=True)
        self._prompt_pub.publish(msg)

    def _emit_enumeration_invite(
        self,
        task: TaskState,
        *,
        traceparent: str | None,
    ) -> None:
        """Self-prompt forcing a collective task to be enumerated + decomposed.

        Emitted by the execute gate (``_dispatch_execute_rskill``) when the
        active task targets a collective/quantified set ("put ALL the objects in
        the basket"). A skill acts on one specific object, so the LLM must look at
        the live ``scene_objects`` list (already in its context every tick) and
        split the task into one concrete subtask per object before any actuation.
        frame_id ``mission`` so the reasoner consumes it next tick (cascade source)
        without rebuilding the deterministic queue — same channel as
        ``_emit_subdivision_invite``.
        """
        if self._prompt_pub is None:
            return
        text = (
            f"REFUSED to run a skill on task {task.task_id} ({task.text!r}): it targets a "
            "COLLECTIVE/quantified set ('all', 'every', 'the objects', …), not a single "
            "object. A skill acts on exactly ONE specific object. Look at the "
            "`in_view` line in your context (every object the detector sees, with a "
            "stable id and camera-space pixel centre; `scene_objects` adds 3D positions "
            "when depth is available) — and call decompose_mission(target_task_id="
            f"{task.task_id!r}, subtasks=[…]) to split this into one grounded subtask per "
            "specific object. Each subtask is {object_ref: <ONE specific object>, text: "
            "<instruction naming that object>}, e.g. {object_ref: 'milk', text: 'pick up "
            "the milk and put it in the basket'}, {object_ref: 'ketchup', text: 'pick up "
            "the ketchup and put it in the basket'}. object_ref must be ONE concrete "
            "object (never 'all'/'objects'/'the first batch'). Do NOT call execute_rskill "
            "until the active task names a single specific object."
        )
        msg = IDLPromptStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = "mission"
        metadata: dict[str, Any] = {"source": "mission", "task_id": task.task_id}
        if traceparent is not None:
            metadata["traceparent"] = traceparent
        msg.text = text
        msg.metadata_json = json.dumps(metadata, sort_keys=True)
        self._prompt_pub.publish(msg)

    def _memory_now(self) -> str:
        """An ISO-8601 timestamp from the ROS clock (sim-time-aware) for memory entries."""
        secs = self.get_clock().now().nanoseconds / 1e9
        return datetime.datetime.fromtimestamp(secs, tz=datetime.UTC).isoformat(timespec="seconds")

    def _persist_memory(self) -> None:
        """Write the live store back to ``MEMORY.md`` (advisory — a failure logs, never raises)."""
        if self._memory_store is None or self._memory_md_path is None:
            return
        try:
            self._memory_md_path.write_text(self._memory_store.to_markdown(), encoding="utf-8")
        except OSError as exc:
            self.get_logger().warning(f"memory: failed to persist {self._memory_md_path!r}: {exc}")

    def _archive_memory_entry(self, entry: MemoryEntry) -> None:
        """Append one superseded/deleted entry to the JSONL recall log (best-effort)."""
        self._memory_archive.append(entry)
        if self._memory_md_path is None:
            return
        archive_path = self._memory_archive_path(self._memory_md_path)
        record = {
            "section": entry.section,
            "content": entry.content,
            "importance": entry.importance,
            "timestamp": entry.timestamp,
            "status": entry.status,
        }
        try:
            with archive_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(record, sort_keys=True) + "\n")
        except OSError as exc:
            self.get_logger().warning(f"memory: failed to append archive {archive_path!r}: {exc}")

    def _reprompt_memory(self, text: str, *, traceparent: str | None) -> None:
        """Re-prompt with a memory result so the next tick sees it (frame_id ``memory``)."""
        assert self._prompt_pub is not None
        msg = IDLPromptStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = "memory"  # consumed by _on_prompt → next tick
        msg.text = text
        metadata: dict[str, Any] = {"source": "memory"}
        if traceparent is not None:
            metadata["traceparent"] = traceparent
        msg.metadata_json = json.dumps(metadata, sort_keys=True)
        self._prompt_pub.publish(msg)

    def _dispatch_memory_write(
        self,
        call: MemoryWriteTool,
        *,
        traceparent: str | None,
    ) -> None:
        """Apply one explicit MEMORY.md edit, persist it, and confirm (§3 / Phase 4c).

        The reasoner's first **write-capable** tool: an ``add``/``update``/``supersede``/
        ``delete`` op over a typed ``MemorySection`` — never a
        free-form rewrite (the writer half of the Statler reader/writer split). The
        edit is applied to the live store, any entry that *left* the file (an
        ``update``-replaced or ``delete``-removed prior) is appended to the archival
        recall log, the file is persisted, the ``## MEMORY`` context block is
        re-rendered (so the next tick reads the new fact), and a short confirmation is
        re-prompted. Advisory only — a wrong memory yields a bad plan the C++ safety
        kernel still vetoes (CLAUDE.md §1.1).
        """
        if self._memory_store is None:
            self.get_logger().warning(
                "dispatch: memory_write received but no MEMORY.md backend is wired",
            )
            return
        archived = self._memory_store.apply(
            op=call.op,
            section=call.section,
            content=call.content,
            importance=call.importance,
            target=call.target,
            now=self._memory_now(),
        )
        if archived is not None:
            self._archive_memory_entry(archived)
        # Reasoner playbooks, Phase 5 — consolidate: merge any exact-duplicate facts the write
        # may have introduced, paging the removed copies to the archive (Mem0).
        for dup in self._memory_store.consolidate():
            self._archive_memory_entry(dup)
        self._persist_memory()
        self._renderer.set_memory_block(self._render_memory_block())
        detail = f"{call.op} [{call.section}]"
        body = call.target if call.op == "delete" else call.content
        self.get_logger().info(f"dispatch: memory_write {detail} {body!r} → persisted")
        self._reprompt_memory(
            f"memory updated: {detail} — {body!r}. Continue the task.",
            traceparent=traceparent,
        )

    def _dispatch_memory_search(
        self,
        call: MemorySearchTool,
        *,
        traceparent: str | None,
    ) -> None:
        """Recall archived memory entries by keyword and re-prompt (§3 / Phase 4c).

        Read-only (the reader half): current memory is already in the ``## MEMORY``
        context block every tick, so this searches only the **archive** — superseded /
        deleted entries that left the live file — ranked by importance then recency
        (MemGPT recall). No actuation, no file write.
        """
        hits = MemoryStore.search(
            self._memory_archive,
            query=call.query,
            section=call.section,
            limit=call.limit,
        )
        if hits:
            lines = "\n".join(h.render_line() for h in hits)
            text = f"memory_search {call.query!r} — {len(hits)} archived match(es):\n{lines}"
        else:
            text = f"memory_search {call.query!r} — no archived memory matches."
        self.get_logger().info(f"dispatch: memory_search {call.query!r} → {len(hits)} hit(s)")
        self._reprompt_memory(text, traceparent=traceparent)

    def _manifest_for_rskill(self, rskill_id: str) -> RSkillManifest | None:
        """The ``RSkillManifest`` for ``rskill_id`` (cached), or None.

        VLA/reward VRAM-fit pairing — the pre-dispatch gate needs the VLA's
        ``min_vram_gb``. The cache is primed by ``_seed_palette`` from the
        very manifests the LLM is offered, so **every** palette skill resolves;
        the ``rSkill.list_installed()`` fallback below covers only ids that
        reached the graph some other way (a Hub-installed skill not on any
        ``rskill_search_paths`` root). ``rSkill`` pulls torch, so it stays lazy.

        Returning ``None`` disables the VRAM gate for that dispatch, which is
        why the priming matters: the registry alone left the gate dead for
        every VLA on a search-path-seeded palette.
        """
        if rskill_id in self._manifests_by_id:
            return self._manifests_by_id[rskill_id]
        from openral_rskill.loader import rSkill  # heavy (torch) — lazy

        for entry in rSkill.list_installed():
            if entry.repo_id != rskill_id:
                continue
            try:
                manifest = RSkillManifest.from_yaml(entry.manifest_path)
            except (OSError, ValueError) as exc:
                self.get_logger().warning(f"manifest load failed for {rskill_id!r}: {exc}")
                return None
            self._manifests_by_id[rskill_id] = manifest
            return manifest
        return None

    def _refuse_unfittable_vla(  # noqa: PLR0911  # reason: one early return per refusal tier
        self,
        call: ExecuteRskillTool,
        *,
        traceparent: str | None,
    ) -> bool:
        """VRAM pre-dispatch gate: refuse a VLA that cannot fit the GPU.

        On a miss, refuses + publishes a ``FailureTrigger`` (bounded retries →
        handoff) rather than OOM mid-run. Returns ``True`` when refused (caller
        must not send the goal). Three tiers, all refusing with the same
        ``vram_insufficient`` evidence:

        1. Live free-VRAM probe (needs ``active_min_vram_gb`` + a readable
           ``nvidia-smi``): the static pair check budgets against the card's
           TOTAL, blind to other processes — observed live (2026-07-20): an
           external vLLM server held 4.7 GB of an 8 GB card, molmoact2
           (declared 4.0 GB) passed the static gates and burned ~30 s in a CUDA
           OOM abort. Skipped when the skill is already resident
           (``_resident_vla_id``, re-dispatch needs ~0 new VRAM), when
           ``vram_lifecycle_peers`` are configured (their eviction frees VRAM
           the probe can't see), when the manifest declares no size, or when
           free VRAM is unreadable.
        0. Launch preflight verdict (``vram_refused_rskill_ids``): a policy the deploy
           CLI refused against the free VRAM before any model loaded is refused
           outright — tier 1 is skipped under lifecycle peers and tier 2 budgets
           against the card's total, so neither would catch it.
        2. Static VLA+reward pair fit: when a reward model is active and GPU
           total is known, the pair must fit the card.

        Skipped entirely (dispatch proceeds) when the skill is not a VLA / not
        installed.
        """
        if call.rskill_id in self._vram_refused_rskill_ids:
            detail = (
                f"policy {call.rskill_id!r} was refused by the launch preflight: it cannot "
                "co-reside with the reward model in the GPU VRAM that was free before any "
                "OpenRAL model loaded, so evicting lifecycle peers cannot make room. "
                "Relaunch with more free VRAM or pick a smaller skill."
            )
            self.get_logger().error(f"dispatch: refusing execute_rskill — {detail}")
            self._publish_skill_failure(
                kind=_KIND_CONTROLLER,
                rskill_id=call.rskill_id,
                evidence=ControllerEvidence(
                    controller_name=call.rskill_id,
                    state="vram_insufficient",
                    detail=detail[:480],
                ),
                traceparent=traceparent,
            )
            return True
        vla = self._manifest_for_rskill(call.rskill_id)
        if vla is None or vla.kind not in POLICY_KINDS:
            return False
        from openral_sim._quantization import resolved_runtime_dtype

        # The dtype the runner will load at: $OPENRAL_QUANTIZATION_DTYPE and the
        # manifest's policy_extras override quantization.dtype / pro_default.
        try:
            vla_dtype = resolved_runtime_dtype(vla)
        except ROSConfigError as exc:
            self.get_logger().error(f"dispatch: refusing execute_rskill — {exc}")
            self._publish_skill_failure(
                kind=_KIND_CONTROLLER,
                rskill_id=call.rskill_id,
                evidence=ControllerEvidence(
                    controller_name=call.rskill_id,
                    state="vram_insufficient",
                    detail=str(exc)[:480],
                ),
                traceparent=traceparent,
            )
            return True
        vla_min_gb = vla.active_min_vram_gb(dtype=vla_dtype)
        if call.rskill_id == self._resident_vla_id:
            # Re-dispatch of the skill the runner already holds warm: its own
            # residency is why free VRAM is low, and re-running it needs ~0
            # new VRAM — the live probe would falsely refuse every large-VLA
            # dispatch after the first. Tier-2 (static pair fit) still applies.
            self.get_logger().info(
                f"dispatch: skill {call.rskill_id!r} already resident in the runner; "
                "skipping the live free-VRAM probe",
            )
        elif self.get_parameter("runner_releases_rskill").value:
            # Robots sharing one GPU, each runner freeing its policy after every goal: the
            # free VRAM counts the other robots' policies, which come and go. Measured on
            # the two-robot aisle, two policies fit beside the sim (m48-m50, no OOM) while
            # the probe refused one against the other's (m55-m57: 9.0 GB declared, 8.2 GB
            # free). A load that does not fit fails in the runner, typed.
            self.get_logger().info(
                f"dispatch: {call.rskill_id!r} on a runner that releases its policy; the live "
                "free-VRAM probe is skipped (it would count the other robots' policies)",
            )
        elif vla_min_gb is not None and vla_min_gb > 0.0 and not self._vram_lifecycle_peers:
            free_gb = _detect_gpu_free_vram_gb()
            if 0.0 < free_gb < vla_min_gb:
                detail = (
                    f"VLA {call.rskill_id!r} declares {vla_min_gb:.1f} GB at its active "
                    f"quantization ({vla_dtype.value}) but only {free_gb:.1f} GB of GPU VRAM "
                    "is free right now "
                    f"(total {self._gpu_total_vram_gb:.1f} GB) — another process is likely "
                    "holding the difference. Refusing before dispatch instead of OOMing "
                    "mid-load; free VRAM or pick a smaller skill."
                )
                self.get_logger().error(f"dispatch: refusing execute_rskill — {detail}")
                self._publish_skill_failure(
                    kind=_KIND_CONTROLLER,
                    rskill_id=call.rskill_id,
                    evidence=ControllerEvidence(
                        controller_name=call.rskill_id,
                        state="vram_insufficient",
                        detail=detail[:480],
                    ),
                    traceparent=traceparent,
                )
                return True
        if self._reward_manifest is None or self._gpu_total_vram_gb <= 0.0:
            return False
        if vla.reward_rskill_name and vla.reward_rskill_name != self._reward_manifest.name:
            self.get_logger().warning(
                f"reward pairing mismatch: VLA {call.rskill_id!r} names "
                f"{vla.reward_rskill_name!r} but the active reward model is "
                f"{self._reward_manifest.name!r}",
            )
        try:
            assert_vla_reward_fits(
                vla,
                self._reward_manifest,
                self._gpu_total_vram_gb,
                pro_installed=self._pro_quantization,
                vla_dtype=vla_dtype,
            )
        except (ROSGPUMemoryError, ROSConfigError) as exc:
            self.get_logger().error(
                f"dispatch: refusing execute_rskill {call.rskill_id!r} — VLA + reward "
                f"model cannot co-reside on GPU: {exc}",
            )
            self._publish_skill_failure(
                kind=_KIND_CONTROLLER,
                rskill_id=call.rskill_id,
                evidence=ControllerEvidence(
                    controller_name=call.rskill_id,
                    state="vram_insufficient",
                    detail=str(exc)[:480],
                ),
                traceparent=traceparent,
            )
            return True
        return False

    def _dispatch_execute_rskill(  # noqa: PLR0911, PLR0912, PLR0915  # reason: linear refusal gates before the goal is sent
        self,
        call: ExecuteRskillTool,
        *,
        traceparent: str | None,
    ) -> None:
        """Send an ``ExecuteRskill.Goal`` to ``/openral/execute_rskill``.

        Feedback streams via ``_on_execute_rskill_feedback`` (warning
        channel — visible to the operator). Goal-response and result
        futures attach ``_on_execute_rskill_goal_response`` and
        ``_on_execute_rskill_result``; both paths emit a
        ``FailureTrigger`` on ``/openral/failure/rskill`` on
        rejection/abort. A one-shot deadline timer fires
        ``_on_execute_rskill_deadline`` when ``call.deadline_s`` is
        positive, producing a ``KIND_TIMEOUT`` event.
        """
        # Grounding gate: a skill acts on ONE specific object, so refuse to
        # actuate while the active mission task targets a collective/quantified
        # set ("put ALL the objects in the basket"). Self-prompt the LLM to
        # enumerate (scene_objects is in its context) and decompose into one
        # subtask per object; once it does, the active task names a single
        # object and this gate passes. No attempt is recorded — a refused
        # actuation is not a try at the task.
        mission = self._renderer.mission
        active = mission.active() if mission is not None else None
        if active is not None and is_collective_target(active.text):
            self.get_logger().info(
                f"execute gate: refusing execute_rskill on collective task "
                f"{active.task_id} ({active.text[:60]!r}) — inviting per-object decomposition",
            )
            # No inline forced tick: the invite's own arrival forces one with
            # the invite actually present in context (see _on_prompt).
            self._emit_enumeration_invite(active, traceparent=traceparent)
            return
        # Busy gate: the runner serves ONE goal at a time, and a forced tick
        # mid-execution (failure event, operator prompt) used to double-
        # dispatch blind — silently overwriting the in-flight goal handle and
        # orphaning the VRAM peers frozen for it. Refuse, tell the LLM why
        # (the in_flight context line plus this feedback), and let it wait or
        # poll instead.
        if self._rskill_inflight:
            inflight = self._renderer.inflight_skill or "(dispatching)"
            self.get_logger().info(
                f"dispatch: refusing execute_rskill {call.rskill_id!r} — "
                f"goal {inflight!r} is already in flight",
            )
            self._renderer.append_execution(
                ExecutionEventRecord(
                    rskill_id=call.rskill_id,
                    outcome="failed",
                    summary=f"refused: skill {inflight} is already in flight",
                    reflection=(
                        "a skill goal is already running — do NOT dispatch another; "
                        "wait for its result or poll query_task_progress."
                    ),
                    stamp_ns=self.get_clock().now().nanoseconds,
                )
            )
            return
        # A plan decoded against an older palette snapshot (an LLM call in flight when a
        # result retired the skill, e.g. a GPU OOM) must not re-send the retired skill.
        if call.rskill_id not in self._palette.execute_rskill_ids:
            # Retired (a permanent failure) or dropped by a re-seed's runtime filter (its
            # server, policy-state publisher or import deps): only the first is permanent.
            why = self._retired_rskills.get(call.rskill_id)
            self.get_logger().warning(
                f"dispatch: refusing execute_rskill {call.rskill_id!r} — no longer in the "
                + (f"palette (retired: {why})" if why else "palette (not available now)"),
            )
            self._renderer.append_execution(
                ExecutionEventRecord(
                    rskill_id=call.rskill_id,
                    outcome="failed",
                    summary=(
                        f"refused: skill {call.rskill_id} was retired ({why})"
                        if why
                        else f"refused: skill {call.rskill_id} is not available now"
                    ),
                    reflection=(
                        "this skill failed permanently earlier (see its failure) and is "
                        "withdrawn until the operator re-admits it — use a different skill, "
                        "or report it to the operator."
                        if why
                        else "this skill is not in the palette now (its server or HAL is "
                        "not up); use a different skill, or wait and retry when it returns."
                    ),
                    stamp_ns=self.get_clock().now().nanoseconds,
                )
            )
            return
        # A request the robot cannot honour is refused here, not sent: the runner would
        # refuse it with FAILURE_CONFIG_ERROR, which retires the (usable) skill.
        description = self._robot_description
        if call.start_from_home and (description is None or not description.arms_down_pose):
            self.get_logger().warning(
                f"dispatch: refusing execute_rskill {call.rskill_id!r} with start_from_home — "
                "the robot declares no arms_down_pose",
            )
            self._renderer.append_execution(
                ExecutionEventRecord(
                    rskill_id=call.rskill_id,
                    outcome="failed",
                    summary="refused: start_from_home, but this robot declares no home pose",
                    reflection=(
                        "this robot has no home pose: dispatch the skill again without "
                        "start_from_home."
                    ),
                    stamp_ns=self.get_clock().now().nanoseconds,
                )
            )
            return
        # Per-task dispatch bound (#562): checked where a goal would be sent, so it holds
        # whatever the results said, a reward verdict that never came included. The usual
        # abandon path ends the task (one subdivision offer, then hand-off); no goal is sent.
        if (
            mission is not None
            and active is not None
            and active.attempts >= DEFAULT_MAX_TASK_DISPATCHES
        ):
            self.get_logger().info(
                f"execute gate: task {active.task_id} used its {DEFAULT_MAX_TASK_DISPATCHES} "
                f"dispatches; not sending {call.rskill_id!r}",
            )
            self._apply_mission_verdict(
                "abandon",
                f"not complete after {active.attempts} dispatch(es), the per-task bound",
                mission=mission,
                active=active,
                progress_now=0.0,
                success_now=0.0,
                traceparent=traceparent,
            )
            return
        # Target grounding: the LLM named a grasp/place target; ground it now, before any
        # latch or eviction, and refuse the dispatch (goal NOT sent) when it does not ground.
        try:
            grasp_declaration, place_declaration = self._ground_targets(call)
        except ROSReasonerInvalidPlan as exc:
            self.get_logger().warning(
                f"dispatch: refusing execute_rskill {call.rskill_id!r} — {exc!s}",
            )
            self._renderer.append_execution(
                ExecutionEventRecord(
                    rskill_id=call.rskill_id,
                    outcome="failed",
                    summary=f"refused: {exc!s}",
                    reflection=(
                        "the named target did not ground — disambiguate (recall_object and "
                        "pass object_id), or look for it."
                    ),
                    stamp_ns=self.get_clock().now().nanoseconds,
                )
            )
            return
        assert self._execute_rskill_client is not None
        # Non-blocking single probe: ActionClient.wait_for_server
        # spins the executor; passing a short timeout keeps the tick
        # bounded if the F1 server is not yet on the graph.
        if (
            not self._execute_rskill_client.server_is_ready()
            and not self._execute_rskill_client.wait_for_server(
                timeout_sec=_EXECUTE_SKILL_SERVER_PROBE_S,
            )
        ):
            if self._defer_until_execute_server(call, traceparent):
                return
            self.get_logger().warning(
                "dispatch: execute_rskill server /openral/execute_rskill not on graph after "
                "execute_server_wait_s; "
                f"emitting KIND_CONTROLLER FailureTrigger for rskill_id={call.rskill_id!r}",
            )
            self._publish_skill_failure(
                kind=_KIND_CONTROLLER,
                rskill_id=call.rskill_id,
                evidence=ControllerEvidence(
                    controller_name=call.rskill_id,
                    state="unavailable",
                    detail="action server /openral/execute_rskill not on graph",
                ),
                traceparent=traceparent,
            )
            return
        self._execute_server_wait_deadline = None

        # VLA/reward VRAM-fit pairing — a VLA runs only with its reward model resident alongside it.
        # Refuse (and notify) before the goal is sent if the pair can't co-reside
        # on the GPU, rather than running the VLA with no progress signal / OOMing
        # mid-run. No attempt is recorded — a refused dispatch is not a try.
        if self._refuse_unfittable_vla(call, traceparent=traceparent):
            return

        # Reward-gated task verification §2 — count this dispatch as an attempt at the active
        # mission task so the reward gate can bound retries (abandon + hand off after the cap).
        # execute_rskill is the actuation tool; locate/query are separate tools, so a dispatch here
        # is a manipulation attempt at the active task.
        mission = self._renderer.mission
        if mission is not None and mission.active() is not None:
            mission.record_attempt(
                rskill_id=call.rskill_id, trace_id=traceparent, prompt=call.prompt or ""
            )
            self._unverified_success = None
            # VLM-adjudicated completion amendment — an execute dispatch is real progress on the
            # active task, so the per-task locate budget resets (locate cycles only
            # count toward abandonment while no skill has been dispatched).
            self._reset_task_locate_budget()
            self._persist_ladder_state()

        # Latch the busy gate for the whole send→terminal window (the
        # accepted-goal handle alone leaves the send→accept gap unguarded).
        # Cleared on rejection / send failure / terminal result. The renderer
        # mirrors the phase ("dispatching" now, "running" on accept) so the
        # LLM can tell a cold-loading goal from a stalled one instead of
        # escalating to the operator mid-load.
        self._rskill_inflight = True
        self._active_dispatch_identity = (call.rskill_id, traceparent)
        active = mission.active() if mission is not None else None
        self._active_dispatch_task_id = active.task_id if active is not None else None
        self._active_dispatch_mission_generation = self._mission_generation
        dispatched_entry = self._palette.skill(call.rskill_id)
        self._active_dispatch_completes_task = (
            dispatched_entry is not None and dispatched_entry.completes_task_on_success
        )
        self._dispatch_generation += 1
        self._active_dispatch_hold = self._renderer.operator_hold.generation
        generation = self._dispatch_generation
        self._active_dispatch_generation = generation
        self._grounded_declarations = (generation, grasp_declaration, place_declaration)
        self._renderer.set_inflight_skill(
            call.rskill_id,
            stamp_ns=self.get_clock().now().nanoseconds,
            state="dispatching",
        )
        # Arm the dispatch-phase watchdog with the latch: if neither the peer
        # eviction nor the goal response resolves within the ceiling, the
        # runner/peer died post-probe and nothing else would ever release the
        # latch (the deadline timer only arms on ACCEPT).
        self._dispatch_send_future = None
        watchdog_s = self.get_parameter("dispatch_watchdog_s").get_parameter_value().double_value
        if watchdog_s > 0:
            self._dispatch_watchdog = self.create_timer(
                watchdog_s,
                lambda: self._on_dispatch_watchdog(call, generation, traceparent),
                clock=_STEADY_CLOCK,
            )

        # Single-resident-skill VRAM eviction — free GPU lifecycle peers (the object detector)
        # before the policy loads, then reactivate when the skill finishes. Sequenced so the peer's
        # VRAM is released before the goal reaches the runner; an 8 GB card OOMs if the ~1.3 GB
        # detector co-resides with the VLA.
        if self._vram_lifecycle_peers:
            self._free_vram_peers_then_send(
                call,
                list(self._vram_lifecycle_peers),
                generation,
                traceparent,
            )
        else:
            self._send_execute_rskill_goal(call, generation, traceparent)

    def _defer_until_execute_server(self, call: ExecuteRskillTool, traceparent: str | None) -> bool:
        """Hold ``call`` while ``/openral/execute_rskill`` is not yet on the graph.

        Returns ``True`` when the dispatch was deferred: the busy gate is held
        (so a forced tick cannot double-dispatch) and a one-shot timer re-runs
        the dispatch after ``_EXECUTE_SKILL_SERVER_RETRY_S``. Returns ``False``
        once ``execute_server_wait_s`` has passed since the first miss, and the
        caller fails the dispatch with KIND_CONTROLLER as before.
        """
        wait_s = self.get_parameter("execute_server_wait_s").get_parameter_value().double_value
        now = time.monotonic()
        if self._execute_server_wait_deadline is None:
            self._execute_server_wait_deadline = now + max(0.0, wait_s)
            if wait_s > 0:
                self.get_logger().info(
                    f"dispatch: /openral/execute_rskill not on the graph yet; holding "
                    f"execute_rskill {call.rskill_id!r} for up to {wait_s:g} s",
                )
        if now >= self._execute_server_wait_deadline:
            self._execute_server_wait_deadline = None
            self._rskill_inflight = False
            self._renderer.set_inflight_skill(None)
            return False
        self._rskill_inflight = True
        self._renderer.set_inflight_skill(
            call.rskill_id,
            stamp_ns=self.get_clock().now().nanoseconds,
            state="dispatching",
        )

        def _retry() -> None:
            self._cancel_execute_server_retry()
            self._rskill_inflight = False
            self._dispatch_execute_rskill(call, traceparent=traceparent)
            if self._execute_server_retry_timer is None and not self._rskill_inflight:
                # A gate refused the re-dispatch (collective task, busy): the
                # wait is over, and nothing holds the in-flight line.
                self._execute_server_wait_deadline = None
                self._renderer.set_inflight_skill(None)

        self._execute_server_retry_timer = self.create_timer(
            _EXECUTE_SKILL_SERVER_RETRY_S, _retry, clock=_STEADY_CLOCK
        )
        return True

    def _arm_policy_state_watch(self) -> None:
        """Re-check ``/openral/policy_state`` every ``_POLICY_STATE_WATCH_S`` (idempotent)."""
        if self._policy_state_watch is None:
            self._policy_state_watch = self.create_timer(
                _POLICY_STATE_WATCH_S, self._watch_for_policy_state
            )

    def _watch_for_policy_state(self) -> None:
        """Re-seed the palette when ``/openral/policy_state`` gains or loses its publisher.

        The seed re-arms (or cancels) this watch, so it runs as long as a policy-state skill
        is capability-matched: a HAL that deactivates destroys its publisher, and the skill
        must leave the palette before its last sample goes stale under a dispatch.
        """
        published = self.count_publishers(_POLICY_STATE_TOPIC) > 0
        if published == self._policy_state_published_at_seed:
            return
        change = "appeared" if published else "disappeared"
        old_count = len(self._palette.execute_rskill_ids)
        try:
            self._maybe_seed_palette_from_search_paths()
        except Exception as exc:  # reason: a timer callback must not kill the executor
            self.get_logger().error(
                f"palette refresh ({_POLICY_STATE_TOPIC} {change}) failed: "
                f"{type(exc).__name__}: {exc}",
            )
            # Settle on the new presence so a failing seed is not retried every second.
            self._policy_state_published_at_seed = published
            return
        self.get_logger().info(
            f"palette refreshed ({_POLICY_STATE_TOPIC} {change}): "
            f"{old_count} → {len(self._palette.execute_rskill_ids)} skills",
        )

    def _cancel_policy_state_watch(self) -> None:
        """Cancel and destroy the policy-state watch timer, if any."""
        timer = self._policy_state_watch
        self._policy_state_watch = None
        if timer is not None:
            timer.cancel()
            self.destroy_timer(timer)

    def _cancel_execute_server_retry(self) -> None:
        """Cancel and destroy the pending re-probe timer, if any."""
        timer = self._execute_server_retry_timer
        self._execute_server_retry_timer = None
        if timer is not None:
            timer.cancel()
            self.destroy_timer(timer)

    def _abandon_execute_server_wait(self) -> None:
        """Drop a dispatch waiting for the runner (lifecycle teardown)."""
        if self._execute_server_retry_timer is None and self._execute_server_wait_deadline is None:
            return
        self._cancel_execute_server_retry()
        self._execute_server_wait_deadline = None
        self._rskill_inflight = False
        self._renderer.set_inflight_skill(None)

    def _set_reward_task(self, task: str) -> None:
        """Publish the instruction the reward monitor should score (2026-06-29).

        ``/openral/reward/active_task`` carries the EXACT prompt the VLA is running
        (the active subtask) on dispatch, and empty on result. The reward leg only
        scores while non-empty AND scores that instruction — so a single-object pick
        is judged as the task the policy is actually doing, not the collective goal.
        No-op when std_msgs is unavailable.
        """
        if self._reward_active_pub is None:
            return
        msg = IDLString()
        msg.data = task
        self._reward_active_pub.publish(msg)

    def _send_execute_rskill_goal(
        self,
        call: ExecuteRskillTool,
        generation: int,
        traceparent: str | None,
    ) -> None:
        """Build and send the ``ExecuteRskill.Goal`` (the VLA dispatch itself)."""
        if generation != self._active_dispatch_generation:
            return
        if self._renderer.operator_hold.generation != self._active_dispatch_hold:
            # Peer eviction outlasted a stop: the goal was decided before it.
            self._cancel_dispatch_watchdog(generation)
            self._settle_dispatch_step("failed")
            self.get_logger().warning(
                f"dispatch: not sending execute_rskill {call.rskill_id!r}: a stop came first"
            )
            self._note_outcome(
                "execute_rskill",
                f"not sent: {call.rskill_id} was decided before a stop",
                ok=False,
            )
            self._release_execute_dispatch_after_response()
            return
        assert self._execute_rskill_client is not None
        goal = IDLExecuteRskill.Goal()
        goal.rskill_id = call.rskill_id
        goal.revision = ""
        # An empty LLM prompt leaves the VLA with no task-conditioning; fall back
        # to the active mission task's text (the actual instruction).
        mission = self._renderer.mission
        active = mission.active() if mission is not None else None
        goal.prompt = _resolve_execute_prompt(
            call.prompt, active.text if active is not None else None
        )
        # 2026-06-29 — open the reward-scoring window with the SAME instruction the
        # VLA gets, so the reward model scores the task the policy is actually doing.
        self._set_reward_task(goal.prompt)
        # The reasoner does not yet construct a SkillPrompt payload —
        # F4 stays on the text path; the structured-prompt route is
        # wired in a later follow-up.
        goal.prompt_metadata_json = ""
        # rSkill structured goal parameters — forward the LLM's per-skill structured params, if
        # any. Wrapped-ROS adapters merge ``goal_params_json`` over
        # their manifest's ``default_goal_json`` at configure-time.
        goal.goal_params_json = call.goal_params_json
        # VLM-adjudicated completion §2/§3 — the goal's ``deadline_s`` slot now carries the resolved
        # patience ceiling (LLM override > reward-model default > legacy deadline_s);
        # it is the runner's backstop, not the usual stop (the reward-watcher is).
        patience_s = self._effective_patience_s(call)
        goal.deadline_s = patience_s
        if call.start_from_home:  # unset on older builds of the action: only written when asked
            goal.start_from_home = True
        # The grounded grasp/place declarations (no region: the runner strips one anyway and
        # only the producer measures). The runner stamps and attributes them at goal start.
        grounded = self._grounded_declarations
        self._grounded_declarations = None
        from unique_identifier_msgs.msg import (  # type: ignore[import-untyped,import-not-found,unused-ignore]  # reason: ROS IDL
            UUID,
        )

        action_goal_uuid = uuid4()
        ros_goal_uuid = UUID(uuid=list(action_goal_uuid.bytes))
        self._active_object_query_invocation_id = action_goal_uuid.hex
        targets = ""
        if grounded is not None and grounded[0] == generation:
            _, grasp, place = grounded
            if grasp is not None:
                goal.grasp_declaration_valid = True
                grasp.fill_idl(goal.grasp_declaration, query_factory=IDLObjectQuery)
                targets += f" grasp={grasp.target_id}"
            if place is not None:
                goal.place_declaration_valid = True
                place.fill_idl(goal.place_declaration)
                targets += f" place={place.target_id}"
        sent_at = time.monotonic()
        send_future = self._execute_rskill_client.send_goal_async(
            goal,
            feedback_callback=lambda fb: self._on_execute_rskill_feedback(call.rskill_id, fb),
            goal_uuid=ros_goal_uuid,
        )
        # Visible to the dispatch watchdog: .done() distinguishes "response
        # arrived but its callback is starved" from a genuinely dead server.
        self._dispatch_send_future = send_future
        send_future.add_done_callback(
            lambda fut: self._on_execute_rskill_goal_response(
                call,
                generation,
                sent_at,
                fut,
                traceparent,
            ),
        )
        self.get_logger().info(
            f"dispatch: execute_rskill rskill_id={call.rskill_id!r} prompt={goal.prompt!r} "
            f"patience_s={patience_s:.0f} (backstop; reward-watcher is the usual stop)"
            f"{targets}",
        )

    def _free_vram_peers_then_send(
        self,
        call: ExecuteRskillTool,
        peers: list[str],
        generation: int,
        traceparent: str | None,
    ) -> None:
        """Deactivate GPU peers, then send the goal once they have all released.

        Single-resident-skill VRAM eviction. Each peer's ``change_state`` is
        async; the goal is sent only after every in-flight deactivation has
        returned, so the freed VRAM is
        available before the runner loads the policy. Peers whose service isn't
        on the graph are skipped (best-effort — the dispatch still proceeds).
        The deactivated subset is recorded for reactivation on the skill result.
        """
        if self._deactivated_vram_peers:
            # Defensive: never clobber a peer set another dispatch deactivated
            # and has not yet reactivated (the busy gate should prevent this;
            # losing the record would leave perception peers off for good).
            self.get_logger().warning(
                f"vram: {len(self._deactivated_vram_peers)} peer(s) still deactivated "
                "from a prior dispatch — keeping them tracked",
            )
        else:
            self._deactivated_vram_peers = []
        futures: list[tuple[str, Any]] = []
        for peer in peers:
            future = self._change_state_async(peer, "deactivate")
            if future is None:
                self.get_logger().warning(
                    f"vram: peer {peer!r} change_state not on graph; "
                    f"dispatching execute_rskill {call.rskill_id!r} without freeing it",
                )
                continue
            self.get_logger().info(
                f"vram: deactivating GPU peer {peer!r} before execute_rskill {call.rskill_id!r}",
            )
            futures.append((peer, future))
        if not futures:
            self._send_execute_rskill_goal(call, generation, traceparent)
            return
        remaining = {"n": len(futures)}

        def _after_one(peer: str, fut: Any) -> None:
            try:
                ok = bool(fut.result().success)
            except Exception as exc:  # reason: a failed change_state must not strand dispatch
                ok = False
                self.get_logger().warning(f"vram: peer {peer!r} deactivate errored: {exc}")
            if generation != self._active_dispatch_generation:
                if ok:
                    reactivate = self._change_state_async(peer, "activate")
                    if reactivate is not None:
                        reactivate.add_done_callback(
                            lambda done, p=peer: self._on_reactivate_result(p, done)
                        )
                return
            if ok:
                self._deactivated_vram_peers.append(peer)
            else:
                self.get_logger().warning(
                    f"vram: peer {peer!r} did not deactivate cleanly; proceeding",
                )
            remaining["n"] -= 1
            if remaining["n"] == 0:
                self._send_execute_rskill_goal(call, generation, traceparent)

        for peer, future in futures:
            future.add_done_callback(lambda fut, p=peer: _after_one(p, fut))

    def _reactivate_vram_peers(self) -> None:
        """Reactivate the GPU peers deactivated for a now-finished skill.

        Idempotent: clears the tracked set, so repeated terminal callbacks
        reactivate at most once.
        """
        peers = self._deactivated_vram_peers
        self._deactivated_vram_peers = []
        for peer in peers:
            future = self._change_state_async(peer, "activate")
            if future is None:
                self.get_logger().warning(
                    f"vram: peer {peer!r} change_state gone; cannot reactivate",
                )
                continue
            self.get_logger().info(f"vram: reactivating GPU peer {peer!r} after execute_rskill")
            future.add_done_callback(lambda fut, p=peer: self._on_reactivate_result(p, fut))

    def _on_reactivate_result(self, peer: str, future: Any) -> None:
        """Log the reactivation ``change_state`` outcome (best-effort)."""
        try:
            ok = bool(future.result().success)
        except Exception as exc:  # reason: surface rclpy errors
            self.get_logger().warning(f"vram: peer {peer!r} reactivate errored: {exc}")
            return
        if not ok:
            self.get_logger().warning(f"vram: peer {peer!r} reactivate rejected by the node")

    def _change_state_async(self, node: str, transition: str) -> Any | None:
        """Call ``<node>/change_state`` for ``transition``; return the future.

        Returns ``None`` if the ``change_state`` service is not on the graph, or
        if SROS2 refuses this enclave a client for it (ADR-0130). Lifecycle clients
        are cached per peer node — a typical reasoner flips a
        handful of peers (HAL, perception, dispatcher), not a long tail, so a
        dict is cheaper than rebuilding the client on every call.
        """
        client = self._lifecycle_clients.get(node)
        if client is None:
            assert IDLChangeState is not None
            try:
                client = self.create_client(IDLChangeState, f"{node}/change_state")
            except Exception as exc:  # reason: rclpy raises RCLError; its type is private
                # Under SROS2 (ADR-0130) the reasoner's enclave may not cycle the kernel,
                # the HAL or the E-stop producers: the access-control plugin refuses the
                # client itself. Refuse the transition rather than crash the tick.
                self.get_logger().error(
                    f"dispatch: lifecycle_transition node={node!r} refused — cannot create "
                    f"{node}/change_state client ({exc}); SROS2 denies this enclave",
                )
                return None
            self._lifecycle_clients[node] = client
        if not client.service_is_ready() and not client.wait_for_service(
            timeout_sec=_LIFECYCLE_SERVER_PROBE_S,
        ):
            return None
        assert IDLTransition is not None
        transition_id = {
            "configure": IDLTransition.TRANSITION_CONFIGURE,
            "activate": IDLTransition.TRANSITION_ACTIVATE,
            "deactivate": IDLTransition.TRANSITION_DEACTIVATE,
            "cleanup": IDLTransition.TRANSITION_CLEANUP,
        }[transition]
        req = IDLChangeState.Request()
        req.transition.id = transition_id
        req.transition.label = transition
        return client.call_async(req)

    def _dispatch_lifecycle_transition(self, call: LifecycleTransitionTool) -> None:
        """Call ``<call.node>/change_state`` with the matching ``Transition.TRANSITION_*``.

        Refuses a target outside ``ToolPalette.node_ids`` (the deployment's
        lifecycle peers) — the decoder already rejects it, this re-checks at the
        sink so no client path can reach an unlisted node (e.g. the deadman).
        """
        if call.node not in self._palette.node_ids:
            self.get_logger().error(
                f"dispatch: lifecycle_transition node={call.node!r} refused — not a "
                f"lifecycle peer of this deployment (allowed: {sorted(self._palette.node_ids)!r})",
            )
            return
        future = self._change_state_async(call.node, call.transition)
        if future is None:
            self.get_logger().warning(
                f"dispatch: lifecycle_transition node={call.node!r} "
                f"transition={call.transition!r} — service "
                f"{call.node}/change_state not on graph; skipping",
            )
            return
        future.add_done_callback(
            lambda fut: self._on_lifecycle_response(call, fut),
        )
        self.get_logger().info(
            f"dispatch: lifecycle_transition node={call.node!r} transition={call.transition!r}",
        )

    # ── ExecuteSkill action callbacks ───────────────────────────────────────

    def _on_execute_rskill_feedback(self, rskill_id: str, feedback_msg: Any) -> None:
        """Forward action feedback to the operator log, throttled to ~1 Hz.

        Feedback is NOT rare in practice — a VLA goal streams one message per
        action chunk (600+ per goal observed live, 2026-07-20), and logging
        each at WARNING drowned the operator log. Keep the operator-visible
        warning but emit at most one per ``_FEEDBACK_LOG_PERIOD_S``
        (suppressed messages go to DEBUG so a trace-level investigation still
        has every chunk).
        """
        fb = feedback_msg.feedback
        active = self._active_rskill_goal
        # Match on the goal, not the skill id: a late message from the previous
        # goal of the same skill must not show its progress on the new attempt.
        if (
            active is not None
            and self._renderer.inflight_skill == rskill_id
            and bytes(feedback_msg.goal_id.uuid) == bytes(active[0].goal_id.uuid)
        ):
            chunks = f" chunk={fb.chunk_index}" + (
                f"/{fb.chunks_total}" if int(fb.chunks_total) > 0 else ""
            )
            self._renderer.set_inflight_feedback(
                f"state={fb.state} progress={fb.progress:.2f}{chunks}"
            )
        line = (
            f"execute_rskill feedback rskill_id={rskill_id!r} state={fb.state!r} "
            f"progress={fb.progress:.2f} chunk={fb.chunk_index}/{fb.chunks_total}"
        )
        now_s = time.monotonic()
        if now_s - self._last_feedback_warn_s >= _FEEDBACK_LOG_PERIOD_S:
            self._last_feedback_warn_s = now_s
            self.get_logger().warning(line)
        else:
            self.get_logger().debug(line)

    def _cancel_dispatch_watchdog(self, generation: int | None = None) -> None:
        """Disarm the dispatch-phase watchdog (goal response arrived / cleanup)."""
        if generation is not None and generation != self._active_dispatch_generation:
            return
        timer = self._dispatch_watchdog
        self._dispatch_watchdog = None
        self._dispatch_send_future = None
        if timer is not None:
            timer.cancel()
            self.destroy_timer(timer)

    def _on_dispatch_watchdog(
        self,
        call: ExecuteRskillTool,
        generation: int,
        traceparent: str | None,
    ) -> None:
        """Dispatch-phase watchdog expiry — release a wedged busy latch.

        Fires only when the send→goal-response window never closed: a VRAM
        peer's ``change_state`` future or ``send_goal_async``'s goal-response
        future that never resolves (server died AFTER the readiness probe —
        rclpy futures have no timeout of their own) would otherwise leave
        ``_rskill_inflight`` latched forever, wedging every future dispatch
        while the context tells the LLM not to dispatch. A completed-but-
        starved response future (issue #21) is NOT a wedge — its callback is
        already queued on this same executor and runs next.
        """
        if generation != self._active_dispatch_generation:
            return
        send_future = self._dispatch_send_future
        self._cancel_dispatch_watchdog(generation)
        if not self._rskill_inflight or self._active_rskill_goal is not None:
            return  # dispatch resolved normally; stale timer
        if send_future is not None and send_future.done():
            # Response arrived; the goal-response callback is queued behind
            # this one on the executor — let it handle accept/reject.
            return
        phase = "goal response" if send_future is not None else "VRAM peer eviction"
        detail = (
            f"dispatch watchdog: no {phase} for execute_rskill {call.rskill_id!r} "
            "within the ceiling — the runner or a VRAM peer likely died after "
            "the readiness probe. Releasing the busy latch."
        )
        self.get_logger().error(detail)
        dispatch_task_id = self._active_dispatch_task_id
        dispatch_mission_generation = self._active_dispatch_mission_generation
        self._active_dispatch_generation = None
        self._rskill_inflight = False
        self._active_dispatch_identity = None
        self._active_dispatch_task_id = None
        self._active_dispatch_mission_generation = None
        self._active_object_query_invocation_id = None
        self._renderer.set_inflight_skill(None)
        self._reactivate_vram_peers()
        self._set_reward_task("")
        self._publish_skill_failure(
            kind=_KIND_CONTROLLER,
            rskill_id=call.rskill_id,
            evidence=ControllerEvidence(
                controller_name=call.rskill_id,
                state="dispatch_timeout",
                detail=detail,
            ),
            traceparent=traceparent,
        )
        cancel_reason = self._rskill_cancel_reason
        self._rskill_cancel_reason = None
        self._finish_object_query_cancel(
            cancel_reason, dispatch_task_id, dispatch_mission_generation, traceparent
        )

    def _on_execute_rskill_goal_response(
        self,
        call: ExecuteRskillTool,
        generation: int,
        sent_at: float,
        future: Any,
        traceparent: str | None,
    ) -> None:
        """Goal-response done callback.

        On rejection emits a ``KIND_CONTROLLER`` FailureTrigger; on
        acceptance attaches a result-future callback and arms the
        deadline timer (if ``call.deadline_s > 0``).
        """
        if generation != self._active_dispatch_generation:
            try:
                stale_handle = future.result()
            except Exception:
                return
            if stale_handle.accepted:
                stale_handle.cancel_goal_async()
            return
        # The dispatch window is over regardless of outcome below.
        self._cancel_dispatch_watchdog(generation)
        try:
            goal_handle = future.result()
        except Exception as exc:  # reason: surface any rclpy error path
            self.get_logger().error(
                f"execute_rskill send_goal failed rskill_id={call.rskill_id!r}: "
                f"{type(exc).__name__}: {exc}",
            )
            self._settle_dispatch_step("failed")
            self._publish_skill_failure(
                kind=_KIND_CONTROLLER,
                rskill_id=call.rskill_id,
                evidence=ControllerEvidence(
                    controller_name=call.rskill_id,
                    state="error",
                    detail=f"{type(exc).__name__}: {exc}",
                ),
                traceparent=traceparent,
            )
            self._release_execute_dispatch_after_response()
            return
        if not goal_handle.accepted:
            self.get_logger().warning(
                f"execute_rskill goal rejected rskill_id={call.rskill_id!r}",
            )
            self._settle_dispatch_step("failed")
            self._publish_skill_failure(
                kind=_KIND_CONTROLLER,
                rskill_id=call.rskill_id,
                evidence=ControllerEvidence(
                    controller_name=call.rskill_id,
                    state="rejected",
                    detail="action server rejected goal",
                ),
                traceparent=traceparent,
            )
            self._release_execute_dispatch_after_response()
            return
        goal_id = bytes(goal_handle.goal_id.uuid)
        # The runner will load (or already holds) this policy; remember it so
        # the live free-VRAM probe never falsely refuses re-dispatching the
        # skill whose own residency is why free VRAM is low.
        if not self.get_parameter("runner_releases_rskill").value:
            self._resident_vla_id = call.rskill_id
            self._resident_by_dispatch = True
        # VLM-adjudicated completion §2 — remember the in-flight goal so a reward-watcher wake can
        # cancel it. Cleared on the terminal result. The busy gate in
        # _dispatch_execute_rskill prevents a second dispatch overwriting it.
        self._active_rskill_goal = (goal_handle, call, traceparent)
        if not self._object_query_recovery_pending:
            self._rskill_cancel_reason = None
        # Surface "a skill is running" to the LLM's context (the in_flight
        # line in ## EXECUTION) and keep the heartbeat live for mid-run
        # reward polling (ReasonerCore's heartbeat-idle gate reads it).
        self._renderer.set_inflight_skill(
            call.rskill_id, stamp_ns=self.get_clock().now().nanoseconds, state="running"
        )
        # VLM-adjudicated completion §2/§3 — arm the reasoner-side backstop at the resolved patience
        # (matches the goal's deadline_s sent to the runner). 0 → the runner owns
        # the ceiling (manifest latency budget); no reasoner-side timer.
        patience_s = self._effective_patience_s(call)
        if patience_s > 0:
            self._pending_skill_deadlines[goal_id] = self.create_timer(
                patience_s,
                lambda: self._on_execute_rskill_deadline(
                    call=call,
                    generation=generation,
                    sent_at=sent_at,
                    goal_handle=goal_handle,
                    traceparent=traceparent,
                ),
            )
        result_future = goal_handle.get_result_async()
        result_future.add_done_callback(
            lambda fut: self._on_execute_rskill_result(
                call,
                generation,
                goal_id,
                fut,
                traceparent,
            ),
        )
        if (
            self._object_query_recovery_pending
            # A stop came between the send and this accept: the runner may have accepted
            # after its release, so it would run a goal decided before the stop.
            or self._renderer.operator_hold.generation != self._active_dispatch_hold
        ):
            self._cancel_accepted_goal(goal_handle)

    def _release_execute_dispatch_after_response(self) -> None:
        """Release a rejected/failed dispatch and finish any pending query recovery."""
        task_id = self._active_dispatch_task_id
        mission_generation = self._active_dispatch_mission_generation
        self._active_dispatch_generation = None
        self._rskill_inflight = False
        self._active_dispatch_identity = None
        self._active_dispatch_task_id = None
        self._active_dispatch_mission_generation = None
        self._active_object_query_invocation_id = None
        self._renderer.set_inflight_skill(None)
        self._reactivate_vram_peers()
        cancel_reason = self._rskill_cancel_reason
        self._rskill_cancel_reason = None
        self._finish_object_query_cancel(cancel_reason, task_id, mission_generation)

    def _cancel_accepted_goal(self, goal_handle: Any) -> None:
        """Cancel a goal accepted after its object-query failure, or a stop, arrived."""
        try:
            goal_handle.cancel_goal_async()
        except Exception as exc:  # reason: query refusal still blocks dispatch if cancel fails
            self.get_logger().error(
                f"cancel_goal_async failed after accept: {type(exc).__name__}: {exc}",
            )

    def _on_execute_rskill_result(
        self,
        call: ExecuteRskillTool,
        generation: int,
        goal_id: bytes,
        future: Any,
        traceparent: str | None,
    ) -> None:
        """Result done callback: handle the result, then make sure the model hears of it.

        A terminal result is an event (issue #620). When handling it neither
        forced a tick (failure, verdict, next step) nor started a reward verify
        (whose verdict ticks), force one here — otherwise the outcome waited up to
        a whole heartbeat period for the model to see it.
        """
        if generation != self._active_dispatch_generation:
            return
        ticks, verifies = self._tick_requests, self._verify_queries
        self._handle_execute_rskill_result(call, goal_id, future, traceparent)
        if (ticks, verifies) == (self._tick_requests, self._verify_queries):
            self._on_tick(force=True, tier="C", trigger="skill_result")

    def _handle_execute_rskill_result(  # noqa: PLR0915  # reason: linear terminal-result handling (VRAM, deadline, step row, object query, outcome kinds); splitting scatters the early returns
        self,
        call: ExecuteRskillTool,
        goal_id: bytes,
        future: Any,
        traceparent: str | None,
    ) -> None:
        """Cancels the deadline timer, records the outcome, emits on abort."""
        # Single-resident-skill VRAM eviction — the skill is terminal (success/abort/cancel/error),
        # so the policy's VRAM is released; restore the GPU peers (detector) we froze for it. Runs
        # before any early return below so it always fires.
        self._reactivate_vram_peers()
        # 2026-06-29 — close the reward-scoring window: no VLA is acting now.
        self._set_reward_task("")
        # VLM-adjudicated completion §2 — the goal is terminal: drop the in-flight handle and read
        # (then clear) the cancel reason so a reward-driven cancel verifies below
        # while an operator/estop cancel stays a no-op.
        self._active_dispatch_generation = None
        self._active_rskill_goal = None
        self._rskill_inflight = False
        self._active_dispatch_identity = None
        self._active_object_query_invocation_id = None
        dispatch_task_id = self._active_dispatch_task_id
        dispatch_mission_generation = self._active_dispatch_mission_generation
        dispatch_completes_task = self._active_dispatch_completes_task
        self._active_dispatch_completes_task = None
        self._active_dispatch_task_id = None
        self._active_dispatch_mission_generation = None
        self._renderer.set_inflight_skill(None)
        cancel_reason = self._rskill_cancel_reason
        self._rskill_cancel_reason = None
        timer = self._pending_skill_deadlines.pop(goal_id, None)
        if timer is not None:
            timer.cancel()
        try:
            wrapped = future.result()
        except Exception as exc:  # reason: surface any rclpy error path
            self.get_logger().error(
                f"execute_rskill result fetch failed rskill_id={call.rskill_id!r}: "
                f"{type(exc).__name__}: {exc}",
            )
            self._settle_dispatch_step("failed", task_id=dispatch_task_id)
            self._publish_skill_failure(
                kind=_KIND_CONTROLLER,
                rskill_id=call.rskill_id,
                evidence=ControllerEvidence(
                    controller_name=call.rskill_id,
                    state="error",
                    detail=f"{type(exc).__name__}: {exc}",
                ),
                traceparent=traceparent,
            )
            self._finish_object_query_cancel(
                cancel_reason, dispatch_task_id, dispatch_mission_generation, traceparent
            )
            return
        # action_msgs/GoalStatus: STATUS_SUCCEEDED=4, STATUS_ABORTED=6,
        # STATUS_CANCELED=5. We treat aborted/canceled as controller
        # failures; succeeded passes through silently.
        result = wrapped.result
        status = int(wrapped.status)
        now_ns = self.get_clock().now().nanoseconds
        # The Mission card's row for this dispatch. The ladder may still turn an
        # ``ok`` into ``failed`` (a reward gate scoring it not done, via _count_failure).
        self._settle_dispatch_step(
            _STEP_OUTCOME_BY_STATUS.get(status, "cancelled"), task_id=dispatch_task_id
        )
        if not (status == 4 and result.success):
            # Before any routing below returns early (an object-query cancel racing a
            # load OOM): a skill that cannot run here must not be offered again.
            self._retire_if_unavailable(call.rskill_id, result)
        if self._handle_object_query_result(
            call,
            result,
            status,
            cancel_reason,
            now_ns,
            dispatch_task_id=dispatch_task_id,
            dispatch_mission_generation=dispatch_mission_generation,
            traceparent=traceparent,
        ):
            return
        if status == 4 and result.success:
            self.get_logger().info(
                f"execute_rskill succeeded rskill_id={call.rskill_id!r} "
                f"trace_id={result.trace_id!r}",
            )
            # Reasoner playbooks §2.2 — surface SUCCESS to the LLM (Inner Monologue). The
            # failure path already reaches the FAILURES buffer; success used to
            # pass through silently, leaving the reasoner blind to "it worked".
            # ``outcome_summary`` says what it did (a wrapped action's status, result
            # and goal); "" from a skill without one or an older runner.
            self._renderer.append_execution(
                ExecutionEventRecord(
                    rskill_id=call.rskill_id,
                    outcome="ok",
                    summary=" ".join(
                        part
                        for part in (
                            # Bounded here too: any ExecuteRskill producer may fill it.
                            str(getattr(result, "outcome_summary", "") or "")[:480],
                            # Issue #635: what decided the task succeeded (or that it
                            # did not, when a completion check ended a run its declared
                            # success condition refutes).
                            task_outcome_text(str(getattr(result, "task_outcome_json", "") or "")),
                            f"trace={result.trace_id[:8] if result.trace_id else '-'}",
                        )
                        if part
                    ),
                    reflection=None,
                    stamp_ns=now_ns,
                )
            )
            # Reward-gated task verification §2 — runner "success" for a VLA means "ran to its
            # deadline without a controller fault", NOT "task accomplished". Verify the active
            # mission task against the reward signal before advancing.
            self._maybe_verify_active_mission_task(
                call,
                traceparent=traceparent,
                succeeded=True,
                dispatch_task_id=dispatch_task_id,
                dispatch_mission_generation=dispatch_mission_generation,
                dispatch_completes_task=dispatch_completes_task,
                judged_success=task_outcome_judged_success(
                    str(getattr(result, "task_outcome_json", "") or "")
                ),
            )
            return
        # VLM-adjudicated completion §2 — a reasoner-driven cancel (status 5, reason "reward" from
        # the reward-watcher wake, or "patience" from the patience-ceiling
        # timer) is an intentional end-of-attempt, not a controller fault: the
        # policy DID run, so the attempt must be verified — the three-tier /
        # VLM gate completes or advances the ladder — and the KIND_CONTROLLER
        # failure path is skipped (no fault to report; the patience path
        # already emitted its KIND_TIMEOUT). Only an operator/e-stop cancel
        # (reason None) is not an attempt.
        if status == 5 and cancel_reason in ("reward", "patience"):
            self.get_logger().info(
                f"execute_rskill {cancel_reason}-cancelled rskill_id={call.rskill_id!r} "
                "— verifying",
            )
            self._note_reasoner_stop(
                call,
                cancel_reason,
                now_ns,
                task_outcome_text(str(getattr(result, "task_outcome_json", "") or "")),
            )
            self._maybe_verify_active_mission_task(
                call,
                traceparent=traceparent,
                dispatch_task_id=dispatch_task_id,
                dispatch_mission_generation=dispatch_mission_generation,
            )
            return
        # Typed classification for the replanning ladder — the uint8
        # ``failure_kind`` the runner stamped from the caught exception type,
        # with the prose only as a deprecated fallback for a pre-`failure_kind`
        # producer (see ``_rskill_failure_kind``).
        failure_kind = _rskill_failure_kind(result)
        self.get_logger().warning(
            f"execute_rskill failed rskill_id={call.rskill_id!r} status={status} "
            f"failure_kind={failure_kind} reason={result.failure_reason!r}",
        )
        outcome_state = "aborted" if status == 6 else "canceled" if status == 5 else "failed"
        detail = result.failure_reason or f"GoalStatus={status}"
        # Issue #635: a run judged by a success condition says how the task ended too
        # (a deadline miss with the object placed reads differently from one without).
        outcome_text = task_outcome_text(str(getattr(result, "task_outcome_json", "") or ""))
        # Reasoner playbooks §2.2/§2.3 — execution feedback + a Reflexion strategy hint so
        # the next tick advances the ladder instead of blindly retrying.
        self._renderer.append_execution(
            ExecutionEventRecord(
                rskill_id=call.rskill_id,
                outcome="failed",
                summary=f"{detail} {outcome_text}".rstrip(),
                reflection=reflect_on_failure(
                    outcome_state,
                    detail,
                    timed_out=failure_kind
                    in {_failure_kind_value(n) for n in _TIMED_OUT_FAILURE_KIND_NAMES},
                    failure_kind=_failure_kind_name(failure_kind),
                    evidence_json=str(getattr(result, "evidence_json", "") or ""),
                ),
                stamp_ns=now_ns,
                evidence_json=str(getattr(result, "evidence_json", "") or ""),
            )
        )
        self._publish_skill_failure(
            kind=_KIND_CONTROLLER,
            rskill_id=call.rskill_id,
            evidence=ControllerEvidence(
                controller_name=call.rskill_id,
                state=outcome_state,
                detail=detail,
            ),
            traceparent=traceparent,
            trace_id=result.trace_id or None,
        )
        # Reward-gated task verification §2 — an aborted (terminal) episode still ran the policy, so
        # it is a real attempt at the active task; verify so a repeatedly-aborting task is bounded
        # by the attempt cap (abandon → hand off) rather than looping forever. Canceled (status 5)
        # is operator-driven, not an attempt.
        if status == 6:
            self._maybe_verify_active_mission_task(
                call,
                traceparent=traceparent,
                dispatch_task_id=dispatch_task_id,
                dispatch_mission_generation=dispatch_mission_generation,
                judged=task_outcome_judged(str(getattr(result, "task_outcome_json", "") or "")),
                budget_ended=failure_kind == _failure_kind_value("FAILURE_DEADLINE_MISSED"),
            )

    def _on_execute_rskill_deadline(
        self,
        *,
        call: ExecuteRskillTool,
        generation: int,
        sent_at: float,
        goal_handle: Any,
        traceparent: str | None,
    ) -> None:
        """Patience-ceiling backstop (§2): cancel goal + emit ``KIND_TIMEOUT``.

        Fires only when the reward-watcher did not stop the attempt first — the
        resolved patience ceiling elapsed. ``deadline_s`` in the log/evidence is
        that resolved patience (LLM override > reward default > legacy).
        """
        if generation != self._active_dispatch_generation:
            return
        goal_id = bytes(goal_handle.goal_id.uuid)
        timer = self._pending_skill_deadlines.pop(goal_id, None)
        if timer is not None:
            timer.cancel()
        elapsed = time.monotonic() - sent_at
        patience_s = self._effective_patience_s(call)
        self.get_logger().warning(
            f"execute_rskill patience ceiling patience_s={patience_s:.0f} "
            f"elapsed_s={elapsed:.3f} — emitting KIND_TIMEOUT FailureTrigger and cancelling goal",
        )
        # A patience-expired attempt is a REAL attempt: latch the cancel
        # reason so the canceled result runs the reward verify gate exactly
        # like a reward-watcher stop, instead of being misread as an
        # operator cancel and skipping verification.
        self._rskill_cancel_reason = "patience"
        try:
            goal_handle.cancel_goal_async()
        except Exception as exc:  # reason: cancel is best-effort
            self.get_logger().error(
                f"execute_rskill cancel_goal_async failed: {type(exc).__name__}: {exc}",
            )
        self._publish_skill_failure(
            kind=_KIND_TIMEOUT,
            rskill_id=call.rskill_id,
            evidence=TimeoutEvidence(
                operation=f"skill.{call.rskill_id}",
                deadline_s=patience_s,
                elapsed_s=elapsed,
            ),
            traceparent=traceparent,
            # The cancel result records why the attempt stopped and forces the
            # tick; ticking now would show the model nothing new.
            tick=False,
        )

    def _retire_if_unavailable(self, rskill_id: str, result: Any) -> None:
        """Retire ``rskill_id`` after a permanent failure (``_permanent_failure_reason``)."""
        why = _permanent_failure_reason(
            _rskill_failure_kind(result), str(getattr(result, "evidence_json", "") or "")
        )
        if why is None:
            return
        # Recorded even when a re-seed already dropped the skill mid-goal: the next
        # re-seed would otherwise bring it back.
        self._retired_rskills[rskill_id] = why
        self.set_palette(self._palette)
        self._emit_admitted_robot_manifest()
        self.get_logger().warning(
            f"execute_rskill retiring rskill_id={rskill_id!r} ({why}) until the operator "
            f"re-admits it ({READMIT_RSKILLS_SERVICE}); failure_reason={result.failure_reason!r}",
        )

    def _on_readmit_rskills(
        self,
        request: Any,  # reason: std_srvs/Trigger request, the generated IDL is untyped
        response: Any,  # reason: std_srvs/Trigger response, the generated IDL is untyped
    ) -> Any:  # reason: returns the untyped response
        """``/openral/readmit_rskills``: lift every retirement and re-seed the palette.

        The retirements are lifted only when the re-seed really rebuilt the palette; when
        it could not (no seed source, or it failed) they stay and the reply says so. A
        re-admitted skill that a runtime filter now drops (its server down, say) is named
        as not in the palette.
        """
        del request
        retired = dict(self._retired_rskills)
        builds = self._palette_builds
        self._retired_rskills.clear()
        self._on_skill_registry_changed(None)  # the same re-seed a registry change runs
        if retired and self._palette_builds == builds:
            self._retired_rskills.update(retired)
            response.success = False
            response.message = (
                "the palette could not be rebuilt (see the reasoner log); still retired: "
                + ", ".join(sorted(retired))
            )
            self.get_logger().error(f"rSkill palette: {response.message}")
            return response
        back = sorted(i for i in retired if i in self._palette.execute_rskill_ids)
        dropped = sorted(i for i in retired if i not in self._palette.execute_rskill_ids)
        response.success = True
        response.message = "re-admitted: " + (
            ", ".join(back) or ("(none)" if retired else "(none retired)")
        )
        if dropped:
            response.message += "; not in the palette now (see the reasoner log): " + ", ".join(
                dropped
            )
        # The re-seed above already set the palette (## RSKILLS) and, on the search-path
        # seed, re-emitted the dashboard manifest (the registry path keeps none).
        self.get_logger().info(f"rSkill palette: {response.message}")
        if retired:  # wakes the reasoner: the skills are back among its tools
            self._note_outcome("readmit_rskills", f"operator {response.message}", ok=True)
            # An event tick, like an operator prompt: a seq bump alone does not end the
            # model's `wait until=operator` (seen live after it handed off with every
            # skill retired).
            self._tick_after_handler(tier="D", trigger="readmit_rskills")
        return response

    def _emit_admitted_robot_manifest(self) -> None:
        """Re-emit the dashboard manifest from the last seed, minus the retired rSkills."""
        if self._manifest_inputs is None:
            return
        description, admitted = self._manifest_inputs
        self._emit_robot_manifest(
            description, [m for m in admitted if m.name not in self._retired_rskills]
        )

    def _handle_object_query_result(
        self,
        call: ExecuteRskillTool,
        result: Any,
        status: int,
        cancel_reason: str | None,
        now_ns: int,
        *,
        dispatch_task_id: str | None,
        dispatch_mission_generation: int | None,
        traceparent: str | None = None,
    ) -> bool:
        """Record typed object-query termination and apply the persisted failure cap."""
        not_found_kind = _failure_kind_value("FAILURE_OBJECT_NOT_FOUND")
        query_cancel = cancel_reason in (
            "object_query_recovery",
            "object_query_blocked",
            "object_not_found",
            "object_query_old_task",
        )
        if status == 4 and result.success:
            # The goal finished before the cancel landed: a success, not a failed dispatch,
            # so a block that predicted its failure is re-checked. The success path ticks.
            if query_cancel:
                self._object_query_recovery_pending = False
                self._reconcile_object_query_block(tick=False)
            return False
        is_query_failure = query_cancel or (
            not_found_kind != 0 and _rskill_failure_kind(result) == not_found_kind
        )
        if not is_query_failure:
            return False
        self._renderer.append_execution(
            ExecutionEventRecord(
                rskill_id=call.rskill_id,
                outcome="failed",
                summary=result.failure_reason or f"GoalStatus={status}",
                reflection=(
                    "The object query failed, so the manipulation attempt was canceled. "
                    "Reobserve and revalidate geometry before any retry."
                ),
                stamp_ns=now_ns,
            )
        )
        if cancel_reason == "object_query_old_task":
            self._object_query_recovery_pending = False
            return True
        mission = self._renderer.mission
        active = mission.active() if mission is not None else None
        if (
            active is None
            or dispatch_task_id is None
            or not object_query_task_is_current(
                dispatch_task_id=dispatch_task_id,
                dispatch_mission_generation=dispatch_mission_generation,
                current_task_id=active.task_id if active is not None else None,
                current_mission_generation=self._mission_generation,
            )
        ):
            self._object_query_recovery_pending = False
            return True
        if cancel_reason in ("object_query_recovery", "object_query_blocked"):
            self._count_failure(active)  # the goal failed; it never reaches the reward gate
            self._finish_object_query_cancel(
                cancel_reason, dispatch_task_id, dispatch_mission_generation, traceparent
            )
            return True
        # A runner may report the typed result before the tracker escalation arrives.
        blocked = (
            active.failures + 1 + self._pending_success_verdicts_for(active) >= DEFAULT_MAX_ATTEMPTS
        )
        if blocked:
            self._object_query_blocked_task_id = active.task_id
        self._count_failure(active)  # one write: the failure and any block
        if blocked and mission is not None:
            self._abandon_object_query_blocked(mission, active, traceparent=traceparent)
        else:
            self._on_tick(
                force=True, tier=_FAILURE_TIER_FOR_SOURCE["world_state"], trigger="object_query"
            )
        return True

    # ── Lifecycle service callback ──────────────────────────────────────────

    def _on_lifecycle_response(
        self,
        call: LifecycleTransitionTool,
        future: Any,
    ) -> None:
        """Log the ``ChangeState`` result.

        Failure is logged but not re-published as a FailureTrigger —
        lifecycle clients are operator-driven and the failure surface
        lives in the target node's own logs.
        """
        try:
            resp = future.result()
        except Exception as exc:  # reason: surface rclpy errors
            self.get_logger().error(
                f"lifecycle_transition node={call.node!r} transition={call.transition!r} "
                f"call failed: {type(exc).__name__}: {exc}",
            )
            self._note_outcome(
                "lifecycle_transition",
                f"{call.transition} {call.node}: call failed ({type(exc).__name__})",
                ok=False,
            )
            return
        if resp.success:
            self.get_logger().info(
                f"lifecycle_transition node={call.node!r} transition={call.transition!r} ok",
            )
        else:
            self.get_logger().warning(
                f"lifecycle_transition node={call.node!r} transition={call.transition!r} "
                "rejected by the target node",
            )
        self._note_outcome(
            "lifecycle_transition",
            f"{call.transition} {call.node}: "
            + ("done" if resp.success else "rejected by the node (wrong state for it?)"),
            ok=bool(resp.success),
        )

    def _note_reasoner_stop(
        self, call: ExecuteRskillTool, cancel_reason: str, now_ns: int, outcome_text: str = ""
    ) -> None:
        """Record that the reasoner itself ended an attempt (reward wake or patience).

        The model must see that the attempt ended and why, and how the runner judged
        the task when it did (``outcome_text``, issue #635); the reward verdict (if
        any) follows as its own line.
        """
        why = (
            "the reward monitor judged the attempt over"
            if cancel_reason == "reward"
            else f"its patience ceiling ({self._effective_patience_s(call):.0f}s) elapsed"
        )
        self._renderer.append_execution(
            ExecutionEventRecord(
                rskill_id=call.rskill_id,
                outcome="stopped",
                summary=f"stopped by the reasoner: {why} {outcome_text}".rstrip(),
                reflection=None,
                stamp_ns=now_ns,
            )
        )

    def _handoff_to_operator(self, text: str) -> None:
        """Tell the operator something needs them, without waking this node.

        Published on ``/openral/prompt`` with this node's frame_id (dropped by
        ``_on_prompt``'s self-emit filter, like ``EmitPromptTool``) and kept in
        context as what was said.
        """
        self.get_logger().error(f"reasoner hand-off: {text}")
        if self._tell_operator(text, handoff=True):
            self._renderer.awaiting_operator = text

    def _tell_operator(self, text: str, *, handoff: bool = False) -> bool:
        """Say ``text`` on ``/openral/prompt``, expecting no reply; ``False``: no publisher."""
        if self._prompt_pub is None or IDLPromptStamped is None:
            return False
        msg = IDLPromptStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = self.get_name()
        msg.text = text
        msg.metadata_json = json.dumps({"source": "openral_reasoner", "handoff": handoff})
        self._prompt_pub.publish(msg)
        self._note_outcome("emit_prompt", f"said to the operator: {text}", ok=True, wake=False)
        return True

    def _task_key(self) -> tuple[int, str | None]:
        """``(mission generation, active task id)``: what a plan was made for."""
        mission = self._renderer.mission
        active = mission.active() if mission is not None else None
        return (self._mission_generation, active.task_id if active is not None else None)

    def _discard_stale_plan(self, call: Any, task_key: tuple[int, str | None]) -> None:
        """Drop a plan whose mission task ended while its LLM call was in flight."""
        _generation, task_id = task_key
        self.get_logger().warning(
            f"tick: discarding {call.tool} planned for task {task_id!r} "
            f"(mission generation {task_key[0]}), which ended while the call was in flight",
        )
        self._note_outcome(
            call.tool,
            f"not sent: planned for task {task_id or '-'}, which ended before the decision arrived",
            ok=False,
            reflection="decide again for the task now active.",
        )

    def _now_ns(self) -> int:
        """Graph-clock now in ns — the time base of every renderer record's ``stamp_ns``."""
        return int(self.get_clock().now().nanoseconds)

    def _note_outcome(
        self,
        tool: str,
        summary: str,
        *,
        ok: bool,
        reflection: str | None = None,
        wake: bool = True,
    ) -> None:
        """Put the outcome of a non-skill tool call in ``## EXECUTION``.

        For calls whose result used to reach only the log (lifecycle transitions,
        refused or unanswerable queries, …): without it the model re-issues a call
        it cannot see failed, or never learns one worked.
        """
        self._renderer.append_execution(
            ExecutionEventRecord(
                rskill_id=f"({tool})",
                outcome="ok" if ok else "failed",
                summary=summary,
                reflection=reflection,
                stamp_ns=self._now_ns(),
            ),
            wake=wake,
        )

    # ── FailureTrigger emit helper ──────────────────────────────────────────

    def _publish_skill_failure(
        self,
        *,
        kind: int,
        rskill_id: str,
        evidence: Any,
        traceparent: str | None,
        trace_id: str | None = None,
        tick: bool = True,
    ) -> None:
        """Publish a ``FailureTrigger`` on ``/openral/failure/rskill``.

        ``tick=False`` publishes without waking the reasoner, for a caller whose
        own follow-up carries the news (the patience deadline: its cancel result
        records why the attempt stopped and forces that tick).

        ``trace_id`` (when supplied — e.g. propagated by the action
        server's result) takes precedence; otherwise the reasoner's
        active ``traceparent`` is used so a downstream replanner / F7
        correlator can join the failure event to the producing tick.
        """
        if self._failure_pub is None:
            return
        msg = IDLFailureTrigger()
        msg.header.stamp = self.get_clock().now().to_msg()
        # The node's own name: ``_on_failure`` drops its own echo by it.
        msg.header.frame_id = self.get_name()
        msg.kind = int(kind)
        msg.severity = _SEVERITY_FAIL
        msg.evidence_json = evidence.model_dump_json()
        msg.rskill_id = rskill_id
        msg.trace_id = trace_id or traceparent or ""
        self._failure_pub.publish(msg)
        # A goal that never ran (refused before dispatch, rejected, lost) has no result to
        # carry a hint: give the LLM the execution line and hint here, picked from the state.
        if isinstance(evidence, ControllerEvidence) and evidence.state in _DISPATCH_FAILURE_STATES:
            self._renderer.append_execution(
                ExecutionEventRecord(
                    rskill_id=rskill_id,
                    outcome="failed",
                    summary=f"not run: {evidence.state}",
                    reflection=reflect_on_failure(
                        "failed",
                        evidence.detail,
                        timed_out=False,
                        evidence_json=msg.evidence_json,
                    ),
                    stamp_ns=self.get_clock().now().nanoseconds,
                    evidence_json=msg.evidence_json,
                )
            )
        # Mirror the failure onto the OTLP span path so the dashboard tallies it
        # on the "skill failures" counter + surfaces the state.
        # The ROS FailureTrigger bus is invisible to the dashboard (it ingests
        # OTLP, not ROS topics); this event is the only thing that reaches it.
        self._emit_skill_failure_event(kind=kind, rskill_id=rskill_id, evidence=evidence)
        # The tick its echo on /openral/failure/rskill used to force (now dropped
        # in ``_on_failure``) — after the calling handler returns, like the echo
        # did, so the context includes everything that handler records (the
        # failure counted, the task abandoned, the dispatch released).
        if tick:
            self._tick_after_handler(tier="B", trigger="skill_failure")

    def _tick_after_handler(self, *, tier: str, trigger: str) -> None:
        """Force a tick once the current executor callback has returned.

        Counted as a tick request now, so ``_on_execute_rskill_result`` does not
        add a second one for the same result.
        """
        self._tick_requests += 1
        self._post_to_executor(lambda: self._on_tick(force=True, tier=tier, trigger=trigger))

    def _emit_skill_failure_event(self, *, kind: int, rskill_id: str, evidence: Any) -> None:
        """Stamp an ``EVENT_SKILL_FAILURE`` span event for the live dashboard.

        Adds the event to the active ``reasoner.tick`` span when one is recording
        (the synchronous dispatch-gate paths — vram_insufficient, server
        unavailable); otherwise opens a transient ``reasoner.skill_failure`` span
        so the async action-callback paths (abort / timeout) are tallied too. The
        concrete state (``evidence.state`` when present, else a kind-derived name)
        rides on ``SKILL_FAILURE_STATE`` so the operator sees *why* a skill failed.
        """
        from openral_observability import semconv
        from opentelemetry import trace

        state = getattr(evidence, "state", None)
        if not state:
            state = _SKILL_FAILURE_KIND_NAMES.get(int(kind), "failed")
            # KIND_TIMEOUT carries TimeoutEvidence (no ``state`` field) — fold the
            # elapsed patience ceiling into the reason so the dashboard shows WHY
            # the skill was cut, not just the bare "timeout".
            deadline_s = getattr(evidence, "deadline_s", None)
            if deadline_s is not None:
                state = f"{state} after {float(deadline_s):.0f}s patience ceiling"
        attrs: dict[str, str] = {
            semconv.SKILL_FAILURE_STATE: str(state),
            semconv.REASONER_RSKILL_ID: rskill_id,
        }
        span = trace.get_current_span()
        if span.is_recording():
            span.add_event(semconv.EVENT_SKILL_FAILURE, attributes=attrs)
            return
        tracer = trace.get_tracer("openral.reasoner")
        with tracer.start_as_current_span("reasoner.skill_failure") as transient:
            transient.add_event(semconv.EVENT_SKILL_FAILURE, attributes=attrs)

    # ── public helpers for tests ────────────────────────────────────────────

    @property
    def renderer(self) -> ContextRenderer:
        """Direct read access for tests asserting buffer state."""
        return self._renderer

    @property
    def dispatched_calls(self) -> tuple[Any, ...]:
        """Snapshot of tool calls the reasoner has dispatched (in order)."""
        return tuple(self._dispatched_calls)

    def set_palette(self, palette: ToolPalette) -> None:
        """Replace the active palette, minus the retired rSkills; refresh ``## RSKILLS``."""
        self._palette = _palette_without(palette, self._retired_rskills)
        self._palette_builds += 1
        block = render_rskills_block(
            self._declared_actuating, self._palette.execute_rskill_ids, self._retired_rskills
        )
        if block != self._rskills_block_logged:  # what the operator and the LLM see, on change
            self._rskills_block_logged = block
            if block is not None:
                self.get_logger().info("## RSKILLS: " + block.replace("\n", " | "))
        self._renderer.set_rskills_block(block)


def _take_waiting(sub: Any) -> list[tuple[Any, Any]]:
    """Take what waits in a subscription's queue, as ``(message, info)``, without an executor."""
    taken = []
    with sub.handle:
        while (one := sub.handle.take_message(sub.msg_type, sub.raw)) is not None:
            taken.append(one)
    return taken


def main(args: list[str] | None = None) -> int:
    """Entry point for ``ros2 run openral_reasoner_ros reasoner_node``."""
    from openral_core.unread_output import never_block_on_output
    from openral_observability import configure_observability

    never_block_on_output()  # a log line that nobody reads must not hold up a stop or a cancel
    # Idempotent + no-op when OTEL_EXPORTER_OTLP_ENDPOINT is unset.
    # The launch passes the dashboard endpoint via additional_env so
    # `reasoner.tick` spans + metrics land on the live UI.
    configure_observability(service_name="openral.reasoner")

    # Not rclpy's handlers: they end the ROS context at once, and a stop that has arrived but
    # was not handled yet would be lost (``note_clean_end``).
    rclpy.init(args=args, signal_handler_options=SignalHandlerOptions.NO)
    asked_at: float | None = None

    def _ask(_signum: int, _frame: object) -> None:
        nonlocal asked_at
        if asked_at is None:
            asked_at = time.monotonic()
        elif time.monotonic() - asked_at > _HUNG_S:
            raise KeyboardInterrupt  # still here: a callback hangs

    try:
        node = ReasonerNode()
        for signum in (signal.SIGINT, signal.SIGTERM):
            signal.signal(signum, _ask)
        try:
            executor = SingleThreadedExecutor()
            executor.add_node(node)
            while asked_at is None:
                executor.spin_once(timeout_sec=0.2)  # a handler runs between two waits
            node.note_clean_end()
        except (KeyboardInterrupt, ExternalShutdownException):
            pass  # forced, or the context is gone: the start record stays as it was
        finally:
            node.destroy_node()
    finally:
        rclpy.try_shutdown()  # idempotent — no-op if context already shut down
    return 0


if __name__ == "__main__":
    sys.exit(main())
