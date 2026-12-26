"""Semantic-convention constants for OpenRAL OpenTelemetry attributes.

Every OpenRAL span attribute, span-event name, and metric name lives here as
a ``Final[str]`` constant. Call sites import the constant rather than
hardcoding the string; this keeps the on-the-wire vocabulary refactorable
and lets ``mypy`` catch typos.

Namespace scheme (top-level prefix ``openral.``):

* ``openral.run.*`` — whole-CLI invocation (``run_id``, ``mode``, ``git_sha``)
* ``openral.tick.*`` — per-tick attributes (``idx``, ``rate_hz``, ``deadline_ms``)
* ``openral.rskill.*`` — rSkill identity & manifest fields
* ``openral.hal.*`` — HAL adapter identity & control mode
* ``openral.sensors.*`` — sensor reader stage
* ``openral.world_state.*`` — world-state aggregator snapshot
* ``openral.dataset.*`` — LeRobotDataset linkage
* ``openral.event.*`` — span-event names
* ``openral.unit.*`` / ``openral.org.*`` / ``openral.site.*`` — which machine (resource)
* ``openral.record.*`` / ``openral.schema.*`` / ``openral.retention.*`` — compliance records
* ``openral.failure.*`` — failure-bus metrics

The short-prefix ``rskill.*`` / ``inference.*`` / ``safety.*`` attributes
ship alongside the namespaced ``openral.rskill.*`` form for dashboard /
metric-label compatibility.
"""

from __future__ import annotations

from typing import Final

# ── rskill.* — short-prefix span/metric attributes ─────────────────────────

RSKILL_ID: Final[str] = "rskill.id"
RSKILL_ROLE: Final[str] = "rskill.role"

RSKILL_TICK_MS: Final[str] = "rskill.tick_ms"
RSKILL_INFERENCE_MS: Final[str] = "rskill.inference_ms"
RSKILL_SENSORS_MS: Final[str] = "rskill.sensors_ms"
RSKILL_WORLD_STATE_MS: Final[str] = "rskill.world_state_ms"
RSKILL_SAFETY_MS: Final[str] = "rskill.safety_ms"
RSKILL_HAL_MS: Final[str] = "rskill.hal_ms"
RSKILL_ACTION_APPLIED: Final[str] = "rskill.action_applied"
RSKILL_SAFETY_VIOLATIONS: Final[str] = "rskill.safety_violations"
RSKILL_EPISODE_IDX: Final[str] = "rskill.episode_idx"
RSKILL_STEP_IDX: Final[str] = "rskill.step_idx"
RSKILL_REWARD: Final[str] = "rskill.reward"
RSKILL_TERMINATED: Final[str] = "rskill.terminated"
RSKILL_TRUNCATED: Final[str] = "rskill.truncated"

INFERENCE_KIND: Final[str] = "inference.kind"
INFERENCE_CHUNK_INDEX: Final[str] = "inference.chunk_index"
INFERENCE_CHUNK_SIZE: Final[str] = "inference.chunk_size"
INFERENCE_ENGINE: Final[str] = "inference.engine"
INFERENCE_DEVICE: Final[str] = "inference.device"
INFERENCE_DURATION_MS: Final[str] = "inference.duration_ms"

SAFETY_SEVERITY: Final[str] = "safety.severity"
SAFETY_CHECK_NAME: Final[str] = "safety.check_name"
SAFETY_KERNEL: Final[str] = "safety.kernel"

# ── reward.* — task-progress reward monitor scores ──────────────────────────
REWARD_PROGRESS: Final[str] = "reward.progress"
REWARD_SUCCESS: Final[str] = "reward.success"
REWARD_STALLED: Final[str] = "reward.stalled"
REWARD_SUCCEEDED: Final[str] = "reward.succeeded"
REWARD_FRAMES: Final[str] = "reward.frames"
REWARD_TASK: Final[str] = "reward.task"
REWARD_CAMERA: Final[str] = "reward.camera"

# ── openral.run.* — CLI invocation ─────────────────────────────────────────

RUN_ID: Final[str] = "openral.run.id"
RUN_MODE: Final[str] = "openral.run.mode"
RUN_GIT_SHA: Final[str] = "openral.run.git_sha"

# ── openral.unit.* / org / site — which machine (resource attributes) ─────
# Stamped into OTEL_RESOURCE_ATTRIBUTES by the deploy launch from
# openral_core.resolve_unit_identity; a hardware deploy without a serial is refused.

UNIT_SERIAL: Final[str] = "openral.unit.serial"
ORG_ID: Final[str] = "openral.org.id"
SITE_ID: Final[str] = "openral.site.id"

# ── openral.record.* — compliance records (OTLP log records) ──────────────
# One log record per openral_core.ComplianceRecord; the body is the record's JSON.

RECORD_KIND: Final[str] = "openral.record.kind"
RECORD_ID: Final[str] = "openral.record.id"
RECORD_SCHEMA_VERSION: Final[str] = "openral.schema.version"
RECORD_RETENTION_CLASS: Final[str] = "openral.retention.class"

# ── openral.tick.* — runner cadence ────────────────────────────────────────

TICK_IDX: Final[str] = "openral.tick.idx"
TICK_RATE_HZ: Final[str] = "openral.tick.rate_hz"
TICK_DEADLINE_MS: Final[str] = "openral.tick.deadline_ms"

# ── openral.rskill.* — rSkill identity (namespaced) ────────────────────────

RSKILL_ID_NS: Final[str] = "openral.rskill.id"
RSKILL_REVISION_NS: Final[str] = "openral.rskill.revision"
RSKILL_ROLE_NS: Final[str] = "openral.rskill.role"
RSKILL_ACTION_HORIZON: Final[str] = "openral.rskill.action_horizon"

# ── openral.hal.* ──────────────────────────────────────────────────────────

HAL_ADAPTER: Final[str] = "openral.hal.adapter"
HAL_ROBOT_MODEL: Final[str] = "openral.hal.robot.model"
HAL_CONTROL_MODE: Final[str] = "openral.hal.control_mode"

# Robot-state vector attributes (recorded on `hal.read_state` spans).
# Lists are short (≤32 joints typical) so they live on spans, not metrics
# — cardinality discipline (design §9): no per-joint metric labels.
HAL_JOINT_NAMES: Final[str] = "openral.hal.joint.names"
HAL_JOINT_POSITIONS: Final[str] = "openral.hal.joint.positions"
HAL_JOINT_VELOCITIES: Final[str] = "openral.hal.joint.velocities"
HAL_JOINT_EFFORTS: Final[str] = "openral.hal.joint.efforts"
HAL_JOINT_POSITION_LIMITS_LO: Final[str] = "openral.hal.joint.position_limits_lo"
HAL_JOINT_POSITION_LIMITS_HI: Final[str] = "openral.hal.joint.position_limits_hi"
HAL_JOINT_VELOCITY_LIMITS: Final[str] = "openral.hal.joint.velocity_limits"
HAL_JOINT_EFFORT_LIMITS: Final[str] = "openral.hal.joint.effort_limits"
HAL_JOINT_STAMP_NS: Final[str] = "openral.hal.joint.stamp_ns"

# Commanded-action vector (recorded on `hal.send_action` spans). The
# action shape mirrors the policy's action_horizon * action_dim; we
# record the action chunk's first row (the row about to be applied)
# so the dashboard can overlay command-vs-reality without an explosion
# of attribute bytes.
HAL_ACTION_NEXT: Final[str] = "openral.hal.action.next"
HAL_ACTION_DIM: Final[str] = "openral.hal.action.dim"
HAL_ACTION_HORIZON: Final[str] = "openral.hal.action.horizon"
HAL_ACTION_APPLIED: Final[str] = "openral.hal.action.applied"

# End-effector pose + gripper (recorded on `world_state.snapshot` spans;
# the aggregator already owns `Pose6D` per end effector name).
HAL_EE_NAMES: Final[str] = "openral.hal.ee.names"
HAL_EE_POSE_PREFIX: Final[str] = "openral.hal.ee.pose"  # + "." + <ee_name>
HAL_GRIPPER_POSITION: Final[str] = "openral.hal.gripper.position"
HAL_GRIPPER_FORCE_N: Final[str] = "openral.hal.gripper.force_n"

# ── openral.sensors.* ──────────────────────────────────────────────────────

SENSORS_MODALITY: Final[str] = "openral.sensors.modality"
SENSORS_SOURCE: Final[str] = "openral.sensors.source"
SENSORS_AGE_MS: Final[str] = "openral.sensors.age_ms"
SENSORS_WIDTH: Final[str] = "openral.sensors.width"
SENSORS_HEIGHT: Final[str] = "openral.sensors.height"
SENSORS_CHANNELS: Final[str] = "openral.sensors.channels"
SENSORS_ENCODING: Final[str] = "openral.sensors.encoding"
# Throttled thumbnail (per camera): a base64-encoded JPEG capped at 640x480 / q90 so the dashboard
# can show "what is the robot seeing" without competing with Foxglove's
# image pipeline.
SENSORS_THUMBNAIL_JPEG_B64: Final[str] = "openral.sensors.thumbnail_jpeg_b64"

# ── openral.system.* — host / GPU / CPU health ─────────────────────────────

SYSTEM_GPU_INDEX: Final[str] = "openral.system.gpu.index"
SYSTEM_GPU_NAME: Final[str] = "openral.system.gpu.name"

# ── openral.world_state.* ──────────────────────────────────────────────────

WORLD_STATE_STALENESS_MS: Final[str] = "openral.world_state.staleness_ms"
WORLD_STATE_COMPONENTS_STALE: Final[str] = "openral.world_state.components_stale"
WORLD_STATE_HAS_LATCHED_ERROR: Final[str] = "openral.world_state.has_latched_error"
WORLD_STATE_COMPONENT: Final[str] = "openral.world_state.component"

# ── openral.world_state.scene_objects.* (durable spatial-memory scene-object graph) ──
# Carried on the ``world.scene_objects`` span so the dashboard can show the
# remembered object nodes (a table + map overlay). ``LIST`` is a JSON array of
# ``{id,label,x,y,z,frame_id,confidence,last_seen_ns,observation_count,is_container}``.
WORLD_SCENE_OBJECTS_LIST: Final[str] = "openral.world_state.scene_objects.list"
WORLD_SCENE_OBJECTS_COUNT: Final[str] = "openral.world_state.scene_objects.count"
WORLD_SCENE_OBJECTS_FRAME: Final[str] = "openral.world_state.scene_objects.frame_id"
WORLD_SCENE_OBJECTS_SOURCE_NODE: Final[str] = "openral.world_state.scene_objects.source_node"

# ── openral.dataset.* ──────────────────────────────────────────────────────

DATASET_REPO_ID: Final[str] = "openral.dataset.repo_id"
DATASET_EPISODE_IDX: Final[str] = "openral.dataset.episode_idx"
DATASET_FRAME_IDX: Final[str] = "openral.dataset.frame_idx"
# Written by Rosbag2Sink / LeRobotDatasetSink on episode_end()
# so the Jaeger trace can be filtered to successful vs failed rollouts
# without correlating against the dataset filesystem.
DATASET_EPISODE_SUCCESS: Final[str] = "openral.dataset.episode.success"

# ── Span names ─────────────────────────────────────────────────────────────

SPAN_CLI_COMMAND: Final[str] = "cli.command"
SPAN_RSKILL_TICK: Final[str] = "rskill.tick"
SPAN_RSKILL_CONFIGURE: Final[str] = "rskill.configure"
SPAN_RSKILL_ACTIVATE: Final[str] = "rskill.activate"
SPAN_RSKILL_EXECUTE: Final[str] = "rskill.execute"
SPAN_RSKILL_CHUNK_INFERENCE: Final[str] = "rskill.chunk_inference"
SPAN_HAL_READ_STATE: Final[str] = "hal.read_state"
SPAN_HAL_SEND_ACTION: Final[str] = "hal.send_action"
SPAN_SENSORS_READ_LATEST: Final[str] = "sensors.read_latest"
SPAN_WORLD_STATE_SNAPSHOT: Final[str] = "world_state.snapshot"
#: Issue #418 Addendum G: one object-query escalation, parented on the goal's trace.
SPAN_WORLD_STATE_OBJECT_QUERY: Final[str] = "world_state.object_query"
SPAN_WORLD_SCENE_OBJECTS: Final[str] = "world.scene_objects"
SPAN_SAFETY_CHECK: Final[str] = "safety.check"
SPAN_REWARD_SCORE: Final[str] = "reward.score"
"""One span per reward-monitor assessment (service query or critic tick)."""
SPAN_REASONER_TICK: Final[str] = "reasoner.tick"
"""One span per ``openral_reasoner.ReasonerCore.tick``."""
SPAN_DEPLOY_BRINGUP: Final[str] = "deploy.bringup"
"""One span per managed-lifecycle transition callback.

Emitted by the ``openral_observability.log_lifecycle_errors`` decorator,
so every node that already uses it is covered without a call-site change.
Until this existed nothing measured bringup at all: the "HAL ``on_configure``
takes ~6 s, or ~27 s on a cold robocasa kitchen" figures that justify the
300 s lifecycle-autostart timeouts lived only in launch-file comments, which
means they could neither be verified nor detected when they regressed.
"""

# Bringup span attributes.
BRINGUP_NODE: Final[str] = "openral.bringup.node"
BRINGUP_TRANSITION: Final[str] = "openral.bringup.transition"
BRINGUP_RESULT: Final[str] = "openral.bringup.result"

# Reasoner span attributes (rendered with the ``reasoner.`` prefix).
REASONER_MODEL: Final[str] = "reasoner.model"
REASONER_TICK_IDX: Final[str] = "reasoner.tick.idx"
REASONER_TOOL: Final[str] = "reasoner.tool"
REASONER_RSKILL_ID: Final[str] = "reasoner.rskill_id"
REASONER_SUPPRESSED_REASON: Final[str] = "reasoner.suppressed_reason"
REASONER_ERROR_KIND: Final[str] = "reasoner.error_kind"
REASONER_FORCE: Final[str] = "reasoner.force"
# Tick wall-clock (``ReasonerTickResult.elapsed_s``) covers context render +
# LLM round-trip + bookkeeping, so a slow tick can't be attributed from the
# trace alone. These two split it: provider time, and the prompt size that
# drives it.
REASONER_LLM_S: Final[str] = "reasoner.llm_s"
"""Wall-clock of the LLM round-trip alone (``ReasonerCore.run_prepared_llm``)."""
REASONER_PROMPT_TOKENS: Final[str] = "reasoner.prompt_tokens"
"""Provider-reported prompt (input) tokens for the tick's call, cache reads
included. Absent when the client does not surface usage."""
REASONER_SERVED_MODEL: Final[str] = "reasoner.served_model"
"""The model the endpoint reported serving the tick's call, which an alias
(OpenRouter's ``~<vendor>/<family>-latest``) resolves server-side. Absent when
the client does not surface it."""
# The active MissionState task queue, serialized as JSON
# (``MissionState.to_summary``) so the live dashboard renders the task
# checklist (status / attempts / verdict) rather than only the text ledger.
REASONER_MISSION_JSON: Final[str] = "reasoner.mission_json"
REASONER_OFFERED_SKILLS: Final[str] = "reasoner.offered_skills"
"""Skill ids offered to the LLM this tick when a per-model skill-tool cap
narrows the palette (``ReasonerCore.offered_palette``, #494). Absent without a cap."""
# Skill-failure / reward-verdict reporting — the concrete state of a skill failure carried on the
# ``EVENT_SKILL_FAILURE`` span event (e.g. ``"vram_insufficient"``,
# ``"reward_plateau"``, ``"unavailable"``, ``"timeout"``, ``"aborted"``).
# Nested under the ``openral.event.`` namespace alongside the event it annotates.
SKILL_FAILURE_STATE: Final[str] = "openral.event.skill_failure.state"
# Trigger taxonomy (2026-05-25). Records which
# tier drove the LLM call: "A" (safety), "B" (replan), "C" (critic),
# "D" (operator / perception), or "heartbeat" (deadlock-insurance
# periodic fallback).
REASONER_TIER: Final[str] = "reasoner.tier"
REASONER_RATIONALE: Final[str] = "reasoner.rationale"
"""The selected tool call's ``rationale`` (the model's one-line why), capped at
``REASONER_RATIONALE_MAX`` chars. Lets the dashboard trace say why a ``wait`` waits."""
REASONER_RATIONALE_MAX: Final[int] = 500
REASONER_MESSAGE: Final[str] = "reasoner.message"
"""An ``emit_prompt`` call's prompt ``text``, capped at ``REASONER_MESSAGE_MAX`` chars, so
the console folds only identical prompts. Same host gate as the rationale."""
REASONER_MESSAGE_MAX: Final[int] = 300
REASONER_AWAITING_OPERATOR: Final[str] = "reasoner.awaiting_operator"
"""True while the reasoner has said something to its operator (an ``emit_prompt`` on
``/openral/prompt``, or a hand-off) that no operator prompt has answered yet (#660)."""
REASONER_OPERATOR_QUESTION: Final[str] = "reasoner.operator_question"
"""What it said, capped at ``REASONER_MESSAGE_MAX`` chars. Same host gate as the rationale."""
REASONER_INFLIGHT_SKILL: Final[str] = "reasoner.inflight_skill"
"""rskill_id of the ``execute_rskill`` goal in flight when the tick ran; absent when idle."""
REASONER_INFLIGHT_STATE: Final[str] = "reasoner.inflight_state"
"""Phase of that goal: ``"dispatching"`` (accepted / loading weights) or ``"running"``."""
# Event-driven ticks (issue #620). ``reasoner.tick.trigger`` names what started
# the tick: the event of a forced tick (``prompt``, ``skill_result``,
# ``failure:<source>``, ``object_query``, ``mission_advance``, ``verdict``, ...)
# or the gate that let a timer beat through (``context_changed``,
# ``backstop``, ``wait_timeout``, ``llm_error_retry``).
REASONER_TRIGGER: Final[str] = "reasoner.tick.trigger"
# Triggers merged into this tick while the previous one was in flight.
REASONER_COALESCED_TRIGGERS: Final[str] = "reasoner.tick.coalesced_triggers"
# Timer beats suppressed (no LLM call) since the previous LLM call.
REASONER_SKIPPED_SINCE_LAST: Final[str] = "reasoner.tick.skipped_since_last"
# ``WaitTool.until`` / ``WaitTool.timeout_s`` of a tick that chose ``wait``.
REASONER_WAIT_UNTIL: Final[str] = "reasoner.wait.until"
REASONER_WAIT_TIMEOUT_S: Final[str] = "reasoner.wait.timeout_s"

SPAN_SIM_RUN: Final[str] = "sim.run"
SPAN_SIM_STEP: Final[str] = "sim.step"
SPAN_PHYSICS_STEP: Final[str] = "physics.step"

# ── Span-event names ───────────────────────────────────────────────────────
#
# Five of these are DECLARED BUT NEVER EMITTED — nothing in python/,
# packages/ or cpp/ adds them to a span: EVENT_ACTION_DROPPED,
# EVENT_CHUNK_PREFETCH_HIT, EVENT_CHUNK_PREFETCH_MISS,
# EVENT_EPISODE_CLOSED and EVENT_SENSOR_STALE. They are annotated individually below and
# tabulated in `docs/reference/telemetry.md`. They are kept rather than
# deleted because each records an intended contract, and because
# `dashboard/store.py` already consumes two of them — but a name that
# exists and never fires is a trap for anyone reading this file as an
# inventory of what the system actually reports.

# Emitted by the shared HAL lifecycle node's `/openral/estop` callback
# (`openral_hal.lifecycle._emit_estop_telemetry`) — the actuation-side
# chokepoint every robot HAL runs on. Feeds the dashboard's Command-band
# `e-stops` counter, which read 0 for every e-stop until it was wired.
EVENT_ESTOP_REQUESTED: Final[str] = "openral.event.estop_requested"
# The OTLP log record carrying the robot manifest (ADR-0129 Interface A; JSON body).
# Emitted by `producer.emit_robot_manifest`; the dashboard caches the latest one.
EVENT_ROBOT_MANIFEST: Final[str] = "openral.robot.manifest"
# NOT EMITTED. The deploy graph reports a stale component as
# EVENT_STALENESS_LATCHED and per-frame age on the ``sensors.read_latest`` span.
EVENT_SENSOR_STALE: Final[str] = "openral.event.sensor_stale"
EVENT_STALENESS_LATCHED: Final[str] = "openral.event.staleness_latched"
EVENT_ERROR_LATCHED: Final[str] = "openral.event.error_latched"
EVENT_SAFETY_VIOLATION: Final[str] = "openral.event.safety_violation"
# NOT EMITTED. `DeadlineOverrunPolicy.DROP` does drop the action, but it
# reports via `deadline_missed` + the WARN line, never this event.
EVENT_ACTION_DROPPED: Final[str] = "openral.event.action_dropped"
EVENT_DEADLINE_MISSED: Final[str] = "openral.event.deadline_missed"
# A Reasoner-published skill failure. The single
# ``reasoner_node._publish_skill_failure`` chokepoint mirrors every
# ``/openral/failure/rskill`` FailureTrigger onto the OTLP span path so the
# dashboard can tally + surface them, including the
# ``vram_insufficient`` refusal and the reward-plateau abort. The
# concrete failure state rides on the ``SKILL_FAILURE_STATE`` attribute.
EVENT_SKILL_FAILURE: Final[str] = "openral.event.skill_failure"
# NOT EMITTED (both). Action-chunk prefetch exists on the rSkill path but
# never reports its hit rate, so "is the prefetch actually helping?" is
# unanswerable from a trace — the one question these two exist to answer.
EVENT_CHUNK_PREFETCH_HIT: Final[str] = "openral.event.chunk_prefetch_hit"
EVENT_CHUNK_PREFETCH_MISS: Final[str] = "openral.event.chunk_prefetch_miss"
# NOT EMITTED. Intended for RolloutRecorder.episode_end() so a Jaeger query
# could pivot from a successful skill execution to the produced dataset
# row; the recorder closes episodes without adding it, so that pivot does
# not work today.
EVENT_EPISODE_CLOSED: Final[str] = "openral.event.episode_closed"

# ── Metric instrument names ────────────────────────────────────────────────

METRIC_TICK_DURATION: Final[str] = "openral.tick.duration"
METRIC_INFERENCE_DURATION: Final[str] = "openral.inference.duration"
METRIC_TICK_BUDGET_VIOLATIONS: Final[str] = "openral.tick.budget_violations"
METRIC_TICK_DEADLINE_MISSES: Final[str] = "openral.tick.deadline_misses"
METRIC_SAFETY_VIOLATIONS: Final[str] = "openral.safety.violations"
METRIC_HAL_READ_STATE_DURATION: Final[str] = "openral.hal.read_state.duration"
METRIC_HAL_SEND_ACTION_DURATION: Final[str] = "openral.hal.send_action.duration"
METRIC_HAL_ESTOP_COUNT: Final[str] = "openral.hal.estop.count"
METRIC_SENSORS_AGE_MS: Final[str] = "openral.sensors.age_ms"
METRIC_SENSORS_STALE_READS: Final[str] = "openral.sensors.stale_reads"
METRIC_WORLD_STATE_STALENESS_MS: Final[str] = "openral.world_state.staleness_ms"
METRIC_WORLD_STATE_COMPONENTS_STALE: Final[str] = "openral.world_state.components_stale"
METRIC_OBSERVABILITY_EXPORT_FAILURES: Final[str] = "openral.observability.export_failures"
METRIC_SIM_EPISODE_COUNT: Final[str] = "openral.sim.episode.count"

# System-health gauges (sampled at low frequency by the system_metrics
# collector). Labelled with `openral.system.gpu.index` for multi-GPU.
METRIC_SYSTEM_GPU_MEMORY_USED_MB: Final[str] = "openral.system.gpu.memory_used_mb"
METRIC_SYSTEM_GPU_MEMORY_TOTAL_MB: Final[str] = "openral.system.gpu.memory_total_mb"
METRIC_SYSTEM_GPU_UTIL_PCT: Final[str] = "openral.system.gpu.utilization_pct"
METRIC_SYSTEM_CPU_UTIL_PCT: Final[str] = "openral.system.cpu.utilization_pct"
METRIC_SYSTEM_RAM_USED_MB: Final[str] = "openral.system.ram.used_mb"
METRIC_SYSTEM_RAM_TOTAL_MB: Final[str] = "openral.system.ram.total_mb"
METRIC_SIM_EPISODE_SUCCESS: Final[str] = "openral.sim.episode.success"
METRIC_FAILURE_COUNT: Final[str] = "openral.failure.count"

# ── Closed-set label vocabularies (for metric labels) ──────────────────────

# Strict whitelists per design §9: only these label keys appear on metrics.
# Values are also closed sets (per metric) — see individual call sites.

LABEL_RSKILL_ID: Final[str] = "rskill.id"
LABEL_RSKILL_REVISION: Final[str] = "rskill.revision"
LABEL_HAL_ADAPTER: Final[str] = "hal.adapter"
LABEL_ROBOT_MODEL: Final[str] = "robot.model"
LABEL_CONTROL_MODE: Final[str] = "control_mode"
LABEL_ENGINE: Final[str] = "engine"
LABEL_DEVICE: Final[str] = "device"
LABEL_KIND: Final[str] = "kind"
LABEL_MODALITY: Final[str] = "modality"
LABEL_CHECK_NAME: Final[str] = "check_name"
LABEL_SEVERITY: Final[str] = "severity"
LABEL_SIGNAL_KIND: Final[str] = "signal_kind"
LABEL_COMPONENT: Final[str] = "component"
LABEL_REASON: Final[str] = "reason"

# Generic per-data-point threshold (ms): the contractual budget/deadline that
# governs this metric (e.g. a runner latency budget, a world-state staleness
# deadline). The dashboard promotes it to a threshold line + breach coloring on
# the metric's sparkline. Constant per series, so it does not add cardinality.
METRIC_THRESHOLD_MS: Final[str] = "openral.metric.threshold_ms"

# Direction of a threshold breach: ``"upper"`` (default — breach when the value
# rises ABOVE the threshold, e.g. a latency budget or staleness deadline) or
# ``"lower"`` (breach when it falls BELOW, e.g. a control-rate floor or a
# success-score minimum). Absent ⇒ ``"upper"``. Constant per series.
METRIC_THRESHOLD_DIR: Final[str] = "openral.metric.threshold_dir"
THRESHOLD_DIR_UPPER: Final[str] = "upper"
THRESHOLD_DIR_LOWER: Final[str] = "lower"

# ── Run-mode enum (closed set for openral.run.mode) ────────────────────────

RUN_MODE_SIM: Final[str] = "sim"
RUN_MODE_HARDWARE: Final[str] = "hardware"
RUN_MODE_BENCHMARK: Final[str] = "benchmark"

# ── Safety kernel enum (closed set for safety.kernel — see SAFETY_KERNEL) ──

# Emitted by older OpenRAL versions only (a check that always passed).
SAFETY_KERNEL_NULL: Final[str] = "null"
SAFETY_KERNEL_CPP: Final[str] = "cpp"

__all__ = [
    "BRINGUP_NODE",
    "BRINGUP_RESULT",
    "BRINGUP_TRANSITION",
    "DATASET_EPISODE_IDX",
    "DATASET_EPISODE_SUCCESS",
    "DATASET_FRAME_IDX",
    "DATASET_REPO_ID",
    "EVENT_ACTION_DROPPED",
    "EVENT_CHUNK_PREFETCH_HIT",
    "EVENT_CHUNK_PREFETCH_MISS",
    "EVENT_DEADLINE_MISSED",
    "EVENT_EPISODE_CLOSED",
    "EVENT_ERROR_LATCHED",
    "EVENT_ESTOP_REQUESTED",
    "EVENT_ROBOT_MANIFEST",
    "EVENT_SAFETY_VIOLATION",
    "EVENT_SENSOR_STALE",
    "EVENT_SKILL_FAILURE",
    "EVENT_STALENESS_LATCHED",
    "HAL_ACTION_APPLIED",
    "HAL_ACTION_DIM",
    "HAL_ACTION_HORIZON",
    "HAL_ACTION_NEXT",
    "HAL_ADAPTER",
    "HAL_CONTROL_MODE",
    "HAL_EE_NAMES",
    "HAL_EE_POSE_PREFIX",
    "HAL_GRIPPER_FORCE_N",
    "HAL_GRIPPER_POSITION",
    "HAL_JOINT_EFFORTS",
    "HAL_JOINT_EFFORT_LIMITS",
    "HAL_JOINT_NAMES",
    "HAL_JOINT_POSITIONS",
    "HAL_JOINT_POSITION_LIMITS_HI",
    "HAL_JOINT_POSITION_LIMITS_LO",
    "HAL_JOINT_STAMP_NS",
    "HAL_JOINT_VELOCITIES",
    "HAL_JOINT_VELOCITY_LIMITS",
    "HAL_ROBOT_MODEL",
    "INFERENCE_CHUNK_INDEX",
    "INFERENCE_CHUNK_SIZE",
    "INFERENCE_DEVICE",
    "INFERENCE_DURATION_MS",
    "INFERENCE_ENGINE",
    "INFERENCE_KIND",
    "LABEL_CHECK_NAME",
    "LABEL_COMPONENT",
    "LABEL_CONTROL_MODE",
    "LABEL_DEVICE",
    "LABEL_ENGINE",
    "LABEL_HAL_ADAPTER",
    "LABEL_KIND",
    "LABEL_MODALITY",
    "LABEL_REASON",
    "LABEL_ROBOT_MODEL",
    "LABEL_RSKILL_ID",
    "LABEL_RSKILL_REVISION",
    "LABEL_SEVERITY",
    "LABEL_SIGNAL_KIND",
    "METRIC_FAILURE_COUNT",
    "METRIC_HAL_ESTOP_COUNT",
    "METRIC_HAL_READ_STATE_DURATION",
    "METRIC_HAL_SEND_ACTION_DURATION",
    "METRIC_INFERENCE_DURATION",
    "METRIC_OBSERVABILITY_EXPORT_FAILURES",
    "METRIC_SAFETY_VIOLATIONS",
    "METRIC_SENSORS_AGE_MS",
    "METRIC_SENSORS_STALE_READS",
    "METRIC_SIM_EPISODE_COUNT",
    "METRIC_SIM_EPISODE_SUCCESS",
    "METRIC_SYSTEM_CPU_UTIL_PCT",
    "METRIC_SYSTEM_GPU_MEMORY_TOTAL_MB",
    "METRIC_SYSTEM_GPU_MEMORY_USED_MB",
    "METRIC_SYSTEM_GPU_UTIL_PCT",
    "METRIC_SYSTEM_RAM_TOTAL_MB",
    "METRIC_SYSTEM_RAM_USED_MB",
    "METRIC_THRESHOLD_DIR",
    "METRIC_THRESHOLD_MS",
    "METRIC_TICK_BUDGET_VIOLATIONS",
    "METRIC_TICK_DEADLINE_MISSES",
    "METRIC_TICK_DURATION",
    "METRIC_WORLD_STATE_COMPONENTS_STALE",
    "METRIC_WORLD_STATE_STALENESS_MS",
    "ORG_ID",
    "REASONER_COALESCED_TRIGGERS",
    "REASONER_ERROR_KIND",
    "REASONER_FORCE",
    "REASONER_INFLIGHT_SKILL",
    "REASONER_INFLIGHT_STATE",
    "REASONER_LLM_S",
    "REASONER_MISSION_JSON",
    "REASONER_MODEL",
    "REASONER_OFFERED_SKILLS",
    "REASONER_PROMPT_TOKENS",
    "REASONER_RATIONALE",
    "REASONER_RATIONALE_MAX",
    "REASONER_RSKILL_ID",
    "REASONER_SERVED_MODEL",
    "REASONER_SKIPPED_SINCE_LAST",
    "REASONER_SUPPRESSED_REASON",
    "REASONER_TICK_IDX",
    "REASONER_TIER",
    "REASONER_TOOL",
    "REASONER_TRIGGER",
    "REASONER_WAIT_TIMEOUT_S",
    "REASONER_WAIT_UNTIL",
    "RECORD_ID",
    "RECORD_KIND",
    "RECORD_RETENTION_CLASS",
    "RECORD_SCHEMA_VERSION",
    "REWARD_CAMERA",
    "REWARD_FRAMES",
    "REWARD_PROGRESS",
    "REWARD_STALLED",
    "REWARD_SUCCEEDED",
    "REWARD_SUCCESS",
    "REWARD_TASK",
    "RSKILL_ACTION_APPLIED",
    "RSKILL_ACTION_HORIZON",
    "RSKILL_EPISODE_IDX",
    "RSKILL_HAL_MS",
    "RSKILL_ID",
    "RSKILL_ID_NS",
    "RSKILL_INFERENCE_MS",
    "RSKILL_REVISION_NS",
    "RSKILL_REWARD",
    "RSKILL_ROLE",
    "RSKILL_ROLE_NS",
    "RSKILL_SAFETY_MS",
    "RSKILL_SAFETY_VIOLATIONS",
    "RSKILL_SENSORS_MS",
    "RSKILL_STEP_IDX",
    "RSKILL_TERMINATED",
    "RSKILL_TICK_MS",
    "RSKILL_TRUNCATED",
    "RSKILL_WORLD_STATE_MS",
    "RUN_GIT_SHA",
    "RUN_ID",
    "RUN_MODE",
    "RUN_MODE_BENCHMARK",
    "RUN_MODE_HARDWARE",
    "RUN_MODE_SIM",
    "SAFETY_CHECK_NAME",
    "SAFETY_KERNEL",
    "SAFETY_KERNEL_CPP",
    "SAFETY_KERNEL_NULL",
    "SAFETY_SEVERITY",
    "SENSORS_AGE_MS",
    "SENSORS_CHANNELS",
    "SENSORS_ENCODING",
    "SENSORS_HEIGHT",
    "SENSORS_MODALITY",
    "SENSORS_SOURCE",
    "SENSORS_THUMBNAIL_JPEG_B64",
    "SENSORS_WIDTH",
    "SITE_ID",
    "SKILL_FAILURE_STATE",
    "SPAN_CLI_COMMAND",
    "SPAN_DEPLOY_BRINGUP",
    "SPAN_HAL_READ_STATE",
    "SPAN_HAL_SEND_ACTION",
    "SPAN_PHYSICS_STEP",
    "SPAN_REASONER_TICK",
    "SPAN_REWARD_SCORE",
    "SPAN_RSKILL_ACTIVATE",
    "SPAN_RSKILL_CHUNK_INFERENCE",
    "SPAN_RSKILL_CONFIGURE",
    "SPAN_RSKILL_EXECUTE",
    "SPAN_RSKILL_TICK",
    "SPAN_SAFETY_CHECK",
    "SPAN_SENSORS_READ_LATEST",
    "SPAN_SIM_RUN",
    "SPAN_SIM_STEP",
    "SPAN_WORLD_SCENE_OBJECTS",
    "SPAN_WORLD_STATE_OBJECT_QUERY",
    "SPAN_WORLD_STATE_SNAPSHOT",
    "SYSTEM_GPU_INDEX",
    "SYSTEM_GPU_NAME",
    "THRESHOLD_DIR_LOWER",
    "THRESHOLD_DIR_UPPER",
    "TICK_DEADLINE_MS",
    "TICK_IDX",
    "TICK_RATE_HZ",
    "UNIT_SERIAL",
    "WORLD_SCENE_OBJECTS_COUNT",
    "WORLD_SCENE_OBJECTS_FRAME",
    "WORLD_SCENE_OBJECTS_LIST",
    "WORLD_SCENE_OBJECTS_SOURCE_NODE",
    "WORLD_STATE_COMPONENT",
    "WORLD_STATE_COMPONENTS_STALE",
    "WORLD_STATE_HAS_LATCHED_ERROR",
    "WORLD_STATE_STALENESS_MS",
]
