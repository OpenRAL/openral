# Reasoner (S2) Reference

The **reasoner** is OpenRAL's slow, deliberative control layer — the **S2** half
of the dual-system architecture. Where an `rSkill` (S1) is a fast visuomotor
policy running at 30–200 Hz, the reasoner is an **event-driven LLM supervisor**
that closes the loop `context → LLM → one typed tool call` at a slow cadence.
It decides *what to do next*; it never drives motors itself.

- **Core (transport-agnostic):** [`openral_reasoner.ReasonerCore`](https://github.com/OpenRAL/openral/blob/master/python/reasoner/src/openral_reasoner/core.py)
- **ROS 2 lifecycle node:** [`openral_reasoner_ros.reasoner_node`](https://github.com/OpenRAL/openral/blob/master/packages/openral_reasoner_ros/) — full contract in its [README](https://github.com/OpenRAL/openral/blob/master/packages/openral_reasoner_ros/README.md)
- **Design (the why):** [Reasoner Design & Decisions](reasoner-design.md), organized by logic problem (tick loop → grounding → decomposition → completion verdict → reward pairing → replanning → memory → LLM choice).

> **Authority boundary.** The reasoner **never** publishes `openral_msgs/ActionChunk`.
> Actuation lives behind the S1 skill runner (`/openral/execute_rskill` action
> server) and the F5 safety boundary. The reasoner *proposes*; the C++ safety
> kernel *disposes* (see the safety hazard log — private OpenRAL/management repo).

---

## Cadence & event model

The reasoner calls the LLM when something happens, never on a fixed timer:

- **Events** force a tick at once (table below), plus the reasoner's own: an
  `execute_rskill` result (`skill_result`), a tool result republished as a
  cascade prompt (`tool_result:<source>`), a task verdict or mission advance, and
  a new latch on `/openral/safety_status` (`safety_latched`, Tier A; skipped when a
  safety FailureTrigger forced a tick in the last 2 s, the same kernel stop). Requests
  that arrive while a tick is in flight coalesce into one replay; their names
  ride on it as `reasoner.tick.coalesced_triggers`. Forced ticks are not subject
  to the 100 ms `min_interval_s` (it only spaces timer beats).
- **The timer beat** (`tick_hz` ROS parameter, default **0.2 Hz**) only runs
  gates; a beat reaches the LLM only when one of these holds, recorded as its
  trigger:

  | Trigger | When |
  |---|---|
  | `context_changed` | nothing in flight, a mission or prompt is pending, and the context moved |
  | `backstop` | a skill is in flight and `clamp(max_execution_s / 4, 15 s, 30 s)` passed since the last LLM call (perception churn during a skill is bounded by the same period) |
  | `wait_timeout` | the model's `wait(timeout_s=…)` lapsed with a skill in flight or a task active |
  | `llm_error_retry` | the last LLM call failed in transport; retried after 5, 10, 20 s, then the reasoner hands off to the operator |

  Otherwise it is suppressed with no LLM call and no span: `heartbeat_idle`,
  `backstop_not_due`, `wait_hold`, `llm_gave_up`, `no_goal` (no mission, no prompt, nothing in
  flight), `safety_latched`, `operator_hold`, `mission_finished`, `llm_error_backoff`,
  `retry_cap_hold`, `min_interval`.
- **After a stop the reasoner waits for its operator.** An e-stop reset, or "Done" after an
  operator jog, lets the robot move again but resumes nothing (`OperatorHold`). The mission
  stays in memory and the reasoner says on `/openral/prompt` that it is waiting. Until an
  operator prompt ends the hold, no tick reaches the LLM, forced or not (`operator_hold`). The
  operator's words decide, never the model (`reply_after_stop`), and only two things move the
  robot:
  - "continue" (or "carry on", "resume", "go on", "proceed", "keep going") and nothing more,
    in English, goes on with the unfinished mission. It is always about that mission, which the
    question quotes; with no unfinished mission it starts nothing.
  - A goal marked as new: `new_goal` in the prompt's metadata (`openral prompt --new-goal`, or
    `"new_goal": true` in the dashboard's `prompt` action), or a text that begins with
    "new goal:".

  Any other text, in any language ("don't move", "what happened?", "pick the cube", "continue
  with the red one"), moves nothing and the reasoner asks again. This holds on a robot that had
  no mission when it was stopped, too. A program that sends goals must therefore mark them. The
  prompt must come after the reset: one sent while the kernel is latched or a jog is open does
  not end the hold (a marked goal becomes the mission the operator is then asked about), nor
  does the reasoner's own `auto` cascade. A decision made before the
  stop is dropped (`stopped_in_flight`; while that stop is latched, words to the operator
  still go out), and so is a dispatch that has not reached the
  runner. While the stop is latched the model may only talk to the operator, look and take notes
  (`emit_prompt`, `wait`, `query_scene`, `query_task_progress`, `memory_search`,
  `memory_write`; `_TOOLS_WHILE_HELD` in `core.py`). Every other tool is refused, so it cannot
  move the robot, or end or rewrite the mission the operator is asked about. A
  restarted safety kernel counts as a stop. With no prompt for `operator_reply_timeout_s`
  after the reset (or after Done; a jog itself does not count) the mission ends as blocked. A restarted
  reasoner holds every unfinished mission it restores from `ladder_state_path`: it cannot
  know whether the robot was stopped and reset while it was down. So does one that was
  deactivated and activated again.
- **A real robot acts on `--initial-task` by itself only when a person started it.** The
  command was typed at an interactive shell, and the last run on this robot was asked to end
  and did, provably free: no skill was running or being sent, no stop waited for its operator, and
  the safety kernel's last state is known (it published a status after the request, or it ended
  in good order right after one), with no stop sent since. A kernel that is ending exits without
  reading a stop that has just arrived, so the reasoner listens to `/openral/estop` itself until
  its own node closes. **Not covered:** a stop sent after that, while the rest of the launch still
  ends (measured: from about 0.6 s after Ctrl-C). The kernel is gone by then too and its
  record already says it ended clean, so the next start does not know of it. Silence is no proof. Any other start (systemd, a docker restart policy,
  cron, a bare `ros2 launch`, an automatic login, the first start on a computer, the start
  after a crash, a kill, a power cut or a stop that was never reset) sets the goal as the
  mission but holds it as above: the reasoner asks, and "continue" starts it. A stop before the
  prompt arrives does the same, reset or not: the task was typed before it. That includes a stop
  the reasoner started too late to hear (`SafetyStatus.never_stopped`), so the goal is kept until
  the safety kernel is heard, and nothing moves without a kernel. The safety kernel remembers
  a stop too: its own record, `$XDG_STATE_HOME/openral/safety/<robot>@<serial>.stop`, makes it
  start latched unless the last kernel ended clean and not stopped (a first start, a lost file, and a kernel or
  computer that crashed or lost power count as stopped). It then needs a reset, and a start prompt
  waits for the operator. When another part of the deploy crashes, the kernel still ends clean: the
  next one starts free unless a stop had reached the last one, and only the start prompt waits. A
  hardware E-stop that no driver connects to the kernel is not remembered. The go counts
  once, so a reasoner or prompt router that restarts alone asks too. How the last run ended
  is one word in `$XDG_STATE_HOME/openral/deploy/<robot>@<serial>.start`
  (`openral_core.start_record`); a missing file means asking. A word that cannot be written (a
  full disk) deletes the file. On a read-only disk the file stays: it is ignored until the
  computer restarts, and `openral deploy run` tells you to delete it before that. `deploy sim` always acts on its
  prompt: nothing real moves, and headless runs have nobody to ask. A prompt sent later
  (`openral prompt`, the dashboard, voice, a fleet program) is a fresh instruction and is
  not affected, unless it came before the reasoner first heard the safety kernel and that
  kernel had been stopped before: then the robot asks first (not in sim).
- **`wait(until=…, timeout_s=…)`** lets one decision cover a whole wait:
  `skill_result` ignores perception churn until the skill ends, `operator` waits
  for a reply, `next_event` ends on any new context, `timeout` only on the
  timeout. Any forced tick ends a wait early; `timeout_s` is bounded (≤ 300 s).

Every `reasoner.tick` span carries `reasoner.tick.trigger`,
`reasoner.tick.coalesced_triggers`, `reasoner.tick.skipped_since_last` and, for a
`wait`, `reasoner.wait.until` / `reasoner.wait.timeout_s`.

| Tier | Source | Preempts on |
|---|---|---|
| **A — safety** | `/openral/failure/safety` | `severity ≥ SEVERITY_WARN` |
| **B — execution** | `/openral/failure/{hal,sensor,rskill,wam}` | `severity ≥ SEVERITY_FAIL` |
| **B — object query recovery** | `/openral/failure/world_state` (`KIND_OBJECT_QUERY`) | matching failure cancels the active manipulation; reobserve and re-ground within the persisted task dispatch cap; at the cap the task is abandoned and the mission moves on to its next task. No human handoff. |
| **C — critic** | `/openral/failure/critic` | `severity ≥ SEVERITY_FAIL` |
| **D — operator** | `/openral/prompt` | always |

`/openral/perception/{motion,objects,ocr,scene_change}` events are informational
context (not preemptive on their own); a record that repeats the previous one of
its kind is dropped and does not count as new context. The reasoner ignores the
FailureTriggers it publishes itself on `/openral/failure/rskill` (their outcome is
already in `## EXECUTION`).

---

## The tool-call contract

Each tick the LLM emits **exactly one** variant of the
[`ReasonerToolCall`](https://github.com/OpenRAL/openral/blob/master/python/core/src/openral_core/schemas.py)
discriminated union (discriminator field: `tool`). Output is **structured** —
the provider's tool-use API returns a Pydantic-validated object, never free-form
JSON. Extending the palette requires a new variant in `openral_core` **and** the
matching dispatch in `reasoner_node` (CLAUDE.md §3).

### Effect tools

| Tool (`tool=`) | Dispatch | Notes |
|---|---|---|
| `ExecuteRskillTool` (`execute_rskill`) | action goal on `/openral/execute_rskill` | `rskill_id`, `prompt`, `goal_params_json`, `deadline_s`. Emits a `FailureTrigger` on rejection/abort/timeout. |
| `LifecycleTransitionTool` (`lifecycle_transition`) | `<node>/change_state` service | `configure` / `activate` / `deactivate` / `cleanup` only — `shutdown` is reserved for the safety supervisor. |
| `EmitPromptTool` (`emit_prompt`) | publish on a `PromptStamped` topic | Stamps the active OTel `traceparent` into `metadata_json`. Used to stage multi-step plans / cascade prompts. |
| `ReloadGstPipelineTool` (`reload_gst_pipeline`) | `/openral/sensors/<id>/reload_pipeline` service | Log-and-acknowledge stub: the sensor-service IDL is not on disk yet. |
| `WaitTool` (`wait`) | none (deliberate no-op) | Sets the wait condition: `until` = `next_event` / `skill_result` / `operator` / `timeout`; `timeout_s` ≤ 300 (default 30). |

### Read-only query tools

No actuation authority: they read state and feed the result back to the LLM as a
re-prompt. Each is gated by a `ToolPalette` flag and offered only when its service
is present.

| Tool (`tool=`) | Reads | Gate |
|---|---|---|
| `RecallObjectTool` (`recall_object`) | spatial-memory scene graph — *"where did I last see X?"* | `spatial_memory_available` |
| `ResolvePlaceTool` (`resolve_place`) | spatial memory → navigation goal pose + path | `spatial_memory_available` |
| `LocateInViewTool` (`locate_in_view`) | on-demand open-vocab detector — *"where is X right now?"* | `detector_available` |
| `QuerySceneTool` (`query_scene`) | scene VLM (Qwen3.5-4B) — free-text *"did the grasp succeed?"* | `scene_query_available` |
| `QueryTaskProgressTool` (`query_task_progress`) | reward monitor (Robometer-4B) — windowed `progress_now` / `success_now` / trends / `stalled` | `task_progress_available` |

`locate_in_view` carries an optional `detector` selector — `omdet-turbo-locator`
(fast, in-process) for simple "find X", `locateanything-3b` for complex referring
expressions. `recall_object` *remembers*; `locate_in_view` *looks now*.

### Memory & mission tools

These edit the reasoner's own state (its `MEMORY.md` and task ledger), never the
robot; no actuation authority.

| Tool (`tool=`) | Effect |
|---|---|
| `MemoryWriteTool` (`memory_write`) | the reasoner's first **write-capable** variant — `add` / `update` / `supersede` / `delete` an entry in the self-maintained `MEMORY.md` |
| `MemorySearchTool` (`memory_search`) | read-only query over the archival memory log |
| `DecomposeMissionTool` (`decompose_mission`) | write the deterministic `MissionState` task queue — populate/replace it, or flat-splice a blocked task into finer subtasks (`subdivide_active`) |

---

## Playbooks, memory & missions

- **Playbooks (`kind: playbook`).** At palette-seed time the reasoner gathers
  installed, capability-matched playbook rSkills, reads their `PLAYBOOK.md`
  bodies, and appends a `## PLAYBOOKS` section to the system prompt so the LLM
  follows the matching decision procedure. Playbooks are `role: s2` content,
  never in the ExecuteRskill palette; every motion still crosses
  `execute_rskill` + the C++ safety kernel. Six ship in-tree:
  `decompose-mission`, `verify-outcome`, `clarify-ambiguity`,
  `preflight-reach`, `stage-for-manipulation`, `find-object`.
- **Self-maintained `MEMORY.md`.** A persistent semantic memory
  (`MemoryStore` / `MemoryEntry`) the reasoner reads each tick and edits through
  `memory_write`, with `consolidate()` (drop duplicates) and a
  `to_context_block(cap=N)` render that bounds the always-on `## MEMORY` block on
  a long-running robot. Loaded at deploy time via `openral deploy sim/run
  --memory-dir` (alongside `scene_graph.json`, the 2D nav map and — when the file is
  present — the world-state object memory's `object_memory.json`, whose objects a
  restart restores as uncertain).
- **Sequential missions.** The operator goal seeds a single-task
  `MissionState`; the LLM decomposes it into the ordered queue via
  `decompose_mission` with at most one `active` (or `verifying`) `TaskState`.
  The queue advances only when the active task passes the reward/critic gate,
  rendered as a `## MISSION` ledger each tick.
  `DecomposeMissionTool` + `MissionState.subdivide_active` flat-splice a blocked
  task into finer subtasks on replan, bounded by `DEFAULT_MAX_SUBDIVIDE_DEPTH`
  before human-handoff.

---

## Node behaviour

Rules the ROS node applies on top of the core (parameters and wiring are in the [`openral_reasoner_ros` README](https://github.com/OpenRAL/openral/blob/master/packages/openral_reasoner_ros/README.md)).

- **Retry cap.** It is keyed on the identical tool call (same tool and arguments): a healthy navigate, pick, place sequence never trips it, a verbatim repeat does. After a capped streak, unchanged-context ticks are held before the LLM call (`retry_cap_hold`) until new context arrives.
- **Stale plans.** An `execute_rskill` or `decompose_mission` planned for a task that ended while its LLM call was in flight is not sent; a `not sent` line in `## EXECUTION` says so.
- **Mission prompts.** An operator prompt rebuilds the mission only when none is in progress. Mid-flight it is guidance (after a stop see above), unless `metadata_json` has `{"new_goal": true}` (`openral prompt --new-goal`) or the text begins with "new goal:". A plain "continue" (as after a stop, above) never starts or replaces a mission, so one that arrives twice or late changes none; with no unfinished mission the reasoner answers "Nothing to continue: tell me the task." and does nothing, unless it had asked you something: then the model reads "continue" as your answer. The next prompt is also a new goal when the last task succeeded with no verifier and nothing is queued, until the reasoner itself asks the operator a question.
- **Completion without a verifier.** A task normally completes on a reward or VLM verdict. A wrapped ROS rSkill with `ros_integration.completes_task_on_success: true` (the Nav2 skill) completes it when its goal succeeds, unless the goal was sent with `final_step: false`.
- **Attempt caps.** `TaskState.failures` counts failed dispatches (aborted, cancelled on patience, or scored not done by the reward gate) against `DEFAULT_MAX_ATTEMPTS` (3). A success nobody can judge is not a failure. `TaskState.attempts` counts dispatches of any outcome against `DEFAULT_MAX_TASK_DISPATCHES` (10), checked before each goal is sent. Either cap abandons through the usual path: one subdivision offer, then handoff. The dashboard's `reasoner.mission_json` carries `failures`, `attempts` and `max_dispatches`.
- **Task outcome.** When the runner's result names a source, the `## EXECUTION` line carries `task_outcome=<succeeded|failed|unknown> (<source>): <reason>`, so a run that missed its deadline with the object placed reads differently from one that never grasped it.
- **Grasp and place targets.** `ExecuteRskillTool` takes an optional `grasp_target` (`label`, `object_id?`, `contact_links`) and `place_target` (a hint, normally unset). The reasoner names; perception grounds; the HAL producers measure. A grasp target grounds into a `GraspDeclaration` whose `contact_links` are all gripper links of one hand and whose `search_box` comes from the recalled memory node or the one live lifted detection carrying the label, padded by `grasp_target_voxel_m` + `grasp_target_extrinsic_error_m`. It never carries a `region`. A target that grounds to nothing, to several instances without an `object_id`, or to a box outside the base frame refuses the dispatch: no goal is sent and the LLM is told to disambiguate. Naming a target arms nothing: the runner strips any region and the kernel trusts only the measured one.
- **Object tracking.** With tracking on, declarations also carry `ObjectQuery`s for the Layer-2 tracker, and an ambiguous label grounds as one `count="all"` query instead of being refused. A manipulation skill must then name a `grasp_target` (the runner refuses the goal otherwise, as `ROSReasonerInvalidPlan`, and the skill stays in the palette). The deploy passes the scene hand as `grasp_contact_links`, so the LLM never guesses which hand a policy grasps with. The padded box is the whole match tolerance: a recalled node further off than the padding stays unmatched and the reasoner looks again.
- **Detector failures.** A missing service, failed request or non-empty `failure_reason` on `locate_in_view` produces a prompt that says visibility is unknown and counts against the bounded locate budget. Only a completed `found=false` reply reads "not visible".
- **Collision evidence.** Typed collision evidence on `/openral/failure/safety` keeps the kernel's link and object ids, the signed distance and whether the check was measured or predicted. A predicted collision is not a measured contact. A voxel's coordinates render as `cell_center_m[<base_frame>]` and `grid_origin_m[<base_frame>]`.

---

## Tool palette & gating

The palette ([`openral_reasoner.palette.ToolPalette`](https://github.com/OpenRAL/openral/blob/master/python/reasoner/src/openral_reasoner/palette.py))
is built at `on_configure` and **rebuilt on `/openral/skill_registry_changed`**
(`std_msgs/Empty`; the deploy launch fires it once a late action server such as
Nav2's `/navigate_to_pose` appears; `openral rskill install` does not publish it, so
after installing a skill on a running robot, publish the topic or restart the deploy).
`build_tool_palette()` filters
installed rSkills by:

- `RobotCapabilities` flags (`capabilities_required` ⊆ robot capabilities),
- embodiment-tag intersection (`embodiment_tags`),
- `kind in EXECUTE_RSKILL_KINDS` (policies and wrapped ROS servers — the same set the
  runner dispatches; detectors surface as coverage / `locate_in_view` options, and
  segmenters and the S2 kinds `vlm` / `reward` / `playbook` get no actuating tool),
- license posture (commercial-deployment gate).

The LLM sees one tool per skill (`execute_rskill__<slug>`) with a real description
+ action/object/scene discriminators, not one opaque tool with an enum. Continuous
detectors are surfaced as `continuous_detectors` so the LLM knows what is already
tracked and reaches for `locate_in_view` only outside that coverage.

The palette is closed: the LLM cannot dispatch a skill that isn't installed,
capability-matched, and licensed. The licence rule is the runner's own
(`openral_core.license_blocks_loading`): with `OPENRAL_COMMERCIAL_DEPLOYMENT=1` a
skill or detector whose license is non-commercial, Llama 2, proprietary or unknown is not offered unless
`OPENRAL_ALLOW_NONCOMMERCIAL=1`.

**The robot's rSkill set.** A robot that declares a set (`OPENRAL_RSKILLS`, the robot's
rSkill list on openral.com, applied as an account setting) gets a palette of exactly that
set after the filters above and the runtime ones (wrapped-ROS server up, state contract /
`/openral/policy_state`, import deps), whatever else is installed. Without a set, every
installed rSkill that fits is admitted. The set is not declared in the robot manifest or the
deploy scene: a sim or offline robot sets `OPENRAL_RSKILLS` in its environment.

**Retired rSkills.** A permanent failure (`FAILURE_CONFIG_ERROR`,
`FAILURE_CAPABILITY_MISMATCH`, or the runner's `gpu_out_of_memory` evidence) retires the
skill: the reasoner keeps it in a retired set (id → reason) that every palette build leaves
out, so a re-seed — configure, `/openral/skill_registry_changed`, `/openral/policy_state`
gaining or losing its publisher — does not bring it back. One exception:
`/openral/skill_registry_changed` says the installed rSkills or their weights changed, so it
lifts the `FAILURE_CONFIG_ERROR` retirements (the runner also reports a wrapped-ROS server
that is not up yet, such as a restarting Nav2, as a config error); an out-of-memory or a
capability retirement stays. The operator lifts every retirement with

```bash
ros2 service call /openral/readmit_rskills std_srvs/srv/Trigger
```

which re-seeds the palette and wakes the reasoner with an event tick, as an operator prompt
does (it also ends a `wait until=operator`); if the palette cannot be rebuilt the call
fails and the skills stay retired. A new deploy starts with none retired. The dashboard's
`skill:<id>` actions leave retired skills out too. When a set is declared or something is
retired, the LLM context carries a `## RSKILLS` section: the set, the admitted skills, and
each retired skill with its reason.

---

## Reasoner model selection

Selection is model-first (ADR-0088): `OPENRAL_REASONER_MODEL` names an entry of
`openral_core.REASONER_MODELS` and the orthogonal `OPENRAL_REASONER_ENDPOINT`
overrides where it runs. The library has no default.

```bash
export OPENRAL_REASONER_MODEL=gpt-5.5
export OPENRAL_REASONER_API_KEY=sk-...
```

The registry has 39 entries in two tiers:

| Tier | Models | Meaning |
|---|---|---|
| Measured (9) | `claude-opus-4-8`, `claude-opus-5-5`, `claude-sonnet-5-5`, `claude-haiku-5-5`, `gpt-5.5`, `gpt-5.6`, `cosmos3-edge`, `qwen3.5-4b`, `qwen3.5-9b` | cleared OpenRAL's robotics tool-calling contract |
| Unmeasured (30) | 16 `*-openrouter` (OpenRouter key), 14 `*-cloud` (ollama.com key) | offered on declared tools + vision capability; the client logs `reasoner.model.unmeasured` and `openral doctor` warns |

`OPENRAL_REASONER_ENDPOINT` also takes a named endpoint (`anthropic`, `openai`,
`openrouter`, `trustedrouter`, `gemini`, `xai`, `deepseek`, `huggingface`, `ollama`,
`ollama_cloud`, `vllm`) carrying its own base URL, dialect, auth and
`tool_choice` quirk. An uncurated model id needs an explicit endpoint and dialect
and emits a warning.

Models that refuse forced tool use (the Claude 5 generation 400s on `tool_choice`
`any`) run `tool_choice: auto`: a prose reply is nudged once, then fed back as an
invalid plan. Any other model whose 400 refuses forced tool use is downgraded to
`auto` at runtime (`reasoner.tool_choice_downgraded`).

Per-model timeouts, token budgets, the dialect rule and what `openral doctor`'s
`Reasoner LLM` row checks:
[`openral_reasoner_ros` README](https://github.com/OpenRAL/openral/blob/master/packages/openral_reasoner_ros/README.md#reasoner-model-registry).

---

## System prompt & context

At `on_configure`, `resolve_reasoner_system_prompt(...)` composes the prompt in
two parts:

1. **Base brief** — `DEFAULT_SYSTEM_PROMPT` (robot-agnostic operating brief:
   one-tool-per-tick, faithful goal adherence, locate-before-manipulate,
   navigate-to-approach, observe-but-never-bypass safety), overridable via
   `OPENRAL_REASONER_SYSTEM_PROMPT`.
2. **`## THIS ROBOT` block** — rendered from the active `RobotCapabilities`
   (embodiment tags, whether it can locomote — which gates the navigate-to-approach
   rule — manipulation/sensing hardware, payload, control modes).

Each tick the `ContextRenderer` assembles the per-tick situation report from the
subscribed topics: **world state** (`/openral/world_state_slow`, 5 Hz),
**failures** (the `/openral/failure/*` bus), **perception** events, and pending
**operator prompts**. The reasoner does **not** read pixels directly — vision
reaches it through the perception tools (`query_scene`, `query_task_progress`,
`locate_in_view`) and the GStreamer perception bus.

---

## Bounded replanning

`ReasonerCore` enforces a **per-kind retry cap** (`retry_cap_per_kind`, default 3):
consecutive selections of the same tool kind beyond the cap are suppressed for one
tick with `suppressed_reason="retry_cap"`. The streak resets when context shifts
materially (new operator prompt, palette refresh). This is the concrete gate that
ships; the broader ladder (retry → param-tweak → substitute-skill → goal-replan →
human-handoff, CLAUDE.md §3) is partially realized — the substitute/replan rungs
are still being built out.

The param-tweak rung gets a crisp input for the most common manipulation failure, a
missed grasp: the HAL publishes `KIND_GRASP_OUTCOME` on
`/openral/failure/hal` when a gripper close ends without an ATTACH, and
`ContextRenderer` renders one `[grasp_miss] hand=<jaw link> target=<id>` line per hand
in `## EXECUTION` with a `reflect_on_grasp_miss` hint naming the levers `execute_rskill`
already has (a re-grounded `grasp_target.object_id`, the other hand via
`grasp_target.contact_links`, a different skill). An `attach` for that hand clears it:
its own ATTACH, or another hand attaching the same target. The HAL counts the run per hand
and per target. The core still sequences nothing on it: per-target miss counting in
`ReasonerCore` and the
substitute / goal-replan escalation are deferred until trials show whether the LLM's
own re-dispatch recovers.

---

## Observability

Every `ReasonerCore.tick` opens an OTel span `reasoner.tick` carrying the tick
index, model, tool, trigger, tier, suppressed reason, error kind, LLM latency,
in-flight skill and the model's rationale (capped at 500 chars, stamped only when
the OTLP endpoint is on the deployer's own network or
`OPENRAL_TELEMETRY_TEXT_CONSENT=1`). Ticks suppressed before a span opens
(`min_interval`, `retry_cap_hold`, `mission_finished`, `heartbeat_idle`) appear
only on the returned `ReasonerTickResult`. The attribute table is in the
[`openral_reasoner_ros` README](https://github.com/OpenRAL/openral/blob/master/packages/openral_reasoner_ros/README.md);
the dashboard folds the same fields into `topics.reasoner.detail`. The captured
`traceparent` rides on outbound `emit_prompt` payloads so the bag-to-OTel
correlator can join a prompt to the tick that produced it.

---

## Running it

```bash
just ros2-build
source install/setup.bash

export OPENRAL_REASONER_MODEL=claude-opus-4-8
export OPENRAL_REASONER_API_KEY=sk-ant-...

ros2 run openral_reasoner_ros reasoner_node   # simulation: --ros-args -p hal_mode:=sim
ros2 lifecycle set /openral_reasoner configure
ros2 lifecycle set /openral_reasoner activate
```

In practice the reasoner comes up as part of the deploy graph
(`openral deploy sim` / `openral deploy run`), which wires it alongside the HAL,
safety, world-state, and perception nodes.

---

## See also

- [Reasoner Design & Decisions](reasoner-design.md) — the why behind every mechanism on this page.
- [`openral_reasoner_ros` README](https://github.com/OpenRAL/openral/blob/master/packages/openral_reasoner_ros/README.md) — full ROS wrapper contract, provider presets, baseline LLM configs.
- Private decision log (`OpenRAL/management`): ADR-0018 (reasoner + supervisor
  graph), ADR-0025 (reasoner-managed background services), ADR-0039 (LLM task
  planning & active search), ADR-0072 (playbooks + self-maintained memory),
  ADR-0073 (success gating + task queue), ADR-0088 (model registry).
- [rSkills reference](rskills.md) — the `kind: detector` / `vlm` / `reward` / `ros_action` / `playbook` skills the reasoner reads and dispatches.
