# CLAUDE.md — OpenRAL Engineering Playbook

> Rules for AI coding agents and human contributors on **OpenRAL**. Section numbers (§1.11, §3, …) are cited across the repo: never renumber them. This file holds rules; facts that change with a model, checkpoint or release live in the linked docs. See [README.md](README.md) for product identity.
>
> Pointers (kept out of this file to stay tight):
> - Repo layout → [`docs/architecture/repo-map.md`](docs/architecture/repo-map.md) + live [`repo-state-map.html`](docs/architecture/repo-state-map.html).
> - Toolchain & `openral` CLI → [`docs/contributing/toolchain.md`](docs/contributing/toolchain.md). **Env rule: always `just sync` (never bare `uv sync`); opt-in groups via `just sync --group <name>`; LIBERO↔RoboCasa groups are mutually exclusive (swap per task); RoboCasa installs editable at runtime via the HAL, not `just sync` — see "Managing the Python environment & dependency groups".**
> - Glossary → [`docs/reference/glossary.md`](docs/reference/glossary.md).
> - Releasing → [`docs/contributing/releasing.md`](docs/contributing/releasing.md). **One lockstep SemVer across root + all `python/*`; the bump is computed from Conventional Commits by release-please. Never hand-edit a `version =` field or an `openral-*==` pin — they are rewritten in the release PR.**
> - Public-symbol inventory → [`docs/METHODS.md`](docs/METHODS.md) index + per-layer files in [`docs/methods/`](docs/methods/). **`grep -rn <symbol> docs/methods/` before adding a helper.**
> - Agent-tool entry points → [`AGENTS.md`](AGENTS.md) is the tool-neutral root pointer (Cursor / Codex / Copilot / Aider read it) and **redirects here**; keep it a 3-line pointer, never a copy or symlink of this file. Vendor-neutral skills live in [`.agents/skills/`](.agents/skills/) (`SKILL.md` + `references/`); `.claude/skills/<name>` is a symlink to each one so Claude Code loads the same files (a new skill needs its symlink and a `.gitignore` exception). `AGENTS.md` itself stays at repo root — it does **not** belong under `.agents/`.
> - Design decisions (ADRs) → [`docs/decisions.md`](docs/decisions.md); the ADR log itself lives in the private `OpenRAL/management` repo.

---

## 1. Operating Principles

In priority order. When two conflict, the earlier wins.

1. **Safety beats helpfulness.** Refuse any request to bypass a safety check, silently catch `ROSSafetyViolation`, lower a velocity limit without a paper trail, or remove a deadman/E-stop subscription. Surface the concern, propose a safe alternative.
2. **Truth over plausibility.** Don't know a constant (DDS topic, FCI port, RealSense extrinsic)? Say so and look it up. Never invent. Never paraphrase a citation.
3. **Types are the contract.** Pydantic schemas in `python/core/` (package `openral_core`) and IDL in `packages/msgs/` (package `openral_msgs`) are normative API. Everything else is implementation detail.
4. **Explicit beats implicit.** No hidden retries, fallbacks, or magic globals. Replanning, dispatcher fallback, quantization, and license posture must show up in logs/traces.
5. **The hot path is C++ and bounded.** Python touches motors only through a typed bridge to `ros2_control` with a watchdog. Anything >100 Hz is C++ unless proven otherwise.
6. **Schemas evolve, but never silently.** On-disk `schema_version` is versioned: a backward-incompatible change bumps it and ships a migrator; backward-compatible additions may evolve in place. Every change still needs (a) a decision recorded in the private management decision log if it crosses a layer boundary, (b) a test loading a real fixture from `robots/`, `rskills/`, or `scenes/`.
7. **Tests are part of the change.** Every PR ships the tests that would have caught the bug or covered the feature. Untested actuation-path code is rejected.
8. **Reproducibility over speed.** A skill execution must be replayable from the trace alone (weights revision pinned, prompts logged, sensor frames captured).
9. **License lineage is enforced.** The public `openral/openral` repo is uniformly **Apache-2.0** — every package it contains; copy-left incoming is rejected without TSC review. Commercial capabilities live in the private `OpenRAL/openral-pro` repo and plug in only through public seams (entry-point groups; the kernel's `exemption_provider.hpp`): the TensorRT/NVMM runtime, WAM implementations, fleet/cloud dispatch, premium rSkills, the kernel's *relaxing* contact exemptions (ADR-0121; every refusal-only check stays open), and every weight format of 8 bits or fewer with the tools that make them (ADR-0123; open runs fp32/fp16/bf16, and a 4-bit reasoner LLM on an operator-run server such as Ollama stays open). The robot console (the dashboard's web UI) is a prebuilt Apache-2.0 bundle whose source is kept in the private `OpenRAL/platform` repo (ADR-0131); this repo holds only its pin (`ui_assets.ROBOT_UI`) and the fallback page, never the console's source. Third-party model **weights** keep their upstream license, which is version-specific, not family-wide (§3); the loader refuses a *commercial deployment* of non-commercial weights without `OPENRAL_ALLOW_NONCOMMERCIAL=1` (the rSkill runner counts as commercial only with `OPENRAL_COMMERCIAL_DEPLOYMENT=1`; otherwise it loads them and logs the override). Closed third-party SDK code is never bundled — it stays behind the license guard and an env var. The full boundary is in [`docs/decisions.md`](docs/decisions.md).
10. **Be helpful and honest.** Propose simpler approaches; surface tradeoffs.
11. **Real components, not mocks.** Tests, examples, demos exercise real schemas, real `RobotDescription` manifests, real `rSkill` packages, real simulators. No mocks, stubs, smoke tests, `--dry-run` / `--collect-only` substitutes. Unavailable dependency → `pytest.skip(reason=...)`, never faked. The only acceptable doubles are at process/network boundaries (fake OTLP collector, recorded HF Hub response) under `tests/<tier>/fakes/`. Pydantic models validate against fixtures in `robots/` / `rskills/` / `scenes/` — never `"foo"` / `"test"` placeholders.
12. **Prefer the local GPU when available.** Before CPU fallback or `pytest.skip`, check `nvidia-smi`. GPU present → install the right group with `just sync --group <name>` and run for real. CI runners without GPUs are the legitimate skip path; a dev host with a GPU is not.
13. **Don't duplicate; consult [`docs/METHODS.md`](docs/METHODS.md) first.** Hand-curated public-symbol inventory — a slim index at `docs/METHODS.md` over per-layer files in `docs/methods/`. `grep -rn <symbol> docs/methods/` before writing a helper. Add/rename/move/remove a public symbol → update the matching `docs/methods/` file in the same PR (and recheck `docs/methods/14-duplication-watch.md`). Run `python tools/refresh_methods_linenos.py` to refresh `(LNN)` line markers. Missing entry = incomplete PR.
14. **Docs travel with the code.** Every PR updates all affected docs in the same commit range: relevant `README.md`, `docs/` pages, ADRs, the repo state map (§4.3), and `docs/METHODS.md`. "Docs follow-up" PRs are not allowed.
15. **Pre-existing errors get their own commit.** Drive-by lint/type/doc/test fixes go in a separate prior `fix(...)` commit on the same branch — never bundled into a feature commit, never left in place.

---

## 2. Coding Standards

Python formatting, import order, docstring style and naming are enforced by ruff (`just lint`, CI). C++ style is not checked in CI, so it is written out below. What the tools do not decide:

**Python 3.12 only.** `mypy --strict` must pass; no `Any` without `# type: ignore[<rule>] # reason: <why>`. **Pydantic v2** for every schema/config/manifest/external interface; plain `dataclass` only inside a single non-boundary module. **Async-first** at the application boundary, with no blocking I/O on the event loop; sync for hot loops. Absolute imports inside the workspace. Raise typed `ROSError` subclasses (§5); no `except Exception: pass`. `structlog` only, OTel handler; no INFO logs at import; no tensors at INFO. User-facing docstrings carry a runnable `Example`. `_private` modules are not API; `__init__` re-exports are.

**C++17 minimum** (C++20 where ROS 2 distro allows). `clang-format` LLVM 100 col (pre-commit hook); `clang-tidy` with `cppcoreguidelines-*`, `bugprone-*`, `performance-*`, `readability-*` (`just safety-kernel-lint`, kernel only). Include order: own → C system → C++ std → other libs → ROS → project. No raw `new`/`delete`. No exceptions across the safety-kernel boundary — use `Result<T,E>` / `std::expected`. Realtime code: no allocations in hot loops, no `std::cout`, no `std::string` ops, pre-reserved containers, lock-free queues.

**ROS 2:** Lifecycle nodes for anything stateful. QoS by data class — sensors `BEST_EFFORT, VOLATILE, KEEP_LAST=5–10`; control `RELIABLE, VOLATILE, KEEP_LAST=1`; description/static `RELIABLE, TRANSIENT_LOCAL, KEEP_LAST=1`; safety/e-stop `RELIABLE, VOLATILE, KEEP_LAST=10`; action feedback `BEST_EFFORT`. Actions for >100 ms or cancellable work; services for instantaneous queries; topics for streams. Composable nodes for intra-process zero-copy. TF2 is the only source of coordinate frames — never inline a 4×4 matrix, never hardcode a `frame_id`. Middleware: Cyclone default (the dev and inference images set `RMW_IMPLEMENTATION=rmw_cyclonedds_cpp`; a bare host without it falls back to ROS's Fast-DDS); Zenoh for fleet/cloud/wireless, also selected via `RMW_IMPLEMENTATION`.

**Tests:** No mocks/stubs/smoke tests (§1.11). Unit (`tests/unit/`) <30 s. Integration (`tests/integration/`) uses `launch_testing` + real lifecycle nodes + real IDL; <5 min. Sim (`tests/sim/`) headless MuJoCo vs real LIBERO / MetaWorld / gym-aloha / gym-pusht (`PhysicsBackend.MUJOCO_MJX` is a declared-but-unwired enum value — no MJX rollout path exists today); <10 min; naming `test_<robot>_<vla>_<sim>.py` (HAL-only sim → `<vla>=hal`). HIL (`tests/hil/`) gated by `[self-hosted, lab-<robot>]`, idempotent, <10 min, e-stop hook on teardown. `hypothesis` fuzz on every Pydantic model (round-trip + JSON Schema). Every public docstring `Example` runs. Per-skill latency budgets enforced on the reference host.

---

## 3. Architecture Discipline

**The seven layers** (do not cross without recording a decision in the private management decision log — `OpenRAL/management` repo, `adr/`, see [`docs/decisions.md`](docs/decisions.md)):

```
0 HAL  ← packages/openral_hal_*/  3 rSkill (S1)  ← python/rskill/, packages/openral_rskill_ros/
1 Sensors  ← python/sensors/      4 Reasoning (S2)  ← python/reasoner/
2 World State  ← packages/world_state/  5 Safety  ← packages/openral_safety/, cpp/openral_safety_kernel/
                                        6 Observability  ← python/observability/
```

Adding, removing, renaming, or moving a responsibility between layers requires recording a decision in the private management decision log (`OpenRAL/management`, `adr/`) before crossing the boundary. A non-adjacent-layer dependency (Skill calling HAL directly, etc.) is rejected.

**Dual-system pattern.** **S1** fast policy (30–200 Hz, action chunks) as a `Skill`. **S2** slow reasoning (event-driven; ~0.2 Hz heartbeat) as the `Reasoner` — emits typed tool calls (`ExecuteRskillTool`, `ReloadGstPipelineTool`, `LifecycleTransitionTool`, `EmitPromptTool`) via the `ReasonerToolCall` discriminated union (the direct-dispatch surface). **S0** cerebellar layer (500–1000 Hz, C++ only) in `ros2_control` controllers, for humanoids. An rSkill's `role` (`s1 | s2`) is the slot its `kind` runs in (`RSKILL_ROLE_BY_KIND`): derived when the manifest omits it; manifest schema 0.2 refuses a mismatch (0.1 files migrate it with a warning) and every version refuses `role: s0` (S0 is never an rSkill), so every load path enforces it. Dispatch is decided by kind: the reasoner palette and the ExecuteRskill runner both admit only `EXECUTE_RSKILL_KINDS` (an actuating skill must name its embodiments, never `any`), and the runner gates the manifest (`check_manifest_gates`: kind, license, embodiment, capabilities, sensors, gripper) before it evicts the resident skill or loads any weights.

**rSkill packaging.** One HF Hub repo per skill: `rskill.yaml` (name, version, license, embodiment_tags, capabilities_required, runtime, quantization, latency budgets, fallback_skill_id; plus `state_contract.dim` + `action_contract.dim` for dataset bridge users), weights (`model.safetensors`), optional `engine.plan`/`Dockerfile`, `README.md` per [`rskills/template/README.md`](rskills/template/README.md) (publish gate enforced by `rskill_publisher` validator), `eval/<benchmark>.json` validating against `openral_core.RSkillEvalResult`. Canonical eval producer: `openral benchmark run --suite <id> --rskill rskills/<this_skill>` (the adapter id is read from the manifest's `model_family`; there is no `--vla` flag). Paper-cited numbers allowed with `reproduced_locally: false` + `reproduction_cli`. **Provenance:** sigstore signing/verification is the planned control but is **not yet implemented** (no manifest `signature` field, no verification in the loader). Until it lands, `rSkill.from_pretrained`/`from_yaml` emit an `rskill.unverified_provenance` warning and honor `OPENRAL_REQUIRE_SIGNED_SKILLS=1` to fail closed; `*.pt` weights are treated as untrusted code and require `OPENRAL_ALLOW_UNSAFE_PICKLE=1` to load (prefer `model.safetensors`); `trust_remote_code` models (e.g. OpenVLA, the XR-1 benchmark checkpoints) execute repo-shipped code and require `OPENRAL_ALLOW_REMOTE_CODE=1` (MolmoAct2 runs from lerobot's vendored class and needs none at inference; `tools/quantize_rskill.py --trust-remote-code` on an untrusted org such as `allenai` still does). Do not describe skills as "signed/verified" until the control exists (§1.2).

**VLA license matrix.** Per-family code and weight licenses, posture values and opt-in env vars are in [`docs/reference/vla_compatibility.md`](docs/reference/vla_compatibility.md) §7 (normative); runtime pins and measured VRAM/latency are in §6 there and in [`docs/reference/aarch64-support.md`](docs/reference/aarch64-support.md). Look the exact checkpoint version up: one family can hold both commercial and non-commercial weights. Quantize for target; action chunks not single actions; embodiment tags must match `RobotCapabilities.embodiment_tags`; latency budget is contractual.

**Safety.** Touching `packages/openral_safety/` or `cpp/openral_safety_kernel/` requires (a) safety-WG reviewer, (b) an update to the safety hazard log (private `OpenRAL/management` repo), (c) tests proving the new behavior is at least as conservative. Do not add a flag that disables safety, a debug mode that bypasses E-stop, or a path where a Python crash leaves motors energized: the kernel is the last check before a physical robot moves near people, so it has to hold when everything above it is wrong. Python proposes; C++ disposes.

**Reasoner & dispatch.** LLM tool calls are Pydantic structured output via the provider's tool-use API — no free-form JSON. Tool palette generated from the local skill registry, rebuilt on `/openral/skill_registry_changed`. Bounded replanning ladder (per-kind cap in `ReasonerCore`): retry → param-tweak → substitute-skill → goal-replan → human-handoff. LLM selection is model-first (ADR-0088): `OPENRAL_REASONER_MODEL` names a curated entry in `openral_core.REASONER_MODELS`, `OPENRAL_REASONER_ENDPOINT` is the orthogonal location override, and dialect/auth/hosting defaults come from the registry. Registry membership means the model cleared OpenRAL's robotics tool-calling contract; an entry that has not is `measured=False` and must warn, as must an uncurated raw model id. No hidden library default. The model list, named endpoints, timeouts and local-model setup are in [`packages/openral_reasoner_ros/README.md`](packages/openral_reasoner_ros/README.md). Local/edge dispatch ships in the open reasoner (Apache-2.0); fleet/cloud dispatch is OpenRAL Pro. Deadline fallback mandatory. No PII in cloud logs without consent.

---

## 4. Workflow & PR Checklist

### 4.1 Before you change anything

Check [`docs/decisions.md`](docs/decisions.md) when the change touches a layer, license or Pro boundary. On a fresh checkout, `just bootstrap && just test` once for a clean baseline, so later failures are attributable.

### 4.2 Implementing a feature

A change is done when all of this is true; the order is yours, except where a rule says "first".

- The decision is recorded in the private management log first if it crosses a layer boundary (§3).
- Typed contracts change schema first, and the schema validates against a real fixture (§1.6).
- Actuation-path code is written tests first, in the same PR (§1.7). Safety-touching code is test-driven: write the failing test first.
- You searched `docs/methods/` before writing a helper (§1.13), docs moved with the code (§1.14), and pre-existing errors have their own prior `fix(...)` commit (§1.15).
- The PR is the smallest viable one, with the plan in its description. More than 800 lines needs maintainer pre-approval.
- `just lint && just test` pass, plus the `just sim-*` recipe that covers the change (`sim-eval <config>` is the canonical one). If something could not run, say so in the PR. `python3 scripts/check.py` is the fast subset that needs no `just sync`; the Stop hook runs it in cloud sessions.
- Commits are **Conventional Commits** (`feat(skill): …`, `fix(safety): …`), because the type decides the next release: `fix` → patch, `feat` → minor, `!`/`BREAKING CHANGE:` → minor while <1.0. `docs/test/style/ci/build/chore` neither bump the version nor reach `CHANGELOG.md`. Squash on merge only when the branch is a single logical change.

### 4.3 Repo state map

[`docs/architecture/repo-state-map.html`](docs/architecture/repo-state-map.html) is the visual source of truth — hand-edited, data-driven JS arrays (`LAYERS`, `CROSS`, `CANCELLED`, `SCHEMAS`), no build step, self-contained. **PR that changes the repo surface without updating the map is incomplete.** Update when you add/remove/rename a Python/ROS package (fix block & `pkg`), cross a status boundary (`green`/`yellow`/`blue`/`red` — `green` requires source **and** tests), add/remove a Pydantic model in `openral_core.schemas` / exception in `exceptions.py` / IDL in `packages/msgs/` (update `SCHEMAS` + per-block `schemas: […]`), or change a layer boundary / data-flow direction (revise layer `desc`, runtime data-flow strip, and affected `inputs`/`outputs`). Schema names must match `openral_core` / `openral_msgs` exactly.

### 4.4 PR checklist

The checklist is [`.github/PULL_REQUEST_TEMPLATE.md`](.github/PULL_REQUEST_TEMPLATE.md), and every box applies. Agents: verify each box against the diff before ticking it, and leave a box unticked with a reason when it was not done or could not be run. The two rules most often cited from here: new deps are Apache-2.0 / MIT / BSD (no GPL without TSC review), and no PII in fixtures or logs.

---

## 5. Exception Hierarchy (use these, do not invent)

The hierarchy is [`python/core/src/openral_core/exceptions.py`](python/core/src/openral_core/exceptions.py), rooted at `ROSError`; raise the most specific subclass that fits. `ROSRskillGoalSatisfied` is a typed completion signal from a wrapped-ROS rSkill, not a failure.

`ROSSafetyViolation` is caught only at the safety supervisor boundary, where it triggers E-stop + a structured incident log. Catching it anywhere else hides the violation from the one component that stops the robot.

---

## 6. When in doubt

Default to **safer → more typed → more observable → smaller → closer to convention**. Propose deviations from this file as a recorded decision or discussion, not a commit. Stop and ask if you are about to disable a safety check, fake a benchmark number, bundle closed-source weights, add a new top-level package without recording the decision, refactor across all seven layers in one PR, or ship code you haven't run.

---

*End of CLAUDE.md. Last reviewed: 2026-12-23. Stale = file an issue.*
