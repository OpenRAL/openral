# benchmarks/

Reproducible benchmark **suites** for `OpenRAL` rSkills.

Each YAML here is a **bare list of `openral_core.BenchmarkScene`s** at the YAML
root. A suite **aggregates** N scene rollouts under uniform protocol
invariants; the suite id is the filename stem (`benchmarks/libero_spatial.yaml`
→ `"libero_spatial"`). The rSkill (VLA) is the **only** free axis, supplied at
the CLI: `uv run openral benchmark run --suite <id> --rskill <name>`.

The sibling [`scenes/`](../scenes/) instead holds the three scene tiers
(`DeployScene` / `SimScene` / `BenchmarkScene`) for single-rollout commands
(`openral deploy sim`, `openral sim run`, `openral benchmark scene`).

## Schema

`openral_core.load_benchmark_suite(path)` loads a suite YAML and returns
`list[BenchmarkScene]`. Per-scene Pydantic validation runs at load time;
suite-level invariants are enforced separately by
`openral_core.raise_on_invalid_suite(scenes, suite_id=...)` so callers can also
validate in-memory suites. Both live in `python/core/src/openral_core/loaders.py`.

Suite invariants (`raise_on_invalid_suite`):

- The scene list is non-empty.
- Every `scenes[i].robot_id` is the same non-`None` value.
- Every `scenes[i].n_episodes` and `scenes[i].seed` are uniform across the suite.
- Every `scenes[i].metadata` (the full `BenchmarkMetadata` block: `paper`,
  `honest_scope`, optional `display_name` + `simulator`) is byte-identical.
- Every `scenes[i].task.id` is unique.

Per-scene `task.success_key` and `task.max_steps` MAY differ (e.g. ManiSkill3
shares one suite across `PickCube-v1` and `StackCube-v1` with different step
budgets).

The old `{id, tasks, metadata}` wrapper around `BenchmarkSpec` is rejected with
a message pointing at the bare-list format. Use YAML anchors (`&scene` /
`<<: *scene`) to keep per-scene fields DRY; see
[`libero_spatial.yaml`](libero_spatial.yaml).

## Catalogue

| Suite YAML | Robot | Scene | Tasks | Per-scene `n_episodes` | `success_key` | `max_steps` | Total rollouts |
|---|---|---|---|---|---|---|---|
| `libero_spatial.yaml`     | franka_panda   | libero_spatial (MuJoCo)         | 10 | 50 | `is_success` | 220 | 500 |
| `libero_object.yaml`      | franka_panda   | libero_object (MuJoCo)          | 10 | 50 | `is_success` | 280 | 500 |
| `libero_goal.yaml`        | franka_panda   | libero_goal (MuJoCo)            | 10 | 50 | `is_success` | 300 | 500 |
| `libero_10.yaml`          | franka_panda   | libero_10 / LIBERO-Long (MuJoCo) | 10 | 50 | `is_success` | 520 | 500 |
| `metaworld_mt10.yaml`     | sawyer         | metaworld (MuJoCo via lerobot)  | 10 | 10 | `success`    | 500 | 100 |
| `metaworld_mt50.yaml`     | sawyer         | metaworld (MuJoCo via lerobot)  | 50 |  5 | `success`    | 500 | 250 |
| `aloha.yaml`              | aloha_bimanual | aloha_transfer_cube + aloha_insertion (gym-aloha) |  2 | 50 | `is_success` | 400 | 100 |
| `pusht.yaml`              | pusht_2d       | pusht (gym-pusht pymunk)        |  1 | 50 | `is_success` | 300 |  50 |
| `maniskill3_panda.yaml`            | franka_panda   | maniskill3 — Panda tabletop, 7 tasks (SAPIEN, GPU)                      |  7 | 100 | `is_success` | 50–200 | 700 |
| `simpler_env_widowx.yaml`          | widowx         | simpler_env / Bridge V2 (SAPIEN via ManiSkill)                          |  4 |  5 | `success`    |  60 |  20 |
| `robocasa_pnp.yaml`                | panda_mobile   | robocasa/PickPlaceCounterToCabinet (MuJoCo via robosuite + kitchen fork) |  1 | 10 | `is_success` | 500 |  10 |
| `gr1_tabletop.yaml`                | gr1            | robocasa/gr1/PnPCupToDrawerClose (MuJoCo via robosuite + GR1 fork)       |  1 | 10 | `is_success` | 720 |  10 |
| `robotwin.yaml`                    | aloha_agilex   | robotwin (SAPIEN via lerobot, py3.12 sidecar)                           |  5 | 100 | `is_success` | 300 | 500 |
| `rlbench.yaml`                     | franka_panda   | RLBench PerAct subset: open_drawer / meat_off_grill / close_jar (CoppeliaSim/PyRep, py3.10 sidecar) |  3 | 25 | `is_success` | 25 |  75 |
| `behavior.yaml`                    | r1pro          | BEHAVIOR-1K 2026 challenge, all 100 public tasks (OmniGibson / Isaac Sim, sidecar) | 100 |  1 | `is_success` | 3224–39090 | 100 |
| `makermods_metal_pick_place.yaml`  | makermods_metal | metal_pick_place (MuJoCo sim twin of `HappyEthan/metal_pick_place`), 3 scenes in the dataset's layout A (a showcase; the checkpoint never reaches the cube in B/C/D), positions jittered ±1.5 cm and baked in; graded complete / partial / semi / fail |  3 |  3 | `is_success` | 900 |  9 |
| `makermods_metal_pen_holder.yaml` | makermods_metal_station | metal_pen_holder (MuJoCo sim twin of `makermods/pen_holder_bi_20260723_161553`), 10 layouts: the dataset mean + a Latin hypercube over the 5th–95th percentile of cup / pen start poses, each jittered ±5 mm / ±2° per seed; graded complete / partial / semi / fail | 10 |  3 | `is_success` | 900 |  30 |

Per-suite `max_steps` mirrors the upstream `lerobot.envs.libero.TASK_SUITE_MAX_STEPS`
table for the LIBERO suites and the ACT / Diffusion Policy paper protocols for
the others. `metaworld_mt50` runs with 5 episodes per scene by default to keep
the wall-clock under ~4 h on a single GPU; bump per-scene `n_episodes` together
for a paper-equivalent reproduction. `maniskill3_panda` has per-task `max_steps`
that differ across its 7 scenes (PickCube-v1=50 … PlugCharger-v1=200); the suite
aggregator uses `max(scene.task.max_steps)` for the suite-level bound.
It is OpenRAL-curated (ManiSkill3 has no single canonical suite); `--rskill`
auto-filters to the tasks a policy declares, so it stays runnable as task-matched
MS3 Panda policies land.

The ManiSkill/SimplerEnv SAPIEN rows (`maniskill3_*` and `simpler_env_*`) need
opt-in extras. Without `just sync --group maniskill3` (or `simpler-env`),
`openral benchmark run` raises a typed `ROSConfigError` at lazy import time with
the install hint. simpler-env has no PyPI release: `openral` installs
a pinned commit of its `maniskill3` branch on first use. To do it by hand, after
`just sync --group simpler-env` also run (`uv pip`, not `uv run pip`, which exits
0 without building it):

```
uv pip install "simpler-env @ git+https://github.com/simpler-env/SimplerEnv.git@52a5088ca4bfc3a7159828af08874a198d6f95c3"
```

`robotwin.yaml` is the first **dual-arm** suite (RoboTwin 2.0, SAPIEN). It runs
out-of-process through a py3.12 sidecar (`tools/robotwin_sidecar.py`) because
RoboTwin needs mplib 0.2.1 (ManiSkill pins mplib==0.1.1 in the workspace), puts its
checkout on `sys.path` as a top-level `envs` package and ships multi-GB assets;
`just sync --group robotwin --inexact` installs only the openral-side wire (pyzmq +
msgpack). The heavy lerobot + RoboTwin + asset venv is externally provisioned
(`OPENRAL_ROBOTWIN_AUTO_PROVISION=1` or the manual sidecar-provisioning recipe). Task-matched
rSkill: [`rskills/smolvla-robotwin`](../rskills/smolvla-robotwin) (the official
`lerobot/smolvla_robotwin` checkpoint). The 5-task slice is a representative
subset of RoboTwin's 50 tasks; the multi-task `smolvla-robotwin` checkpoint
covers all of them.

`rlbench.yaml` runs RLBench on **CoppeliaSim/PyRep**, a proprietary (free-EDU)
simulator that is **never vendored** (CLAUDE.md §1.9); the released 3D keyframe
policies pin the `MohitShridhar/RLBench@peract` fork.
Both the scene and the **3D Diffuser Actor** policy (`rskills/3d-diffuser-actor-rlbench`,
MIT) run in an externally-provisioned py3.10 sidecar venv; the openral side only
needs `just sync --group rlbench` (pyzmq + msgpack). The scene factory raises a
typed `ROSConfigError` with the full provisioning recipe when the sidecar venv /
`COPPELIASIM_ROOT` are absent.

`behavior.yaml` carries **all 100 public tasks of the BEHAVIOR-1K 2026
challenge** on **OmniGibson / Isaac Sim** (BEHAVIOR-1K defines 1,000
activities; the challenge evaluator exposes this 100-task subset). The
official environment lives in its own venv (never vendored) and the scene
runs out-of-process through `tools/behavior_scene_sidecar.py`; the organizer
GR00T N1.7 baseline policy (`rskills/gr00t-n17-b1k-turning-on-radio`) runs
in a second sidecar (`tools/behavior_groot_sidecar.py`, whole-model NF4 to
co-reside with the simulator on 8 GB). The openral side needs
`just sync --group behavior-groot`. Like `maniskill3_panda`, `--rskill`
auto-filters the suite to a policy's `evaluated_tasks`; the only released
organizer checkpoint covers `turning_on_radio`, so runs today execute that
single task.
Per-task `max_steps` is the official cap (`int(1.5 x mean human-demo
length)`) read from the installed challenge stats. One instance, one episode
per task: closed-loop protocol at ~1 step/s makes an episode ~1–2 h
wall-clock; the official leaderboard metric is q_score partial credit
averaged over all public instances, which this suite does not reproduce.

## Adding a new benchmark

1. Pick the published protocol to reproduce. Don't invent protocols: the value
   of `openral benchmark report` is apples-to-apples across papers.
2. Add a `<id>.yaml` here whose root is a bare list of `BenchmarkScene`
   mappings, using the YAML-anchor pattern from `libero_spatial.yaml`.
3. Add a test under `tests/unit/test_benchmark_schemas.py` that loads it via
   `load_benchmark_suite` + `raise_on_invalid_suite` (CLAUDE.md §1.11: real
   fixtures, no placeholders).
4. Single-scene paper claim instead of a suite? Drop a `BenchmarkScene` YAML
   under [`scenes/benchmark/`](../scenes/benchmark/) and run it with
   `uv run openral benchmark scene --config scenes/benchmark/<id>.yaml --rskill <name>`.
