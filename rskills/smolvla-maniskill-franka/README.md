---
language:
- en
license: other
library_name: lerobot
pipeline_tag: robotics
tags:
- OpenRAL
- rskill
- smolvla
- lerobot
- vision-language-action
- franka_panda
- rskill-kind:vla
- rskill-role:s1
- embodiment:franka_panda
- rskill-license:unknown
- vla
- maniskill
- maniskill3
- manipulation
datasets:
- Calvert0921/SmolVLA_LiftCube_Franka_1000
inference: false
openral:
  description: SmolVLA (0.45 B, lerobot/smolvla_base) finetuned on Calvert0921/SmolVLA_LiftCube_Franka_1000
    (1000 demos of a Franka Panda lifting a cube in ManiSkill3 SAPIEN). Action chunks
    of length 50 across overhead + wrist RGB views and a 9-D Franka qpos state. The
    checkpoint loads and actuates on ManiSkill3 PickCube-v1 with a live SAPIEN viewer,
    but cannot satisfy that task's goal-placement success — the evaluated_tasks gate
    blocks the pairing (see the LiftCube-gap note).
  model_family: smolvla
  min_vram_gb: null
  latency_ms: 200.0
  runtime: pytorch
  dtype: bf16
---

# rskill-smolvla-franka_panda-maniskill3

> **OpenRAL rSkill** — SmolVLA (0.45 B) finetuned on a 1000-demo Franka
> LiftCube dataset in ManiSkill3 SAPIEN, packaged for use with the
> [OpenRAL](https://github.com/OpenRAL/openral) robot agent framework.

This package wraps
[`Calvert0921/smolvla_franka_liftcube_1000`](https://huggingface.co/Calvert0921/smolvla_franka_liftcube_1000)
with a `rskill.yaml` manifest that adds capability checking, license
surfacing, latency budgets, and local registry integration. It does
**not** copy model weights.

## What this skill does

Picks and lifts a single cube on a tabletop with a Franka Panda arm in
the ManiSkill3 SAPIEN simulator. Action chunks of length 50; two RGB
camera views (overhead + wrist); 9-D Franka proprio state.

| Field | Value |
| --- | --- |
| Actions | `pick`, `grasp` |
| Objects | `cube` |
| Scenes  | `tabletop` |
| Embodiment | `franka_panda` |

## Upstream model / training

| Field | Value |
| --- | --- |
| Source repo | [`Calvert0921/smolvla_franka_liftcube_1000`](https://huggingface.co/Calvert0921/smolvla_franka_liftcube_1000) |
| Base model  | [`lerobot/smolvla_base`](https://huggingface.co/lerobot/smolvla_base) |
| Paper       | [arxiv:2506.01844](https://arxiv.org/abs/2506.01844) — *SmolVLA: Efficient Vision-Language-Action Model* |
| License     | unknown (the upstream finetune ships no LICENSE and no model card) |
| Parameters  | ~450 M |
| Training data | [`Calvert0921/SmolVLA_LiftCube_Franka_1000`](https://huggingface.co/datasets/Calvert0921/SmolVLA_LiftCube_Franka_1000) — 1000 Franka LiftCube demos in ManiSkill3 SAPIEN |
| Backbone | SmolVLM2-500M-Video-Instruct (frozen vision encoder) |
| Action head | Flow-matching (10 denoising steps per chunk) |
| Chunk size | 50 |

The training data was collected with a `pd_joint_pos` Franka in SAPIEN, so
the checkpoint outputs 8-D joint commands (7 arm + 1 gripper). State inputs are
the Franka qpos (7 arm + 2 finger joints), exactly the gym observation
`agent.qpos`.

### Observation → action contract

| Direction | Key | Shape | Notes |
| --- | --- | --- | --- |
| in  | `observation.images.up`        | `(1, 3, 256, 256) uint8` | Overhead / base camera (`camera1` in-tree, aliased) |
| in  | `observation.images.wrist`     | `(1, 3, 256, 256) uint8` | Wrist / hand camera (`camera2` in-tree, aliased) |
| in  | `observation.state`            | `(1, 9) float32`         | Franka `agent.qpos` (7 arm + 2 fingers) |
| in  | `task`                         | `list[str]`              | Free-form natural language instruction |
| out | action chunk                   | `(50, 8) float32`        | Per-step joint position command (7 arm + 1 gripper) |

## Supported robots / embodiments

| Robot | Embodiment tag | Status | Notes |
| --- | --- | --- | --- |
| Franka Panda (ManiSkill3 SAPIEN) | `franka_panda` | ⚠ no task-matched in-tree scene | Trained on LiftCube; the only in-tree ManiSkill3 Panda scenes are PickCube-v1 and its siblings, which the `evaluated_tasks` gate refuses (see [The LiftCube gap](#the-liftcube-gap)). The upstream model repo ships no `policy_*processor.json`; the manifest's `processors` point at copies on the OpenRAL repo. |

## Sensors required

Mirrors `rskill.yaml::sensors_required`:

| Key | Modality | Min resolution | Format |
| --- | --- | --- | --- |
| `observation.images.camera1` | RGB | 256 × 256 | `uint8`, aliased to `up` at preprocessing |
| `observation.images.camera2` | RGB | 256 × 256 | `uint8`, aliased to `wrist` at preprocessing |
| `observation.state`          | proprioception | (9,) | `float32` (Franka qpos) |

## Manifest summary

Full schema: [`openral_core.schemas.RSkillManifest`](../../python/core/src/openral_core/schemas.py).

| Field | Value |
| --- | --- |
| `name` | `OpenRAL/rskill-smolvla-franka_panda-maniskill3` |
| `version` | `0.1.0` |
| `license` | `unknown` |
| `role` | `s1` (fast visuomotor policy) |
| `model_family` | `smolvla` |
| `embodiment_tags` | `franka_panda` |
| `runtime` / `quantization.dtype` | `pytorch` / `bf16` |
| `weights_uri` | `hf://Calvert0921/smolvla_franka_liftcube_1000` |
| `chunk_size` / `n_action_steps` | `50` / `50` |
| `latency_budget.per_chunk_ms` | 200 ms |
| `state_contract.dim` / `action_contract.dim` | 9 / 8 |
| `is_commercial_use_allowed` | `false` (unknown) |

## Quick start

```python
from openral_rskill.loader import rSkill

pkg = rSkill.from_yaml("rskills/smolvla-maniskill-franka/rskill.yaml")
print(pkg.manifest.name, pkg.manifest.version)
print(pkg.manifest.weights_uri)
```

## The LiftCube gap

The checkpoint was trained on LiftCube, but ManiSkill3 PickCube-v1 (the task of
[`scenes/benchmark/maniskill_pick_cube.yaml`](../../scenes/benchmark/maniskill_pick_cube.yaml)
and the `maniskill3_panda` suite) only succeeds when the cube reaches a goal
position. The policy loads and actuates there but cannot satisfy that success
check. The manifest therefore declares `evaluated_tasks: ["maniskill3/LiftCube"]`,
and the task gate (`openral_sim.benchmark.check_benchmark_task_compatibility`)
refuses the pairing: `openral benchmark scene` raises `ROSCapabilityMismatch`, and
`openral benchmark run --suite maniskill3_panda` exits because no suite task
matches.

## Reproduction

```bash
just bootstrap && just sync --group sim --group maniskill3

# Refused by the task gate today (see above); runs once a LiftCube scene exists
# or the checkpoint is replaced by a PickCube-trained one.
openral benchmark scene --config scenes/benchmark/maniskill_pick_cube.yaml \
    --rskill rskills/smolvla-maniskill-franka
```

## Evaluation

[`eval/scene_maniskill3.json`](eval/scene_maniskill3.json) records **0.0** on
PickCube-v1 (1 episode) — the task mismatch above, recorded before the gate.

## How the wiring works

The model expects two RGB cameras (`up` / `wrist`), a 9-D Franka qpos
state, and emits 8-D joint position commands. The end-to-end path:

1. **ManiSkill3 backend** (`python/sim/src/openral_sim/backends/maniskill3.py`)
   surfaces every entry in `sensor_data` as `camera1` / `camera2` /
   ... in declaration order, plumbs `backend_options.robot_uids`
   through to `gym.make` (so this YAML's `panda_wristcam` brings in
   the wrist camera), and forwards `task.max_steps` to
   `max_episode_steps` so the rollout isn't silently truncated at
   MS3's default 50 steps.
2. **rSkill manifest** declares `image_preprocessing.aliases:
   {camera1: up, camera2: wrist}` so the SmolVLA preprocessor finds
   what it expects, and `state_contract.dim: 9` so the adapter
   truncates the env's `qpos+qvel` state to qpos-only.
3. **SmolVLA adapter** (`python/sim/src/openral_sim/policies/smolvla.py`)
   loads the processors from `processors.preprocessor_uri` /
   `postprocessor_uri`; if they are missing it rebuilds them from
   `manifest.dataset_uri`'s dataset stats (a generic path for any community
   finetune uploaded without processors).
4. **`--view`** triggers the SAPIEN `viewer_render()` hook
   (deferred-window, mirroring PR #160's simpler_env). The window
   opens lazily on the first applied step, after the policy is
   loaded.

## License

This rSkill package (`rskill.yaml`, `README.md`) is **Apache-2.0**.
The wrapped weights at
[`Calvert0921/smolvla_franka_liftcube_1000`](https://huggingface.co/Calvert0921/smolvla_franka_liftcube_1000)
have **no known license**: the repo has no LICENSE, no model card and no license
metadata (its files at the pinned revision are `config.json`,
`model.safetensors` and `train_config.json`). The base model
`lerobot/smolvla_base` is Apache-2.0, but that does not license this finetune.
A commercial deployment (`OPENRAL_COMMERCIAL_DEPLOYMENT=1`) therefore refuses it
unless `OPENRAL_ALLOW_NONCOMMERCIAL=1`. If the author publishes a license,
update this manifest's `license:` field.

## See also

- [`robots/franka_panda/robot.yaml`](../../robots/franka_panda/robot.yaml) — RobotDescription manifest.
- [`scenes/benchmark/maniskill_pick_cube.yaml`](../../scenes/benchmark/maniskill_pick_cube.yaml) — the PickCube-v1 BenchmarkScene (task-gated, see above).
- [CLAUDE.md §3](../../CLAUDE.md) — rSkill packaging contract.
