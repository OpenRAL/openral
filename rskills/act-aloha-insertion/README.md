---
language:
- en
license: apache-2.0
library_name: lerobot
pipeline_tag: robotics
tags:
- OpenRAL
- rskill
- act
- lerobot
- vision-language-action
- aloha
- rskill-kind:vla
- rskill-role:s1
- embodiment:aloha
- rskill-license:apache-2.0
- bimanual
- manipulation
- insertion
inference: false
openral:
  description: ACT (~52M params, chunk=100) finetuned on the ALOHA bimanual sim-insertion
    demonstration set. Insertion is the harder ALOHA task in the original paper; the
    0.20 success rate reflects that.
  model_family: act
  min_vram_gb: null
  latency_ms: 25.0
  runtime: pytorch
  dtype: fp32
---

# rskill-act-aloha-aloha_insertion

> **OpenRAL rSkill (custom example)** — ACT (Action Chunking Transformer)
> finetuned on the ALOHA bimanual **peg-insertion** task, packaged for
> `OpenRAL`.

This package wraps
[`lerobot/act_aloha_sim_insertion_human`](https://huggingface.co/lerobot/act_aloha_sim_insertion_human)
with a `rskill.yaml` manifest that adds capability checking, license
surfacing, latency budgets, and local registry integration. It does
**not** copy model weights.

It is the harder sibling of [`rskill-act-aloha-aloha_transfer_cube`](../act-aloha)
(cube transfer): one packaging format covering multiple task-specific
checkpoints from the same paper. The runnable demo is
`scenes/benchmark/aloha_insertion.yaml`, wired into the top-level
`just sim-custom` recipe.

## Preview

aloha insertion, failure case (recorded OpenRAL run, shown on [openral.com/rskills](https://openral.com/rskills)).

| Start | Middle | End |
| :---: | :---: | :---: |
| ![start](media/aloha-insertion_fail_start.jpg) | ![mid](media/aloha-insertion_fail_mid.jpg) | ![end](media/aloha-insertion_fail_end.jpg) |

Full clip: [aloha-insertion_fail.mp4](https://huggingface.co/datasets/OpenRAL/website-media/resolve/main/benchmarks/aloha-insertion_act_fail/full.mp4)

## Upstream model

| Field | Value |
| --- | --- |
| Source repo | [`lerobot/act_aloha_sim_insertion_human`](https://huggingface.co/lerobot/act_aloha_sim_insertion_human) |
| Architecture | Action Chunking Transformer (~52M params, chunk=100) |
| Task | gym-aloha `AlohaInsertion-v0` (bimanual peg-in-socket) |
| License | Apache-2.0 |
| Paper | Zhao et al., 2023 — *Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware* ([arXiv 2304.13705](https://arxiv.org/abs/2304.13705)) |

## Evaluation

Locally reproduced on the **ALOHA bimanual peg insertion** benchmark via
`openral benchmark run --suite aloha --rskill act-aloha-insertion` (the `aloha`
suite skips the transfer-cube task via `evaluated_tasks`)
(`reproduced_locally: true`, see
[`eval/aloha_insertion.json`](eval/aloha_insertion.json)).

| Suite | Episodes | Protocol | Result |
| --- | --- | --- | --- |
| `aloha_insertion` | 50 | seeds 0–49, `success_key=is_success`, `max_steps=400` | **10/50 success (20%)** |

The paper's sim ALOHA insertion number is markedly lower than its
cube-transfer figure (harder task; the upstream protocol uses different camera
intrinsics); this reproduction shows the same gap, not a regression.

## Supported robots

| Robot | Embodiment tag | Status | Notes |
| --- | --- | --- | --- |
| ALOHA bimanual (Trossen) — `gym-aloha` MuJoCo | `aloha` | ✓ sim | 14-DoF (2 × 7-DoF arms with parallel grippers); MuJoCo `AlohaInsertion-v0`. |

Same physical embodiment as the [`act-aloha`](../act-aloha/) sibling; only the
task contact dynamics differ (peg insertion is harder than cube pick-and-place).

## Sensors required

| Key | Modality | Resolution | Format |
| --- | --- | --- | --- |
| `observation.images.top` | RGB camera | 640 × 480 | `float32` |
| `observation.state`      | proprioception | (14,) | `float32` (2 × 7-DoF joint positions) |

Single top-down RGB stream, like the cube-transfer sibling; no wrist or
third-person views.

## Manifest summary

| Field | Value |
| --- | --- |
| `name` | `OpenRAL/rskill-act-aloha-aloha_insertion` |
| `version` | `0.1.0` |
| `license` | `apache-2.0` |
| `role` | `s1` |
| `embodiment_tags` | `aloha` |
| `runtime` / `quantization.dtype` | `pytorch` / `fp32` |
| `weights_uri` | `hf://lerobot/act_aloha_sim_insertion_human` |
| `chunk_size` | 100 |
| `is_commercial_use_allowed` (derived from `license`) | `true` |

Full schema: [`openral_core.schemas.RSkillManifest`](../../python/core/src/openral_core/schemas.py).

## Run it

```bash
just sim-custom
```

…a one-episode `BenchmarkScene` demo, equivalent to:

```bash
MUJOCO_GL=egl uv run --all-packages --group sim openral benchmark scene \
  --config scenes/benchmark/aloha_insertion.yaml \
  --rskill rskills/act-aloha-insertion \
  --no-write-eval --n-episodes 1 --save-dir example_videos
```

## License

OpenRAL wrapper files follow the project Apache-2.0 license. The upstream
weights are **Apache-2.0** (model card), so the manifest declares `license: apache-2.0` and commercial use
is allowed (`is_commercial_use_allowed` is `true`).
