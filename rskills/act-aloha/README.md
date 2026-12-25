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
inference: false
openral:
  description: Action Chunking Transformer (~52M-param encoder-decoder) finetuned
    on the ALOHA bimanual cube-transfer demonstration set. Action chunks of length
    100. The mean/std norm buffers live inside model.safetensors; modern lerobot ACTPolicy
    drops them on load and the adapter re-applies them — see tests/sim/test_aloha_bimanual_act_aloha.py.
  model_family: act
  min_vram_gb: null
  latency_ms: 25.0
  runtime: pytorch
  dtype: fp32
---

# rskill-act-aloha-aloha_transfer_cube

> **OpenRAL rSkill** — ACT (Action Chunking Transformer) finetuned on
> the ALOHA bimanual cube-transfer task, packaged for `OpenRAL`.

This package wraps
[`lerobot/act_aloha_sim_transfer_cube_human`](https://huggingface.co/lerobot/act_aloha_sim_transfer_cube_human)
with a `rskill.yaml` manifest that adds capability checking, license
surfacing, latency budgets, and local registry integration. It does
**not** copy model weights.

## Preview

aloha cube, successful episode (recorded OpenRAL run, shown on [openral.com/rskills](https://openral.com/rskills)).

| Start | Middle | End |
| :---: | :---: | :---: |
| ![start](media/aloha-cube_success_start.jpg) | ![mid](media/aloha-cube_success_mid.jpg) | ![end](media/aloha-cube_success_end.jpg) |

Full clip: [aloha-cube_success.mp4](https://huggingface.co/datasets/OpenRAL/website-media/resolve/main/benchmarks/aloha-cube_act_success/full.mp4)

aloha cube, failure case (recorded OpenRAL run, shown on [openral.com/rskills](https://openral.com/rskills)).

| Start | Middle | End |
| :---: | :---: | :---: |
| ![start](media/aloha-cube_fail_start.jpg) | ![mid](media/aloha-cube_fail_mid.jpg) | ![end](media/aloha-cube_fail_end.jpg) |

Full clip: [aloha-cube_fail.mp4](https://huggingface.co/datasets/OpenRAL/website-media/resolve/main/benchmarks/aloha-cube_act_fail/full.mp4)

## Upstream model

| Field | Value |
| --- | --- |
| Source repo | [`lerobot/act_aloha_sim_transfer_cube_human`](https://huggingface.co/lerobot/act_aloha_sim_transfer_cube_human) |
| Paper | [arxiv:2304.13705](https://arxiv.org/abs/2304.13705) — *Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware* (Zhao et al., 2023) |
| License | Apache-2.0 |
| Parameters | ~52 M (transformer encoder-decoder) |
| Action chunk | 100 |
| Benchmark | ALOHA bimanual cube-transfer (`gym-aloha`) |

> **Note.** The published checkpoint predates lerobot's
> `PolicyProcessorPipeline` migration: its mean/std normalisation buffers live
> inside `model.safetensors`, modern lerobot `ACTPolicy` drops them on load, and
> the adapter re-applies them. See `tests/sim/test_aloha_bimanual_act_aloha.py`.

## Supported robots

| Robot | Embodiment tag | Status | Notes |
| --- | --- | --- | --- |
| ALOHA bimanual (Trossen) — `gym-aloha` MuJoCo | `aloha` | ✓ sim | 14-DoF (2 × 7-DoF arms with parallel grippers) |

## Sensors required

| Key | Type | Resolution | Format |
| --- | --- | --- | --- |
| `observation.images.top` | RGB camera | 640 × 480 | `float32` |

ACT for ALOHA cube-transfer ships with a single top-down RGB stream. No
wrist or third-person view.

## Manifest summary

| Field | Value |
| --- | --- |
| `name` | `OpenRAL/rskill-act-aloha-aloha_transfer_cube` |
| `version` | `0.1.0` |
| `license` | `apache-2.0` |
| `role` | `s1` |
| `embodiment_tags` | `aloha` |
| `runtime` / `quantization.dtype` | `pytorch` / `fp32` |
| `weights_uri` | `hf://lerobot/act_aloha_sim_transfer_cube_human` |
| `latency_budget.per_chunk_ms` | 25 ms (warm; bf16 autocast ≈ 12 ms on RTX 4070 Laptop) |
| `is_commercial_use_allowed` (derived from `license`) | `true` |

Full schema: `openral_core.RSkillManifest` —
`python/core/src/openral_core/schemas.py`.

## Reproduction

```bash
git clone https://github.com/OpenRAL/openral && cd openral
just bootstrap && just sync --group sim

# One-episode BenchmarkScene demo:
just sim-act-aloha
# which runs:
#     openral benchmark scene --config scenes/benchmark/aloha_transfer_cube.yaml \
#       --rskill rskills/act-aloha --no-write-eval --n-episodes 1 --save-dir example_videos

# Full 50-episode protocol (eval/aloha_transfer_cube.json):
openral benchmark run --suite aloha --rskill act-aloha

# Sim test (real gym-aloha MuJoCo with contact dynamics):
uv run pytest tests/sim/test_aloha_bimanual_act_aloha.py -v -m sim
```

## License

OpenRAL wrapper files follow the project Apache-2.0 license. The upstream
weights are **Apache-2.0** (model card), so the manifest declares `license: apache-2.0` and commercial use
is allowed (`is_commercial_use_allowed` is `true`).

## See also

- [`robots/aloha_bimanual/README.md`](../../robots/aloha_bimanual/README.md) — RobotDescription manifest.
- [`scenes/benchmark/aloha_transfer_cube.yaml`](../../scenes/benchmark/aloha_transfer_cube.yaml) — paired BenchmarkScene config (pass `--rskill rskills/act-aloha`).
- [`docs/reference/vla_compatibility.md`](../../docs/reference/vla_compatibility.md) — VLA × Robot × Sim matrix.
