---
language:
- en
license: gemma
library_name: lerobot
pipeline_tag: robotics
tags:
- OpenRAL
- rskill
- pi05
- lerobot
- vision-language-action
- franka_panda
- rskill-kind:vla
- rskill-role:s1
- embodiment:franka_panda
- rskill-license:gemma
- int8
- 8-bit
- nf4
- 4-bit
- vla
- libero
- manipulation
inference: false
openral:
  description: 'π0.5 (PaliGemma 3B + flow-matching) fine-tuned on LIBERO v0.44, LLM.int8-packed
    at load so 8 GB GPUs can run it at all — bf16 peaks at 8.1 GB and will not load
    there. int8 is a memory fit, not a free one: over 300 LIBERO-Spatial episodes
    it scores 62% vs bf16''s 95%, task-dependent (22-82%), and is ~2.6x slower per
    step. With >9 GB prefer bf16 via `policy_extras.dtype`, or openral-pro''s TensorRT
    FP8; see the README. Weights are under the Gemma Terms of Use.'
  model_family: pi05
  min_vram_gb: 8.1
  latency_ms: 200.0
  runtime: pytorch
  dtype: bf16
base_model:
- lerobot/pi05_libero_finetuned_v044
base_model_relation: quantized
---

# rskill-pi05-franka_panda-libero_spatial

> **Runs open at bf16; the `int8` variant needs OpenRAL Pro.** The default loads the checkpoint at bf16. With the OpenRAL Pro quantization package installed, the `int8` variant (`pro_default`, ADR-0139) quantizes those weights at load. Under ADR-0123, open-source OpenRAL loads only fp32, fp16 and bf16 weights; quantized formats (int8, fp8, int4/NF4, nvfp4) need the OpenRAL Pro quantization package.

> **OpenRAL rSkill** — π0.5 (3 B PaliGemma backbone, flow-matching
> action head) finetuned on the [LIBERO](https://libero-project.github.io/)
> benchmark, loaded at bf16 (8.1 GB), or **LLM.int8-quantized at load** with
> OpenRAL Pro so it runs on an 8 GB consumer GPU. Weights are under the
> **Gemma Terms of Use**: commercial use is allowed, with banned uses and
> redistribution duties (see [License](#license)).

## Preview

LIBERO-Spatial task 0 ("pick up the black bowl between the plate and the ramekin and place it on the plate"), one episode (seed 0) in MuJoCo, int8 (LLM.int8) on an RTX 5090: success in 77 steps (recorded OpenRAL run, `openral benchmark run`).

| Start | Middle | End |
| :---: | :---: | :---: |
| ![start](media/libero-spatial_success_start.jpg) | ![mid](media/libero-spatial_success_mid.jpg) | ![end](media/libero-spatial_success_end.jpg) |

Full clip: [libero-spatial_success.mp4](media/libero-spatial_success.mp4)

## Why int8 (and not NF4)

π0.5's 3.4 B backbone **does not fit bf16 on an 8 GB card**: bf16 peaks at
**8.06 GB** of device memory, more than an 8 GB GPU has free after the driver. **NF4 4-bit** fits but is too lossy for this backbone: it
scores **0/5** on `libero_spatial`, destroying the policy outright. **LLM.int8**
(bitsandbytes `Linear8bitLt` on every Linear ≥ 4 M weight elements) fits at
**6.35 GB** and keeps the policy working. Quantization runs at load from the
bf16 checkpoint (no prequantized pack).

### …but int8 is not free — prefer bf16 if it fits

int8 is a *memory* fit; it costs accuracy and speed. Measured on a GB10:
`libero_spatial` tasks 0/1/2, seed 42, `max_steps=220`, **n=50 per task per arm
(300 episodes)**, same episodes and protocol, only `quantization.dtype` differs:

| dtype | task 0 | task 1 | task 2 | **Total** | Mean step latency | Peak device memory |
|---|---|---|---|---|---|---|
| **bf16** | 98% | 94% | 94% | **143/150 = 95%** | **9.6 ms** | 8.06 GB |
| int8 | 76% | **22%** | 82% | 93/150 = 62% | 24.8 ms | **6.35 GB** |

int8 costs **~33 points of task success** (Fisher exact **p = 4e-13**) and runs
**~2.6× slower per step** (LLM.int8's mixed-precision decomposition is slower
than a plain bf16 GEMM).

**Read the per-task columns, not just the total.** bf16 is steady (98/94/94);
int8 swings between 22% and 82%. The damage is *task-dependent*: a single-task
spot-check can land on 82% while task 1 is nearly non-functional. That variance
is a bigger hazard than the average.

int8 buys **1.7 GB**, which is decisive on an 8 GB card: bf16 will not load,
and 62% beats not running.

**On any host with ≳9 GB of VRAM, use bf16.** It is the open default. With
OpenRAL Pro installed the default is int8; for one bf16 run, set
`OPENRAL_QUANTIZATION_DTYPE=bf16` (the per-run override every family honours).
To make it stick, add the override to this manifest (`openral sim run` passes
`policy_extras` to the adapter, and `dtype` there beats `quantization.dtype`):

```yaml
# rskills/pi05-libero-int8/rskill.yaml
policy_extras:
  dtype: bf16
```

```bash
openral sim run --config scenes/sim/libero_spatial.yaml \
    --rskill rskills/pi05-libero-int8
```

There is no per-run CLI flag for it (`--vla-extra` went away with the old
`--scene / --task / --vla` form). The skill's name carries no dtype
(ADR-0139); the int8 numbers are under `quantization.variants.int8.benchmarks` in
the manifest.

Faster still with TensorRT on NVIDIA hardware: an FP8 engine reaches **78.9 ms**
per policy call against bf16 eager's 190 ms and scores **49/50, identical to
bf16**, so FP8 costs no task success. See the `openral-pro` TensorRT
runtime (`OPENRAL_PI05_TRT=1`, `OPENRAL_PI05_TRT_PRECISION=fp8_bf16_attn`).

Scope: three tasks (0/1/2) of LIBERO-Spatial's ten, so treat 95%/62% as a
like-for-like *comparison* rather than a suite score. The older "0.5–0.7 across 10-episode
runs" figure is too noisy to use: at n=10 the binomial SD is ~0.16, wide enough
to cover both arms above.

## Quick start

```python
from openral_rskill.loader import rSkill
pkg = rSkill.from_yaml("rskills/pi05-libero-int8/rskill.yaml")
```

```bash
# CLI (asks you to accept the Gemma terms unless --yes is passed):
uv run openral rskill install OpenRAL/rskill-pi05-franka_panda-libero_spatial --yes

# LIBERO closed-loop sim (bf16 needs more than 8 GB; the Pro int8 variant fits 8 GB):
PYTORCH_ALLOC_CONF=expandable_segments:True \
  openral benchmark scene --config scenes/benchmark/libero_spatial.yaml \
    --rskill rskills/pi05-libero-int8
```

## Upstream model

| Field | Value |
| --- | --- |
| Source repo | [`lerobot/pi05_libero_finetuned_v044`](https://huggingface.co/lerobot/pi05_libero_finetuned_v044) |
| Base model | [`lerobot/pi05_base`](https://huggingface.co/lerobot/pi05_base) |
| Paper | [arxiv:2410.24164](https://arxiv.org/abs/2410.24164) — *π0: A Vision-Language-Action Flow Model for General Robot Control* |
| Architecture | PaliGemma 3 B backbone + flow-matching action head |
| Code license | Apache-2.0 |
| Weights license | Gemma Terms of Use |
| Parameters | ~3 B |
| Benchmark | LIBERO |

## Supported robots

| Robot | Embodiment tag | Status | Notes |
| --- | --- | --- | --- |
| Franka Panda (LIBERO sim) | `franka_panda` | ✓ matches | Native training embodiment. |
| Other 7-DoF arms | — | requires obs-format adapter | State dim is 8-D LIBERO-style. |

## Sensors required

| Key | Modality | Min resolution |
| --- | --- | --- |
| `observation.images.camera1` | RGB | 224 × 224 |
| `observation.images.camera2` | RGB | 224 × 224 |

## Manifest summary

| Field | Value |
| --- | --- |
| `name` | `OpenRAL/rskill-pi05-franka_panda-libero_spatial` |
| `version` | `0.1.0` |
| `license` | `gemma` |
| `role` | `s1` |
| `runtime` / `quantization.dtype` | `pytorch` / `bf16` (variant `int8`, `pro_default`) |
| `weights_uri` | `hf://lerobot/pi05_libero_finetuned_v044` |
| `latency_budget.per_chunk_ms` | 200 ms (3 B model is heavier than SmolVLA) |
| `is_commercial_use_allowed` (derived from `license`) | `true` |

Full schema: `openral_core.RSkillManifest`.

## Evaluation

`eval/scene_libero_spatial.json` holds the locally-reproduced result:
**`libero_spatial` = 0.50 (5/10 episodes)**, int8, RTX 4070 8 GB (a separate
10-episode run scored 0.70; the policy sits around 0.5–0.7).

⚠️ **n=10 is too small to compare.** At binomial SD ~0.16, that 0.50 and the
0.62 measured at n=50 above (the int8 total) are the same result. Use the n=50 numbers in
[Why int8](#why-int8-and-not-nf4) to choose a dtype; the recorded 0.50 is
provenance for the committed eval artifact, not this policy's success rate.

Re-run with:

```bash
PYTORCH_ALLOC_CONF=expandable_segments:True \
  openral benchmark scene --config scenes/benchmark/libero_spatial.yaml \
    --rskill rskills/pi05-libero-int8 --n-episodes 10 --write-eval
```

## License

This rSkill package (`rskill.yaml`, `README.md`, `eval/scene_libero_spatial.json`)
is **Apache-2.0**. The π0.5 weights are under the **Gemma Terms of Use** (`gemma`).
[openpi](https://github.com/Physical-Intelligence/openpi) ships an
Apache-2.0 LICENSE plus the [Gemma Terms of Use](https://ai.google.dev/gemma/terms)
(the backbone is Google's PaliGemma), and the lerobot π0.5 model cards say
`license: gemma`. Those terms permit commercial use. The label rests on these
sources and the OpenRAL maintainer's decision. Physical Intelligence has not
confirmed it.

What the Gemma terms ask of you:

- Do not use the weights for anything the
  [Prohibited Use Policy](https://ai.google.dev/gemma/prohibited_use_policy) bans, or
  against the law.
- If you pass the weights on, or a model made from them, include a copy of the terms, a
  `Notice` text file and these use restrictions, and mark the files you changed. The
  published package carries `LICENSE_GEMMA.txt` and `Notice.txt` for this.

## See also

- [`rskills/smolvla-libero/README.md`](../smolvla-libero/README.md) — Apache-2.0 LIBERO alternative.
- [`docs/reference/vla_compatibility.md`](../../docs/reference/vla_compatibility.md) §3.1 — VLA × Robot × Sim matrix.
- CLAUDE.md §3 ("VLA license matrix") and §1.9 — weight-license posture and install-time guard rules.
