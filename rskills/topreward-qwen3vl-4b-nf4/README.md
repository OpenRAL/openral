---
language:
- en
license: apache-2.0
pipeline_tag: robotics
tags:
- OpenRAL
- rskill
- any
- rskill-kind:reward
- rskill-role:s2
- embodiment:any
- rskill-license:apache-2.0
- nf4
- 4-bit
- reward
- reward-model
- robot-learning
- progress-estimation
- success-detection
- zero-shot
- qwen3-vl
- bitsandbytes
inference: false
openral:
  description: 'TOPReward (arXiv 2602.19313) as a reward rSkill on lerobot 0.7.0 (bf16
    by default, plus an NF4 int4 variant under OpenRAL Pro). A ZERO-SHOT reward: asks
    an off-the-shelf Qwen3-VL-4B VLM how likely the task instruction is given the
    rollout video, reading log P("True") as the signal. Per-frame progress (0-1) comes
    from lerobot''s prefix sweep. Runs parallel to a VLA, queried on demand by the
    Reasoner. Advisory-only — never gates motors. Embodiment-agnostic.'
  model_family: null
  min_vram_gb: 9.0
  latency_ms: 3000.0
  runtime: pytorch
  dtype: bf16
base_model:
- Qwen/Qwen3-VL-4B-Instruct
base_model_relation: quantized
---

# rskill-topreward_qwen3vl_4b-any-general

> **Runs open at bf16; the `int4` (NF4) variant needs OpenRAL Pro.** The default loads the pinned upstream checkpoint (`weights_uri`) at bf16. With the OpenRAL Pro quantization package installed, the `int4` variant (`pro_default`, ADR-0139) loads its pre-quantized NF4 pack from `quantization.variants.int4.weights_uri`. Under ADR-0123, open-source OpenRAL loads only fp32, fp16 and bf16 weights; quantized formats (int8, fp8, int4/NF4, nvfp4) need OpenRAL Pro.

> **OpenRAL rSkill** — [TOPReward](https://arxiv.org/abs/2602.19313) (*Token
> Probabilities as Hidden Zero-Shot Rewards for Robotics*) packaged as a
> `reward` rSkill (bf16; NF4 with OpenRAL Pro) on top of **lerobot 0.7**'s first-party TOPReward. It is a
> **zero-shot** reward: it asks an off-the-shelf **Qwen3-VL-4B** VLM how likely
> the task instruction is, conditioned on the rollout video, and reads
> `log P("True")` back as the signal. Per-frame **progress (0–1)** comes from a
> prefix sweep. **No actuators. Advisory-only.** Apache-2.0 packaging (upstream
> method MIT; Qwen3-VL-4B-Instruct weights are also Apache-2.0).

## Preview

Per-frame progress overlay on **LIBERO `libero_object` episode 0** — task *"pick
up the orange juice and place it in the basket"* — scored live with the NF4
Qwen3-VL-4B backbone (peak **3.13 GB**, RTX 4070 Laptop 8 GB):

| Start of episode | Mid-reach | Object placed |
| :---: | :---: | :---: |
| ![start](media/frame_start.png) | ![mid](media/frame_mid.png) | ![end](media/frame_end.png) |
| progress **0.07** | progress **0.52** | progress **0.86** |

> HF cards render images but not HTML5 `<video>`; the full overlay is
> **[`media/progress.mp4`](media/progress.mp4)** (143 frames, downloadable).

## Quick Start

```bash
openral rskill install OpenRAL/rskill-topreward_qwen3vl_4b-any-general
```

```python
from openral_core.schemas import RSkillManifest

manifest = RSkillManifest.from_yaml("rskills/topreward-qwen3vl-4b-nf4/rskill.yaml")
assert manifest.kind == "reward"
assert manifest.role == "s2"
assert manifest.reward.progress_range == (0.0, 1.0)
```

## What It Does

Runs **parallel** to a VLA policy and scores the rollout so the Reasoner can
tell whether a skill is progressing or done, without a hand-written success
detector. From the rollout's RGB frames plus the task instruction it produces a
**per-frame normalized progress signal in [0, 1]**, queried on demand by the
Reasoner. It never actuates or gates motors; its output is advisory input to
the replanning ladder.

| Field | Value |
| --- | --- |
| Actions | `monitor` |
| Objects | task progress, task success |
| Scenes | tabletop, kitchen, indoor, manipulation |
| Embodiment | `any` (embodiment-agnostic reward monitor) |

## Why a reward model alongside the VLA

The VLA emits actions but cannot tell "am I done / am I stuck". TOPReward fills
that gap **zero-shot** (no reward head to train, no per-task labels). As a frozen
general VLM prompted with the instruction, it transfers across embodiments and
tasks, at the cost of an uncalibrated (per-episode min-max) scale rather than a
calibrated success bar.

## How it works — architecture and upstream model

TOPReward's model (`lerobot.rewards.topreward.TOPRewardModel`) wraps
`transformers`' `Qwen3VLForConditionalGeneration`. It builds the prompt

```text
<video> The above video shows a robot manipulation trajectory that completes the
following task: <instruction> Decide whether the above statement is True or not.
The answer is: True
```

label-masks all but the final token, and returns
`log P("True" | video, instruction)` as **one clip-level scalar**.

**Per-frame progress** is lerobot's native prefix sweep
(`lerobot.rewards.topreward.compute_rabc_weights`): score growing trajectory
prefixes `frames[0:k]` at a set of anchor lengths, **min-max normalise the raw
log-probs per episode**, then interpolate back to one value per frame — a
`[0, 1]` progress curve. The OpenRAL runtime feeds this the same rolling RGB
buffer the co-active VLA uses.

- **Backbone:** `Qwen/Qwen3-VL-4B-Instruct` (zero-shot; no fine-tuned weights).
- **Quantization:** bf16 by default (the pinned upstream at `weights_uri`). The
  `int4` variant (OpenRAL Pro's `pro_default`) is NF4 (bitsandbytes, double-quant,
  bf16 compute), shipped as a pre-quantized checkpoint at the variant's own
  `weights_uri`; lerobot's stock `TOPRewardModel` loads it 4-bit directly from its
  `config.json`
  ([`topreward_reward.py`](../../python/runner/src/openral_runner/backends/reward/topreward_reward.py)).
- **transformers:** 5.x works directly — no version downgrade pin.

## Runtime

### Inference contract

| Direction | Key | Shape | Notes |
| --- | --- | --- | --- |
| in | rolling RGB window | `(T, 3, H, W)` uint8/float | same camera stream as the VLA |
| in | task instruction | `str` | required (`instruction_required: true`) |
| out | per-frame progress | `(T,)` float in `[0, 1]` | prefix sweep + per-episode min-max |

Each prefix forward is capped to **8 frames** (evenly tail-cropped) to bound the
Qwen3-VL video activation on 8 GB.

### Validated live

Run on **RTX 4070 Laptop (8 GB)** against real LIBERO `libero_object` episode 0
(143 frames, a success demo):

| Metric | Value |
| --- | --- |
| Backbone | Qwen3-VL-4B-Instruct (NF4) |
| Peak VRAM | **3.13 GB** |
| Progress, first 20% of episode | 0.41 |
| Progress, last 20% of episode | 0.92 |
| Curve | rises 0 → 1 as the juice reaches the basket |

## Supported robots and embodiments

Embodiment-agnostic (`embodiment_tags: ["any"]`). A reward monitor scores any
rollout video + task instruction, so it is exempt from the rSkill↔robot
embodiment gate. Validated on a Franka Panda LIBERO scene; nothing
about the model is Franka-specific.

## Sensors and Observation Contract

Consumes one RGB camera stream (`modality: rgb`, ≥ 224×224) — the same frames
the co-active VLA observes. **No actuators required.** The instruction string is
supplied by the Reasoner from the active task.

## Manifest Summary

| Field | Value |
| --- | --- |
| `name` | `OpenRAL/rskill-topreward_qwen3vl_4b-any-general` |
| `kind` | `reward` |
| `role` | `s2` |
| `weights_uri` | `hf://Qwen/Qwen3-VL-4B-Instruct@ebb281e` (upstream, bf16); `int4` variant: `hf://OpenRAL/rskill-topreward_qwen3vl_4b-any-general@5374659` (pre-quantized NF4) |
| `source_repo` | `hf://Qwen/Qwen3-VL-4B-Instruct` (zero-shot backbone) |
| `quantization` | `bf16`; variant `int4` (OpenRAL Pro, `pro_default`): NF4 / bitsandbytes, bf16 compute |
| `min_vram_gb.int4` | 3.2 (measured 3.13 peak) |
| `reward.progress_range` | `[0.0, 1.0]` |
| `reward.success_threshold` / `check_floor` | `0.8` / `0.5` (advisory; uncalibrated) |
| `reward.frame_window_s` / `target_fps` | `40.0` s / `2.0` |
| `paper_url` | https://arxiv.org/abs/2602.19313 |

See [`rskill.yaml`](rskill.yaml) for the full manifest.

## License

rSkill **packaging** is **Apache-2.0** (as is all OpenRAL code). The TOPReward
**method** is MIT. The wrapped **Qwen3-VL-4B-Instruct weights are Apache-2.0**
(`Qwen/Qwen3-VL-4B-Instruct`, `license: apache-2.0`), so an NF4-quantized copy
is freely redistributable. Cite the
[TOPReward paper](https://arxiv.org/abs/2602.19313) (Chen et al., 2026).
