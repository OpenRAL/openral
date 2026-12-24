---
language:
- en
license: llama2
pipeline_tag: robotics
tags:
- OpenRAL
- rskill
- openvla
- vision-language-action
- widowx
- rskill-kind:vla
- rskill-role:s1
- embodiment:widowx
- rskill-license:llama2
- nf4
- 4-bit
- openral
- openvla-oft
- vla
- simpler
- maniskill3
- manipulation
inference: false
openral:
  description: OpenVLA-OFT (RLinf, PPO on ManiSkill3 PutOnPlateInScene25) WidowX bridge
    policy, evaluated on SimplerEnv WidowX carrot-on-plate. Loaded in-process via
    transformers custom-code (trust_remote_code), NF4 for 8 GB hosts. Llama 2 Community
    License.
  model_family: openvla
  min_vram_gb: 16.8
  latency_ms: 2000.0
  runtime: pytorch
  dtype: bf16
---

# rskill-openvla_oft-widowx-simpler_env

> **Runs open at bf16; the `int4` (NF4) variant needs OpenRAL Pro.** The default loads the checkpoint at bf16. With the OpenRAL Pro quantization package installed, the `int4` (NF4) variant (`pro_default`, ADR-0139) quantizes those weights at load. Under ADR-0123, open-source OpenRAL loads only fp32, fp16 and bf16 weights; quantized formats (int8, fp8, int4/NF4, nvfp4) need the OpenRAL Pro quantization package.

> OpenVLA-OFT bridge policy (RLinf, PPO-tuned on ManiSkill3 PutOnPlateInScene25),
> packaged for OpenRAL and locally verified on SimplerEnv WidowX carrot-on-plate.

## Preview

simpler env, successful episode (recorded OpenRAL run, shown on [openral.com/rskills](https://openral.com/rskills)).

| Start | Middle | End |
| :---: | :---: | :---: |
| ![start](media/simpler-env_success_start.jpg) | ![mid](media/simpler-env_success_mid.jpg) | ![end](media/simpler-env_success_end.jpg) |

Full clip: [simpler-env_success.mp4](https://huggingface.co/datasets/OpenRAL/website-media/resolve/main/benchmarks/simpler-env_openvla-widowx-nf4_success/full.mp4)

## What this skill does

Wraps [`RLinf/RLinf-OpenVLAOFT-PPO-ManiSkill3-25ood`](https://huggingface.co/RLinf/RLinf-OpenVLAOFT-PPO-ManiSkill3-25ood)
— an [OpenVLA-OFT](https://openvla-oft.github.io/) (arXiv:2502.19645) policy,
RL-tuned with PPO on the ManiSkill3 `PutOnPlateInScene25` task using a WidowX
250 S — and runs it on the [SimplerEnv](https://github.com/simpler-env/SimplerEnv)
WidowX (Bridge V2) carrot-on-plate task that shares its embodiment, EE-delta
control, and `bridge_orig` normalization. The sibling Bridge tasks are not
declared in `evaluated_tasks` until locally reproduced.

**Why WidowX and not Panda/PickCube:** this checkpoint is a *bridge* policy. The
ManiSkill3 Panda `PickCube-v1` scenes are a different embodiment and task, so the
task-data gate refuses that pairing (it would produce a plausible-but-unsolvable
rollout).

## How it works

Loaded in-process by OpenRAL's `openvla` policy adapter
(`python/sim/src/openral_sim/policies/openvla.py`) as a transformers
*custom-code* model (`AutoModelForVision2Seq` + `trust_remote_code`, gated by
`OPENRAL_ALLOW_REMOTE_CODE=1`). NF4 (4-bit) quantization plus the CUDA
expandable-segments allocator bring the 7.5 B backbone within an 8 GB GPU.
The RLinf checkpoint currently needs a 4.40-era transformers runtime; the
default OpenRAL workspace pins transformers 5.3 for lerobot families, so keep
OpenVLA validation in a dedicated environment rather than syncing it together
with the default VLA groups.

### Observation → action contract

- **Input:** one 224×224 RGB frame (the SimplerEnv 3rd-view, surfaced as
  `camera1`) and the prompt
  `In: What action should the robot take to {instruction.lower()}?\nOut: `. No
  proprioception (`use_proprio=False`). The manifest's `state_contract`
  (`layout: simpler_widowx`, `dim: 8`) describes the state SimplerEnv sends,
  not a model input: the adapter drops it.
- **Output:** 256-bin discrete action tokens decoded to `[-1, 1]`, then
  de-normalized with the embedded `unnorm_key=bridge_orig` stats (BOUNDS_Q99):
  6 end-effector deltas (3 position + 3 rotation) rescaled, gripper passed
  through. The manifest drives RLinf's `generate_action_verl` path with
  right-padded prompts (`max_length=30`), temperature sampling (`0.6`), torch
  seed `0`, `action_scale=2.0` on the first six dimensions, and binary gripper
  threshold `0.5`. Action chunk = 8 × 7-D, replayed open-loop.

## Upstream model / training

Upstream base `Haozhan72/Openvla-oft-SFT-libero-goal-trajall`, ManiSkill LoRA
SFT, then PPO on `PutOnPlateInScene25Main-v3` (WidowX 250 S). RLinf model-index
success: train 0.977; OOD vision 0.921 / semantic 0.648 / position 0.736. See
the upstream card for the full protocol.

## Supported robots

- `widowx` (WidowX 250 S, Bridge V2 flat-table setup).

## Sensors required

- One RGB stream, ≥224×224, mapped to `observation.images.camera1`.

## Manifest summary

See [`rskill.yaml`](./rskill.yaml). Key fields: `model_family: openvla`,
`license: llama2`, `quantization.dtype: bf16` with an
`int4` variant (the default with OpenRAL Pro), `chunk_size: 8`,
`evaluated_tasks` = `simpler_env/widowx_carrot_on_plate`,
`benchmarks.simpler_env_widowx: 0.4`, `policy_extras` = the RLinf generation
and action-transform knobs, `action_contract` = `delta_ee_6d_plus_gripper`
(dim 7).

## Quick start

```bash
just sync --all-packages --group simpler-env
hf download RLinf/RLinf-OpenVLAOFT-PPO-ManiSkill3-25ood
OPENRAL_ALLOW_REMOTE_CODE=1 openral benchmark run \
  --suite simpler_env_widowx --task simpler_env/widowx_carrot_on_plate \
  --rskill rskills/openvla-oft-simpler-widowx-nf4
```

## Reproduction

The `openral benchmark run` command in [Quick start](#quick-start) runs the
single SimplerEnv WidowX scene (carrot-on-plate) reported below.

## Evaluation

Local seeded validation on an RTX 4070 Laptop GPU (8 GB), NF4, SimplerEnv
ManiSkill3 `PutCarrotOnPlateInScene-v1`, 5 episodes, seeds 0..4, 60-step
horizon, `generate_action_verl`, torch seed 0 reapplied on each policy reset,
`action_scale=2.0`:

- `simpler_env/widowx_carrot_on_plate`: **2/5 success (40%)**.

Public `widowx_carrot_on_plate` without the RLinf action transform scored 0/5,
and the exact upstream `PutOnPlateInScene25Main-v3` registration needs RLinf
assets that were not present in the public source checkout. Those numbers are
not claimed here.

## License

Weights: **Llama 2 Community License** (`license: llama2`). The model card of
`RLinf/RLinf-OpenVLAOFT-PPO-ManiSkill3-25ood` says MIT, but the
[OpenVLA README](https://github.com/openvla/openvla) says its pretrained models
derive from Llama 2 and "are subject to the Llama Community License", and this
finetune inherits that. The [license](https://github.com/meta-llama/llama/blob/main/LICENSE)
allows commercial use, with conditions: follow Meta's Acceptable Use Policy, ship
its notice when you redistribute, do not use the model to improve another large
language model, and ask Meta for a license above 700 million monthly active
users. A commercial deployment (`OPENRAL_COMMERCIAL_DEPLOYMENT=1`) refuses the
skill until you accept those terms with `OPENRAL_ALLOW_NONCOMMERCIAL=1`;
elsewhere the loader logs `rskill.llama2_license` and loads it. The OpenRAL
packaging is Apache-2.0. The checkpoint is a `trust_remote_code` custom-code
model; loading executes repo-shipped Python and requires
`OPENRAL_ALLOW_REMOTE_CODE=1` (provenance: rSkill signature verification is not
yet implemented).

## See also

- [`docs/reference/vla_compatibility.md`](../../docs/reference/vla_compatibility.md) — VLA × Robot × Sim matrix.
- [`rldx1-ft-simpler-widowx-nf4`](../rldx1-ft-simpler-widowx-nf4) — the sibling WidowX bridge rSkill.
