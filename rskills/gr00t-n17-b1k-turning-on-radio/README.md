---
language:
- en
license: other
license_name: nvidia-open-model-license
pipeline_tag: robotics
tags:
- OpenRAL
- rskill
- gr00t_b1k
- vision-language-action
- nf4
- 4-bit
- r1pro
- rskill-kind:vla
- rskill-role:s1
- embodiment:r1pro
- rskill-license:nvidia_open_model
- gr00t
- behavior-1k
datasets:
- behavior-1k/2026-challenge-demos
inference: false
openral:
  description: GR00T N1.7 finetuned for the 2026 BEHAVIOR-1K turning_on_radio task
    on the simulated Galaxea R1 Pro. Consumes head plus dual-wrist RGB and 61-D proprioception;
    emits the official mixed 23-D mobile-bimanual action.
  model_family: gr00t_b1k
  min_vram_gb: null
  latency_ms: 1500.0
  runtime: pytorch
  dtype: int4
base_model:
- nvidia/GR00T-N1.7-3B
base_model_relation: finetune
---

# rskill-gr00t_n17-r1pro-turning_on_radio-bf16

> **Requires OpenRAL Pro.** This rSkill runs at `int4 (NF4)` (sub-16-bit weights). Under ADR-0123, open-source OpenRAL loads only fp32, fp16 and bf16 weights; quantized formats (int8, fp8, int4/NF4, nvfp4) need the OpenRAL Pro quantization package. On open OpenRAL, run it with `OPENRAL_QUANTIZATION_DTYPE=fp32` (~12 GB VRAM). The name's `-bf16` suffix is the precision the weights are stored at (`quantization.extra.stored_dtype`), not the NF4 they run at by default.

> **OpenRAL rSkill** — the official 2026 BEHAVIOR-1K GR00T N1.7
> `turning_on_radio` checkpoint for the simulated Galaxea R1 Pro.

This package contains the OpenRAL manifest and adapter configuration only. The
organizer checkpoint is downloaded separately from the
[BEHAVIOR baseline page](https://behavior.stanford.edu/challenge/baselines.html);
weights are not copied into this repository.

## Preview

behavior radio, failure case (recorded OpenRAL run, shown on [openral.com/rskills](https://openral.com/rskills)).

| Start | Middle | End |
| :---: | :---: | :---: |
| ![start](media/behavior-radio_fail_start.jpg) | ![mid](media/behavior-radio_fail_mid.jpg) | ![end](media/behavior-radio_fail_end.jpg) |

Full clip: [behavior-radio_fail.mp4](https://huggingface.co/datasets/OpenRAL/website-media/resolve/main/benchmarks/behavior-radio_gr00t-n17_fail/full.mp4)

The official task demonstration is available in the
[BEHAVIOR challenge gallery](https://behavior.stanford.edu/challenge/tasks/).
No local rollout image is shipped until the checkpoint has been reproduced on
this host.

## What this skill does

The policy navigates the R1 Pro to a household radio and manipulates its controls
to turn it on. It is task-specific to `turning_on_radio`.

| Field | Value |
| --- | --- |
| Actions | rotate, push |
| Objects | radio, dial, button |
| Scenes | household living room |
| Embodiment | BEHAVIOR R1 Pro (`r1pro`) |

## How it works

The adapter runs the pinned `wensi-ai/Isaac-GR00T` `behavior` branch in an
isolated Python 3.10 sidecar. The sidecar uses the upstream `Gr00tPolicy` and
`B1KPolicyWrapper` unchanged, including temporal ensembling and the official
R1Pro modality split. Two 8 GB-host memory measures are applied at load time:
whole-model NF4 quantization of large linears, and replacing the Qwen3-VL
`lm_head` with `Identity` (the wrapper consumes only hidden states, so the
full-vocab logits projection is dead weight).

### In-process runtime (opt-in)

`runtime: inprocess` in the scene's `vla.extra` (or
`OPENRAL_BEHAVIOR_GROOT_RUNTIME=inprocess`) loads the same checkpoint on
lerobot 0.7's `GrootPolicy` in the OpenRAL venv (`just sync --group gr00t`), with
no Python 3.10 sidecar. lerobot reads the checkpoint's processor config
(relative torso/arm actions, percentile statistics). OpenRAL's
`behavior_groot_inprocess` reproduces the rest of `B1KPolicyWrapper`: the 61-D →
25-D state split, the 224x224 letterbox, and the `temporal_ensemble` control
mode, which is the only mode it supports. The in-process runtime matches the
sidecar's weights tensor for tensor, and its actions agree within 0.010 under
identical noise (see `docs/reference/vla_compatibility.md` §6). Run it with
`OPENRAL_QUANTIZATION_DTYPE=fp32`, the open fp32 path (~12 GB VRAM). In-process
NF4 refuses this manifest: its `nf4_min_params: 1000000` asks for smaller
Linears packed than Pro's GR00T quantizer packs (4M and up), so use the sidecar
for NF4. bf16 is not supported in-process.

### Observation -> action contract

| Direction | Key | Shape | Notes |
| --- | --- | --- | --- |
| in | head RGB | HWC uint8 | Official ZED head camera |
| in | left wrist RGB | HWC uint8 | Left RealSense |
| in | right wrist RGB | HWC uint8 | Right RealSense |
| in | proprioception | `(61,)` float32 | Official `PROPRIOCEPTION_INDICES["R1Pro"]` order |
| out | action | `(23,)` float32 | Base velocity 3 + torso 4 + arms 7+7 + grippers 1+1 |

The organizer wrapper converts the 61-D vector into base, torso, arm, and
gripper state groups. It emits a 16-step GR00T action horizon and returns one
temporally-ensembled 23-D action per evaluator step.

## Upstream model / training

| Field | Value |
| --- | --- |
| Source code | [`wensi-ai/Isaac-GR00T@ace36d9`](https://github.com/wensi-ai/Isaac-GR00T/tree/ace36d935b376fbf25cd56371e23877b95407c40) |
| Checkpoint | Organizer-provided `turning_on_radio` Google Drive checkpoint |
| Base model | [`nvidia/GR00T-N1.7-3B`](https://huggingface.co/nvidia/GR00T-N1.7-3B) |
| Dataset | [`behavior-1k/2026-challenge-demos`](https://huggingface.co/datasets/behavior-1k/2026-challenge-demos) |
| Paper | [arXiv:2503.14734](https://arxiv.org/abs/2503.14734) |
| Parameters | approximately 3.1 B |
| Weights license | NVIDIA Open Model License, as the organizers' [pinned runtime README](https://github.com/wensi-ai/Isaac-GR00T/tree/ace36d935b376fbf25cd56371e23877b95407c40#license) states for its model weights |

## Supported robots

| Robot | Embodiment tag | Status | Notes |
| --- | --- | --- | --- |
| Simulated Galaxea R1 Pro | `r1pro` | evaluator + deploy sim | Official BEHAVIOR observation/action contract |

`openral deploy sim` uses `robots/r1pro/robot.yaml`, publishes the simulator's
native 61-D policy state through WorldState, validates every typed action slot
through the safety kernel, then atomically commits all six slots as one 23-D
OmniGibson step.

## Sensors required

| Key | Modality | Min resolution | Format |
| --- | --- | --- | --- |
| `observation.images.head` | RGB | 224 x 224 | HWC uint8 |
| `observation.images.left_wrist` | RGB | 224 x 224 | HWC uint8 |
| `observation.images.right_wrist` | RGB | 224 x 224 | HWC uint8 |
| `observation.state` | proprioception | `(61,)` | float32 |

## Manifest summary

| Field | Value |
| --- | --- |
| `name` | `OpenRAL/rskill-gr00t_n17-r1pro-turning_on_radio-bf16` |
| `version` | `0.1.0` |
| `license` | `nvidia_open_model` |
| `role` | `s1` |
| `model_family` | `gr00t_b1k` |
| `quantization.dtype` | `int4` (NF4 at load; stored `bf16` → `quantization.extra.stored_dtype`) |
| `runtime` | `pytorch` (the adapter drives an external Python 3.10 Isaac-GR00T sidecar), whole-model NF4 |
| `weights_uri` | `local://checkpoints/behavior-groot-turning-on-radio` |
| `chunk_size` | 16 |
| `state_contract.dim` / `action_contract.dim` | 61 / 23 |
| `latency_budget.per_chunk_ms` | 1500 |

## Quick start

```bash
git clone https://github.com/wensi-ai/Isaac-GR00T \
  ~/.cache/openral/behavior-groot/source
git -C ~/.cache/openral/behavior-groot/source checkout \
  ace36d935b376fbf25cd56371e23877b95407c40
cd ~/.cache/openral/behavior-groot/source
uv sync --frozen --python 3.10

export OPENRAL_BEHAVIOR_GROOT_SIDECAR_PYTHON="$PWD/.venv/bin/python"
export OPENRAL_BEHAVIOR_GROOT_CHECKPOINT=/absolute/path/to/checkpoint

cd /path/to/openral
just sync --group behavior-groot
openral behavior serve \
  --rskill rskills/gr00t-n17-b1k-turning-on-radio \
  --task turning_on_radio
```

Full deploy graph:

```bash
openral deploy sim \
  --config scenes/deploy/behavior_r1pro.yaml \
  --initial-task "turn on the radio"
```

In the BEHAVIOR environment:

```bash
python -m omnigibson.eval.eval \
  --task-name turning_on_radio \
  --host 127.0.0.1 --port 8000 \
  --instance-indices 0 --num-rollouts 1 \
  --output-dir outputs/openral --write-video
```

## Reproduction

The command above is the canonical one-rollout reproduction. Use public
instances `0-9` for challenge reporting and keep the evaluator-generated JSON
and videos unmodified.

## Evaluation

[`eval/behavior.json`](eval/behavior.json) records one OpenRAL episode
(`openral benchmark run --suite behavior --rskill
rskills/gr00t-n17-b1k-turning-on-radio`, seed 0, max 3224 steps):
`avg_success_rate` 0.0. The full official-evaluator loop has also been
reproduced locally on an 8 GB RTX 4070 Laptop GPU (NF4 sidecar 2.77 GiB
inference peak alongside OmniGibson, ~0.8-1.3 steps/s): public instance 0
(ID 301), 3225 steps to timeout, `success=false`, `q_score 0.0`. Whether the
zero q_score reflects NF4 degradation or the checkpoint's zero-shot behavior
on this instance has not been isolated; no success-rate claim is made.

## License

The OpenRAL adapter, manifest, and documentation are Apache-2.0. The
organizer-provided fine-tuned checkpoint is under the NVIDIA Open Model
License, which permits commercial use. The Google Drive artifact carries no
license file of its own, but the organizers' pinned runtime,
[`wensi-ai/Isaac-GR00T@ace36d9`](https://github.com/wensi-ai/Isaac-GR00T/tree/ace36d935b376fbf25cd56371e23877b95407c40#license), states that its model weights are
released under that license, and the challenge pages name no other terms.

## See also

- [BEHAVIOR evaluation rules](https://behavior.stanford.edu/challenge/evaluation.html)
- [`docs/reference/vla_compatibility.md`](../../docs/reference/vla_compatibility.md)
- [`python/cli/src/openral_cli/behavior.py`](../../python/cli/src/openral_cli/behavior.py)
