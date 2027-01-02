---
language:
- en
license: apache-2.0
pipeline_tag: robotics
tags:
- OpenRAL
- rskill
- xr1
- vision-language-action
- panda_mobile
- rskill-kind:vla
- rskill-role:s1
- embodiment:panda_mobile
- rskill-license:apache-2.0
- nf4
- 4-bit
- robocasa365
inference: false
openral:
  description: Apache-2.0 XR-1 RoboCasa365 checkpoint. The adapter keeps seven frames,
    samples four at interval two, converts OpenRAL's 16-D quaternion layout to XR-1's
    14-D axis-angle state, and replays sixteen decoded actions per query.
  model_family: xr1
  min_vram_gb: null
  latency_ms: 120000.0
  runtime: pytorch
  dtype: bf16
base_model:
- XiaomiRobotics/Xiaomi-Robotics-1-RoboCasa365
base_model_relation: quantized
---

# XR-1 RoboCasa365

> **Runs open at bf16; the `int4` (NF4) variant needs OpenRAL Pro.** The default loads the pinned upstream checkpoint (`weights_uri`) at bf16. With the OpenRAL Pro quantization package installed, the `int4` variant (`pro_default`, ADR-0139) loads its pre-quantized NF4 pack from `quantization.variants.int4.weights_uri`. Under ADR-0123, open-source OpenRAL loads only fp32, fp16 and bf16 weights; quantized formats (int8, fp8, int4/NF4, nvfp4) need OpenRAL Pro.

> OpenRAL wrapper for Xiaomi Robotics' XR-1 RoboCasa365 checkpoint. `weights_uri`
> is the SHA-pinned upstream checkpoint (bf16); the `int4` variant's `weights_uri`
> is a SHA-pinned, pre-quantized NF4 pack built from it (OpenRAL Pro); the adapter preserves the
> checkpoint's temporal three-camera contract.

## Preview

[Successful RoboCasa365 OpenDrawer rollout](https://huggingface.co/datasets/OpenRAL/website-media/resolve/main/benchmarks/robocasa365-open-drawer_xr1-nf4_success/full.mp4)

![XR-1 RoboCasa365 OpenDrawer preview](https://huggingface.co/datasets/OpenRAL/website-media/resolve/main/benchmarks/robocasa365-open-drawer_xr1-nf4_success/poster.jpg)

[CloseBlenderLid fail rollout](https://huggingface.co/datasets/OpenRAL/website-media/resolve/main/benchmarks/robocasa365-close-blender_xr1-nf4_fail/full.mp4)

## What this skill does

| Field | Value |
| --- | --- |
| Actions | generalist kitchen manipulation |
| Objects | kitchen objects and fixtures |
| Scenes | RoboCasa365 kitchens |
| Embodiment | `panda_mobile` |

## How it works

The adapter stores seven observations, samples four frames at offsets
`[-6, -4, -2, 0]`, converts the OpenRAL 16-D EE/base quaternion state to the
14-D axis-angle order used by Xiaomi's evaluator, applies the reference 0.95
center crop, and sends the batch to the isolated XR-1 sidecar. It replays 16
actions before replanning.

### Observation -> action contract

| Direction | Key | Shape | Notes |
| --- | --- | --- | --- |
| in | three RGB videos | `(4, H, W, 3)` each | left/right base and wrist |
| in | state history | `(4, 14)` | EE, gripper, base; raw physical units |
| out | action chunk | `(T, 12)` | EE delta, gripper, base, padding/mode |

## Upstream model and training

| Field | Value |
| --- | --- |
| Source repo | [`XiaomiRobotics/Xiaomi-Robotics-1-RoboCasa365`](https://huggingface.co/XiaomiRobotics/Xiaomi-Robotics-1-RoboCasa365) |
| Base model | XR-1 5B |
| Paper | [Xiaomi-Robotics-1](https://arxiv.org/abs/2607.15330) |
| License | Apache-2.0 |
| Parameters | 5.44B |
| Training data | RoboCasa365 |

## Supported robots

| Robot | Embodiment tag | Status | Notes |
| --- | --- | --- | --- |
| PandaMobile in RoboCasa | `panda_mobile` | integration-ready | Xiaomi does not pin the exact RoboCasa365 revision, so benchmark reproduction remains blocked. |

## Sensors required

Three RGB streams plus the PandaMobile EE, gripper, and base state described in
the manifest's `rc365` bindings.

## Manifest summary

| Field | Value |
| --- | --- |
| `name` | `OpenRAL/rskill-xr1-panda_mobile-robocasa365` |
| `version` | `0.1.0` |
| `license` | `apache-2.0` |
| `role` | `s1` |
| `runtime` / dtype | PyTorch sidecar / bf16 (variant `int4` = NF4) |
| `weights_uri` | `hf://XiaomiRobotics/Xiaomi-Robotics-1-RoboCasa365@0d1aa76`; `int4` variant: `hf://OpenRAL/rskill-xr1-panda_mobile-robocasa365@045c871` |
| `latency_budget.per_chunk_ms` | 120000 |
| `is_commercial_use_allowed` | yes |

## Quick start

```bash
just sync --group sidecar-wire --group robocasa
OPENRAL_ALLOW_REMOTE_CODE=1 openral sim run \
  --config scenes/sim/xr1_robocasa365_close_blender_lid.yaml \
  --rskill rskills/xr1-robocasa365
```

## Reproduction

The scene is a 150-step rollout, longer than Xiaomi's documented 20-step smoke check,
not a score reproduction. Xiaomi's exact RoboCasa365 dependency revision is
not published.

## Evaluation

No benchmark JSON is shipped until the upstream environment revision can be
pinned and the full 50-trial protocol is run.

## License

The wrapper and upstream code/weights are Apache-2.0. Loading requires
`OPENRAL_ALLOW_REMOTE_CODE=1` for the checkpoint's custom Transformers code.

## See also

- [`scenes/sim/xr1_robocasa365_close_blender_lid.yaml`](../../scenes/sim/xr1_robocasa365_close_blender_lid.yaml)
- [`docs/reference/vla_compatibility.md`](../../docs/reference/vla_compatibility.md)
