---
language:
- en
license: apache-2.0
library_name: lerobot
pipeline_tag: robotics
tags:
- OpenRAL
- rskill
- xvla
- lerobot
- vision-language-action
- franka_panda
- rskill-kind:vla
- rskill-role:s1
- embodiment:franka_panda
- rskill-license:apache-2.0
- vla
- libero
- manipulation
inference: false
openral:
  description: xVLA official LIBERO fine-tune from the lerobot team — a Vision-Language-Action
    model developed in collaboration with the lerobot ecosystem; weights are Apache-2.0.
    State dimensions, camera names, and normalisation statistics have not been locally
    verified — see docs/reference/vla_compatibility.md §3.1. Latency budget is a conservative
    placeholder; update after local profiling.
  model_family: xvla
  min_vram_gb: null
  latency_ms: 200.0
  runtime: pytorch
  dtype: fp32
---

# rskill-xvla-franka_panda-libero_spatial

> **OpenRAL rSkill** — xVLA (lerobot ecosystem VLA) finetuned on the
> [LIBERO](https://libero-project.github.io/) benchmark. Apache-2.0
> weights; locally **unverified** (TBD checkpoint inspection — see
> `eval/libero.json`).

## Preview

LIBERO-Spatial task 0 ("pick up the black bowl between the plate and the ramekin and place it on the plate"), one episode (seed 0) in MuJoCo, fp32 on an RTX 5090: success in 76 steps (recorded OpenRAL run, `openral benchmark run`).

| Start | Middle | End |
| :---: | :---: | :---: |
| ![start](media/libero-spatial_success_start.jpg) | ![mid](media/libero-spatial_success_mid.jpg) | ![end](media/libero-spatial_success_end.jpg) |

Full clip: [libero-spatial_success.mp4](media/libero-spatial_success.mp4)

## Quick start

```python
from openral_rskill.loader import rSkill
pkg = rSkill.from_yaml("rskills/xvla-libero/rskill.yaml")
```

```bash
just sim-xvla-libero --dry-run  # validate wiring only
just sim-xvla-libero            # full run (LIBERO sim; needs GPU + MUJOCO_GL)
```

## Upstream model

| Field | Value |
| --- | --- |
| Source repo | [`lerobot/xvla-libero`](https://huggingface.co/lerobot/xvla-libero) |
| Base model | [`lerobot/xvla-base`](https://huggingface.co/lerobot/xvla-base) |
| Paper | TBD |
| Code license | Apache-2.0 |
| Weights license | Apache-2.0 |
| Benchmark | LIBERO |

The manifest declares the LIBERO contract the sibling LIBERO rSkills use — an
8-D `libero_eef8d` task-space state, two cameras aliased `camera1 → image` /
`camera2 → image2` with a 180° flip, and a 7-D `delta_ee_6d_plus_gripper`
action. One recorded episode succeeded (see [Preview](#preview)), but no full suite has been run, and the underlying paper is
TBD (`eval/libero.json::status: pending`; see
`docs/reference/vla_compatibility.md` §3.1).

## Supported robots

| Robot | Embodiment tag | Status | Notes |
| --- | --- | --- | --- |
| Franka Panda (LIBERO sim) | `franka_panda` | ✓ matches manifest | Native training embodiment (assumed). |
| Other 7-DoF arms | — | needs adapter | A third 224×224 zero-tensor slot (`empty_camera_0`) is filled in-process by the xVLA adapter; it does not correspond to a physical sensor. |

## Sensors required

| Key | Modality | Min resolution |
| --- | --- | --- |
| `observation.images.camera1` | RGB | 224 × 224 |
| `observation.images.camera2` | RGB | 224 × 224 |

## Manifest summary

| Field | Value |
| --- | --- |
| `name` | `OpenRAL/rskill-xvla-franka_panda-libero_spatial` |
| `version` | `0.1.0` |
| `license` | `apache-2.0` |
| `role` | `s1` |
| `runtime` / `quantization.dtype` | `pytorch` / `fp32` |
| `weights_uri` | `hf://lerobot/xvla-libero` |
| `chunk_size` | 16 |
| `latency_budget.per_chunk_ms` | 200 ms (conservative — update after local profiling) |
| `is_commercial_use_allowed` | `true` |

Full schema: `openral_core.RSkillManifest`.

## Evaluation

`eval/libero.json::status` is **pending** — no locally-reproduced numbers
and no paper to cite. Do not populate this README's numbers without
either a locally-verified run or a precise paper citation with table
reference (per CLAUDE.md operating principle 2: *truth over plausibility*).

## License

This rSkill package (`rskill.yaml`, `README.md`, `eval/libero.json`)
is **Apache-2.0**. The wrapped weights are also Apache-2.0 per the
upstream repo. Commercial use is allowed.

## See also

- [`rskills/smolvla-libero/README.md`](../smolvla-libero/README.md) — gold-standard LIBERO finetune (locally verified).
- [`rskills/pi05-libero-int8/README.md`](../pi05-libero-int8/README.md) — π0.5 LIBERO finetune (Gemma terms).
- [`docs/reference/vla_compatibility.md`](../../docs/reference/vla_compatibility.md) §3.1.
