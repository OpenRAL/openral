---
language:
- en
license: other
license_name: rlwrld-non-commercial
pipeline_tag: robotics
tags:
- OpenRAL
- rskill
- rldx
- vision-language-action
- panda_mobile
- rskill-kind:vla
- rskill-role:s1
- embodiment:panda_mobile
- rskill-license:rlwrld_non_commercial
- nf4
- 4-bit
- openral
- vla
- robocasa
- kitchen
- manipulation
- non-commercial
inference: false
openral:
  description: 'RLDX-1 fine-tuned on RoboCasa-365 (365-task cross-skill suite, PandaMobile).
    Shares the out-of-process rldx sidecar runtime with the other RLDX-1 finetunes.
    The general_embodiment slot in this checkpoint is the PandaMobile contract: 3
    camera streams, 16-D state (eef_rel + gripper + base), 12-D action (eef_delta
    + gripper + base + control_mode); the rldx adapter trims to 11-D for the openral
    RoboCasa env. Non-commercial license.'
  model_family: rldx
  min_vram_gb: 18.0
  latency_ms: 1500.0
  runtime: pytorch
  dtype: bf16
license_link: https://huggingface.co/RLWRLD/RLDX-1-PT
---

# rskill-rldx1_ft-panda_mobile-robocasa

> **Runs open at bf16; the `int4` (NF4) variant needs OpenRAL Pro.** The default loads the checkpoint at bf16. With the OpenRAL Pro quantization package installed, the `int4` (NF4) variant (`pro_default`, ADR-0139) quantizes those weights at load. Under ADR-0123, open-source OpenRAL loads only fp32, fp16 and bf16 weights; quantized formats (int8, fp8, int4/NF4, nvfp4) need the OpenRAL Pro quantization package.

> RLDX-1 finetuned on the **RoboCasa-365** cross-task generalization
> benchmark — 365 tasks across a wide scene/skill distribution,
> PandaMobile embodiment. Upstream paper-reported success: **31.5 %**
> (vs the focused 24-task RoboCasa Kitchen finetune
> `RLDX-1-FT-ROBOCASA`, which scores higher on its narrower suite).

<!-- openral:rskill-readme-delegates-to: ../rldx1-ft-libero-nf4 -->

Sibling of [`rldx1-ft-libero-nf4`](https://huggingface.co/OpenRAL/rskill-rldx1_ft-franka_panda-libero_spatial),
whose README is canonical for the RLDX-1 family's architecture, license,
auto-managed sidecar lifecycle, and NF4 quantization. Read it first. Below: only this checkpoint's
RC365-specific contract.

## Preview

robocasa pick, successful episode (recorded OpenRAL run, shown on [openral.com/rskills](https://openral.com/rskills)).

| Start | Middle | End |
| :---: | :---: | :---: |
| ![start](media/robocasa-pick_success_start.jpg) | ![mid](media/robocasa-pick_success_mid.jpg) | ![end](media/robocasa-pick_success_end.jpg) |

Full clip: [robocasa-pick_success.mp4](https://huggingface.co/datasets/OpenRAL/website-media/resolve/main/benchmarks/robocasa-pick_rldx1-rc365-nf4_success/full.mp4)

rc nav, successful episode (recorded OpenRAL run, shown on [openral.com/rskills](https://openral.com/rskills)).

| Start | Middle | End |
| :---: | :---: | :---: |
| ![start](media/rc-nav_success_start.jpg) | ![mid](media/rc-nav_success_mid.jpg) | ![end](media/rc-nav_success_end.jpg) |

Full clip: [rc-nav_success.mp4](https://huggingface.co/datasets/OpenRAL/website-media/resolve/main/simulation/rc-nav_rldx1-rc365-nf4_success/full.mp4)

## Run

The `rldx` adapter auto-spawns the sidecar with `--embodiment-tag GENERAL_EMBODIMENT` (the model card's own inference example) on first observation:

```bash
openral sim run \
    --config scenes/sim/robocasa_pnp.yaml \
    --rskill rskills/rldx1-ft-rc365-nf4 \
    --view
```

Manual boot (debug / shared host): set `OPENRAL_RLDX_AUTO_SPAWN=0` and run `python tools/rldx_sidecar.py --model RLWRLD/RLDX-1-FT-RC365 --port 5555 --quantization none --embodiment-tag GENERAL_EMBODIMENT` yourself (bf16, 18 GB; with OpenRAL Pro use `--quantization nf4`).

## Action / state contract

RLDX-1-FT-RC365 targets PandaMobile (the Franka Panda on a mobile base — RoboCasa's default robot). Per `processor_config.json`'s `general_embodiment` slot (which the model card's inference example selects via `EmbodimentTag.GENERAL_EMBODIMENT`):

**Inputs:**

| Modality | Keys | Per-key dim | Total |
|---|---|---|---|
| Video (T=4) | `robot0_agentview_left`, `robot0_agentview_right`, `robot0_eye_in_hand` | 256×256 RGB | 3 streams |
| State | `eef_position_relative`, `eef_rotation_relative` (quat), `gripper_qpos`, `base_position`, `base_rotation` (quat) | 3, 4, 2, 3, 4 | **16-D** |
| Language | `annotation.human.task_description` | string | — |

**Outputs** (action chunks of length 16, per-step layout):

| Key | Dim | Type |
|---|---|---|
| `end_effector_position` | 3 | delta |
| `end_effector_rotation` | 3 | delta (axis-angle) |
| `gripper_close` | 1 | absolute |
| `base_motion` | 4 | 3 base velocities (forward, side, yaw) + 1 unused torso slot |
| `control_mode` | 1 | absolute |
| **total** | **12** | |

The openral adapter concatenates these into a 12-D action vector. RoboCasa's PandaMobile BASIC composite consumes 11-D (`arm_osc(6) + gripper(1) + base(3) + torso(1)`); `openral_sim/backends/robocasa.py` trims the last dim (`control_mode`), which the 11-D env does not take.

## State re-slicing

The openral RoboCasa scene emits the **human300_16d** state layout: `eef_pos(3) + eef_quat(4) + base_pos(3) + base_rot(4) + grip(2)`. RC365's general_embodiment expects gripper BEFORE base; the adapter re-slices accordingly (see `_RC365_STATE_SLICES_FROM_HUMAN300` in `openral_sim.policies.rldx`):

```
human300 idx [0:3]   → state.end_effector_position_relative  (eef_pos)
human300 idx [3:7]   → state.end_effector_rotation_relative  (eef_quat)
human300 idx [14:16] → state.gripper_qpos                    (grip)
human300 idx [7:10]  → state.base_position                   (base_pos)
human300 idx [10:14] → state.base_rotation                   (base_rot)
```

The RoboCasa backend maps this rSkill's `state_contract.layout: rc365` to the `human300_16d` scene layout; `scene.backend_options.state_layout: human300_16d` in the scene YAML pins it explicitly.

Upstream: <https://huggingface.co/RLWRLD/RLDX-1-FT-RC365>
