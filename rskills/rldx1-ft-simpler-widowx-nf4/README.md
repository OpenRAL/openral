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
- widowx
- rskill-kind:vla
- rskill-role:s1
- embodiment:widowx
- rskill-license:rlwrld_non_commercial
- nf4
- 4-bit
- openral
- vla
- simpler
- manipulation
- non-commercial
inference: false
openral:
  description: RLDX-1 fine-tuned on the SIMPLER WidowX benchmark. Shares the rldx
    sidecar runtime. Non-commercial license.
  model_family: rldx
  min_vram_gb: 18.0
  latency_ms: 1500.0
  runtime: pytorch
  dtype: bf16
license_link: https://huggingface.co/RLWRLD/RLDX-1-PT
---

# rskill-rldx1_ft-widowx-simpler_env

> **Runs open at bf16; the `int4` (NF4) variant needs OpenRAL Pro.** The default loads the checkpoint at bf16. With the OpenRAL Pro quantization package installed, the `int4` (NF4) variant (`pro_default`, ADR-0139) quantizes those weights at load. Under ADR-0123, open-source OpenRAL loads only fp32, fp16 and bf16 weights; quantized formats (int8, fp8, int4/NF4, nvfp4) need the OpenRAL Pro quantization package.

> RLDX-1 finetuned on the [SIMPLER](https://github.com/simpler-env/SimplerEnv)
> WidowX benchmark (real-to-sim correlator), packaged for OpenRAL.

<!-- openral:rskill-readme-delegates-to: ../rldx1-ft-libero-nf4 -->

Sibling of [`rldx1-ft-libero-nf4`](https://huggingface.co/OpenRAL/rskill-rldx1_ft-franka_panda-libero_spatial),
whose README is canonical for the RLDX-1 family's architecture, license,
auto-managed sidecar lifecycle, and NF4 quantization. Read it first.

Differences from the canonical sibling:

- Upstream weights: `hf://RLWRLD/RLDX-1-FT-SIMPLER-WIDOWX`.
- Benchmark target: SIMPLER WidowX (real-to-sim correlation for the
  Bridge / WidowX evaluation protocol).
- Same sidecar NF4 quantization recipe (backbone and MSAT head; see the
  canonical README); same sidecar boot path; same non-commercial license posture
  (`OPENRAL_ALLOW_NONCOMMERCIAL=1` required for any activation, plus a
  vendor agreement with RLWRLD for commercial deployment).

Upstream: <https://huggingface.co/RLWRLD/RLDX-1-FT-SIMPLER-WIDOWX>

## Preview

simpler env, failure case (recorded OpenRAL run, shown on [openral.com/rskills](https://openral.com/rskills)).

| Start | Middle | End |
| :---: | :---: | :---: |
| ![start](media/simpler-env_fail_start.jpg) | ![mid](media/simpler-env_fail_mid.jpg) | ![end](media/simpler-env_fail_end.jpg) |

Full clip: [simpler-env_fail.mp4](https://huggingface.co/datasets/OpenRAL/website-media/resolve/main/benchmarks/simpler-env_rldx1-widowx-nf4_fail/full.mp4)
