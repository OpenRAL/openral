---
language:
- en
license: apache-2.0
pipeline_tag: robotics
tags:
- OpenRAL
- rskill
- molmoact2
- vision-language-action
- franka_panda
- rskill-kind:vla
- rskill-role:s1
- embodiment:franka_panda
- rskill-license:apache-2.0
- nf4
- 4-bit
- transformers
- vla
- libero
- manipulation
inference: false
openral:
  description: 'MolmoAct2 (Ai2) finetuned on the full LIBERO training mixture: bf16
    by default, plus an NF4 int4 variant so 8 GB GPUs run it (OpenRAL Pro). MolmoAct2
    grafts a flow-matching continuous-action expert onto the Molmo2-ER embodied-reasoning
    VLM via per-layer KV-cache conditioning. Reported LIBERO success: 97.2% (98.1%
    for the -Think depth-reasoning variant). Weights are Apache-2.0 — commercial use
    permitted. See eval/libero.json.'
  model_family: molmoact2
  min_vram_gb: 11.0
  latency_ms: 1000.0
  runtime: pytorch
  dtype: bf16
base_model:
- allenai/MolmoAct2-LIBERO
base_model_relation: quantized
---

# rskill-molmoact2-franka_panda-libero_spatial

> **Runs open at bf16; the `int4` (NF4) variant needs OpenRAL Pro.** The default loads the pinned upstream checkpoint (`weights_uri`) at bf16. With the OpenRAL Pro quantization package installed, the `int4` variant (`pro_default`, ADR-0139) loads its pre-quantized NF4 pack from `quantization.variants.int4.weights_uri`. Under ADR-0123, open-source OpenRAL loads only fp32, fp16 and bf16 weights; quantized formats (int8, fp8, int4/NF4, nvfp4) need OpenRAL Pro.

> **OpenRAL rSkill** — MolmoAct2 (Ai2's open action reasoning model: a
> Molmo2-ER embodied-reasoning VLM backbone with a flow-matching
> continuous-action expert) finetuned on the
> [LIBERO](https://libero-project.github.io/) benchmark (~5.5 B params): bf16 by
> default (11 GB), or NF4 with OpenRAL Pro to fit an 8 GB GPU. Robot: Franka Panda in simulation.
> **Apache-2.0 weights** — commercial use permitted.

This package wraps `hf://allenai/MolmoAct2-LIBERO` (bf16; the `int4` variant loads the
NF4 pack at `hf://OpenRAL/rskill-molmoact2-franka_panda-libero_spatial`) with a `rskill.yaml`
manifest that adds capability checking, license surfacing, latency budgets,
and local registry integration. It does **not** copy model weights; they
live on the Hub.

## Preview

libero spatial, successful episode (recorded OpenRAL run, shown on [openral.com/rskills](https://openral.com/rskills)).

| Start | Middle | End |
| :---: | :---: | :---: |
| ![start](media/libero-spatial_success_start.jpg) | ![mid](media/libero-spatial_success_mid.jpg) | ![end](media/libero-spatial_success_end.jpg) |

Full clip: [libero-spatial_success.mp4](https://huggingface.co/datasets/OpenRAL/website-media/resolve/main/benchmarks/libero-spatial_molmoact2-nf4_success/full.mp4)

## What this skill does

Performs LIBERO table-top manipulation — picking, placing, opening, and
closing on bowls, cups, drawers, and miscellaneous objects — on a Franka
Panda arm in the MuJoCo-backed LIBERO simulator. The MolmoAct2 backbone
reasons about the scene in 3D and the flow-matching action expert emits a
continuous action chunk that the adapter replays one step at a time.

| Field | Value |
| --- | --- |
| Actions | pick, place, open, close |
| Objects | bowl, cup, drawer, object |
| Scenes  | tabletop, kitchen |
| Embodiment | `franka_panda` |

## How it works

MolmoAct2 grafts a modern DiT-style flow-matching continuous-action expert
onto the Molmo2-ER discrete-token VLM via per-layer KV-cache conditioning
(arXiv:2605.02881). Upstream ships it as transformers **custom code**
(`trust_remote_code`), not a lerobot policy. The OpenRAL `molmoact2` adapter
(`python/sim/src/openral_sim/policies/molmoact2.py`) instead builds the graph from
lerobot 0.7's vendored in-tree `MolmoAct2ForConditionalGeneration` and
`MolmoAct2Processor` (config, processor and `norm_stats.json` from the
manifest's `source_repo`), so no remote code executes and
`OPENRAL_ALLOW_REMOTE_CODE` is not needed. Open, it loads the bf16 upstream; under
OpenRAL Pro (the `int4` variant) it NF4-quantizes the model via bitsandbytes and
overlays the prequantized pack from the variant's `weights_uri`. It then drives it
through the checkpoint's own `predict_action(...)` continuous-action API. Two
RGB camera streams (ordered `[agentview, wrist]`) plus an 8-D proprio state go
in; an `(n_action_steps, 7)` end-effector action chunk comes out — sliced from
the checkpoint's padded 32-D action down to the embodiment's 7-D — replayed one
step at a time and re-inferred when the queue empties. The chunk length is the
checkpoint's `action_horizon` (LIBERO = 10). Images are rotated 180° and the
`camera1`/`camera2` scene keys are aliased to the model's `image`/`wrist_image`
input features.

Verified end-to-end on a single 8 GB RTX 4070 (LIBERO-Spatial task 0, NF4):
the rollout solves the task (`success=True`, reward 1.0).

### Observation → action contract

| Direction | Key | Shape | Notes |
| --- | --- | --- | --- |
| in | `observation.images.camera1` | `(1, 3, H, W) float32 [0,1]` | agentview (static) |
| in | `observation.images.camera2` | `(1, 3, H, W) float32 [0,1]` | eye-in-hand (wrist) |
| in | `observation.state`           | `(1, 8)` float32                | LIBERO 8-D proprio |
| out | action chunk                  | `(n_action_steps, 7)` float32   | 6-DoF EE delta + gripper (chunk = 10) |

## Upstream model / training

The weights come from Ai2's `allenai/MolmoAct2-LIBERO`: the base
`allenai/MolmoAct2` foundation model finetuned on the full LIBERO training
mixture (Spatial + Object + Goal + Long). This rSkill loads
those weights unchanged at bf16; its `int4` variant loads an NF4-quantized copy.
It does **not** retrain them.

| Field | Value |
| --- | --- |
| Source repo | [`allenai/MolmoAct2-LIBERO`](https://huggingface.co/allenai/MolmoAct2-LIBERO) |
| Base model  | [`allenai/MolmoAct2`](https://huggingface.co/allenai/MolmoAct2) |
| Paper       | [arxiv:2605.02881](https://arxiv.org/abs/2605.02881) — *MolmoAct2: Action Reasoning Models for Real-world Deployment* |
| License     | apache-2.0 (code + weights) |
| Parameters  | ~5.49 B |
| Training data | LIBERO training mixture (Spatial + Object + Goal + Long) |

## Supported robots

| Robot | Embodiment tag | Status | Notes |
| --- | --- | --- | --- |
| Franka Panda (LIBERO sim) | `franka_panda` | ⚡ experimental | Native training embodiment; numbers paper-cited, not yet locally reproduced. |

## Sensors required

| Key | Modality | Min resolution | Format |
| --- | --- | --- | --- |
| `observation.images.camera1` | RGB | 224 × 224 | `float32` |
| `observation.images.camera2` | RGB | 224 × 224 | `float32` |
| `observation.state`          | proprioception | (8,) | `float32` |

## Manifest summary

| Field | Value |
| --- | --- |
| `name` | `OpenRAL/rskill-molmoact2-franka_panda-libero_spatial` |
| `version` | `0.1.0` |
| `license` | `apache-2.0` |
| `role` | `s1` |
| `embodiment_tags` | `["franka_panda"]` |
| `runtime` / `quantization.dtype` | `pytorch` / `bf16` (variant `int4` = NF4, `pro_default`) |
| `weights_uri` | `hf://allenai/MolmoAct2-LIBERO@0d24a92` (upstream, bf16); `int4` variant: `hf://OpenRAL/rskill-molmoact2-franka_panda-libero_spatial@7cd8070` (NF4 pack) |
| `chunk_size` / `n_action_steps` | 10 / 10 (= checkpoint `action_horizon`) |
| `latency_budget.per_chunk_ms` | 1000 ms (flow-matching sampling; measured ~80–90 ms/step NF4) |
| `is_commercial_use_allowed` (derived from `license`) | `true` (Apache-2.0) |

Full schema: [`openral_core.schemas.RSkillManifest`](../../python/core/src/openral_core/schemas.py).

## Quick start

```python
from openral_rskill.loader import rSkill

pkg = rSkill.from_yaml("rskills/molmoact2-libero-nf4/rskill.yaml")
print(pkg.manifest.name, pkg.manifest.version)
```

```bash
# CLI:
uv run openral rskill install OpenRAL/rskill-molmoact2-franka_panda-libero_spatial
uv run openral rskill check                # does this host meet the requirements?
```

## Reproduction

```bash
just bootstrap && just sync --group libero

# LIBERO-Spatial closed-loop rollout (bf16 needs a 12 GB GPU; the Pro NF4 variant fits 8 GB):
openral sim run --config scenes/sim/libero_spatial.yaml --rskill rskills/molmoact2-libero-nf4
```

Producing / refreshing the NF4 weights on the Hub (one-shot, needs OpenRAL Pro
and a CUDA host):

```bash
# allenai is not a trusted remote-code org, so --trust-remote-code needs the ack:
HF_TOKEN=<write-token> OPENRAL_ALLOW_REMOTE_CODE=1 uv run python tools/quantize_rskill.py \
    --source allenai/MolmoAct2-LIBERO \
    --target OpenRAL/rskill-molmoact2-franka_panda-libero_spatial \
    --loader transformers --trust-remote-code
```

## Evaluation

`eval/libero.json::status` is **pending**: its success rates are paper-cited
(`reproduced_locally: false`). Reproduce with
`openral benchmark run --suite libero_spatial --rskill molmoact2-libero-nf4`; a
full local rerun needs a GPU and has not been run yet.

| Benchmark | Score | `reproduced_locally` | Config |
| --- | --- | --- | --- |
| LIBERO (avg) | 0.972 (paper) | false | `scenes/benchmark/libero_spatial.yaml` (with `--rskill rskills/molmoact2-libero-nf4`) |

## License

This rSkill package (`rskill.yaml`, `README.md`, `eval/libero.json`) is
**Apache-2.0**. The wrapped weights
`hf://allenai/MolmoAct2-LIBERO`, and their NF4 copy at
`hf://OpenRAL/rskill-molmoact2-franka_panda-libero_spatial`, are also **Apache-2.0** (Ai2); commercial use
is permitted. The Hugging Face repo states no license; the source is section 7 of
the [upstream README](https://github.com/allenai/molmoact2) (read at commit
`6070080`): "licensed under Apache 2.0", "intended for research and educational
use in accordance with Ai2's Responsible Use Guidelines".

## See also

- [`robots/franka_panda/README.md`](../../robots/franka_panda/README.md) — RobotDescription manifest.
- [`scenes/benchmark/libero_spatial.yaml`](../../scenes/benchmark/libero_spatial.yaml) — canonical LIBERO-Spatial BenchmarkScene (pass `--rskill rskills/molmoact2-libero-nf4`).
- [`rskills/pi05-libero-int8/README.md`](../pi05-libero-int8/README.md) — π0.5 LIBERO alternative (the model MolmoAct2 outperforms).
- [`rskills/smolvla-libero/README.md`](../smolvla-libero/README.md) — Apache-2.0 LIBERO alternative.
- [CLAUDE.md §3](../../CLAUDE.md) — rSkill packaging contract.
