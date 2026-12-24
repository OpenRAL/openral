---
language:
- en
license: other
license_name: nvidia-non-commercial
pipeline_tag: object-detection
tags:
- OpenRAL
- rskill
- detector
- object-detection
- any
- rskill-kind:detector
- rskill-role:s1
- embodiment:any
- rskill-license:nvidia_non_commercial
- nf4
- 4-bit
- visual-grounding
- locateanything
- nvidia
- bitsandbytes
inference: false
openral:
  description: 'NVIDIA LocateAnything-3B open-vocabulary grounding detector packaged
    as a PyTorch rSkill: bf16 by default, plus an NF4 bitsandbytes int4 variant (OpenRAL
    Pro). It localizes queried objects, text, GUI elements, and points from RGB images
    without commanding actuators.'
  model_family: null
  min_vram_gb: 8.5
  latency_ms: 1000.0
  runtime: pytorch
  dtype: bf16
base_model:
- nvidia/LocateAnything-3B
base_model_relation: quantized
license_link: https://huggingface.co/nvidia/LocateAnything-3B/blob/main/LICENSE
---

# rskill-locateanything_3b-any-general

> **Runs open at bf16; the `int4` (NF4) variant needs OpenRAL Pro.** The default loads the pinned upstream checkpoint (`weights_uri`) at bf16. With the OpenRAL Pro quantization package installed, the `int4` variant (`pro_default`, ADR-0139) loads its pre-quantized NF4 pack from `quantization.variants.int4.weights_uri`. Under ADR-0123, open-source OpenRAL loads only fp32, fp16 and bf16 weights; quantized formats (int8, fp8, int4/NF4, nvfp4) need OpenRAL Pro.

> **OpenRAL rSkill** - NVIDIA LocateAnything-3B packaged as a
> PyTorch detector rSkill: bf16 (8.5 GB of VRAM) by default, NF4 (5 GB) with
> OpenRAL Pro. It localizes queried objects, text,
> GUI elements, and points from RGB images and emits perception results only.
> **No actuators.** The wrapped upstream weights are NVIDIA non-commercial
> research/evaluation weights.

## Preview

![LocateAnything-3B boxes on a LIBERO sim frame](media/preview.png)

Real output of this skill's `LocateAnythingDetector` (built by `build_manifest_detector` from this manifest; NF4 weights from the `int4` variant's pack, bf16 compute, CUDA sidecar, 2.9 GB VRAM, `max_side` 512) for the query `can</c>bottle</c>box</c>basket</c>milk carton` on a LIBERO `libero_object` sim frame (`rskills/smolvla-libero/media/libero-object_success_start.jpg`, 480×480). The model gives no per-box score, so every box reads 1.00; the milk carton came back as two boxes, `milk` and `carton`.

## Quick Start

```bash
OPENRAL_ALLOW_NONCOMMERCIAL=1 openral rskill install OpenRAL/rskill-locateanything_3b-any-general
```

```python
import os

os.environ["OPENRAL_ALLOW_NONCOMMERCIAL"] = "1"
os.environ["OPENRAL_ALLOW_REMOTE_CODE"] = "1"

from openral_core.schemas import RSkillManifest

manifest = RSkillManifest.from_yaml("rskills/locateanything-3b-nf4/rskill.yaml")
assert manifest.kind == "detector"
assert manifest.quantization.extra["scheme"] == "nf4"
```

The upstream model uses Transformers custom code (`trust_remote_code=True`).
`tools/locateanything_sidecar.py` defaults `OPENRAL_ALLOW_REMOTE_CODE=1` for the
sidecar process: launching the sidecar for this model is the operator's opt-in.

## What It Does

LocateAnything is an open-vocabulary visual-grounding model. Given an RGB image
and a natural-language query, it can return structured coordinate tokens for
object detection, phrase grounding, dense detection, scene text localization,
GUI element grounding, and point localization. The model card describes a hybrid
mode that combines parallel box decoding with autoregressive fallback for format
irregularity or spatial ambiguity.

It is `kind: detector`: a pure perception producer that emits localization
metadata and never drives `ros2_control` joints.

## Runtime Status

The package is `runtime: pytorch`: OpenRAL's original
camera-tee detector runner is ONNX/TensorRT-oriented, while upstream
LocateAnything is a Transformers custom-code model needing `transformers==4.57.1`.
The default loads the pinned upstream checkpoint at bf16. The HF rSkill repo holds
the NF4 weights the Pro `int4` variant loads and the upstream custom-code sidecars
`AutoModel.from_pretrained(..., trust_remote_code=True)` needs.

The OpenRAL adapter is **implemented and validated** (since the 2026-06-09
detector-runner amendment): the `LocateAnythingDetector` backend
(`openral_runner.backends.gstreamer`) runs the model out-of-process in an isolated
`transformers==4.57.1` venv (`tools/locateanything_sidecar.py`) over a ZMQ +
msgpack link, parses its `<ref>`/`<box>` text into `ObjectsMetadata`, and is
selected as `DetectorTier.VLM_SIDECAR` for `runtime: pytorch` manifests. It is a
drop-in for the RT-DETR ONNX detector rskills in the
`openral deploy sim --object-detector-manifest …` graph, with a static default
query (manifest `labels`), a dynamic `/openral/perception/detector_query` override
for the continuous leg, and the read-only `locate_in_view` reasoner tool + service
for one-shot on-demand checks.

Two venvs: the **sidecar** venv (`transformers==4.57.1`, holds the model;
provision separately and point at it with `OPENRAL_LOCATEANYTHING_SIDECAR_VENV`)
and the **detector-node** venv (the deploy-sim runtime), which needs the `pyzmq`
+ `msgpack` ZMQ client from the `locateanything` dependency group
(`just sync --group locateanything`).

## Upstream Model And Training

| Field | Value |
| --- | --- |
| Source repo | [`nvidia/LocateAnything-3B`](https://huggingface.co/nvidia/LocateAnything-3B) |
| Source revision | `7a81d810571dc5f244b2f0b6868128f24b1cbd85` |
| Paper | [arxiv:2605.27365](https://arxiv.org/abs/2605.27365) |
| Architecture | LocateAnythingForConditionalGeneration; MoonViT vision tower plus Qwen2.5-3B text backbone |
| Runtime | Transformers custom code at bf16; the `int4` variant (OpenRAL Pro) loads this rSkill's packed NF4 weights |
| Training scale | 12M unique images, about 140M natural-language queries, and 785M bounding boxes per upstream card |
| License | NVIDIA License, non-commercial research/evaluation use |

The upstream card lists supported tasks including general object detection,
dense object detection, referring-expression grounding, scene text detection,
layout/OCR grounding, GUI grounding, and point localization.

## Supported Robots And Embodiments

This detector is embodiment-agnostic. The only declared hardware requirement is
an RGB camera stream of at least 640 x 480. `rskill.yaml` declares the
`embodiment_tags: ["any"]` wildcard, so any robot with a compatible RGB sensor
can install it and run it through the `LocateAnythingDetector` backend above.

## Sensors And Observation Contract

| Direction | Key | Modality | Shape / format | Notes |
| --- | --- | --- | --- | --- |
| in | any RGB camera | RGB image | min 640 x 480 | `vla_feature_key` is intentionally omitted |
| in | detector query | text | natural language | object names, referring phrases, OCR/layout queries, GUI targets, point targets |
| preprocessing | LocateAnythingProcessor | image + text | dynamic visual tokens | upstream processor uses 14 px patches, 2 x 2 merge kernel, and 25,600 token input limit |
| out | localization tokens | text | boxes or points | the adapter parses coordinate tokens into OpenRAL `ObjectsMetadata` |

The model emits no action chunks and has no proprioception contract.

## Manifest Summary

| Field | Value |
| --- | --- |
| `name` | `OpenRAL/rskill-locateanything_3b-any-general` |
| `version` | `0.1.0` |
| `license` | `nvidia_non_commercial` |
| `role` / `kind` | `s1` / `detector` |
| `runtime` | `pytorch` |
| `quantization.dtype` | `bf16` (variant `int4`, `pro_default`) |
| `quantization.extra.scheme` | `nf4` |
| `weights_uri` | `hf://nvidia/LocateAnything-3B@7a81d810571dc5f244b2f0b6868128f24b1cbd85` (upstream, bf16) |
| `quantization.variants.int4.weights_uri` | `hf://OpenRAL/rskill-locateanything_3b-any-general@25a9bec53791029dfcc1badc727bbf80cecac9a1` (pre-quantized NF4) |
| `source_repo` | `hf://nvidia/LocateAnything-3B@7a81d810571dc5f244b2f0b6868128f24b1cbd85` |
| `latency_budget.per_chunk_ms` | 1000 ms |
| `actions` | `detect` |

The published HF repo includes `model.safetensors`, `quantization_metadata.json`,
upstream tokenizer/processor/config sidecars, and the upstream custom-code files
required by Transformers.

## Quantization

NF4 packing follows the OpenRAL bitsandbytes rule used by
`tools/quantize_rskill.py`: large `Linear` modules with at least 4,000,000
weight elements are rewritten to `bnb.nn.Linear4bit` with BF16 compute, while
smaller heads stay in BF16. The manifest records this as the `int4` variant
(`quantization.variants.int4`, the default with OpenRAL Pro) plus
`extra.scheme: nf4`, because the schema enum represents storage dtype rather than
bitsandbytes' named quantization scheme. The default `dtype` is `bf16`, which
loads the upstream weights.

Reproduce from an OpenRAL checkout:

```bash
cd <path/to/openral-checkout>
OPENRAL_TRUSTED_REMOTE_CODE_ORGS=nvidia \
  uv run python tools/quantize_rskill.py \
  --source nvidia/LocateAnything-3B \
  --target OpenRAL/rskill-locateanything_3b-any-general \
  --loader transformers \
  --transformers-auto-class AutoModel \
  --trust-remote-code \
  --scheme nf4 \
  --device cuda \
  --skip-upload \
  --keep-temp
```

Publish via the private-only `tools/rskill_publisher.py` path (or an equivalent
`HfApi.create_repo(..., private=True)` plus `upload_folder`), not the quantizer's
generic upload helper: this rSkill must remain private in the OpenRAL
organization.

## License

The rSkill package metadata and README are OpenRAL project files. The wrapped
LocateAnything weights and upstream custom-code sidecars are governed by the
NVIDIA License from `nvidia/LocateAnything-3B`; Section 3.3 limits use to
non-commercial research or evaluation except for NVIDIA and its affiliates.
In a commercial deployment the rSkill loader blocks this posture unless
`OPENRAL_ALLOW_NONCOMMERCIAL=1` is set.
