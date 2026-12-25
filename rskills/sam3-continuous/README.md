---
language:
- en
license: other
license_name: proprietary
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
- rskill-license:proprietary
inference: false
openral:
  description: Meta SAM 3 as the always-on open-vocabulary detector. Runs unprompted
    on every throttled frame over a short fixed vocabulary (default "box", one pass
    per label) and publishes ObjectsMetadata with each instance's mask outline to
    /openral/perception/objects. Wraps facebook/sam3 (SAM License, gated).
  model_family: null
  min_vram_gb: 2.0
  latency_ms: 150.0
  runtime: pytorch
  dtype: bf16
---

# rskill-sam3-any-continuous

> **OpenRAL rSkill** — Meta SAM 3 packaged as the **always-on** (continuous)
> open-vocabulary detector (`mode: continuous`). It runs unprompted on every
> throttled camera frame and streams `ObjectsMetadata`, with each instance's
> mask outline, to `/openral/perception/objects`. The continuous counterpart of
> [`sam3-locator`](../sam3-locator/). **No actuators.**

This package wraps `hf://facebook/sam3` with a `rskill.yaml` manifest. It does
**not** copy model weights. The upstream repo is **gated**: accept the SAM
License on the [model page](https://huggingface.co/facebook/sam3) and export
`HF_TOKEN` before first use.

## Preview

![SAM 3 continuous box detections on a LIBERO sim frame](media/preview.png)

Real output of this skill's `Sam3Detector` backend with its default vocabulary `box` (no query) on a LIBERO `libero_object` sim frame (`rskills/smolvla-libero/media/libero-object_success_start.jpg`, 480×480), bf16 on CUDA, score ≥ 0.5. Tint = the mask outline each published detection carries.

## What this skill does

Detects every instance of a short fixed vocabulary (default `box`) in each
frame the detector node lets through (2 Hz cap for `sam3_hf`) and publishes one
`ObjectDetection2D` per instance: label, score, box, and `contour` — the
instance mask's largest external outline, simplified to at most 64 pixel points
in the same frame as the box. The robot console draws the contours on the
camera tile. It emits no action chunks and drives no actuators.

When `deploy_e2e` folds this leg into a SAM 3 tracker locator on the same weights and
`score_threshold` (one SAM 3 per robot), the locator's `detector_query` topic also
retargets this leg's vocabulary.

| Field | Value |
| --- | --- |
| Actions | `detect` |
| Objects | box (set by `object_detector_query`; a standalone continuous node is not retargetable) |
| Scenes  | warehouse, indoor |
| Embodiment | embodiment-agnostic (any RGB camera ≥ 640×480) |

## Why

SAM 3 scores each prompted concept on its own, so a carton prompted as `box` is
not pulled towards cup / jar / bottle the way OmDet-Turbo's multi-class softmax
pulls it. On 8 real tote frames from the aisle restock sim, SAM 3 found the
carton as `box` in 8 of 8 (median score 0.96); OmDet-Turbo in 1 of 8 (see
[`sam3-locator`](../sam3-locator/README.md#why)).

The vocabulary is short on purpose: SAM 3 runs **one forward pass per label**
(~53 ms each in bf16 on an RTX 5090, 1.6 GB VRAM allocated), so N labels cost N
passes per frame.

## How it works

The [`Sam3Detector`](../../python/runner/src/openral_runner/backends/gstreamer/sam3_detector.py)
backend (`DetectorTier.SAM3_HF`) runs in-process, bf16 on CUDA and fp32 on CPU.
For each label it runs one forward pass and `post_process_instance_segmentation`;
each instance becomes one `ObjectDetection2D` named with that label, and its
mask becomes `contour` via `mask_contour` (`cv2.findContours`, largest external
contour, `cv2.approxPolyDP` at 1% of the perimeter, at most 64 points).

### Observation → action contract

| Direction | Key | Shape | Notes |
| --- | --- | --- | --- |
| in | any RGB camera | `(H, W, 3)` BGR `uint8` | min 640×480 |
| out | `ObjectsMetadata` | list of `ObjectDetection2D` | `(label, confidence, bbox_xyxy, contour)`; no action chunk |

## Upstream model and training

| Field | Value |
| --- | --- |
| Source repo | [`facebook/sam3`](https://huggingface.co/facebook/sam3) (gated) |
| Revision | `3c879f39826c281e95690f02c7821c4de09afae7` |
| Base model  | SAM 3 (Segment Anything with Concepts), Meta |
| Paper       | [arxiv:2511.16719](https://arxiv.org/abs/2511.16719) — *SAM 3: Segment Anything with Concepts* |
| License     | SAM License (see [License](#license)) |
| Parameters  | ~860 M |

## Supported robots

Embodiment-agnostic — the only requirement is an RGB camera stream.

| Robot | Embodiment tag | Status | Notes |
| --- | --- | --- | --- |
| any with an RGB camera | `any` | ⚡ experimental | camera-only |

## Sensors required

| Key | Modality | Min resolution | Format |
| --- | --- | --- | --- |
| any RGB camera | RGB | 640 × 480 | `uint8` BGR frame |

## Manifest summary

| Field | Value |
| --- | --- |
| `name` | `OpenRAL/rskill-sam3-any-continuous` |
| `version` | `0.1.0` |
| `license` | `proprietary` (SAM License) |
| `role` / `kind` | `s1` / `detector` |
| `runtime` / `quantization.dtype` | `pytorch` / `bf16` |
| `detector.engine` / `detector.mode` | `sam3_hf` / `continuous` |
| `detector.labels` | `["box"]` |
| `detector.score_threshold` | 0.5 |
| `weights_uri` | `hf://facebook/sam3@3c879f39826c281e95690f02c7821c4de09afae7` |
| `min_vram_gb` | bf16 2.0, fp32 4.0 |
| `latency_budget.per_chunk_ms` | 150 ms per label |
| `is_commercial_use_allowed` (derived from `license`) | `false` — vendor terms, review before deploying |

## Quick start

```bash
just sync --group omdet   # torch + transformers 5.22 (Sam3Model) for the in-process backend
export HF_TOKEN=...       # an account that accepted the SAM License on facebook/sam3
```

In a deploy scene's `runtime:` block:

```yaml
runtime:
  object_detector_manifest: sam3-continuous   # alias for rskills/sam3-continuous/rskill.yaml
```

or `openral deploy sim --object-detector-manifest sam3-continuous`.

## Reproduction

```bash
just sync --group omdet
uv run pytest tests/unit/test_sam3_detector.py   # the e2e case needs a GPU + facebook/sam3 access
```

## Evaluation

No `eval/` results shipped.

## License

This rSkill package (`rskill.yaml`, `README.md`) is **Apache-2.0**. The wrapped
weights at `hf://facebook/sam3` are under Meta's **SAM License**, not an
open-source licence. The manifest declares `license: proprietary` (vendor terms),
so a commercial deployment (`OPENRAL_COMMERCIAL_DEPLOYMENT=1`) refuses it until
you set `OPENRAL_ALLOW_NONCOMMERCIAL=1`. The flag is needed although commercial
use is allowed: military, weapons and nuclear uses are banned, so whoever deploys
has to accept that. Elsewhere the loader logs `rskill.proprietary_license`. In
summary (read the licence itself, it governs):

- Commercial use is allowed.
- Field-of-use bans: no military, warfare, nuclear, or espionage uses, no
  weapons, and no uses subject to ITAR controls.
- Meta may amend the licence.
- Anyone you redistribute the weights or a derivative to must receive a copy of
  the SAM License.
- Access is gated on the Hub: each user accepts the licence on the model page.

## See also

- [`rskills/sam3-locator/`](../sam3-locator/) — the same model as the on-demand
  `locate_in_view` locator.
- [`rskills/omdet-turbo-indoor/`](../omdet-turbo-indoor/) — the Apache-2.0
  OmDet-Turbo continuous detector (`zeroshot_hf`, ~266 labels in one pass).
- [CLAUDE.md §3](../../CLAUDE.md) — rSkill packaging contract.
