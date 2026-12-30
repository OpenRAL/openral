---
language:
- en
license: other
license_name: proprietary
pipeline_tag: mask-generation
tags:
- OpenRAL
- rskill
- segmenter
- mask-generation
- promptable-segmentation
- any
- rskill-kind:segmenter
- rskill-role:s1
- embodiment:any
- rskill-license:proprietary
inference: false
openral:
  description: Meta SAM 3 packaged as a promptable segmenter for grasped-object masking.
    Answers a geometric point (or detector box) prompt with binary masks over the
    current camera frame, for the object tracker and the HAL's vision attachment-evidence
    producer. Runs SAM 3's tracker head on the vision backbone it shares with the
    SAM 3 locator in the same process. Wraps facebook/sam3 (SAM License, gated). Emits
    no actions and drives no actuators.
  model_family: null
  min_vram_gb: 2.0
  latency_ms: 150.0
  runtime: pytorch
  dtype: bf16
---

# rskill-sam3-any-grasped_object_mask

> **OpenRAL rSkill** — Meta SAM 3 packaged as a **promptable segmenter**
> (`kind: segmenter`, `engine: sam3_hf`). It answers the geometric question
> "which pixels of this frame belong to the object under this point (or in this
> box)?" for the object tracker and the HAL's vision attachment-evidence
> producer. The SAM 3 sibling of
> [`rskill-sam2_1-any-grasped_object_mask`](../rskill-sam2_1-any-grasped_object_mask/).
> **No actuators.**

This package wraps `hf://facebook/sam3` with a `rskill.yaml` manifest. It does
**not** copy model weights. The upstream repo is **gated**: accept the SAM
License on the [model page](https://huggingface.co/facebook/sam3) and export
`HF_TOKEN` before first use.

## Preview

![SAM 3 point-prompted masks on an SO-101 wrist frame](media/preview.png)

Real output of this skill's `Sam3PointSegmenter` (built by `build_manifest_segmenter` from this manifest) for one positive point at (0.52 W, 0.68 H) on the SO-101 wrist frame `rskills/rskill-smolvla-so101-eraser_place/media/wrist_mid.png` (320×240, holding an eraser), bf16 on CUDA. All three returned candidates are shown, area ascending, with their advisory scores; the same frame and point as the SAM 2.1 segmenter's preview.

## What this skill does

Given a camera frame and point prompts (positive at the object, optional
negatives at the jaw tips) and/or a detector box, returns up to three nested
binary masks at the frame's own resolution, ordered by **area ascending**. Like
the SAM 2.1 segmenter it never classifies and nothing downstream gates on its
score: the consumer picks among the candidates on geometry.

| Field | Value |
| --- | --- |
| Actions | `detect` |
| Objects | grasped object (whatever the prompt lands on — no vocabulary) |
| Scenes  | tabletop, kitchen, indoor, household, warehouse |
| Embodiment | embodiment-agnostic (any RGB camera ≥ 320×240) |

## Why

On one GPU, a robot stack with a SAM 3 locator, a SAM 3 continuous detector and
the SAM 2.1 segmenter ran three CUDA contexts and three model copies beside its
policy and ran out of memory. SAM 3's point / box head (`Sam3TrackerModel`) has a
vision backbone with the same keys and weights as the text-prompted
`Sam3Model`'s (446 M parameters). This segmenter takes its model from the
process-wide SAM 3 cache and points the tracker at the locator's backbone, so in
the locator's process it adds **24 MiB** (measured on an RTX 5070 Laptop, bf16),
not a second model.

## How it works

The [`Sam3PointSegmenter`](../../python/runner/src/openral_runner/backends/gstreamer/sam3_segmenter.py)
backend has `Sam2Segmenter`'s public surface and prompt validation. It loads
through `acquire_sam3(..., tracker=True)`
([`sam3_shared.py`](../../python/runner/src/openral_runner/backends/gstreamer/sam3_shared.py)):
one `Sam3Model` per `(weights, device)` per process, refcounted, with the
tracker's `vision_encoder.backbone` replaced by the detector's. Every SAM 3
forward pass in the process (locator and segmenter) holds one lock, so their
activation peaks never stack. Releasing the segmenter (a lifecycle deactivate
between skills) only drops its reference; the locator keeps the backbone.

A load that leaves any parameter unfilled raises `ROSRuntimeError` instead of
serving. transformers 5.4.0 to 5.5.4 do not map this checkpoint's tracker keys and
would leave the mask decoder and prompt encoder random.

`deploy_e2e` hosts this segmenter in the locator's process
(`sam3_perception_node.py`) when the continuous detector and the object
tracker's locator are both SAM 3 on the same weights and this manifest is the
vision-attachment segmenter.

### Observation → mask contract

| Direction | Key | Shape | Notes |
| --- | --- | --- | --- |
| in | RGB camera | `(H, W, 3)` BGR `uint8` | min 320×240 |
| in | prompt point(s) | `(u, v)` pixels | positive on the object; optional negatives |
| in | box (optional) | `(x0, y0, x1, y1)` pixels | a detector box; no positive point needed with it |
| out | masks | ≤3 × `(H, W)` bool | at the source frame's resolution, area ascending |
| out | `mask_scores_advisory` | float, one per mask | recorded, **never** thresholded |

## Measured numbers

RTX 5070 Laptop 8 GB, transformers 5.22.2, bf16, the 640×480 `coco_sample.jpg`
fixture, with a `Sam3Detector` already loaded in the process:

| Metric | Value |
| --- | --- |
| Extra VRAM for the tracker head | 24 MiB allocated |
| Peak per call | ~176 MiB allocated |
| Warm latency, one point | ~295 ms median |

The RTX 5090 latency is not measured yet; the `latency_budget` follows the
locator's (~53 ms per backbone pass on a 5090).

## Upstream model and training

| Field | Value |
| --- | --- |
| Source repo | [`facebook/sam3`](https://huggingface.co/facebook/sam3) (gated) |
| Revision | `3c879f39826c281e95690f02c7821c4de09afae7` |
| Base model  | SAM 3 (Segment Anything with Concepts), Meta |
| Paper       | [arxiv:2511.16719](https://arxiv.org/abs/2511.16719) — *SAM 3: Segment Anything with Concepts* |
| License     | SAM License (see [License](#license)) |

## Supported robots

Embodiment-agnostic — the only requirement is an RGB camera stream.

| Robot | Embodiment tag | Status | Notes |
| --- | --- | --- | --- |
| any with an RGB camera | `any` | ⚡ experimental | camera-only |

## Sensors required

| Key | Modality | Min resolution | Format |
| --- | --- | --- | --- |
| any RGB camera | RGB | 320 × 240 | `uint8` BGR frame |

## Manifest summary

| Field | Value |
| --- | --- |
| `name` | `OpenRAL/rskill-sam3-any-grasped_object_mask` |
| `version` | `0.1.0` |
| `license` | `proprietary` (SAM License) |
| `role` / `kind` | `s1` / `segmenter` |
| `runtime` / `quantization.dtype` | `pytorch` / `bf16` |
| `segmenter.engine` | `sam3_hf` |
| `segmenter.max_prompt_points` / `multimask` / `min_mask_area_px` | 8 / true / 64 |
| `weights_uri` | `hf://facebook/sam3@3c879f39826c281e95690f02c7821c4de09afae7` |
| `min_vram_gb` | bf16 2.0, fp32 4.0 (standalone; ~25 MB beside a SAM 3 locator) |
| `latency_budget.per_chunk_ms` | 150 ms |
| `is_commercial_use_allowed` (derived from `license`) | `false` — vendor terms, review before deploying |

## Quick start

```bash
just sync --group omdet   # torch + transformers 5.22 (Sam3Model, Sam3TrackerModel)
export HF_TOKEN=...       # an account that accepted the SAM License on facebook/sam3
```

In a deploy scene's `runtime:` block, all three SAM 3 jobs in one process per robot:

```yaml
runtime:
  object_detector_manifest: sam3-continuous
  object_detector_locators: [sam3-locator]
  object_tracking: tracking
  vision_attachment:
    enabled: true
    segmenter_manifest: sam3-grasped-object-mask   # alias for rskills/sam3-grasped-object-mask/rskill.yaml
```

## Reproduction

```bash
just sync --group omdet
uv run pytest tests/unit/test_sam3_segmenter.py   # the e2e case needs a GPU + facebook/sam3 access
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
  `locate_in_view` locator, whose backbone this segmenter shares.
- [`rskills/sam3-continuous/`](../sam3-continuous/) — the same model as the
  always-on detector.
- [`rskills/rskill-sam2_1-any-grasped_object_mask/`](../rskill-sam2_1-any-grasped_object_mask/)
  — the Apache-2.0 SAM 2.1 segmenter with the same contract.
- [CLAUDE.md §3](../../CLAUDE.md) — rSkill packaging contract.
