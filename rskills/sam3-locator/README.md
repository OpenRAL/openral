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
  description: Meta SAM 3 on-demand open-vocabulary locator. The reasoner prompts
    it via the read-only locate_in_view tool to find a specific object in the current
    frame; SAM 3 runs one text-prompted pass per label and returns every instance
    with its own score. A drop-in replacement for the OmDet-Turbo locator that finds
    cartons OmDet mislabels. Wraps facebook/sam3 (SAM License, gated).
  model_family: null
  min_vram_gb: 2.0
  latency_ms: 800.0
  runtime: pytorch
  dtype: bf16
---

# rskill-sam3-any-locator

> **OpenRAL rSkill** — Meta SAM 3 packaged as an **on-demand** open-vocabulary
> locator (`mode: on_demand`). The reasoner invokes it via the read-only
> `locate_in_view` tool — "is object X in view right now?". A drop-in
> replacement for [`omdet-turbo-locator`](../omdet-turbo-locator/): same kind,
> mode, default labels and node wiring, a stronger model. **No actuators.**

This package wraps `hf://facebook/sam3` with a `rskill.yaml` manifest. It does
**not** copy model weights. The upstream repo is **gated**: accept the SAM
License on the [model page](https://huggingface.co/facebook/sam3) and export
`HF_TOKEN` before first use.

## Preview

![SAM 3 locator detections and masks on a LIBERO sim frame](media/preview.png)

Real output of this skill's `Sam3Detector` backend (built by `build_manifest_detector` from this manifest) for the query `"can, bottle, box, basket, milk carton"` (one SAM 3 pass per label) on a LIBERO `libero_object` sim frame (`rskills/smolvla-libero/media/libero-object_success_start.jpg`, 480×480), bf16 on CUDA, score ≥ 0.5. Tint = the mask outline each detection carries.

## What this skill does

Answers on-demand open-vocabulary localization queries from the reasoner: given
a comma-separated label list (e.g. `"box, can, bottle"`), it runs one
text-prompted SAM 3 pass per label on the current frame and reports every
instance found, with its score and box. It is not a continuous background
producer; it responds when prompted (the `locate_in_view` service / the
`detector_query` topic). It emits no action chunks and drives no actuators.

| Field | Value |
| --- | --- |
| Actions | `detect` |
| Objects | open-vocabulary queried object (any free-text concept the reasoner asks for) |
| Scenes  | tabletop, kitchen, indoor, household, office, warehouse |
| Embodiment | embodiment-agnostic (any RGB camera ≥ 640×480) |

## Why

OmDet-Turbo scores a box against every class of the query at once, so a carton
asked as `"box, can, bottle, cup, jar, tin"` comes back as whichever neighbour
wins. On 8 real tote frames from the aisle restock sim:

| Locator | Frames where the carton is found as `box` (score ≥ 0.5) | Median top `box` score |
| --- | --- | --- |
| OmDet-Turbo (`omdet-turbo-locator`) | 1 / 8 (mostly called cup / jar / bottle at 0.29–0.48) | 0.15 |
| SAM 3, prompt `box` (this rSkill) | 8 / 8 | 0.96 (0.77–0.78 on tight 66×87 crops) |

SAM 3 scores each prompted concept on its own, so a label is never pulled
towards another label of the same query. Cost: ~53 ms per prompted label in
bf16 on an RTX 5090, 1.6 GB VRAM allocated.

## How it works

SAM 3 (`Sam3Model` + `Sam3Processor`, `transformers>=5.22`) runs **in-process**
in the
[`Sam3Detector`](../../python/runner/src/openral_runner/backends/gstreamer/sam3_detector.py)
backend (`DetectorTier.SAM3_HF`), bf16 on CUDA and fp32 on CPU. The query is
split into labels by `query_to_classes` (comma / `</c>` separated, the same
parser as OmDet). For each label the backend runs one forward pass and
`post_process_instance_segmentation`; each instance becomes one
`ObjectDetection2D` named with that label, its mask reduced to an outline
(`contour`, at most 64 pixel points). A query of N labels costs N passes.

- `detect_with_query(frame, …, query)` — one-shot locate for a reasoner query
  (the `locate_in_view` path), leaving the persistent vocabulary alone.
- `set_query(text)` — persistently retarget the query (the `detector_query` topic).

The object tracker's contrast labels stay off for this engine (they exist to
undo OmDet's cross-class confusion, which SAM 3 does not have, and would cost
one pass each).

### Observation → action contract

| Direction | Key | Shape | Notes |
| --- | --- | --- | --- |
| in | any RGB camera | `(H, W, 3)` BGR `uint8` | latest frame cached per camera for the service; min 640×480 |
| in | query | text | comma-separated labels from the reasoner's `locate_in_view` call |
| out | `ObjectsMetadata` | list of `ObjectDetection2D` | `(label, confidence, bbox_xyxy)`; no action chunk |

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
| `name` | `OpenRAL/rskill-sam3-any-locator` |
| `version` | `0.1.0` |
| `license` | `proprietary` (SAM License) |
| `role` / `kind` | `s1` / `detector` |
| `runtime` / `quantization.dtype` | `pytorch` / `bf16` |
| `detector.engine` / `detector.mode` | `sam3_hf` / `on_demand` |
| `detector.score_threshold` | 0.5 |
| `weights_uri` | `hf://facebook/sam3@3c879f39826c281e95690f02c7821c4de09afae7` |
| `min_vram_gb` | bf16 2.0, fp32 4.0 |
| `latency_budget.per_chunk_ms` | 800 ms for the default 12-label query (~53 ms per label on an RTX 5090) |
| `is_commercial_use_allowed` (derived from `license`) | `false` — vendor terms, review before deploying |

## Quick start

```bash
just sync --group omdet   # torch + transformers 5.22 (Sam3Model) for the in-process backend
export HF_TOKEN=...       # an account that accepted the SAM License on facebook/sam3
```

```python
from openral_core.schemas import DetectorEngine, RSkillManifest

manifest = RSkillManifest.from_yaml("rskills/sam3-locator/rskill.yaml")
assert manifest.detector.engine is DetectorEngine.SAM3_HF
```

Use it as a locator with `--object-detector-locator rskills/sam3-locator/rskill.yaml`
or `object_detector_locators: [sam3-locator]` in a deploy scene.

## Reproduction

```bash
just sync --group omdet
uv run pytest tests/unit/test_sam3_detector.py   # the e2e case needs a GPU + facebook/sam3 access
```

## Evaluation

No `eval/` results shipped. The tote-frame comparison under [Why](#why) is an
internal measurement, not a benchmark suite.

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

- [`rskills/omdet-turbo-locator/`](../omdet-turbo-locator/) — the Apache-2.0
  OmDet-Turbo locator this replaces (`zeroshot_hf`).
- [`rskills/rskill-sam2_1-any-grasped_object_mask/`](../rskill-sam2_1-any-grasped_object_mask/)
  — SAM 2.1 box-prompted segmenter (geometry, not concepts).
- [CLAUDE.md §3](../../CLAUDE.md) — rSkill packaging contract.
