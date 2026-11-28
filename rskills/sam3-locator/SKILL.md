---
name: sam3-locator
description: >-
  S1 object detector. Capabilities: detect on open-vocabulary queried object. Meta SAM 3 on-demand open-vocabulary locator. The reasoner prompts it via the read-only locate_in_view tool to find a specific object in the current frame; SAM 3 runs one text-prompted pass per label and returns every instance with its own score. A drop-in replacement for the OmDet-Turbo locator that finds cartons OmDet mislabels. Wraps facebook/sam3 (SAM License, gated). Discovery view of an OpenRAL rSkill — NOT directly runnable by an agent harness; it runs via rSkill.from_pretrained + the robot HAL.
metadata:
  openral_rskill: true            # generated discovery view of an rSkill
  schema_version: 0.1
  rskill_id: OpenRAL/rskill-sam3-any-locator-bf16
  manifest: ./rskill.yaml
  role: s1
  kind: detector
  embodiment_tags: [any]
  actions: [detect]
  objects: [open-vocabulary queried object]
  scenes: [tabletop, kitchen, indoor, household, office, warehouse]
  sensors_required: [rgb]
  runtime: pytorch
  quantization: bf16/pytorch
  min_vram_gb: {bf16: 2.0, fp32: 4.0}
  chunk_size: 1
  latency_budget: {per_chunk_ms: 800.0}
  license_code: Apache-2.0
  license_weights: proprietary   # NOT permissive — see License section
  weights_uri: hf://facebook/sam3@3c879f39826c281e95690f02c7821c4de09afae7
  source_repo: hf://facebook/sam3
  paper_url: https://arxiv.org/abs/2511.16719
---

# sam3-locator — rSkill discovery view

> **Generated view, not a hand-written skill.** This `SKILL.md` is a discovery-only
> mirror of [`rskill.yaml`](./rskill.yaml), produced by `tools/generate_rskill_skillmd.py`.
> It lets tools that read the standard agent-skill format find and reason about this
> OpenRAL rSkill. The `rskill.yaml` manifest is the single source of truth
> (CLAUDE.md §1.3). Do not edit by hand — edit the manifest and regenerate.

## What it is

An OpenRAL **object detector** (`role: s1`, `kind: detector`). Meta SAM 3 on-demand open-vocabulary locator. The reasoner prompts it via the read-only locate_in_view tool to find a specific object in the current frame; SAM 3 runs one text-prompted pass per label and returns every instance with its own score. A drop-in replacement for the OmDet-Turbo locator that finds cartons OmDet mislabels. Wraps facebook/sam3 (SAM License, gated).

## Capabilities

- **Verbs:** detect
- **Objects:** open-vocabulary queried object
- **Scenes:** tabletop · kitchen · indoor · household · office · warehouse
- **Embodiments:** any

## Why this is discovery-only

An agent skill is natural-language instructions loaded into an LLM's context. An rSkill
is an executable artifact: it carries a typed capability/embodiment contract, model weights,
a runtime, and a license/provenance gate — none of which fit in freeform markdown. So an
agent can use this view to *select* the right skill, but cannot *execute* it by loading
this file. Execution always goes through the OpenRAL loader and the robot HAL.

## License

- **Code:** Apache-2.0.
- **Weights:** `proprietary` — **NOT** fully permissive. The loader surfaces this posture and enforces the non-commercial guard (`OPENRAL_ALLOW_NONCOMMERCIAL=1`) where applicable. Commercial use may require a separate upstream agreement. This is third-party weight lineage; OpenRAL's own code is Apache-2.0.

## How to actually run it (not via an agent harness)

```python
from openral_rskill import rSkill

skill = rSkill.from_pretrained("OpenRAL/rskill-sam3-any-locator-bf16")
# the loader validates embodiment / sensors / runtime / quantization against the target
# RobotDescription and enforces the weight-license gate before any weights load.
```

See [`rskill.yaml`](./rskill.yaml) for the authoritative, validated manifest.
