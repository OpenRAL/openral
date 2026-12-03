---
language:
- en
license: apache-2.0
pipeline_tag: robotics
tags:
- OpenRAL
- rskill
- any
- rskill-kind:playbook
- rskill-role:s2
- embodiment:any
- rskill-license:apache-2.0
inference: false
openral:
  description: 'S2 decision procedure: before dispatching a manipulation skill, check
    the target is within the robot''s reachable workspace (using the robot self-model
    + object pose) and stage the base or hand off if it is not. Composes recall_object,
    resolve_place, query_scene and NAVIGATE skills.'
  model_family: null
  min_vram_gb: null
  latency_ms: 5000.0
  runtime: pytorch
  dtype: fp32
---

# rskill-playbook-preflight_reach

A `kind: playbook` rSkill: a symbolic S2 decision procedure the Reasoner
reads, not a neural policy. It has no weights; the authored
[`PLAYBOOK.md`](./PLAYBOOK.md) is its runtime.

## Preview

![Flow diagram of the preflight-reach playbook](media/preview.png)

A diagram (not a render) of the steps and branches in this playbook's `PLAYBOOK.md`: read the self-model, locate the target, check reach and payload, and stage a mobile base or hand off before any manipulation dispatches.

## What this skill does

Before dispatching a manipulation skill, it checks the target is within the
robot's reachable workspace. It reads the reasoner's `## ROBOT` self-model
(locomotion, reach, payload), locates the target via spatial memory / detection,
and runs a **reach check**. If the target is reachable it allows the
manipulation; if it is out of reach and a mobile base exists it stages an
approach stand pose and re-checks; if the arm is fixed (or the target is over the
payload limit) it does **not** dispatch and hands off to a human. Concrete
walkthrough: the mug example in [`PLAYBOOK.md`](./PLAYBOOK.md).

## How it works

This playbook is content, not code. When installed, the reasoner injects
`PLAYBOOK.md` into its system prompt and follows the SOP, composing tools it
already has (`recall_object`, `resolve_place`, `query_scene`, `execute_rskill`,
`emit_prompt`). It is `role: s2` and is **never** dispatched through
`ExecuteRskill`. Every motion it triggers is an `execute_rskill` → Action chunk →
C++ safety kernel — the playbook holds no actuation authority (CLAUDE.md §1.1).

### Observation → action contract

None. A playbook emits no `Action` chunks and requires no actuators
(`actuators_required: []`, `chunk_size: 1`). Its "output" is the sequence of
tool calls the reasoner makes while following the SOP, bounded by
`playbook.max_steps`.

## How it was authored / Upstream provenance

N/A: hand-authored, not trained, so no weights and no upstream model.
Provenance is the authoring decision record (linked via `paper_url`). To change
behaviour, edit `PLAYBOOK.md` and bump `version`.

## Supported robots

Embodiment-agnostic — declares the explicit wildcard `embodiment_tags: ["any"]`
(never an empty list). Gated by `capabilities_required`
(`has_vision: true` — a real `RobotCapabilities` flag): the loader filters it out
on robots without a camera. Navigation / staging are gated at runtime by the
composed tools, not by this playbook's flags.

## Sensors required

None directly. The tools it composes declare their own sensor needs.

## Manifest summary

- `kind: playbook`, `role: s2`, `actions: [plan]`, `chunk_size: 1`.
- `playbook.trigger`: about to dispatch a manipulation skill on a target whose reachability is uncertain.
- `playbook.done_predicate`: the target is confirmed within the robot's reachable workspace (or staged so it is), or the task is handed off.
- `playbook.max_steps`: 8.

## Quick start

```python
from openral_core.schemas import RSkillManifest

m = RSkillManifest.from_yaml("rskills/preflight-reach/rskill.yaml")
assert m.kind == "playbook" and m.playbook is not None
print(m.playbook.trigger)
```

## Reproduction

Packaging-only: `tests/unit/test_rskill_manifest_kinds.py` loads every in-tree
manifest, this one included; the `kind: playbook` rules and the reasoner's
playbook injection are tested against `rskills/find-object`
(`tests/unit/test_playbook_rskill_manifest.py`,
`tests/unit/test_reasoner_playbooks.py`). No benchmark number to reproduce.

## Evaluation

N/A — no `eval/*.json`; a playbook produces no benchmarkable policy output.

## License

- **Code / content:** Apache-2.0.
- **Weights:** none.

## See also

- [`PLAYBOOK.md`](./PLAYBOOK.md) — the decision procedure itself.
