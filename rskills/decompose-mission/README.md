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
  description: 'S2 decision procedure: break a compound, multi-step instruction into
    an ordered list of subtasks in the mission ledger (decompose_mission) before the
    first dispatch, each with its own verifiable done-condition, executing and verifying
    them in order. Composes decompose_mission, execute_rskill, query_scene and query_task_progress.'
  model_family: null
  min_vram_gb: null
  latency_ms: 5000.0
  runtime: pytorch
  dtype: fp32
---

# rskill-playbook-decompose_mission

A `kind: playbook` rSkill: a symbolic S2 decision procedure the Reasoner
reads, not a neural policy. It has no weights; the authored
[`PLAYBOOK.md`](./PLAYBOOK.md) is its runtime.

## Preview

![Flow diagram of the decompose-mission playbook](media/preview.png)

A diagram (not a render) of the steps and branches in this playbook's `PLAYBOOK.md`: decompose into the mission ledger before the first dispatch, then execute and verify each subtask, replanning only the one that failed.

## What this skill does

Breaks a compound, multi-step instruction into an ordered list of subtasks, each
with its own verifiable done-condition (an internal TODO list), then executes and
verifies them in order. It decomposes the goal, records the subtasks in the mission ledger so
the plan survives a tick, dispatches the matching skill for each, verifies the
done-condition before advancing, and on a subtask failure replans **that subtask
only** — escalating to a human if a subtask exhausts its replan budget. Concrete
walkthrough: the stack-bowls / drawer / cookie-box example in
[`PLAYBOOK.md`](./PLAYBOOK.md).

## How it works

This playbook is content, not code. When installed, the reasoner injects
`PLAYBOOK.md` into its system prompt and follows the SOP, composing tools it
already has (`decompose_mission`, `execute_rskill`, `query_scene`,
`query_task_progress`, `emit_prompt`). It is `role: s2` and is **never**
dispatched through `ExecuteRskill`. Every motion it triggers is an `execute_rskill`
→ Action chunk → C++ safety kernel — the playbook holds no actuation authority
(CLAUDE.md §1.1).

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
(never an empty list). Pure planning / orchestration, so `capabilities_required`
is empty (`{}`): it works on any robot. Each subtask it dispatches is gated at
runtime by the composed tools, not by this playbook's flags.

## Sensors required

None directly. The tools it composes declare their own sensor needs.

## Manifest summary

- `kind: playbook`, `role: s2`, `actions: [plan]`, `chunk_size: 1`.
- `playbook.trigger`: the goal is a compound, multi-step instruction.
- `playbook.done_predicate`: every subtask's verifiable goal has been confirmed met, or the mission has been handed off.
- `playbook.max_steps`: 24.

## Quick start

```python
from openral_core.schemas import RSkillManifest

m = RSkillManifest.from_yaml("rskills/decompose-mission/rskill.yaml")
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
