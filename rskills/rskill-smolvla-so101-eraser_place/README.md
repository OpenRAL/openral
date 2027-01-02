---
language:
- en
license: apache-2.0
library_name: lerobot
pipeline_tag: robotics
tags:
- OpenRAL
- rskill
- smolvla
- lerobot
- vision-language-action
- so101_follower
- rskill-kind:vla
- rskill-role:s1
- embodiment:so101_follower
- rskill-license:apache-2.0
base_model:
- makermods/smolvla_makermods_eraser_place_unblurry_real_2026-07-31_17-35-54
base_model_relation: finetune
datasets:
- makermods/eraser_place_unblurry_real
inference: false
openral:
  description: SmolVLA finetuned to place an eraser on a blue square with a real SO-101
    follower arm (Apache-2.0). Emits 6-DoF absolute joint-position chunks (size 50,
    in joint degrees) from two RGB views (fixed front overview + arm-mounted wrist).
    20k steps on 25 teleop episodes (10 534 frames @ 30 FPS) from makermods/eraser_place_unblurry_real.
    ONE training task string — "place the erase on the blue square" (upstream typo
    included); deploy it verbatim.
  model_family: smolvla
  min_vram_gb: 1.5
  latency_ms: 400.0
  runtime: pytorch
  dtype: bf16
---

# rskill-smolvla-so101-eraser_place

> **OpenRAL rSkill** — [SmolVLA](https://arxiv.org/abs/2506.01844) finetuned to
> **place an eraser on a blue square** with a **real SO-101 follower arm**,
> packaged for `openral deploy run`.

This package mirrors
[`makermods/smolvla_makermods_eraser_place_unblurry_real_2026-07-31_17-35-54`](https://huggingface.co/makermods/smolvla_makermods_eraser_place_unblurry_real_2026-07-31_17-35-54)
(Apache-2.0; byte-identical weights pinned to a commit SHA) and adds an
`rskill.yaml` manifest: capability checking, license surfacing, camera-slot
aliasing, the joint-units contract, a training-derived home pose, latency
budgets, and local registry integration.

## Preview

Episode 0 of the training dataset, fixed `front` view. The eraser starts
beside the blue square and ends on top of it.

| Start | Middle | End |
| :---: | :---: | :---: |
| ![start](media/front_start.png) | ![mid](media/front_mid.png) | ![end](media/front_end.png) |

The arm-mounted `wrist` view over the same three moments:

| Start | Middle | End |
| :---: | :---: | :---: |
| ![wrist start](media/wrist_start.png) | ![wrist mid](media/wrist_mid.png) | ![wrist end](media/wrist_end.png) |

## What this skill does

Picks up an eraser from a tabletop and places it on a blue square marked on the
same surface, on a real SO-101 follower arm. Single-task policy: it was trained
on exactly one instruction and has no other behaviour.

| Field | Value |
| --- | --- |
| Actions | `pick`, `place`, `pick_and_place` |
| Objects | `eraser` |
| Scenes | `tabletop` |
| Embodiment | `so101_follower` |

> **Prompt it verbatim.** The dataset has exactly one task string,
> `"place the erase on the blue square"` (upstream typo included). Paraphrasing
> ("place the eraser on the blue square") puts the language conditioning out of
> distribution.

## Quick start

```python
from openral_rskill.loader import rSkill

pkg = rSkill.from_yaml("rskills/rskill-smolvla-so101-eraser_place/rskill.yaml")
print(pkg.manifest.name, pkg.manifest.version)
```

```bash
# Does this skill fit your arm?
uv run openral rskill check rskills/rskill-smolvla-so101-eraser_place \
    --robot robots/so101_follower/robot.yaml

# Real SO-101 deploy (weights are public Apache-2.0). The skill is discovered
# from the in-tree palette by embodiment match; the reasoner picks it from the
# `eraser` / `place` vocabulary in the manifest. Prompt VERBATIM — the startup
# goal and the live prompt are the same string, typo included.
export OPENRAL_UNIT_SERIAL=<serial>   # or `serial:` in the robot's unit file
uv run openral deploy run --config scenes/deploy/so101_bench.yaml \
    --initial-task "place the erase on the blue square"

# The first start on a machine, and a start after a crash, waits for a reset. Check the
# robot and the work cell first (a reset lets the arm move), then in a second terminal:
uv run openral estop reset --robot so101_follower

# Or send the goal to an already-running graph:
uv run openral prompt "place the erase on the blue square"
```

## How it works

SmolVLA (~0.45 B: a 16-layer SmolVLM2-500M vision-language backbone with a
frozen vision encoder, plus a flow-matching action expert at
`expert_width_multiplier 0.75`, 10 denoising steps). Two 640×480 RGB views and
the 6-D joint-position state go in; one 50-step chunk of absolute 6-D joint
targets comes out; the next chunk is prefetched in the background and blended in by RTC.

### Observation → action contract

| Direction | Key | Shape | Notes |
| --- | --- | --- | --- |
| in | `observation.images.camera1` → `front` | `(1, 3, 480, 640) float32 [0,1]` | fixed front/overview camera |
| in | `observation.images.camera2` → `wrist` | `(1, 3, 480, 640) float32 [0,1]` | arm-mounted camera |
| in | `observation.state` | `(1, 6)` float32 | joint positions, **degrees** (lerobot SO-ARM scale) |
| in | `task` | str | `"place the erase on the blue square"` |
| out | action chunk | `(50, 6)` float32 | absolute joint positions, **degrees** |

Both views are internally letterboxed to 512×512 by the policy's own
`resize_imgs_with_padding`, so the manifest only requires ≥224×224.

### Camera aliasing — which view goes where

The runner first re-keys the robot's sensors onto the VLA slots using
`robots/so101_follower/robot.yaml`'s `vla_feature_key` (`top` → `camera1`,
`wrist` → `camera2`); the manifest's `image_preprocessing.aliases` then rename
those slots to this checkpoint's own input-feature keys.

| Robot sensor | VLA slot | Checkpoint key |
| --- | --- | --- |
| `top` | `observation.images.camera1` | `observation.images.front` |
| `wrist` | `observation.images.camera2` | `observation.images.wrist` |

This mapping is load-bearing and verified numerically
(`tests/integration/test_smolvla_eraser_place_rskill.py`): replaying a real
training frame through the manifest wiring reproduces the recorded teleop chunk
to a per-joint MAE of **0.15 – 1.46** over all 50 steps (stochastic sampler, so
it varies run to run; the test's ceiling is 5.0). Swapping the two aliases
degrades it to **1.04 – 44.27**.

### Real-Time Chunking (RTC)

A 50-step chunk covers 1.67 s of a 30 Hz arm, and the arm keeps moving while
the next chunk is computed, so a plain hand-off lands a fresh plan on a robot
that is no longer where the plan assumed. RTC guides the *prefetched* chunk
inside the flow-matching denoiser to agree with the executing chunk's unconsumed
tail, then replaces that tail the moment it lands. This manifest enables it:

```yaml
policy_extras:
  chunk_prefetch: true          # required by rtc; see below
  rtc:
    enabled: true               # false (or no rtc block) = byte-identical to pre-RTC
    execution_horizon: 10       # steps over which the guidance decays to free
    max_guidance_weight: 10.0   # cap on the per-step guidance weight
    prefix_attention_schedule: ones  # zeros | ones | linear | exp
```

`ones` was chosen by measurement. It holds the first executed action of a new
chunk at full weight; `exp` decays it to 0.57–0.78 depending on the inference
delay, leaving 22–43% of the inter-chunk disagreement in the seam. On a
calibrated out-of-distribution sweep `ones` gave mean/worst seam discontinuities
of 15.3°/20.9° against `exp`'s 18.6°/27.3°; on a 10-task LIBERO-Spatial sweep
(in-distribution) the two were indistinguishable — same 4/10 successes, same
seam statistics. Raising `max_guidance_weight` (10 → 50) or `execution_horizon`
(10 → 25) changed nothing: the guidance is a soft pull that halves the gap to
the previous tail, never a clamp.

`debug: true` is the fifth accepted key (lerobot-side diagnostics). Anything
else is a `ROSConfigError` at load — a typo cannot silently disable the blend.

**Requires `chunk_prefetch`**: without an overlapping prefetch there is no
tail to blend, so the loader refuses rather than downgrading. The deploy runner
(`rskill_runner_node.py`) defaults `policy_extras.chunk_prefetch` to true, but
`openral sim run` and `openral benchmark run` build the extras straight from
this manifest, so the flag is set here explicitly. The default
`chunk_prefetch_at` (20) leads the `execution_horizon` (10), so it needs no
override. A lead *below* the horizon is allowed but logs
`chunked_executor.rtc_prefetch_below_horizon`, and the blend runs over the
shorter lead.

Supported on both the **PyTorch** runtime (lerobot's `RTCProcessor`, this
manifest's `runtime: pytorch`) and the **TensorRT** runtime (`OPENRAL_SMOLVLA_TRT=1`,
OpenRAL Pro), which serves the guidance from a single engine whose weights are
fed at runtime. RTC is gated to the flow-matching families (`smolvla`, `pi05`)
and refuses bitsandbytes-quantized weights (the guidance backpropagates through
the denoiser every step); this bf16 skill is unaffected.

### Joint units — degrees

State and action are on the lerobot SO-ARM scale this repo models as
**degrees** (the normalizer stats span `observation.state` −102.9 … +101.1 and
`action` −103.8 … +103.4 — radians would be ±3.14). OpenRAL's `JointState` /
`Action` contract is radians, so the skill runner converts deg↔rad at the policy
boundary. The manifest declares `action_contract.joint_units: degrees`
explicitly rather than relying on the stats-magnitude heuristic; a wrong guess
drives the arm into its joint limits.

### Home pose

`starting_pose` is the real home pose recovered from the training data (not
an SRDF default, not episode 0's start). The operator starts and ends there:
per-joint medians over all 25 episodes' first and last frames agree to two
decimals:

| | `shoulder_pan` | `shoulder_lift` | `elbow_flex` | `wrist_flex` | `wrist_roll` | `gripper` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| first-frame median | −7.21 | −102.68 | 95.12 | 56.70 | 6.15 | 1.95 |
| last-frame median | −7.21 | −102.68 | 94.59 | 56.70 | 6.15 | 1.95 |

(lerobot units.) The median, not the mean: a few `wrist_flex` long-start
outliers reach 74.46 and drag the mean to 59.02, while the median (56.70)
matches the last-frame median. `shoulder_lift` has std 0.09, i.e. a hard
mechanical home stop.

**Units are mixed**, per the OpenRAL joint-channel contract:

- the five arm joints convert degrees → radians;
- the checkpoint's **gripper channel is lerobot `[0, 100]`, not an angle**,
  while OpenRAL's HAL surface is normalized `[0, 1]`. The manifest's
  `action_contract.gripper_scale: 100` converts both directions at the policy
  boundary. `SO100FollowerHAL._obs_to_positions` and `MujocoArmHAL`'s
  `AFFINE_LOW_HIGH` read mode expose the same `[0, 1]` public surface. So
  lerobot 1.95 → `0.0195` (jaws essentially closed), **not**
  `radians(1.95) = 0.034`, which would command a slightly open jaw.

Two arm channels are clamped to the SO-101 manifest limits (see below); both
clamps are ≤ 5° and stay inside the observed home spread, so the first VLA tick
still sees an in-distribution pose.

```yaml
starting_pose: [-0.1258, -1.7453, 1.5708, 0.9897, 0.1074, 0.0195]
```

### Known limitation — the training envelope overshoots the SO-101 limits

The teleop data reaches slightly past the SO-101 MJCF `new_calib` limits carried
by `robots/so101_follower/robot.yaml`:

| Joint | Training extreme | Robot limit |
| --- | --- | --- |
| `shoulder_lift` | −103.8° | −100.0° (−1.7453 rad) |
| `elbow_flex` | +97.0° | +90.0° (+1.5708 rad) |
| `wrist_flex` | +103.4° | +95.0° (+1.6581 rad) |

These are tails of a per-arm servo calibration, not a different kinematic
chain, but the safety kernel clamps or rejects anything past the manifest
limits: expect clipping at the top of the `elbow_flex` / `wrist_flex` range. **Do not widen the robot manifest to accommodate this checkpoint:** the
limits are the mechanical contract, and loosening them is a safety-WG decision
with a hazard-log entry (CLAUDE.md §3 "Safety"), not a packaging change.

## How it was trained

| Field | Value |
| --- | --- |
| Weights repo | [`OpenRAL/rskill-smolvla-so101-eraser_place`](https://huggingface.co/OpenRAL/rskill-smolvla-so101-eraser_place) (mirror, pinned `@7a9a8a0`) |
| Source repo | [`makermods/smolvla_makermods_eraser_place_unblurry_real_2026-07-31_17-35-54`](https://huggingface.co/makermods/smolvla_makermods_eraser_place_unblurry_real_2026-07-31_17-35-54) |
| Base model | [`lerobot/smolvla_base`](https://huggingface.co/lerobot/smolvla_base) |
| Paper | [arXiv:2506.01844](https://arxiv.org/abs/2506.01844) — *SmolVLA* |
| License | Apache-2.0 (code + weights) |
| Parameters | 450.0 M (measured on load) |
| Training data | [`makermods/eraser_place_unblurry_real`](https://huggingface.co/datasets/makermods/eraser_place_unblurry_real) — 25 episodes, 10 534 frames @ 30 FPS, 1 task |
| Training | 20 000 steps, batch 32, AdamW lr 1e-4, cosine decay, seed 1000, lerobot 0.6.0 |
| Precision | fp32 at rest (1.2 GB `model.safetensors`); loaded bf16 |

### Why the weights are mirrored

`weights_uri` points at this repo, not upstream, so the weights stay
available if the upstream repo is deleted. `model.safetensors` is
byte-identical to upstream (sha256
`58d656e494a3143c00b19261a14f2b312656751cedd98253ab8a5f3fbcc73609`, checked
against the upstream LFS digest before upload) and the URI is pinned to a
commit SHA so loads are reproducible (CLAUDE.md §1.8).

Mirroring prevents a real failure mode: one since-removed sibling so101 SmolVLA
skill pointed at a third-party repo that went gated after packaging (deploying
needed `HF_HUB_OFFLINE=1` and a warm cache), and another pointed at an upstream
repo that was later deleted, making it unloadable.

The mirror carries only the 7 root inference files, not the 20
`checkpoints/<step>/` training snapshots (≈ 21 GB with optimizer state) upstream
also holds. Every OpenRAL fetch path here is a per-file `hf_hub_download`, never
a `snapshot_download`.

## Supported robots

| Robot | Embodiment tag | Status | Notes |
| --- | --- | --- | --- |
| SO-101 follower | `so101_follower` | ⚡ experimental | Checkpoint + dataset record lerobot 0.6.0's unified `so_follower` type, which does not distinguish SO-100 from SO-101; the arm was confirmed out-of-band to be an SO-101. Numerically verified against the training data; **not yet run on hardware from OpenRAL**. |

## Sensors required

| Key | Modality | Min resolution | Format |
| --- | --- | --- | --- |
| `observation.images.camera1` | RGB | 224 × 224 (trained 640 × 480) | `float32` |
| `observation.images.camera2` | RGB | 224 × 224 (trained 640 × 480) | `float32` |
| `observation.state` | proprioception | `(6,)` | `float32` |

## Manifest summary

| Field | Value |
| --- | --- |
| `name` | `OpenRAL/rskill-smolvla-so101-eraser_place` |
| `version` | `0.1.0` |
| `license` | `apache-2.0` |
| `role` / `kind` | `s1` / `vla` |
| `model_family` | `smolvla` |
| `embodiment_tags` | `so101_follower` |
| `runtime` / `quantization.dtype` | `pytorch` / `bf16` |
| `weights_uri` | `hf://OpenRAL/rskill-smolvla-so101-eraser_place@7a9a8a0` (pinned mirror) |
| `chunk_size` / `n_action_steps` | 50 / 50 |
| `policy_extras.rtc` | enabled; `execution_horizon` 10, `max_guidance_weight` 10.0, schedule `ones` |
| `action_contract` | 6-D `joint_positions`, `joint_units: degrees` |
| `latency_budget.per_chunk_ms` | 400 (**191 ms measured**, RTX 4070 Laptop) |
| `min_vram_gb.bf16` | 1.5 (**1.19 GiB peak measured**) |
| `reward_rskill_name` | `OpenRAL/rskill-robometer_4b-any-general` |
| `is_commercial_use_allowed` | `true` (Apache-2.0) |

Full schema: [`openral_core.schemas.RSkillManifest`](../../python/core/src/openral_core/schemas.py).

## Reproduction

```bash
just sync --group sim --group dataset --group opencv --inexact

# Replays a real training frame through the manifest's wiring and compares the
# emitted 50-step chunk against the recorded teleop actions.
uv run pytest tests/integration/test_smolvla_eraser_place_rskill.py -q
```

## Evaluation

No benchmarks shipped: there is no simulated twin of this scene, OpenRAL has
not run the checkpoint on hardware, and the upstream model card reports no
success rates. The integration test above checks wiring / fidelity against the
training distribution, **not** task success.

## License

This rSkill package (`rskill.yaml`, `README.md`, `media/`) is **Apache-2.0**.
The mirrored weights in this repo are byte-identical to
`makermods/smolvla_makermods_eraser_place_unblurry_real_2026-07-31_17-35-54`
and remain **Apache-2.0** as published by the author, as is the training
dataset. Commercial use is allowed.

## See also

- [`robots/so101_follower/robot.yaml`](../../robots/so101_follower/) — RobotDescription manifest.
- [`scenes/deploy/so101_bench.yaml`](../../scenes/deploy/so101_bench.yaml) — paired real-hardware deploy scene.
- [`rskills/molmoact2-so101-nf4`](../molmoact2-so101-nf4/) — sibling SO-101 policy skill (MolmoAct2, not SmolVLA).
- [`docs/reference/vla_compatibility.md`](../../docs/reference/vla_compatibility.md) — VLA × Robot × Sim matrix.
- [CLAUDE.md §3](../../CLAUDE.md) — rSkill packaging contract.
