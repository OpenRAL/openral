# rSkills Reference

rSkills are HuggingFace-Hub-shaped packages — manifest + weights + reproducible `eval/` — loaded via `rSkill.from_pretrained(...)` and gated by license, embodiment tags, and capabilities. See [CLAUDE.md §3](https://github.com/OpenRAL/openral/blob/master/CLAUDE.md) for packaging details.

## Install & manage

```bash
openral rskill search aloha                    # discover skills on the OpenRAL Hub org
openral rskill search --kind detector --license apache-2.0   # facet filters
openral rskill search --family pi05 --json     # programmatic / scriptable output
openral rskill install OpenRAL/rskill-smolvla-franka_panda-libero_spatial
openral rskill list                # list in-tree + installed rSkills
openral rskill check               # which installed rSkills run on this host?
```

`rskill install` expects an `org/name` Hub id. A bare name (e.g. `rskill-smolvla-franka_panda-libero_spatial`)
fails fast with the canonical `OpenRAL/…` suggestion rather than a raw Hub 404 — use
`rskill search` if you don't know the id.

`rskill search` makes one server-side Hub call to list the `OpenRAL` org
filtered on the `rskill` model-card tag (every published rSkill card carries
`OpenRAL` + `rskill` from the publisher), fetches each hit's `rskill.yaml`
concurrently, and matches `QUERY` locally and case-insensitively — every
whitespace-separated token must appear in the repo id, manifest name,
description, model family, kind, role, embodiment tags, or Hub tags (so
`rskill search pick place` and `rskill search so101 pen` both work).

Facet flags (`--kind`/`--role`/`--embodiment`/`--license`/`--family`) narrow
further; `--limit` caps the number of rows *shown* (not the number of repos
inspected). Results are sorted by repo id and print a paste-able `repo_id`
table with a `local` column: `in-tree` (a matching manifest exists under
`rskills/`), `installed` (present in the local rSkill registry), or `—`. The
same lookup is available programmatically as
`openral_rskill.search_hub_rskills(...) -> HubRSkillSearchResult`.

**Updating a robot from 0.4.0.** Load every skill once while the robot has internet. The
Hugging Face client of 0.4.0 (1.13) did not store which files a repo has. Without that list
OpenRAL cannot tell whether a cached skill is complete, so it refuses the skill while the Hub
cannot be reached (`rskill.hub_unavailable_cache_not_used` in the log). It does not matter
whether the manifest names a branch or a commit. SmolVLA skills need this too: they read their
backbone's tokenizer and settings from a second repo, at a commit OpenRAL pins. A robot whose
cache holds another commit of it does not start the skill offline, also not with
`HF_HUB_OFFLINE=1`, until it was loaded online once. π0.5 skills with a `processors:` block
do not. One load online stores the list; files already in the cache are not downloaded again.
A robot without internet needs `HF_HUB_OFFLINE=1`, which loads the cache as it is, even if a
file is missing.

Stop the sidecars of the old version too, if any still run (a kept-alive Isaac scene, or one
started by hand). Every reply of a sidecar now names what it loaded, and a sidecar that does
not is refused.

**When to restart a sidecar skill.** Three cases are not repaired without the operator:

- A GR00T or RLDX skill that runs in a sidecar uses the upstream server, which does not name
  what it loaded in its replies. OpenRAL compares the record that its launcher
  (`tools/rldx_sidecar.py`) gives the server and leaves on this machine: when the skill starts
  and, if another process has the port, before each request and after its answer. The record has
  to be that of the process that has the port. Another model is still accepted if it was started
  without that launcher: if there is no record of the process on the port, OpenRAL only logs a
  warning. A sidecar with the same model that took the place of the first one is accepted, too.
  Where the owner of a port cannot be read (a server on another machine, in another container or
  of another user), the record alone decides, and a second start on the port stops the running
  skill: restart the run then.
- A request that timed out is still carried out when the sidecar was only slow. In simulation
  the scene can then be a step ahead of the policy. Restart the episode if that matters.
- A sidecar that was replaced during an episode is refused for the rest of it. In a deploy the
  goal fails, and the next goal uses the new sidecar after its reset; a simulated scene that
  was replaced needs a restart of the deploy. `openral sim run` and `openral benchmark run` stop
  with the error: start them again.

A run that was killed can leave its sidecar on the port, and OpenRAL ends only sidecars it
started itself. The next run with other weights is refused; the error names the port. The next
run with the same weights uses the sidecar and leaves it running, so it keeps its GPU memory
until you stop it. `ss -ltnp` shows the process in both cases. A sidecar that the run which
started it is ending is not used: the next run waits until it is gone, 15 s at most, and starts
its own.

With `HF_HUB_OFFLINE=1` the cache is used as it is, without a check that it is complete. Load
or install the skill online once before the robot goes offline.

**Gated (OpenRAL Pro) rSkills.** `tools/rskill_publisher.py --publish --gated`
publishes a premium rSkill to a public repo with Hugging Face **manual** access
approval (any licence); the Hub's gating is the
only enforcement. When you lack access, `rskill search` lists the repo from
its public model card and marks it `Pro (request access)`, and `rskill
install` / `rSkill.from_pretrained` fail with
`OpenRAL Pro rSkill '<repo>' is gated — request access at https://huggingface.co/<repo> …`.

**Catalog card contract.** Every published card (private, public or gated)
carries the reserved tags `rskill-kind:<kind>`, `rskill-role:<role>`,
`embodiment:<tag>` (one per tag) and `rskill-license:<posture>`, plus an
`openral:` front-matter mapping with exactly `description`, `min_vram_gb`
(the active dtype's entry of a per-dtype map, else the smallest; or null),
`latency_ms` (`latency_budget.per_chunk_ms`), `runtime` and `dtype`.

## Discovery views (`SKILL.md`)

Each `rskills/<id>/` also carries a generated `SKILL.md` — a standard agent-skill
view (YAML `name` + `description` frontmatter, rSkill fields under `metadata:`) so
tools that read the agent-skill format can **discover** OpenRAL rSkills. It is
**discovery-only**: an agent can use it to *select* a skill, but execution always
goes through `rSkill.from_pretrained` + the robot HAL — markdown cannot hold
weights or the typed capability/license gates. `rskill.yaml` remains the single
source of truth (CLAUDE.md §1.3); regenerate (never hand-edit) with:

```bash
python tools/generate_rskill_skillmd.py            # all rskills/<id>/
python tools/generate_rskill_skillmd.py --check    # CI: fail if any are stale
```

The same `SKILL.md` is mirrored to each `OpenRAL/rskill-*` Hub repo.

## VLA policy rSkills

All entries are published under `OpenRAL/rskill-*` on HuggingFace Hub and exercised end-to-end by a config in [`scenes/`](https://github.com/OpenRAL/openral/tree/master/scenes/).

| rSkill | Backbone / family | Embodiment | License |
|---|---|---|---|
| [`smolvla-libero`](https://github.com/OpenRAL/openral/tree/master/rskills/smolvla-libero/) | SmolVLA fine-tuned | `franka_panda` | Apache-2.0 |
| [`smolvla-metaworld`](https://github.com/OpenRAL/openral/tree/master/rskills/smolvla-metaworld/) | SmolVLA fine-tuned | `sawyer` | Apache-2.0 |
| [`smolvla-maniskill-franka`](https://github.com/OpenRAL/openral/tree/master/rskills/smolvla-maniskill-franka/) | SmolVLA trained on ManiSkill LiftCube (no in-tree scene for it) | `franka_panda` | unknown (no upstream license) |
| [`xvla-libero`](https://github.com/OpenRAL/openral/tree/master/rskills/xvla-libero/) | xVLA (Florence-2) | `franka_panda` | Apache-2.0 |
| [`act-libero`](https://github.com/OpenRAL/openral/tree/master/rskills/act-libero/) | ACT | `franka_panda` | Apache-2.0 |
| [`molmoact2-libero-nf4`](https://github.com/OpenRAL/openral/tree/master/rskills/molmoact2-libero-nf4/) | MolmoAct2 (Molmo2-ER VLM + flow-matching, ~5.5 B); bf16 default, NF4 `int4` variant | `franka_panda` | Apache-2.0 |
| [`molmoact2-so101-nf4`](https://github.com/OpenRAL/openral/tree/master/rskills/molmoact2-so101-nf4/) | MolmoAct2 SO-101 checkpoint; bf16 default, NF4 `int4` variant | `so101_follower` | Apache-2.0 |
| [`pi05-libero-int8`](https://github.com/OpenRAL/openral/tree/master/rskills/pi05-libero-int8/) | π0.5 LLM.int8 — fits 8 GB, but costs task success vs bf16 (see the rSkill README) | `franka_panda` | Gemma Terms of Use weights (commercial OK) |
| [`act-aloha`](https://github.com/OpenRAL/openral/tree/master/rskills/act-aloha/) | ACT (Action Chunking Transformer) | `aloha_bimanual` | Apache-2.0 |
| [`act-aloha-insertion`](https://github.com/OpenRAL/openral/tree/master/rskills/act-aloha-insertion/) | ACT insertion checkpoint — *custom example* | `aloha_bimanual` | Apache-2.0 |
| [`diffusion-pusht`](https://github.com/OpenRAL/openral/tree/master/rskills/diffusion-pusht/) | Diffusion Policy | `pusht_2d` | Apache-2.0 |
| [`3d-diffuser-actor-rlbench`](https://github.com/OpenRAL/openral/tree/master/rskills/3d-diffuser-actor-rlbench/) | 3D Diffuser Actor keyframe policy for RLBench PerAct tasks | `franka_panda` | MIT — CoppeliaSim/PyRep sidecar runtime |
| [`rldx1-ft-libero-nf4`](https://github.com/OpenRAL/openral/tree/master/rskills/rldx1-ft-libero-nf4/) | RLWRLD RLDX-1 (Qwen3-VL-8B + MSAT, ~6.9 B) | `franka_panda` | RLWRLD non-commercial — sidecar runtime |
| [`rldx1-ft-gr1-nf4`](https://github.com/OpenRAL/openral/tree/master/rskills/rldx1-ft-gr1-nf4/) | RLDX-1 (GR1 bimanual) | `gr1` | RLWRLD non-commercial — sidecar runtime |
| [`rldx1-ft-rc365-nf4`](https://github.com/OpenRAL/openral/tree/master/rskills/rldx1-ft-rc365-nf4/) | RLDX-1 (RoboCasa365 fine-tune) | `panda_mobile` | RLWRLD non-commercial — sidecar runtime |
| [`xr1-robocasa`](https://github.com/OpenRAL/openral/tree/master/rskills/xr1-robocasa/) | Xiaomi Robotics XR-1 RoboCasa | `panda_mobile` | Apache-2.0 — pinned custom-code sidecar |
| [`xr1-robocasa365`](https://github.com/OpenRAL/openral/tree/master/rskills/xr1-robocasa365/) | Xiaomi Robotics XR-1 RoboCasa365 | `panda_mobile` | Apache-2.0 — temporal custom-code sidecar |
| [`xr1-vlabench`](https://github.com/OpenRAL/openral/tree/master/rskills/xr1-vlabench/) | Xiaomi Robotics XR-1 VLABench | `franka_panda` | Apache-2.0 — sidecar, bf16 default; the NF4 `int4` variant (OpenRAL Pro) live-validated at 3.66 GiB VRAM |
| [`rldx1-ft-simpler-widowx-nf4`](https://github.com/OpenRAL/openral/tree/master/rskills/rldx1-ft-simpler-widowx-nf4/) | RLDX-1 (SimplerEnv WidowX fine-tune) | `widowx` | RLWRLD non-commercial — sidecar runtime |
| [`openvla-oft-simpler-widowx-nf4`](https://github.com/OpenRAL/openral/tree/master/rskills/openvla-oft-simpler-widowx-nf4/) | OpenVLA-OFT (RLinf PPO ManiSkill3 PutOnPlateInScene25; NF4) | `widowx` | Llama 2 Community License — transformers custom-code; validated 2/5 on SimplerEnv carrot |
| [`gr00t-n17-libero`](https://github.com/OpenRAL/openral/tree/master/rskills/gr00t-n17-libero/) | NVIDIA Isaac GR00T N1.7 (3B, Cosmos-Reason2-2B VLM backbone) | `franka_panda` | NVIDIA Open Model License (commercial OK) — in-process lerobot `GrootPolicy`, backbone-only NF4 |
| [`gr00t-n17-b1k-turning-on-radio`](https://github.com/OpenRAL/openral/tree/master/rskills/gr00t-n17-b1k-turning-on-radio/) | Official 2026 BEHAVIOR-1K GR00T N1.7 `turning_on_radio` checkpoint | `r1pro` | NVIDIA Open Model License, commercial OK (per the organizers' pinned runtime); evaluator bridge + deploy-sim, pinned Isaac-GR00T Python 3.10 sidecar by default (in-process via `OPENRAL_BEHAVIOR_GROOT_RUNTIME=inprocess`), 61-D state / atomic 23-D mixed action |
| [`rskill-smolvla-so101-eraser_place`](https://github.com/OpenRAL/openral/tree/master/rskills/rskill-smolvla-so101-eraser_place/) | SmolVLA SO-101 "place the erase on the blue square" checkpoint (makermods, 25 real teleop episodes) | `so101_follower` | Apache-2.0 — weights mirrored at `OpenRAL/rskill-smolvla-so101-eraser_place`; chunk verified against the training data |
| [`smolvla-so101-leisaac-pick-orange`](https://github.com/OpenRAL/openral/tree/master/rskills/smolvla-so101-leisaac-pick-orange/) | SmolVLA SO-101 LeIsaac PickOrange (60 Isaac Sim teleop episodes, three oranges onto a plate) | `so101_follower` | Apache-2.0 — weights stay upstream; LeIsaac motor-unit `joint_calibration`, 60 Hz, Isaac Sim 6.x scene |
| [`pi05-droid-jointpos-arena`](https://github.com/OpenRAL/openral/tree/master/rskills/pi05-droid-jointpos-arena/) | π0.5 DROID joint-position (openpi `pi05_droid_jointpos`, the checkpoint Isaac Lab-Arena evaluates; lerobot port) | `droid_franka_robotiq` | weights treated as non-commercial (the port states no license) — weights stay upstream; 7 joint deltas + absolute gripper, 15 Hz, Isaac Sim Arena `banana_in_bowl` scene |
| [`pi05-metal-pick-place`](https://github.com/OpenRAL/openral/tree/master/rskills/pi05-metal-pick-place/) | π0.5 + MakerMods' LoRA (`makermods/pi05_metal_pick_place_lora`, r=16, merged into `lerobot/pi05_base` at load via `base_weights_uri`), cube pick-and-place, 100 real teleop episodes | `makermods_metal` | Gemma Terms of Use base weights (commercial OK); LoRA + dataset Apache-2.0 — degrees + gripper stroke, 30 Hz, 50-step chunks |
| [`act-pen-holder-bi`](https://github.com/OpenRAL/openral/tree/master/rskills/act-pen-holder-bi/) | ACT (`makermods/act_pen_holder_bi`, trained on lerobot 0.6.0, chunk 100), two-arm pen into pen cup, 41 real teleop episodes; top + two wrist views (`wrist_left` / `wrist_right` aliased to `left_wrist` / `right_wrist`) | `makermods_metal_station` | Apache-2.0 — degrees + gripper stroke, 30 Hz, 100-step chunks; closed-loop transfer to the MuJoCo twin is not demonstrated (see its README) |
| [`smolvla-robotwin`](https://github.com/OpenRAL/openral/tree/master/rskills/smolvla-robotwin/) | SmolVLA finetuned on RoboTwin 2.0 (50 bimanual SAPIEN tasks) | `aloha_agilex` | Apache-2.0 — py3.12 SAPIEN sidecar |
| [`lingbot-vla-4b-robotwin`](https://github.com/OpenRAL/openral/tree/master/rskills/lingbot-vla-4b-robotwin/) | LingBot-VLA 1.0 (4 B, Qwen2.5-VL-3B + flow-matching expert), RoboTwin post-train | `aloha_agilex` | Apache-2.0 |
| [`lingbot-va-galaxea-a1-fruit-placement`](https://github.com/OpenRAL/openral/tree/master/rskills/lingbot-va-galaxea-a1-fruit-placement/) | LingBot-VA fruit placement | `galaxea_a1` | Apache-2.0 |
| [`rskill-internvla_n1-mobile_base-vln`](https://github.com/OpenRAL/openral/tree/master/rskills/rskill-internvla_n1-mobile_base-vln/) | InternVLA-N1 / DualVLN navigation (Qwen2.5-VL-7B + NextDiT; bf16, NF4 with Pro) | `mobile_base` | CC-BY-NC-SA-4.0 weights (non-commercial) |
| [`smolvla-vlabench`](https://github.com/OpenRAL/openral/tree/master/rskills/smolvla-vlabench/) | SmolVLA finetuned on VLABench (`lerobot/vlabench_unified`, 97 tasks) — integration baseline, 0% on current tasks | `franka_panda` | Apache-2.0 |
| [`cosmos3-edge-libero-bf16`](https://github.com/OpenRAL/openral/tree/master/rskills/cosmos3-edge-libero-bf16/) | NVIDIA Cosmos 3 Edge world action model, LIBERO finetune (`lerobot/Cosmos3-Edge-Policy-LIBERO`); in-process lerobot `Cosmos3Policy` as an action policy (not the `cosmos3-edge` reasoner) | `franka_panda` | OpenMDW-1.1 (commercial OK); LIBERO scenes only |
| [`lingbot-vla-v2-robotwin-bf16`](https://github.com/OpenRAL/openral/tree/master/rskills/lingbot-vla-v2-robotwin-bf16/) | LingBot-VLA 2.0 (6.38 B), LeRobot-format RoboTwin checkpoint; in-process on lerobot, no sidecar | `aloha_agilex` | Apache-2.0 |
| [`nat-vla-so101-pretrained-bf16`](https://github.com/OpenRAL/openral/tree/master/rskills/nat-vla-so101-pretrained-bf16/) | NaT VLA (450 M, LFM2-VL-450M writing NAT action tokens), multi-robot pretrained checkpoint, zero-shot on SO-101; in-process (lerobot `nat_vla`) | `so101_follower` | LFM Open License v1.0 (`lfm1.0`; commercial only under $10M revenue, treated as not commercial-allowed) |

`XiaomiRobotics/Xiaomi-Robotics-1-5B` is intentionally absent: its only model
artifact is a raw `model_states.pt` post-training seed with no processor or
direct inference contract. Package a resulting task post-train, not the seed.

## Perception rSkills (`kind: detector`)

Object-detection rSkills emit `ObjectsMetadata` (2-D detections lifted to 3-D in the deploy graph) instead of an `Action`.

| rSkill | Backbone | Notes |
|---|---|---|
| [`rtdetr-coco-r18`](https://github.com/OpenRAL/openral/tree/master/rskills/rtdetr-coco-r18/) | RT-DETR R18 (COCO) | lightweight ONNX export |
| [`rtdetr-v2-r50vd`](https://github.com/OpenRAL/openral/tree/master/rskills/rtdetr-v2-r50vd/) | RT-DETR v2 R50vd (COCO) | higher-accuracy fp32 ONNX export; OpenRAL Pro's NVMM tier builds a TensorRT engine from it |
| [`locateanything-3b-nf4`](https://github.com/OpenRAL/openral/tree/master/rskills/locateanything-3b-nf4/) | NVIDIA LocateAnything-3B; bf16 default, NF4 `int4` variant | open-vocabulary grounding; runs via the `VLM_SIDECAR` detector tier (out-of-process sidecar); dynamic reasoner-driven query via the read-only `locate_in_view` tool |
| [`omdet-turbo-indoor`](https://github.com/OpenRAL/openral/tree/master/rskills/omdet-turbo-indoor/) | OmDet-Turbo Swin-tiny (`omlab/omdet-turbo-swin-tiny-hf`) | **Apache-2.0** open-vocabulary detector run **in-process** over a fixed ~266-class curated indoor vocabulary; `engine: zeroshot_hf` → `DetectorTier.ZEROSHOT_HF`; `mode: continuous` background producer, far more than the 80 COCO classes |
| [`omdet-turbo-locator`](https://github.com/OpenRAL/openral/tree/master/rskills/omdet-turbo-locator/) | OmDet-Turbo Swin-tiny (`omlab/omdet-turbo-swin-tiny-hf`) | **Apache-2.0** on-demand sibling — same weights/engine, `mode: on_demand`; the reasoner prompts it via `locate_in_view`. Lightweight, real-time, in-process alternative to the 3B LocateAnything VLM |
| [`sam3-locator`](https://github.com/OpenRAL/openral/tree/master/rskills/sam3-locator/) | Meta SAM 3 (`facebook/sam3`, gated) | on-demand drop-in replacement for `omdet-turbo-locator`; `engine: sam3_hf` → `DetectorTier.SAM3_HF`, in-process, one text-prompted pass per query label (~53 ms per label in bf16 on an RTX 5090, 1.6 GB). Weights under Meta's SAM License (commercial use allowed, field-of-use bans), declared `license: proprietary` |
| [`sam3-continuous`](https://github.com/OpenRAL/openral/tree/master/rskills/sam3-continuous/) | Meta SAM 3 (`facebook/sam3`, gated) | `mode: continuous` sibling of `sam3-locator` — same weights/engine, an always-on producer over a short fixed vocabulary (`["box"]`, one pass per label, node-capped at 2 Hz). Each detection carries its mask outline (`ObjectDetection2D.contour`), drawn on the robot console's camera tile. Select it with `object_detector_manifest: sam3-continuous` in a deploy scene's `runtime:` block. `license: proprietary` (SAM License) |

[`rskill-sam2_1-any-grasped_object_mask`](https://github.com/OpenRAL/openral/tree/master/rskills/rskill-sam2_1-any-grasped_object_mask/) (`kind: segmenter`, SAM 2.1 Hiera-small, Apache-2.0) emits a grasped-object mask from a point prompt at the tool center point, not detections. [`sam3-grasped-object-mask`](https://github.com/OpenRAL/openral/tree/master/rskills/sam3-grasped-object-mask/) (`kind: segmenter`, `engine: sam3_hf`, SAM License → `license: proprietary`) answers the same prompts with SAM 3's tracker head on the backbone it shares with a SAM 3 locator in the same process (+24 MiB). With `object_detector_manifest: sam3-continuous`, `object_detector_locators: [sam3-locator]`, object tracking on and `vision_attachment.segmenter_manifest: sam3-grasped-object-mask`, `deploy_e2e` runs all three in one `sam3_perception_node.py` process per robot: the locator also runs the continuous leg (`continuous_leg=on`) and no separate continuous-detector node or VRAM peer exists.

The RT-DETR rSkills are Apache-2.0 and runnable on any camera-equipped embodiment. They are consumed by `openral_perception_ros` (`RosImageObjectDetectorNode`) in the `openral deploy sim` / `deploy run` graph.

[`open-vision-banana-4b`](https://github.com/OpenRAL/openral/tree/master/rskills/open-vision-banana-4b/) is an on-demand referring-segmentation locator: [Open Vision Banana](https://openvisionbanana.github.io/) 4B zero-shot (FLUX.2 [klein] fine-tuned to paint perception answers), selected by `detector.engine: ovb_sidecar`. The query becomes OVB's referring-segmentation prompt; the sidecar (`tools/ovb_sidecar.py`, `diffusers==0.39.0` + `transformers==4.57.6`) paints the matching region, and `OpenVisionBananaDetector` decodes it into one box per connected region. The rSkill defaults to 1 step at 224 px (median 2.04 s per query on Jetson AGX Orin with live ZED-M frames; upstream's 28 steps at 1024 px took 200 s), so it is on-demand only. Weights are FLUX Non-Commercial (`flux_non_commercial`, gated by `OPENRAL_ALLOW_NONCOMMERCIAL=1`); the detector node needs the `ovb` dependency group. OVB's relative depth output is not used.

An OmDet-Turbo, SAM 2 or SAM 3 `weights_uri` without an `@<sha>` still loads, from the repo's moving `main`, and logs an `rskill.unpinned_weights` warning; every in-tree manifest pins one.

LocateAnything is NVIDIA non-commercial and ships as a PyTorch/custom-code artifact: bf16 from the upstream by default, plus an NF4 `int4` variant pack (OpenRAL Pro). Its executable `weights_uri` (and the variant's) must pin an immutable HF revision; the sidecar rejects unpinned custom code. Because its custom code needs `transformers==4.57.1` (incompatible with the runtime's `transformers>=5`), it runs **out-of-process** in an isolated venv (`tools/locateanything_sidecar.py`) and is driven by the `LocateAnythingDetector` backend over ZMQ — the `DetectorTier.VLM_SIDECAR` path selected for `runtime: pytorch` detector manifests. The detector-node side needs the `pyzmq` + `msgpack` client from the `locateanything` dependency group.

`omdet-turbo-indoor` / `omdet-turbo-locator` / `sam3-locator` / `sam3-continuous` run in-process under the runtime's own `transformers` (no sidecar). `torch` + `transformers` come from the `omdet` group (`just sync --group omdet`). The continuous detector evaluates its fixed manifest `labels` on every frame; it does not subscribe to `/openral/perception/detector_query`.

### Invocation mode: continuous vs on-demand

`detector.mode` (`DetectorMode`) is orthogonal to `detector.engine`: `engine` says how the model runs, `mode` says when the reasoner invokes it.

- **`continuous`** (default) — always-on background producer (`rtdetr-coco-r18`, `rtdetr-v2-r50vd`, `omdet-turbo-indoor`). Runs on the camera tee every frame and streams `ObjectsMetadata` into `WorldState.detected_objects`; the reasoner reads it passively (world state / `recall_object`), never prompts it, and it is not an ExecuteRskill tool. `build_tool_palette` collects these into `ToolPalette.continuous_detectors` so the LLM knows what is already tracked.
- **`on_demand`** — prompted open-vocab locator (`locateanything-3b-nf4`, `omdet-turbo-locator`, `sam3-locator`), invoked via the read-only `locate_in_view` tool only when the reasoner needs an object the continuous bank doesn't cover. `omdet-turbo-locator` wraps the same OmDet-Turbo weights as `omdet-turbo-indoor` (~115M, real-time, in-process) for simple "find X" queries; LocateAnything stays the higher-quality option for complex referring expressions. The `OmDetTurboDetector` backend exposes `set_query` / `detect_with_query`, so one backend serves both modes via two single-purpose rSkills.

The `locate_in_view` tool description lists the continuous detectors' class counts + keywords, so the LLM's rule is mechanical: object within continuous coverage → read world state; outside it (novel / attribute-qualified) → `locate_in_view`.

## Depth-estimator rSkills (`kind: depth_estimator`)

One RGB frame in, one depth raster out. The depth provider (`openral_perception_ros/depth_provider_node.py`) loads the skill's manifest and converts its output to metres by its `DepthEstimatorContract`, always with the camera's own calibrated focal (ADR-0138). `tools/depth_estimator_sidecar.py --manifest <rskill.yaml>` starts the backend: `runtime: pytorch` runs the in-tree sidecar for the contract's `family`; any other runtime (`tensorrt`, OpenRAL Pro) resolves through the `openral.depth_estimator_backends` entry-point group.

| Skill | Model | Output | Used by |
|---|---|---|---|
| [`rskill-da3metric_large-any-metric_depth`](https://github.com/OpenRAL/openral/tree/master/rskills/rskill-da3metric_large-any-metric_depth/) | Depth Anything 3 metric large, Apache-2.0 | `canonical_focal` (focal 300) | `DeployRuntime.estimated_depth_camera` (default) |
| [`rskill-da3_small-any-depth`](https://github.com/OpenRAL/openral/tree/master/rskills/rskill-da3_small-any-depth/) | Depth Anything 3 small, Apache-2.0 | `relative` + its own K | `DeployRuntime.slam_mono_camera` |
| [`rskill-depth_pro2_s-any-metric_depth`](https://github.com/OpenRAL/openral/tree/master/rskills/rskill-depth_pro2_s-any-metric_depth/) | Apple Depth Pro 2 S, research only (`apple-amlr`) | `metric` (given `f_px`) | `estimated_depth_rskill` alternative |

## Scene-VLM rSkills (`kind: vlm`)

`kind: vlm` rSkills are vision/video-language models used as **S2 scene-understanding** components: they answer open-ended natural-language questions about the current camera view (task-progress / success verification — "has the robot grasped the mug?", "did we drop the object?", "is the task complete?") and emit **text**, never actions. They are not localizers — use a `kind: detector` rSkill (`locate_in_view`) to find *where* an object is. A scene VLM is reached through the read-only `query_scene` reasoner tool, never `ExecuteRskill` (so `role: s2`, excluded from the actuation palette by design).

| rSkill | Backbone | Notes |
|---|---|---|
| [`qwen35-4b-nf4`](https://github.com/OpenRAL/openral/tree/master/rskills/qwen35-4b-nf4/) | Qwen3.5-4B (natively-multimodal, hybrid linear attention) | Apache-2.0; bf16 by default from the pinned upstream (~9.3 GB, a >= 12 GB GPU); its `int4` variant (OpenRAL Pro) is a pre-quantized NF4 checkpoint (~3.3 GB, fits 8 GB); runs out-of-process via `tools/qwen_vlm_sidecar.py` + the `QwenSceneVlm` backend over ZMQ; served by `openral_perception_ros.scene_vlm_node` on `/openral/perception/query_scene`; drives the reasoner's read-only `query_scene` tool |

Like the LocateAnything detector, the Qwen scene VLM runs in an **isolated sidecar venv** (its bitsandbytes / `qwen-vl-utils` / Gated-DeltaNet stack would perturb the workspace's pinned `transformers>=5.22.0,<5.23.0` runtime, and a 4B model + CUDA context should not share the `rclpy` process). The node-side ZMQ + msgpack client ships in the `qwen-vlm` dependency group (`just sync --group qwen-vlm`).

The `int4` variant's `weights_uri` (OpenRAL Pro) is a **pre-quantized** NF4 checkpoint (transformers-native `save_pretrained` layout with an embedded `quantization_config`) built by `tools/build_qwen_vlm_nf4_checkpoint.py`; it loads directly as 4-bit with no bf16 load spike. `source_repo` records the SHA-pinned upstream Apache-2.0 Qwen model (provenance). The reasoner offers `query_scene` when launched with `scene_query_available:=true`.

## Reward-monitor rSkills (`kind: reward`)

`kind: reward` rSkills are robotic **reward / progress-monitor** models that run **in parallel with a VLA policy** and score the rollout: given the VLA's camera frames + the task instruction, they emit **per-frame normalized progress (0–1)** and **per-frame success probability**. Where a scene VLM (`query_scene`) returns free text, a reward monitor returns quantitative scalars + trends. It is reached through the read-only `query_task_progress` reasoner tool, never `ExecuteRskill` (so `role: s2`, excluded from the actuation palette); the signal is **advisory** — it feeds the replanning ladder, never the motors.

| rSkill | Backbone | Notes |
|---|---|---|
| [`robometer-4b`](https://github.com/OpenRAL/openral/tree/master/rskills/robometer-4b/) | Robometer-4B (Qwen3-VL-4B reward foundation model, arXiv 2603.02115) | **Apache-2.0**; bf16 by default from the pinned upstream `robometer/Robometer-4B` (~8.9 GB, a >= 12 GB GPU); its `int4` variant (OpenRAL Pro) is the pre-quantized NF4 pack at `hf://OpenRAL/rskill-robometer_4b-any-general@554736f`, meta-loaded directly as 4-bit (~3.3 GB resident, fits 8 GB alongside a small VLA); runtime is in-process inside `openral_perception_ros.reward_monitor_node` via `RobometerInProcessReward`; served on `/openral/perception/query_task_progress`; drives the reasoner's read-only `query_task_progress` tool. |
| [`topreward-qwen3vl-4b-nf4`](https://github.com/OpenRAL/openral/tree/master/rskills/topreward-qwen3vl-4b-nf4/) | TOPReward (arXiv 2602.19313) — **zero-shot** reward on `Qwen/Qwen3-VL-4B-Instruct` via lerobot's first-party `lerobot.rewards.topreward` | **Apache-2.0** packaging (method MIT; Qwen3-VL weights keep the Qwen license). Zero-shot: no fine-tuned checkpoint — the model reads `log P("True" \| video, instruction)`; **per-frame progress (0–1)** comes from lerobot's native prefix sweep + per-episode min-max normalization. bf16 by default from the pinned upstream (~8.9 GB, a >= 12 GB GPU); the `int4` variant (OpenRAL Pro) is a pre-quantized NF4 (bitsandbytes) pack of the base VLM that fits 8 GB — 3.13 GB peak measured. Runs in-process in `reward_monitor_node` via `TOPRewardMonitor` (`reward.backend: topreward`) |

Robometer runs in-process inside the reward-monitor ROS node, using lerobot's first-party `lerobot.rewards.robometer.RobometerRewardModel` (Apache-2.0): no extra ZMQ boundary, no dedicated venv. Frames come from a node-side `RollingFrameBuffer` on the first RGB camera of `robot.yaml` (fallback `agentview_left`) and are evenly subsampled to `max_frames` (8) to fit beside the sim on 8 GB. `weights_uri` accepts the published pre-quantized OpenRAL repo or `local:///abs/dir`. `openral deploy sim --enable-reward-monitor` starts the monitor and offers the reasoner `query_task_progress`. Build and determinism notes: [`rskills/robometer-4b/README.md`](https://github.com/OpenRAL/openral/tree/master/rskills/robometer-4b/README.md).

## Playbook rSkills (`kind: playbook`)

`kind: playbook` rSkills are **symbolic, human-authored S2 decision procedures** — Markdown SOPs the reasoner *reads*, not neural policies it executes. A playbook ships a `PLAYBOOK.md` body plus a `PlaybookContract` (`trigger` natural-language retrieval key, `body_uri` path to the SOP, `composes_tools` advisory list of `ReasonerToolCall` variants the SOP uses, `done_predicate` acceptance test, `max_steps` hard tool-call bound). It carries **no weights, actuators, ROS server, or action/state contract** — the symbolic counterpart to a `vla` policy, `role: s2`, excluded from the actuation palette.

At palette-seed time the reasoner gathers the installed, capability-matched playbooks and appends their bodies to the system prompt under `## PLAYBOOKS`, so the LLM follows the relevant procedure when its trigger matches the goal. Every motion still crosses `execute_rskill` + the C++ safety kernel.

| rSkill | Procedure |
|---|---|
| [`decompose-mission`](https://github.com/OpenRAL/openral/tree/master/rskills/decompose-mission/) | break a compound goal into ordered, individually-verifiable subtasks (drives the `decompose_mission` tool → `MissionState` queue) |
| [`verify-outcome`](https://github.com/OpenRAL/openral/tree/master/rskills/verify-outcome/) | Inner-Monologue: after a skill, confirm it actually succeeded (`query_scene` / `query_task_progress`) before advancing |
| [`clarify-ambiguity`](https://github.com/OpenRAL/openral/tree/master/rskills/clarify-ambiguity/) | ask-don't-guess: resolve an ambiguous goal from memory/scene, else ask the operator; never guess on an irreversible action |
| [`preflight-reach`](https://github.com/OpenRAL/openral/tree/master/rskills/preflight-reach/) | check the target is within the embodiment's reachable workspace (vs the `## ROBOT` self-model) before a grasp; stage or hand off |
| [`stage-for-manipulation`](https://github.com/OpenRAL/openral/tree/master/rskills/stage-for-manipulation/) | move to the skill's declared pre-grasp pose (MoveIt approach) and verify before the manipulation policy runs |
| [`find-object`](https://github.com/OpenRAL/openral/tree/master/rskills/find-object/) | locate a target via `recall_object` (memory) → `locate_in_view` (live) → bounded active search before manipulation |

The reasoner also maintains a self-written **`MEMORY.md`** — a persistent semantic memory it reads each tick and edits through the typed `memory_write` / `memory_search` tools, loaded at deploy time via `openral deploy sim/run --memory-dir`. See the [Reasoner reference](reasoner.md).

## Wrapped-ROS rSkills (`kind: ros_action`)

`kind: ros_action` rSkills wrap an existing ROS 2 action/service server (MoveIt, Nav2) behind the rSkill contract instead of shipping learned weights — the `RosIntegration` block (see manifest format below) names the package, interface type, and running server, and `ROSActionRskill` builds the client at configure time. They are `role: s1` (actuation) and dispatch through `execute_rskill` + the safety kernel like any policy, but carry **no `model.safetensors`**.

A wrapped server must not move the robot where the safety kernel cannot see it, so the runner and the reasoner accept only reviewed interface types and refuse the rest, custom packages included:

| Accepted | On condition |
|---|---|
| `moveit_msgs/MoveGroup` | `result_trajectory_field` is set and the goal keeps `planning_options.plan_only: true`: OpenRAL replays the plan through the kernel |
| `nav2_msgs` `NavigateToPose`, `NavigateThroughPoses`, `FollowWaypoints`, `FollowGPSWaypoints`, `FollowPath`; `DockRobot` and `UndockRobot` (also from `opennav_docking_msgs`) | they drive only the base; on a real robot also only when their twist goes through the kernel ([Real bases](https://github.com/OpenRAL/openral/blob/master/packages/openral_nav2_bringup/README.md)) |
| `moveit_msgs` `GetMotionPlan`, `GetCartesianPath`; `nav2_msgs` `ComputePathToPose`, `ComputePathThroughPoses`, `SmoothPath`, `IsPathValid`, `Wait` | none: they move nothing |

To add a type, change the lists next to `RosIntegration` in `python/core/src/openral_core/schemas.py` in a reviewed pull request that shows the type starts no motion, or that its motion passes the kernel. A manifest cannot grant it. For an arm or a gripper, wrap a planner that returns a trajectory instead.

| rSkill | Wraps | Targets | License |
|---|---|---|---|
| [`rskill-moveit`](https://github.com/OpenRAL/openral/tree/master/rskills/rskill-moveit/) | MoveIt `MoveGroup`, one skill for every robot: the reasoner passes `{"target": "named_pose" \| "pose" \| "look_at" \| "joints", ...}` (a declared pose such as `home`, an end effector's tip to a pose, a camera aimed at a point or direction, or joint targets) and `goal_builder: moveit` lowers it per robot onto the planning group of its generated MoveIt model | every robot whose MoveIt model generates from its manifest (see the skill's `embodiment_tags`) | Apache-2.0 |
| [`rskill-nav2-navigate-to-pose`](https://github.com/OpenRAL/openral/tree/master/rskills/rskill-nav2-navigate-to-pose/) | Nav2 `NavigateToPose` (result-only; Nav2 publishes `/cmd_vel` itself) | `mobile_base` | Apache-2.0 |

`rskill-moveit` is the one MoveIt skill (it replaced the per-goal `rskill-moveit-joints`, `-eef-pose` and `-look-at`, which hard-coded the Franka). The reasoner passes `goal_params_json` with a `target`:

| `target` | Fields | Planned as |
|---|---|---|
| `named_pose` | `named_pose: "home"` | the robot's declared `arms_down_pose`, in the `openral_home` group |
| `joints` | `joints: {name: value}`, `arm` (optional when the robot has one end effector, or the joints are all home-pose joints) | a joint-space goal |
| `pose` | `pose: {position, orientation_rpy \| orientation_xyzw, frame_id}`, `arm` | the end effector's tip link at that pose |
| `look_at` | `camera`, `look_at: {target_xyz \| direction, frame_id}` | aiming that camera, in the group named after it |

`goal_builder: "moveit"` lowers the goal per robot (`openral_rskill.moveit_goal.lower_moveit_goal`) onto the joint / pose / look-at adapters, using the planning groups of the robot's generated MoveIt model.

## Manifest format

```yaml
# rskills/smolvla-libero/rskill.yaml (excerpt; full schema: openral_core.RSkillManifest)
name: "OpenRAL/rskill-smolvla-franka_panda-libero_spatial"
version: "0.1.0"
license: "apache-2.0"
role: "s1"
embodiment_tags: ["franka_panda"]
sensors_required:
  - modality: "rgb"
    vla_feature_key: "observation.images.camera1"
  # ... second RGB stream + proprioception
```

## License notes

See the [VLA license matrix](vla_compatibility.md#7-vla-license-matrix) for each VLA family's license, posture value and opt-in variable. `OPENRAL_ALLOW_NONCOMMERCIAL=1` acknowledges weights whose license does not clear commercial use: you use them for research, or you hold the rights. A commercial deployment (`OPENRAL_COMMERCIAL_DEPLOYMENT=1`) also refuses `proprietary` (vendor terms, e.g. SAM 3), `llama2` and `unknown` weights without it; elsewhere those three load with a warning. `openral rskill install` (unless given `--non-commercial`) and the depth-estimator sidecar always require it for non-commercial weights; the deploy graph (skill runner, detectors, segmenters, scene VLM, reward monitor) and every policy `openral sim run`, `openral benchmark` and `openral behavior` build require it when `OPENRAL_COMMERCIAL_DEPLOYMENT=1` (`1`/`true`/`yes`/`on`; a value that is neither yes nor no is refused). `openral deploy` checks every perception skill it is about to start before the graph comes up. In a commercial deployment a raw checkpoint URI (`hf://…`, no manifest) counts as an unknown license. Key restrictions:

- **GR00T-based checkpoints** — license is version-specific: N1/N1.5/N1.6 are NVIDIA OneWay Noncommercial (`nvidia_non_commercial`; requires `OPENRAL_ALLOW_NONCOMMERCIAL=1`); N1.7+ are NVIDIA Open Model License (`nvidia_open_model`, commercial OK).
- **LocateAnything-3B** — NVIDIA License, non-commercial research/evaluation; private HF rSkill, requires `OPENRAL_ALLOW_NONCOMMERCIAL=1` and remote-code acceptance.
- **π0, π0-FAST and π0.5 weights** — Gemma Terms of Use (`gemma`), commercial OK. openpi ships an Apache-2.0 LICENSE plus the [Gemma terms](https://ai.google.dev/gemma/terms) (the backbone is PaliGemma), and the cards of `lerobot/pi0_base`, `pi0_libero_base`, `pi0_libero_finetuned_v044`, `pi0fast-base`, `pi0fast-libero-v044`, `pi05_base` and `pi05_libero_finetuned_v044` say `gemma`. A checkpoint without a license, such as `lerobot/pi05_droid` or `lerobot/pi0fast-libero`, is not covered. The older `lerobot/pi0_old` says `apache-2.0`, but it is built on PaliGemma too, so the terms apply. The label rests on these sources and the OpenRAL maintainer's decision; Physical Intelligence has not confirmed it. Your duties:
    - Do not use the weights for anything Google's [Prohibited Use Policy](https://ai.google.dev/gemma/prohibited_use_policy) bans, or against the law.
    - When you pass on the weights or a model made from them (section 3.1 of the terms), include a copy of the terms, a `Notice` text file and the use restrictions, and mark the files you changed. `tools/rskill_publisher.py` adds `LICENSE_GEMMA.txt` and `Notice.txt` to every package with `license: gemma`, and `tools/quantize_rskill.py` to every quantized π0, π0-FAST or π0.5 pack. The copy is the version openpi ships (February 21, 2024); Google's page has the current one.
    - A port or finetune keeps its own terms: `pi05-droid-jointpos-arena` stays `permissive_research` because its author states no license.
- **π0.6 and π0.7 weights** — treated as non-commercial (`permissive_research`): the maintainer's decision does not cover them.
- **OpenVLA / OpenVLA-OFT** — Llama 2 Community License (`llama2`), whatever the finetune's card says. Commercial use is allowed below 700 million monthly active users under Meta's Acceptable Use Policy; a commercial deployment requires `OPENRAL_ALLOW_NONCOMMERCIAL=1` to accept that.
- **SAM 3** — Meta's SAM License (`proprietary`). Commercial use is allowed, but military, weapons and nuclear uses are banned, so a commercial deployment requires `OPENRAL_ALLOW_NONCOMMERCIAL=1`: the person deploying has to accept that.
- **RLDX-1** — RLWRLD non-commercial; runs as an out-of-process sidecar.
- **NaT VLA** — LFM Open License v1.0 (`lfm1.0`): commercial use only under $10M annual revenue; treated as not commercial-allowed.
- **Cosmos 3 Edge** — OpenMDW-1.1 (`openmdw-1.1`), commercial OK.
- **Depth Pro 2** — Apple Machine Learning Research Model license (`apple-amlr`): research only, revocable; requires `OPENRAL_ALLOW_NONCOMMERCIAL=1`. Weights are pulled from `apple/DepthPro2-*`, never re-hosted.

Provenance signing via sigstore is planned but not yet implemented — the loader emits an `rskill.unverified_provenance` warning on every load. Set `OPENRAL_REQUIRE_SIGNED_SKILLS=1` to fail closed.
