# Write an rSkill and publish it to the Hugging Face Hub

**Goal:** go from nothing to a published, installable rSkill.

An **rSkill** is OpenRAL's packaging format for a robot skill: a Hugging Face
Hub repo with an `rskill.yaml` manifest, a `README.md`, optional
`eval/<benchmark>.json` results, and (usually) a pointer to weights that live in
an upstream repo. The manifest adds capability checking, license surfacing,
latency budgets and registry integration, so installing a skill is as repeatable
as installing a model.

## Prerequisites

```bash
just bootstrap && just sync   # toolchain + Python workspace (see docs/contributing/toolchain.md)
uv run openral doctor         # confirm the CLI and GPU/runtime
```

Publishing also needs a Hugging Face account and a write token (`HF_TOKEN`).
Skills that use `int8`, `fp8`, NF4 or `nvfp4` weights load only with OpenRAL Pro;
the open path is `fp32`, `fp16` and `bf16` (see
[Quantize an rSkill](quantize-an-rskill.md)).

## 1. Scaffold the package

`openral rskill new` copies the template in
[`rskills/template/`](https://github.com/OpenRAL/openral/blob/master/rskills/template/)
and round-trips it through the schema, so a malformed scaffold fails
immediately. Three modes:

```bash
# (a) Introspect a published checkpoint and pre-fill model_family, chunk_size,
#     sensors_required, state_contract, image_preprocessing.aliases, weights_uri:
uv run openral rskill new pi05-pick-cube --from-hf <owner>/<repo>

# (b) Family-aware defaults without Hub introspection:
uv run openral rskill new pi05-pick-cube --family pi05 --embodiment-tag franka_panda

# (c) Interactive: prompts for owner / license / embodiment / family:
uv run openral rskill new pi05-pick-cube
```

- `--family` is one of `act | smolvla | pi05 | xvla | diffusion`.
- `--license` is any `RSkillLicensePosture` value: `apache-2.0 | mit | bsd |
  permissive_research | nvidia_non_commercial | nvidia_open_model |
  rlwrld_non_commercial | cc-by-nc-sa-4.0 | flux_non_commercial | apple-amlr |
  lfm1.0 | openmdw-1.1 | llama2 | gemma | proprietary | unknown`. Scaffolding with a
  non-commercial one needs nothing else. `openral rskill install` of it, and loading it
  in a commercial deployment (`OPENRAL_COMMERCIAL_DEPLOYMENT=1`), need
  `OPENRAL_ALLOW_NONCOMMERCIAL=1`.
- The id is `<model>-<task>` (`<model>-<robot>-<task>` works too) and must name a
  task: `pi05` alone is refused, because the Hub name is built from it. The command
  prints that name, `<owner>/rskill-<model>-<robot>-<task>`.
- `--embodiment-tag` must be a tag some `robots/*/robot.yaml` declares, or `any`
  / `custom` / `multi` (for example `so100_follower`, `franka_panda`, `aloha`).

You should see `rskills/pi05-pick-cube/{rskill.yaml,README.md,SKILL.md,eval/}`.

## 2. Fill in the manifest

Open `rskills/<id>/rskill.yaml`. The fields that matter most to consumers (see
the in-tree
[`rskills/smolvla-libero/rskill.yaml`](https://github.com/OpenRAL/openral/blob/master/rskills/smolvla-libero/rskill.yaml)
for a bf16 example):

| Field | What it does |
| --- | --- |
| `name` | `<owner>/rskill-<model>-<robot>-<task>`, the Hub repo id (enforced; see [Naming convention](#naming-convention)). |
| `license` | License **posture**; drives `is_commercial_use_allowed`. |
| `kind` | One of `vla`, `wam`, `ros_action`, `ros_service`, `detector`, `segmenter`, `depth_estimator`, `vlm`, `reward`, `playbook`. |
| `role` | Optional. The slot the `kind` runs in (`RSKILL_ROLE_BY_KIND`), filled in when omitted: `s1` for `vla` / `wam` / `ros_action` / `ros_service` / `detector` / `segmenter` / `depth_estimator`, `s2` for `vlm` / `reward` / `playbook`. A declared value that disagrees fails validation under `schema_version: "0.2"` (a `0.1` file is migrated with a warning); `s0` is never an rSkill. |
| `embodiment_tags` | Must match a robot's `RobotCapabilities.embodiment_tags`. |
| `sensors_required` | Modality, `vla_feature_key` and minimum resolution per camera. |
| `actuators_required` | Each entry needs `control_mode_semantics`; see [Manifest details](#manifest-details). |
| `runtime` / `quantization` | `pytorch` / `onnx` / `tensorrt`; `dtype` plus `min_vram_gb`. |
| `weights_uri` | `hf://<owner>/<repo>`. The rSkill does **not** copy weights. |
| `chunk_size` / `n_action_steps` | Action-chunk size and replan cadence. |
| `latency_budget.per_chunk_ms` | Contractual; enforced by sim-tier latency tests. |
| `actions` / `objects` / `scenes` | Vocabulary the reasoner's LLM palette uses to pick the skill. |
| `image_preprocessing.aliases` | Keys are VLA **slots** (the suffix of a `vla_feature_key`, e.g. `observation.images.camera1` is `camera1`), never robot sensor or scene camera names; values are the checkpoint's view names (`camera1: image`). `sim run`, `deploy sim` and `deploy run` all feed the policy slot-keyed images. A key no `sensors_required` entry declares fails the load. |

The full schema is
[`openral_core.schemas.RSkillManifest`](https://github.com/OpenRAL/openral/blob/master/python/core/src/openral_core/schemas.py).
A simple ACT or Diffusion policy can drop the pi0.5-shaped knobs
(`image_preprocessing`, `state_contract`, `processors`).

### Naming convention

The `name` is **enforced** at publish time. Hyphens are only segment
separators; every token uses underscores internally, so a name parses by a plain
`split("-")`:

```text
<owner>/rskill-<model>-<robot>-<task>   # every kind with weights, and ros_action / ros_service
<owner>/rskill-playbook-<name>          # kind: playbook
```

| Axis | Vocabulary | Example |
| --- | --- | --- |
| `<model>` | `CANONICAL_MODEL_TOKENS`, a versioned checkpoint token | `smolvla`, `gr00t_n17`, `lingbot_vla2`, `omdet_turbo` |
| `<robot>` | a robot-declared embodiment tag, or `any` / `multi` (more than one concrete robot) | `franka_panda`, `aloha_agilex`, `any`, `multi` |
| `<task>` | author-chosen, shape `^[a-z0-9][a-z0-9_]*$` only | `libero_spatial`, `pen`, `pick_place_pen`, `locator` |

For a VLA the `<model>` token must match `model_family` (a `smolvla` checkpoint
cannot be named `pi05`). Examples: `OpenRAL/rskill-smolvla-franka_panda-libero_spatial`,
`OpenRAL/rskill-moveit-multi-motion`.

The precision is not part of the id (ADR-0139). `quantization.dtype` is the
default variant and must be `fp32`, `fp16` or `bf16`, so the open runtime can load
it; `weights_uri` is its checkpoint. Quantized versions are variants of the same
rSkill:

```yaml
quantization:
  dtype: bf16
  variants:
    int4:
      # a pre-quantized pack, pinned to its Hub commit (often this rSkill's own repo);
      # omit to quantize the default weights at load
      weights_uri: hf://OpenRAL/rskill-<id>@<40-hex sha>
      benchmarks: {libero_spatial: 0.93}   # measured at int4; omit when not measured
  pro_default: int4         # what loads when OpenRAL Pro is installed and the run names no dtype
weights_uri: hf://<upstream org>/<repo>@<40-hex sha>   # the bf16 default
```

Loaders read the checkpoint for the dtype they load through
`RSkillManifest.weights_uri_for(dtype)`: the variant's own `weights_uri` when it
has one, else `weights_uri`.

A manifest has one set of processors, statistics and contracts for all its variants. So a
16- or 32-bit variant with its own `weights_uri` loads only when every file the manifest
names (`processors`, `policy_extras`, the nat_vla `dataset_uri`) is in that same checkpoint
at the same commit, and its `config.json` and processor configs match the default's apart
from the precision. Otherwise the load is refused: another checkpoint's normalisation moves
the robot wrongly without an error. Publish such weights as an rSkill of their own.

A run picks a variant with `OPENRAL_QUANTIZATION_DTYPE` or the scene's `dtype`;
when the manifest declares `variants`, asking for any other dtype is an error. Variants of 8 bits or
fewer need OpenRAL Pro to load (ADR-0123). Publish safetensors (including
bitsandbytes packs), ONNX or GGUF: the publisher refuses TensorRT engines
(`*.engine`, `*.plan`, `*.trt`), which are compiled for one GPU and are built on
the target instead.

Older ids still end in a dtype segment (`...-libero_spatial-bf16`). They stay
valid, with a publisher warning that names the dtype-free id to move to.

On a mismatch the publisher prints a suggested name (`expected_repo_name`). To
rewrite an existing manifest in one step, then refine the `<task>` slug:

```bash
uv run python tools/rskill_publisher.py rskills/<id>/ --fix-name
```

## 3. Write the README

The scaffolded `README.md` is full of `<TODO>` and `TEMPLATE_ID` markers. They are
**publish-blocking**: the documentation validator
(`openral_cli._rskill_doc_validator.validate_rskill_docs`) refuses to upload a
README that still contains them. Fill in every section: what the skill does, the
observation-to-action contract, how it was trained, supported robots, sensors
required and the license posture (keep `is_commercial_use_allowed` consistent
with `rskill.yaml::license`). Follow
[`rskills/template/README.md`](https://github.com/OpenRAL/openral/blob/master/rskills/template/README.md).

## 4. Check it runs on your robot

```bash
uv run openral detect                           # auto-provisions ./robot.yaml
uv run openral rskill check pi05-pick-cube --robot robot.yaml
```

You should see a per-section breakdown (embodiment, capability flags, GPU
runtime, GPU dtype, sensors, actuators) and whether the skill will run on this
host. With no id it walks every in-tree and installed rSkill. Options: `--json`
and `--rskills-dir`.

## 5. (Optional) Produce reproducible eval results

`eval/<benchmark>.json` is written by the **benchmark** tier. `openral sim run` is
an ad-hoc rollout that never touches your rSkill package; use it to check the
pairing, then produce the number with one of:

```bash
# Multi-scene suite (the canonical producer): writes rskills/<dir>/eval/<suite_id>.json
uv run openral benchmark run --suite libero_spatial --rskill rskills/pi05-pick-cube

# Single paper-protocol scene: writes rskills/<dir>/eval/scene_<scene_id>.json
uv run openral benchmark scene --config scenes/benchmark/<your-scene>.yaml \
  --rskill rskills/pi05-pick-cube
```

Both also write `avg_success_rate` into the manifest at `benchmarks.<id>` (a
comment-preserving edit). `--no-update-manifest` skips that; `--no-write-eval`
(`benchmark scene` only) writes nothing. Results validate against
[`openral_core.RSkillEvalResult`](https://github.com/OpenRAL/openral/blob/master/python/core/src/openral_core/schemas.py).
Roll them up with `uv run openral benchmark report [--json]`.
[Run a benchmark](../benchmark/run-a-benchmark.md) covers the suite invariants,
the `evaluated_tasks` gate, and what `reproduced_locally: true` / `false` plus
`reproduction_cli` commit you to.

## 6. Publish to the Hub

Validate first. Dry-run is the default and uploads nothing:

```bash
uv run python tools/rskill_publisher.py rskills/pi05-pick-cube/
```

It validates the manifest **and** the README/eval docs and prints a report. When
it is clean, publish:

```bash
export HF_TOKEN=hf_...        # token with repo.write scope
uv run python tools/rskill_publisher.py rskills/pi05-pick-cube/ --publish --public
# pin the exact upstream weights commit before uploading:
uv run python tools/rskill_publisher.py rskills/pi05-pick-cube/ --publish --public --bump-revision
```

You should see the repo created on the Hub with the `OpenRAL` and `rskill` tags
stamped into the model card.

- **Repos are private unless you pass `--public`.** A private repo is invisible
  to `rskill search` and to everyone else, so step 7 fails for them. Visibility
  has no license gate; the manifest's license still binds: a commercial
  deployment (`OPENRAL_COMMERCIAL_DEPLOYMENT=1`) refuses a skill
  whose license is non-commercial, Llama 2, proprietary or unknown
  unless `OPENRAL_ALLOW_NONCOMMERCIAL=1`. `--gated` (exclusive with `--public`)
  publishes a premium rSkill: a public repo whose files sit behind Hugging Face
  manual access approval, set and verified before any upload. Other flags:
  `--fix-name`, `--token`.
- **Secrets and clutter stay off the Hub.** The publisher leaves out virtual environments, `.git`,
  caches and files that are secrets by name for certain, such as `.env`, `prod.env`, `*.key`,
  `*.der`, `id_rsa`, `credentials.json` and their backups. It lists them, in the dry run too. If
  one was published before, it is still on the Hub: replace the secret it holds.
- **What may be a secret stops the publish.** Nothing goes up while the package has one of these,
  and the error names the file:
    - a link that leads out of the package or to a left-out file;
    - a text-like file (`.txt`, `.json`, `.yaml`, `.csv`, `.log` and the like, or no extension)
      with a word such as `secret`, `credentials`, `password`, `api_key` or `token` in its name,
      or in a folder such as `secrets/`. Tokenizer files are fine. Rename a file that is harmless;
    - a file up to 1 MiB that holds a private key or a token of Hugging Face, AWS, GitHub, GitLab,
      Anthropic, OpenAI, OpenRouter, NVIDIA or Google.
- **What the publisher can't see.** It does not search files over 1 MiB. It names them, except
  weights, meshes, images, sound and video. It does not know other passwords or keys in a file with
  an ordinary name, or what a `.zip`, `.tar` or other compressed file holds, or that a file is a
  hard link to a file elsewhere. Check those yourself.
- **A republish does not remove files.** A file you deleted locally stays in the Hub repo until
  you delete it there, and in the repo's history after that.
- **`license: gemma` packages carry the Gemma terms.** The publisher adds
  `LICENSE_GEMMA.txt` and `Notice.txt`, which the Gemma Terms of Use require with every
  distribution. Your own files of the same name win, and so do the ones the Hub repo already
  has when the folder has none. If your `Notice.txt` lacks the
  sentence the terms ask for, the publisher adds it below your text.
- **`license: llama2` packages need two files from you.** The Llama 2 Community License
  asks for a copy of the agreement and a `Notice` text file with Meta's attribution
  notice. The publisher only warns; add both to the package.
- **`gemma` and `llama2` need OpenRAL 0.5.0 on the reading side.** An older client does not
  know these license values and cannot read the manifest, so upgrade every robot and tool
  that uses the skill to 0.5.0 before you publish it with one of them.
- **Provenance is not signed yet.** Sigstore signing is planned but not
  implemented, so `rSkill.from_pretrained` / `from_yaml` emit an
  `rskill.unverified_provenance` warning. Consumers can fail closed with
  `OPENRAL_REQUIRE_SIGNED_SKILLS=1`. `*.pt` weights are untrusted pickle and need
  `OPENRAL_ALLOW_UNSAFE_PICKLE=1`; prefer `model.safetensors`. Do not describe a
  skill as "signed" or "verified". See
  [CLAUDE.md §3](https://github.com/OpenRAL/openral/blob/master/CLAUDE.md).
- **Discovery needs the tag and a public repo.** `openral rskill search` lists
  the `OpenRAL` org filtered on the `rskill` tag.

## 7. Install and use it

Anyone, on any host, can now install it like a model:

```bash
uv run openral rskill search pick_cube     # discover it on the OpenRAL Hub org
uv run openral rskill install <owner>/rskill-pi05-franka_panda-pick_cube
uv run openral rskill list                 # see it in the local registry
```

Two identifiers: `pi05-pick-cube` is only the **local directory** under
`rskills/` you chose in step 1. You install the **Hub repo id**, the manifest's
canonical `name`, which the scaffolder builds from the id, the model family and the
embodiment tag. For this example that is `rskill-pi05-franka_panda-pick_cube`.

`rskill install` needs the full `owner/name`; a bare name fails with an
`OpenRAL/...` suggestion. `rskill search [QUERY]` takes
`--kind/--role/--embodiment/--license/--family/--limit/--json`. `QUERY` is matched
locally, case-insensitively, against the repo id, manifest name and description,
family, kind, role, embodiment tags and Hub tags (every token must appear), so
`rskill search pick cube` and `rskill search pi05-pick-cube` both work.

Run it by passing the bare reference to `--rskill`. The policy always travels on
the CLI: scene YAMLs reject a `vla:` block (`_reject_legacy_vla_block` raises
`ROSConfigError`). `uv run openral deploy run` also installs the rSkills on a
robot's openral.com list automatically; see the
[deploy tutorial](../deploy/deploy-run-and-dashboard.md).

## Manifest details

**Actuators.** Each `actuators_required` entry needs `control_mode_semantics`
(for example `mode: absolute`). A skill that sends gripper commands (a
`gripper_*` action slot, or a `representation` ending in a gripper) also needs a
`gripper_position` entry whose `gripper_convention` names the encoding it emits:
`normalized_close_symmetric` for robosuite/LIBERO data, `normalized_open_unit`
for 0 = closed and 1 = open. The runner refuses the skill on a robot or scene
that consumes a different encoding.

**Cartesian scale.** For a normalized Cartesian controller, declare
`action_contract.cartesian_delta_scale` as the per-axis physical range.
Predictive safety applies `clip(raw, -1, 1) * scale`; the raw command goes to the
native controller. RoboSuite `OSC_POSE` uses `[0.05, 0.05, 0.05, 0.5, 0.5, 0.5]`
(metres, then radians). Omit it when the policy already emits physical deltas.

**Control rate.** Declare `action_contract.control_freq_hz` when the checkpoint
was trained at a known rate (DROID 15 Hz, ALOHA 50 Hz). The runner executes one
chunk row per tick at the robot's `action_spec.control_freq_hz` and has no
resampler, so it rejects the goal when the two differ. Omit it only if the rate is
unknown.

## Troubleshooting

| Symptom | Fix |
| --- | --- |
| Publisher rejects the name | Run it with `--fix-name`, then refine the `<task>` slug. |
| Publisher rejects the README | Remove every `<TODO>`, `TODO:`, `FIXME:`, `<fill-in>`, `TEMPLATE_ID` and `TEMPLATE_ORG` marker, and replace the template text in the manifest's `description`. |
| `rskill new` rejects `--embodiment-tag` | Use a tag some `robots/*/robot.yaml` declares, or `any` / `custom` / `multi`. |
| `rskill search` does not list your repo | The repo is private or lacks the `rskill` tag; republish with `--public`. |
| `rskill install` says the id is not found | Use the full `owner/name` from the manifest, not the local directory name. |
| Runner refuses the skill on a robot | Check `rskill check`; likely a `gripper_convention` or `control_freq_hz` mismatch. |

## Next

- [Quantize an rSkill](quantize-an-rskill.md)
- [Run a benchmark](../benchmark/run-a-benchmark.md)
- [Run a deployment and open the dashboard](../deploy/deploy-run-and-dashboard.md)
- [VLA compatibility](../../reference/vla_compatibility.md): the VLA × robot × sim matrix
- [rSkills reference](../../reference/rskills.md)
