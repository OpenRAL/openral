"""Robometer reward scorer, loaded in ``reward_monitor_node``.

Native LeRobot backend (lerobot >= 0.6.0): ``lerobot.rewards.robometer.
RobometerRewardModel``, a vanilla ``AutoModelForImageTextToText`` (Qwen3-VL-4B,
3 prediction heads) loaded via plain ``transformers`` — no ``robometer`` git
package, no ``auto_map``, no pinned ``transformers==4.57.1``. Two loads, by the
rSkill's resolved dtype (ADR-0139):

- ``bf16`` (open default): the SHA-pinned upstream ``robometer/Robometer-4B``
  (~8.9 GB, needs a >= 12 GB GPU) is meta-built and filled with its own tensors
  under the same key remap. That checkpoint ships no tokenizer or processor, so
  lerobot's encoder step builds them from the pinned Qwen3-VL-4B-Instruct base and
  registers Robometer's special tokens (``RobometerEncoderProcessorStep``).
- ``nf4`` (the int4 variant, OpenRAL Pro): to fit an 8 GB GPU it loads the
  variant's NF4 pack (``OpenRAL/rskill-robometer_4b-any-general`` at its pinned
  revision, ~3.3 GB resident) directly into the native module: meta-build the skeleton (empty architecture from
``lerobot/Robometer-4B``'s baked ``vlm_config``, no Qwen download), drop the
dead-weight ``lm_head`` (Robometer reads only hidden states), install empty
``Linear4bit`` shells, remap upstream keys (``model.language_model.*`` /
``model.visual.*`` -> ``model.model.*``) and ``Params4bit.from_prequantized``
them, then assign the folded rotary buffers.

``RobometerRewardModel.compute_reward`` returns only the last-frame scalar;
the reasoner's trend/plateau/stall logic needs the full per-frame series, so
this calls ``_compute_rbm_logits`` + ``decode_progress_outputs`` directly. The
progress head is 10 bins wide (checked against the published checkpoint);
``decode_progress_outputs`` derives bin count from logit width, so the wire
``num_bins`` field is advisory only.

Imported lazily by ``openral_runner.backends.reward.robometer_reward`` so
normal package imports still avoid torch / transformers.
"""

from __future__ import annotations

import json
import os
from dataclasses import fields
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from lerobot.rewards.robometer.configuration_robometer import RobometerConfig

import _robometer_quant as q

q.set_cublas_workspace_env()  # MUST precede CUDA init (torch import below)

import numpy as np  # noqa: E402
import torch  # noqa: E402
from numpy.typing import NDArray  # noqa: E402
from openral_core.exceptions import ROSConfigError  # noqa: E402
from openral_rskill.quantization_gate import pro_quantization  # noqa: E402
from openral_rskill.weight_files import checkpoint_weight_files  # noqa: E402

q.apply_determinism()

# The published checkpoint's native config (Qwen3-VL-4B, 10-bin discrete progress
# head). Only its small config.json is fetched — never the 9 GB bf16 weights; the
# baked ``vlm_config`` gives us the empty architecture for the meta build.
_NATIVE_CONFIG_REPO = "lerobot/Robometer-4B"


def _split_repo_rev(weights: str) -> tuple[str, str | None]:
    """``repo@rev`` -> (repo, rev); a bare repo/path -> (repo, None)."""
    if "@" in weights and not os.path.isdir(weights):
        repo, rev = weights.rsplit("@", 1)
        return repo, rev
    return weights, None


# The upstream checkpoint has no tokenizer / processor files; the bf16 load takes
# them from its base model, pinned (lerobot's step reads ``base_model_id`` unpinned).
_BF16_PROCESSOR_REPO = "Qwen/Qwen3-VL-4B-Instruct@ebb281ec70b05090aa6165b016eac8ec08e71b17"
# Files of the upstream training repo the bf16 load reads (not its pickled
# ``training_args.bin`` or trainer state).
_BF16_ALLOW = ["*.safetensors", "model.safetensors.index.json", "config.json"]


def _resolve_local_dir(weights: str, allow_patterns: list[str] | None = None) -> str:
    """Return a local directory for ``weights`` (snapshot_download if it's an HF id)."""
    weights = weights.removeprefix("local://")
    if os.path.isdir(weights):
        return weights
    from huggingface_hub import constants, snapshot_download

    repo, rev = _split_repo_rev(weights)
    # huggingface_hub 1.33+ (not 1.13) lists the repo tree for a sha pin unless
    # local_files_only, so offline it raised on a cache without a tree listing.
    return snapshot_download(
        repo,
        revision=rev,
        allow_patterns=allow_patterns,
        local_files_only=constants.HF_HUB_OFFLINE,
    )


def _native_config() -> RobometerConfig:
    """Build the native ``RobometerConfig`` from the published checkpoint's config.

    ``RobometerConfig.from_pretrained`` can't parse the saved ``config.json``
    (draccus rejects its ``type`` field), so we filter the raw JSON down to the
    dataclass fields. The baked ``vlm_config`` (Qwen3-VL, vocab 151,674) means no
    Qwen weight/config download is needed for the meta build.
    """
    from huggingface_hub import hf_hub_download
    from lerobot.rewards.robometer.configuration_robometer import RobometerConfig

    raw = json.load(open(hf_hub_download(_NATIVE_CONFIG_REPO, "config.json")))  # noqa: SIM115 — one-shot
    valid = {f.name for f in fields(RobometerConfig)}
    skip = {"input_features", "output_features", "normalization_mapping"}
    kw = {k: v for k, v in raw.items() if k in valid and k not in skip}
    return RobometerConfig(**kw)


def _remap_backbone_key(key: str) -> str:
    """Upstream RBM key -> native ``AutoModelForImageTextToText`` nesting.

    The pre-quantized checkpoint stores the backbone as ``model.language_model.*``
    / ``model.visual.*`` (upstream ``RBM.model`` == the bare ``Qwen3VLModel``).
    The native module wraps it in a ``…ForConditionalGeneration``, so those live
    one level deeper at ``model.model.*``. Heads / ``frame_pool_attn`` are shared.
    """
    if key.startswith(("model.language_model", "model.visual")):
        return "model." + key
    return key


def _full_precision_state(local: str, device: str) -> dict[str, Any]:
    """The upstream checkpoint in folder ``local`` as native bf16 tensors on ``device``.

    Opens only the files the quantization check read
    (``openral_rskill.weight_files.checkpoint_weight_files``): a stale shard beside the
    ones the index names is not part of the checkpoint.

    Raises:
        ROSConfigError: The folder has no weights, or lacks a file its index names.
    """
    from safetensors.torch import load_file

    root = Path(local)
    present = {entry.name for entry in root.iterdir() if entry.is_file()}
    shards = checkpoint_weight_files(present, lambda name: (root / name).read_bytes())
    if not shards:
        raise ROSConfigError(f"{local} holds no *.safetensors")
    state: dict[str, Any] = {}
    for shard in shards:
        if not (root / shard).is_file():
            raise ROSConfigError(f"{local} lacks {shard}, which its shard index names")
        raw = load_file(root / shard, device=device)
        state.update({_remap_backbone_key(k): v.to(torch.bfloat16) for k, v in raw.items()})
    return state


class Scorer:
    """Loads the Robometer model once and scores clips (discrete -> [0,1])."""

    def __init__(
        self,
        weights: str,
        device: str = "cuda",
        *,
        quantization: str = "nf4",
        meta_buffers: bool = True,
    ) -> None:
        """Load the checkpoint at ``weights`` onto ``device``.

        Args:
            weights: HF repo id (``repo@rev`` allowed) or local directory.
            device: Torch device for the model.
            quantization: ``nf4`` loads an NF4 pre-quantized pack (OpenRAL Pro);
                ``none`` loads the full-precision upstream checkpoint at bf16. A
                checkpoint of the other kind is refused (CLAUDE.md §1.4).
            meta_buffers: Build the skeleton fully on meta (production). ``False``
                runs every module ``__init__`` for real buffers instead — the
                equivalence reference ``tests/sim/test_reward_nf4_buffer_equivalence.py``
                compares the meta load against.
        """
        self.device = device
        if quantization not in ("nf4", "none"):
            raise ROSConfigError(f"Robometer loads nf4 or none (bf16), not {quantization!r}")
        local = _resolve_local_dir(weights, None if quantization == "nf4" else _BF16_ALLOW)
        packed = q.is_prequantized_checkpoint(local)
        if packed != (quantization == "nf4"):
            raise ROSConfigError(
                f"{local} is {'an NF4 pack' if packed else 'not an NF4 pack'}, but the "
                f"Robometer load asked for {quantization!r}: the rSkill's int4 variant points "
                "at its NF4 pack and its bf16 default at the upstream checkpoint (ADR-0139)."
            )
        from openral_rskill import local_snapshot_dir, require_vlm_processor_files

        processor_dir = local
        if not packed:
            repo, rev = _split_repo_rev(_BF16_PROCESSOR_REPO)
            processor_dir = local_snapshot_dir(
                repo, revision=rev, ignore_patterns=["*.safetensors", "*.md"]
            )
        require_vlm_processor_files(processor_dir, what="Robometer")
        if packed:
            self.cfg, self.model = self._load_prequantized(local, meta_buffers=meta_buffers)
        else:
            self.cfg, self.model = self._load_full_precision(local)
        self.model.eval()

        from lerobot.rewards.robometer.processor_robometer import RobometerEncoderProcessorStep

        # Processor from the NF4 pack's own dir (the exact Qwen3-VL tokenizer + image /
        # video preprocessor it shipped with), or the pinned base for bf16. ``max_frames=None``
        # keeps every frame the node-side client sends (it already subsampled to
        # the activation budget), so progress[] length == frames sent.
        self.step = RobometerEncoderProcessorStep(
            base_model_id=processor_dir,
            max_frames=None,
            use_multi_image=self.cfg.use_multi_image,
            use_per_frame_progress_token=self.cfg.use_per_frame_progress_token,
        )
        if device == "cuda":
            torch.cuda.synchronize()
            vram = torch.cuda.memory_allocated() / 1e9
            mode = "nf4" if packed else "bf16"
            print(f"[robometer] ready (native {mode}): {vram:.2f} GB on {device}", flush=True)

    def _load_full_precision(self, local: str) -> tuple[RobometerConfig, Any]:
        """Meta-build the native module and fill it with the upstream bf16 tensors.

        The upstream shards hold the RBM state dict (``model.language_model.*`` /
        ``model.visual.*`` + heads), the same keys the NF4 pack was saved from, so
        the pack path's remap applies. Each shard loads straight onto ``device``.
        Buffers (rotary ``inv_freq``) are built for real by the modules' own
        ``__init__``, as the pack path's ``meta_buffers=False`` reference does.
        """
        from accelerate import init_empty_weights
        from lerobot.rewards.robometer.modeling_robometer import RobometerRewardModel

        cfg = _native_config()
        cfg.device = self.device
        print(f"[robometer] native meta-build, bf16 from {local} ...", flush=True)
        with init_empty_weights(include_buffers=False):
            model = RobometerRewardModel(cfg)
        for c in (
            model.model.config,
            getattr(model.model.config, "text_config", None),
            getattr(model.model.config, "vision_config", None),
        ):
            if c is not None:
                c._attn_implementation = "sdpa"
        model.model.lm_head = torch.nn.Identity()  # hidden states only (see the pack path)
        state = _full_precision_state(local, self.device)
        result = model.load_state_dict(state, strict=False, assign=True)
        if result.missing_keys:
            raise ROSConfigError(
                f"upstream checkpoint lacks {len(result.missing_keys)} Robometer weights: "
                f"{result.missing_keys[:5]}"
            )
        model.to(self.device)  # the real buffers were built on CPU
        still_meta = [n for n, p in model.named_parameters() if p.is_meta]
        if still_meta:
            raise ROSConfigError(f"meta params left after bf16 load: {still_meta[:5]}")
        print(
            f"[robometer] loaded bf16 ({len(state)} tensors; unused upstream keys: "
            f"{len(result.unexpected_keys)})",
            flush=True,
        )
        return cfg, model

    def _load_prequantized(
        self, local: str, *, meta_buffers: bool = True
    ) -> tuple[RobometerConfig, Any]:
        """Meta-build the native module, then drop in the packed NF4 weights.

        ``meta_buffers=False`` keeps parameters on meta but builds buffers for
        real, so they come from the modules' own ``__init__``, not the checkpoint.
        """
        from lerobot.rewards.robometer.modeling_robometer import RobometerRewardModel
        from safetensors.torch import load_file

        cfg = _native_config()
        cfg.device = self.device
        print(f"[robometer] native meta-build ({cfg.progress_discrete_bins} bins) ...", flush=True)
        if meta_buffers:
            with torch.device("meta"):
                model = RobometerRewardModel(cfg)
        else:
            from accelerate import init_empty_weights

            with init_empty_weights(include_buffers=False):
                model = RobometerRewardModel(cfg)
        # Direct construction defaults to "eager"; production + determinism use "sdpa".
        for c in (
            model.model.config,
            getattr(model.model.config, "text_config", None),
            getattr(model.model.config, "vision_config", None),
        ):
            if c is not None:
                c._attn_implementation = "sdpa"
        # Robometer reads only hidden_states; the LM vocab projection is dead
        # weight (388M tied params) and would otherwise quantize to an empty shell.
        model.model.lm_head = torch.nn.Identity()

        pro = pro_quantization(what="the Robometer reward scorer")
        # Empty Linear4bit shells on meta: a real-storage shell costs host RAM
        # proportional to the dense layer (the 4B load peaked at 14.3 GB RSS
        # and was OOM-killed before a packed weight was read).
        pro.quantize_nf4_in_place(
            model, torch=torch, compute_dtype=torch.bfloat16, new_modules_on_meta=True
        )
        raw = load_file(os.path.join(local, "model.safetensors"), device=self.device)
        state = {_remap_backbone_key(k): v for k, v in raw.items()}
        _, consumed = pro.install_prequantized_linears(
            model, state, device=self.device, torch=torch
        )
        leftover = {k: v for k, v in state.items() if k not in consumed}
        model.load_state_dict(leftover, strict=False, assign=True)
        # ``original_inv_freq`` is a non-persistent rope buffer that transformers
        # builds as ``inv_freq.clone()``, so the pack does not carry it. A meta one
        # is seeded with a clone of the pack's ``inv_freq`` for
        # ``assign_meta_buffers`` to fill. A real one (the ``meta_buffers=False``
        # reference) must equal its module's ``inv_freq``: that is what makes the
        # seed right, whatever the rope type.
        buffers = dict(model.named_buffers(remove_duplicate=False))
        for bname, buf in buffers.items():
            if not bname.endswith("original_inv_freq"):
                continue
            src = bname.removesuffix("original_inv_freq") + "inv_freq"
            if buf.is_meta:
                if bname not in state and src in state:
                    state[bname] = state[src].clone()
            elif src in buffers and not torch.equal(buf, buffers[src]):
                raise ROSConfigError(
                    f"{bname} differs from {src} at init, so the pack load cannot "
                    "seed it from the pack's inv_freq"
                )
        n_buf = q.assign_meta_buffers(model, state, self.device)
        if not meta_buffers:
            model.to(self.device)  # the real buffers were built on CPU
        still_meta = [n for n, p in model.named_parameters() if p.is_meta]
        if still_meta:
            raise ROSConfigError(f"meta params left after prequant load: {still_meta[:5]}")
        print(f"[robometer] installed NF4 + {n_buf} rotary buffers", flush=True)
        return cfg, model

    @torch.no_grad()
    def score(
        self, frames_rgb: NDArray[np.uint8], task: str, num_bins: int
    ) -> tuple[list[float], list[float]]:
        del num_bins  # advisory only: bin count is derived from the 10-wide head
        from lerobot.rewards.robometer.modeling_robometer import decode_progress_outputs

        encoded = self.step.encode_samples([(frames_rgb, task)])
        inputs = {k: (v.to(self.device) if hasattr(v, "to") else v) for k, v in encoded.items()}
        prog_logits, succ_logits = self.model._compute_rbm_logits(inputs)
        decoded = decode_progress_outputs(
            prog_logits, succ_logits, is_discrete_mode=self.cfg.use_discrete_progress
        )
        prog = np.asarray(decoded["progress_pred"][0], dtype=np.float32)
        succ = (
            np.asarray(decoded["success_probs"][0], dtype=np.float32)
            if decoded["success_probs"]
            else np.zeros_like(prog)
        )
        return prog.tolist(), succ.tolist()
