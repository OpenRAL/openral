"""MolmoAct2 (Ai2) policy adapter.

Wraps Ai2's `MolmoAct2 <https://huggingface.co/allenai/MolmoAct2-LIBERO>`_
action reasoning model — a Molmo2-ER embodied-reasoning VLM backbone with a
flow-matching continuous-action expert grafted on via per-layer KV-cache
conditioning (arXiv:2605.02881). The LIBERO finetune
(``allenai/MolmoAct2-LIBERO``) scores 97.2 % on the LIBERO suite (98.1 % for
the depth-reasoning ``-Think`` variant), edging out π0.5.

Unlike the other in-tree VLA adapters, MolmoAct2 is not a lerobot
``PreTrainedPolicy`` with a ``select_action`` queue — it's driven through its
own ``predict_action`` API. Its model graph is built by the in-tree
``lerobot.policies.molmoact2.molmoact2_hf_model.MolmoAct2ForConditionalGeneration``
class (lerobot 0.6.0 vendors the exact Ai2 modeling/config/processor code
upstream ships as ``trust_remote_code`` custom code). This adapter imports
that class directly and loads via ``from_pretrained``/``from_config`` — no
``AutoModelForImageTextToText``, no ``trust_remote_code=True``:

- Bare rSkill reference required as weights URI (the manifest is the
  robot/sensor/IO contract; the eval layer never loads weights without one).
- The config + processor + ``norm_stats.json`` come from the manifest's
  ``source_repo`` (``hf://allenai/MolmoAct2-LIBERO``), loaded into the in-tree
  ``MolmoAct2Config`` / ``MolmoAct2Processor`` (the processor stack is registered
  with the transformers ``Auto*`` registries so it resolves without remote code).
- The eval-layer ``Observation`` (flat ``state`` + ``images`` dict) is turned
  into the ``predict_action(images=[agentview, wrist], task=, state=, ...)``
  call. ``predict_action`` returns a *chunk* of denormalized actions in robot
  scale; the adapter replays it one step at a time (``n_action_steps`` cadence)
  and re-infers when the queue empties — the same closed-loop replay π0.5 gets
  for free from lerobot's ``select_action``.

NF4 quantization reuses the adapter-agnostic helpers in
``openral_sim._quantization`` (``quantize_nf4_in_place`` +
``load_prequantized_state_for_rskill``), the same ones π0.5 uses; they operate
on any ``torch.nn.Module`` tree and make no π0.5-specific assumption. The
bf16 MolmoAct2 backbone is ~11 GiB and OOMs an 8 GiB consumer GPU; NF4 brings
the working set to ~4 GiB so the rollout fits (the int4 variant, OpenRAL Pro).
``tools/quantize_rskill.py --loader transformers`` produces the matching prequant
pack, published as the int4 variant's own ``weights_uri`` (ADR-0139), so the on-line
bf16→nf4 conversion is skipped at load time.

This module imports torch / transformers lazily so installing ``openral-sim``
never pulls them transitively.
"""

from __future__ import annotations

import contextlib
import os
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, TypeVar

import numpy as np
import structlog
from numpy.typing import NDArray
from openral_core.exceptions import ROSConfigError
from openral_rskill._diagnostics import phase_timer
from openral_rskill._vla_core import (
    build_chunk_executor,
    checkpoint_image_keys,
    release_torch_modules,
    resolve_camera_keys,
    resolve_device,
    resolve_image_preprocessing,
    resolve_n_action_steps,
    resolve_rskill_repo_id,
    resolve_state_dim,
    split_repo_revision,
)

# NF4 quantization + prequantized-state load live in the adapter-agnostic
# helper module so π0.5 / MolmoAct2 / future families share one bnb rewrite
# path. The dtype-resolution helpers (resolve_quant_plan, torch_dtype_for,
# default_dtype_for_device) live there too so every adapter speaks the same
# QuantizationDtype enum vocabulary.
from openral_rskill.quantization_gate import pro_quantization

from openral_sim._quantization import (
    default_dtype_for_device,
    finish_check,
    peek_safetensors_keys,
    require_supported_dtype,
    resolve_quant_plan,
    targeted_reset_parameters,
    tie_transformers_weights,
    torch_dtype_for,
)
from openral_sim._sidecar_common import default_expandable_segments
from openral_sim.policies._policy_loading import load_manifest_for_spec
from openral_sim.registry import POLICIES

if TYPE_CHECKING:
    from openral_core import VLASpec

    from openral_sim.rollout import Observation

_log = structlog.get_logger(__name__)
_T = TypeVar("_T")

# MolmoAct2-LIBERO is trained on the LIBERO mixture; the matching
# normalization tag selects the right state/action norm_stats entry. The
# checkpoint's norm_stats.json carries the "libero" tag (README §Intended Use).
_DEFAULT_NORM_TAG = "libero"
# Flow-matching solver steps. README default is the checkpoint config value
# (10); fewer steps trade a little accuracy for latency.
_DEFAULT_NUM_STEPS = 10
# predict_action returns a batched (B, n_action_steps, action_dim) chunk.
_BATCHED_CHUNK_NDIM = 3
# Operator-facing override for the image processor's multi-crop count
# (MolmoAct2ImageProcessor.max_crops, checkpoint default 8). Each extra crop
# adds a 378px tile (~729 patches -> ~182 pooled image tokens) with quadratic
# attention cost, so it's a secondary activation lever: measured on an 8 GiB
# RTX 4070 (transformers 5.x), the SO-101/LIBERO checkpoints' inference peak
# is set by the LM token-embedding step (~6 GiB resident + ~1.5 GiB embedding
# `cat`), not vision crops — capping crops alone doesn't change the peak, and
# transformers 5.x's fast MolmoAct2ImageProcessor doesn't honour `max_crops`
# the way the slow one did. The actual 8 GiB enabler is the CUDA
# expandable-segments allocator (``default_expandable_segments``); this
# knob is kept for the slow-processor path and larger frames. Precedence:
# `vla.extra["image_max_crops"]` -> `OPENRAL_MOLMOACT2_MAX_CROPS` env ->
# `manifest.image_preprocessing.image_max_crops` -> None (checkpoint default 8).
_MAX_CROPS_ENV = "OPENRAL_MOLMOACT2_MAX_CROPS"


def _molmoact2_phase(name: str, **fields: Any) -> Any:
    """Shortcut for ``phase_timer(name, prefix="molmoact2", gpu_mb=True, ...)``.

    Mirrors π0.5's ``_pi05_phase`` so a MolmoAct2 load emits the same
    ``molmoact2_<name>_{start,heartbeat,done}`` event shape with the GPU
    footprint reading that distinguishes a slow CPU allocation from a slow
    CUDA call. ``gpu_mb=True`` because every measurable phase
    (``from_pretrained`` → ``quantize_nf4`` → ``prequant_state_load`` →
    ``to_device``) sits adjacent to a GPU transfer.
    """
    return phase_timer(name, prefix="molmoact2", gpu_mb=True, log=_log, **fields)


def _import_molmoact2() -> tuple[Any, Any, Any]:
    """Import lerobot's in-tree MolmoAct2 model + config + processor classes.

    lerobot 0.6.0 vendors the Ai2 MolmoAct2 modeling/config/processor code the
    upstream repos ship as ``trust_remote_code`` custom code; this adapter
    builds the model graph from that in-tree class directly — no
    ``AutoModelForImageTextToText``, no ``trust_remote_code=True``. The
    in-tree graph is structurally identical to the upstream custom code (same
    1295 ``state_dict`` keys), so the NF4 prequant pack loads key-for-key.

    The processor stack (``MolmoAct2Processor`` -> ``MolmoAct2ImageProcessor``/
    ``MolmoAct2VideoProcessor``/``Qwen2Tokenizer``) is registered with the
    transformers ``Auto*`` registries (idempotently) so
    ``MolmoAct2Processor.from_pretrained(source_repo)`` resolves its
    sub-processors from the checkpoint's ``processor_config.json`` ``auto_map``
    without executing remote code.

    Returns ``(MolmoAct2ForConditionalGeneration, MolmoAct2Config,
    MolmoAct2Processor)``, all untyped (``Any``) since neither lerobot nor
    transformers ship strict stubs here — the single model-class import seam,
    kept swappable for an A/B check against the old remote-code class.

    Raises:
        ROSConfigError: If lerobot / transformers / torch are not installed.
    """
    try:
        from lerobot.policies.molmoact2.molmoact2_hf_model.configuration_molmoact2 import (
            MolmoAct2Config,
        )
        from lerobot.policies.molmoact2.molmoact2_hf_model.image_processing_molmoact2 import (
            MolmoAct2ImageProcessor,
        )
        from lerobot.policies.molmoact2.molmoact2_hf_model.modeling_molmoact2 import (
            MolmoAct2ForConditionalGeneration,
        )
        from lerobot.policies.molmoact2.molmoact2_hf_model.processing_molmoact2 import (
            MolmoAct2Processor,
        )
        from lerobot.policies.molmoact2.molmoact2_hf_model.video_processing_molmoact2 import (
            MolmoAct2VideoProcessor,
        )
        from transformers import (
            AutoConfig,
            AutoImageProcessor,
            AutoProcessor,
            AutoVideoProcessor,
        )
    except ImportError as exc:  # pragma: no cover - opt-in dependency
        raise ROSConfigError(
            "MolmoAct2 adapter requires lerobot>=0.6.0 (in-tree MolmoAct2 model) "
            "and transformers. Install with: "
            f"just sync --all-packages --group libero (underlying: {exc!r})"
        ) from exc

    # Register the in-tree processor stack so AutoProcessor resolves the custom
    # image/video processors named in the checkpoint's processor_config.json
    # auto_map WITHOUT trust_remote_code. Idempotent (exist_ok) so repeat loads
    # in one process are no-ops.
    AutoConfig.register("molmoact2", MolmoAct2Config, exist_ok=True)
    AutoImageProcessor.register(
        MolmoAct2Config, slow_image_processor_class=MolmoAct2ImageProcessor, exist_ok=True
    )
    AutoVideoProcessor.register(  # type: ignore[no-untyped-call]  # reason: transformers untyped
        MolmoAct2Config, MolmoAct2VideoProcessor, exist_ok=True
    )
    AutoProcessor.register(  # type: ignore[no-untyped-call]  # reason: transformers untyped
        MolmoAct2Config, MolmoAct2Processor, exist_ok=True
    )
    return MolmoAct2ForConditionalGeneration, MolmoAct2Config, MolmoAct2Processor


def _checkpoint_camera_order(
    camera_keys: tuple[str, ...], image_keys: tuple[str, ...], checkpoint_keys: tuple[str, ...]
) -> tuple[str, ...]:
    """Order the camera slots the way the checkpoint was trained.

    ``predict_action`` takes images positionally, so the manifest aliases
    decide *which* slot is which checkpoint view: ``image_keys[i]`` is slot
    ``camera_keys[i]``'s key (``checkpoint_image_keys``), matched against the
    checkpoint's ``norm_stats.json`` ``camera_keys`` for the norm tag. A
    checkpoint that records no camera order keeps the slot order.

    Raises:
        ROSConfigError: A checkpoint camera has no slot aliased onto it.

    Example:
        >>> _checkpoint_camera_order(
        ...     ("camera1", "camera2"),
        ...     ("observation.images.wrist_image", "observation.images.image"),
        ...     ("observation.images.image", "observation.images.wrist_image"),
        ... )
        ('camera2', 'camera1')
    """
    if not checkpoint_keys:
        return camera_keys
    slot_of = dict(zip(image_keys, camera_keys, strict=True))
    missing = [key for key in checkpoint_keys if key not in slot_of]
    if missing:
        raise ROSConfigError(
            f"MolmoAct2 checkpoint cameras {missing} have no slot: slots {camera_keys} map to "
            f"{image_keys}. Alias the slots onto the checkpoint's camera keys in the rSkill's "
            "image_preprocessing.aliases."
        )
    return tuple(slot_of[key] for key in checkpoint_keys)


def _norm_stats_path(repo_id: str, revision: str | None) -> str:
    """Local path of the checkpoint's ``norm_stats.json`` at ``revision``."""
    from huggingface_hub import hf_hub_download

    return _hf_cached_first(
        lambda: str(hf_hub_download(repo_id, "norm_stats.json", revision=revision)),
        repo_id=repo_id,
    )


def _norm_stats_camera_keys(path: str, norm_tag: str) -> tuple[str, ...]:
    """The checkpoint's camera order for ``norm_tag`` from its ``norm_stats.json``."""
    import json

    with open(path, encoding="utf-8") as fh:
        stats = json.load(fh)
    meta = stats.get("metadata_by_tag", {}).get(norm_tag, {})
    return tuple(str(key) for key in meta.get("camera_keys") or ())


def _restore_checkpoint_state(model: Any, repo_id: str, revision: str | None) -> None:
    """Re-apply the checkpoint's tensors after ``from_pretrained``.

    Under transformers 5.x, ``from_pretrained`` runs lerobot's MolmoAct2
    ``_init_weights`` after the checkpoint load, and that init writes through
    ``.data`` (``fill_`` / ``normal_``), which bypasses transformers' "already
    loaded" guard. The result is a model with every norm at 1.0, every bias at
    0 and every Linear re-drawn, and no missing-key warning: bf16 MolmoAct2
    LIBERO scored 0/20 on libero_spatial task 0 on Jetson Thor (2026-11-08)
    while the NF4 pack (whose loader fills every slot itself) scored 20/20.

    Raises:
        ROSConfigError: A model tensor is not in the checkpoint, or a
            checkpoint tensor names no model tensor.
    """
    from pathlib import Path

    from openral_rskill import local_snapshot_dir
    from openral_rskill.weight_files import checkpoint_weight_files
    from safetensors.torch import load_file

    # local_snapshot_dir applies the offline cache-only lookup (#720), which the
    # cached-first pass below relies on (it flips HF_HUB_OFFLINE on).
    snapshot = Path(
        _hf_cached_first(
            lambda: local_snapshot_dir(
                repo_id,
                revision=revision,
                ignore_patterns=(),
                allow_patterns=["*.safetensors", "model.safetensors.index.json"],
            ),
            repo_id=repo_id,
        )
    )
    expected = set(model.state_dict())
    seen: set[str] = set()
    present = [path.name for path in snapshot.iterdir()]
    for file in checkpoint_weight_files(present, lambda name: (snapshot / name).read_bytes()):
        shard = snapshot / file
        state = load_file(str(shard), device="cpu")
        try:
            unexpected = model.load_state_dict(state, strict=False).unexpected_keys
        except RuntimeError as exc:  # a known key with the wrong shape
            raise ROSConfigError(
                f"MolmoAct2: {repo_id} shard {shard.name} does not fit the model: {exc}"
            ) from exc
        if unexpected:
            raise ROSConfigError(
                f"MolmoAct2: {repo_id} shard {shard.name} carries tensors the model "
                f"does not have: {unexpected[:5]}"
            )
        seen.update(state)
    if missing := sorted(expected - seen):
        raise ROSConfigError(
            f"MolmoAct2: {repo_id} checkpoint does not fill {len(missing)} model "
            f"tensors (e.g. {missing[:5]}); refusing to run on init values."
        )


def _hf_cached_first(load: Callable[[], _T], *, repo_id: str) -> _T:
    """Run ``load`` against the local HF cache only; fall back to the Hub on a miss.

    Every ``from_pretrained`` (config, processor, model) and ``hf_hub_download``
    re-validates its files against the Hub with a HEAD round-trip, even on a
    fully warm cache — a stream of ``httpx`` INFO lines on each load. This first
    runs ``load`` with ``huggingface_hub.constants.HF_HUB_OFFLINE`` flipped on
    (which transformers' ``is_offline_mode`` reads), so a warm cache does zero
    HEADs. If any file ``load`` needs is missing it raises an ``OSError``
    (transformers' missing-file error, huggingface_hub's
    ``LocalEntryNotFoundError``) and ``load`` is retried online, which
    downloads what is missing. A real failure re-raises from the online retry.

    Trying the load itself replaces probing a proxy file: a probe of
    ``config.json`` took a cold weights load offline once the config load had
    warmed it (cold-cache ``from_pretrained`` could not fetch the shards), and
    the same proxy could not see missing processor or ``norm_stats.json`` files.
    The load must be side-effect free up to the point it reads files, since a
    miss runs it twice. Mirrors ``hf_download_cached_first``.
    """
    import huggingface_hub.constants as _hc

    saved = _hc.HF_HUB_OFFLINE
    _hc.HF_HUB_OFFLINE = True
    try:
        return load()
    except OSError as exc:
        _log.info("molmoact2_hf_cache_miss", repo=repo_id, error=str(exc)[:200])
    finally:
        _hc.HF_HUB_OFFLINE = saved
    return load()


def _strip_hf_uri(uri: str | None, *, field_name: str) -> str:
    """Strip the ``hf://`` prefix from a manifest URI, validating it is present."""
    value = (uri or "").strip()
    if not value.startswith("hf://"):
        raise ROSConfigError(
            f"MolmoAct2 adapter needs the rSkill manifest's {field_name} to be an "
            f"hf:// repo (e.g. 'hf://allenai/MolmoAct2-LIBERO'), got {value!r}."
        )
    return value[len("hf://") :]


# NOTE: the former ``_require_remote_code_ack`` / ``OPENRAL_ALLOW_REMOTE_CODE``
# gate is gone. The load path builds the model from lerobot's in-tree
# ``MolmoAct2ForConditionalGeneration`` (first-party, no ``trust_remote_code``),
# so there is no remote-code-execution surface left to gate.


@dataclass
class _MolmoAct2Adapter:
    """MolmoAct2 policy adapter — drives ``predict_action`` with chunk replay."""

    spec: VLASpec
    device: str
    _model: Any
    _processor: Any
    _torch: Any
    _norm_tag: str = _DEFAULT_NORM_TAG
    _num_steps: int = _DEFAULT_NUM_STEPS
    _n_action_steps: int | None = None
    _enable_cuda_graph: bool = False
    _flip_images_180: bool = True
    _flip_vertical: bool = False
    _state_dim: int | None = None
    # predict_action emits actions at the checkpoint's padded ``max_action_dim``
    # (32); the real embodiment action is the leading slice. Set from the
    # manifest's ``action_contract.dim`` (LIBERO Franka = 7: 6-DoF eef delta +
    # gripper) so the chunk is trimmed to what the env's actuators accept.
    _action_dim: int | None = None
    _camera_keys: tuple[str, ...] = field(default_factory=lambda: ("camera1", "camera2"))
    _last_input_frame: NDArray[np.uint8] | list[NDArray[np.uint8]] | None = None
    # Wrap forward in ``torch.amp.autocast(device_type, dtype)`` when set — the
    # flow-matching expert materialises some intermediates in fp32 even with
    # bf16 / nf4 params, so autocast keeps mixed-precision matmuls valid.
    _autocast_dtype: Any = None
    _chunk_executor: Any = None

    def last_input_frame(self) -> NDArray[np.uint8] | None:
        from openral_sim.policies._video_capture import materialize_input_frame

        # Stored back: replayed steps share one tiled array until the next inference.
        self._last_input_frame = materialize_input_frame(self._last_input_frame)
        return self._last_input_frame

    def reset(self) -> None:
        if self._chunk_executor is not None:
            self._chunk_executor.reset()

    def step(self, observation: Observation, instruction: str) -> NDArray[np.float32]:
        if self._chunk_executor is not None:
            action = self._chunk_executor.select_action(lambda: (observation, instruction))
            return np.asarray(action, dtype=np.float32)
        return np.asarray(self._chunk_forward((observation, instruction))[0], dtype=np.float32)

    def _chunk_forward(self, payload: tuple[Observation, str]) -> list[NDArray[np.float32]]:
        """Predict one action chunk."""
        observation, instruction = payload
        return self._predict_chunk(observation, instruction)

    def close(self) -> None:
        """Drop the loaded modules, then reclaim their VRAM.

        Order matters: ``empty_cache()`` only returns already-free blocks,
        so flushing while this adapter still holds the model frees nothing.
        See ``openral_rskill._vla_core.release_torch_modules``.
        """
        if self._chunk_executor is not None:
            self._chunk_executor.stop()
            self._chunk_executor = None
        release_torch_modules(self, "_model", "_processor", device=self.device, torch=self._torch)

    def _predict_chunk(
        self, observation: Observation, instruction: str
    ) -> list[NDArray[np.float32]]:
        """Run ``predict_action`` once and return the replayable action chunk."""
        torch = self._torch
        images = self._collect_images(observation)
        state = self._collect_state(observation)
        task = instruction or observation.get("task", "")

        device_type = self.device.split(":", 1)[0]
        if self._autocast_dtype is not None and device_type in {"cuda", "cpu"}:
            autocast_ctx: Any = torch.amp.autocast(
                device_type=device_type, dtype=self._autocast_dtype
            )
        else:
            autocast_ctx = contextlib.nullcontext()

        predict_kwargs: dict[str, Any] = {
            "processor": self._processor,
            "images": images,
            "task": task,
            "state": state,
            "norm_tag": self._norm_tag,
            "inference_action_mode": "continuous",
            "enable_depth_reasoning": False,
            "num_steps": self._num_steps,
            "normalize_language": True,
            "enable_cuda_graph": self._enable_cuda_graph,
        }
        if self._n_action_steps is not None:
            predict_kwargs["n_action_steps"] = self._n_action_steps

        # predict_action reads norm_stats.json from config._name_or_path, the local
        # pinned snapshot dir set at load, so inference makes no Hub call.
        with torch.no_grad(), autocast_ctx:
            out = self._model.predict_action(**predict_kwargs)

        actions = out.actions if hasattr(out, "actions") else out
        arr = np.asarray(actions.detach().to(torch.float32).cpu().numpy(), dtype=np.float32)
        # predict_action returns (B, n_action_steps, action_dim); drop the batch
        # dim and normalise a lone (action_dim,) to a 1-step chunk.
        if arr.ndim == _BATCHED_CHUNK_NDIM:
            arr = arr[0]
        elif arr.ndim == 1:
            arr = arr[None, :]
        # Trim the padded action width (max_action_dim, e.g. 32) to the
        # embodiment's real action dim so the env's actuators get a 7-vector.
        if self._action_dim is not None and arr.shape[-1] > self._action_dim:
            arr = arr[:, : self._action_dim]
        return [np.ascontiguousarray(row, dtype=np.float32) for row in arr]

    def _collect_images(self, observation: Observation) -> list[NDArray[np.uint8]]:
        """Build the ordered ``[agentview, wrist]`` image list predict_action wants.

        Camera order is significant (README: ``images`` must preserve
        ``[agentview_rgb, wrist_rgb]``); ``_camera_keys`` is already in the
        checkpoint's order (``_checkpoint_camera_order`` over the manifest aliases).
        """
        raw = observation.get("images", {})
        images: list[NDArray[np.uint8]] = []
        preview_frames: list[NDArray[np.uint8]] = []
        for cam_key in self._camera_keys:
            img = raw.get(cam_key)
            if img is None:
                continue
            frame = self._orient(np.asarray(img))
            preview_frames.append(np.ascontiguousarray(frame, dtype=np.uint8))
            images.append(np.ascontiguousarray(frame, dtype=np.uint8))
        self._last_input_frame = preview_frames
        if not images:
            raise ROSConfigError(
                "MolmoAct2 adapter got no camera frames; expected observation "
                f"images for {self._camera_keys!r}, saw {list(raw)!r}."
            )
        return images

    def _orient(self, frame: NDArray[Any]) -> NDArray[Any]:
        """Apply the manifest's 180° / vertical flips to a HWC uint8 frame."""
        if self._flip_images_180:
            frame = frame[::-1, ::-1]
        if self._flip_vertical:
            frame = frame[::-1]
        return frame

    def _collect_state(self, observation: Observation) -> NDArray[np.float32]:
        """Build the raw robot-state vector (predict_action normalizes it itself)."""
        state = observation.get("state")
        if state is None:
            raise ROSConfigError(
                "MolmoAct2 `predict_action` requires a proprio `state`; the "
                "observation carried none."
            )
        state_np = np.asarray(state, dtype=np.float32)
        if self._state_dim is not None and state_np.shape[0] != self._state_dim:
            if state_np.shape[0] < self._state_dim:
                pad = np.zeros(self._state_dim - state_np.shape[0], dtype=np.float32)
                state_np = np.concatenate([state_np, pad])
            else:
                state_np = state_np[: self._state_dim]
        return state_np


def _resolve_max_crops(spec: VLASpec, manifest: Any | None) -> int | None:
    """Resolve the image-processor ``max_crops`` override, or ``None``.

    Precedence: ``vla.extra["image_max_crops"]`` → ``OPENRAL_MOLMOACT2_MAX_CROPS``
    env → ``manifest.image_preprocessing.image_max_crops`` (the per-checkpoint
    default the rSkill ships, e.g. the SO-101 skill pins 4 for an out-of-the-box
    8 GiB fit) → ``None`` (keep the checkpoint default of 8). See
    ``_MAX_CROPS_ENV``.
    """
    extra = spec.extra if hasattr(spec, "extra") else {}
    raw: Any = extra.get("image_max_crops")
    if raw is None:
        raw = os.environ.get(_MAX_CROPS_ENV)
    if raw is None:
        manifest_ip = getattr(manifest, "image_preprocessing", None) if manifest else None
        raw = getattr(manifest_ip, "image_max_crops", None) if manifest_ip else None
    if raw is None:
        return None
    crops = int(raw)
    if crops < 1:
        raise ROSConfigError(
            f"image_max_crops must be >= 1, got {crops!r} "
            f"(via vla.extra, {_MAX_CROPS_ENV}, or manifest.image_preprocessing)."
        )
    return crops


def _load_molmoact2_model(  # noqa: PLR0915  # reason: load-phase orchestration (fast meta-init vs slow from_pretrained / quantize / prequant / to_device) is naturally long
    *,
    torch: Any,
    model_cls: Any,
    config_cls: Any,
    processor_cls: Any,
    source_repo: str,
    revision: str | None,
    norm_stats_dir: str,
    weights_revision: str | None,
    spec: VLASpec,
    device: str,
    dtype_str: str,
    max_crops: int | None,
) -> tuple[Any, Any, bool, Any]:
    """Load the processor + (optionally NF4-quantized) model onto ``device``.

    Builds the model graph from lerobot's in-tree
    ``MolmoAct2ForConditionalGeneration`` (``model_cls``) and the in-tree
    ``MolmoAct2Config`` / ``MolmoAct2Processor`` — no ``trust_remote_code``.
    Returns ``(model, processor, use_nf4, torch_dtype)``. Split out of
    ``_build_molmoact2`` so the build function stays under the statement
    cap; all phases stay wrapped in ``_molmoact2_phase``.
    """
    use_nf4 = dtype_str == "nf4"
    torch_dtype = torch_dtype_for(torch, None if use_nf4 else dtype_str, device)

    # The processor + config + model still resolve their files against the Hub;
    # on a warm cache that is pure HEAD-request noise. Load cache-first so a
    # re-run emits no httpx HEAD stream.
    with _molmoact2_phase("processor", repo=source_repo):
        processor = _hf_cached_first(
            lambda: processor_cls.from_pretrained(source_repo, revision=revision),
            repo_id=source_repo,
        )
        if max_crops is not None:
            image_processor = getattr(processor, "image_processor", None)
            if image_processor is not None and hasattr(image_processor, "max_crops"):
                _log.info(
                    "molmoact2_max_crops_override",
                    max_crops=max_crops,
                    checkpoint_default=getattr(image_processor, "max_crops", None),
                )
                image_processor.max_crops = max_crops

    # Fast meta-init path: when the rSkill ships a prequantized nf4 pack, skip
    # the ~200 s ``from_pretrained`` that materialises the full ~5.5 B-param
    # bf16 backbone on CPU (per-tensor ``torch.empty`` allocation + init is the
    # bottleneck, not the safetensors read — same finding as π0.5). Build the
    # graph on the meta device (shape, no storage), rewrite Linears to
    # ``Linear4bit`` shells (also meta), materialise real storage exactly once
    # via ``to_empty``, then let the prequant state load supply every weight.
    # Mirrors the π0.5 nf4 fast path (see ``openral_sim.policies.pi05``).
    # Unlike π0.5 we need no manual buffer reconstruction: MolmoAct2's
    # ``MolmoAct2RotaryEmbedding`` self-heals a meta/garbage ``inv_freq`` (it is
    # ``persistent=True`` → restored by the pack; the non-persistent cos/sin
    # caches are rebuilt lazily inside ``build_cache``).
    prequant_repo = (
        pro_quantization(what="molmoact2").detect_prequantized_nf4(spec)
        if use_nf4 and device.startswith("cuda")
        else None
    )
    if prequant_repo is not None:
        # reason: accelerate ships no py.typed; the exact code differs by install state
        from accelerate import init_empty_weights  # type: ignore[import-untyped,unused-ignore]

        fast_state_keys = peek_safetensors_keys(prequant_repo, revision=weights_revision)
        with _molmoact2_phase("load_config", repo=source_repo):
            config = _hf_cached_first(
                lambda: config_cls.from_pretrained(source_repo, revision=revision),
                repo_id=source_repo,
            )
        # transformers 5.x no longer populates config._name_or_path from
        # from_pretrained, but MolmoAct2's `_get_robot_stats` reads it to locate
        # norm_stats.json on the first predict_action. Point it at the pinned
        # snapshot dir: a local dir is read directly, while a repo id would be
        # hf_hub_download-ed with no revision (HEAD, not the pin).
        config._name_or_path = norm_stats_dir
        prev_dtype = torch.get_default_dtype()
        torch.set_default_dtype(torch.bfloat16)
        try:
            with (
                _molmoact2_phase(
                    "init_empty_weights", repo=source_repo, prequant_repo=prequant_repo
                ),
                init_empty_weights(),
            ):
                model = model_cls(config)
        finally:
            torch.set_default_dtype(prev_dtype)
        with _molmoact2_phase("quantize_nf4"):
            pro_quantization(what="molmoact2").quantize_nf4_in_place(
                model, torch=torch, compute_dtype=torch.bfloat16, new_modules_on_meta=True
            )
        # Materialise meta params on CPU first, then a single move to the
        # target device — going straight to ``to_empty(device=cuda)`` would
        # allocate each Linear's full bf16 footprint on GPU before the nf4
        # pack shrinks it, OOMing an 8 GiB card (see π0.5's to_empty comment).
        with _molmoact2_phase("to_empty"):
            model.to_empty(device="cpu")
        with _molmoact2_phase("tie_weights"):
            tie_transformers_weights(model)
        with _molmoact2_phase("reset_parameters"):
            targeted_reset_parameters(model, covered_keys=fast_state_keys)
        with _molmoact2_phase("prequant_state_load"):
            pro_quantization(what="molmoact2").load_prequantized_state_for_rskill(
                model, spec, torch=torch, log_event_prefix="molmoact2"
            )
        with _molmoact2_phase("to_device", device=device):
            model = model.to(device=device)
        model.eval()
        return model, processor, use_nf4, torch_dtype

    # Slow path: no prequant pack (or bf16 / non-CUDA). Materialise the full
    # bf16 backbone on CPU, then on-the-fly quantize before the device move —
    # instantiating the ~5.5 B backbone on CUDA in fp32 would OOM an 8 GiB card
    # before the nf4 rewrite ever runs.
    with _molmoact2_phase("from_pretrained", repo=source_repo, dtype=dtype_str):
        model = _hf_cached_first(
            lambda: model_cls.from_pretrained(
                source_repo,
                revision=revision,
                dtype=torch_dtype if not use_nf4 else torch.bfloat16,
                low_cpu_mem_usage=True,
            ),
            repo_id=source_repo,
        )
    with _molmoact2_phase("restore_checkpoint_state", repo=source_repo):
        _restore_checkpoint_state(model, source_repo, revision)
    # See the fast-path note: transformers 5.x leaves config._name_or_path empty,
    # which MolmoAct2's `_get_robot_stats` needs to fetch norm_stats.json.
    model.config._name_or_path = norm_stats_dir

    if not use_nf4:
        with _molmoact2_phase("cast_and_to_device", device=device, dtype=dtype_str):
            model = model.to(dtype=torch_dtype).to(device=device)
        model.eval()
        return model, processor, use_nf4, torch_dtype

    if not device.startswith("cuda"):
        raise ROSConfigError(
            "nf4 quantization for MolmoAct2 requires a CUDA device; got "
            f"device={device!r}. Set vla.extra.dtype='bf16' to load on CPU/MPS "
            "(needs >=12 GiB)."
        )
    # Pre-cast every fp32 leaf to bf16 before quantization so the surviving
    # non-Linear bits (embeddings, norms, biases, small heads kept in compute
    # dtype) are uniformly bf16 — otherwise the forward trips "expected mat1
    # and mat2 to have the same dtype: float != BFloat16".
    with _molmoact2_phase("precast_bf16"):
        for p in model.parameters():
            if p.dtype == torch.float32:
                p.data = p.data.to(torch.bfloat16)
        for b in model.buffers():
            if b.dtype == torch.float32:
                b.data = b.data.to(torch.bfloat16)
    with _molmoact2_phase("quantize_nf4"):
        pro_quantization(what="molmoact2").quantize_nf4_in_place(
            model, torch=torch, compute_dtype=torch.bfloat16
        )
    # Overlay the prequantized nf4 pack shipped at the rSkill's weights_uri so
    # the ~25 s on-line bf16→nf4 conversion on ``.to(cuda)`` is replaced by a
    # fast state-dict load. No-op when there is no pack (then ``.to(cuda)``
    # re-packs); a pack whose keys don't line up raises ``ROSConfigError``.
    with _molmoact2_phase("prequant_state_load"):
        pro_quantization(what="molmoact2").load_prequantized_state_for_rskill(
            model, spec, torch=torch, log_event_prefix="molmoact2"
        )
    with _molmoact2_phase("to_device", device=device):
        model = model.to(device=device)
    model.eval()
    return model, processor, use_nf4, torch_dtype


@POLICIES.register(
    "molmoact2",
    install_groups=("vla",),
    required_imports=(
        "transformers",
        "scipy",  # lerobot's action tokenizer (scipy.fft) — lerobot[molmoact2] declares it
        "lerobot.policies.molmoact2.molmoact2_hf_model.modeling_molmoact2",
    ),
)
def _build_molmoact2(env_cfg: Any) -> _MolmoAct2Adapter:
    """Load a MolmoAct2 finetune via lerobot's in-tree MolmoAct2 model class."""
    spec = env_cfg.vla
    device = resolve_device(spec)

    # Enable the CUDA expandable-segments allocator before any CUDA work so the
    # ~7.6 GiB inference peak fits an 8 GiB card. Verified on an 8 GiB RTX 4070:
    # without it the SO-101 NF4 chunk OOMs at the embedding `cat`; with it the
    # rollout peaks ~7.63 GiB. The allocator reads the variable on its first
    # allocation, so setting it after `import torch` still takes effect.
    if device.startswith("cuda"):
        default_expandable_segments()

    with _molmoact2_phase("imports"):
        import torch

        model_cls, config_cls, processor_cls = _import_molmoact2()

    # The rSkill manifest is the source of truth. ``source_repo`` points at the
    # upstream bf16 checkpoint that carries the config, processor and norm_stats
    # (the model graph itself is lerobot's in-tree class) and is also the bf16
    # default's ``weights_uri``; the int4 variant's ``weights_uri`` is the NF4
    # prequant pack (the fast prequant overlay, ADR-0139).
    resolve_rskill_repo_id(spec.weights_uri, adapter_name="MolmoAct2")  # validates rSkill reference
    manifest = load_manifest_for_spec(spec)
    if manifest is None:
        raise ROSConfigError(
            "MolmoAct2 adapter requires a bare rSkill reference as weights_uri "
            f"resolving to a manifest; got {spec.weights_uri!r}."
        )
    source_repo, source_revision = split_repo_revision(
        _strip_hf_uri(manifest.source_repo, field_name="source_repo")
    )

    # Without Pro the weights come from ``source_repo`` too, not from ``weights_uri``.
    plan = resolve_quant_plan(
        spec,
        manifest,
        default=default_dtype_for_device(device),
        checkpoint=manifest.source_repo,
    )
    if plan.weights is not None:  # the commit that was checked is the one loaded
        source_repo, source_revision = split_repo_revision(plan.weights.removeprefix("hf://"))
        source_repo, source_revision = finish_check(
            plan, source_repo, source_revision, what="MolmoAct2"
        )
    # Resolved once: the camera order and the model's lazy stats read share it.
    norm_stats = _norm_stats_path(source_repo, source_revision)
    # No int8 path: the load either NF4-packs or casts to a plain precision.
    require_supported_dtype(plan, frozenset({"nf4", "bf16", "fp16", "fp32", "none"}), "molmoact2")
    dtype_str = plan.dtype or default_dtype_for_device(device)
    model, processor, use_nf4, torch_dtype = _load_molmoact2_model(
        torch=torch,
        model_cls=model_cls,
        config_cls=config_cls,
        processor_cls=processor_cls,
        source_repo=source_repo,
        revision=source_revision,
        norm_stats_dir=os.path.dirname(norm_stats),
        # The loaded checkpoint's own pin (the int4 variant's pack under NF4); Pro's
        # prequant probe returns the bare repo.
        weights_revision=split_repo_revision(
            str(plan.variant_weights_uri or manifest.weights_uri or "").removeprefix("hf://")
        )[1],
        spec=spec,
        device=device,
        dtype_str=dtype_str,
        max_crops=_resolve_max_crops(spec, manifest),
    )

    ip = resolve_image_preprocessing(manifest, spec.extra)
    state_dim = resolve_state_dim(manifest, spec.extra)
    scene_cameras = getattr(env_cfg.scene, "cameras", None)
    cam_keys = resolve_camera_keys(manifest, spec.extra, scene_cameras=scene_cameras)

    # Replay cadence + solver knobs: vla.extra overrides win, then the manifest,
    # then the checkpoint/README defaults.
    extra = spec.extra if hasattr(spec, "extra") else {}
    # The checkpoint hard-caps the chunk it will emit at config.max_action_horizon
    # (the LIBERO checkpoint = 10); predict_action raises if asked for more, so the
    # shared rule clamps to it. Nothing declared anywhere → None (checkpoint default).
    max_horizon = int(getattr(model.config, "max_action_horizon", 0) or 0)
    n_action_steps: int | None = None
    if manifest.n_action_steps is not None or "n_action_steps" in extra or "replan_steps" in extra:
        n_action_steps = resolve_n_action_steps(
            manifest,
            dict(extra),
            default=max_horizon or manifest.chunk_size,
            chunk_size=max_horizon or None,
        )
    num_steps = int(extra.get("num_steps", _DEFAULT_NUM_STEPS))
    # Precedence: vla.extra → manifest.image_preprocessing.norm_tag → default
    manifest_norm_tag = None
    if ip.norm_tag is not None:
        manifest_norm_tag = ip.norm_tag
    norm_tag = str(extra.get("norm_tag", manifest_norm_tag or _DEFAULT_NORM_TAG))
    cam_keys = _checkpoint_camera_order(
        cam_keys,
        checkpoint_image_keys(ip, cam_keys),
        _norm_stats_camera_keys(norm_stats, norm_tag),
    )
    # CUDA graphs default OFF: they pin static buffers (extra VRAM) and don't
    # compose cleanly with bnb's 4-bit dequant on an 8 GiB card.
    enable_cuda_graph = bool(extra.get("enable_cuda_graph", False))

    reduced_precision = use_nf4 or torch_dtype == torch.bfloat16
    autocast_dtype = (
        torch.bfloat16
        if reduced_precision
        else (torch.float16 if torch_dtype == torch.float16 else None)
    )

    adapter = _MolmoAct2Adapter(
        spec=spec,
        device=device,
        _model=model,
        _processor=processor,
        _torch=torch,
        _norm_tag=norm_tag,
        _num_steps=num_steps,
        _n_action_steps=int(n_action_steps) if n_action_steps else None,
        _enable_cuda_graph=enable_cuda_graph,
        _flip_images_180=ip.flip_180,
        _flip_vertical=ip.flip_vertical,
        _state_dim=state_dim,
        _action_dim=(
            manifest.action_contract.dim if manifest.action_contract is not None else None
        ),
        _camera_keys=cam_keys,
        _autocast_dtype=autocast_dtype,
    )
    adapter._chunk_executor = build_chunk_executor(
        spec.extra,
        chunk_fn=adapter._chunk_forward,
        chunk_size=int(n_action_steps) if n_action_steps else max_horizon or 1,
        adapter_name="molmoact2",
    )
    return adapter
