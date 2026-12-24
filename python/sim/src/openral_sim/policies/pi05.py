"""π0.5 (Physical Intelligence) policy adapter.

Wraps ``lerobot.policies.pi05.modeling_pi05.PI05Policy``. Same
observation contract as SmolVLA on LIBERO (8-D state + 2 RGB cameras),
different lerobot policy class and a 3.4 B-parameter PaliGemma backbone.
Mirrors ``openral_sim.policies.smolvla``: bare rSkill reference as
weights URI, lerobot ``make_pre_post_processors`` factory, batch built
from the eval-layer ``Observation`` (flat ``state`` + ``images`` dict).

Bf16 is the default — fp32 weights are ~13.6 GiB and OOM on an 8 GiB GPU.
``QuantizationConfig.dtype`` from the rSkill manifest is honoured when set.

Imports torch / lerobot lazily so installing ``openral-sim`` never pulls
them transitively.
"""

from __future__ import annotations

import contextlib
import types
from collections.abc import Iterator
from dataclasses import dataclass, field
from functools import partial
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import structlog
from numpy.typing import NDArray
from openral_core import ControlMode
from openral_core.exceptions import ROSConfigError
from openral_observability import inference_span
from openral_rskill._diagnostics import phase_timer
from openral_rskill._vla_core import (
    CudaGraphChunkForward,
    apply_chunk_replay,
    build_chunk_executor,
    call_make_processors_cached_first,
    image_to_chw_tensor,
    relative_rtc_prefix_fn,
    release_torch_modules,
    resolve_camera_keys,
    resolve_device,
    resolve_image_preprocessing,
    resolve_state_dim,
    rtc_enabled_in_extra,
    to_numpy_action,
)
from openral_rskill.backend_registry import maybe_attach_pro_hooks

# π0.5 nf4 quantization + prequantized state load both live in the
# adapter-agnostic helper module so smolvla / xvla / future-pi06 can
# reuse them. The dtype-resolution helpers (resolve_quant_plan,
# torch_dtype_for, default_dtype_for_device) also live there so every
# adapter speaks the same QuantizationDtype enum vocabulary.
from openral_rskill.quantization_gate import pro_quantization

from openral_sim._quantization import (
    KeyMap,
    checkpoint_to_load,
    default_dtype_for_device,
    expand_covered_keys_via_tied_storage,
    finish_check,
    peek_safetensors_keys,
    rebuild_non_persistent_buffers,
    require_supported_dtype,
    resolve_quant_plan,
    stream_state_into_policy,
    torch_dtype_for,
)
from openral_sim._quantization import (
    targeted_reset_parameters as _targeted_reset_parameters,
)
from openral_sim._quantization import (
    tie_transformers_weights as _tie_transformers_weights,
)
from openral_sim.policies._lora import (
    fetch_adapter_dir,
    merge_lora_into_policy,
    resolve_base_weights,
)
from openral_sim.policies._policy_loading import (
    lazy_import_lerobot,
    load_manifest_for_spec,
)
from openral_sim.policies._processors import resolve_processor_dir
from openral_sim.registry import POLICIES

if TYPE_CHECKING:
    from openral_core import VLASpec

    from openral_sim.rollout import Observation


@dataclass
class _PI05Adapter:
    """π0.5 policy adapter — applies preprocessor/postprocessor per step."""

    spec: VLASpec
    device: str
    _policy: Any
    _preprocessor: Any
    _postprocessor: Any
    _torch: Any
    _flip_images_180: bool = True
    # Independent of `_flip_images_180`: applies a vertical flip
    # (`img[::-1, :, :]`) before any other transform, matching
    # `RoboCasaGymEnv.get_basic_observation`'s H-only flip used by the
    # canonical openpi-robocasa eval. `RoMALab/pi05_robocasa-MG_*` and
    # `robocasa365_checkpoints/pi05_pretrain_human300` were both
    # benchmarked against vertically-flipped frames.
    _flip_vertical: bool = False
    _state_dim: int | None = None
    _camera_keys: tuple[str, ...] = field(default_factory=lambda: ("camera1", "camera2"))
    # Default matches SmolVLA + RoMALab pi0.5 RoboCasa-MG_300 naming; the
    # lerobot pi05 10tasks-200k (ruiname) checkpoint uses the singular
    # "observation.image.{cam}" instead — override via YAML.
    _image_input_template: str = "observation.images.{cam}"
    # Merged on top of the built-in {"camera1": "image", "camera2": "image2"}
    # map. Used by the ruiname RoboCasa checkpoint to rewrite
    # robosuite's `robot0_agentview_left_image` -> `agentview` (and
    # `robot0_eye_in_hand_image` -> `wrist`).
    _camera_aliases: dict[str, str] = field(default_factory=dict)
    _last_input_frame: NDArray[np.uint8] | list[NDArray[np.uint8]] | None = None
    # Dtype to cast float inputs to before forward; None leaves the
    # preprocessor's dtype. Used by nf4 so PaliGemma's bf16 Linear
    # weights match the activation dtype.
    _input_dtype: Any = None
    # `torch.amp.autocast(device_type, dtype)` wrapper for forward, needed
    # in nf4/bf16 mode: some PaliGemma intermediates (RMSNorm, RoPE) run
    # in fp32 even when params are bf16, tripping a dtype mismatch.
    _autocast_dtype: Any = None
    _chunk_executor: Any = None
    # `policy_extras.cuda_graph`: the chunk forward replayed as one captured CUDA
    # graph (`CudaGraphChunkForward`); None = eager.
    _cuda_graph: Any = None
    # The pinned host buffers the captured graph's uploads read; alive as long as it.
    _cuda_graph_keepalive: list[Any] = field(default_factory=list)
    # Per action channel: True = a delta from the state of the observation the chunk was
    # inferred on (`_delta_action_mask`); None = every channel absolute.
    _delta_mask: tuple[bool, ...] | None = None
    # The manifest's action_contract.dim: wider checkpoint outputs (π0.5's 32-D pad) are cut.
    _action_dim: int | None = None
    _last_state: NDArray[np.float32] | None = None

    def last_input_frame(self) -> NDArray[np.uint8] | None:
        from openral_sim.policies._video_capture import materialize_input_frame

        # Stored back: replayed steps share one tiled array until the next inference.
        self._last_input_frame = materialize_input_frame(self._last_input_frame)
        return self._last_input_frame

    def reset(self) -> None:
        if self._chunk_executor is not None:
            self._chunk_executor.reset()
        elif hasattr(self._policy, "reset"):
            self._policy.reset()

    def step(self, observation: Observation, instruction: str) -> NDArray[np.float32]:
        if self._chunk_executor is not None:
            # Finished (postprocessed, host-side) by the executor: see `_finished_action`.
            action: NDArray[np.float32] = self._chunk_executor.select_action(
                lambda: self._prepared_batch(observation, instruction)
            )
            return action

        batch = self._prepared_batch(observation, instruction)
        with inference_span(kind="single"), self._torch.no_grad(), self._autocast_ctx():
            action_tensor = self._policy.select_action(batch)
        return self._finished_action(action_tensor)

    def _prepared_batch(self, observation: Observation, instruction: str) -> dict[str, Any]:
        """Build the full on-device, dtype-cast batch for one inference."""
        batch = self._build_batch(observation, instruction)
        batch = self._preprocessor(batch)
        # Belt-and-suspenders device move (preprocessor sometimes returns CPU tensors).
        device_kind = self.device.split(":", 1)[0]
        for k, v in list(batch.items()):
            if hasattr(v, "device") and getattr(v, "device", None) is not None:
                v_dev = str(v.device)
                if v_dev != self.device and not v_dev.startswith(device_kind):
                    batch[k] = v.to(self.device)

        if self._input_dtype is not None:
            for k, v in list(batch.items()):
                if (
                    hasattr(v, "dtype")
                    and v.dtype.is_floating_point
                    and v.dtype != self._input_dtype
                ):
                    batch[k] = v.to(self._input_dtype)
        return cast("dict[str, Any]", batch)

    def _autocast_ctx(self) -> Any:
        """The adapter's mixed-precision context (see `_autocast_dtype` note)."""
        device_type = self.device.split(":", 1)[0]
        if self._autocast_dtype is not None and device_type in {"cuda", "cpu"}:
            return self._torch.amp.autocast(device_type=device_type, dtype=self._autocast_dtype)
        import contextlib

        return contextlib.nullcontext()

    def _finished_action(self, action_tensor: Any) -> NDArray[np.float32]:
        """Executor postprocess hook: lerobot postprocessor, then a flat float32 array.

        The executor calls it on each row of a chunk right after that chunk's own
        inference, so ``_last_state`` is the state the chunk's deltas are anchored to.
        """
        action = to_numpy_action(self._postprocessor(action_tensor))
        if self._action_dim is not None and action.shape[0] > self._action_dim:
            action = action[: self._action_dim]
        if self._delta_mask is not None:
            if self._last_state is None:
                raise ROSConfigError("pi05: delta actions need observation.state to anchor them")
            action = _anchor_deltas(action, self._last_state, self._delta_mask)
        return action

    def _chunk_forward(self, batch: dict[str, Any], **kwargs: Any) -> Any:
        """Chunk producer for the executor — predict under this adapter's autocast.

        ``kwargs`` carries the executor's RTC arguments (``inference_delay`` /
        ``prev_chunk_left_over``) straight through to lerobot; empty otherwise.
        """
        if self._cuda_graph is not None:
            return self._cuda_graph(batch, **kwargs)
        with self._torch.no_grad(), self._autocast_ctx():
            return self._policy.predict_action_chunk(batch, **kwargs)

    def _graph_forward(self, batch: dict[str, Any], **kwargs: Any) -> Any:
        """The forward `CudaGraphChunkForward` captures (and runs eagerly when it must).

        Same as `_chunk_forward`'s eager branch except autocast does not cache
        casts across calls: a cached cast is an allocation outside the graph's
        pool that a replay would read after it was freed.
        """
        device_type = self.device.split(":", 1)[0]
        autocast = (
            self._torch.amp.autocast(
                device_type=device_type, dtype=self._autocast_dtype, cache_enabled=False
            )
            if self._autocast_dtype is not None
            else contextlib.nullcontext()
        )
        with self._torch.no_grad(), autocast:
            return self._policy.predict_action_chunk(batch, **kwargs)

    def close(self) -> None:
        """Drop the loaded modules, then reclaim their VRAM.

        Order matters: ``empty_cache()`` only returns already-free blocks,
        so flushing while this adapter still holds the policy frees nothing.
        See ``openral_rskill._vla_core.release_torch_modules``.
        """
        if self._chunk_executor is not None:
            self._chunk_executor.stop()
            self._chunk_executor = None
        # Before the weights go: `_chunk_forward` tries the graph first, and a
        # replay after close would read freed memory.
        self._cuda_graph = None
        self._cuda_graph_keepalive.clear()
        release_torch_modules(
            self,
            "_policy",
            "_preprocessor",
            "_postprocessor",
            device=self.device,
            torch=self._torch,
        )

    def _build_batch(self, observation: Observation, instruction: str) -> dict[str, Any]:
        torch = self._torch
        batch: dict[str, Any] = {"task": instruction or observation.get("task", "")}

        images = observation.get("images", {})
        # Slot -> checkpoint view, from the manifest (LIBERO: camera1 -> image).
        cam_alias = self._camera_aliases
        from openral_sim.policies._video_capture import to_input_frame

        # Record a stitched preview of every camera handed to the policy so
        # the debug video shows the real multi-camera input, not only the last
        # stream in the adapter loop.
        preview_frames: list[NDArray[np.uint8]] = []
        for cam_key in self._camera_keys:
            img = images.get(cam_key)
            if img is None:
                continue
            # `flip_vertical` is the canonical openpi-robocasa flip (H only,
            # matching `RoboCasaGymEnv.process_img`). Apply it before any
            # other transform so the input-frame debug panel and the
            # tensor handed to the policy share the same orientation.
            if self._flip_vertical:
                img = np.ascontiguousarray(np.asarray(img)[::-1, :, :])
            preview = to_input_frame(img, flip_180=self._flip_images_180)
            if preview is not None:
                preview_frames.append(preview)
            t = image_to_chw_tensor(img, torch=torch, device=self.device)
            if self._flip_images_180:
                t = torch.flip(t, dims=[1, 2])
            t = t.unsqueeze(0).to(self.device)
            batch_key = self._image_input_template.format(cam=cam_alias.get(cam_key, cam_key))
            batch[batch_key] = t

        self._last_input_frame = preview_frames

        state = observation.get("state")
        if state is not None:
            state_np = np.asarray(state, dtype=np.float32)
            if self._state_dim is not None and state_np.shape[0] != self._state_dim:
                if state_np.shape[0] < self._state_dim:
                    pad = np.zeros(self._state_dim - state_np.shape[0], dtype=np.float32)
                    state_np = np.concatenate([state_np, pad])
                else:
                    state_np = state_np[: self._state_dim]
            self._last_state = state_np
            batch["observation.state"] = torch.from_numpy(state_np).unsqueeze(0).to(self.device)

        return batch


_log = structlog.get_logger(__name__)


@contextlib.contextmanager
def _pinned_tensor_uploads(module: Any, torch: Any, keepalive: list[Any]) -> Iterator[None]:
    """Make lerobot π0.5's per-forward ``torch.tensor(..., device=cuda)`` capturable.

    ``modeling_pi05`` builds three small tensors from Python data on every
    forward (the prefix and suffix attention-mask patterns, the flow time of
    each denoise step). A ``torch.tensor(data, device="cuda")`` is a
    synchronous pageable copy, which CUDA-graph capture refuses. Inside this
    context the module's ``torch`` name resolves to a shim whose ``tensor``
    builds the host tensor in pinned memory and uploads it ``non_blocking``,
    a copy the graph records and replays from that pinned buffer. The values
    are fixed by the model's shapes and step count, identical on every call,
    so replaying the recorded upload is exact. ``keepalive`` owns the pinned
    buffers for as long as the graph exists. Only warm-up and capture run
    inside; the module's ``torch`` is restored on exit, so an eager forward
    never sees the shim.
    """
    real = module.torch

    def _tensor(data: Any, *args: Any, device: Any = None, **kwargs: Any) -> Any:
        if device is None or real.device(device).type != "cuda":
            return real.tensor(data, *args, device=device, **kwargs)
        host = real.tensor(data, *args, **kwargs).pin_memory()
        keepalive.append(host)
        return host.to(device, non_blocking=True)

    class _TorchShim(types.ModuleType):
        def __getattr__(self, name: str) -> Any:
            return getattr(real, name)

    shim = _TorchShim("torch")
    shim.tensor = _tensor  # type: ignore[attr-defined]  # reason: ModuleType instance attribute
    module.torch = shim
    try:
        yield
    finally:
        module.torch = real


def _has_llm_int8_outliers(policy: Any) -> bool:
    """Whether any ``bitsandbytes`` ``Linear8bitLt`` runs the outlier decomposition.

    Checks class names, so it never imports bitsandbytes.
    """
    return any(
        type(m).__name__ == "Linear8bitLt"
        and type(m).__module__.startswith("bitsandbytes")
        and float(getattr(getattr(m, "state", None), "threshold", 0.0) or 0.0) > 0.0
        for m in policy.modules()
    )


def _maybe_cuda_graph(adapter: _PI05Adapter, spec_extra: dict[str, Any], *, trt: bool) -> None:
    """Attach a `CudaGraphChunkForward` when ``policy_extras.cuda_graph`` is true.

    Refused (``ROSConfigError``) for a non-bool flag (YAML ``"false"`` is a
    string, and truthy), and where a graph cannot apply: a non-CUDA device,
    an enabled ``rtc`` block (its per-call guidance arguments always run eager,
    so the graph would never replay), the TensorRT runtime (it replaced the
    forward already), or LLM.int8 weights: bitsandbytes picks the outlier
    columns from each input on the host, which no CUDA graph can capture.
    """
    flag = spec_extra.get("cuda_graph", False)
    if not isinstance(flag, bool):
        raise ROSConfigError(f"pi05: policy_extras.cuda_graph must be a YAML bool, got {flag!r}")
    if not flag:
        return
    if not adapter.device.startswith("cuda"):
        raise ROSConfigError(
            f"pi05: policy_extras.cuda_graph needs CUDA; device={adapter.device!r}"
        )
    if rtc_enabled_in_extra(spec_extra, adapter_name="pi05"):
        raise ROSConfigError(
            "pi05: policy_extras.cuda_graph and an enabled rtc block are exclusive: RTC passes "
            "per-call guidance arguments, which always run eagerly, so the graph never replays"
        )
    if trt:
        raise ROSConfigError(
            "pi05: policy_extras.cuda_graph with the TensorRT runtime attached; the engine "
            "already replaced the torch forward"
        )
    if _has_llm_int8_outliers(adapter._policy):
        raise ROSConfigError(
            "pi05: policy_extras.cuda_graph with int8 (LLM.int8) weights; bitsandbytes "
            "selects outlier columns per input with a host sync, which cannot be captured. "
            "Run bf16 or nf4 with the graph, or int8 without it"
        )
    import lerobot.policies.pi05.modeling_pi05 as modeling

    keepalive = adapter._cuda_graph_keepalive
    torch = adapter._torch
    adapter._cuda_graph = CudaGraphChunkForward(
        adapter._graph_forward,
        torch=torch,
        name="pi05",
        capture_ctx=lambda: _pinned_tensor_uploads(modeling, torch, keepalive),
        device=adapter.device,
    )
    _log.info("pi05.cuda_graph_enabled", device=adapter.device)


def _postprocessor_absolutizes(postprocessor: Any) -> bool:
    """Whether the checkpoint's own postprocessor turns its deltas back into absolutes.

    A lerobot ``absolute_actions_processor`` step (``AbsoluteActionsProcessorStep``,
    enabled; ``use_relative_actions: true`` checkpoints such as the OpenArm restock
    π0.5) already adds the state its paired ``relative_actions_processor`` cached, so
    the adapter must not anchor the same deltas a second time.

    Example:
        >>> _postprocessor_absolutizes(None)
        False
    """
    return any(
        type(step).__name__ == "AbsoluteActionsProcessorStep" and bool(getattr(step, "enabled", 0))
        for step in getattr(postprocessor, "steps", None) or ()
    )


def _delta_action_mask(manifest: Any) -> tuple[bool, ...] | None:
    """Per action channel, whether the checkpoint emits a delta from its observed state.

    Read from ``actuators_required[].control_mode_semantics.mode`` in declaration
    order, ``n_dof`` channels each (openpi's ``DeltaActions`` mask: DROID joint
    position is 7 deltas + an absolute gripper). Only ``joint_position`` actuators
    are anchored, since ``_anchor_deltas`` adds the observed joint state; a delta
    of another kind (e.g. ``cartesian_delta``) is left as emitted. ``None`` when no
    joint-position actuator is a delta.

    Raises:
        ROSConfigError: A delta actuator list where some actuator has no ``n_dof``.

    Example:
        >>> _delta_action_mask(None) is None
        True
    """
    acts = list(getattr(manifest, "actuators_required", None) or [])
    anchored = [
        a.kind == ControlMode.JOINT_POSITION and a.control_mode_semantics.mode == "delta"
        for a in acts
    ]
    if not any(anchored):
        return None
    if any(a.n_dof is None for a in acts):
        raise ROSConfigError(
            "pi05: a delta actuator needs n_dof on every actuators_required entry "
            "(they lay out the action vector in order)"
        )
    return tuple(d for a, d in zip(acts, anchored, strict=True) for _ in range(a.n_dof))


def _refuse_rtc_with_deltas(
    delta_mask: tuple[bool, ...] | None, spec_extra: dict[str, Any]
) -> None:
    """Refuse an *enabled* RTC block on a delta-action checkpoint.

    RTC guides with the previous chunk's raw rows, which ``_anchor_deltas`` anchors
    to an older state. ``rtc: {enabled: false}`` is not RTC and passes.

    Raises:
        ROSConfigError: ``delta_mask`` is set and ``policy_extras.rtc`` is enabled.
    """
    if delta_mask is not None and rtc_enabled_in_extra(spec_extra, adapter_name="pi05"):
        raise ROSConfigError(
            "pi05: RTC guides with the previous chunk's raw rows, which a delta-action "
            "checkpoint anchors to an older state; drop policy_extras.rtc"
        )


def _anchor_deltas(
    action: NDArray[np.float32], state: NDArray[np.float32], mask: tuple[bool, ...]
) -> NDArray[np.float32]:
    """Add ``state`` to the ``mask`` channels of ``action`` (openpi ``AbsoluteActions``).

    Example:
        >>> a = np.array([0.1, 0.5], dtype=np.float32)
        >>> _anchor_deltas(a, np.array([1.0, 0.9], dtype=np.float32), (True, False)).tolist()
        [1.100000023841858, 0.5]
    """
    if action.shape[0] != len(mask) or state.shape[0] < len(mask):
        raise ROSConfigError(
            f"pi05: delta mask has {len(mask)} channels; action has {action.shape[0]}, "
            f"state {state.shape[0]}"
        )
    m = np.asarray(mask)
    out = action.copy()
    out[m] += state[: len(mask)][m]
    return out


def _emitted_action_dim(policy: Any) -> int | None:
    """The checkpoint's own action width (``config.output_features['action']``), if known."""
    try:
        return int(policy.config.output_features["action"].shape[0])
    except (AttributeError, KeyError, TypeError, IndexError):
        return None


def _rebuild_gemma_buffer(name: str, mod: Any, buf: Any, *, torch: Any) -> bool:
    """π0.5's ``BufferRebuilder`` hook: the Gemma buffers a meta-init cannot load.

    * RoPE ``*.inv_freq`` / ``*.original_inv_freq`` —
      ``1/(theta**(arange(0,d,2)/d))`` with ``theta`` from the module's
      ``config.rope_parameters`` (transformers 5), else its ``rope_theta`` /
      ``base`` attribute, else Gemma's 10000 (garbage -> NaN rotation);
    * ``*.embed_scale`` — Gemma's ``sqrt(hidden_size)`` token-embedding scale
      (``GemmaTextScaledWordEmbedding``), kept by the module as the plain float
      ``scalar_embed_scale``. Left as garbage, every language token is scaled
      by noise and the policy runs to completion producing plausible-looking
      nonsense: cosine 0.03 against ``from_pretrained`` on the OpenArm pick-and-place
      checkpoint (Thor, 2026-09-23), while all 813 loaded tensors matched.

    ``position_ids`` and the refusal of any other non-persistent buffer are the
    shared ``rebuild_non_persistent_buffers``'s job.
    """
    if name.endswith((".inv_freq", ".original_inv_freq")):
        d = buf.shape[-1] * 2
        rope_params = getattr(getattr(mod, "config", None), "rope_parameters", None)
        theta = 10000.0
        if isinstance(rope_params, dict) and rope_params.get("rope_theta"):
            theta = float(rope_params["rope_theta"])
        elif getattr(mod, "rope_theta", None) or getattr(mod, "base", None):
            theta = float(getattr(mod, "rope_theta", None) or mod.base)
        freqs = 1.0 / (
            theta ** (torch.arange(0, d, 2, dtype=torch.float32, device=buf.device).float() / d)
        )
        buf.copy_(freqs.to(buf.dtype))
        return True
    if name.endswith(".embed_scale"):
        scalar = getattr(mod, "scalar_embed_scale", None)
        width = getattr(mod, "embedding_dim", None)
        if scalar is None and width is None:
            # Unknown layout: leave it to the shared refusal, which names it.
            return False
        scale = float(scalar) if scalar is not None else float(mod.embedding_dim) ** 0.5
        buf.copy_(torch.tensor(scale, dtype=buf.dtype, device=buf.device))
        return True
    return False


def _init_pi05_buffers(policy: Any, *, torch: Any) -> None:
    """Rebuild a meta-initialised π0.5's non-persistent buffers (shared rules + Gemma hook)."""
    rebuild_non_persistent_buffers(
        policy, torch=torch, family="pi05", rebuild=partial(_rebuild_gemma_buffer, torch=torch)
    )


class _SourceKey(str):
    """A checkpoint key riding through lerobot's key fixer in place of its tensor.

    ``_fix_pytorch_state_dict_keys`` copies the PaliGemma ``lm_head`` tensor
    into ``embed_tokens`` with ``value.clone()``; a key has nothing to clone.
    """

    __slots__ = ()

    def clone(self) -> _SourceKey:
        return self


def _lerobot_key_map(policy: Any) -> KeyMap:
    """π0.5's ``KeyMap`` hook: exactly the renames ``PI05Policy.from_pretrained`` applies.

    lerobot 0.6 ``from_pretrained`` runs ``_fix_pytorch_state_dict_keys`` (openpi
    layout: ``action_time_mlp_*`` -> ``time_mlp_*``, ``state_proj.*`` and
    adaRMS-mismatched norm weights dropped, ``lm_head`` also written to
    ``embed_tokens``) and then prefixes ``model.`` onto every key lacking it.
    This calls the policy's own fixer with the key names as values, so a
    lerobot upgrade that changes the renames changes them here too.

    lerobot 0.7 (transformers 5.22 flattened the SigLIP tower) adds one more
    rename outside the fixer: a ``load_state_dict`` pre-hook,
    ``rename_legacy_vision_model_keys``, maps ``vision_tower.vision_model.*`` to
    ``vision_tower.*``. This loader copies tensors by name and never calls
    ``load_state_dict``, so the hook is applied here; without it 437 SigLIP
    tensors of ``lerobot/pi05_libero_finetuned_v044`` match nothing.
    """
    from lerobot.policies.utils import rename_legacy_vision_model_keys

    def key_map(keys: list[str]) -> dict[str, str]:
        fixed = policy._fix_pytorch_state_dict_keys({k: _SourceKey(k) for k in keys}, policy.config)
        rename_legacy_vision_model_keys(policy, fixed, "")
        return {
            (name if name.startswith("model.") else f"model.{name}"): str(source)
            for name, source in fixed.items()
        }

    return key_map


def _pi05_phase(name: str, **fields: Any) -> Any:
    """Shortcut for ``phase_timer(name, prefix="pi05", gpu_mb=True, log=_log)``.

    Keeps the call-site short while every pi05 phase consistently emits
    ``pi05_<name>_{start,heartbeat,done}`` events on the per-module
    logger. ``gpu_mb=True`` because every measurable pi05 phase either
    moves tensors to / from the GPU or sits adjacent to one that does
    (``init_empty_weights`` → ``quantize_nf4`` → ``prequant_state_load``
    → ``to_device``); the heartbeat's GPU footprint reading is what
    distinguishes "stuck on CPU allocation" from "stuck on a CUDA call".
    """
    return phase_timer(name, prefix="pi05", gpu_mb=True, log=_log, **fields)


def _has_device_step(pretrained_path: str) -> bool:
    """Whether the saved ``policy_preprocessor.json`` carries a ``device_processor`` step.

    Example:
        >>> _has_device_step("/nonexistent")
        False
    """
    import json
    from pathlib import Path

    path = Path(pretrained_path) / "policy_preprocessor.json"
    if not path.is_file():
        return False
    steps = json.loads(path.read_text()).get("steps") or []
    return any(step.get("registry_name") == "device_processor" for step in steps)


def _resolve_pretrained_path(spec: Any, repo_id: str, revision: str | None = None) -> str:
    """Return a local directory containing the lerobot processor sidecars.

    Three URI shapes: an absolute local path is returned verbatim (a
    pre-converted lerobot checkpoint dir); a bare rSkill reference with a
    manifest ``processors`` block downloads exactly the two processor
    files via ``openral_sim.policies._processors.resolve_processor_dir``
    (mirrors SmolVLA / modern-ACT); a bare HF Hub repo id is
    snapshot-downloaded. The prequantized fast path
    (``load_prequantized_state_for_rskill``) pulls only ``config.json`` +
    ``model.safetensors`` + ``quantization_metadata.json``, so the
    snapshot here fetches without ``local_files_only`` to backfill any
    missing ``policy_preprocessor.json`` / ``policy_postprocessor.json``
    (~5 HEADs, ~0.5 s warm cache).
    """
    import os

    if os.path.isabs(repo_id) or os.path.exists(repo_id):
        return repo_id

    return resolve_processor_dir(spec, repo_id, revision=revision)


@POLICIES.register(
    "pi05",
    install_groups=("vla",),
    # accelerate: the fast meta-init path's `init_empty_weights` (see _build_pi05).
    required_imports=("transformers", "accelerate", "lerobot.policies.pi05.modeling_pi05"),
)
def _build_pi05(env_cfg: Any) -> _PI05Adapter:  # noqa: PLR0915  # reason: load-phase orchestration (from_pretrained/meta-init/quantize/prequant/to_device) is naturally long
    """Load a π0.5 LIBERO/SO-100 finetune via the lerobot ``PI05Policy``."""
    spec = env_cfg.vla
    device = resolve_device(spec)

    # Heavy first-import cost (torch + transformers + lerobot pulling in
    # safetensors/huggingface_hub/accelerate) is ~10-30s per process;
    # wrap it so it shows in the load timeline. Shared torch +
    # `make_pre_post_processors` import lives in `_policy_loading`;
    # `PI05Policy` is pulled here to keep the lerobot dispatch local.
    with _pi05_phase("imports"):
        torch, make_pre_post_processors = lazy_import_lerobot("π0.5")
        from lerobot.policies.pi05.modeling_pi05 import PI05Policy

    # Loaded once, reused below for dtype/chunk-replay/image-preprocessing
    # resolution. Returns None for bare hf:// / local URIs; pi05 tolerates
    # either shape.
    manifest = load_manifest_for_spec(spec)

    # Load dtype: nf4/int4 -> bitsandbytes NF4, 3.4B backbone fits <=4 GiB;
    # int8 -> bnb.nn.Linear8bitLt, ~7 GiB peak, more accurate than nf4 on
    # outlier-heavy attention; bf16 -> ~7 GiB (tight on 8 GiB); fp32 ->
    # ~13.6 GiB; default -> nf4 on CUDA, fp32 on CPU.
    # `PI05Policy.from_pretrained` has no dtype kwarg, so torch's default
    # dtype is set while loading; nf4/int8 quantize Linear weights post-load.
    plan = resolve_quant_plan(
        spec, manifest, default=default_dtype_for_device(device), loader="lerobot"
    )
    require_supported_dtype(
        plan, frozenset({"nf4", "int8", "bf16", "fp16", "fp32", "none"}), "pi05"
    )
    dtype_str = plan.dtype or default_dtype_for_device(device)
    use_nf4 = dtype_str == "nf4"
    use_int8 = dtype_str == "int8"
    torch_dtype = torch_dtype_for(torch, None if (use_nf4 or use_int8) else dtype_str, device)

    # What `resolve_quant_plan` checked is what is loaded.
    repo_id, revision = checkpoint_to_load(plan, spec.weights_uri, adapter_name="π0.5")

    # A LoRA rSkill (`base_weights_uri` set): config + processors come from the
    # adapter repo (`repo_id`), the weights from the base, and the low-rank pairs
    # are merged right after the load, before any quantization (`_merge_lora`).
    base_uri = getattr(manifest, "base_weights_uri", None)
    weights_repo, weights_rev = (
        finish_check(plan, *resolve_base_weights(plan.base_weights or base_uri), what="π0.5")
        if base_uri is not None
        else (repo_id, revision)
    )

    def _merge_lora(loaded: Any) -> None:
        if base_uri is None:
            return
        with _pi05_phase("lora_merge", repo=repo_id, base=weights_repo):
            merge_lora_into_policy(
                loaded,
                fetch_adapter_dir(repo_id, revision),
                torch=torch,
                base_repo_id=None if base_uri.startswith("local://") else weights_repo,
            )

    # PI05Policy.__init__ ends with `self.model.to(config.device)` — if
    # device="cuda" we'd OOM before `from_pretrained` returns. Construct
    # on CPU, quantize/cast there, then move once.
    import lerobot.policies.pi05.modeling_pi05 as _pi05_mod  # noqa: F401  registers PI05Config in the choice registry
    from lerobot.configs.policies import PreTrainedConfig

    # `config.json` HEAD validation on every load; ~1-5s on a cold connection.
    with _pi05_phase("config_load", repo=repo_id):
        pi05_cfg = PreTrainedConfig.from_pretrained(repo_id, revision=revision)
    if getattr(pi05_cfg, "use_peft", False) and base_uri is None:
        raise ROSConfigError(
            f"pi05: {repo_id} is a PEFT adapter (config use_peft: true); set the rSkill's "
            "base_weights_uri to the checkpoint it was trained on"
        )
    pi05_cfg.device = "cpu"
    # torch.compile bakes the graph at construction time; a later nf4
    # requantization (compute_dtype=bf16) trips a cached-graph dtype
    # mismatch at forward time, so disable compile whenever dtypes may mutate.
    if hasattr(pi05_cfg, "compile_model"):
        pi05_cfg.compile_model = False

    # Fast meta-init: `from_pretrained`/`PI05Policy(cfg)` take ~143s on CPU
    # to allocate + zero-init the 3.4B-param graph (per-tensor
    # `torch.empty` is the bottleneck, not the safetensors load).
    # `accelerate.init_empty_weights` assigns meta-device tensors (shape,
    # no storage); the Linear4bit rewrite + prequant state load below
    # materialise real storage once — measured ~14s vs ~157s slow path
    # (11x). Two cases qualify: nf4 with a prequant pack
    # (`detect_prequantized_nf4` finds `quantization_metadata.json` +
    # sibling nf4 safetensors, 1 HF HEAD, ~100ms warm/1-3s cold), or int8
    # (no prequant pack; loads bf16 `model.safetensors` directly, bnb's
    # `Int8Params.cuda()` packs to int8 on the final `.to(<cuda>)`).
    if use_nf4:
        with _pi05_phase("detect_prequant"):
            prequant_repo = pro_quantization(what="pi05").detect_prequantized_nf4(spec)
    else:
        prequant_repo = None
    if prequant_repo is not None and base_uri is not None:
        raise ROSConfigError(
            "pi05: a prequantized nf4 pack cannot take a LoRA merge (its weights are already "
            "packed); load the LoRA rSkill at bf16/fp32, or ship a pack built from the merged model"
        )
    nf4_fast_meta_init = prequant_repo is not None
    int8_fast_meta_init = use_int8 and device.startswith("cuda")
    # Plain bf16 on CUDA: build on meta, allocate on the GPU, stream the
    # safetensors tensors straight onto it. lerobot's `from_pretrained`
    # materialises the whole 3.6 B graph on the CPU first — 347 s idle and
    # 666 s under a live graph on a Jetson AGX Orin (no native bf16 on its
    # cores) against a 0.1 s mmap of the weights themselves.
    bf16_fast_meta_init = (
        not use_nf4 and not use_int8 and torch_dtype == torch.bfloat16 and device.startswith("cuda")
    )
    use_fast_meta_init = nf4_fast_meta_init or int8_fast_meta_init or bf16_fast_meta_init
    # The safetensors source that will provide the state_dict after
    # meta init. None means "no fast path; load via from_pretrained".
    fast_state_repo: str | None = (
        prequant_repo
        if nf4_fast_meta_init
        else (weights_repo if (int8_fast_meta_init or bf16_fast_meta_init) else None)
    )

    # Peek the safetensors header so `reset_parameters` can skip modules
    # the state-dict load will overwrite anyway — was the dominant CPU
    # cost (~60s of a 95s warm-cache load) before this gate. None means
    # the peek failed; fall back to the full reset.
    fast_state_keys: set[str] | None = (
        peek_safetensors_keys(
            fast_state_repo, revision=weights_rev if fast_state_repo == weights_repo else None
        )
        if fast_state_repo is not None
        else None
    )

    prev_dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch_dtype)
    try:
        if use_fast_meta_init:
            # reason: accelerate ships no py.typed; the exact code differs by install state
            from accelerate import init_empty_weights  # type: ignore[import-untyped,unused-ignore]

            # cfg.device='meta' suppresses `PI05Policy.__init__`'s internal
            # `self.model.to(config.device)`, which would otherwise raise
            # "Cannot copy out of meta tensor" (no storage yet).
            pi05_cfg.device = "meta"
            with (
                _pi05_phase(
                    "init_empty_weights",
                    repo=repo_id,
                    prequant_repo=prequant_repo,
                    dtype=dtype_str,
                ),
                init_empty_weights(),
            ):
                policy = PI05Policy(pi05_cfg)
            # Reset immediately so later cfg.device-aware code (position_id
            # allocation, batch placement) sees the real device; params
            # stay meta until `to_empty` below.
            pi05_cfg.device = "cpu"
            if hasattr(policy, "config"):
                with contextlib.suppress(Exception):
                    policy.config.device = "cpu"
        else:
            # PaliGemma graph allocation + state_dict load is fully silent
            # inside transformers/lerobot and takes ~2 min on a warm cache.
            # Heartbeat so the user can tell loading from hung.
            with _pi05_phase("from_pretrained", repo=weights_repo, dtype=dtype_str):
                policy = PI05Policy.from_pretrained(
                    weights_repo, config=pi05_cfg, revision=weights_rev
                )
    finally:
        torch.set_default_dtype(prev_dtype)
    if not use_fast_meta_init:
        _merge_lora(policy)

    # The int8 / bf16 loaders stream through lerobot's key normalisation, so the
    # reset skip-set must speak the normalised names too; the nf4 prequant pack
    # keeps its own layout.
    source_keys = (
        set(_lerobot_key_map(policy)(sorted(fast_state_keys)))
        if fast_state_keys is not None and (int8_fast_meta_init or bf16_fast_meta_init)
        else fast_state_keys
    )

    if use_nf4:
        if not device.startswith("cuda"):
            raise ROSConfigError(
                "nf4 quantization for π0.5 requires a CUDA device; got "
                f"device={device!r}. Set vla.extra.dtype='bf16' to load on CPU/MPS."
            )
        # Pre-cast every fp32 leaf param/buffer to bf16 before quantization
        # so the surviving non-Linear bits (embeddings, norms, biases) are
        # uniformly bf16 — else PaliGemma forward trips a Float/BFloat16
        # mat1/mat2 dtype mismatch.
        if not use_fast_meta_init:
            # init_empty_weights params are meta-device (no .data to cast);
            # the prequant state load below materialises bf16 directly, so
            # this cast is a no-op on that path.
            with _pi05_phase("precast_bf16"):
                for p in policy.parameters():
                    if p.dtype == torch.float32:
                        p.data = p.data.to(torch.bfloat16)
                for b in policy.buffers():
                    if b.dtype == torch.float32:
                        b.data = b.data.to(torch.bfloat16)
        with _pi05_phase("quantize_nf4"):
            # Fast meta-init path: build new bnb.nn.Linear4bit shells on
            # meta too, not real CPU storage (would allocate ~7 GiB of bf16
            # placeholders only to be overwritten by `to_empty` + prequant load).
            pro_quantization(what="pi05").quantize_nf4_in_place(
                policy,
                torch=torch,
                compute_dtype=torch.bfloat16,
                new_modules_on_meta=use_fast_meta_init,
            )
        if use_fast_meta_init:
            # `to_empty` materialises real (uninitialised) CPU storage for
            # every still-meta param (Linear4bit modules from the previous
            # step already have real bnb storage). The prequant state load
            # below refuses any parameter/persistent buffer it cannot fill,
            # but the non-persistent RoPE inv_freq buffers are never in it
            # (``init_buffers`` rebuilds them) — leaving uninit garbage is
            # fatal: RMSNorm.weight=0 zeros its block output, softmax
            # saturates, NaNs propagate, and an F.embedding gather later
            # reads an out-of-bounds index and CUDA asserts.
            # `reset_parameters()` restores PyTorch's normal __init__ values
            # (kaiming for Linear, ones for norms, zeros for biases, normal
            # for embeddings) for any module the load does not cover.
            # Staging on CPU (vs `to_empty(device=cuda)` directly, ~19s
            # faster) avoids an 8 GiB OOM: bitsandbytes' Params4bit
            # `__torch_function__` doesn't intercept `empty_like`, so
            # `to_empty` on cuda would allocate the full pre-quant bf16
            # footprint (~6.5 GiB) before the nf4 pack (~4 GiB) replaces it.
            # Split into measurable sub-phases: `to_empty` (~7 GiB CPU,
            # mmap-lazy under Linux), `reset_parameters` (measured dominant
            # cost, ~30-60s warm-cache on an RTX 4070 host, mostly wasted
            # since the prequant load overwrites it — `fast_state_keys`
            # lets it skip already-covered modules), `init_buffers`
            # (re-derives position_ids + RoPE inv_freq, dropped by meta-init).
            with _pi05_phase("to_empty"):
                policy.to_empty(device="cpu")
            with _pi05_phase("reset_parameters"):
                _targeted_reset_parameters(policy, covered_keys=fast_state_keys)
            # `*.position_ids` (int64): vision embedding index table, set
            # to `arange(num_patches)`; garbage → CUDA index-out-of-bounds
            # assert on the embedding gather. `*.inv_freq` /
            # `*.original_inv_freq` (bf16/fp32): RoPE rotary coefficients
            # `1/(theta**(arange(0,d,2)/d))`, carried by PaliGemma +
            # gemma_expert with d=128 and theta from the model config;
            # garbage → NaN RoPE rotation contaminating the attention path.
            with _pi05_phase("init_buffers"), torch.no_grad():
                _init_pi05_buffers(policy, torch=torch)
        # If the rSkill ships a prequantized state dict
        # (`quantization_metadata.json` at the HF repo root), load it over
        # the rewritten Linear4bit modules, replacing the ~30s bf16->nf4
        # quantize-on-`.to(cuda)` with a ~1-2s state-dict load. Produced by
        # `tools/quantize_rskill.py`.
        with _pi05_phase("prequant_state_load"):
            pro_quantization(what="pi05").load_prequantized_state_for_rskill(
                policy, spec, torch=torch, log_event_prefix="pi05"
            )
        # Peak GPU memory hits here: the nf4-packed weights are smaller
        # than the bf16 placeholders they replace.
        with _pi05_phase("to_device", device=device):
            policy = policy.to(device=device)
    elif use_int8:
        if not device.startswith("cuda"):
            raise ROSConfigError(
                "int8 quantization for π0.5 requires a CUDA device; got "
                f"device={device!r}. Set vla.extra.dtype='bf16' to load on CPU/MPS."
            )
        if int8_fast_meta_init:
            # Fast meta-init path: no int8 prequant safetensors exist (the
            # LLM.int8 SCB sub-state inside `Int8Params` doesn't round-trip
            # through safetensors), but we still skip lerobot's ~152s
            # `PI05Policy.from_pretrained` allocation: build on meta
            # (already done above), swap Linears -> Linear8bitLt also on
            # meta, `to_empty` to real CPU storage, then load the source
            # bf16 `model.safetensors` via `policy.load_state_dict`. bnb's
            # int8 pack happens on the final `policy.to(<cuda>)`, same as
            # the slow path.
            with _pi05_phase("quantize_int8"):
                pro_quantization(what="pi05").quantize_int8_in_place(
                    policy,
                    torch=torch,
                    compute_dtype=torch.bfloat16,
                    new_modules_on_meta=True,
                )
            with _pi05_phase("to_empty"):
                policy.to_empty(device="cpu")
            # Re-establish weight tying before the reset walk, then expand
            # `fast_state_keys` to cover tied params. Without this, the
            # ~0.5B-param `embed_tokens.weight` (tied to `lm_head.weight`)
            # eats a ~10s `normal_` init that `load_state_dict` would
            # immediately discard via the tie.
            _tie_transformers_weights(policy)
            int8_reset_keys = (
                expand_covered_keys_via_tied_storage(policy, source_keys)
                if source_keys is not None
                else None
            )
            with _pi05_phase("reset_parameters"):
                _targeted_reset_parameters(policy, covered_keys=int8_reset_keys)
            # Same buffer reconstruction as the nf4 fast meta-init branch
            # above: position_ids + RoPE inv_freq need canonical values
            # since `load_state_dict` won't fill them (not parameters in
            # the source safetensors).
            with _pi05_phase("init_buffers"), torch.no_grad():
                _init_pi05_buffers(policy, torch=torch)
            # Streamed into the still-bf16 CPU Linear8bitLt weights with the same
            # key normalisation and fail-closed coverage check as the bf16 path.
            with _pi05_phase("bf16_state_load", repo=weights_repo):
                stream_state_into_policy(
                    policy,
                    weights_repo,
                    torch=torch,
                    family="pi05",
                    revision=weights_rev,
                    key_map=_lerobot_key_map(policy),
                )
            _merge_lora(policy)
            # `to_empty` above stripped the `Int8Params` subclass from
            # every `Linear8bitLt.weight`; re-wrap so `policy.to(<cuda>)`
            # dispatches through `Int8Params.cuda` (bf16->int8 pack)
            # instead of `Tensor.to` (would copy 7 GiB bf16 to GPU, OOM).
            with _pi05_phase("rebuild_int8_params"):
                rebuilt = pro_quantization(what="pi05").rebuild_int8_params_for_linear8bitlt(policy)
                _log.info("pi05_int8_params_rewrapped", modules=rebuilt)
            with _pi05_phase("to_device", device=device):
                policy = policy.to(device=device)
        else:
            # Slow fallback: bf16 from_pretrained (already paid above,
            # ~152s) -> bf16 precast -> bnb rewrite -> device move. Kept
            # for a CPU-only host even though the int8 raise above
            # currently rejects CPU (int8_fast_meta_init is CUDA-gated).
            with _pi05_phase("precast_bf16"):
                for p in policy.parameters():
                    if p.dtype == torch.float32:
                        p.data = p.data.to(torch.bfloat16)
                for b in policy.buffers():
                    if b.dtype == torch.float32:
                        b.data = b.data.to(torch.bfloat16)
            with _pi05_phase("quantize_int8"):
                pro_quantization(what="pi05").quantize_int8_in_place(
                    policy,
                    torch=torch,
                    compute_dtype=torch.bfloat16,
                    new_modules_on_meta=True,
                )
            with _pi05_phase("to_device", device=device):
                policy = policy.to(device=device)
    elif bf16_fast_meta_init:
        with _pi05_phase("to_empty", device=device):
            policy.to_empty(device=device)
        _tie_transformers_weights(policy)
        bf16_reset_keys = (
            expand_covered_keys_via_tied_storage(policy, source_keys)
            if source_keys is not None
            else None
        )
        with _pi05_phase("reset_parameters"):
            _targeted_reset_parameters(policy, covered_keys=bf16_reset_keys)
        with _pi05_phase("init_buffers"), torch.no_grad():
            _init_pi05_buffers(policy, torch=torch)
        with _pi05_phase("bf16_state_stream", repo=weights_repo, device=device):
            stream_state_into_policy(
                policy,
                weights_repo,
                torch=torch,
                family="pi05",
                revision=weights_rev,
                key_map=_lerobot_key_map(policy),
            )
        _merge_lora(policy)
    else:
        # Cast on CPU first, then move to GPU. Doing both in one .to() loads
        # each parameter onto CUDA in fp32 before the dtype conversion, which
        # peaks at full fp32 (~13.6 GiB for π0.5) and OOMs on 8 GiB GPUs.
        with _pi05_phase("cast_and_to_device", device=device, dtype=dtype_str):
            policy = policy.to(dtype=torch_dtype).to(device=device)
    policy.eval()

    # Chunk replay: same lerobot `select_action` queue as SmolVLA. The
    # shipped pi05 checkpoint defaults to `n_action_steps=1`, so a single
    # env step pays a full PaliGemma forward (~3.4B params). torch.compile
    # is not plumbed here since `pi05_cfg.compile_model` is forced off
    # above to keep the quantization path stable.
    apply_chunk_replay(policy, spec.extra, manifest=manifest)

    # `_resolve_pretrained_path` -> `resolve_processor_dir` ->
    # `materialize_processor_dir` fans out into 2 `hf_hub_download` calls
    # for the two processor jsons plus any sibling `state_file`
    # safetensors; each HEAD-checks the cache (~100ms warm, seconds cold).
    with _pi05_phase("processor_dir", repo=repo_id):
        pretrained_path = _resolve_pretrained_path(spec, repo_id, revision)
    with _pi05_phase("make_processors"):
        # Suppresses the 5 HF HEAD/metadata round-trips lerobot's
        # `TokenizerProcessorStep` would otherwise fire at
        # `google/paligemma-3b-pt-224` on every load, warm cache or not.
        # A saved `device_processor` names the training host's device (often
        # "cuda"); pin it to this load's device so the same rSkill runs anywhere.
        # lerobot refuses an override for a step the pipeline lacks, hence the check.
        preprocessor, postprocessor = call_make_processors_cached_first(
            make_pre_post_processors,
            policy.config,
            pretrained_path=pretrained_path,
            preprocessor_overrides=(
                {"device_processor": {"device": device}}
                if _has_device_step(pretrained_path)
                else {}
            ),
        )

    # flip_vertical (the openpi-robocasa `RoboCasaGymEnv.process_img`
    # H-only flip) is part of the typed ImagePreprocessing contract; the
    # human300 manifests carry it on, RoMALab MG_300 manifests carry it off.
    ip = resolve_image_preprocessing(manifest, spec.extra)
    flip_vertical = ip.flip_vertical
    state_dim = resolve_state_dim(manifest, spec.extra)
    scene_cameras = getattr(env_cfg.scene, "cameras", None)
    cam_keys = resolve_camera_keys(manifest, spec.extra, scene_cameras=scene_cameras)

    # Opt-in TensorRT runtime: swaps sample_actions for split-ONNX TRT
    # engines, as SmolVLA/ACT do. The hook ships in the private
    # openral-pro-trt package, looked up by name; a host without it falls
    # through to the torch path unwired above.
    trt = maybe_attach_pro_hooks(
        "pi05",
        policy,
        repo_id=repo_id,
        revision=revision,
        device=device,
        n_cameras=len(cam_keys),
    )
    if trt:
        _log.info("pi05.runtime_tensorrt", repo_id=repo_id, n_cameras=len(cam_keys))

    if _postprocessor_absolutizes(postprocessor):
        # The checkpoint's own postprocessor makes its deltas absolute (explicit, §1.4).
        _log.info("pi05.delta_actions_absolutized_by_postprocessor", repo_id=repo_id)
        delta_mask = None
    else:
        delta_mask = _delta_action_mask(manifest)
    _refuse_rtc_with_deltas(delta_mask, spec.extra)
    ac = getattr(manifest, "action_contract", None)
    action_dim = ac.dim if ac is not None else None
    emitted = _emitted_action_dim(policy)
    if action_dim is not None and emitted is not None and emitted > action_dim:
        # Explicit, never silent (CLAUDE.md §1.4): the checkpoint pads its action.
        _log.info("pi05.action_truncated", emitted_dim=emitted, contract_dim=action_dim)
    if delta_mask is not None:
        _log.info("pi05.delta_actions", mask=delta_mask)

    adapter = _PI05Adapter(
        spec=spec,
        device=device,
        _policy=policy,
        _preprocessor=preprocessor,
        _postprocessor=postprocessor,
        _torch=torch,
        _flip_images_180=ip.flip_180,
        _flip_vertical=flip_vertical,
        _state_dim=state_dim,
        _camera_keys=cam_keys,
        _image_input_template=ip.input_template,
        _camera_aliases=dict(ip.aliases),
        _delta_mask=delta_mask,
        _action_dim=action_dim,
        # Needed whenever policy params are reduced precision (nf4 with
        # bf16 compute, or pure bf16/fp16): PaliGemma's forward computes
        # some intermediates (RMSNorm, RoPE, image-embedding projections)
        # in fp32, colliding with bf16 Linear weights ("mat1 and mat2 must
        # have the same dtype"). autocast up/down-casts at op boundaries;
        # the input-cast matches the preprocessor's fp32 tensors to it.
        _input_dtype=(
            torch.bfloat16
            if (use_nf4 or use_int8 or torch_dtype == torch.bfloat16)
            else (torch.float16 if torch_dtype == torch.float16 else None)
        ),
        _autocast_dtype=(
            torch.bfloat16
            if (use_nf4 or use_int8 or torch_dtype == torch.bfloat16)
            else (torch.float16 if torch_dtype == torch.float16 else None)
        ),
    )
    _maybe_cuda_graph(adapter, spec.extra, trt=bool(trt))
    adapter._chunk_executor = build_chunk_executor(
        spec.extra,
        policy=policy,
        chunk_fn=adapter._chunk_forward,
        adapter_name="pi05",
        postprocess_action=adapter._finished_action,
        rtc_prefix_fn=relative_rtc_prefix_fn(preprocessor, device=device),
    )
    if adapter._cuda_graph is not None and adapter._chunk_executor is None:
        # Only the executor calls `_chunk_forward`; lerobot's own `select_action`
        # queue would bypass the graph and the flag would silently do nothing.
        raise ROSConfigError(
            "pi05: policy_extras.cuda_graph needs the chunk executor (chunk_prefetch / "
            "n_action_steps > 1); without it the forward never goes through the graph"
        )
    return adapter
