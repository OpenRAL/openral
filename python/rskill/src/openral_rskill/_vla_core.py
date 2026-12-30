"""Shared helpers for VLA adapters (Layer 3 — Skill / S1).

Internal module. Only ``hf_download_cached_first`` is re-exported from the
``openral_rskill`` package root; the rest stays internal.

Every VLA family — SmolVLA, π0.5, xVLA, ACT, Diffusion Policy — needs the
same three things at the boundary:

1. Resolve ``VLASpec.device`` (``"auto"`` → ``"cuda:0"`` / ``"mps"`` / ``"cpu"``).
2. Resolve ``VLASpec.weights_uri`` (a bare rSkill reference — name, path, or HF repo id)
   to a bare HuggingFace Hub repo id.
3. Call ``policy.select_action(batch)`` inside an ``inference_span`` and a
   ``torch.no_grad()`` context, then squeeze the result to a 1-D float32
   NumPy action.

This module owns those three seams — sharing them fixed ``openral sim run``
producing no inference spans (``inference_span`` had only existed on the
skill-side copy). Family-specific batch construction, camera handling, and
post-processor pipelines stay where they are.
"""

from __future__ import annotations

import contextlib
import gc
import os
import re
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from time import perf_counter_ns
from typing import TYPE_CHECKING, Any

import numpy as np
import structlog
from numpy.typing import NDArray
from openral_core.exceptions import ROSConfigError, ROSRuntimeError
from openral_observability import InferenceKind as _InferenceKind
from openral_observability import inference_span, semconv

if TYPE_CHECKING:
    from openral_core import ImagePreprocessing, RSkillManifest, VLASpec

    from openral_rskill.executor import ChunkedExecutor

# Re-exported from the span helper that owns the label (design §9 closed set);
# kept in `__all__` here for the adapters that import it from _vla_core.
InferenceKind = _InferenceKind


def resolve_device(spec: VLASpec) -> str:
    """Resolve ``VLASpec.device`` to a concrete torch device string.

    ``"auto"`` resolves to ``"cuda:0"`` if CUDA is available, then ``"mps"``
    on Apple Silicon, then ``"cpu"``. Any other value is returned as-is.

    Args:
        spec: The ``openral_core.VLASpec`` from a SimEnvironment config.

    Returns:
        A torch device string (``"cpu"``, ``"cuda:0"``, ``"mps"``).
    """
    if spec.device != "auto":
        return spec.device
    try:
        import torch
    except ImportError:
        return "cpu"
    if torch.cuda.is_available():
        return "cuda:0"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def resolve_rskill_repo_id(weights_uri: str, *, adapter_name: str) -> str:
    """Resolve a bare rSkill reference to a bare HF Hub repo id.

    VLA adapters only accept rSkill-backed weights so the manifest (and
    its embodiment / capability / sensor contract) is always the source
    of truth. Explicit URI schemes (``hf://``, ``local://``, ``file://``)
    are rejected — pass a bare name or path instead.

    Args:
        weights_uri: The full ``VLASpec.weights_uri`` value.
        adapter_name: Human-readable adapter name used in the error message
            (e.g. ``"SmolVLA"``, ``"xVLA"``, ``"Diffusion Policy"``).

    Returns:
        Bare HF Hub repo id, e.g. ``"lerobot/smolvla_libero"``.

    Raises:
        ROSConfigError: If ``weights_uri`` carries an explicit URI scheme.
    """
    for bad in ("hf://", "local://", "file://", "http://", "https://"):
        if weights_uri.startswith(bad):
            raise ROSConfigError(
                f"{adapter_name} adapter requires a bare rSkill reference, got {weights_uri!r}; "
                "package the policy as an rSkill (rskills/<name>/rskill.yaml) and "
                "reference it by name or path."
            )
    from openral_rskill.loader import resolve_rskill_to_hf

    return str(resolve_rskill_to_hf(weights_uri))


def resolve_rskill_repo_revision(weights_uri: str, *, adapter_name: str) -> tuple[str, str | None]:
    """Resolve a bare rSkill reference to ``(repo_id_or_path, revision)``.

    Like ``resolve_rskill_repo_id``, but also returns the optional
    ``@<branch-or-sha>`` revision pin so callers can thread it into
    ``from_pretrained`` / ``snapshot_download`` (HF ignores an ``@<sha>`` glued
    onto the repo id — security audit 2026-06, finding H4). Emits a structured
    ``rskill.unpinned_weights`` warning when an ``hf://`` skill is unpinned,
    surfacing the reproducibility/supply-chain risk (CLAUDE.md §1.8) without
    breaking unpinned manifests.

    Args:
        weights_uri: The full ``VLASpec.weights_uri`` value (bare rSkill ref).
        adapter_name: Human-readable adapter name used in the error message.

    Returns:
        ``(repo_id, revision)`` for ``hf://`` weights (``revision`` is ``None``
        when unpinned), or ``(absolute_path, None)`` for ``local://`` weights.

    Raises:
        ROSConfigError: If ``weights_uri`` carries an explicit URI scheme.
    """
    for bad in ("hf://", "local://", "file://", "http://", "https://"):
        if weights_uri.startswith(bad):
            raise ROSConfigError(
                f"{adapter_name} adapter requires a bare rSkill reference, got {weights_uri!r}; "
                "package the policy as an rSkill (rskills/<name>/rskill.yaml) and "
                "reference it by name or path."
            )
    from openral_rskill.loader import resolve_rskill_to_hf_with_revision

    repo_id, revision = resolve_rskill_to_hf_with_revision(weights_uri)
    if revision is None and not repo_id.startswith("/"):
        log = structlog.get_logger("openral_rskill._vla_core")
        log.warning(
            "rskill.unpinned_weights",
            adapter=adapter_name,
            repo=repo_id,
            note="weights_uri is unpinned; pin '@<sha>' for reproducible loads (CLAUDE.md §1.8).",
        )
    return repo_id, revision


def resolve_image_preprocessing(
    manifest: RSkillManifest | None, spec_extra: dict[str, Any]
) -> ImagePreprocessing:
    """Build the ``ImagePreprocessing`` block the adapter should apply.

    Precedence (strict, no auto-derivation):

    1. ``spec_extra`` keys (``flip_180``, ``image_input_template``,
       ``camera_aliases``, ``image_max_crops``, ``resize_width``,
       ``resize_height``) — per-rollout YAML override.
    2. ``manifest.image_preprocessing`` — per-checkpoint contract from
       ``rskill.yaml``.
    3. ``ImagePreprocessing()`` schema defaults (``flip_180=False``,
       ``input_template="observation.images.{cam}"``, empty aliases,
       ``image_max_crops=None``).

    No fallback to ``policy.config.input_features`` or any other
    heuristic; missing per-checkpoint hints surface as the schema default
    so adapters fail loud on first run instead of silently changing
    behaviour when the manifest's free-text ``metadata.notes`` block
    documented a flip the resolver didn't know about.

    Args:
        manifest: The loaded rSkill manifest, or ``None`` when the
            adapter is invoked with a non-rSkill weights_uri (legacy
            tests; this path falls through to defaults + ``spec_extra``).
        spec_extra: ``VLASpec.extra`` dict from the SimEnvironment YAML.

    Returns:
        A fresh ``openral_core.ImagePreprocessing`` instance
        combining the inputs by precedence.

    Raises:
        ROSConfigError: A manifest ``aliases`` key is not a VLA slot declared
            by ``sensors_required[].vla_feature_key`` (alias keys are slots,
            e.g. ``camera1`` — never sensor or scene camera names).
    """
    from openral_core import ImagePreprocessing as _ImagePreprocessing

    manifest_ip = manifest.image_preprocessing if manifest is not None else None
    if manifest is not None and manifest_ip is not None:
        unknown = manifest_ip.unknown_alias_slots(manifest.sensors_required)
        if unknown:
            raise ROSConfigError(
                f"rSkill {manifest.name!r}: image_preprocessing.aliases keys {unknown} are not "
                "VLA slots declared by sensors_required[].vla_feature_key. Alias keys are "
                "slots (the vla_feature_key suffix, e.g. 'camera1'), not sensor or scene "
                "camera names."
            )

    flip_180 = bool(
        spec_extra.get(
            "flip_180",
            spec_extra.get(
                "flip_images_180",
                manifest_ip.flip_180 if manifest_ip is not None else False,
            ),
        )
    )
    flip_vertical = bool(
        spec_extra.get(
            "flip_vertical",
            manifest_ip.flip_vertical if manifest_ip is not None else False,
        )
    )
    input_template = str(
        spec_extra.get(
            "image_input_template",
            manifest_ip.input_template if manifest_ip is not None else "observation.images.{cam}",
        )
    )
    aliases_obj = spec_extra.get("camera_aliases")
    if isinstance(aliases_obj, dict):
        aliases: dict[str, str] = {str(k): str(v) for k, v in aliases_obj.items()}
    elif manifest_ip is not None:
        aliases = dict(manifest_ip.aliases)
    else:
        aliases = {}

    raw_max_crops = spec_extra.get(
        "image_max_crops",
        manifest_ip.image_max_crops if manifest_ip is not None else None,
    )
    image_max_crops = int(raw_max_crops) if raw_max_crops is not None else None
    raw_resize_width = spec_extra.get(
        "resize_width",
        manifest_ip.resize_width if manifest_ip is not None else None,
    )
    raw_resize_height = spec_extra.get(
        "resize_height",
        manifest_ip.resize_height if manifest_ip is not None else None,
    )

    return _ImagePreprocessing(
        flip_180=flip_180,
        flip_vertical=flip_vertical,
        input_template=input_template,
        aliases=aliases,
        norm_tag=manifest_ip.norm_tag if manifest_ip is not None else None,
        image_max_crops=image_max_crops,
        resize_width=int(raw_resize_width) if raw_resize_width is not None else None,
        resize_height=int(raw_resize_height) if raw_resize_height is not None else None,
    )


def resolve_state_dim(manifest: RSkillManifest | None, spec_extra: dict[str, Any]) -> int | None:
    """Return the per-checkpoint proprio state dimension, or ``None``.

    Precedence:

    1. ``spec_extra["state_dim"]`` — YAML override.
    2. ``manifest.state_contract.dim`` — per-checkpoint contract.
    3. ``None`` — adapter falls back to the policy's own preprocessor
       width (no clipping / padding applied).

    No auto-derivation from ``policy.config.input_features`` — keeping
    the resolver heuristic-free is the whole point.
    """
    dim_obj = spec_extra.get("state_dim")
    if isinstance(dim_obj, int) and dim_obj > 0:
        return dim_obj
    if manifest is not None and manifest.state_contract is not None:
        return manifest.state_contract.dim
    return None


def resolve_camera_keys(
    manifest: RSkillManifest | None,
    spec_extra: dict[str, Any],
    *,
    scene_cameras: list[str] | tuple[str, ...] | None = None,
    default: tuple[str, ...] = ("camera1", "camera2"),
) -> tuple[str, ...]:
    """Resolve which scene camera keys the adapter pulls from the observation.

    Precedence:

    1. ``spec_extra["camera_keys"]`` — YAML override (list of strings).
    2. ``scene_cameras`` — the ``scene.cameras`` field from the
       SimEnvironment YAML when present. Auto-uses the scene's actual
       camera names.
    3. ``default`` — adapter-supplied fallback (typically the LIBERO
       ``("camera1", "camera2")`` pair).

    The manifest itself does **not** carry a camera-key list — that's
    a scene-side property, not a checkpoint property. The manifest's
    ``ImagePreprocessing.aliases`` *renames* these keys to the
    checkpoint's input-feature names; resolving the source key happens
    here.
    """
    extra_keys = spec_extra.get("camera_keys")
    if isinstance(extra_keys, (list, tuple)) and extra_keys:
        return tuple(str(k) for k in extra_keys)
    if scene_cameras:
        return tuple(str(k) for k in scene_cameras)
    return default


def manifest_camera_slots(manifest: RSkillManifest | None) -> tuple[str, ...]:
    """The RGB VLA slots an rSkill declares, in ``sensors_required`` order.

    The slot is the ``vla_feature_key`` suffix (``observation.images.camera1``
    -> ``camera1``). Adapters use it as the ``resolve_camera_keys`` default so
    a skill with no scene cameras still pulls the slots it was packaged for.

    Example:
        >>> from openral_core import RSkillManifest
        >>> manifest_camera_slots(RSkillManifest.from_yaml("rskills/xvla-libero/rskill.yaml"))
        ('camera1', 'camera2')
    """
    if manifest is None:
        return ()
    return tuple(
        req.vla_feature_key.rsplit(".", 1)[-1]
        for req in manifest.sensors_required
        if req.modality == "rgb" and req.vla_feature_key
    )


def checkpoint_image_keys(
    image_preprocessing: ImagePreprocessing, camera_keys: tuple[str, ...]
) -> tuple[str, ...]:
    """Checkpoint-side image key for each slot: ``input_template`` over ``aliases``.

    The one rename rule every VLA adapter shares: slot ``camera1`` becomes
    ``input_template.format(cam=aliases.get("camera1", "camera1"))``.

    Example:
        >>> from openral_core import ImagePreprocessing
        >>> ip = ImagePreprocessing(input_template="video.{cam}", aliases={"camera1": "image"})
        >>> checkpoint_image_keys(ip, ("camera1", "camera2"))
        ('video.image', 'video.camera2')

    Raises:
        ROSConfigError: two slots resolve to the same checkpoint key.
    """
    ip = image_preprocessing
    keys = tuple(ip.input_template.format(cam=ip.aliases.get(k, k)) for k in camera_keys)
    if len(set(keys)) != len(keys):
        # Two slots on one key: a dict-built batch would silently drop a camera.
        raise ROSConfigError(
            f"camera slots {list(camera_keys)} resolve to duplicate checkpoint keys "
            f"{list(keys)}; fix image_preprocessing.aliases so each slot is distinct."
        )
    return keys


def resolve_n_action_steps(
    manifest: RSkillManifest | None,
    extra: dict[str, Any],
    *,
    default: int,
    chunk_size: int | None = None,
) -> int:
    """The one chunk-slicing rule: how many actions of a chunk to replay per inference.

    Every policy adapter's chunk-slicing line calls this. Precedence:

    1. ``extra["n_action_steps"]`` — the explicit ``--n-action-steps`` operator override.
    2. ``manifest.n_action_steps`` — the checkpoint's declared cadence.
    3. ``extra["replan_steps"]`` — deprecated alias (logs
       ``vla.deprecated_replan_steps``); move it to ``n_action_steps``.
    4. ``default`` — the adapter's family default.

    The result is bounded to ``chunk_size`` (explicit, else ``manifest.chunk_size``);
    a clamp logs ``vla.n_action_steps_clamped``.

    Raises:
        ValueError: the resolved value is < 1.

    Example:
        >>> resolve_n_action_steps(None, {"n_action_steps": 4}, default=8, chunk_size=16)
        4
    """
    log = structlog.get_logger("openral_rskill._vla_core")
    manifest_steps = manifest.n_action_steps if manifest is not None else None
    if "n_action_steps" in extra:
        n_steps = int(extra["n_action_steps"])
    elif manifest_steps is not None:
        n_steps = manifest_steps
    elif "replan_steps" in extra:
        n_steps = int(extra["replan_steps"])
        log.warning(
            "vla.deprecated_replan_steps",
            replan_steps=n_steps,
            hint="declare n_action_steps in rskill.yaml (or pass --n-action-steps)",
        )
    else:
        n_steps = int(default)
    if n_steps < 1:
        raise ValueError(f"n_action_steps must be >= 1, got {n_steps}")
    bound = chunk_size if chunk_size is not None else (manifest.chunk_size if manifest else None)
    if bound is not None and n_steps > bound:
        log.info("vla.n_action_steps_clamped", requested=n_steps, chunk_size=bound)
        n_steps = bound
    return n_steps


def apply_chunk_replay(
    policy: Any,
    spec_extra: dict[str, Any],
    *,
    manifest: RSkillManifest | None = None,
    default_n_action_steps: int | None = None,
) -> int:
    """Override ``policy.config.n_action_steps`` for chunk replay.

    Lerobot policies emit ``chunk_size`` actions per heavy forward but the
    shipped checkpoints typically set ``n_action_steps=1``, throwing the
    rest of the chunk away and paying a full forward every env step.
    Adapters call this helper with the **paper-faithful default** for
    their VLA family so ``openral benchmark run`` reproduces published numbers
    without per-suite extras. ``vla.extra.n_action_steps`` always wins.

    Per-family paper defaults (passed in by each adapter):

    - SmolVLA / π0.5: ``chunk_size`` (full chunk, synchronous mode the
      SmolVLA paper documents as ``inference_mode: synchronous``).
    - ACT: ``1`` (per-step re-inference; paper uses temporal ensembling,
      see ``temporal_ensemble_coeff`` plumbing in the ACT adapter).
    - Diffusion Policy: not via this helper (the adapter pins
      ``n_action_steps=8`` directly from the checkpoint config).

    Args:
        policy: A lerobot-style policy with a ``config`` attribute that
            exposes ``chunk_size`` and ``n_action_steps``.
        spec_extra: ``VLASpec.extra`` dict; ``n_action_steps`` overrides
            the default.
        manifest: Loaded rSkill manifest, or ``None`` when no manifest is
            available. When set and its ``n_action_steps`` field is
            populated, that value is preferred over
            ``default_n_action_steps`` -- paper-faithful per-checkpoint
            default from ``rskill.yaml``.
        default_n_action_steps: Adapter-supplied fallback when neither
            ``spec_extra`` nor the manifest carries ``n_action_steps``.
            ``None`` (the historical default) means "use ``chunk_size``"
            -- paper-faithful for SmolVLA / π0.5; pass ``1`` from the
            ACT adapter.

    Returns:
        The applied ``n_action_steps`` value (clamped to ``[1, chunk_size]``).
    """
    chunk_size = int(getattr(policy.config, "chunk_size", 1) or 1)
    n_action_steps = resolve_n_action_steps(
        manifest,
        spec_extra,
        default=default_n_action_steps if default_n_action_steps is not None else chunk_size,
        chunk_size=chunk_size,
    )
    policy.config.n_action_steps = n_action_steps
    return n_action_steps


_CUDAGRAPH_COMPILE_MODES = frozenset({"reduce-overhead", "max-autotune"})
"""``torch.compile`` modes that may capture CUDA graphs.

CUDA-graph replay reuses static output buffers, so any tensor a caller
holds across two invocations of the compiled callable (lerobot's internal
action queue holds *views* of the chunk tensor; ``ChunkedExecutor``
pre-fetches chunk N+1 while up to ``prefetch_at`` actions of chunk N are
still queued) is silently overwritten by the next replay. Outputs under
these modes must be cloned before they escape the compiled boundary.
"""


def _has_bnb_quantized_modules(policy: Any) -> bool:
    """Return True when any submodule of *policy* comes from ``bitsandbytes``.

    Detects nf4 / LLM.int8 quantized policies (``bnb.nn.Linear4bit`` /
    ``bnb.nn.Linear8bitLt`` rewrites from ``openral_sim._quantization``) via
    the class' module path, so this never imports bitsandbytes itself.
    Non-``nn.Module`` policies (no ``modules()``) report False.
    """
    modules = getattr(policy, "modules", None)
    if not callable(modules):
        return False
    return any(type(m).__module__.startswith("bitsandbytes") for m in policy.modules())


def _clone_chunk_output(out: Any, torch: Any) -> Any:
    """Clone every tensor in a chunk forward's output (tensor / tuple / list / dict).

    Detaches the result from CUDA-graph static buffers so downstream
    holders (lerobot's action queue, ``ChunkedExecutor._bg_result``) own
    their storage. Non-tensor leaves pass through unchanged.
    """
    if isinstance(out, torch.Tensor):
        return out.clone()
    if isinstance(out, tuple):
        return tuple(_clone_chunk_output(o, torch) for o in out)
    if isinstance(out, list):
        return [_clone_chunk_output(o, torch) for o in out]
    if isinstance(out, dict):
        return {k: _clone_chunk_output(v, torch) for k, v in out.items()}
    return out


def maybe_compile_chunk_forward(
    policy: Any,
    spec_extra: dict[str, Any],
    device: str,
    torch: Any,
    *,
    method_name: str = "_get_action_chunk",
) -> bool:
    """Best-effort ``torch.compile`` of the policy's heavy chunk forward.

    Wraps the compiled callable so a backend failure (Triton missing CC,
    OOM at first forward, CUDA-graph recapture errors with
    ``reduce-overhead``) latches into eager mode for the rest of the
    rollout instead of crashing the episode. Skipped on CPU because the
    Inductor backend gives ~nothing without a GPU. Opt-in via
    ``spec_extra['compile'] = True``; mode via ``spec_extra['compile_mode']``
    (``default``, ``reduce-overhead``, ``max-autotune``).

    Two safety gates:

    * **bitsandbytes-quantized policies are never compiled.** Mixed
      nf4/bf16 graphs trip ``"mat1 and mat2 must have the same dtype"``
      at forward time (the documented reason the pi05 adapter forces
      ``compile_model = False``), and bnb custom ops graph-break away
      most of the benefit. Logs ``vla_compile_skipped_bnb_quantized``
      and returns False.
    * **CUDA-graph modes clone their output.** Under ``reduce-overhead``
      / ``max-autotune`` the compiled callable may return views of a
      static replay buffer; the wrapper routes every output through
      ``_clone_chunk_output`` so queued action views are never
      overwritten by the next chunk's replay (the pre-fetch pattern in
      ``ChunkedExecutor`` holds chunk-N views while chunk N+1 runs).

    Args:
        policy: Policy whose ``method_name`` attribute is the heavy
            chunk forward to compile.
        spec_extra: ``VLASpec.extra`` dict; reads ``compile`` /
            ``compile_mode``.
        device: Resolved device string (``cpu`` / ``cuda:0`` / ``mps``).
        torch: The imported ``torch`` module (passed in to keep this file
            import-light).
        method_name: Name of the policy attribute to wrap; defaults to
            lerobot's ``_get_action_chunk``.

    Returns:
        True if a compiled wrapper was installed (or queued lazily),
        False if compile was skipped or setup failed.

    Raises:
        ROSConfigError: ``compile`` is present but not a bool (a YAML
            ``"false"`` string would otherwise be truthy).
    """
    flag = spec_extra.get("compile", False)
    if not isinstance(flag, bool):
        raise ROSConfigError(f"policy_extras.compile must be a YAML bool, got {flag!r}")
    if not flag:
        return False
    if not device.startswith("cuda"):
        return False
    target = getattr(policy, method_name, None)
    if not callable(target):
        return False

    compile_mode = str(spec_extra.get("compile_mode", "default"))
    log = structlog.get_logger("openral_rskill._vla_core")
    if _has_bnb_quantized_modules(policy):
        log.warning(
            "vla_compile_skipped_bnb_quantized",
            mode=compile_mode,
            method=method_name,
        )
        return False
    try:
        compiled = torch.compile(target, mode=compile_mode)
    except Exception as exc:
        log.warning(
            "vla_compile_setup_failed",
            error=str(exc),
            mode=compile_mode,
            method=method_name,
        )
        return False

    fell_back = [False]
    clone_output = compile_mode in _CUDAGRAPH_COMPILE_MODES

    def _safe_compiled(*args: Any, **kwargs: Any) -> Any:
        if fell_back[0]:
            out = target(*args, **kwargs)
        else:
            try:
                out = compiled(*args, **kwargs)
            except Exception as exc:
                fell_back[0] = True
                log.warning(
                    "vla_compile_runtime_fallback",
                    error=str(exc),
                    mode=compile_mode,
                    method=method_name,
                )
                out = target(*args, **kwargs)
        # Clone on the eager-fallback branch too: the cudagraph-mode
        # guarantee — outputs never alias policy-internal storage —
        # must hold regardless of which branch produced them.
        return _clone_chunk_output(out, torch) if clone_output else out

    setattr(policy, method_name, _safe_compiled)
    return True


class CudaGraphChunkForward:
    """Replay a chunk forward as one captured CUDA graph (``policy_extras.cuda_graph``).

    An eager π0.5 forward is ~67k small kernel launches. In an idle process
    they cost ~0.95 s of Python/ATen dispatch on top of ~1.0 s of GPU work
    (Jetson AGX Orin, restock π0.5, 2026-09-23); inside the deploy runtime,
    where every launch competes for the GIL with ROS callbacks, the same
    forward took 7.2-7.5 s and tripped the 5 s deadman between chunks. A
    replay is one launch, so both the dispatch and the GIL exposure collapse.

    The first plain call captures: the batch is copied into static input
    buffers, the forward runs ``warmup_runs`` times on a side stream (as
    ``torch.cuda.graphs`` requires), then once under capture. Each later call
    copies its tensors into those buffers, replays, and returns a clone of the
    static output (``_clone_chunk_output``), so a held chunk is never
    overwritten by the next replay. Noise drawn from the default CUDA generator
    is fresh on every replay: PyTorch registers that generator with the graph.

    Eager instead, always explicitly:

    * a call with keyword arguments (RTC's ``inference_delay`` /
      ``prev_chunk_left_over`` change the computation) runs the forward
      eagerly for that call only;
    * a batch whose tensor keys, shapes, dtypes or devices differ from the
      captured one latches eager for the rest of the process and logs
      ``vla.cuda_graph_disabled`` once with the reason.

    A failed capture raises ``ROSRuntimeError`` instead of falling back, and
    the error is latched: every later call (keyword calls included) raises it
    again rather than running eager. An aborted capture leaves the default
    CUDA generator in capture state, so an eager forward fails too ("Offset
    increment outside graph capture") or, worse, runs on a half-captured
    process. Capture runs on the first chunk, i.e. at the runner's preload
    warm-up; that warm-up is best-effort and logs the error, and the latch
    makes the skill's first real chunk fail loudly. Remedy: drop the flag.

    Args:
        forward: ``batch -> chunk`` under the caller's own ``no_grad`` /
            autocast. Autocast must not cache casts across calls
            (``cache_enabled=False``): a cached cast is an allocation the
            graph would replay against freed memory.
        torch: The imported ``torch`` module.
        name: Label for the log events (the adapter name).
        capture_ctx: Context entered around warm-up and capture only, for
            making a forward's host-to-device uploads capturable (see the
            π0.5 adapter's pinned-upload shim). ``None``: no context.
        warmup_runs: Side-stream forwards before capture.
        device: CUDA device the forward runs on (the adapter's device);
            capture, warm-up and replay run under ``torch.cuda.device(device)``
            so the graph binds there, not to whatever device is current.
            ``None``: the current device.

    Example:
        >>> import torch  # doctest: +SKIP
        >>> fwd = CudaGraphChunkForward(model, torch=torch, name="pi05")  # doctest: +SKIP
        >>> chunk = fwd(batch)  # first call captures, later calls replay  # doctest: +SKIP
    """

    def __init__(
        self,
        forward: Callable[[dict[str, Any]], Any],
        *,
        torch: Any,
        name: str,
        capture_ctx: Callable[[], contextlib.AbstractContextManager[Any]] | None = None,
        warmup_runs: int = 2,
        device: Any = None,
    ) -> None:
        self._forward = forward
        self._torch = torch
        self._name = name
        self._capture_ctx = capture_ctx or contextlib.nullcontext
        self._warmup_runs = warmup_runs
        self._graph: Any = None
        self._static_in: dict[str, Any] = {}
        self._layout: dict[str, tuple[tuple[int, ...], Any, Any]] = {}
        self._static_out: Any = None
        self._disabled: str | None = None
        self._capture_error: ROSRuntimeError | None = None
        self._device = device
        self._lock = threading.Lock()
        self._log = structlog.get_logger("openral_rskill._vla_core")

    @property
    def captured(self) -> bool:
        """True once a graph is captured and replay is live."""
        return self._graph is not None and self._disabled is None

    @property
    def disabled_reason(self) -> str | None:
        """Why replay latched off (``None`` while it is live or not yet tried)."""
        return self._disabled

    def __call__(self, batch: dict[str, Any], **kwargs: Any) -> Any:
        """Replay for ``batch``; eager for a keyword call or once latched off.

        Raises:
            ROSRuntimeError: The capture failed (on this call or an earlier one).
        """
        self._raise_if_capture_failed()
        if kwargs or self._disabled is not None:
            return self._forward(batch, **kwargs)
        with self._lock, self._torch.cuda.device(self._device):
            # Re-check under the lock: a caller that waited here behind the first
            # capture must not capture again after it failed or latched eager.
            self._raise_if_capture_failed()
            if self._disabled is not None:
                return self._forward(batch)
            if self._graph is None:
                self._capture(batch)
            mismatch = self._load(batch)
            if mismatch is not None:
                self._disable("input_layout_changed", detail=mismatch)
                return self._forward(batch)
            self._graph.replay()
            return _clone_chunk_output(self._static_out, self._torch)

    def _raise_if_capture_failed(self) -> None:
        if self._capture_error is not None:
            raise ROSRuntimeError(*self._capture_error.args) from self._capture_error

    def _disable(self, reason: str, **fields: Any) -> None:
        self._disabled = reason
        self._graph = None
        self._static_in = {}
        self._static_out = None
        self._log.warning("vla.cuda_graph_disabled", name=self._name, reason=reason, **fields)

    def _capture(self, batch: dict[str, Any]) -> None:
        torch = self._torch
        self._static_in = {
            k: v.clone() if isinstance(v, torch.Tensor) else v for k, v in batch.items()
        }
        self._layout = {
            k: (tuple(v.shape), v.dtype, v.device)
            for k, v in self._static_in.items()
            if isinstance(v, torch.Tensor)
        }
        t0 = perf_counter_ns()
        try:
            with self._capture_ctx():
                side = torch.cuda.Stream()
                side.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(side):
                    for _ in range(self._warmup_runs):
                        self._forward(self._static_in)
                torch.cuda.current_stream().wait_stream(side)
                graph = torch.cuda.CUDAGraph()
                # thread_local: other threads of the runtime may touch CUDA while
                # this one captures; only this thread's calls are checked.
                with torch.cuda.graph(graph, capture_error_mode="thread_local"):
                    self._static_out = self._forward(self._static_in)
            torch.cuda.synchronize()
        except Exception as exc:
            self._disable("capture_failed", error=f"{type(exc).__name__}: {exc}"[:300])
            self._capture_error = ROSRuntimeError(
                f"{self._name}: CUDA-graph capture failed ({type(exc).__name__}: {exc}); the "
                "process's CUDA generator is no longer usable for eager inference either. "
                "Remove policy_extras.cuda_graph and restart."
            )
            raise self._capture_error from exc
        self._graph = graph
        self._log.info(
            "vla.cuda_graph_captured",
            name=self._name,
            seconds=round((perf_counter_ns() - t0) / 1e9, 3),
            inputs=sorted(self._layout),
        )

    def _load(self, batch: dict[str, Any]) -> str | None:
        """Copy ``batch`` into the static inputs; the first layout mismatch, or None."""
        torch = self._torch
        keys = {k for k, v in batch.items() if isinstance(v, torch.Tensor)}
        if keys != set(self._layout):
            return f"tensor keys {sorted(keys ^ set(self._layout))}"
        for k in keys:
            v = batch[k]
            if (tuple(v.shape), v.dtype, v.device) != self._layout[k]:
                return f"{k}: {tuple(v.shape)} {v.dtype} {v.device} != {self._layout[k]}"
        for k in keys:
            self._static_in[k].copy_(batch[k], non_blocking=True)
        return None


def run_inference(
    policy: Any,
    batch: dict[str, Any],
    *,
    chunk_index: int | None = None,
    kind: InferenceKind = "single",
    chunk_size: int | None = None,
    engine: str | None = None,
    call: Callable[..., Any] | None = None,
    call_kwargs: dict[str, Any] | None = None,
    synchronize: bool = False,
) -> Any:
    """Call ``policy.select_action(batch)`` inside an OTel span and ``no_grad``.

    This is the single seam where every VLA inference call is instrumented;
    every adapter on both the eval and skill paths must go through here so
    ``inference.kind`` / ``inference.chunk_index`` / ``inference.chunk_size``
    / ``inference.engine`` / ``inference.device`` spans show up uniformly
    in traces.

    Args:
        policy: A lerobot-style policy with a ``select_action(batch)``
            method that returns a torch tensor.
        batch: Pre-processed observation dict already on the inference device.
        chunk_index: Sequence number of the chunk being computed (skill
            path with chunked execution); ``None`` for single-step eval.
        kind: ``"foreground"`` / ``"prefetch"`` for chunked execution,
            ``"single"`` for per-step eval adapters.
        chunk_size: Chunk length recorded as a span attribute when known.
        engine: Inference engine label (``"torch"`` / ``"trt"`` /
            ``"onnx"`` / ``"jit"`` / …). Defaults to ``"torch"`` since
            every shipped adapter dispatches through PyTorch today; TRT
            and ONNX adapters pass their own value.
        call: Custom inference callable invoked as ``call(batch)`` INSTEAD of
            ``policy.select_action(batch)``. The seam stays the single
            instrumented entry point for chunk producers with autocast,
            decoding, or non-lerobot APIs. ``policy`` may be ``None`` in this
            mode.
        call_kwargs: Extra keyword arguments splatted into ``call`` — the RTC
            executor threads ``inference_delay`` / ``prev_chunk_left_over``
            through here. ``None`` (the default) calls ``call(batch)`` exactly
            as before, so non-RTC producers keep their 1-arg signature. When
            ``inference_delay`` is present it is recorded on the span as
            ``inference.rtc_delay``.
        synchronize: Wait for CUDA completion before returning. Background
            chunk prefetch enables this so its ready event means the tensor is
            actually usable, not merely queued on a CUDA stream — otherwise the
            foreground can be handed a chunk whose kernels have not landed. It
            also keeps the measured span duration honest: without it the timer
            stops at kernel-launch, not at compute.

    Returns:
        The raw tensor returned by the invoked callable / policy method.
    """
    import torch

    # ``policy.device`` is the lerobot convention; fall back to None so the
    # span helper omits the attribute on adapters that don't track it.
    device = getattr(policy, "device", None)
    extras: dict[str, Any] = {"engine": resolve_inference_engine(policy, engine)}
    if chunk_size is not None:
        extras["chunk_size"] = chunk_size
    if device is not None:
        extras["device"] = str(device)
    if call_kwargs and "inference_delay" in call_kwargs:
        extras["rtc_delay"] = int(call_kwargs["inference_delay"] or 0)
    with (
        inference_span(chunk_index=chunk_index, kind=kind, **extras) as span,
        # NOT ``torch.inference_mode()``: lerobot's RTC guidance calls
        # ``autograd.grad`` inside ``RTCProcessor.denoise_step``, which raises on
        # inference-mode tensors. ``no_grad`` still suppresses graph building for
        # every non-RTC adapter. Pinned by
        # tests/sim/test_smolvla_rtc.py::test_inference_mode_would_break_the_guidance.
        torch.no_grad(),
    ):
        started_ns = perf_counter_ns()
        try:
            if call is not None:
                result = call(batch, **call_kwargs) if call_kwargs else call(batch)
            else:
                result = policy.select_action(batch)
            if synchronize and bool(getattr(result, "is_cuda", False)):
                torch.cuda.synchronize(getattr(result, "device", None))
            return result
        finally:
            elapsed_ms = (perf_counter_ns() - started_ns) / 1_000_000.0
            span.set_attribute(semconv.INFERENCE_DURATION_MS, elapsed_ms)


def resolve_inference_engine(owner: Any, declared: str | None = None) -> str:
    """Return the active inference backend, preferring runtime attachments.

    Optional policy plugins replace callables after the manifest is loaded, so
    the manifest runtime may no longer describe the code actually executing.
    Plugins can expose ``_openral_inference_engine`` explicitly; the released
    OpenRAL Pro TRT plugin predates that marker, so its entry-point module is
    also recognized.
    """
    candidates = [owner]
    adapter = getattr(owner, "_adapter", None)
    if adapter is not None:
        candidates.append(adapter)
    for candidate in tuple(candidates):
        policy = getattr(candidate, "_policy", None)
        if policy is not None:
            candidates.append(policy)
    for candidate in tuple(candidates):
        model = getattr(candidate, "model", None)
        if model is not None:
            candidates.extend((model, getattr(model, "sample_actions", None)))

    for candidate in candidates:
        if candidate is None:
            continue
        marker = getattr(candidate, "_openral_inference_engine", None)
        if isinstance(marker, str) and marker:
            return _normalize_inference_engine(marker)
        module = str(getattr(candidate, "__module__", type(candidate).__module__))
        if module == "openral_pro_trt" or module.startswith("openral_pro_trt."):
            return "trt"

    return _normalize_inference_engine(declared or "torch")


def _normalize_inference_engine(engine: str) -> str:
    """Normalize manifest/runtime backend names to telemetry labels."""
    return {"pytorch": "torch", "tensorrt": "trt"}.get(engine.lower(), engine.lower())


_RTC_ADAPTERS = frozenset({"smolvla", "pi05"})
"""Adapters whose lerobot policies are flow-matching and carry ``rtc_config``.

molmoact2/pi0_fast also support RTC upstream but are out of Phase A scope —
extend this set (and the adapter's chunk_fn kwargs pass-through) to add one.
"""

_RTC_KEYS = frozenset(
    {"enabled", "execution_horizon", "max_guidance_weight", "prefix_attention_schedule", "debug"}
)


def _parse_rtc_config(
    spec_extra: dict[str, Any], *, adapter_name: str, default_horizon: int = 10
) -> Any:
    """Parse ``policy_extras.rtc`` into a lerobot ``RTCConfig`` (or ``None``).

    Args:
        spec_extra: The ``VLASpec.extra`` dict (manifest ``policy_extras``).
        adapter_name: Adapter label; RTC is refused outside ``_RTC_ADAPTERS``.
        default_horizon: ``execution_horizon`` when the block omits it.
            ``build_chunk_executor`` passes the prefetch lead, so the guidance
            covers the whole overlap; validation-only callers keep 10.

    Returns:
        A ``lerobot.policies.rtc.RTCConfig``, or ``None`` when no ``rtc`` block.

    Raises:
        ROSConfigError: Non-mapping block, unknown key, unknown schedule,
            non-boolean ``enabled``/``debug``, non-numeric or non-positive
            ``max_guidance_weight``, non-positive ``execution_horizon``, or a
            non-flow-matching adapter.
    """
    raw = spec_extra.get("rtc")
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise ROSConfigError(f"{adapter_name}: policy_extras.rtc must be a mapping")
    if adapter_name not in _RTC_ADAPTERS:
        raise ROSConfigError(
            f"{adapter_name}: RTC needs a flow-matching policy; supported adapters: "
            f"{sorted(_RTC_ADAPTERS)}"
        )
    unknown = set(raw) - _RTC_KEYS
    if unknown:
        raise ROSConfigError(f"{adapter_name}: unknown policy_extras.rtc keys {sorted(unknown)}")

    from lerobot.configs import RTCAttentionSchedule  # deferred: lerobot is a heavy optional dep
    from lerobot.policies.rtc import RTCConfig  # deferred: lerobot is a heavy optional dep

    schedule_raw = raw.get("prefix_attention_schedule", "exp")
    try:
        schedule = RTCAttentionSchedule[str(schedule_raw).upper()]
    except KeyError as exc:
        raise ROSConfigError(
            f"{adapter_name}: unknown rtc.prefix_attention_schedule {schedule_raw!r} "
            f"(expected one of {[s.name.lower() for s in RTCAttentionSchedule]})"
        ) from exc
    horizon_raw = raw.get("execution_horizon", default_horizon)
    if isinstance(horizon_raw, bool) or not isinstance(horizon_raw, int) or horizon_raw < 1:
        raise ROSConfigError(f"{adapter_name}: rtc.execution_horizon must be a positive integer")
    # Flags are checked, never coerced: `bool("false")` is True, so a quoted
    # YAML boolean would silently arm RTC (or its debug tensors) on a manifest
    # whose author meant the opposite.
    for flag in ("enabled", "debug"):
        if flag in raw and not isinstance(raw[flag], bool):
            raise ROSConfigError(f"{adapter_name}: rtc.{flag} must be a boolean")
    weight_raw = raw.get("max_guidance_weight", 10.0)
    if isinstance(weight_raw, bool) or not isinstance(weight_raw, (int, float)):
        raise ROSConfigError(f"{adapter_name}: rtc.max_guidance_weight must be a number")
    try:
        return RTCConfig(
            enabled=bool(raw.get("enabled", True)),
            execution_horizon=horizon_raw,
            max_guidance_weight=float(weight_raw),
            prefix_attention_schedule=schedule,
            debug=bool(raw.get("debug", False)),
        )
    except ValueError as exc:  # RTCConfig.__post_init__ validation
        raise ROSConfigError(f"{adapter_name}: invalid policy_extras.rtc: {exc}") from exc


def rtc_enabled_in_extra(spec_extra: dict[str, Any], *, adapter_name: str) -> bool:
    """Whether ``policy_extras`` carries an *enabled* ``rtc`` block.

    For adapter factories that must decide something before the executor exists —
    smolvla skips ``maybe_compile_chunk_forward`` on this, since RTC and
    ``torch.compile`` rewrite the same flow-matching forward. Keyed on the parsed
    ``enabled`` flag rather than the block's presence, so ``rtc: {enabled: false}``
    still gets compiled.

    Args:
        spec_extra: The ``VLASpec.extra`` dict (manifest ``policy_extras``).
        adapter_name: Adapter label, for the error messages.

    Returns:
        True only for a present, well-formed, enabled ``rtc`` block.

    Raises:
        ROSConfigError: The ``rtc`` block is malformed — a bad manifest fails here
            rather than surviving to the later parse in
            ``build_chunk_executor``; the error is identical either way.
    """
    cfg = _parse_rtc_config(spec_extra, adapter_name=adapter_name)
    return cfg is not None and bool(cfg.enabled)


_CHUNK_BOUNDARY_BLEND_KEYS = frozenset({"steps", "dims"})


def _parse_chunk_boundary_blend(
    spec_extra: dict[str, Any], *, adapter_name: str
) -> tuple[int, tuple[int, ...] | None]:
    """Parse the YAML shape of ``policy_extras.chunk_boundary_blend`` into ``(steps, dims)``.

    The block is ``{steps: K, dims: [i, ...]}``: ``steps`` (required, ``>= 1`` — omit
    the block to disable blending) is how many rows of each new chunk carry the fading
    offset from the last served action; ``dims`` (required) names the action indices
    that are blended — list the arm joints and leave out a gripper or any delta-action
    dim. There is no all-dims default in a manifest: fading a binarized gripper or a
    delta-action channel would serve commands the policy never emitted. Only the shape
    is checked here; the rules (``steps`` below the chunk size and the rows a
    pre-fetched chunk keeps, distinct non-negative ``dims``, not with RTC) live in
    ``openral_rskill.executor._check_boundary_blend``, which ``build_chunk_executor``
    applies with this block's key in the messages.

    Args:
        spec_extra: The ``VLASpec.extra`` dict.
        adapter_name: Adapter label for error messages.

    Returns:
        ``(0, None)`` without a block, else ``(steps, dims)`` with ``dims`` a tuple.

    Raises:
        ROSConfigError: The block is not a mapping, has unknown keys, a ``steps``
            that is not an integer ``>= 1``, or ``dims`` missing or not a list.
    """
    raw = spec_extra.get("chunk_boundary_blend")
    if raw is None:
        return 0, None
    key = f"{adapter_name}: policy_extras.chunk_boundary_blend"
    if not isinstance(raw, dict):
        raise ROSConfigError(f"{key} must be a mapping {{steps: int, dims: [int, ...]}}")
    unknown = set(raw) - _CHUNK_BOUNDARY_BLEND_KEYS
    if unknown:
        raise ROSConfigError(f"{key}: unknown keys {sorted(unknown)}")
    steps = raw.get("steps")
    if isinstance(steps, bool) or not isinstance(steps, int) or steps < 1:
        raise ROSConfigError(
            f"{key}.steps must be an integer >= 1 (omit the block to disable blending); "
            f"got {steps!r}"
        )
    dims_raw = raw.get("dims")
    if not isinstance(dims_raw, list):
        raise ROSConfigError(
            f"{key}.dims must list the action indices to blend (the arm joints; leave out "
            f"a gripper or delta-action dim); got {dims_raw!r}"
        )
    return steps, tuple(dims_raw)


def build_chunk_executor(
    spec_extra: dict[str, Any],
    *,
    policy: Any = None,
    chunk_fn: Callable[[Any], Any] | None = None,
    chunk_size: int | None = None,
    adapter_name: str = "policy",
    postprocess_action: Callable[[Any], Any] | None = None,
    rtc_prefix_fn: Callable[[Any], Any] | None = None,
) -> ChunkedExecutor | None:
    """Build + start a ``ChunkedExecutor`` for a chunked adapter.

    Pop ticks come from the executor-owned buffer, so no observation batch is
    built and no policy call runs. ``chunk_prefetch`` enables background
    inference; ``chunk_prefetch_at`` tunes its lead in actions (default 20).

    NOT for policies whose ``select_action`` consumes the observation on
    every call (Diffusion Policy keeps ``n_obs_steps`` of observation
    history) — those cannot use a chunk buffer at all and must keep the
    plain per-tick path.

    A ``policy_extras.rtc`` block (see ``_parse_rtc_config``) additionally
    installs the policy's lerobot ``RTCProcessor`` — ``config.rtc_config`` is
    set and ``init_rtc_processor()`` called *before* the executor is built —
    and hands the same ``RTCConfig`` to the executor so it serves actions from
    an ``ActionQueue``. RTC needs a real overlap between chunks, so it refuses
    single-step policies and ``chunk_prefetch: false``. A block without
    ``execution_horizon`` guides across the whole overlap: the horizon defaults
    to the (clamped) ``chunk_prefetch_at`` lead, the leftover a prefetch sees.

    A ``policy_extras.chunk_boundary_blend`` block (see
    ``_parse_chunk_boundary_blend``) stitches non-RTC chunks: the executor fades
    each new chunk's offset from the last served action over its first ``steps``
    rows, on ``dims`` (required), so row 0 no longer jumps (openral/openral#378).
    ``steps`` must be below the chunk size and, with ``chunk_prefetch``, below the
    ``chunk_size - chunk_prefetch_at - 1`` rows a merged chunk keeps; the block is
    refused together with an enabled ``rtc`` block and on single-step policies.

    Args:
        spec_extra: The ``VLASpec.extra`` dict.
        policy: lerobot-style policy (default chunk producer + reset target).
        chunk_fn: Custom chunk producer for adapters whose forward is not a
            bare ``predict_action_chunk`` — see ``ChunkedExecutor``.
        chunk_size: Actions consumed per inference; defaults to
            ``policy.config.n_action_steps``.
        adapter_name: Label for the enable log line.
        postprocess_action: Per-action postprocessor handed to the executor,
            which runs it on each chunk in the producing thread (see
            ``ChunkedExecutor``). Adapters that pass it get finished actions
            from ``select_action`` and must not postprocess again.
        rtc_prefix_fn: RTC prefix re-anchoring hook for relative-action
            policies (``relative_rtc_prefix_fn``), handed to the executor.
            Required with RTC when ``policy.config.use_relative_actions``.

    Returns:
        A started executor. Returns ``None`` for single-step lerobot policies;
        custom producers still get a synchronous one-action buffer so their
        output contract is checked.

    Raises:
        ROSConfigError: Non-positive chunk size, malformed ``chunk_prefetch`` /
            ``chunk_prefetch_at``, an invalid ``rtc`` block, or an ``rtc`` block
            enabled on a policy that cannot run it (chunk size 1, no
            pre-fetch, no ``init_rtc_processor``, bitsandbytes-quantized), or a
            malformed ``chunk_boundary_blend`` block, a ``steps`` that would not
            finish inside the entering chunk, or one combined with RTC or a
            single-step policy; RTC on a ``use_relative_actions`` policy
            without ``rtc_prefix_fn``.
    """
    # deferred: avoids import cycle
    from openral_rskill.executor import (
        ChunkedExecutor,
        _check_boundary_blend,
        _check_rtc_relative,
    )

    n = int(
        chunk_size
        if chunk_size is not None
        else getattr(getattr(policy, "config", None), "n_action_steps", 1) or 1
    )
    if n < 1:
        raise ROSConfigError(f"{adapter_name}: chunk size must be positive, got {n}")
    prefetch = spec_extra.get("chunk_prefetch", False)
    if not isinstance(prefetch, bool):
        raise ROSConfigError(f"{adapter_name}: policy_extras.chunk_prefetch must be a boolean")
    prefetch_at = 0
    if prefetch and n > 1:
        raw_prefetch_at = spec_extra.get("chunk_prefetch_at", 20)
        if isinstance(raw_prefetch_at, bool) or not isinstance(raw_prefetch_at, int):
            raise ROSConfigError(
                f"{adapter_name}: policy_extras.chunk_prefetch_at must be an integer"
            )
        if raw_prefetch_at < 1:
            raise ROSConfigError(
                f"{adapter_name}: policy_extras.chunk_prefetch_at must be positive"
            )
        prefetch_at = min(raw_prefetch_at, n - 1)
    # No explicit horizon: guide across the whole overlap. The prefetched chunk's
    # leftover is prefetch_at rows; a shorter horizon wastes it (#397).
    rtc_cfg = _parse_rtc_config(
        spec_extra, adapter_name=adapter_name, default_horizon=prefetch_at or 10
    )
    rtc_on = rtc_cfg is not None and bool(rtc_cfg.enabled)
    blend_steps, blend_dims = _parse_chunk_boundary_blend(spec_extra, adapter_name=adapter_name)
    blend_key = f"{adapter_name}: policy_extras.chunk_boundary_blend"

    def check_blend(prefetch_at: int) -> None:
        # Same rules, same order as ChunkedExecutor applies them — refused here first so
        # an RTC policy is never mutated (init_rtc_processor) for a config that fails.
        _check_boundary_blend(
            blend_steps,
            blend_dims,
            chunk_size=n,
            prefetch_at=prefetch_at,
            rtc_enabled=rtc_on,
            steps_name=f"{blend_key}.steps",
            dims_name=f"{blend_key}.dims",
        )

    if n == 1:
        # Never let an enabled rtc block fall through the single-step return below:
        # RTC blends a *previous chunk's* tail, which one-action inference never has.
        if rtc_on:
            raise ROSConfigError(
                f"{adapter_name}: policy_extras.rtc requires chunked execution, but this "
                "policy emits a single action per inference (chunk size 1)"
            )
        check_blend(0)  # any block is refused: one-action chunks have no row K
        if chunk_fn is None:
            return None
    check_blend(prefetch_at)
    if rtc_on:
        # Before init_rtc_processor below, so a refused config never mutates the policy.
        _check_rtc_relative(
            policy,
            rtc_enabled=True,
            rtc_prefix_fn=rtc_prefix_fn,
            has_postprocess=postprocess_action is not None,
            name=adapter_name,
        )
        if prefetch_at < 1:
            raise ROSConfigError(
                f"{adapter_name}: policy_extras.rtc requires chunk_prefetch: true — RTC "
                "blends the prefetched chunk with the executing one"
            )
        if policy is None or not hasattr(policy, "init_rtc_processor"):
            raise ROSConfigError(
                f"{adapter_name}: this policy does not expose init_rtc_processor; "
                "RTC needs a lerobot flow-matching policy"
            )
        if _has_bnb_quantized_modules(policy):
            raise ROSConfigError(
                f"{adapter_name}: RTC guidance backpropagates through the denoiser each "
                "step; bitsandbytes-quantized weights (nf4/int8) are not supported"
            )
        policy.config.rtc_config = rtc_cfg
        policy.init_rtc_processor()
    executor = ChunkedExecutor(
        policy,
        chunk_fn=chunk_fn,
        chunk_size=n,
        prefetch_at=prefetch_at,
        rtc_config=rtc_cfg,
        postprocess_action=postprocess_action,
        boundary_blend_steps=blend_steps,
        blend_dims=blend_dims,
        rtc_prefix_fn=rtc_prefix_fn,
    )
    executor.start()
    log = structlog.get_logger("openral_rskill._vla_core")
    log.info(
        "vla.chunk_executor_enabled",
        adapter=adapter_name,
        n_action_steps=n,
        prefetch=prefetch,
        prefetch_at=prefetch_at,
        rtc=rtc_on,
        boundary_blend_steps=blend_steps,
    )
    return executor


def relative_rtc_prefix_fn(preprocessor: Any, *, device: str) -> Callable[[Any], Any] | None:
    """Build the RTC prefix re-anchoring hook for a relative-action policy, if it is one.

    A relative-action checkpoint (``relative_actions_processor`` in its
    preprocessor) is trained on deltas from the observation's state, so the
    previous chunk's unexecuted rows must be re-expressed against the state of
    the observation the *next* chunk is built from before they guide it. The hook
    mirrors lerobot 0.6.0's RTC rollout (``lerobot/rollout/inference/rtc.py``):
    absolute leftover rows -> ``lerobot.policies.rtc.reanchor_relative_rtc_prefix``
    against ``RelativeActionsProcessorStep.get_cached_state()`` (the raw state of
    the most recent preprocessor call) -> the preprocessor's normalizer.

    Args:
        preprocessor: The adapter's lerobot preprocessor pipeline (``.steps``).
        device: The policy's device; the prefix is returned there.

    Returns:
        ``absolute_rows -> model_space_rows`` for ``ChunkedExecutor``'s
        ``rtc_prefix_fn``, or ``None`` when the preprocessor has no enabled
        relative-actions step (absolute-action policy: raw rows are already right).

    Raises:
        ROSConfigError: A relative-actions step without a normalizer carrying
            action stats — the prefix could not be put in model space.
        ROSRuntimeError: (from the hook) no state was cached yet — the
            preprocessor has not run, so there is nothing to anchor to.

    Example:
        >>> relative_rtc_prefix_fn(None, device="cpu") is None
        True
    """
    steps = getattr(preprocessor, "steps", None)
    if not steps:
        return None
    from lerobot.policies.rtc import reanchor_relative_rtc_prefix
    from lerobot.processor import NormalizerProcessorStep, RelativeActionsProcessorStep
    from lerobot.utils.constants import ACTION

    relative = next(
        (s for s in steps if isinstance(s, RelativeActionsProcessorStep) and s.enabled), None
    )
    if relative is None:
        return None
    normalizer = next((s for s in steps if isinstance(s, NormalizerProcessorStep)), None)
    if normalizer is None or ACTION not in (getattr(normalizer, "stats", None) or {}):
        # Without action stats the re-anchored deltas reach the model in raw units and
        # guide every chunk toward a target on the wrong scale, silently.
        raise ROSConfigError(
            "relative_rtc_prefix_fn: relative-action preprocessor has no normalizer with "
            "action stats; cannot express the RTC prefix in model space"
        )

    def prefix(absolute_rows: Any) -> Any:
        state = relative.get_cached_state()
        if state is None:
            # lerobot falls back to the raw rows here; that is the stale-anchor bug.
            raise ROSRuntimeError(
                "relative_rtc_prefix_fn: no observation.state cached by the preprocessor; "
                "cannot re-anchor the RTC prefix"
            )
        return reanchor_relative_rtc_prefix(
            prev_actions_absolute=absolute_rows,
            current_state=state,
            relative_step=relative,
            normalizer_step=normalizer,
            policy_device=device,
        )

    return prefix


def image_to_chw_tensor(img: Any, *, torch: Any, device: str) -> Any:
    """HWC ``uint8`` frame → ``(3, H, W)`` float32 in ``[0, 1]`` on ``device``.

    Uploads the 1-byte pixels first and converts on the device: building the
    float32 tensor on the host costs ~10 ms per 640x480 frame per tick and was
    the largest single cost of a ``sim run`` step.

    Args:
        img: ``(H, W, 3)`` image array (``uint8``, 0..255).
        torch: The lazily imported ``torch`` module.
        device: Target device string.

    Returns:
        ``(3, H, W)`` float32 tensor on ``device``.
    """
    t = torch.from_numpy(np.ascontiguousarray(img)).to(device)
    return t.permute(2, 0, 1).float().div_(255.0)


def to_numpy_action(action_tensor: Any) -> NDArray[np.float32]:
    """Squeeze a single-batch action tensor to a 1-D float32 NumPy array.

    The eval ``PolicyAdapter.step`` contract requires a flat per-step action
    of length ``action_dim``; lerobot policies emit ``(1, action_dim)``.

    Args:
        action_tensor: Torch tensor of shape ``(1, action_dim)``.

    Returns:
        1-D ``float32`` NumPy array of length ``action_dim``.
    """
    out: NDArray[np.float32] = action_tensor.squeeze(0).detach().cpu().numpy().astype(np.float32)
    return out


def hf_download_cached_first(
    hf_hub_download: Any,
    local_not_found_exc: type[BaseException],
    *,
    repo_id: str,
    filename: str,
    revision: str | None = None,
    **extra: Any,
) -> str:
    """Resolve an HF Hub file via the cache first, fall back to the Hub.

    Every ``hf_hub_download(...)`` call without ``local_files_only=True``
    HEAD-validates the cached file against the Hub, even when the file
    is already on disk. On a cold TLS connection that HEAD is 0.5 - 3 s
    per call; with N processor + state_file URIs the cost stacks into
    the visible portion of a 90 s policy load.

    This helper tries ``local_files_only=True`` first. On cache hit
    (the common case for a robot bring-up against a known checkpoint)
    no network call happens at all. On miss — manifest pins a new
    revision, cache was cleared, first download — falls back to the
    normal call so behaviour is unchanged when no cached file exists.

    Set ``HF_HUB_OFFLINE=1`` to force offline mode for every HF call in
    the process, including those inside ``Policy.from_pretrained``
    (which this helper does not wrap). That env-var is the broader knob
    when even the inner lerobot / transformers cache validation is the
    bottleneck.

    Args:
        hf_hub_download: The imported ``huggingface_hub.hf_hub_download``
            function. Injected to avoid an import in every caller.
        local_not_found_exc: ``huggingface_hub.errors.LocalEntryNotFoundError``.
            Same injection rationale.
        repo_id: HF Hub repo id.
        filename: File path within the repo.
        revision: Optional git revision to pin.
        **extra: Forwarded verbatim to both ``hf_hub_download`` calls.

    Returns:
        Absolute local path to the (now cached) file.
    """
    try:
        return str(
            hf_hub_download(
                repo_id=repo_id,
                filename=filename,
                revision=revision,
                local_files_only=True,
                **extra,
            )
        )
    except local_not_found_exc:
        return str(
            hf_hub_download(
                repo_id=repo_id,
                filename=filename,
                revision=revision,
                **extra,
            )
        )


def local_snapshot_dir(
    repo_id: str,
    *,
    revision: str | None = None,
    ignore_patterns: list[str] | tuple[str, ...] = ("*.md",),
    **extra: Any,
) -> str:
    """A local directory holding ``repo_id``'s files: the directory itself, or its Hub snapshot.

    The rSkill resolver hands adapters either a Hub repo id or — for a skill
    installed with ``openral rskill install``, whose snapshot already carries
    ``rskill.yaml`` next to ``model.safetensors`` — that snapshot's directory
    (``resolve_rskill_to_hf_with_revision``). ``huggingface_hub.snapshot_download``
    validates its argument as a repo id and rejects a filesystem path, so every
    adapter that snapshotted the resolved id broke on an installed skill: ACT,
    Diffusion, GR00T and the processor-sidecar fallback (found on the ACT
    LIBERO checkpoint, 2026-09-23). A directory is returned as is — it is
    already the pinned snapshot, so ``revision`` has nothing to add — and a
    repo id is snapshotted with ``ignore_patterns`` / ``extra`` forwarded. When the
    Hub does not answer, a cached snapshot is used and logged if the cached file list
    shows that it is whole.

    Args:
        repo_id: Hub repo id, or a local checkpoint directory.
        revision: Optional git revision, forwarded for the repo-id case.
        ignore_patterns: Glob patterns ``snapshot_download`` skips.
        **extra: Forwarded verbatim to ``snapshot_download``.

    Returns:
        Absolute path of a directory containing the checkpoint files.

    Example:
        >>> import os, tempfile
        >>> d = tempfile.mkdtemp()
        >>> local_snapshot_dir(d) == os.path.realpath(d)
        True
    """
    from pathlib import Path

    candidate = Path(repo_id)
    if candidate.is_dir():
        return str(candidate.resolve())
    import httpx
    from huggingface_hub import is_offline_mode, snapshot_download
    from huggingface_hub.errors import LocalEntryNotFoundError

    # huggingface_hub 1.33+ (not 1.13) skips its offline cache lookup for a sha-pinned
    # snapshot_download unless local_files_only=True (it lists the repo tree instead and
    # raises OfflineModeIsEnabled on caches written before tree listings were cached).
    # The one place workspace code applies this (#720); a forced re-download stays online.
    extra.setdefault("local_files_only", is_offline_mode() and not extra.get("force_download"))
    extra.update(repo_id=repo_id, revision=revision, ignore_patterns=list(ignore_patterns))
    try:
        folder = str(snapshot_download(**extra))
        # When it cannot resolve a branch it returns the cached folder without a word. A
        # download leaves a file list there; without one, ask the Hub for that commit.
        commit = Path(folder).name
        if (
            not (extra["local_files_only"] or extra.get("local_dir") or commit == revision)
            and re.fullmatch("[0-9a-f]{40}", commit)
            and _has_cached_file_list(repo_id, commit, extra.get("cache_dir")) is False
        ):
            folder = str(snapshot_download(**{**extra, "revision": commit}))
        return folder
    except (httpx.HTTPError, OSError) as exc:
        # Nor does it read the cache for a sha whose file list it cannot get.
        if extra["local_files_only"] or extra.get("force_download"):
            raise
        try:
            folder = str(snapshot_download(**{**extra, "local_files_only": True}))
        except LocalEntryNotFoundError:
            raise exc from None
        log = structlog.get_logger("openral_rskill._vla_core")
        if not _has_cached_file_list(repo_id, Path(folder).name, extra.get("cache_dir")):
            log.warning(
                "rskill.hub_unavailable_cache_not_used",
                repo=repo_id,
                revision=revision,
                folder=folder,
                note="The cache holds this commit but not its file list, so a file may be "
                "missing. HF_HUB_OFFLINE=1 loads it as it is.",
            )
            raise
        log.warning(
            "rskill.hub_unavailable_using_cache", repo=repo_id, revision=revision, reason=repr(exc)
        )
        return folder


def _has_cached_file_list(repo_id: str, commit: str, cache_dir: str | None) -> bool | None:
    """Whether the cache knows which files a commit has, so a missing one was noticed.

    ``snapshot_download`` compares a cached snapshot with that list. Without one it answers
    with whatever single-file reads left, and an adapter may start without a small file that
    is missing: GR00T without ``embodiment_id.json`` may run another robot's action head.
    ``None`` for an older client, which keeps no such lists.
    """
    try:
        from huggingface_hub import get_cached_repo_tree  # absent from older clients
        from huggingface_hub.errors import CachedRepoTreeNotFoundError
    except ImportError:
        return None
    try:
        get_cached_repo_tree(repo_id, revision=commit, cache_dir=cache_dir)
    except CachedRepoTreeNotFoundError:
        return False
    return True


def require_vlm_processor_files(folder: str, *, what: str) -> None:
    """Refuse a Qwen-VL checkpoint folder that lacks its vocabulary or its video settings.

    ``AutoProcessor`` loads such a folder without an error. With no vocabulary the tokenizer
    knows only the special tokens, so the text of the task is dropped; with no video settings
    the image processor's are taken, with another frame size and other statistics.

    Args:
        folder: The local checkpoint folder.
        what: Names the load in the error.

    Raises:
        ROSConfigError: One of the two is missing, or ``processor_config.json`` is needed for
            the video settings and cannot be read.

    Example:
        >>> import pathlib, tempfile
        >>> folder = pathlib.Path(tempfile.mkdtemp())
        >>> for name in ("tokenizer.json", "video_preprocessor_config.json"):
        ...     _ = (folder / name).write_text("{}")
        >>> require_vlm_processor_files(str(folder), what="demo")
    """
    import json
    from pathlib import Path

    root = Path(folder)
    combined = root / "processor_config.json"
    missing = []
    if not (root / "tokenizer.json").is_file() and not all(
        (root / name).is_file() for name in ("vocab.json", "merges.txt")
    ):
        missing.append("tokenizer.json (or vocab.json with merges.txt)")
    if not (root / "video_preprocessor_config.json").is_file():
        try:
            settings = json.loads(combined.read_bytes()) if combined.is_file() else None
        except (OSError, ValueError) as exc:
            raise ROSConfigError(
                f"{what}: cannot read {combined}, which should hold the video settings: {exc}. "
                "Download the checkpoint again, or copy the file from its base model."
            ) from exc
        video = settings.get("video_processor") if isinstance(settings, dict) else None
        if not (isinstance(video, dict) and video):
            missing.append("video_preprocessor_config.json (or processor_config.json with it)")
    if missing:
        raise ROSConfigError(
            f"{what}: {folder} lacks {' and '.join(missing)}. It would load without an error and "
            "score wrongly. Download the checkpoint again, or copy the file from its base model."
        )


def split_repo_revision(ref: str) -> tuple[str, str | None]:
    """Split an ``owner/repo@<rev>`` reference into ``(repo_id, revision)``.

    HF ``from_pretrained`` / ``hf_hub_download`` reject an ``@`` inside a repo id,
    so a pin must travel as ``revision=``. An existing local path is returned
    whole (a directory name may contain ``@``). ``revision`` is ``None`` when the
    reference is unpinned or ends in a bare ``@``.

    Example:
        >>> split_repo_revision("lerobot/smolvla_libero@a24f1f3")
        ('lerobot/smolvla_libero', 'a24f1f3')
        >>> split_repo_revision("lerobot/smolvla_libero")
        ('lerobot/smolvla_libero', None)
    """
    if os.path.exists(ref):
        return ref, None
    repo, _, revision = ref.partition("@")
    return repo, revision or None


def split_repo_revision_or_main(ref: str, *, what: str) -> tuple[str, str]:
    """``split_repo_revision`` for a load that follows ``main`` when nothing is pinned.

    An unpinned Hub reference still loads, but the ``rskill.unpinned_weights`` warning
    says the weights can change under it (CLAUDE.md §1.4, §1.8). A local path has no
    revision and is not reported.

    Example:
        >>> split_repo_revision_or_main("omlab/omdet@7fe93ce", what="OmDet-Turbo")
        ('omlab/omdet', '7fe93ce')
    """
    repo, revision = split_repo_revision(ref)
    if revision is None and not os.path.exists(repo):
        structlog.get_logger("openral_rskill._vla_core").warning(
            "rskill.unpinned_weights",
            adapter=what,
            repo=repo,
            note="no '@<sha>' pin: loading the moving main branch (CLAUDE.md §1.8).",
        )
    return repo, revision or "main"


def parse_hf_file_uri(uri: str) -> tuple[str, str | None, str]:
    """Split an ``hf://owner/repo[@rev]/path/to/file`` URI into its parts.

    Used by ``materialize_processor_dir`` to drive per-file
    ``huggingface_hub.hf_hub_download`` calls from a
    ``openral_core.RSkillProcessors`` URI. Closes Gap 1 + Gap 3 of
    the rSkill self-containment audit: the adapter no longer needs to
    ``snapshot_download(repo_id)`` and trust that the artefact happens to
    live at a particular filename.

    Args:
        uri: URI of the form ``hf://owner/repo[@rev]/path/to/file.ext``.
            The trailing ``path/to/file.ext`` is required (a bare
            ``hf://owner/repo`` is the implicit-snapshot shape that the
            schema rejects).

    Returns:
        ``(repo_id, revision, filename)`` tuple. ``revision`` is ``None``
        when the URI did not include an ``@<rev>`` segment.

    Raises:
        ROSConfigError: The URI does not start with ``hf://`` or is missing
            a file tail.

    Example:
        >>> parse_hf_file_uri("hf://lerobot/smolvla_base/policy_preprocessor.json")
        ('lerobot/smolvla_base', None, 'policy_preprocessor.json')
        >>> parse_hf_file_uri("hf://lerobot/smolvla_base@abc123/a/b/c.json")
        ('lerobot/smolvla_base', 'abc123', 'a/b/c.json')
    """
    if not uri.startswith("hf://"):
        raise ROSConfigError(f"parse_hf_file_uri only accepts hf:// URIs, got {uri!r}.")
    body = uri[len("hf://") :]
    # owner / repo[@rev] / path/to/file — three '/'-separated segments minimum.
    parts = body.split("/", 2)
    expected_segments = 3
    if len(parts) < expected_segments:
        raise ROSConfigError(
            f"hf:// URI {uri!r} is missing a file tail "
            "(expected hf://owner/repo[@rev]/path/to/file.ext)."
        )
    owner, repo_with_rev, filename = parts[0], parts[1], parts[2]
    if "@" in repo_with_rev:
        repo, revision = repo_with_rev.split("@", 1)
    else:
        repo, revision = repo_with_rev, None
    repo_id = f"{owner}/{repo}"
    return repo_id, revision, filename


def validate_processor_steps(json_path: str) -> list[str]:
    """Check a lerobot processor-pipeline JSON before lerobot instantiates it.

    The JSON comes from the skill publisher, and lerobot trusts it twice over: a
    step's ``class`` is imported and called with the step's ``config`` as
    keyword arguments (any installed symbol, so arbitrary code), and its
    ``state_file`` names a file joined onto the load directory. Only steps that
    name a ``registry_name`` (a ``ProcessorStepRegistry`` entry, which lerobot
    resolves without importing anything) and whose ``state_file`` is a bare file
    name are accepted.

    Args:
        json_path: Path to ``policy_preprocessor.json`` / ``policy_postprocessor.json``.

    Returns:
        The steps' ``state_file`` names, in order.

    Raises:
        ROSConfigError: The JSON is malformed, a step has no ``registry_name``,
            or a ``state_file`` is not a plain file name.
    """
    import json
    from pathlib import PurePosixPath, PureWindowsPath

    try:
        with open(json_path) as f:
            data = json.load(f)
    except (OSError, json.JSONDecodeError) as exc:
        raise ROSConfigError(f"processor JSON {json_path} is unreadable: {exc}") from exc
    steps = data.get("steps", []) if isinstance(data, dict) else None
    if not isinstance(steps, list):
        raise ROSConfigError(f"processor JSON {json_path} has no `steps` list")
    state_files: list[str] = []
    for i, step in enumerate(steps):
        if not isinstance(step, dict) or not isinstance(step.get("registry_name"), str):
            what = step.get("class") if isinstance(step, dict) else step
            raise ROSConfigError(
                f"processor JSON {json_path} step {i} ({what!r}) has no `registry_name`. "
                "OpenRAL loads only registered lerobot processor steps; a `class` path "
                "would make lerobot import and call an arbitrary symbol."
            )
        state_file = step.get("state_file")
        if state_file is None:
            continue
        if (
            not isinstance(state_file, str)
            or state_file in ("", ".", "..")
            or PurePosixPath(state_file).name != state_file
            or PureWindowsPath(state_file).name != state_file
        ):
            raise ROSConfigError(
                f"processor JSON {json_path} step {i} has state_file {state_file!r}; "
                "it must be a plain file name inside the processor directory."
            )
        state_files.append(state_file)
    return state_files


def materialize_processor_dir(manifest: RSkillManifest) -> str:
    """Download the manifest's per-file processor artefacts into a single directory.

    Closes Gap 1 + Gap 3 of the rSkill self-containment audit. Replaces
    the implicit ``snapshot_download(repo_id)`` path with two explicit
    ``huggingface_hub.hf_hub_download`` calls driven by
    ``manifest.processors``. The downloads are then symlinked under the
    fixed names ``policy_preprocessor.json`` /
    ``policy_postprocessor.json`` that
    ``lerobot.policies.factory.make_pre_post_processors`` reads when
    given a ``pretrained_path``.

    Single seam — both the SmolVLA and the modern-ACT adapter call this
    helper, so the URI-driven path is exercised uniformly.

    Args:
        manifest: An rSkill manifest. ``manifest.processors`` MUST be set.

    Returns:
        Absolute path to a directory containing
        ``policy_preprocessor.json`` and ``policy_postprocessor.json``
        symlinks pointing at the downloaded files.

    Raises:
        ROSConfigError: The manifest has no ``processors`` block,
            ``huggingface_hub`` is not installed, or a processor JSON fails
            :func:`validate_processor_steps`.
    """
    if manifest.processors is None:
        raise ROSConfigError(
            f"materialize_processor_dir({manifest.name!r}) called but the "
            "manifest has no `processors` block. Only the legacy ACT path "
            "(model_family=act with norm stats inside model.safetensors) "
            "may omit it; that path does not call this helper."
        )
    try:
        from huggingface_hub import hf_hub_download
        from huggingface_hub.errors import LocalEntryNotFoundError
    except ImportError as exc:
        raise ROSConfigError(
            "materialize_processor_dir requires 'huggingface_hub'. "
            "Install it: uv add huggingface_hub --package openral-rskill"
        ) from exc

    import os
    import tempfile

    pre_repo, pre_rev, pre_file = parse_hf_file_uri(manifest.processors.preprocessor_uri)
    post_repo, post_rev, post_file = parse_hf_file_uri(manifest.processors.postprocessor_uri)

    pre_path = hf_download_cached_first(
        hf_hub_download,
        LocalEntryNotFoundError,
        repo_id=pre_repo,
        filename=pre_file,
        revision=pre_rev,
    )
    post_path = hf_download_cached_first(
        hf_hub_download,
        LocalEntryNotFoundError,
        repo_id=post_repo,
        filename=post_file,
        revision=post_rev,
    )

    # lerobot's PolicyProcessorPipeline.from_pretrained(<dir>) reads two top-level
    # JSON configs and then walks `steps[*]` for any entry that carries a
    # `state_file` key (a sibling .safetensors blob holding normalizer stats,
    # tokenizer state, etc.). When `<dir>` does not contain a step's
    # state_file, lerobot falls back to `hf_hub_download(repo_id=<dir>, ...)`
    # which fails because <dir> is a local path, not a repo id. So we have to
    # materialize the referenced state files into the same staging dir.
    staging = tempfile.mkdtemp(prefix="openral-processors-")

    def _materialize(json_local_path: str, canonical_name: str, repo: str, rev: str | None) -> None:
        state_files = validate_processor_steps(json_local_path)
        link = os.path.join(staging, canonical_name)
        os.symlink(json_local_path, link)
        for state_file in state_files:
            state_local = hf_download_cached_first(
                hf_hub_download,
                LocalEntryNotFoundError,
                repo_id=repo,
                filename=state_file,
                revision=rev,
            )
            os.symlink(state_local, os.path.join(staging, state_file))

    _materialize(pre_path, "policy_preprocessor.json", pre_repo, pre_rev)
    _materialize(post_path, "policy_postprocessor.json", post_repo, post_rev)
    return staging


def _read_tokenizer_repo_from_preprocessor(pretrained_path: str | None) -> str | None:
    """Return the ``tokenizer_name`` baked into a saved preprocessor JSON.

    Walks ``<pretrained_path>/policy_preprocessor.json`` for the
    ``tokenizer_processor`` step (lerobot ``ProcessorStepRegistry``
    name) and returns its ``config.tokenizer_name``. Returns ``None``
    when the file is absent, malformed, or carries no tokenizer step
    (ACT / Diffusion Policy preprocessors).
    """
    if pretrained_path is None:
        return None
    import json
    from pathlib import Path

    pre_json = Path(pretrained_path) / "policy_preprocessor.json"
    if not pre_json.exists():
        return None
    try:
        data = json.loads(pre_json.read_text())
    except (OSError, json.JSONDecodeError):
        return None
    for step in data.get("steps", []):
        if not isinstance(step, dict):
            continue
        if step.get("registry_name") != "tokenizer_processor":
            continue
        name = step.get("config", {}).get("tokenizer_name")
        if isinstance(name, str) and name:
            return name
    return None


def _hf_tokenizer_is_cached(repo_id: str) -> bool:
    """Probe the local HF cache for ``<repo_id>/tokenizer_config.json``.

    ``tokenizer_config.json`` is the first file
    ``AutoTokenizer.from_pretrained`` resolves; the vocabulary
    (``tokenizer.json`` or ``tokenizer.model``) must be cached too, since a
    partial pull can leave the configs without it.
    ``try_to_load_from_cache`` returns the cached path (``str``),
    ``None`` for "unknown", or the ``_CACHED_NO_EXIST`` sentinel for
    "known not to exist upstream" — only the ``str`` return means we
    have a real file. Returns ``False`` on any import error so the
    caller falls back to a normal (online) load.
    """
    try:
        from huggingface_hub import try_to_load_from_cache
    except ImportError:
        return False
    config = try_to_load_from_cache(repo_id=repo_id, filename="tokenizer_config.json")
    if not isinstance(config, str):
        return False
    # The vocabulary itself: a cache holding only the configs (a partial pull) loads, offline,
    # as a tokenizer that maps every word to <unk>.
    return any(
        isinstance(try_to_load_from_cache(repo_id=repo_id, filename=f), str)
        for f in ("tokenizer.json", "tokenizer.model")
    )


def call_make_processors_cached_first(
    make_pre_post_processors: Any,
    policy_config: Any,
    *,
    pretrained_path: str | None,
    **kwargs: Any,
) -> tuple[Any, Any]:
    """Call ``make_pre_post_processors`` with HF revalidation suppressed when warm.

    Lerobot's ``TokenizerProcessorStep.__post_init__`` unconditionally
    calls ``AutoTokenizer.from_pretrained(tokenizer_name)`` whenever a
    saved preprocessor is reloaded. Transformers then issues 5 HEAD /
    metadata round-trips to the Hub against ``tokenizer_name`` (typically
    ``google/paligemma-3b-pt-224`` for π0.5) on *every* load, even
    against a fully-cached tokenizer — a noticeable stall on cold TLS.

    This wrapper:

    1. Reads ``tokenizer_name`` out of the preprocessor JSON.
    2. Probes the local HF cache for its ``tokenizer_config.json``.
    3. If the file is present, flips
       ``huggingface_hub.constants.HF_HUB_OFFLINE`` to ``True`` for the
       duration of the inner call (``transformers.utils.hub.is_offline_mode``
       reads the same constant). The probe-then-flip turns 5 HEADs per
       reload into 0.

    Adapters whose preprocessor has no tokenizer step (ACT, Diffusion
    Policy) hit the ``return None`` early-out in
    ``_read_tokenizer_repo_from_preprocessor`` and fall through to a
    plain passthrough call. Cold caches do the same — the inner load is
    free to talk to the Hub and warm the cache exactly once.

    Args:
        make_pre_post_processors: The lerobot factory function imported
            in the caller (``lerobot.policies.factory.make_pre_post_processors``).
            Injected to avoid an import at the wrapper level so opt-in
            install groups (``just sync --all-packages --group sim``) stay opt-in.
        policy_config: ``policy.config`` — the
            ``lerobot.configs.policies.PreTrainedConfig`` instance.
        pretrained_path: Absolute path to the directory containing
            ``policy_preprocessor.json`` / ``policy_postprocessor.json``.
            Forwarded verbatim to the inner call; ``None`` is treated as
            "no preprocessor on disk" and skips the offline-mode probe.
        **kwargs: Forwarded verbatim to ``make_pre_post_processors``
            (e.g. ``preprocessor_overrides``, ``dataset_stats``).

    Returns:
        ``(preprocessor, postprocessor)`` — whatever lerobot returns.

    Raises:
        ROSConfigError: ``pretrained_path`` is not an existing directory.
    """
    if pretrained_path is not None:
        from pathlib import Path

        path = Path(pretrained_path)
        if not path.is_dir():
            raise ROSConfigError(
                f"pretrained_path must be a processor directory, got {pretrained_path!r}"
            )
        for name in ("policy_preprocessor.json", "policy_postprocessor.json"):
            if (path / name).is_file():
                validate_processor_steps(str(path / name))
    tokenizer_repo = _read_tokenizer_repo_from_preprocessor(pretrained_path)
    if tokenizer_repo is None or not _hf_tokenizer_is_cached(tokenizer_repo):
        result: tuple[Any, Any] = make_pre_post_processors(
            policy_config, pretrained_path=pretrained_path, **kwargs
        )
    else:
        import huggingface_hub.constants as _hc

        saved = _hc.HF_HUB_OFFLINE
        _hc.HF_HUB_OFFLINE = True
        try:
            result = make_pre_post_processors(
                policy_config, pretrained_path=pretrained_path, **kwargs
            )
        finally:
            _hc.HF_HUB_OFFLINE = saved
    check_preprocessor_tokenizer(result[0])
    return result


# An English instruction every language-conditioned checkpoint's tokenizer covers.
_TOKENIZER_PROBE = "pick up the banana and place it in the bowl"


def check_preprocessor_tokenizer(preprocessor: Any) -> None:
    """Refuse a preprocessor whose task tokenizer cannot read English.

    A tokenizer loaded from a cache that holds its configs but not its
    vocabulary (offline, ``HF_HUB_OFFLINE=1``) builds without error and
    maps every word to ``<unk>``: the policy then runs blind to its task,
    and to π0.5's state, which rides in the prompt. Each step's
    ``input_tokenizer`` (lerobot ``TokenizerProcessorStep``) encodes a fixed
    instruction; no word tokens, or half or more of them ``<unk>``, raises.
    Preprocessors without a tokenizer step (ACT, Diffusion Policy) pass.

    Args:
        preprocessor: What ``make_pre_post_processors`` returned first.

    Raises:
        ROSConfigError: A tokenizer step has no usable vocabulary.

    Example:
        >>> check_preprocessor_tokenizer(object())  # no steps: nothing to check
    """
    for step in getattr(preprocessor, "steps", ()):
        tok = getattr(step, "input_tokenizer", None)
        if tok is None:
            continue
        special = set(getattr(tok, "all_special_ids", ())) - {tok.unk_token_id}
        ids = [i for i in tok.encode(_TOKENIZER_PROBE) if i not in special]
        n_unk = sum(i == tok.unk_token_id for i in ids)
        if not ids or 2 * n_unk >= len(ids):
            raise ROSConfigError(
                f"tokenizer {getattr(step, 'tokenizer_name', None)!r} has no usable vocabulary: "
                f"{_TOKENIZER_PROBE!r} -> {n_unk}/{len(ids)} <unk> tokens. Its HF cache entry "
                "likely lacks tokenizer.json / tokenizer.model; re-download it with the Hub online."
            )


__all__ = [
    "CudaGraphChunkForward",
    "InferenceKind",
    "apply_chunk_replay",
    "call_make_processors_cached_first",
    "check_preprocessor_tokenizer",
    "checkpoint_image_keys",
    "manifest_camera_slots",
    "materialize_processor_dir",
    "maybe_compile_chunk_forward",
    "parse_hf_file_uri",
    "relative_rtc_prefix_fn",
    "release_torch_modules",
    "resolve_camera_keys",
    "resolve_device",
    "resolve_image_preprocessing",
    "resolve_n_action_steps",
    "resolve_rskill_repo_id",
    "resolve_rskill_repo_revision",
    "resolve_state_dim",
    "run_inference",
    "to_numpy_action",
    "validate_processor_steps",
]


def release_torch_modules(owner: object, *attrs: str, device: str = "", torch: Any = None) -> None:
    """Drop references to loaded torch modules, then reclaim their VRAM.

    **Order is the whole point.** ``torch.cuda.empty_cache()`` returns
    *already-free* cached blocks to the driver; it cannot free memory the
    allocator still considers live. So calling it while the adapter still
    holds the policy frees exactly nothing. Measured on an RTX 4070 with a
    768 MiB module resident::

        after load                       768.2 MiB allocated
        empty_cache() alone              768.2 MiB allocated   <- unchanged
        drop the reference, then flush     0.0 MiB allocated   <- reclaimed

    Skipping this order is why an rSkill swap can fail to give the card
    back — a second skill OOMs on an 8 GB host even though each fits alone.

    ``gc.collect()`` is not optional here either: a policy is typically part
    of a reference cycle (module ↔ parameters ↔ hooks), so dropping the last
    named reference does not necessarily run its finaliser on the spot.

    Best-effort by contract — teardown must always reach the code behind it,
    so a missing attribute or a torch that will not import is swallowed.

    Args:
        owner: The adapter holding the modules.
        *attrs: Attribute names to clear (e.g. ``"_policy"``, ``"_processor"``).
        device: The adapter's device string. The cache flush is skipped
            unless it names CUDA; dropping the references still happens.
        torch: The caller's already-imported torch module. Adapters pass
            their own ``self._torch`` handle — the same one they use
            everywhere else — rather than have this helper re-import it.

    Example:
        >>> class _Adapter:
        ...     def __init__(self) -> None:
        ...         self._policy = object()
        >>> a = _Adapter()
        >>> release_torch_modules(a, "_policy", device="cpu")
        >>> a._policy is None
        True
    """
    for attr in attrs:
        with contextlib.suppress(AttributeError):
            setattr(owner, attr, None)
    with contextlib.suppress(Exception):
        gc.collect()
        if device.startswith("cuda"):
            if torch is None:
                import torch as torch_mod

                torch = torch_mod
            torch.cuda.empty_cache()


@contextmanager
def suppress_hf_weight_init() -> Iterator[None]:
    """Skip HF's random weight init while a checkpoint is being loaded.

    ``transformers`` fills every parameter with its per-module init
    distribution at construction time, then ``from_pretrained`` immediately
    overwrites all of it with the stored tensors — pure waste. HF skips
    this internally, but only on its own ``from_pretrained`` path.
    lerobot's SmolVLA builds the backbone by calling the model class
    directly (``SmolVLMForConditionalGeneration(config=...)`` in
    ``smolvlm_with_expert.py``, taken whenever the checkpoint sets
    ``load_vlm_weights=False`` — every SmolVLA finetune), so it pays the
    full init, then truncates the text stack to ``num_vlm_layers`` and
    throws half those freshly-initialised layers away.

    Measured on the SO-101 eraser-place checkpoint (SmolVLM2-500M backbone,
    507 M params built, 16 of 32 layers kept):

    ==========================================  ========
    construction                                  wall
    ==========================================  ========
    baseline (allocate + init)                   8.45 s
    with this context (allocate only)            2.38 s
    meta device (allocate nothing)               0.03 s
    ==========================================  ========

    i.e. ~6 s of the ~15 s cold load is init math for values nothing reads.

    Patching ``_init_weights`` alone left the *torch*-level init running:
    every ``nn.Linear`` / ``nn.Embedding`` constructor still calls
    ``kaiming_uniform_`` / ``normal_`` from ``reset_parameters``. The context
    therefore also enters ``transformers.initialization.no_init_weights``,
    which no-ops the ``torch.nn.init`` functions for its duration. Measured on
    the same checkpoint (RTX 5070 Laptop host, warm page cache): SmolVLA
    ``from_pretrained`` 6.7 s → 4.3 s, with a bit-identical state dict and
    identical buffers (non-persistent buffers such as rotary ``inv_freq`` are
    computed in ``__init__``, not by an init function).

    The remaining time is allocation. Reclaiming it needs a meta-device
    build plus an assign-mode state-dict load — deliberately not
    attempted here. **Measured ceiling on an RTX 4070 host: ~1.6 s**
    (508 M params in transformer-shaped blocks — 1.79 s allocated on CPU
    vs 0.21 s under ``accelerate.init_empty_weights``). Against a ~10 s
    in-graph SmolVLA load that is 15-20%, bought by owning construction
    code lerobot owns and re-validating it on every lerobot bump. π0.5
    does take that path (``pi05.py``) since there it is worth 157 s →
    14 s on a 3.4 B model; at 500 M it is not.

    Safety: only sound when the checkpoint supplies **every** parameter —
    otherwise a param that would have been randomly initialised is left
    as whatever ``malloc`` returned. So while the context is active a
    lerobot ``load_model_as_safetensor`` call that reports a missing key
    raises ``ROSConfigError`` (a reused heap block is finite garbage that
    no value check can tell from a weight), and callers must still
    validate the loaded model; ``assert_all_parameters_finite`` is the
    guard the SmolVLA adapter uses.

    Process-global for the duration (patches ``PreTrainedModel``,
    ``torch.nn.init`` and ``lerobot.policies.pretrained``), so it
    must not wrap a block loading models on several threads at once. The
    skill runner serialises loads behind its resident-skill lock, the
    only in-process caller.

    Yields:
        Nothing; the caller's construction runs with init suppressed.

    Example:
        >>> from openral_rskill._vla_core import suppress_hf_weight_init
        >>> with suppress_hf_weight_init():
        ...     pass  # SmolVLAPolicy.from_pretrained(...) goes here
    """
    try:
        from transformers.initialization import no_init_weights
        from transformers.modeling_utils import PreTrainedModel
    except ImportError:  # transformers is an opt-in extra
        yield
        return

    original = PreTrainedModel._init_weights  # reason: documented monkeypatch

    def _skip(self: Any, module: Any) -> None:  # reason: matches HF signature
        return

    PreTrainedModel._init_weights = _skip  # type: ignore[method-assign]  # reason: restored in finally
    try:
        with no_init_weights(), _refuse_missing_checkpoint_keys():
            yield
    finally:
        PreTrainedModel._init_weights = original  # type: ignore[method-assign]  # reason: restore


@contextmanager
def _refuse_missing_checkpoint_keys() -> Iterator[None]:
    """Raise when lerobot's safetensors load leaves a key unloaded.

    See ``suppress_hf_weight_init``: an unloaded key keeps uninitialised memory.
    """
    try:
        from lerobot.policies import pretrained
    except ImportError:  # lerobot is an opt-in extra
        yield
        return

    original = pretrained.load_model_as_safetensor

    # reason: Any mirrors the untyped safetensors loader signature.
    def _strict_cover(model: Any, filename: Any, **kwargs: Any) -> Any:
        missing, unexpected = original(model, filename, **kwargs)
        if missing:
            raise ROSConfigError(
                f"checkpoint {filename} leaves {len(missing)} key(s) unloaded "
                f"(e.g. {sorted(missing)[:3]}) while weight init is suppressed; they would "
                "hold uninitialised memory"
            )
        return missing, unexpected

    pretrained.load_model_as_safetensor = _strict_cover
    try:
        yield
    finally:
        pretrained.load_model_as_safetensor = original


@contextmanager
def stage_safetensors_on_host() -> Iterator[None]:
    """Make lerobot read a checkpoint into host memory, then move the model once.

    ``PreTrainedPolicy.from_pretrained`` loads ``model.safetensors`` with
    ``safetensors.torch.load_model(..., device=<policy device>)``: every tensor goes
    from the mmap straight to the GPU, one ``cudaMemcpy`` each, then
    ``load_state_dict`` copies it back into the CPU-resident model, and
    ``policy.to(device)`` finally moves the model. On the GB10 (unified memory) that
    per-tensor mmap-to-device path runs at ~190 MB/s: 6.7 s of the 9 s SmolVLA load
    (1.2 GB, 500 tensors), against 1.0 s to read the same file to host memory.
    Loading with ``device="cpu"`` gives the identical weights (the model is on the CPU
    at that point and moves afterwards).

    Process-global for the duration (patches ``lerobot.policies.pretrained``), so it
    must not wrap a block loading models on several threads at once; the skill runner
    serialises loads behind its resident-skill lock.

    Yields:
        Nothing; the caller's ``from_pretrained`` runs with host-staged reads.

    Example:
        >>> from openral_rskill._vla_core import stage_safetensors_on_host
        >>> with stage_safetensors_on_host():
        ...     pass  # SmolVLAPolicy.from_pretrained(...) goes here
    """
    try:
        from lerobot.policies import pretrained
    except ImportError:  # lerobot is an opt-in extra
        yield
        return

    original = pretrained.load_model_as_safetensor

    def _on_host(model: Any, filename: Any, **kwargs: Any) -> Any:  # reason: safetensors signature
        kwargs["device"] = "cpu"
        return original(model, filename, **kwargs)

    pretrained.load_model_as_safetensor = _on_host
    try:
        yield
    finally:
        pretrained.load_model_as_safetensor = original


def assert_all_parameters_finite(
    policy: Any, *, repo_id: str
) -> None:  # reason: torch.nn.Module without importing torch here
    """Raise if any parameter is NaN/Inf — the guard for suppressed init.

    Uninitialised memory read as float is overwhelmingly NaN or a wild
    magnitude, so this catches a checkpoint that failed to cover the graph
    while ``suppress_hf_weight_init`` was active. Without the check a
    partially-loaded policy would silently emit garbage actions; the safety
    kernel would clamp them, but the robot would still move wrongly.

    Freshly-mapped pages are the other uninitialised state: all ZEROS, which
    are finite and would sail through the isfinite check. A trained weight
    *matrix* (ndim >= 2) is never exactly all-zero, so those are rejected
    too; 1-D parameters (biases, norms) are exempt — zero-init biases are
    legitimate and common.

    Args:
        policy: The loaded ``torch.nn.Module``.
        repo_id: Checkpoint id, for the error message.

    Raises:
        ROSConfigError: If any floating-point parameter is non-finite, or a
            floating-point weight matrix is entirely zero.
    """
    import torch  # reason: torch is an opt-in extra

    # 1-D parameters (biases, norms) are legitimately zero-init; only
    # matrices/convs (>= this many dims) are held to the all-zero check.
    matrix_min_dims = 2
    bad: list[str] = []
    zeroed: list[str] = []
    for name, tensor in policy.named_parameters():
        if not tensor.is_floating_point():
            continue
        if not torch.isfinite(tensor).all():
            bad.append(name)
        elif tensor.dim() >= matrix_min_dims and tensor.numel() > 0 and not tensor.count_nonzero():
            zeroed.append(name)
    if bad:
        raise ROSConfigError(
            f"{repo_id!r}: {len(bad)} parameter tensor(s) are NaN/Inf after load "
            f"(first: {bad[0]!r}). The checkpoint does not cover the whole graph, "
            "so weight-init suppression left them uninitialised."
        )
    if zeroed:
        raise ROSConfigError(
            f"{repo_id!r}: {len(zeroed)} weight matrix(es) are entirely zero after "
            f"load (first: {zeroed[0]!r}). A trained checkpoint never ships an "
            "all-zero weight matrix — a non-strict load most likely skipped the "
            "key (renamed after a dependency bump?) and weight-init suppression "
            "left the tensor on fresh zero pages."
        )
