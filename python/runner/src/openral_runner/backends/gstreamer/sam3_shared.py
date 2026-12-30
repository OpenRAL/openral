"""One SAM 3 per process: a refcounted model cache plus a forward-pass lock.

The SAM 3 locator (``Sam3Detector``, text prompts) and the SAM 3 point segmenter
(``Sam3PointSegmenter``, point/box prompts through ``Sam3TrackerModel``) can run in
one process. Loaded separately they cost ~1.6 GiB each; here they share one
``Sam3Model`` and the tracker reuses its ``vision_encoder.backbone``: the two
backbones have identical keys and weights (446M parameters, measured on an RTX
5090), so the tracker adds only ~25 MB beside the detector. Each keeps its own
``neck``.

``acquire_sam3`` loads on first use and counts users per ``(weights_source,
device)``; ``release_sam3`` frees the model only when the last user releases, so a
segmenter deactivated between skills never takes the backbone from under the
locator that is still serving. ``SAM3_FORWARD_LOCK`` is held around every SAM 3
forward pass (detector and tracker), so concurrent ROS callbacks never stack their
activation peaks on a GPU shared with a policy.

``torch`` / ``transformers`` are imported lazily on first acquire.
"""

from __future__ import annotations

import re
import threading
from dataclasses import dataclass
from typing import Any

from openral_core.exceptions import ROSRuntimeError
from openral_rskill.quantization_gate import require_finished_check

__all__ = ["SAM3_FORWARD_LOCK", "SharedSam3", "acquire_sam3", "release_sam3"]

#: Held around every SAM 3 forward pass in this process (detector and tracker).
#: ponytail: one lock per process, a lock per device if several GPUs ever share one.
SAM3_FORWARD_LOCK = threading.Lock()

#: The workspace's transformers pin (``omdet`` group), named in the errors below.
_TRANSFORMERS_PIN = ">=5.22.0,<5.23.0"

_CACHE_LOCK = threading.Lock()
_CACHE: dict[tuple[str, str], SharedSam3] = {}
#: Why an incomplete ``(model class, "repo@<commit>")`` was refused: a commit does not change, and
#: a detector that asks at every tick must not read gigabytes each time.
_REFUSED: dict[tuple[str, str], str] = {}


@dataclass
class SharedSam3:
    """One loaded SAM 3 and the users holding it.

    Attributes:
        key: ``(weights_source, device)`` it is cached under.
        torch: The ``torch`` module.
        device: Resolved torch device (``cuda`` / ``cpu`` / ``cuda:N``).
        dtype: Compute dtype: bf16 on CUDA, fp32 on CPU.
        model: ``Sam3Model`` (text-prompted detector).
        processor: ``Sam3Processor``.
        tracker_model: ``Sam3TrackerModel`` sharing ``model``'s backbone, or ``None``
            until a user asks for it.
        tracker_processor: ``Sam3TrackerProcessor``, or ``None``.
        users: How many ``acquire_sam3`` calls are not yet released.
    """

    key: tuple[str, str]
    torch: Any
    device: str
    dtype: Any
    model: Any
    processor: Any
    tracker_model: Any = None
    tracker_processor: Any = None
    users: int = 0


def acquire_sam3(weights_source: str, device: str = "auto", *, tracker: bool = False) -> SharedSam3:
    """The process's SAM 3 for ``weights_source`` on ``device``, loading it on first use.

    Args:
        weights_source: HF repo id, optionally ``repo@<sha>``.
        device: ``"auto"`` picks ``cuda`` when available else ``cpu``; or an explicit
            ``"cpu"`` / ``"cuda"`` / ``"cuda:N"``.
        tracker: Also load ``Sam3TrackerModel`` (point / box prompts), with its
            ``vision_encoder.backbone`` replaced by the detector's.

    Returns:
        The shared entry; hand it back with ``release_sam3`` exactly once.

    Raises:
        ROSConfigError: The weights are 8 bits or fewer without OpenRAL Pro, or the Hub
            does not show their types (no answer, or a gated repo without access) and they are
            not cached.
        ROSRuntimeError: If torch / transformers (with SAM 3) are not installed, or the
            weights cannot be fetched (offline cache miss), or the checkpoint leaves any
            parameter of a model unfilled (``_load_complete``).
    """
    try:
        import torch  # noqa: PLC0415 — lazy: keep torch off the module import path
        from transformers import (  # noqa: PLC0415
            Sam3Model,
            Sam3Processor,
            Sam3TrackerModel,
            Sam3TrackerProcessor,
        )
    except ImportError as exc:  # pragma: no cover — env-provisioning guard
        raise ROSRuntimeError(
            f"SAM 3 needs 'torch' + 'transformers{_TRANSFORMERS_PIN}' (Sam3Model, "
            "Sam3TrackerModel). "
            "Install with: just sync --group omdet."
        ) from exc
    from openral_rskill import split_repo_revision_or_main  # noqa: PLC0415

    device = _resolve_device(torch, device)
    key = (weights_source, device)
    needed = (Sam3Model, Sam3TrackerModel) if tracker else (Sam3Model,)
    with _CACHE_LOCK:
        _raise_if_refused(needed, weights_source)  # before the Hub is asked, or a file read
        entry = _CACHE.get(key)
        if entry is None:
            # A model is kept under the commit that was checked, so ``repo`` and its
            # ``repo@<sha>`` share one.
            key = (require_finished_check(weights_source, what="SAM 3"), device)
            entry = _CACHE.get(key)
        repo, revision = split_repo_revision_or_main(key[0], what="SAM 3")
        _raise_if_refused(needed, key[0])  # an unpinned source, now at its commit
        dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32
        if entry is None:
            try:
                model = _load_complete(Sam3Model, repo, revision, dtype)
                processor = Sam3Processor.from_pretrained(repo, revision=revision)
            except OSError as exc:  # transformers' wrapper for 401/403/404/offline misses
                raise ROSRuntimeError(_load_failure_message(repo, revision, exc)) from exc
        tracker_model: Any = None
        if tracker and (entry is None or entry.tracker_model is None):
            # Before the detector goes to the GPU: a refused tracker then costs no VRAM.
            tracker_model = _load_complete(Sam3TrackerModel, repo, revision, dtype)
            tracker_processor = Sam3TrackerProcessor.from_pretrained(repo, revision=revision)
        if entry is None:
            entry = SharedSam3(
                key=key,
                torch=torch,
                device=device,
                dtype=dtype,
                model=model.to(device).eval(),
                processor=processor,
            )
            del model  # the entry owns it, so ``_free`` below really frees it
            _CACHE[key] = entry
        try:
            if tracker_model is not None:
                # Loaded whole (from_pretrained has no "skip the backbone"), then the
                # duplicate backbone is swapped for the detector's and freed before it
                # reaches the GPU. Both halves land on the entry together, or neither:
                # a half-loaded tracker would be handed to the next caller.
                tracker_model.vision_encoder.backbone = entry.model.vision_encoder.backbone
                entry.tracker_model = tracker_model.to(device).eval()
                entry.tracker_processor = tracker_processor
                if device.startswith("cuda"):
                    torch.cuda.empty_cache()
        except BaseException:
            # A tracker that would not fit (CUDA OOM) must not leave a model nobody holds
            # cached: no user could ever release it.
            if entry.users == 0:
                _free(entry)
            raise
        entry.users += 1
        return entry


def _resolve_device(
    torch: Any,  # noqa: ANN401  # reason: the torch module, imported lazily
    device: str,
) -> str:
    """``auto`` / ``cuda`` as the concrete device a model is cached under."""
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        # One cache key per physical GPU: "cuda" and "cuda:0" must share a model.
        device = f"cuda:{torch.cuda.current_device()}"
    return device


def _raise_if_refused(model_classes: tuple[type, ...], source: str) -> None:
    """Raise the remembered ``ROSRuntimeError`` if ``source`` was refused for one of them."""
    for model_cls in model_classes:
        if reason := _REFUSED.get((model_cls.__name__, source)):
            raise ROSRuntimeError(reason)


def _load_complete(
    model_cls: Any,  # noqa: ANN401  # reason: a transformers class, imported lazily
    repo: str,
    revision: str,
    dtype: Any,  # noqa: ANN401  # reason: a torch dtype, imported lazily
) -> Any:  # noqa: ANN401  # reason: transformers types the decorated ``.to`` as taking a model
    """``model_cls.from_pretrained``, refused unless the checkpoint filled every parameter.

    transformers randomly initialises what a checkpoint lacks and only prints a report.
    5.4.0 to 5.5.4 do not map ``facebook/sam3``'s ``tracker_model.*`` keys, so the whole
    mask decoder and prompt encoder come up random and serve noise masks (issue #886).
    A refused commit is remembered, for ``_raise_if_refused``. A branch or a local folder is
    not: it can hold a whole checkpoint by the next load.

    Raises:
        ROSRuntimeError: If any parameter is missing from the checkpoint.
    """
    import transformers  # noqa: PLC0415 — lazy: keep transformers off the module import path

    model, info = model_cls.from_pretrained(
        repo, revision=revision, dtype=dtype, output_loading_info=True
    )
    missing = sorted(info["missing_keys"])
    if missing:
        reason = (
            f"{model_cls.__name__} from {repo}@{revision}: {len(missing)} parameters are not in "
            f"the checkpoint as transformers {transformers.__version__} reads it (e.g. "
            f"{', '.join(missing[:3])}) and would be random. If transformers is not "
            f"{_TRANSFORMERS_PIN}, install the pinned one: just sync --group omdet."
        )
        if re.fullmatch(r"[0-9a-f]{40}", revision):
            _REFUSED[model_cls.__name__, f"{repo}@{revision}"] = reason
        raise ROSRuntimeError(reason)
    return model


def _load_failure_message(repo: str, revision: str, exc: BaseException) -> str:
    """What to tell an operator whose SAM 3 weights would not load.

    Example:
        >>> "HF_TOKEN" in _load_failure_message("facebook/sam3", "abc", OSError("401"))
        True
    """
    return (
        f"SAM 3 weights {repo}@{revision} could not be loaded: {exc}. The repo is gated on "
        f"the Hugging Face Hub: accept the SAM License at https://huggingface.co/{repo} and "
        "set HF_TOKEN (or `hf auth login`) for that account; offline (HF_HUB_OFFLINE=1), "
        "that revision must already be in the local HF cache."
    )


def _free(entry: SharedSam3) -> None:
    """Uncache ``entry`` and drop its models (and its CUDA cache). Caller holds ``_CACHE_LOCK``."""
    if _CACHE.get(entry.key) is entry:
        del _CACHE[entry.key]
    entry.model = entry.processor = entry.tracker_model = entry.tracker_processor = None
    if entry.device.startswith("cuda"):  # best-effort VRAM reclaim
        entry.torch.cuda.empty_cache()


def release_sam3(entry: SharedSam3) -> None:
    """Drop one user of ``entry``; the last one frees the model (and its CUDA cache).

    Example:
        >>> import torch
        >>> e = SharedSam3(
        ...     key=("x", "cpu"),
        ...     torch=torch,
        ...     device="cpu",
        ...     dtype=None,
        ...     model=object(),
        ...     processor=object(),
        ...     users=2,
        ... )
        >>> release_sam3(e)
        >>> e.users, e.model is None
        (1, False)
        >>> release_sam3(e)
        >>> e.users, e.model is None
        (0, True)
    """
    with _CACHE_LOCK:
        entry.users -= 1
        if entry.users > 0:
            return
        _free(entry)
